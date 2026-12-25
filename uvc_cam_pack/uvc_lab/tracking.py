from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import AnalysisConfig
from .vendor.tracker import create_tracker


def iou(a, b) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right-left)*max(0, bottom-top)
    union = max(0, a[2]-a[0])*max(0, a[3]-a[1])+max(0, b[2]-b[0])*max(0, b[3]-b[1])-intersection
    return intersection/union if union > 0 else 0.0


class StreamTracker:
    """One tracker per camera/target/ROI; semantic IDs never mix model taxonomies."""
    def __init__(self, config: AnalysisConfig):
        similarities = {}
        # Numeric semantic IDs are assigned in label arrival order. The user map
        # uses labels; translate it when labels become known.
        options = dict(max_age=config.max_age, min_hits=config.min_hits, iou_threshold=config.iou_threshold,
                       max_trail_len=config.trail_length, gating_threshold=config.gating_px,
                       area_weight=config.area_weight, class_similarity_map=similarities)
        if config.tracker == "bytetrack":
            options.update(high_thresh=config.high_threshold, low_thresh=config.low_threshold)
        self.tracker = create_tracker(config.tracker, options)
        # The upstream history grows without bound. Records are streamed to SQLite.
        self.tracker.tracking_history = deque(maxlen=1)
        self.labels = {}
        self.config = config
        self.previous = None
        self.sequence = 0
        original = self.tracker._compute_cost_matrix
        def gated(tracks, detections):
            cost = original(tracks, detections)
            # Gate BEFORE assignment; invalid edges cannot displace valid matches.
            cost[cost > 1-config.iou_threshold] = 1e6
            return cost
        self.tracker._compute_cost_matrix = gated

    def update(self, detections: list[dict], timestamp: float) -> list[dict]:
        if self.previous is not None and timestamp <= self.previous:
            raise ValueError("Tracking timestamps must be strictly increasing within a stream")
        dt = timestamp-self.previous if self.previous is not None else self.config.sequence_interval_s
        self.previous = timestamp
        self.sequence += 1
        normalized = []
        for d in detections:
            label = d["label"]
            if label not in self.labels:
                self.labels[label] = len(self.labels)
            box = d["bbox"]
            if np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1]:
                normalized.append({"bbox": box, "class_id": self.labels[label], "confidence": d["confidence"],
                                   "mask": d.get("polygon"), "keypoints": d.get("keypoints")})
        similarities = {}
        for key, value in self.config.class_similarity.items():
            a, b = key.split("|", 1)
            if a in self.labels and b in self.labels:
                similarities[(self.labels[a], self.labels[b])] = float(value)
        self.tracker.class_similarity_map = similarities
        tracks = self.tracker.update(normalized, self.sequence, dt=dt)
        inverse = {v: k for k, v in self.labels.items()}
        records = []
        for track in tracks:
            if track.time_since_update:
                # Predictions are not observations and must not be counted as positive.
                continue
            if hasattr(track, "custom_kf"):
                velocity = [float(track.state[4]), float(track.state[5])]
            else:
                velocity = [float(track.state[4]), float(track.state[5])]
            records.append({"id": track.id, "label": inverse[track.class_id], "bbox": track.bbox.tolist(),
                            "confidence": float(track.confidence), "age": track.age, "hits": track.hits,
                            "velocity_px_s": velocity, "trail": [list(map(float, p)) for p in track.trail],
                            "predicted_center": list(track.pred_pos) if track.pred_pos else None})
        # Attach IDs one-to-one to measurements for exports/hover labels.
        if records and detections:
            cost = np.ones((len(records), len(detections)))*1e6
            for i, track in enumerate(records):
                for j, det in enumerate(detections):
                    if track["label"] == det["label"]:
                        cost[i, j] = 1-iou(track["bbox"], det["bbox"])
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] <= 1-self.config.iou_threshold:
                    detections[j]["track_id"] = records[i]["id"]
                    records[i]["positive"] = detections[j].get("positive", True)
        return records


def names_stream(roi: str, stream: str) -> bool:
    """A full stream path, an ROI cell ("plate_r01_c02") or only its grid position ("r01_c02")."""
    tail = stream.rsplit("/", 1)[-1]
    return stream == roi or tail == roi or tail.endswith("_"+roi)


def animals_in(config: AnalysisConfig, stream: str) -> int | None:
    """Known number of animals in a stream, or None. The longest matching ROI name wins."""
    matches = [roi for roi in config.animals_by_roi if names_stream(roi, stream)]
    return config.animals_by_roi[max(matches, key=len)] if matches else config.animals_per_roi or None


@dataclass
class Identity:
    id: int
    center: np.ndarray
    seen: float         # timestamp of the last observation
    age: int = 0
    hits: int = 0
    missed: int = 0     # updates since the last observation
    trail: list = field(default_factory=list)


class FixedCountTracker:
    """Keeps exactly the known number of identities; it never issues another ID.

    Identities seen in the last few updates choose first. A hidden one may only
    take what they leave over, so it cannot steal a visible animal's detection.
    Two animals can still exchange IDs while they touch or hide.
    There is no motion model: small animals dart too abruptly for prediction to
    help. Class labels are ignored because they flicker on the same animal.
    """
    HIDDEN_AFTER = 3    # missed updates before an identity may reappear anywhere
    DUPLICATE_IOU = .5  # overlapping boxes above this are one animal
    INSIDE = .9         # so are a box and a smaller one with this share of it inside

    def __init__(self, config: AnalysisConfig, animals: int, follow=None):
        self.config, self.animals = config, animals
        # Optional tracker without a fixed number: its unbroken tracks are trusted
        # first, and this class only decides who continues a broken one.
        self.follow = follow
        self.bound: dict[int, int] = {}
        self.identities: list[Identity] = []
        self.previous = None
        # Tells the user when the configured number does not fit the footage.
        self.statistics = {"animals": animals, "frames": 0, "frames_with_fewer": 0, "frames_with_more": 0}

    @classmethod
    def same_animal(cls, a, b) -> bool:
        """Two boxes on one animal: nearly equal, or one of them covers only its head or tail."""
        width, height = np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])
        if width <= 0 or height <= 0:
            return False
        areas = np.prod(a[2:]-a[:2]), np.prod(b[2:]-b[:2])
        shared = width*height
        return shared/(sum(areas)-shared) >= cls.DUPLICATE_IOU or shared/min(areas) >= cls.INSIDE

    def distinct(self, detections):
        kept = []
        for d in sorted(detections, key=lambda d: -d["confidence"]):
            box = np.asarray(d["bbox"], float)
            if np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1] and \
                    not any(self.same_animal(box, np.asarray(other["bbox"], float)) for other in kept):
                kept.append(d)
        return kept

    def update(self, detections: list[dict], timestamp: float) -> list[dict]:
        if self.previous is not None and timestamp <= self.previous:
            raise ValueError("Tracking timestamps must be strictly increasing within a stream")
        self.previous = timestamp
        free = self.distinct(detections)
        complete = len(free) == self.animals
        self.statistics["frames"] += 1
        self.statistics["frames_with_fewer"] += len(free) < self.animals
        self.statistics["frames_with_more"] += len(free) > self.animals
        for identity in self.identities:
            identity.age += 1
            identity.missed += 1
        records = []
        followed = {}
        if self.follow is not None:
            copies = [dict(d) for d in free]
            self.follow.update(copies, timestamp)
            followed = {id(d): c["track_id"] for d, c in zip(free, copies) if "track_id" in c}

        def observe(identity, d):
            center = np.array([(d["bbox"][0]+d["bbox"][2])/2, (d["bbox"][1]+d["bbox"][3])/2])
            elapsed = timestamp-identity.seen
            velocity = (center-identity.center)/elapsed if elapsed > 0 else np.zeros(2)
            identity.center, identity.seen, identity.missed = center, timestamp, 0
            identity.hits += 1
            identity.trail = (identity.trail+[center.tolist()])[-self.config.trail_length:]
            d["track_id"] = identity.id
            if id(d) in followed:
                self.bound = {t: i for t, i in self.bound.items() if i != identity.id}
                self.bound[followed[id(d)]] = identity.id
            records.append({"id": identity.id, "label": d["label"], "bbox": list(map(float, d["bbox"])),
                            "confidence": float(d["confidence"]), "age": identity.age, "hits": identity.hits,
                            "velocity_px_s": velocity.tolist(), "trail": list(identity.trail),
                            "predicted_center": None, "positive": d.get("positive", True)})

        def assign(identities, limit):
            nonlocal free
            if not identities or not free:
                return
            centers = np.array([[(d["bbox"][0]+d["bbox"][2])/2, (d["bbox"][1]+d["bbox"][3])/2] for d in free])
            # Capped, so that leaving one far pair unlinked beats shifting everyone's ID.
            distance = np.linalg.norm(np.array([i.center for i in identities])[:, None]-centers[None], axis=2)
            taken = set()
            for i, j in zip(*linear_sum_assignment(np.minimum(distance, limit))):
                if distance[i, j] <= limit:
                    observe(identities[i], free[j])
                    taken.add(j)
            free = [d for j, d in enumerate(free) if j not in taken]

        for d in list(free):
            owner = self.bound.get(followed.get(id(d)))
            if owner is not None:
                observe(self.identities[owner-1], d)
                free.remove(d)
        waiting = [i for i in self.identities if i.missed]
        visible = [i for i in waiting if i.missed <= self.HIDDEN_AFTER]
        hidden = [i for i in waiting if i.missed > self.HIDDEN_AFTER]
        # As many boxes as animals means every box is one of them, however far it moved.
        assign(visible, np.inf if complete else self.config.gating_px)
        # While some animals have never been seen, a distant detection may be one
        # of them. Once all are known, it can only be a hidden one.
        assign(hidden, np.inf if len(self.identities) == self.animals else self.config.gating_px)
        for d in free[:self.animals-len(self.identities)]:
            x1, y1, x2, y2 = d["bbox"]
            self.identities.append(Identity(len(self.identities)+1, np.array([(x1+x2)/2, (y1+y2)/2]), timestamp, age=1))
            observe(self.identities[-1], d)
        return sorted(records, key=lambda r: r["id"])


class HybridTracker:
    """Runs UKF and, when the number is known, fixed-number tracking on the same detections.

    The live result is provisional: idtracker.ai needs the whole recording, so the
    final choice is made afterwards (see hybrid.choose).
    """
    def __init__(self, config: AnalysisConfig, animals: int | None):
        self.ukf = StreamTracker(replace(config, tracker="ukf"))
        self.fixed = FixedCountTracker(config, animals) if animals is not None else None
        self.statistics = self.fixed.statistics if self.fixed else None
        self.candidates: dict[str, list[dict[int, int]]] = {"ukf": []}
        if self.fixed:
            self.candidates["fixed"] = []

    def update(self, detections: list[dict], timestamp: float) -> list[dict]:
        records = []
        for name in self.candidates:
            for d in detections:
                d.pop("track_id", None)
            records = getattr(self, name).update(detections, timestamp)
            self.candidates[name].append({i: d["track_id"] for i, d in enumerate(detections) if "track_id" in d})
        return records


class SingleTracker:
    """There is one animal and the finder already follows it, so every detection is ID 1."""
    statistics = None

    def __init__(self, config: AnalysisConfig):
        from .hybrid import TrackRecorder
        self.recorder = TrackRecorder(config.trail_length)

    def update(self, detections: list[dict], timestamp: float) -> list[dict]:
        return self.recorder.frame(detections, [(1, 0)] if detections else [], timestamp)


def make_tracker(config: AnalysisConfig, stream: str):
    if config.tracker == "single":
        return SingleTracker(config)
    animals = animals_in(config, stream)
    if config.tracker in ("hybrid", "idtracker"):
        return HybridTracker(config, animals)
    if animals is None:
        return StreamTracker(config)
    # Unconfirmed tracks matter here: the fixed number already rejects false ones.
    follow = None if config.tracker == "fixed" else StreamTracker(replace(config, min_hits=1))
    return FixedCountTracker(config, animals, follow)
