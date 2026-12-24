"""Hybrid tracking: several trackers see the same detections, and one result is chosen.

Every candidate is a "links" table: links[frame, identity] is the index of the
detection that identity owns in that frame, or -1. Because all candidates point
at the same detections, they can be compared, switched and merged frame by frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

# idtracker.ai learns appearance without labels. Below these values it swapped
# animals even while they were far apart (12 wells of zebrafish larvae, 2026).
MIN_SCORE = .91        # silhouette score of its identity clusters
MIN_COVERAGE = .90     # share of positions it could fill in
MIN_ACCURACY = .95     # its own estimate
SETTLED = 10           # frames before a change of identity counts as real


@dataclass
class Appearance:
    """Result of idtracker.ai for one ROI, in tile pixels."""
    positions: np.ndarray      # frames x animals x 2, NaN where unknown
    score: float
    accuracy: float

    @property
    def coverage(self) -> float:
        return float(np.isfinite(self.positions[..., 0]).mean()) if self.positions.size else 0.

    @property
    def reliable(self) -> bool:
        return self.score >= MIN_SCORE and self.accuracy >= MIN_ACCURACY and self.coverage >= MIN_COVERAGE


def centers(boxes) -> np.ndarray:
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.column_stack([(b[:, 0]+b[:, 2])/2, (b[:, 1]+b[:, 3])/2])


def links_from_ids(frames: list[dict[int, int]]) -> tuple[np.ndarray, list[int]]:
    """frames[f] = {detection index: identity} -> links table and its identity numbers."""
    ids = sorted({i for frame in frames for i in frame.values()})
    column = {i: k for k, i in enumerate(ids)}
    links = np.full((len(frames), len(ids)), -1, int)
    for f, frame in enumerate(frames):
        for detection, identity in frame.items():
            links[f, column[identity]] = detection
    return links, ids


def link_positions(positions: np.ndarray, points: list[np.ndarray], limit: float) -> np.ndarray:
    """Give each position from idtracker.ai the detection it lies on."""
    links = np.full(positions.shape[:2], -1, int)
    for f, detected in enumerate(points[:len(positions)]):
        known = np.flatnonzero(np.isfinite(positions[f, :, 0]))
        if not len(known) or not len(detected):
            continue
        distance = np.linalg.norm(positions[f, known][:, None]-detected[None], axis=2)
        for i, j in zip(*linear_sum_assignment(np.minimum(distance, limit))):
            if distance[i, j] < limit:
                links[f, known[i]] = j
    return links


def owners(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each identity of a: the identity of b that owns the same detection, or -1."""
    result = np.full(a.shape, -1, int)
    for k in range(b.shape[1]):
        result[(a == b[:, [k]]) & (a >= 0)] = k
    return result


def fill_gaps(main: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Where main lost an identity, continue it with whatever other tracked it as nearby in time."""
    filled = main.copy()
    same = owners(main, other)
    frames = np.arange(len(main))
    for k in range(main.shape[1]):
        known = np.flatnonzero(same[:, k] >= 0)
        if not len(known):
            continue
        for start, stop in runs(main[:, k] < 0):
            before = known[known < start]
            after = known[known >= stop]
            sides = {int(same[side[i], k]) for side, i in ((before, -1), (after, 0)) if len(side)}
            if len(sides) != 1:         # the other tracker disagrees across the gap
                continue
            candidate = other[start:stop, sides.pop()]
            taken = (main[start:stop] == candidate[:, None]).any(axis=1) | (filled[start:stop] == candidate[:, None]).any(axis=1)
            usable = (candidate >= 0) & ~taken
            filled[frames[start:stop][usable], k] = candidate[usable]
    return filled


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask, int), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def differences(main: np.ndarray, other: np.ndarray) -> list[dict]:
    """Moments where one tracker exchanged identities and the other did not.

    Identity numbers are arbitrary, so only a change of correspondence matters.
    """
    same = owners(main, other)
    changes = []
    for k in range(main.shape[1]):
        frames = np.flatnonzero(same[:, k] >= 0)
        if not len(frames):
            continue
        partner = same[frames, k]
        cuts = np.flatnonzero(np.diff(partner))+1
        current = None
        for piece in np.split(np.arange(len(frames)), cuts):
            if len(piece) < SETTLED:
                continue
            now = int(partner[piece[0]])
            if current is not None and now != current[0]:
                changes.append({"identity": k, "last_agreed": current[1], "frame": int(frames[piece[0]]), "from": current[0], "to": now})
            current = (now, int(frames[piece[-1]]))
    # The two halves of one exchange belong together.
    events, used = [], set()
    for i, c in enumerate(changes):
        if i in used:
            continue
        partner = min((j for j, d in enumerate(changes) if j not in used and j != i and d["from"] == c["to"] and d["to"] == c["from"]
                       and abs(d["frame"]-c["frame"]) <= 60), key=lambda j: abs(changes[j]["frame"]-c["frame"]), default=None)
        used.add(i)
        group = [c]
        if partner is not None:
            used.add(partner)
            group.append(changes[partner])
        events.append({"frame": min(d["frame"] for d in group), "last_agreed": min(d["last_agreed"] for d in group),
                       "identities": sorted({d["identity"] for d in group})})
    return sorted(events, key=lambda e: e["frame"])


def continued_by(witness: np.ndarray, main: np.ndarray, event: dict, reach: int = 15) -> bool | None:
    """Did a third tracker keep following the same animals as main did through an event?

    True: it agrees with main. False: it contradicts main. None: it lost track.
    """
    before, after = event["last_agreed"], event["frame"]
    verdicts = []
    window = slice(max(0, before-reach), after+reach+1)
    same = owners(main[window], witness[window])
    split_a, split_b = before-max(0, before-reach)+1, after-max(0, before-reach)
    for k in event["identities"]:
        def majority(values):
            values = values[values >= 0]
            return None if not len(values) else int(np.bincount(values).argmax())
        old, new = majority(same[:split_a, k]), majority(same[split_b:, k])
        if old is None or new is None:
            continue
        if old == new:
            verdicts.append(True)
        elif any(majority(same[:split_a, other]) == new for other in range(main.shape[1]) if other != k):
            verdicts.append(False)
    return None if not verdicts or len(set(verdicts)) > 1 else verdicts[0]


def choose(candidates: dict[str, list[dict[int, int]]], points: list[np.ndarray], appearance: Appearance | None, body: float,
           force: str = "") -> tuple[str, np.ndarray, list[int], dict[str, tuple[np.ndarray, list[int]]]]:
    """Pick the result for one ROI. Returns (name, links, identity numbers, all candidates)."""
    tables = {name: links_from_ids(frames) for name, frames in candidates.items()}
    if appearance is not None:
        links = link_positions(appearance.positions, points, max(10., .4*body))
        links = np.vstack([links, np.full((max(0, len(points)-len(links)), links.shape[1]), -1)])[:len(points)]
        if "fixed" in tables:
            links = fill_gaps(links, tables["fixed"][0])
        tables["idtracker"] = links, list(range(1, links.shape[1]+1))
    if force in tables:
        name = force
    elif appearance is not None and appearance.reliable:
        name = "idtracker"
    else:
        name = "fixed" if "fixed" in tables else "ukf"
    return (name, *tables[name], tables)


def renumber(links: np.ndarray, ids: list[int], boxes: list[np.ndarray], known: list[tuple[int, list[float], int]]) -> list[int]:
    """Use the numbers the user gave to animals on one frame: known = [(frame, box, id)]."""
    from .tracking import iou
    ids = list(ids)
    for frame, box, wanted in known:
        if not 0 <= frame < len(links):
            continue
        middle = centers([box])[0]
        options = [(iou(box, boxes[frame][j]), -np.linalg.norm(centers([boxes[frame][j]])[0]-middle), k)
                   for k, j in enumerate(links[frame]) if j >= 0]
        if not options or max(options)[0] < .1:
            continue
        k = max(options)[2]
        if wanted in ids:
            ids[ids.index(wanted)] = ids[k]
        ids[k] = wanted
    return ids


class TrackRecorder:
    """Builds the per-frame track records (trail, speed) for a chosen links table."""
    def __init__(self, trail_length: int):
        self.trail_length = trail_length
        self.state: dict[int, dict] = {}

    def frame(self, detections: list[dict], owned: list[tuple[int, int]], timestamp: float) -> list[dict]:
        for d in detections:
            d.pop("track_id", None)
        records = []
        for identity, index in sorted(owned):
            d = detections[index]
            d["track_id"] = identity
            center = centers([d["bbox"]])[0]
            s = self.state.setdefault(identity, {"first": timestamp, "hits": 0, "trail": [], "seen": timestamp, "center": center})
            elapsed = timestamp-s["seen"]
            velocity = (center-s["center"])/elapsed if elapsed > 0 else np.zeros(2)
            s.update(seen=timestamp, center=center, hits=s["hits"]+1, trail=(s["trail"]+[center.tolist()])[-self.trail_length:])
            records.append({"id": identity, "label": d["label"], "bbox": list(map(float, d["bbox"])), "confidence": float(d["confidence"]),
                            "age": s["hits"], "hits": s["hits"], "velocity_px_s": velocity.tolist(), "trail": list(s["trail"]),
                            "predicted_center": None, "positive": d.get("positive", True)})
        return records
