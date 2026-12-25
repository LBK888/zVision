from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass
from fractions import Fraction
import json
import os
import base64
import colorsys
import zlib
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .runtime import database
from .config import AppConfig, AnalysisConfig, ModelConfig, cell_names, cells_of, geometry_override
from .geometry import GeometryProcessor, transform_points
from .progress import Progress
from .single import SingleObjectFinder
from .storage import RunStore, VideoSink, atomic_json, export_excel, file_hash, read_image, write_image
from .tracking import HybridTracker, animals_in, iou, make_tracker, names_stream


def match_detections(anchors: list[dict], others: list[dict], threshold: float) -> list[tuple[int, int]]:
    if not anchors or not others:
        return []
    cost = np.full((len(anchors), len(others)), 1e6)
    for i, a in enumerate(anchors):
        for j, b in enumerate(others):
            score = iou(a["bbox"], b["bbox"])
            if a["label"] == b["label"] and score >= threshold:
                cost[i, j] = 1-score
    rows, cols = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if cost[i, j] < 1e6]


def consensus(views: list[list[dict]], threshold: float, center_index: int = 0) -> list[dict]:
    """At least two distinct views must match a class AND object, one-to-one.

    A center miss supported by both neighbors is explicitly inferred. Geometry
    from another time is never reported as a measured center area or pose.
    """
    anchors = deepcopy(views[center_index])
    for d in anchors:
        d["support_views"] = [center_index]
        d["observed_in_center"] = True
    remaining = [i for i in range(len(views)) if i != center_index]
    used = {i: set() for i in remaining}
    for index in remaining:
        for i, j in match_detections(anchors, views[index], threshold):
            anchors[i]["support_views"].append(index)
            used[index].add(j)
    accepted = [d for d in anchors if len(d["support_views"]) >= 2]
    # Temporal neighbor agreement with no center observation is a positive
    # classification only, not a measured segmentation/pose at this time.
    if len(remaining) == 2:
        a, b = remaining
        left = [(j, d) for j, d in enumerate(views[a]) if j not in used[a]]
        right = [(j, d) for j, d in enumerate(views[b]) if j not in used[b]]
        for i, j in match_detections([d for _, d in left], [d for _, d in right], threshold):
            x, y = left[i][1], right[j][1]
            accepted.append({"label": x["label"], "bbox": ((np.array(x["bbox"])+y["bbox"])/2).tolist(),
                             "confidence": min(x["confidence"], y["confidence"]), "support_views": [a, b],
                             "observed_in_center": False, "inferred": True, "model": x.get("model", ""),
                             "area_px2": None, "polygon": None, "keypoints": None})
    for d in accepted:
        d["votes"] = len(d["support_views"])
    return accepted


def undo_rotation(detection: dict, rotation: int, original_size: tuple[int, int]) -> dict:
    d = deepcopy(detection)
    w, h = original_size
    if rotation == 0:
        return d
    def matrix(edge=False):
        offset = 0 if edge else 1
        if rotation == 90:  # inverse of clockwise
            return [[0, 1, 0], [-1, 0, h-offset], [0, 0, 1]]
        return [[0, -1, w-offset], [1, 0, 0], [0, 0, 1]]
    x1, y1, x2, y2 = d["bbox"]
    corners = np.array(transform_points([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], matrix(True)))
    d["bbox"] = [float(corners[:, 0].min()), float(corners[:, 1].min()), float(corners[:, 0].max()), float(corners[:, 1].max())]
    if d.get("polygon"):
        d["polygon"] = transform_points(d["polygon"], matrix())
    if d.get("keypoints"):
        points = np.array(d["keypoints"], dtype=float)
        points[:, :2] = transform_points(points[:, :2], matrix())
        d["keypoints"] = points.tolist()
    if d.get("mask_bits"):
        binary = decode_mask(d["mask_bits"]).astype(np.uint8)
        restored = cv2.rotate(binary, cv2.ROTATE_90_COUNTERCLOCKWISE if rotation == 90 else cv2.ROTATE_90_CLOCKWISE)
        d["mask_bits"] = encode_mask(restored > 0)
    return d


def fuse_models(per_model: list[list[dict]], threshold: float) -> list[dict]:
    """Associate segmentation and pose as attributes of the same object."""
    objects = []
    for detections in per_model:
        matches = match_detections(objects, detections, threshold)
        matched = set()
        for i, j in matches:
            source = detections[j]
            objects[i].setdefault("measurements", []).append(deepcopy(source))
            # Prefer a measured mask and pose from the center observation.
            for attr in ["polygon", "area_px2", "keypoints", "keypoint_labels", "mask_bits"]:
                if source.get(attr) is not None:
                    objects[i][attr] = deepcopy(source[attr])
            objects[i]["models"].append(source["model"])
            matched.add(j)
        for j, source in enumerate(detections):
            if j not in matched:
                item = deepcopy(source)
                item["measurements"] = [deepcopy(source)]
                item["models"] = [source["model"]]
                objects.append(item)
    return objects


COCO_POINTS = "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist left_hip right_hip left_knee right_knee left_ankle right_ankle".split()


def pose_labels(cfg, model, cls_id, count, digest):
    names = cfg.keypoint_labels
    if not names:
        metadata = getattr(model.model, "kpt_names", None) or (getattr(model.model, "yaml", None) or {}).get("kpt_names", {})
        if isinstance(metadata, dict):
            names = metadata.get(cls_id, metadata.get(str(cls_id), []))
        elif isinstance(metadata, list):
            names = metadata
    if not names and digest == "eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9" and count == 17 and model.names.get(cls_id) == "person":
        names = COCO_POINTS
    if names and len(names) != count:
        raise ValueError(f"{cfg.path}: expected {count} keypoint labels, found {len(names)}")
    return list(names) or [f"keypoint_{i}" for i in range(count)]


def resolve_device(device: str) -> str:
    """"auto" is the least occupied CUDA card, then Apple graphics, then the processor."""
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return f"cuda:{max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])}"
    return "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"


def torch_device(device: str):
    """Ultralytics changes CUDA_VISIBLE_DEVICES when it gets the name of a device. That
    hides the cards from later analyses and from idtracker.ai, and can select the wrong
    card. It leaves everything alone when it gets a device object."""
    if device.startswith("intel:"):
        return device
    import torch
    if device in ("cpu", "mps"):
        from ultralytics.utils import NUM_THREADS
        torch.set_num_threads(NUM_THREADS)
    return torch.device(f"cuda:{device}" if device.isdigit() else device)


def openvino_model(path: str, imgsz: int) -> str:
    """Intel NPUs and graphics need the model converted once; the result is kept."""
    from ultralytics import YOLO
    digest = file_hash(path) or "model"
    target = Path(os.environ.get("UVC_LAB_CACHE", ".cache")).resolve()/"openvino"/f"{Path(path).stem}-{digest[:12]}-{imgsz}_openvino_model"
    if not target.is_dir():
        target.parent.mkdir(parents=True, exist_ok=True)
        converted = Path(YOLO(path).export(format="openvino", imgsz=imgsz, dynamic=False, half=True, device=torch_device("cpu")))
        shutil.move(str(converted), str(target))
    return str(target)


BATCH = 12


class YoloPipeline:
    def __init__(self, config: AnalysisConfig):
        cache = Path(os.environ.get("UVC_LAB_CACHE", str(Path.cwd()/".cache"))).resolve()/"ultralytics"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(cache))
        from ultralytics import YOLO
        from .runtime import model_path
        self.config = config
        self.device = resolve_device(config.device)
        self.torch_device = torch_device(self.device)
        self.models = []
        for m in config.models:
            path = model_path(m.path)
            model = YOLO(path, task=None if m.task == "auto" else m.task)
            if m.task == "auto":
                m.task = model.task
            if self.device.startswith("intel:"):
                model = YOLO(openvino_model(path, config.imgsz), task=m.task)
            self.models.append(model)
        for m, model in zip(config.models, self.models):
            # Training that diverged leaves NaN: such a model loads, but never finds anything.
            weights = getattr(model.model, "state_dict", dict)()        # includes the statistics of normalization layers
            if not all(bool(w.isfinite().all()) for w in weights.values()):
                raise ValueError(f"Damaged model: {Path(m.path).name}")
            if model.task != m.task:
                raise ValueError(f"Model task mismatch: {m.path}: configured {m.task}, actual {model.task}")
        self.provenance = [{"config": asdict(m), "resolved_path": str(getattr(model, "ckpt_path", None) or m.path),
                            "sha256": file_hash(getattr(model, "ckpt_path", None) or m.path), "names": model.names}
                           for m, model in zip(config.models, self.models)]

    def infer_model(self, index: int, image: np.ndarray, valid_mask=None) -> list[dict]:
        return self.infer_batch(index, [image], [valid_mask])[0]

    def infer_batch(self, index: int, images: list[np.ndarray], valid_masks: list) -> list[list[dict]]:
        """Images must have the same size."""
        cfg, model = self.config.models[index], self.models[index]
        # Preserve low-confidence evidence for ByteTrack's second association.
        conf = min(cfg.confidence, self.config.low_threshold) if self.config.tracker == "bytetrack" else cfg.confidence
        results = model.predict(images[0] if len(images) == 1 else images, conf=conf, classes=cfg.classes or None, imgsz=self.config.imgsz,
                                device=self.torch_device, verbose=False, retina_masks=True)
        return [self.detections(index, result, image, mask) for result, image, mask in zip(results, images, valid_masks)]

    def detections(self, index: int, result, image: np.ndarray, valid_mask) -> list[dict]:
        cfg, model = self.config.models[index], self.models[index]
        detections = []
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            ids = result.boxes.cls.cpu().numpy().astype(int)
            polygons = result.masks.xy if result.masks is not None else None
            masks = result.masks.data.cpu().numpy() if result.masks is not None else None
            kps = result.keypoints.data.cpu().numpy() if result.keypoints is not None else None
            for j, (bbox, score, cls_id) in enumerate(zip(boxes, scores, ids)):
                if valid_mask is not None:
                    cx = min(image.shape[1]-1, max(0, int((bbox[0]+bbox[2])/2)))
                    cy = min(image.shape[0]-1, max(0, int((bbox[1]+bbox[3])/2)))
                    if valid_mask[cy, cx] == 0:
                        continue
                label = cfg.class_map.get(str(cls_id), str(result.names[cls_id]))
                polygon = polygons[j].tolist() if polygons is not None else None
                # Count binary pixels at the actual tile resolution; no polygon
                # area approximation or arbitrary buffer applied to biology data.
                area = None
                mask_bits = None
                if masks is not None:
                    binary = cv2.resize(masks[j], (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST) > .5
                    if valid_mask is not None:
                        binary &= valid_mask > 0
                    area = int(np.count_nonzero(binary))
                    contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    polygon = max(contours, key=cv2.contourArea).reshape(-1, 2).tolist() if contours else None
                    mask_bits = encode_mask(binary)
                detections.append({"label": label, "class_id": int(cls_id), "bbox": bbox.tolist(),
                                   "confidence": float(score), "model": str(index)+":"+Path(cfg.path).name,
                                   "positive": bool(score >= cfg.confidence),
                                   "task": cfg.task, "polygon": polygon, "area_px2": area,
                                   "mask_bits": mask_bits,
                                   "keypoint_labels": pose_labels(cfg, model, int(cls_id), len(kps[j]), self.provenance[index]["sha256"]) if kps is not None else None,
                                   "keypoints": kps[j].tolist() if kps is not None else None})
        return detections

    def infer_many(self, images: list, valid_masks: list) -> list[tuple[list[list[dict]], list[dict]]]:
        """(detections per model, evidence) of every image. The ROIs of one frame run together."""
        if self.config.consensus == "rotation" or self.device.startswith("intel:") or any(Path(m.path).suffix != ".pt" for m in self.config.models):
            return [(self.infer(image, mask), self.last_evidence) for image, mask in zip(images, valid_masks)]
        found = [[] for _ in images]
        sizes = defaultdict(list)
        for i, image in enumerate(images):
            sizes[image.shape].append(i)
        for index in range(len(self.models)):
            for same in sizes.values():
                for start in range(0, len(same), BATCH):
                    part = same[start:start+BATCH]
                    for i, ds in zip(part, self.infer_batch(index, [images[i] for i in part], [valid_masks[i] for i in part])):
                        found[i].append(ds)
        # Without a vote the evidence is the detections themselves.
        return [(per_model, [{"model": str(k), "mode": "none", "views": []} for k in range(len(per_model))]
                 if self.config.consensus == "none" else [{"model": str(k), "mode": self.config.consensus, "views": [deepcopy(ds)]} for k, ds in enumerate(per_model)])
                for per_model in found]

    def infer(self, image, valid_mask=None) -> list[list[dict]]:
        per_model = []
        self.last_evidence = []
        for index in range(len(self.models)):
            central = self.infer_model(index, image, valid_mask)
            evidence = {"model": str(index), "mode": self.config.consensus, "views": [deepcopy(central)]}
            if self.config.consensus == "rotation":
                cw = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
                ccw = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
                size = (image.shape[1], image.shape[0])
                cw_mask = cv2.rotate(valid_mask, cv2.ROTATE_90_CLOCKWISE) if valid_mask is not None else None
                ccw_mask = cv2.rotate(valid_mask, cv2.ROTATE_90_COUNTERCLOCKWISE) if valid_mask is not None else None
                views = [central,
                         [undo_rotation(d, 90, size) for d in self.infer_model(index, cw, cw_mask)],
                         [undo_rotation(d, -90, size) for d in self.infer_model(index, ccw, ccw_mask)]]
                evidence["views"] = deepcopy(views)
                low_evidence = [d for d in central if not d["positive"]]
                views = [[d for d in view if d["positive"]] for view in views]
                central = consensus(views, self.config.consensus_iou)+low_evidence
                # Rotations are the same timepoint; geometry is still observed.
                for d in central:
                    if d.get("inferred"):
                        d["observed_in_center"] = False
                        candidates = [other for vi in d["support_views"] for other in views[vi]
                                      if other["label"] == d["label"] and iou(other["bbox"], d["bbox"]) >= self.config.consensus_iou]
                        if candidates:
                            best = max(candidates, key=lambda other: other["confidence"])
                            for attr in ["bbox", "polygon", "area_px2", "keypoints", "keypoint_labels", "mask_bits", "confidence"]:
                                d[attr] = deepcopy(best.get(attr))
                            d["inferred"] = False
                        d["inference_basis"] = "rotated_views_same_time"
                    d["positive"] = bool(d.get("votes", 0) >= 2)
            per_model.append(central)
            self.last_evidence.append(evidence)
        return per_model


def encode_mask(binary):
    return {"encoding": "zlib-packbits-big", "shape": list(binary.shape),
            "data": base64.b64encode(zlib.compress(np.packbits(binary).tobytes())).decode("ascii")}


def decode_mask(record):
    bits = np.frombuffer(zlib.decompress(base64.b64decode(record["data"])), dtype=np.uint8)
    return np.unpackbits(bits)[:np.prod(record["shape"])].reshape(record["shape"]).astype(bool)


# Blue, green and red of the first eight IDs. Neighbours stay distinguishable with a color vision deficiency.
ID_COLORS = [(224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 166, 242), (172, 127, 238), (23, 138, 0), (226, 76, 106), (71, 70, 236)]


def color_for(index: int) -> tuple[int, int, int]:
    if 1 <= index <= len(ID_COLORS):
        return ID_COLORS[index-1]
    red, green, blue = colorsys.hsv_to_rgb(index*.618034 % 1, .75, .9)      # hues far apart for numbers that follow each other
    dim = min(1., .62/(.299*red+.587*green+.114*blue))                      # yellow and green would vanish on a bright plate
    return round(255*blue*dim), round(255*green*dim), round(255*red*dim)


class LongTrails:
    """Trails of twice the recorded length, put together from the records of consecutive frames."""
    def __init__(self, length: int):
        self.length, self.points, self.hits = 2*length, {}, {}

    def add(self, tracks: list[dict]) -> list[dict]:
        """Must see every frame once. Adds "trail_long" to the records."""
        for t in tracks:
            new = [list(p) for p in t["trail"]]
            if t["id"] in self.points:          # one point was added for every time the animal was seen
                added = min(len(new), max(0, t["hits"]-self.hits[t["id"]]))
                new = (self.points[t["id"]]+new[len(new)-added:])[-self.length:]
            self.points[t["id"]], self.hits[t["id"]] = new, t["hits"]
            t["trail_long"] = new
        return tracks


def render(image: np.ndarray, detections: list[dict], tracks: list[dict], timestamp: float, config: AnalysisConfig, highlight=None) -> np.ndarray:
    canvas = image.copy()
    small = min(1., min(image.shape[:2])/600)               # in a small cell the text would cover the animals
    o, font, thickness = config.overlays, max(min(.35, config.font_scale), config.font_scale*small), max(1, round(config.line_width*small))
    for d in detections:
        color = color_for(d.get("track_id", 1+sum(map(ord, d["label"])) % len(ID_COLORS)))      # the class, while there is no ID
        if highlight is not None and d.get("track_id") == highlight:
            color = (0, 235, 255)
        x1, y1, x2, y2 = map(lambda v: int(round(v)), d["bbox"])
        if o.get("masks") and d.get("polygon"):
            poly = np.array(d["polygon"], np.int32)
            if d.get("mask_bits") and d["mask_bits"]["shape"] == list(canvas.shape[:2]):
                mask = decode_mask(d["mask_bits"])
                left, top, right, bottom = max(0, x1-2), max(0, y1-2), x2+3, y2+3
                if np.count_nonzero(mask[top:bottom, left:right]) < np.count_nonzero(mask):
                    left, top, right, bottom = 0, 0, mask.shape[1], mask.shape[0]
                mask = mask[top:bottom, left:right]
            else:
                left, top, w, h = cv2.boundingRect(poly)
                left, top = max(0, left), max(0, top)
                mask = np.zeros(canvas[top:top+h, left:left+w].shape[:2], np.uint8)
                right, bottom = left+mask.shape[1], top+mask.shape[0]
                cv2.fillPoly(mask, [poly-[left, top]], 1)
                mask = mask > 0
            area = canvas[top:bottom, left:right]
            area[mask] = np.rint(area[mask]*.7+np.array(color)*.3).astype(np.uint8)
            cv2.polylines(canvas, [poly], True, color, thickness)
        if o.get("boxes"):
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        text = [d["label"]] if o.get("class") else []
        if o.get("confidence"):
            text.append(f"{d['confidence']:.2f}"+(f" [{d['votes']}/3]" if "votes" in d else ""))
        if o.get("ids") and "track_id" in d:
            text.append(f"#{d['track_id']}")
        if text:
            cv2.putText(canvas, " ".join(text), (x1, max(15, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, font, color, thickness, cv2.LINE_AA)
        if o.get("keypoints") and d.get("keypoints"):
            for p in d["keypoints"]:
                if len(p) < 3 or p[2] >= .3:
                    cv2.circle(canvas, (round(p[0]), round(p[1])), max(2, thickness+1), color, -1)
    for t in tracks:
        color = color_for(t["id"])
        trail = t.get("trail_long", t["trail"]) if o.get("trails_long") else t["trail"] if o.get("trails") else []
        if len(trail) >= 2:
            cv2.polylines(canvas, [np.array(trail, np.int32)], False, color, thickness)
        if o.get("velocity"):
            a = ((t["bbox"][0]+t["bbox"][2])/2, (t["bbox"][1]+t["bbox"][3])/2)
            # Arrow represents one second of movement; numerical value is px/s.
            b = (a[0]+t["velocity_px_s"][0], a[1]+t["velocity_px_s"][1])
            cv2.arrowedLine(canvas, tuple(map(round, a)), tuple(map(round, b)), color, thickness)
    if o.get("timestamp"):
        text = f"t = {timestamp:.3f} s"
        cv2.putText(canvas, text, (14, max(24, canvas.shape[0]-18)), cv2.FONT_HERSHEY_SIMPLEX, font,
                    tuple(config.timestamp_color), thickness, cv2.LINE_AA)
    return canvas


@dataclass
class InputFrame:
    path: Path
    timestamp: float
    sequence: int
    stream: str
    metadata: dict
    processed: bool = False


def natural_key(path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(path))]


def video_timestamps(path: Path) -> list[float]:
    """Presentation time of every frame, also with a variable frame rate."""
    from .engine import HIDDEN
    # FFmpeg decodes with several threads, and it is the only one of the two tools in
    # the packaged program. Versions before 6.1 do not know these options.
    commands = [["ffmpeg", "-v", "error", "-nostdin", "-copyts", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough",
                 "-enc_time_base", "demux", "-f", "framecrc", "-"],
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
                 "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(path)]]
    problem = "FFmpeg is missing"
    for command in commands:
        if not shutil.which(command[0]):
            continue
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", **HIDDEN)
        if result.returncode:
            problem = result.stderr.strip()
        elif command[0] == "ffprobe":
            return [float(frame.get("best_effort_timestamp_time", "nan")) for frame in json.loads(result.stdout)["frames"]]
        else:
            unit = Fraction(re.search(r"^#tb 0: (\S+)", result.stdout, re.MULTILINE)[1])
            # stream, dts, pts, duration, size, checksum
            return [round(float(int(line.split(",")[2])*unit), 6) for line in result.stdout.splitlines() if line.startswith("0,")]
    raise ValueError(f"Cannot read video {path}: {problem}")


def discover_video(path: Path) -> dict[str, list[InputFrame]]:
    frames = []
    for index, timestamp in enumerate(video_timestamps(path)):
        if not np.isfinite(timestamp) or (frames and timestamp <= frames[-1].timestamp):
            raise ValueError(f"Video frame {index} has an invalid presentation timestamp")
        frames.append(InputFrame(path, timestamp, index, "video", {
            "video_frame": index, "video_path": str(path), "timestamp_basis": "video_pts_seconds",
        }))
    if not frames:
        raise ValueError(f"No video frames found in {path}")
    return {"video": frames}


def discover_sequences(root: Path, interval: float, prefer_raw=False, reprocess_raw=False) -> dict[str, list[InputFrame]]:
    root = root.resolve()
    if root.is_file():
        return discover_video(root)
    db_path = root/"records.sqlite"
    if db_path.exists():
        groups = defaultdict(list)
        seen_raw = set()
        with database(db_path) as db:
            for stream, seq, ts, raw, processed, metadata in db.execute("SELECT stream,sequence,timestamp,raw_path,processed_path,metadata FROM frames ORDER BY stream,timestamp,id"):
                selected = (raw or processed) if prefer_raw else (processed or raw)
                meta = json.loads(metadata)
                from_video = not selected and "video_frame" in meta
                if from_video:
                    selected = meta["video_path"]
                    meta["video_path"] = str(root/selected)
                if not selected:
                    continue
                p = root/selected
                if p.is_file():
                    if not from_video:
                        meta.pop("video_frame", None)
                    if meta.get("whole_view"):          # complete images: the areas are applied now
                        meta["original_path"] = str(root/raw) if raw else ""
                        groups[stream].append(InputFrame(p, ts, seq, stream, meta))
                        continue
                    meta["original_path"] = str(root/raw) if raw and (root/raw).is_file() else ""
                    if meta.get("valid_mask"):
                        meta["valid_mask_path"] = str(root/meta["valid_mask"])
                    is_processed = from_video or (bool(processed) and selected == processed)
                    if not is_processed and reprocess_raw:
                        # Several prior ROI rows can refer to the same sensor image.
                        key = str(p.resolve())
                        if key in seen_raw:
                            continue
                        seen_raw.add(key)
                        stream = f"{meta.get('camera', stream.split('/')[0])}/{meta.get('target', 'fixed')}"
                        for field in ["roi", "sensor_to_tile", "tile_size", "valid_mask", "valid_mask_path", "valid_region_bits"]:
                            meta.pop(field, None)
                    groups[stream].append(InputFrame(p, ts, seq, stream, meta, is_processed))
        return dict(groups)
    groups = defaultdict(list)
    files = sorted((p for p in root.rglob("*") if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".tif", ".tiff"]), key=natural_key)
    for p in files:
        if "_anno_frame_" in p.name and p.with_name(p.name.replace("_anno_frame_", "_frame_")).exists():
            continue
        relative = p.relative_to(root)
        # Never combine camera folders into one timeline or tracker.
        key = str(relative.parent).replace("\\", "/") if relative.parent != Path(".") else "sequence"
        camera_prefix = re.match(r"(cam\d+)_", p.name, re.IGNORECASE)
        if camera_prefix:
            key = (key+"/" if key != "sequence" else "")+camera_prefix[1].lower()
        number = len(groups[key])
        # Recognize original TrackBox ..._frame_<unix>.tiff; otherwise use an
        # explicit experimental interval rather than file creation timestamps.
        stamp = re.search(r"(?:frame_|_)(1\d{9}(?:\.\d+)?)$", p.stem)
        ts = float(stamp[1]) if stamp else number*interval
        groups[key].append(InputFrame(p, ts, number, key, {"timestamp_basis": "filename_unix" if stamp else "configured_interval", "original_path": str(p)}))
    return dict(groups)


class AnalysisJob:
    def __init__(self, config: AppConfig, root: Path, status=lambda kind, data: None, preview=lambda stream, image: None,
                 pipeline_factory=YoloPipeline):
        self.config = AppConfig.from_dict(config.to_dict())
        self.root = root.resolve()
        self.status, self.preview = status, preview
        self.stop_event = threading.Event()
        self.pipeline_factory = pipeline_factory
        self.store = None

    def stop(self):
        self.stop_event.set()

    def run(self, infer=True, *, save_base_images=None):
        """save_base_images: None saves lossless images for photo input; for video
        input, one small video per ROI is enough to review and redraw the result."""
        self.config.validate()
        # Discover inputs before creating the output directory inside the tree.
        groups = discover_sequences(self.root, self.config.analysis.sequence_interval_s,
                                    self.config.analysis.input_images == "raw", not self.config.analysis.use_capture_geometry)
        if not groups:
            raise ValueError("No readable image sequences found")
        self.store = RunStore(self.config, "analysis" if infer else "timelapse_video")
        store = self.store
        pipeline = None
        videos = {}
        reader = None
        reader_path = None
        segment_hashes = {}
        fixed_counts = {}
        cfg = self.config
        single = infer and cfg.analysis.tracker == "single"
        if single:
            cfg.analysis.known_objects, cfg.analysis.consensus = [], "none"
        # These results need the whole recording, so tracks are written at the end.
        deferred = infer and (cfg.analysis.tracker in ("hybrid", "idtracker") or bool(cfg.analysis.known_objects))
        roi_videos = {}
        positions = defaultdict(list)       # stream -> [(frames row, timestamp)]
        summary_hybrid = {}
        previewed, long_trails = set(), {}
        count = finished = 0
        areas_in = {group: 1 if inputs[0].processed or inputs[0].metadata.get("roi") else
                    cells_of(geometry_override(cfg.geometry, cfg.geometry.per_camera.get(inputs[0].metadata.get("camera", group.split("/")[0]), {})))
                    for group, inputs in groups.items()}
        planned = sum(areas_in.values())
        progress = Progress(self.status, {group: self.steps(group, inputs, areas_in[group], infer, single, deferred)
                                          for group, inputs in groups.items()}, areas_in, sum(map(len, groups.values())))
        error = None
        try:
            if single:
                pipeline = SingleObjectFinder(cfg.analysis)
                atomic_json(store.path/"models.json", pipeline.provenance)
            elif infer:
                self.status("loading_models", {})
                pipeline = self.pipeline_factory(self.config.analysis)
                atomic_json(store.path/"models.json", pipeline.provenance)
            def identified(done, total, at_once, group, images):
                progress.begin(group, identify=total*images)
                if total:       # the first of two that run at once says little about the speed of both
                    progress.at("identify", done*images, min(at_once, total)*images, rois_done=done, rois_total=total)

            for group, inputs in groups.items():
                if self.stop_event.is_set():
                    break
                progress.begin(group)
                seen = 0
                overview = None                 # complete first image, if it is divided here
                transforms = {}
                trackers = {}
                pending = []
                previous = None
                origin = inputs[0].timestamp
                from_video = "video_frame" in inputs[0].metadata
                keep_images = not from_video if save_base_images is None else save_base_images
                make_roi_video = infer and (from_video if save_base_images is None else deferred and not keep_images)
                steps = np.diff([source.timestamp for source in inputs[:500]])
                input_fps = min(500., max(.01, 1/float(np.median(steps)))) if len(steps) and np.median(steps) > 0 else cfg.storage.video_fps

                def cut(source):
                    """(stream, image, metadata, mask) of every area of one image."""
                    nonlocal reader, reader_path, overview
                    index = source.metadata.get("video_frame")
                    if index is None:
                        image = read_image(source.path)
                    else:
                        if reader_path != source.path:
                            if reader is not None:
                                reader.release()
                            reader = cv2.VideoCapture(str(source.path))
                            reader_path = source.path
                            segment_hashes[source.path] = file_hash(source.path)
                        if int(reader.get(cv2.CAP_PROP_POS_FRAMES)) != index:
                            if not reader.set(cv2.CAP_PROP_POS_FRAMES, index):
                                raise ValueError(f"Cannot seek to frame {index} in {source.path}")
                        ok, image = reader.read()
                        if not ok:
                            raise ValueError(f"Cannot decode frame {index} in {source.path}")
                        if source.processed or source.metadata.get("whole_view"):
                            w, h = source.metadata["tile_size"]
                            image = image[:h, :w]
                    if source.processed:
                        mask_path = source.metadata.get("valid_mask_path")
                        mask = read_image(mask_path)[:, :, 0] if mask_path and Path(mask_path).is_file() else None
                        if mask is None and source.metadata.get("valid_region_bits"):
                            mask = decode_mask(source.metadata["valid_region_bits"]).astype(np.uint8)*255
                        return [(source.stream, image, source.metadata, mask)]
                    if cfg.analysis.use_capture_geometry and source.metadata.get("sensor_to_tile") and source.metadata.get("tile_size"):
                        # Replay the actual recorded per-frame transform, including
                        # stabilization, instead of estimating a new transform.
                        matrix = np.asarray(source.metadata["sensor_to_tile"], np.float64)
                        size = tuple(source.metadata["tile_size"])
                        tile = cv2.warpPerspective(image, matrix, size)
                        mask = cv2.warpPerspective(np.full(image.shape[:2], 255, np.uint8), matrix, size, flags=cv2.INTER_NEAREST)
                        path = source.metadata.get("valid_mask_path")
                        if path and Path(path).is_file():
                            mask = cv2.bitwise_and(mask, read_image(path)[:, :, 0])
                        elif source.metadata.get("valid_region_bits"):
                            mask = cv2.bitwise_and(mask, decode_mask(source.metadata["valid_region_bits"]).astype(np.uint8)*255)
                        tile[mask == 0] = 0
                        return [(source.stream, tile, source.metadata, mask)]
                    # A raw capture record already refers to a particular ROI.
                    # Recompute using the original saved capture geometry when
                    # available; otherwise apply the current geometry to imports.
                    camera = source.metadata.get("camera", group.split("/")[0])
                    if camera not in transforms:
                        geo = geometry_override(cfg.geometry, cfg.geometry.per_camera.get(camera, {}))
                        transforms[camera] = GeometryProcessor(geo)
                    if overview is None and areas_in[group] > 1:
                        overview = image.copy()
                    split, report = transforms[camera].apply(image)
                    desired_roi = source.metadata.get("roi")
                    known = {k: v for k, v in source.metadata.items() if k != "whole_view"}
                    return [(group+"/"+t.key if not desired_roi else source.stream, t.image,
                             {**known, "sensor_to_tile": t.sensor_to_tile, "bounds": t.bounds, "geometry": report}, t.valid_mask)
                            for t in split if not desired_roi or t.key == desired_roi]

                def prepare(source):
                    tiles, prepared = cut(source), {}
                    images, masks = [t[1] for t in tiles], [t[3] for t in tiles]
                    if pipeline is None:
                        found = [([], [])]*len(tiles)
                    elif single:
                        found = [([pipeline.find(t[0], t[1])], []) for t in tiles]
                    elif hasattr(pipeline, "infer_many"):
                        found = pipeline.infer_many(images, masks)
                    else:
                        found = [(pipeline.infer(image, mask), []) for image, mask in zip(images, masks)]
                    for (stream, tile, metadata, mask), (predictions, evidence) in zip(tiles, found):
                        metadata = {**metadata, "input_path": str(source.path), "input_timestamp": source.timestamp, "model_evidence": evidence}
                        if mask is not None:
                            metadata["valid_region_bits"] = encode_mask(mask > 0)
                        metadata["tile_size"] = [tile.shape[1], tile.shape[0]]
                        prepared[stream] = (tile, metadata, predictions)
                    return prepared

                def consume(source, current, before, after):
                    nonlocal count, seen, overview
                    for stream, (image, metadata, per_model) in current.items():
                        if cfg.analysis.consensus == "temporal" and pipeline:
                            accepted_models = []
                            for mi in range(len(cfg.analysis.models)):
                                prev = before.get(stream, (None, None, [[] for _ in per_model]))[2][mi] if before else []
                                nex = after.get(stream, (None, None, [[] for _ in per_model]))[2][mi] if after else []
                                views = [[d for d in view if d.get("positive", True)] for view in [prev, per_model[mi], nex]]
                                accepted = consensus(views, cfg.analysis.consensus_iou, 1)
                                for d in accepted:
                                    d["positive"] = True
                                accepted += [d for d in per_model[mi] if not d.get("positive", True)]
                                accepted_models.append(accepted)
                            per_model = accepted_models
                            metadata = {**metadata, "temporal_neighbors": [before is not None, after is not None]}
                            metadata["temporal_neighbor_frames"] = [
                                neighbor.get(stream, (None, {}, []))[1].get("input_path") if neighbor else None
                                for neighbor in [before, after]]
                        ds = fuse_models(per_model, cfg.analysis.fusion_iou) if pipeline else []
                        for d in ds:
                            d["positive"] = any(m.get("positive", True) for m in d.get("measurements", [d]))
                            accepted = [m for m in d.get("measurements", [d]) if m.get("positive", True)]
                            if accepted:
                                d["bbox"] = accepted[0]["bbox"]
                                d["confidence"] = accepted[0]["confidence"]
                                for attr in ["polygon", "area_px2", "keypoints", "keypoint_labels", "mask_bits"]:
                                    d[attr] = next((m[attr] for m in accepted if m.get(attr) is not None), None)
                        # Preserve both processed coordinates and sensor coordinates.
                        matrix = metadata.get("sensor_to_tile")
                        inverse = np.linalg.inv(matrix) if matrix is not None else None
                        for d in ds:
                            if inverse is not None:
                                x1, y1, x2, y2 = d["bbox"]
                                d["sensor_corners"] = transform_points([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], inverse)
                            if cfg.analysis.pixel_size_um is not None and d.get("area_px2") is not None:
                                # Calibration applies to processed image pixels.
                                d["area_um2"] = d["area_px2"]*cfg.analysis.pixel_size_um**2
                        if stream not in trackers:
                            trackers[stream] = make_tracker(cfg.analysis, stream)
                            if getattr(trackers[stream], "statistics", None):
                                fixed_counts[stream] = trackers[stream].statistics
                        tracks = trackers[stream].update(ds, source.timestamp) if pipeline else []
                        # Save a lossless base for future overlay editing, without rerunning YOLO.
                        tile_path = Path("base")/stream/f"{source.sequence:010d}.png"
                        if keep_images:
                            write_image(store.path/tile_path, image)
                        if make_roi_video:
                            if stream not in roi_videos:
                                roi_videos[stream] = VideoSink(store.path/"roi"/stream/"roi", roi_video_config(cfg, input_fps), (image.shape[1], image.shape[0]))
                            video_path, video_frame = roi_videos[stream].write(image, source.timestamp)
                            if not keep_images:
                                metadata = {**metadata, "source_video_frame": source.metadata.get("video_frame"),
                                            "video_path": video_path.relative_to(store.path).as_posix(), "video_frame": video_frame}
                        meta = {**metadata, "input_path": str(source.path), "input_sha256": segment_hashes.get(source.path) or file_hash(source.path),
                                "elapsed_s": source.timestamp-origin, "coordinates": "processed tile pixels"}
                        store.frame(stream, source.sequence, source.timestamp, source.timestamp,
                                    metadata.get("original_path") or ("" if "video_frame" in source.metadata else str(source.path)), tile_path.as_posix() if keep_images else "", meta, ds, tracks,
                                    commit=count % 25 == 24)
                        if deferred:
                            row = store.db.execute("SELECT last_insert_rowid()").fetchone()[0]
                            positions[stream].append((row, source.timestamp, source.sequence, np.array([d["bbox"] for d in ds], float).reshape(-1, 4)))
                        make_video = (cfg.storage.annotated_video and not deferred) or not infer
                        # The window shows the first image of every ROI. Drawing more of them only costs time.
                        first = stream not in previewed
                        if cfg.analysis.overlays.get("trails_long") and make_video:
                            tracks = long_trails.setdefault(stream, LongTrails(cfg.analysis.trail_length)).add(tracks)
                        if not make_video and not first:
                            continue
                        previewed.add(stream)
                        positive = [d for d in ds if d.get("positive", True)]
                        if first and overview is not None and inverse is not None:
                            size = overview.shape[1], overview.shape[0]
                            overview = render(overview, *project_overlays(positive, tracks, inverse, size), source.timestamp-origin, cfg.analysis)
                            w, h = image.shape[1], image.shape[0]
                            cv2.polylines(overview, [np.array(transform_points([[0, 0], [w, 0], [w, h], [0, h]], inverse), np.int32)], True,
                                          (217, 194, 128), max(1, round(min(size)/400)))
                        elif first:
                            self.preview(stream, render(image, positive, tracks, source.timestamp-origin, cfg.analysis))
                        if not make_video:
                            continue
                        annotated = render(image, positive, tracks, source.timestamp-origin, cfg.analysis)
                        if stream not in videos:
                            video_cfg = AppConfig.from_dict(cfg.to_dict())
                            video_cfg.capture.mode = "timelapse"
                            videos[stream] = VideoSink(store.path/"videos"/stream/"analysis", video_cfg, (image.shape[1], image.shape[0]))
                        videos[stream].write(annotated, source.timestamp)
                    if overview is not None and before is None:
                        self.preview(group, overview)
                    count += 1
                    seen += 1
                    progress.at("detect" if infer else "draw", seen)

                if single:
                    # The background is made of images from the whole recording.
                    chosen = pipeline.samples(len(inputs), np.prod(cut(inputs[0])[0][1].shape)*areas_in[group])
                    progress.begin(group, background=len(chosen))
                    for number, index in enumerate(chosen, 1):
                        if self.stop_event.is_set():
                            break
                        for stream, tile, _, _ in cut(inputs[index]):
                            pipeline.learn(stream, tile)
                        progress.at("background", number)
                    pipeline.ready(input_fps)
                    transforms.clear()          # stabilization starts again with the first image
                # A rolling three-frame window bounds image/inference memory.
                for source in inputs:
                    if self.stop_event.is_set():
                        break
                    prepared = prepare(source)
                    if pending:
                        prev_source, prev_prepared = pending[0]
                        consume(prev_source, prev_prepared, previous, prepared)
                        previous = prev_prepared
                        pending.clear()
                    pending.append((source, prepared))
                if pending and not self.stop_event.is_set():
                    source, prepared = pending[0]
                    consume(source, prepared, previous, None)
                if deferred:
                    store.commit()
                    waiting = list(trackers)
                    for stream in waiting:
                        if stream in roi_videos:
                            roi_videos[stream].close()
                    recognized = self.recognize({s: (trackers[s], positions[s], roi_videos.get(s)) for s in waiting}, from_video,
                                                lambda *how_far: identified(*how_far, group, len(inputs)))
                    for number, stream in enumerate(waiting):
                        summary_hybrid[stream] = self.finish_stream(stream, trackers[stream], positions.pop(stream), roi_videos.get(stream),
                                                                    recognized.get(stream, (None, {})), videos,
                                                                    lambda k, before=number*len(inputs): progress.at("finish", before+k))
                if single:
                    summary_hybrid.update({stream: pipeline.report(stream) for stream in trackers})
                if not self.stop_event.is_set():
                    finished += areas_in[group]
                    progress.finish(group)
            with store.lock:
                recorded = store.db.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
            if recorded == 0 and not self.stop_event.is_set():
                raise ValueError("No output ROI frames were produced. Check image source and geometry settings.")
        except Exception as caught:
            error = caught
            store.event("analysis_error", {"error": str(caught)})
        finally:
            if reader is not None:
                reader.release()
            summaries = {}
            for video in roi_videos.values():
                try:
                    video.close()
                except Exception as caught:
                    error = error or caught
            for stream, video in videos.items():
                try:
                    summaries[stream] = video.close()
                except Exception as caught:
                    error = error or caught
            progress.at("report", 0)
            summary = {"input_frames": count, "input_root": str(self.root), "videos": summaries, "error": str(error) if error else None,
                       "areas": {"planned": planned, "finished": finished}}
            if summary_hybrid:
                summary["tracking"] = summary_hybrid
            if fixed_counts:
                summary["fixed_number"] = fixed_counts
                # A mistyped ROI name would otherwise silently use the default number.
                summary["unknown_rois"] = [roi for roi in self.config.analysis.animals_by_roi
                                           if not any(names_stream(roi, stream) for stream in fixed_counts)]
                self.status("fixed_number", {"streams": fixed_counts, "unknown_rois": summary["unknown_rois"]})
            store.finish("error" if error else ("cancelled" if self.stop_event.is_set() else "completed"), summary)
            export_excel(store.path, lambda share: progress.at("report", share*progress.report_size))
        if error:
            raise error
        return store.path

    def steps(self, group: str, inputs: list, areas: int, infer: bool, single: bool, deferred: bool) -> dict[str, int]:
        """The number of images every step of a group has to look at, as far as it is known in advance."""
        a, images = self.config.analysis, len(inputs)
        if not infer:
            return {"draw": images}
        steps = {"background": min(images, a.single_samples)} if single else {}
        steps["detect"] = images
        if a.tracker in ("hybrid", "idtracker"):
            from . import engine
            geometry = geometry_override(self.config.geometry, self.config.geometry.per_camera.get(group.split("/")[0], {}))
            names = [group] if areas == 1 and inputs[0].processed else [f"{group}/{name}" for name in cell_names(geometry)]
            from_video, available = "video_frame" in inputs[0].metadata, engine.idtracker_command() is not None
            steps["identify"] = images*sum(not appearance_obstacle(animals_in(a, name), inputs, from_video, available) for name in names)
        if deferred:
            steps["finish"] = images*areas
        return steps

    def recognize(self, streams: dict, from_video: bool, tell=lambda done, total, at_once: None) -> dict:
        """Run idtracker.ai where it can help: {stream: (Appearance or None, report)}."""
        from . import engine
        results, work = {}, {}
        for stream, (tracker, frames, roi_video) in streams.items():
            if not isinstance(tracker, HybridTracker):
                continue
            animals = animals_in(self.config.analysis, stream)
            reason = appearance_obstacle(animals, frames, from_video and roi_video is not None, engine.idtracker_command() is not None)
            if reason:
                results[stream] = None, {"idtracker_skipped": reason}
            else:
                work[stream] = animals, [f[3] for f in frames], roi_video.video_path
        device = resolve_device(self.config.analysis.device)
        progress = {"done": 0, "total": len(work)}

        def run(stream):
            animals, boxes, video = work[stream]
            stage = lambda line="": self.status("tracking_stage", {"stream": stream, "engine": "idtracker.ai", "detail": line, **progress})
            if self.stop_event.is_set():
                return None, {"idtracker_skipped": "cancelled"}
            stage()
            try:
                found, settings = engine.run_idtracker(video, boxes, animals, self.store.path/"idtracker"/stream, stage, self.stop_event, device)
                return found, {"idtracker": {"score": found.score, "accuracy": found.accuracy, "coverage": found.coverage, "reliable": found.reliable,
                                             "settings": {k: v for k, v in settings.items() if k not in ("arena", "trials")}}}
            except engine.Cancelled:
                return None, {"idtracker_skipped": "cancelled"}
            except Exception as caught:
                # One ROI that idtracker.ai cannot handle must not cost the others.
                self.store.event("idtracker_error", {"stream": stream, "error": str(caught)})
                self.status("idtracker_error", {"stream": stream, "error": str(caught)[-600:]})
                return None, {"idtracker_skipped": "failed"}
            finally:
                progress["done"] += 1
                stage()
                tell(progress["done"], len(work), at_once)
        at_once = parallel_recognitions(device) if work else 1
        tell(0, len(work), at_once)
        if work:
            with ThreadPoolExecutor(at_once) as pool:
                results.update(zip(work, pool.map(run, work)))
        return results

    def finish_stream(self, stream, tracker, frames, roi_video, recognized, videos, tell=lambda images: None) -> dict:
        """Second pass over one ROI: decide the identities, store them, draw the video."""
        from . import hybrid
        cfg, store = self.config, self.store
        boxes = [f[3] for f in frames]
        points = [hybrid.centers(b) for b in boxes]
        sizes = np.concatenate([b for b in boxes if len(b)] or [np.zeros((0, 4))])
        body = float(np.median(np.hypot(sizes[:, 2]-sizes[:, 0], sizes[:, 3]-sizes[:, 1]))) if len(sizes) else 0.
        appearance, report = recognized
        report = {"animals": animals_in(cfg.analysis, stream), **report}
        candidates = tracker.candidates if isinstance(tracker, HybridTracker) else {cfg.analysis.tracker: self.stored_ids([f[0] for f in frames])}
        name, links, ids, tables = hybrid.choose(candidates, points, appearance, body, "idtracker" if cfg.analysis.tracker == "idtracker" else "")
        known = [(k["frame"], k["bbox"], k["id"]) for k in cfg.analysis.known_objects if names_stream(k["stream"], stream)]
        ids = hybrid.renumber(links, ids, boxes, known)
        report.update(chosen=name, differences={other: len(hybrid.differences(links, table)) for other, (table, _) in tables.items()
                                                if other not in (name, "ukf")})
        store.candidates(stream, {n: [[f[2], {int(j): i for j, i in zip(row, numbers) if j >= 0}] for f, row in zip(frames, table)]
                                  for n, (table, numbers) in {**tables, name: (links, ids)}.items()})
        recorder = hybrid.TrackRecorder(cfg.analysis.trail_length)
        long_trails = LongTrails(cfg.analysis.trail_length) if cfg.analysis.overlays.get("trails_long") else None
        reader = None
        if cfg.storage.annotated_video:
            drawing = AppConfig.from_dict(cfg.to_dict())
            drawing.capture.mode = "timelapse"
        try:
            for k, (row, timestamp, _, _) in enumerate(frames):
                processed, metadata, ds = store.db.execute("SELECT processed_path,metadata,detections FROM frames WHERE id=?", (row,)).fetchone()
                metadata, ds = json.loads(metadata), json.loads(ds)
                tracks = recorder.frame(ds, [(ids[c], int(j)) for c, j in enumerate(links[k]) if j >= 0], timestamp)
                with store.lock:
                    store.db.execute("UPDATE frames SET detections=?, tracks=? WHERE id=?", (json.dumps(ds, allow_nan=False), json.dumps(tracks, allow_nan=False), row))
                    if k % 200 == 199:
                        store.db.commit()
                tell(k+1)
                if long_trails:
                    long_trails.add(tracks)
                if not cfg.storage.annotated_video or self.stop_event.is_set():
                    continue
                if processed:
                    image = read_image(store.path/processed)
                else:
                    if reader is None:
                        store.commit()
                        reader = cv2.VideoCapture(str(roi_video.video_path))
                    ok, image = reader.read()
                    if not ok:
                        raise ValueError(f"Cannot read frame {k} of {roi_video.video_path}")
                    image = image[:metadata["tile_size"][1], :metadata["tile_size"][0]]
                annotated = render(image, [d for d in ds if d.get("positive", True)], tracks, metadata["elapsed_s"], cfg.analysis)
                if stream not in videos:
                    videos[stream] = VideoSink(store.path/"videos"/stream/"analysis", drawing, (image.shape[1], image.shape[0]))
                videos[stream].write(annotated, timestamp)
        finally:
            store.db.commit()
            if reader is not None:
                reader.release()
        self.status("tracking_result", {"stream": stream, **report})
        return report

    def stored_ids(self, rows) -> list[dict[int, int]]:
        found = []
        for row in rows:
            ds = json.loads(self.store.db.execute("SELECT detections FROM frames WHERE id=?", (row,)).fetchone()[0])
            found.append({i: d["track_id"] for i, d in enumerate(ds) if "track_id" in d})
        return found


def roi_video_config(config: AppConfig, fps: float) -> AppConfig:
    """Visually lossless, one file, one video frame per input frame."""
    cfg = AppConfig.from_dict(config.to_dict())
    cfg.capture.mode = "timelapse"
    s = cfg.storage
    s.video_container, s.video_crf, s.video_bitrate_mbps, s.video_fps, s.segment_s = "mp4", 12, 1000., fps, 1e9
    return cfg


def parallel_recognitions(device: str) -> int:
    """Two ROIs at once finish sooner, but only if the graphics card has room for both."""
    if not device.startswith("cuda"):
        return 1
    try:
        import torch
        return 2 if torch.cuda.mem_get_info(device)[0] > 14e9 and (os.cpu_count() or 1) >= 8 else 1
    except (ImportError, RuntimeError):
        return 1


def appearance_obstacle(animals, frames, is_video, available) -> str:
    """Why idtracker.ai cannot help in this ROI; empty when it can."""
    if animals is None:
        return "number_unknown"
    if animals < 2:
        return "single_animal"
    if not is_video or len(frames) < 300:
        return "needs_longer_video"
    return "" if available else "not_installed"


def redraw_cache(run: Path, config: AppConfig, stop: threading.Event | None = None, status=lambda kind, data: None, streams=None) -> Path:
    output = run/("redraw_"+time.strftime("%Y%m%d_%H%M%S"))
    output.mkdir(exist_ok=False)
    config.save(output/"settings.json", redact=True)
    videos, long_trails = {}, {}
    from .sources import RunImages, settings_of
    images, recorded = RunImages(run), settings_of(run)
    with database(run/"records.sqlite") as db:
        chosen = [r[0] for r in db.execute("SELECT DISTINCT stream FROM frames") if streams is None or r[0] in streams]
        marks = ",".join("?"*len(chosen))
        total = db.execute(f"SELECT COUNT(*) FROM frames WHERE stream IN ({marks})", chosen).fetchone()[0]
        rows = db.execute("SELECT stream,timestamp,processed_path,metadata,detections,tracks FROM frames "
                          f"WHERE stream IN ({marks}) ORDER BY stream,timestamp,id", chosen)
        try:
            for count, (stream, timestamp, path, meta, ds, tracks) in enumerate(rows, 1):
                if stop and stop.is_set():
                    break
                metadata = json.loads(meta)
                detections, track_records = json.loads(ds), json.loads(tracks)
                if config.analysis.overlays.get("trails_long"):
                    length = (recorded or config).analysis.trail_length
                    long_trails.setdefault(stream, LongTrails(length)).add(track_records)
                if config.analysis.redraw_original:
                    original = metadata.get("original_path")
                    if not original:
                        raise ValueError("Original raw image is unavailable for this run")
                    image = read_image(original)
                    inverse = np.linalg.inv(metadata.get("sensor_to_tile", np.eye(3)))
                    detections, track_records = project_overlays(detections, track_records, inverse, (image.shape[1], image.shape[0]))
                else:
                    image = images.read("", path, metadata)
                frame = render(image, [d for d in detections if d.get("positive", True)], track_records, metadata.get("elapsed_s", timestamp), config.analysis)
                if stream not in videos:
                    cfg = AppConfig.from_dict(config.to_dict())
                    cfg.capture.mode = "timelapse"
                    videos[stream] = VideoSink(output/stream/"redraw", cfg, (image.shape[1], image.shape[0]))
                videos[stream].write(frame, timestamp)
                status("redraw_progress", {"current": count, "total": total})
        finally:
            images.close()
            for sink in videos.values():
                sink.close()
    return output


def project_overlays(detections, tracks, inverse, output_size=None):
    ds, ts = deepcopy(detections), deepcopy(tracks)
    def box_in_sensor(box):
        x1, y1, x2, y2 = box
        p = np.array(transform_points([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], inverse))
        return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]
    for d in ds:
        # Full-resolution mask remains stored in tile space; projected polygons
        # are used on originals to avoid silently interpreting its pixel grid.
        if d.get("mask_bits") and output_size is not None:
            mask = cv2.warpPerspective(decode_mask(d["mask_bits"]).astype(np.uint8), np.asarray(inverse, np.float64), output_size, flags=cv2.INTER_NEAREST)
            d["mask_bits"] = encode_mask(mask > 0)
        else:
            d.pop("mask_bits", None)
        d["bbox"] = box_in_sensor(d["bbox"])
        if d.get("polygon"):
            d["polygon"] = transform_points(d["polygon"], inverse)
        if d.get("keypoints"):
            p = np.array(d["keypoints"], float)
            p[:, :2] = transform_points(p[:, :2], inverse)
            d["keypoints"] = p.tolist()
    for t in ts:
        center = [(t["bbox"][0]+t["bbox"][2])/2, (t["bbox"][1]+t["bbox"][3])/2]
        velocity_tip = np.array(center)+t["velocity_px_s"]
        points = np.array(transform_points([center, velocity_tip], inverse))
        t["velocity_px_s"] = (points[1]-points[0]).tolist()
        t["bbox"] = box_in_sensor(t["bbox"])
        for key in ("trail", "trail_long"):
            if t.get(key):
                t[key] = transform_points(t[key], inverse)
    return ds, ts
