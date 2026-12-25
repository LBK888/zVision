"""What did the user open or drop, and which settings follow from it?"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import cv2
import numpy as np

from .runtime import database
from .models import SUFFIXES as MODELS
from .storage import read_image

VIDEOS = (".mp4", ".avi", ".mkv", ".mov", ".m4v", ".wmv", ".webm")
IMAGES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
TABLES = (".xlsx", ".csv", ".tsv", ".txt", ".sqlite", ".db")
PROJECT = ".trackedit.json"
FALLBACK_INTERVAL = 1.0


def classify(path: Path) -> str:
    """model, video, image, photos, run, settings, project, tracks, package (training data) or unknown."""
    path = Path(path)
    name = path.name.lower()
    if path.is_dir():
        if name.endswith("_openvino_model"):
            return "model"
        if (path/"data.yaml").is_file():
            return "package"
        if (path/"records.sqlite").is_file():
            return "run"
        return "photos" if first_image(path) else "unknown"
    if not path.is_file():
        return "unknown"
    if name == "records.sqlite" and (path.parent/"manifest.json").is_file():
        return "run"
    if name.endswith((PROJECT, PROJECT+".autosave")):
        return "project"
    for kind, suffixes in (("model", MODELS), ("video", VIDEOS), ("image", IMAGES), ("tracks", TABLES), ("package", (".zip",))):
        if name.endswith(suffixes):
            return kind
    if name.endswith(".json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return "unknown"
        if isinstance(data, dict) and {"analysis", "cameras", "geometry"} & set(data):
            return "settings"
    return "unknown"


def first_image(folder: Path) -> Path | None:
    from .analysis import natural_key
    here = sorted((p for p in folder.iterdir() if p.suffix.lower() in IMAGES), key=natural_key)
    if here:
        return here[0]
    return next((p for p in folder.rglob("*") if p.suffix.lower() in IMAGES), None)


@dataclass
class Source:
    path: Path
    kind: str                       # video, photos or run
    count: int = 0
    size: tuple[int, int] = (0, 0)
    interval_s: float = FALLBACK_INTERVAL
    # video: frame rate; name: Unix time in file names; exif, file: photo or file
    # times; recorded: from the experiment; unknown: could not be determined
    basis: str = "unknown"
    files: list[Path] = field(default_factory=list)
    note: str = ""
    whole = False                   # an experiment with complete images that are not divided yet

    def read(self, index: int) -> np.ndarray:
        index = min(max(0, index), max(0, self.count-1))
        if self.kind == "video":
            if self.__dict__.get("reader") is None:
                self.reader = cv2.VideoCapture(str(self.path))
            if int(self.reader.get(cv2.CAP_PROP_POS_FRAMES)) != index:
                self.reader.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = self.reader.read()
            if not ok:
                raise ValueError(f"Cannot read frame {index} of {self.path.name}")
            return image
        return read_image(self.files[index])

    def close(self):
        if self.__dict__.get("reader") is not None:
            self.reader.release()
            self.reader = None

    def samples(self, count: int) -> list[int]:
        # Not the very ends: recordings often start or stop with a hand in view.
        if self.count <= count:
            return list(range(self.count))
        return sorted({int(i) for i in np.linspace(.03*self.count, .97*self.count-1, count)})


def inspect(path: Path) -> Source:
    path = Path(path).resolve()
    kind = classify(path)
    if kind == "image":
        kind, path = "photos", path.parent
    if kind == "run":
        return inspect_run(path if path.is_dir() else path.parent)
    if kind == "video":
        reader = cv2.VideoCapture(str(path))
        try:
            count, fps = int(reader.get(cv2.CAP_PROP_FRAME_COUNT)), float(reader.get(cv2.CAP_PROP_FPS))
            size = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)), int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not reader.isOpened() or count < 1 or min(size) < 1:
                raise ValueError(f"Cannot open video: {path.name}")
        finally:
            reader.release()
        known = np.isfinite(fps) and 0 < fps < 100000
        return Source(path, "video", count, size, 1/fps if known else FALLBACK_INTERVAL, "video" if known else "unknown")
    if kind != "photos":
        raise ValueError(f"No video or photos: {path}")
    from .analysis import discover_sequences
    groups = discover_sequences(path, FALLBACK_INTERVAL)
    frames = max(groups.values(), key=len)
    files = [f.path for f in frames]
    height, width = read_image(files[0]).shape[:2]
    interval, basis = photo_interval(frames)
    return Source(path, "photos", len(files), (width, height), interval, basis, files, "" if len(groups) == 1 else ", ".join(sorted(groups)))


def photo_interval(frames) -> tuple[float, str]:
    """Median spacing from file names, then photo times, then file times. Never zero."""
    if len(frames) < 2:
        return FALLBACK_INTERVAL, "unknown"
    if frames[0].metadata.get("timestamp_basis") == "filename_unix":
        spacing = usable_spacing([f.timestamp for f in frames])
        if spacing:
            return spacing, "name"
    chosen = frames[:200]
    for basis, moment in (("exif", photo_time), ("file", lambda p: p.stat().st_mtime)):
        times = [moment(f.path) for f in chosen]
        if all(t is not None for t in times):
            spacing = usable_spacing(times)
            if spacing:
                return spacing, basis
    return FALLBACK_INTERVAL, "unknown"


def usable_spacing(times) -> float | None:
    steps = np.diff(np.asarray(times, float))
    # Copied or edited files get new times: then the order no longer matches.
    if not len(steps) or (steps < 0).mean() > .1:
        return None
    middle = float(np.median(steps))
    if middle <= 0:
        # Files written within the same clock tick: use the average instead.
        middle = float((times[-1]-times[0])/len(steps))
    return round(middle, 3) if middle >= .001 else None


def photo_time(path: Path) -> float | None:
    try:
        from PIL import Image
        with Image.open(path) as image:
            exif = image.getexif().get_ifd(0x8769)
        text = exif.get(0x9003)
        if not text:
            return None
        from datetime import datetime
        fraction = str(exif.get(0x9291) or "").strip()
        return datetime.strptime(text, "%Y:%m:%d %H:%M:%S").timestamp()+(float("0."+fraction) if fraction.isdigit() else 0.)
    except Exception:
        return None


def inspect_run(run: Path) -> Source:
    with database(run/"records.sqlite") as db:
        rows = db.execute("SELECT stream,timestamp,raw_path,processed_path,json_extract(metadata,'$.video_path'),json_extract(metadata,'$.video_frame'),"
                          "json_extract(metadata,'$.tile_size'),json_extract(metadata,'$.sensor_to_tile'),json_extract(metadata,'$.whole_view') FROM frames "
                          "ORDER BY stream,timestamp,id").fetchall()
    streams: dict[str, list] = {}
    for stream, timestamp, raw, processed, video, number, size, matrix, _ in rows:
        if not (raw or processed or video):
            continue                            # a video with fewer frames per second than the camera leaves some out
        streams.setdefault(stream, []).append((timestamp, raw, processed, {
            "video_path": video, "video_frame": number, "tile_size": json.loads(size) if size else None,
            "sensor_to_tile": json.loads(matrix) if matrix else None}))
    if not streams:
        raise ValueError(f"No saved images in {run.name}")
    return RunSource(run, streams, max(streams, key=lambda s: len(streams[s])), bool(rows[0][8]))


class RunSource(Source):
    """Every stream (camera, target, ROI) of an experiment. The images are already cropped,
    unless the whole view was recorded: then every stream is a camera."""
    def __init__(self, run: Path, streams: dict[str, list], stream: str, whole=False):
        super().__init__(run, "run")
        self.streams, self.whole = streams, whole
        self.choose(stream)

    def choose(self, stream: str) -> None:
        self.stream, rows = stream, self.streams[stream]
        self.count = len(rows)
        spacing = usable_spacing([r[0] for r in rows[:500]]) if len(rows) > 1 else None
        self.interval_s, self.basis = spacing or FALLBACK_INTERVAL, "recorded" if spacing else "unknown"
        image = self.read(0)
        self.size = image.shape[1], image.shape[0]

    def read(self, index: int, stream: str = "") -> np.ndarray:
        rows = self.streams[stream or self.stream]
        _, raw, processed, place = rows[min(max(0, index), len(rows)-1)]
        images = RunImages(self.path)
        try:
            image = images.read(raw, processed, place)
        finally:
            images.close()
        if raw and not processed and place["sensor_to_tile"] and place["tile_size"]:
            image = cv2.warpPerspective(image, np.asarray(place["sensor_to_tile"], float), tuple(place["tile_size"]))
        return image


class RunImages:
    """Reads the image behind a stored frame, whether it was saved as a photo or in a video."""
    def __init__(self, run: Path):
        self.run, self.path, self.reader = Path(run), None, None

    def read(self, raw: str, processed: str, metadata: dict) -> np.ndarray:
        if processed or raw:
            return read_image(self.run/(processed or raw))
        if not metadata.get("video_path"):
            raise ValueError("The image of this frame was not saved")
        path, index = self.run/metadata["video_path"], metadata["video_frame"]
        if path != self.path:
            self.close()
            self.path, self.reader = path, cv2.VideoCapture(str(path))
        if int(self.reader.get(cv2.CAP_PROP_POS_FRAMES)) != index:
            self.reader.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = self.reader.read()
        if not ok:
            raise ValueError(f"Cannot decode frame {index} of {path}")
        width, height = metadata.get("tile_size") or (image.shape[1], image.shape[0])
        matrix = metadata.get("sensor_to_tile")
        if matrix and (image.shape[1]-width > 1 or image.shape[0]-height > 1):
            # Videos made without tracking refer to the complete video they were cut from.
            image = cv2.warpPerspective(image, np.asarray(matrix, float), (width, height))
            if metadata.get("valid_region_bits"):
                from .analysis import decode_mask
                image[~decode_mask(metadata["valid_region_bits"])] = 0
        return image[:height, :width]           # encoders add a line to an odd size

    def close(self):
        if self.reader is not None:
            self.reader.release()
        self.path = self.reader = None


def settings_of(run: Path):
    """The settings an experiment was made with, or None if they cannot be read."""
    from .config import AppConfig
    try:
        return AppConfig.load(Path(run)/"settings.json")
    except (OSError, ValueError, KeyError, TypeError):
        return None


def manifest_of(run: Path) -> dict:
    try:
        data = json.loads((Path(run)/"manifest.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def unfinished(manifest: dict) -> tuple[int, int] | None:
    """(finished, planned) areas of an analysis that was stopped or failed."""
    areas = (manifest.get("summary") or {}).get("areas") or {}
    if manifest.get("kind") != "analysis" or manifest.get("state") in ("completed", "running"):
        return None
    if areas:
        return areas["finished"], areas["planned"]
    return (0, 0)                   # stopped by a version before 0.5, which did not count them


def made_from(run: Path, folder: Path) -> list[Path]:
    """Analyses in the folder that used this experiment as their input."""
    run = Path(run).resolve()
    found = []
    for path in Path(folder).iterdir() if Path(folder).is_dir() else ():
        origin = (manifest_of(path).get("summary") or {}).get("input_root") if (path/"records.sqlite").is_file() else None
        if origin and path.resolve() != run and Path(origin) == run:
            found.append(path)
    return found


def recent_runs(folder: Path, limit=30) -> list[tuple[Path, str]]:
    """Newest experiments first, as (folder, kind)."""
    if not Path(folder).is_dir():
        return []
    found = []
    for path in sorted((p for p in Path(folder).iterdir() if (p/"records.sqlite").is_file()), key=lambda p: p.name, reverse=True)[:limit]:
        try:
            found.append((path, json.loads((path/"manifest.json").read_text(encoding="utf-8")).get("kind", "")))
        except (OSError, ValueError):
            continue
    return found
