"""Load one ROI of an analysis for editing, and write the corrections back."""
from __future__ import annotations

import json
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .. import hybrid
from ..runtime import database
from ..sources import RunImages
from .model import HUMAN, INTERP, TRACKER, Box, TrackDoc
from .qc import Issue
from .text import say
from .video import FrameReader, to_qimage

# Added by an earlier correction; replaced as a whole by the next one.
ADDED = {"human": HUMAN, "interpolated": INTERP}
NAMES = {"idtracker": "idtracker.ai", "ukf": "UKF", "sort": "SORT", "bytetrack": "ByteTrack"}
TRANSLATED = {"fixed": {"zh_TW": "固定隻數", "en": "Fixed number", "ja": "固定個体数"},
              "single": {"zh_TW": "單物體(無AI)", "en": "Single object (no AI)", "ja": "単一物体（AI 不使用）"}}


def engine_name(key: str) -> str:
    from . import text
    known = TRANSLATED.get(key, {})
    return NAMES.get(key) or known.get(text.language) or known.get("en", key)


class RunReader(FrameReader):
    """Frames of one ROI, stored either as photos or inside videos."""
    def __init__(self, run: Path, places: list[tuple[str, str, dict]], fps: float):
        super().__init__()
        self.images, self.places = RunImages(run), places
        self.n, self.fps = len(places), fps
        self.h, self.w = self.images.read(*places[0]).shape[:2]

    def _decode(self, f: int):
        try:
            return to_qimage(self.images.read(*self.places[f]))
        except (OSError, ValueError):
            return None

    def release(self) -> None:
        self.images.close()


@dataclass
class RunTracks:
    run: Path
    stream: str
    rows: list[int]                                     # database id of every frame
    sequences: list[int]
    timestamps: list[float]
    detections: list[tuple[int, int]]                   # Box.row -> (frame, index in that frame)
    doc: TrackDoc
    chosen: str = ""
    candidates: dict[str, np.ndarray] = field(default_factory=dict)       # engine -> links table
    boxes: list[Box] = field(default_factory=list)      # of `detections`
    animals: int | None = None

    def links(self, doc: TrackDoc) -> tuple[np.ndarray, list[int]]:
        ids = list(doc.tracks)
        table = np.full((len(self.rows), len(ids)), -1)
        for k, t in enumerate(ids):
            for f, b in doc.tracks[t].items():
                if b.row >= 0:
                    table[f, k] = self.detections[b.row][1]
        return table, ids

    def disagreements(self, doc: TrackDoc) -> list[Issue]:
        """Moments where another tracker exchanged animals and the edited result did not."""
        found = []
        if not self.candidates or not doc.tracks:
            return found
        main, ids = self.links(doc)
        for name, other in self.candidates.items():
            # UKF gives up whenever a track breaks, so its differences are not evidence.
            if name in (self.chosen, "ukf"):
                continue
            for event in hybrid.differences(main, other):
                frame, who = event["frame"], [ids[k] for k in event["identities"]]
                box = next((doc.tracks[t][frame] for t in who if frame in doc.tracks[t]), None)
                if box is None:
                    continue
                pair = len(who) == 2
                text = say("d_disagree", name=engine_name(name), a=who[0], b=who[1]) if pair else \
                    say("d_disagree_one", name=engine_name(name), a=who[0])
                found.append(Issue("DISAGREE", frame, who[0], box.cx, box.cy, text, end=event["last_agreed"], other=who[1] if pair else -1,
                                   action="swap" if pair else "", engine=name))
        return found

    def result_of(self, name: str) -> dict[int, dict[int, Box]]:
        where = {place: row for row, place in enumerate(self.detections)}
        tracks = {}
        table = self.candidates[name]
        for k in range(table.shape[1]):
            tracks[k+1] = {int(f): self.boxes[where[(int(f), int(table[f, k]))]] for f in np.flatnonzero(table[:, k] >= 0)
                           if (int(f), int(table[f, k])) in where}
        return tracks


def streams(run: Path) -> list[str]:
    with database(run/"records.sqlite") as db:
        return [r[0] for r in db.execute("SELECT stream FROM frames WHERE detections != '[]' GROUP BY stream ORDER BY stream")]


def differences(run: Path) -> dict[str, int]:
    """How many moments the trackers disagreed about, for every ROI that has any."""
    try:
        reports = json.loads((run/"manifest.json").read_text(encoding="utf-8"))["summary"]["tracking"]
        counts = {stream: sum((r.get("differences") or {}).values()) for stream, r in reports.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}
    return {stream: n for stream, n in counts.items() if n}


def load(run: Path, stream: str) -> tuple[RunTracks, RunReader]:
    with database(run/"records.sqlite") as db:
        frames = db.execute("SELECT id,sequence,timestamp,raw_path,processed_path,json_extract(metadata,'$.video_path'),"
                            "json_extract(metadata,'$.video_frame'),json_extract(metadata,'$.tile_size') FROM frames WHERE stream=? "
                            "ORDER BY timestamp,id", (stream,)).fetchall()
        objects = db.execute("SELECT f.id,d.key,json_extract(d.value,'$.bbox'),json_extract(d.value,'$.confidence'),"
                             "json_extract(d.value,'$.track_id'),json_extract(d.value,'$.source') FROM frames f, json_each(f.detections) d "
                             "WHERE f.stream=? ORDER BY f.timestamp,f.id,d.key", (stream,)).fetchall()
        stored = []
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='candidates'").fetchone():
            stored = db.execute("SELECT engine,frames FROM candidates WHERE stream=?", (stream,)).fetchall()
    if not frames or not objects:
        raise ValueError(say("no_tracks"))
    position = {row[0]: f for f, row in enumerate(frames)}
    detections, boxes, tracks = [], [], {}
    for row, index, bbox, confidence, identity, source in objects:
        f, src = position[row], ADDED.get(source, TRACKER)
        box = Box(*json.loads(bbox), confidence, src, len(detections) if src == TRACKER else -1)
        if src == TRACKER:
            detections.append((f, index))
            boxes.append(box)
        if identity is not None:
            tracks.setdefault(identity, {})[f] = box
    timestamps = [row[2] for row in frames]
    places = [(raw, processed, {"video_path": video, "video_frame": number, "tile_size": json.loads(size) if size else None})
              for _, _, _, raw, processed, video, number, size in frames]
    step = float(np.median(np.diff(timestamps))) if len(timestamps) > 1 else 0.
    result = RunTracks(run, stream, [r[0] for r in frames], [r[1] for r in frames], timestamps, detections, TrackDoc(tracks), boxes=boxes)
    for engine, text in stored:
        table = [{int(j): i for j, i in found.items()} for _, found in json.loads(text)]
        if len(table) == len(frames):
            result.candidates[engine] = hybrid.links_from_ids(table)[0]
    try:
        report = json.loads((run/"manifest.json").read_text(encoding="utf-8"))["summary"]["tracking"][stream]
        result.chosen, result.animals = report["chosen"], report["animals"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return result, RunReader(run, places, 1/step if step > 0 else 30.)


def apply(result: RunTracks, doc: TrackDoc, trail_length: int = 60) -> None:
    """Store the corrected tracks in the experiment. The detections themselves are kept."""
    per_frame: dict[int, list[tuple[int, Box]]] = {}
    for t, boxes in doc.tracks.items():
        for f, b in boxes.items():
            per_frame.setdefault(f, []).append((t, b))
    recorder = hybrid.TrackRecorder(trail_length)
    names = {source: name for name, source in ADDED.items()}
    labels: Counter = Counter()
    db = sqlite3.connect(result.run/"records.sqlite", timeout=30)
    try:
        db.execute("BEGIN IMMEDIATE")
        for f, row in enumerate(result.rows):
            text, matrix = db.execute("SELECT detections,json_extract(metadata,'$.sensor_to_tile') FROM frames WHERE id=?", (row,)).fetchone()
            ds = [d for d in json.loads(text) if d.get("source") not in ADDED]
            labels.update(d["label"] for d in ds)
            owned = []
            for t, b in per_frame.get(f, ()):
                if b.row >= 0:
                    owned.append((t, result.detections[b.row][1]))
                    continue
                corners = [[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]]
                added = {"label": labels.most_common(1)[0][0] if labels else "object", "class_id": -1, "bbox": list(b[:4]), "confidence": b.conf,
                         "model": "manual", "task": "manual", "positive": True, "source": names[b.src], "area_px2": None}
                if matrix:
                    from ..geometry import transform_points
                    added["sensor_corners"] = transform_points(corners, np.linalg.inv(json.loads(matrix)))
                owned.append((t, len(ds)))
                ds.append(added)
            tracks = recorder.frame(ds, owned, result.timestamps[f])
            db.execute("UPDATE frames SET detections=?, tracks=? WHERE id=?", (json.dumps(ds, allow_nan=False), json.dumps(tracks, allow_nan=False), row))
        db.execute("INSERT INTO events(utc,kind,payload) VALUES(?,?,?)", (
            datetime.now(timezone.utc).isoformat(), "tracks_corrected", json.dumps({"stream": result.stream, "edits": doc.log}, ensure_ascii=False)))
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def rebuild(run: Path, stream: str, config, stop: threading.Event | None = None, status=lambda kind, data: None) -> Path:
    """Bring the report and the overlay video in line with corrected tracks."""
    from ..analysis import redraw_cache
    from ..storage import export_excel
    export_excel(run)
    return redraw_cache(run, config, stop, status, streams=[stream])
