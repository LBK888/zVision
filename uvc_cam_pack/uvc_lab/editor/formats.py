"""
Import / export. The imported file is never written to; edits live in a project
file, and exports are new files.

Import   locomotion_results*.xlsx (yolo_tracker_GUI), any CSV/XLSX with frame/id/box
         columns, records.sqlite of zVision Lab, MOTChallenge gt.txt
Export   the same XLSX layout with kinematics recomputed, CSV,
         MOTChallenge text
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .model import SOURCE_NAMES, TRACKER, Arena, Box, TrackDoc
from .qc import assign_arena
from ..runtime import database
from .text import say

PROJECT_SUFFIX = ".trackedit.json"
ALL_STREAMS = "*"             # every ROI of one video together
_ALIASES = {
    "frame": ["frame_id", "frame", "frame_idx", "frame_number", "sequence"],
    "id": ["object_id", "track_id", "id", "track"],
    "conf": ["confidence", "conf", "score"],
    **{k: [k, f"{k}_px"] for k in ("x1", "y1", "x2", "y2")},
}


# --------------------------------------------------------------------- import

def load_tracks(path: str, stream: str | None = None) -> tuple[TrackDoc, pd.DataFrame | None]:
    """Returns the editable document and the original table (None if it had no table)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".sqlite", ".db"):
        table = _read_uvc(p, stream)
    elif ext == ".txt":
        table = pd.read_csv(p, header=None).iloc[:, :7]
        table.columns = ["frame_id", "object_id", "x1", "y1", "w", "h", "confidence"]
        table["frame_id"] -= 1                                # MOTChallenge counts from 1
        table["x2"], table["y2"] = table.x1 + table.w, table.y1 + table.h
    elif ext in (".xlsx", ".xlsm"):
        table = pd.read_excel(p)
    else:
        table = pd.read_csv(p, sep="\t" if ext == ".tsv" else ",")

    lower = {str(c).lower(): c for c in table.columns}
    col = {k: next((lower[a] for a in names if a in lower), None) for k, names in _ALIASES.items()}
    missing = [k for k, c in col.items() if c is None and k != "conf"]
    if missing:
        raise ValueError(say("no_columns", missing=missing, columns=list(table.columns)))

    table = table.dropna(subset=[col[k] for k in ("frame", "id", "x1", "y1", "x2", "y2")]).reset_index(drop=True)
    n = len(table)
    conf = table[col["conf"]].to_numpy(float) if col["conf"] else np.ones(n)
    tracks: dict[int, dict[int, Box]] = {}
    dup = 0
    for i, (f, t, x1, y1, x2, y2, c) in enumerate(zip(
            table[col["frame"]].astype(int).tolist(), table[col["id"]].astype(int).tolist(),
            *(table[col[k]].astype(float).tolist() for k in ("x1", "y1", "x2", "y2")), conf.tolist())):
        track = tracks.setdefault(t, {})
        dup += f in track
        track[f] = Box(x1, y1, x2, y2, c, TRACKER, i)
    if dup:
        raise ValueError(say("duplicates", n=dup))
    return TrackDoc(tracks), table


def uvc_streams(path: str) -> list[str]:
    with _ro(path) as db:
        return [r[0] for r in db.execute("SELECT DISTINCT stream FROM frames ORDER BY stream")]


def _ro(path):
    return database(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)


def _read_uvc(path: Path, stream: str | None) -> pd.DataFrame:
    """One stream, or every ROI of one video together with ids made unique across ROIs."""
    streams = uvc_streams(path)
    if stream is None and len(streams) != 1:
        raise ValueError(say("choose_stream") + " " + ", ".join(streams))
    if stream != ALL_STREAMS:
        streams = [stream or streams[0]]
    rows, videos, offset = [], set(), 0
    with _ro(path) as db:
        for name in streams:
            part = _uvc_rows(db, name, videos)
            rows += [(f, offset + t, *rest) for f, t, *rest in part]
            offset = max((r[1] for r in rows), default=0)
    if len(videos) > 1:
        raise ValueError(say("many_videos"))
    return pd.DataFrame(rows, columns=["frame_id", "object_id", "x1", "y1", "x2", "y2", "confidence"])


def _uvc_rows(db, stream: str, videos: set) -> list[tuple]:
    rows = []
    for seq, meta, tracks in db.execute(
            "SELECT sequence, metadata, tracks FROM frames WHERE stream=? ORDER BY sequence", (stream,)):
        meta = json.loads(meta or "{}")
        # boxes are stored in ROI-tile pixels; the video being annotated is not cropped
        # Since 0.4 every ROI also has its own video; input_path names the original one.
        videos.add(meta.get("input_path") or meta.get("video_path", ""))
        to_video = np.linalg.inv(np.array(meta.get("sensor_to_tile", np.eye(3)), dtype=float))
        for t in json.loads(tracks):
            x1, y1, x2, y2 = t["bbox"]
            q = to_video @ np.array([[x1, x2, x2, x1], [y1, y1, y2, y2], [1, 1, 1, 1]], dtype=float)
            q = q[:2] / q[2]
            rows.append((meta.get("source_video_frame", meta.get("video_frame", seq)), t["id"], *q.min(1), *q.max(1), t["confidence"]))
    return rows


# -------------------------------------------------------------------- project

def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def save_project(path: str, doc: TrackDoc, info: dict) -> None:
    data = {
        "format": 1, **info,
        "arenas": [list(a) for a in doc.arenas], "reviewed": [list(r) for r in doc.reviewed],
        "next_id": doc.next_id, "log": doc.log,
        "tracks": {str(t): [[f, *(round(v, 2) for v in b[:4]), round(b.conf, 4), b.src, b.row]
                            for f, b in sorted(boxes.items())] for t, boxes in doc.tracks.items()},
    }
    # write-then-rename: a crash mid-save must not destroy the previous project
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def load_project(path: str) -> tuple[TrackDoc, dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    doc = TrackDoc({int(t): {int(r[0]): Box(*r[1:6], int(r[6]), int(r[7])) for r in rows}
                    for t, rows in data.pop("tracks").items()})
    doc.arenas = tuple(Arena(*a) for a in data.pop("arenas"))
    doc.reviewed = tuple(tuple(r) for r in data.pop("reviewed"))
    doc.next_id = data.pop("next_id")
    doc.log = data.pop("log")
    return doc, data


# --------------------------------------------------------------------- export

def to_table(doc: TrackDoc, reviewed_only: bool = False) -> pd.DataFrame:
    """
    One row per box, kinematics recomputed from the edited tracks. Definitions were
    recovered from, and checked against, an unedited yolo_tracker_GUI export: angles in
    degrees, speed in px/frame.
    """
    rows = [(f, t, *b) for t in sorted(doc.tracks) for f, b in sorted(doc.tracks[t].items())]
    d = pd.DataFrame(rows, columns=["frame_id", "object_id", "x1", "y1", "x2", "y2", "confidence", "src", "row"])
    d["source"] = d.pop("src").map(SOURCE_NAMES)
    d["cx"], d["cy"] = (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2
    k = assign_arena(d[["cx", "cy"]].to_numpy(float), doc.arenas) if len(d) else []
    d["arena"] = [(doc.arenas[i].name or f"W{i + 1}") if doc.arenas and i >= 0 else "" for i in k]

    g = d.groupby("object_id")
    d["hits"] = g.cumcount() + 1
    d["dt"] = g.frame_id.diff().fillna(0).astype(int)
    d["dx"], d["dy"] = g.cx.diff().fillna(0), g.cy.diff().fillna(0)
    dt = d.dt.where(d.dt > 0)
    d["speed"] = (np.hypot(d.dx, d.dy) / dt).fillna(0)
    d["track_angle"] = np.degrees(np.arctan2(d.dy, d.dx))
    turn = (g.track_angle.diff() + 180) % 360 - 180
    d["angular_velocity"] = (turn / dt).fillna(0)
    g = d.groupby("object_id")
    d["acceleration"] = (g.speed.diff() / dt).fillna(0)
    d["angular_acceleration"] = (g.angular_velocity.diff() / dt).fillna(0)
    d["dispersion"] = (d.cx - g.cx.transform("first")) ** 2 + (d.cy - g.cy.transform("first")) ** 2
    d["prev_row"] = g.row.shift().fillna(-1).astype(int)
    if reviewed_only:                 # filtered last, so the first kept row keeps its real speed
        d = d[[doc.is_reviewed(f) for f in d.frame_id]].reset_index(drop=True)
    return d


# per-detection columns that stay valid whatever track the detection ends up in
_CARRY = ["class_id", "particle_angle"]
# depend on tracker internals or on unrecovered formulas: valid only where nothing changed
_UNCHANGED_ONLY = ["pred_x", "pred_y", "meander_index", "is_stopped", "stopped_frames_count",
                   "path_particle_angle_diff"]


def export_xlsx(path: str, doc: TrackDoc, original: pd.DataFrame | None, reviewed_only: bool = False) -> pd.DataFrame:
    d = to_table(doc, reviewed_only)
    if original is not None and len(d):
        has = d.row >= 0
        src = original.iloc[d.row.where(has, 0)].reset_index(drop=True)
        # cumulative columns survive only while the track's whole history is as imported
        cols = {str(c).lower(): c for c in original.columns}
        fcol, icol = (next(cols[a] for a in _ALIASES[k] if a in cols) for k in ("frame", "id"))
        by_track = original.sort_values([icol, fcol])
        prev = pd.Series(by_track.index, index=by_track.index).groupby(by_track[icol]).shift().fillna(-1)
        same = has & (d.prev_row == prev.reindex(d.row).fillna(-2).to_numpy())
        same = same.groupby(d.object_id).cummin()
        for cols, keep in ((_CARRY, has), (_UNCHANGED_ONLY, same)):
            for c in cols:
                if c in src:
                    d[c] = src[c].where(keep)
        lead = [c for c in original.columns if c in d]
        d = d[lead + [c for c in d if c not in lead]]
    d = d.drop(columns=["row", "prev_row"])

    g = d.groupby("object_id")
    summary = g.agg(first_frame=("frame_id", "min"), last_frame=("frame_id", "max"), n_boxes=("frame_id", "size"),
                    arena=("arena", lambda s: s.mode().iat[0]), mean_speed_px_per_frame=("speed", "mean")).reset_index()
    for name in SOURCE_NAMES.values():
        summary[f"n_{name}"] = g.source.apply(lambda s, n=name: int((s == n).sum())).to_numpy()
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        d.to_excel(w, sheet_name="Sheet1", index=False)
        summary.to_excel(w, sheet_name="Tracks", index=False)
        pd.DataFrame(doc.log, columns=["time", "edit"]).to_excel(w, sheet_name="EditLog", index=False)
    return d


def export_csv(path: str, doc: TrackDoc, reviewed_only: bool = False) -> pd.DataFrame:
    d = to_table(doc, reviewed_only).rename(columns={"frame_id": "frame", "object_id": "track_id", "cx": "x", "cy": "y"})
    d = d[["frame", "track_id", "x", "y", "x1", "y1", "x2", "y2", "confidence", "source", "arena"]]
    d.sort_values(["frame", "track_id"]).to_csv(path, index=False)
    return d


def export_mot(path: str, doc: TrackDoc, reviewed_only: bool = False) -> pd.DataFrame:
    d = to_table(doc, reviewed_only).sort_values(["frame_id", "object_id"])
    out = pd.DataFrame({"f": d.frame_id + 1, "id": d.object_id, "x": d.x1, "y": d.y1,
                        "w": d.x2 - d.x1, "h": d.y2 - d.y1, "c": 1, "cls": 1, "vis": 1})
    out.round(2).to_csv(path, index=False, header=False)
    return out
