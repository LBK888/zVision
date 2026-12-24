"""
Editable track store. No Qt in here, so every edit can be unit-tested.

A track is a dict {frame: Box}. Edits never mutate a stored dict: each one builds
replacement dicts and hands them to `_commit`, which records before/after for undo.
That makes undo a pointer swap and rules out half-applied edits.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import NamedTuple

import numpy as np

from .text import say

TRACKER, HUMAN, INTERP = 0, 1, 2
SOURCE_NAMES = {TRACKER: "tracker", HUMAN: "human", INTERP: "interpolated"}


class Box(NamedTuple):
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0
    src: int = HUMAN
    row: int = -1          # row in the imported table, -1 when it has none

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2


class Arena(NamedTuple):
    """A region an animal cannot leave (a well, a tank). Circle in image pixels."""
    cx: float
    cy: float
    r: float
    name: str = ""


class EditError(ValueError):
    """The requested edit makes no sense on the current tracks."""


class MergeConflict(EditError):
    def __init__(self, a: int, b: int, frames: list[int]):
        super().__init__(say("conflict", a=a, b=b, n=len(frames)))
        self.frames = frames


@dataclass
class _Edit:
    label: str
    before: dict[int, dict | None]
    after: dict[int, dict | None]
    meta_before: tuple
    meta_after: tuple
    when: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class TrackDoc:
    def __init__(self, tracks: dict[int, dict[int, Box]] | None = None):
        self.tracks: dict[int, dict[int, Box]] = {t: dict(b) for t, b in (tracks or {}).items() if b}
        self.arenas: tuple[Arena, ...] = ()
        self.reviewed: tuple[tuple[int, int], ...] = ()     # inclusive, disjoint, sorted
        self.next_id = max(self.tracks, default=0) + 1
        self.log: list[dict] = []
        self.version = 0
        self._undo: list[_Edit] = []
        self._redo: list[_Edit] = []
        self._batch: _Edit | None = None
        self._arrays: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._by_frame: dict[int, dict[int, Box]] = {}
        for t, boxes in self.tracks.items():
            self._index(t, boxes)

    # ---------------------------------------------------------------- queries

    def at(self, frame: int) -> dict[int, Box]:
        return self._by_frame.get(frame, {})

    def arrays(self, tid: int) -> tuple[np.ndarray, np.ndarray]:
        """(frames sorted, boxes as (n, 4)) for one track, cached until it changes."""
        if tid not in self._arrays:
            boxes = self.tracks[tid]
            frames = np.array(sorted(boxes), dtype=np.int64)
            self._arrays[tid] = frames, np.array([boxes[f][:4] for f in frames.tolist()], dtype=float)
        return self._arrays[tid]

    def centers(self, tid: int) -> tuple[np.ndarray, np.ndarray]:
        frames, b = self.arrays(tid)
        return frames, np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]

    def last_frame(self) -> int:
        return max(self._by_frame, default=0)

    def body_length(self) -> float:
        """Median box diagonal: the only size reference available without a midline."""
        if not self.tracks:
            return 60.0
        b = np.concatenate([self.arrays(t)[1] for t in self.tracks])
        return float(np.median(np.hypot(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])))

    def is_reviewed(self, frame: int) -> bool:
        return any(a <= frame <= b for a, b in self.reviewed)

    # ------------------------------------------------------------------ edits

    def cut(self, tid: int, frame: int) -> int:
        """Frames >= `frame` become a new track. Returns its id."""
        boxes = self._get(tid)
        head = {f: b for f, b in boxes.items() if f < frame}
        tail = {f: b for f, b in boxes.items() if f >= frame}
        if not head or not tail:
            raise EditError(say("bad_cut"))
        new = self._new_id()
        self._commit(say("cut", t=tid, f=frame, new=new), {tid: head, new: tail})
        return new

    def split_out(self, tid: int, a: int, b: int) -> int:
        """Move frames a..b out into their own track, keeping both sides as `tid`."""
        boxes = self._get(tid)
        mid = {f: x for f, x in boxes.items() if a <= f <= b}
        rest = {f: x for f, x in boxes.items() if not a <= f <= b}
        if not mid or not rest:
            raise EditError(say("bad_split"))
        new = self._new_id()
        self._commit(say("split", t=tid, a=a, b=b, new=new), {tid: rest, new: mid})
        return new

    def delete_range(self, tid: int, a: int, b: int) -> None:
        boxes = self._get(tid)
        gone = [f for f in boxes if a <= f <= b]
        if not gone:
            raise EditError(say("bad_range", t=tid))
        rest = {f: x for f, x in boxes.items() if not a <= f <= b}
        self._commit(say("delete_range", t=tid, a=min(gone), b=max(gone)), {tid: rest or None})

    def trim_before(self, tid: int, frame: int) -> None:
        self.delete_range(tid, -1, frame - 1)

    def trim_after(self, tid: int, frame: int) -> None:
        self.delete_range(tid, frame + 1, 1 << 60)

    def delete_track(self, tid: int) -> None:
        self._get(tid)
        self._commit(say("delete_track", t=tid), {tid: None})

    def merge(self, a: int, b: int, prefer: int | None = None) -> None:
        """b joins a. Where both exist, `prefer` names the id whose box wins."""
        if a == b:
            raise EditError(say("bad_same"))
        A, B = self._get(a), self._get(b)
        clash = sorted(A.keys() & B.keys())
        if clash and prefer is None:
            raise MergeConflict(a, b, clash)
        self._commit(say("merge", a=a, b=b), {a: {**A, **B} if prefer == b else {**B, **A}, b: None})

    def swap(self, a: int, b: int, frame: int) -> None:
        """Exchange the two identities from `frame` onward: the fix for an ID switch."""
        if a == b:
            raise EditError(say("bad_same"))
        A, B = self._get(a), self._get(b)
        na = {f: x for f, x in A.items() if f < frame} | {f: x for f, x in B.items() if f >= frame}
        nb = {f: x for f, x in B.items() if f < frame} | {f: x for f, x in A.items() if f >= frame}
        if na == A:
            raise EditError(say("bad_swap", f=frame))
        self._commit(say("swap", a=a, b=b, f=frame), {a: na or None, b: nb or None})

    def renumber(self, tid: int, new: int) -> None:
        if new in self.tracks:
            raise EditError(say("bad_exists", new=new))
        if new < 1:
            raise EditError(say("bad_id"))
        boxes = self._get(tid)
        self.next_id = max(self.next_id, new + 1)
        self._commit(say("renumber", t=tid, new=new), {tid: None, new: dict(boxes)})

    def add_track(self, frame: int, xyxy) -> int:
        new = self._new_id()
        self._commit(say("add_track", new=new, f=frame), {new: {frame: _box(xyxy)}})
        return new

    def set_box(self, tid: int, frame: int, xyxy, autofill: int = 0) -> None:
        """
        Place or move a box by hand. With `autofill`, the hand-placed boxes act as
        keyframes: empty or interpolated frames up to the nearest real box on each
        side (at most `autofill` frames away) are filled in linearly.
        """
        boxes = dict(self._get(tid))
        boxes[frame] = _box(xyxy)
        if autofill:
            real = np.array(sorted(f for f, b in boxes.items() if b.src != INTERP))
            i = int(np.searchsorted(real, frame))
            for j in (i - 1, i + 1):
                if 0 <= j < len(real) and abs(int(real[j]) - frame) <= autofill:
                    _fill(boxes, *sorted((frame, int(real[j]))))
        self._commit(say("set_box", t=tid, f=frame), {tid: boxes})

    def interpolate(self, tid: int, max_gap: int, max_step: float = np.inf) -> int:
        """Fill gaps of up to `max_gap` missing frames. Returns frames added."""
        boxes = dict(self._get(tid))
        n0 = len(boxes)
        frames, c = self.centers(tid)
        for i in np.flatnonzero(np.diff(frames) > 1).tolist():
            if frames[i + 1] - frames[i] - 1 <= max_gap and np.hypot(*(c[i + 1] - c[i])) <= max_step:
                _fill(boxes, int(frames[i]), int(frames[i + 1]))
        added = len(boxes) - n0
        if added:
            self._commit(say("interpolate", t=tid, n=added), {tid: boxes})
        return added

    def replace_all(self, tracks: dict[int, dict[int, Box]], name: str) -> None:
        """Take over another complete result, as one step that can be undone."""
        self.next_id = max(self.next_id, max(tracks, default=0) + 1)
        self._commit(say("replaced", name=name), {**{t: None for t in self.tracks}, **{t: dict(b) for t, b in tracks.items() if b}})

    def set_arenas(self, arenas) -> None:
        self._commit(say("arenas"), {}, arenas=tuple(Arena(*a) for a in arenas))

    def mark_reviewed(self, a: int, b: int, on: bool = True) -> None:
        a, b = sorted((a, b))
        spans = []
        for s, e in self.reviewed:
            if on and e >= a - 1 and s <= b + 1:
                a, b = min(a, s), max(b, e)
            elif not on:
                spans += [(s, min(e, a - 1))] if s < a else []
                spans += [(max(s, b + 1), e)] if e > b else []
            else:
                spans.append((s, e))
        if on:
            spans.append((a, b))
        self._commit(say("mark" if on else "unmark", a=a, b=b), {}, reviewed=tuple(sorted(spans)))

    # ------------------------------------------------------------------- undo

    @contextmanager
    def batch(self, label: str):
        """Group several edits into a single undo step; roll back if one raises."""
        if self._batch is not None:
            yield
            return
        self._batch = _Edit(label, {}, {}, self._meta(), self._meta())
        try:
            yield
        except Exception:
            e, self._batch = self._batch, None
            self._restore(e.before, e.meta_before)
            raise
        e, self._batch = self._batch, None
        if e.before or e.meta_before != e.meta_after:
            self._push(e)

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> str | None:
        if not self._undo:
            return None
        e = self._undo.pop()
        self._restore(e.before, e.meta_before)
        self._redo.append(e)
        self._note(say("undone", label=e.label))
        return e.label

    def redo(self) -> str | None:
        if not self._redo:
            return None
        e = self._redo.pop()
        self._restore(e.after, e.meta_after)
        self._undo.append(e)
        self._note(say("redone", label=e.label))
        return e.label

    # -------------------------------------------------------------- internals

    def _get(self, tid: int) -> dict[int, Box]:
        if tid not in self.tracks:
            raise EditError(say("bad_missing", t=tid))
        return self.tracks[tid]

    def _new_id(self) -> int:
        self.next_id += 1
        return self.next_id - 1

    def _meta(self) -> tuple:
        return self.arenas, self.reviewed

    def _commit(self, label, changes, arenas=None, reviewed=None) -> None:
        before = {t: self.tracks.get(t) for t in changes}
        m0 = self._meta()
        m1 = (self.arenas if arenas is None else arenas,
              self.reviewed if reviewed is None else reviewed)
        self._restore(changes, m1)
        if self._batch is not None:
            for t, old in before.items():
                self._batch.before.setdefault(t, old)
            self._batch.after.update(changes)
            self._batch.meta_after = m1
        else:
            self._push(_Edit(label, before, dict(changes), m0, m1))

    def _push(self, e: _Edit) -> None:
        self._undo.append(e)
        self._redo.clear()
        self._note(e.label)

    def _note(self, label: str) -> None:
        self.log.append({"time": datetime.now().isoformat(timespec="seconds"), "edit": label})

    def _restore(self, changes, meta) -> None:
        for t, boxes in changes.items():
            for f in self.tracks.get(t, ()):
                self._by_frame[f].pop(t, None)
            self._arrays.pop(t, None)
            if boxes:
                self.tracks[t] = boxes
                self._index(t, boxes)
            else:
                self.tracks.pop(t, None)
        self.arenas, self.reviewed = meta
        self.version += 1

    def _index(self, tid, boxes) -> None:
        for f, b in boxes.items():
            self._by_frame.setdefault(f, {})[tid] = b


def _box(xyxy) -> Box:
    x1, y1, x2, y2 = map(float, xyxy)
    x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise EditError(say("bad_small"))
    return Box(x1, y1, x2, y2, 1.0, HUMAN, -1)


def _fill(boxes: dict[int, Box], a: int, b: int) -> None:
    A, B = np.array(boxes[a][:4]), np.array(boxes[b][:4])
    for f in range(a + 1, b):
        w = (f - a) / (b - a)
        boxes[f] = Box(*(A * (1 - w) + B * w).tolist(), 0.0, INTERP, -1)
