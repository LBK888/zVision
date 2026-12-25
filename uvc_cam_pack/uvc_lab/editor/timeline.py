"""One lane per track across the whole video: gaps, edits and problems at a glance."""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QAbstractScrollArea

from .canvas import ACCENT, ALERT, BG, DIM, INK, track_color
from .model import HUMAN, INTERP, TrackDoc
from .qc import KINDS, Issue, assign_arena, by_problem
from .text import say

GUTTER, RULER, LANE = 92, 34, 18
OK = "#4cc38a"
ORDERS = ("id", "problems", "start", "end")
# (lane, name) of the selected tracks. The names are inverted; dark edges keep every track color visible on the lane.
MARKED = {"A": ("#4f8088", "#ffffff"), "B": ("#3a636a", "#c3d6d1")}


class Timeline(QAbstractScrollArea):
    seek = pyqtSignal(int)
    picked = pyqtSignal(int, bool)
    menu = pyqtSignal(int, int, object)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(120)
        self.setFrameShape(self.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setToolTip(say("timeline_tip"))
        self.doc: TrackDoc | None = None
        self.n, self.fps, self.frame = 1, 30.0, 0
        self.sel = self.partner = -1
        self.range: tuple[int, int] | None = None
        self.ppf = 0.0                              # pixels per frame; 0 = fit to width
        self.order = ORDERS[0]
        self.rows: list[tuple[int, str]] = []       # (id, arena name)
        self.starts: set[int] = set()               # ids where another group of problems begins
        self.marks: dict[int, list[Issue]] = {}
        self._runs: dict[int, tuple] = {}
        self._scrub = False

    # ---------------------------------------------------------------- layout

    def rebuild(self, issues: list[Issue]) -> None:
        """Call after the tracks, the issues or the order changed."""
        self.marks = {}
        for i in issues:
            self.marks.setdefault(i.tid, []).append(i)
        arena, span = {}, {}
        for t in self.doc.tracks:
            fr, c = self.doc.centers(t)
            k = np.bincount(assign_arena(c, self.doc.arenas) + 1).argmax() - 1 if self.doc.arenas else -1
            arena[t], span[t] = int(k) if k >= 0 else 999, (int(fr[0]), int(fr[-1]))
        before = self._row_of(self.sel)
        self.starts = set()
        if self.order == "problems":
            ids = self._by_problem(issues, arena, span)
        else:       # tracks of different arenas have nothing to do with each other
            when = {"id": lambda t: 0, "start": lambda t: span[t][0], "end": lambda t: span[t][1]}[self.order]
            ids = sorted(arena, key=lambda t: (arena[t], when(t), t))
        self.rows = [(t, self.doc.arenas[arena[t]].name if arena[t] != 999 else "") for t in ids]
        self._layout()
        now, bar = self._row_of(self.sel), self.verticalScrollBar()
        if min(before, now) >= 0 and bar.value() - LANE < before * LANE < bar.value() + self.viewport().height() - RULER:
            bar.setValue(bar.value() + (now - before) * LANE)       # the selected track stays where the user sees it

    def _by_problem(self, issues, arena, span) -> list[int]:
        groups, alone, clean = by_problem(sorted(arena), issues)
        worst = {}
        for i in issues:
            for t in (i.tid, i.other):
                worst[t] = min(worst.get(t, len(KINDS)), KINDS.index(i.kind))
        for g in groups:
            if span[g[-1]] < span[g[0]]:
                g.reverse()
        groups.sort(key=lambda g: (arena[g[0]], min(worst[t] for t in g), span[g[0]], g[0]))
        alone.sort(key=lambda t: (arena[t], worst[t], t))
        clean.sort(key=lambda t: (arena[t], t))
        parts = [g for g in (*groups, alone, clean) if g]
        self.starts = {g[0] for g in parts[1:]}
        return [t for g in parts for t in g]

    def _row_of(self, tid: int) -> int:
        return next((k for k, (t, _) in enumerate(self.rows) if t == tid), -1)

    def _runs_of(self, tid: int) -> list[tuple[int, int, int]]:
        """(start, end, source) stretches with no missing frame and a single source."""
        fr, _ = self.doc.arrays(tid)
        hit = self._runs.get(tid)
        if hit is None or hit[0] is not fr:
            boxes = self.doc.tracks[tid]
            src = np.array([boxes[f].src for f in fr.tolist()])
            s = np.r_[0, np.flatnonzero((np.diff(fr) > 1) | (np.diff(src) != 0)) + 1]
            e = np.r_[s[1:] - 1, len(fr) - 1]
            hit = self._runs[tid] = fr, list(zip(fr[s].tolist(), fr[e].tolist(), src[s].tolist()))
        return hit[1]

    def _scale(self) -> float:
        fit = max(1, self.viewport().width() - GUTTER - 8) / max(1, self.n)
        return max(fit, self.ppf)

    def _layout(self) -> None:
        w = self.viewport().width() - GUTTER - 8
        h = self.viewport().height() - RULER
        self.horizontalScrollBar().setRange(0, max(0, int(self.n * self._scale() - w)))
        self.horizontalScrollBar().setPageStep(max(1, w))
        self.verticalScrollBar().setRange(0, max(0, len(self.rows) * LANE - h))
        self.verticalScrollBar().setPageStep(max(1, h))
        self.viewport().update()

    def resizeEvent(self, _) -> None:
        self._layout()

    def x(self, f: float) -> float:
        return GUTTER + f * self._scale() - self.horizontalScrollBar().value()

    def _frame_at(self, x: float) -> int:
        f = (x - GUTTER + self.horizontalScrollBar().value()) / self._scale()
        return int(np.clip(f, 0, self.n - 1))

    def _row_at(self, y: float) -> int:
        k = int((y - RULER + self.verticalScrollBar().value()) // LANE)
        return self.rows[k][0] if y > RULER and 0 <= k < len(self.rows) else -1

    def set_frame(self, f: int) -> None:
        self.frame = f
        x = self.x(f)
        if self.ppf and not GUTTER <= x <= self.viewport().width() - 8:
            self.horizontalScrollBar().setValue(int(f * self._scale() - (self.viewport().width() - GUTTER) / 3))
        self.viewport().update()

    def reveal(self, tid: int, other: int = -1) -> None:
        """Scroll to a track, and to its partner as well if there is room for both."""
        k, j = self._row_of(tid), self._row_of(other)
        if k < 0:
            return
        bar, h = self.verticalScrollBar(), self.viewport().height() - RULER
        first, last = (min(k, j), max(k, j)) if j >= 0 and (abs(k - j) + 1) * LANE <= h else (k, k)
        if not (bar.value() <= first * LANE and (last + 1) * LANE <= bar.value() + h):
            bar.setValue(int(((first + last + 1) * LANE - h) / 2))

    # ----------------------------------------------------------------- paint

    def paintEvent(self, _) -> None:
        p = QPainter(self.viewport())
        W, H = self.viewport().width(), self.viewport().height()
        p.fillRect(0, 0, W, H, QColor(BG))
        if self.doc is None:
            return
        f = QFont(self.font())
        f.setPixelSize(11)
        p.setFont(f)
        y0 = RULER - self.verticalScrollBar().value()
        p.setClipRect(0, RULER, W, H - RULER)
        group = None
        for k, (tid, arena) in enumerate(self.rows):
            y = y0 + k * LANE
            if y + LANE < RULER or y > H:
                group = arena
                continue
            tag = "A" if tid == self.sel else "B" if tid == self.partner else ""
            lane, name = MARKED.get(tag, (BG, BG))
            if tag:
                p.fillRect(QRectF(0, y, W, LANE), QColor(lane))
            if arena != group:
                p.setPen(QColor(INK if tag else DIM))
                p.drawText(QPointF(6, y + 13), arena)
            self._lane(p, tid, y, W, bool(tag))
            p.fillRect(QRectF(34, y, GUTTER - 36, LANE), QColor(name))      # also ends a long arena name
            p.setPen(QColor(BG) if tag else track_color(tid))
            p.drawText(QRectF(34, y, GUTTER - 42, LANE), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       f"{tag} {tid}".strip())
            if arena != group or tid in self.starts:
                p.setPen(QColor("#4d7a72"))
                p.drawLine(0, int(y), W, int(y))
            group = arena
        p.setClipping(False)
        self._ruler(p, W, H)

    def _lane(self, p, tid, y, W, marked) -> None:
        col = track_color(tid)
        for a, b, src in self._runs_of(tid):
            x1, x2 = self.x(a), self.x(b + 1)
            if x2 < GUTTER or x1 > W:
                continue
            r = QRectF(max(x1, GUTTER), y + 5, max(1.0, x2 - max(x1, GUTTER)), LANE - 10)
            if marked:
                p.fillRect(r.adjusted(-1, -1, 1, 1), QColor(BG))
            c = QColor(col)
            if src == INTERP:
                c.setAlpha(110)
            p.fillRect(r, c)
            if src == HUMAN:
                p.fillRect(QRectF(r.x(), y + LANE - 4, max(2.0, r.width()), 2), QColor("white"))
        for i in self.marks.get(tid, ()):
            x = self.x(i.frame)
            if i.kind != "GAP" and GUTTER <= x <= W:
                p.setPen(QColor(BG))                # separates the mark from a track of similar color
                p.setBrush(QColor(ALERT if i.kind in ("DISAGREE", "ARENA_JUMP", "JUMP") else ACCENT))
                p.drawPolygon(QPolygonF([QPointF(x - 3.5, y + 1), QPointF(x + 3.5, y + 1), QPointF(x, y + 7)]))

    def _ruler(self, p, W, H) -> None:
        p.fillRect(0, 0, W, RULER, QColor("#20383c"))
        for a, b in self.doc.reviewed:
            x1, x2 = max(self.x(a), GUTTER), self.x(b + 1)
            if x2 > GUTTER:
                p.fillRect(QRectF(x1, RULER - 6, x2 - x1, 5), QColor(OK))
        if self.range:
            x1, x2 = max(self.x(self.range[0]), GUTTER), self.x(self.range[1] + 1)
            if x2 > GUTTER:
                p.fillRect(QRectF(x1, 0, max(2, x2 - x1), H), QColor(255, 210, 74, 38))
        sec = next(s for s in (0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 7200, 10**9)
                   if s * self.fps * self._scale() >= 64)
        p.setPen(QColor(DIM))
        t = 0.0
        while t * self.fps < self.n:
            x = self.x(t * self.fps)
            if GUTTER <= x <= W:
                p.drawLine(QPointF(x, 18), QPointF(x, 25))
                p.drawText(QPointF(x + 3, 14), f"{int(t // 60)}:{t % 60:04.1f}" if sec < 1 else f"{int(t // 60)}:{int(t % 60):02d}")
            t += sec
        x = self.x(self.frame)
        if x >= GUTTER:
            p.setPen(QPen(QColor(INK), 1.5))
            p.drawLine(QPointF(x, 0), QPointF(x, H))

    # ----------------------------------------------------------------- mouse

    def mousePressEvent(self, e) -> None:
        if self.doc is None:
            return
        x, y = e.position().x(), e.position().y()
        tid = self._row_at(y)
        if e.button() == Qt.MouseButton.RightButton:
            if tid >= 0:
                self.menu.emit(tid, self._frame_at(x), e.globalPosition().toPoint())
            return
        partner = bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if tid >= 0:
            self.picked.emit(tid, partner)
        if x >= GUTTER and not partner:
            self._scrub = True
            self.seek.emit(self._frame_at(x))

    def mouseMoveEvent(self, e) -> None:
        if self._scrub:
            self.seek.emit(self._frame_at(e.position().x()))

    def mouseReleaseEvent(self, _) -> None:
        self._scrub = False

    def wheelEvent(self, e) -> None:
        d = e.angleDelta().y() or e.angleDelta().x()
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            x = e.position().x()
            f = (x - GUTTER + self.horizontalScrollBar().value()) / self._scale()
            fit = max(1, self.viewport().width() - GUTTER - 8) / max(1, self.n)
            new = self._scale() * 1.0015 ** d
            self.ppf = 0.0 if new <= fit else min(new, 24.0)
            self._layout()
            self.horizontalScrollBar().setValue(int(f * self._scale() - (x - GUTTER)))
        elif e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d)
        else:
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d // 3)
        self.viewport().update()
