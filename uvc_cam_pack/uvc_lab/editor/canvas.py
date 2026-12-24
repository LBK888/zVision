"""The video view: draws boxes and paths, and turns mouse gestures into signals."""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QWidget

from .model import HUMAN, INTERP, Arena, Box, TrackDoc
from .text import say

BG, INK, DIM, ALERT, ACCENT = "#15292d", "#e8efec", "#9db3ab", "#ff7061", "#f0c56c"
HANDLE = 5                                   # screen px
SELECT, DRAW, ARENA = "select", "draw", "arena"


def track_color(tid: int) -> QColor:
    """Golden-angle hues: neighbouring ids end up far apart on the wheel."""
    return QColor.fromHsvF((tid * 0.381966) % 1.0, 0.70 if tid % 2 else 0.50, 0.98)


class Canvas(QWidget):
    picked = pyqtSignal(int, bool)              # id (-1 = none), as partner?
    box_edited = pyqtSignal(int, tuple)         # id, xyxy
    box_drawn = pyqtSignal(tuple)               # xyxy
    seek = pyqtSignal(int, int)                 # frame, id
    menu = pyqtSignal(int, int, object)         # id, frame, global pos
    arenas_edited = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)       # the shortcuts work while it has focus
        self.doc: TrackDoc | None = None
        self.image: QImage | None = None
        self.frame = 0                       # frame of `image`; overlays always match it
        self.sel = self.partner = -1
        self.mode = SELECT
        self.past = self.future = 60
        self.full_path = False
        self.show_labels = True
        self.body_len = 60.0
        self.hint = ""
        self.scale, self.off = 1.0, QPointF(0, 0)
        self._fitted = False
        self._drag: dict | None = None
        self._hover: tuple[int, int] | None = None      # (id, frame) of path point under cursor
        self._arena_hover = -1

    # ------------------------------------------------------------------ view

    def show_image(self, frame: int, image: QImage) -> None:
        self.frame, self.image = frame, image
        if not self._fitted:
            self.fit()
        self.update()

    def fit(self) -> None:
        if self.image is None:
            return
        self.scale = min(self.width() / self.image.width(), self.height() / self.image.height())
        self.off = QPointF((self.width() - self.image.width() * self.scale) / 2,
                           (self.height() - self.image.height() * self.scale) / 2)
        self._fitted = True
        self.update()

    def center_on(self, x: float, y: float, min_scale: float = 1.2) -> None:
        self.scale = max(self.scale, min_scale)
        self.off = QPointF(self.width() / 2 - x * self.scale, self.height() / 2 - y * self.scale)
        self.update()

    def show_both(self, a: tuple[float, float], b: tuple[float, float]) -> None:
        """Zoom so both points are in view with room around them."""
        w, h = abs(a[0] - b[0]) + 5 * self.body_len, abs(a[1] - b[1]) + 5 * self.body_len
        self.scale = min(self.width() / w, self.height() / h, 2.5)
        self.center_on((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 0.0)

    def _img(self, p: QPointF) -> QPointF:
        return (p - self.off) / self.scale

    def _scr(self, x: float, y: float) -> QPointF:
        return QPointF(x * self.scale + self.off.x(), y * self.scale + self.off.y())

    def _rect(self, b) -> QRectF:
        return QRectF(self._scr(b[0], b[1]), self._scr(b[2], b[3]))

    def resizeEvent(self, e) -> None:
        if self._fitted and e.oldSize().isValid():
            self.off += QPointF((e.size().width() - e.oldSize().width()) / 2,
                                (e.size().height() - e.oldSize().height()) / 2)

    # ----------------------------------------------------------------- paint

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(BG))
        if self.image is None:
            p.setPen(QColor(DIM))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.hint)
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scale < 2)
        p.drawImage(QRectF(self.off.x(), self.off.y(), self.image.width() * self.scale,
                           self.image.height() * self.scale), self.image)
        if self.doc is None:
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_arenas(p)
        for tid in self.doc.tracks:
            if tid not in (self.sel, self.partner):
                self._paint_path(p, tid)
        for tid in (self.partner, self.sel):          # last, so it is never covered
            if tid in self.doc.tracks:
                self._paint_path(p, tid)
        here = self.doc.at(self.frame)
        for tid in sorted(here, key=lambda t: (t == self.sel, t == self.partner)):
            self._paint_box(p, tid, here[tid])
        self._paint_drag(p)
        if self._hover:
            t, f = self._hover
            b = self.doc.tracks.get(t, {}).get(f)
            if b:
                q = self._scr(b.cx, b.cy)
                p.setPen(QPen(QColor("white"), 2))
                p.setBrush(track_color(t))
                p.drawEllipse(q, 5, 5)
                self._chip(p, q + QPointF(9, -6), say("point", t=t, f=f), QColor("white"))

    def _paint_arenas(self, p) -> None:
        edit = self.mode == ARENA
        dragged = (self._drag or {}).get("arenas")
        for i, a in enumerate(dragged or self.doc.arenas):
            c = self._scr(a.cx, a.cy)
            r = a.r * self.scale
            on = edit and i == self._arena_hover
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(ACCENT if on else INK if edit else "#7f8b97"), 2 if edit else 1,
                          Qt.PenStyle.SolidLine if edit else Qt.PenStyle.DotLine))
            p.drawEllipse(c, r, r)
            if edit:
                p.setBrush(QColor(ACCENT))
                p.drawEllipse(c, 4, 4)
                self._chip(p, c + QPointF(8, -8), a.name, QColor(INK))

    def _paint_path(self, p, tid: int) -> None:
        frames, c = self.doc.centers(tid)
        main = tid == self.sel
        if main and self.full_path:
            i, j = 0, len(frames)
        else:
            i, j = np.searchsorted(frames, [self.frame - self.past, self.frame + self.future + 1])
        if j <= i:
            return
        k = int(np.searchsorted(frames[i:j], self.frame, side="right")) + i      # past | future
        col = track_color(tid)
        dim = QColor(col)
        dim.setAlpha(150 if main else 70)
        pts = [self._scr(x, y) for x, y in c[i:j].tolist()]
        df = np.diff(frames[i:j])
        step = np.hypot(*np.diff(c[i:j], axis=0).T)
        far = step / np.maximum(df, 1) > 1.5 * self.body_len
        breaks = [0, *(np.flatnonzero(far | (df > 1)) + 1).tolist(), len(pts)]
        width = 2.4 if main else 1.5
        for a, b in zip(breaks[:-1], breaks[1:]):
            for u, v, color, w in ((a, min(b, k - i), col, width), (max(a, k - i - 1), b, dim, max(1.0, width - 0.8))):
                if v - u >= 2:
                    p.setPen(QPen(color, w))
                    p.drawPolyline(QPolygonF(pts[u:v]))
        for b in breaks[1:-1]:
            p.setPen(QPen(QColor(ALERT), 2, Qt.PenStyle.DashLine) if far[b - 1] else
                     QPen(col, 1, Qt.PenStyle.DotLine))
            p.drawLine(pts[b - 1], pts[b])
        # where the path starts and stops is what decides a merge, so mark both
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(col, 2))
        if i == 0:
            p.drawEllipse(pts[0], 4, 4)
        if j == len(frames):
            e = pts[-1]
            p.drawLine(e + QPointF(-4, -4), e + QPointF(4, 4))
            p.drawLine(e + QPointF(-4, 4), e + QPointF(4, -4))
        if self.show_labels and self.frame not in self.doc.tracks[tid]:
            self._chip(p, pts[-1] + QPointF(7, 14), f"ID {tid}", dim)

    def _paint_box(self, p, tid: int, b: Box) -> None:
        r = self._rect(b)
        main, other = tid == self.sel, tid == self.partner
        col = track_color(tid)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if main or other:
            p.setPen(QPen(QColor("white"), 4.5 if main else 3.5))
            p.drawRect(r)
        p.setPen(QPen(col, 2, Qt.PenStyle.DashLine if b.src == INTERP else Qt.PenStyle.SolidLine))
        p.drawRect(r)
        if self.show_labels or main or other:
            tag = ("A · " if main else "B · " if other else "") + f"ID {tid}"
            tag += "  " + say("human") if b.src == HUMAN else "  " + say("filled") if b.src == INTERP else (f"  {b.conf:.2f}" if main else "")
            self._chip(p, r.topLeft() + QPointF(0, -6), tag, col)
        if main and self.mode == SELECT:
            p.setPen(QPen(QColor(BG), 1))
            p.setBrush(QColor("white"))
            for q in self._handles(r).values():
                p.drawRect(QRectF(q.x() - HANDLE + 1, q.y() - HANDLE + 1, 2 * HANDLE - 2, 2 * HANDLE - 2))

    def _paint_drag(self, p) -> None:
        d = self._drag
        if d and d["kind"] in ("draw", "move", "size") and d.get("rect"):
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(ACCENT), 2))
            p.drawRect(self._rect(d["rect"]))

    def _chip(self, p, pos: QPointF, text: str, color: QColor) -> None:
        f = QFont(self.font())
        f.setPixelSize(12)
        f.setBold(True)
        p.setFont(f)
        w = p.fontMetrics().horizontalAdvance(text)
        p.fillRect(QRectF(pos.x() - 1, pos.y() - 12, w + 8, 16), QColor(16, 18, 21, 200))
        p.setPen(color)
        p.drawText(pos + QPointF(3, 0), text)

    # ------------------------------------------------------------- hit tests

    @staticmethod
    def _handles(r: QRectF) -> dict[str, QPointF]:
        return {"tl": r.topLeft(), "tr": r.topRight(), "bl": r.bottomLeft(), "br": r.bottomRight()}

    def _box_at(self, pos: QPointF) -> int:
        """Nearest box centre among the boxes under the cursor (with a small margin)."""
        best, tid = np.inf, -1
        for t, b in self.doc.at(self.frame).items():
            r = self._rect(b)
            if r.adjusted(-4, -4, 4, 4).contains(pos):
                d = (r.center() - pos).manhattanLength() - (3 if t == self.sel else 0)
                if d < best:
                    best, tid = d, t
        return tid

    def _path_point_at(self, pos: QPointF, radius: float = 8) -> tuple[int, int] | None:
        q = self._img(pos)
        best, hit = radius / self.scale, None
        for t in self.doc.tracks:
            fr, c = self.doc.centers(t)
            if t == self.sel and self.full_path:
                i, j = 0, len(fr)
            else:
                i, j = np.searchsorted(fr, [self.frame - self.past, self.frame + self.future + 1])
            if j <= i:
                continue
            d = np.hypot(c[i:j, 0] - q.x(), c[i:j, 1] - q.y()) * (0.7 if t == self.sel else 1)
            k = int(d.argmin())
            if d[k] < best:
                best, hit = float(d[k]), (t, int(fr[i + k]))
        return hit

    def _arena_at(self, q: QPointF) -> tuple[int, str]:
        for i, a in enumerate(self.doc.arenas):
            d = float(np.hypot(q.x() - a.cx, q.y() - a.cy))
            if abs(d - a.r) * self.scale < 8:
                return i, "arena_r"
            if d * self.scale < 14:
                return i, "arena_move"
        return -1, ""

    # ----------------------------------------------------------------- mouse

    def mousePressEvent(self, e) -> None:
        if self.image is None or self.doc is None:
            return
        pos, q = e.position(), self._img(e.position())
        if e.button() == Qt.MouseButton.RightButton:
            t = self._box_at(pos)
            hit = (t, self.frame) if t >= 0 else self._path_point_at(pos)
            if hit:
                self.menu.emit(*hit, e.globalPosition().toPoint())
            return
        if e.button() == Qt.MouseButton.MiddleButton:
            self._drag = {"kind": "pan", "at": pos, "off": QPointF(self.off)}
            return
        if self.mode == DRAW:
            self._drag = {"kind": "draw", "from": q, "rect": None}
            return
        if self.mode == ARENA:
            i, kind = self._arena_at(q)
            self._drag = ({"kind": kind, "i": i, "arenas": list(self.doc.arenas)} if i >= 0
                          else {"kind": "pan", "at": pos, "off": QPointF(self.off)})
            return
        box = self.doc.at(self.frame).get(self.sel)
        if box:
            for name, h in self._handles(self._rect(box)).items():
                if (h - pos).manhattanLength() <= HANDLE * 2.4:
                    self._drag = {"kind": "size", "corner": name, "box": box, "rect": None}
                    return
        partner = bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)
        t = self._box_at(pos)
        if t >= 0:
            self.picked.emit(t, partner)
            if not partner:
                self._drag = {"kind": "move", "from": q, "box": self.doc.at(self.frame)[t], "tid": t, "rect": None}
            return
        hit = self._path_point_at(pos)
        if hit:
            if partner:
                self.picked.emit(hit[0], True)
            else:
                self.seek.emit(hit[1], hit[0])
            return
        self._drag = {"kind": "pan", "at": pos, "off": QPointF(self.off), "click": True}

    def mouseMoveEvent(self, e) -> None:
        if self.image is None or self.doc is None:
            return
        pos, q, d = e.position(), self._img(e.position()), self._drag
        if d is None:
            hover = self._path_point_at(pos) if self.mode == SELECT and self._box_at(pos) < 0 else None
            arena = self._arena_at(q)[0] if self.mode == ARENA else -1
            if (hover, arena) != (self._hover, self._arena_hover):
                self._hover, self._arena_hover = hover, arena
                self.update()
            return
        kind = d["kind"]
        if kind == "pan":
            if (pos - d["at"]).manhattanLength() > 3:
                d["click"] = False
            self.off = d["off"] + pos - d["at"]
        elif kind == "draw":
            d["rect"] = (d["from"].x(), d["from"].y(), q.x(), q.y())
        elif kind == "move":
            m = q - d["from"]
            if d["rect"] or m.manhattanLength() * self.scale > 4:      # a click is not a drag
                b = d["box"]
                d["rect"] = (b.x1 + m.x(), b.y1 + m.y(), b.x2 + m.x(), b.y2 + m.y())
        elif kind == "size":
            b, k = d["box"], d["corner"]
            d["rect"] = (q.x() if "l" in k else b.x1, q.y() if "t" in k else b.y1,
                         q.x() if "r" in k else b.x2, q.y() if "b" in k else b.y2)
        else:
            a = d["arenas"][d["i"]]
            new = (a._replace(cx=q.x(), cy=q.y()) if kind == "arena_move"
                   else a._replace(r=max(10.0, float(np.hypot(q.x() - a.cx, q.y() - a.cy)))))
            d["arenas"][d["i"]] = new
            d["moved"] = True
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        d, self._drag = self._drag, None
        if d is None:
            return
        kind = d["kind"]
        if kind == "pan" and d.get("click"):
            self.picked.emit(-1, False)
        elif kind == "draw" and d["rect"]:
            self.box_drawn.emit(d["rect"])
        elif kind in ("move", "size") and d["rect"]:
            self.box_edited.emit(d.get("tid", self.sel), d["rect"])
        elif kind.startswith("arena") and d.get("moved"):
            self.arenas_edited.emit(d["arenas"])
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        if self.mode == ARENA and self.doc is not None and self.image is not None:
            q = self._img(e.position())
            if self._arena_at(q)[0] < 0:
                r = self.doc.arenas[-1].r if self.doc.arenas else min(self.image.width(), self.image.height()) / 6
                names = {a.name for a in self.doc.arenas}
                name = next(f"W{i}" for i in range(1, 9999) if f"W{i}" not in names)
                self.arenas_edited.emit([*self.doc.arenas, Arena(q.x(), q.y(), r, name)])

    def remove_hovered_arena(self) -> None:
        if self.mode == ARENA and self._arena_hover >= 0:
            i, self._arena_hover = self._arena_hover, -1
            self.arenas_edited.emit([a for k, a in enumerate(self.doc.arenas) if k != i])

    def wheelEvent(self, e) -> None:
        if self.image is None:
            return
        q = self._img(e.position())
        self.scale = float(np.clip(self.scale * 1.0015 ** e.angleDelta().y(), 0.05, 24))
        self.off = e.position() - q * self.scale
        self.update()
