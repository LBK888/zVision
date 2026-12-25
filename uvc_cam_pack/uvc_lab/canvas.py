"""The preview. Areas, objects, scale and alignment are all set directly on the image."""
from __future__ import annotations

from copy import deepcopy

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from .config import ROI

SELECT, AREA, OBJECT, SCALE, ALIGN = "select", "area", "object", "scale", "align"
BACK, AMBER, TEAL, INK, DIM = "#15292d", "#f0c56c", "#80d9c2", "#f1f6f3", "#9db3ab"
GRIP = 5            # screen pixels
SIDES = {"nw": (0, 0), "n": (.5, 0), "ne": (1, 0), "e": (1, .5), "se": (1, 1), "s": (.5, 1), "sw": (0, 1), "w": (0, .5)}


def cell_name(roi: ROI, row: int, col: int) -> str:
    """Same names as GeometryProcessor gives to its tiles."""
    return roi.name if roi.rows*roi.cols == 1 else f"{roi.name}_r{row+1:02d}_c{col+1:02d}"


def whole_frame(rois: list[ROI]) -> bool:
    return len(rois) == 1 and rois[0].rows == rois[0].cols == 1 and rois[0].shape == "rectangle" and list(rois[0].rect) == [0, 0, 1, 1]


def cells_in(areas: list[ROI], w: float, h: float, prefix=""):
    """(name, rectangle in image pixels, shape) of every cell."""
    for roi in areas:
        x, y, rw, rh = roi.rect
        for r in range(roi.rows):
            for c in range(roi.cols):
                yield (prefix+cell_name(roi, r, c), [(x+rw*c/roi.cols)*w, (y+rh*r/roi.rows)*h, (x+rw*(c+1)/roi.cols)*w, (y+rh*(r+1)/roi.rows)*h],
                       roi.shape)


class Canvas(QWidget):
    areasChanged = pyqtSignal(object)           # new list of ROI
    areaSelected = pyqtSignal(int)
    cellClicked = pyqtSignal(str, object)       # cell name, global position
    objectsChanged = pyqtSignal(object)         # names of the cells that changed
    objectSelected = pyqtSignal(int)
    scaleDrawn = pyqtSignal(float)              # length in image pixels
    alignmentChanged = pyqtSignal(object)       # four normalized points
    hovered = pyqtSignal(object)                # image pixel or None
    resized = pyqtSignal()
    appeared = pyqtSignal()                     # there is an image now, or no longer

    def __init__(self):
        super().__init__()
        self.setMinimumSize(380, 280)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.image: QImage | None = None
        self.size_px = (0, 0)
        self.tool = SELECT
        self.enabled = True                     # areas and objects can be changed
        self.areas: list[ROI] = []              # empty: the image is a single, already cropped cell
        self.prefix = ""                        # camera part of the cell names, if several cameras share the areas
        self.show_areas = True
        self.selected = -1
        self.counts = lambda name: None         # number of animals in a cell, or None
        self.objects: list[dict] = []           # {"box", "roi", "id", "manual"} in image pixels
        self.show_objects = False
        self.chosen = -1
        self.points: list[list[float]] = []     # alignment corners, normalized
        self.line: tuple[QPointF, QPointF] | None = None
        self.um_per_px: float | None = None     # of the camera or video, whatever size the preview has
        self.reduced = 1.                       # camera pixels per pixel of the preview
        self.show_scale = True
        self.grid = (1, 1)                      # cells of the next area that is drawn
        self.shape_name = "rectangle"
        self.scale, self.offset = 1., QPointF(0, 0)
        self._fitted = True
        self._drag: dict | None = None
        self._chips: list[tuple[QRectF, str]] = []

    # ---------------------------------------------------------------- view

    def set_image(self, image: np.ndarray | None) -> None:
        before = self.image is None
        if image is None:
            self.image, self.size_px = None, (0, 0)
            self.update()
            if not before:
                self.appeared.emit()
            return
        rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        changed = (w, h) != self.size_px
        self.image, self.size_px = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy(), (w, h)
        if changed or self._fitted:
            self.fit()
        self.update()
        if before:
            self.appeared.emit()

    def fit(self) -> None:
        w, h = self.size_px
        if not w:
            return
        self.scale = max(1e-6, min((self.width()-20)/w, (self.height()-20)/h))
        self.offset = QPointF((self.width()-w*self.scale)/2, (self.height()-h*self.scale)/2)
        self._fitted = True
        self.update()

    def resizeEvent(self, event) -> None:
        if self._fitted:
            self.fit()
        self.resized.emit()

    def to_image(self, point: QPointF) -> QPointF:
        return (point-self.offset)/self.scale

    def to_screen(self, x: float, y: float) -> QPointF:
        return QPointF(x*self.scale+self.offset.x(), y*self.scale+self.offset.y())

    def normal(self, point: QPointF) -> list[float]:
        q, (w, h) = self.to_image(point), self.size_px
        return [min(1., max(0., q.x()/w)), min(1., max(0., q.y()/h))]

    def screen_rect(self, box) -> QRectF:
        return QRectF(self.to_screen(box[0], box[1]), self.to_screen(box[2], box[3]))

    def area_rect(self, roi: ROI) -> QRectF:
        (x, y, w, h), (iw, ih) = roi.rect, self.size_px
        return self.screen_rect([x*iw, y*ih, (x+w)*iw, (y+h)*ih])

    def set_tool(self, tool: str) -> None:
        self.tool = tool
        self._drag = None
        if tool != SCALE:
            self.line = None
        self.setCursor(Qt.CursorShape.ArrowCursor if tool == SELECT else Qt.CursorShape.CrossCursor)
        self.update()

    def cells(self):
        return cells_in(self.areas, *self.size_px, self.prefix)

    def cell_at(self, x: float, y: float) -> str:
        for name, (x1, y1, x2, y2), shape in self.cells():
            if x1 <= x < x2 and y1 <= y < y2:
                return name
        return ""

    # --------------------------------------------------------------- paint

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(BACK))
        self._chips = []
        if self.image is None:
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scale < 3)
        w, h = self.size_px
        p.drawImage(QRectF(self.offset.x(), self.offset.y(), w*self.scale, h*self.scale), self.image)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.show_areas and self.tool != ALIGN:
            self._paint_areas(p)
        if self.show_objects and self.tool != ALIGN:
            for i, o in enumerate(self.objects):
                self._paint_object(p, i, o)
        if self.tool == ALIGN:
            self._paint_alignment(p)
        d = self._drag or {}
        if d.get("rect"):
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(AMBER if d["kind"] == "area" else TEAL), 2))
            r = self.screen_rect(d["rect"])
            p.drawEllipse(r) if d["kind"] == "area" and self.shape_name == "ellipse" and self.grid == (1, 1) else p.drawRect(r)
            if d["kind"] == "area":
                self._grid_lines(p, r, *self.grid)
                self._chip(p, r.bottomLeft()+QPointF(0, 5), self.size_text(d["rect"]), QColor(AMBER))
        if self.line:
            a, b = self.to_screen(self.line[0].x(), self.line[0].y()), self.to_screen(self.line[1].x(), self.line[1].y())
            for color, width in ((BACK, 5), (AMBER, 2)):
                p.setPen(QPen(QColor(color), width))
                p.drawLine(a, b)
            p.setBrush(QColor(AMBER))
            for q in (a, b):
                p.drawEllipse(q, 4, 4)
        self._paint_scale(p)

    @staticmethod
    def _grid_lines(p, r: QRectF, rows: int, cols: int) -> None:
        for c in range(1, cols):
            x = r.x()+r.width()*c/cols
            p.drawLine(QPointF(x, r.y()), QPointF(x, r.bottom()))
        for k in range(1, rows):
            y = r.y()+r.height()*k/rows
            p.drawLine(QPointF(r.x(), y), QPointF(r.right(), y))

    def _paint_areas(self, p) -> None:
        plain = whole_frame(self.areas)
        for i, roi in enumerate(self.areas):
            r, on = self.area_rect(roi), i == self.selected and self.enabled
            p.setBrush(Qt.BrushStyle.NoBrush)
            if not plain or on:
                p.setPen(QPen(QColor(AMBER), 2.4 if on else 1.6))
                p.drawRect(r)
                self._grid_lines(p, r, roi.rows, roi.cols)
            if on:
                p.setPen(QPen(QColor(BACK), 1))
                p.setBrush(QColor("white"))
                for fx, fy in SIDES.values():
                    q = QPointF(r.x()+fx*r.width(), r.y()+fy*r.height())
                    p.drawRect(QRectF(q.x()-GRIP, q.y()-GRIP, 2*GRIP, 2*GRIP))
        one_grid = len(self.areas) == 1
        for name, box, shape in self.cells():
            r = self.screen_rect(box)
            if shape == "ellipse":
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(AMBER), 1.2))
                p.drawEllipse(r)
            short = name[len(self.prefix):]
            short = short[len(self.areas[0].name)+1:] if one_grid and "_r" in short else short
            self._cell_chip(p, r, name, "" if plain else short, "" if plain else self.size_text(box), "" if plain else self.size_text(box, False))
        if not self.areas:                          # a single tile that was cropped before
            self._cell_chip(p, QRectF(self.offset.x(), self.offset.y(), self.size_px[0]*self.scale, self.size_px[1]*self.scale), "", "")

    def size_text(self, box, real=True) -> str:
        """Size of a cell as it will be cropped, and its real size if the scale is known."""
        x1, y1, x2, y2 = (round(v*self.reduced) for v in box)
        w, h = x2-x1, y2-y1
        text = f"{w} × {h} px"
        if real and self.um_per_px:
            a, b = w*self.um_per_px, h*self.um_per_px
            text += f"  ·  {a/1000:.3g} × {b/1000:.3g} mm" if max(a, b) >= 1000 else f"  ·  {a:.3g} × {b:.3g} µm"
        return text

    def _cell_chip(self, p, r: QRectF, name: str, title: str, *sizes: str) -> None:
        count = self.counts(name)
        number = "" if count is None else f"× {count}"
        text = "   ".join(x for x in (title, number) if x)
        p.setFont(self._font(12))
        if p.fontMetrics().horizontalAdvance(text)+14 > r.width():
            text = number
        if not text or p.fontMetrics().horizontalAdvance(text)+8 > r.width():
            return
        chip = self._chip(p, r.topLeft()+QPointF(5, 5), text, QColor(AMBER))
        self._chips.append((chip, name))
        # The size follows the name, or goes below it, or is left out in very small cells.
        for size in sizes:
            width = p.fontMetrics().horizontalAdvance(size)+12
            if size and chip.right()+4+width <= r.right():
                self._chip(p, chip.topRight()+QPointF(4, 0), size, QColor(INK))
                break
            if size and r.x()+5+width <= r.right() and r.height() > 90:
                self._chip(p, chip.bottomLeft()+QPointF(0, 3), size, QColor(INK))
                break

    def outside(self, o: dict) -> bool:
        """Not in any area, so it is neither shown nor counted."""
        return bool(self.areas) and not o["roi"]

    def _paint_object(self, p, index: int, o: dict) -> None:
        if self.outside(o):
            return
        r, on = self.screen_rect(o["box"]), index == self.chosen
        color = QColor(AMBER) if o.get("id") else QColor(TEAL)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if on:
            p.setPen(QPen(QColor("white"), 5))
            p.drawRect(r)
        p.setPen(QPen(color, 2))
        p.drawRect(r)
        if o.get("id"):
            self._chip(p, r.topLeft()+QPointF(0, -20), f"ID {o['id']}", color)

    def _paint_alignment(self, p) -> None:
        w, h = self.size_px
        polygon = QPolygonF([self.to_screen(x*w, y*h) for x, y in self.points])
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(TEAL), 2))
        p.drawPolygon(polygon) if len(self.points) == 4 else p.drawPolyline(polygon)
        for i, point in enumerate(polygon):
            p.setBrush(QColor(TEAL))
            p.drawEllipse(point, 6, 6)
            self._chip(p, point+QPointF(10, -18), str(i+1), QColor(TEAL))

    def _paint_scale(self, p) -> None:
        if not self.um_per_px or not self.show_scale:
            return
        shown = self.um_per_px*self.reduced/self.scale          # µm per screen pixel
        limit = min(170., .3*self.width())*shown
        power = 10.**np.floor(np.log10(limit))
        length = next(m*power for m in (5, 2, 1) if m*power <= limit)
        text = f"{length/1000:g} mm" if length >= 1000 else f"{length:g} µm"
        x, y, px = 18., self.height()-22., length/shown
        p.fillRect(QRectF(x-8, y-24, max(px, 60)+16, 36), QColor(16, 32, 35, 190))
        p.setPen(QPen(QColor(INK), 3))
        p.drawLine(QPointF(x, y), QPointF(x+px, y))
        p.setFont(self._font(12))
        p.drawText(QPointF(x, y-7), text)

    def _font(self, size: int) -> QFont:
        f = QFont(self.font())
        f.setPixelSize(size)
        f.setBold(True)
        return f

    def _chip(self, p, at: QPointF, text: str, color: QColor) -> QRectF:
        p.setFont(self._font(12))
        box = QRectF(at.x(), at.y(), p.fontMetrics().horizontalAdvance(text)+12, 19)
        path = QPainterPath()
        path.addRoundedRect(box, 4, 4)
        p.fillPath(path, QColor(16, 32, 35, 205))
        p.setPen(color)
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        return box

    # --------------------------------------------------------------- mouse

    def _grip_at(self, pos: QPointF) -> str:
        if not 0 <= self.selected < len(self.areas):
            return ""
        r = self.area_rect(self.areas[self.selected])
        for name, (fx, fy) in SIDES.items():
            if (QPointF(r.x()+fx*r.width(), r.y()+fy*r.height())-pos).manhattanLength() <= 2.4*GRIP:
                return name
        return ""

    def _object_at(self, q: QPointF) -> int:
        inside = [(abs((b[2]-b[0])*(b[3]-b[1])), i) for i, b in enumerate(o["box"] for o in self.objects)
                  if b[0]-3 <= q.x() <= b[2]+3 and b[1]-3 <= q.y() <= b[3]+3 and not self.outside(self.objects[i])]
        return min(inside)[1] if inside else -1

    def _area_at(self, pos: QPointF) -> int:
        inside = [(self.area_rect(r).width()*self.area_rect(r).height(), i) for i, r in enumerate(self.areas) if self.area_rect(r).contains(pos)]
        return min(inside)[1] if inside else -1

    def mousePressEvent(self, event) -> None:
        if self.image is None:
            return
        pos, q = event.position(), self.to_image(event.position())
        pan = {"kind": "pan", "at": pos, "offset": QPointF(self.offset), "moved": False}
        if event.button() != Qt.MouseButton.LeftButton:
            self._drag = pan
            return
        if self.tool == ALIGN:
            w, h = self.size_px
            for i, (x, y) in enumerate(self.points):
                if (self.to_screen(x*w, y*h)-pos).manhattanLength() < 18:
                    self._drag = {"kind": "corner", "index": i}
                    return
            if len(self.points) == 4:
                self.points = []
            self.points.append(self.normal(pos))
            if len(self.points) == 4:
                self.alignmentChanged.emit(deepcopy(self.points))
            self.update()
            return
        if self.tool == SCALE:
            self.line = (q, q)
            self._drag = {"kind": "scale"}
            return
        if self.show_areas and self.enabled and self.tool in (SELECT, OBJECT):
            for box, name in self._chips:
                if box.contains(pos):
                    self.cellClicked.emit(name, self.mapToGlobal(box.bottomLeft().toPoint()))
                    return
        if self.enabled and self.show_objects and self.tool in (SELECT, OBJECT):
            i = self._object_at(q)
            if i >= 0:
                self.chosen, self.selected = i, -1
                self.objectSelected.emit(i)
                self.update()
                return
        if self.enabled and self.tool == OBJECT:
            self._drag = {"kind": "object", "from": q}
            return
        if self.enabled and self.show_areas:
            grip = self._grip_at(pos) if self.tool == SELECT else ""
            if grip:
                self._drag = {"kind": "grip", "grip": grip, "rect0": list(self.areas[self.selected].rect), "from": self.normal(pos)}
                return
            if self.tool == AREA:
                self._drag = {"kind": "area", "from": q}
                return
            i = self._area_at(pos)
            if i >= 0 and i == self.selected and not whole_frame(self.areas):
                self._drag = {"kind": "move", "rect0": list(self.areas[i].rect), "from": self.normal(pos), "moved": False}
                return
            pan["area"] = i
        self._drag = pan

    def mouseMoveEvent(self, event) -> None:
        if self.image is None:
            return
        pos, q, d = event.position(), self.to_image(event.position()), self._drag
        self.hovered.emit((q.x(), q.y()))
        if d is None:
            return
        kind = d["kind"]
        if kind == "pan":
            if (pos-d["at"]).manhattanLength() > 4 or d["moved"]:
                d["moved"], self._fitted = True, False
                self.offset = d["offset"]+pos-d["at"]
        elif kind == "corner":
            self.points[d["index"]] = self.normal(pos)
        elif kind == "scale":
            self.line = (self.line[0], q)
        elif kind in ("area", "object"):
            w, h = self.size_px
            a = d["from"]
            x1, x2 = sorted((min(w, max(0, a.x())), min(w, max(0, q.x()))))
            y1, y2 = sorted((min(h, max(0, a.y())), min(h, max(0, q.y()))))
            d["rect"] = [x1, y1, x2, y2]
        elif kind in ("grip", "move"):
            n, (x, y, w, h) = self.normal(pos), d["rect0"]
            dx, dy = n[0]-d["from"][0], n[1]-d["from"][1]
            if kind == "move":
                rect = [min(1-w, max(0, x+dx)), min(1-h, max(0, y+dy)), w, h]
            else:
                x1, y1, x2, y2 = x, y, x+w, y+h
                g = d["grip"]
                x1, x2 = (x1+dx, x2) if "w" in g else (x1, x2+dx) if "e" in g else (x1, x2)
                y1, y2 = (y1+dy, y2) if "n" in g else (y1, y2+dy) if "s" in g else (y1, y2)
                x1, x2, y1, y2 = max(0, min(x1, x2)), min(1, max(x1, x2)), max(0, min(y1, y2)), min(1, max(y1, y2))
                rect = [x1, y1, max(.004, x2-x1), max(.004, y2-y1)]
                rect[0], rect[1] = min(rect[0], 1-rect[2]), min(rect[1], 1-rect[3])
            d["moved"] = True
            self.areas[self.selected].rect = rect
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        d, self._drag = self._drag, None
        if d is None:
            return
        kind, rect = d["kind"], d.get("rect")
        if kind == "pan" and not d["moved"] and "area" in d:
            self.chosen = -1
            self.select_area(d["area"] if not whole_frame(self.areas) else -1)
        elif kind == "corner" and len(self.points) == 4:
            self.alignmentChanged.emit(deepcopy(self.points))
        elif kind == "scale":
            length = self._line_length()
            if length < 3:
                self.line = None
            else:
                self.scaleDrawn.emit(length)
        elif kind in ("grip", "move") and d.get("moved"):
            self.areasChanged.emit(self.areas)
        elif rect and (rect[2]-rect[0])*self.scale > 8 and (rect[3]-rect[1])*self.scale > 8:
            self._add_area(rect) if kind == "area" else self._add_object(rect)
        self.update()

    def _line_length(self) -> float:
        a, b = self.line
        return float(np.hypot(b.x()-a.x(), b.y()-a.y()))

    def _add_area(self, rect) -> None:
        w, h = self.size_px
        areas = [] if whole_frame(self.areas) else list(self.areas)
        used = {a.name for a in areas}
        name = next(n for n in ["plate"]+[f"plate{i}" for i in range(2, 9999)] if n not in used)
        areas.append(ROI(name, [rect[0]/w, rect[1]/h, (rect[2]-rect[0])/w, (rect[3]-rect[1])/h], self.shape_name, *self.grid))
        self.areas = areas
        self.areasChanged.emit(areas)
        self.select_area(len(areas)-1)

    def _add_object(self, rect) -> None:
        name = self.cell_at((rect[0]+rect[2])/2, (rect[1]+rect[3])/2)
        if not name and self.areas:
            return
        self.objects.append({"box": rect, "roi": name, "id": None, "manual": True})
        self.chosen = len(self.objects)-1
        self.objectsChanged.emit({name})
        self.objectSelected.emit(self.chosen)

    def select_area(self, index: int) -> None:
        self.selected = index
        self.areaSelected.emit(index)
        self.update()

    def delete_selection(self) -> bool:
        if not self.enabled:
            return False
        if self.show_objects and 0 <= self.chosen < len(self.objects):
            name = self.objects.pop(self.chosen)["roi"]
            self.chosen = -1
            self.objectsChanged.emit({name})
            self.objectSelected.emit(-1)
        elif self.show_areas and 0 <= self.selected < len(self.areas):
            areas = [a for i, a in enumerate(self.areas) if i != self.selected]
            self.areas = areas or [ROI()]
            self.areasChanged.emit(self.areas)
            self.select_area(-1)
        else:
            return False
        self.update()
        return True

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.delete_selection():
            return
        super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if self.tool == SELECT:
            self.fit()

    def leaveEvent(self, _) -> None:
        self.hovered.emit(None)

    def wheelEvent(self, event) -> None:
        if self.image is None:
            return
        q = self.to_image(event.position())
        self.scale = float(np.clip(self.scale*1.0015**event.angleDelta().y(), .02, 40))
        self.offset = event.position()-q*self.scale
        self._fitted = False
        self.update()
