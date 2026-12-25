"""Pictures of a data set: a grid of small ones and a large one whose labels can be changed."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from PyQt6.QtCore import QAbstractListModel, QItemSelectionModel, QModelIndex, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QImageReader, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import QListView, QWidget

from .dataset import HIDDEN, VISIBLE, Dataset, Label, Picture, box_around, clean_box, clip

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SPLIT_COLORS = {"train": COLORS[0], "val": COLORS[1], "test": COLORS[2]}
SIDE = 132
NEAR = 9                # pixels on the screen


def class_color(index: int) -> QColor:
    """The first eight classes have their own color; names on the image tell further ones apart."""
    return QColor(COLORS[index % len(COLORS)])


class PictureModel(QAbstractListModel):
    loaded = pyqtSignal(str, QImage)

    def __init__(self):
        super().__init__()
        self.data_set: Dataset | None = None
        self.shown: list[Picture] = []
        self.images: OrderedDict[str, QImage] = OrderedDict()
        self.waiting: set[str] = set()
        self.pool = ThreadPoolExecutor(3)
        self.loaded.connect(self._loaded)

    def show(self, data_set, shown):
        self.beginResetModel()
        if data_set is not self.data_set:
            self.images.clear()
        self.data_set, self.shown = data_set, shown
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.shown)

    def data(self, index, role):
        if not index.isValid() or index.row() >= len(self.shown):
            return None
        p = self.shown[index.row()]
        if role == Qt.ItemDataRole.DecorationRole:
            return self.picture(p)
        if role == Qt.ItemDataRole.ToolTipRole:
            return p.name
        if role == Qt.ItemDataRole.SizeHintRole:
            return QSize(SIDE+8, SIDE+8)
        return None

    def picture(self, p: Picture) -> QPixmap:
        out = QPixmap(SIDE, SIDE)
        out.fill(QColor("#e9eeea"))
        image = self.images.get(p.name)
        if image is None:
            if p.name not in self.waiting:
                self.waiting.add(p.name)
                self.pool.submit(self._load, str(self.data_set.path(p)), p.name)
            return out
        self.images.move_to_end(p.name)
        painter = QPainter(out)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        x, y = (SIDE-image.width())/2, (SIDE-image.height())/2
        painter.drawImage(QPointF(x, y), image)
        for label in p.labels:
            painter.setPen(QPen(class_color(label.cls), 1.6))
            x1, y1, x2, y2 = label.box
            painter.drawRect(QRectF(x+x1*image.width(), y+y1*image.height(), (x2-x1)*image.width(), (y2-y1)*image.height()))
        painter.fillRect(QRectF(0, SIDE-5, SIDE, 5), QColor(SPLIT_COLORS[p.split]))
        if not p.labels:
            painter.fillRect(QRectF(0, 0, SIDE, SIDE-5), QColor(255, 255, 255, 90))
        painter.end()
        return out

    def _load(self, path, name):
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        size = reader.size()
        if size.isValid():
            reader.setScaledSize(size.scaled(SIDE, SIDE, Qt.AspectRatioMode.KeepAspectRatio))
        image = reader.read()
        try:
            self.loaded.emit(name, image if image.isNull() or max(image.width(), image.height()) <= SIDE else
                             image.scaled(SIDE, SIDE, Qt.AspectRatioMode.KeepAspectRatio))
        except RuntimeError:                # the window was closed in the meantime
            pass

    def _loaded(self, name, image):
        self.waiting.discard(name)
        self.images[name] = image
        while len(self.images) > 1500:
            self.images.popitem(last=False)
        self.refresh(name)

    def refresh(self, name=None):
        for row, p in enumerate(self.shown):
            if name is None or p.name == name:
                self.dataChanged.emit(self.index(row), self.index(row))


class Pictures(QListView):
    opened = pyqtSignal(object)

    def __init__(self):
        super().__init__(objectName="pictures")
        self.source = PictureModel()
        self.setModel(self.source)
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QListView.SelectionMode.ExtendedSelection)
        self.setIconSize(QSize(SIDE, SIDE))
        self.selectionModel().currentChanged.connect(lambda now, _: self.opened.emit(self.source.shown[now.row()] if now.isValid() and now.row() < len(self.source.shown) else None))

    def show_pictures(self, data_set, shown, current=None):
        self.source.show(data_set, shown)
        row = next((i for i, p in enumerate(shown) if p is current), 0 if shown else -1)
        if row >= 0:
            self.open_row(row)
        else:
            self.opened.emit(None)

    def open_row(self, row):
        if 0 <= row < len(self.source.shown):
            index = self.source.index(row)
            self.selectionModel().setCurrentIndex(index, QItemSelectionModel.SelectionFlag.ClearAndSelect)
            self.scrollTo(index)

    def step(self, by):
        self.open_row(self.currentIndex().row()+by)

    def chosen(self) -> list[Picture]:
        return [self.source.shown[i.row()] for i in self.selectedIndexes()]


class LabelCanvas(QWidget):
    """Drag on an empty place: new box. Click a box: move, resize or change it."""
    edited = pyqtSignal(object)             # the labels before the change
    selected = pyqtSignal(int)
    step = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(280, 240)
        self.data_set: Dataset | None = None
        self.picture: Picture | None = None
        self.image = QImage()
        self.hint = ""
        self.at, self.cls = -1, 0
        self.outlining, self.outline = False, []
        self.zoom, self.shift = 1., QPointF()
        self.drag = None
        self.mouse = QPointF()

    def show_picture(self, data_set, picture):
        if picture is not self.picture or data_set is not self.data_set:
            self.zoom, self.shift, self.outline = 1., QPointF(), []
            self.data_set, self.picture = data_set, picture
            reader = QImageReader(str(data_set.path(picture))) if picture else None
            if reader:
                reader.setAutoTransform(True)
            self.image = reader.read() if reader else QImage()
            self.select(-1)
        self.update()

    def select(self, index):
        self.at = index
        self.selected.emit(index)
        self.update()

    def label(self) -> Label | None:
        return self.picture.labels[self.at] if self.picture and 0 <= self.at < len(self.picture.labels) else None

    def change(self, function):
        """Every change goes through here, so it can be taken back."""
        before = deepcopy(self.picture.labels)
        function()
        self.edited.emit(before)
        self.update()

    # ------------------------------------------------------------ geometry

    def frame(self) -> QRectF:
        if self.image.isNull():
            return QRectF()
        scale = min(self.width()/self.image.width(), self.height()/self.image.height())*.98*self.zoom
        w, h = self.image.width()*scale, self.image.height()*scale
        return QRectF((self.width()-w)/2+self.shift.x(), (self.height()-h)/2+self.shift.y(), w, h)

    def to_screen(self, x, y) -> QPointF:
        f = self.frame()
        return QPointF(f.x()+x*f.width(), f.y()+y*f.height())

    def to_share(self, point) -> tuple[float, float]:
        f = self.frame()
        return clip((point.x()-f.x())/max(1, f.width())), clip((point.y()-f.y())/max(1, f.height()))

    def near(self, point, x, y) -> bool:
        d = self.to_screen(x, y)-point
        return d.x()**2+d.y()**2 <= NEAR**2

    @staticmethod
    def corners(box):
        x1, y1, x2, y2 = box
        return {(0, 1): (x1, y1), (2, 1): (x2, y1), (2, 3): (x2, y2), (0, 3): (x1, y2),
                (1,): ((x1+x2)/2, y1), (2,): (x2, (y1+y2)/2), (3,): ((x1+x2)/2, y2), (0,): (x1, (y1+y2)/2)}

    def hit(self, point):
        """What is under the mouse: a handle of the selected object first, then the smallest object."""
        chosen = self.label()
        if chosen:
            for i, p in enumerate(chosen.points or []):
                if p[2] and self.near(point, p[0], p[1]):
                    return "point", self.at, i
            for i, p in enumerate(chosen.polygon or []):
                if len(chosen.polygon) <= 60 and self.near(point, *p):
                    return "corner", self.at, i
            for sides, p in self.corners(chosen.box).items():
                if self.near(point, *p):
                    return "side", self.at, sides
        x, y = self.to_share(point)
        inside = [(i, (b[2]-b[0])*(b[3]-b[1])) for i, b in enumerate(x_.box for x_ in self.picture.labels) if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        return ("inside", min(inside, key=lambda v: v[1])[0], None) if inside else None

    # ------------------------------------------------------------ mouse and keys

    def mousePressEvent(self, event):
        self.setFocus()
        if self.picture is None or self.image.isNull():
            return
        point = event.position()
        if event.button() == Qt.MouseButton.MiddleButton or event.button() == Qt.MouseButton.RightButton and self.hit(point) is None:
            self.drag = "pan", point, QPointF(self.shift)
            return
        found = self.hit(point)
        if event.button() == Qt.MouseButton.RightButton:
            if found[0] == "point":                 # visible -> hidden -> visible
                p = self.label().points[found[2]]
                self.change(lambda: p.__setitem__(2, HIDDEN if p[2] == VISIBLE else VISIBLE))
            return
        if self.outlining:
            if len(self.outline) > 2 and self.near(point, *self.outline[0]):
                return self.close_outline()
            self.outline.append(self.to_share(point))
            return self.update()
        if found:
            if found[1] != self.at:
                self.select(found[1])
                found = "inside", found[1], None
            self.drag = found[0], point, deepcopy(self.label()), found[2], deepcopy(self.picture.labels)
        elif self.data_set.names:
            self.select(-1)
            self.drag = "new", point

    def mouseMoveEvent(self, event):
        self.mouse = point = event.position()
        if self.drag is None or self.picture is None:
            if self.outlining and self.outline:
                self.update()
            elif self.picture:
                found = self.hit(point)
                self.setCursor(Qt.CursorShape.CrossCursor if found is None or self.outlining else Qt.CursorShape.SizeAllCursor if found[0] == "inside" else Qt.CursorShape.PointingHandCursor)
            return
        kind = self.drag[0]
        if kind == "pan":
            self.shift = self.drag[2]+point-self.drag[1]
        elif kind != "new":
            _, start, old, detail, _ = self.drag
            now, (x, y), (x0, y0) = self.label(), self.to_share(point), self.to_share(start)
            if kind == "point":
                now.points[detail] = [x, y, old.points[detail][2]]
            elif kind == "corner":
                now.polygon[detail] = [x, y]
                now.box = box_around(now.polygon) or now.box
            else:
                x1, y1, x2, y2 = old.box
                if kind == "inside":
                    dx, dy = max(-x1, min(1-x2, x-x0)), max(-y1, min(1-y2, y-y0))
                    box = [x1+dx, y1+dy, x2+dx, y2+dy]
                else:
                    box = list(old.box)
                    for side in detail:
                        box[side] = (x, y)[side % 2]
                fit_label(now, old, clean_box(box) or old.box)
        self.update()

    def mouseReleaseEvent(self, event):
        drag, self.drag = self.drag, None
        if drag is None or self.picture is None:
            return
        if drag[0] == "new":
            (x0, y0), (x1, y1) = self.to_share(drag[1]), self.to_share(event.position())
            box = clean_box([x0, y0, x1, y1])
            if box and (event.position()-drag[1]).manhattanLength() > 8:
                self.add(Label(self.cls, box, None, along(box, len(self.data_set.keypoints)) or None))
        elif drag[0] != "pan" and self.picture.labels != drag[4]:
            self.edited.emit(drag[4])
        self.update()

    def add(self, label):
        self.change(lambda: self.picture.labels.append(label))
        self.select(len(self.picture.labels)-1)

    def close_outline(self):
        points, self.outline = [list(p) for p in self.outline], []
        box = box_around(points) if len(points) > 2 else None
        if box:
            self.add(Label(self.cls, box, points, along(box, len(self.data_set.keypoints)) or None))
        self.update()

    def set_outlining(self, on):
        self.outlining, self.outline = on, []
        self.update()

    def mouseDoubleClickEvent(self, event):
        if self.outlining:
            self.close_outline()

    def wheelEvent(self, event):
        if self.image.isNull():
            return
        before = self.to_share(event.position())
        self.zoom = min(30., max(1., self.zoom*1.2**(event.angleDelta().y()/120)))
        if self.zoom == 1:
            self.shift = QPointF()
        else:
            self.shift += event.position()-self.to_screen(*before)
        self.update()

    def set_class(self, index):
        self.cls = index
        label = self.label()
        if label and label.cls != index:
            self.change(lambda: setattr(label, "cls", index))

    def delete(self):
        if self.label():
            at = self.at
            self.change(lambda: self.picture.labels.pop(at))
            self.select(-1)

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.outline.pop() if self.outline else self.delete()
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.step.emit(-1 if key == Qt.Key.Key_Left else 1)
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.outline:
            self.close_outline()
        elif key == Qt.Key.Key_Escape:
            self.outline = []
            self.select(-1)
        elif self.data_set and Qt.Key.Key_1 <= key <= Qt.Key.Key_9 and key-Qt.Key.Key_1 < len(self.data_set.names):
            self.set_class(key-Qt.Key.Key_1)
            self.selected.emit(self.at)
        else:
            return super().keyPressEvent(event)
        self.update()

    # ------------------------------------------------------------ painting

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#172a2e"))
        if self.image.isNull():
            painter.setPen(QColor("#dfeae5"))
            painter.drawText(QRectF(self.rect()).adjusted(40, 0, -40, 0), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.hint)
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.zoom < 4)
        painter.drawImage(self.frame(), self.image)
        for i, label in enumerate(self.picture.labels):
            self.paint_label(painter, label, i == self.at)
        painter.setPen(QPen(class_color(self.cls), 2, Qt.PenStyle.DashLine))
        if self.drag and self.drag[0] == "new":
            painter.drawRect(QRectF(self.drag[1], self.mouse).normalized())
        if self.outline:
            painter.drawPolyline(QPolygonF([*(self.to_screen(*p) for p in self.outline), self.mouse]))
            painter.setBrush(QColor("white"))
            painter.drawEllipse(self.to_screen(*self.outline[0]), 5, 5)

    def paint_label(self, painter, label, chosen):
        color = class_color(label.cls)
        a, b = self.to_screen(*label.box[:2]), self.to_screen(*label.box[2:])
        painter.setPen(QPen(color, 3 if chosen else 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if label.polygon:
            fill = QColor(color)
            fill.setAlpha(60)
            painter.setBrush(fill)
            painter.drawPolygon(QPolygonF([self.to_screen(*p) for p in label.polygon]))
            painter.setBrush(Qt.BrushStyle.NoBrush)
        if chosen or not label.polygon:
            painter.drawRect(QRectF(a, b))
        name = self.data_set.names[label.cls] if label.cls < len(self.data_set.names) else "?"
        width = painter.fontMetrics().horizontalAdvance(name)+10
        tag = QRectF(a.x()-1, a.y()-20 if a.y() > 20 else a.y(), width, 20)
        painter.fillRect(tag, QColor(23, 42, 46, 210))
        painter.fillRect(QRectF(tag.x(), tag.y(), 3, 20), color)
        painter.setPen(QColor("white"))
        painter.drawText(tag.adjusted(2, 0, 0, 0), Qt.AlignmentFlag.AlignCenter, name)
        for i, p in enumerate(label.points or []):
            if p[2]:
                painter.setPen(QPen(QColor("white"), 1.5))
                painter.setBrush(color if p[2] == VISIBLE else QColor(0, 0, 0, 0))
                center = self.to_screen(p[0], p[1])
                painter.drawEllipse(center, 5, 5)
                if chosen:
                    text = self.data_set.keypoints[i]
                    tag = QRectF(center.x()+9, center.y()+8, painter.fontMetrics().horizontalAdvance(text)+8, 18)
                    painter.fillRect(tag, QColor(23, 42, 46, 170))
                    painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, text)
        if chosen:
            painter.setPen(QPen(color, 1.5))
            painter.setBrush(QColor("white"))
            for p in self.corners(label.box).values():
                q = self.to_screen(*p)
                painter.drawRect(QRectF(q.x()-4, q.y()-4, 8, 8))
            if label.polygon and len(label.polygon) <= 60:
                for p in label.polygon:
                    painter.drawEllipse(self.to_screen(*p), 4, 4)
        painter.setBrush(Qt.BrushStyle.NoBrush)


def fit_label(now: Label, old: Label, box: list[float]) -> None:
    """Outline and keypoints follow their box."""
    now.box = box
    w, h = (box[2]-box[0])/(old.box[2]-old.box[0]), (box[3]-box[1])/(old.box[3]-old.box[1])

    def place(x, y):
        return clip(box[0]+(x-old.box[0])*w), clip(box[1]+(y-old.box[1])*h)
    if old.polygon:
        now.polygon = [list(place(*p)) for p in old.polygon]
    if old.points:
        now.points = [[*place(p[0], p[1]), p[2]] if p[2] else list(p) for p in old.points]


def along(box, count) -> list[list[float]]:
    """Keypoints of a new box, in a row along its longer side, ready to be moved into place."""
    x1, y1, x2, y2 = box
    shares = [(i+.5)/count for i in range(count)]
    if x2-x1 >= y2-y1:
        return [[x1+s*(x2-x1), (y1+y2)/2, VISIBLE] for s in shares]
    return [[(x1+x2)/2, y1+s*(y2-y1), VISIBLE] for s in shares]
