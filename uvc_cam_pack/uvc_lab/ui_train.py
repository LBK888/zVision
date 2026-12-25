"""Step 08: from labeled images to a model of your own. Four pages: images, changes, settings, training."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import random
import re
import threading
import time

import cv2
import numpy as np
from PyQt6.QtCore import QObject, QPointF, QRectF, QSize, QTimer, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices, QFont, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider,
    QSpinBox, QSplitter, QStyle, QStyledItemDelegate, QTabWidget, QToolButton, QToolTip, QVBoxLayout, QWidget,
)

from . import augment, dataset, engine, models, sources, training
from .dataset import SPLITS, TASKS, Dataset, Label, clean_box
from .geometry import GeometryProcessor
from .config import geometry_override
from .label_canvas import SPLIT_COLORS, LabelCanvas, Pictures, class_color
from .storage import read_image, trash
from .training import Training, family_name
from .training_report import best_epoch, curves, duration, nice_step, percent, write_report
from .widgets import Fold, Task, fit_narrow, label

CARD, GB = 148, 2**30
INK, QUIET, GRID = QColor("#24343b"), QColor("#5f736d"), QColor("#e3e9e4")
NEW, ALL, EMPTY = "<new>", -1, -2


# ---------------------------------------------------------------- the running training

class Runner(QObject):
    """The one training that may run. It outlives the pages, which are built anew for another language."""
    event = pyqtSignal(str, object)
    ended = pyqtSignal(object)              # the error, or None

    def __init__(self):
        super().__init__()
        self.task = self.training = None
        self.preparing = threading.Event()
        self.live: dict = {}

    @property
    def active(self) -> bool:
        return self.task is not None

    def start(self, make, language):
        self.preparing, self.training, self.live, self.failure = threading.Event(), None, {"state": "preparing", "log": []}, None

        def run(task):
            def status(kind, data):
                task.statusEvent.emit((kind, data))
            found = make(status, self.preparing)
            if self.preparing.is_set():
                training.shutil.rmtree(found.folder, ignore_errors=True)
                raise engine.Cancelled()
            self.training = found
            status("train_prepared", {})
            folder = found.run()
            if found.record["state"] == "completed":
                write_report(folder, language)
            return folder
        self.task = Task(run)
        self.task.statusEvent.connect(self.receive)
        self.task.failed.connect(lambda error: setattr(self, "failure", error))
        self.task.finished.connect(self.finish)
        self.task.start()

    def receive(self, message):
        kind, data = message
        if kind == "train_log":
            self.live["log"] = (self.live["log"]+[data["line"]])[-400:]
        elif kind == "train_batch":
            self.live.update(state="running", batch=data)
        elif kind == "train_start":
            self.live.update(state="running", start=data, since=time.monotonic(), batch=None)
        elif kind == "train_testing":
            self.live.update(state="testing")
        elif kind == "base_download":
            self.live.update(state="download", download=data)
        elif kind == "train_prepared":
            self.live.update(state="loading")
        self.event.emit(kind, data)

    def finish(self):
        task, self.task = self.task, None
        self.live["state"] = ""
        task.deleteLater()
        self.ended.emit(self.failure)

    def stop(self, now=False):
        self.preparing.set()
        if self.training is not None:
            self.training.stop()
            if now and self.training.asked < 2:
                self.training.stop()

    def shut(self):
        if self.active:
            self.stop(now=True)
            self.task.wait(20000)


# ---------------------------------------------------------------- small drawings

def plain_name(folder: str) -> str:
    """The name of the experiment without the date and number of its folder."""
    found = re.fullmatch(r"\d{8}_\d{6}_(.+?)(?:_(?:recording|tracking|video))?(?:_[0-9a-f]{8})?", folder)
    return found[1] if found else folder


class Chart(QWidget):
    """Lines over epochs. The pointer shows the values of one epoch."""
    def __init__(self, t):
        super().__init__()
        self.t, self.title, self.lines, self.best, self.at = t, "", [], None, None
        self.setMinimumSize(150, 190)
        self.setMouseTracking(True)

    def show_lines(self, title, lines, best=None):
        self.title, self.lines, self.best = title, [x for x in lines if x[2]], best
        self.update()

    def frame(self):
        return QRectF(42, 54, self.width()-54, self.height()-80)

    def span(self):
        first, last = min(p[0][0] for *_, p in self.lines), max(p[-1][0] for *_, p in self.lines)
        return first, max(last, first+1)

    def mouseMoveEvent(self, event):
        if not self.lines:
            return
        f, (first, last) = self.frame(), self.span()
        n = round(first+(event.position().x()-f.x())/max(1, f.width())*(last-first))
        known = {k for *_, p in self.lines for k, _ in p}
        self.at = min(known, key=lambda k: abs(k-n))
        text = [self.t("epoch_n", n=self.at)]+[f"{self.t(name)}: {dict(p)[self.at]:.4g}" for name, _, p in self.lines if self.at in dict(p)]
        QToolTip.showText(event.globalPosition().toPoint(), "\n".join(text), self)
        self.update()

    def leaveEvent(self, _):
        self.at = None
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(INK)
        bold = QFont(self.font())
        bold.setWeight(QFont.Weight.DemiBold)
        p.setFont(bold)
        p.drawText(QRectF(4, 0, self.width()-8, 20), Qt.AlignmentFlag.AlignVCenter, p.fontMetrics().elidedText(self.title, Qt.TextElideMode.ElideRight, self.width()-8))
        p.setFont(self.font())
        f = self.frame()
        if not self.lines:
            p.setPen(QUIET)
            p.drawText(f, Qt.AlignmentFlag.AlignCenter, self.t("chart_waiting"))
            return
        x = 4.
        for name, color, _ in self.lines:
            text = self.t(name)
            p.setPen(QPen(QColor(color), 2.5))
            p.drawLine(QPointF(x, 32), QPointF(x+14, 32))
            p.setPen(QUIET)
            width = p.fontMetrics().horizontalAdvance(text)
            p.drawText(QRectF(x+19, 22, width+4, 20), Qt.AlignmentFlag.AlignVCenter, text)
            x += width+36
        (first, last), values = self.span(), sorted(v for *_, q in self.lines for _, v in q)
        high, middle = max(values[-1], 1e-9), values[len(values)//2]
        if high > 1 and middle > 0:             # single outliers of the loss; scores never exceed 1
            high = min(high, 4*middle)
        step = nice_step(high)
        high = step*-(-high//step)

        def place(n, v):
            return QPointF(f.x()+(n-first)/(last-first)*f.width(), f.bottom()-min(1, v/high)*f.height())
        k = 0
        while k*step <= high*1.001:
            y = place(first, k*step).y()
            p.setPen(QPen(GRID, 1))
            p.drawLine(QPointF(f.x(), y), QPointF(f.right(), y))
            p.setPen(QUIET)
            p.drawText(QRectF(0, y-9, 36, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{k*step:g}")
            k += 1
        for n, side in ((first, Qt.AlignmentFlag.AlignLeft), (last, Qt.AlignmentFlag.AlignRight)):
            p.drawText(QRectF(f.x(), f.bottom()+4, f.width(), 18), side | Qt.AlignmentFlag.AlignVCenter, str(n))
        if self.best is not None:
            p.setPen(QPen(QUIET, 1.5, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(place(self.best, 0).x(), f.y()), QPointF(place(self.best, 0).x(), f.bottom()))
        if self.at is not None:
            p.setPen(QPen(QUIET, 1))
            p.drawLine(QPointF(place(self.at, 0).x(), f.y()), QPointF(place(self.at, 0).x(), f.bottom()))
        for _, color, points in self.lines:
            p.setPen(QPen(QColor(color), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            if len(points) == 1:
                p.setBrush(QColor(color))
                p.drawEllipse(place(*points[0]), 3, 3)
                p.setBrush(Qt.BrushStyle.NoBrush)
            else:
                p.drawPolyline(QPolygonF([place(*q) for q in points]))


class SplitBar(QWidget):
    """How the images are divided."""
    def __init__(self, t):
        super().__init__()
        self.t, self.counts = t, dict.fromkeys(SPLITS, 0)
        self.setFixedHeight(74)

    def show_counts(self, counts):
        self.counts = counts
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        total, x = sum(self.counts.values()), 0.
        p.setPen(Qt.PenStyle.NoPen)
        if not total:
            p.setBrush(GRID)
            p.drawRoundedRect(QRectF(0, 2, self.width(), 10), 3, 3)
        for s, n in self.counts.items():
            if n:
                width = n/total*self.width()
                p.setBrush(QColor(SPLIT_COLORS[s]))
                p.drawRoundedRect(QRectF(x, 2, max(2, width-2), 10), 3, 3)
                x += width
        for row, (s, n) in enumerate(self.counts.items()):
            y = 18+row*18
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(SPLIT_COLORS[s]))
            p.drawEllipse(QPointF(5, y+9), 4, 4)
            p.setPen(INK)
            p.drawText(QRectF(16, y, self.width()-16, 18), Qt.AlignmentFlag.AlignVCenter, self.t("split_"+s))
            p.drawText(QRectF(16, y, self.width()-18, 18), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                       self.t("n_images", n=n)+(f"  {100*n/total:.0f} %" if total else ""))


class ClassRow(QStyledItemDelegate):
    """Color, name and number of a class, with a thin bar for its share."""
    def sizeHint(self, option, index):
        return QSize(100, 36)

    def paint(self, p, option, index):
        cls, name, count, most = index.data(Qt.ItemDataRole.UserRole)
        r = QRectF(option.rect)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if option.state & QStyle.StateFlag.State_Selected:
            p.fillRect(r, QColor("#dcece5"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(class_color(cls))
        p.drawRoundedRect(QRectF(r.x()+8, r.y()+8, 10, 10), 3, 3)
        p.drawRoundedRect(QRectF(r.x()+24, r.bottom()-9, max(2, (r.width()-34)*count/max(1, most)) if count else 0, 4), 2, 2)
        p.setPen(INK)
        number = f"{count}"
        room = p.fontMetrics().horizontalAdvance(number)+16
        shown = p.fontMetrics().elidedText(f"{cls+1}  {name}", Qt.TextElideMode.ElideRight, int(r.width()-34-room))
        p.drawText(r.adjusted(24, 3, -10, -12), Qt.AlignmentFlag.AlignVCenter, shown)
        p.drawText(r.adjusted(24, 3, -10, -12), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, number)
        p.restore()


def pixmap(image: np.ndarray) -> QPixmap:
    h, w = image.shape[:2]
    return QPixmap.fromImage(QImage(np.ascontiguousarray(image).data, w, h, 3*w, QImage.Format.Format_BGR888).copy())


class Card(QFrame):
    """One kind of change: what it does to an image, and how much of it is wanted."""
    changed = pyqtSignal(str, float)

    def __init__(self, change: augment.Change, t):
        super().__init__(objectName="card")
        self.change, self.t, self.value = change, t, change.default
        self.setFixedWidth(CARD+20)
        self.setToolTip(t("aug_"+change.key+"_tip"))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 8)
        layout.setSpacing(4)
        self.image = QLabel()
        self.image.setFixedSize(CARD, CARD*3//4)
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.image)
        layout.addWidget(label(t("aug_"+change.key), "strong"))
        line = QHBoxLayout()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, round(change.high/change.step))
        self.slider.valueChanged.connect(self.moved)
        self.number = QLabel(objectName="muted")
        self.number.setMinimumWidth(52)
        self.number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        line.addWidget(self.slider, 1)
        line.addWidget(self.number)
        layout.addLayout(line)

    def moved(self, position):
        self.value = round(position*self.change.step, 6)
        self.show_number()
        self.changed.emit(self.change.key, self.value)

    def set_value(self, value):
        self.value = float(value)
        self.slider.blockSignals(True)
        self.slider.setValue(round(value/self.change.step))
        self.slider.blockSignals(False)
        self.show_number()

    def show_number(self):
        c, v = self.change, self.value
        chance = c.key in ("fliplr", "flipud", "bgr", "mosaic", "mixup", "cutmix", "copy_paste") or c.group == "quality"
        self.number.setText(self.t("aug_off") if not v else f"{100*v:.0f} %" if chance else f"±{v:.0f}°" if c.key in ("degrees", "shear") else f"{v:.{c.decimals}f}")

    def show_picture(self, pictures, boxes):
        image = augment.show(self.change.key, self.value, pictures[0], pictures[1:], boxes)
        shown = pixmap(image).scaled(CARD, CARD*3//4, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        if not self.value:                  # switched off: the unchanged image, faded
            faded = QPixmap(shown.size())
            faded.fill(QColor("white"))
            p = QPainter(faded)
            p.setOpacity(.35)
            p.drawPixmap(0, 0, shown)
            p.end()
            shown = faded
        self.image.setPixmap(shown)


class Flow(QWidget):
    """As many cards per row as fit."""
    def __init__(self, cards):
        super().__init__()
        self.cards, self.columns = cards, 0
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(10)
        self.grid.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.arrange(4)

    def arrange(self, columns):
        if columns != self.columns:
            self.columns = columns
            for i, card in enumerate(self.cards):
                self.grid.addWidget(card, i//columns, i % columns)

    def resizeEvent(self, event):
        self.arrange(max(1, (event.size().width()+10)//(CARD+30)))

    def minimumSizeHint(self):
        return QSize(CARD+30, super().minimumSizeHint().height())


# ---------------------------------------------------------------- the step

class Trainer(QWidget):
    progress_changed = pyqtSignal(str)          # short text for the list of steps

    def __init__(self, window, before: "Trainer | None" = None):
        super().__init__()
        self.window_, self.t = window, window.t
        self.runner = before.runner if before else Runner()
        self.data: Dataset | None = before.data if before else None
        self.info: dict = before.info if before else {}
        self.newest: str = before.newest if before else ""
        self.bases: list = before.bases if before else training.known_bases()
        self.changes = dict(before.changes) if before else dict(augment.PRESETS["from_above"])
        self.choice = dict(before.choice) if before else {"task": "", "family": "", "size": "", "own": "", "name": "", "extra": ""}
        self.args = dict(before.args) if before else {**training.MAIN, **training.MORE}
        self.looked = before.looked if before else False
        self.job = None
        self.unsaved = False
        if before:
            before.save()
            self.runner.event.disconnect(before.on_event)
            self.runner.ended.disconnect(before.on_end)
        self.save_timer = QTimer(self, singleShot=True, interval=1500, timeout=self.save)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 8)
        layout.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(QLabel(self.t("training"), objectName="title"))
        self.machine = label("", "muted")
        self.machine.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(self.machine, 1)
        self.install_button = self.button("components", self.install)
        self.update_button = self.button("update_training", self.ask_update)
        self.restore_button = self.button("restore_training", self.ask_restore)
        for b in (self.install_button, self.update_button, self.restore_button):
            head.addWidget(b)
        layout.addLayout(head)
        self.notice = label("", "warning")
        layout.addWidget(self.notice)
        self.waiting = QFrame(objectName="strip")
        line = QHBoxLayout(self.waiting)
        line.setContentsMargins(8, 4, 8, 4)
        self.waiting_text = QLabel()
        self.waiting_bar = QProgressBar(textVisible=False)
        line.addWidget(self.waiting_text, 1)
        line.addWidget(self.waiting_bar, 1)
        line.addWidget(self.button("cancel", lambda: self.job and self.job.stop.set()))
        self.waiting.hide()
        layout.addWidget(self.waiting)
        self.tabs = QTabWidget()
        self.images, self.adding, self.settings, self.running = DataPage(self), ChangesPage(self), SettingsPage(self), RunPage(self)
        for page, key in ((self.images, "train_data"), (self.adding, "train_changes"), (self.settings, "train_settings"), (self.running, "train_run")):
            self.tabs.addTab(page, self.t(key))
        self.tabs.currentChanged.connect(lambda _: self.refresh_page())
        layout.addWidget(self.tabs, 1)
        self.runner.event.connect(self.on_event)
        self.runner.ended.connect(self.on_end)
        self.show_machine()
        self.images.fill_list()
        self.refresh_page()

    # ------------------------------------------------------------ helpers

    def button(self, key, handler, style=None):
        b = QPushButton(self.t(key))
        if style:
            b.setObjectName(style)
        b.clicked.connect(lambda: handler())
        return b

    def menu_button(self, key, entries):
        b = QToolButton(text=self.t(key), popupMode=QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        for name, handler in entries:
            menu.addAction(self.t(name), handler) if name else menu.addSeparator()
        b.setMenu(menu)
        return b

    def explain(self, error):
        self.window_.show_error(self.window_.readable(error), getattr(error, "details", ""))

    def attempt(self, function):
        try:
            return function()
        except Exception as error:
            self.explain(error)

    def work(self, text, function, done, undo=lambda: None):
        """function(progress, stop) in the background. Meanwhile the images cannot be changed."""
        if self.job:
            return
        stop, last = threading.Event(), [0.]

        def run(task):
            def progress(now, total):
                if time.monotonic()-last[0] > .1 or now == total:
                    last[0] = time.monotonic()
                    task.statusEvent.emit((now, total))
            result = function(progress, stop)
            if stop.is_set():
                raise engine.Cancelled()
            return result
        self.job = Task(run)
        self.job.stop = stop
        outcome = {}
        self.job.statusEvent.connect(lambda n: (self.waiting_bar.setRange(0, max(1, n[1])), self.waiting_bar.setValue(n[0])))
        self.job.result.connect(lambda value: outcome.update(value=value))
        self.job.failed.connect(lambda error: outcome.update(error=error))

        def end():
            job, self.job = self.job, None
            job.deleteLater()
            self.waiting.hide()
            self.set_busy(False)
            if "error" in outcome:
                undo()
                self.images.fill_list()
                self.refresh_page()
                if not isinstance(outcome["error"], engine.Cancelled):
                    self.explain(outcome["error"])
            else:
                done(outcome["value"])
        self.job.finished.connect(end)
        self.waiting_text.setText(text)
        self.waiting_bar.setRange(0, 0)
        self.waiting.show()
        self.set_busy(True)
        self.job.start()

    def set_busy(self, on):
        for w in (self.images, self.update_button, self.restore_button):
            w.setEnabled(not on)
        for w in (self.window_.language, self.window_.settings_button):         # both build the pages anew
            w.setEnabled(not on and self.window_.task is None)

    def refresh_page(self):
        page = self.tabs.currentWidget()
        if page is not self.images:
            self.save()
        page.refresh()

    # ------------------------------------------------------------ data set

    def changed(self):
        self.unsaved = True
        self.save_timer.start()

    def save(self):
        if self.unsaved and self.data is not None and not self.job:
            self.unsaved = False
            self.attempt(self.data.save)

    def shut(self) -> bool:
        """False: the person wants to go on."""
        if self.runner.active and self.window_.ask("training", self.t("close_training"), self.t("close_training_info"), ["stop_and_close"], cancel="go_on")[0] is None:
            return False
        if self.job:
            self.job.stop.set()
            self.job.wait(20000)
            self.job = None
        self.save()
        self.runner.shut()
        self.images.pictures.source.pool.shutdown(wait=False, cancel_futures=True)
        return True

    # ------------------------------------------------------------ computer and version

    def opened(self):
        """The step is shown. What needs the network or the other Python is looked up once."""
        if self.window_.services and not self.looked:
            self.looked = True
            self.look_up()
        self.show_machine()
        self.refresh_page()

    def look_up(self):
        def told(info):
            self.info = info
            self.show_machine()
            self.settings.fill()

        def listed(found):
            self.bases = found
            self.settings.fill()
        if training.interpreter() is not None:
            self.window_.background(training.information, told, lambda error: self.window_.log(str(error)))
        self.window_.background(training.newest, lambda version: (setattr(self, "newest", version), self.show_machine()), lambda error: self.window_.log(str(error)))
        self.window_.background(training.online_bases, listed, lambda error: self.window_.log(str(error)))

    def gpus(self) -> list[dict]:
        return self.info.get("gpus", [])

    def show_machine(self):
        version, ready = self.info.get("ultralytics", ""), engine.installed()
        parts = [f"{g['name']} · {g['total']/GB:.0f} GB" for g in self.gpus()]
        if version:
            newer = self.newest and training.version(self.newest) > training.version(version)
            parts.append(f"ultralytics {version}"+(" "+self.t("newer_version", version=self.newest) if newer else ""))
        self.machine.setText("   ·   ".join(parts))
        if not ready and not self.gpus():
            text = "train_needs"
        elif self.info and not self.gpus():
            text = "train_no_gpu"
        elif version and self.newest and training.version(self.newest) > training.version(version):
            text = "train_old_version"
        else:
            text = ""
        self.notice.setText(self.t(text) if text else "")
        self.notice.setVisible(bool(text))
        self.install_button.setVisible(text == "train_needs")
        self.update_button.setVisible(ready or bool(self.info))
        self.restore_button.setVisible(engine.newer_ultralytics().is_dir())

    def install(self):
        self.window_.install_components()

    def ask_update(self):
        if self.runner.active:
            return self.window_.confirm_info("training", self.t("wait_for_training"))
        now = self.info.get("ultralytics", "?")
        if not self.window_.confirm("update_training", self.t("update_training_text", now=now, new=self.newest or "?")):
            return

        def run(progress, stop):
            bases = training.online_bases()
            info = training.information()
            if training.version(training.newest()) > training.version(info["ultralytics"]):
                info = training.update(lambda line: None, stop)
            return bases, info

        def done(found):
            self.bases, self.info = found
            self.newest = self.info["ultralytics"] if training.version(self.info["ultralytics"]) > training.version(self.newest) else self.newest
            self.window_.worker.close()             # the next analysis uses the new version too
            self.show_machine()
            self.settings.fill()
            self.window_.set_state(self.t("training_updated", version=self.info["ultralytics"], n=len(self.bases)))
        self.work(self.t("updating_training"), run, done)

    def ask_restore(self):
        if self.runner.active:
            return self.window_.confirm_info("training", self.t("wait_for_training"))
        if self.window_.confirm("restore_training", self.t("restore_training_text")):
            self.window_.worker.close()
            self.work(self.t("updating_training"), lambda progress, stop: (training.restore(), training.information())[1],
                      lambda info: (setattr(self, "info", info), self.show_machine(), self.settings.fill()))

    # ------------------------------------------------------------ training

    def start(self, make):
        self.runner.start(make, self.window_.config.language)
        self.settings.refresh()
        self.tabs.setCurrentWidget(self.running)
        self.running.fill_list(select="live")
        self.on_event("train_preparing", {})

    def on_event(self, kind, data):
        if kind == "train_epoch":
            self.progress_changed.emit(f"{data['epoch']}/{data['epochs']}")
        elif kind in ("train_preparing", "train_prepared"):
            self.progress_changed.emit("…")
        self.running.on_event(kind, data)

    def on_end(self, error):
        self.progress_changed.emit("")
        self.running.fill_list(select=self.runner.training.folder if self.runner.training else None)
        self.settings.refresh()
        if error is not None and not isinstance(error, engine.Cancelled):
            self.explain(error)
        elif error is None and self.runner.training.record["state"] == "completed":
            self.window_.set_state(self.t("training_done", name=self.runner.training.record["name"]))


# ---------------------------------------------------------------- 1 images and labels

class DataPage(QWidget):
    def __init__(self, trainer: Trainer):
        super().__init__()
        self.trainer, self.t = trainer, trainer.t
        self.history: list = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        head = QHBoxLayout()
        self.sets = QComboBox()
        self.sets.setMinimumWidth(220)
        self.sets.activated.connect(lambda _: self.open(self.sets.currentData()))
        head.addWidget(self.sets, 1)
        head.addWidget(trainer.button("open_package", self.choose_package))
        self.add_button = trainer.menu_button("add_images", [("add_results", self.add_results), ("add_marks", self.add_marks), (None, None),
                                                             ("add_folder", self.choose_package_folder), ("add_plain", self.add_plain)])
        head.addWidget(self.add_button)
        self.more_button = trainer.menu_button("more", [("rename_set", self.rename_set), ("export_set", self.export), ("open_folder", self.open_folder), (None, None), ("delete_set", self.delete_set)])
        head.addWidget(self.more_button)
        layout.addLayout(head)
        self.note = label("", "note")
        self.note.hide()
        layout.addWidget(self.note)
        body = QSplitter()
        body.setChildrenCollapsible(False)
        layout.addWidget(body, 1)
        body.addWidget(self.build_grid())
        body.addWidget(self.build_editor())
        body.addWidget(self.build_side())
        body.setStretchFactor(1, 1)
        body.setSizes([310, 620, 270])
        for key, handler in ((QKeySequence.StandardKey.Undo, self.undo), (QKeySequence.StandardKey.SelectAll, self.pictures.selectAll)):
            QShortcut(QKeySequence(key), self, handler, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)

    @property
    def data(self) -> Dataset | None:
        return self.trainer.data

    def build_grid(self):
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 6, 0)
        line = QHBoxLayout()
        self.split_filter, self.class_filter = QComboBox(), QComboBox()
        self.split_filter.addItem(self.t("all_images"), "")
        for s in SPLITS:
            self.split_filter.addItem(self.t("split_"+s), s)
        for w in (self.split_filter, self.class_filter):
            w.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            w.setMinimumContentsLength(3)
            w.activated.connect(lambda _: self.show_pictures())
            line.addWidget(w, 1)
        layout.addLayout(line)
        self.pictures = Pictures()
        self.pictures.setMinimumWidth(158)
        self.pictures.opened.connect(self.picture_opened)
        self.pictures.selectionModel().selectionChanged.connect(lambda *_: self.show_selection())
        layout.addWidget(self.pictures, 1)
        self.selection = QLabel(objectName="muted")
        layout.addWidget(self.selection)
        line = QHBoxLayout()
        self.move_button = self.trainer.menu_button("move_to", [("split_"+s, lambda s=s: self.move(s)) for s in SPLITS])
        self.remove_button = self.trainer.button("remove_images", self.remove_pictures, "danger")
        line.addWidget(self.move_button)
        line.addWidget(self.remove_button)
        line.addStretch()
        layout.addLayout(line)
        return box

    def build_editor(self):
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(6, 0, 6, 0)
        line = QHBoxLayout()
        self.box_tool = QToolButton(text=self.t("draw_box"), checkable=True, checked=True)
        self.outline_tool = QToolButton(text=self.t("draw_outline"), checkable=True)
        self.outline_tool.setToolTip(self.t("draw_outline_tip"))
        self.box_tool.clicked.connect(lambda: self.set_outlining(False))
        self.outline_tool.clicked.connect(lambda: self.set_outlining(True))
        line.addWidget(self.box_tool)
        line.addWidget(self.outline_tool)
        self.class_box = QComboBox()
        self.class_box.setMinimumWidth(110)
        self.class_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.class_box.activated.connect(self.class_chosen)
        line.addWidget(self.class_box, 1)
        layout.addLayout(line)
        self.canvas = LabelCanvas()
        self.canvas.hint = self.t("dataset_empty")
        self.canvas.edited.connect(self.edited)
        self.canvas.selected.connect(self.label_selected)
        self.canvas.step.connect(lambda by: self.pictures.step(by))
        layout.addWidget(self.canvas, 1)
        line = QHBoxLayout()
        line.addWidget(self.trainer.button("previous", lambda: self.pictures.step(-1)))
        line.addWidget(self.trainer.button("next", lambda: self.pictures.step(1)))
        line.addStretch()
        self.delete_label = self.trainer.button("delete_label", lambda: self.canvas.delete())
        self.undo_button = self.trainer.button("undo", self.undo)
        line.addWidget(self.delete_label)
        line.addWidget(self.undo_button)
        layout.addLayout(line)
        self.name = QLabel(objectName="muted")
        self.name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.name)
        layout.addWidget(label(self.t("label_keys")))
        return box

    def build_side(self):
        side = QWidget()
        layout = QVBoxLayout(side)
        layout.setContentsMargins(10, 0, 4, 8)
        layout.addWidget(label(self.t("classes"), "section"))
        self.classes = QListWidget()
        self.classes.setItemDelegate(ClassRow(self.classes))
        self.classes.setMinimumHeight(110)
        self.classes.currentRowChanged.connect(self.class_row)
        self.classes.itemDoubleClicked.connect(lambda _: self.rename_class())
        layout.addWidget(self.classes, 1)
        line = QHBoxLayout()
        self.class_buttons = [self.trainer.button("add_class", self.add_class), self.trainer.button("rename", self.rename_class), self.trainer.button("delete_now", self.delete_class, "danger")]
        for b in self.class_buttons:
            line.addWidget(b)
        layout.addLayout(line)
        layout.addSpacing(6)
        layout.addWidget(label(self.t("division"), "section"))
        self.split_bar = SplitBar(self.t)
        layout.addWidget(self.split_bar)
        grid = QGridLayout()
        self.ratio = []
        for i, (s, value) in enumerate(zip(SPLITS, (70, 20, 10))):
            number = QSpinBox()
            number.setRange(0, 100)
            number.setValue(value)
            number.setSuffix(" %")
            self.ratio.append(number)
            grid.addWidget(label(self.t("split_"+s)), 0, i)
            grid.addWidget(number, 1, i)
        layout.addLayout(grid)
        self.by_recording = QCheckBox(self.t("by_recording"))
        self.by_recording.setToolTip(self.t("by_recording_tip"))
        layout.addWidget(self.by_recording)
        self.divide_button = self.trainer.button("divide_again", self.divide)
        layout.addWidget(self.divide_button)
        self.advice = label("", "warning")
        layout.addWidget(self.advice)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setMinimumWidth(262)
        area.setMaximumWidth(400)
        fit_narrow(side)
        for number in self.ratio:
            number.setMinimumWidth(66)
        for b in self.class_buttons:
            b.setMinimumWidth(50)
            b.setStyleSheet("padding: 7px 4px;")
        area.setWidget(side)
        return area

    # ------------------------------------------------------------ which data set

    @staticmethod
    def folder() -> Path:
        return training.home()/"datasets"

    def fill_list(self):
        self.sets.clear()
        if self.data is None:
            self.sets.addItem(self.t("choose_set"), None)
        for path in dataset.listed(self.folder()):
            self.sets.addItem(self.data.name if self.data is not None and path == self.data.folder else self.stored_name(path), path)
        if self.data is not None:
            self.sets.setCurrentIndex(next((i for i in range(self.sets.count()) if self.sets.itemData(i) == self.data.folder), -1))

    @staticmethod
    def stored_name(path: Path) -> str:
        """The name is near the start of the file, which can be many megabytes long."""
        with (path/dataset.FILE).open(encoding="utf-8") as f:
            found = re.search(r'"name": ("(?:[^"\\]|\\.)*")', f.read(3000))
        return json.loads(found[1]) if found else path.name

    def open(self, path):
        if path is None or self.data is not None and path == self.data.folder:
            return
        self.trainer.save()
        self.use(self.trainer.attempt(lambda: Dataset.load(path)))

    def use(self, data, current=None):
        if data is None and self.data is not None:
            return self.fill_list()
        self.trainer.data = data
        self.history.clear()
        self.note.hide()
        self.fill_list()
        self.refresh(current)

    def new_set(self, name: str) -> Dataset:
        safe = re.sub(r'[^\w\- ]+', "_", name).strip()[:60] or "dataset"
        folder, n = self.folder()/safe, 2
        while folder.exists():
            folder, n = self.folder()/f"{safe} {n}", n+1
        return Dataset(folder, folder.name)

    def rename_set(self):
        if self.data is not None:
            name, ok = self.trainer.window_.ask_text("rename_set", self.t("rename_set"), self.data.name)
            if ok and name.strip():
                self.data.name = name.strip()
                self.trainer.changed()
                self.fill_list()

    def open_folder(self):
        if self.data is not None:
            self.trainer.window_.open_folder(self.data.folder)

    def export(self):
        if self.data is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, self.t("export_set"), f"{self.data.folder.name}.zip", "ZIP (*.zip)")
        if path:
            data = self.data
            self.trainer.work(self.t("writing_zip"), lambda progress, stop: data.export_zip(Path(path), progress),
                              lambda target: self.trainer.window_.set_state(self.t("saved_in", path=target)))

    def delete_set(self):
        data, window = self.data, self.trainer.window_
        if data is None or window.ask("delete_set", self.t("delete_set_text", name=data.name, n=len(data.pictures)), self.t("delete_info"), ["delete_now"],
                                      icon=QMessageBox.Icon.Warning)[0] is None:
            return
        self.trainer.save_timer.stop()
        self.trainer.unsaved = False
        self.canvas.show_picture(None, None)
        if not trash(data.folder):
            if window.ask("delete_set", self.t("delete_no_bin", name=data.name), "", ["delete_forever"], icon=QMessageBox.Icon.Warning)[0] is None:
                return self.refresh()
            training.shutil.rmtree(data.folder)
        self.trainer.data = None
        self.use(None)

    # ------------------------------------------------------------ adding

    def choose_package(self):
        path, _ = QFileDialog.getOpenFileName(self, self.t("open_package"), "", "Roboflow / YOLO (*.zip)")
        if path:
            self.add_package(Path(path))

    def choose_package_folder(self):
        path = QFileDialog.getExistingDirectory(self, self.t("add_folder"))
        if path:
            self.add_package(Path(path))

    def add_package(self, path: Path):
        """A download: as a data set of its own, or joined with the open one."""
        joined = False
        if self.data is not None and self.data.pictures:
            answer = self.trainer.window_.ask("open_package", self.t("package_where", name=path.name), self.t("package_where_info", name=self.data.name), ["as_new_set", "into_this_set"])[0]
            if answer is None:
                return
            joined = answer == "into_this_set"
        self.fill_in(joined, path.stem, self.t("reading_package", name=path.name), lambda data, progress, stop: data.add_package(path, progress, stop), self.package_added)

    def fill_in(self, joined, name, text, function, done):
        """Add images; after an error or a stop the data set is as it was."""
        self.trainer.save()
        data = self.data if joined and self.data is not None else self.new_set(name)
        count, before = len(data.pictures), (list(data.names), list(data.keypoints), list(data.flip))

        def run(progress, stop):
            result = function(data, progress, stop)
            if not stop.is_set():
                data.save()
            return result

        def undo():
            data.remove(data.pictures[count:])
            data.names, data.keypoints, data.flip = before
            if not count and data is not self.data:
                training.shutil.rmtree(data.folder, ignore_errors=True)     # it was only just made

        def finish(result):
            added = data.pictures[count:]
            self.use(data, added[0] if added else None)
            done(result, added)
        self.trainer.work(text, run, finish, undo)

    def package_added(self, result, added):
        text = self.t("package_added", images=result["images"], objects=result["objects"])
        if result["bad"]:
            text += self.t("package_bad", n=result["bad"])
        if result["without_file"]:
            text += self.t("package_unlabeled", n=result["without_file"])
        self.say(text)

    def say(self, text):
        self.note.setText(text)
        self.note.setVisible(bool(text))

    def add_plain(self):
        paths, _ = QFileDialog.getOpenFileNames(self, self.t("add_plain"), "", "Images (*"+" *".join(dataset.PICTURES)+")")
        self.add_pictures([Path(p) for p in paths])

    def add_pictures(self, files: list[Path]):
        files, ratio = [p for p in files if p.suffix.lower() in dataset.PICTURES], self.wanted_ratio()
        if files:
            def run(data, progress, stop):
                added = data.add_files(files, progress, stop)
                data.place_new(added, ratio)
                return added
            self.fill_in(True, files[0].parent.name, self.t("adding_images"), run, lambda _, added: self.say(self.t("images_added", n=len(added))))

    def add_results(self):
        window = self.trainer.window_
        ed = window.editor
        if ed.doc is not None and ed.run and ed.doc.version != ed._applied_version:
            answer = window.ask("add_results", self.t("apply_first"), "", ["apply_and_go_on", "without_corrections"])[0]
            if answer is None:
                return
            if answer == "apply_and_go_on":
                ed.apply_to_run()
        dialog = ResultsDialog(self.trainer)
        if not dialog.exec():
            return
        run, count, classes = dialog.run, dialog.count.value(), dialog.classes()
        ratio = self.wanted_ratio()

        def add(data, progress, stop):
            added = data.add_run(run, count, classes, progress, stop)
            data.place_new(added, ratio)
            return added
        self.fill_in(True, plain_name(run.name), self.t("adding_images"), add, lambda _, added: self.say(self.t("results_added", n=len(added), objects=sum(len(p.labels) for p in added))))

    def add_marks(self):
        """Objects marked on the frames of step 04, cut out the way the analysis sees them."""
        window = self.trainer.window_
        marks = {k: deepcopy(v) for k, v in window.marks.items() if v}
        if window.source is None or not marks:
            return window.confirm_info("add_marks", self.t("no_marks"))
        names = self.data.names if self.data is not None else []
        name, ok = window.ask_choice("add_marks", self.t("marks_class", n=sum(map(len, marks.values()))), names or ["animal"])
        if not ok or not name.strip():
            return
        window.save_geometry()
        source, geometry, cropped, whole, ratio = sources.inspect(window.source.path), deepcopy(window.config.geometry), window.cropped(), window.whole(), self.wanted_ratio()

        def add(data, progress, stop):
            cls, added = data.class_number(name), []
            try:
                for done, ((stream, index), objects) in enumerate(sorted(marks.items()), 1):
                    if stop.is_set():
                        break
                    image = source.read(index, stream) if stream else source.read(index)
                    for key, tile, found in cut(image, stream, objects, geometry, cropped, whole):
                        h, w = tile.shape[:2]
                        labels = [Label(cls, box) for x1, y1, x2, y2 in found if (box := clean_box([x1/w, y1/h, x2/w, y2/h]))]
                        if labels:
                            added.append(data.add_image(tile, labels, f"{source.path.stem[:60]}_{key.replace('/', '_')}_{index:06d}.jpg", f"{source.path.name}/{key}", source.path.name))
                    progress(done, len(marks))
            finally:
                source.close()
            data.place_new(added, ratio)
            return added
        self.fill_in(True, window.source.path.stem, self.t("adding_images"), add, lambda _, added: self.say(self.t("results_added", n=len(added), objects=sum(len(p.labels) for p in added))))

    # ------------------------------------------------------------ pictures

    def refresh(self, current=None):
        """Everything on the page follows the data set."""
        has = self.data is not None
        chosen = self.class_filter.currentData()
        self.class_filter.clear()
        self.class_filter.addItem(self.t("all_classes"), ALL)
        self.class_filter.addItem(self.t("unlabeled"), EMPTY)
        self.class_box.clear()
        for i, name in enumerate(self.data.names if has else []):
            icon = QPixmap(12, 12)
            icon.fill(class_color(i))
            self.class_filter.addItem(QIcon(icon), name, i)
            self.class_box.addItem(QIcon(icon), name, i)
        self.class_filter.setCurrentIndex(max(0, self.class_filter.findData(chosen)))
        self.canvas.cls = min(self.canvas.cls, max(0, len(self.data.names)-1)) if has else 0
        self.class_box.setCurrentIndex(self.canvas.cls if has and self.data.names else -1)
        for w in (self.more_button, self.divide_button, self.box_tool, self.outline_tool, *self.class_buttons, *self.ratio, self.by_recording, self.move_button, self.remove_button):
            w.setEnabled(has)
        self.show_facts()
        self.show_pictures(current or self.canvas.picture)

    def show_facts(self):
        has = self.data is not None
        facts = self.data.facts() if has else {"images": dict.fromkeys(SPLITS, 0), "objects": {s: [] for s in SPLITS}}
        self.split_bar.show_counts(facts["images"])
        counts = [sum(x) for x in zip(*facts["objects"].values())] if has else []
        row = self.classes.currentRow()
        self.classes.blockSignals(True)
        self.classes.clear()
        for i, name in enumerate(self.data.names if has else []):
            item = QListWidgetItem(self.classes)
            item.setData(Qt.ItemDataRole.UserRole, (i, name, counts[i], max(counts)))
            item.setToolTip(name)
        self.classes.setCurrentRow(row if row < self.classes.count() else -1)
        self.classes.blockSignals(False)
        text = []
        if has and self.data.pictures:
            if not facts["images"]["val"]:
                text.append(self.t("advice_no_val"))
            elif not facts["images"]["test"]:
                text.append(self.t("advice_no_test"))
            if sum(facts["images"].values())-sum(facts["unlabeled"].values()) < 50:
                text.append(self.t("advice_few"))
        self.advice.setText("\n".join(text))
        self.advice.setVisible(bool(text))
        self.undo_button.setEnabled(bool(self.history))

    def show_pictures(self, current=None):
        shown = []
        if self.data is not None:
            split, cls = self.split_filter.currentData(), self.class_filter.currentData()
            shown = [p for p in self.data.pictures if (not split or p.split == split) and
                     (cls == ALL or (not p.labels if cls == EMPTY else any(x.cls == cls for x in p.labels)))]
        self.pictures.show_pictures(self.data, shown, current or self.canvas.picture)
        self.show_selection()

    def picture_opened(self, picture):
        self.canvas.show_picture(self.data if picture else None, picture)
        self.canvas.hint = self.t("dataset_empty" if self.data is None else "no_picture")
        self.name.setText(f"{self.t('split_'+picture.split)}  ·  {picture.size[0]} × {picture.size[1]}  ·  {picture.original}" if picture else "")
        self.name.setToolTip(picture.name if picture else "")
        self.delete_label.setEnabled(False)

    def show_selection(self):
        n = len(self.pictures.selectedIndexes())
        self.selection.setText(self.t("selected_images", n=n, total=len(self.pictures.source.shown)))

    def move(self, split):
        for p in self.pictures.chosen():
            p.split = split
        self.trainer.changed()
        self.show_facts()
        self.show_pictures()

    def remove_pictures(self):
        chosen, window = self.pictures.chosen(), self.trainer.window_
        if chosen and window.ask("remove_images", self.t("remove_images_text", n=len(chosen)), self.t("remove_images_info"), ["delete_now"], icon=QMessageBox.Icon.Warning)[0]:
            row = min(i.row() for i in self.pictures.selectedIndexes())
            shown = [p for p in self.pictures.source.shown if p not in chosen]
            self.canvas.show_picture(None, None)
            self.data.remove(chosen)
            self.history = [h for h in self.history if not any(h[0] is p for p in chosen)]
            self.trainer.changed()
            self.show_facts()
            self.show_pictures(shown[min(row, len(shown)-1)] if shown else None)

    # ------------------------------------------------------------ labels

    def set_outlining(self, on):
        self.box_tool.setChecked(not on)
        self.outline_tool.setChecked(on)
        self.canvas.set_outlining(on)
        self.canvas.setFocus()

    def edited(self, before):
        self.history.append((self.canvas.picture, before))
        del self.history[:-500]
        self.labels_changed(self.canvas.picture)

    def labels_changed(self, picture):
        self.trainer.changed()
        self.pictures.source.refresh(picture.name)
        self.show_facts()

    def undo(self):
        if self.history:
            picture, before = self.history.pop()
            picture.labels = before
            if picture not in self.pictures.source.shown:
                self.split_filter.setCurrentIndex(0)
                self.class_filter.setCurrentIndex(0)
            if picture is not self.canvas.picture:
                self.show_pictures(picture)
            self.canvas.select(-1)
            self.labels_changed(picture)

    def label_selected(self, _):
        chosen = self.canvas.label()
        self.delete_label.setEnabled(chosen is not None)
        self.class_box.setCurrentIndex(chosen.cls if chosen else self.canvas.cls if self.class_box.count() else -1)

    def class_chosen(self, index):
        self.canvas.set_class(index)
        self.canvas.setFocus()

    # ------------------------------------------------------------ classes and division

    def class_row(self, row):
        if row >= 0:
            self.canvas.cls = row
            if self.canvas.label() is None:
                self.class_box.setCurrentIndex(row)

    def add_class(self):
        name, ok = self.trainer.window_.ask_text("add_class", self.t("class_name"), "")
        if ok and name.strip():
            self.canvas.cls = self.data.class_number(name)
            self.trainer.changed()
            self.refresh()

    def rename_class(self):
        row = self.classes.currentRow()
        if row < 0:
            return
        name, ok = self.trainer.window_.ask_text("rename", self.t("rename_class_hint"), self.data.names[row])
        if not ok or name.strip() == self.data.names[row]:
            return
        joined = any(i != row and n.lower() == name.strip().lower() for i, n in enumerate(self.data.names))
        if joined and not self.trainer.window_.confirm("rename", self.t("join_classes", a=self.data.names[row], b=name.strip())):
            return
        self.trainer.attempt(lambda: self.data.rename_class(row, name))
        self.classes_changed()

    def delete_class(self):
        row, window = self.classes.currentRow(), self.trainer.window_
        if row >= 0:
            n = sum(x.cls == row for p in self.data.pictures for x in p.labels)
            if n and window.ask("delete_now", self.t("delete_class_text", name=self.data.names[row], n=n), "", ["delete_now"], icon=QMessageBox.Icon.Warning)[0] is None:
                return
            self.data.remove_class(row)
            self.classes_changed()

    def classes_changed(self):
        self.history.clear()                    # the numbers in older labels no longer fit
        self.canvas.select(-1)
        self.trainer.changed()
        self.refresh()

    def wanted_ratio(self):
        values = tuple(float(x.value()) for x in self.ratio)
        return values if values[0] > 0 else (70., 20., 10.)

    def divide(self):
        def run():
            self.data.divide(tuple(float(x.value()) for x in self.ratio), self.by_recording.isChecked(), random.randrange(1 << 30))
            self.trainer.changed()
            self.refresh()
            self.say(self.t("set_divided"))
        self.trainer.attempt(run)


def cut(image, stream, objects, geometry, cropped, whole):
    """(name, image, boxes) of every area that contains objects."""
    if cropped:
        return [(stream, image, [o["box"] for o in objects])]
    cfg = geometry_override(geometry, geometry.per_camera.get(stream.split("/")[0], {})) if whole else deepcopy(geometry)
    cfg.stabilize = False
    found = []
    for tile in GeometryProcessor(cfg).apply(image)[0]:
        key = f"{stream}/{tile.key}" if whole else tile.key
        left, top = tile.bounds[:2]
        boxes = [[x1-left, y1-top, x2-left, y2-top] for x1, y1, x2, y2 in (o["box"] for o in objects if o["roi"] == key)]
        if boxes:
            found.append((key, tile.image, boxes))
    return found


class ResultsDialog(QDialog):
    """Which experiment, how many images, and what its classes are called here."""
    def __init__(self, trainer: Trainer):
        super().__init__(trainer)
        self.trainer, self.t, self.run, self.rows = trainer, trainer.t, None, []
        self.setWindowTitle(self.t("add_results"))
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)
        layout.addWidget(label(self.t("add_results_hint")))
        line = QHBoxLayout()
        self.runs = QComboBox()
        self.runs.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.runs.setMinimumContentsLength(30)
        window = trainer.window_
        for path, kind in sources.recent_runs(Path(window.config.storage.directory)):
            if kind != "capture":
                self.runs.addItem(path.name, path)
        if window.review_run is not None and self.runs.findData(window.review_run) >= 0:
            self.runs.setCurrentIndex(self.runs.findData(window.review_run))
        self.runs.currentIndexChanged.connect(lambda _: self.look(self.runs.currentData()))
        line.addWidget(self.runs, 1)
        line.addWidget(trainer.button("choose_folder", self.browse))
        layout.addLayout(line)
        form = QFormLayout()
        self.count = QSpinBox()
        self.count.setRange(1, 5000)
        self.count.setValue(100)
        form.addRow(self.t("images_to_add"), self.count)
        layout.addLayout(form)
        layout.addWidget(label(self.t("class_mapping"), "section"))
        self.table = QFormLayout()
        layout.addLayout(self.table)
        self.nothing = label(self.t("run_without_objects"), "warning")
        layout.addWidget(self.nothing)
        self.buttons = QDialogButtonBox()
        self.add = self.buttons.addButton(self.t("add_images"), QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.addButton(self.t("cancel"), QDialogButtonBox.ButtonRole.RejectRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.look(self.runs.currentData())

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, self.t("open_run"), self.trainer.window_.config.storage.directory)
        if path and (Path(path)/"records.sqlite").is_file():
            if self.runs.findData(Path(path)) < 0:
                self.runs.insertItem(0, Path(path).name, Path(path))
            self.runs.setCurrentIndex(self.runs.findData(Path(path)))

    def look(self, run):
        self.run = run
        while self.table.rowCount():
            self.table.removeRow(0)
        self.rows = []
        found = self.trainer.attempt(lambda: dataset.classes_in(run)) if run else {}
        known = self.trainer.data.names if self.trainer.data is not None else []
        for name, n in (found or {}).items():
            box = QComboBox(editable=True)
            box.addItems(list(dict.fromkeys([name, *known])))
            same = next((k for k in known if k.lower() == name.lower()), known[0] if len(known) == 1 else name)
            box.setCurrentText(same)
            use = QCheckBox(self.t("class_objects", name=name, n=n))
            use.setChecked(True)
            use.toggled.connect(box.setEnabled)
            self.table.addRow(use, box)
            self.rows.append((name, use, box))
        self.nothing.setVisible(not self.rows)
        self.add.setEnabled(bool(self.rows))

    def classes(self) -> dict[str, str]:
        return {name: box.currentText().strip() for name, use, box in self.rows if use.isChecked() and box.currentText().strip()}


# ---------------------------------------------------------------- 2 changes to the images

class ChangesPage(QWidget):
    def __init__(self, trainer: Trainer):
        super().__init__()
        self.trainer, self.t, self.examples, self.of = trainer, trainer.t, [], None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.addWidget(label(self.t("changes_hint")))
        line = QHBoxLayout()
        for key in augment.PRESETS:
            b = trainer.button("preset_"+key, lambda key=key: self.preset(key))
            b.setToolTip(self.t("preset_"+key+"_tip"))
            line.addWidget(b)
        line.addStretch()
        line.addWidget(trainer.button("other_picture", self.other))
        layout.addLayout(line)
        content = QWidget()
        inside = QVBoxLayout(content)
        inside.setContentsMargins(0, 4, 8, 8)
        self.cards = {}
        for group in augment.GROUPS:
            inside.addWidget(label(self.t("aug_group_"+group), "section"))
            cards = [Card(c, self.t) for c in augment.CHANGES if c.group == group]
            for card in cards:
                card.changed.connect(self.changed)
                self.cards[card.change.key] = card
            inside.addWidget(Flow(cards))
        inside.addWidget(label(self.t("aug_classify_note")))
        inside.addStretch()
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(content)
        layout.addWidget(area, 1)

    def refresh(self):
        if not self.examples or self.of is not self.trainer.data:
            self.other()
        segment = self.trainer.settings.task() == "segment"
        self.cards["copy_paste"].setEnabled(segment)
        for key, card in self.cards.items():
            card.set_value(self.trainer.changes.get(key, 0))
            card.show_picture(self.examples, self.box)

    def other(self):
        """Four pictures of the data set, or of the simulated plate until there is one."""
        data, self.box, self.of = self.trainer.data, None, self.trainer.data
        chosen = [p for p in data.pictures if p.labels] if data is not None else []
        self.examples = []
        for p in random.sample(chosen, min(4, len(chosen))):
            try:
                image = read_image(data.path(p))
            except OSError:
                continue
            h, w = image.shape[:2]
            scale = max(280/w, 210/h)
            left, top = (round(w*scale)-280)//2, (round(h*scale)-210)//2
            if not self.examples:
                x1, y1, x2, y2 = p.labels[0].box
                self.box = [min(279, max(0, v)) for v in (x1*w*scale-left, y1*h*scale-top, x2*w*scale-left, y2*h*scale-top)]
                if self.box[2]-self.box[0] < 4 or self.box[3]-self.box[1] < 4:
                    self.box = None
            image = cv2.resize(image, (max(280, round(w*scale)), max(210, round(h*scale))), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            self.examples.append(image[top:top+210, left:left+280].copy())
        while self.examples and len(self.examples) < 4:
            self.examples.append(cv2.flip(self.examples[len(self.examples) % max(1, len(chosen))], len(self.examples) % 2))
        if not self.examples:
            self.examples = augment.sample_pictures()
        for card in self.cards.values():
            card.show_picture(self.examples, self.box)

    def preset(self, key):
        self.trainer.changes = dict(augment.PRESETS[key])
        self.refresh()

    def changed(self, key, value):
        self.trainer.changes[key] = value
        self.cards[key].show_picture(self.examples, self.box)


# ---------------------------------------------------------------- 3 model and settings

class SettingsPage(QWidget):
    def __init__(self, trainer: Trainer):
        super().__init__()
        self.trainer, self.t = trainer, trainer.t
        choice, args = trainer.choice, trainer.args
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 8, 0, 0)
        left, right = QWidget(), QWidget()
        for w in (left, right):
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            area.setWidget(w)
            outer.addWidget(area, 1)
        a, b = QVBoxLayout(left), QVBoxLayout(right)
        a.setContentsMargins(0, 0, 16, 0)
        b.setContentsMargins(8, 0, 12, 0)
        a.addWidget(label(self.t("what_to_learn"), "section"))
        form = window_form(a)
        self.tasks = QComboBox()
        for key in TASKS:
            self.tasks.addItem(self.t("task_"+key), key)
        self.tasks.activated.connect(lambda _: self.set_choice("task", self.tasks.currentData()))
        form.addRow(self.t("task"), self.tasks)
        self.task_note = label("")
        a.addWidget(self.task_note)
        a.addWidget(label(self.t("base_model"), "section"))
        form = window_form(a)
        self.family, self.size = QComboBox(), QComboBox()
        self.family.activated.connect(self.family_chosen)
        self.size.activated.connect(lambda _: self.set_choice("size", self.size.currentData()))
        form.addRow(self.t("family"), self.family)
        form.addRow(self.t("model_size"), self.size)
        self.base_note = label("")
        a.addWidget(self.base_note)
        a.addWidget(label(self.t("main_settings"), "section"))
        form = window_form(a)
        self.name = QLineEdit(choice["name"])
        self.name.textEdited.connect(lambda text: choice.__setitem__("name", text.strip()))
        form.addRow(self.t("model_name"), self.name)
        self.fields = {}
        self.number(form, "epochs", 1, 5000)
        self.number(form, "patience", 0, 5000)
        self.imgsz = QComboBox()
        for side in (320, 416, 512, 640, 768, 896, 1024, 1280, 1536, 1920):
            self.imgsz.addItem(f"{side} px", side)
        self.imgsz.setCurrentIndex(max(0, self.imgsz.findData(args["imgsz"])))
        self.imgsz.currentIndexChanged.connect(lambda _: (args.__setitem__("imgsz", self.imgsz.currentData()), self.show_size()))
        form.addRow(self.t("arg_imgsz"), self.imgsz)
        self.size_note = label("")
        form.addRow(self.size_note)
        batch = self.number(form, "batch", 0, 1024)
        batch.setSpecialValueText(self.t("batch_auto"))
        batch.setToolTip(self.t("batch_tip"))
        self.device = QComboBox()
        self.device.activated.connect(lambda _: args.__setitem__("device", self.device.currentData()))
        form.addRow(self.t("device"), self.device)
        a.addStretch()
        b.addWidget(label(self.t("before_start"), "section"))
        self.summary = label("", "plain")
        b.addWidget(self.summary)
        self.warnings = label("", "warning")
        b.addWidget(self.warnings)
        self.start_button = trainer.button("start_training", self.start, "primary")
        b.addWidget(self.start_button)
        b.addSpacing(8)
        more = Fold(self.t("more_settings"))
        form = window_form(more.body)
        optimizer = QComboBox()
        optimizer.addItems(training.OPTIMIZERS)
        optimizer.setCurrentText(args["optimizer"])
        optimizer.currentTextChanged.connect(lambda text: args.__setitem__("optimizer", text))
        form.addRow(self.t("arg_optimizer"), optimizer)
        for key, low, high, decimals in (("lr0", 0, 1, 5), ("lrf", 0, 1, 4), ("momentum", 0, 1, 3), ("weight_decay", 0, 1, 5), ("warmup_epochs", 0, 50, 1), ("close_mosaic", 0, 1000, 0),
                                         ("freeze", 0, 100, 0), ("dropout", 0, 1, 2), ("box", 0, 100, 2), ("cls", 0, 100, 2), ("dfl", 0, 100, 2), ("seed", 0, 1 << 30, 0),
                                         ("workers", 0, 64, 0), ("save_period", -1, 1000, 0)):
            self.number(form, key, low, high, decimals)
        for key in ("cos_lr", "single_cls", "amp", "cache"):
            box = QCheckBox(self.t("arg_"+key))
            box.setToolTip(self.t("arg_"+key+"_tip"))
            box.setChecked(bool(args[key]))
            box.toggled.connect(lambda on, key=key: args.__setitem__(key, on))
            form.addRow(box)
        more.body.addWidget(label(self.t("extra_arguments")))
        self.extra = QPlainTextEdit(choice["extra"])
        self.extra.setPlaceholderText("nbs=64\nlabel_smoothing=0.0")
        self.extra.setMaximumHeight(90)
        self.extra.textChanged.connect(lambda: choice.__setitem__("extra", self.extra.toPlainText()))
        more.body.addWidget(self.extra)
        b.addWidget(more)
        b.addStretch()
        fit_narrow(self)
        self.fill()

    def number(self, form, key, low, high, decimals=0):
        args = self.trainer.args
        edit = QDoubleSpinBox() if decimals else QSpinBox()
        if decimals:
            edit.setDecimals(decimals)
            edit.setSingleStep(10**-min(2, decimals))
        edit.setRange(low, high)
        edit.setValue(args[key])
        edit.setToolTip(self.t("arg_"+key+"_tip"))
        edit.valueChanged.connect(lambda value: (args.__setitem__(key, value), self.show_summary()))
        name = QLabel(self.t("arg_"+key))
        name.setToolTip(edit.toolTip())
        form.addRow(name, edit)
        self.fields[key] = edit
        return edit

    # ------------------------------------------------------------ what can be chosen

    def task(self) -> str:
        data, wanted = self.trainer.data, self.trainer.choice["task"]
        return wanted or (data.task if data is not None else "detect")

    def available(self) -> list[training.Base]:
        bases = [b for b in training.with_plans(self.trainer.bases, self.trainer.info.get("plans", [])) if b.task == self.task()]
        return sorted(bases, key=lambda b: (training.order(b.family), training.SIZES.index(b.size)))

    def known(self, base) -> bool:
        """Whether the installed version can build this family."""
        plans = self.trainer.info.get("plans", [])
        return not plans or any(p.startswith(base.family) for p in plans)

    def base(self) -> training.Base | None:
        return next((b for b in self.available() if (b.family, b.size) == (self.trainer.choice["family"], self.trainer.choice["size"])), None)

    def set_choice(self, key, value):
        self.trainer.choice[key] = value
        self.fill()

    def family_chosen(self, _):
        value, choice = self.family.currentData(), self.trainer.choice
        if value == NEW:
            path, _ = QFileDialog.getOpenFileName(self, self.t("own_model"), str(models.folder()), "YOLO (*.pt)")
            if path:
                choice.update(family="", own=path)
        elif isinstance(value, Path):
            choice.update(family="", own=str(value))
        else:
            choice.update(family=value, own="")
        self.fill()

    def fill(self):
        t, choice, data = self.t, self.trainer.choice, self.trainer.data
        self.tasks.setCurrentIndex(TASKS.index(self.task()))
        available = self.available()
        families = list(dict.fromkeys(b.family for b in available))
        if not choice["own"] and choice["family"] not in families:
            choice["family"] = next((f for f in families if self.known(next(b for b in available if b.family == f))), "")
        self.family.clear()
        for f in families:
            unknown = not self.known(next(b for b in available if b.family == f))
            self.family.addItem(family_name(f)+("  "+t("needs_update") if unknown else ""), f)
        own = [Path(m.path) for m in models.installed() if m.path.endswith(".pt")]
        if choice["own"] and Path(choice["own"]) not in own:
            own.insert(0, Path(choice["own"]))
        if own:
            self.family.insertSeparator(self.family.count())
        for path in own:
            self.family.addItem(t("continue_with", name=path.name), path)
        self.family.addItem(t("model_browse"), NEW)
        if choice["own"]:
            self.family.setCurrentIndex(next(i for i in range(self.family.count()) if self.family.itemData(i) == Path(choice["own"])))
        else:
            self.family.setCurrentIndex(self.family.findData(choice["family"]) if choice["family"] else -1)
        sizes = [b for b in available if b.family == choice["family"]]
        if sizes and choice["size"] not in [b.size for b in sizes]:
            choice["size"] = next((b.size for wanted in ("s", "l", "c", "b") for b in sizes if b.size == wanted), sizes[0].size)
        self.size.clear()
        for b in sizes:
            words = t("size_"+b.size) if b.size in ("n", "s", "m", "l", "x") else ""
            self.size.addItem("  ·  ".join(filter(None, [b.size, words, f"{b.bytes/1e6:.0f} MB", t("downloaded") if b.installed else ""])), b.size)
        self.size.setCurrentIndex(self.size.findData(choice["size"]))
        self.size.setEnabled(bool(sizes))
        base = self.base()
        self.base_note.setText(t("own_model_note") if choice["own"] else t("no_bases") if not available else t("plan_note", family=family_name(base.family)) if base and base.plan else
                               t("rtdetr_note") if base and base.family == "rtdetr" else t("base_note"))
        self.task_note.setText(t("task_"+self.task()+"_note"))
        self.device.clear()
        for g in self.trainer.gpus():
            self.device.addItem(f"{g['name']}  ({g['free']/GB:.0f} / {g['total']/GB:.0f} GB)", g["id"])
        self.device.addItem(t("cpu_slow"), "cpu")
        if not self.trainer.gpus() and self.trainer.info:
            self.trainer.args["device"] = "cpu"
        elif self.device.findData(self.trainer.args["device"]) < 0 and self.trainer.gpus():
            self.trainer.args["device"] = self.trainer.gpus()[0]["id"]
        self.device.setCurrentIndex(self.device.findData(self.trainer.args["device"]))
        self.name.setPlaceholderText(self.default_name(data))
        self.show_size()

    def default_name(self, data):
        choice = self.trainer.choice
        model = Path(choice["own"]).stem if choice["own"] else f"{choice['family']}{choice['size']}{training.TASK_ENDING[self.task()]}"
        return f"{data.name}-{model}" if data is not None else model

    def show_size(self):
        data, side = self.trainer.data, self.trainer.args["imgsz"]
        size = data.object_size(side) if data is not None else None
        self.size_note.setText("" if size is None else self.t("object_size_small" if size < 16 else "object_size", n=f"{size:.0f}", side=side))
        self.size_note.setVisible(size is not None)
        self.show_summary()

    def refresh(self):
        self.fill()

    def show_summary(self):
        t, data, warnings = self.t, self.trainer.data, []
        if data is None:
            self.summary.setText(t("no_dataset"))
        else:
            facts = data.facts()
            self.summary.setText(t("start_summary", name=data.name, train=facts["images"]["train"], val=facts["images"]["val"], test=facts["images"]["test"],
                                   objects=sum(map(sum, facts["objects"].values())), classes=len(data.names), epochs=self.trainer.args["epochs"]))
            problems = data.problems(self.task())
            if problems["no_outline"]:
                warnings.append(t("warn_outline", n=problems["no_outline"], total=problems["labels"]))
            if problems["no_points"] and data.keypoints:
                warnings.append(t("warn_points", n=problems["no_points"], total=problems["labels"]))
            if not facts["images"]["test"]:
                warnings.append(t("advice_no_test"))
            missing = [n for i, n in enumerate(data.names) if not facts["objects"]["train"][i]]
            if missing:
                warnings.append(t("warn_class", names=", ".join(missing[:8])))
        base = self.base()
        if base and not self.known(base):
            warnings.append(t("warn_version", family=family_name(base.family)))
        self.warnings.setText("\n".join(warnings))
        self.warnings.setVisible(bool(warnings))
        self.start_button.setEnabled(data is not None and not self.trainer.runner.active)
        self.start_button.setText(t("training_active" if self.trainer.runner.active else "start_training"))

    # ------------------------------------------------------------ go

    def start(self):
        trainer, window = self.trainer, self.trainer.window_
        if trainer.job or trainer.runner.active:
            return

        def go():
            data, task, choice, base = trainer.data, self.task(), trainer.choice, self.base()
            if training.interpreter() is None:
                raise training.Problem("training_needs_components")
            training.check_data(data, task)
            if base is None and not choice["own"]:
                raise training.Problem("no_base")
            extra = training.extra_arguments(choice["extra"], trainer.info.get("arguments", {}))
            if trainer.args["device"] == "cpu" and not window.confirm("training", self.t("cpu_question"), "start_anyway", "cancel"):
                return
            trainer.save()
            args = {**trainer.args, **extra, "batch": trainer.args["batch"] or -1}
            if trainer.args["device"] == "cpu" and args["batch"] < 0:
                args["batch"] = 8                   # the automatic size only measures graphics memory
            changes, name = dict(trainer.changes), choice["name"] or self.default_name(data)
            snapshot = deepcopy(data)

            def make(status, stop):
                if base is not None:
                    weights = training.download(base, lambda now, total: status("base_download", {"name": base.name, "current": now, "total": total}), stop)
                else:
                    weights = Path(choice["own"])
                return Training.create(snapshot, task, weights, base.plan if base else "", args, changes, name, weights.name, status)
            trainer.start(make)
        trainer.attempt(go)


def window_form(layout) -> QFormLayout:
    form = QFormLayout()
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setVerticalSpacing(7)
    layout.addLayout(form)
    return form


# ---------------------------------------------------------------- 4 progress and reports

class RunPage(QWidget):
    def __init__(self, trainer: Trainer):
        super().__init__()
        self.trainer, self.t, self.folder, self.record = trainer, trainer.t, None, None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        side = QVBoxLayout()
        side.addWidget(label(self.t("trainings"), "section"))
        self.list = QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setFixedWidth(270)
        self.list.setWordWrap(True)
        self.list.currentRowChanged.connect(lambda _: self.choose())
        side.addWidget(self.list, 1)
        layout.addLayout(side)
        main = QVBoxLayout()
        main.setContentsMargins(12, 0, 0, 0)
        layout.addLayout(main, 1)
        self.title = label("", "title")
        main.addWidget(self.title)
        self.state = label("", "plain")
        main.addWidget(self.state)
        self.bar = QProgressBar(textVisible=False)
        self.bar.setRange(0, 1000)
        main.addWidget(self.bar)
        line = QHBoxLayout()
        self.stop_button = trainer.button("stop", self.ask_stop, "danger")
        self.report_button = trainer.button("open_report", self.open_report, "primary")
        self.use_button = trainer.button("use_model", self.use_model)
        self.resume_button = trainer.button("continue_training", self.resume)
        self.folder_button = trainer.button("open_folder", lambda: trainer.window_.open_folder(self.folder))
        self.delete_button = trainer.button("delete_run", self.delete, "danger")
        for b in (self.stop_button, self.report_button, self.use_button, self.resume_button, self.folder_button, self.delete_button):
            line.addWidget(b)
        line.addStretch()
        main.addLayout(line)
        self.scores = label("", "plain")
        main.addWidget(self.scores)
        charts = QHBoxLayout()
        self.charts = [Chart(self.t) for _ in range(3)]
        for c in self.charts:
            charts.addWidget(c, 1)
        main.addLayout(charts, 1)
        self.log_fold = Fold(self.t("training_log"))
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(400)
        self.log.setMinimumHeight(130)
        self.log.setFont(QFont("Consolas", 9))
        self.log_fold.body.addWidget(self.log)
        main.addWidget(self.log_fold)
        self.fill_list()

    @property
    def is_live(self) -> bool:
        item = self.list.currentItem()
        return item is not None and item.data(Qt.ItemDataRole.UserRole) == "live"

    def refresh(self):
        self.fill_list(select="live" if self.trainer.runner.active and self.folder is None else self.folder)

    def fill_list(self, select=None):
        runner = self.trainer.runner
        self.list.blockSignals(True)
        self.list.clear()
        current = runner.training.folder if runner.active and runner.training else None
        if runner.active:
            item = QListWidgetItem(self.t("training_now")+(f"\n{runner.training.record['name']}" if runner.training else ""), self.list)
            item.setData(Qt.ItemDataRole.UserRole, "live")
        for path in training.listed():
            if path == current:
                continue
            try:
                r = json.loads((path/"training.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            score = score_of(r)
            state = self.t("state_"+r["state"]) if r["state"] in ("completed", "stopped", "failed") else self.t("state_stopped")
            item = QListWidgetItem(f"{r['name']}\n{r['created'][5:16].replace('T', ' ')}  ·  {state}"+(f"  ·  mAP50 {percent(score)}" if score is not None else ""), self.list)
            item.setData(Qt.ItemDataRole.UserRole, path)
        row = next((i for i in range(self.list.count()) if self.list.item(i).data(Qt.ItemDataRole.UserRole) == select), 0 if self.list.count() else -1)
        self.list.setCurrentRow(row)
        self.list.blockSignals(False)
        self.choose()

    def choose(self):
        item, runner = self.list.currentItem(), self.trainer.runner
        if self.is_live:
            self.folder = runner.training.folder if runner.training else None
            self.record = runner.training.record if runner.training else None
            self.log.setPlainText("\n".join(runner.live.get("log", [])))
        elif item is not None:
            self.folder = item.data(Qt.ItemDataRole.UserRole)
            self.record = self.trainer.attempt(lambda: json.loads((self.folder/"training.json").read_text(encoding="utf-8")))
            log = self.folder/"log.txt"
            self.log.setPlainText("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-400:]) if log.is_file() else "")
        else:
            self.folder = self.record = None
            self.log.clear()
        self.show_record()

    def show_record(self):
        t, r, live = self.t, self.record, self.is_live
        done = r is not None and r["state"] == "completed" and not live
        self.title.setText(r["name"] if r else t("training_now") if live else t("no_trainings"))
        self.stop_button.setVisible(live)
        self.stop_button.setEnabled(live)
        self.bar.setVisible(live)
        self.report_button.setVisible(done)
        self.use_button.setVisible(done)
        self.folder_button.setVisible(r is not None)
        self.delete_button.setVisible(r is not None and not live)
        self.resume_button.setVisible(r is not None and not live and not done and self.can_continue())
        self.resume_button.setEnabled(not self.trainer.runner.active)
        best = best_epoch(r) if r else None
        for chart, (title, lines) in zip(self.charts, curves(r) if r else [("chart_map", []), ("chart_pr", []), ("chart_loss", [])]):
            chart.show_lines(t(title), lines, best and best["epoch"])
            chart.setVisible(r is not None or live)
        self.log_fold.setVisible(r is not None or live)
        if live:
            return self.show_live()
        if r is None:
            self.state.setText(t("no_trainings_hint"))
            return self.scores.setText("")
        text = t("run_summary", base=r["base"], epochs=len(r["epochs"]), planned=r["args"]["epochs"], time=duration(r.get("seconds")), train=r["dataset"]["images"]["train"])
        if r["state"] != "completed":
            text = t("state_failed" if r["state"] == "failed" else "state_stopped")+"  ·  "+text
        self.state.setText(text)
        self.scores.setText(self.score_text(r))

    def score_text(self, r):
        letter = {"detect": "B", "segment": "M", "pose": "P"}[r["task"]]
        found = (r.get("result") or {}).get("all")
        if not found:
            return ""
        values = "   ".join(f"{self.t(name)} <b>{percent(found.get(f'metrics/{key}({letter})'))}</b>" for name, key in
                            (("map50", "mAP50"), ("map50_95", "mAP50-95"), ("precision", "precision"), ("recall", "recall")))
        n = r["dataset"]["images"][r["test_split"]]
        return values.replace("   ", "&nbsp;&nbsp;&nbsp;&nbsp;")+f"<br><span style='color:#5f736d'>{self.t('report_measured_'+r['test_split'], n=n)}</span>"

    def show_live(self):
        t, runner = self.t, self.trainer.runner
        live, r = runner.live, self.record
        state = live.get("state")
        self.scores.setText("")
        if state == "download":
            d = live["download"]
            self.bar.setRange(0, 1000)
            self.bar.setValue(round(1000*d["current"]/max(1, d["total"])))
            return self.state.setText(t("downloading", name=d["name"])+f"  {d['current']/1e6:.0f} / {d['total']/1e6:.0f} MB")
        if state != "running" or not live.get("batch") and not (r and r["epochs"]):
            self.bar.setRange(0, 0)
            return self.state.setText(t("train_testing" if state == "testing" else "train_loading" if state in ("loading", "running") else "train_preparing"))
        batch = live.get("batch") or {"epoch": r["epochs"][-1]["epoch"], "epochs": r["epochs"][-1]["epochs"], "batch": 1, "batches": 1}
        share = (batch["epoch"]-1+min(1, batch["batch"]/max(1, batch["batches"])))/batch["epochs"]
        self.bar.setRange(0, 1000)
        self.bar.setValue(round(1000*share))
        recent = [e["seconds"] for e in (r["epochs"] if r else [])[-5:] if e.get("seconds")]
        left = "  ·  "+t("time_left", time=duration(np.mean(recent)*batch["epochs"]*(1-share))) if recent else ""
        text = t("epoch_of", n=batch["epoch"], total=batch["epochs"])+left
        if runner.training and runner.training.asked:
            text = t("stopping")+"  "+text
        self.state.setText(text)
        best = best_epoch(r) if r else None
        if best:
            self.scores.setText(t("best_so_far", n=best["epoch"], value=percent(score_of_epoch(best))))

    def on_event(self, kind, data):
        if kind == "train_log":
            if self.is_live:
                self.log.appendPlainText(data["line"])
            return
        if kind in ("train_preparing", "train_prepared"):
            return self.fill_list(select="live")
        if self.is_live:
            self.show_live() if kind in ("train_batch", "base_download", "train_testing") else self.show_record()

    # ------------------------------------------------------------ actions

    def can_continue(self):
        return Training(self.folder).can_continue

    def ask_stop(self):
        runner, window = self.trainer.runner, self.trainer.window_
        if not (self.record and self.record["epochs"]):         # nothing learned yet
            self.stop_button.setEnabled(False)
            return runner.stop(now=True)
        answer = window.ask("stop_training", self.t("stop_training_text"), self.t("stop_training_info"), ["finish_epoch", "stop_at_once"], cancel="go_on")[0]
        if answer and runner.active:
            runner.stop(now=answer == "stop_at_once")
            if answer == "stop_at_once":
                self.stop_button.setEnabled(False)
            self.show_live()

    def resume(self):
        folder = self.folder
        if not self.trainer.runner.active:
            self.trainer.start(lambda status, stop: Training(folder, status))

    def open_report(self):
        language = self.trainer.window_.config.language

        def go():
            path = self.folder/"report.html"
            if not path.is_file() or f"<html lang='{language.replace('_', '-')}'" not in path.read_text(encoding="utf-8")[:200]:
                path = write_report(self.folder, language)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        self.trainer.attempt(go)

    def use_model(self):
        window = self.trainer.window_

        def go():
            path = training.publish(self.folder, self.record["name"])
            window.set_model(path.name)
            window.confirm_info("use_model", self.t("model_used", name=path.name, path=path))
        self.trainer.attempt(go)

    def delete(self):
        window, folder = self.trainer.window_, self.folder
        if window.ask("delete_run", self.t("delete_training", name=self.record["name"]), self.t("delete_training_info"), ["delete_now"], icon=QMessageBox.Icon.Warning)[0] is None:
            return
        if not trash(folder):
            if window.ask("delete_run", self.t("delete_no_bin", name=folder.name), "", ["delete_forever"], icon=QMessageBox.Icon.Warning)[0] is None:
                return
            training.shutil.rmtree(folder)
        self.fill_list()


def score_of_epoch(epoch: dict):
    return next((epoch["values"][f"metrics/mAP50({x})"] for x in "PMB" if epoch["values"].get(f"metrics/mAP50({x})") is not None), None)


def score_of(record: dict):
    found = (record.get("result") or {}).get("all") or {}
    return found.get(f"metrics/mAP50({ {'detect': 'B', 'segment': 'M', 'pose': 'P'}[record['task']] })")
