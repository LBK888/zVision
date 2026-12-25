"""Small building blocks of the interface."""
from __future__ import annotations

from pathlib import Path
import threading
import traceback

from PyQt6.QtCore import QObject, QPoint, QRect, QSize, Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (QAbstractSpinBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QHBoxLayout, QLabel, QLayout, QProgressBar, QSizePolicy,
                             QToolButton, QVBoxLayout, QWidget)

STYLE = """
QWidget { color: #24343b; font-family: 'Microsoft JhengHei UI', 'Yu Gothic UI', 'Segoe UI'; font-size: 13px; }
QMainWindow, QDialog, QMessageBox { background: #f4f6f3; }
QFrame#sidebar { background: #20383c; border: 0; }
QFrame#sidebar QLabel { color: #f1f6f3; background: transparent; }
QFrame#sidebar QLabel#version { color: #9db3ab; font-size: 11px; }
QLabel#brand { font-size: 20px; font-weight: 700; }
QLabel#muted { color: #5f736d; }
QLabel#strong, QLabel#section { font-weight: 600; }
QLabel#note { color: #1f5c50; background: #e3f1ea; border-radius: 5px; padding: 8px 10px; }
QLabel#title { font-size: 20px; font-weight: 600; }
QLabel#warning { color: #8a4a12; background: #fbf0dc; border-radius: 5px; padding: 8px 10px; }
QListWidget#navigation { background: transparent; border: none; color: #bacdc7; outline: none; }
QListWidget#navigation::item { padding: 11px 9px; margin: 1px 0; border-radius: 6px; }
QListWidget#navigation::item:selected { background: #345751; color: white; }
QListWidget#navigation::item:hover:!selected { background: #2d494a; }
QFrame#sidebar QToolButton, QFrame#sidebar QComboBox { background: #2d494a; color: #dfeae5; border: 0; border-radius: 5px; padding: 7px 10px; }
QFrame#sidebar QToolButton:hover { background: #345751; }
QFrame#sidebar QComboBox QAbstractItemView { background: #2d494a; color: #f1f6f3; border: 1px solid #41695f; outline: 0; selection-background-color: #41695f; selection-color: white; }
QFrame#sidebar QToolButton:disabled, QFrame#sidebar QComboBox:disabled { background: #263f42; color: #7f9690; }
QFrame#sidebar QToolButton#update { background: #f0c56c; color: #24343b; font-weight: 600; }
QFrame#panel { background: #f4f6f3; border-left: 1px solid #dce3de; }
QFrame#strip { background: #f4f6f3; border-top: 1px solid #dce3de; }
QFrame#floating { background: #20383c; border-radius: 7px; }
QFrame#floating QLabel { color: #f1f6f3; background: transparent; }
QFrame#floating QPushButton { background: #345751; color: white; border: 0; padding: 6px 11px; }
QFrame#floating QPushButton:hover { background: #41695f; }
QFrame#floating[alert="true"] { background: #fbf0dc; border: 2px solid #d9973a; }
QFrame#floating[alert="true"] QLabel { color: #5e3208; }
QFrame#floating[alert="true"] QLabel#strong { font-size: 15px; }
QFrame#running { background: rgba(26, 46, 50, 236); border: 1px solid #41695f; border-radius: 12px; }
QFrame#running QLabel { color: #f1f6f3; background: transparent; font-size: 14px; }
QFrame#running QLabel#strong { font-size: 17px; }
QFrame#running QLabel#muted { color: #a9c2b9; font-size: 13px; }
QFrame#running QProgressBar { background: #3b5a59; border-radius: 6px; min-height: 13px; max-height: 13px; }
QFrame#running QProgressBar::chunk { background: #80d9c2; border-radius: 6px; }
QWidget#welcome { background: transparent; }
QWidget#welcome QLabel { color: #dfeae5; background: transparent; }
QWidget#welcome QLabel#title { color: white; }
QWidget#welcome QPushButton { background: #20383c; color: #f1f6f3; border: 1px solid #41695f; border-radius: 8px; padding: 16px 18px; text-align: left; font-size: 14px; }
QWidget#welcome QPushButton:hover { background: #2d494a; border-color: #80d9c2; }
QPushButton, QToolButton { background: #ffffff; border: 1px solid #cdd9d3; border-radius: 5px; padding: 7px 12px; }
QPushButton:hover, QToolButton:hover { border-color: #388376; background: #eaf3ee; }
QPushButton:pressed { background: #dcebe3; }
QPushButton:focus, QToolButton:focus { border-color: #2d8372; }
QPushButton:disabled, QToolButton:disabled { color: #8d9a94; background: #edf0ec; border-color: #dfe5df; }
QPushButton#primary { background: #276e61; border-color: #276e61; color: white; font-weight: 600; padding: 9px 14px; }
QPushButton#primary:hover { background: #205e53; }
QPushButton#primary:disabled { background: #a7bdb3; border-color: #a7bdb3; }
QPushButton#danger { color: #a03e22; border-color: #d6b9a8; }
QPushButton#danger:disabled { color: #a9b5b0; border-color: #dce3de; }
QToolButton:checked { background: #276e61; border-color: #276e61; color: white; }
QToolButton#fold, QToolButton#fold:checked { border: 0; background: transparent; color: #24343b; font-weight: 600; padding: 6px 2px; }
QToolButton#fold:hover { color: #276e61; }
QToolButton[popupMode="2"], QFrame#sidebar QToolButton[popupMode="2"] { padding-right: 28px; }
QToolButton::menu-indicator { image: url(ASSETS/down.png); width: 12px; height: 12px; subcontrol-origin: padding; subcontrol-position: right center; right: 9px; }
QFrame#sidebar QToolButton::menu-indicator { image: url(ASSETS/down-light.png); }
QFrame#tools { border: 0; background: transparent; }
QFrame#tools QToolButton { padding: 6px 9px; }
QFrame#tools QToolButton[popupMode="2"] { padding-right: 28px; }
QMenu { background: white; border: 1px solid #cdd9d3; padding: 4px; }
QMenu::item { padding: 6px 26px 6px 14px; border-radius: 4px; }
QMenu::item:selected { background: #dcece5; }
QMenu::item:disabled { color: #8d9a94; }
QMenu::separator { height: 1px; background: #e3e9e4; margin: 4px 8px; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit { background: #ffffff; border: 1px solid #cedad2; border-radius: 4px; padding: 6px; selection-background-color: #c1e3d5; selection-color: #24343b; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus { border: 1px solid #2d8372; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled { color: #8d9a94; background: #edf0ec; }
QLineEdit#invalid { border: 1px solid #b4452f; }
QComboBox { padding-right: 22px; }
QComboBox::drop-down { border: 0; width: 24px; }
QComboBox QAbstractItemView { background: white; color: #24343b; border: 1px solid #cdd9d3; outline: 0; selection-background-color: #dcece5; selection-color: #24343b; }
QComboBox::down-arrow { image: url(ASSETS/down.png); width: 12px; height: 12px; }
QFrame#sidebar QComboBox::down-arrow { image: url(ASSETS/down-light.png); }
QSpinBox, QDoubleSpinBox { padding-right: 20px; }
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-origin: border; subcontrol-position: top right; width: 18px; border: 0; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-origin: border; subcontrol-position: bottom right; width: 18px; border: 0; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url(ASSETS/up.png); width: 10px; height: 10px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url(ASSETS/down.png); width: 10px; height: 10px; }
QCheckBox { padding: 3px 0; }
QScrollArea, QScrollArea > QWidget > QWidget { border: 0; background: #f4f6f3; }
QScrollBar:vertical { background: transparent; width: 11px; margin: 0; }
QScrollBar:horizontal { background: transparent; height: 11px; margin: 0; }
QScrollBar::handle { background: #bccac3; border-radius: 4px; margin: 2px; }
QScrollBar::handle:vertical { min-height: 32px; }
QScrollBar::handle:horizontal { min-width: 32px; }
QScrollBar::handle:hover { background: #8fa79d; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QTableWidget, QListWidget { background: #fff; border: 1px solid #dce3de; border-radius: 5px; gridline-color: #e5ebe5; }
QTableWidget::item:selected, QListWidget::item:selected { background: #dcece5; color: #24343b; }
QHeaderView::section { background: #eaf0e9; padding: 6px; border: 0; }
QFrame#card { background: #ffffff; border: 1px solid #dce3de; border-radius: 8px; }
QFrame#card QLabel { background: transparent; }
QListView#pictures { background: #fff; border: 1px solid #dce3de; border-radius: 5px; }
QListView#pictures::item:selected { background: #276e61; }
QSlider::groove:horizontal { height: 4px; border-radius: 2px; background: #d5dfd8; }
QSlider::sub-page:horizontal { background: #398775; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; background: #276e61; }
QSlider::handle:horizontal:disabled, QSlider::sub-page:horizontal:disabled { background: #b9c6bf; }
QTabWidget::pane { border: 0; }
QTabBar::tab { padding: 7px 14px; color: #5f736d; background: transparent; border: 0; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #24343b; border-bottom: 2px solid #276e61; }
QProgressBar { background: #e3ebe4; border: 0; border-radius: 3px; max-height: 6px; min-height: 6px; }
QProgressBar::chunk { background: #398775; border-radius: 3px; }
QSplitter::handle { background: #dde5de; }
QToolTip { background: #20383c; color: white; padding: 6px; border: none; }
""".replace("ASSETS", (Path(__file__).parent/"assets").as_posix())


class Task(QThread):
    """The one job that may use cameras, models or the output folder."""
    statusEvent = pyqtSignal(object)
    result = pyqtSignal(object)
    failed = pyqtSignal(object)

    def __init__(self, function):
        super().__init__()
        self.function = function

    def run(self):
        try:
            self.result.emit(self.function(self))
        except Exception as error:
            error.details = traceback.format_exc()
            self.failed.emit(error)


class Helper(QObject):
    """A short query in the background. It never delays closing the program."""
    result = pyqtSignal(object)
    failed = pyqtSignal(object)

    def __init__(self, function):
        super().__init__()
        self.function = function
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        try:
            signal, value = self.result, self.function()
        except Exception as error:
            signal, value = self.failed, error
        try:
            signal.emit(value)
        except RuntimeError:            # the window was closed in the meantime
            pass


def fit_narrow(page: QWidget) -> None:
    """Long menu entries and large number ranges must not make a page wider than its panel."""
    for box in page.findChildren(QComboBox):
        box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        box.setMinimumContentsLength(5)
    for number in page.findChildren(QAbstractSpinBox):
        number.setMinimumWidth(84)
    for form in page.findChildren(QFormLayout):
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        for row in range(form.rowCount()):
            item = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            if item and isinstance(item.widget(), QLabel) and item.widget().sizeHint().width() > 220:
                item.widget().setWordWrap(True)


class Wrap(QLayout):
    """Buttons side by side; those that do not fit go to the next line instead of shrinking to dots."""
    def __init__(self, parent=None, spacing=5):
        super().__init__(parent)
        self.items = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    def addItem(self, item):
        self.items.append(item)

    def count(self):
        return len(self.items)

    def itemAt(self, index):
        return self.items[index] if 0 <= index < len(self.items) else None

    def takeAt(self, index):
        return self.items.pop(index) if 0 <= index < len(self.items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self.place(QRect(0, 0, width, 0), False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self.place(rect, True)

    def sizeHint(self):
        shown = [i.sizeHint() for i in self.items if not i.isEmpty()]
        m = self.contentsMargins()
        return QSize(sum(s.width() for s in shown)+self.spacing()*max(0, len(shown)-1)+m.left()+m.right(),
                     max((s.height() for s in shown), default=0)+m.top()+m.bottom())

    def minimumSize(self):
        m = self.contentsMargins()
        shown = [i.sizeHint() for i in self.items if not i.isEmpty()]
        return QSize(max((s.width() for s in shown), default=0)+m.left()+m.right(), max((s.height() for s in shown), default=0)+m.top()+m.bottom())

    def place(self, rect, really):
        """Put everything into the area (or only find out how high it becomes)."""
        area = rect.marginsRemoved(self.contentsMargins())
        x, y, height = area.x(), area.y(), 0
        for item in self.items:
            if item.isEmpty():
                continue
            size = item.sizeHint()
            if x > area.x() and x+size.width() > area.x()+area.width():
                x, y, height = area.x(), y+height+self.spacing(), 0
            if really:
                item.setGeometry(QRect(QPoint(x, y), size))
            x, height = x+size.width()+self.spacing(), max(height, size.height())
        return y+height-rect.y()+self.contentsMargins().bottom()


class Tools(QFrame):
    """A tool bar that never hides anything."""
    def __init__(self):
        super().__init__(objectName="tools")
        self.wrap = Wrap(self, 4)
        self.wrap.setContentsMargins(12, 4, 12, 4)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def addWidget(self, widget):
        self.wrap.addWidget(widget)

    def addSeparator(self):
        gap = QWidget()
        gap.setFixedSize(5, 1)
        self.wrap.addWidget(gap)

    def addAction(self, action):
        button = QToolButton()
        button.setDefaultAction(action)
        self.wrap.addWidget(button)


class RunningCard(QFrame):
    """In the middle of the image: how far the ROI in work is and, below it, the whole analysis."""
    def __init__(self, parent):
        super().__init__(parent, objectName="running")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 18)
        layout.setSpacing(7)
        self.step = label("", "strong")
        layout.addWidget(self.step)
        layout.addSpacing(6)
        self.names, self.shares, self.bars = [], [], []
        for _ in range(2):
            line, name, share, bar = QHBoxLayout(), QLabel(), QLabel(), QProgressBar(textVisible=False)
            line.addWidget(name, 1)
            line.addWidget(share)
            layout.addLayout(line)
            layout.addWidget(bar)
            layout.addSpacing(5)
            self.names.append(name)
            self.shares.append(share)
            self.bars.append(bar)
        self.time = label("")
        layout.addWidget(self.time)
        self.hide()

    def show_shares(self, part: float | None, whole: float | None):
        """From 0 to 1; None: working, but nobody knows how far."""
        for bar, share, value in zip(self.bars, self.shares, (part, whole)):
            bar.setRange(0, 0 if value is None else 1000)
            if value is not None:
                bar.setValue(round(1000*value))
            share.setText("" if value is None else f"{int(100*value)} %")


class Fold(QWidget):
    """Settings most people never need, one click away."""
    def __init__(self, title: str, opened=False):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.button = QToolButton(text=title, objectName="fold", checkable=True, checked=opened)
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.content = QWidget()
        self.body = QVBoxLayout(self.content)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(8)
        self.button.toggled.connect(self.show_content)
        layout.addWidget(self.button)
        layout.addWidget(self.content)
        self.show_content(opened)

    def show_content(self, on: bool):
        self.content.setVisible(on)
        self.button.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)


class Span(QWidget):
    """A duration typed in the unit that suits it; the value is always in seconds."""
    changed = pyqtSignal(float)

    def __init__(self, seconds: float, units: list[tuple[str, float]], low=.001):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.low = low
        self.number, self.unit = QDoubleSpinBox(), QComboBox()
        for name, factor in units:
            self.unit.addItem(name, factor)
        layout.addWidget(self.number, 1)
        layout.addWidget(self.unit)
        self.set_seconds(seconds)
        self.number.valueChanged.connect(lambda: self.changed.emit(self.seconds()))
        self.unit.currentIndexChanged.connect(self._unit_changed)

    def seconds(self) -> float:
        return self.number.value()*self.unit.currentData()

    def set_seconds(self, seconds: float):
        fitting = [i for i in range(self.unit.count()) if seconds >= self.unit.itemData(i) and abs(seconds/self.unit.itemData(i)*100 % 1) < 1e-6]
        self.unit.blockSignals(True)
        self.unit.setCurrentIndex(max(fitting, key=self.unit.itemData, default=0))
        self.unit.blockSignals(False)
        self.number.blockSignals(True)
        self._limits()
        self.number.setValue(seconds/self.unit.currentData())
        self.number.blockSignals(False)

    def _limits(self):
        factor = self.unit.currentData()
        self.number.setDecimals(3 if factor == 1 else 2)
        self.number.setRange(max(.001 if factor == 1 else .01, self.low/factor), 1e9/factor)

    def _unit_changed(self):
        self._limits()
        self.changed.emit(self.seconds())


def bare(widget: QWidget) -> QVBoxLayout:
    """A layout without margins, for a group of controls inside a page."""
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    return layout


def label(text: str, kind="muted") -> QLabel:
    widget = QLabel(text, wordWrap=True)
    widget.setObjectName(kind)
    return widget
