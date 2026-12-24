"""Small building blocks of the interface."""
from __future__ import annotations

from pathlib import Path
import threading
import traceback

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

STYLE = """
QWidget { color: #24343b; font-family: 'Microsoft JhengHei UI', 'Yu Gothic UI', 'Segoe UI'; font-size: 13px; }
QMainWindow, QDialog, QMessageBox { background: #f4f6f3; }
QFrame#sidebar { background: #20383c; border: 0; }
QFrame#sidebar QLabel { color: #f1f6f3; background: transparent; }
QFrame#sidebar QLabel#version { color: #9db3ab; font-size: 11px; }
QLabel#brand { font-size: 20px; font-weight: 700; }
QLabel#muted { color: #5f736d; }
QLabel#strong, QLabel#section { font-weight: 600; }
QLabel#title { font-size: 20px; font-weight: 600; }
QLabel#warning { color: #8a4a12; background: #fbf0dc; border-radius: 5px; padding: 8px 10px; }
QListWidget#navigation { background: transparent; border: none; color: #bacdc7; outline: none; }
QListWidget#navigation::item { padding: 11px 9px; margin: 1px 0; border-radius: 6px; }
QListWidget#navigation::item:selected { background: #345751; color: white; }
QListWidget#navigation::item:hover:!selected { background: #2d494a; }
QFrame#sidebar QToolButton, QFrame#sidebar QComboBox { background: #2d494a; color: #dfeae5; border: 0; border-radius: 5px; padding: 7px 10px; }
QFrame#sidebar QToolButton:hover { background: #345751; }
QFrame#sidebar QToolButton#update { background: #f0c56c; color: #24343b; font-weight: 600; }
QFrame#panel { background: #f4f6f3; border-left: 1px solid #dce3de; }
QFrame#strip { background: #f4f6f3; border-top: 1px solid #dce3de; }
QFrame#floating { background: #20383c; border-radius: 7px; }
QFrame#floating QLabel { color: #f1f6f3; background: transparent; }
QFrame#floating QPushButton { background: #345751; color: white; border: 0; padding: 6px 11px; }
QFrame#floating QPushButton:hover { background: #41695f; }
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
QToolButton:checked { background: #276e61; border-color: #276e61; color: white; }
QToolButton#fold { border: 0; background: transparent; font-weight: 600; padding: 6px 2px; }
QToolButton[popupMode="2"], QFrame#sidebar QToolButton[popupMode="2"] { padding-right: 28px; }
QToolButton::menu-indicator { image: url(ASSETS/down.png); width: 12px; height: 12px; subcontrol-origin: padding; subcontrol-position: right center; right: 9px; }
QFrame#sidebar QToolButton::menu-indicator { image: url(ASSETS/down-light.png); }
QToolBar { border: 0; background: transparent; spacing: 4px; padding: 4px 12px; }
QToolBar QToolButton { padding: 6px 9px; }
QToolBar::separator { width: 9px; }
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
QComboBox::down-arrow { image: url(ASSETS/down.png); width: 12px; height: 12px; }
QFrame#sidebar QComboBox::down-arrow { image: url(ASSETS/down-light.png); }
QSpinBox, QDoubleSpinBox { padding-right: 20px; }
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-origin: border; subcontrol-position: top right; width: 18px; border: 0; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-origin: border; subcontrol-position: bottom right; width: 18px; border: 0; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url(ASSETS/up.png); width: 10px; height: 10px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url(ASSETS/down.png); width: 10px; height: 10px; }
QCheckBox { padding: 3px 0; }
QScrollArea, QScrollArea > QWidget > QWidget { border: 0; background: #f4f6f3; }
QTableWidget, QListWidget { background: #fff; border: 1px solid #dce3de; border-radius: 5px; gridline-color: #e5ebe5; }
QTableWidget::item:selected, QListWidget::item:selected { background: #dcece5; color: #24343b; }
QHeaderView::section { background: #eaf0e9; padding: 6px; border: 0; }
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


def label(text: str, kind="muted") -> QLabel:
    widget = QLabel(text, wordWrap=True)
    widget.setObjectName(kind)
    return widget
