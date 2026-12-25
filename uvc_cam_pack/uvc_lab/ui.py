"""Main window: the preview in the middle, eight steps on the left, a few settings on the right."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime
import html
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
import traceback
from types import SimpleNamespace

import numpy as np
from PyQt6.QtCore import QEvent, QLibraryInfo, QTimer, QTranslator, QUrl, Qt
from PyQt6.QtGui import QDesktopServices, QFont, QFontDatabase
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter, QStackedWidget, QTabBar, QToolButton,
    QVBoxLayout, QWidget,
)

from . import __version__, devices, engine, models, sources, training, updates
from .acquisition import CaptureSession
from .analysis import LongTrails, redraw_cache, render
from .canvas import ALIGN, AREA, OBJECT, SCALE, SELECT, Canvas, cell_name, cells_in, whole_frame
from .config import AppConfig, CameraConfig, ModelConfig, ROI, cells_of, format_animals, geometry_override, parse_animals
from .editor import text as editor_text
from .editor.window import Editor, clock
from .geometry import GeometryProcessor, straightened_size
from .i18n import Problem, tr
from .messages import explain
from .paths import BACKGROUNDS, COLORS, Pictures, Style, tracks_version
from .runtime import data_directory, database, frozen
from .storage import atomic_json, estimate_storage, export_excel, trash, write_image
from .tracking import animals_in
from .ui_train import Trainer
from .widgets import STYLE, Fold, Helper, RunningCard, Span, Task, Wrap, bare, fit_narrow, label
from .worker import RemoteAnalysis, Worker

STEPS = ["devices", "geometry", "plan", "analysis", "editor", "hardware", "review", "training"]
CAMERA, AREAS, PLAN, ANALYSIS, EDITOR, HARDWARE, REVIEW, TRAINING = range(8)
GRIDS = [(1, 1), (2, 3), (3, 4), (4, 6), (6, 8), (8, 12)]
CONTENTS = {"photos": (True, True, False), "raw": (True, False, False), "cells": (False, True, False),
            "video": (False, False, True), "both": (True, True, True)}
SAMPLES = 12                    # frames looked at to count the animals
DEMO_MODELS = ("yolo26n-seg.pt", "yolo26n-pose.pt", "yolo26n.pt")
BROWSE = "<browse>"
PROGRESS = ("detect_progress", "redraw_progress", "paths_progress", "download")


def preferences_path() -> Path:
    return data_directory()/("preferences.json" if frozen() else ".cache/preferences.json")


def load_preferences() -> dict:
    try:
        return json.loads(preferences_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class MainWindow(QMainWindow):
    def __init__(self, config=None):
        super().__init__()
        if not QFontDatabase.families() and os.name == "nt":
            for font in ["msjh.ttc", "segoeui.ttf", "YuGothR.ttc"]:
                path = Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts"/font
                if path.exists():
                    QFontDatabase.addApplicationFont(str(path))
        self.config = config or AppConfig()
        self.preferences = {}
        self.current_camera_index = 0
        self.geo, self.geo_owner = None, None
        self.task = self.job = None
        self.helpers: list[Helper] = []
        self.worker = Worker()
        self.hardware_blocked = False
        self.last_run = None
        self.source: sources.Source | None = None       # video, photos or experiment to analyse
        self.position = 0
        self.marks: dict[tuple[str, int], list[dict]] = {}      # objects on the frames of the source
        self.looked: set[tuple[str, int]] = set()               # frames the model has looked at
        self.corrected_frame = None                             # the last of those that was changed by hand
        self.counts_typed = bool(self.config.analysis.animals_per_roi or self.config.analysis.animals_by_roi)    # otherwise the numbers follow the marks
        self.nothing_found: dict | None = None
        self.areas_done = None                                  # (finished, planned) areas of the running analysis
        self.queued = None                                      # what to do once the live view has stopped
        self.current_image, self.view = None, ""        # view: source, camera, tile, review
        self.stream_frames = {}
        self.review_run = None
        self.review_rows, self.review_record, self.review_images = [], None, None
        self.preview_frames, self.preview_lock = {}, threading.Lock()
        self.found_devices: list[devices.Device] = []
        self.online_models: list[models.Model] = []
        self.release = None
        self.log_lines: list[str] = []
        self.explained: set[str] = set()
        self.started = None
        self.analysis_began, self.analysis_left = 0., None      # when; (seconds left, when that was known)
        self.long_trails = None                                 # (trails, position in the ROI) of the result on screen
        self.path_style, self.path_scales = Style(), {}         # path picture; {experiment: µm per pixel typed by the user}
        self.pictures, self.path_wanted, self.path_drawing, self.path_shown = Pictures(), None, False, (None, None)
        self.editor = self.trainer = None
        self.qt_texts: list[QTranslator] = []
        self.services = False                   # whether to look things up on the network
        self.animals = (0, {})
        self.preview_timer = QTimer(self, timeout=self.drain_preview)
        self.preview_timer.start(80)
        self.playback = QTimer(self, timeout=self.next_frame)
        self.seek_timer = QTimer(self, singleShot=True, interval=25, timeout=self.show_position)
        self.clock_timer = QTimer(self, interval=1000, timeout=self.show_running_time)
        self.space_timer = QTimer(self, singleShot=True, interval=350, timeout=self.update_space)
        room = self.screen().availableGeometry() if self.screen() else None
        self.resize(min(1520, room.width()-20) if room else 1520, min(940, room.height()-50) if room else 940)
        self.setMinimumSize(1080, 640)
        self.setAcceptDrops(True)
        QApplication.instance().installEventFilter(self)
        self.build()

    def t(self, key, **values):
        text = tr(key, self.config.language)
        return text.format(**values) if values else text

    # ================================================================ layout

    def build(self):
        step = self.nav.currentRow() if hasattr(self, "nav") else 0
        self.setWindowTitle("zVision Lab")
        self.setStyleSheet(STYLE)
        self.translate_qt()
        changed_language = editor_text.language != self.config.language
        editor_text.language = self.config.language
        reopen = None
        if self.editor is not None:
            self.editor.setParent(None)
            if changed_language:
                if self.editor.doc is not None and self.editor.save():
                    reopen = self.editor.project_path
                self.editor.halt()
                self.editor.deleteLater()
                self.editor = None
        if self.editor is None:
            self.new_editor()
        self.load_geometry(self.geo_owner)
        self.counted_cells = self.all_cells()
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self.build_sidebar())
        right = QVBoxLayout()
        right.setSpacing(0)
        self.center = QStackedWidget()
        work = QSplitter()
        work.addWidget(self.build_preview())
        work.addWidget(self.build_panel())
        work.setStretchFactor(0, 1)
        work.setSizes([1000, 356])
        work.setChildrenCollapsible(False)
        self.center.addWidget(work)
        self.center.addWidget(self.editor)
        self.trainer = Trainer(self, self.trainer)
        self.trainer.progress_changed.connect(self.show_training)
        self.center.addWidget(self.trainer)
        right.addWidget(self.center, 1)
        right.addWidget(self.build_strip())
        root.addLayout(right, 1)
        self.setCentralWidget(central)
        self.nav.currentRowChanged.connect(self.change_step)
        self.update_camera_list()
        self.animals_changed()
        self.show_source_facts()
        self.fill_models()
        self.fill_devices()
        self.fill_runs()
        self.show_review_facts()
        self.nav.setCurrentRow(max(0, step))
        self.redisplay()
        if reopen:
            self.editor.open_project(reopen)

    def translate_qt(self):
        """Buttons and menus that Qt itself provides."""
        app = QApplication.instance()
        for old in self.qt_texts:
            app.removeTranslator(old)
        self.qt_texts = []
        for name in ("qt", "qtbase") if self.config.language != "en" else ():
            found = QTranslator(self)
            if found.load(f"{name}_{self.config.language}", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
                app.installTranslator(found)
                self.qt_texts.append(found)

    def show_training(self, text):
        """The list of steps tells how far a running training is."""
        self.nav.item(TRAINING).setText(f"{TRAINING+1:02d}  {self.t('training')}"+(f"  {text}" if text else ""))

    def new_editor(self):
        self.editor = Editor()
        self.editor.applied.connect(self.update_corrected_run)
        self.editor.run_requested.connect(lambda: self.choose_run(EDITOR))

    def build_sidebar(self):
        bar = QFrame(objectName="sidebar")
        bar.setFixedWidth(206)
        layout = QVBoxLayout(bar)
        layout.setContentsMargins(14, 20, 14, 14)
        layout.addWidget(QLabel("zVision Lab", objectName="brand"))
        layout.addWidget(QLabel(__version__, objectName="version"))
        layout.addSpacing(14)
        self.nav = QListWidget(objectName="navigation")
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        for number, key in enumerate(STEPS, 1):
            item = QListWidgetItem(f"{number:02d}  {self.t(key)}")
            item.setToolTip(self.t(key+"_tip"))
            self.nav.addItem(item)
        layout.addWidget(self.nav, 1)
        self.update_button = QToolButton(objectName="update")
        self.update_button.clicked.connect(self.offer_update)
        self.update_button.setVisible(self.release is not None)
        if self.release:
            self.update_button.setText(self.t("update_short", version=self.release.version))
        layout.addWidget(self.update_button)
        self.language = QComboBox()
        for name, code in [("繁體中文（台灣）", "zh_TW"), ("English", "en"), ("日本語", "ja")]:
            self.language.addItem(name, code)
        self.language.setCurrentIndex(self.language.findData(self.config.language))
        self.language.currentIndexChanged.connect(self.change_language)
        layout.addWidget(self.language)
        self.settings_button = QToolButton(text=self.t("settings"), popupMode=QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        for key, handler in [("load", self.load_settings), ("save", self.save_settings), ("advanced_json", self.edit_json), (None, None),
                             ("components", self.install_components), ("check_update", lambda: self.check_updates(False)),
                             ("open_folder", lambda: self.open_folder(Path(self.config.storage.directory).resolve()))]:
            menu.addAction(self.t(key), handler) if key else menu.addSeparator()
        self.settings_button.setMenu(menu)
        self.settings_button.setSizePolicy(self.settings_button.sizePolicy().Policy.Expanding, self.settings_button.sizePolicy().Policy.Fixed)
        layout.addWidget(self.settings_button)
        return bar

    def build_preview(self):
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(14, 10, 14, 8)
        head.setSpacing(5)
        self.tools, tools = {}, Wrap()
        for key in [SELECT, AREA, "grid", "wells", OBJECT, SCALE, ALIGN]:
            button = QToolButton(text=self.t("tool_"+key))
            button.setToolTip(self.t("tool_"+key+"_tip"))
            if key == "grid":
                button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
                menu = QMenu(self)
                for rows, cols in GRIDS:
                    text = self.t("grid_none") if rows*cols == 1 else self.t("grid_choice", rows=rows, cols=cols, n=rows*cols)
                    menu.addAction(text, lambda r=rows, c=cols: self.set_grid(r, c))
                menu.addAction(self.t("grid_custom"), self.ask_grid)
                button.setMenu(menu)
            elif key == "wells":
                button.clicked.connect(self.find_wells)
            else:
                button.setCheckable(True)
                button.clicked.connect(lambda _, k=key: self.set_tool(k))
            self.tools[key] = button
            tools.addWidget(button)
        head.addLayout(tools, 1)
        self.place = QLabel(objectName="muted")
        head.addWidget(self.place)
        self.place.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.fit_button = QToolButton(text=self.t("fit"))
        self.fit_button.setToolTip(self.t("fit_tip"))
        head.addWidget(self.fit_button)
        self.open_button = QToolButton(text=self.t("open"), popupMode=QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        for key, handler in [("open_video", self.choose_video), ("open_photos", self.choose_photos), ("open_run", lambda: self.choose_run(None)),
                             (None, None), ("open_model", self.choose_model), ("load", self.load_settings)]:
            menu.addAction(self.t(key), handler) if key else menu.addSeparator()
        self.open_button.setMenu(menu)
        head.addWidget(self.open_button)
        layout.addLayout(head)
        self.canvas = Canvas()
        c = self.canvas
        self.fit_button.clicked.connect(c.fit)
        c.counts = self.count_in
        c.um_per_px = self.config.analysis.pixel_size_um
        c.areasChanged.connect(self.areas_changed)
        c.areaSelected.connect(lambda _: self.update_floating())
        c.cellClicked.connect(self.ask_count)
        c.objectsChanged.connect(self.objects_changed)
        c.objectSelected.connect(lambda _: self.update_floating())
        c.scaleDrawn.connect(lambda _: self.update_floating())
        c.alignmentChanged.connect(self.alignment_changed)
        c.hovered.connect(self.hover)
        c.resized.connect(self.place_overlays)
        layout.addWidget(c, 1)
        self.floating = QFrame(c, objectName="floating")
        self.floating_layout = QHBoxLayout(self.floating)
        self.floating_layout.setContentsMargins(12, 7, 8, 7)
        self.welcome = self.build_welcome(c)
        c.appeared.connect(lambda: self.welcome.setVisible(c.image is None and self.task is None and not self.view))
        self.running = RunningCard(c)
        self.drop_note = QLabel(c)
        self.drop_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_note.setStyleSheet("background: rgba(39,110,97,225); color: white; font-size: 19px; border: 3px dashed #80d9c2;")
        self.drop_note.hide()
        foot = QHBoxLayout()
        foot.setContentsMargins(14, 7, 14, 7)
        self.play_button = QPushButton(self.t("play"))
        self.play_button.clicked.connect(self.toggle_playback)
        foot.addWidget(self.play_button)
        self.stream_selector = QComboBox()
        self.stream_selector.setMinimumWidth(170)
        self.stream_selector.setMaximumWidth(420)
        self.stream_selector.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)      # the end of the name tells the cells apart
        self.stream_selector.activated.connect(lambda: self.select_stream(self.stream_selector.currentText()))
        foot.addWidget(self.stream_selector)
        self.seek = QSlider(Qt.Orientation.Horizontal)
        self.seek.valueChanged.connect(lambda value: (setattr(self, "position", value), self.seek_timer.start()))
        foot.addWidget(self.seek, 1)
        self.frame_label = QLabel(objectName="muted")
        self.frame_label.setMinimumWidth(170)
        self.frame_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        foot.addWidget(self.frame_label)
        self.transport = QWidget()
        self.transport.setLayout(foot)
        layout.addWidget(self.transport)
        return box

    def build_welcome(self, parent):
        box = QWidget(parent, objectName="welcome")
        layout = QVBoxLayout(box)
        layout.addStretch()
        layout.addWidget(label(self.t("welcome"), "title"))
        layout.addWidget(label(self.t("welcome_drop"), "plain"))
        layout.addSpacing(12)
        grid = QGridLayout()
        grid.setSpacing(10)
        for i, (key, handler) in enumerate([("start_camera", self.start_with_camera), ("start_video", self.choose_video),
                                            ("start_photos", self.choose_photos), ("start_editor", lambda: self.nav.setCurrentRow(EDITOR)),
                                            ("start_results", lambda: self.nav.setCurrentRow(REVIEW)), ("start_demo", self.use_demo)]):
            button = QPushButton(self.t(key))
            button.clicked.connect(handler)
            grid.addWidget(button, i//2, i % 2)
        layout.addLayout(grid)
        layout.addStretch()
        return box

    def build_panel(self):
        panel = QFrame(objectName="panel")
        panel.setMinimumWidth(330)
        panel.setMaximumWidth(460)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 12, 0, 12)
        self.step_title = QLabel(objectName="title")
        self.step_title.setContentsMargins(16, 0, 16, 4)
        layout.addWidget(self.step_title)
        self.pages = QStackedWidget()
        self.page_controls = []
        for creator in [self.camera_page, self.areas_page, self.plan_page, self.analysis_page, QWidget, self.hardware_page, self.review_page, QWidget]:
            page = creator()
            fit_narrow(page)
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            area.setWidget(page)
            self.pages.addWidget(area)
            self.page_controls.append(page)
        layout.addWidget(self.pages, 1)
        foot = QHBoxLayout()
        foot.setContentsMargins(16, 8, 16, 0)
        self.primary = QPushButton(objectName="primary")
        self.primary.clicked.connect(lambda: self.primary_action())
        foot.addWidget(self.primary, 1)
        layout.addLayout(foot)
        return panel

    def build_strip(self):
        strip = QFrame(objectName="strip")
        layout = QHBoxLayout(strip)
        layout.setContentsMargins(14, 6, 14, 6)
        self.state = QLabel(self.t("ready"))
        layout.addWidget(self.state, 1)
        self.numbers = QLabel(objectName="muted")
        layout.addWidget(self.numbers)
        self.progress = QProgressBar(textVisible=False)
        self.progress.setRange(0, 100)
        self.progress.setFixedWidth(260)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.stop_button = QPushButton(self.t("stop"), objectName="danger")
        self.stop_button.clicked.connect(self.ask_to_stop)
        self.stop_button.hide()
        layout.addWidget(self.stop_button)
        return strip

    # ---------------------------------------------------------------- helpers for settings

    def button(self, key, handler, style=None):
        b = QPushButton(self.t(key))
        if style:
            b.setObjectName(style)
        b.clicked.connect(lambda: handler())
        return b

    def page(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(16, 2, 16, 12)
        layout.setSpacing(8)
        return widget, layout

    def section(self, layout, key):
        if layout.count():
            layout.addSpacing(6)
        layout.addWidget(label(self.t(key), "section"))

    @staticmethod
    def row(layout, *widgets):
        line = QHBoxLayout()
        line.setSpacing(6)
        for w in widgets:
            line.addWidget(w, 1 if isinstance(w, (QLineEdit, QComboBox, Span)) else 0)
        layout.addLayout(line)

    @staticmethod
    def form(layout):
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(7)
        layout.addLayout(form)
        return form

    def resolve(self, path):
        names = path.split(".")
        if names[0] == "camera":
            obj = self.config.cameras[self.current_camera_index]
        elif names[0] == "geo":
            obj = self.geo
        else:
            obj = self.config
            names.insert(0, "config")
        for name in names[1:-1]:
            obj = getattr(obj, name)
        return obj, names[-1]

    def get_value(self, path):
        obj, name = self.resolve(path)
        return getattr(obj, name)

    def set_value(self, path, value):
        obj, name = self.resolve(path)
        setattr(obj, name, value)
        if path.split(".")[0] in ("capture", "storage", "camera", "geo"):
            self.space_timer.start()

    def line(self, form, key, path):
        edit = QLineEdit(str(self.get_value(path)))
        edit.textChanged.connect(lambda value: self.set_value(path, value))
        form.addRow(self.t(key), edit)
        return edit

    def spin(self, form, key, path, low=0, high=1e6, decimals=2, step=1.):
        edit = QSpinBox() if decimals == 0 else QDoubleSpinBox()
        if decimals:
            edit.setDecimals(decimals)
            edit.setSingleStep(step)
        edit.setRange(int(low) if decimals == 0 else low, int(high) if decimals == 0 else high)
        value = self.get_value(path) or 0
        edit.setValue(int(value) if decimals == 0 else value)
        edit.valueChanged.connect(lambda value: self.set_value(path, value))
        form.addRow(self.t(key), edit)
        return edit

    def check(self, layout, key, path):
        box = QCheckBox(self.t(key))
        box.setChecked(self.get_value(path))
        box.toggled.connect(lambda checked: self.set_value(path, checked))
        layout.addRow(box) if isinstance(layout, QFormLayout) else layout.addWidget(box)
        return box

    def combo(self, form, key, path, options):
        edit = QComboBox()
        for value, text in options:
            edit.addItem(self.t(text) if text else str(value), value)
        edit.setCurrentIndex(max(0, edit.findData(self.get_value(path))))
        edit.currentIndexChanged.connect(lambda i: self.set_value(path, edit.itemData(i)))
        if form is not None:
            form.addRow(self.t(key), edit)
        return edit

    def units(self, *names):
        factors = {"seconds": 1., "minutes": 60., "hours": 3600., "days": 86400.}
        return [(self.t(n), factors[n]) for n in names]

    # ================================================================ 01 camera

    def camera_page(self):
        widget, layout = self.page()
        self.row(layout, self.button("scan", self.scan_cameras), self.button("demo", self.use_demo))
        self.camera_selector = QComboBox()
        self.camera_selector.currentIndexChanged.connect(self.change_camera)
        layout.addWidget(self.camera_selector)
        self.camera_details = QWidget()
        self.camera_form_layout = QVBoxLayout(self.camera_details)
        self.camera_form_layout.setContentsMargins(0, 0, 0, 0)
        self.camera_form_layout.setSpacing(8)
        layout.addWidget(self.camera_details)
        tests = Fold(self.t("speed_test"))
        tests.body.addWidget(label(self.t("fps_hint")))
        tests.body.addWidget(self.button("benchmark", self.benchmark_camera))
        tests.body.addWidget(self.button("system_test", self.system_benchmark))
        layout.addWidget(tests)
        self.measurement = QPlainTextEdit(readOnly=True)
        self.measurement.setMaximumHeight(170)
        self.measurement.hide()
        self.measurement.textChanged.connect(lambda: self.measurement.setVisible(bool(self.measurement.toPlainText())))
        layout.addWidget(self.measurement)
        layout.addStretch()
        return widget

    def camera_fields(self):
        while self.camera_form_layout.count():
            item = self.camera_form_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        self.camera_form_layout.addWidget(box)
        form = self.form(layout)
        self.line(form, "name", "camera.name")
        self.mode_selector = QComboBox()
        self.mode_selector.setPlaceholderText(self.current_mode_text())
        self.mode_selector.setCurrentIndex(-1)
        self.mode_selector.activated.connect(self.select_mode)
        form.addRow(self.t("mode"), self.mode_selector)
        layout.addWidget(self.button("modes", self.read_modes))
        fixed = self.check(layout, "lock", "camera.scientific_lock")
        fixed.setToolTip(self.t("lock_tip"))
        exposure = Fold(self.t("controls"))
        controls = self.form(exposure.body)
        automatic = [self.check(controls, key, path) for key, path in [("auto_exposure", "camera.auto_exposure"), ("auto_focus", "camera.auto_focus"),
                                                                      ("auto_wb", "camera.auto_white_balance")]]
        manual = [self.spin(controls, key, "camera."+path, low, high) for key, path, low, high in [
            ("exposure", "exposure", -10000, 1e6), ("focus", "focus", -1000, 1e6), ("wb", "white_balance", 0, 20000), ("gain", "gain", -100, 1e6)]]

        def update_locked():
            for control in automatic:
                control.setEnabled(not fixed.isChecked())
            for control, box in zip(manual, automatic):
                control.setEnabled(fixed.isChecked() or not box.isChecked())
        for control in [fixed, *automatic]:
            control.toggled.connect(update_locked)
        update_locked()
        self.spin(controls, "warmup", "camera.warmup_s", 0, 120)
        self.check(controls, "strict", "camera.strict_controls")
        layout.addWidget(exposure)
        details = Fold(self.t("connection"))
        form = self.form(details.body)
        source = self.line(form, "source", "camera.source")
        source.textChanged.disconnect()
        source.textChanged.connect(lambda x: self.set_value("camera.source", int(x) if x.isdigit() else x))
        self.combo(form, "backend", "camera.backend", [(x, None) for x in ["auto", "dshow", "msmf", "v4l2", "avfoundation"]])
        self.width_control = self.spin(form, "width", "camera.width", 2, 20000, 0)
        self.height_control = self.spin(form, "height", "camera.height", 2, 20000, 0)
        self.fps_control = self.spin(form, "fps", "camera.fps", .01, 1000, 3)
        self.fourcc_control = self.combo(form, "format", "camera.fourcc", [(x, None) for x in ["MJPG", "YUY2", "UYVY", "NV12", "RGB3", "BGR3", "H264", "HEVC"]])
        self.row(details.body, self.button("add_camera", self.add_camera), self.button("remove_camera", self.remove_camera))
        layout.addWidget(details)
        fit_narrow(box)

    def current_mode_text(self):
        c = self.config.cameras[self.current_camera_index]
        return f"{c.width} × {c.height} · {c.fps:g} FPS · {c.fourcc}"

    def update_camera_list(self):
        self.camera_selector.blockSignals(True)
        self.camera_selector.clear()
        for camera in self.config.cameras:
            self.camera_selector.addItem(f"{camera.name}  ·  {camera.id}")
        self.current_camera_index = min(self.current_camera_index, len(self.config.cameras)-1)
        self.camera_selector.setCurrentIndex(self.current_camera_index)
        self.camera_selector.blockSignals(False)
        self.per_camera_box.setVisible(len(self.config.cameras) > 1 or bool(self.config.geometry.per_camera))
        self.camera_fields()
        if self.view != "source":
            self.load_geometry(self.camera_owner())
            self.show_areas_facts()

    def change_camera(self, index):
        if not 0 <= index < len(self.config.cameras):
            return
        self.save_geometry()
        self.current_camera_index = index
        self.camera_fields()
        camera = self.config.cameras[index]
        if self.view != "source":
            self.load_geometry(self.camera_owner())
            self.show_areas_facts()
        if camera.id in self.stream_frames:
            self.select_stream(camera.id)

    def add_camera(self):
        self.save_geometry()
        ids = {c.id for c in self.config.cameras}
        n = next(n for n in range(10000) if f"camera-{n}" not in ids)
        self.config.cameras.append(CameraConfig(id=f"camera-{n}", source=n))
        self.current_camera_index = len(self.config.cameras)-1
        self.update_camera_list()

    def remove_camera(self):
        if len(self.config.cameras) > 1:
            self.config.geometry.per_camera.pop(self.config.cameras.pop(self.current_camera_index).id, None)
            self.update_camera_list()

    def camera_subprocess(self, action, camera=None):
        from .runtime import camera_command
        return camera_command(action, camera)

    def start_with_camera(self):
        self.nav.setCurrentRow(CAMERA)
        self.scan_cameras()

    def scan_cameras(self):
        def done(found):
            if not found:
                self.measurement.setPlainText(self.t("no_camera"))
                return
            self.config.cameras = [CameraConfig(id=f"camera-{i}", **d) for i, d in enumerate(found)]
            self.current_camera_index = 0
            self.update_camera_list()
            self.measurement.clear()
            QTimer.singleShot(0, self.read_modes)
        self.start_task(lambda task: self.camera_subprocess("scan"), done, self.t("scanning"))

    def use_demo(self):
        if self.task:
            return
        self.config.cameras = [CameraConfig(id=f"demo-{i+1}", source=f"demo-{i+1}", name=self.t("simulated"), warmup_s=0) for i in range(2)]
        self.current_camera_index = 0
        self.update_camera_list()
        self.nav.setCurrentRow(CAMERA)
        self.start_preview()

    def read_modes(self):
        if self.task:
            return
        camera = deepcopy(self.config.cameras[self.current_camera_index])

        def done(result):
            self.mode_selector.clear()
            for mode in result["modes"]:
                self.mode_selector.addItem(f"{mode['width']} × {mode['height']} · {mode['fps']:g} FPS · {mode['fourcc']}", mode)
            self.mode_selector.setCurrentIndex(next((i for i in range(self.mode_selector.count()) if self.is_current_mode(self.mode_selector.itemData(i))), -1))
        self.start_task(lambda task: self.camera_subprocess("modes", camera), done, self.t("reading_modes"))

    def is_current_mode(self, mode):
        c = self.config.cameras[self.current_camera_index]
        return (mode["width"], mode["height"], mode["fourcc"]) == (c.width, c.height, c.fourcc) and abs(mode["fps"]-c.fps) < .01

    def select_mode(self, index):
        mode = self.mode_selector.itemData(index)
        if mode:
            self.width_control.setValue(mode["width"])
            self.height_control.setValue(mode["height"])
            self.fps_control.setValue(mode["fps"])
            self.fourcc_control.setCurrentText(mode["fourcc"])

    def benchmark_camera(self):
        camera = deepcopy(self.config.cameras[self.current_camera_index])

        def done(result):
            summary = self.t("benchmark_summary", request=result["tested_fps_request"], actual=result["measured_fps"], suggested=result["suggested_fps"])
            self.measurement.setPlainText(summary+"\n\n"+json.dumps(result, ensure_ascii=False, indent=2))
            output = Path(self.config.storage.directory)/"benchmarks"
            output.mkdir(parents=True, exist_ok=True)
            atomic_json(output/f"{camera.id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", result)
        self.start_task(lambda task: self.camera_subprocess("benchmark", camera), done, self.t("benchmarking"))

    def system_benchmark(self):
        def run():
            cfg = deepcopy(self.collect())
            cfg.capture.mode, cfg.capture.duration_s = "continuous", 8
            cfg.hardware.enabled = False
            cfg.experiment += "_system-benchmark"
            self.launch_capture(cfg, False)
        self.attempt(run)

    # ================================================================ 02 areas and calibration

    def areas_page(self):
        widget, layout = self.page()
        self.areas_note = label("")
        layout.addWidget(self.areas_note)
        self.section(layout, "areas")
        self.roi_list = QListWidget()
        self.roi_list.setMaximumHeight(120)
        self.roi_list.currentRowChanged.connect(lambda i: self.canvas.select_area(i) if i >= 0 and i != self.canvas.selected else None)
        layout.addWidget(self.roi_list)
        self.row(layout, self.button("whole_image", self.use_whole_image), self.button("find_wells", self.find_wells))
        self.section(layout, "scale")
        form = self.form(layout)
        self.scale_control = QDoubleSpinBox(decimals=4, maximum=1e6)
        self.scale_control.setSpecialValueText(self.t("not_set"))
        self.scale_control.setSuffix(" µm")
        self.scale_control.setValue(self.config.analysis.pixel_size_um or 0)
        self.scale_control.valueChanged.connect(self.set_scale)
        form.addRow(self.t("one_pixel"), self.scale_control)
        layout.addWidget(self.button("measure_scale", lambda: self.set_tool(SCALE)))
        self.section(layout, "alignment")
        self.alignment_note = label("")
        layout.addWidget(self.alignment_note)
        self.clear_alignment_button = self.button("clear_alignment", self.clear_alignment)
        self.row(layout, self.button("set_alignment", lambda: self.set_tool(ALIGN)), self.clear_alignment_button)
        more = Fold(self.t("more_settings"))
        self.stabilize_control = self.check(more.body, "stabilize", "geo.stabilize")
        self.max_shift_control = self.spin(self.form(more.body), "max_shift", "geo.max_shift_px", .1, 100)
        self.per_camera_box = QCheckBox(self.t("per_camera"))
        self.per_camera_box.toggled.connect(self.per_camera_changed)
        more.body.addWidget(self.per_camera_box)
        layout.addWidget(more)
        layout.addStretch()
        self.show_areas_facts()
        return widget

    def camera_owner(self):
        """Cameras share one set of areas unless this one has its own."""
        camera = self.config.cameras[self.current_camera_index].id
        return camera if camera in self.config.geometry.per_camera else None

    def load_geometry(self, owner):
        if owner is not None and owner not in self.config.geometry.per_camera:
            owner = None
        self.geo_owner = owner
        self.geo = geometry_override(self.config.geometry, self.config.geometry.per_camera.get(owner, {}))

    def save_geometry(self):
        if self.geo is None:
            return
        if self.geo_owner is not None:
            values = asdict(self.geo)
            values.pop("per_camera", None)
            self.config.geometry.per_camera[self.geo_owner] = values
        else:
            overrides = self.config.geometry.per_camera
            self.config.geometry = deepcopy(self.geo)
            self.config.geometry.per_camera = overrides

    def per_camera_changed(self, on):
        camera = self.config.cameras[self.current_camera_index].id
        if on == (self.geo_owner is not None):
            return
        self.save_geometry()
        if on:
            self.config.geometry.per_camera[camera] = {}
        else:
            self.config.geometry.per_camera.pop(camera, None)
        self.load_geometry(camera if on else None)
        self.show_areas_facts()

    def show_areas_facts(self):
        """Bring list, labels and preview in line with self.geo."""
        if not hasattr(self, "roi_list") or not hasattr(self, "per_camera_box"):
            return
        self.canvas.areas = self.geo.rois if self.full_frame() else []
        self.canvas.prefix = self.source.stream+"/" if self.view == "source" and self.whole() else ""
        self.canvas.points = deepcopy(self.geo.perspective)
        self.canvas.selected = min(self.canvas.selected, len(self.canvas.areas)-1)
        self.roi_list.blockSignals(True)
        self.roi_list.clear()
        for roi in self.geo.rois:
            cells = "" if roi.rows*roi.cols == 1 else f"  ·  {roi.rows} × {roi.cols}"
            self.roi_list.addItem(self.t("whole_image") if whole_frame(self.geo.rois) else roi.name+cells+"  ·  "+self.t(roi.shape))
        self.roi_list.setCurrentRow(self.canvas.selected)
        self.roi_list.blockSignals(False)
        for control, value in [(self.stabilize_control, self.geo.stabilize), (self.max_shift_control, self.geo.max_shift_px),
                               (self.per_camera_box, self.geo_owner is not None)]:
            control.blockSignals(True)
            control.setChecked(value) if isinstance(control, QCheckBox) else control.setValue(value)
            control.blockSignals(False)
        aligned = bool(self.geo.perspective)
        self.alignment_note.setText(self.t("aligned" if aligned else "not_aligned"))
        self.clear_alignment_button.setEnabled(aligned)
        self.areas_note.setText(self.t("areas_need_image" if self.current_image is None else "areas_hint"))
        self.show_division()
        self.canvas.update()

    def show_division(self):
        """Step 04 says whether every cell will be tracked on its own."""
        if not hasattr(self, "division_note"):
            return
        n = len(self.cell_boxes(self.source.stream if self.whole() else None)) if self.source and not self.cropped() else 0
        self.division_note.setVisible(n > 0)
        self.division_note.setText(self.t("divided_note", n=n) if n > 1 else self.t("one_area_note"))

    def full_frame(self):
        """The preview shows a complete camera or video image, so areas can be placed on it."""
        return self.view in ("camera", "source") and not (self.view == "source" and self.cropped())

    def cropped(self):
        """The source is an experiment whose cells were saved one by one."""
        return self.source is not None and self.source.kind == "run" and not self.source.whole

    def whole(self):
        """The source is an experiment with complete images, which can still be divided."""
        return self.source is not None and self.source.whole

    def source_owner(self):
        camera = self.source.stream.split("/")[0] if self.whole() else None
        return camera if camera in self.config.geometry.per_camera else None

    def cell_boxes(self, stream=None):
        """{cell: rectangle} on the images of one camera of the source, or of all of them."""
        self.save_geometry()
        if not self.whole():
            size = self.canvas.size_px if self.canvas.size_px[0] else self.source.size if self.source else (1, 1)
            return {name: box for name, box, _ in cells_in(self.geo.rois, *size)}
        found = {}
        for name in self.source.streams if stream is None else [stream]:
            geo = geometry_override(self.config.geometry, self.config.geometry.per_camera.get(name.split("/")[0], {}))
            found.update({cell: box for cell, box, _ in cells_in(geo.rois, *straightened_size(geo, *self.source.size), name+"/")})
        return found

    def areas_changed(self, areas):
        self.geo.rois = areas
        self.canvas.chosen = -1
        self.show_areas_facts()
        self.follow_areas()
        self.update_floating()
        self.space_timer.start()

    def set_grid(self, rows, cols):
        c = self.canvas
        c.grid = (rows, cols)
        if 0 <= c.selected < len(c.areas):
            c.areas[c.selected].rows, c.areas[c.selected].cols = rows, cols
        elif whole_frame(c.areas) and rows*cols > 1:
            c.areas = [ROI("plate", [0, 0, 1, 1], "rectangle", rows, cols)]
            c.select_area(0)
        else:
            self.set_tool(AREA)
            return
        self.areas_changed(c.areas)
        self.set_tool(SELECT)

    def ask_grid(self):
        text, ok = QInputDialog.getText(self, self.t("tool_grid"), self.t("grid_ask"), text="2 x 3")
        found = re.fullmatch(r"\s*(\d+)\s*[x×X*,]\s*(\d+)\s*", text or "")
        if ok and found and all(1 <= int(n) <= 128 for n in found.groups()):
            self.set_grid(*map(int, found.groups()))
        elif ok:
            self.show_error(self.t("grid_ask"))

    def use_whole_image(self):
        self.canvas.areas = [ROI()]
        self.canvas.select_area(-1)
        self.areas_changed(self.canvas.areas)

    def find_wells(self):
        """Round wells: one area, divided like the plate."""
        from .editor.video import find_wells
        if self.current_image is None or not self.full_frame():
            return self.set_state(self.t("areas_need_image"))

        def run():
            images = [self.source.read(i) for i in self.source.samples(9)] if self.view == "source" else [self.current_image]
            images = [self.corrected(image) for image in images]
            wells = find_wells(images)
            grid = plate_of(wells, images[0].shape[1], images[0].shape[0])
            if grid is None:
                return self.set_state(self.t("wells_none"))
            self.canvas.areas = [grid]
            self.canvas.select_area(0)
            self.areas_changed(self.canvas.areas)
            self.set_state(self.t("wells_found", n=grid.rows*grid.cols, rows=grid.rows, cols=grid.cols))
        self.attempt(run)

    def set_scale(self, value):
        self.config.analysis.pixel_size_um = value or None
        self.canvas.um_per_px = value or None
        self.canvas.update()

    def alignment_changed(self, points):
        self.geo.perspective = deepcopy(points)
        self.show_areas_facts()
        self.update_floating()

    def clear_alignment(self):
        self.geo.perspective = []
        self.canvas.points = []
        self.redisplay()
        self.show_areas_facts()
        self.update_floating()

    def corrected(self, image):
        """Areas refer to the straightened image, so that is what the preview shows."""
        if not self.geo.perspective:
            return image
        geo = deepcopy(self.geo)
        geo.rois, geo.stabilize = [ROI()], False
        return GeometryProcessor(geo).apply(image)[0][0].image

    # ---------------------------------------------------------------- tools on the preview

    def set_tool(self, tool):
        if tool in (SCALE, ALIGN, AREA) and (self.current_image is None or not self.full_frame()):
            self.set_state(self.t("areas_need_image"))
            tool = SELECT
        before = self.canvas.tool
        self.canvas.set_tool(tool)
        if tool == AREA:
            self.canvas.selected = -1
        if tool == ALIGN and before != ALIGN:
            self.canvas.points = deepcopy(self.geo.perspective)
        for key in (SELECT, AREA, OBJECT, SCALE, ALIGN):
            self.tools[key].setChecked(key == tool)
        if ALIGN in (before, tool) and before != tool:
            self.redisplay()
        self.update_floating()

    def update_floating(self):
        """The small bar over the image: settings of whatever is selected there."""
        if not hasattr(self, "floating"):
            return
        while self.floating_layout.count():
            item = self.floating_layout.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
        c, add = self.canvas, self.floating_layout.addWidget
        editable = c.enabled and c.image is not None

        def push(key, handler):
            b = QPushButton(self.t(key))
            b.clicked.connect(lambda: handler())
            add(b)
        shown, alert = True, bool(self.nothing_found and editable and c.show_objects and c.tool == SELECT)
        self.floating.setProperty("alert", alert)
        self.floating.style().unpolish(self.floating)
        self.floating.style().polish(self.floating)
        if alert:
            add(self.nothing_found_box())
        elif editable and c.tool == SCALE:
            if c.line is None:
                add(QLabel(self.t("scale_hint")))
            else:
                length = QDoubleSpinBox(decimals=3, minimum=.001, maximum=1e6)
                length.setValue(10)
                unit = QComboBox()
                unit.addItem("mm", 1000.)
                unit.addItem("cm", 10000.)
                unit.addItem("µm", 1.)
                add(QLabel(self.t("scale_ask")))
                add(length)
                add(unit)

                def use():
                    self.scale_control.setValue(length.value()*unit.currentData()/(c._line_length()*c.reduced))
                    self.set_state(self.t("scale_set", value=self.scale_control.value()))
                    self.set_tool(SELECT)
                push("use", use)
            push("cancel", lambda: self.set_tool(SELECT))
        elif editable and c.tool == ALIGN:
            add(QLabel(self.t("align_hint" if len(c.points) < 4 else "align_done")))
            if c.points:
                push("clear", self.clear_alignment)
            push("finish", lambda: self.set_tool(SELECT))
        elif editable and c.show_objects and 0 <= c.chosen < len(c.objects):
            chosen = c.objects[c.chosen]
            number = QSpinBox(minimum=0, maximum=9999)
            number.setSpecialValueText(self.t("id_auto"))
            number.setValue(chosen.get("id") or 0)
            number.valueChanged.connect(lambda value: self.set_object_id(chosen, value))
            add(QLabel("ID"))
            add(number)
            push("delete_object", c.delete_selection)
        elif editable and c.tool == OBJECT:
            frames = sorted({index for _, index in self.looked})
            if not frames:
                add(QLabel(self.t("object_hint")))
            else:
                if self.position in frames:
                    found = sum(not c.outside(o) for o in c.objects)
                    add(QLabel(self.t("found_here", n=found, i=frames.index(self.position)+1, total=len(frames))))
                else:
                    add(QLabel(self.t("not_looked")))
                    push("detect_here", self.detect_here)
                if len(frames) > 1:
                    push("sample_before", lambda: self.sampled(-1))
                    push("sample_after", lambda: self.sampled(1))
        elif editable and c.show_areas and 0 <= c.selected < len(c.areas):
            roi = c.areas[c.selected]
            name = QLineEdit(roi.name)
            name.setFixedWidth(110)
            name.editingFinished.connect(lambda: self.rename_area(roi, name))
            add(name)
            for key, attr in (("rows", "rows"), ("cols", "cols")):
                number = QSpinBox(minimum=1, maximum=128)
                number.setValue(getattr(roi, attr))
                number.valueChanged.connect(lambda value, a=attr: self.edit_area(roi, a, value))
                add(QLabel(self.t(key)))
                add(number)
            shape = QComboBox()
            for key in ("rectangle", "ellipse"):
                shape.addItem(self.t(key), key)
            shape.setCurrentIndex(shape.findData(roi.shape))
            shape.currentIndexChanged.connect(lambda i: self.edit_area(roi, "shape", shape.itemData(i)))
            add(shape)
            push("delete", c.delete_selection)
        elif editable and c.tool == AREA:
            add(QLabel(self.t("area_hint")))
        else:
            shown = False
        for i in range(self.floating_layout.count()):
            self.floating_layout.itemAt(i).widget().show()      # otherwise shown later, after the size is taken
        self.floating.setVisible(shown)
        self.place_overlays()

    def nothing_found_box(self):
        """Says clearly that nothing was found, why, and what can be done."""
        best, limit = self.nothing_found["best"], self.config.analysis.models[0].confidence
        lower = next((x for x in (.2, .15, .1, .05) if x <= best and x < limit), None)
        advice = self.t("advice_confidence", best=f"{best:.2f}", now=f"{limit:.2f}") if lower else self.t("advice_model")
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 2, 4, 2)
        layout.addWidget(label(self.t("nothing_found"), "strong"))
        text = label(self.t("nothing_found_text", model=Path(self.config.analysis.models[0].path).name, n=self.nothing_found["n"], advice=advice), "plain")
        text.setFixedWidth(max(240, min(520, self.canvas.width()-80)))
        layout.addWidget(text)
        line = QHBoxLayout()
        if lower:
            again = QPushButton(self.t("lower_confidence", value=f"{lower:.2f}"))
            again.clicked.connect(lambda: self.lower_confidence(lower))
            line.addWidget(again)
        line.addWidget(self.button("other_model", self.other_model))
        line.addWidget(self.button("mark_myself", self.mark_myself))
        line.addStretch()
        layout.addLayout(line)
        return box

    def place_overlays(self):
        c = self.canvas
        if hasattr(self, "floating"):
            self.floating.adjustSize()
            self.floating.move(max(8, (c.width()-self.floating.width())//2), 12)
        if hasattr(self, "welcome"):
            w, h = min(660, c.width()-40), min(430, c.height()-20)
            self.welcome.setGeometry((c.width()-w)//2, (c.height()-h)//2, w, h)
        if hasattr(self, "running"):
            w = min(470, c.width()-24)
            self.running.setFixedWidth(w)
            h = max(self.running.heightForWidth(w), self.running.minimumSizeHint().height())
            self.running.setGeometry((c.width()-w)//2, max(0, (c.height()-h)//2), w, h)
        if hasattr(self, "drop_note"):
            self.drop_note.setGeometry(10, 10, c.width()-20, c.height()-20)

    def rename_area(self, roi, edit):
        name = edit.text().strip()
        if name == roi.name:
            return
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or any(r.name == name for r in self.canvas.areas if r is not roi):
            self.set_state(self.t("bad_name"))
            edit.setText(roi.name)
            return
        roi.name = name
        self.show_areas_facts()
        self.follow_areas()

    def edit_area(self, roi, attr, value):
        setattr(roi, attr, value)
        self.show_areas_facts()
        self.follow_areas()

    # ---------------------------------------------------------------- how many animals

    def count_in(self, name):
        a = SimpleNamespace(animals_per_roi=self.animals[0], animals_by_roi=self.animals[1])
        return animals_in(a, name or (self.source.stream if self.cropped() else self.view))

    def short_name(self, cell):
        grid = re.search(r"r\d\d_c\d\d$", cell)
        areas = 1 if self.cropped() else len(self.geo.rois)
        cameras = {s.split("/")[0] for s in self.source.streams} if self.source and self.source.kind == "run" else ()
        if len(cameras) > 1:
            return cell
        return grid[0] if grid and areas == 1 else cell.rsplit("/", 1)[-1]

    def animals_changed(self):
        text = self.animals_edit.text()
        try:
            self.animals = parse_animals(text)
            self.config.analysis.animals_per_roi, self.config.analysis.animals_by_roi = self.animals
            valid = True
        except ValueError:
            valid = False
        self.animals_edit.setObjectName("" if valid else "invalid")
        self.animals_edit.style().polish(self.animals_edit)
        if not valid:
            self.animals_note.setText(self.t("animals_format"))
        elif not text.strip():
            self.animals_note.setText(self.t("animals_hint"))
        self.canvas.update()
        self.show_tracker_note()

    def forget_marks(self):
        self.marks.clear()
        self.looked.clear()
        self.corrected_frame = self.nothing_found = None
        self.canvas.objects, self.canvas.chosen = [], -1

    def follow_areas(self):
        """The areas changed. Objects stay where they are on the image, so the numbers
        per cell are counted again. A number that was typed is kept."""
        cells = self.all_cells()
        before, self.counted_cells = self.counted_cells, cells
        for (stream, _), objects in self.marks.items():
            boxes = self.cell_boxes(stream) if objects and not self.cropped() else {}
            for o in objects if boxes else ():
                x, y = (o["box"][0]+o["box"][2])/2, (o["box"][1]+o["box"][3])/2
                o["roi"] = next((cell for cell, (x1, y1, x2, y2) in boxes.items() if x1 <= x < x2 and y1 <= y < y2), "")
        self.canvas.update()
        if self.counts_typed:
            if len(before) == 1 < len(cells) and self.animals[0] > 1:
                self.animals_note.setText(self.t("counts_every", n=self.animals[0]))
        elif any(self.marks.values()):
            self.fill_counts(self.counts_from_marks())
            self.animals_note.setText(self.t("counts_moved"))
        elif before != cells and self.animals_edit.text().strip():
            self.animals_edit.setText("")
            self.animals_note.setText(self.t("counts_cleared"))

    def counts_from_marks(self) -> dict[str, int]:
        frames = [self.corrected_frame] if self.corrected_frame in self.looked else sorted(self.looked) or sorted(self.marks)
        numbers = {cell: [sum(o["roi"] == cell for o in self.marks.get(frame, [])) for frame in frames] for cell in self.all_cells()}
        return {cell: usual(n) if self.looked else max(n, default=0) for cell, n in numbers.items()}

    def fill_counts(self, numbers: dict[str, int]):
        present = [n for n in numbers.values() if n]
        general = Counter(present).most_common(1)[0][0] if present else 0
        exceptions = {self.short_name(cell): n for cell, n in numbers.items() if n != general}
        self.animals_edit.setText(format_animals(general, exceptions) if general else "")

    def set_counts(self, counts: dict[str, int]):
        """Change some cells; the text stays the single place where the numbers are kept."""
        general, exceptions = self.animals
        exceptions = dict(exceptions)
        for cell, n in counts.items():
            for key in [k for k in exceptions if k == cell or cell.endswith("_"+k) or cell.endswith("/"+k)]:
                exceptions.pop(key)
            if n != general or n == 0:
                exceptions[self.short_name(cell)] = n
        if self.only_cell():
            general, exceptions = next(iter(counts.values())), {}
        self.animals_edit.setText(format_animals(general, exceptions))

    def all_cells(self):
        if self.cropped():
            return list(self.source.streams)
        if self.whole():
            return list(self.cell_boxes())
        return [cell_name(r, i, k) for r in self.geo.rois for i in range(r.rows) for k in range(r.cols)]

    def only_cell(self):
        return len(self.all_cells()) == 1

    def ask_count(self, cell, position):
        cell = cell or (self.source.stream if self.cropped() else "")
        menu = QMenu(self)
        menu.addSection(self.t("count_title", name=self.short_name(cell) if cell else ""))
        now = self.count_in(cell)
        for n in range(0, 13):
            action = menu.addAction(self.t("count_empty") if n == 0 else str(n), lambda n=n: self.choose_count(cell, n))
            action.setCheckable(True)
            action.setChecked(n == now)
        menu.addAction(self.t("count_other"), lambda: self.ask_large_count(cell))
        if not self.only_cell() and now:
            menu.addSeparator()
            menu.addAction(self.t("count_all", n=now), lambda: (setattr(self, "counts_typed", True), self.animals_edit.setText(str(now))))
        menu.exec(position)

    def choose_count(self, cell, n):
        self.counts_typed = True
        self.set_counts({cell: n})

    def ask_large_count(self, cell):
        n, ok = QInputDialog.getInt(self, self.t("animals"), self.t("count_title", name=self.short_name(cell)), 13, 0, 10000)
        if ok:
            self.choose_count(cell, n)

    def mark_key(self):
        return (self.source.stream if self.source and self.source.kind == "run" else "", self.position)

    def objects_changed(self, cells):
        key = self.mark_key()
        self.marks[key], self.nothing_found = self.canvas.objects, None
        here = {cell: sum(o["roi"] == cell for o in self.canvas.objects) for cell in cells}
        if key in self.looked:                  # everything on this frame is marked
            self.corrected_frame = key
        elif self.looked or self.counts_typed:  # only some animals are marked, for example to give them an ID
            here = {cell: max(n, self.count_in(cell) or 0) for cell, n in here.items()}
        else:
            here = {cell: max(sum(o["roi"] == cell for o in objects) for (stream, _), objects in self.marks.items() if stream == key[0])
                    for cell in here}
        self.set_counts({cell or self.source.stream: n for cell, n in here.items()})
        self.update_floating()

    def set_object_id(self, chosen, value):
        for other in self.canvas.objects:
            if other is not chosen and value and other.get("id") == value and other["roi"] == chosen["roi"]:
                other["id"] = chosen.get("id")      # exchange, so every number stays unique in its area
        chosen["id"] = value or None
        self.marks[self.mark_key()] = self.canvas.objects
        self.canvas.update()

    def known_objects(self):
        """Numbers given on the preview, in the coordinates of the cropped areas."""
        known = []
        corner = {} if self.cropped() else {name: box[:2] for name, box in self.cell_boxes().items()}
        for (stream, index), objects in sorted(self.marks.items()):
            for o in objects:
                if o.get("id") and (o["roi"] or self.cropped()):
                    left, top = corner.get(o["roi"], (0, 0))
                    x1, y1, x2, y2 = o["box"]
                    known.append({"stream": o["roi"] or stream, "frame": index, "bbox": [x1-left, y1-top, x2-left, y2-top], "id": int(o["id"])})
        return known

    def detect(self):
        """Look at a few frames, show what the model finds there and fill in the numbers."""
        if self.source is None:
            self.choose_video()
        if self.source is None or self.task:
            return
        frames = self.source.samples(SAMPLES)
        if self.position:                       # the frame on the screen should be one of them
            nearest = min(range(len(frames)), key=lambda i: abs(frames[i]-self.position))
            frames = sorted({*frames[:nearest], self.position, *frames[nearest+1:]})
        self.look_at(frames, self.show_detected)

    def detect_here(self):
        """Mark the objects on this frame only. The numbers stay as they are."""
        def show(result):
            self.store_detected(result)
            self.set_state(self.t("here_done", n=sum(len(f["objects"]) for f in result["frames"])))
            self.show_position()
            self.set_tool(OBJECT)
        self.look_at([self.position], show)

    def look_at(self, frames, done):
        def run():
            cfg = deepcopy(self.collect(tracking=False))
            self.job = self.worker
            source = self.source
            self.start_task(lambda task: self.worker.request("detect", lambda key, data: task.statusEvent.emit((key, data)),
                                                             config=cfg.to_dict(), source=source.path, frames=frames),
                            done, self.t("detecting"))
        self.attempt(run)

    def store_detected(self, result):
        for f in result["frames"]:
            for stream in (self.source.streams if self.source.kind == "run" else [""]):
                self.looked.add((stream, f["frame"]))
                if self.cropped():
                    here = [{"box": o["tile_box"], "roi": "", "id": None} for o in f["objects"] if o["roi"] == stream]
                else:
                    here = [{"box": o["box"], "roi": o["roi"], "id": None} for o in f["objects"] if not stream or o["roi"].startswith(stream+"/")]
                self.marks[(stream, f["frame"])] = here

    def show_detected(self, result):
        frames = result["frames"]
        if not frames:
            return
        for shown, used in zip(self.config.analysis.models, result.get("models", [])):
            shown.task = used["task"]
        self.forget_marks()
        if not any(f["objects"] for f in frames):
            self.nothing_found = {"n": len(frames), "best": result.get("best_confidence") or 0}
            self.set_state(self.t("nothing_found"))
            self.animals_note.setText(self.t("detected_none"))
            self.show_position()
            return self.set_tool(SELECT)
        self.store_detected(result)
        if self.config.analysis.tracker == "single":
            sizes = sorted(result["sizes"].values()) or [0]
            self.set_state(self.t("done"))
            self.tracker_note.setText(self.t("single_tried", found=sum(len(f["objects"]) for f in frames), n=sum(len(f["rois"]) for f in frames),
                                             size=str(sizes[0]) if sizes[0] == sizes[-1] else f"{sizes[0]}–{sizes[-1]}"))
            return self.set_position(max(frames, key=lambda f: (len(f["objects"]), f["frame"] == self.position))["frame"])
        seen = {}
        for f in frames:
            here = Counter(o["roi"] for o in f["objects"])
            for cell in f["rois"]:
                seen.setdefault(cell, []).append(here[cell])
        numbers = {cell: usual(n) for cell, n in seen.items()}
        self.set_state(self.t("done"))
        self.counts_typed, self.counted_cells = False, self.all_cells()
        self.fill_counts(numbers)
        unsure = {cell: n for cell, n in seen.items() if n.count(numbers[cell]) < .6*len(n)}
        if unsure:
            self.animals_note.setText(self.t("detected_unsure", n=len(frames), names=", ".join(
                f"{self.short_name(cell)} ({min(n)}–{max(n)})" for cell, n in list(unsure.items())[:8])))
        else:
            self.animals_note.setText(self.t("detected", n=len(frames)))

        def agreement(f):
            here = Counter(o["roi"] for o in f["objects"])
            return sum(here[cell] == n for cell, n in numbers.items()), f["frame"] == self.position
        self.set_position(max(frames, key=agreement)["frame"])
        self.set_tool(OBJECT)

    def sampled(self, step):
        """The next or previous frame the model has looked at."""
        frames = sorted({index for _, index in self.looked})
        options = [i for i in frames if (i-self.position)*step > 0]
        if options:
            self.playback.stop()
            self.set_position(min(options) if step > 0 else max(options))

    def mark_myself(self):
        self.nothing_found = None
        self.set_tool(OBJECT)

    def lower_confidence(self, value):
        self.confidence_control.setValue(value)
        self.nothing_found = None
        self.detect()

    def other_model(self):
        self.nothing_found = None
        self.update_floating()
        self.model_box.showPopup()

    # ================================================================ 03 plan

    def plan_page(self):
        widget, layout = self.page()
        form = self.form(layout)
        self.line(form, "experiment", "experiment")
        mode = self.combo(form, "capture_mode", "capture.mode", [("timelapse", "timelapse"), ("continuous", "continuous")])
        self.interval = Span(self.config.capture.interval_s, self.units("seconds", "minutes", "hours"), .01)
        self.interval.changed.connect(lambda value: self.set_value("capture.interval_s", value))
        form.addRow(self.t("interval"), self.interval)
        self.duration = Span(self.config.capture.duration_s or 3600, self.units("seconds", "minutes", "hours", "days"), .01)
        self.unlimited = QCheckBox(self.t("unlimited"))
        self.unlimited.setChecked(self.config.capture.duration_s is None)

        def duration():
            self.set_value("capture.duration_s", None if self.unlimited.isChecked() else self.duration.seconds())
            self.duration.setEnabled(not self.unlimited.isChecked())
        self.unlimited.toggled.connect(duration)
        self.duration.changed.connect(lambda _: duration())
        self.duration.setEnabled(not self.unlimited.isChecked())
        form.addRow(self.t("duration"), self.duration)
        form.addRow("", self.unlimited)
        self.content = QComboBox()
        s = self.config.storage
        current = next((k for k, v in CONTENTS.items() if v == (s.raw, s.processed, s.video)), None)
        for key in CONTENTS:
            self.content.addItem(self.t("content_"+key), key)
        if current is None:
            self.content.addItem(self.t("content_custom"), None)
        self.content.setCurrentIndex(self.content.findData(current))

        def content():
            values = CONTENTS.get(self.content.currentData())
            if values:
                s.raw, s.processed, s.video = values
                self.space_timer.start()
        self.content.currentIndexChanged.connect(content)
        form.addRow(self.t("content"), self.content)
        self.divided = self.combo(form, "divided", "capture.divided", [(k, "divided_"+k) for k in ("ask", "whole", "cells")])
        self.plan_form = form

        def mode_changed():
            continuous = mode.currentData() == "continuous"
            form.setRowVisible(self.interval, not continuous)
            # Thousands of photos or a video with one frame every ten minutes are rarely wanted.
            if continuous and self.content.currentData() == "photos":
                self.content.setCurrentIndex(self.content.findData("video"))
            elif not continuous and self.content.currentData() == "video":
                self.content.setCurrentIndex(self.content.findData("photos"))
        mode.currentIndexChanged.connect(mode_changed)
        form.setRowVisible(self.interval, mode.currentData() != "continuous")
        self.output_edit = self.line(form, "output", "storage.directory")
        browse = self.button("browse", self.choose_output)
        form.addRow("", browse)
        self.space_label = label("", "muted")
        layout.addWidget(self.space_label)
        notes = Fold(self.t("notes"), bool(self.config.notes))
        text = QPlainTextEdit(self.config.notes)
        text.setMaximumHeight(90)
        text.textChanged.connect(lambda: setattr(self.config, "notes", text.toPlainText()))
        notes.body.addWidget(text)
        layout.addWidget(notes)
        more = Fold(self.t("file_settings"))
        f = self.form(more.body)
        self.combo(f, "image_format", "storage.image_format", [(x, None) for x in ["png", "tiff", "jpg"]])
        self.combo(f, "container", "storage.video_container", [(x, None) for x in ["mp4", "avi", "mkv"]])
        self.spin(f, "video_fps", "storage.video_fps", .01, 500, 2)
        self.spin(f, "crf", "storage.video_crf", 0, 51, 0)
        self.spin(f, "bitrate", "storage.video_bitrate_mbps", 0.1, 1000)
        self.spin(f, "segment", "storage.segment_s", 1, 86400)
        self.spin(f, "reserve", "capture.min_free_gb", 0, 1e6)
        layout.addWidget(more)
        layout.addStretch()
        return widget

    def update_space(self):
        try:
            self.save_geometry()
            cells = self.recorded_cells()
            self.plan_form.setRowVisible(self.divided, cells > 1)
            cfg = self.config
            if cells > 1 and cfg.capture.divided == "ask":          # the larger of the two
                cfg = replace(cfg, capture=replace(cfg.capture, divided="whole"))
            result = estimate_storage(cfg)
        except (ValueError, OSError) as error:
            self.space_label.setText(self.readable(error))
            return
        free = max(0., result["free_bytes"]-result["reserve_bytes"])/1e9
        rate = result["estimated_bytes_per_second"]*3600/1e9
        if result["unlimited"]:
            text = self.t("space_unlimited", free=free, rate=rate, hours=result["estimated_hours_available"] or 0)
        else:
            text = self.t("space_ok" if result["sufficient"] else "space_bad", free=free, need=result["estimated_total_bytes"]/1e9)
        self.space_label.setText(text)
        self.space_label.setObjectName("muted" if result["unlimited"] or result["sufficient"] else "warning")
        self.space_label.style().polish(self.space_label)

    def recorded_cells(self):
        """Cells on the camera that has most of them."""
        g = self.config.geometry
        return max(cells_of(geometry_override(g, g.per_camera.get(c.id, {}))) for c in self.config.cameras)

    def choose_division(self, cfg):
        """Divided areas can be saved one by one or as the whole image. False: do not record."""
        cells = self.recorded_cells()
        if cells < 2 or cfg.capture.divided != "ask":
            return True
        answer, always = self.ask("divide_title", self.t("divide_text", n=cells), self.t("divide_info", n=cells),
                                  ["record_whole", "record_cells"], remember="divide_always")
        if answer is None:
            return False
        cfg.capture.divided = "whole" if answer == "record_whole" else "cells"
        if always:
            self.divided.setCurrentIndex(self.divided.findData(cfg.capture.divided))
        return True

    def choose_output(self):
        path = QFileDialog.getExistingDirectory(self, self.t("output"), self.config.storage.directory)
        if path:
            self.output_edit.setText(path)
            self.fill_runs()

    # ================================================================ 04 analysis

    def analysis_page(self):
        widget, layout = self.page()
        a = self.config.analysis
        self.section(layout, "input")
        self.source_label = label("", "strong")
        layout.addWidget(self.source_label)
        self.source_facts = label("")
        layout.addWidget(self.source_facts)
        self.row(layout, self.button("video", self.choose_video), self.button("photos", self.choose_photos), self.button("experiment_input", self.choose_input_run))
        self.interval_row = QWidget()
        line = QHBoxLayout(self.interval_row)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(QLabel(self.t("sequence_interval")))
        self.sequence_interval = Span(a.sequence_interval_s, self.units("seconds", "minutes", "hours"))
        self.sequence_interval.changed.connect(self.sequence_interval_changed)
        line.addWidget(self.sequence_interval, 1)
        layout.addWidget(self.interval_row)
        self.division_note = label("", "note")
        layout.addWidget(self.division_note)

        self.section(layout, "tracker")
        self.tracker_control = QComboBox()
        for key in ["hybrid", "idtracker", "ukf", "single", "sort", "bytetrack"]:
            self.tracker_control.addItem(self.t("tracker_"+key), key)
        # 0.3 stored "fixed" as an algorithm; the hybrid does the same and more.
        self.tracker_control.setCurrentIndex(max(0, self.tracker_control.findData(a.tracker)))
        a.tracker = self.tracker_control.currentData()
        self.tracker_control.currentIndexChanged.connect(self.tracker_changed)
        layout.addWidget(self.tracker_control)
        self.tracker_note = label("")
        layout.addWidget(self.tracker_note)
        self.try_button = self.button("try_single", self.detect)
        self.try_button.setToolTip(self.t("try_single_tip"))
        layout.addWidget(self.try_button)

        outer = layout
        self.ai_settings = QWidget()            # hidden for the tracker that needs no model
        layout = QVBoxLayout(self.ai_settings)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.section(layout, "model")
        self.model_box = QComboBox()
        self.model_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model_box.activated.connect(self.model_chosen)
        layout.addWidget(self.model_box)
        self.model_note = label("")
        layout.addWidget(self.model_note)

        self.section(layout, "animals")
        self.animals_edit = QLineEdit(format_animals(a.animals_per_roi, a.animals_by_roi))
        self.animals_edit.setPlaceholderText(self.t("animals_placeholder"))
        self.animals_edit.textChanged.connect(self.animals_changed)
        self.animals_edit.textEdited.connect(lambda text: setattr(self, "counts_typed", bool(text.strip())))
        self.detect_button = self.button("detect", self.detect)
        self.detect_button.setToolTip(self.t("detect_tip"))
        self.row(layout, self.animals_edit, self.detect_button)
        self.animals_note = label("")
        layout.addWidget(self.animals_note)

        self.section(layout, "device")
        self.device_control = QComboBox()
        self.device_control.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.device_control.activated.connect(self.device_chosen)
        self.refresh_button = self.button("refresh", self.refresh_devices)
        self.refresh_button.setToolTip(self.t("refresh_tip"))
        self.row(layout, self.device_control, self.refresh_button)
        self.engine_note = label("", "warning")
        layout.addWidget(self.engine_note)
        self.engine_button = self.button("install_components", self.install_components)
        layout.addWidget(self.engine_button)
        layout = outer
        layout.addWidget(self.ai_settings)

        more = Fold(self.t("more_settings"))
        form = self.more_form = self.form(more.body)
        self.single_rows = [self.spin(form, key, "analysis."+field, low, high, 0) for key, field, low, high in [
            ("single_size", "single_diameter_px", 0, 20000), ("single_min", "single_min_area_px2", 0, 10**8), ("single_max", "single_max_area_px2", 0, 10**8),
            ("single_difference", "single_difference", 1, 180), ("single_samples", "single_samples", 3, 101)]]
        for edit in self.single_rows[:3]:
            edit.setSpecialValueText(self.t("automatic"))
        first_ai_row = form.rowCount()
        self.confidence_control = QDoubleSpinBox(decimals=2, minimum=0, maximum=1, singleStep=.05)
        self.confidence_control.setValue(a.models[0].confidence)
        self.confidence_control.valueChanged.connect(lambda value: setattr(self.config.analysis.models[0], "confidence", value))
        form.addRow(self.t("confidence"), self.confidence_control)
        self.spin(form, "imgsz", "analysis.imgsz", 32, 8192, 0)
        self.gating_control = self.spin(form, "gating", "analysis.gating_px", 1, 100000, 1)
        self.gating_control.setToolTip(self.t("gating_hint"))
        self.spin(form, "iou", "analysis.iou_threshold", .01, 1, 2, .05)
        self.spin(form, "max_age", "analysis.max_age", 1, 100000, 0)
        self.spin(form, "min_hits", "analysis.min_hits", 1, 1000, 0)
        self.combo(form, "consensus", "analysis.consensus", [(key, key) for key in ["none", "temporal", "rotation"]]).setToolTip(self.t("consensus_hint"))
        self.spin(form, "vote_iou", "analysis.consensus_iou", .01, 1, 2, .05)
        self.keypoints = QLineEdit(", ".join(a.models[0].keypoint_labels))
        self.keypoints.textChanged.connect(lambda text: setattr(self.config.analysis.models[0], "keypoint_labels", [x.strip() for x in text.split(",") if x.strip()]))
        form.addRow(self.t("keypoint_names"), self.keypoints)
        self.ai_rows = range(first_ai_row, form.rowCount())
        self.combo(form, "input_images", "analysis.input_images", [("processed", "input_processed"), ("raw", "input_raw")])
        self.check(more.body, "use_capture_geometry", "analysis.use_capture_geometry")
        self.check(more.body, "annotated_video", "storage.annotated_video")
        self.extra_box = QWidget()
        extra = QVBoxLayout(self.extra_box)
        extra.setContentsMargins(0, 0, 0, 0)
        extra.addWidget(label(self.t("extra_models"), "section"))
        self.extra_models = QListWidget()
        self.extra_models.setMaximumHeight(70)
        for m in a.models[1:]:
            self.extra_models.addItem(m.path)
        extra.addWidget(self.extra_models)
        self.row(extra, self.button("add_model", self.add_model), self.button("remove", self.remove_model))
        more.body.addWidget(self.extra_box)
        more.body.addWidget(self.button("make_video", lambda: self.start_analysis(False)))
        layout.addWidget(more)
        layout.addStretch()
        self.show_tracker_settings()
        self.show_tracker_note()
        return widget

    # ---------------------------------------------------------------- input

    def choose_video(self):
        path, _ = QFileDialog.getOpenFileName(self, self.t("open_video"), self.start_folder(),
                                              f"{self.t('video')} (*{' *'.join(sources.VIDEOS)});;{self.t('all_files')} (*)")
        if path:
            self.open_paths([Path(path)])

    def choose_photos(self):
        path = QFileDialog.getExistingDirectory(self, self.t("open_photos"), self.start_folder())
        if path:
            self.open_paths([Path(path)])

    def choose_input_run(self):
        path = QFileDialog.getExistingDirectory(self, self.t("open_run"), self.config.storage.directory)
        if path:
            self.attempt(lambda: self.set_source(Path(path)))

    def start_folder(self):
        if self.source:
            return str(self.source.path.parent)
        return self.preferences.get("folder", "")

    def set_source(self, path: Path, settings: Path | None = None):
        """Use a video, photos or a recorded experiment as input and fill in what can be known.
        The areas come from the recording, or from the experiment given as settings."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            source = sources.inspect(path)
        finally:
            QApplication.restoreOverrideCursor()
        if self.source:
            self.source.close()
        self.playback.stop()
        self.source, self.position, self.view = source, 0, "source"
        self.forget_marks()
        self.save_geometry()
        origin = settings or (source.path if self.whole() else None)
        if origin and not self.cropped() and (recorded := sources.settings_of(origin)) is not None:
            self.config.geometry = recorded.geometry            # the areas belong to the recording
            if recorded.analysis.pixel_size_um:
                self.scale_control.setValue(recorded.analysis.pixel_size_um)
        self.load_geometry(self.source_owner())
        self.show_areas_facts()
        self.counted_cells = self.all_cells()
        if source.kind == "photos":
            self.config.analysis.sequence_interval_s = source.interval_s
            self.sequence_interval.set_seconds(source.interval_s)
        self.preferences["folder"] = str(source.path.parent)
        self.set_position(0)
        self.show_source_facts()
        self.update_transport()
        self.update_floating()
        self.canvas.fit()

    def show_source_facts(self):
        s = self.source
        self.interval_row.setVisible(bool(s and s.kind == "photos" and s.basis != "name"))
        if s is None:
            self.source_label.setText(self.t("no_input"))
            self.source_facts.setText(self.t("no_input_hint"))
            return
        self.source_label.setText(s.path.name)
        facts = [self.t("frames_of", n=s.count, w=s.size[0], h=s.size[1])]
        if s.kind == "run":
            facts.append(self.t("whole_of" if s.whole else "streams_of", n=len(s.streams)))
        rate = f"{1/s.interval_s:.4g} fps" if s.interval_s < 1 else f"{s.interval_s:g} s"
        facts.append(self.t("basis_"+s.basis, rate=rate))
        if s.note:
            facts.append(self.t("several_sequences", names=s.note))
        self.source_facts.setText("\n".join(facts))
        self.show_division()

    def sequence_interval_changed(self, seconds):
        self.config.analysis.sequence_interval_s = seconds
        if self.source and self.source.kind == "photos":
            self.source.interval_s, self.source.basis = seconds, "typed"
            self.show_source_facts()

    # ---------------------------------------------------------------- models

    def fill_models(self):
        listed, current = models.catalogue(self.online_models), self.config.analysis.models[0].path
        box = self.model_box
        box.clear()
        chosen = -1
        for m in listed:
            demo = m.name in DEMO_MODELS
            text = m.name if m.installed else self.t("model_online", name=m.name, size=m.size/1e6)
            box.addItem(text+("  "+self.t("model_demo") if demo else ""), m)
            if current in (m.name, m.path):
                chosen = box.count()-1
        if chosen < 0:
            box.insertItem(0, Path(current).name, models.Model(Path(current).name, current))
            chosen = 0
        box.addItem(self.t("model_browse"), BROWSE)
        box.setCurrentIndex(chosen)
        self.show_model_note()

    def show_model_note(self):
        name = Path(self.config.analysis.models[0].path).name
        self.model_note.setText(self.t("model_demo_note") if name in DEMO_MODELS else "")
        self.model_note.setVisible(name in DEMO_MODELS)

    def model_chosen(self, index):
        m = self.model_box.itemData(index)
        if m == BROWSE:
            self.fill_models()
            self.choose_model()
        elif m.installed:
            self.set_model(m.path if Path(m.path).parent != models.resources()/"models" else m.name)
        else:
            self.fill_models()          # keep the current one until the download is complete
            self.download_model(m)

    def set_model(self, path):
        self.config.analysis.models[0].path, self.config.analysis.models[0].task = str(path), "auto"
        self.config.analysis.models[0].class_map = {}
        self.config.analysis.models[0].classes = []
        self.keypoints.clear()
        if self.looked:                         # objects drawn by hand are valid for every model
            self.forget_marks()
        self.nothing_found = None
        self.fill_models()
        self.update_floating()

    def choose_model(self):
        path, _ = QFileDialog.getOpenFileName(self, self.t("open_model"), "", f"YOLO (*{' *'.join(models.SUFFIXES)})")
        if path:
            self.set_model(path)
            self.nav.setCurrentRow(ANALYSIS)

    def download_model(self, m):
        stop = threading.Event()

        def run(task):
            last = [0.]

            def progress(done, total):
                if time.monotonic()-last[0] > .2:
                    last[0] = time.monotonic()
                    task.statusEvent.emit(("download", {"name": m.name, "current": done, "total": total}))
            return models.download(m, progress, stop)
        self.start_task(run, lambda path: (self.set_model(path), self.set_state(self.t("model_ready", name=m.name))),
                        self.t("downloading", name=m.name), stop)

    def add_model(self):
        path, _ = QFileDialog.getOpenFileName(self, self.t("open_model"), "", f"YOLO (*{' *'.join(models.SUFFIXES)})")
        if path:
            self.config.analysis.models.append(ModelConfig(path=path, task="auto"))
            self.extra_models.addItem(path)

    def remove_model(self):
        row = self.extra_models.currentRow()
        if row >= 0:
            self.extra_models.takeItem(row)
            self.config.analysis.models.pop(row+1)

    # ---------------------------------------------------------------- tracker and device

    def tracker_changed(self):
        before, self.config.analysis.tracker = self.config.analysis.tracker, self.tracker_control.currentData()
        if "single" in (before, self.config.analysis.tracker):
            if self.looked:                     # found by the other method
                self.forget_marks()
            self.nothing_found = None
            self.show_tracker_settings()
            self.redisplay()
        self.show_tracker_note()

    def show_tracker_settings(self):
        """The tracker without a model needs neither model, number of animals nor GPU."""
        single = self.tracker_control.currentData() == "single"
        self.ai_settings.setVisible(not single)
        self.extra_box.setVisible(not single)
        self.try_button.setVisible(single)
        for row in self.ai_rows:
            self.more_form.setRowVisible(row, not single)
        for edit in self.single_rows:
            self.more_form.setRowVisible(edit, single)

    def show_tracker_note(self):
        if not hasattr(self, "tracker_note"):
            return
        key, known = self.tracker_control.currentData(), bool(self.animals_edit.text().strip())
        available = engine.idtracker_command() is not None
        text = self.t("note_"+key)
        if key in ("hybrid", "idtracker") and not known:
            text = self.t("note_needs_number" if key == "idtracker" else "note_only_ukf")
        elif key == "hybrid" and not available:
            text = self.t("note_no_idtracker")
        elif key in ("ukf", "sort", "bytetrack") and known:
            text += self.t("note_with_number")
        self.tracker_note.setText(text)

    def fill_devices(self):
        box, listed = self.device_control, self.found_devices
        box.clear()
        for d in listed:
            box.addItem(d.text()+(" · "+self.t("device_"+d.needs) if d.needs else ""), d.id)
        wanted = self.config.analysis.device
        if not listed:
            box.addItem(self.t("device_auto") if wanted == "auto" else wanted, wanted)
        elif wanted == "auto" or box.findData(wanted) < 0:
            # A settings file from another computer may name a card this one lacks.
            self.config.analysis.device = "auto"
            box.setCurrentIndex(box.findData(devices.preferred(listed).id))
        else:
            box.setCurrentIndex(box.findData(wanted))
        waiting = [d for d in listed if d.needs == "components"]
        missing = not engine.installed() and (bool(waiting) or engine.idtracker_command() is None)
        self.engine_note.setText(self.t("components_gpu", names=", ".join(f"{d.label} ({d.name})" for d in waiting)) if waiting else self.t("components_id"))
        self.engine_note.setVisible(missing)
        self.engine_button.setVisible(missing)
        self.show_tracker_note()

    def device_chosen(self, index):
        chosen = self.device_control.itemData(index)
        d = next((d for d in self.found_devices if d.id == chosen), None)
        if d is not None and not d.usable:
            self.fill_devices()
            if d.needs == "components":
                self.install_components()
            else:
                self.set_state(self.t("device_cannot", name=d.name))
            return
        self.config.analysis.device = chosen

    def refresh_devices(self):
        self.refresh_button.setEnabled(False)
        self.set_state(self.t("looking_devices"))

        def done(found):
            self.found_devices = found
            self.refresh_button.setEnabled(True)
            self.fill_devices()
            if not self.task:
                self.set_state(self.t("ready"))
        self.background(lambda: devices.list_devices(True), done, lambda error: (self.refresh_button.setEnabled(True), self.log(str(error))))

    def install_components(self):
        if self.task:
            return self.set_state(self.t("busy"))
        if engine.installed():
            return self.confirm_info("components", self.t("components_ready", path=engine.directory()))
        if not self.confirm("components", self.t("components_ask", path=engine.directory())):
            return
        stop = threading.Event()

        def done(_):
            training.restore()                      # made for the Python used before
            self.worker.close()                     # start again inside the new environment
            self.trainer.looked = False
            if self.nav.currentRow() == TRAINING:
                self.trainer.opened()
            self.set_state(self.t("components_ready", path=engine.directory()))
            self.refresh_devices()
        self.start_task(lambda task: engine.install(lambda line: task.statusEvent.emit(("install", {"line": line})), stop), done, self.t("installing"), stop)

    # ---------------------------------------------------------------- run

    def collect(self, tracking=True):
        """Checked settings, ready to run or save."""
        self.save_geometry()
        general, exceptions = parse_animals(self.animals_edit.text())
        a = self.config.analysis
        a.animals_per_roi, a.animals_by_roi = general, exceptions
        a.known_objects = []
        if tracking:
            self.config.validate()
            return self.config
        # Counting animals must work before their number is known.
        cfg = deepcopy(self.config)
        cfg.analysis.tracker = "single" if a.tracker == "single" else "ukf"
        cfg.analysis.consensus = "none"
        cfg.validate()
        return cfg

    def start_analysis(self, infer=True):
        if self.source is None:
            self.choose_video()
        if self.source is None or self.task:
            return

        def run():
            cfg = deepcopy(self.collect())
            if infer:
                cfg.analysis.known_objects = self.known_objects()
            source, holder = self.source.path, {}
            task = Task(lambda task: holder["job"].run(infer))
            self.job = holder["job"] = RemoteAnalysis(self.worker, cfg, source, lambda key, data: task.statusEvent.emit((key, data)), self.push_preview)
            self.view = "tile"
            self.canvas.set_image(None)
            self.place.clear()
            self.update_transport()
            self.start_task_object(task, self.analysis_finished, self.t("starting"))
            self.analysis_began, self.analysis_left = time.monotonic(), None
            self.running.step.setText(self.t("starting"))
            self.running.names[0].setText(self.t("card_only"))
            self.running.names[1].setText(self.t("card_all"))
            self.running.show_shares(None, 0.)
            self.running.show()
            self.clock_timer.start()
            self.show_running_time()
        self.attempt(run)

    def analysis_finished(self, path):
        self.last_run = Path(path)
        self.fill_runs()
        self.set_review_run(Path(path))
        self.nav.setCurrentRow(REVIEW)
        self.set_state(self.t("done"))

    # ================================================================ 06 hardware

    def hardware_page(self):
        widget, layout = self.page()
        layout.addWidget(label(self.t("api_hint")))
        self.check(layout, "api_enabled", "hardware.enabled")
        form = self.form(layout)
        self.line(form, "host", "hardware.host")
        self.spin(form, "port", "hardware.port", 1, 65535, 0)
        token = self.line(form, "token", "hardware.token")
        token.setEchoMode(QLineEdit.EchoMode.PasswordEchoOnEdit)
        targets = QLineEdit(", ".join(self.config.hardware.targets))
        targets.textChanged.connect(lambda value: setattr(self.config.hardware, "targets", [x.strip() for x in value.split(",") if x.strip()]))
        form.addRow(self.t("targets"), targets)
        self.spin(form, "settle", "hardware.settle_s", 0, 3600)
        self.spin(form, "timeout", "hardware.timeout_s", .1, 86400)
        self.line(form, "sensor", "hardware.sensor_port")
        self.section(layout, "logs")
        self.log_view = QPlainTextEdit(readOnly=True)
        self.log_view.setMaximumBlockCount(1500)
        self.log_view.setMinimumHeight(240)
        self.log_view.setPlainText("\n".join(self.log_lines[-1500:]))
        layout.addWidget(self.log_view, 1)
        return widget

    def log(self, text):
        line = datetime.now().strftime("%H:%M:%S  ")+text
        self.log_lines = self.log_lines[-3000:]+[line]
        self.log_view.appendPlainText(line)

    # ================================================================ 07 results

    def review_page(self):
        widget, layout = self.page()
        layout.addWidget(label(self.t("recent_runs"), "section"))
        self.run_list = QListWidget()
        self.run_list.setFixedHeight(120)
        self.run_list.setWordWrap(True)
        self.run_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.run_list.itemClicked.connect(lambda item: self.attempt(lambda: self.set_review_run(item.data(Qt.ItemDataRole.UserRole))))
        layout.addWidget(self.run_list)
        layout.addWidget(self.button("open_other", lambda: self.choose_run(REVIEW)))
        self.review_facts = QWidget()
        facts = QVBoxLayout(self.review_facts)
        facts.setContentsMargins(0, 0, 0, 0)
        facts.setSpacing(8)
        self.review_label = label("", "strong")
        facts.addWidget(self.review_label)
        self.review_summary = label("", "plain")
        self.review_summary.setTextFormat(Qt.TextFormat.RichText)
        self.review_summary.linkActivated.connect(self.select_stream)
        facts.addWidget(self.review_summary)
        self.output_tabs = QTabBar()
        self.output_tabs.setExpanding(False)
        self.output_tabs.setDrawBase(False)
        for key in ("video", "paths_tab"):
            self.output_tabs.addTab(self.t(key))
        facts.addWidget(self.output_tabs)
        self.outputs = [self.video_output(), self.paths_output()]
        for box in self.outputs:
            facts.addWidget(box)
        self.outputs[1].hide()
        self.output_tabs.currentChanged.connect(self.change_output)
        facts.addSpacing(8)
        self.row(facts, self.button("export_excel", self.export_report))
        self.row(facts, self.button("open_this_folder", lambda: self.open_folder(self.review_run)), self.button("reanalyse", self.reanalyse))
        self.delete_button = self.button("delete_run", self.delete_run, "danger")
        self.row(facts, self.delete_button)
        more = Fold(self.t("more_settings"))
        self.check(more.body, "redraw_original", "analysis.redraw_original").setToolTip(self.t("redraw_original_tip"))
        self.object_details = QPlainTextEdit(readOnly=True)
        self.object_details.setMaximumHeight(170)
        self.object_details.setPlaceholderText(self.t("details_hint"))
        more.body.addWidget(self.object_details)
        facts.addWidget(more)
        layout.addWidget(self.review_facts)
        layout.addStretch()
        return widget

    def video_output(self):
        box = QWidget()
        layout = bare(box)
        layout.addWidget(label(self.t("show_on_image")))
        grid = QGridLayout()
        self.overlay_boxes = {}
        for i, (key, on) in enumerate(self.config.analysis.overlays.items()):
            choice = self.overlay_boxes[key] = QCheckBox(self.t("show_"+key))
            choice.setChecked(on)
            choice.toggled.connect(lambda value, key=key: self.update_overlay(key, value))
            grid.addWidget(choice, i//2, i % 2)
        self.overlay_boxes["trails_long"].setToolTip(self.t("trails_long_tip"))
        layout.addLayout(grid)
        self.row(layout, self.button("redraw", self.redraw))
        return box

    def paths_output(self):
        box, style = QWidget(), self.path_style
        layout = bare(box)
        form = self.form(layout)

        def choice(attribute, keys, prefix):
            widget = QComboBox()
            for key in keys:
                widget.addItem(self.t(prefix+key), key)
            widget.setCurrentIndex(widget.findData(getattr(style, attribute)))
            widget.currentIndexChanged.connect(lambda i: self.change_path_style(attribute, widget.itemData(i)))
            form.addRow(self.t("path_"+attribute), widget)
            return widget
        self.path_color = choice("color", COLORS, "color_")
        self.path_color.setItemData(COLORS.index("fixed"), self.t("color_fixed_tip"), Qt.ItemDataRole.ToolTipRole)
        self.path_background = choice("background", BACKGROUNDS, "ground_")
        self.path_title = QLineEdit(style.title)
        self.path_title.setPlaceholderText(self.t("path_title_hint"))
        self.path_title.textChanged.connect(lambda text: self.change_path_style("title", text))
        form.addRow(self.t("path_title"), self.path_title)
        self.path_bar = QCheckBox(self.t("path_scale_bar"))
        self.path_bar.setChecked(style.scale_bar)
        self.path_bar.toggled.connect(lambda on: self.change_path_style("scale_bar", on))
        form.addRow(self.path_bar)
        self.path_scale = QDoubleSpinBox(decimals=4, maximum=1e6)
        self.path_scale.setSpecialValueText(self.t("not_set"))
        self.path_scale.setSuffix(" µm")
        self.path_scale.setValue(style.um_per_px or 0)
        self.path_scale.valueChanged.connect(self.change_path_scale)
        form.addRow(self.t("one_pixel"), self.path_scale)
        self.path_scale_note = label(self.t("path_scale_missing"), "warning")
        form.addRow(self.path_scale_note)
        self.path_which = QComboBox()
        form.addRow(self.t("path_which"), self.path_which)
        self.path_form = form
        self.path_save_button = self.button("path_save", self.save_paths)
        layout.addWidget(self.path_save_button)
        self.show_path_scale()
        return box

    def fill_runs(self):
        self.run_list.clear()
        for path, kind in sources.recent_runs(Path(self.config.storage.directory)):
            stamp = re.match(r"(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)\d\d_(.*?)(_(recording|tracking|video))?(_[0-9a-f]{8})?$", path.name)
            name = f"{stamp[1]}-{stamp[2]}-{stamp[3]} {stamp[4]}:{stamp[5]}  {stamp[6]}" if stamp else path.name
            item = QListWidgetItem(name+"  ·  "+self.kind_text(path, kind))
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(str(path))
            self.run_list.addItem(item)
        if not self.run_list.count():
            item = QListWidgetItem(self.t("no_runs"))
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.run_list.addItem(item)

    def kind_text(self, path, kind):
        stopped = sources.unfinished(sources.manifest_of(path))
        if stopped:
            return self.t("unfinished", done=stopped[0], total=stopped[1]) if stopped[1] else self.t("unfinished_old")
        return self.t("kind_analysis" if kind == "analysis" else "kind_capture")

    def delete_run(self):
        """Moves the experiment on the page to the recycle bin, after a question."""
        run = self.review_run
        if self.task or run is None or not (run/"records.sqlite").is_file():
            return
        files = [p for p in run.rglob("*") if p.is_file()]
        size = sum(p.stat().st_size for p in files)
        kind = self.kind_text(run, sources.manifest_of(run).get("kind", "capture"))
        info = self.t("delete_info")
        users = sources.made_from(run, run.parent)
        if users:
            info = self.t("delete_used", n=len(users))+"\n\n"+info
        text = self.t("delete_text", name=run.name, kind=kind, files=len(files), size=f"{size/1e9:.1f} GB" if size > 1e9 else f"{size/1e6:.1f} MB")
        if self.ask("delete_title", text, info, ["delete_now"], icon=QMessageBox.Icon.Warning)[0] is None:
            return
        if self.editor.run is not None and self.editor.run.run == run:
            old = self.editor                   # its corrections go with the folder
            old.halt()
            self.center.removeWidget(old)
            old.deleteLater()
            self.new_editor()
            self.center.insertWidget(1, self.editor)
        self.playback.stop()
        if self.review_images:
            self.review_images.close()
        if self.source is not None and self.source.path == run:
            self.source.close()
            self.source = None
            self.forget_marks()
            self.show_source_facts()
        self.review_run, self.review_images, self.review_rows, self.review_record, self.view = None, None, [], None, ""
        self.review_streams, self.review_stream = [], ""
        if self.last_run == run:
            self.last_run = None

        def remove():
            if not trash(run):
                if self.ask("delete_title", self.t("delete_no_bin", name=run.name), "", ["delete_forever"], icon=QMessageBox.Icon.Warning)[0] is None:
                    return
                shutil.rmtree(run)
            self.set_state(self.t("deleted", name=run.name))
        self.attempt(remove)
        self.fill_runs()
        self.show_review_facts()
        self.update_transport()
        self.redisplay()

    def choose_run(self, step):
        path = QFileDialog.getExistingDirectory(self, self.t("open_run"), str(self.last_run or self.config.storage.directory))
        if path:
            if step == EDITOR:
                self.nav.setCurrentRow(EDITOR)
                self.editor.open_run(Path(path))
            elif step == REVIEW:
                self.attempt(lambda: self.set_review_run(Path(path)))
            else:
                self.open_paths([Path(path)])

    def set_review_run(self, path):
        if not (path/"records.sqlite").is_file():
            raise ValueError(self.t("not_a_run", name=path.name))
        self.playback.stop()
        if self.review_images:
            self.review_images.close()
        self.review_run, self.review_images, self.view = path, sources.RunImages(path), "review"
        with database(path/"records.sqlite") as db:
            self.review_streams = [x[0] for x in db.execute("SELECT DISTINCT stream FROM frames ORDER BY stream")]
        recorded = sources.settings_of(path)
        self.trail_length = (recorded or self.config).analysis.trail_length
        self.path_style.um_per_px = self.path_scales.get(path) or (recorded.analysis.pixel_size_um if recorded else None)
        self.path_scale.blockSignals(True)
        self.path_scale.setValue(self.path_style.um_per_px or 0)
        self.path_scale.blockSignals(False)
        self.show_path_scale()
        self.show_review_facts()
        from .editor.runs import differences
        doubtful = differences(path)
        self.load_review_stream(next((s for s in self.review_streams if s in doubtful), (self.review_streams or [""])[0]))

    def show_review_facts(self):
        run = self.review_run
        self.review_facts.setVisible(run is not None)
        self.update_primary()
        if run is None:
            return
        tracked = self.is_analysis(run)
        self.output_tabs.setTabEnabled(1, tracked)
        self.output_tabs.setTabToolTip(1, "" if tracked else self.t("paths_need_tracks"))
        if not tracked:
            self.output_tabs.setCurrentIndex(0)
        self.path_which.clear()
        self.path_which.addItem(self.t("which_this"), "this")
        self.path_which.addItem(self.t("which_all", n=len(self.review_streams)), "all")
        self.path_form.setRowVisible(self.path_which, len(self.review_streams) > 1)
        self.review_label.setText(run.name.replace("_", "_\u200b"))      # a long name may continue on the next line
        manifest = sources.manifest_of(run)
        summary, stopped = manifest.get("summary") or {}, sources.unfinished(manifest)
        rows, notes, differing, lost = [], [], 0, []
        several = len({s.split("/")[0] for s in summary.get("tracking") or {}}) > 1        # cameras
        for stream, r in (summary.get("tracking") or {}).items():
            differences = sum((r.get("differences") or {}).values())
            differing += differences
            animals = "–" if r.get("animals") is None else r["animals"]
            title = stream.rsplit("/", 1)[-1]
            title = f"{stream.split('/')[0]} {title}" if several else title
            name = f"<a href='{html.escape(stream)}' style='color:#25705f'>{html.escape(title)}</a>"
            rows.append(f"<tr><td>{name}</td><td align=right>{animals}</td><td>{self.engine_label(r['chosen'])}</td>"
                        f"<td align=right>{differences or '–'}</td></tr>")
            if r.get("lost"):
                lost.append(self.t("single_lost", name=html.escape(title), lost=r["lost"], images=r["images"]))
            if r.get("idtracker_skipped"):
                notes.append(r["idtracker_skipped"])
            elif r.get("idtracker") and not r["idtracker"]["reliable"]:
                notes.append("unreliable")
        text = ""
        if rows:
            head = "".join(f"<td><span style='color:#5f736d'>{self.t(k)}</span></td>" for k in ("col_roi", "col_animals", "col_result", "col_check"))
            text = f"<table cellpadding=4 width='100%'><tr>{head}</tr>{''.join(rows[:40])}</table>"
            text += "".join(f"<p>{self.t('skipped_'+key)}</p>" for key in dict.fromkeys(notes))
            if differing:
                text += f"<p><b>{self.t('differences_found', n=differing)}</b></p>"
            text += "".join(f"<p>{x}</p>" for x in lost[:12])
        if stopped:
            message = self.t("unfinished_text", done=stopped[0], total=stopped[1]) if stopped[1] else self.t("unfinished_text_old")
            text = f"<p><b>{message}</b></p>"+text
        self.review_summary.setText(text)
        self.review_summary.setVisible(bool(text))

    def engine_label(self, key):
        from .editor.runs import engine_name
        return engine_name(key)

    def load_review_stream(self, stream):
        self.playback.stop()
        self.review_rows = []
        if self.review_run is not None and stream:
            with database(self.review_run/"records.sqlite") as db:
                self.review_rows = [row[0] for row in db.execute(
                    "SELECT id FROM frames WHERE stream=? AND (processed_path != '' OR raw_path != '' OR "
                    "json_extract(metadata, '$.video_frame') IS NOT NULL) ORDER BY timestamp,id", (stream,))]
        self.review_stream = stream
        self.long_trails = None
        self.view = "review"
        self.update_transport()
        self.set_position(0)
        self.canvas.fit()

    def show_review_frame(self, index):
        if self.review_run is None or not 0 <= index < len(self.review_rows):
            return
        if self.shows_paths():
            return self.show_paths()
        try:
            with database(self.review_run/"records.sqlite") as db:
                row = db.execute("SELECT stream,timestamp,raw_path,processed_path,metadata,detections,tracks FROM frames WHERE id=?",
                                 (self.review_rows[index],)).fetchone()
            stream, timestamp, raw, processed, meta, ds, tracks = row
            metadata, ds, tracks = json.loads(meta), json.loads(ds), json.loads(tracks)
            image = self.review_images.read(raw, processed, metadata)
            elapsed = metadata.get("elapsed_s", timestamp)
            if self.config.analysis.overlays["trails_long"]:
                self.lengthen(index, tracks)
            self.review_record = image, ds, tracks, elapsed
            self.current_image = image
            self.canvas.reduced, self.canvas.show_scale = 1., True
            self.canvas.set_image(render(image, [d for d in ds if d.get("positive", True)], tracks, elapsed, self.config.analysis))
            self.frame_label.setText(f"{self.t('frame')} {index+1} / {len(self.review_rows)}")
            self.place.setText(f"{stream}  ·  {image.shape[1]} × {image.shape[0]}")
        except Exception as error:
            self.playback.stop()
            self.log(str(error))
            self.set_state(self.readable(error))

    def lengthen(self, index, tracks):
        """The long trails of one image need the images before it; while playing they are already known."""
        trails, last = self.long_trails or (None, -9)
        if last not in (index-1, index):
            trails, rows = LongTrails(self.trail_length), self.review_rows[max(0, index-self.trail_length):index]
            with database(self.review_run/"records.sqlite") as db:
                for row in rows:
                    trails.add(json.loads(db.execute("SELECT tracks FROM frames WHERE id=?", (row,)).fetchone()[0]))
        trails.add(tracks)
        self.long_trails = trails, index

    def update_overlay(self, key, value):
        self.config.analysis.overlays[key] = value
        other = {"trails": "trails_long", "trails_long": "trails"}.get(key)
        if value and other:                     # one of the two lengths
            self.overlay_boxes[other].setChecked(False)
        if self.view == "review":
            self.show_review_frame(self.position)

    # ---------------------------------------------------------------- the whole way in one picture

    def shows_paths(self):
        return self.view == "review" and self.output_tabs.currentIndex() == 1

    def change_output(self, index):
        for i, box in enumerate(self.outputs):
            box.setVisible(i == index)
        self.playback.stop()
        self.play_button.setText(self.t("play"))
        if self.view == "review" and not self.task:
            self.update_transport()
            self.show_position()
            self.canvas.fit()

    def change_path_style(self, attribute, value):
        setattr(self.path_style, attribute, value)
        self.show_path_scale()
        if self.shows_paths() and not self.task:
            self.show_paths()

    def change_path_scale(self, value):
        if self.review_run is not None:
            self.path_scales[self.review_run] = value
        self.change_path_style("um_per_px", value or None)

    def show_path_scale(self):
        self.path_form.setRowVisible(self.path_scale, self.path_style.scale_bar)
        self.path_form.setRowVisible(self.path_scale_note, self.path_style.scale_bar and not self.path_style.um_per_px)

    def show_paths(self):
        """Draws in the background; of several changes in a row only the last one counts."""
        wanted = self.path_wanted = self.review_run, self.review_stream, replace(self.path_style)
        if self.path_drawing:
            return
        version = tracks_version(self.review_run)
        if self.path_shown[0] == (wanted, version) and self.path_shown[1] is self.canvas.image:
            return                  # still on the screen
        self.path_drawing = True

        def ready(answer):
            self.path_drawing = False
            if not self.shows_paths() or self.task:
                return
            if self.path_wanted != wanted:
                return self.show_paths()
            if isinstance(answer, Exception):
                self.log(str(answer))
                return self.set_state(self.readable(answer))
            image, animals = answer
            self.review_record = None
            self.canvas.show_scale = False      # the picture has its own
            self.canvas.set_image(image)
            self.path_shown = (wanted, version), self.canvas.image
            self.place.setText(f"{wanted[1]}  ·  {image.shape[1]} × {image.shape[0]}")
            self.set_state(self.t("ready" if animals else "no_paths"))
        self.set_state(self.t("drawing_paths"))
        self.background(lambda: self.pictures.draw(*wanted), ready, ready)

    def save_paths(self):
        """One picture, or one for every ROI, where the user wants to have them."""
        run = self.review_run
        if self.task or run is None:
            return
        several = len({s.split("/")[0] for s in self.review_streams}) > 1

        def name(stream):
            return re.sub(r"[^\w-]+", "_", "_".join(dict.fromkeys(([stream.split("/")[0]] if several else [])+[stream.rsplit("/", 1)[-1]])))
        folder = Path(self.preferences.get("pictures") or run)
        folder = folder if folder.is_dir() else run
        if self.path_which.currentData() == "all" and len(self.review_streams) > 1:
            chosen = QFileDialog.getExistingDirectory(self, self.t("path_folder"), str(folder))
            if not chosen:
                return
            folder = target = Path(chosen)/f"{run.name}_paths"
            number = 2
            while target.exists():
                target, number = folder.with_name(f"{folder.name}_{number}"), number+1
            title = self.path_style.title.strip()
            work = [(stream, target/f"{name(stream)}.png", f"{title}  {name(stream)}" if title else "") for stream in self.review_streams]
        else:
            chosen, _ = QFileDialog.getSaveFileName(self, self.t("path_save"), str(folder/f"{name(self.review_stream)}_paths.png"),
                                                    "PNG (*.png);;JPEG (*.jpg);;TIFF (*.tif)")
            if not chosen:
                return
            target = Path(chosen)
            if target.suffix.lower() not in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
                target = target.with_name(target.name+".png")
            work = [(self.review_stream, target, self.path_style.title)]
        self.preferences["pictures"], style, stop = str(Path(chosen) if Path(chosen).is_dir() else target.parent), replace(self.path_style), threading.Event()

        def make(task):
            for number, (stream, path, title) in enumerate(work, 1):
                if stop.is_set():
                    raise engine.Cancelled()
                write_image(path, self.pictures.draw(run, stream, replace(style, title=title))[0])
                task.statusEvent.emit(("paths_progress", {"current": number, "total": len(work)}))
            return target
        self.start_task(make, lambda path: self.set_state(self.t("saved_in", path=path)), self.t("drawing_paths"), stop)

    def redraw(self):
        if self.task or self.review_run is None:
            return

        def run():
            cfg, path, stop = deepcopy(self.collect(tracking=False)), self.review_run, threading.Event()
            self.start_task(lambda task: redraw_cache(path, cfg, stop, lambda key, data: task.statusEvent.emit((key, data))),
                            lambda path: self.set_state(self.t("saved_in", path=path)), self.t("redrawing"), stop)
        self.attempt(run)

    def export_report(self):
        if self.review_run:
            run = self.review_run
            self.start_task(lambda task: export_excel(run), lambda path: self.set_state(self.t("saved_in", path=path)), self.t("exporting"))

    def reanalyse(self):
        """Back to step 04 with the images this result was made from, and with its areas."""
        run = self.review_run
        origin = Path((sources.manifest_of(run).get("summary") or {}).get("input_root") or run)
        self.attempt(lambda: (self.set_source(*(origin, run) if origin.exists() else (run,)), self.nav.setCurrentRow(ANALYSIS)))

    def update_corrected_run(self, run, stream):
        """After step 05 wrote corrected tracks: the report and the video follow."""
        from .editor.runs import rebuild
        if self.task:
            return self.set_state(self.t("busy"))
        cfg, stop = deepcopy(self.config), threading.Event()
        cfg.analysis.tracker = "ukf"
        self.start_task(lambda task: rebuild(run, stream, cfg, stop, lambda key, data: task.statusEvent.emit((key, data))),
                        lambda path: self.set_state(self.t("corrected_saved", path=path)), self.t("redrawing"), stop)

    # ================================================================ navigation

    def change_step(self, index):
        if index < 0:
            return
        self.playback.stop()
        self.center.setCurrentIndex({EDITOR: 1, TRAINING: 2}.get(index, 0))
        if index == EDITOR:
            if self.editor.doc is None and self.review_run is not None and self.is_analysis(self.review_run):
                self.editor.open_run(self.review_run, getattr(self, "review_stream", ""))
            self.editor.canvas.setFocus()
            return
        if index == TRAINING:
            return self.trainer.opened()
        self.pages.setCurrentIndex(index)
        self.step_title.setText(self.t(STEPS[index]))
        if index in (ANALYSIS, REVIEW) and self.task and self.is_preview_job():
            self.after_live_view(lambda: self.change_step(self.nav.currentRow()))       # these steps show recorded images
        if not self.task:
            camera = bool(self.stream_frames)
            recorded = self.source is not None and self.source.kind == "run"            # step 02 then prepares the next recording
            if index == REVIEW:
                self.fill_runs()
                if self.review_run is not None:
                    self.view = "review"
            elif index == ANALYSIS and self.source:
                self.view = "source"
            elif camera and (index in (CAMERA, PLAN) or index == AREAS and (recorded or not self.source)):
                self.view = "camera"
                self.save_geometry()
                self.load_geometry(self.camera_owner())
            elif self.view == "review":
                self.view = "source" if self.source else "camera" if camera else ""
            if self.view == "source" and self.geo_owner != self.source_owner():
                self.save_geometry()
                self.load_geometry(self.source_owner())
        if index == PLAN:
            self.space_timer.start()
        self.update_transport()
        self.redisplay()
        self.set_tool(SELECT)

    def redisplay(self):
        """Show whatever the current step and view call for."""
        step = self.nav.currentRow()
        c = self.canvas
        areas = step in (AREAS, ANALYSIS)
        idle = self.task is None or self.is_preview_job()
        for key, button in self.tools.items():
            button.setVisible(areas and self.view != "tile" and (key != OBJECT or step == ANALYSIS))
            button.setEnabled(idle and (key in (SELECT, OBJECT) or self.full_frame()))
        c.enabled = areas and idle
        c.show_areas = (self.view in ("source", "camera")) and step != REVIEW
        c.show_objects = step == ANALYSIS and self.view == "source"
        if self.view == "source" and self.source and not self.task:
            self.show_position()
        elif self.view == "review" and not self.task:
            self.show_review_frame(self.position)
        elif self.view == "camera" and self.stream_selector.currentText() in self.stream_frames:
            name = self.stream_selector.currentText()
            self.show_image(self.stream_frames[name], name)
        elif not self.view:
            self.current_image = None
            c.set_image(None)
        self.show_areas_facts()
        self.welcome.setVisible(c.image is None and self.task is None)
        self.update_primary()
        self.update_floating()

    def update_primary(self):
        if not hasattr(self, "primary"):
            return
        step = self.nav.currentRow()
        live = self.task is not None and self.is_preview_job()
        choice = {CAMERA: ("next_areas", lambda: self.nav.setCurrentRow(AREAS)) if live else ("preview", self.start_preview),
                  AREAS: ("next_plan", lambda: self.nav.setCurrentRow(PLAN)),
                  PLAN: ("start", self.start_capture), ANALYSIS: ("run_analysis", self.start_analysis),
                  REVIEW: ("check_tracks", self.check_tracks)}.get(step)
        visible = choice is not None and (step != REVIEW or (self.review_run is not None and self.is_analysis(self.review_run)))
        self.primary.setVisible(visible)
        if choice:
            self.primary.setText(self.t(choice[0]))
            self.primary_action = choice[1]
        self.primary.setEnabled((self.task is None or live or step == AREAS) and not (self.hardware_blocked and step in (CAMERA, PLAN)))

    def check_tracks(self):
        if self.editor.run is None or self.editor.run.run != self.review_run or self.editor.run.stream != self.review_stream:
            if not self.editor.open_run(self.review_run, self.review_stream):
                return
        self.nav.setCurrentRow(EDITOR)

    @staticmethod
    def is_analysis(run):
        with database(run/"records.sqlite") as db:
            return db.execute("SELECT 1 FROM frames WHERE detections != '[]' LIMIT 1").fetchone() is not None

    def update_transport(self):
        """Slider and stream list below the image."""
        names, count = [], 0
        if self.view == "source" and self.source:
            count = self.source.count
            names = list(self.source.streams) if self.source.kind == "run" else []
            current = self.source.stream if names else ""
        elif self.view == "review":
            names, current = getattr(self, "review_streams", []), getattr(self, "review_stream", "")
            count = 0 if self.shows_paths() else len(self.review_rows)
        else:
            names, current = [] if self.view == "tile" else list(self.stream_frames), self.stream_selector.currentText()
        self.stream_selector.clear()
        self.stream_selector.addItems(names)
        if current in names:
            self.stream_selector.setCurrentText(current)
        self.stream_selector.setVisible(len(names) > 1)
        self.seek.blockSignals(True)
        self.seek.setRange(0, max(0, count-1))
        self.seek.setValue(min(self.position, max(0, count-1)))
        self.seek.blockSignals(False)
        for w in (self.seek, self.play_button, self.frame_label):
            w.setVisible(count > 1)
        self.transport.setVisible(count > 1 or len(names) > 1)

    def set_position(self, index):
        self.position = index
        self.seek.blockSignals(True)
        self.seek.setValue(index)
        self.seek.blockSignals(False)
        self.show_position()

    def show_position(self):
        if self.view == "review":
            self.show_review_frame(self.position)
        elif self.view == "source" and self.source:
            try:
                image = self.source.read(self.position)
            except (OSError, ValueError) as error:
                self.playback.stop()
                return self.set_state(self.readable(error))
            self.show_image(image, "")
            seconds = self.position*self.source.interval_s
            self.frame_label.setText(f"{self.t('frame')} {self.position+1} / {self.source.count}  ·  {clock(seconds)}")

    def show_image(self, image, name):
        self.current_image = image
        c = self.canvas
        shown = image if c.tool == ALIGN or not self.full_frame() else self.corrected(image)
        c.objects = self.marks.get(self.mark_key(), []) if self.view == "source" else []
        c.chosen = -1
        width, height = image.shape[1], image.shape[0]
        c.reduced = 1.
        camera = next((x for x in self.config.cameras if x.id == name), None) if self.view == "camera" else None
        if camera:                              # live images are reduced before they are shown
            c.reduced = camera.width/width
            width, height = camera.width, camera.height
        c.set_image(shown)
        here = self.mark_key() if self.mark_key() in self.looked else None
        if c.tool == OBJECT and self.looked and here != getattr(self, "described", None):
            self.described = here
            self.update_floating()              # tells what was found on this frame
        if not c.areas and self.full_frame() or c.areas and not self.full_frame():
            self.show_areas_facts()
        c.show_scale = self.view != "tile"      # a preview of the analysis may be reduced
        size = f"{width} × {height}" if c.show_scale else ""
        self.place.setText("  ·  ".join(x for x in ("" if camera and self.stream_selector.count() > 1 else name, size, self.t("simulated") if name.startswith("demo") else "") if x))
        if self.welcome.isVisible():
            self.welcome.hide()
            self.update_floating()

    def select_stream(self, stream):
        if self.view == "review":
            return self.load_review_stream(stream)
        if self.view == "source" and self.source and self.source.kind == "run":
            self.save_geometry()
            self.source.choose(stream)
            self.load_geometry(self.source_owner())
            self.position = min(self.position, self.source.count-1) if self.whole() else 0
            self.update_transport()
            self.show_areas_facts()
            return self.show_position()
        if self.view == "camera" and stream in self.stream_frames:
            self.stream_selector.setCurrentText(stream)
            index = next((i for i, c in enumerate(self.config.cameras) if c.id == stream.split("/")[0]), self.current_camera_index)
            if index != self.current_camera_index:
                self.camera_selector.setCurrentIndex(index)
            self.show_image(self.stream_frames[stream], stream)

    def hover(self, point):
        if self.view != "review" or self.shows_paths() or self.review_record is None or self.playback.isActive() or self.task:
            return
        image, detections, tracks, elapsed = self.review_record
        found = None
        if point:
            found = next((d for d in detections if d["bbox"][0] <= point[0] <= d["bbox"][2] and d["bbox"][1] <= point[1] <= d["bbox"][3]), None)
        if found is getattr(self, "hovered_object", None):
            return
        self.hovered_object = found
        self.object_details.setPlainText(json.dumps({k: v for k, v in found.items() if k not in ("mask_bits", "polygon", "measurements")},
                                                    ensure_ascii=False, indent=2) if found else "")
        self.canvas.set_image(render(image, [d for d in detections if d.get("positive", True)], tracks, elapsed, self.config.analysis,
                                     found.get("track_id") if found else None))

    def toggle_playback(self):
        if self.playback.isActive():
            self.playback.stop()
        elif self.seek.maximum():
            fps = 1/self.source.interval_s if self.view == "source" and self.source else self.config.storage.video_fps
            self.playback.start(max(15, round(1000/min(60., fps if fps >= 5 else 10.))))
        self.play_button.setText(self.t("pause" if self.playback.isActive() else "play"))

    def next_frame(self):
        if self.position >= self.seek.maximum():
            self.toggle_playback()
        else:
            self.set_position(self.position+1)

    # ================================================================ opening and dropping files

    def eventFilter(self, watched, event):
        """Files may be dropped anywhere, also on text fields that would take them as text."""
        kind = event.type()
        if kind == QEvent.Type.Wheel and isinstance(watched, (QComboBox, QAbstractSpinBox, QTabBar, QSlider)):
            event.ignore()          # scrolls the page instead of changing a setting by accident
            return True
        if kind in (QEvent.Type.DragEnter, QEvent.Type.DragMove, QEvent.Type.Drop, QEvent.Type.DragLeave) and isinstance(watched, QWidget) \
                and watched.window() is self:
            if kind == QEvent.Type.DragLeave:
                self.drop_note.hide()
                return False
            paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
            if paths:
                event.acceptProposedAction()
                if kind == QEvent.Type.DragEnter:
                    self.drop_note.setText(self.t("drop_now", names="\n".join(f"{self.t('is_'+sources.classify(p))}  {p.name}" for p in paths[:5])))
                    self.place_overlays()
                    self.drop_note.raise_()
                    self.drop_note.show()
                elif kind == QEvent.Type.Drop:
                    self.drop_note.hide()
                    # Let the file manager finish the drag before a dialog can open.
                    QTimer.singleShot(0, lambda: self.open_paths(paths))
                return True
        return super().eventFilter(watched, event)

    def open_paths(self, paths):
        """Any mix of settings, models, videos, photos, experiments and tracking files."""
        if self.task and not self.is_preview_job() or self.trainer.job:
            return self.set_state(self.t("busy"))
        if self.task:
            return self.after_live_view(lambda: self.open_paths(paths))
        found: dict[str, list[Path]] = {}
        for path in paths:
            found.setdefault(sources.classify(path), []).append(path)
        self.attempt(lambda: self.open_found(found))

    def open_found(self, found):
        step, opened = self.nav.currentRow(), False
        if "package" in found:
            self.nav.setCurrentRow(TRAINING)
            return self.trainer.images.add_package(found["package"][0])
        if step == TRAINING and ("image" in found or "photos" in found):
            return self.trainer.images.add_pictures([p for x in found.get("photos", []) for p in sorted(x.iterdir())]+found.get("image", []))
        if "settings" in found:
            self.apply_settings(AppConfig.load(found["settings"][0]))
            opened = True
        if "model" in found:
            self.set_model(found["model"][0])
            self.nav.setCurrentRow(ANALYSIS)
            opened = True
        video = (found.get("video") or [None])[0]
        if "project" in found:
            self.nav.setCurrentRow(EDITOR)
            return self.editor.load_project(str(found["project"][0]))
        if "tracks" in found:
            self.nav.setCurrentRow(EDITOR)
            tracks = str(found["tracks"][0])
            return self.editor.open_video(str(video), tracks) if video else self.editor.open_tracks(tracks)
        if video and step == EDITOR:
            return self.editor.open_video(str(video))
        pictures = video or (found.get("photos") or found.get("image") or [None])[0]
        if pictures:
            self.set_source(pictures)
            self.nav.setCurrentRow(AREAS if step == AREAS else ANALYSIS)
            self.redisplay()
            extra = len(found.get("video", []))+len(found.get("photos", []))-1
            if extra > 0:
                self.set_state(self.t("one_at_a_time", name=pictures.name))
            return
        if "run" in found:
            run = found["run"][0]
            run = run if run.is_dir() else run.parent
            if step == EDITOR and self.is_analysis(run):
                self.editor.open_run(run)
            elif step in (AREAS, ANALYSIS) or not self.is_analysis(run):
                self.set_source(run)
                self.nav.setCurrentRow(ANALYSIS)
                self.redisplay()
            else:
                self.set_review_run(run)
                self.nav.setCurrentRow(REVIEW)
                self.redisplay()
            return
        if not opened:
            self.show_error(self.t("cannot_open", names=", ".join(p.name for x in found.values() for p in x)))

    @staticmethod
    def open_folder(path):
        if path and Path(path).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    # ================================================================ capture and live images

    def push_preview(self, stream, image):
        # Bounded mailbox: queued Qt signals must not retain unbounded full frames.
        with self.preview_lock:
            self.preview_frames[stream] = image

    def drain_preview(self):
        with self.preview_lock:
            pending, self.preview_frames = self.preview_frames, {}
        if not self.task and pending:
            return
        if self.view == "tile" and pending:             # the first image of the ROI that is analysed now
            stream, image = list(pending.items())[-1]
            self.show_image(image, stream)
            return self.running.raise_()
        for stream, image in pending.items():
            new = stream not in self.stream_frames
            first = not self.stream_frames
            self.stream_frames[stream] = image
            if new:
                self.view = "camera"
                self.update_transport()
                if first:
                    self.redisplay()
            if self.stream_selector.currentText() == stream and self.nav.currentRow() != EDITOR:
                self.show_image(image, stream)

    def start_preview(self):
        self.attempt(lambda: self.launch_capture(deepcopy(self.collect(tracking=False)), True))

    def start_capture(self):
        def run():
            cfg = deepcopy(self.collect(tracking=False))
            if self.choose_division(cfg):
                self.after_live_view(lambda: self.attempt(lambda: self.launch_capture(cfg, False)))
        self.attempt(run)

    def after_live_view(self, function):
        """The live view stops by itself for anything that needs the camera or its place."""
        if self.task and self.is_preview_job():
            self.queued = function
            self.stop_job()
        else:
            function()

    def launch_capture(self, cfg, preview_only):
        if self.hardware_blocked:
            return self.show_error(self.t("restart_required"))
        if self.task:
            return self.set_state(self.t("busy"))
        task = Task(lambda task: self.job.run(preview_only))
        cfg.capture.live = True
        self.job = CaptureSession(cfg, lambda key, data: task.statusEvent.emit((key, data)), self.push_preview)
        self.job.preview_only = preview_only
        self.stream_frames.clear()
        self.view = "camera"
        self.current_image = None
        self.load_geometry(self.camera_owner())
        self.start_task_object(task, self.capture_finished, self.t("previewing" if preview_only else "capturing"))

    def capture_finished(self, path):
        if not path:
            return self.set_state(self.t("ready"))
        self.last_run = Path(path)
        self.log(self.t("done")+": "+str(path))
        manifest = json.loads((Path(path)/"manifest.json").read_text(encoding="utf-8"))
        self.measurement.setPlainText(json.dumps(manifest["summary"], ensure_ascii=False, indent=2))
        self.fill_runs()
        self.set_source(Path(path))
        if self.nav.currentRow() == PLAN:
            self.nav.setCurrentRow(ANALYSIS)
        self.redisplay()
        cells = len(self.all_cells())
        self.set_state(self.t("capture_done_whole", n=cells, path=path) if self.whole() and cells > 1 else self.t("capture_done", path=path))

    # ================================================================ jobs

    def background(self, function, done, failed=lambda error: None):
        helper = Helper(function)
        self.helpers.append(helper)

        def finish(handler, value):
            self.helpers.remove(helper)
            handler(value)
        helper.result.connect(lambda value: finish(done, value))
        helper.failed.connect(lambda error: finish(failed, error))
        helper.thread.start()

    def start_task(self, function, done, text="", stop=None):
        if self.task:
            return self.set_state(self.t("busy"))
        if stop is not None:
            class Stop:
                pass
            self.job = Stop()
            self.job.stop = stop.set
        elif self.job is not self.worker:
            self.job = None
        self.start_task_object(Task(function), done, text)

    def start_task_object(self, task, done, text=""):
        self.playback.stop()
        self.task, self.started, self.areas_done = task, None, None
        task.statusEvent.connect(self.on_event)
        task.result.connect(done)
        task.failed.connect(self.task_error)
        task.finished.connect(self.task_finished)
        self.set_state(text or self.t("running"))
        self.progress.setRange(0, 0)
        self.progress.setVisible(not self.is_preview_job())
        self.stop_button.setVisible(self.job is not None)
        self.stop_button.setEnabled(True)
        for index, page in enumerate(self.page_controls):
            page.setEnabled(index in (AREAS, PLAN) and self.is_preview_job() or index == HARDWARE)
        self.language.setEnabled(False)
        self.settings_button.setEnabled(False)
        self.redisplay()
        task.start()

    def is_preview_job(self):
        return isinstance(self.job, CaptureSession) and self.job.preview_only

    def ask_to_stop(self):
        """Tracking goes cell by cell: what is lost by stopping now should be clear."""
        job, at = self.job, self.areas_done
        if at and at[0] < at[1] and at[1] > 1:
            answer, _ = self.ask("stop_title", self.t("stop_text", done=at[0], total=at[1]), self.t("stop_info"), ["stop_now"], cancel="go_on")
            if answer is None or self.job is not job:
                return
        self.stop_job()

    def stop_job(self):
        if self.job:
            self.job.stop()
            self.set_state(self.t("stopping"))
            self.running.step.setText(self.t("card_stopping"))
        self.stop_button.setEnabled(False)

    def on_event(self, event):
        key, data = event
        if key == "statistics":
            self.numbers.setText(self.t("numbers", elapsed=clock(data["elapsed_s"]), saved=data["saved"], dropped=data["dropped"],
                                        queue=data["queue"], capacity=data["queue_capacity"]))
            return
        if key == "analysis_progress":
            return self.show_analysis(data)
        if key in PROGRESS:
            self.show_progress(key, data["current"], data["total"])
        elif key == "loading_models":
            self.set_state(self.t("loading_models"))
            self.running.step.setText(self.t("loading_models"))
        elif key == "tracking_stage":
            if not data["detail"] or "|" in data["detail"]:        # training tables would bury everything else
                return
        elif key == "install":
            self.set_state(self.t("installing")+"  ·  "+data["line"].strip()[:110])
        elif key == "fixed_number" and data["unknown_rois"]:
            self.show_error(self.t("unknown_rois", names=", ".join(data["unknown_rois"]), streams=", ".join(data["streams"])))
        if key not in PROGRESS:
            self.log(key+"  "+json.dumps(data, ensure_ascii=False))

    def show_analysis(self, data):
        """The ROI in work, everything together and the time, in the middle of the image and in the line at the bottom."""
        step, first, together, areas = data["step"], data["finished"]+1, data["together"], data["areas"]
        self.areas_done = data["finished"], areas
        first = min(first, areas-together+1)            # the report comes after the last one
        cells = f"{first}–{min(areas, first+together-1)}" if together > 1 else first
        known = step != "identify"                      # idtracker.ai does not tell how far it is
        done, total = (data["step_current"], data["step_total"]) if known else (data["rois_done"], data["rois_total"])
        text = self.t("step_"+step)+(f"  {done} / {total}" if known or total > 1 else "")
        if not self.stop_button.isEnabled():
            text = self.t("card_stopping")
        card = self.running
        card.step.setText(text)
        card.names[0].setText(self.t("card_only") if areas == 1 else self.t("card_together", k=together, i=cells, n=areas) if together > 1
                              else self.t("card_area", i=cells, n=areas))
        card.show_shares(data["part"] if known else None, data["whole"])
        self.progress.setRange(0, 1000)
        self.progress.setValue(round(1000*data["whole"]))
        self.analysis_left = None if data["left_s"] is None else (data["left_s"], time.monotonic())
        where = "  ·  "+self.t("area_progress", i=cells, n=areas) if areas > 1 else ""
        self.set_state(text+where)
        self.show_running_time()

    def time_left(self):
        if self.analysis_left is None:
            return ""
        seconds = self.analysis_left[0]-(time.monotonic()-self.analysis_left[1])
        return self.t("time_left", time=short_clock(seconds)) if seconds >= 1 else ""

    def show_running_time(self):
        """Every second, so that it can be seen that the program works also when a step takes long."""
        text = self.t("card_time", time=short_clock(time.monotonic()-self.analysis_began))
        left = self.time_left()
        self.running.time.setText(text+("  ·  "+left if left else ""))
        self.place_overlays()

    def show_progress(self, key, current, total):
        now = time.monotonic()
        if self.started is None or current < self.started[1]:
            self.started = now, current
        self.progress.setRange(0, 1000)
        self.progress.setValue(round(1000*current/max(1, total)))
        elapsed, steps = now-self.started[0], current-self.started[1]
        left = f"  ·  {self.t('time_left', time=short_clock(elapsed/steps*(total-current)))}" if elapsed > 3 and steps else ""
        count = f"{current/1e6:.0f} / {total/1e6:.0f} MB" if key == "download" else f"{current} / {total}"
        self.set_state(f"{self.t(key)}  {count}{left}")

    def set_state(self, text):
        self.state.setText(str(text).splitlines()[0][:230] if text else "")

    def task_error(self, error):
        details = getattr(error, "details", str(error))
        if isinstance(error, engine.Cancelled) or "Cancelled" in type(error).__name__:
            return self.set_state(self.t("stopped"))
        if "Driver blocked" in details or "Writer did not stop" in details:
            self.hardware_blocked = True
        self.log(details)
        self.set_state(self.t("error"))
        self.show_error(self.readable(error), details)

    def task_finished(self):
        task, self.task, self.job = self.task, None, None
        for page in self.page_controls:
            page.setEnabled(True)
        self.language.setEnabled(True)
        self.settings_button.setEnabled(True)
        self.progress.hide()
        self.running.hide()
        self.clock_timer.stop()
        self.stop_button.hide()
        self.numbers.clear()
        if self.view == "tile":
            self.view = "source" if self.source else ""
        self.update_transport()
        self.redisplay()
        task.deleteLater()
        queued, self.queued = self.queued, None
        if queued:
            QTimer.singleShot(0, queued)

    def attempt(self, function):
        """Run an action of the user; explain a problem instead of failing silently."""
        try:
            return function()
        except Exception as error:
            self.job = None if self.task is None else self.job
            self.show_error(self.readable(error), "" if isinstance(error, Problem) else str(error))

    def unexpected(self, kind, error, trace):
        """A mistake in the program itself. Without this, Qt would end the program at once."""
        details = "".join(traceback.format_exception(kind, error, trace))
        self.log(details)
        if details not in self.explained:       # something that is drawn again and again fails again and again
            self.explained.add(details)
            QTimer.singleShot(0, lambda: self.show_error(self.t("unexpected"), details))

    def readable(self, error) -> str:
        return error.text(self.config.language) if isinstance(error, Problem) else explain(readable(error), self.config.language)

    def show_error(self, text, details=""):
        box = QMessageBox(QMessageBox.Icon.Warning, self.t("error"), text[-1200:], parent=self)
        box.addButton(self.t("ok"), QMessageBox.ButtonRole.AcceptRole)
        if details and details.strip() != text.strip():
            box.setDetailedText(details)
        box.exec()

    def ask(self, title, text, info, answers, cancel="cancel", remember=None, icon=QMessageBox.Icon.Question):
        """(key of the chosen answer or None, whether to remember it)"""
        box = QMessageBox(icon, self.t(title), text, parent=self)
        box.setInformativeText(info)
        buttons = [(box.addButton(self.t(key), QMessageBox.ButtonRole.AcceptRole), key) for key in answers]
        no = box.addButton(self.t(cancel), QMessageBox.ButtonRole.RejectRole)
        box.setEscapeButton(no)
        if remember:
            box.setCheckBox(QCheckBox(self.t(remember), box))       # without an owner Python deletes it at once
        box.exec()
        return next((key for button, key in buttons if button is box.clickedButton()), None), bool(remember and box.checkBox().isChecked())

    def confirm(self, key, text, yes="yes", no="no"):
        return self.ask(key, text, "", [yes], no)[0] is not None

    def confirm_info(self, key, text):
        box = QMessageBox(QMessageBox.Icon.Information, self.t(key), text, parent=self)
        box.addButton(self.t("ok"), QMessageBox.ButtonRole.AcceptRole)
        box.exec()

    def ask_text(self, key, text, value=""):
        """(what was typed, whether to use it)"""
        return QInputDialog.getText(self, self.t(key), text, text=value)

    def ask_choice(self, key, text, options):
        """Like ask_text, with suggestions."""
        return QInputDialog.getItem(self, self.t(key), text, options, 0, True)

    # ================================================================ settings, language, updates

    def save_settings(self):
        def run():
            cfg = self.collect(tracking=False)
            cfg.analysis.tracker, cfg.analysis.consensus = self.config.analysis.tracker, self.config.analysis.consensus
            path, _ = QFileDialog.getSaveFileName(self, self.t("save"), "zvision-lab-settings.json", "JSON (*.json)")
            if path:
                cfg.save(path)
                self.set_state(self.t("saved_in", path=path))
        self.attempt(run)

    def load_settings(self):
        path, _ = QFileDialog.getOpenFileName(self, self.t("load"), "", "JSON (*.json)")
        if path:
            self.open_paths([Path(path)])

    def apply_settings(self, cfg):
        self.config = cfg
        self.current_camera_index = 0
        self.geo, self.geo_owner = None, None
        self.forget_marks()
        self.counts_typed = bool(cfg.analysis.animals_per_roi or cfg.analysis.animals_by_roi)
        self.build()
        self.set_state(self.t("settings_loaded"))

    def edit_json(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(self.t("advanced_json"))
        dialog.resize(850, 760)
        layout = QVBoxLayout(dialog)
        layout.addWidget(label(self.t("json_hint")))
        self.save_geometry()
        edit = QPlainTextEdit(json.dumps(self.config.to_dict(), ensure_ascii=False, indent=2))
        edit.setFont(QFont("Consolas", 10))
        layout.addWidget(edit)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Apply).setText(self.t("use"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(self.t("cancel"))
        buttons.rejected.connect(dialog.reject)

        def apply():
            cfg = AppConfig.from_dict(json.loads(edit.toPlainText()))
            dialog.accept()
            self.apply_settings(cfg)
        buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(lambda: self.attempt(apply))
        layout.addWidget(buttons)
        dialog.exec()

    def change_language(self):
        self.save_geometry()
        self.config.language = self.language.currentData()
        self.preferences["language"] = self.config.language
        self.build()

    def start_services(self):
        """Things the running program looks up by itself; not done in tests."""
        self.preferences, self.services = load_preferences(), True
        self.refresh_devices()

        def listed(found):
            self.online_models = found
            if not self.task:
                self.fill_models()
        self.background(models.online, listed, lambda error: self.log(self.t("models_offline")+"  "+str(error)))
        today = datetime.now().strftime("%Y-%m-%d")
        if self.preferences.get("check_updates", True) and self.preferences.get("last_check") != today:
            self.preferences["last_check"] = today
            self.check_updates(True)

    def check_updates(self, quiet):
        if not quiet:
            self.set_state(self.t("checking_update"))

        def done(release):
            self.release = release
            self.update_button.setVisible(release is not None)
            if release:
                self.update_button.setText(self.t("update_short", version=release.version))
                if not quiet:
                    self.offer_update()
            elif not quiet:
                self.set_state(self.t("up_to_date", version=__version__))
        self.background(updates.newest, done, lambda error: self.log(str(error)) if quiet else self.show_error(self.t("update_failed"), str(error)))

    def offer_update(self):
        r = self.release
        if r is None:
            return
        checkout = updates.source_checkout()
        box = QMessageBox(QMessageBox.Icon.Information, self.t("check_update"), self.t("update_text", new=r.version, old=__version__, size=r.size/1e6), parent=self)
        box.setInformativeText(self.t("update_source" if checkout else "update_exe"))
        box.setDetailedText(r.notes[:6000])
        go = box.addButton(self.t("update_now"), QMessageBox.ButtonRole.AcceptRole) if checkout or r.url else None
        page = box.addButton(self.t("update_page"), QMessageBox.ButtonRole.ActionRole)
        box.addButton(self.t("later"), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is page:
            QDesktopServices.openUrl(QUrl(r.page))
        elif go is not None and box.clickedButton() is go:
            if checkout:
                self.start_task(lambda task: updates.update_source(checkout), lambda _: self.confirm_info("check_update", self.t("update_restart")),
                                self.t("updating"))
                return
            stop = threading.Event()

            def saved(path):
                self.confirm_info("check_update", self.t("update_saved", path=path))
                self.open_folder(Path(path).parent)
            self.start_task(lambda task: updates.download(r, lambda done, total: task.statusEvent.emit(("download", {"name": r.file, "current": done, "total": total})), stop),
                            saved, self.t("downloading", name=r.file), stop)

    def closeEvent(self, event):
        if self.task and self.task.isRunning():
            self.queued = None
            self.stop_job()
            event.ignore()
            self.task.finished.connect(self.close)
            return
        if not self.editor.shut() or not self.trainer.shut():
            event.ignore()
            return
        self.playback.stop()
        self.preview_timer.stop()
        QApplication.instance().removeEventFilter(self)
        self.worker.close()
        if self.source:
            self.source.close()
        if self.review_images:
            self.review_images.close()
        if self.preferences:
            try:
                preferences_path().parent.mkdir(parents=True, exist_ok=True)
                atomic_json(preferences_path(), self.preferences)
            except OSError:
                pass
        event.accept()


def readable(error) -> str:
    """The message that matters; the full trace is one click away."""
    lines = [x for x in str(error).strip().splitlines() if x.strip()]
    if lines and any(x.startswith("Traceback") for x in lines):
        return lines[-1]
    return "\n".join(lines[-6:]) or type(error).__name__


def short_clock(seconds: float) -> str:
    minutes, rest = divmod(round(max(0., seconds)), 60)
    return f"{minutes//60}:{minutes % 60:02d}:{rest:02d}" if minutes >= 60 else f"{minutes}:{rest:02d}"


def usual(numbers: list[int]) -> int:
    """The usual number: animals are missed on some frames and doubled on others."""
    return max(Counter(numbers).items(), key=lambda x: (x[1], x[0]))[0]


def plate_of(wells, width, height) -> ROI | None:
    """A regular grid of round wells as one divided area."""
    if not wells:
        return None
    if len(wells) == 1:                         # a dish: everything outside it is hidden
        w = wells[0]
        x1, y1, x2, y2 = max(0, w.cx-w.r)/width, max(0, w.cy-w.r)/height, min(width, w.cx+w.r)/width, min(height, w.cy+w.r)/height
        return ROI("dish", [x1, y1, x2-x1, y2-y1], "ellipse")
    r = float(np.median([w.r for w in wells]))

    def lines(values):
        groups = [[v] for v in sorted(values)[:1]]
        for v in sorted(values)[1:]:
            groups[-1].append(v) if v-groups[-1][-1] < r*.8 else groups.append([v])
        return [float(np.mean(g)) for g in groups]
    xs, ys = lines([w.cx for w in wells]), lines([w.cy for w in wells])
    if len(xs)*len(ys) != len(wells):
        return None

    def span(centers, size):
        pitch = float(np.mean(np.diff(centers))) if len(centers) > 1 else 2.1*r
        low, high = centers[0]-pitch/2, centers[-1]+pitch/2
        # Equal cells must stay centred on the wells, so both sides shrink together.
        excess = max(0., -low, high-size)
        return (low+excess)/size, (high-excess)/size
    (x1, x2), (y1, y2) = span(xs, width), span(ys, height)
    return ROI("plate", [max(0., x1), max(0., y1), min(1., x2)-max(0., x1), min(1., y2)-max(0., y1)], "rectangle", len(ys), len(xs))
