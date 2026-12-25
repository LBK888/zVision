"""Step 05. Vocabulary: A is the selected track, B the partner (Ctrl+click).
Merge and swap act on A and B; everything else acts on A."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QKeySequence, QPainter
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                             QHBoxLayout, QHeaderView, QInputDialog, QLabel, QMenu, QMessageBox, QPushButton, QRadioButton,
                             QSizePolicy, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from ..messages import explain
from ..widgets import Tools
from . import formats, qc, runs, text
from .canvas import ARENA, DRAW, SELECT, Canvas, track_color
from .model import INTERP, EditError, MergeConflict, TrackDoc
from .text import say
from .timeline import ORDERS, Timeline
from .video import FrameReader, VideoReader, detect_wells

VIDEOS = "(*.mp4 *.avi *.mkv *.mov *.m4v *.wmv *.webm)"
TRACKS = "(*.xlsx *.csv *.tsv *.txt *.sqlite)"
AUTOFILL = 60                 # frames a hand-placed box may interpolate across


class Editor(QWidget):
    applied = pyqtSignal(object, str)           # run folder, stream: its report and video need an update
    run_requested = pyqtSignal()                # the main window knows the recent results

    def __init__(self):
        super().__init__()
        self.doc: TrackDoc | None = None
        self.video: FrameReader | None = None
        self.run: runs.RunTracks | None = None
        self.original = None
        self.info: dict = {}
        self.project_path = ""
        self.frame = 0
        self.sel = self.partner = -1
        self.range_in: int | None = None
        self.stop_at: int | None = None
        self.issues: list[qc.Issue] = []
        self.shown: list[qc.Issue] = []
        self.dismissed: set[str] = set()
        self._seen_version = self._saved_version = self._autosaved_version = self._applied_version = -1

        self.canvas, self.timeline = Canvas(), Timeline()
        self.canvas.hint = say("empty")
        self.where, self.message = Brief(), Brief()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.head, self.bar = QHBoxLayout(), Tools()
        self.head.setSpacing(8)
        self.head.setContentsMargins(14, 10, 14, 6)
        layout.addLayout(self.head)
        layout.addWidget(self.bar)
        top = QSplitter(Qt.Orientation.Horizontal)
        top.addWidget(self.canvas)
        top.addWidget(self._build_side())
        top.setStretchFactor(0, 1)
        top.setSizes([900, 360])
        main = QSplitter(Qt.Orientation.Vertical)
        main.addWidget(top)
        main.addWidget(self.timeline)
        main.setStretchFactor(0, 1)
        main.setSizes([680, 170])
        layout.addWidget(main, 1)
        self.foot = QHBoxLayout()
        self.foot.setSpacing(8)
        self.foot.setContentsMargins(14, 6, 14, 7)
        self.message.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.foot.addWidget(self.message)           # without a stretch: in a small window both texts give up the same room
        self.foot.addWidget(self.where)
        layout.addLayout(self.foot)
        self._build_actions()

        c, t = self.canvas, self.timeline
        c.picked.connect(self.pick)
        c.seek.connect(lambda f, tid: (self.pick(tid), self.go(f)))
        c.box_edited.connect(lambda tid, r: self.edit(lambda: self.doc.set_box(tid, c.frame, r, autofill=AUTOFILL)))
        c.box_drawn.connect(self._box_drawn)
        c.arenas_edited.connect(lambda a: self.edit(lambda: self.doc.set_arenas(a)))
        c.menu.connect(self._track_menu)
        t.menu.connect(self._track_menu)
        t.seek.connect(self.go)
        t.picked.connect(self.pick)
        self.play_timer = QTimer(self, timerType=Qt.TimerType.PreciseTimer, timeout=self._tick)
        self.issue_timer = QTimer(self, singleShot=True, interval=250, timeout=self._refresh_issues)
        self.autosave_timer = QTimer(self, interval=30_000, timeout=self._autosave)
        self.autosave_timer.start()
        self._sync()

    # --------------------------------------------------------------- widgets

    def _build_side(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(12, 4, 12, 8)
        self.sel_label = QLabel(textFormat=Qt.TextFormat.RichText, wordWrap=True)
        self.sel_label.setMinimumHeight(58)
        v.addWidget(self.sel_label)
        self.tabs = QTabWidget()
        v.addWidget(self.tabs, 1)

        page = QWidget()
        q = QVBoxLayout(page)
        q.setContentsMargins(0, 8, 0, 0)
        self.kind_box = QComboBox()
        self.kind_box.currentIndexChanged.connect(self._fill_issues)
        q.addWidget(self.kind_box)
        self.issue_table = self._table([say("h_time"), say("h_issue"), "ID", say("h_detail")])
        self.issue_table.currentCellChanged.connect(lambda r, *_: self._open_issue(r))
        self.issue_table.cellClicked.connect(lambda r, _: self._open_issue(r))
        q.addWidget(self.issue_table, 1)
        self.replay_button = QPushButton(say("replay") + "  (T)")
        self.replay_button.clicked.connect(self.replay)
        self.fix_button = QPushButton(objectName="primary")
        self.fix_button.clicked.connect(self.apply_suggestion)
        self.ok_button = QPushButton()
        self.ok_button.clicked.connect(self.dismiss)
        for b in (self.replay_button, self.fix_button, self.ok_button, self.kind_box):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)        # keys belong to the shortcuts
        for b in (self.replay_button, self.fix_button, self.ok_button):
            q.addWidget(b)
        self.tabs.addTab(page, say("to_check", n=0))

        page = QWidget()
        q = QVBoxLayout(page)
        q.setContentsMargins(0, 8, 0, 0)
        self.source_row = QWidget()
        row = QHBoxLayout(self.source_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel(say("source_result")))
        self.source_box = QComboBox()
        self.source_box.activated.connect(self._use_result)
        row.addWidget(self.source_box, 1)
        q.addWidget(self.source_row)
        self.track_table = self._table(["ID", say("h_arena"), say("h_from"), say("h_to"), say("h_boxes"), say("h_missing")])
        self.track_table.cellClicked.connect(self._open_track)
        q.addWidget(self.track_table, 1)
        self.tabs.addTab(page, say("tracks", n=0))
        self.tabs.tabBar().setFocusPolicy(Qt.FocusPolicy.NoFocus)
        return w

    @staticmethod
    def _table(headers) -> QTableWidget:
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.verticalHeader().hide()
        t.setShowGrid(False)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setFocusPolicy(Qt.FocusPolicy.NoFocus)            # arrow keys belong to the video
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        t.horizontalHeader().setStretchLastSection(True)
        t.verticalHeader().setDefaultSectionSize(26)
        return t

    def _act(self, text, key, fn, tip="", check=False) -> QAction:
        a = QAction(text, self, checkable=check)
        keys = [QKeySequence(k) for k in ([key] if isinstance(key, str) else key)]
        a.setShortcuts(keys)
        # Letters are shortcuts here only; other steps have text fields.
        a.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        a.setToolTip(f"{tip or text}  ({keys[0].toString()})")
        a.triggered.connect(fn)
        self.addAction(a)
        return a

    def _build_actions(self) -> None:
        def A(key, shortcut, fn, check=False):
            from .text import TEXT
            return self._act(say(key), shortcut, fn, say(key+"_tip") if key+"_tip" in TEXT else "", check)

        self.open_button = QToolButton(text=say("open"), popupMode=QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        for key, handler in (("open_run", self.run_requested.emit), ("open_video", self.open_dialog), ("open_project", self.open_project_dialog)):
            menu.addAction(say(key)).triggered.connect(handler)
        self.open_button.setMenu(menu)
        self.head.addWidget(self.open_button)
        self.title = QLabel()
        self.title.setObjectName("strong")
        self.head.addWidget(self.title)
        self.stream_box = QComboBox()
        self.stream_box.setMinimumWidth(170)
        self.stream_box.activated.connect(self._stream_chosen)
        self.head.addWidget(self.stream_box)
        self.head.addStretch()

        undo = A("undo", "Ctrl+Z", lambda: self._undo(True))
        redo = A("redo", ["Ctrl+Y", "Ctrl+Shift+Z"], lambda: self._undo(False))
        self.undo_act, self.redo_act = undo, redo
        save = A("save", "Ctrl+S", self.save)
        export = A("export", "Ctrl+E", self.export_dialog)
        change = A("change_video", "Ctrl+Shift+V", self.change_video)
        self.change_act = change
        for act in (save, export):
            b = QToolButton()
            b.setDefaultAction(act)
            self.head.addWidget(b)
        self.apply_button = QPushButton(say("apply"), objectName="primary")
        self.apply_button.setToolTip(say("apply_tip"))
        self.apply_button.clicked.connect(self.apply_to_run)
        self.head.addWidget(self.apply_button)

        f = lambda: self.canvas.frame
        cut = A("a_cut", "X", lambda: self.edit(lambda: self._cut(f())))
        head = A("a_head", "[", lambda: self.edit(lambda: self.doc.trim_before(self._need(), f())))
        tail = A("a_tail", "]", lambda: self.edit(lambda: self.doc.trim_after(self._need(), f())))
        merge = A("a_merge", "M", self.merge)
        swap = A("a_swap", "S", lambda: self.edit(lambda: self.doc.swap(*self._pair(), f())))
        fill = A("a_fill", "G", self.fill_gaps)
        self.draw_act = A("a_draw", "B", lambda on: self._mode(DRAW if on else SELECT), True)
        self.arena_act = A("a_arena", "W", lambda on: self._mode(ARENA if on else SELECT), True)
        self.path_act = A("a_path", "P", self._toggle_path, True)
        del_box = A("a_del_box", "Del", self._delete_box)
        del_track = A("a_del_track", "Shift+Del", lambda: self.edit(lambda: self.doc.delete_track(self._need())))
        del_range = A("a_del_range", "Ctrl+Del", self._delete_range)
        renum = A("a_renumber", "Ctrl+R", self.renumber)
        r_in = A("a_in", "I", lambda: self._range(True))
        r_out = A("a_out", "O", lambda: self._range(False))
        mark = A("a_mark", "R", lambda: self._review(True))
        unmark = A("a_unmark", "Shift+R", lambda: self._review(False))
        auto = A("a_auto", "Ctrl+F", self.auto_fix)
        wells = A("a_wells", "Ctrl+W", lambda: self._guard(self.find_wells))
        A("a_escape", "Esc", self._escape)
        play = A("a_play", "Space", self.toggle_play)
        for key, d in (("Left", -1), ("Right", 1), ("Shift+Left", -10), ("Shift+Right", 10), ("PgUp", -200), ("PgDown", 200)):
            self._act(f"{d:+d}", key, lambda _, d=d: self.go(self.frame + d))
        A("a_first", "Home", lambda: self.go(0))
        A("a_last", "End", lambda: self.go(self.timeline.n - 1))
        nxt = A("a_next", "E", lambda: self._step_issue(1))
        prv = A("a_previous", "Shift+E", lambda: self._step_issue(-1))
        A("suggest", ["Return", "Enter"], self.apply_suggestion)
        A("skip", "D", self.dismiss)
        A("replay", "T", self.replay)
        fit = A("a_fit", "F", self.canvas.fit)
        zoom = A("a_zoom", "C", self._center)
        self.label_act = A("a_labels", "L", self._labels, True)
        self.label_act.setChecked(True)

        bar = self.bar
        for a in (undo, redo, None, cut, head, tail, None, merge, swap, None, fill, self.draw_act, None, self.path_act, mark):
            bar.addAction(a) if a else bar.addSeparator()
        more = QToolButton(text=say("more"), popupMode=QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        for a in (del_box, del_range, del_track, renum, None, auto, self.arena_act, wells, None, r_in, r_out, unmark, None,
                  prv, nxt, None, fit, zoom, self.label_act, None, change):
            menu.addAction(a) if a else menu.addSeparator()
        more.setMenu(menu)
        bar.addWidget(more)
        self.order_button = Steady([say("order", name=say("order_"+order)) for order in ORDERS])
        self.order_button.setToolTip(say("order_tip"))
        self.order_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.order_button.clicked.connect(self._next_order)
        self.play_button = QPushButton(say("a_play"))
        self.play_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.play_button.clicked.connect(self.toggle_play)
        self.speed_box = QComboBox()
        self.speed_box.addItems(["0.25×", "0.5×", "1×", "2×", "4×"])
        self.speed_box.setCurrentIndex(2)
        self.speed_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.speed_box.currentIndexChanged.connect(lambda: self._play(self.play_timer.isActive()))
        self.frame_box = QSpinBox()
        self.frame_box.setKeyboardTracking(False)
        self.frame_box.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.frame_box.valueChanged.connect(self.go)
        for i, x in enumerate((self.order_button, self.play_button, self.speed_box, QLabel(say("frame")), self.frame_box)):
            self.foot.insertWidget(i, x)
        self.edit_acts = [cut, head, tail, fill, del_box, del_track, del_range, renum, self.path_act, zoom]
        self.pair_acts = [merge, swap]
        self.doc_acts = [save, export, self.draw_act, self.arena_act, auto, mark, unmark, wells, nxt, prv, r_in, r_out, play, fit, self.order_button]

    # ---------------------------------------------------------- open / save

    def open_dialog(self) -> None:
        v, _ = QFileDialog.getOpenFileName(self, say("choose_video"), "", f"{say('videos')} {VIDEOS};;{say('all_files')} (*)")
        if v:
            self.open_video(v)

    def open_video(self, video: str, tracks: str = "") -> bool:
        """A video needs its tracks: take the one with the same name, or ask."""
        if not tracks:
            stem = Path(video).stem
            near = [p for p in sorted(Path(video).parent.glob("*")) if p.suffix.lower() in (".xlsx", ".csv", ".tsv") and stem in p.stem]
            tracks = str(near[0]) if len(near) == 1 else ""
        if not tracks:
            tracks, _ = QFileDialog.getOpenFileName(self, say("choose_tracks"), str(Path(video).parent), f"{say('track_files')} {TRACKS};;{say('all_files')} (*)")
        return bool(tracks) and self._confirm_leave() and self._guard(lambda: self.open(video, tracks))

    def open_tracks(self, tracks: str) -> bool:
        """Tracks need their video: take the one with the same name, or ask."""
        folder, stem = Path(tracks).parent, Path(tracks).stem
        near = [p for p in sorted(folder.glob("*")) if p.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov", ".m4v") and p.stem in stem]
        video = str(near[0]) if len(near) == 1 else QFileDialog.getOpenFileName(
            self, say("choose_video"), str(folder), f"{say('videos')} {VIDEOS};;{say('all_files')} (*)")[0]
        return bool(video) and self.open_video(video, tracks)

    def open(self, video: str, tracks: str, project: str = "", stream: str | None = None) -> None:
        project = project or str(Path(tracks).with_suffix("")) + formats.PROJECT_SUFFIX
        if Path(project).exists() and self._ask("resume"):
            return self.open_project(project)
        if tracks.lower().endswith((".sqlite", ".db")) and stream is None:
            names = formats.uvc_streams(tracks)
            if len(names) > 1:
                every = say("all_streams")
                chosen, ok = QInputDialog.getItem(self, say("roi"), say("choose_stream"), [every, *names], 0, False)
                if not ok:
                    return
                stream = formats.ALL_STREAMS if chosen == every else chosen
        doc, original = formats.load_tracks(tracks, stream)
        reader = VideoReader(video)
        info = {"video": os.path.abspath(video), "tracks_file": os.path.abspath(tracks), "stream": stream, "tracks_sha256": formats.sha256(tracks)}
        self._install(doc, reader, original, info, project)
        self._saved_version = self._autosaved_version = doc.version
        if doc.last_frame() >= reader.n:
            QMessageBox.warning(self, say("track_files"), say("count_mismatch", last=doc.last_frame(), n=reader.n))
        self.find_wells()

    def open_run(self, folder: Path, stream: str = "") -> bool:
        """One ROI of an experiment analysed by this program."""
        def run():
            names = runs.streams(Path(folder))
            if not names:
                raise ValueError(say("no_tracks"))
            name = stream if stream in names else names[0]
            self._list_streams(Path(folder), names, name)
            self._open_stream(Path(folder), name)
        return self._confirm_leave() and self._guard(run)

    def _list_streams(self, folder: Path, names: list[str], current: str) -> None:
        """Every ROI, with the number of moments where the trackers disagreed."""
        waiting = runs.differences(folder)
        self.stream_box.clear()
        for name in names:
            self.stream_box.addItem(f"{name}  ·  {waiting[name]}" if name in waiting else name, name)
        self.stream_box.setCurrentIndex(self.stream_box.findData(current))

    def _stream_chosen(self) -> None:
        chosen = self.stream_box.currentData()
        if self.run and chosen != self.run.stream:
            if not self._confirm_leave() or not self._guard(lambda: self._open_stream(self.run.run, chosen)):
                self.stream_box.setCurrentIndex(self.stream_box.findData(self.run.stream))

    def _open_stream(self, folder: Path, stream: str) -> None:
        result, reader = runs.load(folder, stream)
        project = folder/"edits"/(stream.replace("/", "__") + formats.PROJECT_SUFFIX)
        doc, info = result.doc, {"run": str(folder), "stream": stream}
        resumed = False
        if project.exists() and self._ask("resume"):
            source = self._newest(str(project))
            doc, info = formats.load_project(source)
            resumed = source == str(project)
        self._install(doc, reader, None, info, str(project), result)
        self._saved_version = self._autosaved_version = doc.version if resumed or not project.exists() else -1
        self._refresh_issues()

    @staticmethod
    def _question(parent, title, text) -> bool:
        return QMessageBox.question(parent, title, text) == QMessageBox.StandardButton.Yes

    def _ask(self, topic: str) -> bool:
        return self._question(self, say(topic+"_title"), say(topic+"_ask"))

    def _newest(self, path: str) -> str:
        auto = path + ".autosave"
        newer = Path(auto).exists() and Path(auto).stat().st_mtime > Path(path).stat().st_mtime
        return auto if newer and self._ask("recover") else path

    def open_project_dialog(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, say("open"), "", f"{say('projects')} (*{formats.PROJECT_SUFFIX})")
        if p:
            self.load_project(p)

    def load_project(self, path: str) -> bool:
        return self._confirm_leave() and self._guard(lambda: self.open_project(path))

    def open_project(self, path: str) -> None:
        path = path.removesuffix(".autosave")
        source = self._newest(path) if Path(path).exists() else path + ".autosave"
        doc, info = formats.load_project(source)
        if info.get("run"):
            folder = Path(info["run"])
            if not (folder/"records.sqlite").is_file():
                folder = Path(path).parents[1]              # the whole experiment was moved
            result, reader = runs.load(folder, info["stream"])
            info["run"] = str(folder)
            self._list_streams(folder, runs.streams(folder), info["stream"])
            self._install(doc, reader, None, info, path, result)
        else:
            if not Path(info["video"]).exists():
                info["video"], _ = QFileDialog.getOpenFileName(self, say("find_video", path=info["video"]), "", f"{say('videos')} {VIDEOS}")
                if not info["video"]:
                    return
            original = None
            t = info.get("tracks_file", "")
            if Path(t).exists() and formats.sha256(t) == info.get("tracks_sha256"):
                original = formats.load_tracks(t, info.get("stream"))[1]
            else:
                QMessageBox.information(self, say("track_files"), say("original_lost"))
            self._install(doc, VideoReader(info["video"]), original, info, path)
        self._saved_version = self._autosaved_version = doc.version if source == path else -1
        self._sync()

    def _install(self, doc, reader, original, info, project, run=None) -> None:
        self._play(False)
        if self.video:
            self.video.stop()
        self.dismissed = set(info.pop("dismissed", []))
        last = info.pop("frame", 0)
        self.doc, self.video, self.original, self.info, self.project_path, self.run = doc, reader, original, info, project, run
        self.sel = self.partner = -1
        self.range_in = None
        self._seen_version = -1
        self._applied_version = doc.version
        c, t = self.canvas, self.timeline
        c.doc = t.doc = doc
        c.body_len = doc.body_length()
        c.image, c._fitted = None, False
        t.n, t.fps, t.range, t.ppf = reader.n, reader.fps, None, 0.0
        t._runs.clear()
        self.frame_box.setRange(0, reader.n - 1)
        reader.ready.connect(self._frame_ready)
        reader.start()
        self.title.setText(run.run.name if run else Path(project).name.removesuffix(formats.PROJECT_SUFFIX))
        self.stream_box.setVisible(run is not None)
        self.apply_button.setVisible(run is not None)
        self.change_act.setVisible(run is None)
        self.source_row.setVisible(bool(run and run.candidates))
        self.source_box.clear()
        if run:
            for name in run.candidates:
                self.source_box.addItem(runs.engine_name(name), name)
            self.source_box.setCurrentIndex(self.source_box.findData(run.chosen))
        self.changed()
        self._refresh_issues()
        self.go(last)
        self.canvas.setFocus()

    def change_video(self) -> None:
        if self.doc and not self.run:
            v, _ = QFileDialog.getOpenFileName(self, say("choose_video"), str(Path(self.info["video"]).parent), f"{say('videos')} {VIDEOS}")
            if v:
                self._guard(lambda: self._swap_video(v))

    def _swap_video(self, path: str) -> None:
        new, old = VideoReader(path), self.video
        if (new.n, new.w, new.h) != (old.n, old.w, old.h) and not self._question(
                self, say("change_video"), say("size_differs", w=old.w, h=old.h, n=old.n, w2=new.w, h2=new.h, n2=new.n)):
            return new.release()
        self.video.stop()
        self.video, self.info["video"] = new, os.path.abspath(path)
        self.timeline.n, self.timeline.fps = new.n, new.fps
        self.frame_box.setRange(0, new.n - 1)
        new.ready.connect(self._frame_ready)
        new.start()
        self._saved_version = -1
        self.go(min(self.frame, new.n - 1))

    def _project_info(self) -> dict:
        return {**self.info, "dismissed": sorted(self.dismissed), "frame": self.frame}

    def save(self) -> bool:
        if not self.doc:
            return False
        try:
            Path(self.project_path).parent.mkdir(exist_ok=True)
            formats.save_project(self.project_path, self.doc, self._project_info())
        except OSError as e:
            QMessageBox.critical(self, say("failed"), explain(str(e), text.language))
            return False
        Path(self.project_path + ".autosave").unlink(missing_ok=True)
        self._saved_version = self._autosaved_version = self.doc.version
        self.say(say("saved_to", path=self.project_path))
        self._sync()
        return True

    def _autosave(self) -> None:
        if self.doc and self.doc.version not in (self._saved_version, self._autosaved_version):
            try:
                Path(self.project_path).parent.mkdir(exist_ok=True)
                formats.save_project(self.project_path + ".autosave", self.doc, self._project_info())
                self._autosaved_version = self.doc.version
            except OSError as e:
                self.say(say("autosave_failed", error=e))

    def apply_to_run(self) -> None:
        if not self.run or not self.save():
            return
        if self._guard(lambda: runs.apply(self.run, self.doc)):
            self._applied_version = self.doc.version
            self.say(say("applied"))
            self._sync()
            self.applied.emit(self.run.run, self.run.stream)

    def _use_result(self) -> None:
        name = self.source_box.currentData()
        if self.run and name:
            self.edit(lambda: self.doc.replace_all(self.run.result_of(name), runs.engine_name(name)))
            self.run.chosen = name
            self._refresh_issues()

    def export_dialog(self) -> None:
        if not self.doc:
            return
        d = QDialog(self, windowTitle=say("export"))
        v = QVBoxLayout(d)
        v.setSpacing(8)
        xlsx, csv, mot = QCheckBox(say("x_xlsx"), checked=True), QCheckBox(say("x_csv"), checked=True), QCheckBox(say("x_mot"))
        reviewed = sum(b - a + 1 for a, b in self.doc.reviewed)
        only, every = QRadioButton(say("x_only", n=reviewed)), QRadioButton(say("x_every"))
        g = QButtonGroup(d)
        for r in (only, every):
            g.addButton(r)
        only.setEnabled(reviewed > 0)
        (only if reviewed else every).setChecked(True)
        for w in (xlsx, csv, mot, QLabel(""), only, every):
            v.addWidget(w)
        b = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        b.button(QDialogButtonBox.StandardButton.Ok).setText(say("x_choose"))
        b.button(QDialogButtonBox.StandardButton.Cancel).setText(say("a_escape"))
        b.accepted.connect(d.accept)
        b.rejected.connect(d.reject)
        v.addWidget(b)
        if not d.exec():
            return
        folder = QFileDialog.getExistingDirectory(self, say("export"), str(Path(self.project_path).parent))
        if folder:
            self._guard(lambda: self.export(folder, xlsx.isChecked(), csv.isChecked(), mot.isChecked(), only.isChecked()))

    def export(self, folder: str, xlsx=True, csv=True, mot=False, reviewed_only=False) -> list[str]:
        stem = Path(self.project_path).name.removesuffix(formats.PROJECT_SUFFIX) + ("_gt" if reviewed_only else "_corrected")
        jobs = [(on, Path(folder) / (stem + ext), fn) for on, ext, fn in (
            (xlsx, ".xlsx", lambda p: formats.export_xlsx(p, self.doc, self.original, reviewed_only)),
            (csv, ".csv", lambda p: formats.export_csv(p, self.doc, reviewed_only)),
            (mot, "_mot.txt", lambda p: formats.export_mot(p, self.doc, reviewed_only)))]
        jobs = [(p, fn) for on, p, fn in jobs if on]
        old = [p.name for p, _ in jobs if p.exists()]
        if old and not self._question(self, say("export"), say("x_overwrite") + "\n" + "\n".join(old)):
            return []
        for p, fn in jobs:
            fn(str(p))
        self.say(say("x_done", names=", ".join(p.name for p, _ in jobs)))
        return [str(p) for p, _ in jobs]

    def _confirm_leave(self) -> bool:
        if not self.doc or self.doc.version == self._saved_version:
            return True
        B = QMessageBox.StandardButton
        a = QMessageBox.question(self, say("leave_title"), say("leave_ask"), B.Save | B.Discard | B.Cancel, B.Save)
        if a == B.Discard:
            Path(self.project_path + ".autosave").unlink(missing_ok=True)
        return self.save() if a == B.Save else a == B.Discard

    def shut(self) -> bool:
        """Called before the program or this page goes away. False: the user wants to stay."""
        if not self._confirm_leave():
            return False
        self.halt()
        return True

    def halt(self) -> None:
        self._play(False)
        self.autosave_timer.stop()
        self.issue_timer.stop()
        if self.video:
            self.video.stop()
            self.video = None

    # ------------------------------------------------------------ navigation

    def go(self, frame: int) -> None:
        if not self.video:
            return
        self.frame = int(np.clip(frame, 0, self.video.n - 1))
        img = self.video.request(self.frame)
        if img is not None:
            self.canvas.show_image(self.frame, img)
        self.timeline.set_frame(self.frame)
        self.frame_box.blockSignals(True)
        self.frame_box.setValue(self.frame)
        self.frame_box.blockSignals(False)
        self._status()

    def _frame_ready(self, frame: int, image) -> None:
        if self.sender() is self.video and (frame == self.frame or not self.play_timer.isActive()):
            self.canvas.show_image(frame, image)

    def toggle_play(self) -> None:
        self.stop_at = None
        self._play(not self.play_timer.isActive())

    def replay(self) -> None:
        """Watch the current issue: from a little before to a little after it."""
        i = self.current_issue()
        if i and self.video:
            around = max(15, int(self.video.play_fps * 1.5))
            start = min(i.frame, i.end) if i.kind == "DISAGREE" and i.end >= 0 else i.frame
            self.go(start - around)
            self.stop_at = i.frame + around
            self._play(True)

    def _play(self, on: bool) -> None:
        self.play_button.setText(say("a_pause" if on else "a_play"))
        if on and self.video:
            speed = float(self.speed_box.currentText()[:-1])
            self.play_timer.start(max(1, int(1000 / self.video.play_fps / speed)))
        else:
            self.play_timer.stop()

    def _tick(self) -> None:
        if self.frame >= self.video.n - 1 or (self.stop_at is not None and self.frame >= self.stop_at):
            self.stop_at = None
            return self._play(False)
        if self.canvas.frame == self.frame:            # wait for the decoder, never skip frames
            self.go(self.frame + 1)

    def pick(self, tid: int, partner: bool = False) -> None:
        if partner:
            self.partner = -1 if tid in (self.partner, self.sel) else tid
        else:
            self.sel = tid
            if tid in (-1, self.partner):
                self.partner = -1
        self._sync()

    # --------------------------------------------------------------- editing

    def edit(self, fn) -> bool:
        """Run one edit; explain it in the status line if it is not possible."""
        if not self.doc:
            return False
        if self.canvas.frame != self.frame or self.canvas.image is None:
            self.say(say("loading"))          # never edit a frame the user is not seeing
            return False
        try:
            fn()
        except EditError as e:
            self.say(str(e))
            return False
        self.changed()
        if self.doc.log:
            self.say(self.doc.log[-1]["edit"])
        return True

    def changed(self) -> None:
        for name in ("sel", "partner"):
            if getattr(self, name) not in self.doc.tracks:
                setattr(self, name, -1)
        if self.doc.version != self._seen_version:
            self._seen_version = self.doc.version
            self.canvas._hover = None
            self._order_tracks()
            self.issue_timer.start()
        self._sync()

    def _need(self) -> int:
        if self.sel < 0:
            raise EditError(say("need_a"))
        return self.sel

    def _pair(self) -> tuple[int, int]:
        if self.sel < 0 or self.partner < 0:
            raise EditError(say("need_pair"))
        return self.sel, self.partner

    def _cut(self, frame: int) -> None:
        self.partner = self.doc.cut(self._need(), frame)       # new half becomes B, so M undoes the idea

    def merge(self) -> None:
        def run():
            a, b = self._pair()
            try:
                self.doc.merge(a, b)
            except MergeConflict as e:
                box = QMessageBox(QMessageBox.Icon.Question, say("merge_title"),
                                  say("merge_ask", a=a, b=b, n=len(e.frames), f=e.frames[0], l=e.frames[-1]), parent=self)
                ka = box.addButton(say("merge_use", t=a), QMessageBox.ButtonRole.AcceptRole)
                kb = box.addButton(say("merge_use", t=b), QMessageBox.ButtonRole.AcceptRole)
                box.addButton(say("a_escape"), QMessageBox.ButtonRole.RejectRole)
                box.exec()
                if box.clickedButton() not in (ka, kb):
                    raise EditError(say("merge_cancelled")) from None
                self.doc.merge(a, b, prefer=a if box.clickedButton() is ka else b)
        self.edit(run)

    def fill_gaps(self) -> None:
        def run():
            if not self.doc.interpolate(self._need(), AUTOFILL):
                raise EditError(say("no_gap", n=AUTOFILL))
        self.edit(run)

    def _box_drawn(self, rect) -> None:
        def run():
            if self.sel < 0:
                self.sel = self.doc.add_track(self.canvas.frame, rect)
            else:
                self.doc.set_box(self.sel, self.canvas.frame, rect, autofill=AUTOFILL)
        self.edit(run)

    def _delete_box(self) -> None:
        if self.canvas.mode == ARENA:
            self.canvas.remove_hovered_arena()
        else:
            self.edit(lambda: self.doc.delete_range(self._need(), self.canvas.frame, self.canvas.frame))

    def _delete_range(self) -> None:
        def run():
            if not self.timeline.range:
                raise EditError(say("need_range"))
            self.doc.delete_range(self._need(), *self.timeline.range)
        self.edit(run)

    def renumber(self) -> None:
        if self.sel >= 0:
            new, ok = QInputDialog.getInt(self, say("a_renumber"), say("renumber_ask", t=self.sel), self.sel, 1)
            if ok and new != self.sel and self.edit(lambda: self.doc.renumber(self.sel, new)):
                self.pick(new)

    def _undo(self, back: bool) -> None:
        if self.doc and (self.doc.undo() if back else self.doc.redo()):
            self.changed()
            self.say(self.doc.log[-1]["edit"])

    def auto_fix(self) -> None:
        def run():
            self.last_fix = qc.auto_fix(self.doc)
        if self.edit(run):
            self.say(say("auto_done", **self.last_fix))

    def find_wells(self) -> None:
        if not self.doc or self.run:
            return
        wells = detect_wells(self.info["video"])
        # circles that do not contain the animals are not wells
        xy = np.concatenate([self.doc.centers(t)[1] for t in self.doc.tracks]) if self.doc.tracks else np.zeros((0, 2))
        inside = float((qc.assign_arena(xy, tuple(wells)) >= 0).mean()) if wells and len(xy) else 0.0
        if len(wells) >= 1 and inside >= 0.8:
            self.doc.set_arenas(wells)
            self.changed()
            self.say(say("wells_found", n=len(wells)))
        else:
            self.say(say("wells_none"))

    # ---------------------------------------------------------------- review

    def _range(self, start: bool) -> None:
        if not self.doc:
            return
        f = self.frame
        if start:
            self.range_in, self.timeline.range = f, (f, f)
        else:
            a = self.range_in if self.range_in is not None else f
            self.timeline.range = (min(a, f), max(a, f))
        self.timeline.viewport().update()
        self._status()

    def _review(self, on: bool) -> None:
        if self.doc:
            a, b = self.timeline.range or (self.frame, self.frame)
            if self.edit(lambda: self.doc.mark_reviewed(a, b, on)):
                self.timeline.range = self.range_in = None
                self._sync()

    def _refresh_issues(self) -> None:
        if not self.doc:
            return
        found = (self.run.disagreements(self.doc) if self.run else []) + qc.find_issues(self.doc, self.video.n, self.canvas.body_len)
        self.issues = [i for i in found if i.key not in self.dismissed]
        counts = {}
        for i in self.issues:
            counts[i.kind] = counts.get(i.kind, 0) + 1
        current = self.kind_box.currentData()
        self.kind_box.blockSignals(True)
        self.kind_box.clear()
        self.kind_box.addItem(say("all_issues", n=len(self.issues)) if self.issues else say("no_issues"), None)
        for k in qc.KINDS:
            if k in counts:
                self.kind_box.addItem(f"{say(k)}  ({counts[k]})", k)
        self.kind_box.setCurrentIndex(max(0, self.kind_box.findData(current)))
        self.kind_box.blockSignals(False)
        self._order_tracks()
        self._fill_issues()

    def _fill_issues(self) -> None:
        kind, open_now = self.kind_box.currentData(), self.current_issue()
        self.shown = [i for i in self.issues if kind is None or i.kind == kind]
        t = self.issue_table
        t.blockSignals(True)
        t.setUpdatesEnabled(False)
        t.setRowCount(len(self.shown))
        for r, i in enumerate(self.shown):
            ids = f"{i.tid}" + (f" / {i.other}" if i.other >= 0 else "")
            for c, text in enumerate((clock(i.frame / self.video.fps), say(i.kind), ids, i.detail)):
                item = QTableWidgetItem(text)
                if c == 1 and i.kind in ("DISAGREE", "ARENA_JUMP", "JUMP"):
                    item.setForeground(QColor("#b4452f"))
                if c == 3:
                    item.setToolTip(text)
                t.setItem(r, c, item)
        # Finding the issues again must not close the one the user is looking at.
        t.setCurrentCell(next((r for r, i in enumerate(self.shown) if open_now and i.key == open_now.key), -1), 0)
        t.setUpdatesEnabled(True)
        t.blockSignals(False)
        self.tabs.setTabText(0, say("to_check", n=len(self.issues)))
        self._sync()

    def current_issue(self) -> qc.Issue | None:
        r = self.issue_table.currentRow()
        return self.shown[r] if 0 <= r < len(self.shown) else None

    def _open_issue(self, row: int) -> None:
        if not 0 <= row < len(self.shown):
            return
        i = self.shown[row]
        self._play(False)
        self.sel, self.partner = i.tid, i.other
        self.go(i.frame)
        if i.origin:
            self.canvas.show_both(i.origin, (i.x, i.y))
        else:
            self.canvas.center_on(i.x, i.y)
        self.timeline.reveal(i.tid, i.other)
        self._sync()

    def _step_issue(self, d: int) -> None:
        if self.shown:
            r = self.issue_table.currentRow()
            r = int(np.clip(r + d, 0, len(self.shown) - 1)) if r >= 0 else 0
            self.issue_table.setCurrentCell(r, 0)
            self._open_issue(r)

    def _after_issue(self, row: int) -> None:
        """Re-scan now and land on whatever took the handled issue's place."""
        self.issue_timer.stop()
        self._refresh_issues()
        if self.shown:
            r = min(row, len(self.shown) - 1)
            self.issue_table.setCurrentCell(r, 0)
            self._open_issue(r)

    def apply_suggestion(self) -> None:
        if self.frame_box.hasFocus():              # Enter there means "go to this frame"
            self.frame_box.interpretText()
            return self.canvas.setFocus()
        i, row = self.current_issue(), self.issue_table.currentRow()
        if i and i.action and self.edit(lambda: qc.apply(self.doc, i)):
            text = self.doc.log[-1]["edit"]
            self._after_issue(row)
            self.say(text)

    def dismiss(self) -> None:
        i, row = self.current_issue(), self.issue_table.currentRow()
        if i:
            self.dismissed.add(i.key)
            self._saved_version = -1
            self._after_issue(row)

    # ---------------------------------------------------------------- panels

    def _order_tracks(self) -> None:
        """The list of tracks has the order of the timeline."""
        self.timeline.rebuild(self.issues)
        self._fill_tracks()

    def _next_order(self) -> None:
        t = self.timeline
        t.order = ORDERS[(ORDERS.index(t.order) + 1) % len(ORDERS)]
        self.order_button.setText(say("order", name=say("order_"+t.order)))
        self._order_tracks()
        if self.sel >= 0:
            t.reveal(self.sel, self.partner)
        else:
            t.verticalScrollBar().setValue(0)

    def _fill_tracks(self) -> None:
        t = self.track_table
        t.setUpdatesEnabled(False)
        t.setRowCount(len(self.timeline.rows))
        for r, (tid, arena) in enumerate(self.timeline.rows):
            fr, _ = self.doc.arrays(tid)
            for c, v in enumerate((tid, arena, fr[0], fr[-1], len(fr), fr[-1] - fr[0] + 1 - len(fr))):
                item = QTableWidgetItem(str(v))
                if c == 0:
                    item.setForeground(track_color(tid).darker(170))
                t.setItem(r, c, item)
        t.setCurrentCell(next((r for r, (tid, _) in enumerate(self.timeline.rows) if tid == self.sel), -1), 0)
        t.setUpdatesEnabled(True)
        self.tabs.setTabText(1, say("tracks", n=len(self.timeline.rows)))

    def _open_track(self, row: int, _=0) -> None:
        tid = self.timeline.rows[row][0]
        fr, _ = self.doc.arrays(tid)
        self.pick(tid)
        if not fr[0] <= self.frame <= fr[-1]:
            self.go(int(fr[0]))
        self.timeline.reveal(tid)

    def _track_menu(self, tid: int, frame: int, pos) -> None:
        """Right-click on a box, a path point or a lane: the edits, at that very frame."""
        self.pick(tid) if tid != self.partner else None
        d, m = self.doc, QMenu(self)
        m.addAction(say("m_title", t=tid, f=frame)).setEnabled(False)
        m.addSeparator()

        def add(text, fn):
            def run():
                self.go(frame)
                self.canvas.frame = self.frame           # the menu names the frame, no need to see it first
                self.edit(fn)
            m.addAction(text).triggered.connect(run)
        add(say("m_cut"), lambda: self._cut(frame))
        add(say("m_before"), lambda: d.trim_before(tid, frame))
        add(say("m_after"), lambda: d.trim_after(tid, frame))
        if frame in d.tracks[tid]:
            add(say("m_box"), lambda: d.delete_range(tid, frame, frame))
        near = sorted((float(np.hypot(b.cx - o.cx, b.cy - o.cy)), t) for t, b in d.at(frame).items()
                      for o in [d.at(frame).get(tid)] if o and t != tid)[:3]
        if near:
            m.addSeparator()
            for _, t in near:
                add(say("m_swap", t=t), lambda t=t: d.swap(tid, t, frame))
        m.addSeparator()
        add(say("m_track"), lambda: d.delete_track(tid))
        m.exec(pos)

    def _mode(self, mode: str) -> None:
        self.canvas.mode = mode
        self.canvas.setCursor(Qt.CursorShape.CrossCursor if mode == DRAW else Qt.CursorShape.ArrowCursor)
        self.draw_act.setChecked(mode == DRAW)
        self.arena_act.setChecked(mode == ARENA)
        self.canvas.update()

    def _escape(self) -> None:
        if self.canvas.mode != SELECT:
            self._mode(SELECT)
        elif self.timeline.range:
            self.timeline.range = self.range_in = None
            self._sync()
        else:
            self.pick(-1)

    def _toggle_path(self, on: bool) -> None:
        self.canvas.full_path = on
        self.canvas.update()

    def _labels(self, on: bool) -> None:
        self.canvas.show_labels = on
        self.canvas.update()

    def _center(self) -> None:
        b = self.doc.at(self.frame).get(self.sel) if self.doc else None
        if b:
            self.canvas.center_on(b.cx, b.cy, 2.0)

    def _sync(self) -> None:
        """Push selection and enabled state out to every view."""
        for v in (self.canvas, self.timeline):
            v.sel, v.partner = self.sel, self.partner
        self.canvas.update()
        self.timeline.viewport().update()
        has, a, b = self.doc is not None, self.sel >= 0, self.partner >= 0
        for x in self.doc_acts:
            x.setEnabled(has)
        for x in self.edit_acts:
            x.setEnabled(a)
        for x in self.pair_acts:
            x.setEnabled(a and b)
        if not has:
            for x in (self.stream_box, self.apply_button, self.source_row):
                x.hide()
        self.undo_act.setEnabled(has and self.doc.can_undo())
        self.redo_act.setEnabled(has and self.doc.can_redo())
        self.apply_button.setEnabled(has and self.doc.version != self._applied_version)
        i = self.current_issue()
        if i is None:
            self.fix_button.setText(say("suggest"))
        elif i.kind == "DISAGREE" and i.action:
            self.fix_button.setText(say("do_other", name=runs.engine_name(i.engine)) + "  (Enter)")
        else:
            self.fix_button.setText(say("do_"+i.action) + ("  (Enter)" if i.action else ""))
        self.ok_button.setText(say("keep" if i and i.kind == "DISAGREE" else "skip") + "  (D)")
        self.fix_button.setEnabled(bool(i and i.action))
        self.ok_button.setEnabled(i is not None)
        self.replay_button.setEnabled(i is not None)
        self._describe()
        self._status()

    def _describe(self) -> None:
        def line(tag, tid):
            fr, _ = self.doc.arrays(tid)
            miss = int(fr[-1] - fr[0] + 1 - len(fr))
            return (f"<b>{tag}</b>&nbsp; <span style='color:{track_color(tid).darker(170).name()}'><b>ID {tid}</b></span>&nbsp; "
                    + say("track_line", a=fr[0], b=fr[-1], n=len(fr)) + (say("missing", n=miss) if miss else ""))
        quiet = "<span style='color:#6c7f7a'>{}</span>"
        if not self.doc:
            text = ""
        elif self.sel < 0:
            text = quiet.format(say("pick_a"))
        else:
            text = line("A", self.sel) + "<br>" + (line("B", self.partner) if self.partner >= 0 else quiet.format(say("pick_b")))
        self.sel_label.setText(text)

    def _status(self) -> None:
        if not self.doc or not self.video:
            return self.where.setText("")
        here = self.doc.at(self.frame)
        fill = sum(b.src == INTERP for b in here.values())
        done = sum(b - a + 1 for a, b in self.doc.reviewed) / self.video.n
        r = self.timeline.range
        self.where.setText((say("status_range", a=r[0], b=r[1]) if r else "") + clock(self.frame / self.video.fps) + "    "
                           + say("status_here", n=len(here)) + (say("status_filled", n=fill) if fill else "") + say("status_reviewed", p=done)
                           + ("" if self.doc.version == self._saved_version else say("status_unsaved")))

    def say(self, text: str) -> None:
        self.message.setText(text)

    def _guard(self, fn) -> bool:
        """File problems belong in a dialog, not in a traceback nobody sees."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        problem = None
        try:
            fn()
        except (OSError, ValueError, KeyError, RuntimeError) as e:
            problem = e
        except Exception as e:                           # sqlite and spreadsheet errors have many types
            problem = f"{type(e).__name__}: {e}"
        finally:
            QApplication.restoreOverrideCursor()
        if problem is not None:
            QMessageBox.critical(self, say("failed"), explain(str(problem), text.language))
        return problem is None


class Brief(QLabel):
    """One line that ends with … where the room ends; the tool tip has all of it."""
    def __init__(self):
        super().__init__(objectName="muted")

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, _) -> None:
        shown = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width())
        self.setToolTip("" if shown == self.text() else self.text())
        self.style().drawItemText(QPainter(self), self.rect(), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                                  self.palette(), self.isEnabled(), shown, self.foregroundRole())


class Steady(QPushButton):
    """As wide as the longest of its texts: what stands beside it does not move when the text changes."""
    def __init__(self, texts: list[str]):
        super().__init__(texts[0])
        self.texts = texts

    def sizeHint(self) -> QSize:
        def wide(text):         # measured as the button itself does
            return self.fontMetrics().size(Qt.TextFlag.TextShowMnemonic, text).width()
        return super().sizeHint() + QSize(max(map(wide, self.texts)) - wide(self.text()), 0)


def clock(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, seconds), 60)
    hours, minutes = divmod(int(minutes), 60)
    return (f"{hours}:{minutes:02d}" if hours else f"{minutes}") + f":{rest:04.1f}"
