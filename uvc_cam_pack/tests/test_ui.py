"""The window as a user meets it: every way to start, and work done on the image."""
from dataclasses import asdict
import json
import re
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt, QTimer, QUrl
from PyQt6.QtGui import QDragEnterEvent, QDropEvent, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QFileDialog, QLabel, QMessageBox, QPushButton, QToolButton

from helpers import DotPipeline, LocalWorker, analyse, picture, plate, plate_video
from uvc_lab import devices, models, sources, training, ui, updates
from uvc_lab.canvas import AREA, OBJECT, SCALE, SELECT, ALIGN
from uvc_lab.config import AppConfig, GeometryConfig, ROI
from uvc_lab.i18n import TEXT
from uvc_lab.ui import ANALYSIS, AREAS, CAMERA, EDITOR, HARDWARE, PLAN, REVIEW, TRAINING, MainWindow
from uvc_lab.widgets import Fold

REAL_EXEC = QMessageBox.exec


@pytest.fixture
def make(app, tmp_path, monkeypatch):
    """Windows that write into the test folder; a dialog nobody expects is an error."""
    windows = []

    def no_dialog(*args, **kwargs):
        raise AssertionError(f"Unexpected dialog: {args[1:]}")
    for name in ("question", "critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, name, no_dialog)
    monkeypatch.setattr(QMessageBox, "exec", lambda box: no_dialog(box, box.text()))
    for name in ("getOpenFileName", "getExistingDirectory", "getSaveFileName"):
        monkeypatch.setattr(QFileDialog, name, no_dialog)
    monkeypatch.setattr(training, "home", lambda: tmp_path/"training")

    def create(config=None, language="en"):
        config = config or AppConfig(language=language)
        config.capture.min_free_gb = 0
        if config.storage.directory == AppConfig().storage.directory:
            config.storage.directory = str(tmp_path/"runs")
        window = MainWindow(config)
        window.worker = LocalWorker()
        window.errors = []
        window.show_error = lambda text, details="": window.errors.append(text)
        window.show()
        app.processEvents()
        windows.append(window)
        return window
    yield create
    for window in windows:
        window.editor._saved_version = window.editor.doc.version if window.editor.doc else -1
        assert window.close()
        window.deleteLater()
    app.processEvents()


def finish(window, seconds=30):
    deadline = time.monotonic()+seconds
    while window.task is not None and time.monotonic() < deadline:
        QTest.qWait(20)
    assert window.task is None
    QTest.qWait(20)


def drag(canvas, start, end):
    """Mouse drag between two points given in image pixels."""
    a, b = (canvas.to_screen(*p).toPoint() for p in (start, end))
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=a)
    QTest.mouseMove(canvas, (a+b)/2)
    QTest.mouseMove(canvas, b)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=b)


def click(canvas, x, y):
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=canvas.to_screen(x, y).toPoint())


@pytest.fixture
def video(tmp_path):
    return plate_video(tmp_path/"plate.mp4")


# ------------------------------------------------------------------- basics

def test_translations_cover_all_product_strings():
    for key, variants in TEXT.items():
        assert len(variants) == 3
        assert all(text.strip() and "&" not in text for text in variants), key
        names = [sorted(set(__import__("re").findall(r"{(\w+)", text))) for text in variants]
        assert names[0] == names[1] == names[2], key


@pytest.mark.parametrize("language", ["zh_TW", "en", "ja"])
def test_every_step_opens_empty_and_configuration_is_roundtrippable(make, language):
    window = make(language=language)
    assert window.welcome.isVisible()
    for index in range(8):
        window.nav.setCurrentRow(index)
        QApplication.processEvents()
        assert window.center.currentIndex() == {EDITOR: 1, TRAINING: 2}.get(index, 0)
    assert window.collect().language == language
    assert window.canvas.image is None and not window.errors


def test_settings_survive_saving_loading_and_language_change(make, tmp_path):
    from uvc_lab.tracking import StreamTracker
    window = make()
    assert window.gating_control.value() == 100
    window.gating_control.setValue(250)
    window.animals_edit.setText("3, r01_c02=5; r02_c03 = 0")
    window.collect().save(tmp_path/"settings.json")
    window.open_paths([tmp_path/"settings.json"])
    window.language.setCurrentIndex(2)
    a = window.collect().analysis
    assert window.gating_control.value() == 250 and StreamTracker(a).tracker.gating_threshold == 250
    assert (a.tracker, a.animals_per_roi, a.animals_by_roi) == ("hybrid", 3, {"r01_c02": 5, "r02_c03": 0})
    assert not window.errors


def test_camera_geometry_override_survives_load_and_language_change(make):
    cfg = AppConfig()
    cfg.geometry.per_camera["camera-0"] = asdict(GeometryConfig(rois=[ROI(rows=3, cols=4)], stabilize=True))
    window = make(cfg)
    assert window.geo.rois[0].rows == 3 and window.stabilize_control.isChecked() and window.per_camera_box.isChecked()
    assert window.collect().geometry.per_camera["camera-0"]["rois"][0]["cols"] == 4
    window.language.setCurrentIndex(1)
    assert window.collect().geometry.per_camera["camera-0"]["rois"][0]["cols"] == 4


# ------------------------------------------------------- number of animals and tracker

def test_number_of_animals_is_one_setting_for_all_trackers(make):
    from uvc_lab.tracking import make_tracker
    window = make()
    window.nav.setCurrentRow(ANALYSIS)
    listed = [window.tracker_control.itemData(i) for i in range(window.tracker_control.count())]
    assert listed[0] == window.tracker_control.currentData() == "hybrid" and "fixed" not in listed
    assert "UKF" in window.tracker_note.text()              # empty is allowed, and says what will happen
    window.collect()
    window.tracker_control.setCurrentIndex(listed.index("idtracker"))
    with pytest.raises(ValueError, match="number of animals"):
        window.collect()
    window.animals_edit.setText("3, r01_c02=5")
    window.tracker_control.setCurrentIndex(listed.index("ukf"))
    assert make_tracker(window.collect().analysis, "camera/plate_r01_c02").animals == 5
    for text in ["r01_c02", "r01_c02=x", "=3", "r01_c02=-1", "3, 4"]:
        window.animals_edit.setText(text)
        assert "r01_c02=5" in window.animals_note.text()
        with pytest.raises(ValueError, match="r01_c02=5"):
            window.collect()
    window.on_event(("fixed_number", {"streams": {"camera/plate": {}}, "unknown_rois": []}))
    assert not window.errors
    window.on_event(("fixed_number", {"streams": {"camera/plate": {}}, "unknown_rois": ["r01_c02"]}))
    assert len(window.errors) == 1 and "r01_c02" in window.errors[0]


def test_settings_of_version_0_3_with_fixed_number_open_as_hybrid(make):
    cfg = AppConfig()
    cfg.analysis.tracker, cfg.analysis.animals_per_roi, cfg.analysis.animals_by_roi = "fixed", 3, {"r01_c02": 0}
    window = make(cfg)
    assert window.tracker_control.currentData() == "hybrid" and window.animals_edit.text() == "3, r01_c02=0"


# --------------------------------------------------------------- starting from step 04

def test_analyse_a_dropped_video_check_and_correct_it(make, video, tmp_path, monkeypatch):
    window = make()
    window.open_paths([video])
    assert window.nav.currentRow() == ANALYSIS and window.source.count == 40 and window.canvas.size_px == (360, 200)
    assert "20 fps" in window.source_facts.text() and not window.interval_row.isVisible()
    window.find_wells()
    roi = window.geo.rois[0]
    assert (roi.rows, roi.cols) == (1, 2) and window.floating.isVisible()

    window.detect()
    finish(window)
    assert window.animals_edit.text() == "3" and len(window.canvas.objects) == 6 and window.canvas.tool == OBJECT
    target = max(range(6), key=lambda i: window.canvas.objects[i]["box"][0])
    x1, y1, x2, y2 = window.canvas.objects[target]["box"]
    click(window.canvas, (x1+x2)/2, (y1+y2)/2)
    assert window.canvas.chosen == target
    window.set_object_id(window.canvas.objects[target], 3)
    known = window.known_objects()
    assert known[0]["stream"] == "plate_r01_c02" and known[0]["id"] == 3 and known[0]["bbox"][0] < 180
    other = next(i for i, o in enumerate(window.canvas.objects) if o["roi"] == "plate_r01_c01")
    x1, y1, x2, y2 = window.canvas.objects[other]["box"]
    click(window.canvas, (x1+x2)/2, (y1+y2)/2)
    QTest.keyClick(window.canvas, Qt.Key.Key_Delete)
    assert window.animals_edit.text() == "3, r01_c01=2"
    drag(window.canvas, (x1, y1), (x2, y2))
    assert window.animals_edit.text() == "3" and len(window.canvas.objects) == 6

    frame = known[0]["frame"]
    window.start_analysis()
    finish(window)
    assert not window.errors and window.nav.currentRow() == REVIEW and window.review_run == window.last_run
    assert "plate_r01_c02" in window.review_summary.text()
    window.review_summary.linkActivated.emit(window.review_streams[1])
    assert window.review_stream == window.review_streams[1]
    with sqlite3.connect(window.last_run/"records.sqlite") as db:
        ds = json.loads(db.execute("SELECT detections FROM frames WHERE stream LIKE '%r01_c02' ORDER BY sequence LIMIT 1 OFFSET ?", (frame,)).fetchone()[0])
    assert next(d["track_id"] for d in ds if np.allclose(d["bbox"], known[0]["bbox"], atol=3)) == 3

    window.check_tracks()
    editor = window.editor
    assert window.nav.currentRow() == EDITOR and set(editor.doc.tracks) == {1, 2, 3} and not editor.apply_button.isEnabled()
    while editor.canvas.image is None:
        QTest.qWait(20)
    before = editor.doc.tracks[1][39]
    editor.doc.swap(1, 2, 20)
    editor.changed()
    assert editor.apply_button.isEnabled()
    editor.apply_to_run()
    finish(window)
    assert not window.errors and "video" in window.state.text().lower()
    with sqlite3.connect(window.last_run/"records.sqlite") as db:
        tracks = json.loads(db.execute("SELECT tracks FROM frames WHERE stream=? ORDER BY sequence DESC LIMIT 1", (editor.run.stream,)).fetchone()[0])
    assert next(t["bbox"] for t in tracks if t["id"] == 2) == pytest.approx(list(before[:4]))


def test_photo_interval_comes_from_the_files_and_is_never_zero(make, tmp_path):
    window = make()
    dated, same = tmp_path/"dated", tmp_path/"same"
    for folder, step in ((dated, 90), (same, 0)):
        folder.mkdir()
        for i in range(4):
            path = folder/f"img{i}.png"
            cv2.imwrite(str(path), picture(i))
            os.utime(path, (1.7e9+i*step,)*2)
    window.open_paths([dated])
    assert window.collect().analysis.sequence_interval_s == 90 and window.interval_row.isVisible()
    assert window.sequence_interval.number.value() == 1.5 and window.sequence_interval.unit.currentText() == "min"
    window.open_paths([same])
    assert window.collect().analysis.sequence_interval_s == 1 and "placeholder" in window.source_facts.text()
    window.sequence_interval.number.setValue(0)
    assert window.collect().analysis.sequence_interval_s > 0
    window.sequence_interval.number.setValue(30)
    assert window.source.interval_s == 30
    window.start_analysis()
    finish(window)
    with sqlite3.connect(window.last_run/"records.sqlite") as db:
        assert [r[0] for r in db.execute("SELECT timestamp FROM frames ORDER BY id")] == [0, 30, 60, 90]
    assert not window.errors


def test_stopping_and_failing_analyses_leave_the_program_usable(make, video, monkeypatch):
    window = make()
    window.open_paths([video])
    window.start_analysis()
    QTest.qWait(30)
    window.stop_job()
    finish(window)
    window.nav.setCurrentRow(ANALYSIS)
    assert window.primary.isEnabled() and window.canvas.image is not None

    def fail(*args, **kwargs):
        raise RuntimeError("Traceback (most recent call last):\n  File x\nRuntimeError: out of memory")
    monkeypatch.setattr(window.worker, "request", fail)
    window.start_analysis()
    finish(window)
    assert window.errors == ["RuntimeError: out of memory"] and window.primary.isEnabled()


# ------------------------------------------------------------- work on the image

def test_areas_are_drawn_divided_renamed_and_deleted_on_the_image(make, video):
    window = make()
    window.open_paths([video])
    window.nav.setCurrentRow(AREAS)
    c = window.canvas
    window.set_tool(AREA)
    drag(c, (10, 20), (170, 180))
    drag(c, (190, 20), (350, 180))
    assert [r.name for r in window.geo.rois] == ["plate", "plate2"] and window.roi_list.count() == 2
    assert window.geo.rois[0].rect == pytest.approx([10/360, .1, 160/360, .8], abs=.01)
    window.set_grid(2, 3)                                   # applies to the selected one
    assert [(r.rows, r.cols) for r in window.geo.rois] == [(1, 1), (2, 3)]
    drag(c, (350, 180), (330, 160))                         # its lower right handle
    assert window.geo.rois[1].rect[2] == pytest.approx(140/360, abs=.01)
    from PyQt6.QtWidgets import QLineEdit
    name = next(w for w in window.floating.findChildren(QLineEdit) if w.isVisible() and w.text() == "plate2")
    name.setText("control")
    name.editingFinished.emit()
    assert window.collect().geometry.rois[1].name == "control"
    QTest.keyClick(c, Qt.Key.Key_Delete)
    assert [r.name for r in window.geo.rois] == ["plate"]
    window.use_whole_image()
    window.set_grid(1, 2)
    assert window.collect().geometry.rois == plate()


def test_scale_and_straightening_are_set_on_the_image(make, video):
    window = make()
    window.open_paths([video])
    window.nav.setCurrentRow(AREAS)
    window.set_tool(SCALE)
    drag(window.canvas, (100, 100), (200, 100))
    next(b for b in window.floating.findChildren(ui.QPushButton) if b.isVisible() and b.text() == "Apply").click()     # 10 mm is proposed
    assert window.collect().analysis.pixel_size_um == pytest.approx(100, abs=1.5) and window.canvas.tool == SELECT
    window.set_tool(ALIGN)
    for x, y in ((40, 20), (320, 20), (340, 190), (20, 190)):
        click(window.canvas, x, y)
    assert len(window.collect().geometry.perspective) == 4
    window.set_tool(SELECT)
    assert window.canvas.size_px != (360, 200)              # the preview is straightened
    window.clear_alignment()
    assert window.collect().geometry.perspective == [] and window.canvas.size_px == (360, 200)


def test_counts_are_edited_per_cell(make, video):
    window = make()
    window.open_paths([video])
    window.set_grid(1, 2)
    window.set_counts({"plate_r01_c01": 4})
    window.set_counts({"plate_r01_c02": 0})
    assert window.animals_edit.text() == "r01_c01=4, r01_c02=0"
    window.animals_edit.setText("3")
    window.set_counts({"plate_r01_c02": 5})
    assert window.animals_edit.text() == "3, r01_c02=5" and window.count_in("plate_r01_c01") == 3
    window.set_counts({"plate_r01_c02": 3})
    assert window.animals_edit.text() == "3"
    window.use_whole_image()
    window.set_counts({"plate": 7})
    assert window.animals_edit.text() == "7"


def bar(window):
    """Texts and buttons on the bar over the image."""
    widgets = [w for w in window.floating.findChildren((QLabel, QPushButton)) if w.isVisibleTo(window.floating)] if window.floating.isVisible() else []
    return " | ".join(w.text() for w in widgets)


def press(window, text):
    next(b for b in window.floating.findChildren(QPushButton) if b.isVisibleTo(window.floating) and b.text() == text).click()


def test_detected_objects_are_drawn_and_can_be_visited(make, video):
    window = make()
    window.open_paths([video])
    window.set_grid(1, 2)
    window.set_position(17)
    window.detect()
    finish(window)
    assert window.position == 17 and len(window.canvas.objects) == 6 and window.canvas.show_objects     # stays on the frame in view
    before = window.canvas.grab().toImage()
    window.canvas.show_objects = False
    assert window.canvas.grab().toImage() != before         # they really are painted
    window.canvas.show_objects = True
    assert "6 found" in bar(window) and "/ 12" in bar(window)
    press(window, "Next")
    assert window.position > 17 and len(window.canvas.objects) == 6
    window.set_position(18)
    assert "Not checked yet" in bar(window) and not window.canvas.objects
    press(window, "Detect here")
    finish(window)
    assert window.position == 18 and len(window.canvas.objects) == 6 and "6 found" in bar(window)
    assert window.animals_edit.text() == "3"


def test_nothing_detected_is_said_clearly(make, video, monkeypatch):
    window = make()
    window.open_paths([video])
    monkeypatch.setattr(DotPipeline, "strength", .12)
    window.set_position(9)
    window.detect()
    finish(window)
    assert window.position == 9 and window.floating.property("alert") and window.state.text() == "No objects detected"
    assert "No objects detected" in bar(window) and "0.12" in bar(window)
    press(window, "Try again with 0.10")                    # the limit was the problem
    finish(window)
    assert window.confidence_control.value() == .1 and len(window.canvas.objects) == 6 and not window.floating.property("alert")
    monkeypatch.setattr(DotPipeline, "strength", .01)
    window.detect()
    finish(window)
    assert "Try again" not in bar(window) and "does not suit" in bar(window)        # the model is the problem
    press(window, "Mark them myself")
    assert window.canvas.tool == OBJECT and not window.floating.property("alert")
    window.detect()
    finish(window)
    assert window.floating.property("alert")
    window.open_paths([video])                              # the message was about the previous file
    assert not window.floating.property("alert")


def test_a_damaged_model_is_explained(make, video, monkeypatch):
    window = make()
    window.open_paths([video])

    def refuse(*args, **kwargs):
        raise RuntimeError('Traceback (most recent call last):\n    raise ValueError(f"Damaged model: {name}")\nValueError: Damaged model: fish.pt\n')
    monkeypatch.setattr(window.worker, "request", refuse)
    window.detect()
    finish(window)
    assert window.errors[-1].startswith("The model file is damaged: fish.pt contains")


def test_objects_marked_before_the_areas_are_counted_per_cell(make, video):
    window = make()
    window.open_paths([video])
    window.nav.setCurrentRow(ANALYSIS)
    window.set_tool(OBJECT)
    for x in (30, 70, 110, 250):                            # three in the left well, one in the right
        drag(window.canvas, (x, 90), (x+20, 110))
    assert window.animals_edit.text() == "4"
    window.find_wells()
    assert window.all_cells() == ["plate_r01_c01", "plate_r01_c02"]
    assert window.count_in("plate_r01_c01") == 3 and window.count_in("plate_r01_c02") == 1
    assert len(window.canvas.objects) == 4 and "counted again" in window.animals_note.text()
    window.set_grid(1, 1)
    assert window.animals_edit.text() == "4"
    window.set_grid(1, 2)
    window.canvas.areas[0].rect = [0, 0, .5, 1]             # the right animal is outside now
    window.areas_changed(window.canvas.areas)
    assert sum(not window.canvas.outside(o) for o in window.canvas.objects) == 3
    assert sum(window.count_in(cell) or 0 for cell in window.all_cells()) == 3
    # The same with objects from the model.
    window.use_whole_image()
    window.detect()
    finish(window)
    assert window.animals_edit.text() == "6"
    window.set_grid(1, 2)
    assert window.animals_edit.text() == "3"


def test_typed_numbers_are_kept_when_areas_change(make, video):
    window = make()
    window.open_paths([video])
    window.animals_edit.setFocus()
    QTest.keyClicks(window.animals_edit, "3")
    window.set_grid(1, 2)
    assert window.animals_edit.text() == "3" and "Every cell now uses 3" in window.animals_note.text()
    window.set_tool(OBJECT)
    drag(window.canvas, (30, 90), (50, 110))                # one animal gets an ID; that is not the number
    assert window.animals_edit.text() == "3"


def test_the_wheel_never_changes_a_setting(make, video):
    window = make()
    window.open_paths([video])
    for index in (CAMERA, AREAS, PLAN, ANALYSIS, HARDWARE, REVIEW, EDITOR):
        window.nav.setCurrentRow(index)
        page = window.editor if index == EDITOR else window.page_controls[index]
        for fold in page.findChildren(Fold):
            fold.button.setChecked(True)
        QApplication.processEvents()
        before = window.config.to_dict()
        controls = [w for w in page.findChildren((QComboBox, QAbstractSpinBox)) if w.isVisible()]
        assert controls or index == REVIEW
        for w in controls:
            value = w.currentIndex() if isinstance(w, QComboBox) else w.text()
            w.setFocus()
            middle = QPointF(w.rect().center())
            for steps in (-120, 120, 120):
                QApplication.sendEvent(w, QWheelEvent(middle, w.mapToGlobal(middle), QPoint(), QPoint(0, steps), Qt.MouseButton.NoButton,
                                                      Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
            assert value == (w.currentIndex() if isinstance(w, QComboBox) else w.text())
        assert window.config.to_dict() == before
    window.nav.setCurrentRow(ANALYSIS)                      # the page scrolls instead
    window.resize(1080, 640)
    QApplication.processEvents()
    area = window.pages.currentWidget()
    middle = QPointF(window.tracker_control.rect().center())
    QApplication.sendEvent(window.tracker_control, QWheelEvent(middle, window.tracker_control.mapToGlobal(middle), QPoint(), QPoint(0, -120),
                           Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
    assert area.verticalScrollBar().value() > 0


def test_cells_show_their_size(make, video):
    window = make()
    window.open_paths([video])
    window.set_grid(1, 2)
    c = window.canvas
    box = next(c.cells())[1]
    assert c.size_text(box) == "180 × 200 px"
    window.scale_control.setValue(50)
    assert c.size_text(box) == "180 × 200 px  ·  9 × 10 mm" and c.size_text(box, False) == "180 × 200 px"
    written = []
    original = c._chip
    c._chip = lambda p, at, text, color: written.append(text) or original(p, at, text, color)
    c.grab()
    assert "r01_c01" in written and "180 × 200 px  ·  9 × 10 mm" in written
    window.set_grid(8, 12)                                  # no room: the picture stays readable
    written.clear()
    c.grab()
    assert not any("px" in text for text in written)


@pytest.mark.skipif(os.name != "nt", reason="Uses the look of Windows")
@pytest.mark.parametrize("language", ["zh_TW", "en", "ja"])
def test_every_page_fits_its_panel_and_folds_can_be_closed(language, tmp_path):
    """Controls are wider in the real Windows look than in the simple one the other tests use."""
    code = """
import sys
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication
from uvc_lab.config import AppConfig
from uvc_lab.ui import MainWindow, EDITOR, TRAINING
from uvc_lab.widgets import Fold
app = QApplication([])
config = AppConfig(language=sys.argv[1])
window = MainWindow(config)
window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
window.show()
for i, page in enumerate(window.page_controls):
    window.nav.setCurrentRow(i)
    folds = page.findChildren(Fold)
    for fold in folds:
        fold.button.click()
        app.processEvents()
        assert not fold.content.isHidden()
        color = fold.button.palette().buttonText().color()
        assert color.lightness() < 128, (i+1, "the title of an open section cannot be read", color.name())
    app.processEvents()
    need, room = page.minimumSizeHint().width(), window.pages.parent().minimumWidth()-16
    assert i == EDITOR or need <= room, (i+1, need, room)
    for fold in folds:
        fold.button.click()
        assert fold.content.isHidden()
window.nav.setCurrentRow(TRAINING)
for i in range(4):
    window.trainer.tabs.setCurrentIndex(i)
    app.processEvents()
    assert window.trainer.minimumSizeHint().width() <= window.minimumWidth()-206, ("training", i, window.trainer.minimumSizeHint().width())
print("fits")
"""
    result = subprocess.run([sys.executable, "-B", "-c", code, language], capture_output=True, text=True, timeout=60, cwd=tmp_path,
                            env={**os.environ, "QT_QPA_PLATFORM": "windows", "PYTHONPATH": str(Path(ui.__file__).parents[1]), "PYTHONUTF8": "1", "UVC_LAB_DATA_DIR": str(tmp_path)})
    assert result.stdout.strip().endswith("fits"), result.stderr[-1500:]


# ------------------------------------------------------------- the other ways to start

def test_start_with_the_camera_then_record_then_analyse(make, tmp_path):
    cfg = AppConfig(language="en")
    cfg.cameras[0].source, cfg.cameras[0].width, cfg.cameras[0].height, cfg.cameras[0].warmup_s = "demo", 320, 240, 0
    cfg.capture.interval_s, cfg.capture.duration_s = .1, .35
    window = make(cfg)
    asked = []
    window.ask = lambda title, text, info, answers, **more: (asked.append((title, text)), ("record_cells", True))[1]
    window.primary.click()
    deadline = time.monotonic()+10
    while window.canvas.image is None and time.monotonic() < deadline:
        QTest.qWait(20)
    assert window.view == "camera" and not window.welcome.isVisible()
    window.nav.setCurrentRow(AREAS)
    window.set_tool(AREA)
    drag(window.canvas, (40, 40), (280, 200))               # areas can be set while the camera runs
    window.set_grid(1, 2)
    window.stop_job()
    finish(window)
    window.nav.setCurrentRow(PLAN)
    window.primary.click()
    finish(window)
    assert not window.errors and (window.last_run/"manifest.json").is_file() and "_recording_" in window.last_run.name
    assert asked == [("divide_title", "The image is divided into 2 cells. Will you track them later?")]
    assert window.config.capture.divided == "cells" and window.divided.currentData() == "cells"        # not asked again
    assert window.source.kind == "run" and len(window.source.streams) == 2 and window.cropped()
    window.nav.setCurrentRow(ANALYSIS)
    assert window.primary.isEnabled() and window.canvas.image is not None and not window.tools["area"].isEnabled()
    window.start_analysis()
    finish(window)
    assert not window.errors and window.nav.currentRow() == REVIEW


def wait_for(condition, seconds=15):
    deadline = time.monotonic()+seconds
    while not condition() and time.monotonic() < deadline:
        QTest.qWait(20)
    assert condition()


def test_the_simulated_plate(app):
    """Three fish of different colors in each of six wells that Find wells recognizes, at every resolution."""
    from uvc_lab.camera import DemoCamera, enumerate_modes
    from uvc_lab.config import CameraConfig
    from uvc_lab.editor.video import find_wells
    for mode in enumerate_modes(CameraConfig(source="demo-1"))[0]:
        camera = DemoCamera(CameraConfig(id="demo-1", source="demo-1", width=mode.width, height=mode.height, fps=mode.fps))
        image = camera.read()[1]
        small = cv2.resize(image, (960, round(960*mode.height/mode.width)))
        plate = ui.plate_of(find_wells([small]), small.shape[1], small.shape[0])
        assert (plate.rows, plate.cols) == (2, 3)
        colored = (np.ptp(image.astype(int), 2) > 25).astype(np.uint8)
        found = [(x, y) for _, _, _, _, area, x, y in np.column_stack([*cv2.connectedComponentsWithStats(colored)[2:]])[1:] if area > 30]
        wells = [int(np.argmin([np.hypot(x-cx, y-cy) for cx, cy in camera.centers])) for x, y in found]
        assert sorted(wells) == [w for w in range(6) for _ in range(3)]
    for seconds in np.arange(0, 600, .5):                   # they never touch and never leave their well
        heads = {}
        for well, _, spine in camera.animals(seconds):
            assert np.hypot(*(spine-camera.centers[well]).T).max() < .4*camera.pitch
            heads.setdefault(well, []).append(spine[0])
        assert all(np.hypot(*(a-b)) > .12*camera.pitch for h in heads.values() for i, a in enumerate(h) for b in h[:i])


@pytest.mark.parametrize("answer", ["record_whole", "record_cells"])
def test_the_whole_way_with_the_simulated_camera(make, monkeypatch, answer):
    """Only what a user can press: live view, wells, recording, counting, tracking and the check of the result."""
    monkeypatch.setattr(DotPipeline, "colored", True)
    whole = answer == "record_whole"
    window = make()
    replies = [None, answer]                                # the first time the user changes their mind
    window.ask = lambda title, text, info, answers, **more: (replies.pop(0), False)
    window.use_demo()
    wait_for(lambda: len(window.stream_frames) == 2)
    c = window.canvas
    assert window.primary.text() == TEXT["next_areas"][1]
    window.primary.click()
    assert window.nav.currentRow() == AREAS and window.primary.text() == TEXT["next_plan"][1]
    window.find_wells()
    assert [(r.rows, r.cols) for r in window.geo.rois] == [(2, 3)] and "6 wells" in window.state.text()
    box = next(c.cells())[1]                                # sizes are those of the camera, not of the reduced live image
    assert c.size_px == (960, 540) and "1280 × 720" in window.place.text()
    assert c.size_text(box) == f"{round(box[2]*4/3)-round(box[0]*4/3)} × {round(box[3]*4/3)-round(box[1]*4/3)} px"
    window.set_tool(SCALE)
    drag(c, (300, 300), (600, 300))
    press(window, "Apply")                                  # 10 mm on 300 shown pixels, which are 400 of the camera
    assert window.config.analysis.pixel_size_um == pytest.approx(25, abs=.2)
    window.primary.click()
    assert window.nav.currentRow() == PLAN and window.page_controls[PLAN].isEnabled() and window.primary.isEnabled()
    window.set_value("capture.interval_s", .2)
    window.set_value("capture.duration_s", 2.)
    window.primary.click()
    assert window.is_preview_job() and replies == [answer] and window.queued is None
    window.primary.click()                                  # the live view is still on
    wait_for(lambda: window.task is not None and not window.is_preview_job() and window.stream_frames)
    QTest.qWait(500)
    assert window.view == "camera" and all("/" not in name for name in window.stream_frames)
    assert len(c.areas) == 1 and c.show_areas and not c.enabled and c.size_px == (960, 540)       # whole image with the dividing lines
    window.select_stream("demo-2")
    assert window.stream_selector.currentText() == "demo-2" and c.size_px == (960, 540)
    finish(window)
    assert not window.errors and window.nav.currentRow() == ANALYSIS and window.config.capture.divided == "ask"
    assert list(window.source.streams) == ["demo-1/fixed", "demo-2/fixed"] if whole else len(window.source.streams) == 12
    if whole:                                               # the cells can still be changed here
        assert window.whole() and len(window.all_cells()) == 12 and "6 cells" in window.division_note.text() and "12 cells" in window.state.text()
        assert c.enabled and window.tools["grid"].isEnabled() and len(list(c.cells())) == 6 and c.size_px == (1280, 720)
        assert not list(window.last_run.rglob("*r01_c01*"))
        assert window.config.geometry.rois[0].cols == 3
    window.detect()
    finish(window)
    assert window.animals_edit.text() == "3" and len(c.objects) == (18 if whole else 3)
    if whole:
        window.select_stream("demo-2/fixed")
        assert len(c.objects) == 18 and {o["roi"][:6] for o in c.objects} == {"demo-2"}
    window.primary.click()
    finish(window, 60)
    assert not window.errors and window.nav.currentRow() == REVIEW and len(window.review_streams) == 12
    window.primary.click()
    assert window.nav.currentRow() == EDITOR and len(window.editor.doc.tracks) == 3
    window.nav.setCurrentRow(AREAS)                         # back for another recording: the camera image is still there
    assert window.view == "camera" and len(c.areas) == 1 and c.enabled and c.size_px == (960, 540)
    assert window.primary.text() == TEXT["next_plan"][1]


def test_a_recorded_video_with_fewer_frames_than_the_camera_can_be_used(make, monkeypatch):
    from uvc_lab.analysis import discover_sequences
    monkeypatch.setattr(DotPipeline, "colored", True)
    cfg = AppConfig(language="en")
    cfg.cameras[0].source, cfg.cameras[0].id, cfg.cameras[0].warmup_s = "demo-1", "demo-1", 0
    cfg.geometry.rois = [ROI("plate", [.112, .04, .776, .92], "rectangle", 2, 3)]
    cfg.capture.mode, cfg.capture.duration_s = "continuous", 1.5
    cfg.storage.raw, cfg.storage.processed, cfg.storage.video, cfg.storage.video_fps = False, False, True, 10
    cfg.capture.divided = "cells"
    window = make(cfg)
    window.nav.setCurrentRow(PLAN)
    window.primary.click()
    finish(window)
    assert not window.errors and window.nav.currentRow() == ANALYSIS
    saved = discover_sequences(window.last_run, 1.)         # the preview counts the same frames as the analysis
    with sqlite3.connect(window.last_run/"records.sqlite") as db:
        taken = db.execute("SELECT count(*) FROM frames WHERE stream='demo-1/fixed/plate_r01_c01'").fetchone()[0]
    assert window.source.count == len(saved[window.source.stream]) < taken
    window.detect()
    finish(window)
    assert not window.errors and window.animals_edit.text() == "3"
    window.primary.click()
    finish(window, 60)
    assert not window.errors and window.nav.currentRow() == REVIEW


def test_the_live_view_makes_room_for_other_work(make, video):
    window = make()
    window.use_demo()
    wait_for(lambda: window.stream_frames)
    window.open_paths([video])                              # opens once the camera is free
    wait_for(lambda: window.source is not None and window.task is None)
    assert window.nav.currentRow() == ANALYSIS and window.view == "source" and window.canvas.size_px == (360, 200)
    window.nav.setCurrentRow(AREAS)
    assert window.view == "source" and window.primary.text() == TEXT["next_plan"][1]
    window.nav.setCurrentRow(CAMERA)
    window.primary.click()
    wait_for(lambda: window.stream_frames and window.view == "camera")
    window.nav.setCurrentRow(ANALYSIS)
    wait_for(lambda: window.task is None and window.view == "source")
    assert window.page_controls[ANALYSIS].isEnabled() and window.primary.isEnabled()
    window.nav.setCurrentRow(CAMERA)
    window.primary.click()
    wait_for(lambda: window.task is not None)
    window.start_capture()                                  # closing right after Start must not begin a recording
    window.close()
    wait_for(lambda: window.task is None)
    QTest.qWait(100)
    assert window.task is None and window.last_run is None


def test_start_with_results(make, video, tmp_path, monkeypatch):
    run = analyse(video, tmp_path/"runs")
    window = make()
    window.nav.setCurrentRow(REVIEW)
    assert window.run_list.count() == 1 and not window.primary.isVisible() and window.welcome.isVisible()
    window.run_list.itemClicked.emit(window.run_list.item(0))
    assert window.review_run == run and len(window.review_rows) == 40 and window.primary.isVisible() and window.canvas.image is not None
    window.set_position(12)
    window.toggle_playback()
    QTest.qWait(250)
    assert window.position > 12
    window.toggle_playback()
    window.select_stream(window.review_streams[1])
    assert window.review_stream.endswith("r01_c02")
    window.update_overlay("boxes", False)
    window.redraw()
    finish(window)
    window.export_report()
    finish(window)
    assert not window.errors and (run/"report.xlsx").is_file()
    window.reanalyse()
    # The images it was made from and the areas that were used, so they can be changed.
    assert window.nav.currentRow() == ANALYSIS and window.source.path == video and [r.cols for r in window.geo.rois] == [2]
    window.detect()
    finish(window)
    assert window.animals_edit.text() == "3" and len(window.canvas.objects) == 6 and not window.errors
    window.start_analysis()
    finish(window)
    assert not window.errors and window.review_run != run


def test_two_bars_and_the_first_image_of_every_roi(make, video, tmp_path, monkeypatch):
    """While tracking, the window shows still images and how far everything is, never a film that seems to stop."""
    monkeypatch.setattr("uvc_lab.progress.EVERY", 0)
    window = make()
    window.set_source(video)
    window.geo.rois = plate()
    window.nav.setCurrentRow(ANALYSIS)
    card, seen, shown = window.running, [], []
    told, image = window.show_analysis, window.show_image

    def follow(data):
        told(data)
        seen.append((data["step"], card.step.text(), card.names[0].text(), card.bars[0].value(), card.bars[1].value(), card.isVisible(),
                     window.transport.isVisible(), window.tools[SELECT].isVisible(), window.progress.value()))
    window.show_analysis = follow
    window.show_image = lambda picture, name: (shown.append(name) if window.view == "tile" else None, image(picture, name))
    window.start_analysis()
    assert card.isVisible() and card.time.text() == "running for 0:00" and card.bars[0].maximum() == 0 and window.clock_timer.isActive()
    assert card.geometry().center().x() == pytest.approx(window.canvas.width()/2, abs=2) and card.geometry().center().y() == pytest.approx(window.canvas.height()/2, abs=2)
    finish(window)
    assert not window.errors and shown == ["video"]
    detect = [s for s in seen if s[0] == "detect"]
    assert len(detect) == 40 and detect[9][1:3] == ("Finding the animals  10 / 40", "2 ROIs at the same time (1–2 of 2)")
    assert {s[2] for s in seen} == {"2 ROIs at the same time (1–2 of 2)"}
    for column in (3, 4):
        values = [s[column] for s in seen]
        assert values == sorted(values) and values[0] < 100 and values[-1] == 1000
    assert all(s[5] and not s[6] and not s[7] and s[8] == s[4] for s in seen)
    assert seen[-1][0] == "report" and not card.isVisible() and not window.clock_timer.isActive()
    assert window.nav.currentRow() == REVIEW and window.transport.isVisible()


def test_the_card_while_nobody_knows_how_long_it_takes(make):
    window = make()
    window.running.show()
    data = {"current": 40, "total": 80, "stream": "a", "together": 1, "areas": 12, "finished": 5, "step": "identify", "step_current": 0, "step_total": 40,
            "part": .2, "whole": .45, "left_s": None, "rois_done": 0, "rois_total": 1}
    window.analysis_began = time.monotonic()-3725
    window.on_event(("analysis_progress", data))
    card = window.running
    assert card.bars[0].maximum() == 0 and card.shares[0].text() == "" and card.shares[1].text() == "45 %"
    assert card.names[0].text() == "This ROI (6 of 12)" and card.time.text() == "running for 1:02:05" and window.areas_done == (5, 12)
    window.on_event(("analysis_progress", {**data, "step": "detect", "left_s": 95.}))
    assert card.time.text() == "running for 1:02:05  ·  about 1:35 left" and card.bars[0].value() == 200 and "cell 6 of 12" in window.state.text()
    window.analysis_left = 95., time.monotonic()-200        # took longer than expected: better no time than a wrong one
    window.show_running_time()
    assert "left" not in card.time.text()


def test_path_pictures(make, video, tmp_path, monkeypatch):
    run = analyse(video, tmp_path/"runs")
    window = make()
    window.nav.setCurrentRow(REVIEW)
    window.run_list.itemClicked.emit(window.run_list.item(0))
    frame = window.canvas.size_px
    window.output_tabs.setCurrentIndex(1)
    wait_for(lambda: not window.path_drawing)
    assert window.outputs[1].isVisible() and not window.outputs[0].isVisible() and max(window.canvas.size_px) >= 1200 > max(frame)
    assert not window.seek.isVisible() and window.stream_selector.isVisible() and window.path_scale_note.isVisible()
    drawn = [window.canvas.image]

    def changed():
        wait_for(lambda: not window.path_drawing)
        drawn.append(window.canvas.image)
        assert drawn[-1] != drawn[-2]
    window.path_scale.setValue(12.5)
    changed()
    assert not window.path_scale_note.isVisible()
    window.path_background.setCurrentIndex(window.path_background.findData("black"))
    changed()
    window.path_color.setCurrentIndex(window.path_color.findData("fixed"))
    changed()
    QTest.keyClicks(window.path_title, "Plate 7")               # every key changes the picture; the last one counts
    changed()
    assert drawn[-1].height() > drawn[-2].height()
    window.path_bar.click()
    changed()
    assert not window.path_scale.isVisible()
    window.select_stream(window.review_streams[1])
    wait_for(lambda: not window.path_drawing)
    assert "plate_r01_c02" in window.place.text()

    wanted = tmp_path/"圖 1"                                    # without an ending
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(wanted), "PNG (*.png)"))
    window.path_save_button.click()
    finish(window)
    saved = sources.read_image(tmp_path/"圖 1.png")
    assert saved.shape[1::-1] == window.canvas.size_px and str(tmp_path/"圖 1.png") in window.state.text()
    (tmp_path/"album").mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path/"album"))
    window.path_which.setCurrentIndex(1)
    for number in (1, 2):                                       # the second time next to the first
        window.path_save_button.click()
        finish(window)
    assert [sorted(p.name for p in x.iterdir()) for x in sorted((tmp_path/"album").iterdir())] == [["plate_r01_c01.png", "plate_r01_c02.png"]]*2
    assert window.state.text().endswith("_paths_2")              # stays there: the picture on the screen is not drawn again
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: "")
    window.path_save_button.click()
    assert window.task is None and not window.errors

    window.output_tabs.setCurrentIndex(0)
    assert window.canvas.size_px == frame and window.seek.isVisible()
    window.output_tabs.setCurrentIndex(1)
    window.language.setCurrentIndex(window.language.findData("ja"))         # what was chosen stays
    assert window.path_title.text() == "Plate 7" and window.path_color.currentData() == "fixed" and window.path_background.currentData() == "black"
    wait_for(lambda: not window.path_drawing)
    assert window.review_run == run and not window.errors


def test_a_recording_has_no_paths_yet(make, video, tmp_path):
    from helpers import TestJob
    config = AppConfig()
    config.storage.directory, config.capture.min_free_gb = str(tmp_path/"runs"), 0
    recording = TestJob(config, video).run(infer=False)
    analysed = analyse(video, tmp_path/"runs")
    window = make()
    window.nav.setCurrentRow(REVIEW)
    window.set_review_run(analysed)
    window.output_tabs.setCurrentIndex(1)
    wait_for(lambda: not window.path_drawing)
    window.attempt(lambda: window.set_review_run(recording))
    assert window.output_tabs.currentIndex() == 0 and not window.output_tabs.isTabEnabled(1) and window.outputs[0].isVisible()
    window.set_review_run(analysed)
    assert window.output_tabs.isTabEnabled(1) and not window.errors


def test_long_trails_on_the_image(make, video, tmp_path):
    analyse(video, tmp_path/"runs")
    window = make()
    window.nav.setCurrentRow(REVIEW)
    window.run_list.itemClicked.emit(window.run_list.item(0))
    window.trail_length = 5
    with sqlite3.connect(window.review_run/"records.sqlite") as db:         # as if only five points had been recorded
        for row, text in db.execute("SELECT id,tracks FROM frames").fetchall():
            db.execute("UPDATE frames SET tracks=? WHERE id=?", (json.dumps([{**t, "trail": t["trail"][-5:]} for t in json.loads(text)]), row))
    window.set_position(30)
    assert window.overlay_boxes["trails"].isChecked()
    window.overlay_boxes["trails_long"].click()
    assert not window.overlay_boxes["trails"].isChecked() and not window.config.analysis.overlays["trails"]

    def lengths():
        return {len(t["trail_long"]) for t in window.review_record[2]}
    assert lengths() == {10}
    jumped = [t["trail_long"] for t in window.review_record[2]]
    window.set_position(20)
    for position in range(21, 31):
        window.next_frame()
    assert window.position == 30 and [t["trail_long"] for t in window.review_record[2]] == jumped       # played or jumped to: the same
    window.set_position(0)
    assert lengths() == {1}
    window.overlay_boxes["trails"].click()
    assert not window.overlay_boxes["trails_long"].isChecked() and not window.errors


def test_a_result_opened_first_hides_the_start_menu(make, video, tmp_path):
    analyse(video, tmp_path/"runs")
    window = make()
    window.nav.setCurrentRow(REVIEW)
    assert window.welcome.isVisible()
    window.run_list.itemClicked.emit(window.run_list.item(0))
    assert window.canvas.image is not None and not window.welcome.isVisible()


def test_deleting_a_result(make, video, tmp_path, monkeypatch):
    runs = [analyse(video, tmp_path/"runs"), analyse(video, tmp_path/"runs", tracker="ukf")]
    window, asked, bin_ = make(), [], []
    answers = [None, "delete_now", "delete_now", "delete_forever"]
    window.ask = lambda title, text, info, choices, **more: (asked.append((text, info, choices)), (answers.pop(0), False))[1]
    monkeypatch.setattr(ui, "trash", lambda folder: (bin_.append(folder), folder.rename(tmp_path/"bin"))[0] is None if not bin_ else False)
    window.nav.setCurrentRow(REVIEW)
    window.set_review_run(runs[0])
    window.check_tracks()                                   # the editor holds its video open
    assert window.editor.run.run == runs[0]
    window.nav.setCurrentRow(REVIEW)
    window.delete_button.click()
    assert runs[0].is_dir() and window.review_run == runs[0] and runs[0].name in asked[0][0] and "Recycle Bin" in asked[0][1]
    monkeypatch.setattr(ui, "trash", lambda folder: (bin_.append(folder), folder.rename(tmp_path/"bin"), True)[2])
    window.delete_button.click()
    assert not window.errors and bin_ == [runs[0]] and not runs[0].exists() and runs[1].is_dir() and not window.errors
    assert window.run_list.count() == 1 and window.review_run is None and window.editor.run is None and window.editor.doc is None
    assert not window.review_facts.isVisible() and window.canvas.image is None and window.welcome.isVisible()
    window.nav.setCurrentRow(EDITOR)                        # an empty editor still works
    window.nav.setCurrentRow(REVIEW)
    window.run_list.itemClicked.emit(window.run_list.item(0))
    monkeypatch.setattr(ui, "trash", lambda folder: False)              # a drive without a recycle bin asks again
    window.delete_button.click()
    assert asked[-1][2] == ["delete_forever"] and not runs[1].exists() and not window.errors and window.run_list.item(0).text() == TEXT["no_runs"][1]


def test_deleting_a_recording_that_was_analysed(make, tmp_path, monkeypatch):
    cfg = AppConfig(language="en")
    cfg.cameras[0].source, cfg.cameras[0].width, cfg.cameras[0].height, cfg.cameras[0].warmup_s = "demo", 320, 240, 0
    cfg.capture.interval_s, cfg.capture.duration_s = .1, .4
    window, asked = make(cfg), []
    window.nav.setCurrentRow(PLAN)
    window.primary.click()                                  # one area: nothing to ask
    finish(window)
    recording = window.last_run
    assert not window.errors and window.source.kind == "run" and window.cropped()
    window.start_analysis()
    finish(window)
    assert not window.errors and sources.made_from(recording, recording.parent) == [window.review_run]
    window.set_review_run(recording)
    window.ask = lambda title, text, info, choices, **more: (asked.append(info), ("delete_now", False))[1]
    monkeypatch.setattr(ui, "trash", lambda folder: (folder.rename(tmp_path/"bin"), True)[1])
    window.delete_button.click()
    assert asked[0].startswith("1 tracking results") and not recording.exists() and window.source is None and not window.errors


def test_stopping_the_tracking_explains_what_is_missing(make, video, tmp_path, monkeypatch):
    """The user looked into the folder of a stopped analysis and thought the recording had one area."""
    cfg = AppConfig(language="en")
    cfg.cameras[0].source, cfg.cameras[0].id, cfg.cameras[0].warmup_s = "demo-1", "demo-1", 0
    cfg.geometry.rois = [ROI("plate", [.112, .04, .776, .92], "rectangle", 2, 3)]
    cfg.capture.divided, cfg.capture.interval_s, cfg.capture.duration_s = "cells", .1, 1.5
    slow = DotPipeline.infer
    monkeypatch.setattr(DotPipeline, "colored", True)
    monkeypatch.setattr(DotPipeline, "infer", lambda self, image, mask=None: (time.sleep(.02), slow(self, image, mask))[1])
    window, asked, states = make(cfg), [], []
    answers = [None, "stop_now"]
    window.ask = lambda title, text, info, choices, **more: (asked.append(text), (answers.pop(0), False))[1]
    window.nav.setCurrentRow(PLAN)
    window.primary.click()
    finish(window)
    recording = window.last_run
    show = window.set_state
    window.set_state = lambda text: (states.append(text), show(text))
    window.primary.click()
    wait_for(lambda: window.areas_done and window.areas_done[0] >= 1)
    window.stop_button.click()                              # keep going
    assert window.job is not None and window.stop_button.isEnabled()
    window.stop_button.click()
    finish(window)
    assert re.fullmatch(r"[1-5] of 6 cells are done\.", asked[0]) and any("cell 1 of 6" in s for s in states) and not window.errors
    run = window.review_run
    done = sources.unfinished(sources.manifest_of(run))
    assert "_tracking_" in run.name and 1 <= done[0] < done[1] == 6 and "The recording is not affected" in window.review_summary.text()
    listed = [window.run_list.item(i).text() for i in range(window.run_list.count())]
    assert f"{done[0]} of 6 cells" in listed[0] and listed[1].endswith("recorded")
    window.reanalyse()
    assert window.source.path == recording and len(window.source.streams) == 6


def test_start_with_the_editor(make, video, tmp_path, monkeypatch):
    run = analyse(video, tmp_path/"runs")
    window = make()
    window.nav.setCurrentRow(EDITOR)
    assert window.editor.doc is None and window.editor.open_button.isEnabled()
    window.open_paths([run])
    assert window.editor.run.run == run and window.editor.stream_box.count() == 2
    table = tmp_path/"plate_tracks.csv"
    from uvc_lab.editor import formats
    formats.export_csv(str(table), window.editor.doc)
    window.open_paths([table])                              # finds the video with the same name
    editor = window.editor
    assert editor.run is None and set(editor.doc.tracks) == {1, 2, 3} and editor.video.n == 40 and not editor.apply_button.isVisible()
    editor.doc.delete_track(3)
    editor.changed()
    assert editor.save()
    window.nav.setCurrentRow(CAMERA)
    window.open_paths([Path(editor.project_path)])
    assert window.nav.currentRow() == EDITOR and set(window.editor.doc.tracks) == {1, 2}
    window.language.setCurrentIndex(0)                      # keeps the open project
    assert set(window.editor.doc.tracks) == {1, 2} and not window.errors


def test_editor_keys_do_not_reach_other_steps(make, video, tmp_path):
    window = make()
    window.open_paths([analyse(video, tmp_path/"runs")])
    assert window.nav.currentRow() == REVIEW
    window.check_tracks()
    editor = window.editor
    while editor.canvas.image is None:
        QTest.qWait(20)
    QTest.keyClick(editor.canvas, Qt.Key.Key_Right)
    assert editor.frame == 1
    window.nav.setCurrentRow(ANALYSIS)
    window.animals_edit.setFocus()
    QTest.keyClicks(window.animals_edit, "4, x")
    assert window.animals_edit.text().endswith("4, x") and editor.frame == 1


# --------------------------------------------------------------- dropping files anywhere

@pytest.mark.parametrize("step", range(8))
def test_files_can_be_dropped_on_any_step_and_field(make, video, tmp_path, step):
    window = make()
    window.nav.setCurrentRow(step)
    model = tmp_path/"fish.pt"
    model.write_bytes(b"x")
    target = {CAMERA: window.camera_selector, PLAN: window.output_edit, ANALYSIS: window.animals_edit, HARDWARE: window.log_view,
              EDITOR: window.editor.canvas, REVIEW: window.run_list}.get(step, window.canvas)
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(model))]+([] if step == EDITOR else [QUrl.fromLocalFile(str(video))]))
    where = QPointF(target.mapTo(window, QPoint(6, 6)))
    common = data, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    enter = QDragEnterEvent(where.toPoint(), Qt.DropAction.CopyAction, *common)
    QApplication.sendEvent(window.windowHandle(), enter)
    assert enter.isAccepted() and window.drop_note.text().count("\n") == (1 if step == EDITOR else 2)
    drop = QDropEvent(where, Qt.DropAction.CopyAction, *common, QEvent.Type.Drop)
    QApplication.sendEvent(window.windowHandle(), drop)
    QTest.qWait(30)
    assert drop.isAccepted() and window.drop_note.isHidden()
    assert window.collect().analysis.models[0].path == str(model) and not window.errors
    assert window.nav.currentRow() == (AREAS if step == AREAS else ANALYSIS)
    if step != EDITOR:
        assert window.source.path == video


def test_unknown_files_are_explained(make, tmp_path):
    window = make()
    path = tmp_path/"letter.docx"
    path.write_bytes(b"x")
    window.open_paths([path])
    assert len(window.errors) == 1 and "letter.docx" in window.errors[0]


# --------------------------------------------------------------- devices, models, updates

def test_device_menu_prefers_the_gpu_and_explains_missing_components(make, monkeypatch):
    listed = [devices.Device("cuda:0", "GPU0", "RTX 5090", 12.), devices.Device("intel:npu", "NPU0", "AI Boost", 0.), devices.Device("cpu", "CPU", "Core Ultra 7", 7.)]
    monkeypatch.setattr(devices, "list_devices", lambda refresh=False: listed)
    window = make()
    window.nav.setCurrentRow(ANALYSIS)

    def refresh():
        window.found_devices = []
        window.refresh_button.click()
        while not window.found_devices:
            QTest.qWait(10)
    refresh()
    assert [window.device_control.itemText(i) for i in range(3)] == ["GPU0 (RTX 5090)  12%", "NPU0 (AI Boost)  0%", "CPU (Core Ultra 7)  7%"]
    assert window.device_control.currentData() == "cuda:0"
    window.device_control.setCurrentIndex(2)
    window.device_chosen(2)
    refresh()
    assert window.collect().analysis.device == "cpu" and window.device_control.currentData() == "cpu"
    listed[0].usable, listed[0].needs = False, "components"
    asked = []
    monkeypatch.setattr(window, "install_components", lambda: asked.append(True))
    refresh()
    assert window.engine_button.isVisible() and "GPU0" in window.engine_note.text()
    window.device_chosen(0)
    assert asked and window.collect().analysis.device == "cpu"


def test_online_models_download_from_the_menu(make, monkeypatch, tmp_path):
    online = models.Model("fish.pt", size=45_000_000, sha256="0"*64, online=True)
    monkeypatch.setattr(models, "catalogue", lambda remote=(): [online])
    window = make()
    window.nav.setCurrentRow(ANALYSIS)
    window.fill_models()
    row = next(i for i in range(window.model_box.count()) if "45 MB" in window.model_box.itemText(i))

    def download(model, progress, stop):
        progress(1, 2)
        (tmp_path/model.name).write_bytes(b"x")
        return tmp_path/model.name
    monkeypatch.setattr(models, "download", download)
    window.model_box.setCurrentIndex(row)
    window.model_chosen(row)
    finish(window)
    a = window.collect().analysis.models[0]
    assert (a.path, a.task) == (str(tmp_path/"fish.pt"), "auto") and not window.errors


def test_update_button_appears_only_for_a_new_version(make, monkeypatch):
    window = make()
    from types import SimpleNamespace
    for found in (None, SimpleNamespace(version="9.9.9")):
        done = []
        monkeypatch.setattr(updates, "newest", lambda found=found: done.append(1) or found)
        window.check_updates(True)
        while not done or window.helpers:
            QTest.qWait(10)
        assert window.update_button.isVisible() == (found is not None)
    assert "9.9.9" in window.update_button.text()


@pytest.mark.parametrize("press", range(3))
def test_the_real_question_about_divided_areas(make, monkeypatch, press):
    """With the real dialog, which the other tests replace by an answer."""
    window = make()
    monkeypatch.setattr(QMessageBox, "exec", lambda box: REAL_EXEC(box))
    window.recorded_cells = lambda: 6
    window.config.capture.divided = "ask"
    seen = []

    def answer():
        box = QApplication.activeModalWidget()
        if box is None:                     # the question failed; an error here would end the whole test run
            return
        box.checkBox().setChecked(True)
        seen.append((box.text(), box.checkBox().text(), [b.text() for b in box.buttons()]))
        box.buttons()[press].click()
    QTimer.singleShot(100, answer)
    order = ["record_whole", "record_cells", "cancel"]
    result = MainWindow.choose_division(window, window.config)
    texts = seen[0][2]
    assert len(texts) == 3 and all(texts) and seen[0][1]
    clicked = next(key for key in order if window.t(key) == texts[press])
    assert result == (clicked != "cancel")
    assert window.config.capture.divided == {"record_whole": "whole", "record_cells": "cells", "cancel": "ask"}[clicked]


@pytest.mark.parametrize("language", ["zh_TW", "en", "ja"])
def test_no_tool_shrinks_to_dots_in_a_small_window(make, video, language):
    window = make(language=language)
    window.resize(1080, 640)
    window.open_paths([video])
    for step in (AREAS, ANALYSIS, EDITOR):
        window.nav.setCurrentRow(step)
        QTest.qWait(60)
        buttons = window.editor.bar.findChildren(QToolButton) if step == EDITOR else [*window.tools.values(), window.fit_button, window.open_button]
        for b in buttons:
            if b.isVisible():
                assert b.width() >= b.sizeHint().width(), (step, b.text())
                corner = b.mapTo(window, QPoint(b.width(), b.height()))
                assert corner.x() <= window.width() and not (step != EDITOR and corner.y() > window.canvas.mapTo(window, QPoint(0, 0)).y()), b.text()
        assert window.width() == 1080
