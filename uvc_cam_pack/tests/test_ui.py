"""The window as a user meets it: every way to start, and work done on the image."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sqlite3
import time

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt, QUrl
from PyQt6.QtGui import QDragEnterEvent, QDropEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from helpers import LocalWorker, analyse, picture, plate, plate_video
from uvc_lab import devices, models, sources, ui, updates
from uvc_lab.canvas import AREA, OBJECT, SCALE, SELECT, ALIGN
from uvc_lab.config import AppConfig, GeometryConfig, ROI
from uvc_lab.i18n import TEXT
from uvc_lab.ui import ANALYSIS, AREAS, CAMERA, EDITOR, HARDWARE, PLAN, REVIEW, MainWindow


@pytest.fixture
def make(app, tmp_path, monkeypatch):
    """Windows that write into the test folder; a dialog nobody expects is an error."""
    windows = []

    def no_dialog(*args, **kwargs):
        raise AssertionError(f"Unexpected dialog: {args[1:]}")
    for name in ("question", "critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, name, no_dialog)
    for name in ("getOpenFileName", "getExistingDirectory", "getSaveFileName"):
        monkeypatch.setattr(QFileDialog, name, no_dialog)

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
    for index in range(7):
        window.nav.setCurrentRow(index)
        QApplication.processEvents()
        assert window.center.currentIndex() == (index == EDITOR)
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


# ------------------------------------------------------------- the other ways to start

def test_start_with_the_camera_then_record_then_analyse(make, tmp_path):
    cfg = AppConfig(language="en")
    cfg.cameras[0].source, cfg.cameras[0].width, cfg.cameras[0].height, cfg.cameras[0].warmup_s = "demo", 320, 240, 0
    cfg.capture.interval_s, cfg.capture.duration_s = .1, .35
    window = make(cfg)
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
    assert not window.errors and (window.last_run/"manifest.json").is_file()
    assert window.source.kind == "run" and len(window.source.streams) == 2
    window.nav.setCurrentRow(ANALYSIS)
    assert window.primary.isEnabled() and window.canvas.image is not None and not window.tools["area"].isEnabled()
    window.start_analysis()
    finish(window)
    assert not window.errors and window.nav.currentRow() == REVIEW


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
    assert window.nav.currentRow() == ANALYSIS and window.source.kind == "run"
    window.detect()
    finish(window)
    assert window.animals_edit.text() == "3" and len(window.canvas.objects) == 3 and not window.errors
    window.start_analysis()
    finish(window)
    assert not window.errors and window.review_run != run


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

@pytest.mark.parametrize("step", range(7))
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
