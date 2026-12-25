"""The tracker without a model: one animal per cell in front of a fixed camera."""
import json
import sqlite3

import cv2
import numpy as np
from openpyxl import load_workbook
import pytest
from PyQt6.QtWidgets import QApplication

from helpers import LocalWorker, plate
from uvc_lab import sources
from uvc_lab.analysis import AnalysisJob
from uvc_lab.config import AnalysisConfig, AppConfig, geometry_override
from uvc_lab.editor import runs
from uvc_lab.geometry import GeometryProcessor
from uvc_lab.single import SingleObjectFinder
from uvc_lab.vendor import fishtrack

W, H, FRAMES = 400, 200, 60


def place(f, cell):
    """The left animal swims in a circle; the right one crosses its cell and leaves for ten images."""
    if cell == 0:
        return 100+50*np.cos(f/8), 100+50*np.sin(f/8), f/8+np.pi/2
    return None if 30 <= f < 40 else (240+2*f, 60+f, np.arctan2(1, 2))


def picture(f):
    rng = np.random.default_rng(f)
    image = np.full((H, W, 3), 185, np.uint8)
    cv2.circle(image, (330, 170), 9, (60, 60, 60), -1)      # a stain that never moves
    for cell in (0, 1):
        at = place(f, cell)
        if at:
            x, y, angle = at
            for k in range(10):
                cv2.circle(image, (round(x-(k-3)*2.6*np.cos(angle)), round(y-(k-3)*2.6*np.sin(angle))), max(1, round(5-.4*k)), (40, 45, 55), -1, cv2.LINE_AA)
    return np.clip(image+rng.normal(0, 2.5, image.shape), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def movie(tmp_path_factory):
    path = tmp_path_factory.mktemp("single")/"two cells.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25., (W, H))
    for f in range(FRAMES):
        writer.write(picture(f))
    writer.release()
    return path


def config(folder):
    cfg = AppConfig(language="en")
    cfg.storage.directory, cfg.capture.min_free_gb = str(folder), 0
    cfg.geometry.rois, cfg.analysis.tracker = plate(), "single"
    return cfg


def forbidden(*_):
    raise AssertionError("No model may be loaded")


def test_same_result_as_the_original_program():
    """With a given size the positions are those of FishTrack itself."""
    images = [picture(f)[:, :200] for f in range(FRAMES)]
    background = np.median(np.stack([images[i] for i in np.linspace(0, FRAMES-1, 25, dtype=int)]), axis=0).astype(np.uint8)
    settings = fishtrack.Settings(diameter=14)
    settings.check(200, H)
    original = fishtrack.Tracker(settings, background, 25.)
    expected = [original.update(image) for image in images]
    finder = SingleObjectFinder(AnalysisConfig(tracker="single", single_diameter_px=14))
    for i in finder.samples(FRAMES, images[0].nbytes):
        finder.learn("a", images[i])
    finder.ready(25.)
    for image, known in zip(images, expected):
        d, = finder.find("a", image)
        assert np.allclose([d["single"]["x_px"], d["single"]["y_px"]], known.center) and d["area_px2"] == known.area


@pytest.mark.parametrize("length", [8, 40, 90, 120])
def test_the_size_is_found_by_itself(length):
    def image(f):
        out = np.full((260, 300, 3), 190, np.uint8)
        t = f*min(1, length/40)
        x, y = 150+(150-length*.6)*np.cos(t/9), 130+(130-length*.5)*np.sin(t/7)
        cv2.ellipse(out, (round(x), round(y)), (length//2, max(2, length//6)), f*6., 0, 360, (50, 50, 60), -1, cv2.LINE_AA)
        return out
    finder = SingleObjectFinder(AnalysisConfig(tracker="single"))
    for i in finder.samples(90, 260*300*3):
        finder.learn("a", image(i))
    finder.ready(25.)
    found = [finder.find("a", image(f)) for f in range(90)]
    assert sum(map(len, found)) >= 88 and finder.report("a")["images"] == 90
    assert finder.report("a")["size_px"] == pytest.approx(np.sqrt(length*max(4, length//6*2)), rel=.35, abs=4)


def test_analysis_report_and_correction(movie, tmp_path):
    cfg = config(tmp_path/"runs")
    run = AnalysisJob(cfg, movie, pipeline_factory=forbidden).run()
    manifest = sources.manifest_of(run)
    assert manifest["state"] == "completed" and manifest["summary"]["areas"] == {"planned": 2, "finished": 2} and sources.unfinished(manifest) is None
    tracking = manifest["summary"]["tracking"]
    left, right = sorted(tracking)
    assert tracking[left]["lost"] == 0 and 8 <= tracking[right]["lost"] <= 12 and tracking[right]["found_again"] == 1
    assert json.loads((run/"models.json").read_text(encoding="utf-8"))[0]["algorithm"] == "FishTrack"
    with sqlite3.connect(run/"records.sqlite") as db:
        for cell, stream in enumerate((left, right)):
            rows = db.execute("SELECT detections,tracks FROM frames WHERE stream=? ORDER BY timestamp", (stream,)).fetchall()
            assert len(rows) == FRAMES
            for f, (ds, tracks) in enumerate(rows):
                ds, tracks, at = json.loads(ds), json.loads(tracks), place(f, cell)
                if at is None:
                    continue
                if ds:
                    assert [t["id"] for t in tracks] == [1] == [d["track_id"] for d in ds]
                    assert np.hypot(ds[0]["single"]["x_px"]+200*cell-at[0], ds[0]["single"]["y_px"]-at[1]) < 9
    sheet = load_workbook(run/"report.xlsx", read_only=True)["SingleObject"]
    rows = list(sheet.iter_rows(values_only=True))
    assert rows[0][:6] == ("stream", "frame", "time_s", "status", "x_px", "y_px") and len(rows) == 1+2*FRAMES
    assert sum(r[3] == "lost" for r in rows if r[0] == right) == tracking[right]["lost"] and rows[3][2] == pytest.approx(.04, abs=.001)
    # Step 05 opens it like any other result.
    opened, reader = runs.load(run, right)
    reader.stop()
    assert list(opened.doc.tracks) == [1] and len(opened.doc.tracks[1]) == FRAMES-tracking[right]["lost"]


def test_a_recording_of_the_whole_view_gives_the_same_cells(tmp_path):
    """Whole images are divided by the analysis exactly as the recording would have done it."""
    from uvc_lab.acquisition import CaptureSession
    from uvc_lab.config import CameraConfig, ROI
    streams = {}
    for divided in ("whole", "cells"):
        cfg = AppConfig()
        cfg.storage.directory, cfg.capture.min_free_gb = str(tmp_path/divided), 0
        cfg.cameras = [CameraConfig(id=f"demo-{i}", source=f"demo-{i}", width=640, height=480, warmup_s=0) for i in (1, 2)]
        cfg.geometry.rois = [ROI("plate", [.1, .1, .8, .8], "rectangle", 2, 2)]
        cfg.geometry.per_camera = {"demo-2": {"rois": [{"name": "dish", "rect": [.2, .2, .5, .5], "shape": "ellipse", "rows": 1, "cols": 1}]}}
        cfg.capture.divided, cfg.capture.interval_s, cfg.capture.duration_s = divided, .1, .5
        run = CaptureSession(cfg, lambda *_: None, lambda *_: None).run()
        source = sources.inspect(run)
        assert source.whole == (divided == "whole") and (sorted(source.streams) == ["demo-1/fixed", "demo-2/fixed"]) == source.whole
        cfg.analysis.tracker = "single"
        result = AnalysisJob(cfg, run, pipeline_factory=forbidden).run()
        with sqlite3.connect(result/"records.sqlite") as db:
            streams[divided] = {s: json.loads(m)["tile_size"] for s, m in db.execute("SELECT stream,metadata FROM frames")}
        image = source.read(1, "demo-2/fixed" if source.whole else "demo-2/fixed/dish")
        g = geometry_override(cfg.geometry, cfg.geometry.per_camera["demo-2"])
        streams[divided+" size"] = (GeometryProcessor(g).apply(image)[0][0].image if source.whole else image).shape
    assert streams["whole"] == streams["cells"] and len(streams["whole"]) == 5 and streams["whole size"] == streams["cells size"]


def test_too_few_images(tmp_path, movie):
    cfg = config(tmp_path)
    finder = SingleObjectFinder(cfg.analysis)
    with pytest.raises(ValueError, match="At least 3 images"):
        finder.samples(2, 1000)


def test_in_the_window(movie, tmp_path):
    from uvc_lab.ui import ANALYSIS, REVIEW, MainWindow
    app = QApplication.instance() or QApplication([])
    window = MainWindow(config(tmp_path/"runs"))
    window.worker, errors = LocalWorker(), []
    window.show_error = lambda text, details="": errors.append(text)
    window.show()

    def finish():
        while window.task is not None:
            app.processEvents()
        app.processEvents()
    window.nav.setCurrentRow(ANALYSIS)
    window.tracker_control.setCurrentIndex(window.tracker_control.findData("hybrid"))
    assert window.ai_settings.isVisible() and not window.try_button.isVisible()
    window.tracker_control.setCurrentIndex(window.tracker_control.findData("single"))
    assert not window.ai_settings.isVisible() and window.try_button.isVisible() and "no model" in window.tracker_note.text()
    window.open_paths([movie])
    window.set_grid(1, 2)
    assert "2 cells" in window.division_note.text()
    window.try_button.click()
    finish()
    assert not errors and len(window.canvas.objects) == 2 and window.animals_edit.text() == "" and "sampled cells" in window.tracker_note.text()
    window.primary.click()
    finish()
    assert not errors and window.nav.currentRow() == REVIEW and "Single object" in window.review_summary.text() and "no object on" in window.review_summary.text()
    window.primary.click()
    assert list(window.editor.doc.tracks) == [1]
    window.editor._saved_version = window.editor.doc.version
    assert window.close()
