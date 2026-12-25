"""Files, devices, models, updates and the separate analysis process."""
import hashlib
import io
import json
import os
import subprocess
import sys
import threading

import cv2
import numpy as np
import pytest

from helpers import analyse, picture, plate_video
from uvc_lab import devices, engine, models, sources, updates
from uvc_lab.config import AppConfig, ModelConfig, format_animals, parse_animals
from uvc_lab.editor.video import find_wells
from uvc_lab.worker import Worker


# -------------------------------------------------------------------- files

def test_every_kind_of_file_is_recognized(tmp_path):
    video = plate_video(tmp_path/"a.mp4", 8)
    run = analyse(video, tmp_path/"runs")
    photos = tmp_path/"photos"
    photos.mkdir()
    cv2.imwrite(str(photos/"1.jpg"), picture(0))
    AppConfig().save(tmp_path/"settings.json")
    for name in ("x.trackedit.json", "t.csv", "m.pt", "n.pdf", "other.json"):
        (tmp_path/name).write_text("{}")
    (tmp_path/"empty").mkdir()
    kinds = {video: "video", run: "run", run/"records.sqlite": "run", photos: "photos", photos/"1.jpg": "image", tmp_path/"settings.json": "settings",
             tmp_path/"x.trackedit.json": "project", tmp_path/"t.csv": "tracks", tmp_path/"m.pt": "model", tmp_path/"n.pdf": "unknown",
             tmp_path/"other.json": "unknown", tmp_path/"empty": "unknown", tmp_path/"missing": "unknown"}
    assert {p: sources.classify(p) for p in kinds} == kinds
    assert (sources.inspect(video).interval_s, sources.inspect(video).basis) == (.05, "video")
    recorded = sources.inspect(run)
    assert recorded.count == 8 and recorded.interval_s == pytest.approx(.05, abs=.002) and recorded.size == (180, 200)
    assert sources.recent_runs(tmp_path/"runs", 5) == [(run, "analysis")]


@pytest.mark.parametrize("names,times,expected", [
    ([f"frame_{1.7e9+30*i:.0f}.png" for i in range(4)], [5, 5, 5, 5], (30, "name")),
    ([f"{i}.png" for i in range(4)], [0, 600, 1200, 1800], (600, "file")),
    ([f"{i}.png" for i in range(4)], [0, 0, 0, 0], (1, "unknown")),
    ([f"{i}.png" for i in range(4)], [900, 600, 300, 0], (1, "unknown")),
    (["1.png"], [0], (1, "unknown"))])
def test_photo_interval(tmp_path, names, times, expected):
    for name, t in zip(names, times):
        cv2.imwrite(str(tmp_path/name), picture(0))
        os.utime(tmp_path/name, (1.7e9+t,)*2)
    found = sources.inspect(tmp_path)
    assert (found.interval_s, found.basis) == expected


@pytest.mark.parametrize("rows,cols", [(2, 3), (3, 4), (4, 6), (8, 12)])
def test_wells_of_common_plates_are_found_even_if_one_is_dark(rows, cols):
    rng = np.random.default_rng(2)
    image = np.full((900, 1300), 95, np.uint8)
    pitch = min(1200/cols, 860/rows)
    for r in range(rows):
        for c in range(cols):
            x, y = round(650+(c-(cols-1)/2)*pitch), round(450+(r-(rows-1)/2)*pitch)
            if (r, c) != (0, 1):
                cv2.circle(image, (x, y), int(pitch*.43), 200, -1)
                cv2.circle(image, (x, y), int(pitch*.43), 40, 3)
    wells = find_wells([np.clip(image+rng.normal(0, 5, image.shape), 0, 255).astype(np.uint8)])
    assert len(wells) == rows*cols and wells[1].cy == wells[0].cy
    from uvc_lab.ui import plate_of
    grid = plate_of(wells, 1300, 900)
    assert (grid.rows, grid.cols) == (rows, cols) and grid.rect[2]*1300/cols == pytest.approx(pitch, rel=.05)


def test_number_of_animals_text():
    assert parse_animals("") == (0, {}) and parse_animals("3") == (3, {})
    assert parse_animals("3，r01_c02＝5；\nr02_c03=0") == (3, {"r01_c02": 5, "r02_c03": 0})
    assert format_animals(3, {"r01_c02": 5}) == "3, r01_c02=5" and format_animals(0, {}) == ""


# ------------------------------------------------------------- devices, models, updates

def test_device_list_shows_load_and_what_is_missing(monkeypatch):
    monkeypatch.setattr(devices, "nvidia", lambda: [{"index": 0, "name": "RTX 5090", "load": 99.}])
    monkeypatch.setattr(devices, "abilities", lambda refresh=False: {"cuda": 0, "openvino": []})
    listed = devices.list_devices(True)
    assert listed[0].text() == "GPU0 (RTX 5090)  99%" and not listed[0].usable and listed[0].needs == "components"
    assert listed[-1].id == "cpu" and devices.preferred(listed).id == "cpu"
    monkeypatch.setattr(devices, "abilities", lambda refresh=False: {"cuda": 1, "openvino": []})
    assert devices.preferred(devices.list_devices(True)).id == "cuda:0"


class Response(io.BytesIO):
    headers = {}


def test_download_is_kept_only_with_the_right_checksum(monkeypatch, tmp_path):
    content = b"weights"*1000
    monkeypatch.setattr(models, "folder", lambda: tmp_path)
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: Response(content))
    good = models.Model("a.pt", size=len(content), sha256=hashlib.sha256(content).hexdigest(), online=True)
    assert models.download(good).read_bytes() == content
    with pytest.raises(RuntimeError, match="checksum"):
        models.download(models.Model("b.pt", sha256="0"*64))
    with pytest.raises(ValueError, match="checksum"):
        models.download(models.Model("c.pt"))
    stop = threading.Event()
    stop.set()
    with pytest.raises(engine.Cancelled):
        models.download(models.Model("d.pt", sha256="0"*64), stop=stop)
    assert [p.name for p in tmp_path.iterdir()] == ["a.pt"]
    assert [m.installed for m in models.catalogue([good]) if m.name == "a.pt"] == [True]


def test_only_newer_published_releases_of_this_program_count(monkeypatch):
    def release(tag, **more):
        return {"tag_name": tag, "draft": False, "prerelease": False, "html_url": "page", "body": "", "assets": [], **more}
    listed = [release("other-v99.0.0"), release("uvc-lab-v0.1.0"), release("zvision-lab-v98.0.0", draft=True), release("zvision-lab-v97.0.0", prerelease=True)]
    monkeypatch.setattr(updates, "fetch_json", lambda url, timeout: listed)
    assert updates.newest() is None
    listed += [release("zvision-lab-v50.2.0"), release("zvision-lab-v50.10.0", assets=[
        {"name": "zVision-Lab.exe", "browser_download_url": "https://x/z.exe", "size": 5, "digest": "sha256:ab"}])]
    found = updates.newest()
    assert (found.version, found.file, found.sha256) == ("50.10.0", "zVision-Lab.exe", "ab")


def test_source_update_never_overwrites_local_changes(monkeypatch, tmp_path):
    def git(where, *command):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(where), *command], check=True, capture_output=True)
    origin, copy = tmp_path/"origin", tmp_path/"copy"
    origin.mkdir()
    git(origin, "init")
    (origin/"a.txt").write_text("1")
    git(origin, "add", ".")
    git(origin, "commit", "-m", "1")
    subprocess.run(["git", "clone", str(origin), str(copy)], check=True, capture_output=True)
    (origin/"a.txt").write_text("2")
    git(origin, "commit", "-am", "2")
    monkeypatch.setattr(updates.sys, "executable", "git")          # stands in for the package installation
    (copy/"a.txt").write_text("mine")
    with pytest.raises(RuntimeError):
        updates.update_source(copy)
    assert (copy/"a.txt").read_text() == "mine"


# ------------------------------------------------------------------ analysis process

def test_analysis_process_answers_reports_errors_and_ends(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, "installed", lambda: False)
    worker = Worker()
    with pytest.raises(RuntimeError, match="do_nonsense"):
        worker.request("nonsense")
    process = worker.process
    with pytest.raises(RuntimeError, match="No readable image"):     # the same process still answers
        config = AppConfig()
        config.storage.directory = str(tmp_path)
        worker.request("analyze", config=config.to_dict(), source=tmp_path/"missing.mp4")
    assert worker.process is process and process.poll() is None
    worker.close()
    assert process.poll() is not None


def test_analysis_process_is_replaced_after_a_crash(monkeypatch):
    monkeypatch.setattr(engine, "installed", lambda: False)
    worker = Worker()
    with pytest.raises(RuntimeError, match="do_nonsense"):
        worker.request("nonsense")
    first = worker.process
    first.kill()
    first.wait()
    with pytest.raises(RuntimeError, match="do_nonsense"):
        worker.request("nonsense")
    assert worker.process is not first
    worker.close()
    command, env = worker.command()
    monkeypatch.setattr(worker, "command", lambda: ([command[0], "-c", "raise SystemExit('no graphics driver')"], env))
    with pytest.raises(RuntimeError, match="no graphics driver"):
        worker.request("nonsense")
    worker.close()


@pytest.mark.parametrize("installed", [False, True])
def test_analysis_without_the_window_uses_the_installed_environment(monkeypatch, tmp_path, installed):
    import helpers
    from uvc_lab import agent, analysis, worker
    used = []
    monkeypatch.setattr(engine, "installed", lambda: installed)
    monkeypatch.setattr(engine, "idtracker_command", lambda: None)
    monkeypatch.setattr(analysis, "AnalysisJob", helpers.TestJob)
    monkeypatch.setattr(worker, "Worker", lambda: used.append(1) or helpers.LocalWorker())
    config = AppConfig()
    config.storage.directory, config.capture.min_free_gb = str(tmp_path/"runs"), 0
    config.geometry.rois, config.analysis.animals_per_roi = helpers.plate(), 3
    config.save(tmp_path/"settings.json")
    done = agent.analyze(str(tmp_path/"settings.json"), str(plate_video(tmp_path/"v.mp4", 12)))
    assert os.path.isfile(done["report"]) and len(used) == installed


def test_analysis_on_the_processor_does_not_hide_the_graphics_cards(monkeypatch, tmp_path):
    """Regression: a CPU analysis made later GPU analyses and idtracker.ai fail."""
    from ultralytics import YOLO
    from uvc_lab.analysis import YoloPipeline
    from uvc_lab.config import AnalysisConfig
    monkeypatch.setenv("UVC_LAB_CACHE", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    model = tmp_path/"small.pt"
    YOLO("yolo11n.yaml").save(model)
    pipeline = YoloPipeline(AnalysisConfig(models=[ModelConfig(path=str(model), task="auto")], device="cpu", imgsz=64))
    pipeline.infer(np.zeros((64, 64, 3), np.uint8))
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_the_chosen_graphics_card_is_passed_on(tmp_path):
    from uvc_lab.analysis import torch_device
    assert (torch_device("cuda:1").type, torch_device("cuda:1").index) == ("cuda", 1)
    assert torch_device("1").index == 1 and torch_device("intel:npu") == "intel:npu"


def test_a_file_error_in_the_analysis_process_is_reported(tmp_path):
    """Regression: file errors looked like a closed program, and the process ended without a message."""
    photos = tmp_path/"photos"
    photos.mkdir()
    cv2.imwrite(str(photos/"1.png"), np.zeros((32, 32, 3), np.uint8))
    (tmp_path/"file").write_text("not a folder")
    config = AppConfig()
    config.storage.directory = str(tmp_path/"file"/"runs")
    worker = Worker()
    try:
        with pytest.raises(RuntimeError, match="FileExistsError|NotADirectoryError|FileNotFoundError"):
            worker.request("analyze", config=config.to_dict(), source=photos, infer=False)
        assert worker.process.poll() is None        # still usable
    finally:
        worker.close()


def test_an_error_without_the_window_ends_with_a_message(tmp_path):
    result = subprocess.run([sys.executable, "-m", "uvc_lab", "--analyze", str(tmp_path/"missing.mp4")], capture_output=True,
                            timeout=60, env={**os.environ, "ZVISION_LAB_ENGINE": str(tmp_path/"none")})
    assert result.returncode == 1 and b"Traceback" in result.stderr


@pytest.mark.parametrize("part", ["parameters", "buffers"])
def test_a_damaged_model_is_refused(monkeypatch, tmp_path, part):
    """A model whose training diverged loads without an error but never finds anything."""
    import torch
    from ultralytics import YOLO
    from uvc_lab.analysis import YoloPipeline
    from uvc_lab.config import AnalysisConfig
    monkeypatch.setenv("UVC_LAB_CACHE", str(tmp_path))
    model = YOLO("yolo11n.yaml")
    with torch.no_grad():
        next(w for w in getattr(model.model, part)() if w.is_floating_point() and w.ndim)[0] = float("nan")
    model.save(tmp_path/"broken.pt")
    with pytest.raises(ValueError, match="Damaged model: broken.pt"):
        YoloPipeline(AnalysisConfig(models=[ModelConfig(path=str(tmp_path/"broken.pt"), task="auto")], device="cpu"))
