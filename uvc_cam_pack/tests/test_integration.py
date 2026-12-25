from copy import deepcopy
import json
from pathlib import Path
import shutil
import sqlite3
import threading
import queue
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from uvc_lab.acquisition import CaptureSession
from uvc_lab.analysis import AnalysisJob, redraw_cache
from uvc_lab.config import AppConfig, CameraConfig, HardwareConfig, ModelConfig, ROI
from uvc_lab.hardware import Handshake
from uvc_lab.storage import read_image, write_image, export_excel, VideoSink


def configuration(tmp_path):
    c = AppConfig()
    c.cameras = [CameraConfig(id="demo-1", source="demo-1", width=160, height=120, warmup_s=0)]
    c.storage.directory = str(tmp_path/"runs")
    c.capture.interval_s = .15
    c.capture.duration_s = .5
    c.capture.min_free_gb = 0
    c.analysis.min_hits = 1
    return c


def test_multicamera_capture_preserves_raw_and_metadata(tmp_path):
    c = configuration(tmp_path)
    c.cameras.append(CameraConfig(id="demo-2", source="demo-2", width=160, height=120, warmup_s=0))
    c.geometry.rois = [ROI(rows=2, cols=3)]
    job = CaptureSession(c)
    root = job.run()
    assert job.saved >= 6
    assert job.dropped == 0
    assert (root/"report.xlsx").exists()
    settings = json.loads((root/"settings.json").read_text(encoding="utf-8"))
    assert settings["hardware"]["token"] == "<redacted>"
    with sqlite3.connect(root/"records.sqlite") as db:
        streams = list(db.execute("SELECT DISTINCT stream FROM frames"))
        assert len(streams) == 12
        meta = json.loads(db.execute("SELECT metadata FROM frames LIMIT 1").fetchone()[0])
        assert "sensor_to_tile" in meta
        raw, processed = db.execute("SELECT raw_path,processed_path FROM frames LIMIT 1").fetchone()
        assert read_image(root/raw).shape[:2] == (120, 160)
        assert read_image(root/processed).shape[:2] == (60, 53)


def test_writer_failure_marks_error_and_releases_workers(tmp_path, monkeypatch):
    c = configuration(tmp_path)
    job = CaptureSession(c)
    def fail(packet):
        raise OSError("Injected disk write failure")
    monkeypatch.setattr(job, "_save", fail)
    with pytest.raises(RuntimeError, match="Injected disk write failure"):
        job.run()
    assert not any(w.is_alive() for w in job.workers)
    manifest = json.loads((job.store.path/"manifest.json").read_text())
    assert manifest["state"] == "error"


def test_duration_limits_wait_for_unresponsive_motion_controller(tmp_path):
    c = configuration(tmp_path)
    c.hardware.enabled = True
    c.hardware.port = 0
    c.hardware.timeout_s = 30
    c.capture.duration_s = .25
    job = CaptureSession(c)
    start = time.monotonic()
    job.run()
    assert time.monotonic()-start < 2
    assert job.saved == 0


def test_manual_stop_is_cancelled_and_frames_are_finalized(tmp_path):
    c = configuration(tmp_path)
    c.capture.duration_s = None
    job = CaptureSession(c)

    def stop_after_the_first_frame():
        deadline = time.monotonic()+10
        while not job.saved and time.monotonic() < deadline:
            time.sleep(.01)
        job.stop()
    stopper = threading.Thread(target=stop_after_the_first_frame)
    stopper.start()
    root = job.run()
    stopper.join()
    assert json.loads((root/"manifest.json").read_text())["state"] == "cancelled"
    assert job.saved > 0


def test_queue_overflow_stops_but_drains_previously_accepted_frames(tmp_path, monkeypatch):
    c = configuration(tmp_path)
    c.capture.mode = "continuous"
    c.capture.duration_s = 3
    job = CaptureSession(c)
    job.queue = queue.Queue(maxsize=1)
    original = job._save
    def slow_save(packet):
        time.sleep(.15)
        original(packet)
    monkeypatch.setattr(job, "_save", slow_save)
    with pytest.raises(RuntimeError, match="queue full"):
        job.run()
    assert job.saved >= 2
    assert job.dropped == 1
    assert job.discarded == 0


def test_environment_excel_keeps_units_and_chart(tmp_path):
    from uvc_lab.storage import RunStore
    from openpyxl import load_workbook
    c = configuration(tmp_path)
    store = RunStore(c)
    store.sensor(1000, 23.5, 60.5, "Temperature: 23.5, Humidity: 60.5")
    store.sensor(1005, 23.6, 61.0, "Temperature: 23.6, Humidity: 61.0")
    store.finish("completed", {})
    path = export_excel(store.path)
    book = load_workbook(path)
    assert book["Environment"]["B2"].value == 23.5
    assert book["Environment"]["C3"].value == 61.0
    assert len(book["Environment"]._charts) == 1
    book.close()


def test_api_rejects_stale_arrivals_and_requires_bearer_auth():
    cfg = HardwareConfig(enabled=True, port=0)
    api = Handshake(cfg)
    address = api.start()
    url = f"http://127.0.0.1:{address[1]}"
    try:
        with pytest.raises(HTTPError) as error:
            urlopen(url+"/v1/state", timeout=2)
        assert error.value.code == 401
        request_id = api.request("A1")
        with pytest.raises(ValueError):
            api.arrive("old", "A1")
        request = Request(url+"/v1/arrived", data=json.dumps({"request_id": request_id, "target": "A1"}).encode(),
                          headers={"Authorization": "Bearer "+cfg.token, "Content-Type": "application/json"})
        state = json.loads(urlopen(request, timeout=2).read())
        assert state["phase"] == "settling"
        assert not state["can_move"]
        arrival = api.arrival_time
        api.arrive(request_id, "A1")
        assert api.arrival_time == arrival
        api.complete({"sequence": 1})
        assert api.snapshot()["can_move"]
        api.acknowledge(request_id, "A1")
        api.wait_acknowledgement(threading.Event())
        api.request("A2")
        with pytest.raises(ValueError):
            api.arrive(request_id, "A1")
    finally:
        api.stop()


def test_moving_target_handshake_uses_fresh_frames_and_persisted_files(tmp_path):
    c = configuration(tmp_path)
    c.hardware.enabled = True
    c.hardware.port = 0
    c.hardware.settle_s = .03
    c.hardware.timeout_s = 3
    c.hardware.flush_frames = 2
    c.capture.interval_s = .5
    c.capture.duration_s = .6
    job = CaptureSession(c)
    outcomes = []
    errors = []
    def controller():
        seen = set()
        while not job.stop_event.is_set():
            api = job.handshake
            if api:
                state = api.snapshot()
                if state["phase"] == "awaiting_arrival" and state["request_id"] not in seen:
                    seen.add(state["request_id"])
                    api.arrive(state["request_id"], state["target"])
                if state["phase"] == "capture_complete" and state["request_id"] not in {x[0] for x in outcomes}:
                    assert state["can_move"]
                    for path in state["capture"]["files"]:
                        assert (job.store.path/path).is_file()
                    outcomes.append((state["request_id"], state["target"]))
                    api.acknowledge(state["request_id"], state["target"])
            time.sleep(.002)
    thread = threading.Thread(target=controller, daemon=True)
    thread.start()
    root = job.run()
    thread.join(2)
    assert {target for _, target in outcomes} == {"A1", "A2"}
    with sqlite3.connect(root/"records.sqlite") as db:
        targets = {json.loads(x[0])["target"] for x in db.execute("SELECT metadata FROM frames")}
    assert targets == {"A1", "A2"}


class FakePipeline:
    def __init__(self, config):
        self.config = config
        self.provenance = [{"test_double": True}]

    def infer(self, image, valid_mask=None):
        result = []
        for index, model in enumerate(self.config.models):
            result.append([{"label": "animal", "bbox": [10, 10, 30, 30], "confidence": .9,
                            "model": str(index), "area_px2": 350 if model.task == "segment" else None,
                            "polygon": [[10, 10], [30, 10], [30, 30], [10, 30]] if model.task == "segment" else None,
                            "keypoints": [[20, 20, .8]] if model.task == "pose" else None}])
        return result


def test_sequence_analysis_exports_fused_data_and_reuses_cache(tmp_path):
    c = configuration(tmp_path)
    c.analysis.models = [ModelConfig(), ModelConfig(path="pose-test.pt", task="pose")]
    c.analysis.consensus = "temporal"
    c.storage.annotated_video = False
    for camera in ["cameraA", "cameraB"]:
        for index in range(3):
            write_image(tmp_path/"input"/camera/f"frame{index}.png", np.zeros((60, 80, 3), np.uint8))
    job = AnalysisJob(c, tmp_path/"input", pipeline_factory=FakePipeline)
    root = job.run()
    with sqlite3.connect(root/"records.sqlite") as db:
        records = list(db.execute("SELECT stream,detections,tracks FROM frames ORDER BY stream,sequence"))
    assert len(records) == 6
    for stream, ds, ts in records:
        detections, tracks = json.loads(ds), json.loads(ts)
        assert len(detections) == 1
        assert detections[0]["area_px2"] == 350
        assert detections[0]["keypoints"] == [[20, 20, .8]]
        assert len(detections[0]["models"]) == 2
        assert tracks[0]["id"] == 1
    if shutil.which("ffmpeg"):
        output = redraw_cache(root, c)
        assert len(list(output.rglob("*.mp4"))) == 2


def test_fixed_number_per_well_is_applied_and_reported(tmp_path):
    c = configuration(tmp_path)
    c.geometry.rois = [ROI(rows=1, cols=2)]
    c.storage.annotated_video = False
    c.analysis.tracker, c.analysis.animals_per_roi = "fixed", 1
    c.analysis.animals_by_roi = {"r01_c02": 0, "r09_c09": 4}
    for index in range(3):
        write_image(tmp_path/"input"/f"frame{index}.png", np.zeros((60, 160, 3), np.uint8))
    events = []
    root = AnalysisJob(c, tmp_path/"input", lambda *event: events.append(event), pipeline_factory=FakePipeline).run()
    with sqlite3.connect(root/"records.sqlite") as db:
        found = {}
        for stream, tracks in db.execute("SELECT stream,tracks FROM frames"):
            found.setdefault(stream[-7:], []).append([t["id"] for t in json.loads(tracks)])
    assert found == {"r01_c01": [[1]]*3, "r01_c02": [[]]*3}
    summary = json.loads((root/"manifest.json").read_text(encoding="utf-8"))["summary"]
    assert {k[-7:]: v["frames_with_more"] for k, v in summary["fixed_number"].items()} == {"r01_c01": 0, "r01_c02": 3}
    assert summary["unknown_rois"] == ["r09_c09"]
    assert "fixed_number" in [kind for kind, _ in events]


def test_raw_only_capture_replays_recorded_roi_geometry(tmp_path):
    c = configuration(tmp_path)
    c.storage.processed = False
    c.geometry.rois = [ROI(rows=2, cols=3)]
    root = CaptureSession(c).run()
    analysis_config = configuration(tmp_path)
    analysis_config.storage.annotated_video = False
    # Deliberately leave analysis_config.geometry at its default 1x1.
    output = AnalysisJob(analysis_config, root, pipeline_factory=FakePipeline).run()
    with sqlite3.connect(output/"records.sqlite") as db:
        assert db.execute("SELECT COUNT(DISTINCT stream) FROM frames").fetchone()[0] == 6
        processed = db.execute("SELECT processed_path FROM frames LIMIT 1").fetchone()[0]
        assert read_image(output/processed).shape[:2] == (60, 53)
    analysis_config.analysis.input_images = "raw"
    analysis_config.analysis.use_capture_geometry = False
    reprocessed = AnalysisJob(analysis_config, root, pipeline_factory=FakePipeline).run()
    with sqlite3.connect(reprocessed/"records.sqlite") as db:
        assert db.execute("SELECT COUNT(DISTINCT stream) FROM frames").fetchone()[0] == 1
        processed = db.execute("SELECT processed_path FROM frames LIMIT 1").fetchone()[0]
        assert read_image(reprocessed/processed).shape[:2] == (120, 160)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
@pytest.mark.parametrize("container", ["mp4", "avi"])
def test_video_timestamp_resampling_and_finalization(tmp_path, container):
    c = configuration(tmp_path)
    c.storage.video_container = container
    c.storage.video_fps = 10
    c.capture.mode = "continuous"
    video = VideoSink(tmp_path/"video", c, (80, 60))
    image = np.zeros((60, 80, 3), np.uint8)
    for timestamp in [0, .05, .1, .4]:
        video.write(image, timestamp)
    summary = video.close()
    assert summary["frames"] == 5
    assert summary["duplicates"] == 2
    assert summary["dropped_by_resampler"] == 1
    assert not list(tmp_path.glob("*.partial.*"))
    import cv2
    cap = cv2.VideoCapture(str(tmp_path/f"video_0000.{container}"))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 5
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(10)
    cap.release()

def test_excel_pose_and_all_mask_contours(tmp_path):
    from openpyxl import load_workbook
    from uvc_lab.analysis import encode_mask
    from uvc_lab.storage import RunStore

    config = configuration(tmp_path)
    store = RunStore(config, "analysis")
    mask = np.zeros((20, 30), bool)
    mask[2:14, 1:15] = True
    mask[5:9, 5:9] = False
    mask[16:19, 22:26] = True
    det = {"label": "fish", "confidence": .9, "bbox": [0, 0, 28, 20], "track_id": 7,
           "measurements": [{"model": "custom-pose", "keypoints": [[2, 3, .8], [7, 9, .6]],
                             "keypoint_labels": ["head", "tail"]},
                            {"model": "custom-seg", "mask_bits": encode_mask(mask)}]}
    for stream in ("camera-a", "camera-b"):
        store.frame(stream, 1, 100., 50., "", "", {"elapsed_s": .25}, [det])
    store.finish("completed", {})
    book = load_workbook(export_excel(store.path), read_only=True)
    try:
        assert book.sheetnames[0] == "Spots"
        spots = list(book["Spots"].values)[1:]
        assert [r[:4] for r in spots] == [("camera-a/7", 14, 10, .25), ("camera-b/7", 14, 10, .25)]
        points = list(book["Keypoints"].values)[1:]
        assert [r[8:12] for r in points[:2]] == [("head", 2, 3, .8), ("tail", 7, 9, .6)]
        contours = list(book["Segments"].values)[1:]
        assert len({r[7] for r in contours}) == 3
        assert any(r[8] >= 0 for r in contours)
    finally:
        book.close()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
def test_lossless_video_addresses_across_resampling_and_rollover(tmp_path):
    import cv2
    config = configuration(tmp_path)
    config.capture.mode = "continuous"
    config.storage.video_container = "mkv"
    config.storage.video_fps = 20
    config.storage.segment_s = .1
    sink = VideoSink(tmp_path/"video", config, (31, 29))
    rng = np.random.default_rng(42)
    a, b = rng.integers(0, 256, (2, 29, 31, 3), dtype=np.uint8)
    first = sink.write(a, 0)
    assert sink.write(b, .01) is None
    second = sink.write(b, .10)
    assert sink.close()["segments"] == 2
    for (path, index), expected in [(first, a), (second, b)]:
        video = cv2.VideoCapture(str(path))
        try:
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = video.read()
            assert ok and np.array_equal(image, expected)
        finally:
            video.release()

@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Video import requires FFmpeg")
def test_standalone_video_preserves_frame_times_without_png_cache(monkeypatch, tmp_path):
    import subprocess

    for i in range(3):
        write_image(tmp_path/f"frame{i}.png", np.full((32, 48, 3), i*30, np.uint8))
    video = tmp_path/"variable rate.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-framerate", "25", "-i", str(tmp_path/"frame%d.png"),
                    "-vf", "setpts='if(eq(N,2),8,2*N)'", "-fps_mode", "vfr", "-c:v", "ffv1", str(video)], check=True)
    # Only FFmpeg itself is in the packaged program.
    which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None if name == "ffprobe" else which(name, *a, **k))
    run = AnalysisJob(configuration(tmp_path), video).run(infer=False, save_base_images=False)
    with sqlite3.connect(run/"records.sqlite") as db:
        rows = list(db.execute("SELECT timestamp, processed_path FROM frames ORDER BY id"))
    assert rows == [(0.0, ""), (0.08, ""), (0.32, "")]
    assert not (run/"base").exists()


@pytest.mark.skipif(not (shutil.which("ffprobe") and shutil.which("ffmpeg")), reason="Compares both tools")
@pytest.mark.parametrize("name,options", [("b-frames.mp4", ["-c:v", "libx264", "-bf", "3"]), ("ntsc.mkv", ["-r", "30000/1001", "-c:v", "ffv1"]),
                                          ("late.mp4", ["-c:v", "libx264", "-output_ts_offset", "2.5"]), ("photo.avi", ["-c:v", "mjpeg"])])
def test_both_tools_read_the_same_frame_times(monkeypatch, tmp_path, name, options):
    import subprocess
    from uvc_lab.analysis import video_timestamps
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=20:duration=2", *options, str(tmp_path/name)], check=True)
    which, times = shutil.which, {}
    for hidden in ("ffmpeg", "ffprobe"):
        monkeypatch.setattr(shutil, "which", lambda tool, *a, **k: None if tool == hidden else which(tool, *a, **k))
        times[hidden] = video_timestamps(tmp_path/name)
    assert len(times["ffmpeg"]) >= 40 and times["ffmpeg"] == pytest.approx(times["ffprobe"], abs=2e-6)
