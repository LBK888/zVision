"""Explicit --self-test mode validates the distributed executable without a camera."""
from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
import shutil
import traceback


def run_self_test(directory: Path) -> int:
    from .storage import atomic_json
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    report = {"ok": False, "checks": {}}
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from .acquisition import CaptureSession
        from .analysis import YoloPipeline, fuse_models
        from .camera import DemoCamera
        from .config import AppConfig, CameraConfig, ModelConfig
        from .runtime import camera_command, database, frozen
        from .storage import VideoSink, read_image, write_image
        from .ui import MainWindow
        import cv2
        import numpy as np

        report["frozen"] = frozen()
        report["checks"]["ffmpeg"] = shutil.which("ffmpeg")
        if not report["checks"]["ffmpeg"]:
            raise RuntimeError("Bundled FFmpeg is unavailable")
        config = AppConfig()
        config.cameras = [CameraConfig(id="demo-1", source="demo-1", width=160, height=120, warmup_s=0)]
        report["checks"]["camera_subprocess"] = camera_command("modes", config.cameras[0])
        app = QApplication.instance() or QApplication([])
        for language in ["zh_TW", "en", "ja"]:
            config.language = language
            window = MainWindow(config)
            window.show()
            app.processEvents()
            window.grab().save(str(directory/f"ui-{language}.png"))
            window.close()
        report["checks"]["qt_languages"] = ["zh_TW", "en", "ja"]
        config.storage.directory = str(directory/"runs")
        config.storage.video = True
        config.capture.interval_s = .1
        config.capture.duration_s = .4
        config.capture.min_free_gb = 0
        session = CaptureSession(config)
        output = session.run()
        with database(output/"records.sqlite") as db:
            count = db.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
        if count < 2 or not (output/"report.xlsx").is_file():
            raise RuntimeError("Capture or Excel output failed")
        report["checks"]["capture"] = {"path": str(output), "frames": count}
        camera = DemoCamera(config.cameras[0])
        image = camera.read()[1]
        config.storage.video_container = "avi"
        sink = VideoSink(directory/"avi-test", config, (160, 120))
        sink.write(image, 0)
        report["checks"]["avi"] = sink.close()

        config.storage.video_container = "mkv"
        sink = VideoSink(directory/"ffv1-test", config, (160, 120))
        sink.write(image, 0)
        report["checks"]["ffv1"] = sink.close()
        decoder = cv2.VideoCapture(str(sink.video_path))
        try:
            ok, decoded = decoder.read()
            if not ok or not (decoded == image).all():
                raise RuntimeError("FFV1 pixel round trip failed")
        finally:
            decoder.release()

        # Use the installed Ultralytics sample to exercise real segmentation/pose.
        import ultralytics
        sample = Path(ultralytics.__file__).parent/"assets"/"bus.jpg"
        image = read_image(sample) if sample.is_file() else image
        config.analysis.models = [ModelConfig(), ModelConfig(path="yolo26n-pose.pt", task="pose")]
        config.analysis.imgsz = 320
        pipeline = YoloPipeline(config.analysis)
        predictions = pipeline.infer(image)
        objects = fuse_models(predictions, config.analysis.fusion_iou)
        if sample.is_file() and not any(d.get("area_px2") and d.get("keypoints") for d in objects):
            raise RuntimeError("Real segmentation + pose fusion failed")
        if sample.is_file() and not any("nose" in (d.get("keypoint_labels") or []) for d in objects):
            raise RuntimeError("Packaged pose keypoint labels missing")
        report["checks"]["yolo26"] = {"objects": len(objects), "models": pipeline.provenance}

        # The same path as in the window: a separate analysis process, then the editor.
        from .editor import formats, runs
        from .engine import package_source
        from .worker import Worker, available
        from . import widgets
        if not (package_source()/"uvc_lab"/"worker.py").is_file() or not (Path(widgets.__file__).parent/"assets"/"down.png").is_file():
            raise RuntimeError("Program files are missing from the package")
        photos = directory/"photos"
        for i in range(3):
            write_image(photos/f"{i}.png", image)
        clip = VideoSink(directory/"sample", config, (image.shape[1], image.shape[0]))
        for i in range(3):
            clip.write(image, i/config.storage.video_fps)
        clip.close()
        config.capture.min_free_gb = 0
        config.analysis.animals_per_roi = max(1, len(objects))
        dish = VideoSink(directory/"dish", config, (320, 240))
        for i in range(20):
            drawn = np.full((240, 320, 3), 200, np.uint8)
            cv2.ellipse(drawn, (60+10*i, 120), (16, 7), 0, 0, 360, (40, 40, 40), -1)
            dish.write(drawn, i/config.storage.video_fps)
        dish.close()
        without_model = AppConfig.from_dict(config.to_dict())
        without_model.analysis.tracker, without_model.analysis.animals_per_roi = "single", 1
        worker = Worker()
        try:
            here, there = available(), worker.request("components")
            if here != there:
                raise RuntimeError(f"The analysis process does not find the same components: {here} {there}")
            found = worker.request("detect", config=config.to_dict(), source=photos, frames=[0])
            run = Path(worker.request("analyze", config=config.to_dict(), source=photos))
            video = Path(worker.request("analyze", config=config.to_dict(), source=clip.video_path))
            one = Path(worker.request("analyze", config=without_model.to_dict(), source=dish.video_path))
        finally:
            worker.close()
        with database(video/"records.sqlite") as db:
            times = [t for t, in db.execute("SELECT timestamp FROM frames ORDER BY id")]
        if len(times) != 3 or not (video/"report.xlsx").is_file():
            raise RuntimeError(f"Video analysis failed: {times}")
        report["checks"]["video_analysis"] = {"frames": len(times), "timestamps": times}

        # One animal without a model, and its way as a picture.
        from .paths import Pictures, Style, ways_of
        stream = runs.streams(one)[0]
        (way,), = ways_of(one, stream).pieces.values()
        if len(way) != 20 or abs(way[-1, 1]-way[0, 1]-190) > 6:
            raise RuntimeError(f"Tracking without a model failed: {way.tolist()}")
        picture, animals = Pictures().draw(one, stream, Style("time", "median", um_per_px=50., title="zVision Lab"))
        write_image(directory/"paths.png", picture)
        report["checks"]["tracking_without_model"] = {"images": len(way), "path_picture": [picture.shape[1], picture.shape[0]], "animals": animals}
        result, reader = runs.load(run, runs.streams(run)[0])
        reader.release()
        first = min(result.doc.tracks)
        result.doc.delete_track(first)
        runs.apply(result, result.doc)
        formats.export_csv(str(directory/"tracks.csv"), result.doc)
        again, reader = runs.load(run, result.stream)
        reader.release()
        if first in again.doc.tracks or set(again.doc.tracks) != set(result.doc.tracks):
            raise RuntimeError("The correction was not stored")
        report["checks"]["analysis_process"] = {"detected": len(found["frames"][0]["objects"]), "device": found["device"], "tracker": result.chosen,
                                                "tracks": len(again.doc.tracks)+1, "after_correction": len(again.doc.tracks), "idtracker": bool(there["idtracker"]), "models": len(there["models"])}

        from . import engine
        if engine.installed():
            report["checks"]["training"] = short_training(directory, image, objects)
        report["ok"] = True
    except Exception:
        report["error"] = traceback.format_exc()
    atomic_json(directory/"self-test.json", report)
    return 0 if report["ok"] else 1


def short_training(directory: Path, image, objects) -> dict:
    """One epoch with the installed components, in a folder of its own."""
    from . import training, training_report
    from .augment import PRESETS
    from .dataset import Dataset, Label
    training.home = lambda: directory/"training"
    data = Dataset(directory/"training"/"datasets"/"sample", "sample")
    data.names = ["object"]
    size = [image.shape[1], image.shape[0]]*2
    for i in range(8):
        labels = [Label(0, [float(v)/s for v, s in zip(d["bbox"], size)]) for d in objects]
        data.add_image(image, labels, f"{i}.jpg").split = "train" if i < 6 else "val"
    data.save()
    settings = {"epochs": 1, "imgsz": 64, "batch": 2, "workers": 0, "device": "cpu"}
    job = training.Training.create(data, "detect", "yolo26n.yaml", "", settings, PRESETS["from_above"], "sample", "yolo26n.yaml")
    folder = job.run()
    training_report.write_report(folder, "en")
    if job.record["state"] != "completed" or not (folder/job.record["best"]).is_file():
        raise RuntimeError("The training failed")
    return {"epochs": len(job.record["epochs"]), "environment": job.record["environment"]}
