"""Runs detection and analysis in a separate process.

The interface stays responsive, a crash in a driver cannot take the program down,
and the process can be the optional GPU environment instead of this Python.
Messages are JSON over a private local pipe.
"""
from __future__ import annotations

import base64
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import cv2
import numpy as np

from .config import AppConfig

PREVIEW_SECONDS = .12
PREVIEW_SIDE = 1280


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return str(value) if isinstance(value, Path) else value


# --------------------------------------------------------------- worker process

class Server:
    def __init__(self, connection):
        self.connection = connection
        self.lock = threading.Lock()
        self.job = None
        self.stop = threading.Event()
        self.pipeline = None, None
        self.last_preview: dict[str, float] = {}

    def send(self, event, **data):
        with self.lock:
            self.connection.send_bytes(json.dumps({"event": event, **clean(data)}, ensure_ascii=False).encode())

    def status(self, kind, data):
        self.send("status", kind=kind, data=data)

    def preview(self, stream, image):
        now = time.monotonic()
        if now-self.last_preview.get(stream, 0) < PREVIEW_SECONDS:
            return
        self.last_preview[stream] = now
        self.send("preview", stream=stream, jpeg=encode(image))

    def serve(self):
        requests, ready = [], threading.Condition()

        def listen():
            while True:
                try:
                    message = json.loads(self.connection.recv_bytes())
                except (EOFError, OSError):
                    # The program closed: do not keep a graphics card busy for nobody.
                    self.interrupt()
                    message = None
                if message and message["command"] == "stop":
                    self.interrupt()
                    continue
                with ready:
                    requests.append(message)
                    ready.notify()
                if message is None:
                    return
        threading.Thread(target=listen, daemon=True).start()
        while True:
            with ready:
                while not requests:
                    ready.wait()
                message = requests.pop(0)
            if message is None:
                return
            self.stop.clear()
            try:
                answer = {"event": "result", "data": getattr(self, "do_"+message["command"])(message)}
            except Exception:       # including a missing file or a full disk
                answer = {"event": "error", "text": traceback.format_exc()}
            try:
                self.send(**answer)
            except (EOFError, OSError):     # the program closed
                return

    def interrupt(self):
        self.stop.set()
        if self.job is not None:
            self.job.stop()

    def prepared(self, config):
        from .analysis import YoloPipeline
        a = config.analysis
        key = json.dumps([[vars(m) for m in a.models], a.device, a.imgsz, a.consensus, a.tracker == "bytetrack"], sort_keys=True)
        if self.pipeline[0] != key:
            self.pipeline = None, None
            self.status("loading_models", {})
            self.pipeline = key, YoloPipeline(a)
        self.pipeline[1].config = a
        return self.pipeline[1]

    def do_detect(self, message):
        """Detect on a few frames: what is there, and how many per ROI?"""
        from .analysis import fuse_models
        from .config import geometry_override
        from .geometry import GeometryProcessor, Tile
        from .sources import inspect
        from .tracking import FixedCountTracker
        config = AppConfig.from_dict(message["config"])
        config.geometry.stabilize = False
        source = inspect(Path(message["source"]))
        cameras = {name: GeometryProcessor(geometry_override(config.geometry, config.geometry.per_camera.get(name.split("/")[0], {})))
                   for name in (source.streams if source.whole else [""])}

        def tiles_of(index):
            if source.whole:                # complete images of one or more cameras
                tiles = []
                for name, geometry in cameras.items():
                    for tile in geometry.apply(source.read(index, name))[0]:
                        tile.key = f"{name}/{tile.key}"
                        tiles.append(tile)
                return tiles
            if source.kind == "run":        # each stream is one tile that was cropped when it was recorded
                return [Tile(name, source.read(index, name), [], [0, 0, 0, 0], None) for name in source.streams]
            return cameras[""].apply(source.read(index))[0]
        if config.analysis.tracker == "single":
            return self.find_single(config, message["frames"], tiles_of)
        pipeline = self.prepared(config)
        distinct = FixedCountTracker(config.analysis, 0).distinct
        frames = []
        for position, index in enumerate(message["frames"]):
            if self.stop.is_set():
                break
            objects, tiles = [], tiles_of(index)
            for tile in tiles:
                found = [d for d in fuse_models(pipeline.infer(tile.image, tile.valid_mask), config.analysis.fusion_iou)
                         if any(m.get("positive", True) for m in d["measurements"])]
                left, top = tile.bounds[:2]
                for d in distinct(found):
                    x1, y1, x2, y2 = d["bbox"]
                    objects.append({"roi": tile.key, "box": [x1+left, y1+top, x2+left, y2+top], "tile_box": [x1, y1, x2, y2],
                                    "label": d["label"], "confidence": d["confidence"]})
            frames.append({"frame": index, "objects": objects, "rois": [t.key for t in tiles]})
            self.status("detect_progress", {"current": position+1, "total": len(message["frames"])})
        best = None
        if not any(f["objects"] for f in frames) and not self.stop.is_set():
            # Is it the limit or the model?
            for m in pipeline.config.models:
                m.confidence = min(m.confidence, .05)
            for index in message["frames"][:4]:
                for tile in tiles_of(index):
                    best = max([best or 0]+[d["confidence"] for objects in pipeline.infer(tile.image, tile.valid_mask) for d in objects])
        return {"best_confidence": best, "frames": frames, "models": [{"path": m.path, "task": m.task} for m in config.analysis.models], "device": pipeline.device}

    def find_single(self, config, wanted, tiles_of):
        """The same for the tracker without a model; the wanted images also give the background."""
        from .single import SingleObjectFinder
        finder, images = SingleObjectFinder(config.analysis), {}
        for position, index in enumerate(wanted):
            if self.stop.is_set():
                break
            images[index] = tiles_of(index)
            for tile in images[index]:
                finder.learn(tile.key, tile.image)
            self.status("detect_progress", {"current": position+1, "total": len(wanted)})
        finder.ready(1.)
        frames = []
        for index, tiles in images.items():
            objects = []
            for tile in tiles:
                left, top = tile.bounds[:2]
                for d in finder.find(tile.key, tile.image, alone=True):
                    x1, y1, x2, y2 = d["bbox"]
                    objects.append({"roi": tile.key, "box": [x1+left, y1+top, x2+left, y2+top], "tile_box": d["bbox"],
                                    "label": d["label"], "confidence": d["confidence"]})
            frames.append({"frame": index, "objects": objects, "rois": [t.key for t in tiles]})
        sizes = {stream: tracker.cfg.diameter for stream, tracker in finder.trackers.items()}
        return {"best_confidence": None, "frames": frames, "models": [], "device": "cpu", "sizes": sizes}

    def do_components(self, message):
        """What this process can use. It must agree with what the window shows as installed."""
        return available()

    def do_analyze(self, message):
        from .analysis import AnalysisJob
        config = AppConfig.from_dict(message["config"])
        self.job = AnalysisJob(config, Path(message["source"]), self.status, self.preview)
        if self.stop.is_set():
            self.job.stop()
        try:
            return str(self.job.run(message.get("infer", True)))
        finally:
            self.job = None


def available() -> dict:
    from . import engine, models
    command = engine.idtracker_command()
    return {"engine": str(engine.directory().resolve()), "idtracker": str(Path(command[0]).resolve()) if command else "",
            "models": sorted(str(Path(m.path).resolve()) for m in models.installed())}


def encode(image) -> str:
    scale = min(1., PREVIEW_SIDE/max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return base64.b64encode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()).decode("ascii")


def main(address: str) -> int:
    connection = Client(address, authkey=os.environ.pop("ZVISION_LAB_KEY").encode())
    Server(connection).serve()
    return 0


# -------------------------------------------------------------- program's side

class Worker:
    """One analysis process, started when first needed and reused after that."""
    def __init__(self):
        self.process = self.connection = self.log = None
        self.busy = threading.Lock()
        self.sending = threading.Lock()

    def command(self) -> tuple[list[str], dict]:
        from . import engine
        from .runtime import frozen
        if engine.installed():
            env = engine.environment()
            env["PYTHONPATH"] = engine.python_path()
            return [str(engine.script("python")), "-m", "uvc_lab.worker"], env
        if frozen():
            return [sys.executable, "--worker"], dict(os.environ)
        return [sys.executable, "-m", "uvc_lab.worker"], {**os.environ, "PYTHONPATH": engine.python_path()}

    def start(self):
        if self.process is not None and self.process.poll() is None and self.connection is not None:
            return
        self.close()
        from .engine import HIDDEN
        key = secrets.token_hex(16)
        listener = Listener(family="AF_PIPE" if os.name == "nt" else "AF_UNIX", authkey=key.encode())
        try:
            command, env = self.command()
            self.log = tempfile.TemporaryFile()
            self.process = subprocess.Popen([*command, listener.address], stdin=subprocess.DEVNULL, stdout=self.log, stderr=self.log,
                                            env={**env, "ZVISION_LAB_KEY": key, "PYTHONUNBUFFERED": "1"}, **HIDDEN)
            result = []
            waiting = threading.Thread(target=lambda: result.append(listener.accept()), daemon=True)
            waiting.start()
            deadline = time.monotonic()+120
            while waiting.is_alive() and self.process.poll() is None and time.monotonic() < deadline:
                waiting.join(.1)
            if not result:
                raise RuntimeError("The analysis process did not start\n"+self.last_output())
            self.connection = result[0]
        finally:
            if self.connection is not None:
                listener.close()

    def last_output(self) -> str:
        if self.log is None:
            return ""
        self.log.seek(0, os.SEEK_END)
        self.log.seek(max(0, self.log.tell()-3000))
        return self.log.read().decode("utf-8", errors="replace")

    def request(self, command: str, status=lambda kind, data: None, preview=lambda stream, image: None, **data):
        with self.busy:
            self.start()
            self.send({"command": command, **clean(data)})
            while True:
                try:
                    message = json.loads(self.connection.recv_bytes())
                except (EOFError, OSError):
                    text = self.last_output()
                    try:
                        code = self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        code = "unknown"
                    self.close()
                    raise RuntimeError(f"The analysis process ended unexpectedly (code {code})\n{text}") from None
                if message["event"] == "status":
                    status(message["kind"], message["data"])
                elif message["event"] == "preview":
                    preview(message["stream"], cv2.imdecode(np.frombuffer(base64.b64decode(message["jpeg"]), np.uint8), cv2.IMREAD_COLOR))
                elif message["event"] == "result":
                    return message["data"]
                else:
                    raise RuntimeError(message["text"])

    def send(self, message):
        with self.sending:
            self.connection.send_bytes(json.dumps(message, ensure_ascii=False).encode())

    def stop(self):
        if self.connection is not None:
            try:
                self.send({"command": "stop"})
            except OSError:
                pass

    def close(self):
        if self.connection is not None:
            self.connection.close()
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                from .engine import end_tree
                end_tree(self.process)
        if self.log is not None:
            self.log.close()
        self.process = self.connection = self.log = None


class RemoteAnalysis:
    """Same interface as AnalysisJob, but running in the worker."""
    def __init__(self, worker: Worker, config: AppConfig, source: Path, status, preview):
        self.worker, self.config, self.source, self.status, self.preview = worker, config, source, status, preview

    def run(self, infer=True) -> Path:
        config = self.config.to_dict()
        # The worker may run in another folder.
        config["storage"]["directory"] = str(Path(config["storage"]["directory"]).resolve())
        return Path(self.worker.request("analyze", self.status, self.preview, config=config, source=Path(self.source).resolve(), infer=infer))

    def stop(self):
        self.worker.stop()


def analyze_here(config: AppConfig, source: Path, status=lambda kind, data: None, started=lambda job: None) -> Path:
    """Analysis without the window, in the GPU environment if that is installed."""
    from . import engine
    if not engine.installed():
        from .analysis import AnalysisJob
        job = AnalysisJob(config, source, status)
        started(job)
        return job.run()
    worker = Worker()
    try:
        job = RemoteAnalysis(worker, config, source, status, lambda stream, image: None)
        started(job)
        return job.run()
    finally:
        worker.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
