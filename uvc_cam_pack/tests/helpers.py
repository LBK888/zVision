"""A small plate video with moving dots, and a detector that finds them."""
import functools
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from uvc_lab import analysis
from uvc_lab.config import AppConfig, ROI
from uvc_lab.worker import Server

SIZE = 360, 200


def picture(frame: int, animals=3) -> np.ndarray:
    image = np.full((SIZE[1], SIZE[0], 3), 210, np.uint8)
    for well in range(2):
        cv2.circle(image, (90+180*well, 100), 84, (120, 120, 120), 3)
        for k in range(animals):
            x, y = 90+180*well+42*(k-1)+9*np.cos(.1*frame+2*k), 100+34*np.sin(.05*frame+2.1*k)
            cv2.ellipse(image, (round(x), round(y)), (9, 5), 20*k, 0, 360, (20, 20, 20), -1)
    return image


def plate_video(path: Path, frames=40, fps=20.) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, SIZE)
    for f in range(frames):
        writer.write(picture(f))
    writer.release()
    return path


class DotPipeline:
    device = "cpu"

    def __init__(self, config):
        self.config = config
        self.provenance = [{"test_double": True}]

    def infer(self, image, valid_mask=None):
        dark = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 70).astype(np.uint8)
        found = []
        for x, y, w, h, area in cv2.connectedComponentsWithStats(dark)[2][1:].tolist():
            if area > 30:
                found.append({"label": "animal", "class_id": 0, "bbox": [float(x), float(y), float(x+w), float(y+h)], "confidence": .9,
                              "model": "0", "positive": True, "area_px2": area})
        return [found]+[[] for _ in self.config.models[1:]]


TestJob = functools.partial(analysis.AnalysisJob, pipeline_factory=DotPipeline)


def plate() -> list[ROI]:
    return [ROI("plate", [0, 0, 1, 1], "rectangle", 1, 2)]


def analyse(video: Path, output: Path, animals=3, tracker="hybrid") -> Path:
    config = AppConfig()
    config.storage.directory, config.capture.min_free_gb = str(output), 0
    config.geometry.rois = plate()
    config.analysis.tracker, config.analysis.animals_per_roi = tracker, animals
    return TestJob(config, video).run()


class LocalWorker:
    """The analysis worker without a second process."""
    def __init__(self):
        self.server = None

    def request(self, command, status=lambda kind, data: None, preview=lambda stream, image: None, **data):
        answer = {}

        def receive(content):
            message = json.loads(content)
            if message["event"] == "status":
                status(message["kind"], message["data"])
            elif message["event"] == "preview":
                preview(message["stream"], np.zeros((20, 20, 3), np.uint8))
        self.server = Server(SimpleNamespace(send_bytes=receive))

        def prepared(config):
            for m in config.analysis.models:
                m.task = "detect" if m.task == "auto" else m.task
            return DotPipeline(config.analysis)
        self.server.prepared = prepared
        original, analysis.AnalysisJob = analysis.AnalysisJob, TestJob
        try:
            answer = getattr(self.server, "do_"+command)(json.loads(json.dumps(data, default=str)))
        finally:
            analysis.AnalysisJob = original
        return json.loads(json.dumps(answer))

    def stop(self):
        if self.server:
            self.server.interrupt()

    def close(self):
        self.stop()
