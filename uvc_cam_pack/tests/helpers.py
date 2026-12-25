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
    strength = .9           # confidence of every detection
    colored = False         # find colored animals, like those of the simulated camera, instead of dark ones

    def __init__(self, config):
        self.config = config
        self.provenance = [{"test_double": True}]

    def infer(self, image, valid_mask=None):
        dark = (np.ptp(image.astype(int), 2) > 12 if self.colored else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 70).astype(np.uint8)
        found = []
        for x, y, w, h, area in cv2.connectedComponentsWithStats(dark)[2][1:].tolist():
            if area > 30 and self.strength >= self.config.models[0].confidence:
                found.append({"label": "animal", "class_id": 0, "bbox": [float(x), float(y), float(x+w), float(y+h)], "confidence": self.strength,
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


def fish_pictures(count, camera="demo-1", start=0.):
    """(image, objects) of wells of the simulated plate; an object is (class, outline, head, tail) in pixels."""
    from uvc_lab.camera import DemoCamera
    from uvc_lab.config import CameraConfig
    camera = DemoCamera(CameraConfig(id=camera, source=camera, width=960, height=540, fps=30))
    half = round(camera.pitch*.47)
    for i in range(count):
        well, seconds = i % 6, start+i*1.7
        image = camera.plate.copy()
        objects = []
        for w, k, spine in camera.animals(seconds):
            camera.draw_fish(image, spine, camera.COLORS[k])
            if w == well:
                along = np.gradient(spine, axis=0)
                across = np.column_stack([-along[:, 1], along[:, 0]])/np.maximum(np.hypot(*along.T), 1e-6)[:, None]
                width = camera.pitch*camera.LENGTH*.13*np.linspace(1, .25, len(spine))[:, None]
                objects.append((k % 2, np.concatenate([spine+across*width, (spine-across*width)[::-1]]), spine[0], spine[-1]))
        x0, y0 = (round(v)-half for v in camera.centers[well])
        x0, y0 = max(0, x0), max(0, y0)
        crop = image[y0:y0+2*half, x0:x0+2*half].copy()
        yield crop, [(c, outline-(x0, y0), head-(x0, y0), tail-(x0, y0)) for c, outline, head, tail in objects]


def roboflow_zip(path: Path, task="detect", count=12, names=("Good_Fish", "bad_Fish"), split=(.7, .2)) -> Path:
    """A download as Roboflow makes it: data.yaml, <split>/images and <split>/labels."""
    import zipfile
    about = "train: ../train/images\nval: ../valid/images\ntest: ../test_moved/images\n\n"
    if task == "pose":
        about += "kpt_shape: [2, 3]\nflip_idx: [0, 1]\n"
    about += f"nc: {len(names)}\nnames: {list(names)}\n\nroboflow:\n  workspace: lab\n  license: CC BY 4.0\n"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data.yaml", about)
        z.writestr("README.roboflow.txt", "Provided by a Roboflow user")
        for i, (image, objects) in enumerate(fish_pictures(count)):
            folder = "train" if i < split[0]*count else "valid" if i < sum(split)*count else "test_moved"
            h, w = image.shape[:2]
            lines = []
            for c, outline, head, tail in objects:
                (x1, y1), (x2, y2) = outline.min(0)/(w, h), outline.max(0)/(w, h)
                values = [(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1]
                if task == "segment":
                    values = (outline/(w, h)).reshape(-1).tolist()
                elif task == "pose":
                    values += [head[0]/w, head[1]/h, 2, tail[0]/w, tail[1]/h, 2]
                lines.append(" ".join([str(c), *(f"{v:.6f}" for v in values)]))
            name = f"plate_mp4-{i:04d}_jpg.rf.{i:032x}"
            z.writestr(f"{folder}/images/{name}.jpg", cv2.imencode(".jpg", image)[1].tobytes())
            z.writestr(f"{folder}/labels/{name}.txt", "\n".join(lines))
    return path
