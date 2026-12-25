"""One animal per area in front of a fixed camera, without a model (FishTrack).

The background is the median of images from the whole recording. The animal is what differs
from it; the position, color and size of the last images decide between several candidates.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math

import cv2
import numpy as np

from .config import AnalysisConfig
from .vendor import fishtrack

LABEL = "object"
MEMORY = 400_000_000            # bytes for the background images of all areas together
# The same columns as the reports of FishTrack 1.0, so existing evaluations keep working.
FIELDS = ["status", "x_px", "y_px", "area_px2", "pose", "head_deg", "head_x_px", "head_y_px", "head_score", "track_score", "bbox_x", "bbox_y",
          "bbox_w", "bbox_h", "ellipse_cx", "ellipse_cy", "major_px", "minor_px", "axis_deg", "major_x1", "major_y1", "major_x2", "major_y2",
          "circularity", "solidity", "edge", "threshold", "renyi_raw", "contrast"]


class SingleObjectFinder:
    provenance = [{"algorithm": "FishTrack", "version": fishtrack.VERSION, "names": {0: LABEL}}]
    device = "cpu"

    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.images: dict[str, list[np.ndarray]] = {}
        self.backgrounds: dict[str, np.ndarray] = {}
        self.trackers: dict[str, fishtrack.Tracker] = {}
        self.counts: dict[str, Counter] = {}

    def samples(self, frames: int, image_bytes: int) -> list[int]:
        """Evenly spaced images for the background, as many as the memory allows."""
        if frames < 3:
            raise ValueError("At least 3 images are needed to find the background")
        count = min(self.config.single_samples, max(3, int(MEMORY//max(1, image_bytes))))
        return np.linspace(0, frames-1, min(frames, count), dtype=int).tolist()

    def learn(self, stream: str, image: np.ndarray) -> None:
        self.images.setdefault(stream, []).append(image)

    def ready(self, fps: float) -> None:
        for stream, images in self.images.items():
            if len(images) < 3:
                continue
            background = np.empty_like(images[0])
            for top in range(0, len(background), 48):
                background[top:top+48] = np.median(np.stack([i[top:top+48] for i in images]), axis=0)
            self.backgrounds[stream] = background
            self.trackers[stream] = fishtrack.Tracker(self.settings(images, background), background, fps)
            self.counts[stream] = Counter()
        self.images.clear()

    def settings(self, images: list[np.ndarray], background: np.ndarray) -> fishtrack.Settings:
        a = self.config
        height, width = background.shape[:2]
        chosen = fishtrack.Settings(diameter=a.single_diameter_px, minimum=a.single_min_area_px2, maximum=a.single_max_area_px2,
                                    floor=a.single_difference, samples=a.single_samples)
        chosen.check(width, height)
        if not a.single_diameter_px:
            # FishTrack guesses 5.2 % of the image. In a cell the animal can be much smaller
            # or larger, so the guess is replaced by what is seen on the background images.
            best = []
            for factor in (1, 2, 4, .5):
                guess = replace(chosen, diameter=max(4, round(chosen.diameter*factor)))
                areas = [found.area for image in images if (found := self.look(image, background, guess)) is not None]
                if len(areas) > 1.2*len(best):
                    best = areas
                if len(best) >= .8*len(images):
                    break
            if len(best) >= 3:
                measured = round(math.sqrt(4*float(np.median(best))/math.pi))
                chosen.diameter = min(max(width, height), max(4, measured))
        return chosen

    @staticmethod
    def look(image, background, settings):
        """The best candidate of one image alone."""
        return fishtrack.Tracker(settings, background, 1.).update(image)

    def find(self, stream: str, image: np.ndarray, alone=False) -> list[dict]:
        tracker = self.trackers.get(stream)
        if tracker is None:
            return []
        found = self.look(image, self.backgrounds[stream], tracker.cfg) if alone else tracker.update(image)
        count = self.counts[stream]
        count["images"] += 1
        if found is None:
            count["lost"] += 1
            return []
        count[found.status] += 1
        return [as_detection(found)]

    def report(self, stream: str) -> dict:
        count = self.counts.get(stream, Counter())
        return {"animals": 1, "chosen": "single", "differences": {}, "images": count["images"], "lost": count["lost"],
                "found_again": count["reacquired"], "size_px": self.trackers[stream].cfg.diameter if stream in self.trackers else None}


def as_detection(o: fishtrack.Object) -> dict:
    x, y, w, h = o.box
    contour = max(cv2.findContours(o.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea).reshape(-1, 2)+[x, y]
    axis = .5*o.major*np.array([math.cos(o.theta), math.sin(o.theta)])
    head = (None, None) if o.head is None else tuple(map(float, o.head))
    values = [o.status, *map(float, o.center), int(o.area), o.pose, o.heading, *head, o.head_score, o.quality, x, y, w, h, *map(float, o.center),
              o.major, o.minor, math.degrees(o.theta), *map(float, o.center-axis), *map(float, o.center+axis), o.circ, o.solid, int(o.edge),
              o.threshold, o.raw_threshold, o.contrast]
    return {"label": LABEL, "class_id": 0, "bbox": [float(x), float(y), float(x+w), float(y+h)], "confidence": float(o.quality),
            "model": "FishTrack", "positive": True, "task": "segment", "polygon": contour.tolist(), "area_px2": int(o.area), "mask_bits": None,
            "keypoint_labels": None if o.head is None else ["head"], "keypoints": None if o.head is None else [[*head, float(min(1., o.head_score))]],
            "single": {k: float(v) if isinstance(v, np.floating) else v for k, v in zip(FIELDS, values)}}
