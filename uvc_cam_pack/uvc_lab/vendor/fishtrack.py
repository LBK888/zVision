"""FishTrack 1.0.0: follows one animal in front of a fixed camera by image analysis alone.

Written in this laboratory. The algorithm is unchanged; only the messages were translated.
Coordinates here are in original input pixels.
"""

import math
from collections import deque
from dataclasses import dataclass

import cv2 as cv
import numpy as np

VERSION = "1.0.0"


@dataclass
class Settings:
    roi: tuple = None  # original x,y,w,h
    seed: tuple = None  # first frame, optional point
    diameter: int = 0  # equivalent diameter in pixels
    minimum: int = 0  # hard bounds, 0 = auto
    maximum: int = 0
    floor: int = 14  # residual noise floor
    trail: float = 5.0  # seconds; 0 = cumulative
    samples: int = 25

    def check(self, w, h):
        if self.roi is None:
            self.roi = (0, 0, w, h)
        x, y, r, s = self.roi
        if min(x, y) < 0 or x + r > w or y + s > h or min(r, s) < 24:
            raise ValueError("The area is smaller than 24 × 24 px")
        if self.seed and not (x <= self.seed[0] < x + r and y <= self.seed[1] < y + s):
            raise ValueError("The starting point must be inside the area")
        if self.diameter == 0:
            self.diameter = max(10, round(min(w, h) * 0.052))
        if not 4 <= self.diameter <= max(w, h):
            raise ValueError("The size of the animal does not fit the area")
        if (
            not 1 <= self.floor <= 180
            or not 3 <= self.samples <= 101
            or not 0 <= self.trail <= 36000
        ):
            raise ValueError("Smallest difference 1–180, background images 3–101")
        if min(self.minimum, self.maximum) < 0 or self.bounds()[0] > self.bounds()[1]:
            raise ValueError("The smallest area must be below the largest area")

    def bounds(self):
        d = self.diameter
        return self.minimum or max(8, int(0.055 * d * d)), self.maximum or int(
            3.25 * d * d
        )


def renyi(signal):
    """Three histogram splits, Renyi orders 1/2, 1 and 2 (ImageJ weighting)."""
    hist = np.bincount(signal.ravel(), minlength=256).astype(float)
    p = hist / hist.sum()
    c = p.cumsum()
    valid = (c > 1e-12) & (c < 1 - 1e-12)
    if not valid.any():
        return int(signal.flat[0])

    def sums(v):
        t = np.cumsum(v)
        return t[valid], (v[::-1].cumsum()[::-1][np.flatnonzero(valid) + 1])

    x = c[valid]
    y = 1 - x
    z = np.flatnonzero(valid)
    a, b = sums(np.sqrt(p))
    t0 = z[np.argmax(2 * np.log(a * b) - np.log(x * y))]
    a, b = sums(-p * np.log(np.maximum(1e-300, p)))
    t1 = z[np.argmax(a / x + b / y + np.log(x * y))]
    a, b = sums(p * p)
    t2 = z[np.argmax(2 * np.log(x * y) - np.log(a * b))]
    i, j, k = sorted(map(int, (t0, t1, t2)))
    weights = (1, 2, 1)
    if j - i <= 5 < k - j:
        weights = (0, 1, 3)
    if k - j <= 5 < j - i:
        weights = (3, 1, 0)
    u, v, w = weights
    omega = c[k] - c[i]
    return int(
        i * (c[i] + omega * u / 4) + j * omega * v / 4 + k * (1 - c[k] + omega * w / 4)
    )


def residual(frame, bg, d):
    # Color change and achromatic change. No assumption that the fish is bright.
    b, g, r = cv.split(cv.absdiff(frame, bg))
    raw = cv.max(b, cv.max(g, r))
    # A spatial opening approximates rolling background subtraction on the residual.
    rad = max(2, round(d))
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (2 * rad + 1,) * 2)
    local = cv.morphologyEx(raw, cv.MORPH_OPEN, kernel)
    diff = cv.subtract(raw, local)
    return cv.GaussianBlur(diff, (3, 3), 0.75)


def ellipse(mask, offset):
    # Binary second moments, area-normalized axes (ImageJ-style equal-area ellipse).
    m = cv.moments(mask, True)
    a = m["m00"]
    cx, cy = m["m10"] / a, m["m01"] / a
    xx = m["mu20"] / a + 1 / 12
    xy = m["mu11"] / a
    yy = m["mu02"] / a + 1 / 12
    delta = math.hypot(xx - yy, 2 * xy)
    ratio = math.sqrt((xx + yy + delta) / max(1e-8, xx + yy - delta))
    major = math.sqrt(4 * a * ratio / math.pi)
    minor = major / ratio
    theta = (math.atan2(2 * xy, xx - yy) / 2) % math.pi
    return np.array([cx, cy]) + offset, major, minor, theta


@dataclass
class Object:
    center: np.ndarray
    box: tuple
    mask: np.ndarray
    area: int
    major: float
    minor: float
    theta: float
    circ: float
    solid: float
    contrast: float
    color: np.ndarray
    edge: bool
    threshold: int
    raw_threshold: int
    quality: float = 0.0
    heading: float = None
    head: np.ndarray = None
    pose: str = "uncertain"
    head_score: float = 0.0
    status: str = "measured"

    @property
    def aspect(self):
        return self.major / self.minor


def candidates(img, back, signal, offset, settings, local):
    low, high = settings.bounds()
    d = settings.diameter
    raw = renyi(signal)
    # Limit unstable thresholds when the fish is only a tiny part of the search image.
    floor = settings.floor
    threshold = int(
        np.clip(
            raw,
            floor if local else round(1.4 * floor),
            max(floor + 2, round(floor * (1.60 if local else 2.15))),
        )
    )
    bw = cv.threshold(signal, threshold, 255, cv.THRESH_BINARY)[1]
    k = max(1, round(d / 35))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * k + 1,) * 2)
    bw = cv.morphologyEx(bw, cv.MORPH_CLOSE, kernel)
    _n, labels, stats, _ = cv.connectedComponentsWithStats(bw)
    H, W = bw.shape
    valid = np.flatnonzero((stats[:, 4] >= low * 0.75) & (stats[:, 4] <= high))
    for i in valid:
        if i == 0:
            continue
        x, y, w, h, count = map(int, stats[i])
        if min(w, h) < 3 or max(w, h) > 5 * d:
            continue
        sl = np.s_[y : y + h, x : x + w]
        mask = (labels[sl] == i).astype(np.uint8)
        contour = max(
            cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0],
            key=cv.contourArea,
        )
        per = cv.arcLength(contour, True)
        circ = min(1.0, 4 * math.pi * cv.contourArea(contour) / max(1, per**2))
        solid = cv.contourArea(contour) / max(1, cv.contourArea(cv.convexHull(contour)))
        if circ < 0.10 or solid < (0.43 if local else 0.60):
            continue
        cv.drawContours(mask, [contour], 0, 1, -1)
        area = cv.countNonZero(mask)
        if not low <= area <= high or count < area * 0.58:
            continue
        ox = x + offset[0]
        oy = y + offset[1]
        center, major, minor, theta = ellipse(mask, (ox, oy))
        if major / minor > 10:
            continue
        contrast = cv.mean(signal[sl], mask)[0]
        delta = np.subtract(cv.mean(img[sl], mask)[:3], cv.mean(back[sl], mask)[:3])
        color = delta / max(1, np.linalg.norm(delta))
        edge = x == 0 or y == 0 or x + w == W or y + h == H
        yield Object(
            center,
            (ox, oy, w, h),
            mask,
            area,
            major,
            minor,
            theta,
            circ,
            solid,
            contrast,
            color,
            edge,
            threshold,
            raw,
        )


class Tracker:
    def __init__(self, settings, bg, fps):
        self.cfg = settings
        self.bg = bg
        self.fps = fps
        self.pos = None
        self.vel = np.zeros(2)
        self.color = None
        self.lost = 0
        self.areas = deque(maxlen=round(max(25, 3 * fps)))
        self.lengths = deque(maxlen=self.areas.maxlen)
        self.last_dir = None
        self.dir_age = 0
        self.step = 0

    def crop(self, point):
        x, y, w, h = self.cfg.roi
        if point is None:
            return (x, y, w, h)
        size = max(30, round(self.cfg.diameter * (5 + min(self.lost, 3))))
        a = min(size, w)
        b = min(size, h)
        return (
            max(x, min(x + w - a, round(point[0] - a / 2))),
            max(y, min(y + h - b, round(point[1] - b / 2))),
            a,
            b,
        )

    def find(self, frame, rect, pred, local):
        x, y, w, h = rect
        rx, ry, _, _ = self.cfg.roi
        img = frame[y : y + h, x : x + w]
        back = self.bg[y - ry : y - ry + h, x - rx : x - rx + w]
        d = self.cfg.diameter
        diff = residual(img, back, d)
        target = np.percentile(self.areas, 65) if self.areas else 0.785 * d * d
        best = None
        best_value = -1e9
        for obj in candidates(img, back, diff, (x, y), self.cfg, local):
            a = obj.area
            distance = 0 if pred is None else np.linalg.norm(obj.center - pred)
            gate = max(12, d * max(0.90, 25 / self.fps) * (1 + 0.42 * self.lost))
            if self.pos is None and pred is not None:
                gate = max(gate, 1.7 * d)
            if pred is not None and distance > gate:
                continue
            similarity = (
                float(obj.color @ self.color) if self.color is not None else 1.0
            )
            if self.color is not None and similarity < 0.12:
                continue
            if (
                self.pos is None
                and pred is None
                and a < 0.25 * d * d
                and not self.cfg.minimum
            ) and obj.contrast < self.cfg.floor * 2:
                continue
            # Area is only a soft prior. A small foreshortened body can still win.
            area_cost = abs(math.log(a / target))
            if a < target and local:
                area_cost *= 0.30
            if obj.contrast < self.cfg.floor * 1.13:
                continue
            shape = (min(obj.aspect, 3) - 1) / 2
            intensity = min(1.0, obj.contrast / (3 * self.cfg.floor))
            value = (
                1.9 * obj.solid
                + 0.52 * shape
                + 0.74 * intensity
                - 0.52 * area_cost
                - 2.5 * distance / gate
                - 0.86 * obj.edge
                + 1.1 * similarity
            )
            if self.pos is None and pred is None:
                roi_center = np.array([x + w / 2, y + h / 2])
                value -= 0.48 * np.linalg.norm(obj.center - roi_center) / max(w, h)
            obj.quality = float(
                np.clip(
                    0.32 * obj.solid
                    + 0.22 * intensity
                    + 0.19 * max(0, similarity)
                    + 0.27 * (1 - min(1, distance / gate))
                    - 0.24 * obj.edge
                    - 0.09 * area_cost,
                    0,
                    1,
                )
            )
            if value > best_value:
                best_value = value
                best = obj
        return best

    def pose(self, obj, frame, movement):
        # A nearly round silhouette cannot resolve either end of the body.
        d = self.cfg.diameter
        ref = np.percentile(self.lengths, 70) if self.lengths else 1.7 * d
        area_ref = np.percentile(self.areas, 65) if self.areas else 0.785 * d * d
        self.dir_age += 1
        if obj.aspect < 1.85 or obj.major < 0.49 * ref or obj.area < 0.24 * area_ref:
            obj.pose = "short"
            return
        if obj.edge or obj.quality < 0.55:
            return
        axis = np.array([math.cos(obj.theta), math.sin(obj.theta)])
        x, y, w, h = obj.box
        yy, xx = np.nonzero(obj.mask)
        along = (xx + x - obj.center[0]) * axis[0] + (yy + y - obj.center[1]) * axis[1]
        u = (along - along.min()) / max(1, np.ptp(along))
        # Compare integrated widths near both ends and dark eye-like detail.
        lo = u < 0.30
        hi = u > 0.70
        width = float(np.clip((hi.sum() - lo.sum()) / (0.20 * len(u)), -1, 1))
        grey = cv.cvtColor(frame[y : y + h, x : x + w], cv.COLOR_BGR2GRAY)
        dark = cv.subtract(
            cv.GaussianBlur(grey, (0, 0), max(1.0, obj.minor * 0.16)), grey
        )[yy, xx]
        eye = float(
            np.clip(
                (np.percentile(dark[hi], 97) - np.percentile(dark[lo], 97)) / 18, -1, 1
            )
        )
        speed = float(np.clip(movement @ axis / max(1, d * 0.09), -1, 1))
        old = 0
        if self.last_dir is not None and self.dir_age <= max(2, self.fps * 0.16):
            old = float(self.last_dir @ axis)
        vote = 0.49 * width + 0.24 * eye + 0.27 * speed + 0.21 * old
        obj.head_score = min(1.0, abs(vote))
        if abs(vote) < 0.15:
            return
        axis *= 1 if vote > 0 else -1
        obj.heading = math.degrees(math.atan2(axis[1], axis[0])) % 360
        end = u >= 0.88 if vote > 0 else u <= 0.12
        obj.head = np.array([xx[end].mean() + x, yy[end].mean() + y])
        obj.pose = "side" if abs(vote) >= 0.39 else "weak"
        self.last_dir = axis
        self.dir_age = 0

    def update(self, frame):
        d = self.cfg.diameter
        hold = max(3, round(0.4 * self.fps))
        pred = None
        if self.pos is not None and self.lost < hold:
            pred = self.pos + self.vel * min(self.lost + 1, 3)
        elif self.pos is None and self.cfg.seed and self.step < hold:
            pred = np.array(self.cfg.seed)
        obj = self.find(frame, self.crop(pred), pred, pred is not None)
        if obj and pred is None:
            # Coarse localization replaces TrackMate, then measure in a 5D window.
            fine = self.find(frame, self.crop(obj.center), obj.center, True)
            if fine and np.linalg.norm(fine.center - obj.center) < d:
                obj = fine
        self.step += 1
        if obj is None:
            self.lost += 1
            self.dir_age += 1
            if self.lost >= hold:
                self.vel[:] = 0
                self.last_dir = None
            return None
        if self.lost:
            obj.status = "reacquired"
        if self.pos is not None and self.lost < hold:
            move = (obj.center - self.pos) / (1 + self.lost)
            self.vel = 0.55 * self.vel + 0.45 * move
        else:
            self.vel[:] = 0
        self.pose(obj, frame, self.vel)
        if obj.pose != "short" and not obj.edge and obj.quality > 0.6:
            self.lengths.append(obj.major)
            self.areas.append(obj.area)
        if self.color is None or (
            not obj.edge and obj.quality > 0.65 and obj.pose != "short"
        ):
            self.color = (
                obj.color
                if self.color is None
                else 0.96 * self.color + 0.04 * obj.color
            )
            self.color /= max(0.01, np.linalg.norm(self.color))
        self.pos = obj.center
        self.lost = 0
        return obj
