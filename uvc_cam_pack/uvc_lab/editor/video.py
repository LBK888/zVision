"""Frame access: a decode thread that always serves the newest request first."""
from __future__ import annotations

import threading
from collections import OrderedDict

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage

from .model import Arena
from .text import say


def to_qimage(image: np.ndarray) -> QImage:
    image = np.ascontiguousarray(image)
    h, w = image.shape[:2]
    return QImage(image.data, w, h, w * 3, QImage.Format.Format_BGR888).copy()


class FrameReader(QThread):
    """Subclasses set n, fps, w and h, and implement _decode."""
    ready = pyqtSignal(int, QImage)

    def __init__(self, cache_mb: int = 500):
        super().__init__()
        self.n, self.fps, self.w, self.h = 0, 30.0, 0, 0
        self.cache_mb = cache_mb
        self._cache: OrderedDict[int, QImage] = OrderedDict()
        self._want: int | None = None
        self._stop = False
        self._cond = threading.Condition()

    @property
    def capacity(self) -> int:
        return max(8, self.cache_mb * 2**20 // max(1, self.w * self.h * 3))

    @property
    def play_fps(self) -> float:
        """Time-lapse recordings would otherwise play one frame every few minutes."""
        return self.fps if self.fps >= 5 else 10.0

    def _decode(self, f: int) -> QImage | None:
        raise NotImplementedError

    def release(self) -> None:
        pass

    def request(self, frame: int) -> QImage | None:
        """Cached image right away, else None and `ready` fires once it is decoded."""
        with self._cond:
            img = self._cache.get(frame)
            if img is not None:
                self._cache.move_to_end(frame)
            self._want = frame                # also steers read-ahead when it was cached
            self._cond.notify()
            return img

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        self.wait()
        self.release()

    def run(self) -> None:
        ahead: list[int] = []
        while True:
            with self._cond:
                while self._want is None and not ahead and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                if self._want is not None:
                    f, self._want, wanted = self._want, None, True
                    ahead = [k for k in range(f + 1, min(f + 9, self.n)) if k not in self._cache]
                    if f in self._cache:
                        continue
                else:
                    f, wanted = ahead.pop(0), False
            img = self._decode(f)
            if img is None:
                continue
            with self._cond:
                self._cache[f] = img
                while len(self._cache) > self.capacity:
                    self._cache.popitem(last=False)
            if wanted:
                self.ready.emit(f, img)


class VideoReader(FrameReader):
    def __init__(self, path: str, cache_mb: int = 500):
        super().__init__(cache_mb)
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise ValueError(say("cannot_open", path=path))
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._pos = 0

    def release(self) -> None:
        self.cap.release()

    def _decode(self, f: int) -> QImage | None:
        if not 0 <= f - self._pos <= 12:         # short hops are cheaper read than sought
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            self._pos = f
        while self._pos < f:
            self.cap.grab()
            self._pos += 1
        ok, im = self.cap.read()
        self._pos += 1
        return to_qimage(im) if ok else None


# Well radius as a share of the shorter image side: 1-6, 12-24, 24-48 and 48-96 well plates.
WELL_SIZES = ((.17, .56, 512), (.09, .2, 512), (.045, .1, 1024), (.022, .05, 1400))


def lattice(circles: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """(x of columns, y of rows, radius, share of cells seen) if the circles form a regular plate."""
    if len(circles) < 2:
        return None
    r = float(np.median(circles[:, 2]))

    def lines(values):
        values = np.sort(values)
        return [g for g in np.split(values, np.flatnonzero(np.diff(values) > r * .8) + 1)]
    axes = []
    for k in (0, 1):
        groups = lines(circles[:, k])
        most = max(len(g) for g in groups)
        axes.append(np.array([np.median(g) for g in groups if len(g) >= max(1, .4 * most)]))
    pitches = [np.diff(a) for a in axes if len(a) > 1]
    if not pitches:
        return None
    pitch = float(np.median(np.concatenate(pitches)))
    if pitch < 1.8 * r or pitch > 3.2 * r or any((np.abs(p - pitch) > .14 * pitch).any() for p in pitches):
        return None
    xs, ys = axes
    near = (np.abs(circles[:, 0:1] - xs) < .2 * pitch).any(1) & (np.abs(circles[:, 1:2] - ys) < .2 * pitch).any(1)
    seen = {(int(np.abs(ys - c[1]).argmin()), int(np.abs(xs - c[0]).argmin())) for c in circles[near]}
    return xs, ys, r, len(seen) / (len(xs) * len(ys)) - (~near).mean()


def find_wells(images: list[np.ndarray]) -> list[Arena]:
    """
    Circular wells from the median of a few frames, named row by row. The median
    removes the animals, so only the plate is left for the circle search. Plates are
    regular: a well too dark to see is added where the others say it must be.
    """
    grays = [im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    if not grays:
        return []
    bg = np.median(grays, axis=0).astype(np.uint8)
    best, single = None, None
    for low, high, width in WELL_SIZES:
        s = min(1., width / bg.shape[1])
        small = cv2.medianBlur(cv2.resize(bg, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), 5)
        small = cv2.createCLAHE(2., (8, 8)).apply(small)
        side = min(small.shape)
        for votes in (45, 40, 34, 27):
            found = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, 1.2, minDist=side * low * 1.75, param1=80, param2=votes,
                                     minRadius=max(4, int(side * low)), maxRadius=int(side * high))
            if found is None:
                continue
            c = found[0][:400] / s
            c = c[np.abs(c[:, 2] - np.median(c[:, 2])) < .2 * np.median(c[:, 2])]      # one plate has one well size
            if low > .1 and single is None and votes >= 40 and found[0][0][2] > .36 * side:
                single = found[0][0] / s                # strongest circle first: one dish fills the image
            plate = lattice(c)
            if plate is None or plate[3] < .7:
                continue
            xs, ys, r, seen = plate
            if min(xs[0], ys[0], bg.shape[1] - xs[-1], bg.shape[0] - ys[-1]) < .5 * r:
                continue                                # arcs at the border, not wells
            area = len(xs) * len(ys) * np.pi * r * r / bg.size
            if best is None or seen * area > best[0]:
                best = seen * area, xs, ys, r
    if best is not None and best[0] > .12:
        _, xs, ys, r = best
        # Reflections inside one large dish can look like a small plate.
        if single is not None and all(np.hypot(x - single[0], y - single[1]) < single[2] for x in xs for y in ys):
            best = None
    if best is not None and best[0] > .12:
        return [Arena(float(x), float(y), r, f"W{i + 1}") for i, (y, x) in enumerate((y, x) for y in ys for x in xs)]
    return [] if single is None else [Arena(float(single[0]), float(single[1]), float(single[2]), "W1")]


def detect_wells(path: str, samples: int = 9) -> list[Arena]:
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    images = []
    for f in np.linspace(0, max(0, n - 10), samples).astype(int).tolist():
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if ok:
            images.append(im)
    cap.release()
    return find_wells(images)
