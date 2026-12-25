"""The changes made to images while training: what they are called, their limits, how they look.

Most are done by Ultralytics itself. The group "quality" imitates poor camera images and is
done by Quality below, inside the training process.
"""
from __future__ import annotations

from dataclasses import dataclass
import random

import cv2
import numpy as np


@dataclass(frozen=True)
class Change:
    key: str
    group: str
    default: float
    high: float
    step: float
    decimals: int = 2
    tasks: tuple[str, ...] = ("detect", "segment", "pose")


CHANGES = [
    Change("fliplr", "place", .5, 1, .05), Change("flipud", "place", 0, 1, .05), Change("degrees", "place", 0, 180, 5, 0),
    Change("translate", "place", .1, .9, .05), Change("scale", "place", .5, .9, .05), Change("shear", "place", 0, 45, 1, 0),
    Change("perspective", "place", 0, .001, .0001, 4),
    Change("hsv_h", "color", .015, .5, .005, 3), Change("hsv_s", "color", .7, 1, .05), Change("hsv_v", "color", .4, 1, .05), Change("bgr", "color", 0, 1, .05),
    Change("mosaic", "mix", 1, 1, .05), Change("mixup", "mix", 0, 1, .05), Change("cutmix", "mix", 0, 1, .05),
    Change("copy_paste", "mix", 0, 1, .05, tasks=("segment",)), Change("multi_scale", "mix", 0, .5, .05),
    Change("blur", "quality", 0, 1, .05), Change("noise", "quality", 0, 1, .05), Change("contrast", "quality", 0, 1, .05),
    Change("clahe", "quality", 0, 1, .05), Change("gray", "quality", 0, 1, .05), Change("jpeg", "quality", 0, 1, .05),
]
GROUPS = ("place", "color", "mix", "quality")
QUALITY = tuple(c.key for c in CHANGES if c.group == "quality")
# From above there is no up or down, and light and camera noise vary between experiments.
PRESETS = {
    "standard": {c.key: c.default for c in CHANGES},
    "from_above": {**{c.key: c.default for c in CHANGES}, "flipud": .5, "degrees": 180, "contrast": .2, "blur": .1, "noise": .1},
    "off": {c.key: 0. for c in CHANGES},
}


# ---------------------------------------------------------------- done while training

def blurred(image, strength):
    """Strength 0..1: out of focus, or moved during the exposure."""
    side = 3+2*round(3*strength)
    return cv2.GaussianBlur(image, (side, side), 0)


def moved(image, strength, angle):
    side = 5+2*round(5*strength)
    line = np.zeros((side, side), np.float32)
    line[side//2] = 1
    turned = cv2.warpAffine(line, cv2.getRotationMatrix2D((side/2-.5, side/2-.5), angle, 1), (side, side))
    return cv2.filter2D(image, -1, turned/max(turned.sum(), 1e-6))


def noisy(image, strength, seed):
    noise = np.random.default_rng(seed).normal(0, 4+16*strength, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32)+noise, 0, 255).astype(np.uint8)


def relit(image, contrast, brightness):
    return np.clip((image.astype(np.float32)-127)*contrast+127+brightness, 0, 255).astype(np.uint8)


def local_contrast(image, limit=3.):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(limit, (8, 8)).apply(lab[..., 0].copy())
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def compressed(image, quality):
    return cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])[1], cv2.IMREAD_COLOR)


class Quality:
    """Takes the place of the optional Albumentations step of Ultralytics. Every value is the
    share of images that is changed; how strongly differs from image to image."""
    def __init__(self, chances: dict[str, float], *_, **__):
        self.chances = {k: float(v) for k, v in chances.items() if k in QUALITY and v > 0}

    def __call__(self, labels: dict) -> dict:
        image = labels.get("img")
        if not self.chances or not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            return labels
        for key, chance in self.chances.items():
            if random.random() >= chance:
                continue
            s = random.random()
            if key == "blur":
                image = blurred(image, s) if random.random() < .5 else moved(image, s, random.uniform(0, 180))
            elif key == "noise":
                image = noisy(image, s, random.getrandbits(32))
            elif key == "contrast":
                image = relit(image, random.uniform(.6, 1.4), random.uniform(-40, 40))
            elif key == "clahe":
                image = local_contrast(image, 1+3*s)
            elif key == "gray":
                image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            elif key == "jpeg":
                image = compressed(image, random.uniform(25, 85))
        labels["img"] = np.ascontiguousarray(image)
        return labels


# ---------------------------------------------------------------- pictures for the settings

def show(key: str, value: float, image: np.ndarray, others: list[np.ndarray], box=None) -> np.ndarray:
    """A picture of what a setting does at its strongest. others: three more images of the same
    size; box: an object on the image as x1, y1, x2, y2 in pixels."""
    h, w = image.shape[:2]
    if value <= 0:
        return image

    def warp(matrix):
        return cv2.warpPerspective(image, np.asarray(matrix, float), (w, h), borderValue=(114, 114, 114))

    def about_center(matrix):
        a, b = np.array([[1, 0, w/2], [0, 1, h/2], [0, 0, 1]]), np.array([[1, 0, -w/2], [0, 1, -h/2], [0, 0, 1]])
        return warp(a @ np.asarray(matrix, float) @ b)
    if key == "fliplr":
        return cv2.flip(image, 1)
    if key == "flipud":
        return cv2.flip(image, 0)
    if key == "degrees":
        turn = np.eye(3)
        turn[:2] = cv2.getRotationMatrix2D((0, 0), min(value, 90) if value < 180 else 140, 1)
        return about_center(turn)
    if key == "translate":
        return warp([[1, 0, value*w*.7], [0, 1, value*h*.5], [0, 0, 1]])
    if key == "scale":
        return about_center(np.diag([1-value*.85, 1-value*.85, 1]))
    if key == "shear":
        return about_center([[1, np.tan(np.radians(value)), 0], [0, 1, 0], [0, 0, 1]])
    if key == "perspective":
        strength = value*640/w                      # the setting refers to images of about 640 pixels
        return about_center([[1, 0, 0], [0, 1, 0], [strength, strength*.6, 1]])
    if key.startswith("hsv"):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        if key == "hsv_h":
            hsv[..., 0] = (hsv[..., 0]+value*180) % 180
        else:
            c = 1 if key == "hsv_s" else 2
            hsv[..., c] = np.clip(hsv[..., c]*((1+value) if key == "hsv_s" else (1-value*.8)), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if key == "bgr":
        return image[..., ::-1].copy()
    if key == "mosaic":
        small = [cv2.resize(i, (w-w//2, h-h//2), interpolation=cv2.INTER_AREA) for i in (image, *others[:3])]
        out = np.empty_like(image)
        for part, (y, x) in zip(small, [(0, 0), (0, w//2), (h//2, 0), (h//2, w//2)]):
            out[y:y+part.shape[0], x:x+part.shape[1]] = part[:h-y, :w-x]
        cv2.line(out, (w//2, 0), (w//2, h), (255, 255, 255), 1)
        cv2.line(out, (0, h//2), (w, h//2), (255, 255, 255), 1)
        return out
    if key == "mixup":
        return cv2.addWeighted(image, .5, others[0], .5, 0)
    if key == "cutmix":
        out, cut = image.copy(), (slice(h//4, h*3//4), slice(w*2//5, w*19//20))
        out[cut] = others[0][cut]
        cv2.rectangle(out, (cut[1].start, cut[0].start), (cut[1].stop, cut[0].stop), (255, 255, 255), 1)
        return out
    if key == "copy_paste":
        out = image.copy()
        x1, y1, x2, y2 = (round(v) for v in box or (w*.3, h*.3, w*.6, h*.6))
        part = cv2.flip(image[y1:y2, x1:x2], 1)
        x, y = (w-x2 if abs(w-x2-x1) > (x2-x1)*.6 else min(w-(x2-x1), x1+(x2-x1))), y1
        if part.size and x >= 0:
            out[y:y+part.shape[0], x:x+part.shape[1]] = part[:, :w-x]
            cv2.rectangle(out, (x, y), (x+part.shape[1], y+part.shape[0]), (255, 255, 255), 1)
        return out
    if key == "multi_scale":
        out, small = np.full_like(image, 114), cv2.resize(image, None, fx=1-value, fy=1-value, interpolation=cv2.INTER_AREA)
        out[:small.shape[0], :small.shape[1]] = small
        return out
    if key == "blur":
        return blurred(image, 1)
    if key == "noise":
        return noisy(image, 1, 1)
    if key == "contrast":
        return relit(image, 1.4, 30)
    if key == "clahe":
        return local_contrast(image, 4)
    if key == "gray":
        return cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if key == "jpeg":
        return compressed(image, 12)
    return image


def sample_pictures(side=220) -> list[np.ndarray]:
    """Four wells of the simulated plate, shown until there is a data set."""
    from .camera import DemoCamera
    from .config import CameraConfig
    camera = DemoCamera(CameraConfig(id="demo-1", source="demo-1", width=1280, height=720, fps=30))
    image, half = camera.read()[1], round(camera.pitch*.5)
    found = []
    for x, y in camera.centers[:4]:
        x, y = round(x), round(y)
        found.append(cv2.resize(image[max(0, y-half):y+half, max(0, x-half):x+half], (side, side), interpolation=cv2.INTER_AREA))
    return found
