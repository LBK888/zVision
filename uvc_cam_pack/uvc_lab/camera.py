"""Camera negotiation reports evidence; advertised modes are never measured FPS."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from copy import deepcopy
import json
import os
import platform
import re
import shutil
import subprocess
import time
from typing import Callable

import cv2
import numpy as np

from .config import CameraConfig


def run_tool(args: list[str], timeout: float = 15) -> str:
    result = subprocess.run(args, capture_output=True, timeout=timeout,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    return (result.stdout + result.stderr).decode("utf-8", errors="replace")


def backend_id(name: str = "auto") -> int:
    return {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "v4l2": cv2.CAP_V4L2,
            "avfoundation": cv2.CAP_AVFOUNDATION, "auto": cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY}[name]


@dataclass(frozen=True)
class CameraMode:
    width: int
    height: int
    fps: float
    fourcc: str
    evidence: str = "advertised"
    min_fps: float | None = None


def parse_dshow_modes(output: str) -> list[CameraMode]:
    found = set()
    modes = []
    for line in output.splitlines():
        codec = re.search(r"(?:vcodec|pixel_format)=([^ ]+)", line)
        if not codec:
            continue
        fourcc = {"mjpeg": "MJPG", "yuyv422": "YUY2", "uyvy422": "UYVY", "nv12": "NV12",
                  "rgb24": "RGB3", "bgr24": "BGR3", "h264": "H264", "hevc": "HEVC"}.get(codec[1].lower())
        if not fourcc:
            continue
        endpoints = re.findall(r"s=(\d+)x(\d+)\s+fps=([\d.]+)", line)
        for w, h, fps in endpoints:
            key = int(w), int(h), float(fps), fourcc
            if key not in found:
                found.add(key)
                modes.append(CameraMode(*key, min_fps=float(endpoints[0][2])))
    return sorted(modes, key=lambda m: (m.width*m.height, m.fps, m.fourcc), reverse=True)


def parse_v4l2_modes(output: str) -> list[CameraMode]:
    modes, fourcc, size = [], None, None
    for line in output.splitlines():
        match = re.search(r"\[\d+\]: '(.{4})'", line)
        if match:
            fourcc = match[1]
        match = re.search(r"Size: Discrete (\d+)x(\d+)", line)
        if match:
            size = tuple(map(int, match.groups()))
        match = re.search(r"\(([\d.]+) fps\)", line)
        if match and fourcc and size:
            modes.append(CameraMode(*size, float(match[1]), fourcc))
    return list(dict.fromkeys(modes))


def discover_cameras() -> list[dict]:
    try:
        from cv2_enumerate_cameras import enumerate_cameras
        api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        return [{"source": c.index, "name": c.name, "device_path": getattr(c, "path", ""),
                 "backend": "dshow" if os.name == "nt" else "auto"} for c in enumerate_cameras(api)]
    except ImportError:
        pass
    if os.name == "nt" and shutil.which("ffmpeg"):
        output = run_tool(["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"])
        names = re.findall(r'"([^"]+)" \(video\)', output)
        return [{"source": i, "name": name, "device_path": "", "backend": "dshow"} for i, name in enumerate(names)]
    if platform.system() == "Linux":
        from pathlib import Path
        return [{"source": str(p), "name": p.name, "device_path": str(p), "backend": "v4l2"}
                for p in sorted(Path("/dev").glob("video*"))]
    # This is an explicit fallback. Running in a subprocess bounds slow drivers.
    devices = []
    for index in range(8):
        cap = cv2.VideoCapture(index, backend_id())
        if cap.isOpened():
            devices.append({"source": index, "name": f"Camera {index}", "device_path": "", "backend": "auto"})
        cap.release()
    return devices


def enumerate_modes(config: CameraConfig) -> tuple[list[CameraMode], str]:
    if str(config.source).startswith("demo"):
        return [CameraMode(1280, 720, 30, "MJPG", "simulation"), CameraMode(1920, 1080, 22, "MJPG", "simulation"),
                CameraMode(3264, 2448, 10, "MJPG", "simulation")], "simulation"
    if os.name == "nt" and shutil.which("ffmpeg"):
        device = config.device_path or config.name
        if device.startswith("\\\\?\\"):
            device = "@device_pnp_"+device
        device = device.replace("@device:pnp:", "@device_pnp_")
        output = run_tool(["ffmpeg", "-hide_banner", "-list_options", "true", "-f", "dshow", "-i", f"video={device}"])
        modes = parse_dshow_modes(output)
        if modes:
            return modes, output
    if platform.system() == "Linux" and shutil.which("v4l2-ctl"):
        device = str(config.source) if isinstance(config.source, str) else f"/dev/video{config.source}"
        output = run_tool(["v4l2-ctl", "-d", device, "--list-formats-ext"])
        modes = parse_v4l2_modes(output)
        if modes:
            return modes, output
    # Read-back verification rather than presenting common modes as capabilities.
    modes = []
    cap = cv2.VideoCapture(config.source, backend_id(config.backend))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {config.id}")
        for w, h in [(640, 480), (1280, 720), (1280, 800), (1600, 1200), (1920, 1080), (2592, 1944), (3264, 2448)]:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*config.fourcc))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, config.fps)
            ok, frame = cap.read()
            if ok and frame.shape[:2] == (h, w):
                mode = CameraMode(w, h, cap.get(cv2.CAP_PROP_FPS) or config.fps, config.fourcc, "probe-readback")
                if mode not in modes:
                    modes.append(mode)
    finally:
        cap.release()
    return modes, "Fallback probe: this is a verified subset, not a complete driver mode enumeration."


class DemoCamera:
    """A six-well plate on a light table with three small fish per well, each in a slightly different color.
    The fish never touch, so there is no doubt about which one is which."""
    COLORS = (40, 74, 132), (128, 78, 44), (50, 108, 60)        # brown, blue, green (BGR)
    LENGTH = .085               # of a fish, as a share of the distance between wells
    LIGHT = 222                 # of the well floor

    def __init__(self, config: CameraConfig):
        self.config = config
        self.index = 0
        self.deadline = time.monotonic()
        self.report = {"simulation": True, "width": config.width, "height": config.height, "fps": config.fps,
                       "fourcc": config.fourcc, "controls": {}, "warnings": []}
        self.phase = sum(map(ord, config.id))*.7                # every camera shows something else
        w, h = config.width, config.height
        self.pitch = min(.94*w/3, .92*h/2)                      # wells are as far apart across as down, like in real plates
        self.centers = [(w/2+(c-1)*self.pitch, h/2+(r-.5)*self.pitch) for r in range(2) for c in range(3)]
        self.plate = self.draw_plate()

    def draw_plate(self):
        w, h, pitch, light = self.config.width, self.config.height, self.pitch, self.LIGHT
        image = np.full((h, w, 3), light-66, np.uint8)
        left, top = round(w/2-1.5*pitch), round(h/2-pitch)
        cv2.rectangle(image, (left, top), (w-left, h-top), (light-38,)*3, -1)
        for x, y in self.centers:
            center = round(x), round(y)
            for radius, shade in ((.44, light-14), (.415, light-34), (.375, light)):        # rim, wall and floor
                cv2.circle(image, center, round(pitch*radius), (shade,)*3, -1, cv2.LINE_AA)
            cv2.circle(image, center, round(pitch*.44), (light-120,)*3, max(1, round(pitch*.008)), cv2.LINE_AA)
        image = cv2.GaussianBlur(image, (0, 0), max(.6, pitch*.0025)).astype(np.float32)
        image += np.linspace(-9, 9, w, dtype=np.float32)[None, :, None]                     # uneven light and a little grain
        image += np.random.default_rng(1).normal(0, 1.6, (h, w, 1)).astype(np.float32)
        return np.clip(image, 0, 255).astype(np.uint8)

    def animals(self, seconds):
        """(well, number, spine from head to tail in pixels) of every fish."""
        for well, (cx, cy) in enumerate(self.centers):
            for k in range(3):
                shift = self.phase+1.7*well+2.3*k
                turn = (1 if well % 2 else -1)

                def place(t):
                    angle = turn*.32*t+2*np.pi*k/3+.38*np.sin(.41*t+shift)
                    r = self.pitch*(.22+.085*np.sin(.53*t+shift))
                    return np.array([cx+r*np.cos(angle), cy+r*np.sin(angle)])
                head, before = place(seconds), place(seconds-.05)
                along = (before-head)/max(1e-9, np.hypot(*(before-head)))
                across = np.array([-along[1], along[0]])
                s = np.linspace(0, 1, 12)[:, None]
                beat = .12*s**2*np.sin(9*seconds+shift-4*s)     # the tail beats
                yield well, k, head+self.pitch*self.LENGTH*(s*along+beat*across)

    def draw_fish(self, image, spine, color):
        """Two dark eyes, a tinted body and a thin, almost transparent tail. Drawn four times larger, then reduced."""
        length, zoom = self.pitch*self.LENGTH, 4
        x0, y0 = np.floor(spine.min(0)-.15*length-2).astype(int)
        x1, y1 = np.ceil(spine.max(0)+.15*length+2).astype(int)
        patch = image[y0:y1, x0:x1]
        large = cv2.resize(patch, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
        points = (spine-(x0, y0))*zoom
        for i in reversed(range(len(points)-1)):
            part = i/(len(points)-1)
            solid, width = (.72, .13-.10*part) if part < .4 else (.5-.32*part, .055-.03*part)
            shade = tuple(round(solid*c+(1-solid)*self.LIGHT) for c in color)
            cv2.line(large, np.round(points[i]).astype(int).tolist(), np.round(points[i+1]).astype(int).tolist(), shade,
                     max(1, round(width*length*zoom)), cv2.LINE_AA)
        along = (points[1]-points[0])/max(1e-9, np.hypot(*(points[1]-points[0])))
        for side in (-1, 1):
            eye = points[0]+length*zoom*(.03*along+side*.075*np.array([-along[1], along[0]]))
            cv2.circle(large, np.round(eye).astype(int).tolist(), max(1, round(.05*length*zoom)), (22, 24, 24), -1, cv2.LINE_AA)
        patch[:] = cv2.resize(large, (x1-x0, y1-y0), interpolation=cv2.INTER_AREA)

    def read(self):
        wait = self.deadline-time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self.deadline = max(self.deadline+1/self.config.fps, time.monotonic())
        self.index += 1
        image = self.plate.copy()
        for _, k, spine in self.animals(self.index/self.config.fps):
            self.draw_fish(image, spine, self.COLORS[k])
        size = max(.35, self.config.height/1500)
        cv2.putText(image, f"SIMULATION / {self.config.id} / {self.index}", (round(12*size), round(26*size)), cv2.FONT_HERSHEY_SIMPLEX,
                    size, (60, 66, 62), max(1, round(size)), cv2.LINE_AA)
        return True, image

    def release(self):
        pass

    def control_snapshot(self):
        return {"simulation": True}


def open_camera(config: CameraConfig):
    if str(config.source).startswith("demo"):
        return DemoCamera(config)
    source = config.source
    if os.name == "nt" and config.device_path:
        from cv2_enumerate_cameras import enumerate_cameras
        candidates = enumerate_cameras(backend_id(config.backend))
        matched = [c for c in candidates if getattr(c, "path", "").casefold() == config.device_path.casefold()]
        if len(matched) != 1:
            raise RuntimeError(f"Saved physical device unavailable or ambiguous: {config.id}")
        source = matched[0].index
    cap = cv2.VideoCapture(source, backend_id(config.backend))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open {config.id}: {config.source}")
    report = {"simulation": False, "backend": cap.getBackendName(), "resolved_source": source,
              "device_path": config.device_path, "controls": {}, "warnings": []}
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*config.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
        cap.set(cv2.CAP_PROP_FPS, config.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        is_v4l = "V4L" in report["backend"]
        auto_on = config.auto_exposure_on if config.auto_exposure_on is not None else (3 if is_v4l else .75)
        auto_off = config.auto_exposure_off if config.auto_exposure_off is not None else (1 if is_v4l else .25)
        ae, af, awb = (False, False, False) if config.scientific_lock else (config.auto_exposure, config.auto_focus, config.auto_white_balance)
        settings = [("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE, auto_on if ae else auto_off),
                    ("auto_focus", cv2.CAP_PROP_AUTOFOCUS, float(af)),
                    ("auto_white_balance", cv2.CAP_PROP_AUTO_WB, float(awb))]
        if not ae:
            settings.extend([("exposure", cv2.CAP_PROP_EXPOSURE, config.exposure), ("gain", cv2.CAP_PROP_GAIN, config.gain)])
        if not af:
            settings.append(("focus", cv2.CAP_PROP_FOCUS, config.focus))
        if not awb:
            settings.append(("white_balance", cv2.CAP_PROP_WB_TEMPERATURE, config.white_balance))
        for name, prop, value in settings:
            accepted = cap.set(prop, value)
            actual = cap.get(prop)
            verified = accepted and abs(actual-value) <= max(.01, abs(value)*.01)
            report["controls"][name] = {"requested": value, "set_accepted": accepted, "readback": actual, "verified": verified}
            if not verified:
                report["warnings"].append(f"{name}: requested {value}, readback {actual}, accepted={accepted}")
        report.update(width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                      fps=cap.get(cv2.CAP_PROP_FPS), fourcc=decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC)))
        if (report["width"], report["height"]) != (config.width, config.height):
            raise RuntimeError(f"{config.id}: driver substituted resolution {report['width']}x{report['height']}")
        if report["fourcc"] != config.fourcc:
            report["warnings"].append(f"Pixel format substituted: {config.fourcc} -> {report['fourcc']}")
        if config.strict_controls and report["warnings"]:
            raise RuntimeError("Unverified camera settings: "+"; ".join(report["warnings"]))
        return OpenCVCamera(cap, report)
    except BaseException:
        cap.release()
        raise


def decode_fourcc(value: float) -> str:
    v = int(value)
    return "".join(chr((v >> (8*i)) & 255) for i in range(4))


class OpenCVCamera:
    def __init__(self, cap, report):
        self.cap, self.report = cap, report

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()

    def control_snapshot(self):
        properties = {"exposure": cv2.CAP_PROP_EXPOSURE, "gain": cv2.CAP_PROP_GAIN,
                      "focus": cv2.CAP_PROP_FOCUS, "white_balance": cv2.CAP_PROP_WB_TEMPERATURE,
                      "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE, "auto_focus": cv2.CAP_PROP_AUTOFOCUS,
                      "auto_white_balance": cv2.CAP_PROP_AUTO_WB}
        return {key: self.cap.get(prop) for key, prop in properties.items()}


def measure_camera(config: CameraConfig, seconds: float = 8, stop: Callable[[], bool] = lambda: False) -> dict:
    cam = open_camera(config)
    try:
        warmup_end = time.monotonic()+config.warmup_s
        stamps = []
        failures = 0
        start = None
        while not stop():
            ok, frame = cam.read()
            now = time.monotonic()
            if now < warmup_end:
                continue
            if start is None:
                start = now
            if ok and frame is not None:
                if frame.shape[:2] != (config.height, config.width):
                    raise RuntimeError("Frame dimensions disagree with selected resolution")
                stamps.append(now)
            else:
                failures += 1
                if failures > 10:
                    raise RuntimeError("Repeated camera read failure")
            if now-start >= seconds:
                break
        if len(stamps) < 2:
            raise RuntimeError("Insufficient frames for benchmark")
        gaps = np.diff(stamps)
        fps = (len(stamps)-1)/(stamps[-1]-stamps[0])
        return {"camera": config.id, "requested": asdict(config), "negotiated": cam.report,
                "measured_fps": fps, "conservative_fps": float(1/np.percentile(gaps, 95)),
                "read_gap_p95_ms": float(np.percentile(gaps, 95)*1000), "frames": len(stamps),
                "read_failures": failures, "duration_s": stamps[-1]-stamps[0],
                "scope": "capture only; run system benchmark for processing, disk, USB contention and preview cost",
                "timestamp_basis": "host monotonic read completion; sensor timestamps unavailable"}
    finally:
        cam.release()


def benchmark_resolution(config: CameraConfig, seconds: float = 8) -> dict:
    requested = deepcopy(config)
    candidate = deepcopy(config)
    advertised = None
    note = ""
    try:
        modes, note = enumerate_modes(config)
        rates = [m.fps for m in modes if m.width == config.width and m.height == config.height and m.fourcc == config.fourcc]
        if rates:
            advertised = max(rates)
            candidate.fps = max(candidate.fps, advertised)
    except Exception as error:
        note = "Mode enumeration unavailable: "+str(error)
    result = measure_camera(candidate, seconds)
    result.update(original_preset=asdict(requested), advertised_max_fps=advertised,
                  tested_fps_request=candidate.fps, mode_enumeration_evidence=note,
                  suggested_fps=min(result["measured_fps"], result["conservative_fps"])*.9,
                  interpretation="Measured capture ceiling at highest advertised/requested rate for selected resolution, pixel format and exposure; finite test, not a hardware guarantee")
    return result


if __name__ == "__main__":
    import sys
    action = sys.argv[1]
    if action == "scan":
        print(json.dumps(discover_cameras(), ensure_ascii=False))
    else:
        conf = CameraConfig(**json.loads(sys.argv[2]))
        if action == "modes":
            modes, evidence = enumerate_modes(conf)
            print(json.dumps({"modes": [asdict(x) for x in modes], "evidence": evidence}, ensure_ascii=False))
        elif action == "benchmark":
            print(json.dumps(benchmark_resolution(conf), ensure_ascii=False))
