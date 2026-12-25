"""Optional AI components kept in their own Python environment.

The distributed program only contains CPU inference. PyTorch for GPUs and
idtracker.ai (GPLv3, run as a separate program) are several GB, so they are
installed on request into <data directory>/engine and used from there. A source
installation uses the same environment, so both behave identically.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import urllib.request
import zipfile

import cv2
import numpy as np

from .runtime import bundled_models, frozen, home_folder, resources

PYTHON = "3.12"
PACKAGES = ["ultralytics==8.4.45", "idtrackerai==6.0.14", "openpyxl>=3.1,<4", "openvino>=2025.3"]
TORCH = ["torch==2.11.0", "torchvision==0.26.0"]
UV_URL = "https://github.com/astral-sh/uv/releases/download/0.13.6/uv-x86_64-pc-windows-msvc.zip"
UV_SHA256 = "a2a8820d5eea32f08ef467ef3b7f66883a9b076d5737a2fc2fbb5f458d1bb50f"
HIDDEN = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


class Cancelled(Exception):
    pass


def directory() -> Path:
    configured = os.environ.get("ZVISION_LAB_ENGINE")
    if configured:
        return Path(configured)
    return home_folder()/"engine"


def script(name: str) -> Path:
    root = directory()
    return root/"Scripts"/f"{name}.exe" if os.name == "nt" else root/"bin"/name


def installed() -> bool:
    return (directory()/"components.json").is_file() and script("python").is_file()


def idtracker_command() -> list[str] | None:
    executable = script("idtrackerai")
    if installed() and executable.is_file():
        return [str(executable)]
    found = shutil.which("idtrackerai")         # e.g. installed with pip on Colab
    return [found] if found else None


def package_source() -> Path:
    """Folder to put on PYTHONPATH so the engine runs this very version of the program."""
    return resources()/"engine_source" if frozen() else Path(__file__).resolve().parents[1]


def newer_ultralytics() -> Path:
    """A newer Ultralytics beside the tested one, for training and analysis. Deleting the folder
    restores the tested one."""
    return directory().parent/"ultralytics-new"


def python_path() -> str:
    newer = newer_ultralytics()
    return os.pathsep.join(str(p) for p in ([newer] if newer.is_dir() else [])+[package_source()])


def environment() -> dict:
    env = dict(os.environ)
    # A one-file program exports its unpacked folder; another Python must not see it.
    for name in ("PYTHONHOME", "PYTHONPATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "TCL_LIBRARY", "TK_LIBRARY"):
        env.pop(name, None)
    for name in [n for n in env if n.startswith("_PYI") or n.startswith("_MEI")]:
        env.pop(name)
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1",
               ZVISION_LAB_HOME=str(home_folder().resolve()), ZVISION_LAB_BUNDLED_MODELS=str(bundled_models().resolve()))
    if frozen():
        base = str(resources())
        env["PATH"] = os.pathsep.join([str(resources()/"tools")]+[p for p in env.get("PATH", "").split(os.pathsep)
                                                                 if p and not p.startswith(base)])
    return env


def run_logged(command, status, stop: threading.Event | None = None, cwd=None, env=None, check=True) -> str:
    """Run a program, pass every output line to status, and end it when stop is set."""
    process = subprocess.Popen([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               text=True, encoding="utf-8", errors="replace", cwd=cwd, env=env or environment(), **HIDDEN)
    finished = threading.Event()

    def watch():
        while not finished.wait(.3):
            if stop is not None and stop.is_set():
                end_tree(process)
                return
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    lines = []
    for line in process.stdout:
        line = line.rstrip()
        if line:
            lines.append(line)
            status(line)
    code = process.wait()
    finished.set()
    if stop is not None and stop.is_set():
        raise Cancelled()
    if code and check:
        raise RuntimeError(f"{Path(str(command[0])).stem} ended with code {code}\n"+"\n".join(lines[-15:]))
    return "\n".join(lines)


def end_tree(process) -> None:
    """idtracker.ai uses worker processes; ending only the parent would leave them running."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, **HIDDEN)
    else:
        process.terminate()


def find_uv(status) -> str:
    found = shutil.which("uv")
    if found:
        return found
    if os.name != "nt":
        raise RuntimeError("Install uv first: https://docs.astral.sh/uv/")
    target = directory().parent/"uv"/"uv.exe"
    if not target.is_file():
        status("uv 0.13.6")
        with urllib.request.urlopen(UV_URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != UV_SHA256:
            raise RuntimeError("The uv download does not match its checksum")
        target.parent.mkdir(parents=True, exist_ok=True)
        archive = target.with_suffix(".zip")
        archive.write_bytes(data)
        with zipfile.ZipFile(archive) as z:
            target.write_bytes(z.read(next(n for n in z.namelist() if n.endswith("uv.exe"))))
        archive.unlink()
    return str(target)


def install(status, stop: threading.Event | None = None) -> Path:
    """Create or repair the environment. Safe to run again; uv only does what is missing."""
    root = directory()
    root.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root.parent).free
    if free < 12e9:
        raise RuntimeError(f"12 GB of free space is needed, only {free/1e9:.1f} GB is available in {root.parent}")
    uv = find_uv(status)
    # Keep this Python beside the environment, so deleting one folder removes everything.
    env = {**environment(), "UV_PYTHON_INSTALL_DIR": str(root.parent/"engine-python")}
    (root/"components.json").unlink(missing_ok=True)
    if not script("python").is_file():
        run_logged([uv, "venv", "--python", PYTHON, "--managed-python", str(root)], status, stop, env=env)
    python = ["--python", str(script("python"))]
    # uv reads the graphics driver and picks the matching CUDA build, or the CPU build.
    run_logged([uv, "pip", "install", *python, "--torch-backend=auto", *TORCH, *PACKAGES], status, stop, env=env)
    versions = run_logged([script("python"), "-c", "import torch, json; print(json.dumps({'torch': torch.__version__, "
                           "'cuda': torch.cuda.is_available()}))"], lambda line: None, stop)
    found = json.loads(versions.splitlines()[-1])
    (root/"components.json").write_text(json.dumps({**found, "packages": TORCH+PACKAGES}, indent=1), encoding="utf-8")
    return root


# ---------------------------------------------------------------- idtracker.ai

def gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def sample_frames(video: Path, count: int, wanted=None) -> dict[int, np.ndarray]:
    reader = cv2.VideoCapture(str(video))
    try:
        total = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = {}
        for index in sorted(set(np.linspace(0, total-1, count, dtype=int).tolist() if wanted is None else wanted)):
            reader.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = reader.read()
            if ok:
                frames[index] = gray(image)
        return frames
    finally:
        reader.release()


def calibrate(video: Path, boxes: list[np.ndarray], animals: int) -> dict:
    """Find the segmentation settings of idtracker.ai from the YOLO detections.

    idtracker.ai needs a brightness threshold and an area range, normally tuned by
    hand. The detections already say where the animals are, so the best threshold
    is the one that gives one spot in every box and none elsewhere.
    """
    background = np.median(np.stack(list(sample_frames(video, 50).values())), axis=0).astype(np.uint8)
    complete = [f for f, b in enumerate(boxes) if len(b) == animals] or [f for f, b in enumerate(boxes) if len(b)]
    if not complete:
        raise ValueError("No detections to calibrate idtracker.ai with")
    chosen = [complete[i] for i in np.linspace(0, len(complete)-1, min(60, len(complete)), dtype=int)]
    frames = sample_frames(video, 0, chosen)
    every = np.concatenate([b for b in boxes if len(b)])
    body = float(np.median(np.hypot(every[:, 2]-every[:, 0], every[:, 3]-every[:, 1])))
    # Animals never leave the area where they were ever detected, plus one body length.
    corners = np.concatenate([every[:, [0, 1]], every[:, [2, 1]], every[:, [2, 3]], every[:, [0, 3]]]).astype(np.float32)
    middle = (corners.min(0)+corners.max(0))/2
    hull = cv2.convexHull(corners).reshape(-1, 2)
    length = np.linalg.norm(hull-middle, axis=1, keepdims=True)
    hull = middle+(hull-middle)*(1+body/2/np.maximum(length, 1))
    height, width = background.shape
    hull = np.round(np.clip(hull, 0, [width-1, height-1])).astype(int)
    arena = np.zeros_like(background)
    cv2.fillPoly(arena, [hull.reshape(-1, 1, 2).astype(np.int32)], 1)
    trials = []
    for threshold in [6, 8, 10, 12, 15, 18, 22, 27, 33, 40, 50, 65, 80]:
        single = total = 0
        inside, outside = [], []
        for index, image in frames.items():
            spots = (cv2.absdiff(background, image) > threshold).astype(np.uint8)*arena
            _, _, stats, middles = cv2.connectedComponentsWithStats(spots, connectivity=8)
            areas, middles = stats[1:, cv2.CC_STAT_AREA], middles[1:]
            used = np.zeros(len(areas), bool)
            for x1, y1, x2, y2 in boxes[index]:
                hit = (middles[:, 0] >= x1-3) & (middles[:, 0] <= x2+3) & (middles[:, 1] >= y1-3) & (middles[:, 1] <= y2+3) if len(areas) else used
                used |= hit
                total += 1
                if hit.any():
                    largest = int(areas[hit].max())
                    inside.append(largest)
                    single += largest >= .8*areas[hit].sum()
            outside += areas[~used].tolist()
        if len(inside) < .5*total:
            continue
        typical = float(np.percentile(inside, 10))
        # Disturbances as large as half an animal would be mistaken for one.
        noise = sum(a > typical/2 for a in outside)/max(1, total)
        trials.append({"score": float(single/total-2*noise), "threshold": threshold, "area_min": max(4, round(typical/2)),
                       "area_max": round(float(np.percentile(inside, 99))*max(2, animals)*1.5), "single": single/total, "noise": noise})
    if not trials:
        raise ValueError("The animals do not stand out from the background")
    # Several thresholds often work equally well; the middle one tolerates changes best.
    top = max(t["score"] for t in trials)
    good = [t for t in trials if t["score"] >= top-.01]
    return {**good[(len(good)-1)//2], "arena": hull.tolist(), "body_px": body, "trials": trials}


def run_idtracker(video: Path, boxes: list[np.ndarray], animals: int, output: Path, status=lambda line: None,
                  stop: threading.Event | None = None, device: str = ""):
    """Track one ROI video with idtracker.ai; returns (Appearance, settings used)."""
    from .hybrid import Appearance
    command = idtracker_command()
    if command is None:
        raise RuntimeError("idtracker.ai is not installed")
    settings = calibrate(video, boxes, animals)
    output.mkdir(parents=True, exist_ok=True)
    arguments = ["--track", "--name", "roi", "--video_paths", str(video.resolve()), "--number_of_animals", str(animals),
                 "--intensity_ths", str(settings["threshold"]), "255", "--area_ths", str(settings["area_min"]), str(settings["area_max"]),
                 "--use_bkg", "true", "--roi_list", "+ Polygon "+json.dumps(settings["arena"]), "--output_dir", str(output.resolve()),
                 "--trajectories_formats", "npy", "--data_policy", "trajectories",
                 "--number_of_parallel_workers", str(min(4, max(1, (os.cpu_count() or 2)//4)))]
    if device.startswith("cuda") or device == "cpu":
        arguments += ["--device", device]
    stage = re.compile(r"^\d\d:\d\d:\d\d\s+(.*?)(\s{2,}\S+\.py:\d+)?$")
    # Version 6.0.14 exits with code 1 even after a success, so the result file decides.
    log = run_logged(command+arguments, lambda line: status(m[1]) if (m := stage.match(line)) else None, stop, cwd=output, check=False)
    results = sorted(output.glob("session_roi/trajectories/trajectories.npy"))
    if not results:
        raise RuntimeError("idtracker.ai gave no trajectories\n"+log[-1500:])
    data = np.load(results[0], allow_pickle=True).item()     # written by the program we just ran
    return Appearance(np.asarray(data["trajectories"], float), float(data.get("silhouette_score") or 0),
                      float(data.get("estimated_accuracy") or 0)), settings
