"""Fine-tuning: which base models exist, one training in its own process, and the version of Ultralytics.

A training is a folder with training.json (everything about it), a copy of the labels as they
were, the log and the files Ultralytics writes. It can be read again at any time.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid

from . import engine, models
from .dataset import FILE, Dataset
from .i18n import Problem
from .runtime import data_directory, frozen
from .storage import atomic_json
from .train_job import MARK

ASSETS = "https://api.github.com/repos/ultralytics/assets/releases/latest"
PACKAGE = "https://pypi.org/pypi/ultralytics/json"
NAME = re.compile(r"^(?P<family>yolov?\d+|rtdetr)-?(?P<size>[a-z]{1,2})(?P<task>-seg|-pose)?\.pt$")
SIZES = ["t", "n", "s", "m", "b", "c", "l", "e", "x"]
TASK_ENDING = {"detect": "", "segment": "-seg", "pose": "-pose"}
MAIN = {"epochs": 100, "patience": 50, "imgsz": 640, "batch": 16, "device": "0"}
MORE = {"optimizer": "auto", "lr0": .01, "lrf": .01, "momentum": .937, "weight_decay": .0005, "warmup_epochs": 3., "cos_lr": False, "freeze": 0,
        "dropout": 0., "close_mosaic": 10, "seed": 0, "workers": min(8, max(1, (os.cpu_count() or 2)//2)), "amp": True, "cache": False, "single_cls": False,
        "save_period": -1, "box": 7.5, "cls": .5, "dfl": 1.5}
OPTIMIZERS = ["auto", "SGD", "MuSGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp"]
RESERVED = {"data", "model", "project", "name", "exist_ok", "resume", "mode", "task", "save_dir", "device", "augmentations", "plots"}


@dataclass
class Base:
    """A model to start from."""
    name: str               # yolo26n-pose.pt
    family: str             # yolo26
    size: str
    task: str
    bytes: int = 0
    sha256: str = ""
    url: str = ""
    plan: str = ""          # built from this plan, filled with the weights of `name`

    @property
    def path(self) -> Path:
        return base_folder()/self.name

    @property
    def installed(self) -> bool:
        return self.path.is_file()


# ---------------------------------------------------------------- folders

def home() -> Path:
    return data_directory()/("training" if frozen() else ".cache/training")


def base_folder() -> Path:
    """Not the folder of the models for analysis: these know everyday objects, not lab animals."""
    return models.folder()/"base"


# ---------------------------------------------------------------- the Python that trains

def interpreter() -> Path | None:
    if engine.installed():
        return engine.script("python")
    if frozen():
        return None
    console = Path(sys.executable).with_name("python.exe")
    return console if console.is_file() else Path(sys.executable)


def environment(extra: Path | None = None) -> dict:
    env = engine.environment() if engine.installed() else dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(extra), str(engine.package_source())]) if extra else engine.python_path()
    settings = home()/"settings"
    settings.mkdir(parents=True, exist_ok=True)
    # Its settings, fonts and messages stay in our folder; it must not install anything by itself.
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", YOLO_CONFIG_DIR=str(settings), YOLO_AUTOINSTALL="false", WANDB_MODE="disabled",
               NO_ALBUMENTATIONS_UPDATE="1", MPLBACKEND="Agg")
    return env


def ask(*arguments, extra: Path | None = None, stop=None):
    """The answer of train_job.py to one question."""
    python = interpreter()
    if python is None:
        raise Problem("training_needs_components")
    text = engine.run_logged([python, "-m", "uvc_lab.train_job", *arguments], lambda line: None, stop, env=environment(extra))
    return next(json.loads(line[len(MARK):])["data"] for line in reversed(text.splitlines()) if line.startswith(MARK))


def information() -> dict:
    return ask("--info")


def newest() -> str:
    return models.fetch_json(PACKAGE, 15)["info"]["version"]


def version(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", text or "")[:3])


def update(status=lambda line: None, stop: threading.Event | None = None) -> dict:
    """Put the newest Ultralytics into its own folder. It is only used if it passes a check."""
    python = interpreter()
    if python is None:
        raise Problem("training_needs_components")
    uv, wanted = engine.find_uv(status), newest()
    target = engine.newer_ultralytics()
    fresh = target.with_name(f"{target.name}-{uuid.uuid4().hex[:6]}")
    install = [uv, "pip", "install", "--python", python, "--target", fresh, "--no-deps", "--upgrade"]
    try:
        engine.run_logged([*install, f"ultralytics=={wanted}"], status, stop, env=environment())
        for _ in range(6):
            needed = [r for r in ask("--missing", str(fresh), extra=fresh, stop=stop) if not re.match(r"(torch|torchvision)\b", r)]
            if not needed:
                break
            engine.run_logged([*install, *needed], status, stop, env=environment())
        status("check")
        found = ask("--check", extra=fresh, stop=stop)
        if found["ultralytics"] != wanted:
            raise RuntimeError(f"Expected ultralytics {wanted}, found {found['ultralytics']}")
        old = target.with_name(target.name+"-old")
        shutil.rmtree(old, ignore_errors=True)
        if target.is_dir():
            os.replace(target, old)
        os.replace(fresh, target)
        shutil.rmtree(old, ignore_errors=True)
        return found
    finally:
        shutil.rmtree(fresh, ignore_errors=True)


def restore() -> None:
    shutil.rmtree(engine.newer_ultralytics(), ignore_errors=True)


# ---------------------------------------------------------------- base models

def parse(name: str) -> tuple[str, str, str] | None:
    m = NAME.match(name)
    if not m or m["size"].rstrip("u") not in SIZES:
        return None
    return m["family"], m["size"].rstrip("u"), {None: "detect", "-seg": "segment", "-pose": "pose"}[m["task"]]


def online_bases() -> list[Base]:
    """Every model of the newest release that can be trained here. The checksum comes with the list."""
    release = models.fetch_json(ASSETS, 20)
    found = []
    for a in release["assets"]:
        parts = parse(a["name"])
        if parts and a.get("digest", "").startswith("sha256:"):
            found.append(Base(a["name"], *parts, a["size"], a["digest"], a["browser_download_url"]))
    if not found:
        raise RuntimeError("The list of base models is empty")
    home().mkdir(parents=True, exist_ok=True)
    atomic_json(home()/"base_models.json", {"release": release.get("tag_name"), "date": datetime.now().isoformat(timespec="seconds"), "models": [vars(b) for b in found]})
    return found


def known_bases() -> list[Base]:
    """The list of the last time, and files that are already here."""
    try:
        found = [Base(**b) for b in json.loads((home()/"base_models.json").read_text(encoding="utf-8"))["models"]]
    except (OSError, ValueError, KeyError, TypeError):
        found = []
    names = {b.name for b in found}
    for p in sorted(base_folder().glob("*.pt")) if base_folder().is_dir() else ():
        if p.name not in names and (parts := parse(p.name)):
            found.append(Base(p.name, *parts, p.stat().st_size))
    return found


def with_plans(bases: list[Base], plans: list[str]) -> list[Base]:
    """YOLO12, for example, has weights for boxes only, but its outline and keypoint models can
    be built and started with the weights of the box model."""
    found, have = list(bases), {(b.family, b.task) for b in bases}
    for b in bases:
        for task in ("segment", "pose"):
            if b.task == "detect" and (b.family, task) not in have and b.family+TASK_ENDING[task] in plans:
                found.append(Base(b.name, b.family, b.size, task, b.bytes, b.sha256, b.url, f"{b.family}{b.size}{TASK_ENDING[task]}.yaml"))
    return found


def order(family: str):
    digits = re.search(r"\d+", family)
    return (0, -int(digits[0])) if digits else (1, 0)


def family_name(family: str) -> str:
    return "RT-DETR" if family == "rtdetr" else family.replace("yolo", "YOLO")


def download(base: Base, progress=lambda done, total: None, stop=None) -> Path:
    if not base.installed:
        if not base.url:
            raise Problem("base_offline", name=base.name)
        models.fetch(base.url, base.path, base.sha256, base.bytes, progress, stop)
    return base.path


# ---------------------------------------------------------------- one training

class Training:
    def __init__(self, folder: Path, status=lambda kind, data: None):
        self.folder, self.status = Path(folder), status
        self.process = None
        self.asked = 0
        self.record = json.loads((self.folder/"training.json").read_text(encoding="utf-8"))

    @classmethod
    def create(cls, data: Dataset, task: str, weights: str | Path, plan: str, args: dict, changes: dict, name: str, base_name: str, status=lambda kind, data: None) -> "Training":
        """Checks the data, writes a copy of it and everything the training needs."""
        check_data(data, task)
        facts = data.facts()
        safe = re.sub(r"[^\w\-]+", "-", name).strip("-")[:60] or "model"
        folder, n = home()/"results"/f"{datetime.now():%Y%m%d_%H%M%S}_{safe}", 2
        while folder.exists():
            folder, n = folder.with_name(f"{folder.name}-{n}"), n+1
        folder.mkdir(parents=True)
        try:
            atomic_json(folder/FILE, data.snapshot())
            file = data.export(folder/"data", task)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        from .augment import QUALITY
        quality = {k: changes[k] for k in QUALITY if changes.get(k)}
        given = {k: v for k, v in {**MAIN, **MORE, **args}.items() if v is not None}
        given.update({k: v for k, v in changes.items() if k not in QUALITY and (k != "copy_paste" or task == "segment")})
        given["freeze"] = given["freeze"] or None
        record = {"name": name, "state": "prepared", "created": datetime.now().isoformat(timespec="seconds"), "task": task, "base": base_name, "weights": str(weights), "plan": plan,
                  "dataset": {"name": data.name, "folder": str(data.folder), "classes": data.names, "keypoints": data.keypoints, **facts, "problems": data.problems(task)},
                  "args": given, "quality": quality, "epochs": [], "test_split": "test" if facts["images"]["test"] else "val"}
        atomic_json(folder/"training.json", record)
        atomic_json(folder/"job.json", {"folder": str(folder.resolve()), "data": str(file.resolve()), "weights": str(weights), "plan": plan, "task": task, "args": given, "quality": quality,
                                        "test_split": record["test_split"], "stop_file": str((folder/"stop").resolve()), "base_folder": str(base_folder().resolve())})
        return cls(folder, status)

    @property
    def can_continue(self) -> bool:
        return self.record["state"] in ("stopped", "failed", "running") and (self.folder/"resume.pt").is_file() and (self.folder/"data").is_dir()

    def save(self) -> None:
        atomic_json(self.folder/"training.json", self.record)

    def run(self) -> Path:
        python = interpreter()
        if python is None:
            raise Problem("training_needs_components")
        base_folder().mkdir(parents=True, exist_ok=True)
        if not self.asked:
            (self.folder/"stop").unlink(missing_ok=True)
        job = json.loads((self.folder/"job.json").read_text(encoding="utf-8"))
        job["resume"] = str((self.folder/"resume.pt").resolve()) if self.can_continue else ""
        atomic_json(self.folder/"job.json", job)
        self.record.update(state="running", started=time.time(), error="", seconds_before=self.record.get("seconds", 0))
        self.save()
        tail, self.problem = [], None
        with (self.folder/"log.txt").open("a", encoding="utf-8") as log:
            self.process = subprocess.Popen([str(python), "-m", "uvc_lab.train_job", str(self.folder/"job.json")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", cwd=base_folder(), env=environment(), **engine.HIDDEN)
            if self.asked > 1:
                engine.end_tree(self.process)
            for line in self.process.stdout:
                line = line.rstrip()
                if line.startswith(MARK):
                    self.receive(json.loads(line[len(MARK):]))
                elif line and "\x1b[K" not in line:         # progress bars would fill the log
                    log.write(line+"\n")
                    log.flush()
                    tail = (tail+[line])[-40:]
                    self.status("train_log", {"line": line})
            code = self.process.wait()
        self.record["seconds"] = self.record["seconds_before"]+time.time()-self.record["started"]
        if self.record["state"] != "completed":
            self.record["state"] = "stopped" if self.asked else "failed"
            self.record["error"] = "" if self.asked else "\n".join(tail)
        self.save()
        if self.record["state"] == "failed":
            if self.problem is not None:
                raise self.problem
            text = "\n".join(tail)
            if "out of memory" in text.lower():
                raise Problem("training_memory")
            raise RuntimeError(f"The training ended with code {code}\n{text}")
        if self.record["state"] == "completed":
            # The copy of the labels in dataset.json stays; the images are those of the data set.
            shutil.rmtree(self.folder/"data", ignore_errors=True)
            (self.folder/"resume.pt").unlink(missing_ok=True)
        return self.folder

    def receive(self, message: dict) -> None:
        kind = message.pop("event")
        if kind == "start":
            self.record.update(device=message["device"], batch=message["batch"], environment=message["environment"])
        elif kind == "problem":
            self.problem = Problem(message["key"], **message["values"])
        elif kind == "epoch":
            self.record["epochs"] = [e for e in self.record["epochs"] if e["epoch"] < message["epoch"]]+[message]
            self.save()
        elif kind == "done":
            self.record.update(state="completed", best=str(Path(message["best"]).relative_to(self.folder.resolve())), result=message["result"],
                               finished=datetime.now().isoformat(timespec="seconds"), stopped_early=bool(self.asked))
            self.save()
        self.status("train_"+kind, message)

    def stop(self) -> None:
        """The first time the running epoch is finished and the best model checked; the second time it ends at once."""
        self.asked += 1
        (self.folder/"stop").write_text("", encoding="utf-8")
        if self.asked > 1 and self.process is not None and self.process.poll() is None:
            engine.end_tree(self.process)


def check_data(data: Dataset, task: str) -> None:
    facts = data.facts()
    if not facts["images"]["train"] or not sum(facts["objects"]["train"]):
        raise Problem("no_training_images")
    if not facts["images"]["val"]:
        raise Problem("no_validation_images")
    if task == "pose" and not data.keypoints:
        raise Problem("no_keypoints")


def extra_arguments(text: str, known: dict) -> dict:
    """Lines of name=value for settings that have no field of their own."""
    import yaml
    found = {}
    for line in filter(None, (x.split("#")[0].strip() for x in text.splitlines())):
        name, mark, value = (x.strip() for x in line.partition("="))
        if not mark or name in RESERVED or known and name not in known:
            raise Problem("unknown_argument", line=line)
        try:
            found[name] = yaml.safe_load(value)
        except yaml.YAMLError as error:
            raise Problem("unknown_argument", line=line) from error
    return found


def best_epoch(record: dict) -> dict | None:
    rated = [e for e in record["epochs"] if e.get("fitness") is not None]
    return max(rated, key=lambda e: e["fitness"]) if rated else None


def listed() -> list[Path]:
    root = home()/"results"
    return sorted((p for p in root.iterdir() if (p/"training.json").is_file()), reverse=True) if root.is_dir() else []


def publish(folder: Path, name: str) -> Path:
    """Copy the best model to the models for analysis, under a free name."""
    record = json.loads((Path(folder)/"training.json").read_text(encoding="utf-8"))
    source = Path(folder)/record["best"]
    stem = re.sub(r"[^\w\-.]+", "-", name.removesuffix(".pt")).strip("-.") or "model"
    target, n = models.folder()/f"{stem}.pt", 2
    while target.exists():
        if target.stat().st_size == source.stat().st_size and target.read_bytes() == source.read_bytes():
            return target
        target, n = models.folder()/f"{stem}-{n}.pt", n+1
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target
