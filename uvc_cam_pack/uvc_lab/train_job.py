"""Runs inside the Python that has PyTorch: one training, or a question about that Python.

Everything the program needs to know is printed as one JSON object per line behind a mark;
all other output is the log of Ultralytics.
"""
from __future__ import annotations

import functools
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

MARK = "@@"


def say(event: str, **data) -> None:
    # Progress bars stay on their line, so this needs a new one.
    print("\n"+MARK+json.dumps({"event": event, **data}, ensure_ascii=False, default=str), flush=True)


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if value == value and abs(value) != float("inf") else None


def information() -> dict:
    """Version, processors and the model plans this version of Ultralytics can build."""
    import torch
    import ultralytics
    from ultralytics.utils import DEFAULT_CFG_DICT
    plans = sorted(p.stem for p in (Path(ultralytics.__file__).parent/"cfg/models").rglob("*.yaml"))
    cards = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            cards.append({"id": str(i), "name": torch.cuda.get_device_name(i), "free": free, "total": total})
    return {"ultralytics": ultralytics.__version__, "torch": torch.__version__, "gpus": cards, "plans": plans, "arguments": DEFAULT_CFG_DICT, "python": sys.version.split()[0]}


def missing(root: str) -> list[str]:
    """Packages that the Ultralytics in this folder needs and that are absent or too old."""
    from importlib.metadata import PackageNotFoundError, distributions, version
    from packaging.requirements import Requirement
    wanted = []
    for d in distributions(path=[root]):
        for text in d.requires or []:
            r = Requirement(text)
            if r.marker is not None and not r.marker.evaluate({"extra": ""}):
                continue
            try:
                fits = r.specifier.contains(version(r.name), prereleases=True)
            except PackageNotFoundError:
                fits = False
            if not fits:
                wanted.append(f"{r.name}{r.specifier}")
    return sorted(set(wanted))


def check() -> dict:
    """A short run through everything that detection and training use."""
    import numpy as np
    from ultralytics import YOLO
    YOLO("yolo26n.yaml").predict(np.zeros((64, 64, 3), np.uint8), imgsz=64, verbose=False, device="cpu")
    for module in ("ultralytics.data.augment", "ultralytics.models.yolo.detect.train", "ultralytics.models.rtdetr"):
        importlib.import_module(module)
    return information()


def train(job: dict) -> None:
    from ultralytics import YOLO, settings
    from ultralytics.data import augment
    from .augment import Quality
    settings.update({"sync": False, "weights_dir": job["base_folder"], "runs_dir": job["folder"]})
    if any(job.get("quality", {}).values()):
        if not hasattr(augment, "Albumentations"):
            say("note", key="no_quality")
        else:
            augment.Albumentations = functools.partial(Quality, job["quality"])
    folder, stop_file = Path(job["folder"]), Path(job["stop_file"])
    state = {"batch": 0, "shown": 0., "began": 0.}

    def begin(trainer):
        import torch
        import ultralytics
        about = {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                 "device": torch.cuda.get_device_name(trainer.device) if trainer.device.type == "cuda" else "CPU"}
        say("start", environment=about, epochs=trainer.epochs, first=trainer.start_epoch, batches=len(trainer.train_loader), batch=int(trainer.batch_size), device=str(trainer.device))

    def new_epoch(trainer):
        state["batch"], state["began"] = 0, time.monotonic()

    def batch_done(trainer):
        state["batch"] += 1
        if time.monotonic()-state["shown"] > .5:
            state["shown"] = time.monotonic()
            say("batch", epoch=trainer.epoch+1, epochs=trainer.epochs, batch=state["batch"], batches=len(trainer.train_loader))

    def look_for_stop(trainer):
        if stop_file.exists():
            trainer.stop = True

    def epoch_done(trainer):
        if not state["batch"]:                          # the last check of the best model comes here too
            return
        state["batch"] = 0
        values = {**trainer.label_loss_items(trainer.tloss), **trainer.metrics, **getattr(trainer, "lr", {})}
        say("epoch", epoch=trainer.epoch+1, epochs=trainer.epochs, seconds=number(time.monotonic()-state["began"]),
            fitness=number(trainer.fitness), values={k: number(v) for k, v in values.items()})

    def saved(trainer):
        """A copy that is always complete, even if the training is ended while the next one is written."""
        epoch_done(trainer)                             # first: a training that continues from here must know this epoch
        part = folder/"resume.part"
        shutil.copyfile(trainer.last, part)
        os.replace(part, folder/"resume.pt")

    if job.get("resume"):
        model = YOLO(job["resume"])
    elif job.get("plan"):                               # weights of a related model fill the layers both have
        model = YOLO(job["plan"]).load(job["weights"])
    else:
        model = YOLO(job["weights"])
    if model.task != job["task"]:
        say("problem", key="base_other_task", values={"found": "@task_"+model.task, "wanted": "@task_"+job["task"]})
        sys.exit(3)
    for event, function in [("on_train_start", begin), ("on_train_epoch_start", new_epoch), ("on_train_batch_end", batch_done),
                            ("on_train_epoch_end", look_for_stop), ("on_fit_epoch_end", epoch_done), ("on_model_save", saved)]:
        model.add_callback(event, function)
    shared = {"data": job["data"], "device": job["args"].get("device", ""), "project": str(folder), "exist_ok": True, "plots": True}
    if job.get("resume"):
        model.train(resume=True, device=shared["device"])
    else:
        model.train(**{**job["args"], **shared, "name": "run"})
    best = folder/"run/weights/best.pt"
    best = best if best.is_file() else folder/"run/weights/last.pt"
    say("testing", split=job["test_split"])
    metrics = YOLO(str(best)).val(data=job["data"], split=job["test_split"], imgsz=job["args"].get("imgsz", 640), device=shared["device"],
                                  batch=max(1, min(16, int(model.trainer.batch_size))), project=str(folder), name="test", exist_ok=True, plots=True,
                                  workers=job["args"].get("workers", 0))
    say("done", best=str(best), result=evaluation(metrics))


def evaluation(metrics) -> dict:
    names, found = metrics.names, {"all": {k: number(v) for k, v in metrics.results_dict.items()}, "classes": [], "speed": dict(metrics.speed)}
    for part in ("box", "seg", "pose"):
        m = getattr(metrics, part, None)
        if m is None or not len(getattr(m, "ap_class_index", [])):
            continue
        for i, c in enumerate(m.ap_class_index):
            found["classes"].append({"part": part, "name": names[int(c)], "precision": number(m.p[i]), "recall": number(m.r[i]),
                                     "map50": number(m.ap50[i]), "map": number(m.ap[i])})
    matrix = getattr(getattr(metrics, "confusion_matrix", None), "matrix", None)
    if matrix is not None:
        found["confusion"] = [[float(v) for v in row] for row in matrix]
    return found


def main() -> None:
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    command = sys.argv[1]
    if command == "--info":
        say("result", data=information())
    elif command == "--check":
        say("result", data=check())
    elif command == "--missing":
        say("result", data=missing(sys.argv[2]))
    else:
        train(json.loads(Path(command).read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
