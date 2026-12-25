"""Training data: images with labels that can be checked, corrected, extended and divided.

A data set is a folder with images/ and dataset.json. The JSON file keeps everything known
about an object (box, outline, keypoints), so the same data can train any kind of model;
the text files YOLO reads are written when they are needed.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import threading
import zipfile

import numpy as np

from .i18n import Problem
from .runtime import database
from .storage import atomic_json, write_image

PICTURES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
SPLITS = ("train", "val", "test")
SPLIT_WORDS = {"train": "train", "training": "train", "valid": "val", "val": "val", "validation": "val", "test": "test", "testing": "test"}
TASKS = ("detect", "segment", "pose")
FILE = "dataset.json"
HIDDEN, VISIBLE = 1, 2              # visibility of a keypoint; 0 = not labeled


@dataclass
class Label:
    cls: int
    box: list[float]                                # x1 y1 x2 y2 as a share of the image
    polygon: list[list[float]] | None = None        # outline, same unit
    points: list[list[float]] | None = None         # keypoints: x, y, visibility


@dataclass
class Picture:
    name: str                                       # file in images/
    split: str = "train"
    size: list[int] = field(default_factory=lambda: [0, 0])
    origin: str = ""                                # recording it comes from
    source: str = ""                                # file or experiment that was added
    labels: list[Label] = field(default_factory=list)

    @property
    def original(self) -> str:
        """Roboflow writes several changed copies of one image as name.rf.<number>."""
        return re.sub(r"[._](jpe?g|png|bmp|tiff?|webp)$", "", re.sub(r"\.rf\.\w+$", "", Path(self.name).stem), flags=re.I)

    @property
    def recording(self) -> str:
        if self.origin:
            return self.origin
        return re.sub(r"[-_. ]*(frame|img|image|f)?[-_. ]*\d+$", "", self.original, flags=re.I) or self.original


class Dataset:
    def __init__(self, folder: Path, name: str = ""):
        self.folder, self.name = Path(folder), name or Path(folder).name
        self.names: list[str] = []
        self.keypoints: list[str] = []              # names; empty = no keypoints
        self.flip: list[int] = []                   # keypoint that takes the place of each one in a mirrored image
        self.pictures: list[Picture] = []

    # ------------------------------------------------------------ files

    @classmethod
    def load(cls, folder: Path) -> "Dataset":
        data = json.loads((Path(folder)/FILE).read_text(encoding="utf-8"))
        found = cls(folder, data["name"])
        found.names, found.keypoints, found.flip = data["names"], data["keypoints"], data["flip"]
        for p in data["pictures"]:
            found.pictures.append(Picture(**{**p, "labels": [Label(**x) for x in p["labels"]]}))
        return found

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        atomic_json(self.folder/FILE, self.to_dict())

    def to_dict(self) -> dict:
        return {"version": 1, "name": self.name, "names": self.names, "keypoints": self.keypoints, "flip": self.flip,
                "pictures": [asdict(p) for p in self.pictures]}

    def path(self, picture: Picture) -> Path:
        return self.folder/"images"/picture.name

    def free_name(self, wanted: str) -> str:
        stem, suffix = re.sub(r'[^\w.\- ()]', "_", Path(wanted).stem)[:140] or "image", Path(wanted).suffix.lower()
        taken = self._taken()
        name, n = stem+suffix, 2
        while name.lower() in taken:
            name, n = f"{stem}_{n}{suffix}", n+1
        taken.add(name.lower())
        return name

    def _taken(self) -> set[str]:
        if getattr(self, "_names", None) is None or len(self._names) < len(self.pictures):
            self._names = {p.name.lower() for p in self.pictures}
        return self._names

    # ------------------------------------------------------------ what is inside

    @property
    def task(self) -> str:
        """The most detailed kind of model these labels can train."""
        if self.keypoints:
            return "pose"
        labels = [x for p in self.pictures for x in p.labels]
        return "segment" if labels and sum(x.polygon is not None for x in labels) > .5*len(labels) else "detect"

    def facts(self) -> dict:
        images, unlabeled = Counter(p.split for p in self.pictures), Counter(p.split for p in self.pictures if not p.labels)
        objects = {s: Counter() for s in SPLITS}
        for p in self.pictures:
            objects[p.split].update(x.cls for x in p.labels)
        return {"images": {s: images[s] for s in SPLITS}, "unlabeled": {s: unlabeled[s] for s in SPLITS},
                "objects": {s: [objects[s][i] for i in range(len(self.names))] for s in SPLITS}}

    def object_size(self, side: int) -> float | None:
        """Typical length of an object in pixels once images are reduced to this side."""
        lengths = [max((x.box[2]-x.box[0])*p.size[0], (x.box[3]-x.box[1])*p.size[1])*side/max(p.size) for p in self.pictures if max(p.size) for x in p.labels]
        return float(np.median(lengths)) if lengths else None

    # ------------------------------------------------------------ classes

    def class_number(self, name: str) -> int:
        """Number of a class; an unknown one is added."""
        for i, known in enumerate(self.names):
            if known.strip().lower() == name.strip().lower():
                return i
        self.names.append(name.strip())
        return len(self.names)-1

    def rename_class(self, index: int, name: str) -> None:
        """A name that already exists joins both classes."""
        name = name.strip()
        if not name:
            raise Problem("class_needs_name")
        same = next((i for i, n in enumerate(self.names) if i != index and n.lower() == name.lower()), None)
        if same is None:
            self.names[index] = name
        else:
            self.remove_class(index, same)

    def remove_class(self, index: int, into: int | None = None) -> None:
        for p in self.pictures:
            if into is not None:
                for x in p.labels:
                    x.cls = into if x.cls == index else x.cls
            p.labels = [x for x in p.labels if x.cls != index]
            for x in p.labels:
                x.cls -= x.cls > index
        self.names.pop(index)

    # ------------------------------------------------------------ train, val, test

    def divide(self, ratio: tuple[float, float, float], by_recording: bool, seed: int = 0) -> None:
        """Deal the images out again. Copies of one image always stay together, otherwise the
        model would be tested with images it was trained on."""
        if min(ratio) < 0 or ratio[0] <= 0 or sum(ratio) <= 0:
            raise Problem("ratio_wrong")
        groups: dict[str, list[Picture]] = {}
        for p in self.pictures:
            groups.setdefault(p.recording if by_recording else p.original, []).append(p)
        order = sorted(groups)
        random.Random(seed).shuffle(order)
        order.sort(key=lambda k: -len(groups[k]))           # large groups first, they are harder to place
        target = {s: r/sum(ratio)*len(self.pictures) for s, r in zip(SPLITS, ratio)}
        placed = dict.fromkeys(SPLITS, 0)
        for key in order:
            split = max((s for s in SPLITS if target[s] > 0), key=lambda s: (target[s]-placed[s])/target[s]**.5)
            placed[split] += len(groups[key])
            for p in groups[key]:
                p.split = split

    def place_new(self, pictures: list[Picture], ratio: tuple[float, float, float]) -> None:
        """Added images follow the images of the same recording; new recordings keep the ratio."""
        new = {id(p) for p in pictures}
        known = {p.recording: p.split for p in self.pictures if id(p) not in new}
        count = Counter(p.split for p in self.pictures if id(p) not in new)
        groups: dict[str, list[Picture]] = {}
        for p in pictures:
            groups.setdefault(p.recording, []).append(p)
        for key, group in groups.items():
            total = sum(count.values())+len(group)
            split = known.get(key) or max((s for s, r in zip(SPLITS, ratio) if r > 0), key=lambda s: ratio[SPLITS.index(s)]/sum(ratio)*total-count[s])
            count[split] += len(group)
            for p in group:
                p.split = split

    # ------------------------------------------------------------ adding images

    def add_image(self, image: np.ndarray, labels: list[Label], name: str, origin="", source="") -> Picture:
        picture = Picture(self.free_name(name), "train", [image.shape[1], image.shape[0]], origin, source, labels)
        write_image(self.path(picture), image)
        self.pictures.append(picture)
        return picture

    def add_files(self, paths: list[Path], progress=lambda done, total: None, stop: threading.Event | None = None) -> list[Picture]:
        """Pictures without labels, to be labeled here."""
        added = []
        for number, path in enumerate(paths, 1):
            if stop is not None and stop.is_set():
                break
            size = picture_size(path)
            if size:
                picture = Picture(self.free_name(path.name), "train", size, "", path.parent.name)
                self.path(picture).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, self.path(picture))
                self.pictures.append(picture)
                added.append(picture)
            progress(number, len(paths))
        return added

    def add_package(self, package: Path, progress=lambda done, total: None, stop: threading.Event | None = None) -> dict:
        """A download of Roboflow, or any folder in the format of YOLO. The file itself is not changed.

        Only pictures, label files and the description are read, and every file gets a name
        chosen here, so nothing inside the archive decides where something is written."""
        with Package(package) as files:
            about = files.description()
            names = about.get("names") or []
            names = [str(names[k]) for k in sorted(names, key=int)] if isinstance(names, dict) else [str(n) for n in names]
            pictures = files.pictures()
            if not pictures:
                raise Problem("package_no_images", name=package.name)
            if not names:
                raise Problem("package_format", name=package.name)
            shape = about.get("kpt_shape")
            shape = [int(x) for x in shape] if isinstance(shape, (list, tuple)) and len(shape) == 2 else None
            if shape:
                self._join_keypoints(shape[0], about)
            free = shutil.disk_usage(self.folder.parent if self.folder.parent.is_dir() else Path.cwd()).free
            if sum(files.size(n) for n in pictures) > free-2e9:
                raise Problem("package_too_large", name=package.name)
            (self.folder/"images").mkdir(parents=True, exist_ok=True)
            folders = split_folders(about)
            numbers: dict[int, int] = {}
            added, bad, missing = [], 0, 0
            for done, name in enumerate(pictures, 1):
                if stop is not None and stop.is_set():
                    break
                picture = Picture(self.free_name(PurePosixPath(name).name), split_of(name, folders), source=package.stem)
                files.copy(name, self.path(picture))
                picture.size = picture_size(self.path(picture))
                if not picture.size:
                    self.path(picture).unlink()
                    bad += 1
                    continue
                text = files.label_text(name)
                missing += text is None
                for line in (text or "").splitlines():
                    if not line.strip():
                        continue
                    label = parse_label(line, shape, len(names))
                    if label is None:
                        bad += 1
                        continue
                    if label.cls not in numbers:
                        numbers[label.cls] = self.class_number(names[label.cls])
                    label.cls = numbers[label.cls]
                    picture.labels.append(label)
                self.pictures.append(picture)
                added.append(picture)
                progress(done, len(pictures))
        for name in names:                          # also classes without any object
            self.class_number(name)
        return {"images": len(added), "objects": sum(len(p.labels) for p in added), "bad": bad, "without_file": missing, "pictures": added}

    def _join_keypoints(self, count: int, about: dict) -> None:
        if self.keypoints and len(self.keypoints) != count:
            raise Problem("keypoints_differ", here=len(self.keypoints), there=count)
        if not self.keypoints:
            named = about.get("kpt_names") or about.get("keypoint_names") or []
            named = next(iter(named.values()), []) if isinstance(named, dict) else named
            self.keypoints = [str(n) for n in named] if len(named) == count else [f"point {i+1}" for i in range(count)]
            flip = about.get("flip_idx") or []
            self.flip = [int(i) for i in flip] if sorted(flip) == list(range(count)) else list(range(count))

    def add_run(self, run: Path, count: int, classes: dict[str, str], progress=lambda done, total: None, stop: threading.Event | None = None) -> list[Picture]:
        """Objects of an analysis, with the corrections made in step 05, as new labels.

        Images that were corrected by hand come first: the model was wrong there, so they teach
        most. The others are spread evenly, preferring images on which no animal is missing."""
        from .sources import RunImages, manifest_of
        run = Path(run)
        tracking = (manifest_of(run).get("summary") or {}).get("tracking") or {}
        with database(run/"records.sqlite") as db:
            rows = db.execute("SELECT stream,raw_path,processed_path,metadata,detections FROM frames WHERE detections != '[]' ORDER BY stream,timestamp,id").fetchall()
        streams: dict[str, list] = {}
        for stream, raw, processed, meta, found in rows:
            objects = [d for d in json.loads(found) if d.get("positive", True) and (d.get("track_id") is not None or d.get("source") == "human")]
            if objects:
                streams.setdefault(stream, []).append((raw, processed, json.loads(meta), objects))
        chosen = []
        share = max(1, round(count/max(1, len(streams))))
        for stream, frames in streams.items():
            animals = (tracking.get(stream) or {}).get("animals")
            corrected = [i for i, f in enumerate(frames) if any(d.get("source") == "human" for d in f[3])]
            guessed = {i for i, f in enumerate(frames) if any(d.get("source") == "interpolated" for d in f[3])}
            whole = [i for i, f in enumerate(frames) if i not in guessed and (not animals or len(f[3]) >= animals)]
            picked = set(spread([i for i in corrected if i not in guessed], (share+1)//2))
            picked |= set(spread([i for i in whole or [i for i in range(len(frames)) if i not in guessed] if i not in picked], share-len(picked)))
            chosen += [(stream, i, frames[i]) for i in sorted(picked)]
        images, added = RunImages(run), []
        try:
            for done, (stream, number, (raw, processed, meta, objects)) in enumerate(chosen, 1):
                if stop is not None and stop.is_set():
                    break
                image = images.read(raw, processed, meta)
                labels = [x for d in objects if (x := self.from_detection(d, image.shape[1], image.shape[0], classes))]
                if labels:
                    added.append(self.add_image(image, labels, f"{run.name[:60]}_{stream.replace('/', '_')}_{number:06d}.jpg", f"{run.name}/{stream}", run.name))
                progress(done, len(chosen))
        finally:
            images.close()
        return added

    def from_detection(self, d: dict, width: int, height: int, classes: dict[str, str]) -> Label | None:
        """classes: name in the result -> name here; a class left out is not added."""
        wanted = classes.get(d.get("label", ""))
        if not wanted:
            return None
        x1, y1, x2, y2 = d["bbox"]
        box = clean_box([x1/width, y1/height, x2/width, y2/height])
        if box is None:
            return None
        polygon = [[clip(x/width), clip(y/height)] for x, y in d.get("polygon") or []]
        points = None
        if self.keypoints and len(d.get("keypoints") or []) == len(self.keypoints):
            points = [[clip(p[0]/width), clip(p[1]/height), VISIBLE if len(p) < 3 or p[2] >= .5 else HIDDEN] for p in d["keypoints"]]
        return Label(self.class_number(wanted), box, polygon if len(polygon) > 2 else None, points)

    def remove(self, pictures: list[Picture]) -> None:
        gone = {id(p) for p in pictures}
        self.pictures = [p for p in self.pictures if id(p) not in gone]
        self._names = None
        for p in pictures:
            self.path(p).unlink(missing_ok=True)

    # ------------------------------------------------------------ writing the format of YOLO

    def problems(self, task: str) -> dict:
        """Labels that do not have what this kind of model learns."""
        labels = [x for p in self.pictures for x in p.labels]
        return {"no_outline": sum(x.polygon is None for x in labels) if task == "segment" else 0,
                "no_points": sum(x.points is None for x in labels) if task == "pose" else 0, "labels": len(labels)}

    def export(self, target: Path, task: str) -> Path:
        """images/<split>, labels/<split> and data.yaml. The images are links where possible, so
        a copy of the current state costs no space and later changes do not touch it."""
        import yaml
        target = Path(target)
        for p in self.pictures:
            image, text = target/"images"/p.split/p.name, target/"labels"/p.split/(Path(p.name).stem+".txt")
            image.parent.mkdir(parents=True, exist_ok=True)
            text.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(self.path(p), image)
            except OSError:
                shutil.copyfile(self.path(p), image)
            text.write_text("".join(self.line(x, task)+"\n" for x in p.labels), encoding="utf-8")
        used = {p.split for p in self.pictures}
        about = {"path": str(target.resolve()), "train": "images/train", "val": "images/val" if "val" in used else "images/train"}
        if "test" in used:
            about["test"] = "images/test"
        about["names"] = dict(enumerate(self.names))
        if task == "pose":
            about.update(kpt_shape=[len(self.keypoints), 3], flip_idx=self.flip, kpt_names=dict.fromkeys(range(len(self.names)), list(self.keypoints)))
        (target/"data.yaml").write_text(yaml.safe_dump(about, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return target/"data.yaml"

    def line(self, x: Label, task: str) -> str:
        x1, y1, x2, y2 = x.box
        values = [(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1]
        if task == "segment":
            values = [v for p in x.polygon or [[x1, y1], [x2, y1], [x2, y2], [x1, y2]] for v in p]
        elif task == "pose":
            values += [v for p in x.points or [[0, 0, 0]]*len(self.keypoints) for v in p]
        return " ".join([str(x.cls), *(f"{v:.6g}" for v in values)])

    def export_zip(self, target: Path, progress=lambda done, total: None) -> Path:
        """The layout of Roboflow, so the file can be uploaded there or opened here again."""
        import yaml
        task, folders = self.task, {"train": "train", "val": "valid", "test": "test"}
        about = {"train": "../train/images", "val": "../valid/images", "test": "../test/images", "nc": len(self.names), "names": self.names}
        if self.keypoints:
            about.update(kpt_shape=[len(self.keypoints), 3], flip_idx=self.flip, kpt_names=dict.fromkeys(range(len(self.names)), list(self.keypoints)))
        partial = Path(target).with_suffix(".partial")
        try:
            with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as z:
                z.writestr("data.yaml", yaml.safe_dump(about, allow_unicode=True, sort_keys=False))
                for done, p in enumerate(self.pictures, 1):
                    z.write(self.path(p), f"{folders[p.split]}/images/{p.name}")
                    z.writestr(f"{folders[p.split]}/labels/{Path(p.name).stem}.txt", "".join(self.line(x, task)+"\n" for x in p.labels))
                    progress(done, len(self.pictures))
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
        return Path(target)

    def snapshot(self) -> dict:
        return deepcopy(self.to_dict())


class Package:
    """Files of an archive or of a folder, by their name with forward slashes."""
    def __init__(self, path: Path):
        self.path, self.zip = Path(path), None
        if self.path.is_dir():
            self.names = [p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file()]
        else:
            try:
                self.zip = zipfile.ZipFile(self.path)
            except (OSError, zipfile.BadZipFile) as error:
                raise Problem("package_damaged", name=self.path.name) from error
            self.names = [i.filename for i in self.zip.infolist() if not i.is_dir()]
        self.names = [n for n in self.names if "__MACOSX" not in n and not PurePosixPath(n).name.startswith(".")]
        self.texts = {n for n in self.names if n.lower().endswith(".txt")}
        self.by_stem = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.zip:
            self.zip.close()

    def size(self, name: str) -> int:
        return self.zip.getinfo(name).file_size if self.zip else (self.path/name).stat().st_size

    def text(self, name: str, limit=20_000_000) -> str:
        if self.size(name) > limit:
            raise Problem("package_damaged", name=self.path.name)
        data = self.zip.read(name) if self.zip else (self.path/name).read_bytes()
        return data.decode("utf-8-sig", errors="replace")

    def copy(self, name: str, target: Path) -> None:
        if self.zip:
            with self.zip.open(name) as source, open(target, "wb") as f:
                shutil.copyfileobj(source, f, 1 << 20)
        else:
            shutil.copyfile(self.path/name, target)

    def pictures(self) -> list[str]:
        return sorted(n for n in self.names if n.lower().endswith(PICTURES))

    def description(self) -> dict:
        import yaml
        files = sorted((n for n in self.names if n.lower().endswith((".yaml", ".yml"))), key=lambda n: (PurePosixPath(n).name != "data.yaml", n.count("/")))
        for name in files:
            try:
                found = yaml.safe_load(self.text(name))
            except yaml.YAMLError:
                continue
            if isinstance(found, dict) and found.get("names"):
                return found
        return {}

    def label_text(self, picture: str) -> str | None:
        parts = list(PurePosixPath(picture).with_suffix(".txt").parts)
        candidates = ["/".join(parts)]
        if "images" in parts:
            last = len(parts)-1-parts[::-1].index("images")
            candidates.insert(0, "/".join([*parts[:last], "labels", *parts[last+1:]]))
        name = next((c for c in candidates if c in self.texts), None)
        return self.text(name) if name else None


# ---------------------------------------------------------------- small helpers

def clip(value: float) -> float:
    return float(min(1., max(0., value)))


def clean_box(box) -> list[float] | None:
    x1, y1, x2, y2 = (clip(v) for v in box)
    x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
    return [x1, y1, x2, y2] if x2-x1 > 1e-4 and y2-y1 > 1e-4 else None


def box_around(points) -> list[float] | None:
    p = np.asarray(points, float)[:, :2]
    return clean_box([*p.min(0), *p.max(0)])


def parse_label(line: str, keypoints: list[int] | None, classes: int) -> Label | None:
    """One line of a label file. None: not readable."""
    try:
        first, *values = line.split()
        cls, values = int(float(first)), [float(v) for v in values]
    except ValueError:
        return None
    if not 0 <= cls < classes or not np.isfinite(values).all():
        return None
    if keypoints and len(values) == 4+keypoints[0]*keypoints[1]:
        x, y, w, h = values[:4]
        box, rest = clean_box([x-w/2, y-h/2, x+w/2, y+h/2]), np.reshape(values[4:], keypoints)
        points = [[clip(p[0]), clip(p[1]), int(p[2]) if len(p) > 2 else (VISIBLE if p[0] or p[1] else 0)] for p in rest.tolist()]
        return Label(cls, box, None, points if any(p[2] for p in points) else None) if box else None
    if len(values) == 4:
        x, y, w, h = values
        box = clean_box([x-w/2, y-h/2, x+w/2, y+h/2])
        return Label(cls, box) if box else None
    if len(values) >= 6 and len(values) % 2 == 0:
        polygon = [[clip(x), clip(y)] for x, y in zip(values[::2], values[1::2])]
        box = box_around(polygon)
        return Label(cls, box, polygon) if box else None
    return None


def split_folders(about: dict) -> dict[str, str]:
    """Folder names the description gives to train, val and test, for example ../test_moved/images."""
    found = {}
    for key, value in about.items():
        if SPLIT_WORDS.get(str(key).lower()) and isinstance(value, str):
            for part in PurePosixPath(value.replace("\\", "/")).parts:
                if part.lower() not in ("..", ".", "/", "images"):
                    found.setdefault(part.lower(), SPLIT_WORDS[str(key).lower()])
    return found


def split_of(name: str, folders: dict[str, str]) -> str:
    parts = [p.lower() for p in PurePosixPath(name).parts[:-1]]
    return next((SPLIT_WORDS[p] for p in parts if p in SPLIT_WORDS), None) or next((folders[p] for p in parts if p in folders), "train")


def picture_size(path: Path) -> list[int] | None:
    from PIL import Image
    try:
        with Image.open(path) as image:
            w, h = image.size
            turned = image.format == "JPEG" and image.getexif().get(274, 1) >= 5       # taken with the camera on its side
        return [h, w] if turned else [w, h]
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None


def spread(items: list, count: int) -> list:
    if count <= 0 or not items:
        return []
    return items if len(items) <= count else [items[i] for i in np.linspace(0, len(items)-1, count, dtype=int)]


def classes_in(run: Path) -> Counter:
    """How often each class was found in an analysis."""
    with database(Path(run)/"records.sqlite") as db:
        return Counter(dict(db.execute("SELECT json_extract(d.value,'$.label'),COUNT(*) FROM frames f, json_each(f.detections) d "
                                       "WHERE json_extract(d.value,'$.track_id') IS NOT NULL OR json_extract(d.value,'$.source')='human' GROUP BY 1").fetchall()))


def listed(folder: Path) -> list[Path]:
    """Data sets, the one changed last first."""
    found = [p for p in Path(folder).iterdir() if (p/FILE).is_file()] if Path(folder).is_dir() else []
    return sorted(found, key=lambda p: -(p/FILE).stat().st_mtime)
