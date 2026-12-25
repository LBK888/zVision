"""Training data and short real trainings, without the window."""
import json
import re
import zipfile

import cv2
import numpy as np
import pytest

from helpers import analyse, fish_pictures, plate_video, roboflow_zip
from uvc_lab import augment, dataset, training, training_report
from uvc_lab.dataset import Dataset, Label, Picture
from uvc_lab.i18n import Problem


def packed(tmp_path, task="detect", **options):
    data = Dataset(tmp_path/f"set-{task}")
    return data, data.add_package(roboflow_zip(tmp_path/f"{task}.zip", task, **options))


# ------------------------------------------------------------------- Roboflow packages

@pytest.mark.parametrize("task", ["detect", "segment", "pose"])
def test_a_package_keeps_everything_through_import_and_export(tmp_path, task):
    data, result = packed(tmp_path, task)
    assert (result["images"], result["objects"], result["bad"], result["without_file"]) == (12, 36, 0, 0)
    assert data.names == ["Good_Fish", "bad_Fish"] and data.task == task
    facts = data.facts()
    assert facts["images"] == {"train": 9, "val": 2, "test": 1}         # the folder of the test images has an unusual name
    assert sum(map(sum, facts["objects"].values())) == 36
    data.save()
    again = Dataset.load(data.folder)
    assert again.to_dict() == data.to_dict()
    target = data.export_zip(tmp_path/"out.zip")
    back = Dataset(tmp_path/"back")
    back.add_package(target)
    assert back.facts() == facts and back.names == data.names and len(back.keypoints) == len(data.keypoints)
    for a, b in zip(sorted(data.pictures, key=lambda p: p.name), sorted(back.pictures, key=lambda p: p.name)):
        assert a.name == b.name and a.size == b.size
        for x, y in zip(a.labels, b.labels):
            assert x.cls == y.cls and np.allclose(x.box, y.box, atol=2e-5)
            assert (x.polygon is None) == (y.polygon is None) and (x.points is None) == (y.points is None)
            if x.points:
                assert np.allclose(x.points, y.points, atol=2e-5)


def test_boxes_are_where_the_fish_are(tmp_path):
    data, _ = packed(tmp_path)
    picture = min(data.pictures, key=lambda p: p.name)
    image, objects = next(iter(fish_pictures(1)))
    h, w = image.shape[:2]
    for label, (cls, outline, *_ ) in zip(picture.labels, objects):
        assert label.cls == cls and np.allclose(np.multiply(label.box, [w, h, w, h]), [*outline.min(0), *outline.max(0)], atol=.02)


def test_a_malicious_or_odd_package_does_no_harm(tmp_path):
    ok, picture = cv2.imencode(".jpg", np.full((40, 60, 3), 90, np.uint8))
    path = tmp_path/"odd.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data.yaml", "names: {0: a, 1: b}\ntrain: ../train/images")
        for name in ("../../evil.jpg", "C:/evil2.jpg", "train/images/con:x?.jpg", "train/images/same.jpg", "valid/images/same.jpg"):
            z.writestr(name, picture.tobytes())
        z.writestr("train/images/broken.jpg", b"not an image")
        z.writestr("train/labels/same.txt", "0 .5 .5 .2 .2\n7 .5 .5 .2 .2\n0 nan .5 .2 .2\nx\n0 .5 .5\n1 1.2 .5 .6 .4\n")
        z.writestr("__MACOSX/train/images/._same.jpg", b"x")
    data = Dataset(tmp_path/"inside"/"set")
    result = data.add_package(path)
    assert result["images"] == 5 and result["bad"] == 5 and result["objects"] == 2
    assert {p.name for p in (data.folder/"images").iterdir()} == {p.name for p in data.pictures}
    assert not list(tmp_path.glob("*evil*")) and not list(tmp_path.parent.glob("evil*"))
    boxes = [x.box for p in data.pictures for x in p.labels]
    assert all(0 <= v <= 1 for b in boxes for v in b) and boxes[1] == pytest.approx([.9, .3, 1, .7])


@pytest.mark.parametrize("content,key", [({}, "package_no_images"), ({"a.jpg": b"x"}, "package_format"), (None, "package_damaged")])
def test_unusable_packages_are_explained(tmp_path, content, key):
    path = tmp_path/"p.zip"
    if content is None:
        path.write_bytes(b"PK broken")
    else:
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("notes.txt", "x")
            for name, data in content.items():
                z.writestr(name, data)
    with pytest.raises(Problem) as error:
        Dataset(tmp_path/"set").add_package(path)
    assert error.value.key == key
    texts = {error.value.text(language) for language in ("zh_TW", "en", "ja")}
    assert len(texts) == 3 and all("p.zip" in t for t in texts)


def test_joining_packages_matches_classes_by_name(tmp_path):
    data, _ = packed(tmp_path)
    more = Dataset(tmp_path/"more")
    more.add_package(roboflow_zip(tmp_path/"b.zip", count=6, names=("BAD_fish", "ghost")))
    result = data.add_package(tmp_path/"b.zip")
    assert result["images"] == 6 and data.names == ["Good_Fish", "bad_Fish", "ghost"]
    counts = np.sum(list(data.facts()["objects"].values()), 0)
    assert counts.tolist() == [24, 12+12, 6]
    assert len({p.name for p in data.pictures}) == 18 == len(list((data.folder/"images").iterdir()))
    poses = Dataset(tmp_path/"poses")
    poses.keypoints, poses.flip = ["a", "b", "c"], [0, 1, 2]
    with pytest.raises(Problem, match="keypoints"):
        poses.add_package(roboflow_zip(tmp_path/"c.zip", "pose", 3))


# ------------------------------------------------------------------- classes and division

def many(count=200, copies=1, recordings=10):
    data = Dataset(".")
    data.names = ["a", "b", "c"]
    for i in range(count):
        for c in range(copies):
            data.pictures.append(Picture(f"film{i % recordings}_mp4-{i:04d}_jpg.rf.{i*10+c:032x}.jpg", labels=[Label(i % 3, [.1, .1, .2, .2])]))
    return data


def test_dividing_keeps_copies_and_recordings_together():
    data = many(100, copies=3)
    data.divide((70, 20, 10), False, 5)
    assert data.facts()["images"] == {"train": 210, "val": 60, "test": 30}
    split = {}
    for p in data.pictures:
        assert split.setdefault(p.original, p.split) == p.split
    data.divide((70, 20, 10), True, 5)
    films = {p.recording: set() for p in data.pictures}
    for p in data.pictures:
        films[p.recording].add(p.split)
    assert len(films) == 10 and all(len(s) == 1 for s in films.values())
    assert data.facts()["images"] == {"train": 210, "val": 60, "test": 30}
    data.divide((1, 0, 0), False)
    assert data.facts()["images"] == {"train": 300, "val": 0, "test": 0}
    with pytest.raises(Problem):
        data.divide((0, 50, 50), False)


def test_new_images_follow_their_recording():
    data = many(100)
    data.divide((70, 20, 10), True, 1)
    where = {p.recording: p.split for p in data.pictures}
    new = [Picture(f"film3_mp4-{i}.jpg") for i in range(900, 905)]+[Picture(f"clip{i}-1.jpg") for i in range(100)]
    data.pictures += new
    data.place_new(new, (70, 20, 10))
    assert {p.split for p in new[:5]} == {where["film3_mp4"]}
    shares = data.facts()["images"]
    assert abs(shares["train"]-.7*205) < 4 and abs(shares["val"]-.2*205) < 4


def test_classes_can_be_renamed_joined_and_removed():
    data = many(9)
    data.rename_class(0, " fish ")
    data.rename_class(2, "FISH")
    assert data.names == ["fish", "b"] and [p.labels[0].cls for p in data.pictures] == [0, 1, 0]*3
    data.remove_class(0)
    assert data.names == ["b"] and [len(p.labels) for p in data.pictures] == [0, 1, 0]*3 and data.pictures[1].labels[0].cls == 0
    with pytest.raises(Problem):
        data.rename_class(0, " ")


# ------------------------------------------------------------------- results of the tracking

def test_corrected_tracks_become_labels(tmp_path):
    from uvc_lab.editor import runs
    run = analyse(plate_video(tmp_path/"plate.mp4"), tmp_path/"runs")
    streams = runs.streams(run)
    result, reader = runs.load(run, streams[0])
    reader.release()
    result.doc.set_box(3, 11, (5, 5, 25, 25))
    result.doc.delete_range(3, 20, 24)                  # now an animal is missing on these frames
    runs.apply(result, result.doc)
    classes = dataset.classes_in(run)
    assert set(classes) == {"animal"}
    data = Dataset(tmp_path/"set")
    added = data.add_run(run, 40, {"animal": "fish"})
    assert 35 <= len(added) <= 45 and data.names == ["fish"]
    assert len({p.recording for p in added}) == len(streams)
    here = {int(p.name[-10:-4]): p for p in added if p.origin.endswith(streams[0])}
    assert 11 in here and not {20, 21, 22, 23, 24} & set(here)
    w, h = here[11].size
    assert any(np.allclose(np.multiply(x.box, [w, h, w, h]), [5, 5, 25, 25], atol=.01) for x in here[11].labels)
    for number, p in here.items():                      # dark animals on a light plate
        image = cv2.imread(str(data.path(p)), cv2.IMREAD_GRAYSCALE)
        assert image.shape == (h, w) and len(p.labels) == 3
        for x in p.labels if number != 11 else ():
            x1, y1, x2, y2 = (round(v*s) for v, s in zip(x.box, (w, h, w, h)))
            assert image[y1:y2, x1:x2].min() < 80
    assert not data.add_run(run, 5, {})


# ------------------------------------------------------------------- augmentation

def test_every_change_can_be_shown():
    pictures = augment.sample_pictures(120)
    assert len(pictures) == 4 and all(p.shape == (120, 120, 3) for p in pictures)
    for c in augment.CHANGES:
        shown = augment.show(c.key, c.high, pictures[0], pictures[1:], (40, 40, 70, 60))
        assert shown.shape == (120, 120, 3) and shown.dtype == np.uint8, c.key
        assert not np.array_equal(shown, pictures[0]), c.key
        assert np.array_equal(augment.show(c.key, 0, pictures[0], pictures[1:]), pictures[0])
    assert all(set(p) == {c.key for c in augment.CHANGES} for p in augment.PRESETS.values())


def test_quality_changes_the_wanted_share_of_images():
    image = augment.sample_pictures(64)[0]
    every = augment.Quality({k: 1. for k in augment.QUALITY})({"img": image.copy(), "cls": 1})
    assert every["cls"] == 1 and every["img"].shape == image.shape and every["img"].flags["C_CONTIGUOUS"] and not np.array_equal(every["img"], image)
    half = augment.Quality({"gray": .5}, 1.0, transforms=None)
    colored = np.dstack([image[..., 0], image[..., 1]//2, image[..., 2]])
    changed = sum(not np.array_equal(half({"img": colored.copy()})["img"], colored) for _ in range(400))
    assert 150 < changed < 250


# ------------------------------------------------------------------- models and settings

def test_base_models_are_recognised():
    assert training.parse("yolo26n-pose.pt") == ("yolo26", "n", "pose") and training.parse("yolov8x.pt") == ("yolov8", "x", "detect")
    assert training.parse("rtdetr-l.pt") == ("rtdetr", "l", "detect") and training.parse("yolov5su.pt") == ("yolov5", "s", "detect")
    for other in ("yolo26n-cls.pt", "sam_b.pt", "yolo26n-obb.pt", "yolov8s-world.pt", "FastSAM-s.pt", "yolo26n.onnx"):
        assert training.parse(other) is None, other
    base = training.Base("yolo12s.pt", "yolo12", "s", "detect")
    found = training.with_plans([base], ["yolo12", "yolo12-seg", "yolo12-pose"])
    assert [(b.task, b.plan) for b in found] == [("detect", ""), ("segment", "yolo12s-seg.yaml"), ("pose", "yolo12s-pose.yaml")]
    assert sorted(["yolov8", "rtdetr", "yolo26", "yolo12"], key=training.order) == ["yolo26", "yolo12", "yolov8", "rtdetr"]


def test_extra_arguments():
    known = {"nbs": 64, "rect": False, "classes": None}
    assert training.extra_arguments("nbs = 32\n# note\nrect=True\nclasses=[0, 1]", known) == {"nbs": 32, "rect": True, "classes": [0, 1]}
    for wrong in ("nbs", "unknown=1", "data=x.yaml", "project=C:/", "classes=[1"):
        with pytest.raises(Problem):
            training.extra_arguments(wrong, known)


# ------------------------------------------------------------------- a real training, tiny and on the CPU

@pytest.fixture
def small(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "home", lambda: tmp_path/"training")
    monkeypatch.setattr(training, "base_folder", lambda: tmp_path/"base")
    monkeypatch.setattr(training.engine, "installed", lambda: False)
    data = Dataset(tmp_path/"training/datasets/set", "Fish = 1")
    data.add_package(roboflow_zip(tmp_path/"p.zip", count=10, split=(.6, .2)))
    data.save()

    def create(task="detect", weights="yolo26n.yaml", **args):
        events = []
        t = training.Training.create(data, task, weights, "", {"epochs": 2, "imgsz": 64, "batch": 4, "workers": 0, "device": "cpu", **args},
                                     augment.PRESETS["from_above"] | {"noise": 1.}, "Small model", str(weights), lambda k, d: events.append((k, d)))
        t.events = events
        return t
    create.data = data
    return create


def test_training_report_and_use(small, tmp_path, monkeypatch):
    t = small()
    before = {p.name: p.read_bytes() for p in (small.data.folder/"images").iterdir()}
    folder = t.run()
    r = json.loads((folder/"training.json").read_text(encoding="utf-8"))
    assert r["state"] == "completed" and [e["epoch"] for e in r["epochs"]] == [1, 2] and r["test_split"] == "test"
    assert {"train_start", "train_batch", "train_epoch", "train_testing", "train_done"} <= {k for k, _ in t.events}
    assert r["environment"]["device"] == "CPU" and (folder/r["best"]).is_file()
    assert {p.name: p.read_bytes() for p in (small.data.folder/"images").iterdir()} == before and not (folder/"data").exists()
    pages = {}
    for language in ("zh_TW", "en", "ja"):
        page = training_report.write_report(folder, language).read_text(encoding="utf-8")
        pages[language] = page
        assert page.count("<svg") == 3 and page.count("<img") >= 4 and not re.search(r"(src|href)=[\"'](?!data:)", page)
        assert "Fish = 1" in page and "Good_Fish" in page
    assert len(set(pages.values())) == 3
    from openpyxl import load_workbook
    book = load_workbook(folder/"report.xlsx")
    assert book.sheetnames == ["Summary", "Epochs", "Classes", "Dataset", "Settings"] and book["Epochs"].max_row == 3
    monkeypatch.setattr(training.models, "folder", lambda: tmp_path/"models")
    first, second = training.publish(folder, "New model"), training.publish(folder, "New model")
    assert first == second == tmp_path/"models/New-model.pt"
    first.write_bytes(b"another model")
    assert training.publish(folder, "New model").name == "New-model-2.pt"


def test_late_progress_is_drawn_in_full():
    late = [("map50", "#000", [(n, .05) for n in range(1, 10)]+[(10, .9)])]
    spike = [("loss", "#000", [(1, 100.)]+[(n, 2.) for n in range(2, 11)])]
    score, loss = (training_report.chart("x", lines, None, lambda key, **values: key) for lines in (late, spike))
    assert ">0.8<" in score.replace(" ", "") and ">100<" not in loss.replace(" ", "")


def test_an_epoch_is_known_before_the_training_can_continue_from_it(tmp_path, monkeypatch, capsys):
    """The training may be ended at any moment. An epoch that was saved but not reported would be missing in the report."""
    import ultralytics
    from types import SimpleNamespace
    from uvc_lab import train_job
    (tmp_path/"last.pt").write_bytes(b"model")
    trainer = SimpleNamespace(epoch=2, epochs=4, tloss=None, label_loss_items=lambda loss: {"loss": 1.}, metrics={}, fitness=.5, last=tmp_path/"last.pt", train_loader=[1])

    class Model:
        task, calls = "detect", {}

        def __init__(self, weights):
            pass

        def add_callback(self, event, function):
            self.calls[event] = function

        def train(self, **settings):
            self.calls["on_train_epoch_start"](trainer)
            self.calls["on_train_batch_end"](trainer)
            monkeypatch.setattr(train_job.shutil, "copyfile", self.ended)
            self.calls["on_model_save"](trainer)

        def ended(self, *_):
            raise KeyboardInterrupt
    monkeypatch.setattr(ultralytics, "YOLO", Model, raising=False)
    monkeypatch.setattr(ultralytics, "settings", {}, raising=False)
    with pytest.raises(KeyboardInterrupt):
        train_job.train({"folder": str(tmp_path), "base_folder": str(tmp_path), "stop_file": str(tmp_path/"stop"), "weights": "x.pt", "task": "detect", "args": {}, "data": ""})
    assert '"epoch": 3' in capsys.readouterr().out.splitlines()[-1] and not (tmp_path/"resume.pt").exists()


def test_a_stopped_training_can_be_finished_or_continued(small):
    t = small(epochs=40)
    t.status = lambda kind, data: t.stop() if kind == "train_epoch" and data["epoch"] == 2 else None
    t.run()
    assert t.record["state"] == "completed" and t.record["stopped_early"] and 2 <= len(t.record["epochs"]) <= 4 and not t.can_continue
    t = small(epochs=4)
    t.status = lambda kind, data: (t.stop(), t.stop()) if kind == "train_epoch" and data["epoch"] == 2 else None
    t.run()
    assert t.record["state"] == "stopped" and t.can_continue
    again = training.Training(t.folder)
    again.run()
    assert again.record["state"] == "completed" and [e["epoch"] for e in again.record["epochs"]] == [1, 2, 3, 4]


def test_problems_of_a_training_are_explained(small, tmp_path):
    with pytest.raises(Problem) as error:
        small("segment").run()                      # a model for boxes cannot learn outlines
    assert error.value.key == "base_other_task" and "輪廓" in error.value.text("zh_TW") and "Outlines" in error.value.text("en")
    with pytest.raises(Problem) as error:
        small("pose")
    assert error.value.key == "no_keypoints"
    t = small(optimizer="nonsense")
    with pytest.raises(RuntimeError, match="not found"):
        t.run()
    assert t.record["state"] == "failed" and t.record["error"]
    small.data.divide((1, 0, 0), False)
    with pytest.raises(Problem) as error:
        small()
    assert error.value.key == "no_validation_images"
    for p in small.data.pictures:
        p.labels.clear()
    with pytest.raises(Problem) as error:
        small()
    assert error.value.key == "no_training_images"
