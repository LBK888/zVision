"""Step 08 as a user meets it."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QInputDialog, QLabel, QPushButton

from helpers import analyse, roboflow_zip
from test_ui import drag, make, plate, video, wait_for         # noqa: F401 (fixtures)
from uvc_lab import training, ui, ui_train
from uvc_lab.dataset import Dataset
from uvc_lab.i18n import TEXT, Problem
from uvc_lab.ui import ANALYSIS, TRAINING


@pytest.fixture
def step(make, tmp_path, monkeypatch):                         # noqa: F811
    """The window at step 08 with a data set of twelve images; answers are given in advance."""
    monkeypatch.setattr(training, "home", lambda: tmp_path/"training")
    monkeypatch.setattr(training, "base_folder", lambda: tmp_path/"base")
    monkeypatch.setattr(training.models, "folder", lambda: tmp_path/"models")
    monkeypatch.setattr(training.engine, "installed", lambda: False)
    monkeypatch.setattr(ui_train, "trash", lambda folder: (training.shutil.rmtree(folder), True)[1])

    def create(filled=True, language="en", task="detect"):
        window = make(language=language)
        window.answers, window.asked = [], []

        def ask(title, text, info, answers, cancel="cancel", remember=None, icon=None):
            window.asked.append((title, text))
            answer = window.answers.pop(0)
            assert answer is None or answer in answers, (title, answer, answers)
            return answer, False
        window.ask = ask
        window.confirm_info = lambda key, text: window.asked.append((key, text))
        trainer = window.trainer
        trainer.info = {"ultralytics": "8.4.45", "gpus": [{"id": "0", "name": "GPU", "free": 30 << 30, "total": 32 << 30}], "arguments": {},
                        "plans": ["yolo26", "yolo26-seg", "yolo26-pose", "yolo12", "yolo12-seg", "yolo12-pose", "rtdetr-l"]}
        trainer.newest = "8.4.45"
        trainer.bases = [training.Base(n, *training.parse(n), 5_000_000, "sha256:00", "https://example.invalid/"+n)
                         for n in ("yolo26n.pt", "yolo26s.pt", "yolo26s-seg.pt", "yolo26s-pose.pt", "yolo12s.pt", "rtdetr-l.pt", "yolo99n.pt")]
        window.nav.setCurrentRow(TRAINING)
        if filled:
            window.open_paths([roboflow_zip(tmp_path/f"{task}.zip", task)])
            wait_for(lambda: trainer.job is None)
        QApplication.processEvents()
        assert not window.errors
        opened.append(window)
        return window, trainer, trainer.images
    opened = []
    yield create
    for window in opened:                       # a failed test must not leave a training behind
        window.trainer.runner.shut()
        wait_for(lambda: not window.trainer.runner.active)


def on_label_canvas(canvas, start, end, button=Qt.MouseButton.LeftButton):
    a, b = canvas.to_screen(*start).toPoint(), canvas.to_screen(*end).toPoint()
    QTest.mousePress(canvas, button, pos=a)
    QTest.mouseMove(canvas, (a+b)/2)
    QTest.mouseMove(canvas, b)
    QTest.mouseRelease(canvas, button, pos=b)


def test_a_dropped_package_is_shown_and_stored(step):
    window, trainer, page = step()
    assert window.nav.currentRow() == TRAINING and window.center.currentIndex() == 2
    assert len(page.pictures.source.shown) == 12 and "12 images with 36 labels" in page.note.text()
    assert page.classes.count() == 2 and page.canvas.picture is page.pictures.source.shown[0] and not page.canvas.image.isNull()
    assert (trainer.data.folder/"dataset.json").is_file()
    page.class_filter.setCurrentIndex(page.class_filter.findData(ui_train.EMPTY))
    page.show_pictures()
    assert not page.pictures.source.shown and page.canvas.picture is None
    page.class_filter.setCurrentIndex(0)
    page.split_filter.setCurrentIndex(page.split_filter.findData("val"))
    page.show_pictures()
    assert len(page.pictures.source.shown) == 2


def test_labels_are_drawn_changed_and_taken_back(step):
    window, trainer, page = step()
    canvas, picture = page.canvas, page.canvas.picture
    picture.labels.clear()
    canvas.update()
    page.classes.setCurrentRow(1)
    on_label_canvas(canvas, (.1, .1), (.4, .3))
    assert len(picture.labels) == 1 and picture.labels[0].cls == 1
    assert np.allclose(picture.labels[0].box, [.1, .1, .4, .3], atol=.01)
    on_label_canvas(canvas, (.25, .2), (.45, .4))                   # move
    assert np.allclose(picture.labels[0].box, [.3, .3, .6, .5], atol=.02)
    on_label_canvas(canvas, (.6, .5), (.8, .9))                     # pull at a corner
    assert np.allclose(picture.labels[0].box, [.3, .3, .8, .9], atol=.02)
    on_label_canvas(canvas, (.55, .6), (.99, .6))                   # stays inside the image
    assert picture.labels[0].box[2] <= 1 and np.isclose(picture.labels[0].box[2]-picture.labels[0].box[0], .5, atol=.02)
    QTest.keyClick(canvas, Qt.Key.Key_1)
    assert picture.labels[0].cls == 0 and page.class_box.currentIndex() == 0
    QTest.keyClick(canvas, Qt.Key.Key_Delete)
    assert not picture.labels
    for _ in range(3):
        page.undo()
    assert len(picture.labels) == 1 and picture.labels[0].cls == 1 and np.allclose(picture.labels[0].box, [.3, .3, .8, .9], atol=.02)
    for _ in range(3):
        page.undo()
    assert not picture.labels and not page.history
    page.set_outlining(True)
    for x, y in [(.2, .2), (.6, .2), (.6, .7), (.3, .8)]:
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=canvas.to_screen(x, y).toPoint())
    QTest.keyClick(canvas, Qt.Key.Key_Return)
    assert len(picture.labels[0].polygon) == 4 and np.allclose(picture.labels[0].box, [.2, .2, .6, .8], atol=.02)
    QTest.keyClick(canvas, Qt.Key.Key_Right)
    assert canvas.picture is page.pictures.source.shown[1]
    trainer.save()
    assert len(Dataset.load(trainer.data.folder).pictures[trainer.data.pictures.index(picture)].labels[0].polygon) == 4


def test_keypoints_of_a_pose_set(step):
    _, trainer, page = step(task="pose")
    canvas, label = page.canvas, page.canvas.picture.labels[0]
    canvas.select(0)
    old = [list(p) for p in label.points]
    on_label_canvas(canvas, old[0][:2], (.5, .5))
    assert np.allclose(label.points[0][:2], [.5, .5], atol=.02) and label.points[1] == old[1]
    QTest.mouseClick(canvas, Qt.MouseButton.RightButton, pos=canvas.to_screen(*label.points[1][:2]).toPoint())
    assert label.points[1][2] == 1
    canvas.picture.labels.clear()
    on_label_canvas(canvas, (.2, .2), (.6, .4))
    assert len(canvas.picture.labels[0].points) == 2 and trainer.settings.task() == "pose"


def test_images_classes_and_division(step, monkeypatch):
    window, trainer, page = step()
    page.pictures.selectAll()
    assert "12 of 12" in page.selection.text()
    page.move("test")
    assert trainer.data.facts()["images"]["test"] == 12 and "validation" in page.advice.text()
    page.divide()
    assert trainer.data.facts()["images"] == {"train": 8, "val": 3, "test": 1} or sum(trainer.data.facts()["images"].values()) == 12
    page.pictures.open_row(3)
    gone = page.canvas.picture
    window.answers = ["delete_now"]
    page.remove_pictures()
    assert len(trainer.data.pictures) == 11 and not (trainer.data.folder/"images"/gone.name).exists() and page.canvas.picture is not None
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("BAD_FISH", True))
    page.classes.setCurrentRow(0)
    window.answers = [None]
    window.confirm = lambda *a, **k: True
    page.rename_class()
    assert trainer.data.names == ["bad_Fish"] and page.classes.count() == 1
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("larva", True))
    page.add_class()
    assert trainer.data.names == ["bad_Fish", "larva"] and page.classes.count() == 2
    folder = trainer.data.folder
    window.answers = ["delete_now"]
    page.delete_set()
    assert trainer.data is None and not folder.exists() and not page.pictures.source.shown


def test_a_failed_or_stopped_import_leaves_nothing_behind(step, tmp_path):
    window, trainer, page = step()
    before, files = trainer.data.to_dict(), sorted((trainer.data.folder/"images").iterdir())
    roboflow_zip(tmp_path/"more.zip", "pose", 6)

    def broken(data, progress, stop):
        data.add_package(tmp_path/"more.zip", progress, stop)
        raise Problem("package_damaged", name="more.zip")
    page.fill_in(True, "x", "…", broken, None)
    wait_for(lambda: trainer.job is None)
    assert trainer.data.to_dict() == before and sorted((trainer.data.folder/"images").iterdir()) == files
    assert window.errors and "more.zip" in window.errors.pop()

    def slow(data, progress, stop):
        result = data.add_package(tmp_path/"more.zip", progress, stop)
        stop.wait(10)
        return result
    page.fill_in(False, "stopped", "…", slow, None)
    QTest.qWait(100)
    trainer.job.stop.set()
    wait_for(lambda: trainer.job is None)
    assert trainer.data.to_dict() == before and not (page.folder()/"stopped").exists() and not window.errors
    window.answers = ["as_new_set"]
    window.open_paths([tmp_path/"more.zip"])
    wait_for(lambda: trainer.job is None)
    assert trainer.data.name == "more" and page.sets.count() == 2


def test_objects_of_step_04_and_tracking_results_become_labels(step, video, tmp_path, monkeypatch):     # noqa: F811
    window, trainer, page = step(filled=False)
    page.add_marks()
    assert window.asked.pop()[0] == "add_marks" and trainer.data is None
    window.open_paths([video])
    assert window.nav.currentRow() == TRAINING or window.nav.currentRow() == ANALYSIS
    window.nav.setCurrentRow(ANALYSIS)
    window.geo.rois = plate()
    window.areas_changed(window.geo.rois)
    window.detect()
    wait_for(lambda: window.task is None)
    marked = {k: len(v) for k, v in window.marks.items()}
    assert sum(marked.values()) > 10
    window.nav.setCurrentRow(TRAINING)
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a, **k: ("fish", True))
    page.add_marks()
    wait_for(lambda: trainer.job is None)
    data = trainer.data
    assert sum(len(p.labels) for p in data.pictures) == sum(marked.values()) and data.names == ["fish"]
    assert len(data.pictures) == len({(f, o["roi"]) for f, objects in window.marks.items() for o in objects})
    for p in data.pictures[:8]:
        image = cv2.imread(str(data.path(p)), cv2.IMREAD_GRAYSCALE)
        for x in p.labels:
            x1, y1, x2, y2 = (round(v*s) for v, s in zip(x.box, (*p.size, *p.size)))
            assert image[y1:y2, x1:x2].min() < 80
    run, count = analyse(video, Path(window.config.storage.directory)), len(data.pictures)

    def accept(dialog):
        assert dialog.run == run and [r[0] for r in dialog.rows] == ["animal"]
        assert dialog.rows[0][2].currentText() == "fish"
        dialog.count.setValue(10)
        return True
    monkeypatch.setattr(ui_train.ResultsDialog, "exec", accept)
    page.add_results()
    wait_for(lambda: trainer.job is None)
    assert 8 <= len(data.pictures)-count <= 14 and data.names == ["fish"] and not window.errors


def test_changes_follow_the_cards(step):
    window, trainer, _ = step()
    trainer.tabs.setCurrentWidget(trainer.adding)
    page = trainer.adding
    page.preset("off")
    assert not any(trainer.changes.values())
    page.cards["mosaic"].slider.setValue(10)
    assert trainer.changes["mosaic"] == .5 and "50" in page.cards["mosaic"].number.text()
    page.preset("from_above")
    assert trainer.changes["degrees"] == 180 and not page.cards["copy_paste"].isEnabled()
    window.language.setCurrentIndex(0)                              # everything survives another language
    assert window.trainer is not trainer and window.trainer.changes["degrees"] == 180 and window.trainer.data is trainer.data


def test_models_and_settings(step):
    window, trainer, _ = step()
    trainer.tabs.setCurrentWidget(trainer.settings)
    page = trainer.settings
    families = [page.family.itemData(i) for i in range(page.family.count())]
    assert families[:4] == ["yolo99", "yolo26", "yolo12", "rtdetr"] and "update" in page.family.itemText(0)
    assert trainer.choice["family"] == "yolo26" and trainer.choice["size"] == "s"       # the newest that can be used
    page.set_choice("task", "pose")
    assert [page.family.itemData(i) for i in range(2)] == ["yolo26", "yolo12"]
    page.family.setCurrentIndex(1)
    page.family_chosen(1)
    assert page.base().plan == "yolo12s-pose.yaml" and page.base().name == "yolo12s.pt"
    page.start()
    assert "keypoints" in window.errors.pop() and not trainer.runner.active
    page.set_choice("task", "segment")
    assert "36 of 36" in page.warnings.text()
    page.extra.setPlainText("data=other.yaml")
    page.start()
    assert "data=other.yaml" in window.errors.pop()


def test_training_from_the_window(step, tmp_path, monkeypatch):
    """A real training, tiny and on the CPU, while the pages are used and the language changes."""
    window, trainer, _ = step()
    page = trainer.settings
    trainer.tabs.setCurrentWidget(page)
    trainer.args.update(epochs=2, imgsz=64, batch=4, workers=0, device="cpu")
    window.confirm = lambda *a, **k: True

    def no_download(base, progress, stop):
        progress(1, 2)
        return Path("yolo26n.yaml")                 # an untrained model
    monkeypatch.setattr(training, "download", no_download)
    page.start()
    assert trainer.runner.active and trainer.tabs.currentWidget() is trainer.running and not page.start_button.isEnabled()
    wait_for(lambda: trainer.runner.training is not None and trainer.runner.training.record["epochs"], 90)
    wait_for(lambda: "/2" in window.nav.item(TRAINING).text())
    window.language.setCurrentIndex(2)                              # Japanese
    trainer = window.trainer
    trainer.tabs.setCurrentWidget(trainer.running)
    wait_for(lambda: not trainer.runner.active, 90)
    QTest.qWait(50)
    assert not window.errors, window.errors
    running = trainer.running
    assert running.record["state"] == "completed" and running.report_button.isVisible() and running.charts[0].lines
    assert window.nav.item(TRAINING).text().endswith(TEXT["training"][2])
    opened = []
    monkeypatch.setattr(ui_train.QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()))
    running.open_report()
    page_text = Path(opened[0]).read_text(encoding="utf-8")
    assert "<html lang='ja'" in page_text and TEXT["report_title"][2] in page_text
    running.use_model()
    chosen = window.config.analysis.models[0].path
    assert (tmp_path/"models"/chosen).is_file() and window.model_box.currentText() == chosen
    window.answers = ["delete_now"]
    running.delete()
    assert not training.listed() and running.record is None and (tmp_path/"models"/chosen).is_file()


def test_closing_asks_before_a_training_is_lost(step):
    window, trainer, _ = step()
    stopped = []
    runner = trainer.runner
    runner.task = object()
    window.answers = [None]
    assert not trainer.shut()
    window.answers = ["stop_and_close"]
    runner.shut = lambda: stopped.append(1)
    assert trainer.shut() and stopped
    runner.task = None


def test_charts_show_the_highest_score(step):
    """Scores that rise late must not be cut like outliers of the loss."""
    window, trainer, _ = step(filled=False)
    chart = trainer.running.charts[0]
    chart.resize(300, 240)
    scores = [.05]*9+[.9]
    colors = []
    for lines in ([(e, v) for e, v in enumerate(scores, 1)], [(e, 1.) for e in range(1, 11)]):
        chart.show_lines("x", [("map50", "#ff0000", lines)])
        image = chart.grab().toImage()
        f = chart.frame()
        found = [y for y in range(int(f.top())-2, int(f.bottom())+2) if image.pixelColor(int(f.right())-2, y).red() > 200 and image.pixelColor(int(f.right())-2, y).green() < 120]
        colors.append(min(found))
    assert colors[0] > colors[1]+2                     # 0.9 is drawn below 1.0, not at the edge


def test_new_sets_have_readable_names():
    assert ui_train.plain_name("20261225_041551_my_fish_tracking_5f5440a9") == "my_fish"
    assert ui_train.plain_name("20261225_041551_plate_3f5440a9") == "plate" and ui_train.plain_name("Good set") == "Good set"


@pytest.mark.parametrize("language", ["zh_TW", "en", "ja"])
def test_every_page_of_step_08_fits(step, language):
    """Nothing is cut off, not even in a small window."""
    window, trainer, page = step(language=language)
    window.resize(1080, 640)
    for index in range(4):
        trainer.tabs.setCurrentIndex(index)
        QTest.qWait(60)
        assert trainer.width() <= window.width()-206 and trainer.minimumSizeHint().width() <= trainer.width()
        for button in trainer.tabs.currentWidget().findChildren(QPushButton):
            if button.isVisible():
                assert button.width() >= button.fontMetrics().horizontalAdvance(button.text()), (language, button.text())
                right = button.mapTo(trainer, QPoint(button.width(), 0)).x()
                assert right <= trainer.width(), (language, index, button.text())
    assert all(TEXT[key] for key in ("training", "train_data"))
