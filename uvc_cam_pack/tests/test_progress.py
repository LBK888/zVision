"""How far an analysis is: what the two bars in the middle of the image show."""

import numpy as np
import pytest

from helpers import TestJob, analyse, picture, plate, plate_video
from uvc_lab import analysis, engine, progress
from uvc_lab.config import AppConfig
from uvc_lab.progress import EFFORT, Progress
from uvc_lab.storage import write_image


def follow(tmp_path, source, tracker="ukf", animals=0, rois=None, **more):
    config = AppConfig()
    config.storage.directory, config.capture.min_free_gb = str(tmp_path/"runs"), 0
    config.geometry.rois = rois or plate()
    config.analysis.tracker, config.analysis.animals_per_roi = tracker, animals
    config.analysis.sequence_interval_s = 1
    for name, value in more.items():
        setattr(config.analysis, name, value)
    events, pictures = [], []
    run = TestJob(config, source, lambda kind, data: events.append((kind, data)), lambda stream, image: pictures.append((stream, image))).run()
    return run, [data for kind, data in events if kind == "analysis_progress"], pictures


@pytest.fixture
def every_message(monkeypatch):
    monkeypatch.setattr(progress, "EVERY", 0)


def test_one_image_that_is_divided(tmp_path, every_message):
    """Both wells are analysed together, so the complete first image is shown, once."""
    _, told, pictures = follow(tmp_path, plate_video(tmp_path/"plate.mp4"))
    assert [name for name, _ in pictures] == ["video"]
    assert pictures[0][1].shape == picture(0).shape and np.any(pictures[0][1] != picture(0))
    assert {(d["together"], d["areas"]) for d in told} == {(2, 2)}
    assert [d["step"] for d in told if d["step_current"] == 40] == ["detect"] and told[-1]["step"] == "report"
    assert [d["finished"] for d in told if d["step"] == "detect"] == [0]*40 and told[-1]["finished"] == 2
    check(told, 40)


def test_recorded_cells_one_after_the_other(tmp_path, every_message):
    """Every cell is shown once, with its first image, and the bar above starts again."""
    for cell in ("a", "b", "c"):
        for f in range(8):
            write_image(tmp_path/"photos"/cell/f"{f}.png", picture(f)[:, :180])
    from uvc_lab.config import ROI
    _, told, pictures = follow(tmp_path, tmp_path/"photos", rois=[ROI()])
    assert len(pictures) == 3 and len({name for name, _ in pictures}) == 3
    detect = [d for d in told if d["step"] == "detect"]
    assert [d["part"] for d in detect[7::8]] == [1, 1, 1] and [d["finished"] for d in detect[::8]] == [0, 1, 2]
    assert all(d["part"] < .2 for d in detect[::8])
    check(told, 24)


def test_identities_and_the_second_look_at_the_images(tmp_path, every_message, monkeypatch):
    """Nothing that takes time happens without a word: idtracker.ai, drawing and the report."""
    monkeypatch.setattr(engine, "idtracker_command", lambda: ["idtracker"])
    monkeypatch.setattr(analysis, "appearance_obstacle", lambda animals, *_: "" if animals else "number_unknown")

    def run_idtracker(video, boxes, animals, output, status, stop, device):
        status("training")
        status("epoch | loss")
        raise RuntimeError("no")
    monkeypatch.setattr(engine, "run_idtracker", run_idtracker)
    _, told, _ = follow(tmp_path, plate_video(tmp_path/"plate.mp4"), "hybrid", 3)
    steps = list(dict.fromkeys(d["step"] for d in told))
    assert steps == ["detect", "identify", "finish", "report"]
    rois = [(d["rois_done"], d["rois_total"]) for d in told if d["step"] == "identify"]
    assert rois[0] == (0, 2) and rois[-1] == (2, 2)
    assert [d["step_current"] for d in told if d["step"] == "finish"] == list(range(1, 81))
    check(told, 40)


def test_known_beforehand_that_idtracker_cannot_help(tmp_path, every_message):
    """Without a number of animals, no time is set aside for it."""
    _, told, _ = follow(tmp_path, plate_video(tmp_path/"plate.mp4"), "hybrid")
    assert "identify" not in {d["step"] for d in told}
    detected = [d for d in told if d["step"] == "detect"][-1]
    assert detected["part"] == pytest.approx(1/(1+EFFORT["finish"]))
    check(told, 40)


def test_the_background_of_a_single_animal(tmp_path, every_message):
    _, told, pictures = follow(tmp_path, plate_video(tmp_path/"plate.mp4"), "single")
    assert list(dict.fromkeys(d["step"] for d in told)) == ["background", "detect", "report"] and len(pictures) == 1
    check(told, 40)


def check(told, images):
    whole = [d["whole"] for d in told]
    assert whole == sorted(whole) and 0 < whole[0] < .1 and whole[-1] == pytest.approx(1)
    assert all(0 <= d["part"] <= 1 for d in told)
    assert [d["current"] for d in told] == sorted(d["current"] for d in told) and told[-1]["current"] == told[-1]["total"] == images


def test_time_that_is_left(monkeypatch):
    """Steps that were timed count as they are, the others in proportion; nobody can know how long the first idtracker.ai takes."""
    now = [100.]
    monkeypatch.setattr(progress.time, "monotonic", lambda: now[0])
    told = []
    p = Progress(lambda kind, data: told.append(data), {"a": {"detect": 100, "identify": 100}, "b": {"detect": 100, "identify": 100}}, {"a": 1, "b": 1}, 200)

    def work(step, images, seconds, **more):
        p.at(step, 0, **more)
        for i in range(1, images+1):
            now[0] += seconds/images
            p.at(step, i, **more)
    work("detect", 100, 10)
    assert told[-1]["left_s"] is None
    work("identify", 100, 60)
    # b: 10 s and 60 s, then the report of 200 images at a tenth of the time of finding animals
    assert told[-1]["left_s"] == pytest.approx(10+60+2)
    p.finish("a")
    p.begin("b", identify=0)
    p.at("detect", 0)
    assert told[-1]["left_s"] == pytest.approx(10+2) and told[-1]["finished"] == 1
    many = len(told)
    for i in range(1, 60):
        p.at("detect", i/2)
    assert len(told) == many                    # not more often than anybody can read


def test_two_recognitions_at_the_same_time(monkeypatch):
    """Both need a minute, the second one began a little later: after the first one, five more minutes would be wrong."""
    now, told = [0.], []
    monkeypatch.setattr(progress.time, "monotonic", lambda: now[0])
    p = Progress(lambda kind, data: told.append(data), {"a": {"detect": 100, "identify": 600}}, {"a": 6}, 100)
    p.at("detect", 0)
    now[0] = 10.
    p.at("detect", 100)
    p.at("identify", 0, 200)
    now[0] = 70.
    p.at("identify", 100, 200)
    assert told[-1]["left_s"] is None
    now[0] = 72.
    p.at("identify", 200, 200)
    assert told[-1]["left_s"] == pytest.approx(2*62+1)      # two more rounds, and the report


def test_the_report_tells_how_far_it_is(tmp_path):
    from uvc_lab.storage import export_excel
    run, shares = analyse(plate_video(tmp_path/"plate.mp4", 60), tmp_path/"runs"), []
    assert export_excel(run, shares.append) == run/"report.xlsx"
    assert shares[0] == 0 and shares == sorted(shares) and shares[-1] == 1 and len(shares) > 3
