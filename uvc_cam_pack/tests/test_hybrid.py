"""Hybrid tracking: which result is used, and what the user is told. idtracker.ai is replaced by a stand-in."""
import json
import sqlite3
import threading

import numpy as np
import pytest

from helpers import analyse, picture, plate_video
from uvc_lab import engine, hybrid
from uvc_lab.editor import runs


def summary(run):
    return json.loads((run/"manifest.json").read_text(encoding="utf-8"))["summary"]["tracking"]


def truth(frame, k):
    return 90+42*(k-1)+9*np.cos(.1*frame+2*k), 100+34*np.sin(.05*frame+2.1*k)


@pytest.fixture
def stand_in(monkeypatch):
    """idtracker.ai that knows the truth, but numbers the animals its own way and exchanges two of them at `swap`."""
    settings = {"score": .95, "accuracy": .99, "swap": None, "error": None}
    calls = []

    def run(video, boxes, animals, output, status, stop, device):
        calls.append((video, animals, threading.current_thread().name))
        status("Working")
        if settings["error"]:
            raise settings["error"]
        order = [2, 0, 1]
        where = np.array([[truth(f, k) for k in order] for f in range(len(boxes))])
        if settings["swap"]:
            where[settings["swap"]:, [0, 1]] = where[settings["swap"]:, [1, 0]]
        return hybrid.Appearance(where, settings["score"], settings["accuracy"]), {"threshold": 9, "arena": [], "trials": []}
    monkeypatch.setattr(engine, "idtracker_command", lambda: ["idtrackerai"])
    monkeypatch.setattr(engine, "run_idtracker", run)
    settings["calls"] = calls
    return settings


@pytest.fixture(scope="module")
def long_video(tmp_path_factory):
    return plate_video(tmp_path_factory.mktemp("video")/"long.mp4", frames=320)


def test_reliable_appearance_is_used_and_exchanges_are_listed_for_review(stand_in, long_video, tmp_path):
    stand_in["swap"] = 200
    run = analyse(long_video, tmp_path)
    found = summary(run)
    assert len(stand_in["calls"]) == 2 and all(n == 3 for _, n, _ in stand_in["calls"])
    for stream, report in found.items():
        assert report["chosen"] == "idtracker" and report["idtracker"]["reliable"] and report["differences"] == {"fixed": 1}
    result, reader = runs.load(run, runs.streams(run)[0])
    reader.release()
    assert set(result.candidates) == {"ukf", "fixed", "idtracker"} and set(result.doc.tracks) == {1, 2, 3}
    assert all(len(t) == 320 for t in result.doc.tracks.values())
    issue, = result.disagreements(result.doc)
    assert runs.differences(run) == {stream: 1 for stream in found}
    assert issue.frame == 200 and issue.action == "swap" and issue.engine == "fixed"


@pytest.mark.parametrize("change", [{"score": .80}, {"accuracy": .90}])
def test_unsure_appearance_falls_back_to_the_fixed_number(stand_in, long_video, tmp_path, change):
    stand_in.update(change, swap=100)
    report = summary(analyse(long_video, tmp_path))["video/plate_r01_c01"]
    assert report["chosen"] == "fixed" and not report["idtracker"]["reliable"] and report["differences"] == {"idtracker": 1}


def test_failure_in_one_engine_does_not_cost_the_analysis(stand_in, long_video, tmp_path):
    stand_in["error"] = RuntimeError("no global fragment")
    run = analyse(long_video, tmp_path)
    assert {(r["chosen"], r["idtracker_skipped"]) for r in summary(run).values()} == {("fixed", "failed")}
    with sqlite3.connect(run/"records.sqlite") as db:
        assert "no global fragment" in db.execute("SELECT payload FROM events WHERE kind='idtracker_error'").fetchone()[0]


@pytest.mark.parametrize("animals,frames,reason,chosen", [(0, 40, "number_unknown", "ukf"), (3, 40, "needs_longer_video", "fixed")])
def test_reasons_for_leaving_idtracker_out(stand_in, tmp_path, animals, frames, reason, chosen):
    report = summary(analyse(plate_video(tmp_path/"v.mp4", frames), tmp_path/"runs", animals))
    assert {(r["chosen"], r["idtracker_skipped"]) for r in report.values()} == {(chosen, reason)}
    assert not stand_in["calls"]


def test_only_idtracker_can_be_requested(stand_in, long_video, tmp_path):
    stand_in["score"] = .5                  # used anyway, because the user asked for it
    assert summary(analyse(long_video, tmp_path, tracker="idtracker"))["video/plate_r01_c01"]["chosen"] == "idtracker"


def test_calibration_finds_the_animals(long_video):
    from uvc_lab.analysis import AnalysisJob        # noqa: F401  (its import sets up OpenCV)
    boxes = []
    for f in range(320):
        found = []
        for k in range(3):
            x, y = truth(f, k)
            found.append([x-11, y-9, x+11, y+9])
        boxes.append(np.array(found))
    import cv2
    video = long_video.with_name("well.mp4")
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 20, (180, 200))
    for f in range(320):
        writer.write(picture(f)[:, :180])
    writer.release()
    found = engine.calibrate(video, boxes, 3)
    assert 0 < found["threshold"] < 255 and found["area_min"] < 141 < found["area_max"]
