import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from uvc_lab.editor import formats, qc, text
from uvc_lab.editor.model import HUMAN, INTERP, TRACKER, Arena, Box, EditError, MergeConflict, TrackDoc


@pytest.fixture(autouse=True)
def chinese(monkeypatch):
    monkeypatch.setattr(text, "language", "zh_TW")


def track(frames, x=100.0, y=100.0, vx=1.0, w=40, h=20):
    return {f: Box(x + vx * f - w / 2, y - h / 2, x + vx * f + w / 2, y + h / 2, 0.9, TRACKER, -1) for f in frames}


def snapshot(doc):
    return {t: dict(b) for t, b in doc.tracks.items()}, doc.arenas, doc.reviewed


def consistent(doc):
    """The per-frame index must always mirror the tracks."""
    flat = {(f, t): b for t, bs in doc.tracks.items() for f, b in bs.items()}
    assert flat == {(f, t): b for f, ts in doc._by_frame.items() for t, b in ts.items()}
    for t in doc.tracks:
        assert doc.arrays(t)[0].tolist() == sorted(doc.tracks[t])


@pytest.fixture
def doc():
    return TrackDoc({1: track(range(0, 50)), 2: track(range(20, 80), y=300), 3: track(range(60, 90), x=112)})


# -------------------------------------------------------------------- edits

def test_cut_partitions_without_losing_boxes(doc):
    before = dict(doc.tracks[1])
    new = doc.cut(1, 30)
    assert max(doc.tracks[1]) == 29 and min(doc.tracks[new]) == 30
    assert {**doc.tracks[1], **doc.tracks[new]} == before
    consistent(doc)


@pytest.mark.parametrize("frame", [0, 50, 500])
def test_cut_outside_the_track_is_refused(doc, frame):
    s = snapshot(doc)
    with pytest.raises(EditError):
        doc.cut(1, frame)
    assert snapshot(doc) == s and not doc.can_undo()


def test_swap_exchanges_only_the_future(doc):
    a, b = dict(doc.tracks[1]), dict(doc.tracks[2])
    doc.swap(1, 2, 40)
    assert doc.tracks[1][39] == a[39] and doc.tracks[1][40] == b[40] and max(doc.tracks[1]) == 79
    assert doc.tracks[2][39] == b[39] and doc.tracks[2][40] == a[40] and max(doc.tracks[2]) == 49
    doc.swap(1, 2, 40)
    assert doc.tracks[1] == a and doc.tracks[2] == b
    consistent(doc)


def test_merge_disjoint_and_conflicting(doc):
    doc.merge(1, 3)
    assert 3 not in doc.tracks and len(doc.tracks[1]) == 80
    with pytest.raises(MergeConflict) as e:
        doc.merge(1, 2)
    assert e.value.frames == [*range(20, 50), *range(60, 80)]
    mine = doc.tracks[1][25]
    doc.merge(1, 2, prefer=1)
    assert doc.tracks[1][25] == mine and 55 in doc.tracks[1]
    consistent(doc)


def test_trim_and_delete(doc):
    doc.trim_before(1, 10)
    doc.trim_after(1, 20)
    assert sorted(doc.tracks[1]) == list(range(10, 21))
    doc.delete_range(1, 0, 99)
    assert 1 not in doc.tracks
    consistent(doc)


def test_hand_placed_boxes_act_as_keyframes():
    doc = TrackDoc({1: {0: Box(0, 0, 10, 10, 1, TRACKER)}})
    doc.set_box(1, 10, (100, 0, 110, 10), autofill=60)
    assert doc.tracks[1][5][:4] == (50, 0, 60, 10) and doc.tracks[1][5].src == INTERP
    # a correction in the middle re-bends both halves, and leaves real boxes alone
    doc.set_box(1, 5, (50, 100, 60, 110), autofill=60)
    assert doc.tracks[1][5].src == HUMAN
    assert doc.tracks[1][3].y1 == pytest.approx(60) and doc.tracks[1][8].y1 == pytest.approx(40)
    assert doc.tracks[1][0].src == TRACKER
    doc.set_box(1, 100, (0, 0, 10, 10), autofill=60)
    assert 50 not in doc.tracks[1]


def test_interpolate_respects_limits():
    doc = TrackDoc({1: {f: b for f, b in track(range(0, 60)).items() if not (10 <= f < 13 or 30 <= f < 50)}})
    assert doc.interpolate(1, max_gap=5) == 3
    assert 11 in doc.tracks[1] and 40 not in doc.tracks[1]


def test_reviewed_ranges_merge_and_split(doc):
    doc.mark_reviewed(10, 20)
    doc.mark_reviewed(21, 30)
    assert doc.reviewed == ((10, 30),)
    doc.mark_reviewed(15, 17, on=False)
    assert doc.reviewed == ((10, 14), (18, 30))
    assert doc.is_reviewed(14) and not doc.is_reviewed(15)


def test_random_edits_undo_to_the_start_and_redo_to_the_end():
    rng = np.random.default_rng(0)
    doc = TrackDoc({t: track(range(t * 5, t * 5 + 60), y=100 * t) for t in range(1, 8)})
    states = [snapshot(doc)]
    for _ in range(400):
        ids = list(doc.tracks)
        if len(ids) < 2:
            break
        a, b = rng.choice(ids, 2, replace=False).tolist()
        f = int(rng.integers(0, 100))
        op = rng.integers(0, 9)
        try:
            [lambda: doc.cut(a, f), lambda: doc.swap(a, b, f), lambda: doc.merge(a, b, prefer=b),
             lambda: doc.delete_range(a, f, f + 3), lambda: doc.set_box(a, f, (0, 0, 20, 20), autofill=10),
             lambda: doc.interpolate(a, 10), lambda: doc.add_track(f, (5, 5, 30, 30)),
             lambda: doc.mark_reviewed(f, f + 9, bool(f % 2)), lambda: doc.split_out(a, f, f + 4)][op]()
        except EditError:
            assert snapshot(doc) == states[-1]
            continue
        if snapshot(doc) != states[-1] or len(doc._undo) == len(states):
            states.append(snapshot(doc))
        consistent(doc)
    assert len(states) > 150
    for s in states[-2::-1]:
        doc.undo()
        assert snapshot(doc) == s
    assert not doc.can_undo()
    while doc.can_redo():
        doc.redo()
    assert snapshot(doc) == states[-1]
    consistent(doc)


def test_failed_batch_rolls_back(doc):
    s = snapshot(doc)
    with pytest.raises(EditError):
        with doc.batch("x"):
            doc.cut(1, 20)
            doc.cut(999, 20)
    assert snapshot(doc) == s and not doc.can_undo()
    consistent(doc)


# ----------------------------------------------------------------- detection

WELLS = (Arena(200, 200, 190, "W1"), Arena(700, 200, 190, "W2"))


def test_auto_fix_cuts_teleports_and_extracts_detours():
    a = track(range(0, 40), x=150, vx=0.5, y=200)
    stolen = track(range(0, 100), x=650, vx=0.5, y=200)
    teleport = {**a, **{f: stolen[f] for f in range(40, 80)}}           # never comes back
    home = track(range(0, 100), x=250, vx=0.2, y=260)
    detour = {**home, 50: stolen[50], 51: stolen[51]}                   # leaves for two frames
    doc = TrackDoc({1: teleport, 2: detour})
    doc.arenas = WELLS
    kinds = [(i.kind, i.tid, i.action) for i in qc.find_issues(doc, 100) if i.kind == "ARENA_JUMP"]
    assert ("ARENA_JUMP", 1, "cut") in kinds and ("ARENA_JUMP", 2, "split_out") in kinds
    before = snapshot(doc)
    n = qc.auto_fix(doc)
    assert n["cut"] == 1 and n["split_out"] == 1 and n["interpolated"] == 2
    for t in doc.tracks:
        assert len(set(qc.assign_arena(doc.centers(t)[1], doc.arenas).tolist())) == 1
    assert len(doc.tracks[2]) == 100
    doc.undo()
    assert snapshot(doc) == before


def test_issue_kinds_and_suggestions():
    # track 4 lies 4 px from track 3 for all 100 frames: the same fish boxed twice
    doc = TrackDoc({1: track(range(0, 40), y=200), 2: track(range(45, 90), y=203),
                    3: track(range(0, 100), y=330), 4: track(range(0, 100), y=334), 5: track(range(5, 8), y=600)})
    doc.arenas = WELLS
    by = {}
    for i in qc.find_issues(doc, 100):
        by.setdefault(i.kind, []).append(i)
    assert (by["LINK"][0].tid, by["LINK"][0].other) == (1, 2)
    assert (by["DUPLICATE"][0].tid, by["DUPLICATE"][0].other) == (3, 4)
    assert by["OUTSIDE"][0].tid == 5 and by["SHORT"][0].tid == 5
    qc.apply(doc, by["LINK"][0])
    assert 2 not in doc.tracks and 60 in doc.tracks[1]


def test_pairs_never_match_across_frames():
    doc = TrackDoc({1: track(range(0, 10), vx=0), 2: track(range(10, 20), vx=0)})
    assert not [i for i in qc.find_issues(doc, 20) if i.kind in ("CROSSING", "DUPLICATE")]


# ------------------------------------------------------------------- formats

def table(doc):
    rows = [dict(frame_id=f, object_id=t, class_id=0, x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2, confidence=b.conf,
                 particle_angle=float(f), meander_index=float(f)) for t, bs in doc.tracks.items() for f, b in bs.items()]
    return pd.DataFrame(rows)


def test_xlsx_round_trip_keeps_untouched_rows_and_blanks_stale_ones(doc, tmp_path):
    src = tmp_path / "r.xlsx"
    table(doc).to_excel(src, index=False)
    d, original = formats.load_tracks(str(src))
    d.delete_range(1, 25, 25)
    new = d.cut(2, 50)
    d.set_box(3, 95, (10, 10, 40, 40), autofill=60)
    out = formats.export_xlsx(str(tmp_path / "o.xlsx"), d, original)
    back = pd.read_excel(tmp_path / "o.xlsx", sheet_name=None)
    assert set(back) == {"Sheet1", "Tracks", "EditLog"} and len(back["Sheet1"]) == len(out)
    assert list(out.columns[:4]) == ["frame_id", "object_id", "class_id", "x1"]
    k = out.set_index(["object_id", "frame_id"])
    assert k.loc[(1, 24), "meander_index"] == 24 and np.isnan(k.loc[(1, 26), "meander_index"])
    assert k.loc[(1, 26), "dt"] == 2 and k.loc[(1, 26), "speed"] == pytest.approx(1.0)
    assert np.isnan(k.loc[(new, 60), "meander_index"]) and k.loc[(new, 60), "particle_angle"] == 60
    assert k.loc[(3, 95), "source"] == "human" and k.loc[(3, 92), "source"] == "interpolated"


def test_reviewed_only_export_and_mot(doc, tmp_path):
    doc.arenas = WELLS
    doc.mark_reviewed(30, 39)
    formats.export_csv(str(tmp_path / "g.csv"), doc, reviewed_only=True)
    g = pd.read_csv(tmp_path / "g.csv")
    assert (g.frame.min(), g.frame.max(), g.track_id.nunique()) == (30, 39, 2)
    # speed at the first kept frame still sees the frame before it
    assert formats.to_table(doc, True).query("frame_id == 30").speed.tolist() == pytest.approx([1, 1])
    formats.export_mot(str(tmp_path / "gt.txt"), doc)
    d, _ = formats.load_tracks(str(tmp_path / "gt.txt"))
    assert {t: sorted(b) for t, b in d.tracks.items()} == {t: sorted(b) for t, b in doc.tracks.items()}


def test_project_round_trip(doc, tmp_path):
    doc.set_arenas(WELLS)
    doc.mark_reviewed(3, 9)
    doc.cut(1, 20)
    p = str(tmp_path / "a.trackedit.json")
    formats.save_project(p, doc, {"video": "v.mp4", "frame": 7})
    d, info = formats.load_project(p)
    assert snapshot(d) == snapshot(doc) and d.next_id == doc.next_id and len(d.log) == 3
    assert info["video"] == "v.mp4" and info["frame"] == 7
    consistent(d)


def test_duplicate_rows_are_refused(tmp_path):
    p = tmp_path / "d.csv"
    pd.DataFrame(dict(frame=[1, 1], track_id=[5, 5], x1=[0, 1], y1=[0, 1], x2=[9, 9], y2=[9, 9])).to_csv(p, index=False)
    with pytest.raises(ValueError, match="重複"):
        formats.load_tracks(str(p))


def records_file(path, streams):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE frames(stream TEXT, sequence INT, metadata TEXT, tracks TEXT)")
    for name, dx, video in streams:
        meta = {"video_frame": 4, "video_path": video, "sensor_to_tile": [[1, 0, -dx], [0, 1, -50], [0, 0, 1]]}
        db.execute("INSERT INTO frames VALUES(?, 0, ?, ?)",
                   (name, json.dumps(meta), json.dumps([{"id": 7, "bbox": [0, 0, 30, 20], "confidence": 0.5}])))
    db.commit()
    db.close()
    return str(path)


def test_recorded_boxes_return_to_video_pixels(tmp_path):
    d, _ = formats.load_tracks(records_file(tmp_path / "records.sqlite", [("cam/a", 100, "v")]))
    assert d.tracks[7][4][:4] == (100, 50, 130, 70)


def test_recorded_rois_load_together_without_sharing_ids(tmp_path):
    p = records_file(tmp_path / "a.sqlite", [("cam/w1", 100, "v"), ("cam/w2", 700, "v")])
    with pytest.raises(ValueError, match="多個 ROI"):
        formats.load_tracks(p)
    d, _ = formats.load_tracks(p, formats.ALL_STREAMS)
    assert sorted(b[4].x1 for b in d.tracks.values()) == [100, 700]
    p = records_file(tmp_path / "b.sqlite", [("cam1/w1", 100, "v"), ("cam2/w1", 700, "other")])
    with pytest.raises(ValueError, match="不同影片"):
        formats.load_tracks(p, formats.ALL_STREAMS)


# ---------------------------------------------------------------- experiments

@pytest.fixture
def analysed(tmp_path):
    from helpers import analyse, plate_video
    return analyse(plate_video(tmp_path/"plate.mp4"), tmp_path/"runs")


def test_corrections_reach_the_database_report_and_video(analysed):
    from openpyxl import load_workbook
    from uvc_lab.config import AppConfig
    from uvc_lab.editor import runs
    stream = runs.streams(analysed)[0]
    result, reader = runs.load(analysed, stream)
    assert reader.n == 40 and set(result.doc.tracks) == {1, 2, 3} and result.chosen == "fixed" and result.animals == 3
    assert reader._decode(39).width() == reader.w
    before = result.doc.tracks[1][30], result.doc.tracks[2][30]
    result.doc.swap(1, 2, 20)
    result.doc.delete_range(3, 10, 12)
    result.doc.set_box(3, 11, (5, 5, 25, 25))
    runs.apply(result, result.doc)
    again, other = runs.load(analysed, stream)
    assert (again.doc.tracks[2][30], again.doc.tracks[1][30]) == before
    assert 10 not in again.doc.tracks[3] and again.doc.tracks[3][11].src == HUMAN and again.doc.tracks[3][11][:4] == (5, 5, 25, 25)
    # The same corrections once more must not add boxes twice.
    runs.apply(again, again.doc)
    assert sum(len(t) for t in runs.load(analysed, stream)[0].doc.tracks.values()) == 118
    folder = runs.rebuild(analysed, stream, AppConfig.load(analysed/"settings.json"))
    assert len(list(folder.rglob("*.mp4"))) == 1
    book = load_workbook(analysed/"report.xlsx", read_only=True)
    rows = [r for r in book["Spots"].iter_rows(min_row=2, values_only=True) if r[0] == f"{stream}/3"]
    assert len(rows) == 38
    book.close()
    for r in (reader, other):
        r.release()


def test_disagreements_offer_the_other_result(analysed):
    from uvc_lab.editor import runs
    result, reader = runs.load(analysed, runs.streams(analysed)[1])
    reader.release()
    assert result.disagreements(result.doc) == []
    other = result.candidates["fixed"].copy()
    other[25:, [0, 1]] = other[25:, [1, 0]]
    result.candidates = {"fixed": result.candidates["fixed"], "idtracker": other}
    issues = result.disagreements(result.doc)
    assert [(i.kind, i.frame, {i.tid, i.other}, i.action, i.engine) for i in issues] == [("DISAGREE", 25, {1, 2}, "swap", "idtracker")]
    qc.apply(result.doc, issues[0])
    assert result.disagreements(result.doc) == []
    result.doc.undo()
    result.doc.replace_all(result.result_of("idtracker"), "idtracker.ai")
    assert result.disagreements(result.doc) == []
    assert result.doc.undo() and len(result.disagreements(result.doc)) == 1


def test_open_issue_stays_open_while_the_list_is_rebuilt(app, analysed):
    from uvc_lab.editor.window import Editor
    editor = Editor()
    editor.show()
    try:
        assert editor.open_run(analysed)
        other = editor.run.candidates["fixed"].copy()
        for f in (12, 26):
            other[f:, [0, 1]] = other[f:, [1, 0]]
        editor.run.candidates = {"fixed": other, "idtracker": other}
        editor.run.chosen = "idtracker"
        editor._refresh_issues()
        editor._step_issue(1)
        opened = editor.current_issue()
        editor._refresh_issues()
        assert editor.current_issue().key == opened.key and editor.ok_button.isEnabled()
        editor.dismiss()
        assert (opened.frame, editor.current_issue().frame) == (12, 26)
    finally:
        editor._saved_version = editor.doc.version
        editor.close()
        editor.deleteLater()
