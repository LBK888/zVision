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


def issue(kind, tid, other=-1, frame=0):
    return qc.Issue(kind, frame, tid, 0., 0., "", other=other)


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


# ------------------------------------------------------- order of the tracks

def test_ids_that_share_a_problem_are_neighbours():
    found = [issue("CROSSING", 1, 9), issue("DISAGREE", 9, 4), issue("LINK", 2, 7), issue("LINK", 7, 5), issue("GAP", 3), issue("GAP", 1)]
    groups, alone, clean = qc.by_problem(list(range(1, 10)), found)
    assert sorted(map(sorted, groups)) == [[1, 4, 9], [2, 5, 7]] and alone == [3] and clean == [6, 8]
    for g in groups:
        assert g[1] in (9, 7)                           # the one that shares a problem with both is in the middle
    # Each track has two neighbours; the most important problems get them, the others stay in the group.
    star = [issue("LINK", 1, 5), issue("DISAGREE", 1, 2), issue("CROSSING", 1, 3), issue("CROSSING", 1, 4, 9)]
    (g,), alone, clean = qc.by_problem([1, 2, 3, 4, 5], star)
    assert sorted(g) == [1, 2, 3, 4, 5] and {g[g.index(1)-1], g[g.index(1)+1]} == {2, 3} and not alone and not clean
    # Problems of tracks that were merged or deleted meanwhile are ignored; a circle has an end.
    assert qc.by_problem([1, 2], [issue("LINK", 1, 8), issue("LINK", 8, 2)]) == ([], [1], [2])
    assert sorted(qc.by_problem([1, 2, 3], [issue("LINK", 1, 2), issue("LINK", 2, 3), issue("LINK", 3, 1)])[0][0]) == [1, 2, 3]


def test_no_track_is_lost_or_doubled_by_grouping():
    rng = np.random.default_rng(3)
    for _ in range(200):
        n = int(rng.integers(1, 25))
        found = [issue(qc.KINDS[rng.integers(len(qc.KINDS))], int(a), int(b), int(f))
                 for a, b, f in zip(rng.integers(1, n+4, 30), rng.integers(-1, n+4, 30), rng.integers(0, 99, 30))]
        groups, alone, clean = qc.by_problem(list(range(1, n+1)), found)
        assert sorted([t for g in groups for t in g]+alone+clean) == list(range(1, n+1)) and all(len(g) > 1 for g in groups)
        together = {t: k for k, g in enumerate(groups) for t in g}
        assert all(i.tid in together and i.other in together for i in found if i.tid != i.other and 1 <= min(i.tid, i.other) and max(i.tid, i.other) <= n)


@pytest.fixture
def timeline(app):
    from uvc_lab.editor.timeline import RULER, LANE, Timeline
    t = Timeline()
    t.resize(700, RULER+4*LANE+t.horizontalScrollBar().sizeHint().height())
    t.doc = TrackDoc({1: track(range(50, 60)), 2: track(range(0, 90)), 3: track(range(10, 95)), 4: track(range(5, 30)), 5: track(range(20, 40)), 6: track(range(61, 99))})
    t.n = 100
    t.show()
    yield t
    t.close()
    t.deleteLater()


def test_the_four_orders_of_the_timeline(timeline):
    found = [issue("LINK", 1, 6, 60), issue("CROSSING", 2, 4, 12), issue("GAP", 5)]
    shown = {}
    for order in ("id", "problems", "start", "end"):
        timeline.order = order
        timeline.rebuild(found)
        shown[order] = [t for t, _ in timeline.rows]
    assert shown == {"id": [1, 2, 3, 4, 5, 6], "problems": [2, 4, 1, 6, 5, 3], "start": [2, 4, 3, 5, 1, 6], "end": [4, 5, 1, 2, 3, 6]}
    timeline.order = "problems"
    timeline.rebuild(found)
    assert timeline.starts == {1, 5, 3}                 # a line above every group
    # Wells stay together, whatever the order in them.
    timeline.doc = TrackDoc({1: track([5, 6], x=900), 2: track([9]), 3: track([1], x=900), 4: track([2, 3, 4])})
    timeline.doc.set_arenas([Arena(100, 100, 80, "W1"), Arena(900, 100, 80, "W2")])
    for order, ids in (("id", [2, 4, 1, 3]), ("start", [4, 2, 3, 1]), ("end", [4, 2, 3, 1])):
        timeline.order = order
        timeline.rebuild([])
        assert timeline.rows == [(t, "W1" if t in (2, 4) else "W2") for t in ids]


def test_both_selected_lanes_are_marked_from_edge_to_edge(timeline):
    from PyQt6.QtGui import QColor
    from uvc_lab.editor.canvas import BG
    from uvc_lab.editor.timeline import GUTTER, LANE, MARKED, RULER

    def light(color):
        parts = [v/255 for v in QColor(color).getRgb()[:3]]
        r, g, b = (v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in parts)
        return .2126*r+.7152*g+.0722*b+.05
    timeline.rebuild([])
    timeline.sel, timeline.partner, timeline.frame = 2, 4, 2
    image = timeline.viewport().grab().toImage()
    for tag, row in (("A", 1), ("B", 3)):
        y = RULER+row*LANE+2                            # above the bars and the text
        seen = [image.pixelColor(x, y).name() for x in range(image.width())]
        lane, name = MARKED[tag]
        assert set(seen[:34]+seen[GUTTER-2:GUTTER]+seen[GUTTER+30:-1]) == {lane} and set(seen[34:GUTTER-2]) == {name}
        assert light(lane)/light(BG) > 2 and light(name)/light(BG) > 6
    assert image.pixelColor(20, RULER+2*LANE+9).name() == BG


def test_the_selected_track_keeps_its_place_when_the_order_changes(timeline):
    from uvc_lab.editor.timeline import LANE
    bar, found = timeline.verticalScrollBar(), [issue("LINK", 1, 6, 60)]
    timeline.rebuild(found)
    assert bar.maximum() == 2*LANE
    timeline.sel = 4
    bar.setValue(2*LANE)                                # ID 4 is on the second of four visible lanes
    timeline.order = "start"
    timeline.rebuild(found)                             # and now on the second of all
    assert timeline._row_of(4)*LANE-bar.value() == LANE
    timeline.reveal(2, 6)                               # the first and the last do not fit together: the first counts
    assert bar.value() == 0
    timeline.reveal(3, 6)                               # both fit
    assert bar.value() == 2*LANE


def test_the_order_button_goes_round_and_the_list_follows(app, analysed):
    from PyQt6.QtWidgets import QPushButton
    from uvc_lab.editor.window import Editor
    editor = Editor()
    editor.resize(1000, 700)
    editor.show()
    try:
        button = editor.order_button
        assert not button.isEnabled() and editor.foot.indexOf(button) < editor.foot.indexOf(editor.play_button)
        assert editor.open_run(analysed)
        app.processEvents()
        editor.doc.trim_before(1, 10)
        editor.doc.trim_after(3, 20)
        editor.changed()
        editor._refresh_issues()
        editor.pick(3)
        place, names = editor.play_button.x(), []
        for ids in ([1, 2, 3], None, [2, 3, 1], [3, 1, 2], [1, 2, 3]):
            names.append(button.text())
            app.processEvents()
            table = editor.track_table
            listed = [int(table.item(r, 0).text()) for r in range(table.rowCount())]
            assert listed == [t for t, _ in editor.timeline.rows] == (ids or listed) and listed[table.currentRow()] == 3
            assert editor.play_button.x() == place
            editor._open_track(0)                       # a click in the list opens the track that is written there
            assert editor.sel == listed[0]
            editor.pick(3)
            button.click()
        assert names == ["切換排序（ID）", "切換排序（問題分組）", "切換排序（出現時間）", "切換排序（結束時間）", "切換排序（ID）"]
        assert QPushButton.sizeHint(button).width() <= button.width()
        wide, least = editor.width(), editor.minimumSizeHint().width()
        editor.say("long text "*60)                     # does not make the window wider
        app.processEvents()
        assert (editor.width(), editor.minimumSizeHint().width()) == (wide, least)
        editor.message.grab()
        assert editor.message.toolTip().startswith("long text")
    finally:
        editor._saved_version = editor.doc.version if editor.doc else None
        editor.close()
        editor.deleteLater()
