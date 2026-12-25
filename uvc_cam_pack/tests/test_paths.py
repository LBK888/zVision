"""Pictures with the complete way of every animal, and what is drawn on the video."""
import json
import sqlite3

import cv2
import numpy as np
import pytest

from helpers import analyse, plate_video
from uvc_lab import paths
from uvc_lab.analysis import ID_COLORS, LongTrails, color_for, redraw_cache, render
from uvc_lab.config import AnalysisConfig, AppConfig
from uvc_lab.paths import Ground, Style, Ways, draw, fixed_color, ground_of, scale_length, seconds_text, ways_of


@pytest.fixture(scope="module")
def run(tmp_path_factory, app):
    folder = tmp_path_factory.mktemp("paths")
    return analyse(plate_video(folder/"plate.mp4", 70), folder/"runs", tracker="ukf")


def ground(value, size=(200, 300), plain=False):
    return Ground(np.full((*size, 3), value, np.uint8), tuple(np.broadcast_to(np.array(value, float), 3)), plain)


def test_the_way_is_that_of_the_excel_table(run):
    with sqlite3.connect(run/"records.sqlite") as db:
        streams = [r[0] for r in db.execute("SELECT DISTINCT stream FROM frames ORDER BY stream")]
        rows = [json.loads(r[0]) for r in db.execute("SELECT detections FROM frames WHERE stream=? ORDER BY timestamp", (streams[0],))]
    ways = ways_of(run, streams[0])
    assert ways.seconds == pytest.approx(69/20, abs=.01) and set(ways.pieces) == {d["track_id"] for ds in rows for d in ds if "track_id" in d}
    first = sorted(ways.pieces)[0]
    boxes = np.array([[(d["bbox"][0]+d["bbox"][2])/2, (d["bbox"][1]+d["bbox"][3])/2] for ds in rows for d in ds if d.get("track_id") == first])
    points = np.concatenate(ways.pieces[first])
    assert len(points) == len(boxes) and np.abs(points[:, 1:]-boxes).max() < 4         # UKF smooths a little
    assert np.all(np.diff(points[:, 0]) > 0)


def test_a_lost_animal_is_not_connected_by_a_straight_line(tmp_path):
    with sqlite3.connect(tmp_path/"records.sqlite") as db:
        db.execute("CREATE TABLE frames(id INTEGER PRIMARY KEY, stream TEXT, timestamp REAL, tracks TEXT)")
        for f in range(60):
            seen = f < 20 or 25 <= f < 30 or f >= 45        # 5 images are bridged, 15 are not
            db.execute("INSERT INTO frames(stream,timestamp,tracks) VALUES('a',?,?)", (f/10, json.dumps([{"id": 7, "trail": [[0, 0], [f, 2*f]]}] if seen else [])))
    ways = ways_of(tmp_path, "a")
    assert [len(p) for p in ways.pieces[7]] == [25, 15] and ways.pieces[7][1][0].tolist() == pytest.approx([4.5, 45, 90])
    assert ways_of(tmp_path, "b").pieces == {}


def test_backgrounds(run):
    stream = "video/plate_r01_c01"
    middle, median, white, black = (ground_of(run, stream, kind) for kind in ("middle", "median", "white", "black"))
    dark = [int((g.image.max(2) < 60).sum()) for g in (middle, median)]
    assert dark[0] > 200 and dark[1] < .5*dark[0]                                       # moving animals disappear in the median
    assert middle.image.shape == median.image.shape == white.image.shape == black.image.shape == (200, 180, 3)
    assert white.plain and white.image.min() == 255 and black.plain and black.image.max() == 0
    with pytest.raises(ValueError):
        ground_of(run, stream, "blue")


def test_only_the_roi_counts_for_the_mean_color(tmp_path, app):
    from uvc_lab.config import ROI
    from helpers import TestJob
    config = AppConfig()
    config.storage.directory, config.capture.min_free_gb, config.analysis.tracker = str(tmp_path/"runs"), 0, "ukf"
    config.geometry.rois = [ROI("dish", [0, 0, .5, 1], "ellipse")]
    found = ground_of(TestJob(config, plate_video(tmp_path/"plate.mp4", 12)).run(), "video/dish", "middle")
    assert found.image[0, 0].max() < 20 and min(found.mean) > 180                       # black corners outside the dish


def test_fixed_colors():
    assert fixed_color(ground(255, plain=True)) == (0, 0, 0) and fixed_color(ground(0, plain=True)) == (255, 255, 255)
    assert fixed_color(ground(200)) == (55, 55, 55) and fixed_color(ground(30)) == (225, 225, 225)
    assert fixed_color(ground((200, 40, 40))) == (55, 215, 215)                         # blue: the opposite is yellow
    for value in range(0, 256, 5):                                                      # the opposite of gray is the same gray
        assert abs(paths.luminance(fixed_color(ground(value)))-value) >= 105


def way(seconds=100., animals=1):
    t = np.linspace(0, seconds, 200)
    return Ways({k+1: [np.column_stack([t, 20+260*t/seconds, np.full(200, 40+30*k)])] for k in range(animals)}, seconds)


@pytest.mark.parametrize("value", [255, 0, 200, 120])
def test_the_line_can_be_seen_everywhere(app, value):
    plain = value in (0, 255)
    zoom = paths.LONG_SIDE/300
    for color in paths.COLORS:
        image = draw(way(), ground(value, plain=plain), Style(color, scale_bar=False))
        line = image[round(40.5*zoom), round(25*zoom):round(275*zoom)].astype(float)
        assert np.abs(line-value).max(1).min() > 50, (color, value)
    assert np.allclose(line[5], line[-5])                                               # the last one was "fixed"


def test_time_has_the_hsv_colors_and_ids_have_the_colors_of_the_video(app):
    zoom = paths.LONG_SIDE/300
    for value in (255, 0):
        image = draw(way(), ground(value, plain=True), Style("time"))
        line = image[round(40.5*zoom), round(22*zoom):round(278*zoom):40]
        hue, full, bright = cv2.cvtColor(line[None], cv2.COLOR_BGR2HSV_FULL)[0].astype(int).T
        assert full.min() == bright.min() == 255                                        # pure colors on any background
        assert np.all(np.diff(hue) > 0) and hue[0] < 5 and 205 < hue[-1] < 220          # red ... magenta, not red again
    # The corners of the hsv color map of matplotlib: red, yellow, green, cyan, blue, magenta.
    shown = [c.getRgb()[:3] for c in paths.time_colors()]
    for corner in ((255, 0, 0), (255, 255, 0), (0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 0, 255)):
        assert min(max(abs(a-b) for a, b in zip(c, corner)) for c in shown) < 12
    image = draw(way(animals=3), ground(255, plain=True), Style("id"))
    for k in range(3):
        assert image[round((40.5+30*k)*zoom), round(150*zoom)].tolist() == list(color_for(k+1)) == list(ID_COLORS[k])


def test_title_scale_bar_and_legend(app):
    plain = draw(way(), ground(255, plain=True), Style("fixed", scale_bar=True))        # no scale is known, so there is no bar
    zoom = paths.LONG_SIDE/300
    assert plain.shape == (round(200*zoom), 1600, 3)
    corner = np.s_[-150:-8, -700:-8]
    assert plain[corner].min() == 255
    bar = draw(way(), ground(255, plain=True), Style("fixed", um_per_px=20.))
    black = np.flatnonzero((bar[corner] == 0).all(2).sum(1) > 200)
    assert len(black) >= 5
    length = int((bar[corner][black[2]] == 0).all(1).sum())
    assert length == pytest.approx(1000/20*zoom, abs=3) and scale_length(20., 300)[1] == "1 mm"         # of 6 mm at most a quarter
    title = draw(way(), ground(0, plain=True), Style("fixed", title="第 1 孔"))
    more = title.shape[0]-plain.shape[0]
    assert more > 40 and title[:more].max() > 200 and title[0, 0].max() == 0            # above the picture, in white on black
    long = draw(way(), ground(0, plain=True), Style("fixed", title="long title "*20))
    assert long.shape[0] > title.shape[0]+60                                            # continues on the next line
    assert draw(way(animals=30), ground(120), Style("id")).shape[0] > draw(way(animals=2), ground(120), Style("id")).shape[0] > plain.shape[0]
    assert draw(Ways(), ground(120), Style("id")).shape == plain.shape
    with pytest.raises(ValueError):
        draw(way(), ground(120), Style("rainbow"))


def test_round_numbers():
    assert [scale_length(*x)[1] for x in [(1., 400), (.5, 100), (45., 333), (1000., 400), (3.3, 1920)]] == ["100 µm", "10 µm", "2 mm", "10 cm", "1 mm"]
    assert [seconds_text(x) for x in [3.456, 119, 150, 3725, 86400*3+3600]] == ["3.46 s", "119 s", "2:30 min", "1:02:05", "3 d 1 h"]


def test_corrected_tracks_are_read_again(run):
    pictures, stream = paths.Pictures(), "video/plate_r01_c01"
    before = pictures.draw(run, stream, Style("fixed", "white"))
    assert pictures.draw(run, stream, Style("fixed", "white"))[1] == before[1] and len(pictures.known) == 2
    import os
    os.utime(run/"records.sqlite", ns=(1, 1))
    pictures.draw(run, stream, Style("fixed", "white"))
    assert len(pictures.known) == 4


# ---------------------------------------------------------------- the video

def test_long_trails_are_twice_as_long():
    trails, points = LongTrails(5), [[float(k), 0.] for k in range(30)]
    for k in range(30):
        short = {"id": 1, "trail": points[max(0, k-4):k+1], "hits": k+1}
        assert trails.add([short])[0]["trail_long"] == points[max(0, k-9):k+1]
    # not seen on some images, and started somewhere in the middle
    trails = LongTrails(5)
    trails.add([{"id": 1, "trail": points[3:8], "hits": 8}])
    assert trails.add([{"id": 1, "trail": points[7:12], "hits": 12}])[0]["trail_long"] == points[3:12]
    assert trails.add([{"id": 1, "trail": points[20:25], "hits": 25}])[0]["trail_long"] == points[7:12]+points[20:25]
    # an animal that rests has the same point several times; asked again for the same image, nothing is added
    trails, rest = LongTrails(5), {"id": 2, "trail": [[1., 1.]]*5}
    for hits in (5, 6, 7, 7):
        assert len(trails.add([{**rest, "hits": hits}])[0]["trail_long"]) == hits


def test_class_confidence_and_number_are_separate():
    image = np.full((200, 300, 3), 200, np.uint8)
    found = [{"label": "fish", "confidence": .5, "bbox": [60, 80, 120, 110], "track_id": 3}]
    track = [{"id": 3, "trail": [[80., 95.], [90., 95.]], "trail_long": [[10., 150.], [90., 150.]], "bbox": [60, 80, 120, 110], "velocity_px_s": [0, 0]}]

    def drawn(**on):
        config = AnalysisConfig()
        config.overlays = {**dict.fromkeys(config.overlays, False), **on}
        return (render(image, found, track, 0., config) != image).any(2)
    label = np.s_[55:79, :]
    parts = [int(drawn(**on)[label].any(0).sum()) for on in ({"class": True}, {"confidence": True}, {"ids": True}, {"class": True, "confidence": True, "ids": True})]
    assert min(parts[:3]) > 5 and parts[3] > max(parts[:3])+10
    assert not drawn().any()
    assert drawn(trails=True)[95, 85] and not drawn(trails=True)[150].any()
    assert drawn(trails_long=True)[150, 50] and drawn(trails=True, trails_long=True)[150, 50]


def test_without_a_number_an_object_does_not_look_selected():
    image = np.full((200, 300, 3), 200, np.uint8)
    found = [{"label": "Good_Fish", "confidence": .5, "bbox": [60, 80, 120, 110]}]
    assert render(image, found, [], 0., AnalysisConfig())[80, 90].tolist() in [list(c) for c in ID_COLORS]
    assert render(image, [{**found[0], "track_id": 2}], [], 0., AnalysisConfig(), 2)[80, 90].tolist() == [0, 235, 255]


def test_colors_of_ids_can_be_told_from_a_gray_plate():
    for index in range(1, 60):
        b, g, r = color_for(index)
        assert max(b, g, r)-min(b, g, r) > 90 and paths.luminance((b, g, r)) < 175


def test_older_settings_still_work():
    data = AppConfig().to_dict()
    old = {"boxes": True, "labels": False, "masks": True, "keypoints": True, "trails": True, "velocity": False, "timestamp": True}
    data["analysis"]["overlays"] = old
    assert AppConfig.from_dict(data).analysis.overlays == {"boxes": True, "masks": True, "class": False, "confidence": False, "ids": False, "keypoints": True,
                                                          "trails": True, "trails_long": False, "velocity": False, "timestamp": True}
    data["analysis"]["overlays"] = {**old, "sparkles": True}
    with pytest.raises(ValueError, match="sparkles"):
        AppConfig.from_dict(data)


@pytest.mark.parametrize("shape", ["rectangle", "ellipse"])
def test_a_video_made_without_tracking_shows_the_right_part(tmp_path, app, shape):
    """Its frames refer to the complete video, not to one that is already cut."""
    from helpers import TestJob, picture
    from uvc_lab.config import ROI
    from uvc_lab.sources import RunImages
    config = AppConfig()
    config.storage.directory, config.capture.min_free_gb = str(tmp_path/"runs"), 0
    config.geometry.rois = [ROI("dish", [.5, .1, .4, .8], shape)]
    made = TestJob(config, plate_video(tmp_path/"plate.mp4", 12)).run(infer=False)
    with sqlite3.connect(made/"records.sqlite") as db:
        meta = json.loads(db.execute("SELECT metadata FROM frames ORDER BY id LIMIT 1").fetchone()[0])
    images = RunImages(made)
    shown = images.read("", "", meta).astype(int)
    images.close()
    left, top, right, bottom = meta["bounds"]
    expected = picture(0)[top:bottom, left:right].astype(int)
    assert left > 100 and shown.shape == expected.shape
    middle = np.s_[40:-40, 40:-40]
    assert np.abs(shown-expected)[middle].mean() < 4 and (shown[0, 0].max() == 0) == (shape == "ellipse")


def test_redrawn_video_with_long_trails(run):
    config = AppConfig()
    config.storage.directory = str(run.parent)
    config.analysis.overlays = {**dict.fromkeys(config.analysis.overlays, False), "trails_long": True}

    def changed(folder):
        reader = cv2.VideoCapture(str(next(folder.rglob("plate_r01_c01/*.mp4"))))
        reader.set(cv2.CAP_PROP_POS_FRAMES, 66)
        return int((np.ptp(reader.read()[1].astype(int), 2) > 60).sum())
    long = changed(redraw_cache(run, config, streams=["video/plate_r01_c01"]))
    config.analysis.overlays.update(trails_long=False, trails=True)
    import time
    time.sleep(1.1)                 # the folder is named after the second
    short = changed(redraw_cache(run, config, streams=["video/plate_r01_c01"]))
    assert short > 20 and long > short
