"""The complete way of every animal of one ROI in one picture."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetricsF, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF

from .analysis import color_for, decode_mask
from .runtime import database
from .sources import RunImages

COLORS = ("id", "time", "fixed")
BACKGROUNDS = ("middle", "median", "white", "black")
MEDIAN_IMAGES = 31          # enough for animals that move now and then to disappear
GAP = 10                    # an animal that was not seen for more images starts a new line
LONG_SIDE = 1600            # small ROIs are enlarged, so that lines and text are sharp in print
LEGEND = 12                 # numbers that are listed
STEPS = 64                  # colors along the time
# The colors of the first eight IDs (see analysis.color_for), a little lighter for a dark background.
ON_DARK = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")


@dataclass
class Style:
    color: str = "id"                   # one of COLORS
    background: str = "middle"          # one of BACKGROUNDS
    scale_bar: bool = True
    um_per_px: float | None = None      # without it there is no scale bar
    title: str = ""


@dataclass
class Ways:
    """Every identity as pieces of [seconds, x, y]; a piece ends where the animal was lost."""
    pieces: dict[int, list[np.ndarray]] = field(default_factory=dict)
    seconds: float = 0.


@dataclass
class Ground:
    image: np.ndarray                   # BGR
    mean: tuple[float, float, float]    # of the part that belongs to the ROI, BGR
    plain: bool                         # white or black


def check(value, allowed, name):
    if value not in allowed:
        raise ValueError(f"{name}: expected one of {allowed}")


def ways_of(run: Path, stream: str) -> Ways:
    with database(Path(run)/"records.sqlite") as db:
        times = [r[0] for r in db.execute("SELECT timestamp FROM frames WHERE stream=? ORDER BY timestamp,id", (stream,))]
        # The last point of the trail is where the animal was on this image, exactly as in the video.
        found = db.execute("SELECT f.timestamp,json_extract(t.value,'$.id'),json_extract(t.value,'$.trail[#-1][0]'),json_extract(t.value,'$.trail[#-1][1]') "
                           "FROM frames f, json_each(f.tracks) t WHERE f.stream=? ORDER BY f.timestamp,f.id", (stream,)).fetchall()
    if not times:
        return Ways()
    number = {t: i for i, t in enumerate(times)}
    points: dict[int, list] = {}
    for t, identity, x, y in found:
        if x is not None:
            points.setdefault(identity, []).append((number[t], t-times[0], x, y))
    pieces = {}
    for identity in sorted(points):
        table = np.array(points[identity], float)
        cuts = np.flatnonzero(np.diff(table[:, 0]) > GAP)+1
        pieces[identity] = [part[:, 1:] for part in np.split(table, cuts)]
    return Ways(pieces, times[-1]-times[0])


def ground_of(run: Path, stream: str, kind: str) -> Ground:
    check(kind, list(BACKGROUNDS), "background")
    with database(Path(run)/"records.sqlite") as db:
        ids = [r[0] for r in db.execute("SELECT id FROM frames WHERE stream=? ORDER BY timestamp,id", (stream,))]
        wanted = [ids[len(ids)//2]] if kind != "median" else [ids[round(i)] for i in np.linspace(0, len(ids)-1, min(len(ids), MEDIAN_IMAGES))]
        places = [db.execute("SELECT raw_path,processed_path,metadata FROM frames WHERE id=?", (i,)).fetchone() for i in wanted]
    places = [(raw, processed, json.loads(meta)) for raw, processed, meta in places]
    meta = places[0][2]
    if kind in ("white", "black") and meta.get("tile_size"):
        width, height = meta["tile_size"]
    else:
        images = RunImages(run)
        try:
            pictures = [images.read(*place) for place in places]
        finally:
            images.close()
        height, width = pictures[0].shape[:2]
    if kind in ("white", "black"):
        value = 255 if kind == "white" else 0
        return Ground(np.full((height, width, 3), value, np.uint8), (value,)*3, True)
    if kind == "middle":
        image = pictures[0].copy()
    else:
        pictures = [p for p in pictures if p.shape == pictures[0].shape]
        image = np.empty_like(pictures[0])
        for top in range(0, height, 128):               # in strips, large images would need much memory
            image[top:top+128] = np.median([p[top:top+128] for p in pictures], axis=0)
    inside = decode_mask(meta["valid_region_bits"]) if meta.get("valid_region_bits") else None
    if inside is None or inside.shape != image.shape[:2] or not inside.any():
        inside = np.ones(image.shape[:2], bool)
    return Ground(image, tuple(float(v) for v in image[inside].mean(0)), False)


def luminance(bgr) -> float:
    return .114*bgr[0]+.587*bgr[1]+.299*bgr[2]


def fixed_color(ground: Ground) -> tuple[int, int, int]:
    """Black on white, white on black, otherwise the opposite of the mean color. The opposite of a medium gray is
    the same gray, so it becomes darker or lighter until the line can be seen."""
    mean = np.array(ground.mean)
    color = 255-mean
    if not ground.plain:
        end = 0. if luminance(mean) >= 128 else 255.
        for share in np.linspace(0, 1, 21):
            found = (1-share)*color+share*end
            if abs(luminance(found)-luminance(mean)) >= 110:
                break
        color = found
    return tuple(int(round(v)) for v in color)


def id_color(identity: int, dark: bool) -> QColor:
    if dark and 1 <= identity <= len(ON_DARK):
        return QColor(ON_DARK[identity-1])
    b, g, r = color_for(identity)
    if dark:
        pale = max(0., 1-luminance((b, g, r))/125)*.6
        b, g, r = (round(v+(255-v)*pale) for v in (b, g, r))
    return QColor(r, g, b)


def time_colors() -> list[QColor]:
    """The hsv color map from red over green and blue to magenta. Its last part returns to red, where the end could
    not be told from the start."""
    return [QColor.fromHsvF(.85*k/(STEPS-1), 1., 1.) for k in range(STEPS)]


def scale_length(um_per_px: float, width: int) -> tuple[float, str]:
    """(µm, text) of a round length that takes at most a quarter of the picture."""
    limit = um_per_px*width/4
    power = 10.**np.floor(np.log10(limit))
    length = next(m*power for m in (5, 2, 1) if m*power <= limit*(1+1e-9))
    return length, f"{length/1e4:g} cm" if length >= 1e4 else f"{length/1000:g} mm" if length >= 1000 else f"{length:g} µm"


def seconds_text(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.3g} s"
    minutes, rest = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours >= 48:
        return f"{hours//24} d {hours % 24} h"
    return f"{hours}:{minutes:02d}:{rest:02d}" if hours else f"{minutes}:{rest:02d} min"


def draw(ways: Ways, ground: Ground, style: Style) -> np.ndarray:
    """The picture as BGR."""
    check(style.color, list(COLORS), "color")
    height, width = ground.image.shape[:2]
    zoom = min(6., max(1., LONG_SIDE/max(width, height)))
    w, h = round(width*zoom), round(height*zoom)
    unit = max(w, h)/LONG_SIDE
    dark = luminance(ground.mean) < 105
    paper, ink = (QColor("black"), QColor("#efefef")) if ground.plain and dark else (QColor("white"), QColor("#191919"))
    font = QFont(["Microsoft JhengHei UI", "Yu Gothic UI", "Segoe UI", "Arial"])
    font.setPixelSize(max(9, round(34*unit)))
    heading = QFont(font)
    heading.setPixelSize(max(11, round(46*unit)))
    heading.setWeight(QFont.Weight.DemiBold)
    pad = 26*unit
    wrapped = int(Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap)
    title, top = style.title.strip(), 0
    if title:
        top = round(QFontMetricsF(heading).boundingRect(QRectF(0, 0, w-2*pad, 1e5), wrapped, title).height()+1.4*pad)
    longest = sorted(ways.pieces, key=lambda i: -sum(map(len, ways.pieces[i])))
    listed = sorted(longest[:LEGEND])
    metrics = QFontMetricsF(font)
    chips = [(f"ID {i}", i) for i in listed]+([(f"+ {len(ways.pieces)-LEGEND}", None)] if len(ways.pieces) > LEGEND else [])
    rows, x = [[]], 0.
    for text, i in chips:
        size = (0 if i is None else 58*unit)+metrics.horizontalAdvance(text)+34*unit
        if rows[-1] and x+size > w-2*pad:
            rows.append([])
            x = 0.
        rows[-1].append((text, i, size))
        x += size
    line = metrics.height()*1.25
    below = 0
    if ways.pieces and style.color != "fixed":
        below = round((len(rows) if style.color == "id" else 1)*line+1.1*pad)

    canvas = QImage(w, top+h+below, QImage.Format.Format_RGB888)
    canvas.fill(paper)
    p = QPainter(canvas)
    p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing | QPainter.RenderHint.SmoothPixmapTransform)
    if title:
        p.setFont(heading)
        p.setPen(ink)
        p.drawText(QRectF(pad, .7*pad, w-2*pad, top-pad), wrapped, title)
    enlarged = cv2.resize(ground.image, (w, h), interpolation=cv2.INTER_CUBIC) if zoom > 1 else ground.image
    rgb = np.ascontiguousarray(enlarged[:, :, ::-1])
    p.drawImage(0, top, QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888))
    if ground.plain:                    # shows where the ROI ends
        p.setPen(QPen(QColor("#5a5a5a" if dark else "#c4c4c4"), max(1., 1.5*unit)))
        p.drawRect(QRectF(.75*unit, top+.75*unit, w-1.5*unit, h-1.5*unit))

    p.save()
    p.setClipRect(QRectF(0, top, w, h))
    p.translate(0, top)
    thick = 4.*unit

    def pen(color, size=thick):
        return QPen(color, size, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)

    def line_of(points):
        return QPolygonF([QPointF((x+.5)*zoom, (y+.5)*zoom) for x, y in points])
    every = [(i, piece) for i, pieces in ways.pieces.items() for piece in pieces]
    edge = None
    if style.color == "time":           # yellow and cyan are hardly seen on white, blue is hardly seen on black
        edge = pen(QColor(255, 255, 255, 170) if dark else QColor(0, 0, 0, 170), thick+2.4*unit)
    elif style.color == "id" and not ground.plain:      # separates the colors from any image
        edge = pen(QColor(0, 0, 0, 120) if dark else QColor(255, 255, 255, 150), thick+3*unit)
    if edge:
        p.setPen(edge)
        for _, piece in every:
            p.drawPolyline(line_of(piece[:, 1:]))
    if style.color == "time":
        colors = time_colors()
        parts: dict[int, list] = {}
        for _, piece in every:
            step = np.minimum(STEPS-1, (piece[:, 0]/max(ways.seconds, 1e-9)*STEPS).astype(int))
            edges = [0, *(np.flatnonzero(np.diff(step))+1), len(piece)]
            for a, b in zip(edges, edges[1:]):
                parts.setdefault(int(step[a]), []).append(piece[max(0, a-1):b, 1:])
        for step in sorted(parts):                      # what happened later lies on top
            p.setPen(pen(colors[step]))
            for points in parts[step]:
                p.drawPolyline(line_of(points)) if len(points) > 1 else p.drawPoint(line_of(points)[0])
    else:
        b, g, r = fixed_color(ground)
        for i, piece in every:
            p.setPen(pen(QColor(r, g, b) if style.color == "fixed" else id_color(i, dark)))
            p.drawPolyline(line_of(piece[:, 1:])) if len(piece) > 1 else p.drawPoint(line_of(piece[:, 1:])[0])

    def outlined(text, at, color, halo):
        shape = QPainterPath()
        shape.addText(at, font, text)
        p.strokePath(shape, pen(halo, 7*unit))
        p.fillPath(shape, color)
    if style.color == "id" and 1 < len(ways.pieces) <= LEGEND:    # a number where each animal was last: not told apart by color alone
        for i in listed:
            x, y = ways.pieces[i][-1][-1, 1:]
            text, low = str(i), .35*metrics.ascent()
            at = QPointF(min(max((x+.5)*zoom+12*unit, 4*unit), w-metrics.horizontalAdvance(text)-6*unit), min(max((y+.5)*zoom+low, metrics.ascent()), h-8*unit))
            outlined(text, at, id_color(i, dark), QColor(0, 0, 0, 200) if dark else QColor(255, 255, 255, 230))
    if style.scale_bar and style.um_per_px:
        length, text = scale_length(style.um_per_px, width)
        long, bar = length/style.um_per_px*zoom, 9*unit
        right, bottom = w-1.4*pad, h-1.4*pad
        around = enlarged[max(0, int(bottom-60*unit)):int(bottom)+1, max(0, int(right-long)):int(right)+1]
        light = luminance(around.reshape(-1, 3).mean(0)) >= 128
        color, halo = (QColor("black"), QColor(255, 255, 255, 190)) if light else (QColor("white"), QColor(0, 0, 0, 170))
        box = QRectF(right-long, bottom-bar, long, bar)
        if not ground.plain:
            p.fillRect(box.adjusted(-3*unit, -3*unit, 3*unit, 3*unit), halo)
        p.fillRect(box, color)
        at = QPointF(right-long/2-metrics.horizontalAdvance(text)/2, bottom-bar-12*unit)
        at.setX(min(at.x(), w-metrics.horizontalAdvance(text)-6*unit))
        outlined(text, at, color, QColor(0, 0, 0, 0) if ground.plain else halo)
    p.restore()

    if below:
        p.setFont(font)
        y = top+h+.55*pad
        if style.color == "id":
            for row in rows:
                x = (w-sum(size for *_, size in row)+34*unit)/2
                for text, i, size in row:
                    left = x
                    if i is not None:
                        p.setPen(pen(id_color(i, ground.plain and dark), 8*unit))
                        p.drawLine(QPointF(x+4*unit, y+line/2), QPointF(x+44*unit, y+line/2))
                        left += 58*unit
                    p.setPen(ink)
                    p.drawText(QRectF(left, y, size, line), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), text)
                    x += size
                y += line
        else:
            first, last = "0", seconds_text(ways.seconds)
            long = .36*w
            box = QRectF((w-long)/2, y+line*.28, long, line*.44)
            ramp = QLinearGradient(box.left(), 0, box.right(), 0)
            colors = time_colors()
            for k, color in enumerate(colors):
                ramp.setColorAt(k/(STEPS-1), color)
            p.fillRect(box, ramp)
            p.setPen(ink)
            p.drawText(QRectF(0, y, box.left()-14*unit, line), int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), first)
            p.drawText(QRectF(box.right()+14*unit, y, w, line), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), last)
    p.end()
    data = canvas.constBits()
    data.setsize(canvas.sizeInBytes())
    return np.frombuffer(data, np.uint8).reshape(canvas.height(), canvas.bytesPerLine())[:, :3*w].reshape(canvas.height(), w, 3)[:, :, ::-1].copy()


def tracks_version(run: Path) -> int:
    """Changes when the tracks of the experiment were corrected."""
    try:
        return (Path(run)/"records.sqlite").stat().st_mtime_ns
    except OSError:
        return 0


class Pictures:
    """Draws path pictures and remembers what takes long to read, so that a change of the style is shown at once."""
    KEEP = 8

    def __init__(self):
        self.known = {}

    def remembered(self, function, run: Path, *arguments):
        key = function.__name__, run, tracks_version(run), *arguments       # corrected tracks are read again
        if key not in self.known:
            found = function(run, *arguments)
            while len(self.known) >= self.KEEP:
                self.known.pop(next(iter(self.known)), None)
            self.known[key] = found
        return self.known[key]

    def draw(self, run: Path, stream: str, style: Style) -> tuple[np.ndarray, int]:
        """(picture, number of animals)"""
        ways = self.remembered(ways_of, Path(run), stream)
        return draw(ways, self.remembered(ground_of, Path(run), stream, style.background), style), len(ways.pieces)
