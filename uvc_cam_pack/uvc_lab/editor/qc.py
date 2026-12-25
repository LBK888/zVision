"""
Find the places a human should look at, and say what the likely fix is.

Reviewing 8,000 frames by eye is not feasible; reviewing a ranked list is. Each
Issue carries an `action` the UI can run with one key.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .model import Arena, TrackDoc
from .text import say

# Most important first. The names are keys of the text table.
KINDS = ["DISAGREE", "ARENA_JUMP", "JUMP", "CROSSING", "DUPLICATE", "LINK", "OUTSIDE", "GAP", "SHORT"]


@dataclass(frozen=True)
class Issue:
    kind: str
    frame: int
    tid: int
    x: float
    y: float
    detail: str
    end: int = -1               # last frame of a run, when the issue spans one
    other: int = -1             # second track involved
    origin: tuple[float, float] | None = None      # where a jump came from
    action: str = ""            # cut | split_out | merge | swap | delete_range | delete | interpolate
    engine: str = ""            # the tracker that disagrees

    @property
    def key(self) -> str:
        """Identity that survives renumbering, used to remember dismissals."""
        return f"{self.kind}:{self.frame}:{round(self.x / 8)}:{round(self.y / 8)}"


def assign_arena(xy: np.ndarray, arenas: tuple[Arena, ...]) -> np.ndarray:
    """Index of the arena containing each point, -1 when outside all of them."""
    if not arenas:
        return np.zeros(len(xy), dtype=int)
    a = np.array([[p.cx, p.cy, p.r] for p in arenas])
    rel = np.hypot(xy[:, None, 0] - a[None, :, 0], xy[:, None, 1] - a[None, :, 1]) / a[None, :, 2]
    k = rel.argmin(1)
    return np.where(rel[np.arange(len(xy)), k] <= 1.0, k, -1)


def _runs(mask: np.ndarray):
    """(start, stop) index pairs of consecutive True values, stop exclusive."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist())


def find_issues(doc: TrackDoc, n_frames: int, body_len: float | None = None, *,
                jump_bl: float = 1.5, cross_bl: float = 0.6, min_gap: int = 5,
                link_frames: int = 40, link_bl: float = 3.0, short: int = 10) -> list[Issue]:
    if not doc.tracks:
        return []
    bl = body_len or doc.body_length()
    out: list[Issue] = []
    ends = []                                    # per track: first/last frame and position

    for tid in doc.tracks:
        fr, xy = doc.centers(tid)
        ar = assign_arena(xy, doc.arenas)
        ends.append((tid, fr[0], *xy[0], ar[0], fr[-1], *xy[-1], ar[-1]))
        if len(fr) < short:
            out.append(Issue("SHORT", int(fr[0]), tid, *xy[0].tolist(), say("d_short", n=len(fr)),
                             end=int(fr[-1]), action="delete"))
        for a, b in _runs(ar == -1):
            out.append(Issue("OUTSIDE", int(fr[a]), tid, *xy[a].tolist(), say("d_outside", n=b - a),
                             end=int(fr[b - 1]), action="delete_range"))
        if len(fr) < 2:
            continue

        df = np.diff(fr)
        step = np.hypot(*np.diff(xy, axis=0).T)
        # -1 (outside) is reported on its own; only a change between two real arenas is a jump
        cross = (ar[1:] != ar[:-1]) & (ar[1:] >= 0) & (ar[:-1] >= 0)
        far = step / df > jump_bl * bl
        for i in np.flatnonzero(cross | far).tolist():
            back = _excursion(fr, xy, i, bl)
            kind = "ARENA_JUMP" if cross[i] else "JUMP"
            where = (f"{_name(doc, ar[i])} → {_name(doc, ar[i + 1])}  " if cross[i] else "")
            out.append(Issue(kind, int(fr[i + 1]), tid, *xy[i + 1].tolist(),
                             say("d_jump", where=where, px=step[i], n=df[i]),
                             end=back if back is not None else -1, origin=tuple(xy[i].tolist()),
                             action="split_out" if back is not None else "cut"))
        for i in np.flatnonzero((df - 1 >= min_gap) & ~cross & ~far).tolist():
            out.append(Issue("GAP", int(fr[i]), tid, *xy[i].tolist(),
                             say("d_gap", n=df[i] - 1, px=step[i]),
                             end=int(fr[i + 1]), action="interpolate"))

    out += _pair_issues(doc, bl, cross_bl)
    out += _links(ends, n_frames, bl, link_frames, link_bl)
    return sorted(out, key=lambda e: (KINDS.index(e.kind), e.frame, e.tid))


def _excursion(fr, xy, i, bl, max_len: int = 15):
    """
    Did the track leave at step i and come straight back to where it was? Then the
    detour is another animal's boxes and both sides are the same fish. Returns the
    last frame of the detour, else None.
    """
    last = np.searchsorted(fr, fr[i + 1] + max_len)
    for j in range(i + 2, min(last + 1, len(fr))):
        if np.hypot(*(xy[j] - xy[i])) <= bl * 0.75:
            return int(fr[j - 1])
    return None


def _name(doc, k) -> str:
    return doc.arenas[k].name or f"W{k + 1}"


def _pair_issues(doc: TrackDoc, bl: float, cross_bl: float) -> list[Issue]:
    tids = list(doc.tracks)
    parts = [doc.arrays(t) for t in tids]
    fr = np.concatenate([p[0] for p in parts])
    bx = np.concatenate([p[1] for p in parts])
    tid = np.repeat(tids, [len(p[0]) for p in parts])
    c = np.c_[(bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2]
    r = cross_bl * bl
    # frame as a third axis spaced beyond r: only same-frame neighbours can match
    pairs = cKDTree(np.c_[c, fr * (4.0 * r)]).query_pairs(r, output_type="ndarray")
    if not len(pairs):
        return []
    i, j = pairs.T
    a, b = np.minimum(tid[i], tid[j]), np.maximum(tid[i], tid[j])
    iw = np.minimum(bx[i, 2], bx[j, 2]) - np.maximum(bx[i, 0], bx[j, 0])
    ih = np.minimum(bx[i, 3], bx[j, 3]) - np.maximum(bx[i, 1], bx[j, 1])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    area = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
    iou = inter / (area[i] + area[j] - inter)

    out = []
    order = np.lexsort((fr[i], b, a))
    a, b, f, iou, i = a[order], b[order], fr[i][order], iou[order], i[order]
    new = np.r_[True, (np.diff(a) != 0) | (np.diff(b) != 0) | (np.diff(f) > 10)]
    starts = np.flatnonzero(new)
    for s, e in zip(starts, np.r_[starts[1:], len(f)]):
        dup = np.median(iou[s:e]) > 0.6
        k = s + int(np.argmax(iou[s:e]))
        out.append(Issue("DUPLICATE" if dup else "CROSSING", int(f[k]), int(a[s]),
                         *c[i[k]].tolist(), say("d_near", b=b[s], n=e - s, iou=iou[k]),
                         end=int(f[e - 1]), other=int(b[s]), action="merge" if dup else "swap"))
    return out


def _links(ends, n_frames, bl, max_frames, max_bl) -> list[Issue]:
    """Track end -> track start pairs that are each other's best continuation."""
    e = np.array(ends, dtype=float)
    dt = e[None, :, 1] - e[:, None, 5]
    d = np.hypot(e[None, :, 2] - e[:, None, 6], e[None, :, 3] - e[:, None, 7])
    ok = (dt >= 1) & (dt <= max_frames) & (d <= max_bl * bl) & (e[None, :, 4] == e[:, None, 8])
    cost = np.where(ok, d / bl + dt / max_frames, np.inf)
    out = []
    for i in np.flatnonzero(ok.any(1)).tolist():
        j = int(cost[i].argmin())
        if int(cost[:, j].argmin()) == i:
            out.append(Issue("LINK", int(e[i, 5]), int(e[i, 0]), float(e[i, 6]), float(e[i, 7]),
                             say("d_link", n=int(dt[i, j]), b=int(e[j, 0]), px=d[i, j]),
                             end=int(e[j, 1]), other=int(e[j, 0]), action="merge"))
    return out


def by_problem(tids: list[int], issues: list[Issue]) -> tuple[list[list[int]], list[int], list[int]]:
    """
    (groups that share problems, tracks with problems of their own only, tracks without any).

    The two tracks of a problem become neighbours, the most important problem first. A track has room for two
    neighbours; one that finds no room next to its partner joins the end of that group.
    """
    group = {t: [t] for t in tids}
    shared = sorted((i for i in issues if i.tid in group and i.other in group and i.tid != i.other),
                    key=lambda i: (KINDS.index(i.kind), i.frame, i.tid))
    for i in shared:
        a, b = group[i.tid], group[i.other]
        if a is not b and i.tid in (a[0], a[-1]) and i.other in (b[0], b[-1]):
            if a[-1] != i.tid:
                a.reverse()
            if b[0] != i.other:
                b.reverse()
            a += b
            group.update(dict.fromkeys(b, a))
    for i in shared:
        for one, partner in ((i.tid, i.other), (i.other, i.tid)):
            g = group[partner]
            if len(group[one]) == 1 and len(g) > 1:
                g.insert(0 if 2 * g.index(partner) < len(g) - 1 else len(g), one)
                group[one] = g
    groups = list({id(g): g for g in group.values() if len(g) > 1}.values())
    named = {i.tid for i in issues}
    alone = [t for t in tids if len(group[t]) == 1]
    return groups, [t for t in alone if t in named], [t for t in alone if t not in named]


def apply(doc: TrackDoc, issue: Issue) -> None:
    """Run the suggested fix."""
    t, f = issue.tid, issue.frame
    if issue.action == "cut":
        doc.cut(t, f)
    elif issue.action == "split_out":
        doc.split_out(t, f, issue.end)
    elif issue.action == "merge":
        doc.merge(t, issue.other, prefer=t)
    elif issue.action == "swap":
        doc.swap(t, issue.other, f)
    elif issue.action == "delete_range":
        doc.delete_range(t, f, issue.end)
    elif issue.action == "delete":
        doc.delete_track(t)
    elif issue.action == "interpolate":
        doc.interpolate(t, issue.end - f - 1)


def auto_fix(doc: TrackDoc, max_gap: int = 5) -> dict:
    """
    Only the repairs that need no judgement: undo physically impossible moves
    between arenas, then fill short gaps the animal barely moved across.
    Everything ambiguous is left on the review list.
    """
    n = {"cut": 0, "split_out": 0, "interpolated": 0}
    bl = doc.body_length()
    with doc.batch(say("auto_fixed")):
        if doc.arenas:
            todo = list(doc.tracks)
            while todo:                      # a cut tail may itself contain further jumps
                tid = todo.pop()
                fr, xy = doc.centers(tid)
                ar = assign_arena(xy, doc.arenas)
                hit = np.flatnonzero((ar[1:] != ar[:-1]) & (ar[1:] >= 0) & (ar[:-1] >= 0))
                if not len(hit):
                    continue
                i = int(hit[0])
                back = _excursion(fr, xy, i, bl)
                if back is None:
                    todo.append(doc.cut(tid, int(fr[i + 1])))
                    n["cut"] += 1
                else:
                    todo += [tid, doc.split_out(tid, int(fr[i + 1]), back)]
                    n["split_out"] += 1
        for tid in list(doc.tracks):
            n["interpolated"] += doc.interpolate(tid, max_gap, max_step=bl)
    return n
