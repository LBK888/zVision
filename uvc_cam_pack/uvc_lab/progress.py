"""How far an analysis is, and how long it will still take."""
from __future__ import annotations

import threading
import time

# Usual effort for one image of one ROI, compared with finding the animals on it (measured on an
# RTX 5090). Only used for the length of the bars, and for the time left until the step has been timed.
EFFORT = {"background": 2., "detect": 1., "draw": 1., "identify": 4., "finish": .05, "report": .1}
AT_ONCE = ("background", "detect", "draw")      # counted in images; the ROIs of an image are done together
EVERY = .1          # seconds between two messages of the same step


class Progress:
    """An analysis works on one group after the other: a recorded ROI, or an image that is divided
    into several. `part` is the share of the current group that is done, `whole` that of everything."""
    def __init__(self, tell, groups: dict[str, dict], areas: dict[str, int], images: int):
        """groups: {name: {step: number of images}}, areas: {name: ROIs that are analysed together}."""
        self.tell, self.areas, self.images = tell, areas, images
        self.groups = {name: {s: self.units_of(name, s, n) for s, n in steps.items()} for name, steps in groups.items()}
        self.report_size = sum(areas[g]*max(steps.get("detect", 0), steps.get("draw", 0)) for g, steps in groups.items())
        self.done = {name: dict.fromkeys(steps, 0.) for name, steps in groups.items()}
        self.group, self.step, self.reported, self.finished = next(iter(groups), ""), "", 0., set()
        self.spent: dict[str, float] = {}
        self.units: dict[str, float] = {}
        self.enough: dict[str, float] = {}
        self.moment = time.monotonic()
        self.told = 0.
        self.lock = threading.RLock()

    def units_of(self, group: str, step: str, images: float) -> float:
        return images*self.areas[group] if step in AT_ONCE else images

    def begin(self, group: str, **sizes) -> None:
        with self.lock:
            self.group = group
            self.groups[group].update({step: self.units_of(group, step, size) for step, size in sizes.items()})

    def finish(self, group: str) -> None:
        """Everything of this group is done, also steps that turned out not to be needed."""
        with self.lock:
            self.done[group] = {step: float(size) for step, size in self.groups[group].items()}
            self.finished.add(group)

    def at(self, step: str, current: float, enough: float = 0., **more) -> None:
        """`current` images of this step are done; its speed is known after `enough` of them."""
        with self.lock:
            self.enough[step] = enough
            now, each = time.monotonic(), self.areas[self.group] if step in AT_ONCE else 1
            current *= each
            if step == "report":
                gained, self.reported = current-self.reported, current
                total = self.report_size
            else:
                here = self.done[self.group]
                gained, here[step] = current-here.get(step, 0.), current
                total = self.groups[self.group].setdefault(step, current)
            if step == self.step:
                self.spent[step] = self.spent.get(step, 0.)+now-self.moment
                self.units[step] = self.units.get(step, 0.)+gained
            self.moment = now
            if step == self.step and now-self.told < EVERY and current < total:
                return
            self.step, self.told = step, now
            images = sum(self.done[g].get("detect", self.done[g].get("draw", 0.))/self.areas[g] for g in self.groups)
            self.tell("analysis_progress", {
                "current": round(images), "total": self.images, "stream": self.group, "together": self.areas[self.group],
                "areas": sum(self.areas.values()), "finished": sum(self.areas[g] for g in self.finished),
                "step": step, "step_current": round(current/each), "step_total": round(total/each), "part": 1. if step == "report" else self.part(self.group),
                "whole": self.whole(), "left_s": self.left(), **more})

    def part(self, group: str) -> float:
        size = sum(EFFORT[s]*n for s, n in self.groups[group].items())
        return min(1., sum(EFFORT[s]*n for s, n in self.done[group].items())/size) if size else 0.

    def whole(self) -> float:
        size = sum(EFFORT[s]*n for steps in self.groups.values() for s, n in steps.items())
        done = sum(EFFORT[s]*n for steps in self.done.values() for s, n in steps.items())
        return min(1., (done+EFFORT["report"]*self.reported)/max(1e-9, size+EFFORT["report"]*self.report_size))

    def left(self) -> float | None:
        """Seconds; None as long as nobody can know it."""
        waiting = {"report": self.report_size-self.reported}
        for group, steps in self.groups.items():
            for step, size in steps.items():
                waiting[step] = waiting.get(step, 0.)+max(0., size-self.done[group].get(step, 0.))
        known = {s: self.spent[s]/n for s, n in self.units.items() if n > 0 and n >= self.enough.get(s, 0) and self.spent[s] > .5}
        first = next((s for s in ("detect", "draw") if s in known), None)
        if first is None or waiting.get("identify") and "identify" not in known:
            return None
        return sum(n*known.get(s, known[first]*EFFORT[s]/EFFORT[first]) for s, n in waiting.items())
