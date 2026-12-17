"""Rubric engine: items, events, gates, the progress multiplier, and score.json (CONTRACT §8).

    rubric = Rubric(task="drink_water", title="...", events=[Event("E1", "L hand up", detect_e1), ...],
                    items=[Item("M1", "motion", "Body", "Phases happen in the stated order", 7, check_m1), ...])
    res = evaluate(rubric, log)               # dict in the score.json schema
    evaluate_run(run_dir)                     # loads log + task rubric, writes run_dir/score.json

* ``check(ctx) -> ItemResult(score in [0, 1], evidence, note)``. A check that raises scores 0 with the error in its
  note, so one bug never kills the whole evaluation.
* ``gate(ctx) -> bool | (bool, reason)``: a failing gate zeroes the item (``gated: true``). Gates may look at other
  items through ``ctx.item(id)`` and at events through ``ctx.event(id)``.
* ``multiplier="progress"``: points are multiplied by progress p = detected events / all events.
* Events are detected lazily and memoised, so an event may depend on events defined later (E5 "before E6").
"""
from __future__ import annotations

import json
import math
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from hoigenbench.log import Log

from .basics import window
from .contacts import ContactTable

CATEGORIES = ("motion", "contact", "manipulation")


@dataclass
class ItemResult:
    score: float
    evidence: dict[str, Any] = field(default_factory=dict)
    note: str = ""


@dataclass
class Item:
    id: str
    category: str
    part: str
    requirement: str
    pts: float
    check: Callable[["Context"], ItemResult]
    multiplier: str | None = None                       # None | "progress"
    gate: Callable[["Context"], Any] | None = None
    gate_label: str | None = None                       # short human label of the gate, e.g. "X1", "f >= 0.25"


@dataclass
class Event:
    id: str
    name: str
    detect: Callable[["Context"], int | None]
    definition: str = ""


@dataclass
class Rubric:
    task: str
    title: str
    items: list[Item]
    events: list[Event] = field(default_factory=list)

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        total = sum(it.pts for it in self.items)
        if abs(total - 100.0) > 1e-6:
            raise ValueError(f"rubric {self.task!r}: item points sum to {total}, not 100")
        ids = [it.id for it in self.items] + [e.id for e in self.events]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"rubric {self.task!r}: duplicate ids {sorted(dup)}")
        for it in self.items:
            if it.category not in CATEGORIES:
                raise ValueError(f"item {it.id}: category {it.category!r} not in {CATEGORIES}")
            if it.multiplier not in (None, "progress"):
                raise ValueError(f"item {it.id}: multiplier must be None or 'progress'")
            if it.pts <= 0:
                raise ValueError(f"item {it.id}: pts must be > 0")

    def max_by_category(self) -> dict[str, float]:
        out = {c: 0.0 for c in CATEGORIES}
        for it in self.items:
            out[it.category] += it.pts
        return out


class _Pending:
    pass


class _NoRubric:
    """Stand-in so a Context can be built on a bare log (unit tests, tools that only need predicates)."""
    task, title, items, events = "", "", [], []


_EMPTY = _NoRubric()


_PENDING = _Pending()


class Context:
    """What a check sees: the log, its constants, lazily detected events, other items' results, a signal cache."""

    def __init__(self, log: Log, rubric: Rubric | None = None):
        rubric = rubric if rubric is not None else _EMPTY
        self.rubric = rubric
        self.log = log
        self.C: dict[str, Any] = log.constants or {}
        self.constants = self.C
        self.T = log.T
        self.hz = log.hz
        self.t = log.t
        self.ct = ContactTable(log)
        self.cache: dict[Any, Any] = {}
        self._events: dict[str, Any] = {}
        self._event_defs = {e.id: e for e in rubric.events}
        self.event_errors: dict[str, str] = {}
        self._items: dict[str, Any] = {}
        self._item_defs = {it.id: it for it in rubric.items}

    # ---- cache -------------------------------------------------------------------------------------------------
    def memo(self, key, fn: Callable[[], Any]):
        if key not in self.cache:
            self.cache[key] = fn()
        return self.cache[key]

    # ---- events ------------------------------------------------------------------------------------------------
    def event(self, eid: str) -> int | None:
        """Frame of event eid (None = undetected = infinity)."""
        v = self._events.get(eid)
        if v is _PENDING:
            raise RuntimeError(f"event dependency cycle through {eid}")
        if eid in self._events:
            return v
        self._events[eid] = _PENDING
        try:
            f = self._event_defs[eid].detect(self)
            f = None if f is None else int(f)
            if f is not None and not (0 <= f < self.T):
                f = None
        except Exception as ex:          # noqa: BLE001 - a broken detector = undetected event
            self.event_errors[eid] = f"{type(ex).__name__}: {ex}"
            f = None
        self._events[eid] = f
        return f

    @property
    def events(self) -> dict[str, int | None]:
        return {e.id: self.event(e.id) for e in self.rubric.events}

    def progress(self) -> float:
        if not self.rubric.events:
            return 1.0
        ev = self.events
        return sum(v is not None for v in ev.values()) / len(ev)

    def window(self, a, b, a_open: bool = False, b_open: bool = False) -> slice | None:
        """Frames between two events (ids or frames; None = infinity): [a, b] by default."""
        fa = self.event(a) if isinstance(a, str) else a
        fb = self.event(b) if isinstance(b, str) else b
        return window(fa, fb, self.T, a_open, b_open)

    def time(self, f: int | None) -> float | None:
        return None if f is None else float(self.t[f])

    def fmt_t(self, f: int | None) -> str:
        return "never" if f is None else f"{self.t[f]:.2f} s"

    # ---- items -------------------------------------------------------------------------------------------------
    def item(self, iid: str) -> ItemResult:
        """Ungated, unmultiplied result of item iid (memoised; used by gates such as 'Gate: X1')."""
        v = self._items.get(iid)
        if v is _PENDING:
            raise RuntimeError(f"item dependency cycle through {iid}")
        if iid in self._items:
            return v
        self._items[iid] = _PENDING
        it = self._item_defs[iid]
        try:
            r = it.check(self)
            if not isinstance(r, ItemResult):
                raise TypeError(f"check returned {type(r).__name__}, not ItemResult")
            s = float(r.score)
            if not math.isfinite(s):
                raise ValueError(f"score {s}")
            r.score = min(max(s, 0.0), 1.0)
        except Exception as ex:          # noqa: BLE001 - one broken check scores 0, the rest still run
            tb = traceback.extract_tb(ex.__traceback__)[-1]
            r = ItemResult(0.0, {"error": f"{type(ex).__name__}: {ex}", "where": f"{tb.filename}:{tb.lineno}"},
                           f"Check failed with an error ({type(ex).__name__}: {ex}); scored 0.")
        self._items[iid] = r
        return r


def _gate(it: Item, ctx: Context) -> tuple[bool, str]:
    if it.gate is None:
        return True, ""
    try:
        g = it.gate(ctx)
    except Exception as ex:              # noqa: BLE001
        return False, f"gate error ({type(ex).__name__}: {ex})"
    if isinstance(g, tuple):
        return bool(g[0]), str(g[1]) if len(g) > 1 else ""
    return bool(g), ""


def jsonable(x, nd: int = 5):
    """Make evidence JSON-safe: numpy -> python, NaN/inf -> None, floats rounded."""
    if isinstance(x, dict):
        return {str(k): jsonable(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v, nd) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist(), nd)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if not math.isfinite(x):
            return None
        return round(x, nd)
    return x


def evaluate(rubric: Rubric, log: Log) -> dict[str, Any]:
    """Score a log with a rubric -> dict in the score.json schema (CONTRACT §8)."""
    t0 = time.perf_counter()
    ctx = Context(log, rubric)
    events = []
    for e in rubric.events:
        f = ctx.event(e.id)
        d = {"id": e.id, "name": e.name, "frame": f, "t": ctx.time(f)}
        if e.id in ctx.event_errors:
            d["note"] = f"detector error: {ctx.event_errors[e.id]}"
        events.append(d)
    p = ctx.progress()
    items = []
    by_cat = {c: {"points": 0.0, "max": 0.0} for c in CATEGORIES}
    total = 0.0
    for it in rubric.items:
        ok, reason = _gate(it, ctx)
        mult = p if it.multiplier == "progress" else 1.0
        if ok:
            r = ctx.item(it.id)
            points = it.pts * r.score * mult
            note = r.note
            if it.multiplier == "progress":
                note = f"{note} (x progress {p:.2f})" if note else f"x progress {p:.2f}"
            score, evidence = r.score, r.evidence
        else:
            points, score = 0.0, 0.0
            note = f"Gated: {reason}" if reason else "Gated: prerequisite not met."
            evidence = {"gate": reason}
        by_cat[it.category]["points"] += points
        by_cat[it.category]["max"] += it.pts
        total += points
        label = it.gate_label or (getattr(it.gate, "__name__", "gate") if it.gate is not None else None)
        items.append({"id": it.id, "category": it.category, "part": it.part, "requirement": it.requirement,
                      "pts": it.pts, "score": score, "multiplier": mult, "gated": not ok, "gate": label,
                      "points": points, "note": note, "evidence": evidence})
    meta = log.meta
    n_frames = int(meta.get("n_frames", log.T))
    res = {
        "task": rubric.task,
        "title": rubric.title,
        "total": total,
        "max": 100,
        "by_category": by_cat,
        "progress": p,
        "events": events,
        "items": items,
        "log": {"n_frames": n_frames,
                "duration_s": float(log.t[-1] - log.t[0] + 1.0 / log.hz) if log.T else 0.0,
                "policy_end_frame": meta.get("policy_end_frame"),
                "error": meta.get("error")},
    }
    res = jsonable(res)
    res["total"] = round(total, 3)
    for c in CATEGORIES:
        res["by_category"][c]["points"] = round(by_cat[c]["points"], 3)
    ctx.cache["_eval_seconds"] = time.perf_counter() - t0
    return res


def evaluate_run(run_dir: str | Path, task_id: str | None = None, write: bool = True) -> dict[str, Any]:
    """Load run_dir's log, load the task's rubric (task id from constants.json's 'task' if not given), score it and
    write run_dir/score.json."""
    from hoigenbench.tasks import load_task
    run_dir = Path(run_dir)
    log = Log.load(run_dir)
    tid = task_id or log.constants.get("task") or log.meta.get("task")
    if not tid:
        raise ValueError(f"{run_dir}: no task id given and none in constants.json")
    rubric = load_task(tid).load_rubric()
    res = evaluate(rubric, log)
    if write:
        (run_dir / "score.json").write_text(json.dumps(res, indent=1))
    return res
