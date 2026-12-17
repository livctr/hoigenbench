"""Test helpers for tests/test_rubric_<slug>.py: the required tests in a few lines, and the
EXPLOITS table that taskcheck runs too.

    # tests/test_rubric_my_task.py
    import pytest
    from hoigenbench.taskkit.testing import TaskTests
    T = TaskTests("my_task")

    def test_structure():   T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=8)
    def test_do_nothing():  T.do_nothing()
    def test_success():     T.success()
    @pytest.mark.parametrize("name", T.exploit_names())
    def test_exploit(name): T.exploit(name)
    def test_fast():        T.fast()

EXPLOITS (in tasks/<slug>/fakes.py): {name: spec}. spec keys:
    kw: dict                 keyword arguments for fakes.success_log(**kw)   (or)  log: callable() -> Log
    no_events: [ids]         must NOT fire                  events: [ids]       must fire
    zero: [item ids]         must score 0 points            gated: [item ids]   must be gated
    max_total / min_total    bounds on the total
    lost_only: {id: pts}     the items lost against the success log, exactly (a manner failure loses only its item);
                             changes below tol (default 0.1 points) are ignored
    note: {id: "text"}       the item's note contains the text
    lost_includes: [ids]     these items are lost (at least)
    why: str                 what the fake imitates (for the report)
The pre-kit tuple form {name: (kwargs, {events_none, zero, max_total, lost, lost_includes})} is accepted too.
"""
from __future__ import annotations

import time
from functools import cached_property
from typing import Any

from hoigenbench.rubric import evaluate


def _pts(res):
    return {it["id"]: it["points"] for it in res["items"]}


def _ev(res):
    return {e["id"]: e["frame"] for e in res["events"]}


def _items(res):
    return {it["id"]: it for it in res["items"]}


ALIASES = {"events_none": "no_events", "lost": "lost_only"}     # the pre-kit EXPLOITS format


def normalize_spec(spec) -> dict:
    """A kit spec dict, or the pre-kit tuple form (kwargs, expectations) with events_none / lost / lost_includes."""
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        kw, exp = spec
        out = {"kw": dict(kw)}
        for k, v in dict(exp).items():
            out[ALIASES.get(k, k)] = v
        return out
    return dict(spec)


def check_expectations(res: dict, spec: dict, ref: dict | None = None) -> list[str]:
    """Problems of one scored fake against its expectations (empty = ok)."""
    spec = normalize_spec(spec)
    why = []
    ev, it = _ev(res), _items(res)
    for e in spec.get("no_events", []):
        if ev.get(e) is not None:
            why.append(f"{e} fired (frame {ev[e]})")
    for e in spec.get("events", []):
        if ev.get(e) is None:
            why.append(f"{e} did not fire")
    for i in spec.get("zero", []):
        if it[i]["points"] > 1e-9:
            why.append(f"{i} paid {it[i]['points']:.2f}")
    for i in spec.get("gated", []):
        if not it[i]["gated"]:
            why.append(f"{i} not gated")
    if "max_total" in spec and res["total"] > spec["max_total"] + 1e-9:
        why.append(f"total {res['total']:.2f} > {spec['max_total']}")
    if "min_total" in spec and res["total"] < spec["min_total"] - 1e-9:
        why.append(f"total {res['total']:.2f} < {spec['min_total']}")
    if "lost_only" in spec and ref is not None:
        a, b = _pts(res), _pts(ref)
        tol = float(spec.get("tol", 0.1))         # point changes below tol (numerical noise of the fake) are ignored
        lost = {k: round(b[k] - a[k], 3) for k in a if abs(b[k] - a[k]) > tol}
        want = spec["lost_only"]
        if isinstance(want, (list, tuple, set)):
            if set(lost) != set(want):
                why.append(f"lost {lost}, expected only {sorted(want)}")
        else:
            if set(lost) != set(want) or any(abs(lost[k] - want[k]) > 0.05 for k in want if k in lost):
                why.append(f"lost {lost}, expected {want}")
    if spec.get("lost_includes") and ref is not None:
        a, b = _pts(res), _pts(ref)
        miss = [k for k in spec["lost_includes"] if b[k] - a[k] <= 1e-6]
        if miss:
            why.append(f"did not lose {miss}")
    for i, txt in (spec.get("note") or {}).items():
        if txt not in it[i]["note"]:
            why.append(f"{i} note lacks {txt!r}: {it[i]['note'][:120]}")
    return why


def run_exploits(rubric, fakes_mod, exploits: dict | None = None) -> list[dict]:
    exploits = exploits if exploits is not None else getattr(fakes_mod, "EXPLOITS", {})
    ref = evaluate(rubric, fakes_mod.success_log()) if hasattr(fakes_mod, "success_log") else None
    rows = []
    for name, spec in exploits.items():
        spec = normalize_spec(spec)
        try:
            log = spec["log"]() if "log" in spec else fakes_mod.success_log(**spec.get("kw", {}))
            res = evaluate(rubric, log)
            why = check_expectations(res, spec, ref)
            rows.append({"name": name, "ok": not why, "why": "; ".join(why), "total": res["total"],
                         "imitates": spec.get("why", "")})
        except Exception as e:                   # noqa: BLE001
            rows.append({"name": name, "ok": False, "why": f"{type(e).__name__}: {e}", "total": None,
                         "imitates": spec.get("why", "")})
    return rows


class TaskTests:
    """The standard rubric tests of one task (rubric from tasks/<slug>/rubric.py, fakes from tasks/<slug>/fakes.py)."""

    def __init__(self, slug: str):
        self.slug = slug

    @cached_property
    def rubric(self):
        from hoigenbench.tasks import load_task
        return load_task(self.slug).load_rubric()

    @cached_property
    def fakes(self):
        from hoigenbench.taskkit.check import load_module, task_dir
        return load_module(task_dir(self.slug) / "fakes.py", f"hgb_task_{self.slug}_fakes")

    @cached_property
    def ideal(self) -> dict:
        return evaluate(self.rubric, self.fakes.success_log())

    def exploit_names(self) -> list[str]:
        try:
            return list(getattr(self.fakes, "EXPLOITS", {}))
        except FileNotFoundError:
            return []

    # ---- the required tests --------------------------------------------------------------------------------------
    def structure(self, split: dict | None = None, n_events: int | None = None, gated: set | None = None,
                  progress: set | None = None) -> None:
        r = self.rubric
        assert abs(sum(i.pts for i in r.items) - 100) < 1e-9
        if split is not None:
            assert r.max_by_category() == split, r.max_by_category()
        if n_events is not None:
            assert len(r.events) == n_events
        if gated is not None:
            assert {i.id for i in r.items if i.gate} == set(gated)
        if progress is not None:
            assert {i.id for i in r.items if i.multiplier == "progress"} == set(progress)

    def do_nothing(self, max_total: float = 2.0, duration_s: float | None = None) -> dict:
        from hoigenbench.taskkit import fakes as F
        from hoigenbench.tasks import load_task
        dur = duration_s or float(load_task(self.slug).episode["duration_s"])
        log = self.fakes.null_log() if hasattr(self.fakes, "null_log") else F.null_log(F.rest_log(self.slug), dur)
        res = evaluate(self.rubric, log)
        assert res["total"] <= max_total, [(i["id"], i["points"], i["note"]) for i in res["items"] if i["points"]]
        assert res["progress"] == 0, [e for e in res["events"] if e["frame"] is not None]
        return res

    def success(self, min_total: float = 95.0) -> dict:
        res = self.ideal
        assert res["total"] >= min_total, [(i["id"], round(i["points"], 2), i["note"]) for i in res["items"]
                                           if i["score"] < 1]
        assert res["progress"] == 1.0, [e["id"] for e in res["events"] if e["frame"] is None]
        for it in res["items"]:
            assert it["note"], it["id"]
        fr = [e["frame"] for e in res["events"]]
        assert all(f is not None for f in fr)
        return res

    def exploit(self, name: str) -> dict:
        spec = normalize_spec(self.fakes.EXPLOITS[name])
        log = spec["log"]() if "log" in spec else self.fakes.success_log(**spec.get("kw", {}))
        res = evaluate(self.rubric, log)
        why = check_expectations(res, spec, self.ideal)
        assert not why, f"{name} ({spec.get('why', '')}): " + "; ".join(why)
        return res

    def fast(self, duration_s: float = 121.0, max_s: float = 20.0, **kw) -> None:
        log = self.fakes.success_log(duration_s=duration_s, **kw)
        t0 = time.perf_counter()
        evaluate(self.rubric, log)
        assert time.perf_counter() - t0 < max_s
