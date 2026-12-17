"""Early stop for dev runs (2026-12-03): end a run once the stage under test is DECIDED. DEV ONLY, opt-in.

    python reference/run_ref.py <slug> <plan.py> <out> --resume-from D/ckpt_2.00.json \
        --stop-after shade_off home --stop-pad 1.0 --stop-on-fail --max-seconds 30

A target name is an executor step (decided when its StepState is done / failed / skipped) or a stage of the stage
template _lib/stageplan.py (decided by its `stage_exit` mark = pass, or its `stage_fail` mark = fail). The run stops
`pad_s` seconds after every target is decided, or after the first failed target, or (with on_fail) after the first failed
step / stage anywhere in the plan. The policy then returns None and the runner's usual settle (task settle_s) follows, so
the log, score.json and audit are those of a run whose plan ended there. `--max-seconds` is the time limit; the plan
ending by itself ends the run as always. Events and items are scored on the shortened log (items gated on later events
read 0 in every trial alike).

Writes <out>/stop.json: reason (decided / failed / plan_end / none), t_decided, t_stop, per-target status and time, the
first failed step / stage, and every stage_enter / stage_exit / stage_fail mark. Also rewrites <out>/plan_log.json at
the stop (PlanPolicy writes it only once a second) when $HGB_ADL_LOG_DIR is set. Works around any policy whose object (or
a wrapper's `.pol` chain: exact_resume's _Wrapped / _Live) has `.ex` (a PlanExecutor: agents.adl.policy.PlanPolicy and
harness.policy.PlanPolicy). Without `.ex` it never stops early (stop.json says so).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

DONE, FAIL = ("done", "skipped"), ("failed",)


def _make(policy, info):
    from .sim.runner import _make as make
    return make(policy, info)


def _executor(pol, depth=6):
    for _ in range(depth):
        if pol is None:
            return None
        ex = getattr(pol, "ex", None)
        if ex is not None:
            return ex
        pol = getattr(pol, "pol", None)
    return None


class EarlyStop:
    """Policy factory wrapper: EarlyStop(inner, after=("home",), pad_s=1.0, on_fail=True, out="R/trial")."""

    def __init__(self, inner, after=(), pad_s: float = 0.5, on_fail: bool = False, out: str | Path | None = None):
        self.inner = inner
        self.after = tuple(after or ())
        self.pad_s = float(pad_s)
        self.on_fail = bool(on_fail)
        self.out = Path(out) if out is not None else None
        self.__name__ = getattr(inner, "__name__", str(inner) if isinstance(inner, (str, Path)) else type(inner).__name__)
        self.info: dict = {"after": list(self.after), "pad_s": self.pad_s, "on_fail": self.on_fail, "reason": "none",
                           "t_decided": None, "t_stop": None, "targets": {}, "first_fail": None}
        self._stopper = None

    def __call__(self, info):
        self._stopper = _Stopper(self, _make(self.inner, info))
        return self._stopper

    def finish(self) -> dict:
        """Called by run_ref after the run (writes stop.json for runs that ended without the stopper deciding)."""
        if self._stopper is not None:
            self._stopper.write()
        return self.info


class _Stopper:
    def __init__(self, es: EarlyStop, pol):
        self.es, self.pol = es, pol
        self.i_log = 0
        self.marks: list = []
        self.stage_status: dict = {}
        self.t_dec = None
        self.done = False
        self.written = False
        self.ex = None
        self.t = None

    def _scan(self, ex):
        log = getattr(ex.ctx, "log", None) or []
        for e in log[self.i_log:]:
            ev = e.get("event") if isinstance(e, dict) else None
            if ev in ("stage_enter", "stage_exit", "stage_fail"):
                self.marks.append({k: e.get(k) for k in ("t", "event", "stage", "phase", "why") if e.get(k) is not None})
                st = e.get("stage")
                if ev == "stage_exit":
                    self.stage_status.setdefault(st, ("pass", float(e.get("t", 0.0))))
                elif ev == "stage_fail":
                    self.stage_status.setdefault(st, ("fail", float(e.get("t", 0.0))))
                    if self.es.info["first_fail"] is None:
                        self.es.info["first_fail"] = {"stage": st, "phase": e.get("phase"), "why": e.get("why"),
                                                      "t": e.get("t")}
        self.i_log = len(log)

    def _target(self, ex, name):
        st = ex.state.get(name)
        if st is not None:
            if st.status in DONE:
                return "pass", st.t_end
            if st.status in FAIL:
                return "fail", st.t_end
            return None, None
        if name in self.stage_status:
            return self.stage_status[name]
        return None, None

    def act(self, obs):
        a = self.pol.act(obs)
        self.t = float(obs["t"])
        if self.done:
            return None
        ex = self.ex = self.ex or _executor(self.pol)
        if a is None:
            if ex is not None:
                self._scan(ex)
                if self.t_dec is None:
                    self._decide(ex)
                self._targets(ex)
                self.es.info["reason"] = "none"           # the plan ended this frame (stop reason: plan_end)
            if self.es.info["reason"] == "none":
                self.es.info["reason"] = "plan_end"
            self.es.info["t_stop"] = self.t
            self.done = True
            self.write()
            return None
        if ex is None or not (self.es.after or self.es.on_fail):
            return a
        self._scan(ex)
        if self.t_dec is None:
            self._decide(ex)
        if self.t_dec is not None and self.t >= self.t_dec + self.es.pad_s - 1e-9:
            self.es.info["t_stop"] = self.t
            self.done = True
            self.write()
            return None
        return a

    def _targets(self, ex):
        res = {}
        for n in self.es.after:
            s, t = self._target(ex, n)
            res[n] = {"status": s or "undecided", "t": None if t is None else float(t)}
        self.es.info["targets"] = res
        return res

    def _decide(self, ex):
        info = self.es.info
        res = self._targets(ex)
        if self.es.on_fail and info["first_fail"] is None:
            for n, st in ex.state.items():
                if st.status in FAIL:
                    info["first_fail"] = {"step": n, "t": None if st.t_end is None else float(st.t_end)}
                    break
        failed = [r["t"] for r in res.values() if r["status"] == "fail"]
        if failed:
            info["reason"] = "failed"
            self.t_dec = min(t if t is not None else self.t for t in failed)
        elif res and all(r["status"] == "pass" for r in res.values()):
            info["reason"] = "decided"
            self.t_dec = max(r["t"] if r["t"] is not None else self.t for r in res.values())
        elif self.es.on_fail and info["first_fail"] is not None:
            info["reason"] = "failed"
            t = info["first_fail"].get("t")
            self.t_dec = float(t) if t is not None else self.t
        if self.t_dec is not None:
            info["t_decided"] = float(self.t_dec)

    def write(self):
        es = self.es
        if self.ex is not None:
            self._scan(self.ex)
            if self.es.info["targets"] == {} and es.after:
                self._targets(self.ex)
        es.info["stage_marks"] = self.marks
        es.info["t_last"] = self.t
        if self.ex is None:
            es.info["note"] = "no executor found on the policy: early stop inactive"
        if es.out is not None:
            es.out.mkdir(parents=True, exist_ok=True)
            (es.out / "stop.json").write_text(json.dumps(es.info, indent=1, default=str))
            log_dir = os.environ.get("HGB_ADL_LOG_DIR")
            if self.ex is not None and log_dir and self.done:
                ctx = self.ex.ctx
                (Path(log_dir) / "plan_log.json").write_text(json.dumps(
                    {"t": self.t, "steps": self.ex.summary(), "thumb_stats": ctx.blackboard.get("thumb_stats"),
                     "arm_trace": ctx.blackboard.get("arm_trace"), "log": ctx.log, "early_stop": True},
                    default=str, indent=0))
        self.written = True
