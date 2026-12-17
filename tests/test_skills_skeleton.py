"""Smoke test of the hoigenbench.skills skeleton: imports, the executor's scheduling, and the plan module's shape.
No MuJoCo scene is built (the SMPL-X scene is heavy); a fake info / obs stands in."""
from __future__ import annotations

import importlib

import numpy as np

from hoigenbench.skills import events as E
from hoigenbench.skills.context import Skill, SkillContext, Status
from hoigenbench.skills.executor import Plan, PlanExecutor, Retry, Step

MODULES = ["context", "scene", "kin", "motion", "hand", "events", "reach", "grasp", "transport", "twist", "pour",
           "executor", "audit", "grip"]


def test_modules_import():
    for m in MODULES:
        importlib.import_module(f"hoigenbench.skills.{m}")
    importlib.import_module("hoigenbench.agents.adl.policy")
    importlib.import_module("hoigenbench.agents.adl.plans.bottle_pour")


def _info(nu=4):
    return {"actuator_names": [f"a{i}" for i in range(nu)], "init_targets": np.zeros(nu), "control_hz": 60}


def _obs(t):
    return {"t": t, "frame": int(round(t * 60)), "extra": {}}


class Ticks(Skill):
    """Finishes after n ticks, writing a value into actuator a0; fails if told to."""
    claims = ("R_arm",)

    def __init__(self, n, fail=False, name="ticks"):
        self.n, self.fail, self.name, self.k = n, fail, name, 0

    def start(self, ctx):
        self.k = 0

    def step(self, ctx):
        self.k += 1
        ctx.cmd.set("a0", self.k)
        if self.fail and self.k >= self.n:
            return Status.FAILED
        return Status.DONE if self.k >= self.n else Status.RUNNING


def _run(plan, seconds=1.0):
    ex = PlanExecutor(_info(), plan, build_layers=False)
    out = []
    for i in range(int(seconds * 60)):
        a = ex.tick(_obs(i / 60))
        out.append(a)
        if a is None:
            break
    return ex, out


def test_sequence_and_sync():
    sA, sB = Ticks(3, name="A"), Ticks(2, name="B")
    plan = Plan(Step("A", sA, lane="R"), Step("B", sB, lane="L", after="A"),
                Step("C", Ticks(1, name="C"), lane="L", after="B", when=lambda c: c.t > 0.2))
    ex, out = _run(plan)
    st = ex.summary()
    assert st["A"]["status"] == st["B"]["status"] == st["C"]["status"] == "done"
    assert st["A"]["t_end"] < st["B"]["t_start"] + 1e-9 and st["C"]["t_start"] > 0.2
    assert out[-1] is None and isinstance(out[0], dict) and out[0]["targets"].shape == (4,)
    assert out[0]["stiffness"].shape == (6,) and out[0]["grip"].shape == (10,)


def test_retry_then_abort():
    plan = Plan(Step("A", Ticks(1, name="A"), lane="R"),
                Step("B", Ticks(2, fail=True, name="B"), lane="R", after="A", on_fail=Retry("A", max=2)))
    ex, out = _run(plan)
    st = ex.summary()
    assert st["B"]["retries"] == 2 and st["B"]["status"] == "failed" and ex.finished


def test_timeout_fails_step():
    plan = Plan(Step("A", Ticks(10_000, name="A"), lane="R", timeout_s=0.1))
    ex, out = _run(plan, seconds=0.5)
    assert ex.summary()["A"]["status"] == "failed"


def test_held_for_predicate():
    ctx = SkillContext(info=_info())
    flag = {"on": True}
    p = E.held_for(lambda c: flag["on"], 0.2)
    ctx.t = 0.0
    assert not p(ctx)
    ctx.t = 0.25
    assert p(ctx)
    flag["on"] = False
    ctx.t = 0.3
    assert not p(ctx)


def test_until_frees_claims_before_activation():
    flag = {"stop": False}
    hold = Ticks(10_000, name="hold")
    rel = Ticks(1, name="rel")
    plan = Plan(Step("hold", hold, lane="H", until=lambda c: flag["stop"]),
                Step("rel", rel, lane="R", when=lambda c: c.t > 0.1))
    ex = PlanExecutor(_info(), plan, build_layers=False)
    for i in range(30):
        flag["stop"] = i >= 7                    # the hold ends on the tick rel becomes ready
        if ex.tick(_obs(i / 60)) is None:
            break
    st = ex.summary()
    assert st["hold"]["status"] == "done" and st["rel"]["status"] == "done"


def test_claim_wait_then_fail():
    plan = Plan(Step("A", Ticks(10_000, name="A"), lane="R"), Step("B", Ticks(2, name="B"), lane="X"))
    ex, out = _run(plan, seconds=1.0)
    st = ex.summary()
    assert st["B"]["status"] == "failed" and st["B"]["t_start"] >= 0.5 - 1e-9


def test_members_list_form():
    info = _info()
    info["stiffness_groups"] = {"names": ["trunk", "R_arm", "L_arm", "R_hand", "L_hand", "legs"],
                                "members": [[], ["a0", "a1"], [], ["a2"], [], []]}
    plan = Plan(Step("A", Ticks(3, name="A"), lane="R"), Step("B", Ticks(2, name="B"), lane="R", after="A", overlap_s=0.02))
    ex = PlanExecutor(info, plan, build_layers=False)
    for i in range(30):
        if ex.tick(_obs(i / 60)) is None:
            break
    assert ex.summary()["B"]["status"] == "done"


def test_successor_steps_in_the_same_tick():
    """A step that finishes in tick k is followed by its successor stepping in tick k (no one-tick gap)."""
    a, b = Ticks(2, name="A"), Ticks(3, name="B")
    plan = Plan(Step("A", a, lane="R"), Step("B", b, lane="R", after="A"))
    ex = PlanExecutor(_info(), plan, build_layers=False)
    ex.tick(_obs(0.0))
    ex.tick(_obs(1 / 60))                    # A returns DONE here ...
    assert ex.summary()["A"]["status"] == "done" and b.k == 1      # ... and B has already stepped once


class TrunkUser(Ticks):
    """Claims the trunk (like a trunk-assisted Reach) and records whether it was still allowed to use it."""
    def __init__(self, n, name="trunk_user"):
        super().__init__(n, name=name)
        self.trunk = True
        self.claims = ("R_arm", "trunk")


class Holder(Ticks):
    claims = ("L_hand",)


def test_trunk_guard_strips_the_other_sides_trunk():
    """Bimanual rule: while a guard_trunk step of one side is active, a step of the other side starts without
    the trunk (claim dropped, .trunk False, logged); the holding side's own steps keep it."""
    hold, user, own = Holder(30, name="hold"), TrunkUser(5, name="r_trunk"), TrunkUser(5, name="l_trunk")
    own.claims = ("L_arm", "trunk")
    plan = Plan(Step("L_hold", hold, lane="L_hand", guard_trunk=True),
                Step("L_own", own, lane="L"),
                Step("R_reach", user, lane="R", when=lambda c: c.t > 0.05))
    ex, _ = _run(plan, 1.0)
    assert user.trunk is False and "trunk" not in user.claims
    assert own.trunk is True and "trunk" in own.claims
    assert any(e.get("event") == "trunk_guard" and e.get("step") == "R_reach" for e in ex.ctx.log)


def test_trunk_guard_predicate_off_keeps_trunk():
    hold, user = Holder(30, name="hold"), TrunkUser(5, name="r_trunk")
    plan = Plan(Step("L_hold", hold, lane="L_hand", guard_trunk=lambda c: False), Step("R_reach", user, lane="R"))
    _run(plan, 1.0)
    assert user.trunk is True and "trunk" in user.claims


def test_resume_at_marks_earlier_steps_done_and_restarts_holds():
    """Dev resume (snapshot + plan.start_at): steps before the named one (plan order) are done, holds in a
    "<side>_hand" lane restart, the named step and later ones run."""
    hold = Holder(10_000, name="hold")
    a, b, c, d = (Ticks(2, name=n) for n in "abcd")
    plan = Plan(Step("A", a, lane="L"), Step("H", hold, lane="L_hand", after="A"),
                Step("B", b, lane="R"), Step("C", c, lane="R", after="B"), Step("D", d, lane="L", after="A"))
    ex = PlanExecutor(_info(), plan, build_layers=False)
    out = ex.resume_at("C", label="test")
    assert out["done"] == ["A", "B"] and out["restarted"] == ["H"] and out["pending"] == ["C", "D"]
    for i in range(30):
        ex.tick(_obs(1.0 + i / 60))
    st = ex.summary()
    assert a.k == 0 and b.k == 0                      # never re-run
    assert st["C"]["status"] == st["D"]["status"] == "done" and st["H"]["status"] == "active"
    assert any(e.get("event") == "resume" and e.get("label") == "test" for e in ex.ctx.log)


def test_skip_if_skips_a_pending_step_and_starts_its_successor():
    a, b, c = Ticks(2, name="a"), Ticks(2, name="b"), Ticks(2, name="c")
    plan = Plan(Step("A", a, lane="R"), Step("B", b, lane="R", after="A", skip_if=lambda ctx: True),
                Step("C", c, lane="R", after="B"))
    ex, _ = _run(plan, 1.0)
    st = ex.summary()
    assert st["B"]["status"] == "skipped" and b.k == 0 and st["C"]["status"] == "done"
