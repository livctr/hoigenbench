"""Skill harness (hoigenbench/harness), no simulation: specs, seeds and placements, the plan vocabulary on a fake
context, predicates / objectives, the metric helpers on synthetic data, and the search loop with a fake runner."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from hoigenbench.harness import SPEC_DIR
from hoigenbench.harness import metrics as M
from hoigenbench.harness import predicates as P
from hoigenbench.harness.build import placements_for, scene_overrides
from hoigenbench.harness.plan import Builder, skill_class
from hoigenbench.harness.spec import load_spec
from hoigenbench.tasks import load_task

MIN = {"name": "t", "plan": {"steps": []}}


def test_shipped_specs_load_and_describe():
    names = sorted(p.stem for p in SPEC_DIR.glob("*.yaml"))
    assert {"bottle_wrap_lift", "cap_pinch_carry", "cup_stabilise"} <= set(names)
    for n in names:
        s = load_spec(n)
        assert s.name == n and s.task == "drink_water" and s.success and s.focus
        assert set(s.seeds["tuned"]).isdisjoint(s.seeds["held_out"])
        if "python" in s.plan:                           # a plan built in Python (harness plan.py supports it)
            import importlib
            mod, _, attr = s.plan["python"].partition(":")
            assert callable(getattr(importlib.import_module(mod), attr)), n
        else:
            for st in s.plan["steps"]:
                skill_class(st["skill"])                 # every skill name resolves
        assert s.searchable(), n


def test_spec_validation():
    with pytest.raises(ValueError, match="unknown spec keys"):
        load_spec({**MIN, "bogus": 1})
    with pytest.raises(ValueError, match="both tuned and held out"):
        load_spec({**MIN, "seeds": {"tuned": [0, 1], "held_out": [1]}})
    with pytest.raises(ValueError, match="plan"):
        load_spec({"name": "x", "plan": {"steps": [], "python": "a:b"}})
    with pytest.raises(ValueError, match="outside"):
        load_spec({**MIN, "params": {"h": {"default": 0.2, "low": 0.0, "high": 0.1}}})
    with pytest.raises(ValueError, match="runner"):
        load_spec({**MIN, "runner": {"speed": 2}})
    s = load_spec({**MIN, "params": {"h": {"default": 0.05, "low": 0.04, "high": 0.06}, "n": {"default": 3, "low": 1, "high": 5},
                                     "mode": {"default": "a", "choices": ["a", "b"]}, "fixed": [1, 2]}})
    assert s.resolve() == {"h": 0.05, "n": 3, "mode": "a", "fixed": [1, 2]}
    assert s.resolve({"h": 0.5, "n": 4.4})["h"] == 0.06 and s.resolve({"n": 4.4})["n"] == 4   # clipped / rounded
    with pytest.raises(KeyError):
        s.resolve({"nope": 1})
    with pytest.raises(ValueError):
        s.resolve({"mode": "c"})
    assert [p.name for p in s.searchable()] == ["h", "n", "mode"]
    assert load_spec({**MIN, "seeds": {"tuned": [0]}}, overrides={"seeds": {"held_out": [5]}}).seeds == {"tuned": [0], "held_out": [5]}


def test_placements_match_the_earlier_harnesses():
    """A seed means the same object position as in b1_harness / adl_b2b_harness (rng 1000 + seed: dx, dy, yaw)."""
    from hoigenbench.agents.adl.harness.b1_harness import seed_xy
    from hoigenbench.validation.adl_b2b_harness import seed_offsets
    task = load_task("drink_water")
    bottle = load_spec("bottle_wrap_lift")
    cap = load_spec("cap_pinch_carry")
    for seed in (0, 1, 10, 14):
        assert placements_for(bottle, task, seed)["bottle"]["xy"] == pytest.approx(list(seed_xy(seed, (-0.17, 0.20))))
        so = seed_offsets(seed)
        p = placements_for(cap, task, seed)["cap"]
        assert p["xy"] == pytest.approx([0.17 + so["dxy"][0], 0.12 + so["dxy"][1]]) and p["yaw"] == pytest.approx(so["yaw"])
        assert p["via"] == "free_joint"
    assert placements_for(bottle, task, 3) == placements_for(bottle, task, 3)


def test_scene_overrides():
    task = load_task("drink_water")
    ov, pl = scene_overrides(load_spec("bottle_wrap_lift"), task, 1)
    objs = {o["name"]: o for o in ov["scene"]["objects"]}
    assert set(objs) == {"bottle", "cup"} and ov["assist"] is False
    tb = next(o for o in task.spec["scene"]["objects"] if o["name"] == "bottle")["params"]
    assert objs["bottle"]["params"]["fill_count"] == 0                     # the spec's override ...
    assert {k: v for k, v in objs["bottle"]["params"].items() if k != "fill_count"} == \
        {k: v for k, v in tb.items() if k != "fill_count"}                 # ... over the task's own params
    assert objs["bottle"]["on_table"] == pytest.approx(pl["bottle"]["xy"]) and objs["cup"]["on_table"] == [0.13, 0.22]
    ov, pl = scene_overrides(load_spec("cap_pinch_carry"), task, 0)
    b = next(o for o in ov["scene"]["objects"] if o["name"] == "bottle")
    assert b["params"]["engaged"] is False and b["params"]["fill_as_mass"] is True     # no-water mode
    assert ov["episode"]["seed"] == 0 and ov["episode"]["settle_s"] == 0.0
    ov, _ = scene_overrides(load_spec({**MIN, "scene": {"keep": ["cup"]}, "water": True, "body": {"grip_floor": 0.02}}), task, 0)
    assert [o["name"] for o in ov["scene"]["objects"]] == ["cup"] and ov["body"]["grip_floor"] == 0.02
    assert ov["body"]["preset"] == "v3"


# ---- the plan vocabulary on a fake context ---------------------------------------------------------------------------
class _Obj(SimpleNamespace):
    def radius_at(self, h):
        return 0.03 + 0.1 * h


class _Shape:
    def __init__(self, **kw):
        self.kw = kw

    def wrist_for(self, obj, region=(0.05, None), standoff=0.0):
        return ("wrist_for", obj.name, region, standoff)

    def candidates(self, obj, **kw):
        return ("candidates", obj.name, kw)


def _ctx():
    objs = {"cup": _Obj(name="cup", pos=np.array([0.1, 0.2, 0.74]), quat=np.array([math.cos(0.3), 0, 0, math.sin(0.3)]), mass=0.2)}
    scene = SimpleNamespace(obj=lambda n: objs[n], table_z=0.74)
    hands = {"R": SimpleNamespace(shape=lambda kind, radius, **o: _Shape(kind=kind, radius=radius, **o))}
    return SimpleNamespace(scene=scene, hands=hands, blackboard={}, t=0.0), objs


def test_builder_values_goals_predicates():
    spec = load_spec({**MIN, "params": {"h": {"default": 0.05, "low": 0.0, "high": 0.1}, "d": [0.01, 0.0, 0.02]},
                      "shapes": {"w": {"side": "R", "kind": "wrap", "radius": {"$radius_at": ["cup", "$h"]}, "obj": "cup",
                                       "opts": {"fingers": ["middle", "ring"]}}},
                      "goals": {"cup": {"$add": [{"$obj_xy": "cup"}, [0.03, -0.03]]}}})
    ctx, objs = _ctx()
    states = {"a": SimpleNamespace(status="active"), "b": SimpleNamespace(status="done")}
    B = Builder(spec, ctx, spec.resolve(), ex=SimpleNamespace(state=states), placements={"cup": {"xy": [0.5, 0.6]}})
    B.build_goals()
    assert B.goals["cup"] == pytest.approx([0.13, 0.17])
    assert B.value("$h") == 0.05 and B.value({"$diameter_at": ["cup", 0.05]}) == pytest.approx(0.07)
    assert B.value({"$mass": "cup"}) == 0.2 and B.value({"$table_z": None}) == 0.74
    assert B.value({"$placed_xy": "cup"}) == pytest.approx([0.5, 0.6])
    sh = B.value({"shape": "w"})["shape"]
    assert sh.kw["radius"] == pytest.approx(0.035) and sh.kw["fingers"] == ("middle", "ring") and sh.kw["obj"] is objs["cup"]
    assert B.value("@w") is sh and B.value({"$shape": "w"}) is sh
    g = B.value({"$wrist_for": {"shape": "w", "obj": "cup", "h": "$h", "az": None}})
    assert g(ctx) == ("wrist_for", "cup", (0.05, None), 0.0)
    assert B.value({"$candidates": {"shape": "w", "obj": "cup", "h": 0.04}})(ctx) == ("candidates", "cup", {"h": 0.04})
    pose = B.value({"$pose": {"obj": "cup", "offset": "$d", "z_over_table": 0.05, "R": "level_obj", "once": True}})
    P0 = pose(ctx)
    assert P0.p == pytest.approx([0.11, 0.2, 0.79]) and P0.R[:, 2] == pytest.approx([0, 0, 1])
    objs["cup"].pos = np.array([0.3, 0.3, 0.74])
    assert pose(ctx) is P0                                         # once: frozen
    live = B.value({"$pose": {"obj": "cup", "xy": {"$goal": "cup"}, "z": 0.9}})
    assert live(ctx).p == pytest.approx([0.13, 0.17, 0.9])
    assert B.value({"$step_active": "a"})(ctx) and B.value({"$step_done": "b"})(ctx) and B.value({"$step_over": "b"})(ctx)
    assert not B.value({"$step": ["a", ["done"]]})(ctx)
    ctx.blackboard["steps"] = {"a": "failed"}
    assert B.value({"$bb_step": ["a", ["failed"]]})(ctx)
    ctx.blackboard["flag"] = True
    lat = B.value({"$latched_for": [{"$flag": "flag"}, 1.0]})
    assert not lat(ctx)
    ctx.blackboard["flag"] = False
    ctx.t = 1.2
    assert lat(ctx)                                                # 1 s since it first held, though off now
    assert B.value({"$all_of": [{"$step_active": "a"}, {"$not": {"$flag": "flag"}}]})(ctx)
    assert B.value({"$any_of": [{"$flag": "flag"}, {"$after_t": 1.0}]})(ctx)
    with pytest.raises(KeyError):
        B.value("$nope")
    with pytest.raises(KeyError):
        B.value({"$bogus": 1})


def test_plan_steps_build_with_real_skill_classes():
    spec = load_spec({**MIN, "plan": {"steps": [
        {"name": "w", "skill": "Wait", "lane": "R", "args": {"T": 0.5}},
        {"name": "w2", "skill": "Wait", "lane": "R", "after": "w", "overlap_s": 0.1, "on_fail": {"retry": "w", "max": 2},
         "until": {"$step_done": "w"}, "timeout_s": 3}]}})
    ctx, _ = _ctx()
    B = Builder(spec, ctx, {}, ex=SimpleNamespace(state={}))
    plan = B.build_plan()
    assert [s.name for s in plan.steps] == ["w", "w2"] and plan.steps[1].on_fail.max == 2
    assert plan.steps[1].timeout_s == 3.0 and callable(plan.steps[1].until)
    bad = load_spec({**MIN, "plan": {"steps": [{"name": "x", "skill": "Wait", "lane": "R", "args": {"Q": 1}}]}})
    with pytest.raises(TypeError, match="step x"):
        Builder(bad, ctx, {}).build_plan()
    with pytest.raises(KeyError):
        skill_class("NoSuchSkill")


# ---- predicates and objectives ---------------------------------------------------------------------------------------
RES = {"run": {"error": None}, "audit": {"ok": True}, "success": True,
       "metrics": {"steps": {"a": {"status": "done"}, "b": {"status": "skipped"}},
                   "objects": {"cup": {"end_tilt_deg": 2.0, "moved_mm": 12.0}}, "marks": {"stabilise:hold": 2.5}}}


def test_predicates():
    ok, crit = P.evaluate([{"steps": ["a"]}, {"steps": "all", "status": ["done", "skipped"]},
                           {"metric": "objects.cup.end_tilt_deg", "lt": 5}, {"no_error": True}, {"audit_ok": True},
                           {"metric": "marks.stabilise:hold", "ge": 0}], RES)
    assert ok and len(crit) == 6
    ok, crit = P.evaluate([{"metric": "objects.cup.moved_mm", "lt": 10}, {"metric": "objects.cup.missing", "lt": 1},
                           {"any": [{"steps": ["b"]}, {"not": {"audit_ok": True}}]}], RES)
    assert not ok and list(crit.values()) == [False, False, False]
    assert P.evaluate([], RES) == (False, {})
    with pytest.raises(ValueError):
        P.evaluate([{"metric": "x", "lt": 1, "gt": 0}], RES)
    assert P.score({}, RES) == 100.0
    s = P.score({"terms": [{"success": 10}, {"metric": "objects.cup.moved_mm", "w": -1, "clip": [0, 10]},
                           {"metric": "objects.cup.nope", "w": -2, "clip": [0, 5]}]}, RES)
    assert s == 10 - 10 - 10                                     # a missing metric takes the worst clip bound


# ---- metric helpers ------------------------------------------------------------------------------------------------
def test_motion_metrics_on_a_minimum_jerk_reach():
    t = np.arange(0, 1.0 + 1e-9, 1 / 60)
    u = t / t[-1]
    s = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
    p = np.c_[0.3 * s, 0.1 * s, np.zeros_like(s)]
    mo = M.motion(t, p, 0.0, 1.0)
    assert mo["n_peaks"] == 1 and mo["path_ratio"] == pytest.approx(1.0, abs=1e-3) and mo["stops"] == []
    assert -6.0 < mo["ldlj"] < -4.0           # one minimum-jerk movement: -ln(102) = -4.6 with the peak-speed norm
    p2 = p + np.c_[0.0 * t, 0.0 * t, 0.02 * np.sin(2 * np.pi * 4 * t)]   # a tremor: rougher, more peaks
    mo2 = M.motion(t, p2, 0.0, 1.0)
    assert mo2["ldlj"] < mo["ldlj"] - 2 and mo2["n_peaks"] > 1 and mo2["path_ratio"] > 1.0
    assert M.longest_run(np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)) == (4, 6) and M.longest_run(np.zeros(3, bool)) is None
    q = np.array([[math.cos(0.4), 0, 0, math.sin(0.4)]])
    R = M.quat_mats(q)[0]
    assert R @ np.array([1, 0, 0]) == pytest.approx([math.cos(0.8), math.sin(0.8), 0])


def _fake_log():
    T = 30
    names = ["Hips", "Spine1", "LeftArm", "LeftForeArm", "LeftHand", "table", "cup"]
    links = names[:5]
    arrays = {"t": np.arange(T) / 60.0, "qpos": np.zeros((T, 3)),
              "contact_frame": np.array([3, 4, 5]), "contact_a": np.array([2, 1, 4]), "contact_b": np.array([3, 3, 6]),
              "contact_force": np.array([5.0, 9.0, 1.0]), "contact_depth": np.array([0.004, 0.006, 0.001])}
    arrays["qpos"][:, 0] = np.radians(np.linspace(10, 58, T))             # L_elbow_flex toward its 60 deg end
    arrays["qpos"][:, 2] = np.radians(4.0)                                # Spine1_rot inside a +-5 deg range
    meta = {"entity_names": names, "link_names": links, "link_parents": [-1, 0, 1, 2, 3], "control_hz": 60,
            "joint_names": ["L_elbow_flex", "L_shoulder_flex", "Spine1_rot"],
            "joint_ranges": [[0.0, math.radians(60)], [math.radians(-30), math.radians(150)],
                             [math.radians(-5), math.radians(5)]]}
    from hoigenbench.log import Log
    return Log(arrays, meta, {})


def test_self_penetration_and_joint_margins():
    log = _fake_log()
    sp = M.self_penetration(log)
    assert sp["depth_mm"] == 6.0 and sp["pair"] == "Spine1-LeftForeArm"    # LeftArm-LeftForeArm are adjacent: skipped
    jm = M.joint_margins(log, log.T - 1)
    assert jm["L_arm"]["joint"] == "L_elbow_flex" and jm["L_arm"]["min_margin_deg"] == pytest.approx(2.0, abs=0.1)
    assert 0 < jm["L_arm"]["near_limit_frac"] < 0.2
    assert jm["trunk"]["min_margin_deg"] == pytest.approx(1.0) and jm["trunk"]["near_limit_frac"] == 1.0   # 2 deg band
    assert M.get({"a": {"b": [1, {"c": 3}]}}, "a.b.1.c") == 3 and M.get({}, "x.y", 7) == 7


# ---- search with a fake runner -------------------------------------------------------------------------------------
def test_search_tuned_then_held_out(tmp_path, monkeypatch):
    from hoigenbench.harness import search as S
    spec = load_spec({**MIN, "seeds": {"tuned": [0, 1], "held_out": [10, 11]},
                      "params": {"x": {"default": 0.1, "low": 0.0, "high": 1.0}, "k": {"default": "a", "choices": ["a", "b"]}}})
    calls = []

    def fake_run_many(sp, jobs, n_jobs=1, nice=0, log=print):
        out = []
        for seed, split, params, odir, kf in jobs:
            calls.append((seed, split))
            good = params["x"] > 0.35 and params["k"] == "b"
            ok = good and (split == "tuned" or seed == 10)      # the held-out seed 11 never works: overfit shows
            sc = 100.0 * ok + 50.0 * params["x"] + 20.0 * (params["k"] == "b")      # a slope for CEM to climb
            out.append({"seed": seed, "split": split, "success": ok, "score": sc, "out": str(odir), "criteria": {}})
        return out
    monkeypatch.setattr(S, "run_many", fake_run_many)
    rep = S.search(spec, tag="s", method="cem", budget=16, pop=4, root=tmp_path, log=lambda *a: None)
    assert rep["candidates"][0]["params"] == {"x": 0.1, "k": "a"}            # the defaults go first
    assert all(0.0 <= c["params"]["x"] <= 1.0 and c["params"]["k"] in ("a", "b") for c in rep["candidates"])
    assert len(rep["candidates"]) == 16 and all(sp == "tuned" for _, sp in calls[:32])
    assert sum(1 for _, sp in calls if sp == "held_out") == 4             # defaults + best, after the search
    assert rep["best"]["tuned_success"] == "2 / 2" and rep["best"]["params"]["x"] > 0.35
    assert rep["best"]["held_out"]["success"] == "1 / 2" and rep["default"]["held_out"]["success"] == "0 / 2"
    assert (tmp_path / "t" / "s" / "search.md").exists() and "held-out" in (tmp_path / "t" / "s" / "search.md").read_text()
    rep = S.search(spec, tag="r", method="random", budget=5, root=tmp_path, log=lambda *a: None)
    assert len(rep["candidates"]) == 5
    p = spec.params["x"]
    assert S._from_u(p, S._to_u(p, 0.37)) == pytest.approx(0.37)
