"""Grasp bench (hoigenbench/grasp): the API, the catalog builder, the legacy adapters' choice, the
protocol's plan shape, the stage metrics on a synthetic log, the report. Fast: no simulation is stepped (one small
MuJoCo compile of a builder fragment)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from hoigenbench.grasp import api

GLASS = {"name": "t_glass", "kind": "free", "mass": 0.2, "material": "glass",
         "parts": [{"name": "body", "primitive": "cylinder", "size": [0.032, 0.05], "pos": [0, 0, 0.05], "graspable": True}],
         "support": {"pose": "upright", "on": "table"}, "intents": ["lift-hold-place", "pour"], "family": "W",
         "grasps": [{"feix": 1}]}
CAP = {"name": "t_cap", "kind": "free", "mass": 0.003,
       "parts": [{"name": "body", "primitive": "cylinder", "size": [0.015, 0.008], "pos": [0, 0, 0.008]}],
       "support": {"pose": "upright", "on": "table"}}
REMOTE = {"name": "t_remote", "kind": "free", "mass": 0.09,
          "parts": [{"name": "body", "primitive": "box", "size": [0.085, 0.0235, 0.011], "pos": [0, 0, 0.011]}],
          "support": {"pose": "flat", "on": "table", "yaw_deg": 180}}
MUG = {"name": "t_mug", "kind": "free", "mass": 0.35,
       "parts": [{"name": "body", "primitive": "cylinder", "size": [0.041, 0.048], "pos": [0, 0, 0.048], "role": "body"},
                 {"name": "handle", "primitive": "capsule", "size": [0.006, 0.025], "pos": [0.055, 0, 0.05],
                  "role": "handle", "mass": 0.05}],
       "support": {"pose": "upright", "on": "table"}}


def test_validate_entry():
    assert api.validate_entry(GLASS) == []
    assert api.is_benchable(GLASS)
    bad = {**GLASS, "parts": [{"primitive": "cone", "size": [1]}], "mass": -1, "family": "X"}
    errs = api.validate_entry(bad)
    assert any("primitive" in e for e in errs) and any("mass" in e for e in errs) and any("family" in e for e in errs)
    assert api.validate_entry({"name": "rope", "kind": "deformable"}) == []           # catalogued, not benched
    assert not api.is_benchable({"name": "rope", "kind": "deformable"})
    assert api.entry_family(GLASS) == "power"


def test_yaml_on_key_fixed(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("objects:\n  - name: a\n    kind: free\n    mass: 0.1\n    parts: [{name: b, primitive: sphere, size: [0.03]}]\n"
                 "    support: {pose: upright, on: table}\n    family: N\n")
    o = api.catalog_object("a", p)
    assert o["support"] == {"pose": "upright", "on": "table"} and o["family"] == "precision"
    assert api.validate_entry(o) == []


def test_dims_and_parts():
    d = api.dims(MUG)
    assert d["size"][2] == pytest.approx(0.096) and d["size"][0] == pytest.approx(0.041 + 0.061)
    assert api.part(MUG, "handle")["name"] == "handle"
    assert [p["name"] for p in api.graspable_parts(GLASS)] == ["body"]
    assert api.feix_types(GLASS) == [1]


def test_placement_deterministic_and_mirrored():
    a, b = api.placement(GLASS, "R", 3), api.placement(GLASS, "R", 3)
    assert a == b
    assert abs(a["dx"]) <= 0.03 and abs(a["dy"]) <= 0.03 and abs(a["dyaw_deg"]) <= 30
    l = api.placement(GLASS, "L", 3)
    assert l["xy"][0] == pytest.approx(-a["xy"][0]) and l["xy"][1] == pytest.approx(a["xy"][1])
    assert api.placement(GLASS, "R", 0)["xy"] == list(api.SPOT["R"])
    assert api.placement(REMOTE, "R", 0)["yaw_deg"] == 180 and api.placement(REMOTE, "L", 0)["yaw_deg"] == 0
    assert api.placement({**GLASS, "support": {"range": {"dxy": 0.0, "yaw_deg": 0.0}}}, "R", 7)["xy"] == list(api.SPOT["R"])
    assert api.split_of(1) == "tuned" and api.split_of(120) == "held_out" and api.split_of(50) == "other"
    assert set(api.TUNED_SEEDS).isdisjoint(api.HELD_OUT_SEEDS)


def _step(name, lane, until=None, after=None):
    from hoigenbench.skills.context import Skill
    from hoigenbench.skills.executor import Step
    return Step(name, Skill(), lane=lane, until=until, after=after)


def test_graspsteps_check():
    gs = api.GraspSteps([_step("R_reach", "R"), _step("R_grasp", "R"), _step("R_hold", "R_hand", until=api.hold_until("o"))],
                        "R_hold", lambda after: [])
    assert gs.check("R") == [] and gs.grasped("R") == "R_grasp"
    assert gs.check("L")                                         # wrong hand lane
    gs2 = api.GraspSteps([_step("bench_x", "R"), _step("R_hold", "R_hand")], "R_hold", lambda after: [])
    errs = gs2.check("R")
    assert any("bench_" in e for e in errs) and any("until" in e for e in errs)
    gs3 = api.GraspSteps([_step("R_a", "R")], None, lambda after: [], regrasp=[_step("R_b", "R")], transport=lambda *a, **k: None)
    assert gs3.grasped("R") == "R_b" and gs3.check("R") == []


def test_flag_and_step_predicates():
    from types import SimpleNamespace
    c = SimpleNamespace(blackboard={})
    f = api.hold_until("cup")
    assert not f(c)
    c.blackboard[api.release_key("cup")] = True
    assert f(c)
    c.blackboard["steps"] = {"a": "failed", "b": "active"}
    assert api.step_over("a")(c) and not api.step_over("b")(c) and not api.step_done("a")(c)


def test_builder_fragment_compiles_with_entry_mass():
    import mujoco
    from hoigenbench.sim.objects import base as objbase
    import hoigenbench.sim.objects.grasp_object as G
    for e, yaw in ((MUG, 30.0), (GLASS, 0.0), ({**REMOTE, "support": {"pose": "on_side", "quat": [0.7071068, 0.7071068, 0, 0]}}, 0.0)):
        a = math.radians(yaw) / 2
        ctx = objbase.BuildContext(table_top_z=0.74, pos=np.array([0.1, 0.2, 0.74]), quat=np.array([math.cos(a), 0, 0, math.sin(a)]))
        parts = objbase.build("grasp_object", e["name"], {"entry": e}, ctx)
        xml = f'<mujoco><worldbody><geom type="plane" size="1 1 0.1"/>{parts.worldbody}</worldbody></mujoco>'
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        b = m.body(e["name"]).id
        assert m.body_subtreemass[b] == pytest.approx(e["mass"], rel=1e-4)
        # lowest point on the table: the corners of the rotated parts, in world
        R = d.xmat[b].reshape(3, 3)
        P = np.vstack([api.part_corners(p) for p in e["parts"]])
        zmin = float((d.xpos[b] + P @ R.T)[:, 2].min())
        assert zmin == pytest.approx(0.74, abs=1e-6)
        c = parts.constants[e["name"]]
        assert c["kind"] == "grasp_object" and "parts" not in c and len(c["catalog_parts"]) == len(e["parts"])
        assert 'contype="0"' not in parts.worldbody and 'group="3"' not in parts.worldbody
    c = objbase.build("grasp_object", "g", {"entry": GLASS}, objbase.BuildContext(table_top_z=0.74, pos=np.zeros(3))).constants["g"]
    assert c["radius"] == pytest.approx(0.032) and c["height"] == pytest.approx(0.1)
    assert G.part_masses(MUG)[1] == pytest.approx(0.05) and sum(G.part_masses(MUG)) == pytest.approx(0.35)


def test_scene_registers_the_builder():
    # scene.py discovers every builder module; grasp_object must be registered through it
    from hoigenbench.sim import scene
    from hoigenbench.sim.objects import base as objbase
    scene._import_builders()
    assert "grasp_object" in objbase.REGISTRY and "grasp_object" not in scene.IMPORT_ERRORS


def test_legacy_adapter_choice():
    from hoigenbench.grasp.families import legacy
    assert legacy._mode(GLASS) == "wrap"
    assert legacy._mode(CAP) == "pinch"
    assert legacy._mode(REMOTE) == "slab"
    big = {**GLASS, "parts": [{"name": "b", "primitive": "box", "size": [0.2, 0.2, 0.2], "pos": [0, 0, 0.2]}]}
    assert legacy._mode(big) is None and legacy.applicable(big) == 0.0
    assert legacy.applicable(GLASS) == pytest.approx(0.3)
    assert api.check_family(legacy) == []
    v = api.family_version(legacy)
    assert v["family"] == "legacy" and len(v["sha"]) == 12


def test_protocol_plan_shape():
    from hoigenbench.grasp import protocol
    from hoigenbench.skills.executor import Plan
    gs = api.GraspSteps([_step("R_reach", "R"), _step("R_grasp", "R", after="R_reach"),
                         _step("R_hold", "R_hand", until=api.hold_until("o"), after="R_grasp")], "R_hold",
                        lambda after: [_step("R_release", "R", after=after)])
    steps = protocol.bench_steps(gs, "o", "R", None, {"xy": [0.1, 0.2], "yaw_deg": 0.0})
    names = [s.name for s in steps]
    assert names[:5] == ["bench_lift", "bench_hold", "bench_shake", "bench_turn", "bench_unturn"]
    assert names[-1] == "bench_home" and "bench_flag" in names and "R_release" in names
    by = {s.name: s for s in steps}
    assert by["bench_lift"].after == "R_grasp" and by["bench_flag"].lane == "bench"
    assert by["R_release"].after == "bench_flag" and by["bench_home"].after == "R_release"
    assert gs.meta["bench"]["place_steps"] == ["bench_place"] and gs.meta["bench"]["release_steps"] == ["R_release"]
    Plan(*gs.all_steps(), *steps)                                # unique names


class _FakeLog:
    """Just enough of hoigenbench.log.Log for metrics.compute: one object, the right hand, the table."""

    def __init__(self, T=600, hz=60.0):
        self.hz = hz
        self.t = np.arange(T) / hz
        self.T = T
        self.meta = {"link_names": ["RightHand", "RightHandIndex3", "LeftHand"], "entity_names":
                     ["RightHand", "RightHandIndex3", "LeftHand", "o", "table", "floor"], "object_names": ["o"]}
        self.arrays = {}
        self.p = np.tile([0.1, 0.2, 0.74], (T, 1)).astype(float)
        self.q = np.tile([1.0, 0, 0, 0], (T, 1))
        self.hand = np.zeros(T)
        self.sup = np.full(T, 2.0)

    def obj_pose(self, n):
        return self.p, self.q

    def link_pose(self, n):
        return self.p + [0, 0, 0.05], self.q

    def force(self, a, b=None):
        a = [a] if isinstance(a, str) else list(a)
        b = [b] if isinstance(b, str) else list(b or [])
        if "o" in b and any(x.startswith("RightHand") for x in a):
            return self.hand
        if "o" in a and "table" in b:
            return self.sup
        return np.zeros(self.T)

    def contact_records(self, a, b=None):
        return np.zeros(0, int)


def test_stage_metrics_on_synthetic_log():
    from hoigenbench.grasp import metrics as BM
    L = _FakeLog()
    t = L.t
    L.hand[(t >= 1.0) & (t < 8.0)] = 5.0
    up = (t >= 2.0) & (t < 6.5)
    L.p[up, 2] += 0.1
    L.sup[up] = 0.0
    steps = {"R_grasp": {"status": "done", "t_start": 0.5, "t_end": 1.5}, "bench_lift": {"status": "done", "t_start": 1.5, "t_end": 2.3},
             "bench_hold": {"status": "done", "t_start": 2.3, "t_end": 5.3}, "bench_shake": {"status": "done", "t_start": 5.3, "t_end": 5.8},
             "bench_unturn": {"status": "done", "t_start": 5.8, "t_end": 6.3}, "bench_place": {"status": "done", "t_start": 6.3, "t_end": 7.5},
             "R_release": {"status": "done", "t_start": 7.6, "t_end": 8.5}, "bench_home": {"status": "done", "t_start": 8.5, "t_end": 9.9}}
    m = BM.compute(L, steps, [], "o", "R", "R_grasp", ["bench_place"], ["R_release"], harness={}, mass_kg=0.2)
    assert m["stage_reached"] == "home" and m["stage_index"] == 8 and not m["dropped"]
    assert m["grip_load"]["median"] == pytest.approx(5.0 / (0.2 * 9.81), rel=1e-3)
    # a drop during the hold
    L2 = _FakeLog()
    L2.hand[(L2.t >= 1.0) & (L2.t < 3.0)] = 5.0
    up2 = (L2.t >= 2.0) & (L2.t < 3.0)
    L2.p[up2, 2] += 0.1
    L2.sup[up2] = 0.0
    st2 = {k: v for k, v in steps.items() if k in ("R_grasp", "bench_lift")}
    st2["bench_hold"] = {"status": "failed", "t_start": 2.3, "t_end": 4.0}
    m2 = BM.compute(L2, st2, [], "o", "R", "R_grasp", ["bench_place"], ["R_release"], harness={}, mass_kg=0.2)
    assert m2["stage_reached"] == "lifted" and m2["dropped"] and m2["t_drop"] == pytest.approx(3.0, abs=0.05)


def test_report_matrix():
    from hoigenbench.grasp import report
    trials = []
    for seed, ok in ((1, True), (2, False), (101, True)):
        trials.append({"object": "t_glass", "family": "legacy", "side": "R", "seed": seed, "split": api.split_of(seed),
                       "success": ok, "held": True, "stage_index": 7 if ok else 5,
                       "metrics": {"stages": {k: (ok or k in ("contact", "grasped", "lifted", "held_3s", "shaken"))
                                              for k in ("contact", "grasped", "lifted", "held_3s", "shaken", "placed",
                                                        "released", "home")}, "grip_load": {"median": 2.0}},
                       "audit": {"ok": True}, "run": {"error": None},
                       "fail": None if ok else {"step": "bench_place"}, "family_version": {"version": "1", "sha": "x"}})
    M = report.build_matrix(trials)
    c = M["cells"]["t_glass"]["legacy"]["R"]
    assert c["tuned"]["n"] == 2 and c["tuned"]["success"] == 1 and c["held_out"]["success"] == 1
    assert c["tuned"]["fail_steps"] == {"bench_place": 1}
    md = report.markdown(M)
    assert "t_glass" in md and "1/2" in md
    assert report.wilson(0, 4)[0] == 0.0 and report.wilson(4, 4)[1] == 1.0


def test_bench_object_item_builder_rule():
    from hoigenbench.grasp import bench
    item, pl, used = bench.object_item(GLASS, "R", 2)
    assert used == "catalog" and item["type"] == "grasp_object" and item["on_table"] == pl["xy"]
    rem = {**REMOTE, "builder": {"type": "remote", "params": {}}}
    assert bench.object_item(rem, "R", 0)[2] == "native"
    assert bench.object_item(rem, "R", 0, build="catalog")[2] == "catalog"
    cap = {**CAP, "builder": {"type": "threaded_bottle", "entity": "cap"}}
    assert bench.object_item(cap, "R", 0)[2] == "catalog"          # a part of another builder's object: primitives
    bot = {**GLASS, "name": "b", "builder": {"type": "threaded_bottle", "params": {"fill_count": 900}}}
    item, _, used = bench.object_item(bot, "L", 1)
    assert used == "native" and item["params"]["fill_as_mass"] is True
    task, pl, used = bench.bench_task(GLASS, "R", 1)
    sp = task.spec
    assert sp["assist"] is False and [o["name"] for o in sp["scene"]["objects"]] == ["t_glass"]
    assert sp["physics"]["noslip_iterations"] == 10 and sp["body"] == {"preset": "v3"}
    assert [f["name"] for f in sp["scene"]["furniture"]] == ["table", "chair"]
    assert bench.parse_seeds("1-3,101") == [1, 2, 3, 101] and len(bench.parse_seeds("held_out")) == 20


def test_select_rank_uses_applicable(monkeypatch):
    from types import SimpleNamespace
    from hoigenbench.grasp import select
    fams = {"a": SimpleNamespace(applicable=lambda o, i: 0.4), "b": SimpleNamespace(applicable=lambda o, i: 0.9),
            "c": SimpleNamespace(applicable=lambda o, i: 0.0), "legacy": SimpleNamespace(applicable=lambda o, i: 0.3),
            "broken": "ImportError: x"}
    monkeypatch.setattr(api, "available_families", lambda: fams)
    assert select.rank(GLASS) == [("b", 0.9), ("a", 0.4), ("legacy", 0.3)]
    assert select.choose(GLASS) == "b"
    row = select.coverage([GLASS])[0]
    assert row["chosen"] == "b" and row["catalog_family"] == "power" and row["agrees"] is False


def test_actuate_protocol_and_metrics():
    from types import SimpleNamespace
    from hoigenbench.grasp import metrics as BM
    from hoigenbench.grasp import protocol
    joint = {"type": "slide", "axis_world": [0, -1, 0], "pivot_world": [0, 0.3, 0.6], "range": [0.0, 0.3], "q_closed": 0.0}
    const = {"fixture": "drawer", "joint": joint}
    ctx = SimpleNamespace(info={"constants": {"objects": {"drawer": const}}}, blackboard={}, obs={"extra": {"drawer_q": 0.0}},
                          scene=SimpleNamespace(obj=lambda n: SimpleNamespace(pos=np.array([0.0, 0.3, 0.6]), R=np.eye(3))))
    assert protocol.q_open({}, const) == pytest.approx(0.10)                      # the rule: drawer +10 cm
    assert protocol.q_open({"actuate": {"q_open": 0.5}}, const) == pytest.approx(0.3)   # clipped to the range
    assert protocol.q_open({}, {"fixture": "lever", "joint": {**joint, "range": [-0.7, 0.0]}}) == pytest.approx(-0.7)
    g = protocol.actuated_pose(ctx, "drawer", 0.2)
    assert np.allclose(g.p, [0.0, 0.1, 0.6])
    const["joint"] = {**joint, "type": "hinge", "axis_world": [0, 0, 1], "pivot_world": [0.1, 0.3, 0.6]}
    g = protocol.actuated_pose(ctx, "drawer", math.pi / 2)
    assert np.allclose(g.p, [0.1, 0.2, 0.6], atol=1e-9)
    const["joint"] = joint
    gs = api.GraspSteps([_step("R_reach", "R"), _step("R_hold", "R_hand", until=api.hold_until("drawer"))], "R_hold",
                        lambda after: [_step("R_release", "R", after=after)])
    names = [s.name for s in protocol.actuate_steps(gs, {}, "drawer", "R", ctx)]
    assert names == ["bench_open", "bench_ahold", "bench_close", "bench_flag", "R_release", "bench_home"]
    assert gs.meta["bench"]["q_open"] == pytest.approx(0.1) and gs.meta["bench"]["close_steps"] == ["bench_close"]
    fx = {"name": "drawer_pull_bar", "kind": "fixture_part", "builder": {"type": "drawer", "params": {"w": 1},
          "params_left": {"w": 2}}, "support": {"spot": [0.12, 0.20]}}
    pl = api.placement(fx, "L", 3)
    assert pl["yaw_deg"] == 0.0 and abs(pl["dz"]) <= api.FIXTURE_DZ and abs(pl["dx"]) <= api.FIXTURE_DXY
    assert api.placement(GLASS, "R", 3)["xy"] == api.placement({**GLASS}, "R", 3)["xy"]
    L = _FakeLog()
    q = np.zeros(L.T)
    q[(L.t >= 2) & (L.t < 4)] = 0.095
    L.arrays["extra/o_q"] = q
    L.hand[(L.t >= 1) & (L.t < 5)] = 3.0
    steps = {"R_reach": {"status": "done", "t_end": 1.0}, "bench_open": {"status": "done", "t_start": 1.0, "t_end": 3.0},
             "bench_close": {"status": "done", "t_start": 3.5, "t_end": 4.5},
             "R_release": {"status": "done", "t_end": 6.0}, "bench_home": {"status": "done", "t_end": 8.0}}
    m = BM.compute_actuate(L, steps, "o", "R", "R_reach", ["R_release"], 0.1, 0.0, ["bench_open"], ["bench_close"])
    assert m["stage_reached"] == "home" and m["open_err"] == pytest.approx(0.005, abs=1e-6) and m["open_s"] == pytest.approx(2.0)
    del L.arrays["extra/o_q"]
    assert BM.compute_actuate(L, steps, "o", "R", "R_reach", ["R_release"], 0.1, 0.0, ["bench_open"],
                              ["bench_close"])["stage_reached"] == "grasped"


def test_report_files_and_merge(tmp_path):
    import json as _json
    from hoigenbench.grasp import report
    for run, fam, ok in (("a", "power", True), ("b", "legacy", False)):
        d = tmp_path / run / "t_glass" / fam / "R" / "seed101"
        d.mkdir(parents=True)
        (d / "trial.json").write_text(_json.dumps({"object": "t_glass", "family": fam, "side": "R", "seed": 101,
                                                   "split": "held_out", "success": ok, "held": ok, "stage_index": 7,
                                                   "metrics": {}, "run": {}, "library": {"sha": "abc"}}))
    rp = tmp_path / "a" / "replays" / "_runs" / "x"
    rp.mkdir(parents=True)
    (rp / "trial.json").write_text(_json.dumps({"object": "t_glass", "family": "power", "side": "R", "seed": 101}))
    M = report.write_report(tmp_path / "a", merge=[tmp_path / "b"])
    assert M["n_trials"] == 2 and M["runs"] == ["a", "b"] and M["library_shas"] == ["abc"]
    assert (tmp_path / "a" / "matrix.md").exists() and (tmp_path / "a" / "matrix.json").exists()
    assert M["cells"]["t_glass"]["power"]["R"]["held_out"]["success"] == 1


def test_bench_fixture_item():
    from hoigenbench.grasp import bench
    fx = {"name": "fx", "kind": "fixture_part", "mass": 0.05,
          "parts": [{"name": "bar", "primitive": "capsule", "size": [0.005, 0.06]}],
          "builder": {"type": "drawer", "params": {"handle_dz": 0.01}, "params_left": {"x": 1}},
          "support": {"pose": "mounted", "on": "fixture", "spot": [0.12, 0.20]}}
    item, pl, used = bench.object_item(fx, "L", 4)
    assert used == "native" and item["type"] == "drawer" and item["yaw_deg"] == 0.0
    assert item["on_table"][0] == pytest.approx(-0.12 - pl["dx"] * -1 if False else pl["xy"][0])
    assert item["params"]["x"] == 1 and item["params"]["handle_dz"] == pytest.approx(0.01 + pl["dz"])
    assert api.is_benchable(fx)


def test_variant_and_fingerprint():
    from hoigenbench.grasp import bench
    e = {**MUG, "mass_range": [0.2, 0.5], "builder": {"type": "cup"}}
    hi = bench.variant_entry(e, "mass_hi")
    assert hi["mass"] == 0.5 and "builder" not in hi and hi["parts"][1]["mass"] == pytest.approx(0.05 * 0.5 / 0.35)
    assert bench.variant_entry(e, None) is e
    with pytest.raises(ValueError):
        bench.variant_entry(GLASS, "mass_lo")                    # no mass_range
    fp = bench.library_fingerprint()
    assert len(fp["sha"]) == 12 and "hoigenbench/skills/grasp.py" in fp["files"] and bench.library_fingerprint() is fp


def test_thin_rod_rule():
    pen = {"name": "pen", "kind": "free", "mass": 0.0056, "support": {"pose": "flat"},
           "parts": [{"name": "barrel", "primitive": "cylinder", "size": [0.00415, 0.0735], "quat": [0.70711, 0, 0.70711, 0]}]}
    assert api.thin_rod(pen) and api.bench_physics(pen) == {"ccd_tolerance": 1e-10, "ccd_iterations": 200}
    assert not api.thin_rod(GLASS) and api.bench_physics(GLASS) == {}
    assert not api.thin_rod(MUG)                     # a 6 mm CAPSULE handle is not a cylinder (capsule-box is exact)
    from hoigenbench.grasp import bench
    task, _, _ = bench.bench_task(pen, "R", 1, physics=api.bench_physics(pen))
    assert task.spec["physics"]["ccd_tolerance"] == 1e-10 and task.spec["physics"]["noslip_iterations"] == 10


def test_outcome_needs_the_whole_chain():
    from hoigenbench.grasp.bench import outcome
    full = {k: True for k in ("contact", "grasped", "lifted", "held_3s", "shaken", "placed", "released", "home")}
    assert outcome({"stages": full}, "protocol", {"ok": True}, None) == (True, True)
    dropped = {**full, "shaken": False}                     # fell in the shake, landed at its start, "released"
    assert outcome({"stages": dropped}, "protocol", {"ok": True}, None) == (False, False)
    assert outcome({"stages": full}, "protocol", {"ok": False}, None) == (True, False)
    fx = {"contact": True, "grasped": True, "opened": True, "closed": True, "released": True, "home": False}
    assert outcome({"stages": fx}, "actuate", {"ok": True}, None) == (True, True)


def test_catalog_d_merge(tmp_path):
    main = tmp_path / "catalog.yaml"
    main.write_text("objects:\n  - {name: a, kind: deformable}\nrefs: {r1: {cite: x}}\n")
    dd = tmp_path / "catalog.d"
    dd.mkdir()
    (dd / "A1.yaml").write_text("objects:\n  - {name: b, kind: free, mass: 0.1, parts: [{name: p, primitive: sphere, "
                                "size: [0.02]}], support: {pose: upright, on: table}}\n  - {name: a, kind: free}\n"
                                "refs: {r1: {cite: y}, r2: {cite: z}}\n")
    (dd / "A2.yaml").write_text("objects: [{name: c, kind: deformable}]\n")
    d = api.load_catalog(main, catalog_d=dd)
    names = [o["name"] for o in d["objects"]]
    assert names == ["a", "b", "c"] and d["objects"][1]["_source"] == "catalog.d/A1.yaml"
    assert d["objects"][0].get("kind") == "deformable"                 # the first definition wins
    assert d["refs"]["r2"] == {"cite": "z"} and d["refs"]["r1"] == {"cite": "x"}
    assert len(d["catalog_d_conflicts"]) == 2
    assert api.load_catalog(main)["objects"][-1]["name"] == "a"        # an explicit path: no catalog.d unless given
    assert api.validate_entry(d["objects"][1]) == [] and d["objects"][1]["support"]["on"] == "table"
    assert "REJECTED" in d["catalog_d_conflicts"][0]["error"] and "catalog.yaml" in d["catalog_d_conflicts"][0]["error"]
    with pytest.raises(api.CatalogError):
        api.load_catalog(main, catalog_d=dd, strict=True)
