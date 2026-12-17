"""Grasp bench additions: support friction on the bench, human-likeness timing metrics, family
labels split by code version, the go / no-go table, the smoke test and the fresh-seed confirm block.

Fast tests need no simulation; test_support_friction_scene_pairs_and_audit builds two bench scenes (~20 s)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from hoigenbench.grasp import api, bench, report

STAGES = ("contact", "grasped", "lifted", "held_3s", "shaken", "placed", "released", "home")


# ---- support friction ------------------------------------------------------------------------------------------------
def test_split_support_friction_defaults_and_overrides():
    phys, on, src = bench.split_support_friction({"ccd_tolerance": 1e-10})
    assert on is bench.SUPPORT_FRICTION is True and src == "default" and phys == {"ccd_tolerance": 1e-10}
    for v in (0, False, "0", "false", "off"):
        phys, on, src = bench.split_support_friction({"support_friction": v, "iterations": 50})
        assert on is False and src == "physics" and "support_friction" not in phys and phys == {"iterations": 50}
    assert bench.split_support_friction({"support_friction": 1})[1] is True
    assert bench.split_support_friction({"support_friction": 0}, support_friction=True)[1:] == (True, "argument")


def test_bench_task_switch_reaches_table_params_not_option():
    entry = api.catalog_object("soda_can_12oz")
    task, _, _ = bench.bench_task(entry, "R", 101)
    tab = [f for f in task.spec["scene"]["furniture"] if f["type"] == "table"][0]
    assert tab["params"]["support_friction"] is True
    assert "support_friction" not in task.spec["physics"]
    assert task.spec["bench_support_friction"] == {"on": True, "source": "default", "items": ["table"]}
    task0, _, _ = bench.bench_task(entry, "R", 101, physics={"support_friction": 0, "ccd_tolerance": 1e-10})
    tab0 = [f for f in task0.spec["scene"]["furniture"] if f["type"] == "table"][0]
    assert "support_friction" not in tab0["params"]                       # the old bench's table, byte for byte
    assert task0.spec["physics"] == {**bench.PHYSICS, "ccd_tolerance": 1e-10}
    assert tab0["params"] == bench.BENCH_SCENE["scene"]["furniture"][0]["params"]


def test_standing_counter_gets_the_switch():
    entry = api.catalog_object("soda_can_12oz")
    task, pl, _ = bench.bench_task(entry, "R", 101, stance="standing")
    fur = task.spec["scene"]["furniture"]
    assert len(fur) == 1 and fur[0]["params"]["support_friction"] is True       # SB's counter (a table-type item)
    assert task.spec["body"]["stance"] == "standing"
    assert task.spec["posture"]["provisional"] is False and task.spec["posture"]["feet_xy"] == [0.0, -0.30]
    assert pl["xy"][1] == pytest.approx(0.15 + pl["dy"])                       # SB's standing spot + the seed's offset


def test_support_friction_scene_pairs_and_audit(tmp_path):
    """The scene gets the object x table pairs with the sourced mu, the classified audit passes after env.reset()
    (at the bench's audit pose and on the reset data), and the off scene has none of them."""
    entry = api.catalog_object("soda_can_12oz")
    _, env, _, _ = bench.make_env(entry, "R", 101, tmp_path / "on")
    env.reset()
    rec = bench.support_friction_record(env)
    assert rec["scene_on"] is True and rec["n_pairs"] >= 1 and rec["pairs_audit_ok"] is True
    assert set(rec["materials"]) == {"aluminium"} and rec["materials"]["aluminium"]["mu"] == pytest.approx(0.25)
    a = bench._audit(env)
    assert a["ok"] is True and a["n_violations"] == 0, a
    from hoigenbench.skills.audit import audit_run
    rep = audit_run(env.model, env, env.info)                 # the reset data itself (no posed copy)
    assert rep["ok"], rep.get("violations")
    _, env0, _, _ = bench.make_env(entry, "R", 101, tmp_path / "off", physics={"support_friction": 0})
    env0.reset()
    rec0 = bench.support_friction_record(env0)
    assert rec0["scene_on"] is False and rec0["n_pairs"] == 0
    assert env0.model.npair == env.model.npair - rec["n_pairs"]
    assert bench._audit(env0)["ok"] is True


# ---- timing ----------------------------------------------------------------------------------------------------------
def _minjerk(t, t0, T, A):
    tau = np.clip((t - t0) / T, 0, 1)
    return A * (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5)


def test_timing_events_and_submovements():
    from hoigenbench.grasp import metrics as BM
    t = np.arange(0, 3, 1 / 60)
    hp = np.stack([_minjerk(t, 0.5, 1.0, 0.4), 0 * t, _minjerk(t, 2.0, 0.8, 0.1)], 1)
    F = np.where(t >= 1.5, 5.0, 0.0)
    Fs = np.where(t >= 2.05, 0.0, 3.0)
    steps = {"R_grasp": {"t_start": 1.2, "t_end": 1.9}, "bench_lift": {"t_start": 2.0, "t_end": 2.8}}
    out = BM.timing(t, hp, F, Fs, 1e3 * hp[:, 2], steps, "R_grasp")
    assert out["events"]["t_first_contact"] == pytest.approx(1.5, abs=0.02)
    assert 0.5 < out["events"]["t_onset"] < 0.65                         # 5 cm/s crossing of the min-jerk reach
    assert out["contact_to_lift_s"] == pytest.approx(0.63, abs=0.05)     # lift-off at 3 mm, no support
    assert out["approach_s"] == pytest.approx(0.93, abs=0.05)
    assert out["wrist_speed_contact_mps"] < 0.02
    assert out["approach_peak_mps"] == pytest.approx(1.875 * 0.4, rel=0.03)
    sub = out["submovements"]
    assert sub["reach"]["n_peaks"] == 1 and sub["lift"]["n_peaks"] == 1
    # minimum jerk cut by this segmentation: about -5.1 (reach) / -4.7 (lift): inside the one-sided band's top
    assert -5.4 < sub["reach"]["ldlj"] < -4.5 and -5.2 < sub["lift"]["ldlj"] < -4.4
    assert out["in_band"]["contact_to_lift_s"] is True and out["in_band"]["approach_s"] is True
    # a stop-go reach: two strokes -> two peaks and a lower LDLJ
    hp2 = hp.copy()
    hp2[:, 0] = _minjerk(t, 0.3, 0.5, 0.2) + _minjerk(t, 1.0, 0.5, 0.2)
    out2 = BM.timing(t, hp2, F, Fs, 1e3 * hp[:, 2], steps, "R_grasp")
    assert out2["submovements"]["reach"]["n_peaks"] == 2
    assert out2["submovements"]["reach"]["ldlj"] < sub["reach"]["ldlj"] - 1.0
    # no contact: nothing measured, nothing raised
    out3 = BM.timing(t, hp, 0 * F, Fs, 0 * t, steps, "R_grasp")
    assert out3["contact_to_lift_s"] is None and out3["approach_s"] is None


# ---- report: labels, go / no-go, smoke --------------------------------------------------------------------------------
def _trial(obj, fam, side, seed, ok, sha="aaa", hs=5.0, sf=None, purpose=None, mass=0.3, version="1"):
    stg = {k: (ok or k in ("contact", "grasped", "lifted", "held_3s", "shaken")) for k in STAGES}
    r = {"object": obj, "family": fam, "side": side, "seed": seed, "split": api.split_of(seed), "success": ok,
         "held": True, "stage_index": 7 if ok else 5, "mass_kg": mass, "purpose": purpose,
         "metrics": {"stages": stg, "grip_load": {"hold_static": hs, "rated": mass >= 0.1,
                                                  "in_human_band": 4.5 <= hs <= 6.2}},
         "audit": {"ok": True}, "run": {"error": None}, "family_version": {"version": version, "sha": sha}}
    if sf is not None:
        r["support_friction"] = {"requested": sf, "scene_on": sf}
    return r


def test_family_labels_never_pool_versions_or_conditions():
    tr = [_trial("can", "legacy", "R", s, True, sha="old111") for s in (101, 102)] + \
         [_trial("can", "legacy", "R", s, False, sha="new222") for s in (101, 102)] + \
         [_trial("cup", "legacy", "R", 101, True, sha="new222", sf=True)]
    M = report.build_matrix(tr)
    labs = M["family_labels"]
    assert set(labs) == {"legacy@old111+mu1", "legacy@new222+mu1", "legacy@new222+sf"}
    assert M["cells"]["can"]["legacy@old111+mu1"]["R"]["held_out"]["success"] == 2
    assert M["cells"]["can"]["legacy@new222+mu1"]["R"]["held_out"]["success"] == 0
    one = report.build_matrix([_trial("can", "legacy", "R", 101, True)])
    assert one["families"] == ["legacy"]                                  # one version: the plain name
    assert "Family labels" in report.markdown(M)


def test_gonogo_verdicts():
    tuned = [_trial("soda_can_12oz", "power", "R", s, s != 110, hs=5.0) for s in range(101, 111)]   # 9/10
    untuned = [_trial("mug_x", "power", "R", s, s <= 106, hs=8.0) for s in range(101, 111)]       # 6/10, grip high
    M = report.build_matrix(tuned + untuned)
    g = M["gonogo"]["power"]
    c = g["criteria"]
    assert c["tuned_on"]["k"] == 9 and c["tuned_on"]["verdict"].startswith("pass")
    assert c["untuned"]["k"] == 6 and c["untuned"]["verdict"].startswith("pass")
    assert c["grip_in_band"]["k"] == 10 and c["grip_in_band"]["n"] == 20 and c["grip_in_band"]["verdict"] == "fail"
    assert c["audit"]["verdict"] == "pass" and g["overall"] == "NO-GO"
    good = report.build_matrix([_trial("soda_can_12oz", "power", "R", s, True) for s in range(101, 111)])
    assert good["gonogo"]["power"]["overall"].startswith("GO")
    md = report.markdown(good)
    assert "Go / no-go" in md and "GO" in md


def test_smoke_trials_are_never_evidence(tmp_path):
    ev, sm = tmp_path / "ev", tmp_path / "sm"
    for d, purpose in ((ev, None), (sm, "smoke")):
        for s in (1, 2):
            p = d / "can" / "legacy" / "R" / f"seed{s}"
            p.mkdir(parents=True)
            (p / "trial.json").write_text(json.dumps(_trial("can", "legacy", "R", s, True, purpose=purpose)))
    with pytest.raises(ValueError):
        report.write_report(ev, merge=[sm])
    with pytest.raises(ValueError):
        report.write_report(sm, merge=[ev])
    M = report.write_report(sm)
    assert M["smoke"] is True and M["gonogo"] == {} and not (sm / "gonogo.json").exists()
    assert (sm / "matrix.md").read_text().count("SMOKE TEST - NOT go/no-go evidence") == 1
    # a smoke trial that sits inside an evidence run is dropped from its report
    p = ev / "can" / "legacy" / "R" / "seed3"
    p.mkdir(parents=True)
    (p / "trial.json").write_text(json.dumps(_trial("can", "legacy", "R", 3, False, purpose="smoke")))
    M2 = report.write_report(ev)
    assert M2["smoke_trials_dropped"] == 1 and M2["n_trials"] == 2


def test_smoke_sets_use_tuning_seeds_and_applicable_families():
    from hoigenbench.grasp import smoke
    for fam in smoke.SMOKE_SET:
        jobs = smoke.smoke_jobs(fam)
        assert len(jobs) == 12, (fam, len(jobs))
        assert all(api.split_of(j[3]) == "tuned" for j in jobs)
        mod = api.load_family(fam)
        for o in {j[0] for j in jobs}:
            e = api.catalog_object(o)
            it = "actuate" if e.get("kind") == "fixture_part" else "lift-hold-place"
            assert float(mod.applicable(e, it)) > 0, (fam, o)


def test_fresh_split_and_confirm_cells():
    assert api.split_of(121) == "fresh" and api.split_of(140) == "fresh" and api.split_of(141) == "other"
    from hoigenbench.grasp.__main__ import confirm_cells
    cur = api.family_version(api.load_family("power"))["sha"]            # only the CURRENT code is confirmed
    tr = [_trial("soda_can_12oz", "power", "R", s, s <= 108, sha=cur) for s in range(101, 111)] + \
         [_trial("mug_x", "power", "L", s, s <= 105, sha=cur) for s in range(101, 111)]
    M = report.build_matrix(tr)
    cells = confirm_cells(M)
    assert [(c["object"], c["side"]) for c in cells] == [("soda_can_12oz", "R")]   # 8/10 tuned-on passes; 5/10 not
    assert confirm_cells(report.build_matrix([{**r, "family_version": {"version": "0", "sha": "old"}} for r in tr])) == []
    tr += [_trial("soda_can_12oz", "power", "R", s, True, sha=cur) for s in (121, 122)]
    M = report.build_matrix(tr)
    assert M["cells"]["soda_can_12oz"]["power"]["R"]["fresh"]["n"] == 2
    g = M["gonogo"]["power"]                       # the gate on 101-120 only; the fresh block reported apart
    assert g["criteria"]["tuned_on"]["n"] == 10 and g["criteria"]["tuned_on"]["k"] == 8
    fc = g["fresh_confirm"]
    assert (fc["fresh"]["k"], fc["fresh"]["n"]) == (2, 2) and (fc["same_cells_held_out"]["k"], fc["same_cells_held_out"]["n"]) == (8, 10)


def test_guard_refuses_mixed_support_friction(tmp_path):
    from hoigenbench.grasp.__main__ import guard_conditions
    p = tmp_path / "run" / "can" / "legacy" / "R" / "seed1"
    p.mkdir(parents=True)
    (p / "trial.json").write_text(json.dumps(_trial("can", "legacy", "R", 1, True)))     # old trial: mu 1.0
    with pytest.raises(SystemExit):
        guard_conditions(tmp_path / "run", None, True)                 # default ON would mix
    guard_conditions(tmp_path / "run", {"support_friction": 0}, True)
    guard_conditions(tmp_path / "run", None, False)                     # not resuming: no check


def test_standing_rows_have_their_own_folders_and_label(tmp_path):
    """Standing rows share a run with seated rows: <object>+standing folders (no collision), label power+standing."""
    p = tmp_path / "run" / "soda_can_12oz+standing" / "power" / "R" / "seed101"
    p.mkdir(parents=True)
    rec = {**_trial("soda_can_12oz", "power", "R", 101, False), "posture": {"stance": "standing"}}
    (p / "trial.json").write_text(json.dumps(rec))
    got = bench.run_trials([("soda_can_12oz", "power", "R", 101)], "run", root=tmp_path, skip_done=True,
                           posture="standing", log=lambda *a: None)
    assert len(got) == 1 and got[0]["posture"]["stance"] == "standing"          # found, not re-run
    M = report.build_matrix([rec, _trial("soda_can_12oz", "power", "R", 101, True)])
    assert set(M["family_labels"]) == {"power+standing", "power+seated"}


# ---- grasp_object: the support lift in the object's FINAL attitude -----------------------------------------------------
def _object_on_table(entry, quat, z_top=0.74, seconds=2.0):
    """A minimal MuJoCo model: a table box (top at z_top) + the grasp_object built at (0, 0, z_top) with `quat`.
    Returns (lowest geom point at t = 0, body position at 0 and at the end, the z-axis tilt change in deg)."""
    import mujoco
    from hoigenbench.sim.objects.base import BuildContext
    from hoigenbench.sim.objects.grasp_object import build_grasp_object
    parts = build_grasp_object("obj", {"entry": entry}, BuildContext(table_top_z=z_top, table_polygon=None,
                                                                       pos=np.array([0.0, 0.0, z_top]),
                                                                       quat=np.asarray(quat, float), rng=None))
    xml = (f'<mujoco><option timestep="0.002"/><worldbody>'
           f'<geom name="top" type="box" pos="0 0 {z_top - 0.015}" size="0.4 0.4 0.015" condim="3" '
           f'friction="1 0.005 0.0001"/>{parts.worldbody}</worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    low = min(float(d.geom_xpos[g][2] - np.abs(d.geom_xmat[g].reshape(3, 3)) @ (
        m.geom_size[g] if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_BOX else
        np.array([m.geom_size[g][0], m.geom_size[g][0], m.geom_size[g][1]])) @ np.array([0, 0, 1.0]))
        for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bid)
    p0, z0 = d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3)[:, 2].copy()
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    tilt = float(np.degrees(np.arccos(np.clip(z0 @ d.xmat[bid].reshape(3, 3)[:, 2], -1, 1))))
    return low, p0, d.xpos[bid].copy(), tilt


def test_upside_down_glass_rests_on_the_support():
    glass = api.catalog_object("drinking_glass")
    low, p0, p1, tilt = _object_on_table(glass, [0.0, 1.0, 0.0, 0.0])          # 180 deg about x: upside down
    assert low == pytest.approx(0.74, abs=1e-6)                                  # the rim on the table, not sunk 80 mm
    assert p0[2] == pytest.approx(0.74 + 0.0802, abs=5e-4)                       # the base frame one glass height up
    assert np.linalg.norm(p1 - p0) < 2e-3 and tilt < 1.0                         # 2 s still on its rim
    # a pure yaw keeps the old lift exactly (every existing on_table scene unchanged)
    a = np.deg2rad(35.0) / 2
    low_y, p0_y, p1_y, tilt_y = _object_on_table(glass, [np.cos(a), 0.0, 0.0, np.sin(a)])
    assert low_y == pytest.approx(0.74, abs=1e-6) and p0_y[2] == pytest.approx(0.74, abs=1e-9)
    assert np.linalg.norm(p1_y - p0_y) < 2e-3 and tilt_y < 1.0


# ---- placed / released for a lying rod: the roll about its own axis is free ------------------------------------------
class _RodLog:
    """A lying rod (axis along body x, radius 4 mm, origin on its rest bottom) lifted, then placed back rolled 180 deg
    about its own axis (its origin then one diameter up)."""

    def __init__(self, T=600, hz=60.0):
        self.t = np.arange(T) / hz
        self.T = T
        self.meta = {"link_names": ["RightHand", "LeftHand"], "entity_names": ["RightHand", "LeftHand", "o", "table"],
                     "object_names": ["o"]}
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


def test_lying_rod_roll_is_not_an_attitude_change():
    from hoigenbench.grasp import metrics as BM
    L = _RodLog()
    t = L.t
    L.hand[(t >= 1.0) & (t < 7.6)] = 2.0
    up = (t >= 2.0) & (t < 6.5)
    L.p[up, 2] += 0.1
    L.sup[up] = 0.0
    rolled = t >= 6.5                                   # back on the table, rolled 180 deg about x: origin 8 mm up
    L.q[rolled] = [0.0, 1.0, 0.0, 0.0]
    L.p[rolled, 2] = 0.74 + 0.008
    steps = {"R_grasp": {"status": "done", "t_start": 0.5, "t_end": 1.5}, "bench_lift": {"status": "done", "t_start": 1.5, "t_end": 2.3},
             "bench_hold": {"status": "done", "t_start": 2.3, "t_end": 5.3}, "bench_shake": {"status": "done", "t_start": 5.3, "t_end": 5.8},
             "bench_unturn": {"status": "done", "t_start": 5.8, "t_end": 6.3}, "bench_place": {"status": "done", "t_start": 6.3, "t_end": 7.5},
             "R_release": {"status": "done", "t_start": 7.6, "t_end": 8.5}, "bench_home": {"status": "done", "t_start": 8.5, "t_end": 9.9}}
    args = (L, steps, [], "o", "R", "R_grasp", ["bench_place"], ["R_release"])
    old = BM.compute(*args, harness={}, mass_kg=0.006)
    assert old["placed_rule"] == "z_axis" and not old["stages"]["placed"]          # 180 deg "tilt" under the z-axis rule
    pen = api.catalog_object("ballpoint_pen")
    rod = api.lying_rod_axis(pen)
    assert rod is not None and abs(rod[0][0]) == pytest.approx(1.0)
    r_pen = float(pen["parts"][0]["size"][0])
    new = BM.compute(*args, harness={}, mass_kg=0.006, rod_axis=(rod[0], [0.0, 0.0, r_pen]))
    assert new["placed_rule"] == "lying_rod_axis" and new["stages"]["placed"] and new["stages"]["released"]
    assert new["stage_reached"] == "home"
    # the rule is only for nearly axisymmetric rods: not a mug, a knife, a toothbrush (head), a can standing up
    for name in ("mug_ceramic_11oz", "chefs_knife_8in", "toothbrush", "soda_can_12oz"):
        assert api.lying_rod_axis(api.catalog_object(name)) is None, name
