"""The TV remote and TV builders (hoigenbench/sim/objects/remote.py, tv.py) on the bench rig
(hoigenbench/validation/remote_button_rig.py): the dome's force-travel, one press = one command, the remote's weight
never presses it, the TV's pointing cone / line of sight / toggle, hook snapshots, and the no-glue audit of the task."""
import numpy as np
import pytest

from hoigenbench.sim.objects import remote as R
from hoigenbench.validation import remote_button_rig as RR


def test_dome_curve_and_constants():
    d = R.remote_dims({})
    assert R.dome_force(0.0, d) == pytest.approx(0.30)
    assert R.dome_force(d["S1"], d) == pytest.approx(1.80)
    assert R.dome_force(d["S2"], d) == pytest.approx(0.90)
    assert R.dome_force(d["travel"], d) == pytest.approx(2.50)
    assert (d["F1"] - d["F2"]) / d["F1"] == pytest.approx(0.5)            # snap ratio (N&H: 50 +- 10 %)
    v = R.hull_vertices(d)
    ext = v.max(0) - v.min(0)
    assert ext == pytest.approx([0.170, 0.047, 0.022], abs=1e-9)
    c = RR.Rig().c
    assert c["button"]["centre"] == pytest.approx([0.060, 0.0, 0.0235])
    assert c["ir"]["origin"] == pytest.approx([0.085, 0.0, 0.011]) and c["mass"] == pytest.approx(0.090)


def test_static_spring_equals_the_dome_curve():
    r = RR.check_curve(quick=True)
    assert r["static_max_err_N"] < 1e-9
    assert 1.3 <= r["peak_N"] <= 2.3 and r["closed_at_mm"] is not None


def test_presses_light_touch_vs_real_press():
    r = RR.check_force_presses(quick=True)
    by = {str(p["F_N"]): p for p in r["presses"]}
    assert by["1.0"]["closures"] == 0                      # a 1 N touch does not click it
    assert by["2.5"]["closures"] == 1 and by["7.0"]["closures"] == 1
    assert by["7 (step)"]["closures"] == 1                 # an impact rebound is not a second press (30 ms debounce)


def test_own_weight_never_presses():
    r = RR.check_weight()
    assert r["pass"], r["cases"]
    down = next(c for c in r["cases"] if c["case"] == "face down")
    assert down["button_table_force_N"] > 0.2               # the button does carry part of the weight face down


def test_tv_cone_line_of_sight_and_toggle():
    r = RR.check_tv(quick=True)
    assert r["pass"], [(c.get("off_deg", c.get("case")), c.get("tv_on")) for c in r["cases"]]
    three = next(c for c in r["cases"] if c.get("case") == "three presses")
    assert three["states"] == [True, False, True]
    blocked = next(c for c in r["cases"] if c.get("case") == "board blocks the line")
    assert not blocked["tv_on"] and not blocked["last"]["los"]


def test_hook_snapshot_round_trip():
    hand = np.array([0.15, 0.05, 0.92])
    tv_c = RR.TV.build_tv("tv", {"remote": "remote"}, RR.BuildContext(pos=np.array([0.0, 2.10, 0.0]))).constants["tv"]
    q = RR._aim(np.asarray(tv_c["receiver"]["point_world"]), hand)
    rig = RR.Rig(remote_pos=hand, remote_quat=q, fixed=True, probe="force", tv_pos=(0.0, 2.10, 0.0))
    rig.step(int(0.3 / 0.002), ctrl=3.0)
    rem, tv = rig.hooks
    assert tv.on and rem.presses == 1
    st_r, st_t = rem.get_state(rig.model, rig.data), tv.get_state(rig.model, rig.data)
    rem.set_state(rig.model, rig.data, {"det": {}, "presses": 0})
    tv.set_state(rig.model, rig.data, {"on": False, "toggles": 0})
    assert not tv.on and rig.model.mat_emission[rig.model.material("tv_screen_mat").id] == 0
    rem.set_state(rig.model, rig.data, st_r)
    tv.set_state(rig.model, rig.data, st_t)
    assert tv.on and rem.presses == 1 and rem.closed
    assert rig.model.mat_emission[rig.model.material("tv_screen_mat").id] > 0


def test_task_scene_audit_is_clean():
    """The real task scene: both hooks are object mechanisms, nothing else is flagged (no glue)."""
    from hoigenbench.sim.env import Env
    from hoigenbench.skills.audit import audit_run
    from hoigenbench.tasks import load_task
    env = Env(load_task("tv_remote"))
    obs = env.reset()
    rep = audit_run(env.model, env, env.info)
    assert rep["ok"], rep["violations"]
    assert {i["name"] for i in rep["items"] if i["kind"] == "hook"} == {"RemoteHook", "TVHook"}
    assert obs["extra"]["tv_on"] == 0.0 and obs["extra"]["remote_presses"] == 0.0
