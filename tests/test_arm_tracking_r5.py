"""Opt-in arm-tracking / keep-out options in kin.py and reach.py. Defaults must stay unchanged."""
from __future__ import annotations

import inspect

import numpy as np
import pytest


@pytest.fixture(scope="module")
def bench_kin(tmp_path_factory):
    from hoigenbench.grasp import bench
    from hoigenbench.skills.kin import Kin
    entry = bench.resolve_entry("drinking_glass")
    _, env, _, _ = bench.make_env(entry, "R", 101, tmp_path_factory.mktemp("rk"))
    kin = Kin(env.info)
    kin.sync(env.data.qpos.copy())
    return kin, env


def test_keepout_exclude_drops_pairs(bench_kin):
    from hoigenbench.skills.kin import KeepOut
    kin, _ = bench_kin
    p = np.asarray(kin.wrist("R").p, float)
    c = p + np.array([0.0, 0.0, 0.06])                         # a sphere 6 cm above the wrist
    ko = KeepOut("sphere", (c, 0.01), ("hand", "fingers"), 0.005, "probe_ball")
    c0 = kin.clearances("R", [ko])["probe_ball"]
    assert min(c0.values()) < 0.5
    near = KeepOut("sphere", (c, 0.01), ("hand", "fingers"), 0.005, "probe_ball", 3.0, ((c, 0.02),))
    c1 = kin.clearances("R", [near])["probe_ball"]
    assert min(c1.values()) == pytest.approx(1.0)              # every nearest point is on the exempt ball
    far = KeepOut("sphere", (c, 0.01), ("hand", "fingers"), 0.005, "probe_ball", 3.0, ((c + 1.0, 0.02),))
    assert kin.clearances("R", [far])["probe_ball"] == c0      # an exempt region elsewhere changes nothing


def test_keepout_default_unchanged():
    from hoigenbench.skills.kin import KeepOut
    k = KeepOut("halfspace", ((0, 0, 1), 0.0))
    assert k.exclude == () and k.weight == 3.0 and k.margin is None


def test_reach_target_keepout_default_off():
    from hoigenbench.skills.reach import Reach
    sig = inspect.signature(Reach.__init__)
    assert sig.parameters["target_keepout"].default is None
    r = Reach("R", goal=lambda c: None)
    assert r.target_keepout is None


class _Scene:
    def __init__(self, o):
        self.o = o

    def obj(self, name):
        return self.o


class _Ctx:
    def __init__(self, o):
        self.scene = _Scene(o)


def test_target_keepouts_shapes():
    from hoigenbench.skills.reach import TARGET_KEEPOUT, target_keepouts
    from hoigenbench.skills.scene import ObjectView
    yaw = np.radians(90.0)
    q = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    o = ObjectView(name="mug", kind="cylinder", mass=0.3, height=0.10,
                   profile=np.array([[0.0, 0.06], [0.10, 0.06]]), pos=np.array([0.1, 0.2, 0.74]), quat=q)
    ctx = _Ctx(o)
    spec = {**TARGET_KEEPOUT, "radius": 0.04, "exclude": [{"c": (0.05, 0.0, 0.05), "r": 0.03}]}
    (k,) = target_keepouts(ctx, "mug", spec)
    a, b, r = k.params
    assert np.allclose(a, o.pos) and np.allclose(b, o.pos + [0, 0, 0.10]) and r == pytest.approx(0.04)
    assert k.margin == pytest.approx(TARGET_KEEPOUT["margin"]) and k.links == ("hand", "fingers")
    (c, rad), = k.exclude
    assert np.allclose(c, o.pos + [0.0, 0.05, 0.05]) and rad == pytest.approx(0.03)   # object frame turned 90 deg
    (ka,) = target_keepouts(ctx, "mug", {**spec, "approach_links": ("fingers",)}, "approach")
    assert ka.links == ("fingers",) and ka.margin == pytest.approx(TARGET_KEEPOUT["approach_margin"])
    kb = target_keepouts(ctx, "mug", {**spec, "shapes": [{"kind": "sphere", "c": (0, 0, 0.05), "r": 0.05},
                                                         {"kind": "box", "c": (0, 0, 0.02), "h": (0.01, 0.02, 0.03)}]})
    assert [x.name for x in kb] == ["target_body_0", "target_body_1"] and kb[1].kind == "box"


def test_kin_continuity_pulls_toward_prediction(bench_kin):
    from hoigenbench.skills.kin import Pose, arm_joints
    kin, env = bench_kin
    kin.sync(env.data.qpos.copy())
    q0 = kin.get(arm_joints("R"))
    w = kin.wrist("R")
    goal = Pose(np.asarray(w.p) + np.array([0.0, 0.08, 0.08]), np.asarray(w.R))
    free = kin.reachable("R", goal, iters=8, restarts=False)
    held = kin.reachable("R", goal, iters=8, restarts=False, q_cont=q0, w_cont=1.0)
    d_free = sum(abs(free.targets[k] - q0[k]) for k in q0)
    d_held = sum(abs(held.targets[k] - q0[k]) for k in q0)
    assert d_held < 0.5 * d_free                                # a strong pull keeps the posture near the prediction
    same = kin.reachable("R", goal, iters=8, restarts=False, q_cont=q0, w_cont=0.0)
    assert same.targets == free.targets                         # w_cont 0 = the default solve exactly


def test_kin_continuation_flag_default(bench_kin):
    import inspect
    from hoigenbench.skills.kin import Kin
    assert inspect.signature(Kin.solve).parameters["continuation"].default is True


def test_reach_tracking_defaults_and_keys():
    from hoigenbench.skills.reach import ArmDriver, Reach, TRACK_KEYS
    assert Reach.FEASIBLE is None and Reach.TRACK == {}
    assert ArmDriver.ik_cont == 0.0 and ArmDriver.homing_aw is False
    r = Reach("R", goal=lambda c: None, track={"ik_cont": 0.003, "homing_aw": True})
    assert r.track_opts == {"ik_cont": 0.003, "homing_aw": True} and r.feasible is None
    assert set(r.track_opts) <= set(TRACK_KEYS)
    with pytest.raises(ValueError):
        Reach("R", goal=lambda c: None, track={"no_such_option": 1})
    old = Reach.FEASIBLE
    try:
        Reach.FEASIBLE = "check"
        assert Reach("R", goal=lambda c: None).feasible == "check"
        assert Reach("R", goal=lambda c: None, feasible=None).feasible is None
    finally:
        Reach.FEASIBLE = old


def test_track_scope_restore():
    from hoigenbench.skills.reach import ArmDriver, Reach
    assert Reach.TRACK_SCOPE == "persist"
    with pytest.raises(ValueError):
        Reach("R", goal=lambda c: None, track_scope="forever")
    d = ArmDriver("R")
    d._track_restore = {"grasp": {"homing_aw": False}, "reach": {"ik_cont": 0.0}}
    d.homing_aw, d.ik_cont = True, 0.003
    d.restore_track("grasp")
    assert d.homing_aw is False and d.ik_cont == 0.003 and d._track_restore == {"reach": {"ik_cont": 0.0}}
    d.restore_track("reach")
    assert d.ik_cont == 0.0 and d._track_restore is None
