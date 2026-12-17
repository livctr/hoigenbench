"""Body option impedance v4: human kp(s) and the
internal-model torque feed-forward, plus the grip floor sub-option. Off by default; preset v3 unchanged."""
import math

import mujoco
import numpy as np
import pytest

from hoigenbench.sim import body as B
from hoigenbench.sim import joint_dynamics as JD

SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}


def test_options_default_and_validation():
    o = B.body_options(B.resolve_body({"preset": "v3"}))
    assert o["impedance"] == "v3" and o["grip_floor"] == "0.05"
    with pytest.raises(ValueError):
        B.body_options({"impedance": "v5"})
    with pytest.raises(ValueError):          # v4 needs dynamics v3
        B.load_body(SMPLX, hand="v2", pads="on", options={"impedance": "v4"})


def test_tables():
    kp1, rlo, rhi = JD.k_v4("Arm", "shoulder_flex")
    assert kp1 == 30.0 and math.isclose(rlo * kp1, 10.8) and math.isclose(rhi * kp1, 112.0)
    assert JD.k_v4("Spine1", "flex") is None              # trunk keeps v3
    assert math.isclose(JD.finger_v4("R_index_mcp_flex")[0] * 6.0, 2.0)
    assert math.isclose(JD.finger_v4("R_index_curl")[0] * 4.0, 0.6)
    g = JD.gain_scale(np.array([0.2, 1.0, 1.5]), rlo, rhi) * kp1
    assert np.allclose(g, [10.8, 30.0, 112.0])


@pytest.fixture(scope="module")
def envs():
    from hoigenbench.sim.env import Env, no_water_overrides
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    out = {}
    for lab, extra in (("v3", {}), ("v4", {"impedance": "v4", "grip_floor": "0.02"})):
        ov = no_water_overrides(task, {"subject": dict(SMPLX), "body": {"preset": "v3", **extra}})
        out[lab] = Env(task, ov)
    return out


def test_preset_v3_untouched(envs):
    e = envs["v3"]
    names = {e.model.numeric(i).name for i in range(e.model.nnumeric)}
    assert "hgb_impedance" not in names and "hgb_grip_min" not in names
    assert not e.act.v4 and type(e.ff).__name__ == "FeedForward"
    assert e.info["grip_channels"]["min_effective"] == 0.05
    assert e.model.body_gravcomp.sum() > 20                  # links + hand + pads


def test_v4_model(envs):
    e = envs["v4"]
    m, sc = e.model, e.scene
    assert e.act.v4 and type(e.ff).__name__ == "FeedForwardV4"
    from hoigenbench.sim.servo import FeedForward, FeedForwardV4
    assert isinstance(FeedForward(m, e.act, 60.0), FeedForwardV4)      # any caller gets the v4 shaping
    e.act.set_channels(m)
    kp = dict(zip(sc.actuator_names, m.actuator_gainprm[:, 0]))
    assert math.isclose(kp["R_shoulder_abd"], 30.0) and math.isclose(kp["R_elbow_flex"], 20.0)
    assert math.isclose(kp["R_index_mcp_flex"], 2.0) and math.isclose(kp["Spine1_flex"], 800.0)
    hand_links = [b for b in range(m.nbody) if "Hand" in m.body(b).name and "pad" not in m.body(b).name]
    assert m.body_gravcomp[hand_links].sum() == 0 and m.body_gravcomp[m.body("RightArm").id] == 0
    assert e.info["grip_channels"]["min_effective"] == 0.02 and e.act.grip_min == 0.02
    e.act.set_channels(m, grip=np.zeros(10))
    i = sc.actuator_names.index("R_index_mcp_flex")
    assert math.isclose(e.act.hi_base[i], 0.02 * e.act.hi0[i])
    e.act.set_channels(m)


def test_v4_holds_and_tracks(envs):
    e = envs["v4"]
    obs = e.reset()
    q0 = obs["qpos"].copy()
    for _ in range(60):
        obs = e.step(e.targets)
    assert np.degrees(np.abs(obs["qpos"] - q0)).max() < 0.5        # gravity is carried by the internal model
    i = e.scene.actuator_names.index("R_shoulder_abd")
    j = e.scene.joint_names.index("R_shoulder_abd")
    u0 = e.targets.copy()
    errs = []
    for k in range(45):                                             # 20 deg minimum jerk in 0.5 s, then hold
        s = min(k / 30.0, 1.0)
        u = u0.copy()
        u[i] += math.radians(20) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
        obs = e.step(u)
        errs.append(u[i] - obs["qpos"][j])
    assert np.degrees(np.abs(errs)).max() < 2.0
    assert np.isfinite(e.act.tau_ff).all() and np.abs(e.act.tau_ff).max() > 0


def test_v4_snapshot_bit_identical(envs, tmp_path):
    e = envs["v4"]
    e.reset()
    i = e.scene.actuator_names.index("R_elbow_flex")
    u = e.targets.copy()
    for k in range(10):
        u[i] += 0.01
        obs = e.step(u)
    p = e.save_snapshot(tmp_path / "s.npz", obs)
    seq = []
    for k in range(10):
        u[i] += 0.01
        seq.append(e.step(u)["qpos"].copy())
    e.restore(p)
    u2 = e.targets.copy()
    for k in range(10):
        u2[i] += 0.01
        assert np.array_equal(e.step(u2)["qpos"], seq[k])


# ---- v4-fix (2026-11-13 night; from a Fable review) ---------------------------------------------------------------
def test_v4_reference_not_extrapolated(envs):
    """A one-tick change of the targets' velocity is fed forward once, as it is (no 2 a - a_prev doubling, no
    opposite-sign echo on the next tick), and the acceleration cap is A_CAP_V4's (a planned movement's), not A_CAP."""
    from hoigenbench.sim.body import STIFFNESS_GROUPS
    from hoigenbench.sim.servo import FeedForwardV4
    e = envs["v4"]
    e.reset()
    ff = FeedForwardV4(e.model, e.act, 60.0)
    i = e.scene.actuator_names.index("R_shoulder_abd")
    assert ff.acap[i] == JD.A_CAP_V4[STIFFNESS_GROUPS[e.act.group[i]]] == 100.0
    u = e.targets.copy()
    ff.reset(u)
    T = 1.0 / 60.0
    plans = []
    for k, vel in enumerate((0.5, 0.5, 0.5, 1.0, 1.0, 1.0)):          # 0.5 rad/s, then 1.0 rad/s from tick 3
        u = u.copy()
        u[i] += vel * T
        ff.command(u, e.data)
        plans.append((e.act.plan.v[i], e.act.plan.a[i]))
    v, a = np.array(plans).T
    assert np.allclose(v[1:], [0.5 + 0.25, 0.5, 1.0 + 0.25, 1.0, 1.0])               # v + a T / 2
    assert math.isclose(a[3], 0.5 / T) and abs(a[4]) < 1e-6 and abs(a[5]) < 1e-6    # once, as it is; no echo
    e.act.plan = None


def test_v4_glitch_is_not_a_burst(envs):
    """The review's kick A: a 3 rad/s target ramp reversed after 3 ticks (what a rate-clipped IK sends) at the
    shoulder: no saturated tick (as built: the feed-forward alone reached 60-140 N m)."""
    e = envs["v4"]
    e.reset()
    for _ in range(20):
        e.step(e.targets)
    m, d = e.model, e.data
    i = e.scene.actuator_names.index("R_shoulder_flex")
    u0 = e.targets.copy()
    T = 1.0 / 60.0
    seq = [3.0 * T * k for k in range(1, 4)] + [9.0 * T - 3.0 * T * k for k in range(1, 7)] + [-9.0 * T] * 10
    sat = 0
    for du in seq:
        u = u0.copy()
        u[i] += du
        e.step(u)
        fr = m.actuator_forcerange[i]
        sat += int(d.actuator_force[i] <= fr[0] + 1e-6 or d.actuator_force[i] >= fr[1] - 1e-6)
    assert sat == 0


def test_v4_plan_held_past_the_tick(envs):
    """Physics steps on the env's data without a new command hold the reference's end (the plan does not run away)."""
    from hoigenbench.sim.env import physics_step
    e = envs["v4"]
    e.reset()
    i = e.scene.actuator_names.index("R_shoulder_flex")
    u0 = e.targets.copy()
    for k in range(20):
        u = u0.copy()
        u[i] += math.radians(20) * min(k / 20, 1)
        e.step(u)
    c0, v = float(e.data.ctrl[i]), float(e.act.plan.v[i])
    assert v > 0.5
    physics_step(e.model, e.data, e.scene.root_dof, e.hooks, 250, None, e.act)     # 0.5 s, no command
    assert abs(float(e.data.ctrl[i]) - c0) <= abs(v) / 60.0 + 1e-9      # at most the tick's own travel (was 30 deg)


def test_effective_gains(envs):
    """info["kp_map"] + servo.effective_gains give the kp(s) / kv(s) the model applies (v3 and v4)."""
    from hoigenbench.sim.servo import effective_gains
    for lab in ("v3", "v4"):
        e = envs[lab]
        info, m = e.info, e.model
        for s in (0.2, 0.6, 1.0, 1.3, 1.5):
            st = np.full(6, s)
            kp, kv = effective_gains(info, st)
            e.act.set_channels(m, st)
            assert np.allclose(kp, m.actuator_gainprm[:, 0]) and np.allclose(kv, -m.actuator_biasprm[:, 2])
        e.act.set_channels(m)
    i = envs["v4"].scene.actuator_names.index("R_shoulder_abd")
    kp, _ = effective_gains(envs["v4"].info, np.full(6, 1.5))
    assert math.isclose(kp[i], 112.0)


def test_body_extra_refused(monkeypatch):
    from hoigenbench.sim.scene import refuse_body_extra
    monkeypatch.delenv("HGB_BODY_EXTRA", raising=False)
    refuse_body_extra()
    monkeypatch.setenv("HGB_BODY_EXTRA", "impedance=v4")
    with pytest.raises(RuntimeError):
        refuse_body_extra()
