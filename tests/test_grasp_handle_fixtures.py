"""Handle-family test fixtures (hoigenbench/sim/objects/fixtures.py): geometry bookkeeping and the mechanisms' physics,
each fixture alone in a minimal model (a floor, the fixture's mount standing at the drink_water table height, its
hook), driven by a known external force on the handle (a TEST probe: xfrc_applied on the handle in this rig only,
never in a policy run). Fast: no body, no scene composer."""
from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from hoigenbench.sim.objects.base import BuildContext
from hoigenbench.sim.objects import fixtures as FX
from hoigenbench.sim.objects._geom import quat_to_mat

TABLE_Z = 0.74


def rig(kind: str, params: dict | None = None, pos=(0.1, 0.25), yaw_deg: float = 0.0):
    a = math.radians(yaw_deg) / 2
    ctx = BuildContext(table_top_z=TABLE_Z, pos=np.array([pos[0], pos[1], TABLE_Z]),
                       quat=np.array([math.cos(a), 0, 0, math.sin(a)]))
    parts = FX.__dict__[{"drawer": "build_drawer", "cabinet_door": "build_cabinet_door", "lever": "build_lever",
                         "knob": "build_knob"}[kind]]("fx", dict(params or {}), ctx)
    xml = f"""<mujoco><compiler angle="radian" autolimits="true"/>
      <option timestep="0.002" integrator="implicitfast" cone="elliptic" noslip_iterations="10"/>
      <worldbody><geom name="floor" type="plane" size="3 3 0.1"/>{parts.worldbody}</worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for h in parts.hooks:
        h.bind(m, d)
        h.reset(m, d)
    mujoco.mj_forward(m, d)
    return m, d, parts, parts.constants["fx"]


def run(m, d, parts, seconds: float, force_fn=None):
    """Step `seconds`; force_fn(t) -> (force world (3,), point world (3,)) applied on the handle body."""
    b = m.body("fx").id
    jq = m.jnt_qposadr[m.joint(parts.constants["fx"]["joint"]["name"]).id]
    qs = []
    for _ in range(int(round(seconds / m.opt.timestep))):
        for h in parts.hooks:
            h.before_step(m, d)
        d.xfrc_applied[:] = 0.0
        if force_fn is not None:
            F, p = force_fn(d.time)
            F = np.asarray(F, float)
            d.xfrc_applied[b, :3] = F
            d.xfrc_applied[b, 3:] = np.cross(np.asarray(p, float) - d.xipos[b], F)
        mujoco.mj_step(m, d)
        qs.append(float(d.qpos[jq]))
    return np.asarray(qs)


def grip_point(d, m, c):
    b = m.body("fx").id
    return d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(c["handle"]["centre_local"], float)


@pytest.mark.parametrize("kind", FX.FIXTURE_TYPES)
@pytest.mark.parametrize("yaw", [0.0, 25.0])
def test_handle_pose_matches_model(kind, yaw):
    m, d, parts, c = rig(kind, yaw_deg=yaw)
    b = m.body("fx").id
    ja = m.jnt_qposadr[m.joint(c["joint"]["name"]).id]
    for frac in (0.0, 0.3, 1.0):
        q = frac * c["joint"]["range"][1]
        d.qpos[ja] = q
        mujoco.mj_forward(m, d)
        p, R = FX.handle_pose_at(c, q)
        assert np.linalg.norm(d.xpos[b] - p) < 1e-6          # the XML carries 6 significant digits
        assert np.linalg.norm(d.xmat[b].reshape(3, 3) - R) < 1e-5
        on_axis = c["joint"]["type"] == "hinge" and np.linalg.norm(
            np.cross(np.asarray(c["handle_pose0"]["pos"]) - np.asarray(c["joint"]["pivot_world"]),
                     np.asarray(c["joint"]["axis_world"]))) < 1e-6           # a knob: its origin is on its axis
        assert on_axis or abs(FX.joint_q_from_pose(c, d.xpos[b]) - q) < 1e-4
    # the handle frame's z is the grasp axis, the mount's front normal points at the subject (-y at yaw 0)
    if yaw == 0.0:
        assert np.allclose(c["mount"]["front_normal_world"], [0, -1, 0])
    assert c["parts"] and all(isinstance(p, str) for p in c["parts"])


def test_drawer_friction_breakaway_and_stop():
    m, d, parts, c = rig("drawer")
    out = np.asarray(c["joint"]["axis_world"])
    F0 = c["joint"]["frictionloss"]                       # 6 N (jain2010 median breakaway)
    q = run(m, d, parts, 1.0, lambda t: (0.8 * F0 * out, grip_point(d, m, c)))
    assert abs(q[-1]) < 1e-3, "a pull below the slide friction must not open it"
    q = run(m, d, parts, 1.0, lambda t: (1.6 * F0 * out, grip_point(d, m, c)))
    assert q[-1] > 0.05, "a pull above the friction opens it"
    q = run(m, d, parts, 4.0, lambda t: (3.0 * F0 * out, grip_point(d, m, c)))
    assert abs(q[-1] - c["joint"]["range"][1]) < 0.005, "the end stop holds at full travel"
    # no spring: released, it stays where it is (friction)
    q = run(m, d, parts, 0.5)
    assert abs(q[-1] - q[0]) < 1e-3


def test_drawer_soft_close_pulls_in():
    m, d, parts, c = rig("drawer", {"soft_close": True})
    ja = m.jnt_qposadr[m.joint(c["joint"]["name"]).id]
    d.qpos[ja] = 0.03                                     # inside the 50 mm engagement
    mujoco.mj_forward(m, d)
    q = run(m, d, parts, 2.0)
    assert q[-1] < 0.002
    d.qpos[ja] = 0.12                                     # outside: stays
    d.qvel[:] = 0
    q = run(m, d, parts, 0.5)
    assert abs(q[-1] - 0.12) < 1e-3


def test_door_magnetic_catch():
    m, d, parts, c = rig("cabinet_door")
    rc = c["model"]["catch"]["r"]
    rh = c["handle"]["hinge_radius"]
    Fcatch = c["model"]["catch"]["F_rated"] * rc / rh     # the catch's hold-closed force at the handle
    n = np.asarray(c["mount"]["front_normal_world"])      # pulling straight out at the handle
    q = run(m, d, parts, 0.6, lambda t: (0.8 * Fcatch * n, grip_point(d, m, c)))
    assert q[-1] < math.radians(0.2), "below the catch force the door stays shut"
    q = run(m, d, parts, 0.6, lambda t: (1.3 * Fcatch * n, grip_point(d, m, c)))
    assert q[-1] > math.radians(5.0), "above it the catch lets go"
    # a door left 0.3 deg open is pulled shut by the catch; left 20 deg open it stays (hinge friction, no spring)
    ja = m.jnt_qposadr[m.joint(c["joint"]["name"]).id]
    d.qpos[ja], d.qvel[:] = math.radians(0.3), 0.0
    q = run(m, d, parts, 0.5)
    assert q[-1] < math.radians(0.05)
    d.qpos[ja], d.qvel[:] = math.radians(20.0), 0.0
    q = run(m, d, parts, 0.5)
    assert abs(q[-1] - math.radians(20.0)) < math.radians(0.5)


def test_door_catch_low_end_of_range():
    m, d, parts, c = rig("cabinet_door", {"catch_level": "low"})
    assert c["model"]["catch"]["level"] == "low"
    n = np.asarray(c["mount"]["front_normal_world"])
    q = run(m, d, parts, 0.6, lambda t: (1.5 * n, grip_point(d, m, c)))
    assert q[-1] < math.radians(0.2), "1.5 N at the handle does not open the low-end door"
    q = run(m, d, parts, 0.8, lambda t: (3.5 * n, grip_point(d, m, c)))
    assert q[-1] > math.radians(5.0), "3.5 N does (low end: ~2.5 N to start opening, Jain 2010 Fig. 7)"
    with pytest.raises(ValueError):
        rig("cabinet_door", {"catch_level": "medium"})


def test_lever_return_spring_and_stop():
    m, d, parts, c = rig("lever")
    j = c["joint"]
    ja = m.jnt_qposadr[m.joint(j["name"]).id]
    tau0 = c["params"]["return_preload_Nm"]
    tau1 = c["params"]["return_end_Nm"]
    b = m.body("fx").id
    piv = np.asarray(j["pivot_world"])

    def push_down(torque):
        def fn(t):
            p = grip_point(d, m, c)
            r = p - piv
            r = r - np.asarray(j["axis_world"]) * float(r @ np.asarray(j["axis_world"]))
            # force perpendicular to the lever, in the turning sense, giving `torque` about the spindle
            fdir = np.cross(np.asarray(j["axis_world"]), r)
            fdir /= np.linalg.norm(fdir)
            return fdir * torque / np.linalg.norm(r), p
        return fn
    q = run(m, d, parts, 0.5, push_down(0.6 * tau0))
    assert q[-1] < math.radians(0.5), "below the preload the lever does not move"
    q = run(m, d, parts, 1.0, push_down(1.5 * tau1 + j["frictionloss"]))
    assert abs(q[-1] - j["range"][1]) < math.radians(1.0), "enough torque takes it to its stop"
    q = run(m, d, parts, 1.0)
    assert q[-1] < math.radians(1.0), "released, the spring returns it"


def test_faucet_lever_holds_by_friction():
    m, d, parts, c = rig("lever", {"variant": "faucet"})
    ja = m.jnt_qposadr[m.joint(c["joint"]["name"]).id]
    d.qpos[ja] = math.radians(15.0)
    mujoco.mj_forward(m, d)
    q = run(m, d, parts, 1.0)
    assert abs(q[-1] - math.radians(15.0)) < math.radians(0.5)


def test_knob_detent_and_friction():
    m, d, parts, c = rig("knob")
    j = c["joint"]
    tau_run, tau_det = j["frictionloss"], c["model"]["detent"]["tau"]
    ax = np.asarray(j["axis_world"])
    b = m.body("fx").id

    def turn(torque):
        def fn(t):
            # a pure torque about the knob axis (two opposite forces on the skirt's rim would do the same)
            return np.zeros(3), d.xipos[b]
        return fn
    jq = m.jnt_qposadr[m.joint(j["name"]).id]

    def run_torque(torque, seconds):
        qs = []
        for _ in range(int(round(seconds / m.opt.timestep))):
            for h in parts.hooks:
                h.before_step(m, d)
            d.xfrc_applied[:] = 0.0
            d.xfrc_applied[b, 3:] = torque * ax
            mujoco.mj_step(m, d)
            qs.append(float(d.qpos[jq]))
        return np.asarray(qs)
    q = run_torque(tau_run + 0.6 * tau_det, 0.6)
    assert q[-1] < c["model"]["detent"]["width"] / 2, "the OFF detent holds a torque below friction + detent"
    q = run_torque(tau_run + 1.4 * tau_det, 1.0)
    assert q[-1] > math.radians(45.0), "above it the knob turns out of OFF"
    q = run_torque(0.0, 0.5)
    assert abs(q[-1] - q[0]) < math.radians(1.0), "friction holds it where it was left"
    q = run_torque(3.0, 2.0)
    assert abs(q[-1] - j["range"][1]) < math.radians(2.0), "the end stop"


def test_audit_classifies_fixture_mechanisms_as_allowed():
    from hoigenbench.skills.audit import audit_run
    for kind in FX.FIXTURE_TYPES:
        m, d, parts, c = rig(kind)
        rep = audit_run(m, env=None, info={"object_names": ["fx"], "constants": {"objects": {"fx": c}}})
        assert rep["ok"], (kind, rep["violations"])
