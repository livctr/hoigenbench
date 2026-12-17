"""threaded_bottle `neck_version: 3` (off by default): neck v2's geometry with a thread catch that needs what a real cap
needs (evidence results/objects/bottle_v3/).

v2's free cap set down on the mouth screwed itself on with no hand (within 0.6-1.3 s): its
thread start was frictionless, its cap-neck pairs had friction 0.6 along one contact tangent and 0.005 along the other,
and the hook counted any CW drift. v3: isotropic friction on the cap-neck pairs, a load-proportional rest friction of
the rib on the thread start, and a CW turn counts toward the catch only while the rib is pressed on the thread start
(NECK_V3 catch_press_N) with the cap aligned. Checks: v1 / v2 unchanged; a resting cap neither spins nor catches; an
unpressed twist does not catch; a pressed twist catches without jamming (0.3-5 N); a held cap lowered while turning and
pressed catches; snapshots restore the new hook state. Rigs: hoigenbench/validation/adl_derisk_thread.py (scripted xfrc /
kinematic stand-ins for a hand).
"""
import json
import math

import numpy as np
import pytest

from hoigenbench.sim.objects import bottle as B
from hoigenbench.sim.objects._standalone import TABLE_Z, Standalone, build_parts

V3 = {"neck_version": 3, "smooth_walls": True}


def _parts(params):
    (p,) = build_parts([("threaded_bottle", "bottle", params, [0.0, 0.2, TABLE_Z], None)])
    return p


@pytest.fixture
def derisk_v3(monkeypatch):
    import hoigenbench.validation.adl_derisk_thread as A

    def make_sim(engaged, grippers=(), extra_world="", actuator=""):
        params = {**A.task_bottle_params(), "fill_as_mass": True, "engaged": bool(engaged), **V3}
        parts = build_parts([("threaded_bottle", "bottle", params, A.BOTTLE_XYZ, None)])
        return A.PadSim(parts, grippers=list(grippers), option=A.OPTION, extra_world=extra_world, actuator=actuator)
    monkeypatch.setattr(A, "make_sim", make_sim)
    return A


def _rest(A, off_mm, tilt_deg, secs):
    """A free cap released at rest 4 mm above the thread start at (offset, tilt) and left alone."""
    rig = A.Rig(A.make_sim(engaged=False))
    rig.write_cap(np.array([off_mm / 1000, 0, rig.h_free + 0.004]), A.tilt_quat(tilt_deg))
    rig.sim.mj.mj_forward(rig.m, rig.d)
    yaw = []
    for k in range(int(secs / rig.dt)):
        rig.sim.step(1)
        if k % 50 == 0:
            yaw.append(rig.state()["yaw_deg"])
    return rig, yaw


# ---- build -------------------------------------------------------------------------------------------------------

def test_v3_build():
    """v3 = v2's geometry; the cap-neck pairs get isotropic friction, the thread start stays a frictionless rib-only
    support; v2's pairs are left as they were (the 3-value pair friction: 0.6 / 0.005)."""
    p2, p3 = _parts({**V3, "neck_version": 2, "fill_count": 0, "engaged": False}), _parts({**V3, "fill_count": 0,
                                                                                         "engaged": False})
    assert p2.worldbody == p3.worldbody and p2.assets == p3.assets and p2.equality == p3.equality
    assert p3.constants["bottle"]["neck_version"] == 3
    d = B.bottle_dims(V3)
    assert d["v3"] == {k: float(v) for k, v in B.NECK_V3.items()} and d["v2"]["lip_segments"] == 24
    assert B.bottle_dims({**V3, "catch_press_N": 0.5})["v3"]["catch_press_N"] == 0.5
    for p, mu in ((p2, (0.6, 0.005)), (p3, (0.2, 0.2))):
        m = Standalone([p]).model
        pr = [(m.geom(m.pair_geom1[i]).name, int(m.pair_dim[i]), tuple(m.pair_friction[i][:2])) for i in range(m.npair)]
        assert all(x[1] == 3 and x[2] == pytest.approx(mu) for x in pr if x[0] == "bottle_neckproxy")
        assert all(x[1] == 1 for x in pr if x[0] == "bottle_threadproxy")
    with pytest.raises(ValueError):
        B.bottle_dims({"neck_version": 4})


# ---- the catch ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("off_mm,tilt_deg", [(0.0, 0.0), (2.0, 0.0), (3.0, 4.0), (3.5, 2.0)])
def test_v3_resting_cap_does_not_catch(derisk_v3, off_mm, tilt_deg):
    """Set down on the mouth and left alone for 3 s: it centres on the thread start and stays put (v2 at (2, 0) drifted
    CW at ~7.6 deg/s and caught at 1.08 s; at (3, 4) it caught at 2.44 s)."""
    rig, yaw = _rest(derisk_v3, off_mm, tilt_deg, 3.0)
    s = rig.state()
    assert not s["engaged"] and rig.hook.n_engage == 0
    assert s["offset_mm"] < 0.6 and abs(s["dh_mm"] + 0.3) < 0.1, s
    assert max(yaw) - min(yaw) < 0.2, yaw                    # no spin on the thread start
    assert rig.m.dof_frictionloss[rig.hook.spin_dof] > 0.0   # the rib bears on the thread start: rest friction on


@pytest.mark.parametrize("push", [0.0, 0.05])
def test_v3_unpressed_twist_does_not_catch(derisk_v3, push):
    """A CW twist of 45 deg with no press (or 0.05 N, below catch_press_N) does not bring the thread starts together
    (v2: caught at 8.1-8.2 deg)."""
    A = derisk_v3
    import hoigenbench.validation.bottle_v2 as BV
    rig = A.Rig(A.make_sim(engaged=False))
    A.set_down(rig, 0.0, 0.0)
    r = BV.press_twist(rig, push, deg=45.0)
    assert r["caught_deg"] is None and not rig.hook.engaged, r


@pytest.mark.parametrize("push", [0.3, 1.0, 2.0, 5.0])
def test_v3_press_while_turning_catches_no_jam(derisk_v3, push):
    """Pressed while turning CW: catches within 15 deg with the rib on the thread start, then follows the helix."""
    A = derisk_v3
    rig = A.Rig(A.make_sim(engaged=False))
    rig.sim.step(150)
    r = A.impedance_turn(rig, push_N=push, deg=40.0)
    assert r["caught_at_deg"] is not None and r["caught_at_deg"] < 15.0, r
    s = rig.state()
    assert s["engaged"] and abs(s["dh_mm"] - (1e3 * (rig.hook.h_seat - rig.h_free) + 1e3 * rig.hook.k * math.radians(s["phi_deg"]))) < 0.3, s
    assert rig.m.dof_frictionloss[rig.hook.spin_dof] == 0.0  # engaged: no rest friction on the welded cap


@pytest.mark.parametrize("off_mm,tilt_deg,push", [(3.0, 5.0, 1.0), (1.0, 5.0, 2.0), (2.0, 5.0, 1.0)])
def test_v3_held_cap_lowered_while_turning(derisk_v3, off_mm, tilt_deg, push):
    """The de-risk's A1.3 'feel for the thread' (held at 100 N/m laterally, lowered at 2 cm/s while turning CW, the
    push capped at `push`): catches and screws down."""
    r = derisk_v3.feel_for_thread(off_mm=off_mm, tilt_deg=tilt_deg, K_lat=100.0, push_N=push)
    assert r["caught"] is not None and r["end"]["engaged"], r["end"]
    assert r["end"]["dh_mm"] < -0.8, r["end"]


def test_v3_snapshot_restores_hook_state(derisk_v3):
    """get_state / set_state carry the rib-load filter, the last rib load and the rest friction: with MuJoCo's
    integration state restored too, the run continues bit for bit (as hoigenbench.sim.env's snapshots do)."""
    A = derisk_v3
    mj = None
    rig, _ = _rest(A, 1.0, 2.0, 0.6)
    mj = rig.sim.mj
    st = rig.hook.get_state(rig.m, rig.d)
    assert {"n_ax_f", "rib_load_last"} <= set(st) and st["spin_frictionloss"] > 0.0 and st["rib_load_last"] > 0.0
    st = json.loads(json.dumps(st))
    spec = mj.mjtState.mjSTATE_INTEGRATION
    x0 = np.zeros(mj.mj_stateSize(rig.m, spec))
    mj.mj_getState(rig.m, rig.d, x0, spec)
    rig.sim.step(100)
    a = rig.d.qpos.copy()
    rig.hook.set_state(rig.m, rig.d, {**st, "n_ax_f": 0.0, "rib_load_last": 0.0, "spin_frictionloss": 0.0})
    mj.mj_setState(rig.m, rig.d, x0, spec)
    rig.hook.set_state(rig.m, rig.d, st)
    mj.mj_forward(rig.m, rig.d)
    rig.sim.step(100)
    assert np.array_equal(a, rig.d.qpos)


# ---- thread_coast_stop (separate option, off by default) ----------------------------------------------------------

def _spin_engaged(params, w):
    """The engaged cap (static bottle, no hand) set spinning CCW at w rad/s mid-thread; thread angle 0.5 s later."""
    p = _parts({**params, "fill_count": 0})
    p.worldbody = p.worldbody.replace('<freejoint name="bottle_free"/>', "")
    sim = Standalone([p])
    m, d = sim.model, sim.data
    hook = sim.hooks[0]
    sim.step(100)
    phi0 = float(d.qpos[hook.qh])
    d.qvel[hook.vh], d.qvel[hook.vs] = w, hook.k * w
    sim.step(250)
    return math.degrees(float(d.qpos[hook.qh]) - phi0), sim, hook


@pytest.mark.parametrize("params", [{}, V3])
def test_thread_coast_stop(params):
    """A cap knocked to 33 rad/s with nothing touching it coasts tens of degrees on the hinge's armature (3e-4 kg m^2);
    with thread_coast_stop it stops within the step (a real cap's inertia, ~6.5e-7, stops in ~0.5 ms)."""
    off, _, _ = _spin_engaged(params, 33.0)
    on, sim, hook = _spin_engaged({**params, "thread_coast_stop": True}, 33.0)
    assert off > 30.0 and abs(on) < 1.0, (off, on)
    st = hook.get_state(sim.model, sim.data)
    assert st["driven"] is False


def test_thread_coast_stop_driven_cap_still_turns():
    """A driven cap (a wrench on the engaged colliders, as the object rigs apply) still unscrews with the option on."""
    from hoigenbench.sim.objects._standalone import CapTurner
    p = _parts({"fill_count": 0, "thread_coast_stop": True})
    p.worldbody = p.worldbody.replace('<freejoint name="bottle_free"/>', "")
    sim = Standalone([p])
    hook = sim.hooks[0]
    turned, _ = CapTurner(sim).stroke(+1, 60.0, timeout=1.5)
    assert math.degrees(float(sim.data.qpos[hook.qh])) > 40.0 and turned > 40.0
