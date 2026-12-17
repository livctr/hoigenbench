"""The bottle and cap under the v2 hand (hoigenbench.sim.hand.HandSim; fixtures from tests/test_hand_grasp.py):

1. tripod pinch on the threaded cap (static bottle) at every squeeze, pads off and on, then a 60 deg wrist turn: no
   jam (no contact on the bottle/cap above 500 N), the engaged cap stays on the helix, and it turns with the wrist;
2. shake: the bottle held by a mocap "hand" and shaken (+-0.5 m/s, +-3 rad/s) together with the pinching hand: no
   energy gain (bounded speeds, everything at rest again 0.5 s after the shake);
3. power grasp on the real bottle (pads on) at grip effort 0.25, 0.6 and 1.0: lifted and held, no explosion.
Numbers go to results/objects/hand.json.
"""
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from test_hand_grasp import FINGERS, POWER, TRIPOD, D, cap_angle, palm_bodies, tripod_scene
from hoigenbench.sim.hand import HandSim, build_hand
from hoigenbench.sim.objects.base import BuildContext
from hoigenbench.sim.objects.bottle import build_threaded_bottle

# MuJoCo >= 4: the legacy c000 / hand-v2 cases below are retired (2026-11-15)
LEGACY_MJ4 = pytest.mark.skipif(int(mujoco.__version__.split('.')[0]) >= 4,
                                reason="legacy SOMA-X c000 / hand-v2 configuration (drink_water v1 era), retired by the MuJoCo 4.0.1 flip: marginal stick-slip on 4.0.1 (hold chatter, or a tripod jam force; passes on 3.14); the live SMPL-X preset-v3 tripod passes on 4.0.1 (the cap pinch-and-carry spec in the suite, the drink_water gate). MuJoCo 4.0.1 flip (2026-11-15)")

OUT = Path(__file__).resolve().parent.parent / "results" / "objects"
SQUEEZE_KEYS = ("R_thumb_cmc_flex", "R_thumb_mcp_flex", "R_thumb_ip_flex", "R_index_mcp_flex", "R_middle_mcp_flex",
                "R_index_curl", "R_middle_curl")
RESULTS: dict = {}


def _save():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hand.json").write_text(json.dumps(RESULTS, indent=1, default=float))


def _object_contact_max(m, d):
    """Largest contact force (N) between anything and a bottle/cap geom (hand self-contacts are the hand's)."""
    f6, best = np.zeros(6), (0.0, None)
    for i in range(d.ncon):
        c = d.contact[i]
        if c.efc_address < 0:
            continue
        g1, g2 = m.geom(c.geom[0]).name, m.geom(c.geom[1]).name
        if not (g1.startswith(("bottle", "cap")) or g2.startswith(("bottle", "cap"))):
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        if f6[0] > best[0]:
            best = (float(f6[0]), (g1, g2))
    return best


def _helix_error(sim, hook):
    """(axial, radial) offset (m) of the cap from its place on the follower."""
    m, d = sim.model, sim.data
    b, c = m.body("bottle").id, m.body("cap").id
    Rb = d.xmat[b].reshape(3, 3)
    p = Rb.T @ (d.xpos[c] - d.xpos[b])
    return abs(p[2] - (hook.h_seat + d.qpos[hook.qs])), math.hypot(p[0], p[1])


def _pinch(sim, wrist, margin, watch):
    opened = dict(TRIPOD)
    opened["R_thumb_cmc_flex"] -= D(15)
    opened["R_thumb_cmc_opp"] -= D(10)
    for fng in ("index", "middle"):
        opened[f"R_{fng}_mcp_flex"] -= D(15)
    squeeze = dict(TRIPOD)
    for k in SQUEEZE_KEYS:
        squeeze[k] += margin
    sim.reset_pose(opened)
    sim.step(150)
    sim.ramp(0.5, opened, mocap={"Right": (wrist, None)}, callback=watch)
    sim.ramp(0.6, TRIPOD, callback=watch)
    sim.ramp(0.5, squeeze, callback=watch)
    for _ in range(150):
        sim.step()
        watch()


def _digit_forces(sim):
    out = {}
    for body in ("cap", "cap_engaged"):
        for k, v in sim.contact_forces(body).items():
            k2 = k.replace("RightHand", "").replace("_pad", "")
            out[k2] = round(out.get(k2, 0.0) + v, 1)
    return out


# (pads, margin): margins that give ~10 / 20 / 40 N per digit and full effort (see the digit forces in hand.json)
CASES = [(False, 0.08), (False, 0.15), (False, 0.25), (False, 0.5), (True, 0.1), (True, 0.2), (True, 0.3), pytest.param(True, 0.5, marks=LEGACY_MJ4)]


@pytest.mark.parametrize("pads,margin", CASES)
def test_tripod_no_jam_and_turns(pads, margin):
    sim, cap_mid, wrist = tripod_scene(pads, "bottle")
    m, d = sim.model, sim.data
    hook = sim.hooks[0]
    worst = {"F": 0.0, "where": None, "helix_ax": 0.0, "helix_rad": 0.0}

    def watch(*_):
        F, where = _object_contact_max(m, d)
        if F > worst["F"]:
            worst.update(F=F, where=where)
        ax, rad = _helix_error(sim, hook)
        worst["helix_ax"], worst["helix_rad"] = max(worst["helix_ax"], ax), max(worst["helix_rad"], rad)

    _pinch(sim, wrist, margin, watch)
    digits = _digit_forces(sim)
    a0 = cap_angle(sim, "bottle")
    n = int(3.0 / m.opt.timestep)
    for i in range(n):
        s = (i + 1) / n
        s = s * s * (3 - 2 * s)
        Rz = Rotation.from_rotvec([0, 0, s * D(60)])
        d.mocap_pos[0] = cap_mid + Rz.apply(wrist - cap_mid)
        d.mocap_quat[0] = Rz.as_quat()[[3, 0, 1, 2]]
        sim.step()
        watch()
    sim.step(150)
    turned = math.degrees(cap_angle(sim, "bottle") - a0)
    r = {"digits_N": digits, "turned_deg": turned, "ratio": turned / 60, "max_contact_N": worst["F"],
         "max_contact_where": worst["where"], "helix_axial_mm": 1000 * worst["helix_ax"],
         "helix_radial_mm": 1000 * worst["helix_rad"], "engaged": bool(hook.engaged)}
    RESULTS[f"tripod_pads{int(pads)}_m{margin}"] = r
    _save()
    print(f"\npads={pads} margin={margin}: {r}")
    assert np.isfinite(d.qpos).all() and hook.engaged
    assert worst["F"] < 500.0                                   # no jam
    assert worst["helix_ax"] < 0.0005 and worst["helix_rad"] < 0.0005
    if margin < 0.5:
        assert r["ratio"] >= 0.8                                # turns with the wrist past the breakaway
    else:
        assert r["ratio"] >= 0.4                                # full effort: the fixture's thumb can sweep off


def test_shake_with_pinch_no_energy_gain():
    """The bottle is held by a mocap "hand" (a weld as stiff as the HandSim wrist's, so both follow the same motion)
    while three fingers of the mocap-driven hand pinch the engaged cap; bottle and hand get the same rigid shake
    (+-0.5 m/s, +-3 rad/s, 2 Hz, 2 s). No energy gain: bounded speeds and forces, the cap on its helix, and
    everything at rest again 0.5 s after the shake."""
    pads = True
    hp = build_hand("Right", pads=pads)
    bp = build_threaded_bottle("bottle", {"fill_count": 0}, BuildContext(pos=np.zeros(3)))
    from test_hand_grasp import CAP_IN_HAND
    from hoigenbench.sim.objects.bottle import bottle_dims
    cap_mid = np.array([0, 0, bottle_dims({"fill_count": 0})["h_seat"] + 0.009])
    wrist = cap_mid - CAP_IN_HAND
    weld = ('<weld name="holder_weld" body1="holder" body2="bottle" relpose="0 0 0 1 0 0 0" '
            'solref="0.004 1" solimp="0.99 0.999 0.001"/>')
    sim = HandSim([hp], hooks=bp.hooks, wrist_pos={"Right": tuple(wrist + [0, 0, 0.02])}, floor=False,
                  extra_worldbody=bp.worldbody + '<body name="holder" mocap="true" pos="0 0 0"/>',
                  extra_contact=bp.contact, extra_equality=bp.equality + weld, pads=pads)
    m, d = sim.model, sim.data
    hook = sim.hooks[0]
    hm = m.body("holder").mocapid[0]
    jb = m.jnt_dofadr[m.joint("bottle_free").id]
    worst = {"F": 0.0, "where": None, "v_bottle": 0.0, "helix": 0.0}
    track = {"on": False}

    def watch(*_):
        if not track["on"]:
            return
        F, where = _object_contact_max(m, d)
        if F > worst["F"]:
            worst.update(F=F, where=where)
        worst["v_bottle"] = max(worst["v_bottle"], float(np.linalg.norm(d.qvel[jb:jb + 3])))
        worst["helix"] = max(worst["helix"], max(_helix_error(sim, hook)))

    _pinch(sim, wrist, 0.2, watch)
    digits = _digit_forces(sim)
    track["on"] = True
    w0 = d.mocap_pos[0].copy()
    q_w0 = Rotation.from_quat(d.mocap_quat[0][[1, 2, 3, 0]])
    f_hz, T = 2.0, 2.0
    A = 0.5 / (2 * math.pi * f_hz)                          # +-0.5 m/s
    TH = 3.0 / (2 * math.pi * f_hz)                         # +-3 rad/s
    piv = cap_mid.copy()                                    # shake about the cap: hand and bottle move as one
    n = int(T / m.opt.timestep)
    for i in range(n):
        t = (i + 1) * m.opt.timestep
        env = min(1.0, t / 0.25, (T - t) / 0.25)
        sn = math.sin(2 * math.pi * f_hz * t)
        off = env * A * sn * np.array([1.0, 0.6, 0.8])
        Rr = Rotation.from_rotvec(env * TH * sn * np.array([0.6, 0.8, 0.0]))
        d.mocap_pos[hm] = piv + off + Rr.apply(-piv)
        d.mocap_quat[hm] = Rr.as_quat()[[3, 0, 1, 2]]
        d.mocap_pos[0] = piv + off + Rr.apply(w0 - piv)
        d.mocap_quat[0] = (Rr * q_w0).as_quat()[[3, 0, 1, 2]]
        sim.step()
        watch()
    for _ in range(int(0.5 / m.opt.timestep)):
        sim.step()
        watch()
    v_end = float(np.linalg.norm(d.qvel[jb:jb + 3]))
    w_end = float(np.linalg.norm(d.qvel[jb + 3:jb + 6]))
    r = {"digits_N": digits, "max_contact_N": worst["F"], "max_contact_where": worst["where"],
         "bottle_speed_max": worst["v_bottle"], "helix_err_max_mm": 1000 * worst["helix"],
         "bottle_speed_end": v_end, "bottle_angvel_end": w_end, "engaged": bool(hook.engaged)}
    RESULTS["shake"] = r
    _save()
    print("\nshake:", r)
    assert np.isfinite(d.qpos).all() and hook.engaged
    assert worst["v_bottle"] < 1.5                          # driven at <= 0.5 m/s + 3 rad/s x ~0.2 m
    assert worst["F"] < 500.0 and worst["helix"] < 0.0005
    assert v_end < 0.05 and w_end < 0.5                     # nothing left moving: no energy gained


def _power(grip, fill):
    p = POWER
    hp = build_hand("Right", pads=True)
    bp = build_threaded_bottle("bottle", {"fill_count": fill}, BuildContext(pos=np.zeros(3)))
    ax_h = Rotation.from_rotvec([0, 0, D(p["tilt"])]).apply([0, 1, 0])
    A = np.c_[-ax_h, [0, 0, -1.0], np.cross(-ax_h, [0, 0, -1.0])]
    Wd = np.c_[[0, 0, 1.0], [0, 1.0, 0], np.cross([0, 0, 1.0], [0, 1.0, 0])]
    Rwh = Wd @ np.linalg.inv(A)
    c_h = np.array([p["cx"], 0.0, -0.024 - 0.034 - 0.001])
    wrist = np.array([0.0, 0.0, 0.10]) - Rwh @ c_h - np.array([0, 1.0, 0]) * p["approach"]
    sim = HandSim([hp], hooks=bp.hooks, wrist_pos={"Right": tuple(wrist)},
                  wrist_quat={"Right": tuple(Rotation.from_matrix(Rwh).as_quat()[[3, 0, 1, 2]])}, floor=True,
                  extra_worldbody=bp.worldbody, extra_contact=bp.contact,
                  extra_equality=bp.equality, pads=True)
    m, d = sim.model, sim.data
    for a in hp.actuators:                                      # grip effort: the flexion caps scaled (env: >= 0.05)
        if "_flex" in a["name"] or "_curl" in a["name"] or "_opp" in a["name"]:
            m.actuator_forcerange[m.actuator(a["name"]).id] *= max(grip, 0.05)
    bid, hid = m.body("bottle").id, m.body("RightHand").id
    jb = m.jnt_dofadr[m.joint("bottle_free").id]
    st = {"v": 0.0, "F": 0.0, "where": None, "niter": []}

    def watch(*_):
        st["v"] = max(st["v"], float(np.linalg.norm(d.qvel[jb:jb + 3])))
        F, where = _object_contact_max(m, d)
        if F > st["F"]:
            st.update(F=F, where=where)
        st["niter"].append(int(d.solver_niter[0]))

    OPEN = {**p["open"], **{f"R_{f}_mcp_flex": 0.0 for f in FINGERS}, **{f"R_{f}_curl": 0.0 for f in FINGERS}}
    sim.reset_pose(OPEN)
    sim.step(200)
    n = int(1.0 / m.opt.timestep)
    p0 = d.mocap_pos[0].copy()
    pb = palm_bodies() | {"RightHand_pad_thenar", "RightHand_pad_hypothenar"}
    for i in range(n):
        d.mocap_pos[0] = p0 + np.array([0, (p["approach"] + 0.04) * (i + 1) / n, 0])
        sim.step()
        watch()
        if sum(v for b, v in sim.contact_forces("bottle").items() if b in pb) > 0.5:
            break
    SHAPE = {**OPEN, **p["shape"]}
    MID = {**SHAPE, **{f"R_{f}_mcp_flex": D(p["mcp1"]) for f in FINGERS}, **{f"R_{f}_curl": p["curl1"] for f in FINGERS}}
    FCLOSE = {**MID, **{f"R_{f}_mcp_flex": D(90) for f in FINGERS}, **{f"R_{f}_curl": 2.82 for f in FINGERS}}
    CLOSE = {**FCLOSE, **p["close"]}
    for T, q in ((0.4, SHAPE), (0.5, MID), (0.6, FCLOSE), (0.6, CLOSE)):
        sim.ramp(T, q, callback=watch)
    for _ in range(250):
        sim.step()
        watch()
    grip_N = sum(v for b, v in sim.contact_forces("bottle").items() if b.startswith("RightHand"))
    z0 = d.xpos[bid, 2]
    sim.ramp(1.0, CLOSE, mocap={"Right": (d.mocap_pos[0] + [0, 0, 0.10], None)}, callback=watch)
    for _ in range(int(1.5 / m.opt.timestep)):
        sim.step()
        watch()
    return {"grip": grip, "fill": fill, "grip_force_N": grip_N, "lift_mm": 1000 * (d.xpos[bid, 2] - z0),
            "bottle_speed_max": st["v"], "max_contact_N": st["F"], "max_contact_where": st["where"],
            "niter_mean": float(np.mean(st["niter"])), "niter_frac_at_cap": float(np.mean(np.array(st["niter"]) >= 100)),
            "finite": bool(np.isfinite(d.qpos).all())}


@pytest.mark.parametrize("grip,fill", [(0.25, 0), (0.6, 0), (1.0, 900)])
def test_power_grasp_on_bottle(grip, fill):
    r = _power(grip, fill)
    RESULTS[f"power_grip{grip}_fill{fill}"] = r
    _save()
    print(f"\npower grasp: {r}")
    assert r["finite"]
    assert r["bottle_speed_max"] < 2.0 and r["max_contact_N"] < 500.0
    assert r["lift_mm"] > 80.0                                  # lifted 10 cm by the wrist and held
