"""The hand moving (CONTRACT.md section 10.3), standalone: a floating hand whose wrist is welded to a mocap body, with
gravity, at the scene's solver settings (dt 2 ms, CG, elliptic cones, impratio 10, implicitfast).

1. Kapandji-style opposition with position targets only: the thumb's tip pad reaches the index, middle, ring and
   little fingertip pads (contact, or pad centres < 5 mm apart).
4. Free curl: DIP = 2/3 PIP without contact; with the middle (or proximal) phalanx blocked the distal joints keep
   closing.
5. Stability and cost: no jitter at rest, in a fist and with pads; time per step.
"""
import time

import numpy as np
import mujoco
import pytest

from hoigenbench.sim.hand import DIP_COEF, FREE_RATIO, HandSim, build_hand

# MuJoCo >= 4: the legacy c000 / hand-v2 cases below are retired (2026-11-15)
LEGACY_MJ4 = pytest.mark.skipif(int(mujoco.__version__.split('.')[0]) >= 4,
                                reason="legacy SOMA-X c000 / hand-v2 configuration (drink_water v1 era), retired by the MuJoCo 4.0.1 flip: marginal stick-slip on 4.0.1 (hold chatter, or a tripod jam force; passes on 3.14); the live SMPL-X preset-v3 body passes the same check on 4.0.1 (tests/test_flip_live_body.py). MuJoCo 4.0.1 flip (2026-11-15)")

D = np.deg2rad
FINGERS = ("index", "middle", "ring", "little")
SOMA = {"index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}

# Opposition poses (deg) from a static IK on this subject's hand (thumb pad onto each fingertip pad, pads facing
# within 60 deg, no interpenetration, fingers near a natural pinch). Thumb: cmc_flex, cmc_abd, cmc_opp, mcp, ip;
# finger: mcp_flex, pip_flex (dip follows at 2/3), mcp_abd, cmc_flex.
KAPANDJI = {
    "index": ((3.3, 9.6, 28.5, 26.1, -20.0), (58.1, 35.6, -15.0, None)),
    "middle": ((45.0, 25.9, 44.0, -7.9, -14.4), (90.0, 7.4, -15.0, None)),
    "ring": ((42.6, 32.4, 60.0, 33.1, -20.0), (90.0, 9.5, 15.0, 7.1)),
    "little": ((45.0, 31.8, 60.0, 60.0, -19.0), (95.0, 5.3, 25.0, 4.8)),
}
THUMB = ("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex")


def curl_of(pip_deg):
    return D(pip_deg) * (1 + DIP_COEF * FREE_RATIO)


def kapandji_targets(f):
    th, (mcp, pip, abd, cmc) = KAPANDJI[f]
    q = {f"R_thumb_{k}": D(v) for k, v in zip(THUMB, th)}
    q.update({f"R_{f}_mcp_flex": D(mcp), f"R_{f}_curl": curl_of(pip), f"R_{f}_mcp_abd": D(abd)})
    if cmc is not None:
        q[f"R_{f}_cmc_flex"] = D(cmc)
    return q


def thumb_finger_contact(sim, f):
    tb = {"RightHandThumb3", "RightHandThumb3_pad"}
    fb = {f"RightHand{SOMA[f]}4", f"RightHand{SOMA[f]}4_pad"}
    force = 0.0
    for b in tb:
        if b in [sim.model.body(i).name for i in range(sim.model.nbody)]:
            force += sum(v for k, v in sim.contact_forces(b).items() if k in fb)
    return force


@pytest.mark.parametrize("pads", [False, True])
def test_kapandji_opposition(pads):
    hp = build_hand("Right", pads=pads)
    out = {}
    for f in FINGERS:
        sim = HandSim([hp], wrist_pos={"Right": (0, 0, 0.3)}, pads=pads)
        q = kapandji_targets(f)
        # the thumb swings into opposition in front of the palm first, then the finger flexes onto it
        sim.ramp(0.5, {**{k: v for k, v in q.items() if "_thumb_" in k}, f"R_{f}_mcp_flex": 0.0, f"R_{f}_curl": 0.0})
        sim.ramp(0.6, q)
        sim.step(250)
        tp = next(a for a in hp.pad_anchors if a.body == "RightHandThumb3")
        fp = next(a for a in hp.pad_anchors if a.body == f"RightHand{SOMA[f]}4")
        dist = float(np.linalg.norm(sim.pad_world(tp)[0] - sim.pad_world(fp)[0]))
        force = thumb_finger_contact(sim, f)
        out[f] = (round(dist * 1000, 1), round(force, 2))
        assert force > 0.0 or dist < 0.005, (f, dist, force)
    print(f"pads={pads}: thumb pad -> fingertip pad (mm, contact N):", out)


def test_free_curl_ratio():
    hp = build_hand("Right", pads=False)
    sim = HandSim([hp], wrist_pos={"Right": (0, 0, 0.3)})
    q0 = {f"R_{f}_mcp_flex": 0.0 for f in FINGERS}
    rows = []
    for c in (0.5, 1.0, 1.5, 2.0):                          # free range: pip < 105 deg (curl < 2.32)
        sim.ramp(0.3, {**q0, **{f"R_{f}_curl": c for f in FINGERS}})
        sim.step(300)
        for f in FINGERS:
            pip, dip = sim.q(f"R_{f}_pip_flex"), sim.q(f"R_{f}_dip_flex")
            rows.append((c, f, np.degrees(pip), np.degrees(dip)))
            assert dip / pip == pytest.approx(FREE_RATIO, rel=0.05), (c, f, pip, dip)
            assert sim.tendon(f"R_{f}_curl") == pytest.approx(c, abs=0.06)     # PD + springs: small error
    print("free curl (target, finger, pip deg, dip deg):", [(c, f, round(p, 1), round(d, 1)) for c, f, p, d in rows[-4:]])


# the blocked-phalanx checks use index, middle and ring (the little finger's 16.5 mm middle phalanx rolls off a bar);
# the curl mechanism is the same in every finger
BLOCK_FINGERS = ("index", "middle", "ring")


def _bars(hp, seg: int, s: float, room_deg: float, stiff: bool = False) -> str:
    """A static capsule under segment `seg` (2 = proximal, 3 = middle phalanx) of every finger, `s` m from its
    joint, touching it after `room_deg` of flexion of that joint (wrist at the origin, world-aligned)."""
    import mujoco
    sim = HandSim([hp], wrist_pos={"Right": (0, 0, 0)}, gravity=False)
    m, d = sim.model, sim.data
    joint = {2: "mcp_flex", 3: "pip_flex"}[seg]
    out = []
    for f in BLOCK_FINGERS:
        d.qpos[:] = 0
        d.qpos[3] = 1
        d.qpos[sim.qadr[f"R_{f}_{joint}"]] = D(room_deg)
        mujoco.mj_kinematics(m, d)
        b = m.body(f"RightHand{SOMA[f]}{seg}").id
        g = m.geom(f"RightHand{SOMA[f]}{seg}_c0")
        R = d.xmat[b].reshape(3, 3)
        axis = R @ np.array([-1.0, 0, 0])                    # along the finger (distal) at rest: -x
        pal = R @ np.array(next(a for a in hp.pad_anchors if a.body == f"RightHand{SOMA[f]}4").normal)
        lat = np.cross(axis, pal)
        r_seg, r_bar = float(m.geom_size[g.id][0]), 0.004
        c = d.xpos[b] + s * axis + (r_seg + r_bar + 0.0003) * pal
        Rb = np.column_stack([axis, pal, lat])               # capsule z = lateral
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rb.ravel())
        out.append(f'<geom name="bar_{f}" type="capsule" size="{r_bar} 0.008" pos="{c[0]} {c[1]} {c[2]}" '
                   f'quat="{q[0]} {q[1]} {q[2]} {q[3]}" rgba="0.4 0.4 0.4 1" '
                   + ('solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"' if stiff else "") + '/>')
    return "".join(out)


def test_blocked_middle_phalanx_keeps_curling():
    """Middle phalanx blocked after ~15 deg of PIP flexion: the curl drive keeps closing the DIP far past its
    free-motion share (the finger wraps). Compared with the same curl target in free air."""
    hp = build_hand("Right", pads=False)
    res = {}
    for blocked in (False, True):
        sim = HandSim([hp], wrist_pos={"Right": (0, 0, 0)}, gravity=False,
                      extra_worldbody=_bars(hp, 3, 0.012, 15) if blocked else "")
        sim.reset_pose({**{f"R_{f}_mcp_flex": 0.0 for f in FINGERS}, **{f"R_{f}_curl": 0.0 for f in FINGERS}})
        sim.ramp(0.6, {f"R_{f}_curl": 1.6 for f in FINGERS})
        sim.step(200)
        res[blocked] = {f: (np.degrees(sim.q(f"R_{f}_pip_flex")), np.degrees(sim.q(f"R_{f}_dip_flex"))) for f in FINGERS}
        if blocked:
            for f in BLOCK_FINGERS:
                assert sim.contact_forces(f"RightHand{SOMA[f]}3").get("world", 0.0) > 0.1, f
    for f in BLOCK_FINGERS:
        (pf, df), (pb, db) = res[False][f], res[True][f]
        assert pb < 0.8 * pf and db > 1.3 * df, (f, res[False][f], res[True][f])
    print("curl 1.6, pip/dip deg free vs middle phalanx blocked:",
          {f: (tuple(np.round(res[False][f], 1)), tuple(np.round(res[True][f], 1))) for f in BLOCK_FINGERS})


def test_blocked_proximal_phalanx_keeps_curling():
    """Proximal phalanx blocked (the MCP stops at ~15 deg of a 60 deg target): PIP and DIP still close as in free
    motion (curl 1.2: free pip ~54, dip ~36 deg)."""
    hp = build_hand("Right", pads=False)
    res = {}
    for blocked in (False, True):
        sim = HandSim([hp], wrist_pos={"Right": (0, 0, 0)}, gravity=False,
                      extra_worldbody=_bars(hp, 2, 0.018, 15, stiff=True) if blocked else "")
        sim.reset_pose({**{f"R_{f}_mcp_flex": 0.0 for f in FINGERS}, **{f"R_{f}_curl": 0.0 for f in FINGERS}})
        sim.ramp(0.6, {**{f"R_{f}_mcp_flex": D(60) for f in FINGERS}, **{f"R_{f}_curl": 1.2 for f in FINGERS}})
        sim.step(250)
        res[blocked] = {f: tuple(np.degrees(sim.q(f"R_{f}_{j}_flex")) for j in ("mcp", "pip", "dip")) for f in FINGERS}
    for f in ("index", "middle"):                         # (the ring's proximal phalanx rolls off its bar)
        (mf, pf, df), (mb, pb, db) = res[False][f], res[True][f]
        assert mb < 30 and mf > 45, (f, mf, mb)
        # PIP and DIP close as in free motion (pip ~54, dip = 2/3 pip). Unblocked, the MCP flexes far enough for the
        # fingertip to reach the palm, which then holds the DIP: the blocked finger is the free-motion reference.
        assert pb > 45 and db == pytest.approx(FREE_RATIO * pb, rel=0.15), (f, res[False][f], res[True][f])
    print("curl 1.2, mcp/pip/dip deg free vs proximal phalanx blocked:",
          {f: (tuple(np.round(res[False][f], 1)), tuple(np.round(res[True][f], 1))) for f in BLOCK_FINGERS})


def _fist(hp):
    q = {"R_thumb_cmc_flex": D(30), "R_thumb_cmc_abd": D(10), "R_thumb_mcp_flex": D(40), "R_thumb_ip_flex": D(40)}
    for f in FINGERS:
        q[f"R_{f}_mcp_flex"] = D(90)
        q[f"R_{f}_curl"] = 2.82
    return q


@pytest.mark.parametrize("pads", [False, pytest.param(True, marks=LEGACY_MJ4)])
def test_stability_and_cost(pads):
    hp = build_hand("Right", pads=pads)
    sim = HandSim([hp], wrist_pos={"Right": (0, 0, 0.3)}, pads=pads)
    nv_hand = sim.model.nv - 6

    def measure(n=500):
        V, t0 = [], time.perf_counter()
        for _ in range(n):
            sim.step()
            V.append(sim.data.qvel[6:].copy())
        dt = (time.perf_counter() - t0) / n
        V = np.array(V)
        # jitter = velocity minus its 21-step (42 ms) moving average: oscillation, not slow creep
        k = np.ones(21) / 21
        hf = np.array([V[:, i] - np.convolve(V[:, i], k, mode="same") for i in range(V.shape[1])])[:, 10:-10]
        return dt, float(np.abs(V).max()), float(np.sqrt((hf ** 2).mean(1)).max())

    sim.step(1000)                                             # settle in the relaxed pose (light self-contacts)
    t_rest, v_rest, j_rest = measure()
    assert v_rest < 2e-3 and j_rest < 1e-4, (v_rest, j_rest)   # at rest: still, no jitter
    sim.ramp(0.8, _fist(hp))
    sim.step(500)
    t_fist, v_fist, j_fist = measure()
    ncon = sim.data.ncon
    assert j_fist < 2e-3, j_fist                               # a squeezed fist creeps but does not chatter
    assert np.isfinite(sim.data.qpos).all()
    print(f"pads={pads}: nv(hand)={nv_hand}; step {t_rest * 1e6:.0f} us relaxed (no contact), {t_fist * 1e6:.0f} us "
          f"in a fist ({ncon} contacts); max |qvel| {v_rest:.1e} / {v_fist:.1e} rad/s, jitter (rms) {j_rest:.1e} / "
          f"{j_fist:.1e} rad/s")
    assert t_fist < 1e-3


# drink_water's solver (tasks/drink_water/task.yaml `physics`: CG 300 iterations, noslip 10), which runs the hand with
# stiff joint limits (body.limits: stiff)
TASK_OPTION = ('timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" '
               'iterations="300" noslip_iterations="10"')


def _limit_excess_deg(sim):
    """(largest excess past a hand joint's range (deg), joint)."""
    m, d = sim.model, sim.data
    worst = (0.0, "")
    for j in range(m.njnt):
        n = m.joint(j).name
        if not m.jnt_limited[j] or not n.startswith("R_"):
            continue
        q, (lo, hi) = d.qpos[m.jnt_qposadr[j]], m.jnt_range[j]
        worst = max(worst, (float(np.degrees(max(lo - q, q - hi, 0.0))), n))
    return worst


@pytest.mark.parametrize("limits", ["soft", pytest.param("stiff", marks=LEGACY_MJ4)])
def test_fist_limits_with_task_solver(limits):
    """A full-effort fist with pads at drink_water's solver settings. Stiff limits keep every joint within 1 deg of
    its range (0.1-0.5 deg; soft ones let joints go ~4 deg past) and do not chatter. (Without the noslip pass, stiff limits
    chatter here: friction stick-slip at the pad contacts, jitter 0.02-0.05 rad/s; 2026-11-09.)"""
    hp = build_hand("Right", pads=True, limits=limits)
    sim = HandSim([hp], wrist_pos={"Right": (0, 0, 0.3)}, pads=True, option=TASK_OPTION)
    sim.step(1000)
    sim.ramp(0.8, _fist(hp))
    worst = (0.0, "")
    V = []
    for i in range(1000):
        sim.step()
        if i >= 500:
            V.append(sim.data.qvel[6:].copy())
        if i % 2 == 0:
            worst = max(worst, _limit_excess_deg(sim))
    V = np.array(V)
    k = np.ones(21) / 21
    jit = float(np.sqrt((np.array([V[:, i] - np.convolve(V[:, i], k, mode="same")
                                   for i in range(V.shape[1])])[:, 10:-10] ** 2).mean(1)).max())
    print(f"\nlimits={limits}: fist with pads, task solver: max excess {worst[0]:.2f} deg ({worst[1]}), "
          f"jitter (rms) {jit:.1e} rad/s")
    assert np.isfinite(sim.data.qpos).all() and jit < 2e-3
    if limits == "stiff":
        assert worst[0] < 1.0, worst
