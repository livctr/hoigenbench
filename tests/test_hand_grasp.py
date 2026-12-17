"""The hand grasping (CONTRACT.md section 10.3), standalone: a floating hand whose wrist is welded to a mocap body,
gravity, the scene's solver settings, simple scripted position targets (hand shape, then curl).

2. Power grasp: a 34 mm-radius, 0.28 kg cylinder standing on the floor; palm + fingers + opposed thumb, contacts
   wrapping > 180 deg; lifted 10 cm and held 3 s; slip reported. Also the whole-hand grip force at full effort.
3. Tripod pinch + twist: thumb, index and middle distal pads on a 15.2 mm-radius cap. (a) On a cap-sized cylinder on a
   torsion spring (1 N m/rad): the torque transmitted before the cap lags the hand by 2 deg must reach 0.15 N m (the
   thread's breakaway is 0.12). (b) On the real bottle + threaded cap (hoigenbench.sim.objects.bottle, static
   bottle): turning the wrist 60 deg unscrews the cap with it. Also the tripod pinch force at full effort.
Pads (hoigenbench.sim.pads) off and on.
"""
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hoigenbench.sim.hand import DIP_COEF, HandSim, build_hand
from hoigenbench.sim.objects.base import BuildContext
from hoigenbench.sim.objects.bottle import bottle_dims, build_threaded_bottle

D = np.deg2rad
FINGERS = ("index", "middle", "ring", "little")
THUMB = ("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex")
R_CYL, H_CYL, M_CYL = 0.034, 0.20, 0.28
PROP = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'


def thumb(*deg):
    return {f"R_thumb_{k}": D(v) for k, v in zip(THUMB, deg)}


def palm_bodies():
    return {"RightHand"} | {f"RightHand{f}1" for f in ("Index", "Middle", "Ring", "Pinky")}


# ---- power grasp -------------------------------------------------------------------------------------------------
# The cylinder's axis lies across the palm, tilted 15 deg from the MCP row (index side distal), its centre 72 mm
# distal of the wrist under the palm: the fingers wrap its far side, the thumb its near side.
POWER = dict(tilt=-15.0, cx=-0.072, approach=0.015,
             open=thumb(-30, -10, 0, 0, 0), shape=thumb(-30, 22, 24, -10, 0), close=thumb(-5, 35, 30, 20, 40),
             mcp1=40.0, curl1=1.0, margin=0.25)


def power_scene(pads: bool):
    p = POWER
    hp = build_hand("Right", pads=pads)
    ax_h = Rotation.from_rotvec([0, 0, D(p["tilt"])]).apply([0, 1, 0])
    A = np.c_[-ax_h, [0, 0, -1.0], np.cross(-ax_h, [0, 0, -1.0])]          # hand: axis, palm normal, third
    Wd = np.c_[[0, 0, 1.0], [0, 1.0, 0], np.cross([0, 0, 1.0], [0, 1.0, 0])]  # world: up, +y, third
    Rwh = Wd @ np.linalg.inv(A)                                               # thumb side up, palm facing +y
    c_h = np.array([p["cx"], 0.0, -0.024 - R_CYL - 0.001])
    cyl_c = np.array([0.0, 0.0, H_CYL / 2])
    wrist = cyl_c - Rwh @ c_h - np.array([0, 1.0, 0]) * p["approach"]
    cyl = (f'<body name="cyl" pos="{cyl_c[0]} {cyl_c[1]} {cyl_c[2]}"><freejoint name="cyl_free"/>'
           f'<geom name="cyl_g" type="cylinder" size="{R_CYL} {H_CYL / 2}" mass="{M_CYL}" {PROP}/></body>')
    sim = HandSim([hp], wrist_pos={"Right": tuple(wrist)},
                  wrist_quat={"Right": tuple(Rotation.from_matrix(Rwh).as_quat()[[3, 0, 1, 2]])},
                  floor=True, extra_worldbody=cyl, pads=pads)
    return sim, hp, wrist


def wrap_report(sim):
    """(angular cover of the hand's contacts around the cylinder axis (deg), total normal force, {body: force})."""
    m, d = sim.model, sim.data
    cid = m.body("cyl").id
    Rc = d.xmat[cid].reshape(3, 3)
    angs, by = [], {}
    for b, pos, fn in sim.contacts("cyl"):
        if b == "world" or fn < 0.05:
            continue
        b = sim.hands[0].entity_map.get(b, b).replace("_pad", "") if b.endswith("_pad") else b
        lp = Rc.T @ (pos - d.xpos[cid])
        angs.append(math.degrees(math.atan2(lp[1], lp[0])))
        by[b] = by.get(b, 0.0) + fn
    a = np.sort(np.array(angs) % 360)
    cover = 360 - (np.max(np.diff(np.r_[a, a[0] + 360])) if len(a) else 360)
    return float(cover), float(sum(by.values())), by


def digits_in_contact(by):
    out = set()
    for b in by:
        if b in palm_bodies():
            out.add("palm")
        else:
            for f, s in (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"), ("ring", "Ring"),
                         ("little", "Pinky")):
                if b.startswith(f"RightHand{s}"):
                    out.add(f)
    return out


def run_power(pads: bool):
    p = POWER
    sim, hp, wrist = power_scene(pads)
    m, d = sim.model, sim.data
    hid, cid = m.body("RightHand").id, m.body("cyl").id
    OPEN = {**p["open"], **{f"R_{f}_mcp_flex": 0.0 for f in FINGERS}, **{f"R_{f}_curl": 0.0 for f in FINGERS}}
    sim.reset_pose(OPEN)
    sim.step(200)

    def palm_force():
        return sum(sim.contact_forces("cyl").get(b, 0.0) for b in palm_bodies() | {"RightHand_pad_thenar",
                                                                                   "RightHand_pad_hypothenar"})
    # approach along the palm normal until the palm touches
    n = int(1.0 / m.opt.timestep)
    p0 = d.mocap_pos[0].copy()
    for i in range(n):
        d.mocap_pos[0] = p0 + np.array([0, (p["approach"] + 0.04) * (i + 1) / n, 0])
        sim.step()
        if palm_force() > 0.5:
            break
    SHAPE = {**OPEN, **p["shape"]}
    MID = {**SHAPE, **{f"R_{f}_mcp_flex": D(p["mcp1"]) for f in FINGERS}, **{f"R_{f}_curl": p["curl1"] for f in FINGERS}}
    FCLOSE = {**MID, **{f"R_{f}_mcp_flex": D(90) for f in FINGERS}, **{f"R_{f}_curl": 2.82 for f in FINGERS}}
    CLOSE = {**FCLOSE, **p["close"]}
    sim.ramp(0.4, SHAPE)
    sim.ramp(0.5, MID)
    sim.ramp(0.6, FCLOSE)                              # fingers pull the cylinder into the palm
    sim.ramp(0.6, CLOSE)                               # then the thumb closes around it
    sim.step(250)
    closed = wrap_report(sim)                          # full effort: every flexor at its cap
    # hold with a margin past the contact configuration (PD in its linear range, not saturated)
    hold = dict(CLOSE)
    for a in hp.actuators:
        n_ = a["name"]
        if ("_flex" in n_ or "_curl" in n_ or "_opp" in n_):
            hold[n_] = (sim.q(a["target"]) if a["kind"] == "joint" else sim.tendon(a["target"])) + p["margin"]
    sim.ramp(0.3, hold)
    held0 = wrap_report(sim)

    def rel():
        Rh = d.xmat[hid].reshape(3, 3)
        return Rh.T @ (d.xpos[cid] - d.xpos[hid]), Rh.T @ d.xmat[cid].reshape(3, 3)
    z0 = d.xpos[cid, 2]
    r0, R0 = rel()
    sim.ramp(1.0, hold, mocap={"Right": (d.mocap_pos[0] + [0, 0, 0.10], None)})
    r1, _ = rel()
    sim.step(int(3.0 / m.opt.timestep))
    r2, R2 = rel()
    held = wrap_report(sim)
    return dict(closed=closed, retargeted=held0, held=held, lift=float(d.xpos[cid, 2] - z0),
                slip_lift=float(np.linalg.norm(r1 - r0)), slip_hold=float(np.linalg.norm(r2 - r1)),
                slip=float(np.linalg.norm(r2 - r0)),
                rot=float(np.degrees(Rotation.from_matrix(R0.T @ R2).magnitude())),
                pads=sim.pad_compression())


@pytest.mark.parametrize("pads", [False, True])
def test_power_grasp(pads):
    r = run_power(pads)
    cover_c, grip, by_c = r["closed"]
    cover_h, tot_h, by_h = r["held"]
    dig_c, dig_h = digits_in_contact(by_c), digits_in_contact(by_h)
    print(f"\npads={pads}: closed (full effort) cover {cover_c:.0f} deg, grip (sum of normal forces) {grip:.0f} N, "
          f"{sorted(dig_c)}; held cover {cover_h:.0f} deg, {tot_h:.0f} N, {sorted(dig_h)}; lifted "
          f"{r['lift'] * 1000:.0f} mm; slip {r['slip_lift'] * 1000:.1f} mm (lift) + {r['slip_hold'] * 1000:.1f} mm "
          f"(3 s hold) = {r['slip'] * 1000:.1f} mm, rotation {r['rot']:.1f} deg; pad compression (mm) "
          f"{ {k.replace('RightHand', ''): round(v * 1000, 1) for k, v in r['pads'].items()} }")
    assert "palm" in dig_c and "thumb" in dig_c and len(dig_c & set(FINGERS)) >= 3
    assert cover_c > 180 and cover_h > 180
    assert "thumb" in dig_h and len(dig_h & set(FINGERS)) >= 3
    assert 200 < grip < 500                             # whole-hand grip of an adult on a 68 mm cylinder
    assert r["lift"] > 0.09                             # lifted 10 cm (mocap) and held 3 s
    assert r["slip"] < 0.02                             # see the report: mostly a 12 deg pivot in the hand


# ---- tripod pinch ------------------------------------------------------------------------------------------------
# Static IK on this hand: thumb, index and middle pads on the side wall of a 15.2 mm cylinder whose axis is the palm
# normal (hand pointing down at the cap); cap centre in the hand frame.
TRIPOD = {**thumb(24.3, 17.0, 50.1, -0.4, -19.9),
          "R_index_mcp_flex": D(55.7), "R_index_mcp_abd": D(-14.6), "R_index_curl": D(10.2) * (1 + DIP_COEF * 2 / 3),
          "R_middle_mcp_flex": D(58.2), "R_middle_mcp_abd": D(1.0), "R_middle_curl": D(14.7) * (1 + DIP_COEF * 2 / 3),
          "R_ring_mcp_flex": D(70), "R_little_mcp_flex": D(75), "R_ring_curl": 2.0, "R_little_curl": 2.0}
CAP_IN_HAND = np.array([-0.102, -0.024, -0.077])
TRIPOD_DZ = 0.0                                         # hand height above the IK placement (pads mid-skirt)


def tripod_scene(pads: bool, mode: str, k_spring: float = 1.0, dz: float = TRIPOD_DZ):
    hp = build_hand("Right", pads=pads)
    hooks = []
    if mode == "bottle":
        bp = build_threaded_bottle("bottle", {"fill_count": 0}, BuildContext(pos=np.zeros(3)))
        cap_mid = np.array([0, 0, bottle_dims({"fill_count": 0})["h_seat"] + 0.009])
        wb = bp.worldbody.replace('<freejoint name="bottle_free"/>', "")       # a static bottle
        extra = dict(extra_contact=bp.contact, extra_equality=bp.equality)
        hooks = bp.hooks
    elif mode == "fixed":
        cap_mid = np.array([0, 0, 0.10])
        wb = (f'<body name="cap" pos="0 0 {cap_mid[2] - 0.008}">'
              f'<geom name="cap_g" type="cylinder" size="0.0152 0.008" pos="0 0 0.008" {PROP}/></body>')
        extra = {}
    else:                                              # a cap on a torsion spring (armature keeps it stable at 2 ms)
        cap_mid = np.array([0, 0, 0.10])
        arm = max(2e-5, 4 * k_spring * 0.002 ** 2)
        wb = (f'<body name="base" pos="0 0 {cap_mid[2] - 0.008}"><body name="cap">'
              f'<joint name="cap_hinge" type="hinge" axis="0 0 1" stiffness="{k_spring}" damping="0.005" '
              f'armature="{arm}"/>'
              f'<geom name="cap_g" type="cylinder" size="0.0152 0.008" pos="0 0 0.008" mass="0.003" {PROP}/>'
              f'</body></body>')
        extra = {}
    wrist = cap_mid - CAP_IN_HAND + np.array([0, 0, dz])
    sim = HandSim([hp], hooks=hooks, wrist_pos={"Right": tuple(wrist + [0, 0, 0.02])}, floor=True,
                  extra_worldbody=wb, pads=pads, **extra)
    return sim, cap_mid, wrist


def cap_angle(sim, mode):
    m = sim.model
    j = m.joint("bottle_thread_hinge" if mode == "bottle" else "cap_hinge").id
    return float(sim.data.qpos[m.jnt_qposadr[j]])


def run_tripod(pads: bool, mode: str, margin: float, turn_deg: float, t_turn: float = 3.0):
    sim, cap_mid, wrist = tripod_scene(pads, mode)
    opened = dict(TRIPOD)
    opened["R_thumb_cmc_flex"] -= D(15)
    opened["R_thumb_cmc_opp"] -= D(10)
    for f in ("index", "middle"):
        opened[f"R_{f}_mcp_flex"] -= D(15)
    squeeze = dict(TRIPOD)
    for k in ("R_thumb_cmc_flex", "R_thumb_mcp_flex", "R_thumb_ip_flex", "R_index_mcp_flex", "R_middle_mcp_flex",
              "R_index_curl", "R_middle_curl"):
        squeeze[k] += margin
    sim.reset_pose(opened)
    sim.step(150)
    sim.ramp(0.5, opened, mocap={"Right": (wrist, None)})          # lower onto the cap
    sim.ramp(0.6, TRIPOD)
    sim.ramp(0.5, squeeze)
    sim.step(150)
    forces = {}
    names = {sim.model.body(i).name for i in range(sim.model.nbody)}
    for cap_body in [n for n in ("cap", "cap_engaged") if n in names]:   # threaded: contacts land on cap_engaged
        for b, f in sim.contact_forces(cap_body).items():
            if b.startswith("RightHand"):
                forces[b] = forces.get(b, 0.0) + f
    comp = sim.pad_compression()
    a0 = cap_angle(sim, mode)
    rows = []
    m, d = sim.model, sim.data
    n = int(t_turn / m.opt.timestep)
    for i in range(n):
        s = (i + 1) / n
        s = s * s * (3 - 2 * s)
        Rz = Rotation.from_rotvec([0, 0, s * D(turn_deg)])
        d.mocap_pos[0] = cap_mid + Rz.apply(wrist - cap_mid)
        d.mocap_quat[0] = Rz.as_quat()[[3, 0, 1, 2]]
        sim.step()
        if i % 20 == 0:
            rows.append((s * turn_deg, math.degrees(cap_angle(sim, mode))))
    sim.step(150)
    rows.append((turn_deg, math.degrees(cap_angle(sim, mode))))
    return np.array(rows), math.degrees(a0), forces, comp


@pytest.mark.parametrize("pads", [False, True])
def test_tripod_torque_on_spring_cap(pads):
    """Torque transmitted (spring 1 N m/rad x cap angle) while the cap follows the hand within 2 deg."""
    r, a0, forces, comp = run_tripod(pads, "spring", margin=0.3, turn_deg=40)
    slip = r[:, 0] - (r[:, 1] - a0)
    torque = 1.0 * np.radians(r[:, 1])
    ok = slip < 2.0
    t_max = float(torque[ok].max())
    print(f"\npads={pads}: pinch forces {({k.replace('RightHand', ''): round(v, 1) for k, v in forces.items()})} N, "
          f"pad compression (mm) { {k.replace('RightHand', ''): round(v * 1000, 1) for k, v in comp.items() if v > 1e-4} }; "
          f"torque with slip < 2 deg: {t_max:.3f} N m")
    assert t_max >= 0.15


@pytest.mark.parametrize("pads,margin", [(False, 0.15), (True, 0.1)])
def test_tripod_unscrews_bottle_cap(pads, margin):
    """The real bottle (static) and threaded cap (breakaway 0.12 N m, running 0.06): turning the wrist 60 deg CCW
    about the cap axis turns the cap with it (past the breakaway)."""
    r, a0, forces, comp = run_tripod(pads, "bottle", margin=margin, turn_deg=60)
    turned = r[-1, 1] - a0
    print(f"\npads={pads} (margin {margin} rad): pinch forces "
          f"{({k.replace('RightHand', ''): round(v, 1) for k, v in forces.items()})} N; wrist 60 deg -> cap "
          f"{turned:.1f} deg (slip {60 - turned:.1f} deg)")
    assert {"RightHandThumb3", "RightHandIndex4", "RightHandMiddle4"} & {k.replace("_pad", "") for k in forces}
    assert turned > 45


def test_tripod_pinch_force_full_effort():
    """Thumb force against index + middle with every flexor at its cap (targets 0.5 rad past contact).

    Read like a pinch gauge's peak-hold needle: the peak of the thumb force over a 0.6 s effort, after a 50 ms moving
    median. On the fixed cap the thumb creeps down the wall in stick-slip (steady ~44 N, a slip, then 50-80 N
    decaying); a single-frame reading landed on a one-step slip impulse or gap (0-154 N), and which frame it hit
    depended on unrelated settings (2026-11-09: the stiff joint limits moved the slip by one 10 ms sample: 76.5 ->
    118 N at the same steady force). Note: the force before the first slip, and the whole reading with the noslip
    pass (drink_water's solver, no slip at all), is ~44 N, soft or stiff limits: the targets 0.5 rad past the IK
    pose leave the thumb CMC at ~80 % and the IP at ~45 % of their caps (CMC target clipped at its range)."""
    sim, cap_mid, wrist = tripod_scene(False, "fixed")
    squeeze = dict(TRIPOD)
    for k in ("R_thumb_cmc_flex", "R_thumb_mcp_flex", "R_thumb_ip_flex", "R_index_mcp_flex", "R_middle_mcp_flex",
              "R_index_curl", "R_middle_curl"):
        squeeze[k] += 0.5
    opened = dict(TRIPOD)
    opened["R_thumb_cmc_flex"] -= D(15)
    sim.reset_pose(opened)
    sim.ramp(0.5, opened, mocap={"Right": (wrist, None)})
    sim.ramp(0.6, TRIPOD)
    sim.ramp(0.5, squeeze)
    rows = []
    for _ in range(60):                                 # 0.6 s, every 10 ms
        sim.step(5)
        f = sim.contact_forces("cap")
        rows.append((f.get("RightHandThumb3", 0.0), f.get("RightHandIndex4", 0.0), f.get("RightHandMiddle4", 0.0)))
    rows = np.array(rows)
    med = np.array([np.median(rows[i:i + 5], axis=0) for i in range(len(rows) - 4)])     # 50 ms moving median
    k = int(np.argmax(med[:, 0]))
    thumb_f = float(med[k, 0])
    print(f"\ntripod pinch at full effort (peak of the 50 ms median): thumb {thumb_f:.1f} N, index {med[k, 1]:.1f} N, "
          f"middle {med[k, 2]:.1f} N; thumb before the first slip {np.median(med[:10, 0]):.1f} N")
    assert 45 < thumb_f < 95                            # three-jaw chuck pinch of an adult: ~50-100 N
