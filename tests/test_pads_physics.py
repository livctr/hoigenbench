"""Soft pads (hoigenbench/sim/pads.py) on standalone rigs, with the scene's solver options (CG, elliptic cones,
impratio 10, implicitfast, dt 2 ms) and the props' contact parameters (bottle.PROP_CONTACT: solref 0.004, solmix 10).

A "finger" is a capsule phalanx (finger frame: x distal, z dorsal, palmar normal -z, skin 6.5 mm below the axis):
padded = a 4 mm "bone" capsule moved dorsally (its palmar surface 5 mm behind the skin) + a pad anchored on the skin;
bare = a 6.5 mm capsule (today's rigid fingertip). Fingers sit on force-controlled slides (motor actuators), so the
squeeze force is set exactly. Rig joints carry armature so that their implicit damping stays small against their
inertia (h kv / I << 1): otherwise the constraint solver (which does not see the implicit damping) makes friction push
objects ahead of the fingers.

  1. compression: force vs compression of a tip pad, the stop, step response (settling, overshoot);
  2. patch: distinct contact points of a pad on a box and on a 15 mm cylinder (along / across), finger misaligned;
  3. torsion: three fingers pinching a cap-like cylinder (r 15.2 mm, 3 g) on a hinge (an engaged thread holds the
     cap's axis) twisted by the rig: torque at 1 deg slip, slip at 0.12 N m (the thread's breakaway), peak torque;
     and the real threaded cap (hoigenbench.sim.objects.bottle): a 90 deg unscrewing stroke;
  4. power grasp: 3 tip pads / 2 palm pads squeezing a 0.28 kg r 34 mm cylinder, lifted 10 cm and held: slip;
  5. stability: 5 s at rest in contact (pressed on a box; a pinched cap): pad velocities, force noise.
Numbers go to results/pads/pads.json.
"""
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hoigenbench.sim.objects.bottle import PROP_CONTACT
from hoigenbench.sim.pads import DEFAULTS, PadAnchor, build_pads, pad_compression

OUT = Path(__file__).resolve().parent.parent / "results" / "pads"
OPTION = ('timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" iterations="100" '
          'ls_iterations="50" tolerance="1e-8"')
SKIN = 'condim="4" friction="1.2 0.01 0.0002"'          # hoigenbench.sim.body.HAND_CONTACT
R_SKIN, R_BONE, Z_BONE = 0.0065, 0.004, 0.0025
DT = 0.002
RIGID = {"tilt_deg": 0.0}                               # pads without the tilt hinges
TILT2 = {"tilt_axes": "both"}                            # pads that also pitch (lie flat along their length)
# Rig fingers: a MuJoCo finger has joint armature ~1e-3 kg m^2, i.e. a few hundred grams of effective mass at the tip;
# a bare 10 g finger on a 4 N force source would lunge 1 mm per step whenever a contact opens.
SLIDE_ARMATURE, SLIDE_DAMPING = 0.2, 4.0


def record(key: str, value) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "pads.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    res[key] = value
    f.write_text(json.dumps(res, indent=1, default=float))


# ---- rig building blocks -----------------------------------------------------------------------------------------
def finger_geom(name: str, padded: bool) -> str:
    if padded:
        return (f'<geom name="{name}_bone" type="capsule" size="{R_BONE} 0.008" pos="0 0 {Z_BONE}" euler="0 1.5708 0" '
                f'{SKIN} mass="0.01"/>')
    return f'<geom name="{name}_bone" type="capsule" size="{R_SKIN} 0.008" euler="0 1.5708 0" {SKIN} mass="0.01"/>'


def tip_anchor(name: str, kind: str = "tip", length: float = 0.014, width: float = 0.012) -> PadAnchor:
    return PadAnchor(body=name, entity=name, pos=(0.0, 0.0, -R_SKIN), normal=(0.0, 0.0, -1.0), axis=(1.0, 0.0, 0.0),
                     length=length, width=width, kind=kind)


def compile_rig(world: str, fingers: list, padded: bool, params=None, actuators="", equality="", contact="",
                assets="", anchors=None):
    """fingers: (name, open_xml, close_xml, geom_xml | None); the pad XML goes right after the finger's geoms."""
    parts = build_pads(anchors or [tip_anchor(f[0]) for f in fingers], params) if padded else None
    fx = "".join(o + (g if g is not None else finger_geom(n, padded)) + (parts.children_xml[n] if padded else "") + c
                 for n, o, c, g in fingers)
    xml = f"""<mujoco><compiler angle="radian" autolimits="true"/><option {OPTION}/>
<asset>{assets}</asset><default>{parts.default_xml if padded else ""}</default>
<worldbody>{world.replace("{FINGERS}", fx)}</worldbody>
<contact>{parts.contact_xml if padded else ""}{contact}</contact>
<equality>{equality}</equality><actuator>{actuators}</actuator></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    return m, mujoco.MjData(m), parts


def contacts(m, d, bodies_a, bodies_b):
    """[(normal force, point)] of the active contacts between two sets of body ids."""
    out, f6 = [], np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if (b1 in bodies_a and b2 in bodies_b) or (b2 in bodies_a and b1 in bodies_b):
            mujoco.mj_contactForce(m, d, i, f6)
            out.append((float(f6[0]), c.pos.copy()))
    return out


def distinct_points(cs, min_force=0.01, tol=0.001) -> int:
    """Contact points carrying force, merged when closer than `tol` (MuJoCo reports some contacts in duplicate)."""
    pts = []
    for f, p in cs:
        if f > min_force and all(np.linalg.norm(p - q) > tol for q in pts):
            pts.append(p)
    return len(pts)


def quat_of(R) -> str:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return " ".join(f"{x:.9g}" for x in q)


def rot(axis: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


# ---- 1. compression ------------------------------------------------------------------------------------------------
def platen_rig(params=None, platen_mass=0.02, kind="tip"):
    """A fixed finger, palm down; a platen below it on a vertical slide, pushed up by a motor (ctrl = force)."""
    an = [tip_anchor("f", kind, *((0.014, 0.012) if kind == "tip" else (0.028, 0.02)))]
    world = (f'<body name="platen" pos="0 0 {-R_SKIN - 0.0101}" gravcomp="1"><joint name="pz" type="slide" '
             f'axis="0 0 1" damping="0.2"/><geom name="platen_g" type="box" size="0.03 0.03 0.01" '
             f'mass="{platen_mass}" {PROP_CONTACT}/></body>{{FINGERS}}')
    bone = None if kind == "tip" else f'<geom type="box" size="0.015 0.012 0.004" pos="0 0 0.004" {SKIN} mass="0.03"/>'
    return compile_rig(world, [("f", '<body name="f">', "</body>", bone)], True, params,
                       actuators='<motor name="push" joint="pz" ctrlrange="-100 100"/>', anchors=an)


def compression_curve(params=None, kind="tip", forces=(0.5, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20)):
    m, d, parts = platen_rig(params, kind=kind)
    pad = parts.pads[0]["name"]
    out = []
    for F in forces:
        d.ctrl[0] = F
        for _ in range(300):
            mujoco.mj_step(m, d)
        out.append((float(F), pad_compression(m, d, parts)[pad]))
    return out


def step_response(F0=0.2, F1=4.0, platen_mass=0.02, T=0.4, params=None):
    m, d, parts = platen_rig(params, platen_mass)
    d.ctrl[0] = F0
    for _ in range(300):
        mujoco.mj_step(m, d)
    d.ctrl[0] = F1
    tr = []
    for _ in range(int(T / DT)):
        mujoco.mj_step(m, d)
        tr.append(pad_compression(m, d, parts)["f_pad"])
    tr = np.array(tr)
    x0 = F0 / DEFAULTS["tip"]["stiffness"]
    fin = tr[-1]
    out = np.nonzero(np.abs(tr - fin) > 0.05 * abs(fin - x0))[0]
    return {"settle_5pct_s": float((out[-1] + 1) * DT) if len(out) else 0.0,
            "overshoot": float((tr.max() - fin) / (fin - x0)), "final_mm": float(fin * 1e3),
            "ringing_mm": float(np.ptp(tr[-50:]) * 1e3)}


def test_compression_curve_stop_and_damping():
    stop = DEFAULTS["tip"]["stop"]
    curve = compression_curve()
    c = dict(curve)
    palm = dict(compression_curve(kind="thenar", forces=(2, 5, 10, 20, 40)))
    steps = {f"{int(pm * 1e3)}g": step_response(platen_mass=pm) for pm in (0.005, 0.05)}
    record("compression", {"tip_N_to_mm": [(F, x * 1e3) for F, x in curve],
                           "palm_N_to_mm": [(F, x * 1e3) for F, x in palm.items()],
                           "step_0.2_to_4N": steps})
    print("tip pad N -> mm:", [(F, round(x * 1e3, 2)) for F, x in curve])
    print("palm pad N -> mm:", [(F, round(x * 1e3, 2)) for F, x in palm.items()])
    print("step 0.2 -> 4 N:", steps)
    assert 1.5e-3 <= c[3] and c[5] <= 3.5e-3, c                 # ~2-3 mm at 3-5 N
    assert 2.0e-3 <= c[4] <= 3.0e-3, c
    xs = [x for _, x in curve]
    assert all(b >= a - 1e-5 for a, b in zip(xs, xs[1:])), xs    # monotonic
    assert c[20] <= stop + 0.3e-3, c                              # the stop holds at 20 N
    assert c[10] >= stop - 0.3e-3                                 # ... and saturates near 4.5 mm
    assert palm[40] <= DEFAULTS["palm"]["stop"] + 0.3e-3
    for k, s in steps.items():
        assert s["overshoot"] < 0.3 and s["settle_5pct_s"] < 0.15 and s["ringing_mm"] < 0.01, (k, s)


# ---- 2. patch ------------------------------------------------------------------------------------------------------
TARGETS = {
    "box": f'<geom name="tgt" type="box" size="0.03 0.03 0.01" pos="0 0 -0.01" {PROP_CONTACT}/>',
    "cyl15_along": f'<geom name="tgt" type="cylinder" size="0.015 0.03" pos="0 0 -0.015" euler="0 1.5708 0" '
                   f'{PROP_CONTACT}/>',
    "cyl15_across": f'<geom name="tgt" type="cylinder" size="0.015 0.03" pos="0 0 -0.015" euler="1.5708 0 0" '
                    f'{PROP_CONTACT}/>',
}


def press(target: str, padded=True, params=None, F=4.0, pitch=0.0, roll=0.0, T=0.8):
    """A finger on a vertical slide pushed down with F onto a fixed target; finger pitched/rolled (deg)."""
    R = rot("y", pitch) @ rot("x", roll)
    z0 = R_SKIN + 0.012
    fingers = [("f", f'<body name="slider" pos="0 0 {z0}" gravcomp="1"><joint name="fz" type="slide" axis="0 0 1" '
                     f'damping="{SLIDE_DAMPING}" armature="{SLIDE_ARMATURE}"/><body name="f" quat="{quat_of(R)}" gravcomp="1">', "</body></body>", None)]
    m, d, parts = compile_rig(TARGETS[target] + "{FINGERS}", fingers, padded, params,
                              actuators='<motor name="push" joint="fz" gear="-1" ctrlrange="-100 100"/>')
    d.ctrl[0] = F
    for _ in range(int(T / DT)):
        mujoco.mj_step(m, d)
    fb = {m.body("f").id} | ({m.body("f_pad").id} if padded else set())
    cs = contacts(m, d, {0}, fb)
    bone = contacts(m, d, {0}, {m.body("f").id}) if padded else []
    return {"points": distinct_points(cs), "force": sum(f for f, _ in cs), "bone_force": sum(f for f, _ in bone),
            "extent_mm": float(max((np.linalg.norm(p - q) for _, p in cs for _, q in cs), default=0.0) * 1e3),
            "m": m, "d": d}


def test_patch_contact_points():
    res = {}
    poses = [(0, 0), (10, 0), (0, 10), (15, 10)]
    for tgt in TARGETS:
        for pitch, roll in poses:
            row = {}
            for name, padded, params in (("pad", True, None), ("pad_tilt2", True, TILT2), ("pad_rigid", True, RIGID),
                                         ("bare", False, None)):
                r = press(tgt, padded, params, pitch=pitch, roll=roll)
                row[name] = {k: r[k] for k in ("points", "force", "extent_mm", "bone_force")}
            res[f"{tgt}_p{pitch}_r{roll}"] = row
            print(f"{tgt:13s} pitch {pitch:2d} roll {roll:2d}: points pad {row['pad']['points']} (extent "
                  f"{row['pad']['extent_mm']:.1f} mm), 2-axis-tilt pad {row['pad_tilt2']['points']}, rigid pad "
                  f"{row['pad_rigid']['points']}, bare {row['bare']['points']}")
    record("patch_4N", res)
    for k, row in res.items():
        assert row["pad"]["bone_force"] < 0.01, k                 # only the pad touches
        if not k.endswith("p0_r0"):
            assert row["bare"]["points"] <= 2, k                  # a misaligned capsule touches at 1-2 points
            assert row["pad_rigid"]["points"] <= 2, k             # ... and so does a pad without the tilt hinges
        need = 4 if k.startswith("box") else 3
        assert row["pad_tilt2"]["points"] >= need, (k, row)       # conforms to any misalignment
        if "_p0_" in k:
            assert row["pad"]["points"] >= need, (k, row)         # roll-only: conforms across the width
    assert res["box_p0_r0"]["pad"]["points"] == 5


# ---- 3. torsion ------------------------------------------------------------------------------------------------------
R_CAP, H_CAP, M_CAP = 0.0152, 0.016, 0.003


def pinch_fingers(n_f, r_obj, z, alpha_deg=0.0, gap=0.001):
    """n_f fingers around the z axis pointing down (fingertips tipped inward by alpha), palmar side facing the axis,
    each on a radial slide pushed inward by motor sq<k>."""
    fingers, acts = [], []
    a = math.radians(alpha_deg)
    for k in range(n_f):
        phi = 2 * math.pi * k / n_f
        rh = np.array([math.cos(phi), math.sin(phi), 0.0])
        zh = np.array([0.0, 0.0, 1.0])
        xf = -math.cos(a) * zh - math.sin(a) * rh               # distal: down, tipped inward
        zf = math.cos(a) * rh - math.sin(a) * zh                # dorsal: outward (palmar normal = -zf faces the axis)
        R = np.column_stack([xf, np.cross(zf, xf), zf])
        p = (r_obj + gap) * rh + R_SKIN * zf + z * zh
        fingers.append((f"f{k}", f'<body name="sl{k}" pos="{p[0]:.9g} {p[1]:.9g} {p[2]:.9g}" gravcomp="1">'
                                 f'<joint name="sl{k}" type="slide" axis="{-rh[0]:.9g} {-rh[1]:.9g} 0" damping="{SLIDE_DAMPING}" '
                                 f'armature="{SLIDE_ARMATURE}"/>'
                                 f'<body name="f{k}" quat="{quat_of(R)}" gravcomp="1">', "</body></body>", None))
        acts.append(f'<motor name="sq{k}" joint="sl{k}" ctrlrange="-100 100"/>')
    return fingers, "".join(acts)


RIG_TWIST = ('<body name="rig" gravcomp="1"><joint name="rig" type="hinge" axis="0 0 1" damping="0.05" '
             'armature="0.005"/><geom type="sphere" size="0.003" pos="0 0 0.3" mass="0.05" contype="0" '
             'conaffinity="0"/>{FINGERS}</body>')
ACT_TWIST = '<position name="rig" joint="rig" kp="20" kv="0.5"/>'


def twist_cap(padded, params=None, F=4.0, alpha=0.0, free=False, k_c=0.3, rate_deg=20.0, T=5.0, stop=15.0):
    """Three fingers (tipped inward by alpha) pinch a cap-like cylinder with F each; the rig turns at rate_deg against
    a torsion spring k_c on the cap: transmitted torque = k_c * cap angle, slip = rig angle - cap angle.
    free=False: the cap turns on a hinge (an engaged thread holds its axis); free=True: a free 3 g cap, the spring
    applied as an external torque about z (it may also rock and shift in the grip). Stops at `stop` deg of slip/tilt."""
    z = 0.1
    joint = ('<freejoint name="obj_free"/>' if free else
             f'<joint name="obj_h" type="hinge" axis="0 0 1" stiffness="{k_c}" armature="1e-5"/>')
    cap = (f'<body name="obj" pos="0 0 {z}">{joint}<geom name="obj_g" type="cylinder" size="{R_CAP} {H_CAP / 2}" '
           f'mass="{M_CAP}" {PROP_CONTACT}/></body>')
    fingers, acts = pinch_fingers(3, R_CAP, z, alpha)
    m, d, parts = compile_rig(RIG_TWIST + cap, fingers, padded, params, actuators=ACT_TWIST + acts)
    d.ctrl[1:4] = F
    for _ in range(250):
        mujoco.mj_step(m, d)
    ob, ra = m.body("obj").id, m.jnt_qposadr[m.joint("rig").id]
    yaw = lambda: math.atan2(d.xmat[ob][3], d.xmat[ob][0])
    r0, prev, th = d.qpos[ra], yaw(), 0.0
    fb = {m.body(f"f{k}").id for k in range(3)} | ({m.body(f"f{k}_pad").id for k in range(3)} if padded else set())
    npts = distinct_points(contacts(m, d, {ob}, fb))
    rows = []
    for i in range(int(T / DT)):
        d.ctrl[0] = math.radians(rate_deg) * i * DT
        y = yaw()
        th += (y - prev + math.pi) % (2 * math.pi) - math.pi
        prev = y
        if free:
            d.xfrc_applied[ob, 5] = -k_c * th
        mujoco.mj_step(m, d)
        tilt = math.degrees(math.acos(min(1.0, d.xmat[ob][8])))
        rows.append((k_c * th, math.degrees(d.qpos[ra] - r0 - th), tilt))
        if abs(rows[-1][1]) > stop or tilt > stop:
            break
    R = np.array(rows)

    def first(cond):
        k = np.nonzero(cond)[0]
        return int(k[0]) if len(k) else None
    i1, i12 = first(R[:, 1] > 1.0), first(R[:, 0] >= 0.12)
    return {"tau_at_1deg_slip": float(R[i1, 0]) if i1 is not None else float("nan"),
            "slip_deg_at_0.12Nm": float(R[i12, 1]) if i12 is not None else float("nan"),
            "tau_max": float(R[:, 0].max()), "max_tilt_deg": float(R[:, 2].max()), "contact_points": npts,
            "coulomb": 3 * F * 1.2 * R_CAP}


def unscrew_real_cap(padded, params=None, F=4.0, rate_deg=90.0, T=1.0):
    """Three fingers pinch the real threaded cap (bottle fixed) and turn 90 deg counter-clockwise: the thread's
    rotation over the rig's (1.0 = no slip). Breakaway 0.12 N m over the first 20 deg, then 0.06 N m."""
    from hoigenbench.sim.objects.base import BuildContext, build

    bp = build("threaded_bottle", "bottle", {"fill_count": 0}, BuildContext(pos=np.zeros(3), quat=np.array([1.0, 0, 0, 0])))
    c = bp.constants["cap"]
    fingers, acts = pinch_fingers(3, c["R_cap"], c["h_seat"] + 0.009)
    m, d, parts = compile_rig(RIG_TWIST + bp.worldbody, fingers, padded, params, actuators=ACT_TWIST + acts,
                              equality=bp.equality + '<weld name="fix" body1="bottle"/>', contact=bp.contact)
    mujoco.mj_forward(m, d)
    for h in bp.hooks:
        h.bind(m, d)
    for h in bp.hooks:
        h.reset(m, d)

    def step():
        for h in bp.hooks:
            h.before_step(m, d)
        mujoco.mj_step(m, d)
        for h in bp.hooks:
            h.after_step(m, d)
    d.ctrl[1:4] = F
    for _ in range(200):
        step()
    ra, qh = m.jnt_qposadr[m.joint("rig").id], m.jnt_qposadr[m.joint("bottle_thread_hinge").id]
    r0, c0 = d.qpos[ra], d.qpos[qh]
    for i in range(int(T / DT)):
        d.ctrl[0] = math.radians(rate_deg) * i * DT
        step()
    return {"rig_deg": math.degrees(d.qpos[ra] - r0), "thread_deg": math.degrees(d.qpos[qh] - c0),
            "ratio": float((d.qpos[qh] - c0) / (d.qpos[ra] - r0))}


def test_torsional_hold():
    res = {}
    for free in (False, True):
        for alpha in (0.0, 15.0):
            for name, padded, params in (("pad", True, None), ("pad_tilt2", True, TILT2), ("pad_rigid", True, RIGID),
                                         ("bare", False, None)):
                r = twist_cap(padded, params, alpha=alpha, free=free)
                res[f"{'free' if free else 'hinged'}_cap_4N_alpha{int(alpha)}_{name}"] = r
                print(f"{'free' if free else 'hinged'} cap, 3 x 4 N, fingers tipped {alpha:2.0f} deg, {name:9s}: "
                      f"tau(1 deg slip) {r['tau_at_1deg_slip']:.3f}  slip at 0.12 N m {r['slip_deg_at_0.12Nm']:.2f} deg"
                      f"  tau max {r['tau_max']:.3f} (Coulomb {r['coulomb']:.3f})  points {r['contact_points']}")
    for F in (2.5, 4.0):
        for name, padded in (("pad", True), ("bare", False)):
            r = unscrew_real_cap(padded, F=F)
            res[f"real_cap_{F}N_{name}"] = r
            print(f"real cap, 3 x {F} N, {name:4s}: rig {r['rig_deg']:.1f} deg, thread {r['thread_deg']:.1f} deg "
                  f"(ratio {r['ratio']:.2f})")
    record("torsion", res)
    # (roll-only pads on converging fingertips touch with one sphere each, like rigid pads: only the peak is asserted)
    for alpha, name in ((0, "pad"), (0, "pad_tilt2"), (15, "pad_tilt2")):
        p = res[f"hinged_cap_4N_alpha{alpha}_{name}"]
        assert p["tau_at_1deg_slip"] >= 0.15, p                   # comfortably above the 0.12 N m breakaway
        assert p["slip_deg_at_0.12Nm"] < 0.5, p
        assert p["tau_max"] >= 0.9 * p["coulomb"], p
    assert res["hinged_cap_4N_alpha15_pad"]["tau_max"] >= 0.9 * res["hinged_cap_4N_alpha15_pad"]["coulomb"]
    for alpha, name in ((0, "pad"), (0, "pad_tilt2"), (15, "pad_tilt2")):
        pf, bf = res[f"free_cap_4N_alpha{alpha}_{name}"], res[f"free_cap_4N_alpha{alpha}_bare"]
        assert pf["tau_max"] >= max(0.12, 0.7 * pf["coulomb"]), pf  # a free cap: pads keep most of the friction torque
        assert pf["tau_max"] > 1.25 * bf["tau_max"], (pf, bf)      # ... where point contacts let it rock and slip
    assert res["hinged_cap_4N_alpha0_pad"]["contact_points"] >= 9   # 3 per pad along the side wall
    assert res["hinged_cap_4N_alpha15_pad_tilt2"]["contact_points"] >= 6   # pitch-conforming when the tips converge
    assert res["hinged_cap_4N_alpha15_pad_rigid"]["contact_points"] == 3
    for F in (2.5, 4.0):
        assert res[f"real_cap_{F}N_pad"]["ratio"] > 0.85, res      # the cap's weld twists ~8 deg at breakaway


# ---- 4. power grasp ------------------------------------------------------------------------------------------------
R_B, H_B, M_B = 0.034, 0.17, 0.28


def power_grasp(padded, params=None, kind="tip", F=2.0, lift=0.10, T_lift=1.0, T_hold=2.0):
    n_f = 3 if kind == "tip" else 2
    L, W = (0.014, 0.012) if kind == "tip" else (0.028, 0.020)
    fingers, acts = pinch_fingers(n_f, R_B, 0.0)
    if kind != "tip":       # palm-like blocks: padded = a recessed block, bare = a convex slab (like the palm's hull)
        g = (f'<geom type="box" size="{L / 2} {W / 2} 0.004" pos="0 0 0.0045" {SKIN} mass="0.03"/>' if padded else
             f'<geom type="mesh" mesh="slab" {SKIN} mass="0.03"/>')
        fingers = [(n, o, c, g) for n, o, c, _ in fingers]
    slab = " ".join(f"{x} {y} {z}" for x in (-L / 2, L / 2) for y in (-W / 2, W / 2) for z in (-R_SKIN, 0.006))
    world = (f'<body name="rig" pos="0 0 0.3" gravcomp="1"><joint name="lift" type="slide" axis="0 0 1" armature="1"/>'
             f'<geom type="sphere" size="0.003" mass="0.5" contype="0" conaffinity="0"/>{{FINGERS}}</body>'
             f'<body name="obj" pos="0 0 0.3"><freejoint/><geom name="obj_g" type="cylinder" size="{R_B} {H_B / 2}" '
             f'mass="{M_B}" {PROP_CONTACT}/></body>')
    an = [tip_anchor(f[0], "tip" if kind == "tip" else "thenar", L, W) for f in fingers]
    m, d, parts = compile_rig(world, fingers, padded, params, actuators='<position name="lift" joint="lift" kp="5000" '
                              f'kv="150"/>' + acts, equality='<weld name="hold" body1="obj" body2="rig"/>',
                              assets=f'<mesh name="slab" vertex="{slab}"/>', anchors=an)
    ob, rb = m.body("obj").id, m.body("rig").id
    rel = lambda: float(d.xpos[ob][2] - d.xpos[rb][2])
    d.ctrl[1:1 + n_f] = F
    for _ in range(250):
        mujoco.mj_step(m, d)
    d.eq_active[0] = 0
    z0 = rel()
    n = int(T_lift / DT)
    for i in range(n):
        s = (i + 1) / n
        d.ctrl[0] = lift * (3 * s * s - 2 * s ** 3)
        mujoco.mj_step(m, d)
    z1 = rel()
    for _ in range(int(T_hold / DT)):
        mujoco.mj_step(m, d)
    z2 = rel()
    return {"slip_lift_mm": (z0 - z1) * 1e3, "slip_hold_mm": (z1 - z2) * 1e3, "creep_mm_per_s": (z1 - z2) * 1e3 / T_hold,
            "rise_m": float(d.xpos[ob][2] - 0.3), "friction_capacity_N": n_f * F * 1.2, "weight_N": M_B * 9.81}


def test_power_grasp_slip():
    res = {}
    for kind, F in (("tip", 2.0), ("palm", 3.0)):
        for name, padded in (("pad", True), ("bare", False)):
            r = power_grasp(padded, kind=kind, F=F)
            res[f"{kind}_{F}N_{name}"] = r
            print(f"power grasp {kind} x{3 if kind == 'tip' else 2} at {F} N, {name:4s}: slip during lift "
                  f"{r['slip_lift_mm']:.3f} mm, hold creep {r['creep_mm_per_s']:.3f} mm/s, rise {r['rise_m']:.3f} m")
    record("power_grasp", res)
    for kind, F in (("tip", 2.0), ("palm", 3.0)):
        p, b = res[f"{kind}_{F}N_pad"], res[f"{kind}_{F}N_bare"]
        assert p["rise_m"] > 0.095, p
        assert p["slip_lift_mm"] + p["slip_hold_mm"] < 0.5, p
        # MuJoCo's soft friction creeps (it scales with the tangential load and the props' impedance, not the normal
        # force); pads neither cure nor worsen it much
        assert p["creep_mm_per_s"] < max(0.1, 1.5 * b["creep_mm_per_s"]), (p, b)


# ---- 5. stability --------------------------------------------------------------------------------------------------
def test_no_jitter_at_rest():
    res = {}
    # a misaligned finger pressed on a box (5 points) and on a cylinder (3 points), 3 N, 5 s
    for tgt in ("box", "cyl15_along"):
        r = press(tgt, True, None, F=3.0, pitch=7.0, roll=4.0, T=1.0)
        m, d = r["m"], r["d"]
        parts_dofs = [m.jnt_dofadr[m.joint(j).id] for j in ("f_pad_slide", "f_pad_roll")]
        fb = {m.body("f_pad").id}
        V, Fs, N = [], [], []
        for _ in range(int(5.0 / DT)):
            mujoco.mj_step(m, d)
            V.append(d.qvel[parts_dofs].copy())
            cs = contacts(m, d, {0}, fb)
            Fs.append(sum(f for f, _ in cs))
            N.append(len(cs))
        V, Fs, N = np.array(V), np.array(Fs), np.array(N)
        res[f"press_{tgt}"] = {"slide_vrms_mm_s": float(np.sqrt((V[:, 0] ** 2).mean()) * 1e3),
                               "tilt_vrms_rad_s": float(np.sqrt((V[:, 1:] ** 2).mean())),
                               "force_mean": float(Fs.mean()), "force_std": float(Fs.std()),
                               "contact_count_changes": int((np.diff(N) != 0).sum())}
    # a pinched free cap, 3 x 4 N, 5 s
    cap = (f'<body name="obj" pos="0 0 0.1"><freejoint name="obj_free"/><geom name="obj_g" type="cylinder" '
           f'size="{R_CAP} {H_CAP / 2}" mass="{M_CAP}" {PROP_CONTACT}/></body>')
    fingers, acts = pinch_fingers(3, R_CAP, 0.1)
    m, d, parts = compile_rig(RIG_TWIST + cap, fingers, True, None, actuators=ACT_TWIST + acts)
    d.ctrl[1:4] = 4.0
    for _ in range(500):
        mujoco.mj_step(m, d)
    ob, adr = m.body("obj").id, m.jnt_dofadr[m.joint("obj_free").id]
    pd = [m.jnt_dofadr[m.joint(j).id] for j in parts.joint_names]
    p0 = d.xpos[ob].copy()
    V, W = [], []
    for _ in range(int(5.0 / DT)):
        mujoco.mj_step(m, d)
        V.append(d.qvel[adr:adr + 6].copy())
        W.append(d.qvel[pd].copy())
    V, W = np.array(V), np.array(W)
    res["pinch_cap"] = {"cap_vrms_mm_s": float(np.sqrt((V[:, :3] ** 2).sum(1).mean()) * 1e3),
                        "cap_wrms_rad_s": float(np.sqrt((V[:, 3:] ** 2).sum(1).mean())),
                        "cap_drift_mm": float(np.linalg.norm(d.xpos[ob] - p0) * 1e3),
                        "pad_vrms": float(np.sqrt((W ** 2).mean()))}
    record("stability_5s", res)
    print(json.dumps(res, indent=1))
    for k in ("press_box", "press_cyl15_along"):
        r = res[k]
        assert r["slide_vrms_mm_s"] < 0.1 and r["tilt_vrms_rad_s"] < 0.01, r
        assert r["force_std"] < 0.01 * r["force_mean"] and r["contact_count_changes"] == 0, r
    r = res["pinch_cap"]
    assert r["cap_vrms_mm_s"] < 0.1 and r["cap_wrms_rad_s"] < 0.01 and r["cap_drift_mm"] < 0.2, r
