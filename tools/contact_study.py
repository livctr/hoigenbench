"""Contact-model study (body option `contact`; docs/CONTRACT.md section 10). Standalone MuJoCo rigs with
the scene's solver settings (implicitfast, CG, elliptic cone, impratio 10, dt 2 ms); results as JSON in
results/body_v3/w3/ (curves for the validation page).

    nice -n 10 .venv/bin/python tools/contact_study.py patch slip tripod noslip   # rigs (a)-(c), 3 worker processes
    nice -n 10 .venv/bin/python tools/contact_study.py hand                       # real hand: tripod, 10 s cylinder hold
    nice -n 10 .venv/bin/python tools/contact_study.py tripod_ik                  # real-hand tripod placed per hand
    nice -n 10 .venv/bin/python tools/contact_study.py --subject smplx/v1_1/neutral --out results/body_v3/smplx/w3 \
        patch slip tripod hand probe                                                # another subject (SMPL-X neutral)
    nice -n 10 .venv/bin/python tools/contact_study.py probe cost                 # scene probe (test_sim_grasp), cost
    MUJOCO_GL=egl nice -n 10 .venv/bin/python tools/contact_study.py render       # PNGs of the contact patches

Fingertip models ("fingers"), in a finger frame (x distal, palmar normal -z, skin 6.5 mm below the axis):
  cross5 / cross7 / hex7 / grid9: a spring-mounted pad (hoigenbench.sim.pads) of 5 / 7 (long cross, v3) / 7 (centre +
                 hexagon) / 9 spheres on the index tip pad's 18 x 10.1 mm footprint over a recessed bone capsule;
  hull:          a rigid 61-vertex convex hull of a fingertip-sized half-ellipsoid (one contact point on a plane);
  flathull:      the same hull with its palmar face cut flat (multiccd, on by default in MuJoCo 3.14, gives a patch);
  capsule:       a rigid 6.5 mm capsule (body v1's fingertip).
Contact sets: "v2" (pads 1.2 / 0.0015 / 0.0001 condim 4, rigid 1.2 / 0.01 / 0.0002 condim 4) and "v3"
(hoigenbench.sim.contact_model; condim 4) with condim optionally forced to 3 / 4 / 6. multiccd is MuJoCo 3.14's default
(on); multiccd=False disables it. Object side: "neutral" (mu 1.0, no torsion / rolling:
the skin's model governs) or "props" (bottle.PROP_CONTACT's "1 0.01 0.001" condim 4: MuJoCo's max wins).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hoigenbench.sim import contact_model as cm  # noqa: E402
from hoigenbench.sim.pads import PadAnchor, build_pads  # noqa: E402

# Subject and output (W3 = clinicians/v2/c000 -> results/body_v3/w3). `--subject set/version/id` / `--out DIR` on the
# command line (or W3_SUBJECT / W3_OUT; the worker processes read the environment), e.g. the SMPL-X neutral body:
#     tools/contact_study.py --subject smplx/v1_1/neutral --out results/body_v3/smplx/w3 patch slip tripod hand probe
# The subject sets the real hand (hand rigs: tests/test_hand_grasp.py's builders), the scene probe's body and the
# synthetic rigs' pad footprint (its right index tip pad).
SUBJECT = dict(zip(("set", "version", "id"), os.environ["W3_SUBJECT"].split("/"))) if os.environ.get("W3_SUBJECT") \
    else None
OUT = Path(os.environ["W3_OUT"]) if os.environ.get("W3_OUT") else ROOT / "results" / "body_v3" / "w3"
DT = 0.002
R_SKIN, R_BONE, Z_BONE = 0.0065, 0.004, 0.0025
PAD_L, PAD_W = 0.018, 0.0101                     # the index tip pad of clinicians/v2/c000


def _subject_pad() -> tuple[float, float]:
    """(length, width) m of the subject's right index tip pad (hand.py's pad geometry), c000's without a subject."""
    if SUBJECT is None:
        return PAD_L, PAD_W
    from hoigenbench.sim import hand as H
    g = H.hand_geometry(SUBJECT, "Right", pads=True)
    tip = [pg for pg in g["pads"] if pg["kind"] == "tip" and H.JOINTS[pg["joint"]].startswith("Index")] \
        if "pads" in g else []
    return (float(tip[0]["length"]), float(tip[0]["width"])) if tip else (PAD_L, PAD_W)


if SUBJECT is not None:
    PAD_L, PAD_W = _subject_pad()
PROP_SOL = 'solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
OBJ = {"neutral": f'condim="3" friction="1 0 0" {PROP_SOL}', "props": f'condim="4" friction="1 0.01 0.001" {PROP_SOL}'}
V2_RIGID = 'condim="4" friction="1.2 0.01 0.0002" solref="0.01 1" solimp="0.95 0.99 0.001"'
WORKERS = int(os.environ.get("W3_WORKERS", "3"))


def option(noslip: int = 0, multiccd: bool = True, iterations: int = 100) -> str:
    """The scene's solver settings. multiccd is ON by default in MuJoCo 3.14 (a disable flag, mjDSBL_MULTICCD)."""
    fl = "" if multiccd else '<flag multiccd="disable"/>'
    return (f'<option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" '
            f'iterations="{iterations}" ls_iterations="50" tolerance="1e-8" noslip_iterations="{noslip}">{fl}</option>')


def record(name: str, data) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}.json"
    f.write_text(json.dumps(data, indent=1, default=float))
    return f


# ---- fingertip models ----------------------------------------------------------------------------------------------
PAD_FINGERS = ("cross5", "hex7", "cross7", "grid9", "ring9")


def pad_params(contact: str, layout: str, condim: int | None) -> dict:
    """build_pads params for a contact set and layout; condim overrides (3: no torsion; 4: no rolling). "ring9" is
    contact v3's tip pad as built (dynamic since 2026-11-13: 9-point ring, progressive pulp, load-dependent friction and
    patch; contact_model.PAD_PARAMS_V3); the other layouts use v3's static tip (PAD_TIP_STATIC_V3) or v2's pad."""
    if layout == "ring9":
        p = cm.pad_params("v3")
        if condim is not None:
            p["common"]["condim"] = condim
        return p
    p = cm.pad_params(contact, tips="static") if contact == "v3" else (cm.pad_params(contact) or {})
    common = dict(p.get("common", {}))
    common["n_spheres"] = {"cross5": 5, "hex7": 7, "cross7": 7, "grid9": 9}[layout]
    common["layout"] = "hex" if layout == "hex7" else None
    common["tilt_deg"] = 20.0
    if condim is not None:
        common["condim"] = condim
    return {"common": common, **({"tip": dict(p["tip"])} if "tip" in p else {})}


def rigid_attr(contact: str, condim: int | None) -> str:
    if contact == "v2":
        a = V2_RIGID
    else:
        s = cm.HAND_SKIN_V3
        a = f'condim="{s["condim"]}" friction="{s["friction"]}" solref="{s["solref"]}" solimp="{s["solimp"]}"'
    if condim is not None:
        import re
        a = re.sub(r'condim="\d"', f'condim="{condim}"', a)
    return a


def fingertip_hull() -> np.ndarray:
    """A rigid convex-hull fingertip: a half-ellipsoid (semi-axes 9 x 6 x 6.5 mm, the index tip's size) sampled on a
    6 x 10 latitude-longitude grid (61 vertices, like hand.py's <= 64-vertex hulls), palmar side down, lowest point at
    z = -R_SKIN."""
    pts = [(0.0, 0.0, -R_SKIN)]
    for lat in np.linspace(math.pi / 12, math.pi / 2, 6):
        for lon in np.linspace(0, 2 * math.pi, 10, endpoint=False):
            pts.append((0.009 * math.sin(lat) * math.cos(lon), 0.006 * math.sin(lat) * math.sin(lon),
                        -R_SKIN * math.cos(lat)))
    return np.array(pts)


def finger_xml(name: str, finger: str, contact: str, condim: int | None):
    """(geoms + pad XML inside the finger body, default_xml, contact_xml, assets, pad parts | None)."""
    if finger in PAD_FINGERS:
        an = PadAnchor(body=name, entity=name, pos=(0.0, 0.0, -R_SKIN), normal=(0.0, 0.0, -1.0),
                       axis=(1.0, 0.0, 0.0), length=PAD_L, width=PAD_W, kind="tip")
        parts = build_pads([an], pad_params(contact, finger, condim))
        bone = (f'<geom name="{name}_bone" type="capsule" size="{R_BONE} 0.008" pos="0 0 {Z_BONE}" euler="0 1.5708 0" '
                f'{rigid_attr(contact, condim)} mass="0.01"/>')
        return bone + parts.children_xml[name], parts.default_xml, parts.contact_xml, "", parts
    if finger == "capsule":
        return (f'<geom name="{name}_bone" type="capsule" size="{R_SKIN} 0.008" euler="0 1.5708 0" '
                f'{rigid_attr(contact, condim)} mass="0.01"/>'), "", "", "", None
    if finger in ("hull", "flathull"):
        X = fingertip_hull()
        if finger == "flathull":        # palmar face cut flat 1.5 mm up (like a palm piece's or a recessed hull's face)
            X = np.vstack([X[X[:, 2] > -R_SKIN + 0.0015], X[X[:, 2] <= -R_SKIN + 0.0015] * [1, 1, 0] + [0, 0, -R_SKIN + 0.0015]])
            X[:, 2] -= X[:, 2].min() + R_SKIN
        verts = " ".join(f"{v:.6g}" for v in X.ravel())
        return (f'<geom name="{name}_bone" type="mesh" mesh="{name}_hull" {rigid_attr(contact, condim)} mass="0.01"/>',
                "", "", f'<mesh name="{name}_hull" vertex="{verts}"/>', None)
    raise ValueError(finger)


def contacts(m, d, bodies_a, bodies_b):
    """[(normal force, point, frame)] of active contacts between two body-id sets."""
    out, f6 = [], np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if (b1 in bodies_a and b2 in bodies_b) or (b2 in bodies_a and b1 in bodies_b):
            mujoco.mj_contactForce(m, d, i, f6)
            out.append((float(f6[0]), c.pos.copy(), int(c.dim)))
    return out


def patch_stats(cs, min_frac=0.01):
    """Points carrying > min_frac of the total force (merged within 0.5 mm), force-weighted centroid, and the
    effective (uniform-pressure equivalent) patch radius sqrt(2 <r^2>)."""
    tot = sum(f for f, _, _ in cs)
    pts = []
    for f, p, _ in cs:
        if f > min_frac * max(tot, 1e-9):
            for q in pts:
                if np.linalg.norm(q[1] - p) < 5e-4:
                    q[0] += f
                    break
            else:
                pts.append([f, p])
    if not pts:
        return {"points": 0, "force": tot, "r_eff_mm": 0.0, "extent_mm": 0.0}
    F = np.array([q[0] for q in pts])
    P = np.array([q[1] for q in pts])
    c = (F[:, None] * P).sum(0) / F.sum()
    r2 = (F * ((P - c) ** 2).sum(1)).sum() / F.sum()
    ext = max((np.linalg.norm(a - b) for a in P for b in P), default=0.0)
    return {"points": len(pts), "force": float(tot), "r_eff_mm": float(math.sqrt(2 * r2) * 1e3),
            "extent_mm": float(ext * 1e3), "max_share": float(F.max() / F.sum()), "dim": int(cs[0][2])}


# ---- (a)+(b) one finger on a plate: press, slide, twist -----------------------------------------------------------
TARGET = {
    "plane": '<geom name="tgt" type="box" size="0.03 0.03 0.005" pos="0 0 -0.005" {OBJ} mass="0.02"/>',
    "cyl15_along": '<geom name="tgt" type="cylinder" size="0.0152 0.02" pos="0 0 -0.0152" euler="0 1.5708 0" {OBJ} '
                   'mass="0.02"/>',
    "cyl15_across": '<geom name="tgt" type="cylinder" size="0.0152 0.02" pos="0 0 -0.0152" euler="1.5708 0 0" {OBJ} '
                    'mass="0.02"/>',
    "cyl34_across": '<geom name="tgt" type="cylinder" size="0.034 0.02" pos="0 0 -0.034" euler="1.5708 0 0" {OBJ} '
                    'mass="0.02"/>',
}


def plate_rig(finger: str, contact: str, condim: int | None, target: str = "plane", obj: str = "neutral",
              multiccd: bool = True, noslip: int = 0, gap: float = 0.0005, material: float | None = None):
    """The finger fixed palm-down at the origin; the target below it on (z slide, x slide, z hinge): pushed up by motor
    'push' (ctrl = normal force), dragged along +x / twisted about z (through the pad centre) by the actuators 'shear'
    / 'twist', used either as stiff velocity drives (servo gains set at run time: steady sliding, no stick-slip) or as
    constant loads (kp = 0, bias = the load). No joint damping: MuJoCo's noslip pass does not see implicit joint
    damping, and a damped plate shows creep that a free object would not."""
    fx, dflt, cx, assets, parts = finger_xml("f", finger, contact, condim)
    tz = -R_SKIN - gap
    tgt = TARGET[target].replace("{OBJ}", OBJ[obj])
    if material is not None and parts is not None:
        # skin-material pairs as the scene makes them (contact_model.MATERIAL_FRICTION): each pad sphere x the target,
        # the sphere's own contact with its friction x material (pads.PadRuntime keeps them at mu(F) x f each step)
        c = parts.params["tip"]
        fv = lambda v: " ".join(f"{x:.9g}" for x in v)
        for p_ in parts.pads:
            mu, mt, mr = p_["friction"]
            f_ = float(material)
            for gn in p_["geoms"]:
                cx += (f'<pair geom1="{gn}" geom2="tgt" condim="{int(c["condim"])}" '
                       f'friction="{fv((mu * f_, mu * f_, mt * f_, mr * f_, mr * f_))}" solref="{fv(c["solref"])}" '
                       f'solimp="{fv(c["solimp"])}"/>')
    # The finger sits on a stiff, heavy mount slide (across the pad, 1e6 N/m, 10 kg): a hand's pad slide is a dof deep in
    # a kinematic tree, where MuJoCo's dof_invweight0 (which scales its limit's soft-constraint force) is 1 / (pad mass +
    # armature); under a static body the slide would be a "simple" dof whose invweight0 omits the armature (16x stiffer
    # limit). Its motion under the rig's loads is < 1 um.
    xml = f"""<mujoco><compiler angle="radian" autolimits="true"/>{option(noslip, multiccd)}
<size memory="50M"/><default>{dflt}</default><asset>{assets}</asset>
<worldbody><body name="f" pos="0 0 0"><joint name="f_mount" type="slide" axis="0 1 0" armature="10" stiffness="1e6"
 damping="1e3"/><geom name="f_mount_g" type="sphere" size="0.002" pos="0 0 0.02" mass="0.01" contype="0" conaffinity="0"/>
{fx}</body>
<body name="plate" pos="0 0 {tz}" gravcomp="1">
<joint name="pz" type="slide" axis="0 0 1" armature="0.2" damping="2"/>
<joint name="px" type="slide" axis="1 0 0" armature="0.5"/>
<joint name="rz" type="hinge" axis="0 0 1" armature="2e-3"/>
{tgt}</body></worldbody>
<contact>{cx}</contact>
<actuator><motor name="push" joint="pz" ctrlrange="-100 100"/>
<position name="shear" joint="px" kp="0" kv="0"/><position name="twist" joint="rz" kp="0" kv="0"/></actuator>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    return m, mujoco.MjData(m), parts


def pad_hook(m, parts, material: dict | None = None):
    """The dynamic pads' runtime hook for a rig model (None for static pads); material: {body: factor} of its
    skin-material pairs."""
    from hoigenbench.sim.pads import runtime_hook
    parts = [p for p in (parts if isinstance(parts, (list, tuple)) else [parts]) if p is not None]
    return runtime_hook(m, parts, material) if parts else None


def mj_step_pads(m, d, hook) -> None:
    """mj_step with the dynamic pads' friction / patch updated from the state first (as env.physics_step)."""
    if hook is not None:
        hook.before_step(m, d)
    mujoco.mj_step(m, d)


def _servo(m, a: int, kp: float, kv: float) -> None:
    m.actuator_gainprm[a, 0] = kp
    m.actuator_biasprm[a, 1] = -kp
    m.actuator_biasprm[a, 2] = -kv


def press_slip_twist(finger, contact, condim, F, target="plane", obj="neutral", multiccd=True, noslip=0,
                     do_slip=True, do_twist=True, material: float | None = None):
    """(a) the contact patch after pressing with F; (b) the steady sliding force (servo dragging the plate at 5 mm/s)
    and the steady twist torque (servo turning it at 20 deg/s, du Bois de Dunilac 2023's protocol) under F."""
    m, d, parts = plate_rig(finger, contact, condim, target, obj, multiccd, noslip, material=material)
    hk = pad_hook(m, parts, {"plate": float(material)} if material is not None else None)
    fb = {m.body(i).id for i in range(m.nbody) if m.body(i).name.startswith("f")}
    pb = {m.body("plate").id}
    jx, jr = m.jnt_qposadr[m.joint("px").id], m.jnt_qposadr[m.joint("rz").id]
    d.ctrl[0] = F
    for _ in range(int(0.4 / DT)):
        mj_step_pads(m, d, hk)
    st = patch_stats(contacts(m, d, pb, fb))
    out = {"finger": finger, "contact": contact, "condim": condim, "F": F, "target": target, "obj": obj,
           "multiccd": multiccd, "noslip": noslip, **st}
    if parts is not None:
        out["pad_friction"] = parts.pads[0]["friction"]
        out["compression_mm"] = float(-d.qpos[m.jnt_qposadr[m.joint("f_pad_slide").id]] * 1e3)
        if hk is not None:
            from hoigenbench.sim.pads import pad_state
            ps = pad_state(m, d, parts)["f_pad"]
            out["pad_state"] = ps
            out["pad_friction"] = (ps["mu"], ps["mu_t_m"], 0.0)
    state = (d.qpos.copy(), d.qvel.copy(), d.time)

    def restore():
        d.qpos[:], d.qvel[:] = state[0], state[1]
        d.time = state[2]
        d.ctrl[1:] = 0.0
        if hk is not None:
            hk.reset(m, d)
        mujoco.mj_forward(m, d)

    def wrench():
        """(sum of normal forces, |friction along x|, |torque about z through the pad centre|) of the finger-plate
        contacts, from the contact wrenches (the drive's own forces do not enter)."""
        fn, fx, tz, f6 = 0.0, 0.0, 0.0, np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if not ((b1 in pb and b2 in fb) or (b2 in pb and b1 in fb)):
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fr = c.frame.reshape(3, 3)
            Fw, Tw = fr.T @ f6[:3], fr.T @ f6[3:]
            fn += f6[0]
            fx += Fw[0]
            tz += c.pos[0] * Fw[1] - c.pos[1] * Fw[0] + Tw[2]
        return fn, abs(fx), abs(tz)

    def drive(act: int, jadr: int, kp: float, kv: float, speed: float, T: float, which: int):
        """Stiff servo dragging the plate at `speed` for T s: friction / normal force during steady sliding (median
        over the last half; per contact the elliptic cone caps it, so this is the patch's limit), s per step."""
        restore()
        _servo(m, act, kp, kv)
        q0 = d.qpos[jadr]
        rows, t0 = [], time.perf_counter()
        for i in range(int(T / DT)):
            d.ctrl[act] = q0 + speed * (i + 1) * DT
            mj_step_pads(m, d, hk)
            w = wrench()
            rows.append(w[which] / max(w[0], 1e-9))
        wall = (time.perf_counter() - t0) / len(rows)
        _servo(m, act, 0.0, 0.0)
        return float(np.median(rows[len(rows) // 2:])), wall

    def creep(act: int, dadr: int, load: float, T: float = 0.6) -> float:
        """Plate speed (mean over the last third) under a constant load below the friction limit."""
        restore()
        _servo(m, act, 0.0, 0.0)
        m.actuator_biasprm[act, 0] = load
        vs = []
        for _ in range(int(T / DT)):
            mj_step_pads(m, d, hk)
            vs.append(d.qvel[dadr])
        m.actuator_biasprm[act, 0] = 0.0
        return float(np.mean(vs[2 * len(vs) // 3:]))

    if do_slip:      # 5 mm/s; creep at half the limit
        r, wall = drive(1, jx, 2e4, 100.0, 0.005, 1.0, 1)
        v = creep(1, m.jnt_dofadr[m.joint("px").id], 0.5 * r * F)
        out.update({"slip_ratio": r, "slip_force": r * F, "creep_mm_s_at_half": v * 1e3, "s_per_step_slip": wall})
    if do_twist:     # 20 deg/s (du Bois de Dunilac 2023); creep at half the limit
        r, wall = drive(2, jr, 50.0, 0.5, math.radians(20.0), 1.0, 2)
        w = creep(2, m.jnt_dofadr[m.joint("rz").id], 0.5 * r * F) if r > 1e-6 else 0.0
        out.update({"mu_rot_mm": r * 1e3, "twist_torque": r * F, "twist_creep_deg_s_at_half": math.degrees(w),
                    "s_per_step_twist": wall})
    return out


def _run(args):
    fn, kw = args
    return globals()[fn](**kw)


def pmap(fn: str, kws: list[dict]) -> list:
    if WORKERS <= 1:
        return [_run((fn, k)) for k in kws]
    with ProcessPoolExecutor(WORKERS) as ex:
        return list(ex.map(_run, [(fn, k) for k in kws]))


FORCES = (1.0, 2.0, 5.0, 10.0, 20.0)


def study_patch():
    """(a) contact points and effective patch radius vs normal force, per target and finger."""
    kws = []
    for target in TARGET:
        for finger, contact in (("cross5", "v2"), ("cross5", "v3"), ("cross7", "v3"), ("hex7", "v3"), ("grid9", "v3"),
                                ("hull", "v3"), ("flathull", "v3"), ("capsule", "v3")):
            for mc in ((False, True) if finger in ("hull", "flathull", "capsule") else (True,)):
                for F in FORCES:
                    kws.append(dict(finger=finger, contact=contact, condim=None, F=F, target=target, multiccd=mc,
                                    do_slip=False, do_twist=False))
    res = pmap("press_slip_twist", kws)
    lit = [{"F": F, "a_mm": cm.patch_radius(F) * 1e3, "area_mm2": cm.contact_area(F) * 1e6} for F in FORCES]
    record("patch", {"rows": res, "literature": {"source": "du Bois de Dunilac et al. 2023, J R Soc Interface "
                                                           "20:20220809 (A = 113.59 F^0.21 mm^2, glass)", "curve": lit}})
    for r in res:
        print(f"{r['target']:13s} {r['finger']:8s} {r['contact']} mccd={int(r['multiccd'])} F={r['F']:5.1f}: "
              f"points {r['points']}  r_eff {r['r_eff_mm']:.2f} mm  extent {r['extent_mm']:.1f} mm")
    return res


def study_slip():
    """(b) slip-onset force and twist torque vs normal force: finger x condim x multiccd x object side."""
    kws = []
    for finger in ("cross5", "cross7", "hex7", "grid9", "hull", "flathull", "capsule"):
        for condim in (3, 4, 6):
            for mc in ((False, True) if finger in ("flathull", "capsule") else (True,)):
                for obj in ("neutral", "props"):
                    for F in FORCES:
                        kws.append(dict(finger=finger, contact="v3", condim=condim, F=F, obj=obj, multiccd=mc))
    for F in FORCES:                                # body v2 as it is
        kws.append(dict(finger="cross5", contact="v2", condim=None, F=F, obj="props"))
        kws.append(dict(finger="hull", contact="v2", condim=None, F=F, obj="props"))
    res = pmap("press_slip_twist", kws)
    lit = {"mu_rot": {"source": "du Bois de Dunilac et al. 2023 (glass, 20 deg/s): mu_rot = 6.74 (+-1.31) F^-0.24 mm",
                      "curve": [{"F": F, "mu_rot_mm": cm.mu_rot_measured(F) * 1e3,
                                 "lo_mm": (cm.MU_ROT_FIT[0] - cm.MU_ROT_FIT_SD) * F ** cm.MU_ROT_FIT[1] * 1e3,
                                 "hi_mm": (cm.MU_ROT_FIT[0] + cm.MU_ROT_FIT_SD) * F ** cm.MU_ROT_FIT[1] * 1e3}
                                for F in FORCES]},
           "mu_rot_other": [{"source": "Kinoshita et al. 1997, J Neurophysiol 78:1619 (values not in the abstract: unverified)", "range_mm": [3.05, 10.11],
                             "note": "rayon to sandpaper"},
                            {"source": "Goodwin, Jenmalm & Johansson 1998, J Neurosci 18:10724", "value_mm": [5.4, 5.8],
                             "note": "index / thumb, grit surface, flat"}],
           "model_uniform_mu1": [{"F": F, "mu_rot_mm": cm.torsion_coefficient(1.0, cm.patch_radius(F)) * 1e3}
                                 for F in FORCES],
           "mu_slide": [{"source": "Andre et al. 2011 via Adams et al. 2013", "range": [0.8, 1.0], "F": 5.0,
                         "surface": "glass"},
                        {"source": "Andre et al. 2011 via Adams et al. 2013", "range": [1.1, 2.3], "F": 0.6,
                         "surface": "glass"},
                        {"source": "Seo & Armstrong 2009, Ergonomics 52:609", "range": [0.4, 0.6], "F": [1, 20],
                         "surface": "aluminium"},
                        {"source": "Buchholz et al. 1988, Ergonomics 31:317", "range": [0.27, 0.66], "F": [22, 39],
                         "surface": "7 materials, dry and moist"},
                        {"source": "Derler & Gerhardt 2012, Tribol Lett 45:1", "range": [0.5, 1.5],
                         "surface": "review: dry ~0.5, moist > 1"}]}
    record("slip_twist", {"rows": res, "literature": lit})
    for r in res:
        print(f"{r['finger']:8s} {r['contact']} condim={r['condim']} mccd={int(r['multiccd'])} {r['obj']:7s} "
              f"F={r['F']:5.1f}: pts {r['points']} slip {r['slip_force']:.2f} N (ratio {r['slip_ratio']:.2f}) "
              f"twist {r['twist_torque'] * 1e3:.2f} mN m (mu_rot {r['mu_rot_mm']:.2f} mm)")
    return res


# ---- (c) tripod twist on a cap-sized cylinder ------------------------------------------------------------------------
R_CAP, H_CAP, M_CAP = 0.0152, 0.016, 0.003


def quat_of(R) -> str:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return " ".join(f"{x:.9g}" for x in q)


def tripod_twist(finger, contact, condim, F, obj="props", alpha_deg=0.0, k_c=0.3, rate_deg=20.0, T=6.0,
                 noslip=0, multiccd=True):
    """Three fingers (tipped inward by alpha) on radial force-controlled slides pinch a cap on a hinge (an engaged
    thread) with F each; the rig turns at rate_deg against a torsion spring k_c on the cap: torque = k_c * cap angle,
    slip = rig angle - cap angle (as tests/test_pads_physics.py)."""
    a = math.radians(alpha_deg)
    fingers, acts, dflt, cx, assets = [], [], "", "", ""
    tparts = []
    for k in range(3):
        phi = 2 * math.pi * k / 3
        rh = np.array([math.cos(phi), math.sin(phi), 0.0])
        zh = np.array([0.0, 0.0, 1.0])
        xf = -math.cos(a) * zh - math.sin(a) * rh
        zf = math.cos(a) * rh - math.sin(a) * zh
        R = np.column_stack([xf, np.cross(zf, xf), zf])
        p = (R_CAP + 0.001) * rh + R_SKIN * zf + 0.1 * zh
        fx, dflt, c_, assets_, pp_ = finger_xml(f"f{k}", finger, contact, condim)
        tparts.append(pp_)
        cx += c_
        assets += assets_
        fingers.append(f'<body name="sl{k}" pos="{p[0]:.9g} {p[1]:.9g} {p[2]:.9g}" gravcomp="1">'
                       f'<joint name="sl{k}" type="slide" axis="{-rh[0]:.9g} {-rh[1]:.9g} 0" damping="4" armature="0.2"/>'
                       f'<body name="f{k}" quat="{quat_of(R)}" gravcomp="1">{fx}</body></body>')
        acts.append(f'<motor name="sq{k}" joint="sl{k}" ctrlrange="-100 100"/>')
    cap = (f'<body name="obj" pos="0 0 0.1"><joint name="obj_h" type="hinge" axis="0 0 1" stiffness="{k_c}" '
           f'armature="1e-5"/><geom name="obj_g" type="cylinder" size="{R_CAP} {H_CAP / 2}" mass="{M_CAP}" '
           f'{OBJ[obj]}/></body>')
    xml = f"""<mujoco><compiler angle="radian" autolimits="true"/>{option(noslip, multiccd)}
<size memory="50M"/><default>{dflt}</default><asset>{assets}</asset>
<worldbody><body name="rig" gravcomp="1"><joint name="rig" type="hinge" axis="0 0 1" damping="0.05" armature="0.005"/>
<geom type="sphere" size="0.003" pos="0 0 0.3" mass="0.05" contype="0" conaffinity="0"/>{"".join(fingers)}</body>
{cap}</worldbody><contact>{cx}</contact>
<actuator><position name="rig" joint="rig" kp="20" kv="0.5"/>{"".join(acts)}</actuator></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    hk = pad_hook(m, tparts)
    d.ctrl[1:4] = F
    for _ in range(250):
        mj_step_pads(m, d, hk)
    ob, ra, qa = m.body("obj").id, m.jnt_qposadr[m.joint("rig").id], m.jnt_qposadr[m.joint("obj_h").id]
    fb = {m.body(i).id for i in range(m.nbody) if m.body(i).name.startswith("f")}
    npts = patch_stats(contacts(m, d, {ob}, fb))["points"]
    r0, c0 = d.qpos[ra], d.qpos[qa]
    rows = []
    t0 = time.perf_counter()
    for i in range(int(T / DT)):
        d.ctrl[0] = math.radians(rate_deg) * i * DT
        mj_step_pads(m, d, hk)
        th = d.qpos[qa] - c0
        rows.append((k_c * th, math.degrees(d.qpos[ra] - r0 - th)))
        if rows[-1][1] > 15.0:
            break
    wall = (time.perf_counter() - t0) / max(1, len(rows))
    Rw = np.array(rows)
    i1 = np.nonzero(Rw[:, 1] > 1.0)[0]
    i12 = np.nonzero(Rw[:, 0] >= 0.12)[0]
    mu = 1.2 if contact == "v2" else (cm.mu_load(F) if finger == "ring9" else cm.MU_SKIN)
    return {"finger": finger, "contact": contact, "condim": condim, "F": F, "obj": obj, "alpha": alpha_deg,
            "noslip": noslip, "tau_at_1deg_slip": float(Rw[i1[0], 0]) if len(i1) else float(Rw[:, 0].max()),
            "slip_deg_at_0.12Nm": float(Rw[i12[0], 1]) if len(i12) else float("nan"),
            "tau_max": float(Rw[:, 0].max()), "coulomb": 3 * F * mu * R_CAP, "contact_points": npts,
            "s_per_step": wall}


def study_tripod():
    kws = []
    for F in (1.0, 2.0, 3.0, 4.0, 8.0):
        for finger, contact, condim, obj in (("cross5", "v2", None, "props"), ("cross5", "v3", None, "neutral"),
                                             ("cross7", "v3", None, "neutral"), ("cross7", "v3", None, "props"),
                                             ("cross7", "v3", 3, "neutral"), ("hex7", "v3", None, "neutral"),
                                             ("capsule", "v3", None, "neutral"), ("hull", "v3", None, "neutral")):
            for alpha in (0.0, 15.0):
                kws.append(dict(finger=finger, contact=contact, condim=condim, F=F, obj=obj, alpha_deg=alpha))
    res = pmap("tripod_twist", kws)
    record("tripod_rig", {"rows": res, "breakaway_Nm": 0.12, "running_Nm": 0.06, "R_cap_m": R_CAP})
    for r in res:
        print(f"tripod {r['finger']:8s} {r['contact']} condim={r['condim']} {r['obj']:7s} alpha={r['alpha']:4.0f} "
              f"F={r['F']:4.1f}: tau@1deg {r['tau_at_1deg_slip']:.3f} max {r['tau_max']:.3f} "
              f"(Coulomb {r['coulomb']:.3f}) pts {r['contact_points']}")
    return res




# ---- real hand (hoigenbench.sim.hand + pads): tripod on the cap, power grasp held 10 s -------------------------------
FLOOR = '<geom name="floor" type="plane" size="1 1 0.01" rgba="0.75 0.75 0.73 1" condim="4" friction="1 0.02 0.0001"/>'
HAND_VARIANTS = {
    # name: contact option, condim override, object side, extras (patches: contact_model.PATCHES; colliders: hull |
    # capsule; rigid_solref: solref of the rigid hand colliders, a test of priority's side effect)
    "v2": ("v2", None, "props", {}),
    "v3": ("v3", None, "neutral", {}),
    "v3_props": ("v3", None, "props", {}),
    "v3_condim6": ("v3", 6, "neutral", {}),
    "v3_sr004": ("v3", None, "props", {"rigid_solref": "0.004 1"}),
    "v3_patches": ("v3", None, "props", {"patches": True}),
    "v3_caps": ("v3", None, "props", {"colliders": "capsule"}),
    "v3_caps_patches": ("v3", None, "props", {"colliders": "capsule", "patches": True}),
    "v3_padc3": ("v3", None, "props", {"pad_condim": 3}),
    "v3_padimp": ("v3", None, "props", {"pad_solimp": (0.98, 0.998, 0.002)}),
    "v3_padmt10": ("v3", None, "props", {"pad_torsion": 0.01}),
    "v3_stiff": ("v3", None, "props", {"pad_solimp": (0.98, 0.998, 0.002), "rigid_solref": "0.004 1"}),
    "v3_softimp": ("v3", None, "props", {"pad_solimp": (0.95, 0.99, 0.001), "rigid_solref": "0.01 1"}),  # v2's values
    # contact v3's tips before 2026-11-13 (static 7-point long cross, linear spring, mu 1.0): the "before" of the
    # dynamic tips (load-dependent friction, progressive pulp, growing ring patch)
    "v3_static": ("v3", None, "neutral", {"tips": "static"}),
    "v3_caps_static": ("v3", None, "props", {"colliders": "capsule", "tips": "static"}),
}


def _test_module(name: str):
    """A private copy of tests/<name>.py (its own module object: the patches below must not leak into the module
    pytest collected, e.g. a tripod placement or a contact variant into tests/test_hand_grasp.py's own tests)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"_contact_study_{name}", ROOT / "tests" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hand_setup(variant: str, noslip: int, multiccd: bool):
    """Patch (a private copy of) tests/test_hand_grasp.py's builders for a contact variant; returns the module."""
    import re
    from hoigenbench.sim import hand as H
    thg = _test_module("test_hand_grasp")
    contact, condim, obj, extra = HAND_VARIANTS[variant]
    opt = {"contact": contact, "colliders": extra.get("colliders", "hull")}
    skin_v3 = dict(cm.HAND_SKIN_V3)
    pads_v3 = cm.pad_params("v3", tips=extra.get("tips", "dynamic"))
    if condim is not None:
        skin_v3["condim"] = str(condim)
        pads_v3["common"]["condim"] = condim
        if condim == 6:                 # with the rocking-moment rolling coefficients (contact_model docstring)
            mu, mt, _ = skin_v3["friction"].split()
            skin_v3["friction"] = f"{mu} {mt} {cm.rolling_coefficient(cm.A_TIP):.6g}"
            pads_v3["common"]["rolling_model"] = "rocking"

    if extra.get("pad_condim"):
        pads_v3["common"]["condim"] = extra["pad_condim"]
    if extra.get("pad_solimp"):
        pads_v3["common"]["solimp"] = extra["pad_solimp"]
    if extra.get("pad_torsion"):
        pads_v3["common"]["torsion_model"] = None
        pads_v3["common"]["friction"] = (cm.MU_SKIN, extra["pad_torsion"], 0.0)

    def build_hand(side, pads=True, **kw):
        saved = cm.PATCHES
        cm.PATCHES = bool(extra.get("patches", False))
        if SUBJECT is not None:
            kw.setdefault("subject", SUBJECT)
        try:
            hp = H.build_hand(side, pads=pads, options=opt, **kw)
        finally:
            cm.PATCHES = saved
        if contact == "v3":
            xml = hp.palm_children_xml
            if condim is not None:
                xml = re.sub(r'condim="\d" friction="[^"]+"',
                             f'condim="{skin_v3["condim"]}" friction="{skin_v3["friction"]}"', xml)
            if extra.get("rigid_solref"):
                xml = xml.replace(f'solref="{cm.HAND_SKIN_V3["solref"]}"', f'solref="{extra["rigid_solref"]}"')
            hp.palm_children_xml = xml
            hp.info["pad_params"] = pads_v3
        return hp

    class Sim(H.HandSim):
        def __init__(self, hands, **kw):
            kw.setdefault("option", H.SCENE_OPTION + f' noslip_iterations="{noslip}"')
            if kw.pop("floor", False):      # a floor with its own torsion (an object's ~3 cm base ring: (2/3) mu a =
                kw["extra_worldbody"] = (FLOOR + kw.get("extra_worldbody", ""))  # 0.02 m), whatever the object declares
            super().__init__(hands, **kw)
            if not multiccd:
                self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
    thg.build_hand = build_hand
    thg.HandSim = Sim
    thg.PROP = OBJ[obj]
    return thg


def segment_points(sim, obj_body: str) -> dict[str, int]:
    """Distinct contact points (> 0.05 N, merged within 0.5 mm) per hand segment (pads count as their anchor) on a body."""
    m, d = sim.model, sim.data
    ob = m.body(obj_body).id
    emap = {**{h: h for hh in sim.hands for h in hh.entity_map}}
    for pp in sim.pad_parts.values():
        emap.update({p["name"]: p["anchor"] for p in pp.pads})
    pts: dict[str, list] = {}
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if ob not in (b1, b2):
            continue
        other = m.body(b2 if b1 == ob else b1).name
        if not other.startswith(("Right", "Left")):
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        if f6[0] < 0.05:
            continue
        seg = emap.get(other, other).replace("RightHand", "") or "palm"
        lst = pts.setdefault(seg, [])
        if all(np.linalg.norm(c.pos - q) > 5e-4 for q in lst):
            lst.append(c.pos.copy())
    return {k: len(v) for k, v in sorted(pts.items())}


SEGMENTS = ["Thumb2", "Index2", "Index3", "Middle2", "Middle3", "Ring2", "Ring3", "Pinky2", "Pinky3", "palm"]
PALM_BODIES = ("RightHand", "RightHandIndex1", "RightHandMiddle1", "RightHandRing1", "RightHandPinky1")


def _static_copy(m, d, bodies) -> tuple[str, str]:
    """(worldbody geoms, assets) copying the colliding geoms of `bodies` (pose, shape, contact attributes) from a
    compiled model at its current pose: a static stand-in for one hand segment."""
    gx, ax = [], []
    T = {int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere", int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
         int(mujoco.mjtGeom.mjGEOM_MESH): "mesh", int(mujoco.mjtGeom.mjGEOM_BOX): "box"}
    bid = {m.body(b).id for b in bodies}
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in bid or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        t = T[int(m.geom_type[g])]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, d.geom_xmat[g])
        pose = f'pos="{_fv(d.geom_xpos[g])}" quat="{_fv(q)}"'
        attrs = (f'condim="{m.geom_condim[g]}" friction="{_fv(m.geom_friction[g])}" priority="{m.geom_priority[g]}" '
                 f'solref="{_fv(m.geom_solref[g])}" solimp="{_fv(m.geom_solimp[g][:3])}"')
        if t == "mesh":
            k = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            ax.append(f'<mesh name="m{g}" vertex="{_fv(V.ravel())}"/>')
            gx.append(f'<geom name="seg{g}" type="mesh" mesh="m{g}" {pose} {attrs}/>')
        else:
            gx.append(f'<geom name="seg{g}" type="{t}" size="{_fv(m.geom_size[g][:{"sphere": 1, "capsule": 2, "box": 3}[t]])}" '
                      f'{pose} {attrs}/>')
    return "".join(gx), "".join(ax)


def _fv(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.ravel(v))


def hand_segment_press(variant: str, target: str = "box", F: float = 5.0, tilt_deg: float = 0.0):
    """Each rigid segment (proximal / middle phalanges, thumb proximal phalanx, the palm region) of the resting open
    hand, copied as a static rig (its colliders and patch spheres, nothing else), gets a target pushed against its
    palmar side along the normal with F: a 24 x 16 mm box face (palm 40 x 30), or a 68 mm cylinder (16 / 30 mm long)
    whose axis lies across the segment, tilted tilt_deg about the segment's long axis. Contact points on the segment."""
    from hoigenbench.sim.hand import JOINTS, hand_geometry, palm_normal
    thg = _hand_setup(variant, 10, True)
    contact, _, obj, extra = HAND_VARIANTS[variant]
    hp = thg.build_hand("Right", pads=True)
    hsim = thg.HandSim([hp], wrist_pos={"Right": (0.0, 0.0, 0.0)}, pads=True, gravity=False)
    hsim.reset_pose({j["name"]: 0.0 for j in hp.joints}, relaxed=False)
    G = hand_geometry(None, "Right", True, None, colliders=extra.get("colliders", "hull"))
    P, fr = G["sk"]["P"], G["frames"]
    out = {}
    for seg in SEGMENTS:
        if seg == "palm":
            bodies = PALM_BODIES
            n = palm_normal(P)
            axis = (P[11] - P[0]) / np.linalg.norm(P[11] - P[0])
            c = P[0] + 0.55 * (P[11] - P[0])
            size = {"box": "0.02 0.015 0.005", "cyl68": "0.034 0.015"}[target]
        else:
            j = JOINTS.index(seg)
            bodies = (f"RightHand{seg}",)
            g = next(x for x in G["geoms"] if x.joint == j and x.type == "capsule")
            n = np.asarray(fr[3]["pad_normal"] if seg == "Thumb2" else fr[j]["n"], float)
            axis = (g.p1 - g.p0) / np.linalg.norm(g.p1 - g.p0)
            n = n - (n @ axis) * axis
            n /= np.linalg.norm(n)
            c = P[j] + 0.5 * (g.p0 + g.p1)
            size = {"box": "0.012 0.008 0.005", "cyl68": "0.034 0.008"}[target]
        c = c - P[0] + hsim.data.xpos[hsim.model.body("RightHand").id]
        geoms, assets = _static_copy(hsim.model, hsim.data, bodies)
        R = np.column_stack([axis, np.cross(-n, axis), -n])
        if tilt_deg:
            from scipy.spatial.transform import Rotation as Rot
            R = Rot.from_rotvec(axis * math.radians(tilt_deg)).as_matrix() @ R
        start = c + 0.05 * n                           # outside the segment, pushed in along -n
        shape = (f'<geom name="tgt_g" type="box" size="{size}" pos="0 0 -0.005" ' if target == "box" else
                 f'<geom name="tgt_g" type="cylinder" size="{size}" pos="0 0 -0.034" euler="1.5708 0 0" ')
        xml = f"""<mujoco><compiler angle="radian" autolimits="true"/>{option(10)}<size memory="20M"/><asset>{assets}</asset><worldbody>{geoms}
<body name="tgt" pos="{_fv(start)}" quat="{quat_of(R)}"><joint name="tz" type="slide" axis="0 0 1" armature="0.5" damping="20"/>
{shape}{OBJ["props"]} mass="0.05"/></body></worldbody>
<actuator><motor name="push" joint="tz" ctrlrange="-100 100"/></actuator></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        d.ctrl[0] = F
        for _ in range(600):
            mujoco.mj_step(m, d)
        st = patch_stats(contacts(m, d, {0}, {m.body("tgt").id}), min_frac=0.01)
        out[seg] = {"points": st["points"], "r_eff_mm": st["r_eff_mm"], "force": st["force"]}
    return {"variant": variant, "target": target, "F": F, "tilt_deg": tilt_deg, "segments": out,
            "mean_points": float(np.mean([v["points"] for v in out.values()]))}


# Tripod placement per hand (tripod_ik). tests/test_hand_grasp.py's TRIPOD pose and CAP_IN_HAND are a static IK on
# c000's hull hand. On other hands they miss: with c000's capsule colliders the thumb swings past the cap on the squeeze
# (its pad ends 32 mm from the cap axis; the pinch is index + middle only, 37 N, and the cap lags 2 deg at 0.06 N m:
# W3's "capsule tripod" number was this, not friction); on SMPL-X neutral's longer hand (19.3 vs 18.4 cm) only the
# index pad reaches the cap (thumb pad 33 mm off the axis, 38 mm above it) and the real cap never turns.
TRIPOD_R = 0.0152                  # cap radius (bottle.py)
TRIPOD_SEP_DEG = 70.0              # index-middle pad separation round the cap: ~ one finger width (17 mm) on its 15 mm
                                   # radius; the thumb pad opposite their bisector (three-jaw chuck)
TRIPOD_W_NORMAL = 0.01             # m-equivalent weight of a pad normal not facing the cap axis (per unit of n.u + 1)
TRIPOD_W_REG = 0.003               # m per rad of departure from test_hand_grasp's TRIPOD angles (regulariser)
TRIPOD_W_CLOSE = 0.0               # m per rad of each pad's squeeze direction off the cap axis (2026-11-13, off): run_tripod
                                   # squeezes by adding `margin` to the digits' flexions; in the earlier pose c000's thumb
                                   # pad then moved ~40 deg off the inward normal, so it stayed on the cap wall only with
                                   # mu >= ~0.9 (it slid off at 7 N with the load-dependent pad friction, mu 0.82).
                                   # The thumb's flexions move its pad 74-83 deg off the normal from any reachable
                                   # placement (0.004: 74 deg; 0.01: 48 deg with the pad 1.6 mm off the wall), so the
                                   # term stays off; info["pads"][i]["squeeze_off_normal_deg"] reports the angle
TRIPOD_CLOSE_IDX = (0, 3, 4, 5, 7, 8, 10)     # thumb cmc / mcp / ip flexion, index mcp / pip, middle mcp / pip


def tripod_ik(thg, sep_deg: float = TRIPOD_SEP_DEG, w_close: float = TRIPOD_W_CLOSE) -> tuple[dict, np.ndarray, dict]:
    """(TRIPOD pose, CAP_IN_HAND, info) for the hand `thg.build_hand` makes (with pads): thumb, index and middle tip
    pad faces on the cap's side wall (radius TRIPOD_R) at mid-skirt height, pad normals toward the cap axis (the palm
    normal, the hand pointing down at the cap), index / middle sep_deg apart with the thumb opposite them; least
    squares over the 11 joint angles of the three digits and the cap centre, near test_hand_grasp's pose, inside the
    joint ranges (3 deg margin; the flexions 0.3 rad below their tops so that the squeeze stays in range); w_close > 0:
    the squeeze (the digits' flexions increased, as run_tripod does) moves each pad toward the cap axis, not along or
    around the wall (weight per rad of its direction off the inward normal)."""
    from scipy.optimize import least_squares
    from hoigenbench.sim.hand import DIP_COEF, FREE_RATIO
    hp = thg.build_hand("Right", pads=True)
    sim = thg.HandSim([hp], pads=True, wrist_pos={"Right": (0.0, 0.0, 0.3)})
    m, d = sim.model, sim.data
    names = ["R_thumb_cmc_flex", "R_thumb_cmc_abd", "R_thumb_cmc_opp", "R_thumb_mcp_flex", "R_thumb_ip_flex",
             "R_index_mcp_flex", "R_index_mcp_abd", "R_index_pip_flex", "R_middle_mcp_flex", "R_middle_mcp_abd",
             "R_middle_pip_flex"]
    curl_k = 1 + DIP_COEF * FREE_RATIO
    base = dict(thg.TRIPOD)
    x0 = np.array([base[n] if not n.endswith("pip_flex") else base[n.replace("pip_flex", "curl")] / curl_k
                   for n in names] + list(thg.CAP_IN_HAND))
    lo, hi = [], []
    for n in names:
        r = m.jnt_range[m.joint(n).id]
        top = r[1] - (0.3 if n.endswith(("flex",)) and "abd" not in n else 0.0)
        lo.append(r[0] + np.radians(3))
        hi.append(max(top - np.radians(3), r[0] + np.radians(6)))
    lo, hi = np.r_[lo, x0[-3:] - 0.05], np.r_[hi, x0[-3:] + 0.05]
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
    hb = m.body("RightHand").id
    pads = ["RightHandThumb3_pad", "RightHandIndex4_pad", "RightHandMiddle4_pad"]
    pid = [m.body(b).id for b in pads]

    def pose(x):
        q = dict(base)
        for n, v in zip(names, x[:11]):
            if n.endswith("pip_flex"):         # the curl target, and its free-motion pip / dip (HandSim.reset_pose
                q[n.replace("pip_flex", "curl")] = v * curl_k      # lets the relaxed pose's pip / dip win otherwise)
                q[n] = v
                q[n.replace("pip", "dip")] = FREE_RATIO * v
            else:
                q[n] = v
        return q

    def fk(x):
        sim.reset_pose(pose(x))
        Rh, ph = d.xmat[hb].reshape(3, 3), d.xpos[hb]
        return [(Rh.T @ (d.xpos[i] - ph), Rh.T @ d.xmat[i].reshape(3, 3)[:, 2]) for i in pid]

    def close_angles(x, P0):
        """Per pad: angle (rad) between its squeeze displacement and the inward normal of the cap wall."""
        x2 = np.array(x, float)
        x2[list(TRIPOD_CLOSE_IDX)] += 0.05
        out = []
        for (f0, _), (f1, _) in zip(P0, fk(x2)):
            r = f0[:2] - x[11:13]
            u = r / max(float(np.linalg.norm(r)), 1e-9)
            v = f1 - f0
            inward = -float(v[:2] @ u)
            side = math.hypot(float(v[0] * u[1] - v[1] * u[0]), float(v[2]))
            out.append(math.atan2(side, inward))
        return out

    def resid(x):
        c = x[11:]
        out, ang = [], []
        P0 = fk(x)
        for f, n in P0:
            r = f[:2] - c[:2]
            rho = float(np.linalg.norm(r))
            u = r / max(rho, 1e-9)
            out += [rho - TRIPOD_R, f[2] - c[2], TRIPOD_W_NORMAL * (n[:2] @ u + 1.0), TRIPOD_W_NORMAL * n[2]]
            ang.append(math.atan2(u[1], u[0]))
        if w_close > 0:
            out += [w_close * a for a in close_angles(x, P0)]
            fk(x)
        wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
        t, i_, m_ = ang
        bis = math.atan2(math.sin(i_) + math.sin(m_), math.cos(i_) + math.cos(m_))
        out += [TRIPOD_R * (abs(wrap(i_ - m_)) - math.radians(sep_deg)), TRIPOD_R * wrap(t - bis - math.pi)]
        out += list(TRIPOD_W_REG * (x[:11] - x0[:11]))
        return np.array(out)

    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=np.r_[np.full(11, 0.1), np.full(3, 0.01)], max_nfev=400)
    x = sol.x
    rows = []
    for b, (f, n) in zip(pads, fk(x)):
        r = f[:2] - x[11:13]
        rows.append({"pad": b, "rho_mm": round(float(np.linalg.norm(r)) * 1e3, 2),
                     "dz_mm": round(float(f[2] - x[13]) * 1e3, 2),
                     "angle_deg": round(math.degrees(math.atan2(r[1], r[0])), 1),
                     "n_dot_u": round(float(n[:2] @ r / np.linalg.norm(r)), 3)})
    ca = close_angles(x, fk(x))
    for row, a_ in zip(rows, ca):
        row["squeeze_off_normal_deg"] = round(math.degrees(a_), 1)
    info = {"cost": float(sol.cost), "pads": rows, "angles_deg": {n: round(math.degrees(v), 2) for n, v in
                                                                  zip(names, x[:11])},
            "cap_in_hand": [round(float(v), 5) for v in x[11:]], "w_close": w_close}
    return pose(x), np.array(x[11:]), info


def hand_tripod(variant: str, noslip: int = 0, multiccd: bool = True, margin: float = 0.3, ik: bool = False):
    """tests/test_hand_grasp.py's tripod on a cap-sized cylinder on a 1 N m/rad torsion spring (turn 40 deg): torque
    transmitted while the cap lags < 2 deg; and the real threaded cap (static bottle, wrist turned 60 deg). ik: place
    the tripod for this hand (tripod_ik) instead of test_hand_grasp's c000 placement (always, with a SUBJECT)."""
    thg = _hand_setup(variant, noslip, multiccd)
    ik = ik or SUBJECT is not None
    ik_info = None
    if ik:
        thg.TRIPOD, thg.CAP_IN_HAND, ik_info = tripod_ik(thg)
    t0 = time.perf_counter()
    r, a0, forces, comp = thg.run_tripod(True, "spring", margin=margin, turn_deg=40)
    wall = time.perf_counter() - t0
    slip = r[:, 0] - (r[:, 1] - a0)
    torque = np.radians(r[:, 1])
    ok = slip < 2.0
    out = {"variant": variant, "noslip": noslip, "multiccd": multiccd, "margin": margin,
           "tau_slip_lt_2deg": float(torque[ok].max()) if ok.any() else 0.0,
           "pinch_N": {k.replace("RightHand", ""): float(v) for k, v in forces.items()},
           "pinch_sum_N": float(sum(forces.values())), "wall_s": wall}
    rb, a0b, fb, _ = thg.run_tripod(True, "bottle", margin=0.1, turn_deg=60)
    out["real_cap_turned_deg"] = float(rb[-1, 1] - a0b)
    out["real_cap_pinch_N"] = {k.replace("RightHand", ""): float(v) for k, v in fb.items()}
    mu = 1.2 if variant == "v2" else cm.MU_SKIN
    out["coulomb_Nm"] = mu * out["pinch_sum_N"] * 0.0152
    out["placement"] = "tripod_ik" if ik else "test_hand_grasp (c000 hull hand)"
    if ik_info is not None:
        out["ik"] = ik_info
    return out


def hand_power_hold(variant: str, noslip: int = 0, multiccd: bool = True, T_hold: float = 10.0, mass: float = 0.28):
    """tests/test_hand_grasp.py's power grasp on a 68 mm cylinder (lift 10 cm), then held T_hold s: slip of the
    cylinder in the hand frame (mm) over time, rotation, and the cost per step while held."""
    thg = _hand_setup(variant, noslip, multiccd)
    thg.M_CYL = mass
    p = thg.POWER
    sim, hp, wrist = thg.power_scene(True)
    m, d = sim.model, sim.data
    hid, cid = m.body("RightHand").id, m.body("cyl").id
    F = thg.FINGERS
    OPEN = {**p["open"], **{f"R_{f}_mcp_flex": 0.0 for f in F}, **{f"R_{f}_curl": 0.0 for f in F}}
    sim.reset_pose(OPEN)
    sim.step(200)

    def palm_force():
        return sum(sim.contact_forces("cyl").get(b, 0.0) for b in thg.palm_bodies() | {"RightHand_pad_thenar",
                                                                                       "RightHand_pad_hypothenar"})
    n = int(1.0 / m.opt.timestep)
    p0 = d.mocap_pos[0].copy()
    for i in range(n):
        d.mocap_pos[0] = p0 + np.array([0, (p["approach"] + 0.04) * (i + 1) / n, 0])
        sim.step()
        if palm_force() > 0.5:
            break
    SHAPE = {**OPEN, **p["shape"]}
    MID = {**SHAPE, **{f"R_{f}_mcp_flex": math.radians(p["mcp1"]) for f in F}, **{f"R_{f}_curl": p["curl1"] for f in F}}
    FCLOSE = {**MID, **{f"R_{f}_mcp_flex": math.radians(90) for f in F}, **{f"R_{f}_curl": 2.82 for f in F}}
    CLOSE = {**FCLOSE, **p["close"]}
    sim.ramp(0.4, SHAPE)
    sim.ramp(0.5, MID)
    sim.ramp(0.6, FCLOSE)
    sim.ramp(0.6, CLOSE)
    sim.step(250)
    hold = dict(CLOSE)
    for a in hp.actuators:
        n_ = a["name"]
        if "_flex" in n_ or "_curl" in n_ or "_opp" in n_:
            hold[n_] = (sim.q(a["target"]) if a["kind"] == "joint" else sim.tendon(a["target"])) + p["margin"]
    sim.ramp(0.3, hold)
    cover, grip, by = thg.wrap_report(sim)
    seg_pts = segment_points(sim, "cyl")

    def rel():
        Rh = d.xmat[hid].reshape(3, 3)
        return Rh.T @ (d.xpos[cid] - d.xpos[hid]), Rh.T @ d.xmat[cid].reshape(3, 3)
    z0 = d.xpos[cid, 2]
    r0, R0 = rel()
    sim.ramp(1.0, hold, mocap={"Right": (d.mocap_pos[0] + [0, 0, 0.10], None)})
    r1, _ = rel()
    trace = []
    t0 = time.perf_counter()
    steps = int(T_hold / m.opt.timestep)
    for i in range(steps):
        sim.step()
        if (i + 1) % 250 == 0:
            r, R = rel()
            ax = R0[:, 2]
            trace.append({"t": (i + 1) * m.opt.timestep, "slip_mm": float(np.linalg.norm(r - r1) * 1e3),
                          "axial_mm": float(abs((r - r1) @ ax) * 1e3)})
    wall = (time.perf_counter() - t0) / steps
    r2, R2 = rel()
    from scipy.spatial.transform import Rotation
    held = thg.wrap_report(sim)
    ncon = d.ncon
    pen = max([-d.contact[i].dist for i in range(d.ncon)
               if cid in (m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2])
               and 0 not in (m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2])] or [0.0])
    return {"variant": variant, "noslip": noslip, "multiccd": multiccd, "mass": mass, "cover_deg": cover,
            "grip_N": grip, "lift_m": float(d.xpos[cid, 2] - z0), "slip_lift_mm": float(np.linalg.norm(r1 - r0) * 1e3),
            "slip_hold_mm": float(np.linalg.norm(r2 - r1) * 1e3),
            "axial_hold_mm": float(abs((r2 - r1) @ R0[:, 2]) * 1e3),
            "rot_deg": float(np.degrees(Rotation.from_matrix(R0.T @ R2).magnitude())),
            "held_N": held[1], "s_per_step_hold": wall, "ncon": ncon, "max_penetration_mm": pen * 1e3,
            "wrap_points": seg_pts, "wrap_points_total": int(sum(seg_pts.values())),
            "trace": trace}


def hand_stability(variant: str, noslip: int = 10, mass: float = 0.4):
    """tests/test_hand_grasp.py's power grasp (as hand_power_hold) holding a 68 mm cylinder, then (a) a swing: the wrist
    moved 0.2 m at 2 m/s and stopped dead, held 0.5 s; (b) an impact: lowered at 1 m/s until the cylinder strikes the
    floor (0.15 s), held 0.5 s; (c) a full-effort squeeze: every flexion / opposition target at the top of its range,
    1 s. Per phase: finite, MuJoCo warnings, peak / settled (last 0.3 s RMS) speeds of the pad dofs (jitter), pad
    compression, penetration, the cylinder's slip in the hand."""
    import mujoco as mj
    thg = _hand_setup(variant, noslip, True)
    thg.M_CYL = mass
    p = thg.POWER
    sim, hp, wrist = thg.power_scene(True)
    m, d = sim.model, sim.data
    hid, cid = m.body("RightHand").id, m.body("cyl").id
    F = thg.FINGERS
    OPEN = {**p["open"], **{f"R_{f}_mcp_flex": 0.0 for f in F}, **{f"R_{f}_curl": 0.0 for f in F}}
    sim.reset_pose(OPEN)
    sim.step(200)

    def palm_force():
        return sum(sim.contact_forces("cyl").get(b, 0.0) for b in thg.palm_bodies() | {"RightHand_pad_thenar",
                                                                                       "RightHand_pad_hypothenar"})
    n = int(1.0 / m.opt.timestep)
    p0 = d.mocap_pos[0].copy()
    for i in range(n):
        d.mocap_pos[0] = p0 + np.array([0, (p["approach"] + 0.04) * (i + 1) / n, 0])
        sim.step()
        if palm_force() > 0.5:
            break
    SHAPE = {**OPEN, **p["shape"]}
    MID = {**SHAPE, **{f"R_{f}_mcp_flex": math.radians(p["mcp1"]) for f in F}, **{f"R_{f}_curl": p["curl1"] for f in F}}
    FCLOSE = {**MID, **{f"R_{f}_mcp_flex": math.radians(90) for f in F}, **{f"R_{f}_curl": 2.82 for f in F}}
    CLOSE = {**FCLOSE, **p["close"]}
    for T_, q_ in ((0.4, SHAPE), (0.5, MID), (0.6, FCLOSE), (0.6, CLOSE)):
        sim.ramp(T_, q_)
    sim.step(250)
    hold = dict(CLOSE)
    for a in hp.actuators:
        n_ = a["name"]
        if "_flex" in n_ or "_curl" in n_ or "_opp" in n_:
            hold[n_] = (sim.q(a["target"]) if a["kind"] == "joint" else sim.tendon(a["target"])) + p["margin"]
    sim.ramp(0.3, hold)
    sim.ramp(1.0, hold, mocap={"Right": (d.mocap_pos[0] + [0, 0, 0.10], None)})
    pad_j = [j for j in range(m.njnt) if "_pad" in m.body(m.jnt_bodyid[j]).name]
    pad_d = np.array([m.jnt_dofadr[j] for j in pad_j])
    slide_q = np.array([m.jnt_qposadr[j] for j in pad_j if m.joint(j).name.endswith("_slide")])

    def rel():
        Rh = d.xmat[hid].reshape(3, 3)
        return Rh.T @ (d.xpos[cid] - d.xpos[hid])

    def run_phase(name, steps, drive):
        r0 = rel()
        sp, comp, pen = [], 0.0, 0.0
        w0 = {w: int(d.warning[w].number) for w in range(len(d.warning))}
        for i in range(steps):
            drive(i)
            sim.step()
            sp.append(np.abs(d.qvel[pad_d]).copy())
            comp = max(comp, float((-d.qpos[slide_q]).max()))
            for k in range(d.ncon):
                c = d.contact[k]
                if cid in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]) and 0 not in (m.geom_bodyid[c.geom1],
                                                                                          m.geom_bodyid[c.geom2]):
                    pen = max(pen, -c.dist)
        S = np.array(sp)
        tail = S[-int(0.3 / m.opt.timestep):]
        warn = {mj.mjtWarning(w).name: int(d.warning[w].number) - w0[w] for w in range(len(d.warning))
                if int(d.warning[w].number) > w0[w]}
        return {"phase": name, "finite": bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()),
                "warnings": warn, "pad_qvel_peak": float(S.max()), "pad_qvel_rms_settled": float(np.sqrt((tail ** 2).mean())),
                "pad_compression_max_mm": comp * 1e3, "penetration_max_mm": pen * 1e3,
                "slip_mm": float(np.linalg.norm(rel() - r0) * 1e3), "cyl_z_m": float(d.xpos[cid, 2])}

    dt = m.opt.timestep
    out = {"variant": variant, "mass": mass, "phases": []}
    base = d.mocap_pos[0].copy()
    ns = int(0.1 / dt)

    def swing(i):
        if i < ns:
            d.mocap_pos[0] = base + np.array([0.2 * (i + 1) / ns, 0.0, 0.0])
    out["phases"].append(run_phase("swing_2m_s_stop", ns + int(0.5 / dt), swing))
    base2 = d.mocap_pos[0].copy()
    ni = int(0.15 / dt)

    def impact(i):
        if i < ni:
            d.mocap_pos[0] = base2 - np.array([0.0, 0.0, 0.15 * (i + 1) / ni])
    out["phases"].append(run_phase("impact_1m_s", ni + int(0.5 / dt), impact))
    full = {a["name"]: a["ctrlrange"][1] for a in hp.actuators
            if "_flex" in a["name"] or "_curl" in a["name"] or "_opp" in a["name"]}
    sim.set_targets(full)
    out["phases"].append(run_phase("full_grip_1s", int(1.0 / dt), lambda i: None))
    return out


def study_stability2():
    """hand_stability for the dynamic tips and the static tips (capsule colliders, as preset v3) -> stability2.json."""
    res = pmap("hand_stability", [dict(variant=v) for v in ("v3_caps", "v3_caps_static")])
    record("stability2", {"subject": SUBJECT or "clinicians/v2/c000", "rows": res,
                          "integrator": "implicitfast (scene and rigs); the pad slide's progressive pulp is its joint "
                                        "limit, a soft constraint solved with the contacts (refsafe tc 14.5 ms >= 2 dt); "
                                        "its joint spring (87 N/m) is explicit, omega dt = 0.10"})
    for r in res:
        for ph in r["phases"]:
            print(f"stability {r['variant']:15s} {ph['phase']:16s}: finite {ph['finite']}, warnings {ph['warnings']}, pad "
                  f"qvel peak {ph['pad_qvel_peak']:.3f} settled rms {ph['pad_qvel_rms_settled']:.4f}, comp max "
                  f"{ph['pad_compression_max_mm']:.2f} mm, pen {ph['penetration_max_mm']:.2f} mm, slip {ph['slip_mm']:.2f} mm")


def study_hand():
    kws_t, kws_p = [], []
    for v in ("v2", "v3", "v3_condim6"):
        for ns in (0, 10):
            kws_t.append(dict(variant=v, noslip=ns))
            kws_p.append(dict(variant=v, noslip=ns))
    for v in ("v3_sr004", "v3_patches", "v3_caps", "v3_caps_patches"):
        kws_t.append(dict(variant=v, noslip=10))
        kws_p.append(dict(variant=v, noslip=10))
    kws_t.append(dict(variant="v3", noslip=10, multiccd=False))
    kws_p.append(dict(variant="v3", noslip=10, multiccd=False))
    kws_p.append(dict(variant="v2", noslip=10, multiccd=False))
    for v in ("v2", "v3", "v3_sr004", "v3_patches", "v3_caps", "v3_caps_patches"):   # the probe's 400 g, v2 hand
        kws_p.append(dict(variant=v, noslip=10, mass=0.4))
    tri = pmap("hand_tripod", kws_t)
    pw = pmap("hand_power_hold", kws_p)
    record("hand", {"tripod": tri, "power_hold": pw, "breakaway_Nm": 0.12})
    for r in tri:
        print(f"tripod {r['variant']:15s} noslip {r['noslip']:2d} mccd {int(r['multiccd'])}: tau(slip<2deg) "
              f"{r['tau_slip_lt_2deg']:.3f} N m, pinch sum {r['pinch_sum_N']:.1f} N (Coulomb {r['coulomb_Nm']:.3f}), real "
              f"cap turned {r['real_cap_turned_deg']:.1f}/60 deg")
    for r in pw:
        print(f"power {r['variant']:15s} {r['mass']:.2f} kg noslip {r['noslip']:2d} mccd {int(r['multiccd'])}: pen "
              f"{r['max_penetration_mm']:.2f} mm, cover {r['cover_deg']:.0f} grip {r['grip_N']:.0f} N, lift "
              f"{r['lift_m'] * 1e3:.0f} mm, slip lift {r['slip_lift_mm']:.2f} hold(10 s) {r['slip_hold_mm']:.2f} (axial "
              f"{r['axial_hold_mm']:.2f}) mm, rot {r['rot_deg']:.1f} deg, {r['s_per_step_hold'] * 1e3:.2f} ms/step, ncon "
              f"{r['ncon']}, wrap points {r['wrap_points_total']} {r['wrap_points']}")


C2_FORCES = (0.6, 1.0, 2.0, 4.0, 5.0, 10.0, 20.0)


def study_contact2():
    """Fingertip contact, 2026-11-13 (nonlinear pads and force-dependent torsion): contact v3's dynamic tip ("ring9")
    against its static tip before ("cross7"): (1) plate rig: compression,
    contact points / area, sliding ratio, torsion, creep at C2_FORCES, flat plate; contact points on the cap's side wall
    (along) and a bottle (across); (2) the force-controlled tripod rig (cap on a spring); (3) the real hand (capsule
    colliders, as preset v3), noslip 10: tripod_ik + real cap, 10 s power hold at 0.28 / 0.4 kg -> contact2.json."""
    part = OUT / "contact2.partial.json"
    prev = json.loads(part.read_text()) if part.exists() else {}
    if prev.get("subject") != (SUBJECT or "clinicians/v2/c000"):
        prev = {"subject": SUBJECT or "clinicians/v2/c000"}

    def phase(key, fn, kws):
        if key not in prev:
            prev[key] = pmap(fn, kws)
            for r in prev[key]:
                if isinstance(r, dict):
                    r.pop("trace", None)
            OUT.mkdir(parents=True, exist_ok=True)
            part.write_text(json.dumps(prev, indent=1, default=float))
        return prev[key]

    rig = phase("rig", "press_slip_twist", [dict(finger=f, contact="v3", condim=None, F=F) for f in ("ring9", "cross7")
                                            for F in C2_FORCES])
    curved = phase("curved", "press_slip_twist", [dict(finger=f, contact="v3", condim=None, F=F, target=t,
                                                       do_slip=False, do_twist=False)
                                                  for f in ("ring9", "cross7") for t in ("cyl15_along", "cyl34_across")
                                                  for F in (1.0, 5.0)])
    tri = phase("tripod_rig", "tripod_twist", [dict(finger=f, contact="v3", condim=None, F=F, obj="neutral")
                                               for f in ("ring9", "cross7") for F in (1.0, 2.0, 4.0, 8.0)])
    hand_t = phase("hand_tripod", "hand_tripod", [dict(variant=v, noslip=10, ik=True)
                                                  for v in ("v3_caps", "v3_caps_static")])
    hand_p = phase("hand_hold", "hand_power_hold", [dict(variant=v, noslip=10, mass=ms)
                                                    for v in ("v3_caps", "v3_caps_static") for ms in (0.28, 0.4)])
    lit = {"mu_rot": [{"F": F, "mu_rot_mm": cm.mu_rot_measured(F) * 1e3,
                       "lo_mm": (cm.MU_ROT_FIT[0] - cm.MU_ROT_FIT_SD) * F ** cm.MU_ROT_FIT[1] * 1e3,
                       "hi_mm": (cm.MU_ROT_FIT[0] + cm.MU_ROT_FIT_SD) * F ** cm.MU_ROT_FIT[1] * 1e3} for F in C2_FORCES],
           "area_mm2": [{"F": F, "area_mm2": cm.contact_area(F) * 1e6} for F in C2_FORCES],
           "model": {"mu_load": {F: cm.mu_load(F) for F in C2_FORCES},
                     "torsion_target_mm": {F: cm.pad_torsion_target(F) * 1e3 for F in C2_FORCES}}}
    for r in hand_p:
        r.pop("trace", None)
    record("contact2", {"subject": SUBJECT or "clinicians/v2/c000", "pad_mm": [PAD_L * 1e3, PAD_W * 1e3],
                        "rig": rig, "curved": curved, "tripod_rig": tri, "hand_tripod": hand_t, "hand_hold": hand_p,
                        "literature": lit, "breakaway_Nm": 0.12})
    for r in rig:
        print(f"c2 rig {r['finger']} F={r['F']:5.2f}: comp {r.get('compression_mm', float('nan')):.2f} mm, pts "
              f"{r['points']}, area {math.pi * r['r_eff_mm'] ** 2:.0f} mm^2, slip {r['slip_ratio']:.3f}, mu_rot "
              f"{r['mu_rot_mm']:.2f} mm, creep {r['creep_mm_s_at_half']:.3f} mm/s, twist creep "
              f"{r['twist_creep_deg_s_at_half']:.2f} deg/s")
    for r in curved:
        print(f"c2 curved {r['finger']} {r['target']} F={r['F']:4.1f}: pts {r['points']}")
    for r in tri:
        print(f"c2 tripod rig {r['finger']} F={r['F']:4.1f}: tau@1deg {r['tau_at_1deg_slip']:.3f}, max {r['tau_max']:.3f} "
              f"(Coulomb {r['coulomb']:.3f}) N m, pts {r['contact_points']}")
    for r in hand_t:
        print(f"c2 hand tripod {r['variant']}: tau(slip<2deg) {r['tau_slip_lt_2deg']:.3f} N m, pinch "
              f"{r['pinch_sum_N']:.1f} N {({k: round(v, 1) for k, v in r['pinch_N'].items() if v > 1})}, real cap "
              f"{r['real_cap_turned_deg']:.1f}/60 deg, thumb squeeze off normal "
              f"{[p.get('squeeze_off_normal_deg') for p in r['ik']['pads']]}")
    for r in hand_p:
        print(f"c2 hold {r['variant']} {r['mass']:.2f} kg: slip {r['slip_hold_mm']:.3f} mm (axial "
              f"{r['axial_hold_mm']:.3f}), lift {r['lift_m'] * 1e3:.0f} mm, slip in lift {r['slip_lift_mm']:.2f} mm, grip "
              f"{r['grip_N']:.0f} N, pen {r['max_penetration_mm']:.2f} mm, {r['s_per_step_hold'] * 1e3:.3f} ms/step")


def study_tripod_ik():
    """The real-hand tripod with the placement solved for the hand (tripod_ik): c000's hull and capsule hands, v2 / v3
    contact (with a SUBJECT, study_hand already places every tripod this way) -> hand_tripod_ik.json."""
    kws = [dict(variant=v, noslip=ns, ik=True) for v in ("v2", "v3", "v3_caps") for ns in (0, 10)]
    tri = pmap("hand_tripod", kws)
    record("hand_tripod_ik", {"tripod": tri, "breakaway_Nm": 0.12, "placement": "tripod_ik"})
    for r in tri:
        print(f"tripod(ik) {r['variant']:8s} noslip {r['noslip']:2d}: tau(slip<2deg) {r['tau_slip_lt_2deg']:.3f} N m, "
              f"pinch sum {r['pinch_sum_N']:.1f} N (Coulomb {r['coulomb_Nm']:.3f}), real cap turned "
              f"{r['real_cap_turned_deg']:.1f}/60 deg, pads {[(p['pad'][9:], p['rho_mm']) for p in r['ik']['pads']]}")


def study_segments():
    kws = [dict(variant=v, target=t, tilt_deg=tl) for tl in (0.0, 10.0) for t in ("box", "cyl68")
           for v in ("v3", "v3_patches", "v3_caps", "v3_caps_patches")]
    res = pmap("hand_segment_press", kws)
    record("segments", {"rows": res, "note": "each segment copied as a static rig, a segment-sized target pressed on "
                                             "its palmar side with 5 N; contact points per segment"})
    for r in res:
        print(f"segments {r['target']:5s} tilt {r['tilt_deg']:4.0f} {r['variant']:15s}: "
              f"{ {k: x['points'] for k, x in r['segments'].items()} } mean {r['mean_points']:.2f}")


def noslip_free(condim: int, mt: float, mr: float, noslip: int, offset: float, F: float = 20.0, T: float = 2.0):
    """A free 0.3 kg box pinched by two fingertip spheres (force-controlled, F each) with the pinch axis `offset` from
    the COM (gravity torque 2.94 N x offset about it, resisted by torsional friction only): drop (mm) and rotation
    (deg) in T s."""
    g = (f'<geom type="sphere" size="0.0065" condim="{condim}" friction="1 {mt} {mr}" solref="0.01 1" '
         f'solimp="0.95 0.99 0.001" mass="0.01"/>')
    xml = f"""<mujoco>{option(noslip)}<worldbody>
<body name="a" pos="-0.0265 0 0.1"><joint name="ja" type="slide" axis="1 0 0" armature="0.2" damping="4"/>{g}</body>
<body name="b" pos="0.0265 0 0.1"><joint name="jb" type="slide" axis="-1 0 0" armature="0.2" damping="4"/>{g}</body>
<body name="obj" pos="0 0 0.1"><freejoint/><geom type="box" size="0.02 0.05 0.02" pos="0 {offset} 0" {OBJ["neutral"]}
 mass="0.3"/></body></worldbody><actuator><motor joint="ja"/><motor joint="jb"/></actuator></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.ctrl[:] = F
    for _ in range(100):
        mujoco.mj_step(m, d)
    p0, R0 = d.xpos[3].copy(), d.xmat[3].reshape(3, 3).copy()
    for _ in range(int(T / DT)):
        mujoco.mj_step(m, d)
    ang = math.degrees(math.acos(np.clip((np.trace(R0.T @ d.xmat[3].reshape(3, 3)) - 1) / 2, -1, 1)))
    return {"condim": condim, "mt": mt, "mr": mr, "noslip": noslip, "offset": offset, "F": F,
            "drop_mm": float((p0[2] - d.xpos[3][2]) * 1e3), "rot_deg": ang,
            "torsion_capacity_Nm": 2 * F * mt, "gravity_torque_Nm": 0.3 * 9.81 * offset}


def study_noslip():
    kws = [dict(condim=c, mt=mt, mr=mr, noslip=ns, offset=off)
           for c, mt, mr in ((3, 0.0, 0.0), (4, 0.00433, 0.0), (4, 0.01, 0.0), (6, 0.00433, 0.00163), (6, 0.01, 0.001))
           for ns in (0, 10) for off in (0.0, 0.03)]
    res = pmap("noslip_free", kws)
    record("noslip_free", {"rows": res, "note": "free object: noslip works for condim 3/4/6; on a rig whose friction "
                                                "rows are rank-deficient (no roll dofs) or badly scaled (mu_t << the "
                                                "object's gyration radius) MuJoCo 3.14's noslip silently keeps the "
                                                "soft-constraint forces"})
    for r in res:
        print(f"noslip-free condim {r['condim']} mt {r['mt']} noslip {r['noslip']:2d} offset {r['offset']}: drop "
              f"{r['drop_mm']:.3f} mm rot {r['rot_deg']:.2f} deg (torsion cap {r['torsion_capacity_Nm']:.3f} vs "
              f"{r['gravity_torque_Nm']:.3f} N m)")


# ---- the scene probe of tests/test_sim_grasp.py (v1 hand, 400 g cylinder, drink_water physics) ------------------------
def scene_probe(contact: str = "v2", condim: int | None = None, cyl: str = "props", noslip: int | None = None,
                rolling: float | None = None, selfcol: str = "v2"):
    import copy
    from hoigenbench.sim.objects.base import REGISTRY
    reg_saved = REGISTRY.get("_test_probe_cylinder")     # importing the private copy re-registers the type: restore it
    tsg = _test_module("test_sim_grasp")
    from hoigenbench.sim import scene as S
    from hoigenbench.sim.objects.base import ObjectParts, register
    saved = dict(cm.HAND_SKIN_V3)
    try:
        if condim is not None:
            cm.HAND_SKIN_V3["condim"] = str(condim)
        if rolling is not None:
            mu, mt, _ = cm.HAND_SKIN_V3["friction"].split()
            cm.HAND_SKIN_V3["friction"] = f"{mu} {mt} {rolling:g}"
        fr = 'condim="4" friction="1.0 0.01 0.001"' if cyl == "props" else 'condim="3" friction="1 0 0"'

        @register("_test_probe_cylinder")
        def _probe(name, params, ctx):
            wb = (f'<body name="{name}" pos="0 0 2"><freejoint name="{name}_free"/>'
                  f'<geom name="{name}_g" type="cylinder" size="{tsg.R_CYL} {tsg.H_CYL / 2}" mass="{tsg.M_CYL}" {fr} '
                  f'rgba="0.3 0.5 0.9 1"/></body>')
            eq = f'<weld name="{name}_hold" body1="{name}" active="true"/>'
            return ObjectParts(name=name, worldbody=wb, equality=eq, entities={name: [name]},
                               object_frames={name: name})

        def bs(task, overrides=None, pose=None):
            ov = copy.deepcopy(overrides or {})
            # the probe's body: drink_water's body v2 (preset v2, which replaces task.yaml's body block: drink_water
            # itself moved to SMPL-X + preset v3 on 2026-11-13) with the test's v1 hand, and the contact / selfcol under
            # test; the subject explicitly (c000 = W3's)
            ov["body"] = {"preset": "v2", **(ov.get("body") or {}), "contact": contact, "selfcol": selfcol}
            ov["subject"] = dict(SUBJECT or {"set": "clinicians", "version": "v2", "id": "c000"})
            sc = S.build_scene(task, overrides=ov, pose=pose)
            if noslip is not None:              # set on the compiled model: build_scene refuses contact v3 without it
                sc.model.opt.noslip_iterations = int(noslip)
            return sc
        tsg.build_scene = bs
        t0 = time.perf_counter()
        r = tsg.run_probe(contact=contact)
        r["wall_s"] = time.perf_counter() - t0
    finally:
        cm.HAND_SKIN_V3.clear()
        cm.HAND_SKIN_V3.update(saved)
        if reg_saved is not None:          # the object type as it was (the collected test module's own builder)
            REGISTRY["_test_probe_cylinder"] = reg_saved
        else:
            REGISTRY.pop("_test_probe_cylinder", None)
    r["touch"] = {k: float(v) for k, v in r["touch"].items()}
    return {"contact": contact, "condim": condim, "cyl": cyl, "noslip": noslip, "rolling": rolling, "selfcol": selfcol,
            **r}


def study_probe():
    kws = [dict(contact="v2"), dict(contact="v3"), dict(contact="v3", cyl="neutral"),
           dict(contact="v3", condim=6, rolling=cm.rolling_coefficient(cm.A_TIP)), dict(contact="v3", condim=6, rolling=0.005),
           dict(contact="v2", noslip=0), dict(contact="v3", noslip=0)]
    res = pmap("scene_probe", kws)
    record("scene_probe", {"rows": res, "test": "tests/test_sim_grasp.py::test_power_grasp_holds_400g_cylinder",
                           "threshold_axial_m": 0.005})
    for r in res:
        print(f"probe contact {r['contact']} condim {r['condim']} cyl {r['cyl']} noslip {r['noslip']} rolling "
              f"{r['rolling']}: axial {r['axial_slip_m'] * 1e3:.1f} mm, slip {r['slip_m'] * 1e3:.1f} (release "
              f"{r['slip_release_m'] * 1e3:.1f}, lift {r['slip_lift_m'] * 1e3:.1f}, creep {r['creep_m_per_s'] * 1e3:.2f} "
              f"mm/s), rise {r['rise_m']:.3f}, touch {sum(r['touch'].values()):.0f} N")


# ---- cost: the full drink_water scene (900 particles), hands at rest ---------------------------------------------------
def scene_cost(contact: str, steps: int = 400):
    from hoigenbench.sim.env import physics_step
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    t0 = time.perf_counter()
    sc = build_scene(load_task("drink_water"), overrides={"body": {"contact": contact}})
    build = time.perf_counter() - t0
    m = sc.model
    d = mujoco.MjData(m)
    q0, v0, c0 = sc.initial_state()
    d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, c0
    mujoco.mj_forward(m, d)
    for _ in range(50):
        physics_step(m, d, sc.root_dof, (), 1)
    t0 = time.perf_counter()
    ncon = 0
    for _ in range(steps):
        physics_step(m, d, sc.root_dof, (), 1)
        ncon += d.ncon
    return {"contact": contact, "s_per_step": (time.perf_counter() - t0) / steps, "build_s": build,
            "ngeom": int(m.ngeom), "nv": int(m.nv), "mean_ncon": ncon / steps}


def scene_cost_patches(patches: bool, steps: int = 400):
    saved = cm.PATCHES
    cm.PATCHES = patches
    try:
        r = scene_cost("v3", steps)
    finally:
        cm.PATCHES = saved
    r["patches"] = patches
    return r


def study_cost_patches():
    res = [scene_cost_patches(p) for _ in range(3) for p in (False, True)]
    summ = {str(p): min(r["s_per_step"] for r in res if r["patches"] == p) * 1e3 for p in (False, True)}
    record("scene_cost_patches", {"rows": res, "summary_min_ms": summ})
    print("scene cost v3 without / with patches (min ms/step):", summ, [r["ngeom"] for r in res[:2]])


def study_impedance():
    """With priority 1 the human geoms' contact impedance replaces the props' mix: which part costs the cap twist."""
    vs = ["v2", "v3", "v3_padc3", "v3_padmt10", "v3_padimp", "v3_sr004", "v3_stiff"]
    tri = pmap("hand_tripod", [dict(variant=v, noslip=10) for v in vs])
    pw = pmap("hand_power_hold", [dict(variant=v, noslip=10, mass=ms) for v in ("v3", "v3_sr004", "v3_stiff")
                                  for ms in (0.28, 0.4)])
    record("priority_impedance", {"tripod": tri, "power_hold": pw,
                                  "variants": {v: HAND_VARIANTS[v] for v in vs}})
    for r in tri:
        print(f"impedance tripod {r['variant']:11s}: tau(slip<2deg) {r['tau_slip_lt_2deg']:.3f} N m, real cap "
              f"{r['real_cap_turned_deg']:.1f}/60 deg, real-cap pinch {sum(r['real_cap_pinch_N'].values()):.1f} N")
    for r in pw:
        print(f"impedance power {r['variant']:11s} {r['mass']:.2f} kg: hold {r['slip_hold_mm']:.2f} mm, penetration "
              f"{r['max_penetration_mm']:.2f} mm")


def scene_rest(contact: str, colliders: str = "hull", selfcol: str = "v2", T: float = 2.0):
    """The full drink_water scene (900 particles, noslip 10, CG 300) from its settled initial state, held T s: finite,
    MuJoCo warnings, max human joint speed, max penetration (human-other and human-human), root drift, cost."""
    from hoigenbench.sim.env import physics_step
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    sc = build_scene(load_task("drink_water"), overrides={"body": {"contact": contact, "colliders": colliders,
                                                                    "selfcol": selfcol}})
    m = sc.model
    d = mujoco.MjData(m)
    q0, v0, c0 = sc.initial_state()
    d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, c0
    mujoco.mj_forward(m, d)
    hips = m.body("Hips").id
    human = np.zeros(m.nbody, bool)
    for b in range(1, m.nbody):
        p = b
        while p not in (0, hips):
            p = m.body_parentid[p]
        human[b] = p == hips
    root = m.jnt_qposadr[m.joint("Hips").id]
    r0 = d.qpos[root:root + 3].copy()
    hd = np.array([m.jnt_dofadr[j] for j in range(m.njnt) if human[m.jnt_bodyid[j]] and m.jnt_type[j] == 3])
    pen_o = pen_h = vmax = 0.0
    n = int(T / m.opt.timestep)
    t0 = time.perf_counter()
    for i in range(n):
        physics_step(m, d, sc.root_dof, (), 1)
        if i % 10 == 0 or i == n - 1:
            for k in range(d.ncon):
                c = d.contact[k]
                h1, h2 = human[m.geom_bodyid[c.geom1]], human[m.geom_bodyid[c.geom2]]
                if h1 and h2:
                    pen_h = max(pen_h, -c.dist)
                elif h1 or h2:
                    pen_o = max(pen_o, -c.dist)
            if i > n // 2:
                vmax = max(vmax, float(np.abs(d.qvel[hd]).max()))
    wall = (time.perf_counter() - t0) / n
    return {"contact": contact, "colliders": colliders, "selfcol": selfcol, "T": T,
            "finite": bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()),
            "warnings": {mujoco.mjtWarning(w).name: int(d.warning[w].number) for w in range(len(d.warning))
                         if d.warning[w].number},
            "max_human_qvel_rad_s_2nd_half": vmax, "max_pen_human_other_mm": pen_o * 1e3,
            "max_pen_human_human_mm": pen_h * 1e3, "root_drift_mm": float(np.linalg.norm(d.qpos[root:root + 3] - r0) * 1e3),
            "ms_per_step": wall * 1e3, "ngeom": int(m.ngeom)}


def study_stability():
    kws = [dict(contact=c, colliders=col, selfcol=sc_) for c, col in (("v2", "hull"), ("v3", "hull"), ("v3", "capsule"))
           for sc_ in ("v2", "v3")]
    res = pmap("scene_rest", kws)
    probes = pmap("scene_probe", [dict(contact="v2"), dict(contact="v3"), dict(contact="v3", selfcol="v3")])
    holds = pmap("hand_power_hold", [dict(variant=v, noslip=10, mass=ms) for v in ("v2", "v3_props", "v3_softimp")
                                     for ms in (0.28, 0.4)])
    tri = pmap("hand_tripod", [dict(variant=v, noslip=10) for v in ("v2", "v3_props", "v3_softimp")])
    record("stability", {"scene_rest": res, "probe": probes, "hold": holds, "tripod": tri})
    for r in res:
        print(f"rest contact {r['contact']} colliders {r['colliders']:7s} selfcol {r['selfcol']}: finite {r['finite']}, "
              f"warnings {r['warnings']}, max qvel {r['max_human_qvel_rad_s_2nd_half']:.3f} rad/s, pen human-other "
              f"{r['max_pen_human_other_mm']:.2f} mm, human-human {r['max_pen_human_human_mm']:.2f} mm, root drift "
              f"{r['root_drift_mm']:.2f} mm, {r['ms_per_step']:.2f} ms/step, ngeom {r['ngeom']}")
    for r in probes:
        print(f"probe contact {r['contact']} selfcol {r['selfcol']}: axial {r['axial_slip_m'] * 1e3:.1f} mm, slip "
              f"{r['slip_m'] * 1e3:.1f} mm, rise {r['rise_m']:.3f}, finite {r['finite']}")
    for r in holds:
        print(f"hold {r['variant']:10s} {r['mass']:.2f} kg: {r['slip_hold_mm']:.2f} mm (axial {r['axial_hold_mm']:.2f}), "
              f"pen {r['max_penetration_mm']:.2f} mm, lift {r['lift_m'] * 1e3:.0f} mm")
    for r in tri:
        print(f"tripod {r['variant']:10s}: tau(slip<2deg) {r['tau_slip_lt_2deg']:.3f} N m, real cap "
              f"{r['real_cap_turned_deg']:.1f}/60 deg")


def study_cost():
    """Interleaved repeats (the machine is shared): min and median per contact option."""
    res = [scene_cost(c) for _ in range(3) for c in ("v2", "v3")]
    summ = {}
    for c in ("v2", "v3"):
        t = sorted(r["s_per_step"] for r in res if r["contact"] == c)
        summ[c] = {"min_ms": t[0] * 1e3, "median_ms": t[len(t) // 2] * 1e3}
    record("scene_cost", {"rows": res, "summary": summ,
                          "note": "drink_water (900 particles), hands at rest after the initial settle; 400 steps x 3"})
    for r in res:
        print(f"scene {r['contact']}: {r['s_per_step'] * 1e3:.2f} ms/step, ngeom {r['ngeom']}, nv {r['nv']}, "
              f"ncon {r['mean_ncon']:.0f}, build {r['build_s']:.1f} s")
    print("scene cost summary", summ)


# ---- renders (MUJOCO_GL=egl) ----------------------------------------------------------------------------------------------
def _render(m, d, cam: dict, path: Path, w: int = 640, h: int = 480, forces: bool = True):
    from PIL import Image
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, w)
    m.vis.global_.offheight = max(m.vis.global_.offheight, h)
    m.stat.meansize = 0.01                # rendering only: markers in mm, 1 cm of arrow per 5 N
    m.stat.meanmass = 1.0
    m.vis.scale.contactwidth = 0.12
    m.vis.scale.contactheight = 0.04
    m.vis.scale.forcewidth = 0.03
    m.vis.map.force = 0.002
    m.vis.map.znear = 0.002
    m.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
    m.vis.headlight.diffuse[:] = (0.6, 0.6, 0.6)
    m.vis.rgba.contactpoint[:] = (0.95, 0.15, 0.1, 1.0)
    m.vis.rgba.contactforce[:] = (0.1, 0.5, 0.95, 1.0)
    r = mujoco.Renderer(m, h, w)
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = forces
    opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = cam.get("transparent", False)
    c = mujoco.MjvCamera()
    c.lookat[:] = cam["lookat"]
    c.distance, c.azimuth, c.elevation = cam["distance"], cam["azimuth"], cam["elevation"]
    r.update_scene(d, c, opt)
    img = r.render()
    r.close()
    Image.fromarray(img).save(path)
    return path


def study_render():
    os.environ.setdefault("MUJOCO_GL", "egl")
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for finger, contact in (("cross5", "v2"), ("cross7", "v3")):
        m, d, parts = plate_rig(finger, contact, None, "plane", "neutral")
        for gi in range(m.ngeom):
            if m.geom(gi).name == "tgt":
                m.geom_rgba[gi] = (0.55, 0.7, 0.9, 0.12)
        d.ctrl[0] = 5.0
        for _ in range(300):
            mujoco.mj_step(m, d)
        p = _render(m, d, {"lookat": (0, 0, -R_SKIN), "distance": 0.045, "azimuth": 90, "elevation": 75}, 
                    OUT / f"pad_patch_{finger}_{contact}_5N.png")
        out[f"{finger}_{contact}"] = str(p.relative_to(ROOT))
    thg = _hand_setup("v3", 10, False)
    sim, cap_mid, wrist = thg.tripod_scene(True, "fixed")
    opened = dict(thg.TRIPOD)
    opened["R_thumb_cmc_flex"] -= math.radians(15)
    squeeze = dict(thg.TRIPOD)
    for k in ("R_thumb_cmc_flex", "R_thumb_mcp_flex", "R_thumb_ip_flex", "R_index_mcp_flex", "R_middle_mcp_flex",
              "R_index_curl", "R_middle_curl"):
        squeeze[k] += 0.15
    sim.reset_pose(opened)
    sim.ramp(0.5, opened, mocap={"Right": (wrist, None)})
    sim.ramp(0.6, thg.TRIPOD)
    sim.ramp(0.5, squeeze)
    sim.step(100)
    fl = sim.model.geom("floor").id
    sim.model.geom_rgba[fl] = (1, 1, 1, 0)
    p = _render(sim.model, sim.data, {"lookat": tuple(cap_mid), "distance": 0.11, "azimuth": 150, "elevation": 10,
                                      "transparent": True},
                OUT / "hand_tripod_cap_v3.png")
    out["tripod_v3"] = str(p.relative_to(ROOT))
    record("renders", out)
    print(out)





# ---- water on skin: what priority 1 on human geoms does to the frictionless particles ------------------------------------
def water_on_skin(contact: str, n: int = 60, tilt_deg: float = 20.0, T: float = 1.5):
    """n water particles (hoigenbench.sim.objects.particles attributes: frictionless, condim 1, priority 1) dropped on a
    plate with the hand's rigid-collider attributes for `contact` (v2: priority 0, so the particles' own parameters
    govern; v3: priority 1 = the particles', so MuJoCo takes the max: condim 4, mu 1.0), tilted tilt_deg: particles
    still on the plate after T s, contact dims, cost."""
    from hoigenbench.sim.objects.particles import PARTICLE_DEFAULTS, particle_geom_attrs
    skin = dict(cm.HAND_SKIN_V3) if contact == "v3" else {"condim": "4", "friction": "1.2 0.01 0.0002",
                                                            "solref": "0.01 1", "solimp": "0.95 0.99 0.001"}
    pr = f' priority="{skin["priority"]}"' if "priority" in skin else ""
    plate = (f'<geom name="skin" type="box" size="0.05 0.05 0.005" euler="0 {math.radians(tilt_deg):.6g} 0" '
             f'condim="{skin["condim"]}" friction="{skin["friction"]}" solref="{skin["solref"]}" '
             f'solimp="{skin["solimp"]}"{pr}/>')
    rng = np.random.default_rng(0)
    pa = particle_geom_attrs(dict(PARTICLE_DEFAULTS))
    mass = PARTICLE_DEFAULTS["density_water"] * 4 / 3 * math.pi * PARTICLE_DEFAULTS["radius"] ** 3
    parts = "".join(f'<body pos="{x:.4f} {y:.4f} {0.02 + 0.008 * (i // 12):.4f}"><freejoint/>'
                    f'<geom {pa} mass="{mass:.6g}"/></body>'
                    for i, (x, y) in enumerate(rng.uniform(-0.02, 0.02, size=(n, 2))))
    xml = f"""<mujoco>{option(0)}<size memory="50M"/><worldbody>{plate}{parts}</worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    t0 = time.perf_counter()
    dims = {}
    for i in range(int(T / DT)):
        mujoco.mj_step(m, d)
        if i == int(0.3 / DT):
            for k in range(d.ncon):
                c = d.contact[k]
                if 0 in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]):
                    dims[int(c.dim)] = dims.get(int(c.dim), 0) + 1
    wall = (time.perf_counter() - t0) / int(T / DT)
    on = int(sum(1 for b in range(1, m.nbody) if d.xpos[b][2] > -0.03))
    return {"contact": contact, "particles": n, "tilt_deg": tilt_deg, "on_plate_after_s": on, "T": T,
            "skin_contact_dims": dims, "s_per_step": wall}


def study_water():
    res = [water_on_skin(c) for c in ("v2", "v3")]
    record("water_on_skin", {"rows": res})
    for r in res:
        print(f"water on skin {r['contact']}: {r['on_plate_after_s']}/{r['particles']} particles still on a "
              f"{r['tilt_deg']:.0f} deg plate after {r['T']} s, skin contact dims {r['skin_contact_dims']}, "
              f"{r['s_per_step'] * 1e3:.2f} ms/step")


def _cli(argv: list[str]) -> list[str]:
    """Strip --subject / --out (exported to the environment for the worker processes); the rest are study names."""
    global SUBJECT, OUT, PAD_L, PAD_W
    jobs, it = [], iter(argv)
    for a in it:
        if a in ("--subject", "--out"):
            v = next(it)
            os.environ["W3_SUBJECT" if a == "--subject" else "W3_OUT"] = v
            if a == "--subject":
                SUBJECT = dict(zip(("set", "version", "id"), v.split("/")))
                PAD_L, PAD_W = _subject_pad()
            else:
                OUT = Path(v)
        else:
            jobs.append(a)
    return jobs


if __name__ == "__main__":
    jobs = _cli(sys.argv[1:]) or ["patch", "slip", "tripod"]
    print(f"[contact_study] subject {SUBJECT or 'clinicians/v2/c000'}, pad {PAD_L * 1e3:.1f} x {PAD_W * 1e3:.1f} mm "
          f"-> {OUT}", flush=True)
    for j in jobs:
        t0 = time.perf_counter()
        globals()[f"study_{j}"]()
        print(f"[{j}] {time.perf_counter() - t0:.1f} s", flush=True)
