"""Strength measured in sim: isometric joint torques at the standard test angles and a grip dynamometer, against the
norms for the subject's profile (age, sex or both sexes, body mass; hoigenbench.sim.strength).

    .venv/bin/python -m hoigenbench.validation.strength [--subject smplx/v1_1/neutral] [--out DIR] [--no-grip]
        [--preset v3] [--grip-hand v2|v3] [--tag TAG]
    # -> results/body_v3/smplx/strength/<set>_<version>_<id>[_TAG].json (+ a table on stdout)

--preset (default v3): the isometric rig and the grip dynamometer use that preset's hand and body options (hand v3,
dynamics v3, ...; before 2026-11-13 night the rig ran on hand v2 with load_body's default options). --grip-hand
overrides the dynamometer's hand only (v2 = the earlier protocol: the scripted thumb poses below were set on hand v2).
The JSON records `provenance` (simulator-source hash, time) and `rig_body` (hand and options used).

**Isometric rig** (`isometric`): the subject's body alone (joint_limits.LimitRig: root fixed, no gravity, no contacts,
drink_water's solver, stepped with env.physics_step, so the torque-angle / -velocity scaling and the v3 passive
end-range torques act), body v3 limits. Per test (TESTS) the other joints are set to the protocol's posture, the tested
joint is locked at the test angle by a stiff joint equality (a dynamometer's arm), and its actuator is driven at full
effort (target past the range by cap / kp + 0.2 rad, the PD saturated at its cap). After 0.5 s the dynamometer reads the
joint moment the body exerts on the lock: actuator + passive torque on that dof (= minus the lock's constraint
torque), averaged over 0.1 s. Norms are compared with the actuator (voluntary) part; the passive part (biarticular
muscles stretched by the protocol's posture, end-range terms) is listed separately.

**Grip dynamometer** (`grip`): the subject's v2 hand (preset v3: capsule colliders, pads, contact v3, limits v3, its
passive end-range terms) floating, wrist welded to a mocap body, around a free cylinder of GRIP_SPAN diameter (a
Jamar's handle span at its second position), no gravity. The scripted power grasp of tests/test_hand_grasp.py
(cylinder axis across the palm, 15 deg oblique; approach until the palm touches, shape, wrap, close the thumb) with
the cylinder held by a soft weld, then every flexor at full effort (targets past closure by cap / kp) and the cylinder
released: held by the hand alone, the fingers' (index-little) contact forces on it balance the palm's and thumb's. The
squeeze force is the fingers' resultant |sum of their contact force vectors|: the force a Jamar's moving handle (under
the fingers) transmits to its fixed handle (palm, thumb). Averaged over the last 0.25 s of GRIP_HOLD_S. Also the summed
normal contact force over the whole hand (test_hand_grasp's "grip": the palm's reaction counts the fingers' pull again,
and wrapping forces add in magnitude) and the per-digit normal forces.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results" / "body_v3" / "smplx" / "strength"
D = np.deg2rad
R2D = np.rad2deg

# ---- isometric tests ------------------------------------------------------------------------------------------------
# One entry per (direction, test angle): (label, hinge (right side; midline: <Link>_<suffix>), direction +1 / -1, test
# angle deg, protocol posture {suffix: deg}, norms). Angles are anatomical (qpos); positive = flexion / abduction /
# internal rotation / pronation / plantarflexion. Norms (NORM_SOURCES) are compared at the test angle: [HAR] at its
# neutral positions (HARBO_ANGLE), [HOL] at 60 deg shoulder abduction / 90 deg elbow / neutral wrist, [AND]'s C1
# (peak torque / (body weight x height)) times its own torque-angle factor at the test angle (body.py's JDef `angle`,
# which is [AND]'s fit). Directions without a verified norm are measured and listed without one.
HARBO_ANGLE = {"shoulder_abd": 0.0, "elbow_flex": 90.0, "wrist_flex": 0.0, "knee_ext": 60.0, "ankle_df": 0.0,
               "hip_flex": 0.0}         # PENDING the verifier: [HAR]'s isometric test angles
TESTS = [
    ("shoulder flexion", "R_shoulder_flex", +1, 0.0, {"elbow_flex": 90.0}, ()),
    ("shoulder extension", "R_shoulder_flex", -1, 0.0, {"elbow_flex": 90.0}, ()),
    ("shoulder abduction", "R_shoulder_abd", +1, HARBO_ANGLE["shoulder_abd"], {"elbow_flex": 90.0}, ("HAR",)),
    ("shoulder abduction", "R_shoulder_abd", +1, 60.0, {"elbow_flex": 90.0}, ("HOL", "VID")),
    ("shoulder adduction", "R_shoulder_abd", -1, 60.0, {"elbow_flex": 90.0}, ("HOL", "VID")),
    ("shoulder internal rotation", "R_shoulder_rot", +1, 0.0, {"shoulder_abd": 0.0, "elbow_flex": 90.0}, ()),
    ("shoulder external rotation", "R_shoulder_rot", -1, 0.0, {"shoulder_abd": 0.0, "elbow_flex": 90.0}, ()),
    ("elbow flexion", "R_elbow_flex", +1, 90.0, {"shoulder_abd": 0.0}, ("HAR", "HOL", "VID", "ASK")),
    ("elbow extension", "R_elbow_flex", -1, 90.0, {"shoulder_abd": 0.0}, ("HOL", "VID", "ASK")),
    ("forearm pronation", "R_forearm_pron", +1, 0.0, {"elbow_flex": 90.0}, ("ASK",)),
    ("forearm supination", "R_forearm_pron", -1, 0.0, {"elbow_flex": 90.0}, ("ASK",)),
    ("wrist flexion", "R_wrist_flex", +1, 0.0, {"elbow_flex": 90.0}, ("HAR", "HOL", "VID", "DEL")),
    ("wrist extension", "R_wrist_flex", -1, 0.0, {"elbow_flex": 90.0}, ("HOL", "VID", "DEL")),
    ("wrist ulnar deviation", "R_wrist_dev", +1, 0.0, {"elbow_flex": 90.0}, ("DEL",)),
    ("wrist radial deviation", "R_wrist_dev", -1, 0.0, {"elbow_flex": 90.0}, ("DEL",)),
    ("hip flexion", "R_hip_flex", +1, HARBO_ANGLE["hip_flex"], {"knee_flex": 90.0}, ("HAR", "AND")),
    ("hip extension", "R_hip_flex", -1, 30.0, {"knee_flex": 90.0}, ("AND",)),
    ("hip abduction", "R_hip_abd", +1, 0.0, {}, ()),
    ("hip adduction", "R_hip_abd", -1, 0.0, {}, ()),
    ("knee extension", "R_knee_flex", -1, HARBO_ANGLE["knee_ext"], {"hip_flex": 90.0}, ("HAR", "AND")),
    ("knee flexion", "R_knee_flex", +1, 30.0, {"hip_flex": 90.0}, ("AND",)),
    ("ankle plantarflexion", "R_ankle_plantar", +1, 0.0, {"knee_flex": 0.0}, ("AND",)),
    ("ankle dorsiflexion", "R_ankle_plantar", -1, HARBO_ANGLE["ankle_df"], {"knee_flex": 0.0}, ("HAR", "AND")),
    ("trunk flexion", "Spine1_flex", +1, 0.0, {}, ("MCN",)),
    ("trunk extension", "Spine1_flex", -1, 0.0, {}, ("MCN",)),
    ("trunk lateral bending", "Spine1_lat", +1, 0.0, {}, ("MCN",)),
    ("neck flexion", "Neck1_flex", +1, 0.0, {}, ("VAS",)),
    ("neck extension", "Neck1_flex", -1, 0.0, {}, ("VAS",)),
    ("neck lateral bending", "Neck1_lat", +1, 0.0, {}, ("VAS",)),
    ("neck axial rotation", "Neck1_rot", +1, 0.0, {}, ("VAS",)),
]
# Verified norms (references verifier, results/body_v3/references.json), N m, mean: {source: {(joint, end):
# {group: (men, women)}}}; group "young" or "older": a profile uses the group of its age (< 45 y: young), its sex (both
# sexes: the mean of men and women). Raw sample means (not size-adjusted; each sample's own body size).
NORM_SOURCES = {
    "HOL": ("Holzbaur et al. 2007, J Biomech 40:2442: 5 men (29 y, 82 kg) / 5 women (28 y, 57 kg)",
            {("R_shoulder_abd", 1): {"young": (74.4, 34.9)}, ("R_shoulder_abd", -1): {"young": (93.7, 42.1)},
             ("R_elbow_flex", 1): {"young": (79.5, 31.9)}, ("R_elbow_flex", -1): {"young": (60.5, 25.0)},
             ("R_wrist_flex", 1): {"young": (25.6, 10.7)}, ("R_wrist_flex", -1): {"young": (14.0, 6.4)}}),
    "VID": ("Vidt et al. 2012, J Biomech 45:334: 10 men / 8 women, 75 y",
            {("R_shoulder_abd", 1): {"older": (31.7, 18.3)}, ("R_shoulder_abd", -1): {"older": (54.4, 27.9)},
             ("R_elbow_flex", 1): {"older": (53.5, 33.7)}, ("R_elbow_flex", -1): {"older": (46.2, 27.0)},
             ("R_wrist_flex", 1): {"older": (13.7, 5.4)}, ("R_wrist_flex", -1): {"older": (11.3, 5.9)}}),
    "ASK": ("Askew et al. 1987, Clin Orthop 222:261: mean age 43, dominant arm (via Kotte 2018)",
            {("R_elbow_flex", 1): {"young": (71.1, 33.0)}, ("R_elbow_flex", -1): {"young": (41.3, 20.6)},
             ("R_forearm_pron", 1): {"young": (7.2, 3.5)}, ("R_forearm_pron", -1): {"young": (8.9, 4.3)}}),
    "DEL": ("Delp, Grierson & Buchanan 1996, J Biomech 29:1371: 10 young men",
            {("R_wrist_flex", 1): {"young": (12.2, None)}, ("R_wrist_flex", -1): {"young": (7.1, None)},
             ("R_wrist_dev", 1): {"young": (9.5, None)}, ("R_wrist_dev", -1): {"young": (11.0, None)}}),
    "VAS": ("Vasavada, Li & Delp 2001, Spine 26:1904: 11 men (32 y, 77 kg) / 5 women (30 y, 65 kg), about C7-T1",
            {("Neck1_flex", 1): {"young": (30.0, 15.0)}, ("Neck1_flex", -1): {"young": (52.0, 21.0)},
             ("Neck1_lat", 1): {"young": (36.0, 16.0)}, ("Neck1_rot", 1): {"young": (15.0, 6.0)}}),
    "MCN": ("McNeill et al. 1980, Spine 5:529: 27 men (33.5 y) / 30 women (31.6 y), standing, about L5",
            {("Spine1_flex", 1): {"young": (149.0, 87.0)}, ("Spine1_flex", -1): {"young": (210.0, 117.0)},
             ("Spine1_lat", 1): {"young": (147.0, 79.0)}}),
}
# [AND] C1 = peak isometric torque / (body weight x height): {(joint, end): (men 18-25, women 18-25, men 55-65,
# women 55-65)}
ANDERSON_C1 = {("R_hip_flex", -1): (0.161, 0.181, 0.171, 0.140), ("R_hip_flex", 1): (0.113, 0.127, 0.107, 0.091),
               ("R_knee_flex", -1): (0.163, 0.159, 0.156, 0.128), ("R_knee_flex", 1): (0.087, 0.080, 0.081, 0.060),
               ("R_ankle_plantar", 1): (0.095, 0.104, 0.114, 0.093),
               ("R_ankle_plantar", -1): (0.033, 0.027, 0.028, 0.024)}
HARBO_OF = {("R_shoulder_abd", 1): "shoulder_abd", ("R_elbow_flex", 1): "elbow_flex", ("R_wrist_flex", 1): "wrist_flex",
            ("R_knee_flex", -1): "knee_ext", ("R_ankle_plantar", -1): "ankle_df", ("R_hip_flex", 1): "hip_flex"}


def _mix(prof: dict, men, women):
    if prof["sex"] == "male":
        return men
    if prof["sex"] == "female":
        return women
    return None if men is None or women is None else 0.5 * (men + women)


def norm_value(source: str, joint: str, end: int, angle_deg: float, prof: dict, jdef_angle=None) -> dict | None:
    """The norm of `source` for (joint, end) and the profile, at the test angle; None if it has none for this age
    group / sex."""
    from hoigenbench.sim import strength as ST
    young = prof["age"] < 45
    if source == "HAR":
        g = HARBO_OF.get((joint, end))
        return None if g is None else {"source": "HAR", "Nm": ST.harbo(g, prof),
                                       "what": f"[HAR] isometric regression ({g}) at the profile's age, height, mass"}
    if source == "AND":
        c = ANDERSON_C1.get((joint, end))
        if c is None:
            return None
        cm, cf = (c[0], c[1]) if young else (c[2], c[3])
        c1 = _mix(prof, cm, cf)
        bwh = prof["mass_kg"] * 9.81 * prof["stature_m"]
        f = 1.0
        if jdef_angle is not None:
            c2, c3, floor = jdef_angle
            f = float(np.clip(np.cos(c2 * (D(angle_deg) - D(c3))), floor, 1.0))
        return {"source": "AND", "Nm": c1 * bwh * f,
                "what": f"[AND] C1 {c1:.4f} ({'18-25' if young else '55-65'} y) x BW x H {bwh:.0f} N m x its "
                        f"torque-angle factor {f:.3f}"}
    ref, tab = NORM_SOURCES[source]
    e = tab.get((joint, end), {}).get("young" if young else "older")
    if e is None:
        return None
    v = _mix(prof, *e)
    return None if v is None else {"source": source, "Nm": v, "what": ref}


def rig_body(preset: str | None = "v3") -> tuple[str, dict | None]:
    """(hand, body options) of a preset for the rigs (None: hand v2 and load_body's default options, the protocol
    before 2026-11-13 night)."""
    if preset is None:
        return "v2", None
    from hoigenbench.sim.body import body_options, resolve_body
    o = resolve_body({"preset": preset})
    return o["hand"], body_options(o)


def provenance() -> dict:
    from hoigenbench.validation.functional import source_hash
    from hoigenbench.sim import colliders as _C
    return {"sim_source": source_hash(), "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "flags": {"FOREARM_WRIST_CLEAR": bool(getattr(_C, "FOREARM_WRIST_CLEAR", False))}}


def _rig(subject: dict | None, preset: str | None = "v3"):
    """joint_limits.LimitRig (v3) with an inactive joint-equality lock per tested joint, on the preset's hand and
    body options."""
    import mujoco
    from hoigenbench.sim.joint_limits import LimitRig
    hand, opts = rig_body(preset)
    rig = LimitRig("v3", subject, hand=hand, options=opts)
    names = sorted({t[1] for t in TESTS})
    locks = "".join(f'<joint name="lock_{n}" joint1="{n}" polycoef="0 0 0 0 0" active="false" solref="0.002 1" '
                    f'solimp="0.99 0.999 0.0001"/>' for n in names)
    rig.xml = rig.xml.replace("<equality>", "<equality>" + locks, 1)
    m = mujoco.MjModel.from_xml_string(rig.xml)
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    m.actuator_ctrllimited[:] = 0
    rig.model, rig.data = m, mujoco.MjData(m)
    rig.lock = {n: m.equality(f"lock_{n}").id for n in names}
    return rig


def measure_isometric(rig, joint: str, end: int, angle_deg: float, pose: dict, settle: float = 0.5,
                      window: float = 0.1) -> dict:
    """Lock `joint` at `angle_deg` (others: neutral + pose, deg by suffix), drive it at full effort toward `end`; the
    dynamometer reading (N m, positive in the driven direction)."""
    m, d = rig.model, rig.data
    pfx = joint[:2] if joint[:2] in ("R_", "L_") else ""
    q0 = {(pfx + k if pfx + k in rig.qadr else k): D(v) for k, v in pose.items()}
    q0[joint] = D(angle_deg)
    rig.reset(q0)
    d.eq_active[:] = 0
    e = rig.lock[joint]
    m.eq_data[e, 0] = D(angle_deg) - m.qpos0[rig.qadr[joint]]      # joint equality: q - qpos0 = polycoef[0]
    m.eq_data[e, 1:5] = 0.0
    d.eq_active[e] = 1
    a, _ = rig.actuator_of(joint)
    sp = rig.spec[a]
    cap = sp.cap_pos if end > 0 else sp.cap_neg
    rig.set_target(a, D(angle_deg) + end * (cap / max(sp.kp, 1e-9) + 0.2))
    rig.step(settle)
    dof = m.jnt_dofadr[rig.jid[joint]]
    ai = rig.act[a]
    act, pas, qs = [], [], []
    for _ in range(max(1, int(round(window / m.opt.timestep / 5)))):
        rig.step(5 * m.opt.timestep)
        act.append(d.qfrc_actuator[dof])
        pas.append(d.qfrc_passive[dof])
        qs.append(d.qpos[rig.qadr[joint]])
    act_t, pas_t = float(np.mean(act)), float(np.mean(pas))
    return {"joint": joint, "end": end, "angle_deg": angle_deg, "q_deg": float(R2D(np.mean(qs))),
            "pose_deg": pose, "cap_Nm": float(cap), "actuator_Nm": end * act_t, "passive_Nm": end * pas_t,
            "reading_Nm": end * (act_t + pas_t), "angle_factor": end * act_t / max(cap, 1e-9),
            "actuator_force_Nm": float(d.actuator_force[ai])}


def isometric(subject: dict | None = None, preset: str | None = "v3") -> list[dict]:
    """Every TESTS entry on the subject, with its norms (norm_value) and sim / norm."""
    from hoigenbench.sim import strength as ST
    from hoigenbench.sim.body import BODY_JOINTS
    prof = ST.profile(subject)
    rig = _rig(subject, preset)
    jd = {(st, d.suffix): d for st, ds in BODY_JOINTS.items() for d in ds}
    out = []
    for label, joint, end, ang, pose, srcs in TESTS:
        r = measure_isometric(rig, joint, end, ang, pose)
        st = rig.model.body(rig.model.jnt_bodyid[rig.jid[joint]]).name.removeprefix("Right").removeprefix("Left")
        suf = joint[2:] if joint[:2] in ("R_", "L_") else joint.split("_", 1)[1]
        d = jd.get((st, suf))
        ja = (d.angle[0] if end > 0 else d.angle[1]) if d is not None else None
        r["label"] = label
        r["norms"] = []
        for s_ in srcs:
            n = norm_value(s_, joint, end, ang, prof, ja)
            if n is not None:
                n["sim_over_norm"] = r["actuator_Nm"] / n["Nm"]      # active (voluntary) torque vs the norm
                r["norms"].append(n)
        out.append(r)
    return out


# ---- grip dynamometer -----------------------------------------------------------------------------------------------
GRIP_SPAN = 0.048          # m: PENDING verification (Jamar handle position 2)
GRIP_LENGTH = 0.12         # m: cylinder length across the palm (all four fingers on it)
GRIP_HOLD_S = 1.0
TASK_OPTION = ('timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" '
               'iterations="300" ls_iterations="50" tolerance="1e-8" noslip_iterations="10"')
PROP = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001"'
FINGERS = ("index", "middle", "ring", "little")
THUMB = ("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex")
# tests/test_hand_grasp.py POWER, for the dynamometer: thumb (cmc flex, abd, opp, mcp, ip) deg
POWER = dict(tilt=-15.0, approach=0.015, open=(-30, -10, 0, 0, 0), shape=(-30, 22, 24, -10, 0),
             close=(-5, 35, 30, 20, 40), mcp1=40.0, curl1=1.0)
# cylinder centre along the wrist -> middle MCP line (test_hand_grasp: c000 72 mm of 95 mm = 0.76): three "trials"
# around it, averaged as [MAT] average three trials. Placements nearer the wrist or the MCPs (0.62-0.70, 0.86-0.94 on
# c000) wedge the cylinder between thumb and index (index 64-84 % of the fingers' force, the cylinder pushed 15-41 mm):
# readings up to 386 N that no finger flexor pulls; in these three the fingers share the load (index ~42 %).
CX_FRACS = (0.74, 0.78, 0.82)


def grip(subject: dict | None = None, side: str = "Right", **kw) -> dict:
    """The grip dynamometer: the mean of the trials at CX_FRACS (grip_trial)."""
    trials = [grip_trial(subject, side, cx_frac=c, **kw) for c in CX_FRACS]
    out = {k: float(np.mean([t[k] for t in trials])) for k in ("squeeze_N", "squeeze_kgf", "palm_thumb_N",
                                                                  "normal_sum_N", "dyn_drift_mm")}
    out.update(span_m=trials[0]["span_m"], cx_fracs=list(CX_FRACS), trials=trials,
               squeeze_range_N=[min(t["squeeze_N"] for t in trials), max(t["squeeze_N"] for t in trials)],
               finite=all(t["finite"] for t in trials), caps_flex_Nm=trials[0]["caps_flex_Nm"])
    return out


def grip_trial(subject: dict | None = None, side: str = "Right", span: float = GRIP_SPAN, hold: float = GRIP_HOLD_S,
               preset: str = "v3", thumb_full: bool = True, cx_frac: float = 0.78, hand: str = "v2") -> dict:
    """One grip dynamometer trial (module docstring): squeeze force (N), summed normal force (N), per-digit forces.
    thumb_full: the thumb's flexors at full effort too (False: the thumb keeps its closing targets). hand: the hand
    option on top of the preset (default v2: the scripted thumb poses are test_hand_grasp's, set on hand v2; hand v3's
    thumb is still being developed)."""
    import mujoco
    from scipy.spatial.transform import Rotation
    from hoigenbench.sim import joint_limits as JL
    from hoigenbench.sim.body import body_options, resolve_body
    from hoigenbench.sim.hand import HandSim, build_hand
    o = resolve_body({"preset": preset})
    opts = body_options(o)
    hp = build_hand(side, subject, pads=o["pads"] == "on", limits=o["limits"], options=opts, hand=hand or o["hand"])
    # the floating hand has no forearm: drop hand-forearm excludes (a hand touching its forearm capsule at rest)
    import dataclasses
    import re
    keep = [p_ for p_ in hp.excludes if not any("ForeArm" in n for n in p_)]
    hp = dataclasses.replace(hp, excludes=keep, contact_xml=re.sub(r'<exclude body1="[^"]*" body2="[^"]*ForeArm"/>|'
                                                                   r'<exclude body1="[^"]*ForeArm" body2="[^"]*"/>',
                                                                   "", hp.contact_xml))
    R = span / 2
    p = POWER
    P = np.array(hp.info["rest_joint_pos"][f"{side}HandMiddle2"])           # middle MCP in the hand frame
    cx = -cx_frac * abs(P[0])
    ax_h = Rotation.from_rotvec([0, 0, D(p["tilt"])]).apply([0, 1, 0])
    A = np.c_[-ax_h, [0, 0, -1.0], np.cross(-ax_h, [0, 0, -1.0])]          # hand: axis, palm normal, third
    Wd = np.c_[[0, 0, 1.0], [0, 1.0, 0], np.cross([0, 0, 1.0], [0, 1.0, 0])]  # world: up, +y (palm normal), third
    Rwh = Wd @ np.linalg.inv(A)
    c_h = np.array([cx, 0.0, -0.024 - R - 0.001])
    cyl_c = np.array([0.0, 0.0, 0.3])
    wrist = cyl_c - Rwh @ c_h - np.array([0, 1.0, 0]) * p["approach"]
    f = lambda v: " ".join(f"{x:.9g}" for x in v)
    wb = (f'<body name="dyn" pos="{f(cyl_c)}"><freejoint name="dyn_free"/><geom name="dyn_g" type="cylinder" '
          f'size="{R:.6g} {GRIP_LENGTH / 2:.6g}" mass="0.3" {PROP} rgba="0.35 0.35 0.4 1"/></body>')
    eq = '<weld name="dyn_hold" body1="dyn" solref="0.005 1" solimp="0.95 0.99 0.001"/>'
    sim = HandSim([hp], wrist_pos={side: tuple(wrist)},
                  wrist_quat={side: tuple(Rotation.from_matrix(Rwh).as_quat()[[3, 0, 1, 2]])},
                  extra_worldbody=wb, extra_equality=eq, option=TASK_OPTION, gravity=False, pads=o["pads"] == "on")
    m, d = sim.model, sim.data
    if o["limits"] == "v3":
        hk = JL.PassiveLimits.from_terms(m, JL.hand_passive_terms(hp)).hook()
        hk.bind(m, d)
        hk.reset(m, d)
        sim.hooks.append(hk)
    pfx = "R" if side == "Right" else "L"
    th = lambda v: {f"{pfx}_thumb_{k}": D(x) for k, x in zip(THUMB, v)}
    OPEN = {**th(p["open"]), **{f"{pfx}_{g}_mcp_flex": 0.0 for g in FINGERS},
            **{f"{pfx}_{g}_curl": 0.0 for g in FINGERS}}
    sim.reset_pose(OPEN)
    sim.step(100)
    palm_set = {f"{side}Hand"} | {f"{side}Hand{g}1" for g in ("Index", "Middle", "Ring", "Pinky")} | \
        {f"{side}Hand_pad_thenar", f"{side}Hand_pad_hypothenar"}
    cid = m.body("dyn").id
    mid = m.body(f"{side}_mocap").mocapid[0]
    p0 = d.mocap_pos[mid].copy()
    n = int(1.0 / m.opt.timestep)
    for i in range(n):                                   # approach along the palm normal until the palm touches
        d.mocap_pos[mid] = p0 + np.array([0, (p["approach"] + 0.04) * (i + 1) / n, 0])
        sim.step()
        fs = sim.contact_forces("dyn")
        if sum(v for b, v in fs.items() if b in palm_set) > 0.5 or sum(fs.values()) > 2.0:
            break
    SHAPE = {**OPEN, **th(p["shape"])}
    MID = {**SHAPE, **{f"{pfx}_{g}_mcp_flex": D(p["mcp1"]) for g in FINGERS},
           **{f"{pfx}_{g}_curl": p["curl1"] for g in FINGERS}}
    FCLOSE = {**MID, **{f"{pfx}_{g}_mcp_flex": D(90) for g in FINGERS}, **{f"{pfx}_{g}_curl": 2.82 for g in FINGERS}}
    CLOSE = {**FCLOSE, **th(p["close"])}
    sim.ramp(0.4, SHAPE)
    sim.ramp(0.5, MID)
    sim.ramp(0.6, FCLOSE)
    sim.ramp(0.6, CLOSE)
    # full effort: every flexor's target past closure by cap / kp (the PD saturated at its cap); the dynamometer is
    # released (held by the hand alone, no gravity): the fingers' pull and the palm + thumb's push now balance
    for a in hp.actuators:
        if a.get("grip_channel") and a["kp"] > 0 and (thumb_full or a.get("finger") != "thumb"):
            i, hi = sim.act[a["name"]], float(a["ctrlrange"][1]) + a["cap_flex"] / a["kp"]
            m.actuator_ctrlrange[i, 1] = hi          # as body.load_body extends a flexor's ctrlrange
            d.ctrl[i] = hi
    d.eq_active[m.equality("dyn_hold").id] = 0
    sim.step(int(round(hold / m.opt.timestep)))
    rec = []
    f6 = np.zeros(6)
    for _ in range(int(round(0.25 / m.opt.timestep / 5))):
        sim.step(5)
        F = {"fingers": np.zeros(3), "palm_thumb": np.zeros(3)}
        by: dict[str, float] = {}
        tot = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if cid not in (b1, b2):
                continue
            other = m.body(b2 if b1 == cid else b1).name
            mujoco.mj_contactForce(m, d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]          # world, on body2 (from body1)
            on_dyn = fw if b2 == cid else -fw
            dg = _digit(other, side)
            F["fingers" if dg in FINGERS else "palm_thumb"] += on_dyn
            by[dg] = by.get(dg, 0.0) + float(f6[0])
            tot += float(f6[0])
        rec.append((F, by, tot))
    Ff = np.mean([r[0]["fingers"] for r in rec], axis=0)
    Fp = np.mean([r[0]["palm_thumb"] for r in rec], axis=0)
    by = {k: float(np.mean([r[1].get(k, 0.0) for r in rec])) for k in sorted({k for r in rec for k in r[1]})}
    return {"cx_frac": cx_frac, "span_m": span, "squeeze_N": float(np.linalg.norm(Ff)), "squeeze_kgf": float(np.linalg.norm(Ff)) / 9.80665,
            "palm_thumb_N": float(np.linalg.norm(Fp)), "imbalance_N": float(np.linalg.norm(Ff + Fp)),
            "normal_sum_N": float(np.mean([r[2] for r in rec])), "by_digit_normal_N": {k: round(v, 2) for k, v in by.items()},
            "dyn_drift_mm": 1000 * float(np.linalg.norm(d.xpos[cid] - cyl_c)), "thumb_full": thumb_full,
            "finite": bool(np.isfinite(d.qpos).all()),
            "caps_flex_Nm": {a["name"]: a["cap_flex"] for a in hp.actuators if a.get("grip_channel")}}


def _digit(body: str, side: str) -> str:
    b = body.replace(f"{side}Hand", "")
    for k, s in (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("little", "Pinky")):
        if b.startswith(s) and not b.startswith(f"{s}1"):
            return k
    return "palm"


# ---- segment masses -------------------------------------------------------------------------------------------------
# % of body mass (references verifier, results/body_v3/references.json). de Leva 1996 (J Biomech 29:1223, table 4:
# Zatsiorsky's 100 men 24 y / 15 women 19 y, physical-education students; joint-centre boundaries; lower trunk = hip
# joint centres to the omphalion); Dumas, Cheze & Verriest 2007 (J Biomech 40:543; a general adult population;
# pelvis = L5/S1 to the hip joint centres, torso = C7/T1 to L5/S1); Dempster 1955 via Winter table 4.1.
DE_LEVA = {"head_neck": (6.94, 6.68), "trunk": (43.46, 42.57), "lower_trunk": (11.17, 12.47), "upper_arm": (2.71, 2.55),
           "forearm": (1.62, 1.38), "hand": (0.61, 0.56), "thigh": (14.16, 14.78), "shank": (4.33, 4.81),
           "foot": (1.37, 1.29)}
DE_LEVA_LENGTH_MM = {"lower_trunk": (145.7, 181.5), "trunk": (531.9, 529.3)}
DUMAS = {"head_neck": (6.7, 6.7), "trunk": (33.3 + 14.2, 30.4 + 14.7), "pelvis": (14.2, 14.7), "upper_arm": (2.4, 2.3),
         "forearm": (1.7, 1.4), "hand": (0.6, 0.5), "thigh": (12.3, 14.6), "shank": (4.8, 4.5), "foot": (1.2, 1.0)}
DEMPSTER = {"head_neck": 8.1, "trunk": 49.7, "pelvis": 14.2, "upper_arm": 2.8, "forearm": 1.6, "hand": 0.6,
            "thigh": 10.0, "shank": 4.65, "foot": 1.45}
SEGMENT_LINKS = {"head_neck": ("Head", "Neck1", "Neck2"),
                 "trunk": ("Hips", "Spine1", "Spine2", "Chest", "RightShoulder", "LeftShoulder"),
                 "pelvis": ("Hips",), "upper_arm": ("RightArm",), "forearm": ("RightForeArm",), "hand": ("RightHand*",),
                 "thigh": ("RightLeg",), "shank": ("RightShin",), "foot": ("RightFoot", "RightToeBase")}


def _fractions(masses: dict[str, float]) -> dict[str, float]:
    M = sum(masses.values())
    out = {}
    for seg, links in SEGMENT_LINKS.items():
        m = sum(v for n, v in masses.items() for L in links if (n.startswith(L[:-1]) if L.endswith("*") else n == L))
        out[seg] = 100.0 * m / M
    out["pelvis_plus_thighs"] = out["pelvis"] + 2 * out["thigh"]
    return out


def segment_masses(subject: dict | None = None) -> dict:
    """% of body mass per segment (right side) of a generated SMPL-X subject against de Leva, Dumas and Dempster, plus
    the trunk re-cut at the omphalion (de Leva's lower-trunk boundary, from its lengths scaled by this trunk's) and at
    SMPL-X's pelvis joint (near L5/S1, Dumas's pelvis boundary), from the interior cells; c000's (body.xml) for
    context."""
    import xml.etree.ElementTree as ET
    from hoigenbench.sim import smplx_body as S
    from hoigenbench.sim.body import body_dir
    subj = dict(subject or {"set": "smplx", "version": "v1_1", "id": "neutral"})
    js = json.loads((body_dir(subj) / "subject.json").read_text())
    masses = js["inertia"]["segment_mass_kg"]
    res = {"subject": subj, "total_kg": sum(masses.values()), "pct": _fractions(masses),
           "de_leva_pct_m_f": DE_LEVA, "dumas_pct_m_f": DUMAS, "dempster_pct": DEMPSTER,
           "de_leva_pelvis_plus_thighs": [DE_LEVA["lower_trunk"][i] + 2 * DE_LEVA["thigh"][i] for i in (0, 1)],
           "dumas_pelvis_plus_thighs": [DUMAS["pelvis"][i] + 2 * DUMAS["thigh"][i] for i in (0, 1)],
           "whole_body": js["inertia"].get("whole_body"), "region_density_kg_m3": js["inertia"].get("region_density_kg_m3")}
    # trunk re-cuts from the interior cells (the same cells and densities as body.xml's inertials)
    g = S._Gen(subj["id"], S.gender_of(subj["id"]))
    X, vv, own, _, vol, _ = S.interior_cells(g)
    dens = {l: masses[l] / max(float(vv[own == l].sum()), 1e-12) for l in masses}
    mcell = vv * np.array([dens[str(l)] for l in own])
    M = float(mcell.sum())
    trunk = np.isin(own, SEGMENT_LINKS["trunk"])
    hjc = float(g.pos["RightLeg"][2])
    L_trunk = float(g.pos["Neck1"][2] - hjc)
    cuts = {"omphalion_men": hjc + DE_LEVA_LENGTH_MM["lower_trunk"][0] / DE_LEVA_LENGTH_MM["trunk"][0] * L_trunk,
            "omphalion_women": hjc + DE_LEVA_LENGTH_MM["lower_trunk"][1] / DE_LEVA_LENGTH_MM["trunk"][1] * L_trunk,
            "smplx_pelvis_joint": float(g.pos["Hips"][2]), "smplx_spine1_joint": float(g.pos["Spine1"][2])}
    res["trunk_cuts"] = {k: {"z_m": z, "above_hip_joints_mm": 1000 * (z - hjc),
                             "lower_trunk_pct": 100.0 * float(mcell[trunk & (X[:, 2] < z)].sum()) / M}
                         for k, z in cuts.items()}
    res["trunk_length_m"] = L_trunk
    # c000 (SOMA-X body.xml, uniform 980 kg/m^3) for context
    c = ET.parse(body_dir({"set": "clinicians", "version": "v2", "id": "c000"}) / "body.xml").getroot()
    cm = {b.get("name"): float(b.find("inertial").get("mass")) for b in c.iter("body") if b.find("inertial") is not None}
    res["c000_pct"] = _fractions(cm)
    return res


# ---- report ---------------------------------------------------------------------------------------------------------
def run(subject: dict | None = None, with_grip: bool = True, preset: str | None = "v3",
        grip_hand: str | None = None) -> dict:
    from hoigenbench.sim import strength as ST
    from hoigenbench.sim.body import DEFAULT_SUBJECT
    subj = {**DEFAULT_SUBJECT, **(subject or {})}
    t0 = time.time()
    prof = ST.profile(subj)
    res = {"subject": {k: subj[k] for k in ("set", "version", "id")}, "profile": prof,
           "model": {"reference": ST.REFERENCE, "ref_age": ST.REF_AGE, "harbo": ST.HARBO, "group_of": ST.GROUP_OF,
                     "factors": {g: ST.factor(g, prof) for g in ST.HARBO},
                     "harbo_Nm": {g: ST.harbo(g, prof) for g in ST.HARBO},
                     "grip_factor": ST.grip_factor(subj), "thumb_factor": ST.thumb_factor(subj),
                     "grip_norm_N": ST.grip_norm_n(prof)},
           "isometric": isometric(subj, preset)}
    hand, opts = rig_body(preset)
    res["rig_body"] = {"preset": preset, "isometric_hand": hand, "options": opts,
                       "grip_hand": grip_hand or hand, "grip_preset": preset or "v3"}
    res["provenance"] = provenance()
    if with_grip:
        res["grip"] = grip(subj, preset=preset or "v3", hand=grip_hand or hand)
    res["wall_s"] = round(time.time() - t0, 1)
    return res


def table(res: dict) -> str:
    rows = [f"{'test':28s} {'angle':>6s} {'cap':>7s} {'sim':>7s} (act {'':>5s} pas)  norms (sim / norm)"]
    for r in res["isometric"]:
        ns = "  ".join(f"{n['source']} {n['Nm']:.1f} ({n['sim_over_norm']:.2f})" for n in r["norms"])
        rows.append(f"{r['label']:28s} {r['angle_deg']:6.0f} {r['cap_Nm']:7.1f} {r['reading_Nm']:7.1f} "
                    f"({r['actuator_Nm']:6.1f} {r['passive_Nm']:6.1f})  {ns}")
    if "grip" in res:
        g = res["grip"]
        rows.append(f"grip {1000 * g['span_m']:.0f} mm: squeeze {g['squeeze_N']:.0f} N ({g['squeeze_kgf']:.1f} kgf; trials "
                    f"{[round(t['squeeze_N']) for t in g['trials']]}), sum of normal forces {g['normal_sum_N']:.0f} N; "
                    f"[MAT] norm {res['model']['grip_norm_N']:.0f} N (sim / norm {g['squeeze_N'] / res['model']['grip_norm_N']:.2f})")
    return "\n".join(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--subject", default=None, help="set/version/id (default clinicians/v2/c000)")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--no-grip", action="store_true")
    ap.add_argument("--masses", action="store_true", help="also the segment masses (SMPL-X) -> segment_masses.json")
    ap.add_argument("--preset", default="v3", help="body preset of the rigs' hand and options ('none': hand v2 and "
                    "load_body's defaults, the earlier protocol)")
    ap.add_argument("--grip-hand", default=None, help="the dynamometer's hand (default: the preset's)")
    ap.add_argument("--tag", default="", help="suffix of the output file name")
    a = ap.parse_args(argv)
    subj = dict(zip(("set", "version", "id"), a.subject.split("/"))) if a.subject else None
    res = run(subj, with_grip=not a.no_grip, preset=None if a.preset.lower() == "none" else a.preset,
              grip_hand=a.grip_hand)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = res["subject"]
    path = out / f"{s['set']}_{s['version']}_{s['id']}{'_' + a.tag if a.tag else ''}.json"
    path.write_text(json.dumps(res, indent=1, default=float))
    print(table(res))
    print(f"-> {path} ({res['wall_s']} s)")
    if a.masses:
        sm = segment_masses(subj if subj and subj.get("set") == "smplx" else None)
        (out / "segment_masses.json").write_text(json.dumps(sm, indent=1, default=float))
        print("segment % of body mass:", {k: round(v, 2) for k, v in sm["pct"].items()}, "total", round(sm["total_kg"], 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
