"""Skin friction rig (2026-11-14): the sim's effective static and kinetic friction of the
hand's skin on a flat plastic plate and on the drink_water cap, measured the way the human experiments measure it, and
the consequences of the skin options (contact_model.SKIN_STATE, the bottle's cap_knurl). RIGS, not solutions: what
holds and drives the finger is a scripted stand-in (labelled per experiment). Output: results/physics/friction/.

Contact model as the scene builds it (body preset v3, contact v3): the SMPL-X neutral right hand's index tip pad
(hoigenbench.sim.pads.build_pads with contact_model.pad_params("v3"): dynamic 9-sphere ring, progressive pulp,
mu(F) = 1.43 F^-0.345 clipped 0.6-1.5, priority 1), its thenar pad (static 7-point pad, mu 1.0) and rigid hand
colliders with contact_model.hand_skin("v3") (HAND_SKIN_V3: mu 1.0, torsion 4.33 mm, priority 1) as capsules the size of
the SMPL-X index proximal phalanx (r 9.5 mm) and of a palm piece (r 15 mm). Objects carry their own contact
(bottle.PROP_CONTACT / CORE_CONTACT); with the skin's priority 1 the skin's parameters govern (as in the scene). Solver:
the task's (implicitfast, elliptic cone, impratio 10, CG 300, noslip 10, dt 2 ms). With contact v3 there is no
material dependence: PP (cap), PET (bottle) and glass (cup) give the same contact (contact_model.MATERIAL_FRICTION is
off and its factors are 1.0), so "the plate" stands for all three.

Experiments
  flat   one skin piece pressed on a flat plate with a constant normal force F (0.5-20 N), settled 0.4 s; then
         (a) slip onset ("static"; Seo & Armstrong 2009, Buchholz et al. 1988, Andre et al. 2011 measure this): the
             tangential load on the plate ramped at rate_s (1 x F N/s by default) until the plate has moved 0.5 mm
             relative to the finger; mu_s = the contact's tangential force / normal force at that moment;
         (b) steady sliding ("kinetic"; Tomlinson 2009, Bobjer et al. 1993): the plate dragged at 15 mm/s (Tomlinson's
             14-20 mm/s) by a stiff servo for 1 s; mu_k = median tangential / normal force over the last half.
         Skin states: None (the calibrated law), "dry", "washed" (contact_model.SKIN_STATE).
  cap    the same index tip pad pressed radially on the task's cap (the engaged cap of threaded_bottle with drink_water's
         params, cap held: thread friction 10 N m), finger pointing down the cap axis, pad centre at 55 % of the cap
         height (as cap_twist_rig); a torque about the cap axis on the finger's carrier ramped at 1 x F x R_cap N m/s
         until the contact point has moved 0.5 mm over the cap: the effective static mu_eff = T / (N r_contact) (the
         friction the cap's surface gives a fingertip pushed round it), at several azimuths over the 16 flats (smooth
         walls) and with cap_knurl 60 / 120 (ribs vs grooves under the pad).
  twist  consequences on the cap twist rig (validation/cap_twist_rig.py: three pads, the tripod layout, turning carrier):
         capacity (cap held, sliding torque vs squeeze per pad) and strokes (real thread from the seat, 30 deg strokes)
         for each skin state x cap surface.
  harness the skill harness specs bottle_wrap_lift and cap_pinch_carry (hoigenbench.harness, in this process, one seed
         set per process) with a skin state on; `--unaware` keeps the skills' friction model (contact_model.mu_load,
         read by grip.py / pinch.py / twist.py) at the calibrated law, i.e. skills that do not know the skin changed.

Run:  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -m hoigenbench.validation.skin_friction_rig flat|cap|twist_capacity|
      twist_strokes [--state washed] ...
      .venv/bin/python -m hoigenbench.validation.skin_friction_rig harness <spec> <state|none> [--unaware] [--seeds a,b]
Out:  results/physics/friction/*.json (harness: results/physics/friction/harness/<spec>/<tag>/)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "physics" / "friction"
DT = 0.002
OPTION = ('timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" iterations="300" '
          'ls_iterations="50" tolerance="1e-8" noslip_iterations="10"')
SUBJECT = {"set": "smplx", "version": "v1_1", "id": "neutral"}
R_SKIN, R_BONE, Z_BONE = 0.0065, 0.004, 0.0025
SLIP_MM = 0.5                         # slip onset: 0.5 mm of relative motion (Seo & Armstrong: first visible movement)
FLAT_FORCES = (0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0)
STATES = (None, "dry", "washed")

# ---- human data (V = read in the primary source, V-cit = quoted by a
# secondary source, read-from-figure values are approximate). Each: load(s) N, mu, conditions.
HUMAN = [
    {"src": "Andre et al. 2011 via Adams et al. 2013 Table 2 (fits)", "label": "V", "surface": "glass", "kind": "static",
     "skin": "washed 15 min before; dry (AG) / moist (GC) subject", "points": [[0.59, 1.1], [0.58, 2.3], [5.4, 0.8],
                                                                          [5.2, 1.0]]},
    {"src": "Tomlinson 2009 thesis Table 4.1", "label": "V", "surface": "PP (Ra 1.23 um)", "kind": "kinetic",
     "skin": "washed, 1 subject, moist trials (>65 au) discarded, 14-20 mm/s", "band": [2.0, 20.0, 0.26]},
    {"src": "Tomlinson 2009 thesis Table 4.2 (Philips rig, < 2 N)", "label": "V", "surface": "PP", "kind": "kinetic",
     "skin": "washed, 1 subject", "band": [0.4, 2.0, 0.36]},
    {"src": "Tomlinson 2009 thesis App. 6 (32 volunteers, slope)", "label": "V", "surface": "glass (slide)",
     "kind": "kinetic", "skin": "washed", "band": [1.0, 10.0, 0.98], "sd": 0.37},
    {"src": "Canty, Lewis & Yoxall 2013 Fig. 18", "label": "V (read from figure)", "surface": "PP lid", "kind": "static",
     "skin": "cleaned and dried between trials, 1 subject", "points": [[20.0, 0.28]]},
    {"src": "Lewis et al. 2007 via Derler & Gerhardt 2012 Table 3", "label": "V-cit", "surface": "packaging (2 plastics, "
     "lacquered Al, paper)", "kind": "static", "skin": "washed, 1 subject", "range": [20.0, 0.16, 0.31]},
    {"src": "Liu et al. 2008 Fig. 4", "label": "V (read from figure)", "surface": "PP (EPDM-modified)",
     "kind": "kinetic", "skin": "washed 15 min before, 1 subject", "points": [[0.5, 0.31]]},
    {"src": "Pasumarty et al. 2011 via Adams 2013", "label": "V-cit", "surface": "PP / glass", "kind": "kinetic",
     "skin": "initial (un-occluded) -> steady occluded", "points": [[0.2, 0.37], [0.2, 0.23], [0.2, 3.6], [0.2, 3.1]]},
    {"src": "Seo & Armstrong 2009 Table 1", "label": "V", "surface": "aluminium", "kind": "static",
     "skin": "washed 10 min before, 12 subjects", "points": [[1.6, 0.6], [10.8, 0.4], [19.6, 0.4]]},
    {"src": "Buchholz et al. 1988 Table 2", "label": "V", "surface": "smooth vinyl rubber", "kind": "static",
     "skin": "washed, dried between trials, 7 subjects", "range": [29.4, 0.49, 0.56]},
    {"src": "Bobjer et al. 1993 abstract", "label": "V", "surface": "polycarbonate", "kind": "kinetic",
     "skin": "washed, 14 men", "points": [[1.0, 2.22], [20.0, 0.85]]},
    {"src": "Derler & Gerhardt 2012", "label": "V", "surface": "review", "kind": "-",
     "skin": "dry ~0.5 (median 0.47), moist > 1", "band": [0.5, 20.0, 0.5]},
]


def _fv(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.ravel(v))


def _quat_of(R) -> str:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return _fv(q)


def set_state(state) -> None:
    """contact_model.SKIN_STATE for the next builds (None: the calibrated law)."""
    from hoigenbench.sim import contact_model as cm
    cm.SKIN_STATE = state


def subject_pads() -> dict[str, tuple[float, float]]:
    """(length, width) m of the SMPL-X neutral right hand's index tip pad and thenar pad."""
    from hoigenbench.sim import hand as H
    g = H.hand_geometry(SUBJECT, "Right", pads=True)
    out = {}
    for pg in g["pads"]:
        j = H.JOINTS[pg["joint"]]
        if pg["kind"] == "tip" and str(j).startswith("Index"):
            out["tip"] = (float(pg["length"]), float(pg["width"]))
        if pg["kind"] == "thenar":
            out["thenar"] = (float(pg["length"]), float(pg["width"]))
    return out


# ---------------------------------------------------------------------------------------------------- flat plate

def skin_piece(name: str, piece: str):
    """(XML inside the finger body, default_xml, pad parts | None) of a skin piece in a finger frame (x distal, palmar
    normal -z, skin surface at z = -R_SKIN): "tip" (index tip pad over its bone), "thenar" (palm pad), "phalanx" /
    "palm" (rigid capsules r 9.5 / 15 mm with the hand's rigid skin)."""
    from hoigenbench.sim import contact_model as cm
    from hoigenbench.sim.pads import PadAnchor, build_pads
    skin = cm.hand_skin("v3", {})
    attr = " ".join(f'{k}="{v}"' for k, v in skin.items())
    if piece in ("tip", "thenar"):
        L, W = subject_pads()[piece]
        an = PadAnchor(body=name, entity=name, pos=(0.0, 0.0, -R_SKIN), normal=(0.0, 0.0, -1.0), axis=(1.0, 0.0, 0.0),
                       length=L, width=W, kind=piece)
        parts = build_pads([an], cm.pad_params("v3"))
        bone = (f'<geom name="{name}_bone" type="capsule" size="{R_BONE} {0.4 * L:.6g}" pos="0 0 {Z_BONE}" '
                f'euler="0 1.5708 0" {attr} mass="0.01"/>')
        return bone + parts.children_xml[name], parts.default_xml, parts
    r = {"phalanx": 0.0095, "palm": 0.015}[piece]
    return (f'<geom name="{name}_bone" type="capsule" size="{r} 0.010" pos="0 0 {r - R_SKIN:.6g}" euler="0 1.5708 0" '
            f'{attr} mass="0.01"/>'), "", None


def flat_rig(piece: str):
    """The finger fixed palm-down at the origin on a stiff, heavy mount slide (so the pad slide's invweight0 is a hand's,
    tools/contact_study.py), the plate below on (z slide, x slide): pushed up by motor 'push' (ctrl = F), loaded along +x
    by 'shear' (constant load: kp = 0, bias = load; or a stiff servo for steady sliding)."""
    import mujoco
    from hoigenbench.sim.objects.bottle import PROP_CONTACT
    fx, dflt, parts = skin_piece("f", piece)
    xml = f"""<mujoco><compiler angle="radian" autolimits="true"/><option {OPTION}/><size memory="50M"/>
<default>{dflt}</default><custom>{parts.custom_xml if parts is not None else ""}</custom>
<worldbody><body name="f" pos="0 0 0"><joint name="f_mount" type="slide" axis="0 1 0" armature="10" stiffness="1e6"
 damping="1e3"/><geom name="f_mount_g" type="sphere" size="0.002" pos="0 0 0.03" mass="0.01" contype="0" conaffinity="0"/>
{fx}</body>
<body name="plate" pos="0 0 {-R_SKIN - 0.0005}" gravcomp="1">
<joint name="pz" type="slide" axis="0 0 1" armature="0.2" damping="2"/>
<joint name="px" type="slide" axis="1 0 0" armature="0.02"/>
<geom name="tgt" type="box" size="0.04 0.04 0.005" pos="0 0 -0.005" {PROP_CONTACT} mass="0.02"/></body></worldbody>
<contact>{parts.contact_xml if parts is not None else ""}</contact>
<actuator><motor name="push" joint="pz" ctrlrange="-100 100"/><position name="shear" joint="px" kp="0" kv="0"/></actuator>
</mujoco>"""
    if "<custom></custom>" in xml:
        xml = xml.replace("<custom></custom>", "")
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    from hoigenbench.sim.pads import runtime_hook
    hk = runtime_hook(m, parts) if parts is not None else None
    if hk is not None:
        hk.reset(m, d)
    return m, d, parts, hk


def _servo(m, a: int, kp: float, kv: float, bias: float = 0.0) -> None:
    m.actuator_gainprm[a, 0] = kp
    m.actuator_biasprm[a, 0] = bias
    m.actuator_biasprm[a, 1] = -kp
    m.actuator_biasprm[a, 2] = -kv


def _contact_ft(m, d, body_a: set, body_b: set, axis: np.ndarray | None = None) -> tuple[float, float, int]:
    """(normal force sum, tangential force on body_b along `axis` (or the magnitude of its sum), number of contacts)."""
    import mujoco
    fn, ft, n, f6 = 0.0, np.zeros(3), 0, np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if (b1 in body_a and b2 in body_b) or (b2 in body_a and b1 in body_b):
            mujoco.mj_contactForce(m, d, i, f6)
            fr = c.frame.reshape(3, 3)
            fw = fr.T @ f6[:3]                       # force on geom2 from geom1 (world)
            if b1 in body_b:
                fw = -fw
            nrm = fr[0]
            fn += abs(f6[0])
            ft += fw - (fw @ nrm) * nrm
            n += 1
    return fn, (float(ft @ axis) if axis is not None else float(np.linalg.norm(ft))), n


def _step(m, d, hk, n: int = 1) -> None:
    import mujoco
    for _ in range(n):
        if hk is not None:
            hk.before_step(m, d)
        mujoco.mj_step(m, d)


def flat_one(piece: str, F: float, state=None, rate_k: float = 1.0, v_k: float = 0.015) -> dict:
    """Slip onset (load ramp) and steady sliding (15 mm/s) of one skin piece on the plate at normal force F."""
    import mujoco
    set_state(state)
    m, d, parts, hk = flat_rig(piece)
    fb = {i for i in range(m.nbody) if m.body(i).name.startswith("f")}
    pb = {m.body("plate").id}
    jx = m.jnt_qposadr[m.joint("px").id]
    a_sh = m.actuator("shear").id
    d.ctrl[0] = F
    _step(m, d, hk, int(0.4 / DT))
    fn0, _, n0 = _contact_ft(m, d, fb, pb)
    pstate = None
    if parts is not None and hk is not None:
        from hoigenbench.sim.pads import pad_state
        ps = pad_state(m, d, parts)
        pstate = {k: round(v, 6) for k, v in next(iter(ps.values())).items()} if ps else None
    snap = (d.qpos.copy(), d.qvel.copy(), d.time)

    def restore():
        d.qpos[:], d.qvel[:] = snap[0], snap[1]
        d.time = snap[2]
        if hk is not None:
            hk.reset(m, d)
        mujoco.mj_forward(m, d)

    # (a) slip onset under a ramped load: the first step at which the plate slides at > 2 mm/s or has moved 0.5 mm
    # (pre-slip creep of the soft constraint stays < 0.1 mm/s); mu_s = the applied load at the step before / F (as
    # Buchholz 1988: "the normal force at which the dynamometer began to slip"), and the contact's own ratio there
    restore()
    x0 = float(d.qpos[jx])
    vx = m.jnt_dofadr[m.joint("px").id]
    rate = rate_k * F                                     # N/s
    onset = None
    t_max = 3.5
    ex = np.array([1.0, 0.0, 0.0])
    hist = []
    for i in range(int(t_max / DT)):
        load = rate * (i + 1) * DT
        _servo(m, a_sh, 0.0, 0.0, bias=load)
        _step(m, d, hk)
        dx = float(d.qpos[jx]) - x0
        fn, ft, _ = _contact_ft(m, d, fb, pb, ex)
        hist.append((load, dx, fn, ft))
        if i > 5 and (abs(d.qvel[vx]) > 2e-3 or abs(dx) > SLIP_MM * 1e-3):
            h = hist[-2]
            onset = {"load_N": round(h[0], 4), "mu_s": round(h[0] / F, 4), "ft_N": round(abs(h[3]), 4),
                     "fn_N": round(h[2], 4), "mu_s_contact": round(abs(h[3]) / max(h[2], 1e-9), 4),
                     "t_s": round(i * DT, 3), "dx_mm": round(1e3 * h[1], 4)}
            break
    # pre-slip displacement at 50 % / 90 % of the onset load
    pre = {}
    if onset is not None:
        for q in (0.5, 0.9):
            j = next((j for j, h in enumerate(hist) if h[0] >= q * onset["load_N"]), None)
            pre[f"dx_at_{int(q * 100)}pct_mm"] = round(1e3 * hist[j][1], 4) if j is not None else None
    _servo(m, a_sh, 0.0, 0.0, 0.0)
    # (b) steady sliding at 5 mm/s (contact_study's speed) and at v_k (15 mm/s, Tomlinson's 14-20 mm/s)
    vz = m.jnt_dofadr[m.joint("pz").id]
    mu_k = {}
    for v in (0.005, v_k):
        restore()
        q0 = float(d.qpos[jx])
        # the stiff servo's kp is explicit: 0.5 kg keeps omega dt < 0.5; the plate's normal dof gets 2 kg
        m.dof_armature[vx] = 0.5
        m.dof_armature[vz] = 2.0
        _servo(m, a_sh, 2e4, 100.0)
        ratios, lost = [], 0
        for i in range(int(1.0 / DT)):
            d.ctrl[a_sh] = q0 + v * (i + 1) * DT
            _step(m, d, hk)
            fn, ft, n = _contact_ft(m, d, fb, pb, ex)
            ratios.append(abs(ft) / max(fn, 1e-9))
            lost += int(n == 0 and i > len(range(int(1.0 / DT))) // 2)
        _servo(m, a_sh, 0.0, 0.0, 0.0)
        m.dof_armature[vx] = 0.02
        m.dof_armature[vz] = 0.2
        # steps without contact in the second half: MuJoCo's soft-cone lift (a sliding contact's normal separation
        # grows with the sliding speed) lifts the free plate off at light loads and 15 mm/s
        mu_k[f"{int(round(v * 1e3))}"] = {"mu_k": round(float(np.median(ratios[len(ratios) // 2:])), 4),
                                         "steps_without_contact": lost}
    set_state(None)
    return {"piece": piece, "F": F, "state": state, "fn_settled_N": round(fn0, 4), "contacts": n0, "pad_state": pstate,
            "onset": onset, **pre, "mu_k": mu_k["5"]["mu_k"], "kinetic": mu_k, "ramp_N_s": rate}


def run_flat(states=STATES, pieces=("tip", "thenar", "phalanx", "palm")) -> dict:
    rows = []
    for st in states:
        for pc in pieces:
            for F in FLAT_FORCES:
                t0 = time.time()
                r = flat_one(pc, F, st)
                rows.append(r)
                o = r["onset"] or {}
                print(f"flat {str(st):7s} {pc:7s} F {F:5.1f}: mu_s {o.get('mu_s')} (onset t {o.get('t_s')} s, "
                      f"pre-slip {r.get('dx_at_90pct_mm')} mm at 90 %) mu_k {r['mu_k']} pts {r['contacts']} "
                      f"({time.time() - t0:.1f} s)", flush=True)
    from hoigenbench.sim import contact_model as cm
    law = [{"F": F, "mu_law": round(cm.mu_law(F), 4), **{f"x{s}": round(cm.mu_law(F) * v, 4)
                                                          for s, v in cm.SKIN_STATE_SCALE.items()}}
           for F in FLAT_FORCES]
    return {"rows": rows, "law": law, "scales": dict(cm.SKIN_STATE_SCALE), "human": HUMAN, "slip_mm": SLIP_MM}


# ---------------------------------------------------------------------------------------------------- cap

def cap_one(F: float, az_deg: float, state=None, knurl: int = 0, tilt_deg: float = 0.0) -> dict:
    """One index tip pad pressed radially on the held cap at azimuth az_deg (cap frame), then a torque about the cap
    axis ramped on its carrier until the contact has moved SLIP_MM over the cap: mu_eff = T / (N r)."""
    from hoigenbench.validation.cap_twist_rig import TwistRig
    set_state(state)
    extra = {"breakaway_torque": 10.0, "running_torque": 10.0}
    if knurl:
        extra["cap_knurl"] = int(knurl)
    rig = TwistRig(extra, alpha_deg=tilt_deg, layout={"index": float(az_deg)})
    m, d = rig.m, rig.d
    a = rig.a_car
    rig.grip(F, 0.6)
    c0 = rig.contacts()["index"]
    r0 = math.hypot(*c0["p"][:2])
    az0 = math.atan2(c0["p"][1], c0["p"][0])
    car0 = rig.carrier()
    # constant-torque drive on the carrier (position actuator turned into a motor: gain 0, bias = torque); the carrier's
    # armature (5e-3 kg m^2, an aid for cap_twist_rig's position servo) and damping are removed here so that the
    # carrier is as light as a finger (~4e-6 kg m^2 about the axis) and slip shows at once
    dc = m.jnt_dofadr[m.joint("carrier").id]
    m.dof_armature[dc] = 1e-6
    m.dof_damping[dc] = 0.0
    m.actuator_gainprm[a, 0] = 0.0
    m.actuator_biasprm[a, 1] = 0.0
    m.actuator_biasprm[a, 2] = 0.0
    rate = 1.0 * F * rig.R_cap                   # N m / s (mu 1 reached at 1 s)
    # first slip: the carrier (= the finger) moves at > 2 mm/s at the contact radius or has turned 0.5 mm beyond its
    # pre-slip rotation; on the flats / ribs the pad then re-catches (stick-slip as it rides towards a corner), so the
    # ramp goes on to gross slip: the carrier past 30 deg (more than one flat, 22.5 deg, or many ribs)
    onset, gross, hist = None, None, []
    dpre = None
    for i in range(int(5.0 / DT)):
        T = rate * (i + 1) * DT
        m.actuator_biasprm[a, 0] = T
        rig.step()
        c = rig.contacts()["index"]
        rot = rig.carrier() - car0
        v = float(d.qvel[dc]) * r0
        hist.append((T, c["T"], c["N"], math.hypot(*c["p"][:2]) if c["N"] > 1e-6 else 0.0, rot))
        if i == 5:
            dpre = rot
        if onset is None and i > 5 and (abs(v) > 2e-3 or abs(rot - dpre) * r0 > SLIP_MM * 1e-3):
            h = hist[-2]
            onset = {"T_applied_Nm": round(h[0], 5), "mu_eff": round(h[0] / max(c0["N"] * r0, 1e-12), 4),
                     "T_contact_Nm": round(abs(h[1]), 5), "N": round(h[2], 4), "r_mm": round(1e3 * h[3], 3),
                     "t_s": round(i * DT, 3), "carrier_deg": round(math.degrees(h[4]), 3)}
        if abs(rot) > math.radians(30.0):
            h = hist[-2]
            gross = {"T_applied_Nm": round(h[0], 5), "mu_eff": round(h[0] / max(c0["N"] * r0, 1e-12), 4),
                     "t_s": round(i * DT, 3), "n_catches": int(sum(1 for k in range(1, len(hist))
                                                                  if hist[k][4] - hist[k - 1][4] > math.radians(0.5)))}
            break
    mu_pad = rig.mu()["index"]                  # the pad's mu(F) now (the runtime law in the rig's model)
    set_state(None)
    return {"F": F, "az_deg": az_deg, "state": state, "knurl": knurl, "tilt_deg": tilt_deg, "N_grip": round(c0["N"], 4),
            "points": c0["n"], "r0_mm": round(1e3 * r0, 3), "mu_pad_law": round(float(mu_pad), 4), "onset": onset,
            "gross": gross}


def run_cap(states=(None, "washed"), forces=(1.0, 2.0, 3.0, 5.0, 8.0)) -> dict:
    rows = []
    # the 16-flat core: flat centre (11.25 deg) and corner (0 deg) and between (5.6); knurls: rib (0) and groove
    # (half a pitch)
    surfaces = [(0, (0.0, 5.625, 11.25)), (60, (0.0, 3.0)), (120, (0.0, 1.5))]
    for st in states:
        for kn, azs in surfaces:
            for az in azs:
                for F in forces:
                    t0 = time.time()
                    r = cap_one(F, az, st, kn)
                    rows.append(r)
                    o = r["onset"] or {}
                    print(f"cap {str(st):7s} knurl {kn:3d} az {az:6.3f} F {F:4.1f}: N {r['N_grip']} pts {r['points']} "
                          f"r {r['r0_mm']} mm mu_pad {r['mu_pad_law']} -> first slip mu_eff {o.get('mu_eff')}, gross "
                          f"{(r['gross'] or {}).get('mu_eff')} ({time.time() - t0:.1f} s)", flush=True)
    return {"rows": rows, "slip_mm": SLIP_MM}


# ---------------------------------------------------------------------------------------------------- twist rig

TWIST_STATES = (None, "dry", "washed")
TWIST_KNURLS = (0, 60, 120)


def run_twist_capacity(states=TWIST_STATES, knurls=TWIST_KNURLS, forces=(1.0, 2.0, 3.0, 5.0, 8.0, 12.0)) -> dict:
    from hoigenbench.validation import cap_twist_rig as R
    rows = []
    orig = R.TwistRig.__init__

    for st in states:
        for kn in knurls:
            for F in forces:
                t0 = time.time()
                set_state(st)
                extra = {"cap_knurl": kn} if kn else {}

                def init(self, bottle_extra=None, *a, _extra=extra, **k):
                    orig(self, {**(bottle_extra or {}), **_extra}, *a, **k)
                R.TwistRig.__init__ = init
                try:
                    r = R.capacity(F, 0.0)
                finally:
                    R.TwistRig.__init__ = orig
                    set_state(None)
                r.pop("rows", None)
                r.update({"state": st, "knurl": kn})
                rows.append(r)
                print(f"twist capacity {str(st):7s} knurl {kn:3d} F {F:4.1f}: sliding {r['torque_sliding']:.4f} peak "
                      f"{r['torque_peak']:.4f} N m (Coulomb {r['coulomb_measured_N']:.4f}, mu {R._rd(r['mu_grip'])}) "
                      f"({time.time() - t0:.0f} s)", flush=True)
    return {"rows": rows, "breakaway_Nm": 0.12, "running_Nm": 0.06}


def run_twist_strokes(states=TWIST_STATES, knurls=TWIST_KNURLS, forces=(2.0, 3.0, 4.0, 6.0, 8.0, 12.0)) -> dict:
    from hoigenbench.validation import cap_twist_rig as R
    rows = []
    for st in states:
        for kn in knurls:
            for F in forces:
                t0 = time.time()
                set_state(st)
                try:
                    r = R.strokes(F, 0.0, None, bottle_extra={"cap_knurl": kn} if kn else None)
                finally:
                    set_state(None)
                r.update({"state": st, "knurl": kn})
                rows.append(r)
                s = r["strokes"]
                print(f"twist strokes {str(st):7s} knurl {kn:3d} F {F:4.1f}: cap " +
                      " ".join(f"{x['cap_deg']:5.1f}/{x['carrier_deg']:4.1f}" for x in s) +
                      f" T max {max(x['torque_max'] for x in s):.3f} ({time.time() - t0:.0f} s)", flush=True)
    return {"rows": rows}


# ---------------------------------------------------------------------------------------------------- real hand

def run_hand(states=STATES, masses=(0.28, 0.4, 0.55)) -> dict:
    """The SMPL-X neutral right hand as preset v3 builds it (capsule colliders, dynamic tip pads, noslip 10), with
    tools/contact_study.py's scripted primitives (fixed closure efforts that do not adapt to friction: tests/
    test_hand_grasp.py's builders): the 10 s power hold of a 68 mm cylinder (0.28 / 0.4 kg as in contact2; 0.55 kg ~
    the full 500 ml bottle) and the IK-placed tripod on a cap-sized cylinder on a torsion spring (torque before 2 deg of
    slip) and on the real threaded cap (60 deg wrist turn), per skin state."""
    os.environ["W3_SUBJECT"] = "smplx/v1_1/neutral"
    sys.path.insert(0, str(ROOT / "tools"))
    import importlib
    import contact_study as cs
    cs = importlib.reload(cs)
    rows = []
    for st in states:
        set_state(st)
        try:
            t0 = time.time()
            tr = cs.hand_tripod("v3_caps", noslip=10, ik=True)
            tr.pop("ik", None)
            rows.append({"kind": "tripod", "state": st, **tr})
            print(f"hand tripod {str(st):7s}: tau(slip<2deg) {tr['tau_slip_lt_2deg']:.3f} N m, pinch sum "
                  f"{tr['pinch_sum_N']:.1f} N, real cap {tr['real_cap_turned_deg']:.1f}/60 deg ({time.time() - t0:.0f} s)",
                  flush=True)
            for ms in masses:
                t0 = time.time()
                r = cs.hand_power_hold("v3_caps", noslip=10, mass=ms)
                r.pop("trace", None)
                rows.append({"kind": "power_hold", "state": st, **r})
                print(f"hand hold {str(st):7s} {ms:.2f} kg: slip {r['slip_hold_mm']:.3f} mm (axial "
                      f"{r['axial_hold_mm']:.3f}), lift {r['lift_m'] * 1e3:.0f} mm, slip in lift {r['slip_lift_mm']:.2f}"
                      f" mm, grip {r['grip_N']:.0f} N ({time.time() - t0:.0f} s)", flush=True)
        finally:
            set_state(None)
    return {"rows": rows}


# ---------------------------------------------------------------------------------------------------- harness

def run_harness(spec_name: str, state, unaware: bool = False, seeds: list[int] | None = None, tag: str | None = None,
                cap_knurl: int = 0) -> dict:
    """One harness spec in this process (n_jobs 1) with SKIN_STATE = state (and optionally the knurled cap). unaware:
    contact_model.mu_load stays the calibrated law (the skills' grip regulators do not know the skin changed)."""
    from hoigenbench.sim import contact_model as cm
    from hoigenbench.harness.spec import load_spec
    from hoigenbench.harness.runner import run_spec
    spec = load_spec(spec_name, {"scene": {"objects": {"bottle": {"params": {"cap_knurl": int(cap_knurl)}}}}}
                     if cap_knurl else None)
    set_state(state)
    law = cm.mu_load
    if unaware:
        cm.mu_load = cm.mu_law
    tag = tag or f"p_{state or 'natural'}{'_unaware' if unaware else ''}{f'_knurl{cap_knurl}' if cap_knurl else ''}"
    sl = None
    if seeds:
        allseeds = [(s, "tuned") for s in spec.seeds.get("tuned", [])] + [(s, "held_out") for s in
                                                                          spec.seeds.get("held_out", [])]
        sl = [x for x in allseeds if x[0] in seeds]
    try:
        summary = run_spec(spec, tag=tag, seeds=sl, jobs=1, root=OUT / "harness", keyframes="none")
    finally:
        cm.mu_load = law
        set_state(None)
    return summary


# ---------------------------------------------------------------------------------------------------- main

def _save(name: str, data) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}.json"
    f.write_text(json.dumps(data, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)))
    return f


def _states(arg: str | None):
    if arg is None:
        return None
    return tuple(None if s in ("none", "natural", "None") else s for s in arg.split(","))


def main(argv) -> int:
    args = argv[1:]
    if not args:
        print(__doc__)
        return 1
    what = args[0]
    opt = {}
    rest = []
    i = 1
    while i < len(args):
        if args[i].startswith("--"):
            k = args[i][2:]
            if k in ("unaware",):
                opt[k] = True
                i += 1
            else:
                opt[k] = args[i + 1]
                i += 2
        else:
            rest.append(args[i])
            i += 1
    t0 = time.time()
    suffix = opt.get("suffix", "")
    if what == "flat":
        kw = {}
        if "states" in opt:
            kw["states"] = _states(opt["states"])
        if "pieces" in opt:
            kw["pieces"] = tuple(opt["pieces"].split(","))
        data = run_flat(**kw)
    elif what == "cap":
        kw = {"states": _states(opt["states"])} if "states" in opt else {}
        data = run_cap(**kw)
    elif what in ("twist_capacity", "twist_strokes"):
        kw = {}
        if "states" in opt:
            kw["states"] = _states(opt["states"])
        if "knurls" in opt:
            kw["knurls"] = tuple(int(x) for x in opt["knurls"].split(","))
        if "forces" in opt:
            kw["forces"] = tuple(float(x) for x in opt["forces"].split(","))
        data = (run_twist_capacity if what == "twist_capacity" else run_twist_strokes)(**kw)
    elif what == "hand":
        kw = {"states": _states(opt["states"])} if "states" in opt else {}
        data = run_hand(**kw)
    elif what == "harness":
        spec, st = rest[0], _states(rest[1])[0]
        seeds = [int(x) for x in opt["seeds"].split(",")] if "seeds" in opt else None
        summary = run_harness(spec, st, bool(opt.get("unaware")), seeds, opt.get("tag"), int(opt.get("knurl", 0)))
        print(json.dumps({k: summary.get(k) for k in ("spec", "tag", "n_ok", "n", "success_rate")
                          if isinstance(summary, dict)}, default=str))
        return 0
    else:
        raise SystemExit(f"unknown experiment {what!r}")
    data["wall_s"] = round(time.time() - t0, 1)
    print("wrote", _save(what + suffix, data))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
