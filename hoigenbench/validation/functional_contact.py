"""Functional realism, group 5: the contact regression rig (hoigenbench.validation.functional).

* Inclined plane (a permanent regression test): a 0.2 kg box carrying the contact
  parameters of one of the subject's skin colliders (as compiled in drink_water's scene: the rigid palm capsule, a
  forearm capsule; not the fingertip pads, whose friction follows their load each step) on a plane carrying the
  parameters of the
  cup's wall ("glass") or the bottle's body ("plastic"), under the scene's own solver options; the plane tilts at
  2 deg/s until the box slides (1 cm/s along the slope). The slip angle must equal atan(mu) of the parameters MuJoCo
  combines (priority, else max) within 1 deg (Coulomb consistency: catches solver-option drift), and mu = tan(slip
  angle) is compared with skin-on-glass / skin-on-plastic data at a light (2 N) load.
* Fingertip pad (tools/contact_study.py's plate rig, the rig the pads are validated with, via its
  `press_slip_twist`: the subject's right index tip pad on a stiff mount, a flat plate pressed into it with a
  constant force, 0.4 s settle; dragged at 5 mm/s for the sliding ratio; turned at 20 deg/s for the torsion):
  - light-load friction at 1 and 2 N (skin on glass), and the friction row at 15, 20, 25 N per digit (skin: mu 0.3-0.7
    there);
  - compliance at 0.5 and 1 N (Wu et al. 2003's fit band);
  - torsion T / F at 1, 2, 5, 10, 20 N (du Bois de Dunilac et al. 2023, +-1 SD ok, +-2 SD warn).
"""
from __future__ import annotations

import importlib
import math
import os
import sys

import numpy as np

from hoigenbench.validation.functional import REPO, Rig, check, mu_fingerpad_band, ref_band_at

G = "Contact rig"
INTEGRATOR = {0: "Euler", 1: "RK4", 2: "implicit", 3: "implicitfast"}
SOLVER = {0: "PGS", 1: "CG", 2: "Newton"}
CONE = {0: "pyramidal", 1: "elliptic"}
PAD_RIG = {"smplx_v3": ("smplx/v1_1/neutral", "ring9", "v3"), "c000_v3": (None, "ring9", "v3"),
           "c000_v2": (None, "cross5", "v2")}


def _geom_attr(m, g: int) -> str:
    f = " ".join(f"{x:.9g}" for x in m.geom_friction[g])
    sr = " ".join(f"{x:.9g}" for x in m.geom_solref[g])
    si = " ".join(f"{x:.9g}" for x in m.geom_solimp[g])
    return (f'friction="{f}" solref="{sr}" solimp="{si}" condim="{int(m.geom_condim[g])}" '
            f'priority="{int(m.geom_priority[g])}" solmix="{float(m.geom_solmix[g]):.9g}"')


def _option(m) -> str:
    o = m.opt
    return (f'<option timestep="{o.timestep:.9g}" integrator="{INTEGRATOR[int(o.integrator)]}" '
            f'solver="{SOLVER[int(o.solver)]}" iterations="{int(o.iterations)}" ls_iterations="{int(o.ls_iterations)}" '
            f'tolerance="{o.tolerance:.9g}" cone="{CONE[int(o.cone)]}" impratio="{o.impratio:.9g}" '
            f'noslip_iterations="{int(o.noslip_iterations)}"/>')


def combined_mu(m, gs: int, go: int) -> float:
    """MuJoCo's sliding mu for a pair: the higher-priority geom's, else the max."""
    ps, po = int(m.geom_priority[gs]), int(m.geom_priority[go])
    if ps != po:
        return float(m.geom_friction[gs if ps > po else go, 0])
    return float(max(m.geom_friction[gs, 0], m.geom_friction[go, 0]))


def incline(m, g_skin: int, g_obj: int, mass: float = 0.2, rate_deg_s: float = 2.0) -> dict:
    import mujoco
    xml = f"""<mujoco>
  {_option(m)}
  <worldbody>
    <body name="plane_b">
      <joint name="tilt" type="hinge" axis="0 1 0" armature="1e-3"/>
      <geom name="plane" type="box" size="0.6 0.3 0.01" pos="0 0 -0.01" mass="10" {_geom_attr(m, g_obj)}/>
    </body>
    <body name="obj" pos="0 0 0.0155">
      <freejoint/>
      <geom name="skin" type="box" size="0.03 0.03 0.015" mass="{mass}" {_geom_attr(m, g_skin)}/>
    </body>
  </worldbody>
  <actuator><position name="tilt" joint="tilt" kp="2000" kv="100"/></actuator>
</mujoco>"""
    mm = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(mm)
    mujoco.mj_forward(mm, d)
    pb, ob = mm.body("plane_b").id, mm.body("obj").id
    slip = None
    while d.time < 80.0 / rate_deg_s:
        ang = rate_deg_s * d.time
        d.ctrl[0] = -math.radians(ang)
        mujoco.mj_step(mm, d)
        R = d.xmat[pb].reshape(3, 3)
        v = R.T @ d.cvel[ob][3:]
        if abs(v[0]) > 0.01:
            slip = float(ang)
            break
    mu = combined_mu(m, g_skin, g_obj)
    fn = None if slip is None else mass * 9.81 * math.cos(math.radians(slip))
    return {"slip_angle_deg": slip, "mu_effective": None if slip is None else round(math.tan(math.radians(slip)), 3),
            "normal_load_at_slip_N": None if fn is None else round(fn, 3),
            "mu_combined": round(mu, 4), "expected_angle_deg": round(math.degrees(math.atan(mu)), 2),
            "consistency_deg": None if slip is None else round(abs(slip - math.degrees(math.atan(mu))), 2),
            "skin_geom": m.geom(g_skin).name, "object_geom": m.geom(g_obj).name}


def _first_colliding(rig: Rig, body: str) -> int | None:
    import mujoco
    m = rig.m
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    if b < 0:
        return None
    for g in np.nonzero(m.geom_bodyid == b)[0]:
        if m.geom_contype[g] or m.geom_conaffinity[g]:
            return int(g)
    return None


def _pad_rig(variant: str):
    subj, finger, contact = PAD_RIG[variant.split("+")[0]]
    tools = str(REPO / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    if subj:
        os.environ["W3_SUBJECT"] = subj
    else:
        os.environ.pop("W3_SUBJECT", None)
    import contact_study as cs
    cs = importlib.reload(cs)
    return cs, finger, contact


def pad_rows(variant: str) -> dict:
    cs, finger, contact = _pad_rig(variant)
    out = {"rig": "tools/contact_study.py press_slip_twist (plate rig)", "finger": finger, "contact": contact,
           "pad_mm": [round(cs.PAD_L * 1e3, 2), round(cs.PAD_W * 1e3, 2)], "rows": {}}
    for F in (0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0):
        tw = F in (1.0, 2.0, 5.0, 10.0, 20.0)
        sl = F in (1.0, 2.0, 5.0, 15.0, 20.0, 25.0)
        r = cs.press_slip_twist(finger, contact, None, F, target="plane", obj="neutral", do_slip=sl, do_twist=tw)
        row = {"compression_mm": round(float(r.get("compression_mm", float("nan"))), 3), "points": r.get("points"),
               "r_eff_mm": round(float(r["r_eff_mm"]), 2)}
        if sl:
            row["slip_ratio"] = round(float(r["slip_ratio"]), 3)
        if tw:
            row["mu_rot_mm"] = round(float(r["mu_rot_mm"]), 3)
        if "pad_state" in r:
            row["mu_model"] = round(float(r["pad_state"].get("mu", float("nan"))), 3)
        out["rows"][F] = row
    os.environ.pop("W3_SUBJECT", None)
    return out


def run(variant: str = "smplx_v3") -> dict:
    rig = Rig(variant, objects=("cup", "bottle"), extra=None, no_water=True)
    m = rig.m
    res = {"meta": rig.meta(), "incline": {}, "checks": []}
    C = res["checks"]
    # the fingertip pads' friction is set per step from their load (contact v3 dynamic pads: the model's geom_friction
    # holds whatever load the pad last had), so a static copy on the incline means nothing: the pad's light-load
    # friction comes from the plate rig below (sliding at 1 and 2 N)
    skins = {"palm": _first_colliding(rig, "RightHand"), "forearm": _first_colliding(rig, "RightForeArm")}
    objs = {"glass": m.geom("cup_wall_00").id, "plastic": m.geom("bottle_body_0").id}
    for sk, gs in skins.items():
        if gs is None:
            continue
        for ob, go in objs.items():
            r = incline(m, gs, go)
            res["incline"][f"{sk}_on_{ob}"] = r
            C.append(check(f"contact.incline.{sk}_on_{ob}.consistency", G,
                           f"{sk.replace('_', ' ')} on {ob}: the slip angle matches the friction set (Coulomb)",
                           "|slip angle - atan(mu combined)| on a tilting plane, 0.2 kg box", r["consistency_deg"], "deg",
                           "slip_angle_consistency_deg", "contact", r))
            if sk == "palm":
                fn = r["normal_load_at_slip_N"] or 1.4
                C.append(check(f"contact.incline.{sk}_on_{ob}.mu", G,
                               f"{sk.replace('_', ' ')} on {ob}: friction at a light load is skin-like",
                               f"tan(slip angle) of a 0.2 kg box ({fn:.2g} N normal load at slip), against the fingerpad "
                               "law at that load", r["mu_effective"], "", mu_fingerpad_band(fn, ob), "contact", r))
    try:
        pr = pad_rows(variant)
    except Exception as e:                          # the rig is a separate tool: report, do not crash the suite
        pr = {"error": f"{type(e).__name__}: {e}"}
    res["pad"] = pr
    rows = pr.get("rows", {})
    for F in (1.0, 2.0):
        r = rows.get(F, {})
        C.append(check(f"contact.pad.friction_{F:g}N", G, f"Fingertip friction at a light {F:g} N load is skin-like",
                       f"steady sliding ratio of the index tip pad on a smooth plate at {F:g} N (the skin's parameters "
                       "govern: glass and plastic are the same to the model)", r.get("slip_ratio"), "",
                       mu_fingerpad_band(F, "glass"), "pads", {**r, "error": pr.get("error")},
                       not_measured=pr.get("error")))
    for F in (15.0, 20.0, 25.0):
        r = rows.get(F, {})
        C.append(check(f"contact.pad.friction_{F:g}N", G, f"Fingertip friction at {F:g} N per digit is skin-like",
                       f"steady sliding ratio of the index tip pad on a plate at {F:g} N", r.get("slip_ratio"), "",
                       "mu_skin_grip", "pads", {**r, "error": pr.get("error")}, not_measured=pr.get("error")))
    for F, key in ((0.5, "pad_compression_0p5N_mm"), (1.0, "pad_compression_1N_mm")):
        r = rows.get(F, {})
        C.append(check(f"contact.pad.compliance_{F:g}N", G, f"Fingertip compresses like pulp at {F:g} N",
                       f"index tip pad compression at {F:g} N", r.get("compression_mm"), "mm", key, "pads", r,
                       not_measured=pr.get("error")))
    for F in (1.0, 2.0, 5.0, 10.0, 20.0):
        r = rows.get(F, {})
        C.append(check(f"contact.pad.torsion_{F:g}N", G, f"Fingertip torsion at {F:g} N matches the measured law",
                       f"torsional slip coefficient T / F at {F:g} N (plate turned at 20 deg/s)", r.get("mu_rot_mm"),
                       "mm", ref_band_at("torsion", F), "pads", r, not_measured=pr.get("error")))
    return res


if __name__ == "__main__":
    import json
    r = run(sys.argv[1] if len(sys.argv) > 1 else "smplx_v3")
    for c in r["checks"]:
        print(c["verdict"], c["id"], c["value"], c["unit"])
    print(json.dumps({k: v for k, v in r.items() if k != "checks"}, indent=1, default=str)[:4000])
