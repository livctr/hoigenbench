"""Object-on-support friction rig (2026-11-14): what contact_model.SUPPORT_FRICTION (OFF by
default; sourced object-material x table friction instead of MuJoCo's max-rule 1.0) changes, measured on the task
objects. RIGS, not solutions: the probe and the finger are scripted stand-ins (labelled per experiment). Output:
results/physics/support_friction/.

Every rig is built from the scene's own parts: furniture.build_table (drink_water's table) and the objects' own builders
(threaded_bottle with drink_water's params in its no-water mode: the fill as a rigid mass, 0.525 kg; the cup; catalog
objects through grasp_object), the support pairs exactly as the scene makes them (contact_model.support_pairs_xml), the
task's solver (implicitfast, elliptic cone, impratio 10, CG 300, noslip 10, dt 2 ms) and the objects' hooks.

Experiments
  tip     (a) a fingertip-sized probe (a rigid sphere r 8 mm with the hand's rigid skin, HAND_SKIN_V3, priority 1: the
          probe-object contact is the skin's, as in the scene) pushes the bottle / cup horizontally at a chosen height
          (mid-height, near the top) with a force ramped at 0.5 N/s: does the object tip (tilt > 3 deg first) or slide
          (base > 3 mm first), and at what probe force? Against statics: tipping force m g r_p / h (r_p = the pivot's
          distance from the axis: the feet's outer edge), sliding force mu m g; slide first iff mu < r_p / h.
  drag    (b) a fingertip pad (the SMPL-X index tip pad as preset v3 builds it) or a flat rigid finger / palm piece
          (capsule r 15 mm, HAND_SKIN_V3) pressed down on the top of a book (book_hardcover, 0.65 kg) or a card
          (card_id1, 5 g) with a constant force F, then dragged 30 mm at 20 mm/s: does the object follow the finger?
          Statics: it follows iff sum mu_skin(F_i) F_i > mu_support (m g + F).
  bench   (c) grasp-bench trials (hoigenbench.grasp.bench.run_trial, in this process) with SUPPORT_FRICTION on / off.
          The no-glue audit (skills/audit.py, 2026-11-14) allows a recorded support pair iff
          contact_model.support_pairs_audit passes it. (The trials in results/physics/support_friction/bench/ ran before
          that, with this driver re-labelling exactly those pairs in-process; the relabelling is now removed.)

Run:  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -m hoigenbench.validation.support_friction_rig tip|drag
      .venv/bin/python -m hoigenbench.validation.support_friction_rig bench <object> <family> <on|off> [--seeds 101-110]
      .venv/bin/python -m hoigenbench.validation.support_friction_rig bench_paired <object> <family> [--seeds 111-120]
Out:  results/physics/support_friction/*.json (bench: results/physics/support_friction/bench/<on|off>/...)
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
OUT = ROOT / "results" / "physics" / "support_friction"
DT = 0.002
OPTION = ('timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" iterations="300" '
          'ls_iterations="50" tolerance="1e-8" noslip_iterations="10"')
TABLE = {"width": 1.2, "depth": 0.8, "height": 0.74, "top_thickness": 0.03}
SPOT = (0.0, 0.3)


def _fv(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.ravel(v))


def set_support(on: bool) -> None:
    from hoigenbench.sim import contact_model as cm
    cm.SUPPORT_FRICTION = bool(on)


def _table_part():
    from hoigenbench.sim.objects.base import BuildContext
    from hoigenbench.sim.objects.furniture import build_table
    return build_table("table", dict(TABLE), BuildContext(pos=np.zeros(3)))


def object_part(kind: str):
    """(ObjectParts, entity, mass_kg) of 'bottle' (drink_water's threaded bottle, no-water mode: fill as mass), 'cup'
    (drink_water's cup) or a catalog name (grasp_object primitives)."""
    from hoigenbench.sim.objects.base import BuildContext
    from hoigenbench.tasks import load_task
    ctx = BuildContext(table_top_z=TABLE["height"], pos=np.array([SPOT[0], SPOT[1], TABLE["height"]]))
    if kind in ("bottle", "cup"):
        task = load_task("drink_water")
        it = next(o for o in task.spec["scene"]["objects"] if o["name"] == kind)
        params = dict(it.get("params") or {})
        if kind == "bottle":
            from hoigenbench.sim.objects.bottle import build_threaded_bottle
            params["fill_as_mass"] = True
            p = build_threaded_bottle(kind, params, ctx)
        else:
            from hoigenbench.sim.objects.cup import build_cup
            p = build_cup(kind, params, ctx)
        return p, kind
    from hoigenbench.sim.objects.grasp_object import build_grasp_object
    p = build_grasp_object(kind, {"catalog": kind}, ctx)
    return p, kind


def build(parts_extra_xml: str, obj, support_on: bool, actuators: str = "", extra_default: str = "",
          extra_custom: str = "", extra_contact: str = ""):
    """Model + data + hooks: the table, the object, the extra bodies (probe / finger), the support pairs if on."""
    import mujoco
    from hoigenbench.sim import contact_model as cm
    table = _table_part()
    set_support(support_on)
    try:
        pairs = cm.support_pairs_xml([table, obj])
        npairs = len(cm.support_pairs([table, obj])) if support_on else 0
    finally:
        set_support(False)
    xml = f"""<mujoco model="support_friction_rig"><compiler angle="radian" autolimits="true"/>
<option {OPTION}/><size memory="300M"/>
<default>{extra_default}</default>
<asset>{table.assets}{obj.assets}</asset>
{f"<custom>{extra_custom}</custom>" if extra_custom else ""}
<worldbody><geom name="floor" type="plane" size="5 5 0.05" condim="3" friction="1.0 0.005 0.0001"/>
{table.worldbody}{obj.worldbody}{parts_extra_xml}</worldbody>
<contact>{pairs}{obj.contact}{extra_contact}</contact>
<equality>{obj.equality}</equality>
<actuator>{actuators}</actuator></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    hooks = list(obj.hooks or [])
    for h in hooks:
        h.bind(m, d)
        h.reset(m, d)
    return m, d, hooks, npairs


def step(m, d, hooks, n: int = 1) -> None:
    import mujoco
    for _ in range(n):
        for h in hooks:
            h.before_step(m, d)
        mujoco.mj_step(m, d)
        for h in hooks:
            if hasattr(h, "after_step"):
                h.after_step(m, d)


def _tilt_deg(d, bid: int) -> float:
    R = d.xmat[bid].reshape(3, 3)
    return math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))


def _skin_attr() -> str:
    from hoigenbench.sim import contact_model as cm
    return " ".join(f'{k}="{v}"' for k, v in cm.hand_skin("v3", {}).items())


# ---------------------------------------------------------------------------------------------------- (a) tip

def tip_one(kind: str, h: float, support_on: bool, rate: float = 0.5, direction=(0.0, 1.0), probe_skin: bool = False) -> dict:
    """Push `kind` at height h (m above the table) with the probe moving along `direction` (xy). probe_skin False: a
    frictionless probe (condim 1: a pure horizontal push, the statics' case); True: the hand's rigid skin (mu 1.0,
    priority 1), which can also carry vertical friction on the object (a finger that does not slide up or down)."""
    import mujoco
    obj, ent = object_part(kind)
    u = np.array([direction[0], direction[1], 0.0]) / math.hypot(*direction)
    # probe start: 1 mm short of the object's surface at that height (radius from the object's constants)
    from hoigenbench.sim.objects.bottle import bottle_dims
    if kind == "bottle":
        from hoigenbench.tasks import load_task
        task = load_task("drink_water")
        bp = next(o for o in task.spec["scene"]["objects"] if o["name"] == "bottle")["params"]
        R = float(bp.get("body_radius", 0.034))
    else:
        c = obj.constants.get(ent, {})
        R = float(c.get("outer_radius") or c.get("radius") or 0.04)
    rp = 0.008
    p0 = np.array([SPOT[0], SPOT[1], TABLE["height"] + h]) - u * (R + rp + 0.0002)
    pattr = _skin_attr() if probe_skin else 'condim="1" priority="1" solref="0.004 1" solimp="0.95 0.99 0.001"'
    probe = (f'<body name="probe" pos="{_fv(p0)}" gravcomp="1"><joint name="probe_x" type="slide" axis="{_fv(u)}" '
             f'damping="0.5" armature="0.05"/><geom name="probe" type="sphere" size="{rp}" mass="0.02" '
             f'{pattr}/></body>')
    m, d, hooks, npairs = build(probe, obj, support_on, actuators='<motor name="push" joint="probe_x" ctrlrange="-100 100"/>')
    bid = m.body(ent).id
    step(m, d, hooks, int(0.5 / DT))                       # settle on the table
    # bring the probe to 0.2 mm from the object's actual surface at that height (a ray along the push; tapered cups,
    # hidden hull colliders), so it touches without an impact
    import mujoco as _mj
    gid = np.zeros(1, dtype=np.int32)
    qa = m.jnt_qposadr[m.joint("probe_x").id]
    dist = _mj.mj_ray(m, d, d.xpos[m.body("probe").id].copy(), u.copy(), None, 0, m.body("probe").id, gid)
    if dist > 0:
        d.qpos[qa] += dist - rp - 0.0002
        _mj.mj_forward(m, d)
    support = _support_statics(m, d, ent, u, h)
    x0 = d.xpos[bid].copy()
    t0 = _tilt_deg(d, bid)
    pg = m.geom("probe").id
    obj_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == bid or
                 mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])).startswith(ent)}
    f6 = np.zeros(6)
    onset, rows = None, []
    for i in range(int(12.0 / DT)):
        d.ctrl[0] = rate * (i + 1) * DT
        step(m, d, hooks)
        Fn = 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            if pg in (c.geom1, c.geom2) and (c.geom2 if c.geom1 == pg else c.geom1) in obj_geoms:
                mujoco.mj_contactForce(m, d, k, f6)
                Fn += f6[0]
        # base displacement: the object's frame (base centre) in the table plane, along the push
        dx = float((d.xpos[bid] - x0) @ u)
        tilt = _tilt_deg(d, bid) - t0
        rows.append((d.ctrl[0], Fn, dx, tilt))
        v = (dx - rows[-2][2]) / DT if len(rows) > 1 else 0.0
        w = (tilt - rows[-2][3]) / DT if len(rows) > 1 else 0.0
        if onset is None and i > 25 and (tilt > 1.0 or abs(dx) > 0.001 or abs(v) > 0.001 or w > 1.0):
            # onset of motion (1 mm/s or 1 deg/s, or 1 mm / 1 deg): the probe's contact force averaged over the 10 ms
            # before (quasi-static); the mode is decided by which of 3 deg / 3 mm comes first (below)
            k0 = max(0, len(rows) - 6)
            onset = {"t_s": round((i + 1) * DT, 3), "F_probe_N": round(float(np.mean([r[1] for r in rows[k0:-1]])), 3),
                     "F_cmd_N": round(rows[k0][0], 3)}
        if onset is not None and "mode" not in onset and (tilt > 3.0 or abs(dx) > 0.003):
            onset["mode"] = "tip" if tilt > 3.0 and abs(dx) <= 0.003 else "slide"
            onset["at"] = {"tilt_deg": round(tilt, 2), "dx_mm": round(1e3 * dx, 2)}
        if onset is not None and (tilt > 20.0 or abs(dx) > 0.03):
            break
    mass = float(sum(m.body_mass[b] for b in range(m.nbody) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
                     .startswith(ent)))
    return {"object": kind, "h_m": h, "support_on": support_on, "probe_skin": probe_skin, "npairs": npairs,
            "mass_kg": round(mass, 4), "support": support,
            "onset": onset, "end": {"tilt_deg": round(rows[-1][3], 2), "dx_mm": round(1e3 * rows[-1][2], 2)}}


def _support_statics(m, d, ent: str, u: np.ndarray, h: float) -> dict:
    """Statics of a horizontal push along u at height h above the table [derived]: the support polygon (convex hull of
    the object-table contact points at rest), the centre of mass's ground projection (subtree COM), and the tipping
    force F_tip = min over hull edges with outward normal n (u . n > 0) of m g d / (h u . n), d = the COM's distance to
    that edge; sliding needs mu m g; slide first iff mu m g < F_tip."""
    import mujoco
    from scipy.spatial import ConvexHull
    bid = m.body(ent).id
    tab = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("table")}
    obj = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or "")
           .startswith(ent)}
    P = [d.contact[k].pos[:2].copy() for k in range(d.ncon)
         if (d.contact[k].geom1 in tab and d.contact[k].geom2 in obj) or (d.contact[k].geom2 in tab and d.contact[k].geom1 in obj)]
    mass = float(m.body_subtreemass[bid])
    c = d.subtree_com[bid][:2]
    if len(P) < 3:
        return {"n_contacts": len(P)}
    P = np.array(P)
    hull = ConvexHull(P)
    best = (float("inf"), None)
    for a, b in hull.simplices:
        e = P[b] - P[a]
        n = np.array([e[1], -e[0]]) / np.linalg.norm(e)
        if n @ (P[a] - c) < 0:
            n = -n
        un = float(u[:2] @ n)
        if un <= 1e-9:
            continue
        dist = float(n @ (P[a] - c))
        F = mass * 9.81 * dist / (h * un)
        if F < best[0]:
            best = (F, dist)
    return {"n_contacts": len(P), "mass_kg": round(mass, 4), "F_tip_N": round(best[0], 4),
            "edge_dist_mm": round(1e3 * best[1], 2) if best[1] is not None else None}


def _pivot_radius(kind: str) -> float:
    """Distance (m) from the axis to the outer edge of the support contacts (feet), from the builders' geometry."""
    if kind == "bottle":
        return 0.026 + 0.0025                    # bottle.py: 5 petaloid feet at r 26 mm (spheres)
    if kind == "cup":
        from hoigenbench.tasks import load_task
        from hoigenbench.sim.objects.cup import cup_dims
        p = next(o for o in load_task("drink_water").spec["scene"]["objects"] if o["name"] == "cup")["params"]
        d = cup_dims(p)
        return float(d["rb"] + d["t"] - 0.005 + 0.002)
    return float("nan")


def run_tip() -> dict:
    from hoigenbench.sim import contact_model as cm
    rows = []
    for kind, hs in (("bottle", (0.09, 0.14)), ("cup", (0.04, 0.07))):
        for h in hs:
            for on, skin in ((False, False), (True, False), (False, True), (True, True)):
                t0 = time.time()
                r = tip_one(kind, h, on, probe_skin=skin)
                mat = "pet" if kind == "bottle" else "glass"
                mu = cm.SUPPORT_MU[mat] if on else 1.0
                sp = r["support"]
                fs = mu * sp["mass_kg"] * 9.81
                r["theory"] = {"mu": mu, "F_tip_N": sp["F_tip_N"], "F_slide_N": round(fs, 4),
                               "first": "slide" if fs < sp["F_tip_N"] else "tip",
                               "mu_tip_slide_boundary": round(sp["F_tip_N"] / (sp["mass_kg"] * 9.81), 3)}
                rows.append(r)
                print(f"tip {kind:6s} h {h:.3f} support {'on ' if on else 'off'} probe {'skin' if skin else 'frictionless'} "
                      f"({r['npairs']} pairs): {r['onset']} "
                      f"theory {r['theory']} ({time.time() - t0:.1f} s)", flush=True)
    return {"rows": rows}


# ---------------------------------------------------------------------------------------------------- (b) drag

def drag_one(kind: str, piece: str, F: float, support_on: bool, travel: float = 0.03, speed: float = 0.02) -> dict:
    """A finger pressed on the top of `kind` with F, dragged `travel` along +x: object displacement / finger travel."""
    import mujoco
    from hoigenbench.validation.skin_friction_rig import R_SKIN, skin_piece
    obj, ent = object_part(kind)
    c = obj.constants.get(ent, {})
    lo, hi = np.asarray(c["aabb"][0]), np.asarray(c["aabb"][1])
    top = TABLE["height"] + float(hi[2] - lo[2])
    fx, dflt, parts = skin_piece("f", piece)
    # finger body palm-down, its skin surface 1 mm above the object's top; x slide (servo) and z slide (press motor)
    z0 = top + R_SKIN + 0.001
    finger = (f'<body name="fmount" pos="{SPOT[0]} {SPOT[1]} {z0}" gravcomp="1">'
              f'<joint name="fx" type="slide" axis="1 0 0" armature="0.5"/>'
              f'<joint name="fz" type="slide" axis="0 0 1" armature="0.2" damping="5"/>'
              f'<body name="f" gravcomp="1">{fx}</body></body>')
    acts = '<position name="drag" joint="fx" kp="2000" kv="200"/><motor name="press" joint="fz" ctrlrange="-100 100"/>'
    custom = parts.custom_xml if parts is not None else ""
    contact = parts.contact_xml if parts is not None else ""
    m, d, hooks, npairs = build(finger, obj, support_on, actuators=acts, extra_default=dflt, extra_custom=custom,
                                extra_contact=contact)
    if parts is not None:
        from hoigenbench.sim.pads import runtime_hook
        ph = runtime_hook(m, parts)
        if ph is not None:
            hooks = [ph] + hooks
            ph.reset(m, d)
    bid = m.body(ent).id
    jx = m.jnt_qposadr[m.joint("fx").id]
    step(m, d, hooks, int(0.3 / DT))
    d.ctrl[1] = -F
    step(m, d, hooks, int(0.6 / DT))
    x0, f0 = d.xpos[bid].copy(), float(d.qpos[jx])
    T = travel / speed
    for i in range(int(T / DT)):
        d.ctrl[0] = speed * (i + 1) * DT
        step(m, d, hooks)
    step(m, d, hooks, int(0.2 / DT))
    moved = float(d.xpos[bid][0] - x0[0])
    fmove = float(d.qpos[jx] - f0)
    mass = float(sum(m.body_mass[b] for b in range(m.nbody)
                     if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(ent)))
    return {"object": kind, "piece": piece, "F": F, "support_on": support_on, "npairs": npairs, "mass_kg": round(mass, 4),
            "finger_mm": round(1e3 * fmove, 2), "object_mm": round(1e3 * moved, 2),
            "follows": bool(moved > 0.5 * fmove)}


def run_drag() -> dict:
    from hoigenbench.sim import contact_model as cm
    rows = []
    for kind, mat in (("book_hardcover", "paperboard"), ("card_id1", "pvc")):
        for piece in ("tip", "palm"):
            for F in (1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 32.0):
                for on in (False, True):
                    t0 = time.time()
                    r = drag_one(kind, piece, F, on)
                    mu_s = cm.SUPPORT_MU[mat] if on else 1.0
                    mu_skin = cm.mu_law(F) if piece == "tip" else 1.0
                    r["theory"] = {"mu_support": mu_s, "mu_skin": round(mu_skin, 3),
                                   "follows": bool(mu_skin * F > mu_s * (r["mass_kg"] * 9.81 + F))}
                    rows.append(r)
                    print(f"drag {kind:15s} {piece:4s} F {F:5.1f} support {'on ' if on else 'off'}: object "
                          f"{r['object_mm']} / finger {r['finger_mm']} mm follows {r['follows']} (theory "
                          f"{r['theory']['follows']}) ({time.time() - t0:.1f} s)", flush=True)
    return {"rows": rows}


# ---------------------------------------------------------------------------------------------------- (c) bench

def run_bench(obj: str, family: str, on: bool, seeds: list[int], side: str = "R") -> list[dict]:
    from hoigenbench.grasp import bench
    set_support(on)
    out = []
    try:
        for s in seeds:
            d = OUT / "bench" / ("on" if on else "off") / obj / family / side / f"seed{s}"
            rec = bench.run_trial(obj, family, side, s, d)
            out.append({k: rec.get(k) for k in ("seed", "stage_reached", "held", "success")})
    finally:
        set_support(False)
    return out


def summarize_bench() -> dict:
    """Per object x family x on / off: n, success, held (reached `shaken`), stage counts, Wilson 95 % intervals
    (hoigenbench.grasp.report.wilson), relabelled support pairs, from results/physics/support_friction/bench/."""
    import glob
    from collections import Counter
    from hoigenbench.grasp.report import wilson
    rows = {}
    for f in sorted(glob.glob(str(OUT / "bench" / "*" / "*" / "*" / "*" / "seed*" / "trial.json"))):
        parts = Path(f).parts
        onoff, obj, fam, side = parts[-6], parts[-5], parts[-4], parts[-3]
        r = json.loads(Path(f).read_text())
        k = (obj, fam, side, onoff)
        e = rows.setdefault(k, {"n": 0, "success": 0, "held": 0, "audit_ok": 0, "stages": Counter(), "relabelled": 0,
                                "seeds": [], "family_version": set(), "pushed": [], "tilt": [], "gl": []})
        pg = ((r.get("metrics") or {}).get("pre_grasp") or {})
        if pg.get("pushed_mm") is not None:
            e["pushed"].append(float(pg["pushed_mm"]))
        if pg.get("tilt_deg_max") is not None:
            e["tilt"].append(float(pg["tilt_deg_max"]))
        gl = ((r.get("metrics") or {}).get("grip_load") or {}).get("median")
        if gl is not None:
            e["gl"].append(float(gl))
        e["n"] += 1
        e["success"] += int(bool(r.get("success")))
        e["held"] += int(bool(r.get("held")))
        e["audit_ok"] += int(bool((r.get("audit") or {}).get("ok")))
        e["stages"][str(r.get("stage_reached"))] += 1
        # the bench keeps only ok / counts / n_violations of the audit: the support pairs show as contact_pair
        # violations in the raw counts (before the driver's relabelling) with n_violations 0
        e["relabelled"] = max(e["relabelled"], int(((r.get("audit") or {}).get("counts") or {}).get("contact_pair:violation", 0))
                              if (r.get("audit") or {}).get("ok") else 0)
        e["seeds"].append(int(r.get("seed", -1)))
        blk = "101-110" if int(r.get("seed", 0)) <= 110 else "111-120"
        b = e.setdefault("blocks", {}).setdefault(blk, [0, 0, 0])
        b[0] += int(bool(r.get("success")))
        b[1] += int(bool(r.get("held")))
        b[2] += 1
        fv = r.get("family_version") or (r.get("library") or {}).get("family_version")
        if fv:
            e["family_version"].add(str(fv))
    out = []
    for (obj, fam, side, onoff), e in sorted(rows.items()):
        out.append({"object": obj, "family": fam, "side": side, "support": onoff, "n": e["n"],
                    "success": e["success"], "success_ci": wilson(e["success"], e["n"]),
                    "held": e["held"], "held_ci": wilson(e["held"], e["n"]), "audit_ok": e["audit_ok"],
                    "support_pairs_relabelled": e["relabelled"], "stages": dict(e["stages"]),
                    "seeds": sorted(e["seeds"]), "family_version": sorted(e["family_version"]),
                    "blocks_success_held_n": e.get("blocks", {}),
                    "pre_grasp_pushed_mm_median": round(float(np.median(e["pushed"])), 1) if e["pushed"] else None,
                    "pre_grasp_tilt_deg_median": round(float(np.median(e["tilt"])), 1) if e["tilt"] else None,
                    "pre_grasp_tilt_gt30": int(sum(t > 30 for t in e["tilt"])),
                    "grip_load_median": round(float(np.median(e["gl"])), 2) if e["gl"] else None})
    return {"rows": out}


def run_bench_paired(obj: str, family: str, seeds: list[int], side: str = "R") -> list[dict]:
    """Per seed: the trial with SUPPORT_FRICTION off, then on, in ONE process, so both arms run the same imported family
    code (the families change during a round; separate processes picked up different versions)."""
    from hoigenbench.grasp import bench
    out = []
    for s in seeds:
        for on in (False, True):
            set_support(on)
            try:
                d = OUT / "bench" / ("on" if on else "off") / obj / family / side / f"seed{s}"
                rec = bench.run_trial(obj, family, side, s, d)
                out.append({"seed": s, "on": on, **{k: rec.get(k) for k in ("stage_reached", "held", "success")}})
            finally:
                set_support(False)
    return out


# ---------------------------------------------------------------------------------------------------- main

def _save(name: str, data) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}.json"
    f.write_text(json.dumps(data, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)))
    return f


def main(argv) -> int:
    args = argv[1:]
    if not args:
        print(__doc__)
        return 1
    what = args[0]
    t0 = time.time()
    if what == "bench_paired":
        from hoigenbench.grasp.bench import parse_seeds
        obj, family = args[1], args[2]
        seeds = parse_seeds(args[args.index("--seeds") + 1]) if "--seeds" in args else list(range(101, 111))
        print(json.dumps(run_bench_paired(obj, family, seeds)))
        return 0
    if what == "bench":
        obj, family, onoff = args[1], args[2], args[3]
        seeds = list(range(101, 111))
        if "--seeds" in args:
            from hoigenbench.grasp.bench import parse_seeds
            seeds = parse_seeds(args[args.index("--seeds") + 1])
        res = run_bench(obj, family, onoff == "on", seeds)
        print(json.dumps(res))
        return 0
    data = {"tip": run_tip, "drag": run_drag, "bench_summary": summarize_bench}[what]()
    data["wall_s"] = round(time.time() - t0, 1)
    print("wrote", _save(what, data))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
