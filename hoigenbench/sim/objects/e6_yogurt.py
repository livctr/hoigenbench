"""ADL-034 yogurt_spoon: an open-able yogurt cup (hollow PP cup, the yogurt as frictional "plant"
particles, a heat-sealed foil lid that peels strip by strip) and a dinner spoon with a CONCAVE bowl. New file; scene.py
discovers it. No hook moves anything (the one hook here only logs); nothing adheres to the body.

    - {name: cup, type: e6_yogurt_cup, on_table: [x, y], params: {}}
    - {name: spoon, type: e6_concave_spoon, on_table: [x, y], yaw_deg: 90, params: {catalog: dinner_spoon}}

`e6_yogurt_cup` (frame: the centre of the cup's base, z up; the rim (the flange top) at z = height = 65 mm):
  * CUP `<name>` (free body): a base disc, a slanted wall (a ring of boxes, 58 mm base -> 75 mm top outer), a flat
    flange ring at the top (35.5 -> 39.5 mm radius, 1.5 mm thick) = the heat-seal land.
  * YOGURT `yog_pNNN` (entity "yogurt", logged in log["particles"]): ALL the cup's 150 g as `count` equal frictional
    spheres (radius 4 mm; count 286 from the fill), settled once in the cup (cached in data/). Contact as e6_jam's jam (condim 6, sliding 0.3,
    rolling 0.0001 m between particles; the spoon's steel 0.5 / rolling 4 mm): an equivalent of a soft yield-stress
    paste with frictional spheres, no adhesion, no hook: plant physics. A spoonful rides in the spoon's concave bowl by
    gravity and friction only.
  * LID (object `lid`, entity "lid"): a 40 um aluminium foil disc (radius 39.5 mm = the flange's outer edge) with a pull
    tab (15 x 18 mm) beyond the rim at +x, as N_S = 6 rigid 1 mm strips across x, chained by hinges: the root strip (-x
    end) is hinged to the cup on the flange's outer edge (a living hinge: the lid stays connected, see below), each
    other strip to its -x neighbour. The hinges are the foil's creases: no spring, a dry-friction moment = the foil's
    plastic bending moment (so a peeled foil stays where it is bent, as foil does).
    The SEAL is the adhesive-material model (audit
    adhesion_verdict): each strip carries one patch body (two thin boxes over the flange, at +-y) with a constant-bias
    adhesion actuator (gainprm 0, biasprm "s 0 0": not in the policy's action vector, independent of ctrl). Patch geoms
    collide ONLY with the flange (contype 0 / conaffinity 64 vs the flange's contype bit 64): never with the body, the
    particles, the spoon or other lid parts. margin 0, gap 1 mm (MuJoCo 4.0.1 pushes for dist < margin and
    keeps margin..margin+gap contacts inactive; the 3.x 'margin = gap' band pushed the patches up 1 mm at reset): the patch adheres within 1 mm and pushes only when it penetrates. A strip lifted > 1 mm off the flange is
    peeled: its adhesion is 0 from then on (no re-sealing unless pressed back flat onto the flange). The load each strip
    carries comes only from contact (the tab pinch, through the foil chain).
    Strength per strip (derived from the sourced peel strength, not tuned): P = 7 N / 15 mm = 467 N/m (US 10,894,648 B2
    worked example). A 90 deg peel of strip k at its near edge needs F_k = P * b_k, b_k = A_k / w_k (A_k: the
    flange area under the strip, w_k its width); the rigid strip turns about its far edge, so s_k * c_k = F_k * w_k,
    i.e. s_k = P * A_k / c_k (c_k: the lever of the bond's centroid from the far edge). Why per strip: a hinge chain
    whose only bond is in its hinges opens at the far rim first (the pull's lever grows along the chain); a bond
    from every strip to the cup holds each strip down by itself, so the peel front runs from the tab.
    Why the root hinge stays (an adaptation): a free 0.4 g lid is a sub-gram
    free part and the breakaway / peel rule keeps peeled parts connected. The
    lid peels fully off the seal and folds back over the far rim on its last crease.
    Light-part numerics (chosen, labelled): the lid geoms use a5_juice's light-part contact (solimp 0.999 0.9999, priority 2,
    so a pinch on the 1 mm tab uses it) and each crease carries armature ARM (rotational inertia on that joint only).
  * Logged (LidLog hook, read only): extra/lid_sealed (N_S,): 1 while strip k's patch has a contact within its margin;
    extra/lid_strips (N_S, 3): the strips' centres (world).
`e6_concave_spoon`: grasp_object's dinner spoon (catalog dimensions and mass; the jam prop bitmask
  16 / 19, steel friction "0.5 0.005 0.004" as e6_jam's knife), with the solid bowl ellipsoid replaced by a concave dish
  inside the same footprint: a thin elliptical floor and a ring of 16 outward-tilted wall boxes, inner depth 7.5 mm.
  The bowl part's catalog mass is spread over the dish (floor 40 %, walls 60 %). The constants keep catalog "dinner_spoon" and catalog_parts' bowl ellipsoid (the rubric's bowl footprint).

Numbers ([V] seen at the source, [S] standard, [D] derived, [E] estimate, [C] chosen):
* cup 75 mm top / 58 mm base outer, 65 mm tall, 156 g full (catalog.d/A31.yaml yogurt_cup_sealed_rigid, estimates [E]);
  PP cup 6 g [E], wall modelled 2 mm (thicker than a ~0.6 mm PP wall [E]: thin walls let particles tunnel, 6457);
  flange 4 mm wide [E: yogurt cup flanges 3-5 mm].
* yogurt 150 g [E, A31] as `count` spheres, mass 150 g / count each [D]; count from a 54 mm fill at bulk packing
  0.50 [C: measured loose packing of the settled spheres in this small cup] (150 g / 1.04 g/mL = 144 mL [S: yogurt ~1.03-1.05 g/mL] leaves ~11 mm headspace under the foil [E]).
* foil 40 um aluminium [E: lidding foil 30-50 um], 0.4 g lid [E, A31]; plastic bending moment per crease
  sigma_y L t^2 / 4 with sigma_y 90 MPa [E: soft-temper 8xxx foil 60-110 MPa], L = the crease's chord.
* spoon: catalog dinner_spoon (YCB) 195 mm, 30 g; dish inner depth 7.5 mm [E: dinner-spoon bowls 6-10 mm].
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from . import particles as P
from ._geom import f, fv, quat_to_mat, ring_of_boxes
from .base import BuildContext, Hook, ObjectParts, register
from .grasp_object import OBJ_BITS, build_grasp_object

PROP_BITS = 'contype="16" conaffinity="19"'          # = e6_jam (props that meet the particles)
FLANGE_BITS = 'contype="80" conaffinity="19"'        # + bit 64: the only geoms the seal patches meet
PATCH_BITS = 'contype="0" conaffinity="64"'
PP = 'condim="4" friction="0.6 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
PP_RGBA = "0.95 0.95 0.92 1"
YOG_RGBA = "0.97 0.96 0.90 1"
FOIL_RGBA = "0.80 0.82 0.86 1"
LIGHT = 'solref="0.004 1" solimp="0.999 0.9999 0.001" priority="2"'   # a5_juice's light-part contact (chosen)
FOIL = f'condim="4" friction="0.7 0.005 0.0001" {LIGHT}'   # foil-on-skin 0.7 [E: as the skin pads]

CUP = {"r_base_in": 0.027, "r_top_in": 0.0355, "height": 0.065, "wall": 0.002, "base": 0.002, "n_seg": 24,
       "flange_out": 0.0395, "flange_t": 0.0015, "cup_mass": 0.006}
YOG = {"count": 0, "radius": 0.004, "mass_total": 0.150, "fill_z": 0.054, "packing": 0.50, "friction": 0.3,
       "friction_spin": 0.005, "friction_roll": 0.0001, "condim": 6, "solref": (0.004, 1.0),
       "solimp": (0.95, 0.99, 0.001), "seed": 0, "bed_z": 0.0, "bed_n": 4}
LID = {"n_strips": 6, "t": 0.001, "mass": 0.0004, "tab_len": 0.015, "tab_w": 0.018, "peel_N_per_m": 7.0 / 0.015,
       "margin": 0.0, "gap": 0.001, "patch_r": 0.0006, "lift": 0.0003, "foil_t": 40e-6, "sigma_y": 90e6, "arm": 1e-4,
       "damping": 1e-4, "tab_hinge": 0, "tab_up_deg": 0.0, "seal_release": 0}
# OPT-IN (2026-12-10): seal_release 1 = a strip, once peeled (its patch out of contact with the
# flange, i.e. lifted > margin + gap, for SEAL_RELEASE_S), never re-bonds: SealRelease drops that strip's patch contacts
# (geom contype / conaffinity 0; the root strip's explicit pairs: margin -> -1 m). A broken peelable heat seal does not
# re-stick (the sealant layer has failed). 0 (default) = the old behaviour (a peeled strip laid back flat re-adheres).
# OPT-IN (2026-12-04): tab_hinge 1 = the pull tab is its own foil body on a crease at strip 0's near edge (the foil
# bends there, same plastic-moment friction as the other creases), tab_up_deg = its start bend upward (the tab lifted
# before the pinch). 0 / 0.0 (default) = the tab is a rigid part of strip 0, XML unchanged.
PEEL_REFS = ["US 10,894,648 B2 worked example: heat-seal peel strength 7 N / 15 mm (V-cit)",
             "flange area per strip and bond-centroid lever: derived from the builder geometry (e6_yogurt.py)"]
SETTLE_OPTION = ('timestep="0.002" integrator="implicitfast" solver="CG" iterations="200" cone="elliptic" '
                 'impratio="10" noslip_iterations="10"')


# ---- cup + yogurt ----------------------------------------------------------------------------------------------------
def cup_geometry(params: dict | None = None) -> dict:
    g = {**CUP, **{k: v for k, v in (params or {}).items() if k in CUP}}
    g["wall_top"] = g["height"] - g["flange_t"]
    return g


def r_in_at(g: dict, z: float) -> float:
    a = (z - g["base"]) / (g["wall_top"] - g["base"])
    return g["r_base_in"] + (g["r_top_in"] - g["r_base_in"]) * min(max(a, 0.0), 1.0)


def cup_geoms(name: str, g: dict, extra: str = "") -> list[str]:
    a = f'{PP} {PROP_BITS} rgba="{PP_RGBA}" {extra}'
    fa = f'{PP} {FLANGE_BITS} rgba="{PP_RGBA}" {extra}'
    rb = g["r_base_in"] + g["wall"]
    out = [f'<geom name="{name}_base" type="cylinder" size="{f(rb)} {f(g["base"] / 2)}" pos="0 0 {f(g["base"] / 2)}" '
           f'{a}/>']
    out += ring_of_boxes(f"{name}_wall", (g["r_base_in"], g["base"]), (g["r_top_in"], g["wall_top"]), g["wall"],
                         int(g["n_seg"]), a, extend=0.0005)
    out += ring_of_boxes(f"{name}_flange", (g["r_top_in"], g["wall_top"]), (g["r_top_in"], g["height"]),
                         g["flange_out"] - g["r_top_in"], int(g["n_seg"]), fa)
    return out


def yog_count(g: dict, kp: dict) -> int:
    if int(kp["count"]) > 0:
        return int(kp["count"])
    zs = np.linspace(g["base"], kp["fill_z"], 200)
    vol = float(np.trapezoid([math.pi * r_in_at(g, z) ** 2 for z in zs], zs))
    return int(round(kp["packing"] * vol / (4.0 / 3.0 * math.pi * kp["radius"] ** 3)))


def _fill_volume(g: dict, z0: float, z1: float) -> float:
    zs = np.linspace(z0, z1, 200)
    return float(np.trapezoid([math.pi * r_in_at(g, z) ** 2 for z in zs], zs)) if z1 > z0 else 0.0


def bed_layers(g: dict, kp: dict) -> list[tuple[float, float, float]]:
    """The rigid yogurt bed (bed_z > 0): `bed_n` stacked cylinders (radius, z_lo, z_hi) inscribed in the tapered
    wall (0.3 mm clearance), from the cup's floor to bed_z (cup frame)."""
    bz, n = float(kp["bed_z"]), int(kp["bed_n"])
    if bz <= g["base"]:
        return []
    zs = np.linspace(g["base"], bz, n + 1)
    return [(r_in_at(g, float(a)) - 0.0003, float(a), float(b)) for a, b in zip(zs[:-1], zs[1:])]


def bed_geoms(name: str, layers, kp: dict, mass: float) -> list[str]:
    if not layers:
        return []
    vol = [math.pi * r * r * (b - a) for r, a, b in layers]
    ga = yog_geom_attrs(kp).replace('type="sphere" ', "").replace(f'size="{f(kp["radius"])}" ', "")
    return [f'<geom name="{name}_bed{i}" type="cylinder" size="{f(r)} {f((b - a) / 2)}" pos="0 0 {f((a + b) / 2)}" '
            f'mass="{f(mass * v / sum(vol))}" {ga}/>' for i, ((r, a, b), v) in enumerate(zip(layers, vol))]


def yog_split(g: dict, kp: dict) -> dict:
    """The 150 g split into the rigid bed (bed_z > 0) and the particle layer above it, at one bulk density (the
    particles' settled packing): count = packing x V_layer / v_p, bed mass = rho_bulk x V_bed."""
    v_p = 4.0 / 3.0 * math.pi * kp["radius"] ** 3
    v_fill = _fill_volume(g, g["base"], kp["fill_z"])
    rho = kp["mass_total"] / v_fill
    bz = max(float(kp["bed_z"]), g["base"])
    if int(kp["count"]) > 0:
        n = int(kp["count"])
    else:
        n = int(round(kp["packing"] * _fill_volume(g, bz, kp["fill_z"]) / v_p))
    m_bed = rho * _fill_volume(g, g["base"], bz)
    return {"n": n, "m_bed": m_bed, "m_layer": kp["mass_total"] - m_bed, "rho_bulk": rho, "bed_z": bz}


def yog_geom_attrs(kp: dict) -> str:
    return (f'type="sphere" size="{f(kp["radius"])}" condim="{int(kp["condim"])}" '
            f'friction="{f(kp["friction"])} {f(kp["friction_spin"])} {f(kp["friction_roll"])}" '
            f'solref="{fv(kp["solref"])}" solimp="{fv(kp["solimp"])}" priority="0" rgba="{YOG_RGBA}" '
            f'contype="2" conaffinity="3" group="1"')


def yog_bodies_xml(names, pos, mass, kp) -> str:
    ga = yog_geom_attrs(kp)
    return "\n".join(f'<body name="{nm}" pos="{fv(x)}"><freejoint name="{nm}"/><geom name="{nm}" {ga} '
                     f'mass="{f(mass)}"/></body>' for nm, x in zip(names, pos))


def yog_selective_adhesion(names, local_pos, wpos, mass, kp, adh):
    """Opt-in (2026-11-21, audit rule 3p): the yogurt's cohesion as e6_jam's variant B
    (selective_adhesion): each particle keeps its collision sphere and gets two jointless child bodies, each one
    frictionless (condim 1), invisible adhesive sphere of radius r - shrink with a constant-bias adhesion actuator
    (gainprm 0: not in the action vector, never switched). Bitmasks pick the partners: `cohesion` meets only the other
    particles' cohesion spheres and the rigid yogurt bed (conaffinity bit 256 on the bed), `surface` meets only
    contype-bit-16 geoms (the spoon, the cup's PP, the foil): never the body's skin."""
    from .e6_jam import SEL_BITS
    r, sh, band = float(kp["radius"]), float(adh.get("shrink", 0.0005)), float(adh["gap"])
    refs = list(adh.get("refs") or [])
    ga = yog_geom_attrs(kp)
    kinds = {"cohesion": (float(f(adh["cohesion"])), float(f(2 * sh + band))),
             "surface": (float(f(adh["surface"])), float(f(sh + band)))}
    xml, act, ctrl, specs = [], "", {}, []
    for nm, x, pl in zip(names, wpos, local_pos):
        kids = ""
        for kind, (sv, gp) in kinds.items():
            cn = f"{nm}_{ {'cohesion': 'c', 'surface': 's'}[kind]}"
            kids += (f'<body name="{cn}"><geom name="{cn}" type="sphere" size="{f(r - sh)}" mass="1e-9" condim="1" '
                     f'margin="0" gap="{f(gp)}" {SEL_BITS[kind]} group="3" rgba="0 0 0 0"/></body>')
            an = f"{cn}_adh"
            act += (f'<general name="{an}" body="{cn}" gainprm="0" biastype="affine" biasprm="{f(sv)} 0 0" '
                    f'ctrlrange="0 1" ctrllimited="true"/>')
            ctrl[an] = 0.0
            specs.append({"actuator": an, "strength": sv, "margin": 0.0, "gap": gp, "patch_geoms": [cn], "kind": kind,
                          "patch": {"pos": [round(float(v), 9) for v in pl], "size": [r - sh] * 3}, "refs": refs})
        xml.append(f'<body name="{nm}" pos="{fv(x)}"><freejoint name="{nm}"/><geom name="{nm}" {ga} '
                   f'mass="{f(mass)}"/>{kids}</body>')
    return "\n".join(xml), act, ctrl, specs


def _settle(g: dict, kp: dict, n: int, mass: float) -> dict:
    import mujoco
    r = float(kp["radius"])
    lay = bed_layers(g, kp)
    z_floor = lay[-1][2] if lay else g["base"]
    init = P.random_in_cylinder(n, r, r_in_at(g, z_floor) if lay else g["r_base_in"], z_floor, packing=0.25,
                                rng=np.random.default_rng(int(kp["seed"])))
    # the loose stack is taller than the cup: settle inside a tall straight sleeve over the cup, then drop into it
    names = P.particle_names("s", n)
    sleeve = ring_of_boxes("sl", (g["r_top_in"], g["height"]), (g["r_top_in"], g["height"] + 0.6), 0.004, 24,
                           f'{PP} {PROP_BITS}')
    xml = (f'<mujoco><option {SETTLE_OPTION}/><size memory="512M"/><worldbody>' + "".join(cup_geoms("c", g))
           + "".join(bed_geoms("c", lay, kp, 0.1))
           + "".join(sleeve) + yog_bodies_xml(names, init, mass, kp) + "</worldbody></mujoco>")
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    steps = int(4.0 / 0.002)
    for k in range(steps):
        mujoco.mj_step(m, d)
        if k > steps * 0.6:
            d.qvel[:] *= 0.98
    pos = d.qpos.reshape(-1, 7)[:, :3].copy()
    return {"pos": pos, "info": {"vmax_end": float(np.abs(d.qvel).max()), "z_max": float(pos[:, 2].max()),
                                 "z_min": float(pos[:, 2].min()), "n": n}}


def settled_yogurt(g: dict, kp: dict, n: int, mass: float) -> dict:
    key = {"g": {k: g[k] for k in sorted(g)}, "kp": {k: kp[k] for k in sorted(kp)}, "n": n, "mass": mass, "v": 1}
    h = hashlib.sha1(json.dumps(key, sort_keys=True, default=float).encode()).hexdigest()[:12]
    path = P.DATA_DIR / f"e6_yogurt_{h}.npz"
    if path.exists():
        with np.load(path) as z:
            return {"pos": z["pos"].copy(), "info": json.loads(str(z["info"]))}
    res = _settle(g, kp, n, mass)
    if res["info"]["z_max"] > g["height"] - 0.006:
        raise ValueError(f"e6_yogurt: the settled yogurt reaches z {res['info']['z_max']:.4f} (> rim - 6 mm): lower count")
    P._atomic_save(path, pos=res["pos"], key=json.dumps(key, sort_keys=True, default=float),
                   info=json.dumps(res["info"]))
    return res


# ---- the foil lid ----------------------------------------------------------------------------------------------------
def _flange_area_and_centroid(g: dict, x0: float, x1: float, n: int = 400) -> tuple[float, float]:
    """Area of the flange annulus (r_top_in..flange_out) with x in [x0, x1], and its centroid's x (numerical)."""
    ri, ro = g["r_top_in"], g["flange_out"]
    xs = np.linspace(x0, x1, n)
    def half(rr, x):
        return np.sqrt(np.clip(rr * rr - x * x, 0.0, None))
    wy = 2.0 * (half(ro, xs) - half(ri, xs))          # total y extent of the annulus at x (both sides)
    A = float(np.trapezoid(wy, xs))
    cx = float(np.trapezoid(wy * xs, xs) / A) if A > 0 else 0.5 * (x0 + x1)
    return A, cx


def lid_design(g: dict, lp: dict) -> dict:
    """Strip geometry (cup frame) and the derived adhesion per strip. Strip 0 = the tab end (+x), N-1 = the root."""
    R, n = g["flange_out"], int(lp["n_strips"])
    w = 2.0 * R / n
    strips = []
    area_tot = math.pi * R * R + lp["tab_len"] * lp["tab_w"]
    for k in range(n):
        x1 = R - k * w                     # near (+x) edge
        x0 = x1 - w                        # far edge = this strip's crease (hinge) line
        xi = min(abs(x0), abs(x1)) if x0 * x1 > 0 else 0.0
        xm = 0.5 * (x0 + x1)
        chord = 2.0 * math.sqrt(max(R * R - (xm if x0 * x1 > 0 else 0.0) ** 2, 0.0))
        chord = max(chord, 2.0 * math.sqrt(max(R * R - max(abs(x0), abs(x1)) ** 2, 0.0)))
        A, cx = _flange_area_and_centroid(g, x0, x1)
        c = cx - x0                        # lever of the bond centroid from the crease
        s = lp["peel_N_per_m"] * A / c
        crease_chord = max(2.0 * math.sqrt(max(R * R - x0 * x0, 0.0)), 0.005)
        # patch: two boxes over the flange at +-y, the AABB of the annulus inside the strip on each side
        ys = []
        for xx in np.linspace(x0, x1, 60):
            yo = math.sqrt(max(R * R - xx * xx, 0.0))
            yi = math.sqrt(max(g["r_top_in"] ** 2 - xx * xx, 0.0))
            ys += [yi, yo]
        y_lo, y_hi = min(ys), max(ys)
        xs_ = np.linspace(x0, x1, 400)
        yo_ = np.sqrt(np.clip(R * R - xs_ ** 2, 0, None))
        yi_ = np.sqrt(np.clip(g["r_top_in"] ** 2 - xs_ ** 2, 0, None))
        wy_ = yo_ - yi_
        cy = float(np.trapezoid(wy_ * 0.5 * (yo_ + yi_), xs_) / max(np.trapezoid(wy_, xs_), 1e-12))
        area = w * chord + (lp["tab_len"] * lp["tab_w"] if k == 0 else 0.0)
        strips.append({"k": k, "x0": x0, "x1": x1, "w": w, "chord": chord, "xi": xi, "A": A, "c": c, "s": s,
                       "F90": lp["peel_N_per_m"] * A / w, "y_lo": y_lo, "y_hi": y_hi, "cx": cx, "cy": cy,
                       "mass": lp["mass"] * area / area_tot,
                       "frictionloss": lp["sigma_y"] * crease_chord * lp["foil_t"] ** 2 / 4.0})
    tot = sum(s_["mass"] for s_ in strips)
    for s_ in strips:
        s_["mass"] *= lp["mass"] / tot
    return {"w": w, "R": R, "strips": strips}


class LidLog(Hook):
    """Read-only: logs which strips are still sealed (a patch contact within its margin) and the strips' centres."""

    def __init__(self, cup: str, lid: str, n: int, half_w: float):
        self.cup, self.lid, self.n, self.hw = cup, lid, n, half_w

    def bind(self, model, data) -> None:
        import mujoco
        nm = lambda k: self.lid if k == 0 else f"{self.lid}_s{k}"
        self.sb = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm(k)) for k in range(self.n)]
        self.pb = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{self.lid}_p{k}") for k in range(self.n)]
        self.pmap = {b: k for k, b in enumerate(self.pb)}
        self.tb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{self.lid}_t")   # opt-in tab body (-1 = none)

    def sealed(self, model, data) -> np.ndarray:
        out = np.zeros(self.n)
        for i in range(data.ncon):
            c = data.contact[i]
            for gg in (c.geom1, c.geom2):
                k = self.pmap.get(int(model.geom_bodyid[gg]))
                if k is not None and c.dist <= float(model.geom_margin[gg] + model.geom_gap[gg]):
                    out[k] = 1.0
        return out

    def extra(self, model, data) -> dict[str, Any]:
        cen = np.array([data.xpos[b] + data.xmat[b].reshape(3, 3) @ np.array([self.hw, 0.0, 0.0]) for b in self.sb])
        out = {"lid_sealed": self.sealed(model, data), "lid_strips": cen}
        if getattr(self, "tb", -1) >= 0:      # tab_hinge only: the tab's root (world) and its x axis (root -> free end)
            out["lid_tab"] = np.concatenate([data.xpos[self.tb], data.xmat[self.tb].reshape(3, 3)[:, 0]])
        return out


SEAL_RELEASE_S = 0.02     # debounce: the patch must stay out of contact this long before the strip counts as peeled


class SealRelease(Hook):
    """OPT-IN (seal_release 1): irreversible release of each seal strip. A strip whose patch had a flange contact (armed)
    and then has none for SEAL_RELEASE_S is released for good: its patch geoms stop colliding (contype / conaffinity 0)
    and the root strip's explicit patch pairs get margin -1 m (never detected). Reads only the lid's own contacts and
    changes only the lid's own patch geoms / pairs (an object mechanism, like _f7_fracture's fiber bits). Logged:
    extra/lid_released (N_S,)."""

    def __init__(self, lid: str, n: int):
        self.lid, self.n = lid, n
        self.armed = [False] * n
        self.rel = [False] * n
        self.t_off = [None] * n

    def bind(self, model, data) -> None:
        import mujoco
        self.pg, self.pmap = [], {}
        for k in range(self.n):
            gs = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{self.lid}_p{k}_{sd}") for sd in ("a", "b")]
            self.pg.append(gs)
            for g in gs:
                self.pmap[g] = k
        self.bits = {g: (int(model.geom_contype[g]), int(model.geom_conaffinity[g])) for g in self.pmap}
        self.pairs = {k: [i for i in range(model.npair) if int(model.pair_geom1[i]) in self.pg[k]
                          or int(model.pair_geom2[i]) in self.pg[k]] for k in range(self.n)}
        self.pm = {i: (float(model.pair_margin[i]), float(model.pair_gap[i])) for ps in self.pairs.values() for i in ps}

    def _apply(self, model) -> None:
        for k in range(self.n):
            for g in self.pg[k]:
                ct, ca = (0, 0) if self.rel[k] else self.bits[g]
                model.geom_contype[g], model.geom_conaffinity[g] = ct, ca
            for i in self.pairs[k]:
                model.pair_margin[i] = -1.0 if self.rel[k] else self.pm[i][0]

    def _contact(self, model, data) -> list[bool]:
        on = [False] * self.n
        for i in range(data.ncon):
            c = data.contact[i]
            for gg in (c.geom1, c.geom2):
                k = self.pmap.get(int(gg))
                if k is not None and c.dist <= float(model.geom_margin[gg] + model.geom_gap[gg]):
                    on[k] = True
        return on

    def reset(self, model, data) -> None:
        self.armed, self.rel, self.t_off = [False] * self.n, [False] * self.n, [None] * self.n
        self._apply(model)

    def before_step(self, model, data) -> None:
        on, t, ch = self._contact(model, data), float(data.time), False
        for k in range(self.n):
            if self.rel[k]:
                continue
            if on[k]:
                self.armed[k], self.t_off[k] = True, None
            elif self.armed[k]:
                if self.t_off[k] is None:
                    self.t_off[k] = t
                elif t - self.t_off[k] >= SEAL_RELEASE_S:
                    self.rel[k], ch = True, True
        if ch:
            self._apply(model)

    def extra(self, model, data) -> dict[str, Any]:
        return {"lid_released": np.array([float(v) for v in self.rel])}

    def get_state(self, model, data) -> dict[str, Any]:
        return {"armed": [bool(v) for v in self.armed], "rel": [bool(v) for v in self.rel],
                "t_off": [None if v is None else float(v) for v in self.t_off]}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        if len(state.get("rel") or []) == self.n:
            self.armed = [bool(v) for v in state["armed"]]
            self.rel = [bool(v) for v in state["rel"]]
            self.t_off = [None if v is None else float(v) for v in state["t_off"]]
        self._apply(model)


def lid_xml(name: str, lid: str, g: dict, lp: dict, D: dict) -> tuple[str, str, dict, list]:
    """The strip chain as children of the cup body (cup frame). Returns (xml, actuator xml, ctrl, adhesion specs)."""
    t, H, n = lp["t"], g["height"], int(lp["n_strips"])
    z0 = H + lp["lift"] + t / 2              # the foil plate floats lift above the flange; the patch spheres touch it
    act, ctrl, specs = [], {}, []
    pa = (f'type="sphere" condim="1" {PATCH_BITS} margin="{f(lp["margin"])}" gap="{f(lp["gap"])}" {LIGHT} '
          f'rgba="{FOIL_RGBA}" group="1"')
    xml = ""
    for k in range(n - 1, -1, -1):           # root first (outermost), the tab strip innermost
        s = D["strips"][k]
        bname = lid if k == 0 else f"{lid}_s{k}"
        pos = (s["x0"], 0.0, z0) if k == n - 1 else (D["w"], 0.0, 0.0)
        rng = "-0.35 4.6" if k == n - 1 else "-0.35 3.3"    # -3.0 lost the pinch; -0.35 locks the laid-back chain
        geoms = [f'<geom name="{bname}_foil" type="box" size="{f(s["w"] / 2)} {f(s["chord"] / 2)} {f(t / 2)}" '
                 f'pos="{f(s["w"] / 2)} 0 0" mass="{f(s["mass"] * (0.8 if k == 0 else 1.0))}" {FOIL} '
                 f'{PROP_BITS} rgba="{FOIL_RGBA}"/>']
        tab_body = ""
        if k == 0 and int(lp.get("tab_hinge", 0) or 0) > 0:
            th = math.radians(float(lp.get("tab_up_deg", 0.0) or 0.0))
            fl_t = lp["sigma_y"] * lp["tab_w"] * lp["foil_t"] ** 2 / 4.0
            # the crease on the foil's top face (a tab bent up folds there; +0.5 mm clear of the flange in the start snap)
            tab_body = (f'<body name="{lid}_t" pos="{f(s["w"])} 0 {f(t / 2)}" quat="{f(math.cos(th / 2))} 0 {f(-math.sin(th / 2))} 0">'
                        f'<joint name="{lid}_tab_crease" type="hinge" axis="0 -1 0" pos="0 0 0" range="{f(-0.35 - th)} {f(3.0 - th)}" '
                        f'limited="true" armature="{f(lp["arm"])}" damping="{f(lp["damping"])}" frictionloss="{f(fl_t)}"/>'
                        f'<geom name="{bname}_tab" type="box" size="{f(lp["tab_len"] / 2)} {f(lp["tab_w"] / 2)} {f(t / 2)}" '
                        f'pos="{f(lp["tab_len"] / 2)} 0 {f(-t / 2)}" mass="{f(s["mass"] * 0.2)}" {FOIL} {PROP_BITS} rgba="{FOIL_RGBA}"/></body>')
        elif k == 0:
            geoms.append(f'<geom name="{bname}_tab" type="box" size="{f(lp["tab_len"] / 2)} {f(lp["tab_w"] / 2)} '
                         f'{f(t / 2)}" pos="{f(s["w"] + lp["tab_len"] / 2)} 0 0" mass="{f(s["mass"] * 0.2)}" {FOIL} '
                         f'{PROP_BITS} rgba="{FOIL_RGBA}"/>')
        # the patch body: two boxes over the flange (bottom face on the foil's bottom face)
        rs = lp["patch_r"]
        pz = (H + rs) - z0                   # the sphere's bottom on the flange top
        px = s["cx"] - s["x0"]               # at the bond's centroid on each side
        pg = [f'<geom name="{lid}_p{k}_{sd}" size="{f(rs)}" pos="{f(px)} {f(sg * s["cy"])} {f(pz)}" mass="1e-6" {pa}/>'
              for sd, sg in (("a", 1), ("b", -1))]
        patch = f'<body name="{lid}_p{k}">' + "".join(pg) + "</body>"
        jnt = (f'<joint name="{bname}_crease" type="hinge" axis="0 -1 0" pos="0 0 0" range="{rng}" limited="true" '
               f'armature="{f(lp["arm"])}" damping="{f(lp["damping"])}" frictionloss="{f(s["frictionloss"])}"/>')
        xml_open = f'<body name="{bname}" pos="{fv(pos)}">{jnt}' + "".join(geoms) + patch + tab_body
        xml += xml_open
        an = f"{lid}_seal{k}"
        act.append(f'<general name="{an}" body="{lid}_p{k}" gainprm="0" biastype="affine" biasprm="{f(s["s"])} 0 0" '
                   f'ctrlrange="0 1" ctrllimited="true"/>')
        ctrl[an] = 0.0
        # declared patch box in the cup frame (both boxes' AABB)
        pc = (s["cx"], 0.0, H + rs)
        ph = (rs, s["cy"] + rs, rs)
        specs.append({"actuator": an, "strength": float(f(s["s"])), "margin": lp["margin"], "gap": lp["gap"],
                      "patch_geoms": [f"{lid}_p{k}_a", f"{lid}_p{k}_b"],
                      "patch": {"pos": [round(v, 9) for v in pc], "size": [round(v, 9) for v in ph]},
                      "peel_force_90deg_N": round(float(s["F90"]), 4), "flange_area_m2": round(float(s["A"]), 9),
                      "lever_m": round(float(s["c"]), 6), "refs": list(PEEL_REFS)})
    xml += "</body>" * n
    return xml, "".join(act), ctrl, specs


@register("e6_yogurt_cup")
def build_yogurt_cup(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """Params: any CUP key, any YOG key (count 0 = from the fill), any LID key; lid (object name, default "lid")."""
    params = dict(params or {})
    g = cup_geometry(params)
    kp = {**YOG, **{k: params[k] for k in YOG if k in params}}
    lp = {**LID, **{k: params[k] for k in LID if k in params}}
    lid = str(params.get("lid", "lid"))
    p0 = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float) / np.linalg.norm(ctx.quat)
    R0 = quat_to_mat(q0)
    # cup mass over base + wall + flange by volume
    geoms = cup_geoms(name, g)
    rb = g["r_base_in"] + g["wall"]
    v_base = math.pi * rb ** 2 * g["base"]
    v_wall = 2 * math.pi * 0.5 * (g["r_base_in"] + g["r_top_in"]) * g["wall"] * (g["wall_top"] - g["base"])
    v_fl = math.pi * (g["flange_out"] ** 2 - g["r_top_in"] ** 2) * g["flange_t"]
    rho = g["cup_mass"] / (v_base + v_wall + v_fl)
    geoms = [s.replace("/>", f' density="{f(rho)}"/>') for s in geoms]
    lay = bed_layers(g, kp) if float(kp["bed_z"]) > 0 else []
    geoms += bed_geoms(name, lay, kp, yog_split(g, kp)["m_bed"])
    D = lid_design(g, lp)
    lxml, act, ctrl, specs = lid_xml(name, lid, g, lp, D)
    cup_xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n  <freejoint name="{name}_free"/>\n  '
               + "\n  ".join(geoms) + "\n  " + lxml + "\n</body>")
    sp = yog_split(g, kp)
    n = sp["n"] if float(kp["bed_z"]) > 0 else yog_count(g, kp)
    mass = (sp["m_layer"] if float(kp["bed_z"]) > 0 else kp["mass_total"]) / n
    st = settled_yogurt(g, kp, n, mass)
    adh = params.get("adhesion")                     # opt-in: the yogurt's cohesion (rule 3p); default off
    names = P.particle_names("yogurt" if adh else "yog", n)   # rule 3p reads fill bodies as <entity>_pNNN
    wpos = p0 + st["pos"] @ R0.T
    yxml = yog_bodies_xml(names, wpos, mass, kp)
    if adh:
        if adh.get("mode") != "selective":
            raise ValueError("e6_yogurt: only adhesion mode 'selective' (never on the skin: audit rule 3p)")
        yxml, act_y, ctrl_y, specs_y = yog_selective_adhesion(names, st["pos"], wpos, mass, kp, adh)
        tag = 'contype="2" conaffinity="3" group="1"'
        cup_xml = cup_xml.replace(f'{tag}/>', 'contype="2" conaffinity="259" group="1"/>')   # the bed meets cohesion
        act, specs = act + act_y, specs + specs_y
        ctrl = {**ctrl, **ctrl_y}
    r = float(kp["radius"])
    v_p = 4.0 / 3.0 * math.pi * r ** 3
    yc = {"entity": "yogurt", "N": n, "radius": r, "mass_each": round(mass, 9), "v_p": round(v_p, 12),
          "density_bulk_g_per_mL": round(kp["mass_total"] / (n * v_p / kp["packing"]) / 1000.0, 4),
          "friction": kp["friction"], "friction_roll": kp["friction_roll"], "condim": int(kp["condim"]),
          "owner": name, "settle": st["info"], "yogurt_mass_total": kp["mass_total"],
          "bed": ({"z_top": round(float(kp["bed_z"]), 4), "mass": round(sp["m_bed"], 6), "layers": len(lay),
                   "note": "the yogurt below bed_z as a rigid part of the cup body"} if lay else None)}
    if adh:
        yc["adhesion"] = {k: v for k, v in adh.items() if k != "refs"} | {"refs": list(adh.get("refs") or [])}
    R = g["flange_out"]
    lid_bodies = [lid] + [f"{lid}_s{k}" for k in range(1, int(lp["n_strips"]))] + \
                 [f"{lid}_p{k}" for k in range(int(lp["n_strips"]))] + ([f"{lid}_t"] if int(lp.get("tab_hinge", 0) or 0) > 0 else [])
    aabb = [[-R, -R, 0.0], [R + lp["tab_len"], R, g["height"] + lp["t"]]]
    constants = {
        name: {"kind": "yogurt_cup", "builder": "e6_yogurt_cup", "entity": name, "radius": g["r_top_in"] + g["wall"],
               "height": g["height"], "dims": {"height": g["height"], "top_diameter": 2 * (g["r_top_in"] + g["wall"]),
               "base_diameter": 2 * rb, "flange_out": R}, "aabb": aabb, "mouth_radius": g["r_top_in"],
               "rim_z": g["height"], "mass": g["cup_mass"] + kp["mass_total"] + lp["mass"], "particles": yc,
               "adhesion": specs, "lid": lid, "up_axis": [0.0, 0.0, 1.0]},
        lid: {"kind": "foil_lid", "entity": lid, "n_strips": int(lp["n_strips"]), "strip_w": D["w"],
              "radius": R, "tab": {"len": lp["tab_len"], "w": lp["tab_w"]}, "mass": lp["mass"],
              "frame": "the tab strip's crease line (far edge) centre, x toward the tab, z normal to the foil",
              "strips": [{k_: (round(v, 6) if isinstance(v, float) else v) for k_, v in s.items()}
                         for s in D["strips"]], "root_hinge": f"{lid}_s{int(lp['n_strips']) - 1}_crease",
              "aabb": [[0.0, -R, -lp["t"] / 2], [D["w"] + lp["tab_len"], R, lp["t"] / 2]]},
        "_top": {"particles": yc},
    }
    # the root strip's patch meets the flange only through explicit pairs (MuJoCo filters a body against its parent's
    # weld body: the root strip is the cup's child); same margin / gap / contact parameters as the patch geoms
    nseg, kr = int(g["n_seg"]), int(lp["n_strips"]) - 1
    sr = D["strips"][kr]
    pairs = []
    for sd, sg in (("a", 1), ("b", -1)):
        th = math.atan2(sg * sr["cy"], sr["cx"]) % (2 * math.pi)
        i0 = int(round(th / (2 * math.pi / nseg)))
        for i in (i0 - 1, i0, i0 + 1):
            pairs.append(f'<pair geom1="{lid}_p{kr}_{sd}" geom2="{name}_flange_{i % nseg:02d}" condim="1" '
                         f'margin="{f(lp["margin"])}" gap="{f(lp["gap"])}" {LIGHT.replace(' priority="2"', '')}/>')
    parts = ObjectParts(
        name=name, worldbody=cup_xml + "\n" + yxml, contact="".join(pairs),
        entities={name: [name], lid: lid_bodies, "yogurt": names},
        object_frames={name: name, lid: lid}, particles=names, unlogged_self_contacts=names,
        constants=constants, hooks=[LidLog(name, lid, int(lp["n_strips"]), D["w"] / 2)]
        + ([SealRelease(lid, int(lp["n_strips"]))] if int(lp.get("seal_release", 0) or 0) > 0 else []))
    parts.actuator = act
    parts.actuator_ctrl = ctrl
    return parts


# ---- the concave spoon -----------------------------------------------------------------------------------------------
SPOON_DISH = {"floor_t": 0.001, "floor_scale": 0.62, "rim_z": 0.009, "wall_t": 0.0012, "n_wall": 16,
              "friction": "0.5 0.005 0.004"}


@register("e6_concave_spoon")
def build_concave_spoon(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """grasp_object's catalog dinner spoon with the jam prop bitmask, steel friction, and a concave bowl."""
    params = dict(params or {})
    dp = {**SPOON_DISH, **{k: params.pop(k) for k in list(params) if k in SPOON_DISH}}
    parts = build_grasp_object(name, params, ctx)
    wb = parts.worldbody
    if OBJ_BITS not in wb:
        raise ValueError("e6_concave_spoon: grasp_object's bitmask not found")
    wb = wb.replace(OBJ_BITS, PROP_BITS).replace('friction="1 0.01 0.001"', f'friction="{dp["friction"]}"')
    c = parts.constants[name]
    bl = next(p for p in c["catalog_parts"] if p["name"] == "bowl")
    (bx, by, bz), (ax, ay, az) = bl["pos"], bl["size"]
    i0 = wb.index(f'<geom name="{name}_bowl"')
    i1 = wb.index("/>", i0) + 2
    old = wb[i0:i1]
    import re
    m_bowl = float(re.search(r'mass="([^"]+)"', old).group(1))
    keep = re.sub(r'mass="[^"]+"', "", old[old.index("type="):-2])
    keep = re.sub(r'(?<![a-z])(type|size|pos|quat)="[^"]+"', "", keep).strip()
    # floor: a flat ellipsoid at the bowl's bottom; wall: 16 boxes on the ellipse, tilted outward to the rim
    fs = dp["floor_scale"]
    geoms = [f'<geom name="{name}_bowl" type="ellipsoid" size="{f(ax * fs)} {f(ay * fs)} {f(dp["floor_t"] / 2)}" '
             f'pos="{f(bx)} 0 {f(bz - az + dp["floor_t"] / 2)}" mass="{f(0.4 * m_bowl)}" {keep}/>']
    n = int(dp["n_wall"])
    z_lo, z_hi = bz - az + dp["floor_t"], bz - az + dp["rim_z"]
    for i in range(n):
        th = 2 * math.pi * (i + 0.5) / n
        p_lo = np.array([ax * fs * math.cos(th), ay * fs * math.sin(th), z_lo])
        p_hi = np.array([(ax - dp["wall_t"]) * math.cos(th), (ay - dp["wall_t"]) * math.sin(th), z_hi])
        th0, th1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        seg = math.hypot(ax * (math.cos(th1) - math.cos(th0)), ay * (math.sin(th1) - math.sin(th0)))
        u = p_hi - p_lo
        L = float(np.linalg.norm(u))
        u /= L
        tang = np.array([-ax * math.sin(th), ay * math.cos(th), 0.0])
        tang /= np.linalg.norm(tang)
        cen = 0.5 * (p_lo + p_hi) + np.cross(tang, u) * (dp["wall_t"] / 2)
        geoms.append(f'<geom name="{name}_bowlw{i:02d}" type="box" size="{f(seg * 0.56)} {f(L / 2 + 0.0006)} '
                     f'{f(dp["wall_t"] / 2)}" pos="{f(bx + cen[0])} {f(cen[1])} {f(cen[2])}" '
                     f'xyaxes="{fv(tang)} {fv(u)}" mass="{f(0.6 * m_bowl / n)}" {keep}/>')
    wb = wb[:i0] + "\n  ".join(geoms) + wb[i1:]
    parts.worldbody = wb
    c["concave_bowl"] = {"builder": "e6_concave_spoon", **dp, "inner_depth": dp["rim_z"] - dp["floor_t"],
                         "note": "dish inside the catalog bowl's footprint; catalog_parts' bowl kept for the rubric"}
    c["particle_contact"] = {"conaffinity_bit2": True, "friction": dp["friction"], "builder": "e6_concave_spoon"}
    return parts
