"""Pill splitting objects for ADL-061 "Split a pill with a pill cutter" (tasks/split_pill; 2026-11-14).

`scored_tablet`: a round tablet with one V-shaped score line across its top, as two half-tablets on ONE joint at the
score (2026-11-14: a breakaway law on the object's own joint, the halves staying connected;
mechanism kind M1).
  * Geometry and mass from Okada et al. 2016 (Chem. Pharm. Bull. 64(8):1142-1148, doi 10.1248/cpb.c16-00177; V):
    diameter 8 mm, height ~3 mm, 200 mg; score depth h 1.5 mm, score angle theta 60 deg (their Table 2 row).
  * Dividing strength 26.79 +- 2.26 N (Okada 2016 Table 2, h 1.5 mm, theta 60 deg: a 45 deg triangular-pole blade
    probe driven into the score; V). That is the blade force at which the tablet splits; a pill cutter's razor blade is
    sharper, so a real cutter likely needs less (not measured: U). Diametral hardness of the same tablet 23.67 N.
  * The joint: a hinge along the score line at the score's apex (the top of the 1.5 mm ligament). Two-sided breakaway
    law (hoigenbench/sim/objects/_a5_breakaway.py): elastic to a peak torque over 0.03 rad, then the yield value falls
    to 0 over 0.05 rad (the crack runs) and the halves hinge freely (range +-100 deg). The peak torque is CALIBRATED on
    the cutter rig so that the blade force at the split equals the dividing strength: `tau_peak` param, default
    from that rig.
  * Armature on the hinge: armature_for(k_e) (omega <= 300 rad/s at dt 2 ms, chosen, numerical). It adds
    rotational inertia to the hinge only.
  * Contact: stiff impedance (solref 0.004, solimp 0.99-0.999) as the other light bodies; friction 0.4 (tablet
    on polypropylene, estimate).
  * Opt-in params `solref` (s) and `solimp`: a stiffer tablet contact for a task whose episode.sim_dt
    is below 2 ms (solref >= 2 x sim_dt). With sim_dt 0.5 ms, solref 0.001 the contact carries the dividing force with
    0.3-0.6 mm of penetration (tasks/split_pill/source/feasibility.md); `tau_peak` is then 0.0268 N m
    (the same rig). Defaults unchanged.
  * Frame: the centre of the bottom face, z up; the score runs along local y; half A (x < 0) is the logged body,
    half B (x > 0) the child `<name>_b`.
  * Logged extra (BreakawayHook): `<name>_score_x` (|hinge angle|, rad), `<name>_score_xp` (damage), `<name>_score_broken`,
    `<name>_score_tau`.

`pill_cutter_hinged`: a hinged pill cutter (catalog `pill_cutter`, 75 x 38 x 24 mm, 25 g: estimates).
  * Base 75 x 38 x 12 mm (18 g) with a V-guide (two 1.5 mm walls at +-45 deg, apex towards +x) that centres a round
    tablet under the blade, and a 3 mm wide, 2 mm deep groove under the blade line (the pad a real cutter's blade
    closes onto, as a gap).
  * Side rims 4 mm tall: the closed lid stands 4 mm over the base top, a pocket for the 3 mm tablet.
  * Lid 75 x 38 x 6 mm (7 g) on a hinge at the base's -x end, axis -y (+q opens), range 0-110 deg; damping 5e-4
    N m s/rad, frictionloss 1e-3 N m (estimates: a loose plastic pin hinge; the lid falls under its own weight).
  * Blade: a 20 x 0.6 mm steel strip under the lid, 39.5 mm from the hinge, 5 mm deep: it reaches 1 mm below the base
    top when the lid is closed (0.6 mm flat edge: a sharp edge is below contact resolution; chosen).
  * The press point (the lid's front, 33 mm past the blade) gives a lever ratio of ~1.7: ~16 N on the lid's front
    splits the 26.8 N tablet (rig).
  * Opt-in params `solref`, `solmix`, `solimp`: stiffer contacts of the 25 g cutter for a task with a smaller
    episode.sim_dt (a 15-25 N press sinks the light base ~0.4-1 mm into the table at the defaults). Defaults unchanged.
  * Frame: the centre of the base's bottom face, z up, the hinge on -x. Constants give the blade line, the V-slot
    region (where a tablet sits under the blade), the groove, the lid joint, the press point.
  * Logged extra (JointLogHook): `<name>_lid_q` (rad, 0 closed).

Bitmasks: props contype 16 / conaffinity 17 (as the other props).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _a5_breakaway as BA
from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv

BITS = 'contype="16" conaffinity="17"'
PP = 'condim="4" friction="0.5 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
TAB = 'condim="4" friction="0.4 0.004 0.0001" solref="0.004 1" solimp="0.995 0.9995 0.001" solmix="1000"'

TABLET: dict[str, Any] = {"d": 0.008, "h": 0.003, "mass": 0.0002, "score_depth": 0.0015, "score_angle_deg": 60.0,
                          "F_divide": 26.79, "tau_peak": None, "x_peak": 0.03, "soften": 0.05, "x_max_deg": 100.0,
                          "n_arc": 12, "solref": None, "solimp": None, "rgba": (0.95, 0.93, 0.88, 1.0)}
CUTTER: dict[str, Any] = {"base": (0.075, 0.038, 0.012), "lid_t": 0.006, "base_mass": 0.018, "lid_mass": 0.007,
                          "x_blade": 0.005, "blade_len_y": 0.020, "blade_t": 0.0006, "blade_below": 0.001,
                          "groove_w": 0.003, "groove_d": 0.002, "v_wall_h": 0.0015, "v_wall_t": 0.002,
                          "v_wall_len": 0.014, "pill_r_for_v": 0.004, "lid_open_deg": 110.0, "hinge_inset": 0.003, "pocket": 0.004,
                          "press_x": 0.033, "solref": None, "solmix": None, "solimp": None, "rgba": (0.55, 0.75, 0.85, 1.0), "lid_rgba": (0.55, 0.75, 0.85, 0.6),
                          "blade_rgba": (0.75, 0.75, 0.78, 1.0)}
# Calibrated on the cutter rig: the hinge peak torque at which
# the blade force at the split equals F_divide with this cutter's geometry. Updated from the rig, never from a policy.
TAU_PEAK_CAL = 0.0201          # N m, calibrated (rig v1 placeholder = F_divide x 1.5 mm / 2, the 3-point estimate)


class JointLogHook(Hook):
    """Logs an object's own joint angles as extra/<obj>_<key>; applies nothing."""

    def __init__(self, obj: str, joints: dict[str, str]):
        self.obj, self.joints = obj, dict(joints)

    def bind(self, model, data) -> None:
        import mujoco
        self.adr = {k: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
                    for k, j in self.joints.items()}

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.obj}_{k}": float(data.qpos[a]) for k, a in self.adr.items()}


def _pose(ctx):
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    return pos, quat


def half_tablet_vertices(p: dict, side: float) -> np.ndarray:
    """Convex hull points of one half (side +1: x >= 0) with its half of the V score."""
    r, H, h = p["d"] / 2, p["h"], p["score_depth"]
    c = h * math.tan(math.radians(p["score_angle_deg"] / 2))      # the score's half-width at the top
    n = int(p["n_arc"])
    pts = []
    for t in np.linspace(-math.pi / 2, math.pi / 2, n):
        x, y = r * math.cos(t), r * math.sin(t)
        pts.append((x, y, 0.0))
        if x >= c:
            pts.append((x, y, H))
    yc = math.sqrt(max(r * r - c * c, 0.0))
    pts += [(c, yc, H), (c, -yc, H), (0.0, r, H - h), (0.0, -r, H - h)]
    v = np.asarray(pts)
    v[:, 0] *= side
    return v


def tablet_law(name: str, p: dict) -> BA.YieldLaw:
    tau = float(p["tau_peak"] if p.get("tau_peak") is not None else TAU_PEAK_CAL)
    return BA.breakaway_law(f"{name}_score", "score", tau, x_peak=float(p["x_peak"]), soften=float(p["soften"]),
                            residual=0.0, two_sided=True,
                            refs=["Okada N et al. 2016 Chem Pharm Bull 64(8):1142-1148 Table 2: dividing strength "
                                  "26.79 +- 2.26 N (8 mm, h 1.5 mm, theta 60 deg; V)",
                                  "tau_peak calibrated on an offline rig"])


@register("scored_tablet")
def build_scored_tablet(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**TABLET, **(params or {})}
    pos, quat = _pose(ctx)
    H, h, r = float(p["h"]), float(p["score_depth"]), float(p["d"]) / 2
    m2 = float(p["mass"]) / 2
    law = tablet_law(name, p)
    Ih = m2 * (r * r) / 3                                          # a half about the score (descriptive)
    arm = BA.armature_for(law.k_e, Ih)
    va, vb = half_tablet_vertices(p, -1.0), half_tablet_vertices(p, +1.0)
    hz = H - h
    vb_local = vb - np.array([0.0, 0.0, hz])                       # half B in its body frame (origin at the apex)
    assets = (f'<mesh name="{name}_a_mesh" vertex="{fv(va.ravel())}"/>'
              f'<mesh name="{name}_b_mesh" vertex="{fv(vb_local.ravel())}"/>')
    tab = TAB
    if p.get("solref") is not None:        # opt-in: a stiffer contact for a scene with a smaller sim_dt
        tab = tab.replace('solref="0.004 1"', f'solref="{f(float(p["solref"]))} 1"')
    if p.get("solimp") is not None:
        tab = tab.replace('solimp="0.995 0.9995 0.001"', f'solimp="{fv(p["solimp"])}"')
    g = f'{tab} {BITS} rgba="{fv(p["rgba"])}"'
    jx = BA.joint_xml(law, "hinge", (0.0, -1.0, 0.0), math.radians(float(p["x_max_deg"])), armature=arm)
    I1 = (m2 * (3 * r * r + H * H) / 12, m2 * (3 * r * r + H * H) / 12, m2 * r * r / 2)
    cx = 4 * r / (3 * math.pi)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="{f(-cx)} 0 {f(H / 2)}" mass="{f(m2)}" diaginertia="{fv(I1)}"/>\n'
           f'  <geom name="{name}_a" type="mesh" mesh="{name}_a_mesh" {g} mass="0"/>\n'
           f'  <body name="{name}_b" pos="0 0 {f(hz)}">\n'
           f'    {jx}\n'
           f'    <inertial pos="{f(cx)} 0 {f(H / 2 - hz)}" mass="{f(m2)}" diaginertia="{fv(I1)}"/>\n'
           f'    <geom name="{name}_bg" type="mesh" mesh="{name}_b_mesh" {g} mass="0"/>\n'
           f'  </body>\n'
           f'</body>')
    c = {"entity": name, "kind": "scored_tablet", "mass": float(p["mass"]), "up_axis": [0, 0, 1],
         "parts": [f"{name}_b"], "diameter": float(p["d"]), "height": H, "score_axis_local": [0.0, 1.0, 0.0],
         "score": {"joint": f"{name}_score", "depth": h, "angle_deg": float(p["score_angle_deg"]),
                   "apex_local": [0.0, 0.0, hz], "F_divide_N": float(p["F_divide"]), "law": law.as_constants(),
                   "armature": arm},
         "refs": ["Okada N, Hayashi Y, Onuki Y, Miura T, Obata Y, Takayama K. Mechanical stress simulation of scored "
                  "tablets based on the finite element method and experimental verification. Chem Pharm Bull "
                  "2016;64(8):1142-1148, Table 2 (V)", "friction 0.4: estimate"]}
    hook = BA.BreakawayHook(name, [law])
    return ObjectParts(name=name, assets=assets, worldbody=xml, entities={name: [name], f"{name}_b": [f"{name}_b"]},
                       object_frames={name: name}, constants={name: c}, hooks=[hook])


def cutter_geometry(p: dict) -> dict:
    bx, by, bz = (float(v) for v in p["base"])
    x_h = -bx / 2 + float(p["hinge_inset"])
    d_b = float(p["x_blade"]) - x_h
    return {"bx": bx, "by": by, "bz": bz, "x_h": x_h, "z_h": bz + float(p["pocket"]), "d_b": d_b, "d_f": float(p["press_x"]) - x_h,
            "x_b": float(p["x_blade"])}


@register("pill_cutter_hinged")
def build_pill_cutter_hinged(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**CUTTER, **(params or {})}
    pos, quat = _pose(ctx)
    G = cutter_geometry(p)
    bx, by, bz, x_b = G["bx"], G["by"], G["bz"], G["x_b"]
    gw, gd = float(p["groove_w"]), float(p["groove_d"])
    PP = globals()["PP"]
    if p.get("solref") is not None:        # opt-in: stiffer cutter contacts for a scene with a smaller sim_dt
        PP = PP.replace('solref="0.004 1"', f'solref="{f(float(p["solref"]))} 1"')
    if p.get("solmix") is not None:
        PP = PP.replace('solmix="10"', f'solmix="{f(float(p["solmix"]))}"')
    if p.get("solimp") is not None:
        PP = PP.replace('solimp="0.95 0.99 0.001"', f'solimp="{fv(p["solimp"])}"')
    g = f'{PP} {BITS} rgba="{fv(p["rgba"])}"'
    # base: a lower slab under the groove, two upper slabs beside it
    x0, x1 = -bx / 2, bx / 2
    xa, xb_ = x_b - gw / 2, x_b + gw / 2
    boxes = [("low", ((x0 + x1) / 2, 0, (bz - gd) / 2), ((x1 - x0) / 2, by / 2, (bz - gd) / 2)),
             ("top_back", ((x0 + xa) / 2, 0, bz - gd / 2), ((xa - x0) / 2, by / 2, gd / 2)),
             ("top_front", ((xb_ + x1) / 2, 0, bz - gd / 2), ((x1 - xb_) / 2, by / 2, gd / 2))]
    geoms = [f'<geom name="{name}_{n}" type="box" pos="{fv(c)}" size="{fv(s)}" {g}/>' for n, c, s in boxes]
    # V-guide: inner faces through the apex at +-45 deg, apex towards +x; a tablet of radius r touching both walls
    # sits centred under the blade
    r_v, wt, wh, wl = float(p["pill_r_for_v"]), float(p["v_wall_t"]), float(p["v_wall_h"]), float(p["v_wall_len"])
    x_apex = x_b + r_v * math.sqrt(2.0)
    for k, s in enumerate((1.0, -1.0)):
        d = np.array([-math.cos(math.pi / 4), s * math.sin(math.pi / 4)])      # along the wall, away from the apex
        nrm = np.array([math.sin(math.pi / 4), s * math.cos(math.pi / 4)])     # outward (away from the V's inside)
        ctr = np.array([x_apex, 0.0]) + d * wl / 2 + nrm * wt / 2
        yaw = math.atan2(d[1], d[0])
        geoms.append(f'<geom name="{name}_v{k}" type="box" pos="{f(ctr[0])} {f(ctr[1])} {f(bz + wh / 2)}" '
                     f'size="{f(wl / 2)} {f(wt / 2)} {f(wh / 2)}" euler="0 0 {f(yaw)}" {g}/>')
    mb, ml = float(p["base_mass"]), float(p["lid_mass"])
    Ib = (mb * (by ** 2 + bz ** 2) / 12, mb * (bx ** 2 + bz ** 2) / 12, mb * (bx ** 2 + by ** 2) / 12)
    lt = float(p["lid_t"])
    Il = (ml * (by ** 2 + lt ** 2) / 12, ml * (bx ** 2 + lt ** 2) / 12, ml * (bx ** 2 + by ** 2) / 12)
    x_h, z_h = G["x_h"], G["z_h"]
    pocket = float(p["pocket"])
    for k, s_ in enumerate((1.0, -1.0)):                           # side rims the closed lid rests over
        geoms.append(f'<geom name="{name}_rim{k}" type="box" pos="0 {f(s_ * (by / 2 - 0.001))} {f(bz + pocket / 2)}" '
                     f'size="{f(bx / 2)} 0.001 {f(pocket / 2)}" {g}/>')
    lid_hx = (x1 - x_h) / 2                                        # lid half length, from the hinge to the front
    bl_y, bl_t, below = float(p["blade_len_y"]), float(p["blade_t"]), float(p["blade_below"])
    bl_hz = (pocket + below) / 2                                   # blade half height under the lid's underside
    lid = (f'  <body name="{name}_lid" pos="{f(x_h)} 0 {f(z_h)}">\n'
           f'    <joint name="{name}_lid_hinge" type="hinge" axis="0 -1 0" range="0 {f(math.radians(float(p["lid_open_deg"])))}" '
           f'limited="true" damping="5e-4" frictionloss="1e-3" armature="1e-6" solreflimit="0.004 1" '
           f'solimplimit="0.95 0.99 0.001"/>\n'
           f'    <inertial pos="{f(lid_hx)} 0 {f(lt / 2)}" mass="{f(ml)}" diaginertia="{fv(Il)}"/>\n'
           f'    <geom name="{name}_lid_g" type="box" pos="{f(lid_hx)} 0 {f(lt / 2)}" '
           f'size="{f(lid_hx)} {f(by / 2)} {f(lt / 2)}" {PP} {BITS} rgba="{fv(p["lid_rgba"])}" mass="0"/>\n'
           f'    <geom name="{name}_blade" type="box" pos="{f(G["d_b"])} 0 {f(-bl_hz)}" '
           f'size="{f(bl_t / 2)} {f(bl_y / 2)} {f(bl_hz)}" {PP} {BITS} rgba="{fv(p["blade_rgba"])}" mass="0"/>\n'
           f'  </body>\n')
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(bz / 2)}" mass="{f(mb)}" diaginertia="{fv(Ib)}"/>\n  '
           + "\n  ".join(geoms) + "\n" + lid + "</body>")
    c = {"entity": name, "kind": "pill_cutter", "mass": mb + ml, "up_axis": [0, 0, 1], "parts": [f"{name}_lid"],
         "size": [bx, by, G["z_h"] + lt], "base_top_z": bz, "pocket": pocket,
         "lid": {"entity": f"{name}_lid", "joint": f"{name}_lid_hinge", "axis_local": [0.0, -1.0, 0.0],
                 "hinge_local": [x_h, 0.0, z_h], "open_max": math.radians(float(p["lid_open_deg"])),
                 "press_local_closed": [float(p["press_x"]), 0.0, G["z_h"] + lt], "lever_ratio": G["d_f"] / G["d_b"]},
         "blade": {"x_local": x_b, "half_len_y": bl_y / 2, "thickness": bl_t, "below_lid": below},
         "slot": {"centre_local": [x_b, 0.0, bz], "axis_local": [0.0, 1.0, 0.0], "half_x": 0.003, "half_y": 0.004,
                  "groove_w": gw, "groove_d": gd, "v_apex_local": [x_apex, 0.0, bz]},
         "refs": ["catalog pill_cutter: 75 x 38 x 24 mm, 25 g (estimates)", "hinge damping / friction: estimates",
                  "blade 0.6 mm flat edge: chosen (contact resolution)"]}
    hook = JointLogHook(name, {"lid_q": f"{name}_lid_hinge"})
    excl = f'<exclude body1="{name}" body2="{name}_lid"/>'     # object-internal: the lid and its own base
    return ObjectParts(name=name, worldbody=xml, contact=excl, entities={name: [name], f"{name}_lid": [f"{name}_lid"]},
                       object_frames={name: name}, constants={name: c}, hooks=[hook])
