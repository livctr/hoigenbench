"""Juice box with a foil-sealed straw hole and a telescoping straw in a sleeve, for ADL-032 "Insert a straw into a juice
box" (tasks/juice_straw; 2026-11-14).

`juice_box_foil` builds TWO free objects from one scene item: the box `<name>` and its straw `<name>_straw`, which
starts collapsed in an open sleeve on the box's front face (a reading of the task: the
straw in an open sleeve instead of a film wrapper glued to the box). Building both from one item keeps the straw in its
sleeve on every perturbed start.

**The box** (catalog juice_box_200ml): 64 x 40 x 103 mm (estimate: a 200 ml aseptic brick, catalog), 0.21 kg
(derived: 200 ml x ~1.04 g/ml + ~10 g pack, catalog). Rigid hollow shell, walls 1.5 mm (a stand-in for ~0.5 mm
paperboard; thin walls and light parts tunnel); the juice is NOT modelled as liquid: its mass is the box
body's inertial mass (a rigid stand-in; "no juice spilled" is scored from the box's tilt and squeeze, see the task).
Friction 0.5 (skin / PE-coated paperboard, estimate).

**The straw hole** (mechanism kind M1, 2026-11-14: a breakaway law on the object's own joints,
the parts staying connected): a 7 x 7 mm square hole in the top, 18 mm right of the top's centre (estimate: SIG lists
6 and 8 mm straw holes for its XSlimBloc carton, sig.biz package finder, V-cit), covered by the foil seal as FOUR
triangular petals, each hinged on one edge of the hole, apices meeting at the centre (the cross-tear a straw makes
in foil). Each petal's hinge carries the shared breakaway law (hoigenbench/sim/objects/_a5_breakaway.py): elastic to a
peak torque, then the yield value falls to a small residual over 0.3 rad (the tear runs; the torn foil bends
plastically), irreversible. The petals open DOWN into the box only (range 0-100 deg; the closed pose is the joint's
stiff limit). The peak torque is CALIBRATED on the straw rig so that a straw pushed straight down on the hole's centre breaks
through at the sourced puncture force:
  * 8.83 N: straw puncture force of an aluminium-foil laminate straw cap, measured with a 4 mm straw at 100 mm/min on a
    strograph (US 8,464,888 B2, "Lid of beverage container", Google Patents text; V-cit). The nearest measured product:
    the carton's own laminate (PE / Al / PE over a pre-punched hole) is not measured (U).
Petal: 1 mm thick (a stand-in for the ~0.1 mm laminate, contact resolution), 0.02 g (estimate). Armature on each hinge
from armature_for(k_e) (omega <= 300 rad/s at dt 2 ms; numerical, chosen). Petal-petal contacts are excluded
(object-internal; the petals of one foil sheet).

**The sleeve**: a square channel (6.2 mm inside, 1.5 mm walls: a stand-in for a clear film sleeve) on the box's front
face, 15 mm left of the face's centre, from 5 mm to 93 mm high, closed at the bottom, open at the top.

**The straw** (catalog drinking_straw_telescoping: 5 mm x 100 mm collapsed, 0.5 g, estimates): an outer tube (r 2.5 mm,
60 mm, its lower end cut at 45 deg to a point) and an inner tube (r 2.1 mm, 60 mm) on a slide inside it. Collapsed
100 mm, extended 145 mm (the inner pulled out 45 mm; catalog length range 0.10-0.16 m). 0.25 g per tube (estimate).
  * The slide: a friction fit (frictionloss 0.3 N, estimate: no measured data for telescoping straws) and a stiff end
    stop at full extension (solimplimit 0.99-0.999). Armature 1 g on the slide (numerical, chosen: the pinch rig
    showed a 0.25 g slide DOF with frictionloss alone, or with a click spring on 5.6 g of armature, blowing the straw
    out of a 3 N pinch; 1 g with the friction fit is stable).
    The optional click (DetentHook, `click_N` > 0; off by default) stays in the module for a click pen.
  * Pushed by the INNER tube the straw slides shut at ~0.3 N (a friction fit), so a person holds the outer tube near
    the point to push it in (the task text).
  * Contacts: solref 0.004, solimp 0.99-0.999, solmix 1000 (light bodies); friction 0.5 (PP on skin,
    estimate). Light-part check: the 0.5 g straw at 8.83 N penetrates
    ~0.28 mm at d 0.999 (budget 0.3 mm), confirmed on the rig.
  * Frame: the outer tube's point (lowest end), z up along the straw.
  * Logged: extra/<name>_straw_ext (m, 0 collapsed .. 0.045 extended).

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
BOX_G = 'condim="4" friction="0.5 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
LIGHT_G = 'condim="4" friction="0.5 0.005 0.0001" solref="0.004 1" solimp="0.99 0.999 0.001" solmix="1000"'

BOX: dict[str, Any] = {"size": (0.064, 0.040, 0.103), "mass": 0.21, "wall": 0.0015, "hole": 0.007,
                       "hole_xy": (0.018, 0.0), "petal_t": 0.001, "petal_mass": 2e-5, "petal_gap": 0.0003,
                       "F_puncture": 8.83, "tau_peak": None, "x_peak": 0.08, "soften": 0.3, "residual_frac": 0.1,
                       "open_deg": 100.0, "sleeve_x": -0.015, "sleeve_in": 0.0062, "sleeve_wall": 0.0015,
                       "sleeve_z": (0.005, 0.093), "rgba": (0.95, 0.65, 0.2, 1.0), "foil_rgba": (0.8, 0.8, 0.82, 1.0),
                       "sleeve_rgba": (0.85, 0.9, 0.95, 0.5), "straw": True}
STRAW: dict[str, Any] = {"r_out": 0.0025, "r_in": 0.0021, "L_out": 0.060, "L_in": 0.060, "in0": 0.040,
                         "ext": 0.045, "m_out": 0.00025, "m_in": 0.00025, "tip_deg": 45.0, "fric_fit": 0.3,
                         "click_N": 0.0, "click_w": 0.002, "n_ring": 12, "rgba": (0.3, 0.6, 0.95, 1.0),
                         "rgba_in": (0.95, 0.95, 0.95, 1.0), "armature": 0.001}
# Calibrated on the straw rig: the per-petal peak hinge torque
# at which a straw pushed straight down on the hole's centre breaks through at F_puncture. Updated from the rig only.
TAU_PEAK_CAL = 0.0117          # N m, calibrated (rig v1 start: F_puncture x 2.5 mm lever / 2 petals)


class DetentHook(Hook):
    """A position-dependent force on an object's own slide joint (the remote.py pattern): F(s) from a table, applied
    through the joint's spring reference (passive force -k (s - ref) = F). Logs extra/<obj>_<key>."""

    def __init__(self, obj: str, joint: str, key: str, table: list[tuple[float, float]]):
        self.obj, self.joint, self.key = obj, joint, key
        self.tab = np.asarray(table, float)

    def bind(self, model, data) -> None:
        import mujoco
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.joint)
        self.adr = int(model.jnt_qposadr[jid])
        self.k = float(model.jnt_stiffness[jid])

    def force(self, s: float) -> float:
        return float(np.interp(s, self.tab[:, 0], self.tab[:, 1]))

    def _apply(self, model, data) -> None:
        s = float(data.qpos[self.adr])
        model.qpos_spring[self.adr] = s + self.force(s) / self.k

    def reset(self, model, data) -> None:
        self._apply(model, data)

    def before_step(self, model, data) -> None:
        self._apply(model, data)

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.obj}_{self.key}": float(data.qpos[self.adr])}


class JointLog(Hook):
    """Logs an object's own slide / hinge as extra/<obj>_<key>; applies nothing."""

    def __init__(self, obj: str, joint: str, key: str):
        self.obj, self.joint, self.key = obj, joint, key

    def bind(self, model, data) -> None:
        import mujoco
        self.adr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.joint)])

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.obj}_{self.key}": float(data.qpos[self.adr])}


def _pose(ctx):
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    return pos, quat


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _rot(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R @ np.asarray(v, float)


def petal_law(name: str, k: int, p: dict) -> BA.YieldLaw:
    tau = float(p["tau_peak"] if p.get("tau_peak") is not None else TAU_PEAK_CAL)
    return BA.breakaway_law(f"{name}_petal{k}", f"p{k}", tau, x_peak=float(p["x_peak"]), soften=float(p["soften"]),
                            residual=float(p["residual_frac"]) * tau,
                            refs=["US 8,464,888 B2 (Google Patents text; V-cit): straw puncture of an Al-foil laminate "
                                  "straw cap 8.83 N (4 mm straw, 100 mm/min)",
                                  "tau_peak calibrated on an offline rig"])


def straw_detent_table(s: dict) -> list[tuple[float, float]]:
    """F(s) along +s (extension positive): 0, then a bump that resists extension (-click), then pulls into the end stop
    and resists collapse (+click). Width click_w per quarter (slope click_N / click_w)."""
    S, w, Fc = float(s["ext"]), float(s["click_w"]), float(s["click_N"])
    return [(-1.0, 0.0), (S - 4 * w, 0.0), (S - 3 * w, -Fc), (S - 2 * w, 0.0), (S - w, Fc), (S + 1.0, Fc)]


def straw_mesh(s: dict) -> np.ndarray:
    """Outer tube hull points in the straw frame: the top ring at z = L_out, the bottom ring on the 45 deg cut whose
    lowest point (the tip) is at the origin."""
    ro, L, n = float(s["r_out"]), float(s["L_out"]), int(s["n_ring"])
    ta = math.tan(math.radians(float(s["tip_deg"])))
    pts = []
    for th in np.linspace(0, 2 * math.pi, n, endpoint=False):
        x, y = ro * math.cos(th), ro * math.sin(th)
        pts.append((x + ro, y, (x + ro) * ta))
        pts.append((x + ro, y, L))
    return np.asarray(pts) - np.array([0.0, 0.0, 0.0])


def _light_g(s: dict) -> str:
    """LIGHT_G with the opt-in per-task numerics (2026-11-21): `solref` (s) for a task whose
    episode.sim_dt is below 2 ms (solref >= 2 x sim_dt), `priority` (1 = the v3 skin's: equal priority, so the straw's
    solmix 1000 impedance governs skin-straw contacts while friction stays the per-component max with the skin's).
    Both None (default): the string is unchanged (bit-identical)."""
    g = globals()["LIGHT_G"]
    if s.get("solref") is not None:
        g = g.replace('solref="0.004 1"', f'solref="{f(float(s["solref"]))} 1"')
    if s.get("solimp") is not None:
        g = g.replace('solimp="0.99 0.999 0.001"', f'solimp="{fv(s["solimp"])}"')
    if s.get("priority") is not None:
        g += f' priority="{int(s["priority"])}"'
    return g


def build_straw(name: str, s: dict, pos, quat) -> tuple[str, str, dict, list[Hook]]:
    ro, ri, Lo, Li = float(s["r_out"]), float(s["r_in"]), float(s["L_out"]), float(s["L_in"])
    mo, mi, S = float(s["m_out"]), float(s["m_in"]), float(s["ext"])
    v = straw_mesh(s)
    asset = f'<mesh name="{name}_outer_mesh" vertex="{fv(v.ravel())}"/>'
    LIGHT_G = _light_g(s)
    tab = straw_detent_table(s)
    click = float(s["click_N"]) > 0
    slope = float(s["click_N"]) / float(s["click_w"])
    arm = float(s["armature"]) if s.get("armature") is not None else BA.armature_for(slope)
    k_spring = 1000.0 if click else 0.0                                     # N/m, chosen (any k works: ref moves)
    Io = (mo * (3 * ro ** 2 + Lo ** 2) / 12, mo * (3 * ro ** 2 + Lo ** 2) / 12, mo * ro ** 2 / 2)
    Ii = (mi * (3 * ri ** 2 + Li ** 2) / 12, mi * (3 * ri ** 2 + Li ** 2) / 12, mi * ri ** 2 / 2)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="{f(ro)} 0 {f(Lo / 2)}" mass="{f(mo)}" diaginertia="{fv(Io)}"/>\n'
           f'  <geom name="{name}_outer" type="mesh" mesh="{name}_outer_mesh" {LIGHT_G} {BITS} rgba="{fv(s["rgba"])}" '
           f'mass="0"/>\n'
           f'  <body name="{name}_inner" pos="{f(ro)} 0 {f(float(s["in0"]))}">\n'
           f'    <joint name="{name}_slide" type="slide" axis="0 0 1" range="0 {f(S)}" limited="true" '
           f'stiffness="{f(k_spring)}" springref="0" armature="{f(arm)}" frictionloss="{f(float(s["fric_fit"]))}" '
           f'solreflimit="0.004 1" solimplimit="0.99 0.999 0.001"/>\n'
           f'    <inertial pos="0 0 {f(Li / 2)}" mass="{f(mi)}" diaginertia="{fv(Ii)}"/>\n'
           f'    <geom name="{name}_inner_g" type="cylinder" size="{f(ri)} {f(Li / 2)}" pos="0 0 {f(Li / 2)}" '
           f'{LIGHT_G} {BITS} rgba="{fv(s["rgba_in"])}" mass="0"/>\n'
           f'  </body>\n'
           f'</body>')
    c = {"entity": name, "kind": "telescoping_straw", "mass": mo + mi, "up_axis": [0, 0, 1], "parts": [f"{name}_inner"],
         "axis_local": [0.0, 0.0, 1.0], "tip_local": [0.0, 0.0, 0.0], "axis_point_local": [ro, 0.0, 0.0],
         "r_out": ro, "r_in": ri, "outer_len": Lo, "inner": {"entity": f"{name}_inner", "joint": f"{name}_slide",
                                                              "z0_local": float(s["in0"]), "len": Li},
         "length_collapsed": float(s["in0"]) + Li, "ext_max": S, "detent": {"table": [list(r) for r in tab],
                                                                            "fric_fit_N": float(s["fric_fit"]),
                                                                            "armature": arm},
         "refs": ["catalog drinking_straw_telescoping: 5 x 100 mm collapsed, 0.5 g (estimates)",
                  "friction fit 0.3 N, click 1.0 N: estimates (no measured data)",
                  "armature: armature_for(click slope), numerical (chosen)"]}
    hook = DetentHook(name, f"{name}_slide", "ext", tab) if click else JointLog(name, f"{name}_slide", "ext")
    return asset, xml, c, [hook]


def _petal_vertices(a: float, t: float, gap: float) -> np.ndarray:
    """A triangular petal in its hinge frame: hinge along local y at x = 0, apex at x = a/2 (the hole's centre), top
    face at z = 0, thickness t; pulled back by `gap` from the diagonals (excluded pairs anyway)."""
    h = a / 2 - gap
    b = a / 2 - gap
    tri = [(0.0, -b), (0.0, b), (h, 0.0)]
    return np.asarray([(x, y, z) for x, y in tri for z in (0.0, -t)])


@register("juice_box_foil")
def build_juice_box_foil(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**BOX, **{k: v for k, v in (params or {}).items() if k != "straw_params"}}
    sp = {**STRAW, **((params or {}).get("straw_params") or {})}
    pos, quat = _pose(ctx)
    W, D, H = (float(v) for v in p["size"])
    w, a = float(p["wall"]), float(p["hole"])
    hx, hy = (float(v) for v in p["hole_xy"])
    g = f'{BOX_G} {BITS} rgba="{fv(p["rgba"])}"'
    boxes = [("bottom", (0, 0, w / 2), (W / 2, D / 2, w / 2)),
             ("front", (0, -D / 2 + w / 2, H / 2), (W / 2, w / 2, H / 2)),
             ("back", (0, D / 2 - w / 2, H / 2), (W / 2, w / 2, H / 2)),
             ("left", (-W / 2 + w / 2, 0, H / 2), (w / 2, D / 2 - w, H / 2)),
             ("right", (W / 2 - w / 2, 0, H / 2), (w / 2, D / 2 - w, H / 2))]
    zt = H - w / 2
    x0, x1 = hx - a / 2, hx + a / 2
    y0, y1 = hy - a / 2, hy + a / 2
    boxes += [("top_l", ((-W / 2 + x0) / 2, 0, zt), ((x0 + W / 2) / 2, D / 2, w / 2)),
              ("top_r", ((x1 + W / 2) / 2, 0, zt), ((W / 2 - x1) / 2, D / 2, w / 2)),
              ("top_f", (hx, (-D / 2 + y0) / 2, zt), (a / 2, (y0 + D / 2) / 2, w / 2)),
              ("top_b", (hx, (y1 + D / 2) / 2, zt), (a / 2, (D / 2 - y1) / 2, w / 2))]
    geoms = [f'<geom name="{name}_{n}" type="box" pos="{fv(c)}" size="{fv(s)}" {g} mass="0"/>' for n, c, s in boxes]
    # sleeve on the front face
    si, sw = float(p["sleeve_in"]), float(p["sleeve_wall"])
    sx = float(p["sleeve_x"])
    z0s, z1s = (float(v) for v in p["sleeve_z"])
    yc = -D / 2 - si / 2                                                    # channel centre
    gs = f'{BOX_G} {BITS} rgba="{fv(p["sleeve_rgba"])}"'
    zc, hz = (z0s + z1s) / 2, (z1s - z0s) / 2
    sl = [("sl_front", (sx, -D / 2 - si - sw / 2, zc), (si / 2 + sw, sw / 2, hz)),
          ("sl_left", (sx - si / 2 - sw / 2, yc, zc), (sw / 2, si / 2, hz)),
          ("sl_right", (sx + si / 2 + sw / 2, yc, zc), (sw / 2, si / 2, hz)),
          ("sl_bottom", (sx, yc, z0s - sw / 2), (si / 2 + sw, si / 2, sw / 2))]
    geoms += [f'<geom name="{name}_{n}" type="box" pos="{fv(c)}" size="{fv(s)}" {gs} mass="0"/>' for n, c, s in sl]
    # foil petals
    t, gap, mp = float(p["petal_t"]), float(p["petal_gap"]), float(p["petal_mass"])
    v = _petal_vertices(a, t, gap)
    assets = f'<mesh name="{name}_petal_mesh" vertex="{fv(v.ravel())}"/>'
    laws, petals, pnames = [], [], []
    edges = [((x0, hy), 0.0), ((hx, y0), math.pi / 2), ((x1, hy), math.pi), ((hx, y1), -math.pi / 2)]
    Ip = mp * (a / 2) ** 2 / 6
    for k, ((ex, ey), yaw) in enumerate(edges):
        law = petal_law(name, k, p)
        laws.append(law)
        arm = BA.armature_for(law.k_e, Ip)
        jx = BA.joint_xml(law, "hinge", (0.0, 1.0, 0.0), math.radians(float(p["open_deg"])), armature=arm)
        bq = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        bn = f"{name}_petal{k}"
        pnames.append(bn)
        petals.append(f'  <body name="{bn}" pos="{f(ex)} {f(ey)} {f(H)}" quat="{fv(bq)}">\n'
                      f'    {jx}\n'
                      f'    <inertial pos="{f(a / 6)} 0 {f(-t / 2)}" mass="{f(mp)}" diaginertia="{f(Ip)} {f(Ip)} {f(1.9 * Ip)}"/>\n'
                      f'    <geom name="{bn}_g" type="mesh" mesh="{name}_petal_mesh" {LIGHT_G} {BITS} '
                      f'rgba="{fv(p["foil_rgba"])}" mass="0"/>\n'
                      f'  </body>\n')
    m = float(p["mass"])
    I = (m * (D ** 2 + H ** 2) / 12, m * (W ** 2 + H ** 2) / 12, m * (W ** 2 + D ** 2) / 12)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(H / 2)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  '
           + "\n  ".join(geoms) + "\n" + "".join(petals) + "</body>")
    excl = "".join(f'<exclude body1="{pnames[i]}" body2="{pnames[j]}"/>' for i in range(4) for j in range(i + 1, 4))
    # object-internal: each petal and its own box (the parent filter does not apply when the box is welded in a rig)
    excl += "".join(f'<exclude body1="{name}" body2="{pn}"/>' for pn in pnames)
    arm0 = BA.armature_for(laws[0].k_e, Ip)
    c = {"entity": name, "kind": "juice_box", "mass": m, "up_axis": [0, 0, 1], "parts": [f"{name}_foil"] + list(pnames),
         "size": [W, D, H], "top_z": H, "wall": w,
         "hole": {"centre_local": [hx, hy, H], "half": a / 2, "F_puncture_N": float(p["F_puncture"])},
         "foil": {"entity": f"{name}_foil", "petals": list(pnames), "laws": [lw.as_constants() for lw in laws],
                  "armature": arm0, "thickness": t},
         "sleeve": {"centre_local": [sx, yc, zc], "top_local": [sx, yc, z1s], "bottom_local": [sx, yc, z0s],
                    "inner_half": si / 2, "axis_local": [0.0, 0.0, 1.0]},
         "refs": ["catalog juice_box_200ml: 64 x 40 x 103 mm (estimate), 0.21 kg (derived)",
                  "straw hole 7 mm: estimate between SIG's 6 / 8 mm straw holes (sig.biz XSlimBloc; V-cit)",
                  "puncture 8.83 N: US 8,464,888 B2 (V-cit)", "walls / petal thickness: stand-ins (contact resolution)",
                  "friction 0.5: estimate"]}
    hooks: list[Hook] = [BA.BreakawayHook(name, laws)]
    entities = {name: [name], f"{name}_foil": list(pnames)}
    frames = {name: name}
    wb = xml
    if p.get("straw", True):
        sname = f"{name}_straw"
        # the straw stands tip down on the sleeve's floor, its axis on the channel's centre line
        tip_local = np.array([sx - float(sp["r_out"]), yc, z0s + 0.0002])
        spos = pos + _rot(quat, tip_local)
        a_s, x_s, c_s, h_s = build_straw(sname, sp, spos, quat)
        assets += a_s
        wb = xml + "\n" + x_s
        c["straw"] = sname
        excl += f'<exclude body1="{sname}" body2="{sname}_inner"/>'   # object-internal: the nested tubes
        c_s["box"] = name
        hooks += h_s
        entities[sname] = [sname]
        entities[f"{sname}_inner"] = [f"{sname}_inner"]
        frames[sname] = sname
        consts = {name: c, sname: c_s}
    else:
        consts = {name: c}
    return ObjectParts(name=name, assets=assets, worldbody=wb, contact=excl, entities=entities, object_frames=frames,
                       constants=consts, hooks=hooks)
