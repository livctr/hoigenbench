"""Curtain panels on a rod (2026-11-16; tasks close_curtains ADL-100, close_shower_curtain ADL-040).

`a38_curtain_panel`: one drapery panel hung from rings that slide along a rod.
- **Cloth.** The task-side cloth wrapper `a32_cloth` (base cloth_graded: edge-equality flex on the body's standard
  solver, gamma 1/s vertex damping set at bind), a W x L sheet at `areal_density`, grid `coarse`, refined to `fine`
  around the pinch zone near the top of the leading edge (where the hand takes it: the top-of-lead-edge
  pull). fine 1.5 cm, not 0.75 cm: on a hanging sheet the 0.75 cm zone's vertices chatter at
  0.1-0.2 m/s with the panel otherwise still, while a 1.5 cm zone is still (v60 0.001 m/s) and the two-pad pinch still
  holds it (curtain rigs; this explains an earlier "0.20 m/s after release").
- **Rings.** `rings` rings at equal spacing along the top hem, each a light body (10 g, estimate) on a PASSIVE slide
  joint along the rod axis (world x) with `ring_frictionloss` (N; the ring-rod drag: estimate 0.5 N;
  no measurement found) and `ring_damping`. Each ring holds its top-hem vertex by an
  object-internal `<connect>` (the ring's clip sewn to the hem; the same object, like cloth_graded's own flex edge
  equality). The joint range runs from the rod's end bracket to the rod's centre (the centre bracket of a two-panel rod
  / the other panel's lead ring), so the lead ring stops at `centre_x`. Ring geoms do not collide (contype 0).
- **Start.** Pushed open: the hem bunched to `open_width` in accordion pleats of equal hem length (amplitude from the
  hem length between rings), the panel hanging straight down from the hem (an analytic start: the task's
  episode.init_settle_s settles it once).
Params: side "left" (fixed edge at the left, closes toward +x) | "right"; width 0.75, length 1.60, areal_density 0.20,
  coarse 0.05, fine 0.015, refine_radius 0.08, rings 8, open_width 0.30, ring_frictionloss 0.5, ring_damping 0.05,
  hem_drop 0.02 (top hem below the rod axis), pinch_drop 0.25 (refine centre below the rod axis), pinch_inset 0.04 (from
  the lead edge), centre_x 0.0, gamma 1.0, ring_mass 0.01, rod_end_margin 0.05.
`pos` = (bunched panel centre x, rod y, rod z).
Constants: the cloth's (a32_cloth / cloth_graded: faces, vertex_mass, landmarks c00.. hems) plus landmarks lead (the
  leading-edge column, top to bottom), header (top hem), hem (bottom hem); ring_entities [<name>_rings]; curtain
  {side, sign, x_outer, x_lead0, centre_x, rod_z, rod_y, ring_bodies, ring_vertices, ...}.

`a38_window_rod`: the wall with the window (a rigid slab; the window is a visual pane and a constant polygon, no
  hole), the rod (body `<name>`, a visual cylinder: the cloth hangs from the rings, not on the rod) and top-level
  constants window {polygon_xz, wall_y, centre_x} and rod {entity <name>, z, y, x_range}; the wall is `<name>_wall`. Params: wall_y 0.55 (wall face), wall_x
  [-1.5, 1.5], wall_h 2.6, wall_t 0.10, window [x0, x1, z0, z1], rod_x [x0, x1], rod_y, rod_z, rod_r 0.01.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register

FURN = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1"'
PANEL_DEFAULTS: dict[str, Any] = {
    "side": "left", "width": 0.75, "length": 1.60, "areal_density": 0.20, "coarse": 0.05, "fine": 0.015,
    "refine_radius": 0.08, "rings": 8, "open_width": 0.30, "ring_frictionloss": 0.5, "ring_damping": 0.05,
    "hem_drop": 0.02, "pinch_drop": 0.25, "pinch_inset": 0.04, "centre_x": 0.0, "gamma": 1.0, "ring_mass": 0.01,
    "rod_end_margin": 0.05, "rgba": [0.62, 0.66, 0.78, 1.0],
}


def _f(x: float) -> str:
    return f"{x:.5f}"


def panel_material(name: str, params: dict, pos) -> dict:
    """The panel's flat mesh: material u (0 at the fixed edge .. W at the leading edge) and v (down from the top hem) of
    every vertex, in the builder's vertex order (pure: also used by tasks' fakes)."""
    from .a32_cloth import build_a32_cloth
    p = {**PANEL_DEFAULTS, **(params or {})}
    W, L = float(p["width"]), float(p["length"])
    x_c, y_rod = float(pos[0]), float(pos[1])
    cprm = {"size": [W, L], "areal_density": p["areal_density"], "coarse": p["coarse"], "fine": p["fine"],
            "radius": p["refine_radius"], "gamma": p["gamma"], "rgba": p["rgba"],
            "refine": [{"point": [W / 2 - float(p["pinch_inset"]), L / 2 - (float(p["pinch_drop"]) - float(p["hem_drop"]))]}]}
    flat = build_a32_cloth(name, dict(cprm), BuildContext(pos=np.array([x_c, y_rod, 1.0])))
    Pf = np.array([[float(x) for x in mo.group(2).split()] for mo in
                   re.finditer(rf'<body name="{re.escape(name)}_(\d+)" pos="([^"]*)">', flat.worldbody)])
    return {"u": Pf[:, 0] - x_c + W / 2, "v": L / 2 - (Pf[:, 1] - y_rod), "cprm": cprm, "p": p}


def panel_vertices(params: dict, pos, u, v, lead_x: float | None = None) -> np.ndarray:
    """World vertices of the panel hung from its rings with the leading edge at `lead_x` (default: the start, bunched to
    open_width), the hem in accordion pleats of equal hem length between rings, the cloth straight down from the hem.
    Pure geometry (the builder's start state; tasks' fakes use it for scripted key shapes)."""
    p = {**PANEL_DEFAULTS, **(params or {})}
    W, R = float(p["width"]), int(p["rings"])
    sgn = 1.0 if p["side"] == "left" else -1.0
    x_c, y_rod, z_rod = (float(x) for x in pos)
    ow = float(p["open_width"])
    x_outer = x_c - sgn * ow / 2
    span = ow if lead_x is None else max(abs(float(lead_x) - x_outer), 1e-3)
    seg = W / (R - 1)
    pitch = min(span / (R - 1), seg)
    amp = 0.5 * float(np.sqrt(max(seg ** 2 - pitch ** 2, 0.0)))
    k = np.asarray(u) / seg
    tri = 2 * np.abs(k - np.floor(k) - 0.5)
    hem_z = z_rod - float(p["hem_drop"])
    return np.c_[x_outer + sgn * k * pitch, y_rod + amp * (1 - tri) * np.where(np.floor(k) % 2 == 0, 1, -1),
                 hem_z - np.asarray(v)]


@register("a38_curtain_panel")
def build_curtain_panel(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    from .a32_cloth import build_a32_cloth
    p = {**PANEL_DEFAULTS, **(params or {})}
    W, L, R = float(p["width"]), float(p["length"]), int(p["rings"])
    sgn = 1.0 if p["side"] == "left" else -1.0
    if p["side"] not in ("left", "right"):
        raise ValueError("a38_curtain_panel side must be left or right")
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    x_c, y_rod, z_rod = float(pos[0]), float(pos[1]), float(pos[2])
    ow = float(p["open_width"])
    x_outer = x_c - sgn * ow / 2
    hem_z = z_rod - float(p["hem_drop"])
    mat = panel_material(name, p, pos)
    u, v, cprm = mat["u"], mat["v"], mat["cprm"]
    seg = W / (R - 1)
    X = panel_vertices(p, pos, u, v)
    fctx = BuildContext(table_top_z=ctx.table_top_z, pos=np.array([x_c, y_rod, 1.0]))
    cprm.update(initial="vertices", vertices=X.tolist())
    parts = build_a32_cloth(name, dict(cprm), fctx)
    top = np.where(np.abs(v) < 1e-6)[0]
    ring_v = [int(top[np.argmin(np.abs(u[top] - r * seg))]) for r in range(R)]
    x_lo = min(x_outer - sgn * float(p["rod_end_margin"]), float(p["centre_x"]))
    x_hi = max(x_outer - sgn * float(p["rod_end_margin"]), float(p["centre_x"]))
    rings, conn, ring_bodies = "", "", []
    wb = parts.worldbody
    # Ring orientation (R8 2026-11-22): the scene compiles angle="radian", so euler="0 90 0" turns each ring 90 RAD about
    # y, not 90 deg (no-contact visual rings: contype 0, slide-only bodies). OPT-IN fix `ring_zaxis: true` (zaxis="1 0 0",
    # as e2_shower). Default = the old form: the fix alone moves close_curtains' verified L3 run 90.05 -> 83.83 (the
    # settled curtain differs by ~1e-7 m and the cloth run diverges).
    ring_or = 'zaxis="1 0 0"' if bool(p.get("ring_zaxis", False)) else 'euler="0 90 0"'
    for r in range(R):
        x0 = float(X[ring_v[r], 0])
        bn = f"{name}_ring{r}"
        ring_bodies.append(bn)
        rings += (f'<body name="{bn}" pos="{_f(x0)} {_f(X[ring_v[r], 1])} {_f(hem_z)}"><site name="{bn}_s" size="0.002"/>'
                  f'<joint name="{bn}" type="slide" axis="1 0 0" frictionloss="{float(p["ring_frictionloss"]):g}" '
                  f'damping="{float(p["ring_damping"]):g}" range="{_f(x_lo - x0)} {_f(x_hi - x0)}"/>'
                  f'<geom name="{bn}_g" type="cylinder" size="0.018 0.003" {ring_or} mass="{float(p["ring_mass"]):g}" '
                  f'contype="0" conaffinity="0" rgba="0.7 0.6 0.4 1"/></body>')
        conn += (f'<connect name="{bn}_clip" site1="{bn}_s" site2="{name}_v{r}" solref="0.004 1" '
                 f'solimp="0.99 0.999 0.001"/>')
        vb = f'{name}_{ring_v[r]}'
        wb, n = re.subn(rf'(<body name="{re.escape(vb)}" pos="[^"]*">)',
                        lambda mo, r=r: mo.group(1) + f'<site name="{name}_v{r}" size="0.002"/>', wb)
        if n != 1:
            raise RuntimeError(f"a38_curtain_panel: vertex body {vb} not found once")
    parts.worldbody = wb + rings
    parts.equality = parts.equality + conn
    parts.entities[f"{name}_rings"] = ring_bodies
    C = parts.constants[name]
    lm = C["landmarks"]
    lm["lead"] = [int(i) for i in lm["hem_x1"]]
    lm["header"] = [int(i) for i in lm["hem_y1"]]
    lm["hem"] = [int(i) for i in lm["hem_y0"]]
    C["ring_entities"] = [f"{name}_rings"]
    C["curtain"] = {"side": p["side"], "sign": sgn, "x_outer": x_outer, "x_lead0": float(X[ring_v[-1], 0]),
                    "centre_x": float(p["centre_x"]), "rod_z": z_rod, "rod_y": y_rod, "hem_z": hem_z,
                    "ring_bodies": ring_bodies, "ring_vertices": ring_v, "rings": R, "open_width": ow,
                    "ring_frictionloss": float(p["ring_frictionloss"]), "ring_damping": float(p["ring_damping"]),
                    "ring_mass": float(p["ring_mass"]), "pinch_drop": float(p["pinch_drop"]),
                    "pinch_inset": float(p["pinch_inset"]), "builder": "a38_curtain_panel",
                    "sources": "ring drag 0.5 N/ring estimate; ring mass 10 g estimate; "
                               "calibrated on an offline pull rig"}
    return parts


WR_DEFAULTS: dict[str, Any] = {
    "wall_y": 0.55, "wall_x": [-1.5, 1.5], "wall_h": 2.6, "wall_t": 0.10, "window": [-0.45, 0.45, 0.90, 2.03],
    "rod_x": [-0.80, 0.80], "rod_y": 0.45, "rod_z": 2.15, "rod_r": 0.01, "centre_x": 0.0,
}


@register("a38_window_rod")
def build_window_rod(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**WR_DEFAULTS, **(params or {})}
    wy, (wx0, wx1), H, t = float(p["wall_y"]), (float(x) for x in p["wall_x"]), float(p["wall_h"]), float(p["wall_t"])
    x0, x1, z0, z1 = (float(x) for x in p["window"])
    rx0, rx1 = (float(x) for x in p["rod_x"])
    ry, rz, rr = float(p["rod_y"]), float(p["rod_z"]), float(p["rod_r"])
    xml = (f'<body name="{name}_wall" pos="{_f((wx0 + wx1) / 2)} {_f(wy + t / 2)} {_f(H / 2)}">'
           f'<geom name="{name}_wall_slab" type="box" size="{_f((wx1 - wx0) / 2)} {_f(t / 2)} {_f(H / 2)}" {FURN} '
           'rgba="0.86 0.84 0.80 1"/></body>'
           f'<body name="{name}_window" pos="{_f((x0 + x1) / 2)} {_f(wy - 0.002)} {_f((z0 + z1) / 2)}">'
           f'<geom name="{name}_pane" type="box" size="{_f((x1 - x0) / 2)} 0.001 {_f((z1 - z0) / 2)}" contype="0" '
           'conaffinity="0" rgba="0.55 0.70 0.85 1"/></body>'
           f'<body name="{name}" pos="0 0 0"><geom name="{name}_g" type="cylinder" '
           f'fromto="{_f(rx0)} {_f(ry)} {_f(rz)} {_f(rx1)} {_f(ry)} {_f(rz)}" size="{_f(rr)}" contype="0" conaffinity="0" '
           'rgba="0.35 0.30 0.25 1"/></body>')
    const = {"_top": {"window": {"polygon_xz": [[x0, z0], [x1, z0], [x1, z1], [x0, z1]], "wall_y": wy,
                                 "centre_x": float(p["centre_x"])},
                      "rod": {"entity": name, "z": rz, "y": ry, "x_range": [rx0, rx1], "radius": rr,
                              "collides": False}}}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name], f"{name}_wall": [f"{name}_wall"]},
                       constants=const)
