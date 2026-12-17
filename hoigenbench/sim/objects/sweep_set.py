"""Sweeping set (ADL-065 "Sweep the kitchen floor"): an upright broom, a long-handled (lobby)
dustpan, a kitchen trash bin, two walls of a corner, and a patch of dry debris on the floor.

    - {name: broom, type: upright_broom, pos: [0.50, -0.45, 0.0], params: {lean_deg: 8, lean_toward: [1, 0]}}
    - {name: dustpan, type: lobby_dustpan, pos: [-0.50, -0.45, 0.0], params: {lean_deg: 8, lean_toward: [-1, 0]}}
    - {name: bin, type: trash_bin, pos: [-0.42, 0.30, 0.0], params: {}}
    - {name: walls, type: corner_walls, pos: [0.0, 0.0, 0.0], params: {x_left: -0.60, x_right: 0.60}}
    - {name: debris, type: debris_patch, pos: [0.0, 0.15, 0.0], params: {n: 30}}

Everything moves only by contact forces and gravity. The broom and the dustpan are free rigid bodies; `pos` is the
point on the floor under their foot (the broom head's / the pan's bottom centre); `lean_deg` tilts them about that
point toward `lean_toward` (a floor direction) so that their handle rests on a wall.

* upright_broom (logged object `<name>`: frame at the head's bottom centre, z up the handle; entity `<name>`):
  a 1.35 m broom: a 24 mm handle and a 0.28 x 0.06 m head whose bristle block is RIGID (the bristles' bending is
  not modelled on MuJoCo 3.14: a stand-in, the block's lower edge sweeps), 0.6 kg (catalog broom_upright: estimates).
* lobby_dustpan (logged `<name>`: frame at the pan's bottom centre, z up the handle; entity `<name>`): a pan 0.30 m
  wide x 0.22 m deep with a 2 mm front lip and 0.08 m back / side walls, a 0.92 m upright handle; 0.55 kg; it stands by itself on its pan. A lobby
  ("upright") dustpan's pan rests on the floor while one hand holds its handle, so nobody has to crouch [E: product
  class; ~33-36 in tall].
* trash_bin (static; entity `<name>`): an open-top 0.30 x 0.30 x 0.45 m kitchen bin [E].
* corner_walls (static; entity `<name>`): two wall panels at x_left and x_right (the corner's sides).
* debris_patch (particles `<name>_pNN`, entity `<name>`, log["particles"]): n dry pieces (8 x 8 x 5 mm boxes,
  0.25 g; lentil / dry-cereal size [E]) scattered uniformly (fixed seed) over a `size` patch on the floor; frictional
  (mu 0.5, condim 3) so they slide and stop like crumbs, unlike drink_water's frictionless water. Constants: n,
  piece size, the patch.
"""
from __future__ import annotations

import math

import numpy as np

from ._a6kit import DARK, MOUNT_CONTACT, PROP_CONTACT, STEEL, WHITE, WOOD, box, f, fv
from .base import BuildContext, ObjectParts, register

BROOM = {"length": 1.35, "handle_r": 0.012, "head_w": 0.28, "head_d": 0.06, "head_h": 0.12, "mass": 0.6,
         "head_mass_frac": 0.5, "lean_deg": 8.0, "lean_toward": [1.0, 0.0], "head_yaw_deg": 90.0}
PAN = {"width": 0.30, "depth": 0.22, "wall_h": 0.08, "lip": 0.002, "handle_len": 0.92, "handle_r": 0.011,
       "mass": 0.55, "lean_deg": 0.0, "lean_toward": [-1.0, 0.0], "yaw_deg": 0.0,
       "lip_bevel": 0.0, "lip_edge": 0.0005,      # opt-in: a feathered lip strip, lip_bevel m deep
       "lip_ext": 0.0}                             # opt-in: the lip strip runs lip_ext m past the plate front
BIN = {"width": 0.30, "depth": 0.30, "height": 0.45, "wall": 0.006, "floor_stiff": False}
DEBRIS = {"n": 30, "piece": [0.008, 0.008, 0.005], "mass": 0.00025, "size": [0.50, 0.40], "seed": 65, "mu": 0.5}
TOOL_CONTACT = PROP_CONTACT
PAN_CONTACT = ('condim="3" friction="0.6 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" contype="16" '
               'conaffinity="19" group="0"')        # the pan also meets the debris (contype 2)
BRISTLE_CONTACT = ('condim="3" friction="0.8 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" contype="16" '
                   'conaffinity="19" group="0"')
DEBRIS_ATTRS = ('condim="3" friction="{mu} 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" contype="2" '
                'conaffinity="3" group="0"')


def _lean_quat(lean_deg, toward, yaw_deg=0.0):
    """Quaternion: yaw about z, then tilt by lean_deg about the floor axis perpendicular to `toward`."""
    t = np.array([toward[0], toward[1], 0.0], float)
    t /= max(np.linalg.norm(t), 1e-9)
    ax = np.cross([0, 0, 1.0], t)                        # tilting about ax moves +z toward t
    a = math.radians(lean_deg) / 2
    q_tilt = np.array([math.cos(a), *(math.sin(a) * ax)])
    y = math.radians(yaw_deg) / 2
    q_yaw = np.array([math.cos(y), 0, 0, math.sin(y)])
    w1, x1, y1, z1 = q_tilt
    w2, x2, y2, z2 = q_yaw
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _pos(ctx):
    return np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float).copy()


@register("upright_broom")
def build_upright_broom(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**BROOM, **(params or {})}
    p = _pos(ctx)
    q = _lean_quat(d["lean_deg"], d["lean_toward"], d["head_yaw_deg"])
    L, hr, hw, hd, hh = d["length"], d["handle_r"], d["head_w"], d["head_d"], d["head_h"]
    mh = d["mass"] * d["head_mass_frac"]
    g = [box(f"{name}_head", (0, 0, hh / 2), (hw / 2, hd / 2, hh / 2), BRISTLE_CONTACT, DARK, mh),
         f'<geom name="{name}_handle" type="cylinder" fromto="0 0 {f(hh)} 0 0 {f(L)}" size="{f(hr)}" rgba="{WOOD}" '
         f'{TOOL_CONTACT} mass="{f(d["mass"] - mh)}"/>']
    xml = f'<body name="{name}" pos="{fv(p)}" quat="{fv(q)}"><freejoint name="{name}_free"/>' + "".join(g) + "</body>"
    const = {"entity": name, "kind": "broom", "length": L, "handle_radius": hr, "handle_z": [hh, L],
             "head": {"width": hw, "depth": hd, "height": hh}, "mass": d["mass"], "up_axis": [0, 0, 1],
             "aabb": [[-hw / 2, -hd / 2, 0.0], [hw / 2, hd / 2, L]], "radius": hr, "height": L,
             "refs": ["catalog broom_upright (estimates)", "rigid bristle block: stand-in"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: const})


@register("lobby_dustpan")
def build_lobby_dustpan(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**PAN, **(params or {})}
    p = _pos(ctx)
    q = _lean_quat(d["lean_deg"], d["lean_toward"], d["yaw_deg"])
    W, D, wh, hl, hr, m = d["width"], d["depth"], d["wall_h"], d["handle_len"], d["handle_r"], d["mass"]
    t = 0.003
    # pan frame: origin at the pan's bottom centre; the open front (lip) toward -y, the back wall at +y
    g = [box(f"{name}_pan", (0, 0, t / 2), (W / 2, D / 2, t / 2), PAN_CONTACT, STEEL, 0.30 * m),
         box(f"{name}_back", (0, D / 2 - t / 2, wh / 2), (W / 2, t / 2, wh / 2), PAN_CONTACT, STEEL, 0.15 * m),
         box(f"{name}_side_l", (-W / 2 + t / 2, 0, wh / 4), (t / 2, D / 2, wh / 4), PAN_CONTACT, STEEL, 0.05 * m),
         box(f"{name}_side_r", (W / 2 - t / 2, 0, wh / 4), (t / 2, D / 2, wh / 4), PAN_CONTACT, STEEL, 0.05 * m),
         f'<geom name="{name}_handle" type="cylinder" fromto="0 {f(D / 2 - 0.02)} {f(wh)} 0 {f(D / 2 - 0.02)} '
         f'{f(hl)}" size="{f(hr)}" rgba="{STEEL}" {PAN_CONTACT} mass="{f(0.45 * m)}"/>']
    y_in = -D / 2
    Lb, e = float(d.get("lip_bevel") or 0.0), float(d["lip_edge"])
    Lx = float(d.get("lip_ext") or 0.0) if Lb > 0 else 0.0
    if Lb > 0:
        # 2026-11-25, opt-in: the front Lb of the floor plate becomes a flat strip (a box primitive,
        # e thick) from the floor at the mouth up to the plate's top, as a lobby pan's rubber / feathered lip [product
        # class; e and Lb chosen, no source]. Its lower front edge is tangent to the floor (z >= 0); the footprint, the
        # mass and the walls are unchanged. A piece counts as inside only when wholly on the pan (6 mm past the edge).
        # 2026-12-03, opt-in lip_ext: the same strip starts Lx in front of the plate (a flexible rubber lip
        # lying flush on the floor past the pan's front edge, as the OXO Good Grips Upright Sweep Set's dustpan [product; Lx chosen]).
        # Lx = 0 gives the v2 strip exactly.
        La = Lb + Lx
        al = math.atan2(t - e, La)
        ny, nz = -math.sin(al), math.cos(al)
        g[0] = box(f"{name}_pan", (0, Lb / 2, t / 2), (W / 2, (D - Lb) / 2, t / 2), PAN_CONTACT, STEEL, 0.30 * m - 0.01)
        g.insert(1, f'<geom name="{name}_lip" type="box" pos="0 {f(-D / 2 - Lx + La / 2 - e / 2 * ny)} {f((e + t) / 2 - e / 2 * nz)}" '
                    f'quat="{math.cos(al / 2):.7f} {math.sin(al / 2):.7f} 0 0" size="{f(W / 2 - t)} {f(La / math.cos(al) / 2)} '
                    f'{f(e / 2)}" rgba="{DARK}" {PAN_CONTACT} mass="0.01"/>')
        y_in = -D / 2 + 0.006
    xml = f'<body name="{name}" pos="{fv(p)}" quat="{fv(q)}"><freejoint name="{name}_free"/>' + "".join(g) + "</body>"
    const = {"entity": name, "kind": "dustpan", "pan": {"width": W, "depth": D, "wall_h": wh,
                                                        "open_side": [0, -1, 0]},
             "interior": {"lo": [-W / 2 + t, y_in, 0.0], "hi": [W / 2 - t, D / 2 - t, wh]},
             "handle_top_local": [0.0, D / 2 - 0.02, hl], "mass": m, "up_axis": [0, 0, 1],
             "aabb": [[-W / 2, -D / 2 - Lx, 0.0], [W / 2, D / 2, hl]], "refs": ["estimate: lobby dustpan class"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: const})


@register("trash_bin")
def build_trash_bin(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**BIN, **(params or {})}
    p = _pos(ctx)
    W, D, H, t = d["width"], d["depth"], d["height"], d["wall"]
    # Opt-in floor_stiff (2026-11-24): small parts dropped in at ~3 m/s move more than their own
    # thickness per step and passed through the floor's soft default contact (time constant 0.02 s). With floor_stiff the
    # SAME box (size, place, colour, collision bits) gets the dustpan's stiff contact, so a part stops on its top face.
    # No geometry is added or resized (a hidden slab below the base was tried and is rightly an audit violation).
    fl = box(f"{name}_floor", (0, 0, t / 2), (W / 2, D / 2, t / 2),
             MOUNT_CONTACT + (' solref="0.004 1" solimp="0.95 0.99 0.001"' if d.get("floor_stiff") else ""), DARK)
    g = [fl,
         box(f"{name}_n", (0, -D / 2 + t / 2, H / 2), (W / 2, t / 2, H / 2), MOUNT_CONTACT, DARK),
         box(f"{name}_f", (0, D / 2 - t / 2, H / 2), (W / 2, t / 2, H / 2), MOUNT_CONTACT, DARK),
         box(f"{name}_l", (-W / 2 + t / 2, 0, H / 2), (t / 2, D / 2 - t, H / 2), MOUNT_CONTACT, DARK),
         box(f"{name}_r", (W / 2 - t / 2, 0, H / 2), (t / 2, D / 2 - t, H / 2), MOUNT_CONTACT, DARK)]
    xml = f'<body name="{name}" pos="{fv(p)}">' + "".join(g) + "</body>"
    const = {"entity": name, "kind": "trash_bin", "interior_world": {"lo": [float(p[0] - W / 2 + t), float(p[1] - D / 2 + t),
                                                                            float(p[2] + t)],
                                                                     "hi": [float(p[0] + W / 2 - t), float(p[1] + D / 2 - t),
                                                                            float(p[2] + H)]},
             "rim_z": float(p[2] + H)}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, constants={"_top": {name: const}})


@register("corner_walls")
def build_corner_walls(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {"x_left": -0.60, "x_right": 0.60, "y0": -1.2, "y1": 0.6, "height": 2.4, "thickness": 0.10, **(params or {})}
    p = _pos(ctx)
    T = d["thickness"]
    yc, yh = (d["y0"] + d["y1"]) / 2, (d["y1"] - d["y0"]) / 2
    g = [box(f"{name}_left", (d["x_left"] - T / 2, yc, d["height"] / 2), (T / 2, yh, d["height"] / 2), MOUNT_CONTACT,
             WHITE),
         box(f"{name}_right", (d["x_right"] + T / 2, yc, d["height"] / 2), (T / 2, yh, d["height"] / 2), MOUNT_CONTACT,
             WHITE)]
    xml = f'<body name="{name}" pos="{fv(p)}">' + "".join(g) + "</body>"
    const = {"entity": name, "kind": "walls", "x_left": float(p[0] + d["x_left"]), "x_right": float(p[0] + d["x_right"])}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, constants={"_top": {name: const}})


@register("debris_patch")
def build_debris_patch(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**DEBRIS, **(params or {})}
    p = _pos(ctx)
    rng = np.random.default_rng(int(d["seed"]))
    n = int(d["n"])
    sx, sy = d["size"]
    hx, hy, hz = (np.asarray(d["piece"], float) / 2)
    pts = np.c_[rng.uniform(-sx / 2, sx / 2, n), rng.uniform(-sy / 2, sy / 2, n), np.full(n, hz + 0.0005)] + p
    yaws = rng.uniform(0, math.pi, n)
    names = [f"{name}_p{i:02d}" for i in range(n)]
    attrs = DEBRIS_ATTRS.format(mu=f(d["mu"]))
    out = []
    for nm, x, yw in zip(names, pts, yaws):
        q = [math.cos(yw / 2), 0, 0, math.sin(yw / 2)]
        out.append(f'<body name="{nm}" pos="{fv(x)}" quat="{fv(q)}"><freejoint name="{nm}"/>'
                   f'<geom name="{nm}" type="box" size="{fv([hx, hy, hz])}" {attrs} rgba="0.55 0.40 0.20 1" '
                   f'mass="{f(d["mass"])}"/></body>')
    const = {"entity": name, "n": n, "piece": list(d["piece"]), "mass": d["mass"], "mu": d["mu"],
             "patch": {"centre": [float(x) for x in p], "size": [sx, sy]}, "refs": ["estimate"]}
    return ObjectParts(name=name, worldbody="\n".join(out), entities={name: names}, particles=names,
                       unlogged_self_contacts=names, constants={"_top": {"debris": const}})
