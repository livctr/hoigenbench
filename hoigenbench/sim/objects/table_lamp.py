"""`table_lamp`, `drum_shade` and `bulb_box`: a small table lamp with an E26 socket and a harp, its drum lampshade, and
an opened bulb carton (ADL-083 "Change the bulb in a table lamp", task tasks/lamp_bulb).

STATUS: the scene builds and rests; the E26 THREAD IS NOT MODELLED YET (tasks/lamp_bulb is `pending_physics`). The
bulbs (catalog light_bulb_a19, built by grasp_object) stand in the socket's bore and in the carton on gravity alone:
a bulb lifted out of the socket comes out without unscrewing. The planned thread (source/feasibility.md of the task)
is the bottle's kinematic thread (bottle.ThreadHook: follower hinge + slide coupled by the pitch, a weld while engaged,
a catch window) specialised to a male screw base in a female socket, one per bulb, logging
extra/<bulb>_thread_{engaged, angle, h} as the bottle logs extra/<cap>_thread_*. The rubric is written against those
signals.

Contact bits as remote.py / grasp_object.py (contype 16 / conaffinity 17: the body, the table, furniture, other props).
Every collider is visible.

table_lamp (one free body; frame: centre of the base's bottom, z up; the harp's wires in the x-z plane, so the bulb is
open to the front (-y) and the back)
  * base: a 150 mm disc, 24 mm thick; column: a 20 mm tube up to the socket (estimates for a small accent lamp ~0.4 m
    tall);
  * socket: an E26 lamp holder, 35 mm across (keyless sockets are ~35-40 mm, estimate), its bore 28 mm across (the
    A19's E26 shell is 26.6 mm: catalog light_bulb_a19, ansi_a19) and 24 mm deep, rim 0.22 m above the table (chosen:
    the bulb's globe at ~0.95-1.05 m in the seated scene, under the shoulder; a common accent lamp); a bulb seated in it
    stands with its base 22 mm deep (the seat);
  * harp: two 6 mm wires 140 mm apart rising from the socket's base to a top bar at 0.33 m, a 15 mm washer and an 8 mm
    finial stud 20 mm tall on top (the shade's spider sits on the washer around the stud; the finial nut that would
    hold it is omitted: text.md adaptation);
  * mass 1.6 kg (estimate: small table lamps weigh ~1-2 kg, most of it in the base), centre of mass in the base.
drum_shade (free body; frame: centre of the bottom rim, z up): the catalog's lamp_shade (250 mm bottom, 220 mm top,
  200 mm tall, 0.3 kg: estimates) as 24 fabric panels 2 mm thick, and a top spider: a hub ring (6 capsules around an
  11 mm hole) on three spokes to the top rim. The hub rests on the harp's washer with the stud through its hole.
bulb_box (free body; frame: centre of its bottom, z up): an opened A19 carton, 64 x 64 mm (A19 retail boxes ~2.5 in
  square, estimate), its walls cut down to 60 mm (the top flaps folded away) so the bulb's globe stands out of it;
  1.5 mm board, 20 g (estimate).

Opt-ins (2026-12-03, task lamp_bulb v2; defaults build the scene above byte-identically):
  * table_lamp `harp: false`: a harp-free accent lamp (no harp, washer or stud), for a clip-on shade (clip-on shades fit
    "lamps without a harp", Lamps Plus clip-on shade listings; Westinghouse 7021900 clip-on adapter). harp.top_local is
    then the clip's rest point: where a clip fitter's ring (CLIP_DEFAULTS) rests on the globe of an A19 bulb seated in the
    socket (catalog light_bulb_a19: globe centre 80 mm over the base contact, radius 30.2 mm); stud_top_local = the same.
  * drum_shade `fitter: "clip"`: the top spider is a bulb clip instead of a hub ring for a stud: a 12-capsule ring
    (radius clip_r, tube clip_tube_r) `clip_drop` below the top rim on three spokes; it rests on the bulb's globe (the
    clip's spring grip on the glass is not modelled: the ring rests by the shade's weight, self-centred by the dome).
    hub.centre_local = the ring's underside centre (the point table_lamp's top_local predicts).

Constants: table_lamp {kind "table_lamp", socket {axis_local, rim_local, seat_local (where a seated bulb's base
contact sits), bore_radius, depth}, harp {top_local, stud_top_local, washer_radius}, base_radius, mass, aabb};
drum_shade {kind "lamp_shade", height, r_bottom, r_top, hub {centre_local (the hub's underside centre), hole_radius},
mass, aabb}; bulb_box {kind "bulb_box", inner (half sizes), wall_height, aabb}.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv, ring_of_boxes

PROP = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" contype="16" '
        'conaffinity="17" group="0"')

LAMP_DEFAULTS: dict[str, Any] = {
    "base_radius": 0.075, "base_thick": 0.024, "column_radius": 0.010,
    "socket_rim_z": 0.22, "socket_outer_r": 0.0175, "bore_r": 0.0140, "bore_depth": 0.024, "seat_depth": 0.022,
    "harp_half_width": 0.070, "harp_top_z": 0.33, "wire_r": 0.003, "washer_r": 0.0075, "stud_r": 0.004,
    "stud_len": 0.020, "mass": 1.6,
    "rgba": (0.85, 0.83, 0.78, 1.0), "rgba_metal": (0.70, 0.66, 0.55, 1.0),
}
SHADE_DEFAULTS: dict[str, Any] = {"r_bottom": 0.125, "r_top": 0.110, "height": 0.20, "panels": 24, "wall": 0.002,
                                  "hub_hole_r": 0.0055, "hub_tube_r": 0.0025, "spoke_r": 0.002, "mass": 0.3,
                                  "rgba": (0.95, 0.92, 0.82, 0.85)}
CLIP_DEFAULTS: dict[str, Any] = {"clip_r": 0.020, "clip_tube_r": 0.002, "clip_n": 12, "clip_drop": 0.015}
A19_GLOBE = (0.080, 0.0302)    # catalog light_bulb_a19: globe centre above the base contact, globe radius (m)


def clip_rest_dz(globe=A19_GLOBE, clip_r=CLIP_DEFAULTS["clip_r"], tube_r=CLIP_DEFAULTS["clip_tube_r"],
                 n=CLIP_DEFAULTS["clip_n"]) -> float:
    """Height of a clip ring's underside centre above a bulb's base contact when the ring rests on the globe: each
    capsule touches the sphere at its midpoint (radius clip_r cos(pi / n))."""
    gz, gr = float(globe[0]), float(globe[1])
    rm = float(clip_r) * math.cos(math.pi / int(n))
    return gz + math.sqrt((gr + float(tube_r)) ** 2 - rm ** 2) - float(tube_r)


BOX_DEFAULTS: dict[str, Any] = {"inner": 0.064, "wall_h": 0.060, "board": 0.0015, "mass": 0.02,
                                "rgba": (0.85, 0.75, 0.55, 1.0)}


def _pose(ctx):
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, dtype=float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, dtype=float)
    return pos, quat


def lamp_dims(params):
    p = {**LAMP_DEFAULTS, **(params or {})}
    d = {k: (float(v) if not isinstance(v, (tuple, list)) else v) for k, v in p.items()}
    d["socket_bottom_z"] = d["socket_rim_z"] - d["bore_depth"] - 0.012
    d["seat_z"] = d["socket_rim_z"] - d["seat_depth"]
    return d


@register("table_lamp")
def build_table_lamp(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    params = dict(params or {})
    thread_parts = params.pop("thread_parts", None)        # scene names of the bulbs that can screw into the socket
    thread_engaged = params.pop("thread_engaged", None)    # the one seated at the start
    harp = bool(params.pop("harp", True))                   # opt-in False: harp-free lamp for a clip-on shade
    clip = {**CLIP_DEFAULTS, **dict(params.pop("clip", None) or {})}
    d = lamp_dims(params)
    pos, quat = _pose(ctx)
    A = f'{PROP} rgba="{fv(d["rgba"])}"'
    M = f'{PROP} rgba="{fv(d["rgba_metal"])}"'
    bt, sb, rim = d["base_thick"], d["socket_bottom_z"], d["socket_rim_z"]
    g = [f'<geom name="{name}_base" type="cylinder" size="{f(d["base_radius"])} {f(bt / 2)}" pos="0 0 {f(bt / 2)}" '
         f'{A} mass="{f(0.85 * d["mass"])}"/>',
         f'<geom name="{name}_column" type="capsule" fromto="0 0 {f(bt)} 0 0 {f(sb)}" size="{f(d["column_radius"])}" '
         f'{A} mass="{f(0.08 * d["mass"])}"/>',
         # socket: a floor plate under the seat, the bore wall (12 boxes), the shell below the bore
         f'<geom name="{name}_socket_shell" type="cylinder" size="{f(d["socket_outer_r"])} {f((d["seat_z"] - sb) / 2)}" '
         f'pos="0 0 {f((d["seat_z"] + sb) / 2)}" {M} mass="{f(0.03 * d["mass"])}"/>']
    g += ring_of_boxes(f"{name}_bore", (d["bore_r"], d["seat_z"] - 0.002), (d["bore_r"], rim),
                       d["socket_outer_r"] - d["bore_r"], 12, M + ' mass="0"')
    # harp: two wires from the socket's base out and up, a top bar, the washer and the stud
    hw, ht, wr = d["harp_half_width"], d["harp_top_z"], d["wire_r"]
    for k, sx in (enumerate((-1, 1)) if harp else ()):
        g.append(f'<geom name="{name}_harp_arm{k}" type="capsule" fromto="0 0 {f(sb)} {f(sx * hw)} 0 {f(sb)}" '
                 f'size="{f(wr)}" {M} mass="0"/>')
        g.append(f'<geom name="{name}_harp_wire{k}" type="capsule" fromto="{f(sx * hw)} 0 {f(sb)} {f(sx * 0.6 * hw)} 0 '
                 f'{f(ht - 0.02)}" size="{f(wr)}" {M} mass="0"/>')
        g.append(f'<geom name="{name}_harp_top{k}" type="capsule" fromto="{f(sx * 0.6 * hw)} 0 {f(ht - 0.02)} 0 0 '
                 f'{f(ht - 0.004)}" size="{f(wr)}" {M} mass="0"/>')
    if harp:
        g.append(f'<geom name="{name}_washer" type="cylinder" size="{f(d["washer_r"])} 0.002" pos="0 0 {f(ht - 0.002)}" '
                 f'{M} mass="0"/>')
        g.append(f'<geom name="{name}_stud" type="cylinder" size="{f(d["stud_r"])} {f(d["stud_len"] / 2)}" '
                 f'pos="0 0 {f(ht + d["stud_len"] / 2)}" {M} mass="0"/>')
    m = d["mass"]
    R = d["base_radius"]
    I = (m * (3 * R ** 2 + 0.3 ** 2) / 12, m * (3 * R ** 2 + 0.3 ** 2) / 12, m * R ** 2 / 2)
    tp = None
    if thread_parts:
        # the E26 thread (the generic thread, hoigenbench/sim/objects/thread.py, preset E26): a follower in the
        # lamp body at the seat; a thread-start ledge 2.75 turns above it (the free bulb's base rests there, as in the
        # thread's bulb rig); the ledge, the bore wall and the socket shell are off while a bulb is engaged (toggle_geoms)
        from . import thread as T
        pre = T.THREADS["E26"]
        h0 = pre["pitch"] * pre["turns"]
        g += T.ledge_ring_geoms(f"{name}_ledge", 0.0118, d["bore_r"] + 0.0001, d["seat_z"] + h0, attr=M + ' mass="0"')
        tp = T.build(T.ThreadSpec(name=f"{name}_socket", base=name, base_entity=name, parts=list(thread_parts),
                                  seat_pos=(0.0, 0.0, d["seat_z"]), preset="E26", engaged=thread_engaged,
                                  toggle_geoms=[f"{name}_ledge", f"{name}_bore", f"{name}_socket_shell"]))
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(0.03)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  ' + "\n  ".join(g)
           + ("\n  " + tp.follower_xml if tp is not None else "") + "\n</body>")
    if harp:
        top_z, stud_top_z = ht, round(ht + d["stud_len"], 6)
    else:     # the clip's rest point on a seated A19 globe stands in for the washer / stud top
        top_z = stud_top_z = round(d["seat_z"] + clip_rest_dz(A19_GLOBE, clip["clip_r"], clip["clip_tube_r"],
                                                              clip["clip_n"]), 6)
    const = {name: {"entity": name, "kind": "table_lamp", "up_axis": [0, 0, 1], "mass": m,
                    "base_radius": R, "radius": R, "height": round(ht + d["stud_len"], 6) if harp else round(rim, 6),
                    "socket": {"axis_local": [0.0, 0.0, 1.0], "rim_local": [0.0, 0.0, rim],
                               "seat_local": [0.0, 0.0, round(d["seat_z"], 6)], "bore_radius": d["bore_r"],
                               "depth": d["bore_depth"], "outer_radius": d["socket_outer_r"]},
                    "harp": {"top_local": [0.0, 0.0, top_z], "stud_top_local": [0.0, 0.0, stud_top_z],
                             "washer_radius": d["washer_r"], "stud_radius": d["stud_r"], "half_width": hw,
                             **({} if harp else {"present": False, "clip_rest": True})},
                    "thread": tp.info if tp is not None else None,
                    "aabb": [[-R, -R, 0.0], [R, R, round(ht + d["stud_len"], 6) if harp else round(rim, 6)]],
                    "parts": [name]}}
    if tp is None:
        return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                           constants=const)
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name}, constants=const,
                       equality=tp.equality_xml, hooks=list(tp.hooks), init_qpos=dict(tp.init_qpos))


@register("drum_shade")
def build_drum_shade(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**SHADE_DEFAULTS, **(params or {})}
    pos, quat = _pose(ctx)
    rb, rt, H, n, t = float(p["r_bottom"]), float(p["r_top"]), float(p["height"]), int(p["panels"]), float(p["wall"])
    A = f'{PROP} rgba="{fv(p["rgba"])}"'
    W = f'{PROP} rgba="0.70 0.66 0.55 1"'
    g = ring_of_boxes(f"{name}_panel", (rb, 0.0), (rt, H), t, n, A + ' mass="0"')
    clip = p.get("fitter", "spider") == "clip"    # opt-in: a bulb clip instead of the stud's hub ring
    if clip:
        cd = {**CLIP_DEFAULTS, **{k: p[k] for k in CLIP_DEFAULTS if k in p}}
        hr, tr, nh = float(cd["clip_r"]), float(cd["clip_tube_r"]), int(cd["clip_n"])
        zt, zr = H - float(cd["clip_drop"]), H - 0.003
    else:
        hr, tr, nh = float(p["hub_hole_r"]) + float(p["hub_tube_r"]), float(p["hub_tube_r"]), 6
        zt = zr = H - tr
    for k in range(nh):
        a0, a1 = 2 * math.pi * k / nh, 2 * math.pi * (k + 1) / nh
        g.append(f'<geom name="{name}_hub{k}" type="capsule" fromto="{fv((hr * math.cos(a0), hr * math.sin(a0), zt))} '
                 f'{fv((hr * math.cos(a1), hr * math.sin(a1), zt))}" size="{f(tr)}" {W} mass="0"/>')
    for k in range(3):
        a = 2 * math.pi * k / 3 + math.pi / 6
        g.append(f'<geom name="{name}_spoke{k}" type="capsule" fromto="{fv((hr * math.cos(a), hr * math.sin(a), zt))} '
                 f'{fv(((rt - 0.003) * math.cos(a), (rt - 0.003) * math.sin(a), zr))}" size="{f(p["spoke_r"])}" {W} '
                 f'mass="0"/>')
    m = float(p["mass"])
    rm = 0.5 * (rb + rt)
    I = (m * (rm ** 2 / 2 + H ** 2 / 12), m * (rm ** 2 / 2 + H ** 2 / 12), m * rm ** 2)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(0.55 * H)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  ' + "\n  ".join(g) + "\n</body>")
    const = {name: {"entity": name, "kind": "lamp_shade", "up_axis": [0, 0, 1], "height": H, "r_bottom": rb,
                    "r_top": rt, "radius": rb, "mass": m,
                    "hub": {"centre_local": [0.0, 0.0, round(zt - tr, 6) if clip else round(H - 2 * tr, 6)],
                            "hole_radius": (hr - tr) if clip else float(p["hub_hole_r"]),
                            **({"fitter": "clip", "clip_r": hr, "clip_tube_r": tr} if clip else {})},
                    "aabb": [[-rb - t, -rb - t, 0.0], [rb + t, rb + t, H]], "parts": [name]}}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name}, constants=const)


@register("bulb_box")
def build_bulb_box(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**BOX_DEFAULTS, **(params or {})}
    pos, quat = _pose(ctx)
    a, h, b = float(p["inner"]) / 2, float(p["wall_h"]), float(p["board"])
    A = f'{PROP} rgba="{fv(p["rgba"])}"'
    g = [f'<geom name="{name}_bottom" type="box" size="{f(a + b)} {f(a + b)} {f(b / 2)}" pos="0 0 {f(b / 2)}" {A} '
         f'mass="0"/>']
    for k, (cx, cy, sx, sy) in enumerate([(a + b / 2, 0, b / 2, a + b), (-a - b / 2, 0, b / 2, a + b),
                                          (0, a + b / 2, a, b / 2), (0, -a - b / 2, a, b / 2)]):
        g.append(f'<geom name="{name}_wall{k}" type="box" size="{f(sx)} {f(sy)} {f(h / 2)}" '
                 f'pos="{f(cx)} {f(cy)} {f(h / 2)}" {A} mass="0"/>')
    m = float(p["mass"])
    I = (m * (4 * a * a + h * h) / 12, m * (4 * a * a + h * h) / 12, m * 8 * a * a / 12)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(0.35 * h)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  ' + "\n  ".join(g) + "\n</body>")
    const = {name: {"entity": name, "kind": "bulb_box", "up_axis": [0, 0, 1], "inner": [a, a, h], "wall_height": h,
                    "floor_z": b, "mass": m, "aabb": [[-a - b, -a - b, 0.0], [a + b, a + b, h]], "parts": [name]}}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name}, constants=const)
