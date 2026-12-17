"""`dining_chair`: a free-standing wooden dining chair that slides on the floor on felt pads
(ADL-046 "Push in a dining chair").

    - name: chair
      type: dining_chair
      pos: [0.0, -0.47, 0.0]         # floor point under the seat's centre
      yaw_deg: 10                    # the chair's front points along +y rotated by yaw
      params: {}

One free body (no joint but its free joint): a seat, four legs ending in felt pads, two back posts and a top rail.
Nothing acts on it but contacts and gravity. The pads' own sliding friction governs their contacts through MuJoCo's
geom priority (priority 1 on the pads only: the floor has 0, so a pad-floor contact takes the pad's mu; MuJoCo's
default max rule would take the floor's 1.0). Explicit pad-floor pairs were tried first and the classified audit
rejects them (a pair coupling an object to the world).

Frame (logged object `<name>`): origin on the floor under the seat's centre, x to the chair's right, y toward its front
(where a sitter's knees go), z up. Constants: seat height, depth, width, front edge (local), back rail (local box),
mass, pad friction, feet (local points), `front_axis` [0, 1, 0].
Entities: `<name>` (the whole chair).

Numbers [V] read, [V-cit] secondary, [E] estimate:
* seat 0.46 m high, 0.44 x 0.44 m; overall height 0.97 m (a tall-backed dining chair; dining chairs are ~0.85-1.05 m
  tall, seats 0.43-0.48 m (anthropometric guidance for 0.74-0.76 m tables: Panero & Zelnik 1979, not opened) [U/E]
* mass 5.5 kg (wooden dining chairs ~4.5-7 kg) [E]
* felt pads mu 0.30 on a finished wood floor (felt glides are sold for low sliding friction; no measured value found;
  0.2-0.35 assumed) [E]

Rig (chair rig): a purely horizontal push on the top rail tips the
chair forward before it slides (tipping ~13 N < sliding 16 N for this 5.5 kg chair); pressing down 30 N while pushing
slides it at ~20-25 N; a push at one end of the rail turns it strongly. People press down on the rail and steer with
their grip; the physics, not the rubric, asks for it.
"""
from __future__ import annotations

import numpy as np

from ._a6kit import WOOD, box, f, fv
from .base import BuildContext, ObjectParts, register

CHAIR = {"seat_height": 0.46, "seat_depth": 0.44, "seat_width": 0.44, "seat_thickness": 0.03, "leg": 0.035,
         "height": 0.97, "post": 0.035, "rail_height": 0.08, "rail_depth": 0.025, "back_rake": 0.03,
         "mass": 5.5, "pad_mu": 0.30, "pad_h": 0.006}
CHAIR_CONTACT = ('condim="3" friction="0.5 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" contype="16" '
                 'conaffinity="17" group="0"')
PAD_CONTACT = ('condim="3" friction="{mu} 0.005 0.0001" priority="1" solref="0.004 1" solimp="0.95 0.99 0.001" '
               'contype="16" conaffinity="17" group="0"')


@register("dining_chair")
def build_dining_chair(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**CHAIR, **(params or {})}
    p = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float).copy()
    q = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    zs, sd, sw, st, lg = d["seat_height"], d["seat_depth"], d["seat_width"], d["seat_thickness"], d["leg"]
    H, ps, rh, rd, rake, ph = d["height"], d["post"], d["rail_height"], d["rail_depth"], d["back_rake"], d["pad_h"]
    m = d["mass"]
    lh = (zs - st - ph) / 2                                   # leg half-height (above the pads)
    # (not "<name>_seat": scene.py gives every geom named *_seat the seated body's soft-tissue pairs)
    geoms = [box(f"{name}_seatboard", (0, 0, zs - st / 2), (sw / 2, sd / 2, st / 2), CHAIR_CONTACT, WOOD, 0.30 * m)]
    pads, feet = [], []
    for k, (sx, sy) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)]):
        cx, cy = sx * (sw / 2 - lg / 2), sy * (sd / 2 - lg / 2)
        geoms.append(box(f"{name}_leg{k}", (cx, cy, ph + lh), (lg / 2, lg / 2, lh), CHAIR_CONTACT, WOOD, 0.07 * m))
        geoms.append(box(f"{name}_pad{k}", (cx, cy, ph / 2), (lg / 2, lg / 2, ph / 2),
                         PAD_CONTACT.format(mu=f(d["pad_mu"])), "0.55 0.55 0.55 1", 0.002))
        pads.append(f"{name}_pad{k}")
        feet.append([float(cx), float(cy), 0.0])
    # back: two posts from the seat up (raked back by `rake` at the top) and a top rail
    zb0, zb1 = zs, H - rh
    for k, sx in enumerate((-1, 1)):
        cx = sx * (sw / 2 - ps / 2)
        geoms.append(f'<geom name="{name}_post{k}" type="box" pos="{fv([cx, -sd / 2 + ps / 2 - rake / 2, (zb0 + zb1) / 2])}" '
                     f'size="{fv([ps / 2, ps / 2, (zb1 - zb0) / 2])}" rgba="{WOOD}" {CHAIR_CONTACT} mass="{f(0.06 * m)}"/>')
    rail_c = np.array([0.0, -sd / 2 + rd / 2 - rake, H - rh / 2])
    geoms.append(box(f"{name}_rail", rail_c, (sw / 2, rd / 2, rh / 2), CHAIR_CONTACT, WOOD, 0.14 * m))
    body = (f'<body name="{name}" pos="{fv(p)}" quat="{fv(q)}"><freejoint name="{name}_free"/>' + "".join(geoms)
            + "</body>")
    const = {"entity": name, "kind": "dining_chair", "seat_height": zs, "seat_depth": sd, "seat_width": sw,
             "height": H, "mass": m, "pad_mu": d["pad_mu"], "front_axis": [0, 1, 0], "up_axis": [0, 0, 1],
             "seat_front_local": [0.0, sd / 2, zs], "seat_corners_front_local": [[-sw / 2, sd / 2, zs], [sw / 2, sd / 2, zs]],
             "rail_local": {"centre": [float(x) for x in rail_c], "half": [sw / 2, rd / 2, rh / 2]},
             "feet_local": feet, "aabb": [[-sw / 2, -sd / 2 - rake, 0.0], [sw / 2, sd / 2, H]],
             "refs": ["estimate", "panero_zelnik_1979_U"]}
    return ObjectParts(name=name, worldbody=body, entities={name: [name]},
                       object_frames={name: name}, constants={name: const})
