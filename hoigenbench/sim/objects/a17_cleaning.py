"""Cleaning props (kitchen / cleaning). New file;
scene.py discovers it. Unique type names (prefix a17_). No existing builder changes.

`a17_wall_mirror` (ADL-063 "Clean the bathroom mirror", tasks/clean_mirror)
    - {name: mirror, type: a17_wall_mirror, on_table: [-0.03, 0.22], params: {}}
  A STATIC framed mirror standing at the back of the work surface (a wall mirror above a vanity counter, brought to the
  seated person's reach: the task's adaptation). `pos` / `on_table` = the point on the support top under the middle
  of the glass, ON the face plane. The face is the plane y = pos.y, facing -y (toward the person).
  * Parts (one entity `<name>`, furniture contact bits contype 1 / conaffinity 1): a backer board behind the face
    (`backer` m thick), the glass (`glass_w` x `glass_h`, its bottom `glass_z0` above the support top) and a frame
    (`frame` m wide) flush with the glass, so a pad slides from the glass onto the frame without a step.
  * Numbers [E = estimate, C = chosen, V = read at the source]:
      glass 0.36 x 0.28 m [C: the part of a bathroom mirror a seated person reaches with a pad, tasks/clean_mirror
      feasibility.md; small framed bathroom mirrors are sold from ~0.30 x 0.40 m upward, E]; bottom 0.10 m above the
      counter [E: a 4 in backsplash under the mirror]; frame 0.02 m [E]; backer 0.02 m [E].
      Friction 0.4 (glass; the pad's 0.4 then governs pad-glass under MuJoCo's max rule) [E: dry textile on glass,
      kinetic coefficients ~0.3-0.5 in textile-friction tests; no microfibre-on-glass value found].
  * Constants: kind "mirror", entity, face_y, normal [0, -1, 0] (world, out of the glass), glass {x: [lo, hi],
    z: [lo, hi]} (world), centre (world, on the face), frame, backer.

`a17_cloth_pad` (ADL-063): a folded microfibre cleaning cloth as a RIGID pad (a design choice: "rigid folded pad"; cloth
  is not simulated in this task). A free box `size` = [a, b, t]: the folded cloth's two sides and its thickness.
  * Frame: the pad's centre; local z = the thin axis (normal to its two big faces), local x along side a, y along b.
  * `stand: true` stands it on its a-edge (local x vertical, the faces facing world +-x), as a folded cloth stored on
    edge against a cabinet wall; `stand: false` lays it flat (faces up / down). `pos` = the point on the support
    surface under its centre (z = the surface height). `yaw_deg` turns it about the vertical.
  * Numbers [E]: a 0.30 x 0.30 m cloth folded in quarters = 0.15 x 0.15 m, 4 layers of ~2 mm = 8 mm; mass 0.027 kg =
    0.09 m2 x 300 g/m2 (household microfibre cloths are sold at ~200-400 gsm) [E]; friction 0.4 [E, as the glass].
  * Contact: props bits (contype 16 / conaffinity 17), condim 4, solref 0.004 1, solimp 0.95 0.99 0.001 (props).
  * Constants: kind "cloth_pad", entity, mass, size, normal_local [0, 0, 1], up_axis (the local axis that is up at
    rest), refs.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv

FURN_GLASS = 'condim="3" friction="0.4 0.005 0.0001" contype="1" conaffinity="1" group="0"'
PAD = ('condim="4" friction="0.4 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" contype="16" '
       'conaffinity="17" group="0"')

MIRROR: dict[str, Any] = {"glass_w": 0.36, "glass_h": 0.28, "glass_z0": 0.10, "frame": 0.02, "backer": 0.02,
                          "glass_t": 0.004, "rgba_glass": (0.78, 0.86, 0.92, 1.0), "rgba_frame": (0.25, 0.22, 0.20, 1.0)}
PADP: dict[str, Any] = {"size": (0.15, 0.15, 0.008), "mass": 0.027, "stand": True, "rgba": (0.20, 0.45, 0.85, 1.0)}


def _pose(ctx):
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    return pos, quat


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


@register("a17_wall_mirror")
def build_wall_mirror(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**MIRROR, **(params or {})}
    pos, _ = _pose(ctx)
    W, H, z0, fr, bk, gt = (float(p[k]) for k in ("glass_w", "glass_h", "glass_z0", "frame", "backer", "glass_t"))
    x0, y0, zs = float(pos[0]), float(pos[1]), float(pos[2])
    zg0, zg1 = zs + z0, zs + z0 + H
    xg0, xg1 = x0 - W / 2, x0 + W / 2
    gg = f'{FURN_GLASS} rgba="{fv(p["rgba_glass"])}"'
    gf = f'{FURN_GLASS} rgba="{fv(p["rgba_frame"])}"'
    top = zg1 + fr
    geoms = [
        # backer board behind the glass and frame: from the support top to the frame's top
        f'<geom name="{name}_backer" type="box" pos="{f(x0)} {f(y0 + gt + bk / 2)} {f((zs + top) / 2)}" '
        f'size="{f(W / 2 + fr)} {f(bk / 2)} {f((top - zs) / 2)}" {gf}/>',
        # the glass: its front face is the plane y = y0
        f'<geom name="{name}_glass" type="box" pos="{f(x0)} {f(y0 + gt / 2)} {f((zg0 + zg1) / 2)}" '
        f'size="{f(W / 2)} {f(gt / 2)} {f(H / 2)}" {gg}/>',
        # the frame, flush with the glass: top, bottom (down to the support: the backsplash), left, right
        f'<geom name="{name}_frame_top" type="box" pos="{f(x0)} {f(y0 + gt / 2)} {f(zg1 + fr / 2)}" '
        f'size="{f(W / 2 + fr)} {f(gt / 2)} {f(fr / 2)}" {gf}/>',
        f'<geom name="{name}_frame_bottom" type="box" pos="{f(x0)} {f(y0 + gt / 2)} {f((zs + 0.002 + zg0) / 2)}" '
        f'size="{f(W / 2 + fr)} {f(gt / 2)} {f((zg0 - zs - 0.002) / 2)}" {gf}/>',
        f'<geom name="{name}_frame_left" type="box" pos="{f(xg0 - fr / 2)} {f(y0 + gt / 2)} {f((zg0 + zg1) / 2)}" '
        f'size="{f(fr / 2)} {f(gt / 2)} {f(H / 2)}" {gf}/>',
        f'<geom name="{name}_frame_right" type="box" pos="{f(xg1 + fr / 2)} {f(y0 + gt / 2)} {f((zg0 + zg1) / 2)}" '
        f'size="{f(fr / 2)} {f(gt / 2)} {f(H / 2)}" {gf}/>',
    ]
    xml = f'<body name="{name}" pos="0 0 0">\n  ' + "\n  ".join(geoms) + "\n</body>"
    c = {"entity": name, "kind": "mirror", "face_y": y0, "normal": [0.0, -1.0, 0.0],
         "glass": {"x": [xg0, xg1], "z": [zg0, zg1]}, "centre": [x0, y0, 0.5 * (zg0 + zg1)],
         "frame": fr, "backer": bk, "friction": 0.4,
         "refs": ["glass 0.36 x 0.28 m: chosen (seated reach, tasks/clean_mirror/source/feasibility.md)",
                  "glass bottom 0.10 m above the counter: estimate (4 in backsplash)",
                  "friction 0.4: estimate (dry textile on glass ~0.3-0.5)"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, constants={name: c})


@register("a17_cloth_pad")
def build_cloth_pad(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**PADP, **(params or {})}
    pos, quat = _pose(ctx)
    a, b, t = (float(v) for v in p["size"])
    stand = bool(p["stand"])
    if stand:   # local z (thin axis) -> world x, local x -> world -z: rotation about +y by 90 deg, then the yaw
        q_local = np.array([math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])
        cz = a / 2 + 0.0005
        up = [-1.0, 0.0, 0.0]
    else:
        q_local = np.array([1.0, 0.0, 0.0, 0.0])
        cz = t / 2 + 0.0005
        up = [0.0, 0.0, 1.0]
    qw = _qmul(quat, q_local)
    c_pos = pos + np.array([0.0, 0.0, cz])
    m = float(p["mass"])
    I = (m * (b ** 2 + t ** 2) / 12, m * (a ** 2 + t ** 2) / 12, m * (a ** 2 + b ** 2) / 12)
    xml = (f'<body name="{name}" pos="{fv(c_pos)}" quat="{fv(qw)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 0" mass="{f(m)}" diaginertia="{fv(I)}"/>\n'
           f'  <geom name="{name}_g" type="box" size="{f(a / 2)} {f(b / 2)} {f(t / 2)}" {PAD} rgba="{fv(p["rgba"])}"/>\n'
           f'</body>')
    c = {"entity": name, "kind": "cloth_pad", "mass": m, "size": [a, b, t], "normal_local": [0.0, 0.0, 1.0],
         "up_axis": up, "stand": stand, "friction": 0.4,
         "refs": ["0.30 x 0.30 m microfibre cloth folded in quarters, 8 mm: estimate",
                  "0.027 kg = 0.09 m2 x 300 g/m2 (retail 200-400 gsm): estimate", "friction 0.4: estimate"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: c})
