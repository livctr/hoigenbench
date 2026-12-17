"""Kitchen props (kitchen / cleaning). New file; scene.py discovers it. Unique type names
(prefix a17_). No existing builder changes.

`a17_scraps` (ADL-055 "Scrape leftovers into the trash", tasks/scrape_scraps)
    - {name: scraps, type: a17_scraps, pos: [0.0, 0.22, 0.764], params: {offsets: [[0.03, 0.01], ...]}}
  Food scraps as a few RIGID lumps (the triage's stand-in: "scraps as a few frictional rigid lumps"). One free body per
  lump, each a logged object `<name>_<k>` with its own entity (so the rubric can tell which tool or hand moved which
  lump). `pos` = the centre of the group on its support surface (z = the surface height); `offsets` = each lump's
  (dx, dy) from it; lump k is yawed by `yaws[k]` deg.
  * Lump: a box `size` = 22 x 16 x 12 mm, mass 4 g [E: a bite-sized piece of cooked potato or vegetable, ~4 cm3 at
    ~1.05 g/cm3]. A lump, not a sphere, so that it does not roll off a tilted plate by itself (spheres
    roll away) and a lump, not a cube under a tilted tool, so that it slides along a plate when pushed.
  * Contact: props bits (contype 16 / conaffinity 17), condim 4, friction 0.5 [E: moist food on glazed / enamel ware;
    MuJoCo's max rule makes it 1.0 against a friction-1 surface], solref 0.004 1, solimp 0.95 0.99
    0.001 (props). Light-part check: F (1 - d) / d x tc^2 / m = 2 N x 0.0101 x 1.6e-5 / 0.004 = 0.08 mm at a
    2 N fork push (budget 0.3 mm) [D].
  * Constants: kind "scraps", entity (the group's name; NOT a log entity since 2026-11-29: contacts are logged per piece),
    pieces [names] (= parts), n, size, mass, friction, refs. Each piece's own
    constants: kind "scrap", entity, mass, size, group.

`a17_zone` (ADL-055 "set the plate by the sink")
    - {name: sink_mat, type: a17_zone, on_table: [-0.30, 0.22], params: {size: [0.32, 0.30], label: "by the sink"}}
  A visual-only rectangle on the support top (contype 0 / conaffinity 0: nothing collides with it): a drying mat that
  marks a region. `pos` = its centre on the surface. Constants: kind "zone", label, centre (world), size [x, y],
  yaw_deg.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv

LUMP = ('condim="4" friction="0.5 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" contype="16" '
        'conaffinity="17" group="0"')
SCRAPS: dict[str, Any] = {"size": (0.022, 0.016, 0.012), "mass": 0.004, "offsets": [[0.0, 0.0]], "yaws": None,
                          "rgba": (0.85, 0.65, 0.30, 1.0)}
ZONE: dict[str, Any] = {"size": (0.32, 0.30), "label": "zone", "rgba": (0.55, 0.70, 0.60, 0.55)}


def _pose(ctx):
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    return pos, quat


@register("a17_scraps")
def build_scraps(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**SCRAPS, **(params or {})}
    pos, _ = _pose(ctx)
    sx, sy, sz = (float(v) for v in p["size"])
    offs = [list(map(float, o)) for o in p["offsets"]]
    yaws = p["yaws"] or [0.0] * len(offs)
    m = float(p["mass"])
    I = (m * (sy ** 2 + sz ** 2) / 12, m * (sx ** 2 + sz ** 2) / 12, m * (sx ** 2 + sy ** 2) / 12)
    names, xml, entities, frames, const = [], [], {}, {}, {}
    for k, (o, yw) in enumerate(zip(offs, yaws)):
        nm = f"{name}_{k}"
        a = math.radians(float(yw)) / 2
        c = pos + np.array([o[0], o[1], sz / 2 + 0.0005])
        xml.append(f'<body name="{nm}" pos="{fv(c)}" quat="{fv([math.cos(a), 0, 0, math.sin(a)])}">'
                   f'<freejoint name="{nm}_free"/><inertial pos="0 0 0" mass="{f(m)}" diaginertia="{fv(I)}"/>'
                   f'<geom name="{nm}_g" type="box" size="{f(sx / 2)} {f(sy / 2)} {f(sz / 2)}" {LUMP} '
                   f'rgba="{fv(p["rgba"])}"/></body>')
        names.append(nm)
        entities[nm] = [nm]
        frames[nm] = nm
        const[nm] = {"entity": nm, "kind": "scrap", "mass": m, "size": [sx, sy, sz], "group": name,
                     "up_axis": [0, 0, 1], "refs": ["estimate"]}
    # (2026-11-29): NO group entity. scene._entity_map maps a body to the LAST entity that lists it, so a
    # group entity `<name>` = all lumps re-labelled every lump's contacts as `<name>` and the per-piece entities never
    # appeared in a contact (the rubric's per-piece tests saw nothing). The group is reached through `parts`
    # (taskkit obj_entities(ctx, name) -> the pieces); `entity` stays the group's name but is not a log entity.
    const[name] = {"entity": name, "kind": "scraps", "pieces": names, "parts": list(names), "n": len(names),
                   "size": [sx, sy, sz],
                   "mass": m, "friction": 0.5,
                   "refs": ["lump 22 x 16 x 12 mm, 4 g: estimate (bite-sized cooked vegetable)",
                            "friction 0.5: estimate (moist food on enamel; 1.0 under the max rule)"]}
    return ObjectParts(name=name, worldbody="\n".join(xml), entities=entities, object_frames=frames, constants=const)


@register("a17_zone")
def build_zone(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**ZONE, **(params or {})}
    pos, quat = _pose(ctx)
    sx, sy = (float(v) for v in p["size"])
    yaw = 2 * math.atan2(float(quat[3]), float(quat[0]))
    xml = (f'<geom name="{name}_decal" type="box" size="{f(sx / 2)} {f(sy / 2)} 0.0003" pos="{fv(pos + [0, 0, 0.0003])}" '
           f'quat="{fv(quat)}" contype="0" conaffinity="0" group="1" rgba="{fv(p["rgba"])}"/>')
    c = {"kind": "zone", "label": str(p["label"]), "centre": [float(v) for v in pos], "size": [sx, sy],
         "yaw_deg": math.degrees(yaw), "refs": ["chosen: a marked region (visual only)"]}
    return ObjectParts(name=name, worldbody=xml, constants={name: c})
