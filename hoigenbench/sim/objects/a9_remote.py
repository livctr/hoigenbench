"""TV remote with a slide-off battery cover and two AA cells (ADL-023 remote_batteries). New file;
scene.py discovers it. Unique type name `a9_remote_bay`. No existing builder changes.

    - name: remote
      type: a9_remote_bay
      on_table: [0.0, 0.18]
      yaw_deg: 0
      params: {}

The remote lies FACE DOWN (its back, with the battery cover, up). Frame: origin on the table under the middle of the
case, +x toward the IR end, z up (out of the back). Four free bodies, all logged:
  * `<name>` the case: a solid electronics block (x > -0.023), a battery bay at the other end (floor, two side walls
    with a ledge and a lip each = the cover's grooves, a low end wall the cover slides out over, a low divider rib
    between the two wells);
  * `<name>_cover` the battery cover: a free 2 mm plate with a thumb ridge, riding in the grooves (0.5 mm clearance)
    against the block's face (the closed stop); it slides out toward -x and comes off (a real cover slides off), and
    goes back the same way. No latch: friction holds it (the real snap tab is not modelled; text.md says so);
  * `<name>_old_a`, `<name>_old_b` the two old AA cells lying in the wells (frame as the catalog aa_battery: origin under
    the middle lying on its side, +x = the + terminal).
Constants[<name>]: `wells` (per well: name, box lo / hi in the case frame, `plus` = the + direction along x: +1 / -1),
`cover_closed` (the cover's frame in the case frame when shut), `bay` (box), `cell` {radius, half_length, mass}.
No hooks, no springs: the terminals' springs are not modelled (the wells are 1.5 mm longer than a cell).

Numbers (labels: [V] read on the source, [V-cit] seen in a secondary source / search summary, [D] derived,
[E] estimate, [C] chosen):
  case 170 x 47 x 22 mm, 0.09 kg: the grasp catalog's tv_remote (LG AKB75675311 class) [V-cit]
  AA cell 14.5 mm x 50.5 mm, 23 g: catalog aa_battery (Energizer E91 datasheet) [V-cit]
  wells 52 mm long (cell + 1.5 mm), cells side by side 17 mm apart (a 1 mm rib between them) [E]; cells anti-parallel
    (well A + toward the IR end, well B + toward the tail), as in most two-cell remotes [E]
  cover 52 x 40.6 x 2 mm, 4 g; grooves 2.5 mm (0.5 mm clearance), lips 2 mm over the cover's edges [E]
  divider rib 5 mm high (below the cells' equator, so the cells' upper halves are free for the fingers) [C]
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv, quat_mul

PROP_CONTACT = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
                'contype="16" conaffinity="17" group="0"')
# the grooves and the cover squeeze a 4 g plate: stiff faces (a7_desk STIFF_CONTACT, as for light plates) [C]
STIFF_CONTACT = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.99 0.999 0.001" solmix="100" '
                 'contype="16" conaffinity="17" group="0"')
CASE_RGBA = "0.15 0.15 0.17 1"
COVER_RGBA = "0.22 0.22 0.25 1"
CELL_RGBA = {"old": "0.55 0.45 0.25 1", "plus": "0.85 0.85 0.85 1"}

REMOTE_DEFAULTS: dict[str, Any] = {
    "length": 0.170, "width": 0.047, "height": 0.022, "mass": 0.09,
    "bay_x": [-0.075, -0.023],     # the wells' ends (case frame)
    "floor": 0.004, "wall": 0.003, "ledge": 0.002, "lip": 0.002,
    "groove_lo": 0.019, "groove_hi": 0.0215, "cover_t": 0.002, "cover_clear": 0.0002,
    "rib_h": 0.005, "end_wall_top": 0.017,
    "cell_r": 0.00725, "cell_half": 0.02525, "cell_mass": 0.023, "well_y": 0.0085,
    "cover_mass": 0.004,
    "cradle_dy": 0.004, "cradle_h": 0.0015,    # m [C]
    "old_cells": True,
}


def _box(name, c, h, rgba, mass=None, contact=PROP_CONTACT) -> str:
    m = f' mass="{f(mass)}"' if mass is not None else ""
    return f'<geom name="{name}" type="box" pos="{fv(c)}" size="{fv(h)}" rgba="{rgba}" {contact}{m}/>'


def _yaw_q(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def _rotz(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _cell_body(name, pos, quat, d, rgba) -> str:
    """An AA cell as a CAPSULE (radius r, overall length 2 h): a lying cylinder rolls away on a flat support in MuJoCo
    3.14 (the cylinder-box contact is a general convex one with uneven points: catalog aa_battery's cylinder rolled 0.76 m
    off the table in 3 s); the capsule's contact is analytic and symmetric (catalog.d/A9.yaml aa_cell_a9)."""
    r, h = d["cell_r"], d["cell_half"]
    # opt-in (2026-12-07, remote_batteries v5): cell_condim replaces the cells' condim 4 (6 turns on
    # the rolling term of the friction triple, as grasp_object params.condim / pack_lunch_bag), so a dropped
    # cell stops rolling instead of rolling off the table at constant speed. Default (absent) unchanged.
    pc = PROP_CONTACT if d.get("cell_condim") is None else PROP_CONTACT.replace('condim="4"', f'condim="{int(d["cell_condim"])}"')
    return (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}"><freejoint name="{name}_free"/>'
            f'<geom name="{name}_cell" type="capsule" pos="0 0 {f(r)}" quat="0.70711 0 0.70711 0" size="{f(r)} {f(h - r)}" '
            f'rgba="{rgba}" {pc} mass="{f(d["cell_mass"])}"/>'
            f'<geom name="{name}_plus" type="box" pos="{f(h - 0.006)} 0 {f(2 * r - 0.0005)}" size="0.004 0.004 0.0006" '
            f'rgba="{CELL_RGBA["plus"]}" contype="0" conaffinity="0" group="1" mass="0.0001"/></body>')


@register("a9_remote_bay")
def build_a9_remote_bay(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**REMOTE_DEFAULTS, **(params or {})}
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    q0 = q0 / np.linalg.norm(q0)
    R0 = _rotz(q0)
    L, W, H = d["length"], d["width"], d["height"]
    hx, hy = L / 2, W / 2
    bx0, bx1 = d["bay_x"]
    fl, wt, lg, lp = d["floor"], d["wall"], d["ledge"], d["lip"]
    g0, g1 = d["groove_lo"], d["groove_hi"]
    yi = hy - wt                                   # the side walls' inner face
    S_ = STIFF_CONTACT
    # Opt-in `slide_friction` (2026-11-26; default None = unchanged): the sliding coefficient of the
    # cover (plate + ridge) and the groove faces (walls, ledges, lips). The 1.0 above is a contact-template default [C];
    # plastic sliding pairs measure 0.12-0.35 (laminated plastic on steel 0.35 k,
    # Marks' handbook via NASA RP-1228; polystyrene on steel 0.3-0.35; ABS on stainless 0.12-0.23 k, Yu et al. 2016;
    # no ABS-on-ABS row found). Finger contacts use the skin's own friction (priority 1), so only cover-groove changes.
    if params and params.get("slide_friction") is not None:
        S_ = STIFF_CONTACT.replace('friction="1 0.01 0.001"', f'friction="{float(params["slide_friction"]):g} 0.01 0.001"')
    # Opt-in `lip_len` (2026-12-04; default None = lips along the whole groove, unchanged): the lips
    # (the grooves' top retainers) run only over the front `lip_len` of the bay, next to the block face, so the cover is
    # held down at its front edge and comes off after sliding a little more than lip_len toward the tail and lifting, as a
    # real slide-and-lift battery cover does (its tabs leave the case's undercuts after ~5-15 mm) [C].
    lip_c, lip_h = (-hx + bx1) / 2, (bx1 + hx) / 2
    if params and params.get("lip_len") is not None:
        lip_h = float(params["lip_len"]) / 2
        lip_c = bx1 - lip_h
    parts = [  # (name, centre, half, mass share, contact)
        ("block", ((bx1 + hx) / 2, 0, H / 2), ((hx - bx1) / 2, hy, H / 2), 0.62, PROP_CONTACT),
        ("floor", ((-hx + bx1) / 2, 0, fl / 2), ((bx1 + hx) / 2, hy, fl / 2), 0.14, PROP_CONTACT),
        ("end", ((-hx + bx0) / 2, 0, (fl + d["end_wall_top"]) / 2), ((bx0 + hx) / 2, yi, (d["end_wall_top"] - fl) / 2),
         0.04, PROP_CONTACT),
        ("rib", ((bx0 + bx1) / 2, 0, fl + d["rib_h"] / 2), ((bx1 - bx0) / 2, 0.0005, d["rib_h"] / 2), 0.01, PROP_CONTACT),
    ]
    for s, sg in (("l", 1.0), ("r", -1.0)):
        parts += [
            (f"wall_{s}", ((-hx + bx1) / 2, sg * (yi + wt / 2), (fl + g1) / 2), ((bx1 + hx) / 2, wt / 2, (g1 - fl) / 2),
             0.05, S_),
            (f"ledge_{s}", ((-hx + bx1) / 2, sg * (yi - lg / 2), (g0 - 0.002 + g0) / 2), ((bx1 + hx) / 2, lg / 2, 0.001),
             0.01, S_),
            (f"lip_{s}", (lip_c, sg * (yi + wt - (wt + lp) / 2), g1 + 0.001), (lip_h, (wt + lp) / 2, 0.001),
             0.015, S_),
        ]
    # each well's cradle: two low rails along the cell 4 mm either side of its axis (the cell sits on them, 0.3 mm over
    # the floor): a cell resting on a flat floor in the free case rolled slowly about its axis (probe: 4 deg in 3 s)
    cr_y, cr_h = d["cradle_dy"], d["cradle_h"]
    for wn, sg in (("a", 1.0), ("b", -1.0)):
        for kk, dy in (("i", -cr_y), ("o", cr_y)):
            parts.append((f"cradle_{wn}{kk}", ((bx0 + bx1) / 2, sg * (d["well_y"] + dy), fl + cr_h / 2),
                          ((bx1 - bx0) / 2 - 0.004, 0.0005, cr_h / 2), 0.002, PROP_CONTACT))
    tot = sum(p[3] for p in parts)
    geoms = [_box(f"{name}_{nm}", c, h, CASE_RGBA, mass=d["mass"] * m / tot, contact=ct) for nm, c, h, m, ct in parts]
    case_xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}"><freejoint name="{name}_free"/>' + "".join(geoms)
                + "</body>")
    # the cover (free), closed against the block's face
    ct_ = d["cover_t"]
    chx = (bx1 - bx0) / 2 + 0.002                 # covers the wells and 4 mm of the end wall
    chy = yi - d["cover_clear"]
    cc_local = np.array([bx1 - chx - 0.0002, 0.0, g0 + 0.00025])        # the cover's frame origin: its bottom-face centre
    cover_geoms = [_box(f"{name}_cover_plate", (0, 0, ct_ / 2), (chx, chy, ct_ / 2), COVER_RGBA,
                        mass=d["cover_mass"] * 0.85, contact=S_),
                   _box(f"{name}_cover_ridge", (-chx + 0.008, 0, ct_ + 0.0004), (0.002, 0.008, 0.0004), COVER_RGBA,
                        mass=d["cover_mass"] * 0.15, contact=S_)]
    pc = p0 + R0 @ cc_local
    cover_xml = (f'<body name="{name}_cover" pos="{fv(pc)}" quat="{fv(q0)}"><freejoint name="{name}_cover_free"/>'
                 + "".join(cover_geoms) + "</body>")
    # the wells and the old cells
    wy, r = d["well_y"], d["cell_r"]
    z_c = fl + d["cradle_h"] + float(np.sqrt(r * r - d["cradle_dy"] ** 2))   # the cell's axis height on its cradle
    wells = []
    cells_xml = ""
    xc = (bx0 + bx1) / 2
    for k, (wn, sg, plus) in enumerate((("A", 1.0, 1.0), ("B", -1.0, -1.0))):
        lo = [bx0, min(sg * 0.0005, sg * yi), fl]
        hi = [bx1, max(sg * 0.0005, sg * yi), g0]
        wells.append({"name": wn, "lo": [float(v) for v in lo], "hi": [float(v) for v in hi], "plus": plus,
                      "centre": [xc, sg * wy, z_c]})
        if d["old_cells"]:
            ploc = np.array([xc, sg * wy, z_c - r])           # cell frame origin under its middle
            qc = quat_mul(q0, _yaw_q(0.0 if plus > 0 else np.pi))
            cells_xml += _cell_body(f"{name}_old_{wn.lower()}", p0 + R0 @ ploc, qc, d, CELL_RGBA["old"])
    const = {
        "kind": "a9_remote_bay", "entity": name, "mass": float(d["mass"]),
        "aabb": [[-hx, -hy, 0.0], [hx, hy, g1 + 0.002]],
        "radius": float(hy), "height": float(H), "up_axis": [0, 0, 1],
        "wells": wells,
        "bay": {"lo": [bx0, -yi, fl], "hi": [bx1, yi, g1]},
        "cover_closed": {"pos": [float(v) for v in cc_local], "quat": [1.0, 0.0, 0.0, 0.0],
                         "half": [float(chx), float(chy), float(ct_ / 2)]},
        "cell": {"radius": r, "half_length": d["cell_half"], "mass": d["cell_mass"],
                 "frame": "origin under the middle lying on its side, +x = the + terminal"},
        "old_cells": [f"{name}_old_a", f"{name}_old_b"] if d["old_cells"] else [],
        "params": dict(d),
        "refs": ["grasp catalog tv_remote (LG AKB75675311 class) [V-cit]",
                 "grasp catalog aa_battery (Energizer E91) [V-cit]",
                 "bay / cover / groove sizes: estimates (a9_remote.py docstring)"],
    }
    cell_const = {"kind": "free", "aabb": [[-d["cell_half"], -r, 0.0], [d["cell_half"], r, 2 * r]],
                  "mass": d["cell_mass"], "radius": r, "height": 2 * d["cell_half"], "up_axis": [0, 0, 1]}
    cover_const = {"kind": "free", "aabb": [[-chx, -chy, 0.0], [chx, chy, ct_]], "mass": d["cover_mass"],
                   "radius": float(chy), "height": float(ct_), "up_axis": [0, 0, 1]}
    frames = {name: name, f"{name}_cover": f"{name}_cover"}
    ents = {name: [name], f"{name}_cover": [f"{name}_cover"]}
    consts = {name: const, f"{name}_cover": cover_const}
    for c in const["old_cells"]:
        frames[c] = c
        ents[c] = [c]
        consts[c] = dict(cell_const)
    return ObjectParts(name=name, worldbody=case_xml + cover_xml + cells_xml, entities=ents, object_frames=frames,
                       constants=consts)
