"""`book_hutch`: an open tabletop bookcase / desk hutch standing on the table.

Used by tasks/shelve_book (ADL-072: a book slid upright into a gap between upright books) and meant for
tasks/dust_bookshelf (ADL-066: the boards dusted around the items on them). New file; scene.py discovers it (builder
discovery). No existing builder changes.

    - name: hutch
      type: book_hutch
      on_table: [-0.10, 0.15]       # the middle of the hutch's FRONT edge, on the table top
      yaw_deg: 0
      params: {width: 0.50, depth: 0.24, tiers: [0.27], bookends: [[-0.172, -0.160], [0.043, 0.055]]}

Frame (as K's fixtures and lidded_box): origin on the table top under the middle of the hutch's front edge, x to the
subject's right, y into the hutch (away from the subject), z up.

Parts (ONE static body, furniture-like: no joint, MOUNT contact bits; it collides with the body and every prop):
  * BOARDS: a bottom board lying on the table and one board above each tier (thickness `board`), width x depth;
    `tiers` = the clear heights between consecutive boards, bottom first.
  * SIDES: two side panels (thickness `board`) over the full height; a BACK panel (thickness `back`).
  * BOOKENDS (optional): static blocks standing on the bottom board, [x_lo, x_hi] in the hutch frame (x across), depth
    `bookend_depth` from the front inset `bookend_inset`, height `bookend_height`; they keep a row of free books upright.
Nothing moves; no hook.

Entities (contact log): `<name>` = the whole hutch. Constants (constants["objects"][name]): kind "book_hutch", entity,
parts [name], pos, quat, width, depth, board, back, boards [{z_top_world, z_bottom_world}] bottom first,
interior {x_lo, x_hi, y_lo, y_hi} (hutch frame, between the sides and from the front edge to the back panel),
bookends [[x_lo, x_hi], ...], front_normal_world (out of the hutch, toward the subject).

Numbers (labels: [V] read on the source, [D] derived, [E] estimate, [C] chosen):
  width 0.50, depth 0.24 m: a seated-variant draft (a 0.60 x 0.24 m two-tier
    tabletop shelf) narrowed to 0.50 m so that the row's gap stays inside the right hand's class-A reach [C]
  tier clear height 0.27 m: a bookcase shelf spaced for 9-10 in (229-254 mm) hardcovers; bookcase shelves are commonly
    spaced 10-12 in (254-305 mm) [E]; board 0.018 m (18 mm particleboard / MDF shelving) [E]; back 0.006 m (hardboard) [E]
  bookends 12 mm thick, 0.14 m deep, 0.16 m tall [E] (static: a bookend loaded by a row of books does not slide in
    this task; an assumption)
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv, quat_to_mat

MOUNT_CONTACT = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'
WOOD_RGBA = "0.72 0.58 0.42 1"
END_RGBA = "0.35 0.35 0.38 1"

HUTCH: dict[str, Any] = {
    "width": 0.50, "depth": 0.24, "tiers": [0.27], "board": 0.018, "back": 0.006,
    "bookends": [], "bookend_depth": 0.14, "bookend_inset": 0.02, "bookend_height": 0.16,
}


def _box(name, c, h, rgba) -> str:
    return f'<geom name="{name}" type="box" pos="{fv(c)}" size="{fv(h)}" rgba="{rgba}" {MOUNT_CONTACT}/>'


@register("book_hutch")
def build_book_hutch(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**HUTCH, **(params or {})}
    W, D, t, tb = float(d["width"]), float(d["depth"]), float(d["board"]), float(d["back"])
    tiers = [float(x) for x in d["tiers"]]
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    q0 = q0 / np.linalg.norm(q0)
    R0 = quat_to_mat(q0)
    H = t * (len(tiers) + 1) + sum(tiers)
    g, boards = [], []
    z = 0.0
    for k in range(len(tiers) + 1):
        g.append(_box(f"{name}_board{k}", (0, D / 2, z + t / 2), (W / 2 - t, D / 2, t / 2), WOOD_RGBA))
        boards.append({"z_bottom_world": float(p0[2] + z), "z_top_world": float(p0[2] + z + t)})
        z += t + (tiers[k] if k < len(tiers) else 0.0)
    g.append(_box(f"{name}_side_l", (-W / 2 + t / 2, D / 2, H / 2), (t / 2, D / 2, H / 2), WOOD_RGBA))
    g.append(_box(f"{name}_side_r", (W / 2 - t / 2, D / 2, H / 2), (t / 2, D / 2, H / 2), WOOD_RGBA))
    g.append(_box(f"{name}_back", (0, D + tb / 2, H / 2), (W / 2, tb / 2, H / 2), WOOD_RGBA))
    ends = [[float(a), float(b)] for a, b in d["bookends"]]
    bd, bi, bh = float(d["bookend_depth"]), float(d["bookend_inset"]), float(d["bookend_height"])
    for i, (a, b) in enumerate(ends):
        g.append(_box(f"{name}_bookend{i}", ((a + b) / 2, bi + bd / 2, t + bh / 2), ((b - a) / 2, bd / 2, bh / 2),
                      END_RGBA))
    xml = f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n  ' + "\n  ".join(g) + "\n</body>"
    const = {
        "entity": name, "kind": "book_hutch", "parts": [name], "pos": [float(x) for x in p0],
        "quat": [float(x) for x in q0], "width": W, "depth": D, "board": t, "back": tb, "height": H,
        "boards": boards, "interior": {"x_lo": -W / 2 + t, "x_hi": W / 2 - t, "y_lo": 0.0, "y_hi": D},
        "bookends": ends, "front_normal_world": [float(x) for x in R0 @ np.array([0.0, -1.0, 0.0])],
        "params": {k: v for k, v in d.items()},
        "refs": ["seated variant draft, narrowed (chosen)",
                 "bookcase shelf spacing 10-12 in (estimate)", "board / back / bookend sizes (estimates)"],
    }
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={},
                       constants={name: const})
