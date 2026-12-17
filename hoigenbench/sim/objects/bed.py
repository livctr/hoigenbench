"""`queen_bed`: a queen bed (frame, box spring, mattress, headboard) for ADL-031 "Make the bed" (the task is
pending_physics: the comforter is cloth, and making a queen bed means walking around it).

    - name: bed
      type: queen_bed
      pos: [0.0, 0.0, 0.0]           # floor point under the middle of the bed's FOOT edge; the head toward +y
      params: {}

Static (furniture-like, no joints). Entities: `<name>` (frame, box spring, headboard) and `<name>_mattress` (the sleeping
surface, its own entity so a rubric can tell a hand on the mattress from one on the frame). Constants (`_top` bed):
the mattress top box (world: x / y range, top z), the head end, the headboard plane, the pillow zone (where a pillow
"centred at the head" lies), and the PLANNED comforter (flex cloth, not built): its size and the extras a cloth builder
will log (cover fraction, flatness, overhangs, head gap, floor fraction).

Numbers [E] estimate unless marked: queen mattress 60 x 80 in (1.52 x 2.03 m) [V-cit: the US queen size]; mattress
0.25 m thick on a 0.20 m box spring on a 0.15 m frame (top 0.60 m) [E]; headboard 1.10 m high; comforter (planned)
2.29 x 2.29 m (90 x 90 in full / queen comforters, V-cit), 1.8 kg [E].
"""
from __future__ import annotations

import numpy as np

from ._a6kit import MOUNT_CONTACT, WOOD, WHITE, box, fv
from .base import BuildContext, ObjectParts, register

BED = {"width": 1.52, "length": 2.03, "frame_h": 0.15, "box_h": 0.20, "mattress_h": 0.25, "headboard_h": 1.10,
       "comforter": [2.29, 2.29], "comforter_mass": 1.8}
MATTRESS_CONTACT = ('condim="3" friction="0.8 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" contype="1" '
                    'conaffinity="1" group="0"')   # stiff as the props: a mattress's give is not modelled


@register("queen_bed")
def build_bed(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**BED, **(params or {})}
    p = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    W, L, fh, bh, mh = d["width"], d["length"], d["frame_h"], d["box_h"], d["mattress_h"]
    top = fh + bh + mh
    frame = [box(f"{name}_frame", (0, L / 2, fh / 2), (W / 2, L / 2, fh / 2), MOUNT_CONTACT, WOOD),
             box(f"{name}_boxspring", (0, L / 2, fh + bh / 2), (W / 2, L / 2, bh / 2), MOUNT_CONTACT, WHITE),
             box(f"{name}_headboard", (0, L + 0.03, d["headboard_h"] / 2), (W / 2 + 0.03, 0.03, d["headboard_h"] / 2),
                 MOUNT_CONTACT, WOOD)]
    mat = box(f"{name}_mattress_g", (0, L / 2, fh + bh + mh / 2), (W / 2, L / 2, mh / 2), MATTRESS_CONTACT, WHITE)
    xml = (f'<body name="{name}" pos="{fv(p)}">' + "".join(frame) + "</body>"
           f'<body name="{name}_mattress" pos="{fv(p)}">{mat}</body>')
    const = {"entity": name, "mattress_entity": f"{name}_mattress",
             "mattress_top": {"x": [float(p[0] - W / 2), float(p[0] + W / 2)], "y": [float(p[1]), float(p[1] + L)],
                              "z": float(p[2] + top)},
             "head_y": float(p[1] + L), "foot_y": float(p[1]), "centre_x": float(p[0]),
             "pillow_zone": {"x": [float(p[0] - 0.10), float(p[0] + 0.10)], "y": [float(p[1] + L - 0.45),
                                                                                 float(p[1] + L - 0.20)],
                             "note": "where a centred pillow's centre lies: within 10 cm of the bed's centre line, its "
                                     "centre 20-45 cm from the headboard (a 51 cm deep pillow against the headboard)"},
             "comforter": {"planned": True, "size": list(d["comforter"]), "mass": d["comforter_mass"],
                           "extras": ["comforter_cover_frac", "comforter_flat_rms_m", "comforter_overhang_l_m",
                                      "comforter_overhang_r_m", "comforter_head_gap_m", "comforter_floor_frac"],
                           "start": "bunched at the foot of the bed"}}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name], f"{name}_mattress": [f"{name}_mattress"]},
                       constants={"_top": {"bed": const}})
