"""`a28_pill_organizer`: a14_medicine's 7-day pill organizer (a14_medicine.build_pill_organizer, CALLED UNCHANGED) with each lid's
body frame logged as an object (ADL-014 "Fill a weekly pill organizer"). New file; scene.py
discovers it.

    - name: organizer
      type: a28_pill_organizer
      on_table: [-0.04, 0.20]

Why a wrapper: the rubric re-derives each lid's angle from its pose (the liquid_medicine / refill_soap rule: a mechanism
state is read from poses; the hook's extra/<name>_lid<k>_q only cross-checks). a14_medicine's builder logs the organizer frame
only, so the lids' poses were not in the log. This module adds, for lid k:
  * object frame `<name>_lid<k>` = the lid body (origin on the hinge line at the back top edge, mid-width; x along the
    organizer's x; closed = the organizer's orientation; the plate spans y in [-W, 0], z in [0, lid thickness]);
  * constants["objects"]["<name>_lid<k>"]: entity, kind organizer_lid, parent, day, aabb (lid frame), hinge axis.
  * constants["objects"][<name>]["aabb"]: the base's box (organizer frame), for the fake-log kit.
Nothing is added to the model: the XML, the hook (extra/<name>_lid<k>_q) and every number are a14_medicine's (sources in
a14_medicine.py: ORG_* estimates from the catalog's pill_organizer_7day).
"""
from __future__ import annotations

from .a14_medicine import ORG_H, ORG_L, ORG_LID_T, ORG_W, ORG_WALL, build_pill_organizer
from .base import BuildContext, ObjectParts, register


@register("a28_pill_organizer")
def build_a28_pill_organizer(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = build_pill_organizer(name, params, ctx)
    c = p.constants[name]
    n = int(c["n"])
    cw = (ORG_L - (n + 1) * ORG_WALL) / n
    c["aabb"] = [[-ORG_L / 2, -ORG_W / 2, 0.0], [ORG_L / 2, ORG_W / 2, ORG_H]]
    c["lid_frames"] = [f"{name}_lid{k}" for k in range(n)]
    frames = dict(p.object_frames)
    for k in range(n):
        lid = f"{name}_lid{k}"
        frames[lid] = lid
        p.constants[lid] = {"entity": lid, "kind": "organizer_lid", "parent": name, "day": k, "up_axis": [0, 0, 1],
                            "aabb": [[-cw / 2, -ORG_W, 0.0], [cw / 2, 0.0, ORG_LID_T]],
                            "hinge_axis_local": [-1.0, 0.0, 0.0], "closed_q": 0.0,
                            "note": "frame on the hinge line (back top edge); + rotation about -x opens the lid"}
    p.object_frames = frames
    return p
