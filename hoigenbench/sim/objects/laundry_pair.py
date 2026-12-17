"""`laundry_pair`: a front-loading washer and dryer side by side on pedestals (ADL-070 "Move wet
clothes from the washer to the dryer"; the task is pending_physics: the wet garments are cloth).

    - name: laundry
      type: laundry_pair
      pos: [0.0, 0.0, 0.0]           # floor point under the middle between the two machines' front faces
      params: {}

What moves (K-style fixtures, _a6kit.py), only by contacts and gravity:
* each machine's DOOR (`<name>_washer_door`, `<name>_dryer_door`): a vertical hinge on the door's outer edge (the
  washer's left, the dryer's right: doors are reversible and set to open away from the space between the machines),
  opening toward the subject to `door_max_deg`; hinge friction, damping and a latch (the fixtures' catch law: pulling the
  handle takes `latch_N`).
* static: the cabinets with a square porthole into a box-shaped drum (the drum does not turn), the pedestals.

PLANNED (not here): the garments (cloth, MuJoCo 4 flex): `n_garments` wet garments in the washer drum. The rubric reads
each garment's logged frame (planned: the flex builder logs its centroid as the object frame `garment_<k>` and the
fraction of its vertices inside each drum as extra/garment_<k>_in_<unit>).

Frames (mount): origin on the floor between the machines' fronts; x to the subject's right (washer left, dryer right),
y into the machines, z up. Logged objects: the two door handles (z up the handle). extra/<door>_q (rad, + = open).
Entities: `<name>` (cabinets, pedestals, drums), `<name>_washer_door` / `_dryer_door` (handles) and their `_leaf`.
Constants (`_top` laundry): each drum's interior box (world), porthole centre and size, pedestal height.

Numbers [E] estimate unless marked: machines 27 x 38.5 x 31.5 in (0.686 x 0.98 x 0.80 m) [E: the common full-size
front-loader class]; 15 in (0.38 m) pedestals (sold as accessories for these machines) [E: class]; porthole 0.36 m
square (a round 0.38-0.42 m door glass in reality: boxes cannot make a circle; stand-in), centre 0.55 m above the
machine's base; drum 0.50 x 0.50 x 0.55 m deep; door 0.44 x 0.44 m, 5 kg, hinge friction 0.5 N m, latch 25 N at the
handle [E]; 4 garments [E].
"""
from __future__ import annotations

import math

import numpy as np

from ._a6kit import DARK, GLASS, MOUNT_CONTACT, PROP_CONTACT, STEEL, WHITE, box, cyl, fixture_part, joint_xml, \
    mount_pose, _frame, _mat_quat, f, fv
from .base import BuildContext, ObjectParts, register

LAUNDRY = {"w": 0.686, "h": 0.98, "d": 0.80, "pedestal": 0.38, "gap": 0.02, "port": 0.36, "port_z": 0.55,
           "drum_w": 0.50, "drum_d": 0.55, "door": 0.44, "door_t": 0.05, "door_mass": 5.0, "door_max_deg": 170.0,
           "door_frictionloss": 0.5, "door_damping": 0.5, "latch_N": 25.0, "latch_lambda": 0.003, "n_garments": 4}


def _machine(name, unit, x0, d, side="left"):
    """Static cabinet + drum geoms (mount frame) and the door body + fixture constants."""
    W, H, D, P, port, pz, dw, dd, t = (d["w"], d["h"], d["d"], d["pedestal"], d["port"], d["port_z"], d["drum_w"],
                                       d["drum_d"], 0.02)
    zc = P + pz                                          # porthole centre height
    g = [box(f"{name}_{unit}_ped", (x0, D / 2, P / 2), (W / 2, D / 2, P / 2), rgba=DARK),
         box(f"{name}_{unit}_top", (x0, D / 2, P + H - t / 2), (W / 2, D / 2, t / 2), rgba=WHITE),
         box(f"{name}_{unit}_l", (x0 - W / 2 + t / 2, D / 2, P + H / 2), (t / 2, D / 2, H / 2), rgba=WHITE),
         box(f"{name}_{unit}_r", (x0 + W / 2 - t / 2, D / 2, P + H / 2), (t / 2, D / 2, H / 2), rgba=WHITE),
         box(f"{name}_{unit}_back", (x0, D - t / 2, P + H / 2), (W / 2 - t, t / 2, H / 2), rgba=WHITE),
         box(f"{name}_{unit}_base", (x0, D / 2, P + t / 2), (W / 2 - t, D / 2, t / 2), rgba=WHITE)]
    # front panel with a square porthole: four boxes around it
    fz0, fz1 = P, P + H
    g += [box(f"{name}_{unit}_f_low", (x0, t / 2, (fz0 + zc - port / 2) / 2), (W / 2, t / 2, (zc - port / 2 - fz0) / 2),
              rgba=WHITE),
          box(f"{name}_{unit}_f_high", (x0, t / 2, (zc + port / 2 + fz1) / 2), (W / 2, t / 2, (fz1 - zc - port / 2) / 2),
              rgba=WHITE),
          box(f"{name}_{unit}_f_left", (x0 - (W / 2 + port / 2) / 2, t / 2, zc), ((W / 2 - port / 2) / 2, t / 2, port / 2),
              rgba=WHITE),
          box(f"{name}_{unit}_f_right", (x0 + (W / 2 + port / 2) / 2, t / 2, zc), ((W / 2 - port / 2) / 2, t / 2, port / 2),
              rgba=WHITE)]
    # the drum: a box cavity behind the porthole (floor, roof, sides, back), open at the front
    y0, y1 = t, t + dd
    g += [box(f"{name}_{unit}_drum_floor", (x0, (y0 + y1) / 2, zc - dw / 2 - 0.005), (dw / 2, dd / 2, 0.005), rgba=STEEL),
          box(f"{name}_{unit}_drum_roof", (x0, (y0 + y1) / 2, zc + dw / 2 + 0.005), (dw / 2, dd / 2, 0.005), rgba=STEEL),
          box(f"{name}_{unit}_drum_l", (x0 - dw / 2 - 0.005, (y0 + y1) / 2, zc), (0.005, dd / 2, dw / 2), rgba=STEEL),
          box(f"{name}_{unit}_drum_r", (x0 + dw / 2 + 0.005, (y0 + y1) / 2, zc), (0.005, dd / 2, dw / 2), rgba=STEEL),
          box(f"{name}_{unit}_drum_back", (x0, y1 + 0.005, zc), (dw / 2, 0.005, dw / 2), rgba=STEEL)]
    # the door: hinge on its left edge, in front of the panel
    Dw, Dt = d["door"], d["door_t"]
    sg = 1.0 if side == "left" else -1.0                # the door extends from its hinge toward +x (left hinge) or -x
    piv = np.array([x0 - sg * Dw / 2, -Dt, zc - Dw / 2])
    axis = np.array([0.0, 0.0, -sg])                     # + q swings the free edge toward -y (the subject)
    door = [box(f"{name}_{unit}_door_panel", (sg * Dw / 2, Dt / 2, Dw / 2), (Dw / 2 - 0.003, Dt / 2, Dw / 2 - 0.003),
                PROP_CONTACT, GLASS, mass=d["door_mass"])]
    hR = np.eye(3)
    hx = sg * (Dw - 0.05)
    hs = float(d.get("handle_standoff", 0.03))           # 2026-12-08: opt-in (default 0.03 = unchanged); bar axis to the door face
    hpos = np.array([hx, -hs, Dw / 2 - 0.08])
    if d.get("handle_axis", "z") == "x":                 # opt-in HORIZONTAL pull bar (same body frame; the bar geom lies along the leaf)
        bx = -sg * 0.04                                  # bar centre 4 cm in from the old bar line (the bar ends 1 cm inside the free edge)
        door += [cyl(f"{name}_{unit}_door_post_lo", (hx + bx - 0.07, 0, Dw / 2), (hx + bx - 0.07, -hs, Dw / 2), 0.006, mass=0.02),
                 cyl(f"{name}_{unit}_door_post_hi", (hx + bx + 0.07, 0, Dw / 2), (hx + bx + 0.07, -hs, Dw / 2), 0.006, mass=0.02)]
        ft = f"{bx - 0.08:.4f} 0 0.08 {bx + 0.08:.4f} 0 0.08"
    else:
        door += [cyl(f"{name}_{unit}_door_post_lo", (hx, 0, Dw / 2 - 0.07), (hx, -hs, Dw / 2 - 0.07), 0.006, mass=0.02),
                 cyl(f"{name}_{unit}_door_post_hi", (hx, 0, Dw / 2 + 0.07), (hx, -hs, Dw / 2 + 0.07), 0.006, mass=0.02)]
        ft = "0 0 0 0 0 0.16"
    handle = (f'<body name="{name}_{unit}_door_handle" pos="{fv(hpos)}">'
              f'<geom name="{name}_{unit}_door_bar" type="cylinder" fromto="{ft}" size="0.01" rgba="{STEEL}" '
              f'{PROP_CONTACT} mass="0.05"/></body>')
    jn = f"{name}_{unit}_door_hinge"
    xml = (f'<body name="{name}_{unit}_door" pos="{fv(piv)}">'
           + joint_xml(jn, "hinge", axis, (0.0, math.radians(d["door_max_deg"])), d["door_frictionloss"],
                       d["door_damping"], stiffness=float(d.get("door_stiffness", 1.0)), springref=0.0)   # opt-in door_stiffness (default 1.0 = unchanged)
           + "".join(door) + handle + "</body>")
    drum = {"lo": [x0 - dw / 2, y0, zc - dw / 2], "hi": [x0 + dw / 2, y1, zc + dw / 2]}
    return g, xml, jn, piv, axis, hpos, hR, drum, zc


@register("laundry_pair")
def build_laundry_pair(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**LAUNDRY, **(params or {})}
    p0, q0 = mount_pose(ctx)
    geoms, doors, consts, hooks, top = [], [], {}, [], {"entity": name, "pedestal": d["pedestal"], "units": {}}
    ents, frames = {name: [name]}, {}
    for unit, x0, side in (("washer", -(d["w"] / 2 + d["gap"] / 2), "left"), ("dryer", d["w"] / 2 + d["gap"] / 2, "right")):
        g, xml, jn, piv, axis, hpos, hR, drum, zc = _machine(name, unit, x0, d, side)
        geoms += g
        doors.append(xml)
        dn = f"{name}_{unit}_door"
        r_l = d["door"] - 0.02
        F_l = d["latch_N"] * (d["door"] - 0.05) / r_l
        c, h = fixture_part(
            dn, "machine_door", p0, q0, handle_body=f"{dn}_handle", handle_pose_mount=(piv + hpos, hR),
            handle={"type": "bar", "radius": 0.01, "length": 0.16, "projection": float(d.get("handle_standoff", 0.03)), "axis_local": ([1, 0, 0] if d.get("handle_axis", "z") == "x" else [0, 0, 1]),
                    "clearance": round(float(d.get("handle_standoff", 0.03)) - 0.01, 6),
                    **({"centre_local": [(-0.04 if side == "left" else 0.04), 0.0, 0.08]} if d.get("handle_axis", "z") == "x" else {})},
            joint={"name": jn, "type": "hinge", "units": "rad", "range": [0.0, math.radians(d["door_max_deg"])],
                   "q_closed": 0.0, "frictionloss": d["door_frictionloss"], "damping": d["door_damping"],
                   "stiffness": 0.0, "direction": "+ = opens toward the subject", "axis_mount": axis, "pivot_mount": piv},
            moving_entity=f"{dn}_leaf", moving_mass=d["door_mass"], mount_entity=name,
            mount_box_local=((x0, d["d"] / 2, d["pedestal"] + d["h"] / 2), (d["w"] / 2, d["d"] / 2, d["h"] / 2)),
            model={"catch": {"F_rated": float(F_l), "gap_rated": 0.001, "gap0": 0.001, "lam": float(d["latch_lambda"]),
                             "r": float(r_l)}}, refs=["estimate"], handle_mass=0.05)
        c["unit"] = unit
        consts[dn] = c
        hooks.append(h)
        ents[dn] = [f"{dn}_handle"]
        ents[f"{dn}_leaf"] = [dn]
        frames[dn] = f"{dn}_handle"
        top["units"][unit] = {"door": dn, "drum_world": {k: [float(a + b) for a, b in zip(v, p0)] for k, v in drum.items()},
                              "porthole_centre_world": [float(x0 + p0[0]), float(p0[1]), float(zc + p0[2])],
                              "porthole_size": d["port"]}
    top["garments"] = {"planned": True, "n": int(d["n_garments"]),
                       "names": [f"garment_{k}" for k in range(int(d["n_garments"]))],
                       "start": "in the washer drum", "model": "MuJoCo 4 flex cloth (not built)"}
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n' + "\n".join(geoms) + "\n" + "\n".join(doors)
           + "\n</body>")
    consts["_top"] = {"laundry": top}
    return ObjectParts(name=name, worldbody=xml, entities=ents, object_frames=frames, constants=consts, hooks=hooks)
