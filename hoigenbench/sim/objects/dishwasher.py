"""`dishwasher`: a built-in 24-inch dishwasher under a counter: a drop-down door, a lower rack with plate tines and an
upper rack with glass rows, both on slides (ADL-013 plate into the lower rack, ADL-056 glasses
from the upper rack).

    - name: dw
      type: dishwasher
      pos: [0.30, 0.0, 0.0]          # floor point under the middle of the closed door's back face (the tub's front)
      params: {}

What moves, and only by contact forces and gravity (K-style fixtures, hoigenbench/sim/objects/_a6kit.py):
* the DOOR (`<name>_door`): a horizontal hinge along x at the bottom of the front, opening toward the subject from
  0 (closed, vertical) to 90 deg (horizontal); hinge friction, damping and a counterbalance spring (the door's own
  weight moment, partly balanced, as real doors are sprung to stay open and not slam) [E].
* the LOWER RACK (`<name>_lower`) and the UPPER RACK (`<name>_upper`): slides toward the subject; the closed door
  blocks them (contact), as in a real dishwasher. The lower rack carries rows of plate tines (thin capsules), the
  upper rack two rows of glass pegs.
* static: the tub (walls, floor, top), the kick plate.

Frames (mount): origin on the floor under the middle of the tub's front face, x to the subject's right, y into the
dishwasher, z up. The closed door lies in front of the tub, y in [-door_thickness, 0].

Logged objects (K fixture constants): `<name>_door` (handle frame on the door's top-edge bar: z along the bar, toward
+x), `<name>_lower`, `<name>_upper` (handle frames on each rack's front bar). extra/<name>_door_q (rad, + = open),
extra/<name>_lower_q, _upper_q (m, + = out). Entities: `<name>` (tub), `<name>_door` (its bar) and `<name>_door_leaf`,
`<name>_lower` / `<name>_upper` (front bars) and `<name>_lower_rack` / `<name>_upper_rack` (the racks).
Constants of each rack: `interior` (the rack's box at q = 0, world) and `slots` (lower: the tine gaps' centres, rack
frame; upper: the peg rows).

Numbers [V] read, [V-cit] secondary, [E] estimate:
* 24 x 34 x 24 in (0.60 x 0.86 x 0.60 m): the standard built-in size (Maytag: openings 24 in wide, 34-36 in high)
  [V-cit]; door 0.60 x 0.72 m, 50 mm thick, 6 kg; hinge 0.10 m above the floor; open door horizontal at ~0.12 m [E]
* lower rack floor 0.16 m above the floor, 0.52 x 0.50 m, 0.12 m sides, travel 0.48 m; upper rack floor 0.50 m above
  the floor, travel 0.36 m [E] (no model's rack heights found; the Cove drawer unit's rack is 0.54 m from the floor,
  V-cit)
* slide friction 3 N (racks roll on nylon wheels), door hinge friction 1.0 N m, counterbalance spring 60 % of the
  door's weight moment at horizontal, a latch that takes 20 N at the handle bar to release (fixtures' catch law) [E]
"""
from __future__ import annotations

import math

import numpy as np

from ._a6kit import (DARK, GLASS, MOUNT_CONTACT, PROP_CONTACT, STEEL, WHITE, box, capsule, cyl, fixture_part,
                     joint_xml, mount_pose, _frame, _mat_quat, f, fv)
from .base import BuildContext, ObjectParts, register

DW = {
    "width": 0.60, "height": 0.86, "depth": 0.60, "wall": 0.02, "kick": 0.10,
    "door_h": 0.72, "door_t": 0.05, "door_mass": 6.0, "door_frictionloss": 1.0, "door_damping": 1.0,
    "counterbalance": 0.6, "latch_N": 20.0, "latch_lambda": 0.003,
    # door bar: its axis' distance in front of the door's outer face (bar radius 9 mm, so the finger gap behind it is
    # door_bar_offset - 0.009). Default 0.03 = the original hard-coded value (gap 21 mm, no source). Opt-in
    # (2026-11-25): 0.036 = a 27 mm gap, the "hand clearance" 1 1/16 in of a 12 in appliance pull's
    # manufacturer spec sheet [V-cit; a second sheet gives 1 3/16 in].
    "door_bar_offset": 0.03,
    "lower_z": 0.16, "upper_z": 0.50, "rack_w": 0.52, "rack_d": 0.50, "rack_h": 0.12,
    "lower_travel": 0.48, "upper_travel": 0.36, "rack_frictionloss": 3.0, "rack_damping": 5.0,
    "lower_mass": 2.5, "upper_mass": 2.0, "tine_h": 0.10, "tine_r": 0.003, "tine_pitch": 0.035,
    # opt-in DRAWER style (2026-12-03): None = the hinge-door dishwasher above (default, geometry
    # unchanged). "lower" / "upper" = a double drawer dishwasher (Fisher & Paykel DishDrawer DD24DAX9, quick reference
    # guide SKU 82328 [V]: H 32 5/16-34 5/8 in, W 23 9/16 in, D 22 9/16 in, round plates up to 11 in in each drawer):
    # NO door; the TOP drawer slides out by a bar on its front, carrying the named rack (lower = plate tines, upper =
    # glass pegs) inside its tub; the bottom drawer is a static closed front. The fixture keeps the rack's name
    # (`<name>_lower` / `<name>_upper`), so its q is the drawer's travel.
    "drawer": None, "drawer_front_z": 0.48, "drawer_floor_z": 0.50, "drawer_travel": 0.45, "drawer_wall_h": 0.30,
    "drawer_front_mass": 3.0, "drawer_tub_mass": 2.0, "drawer_bar_z": 0.80,
    # opt-in (2026-12-04): drawer style only, the top drawer's START travel (m, 0 = shut, the
    # default: XML and constants unchanged). > 0 sets the slide's initial qpos (ObjectParts.init_qpos) and adds the
    # constant `q_start` to the drawer fixture (the drawer was pulled out before the episode).
    "drawer_q0": 0.0,
    # opt-in (2026-12-06, unload_glasses v7 countertop unit): door style only. `racks`: which racks
    # to build (default both); `door_q0` (deg, 0 = closed, the default) starts the door open (hinge init qpos + constant
    # `q_start` in rad); `rack_q0` (m, 0 = in, the default) starts the built racks pulled out (init qpos + `q_start`).
    "racks": ("lower", "upper"), "door_q0": 0.0, "rack_q0": 0.0,
}


RACK_Y0, RACK_Y0_DRAWER = 0.04, 0.05                   # rack front behind the tub front: door style / drawer style
DRAWER_GAP = 0.002                                    # drawer front 2 mm proud of the carcass walls (no touching contact)


def _rack(name, d, z, travel, mass, kind, drawer=False):
    """Rack body XML (slide toward -y), its handle-bar body, the slots / pegs, local interior box. drawer=True: the
    rack sits in the top drawer's tub, and the drawer front (panel + bar handle) and the tub walls ride on its slide."""
    W, Dp, H, t = d["rack_w"], d["rack_d"], d["rack_h"], 0.006
    y0 = RACK_Y0_DRAWER if drawer else RACK_Y0            # rack front behind the tub front (its bar clears the door)
    g = [box(f"{name}_floor", (0, Dp / 2, t / 2), (W / 2, Dp / 2, t / 2), PROP_CONTACT, STEEL, 0.35 * mass),
         box(f"{name}_front", (0, t / 2, H / 2), (W / 2, t / 2, H / 2), PROP_CONTACT, STEEL, 0.15 * mass),
         box(f"{name}_back", (0, Dp - t / 2, H / 2), (W / 2, t / 2, H / 2), PROP_CONTACT, STEEL, 0.15 * mass),
         box(f"{name}_sl", (-W / 2 + t / 2, Dp / 2, H / 2), (t / 2, Dp / 2, H / 2), PROP_CONTACT, STEEL, 0.1 * mass),
         box(f"{name}_sr", (W / 2 - t / 2, Dp / 2, H / 2), (t / 2, Dp / 2, H / 2), PROP_CONTACT, STEEL, 0.1 * mass)]
    slots = []
    if kind == "lower":                                   # plate tines: rows along y at fixed x pitch, two banks
        p = d["tine_pitch"]
        xs = np.arange(-W / 2 + 0.06, W / 2 - 0.05, p)
        for bank, (ya, yb) in enumerate(((0.06, 0.20), (0.30, 0.44))):
            for k, x in enumerate(xs):
                for yy in (ya, yb):
                    g.append(capsule(f"{name}_tine{bank}_{k}_{int(yy * 100)}", (x, yy, t), (x, yy, t + d["tine_h"]),
                                     d["tine_r"], mass=0.002))
            for k in range(len(xs) - 1):
                slots.append({"bank": bank, "centre": [float((xs[k] + xs[k + 1]) / 2), float((ya + yb) / 2), float(t)],
                              "half": [float(p / 2), float((yb - ya) / 2 + 0.02), 0.15]})
    else:                                                 # glass pegs in two rows
        for row, yy in enumerate((0.12, 0.30)):
            for k, x in enumerate(np.arange(-W / 2 + 0.07, W / 2 - 0.06, 0.09)):
                g.append(capsule(f"{name}_peg{row}_{k}", (x, yy, t), (x, yy, t + 0.06), 0.003, mass=0.002))
                slots.append({"row": row, "centre": [float(x), float(yy), float(t)], "half": [0.045, 0.06, 0.15]})
    if drawer:                                            # drawer front (outer face at world y = -door_t), bar, tub
        Td, bo, Wd = d["door_t"], float(d["door_bar_offset"]), d["width"]
        zf0, zf1 = d["drawer_front_z"] - z, d["height"] - z
        yf = -y0 - Td / 2 - DRAWER_GAP
        hw, wh = 0.266, d["drawer_wall_h"]
        g += [box(f"{name}_dfront", (0, yf, (zf0 + zf1) / 2), (Wd / 2 - 0.003, Td / 2, (zf1 - zf0) / 2), PROP_CONTACT, WHITE,
                  d["drawer_front_mass"]),
              box(f"{name}_dtl", (-hw, (Dp + 0.01 - y0) / 2, wh / 2), (0.005, (Dp + 0.01 + y0) / 2, wh / 2), PROP_CONTACT,
                  STEEL, d["drawer_tub_mass"] / 3),
              box(f"{name}_dtr", (hw, (Dp + 0.01 - y0) / 2, wh / 2), (0.005, (Dp + 0.01 + y0) / 2, wh / 2), PROP_CONTACT,
                  STEEL, d["drawer_tub_mass"] / 3),
              box(f"{name}_dtb", (0, Dp + 0.01, wh / 2), (hw - 0.005, 0.005, wh / 2), PROP_CONTACT, STEEL,
                  d["drawer_tub_mass"] / 3)]
        zb = d["drawer_bar_z"] - z
        yo = -y0 - Td - DRAWER_GAP                        # the drawer front's outer face (local y)
        g += [cyl(f"{name}_dpost_l", (-0.20, yo, zb), (-0.20, yo - bo, zb), 0.006, mass=0.03),
              cyl(f"{name}_dpost_r", (0.20, yo, zb), (0.20, yo - bo, zb), 0.006, mass=0.03)]
        barR = _frame(x_axis=[0, -1.0, 0], z_axis=[1.0, 0, 0])
        bar_pos = np.array([-0.20, yo - bo, zb])
        bar = (f'<body name="{name}_bar" pos="{fv(bar_pos)}" quat="{fv(_mat_quat(barR))}">'
               f'<geom name="{name}_barcap" type="cylinder" fromto="0 0 0 0 0 0.40" size="0.009" rgba="{STEEL}" '
               f'{PROP_CONTACT} mass="0.1"/></body>')
    else:
        barR = _frame(x_axis=[0, 1.0, 0], z_axis=[1.0, 0, 0])
        bar_pos = np.array([-W / 2 + 0.06, -0.015, H - 0.01])
        bar = (f'<body name="{name}_bar" pos="{fv(bar_pos)}" quat="{fv(_mat_quat(barR))}">'
               f'<geom name="{name}_barcap" type="capsule" fromto="0 0 0 0 0 {f(W - 0.12)}" size="0.007" rgba="{DARK}" '
               f'{PROP_CONTACT} mass="0.05"/></body>')
    j = f"{name}_slide"
    xml = (f'<body name="{name}_rack" pos="{fv([0, y0, z])}">'
           + joint_xml(j, "slide", (0, -1.0, 0), (0.0, travel), d["rack_frictionloss"], d["rack_damping"])
           + "".join(g) + bar + "</body>")
    interior = {"centre_local": [0.0, Dp / 2, t + 0.10], "half": [W / 2 - t, Dp / 2 - t, 0.10]}
    return xml, j, np.array([0, y0, z]) + bar_pos, barR, slots, interior, (W, Dp)


@register("dishwasher")
def build_dishwasher(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**DW, **(params or {})}
    p0, q0 = mount_pose(ctx)
    W, H, D, t, kick = d["width"], d["height"], d["depth"], d["wall"], d["kick"]
    tub = [box(f"{name}_wl", (-W / 2 + t / 2, D / 2, H / 2), (t / 2, D / 2, H / 2), rgba=STEEL),
           box(f"{name}_wr", (W / 2 - t / 2, D / 2, H / 2), (t / 2, D / 2, H / 2), rgba=STEEL),
           box(f"{name}_wb", (0, D - t / 2, H / 2), (W / 2 - t, t / 2, H / 2), rgba=STEEL),
           box(f"{name}_wt", (0, D / 2, H - t / 2), (W / 2 - t, D / 2, t / 2), rgba=STEEL),
           box(f"{name}_wf", (0, D / 2, kick / 2 + 0.02), (W / 2 - t, D / 2, kick / 2), rgba=STEEL),
           box(f"{name}_kick", (0, -0.02, kick / 2), (W / 2, 0.02, kick / 2 - 0.005), rgba=DARK)]
    # ---- door: hinge along x at (y = -door_t, z = kick); + q opens toward -y (top edge comes down)
    Td, Hd = d["door_t"], d["door_h"]
    piv = np.array([0.0, -Td, kick + 0.005])
    axis = np.array([1.0, 0.0, 0.0])                      # rotation about +x by q: the top edge (0, 0, Hd) moves
                                                          # to (0, -Hd sin q, Hd cos q): toward the subject, down
    door_geoms = [box(f"{name}_door_panel", (0, Td / 2, Hd / 2), (W / 2 - 0.003, Td / 2, Hd / 2), PROP_CONTACT, WHITE,
                      mass=d["door_mass"])]
    barR = _frame(x_axis=[0, -1.0, 0], z_axis=[1.0, 0, 0])
    bo = float(d["door_bar_offset"])
    bar_pos = np.array([-0.20, -bo, Hd - 0.04])
    door_geoms += [cyl(f"{name}_door_post_l", (-0.20, 0, Hd - 0.04), (-0.20, -bo, Hd - 0.04), 0.006, mass=0.03),
                   cyl(f"{name}_door_post_r", (0.20, 0, Hd - 0.04), (0.20, -bo, Hd - 0.04), 0.006, mass=0.03)]
    door_bar = (f'<body name="{name}_door_handle" pos="{fv(bar_pos)}" quat="{fv(_mat_quat(barR))}">'
                f'<geom name="{name}_door_bar" type="cylinder" fromto="0 0 0 0 0 0.40" size="0.009" rgba="{STEEL}" '
                f'{PROP_CONTACT} mass="0.1"/></body>')
    # counterbalance: a linear spring that cancels `counterbalance` of the weight moment m g (Hd/2) sin q at 90 deg
    k_cb = d["counterbalance"] * d["door_mass"] * 9.81 * (Hd / 2) / (math.pi / 2)
    jd = f"{name}_door_hinge"
    door_xml = (f'<body name="{name}_door" pos="{fv(piv)}">'
                + joint_xml(jd, "hinge", axis, (0.0, math.pi / 2), d["door_frictionloss"], d["door_damping"],
                            stiffness=k_cb, springref=0.0)
                + "".join(door_geoms) + door_bar + "</body>")
    racks, consts, hooks, init = [], {}, [], {}
    dmode = d.get("drawer")
    if dmode not in (None, "lower", "upper"):
        raise ValueError(f"dishwasher drawer must be None, 'lower' or 'upper', not {dmode!r}")
    rack_set = (("lower", d["lower_z"], d["lower_travel"], d["lower_mass"]),
                ("upper", d["upper_z"], d["upper_travel"], d["upper_mass"]))
    if not dmode and tuple(d["racks"]) != ("lower", "upper"):   # opt-in: a subset of the racks
        rack_set = tuple(r for r in rack_set if r[0] in tuple(d["racks"]))
    if dmode:                                             # one drawer: the chosen rack in the top drawer's tub
        rack_set = tuple((k, d["drawer_floor_z"], d["drawer_travel"],
                          m + d["drawer_front_mass"] + d["drawer_tub_mass"]) for k, _, _, m in rack_set if k == dmode)
    for kind, z, travel, mass in rack_set:
        rn = f"{name}_{kind}"
        xml_r, jr, hp, hR, slots, interior, (rw, rd) = _rack(rn, d, z, travel, mass, kind, drawer=bool(dmode))
        racks.append(xml_r)
        hdl = ({"type": "bar", "radius": 0.009, "length": 0.40, "projection": float(d["door_bar_offset"]),
                "axis_local": [0, 0, 1], "clearance": round(float(d["door_bar_offset"]) - 0.009, 4)} if dmode else
               {"type": "bar", "radius": 0.007, "length": rw - 0.12, "projection": 0.015, "axis_local": [0, 0, 1],
                "clearance": 0.01})
        c, h = fixture_part(
            rn, "drawer", p0, q0, handle_body=f"{rn}_bar", handle_pose_mount=(hp, hR),
            handle=hdl,
            joint={"name": jr, "type": "slide", "units": "m", "range": [0.0, travel], "q_closed": 0.0,
                   "frictionloss": d["rack_frictionloss"], "damping": d["rack_damping"], "stiffness": 0.0,
                   "direction": "out (toward the user)", "axis_mount": (0, -1.0, 0)},
            moving_entity=f"{rn}_rack", moving_mass=mass, mount_entity=name,
            mount_box_local=((0, D / 2, H / 2), (W / 2, D / 2, H / 2)), model={}, refs=["estimate"], handle_mass=0.05)
        rack_origin = np.asarray(p0) + np.array([0, RACK_Y0_DRAWER if dmode else RACK_Y0, z])
        c.update({"rack": kind, "slots": slots, "rack_origin_world_q0": [float(x) for x in rack_origin],
                  "interior": {"centre_world_q0": [float(x) for x in rack_origin + np.asarray(interior["centre_local"])],
                               "half": interior["half"]}})
        q_start = float(d.get("drawer_q0", 0.0) or 0.0) if dmode else float(d.get("rack_q0", 0.0) or 0.0)
        if q_start:
            if not 0.0 < q_start <= travel:
                raise ValueError(f"dishwasher drawer_q0 must be in (0, {travel}], not {q_start}")
            c["q_start"] = q_start
            init[jr] = [q_start]
        consts[rn] = c
        hooks.append(h)
    door_name = f"{name}_door"
    if dmode:                                             # drawer style: no door; static bottom-drawer front
        bot = box(f"{name}_dfront_bottom", (0, -Td / 2, (kick + d["drawer_front_z"] - 0.005) / 2),
                  (W / 2 - 0.003, Td / 2, (d["drawer_front_z"] - 0.005 - kick) / 2), MOUNT_CONTACT, WHITE)
        xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n' + "\n".join(tub) + "\n" + bot + "\n"
               + "\n".join(racks) + "\n</body>")
        ents, frames = {name: [name]}, {}
        rn = f"{name}_{dmode}"
        ents[rn] = [f"{rn}_bar"]
        ents[f"{rn}_rack"] = [f"{rn}_rack"]
        frames[rn] = f"{rn}_bar"
        return ObjectParts(name=name, worldbody=xml, entities=ents, object_frames=frames, constants=consts, hooks=hooks,
                           **({"init_qpos": init} if init else {}))
    r_l = Hd                                              # the latch acts at the door's top edge
    F_l = d["latch_N"] * (bar_pos[2]) / r_l               # so that pulling the bar takes latch_N
    model_door = {"catch": {"F_rated": float(F_l), "gap_rated": 0.001, "gap0": 0.001, "lam": float(d["latch_lambda"]),
                            "r": float(r_l)}}
    c_door, h_door = fixture_part(
        door_name, "dishwasher_door", p0, q0, handle_body=f"{name}_door_handle",
        handle_pose_mount=(piv + bar_pos, barR),
        handle={"type": "bar", "radius": 0.009, "length": 0.40, "projection": bo, "axis_local": [0, 0, 1],
                "clearance": 0.02 if bo == 0.03 else round(bo - 0.009, 4)},
        joint={"name": jd, "type": "hinge", "units": "rad", "range": [0.0, math.pi / 2], "q_closed": 0.0,
               "frictionloss": d["door_frictionloss"], "damping": d["door_damping"], "stiffness": k_cb,
               "direction": "+ = opens (top edge toward the subject, down)", "axis_mount": axis, "pivot_mount": piv},
        moving_entity=f"{door_name}_leaf", moving_mass=d["door_mass"], mount_entity=name,
        mount_box_local=((0, D / 2, H / 2), (W / 2, D / 2, H / 2)), model=model_door, refs=["estimate"],
        k_real=k_cb, ref_real=0.0, handle_mass=0.1)
    dq0 = float(d.get("door_q0", 0.0) or 0.0)          # opt-in: the door started open (deg)
    if dq0:
        if not 0.0 < dq0 <= 90.0:
            raise ValueError(f"dishwasher door_q0 must be in (0, 90] deg, not {dq0}")
        c_door["q_start"] = math.radians(dq0)
        init[jd] = [math.radians(dq0)]
    consts[door_name] = c_door
    hooks.insert(0, h_door)
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n' + "\n".join(tub) + "\n" + door_xml + "\n"
           + "\n".join(racks) + "\n</body>")
    ents = {name: [name], door_name: [f"{name}_door_handle"], f"{door_name}_leaf": [door_name]}
    frames = {door_name: f"{name}_door_handle"}
    for kind in tuple(d["racks"]):
        rn = f"{name}_{kind}"
        ents[rn] = [f"{rn}_bar"]
        ents[f"{rn}_rack"] = [f"{rn}_rack"]
        frames[rn] = f"{rn}_bar"
    return ObjectParts(name=name, worldbody=xml, entities=ents, object_frames=frames, constants=consts, hooks=hooks,
                       **({"init_qpos": init} if init else {}))
