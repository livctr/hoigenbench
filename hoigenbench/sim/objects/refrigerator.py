"""`refrigerator`: a counter-depth bottom-freezer refrigerator with a hinged fresh-food door (door bins, magnetic
gasket, self-closing cam) and two crisper drawers (ADL-020 milk on the door shelf, ADL-078 produce
in the crisper).

    - name: fridge
      type: refrigerator
      pos: [0.80, 0.0, 0.0]          # floor point under the middle of the cabinet's front face (the closed door's back)
      params: {}                     # defaults below (30 in wide, right-hinged door)

What moves, and only by contact forces and gravity (each part is a K-style fixture: hoigenbench/sim/objects/
_a6kit.py, fixtures.FixtureHook):
* the DOOR (`<name>_door`): a vertical hinge on the right front edge (or left), opening toward the subject from 0 to
  `door_max_deg`; hinge friction and damping, a self-closing cam over the first `self_close_end_deg` and the door
  GASKET's magnetic pull near closed (fixtures.model_force "catch": F(g) = F_rated exp(-(g - g_rated) / lambda) at
  the gasket's centre line, g = gap0 + r sin q). Three door BINS (open-top boxes on its inner face) ride on it.
* two CRISPER drawers (`<name>_crisper_l`, `_crisper_r`) on slides at the bottom of the fresh-food compartment, behind
  the door's bins (the closed door blocks them: in a real refrigerator too the door must be well open first).
* static: the cabinet (walls, two glass shelves, the freezer drawer's front, which does not open here).

Frames (mount): origin on the floor under the middle of the cabinet's front face, x to the subject's right, y into
the refrigerator, z up. The closed door lies in front of the cabinet, y in [-door_thickness, 0].

Logged objects (K fixture constants each): `<name>_door` (handle frame on the vertical bar: z up the bar),
`<name>_crisper_l`, `<name>_crisper_r` (handle frame on the drawer front's top lip: z along the lip, toward +x).
Entities (K's convention: a fixture's name is its handle): `<name>` (cabinet + shelves), `<name>_door` (the door's
handle bar), `<name>_door_leaf` (door panel + bins), `<name>_crisper_l` / `_r` (the drawer's lip), `<name>_crisper_l_box`
/ `_r_box` (the drawer).
extra/<name>_door_q (rad, + = open), extra/<name>_crisper_l_q, _r_q (m, + = out).
Constants of the door also give `bins`: [{name, centre, half}] in the DOOR BODY frame (the mount's axes at q = 0,
origin on the hinge axis = joint.pivot_world; it turns with the door), so a rubric can test "inside a bin" from the
handle's logged pose (the door's rotation = the handle frame's rotation from handle_pose0); `shelves` and `crispers` (interior boxes in the mount / drawer frames).

Numbers [V] read on the source, [A] listing / abstract, [V-cit] in a secondary source, [E] estimate, [D] derived:
* cabinet 30 x 67 x 28.5 in (0.762 x 1.70 x 0.72 m with the door): the common counter-depth bottom-freezer class
  (e.g. 30 in models are 29.5-30 in wide, 66-67.5 in high) [E: class dimensions, no single model opened]
* fresh-food door 0.75 m wide, 0.92 m high from 0.77 m, 70 mm thick with its liner; bins 110 mm deep [E]
* bottom freezer drawer to 0.74 m: the fresh-food compartment, and its crispers, start ~0.77 m above the floor (why
  a bottom-freezer: a top-freezer's crispers sit at ~0.3 m, out of a standing body's reach, source/feasibility.md) [E]
* door mass 11 kg with liner and bins, no food [E]; hinge friction 1.0 N m (a cam hinge holds the door where it is
  left beyond the self-close range) [E]; self-close cam 2.0 N m peak at 8 deg, none beyond 20 deg [E]
* gasket opening force at the handle: 40 N (refrigerator patents put the force to open at ~40-70 N, e.g. "a force of
  6 kgf" (US 11029078 background) [V-cit, U]; the safety ceiling for opening from inside is 66.7 N (16 CFR 1750.6) [V]).
  Modelled as the catch law with F_rated chosen so that F_rated x r_gasket = 40 N x the handle's radius [D]; decay
  length 6 mm (a magnetic gasket pulls the door in over the last ~1 cm) [E]
* handle: vertical bar 300 mm, 25 mm diameter, 50 mm projection (catalog appliance_door_handle) [E]
* crisper drawers 0.33 x 0.43 x 0.20 m, fronts 0.15 m behind the door line (clear of the door bins), travel 0.30 m, slide friction 4 N (the median drawer of Jain et al. 2010 is
  ~5-7.5 N to start; a plastic crisper on plastic runners, light) [V-cit / E], damping 5 N s/m [E], mass 1.2 kg [E]
"""
from __future__ import annotations

import math

import numpy as np

from ._a6kit import (DARK, GLASS, MOUNT_CONTACT, PROP_CONTACT, STEEL, WHITE, box, cyl, fixture_part, joint_xml,
                     mount_pose, _frame, _mat_quat, f, fv)
from .base import BuildContext, ObjectParts, register

FRIDGE = {
    "width": 0.762, "height": 1.70, "depth": 0.65, "wall": 0.04,
    "hinge_side": "right",
    "door_bottom": 0.77, "door_height": 0.92, "door_thickness": 0.07, "door_mass": 11.0, "door_gap": 0.006,
    "door_max_deg": 120.0, "door_frictionloss": 1.0, "door_damping": 0.5,
    "self_close_peak_Nm": 2.0, "self_close_peak_deg": 8.0, "self_close_end_deg": 20.0,
    "gasket_handle_N": 40.0, "gasket_lambda": 0.006, "gasket_gap0": 0.001,
    "bin_depth": 0.11, "bin_lip": 0.08, "bin_floors": [0.90, 1.18, 1.44], "bin_margin": 0.06,
    "bin_margin_free": 0.075,       # the bins stop short of the free edge so that they swing clear of the cabinet's
                                    # side wall: sqrt(rho^2 + y^2) < the opening's half-width from the hinge (geometry)
    "handle_length": 0.30, "handle_radius": 0.0125, "handle_projection": 0.05, "handle_z": 1.10, "handle_inset": 0.04,
    "shelf_z": [1.10, 1.36], "shelf_thickness": 0.006,
    "crisper_w": 0.33, "crisper_d": 0.43, "crisper_h": 0.20, "crisper_z": 0.79, "crisper_y0": 0.15,
    "crisper_travel": 0.30, "crisper_frictionloss": 4.0, "crisper_damping": 5.0, "crisper_mass": 1.2,
    "crisper_wall": 0.006,
}


@register("refrigerator")
def build_refrigerator(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**FRIDGE, **(params or {})}
    p0, q0 = mount_pose(ctx)
    W, H, D, t = d["width"], d["height"], d["depth"], d["wall"]
    s = 1.0 if d["hinge_side"] == "right" else -1.0        # hinge at x = s W/2
    zb, Hd, Td = d["door_bottom"], d["door_height"], d["door_thickness"]
    cab = [
        box(f"{name}_left", (-W / 2 + t / 2, D / 2, H / 2), (t / 2, D / 2, H / 2), rgba=WHITE),
        box(f"{name}_right", (W / 2 - t / 2, D / 2, H / 2), (t / 2, D / 2, H / 2), rgba=WHITE),
        box(f"{name}_back", (0, D - t / 2, H / 2), (W / 2 - t, t / 2, H / 2), rgba=WHITE),
        box(f"{name}_top", (0, D / 2, H - t / 2), (W / 2 - t, D / 2 - t / 2, t / 2), rgba=WHITE),
        box(f"{name}_divider", (0, D / 2, zb - 0.02), (W / 2 - t, D / 2 - t / 2, 0.02), rgba=WHITE),
        # the freezer drawer's front (closed; not operable here) fills the cabinet below the fresh-food compartment
        box(f"{name}_freezer", (0, D / 2 - 0.035, (zb - 0.04) / 2), (W / 2, D / 2 + 0.035, (zb - 0.04) / 2),
            rgba=WHITE),
    ]
    for k, z in enumerate(d["shelf_z"]):
        cab.append(box(f"{name}_shelf{k}", (0, 0.20 + (D - t - 0.20) / 2, z),
                       (W / 2 - t, (D - t - 0.20) / 2, d["shelf_thickness"] / 2), rgba=GLASS))
    # ---- the door: body origin on the hinge axis (x = s W/2, y = -Td: the outer front edge), z = 0
    piv = np.array([s * W / 2, -Td, 0.0])
    axis = np.array([0.0, 0.0, s])                         # + q swings the free edge toward -y (the subject)
    Wd = W - d["door_gap"]
    xs = -s                                                # door-frame x: toward the free edge = -s in the mount
    door_geoms = [box(f"{name}_door_panel", (xs * Wd / 2, Td / 2, zb + Hd / 2), (Wd / 2, Td / 2, Hd / 2),
                      PROP_CONTACT, WHITE, mass=d["door_mass"] * 0.8)]
    bins = []
    bd, lip, bm = d["bin_depth"], d["bin_lip"], d["bin_margin"]
    for k, zf in enumerate(d["bin_floors"]):
        x_lo, x_hi = bm, Wd - d["bin_margin_free"]         # along the door from the hinge
        xc = xs * (x_lo + x_hi) / 2
        hl = (x_hi - x_lo) / 2
        y_in = Td + bd                                     # the bin's front lip (inside the cabinet when closed)
        door_geoms += [
            box(f"{name}_bin{k}_floor", (xc, Td + bd / 2, zf - 0.003), (hl, bd / 2, 0.003), PROP_CONTACT, WHITE,
                mass=0.15),
            box(f"{name}_bin{k}_lip", (xc, y_in - 0.003, zf + lip / 2), (hl, 0.003, lip / 2), PROP_CONTACT, GLASS,
                mass=0.1),
            box(f"{name}_bin{k}_endh", (xs * (x_lo - 0.003), Td + bd / 2, zf + lip / 2), (0.003, bd / 2, lip / 2),
                PROP_CONTACT, WHITE, mass=0.03),
            box(f"{name}_bin{k}_endf", (xs * (x_hi + 0.003), Td + bd / 2, zf + lip / 2), (0.003, bd / 2, lip / 2),
                PROP_CONTACT, WHITE, mass=0.03),
        ]
        bins.append({"name": f"bin{k}", "centre": [float(xc), float(Td + bd / 2 - 0.003), float(zf + 0.115)],
                     "half": [float(hl), float(bd / 2 - 0.003), 0.125], "floor_z": float(zf),
                     "lip_top_z": float(zf + lip)})
    # handle: vertical bar near the free edge, on the outer face (y < 0 in the door frame)
    hx = xs * (Wd - d["handle_inset"])
    hz, hL, hr, hp = d["handle_z"], d["handle_length"], d["handle_radius"], d["handle_projection"]
    door_geoms += [
        cyl(f"{name}_door_post_lo", (hx, 0, hz - hL / 2 + 0.02), (hx, -hp, hz - hL / 2 + 0.02), 0.01, mass=0.05),
        cyl(f"{name}_door_post_hi", (hx, 0, hz + hL / 2 - 0.02), (hx, -hp, hz + hL / 2 - 0.02), 0.01, mass=0.05),
    ]
    hR = np.eye(3)                                         # handle frame: z up the bar, x toward the free edge
    if s < 0:
        hR = np.diag([-1.0, -1.0, 1.0])
    handle_body = (f'<body name="{name}_door_handle" pos="{fv([hx, -hp, hz - hL / 2])}" quat="{fv(_mat_quat(hR))}">'
                   f'<geom name="{name}_door_bar" type="cylinder" fromto="0 0 0 0 0 {f(hL)}" size="{f(hr)}" '
                   f'rgba="{STEEL}" {PROP_CONTACT} mass="0.3"/></body>')
    jd = f"{name}_door_hinge"
    r_g = Wd / 2
    r_h = Wd - d["handle_inset"]
    F_rated = d["gasket_handle_N"] * r_h / r_g
    model_door = {
        "catch": {"F_rated": float(F_rated), "gap_rated": float(d["gasket_gap0"]), "gap0": float(d["gasket_gap0"]),
                  "lam": float(d["gasket_lambda"]), "r": float(r_g)},
        "self_close": {"tau_peak": float(d["self_close_peak_Nm"]), "q_peak": math.radians(d["self_close_peak_deg"]),
                       "q_end": math.radians(d["self_close_end_deg"])},
    }
    door_body = (f'<body name="{name}_door" pos="{fv(piv)}">'
                 + joint_xml(jd, "hinge", axis, (0.0, math.radians(d["door_max_deg"])), d["door_frictionloss"],
                             d["door_damping"], stiffness=1.0, springref=0.0)
                 + "".join(door_geoms) + handle_body + "</body>")
    # ---- crisper drawers: slide toward -y, at the bottom of the fresh-food compartment
    cw, cdp, chh, cz, cy0, wt = (d["crisper_w"], d["crisper_d"], d["crisper_h"], d["crisper_z"], d["crisper_y0"],
                                 d["crisper_wall"])
    crisper_xml, crisper_consts, hooks = [], {}, []
    xcr = W / 2 - t - 0.005 - cw / 2
    for side, xc in (("l", -xcr), ("r", xcr)):
        cn = f"{name}_crisper_{side}"
        g = [box(f"{cn}_floor", (0, cdp / 2, wt / 2), (cw / 2, cdp / 2, wt / 2), PROP_CONTACT, GLASS, mass=0.4),
             box(f"{cn}_front", (0, wt / 2, chh / 2), (cw / 2, wt / 2, chh / 2), PROP_CONTACT, GLASS, mass=0.3),
             box(f"{cn}_back", (0, cdp - wt / 2, chh / 2), (cw / 2, wt / 2, chh / 2), PROP_CONTACT, GLASS, mass=0.2),
             box(f"{cn}_sidel", (-cw / 2 + wt / 2, cdp / 2, chh / 2), (wt / 2, cdp / 2, chh / 2), PROP_CONTACT, GLASS,
                 mass=0.15),
             box(f"{cn}_sider", (cw / 2 - wt / 2, cdp / 2, chh / 2), (wt / 2, cdp / 2, chh / 2), PROP_CONTACT, GLASS,
                 mass=0.15)]
        lipR = _frame(x_axis=[0, 1.0, 0], z_axis=[1.0, 0, 0])     # handle frame: z along the lip (+x)
        lip_pos = np.array([-cw / 2 + 0.03, -0.012, chh - 0.012])
        lip_body = (f'<body name="{cn}_lip" pos="{fv(lip_pos)}" quat="{fv(_mat_quat(lipR))}">'
                    f'<geom name="{cn}_lipbar" type="capsule" fromto="0 0 0 0 0 {f(cw - 0.06)}" size="0.008" '
                    f'rgba="{GLASS}" {PROP_CONTACT} mass="0.05"/></body>')
        jc = f"{cn}_slide"
        crisper_xml.append(f'<body name="{cn}" pos="{fv([xc, cy0, cz])}">'
                           + joint_xml(jc, "slide", (0, -1.0, 0), (0.0, d["crisper_travel"]),
                                       d["crisper_frictionloss"], d["crisper_damping"])
                           + "".join(g) + lip_body + "</body>")
        const, hook = fixture_part(
            cn, "drawer", p0, q0, handle_body=f"{cn}_lip",
            handle_pose_mount=(np.array([xc, cy0, cz]) + lip_pos, lipR),
            handle={"type": "bar", "radius": 0.008, "length": cw - 0.06, "projection": 0.012, "axis_local": [0, 0, 1],
                    "clearance": 0.012},
            joint={"name": jc, "type": "slide", "units": "m", "range": [0.0, d["crisper_travel"]], "q_closed": 0.0,
                   "frictionloss": d["crisper_frictionloss"], "damping": d["crisper_damping"], "stiffness": 0.0,
                   "direction": "out (toward the user)", "axis_mount": (0, -1.0, 0)},
            moving_entity=f"{cn}_box", moving_mass=d["crisper_mass"], mount_entity=name,
            mount_box_local=((0, D / 2, H / 2), (W / 2, D / 2, H / 2)), model={},
            refs=["jain2010", "estimate"], handle_mass=0.05)
        const["interior"] = {"frame": "drawer body at q = 0: origin on the front's bottom middle, y inward",
                             "centre_world_q0": [float(x) for x in p0 + np.array([xc, cy0 + cdp / 2, cz + chh / 2])],
                             "half": [float(cw / 2 - wt), float(cdp / 2 - wt), float(chh / 2)],
                             "floor_z": float(p0[2] + cz + wt)}
        crisper_consts[cn] = const
        hooks.append(hook)
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n' + "\n".join(cab) + "\n" + door_body + "\n"
           + "\n".join(crisper_xml) + "\n</body>")
    door_name = f"{name}_door"
    k_nominal = 1.0
    door_const, door_hook = fixture_part(
        door_name, "fridge_door", p0, q0, handle_body=f"{name}_door_handle",
        handle_pose_mount=(piv + np.array([hx, -hp, hz - hL / 2]), hR),
        handle={"type": "bar", "radius": hr, "length": hL, "projection": hp, "axis_local": [0, 0, 1],
                "clearance": hp - hr},
        joint={"name": jd, "type": "hinge", "units": "rad", "range": [0.0, math.radians(d["door_max_deg"])],
               "q_closed": 0.0, "frictionloss": d["door_frictionloss"], "damping": d["door_damping"],
               "stiffness": 0.0, "direction": "+ = opens toward the subject", "axis_mount": axis, "pivot_mount": piv},
        moving_entity=f"{door_name}_leaf", moving_mass=d["door_mass"], mount_entity=name,
        mount_box_local=((0, D / 2, H / 2), (W / 2, D / 2, H / 2)), model=model_door,
        refs=["us11029078_background", "cfr16_1750_6", "estimate"], k_real=0.0, ref_real=0.0, handle_mass=0.3)
    door_const.update({
        "door_frame": "the door BODY frame: the mount's axes at q = 0, origin on the hinge axis (pivot_world); it turns "
                      "with the door about the hinge axis (the bins are given in it)",
        "bins": bins, "door_width": float(Wd), "door_thickness": float(Td), "hinge_side": d["hinge_side"],
        "door_x_sign": float(xs), "gasket_F_rated_N": float(F_rated), "gasket_handle_N": float(d["gasket_handle_N"]),
    })
    top = {"refrigerator": {
        "entity": name, "pos": [float(x) for x in p0], "quat": [float(x) for x in q0], "width": W, "height": H,
        "depth": D, "door": door_name, "crispers": list(crisper_consts),
        "shelves": [{"z": float(p0[2] + z), "y_range": [float(p0[1] + 0.20), float(p0[1] + D - t)]}
                    for z in d["shelf_z"]],
        "compartment": {"x": [float(p0[0] - W / 2 + t), float(p0[0] + W / 2 - t)], "y": [float(p0[1]), float(p0[1] + D - t)],
                        "z": [float(p0[2] + zb), float(p0[2] + H - t)]},
        "params": {k: v for k, v in d.items()}}}
    consts = {door_name: door_const, **crisper_consts, "_top": top}
    # K's convention: the fixture's own name is its HANDLE entity; the moving part is <name>_leaf / <name>_box
    ents = {name: [name], door_name: [f"{name}_door_handle"], f"{door_name}_leaf": [door_name],
            **{cn: [f"{cn}_lip"] for cn in crisper_consts}, **{f"{cn}_box": [cn] for cn in crisper_consts}}
    frames = {door_name: f"{name}_door_handle", **{cn: f"{cn}_lip" for cn in crisper_consts}}
    return ObjectParts(name=name, worldbody=xml, entities=ents, object_frames=frames, constants=consts,
                       hooks=[door_hook, *hooks])
