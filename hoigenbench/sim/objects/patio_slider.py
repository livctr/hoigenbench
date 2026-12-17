"""`patio_slider`: a sliding glass patio door with a flip latch (ADL-047).

    - name: patio
      type: patio_slider
      pos: [0.0, 0.0, 0.0]            # floor point under the middle of the door unit, on the wall plane
      params: {}

What moves, and only by contact forces and gravity:
* the SLIDING PANEL (left half, interior track) on a slide joint along +x (toward the fixed right panel), from 0
  (closed against the left jamb) to `travel`; rolling resistance as Coulomb friction (frictionloss) + damping;
* the LATCH: a flip lever on the panel's left stile (hinge along y, through the panel). Its thumb tab points toward the
  handle; its hook reaches through the stile edge into a pocket of the left jamb, where an upturned tooth sits behind
  a keeper bar: pulling the panel open drives the tooth into the bar (locked). Flipping the tab UP swings the hook
  down and the tooth below the bar (unlocked, from `release_deg`, pure geometry); the lever stays where it is put
  (friction), as a real flip latch does. No hook code, no equality.
* static: the frame (jambs with the keeper, sill, head), the fixed right panel (exterior track), the wall either side.

Frames (mount): origin on the floor under the middle of the unit, on the wall plane; x to the subject's right, y away
from the subject (outside), z up. The subject stands inside (y < 0).

Logged objects (K fixture constants): `<name>` (the sliding panel's pull handle: z up the bar; joint = the slide,
extra/<name>_q in m, + = open) and `<name>_latch` (the latch tab: z along the tab; joint = the latch hinge,
extra/<name>_latch_q in rad, + = flipped up). Entities: `<name>` (handle), `<name>_panel` (sliding panel),
`<name>_latch` (lever: tab + hook), `<name>_frame` (frame, fixed panel, walls, keeper).

Numbers [V] read, [V-cit] secondary, [E] estimate, [D] derived:
* unit 72 x 80 in (1.83 x 2.03 m), two panels ~0.93 m wide, 40 mm thick (a "6-foot" two-panel patio door) [E: class]
* sliding panel 40 kg (double-glazed tempered glass ~20 kg/m2 x 1.86 m2 + frame) [E; catalog sliding_door_handle note
  "door ~40 kg"]
* rolling resistance 20 N Coulomb + 20 N s/m: a clean, adjusted door; certified products allow up to 25-30 lbf
  (111-133 N) to start and 15-20 lbf (67-89 N) to keep it moving (Pella 150 Series / Architect Series spec sheets,
  ASTM E2068 method) [V-cit], real doors need far less when maintained [E]
* travel 0.85 m [D: panel width minus the overlap]; the success 0.60 m is the row's criterion
* pull handle: 180 mm bar, 12 mm radius, 35 mm projection, its middle 0.98 m high (catalog sliding_door_handle) [E]
* latch tab 30 mm, 1.12 m high just above the handle; hook 45 mm with a 22 mm tooth, keeper bar 4 mm radius
  overlapping the tooth by 13 mm; release ~18 deg of a 60 deg throw [D: geometry; rig]; lever friction 0.05 N m (holds the tab where it is put) [E]
"""
from __future__ import annotations

import math

import numpy as np

from ._a6kit import (GLASS, MOUNT_CONTACT, PROP_CONTACT, STEEL, WHITE, box, capsule, cyl, fixture_part, joint_xml,
                     mount_pose, quat_to_mat, _frame, _mat_quat, f, fv)
from .base import BuildContext, ObjectParts, register

PATIO = {
    "width": 1.83, "height": 2.03, "panel_thickness": 0.04, "overlap": 0.03, "panel_mass": 40.0,
    "track_offset": 0.025, "sill": 0.02, "jamb": 0.035, "gap": 0.003,
    "frictionloss": 20.0, "damping": 20.0, "travel": 0.85,
    "handle_len": 0.18, "handle_radius": 0.012, "handle_projection": 0.035, "handle_z": 0.98, "handle_inset": 0.06,
    "latch_z": 1.12, "latch_axis_inset": 0.020, "tab_len": 0.030, "hook_len": 0.045, "tooth": 0.022,
    "keeper_r": 0.004, "latch_range_deg": 60.0, "latch_frictionloss": 0.05, "latch_damping": 0.002,
    "wall_extent": 1.0, "wall_thickness": 0.12, "wall_height": 2.40,
}


@register("patio_slider")
def build_patio_slider(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**PATIO, **(params or {})}
    p0, q0 = mount_pose(ctx)
    W, H, T, ov = d["width"], d["height"], d["panel_thickness"], d["overlap"]
    Wp = W / 2 + ov / 2                                    # each panel's width
    to, sill, J, g = d["track_offset"], d["sill"], d["jamb"], d["gap"]
    x_left = -W / 2                                        # the sliding panel's left edge when closed
    yi, ye = -to, +to                                      # interior / exterior track centres
    zc = d["latch_z"]
    ax_x = x_left + d["latch_axis_inset"]                  # latch hinge axis x (mount)
    hk, tooth, kr = d["hook_len"], d["tooth"], d["keeper_r"]
    jf = x_left - g                                        # left jamb face
    jb = jf - J
    pocket = hk + 0.012                                    # pocket depth beyond the hook's reach from the axis
    xpk = ax_x - pocket
    kx = ax_x - hk + 0.011                                 # keeper bar x: 4 mm on the +x side of the tooth
    kz = zc + tooth + kr - 0.013                           # keeper bar centre z: its bottom 13 mm below the tooth's top
    WT = d["wall_thickness"]

    def xb(nm, x0, x1, y0, y1, z0, z1, attrs=MOUNT_CONTACT, rgba=WHITE):
        lo, hi = (min(x0, x1), min(y0, y1), min(z0, z1)), (max(x0, x1), max(y0, y1), max(z0, z1))
        c = [(a + b) / 2 for a, b in zip(lo, hi)]
        h = [(b - a) / 2 for a, b in zip(lo, hi)]
        return box(f"{name}_{nm}", c, h, attrs, rgba)

    frame = [
        xb("sill", -W / 2 - J, W / 2 + J, -WT / 2, WT / 2, 0.0, sill, rgba=STEEL),
        xb("head", -W / 2 - J, W / 2 + J, -WT / 2, WT / 2, H, H + 0.07, rgba=STEEL),
        xb("jamb_r", W / 2, W / 2 + J, -WT / 2, WT / 2, sill, H, rgba=STEEL),
        xb("jamb_l_low", jb, jf, -WT / 2, WT / 2, sill, zc - 0.065, rgba=STEEL),
        xb("jamb_l_high", jb, jf, -WT / 2, WT / 2, zc + 0.05, H, rgba=STEEL),
        xb("jamb_l_back", jb, min(xpk, jf - 0.002), -WT / 2, WT / 2, zc - 0.065, zc + 0.05, rgba=STEEL),
        xb("fixed_panel", -ov / 2, W / 2, ye - T / 2, ye + T / 2, sill + 0.002, H - 0.002, rgba=GLASS),
        xb("wall_l", jb, jb - d["wall_extent"], -WT / 2, WT / 2, 0.0, d["wall_height"]),
        xb("wall_r", W / 2 + J, W / 2 + J + d["wall_extent"], -WT / 2, WT / 2, 0.0, d["wall_height"]),
        xb("wall_over", jb, W / 2 + J, -WT / 2, WT / 2, H + 0.07, d["wall_height"]),
        f'<geom name="{name}_keeper" type="capsule" fromto="{fv([kx, yi - 0.015, kz])} {fv([kx, yi + 0.015, kz])}" '
        f'size="{f(kr)}" rgba="{STEEL}" {MOUNT_CONTACT}/>',
    ]
    # ---- the sliding panel (body origin: its left edge, interior track, sill top), slide along +x
    pz0 = sill + 0.002
    Hp = H - 0.01 - pz0
    panel = box(f"{name}_panel_glass", (Wp / 2, 0, Hp / 2), (Wp / 2, T / 2, Hp / 2), PROP_CONTACT, GLASS,
                mass=d["panel_mass"])
    # pull handle on the interior face (y < 0), near the left stile
    hL, hr, hp = d["handle_len"], d["handle_radius"], d["handle_projection"]
    hx = d["handle_inset"]
    hz0 = d["handle_z"] - hL / 2 - pz0
    posts = [cyl(f"{name}_hpost_lo", (hx, -T / 2, hz0 + 0.015), (hx, -T / 2 - hp, hz0 + 0.015), 0.008, mass=0.05),
             cyl(f"{name}_hpost_hi", (hx, -T / 2, hz0 + hL - 0.015), (hx, -T / 2 - hp, hz0 + hL - 0.015), 0.008,
                 mass=0.05)]
    hR = np.eye(3)
    handle_body = (f'<body name="{name}_handle" pos="{fv([hx, -T / 2 - hp, hz0])}">'
                   f'<geom name="{name}_handle_bar" type="cylinder" fromto="0 0 0 0 0 {f(hL)}" size="{f(hr)}" '
                   f'rgba="{STEEL}" {PROP_CONTACT} mass="0.2"/></body>')
    # latch lever (child of the panel): hinge along -y at the stile; + q flips the tab (toward +x) UP
    la = np.array([ax_x - x_left, 0.0, zc - pz0])          # axis point in the panel frame
    tab = d["tab_len"]
    lever = [
        capsule(f"{name}_latch_tab", (0.006, -T / 2 - 0.012, 0), (tab, -T / 2 - 0.012, 0), 0.005, mass=0.01),
        capsule(f"{name}_latch_spindle", (0.0, -T / 2 - 0.012, 0), (0.0, 0.0, 0), 0.004, mass=0.005),
        capsule(f"{name}_latch_arm", (-0.010, 0, 0), (-hk, 0, 0), 0.003, mass=0.005),
        capsule(f"{name}_latch_tooth", (-hk, 0, 0), (-hk, 0, tooth), 0.003, mass=0.002),
    ]
    jl = f"{name}_latch_hinge"
    tabR = _frame(x_axis=[0, 0, 1.0], z_axis=[1.0, 0, 0])
    tab_body = (f'<body name="{name}_latch" pos="{fv(la)}">'
                + joint_xml(jl, "hinge", (0, -1.0, 0), (0.0, math.radians(d["latch_range_deg"])),
                            d["latch_frictionloss"], d["latch_damping"], armature=1e-4)
                + "".join(lever)
                + f'<body name="{name}_latch_tabframe" pos="{fv([0.006, -T / 2 - 0.012, 0])}" '
                  f'quat="{fv(_mat_quat(tabR))}"><geom name="{name}_latch_tabmark" type="sphere" size="0.001" '
                  f'contype="0" conaffinity="0" group="3" mass="0.0001"/></body>'
                + "</body>")
    js = f"{name}_slide"
    panel_body = (f'<body name="{name}_panel" pos="{fv([x_left, yi, pz0])}">'
                  + joint_xml(js, "slide", (1.0, 0, 0), (0.0, d["travel"]), d["frictionloss"], d["damping"])
                  + panel + "".join(posts) + handle_body + tab_body + "</body>")
    xml = (f'<body name="{name}_frame" pos="{fv(p0)}" quat="{fv(q0)}">\n' + "\n".join(frame) + "\n" + panel_body
           + "\n</body>")
    # ---- release angle (geometry): the tooth's top corner drops below the keeper bar's bottom
    rel = None
    for k in range(0, 601):
        th = math.radians(k * 0.1)
        x, z = -hk, tooth + 0.003
        zr = x * math.sin(th) + z * math.cos(th)          # rotation about -y: z' = x sin + z cos
        if zr + 0.0005 < (kz - (zc)) - kr and rel is None:
            rel = k * 0.1
            break
    panel_origin = np.array([x_left, yi, pz0])
    handle_mount = panel_origin + np.array([hx, -T / 2 - hp, hz0])
    c_door, hook_door = fixture_part(
        name, "sliding_door", p0, q0, handle_body=f"{name}_handle", handle_pose_mount=(handle_mount, hR),
        handle={"type": "bar", "radius": hr, "length": hL, "projection": hp, "axis_local": [0, 0, 1],
                "clearance": hp - hr},
        joint={"name": js, "type": "slide", "units": "m", "range": [0.0, d["travel"]], "q_closed": 0.0,
               "frictionloss": d["frictionloss"], "damping": d["damping"], "stiffness": 0.0,
               "direction": "+ = opens (toward the subject's right)", "axis_mount": (1.0, 0, 0)},
        moving_entity=f"{name}_panel", moving_mass=d["panel_mass"], mount_entity=f"{name}_frame",
        mount_box_local=((0, 0, H / 2), (W / 2, WT / 2, H / 2)), model={},
        refs=["pella_spec_sheets", "astm_e2068", "estimate"], handle_mass=0.2)
    c_door.update({"kind": "sliding_door", "latch": f"{name}_latch", "open_success_m": 0.60,
                   "panel_width": float(Wp), "params": {k: v for k, v in d.items()}})
    latch_mount = panel_origin + la + np.array([0.006, -T / 2 - 0.012, 0])
    c_latch, hook_latch = fixture_part(
        f"{name}_latch", "latch_lever", p0, q0, handle_body=f"{name}_latch_tabframe",
        handle_pose_mount=(latch_mount, tabR),
        handle={"type": "lever", "radius": 0.005, "length": tab, "projection": 0.012, "axis_local": [0, 0, 1],
                "clearance": 0.008},
        joint={"name": jl, "type": "hinge", "units": "rad", "range": [0.0, math.radians(d["latch_range_deg"])],
               "q_closed": 0.0, "frictionloss": d["latch_frictionloss"], "damping": d["latch_damping"],
               "stiffness": 0.0, "direction": "+ = tab flipped up (unlocked beyond release_deg)",
               "axis_mount": (0, -1.0, 0), "pivot_mount": panel_origin + la},
        moving_entity=f"{name}_latch", moving_mass=0.022, mount_entity=f"{name}_panel",
        mount_box_local=((0, 0, H / 2), (W / 2, WT / 2, H / 2)), model={}, refs=["geometry"], handle_mass=0.01)
    c_latch.update({"release_deg": float(rel if rel is not None else 15.0), "rides_on": name})
    ents = {f"{name}_frame": [f"{name}_frame"], f"{name}_panel": [f"{name}_panel"], name: [f"{name}_handle"],
            f"{name}_latch": [f"{name}_latch", f"{name}_latch_tabframe"]}
    return ObjectParts(name=name, worldbody=xml, entities=ents,
                       object_frames={name: f"{name}_handle", f"{name}_latch": f"{name}_latch_tabframe"},
                       constants={name: c_door, f"{name}_latch": c_latch}, hooks=[hook_door, hook_latch])
