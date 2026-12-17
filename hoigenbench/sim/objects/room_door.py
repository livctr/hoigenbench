"""`room_door`: an interior passage door in its frame, with a lever handle and a latch (ADL-007).

    - name: door
      type: room_door
      pos: [0.0, 0.0, 0.0]            # floor point under the middle of the closed door (its mid-plane), see Frames
      params: {}                      # defaults below (a 32 x 80 in hollow-core slab, hinge on the left, push to open)

What moves, and only by contact forces and gravity:
* the DOOR LEAF on a vertical hinge (butt hinges on the hinge edge), opening away from the subject (+y, "push side"),
  from 0 (closed) to a wall-mounted door stop at `stop_deg`; hinge friction and damping only (no closer);
* the LEVER on a horizontal spindle through the leaf (EN 1906 type: a return spring, a stop at `lever_range_deg`), with
  a second lever on the far face (same body), and the LATCH: a tongue fixed on the spindle that, at rest, reaches
  `latch_throw` past the leaf's latch edge into a pocket of the latch jamb (the strike). The pocket's faces stop the
  door both ways. Pressing the lever down turns the tongue about the spindle; its tip draws back toward the spindle
  by r (1 - cos q) and leaves the pocket at `release_deg` (pure geometry, computed below; no hook, no equality).
  Releasing the lever lets the spring return it; with the door open, nothing blocks it.
  The mechanism is a rotary-tongue latch, kinematically equivalent for opening to a mortise latch whose spring bolt
  is drawn in by the lever's cam (what a person feels: the lever must go most of its travel before the door moves).

Frames (the mount): origin on the floor under the middle of the closed leaf, on its mid-plane; x to the subject's
right, y away from the subject (through the doorway), z up. The subject stands on the push side (y < 0).

Logged: object `door` (the leaf; frame origin on the hinge axis at the floor, z up: its yaw IS the opening angle),
object `door_lever` (the push-side lever's grip: z along the grip from its root toward the free end, K's lever
convention), entities `door` (leaf, rose), `door_lever` (both levers, spindle, tongue), `door_frame` (jambs, head,
the wall either side). extra/door_q (rad, the hinge), extra/door_lever_q (rad, + = lever pushed down).

Numbers [V] read on the source, [A] listing / abstract, [E] estimate, [D] derived here:
* slab 32 x 80 in = 0.813 x 2.032 m, 1-3/8 in = 35 mm thick (US interior passage door; nominal sizes of the listings
  below) [V]
* mass 13.0 kg: hollow-core 32 x 80 slabs list 25 lb (Masonite lauan, dkhardware 8316321), 26.7 lb (Masonite flush,
  homedepot.ca 1000135666), 34 lb (JELD-WEN Monroe 2-panel, lowes 5014772543); their mean 28.6 lb = 13.0 kg [A]
* lever: 130 mm long, 19 mm grip, 68 mm projection, rose 52 mm (Hafele HUKP-0101-05 via fixtures.hafele_lever) [V];
  travel 40 deg (EN 1906:2012 3.28 note 1) [V]; return torque 0.5 N m at rest to 1.0 N m at the stop (K's estimates,
  below EN 1906's 1.5 N m ceiling for grades 1-2) [E]; spindle friction 0.2 N m (TUV SUD PSB 7191273309) [V];
  height of the spindle 0.914 m (36 in; ADA 2010 404.2.7 allows 0.865-1.22 m [V]; Jain et al. 2010's interior doors
  peak at 0.914 m [V], via fixtures.py)
* backset 60 mm (the spindle from the latch edge; 2-3/8 in = 60.3 mm is the US residential standard, ANSI/BHMA
  A156.2 tubular locks, not opened) [U]; latch throw 10 mm past the leaf edge, gap 3 mm leaf-jamb [E] (a 1/2 in
  latch bolt throw is the common residential value [U])
* hinge friction 0.4 N m [D]: three steel butt hinges, pin radius ~3 mm and knuckle bearing radius ~6 mm at mu 0.25
  (steel on steel, lubricated-to-dry range [E]) under the leaf's weight (128 N on the lowest knuckle face) and the
  couple 128 N x 0.41 m / 1.75 m = 30 N on the top and bottom pins: 0.25 x (0.006 x 128 + 0.003 x 2 x 30) = 0.24 N m,
  rounded up to 0.4 for paint / misalignment [E]. A person feels ~0.5 N at the latch edge; the code ceiling for
  interior doors without closers is 5 lbf = 22.2 N (ADA 2010 404.2.9, NFPA 101) [V-cit]; no measured value found.
* latch contact (tongue on the strike) mu 0.2: steel on steel, a greased latch (0.1-0.3 handbook range for
  lubricated steel, not opened) [E]. With the props' default mu 1.0 a 20 N push on the door locked the tongue in the
  strike against a 1.4 N m lever torque (door rig); a pre-loaded latch IS harder to
  draw in for people too, but not by that much.
* damping 0.2 N m s / rad [E]; door stop 95 deg (a wall-mounted rubber stop; chosen so that the 80 deg success angle
  is reachable and the leaf comes to rest against the stop) [chosen]
"""
from __future__ import annotations

import math

import numpy as np

from ._a6kit import (MOUNT_CONTACT, PROP_CONTACT, STEEL, WHITE, WOOD, box, capsule, cyl, fixture_part, joint_xml,
                     mount_pose, quat_to_mat, _frame, f, fv)
from .base import BuildContext, ObjectParts, register

ROOM_DOOR = {
    "width": 0.813, "height": 2.032, "thickness": 0.035, "mass": 13.0,
    "hinge_side": "left",            # the hinge on the subject's left; the lever near the right edge
    "gap": 0.003,                    # leaf-jamb gap at the latch and hinge edges [E]
    "stop_deg": 95.0,                # wall-mounted door stop [chosen]
    "hinge_frictionloss": 0.4,       # N m [D/E], see the docstring
    "hinge_damping": 0.2,            # N m s/rad [E]
    "lever_height": 0.914,           # m, spindle above the floor [V]
    "backset": 0.060,                # m [U]
    "lever_length": 0.130, "lever_grip_radius": 0.0095, "lever_projection": 0.068, "rose_radius": 0.026,   # [V]
    "lever_range_deg": 40.0,         # [V] EN 1906
    "lever_preload_Nm": 0.5, "lever_end_Nm": 1.0,                       # [E] (as fixtures.py)
    "lever_frictionloss": 0.2,       # N m [V] TUV
    "lever_damping": 0.005,          # N m s/rad [E] (as fixtures.py)
    "lever_mass": 0.15,              # kg, one lever [E] (catalog door_lever)
    "latch_throw": 0.010,            # m past the leaf edge [E]
    "tongue_radius": 0.005,          # m (the tongue is a 10 mm rod) [E]
    "pocket_half_height": 0.05,      # m, room for the tongue to swing inside the strike [chosen: geometry]
    "latch_mu": 0.2,                 # tongue-strike friction (steel on steel, greased) [E]
    "jamb": 0.025, "wall_thickness": 0.115, "wall_extent": 1.2, "wall_height": 2.40,
}


def _release_angle(d) -> float:
    """Lever angle (rad) at which the tongue's tip leaves the strike: r cos q + rho <= backset + gap."""
    r = d["backset"] + d["latch_throw"] - d["tongue_radius"]       # the tongue's end-cap centre from the spindle
    c = (d["backset"] + d["gap"] - d["tongue_radius"]) / r
    return math.acos(min(1.0, c))


@register("room_door")
def build_room_door(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**ROOM_DOOR, **(params or {})}
    p0, q0 = mount_pose(ctx)
    W, H, T, g = d["width"], d["height"], d["thickness"], d["gap"]
    s = -1.0 if d["hinge_side"] == "left" else 1.0       # hinge edge at x = s W/2; the latch edge at -s W/2
    xl = -s * W / 2                                      # latch edge x (mount frame)
    J, WT = d["jamb"], d["wall_thickness"]
    y0, y1 = -WT / 2, WT / 2
    zs = d["lever_height"]
    ph = d["pocket_half_height"]
    # ---- the frame (mount): hinge jamb, latch jamb with the strike pocket, head, wall either side
    xa = xl + (-s) * g                                   # latch-jamb face
    xb = xa + (-s) * J                                   # its back
    pk = d["latch_throw"] - g + 0.004                    # pocket depth: the tongue's reach + 4 mm clearance
    xp = xa + (-s) * pk
    ty = d["tongue_radius"] + 0.002                      # pocket half-width (2 mm play each side)

    latch_mount = MOUNT_CONTACT.replace('friction="1.0 0.005 0.0001"', f'friction="{f(d["latch_mu"])} 0.005 0.0001"')
    latch_prop = PROP_CONTACT.replace('friction="1 0.01 0.001"', f'friction="{f(d["latch_mu"])} 0.005 0.0001"')
    assert latch_mount != MOUNT_CONTACT and latch_prop != PROP_CONTACT

    def xbox(nm, xlo, xhi, ylo, yhi, zlo, zhi, attrs=MOUNT_CONTACT):
        lo, hi = min(xlo, xhi), max(xlo, xhi)
        return box(f"{name}_{nm}", ((lo + hi) / 2, (ylo + yhi) / 2, (zlo + zhi) / 2),
                   ((hi - lo) / 2, (yhi - ylo) / 2, (zhi - zlo) / 2), attrs, WOOD)

    hx = s * (W / 2 + g)                                 # hinge-jamb face
    frame = [
        xbox("jamb_hinge", hx, hx + s * J, y0, y1, 0.0, H + g),
        xbox("jamb_latch_low", xa, xb, y0, y1, 0.0, zs - ph),
        xbox("jamb_latch_high", xa, xb, y0, y1, zs + ph, H + g),
        xbox("strike_back", xp, xb, y0, y1, zs - ph, zs + ph, latch_mount),
        xbox("strike_near", xa, xp, y0, -ty, zs - ph, zs + ph, latch_mount),
        xbox("strike_far", xa, xp, ty, y1, zs - ph, zs + ph, latch_mount),
        xbox("head", -(W / 2 + g + J), W / 2 + g + J, y0, y1, H + g, H + g + J),
        xbox("wall_left", -(W / 2 + g + J), -(W / 2 + g + J + d["wall_extent"]), y0, y1, 0.0, d["wall_height"]),
        xbox("wall_right", W / 2 + g + J, W / 2 + g + J + d["wall_extent"], y0, y1, 0.0, d["wall_height"]),
        xbox("wall_over", -(W / 2 + g + J), W / 2 + g + J, y0, y1, H + g + J, d["wall_height"]),
    ]
    frame = [x.replace(f'rgba="{WOOD}"', f'rgba="{WHITE}"') if "wall" in x else x for x in frame]
    # ---- the leaf: body origin on the hinge axis (x = s W/2, y = +T/2: the knuckles on the far face), z = 0
    piv = np.array([s * W / 2, T / 2, 0.0])
    axis = np.array([0.0, 0.0, -s])                      # + q swings the latch edge toward +y
    leaf_c = np.array([-s * W / 2, -T / 2, H / 2])       # leaf centre in the leaf body frame
    leaf = box(f"{name}_leaf", leaf_c, (W / 2, T / 2, H / 2), PROP_CONTACT, WOOD, mass=d["mass"])
    rng_door = (0.0, math.radians(d["stop_deg"]))
    jdoor = f"{name}_hinge"
    # ---- the lever (child of the leaf): spindle at backset from the latch edge, through the leaf (y axis)
    xs = -s * (W / 2 - d["backset"])                     # spindle x in the mount frame
    spin = np.array([xs, 0.0, zs]) - piv                 # spindle in the leaf body frame
    rg, proj, L = d["lever_grip_radius"], d["lever_projection"], d["lever_length"]
    ya = T / 2 + (proj - rg)                             # the grip axis this far out of each face
    lev_axis = np.array([0.0, s, 0.0])                   # + q pushes the free end (toward the hinge, x sign s) down
    rng_lev = (0.0, math.radians(d["lever_range_deg"]))
    k = (d["lever_end_Nm"] - d["lever_preload_Nm"]) / rng_lev[1]
    ref = -d["lever_preload_Nm"] / k
    r0 = 0.012                                           # the grip starts 12 mm from the spindle
    glen = L - r0 - rg
    m1 = d["lever_mass"]
    rose = (f'<geom name="{name}_rose_near" type="cylinder" fromto="{fv(spin + [0, -T / 2, 0])} '
            f'{fv(spin + [0, -T / 2 - 0.008, 0])}" size="{f(d["rose_radius"])}" rgba="{STEEL}" {PROP_CONTACT} '
            f'mass="0.05"/>'
            f'<geom name="{name}_rose_far" type="cylinder" fromto="{fv(spin + [0, T / 2, 0])} '
            f'{fv(spin + [0, T / 2 + 0.008, 0])}" size="{f(d["rose_radius"])}" rgba="{STEEL}" {PROP_CONTACT} '
            f'mass="0.05"/>')
    tip = d["backset"] + d["latch_throw"] - d["tongue_radius"]
    lev = [
        cyl(f"{name}_shank_near", (0, -T / 2 - 0.008, 0), (0, -ya, 0), 0.009, mass=0.25 * m1),
        cyl(f"{name}_shank_far", (0, T / 2 + 0.008, 0), (0, ya, 0), 0.009, mass=0.25 * m1),
        capsule(f"{name}_grip_far", (s * r0, ya, 0), (s * (r0 + glen), ya, 0), rg, mass=0.75 * m1),
        capsule(f"{name}_tongue", (-s * 0.035, 0, 0), (-s * tip, 0, 0), d["tongue_radius"], attrs=latch_prop,
                mass=0.03),
    ]
    hR = _frame(x_axis=[0, 0, -1.0], z_axis=[s, 0, 0])   # grip frame: z toward the free end
    grip_body = (f'<body name="{name}_lever_grip" pos="{fv([s * r0, -ya, 0])}" quat="{fv(_mq(hR))}">'
                 f'<geom name="{name}_grip_near" type="capsule" fromto="0 0 0 0 0 {f(glen)}" size="{f(rg)}" '
                 f'rgba="{STEEL}" {PROP_CONTACT} mass="{f(0.75 * m1)}"/></body>')
    jlev = f"{name}_lever_hinge"
    lever_body = (f'<body name="{name}_lever" pos="{fv(spin)}">'
                  + joint_xml(jlev, "hinge", lev_axis, rng_lev, d["lever_frictionloss"], d["lever_damping"],
                              stiffness=k, springref=ref, armature=2e-4)
                  + "".join(lev) + grip_body + "</body>")
    leaf_body = (f'<body name="{name}_leaf" pos="{fv(piv)}">'
                 + joint_xml(jdoor, "hinge", axis, rng_door, d["hinge_frictionloss"], d["hinge_damping"],
                             armature=0.0)
                 + leaf + rose + lever_body + "</body>")
    xml = (f'<body name="{name}_frame" pos="{fv(p0)}" quat="{fv(q0)}">\n' + "\n".join(frame) + "\n" + leaf_body
           + "\n</body>")
    # ---- constants (world frame) ----------------------------------------------------------------------------------
    R0 = quat_to_mat(q0)
    rel = _release_angle(d)
    lever_name = f"{name}_lever"
    grip_mount = piv + spin + np.array([s * r0, -ya, 0.0])
    lever_const, lever_hook = fixture_part(
        lever_name, "lever", p0, q0, handle_body=f"{name}_lever_grip", handle_pose_mount=(grip_mount, hR),
        handle={"type": "lever", "radius": rg, "length": glen + rg, "projection": proj, "axis_local": [0, 0, 1],
                "clearance": proj - 2 * rg},
        joint={"name": jlev, "type": "hinge", "units": "rad", "range": [0.0, rng_lev[1]], "q_closed": 0.0,
               "frictionloss": d["lever_frictionloss"], "damping": d["lever_damping"], "stiffness": k,
               "springref": ref, "direction": "+ = free end pushed down", "axis_mount": lev_axis,
               "pivot_mount": piv + spin},
        moving_entity=lever_name, moving_mass=2 * m1 + 0.03, mount_entity=name,
        mount_box_local=(np.array([0.0, 0.0, H / 2]), (W / 2, T / 2, H / 2)),
        model={"return_spring": {"preload_Nm": d["lever_preload_Nm"], "end_Nm": d["lever_end_Nm"]}},
        refs=["en1906", "tuv_lever", "hafele_lever", "ada2010", "jain2010"], k_real=k, ref_real=ref,
        handle_mass=m1)
    lever_const["note"] = "the lever's pose at q = 0 holds with the door closed; it rides on the leaf when it opens"
    door_hook_const, door_hook = fixture_part(
        name, "room_door", p0, q0, handle_body=f"{name}_lever_grip", handle_pose_mount=(grip_mount, hR),
        handle=dict(lever_const["handle"]),
        joint={"name": jdoor, "type": "hinge", "units": "rad", "range": [0.0, rng_door[1]], "q_closed": 0.0,
               "frictionloss": d["hinge_frictionloss"], "damping": d["hinge_damping"], "stiffness": 0.0,
               "direction": "+ = opens away from the subject (push side)", "axis_mount": axis, "pivot_mount": piv},
        moving_entity=name, moving_mass=d["mass"], mount_entity=f"{name}_frame",
        mount_box_local=(np.array([0.0, 0.0, H / 2]), (W / 2 + g + J, WT / 2, H / 2)), model={},
        refs=["hollow_core_listings", "hinge_friction_derived"], handle_mass=d["mass"])
    door_const = dict(door_hook_const)
    door_const.update({
        "kind": "room_door", "width": W, "height": H, "thickness": T, "leaf_mass": d["mass"],
        "hinge_side": d["hinge_side"], "stop_deg": d["stop_deg"],
        "leaf_frame": "origin on the hinge axis at floor level; yaw about the hinge axis = opening angle",
        "push_face_normal_world": [float(x) for x in R0 @ np.array([0.0, -1.0, 0.0])],
        "latch_edge_world": [float(x) for x in p0 + R0 @ np.array([xl, 0.0, 0.0])],
        "lever": lever_name,
        "latch": {"type": "rotary tongue on the spindle", "throw_m": d["latch_throw"], "gap_m": g,
                  "backset_m": d["backset"], "release_deg": math.degrees(rel),
                  "lever_range_deg": d["lever_range_deg"]},
        "parts": [name, lever_name, f"{name}_frame"],
        "params": {k_: v for k_, v in d.items()},
    })
    ents = {f"{name}_frame": [f"{name}_frame"], name: [f"{name}_leaf"],
            lever_name: [f"{name}_lever", f"{name}_lever_grip"]}
    return ObjectParts(name=name, worldbody=xml, entities=ents,
                       object_frames={name: f"{name}_leaf", lever_name: f"{name}_lever_grip"},
                       constants={name: door_const, lever_name: lever_const}, hooks=[door_hook, lever_hook])


def _mq(R):
    from ._a6kit import _mat_quat
    return _mat_quat(R)
