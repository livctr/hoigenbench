"""`a23_front_door_locks`: the inside face of a closed front door with a deadbolt thumb turn and a chain door guard
(ADL-024 "Lock the front door for the night").

    - name: door
      type: a23_front_door_locks
      pos: [0.0, 0.0, 0.0]          # floor point under the middle of the closed leaf, on its INSIDE face (see Frames)
      params: {}

What moves, and only by contact forces and gravity (no hook applies any force; the hook only logs):
* the THUMB TURN (`<name>_turn`, logged object): a tab on a hinge normal to the door (axis +y), 0 = unlocked (tab
  vertical) to 90 deg = locked (tab horizontal; its top turned toward the latch edge, clockwise as the person sees it),
  hinge friction and end stops only. The deadbolt's BOLT (`<name>_bolt`, visual, inside the leaf) slides along +x
  and is coupled to the turn by a joint equality inside the object (bolt = k x turn, k = throw / 90 deg: a cam whose
  bolt reaches its full throw at the quarter turn). The coupling is a passive internal mechanism (the close_window cam
  pattern for internal couplings); the audit classifies it object-internal.
* the CHAIN (`<name>_chain`, entity): N rigid capsule links on ball joints hanging from a pin on the chain holder (on
  the casing beside the latch edge), and the KNOB (`<name>_knob`, logged object `chain_knob`) on a ball joint at its
  end: a head (the part that goes behind the track's lips), a neck (through the slot) and a collar (where the fingers
  hold it). The rigid-link chain is the stand-in for a cord / chain (triage ADL-024).
* the SLIDE TRACK (`<name>_track`, static, on the leaf): a back plate, a channel behind two lips that leave a slot for
  the neck, a closed end nearest the latch edge (the locked end) and an open entry window (the keyhole) at the other
  end. The head can get behind the lips only through the window; the knob then slides along the slot to the closed
  end. Pure geometry: nothing holds the knob there but the lips, the end wall and gravity on the chain.

The leaf is static (the door is closed and latched; the task never opens it): adaptation 1 of tasks/door_locks.

Frames (the mount): origin on the floor under the middle of the closed leaf, on its inside face; x to the subject's
right, y away from the subject (into the door), z up. Hinge edge at x = -W/2 (left), latch edge at x = +W/2.

Logged: objects `<name>` (the mount), `<name>_turn` (the turn body; frame = mount axes at q = 0, so its twist about
+y IS the turn angle), `chain_knob` (the knob; frame origin at the head's centre, z from the head toward the collar);
entities `<name>` (leaf, frame, wall, door knob, rose, chain holder), `<name>_track`, `<name>_turn` (turn + bolt),
`<name>_chain` (links), `chain_knob`. extra/<name>_turn_q (rad), extra/<name>_bolt_q (m), extra/<name>_knob_s (m,
the knob head's centre along the slot from the closed end, + toward the window), extra/<name>_knob_d (m, its depth in
front of the door face), extra/<name>_knob_z (m, its height off the slot's centre line).

Numbers [V] read on the source, [V-cit] in a listing / summary, [U] unverified, [E] estimate, [D] derived, [chosen]:
* leaf 36 x 80 x 1-3/4 in = 0.914 x 2.032 x 0.044 m (US exterior entry door, the standard listing size) [U]
* deadbolt: 1 in = 25.4 mm throw (residential deadbolts list a 1 in throw) [U]; backset 2-3/8 in = 60 mm [U]; the
  thumb turn 5-1/2 in = 140 mm above the 36 in = 0.914 m passage knob (handleset centre-to-centre spacing) [U]: 1.054 m,
  inside ADA 2010 309.4's 34-48 in = 0.865-1.22 m [V-cit, results/standing/README.md section 0]; the operating torque:
  ANSI/BHMA A156.40 (residential deadbolts) caps it at 9 lbf in = 1.02 N m [V-cit, the BHMA summary of A156.40-2020];
  a working deadbolt turns with far less: 0.22 N m of friction at the turn, the bolt's friction lumped into it (a
  friction on the bolt joint fought the soft cam equality and left the bolt 13 mm behind: lock_rig.py) [E];
  escutcheon 2-5/8 in = 67 mm diameter [U]; tab 38 x 12 x 18 mm (length x thickness x projection) [E]
* chain door guard (Ives 481, ANSI/BHMA A156.16): slide plate 3-3/8 x 1-7/16 in = 86 x 37 mm, chain 4-3/4 in =
  121 mm, chain holder 3/4 x 1-15/16 in = 19 x 49 mm [V-cit, vendor listings of the 481F15 / 481F716E]; the slot's
  travel 60 mm, the channel 5 mm deep behind 1.5 mm lips, a 7.5 mm slot, a 19 x 19 mm entry window, head 13 mm x
  3 mm, neck 6 mm, collar 9 mm x 6 mm [E: scaled to the plate]; height of the guard 1.29 m (installation guides put it
  a hand's width or more above the deadbolt, at chest height) [E]; chain mass 25 g, knob 6 g [E]; brass / steel on
  brass mu 0.3 (dry, 0.3-0.5 handbook range) [E]
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._a6kit import MOUNT_CONTACT, PROP_CONTACT, STEEL, WHITE, WOOD, box, capsule, cyl, f, fv, mount_pose, quat_to_mat
from .base import BuildContext, Hook, ObjectParts, register

DARK_BRASS = "0.62 0.52 0.30 1"
VISUAL = 'contype="0" conaffinity="0" group="1"'

DOOR_LOCKS = {
    "width": 0.914, "height": 2.032, "thickness": 0.044,          # [U] 36 x 80 x 1-3/4 in
    "gap": 0.003,                                                 # leaf-jamb gap [E] (as room_door)
    "wall_extent": 1.0, "wall_height": 2.40, "wall_thickness": 0.14,
    "knob_height": 0.914,                                         # passage knob, static [V-cit] ADA range / room_door
    "backset": 0.060,                                             # [U] 2-3/8 in
    "turn_height": 1.054,                                         # [U] 0.914 + 5-1/2 in
    "turn_range_deg": 90.0,                                       # quarter turn [U]
    "turn_frictionloss": 0.22,                                    # N m [E] incl. the bolt's (BHMA A156.40 cap 1.02 N m)
    "turn_damping": 0.005, "turn_armature": 2e-5,                 # [E]
    "turn_mass": 0.03,                                            # kg [E]
    "tab_half": [0.006, 0.009, 0.019],                            # m: thickness/2, projection/2, length/2 [E]
    "rose_radius": 0.0335, "rose_depth": 0.010,                   # [U] 2-5/8 in escutcheon, 10 mm proud [E]
    "bolt_throw": 0.0254,                                         # m [U] 1 in
    "bolt_frictionloss": 0.0,                                     # N: lumped into the turn's (a stiff cam; rig)
    "bolt_mass": 0.05,                                            # kg [E]
    # chain guard
    "guard_height": 1.29,                                         # m, the slot's centre line [E]
    "closed_end_from_edge": 0.020,                                # m, the slot's closed end in from the latch edge [E]
    "slot_travel": 0.060,                                         # m, closed end -> window centre [E]
    "plate_t": 0.0015, "channel_depth": 0.005, "lip_t": 0.0015,   # m [E]
    "slot_half": 0.00375, "channel_half": 0.0095, "rail_t": 0.002, # m: half slot, half channel (= half window) [E]
    "window_half": 0.0095, "plate_half_z": 0.0185, "plate_len": 0.086,   # m [V-cit] 86 x 37 mm plate
    "holder_from_edge": 0.030,                                    # m, the chain pin beyond the latch edge [E]
    "holder_half": [0.0095, 0.006, 0.0245],                       # m [V-cit] 19 x 49 mm holder, 12 mm proud [E]
    "chain_length": 0.121,                                        # m [V-cit] 4-3/4 in
    "n_links": 5, "link_radius": 0.002, "chain_mass": 0.025,      # [E]
    "link_damping": 1e-3, "link_armature": 2e-6,                  # [E] (chosen for a stable 2 ms step); damping 2e-4 -> 1e-3
    #   scene fix (2026-11-15): free swing tau 3.6 s -> ~0.8 s (rig), a real chain settles in ~1 s [E]
    "head_r": 0.0065, "head_t": 0.003, "neck_r": 0.003, "neck_len": 0.0045,
    "collar_r": 0.0045, "collar_len": 0.006, "knob_mass": 0.006,  # [E]
    "mu": 0.3,                                                    # brass on brass / steel [E]
}


def geometry(params: dict | None = None) -> dict:
    """Derived positions (mount frame) shared by the builder, the rubric's constants and the rigs."""
    d = {**DOOR_LOCKS, **(params or {})}
    W = d["width"]
    xe = W / 2                                                   # latch edge
    g = {"d": d, "latch_x": xe}
    g["turn_axis_p"] = np.array([xe - d["backset"], -d["rose_depth"], d["turn_height"]])
    g["bolt_k"] = d["bolt_throw"] / math.radians(d["turn_range_deg"])
    zc = d["guard_height"]
    xc = xe - d["closed_end_from_edge"]                          # closed end (the slot's end, inside face of the wall)
    g["track_origin"] = np.array([xc, 0.0, zc])                  # on the door face
    g["track_s_axis"] = np.array([-1.0, 0.0, 0.0])               # + s from the closed end toward the window
    g["window_s"] = d["slot_travel"]
    t0 = d["plate_t"]
    g["channel_y"] = (-(t0 + d["channel_depth"]), -t0)           # the head's room behind the lips (y range)
    g["lip_y"] = (-(t0 + d["channel_depth"] + d["lip_t"]), -(t0 + d["channel_depth"]))
    g["pin"] = np.array([xe + d["gap"] + d["holder_from_edge"], -2 * d["holder_half"][1] - 0.003,
                         zc + d["holder_half"][2] - 0.008])
    g["link_len"] = d["chain_length"] / d["n_links"]
    # knob, hanging: its eye pin at the chain's end; the collar, neck and head below it (head lowest)
    g["knob_len"] = d["collar_len"] + d["neck_len"] + d["head_t"] / 2 + 0.003   # eye pin -> head centre
    return g


class DoorLocksLogHook(Hook):
    """Logs the turn angle, the bolt slide and the knob head's position in the track frame. Reads only; acts on nothing."""

    def __init__(self, name: str, origin_w, R_w, knob_body: str):
        self.name, self.origin, self.R, self.knob_body = name, np.asarray(origin_w, float), np.asarray(R_w, float), knob_body
        self.a_turn = self.a_bolt = self.b_knob = None

    def bind(self, model, data) -> None:
        import mujoco
        jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.a_turn = int(model.jnt_qposadr[jid(f"{self.name}_turn_hinge")])
        self.a_bolt = int(model.jnt_qposadr[jid(f"{self.name}_bolt_slide")])
        self.b_knob = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.knob_body))

    def extra(self, model, data) -> dict[str, Any]:
        p = self.R.T @ (np.asarray(data.xpos[self.b_knob]) - self.origin)     # track frame: (-x, y, z) of the mount
        return {f"{self.name}_turn_q": float(data.qpos[self.a_turn]), f"{self.name}_bolt_q": float(data.qpos[self.a_bolt]),
                f"{self.name}_knob_s": float(p[0]), f"{self.name}_knob_d": float(-p[1]), f"{self.name}_knob_z": float(p[2])}


@register("a23_front_door_locks")
def build_door_locks(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    g = geometry(params)
    d = g["d"]
    p0, q0 = mount_pose(ctx)
    R0 = quat_to_mat(q0)
    W, H, T, gp = d["width"], d["height"], d["thickness"], d["gap"]
    xe = g["latch_x"]
    WT, WE = d["wall_thickness"], d["wall_extent"]
    mu = d["mu"]
    metal = PROP_CONTACT.replace('friction="1 0.01 0.001"', f'friction="{f(mu)} 0.005 0.0001"')
    mount_metal = MOUNT_CONTACT.replace('friction="1.0 0.005 0.0001"', f'friction="{f(mu)} 0.005 0.0001"')
    assert metal != PROP_CONTACT and mount_metal != MOUNT_CONTACT

    def B(nm, lo, hi, attrs=MOUNT_CONTACT, rgba=WHITE):
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return box(f"{name}_{nm}", (lo + hi) / 2, (hi - lo) / 2, attrs, rgba)

    # ---- static: leaf, jambs, wall, passage knob, deadbolt rose, chain holder ------------------------------------
    stat = [
        B("leaf", [-W / 2, 0.0, 0.0], [W / 2, T, H], rgba=WOOD),
        B("jamb_hinge", [-W / 2 - gp - 0.02, 0.0, 0.0], [-W / 2 - gp, WT, H + gp]),
        B("jamb_latch", [W / 2 + gp, 0.0, 0.0], [W / 2 + gp + 0.02, WT, H + gp]),
        B("head", [-W / 2 - gp - 0.02, 0.0, H + gp], [W / 2 + gp + 0.02, WT, H + gp + 0.02]),
        B("wall_left", [-W / 2 - gp - 0.02 - WE, 0.0, 0.0], [-W / 2 - gp - 0.02, WT, d["wall_height"]]),
        B("wall_right", [W / 2 + gp + 0.02, 0.0, 0.0], [W / 2 + gp + 0.02 + WE, WT, d["wall_height"]]),
        B("wall_over", [-W / 2 - gp - 0.02, 0.0, H + gp + 0.02], [W / 2 + gp + 0.02, WT, d["wall_height"]]),
    ]
    xk, zk = xe - d["backset"], d["knob_height"]
    stat += [cyl(f"{name}_knob_rose", (xk, 0.0, zk), (xk, -0.008, zk), 0.028, MOUNT_CONTACT, STEEL),
             cyl(f"{name}_knob_shank", (xk, -0.008, zk), (xk, -0.040, zk), 0.010, MOUNT_CONTACT, STEEL),
             f'<geom name="{name}_knob_ball" type="sphere" pos="{fv([xk, -0.060, zk])}" size="0.028" rgba="{STEEL}" '
             f'{MOUNT_CONTACT}/>']
    ta = g["turn_axis_p"]
    stat.append(cyl(f"{name}_dead_rose", (ta[0], 0.0, ta[2]), (ta[0], -d["rose_depth"], ta[2]), d["rose_radius"],
                    MOUNT_CONTACT, STEEL))
    hh = d["holder_half"]
    hc = np.array([g["pin"][0], -hh[1], d["guard_height"]])
    stat.append(B("holder", hc - hh, hc + hh, mount_metal, DARK_BRASS))
    pz = g["pin"]
    stat.append(cyl(f"{name}_holder_pin", (pz[0], -2 * hh[1], pz[2]), (pz[0], pz[1] - 0.0005, pz[2]), 0.0018, VISUAL,
                    DARK_BRASS))
    # ---- the slide track (static child body: its own contact entity) ------------------------------------------------
    o = g["track_origin"]
    t0, cd, lt = d["plate_t"], d["channel_depth"], d["lip_t"]
    sh, ch, rt = d["slot_half"], d["channel_half"], d["rail_t"]
    wh, L = d["window_half"], d["slot_travel"]
    ycl, ylip = g["channel_y"], g["lip_y"]
    xs = lambda s: o[0] - s                                       # s -> mount x
    s_win0, s_win1 = L - wh, L + wh                               # the entry window's s range
    s_end_far = s_win1 + rt                                       # the far end wall's outer face
    s_plate_far = max(s_end_far, d["plate_len"] - rt)
    z = o[2]
    tr = [
        B("track_plate", [xs(-rt), -t0, z - d["plate_half_z"]], [xs(s_plate_far), 0.0, z + d["plate_half_z"]],
          mount_metal, DARK_BRASS),
        B("track_rail_hi", [xs(-rt), ylip[0], z + ch], [xs(s_end_far), -t0, z + ch + rt], mount_metal, DARK_BRASS),
        B("track_rail_lo", [xs(-rt), ylip[0], z - ch - rt], [xs(s_end_far), -t0, z - ch], mount_metal, DARK_BRASS),
        B("track_end_closed", [xs(-rt), ylip[0], z - ch], [xs(0.0), -t0, z + ch], mount_metal, DARK_BRASS),
        B("track_end_far", [xs(s_win1), ylip[0], z - ch], [xs(s_end_far), -t0, z + ch], mount_metal, DARK_BRASS),
        B("track_lip_hi", [xs(0.0), ylip[0], z + sh], [xs(s_win0), ylip[1], z + ch], mount_metal, DARK_BRASS),
        B("track_lip_lo", [xs(0.0), ylip[0], z - ch], [xs(s_win0), ylip[1], z - sh], mount_metal, DARK_BRASS),
    ]
    track_body = f'<body name="{name}_track" pos="0 0 0">' + "".join(tr) + "</body>"
    # ---- the thumb turn + the bolt (coupled by a joint equality) ---------------------------------------------------
    th = d["tab_half"]
    rng_t = math.radians(d["turn_range_deg"])
    turn_geoms = [
        cyl(f"{name}_turn_stem", (0, 0, 0), (0, -0.004, 0), 0.008, PROP_CONTACT, STEEL, mass=0.3 * d["turn_mass"]),
        box(f"{name}_turn_tab", (0.0, -0.004 - th[1], 0.0), th, PROP_CONTACT, STEEL, mass=0.7 * d["turn_mass"]),
    ]
    turn_body = (f'<body name="{name}_turn" pos="{fv(ta)}">'
                 f'<joint name="{name}_turn_hinge" type="hinge" axis="0 1 0" range="0 {f(rng_t)}" limited="true" '
                 f'frictionloss="{f(d["turn_frictionloss"])}" damping="{f(d["turn_damping"])}" '
                 f'armature="{f(d["turn_armature"])}" solreflimit="0.005 1" solimplimit="0.95 0.99 0.001"/>'
                 + "".join(turn_geoms) + "</body>")
    bt = d["bolt_throw"]
    bolt_body = (f'<body name="{name}_bolt" pos="{fv([xe - 0.030, T / 2, ta[2]])}">'
                 f'<joint name="{name}_bolt_slide" type="slide" axis="1 0 0" range="-0.002 {f(bt + 0.002)}" '
                 f'limited="true" frictionloss="{f(d["bolt_frictionloss"])}" damping="0.05" armature="0"/>'
                 f'<geom name="{name}_bolt_geom" type="box" pos="0.015 0 0" size="0.015 0.0095 0.0095" '
                 f'rgba="{STEEL}" {VISUAL} mass="{f(d["bolt_mass"])}"/></body>')
    equality = (f'<joint name="{name}_cam" joint1="{name}_bolt_slide" joint2="{name}_turn_hinge" '
                f'polycoef="0 {f(g["bolt_k"])} 0 0 0" solref="0.005 1" solimp="0.95 0.99 0.001"/>')
    # ---- the chain (nested link bodies on ball joints) and the knob --------------------------------------------------
    n, ll, rl = d["n_links"], g["link_len"], d["link_radius"]
    ml = d["chain_mass"] / n
    knob_attrs = metal
    kl = g["knob_len"]
    knob_body_name = f"{name}_knob"
    hr, ht, nr, nl, cr, cl = d["head_r"], d["head_t"], d["neck_r"], d["neck_len"], d["collar_r"], d["collar_len"]
    # knob frame: origin at the head's centre, z toward the collar (up while hanging): the body sits kl below the eye pin
    knob_geoms = (
        cyl(f"{name}_knob_head", (0, 0, -ht / 2), (0, 0, ht / 2), hr, knob_attrs, DARK_BRASS, mass=0.35 * d["knob_mass"])
        + cyl(f"{name}_knob_neck", (0, 0, ht / 2), (0, 0, ht / 2 + nl), nr, knob_attrs, DARK_BRASS,
              mass=0.15 * d["knob_mass"])
        + cyl(f"{name}_knob_collar", (0, 0, ht / 2 + nl), (0, 0, ht / 2 + nl + cl), cr, knob_attrs, DARK_BRASS,
              mass=0.4 * d["knob_mass"])
        + capsule(f"{name}_knob_eye", (0, 0, ht / 2 + nl + cl + 0.0005), (0, 0, kl - 0.0005), 0.0015, knob_attrs,
                  DARK_BRASS, mass=0.1 * d["knob_mass"]))
    jball = (lambda nm: f'<joint name="{nm}" type="ball" damping="{f(d["link_damping"])}" '
                        f'armature="{f(d["link_armature"])}"/>')
    # the knob's origin (head centre) sits kl below its eye pin, which is the last link's lower end (z = -ll)
    knob_xml = (f'<body name="{knob_body_name}" pos="0 0 {f(-ll - kl)}"><joint name="{name}_knob_ball" type="ball" '
                f'pos="0 0 {f(kl)}" damping="{f(d["link_damping"])}" armature="{f(d["link_armature"])}"/>'
                + knob_geoms + "</body>")
    inner = knob_xml
    for i in reversed(range(n)):
        gap = 0.0025
        lg = capsule(f"{name}_link{i}", (0, 0, -gap), (0, 0, -(ll - gap)), rl, metal, DARK_BRASS, mass=ml)
        pos = "0 0 0" if i == 0 else f"0 0 {f(-ll)}"
        inner = f'<body name="{name}_chain{i}" pos="{pos}">' + jball(f"{name}_chain{i}_ball") + lg + inner + "</body>"
    chain_xml = f'<body name="{name}_chainroot" pos="{fv(g["pin"])}">' + inner + "</body>"
    # ---- assemble ---------------------------------------------------------------------------------------------------
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n' + "\n".join(stat) + "\n" + track_body + "\n"
           + turn_body + "\n" + bolt_body + "\n" + chain_xml + "\n</body>")
    # ---- constants (world frame) --------------------------------------------------------------------------------------
    W_ = lambda v: [float(x) for x in (np.asarray(p0) + R0 @ np.asarray(v, float))]
    Wd = lambda v: [float(x) for x in (R0 @ np.asarray(v, float))]
    R_track = np.column_stack([R0 @ np.array([-1.0, 0, 0]), R0 @ np.array([0, 1.0, 0]), R0 @ np.array([0, 0, 1.0])])
    links = [f"{name}_chain{i}" for i in range(n)]
    turn_name, knob_name = f"{name}_turn", "chain_knob"
    track = {
        "origin_world": W_(o), "s_axis_world": Wd([-1.0, 0, 0]), "depth_axis_world": Wd([0, -1.0, 0]),
        "up_axis_world": Wd([0, 0, 1.0]),
        "frame_note": "track frame: s = along the slot from the closed end (+ toward the window), d = in front of "
                      "the door face (toward the person), z = up from the slot's centre line",
        "slot_travel_m": L, "window_s": [float(s_win0), float(s_win1)], "window_half_z": wh,
        "slot_half_z": sh, "channel_half_z": ch, "channel_d": [float(-ycl[1]), float(-ycl[0])],
        "lip_d": [float(-ylip[1]), float(-ylip[0])], "plate_len": d["plate_len"],
        "head_r": hr, "head_t": ht, "neck_r": nr, "neck_len": nl,
        "seated_note": "the head is behind the lips iff its centre's d lies in channel_d (minus head_t / 2) and |z| < "
                       "channel_half_z - head_r + tolerance; seated = that and s <= a few mm",
    }
    door_const = {
        "kind": "front_door_locks", "entity": name, "width": W, "height": H, "thickness": T,
        "mount": {"pos": [float(x) for x in p0], "quat": [float(x) for x in q0]},
        "face_normal_world": Wd([0, -1.0, 0]), "latch_edge_x_world": W_([xe, 0, 0])[0],
        "turn": {"object": turn_name, "entity": turn_name, "joint": f"{name}_turn_hinge", "units": "rad",
                 "axis_world": Wd([0, 1.0, 0]), "pivot_world": W_(ta), "range": [0.0, rng_t], "q_locked": rng_t,
                 "direction": "+ = the tab's top toward the latch edge (clockwise as the person sees it) = locking",
                 "frictionloss_Nm": d["turn_frictionloss"], "tab_half": list(th), "tab_centre_local": [0.0, -0.004 - th[1], 0.0],
                 "bhma_cap_Nm": 1.02},
        "bolt": {"joint": f"{name}_bolt_slide", "units": "m", "throw": bt, "k_m_per_rad": g["bolt_k"],
                 "coupling": f"joint equality {name}_cam: bolt = k x turn (object-internal cam)"},
        "track": track, "track_entity": f"{name}_track",
        "chain": {"entity": f"{name}_chain", "links": links, "length_m": d["chain_length"], "pin_world": W_(g["pin"]),
                  "knob_object": knob_name, "knob_len_m": kl},
        "extra_keys": [f"{name}_turn_q", f"{name}_bolt_q", f"{name}_knob_s", f"{name}_knob_d", f"{name}_knob_z"],
        "parts": [name, f"{name}_track", turn_name, f"{name}_bolt", f"{name}_chainroot", knob_body_name],
        "params": {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in d.items()},
        "refs": ["ives_481_listings", "bhma_a156_40_summary", "ada2010_309_4", "standard_entry_door_size"],
    }
    turn_const = {"kind": "thumb_turn", "entity": turn_name, "mass": d["turn_mass"], "aabb": [[-th[0], -0.004 - 2 * th[1], -th[2]],
                  [th[0], 0.0, th[2]]], "parts": [turn_name, f"{name}_bolt"], "up_axis": [0, 0, 1],
                  "frame": "the turn body: mount axes at q = 0; twist about the door normal (+y) = the turn angle"}
    knob_const = {"kind": "chain_knob", "entity": knob_name, "mass": d["knob_mass"],
                  "aabb": [[-hr, -hr, -ht / 2], [hr, hr, kl]], "radius": cr, "height": kl + ht / 2,
                  "parts": [knob_body_name], "up_axis": [0, 0, 1],
                  "frame": "origin at the head's centre, z from the head toward the collar / eye",
                  "grip_local_z": [float(ht / 2 + nl), float(ht / 2 + nl + cl)]}
    ents = {name: [name, f"{name}_chainroot"], f"{name}_track": [f"{name}_track"],
            turn_name: [turn_name, f"{name}_bolt"], f"{name}_chain": links, knob_name: [knob_body_name]}
    hook = DoorLocksLogHook(name, W_(o), R_track, knob_body_name)
    return ObjectParts(name=name, worldbody=xml, equality=equality, entities=ents,
                       object_frames={name: name, turn_name: turn_name, knob_name: knob_body_name},
                       constants={name: door_const, turn_name: turn_const, knob_name: knob_const}, hooks=[hook])
