"""dust_bookshelf reference plan (2026-11-23/24). Built in steps: reach, pull-out and a two-stage grip; then a fist
thumb, firmer in-tube grip and height seek; then a firm fist while dusting, measured-height seek, return on the
duster's axis, compliant insert / release and the idle hand kept on the lap.

A scripted policy on the public skill library (Reach, Hold, Lift, Carry, Release, Home) plus reference/_lib/pour.py
(bar_hook_shape, HookGrasp: the medium wrap on a bar) and two plan-local skills (DustPath, Insert). It reads only `info` /
`obs` and the policy's private kinematic copy (ctx.kin): no simulator state, hooks, welds, teleports or assist.

    python reference/run_ref.py dust_bookshelf reference/dust_bookshelf/plan.py runs/dust_bookshelf

Approach (right hand; the left stays on the lap, never commanded):
 1. Reach to the duster's handle above the holder tube and wrap it (Feix 3 medium wrap, thumb toward the head end),
    from the right-front (the palm facing left-forward, a handshake reach), lift it 11 cm straight up out of the tube.
 2. DustPath: ONE object-frame track (skills.motion.PoseTrack, overlapping min-jerk segments, so the strokes blend into
    each other) of the duster's pose: back from the bookcase while it tips over to the dusting attitude (head forward-left,
    30 deg down), in at the lower shelf's front, down onto the board, then the L1 rig's path v2l (from the authoring
    duster rig: left corner, front band, right end, pass in front of the items, two corridor passes
    between them; the rig's "panel" planner moves waypoints with the items of a perturbed start), back out, up, the same
    on the upper shelf, back out. The head's lowest point rides the board: while a stroke is on a shelf the height is
    not position-controlled but force-servoed on the measured duster-bookcase contact force (obs contacts) to PRESS_N.
    The duster is axisymmetric, so its turn about its own axis (SPIN) is free: it is chosen per shelf for the arm
    (plan-time IK probe).
 3. Carry it back upright over the holder, Insert: lower the handle straight down into the tube (the position integral
    is frozen once the handle's end is inside, so the hand does not lever it against the tube), let go, hand home.

Chosen constants: see the comments at each one. Dev knobs via env SP (json) only when DB_DEV=1; the official run uses the
DEFAULTS as written.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import pour as PL  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402   (writes plan_log.json to $HGB_ADL_LOG_DIR)
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.grasp import Hold, Release  # noqa: E402
from hoigenbench.skills.kin import DEFAULT_GROUPS, KeepOut, Pose  # noqa: E402
from hoigenbench.skills.reach import ArmDriver, Home, Reach, TrunkTo, obj_pose  # noqa: E402
from hoigenbench.skills.transport import Carry, Lift, _arm_setup  # noqa: E402

DEFAULTS = {
    "stop": "full",        # dev stage: "lift" | "low" | "dust" | "full"
    "corner": False,       # start at the rig's left-corner waypoint (path v2l) or without it (path v2: official start
                           # 74.7 % / band 24 of 32 on both shelves in the rig, feasibility.md s.9; at th -25 the corner
                           # is 11 mm out of reach on the lower shelf, probe p4)
    "az": -60.0,           # deg: the wrap's azimuth round the handle (the palm faces forward; probe p5: at th -30 the
                           # pick IK closes to 0.8 mm with ~20 deg of trunk lean; az -60: 2.4 mm, lean 27)
    "th": -25.0,           # deg: the hand turned about the palm normal on the handle = an OBLIQUE power grip (the handle
                           # runs from the hypothenar to the thumb-index web, as a person holds a hand duster / hammer).
                           # With the library's perpendicular wrap (th 0) the tool is at 90 deg to the forearm and NO
                           # dusting pose of path v2l is reachable (probe p2: 10-65 mm short at every waypoint and spin);
                           # the L1 reach check allowed grips tilted up to 40 deg (seated_reach.candidates). th -20: the
                           # lower shelf fails, -25: its left corner 11 mm short, -30: all reach with lean 0 (wrist
                           # ulnar 25 deg, pronation 73 on the lower shelf), -40: the pick fails (the forearm would
                           # have to come from under the table top) (probes p4 / p5)
    "T_reach": 2.8,        # s: the reach (0.6 m with a ~120 deg turn of the hand). At the library's automatic 2.13 s the
                           # wrist swung +-17 mm about its track at the end (c2 arm_trace) and the spread thumb struck
                           # the head from above 0.3 s before arrival (11 N), leaving the hand 10 mm high on the handle
    "stiff_out": 0.35,     # arm stiffness share while the handle's end is inside the tube (a compliant pull: the tube
                           # guides the duster; at full stiffness a few mm of sideways track error pressed it on the
                           # tube wall with 200-600 N and jammed it, c5-c8)
    "T_out": 1.3,          # s: the 11 cm pull out of the tube
    "nom": True,           # the reach's IK is pulled toward the goal's plan-time posture (NomReach)
    "ik_cont": 0.003,      # per rad^2: the library's per-tick IK continuity (opt-in; None = off)
    "h_grip": 0.132,       # m: the wrap's centre along the handle from its end (tube rim at 0.072; little finger ~1.5 cm
                           # over the rim, index below the head's start at 0.18)
    "lift": 0.11,          # m: straight up (rubric E3: the handle's end >= 9 cm up = above the 8 cm tube)
    "tilt": 30.0,          # deg: the duster tipped down while dusting (text; the rig's attitude)
    "press": 1.0,          # N: the head's force on the board (the rig's 1 N; rubric full <= 5 N)
    "kf": 0.012,           # m/s per N: height servo gain on the force error (0.004: p95 12-17 N on the lower shelf, w1 / w2)
    "v_seek": 0.06,        # m/s: the head comes down at this speed while it does not touch the board (w1: the track left
                           # it 18-29 mm over the board and the force servo alone closed 4 mm/s: no contact on 86 % of
                           # the lower shelf's strokes)
    "kh": 10.0,            # 1/s: while the head's lowest point (from the duster's measured pose) is more than h_on over the
                           # board it comes down at kh x gap + v_dn (at most v_seek); None = the earlier bang-bang seek (in a dev run the
                           # height offset swung -20 .. -47 mm with the arm's pose, a force spike threw the head up 8 mm
                           # in 0.1 s and it was in the air again for ~0.15 s: no contact on a third of the lower shelf)
    "h_on": 0.0015,        # m: at / under this height the head is "at the board" and only the force error acts
    "v_dn": 0.010,         # m/s: the press-down rate at the board without force
    "v_up": 0.030,         # m/s: the most a force spike may raise the head
    "idle_rest": True,     # IdleRest on the left arm (the hand stays on the lap while the trunk leans)
    "ins_soft": True,      # in the tube the insert is compliant like the pull-out (stiff_out, only the height integrated):
                           # at 0.9 the handle pressed the tube wall with 14-19 N on the way down (f1)
    "rel_kw": {"back_at": 1.0, "T": 0.8, "stiff_arm": 0.5},   # Release: the fingers open fully before the hand backs
                           # off, the arm soft (f1: the half-open hand dragged the handle against the tube, 22-32 N)
    "home": "ramp",        # "ramp" = Home(trunk=True, trunk_ramp=True, gate): f1's separate trunk_up + Home laid the hand
                           # on the table and the forearm into the trunk (285 N, hand 17 cm from home at the end)
    "T_home": 2.6,
    "home_back": 0.08,     # m: the second waypoint this far behind the rest pose (0.04: the middle fingertip still caught
                           # the table's edge for 0.18 s, 170 N, a finger joint 3.7 deg over its limit, m1 / m3)
    "linger": 0.8,         # s: the idle arm's rest servo runs on this long after the right hand is home
    "home_way": True,      # Home(withdraw = two wrist waypoints: up and back over the table's edge, then behind the rest
                           # pose; v_max 0.8 m/s). Without it the open hand came down with its fingertips still over the
                           # edge: the middle fingertip hooked on it (112 N) and the hand stopped 5.6 cm from home (k1)
    "rot_int": True,       # the orientation integral stays on while the head is on a board
    "extra": True,         # PATH_EXTRA after the rig's path
    "law": "cont",         # "cont" = gap term + force term in one law (c2 / c3: lower shelf 71 %, band 75-84 %); "sw" =
                           # proportional seek over the board, force term only at the board (63-70 %, the switch bounces)
    "early": True,         # the height servo starts on the way in, once the head is over the board (z2: first touch 0.4 s
                           # into the first stroke, the front-left cells missed)
    "stiff_dust": 1.0,    # arm stiffness share while the head is on a board (0.35: p95 9 N but the strokes' track is
                           # lost, 64 %, the mug pushed, z3; 0.2: 11 %, z4)
    "f_tau": 0.08,         # s: low-pass of the measured brushing force for the height servo
    "v": 0.30,             # m/s: peak stroke speed (the rig ran 0.25 m/s constant)
    "ov": 0.35,            # share of a stroke's time that the next stroke overlaps (blended corners, no stop-go)
    "psi_lo": 60.0, "psi_hi": 45.0,   # deg: (the duster's turn about its own axis while dusting) + (the wrap's azimuth),
                           # per shelf: the turn is free (axisymmetric tool) and chosen for the arm (probe p4: lower
                           # shelf reaches with lean 0 at 60-90, upper at 30-90); the plan subtracts the MEASURED
                           # azimuth of the wrist round the handle, so a grip that turned in the hand keeps the arm pose
    "fingers": {"index": (30.0, 115.0), "middle": (60.0, 105.0), "ring": (90.0, 118.0), "little": (88.0, 88.0)},
                           # deg (MCP flexion, curl) of each long finger at contact on the OBLIQUE handle: the handle
                           # lies under the index's proximal phalanx (its MCP stops at ~30 deg) and 3-4 cm proximal of
                           # the other knuckles, which flex fully and curl their tips round it. The library's uniform
                           # medium-wrap closure (90/93, 90/74, 90/95, 54/83) stalls the index on the handle and leaves
                           # middle / ring / little 2-5 cm off it (the first plan's thumb-index pinch: the duster turned
                           # out of it). Plan-time search on the private model: per finger
                           # the most links within 1 mm of the handle, none deeper than 2.5 mm
    "sq": (8.0, 12.0),     # deg (MCP, curl) past contact at a = 2 (the regulator's squeezed end)
    "hold_floor": 6.0,     # N per wrapping finger (the 1 N press at the head is a 0.16 N m torque in the fist). At 3 N
                           # the fist was in effect index + palm and the duster ROCKED in it under the brushing force
                           # (10-13 deg, i2): the head chattered on the board (p95 17-22 N) and the track's ends were
                           # missed (65-73 %); at 6 N: p95 5.6-6.2 N, 75-78 % (j1, k1). With firm_mass 1.6 on top: worse (k2)
    "firm_mass": 1.0,      # kg: the load the regulator plans for in the firm grip (F_goal ~25 N over palm, thumb and
                           # fingers; at 0.25 kg it held the finger efforts at ~1-2 N per finger whatever the posture, c13)
    "thumb": "wrap",       # the thumb's closed posture: "wrap" = a fist's thumb (THUMB_WRAP below): the thenar lies on the
                           # handle opposite the fingers (plan-time probe: Thumb1 0 mm at
                           # 173 deg from the fingers' mean normal), the tip over the middle finger. "side" (earlier plans)
                           # put the pad on the HEAD's lower tip (duster z 184-188): its normal runs along the tool,
                           # 90 deg +- a few from the fingers', and after the pull-out 38 deg (c14: the palm opposes, not
                           # the thumb; rubric grasp needs the thumb >= 90 deg)
    "grip_thumb": 0.3,     # the thumb's effort share while it travels round (at the hook shape's 0.05 it did not follow
                           # its path against its own passive stiffness: opposition 43 of 85 deg, run v2)
    "idle_slide": 0.0,     # m: the most the resting hand may slide forward along the thigh (0 = fixed on the lap)
    "idle_wrot": 0.5,      # the resting hand's orientation weight in its per-tick IK (library default 0.5)
    # R_dust's trunk from _lib/trunkramp (one held posture per shelf, found at plan time; the arm per tick on it).
    # With the free per-tick trunk the side bend reached 29 deg, rotation 34 deg, flexion swung 70 deg/s, and the idle
    # left arm folded onto the chest (98-113 N). Bounds: the default box (side bend 10, rotation 15 deg) misses the
    # lower shelf by 60 mm (E4 lost), so ONLY the side bend toward the shelf is widened to 20 deg (the
    # search then holds flex 0 / lat -20 / rot -7.5 from the rest posture; the lower shelf's plan-time arm error is
    # still 5-25 mm, absorbed by the height servo). The grid is the neighbourhood of that optimum (the full 294-point
    # grid gave the same posture, run t3, and took 100 s). None = the old free trunk.
    "tramp": {"lim": {"lat": [-20, 10]}, "grid": {"flex": [0, 8, 16], "lat": [-10, -15, -20], "rot": [0, -7.5, -15]}},
    "back": True,          # None | True | {"on", "T0", "first", plan kw}: R_back0 / R_back / R_insert on a planned trunk
    "jhome": {"retreat": None},   # None | {JointHome keywords}: R_home = _lib/jointhome (None = the library Home)
    "home_guard": None,    # None | True | {"margin"}: _lib/armguard round R_home
    "home_p": False,       # Home's first withdraw waypoint from the wrist as it is at the let-go
    "home_w1": None,       # None | [dx, dy, dz]: Home's first waypoint = rest wrist + (dx, dy), dz above the table
    "soft_home": None,     # None | True | {"join", "land_T", "bump"}: R_home lands in joint space
    "idle": None,          # None | "keep": trunk keep-outs for the idle left arm while dusting (UNTESTED default None: in
                           # w1 / w2 the lean pressed the left forearm on the hips, 10-30 N, and slid the left hand
                           # 12 cm onto the table's edge: M7 0, C3 0, M4 self-penetration)
    "thumb2": None,        # the firm grip's thumb if different
    "hold_mass": 1.0,      # kg: the load the in-tube grip plans for. At 0.25 the duster turned ~10 deg in the hand
                           # during the pull and the thenar left the handle (v3: thumb-rule grasp 5 % of the frames); at 1.0
                           # it turns 3 deg, holder <= 12 N, grasp 91 % (v4)
}
SP = {**DEFAULTS, **(json.loads(os.environ.get("SP", "{}")) if os.environ.get("DB_DEV") == "1" else {})}
g = lambda k: SP[k]  # noqa: E731

SIDE, DUSTER, HUTCH, HOLDER = "R", "duster", "hutch", "holder"
THUMBS = {"fist": (PL.THUMB_FIST, None), "side": (PL.THUMB_SIDE, PL.THUMB_SIDE_SQ)}
# Head-contact waypoints (bookcase frame x, world y for the front edge at 0.18, yaw deg left of +y): the L1 rig's path
# v2l (feasibility.md s.10), every one a reach.yaml contact or between two of them.
PATH_V2L = [(-0.199, 0.279, 45), (-0.185, 0.250, 55), (-0.185, 0.205, 55), (0.173, 0.190, 20), (0.173, 0.250, 20),
            (0.10, 0.25, 25), (-0.10, 0.245, 45), (-0.05, 0.29, 40), (0.06, 0.29, 30), (0.06, 0.335, 30),
            (-0.05, 0.335, 40)]
# On the way out of the corridor the head is DRAWN back over the front strip toward the left corner (toward the body:
# the head trails, the contact does not chatter) before it lifts: a second pass over the cells the first stroke's start
# and the pass in front of the items left out (c2 / c3: 71 % with 1-2 cells of margin)
PATH_EXTRA = [(-0.05, 0.245, 40), (-0.13, 0.20, 50)]
NOMINAL = {0: {"L": (-0.14, 0.33), "R": (0.15, 0.33)}, 1: {"L": (-0.14, 0.33), "R": (0.15, 0.33)}}
Y_OUT = 0.085              # m: the head's contact point this far in front of... (world y) when the head is out of the
                           # bookcase (front edge 0.18; the head's far end is 2.5 cm ahead of its contact point + 3.5 cm r)
BACK_Y = 0.15              # m: the upright duster comes this far back from the holder before it turns / after it is upright
                           # again (its head, r 3.5 cm, 12 cm in front of the bookcase's front edge)
HOVER = 0.015              # m: the head over the board when coming in / going out
MASS = 0.06                # kg (constants)


def parts(info):
    c = info["constants"]["objects"][DUSTER]
    hd = next(p for p in c["catalog_parts"] if p["role"] == "handle")
    he = next(p for p in c["catalog_parts"] if p["role"] == "head")
    handle = {"axis": [0.0, 0.0, 1.0], "centre": [0.0, 0.0, float(hd["pos"][2])], "length": 2 * float(hd["size"][1]),
              "radius": float(hd["size"][0])}
    return handle, (float(he["size"][0]), float(he["size"][2]), float(he["pos"][2]))


def low_offset(tilt_deg, a, c):
    """(forward, down) offset of the tipped head ellipsoid's lowest point from its centre (m)."""
    t = math.radians(tilt_deg)
    n_p, n_z = -math.cos(t), math.sin(t)
    s = math.sqrt(a * a * n_p * n_p + c * c * n_z * n_z)
    pp, pz = a * a * n_p / s, c * c * n_z / s
    return pp * math.sin(t) + pz * math.cos(t), -(pp * math.cos(t) - pz * math.sin(t))


def duster_pose(pt, yaw_deg, tilt_deg, spin_deg, head):
    """The duster's frame (origin at the handle's end, z up the handle) with the head's lowest point at pt, heading
    yaw_deg left of +y, tipped tilt_deg down, turned spin_deg about its own axis."""
    a_h, c_h, z_h = head
    y, t = math.radians(yaw_deg), math.radians(tilt_deg)
    h = np.array([-math.sin(y), math.cos(y), 0.0])
    a = h * math.cos(t) - np.array([0.0, 0.0, math.sin(t)])
    fwd, down = low_offset(tilt_deg, a_h, c_h)
    c = np.asarray(pt, float) - fwd * h + np.array([0.0, 0.0, down])
    x = np.cross([0.0, 0.0, 1.0], a)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(a, x), a], 1) @ PL.rot_about([0.0, 0.0, 1.0], math.radians(spin_deg))
    return c - z_h * a, R


def hutch_keep_outs(info, margin=0.006):
    hut = info["constants"]["objects"][HUTCH]
    x0, y0, W, D, b = float(hut["pos"][0]), float(hut["pos"][1]), float(hut["width"]), float(hut["depth"]), float(hut["board"])
    out = []
    for i, bd in enumerate(hut["boards"]):
        lo = np.array([x0 - W / 2, y0, float(bd["z_bottom_world"])])
        hi = np.array([x0 + W / 2, y0 + D, float(bd["z_top_world"])])
        out.append(KeepOut("box", ((lo + hi) / 2, (hi - lo) / 2), DEFAULT_GROUPS, margin, f"hutch_board{i}"))
    zb, zt = float(hut["boards"][0]["z_bottom_world"]), float(hut["boards"][-1]["z_top_world"])
    for sx, nm in ((-1, "hutch_side_l"), (1, "hutch_side_r")):
        lo = np.array([x0 + sx * W / 2 - (b if sx > 0 else 0.0), y0, zb])
        hi = lo + np.array([b, D, zt - zb])
        out.append(KeepOut("box", ((lo + hi) / 2, (hi - lo) / 2), DEFAULT_GROUPS, margin, nm))
    return out


def shelf_path(ctx, shelf, path=None):
    """The rig's panel planner: path v2l in world coordinates for this shelf; a waypoint within 11 cm of an item's
    nominal place moves with that item, except that corridor passes do not follow an item forward and the end passes do
    not follow an item away from their side panel (the panels do not move)."""
    hut = ctx.info["constants"]["objects"][HUTCH]
    zb = float(hut["boards"][shelf]["z_top_world"])
    hx, hy = float(hut["pos"][0]), float(hut["pos"][1]) - 0.18
    items = {}
    for n, c in ctx.info["constants"]["objects"].items():
        if n in (DUSTER, HUTCH, HOLDER) or c.get("kind") != "grasp_object":
            continue
        p = np.asarray(ctx.scene.obj(n).pos, float)
        if abs(p[2] - zb) <= 0.02:
            items["L" if p[0] < hx else "R"] = p[:2].copy()
    out = []
    for x, y, yaw in (PATH_V2L if path is None else path):
        q = np.array([x + hx, y + hy])
        if items:
            near = min(items, key=lambda k: math.hypot(x - NOMINAL[shelf][k][0], y - NOMINAL[shelf][k][1]))
            nx, ny = NOMINAL[shelf][near]
            if math.hypot(x - nx, y - ny) < 0.11:
                sh = items[near] - np.array([nx + hx, ny + hy])
                if y >= 0.28:
                    sh[1] = max(sh[1], 0.0)
                if x <= -0.17:
                    sh[0] = min(sh[0], 0.0)
                if x >= 0.17:
                    sh[0] = max(sh[0], 0.0)
                q = q + sh
        q[0] = float(np.clip(q[0], hx - 0.200, hx + 0.192))
        out.append((np.array([q[0], q[1], zb]), float(yaw)))
    return out


def oblique_fingers(hs, fingers, sq):
    """Per-finger closure of the hook shape for the oblique handle: each long finger's closure table is scaled to end at
    its own (MCP, curl) contact posture `fingers` (deg); squeezed = `sq` deg past it. The thumb is unchanged."""
    S = hs.side
    closed, squeezed, scale = dict(hs.q_closed), dict(hs.q_squeezed), {}
    for f, (mcp, curl) in fingers.items():
        for key, v, d in ((f"{S}_{f}_mcp_flex", mcp, sq[0]), (f"{S}_{f}_curl", curl, sq[1])):
            scale[key] = math.radians(v) / max(hs.q_closed[key], 1e-6)
            closed[key] = math.radians(v)
            squeezed[key] = math.radians(v + d)
    hs.options["_table"] = [(c, {k: v * scale.get(k, 1.0) for k, v in q.items()}) for c, q in hs.options["_table"]]
    hs.q_closed, hs.q_squeezed = closed, squeezed
    return hs


# The fist thumb's way round the handle (deg: CMC flexion, palmar abduction, opposition, MCP, IP): from the spread thumb
# UP (palmar abduction 60) and across over the curled fingers, then down onto them, the thenar on the handle. Joint-linear
# from the spread thumb to a fist the tip ran into the head / the index (plan-time probe: -6 mm) and stalled
# there as the earlier side thumb did. Along this path the thumb stays >= 15 mm clear of the duster until it comes down
# (q5); at the end the thenar (Thumb1) is on the handle at 173 deg from the fingers' mean normal, the tip over the middle
# finger; MCP 25 / IP 35 (hand v3 power window 35 / 45).
THUMB_WRAP = ((20.0, 60.0, 90.0, 0.0, 10.0), (65.0, 55.0, 90.0, 10.0, 20.0), (65.0, 35.0, 85.0, 25.0, 35.0))
THUMB_WRAP_SQ = (65.0, 28.0, 85.0, 30.0, 40.0)
THUMB_W = (0.0, 0.25, 0.5, 1.0)     # the path's knots in the thumb's closure share (it is over the fingers by half way)


def thumb_via(hs, pts, sq, n=21):
    """The hook shape's closure table re-sampled (n rows) with the thumb on the piecewise-linear joint path
    PL.THUMB_SPREAD -> pts[0] -> pts[1] -> pts[2] (closed); squeezed = sq."""
    S = hs.side
    tk = [f"{S}_{k}" for k in PL.THUMB_KEYS]
    knots = np.radians(np.array([PL.THUMB_SPREAD, *pts], float))
    grid = np.array([c for c, _ in hs.options["_table"]])
    tab = []
    for c in np.linspace(0.0, 1.0, n):
        q = {k: float(np.interp(c, grid, [r[k] for _, r in hs.options["_table"]])) for k in hs.q_pre}
        w = float(np.clip((c - PL.THUMB_FROM) / (1.0 - PL.THUMB_FROM), 0.0, 1.0))
        for j, k in enumerate(tk):
            q[k] = float(np.interp(w, THUMB_W, knots[:, j]))
        tab.append((float(c), q))
    hs.options["_table"] = tab
    hs.q_closed = {**hs.q_closed, **{k: float(v) for k, v in zip(tk, knots[-1])}}
    hs.q_squeezed = {**hs.q_squeezed, **{k: math.radians(v) for k, v in zip(tk, sq)}}
    return hs


def oblique(P, centre, th_deg):
    """The wrist pose P turned th_deg about its palm normal through `centre` (a point on the handle's axis)."""
    n = P.R @ np.array([0.0, 0.0, -1.0])
    Q = PL.rot_about(n, math.radians(th_deg))
    return Pose(centre + Q @ (P.p - centre), Q @ P.R)


def wrist_azimuth(p_o, R_o, p_w):
    """Azimuth (deg) of the wrist round the duster's axis, in the duster's frame."""
    r = np.asarray(R_o, float).T @ (np.asarray(p_w, float) - np.asarray(p_o, float))
    return math.degrees(math.atan2(r[1], r[0]))


class NomReach(Reach):
    """Reach whose per-tick IK is pulled toward the plan-time posture of its goal (one solve with restarts at the start),
    so the arm takes that posture's branch from the first tick: elbow out and up, the forearm clear of the table top.
    The library's warm-started per-tick solve changed branch twice on the way (c4: shoulder abduction 43 -> 53 -> 47 deg
    in 0.3 s, the wrist +-20 mm off its track, the thumb on the head); with IK continuity alone it kept the low-elbow
    branch and laid the forearm on the table (c5: 10-20 N, the hand 8 mm low)."""

    def start(self, ctx):
        super().start(ctx)
        from hoigenbench.skills.kin import TRUNK
        drv = ArmDriver.of(ctx, self.side)
        kin = ctx.kin
        try:
            kin.sync(ctx.obs["mj_qpos"])
            sol = kin.solve(self.side, self.G, trunk=self.trunk, keep_out=drv.keep_out, iters=150, restarts=True,
                            hand_q=self.shape.at(0.0))
            drv.q_nom = {k: float(v) for k, v in sol.targets.items() if k not in TRUNK and k.startswith(self.side + "_")}
            ctx.mark(skill=self.name, event="nom", err_mm=round(1e3 * float(sol.pos_err_m), 1),
                     q={k: round(math.degrees(v)) for k, v in drv.q_nom.items() if not any(
                         f in k for f in ("thumb", "index", "middle", "ring", "little"))})
        finally:
            kin.sync(ctx.obs["mj_qpos"])


FINGER_BODY = {"index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}


def fit_fingers(ctx, side, obj, base_q, pen_mm=2.5, near_mm=1.0, step=5):
    """Per long finger the (MCP, curl) posture (deg) that lays the most phalanges (proximal .. pad) within near_mm of
    `obj` with none deeper than pen_mm, ties to the more flexed one: a search on the policy's private kinematic model
    at the MEASURED hand and object poses (obs), as the plan-time search does."""
    import mujoco
    kin = ctx.kin
    m = kin.m
    S = "Right" if side == "R" else "Left"
    og = [i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name == obj]
    ft, out = np.zeros(6), {}
    try:
        kin.sync(ctx.obs["mj_qpos"])
        q0 = kin.d.qpos.copy()
        for f, fb in FINGER_BODY.items():
            gs = [i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith(f"{S}Hand{fb}")
                  and not m.body(m.geom_bodyid[i]).name.endswith(fb + "1")]
            best = None
            for mcp in range(0, 91, step):
                for curl in range(0, 126, step):
                    q = dict(base_q)
                    q[f"{side}_{f}_mcp_flex"], q[f"{side}_{f}_curl"] = math.radians(mcp), math.radians(curl)
                    kin.d.qpos[:] = q0
                    kin.set_commanded(q)
                    kin._fk()
                    per = {}
                    for i in gs:
                        b = int(m.geom_bodyid[i])
                        d = min(mujoco.mj_geomDistance(m, kin.d, i, j, 0.03, ft) for j in og)
                        per[b] = min(per.get(b, 9.9), d)
                    ds = list(per.values())
                    if min(ds) < -1e-3 * pen_mm:
                        continue
                    key = (sum(d <= 1e-3 * near_mm for d in ds), mcp + curl)
                    if best is None or key > best[0]:
                        best = (key, (float(mcp), float(curl)))
            if best is not None and best[0][0] >= 1:
                out[f] = best[1]
    finally:
        kin.sync(ctx.obs["mj_qpos"])
    return out


class FitHold(Hold):
    """Hold whose per-finger contact posture is fitted at its start to where the handle really lies in the hand
    (fit_fingers): the duster turns ~10 deg and slides ~8 mm in the light grip while it is pulled out of the tube, and
    a posture planned for the nominal pose then closes the ring / little fingers past the handle (c12)."""

    def start(self, ctx):
        fit = fit_fingers(ctx, self.side, self.obj, self.shape.at(1.0))
        fing = {**g("fingers"), **fit}
        self.shape = oblique_fingers(self.shape, fing, g("sq"))
        ctx.mark(skill="fit_hold", event="fit", fingers={k: list(v) for k, v in fit.items()})
        super().start(ctx)


class PullOut(Skill):
    """Lift the wrapped duster straight up out of the tube: an object-frame rise of dz in which only the HEIGHT error is
    integrated while the handle's end is inside the tube (the tube holds it sideways and upright; a hand that also
    servoed its tilt / xy there would lever it against the wall: run a1 wedged it at 300-400 N)."""
    name = "pull_out"

    def __init__(self, side, obj, dz, z_rim, T=1.0, timeout_s=4.0):
        self.side, self.obj, self.dz, self.z_rim, self.T, self.timeout_s = side, obj, dz, z_rim, T, timeout_s
        self.claims = (f"{side}_arm", "trunk")
        self.t_expected_end = None

    def start(self, ctx):
        drv, tr = _arm_setup(ctx, self.side, self.obj, True, self)
        p0, R0 = obj_pose(ctx, self.obj)
        # the per-tick IK is pulled toward the plan-time posture of the LIFTED pose (elbow up with the hand): warm-started
        # from the pick posture alone it raised the hand with the wrist and the trunk and pressed the forearm on the
        # table top (c11: 60-125 N, the lift stalled at 87 mm)
        drv.q_nom = PL.plan_nom(ctx, self.side, np.asarray(p0, float) + np.array([0.0, 0.0, self.dz]), R0, True) if g("nom") else None
        self.z0 = float(obj_pose(ctx, self.obj)[0][2])
        self.t_end = tr.add_delta(ctx.t, self.T, dp=np.array([0.0, 0.0, self.dz]), label="pull_out")
        self.t_expected_end = self.t_end

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        z = float(obj_pose(ctx, self.obj)[0][2])
        inside = z < self.z_rim + 0.005
        drv.int_mask_p = np.array([0.0, 0.0, 1.0]) if inside else None
        drv.int_rot = not inside
        drv.update(ctx)
        ctx.cmd.stiff(f"{self.side}_arm", float(g("stiff_out")) if inside else 1.0)
        if ctx.t >= self.t_end and z - self.z0 >= 0.85 * self.dz:
            ctx.mark(skill=self.name, event="out", dz_mm=round(1e3 * (z - self.z0), 1))
            return Status.DONE
        if ctx.t > self.t_end + 1.0:
            ctx.mark(skill=self.name, event="not_out", dz_mm=round(1e3 * (z - self.z0), 1))
            return Status.FAILED
        return Status.RUNNING

    def stop(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.int_mask_p, drv.int_rot, drv.q_nom = None, True, None


class DustPath(Skill):
    """One blended object-frame track of the held duster through both shelves (module docstring, step 2)."""
    name = "dust"

    def __init__(self, side, obj, head, az_nom, shelves=(0, 1), timeout_s=45.0):
        self.side, self.obj, self.head, self.shelves, self.timeout_s = side, obj, head, tuple(shelves), timeout_s
        self.az_nom = float(az_nom)            # wrist_azimuth of the planned wrap (deg)
        self.az = None                         # the wrist's azimuth round the handle (deg), measured at the start
        self.claims = (f"{side}_arm", "trunk")
        self.t_expected_end = None

    def _add(self, tr, t0, pose, T, label, rot_delay=0.0):
        p, R = pose
        if rot_delay > 0.0:
            t1 = tr.add(t0, T, p=p, label=label)
            tr.add(t0 + rot_delay, T - rot_delay, R=R, label=label + "_R")
            return t1
        return tr.add(t0, T, p=p, R=R, label=label)

    def start(self, ctx):
        drv, tr = _arm_setup(ctx, self.side, self.obj, True, self)
        drv.keep_out = list(drv.keep_out or []) + hutch_keep_outs(ctx.info)
        if g("idle"):                          # opt-in: the trunk may not lean the resting left arm into the lap / table
            drv.keep_out = drv.keep_out + ctx.kin.trunk_keep_outs(self.side, {"idle": g("idle"), "chair": True})
        p_o0, R_o0, p_w0, _ = drv.cap
        self.az = wrist_azimuth(p_o0, R_o0, p_w0)
        self.press0 = np.asarray(getattr(drv, "press", np.zeros(3)), float).copy()
        tilt, v, ov = float(g("tilt")), float(g("v")), float(g("ov"))
        hut = ctx.info["constants"]["objects"][HUTCH]
        y_out = float(hut["pos"][1]) - 0.18 + Y_OUT
        t = ctx.t
        self.windows = []                      # (t_on, t_off): the head is meant to be on a board
        self.zb = [float(hut["boards"][k]["z_top_world"]) for k in self.shelves]
        self.y_front = float(hut["pos"][1])
        # first straight back toward the body (upright), clear of the bookcase's right side panel (run b1: going
        # left at once, the upright head caught the panel's front edge and the duster was knocked out of the hand)
        p_now = tr.p_end.copy() + np.array([-0.04, -BACK_Y, 0.02])
        t = tr.add(t, 0.9, p=p_now, label="clear") - 0.35
        first = True
        for k in self.shelves:
            wps = shelf_path(ctx, k, PATH_V2L + (PATH_EXTRA if g("extra") else []))[(0 if g("corner") else 1):]
            spin = float(g("psi_lo") if k == 0 else g("psi_hi")) - float(g("az")) - (self.az - self.az_nom)
            P = lambda pt, yaw, dz=0.0, y=None: duster_pose(  # noqa: E731
                np.array([pt[0], pt[1] if y is None else y, pt[2] + dz]), yaw, tilt, spin, self.head)
            pt0, yaw0 = wps[0]
            # out in front of the shelf at the first waypoint's x, the head HOVER over the board's level
            pose = P(pt0, yaw0, HOVER, y_out)
            d = float(np.linalg.norm(pose[0] - p_now))
            T = max(1.2, 1.875 * d / 0.45)
            t_in = self._add(tr, t, pose, T, f"out{k}", rot_delay=0.25 * T if first else 0.0)
            first = False
            # in to the first waypoint, down onto the board
            pose = P(pt0, yaw0, HOVER)
            d = float(np.linalg.norm(pose[0] - tr.p_end))
            T = max(0.6, 1.875 * d / 0.40)
            t1 = self._add(tr, t_in - 0.3 * T, pose, T, f"in{k}")
            t1 = self._add(tr, t1 - 0.2, P(pt0, yaw0), 0.5, f"down{k}")
            t_on = t1 - 0.5                    # the height servo takes over as the head starts down
            if g("early"):                     # ... or already on the way in (step: once the head is over the board)
                t_on = t_in - 0.3 * T
            # the strokes
            prev = pt0
            for i, (pt, yaw) in enumerate(wps[1:], 1):
                d = float(np.linalg.norm(pt - prev))
                T = max(0.45, 1.875 * d / v)
                t1 = self._add(tr, t1 - (ov * T if i > 1 else 0.0), P(pt, yaw), T, f"s{k}_{i}")
                prev = pt
            t_off = t1
            self.windows.append((t_on, t_off))
            # up off the board and straight back out
            ptl, yawl = wps[-1]
            pose = P(ptl, yawl, HOVER, y_out)
            d = float(np.linalg.norm(pose[0] - tr.p_end))
            T = max(0.8, 1.875 * d / 0.40)
            t = self._add(tr, t1 - 0.1, pose, T, f"back{k}") - 0.35 * T
            p_now = pose[0]
        self.t_end = t + 0.35 * T
        self.t_expected_end = self.t_end
        self.zoff = 0.0
        self.Ff = 0.0
        self.latched = None
        self.contact = False
        ctx.mark(skill=self.name, event="plan", t_end=round(self.t_end, 2), az=round(self.az, 1),
                 windows=[[round(a, 2), round(b, 2)] for a, b in self.windows])
        self.tramp = None
        if g("tramp"):                         # the trunk solved at knots inside a box, rate-capped; the arm per tick
            from _lib import trunkramp as TRK
            o = dict(g("tramp")) if isinstance(g("tramp"), dict) else {}
            self.tramp = TRK.plan(ctx, self.side, drv.desired_wrist, ctx.t, self.t_end, keep_out=drv.keep_out,
                                  dt_knot=float(o.get("dt", 0.8)), limit_deg=o.get("lim"),
                                  rate_deg_s=float(o.get("rate", 10.0)), hold_end=bool(o.get("hold_end", False)),
                                  holds=None if o.get("chain") else TRK.split(self.windows, o.get("split", 1), float(o.get("gap_s", 1.0))),
                                  grid=o.get("grid"), n_hold=int(o.get("n", 10)), gap_mm=float(o.get("gap", 5.0)))
            drv.trunk = False

    def _force(self, ctx):
        tot = 0.0
        for c in ctx.obs["contacts"]:
            if {c["a"], c["b"]} == {self.obj, HUTCH}:
                tot += float(c["force"])
        return tot

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        t = ctx.t
        on = any(a <= t <= b for a, b in self.windows)
        if on and g("early"):                  # not before the head's lowest point is 2 cm inside the board's front edge
            p_o, R_o = obj_pose(ctx, self.obj)
            a = np.asarray(R_o, float)[:, 2]
            w = [a_ <= t <= b_ for a_, b_ in self.windows].index(True)
            if float(p_o[1] + self.head[2] * a[1]) >= self.y_front + 0.02:
                self.latched = w               # stays on for the rest of this shelf's window
            on = self.latched == w
        if on:
            F = self._force(ctx)
            self.Ff += (F - self.Ff) * min(1.0, ctx.dt / max(float(g("f_tau")), ctx.dt))
            F = self.Ff
            drv.int_mask_p = np.array([1.0, 1.0, 0.0])
            drv.int_rot = bool(g("rot_int"))
            # no contact yet: come down at v_seek; in contact: the height follows the force error
            if g("kh"):
                # the head's lowest point over the board, from the duster's measured pose (obs) and the scene constants
                p_o, R_o = obj_pose(ctx, self.obj)
                a = np.asarray(R_o, float)[:, 2]
                a_h, c_h, z_h = self.head
                h = float(p_o[2] + z_h * a[2] - math.sqrt(a_h ** 2 * (1 - a[2] ** 2) + c_h ** 2 * a[2] ** 2)) - self.zb[
                    [a_ <= t <= b_ for a_, b_ in self.windows].index(True)]
                if g("law") == "cont":             # one continuous law: gap term + force term (no switch at the board)
                    rate = float(np.clip(float(g("kf")) * (F - float(g("press"))) - float(g("kh")) * max(h, 0.0),
                                         -float(g("v_seek")), float(g("v_up"))))
                elif h > float(g("h_on")):         # clearly over the board: come down in proportion to the gap
                    rate = -min(float(g("v_seek")), float(g("kh")) * h + float(g("v_dn")))
                else:                              # at the board: the force error trims the height, slowly
                    rate = float(np.clip(float(g("kf")) * (F - float(g("press"))), -float(g("v_dn")), float(g("v_up"))))
            else:
                rate = -float(g("v_seek")) if F < 0.1 else float(g("kf")) * (F - float(g("press")))
            self.zoff = float(np.clip(self.zoff + rate * ctx.dt, -0.05, 0.02))
            if ctx.log is not None and int(round(t * 60)) % 6 == 0:
                ctx.mark(skill=self.name, event="F", F=round(F, 2), zoff_mm=round(1e3 * self.zoff, 1))
        else:
            drv.int_mask_p = None
            drv.int_rot = True
            self.zoff *= max(0.0, 1.0 - 8.0 * ctx.dt)
        drv.press = self.press0 + np.array([0.0, 0.0, self.zoff])
        if self.tramp is not None:
            self.tramp.apply(ctx, drv)
        drv.update(ctx)
        if self.tramp is not None:
            self.tramp.apply(ctx, drv)
        ctx.cmd.stiff(f"{self.side}_arm", float(g("stiff_dust")) if on else 1.0)
        if t >= self.t_end:
            drv.press = self.press0
            drv.int_mask_p = None
            return Status.DONE
        return Status.RUNNING

    def stop(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.press = self.press0
        drv.int_mask_p = None
        drv.int_rot = True


def _insert_stop(self, ctx):
    drv = ArmDriver.of(ctx, self.side)
    drv.int_mask_p, drv.int_rot = None, True


class AxisCarry(Carry):
    """Carry of an axisymmetric tool whose ARRIVAL is judged on its axis only: the goal frame's turn about the tool's own
    axis is re-read from the measured pose before the library's check. The duster turns a few degrees about its handle in
    the fist and the wrist stops short of the chosen turn (x2: axis 1.5 deg from upright, origin 0.0 mm from the tube's
    axis, but 12 deg of turn about the handle: 'not arrived'); that turn does not matter to the tube."""

    def step(self, ctx):
        if getattr(self, "t_end", None) is not None and ctx.t >= self.t_end:
            _, R = obj_pose(ctx, self.obj)
            Rg = np.asarray(self.GR, float)
            x = np.asarray(R, float)[:, 0] - Rg[:, 2] * float(Rg[:, 2] @ np.asarray(R, float)[:, 0])
            if float(np.linalg.norm(x)) > 1e-6:
                x /= np.linalg.norm(x)
                self.GR = np.stack([x, np.cross(Rg[:, 2], x), Rg[:, 2]], 1)
        return super().step(ctx)


class Insert(Skill):
    """Lower the upright duster straight down into the holder tube: an object-frame descent to the tube's floor; once
    the handle's end is `freeze_mm` inside the rim the position / rotation integrals are frozen (the tube guides it; the
    hand does not lever it against the wall). DONE when the handle's end is within 2 mm of the floor or the descent
    ended and it is still."""
    name = "insert"

    def __init__(self, side, obj, xy, z_floor, z_rim, T=1.3, freeze_mm=10.0, timeout_s=5.0):
        self.side, self.obj, self.xy, self.z_floor, self.z_rim, self.T = side, obj, np.asarray(xy, float), z_floor, z_rim, T
        self.freeze, self.timeout_s = 1e-3 * freeze_mm, timeout_s
        self.claims = (f"{side}_arm", "trunk")
        self.t_expected_end = None

    def start(self, ctx):
        drv, tr = _arm_setup(ctx, self.side, self.obj, True, self)
        self.t_end = tr.add(ctx.t, self.T, p=np.array([self.xy[0], self.xy[1], self.z_floor + 0.001]), label="insert")
        self.t_expected_end = self.t_end
        self.t_low = None

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        p, _ = obj_pose(ctx, self.obj)
        inside = p[2] < self.z_rim - self.freeze
        if inside:
            drv.int_mask_p = np.array([0.0, 0.0, 1.0]) if g("ins_soft") else np.zeros(3)
            drv.int_rot = False
        drv.update(ctx)
        ctx.cmd.stiff(f"{self.side}_arm", float(g("stiff_out")) if inside and g("ins_soft") else 0.9)
        if p[2] <= self.z_floor + 0.004 or ctx.t > self.t_end + 0.3:
            self.t_low = ctx.t if self.t_low is None else self.t_low
            if ctx.t - self.t_low >= 0.5:
                ctx.mark(skill=self.name, event="seated", z_mm=round(1e3 * (float(p[2]) - self.z_floor), 1),
                         xy_mm=round(1e3 * float(np.linalg.norm(p[:2] - self.xy)), 1))
                return Status.DONE
        return Status.RUNNING


Insert.stop = _insert_stop


def idle_names(ctx, side):
    from hoigenbench.skills.reach import group_members
    fing = ("thumb", "index", "middle", "ring", "little")
    return [n for n in group_members(ctx.info, f"{side}_arm") if not any(f in n for f in fing)]


class IdleRest(Skill):
    """The resting (left) hand STAYS on the lap while the trunk leans: every tick the idle arm's joints are solved (the
    trunk as measured, not a variable) for the wrist's world pose at the start, pulled toward the start posture, and
    written at a bounded rate. Uncommanded, the arm keeps its joint angles, so a 28 deg lean carries the hand 15-18 cm
    forward onto the table's edge (f1: M7 0, C3 0, forearm pinched on the hips at 65 N); a person lets the elbow fold."""
    name = "idle_rest"

    def __init__(self, side, P0=None, q0=None, rate_deg_s=60.0, timeout_s=1e6):
        self.side, self.rate, self.timeout_s = side, math.radians(rate_deg_s), timeout_s
        self.P0_arg, self.q0_arg = P0, q0      # the rest pose / posture at t = 0 (the skill starts after the pick)
        self.claims = (f"{side}_arm",)
        self.t_expected_end = None

    def start(self, ctx):
        from hoigenbench.skills.reach import body_keep_outs, commanded
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        self.P0 = kin.wrist(self.side) if self.P0_arg is None else self.P0_arg
        self.q = commanded(ctx, idle_names(ctx, self.side))
        self.q0 = dict(self.q) if self.q0_arg is None else dict(self.q0_arg)
        self.ko = body_keep_outs(ctx, self.side, other_arm=False)
        self.n = 0

    def step(self, ctx):
        from hoigenbench.skills.reach import write
        kin = ctx.kin
        self.n += 1
        if self.n % 2 == 0:                    # 30 Hz is enough for a resting arm
            try:
                kin.sync(ctx.obs["mj_qpos"])
                goal = self.P0
                if g("idle_slide"):            # the hand slides along the thigh when the shoulder comes down on it
                    d = np.asarray(self.P0.p, float) - np.asarray(kin.shoulder(self.side), float)
                    if not hasattr(self, "d0n"):
                        self.d0n, self.sl = float(np.linalg.norm(d)), 0.0
                    r2 = self.d0n ** 2 - d[0] ** 2 - d[2] ** 2
                    want = float(np.clip((math.sqrt(r2) if r2 > 0.0 else 0.0) - d[1], 0.0, float(g("idle_slide"))))
                    self.sl += float(np.clip(want - self.sl, -0.10 * 2 * ctx.dt, 0.10 * 2 * ctx.dt))
                    goal = Pose(np.asarray(self.P0.p, float) + np.array([0.0, self.sl, 0.0]), self.P0.R)
                sol = kin.solve(self.side, goal, trunk=False, q_nom=self.q0, iters=12, restarts=False,
                                keep_out=self.ko, w_rot=float(g("idle_wrot")))
                self.goal = {k: float(v) for k, v in sol.targets.items() if k in self.q}
                if self.n % 30 == 0 and ctx.log is not None:
                    ctx.mark(skill=self.name, event="ik", err_mm=round(1e3 * float(sol.pos_err_m), 1),
                             slide_mm=round(1e3 * float(getattr(self, "sl", 0.0)), 1))
            finally:
                kin.sync(ctx.obs["mj_qpos"])
        for k, v in getattr(self, "goal", {}).items():
            d = float(np.clip(v - self.q[k], -self.rate * ctx.dt, self.rate * ctx.dt))
            self.q[k] += d
        write(ctx, self.q)
        return Status.RUNNING


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.sync(ctx.obs["mj_qpos"])
        handle, head = parts(info)
        hol = info["constants"]["objects"][HOLDER]
        def shape(which):
            th_c, th_s = THUMBS[which if which != "wrap" else "fist"]
            h = PL.bar_hook_shape(ctx, SIDE, radius=handle["radius"], thumb_closed=th_c, thumb_squeezed=th_s,
                                  thumb_open=PL.THUMB_SPREAD)
            return thumb_via(h, THUMB_WRAP, THUMB_WRAP_SQ) if which == "wrap" else h

        hs = shape(g("thumb"))
        # the firm grip taken once the duster is out of the tube (per-finger closure on the oblique handle)
        hs_firm = oblique_fingers(shape(g("thumb2") or g("thumb")), g("fingers"), g("sq"))
        p_start, R_start = PL.obj_frame(ctx, DUSTER)
        xy_h = np.asarray(hol["pos"], float)[:2]
        z_floor, z_rim = float(hol["floor_z_world"]), float(hol["rim_z_world"])
        w0 = np.asarray(ctx.kin.wrist(SIDE).p, float)
        table_z = float(info["constants"]["table"]["z_top"])

        def grasp_pose(c):
            p, R = PL.obj_frame(c, DUSTER)
            P = hs.wrist_for(PL.bar_view(c, DUSTER, handle), region=(float(g("h_grip")), float(g("az"))))
            return oblique(P, p + R @ np.array([0.0, 0.0, float(g("h_grip"))]), float(g("th")))

        g0 = grasp_pose(ctx).p
        az_nom = wrist_azimuth(p_start, R_start, g0)

        def reach_via(c):                                    # up behind the table edge, then on (as water_plant)
            return np.array([w0[0] + 0.3 * (g0[0] - w0[0]), w0[1], table_z + 0.06])

        def over_holder(c):
            return Pose(np.array([xy_h[0], xy_h[1], z_rim + 0.03]), R_start)

        def before_holder(c):                                # upright in front of the holder, clear of the side panel
            return Pose(np.array([xy_h[0] - 0.04, xy_h[1] - BACK_Y, z_rim + 0.05]), R_start)

        seated = lambda c: c.blackboard.get("steps", {}).get("R_insert") == "done"   # noqa: E731
        lifted = lambda c: c.blackboard.get("steps", {}).get("R_lift") in ("done", "failed")  # noqa: E731
        hold_over = lambda c: c.blackboard.get("steps", {}).get("R_hold2") == "done"  # noqa: E731
        stop = g("stop")
        steps = [
            Step("R_reach", (NomReach if g("nom") else Reach)(SIDE, goal=grasp_pose, shape=hs, size=2 * handle["radius"], obj=DUSTER, trunk=True,
                                  upper_margin=0.01, via=reach_via, lift=0.0, forearm_clear=0.002, T=float(g("T_reach")),
                                  ik_cont=g("ik_cont")),
                 lane=SIDE),
            Step("R_grasp", PL.HookGrasp(SIDE, DUSTER, hs, grip_thumb=float(g("grip_thumb"))), lane=SIDE, after="R_reach", overlap_s=0.15),
            # in the tube: the light uniform wrap (in effect thumb + index + palm), which lets the duster align itself in
            # the tube while it is pulled out (a firm fist there levers it against the wall: run c1, holder 166 N)
            Step("R_hold", Hold(SIDE, DUSTER, hs, mass_kg=float(g("hold_mass")), lose_s=1e6, digit_floor_N=float(g("hold_floor")),
                                pull_in={"mcp": -0.1, "curl": 0.4}, ratio=2.0), lane=f"{SIDE}_hand", after="R_grasp",
                 until=lifted),
            Step("R_lift", PullOut(SIDE, DUSTER, float(g("lift")), z_rim, T=float(g("T_out"))), lane=SIDE, after="R_grasp"),
            # out of the tube: the fingers close round the handle one by one (the regrip a person makes after pulling a
            # tool out of a stand), each wrapping finger kept at >= hold_floor N
            Step("R_hold2", FitHold(SIDE, DUSTER, hs_firm, mass_kg=float(g("firm_mass")), lose_s=1e6, finish_T=0.5,
                                 digit_floor_N=float(g("hold_floor")), ratio=2.0), lane=f"{SIDE}_hand", after="R_lift",
                 until=seated),
        ]
        t_home = []

        def rest_over(c):
            if c.blackboard.get("steps", {}).get("R_home") in ("done", "failed"):
                t_home.append(c.t)
            return bool(t_home) and c.t - t_home[0] >= float(g("linger"))

        if g("idle_rest"):
            from hoigenbench.skills.reach import commanded
            steps.append(Step("L_rest", IdleRest("L", ctx.kin.wrist("L"), commanded(ctx, idle_names(ctx, "L"))), lane="L",
                              after="R_lift", until=rest_over))
        if stop != "lift":
            shelves = (0,) if stop == "low" else (0, 1)
            steps.append(Step("R_dust", DustPath(SIDE, DUSTER, head, az_nom, shelves=shelves), lane=SIDE, after="R_lift",
                              overlap_s=0.3))
        if stop == "full":
            bk = g("back")                        # the hand-over's trunk from _lib/trunkramp too (None = free trunk)
            if bk:
                from _lib import trunkramp as TRK
                bk = dict(bk) if isinstance(bk, dict) else {}
                on = bk.pop("on", ("R_back0", "R_back", "R_insert"))
                T0 = float(bk.pop("T0", 1.6))
                first = dict(bk.pop("first", {"prefer": "rest"}))

                def B(name, sk):
                    return TRK.Bounded(sk, **dict(bk, **(first if name == "R_back0" else {}))) if name in on else sk
            else:
                T0 = 1.6

                def B(name, sk):
                    return sk
            steps += [
                Step("R_back0", B("R_back0", Carry(SIDE, DUSTER, goal=before_holder, T=T0, trunk=True, tol_m=0.03, tol_deg=15.0,
                                                   free_yaw=True)), lane=SIDE, after="R_dust", overlap_s=0.3),
                Step("R_back", B("R_back", AxisCarry(SIDE, DUSTER, goal=over_holder, T=1.0, trunk=True, tol_m=0.004, tol_deg=4.0,
                                                     hold_T=0.2, free_yaw=True)), lane=SIDE, after="R_back0", overlap_s=0.3),
                # free_yaw: the upright duster's turn about its own axis is the arm's choice (x1: with the start's turn
                # as the goal the carry stopped 0.1 mm / 9.9 deg off and failed its 4 deg tolerance)
                Step("R_insert", B("R_insert", Insert(SIDE, DUSTER, xy_h, z_floor, z_rim)), lane=SIDE, after="R_back"),
                Step("R_release", Release(SIDE, DUSTER, hs, back_off=0.04, up=0.0, **dict(g("rel_kw"))), lane=SIDE,
                     after="R_insert", when=hold_over),
            ]
            if g("home") == "ramp":            # the trunk comes up on a ramp in step with the arm (opt-in)
                def home_way(c):                  # wrist waypoints: up and back over the edge, then well behind it
                    if g("home_p"):               # the wrist NOW (Home calls this with its model at the rest pose:
                        c.kin.sync(c.obs["mj_qpos"])  # the first waypoint lay behind the lap, 12 cm under the table top,
                        c.kin.set_commanded(c.cmd.targets)   # and the upper arm ran into the trunk on the way to it)
                    p = np.asarray(c.kin.wrist(SIDE).p, float)
                    if g("home_p"):
                        c.kin.sync(c.obs["mj_qpos"])
                    if g("home_w1"):              # a REACHABLE first waypoint (beside the rest pose, above the table)
                        d = g("home_w1")
                        return [[w0[0] + d[0], w0[1] + d[1], table_z + d[2]],
                                [w0[0] + 0.03, w0[1] - float(g("home_back")), table_z + 0.09]]
                    return [[p[0] - 0.04, p[1] - 0.12, p[2] + 0.05], [w0[0] + 0.03, w0[1] - float(g("home_back")), table_z + 0.09]]
                kw = {"withdraw": home_way, "v_max": 0.8} if g("home_way") else {}
                HomeC = Home
                if g("soft_home"):                # joint-space landing (_lib/softhome), no per-tick IK on the way down
                    from _lib.softhome import SoftHome as HomeC
                    kw.update(g("soft_home") if isinstance(g("soft_home"), dict) else {})
                hm = HomeC(SIDE, T=float(g("T_home")), lift_out=False, trunk=True, trunk_ramp=True, gate="R_release", **kw)
                if g("jhome") is not None:        # joint-space way home (_lib/jointhome), trunk at <= 10 deg/s per joint
                    from _lib import jointhome as JH
                    hm = JH.JointHome(SIDE, trunk=True, gate="R_release", **dict(g("jhome")))
                if g("home_guard"):               # upper arm / forearm kept off the trunk in Home's plan-time solves
                    from _lib import armguard as AG
                    hm = AG.Guarded(hm, **(g("home_guard") if isinstance(g("home_guard"), dict) else {}))
                steps.append(Step("R_home", hm, lane=SIDE, after="R_release"))
            else:
                steps += [
                    Step("trunk_up", TrunkTo(joints=("_flex", "_rot", "_lat"), T=1.5), lane="trunk", after="R_release"),
                    Step("R_home", Home(SIDE, T=2.2, lift_out=False), lane=SIDE, after="R_release", overlap_s=0.2),
                ]
        return Plan(*steps)
