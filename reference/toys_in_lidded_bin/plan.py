"""Reference plan for toys_in_lidded_bin (ADL-073) (2026-11-21). DEV.

Stage env S2_STAGE (development only; the official run uses the default "full"): "lid" (open + shut only),
"plush" / "block_a" / "block_b" (lid open, then that one toy), "blocks" (full without the plush), "toys", "full".
State: lid open + shut pass on body v4 (33.55). Blocks use _lib/pickplace.PinchPickPlace with
opt-ins: seek (servoed last 6 cm of the reach from the MEASURED pinch centre; open-loop knots landed 12-45 mm
off), via (block_b: the right hand goes from the lid over the box's right side), tip (block_a: thumb - index pinch).
block_b went in twice (29.8), block_a once (32.7); otherwise the 26 mm block slips out of the
two-point pinch in the first 0.7 s of the carry, and block_b's route pushes the open lid 64 -> 81 deg so the shut
misses it. The plush (whole-hand claw) uses _lib/claw.py; WrapShape / PlushPP below do not hold.

2026-11-23, still DEV: block_a's "slip" was the carry cutting through the box's left wall;
PinchPickPlace(mid_frac=0.15) (lift first, then across) puts it in (30.72). block_b: the two-via route is now the
default (lid stays at 64.7 deg; 29.62). Plush: _lib/claw.ClawPickPlace with a diagonal grip (ClawShape dz_thumb) and
a leaning approach (cap slant): lifted for the first time (E3), dropped 0.6 s into the carry.

2026-11-23: OFFICIAL 81.44 (E1-E9; all three toys in, lid shut; audit OK). Order: lid (R), block_b (R),
R home, block_a (L), L home with the trunk (L_mid), plush (L), L home, lid shut (R). Changes (each with its reason at
the constant): the plush claw's cap servo aims at the relative pose of the grasp that held (PLUSH_CAP servo_off); the
step after the plush waits for its release (plush_let_go: the executor's overlap start took the arm with the toy still
in the hand); the lid is shut with one flat-hand stroke from above / behind its edge (SHUT_MODE flat, FLAT_*).
Held-out starts h1-h5: 32.0 / 28.2 / 15.8 / 18.6 / 17.7 (the plan is tuned to the official start).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import drawer_door as dd  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import claw as CL  # noqa: E402
from _lib import leanreach as LR  # noqa: E402
from _lib import softhome as SH  # noqa: E402
from _lib import jointtakeoff as JT  # noqa: E402
from _lib import jointhome as JH  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.reach import Home, Reach, commanded  # noqa: E402

STAGE = os.environ.get("S2_STAGE", "full")
LID = "toy_box"
LID_OPEN = math.radians(float(os.environ.get("S2_LID_DEG", "64")))   # chosen: past the 60 deg the text needs, short of
                                                                     # the 95 deg stop so the edge stays within reach
# lifting hand: index and middle nearly straight (their tips under the lip), ring and little curled, thumb clear
LIFT_Q = {"R_index_mcp_flex": 0.15, "R_index_curl": 0.2, "R_middle_mcp_flex": 0.15, "R_middle_curl": 0.2,
          "R_ring_mcp_flex": 0.9, "R_ring_curl": 1.2, "R_little_mcp_flex": 0.9, "R_little_curl": 1.2,
          "R_index_mcp_abd": 0.0, "R_thumb_cmc_flex": 0.1, "R_thumb_cmc_abd": 0.6, "R_thumb_cmc_opp": 0.4,
          "R_thumb_mcp_flex": 0.15, "R_thumb_ip_flex": 0.15}
SHUT_Q = {"R_index_mcp_flex": 0.5, "R_index_curl": 1.5, "R_middle_mcp_flex": 0.5, "R_middle_curl": 1.5,
          "R_ring_mcp_flex": 0.5, "R_ring_curl": 1.5, "R_little_mcp_flex": 0.5, "R_little_curl": 1.5,
          "R_index_mcp_abd": 0.0, "R_thumb_cmc_flex": 0.1, "R_thumb_cmc_abd": 0.6, "R_thumb_cmc_opp": 0.4,
          "R_thumb_mcp_flex": 0.15, "R_thumb_ip_flex": 0.15}   # shutting: fingers hooked over the lid's top edge
OPEN_T = float(os.environ.get("S10_OT", "2.0"))   # s: the lid's swing up (1.2 s flung the lid ahead of the hand on
                                                  # body v4 and the fingers came over its edge, pulling it back to 48 deg)
TILTS = (35.0, 50.0, 20.0, 65.0)   # deg: lifting fingers tilted forward from vertical (tips into the lip's corner)
TAB_IN = float(os.environ.get("S2_TAB_IN", "0.0"))     # m: pad point behind the tab centre (toward the hinge)
EDGE_IN = 0.012           # chosen: the hooked pads land this far in from the lid's front edge, on its outer face
HOOK_X = 0.07             # chosen: ... this far right of the lid's middle (beside the tab, 8 cm wide)
HOOK_PRE = (0.07, 0.015)  # m: the reach ends with the hook this far above the contact along the face and behind it
SHUT_ROT = float(os.environ.get("S2_SHUT_ROT", "0.5"))   # chosen: the shutting hand turns by half the lid's angle
SHUT_MID = math.radians(32.0)   # chosen: the hook pulls the lid down to here (below, the hooked hand loses the edge)
PRESS_IN = 0.05           # chosen: then the flat fingers press the lid's top this far in from its front edge
PRESS_Q = {"R_index_mcp_flex": 0.2, "R_index_curl": 0.25, "R_middle_mcp_flex": 0.2, "R_middle_curl": 0.25,
           "R_ring_mcp_flex": 0.25, "R_ring_curl": 0.3, "R_little_mcp_flex": 0.25, "R_little_curl": 0.3,
           "R_index_mcp_abd": 0.0, "R_thumb_cmc_flex": 0.1, "R_thumb_cmc_abd": 0.5, "R_thumb_cmc_opp": 0.4,
           "R_thumb_mcp_flex": 0.15, "R_thumb_ip_flex": 0.15}   # pressing the lid shut: fingers nearly flat
HOOK_VIA = (0.0, -0.10, 0.12)   # m: the shutting reach passes near this offset from its end (comes down onto the edge)
STANDOFF = 0.03           # m: the reach ends with the pads this far off the face


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def lid_frame(ctx):
    i = ctx.info["object_names"].index(LID)
    return np.asarray(ctx.obs["obj_pos"][i], float), quat_R(ctx.obs["obj_quat"][i])


def lid_const(ctx):
    return ctx.info["constants"]["objects"][LID]


def lift_goals(ctx, pf):
    """Index and middle fingertips under the tab (its underside, in the corner by the box front), the fingers tilted
    forward from vertical, the palm facing forward-down or toward the midline; first that the arm reaches best."""
    p, R = lid_frame(ctx)
    tab = lid_const(ctx)["lid"]["tab"]
    c_loc = np.asarray(tab["centre_local"], float) + np.array([0.0, TAB_IN, -tab["half"][2]])
    c = p + R @ c_loc
    d = R[:, 2]
    yv, zv = -R[:, 1], R[:, 2]               # lid frame: -y = from the hinge toward the front edge
    out = []
    for tl in TILTS:
        a = math.radians(tl)
        f = math.cos(a) * zv - math.sin(a) * yv          # up, tilted toward the box (+y world at rest)
        for n in (-math.sin(a) * zv - math.cos(a) * yv, R[:, 0], -R[:, 0]):
            out.append(dd.pad_pose(pf, c, d, f, STANDOFF, n_w=n))
    return out


def shut_contact(ctx):
    p, R = lid_frame(ctx)
    D = lid_const(ctx)["lid"]["size"][1]
    th = lid_const(ctx)["lid"]["size"][2]
    return p + R @ np.array([HOOK_X, -D + EDGE_IN, th]), R


def shut_pre(ctx):
    c, R = shut_contact(ctx)
    return -HOOK_PRE[0] * R[:, 1]


def shut_goals(ctx, pf):
    """The fingers hooked over the open lid's top edge: distal pads on its outer face (facing the person), the distal
    phalanges pointing down the face toward the hinge; the pose HOOK_PRE above / behind that (the hook then settles)."""
    c, R = shut_contact(ctx)
    d = -R[:, 2]
    pre = shut_pre(ctx)
    out = []
    for yaw in (0.0, -20.0, 20.0):
        f = dd.rot_about(d, math.radians(yaw)) @ R[:, 1]
        G = dd.pad_pose(pf, c, d, f, HOOK_PRE[1])          # the pads HOOK_PRE[1] behind the face (the seek closes it)
        out.append(type(G)(G.p + pre, G.R))
    return out


# ---- the lid shut with ONE flat-hand stroke from above (default; S8T_SHUT=hook = the old hook + press).
# The hook reached UP to the edge (wrist below it, fingers curled 115 deg over it): the shorter little / ring fingertips
# met the lid's front face first and pushed it OPEN (64.7 -> 72 deg, up to 95 deg in dev runs); it only
# shut when the press reach then happened to knock it down. Here the hand comes level over the edge (knuckles flexed
# ~60 deg, fingers nearly straight), the finger pads land on the lid's outer face FLAT_IN below the edge from behind,
# and the same stroke takes the lid all the way down, the hand turning by FLAT_ROT of the lid's angle (pads -> tips).
SHUT_MODE = os.environ.get("S8T_SHUT", "flat")
FLAT_Q = {**{f"R_{f}_mcp_flex": float(os.environ.get("S8T_FMCP", "0.9")) for f in ("index", "middle", "ring", "little")},
          **{f"R_{f}_curl": float(os.environ.get("S8T_FCURL", "0.35")) for f in ("index", "middle", "ring", "little")},
          "R_index_mcp_abd": 0.0, "R_thumb_cmc_flex": 0.1, "R_thumb_cmc_abd": 0.3, "R_thumb_cmc_opp": 0.2,
          "R_thumb_mcp_flex": 0.15, "R_thumb_ip_flex": 0.15}   # thumb beside the palm (off the lid's inner face)
FLAT_IN = float(os.environ.get("S8T_FIN", "0.035"))    # chosen: pads this far in from the lid's front edge
FLAT_PRE = tuple(float(v) for v in os.environ.get("S8T_FPRE", "0.085,0.04").split(","))   # m: the reach ends this far beyond
#   the contact along the face (above the edge) and behind the face
FLAT_VIA = tuple(float(v) for v in os.environ.get("S8T_FVIA", "0.12,-0.2,0.08").split(","))   # m: the reach passes this offset from its end (over the edge, from the person's side)
FLAT_ROT = float(os.environ.get("S8T_FROT", "0.5"))    # chosen: the hand turns by half the lid's angle
LID_NG = eval(os.environ.get("S9CB_NG", "None"))   # None = all lid-tab goal candidates; (i, j) = only candidates i..j-1
LID_RT = float(os.environ.get("S9CB_LRT", "1.4"))      # s: the reach to the lid's tab
FLAT_RT = float(os.environ.get("S9E_FRT", "2.2"))      # s: the reach to the lid's edge (1.6 s ran the wrist at 2.1-2.7 m/s)
# FLAT_VIA 12 -> 20 cm toward the person: with the clean homes the body no longer slides, the reach is exact, and
# from R_home's rest the old path rose only 8 cm before the edge: the middle fingertip met the lid's front face
# (66.8 -> 78 deg at 45.5 s, the stroke then went under the lid). Now the lid shuts (stage and full runs).
FLAT_T = float(os.environ.get("S8T_FT", "2.2"))        # s: the stroke (64 deg: peak ~1 rad/s, gentle at the end)


def flat_contact(ctx):
    p, R = lid_frame(ctx)
    D, th = lid_const(ctx)["lid"]["size"][1], lid_const(ctx)["lid"]["size"][2]
    return p + R @ np.array([HOOK_X, -D + FLAT_IN, th]), R


def flat_pre(ctx):
    return -FLAT_PRE[0] * flat_contact(ctx)[1][:, 1]


def flat_goals(ctx, pf):
    c, R = flat_contact(ctx)
    d = -R[:, 2]
    pre = flat_pre(ctx)
    out = []
    for yaw in (0.0, -20.0, 20.0):
        G = dd.pad_pose(pf, c, d, dd.rot_about(d, math.radians(yaw)) @ R[:, 1], FLAT_PRE[1])
        out.append(type(G)(G.p + pre, G.R))
    return out


def press_goals(ctx, pf):
    """Flat finger pads on the lid's top face PRESS_IN from its front edge, beside the tab, fingers pointing toward the
    hinge (and turned toward the midline), 2 cm off the face."""
    p, R = lid_frame(ctx)
    D, th = lid_const(ctx)["lid"]["size"][1], lid_const(ctx)["lid"]["size"][2]
    c = p + R @ np.array([HOOK_X, -D + PRESS_IN, th])
    d = -R[:, 2]
    return [dd.pad_pose(pf, c, d, dd.rot_about(d, math.radians(y)) @ R[:, 1], 0.02) for y in (0.0, -30.0, 30.0)]


# (toy, hand, release point (x, y) of the toy frame over the opening): the left hand takes the plush toy and the near
# block (left of the box), the right hand the block on the right; each is let go over the front half of the opening
# (the open lid leans over the back half: its front edge is above y ~0.20 at 64 deg)
def _xy(k, d):
    return tuple(float(v) for v in os.environ.get(k, d).split(","))


TOYS = {"plush": ("L", _xy("S8_PXY", "0.075,0.13")), "block_a": ("L", _xy("S8_AXY", "0.19,0.13")),
        "block_b": ("R", _xy("S8_BXY", "0.28,0.13"))}
# the plush's release point 2.5 cm nearer the person (y 0.135 -> 0.11). From the body the gated homes leave upright
# (root y -0.325; earlier runs had slid 3 cm forward) the old point was at the reach's end (carry servo 12 mm short), and
# the rigid ellipsoid, let go clear of the front wall, rocked on the box's floor without settling (66 mm/s for
# 16 s, E4 never detected). Now: at rest 4 s after the release.
REL_DZ = {"plush": float(os.environ.get("S10_PDZ", "0.02")), "block_a": float(os.environ.get("S8_BDZ", "-0.01")),
          "block_b": float(os.environ.get("S8_BDZ", "-0.01"))}   # chosen: the toy frame (its base) this far from the
                                       # rim at the set-down goal; the guarded descent goes on <= 2 x hover past it and,
                                       # meeting nothing, lets go there: the toy is let go just inside the opening
                                       # (the rubric: <= 5 cm above the rim = "lowered in") and drops onto the floor
# plush toy: a whole-hand grasp from above. The hand comes down palm-first over the toy, its fingers pointing
# across the toy's short (12 cm) axis, then the thumb (near flank) and the index / middle / ring fingers (far flank)
# close round it a little above its equator (contacts ~1-2 cm above the centre, the surface there slopes 15-25 deg,
# well inside the fabric's friction cone, mu 1.0), the little finger beside them. Constants from the offline closing
# probe (the plush moved to the hand's frame, each digit closed to its first contact).
WRAP_POSE = tuple(float(v) for v in os.environ.get("S14_WP", "26.9,-41.1,-0.079,-0.055,0.166").split(","))
#   (pitch deg: the fingers point this far below horizontal; yaw deg about the toy's vertical from its +y axis; wrist
#    x, y, z in the toy's frame (base centre)): the palm ~2-3 cm over the toy's top, its grip axis through the centre
WRAP_OPEN = tuple(float(v) for v in os.environ.get("S14_WO", "-0.35,0,0.3,0,0.3,0,-0.1,0").split(","))
#   fingers (mcp flex, curl, spread) then thumb (cmc flex, cmc abd, cmc opp, mcp, ip): fingers straight and spread,
#   slightly extended at the knuckles (the open hand before a ball is taken), thumb out to the side
WRAP_SHUT = tuple(float(v) for v in os.environ.get("S14_WS", "1.4,2.0,0.1,0.1,0.94,0.39,0.33,0.05").split(","))
#   the closed fist the digits are driven toward (they stop on the toy, the tendon wraps the distal joints); thumb in
#   palmar abduction 54 deg (>= 25-30 deg keeps it off the palm) with mild opposition
WRAP_TLAG = float(os.environ.get("S14_TL", "0.15"))   # the thumb starts closing this far into the closure (its open
#   posture is nearer the toy than the fingers' is: all digits then arrive together)
WRAP_W = (0.15, 0.05)      # nominal "aperture" of the open and shut hand (PinchPickPlace's w): closure = linear in w
PLUSH_LOAD = float(os.environ.get("S10_PLUSH_LOAD", "9.0"))  # summed contact force / weight held (contacts at
#   15-25 deg slope: each lifts ~0.58 x its normal force at mu 1.0, so ~2 x is the minimum)


class WrapShape:
    """PinchShape stand-in for the whole-hand wrap: q(w) blends WRAP_OPEN -> WRAP_SHUT (w = WRAP_W[0] -> WRAP_W[1]);
    frame(w) is fixed: the wrist pose WRAP_POSE relative to the toy, written as (centre, thumb -> fingers, approach)."""

    def __init__(self, side):
        self.side = side
        th, psi = math.radians(WRAP_POSE[0]), math.radians(WRAP_POSE[1])
        yp, zp = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
        xw = math.cos(th) * yp - math.sin(th) * zp
        zw = math.sin(th) * yp + math.cos(th) * zp
        c, s = math.cos(psi), math.sin(psi)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        Rpw = Rz @ np.column_stack([xw, np.cross(zw, xw), zw])      # wrist axes in the toy frame
        ppw = np.asarray(WRAP_POSE[2:], float)
        cen = np.array([0.0, 0.0, 0.05])                            # the toy's centre in its frame
        self._f = (Rpw.T @ (cen - ppw), Rpw.T @ yp, Rpw.T @ -zp)

    def frame(self, w):
        return self._f

    def q(self, w, fingers=4):
        s = float(np.clip((WRAP_W[0] - w) / (WRAP_W[0] - WRAP_W[1]), 0.0, 1.0))
        st = float(np.clip((s - WRAP_TLAG) / (1.0 - WRAP_TLAG), 0.0, 1.0))
        o, c, S = WRAP_OPEN, WRAP_SHUT, self.side
        q = {}
        for f, sg in (("index", -1.0), ("middle", 0.0), ("ring", 0.5), ("little", 1.0)):
            q[f"{S}_{f}_mcp_flex"] = o[0] + s * (c[0] - o[0])
            q[f"{S}_{f}_curl"] = o[1] + s * (c[1] - o[1])
            q[f"{S}_{f}_mcp_abd"] = sg * (o[2] + s * (c[2] - o[2]))
        for i, n in enumerate(("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex")):
            q[f"{S}_thumb_{n}"] = o[3 + i] + st * (c[3 + i] - o[3 + i])
        return q


def plush_grasp_w():
    return WRAP_W[0] - 0.25 * (WRAP_W[0] - WRAP_W[1])


def plush_grasp(c):
    """The wrap's target: the toy's centre, thumb -> fingers along its +y (short) axis, approach straight down."""
    o = c.scene.obj("plush")
    R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    return [{"c": p + R @ np.array([0.0, 0.0, 0.05]), "u": R[:, 1].copy(), "a": np.array([0.0, 0.0, -1.0]),
             "w": plush_grasp_w(), "fingers": 4}]


def lid_const_obj(c, name):
    return c.info["constants"]["objects"][name]


def toy_goal(toy):
    """The toy frame's pose when it is let go: over the opening at TOYS' xy, REL_DZ from the rim, its attitude unchanged."""
    def g(c):
        rim = float(lid_const(c)["rim_z_world"])
        xy = TOYS[toy][1]
        R = np.asarray(c.scene.obj(toy).R, float).copy()
        if toy == "plush" and PLUSH_YAW:      # (dev): the toy turned about the vertical on the way (forearm from the hand's own side)
            a, Rz = math.radians(PLUSH_YAW), np.eye(3)
            Rz[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
            R = Rz @ R
        return Pose(np.array([xy[0], xy[1], rim + REL_DZ[toy]]), R)
    return g


# (2026-11-24): arm-on-chest wedges. (1) The plush is turned -25 deg about the vertical in
# the carry and let go at (0.075, 0.13) (no Chest-LeftArm contact, side lean 27 -> 3 deg). (2) With that turn the open
# hand's fingertips lie under the leaning lid (middle tip y 0.238): the pick-place retreat and Home's straight-up withdraw
# lifted the lid 65 -> 78 deg and the shut reach then missed it (E9 lost). Now: retreat 2 cm, Home withdraws up AND back
# (0, -0.09, 0.09). (3) L_home lands in joint space (_lib/softhome, elbow_flex bump 0.25 rad keeps the fingertips off the
# table edge). (4) The shut reach's via is 12 cm further right (elbow out). Measured: 83.44, E1-E10.
PLUSH_YAW = float(os.environ.get("S9BV_PYAW", "-25"))
MID_B = _xy("S8_MIDB", "0.40,0.04") if os.environ.get("S8_MIDB") else None   # OFF by default (a dev run failed with it):   # chosen: block_b is lifted toward
#   the body to here (xy, in front of the box's front-right corner) and goes in over the FRONT wall: straight over the
#   right wall the arm, at its reach limit, lifted it only to rim + 8 mm and it struck the wall top
MID_FRAC = float(os.environ.get("S8_MF", "0.15"))   # chosen: the carry's apex knot 15 % of the way to the box (lift
#   first, then across, one blended movement): each block lies 7 cm from a 20 cm box wall, and the straight blend
#   (apex half way) took the fingers through the wall top (Middle2 on the box 18-43 N, the block knocked out)
APEX = float(os.environ.get("S8_APEX", "0.04"))         # chosen: the carry's apex this far over the higher of the lift and hover poses (the hover is
                     # already over the rim; the default 0.10 put the wrist above the shoulder: 30-58 mm short)
BLOCK_DEPTH = float(os.environ.get("S10_BD", "0.006"))
SEEK = None if os.environ.get("S23_NOSEEK") else {"stop": float(os.environ.get("S23_STOP", "0.06")), "v": 0.06,
                                                   "max": 0.04, "rot": float(os.environ.get("S23_ROT", "0")),
                                                   "grip_open": os.environ.get("S23_GOPEN", "1") == "1"}
#   (defaults = the dev runs where each block went in (E7 E8, E5 E6); rot 25 = attitude
#    servo, GOPEN 0 = one-sided grip loop: tried, not better)   # chosen: the servoed last 3 cm of the
#   block reach (PinchPickPlace seek): open-loop knots put the hand 12-19 mm off (thumb on the block's top)
SEEK_B = None if SEEK is None or os.environ.get("S23_SEEKB", "0") != "1" else {"pre": 0.12, "seek": {**SEEK, "stop": 0.09, "v": 0.08, "max": 0.06}}
#   chosen: the right hand reaching far right with the trunk leaning ends its reach 3-5 cm off (35 / 25 mm
#   across, 32 mm low, the index on the block before the servo began): a longer servoed descent with more authority
BLOCK_TIP = {"block_a": os.environ.get("S23_TIP", "0") == "1", "block_b": os.environ.get("S23_TIPB", "0") == "1"}
#   chosen: block_a thumb - index tip pinch (PinchShape tip=True), block_b the default thumb vs index + middle
BLOCK_LOAD = float(os.environ.get("S23_BL", "40.0"))   # chosen: grip target 40 x the 10.8 g block's weight (4.2 N):
#   the default 5 x (0.5 N) ends the close at the first digit's touch; at 1.3-1.5 N on the fingertips the block slipped
#   out during the lift; a few N is still a light pinch (Westling & Johansson 1984: 2-4 N for light objects)
BLOCK_KG = 6e-3          # chosen: grip loop gain (m / (N s)): reaches the target within ~0.2 s (the default 2e-3 needed ~1 s)
BLOCK_OPEN = float(os.environ.get("S23_BO", "0.055"))   # chosen: the open hand's pads 26 + 55 mm apart on the descent;
#   the open thumb is curled (IP / MCP ~28 deg), its tip ~15 mm inside its pad: at the default 35 mm margin the tip came
#   down on the block's top edge (contact at x -14 mm = the face)
BLOCK_TILTS = (0.0, 20.0, -20.0, 35.0, -35.0)   # deg: approach tilts tried for the block pinch (far blocks: wider)
# trunk=True: the toys lie 16-20 cm in from the table edge and the box opening is higher still; seated, the arm alone
# falls 8-17 cm short of every pose, so the trunk leans (one hand at a time: the trunk is claimed in turn)
KO = {"containers": os.environ.get("S10_KO", "exact"), **({"table": False} if os.environ.get("S10_NOTABLE") else {})}   # chosen: the box, its open lid and the toys as their own
                                       # geoms in the plan-time IK (the default capsule of the box's widest radius,
                                       # 0.24 m, covers the whole opening: every pose over it was 75-210 mm short)


KO_B = {**KO, "object_margin": float(os.environ.get("S23_KOM", "0.003"))}   # chosen: block_b lies 7 cm right of the
#   box's right wall; with the default 10 mm clearance from the box's geoms the IK held the hand 13-18 mm right of the
#   pinch, and the servo could not pull it in (pads on the block's corner edges, dropped in the lift)


class TrunkPinchPP(PP.PinchPickPlace):
    """PinchPickPlace that logs its planned grasp / hover knots (event s10_knot). The trunk=True held-joint fix is in
    _lib/pickplace.py (an earlier plan-local fill with commanded values put knots off)."""

    def start(self, ctx):
        super().start(ctx)
        ctx.mark(event="s10_knot", obj=self.obj, grasp={n: round(float(v), 4) for n, v in self.qs[1].items()},
                 hover={n: round(float(v), 4) for n, v in self.qs[3].items()})
        self._s23_marked = False
        if os.environ.get("S23_PROBE"):    # dev only: offline descent / closing probe on the kin copy (no sim effect)
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import inplan_probe
            inplan_probe.probe(self, ctx, os.environ["S23_PROBE"])



    def step(self, ctx):
        r = super().step(ctx)
        if self.phase == "carry" and not self._s23_marked:     # dev log: commanded vs measured hand joints at the close
            self._s23_marked = True
            names = [n for n in ctx.kin.actuator_names if n.startswith(self.side + "_thumb") or
                     n.startswith(self.side + "_index")]
            ctx.kin.sync(ctx.obs["mj_qpos"])
            meas = ctx.kin.get(names)
            cmd = commanded(ctx, names)
            ctx.mark(event="s23_hand", d={n[2:]: (round(math.degrees(cmd[n]), 1), round(math.degrees(meas[n]), 1))
                                          for n in names if n in meas})
        return r

WRAP_S = float(os.environ.get("S14_WSG", "0.38"))   # closure the digits are driven to (by time, no force stop): past
#   the probe's first contacts (thumb ~0.17 with its lag, middle 0.22, ring 0.30), so every digit presses on the toy
#   through its own joint stiffness (a whole-hand hold, not a force-servoed pinch, which stopped at the first finger)
WRAP_T = 0.8              # s: the hand closes round the toy in this time (min-jerk)


class PlushPP(TrunkPinchPP):
    """TrunkPinchPP with the whole-hand WrapShape (swapped in before the plan-time IK); the hand closes by time to
    WRAP_S and holds that closure (each digit stops on the toy and presses through its joint stiffness)."""

    def start(self, ctx):
        _of = PP.PinchShape.of
        PP.PinchShape.of = classmethod(lambda cls, c, sd: WrapShape(sd))
        try:
            super().start(ctx)
        finally:
            PP.PinchShape.of = _of
        self.ap_hold = WRAP_W[0] - WRAP_S * (WRAP_W[0] - WRAP_W[1])

    def _grip(self, ctx):
        PP.write(ctx, self.shape.q(self.ap_hold, self.nf))
        ctx.cmd.stiff(f"{self.side}_hand", 1.0)

    def step(self, ctx):
        if self.phase != "close":
            return super().step(ctx)
        t = ctx.t
        self._arm(ctx, self._spl_reach(self.Tr))
        u = PP._M.minjerk(min(1.0, (t - self.t0) / WRAP_T))
        w0 = self.w + self.open_margin
        PP.write(ctx, self.shape.q(w0 + u * (self.ap_hold - w0), self.nf))
        ctx.cmd.stiff(f"{self.side}_hand", 1.0)
        if t - self.t0 >= WRAP_T + 0.3:
            F = self._F(ctx)
            self.sq = self.w - self.ap_hold
            ctx.mark(skill=self.name, event="closed", F=round(F, 1), forces={k: round(v, 1) for k, v in PP.hand_forces(ctx, self.side, self.obj).items()})
            self.phase, self.t0 = "carry", t
            qs = self.qs
            self._spl_carry = self._spline([qs[1], qs[2], qs[3]], [(0.0, 0.62 * self.Tc), (0.38 * self.Tc, 0.62 * self.Tc)])
            self.q_hov, self.q_down = qs[3], qs[4]
        return PP.Status.RUNNING


VIA_OFF = (0.0, -0.05, 0.07)   # m: from the lid the right hand first goes to this offset from its block's pre-grasp pose,
                      # already in the pinch's attitude (straight from the lid the reach cut through the box's right
                      # wall; from the lap it came up under the table's edge; vias in the lid hand's attitude
                      # were 50-70 mm out of reach)


def via_goal(c):
    o = c.scene.obj("block_b")
    p = np.asarray(o.pos, float)
    g = PP.top_pinch(c, "block_b", across="y", depth=BLOCK_DEPTH, tilt_deg=-35.0)   # the pinch the skill took
    W = PP._wrist_pose(PP.PinchShape.of(c, "R"), g["w"], g["c"], g["u"], g["a"])
    pre = W.p - 0.09 * np.asarray(g["a"], float)
    return [Pose(pre + np.asarray(VIA_OFF), W.R)]


VIA_B = (0.0, -0.12, 0.17)   # chosen: the right hand goes from the lid to block_b through two vias: first straight
#   up from where the lid left it to VIA_UP over the rim while turning its fingers down, then over this point (block_b's
#   x, y + VIA_B[1], rim + VIA_B[2]), already in the pinch attitude, high enough that the hanging fingers clear the
#   box's right wall (x 0.35) and in front of the open lid's edge (y 0.20 at 64 deg). Single vias failed: under the
#   lid's edge (pushed it 64 -> 81 deg), over the front-right corner or in front of the box (fingers on its
#   rim: the joint-space blend dropped the hand while it still pointed forward), from the lap
#   (under the table edge)
VIA_UP = 0.20                # m: the first via's height over the rim


def via_b(c):
    p = np.asarray(c.scene.obj("block_b").pos, float)
    rim = float(lid_const(c)["rim_z_world"])
    w = np.asarray(c.kin.wrist("R").p, float)
    if os.environ.get("S23_VIAB", "two") == "single":     # one via (0, -0.06, rim + 0.15); pushes the lid
        return np.array([p[0], p[1] - 0.06, rim + 0.15])       # 64 -> 81 deg, see VIA_B's comment
    return [np.array([w[0] + 0.05, w[1], max(w[2], rim + VIA_UP)]),
            np.array([p[0] + VIA_B[0], p[1] + VIA_B[1], rim + VIA_B[2]])]


def via_a(c):
    p = np.asarray(c.scene.obj("block_a").pos, float)
    return [np.array([p[0] + A_VIA[0], p[1] + A_VIA[1], float(c.scene.table_z) + A_VIA[2]])]


# ---- plush toy: whole-hand claw from above with a DIAGONAL grip. The toy is 120 mm across and the hand's opposed
# pad span is ~113 mm, so no level grip exists (pads above the equator on both flanks slide off). Off the
# equator, antipodal points are closer: thumb pad low on the near flank (~28 mm under the centre), finger pads high on
# the far flank (~+30 mm): 110 mm apart, the two contact normals within ~10 deg of the line between them.
PLUSH_DZ = float(os.environ.get("S8_PDZ", "0.02"))        # m: finger pads' target height over the toy's centre
PLUSH_SHAPE = {"dz_thumb": float(os.environ.get("S8_PDT", "-0.02")), "dz_hi": 0.7, "palm_max": 0.01,
               # thumb kept off its range ends (hand v3 window, cmc_abd <= 55: it stalls above ~60)
               "thumb_lim": {"cmc_flex": (10, None), "mcp_flex": (-3, 25), "ip_flex": (None, 35), "cmc_abd": (None, 55),
                             "cmc_opp": (5, 100)}}
PLUSH_CAP = {"depth": 0.006, "rise": 0.04, "v": 0.03, "f": 2.0, "vertical": False,
             "slant": float(os.environ.get("S8_SLANT", "30")),   # deg: the hand comes down from the thumb's side
             "servo": True, "servo_max": 0.035, "per_digit": True, "distal": True, "balance": "distal"}
if os.environ.get("S8O_CD", "1") == "1":
    PLUSH_CAP["closed_distal"] = True     # dev: "closed" judged on the distal pads only
PLUSH_CAP["servo_off"] = _xy("S8T_SOFF", "0.003,-0.015,0")   # chosen: the cap servo's goal = the toy's centre
#   in the wrist frame of the grasp that held (124.7, -8.0 mm; unconverged servo, 2 steps). Converged on the design
#   centre (8-9 steps: 121.8, +7.6 mm) the thumb and index hang 15 mm off the toy's side: thumb 0-0.7 N
PLUSH_CAP.update(eval(os.environ.get("S8O_CAP", "{}")))   # dev only
PLUSH_SHAPE.update(eval(os.environ.get("S8O_SHAPE", "{}")))   # dev only
CSERVO = eval(os.environ.get("S8O_CS", "{'at': (0.4, 0.7)}"))   # chosen: the blocks' carry_servo (both
#   blocks in in one flow, hover errors 5-7 mm instead of 3-9 cm; None = off)
TRIM = eval(os.environ.get("S8O_TRIM", "None"))   # dev: PinchPickPlace trunk_trim (None = off)
# the settings of the first plush put-in (stage run: E3 E4, lid untouched at 64.7 deg):
# - closed_distal: the close ends when the distal PADS press (a dev run ended it on a proximal phalanx lying on the toy's top);
# - grip target 9 x weight (8.8 N summed; thumb pad ~4.5 N, finger pads ~4 N in the carry) and a 3.2 s carry: at
#   6 x / the default ~2 s the pads' load fell to nothing within 0.6 s of a faster lift;
# - mid_obj: the carry's apex knot over (-0.12, 0.06) = toward the body first: the joint-space blend otherwise bows
#   forward (toy at y 0.17-0.24 when it reaches the lid's left edge; the open lid leaves y < 0.20);
# - carry_servo at 30 / 50 / 70 % of the carry: the hover knot re-solved from the MEASURED toy (it ran 3-5 cm low);
# - release at y 0.135, base 2 cm over the rim at the goal, hover 6 cm (the hand passes under the lid's edge).
PLUSH_CS = eval(os.environ.get("S8O_PCS", "{'at': (0.3, 0.5, 0.7)}"))
PLUSH_MID = _xy("S8O_PMID", "-0.12,0.06")
PLUSH_DEF = {"k_grip": 0.01, "T_carry": float(os.environ.get("S8O_PTC", "3.2")), "mid_obj": lambda c: PLUSH_MID,
             "v_down": float(os.environ.get("S8O_PVD", "0.06"))}
PLUSH_VIA_Z = float(os.environ.get("S8_PVZ", "0.24"))     # m over the table top: the wide-open hand rises behind the
#   table's edge to here before it goes forward (lower, its spread fingertips dragged on the table top: 9-90 N)
PLUSH_KW = eval(os.environ.get("S8_PKW", '{"retreat": 0.02}'))           # dev only


PLUSH_TH = eval(os.environ.get("S9BV_PTH", "None"))   # the plush step's trunk_hold (None = the old free trunk)
PLUSH_LR = eval(os.environ.get("S9BV_PLR", "{}"))     # leanreach.attach keywords (None = trunk_hold alone)


def plush_via(c):
    edge, tz = float(Reach._edge_y(c)), float(c.scene.table_z)
    w, p = np.asarray(c.kin.wrist("L").p, float), np.asarray(c.scene.obj("plush").pos, float)
    return [np.array([w[0] + 0.35 * (p[0] - w[0]), min(w[1], edge - 0.13), tz + PLUSH_VIA_Z])]


def toy_step(toy, after, gate, ov=0.4):
    side = TOYS[toy][0]
    if toy == "plush" and not os.environ.get("S14_WRAP"):
        kw = {"trunk": True, "apex": float(os.environ.get("S8_PAPEX", "0.06")), "grip_load": PLUSH_LOAD, "keep_out_kw": KO,
              "hover": float(os.environ.get("S10_PH", "0.06")), "cap": PLUSH_CAP, "shape_kw": PLUSH_SHAPE,
              "via": plush_via, "mid_frac": MID_FRAC, "trunk_trim": TRIM, "carry_servo": PLUSH_CS, **PLUSH_DEF, **PLUSH_KW}
        if PLUSH_TH:
            kw["trunk_hold"] = dict(PLUSH_TH)
        sk = CL.ClawPickPlace(side, toy, lambda c: CL.top_claw(c, "plush", side, dz=PLUSH_DZ), toy_goal(toy), **kw)
        if PLUSH_TH and PLUSH_LR is not None:
            LR.attach(sk, **PLUSH_LR)
    elif toy == "plush":
        sk = PlushPP(side, toy, grasp=plush_grasp, apex=APEX, goal=toy_goal(toy), open_margin=WRAP_W[0] - plush_grasp_w(),
                     grip_load=PLUSH_LOAD, flip=False,
                     hover=float(os.environ.get("S10_PH", "0.08")), keep_out_kw=KO, trunk=True)
    else:
        # block_b: across its x faces first (across y, the hand's breadth lay over the box's right wall: thumb, ring and
        # little on the wall top, 30-77 N)
        ax = ("x", "y") if toy == "block_b" else ("y", "x")
        sk = TrunkPinchPP(side, toy, grasp=lambda c, t=toy, ax=ax: PP.top_pinches(c, t, depth=BLOCK_DEPTH, across=ax,
                                                                                  tilts=BLOCK_TILTS),
                          open_margin=BLOCK_OPEN,
                          apex=APEX,
                          goal=toy_goal(toy), hover=float(os.environ.get("S8_BH", "0.03")), keep_out_kw=KO_B if toy == "block_b" else KO, trunk=True,
                          grip_load=BLOCK_LOAD, k_grip=BLOCK_KG, tip=BLOCK_TIP[toy], trunk_trim=A_TRIM if toy == "block_a" else TRIM, carry_servo=CSERVO, via=via_b if toy == "block_b" else (via_a if A_VIA else None),
                          mid_frac=MID_FRAC if toy == "block_a" else float(os.environ.get("S8_MFB", "0.5")), mid_obj=(lambda c: MID_B) if (toy == "block_b" and MID_B) else None,
                          **(SEEK_B if toy == "block_b" and SEEK_B else SEEK_A if toy == "block_a" and SEEK_A else {"seek": SEEK}))
    return Step(f"{toy}_pp", sk, lane=side, after=after, overlap_s=ov if after else 0.0, when=gate)


A_TRIM = eval(os.environ.get("S8T_ATRIM", "None"))    # dev: block_a's trunk_trim
SEEK_A = eval(os.environ.get("S8T_ASEEK", "None"))    # dev: block_a's {"pre": .., "seek": {..}} (None = SEEK)
if SEEK_A:
    SEEK_A = {"pre": SEEK_A.get("pre", 0.09), "seek": {**SEEK, **SEEK_A.get("seek", {})}}
ORDER = os.environ.get("S8T_ORDER", "a_first")       # the left hand's order: plush then block_a, or "a_first"
A_VIA = _xy("S8T_AVIA", "-0.06,-0.17,0.195") if os.environ.get("S8T_AVIA") else None   # dev, OFF (worse): block_a's reach passes
#   this offset from the block (x, y) / over the table top (z): left of the box's front-left corner
L_MID_T = float(os.environ.get("S8T_LMT", "1.5"))     # s: the left hand's way back between the plush and block_a
L_MID_OV = float(os.environ.get("S8T_LMO", "0.0"))    # s: block_a's reach starts this long before that ends


def st(c, name):
    return c.blackboard.get("steps", {}).get(name)


def plush_let_go(c, dt=0.25):
    """True once the plush step is over or its hand let go >= dt s ago (the "released" mark after the claw's "cap").
    The executor's overlap start (expected end - overlap) is too early for the plush: its guarded descent runs past the
    estimate, and block_a's reach took the left arm while the toy was still in the hand (block_a_pp began
    at 25.25 s, the release came at 26.6 s; the toy was pushed onto the box's left wall and flung off the table)."""
    if st(c, "plush_pp") in ("done", "failed", "skipped"):
        return True
    t_cap = max((e["t"] for e in c.log if e.get("skill") == "claw" and e.get("event") == "cap"), default=None)
    if t_cap is None:
        return False
    return any(e.get("event") == "released" and t_cap < e["t"] <= c.t - dt for e in c.log)


# (M6 was 0/5): every way back is the gated, withdraw-first Home: it starts
# only when the step before it is over (the old overlap start took the arm 0.25 s before the plush's / block_b's
# release: thumb on the box 11.4 kN, wrist 3.7 m/s), lifts the hand out of the box first, caps the commanded wrist
# speed / acceleration at 0.7 m/s / 4 m/s2 (measured: ~2x on the way down), ramps the trunk and drops the ArmDriver's
# stale joint targets. HOME_ON (dev) = which homes use it.
HOME_ON = os.environ.get("S9E_HOMES", "R_home,L_home,L_mid,shut_home").split(",")
HOME_FREE_N = 2.0     # N: the gate lets a resting touch pass (0.65 N on the box rim held L_home for the 3 s timeout)
SOFT = eval(os.environ.get("S9BZ_SOFT", '{"L_home": {"bump": {"elbow_flex": 0.25}}}'))        # {"<home step>": {SoftHome keywords}} = that home lands in joint space (_lib/softhome)
HOME_KW = eval(os.environ.get("S9E_HK", '{"L_home": {"withdraw": (0.0, -0.09, 0.09)}}'))        # dev: extra Home keywords, {} or {"<step>": {..}}


def HK(name, after):
    if name not in HOME_ON:
        return {}
    kw = {"gate": after, "withdraw": "up", "v_max": 0.7, "a_max": 4.0, "trunk_ramp": True, "nom_blend": True,
          "ko_exclude": (LID,), "gate_free_N": HOME_FREE_N}
    if name == "L_home":
        # the left hand's way down from the plush's release (right of the midline) passes the chest: at 0.7 m/s the
        # wrist zigzagged sideways behind the table edge (1.80 m/s, middle finger flung 3 deg past its
        # limit; 2.4 / 2.7 m/s in other runs). At 0.5 m/s / 3 m/s2: one 1.85 m/s peak, no limit passed.
        kw.update({"v_max": 0.5, "a_max": 3.0})
    kw.update({k: v for k, v in HOME_KW.items() if not isinstance(v, dict)})
    kw.update(HOME_KW.get(name, {}) if isinstance(HOME_KW.get(name), dict) else {})
    return kw


# the lid strokes with the elbow held out. LeafPush's per-tick IK has no posture term, so the elbow drops beside
# the chest while the hand comes back toward the body (lid_shut: Chest-RightArm 100-171 N; lid_open: 110 N). NomPush
# gives the driver a nominal posture = the arm's commanded joints at the start with the shoulder abducted by `abd` rad.
NOM = eval(os.environ.get("S9BZ_NOM", "{}"))          # {"lid_shut": rad, "lid_open": rad}


class NomPush(dd.LeafPush):
    def __init__(self, *a, abd=0.0, **kw):
        super().__init__(*a, **kw)
        self.abd = float(abd)

    def start(self, ctx):
        r = super().start(ctx)
        if self.abd:
            from hoigenbench.skills.reach import ArmDriver
            pre = self.side + "_"
            q = commanded(ctx, [k for k in ctx.cmd.index
                                if k.startswith(pre) and any(n in k for n in ("clav", "shoulder", "elbow", "forearm", "wrist"))])
            q[pre + "shoulder_abd"] += self.abd
            ArmDriver.of(ctx, self.side).q_nom = q
            ctx.mark(skill="nom_push", side=self.side, event="q_nom", abd=self.abd, n=len(q))
        return r

    def stop(self, ctx, *a, **kw):
        if self.abd:
            from hoigenbench.skills.reach import ArmDriver
            ArmDriver.of(ctx, self.side).q_nom = None
        return super().stop(ctx, *a, **kw) if hasattr(super(), "stop") else None


# joint-space take-off from the lap before the right hand's two reaches (_lib/jointtakeoff): the elbow goes OUT first.
JH_KW = eval(os.environ.get("H9W_JH", '{"retreat": "up", "scene": ("toy_box",)}'))      # None | {JointHome keywords}: shut_home = _lib/jointhome
JT_KW = eval(os.environ.get("S9CB_JT", '{"shut_reach": {"T": 0.5, "abd": 0.3, "nom": {"shoulder_rot": -0.1, "elbow_flex": 0.35}}}'))        # {"lid_reach": {"frac": .., "off": (x, y, z), JointTakeoff keywords}, "shut_reach": {..}}


def jt_steps(name, goal_fn, after=None, when=None, via=None):
    """[take-off step] for the reach `name` (empty when off) and the reach's (after, overlap_s, when)."""
    kw = dict(JT_KW.get(name) or {})
    if name not in JT_KW:
        return [], dict(after=after, when=when)
    frac, off, ov = float(kw.pop("frac", 0.5)), np.array(kw.pop("off", (0.0, 0.0, 0.0)), float), float(kw.pop("ov", 0.05))

    def pose(c):
        G = goal_fn(c)[0]
        c.kin.sync(c.obs["mj_qpos"]); c.kin.set_commanded(c.cmd.targets); c.kin._fk()
        p0 = np.array(c.kin.wrist("R").p, float)
        c.kin.sync(c.obs["mj_qpos"])
        pe = G.p + (np.array(via, float) if via is not None else 0.0)
        return type(G)(p0 + frac * (pe - p0) + off, G.R)
    if kw.pop("ik", False) is False:
        pose = None
    return ([Step(name + "_off", JT.JointTakeoff("R", pose, **kw), lane="R", after=after, when=when)],
            dict(after=name + "_off", overlap_s=ov))


class Policy(PlanPolicy):
    def build(self, info, ctx):
        pf = dd.pad_frame(ctx, "R", LIFT_Q, point="tips")
        pf2 = dd.pad_frame(ctx, "R", SHUT_Q, point="hook")
        pf3 = dd.pad_frame(ctx, "R", PRESS_Q)
        p, R = lid_frame(ctx)
        ctx.mark(event="s2_lid_frame", p=np.round(p, 4).tolist(), z=np.round(R[:, 2], 3).tolist(),
                 pivot=lid_const(ctx)["joint"]["pivot_world"])
        shape = dd.PadShape(LIFT_Q, pf[1])
        jt, jkw = jt_steps("lid_reach", lambda c: lift_goals(c, pf))
        steps = jt + [
            Step("lid_reach", Reach("R", goal=lambda c: (lift_goals(c, pf) if LID_NG is None else lift_goals(c, pf)[LID_NG[0]:LID_NG[1]]), shape=shape, size=0.03, obj=LID,
                                    standoff=0.02, T=LID_RT), lane="R", **{k: v for k, v in jkw.items() if v is not None}),
            Step("lid_open", NomPush("R", LID, LID_OPEN, lambda c: lid_frame(c)[1][:, 2], LIFT_Q, T=OPEN_T, abd=NOM.get("lid_open", 0.0),
                                         parts=(LID,), T_retract=0.6), lane="R", after="lid_reach", overlap_s=0.1),
            Step("lid_home", Home("R", T=1.5, **HK("lid_home", "lid_open")), lane="R", after="lid_open", overlap_s=0.2),
        ]
        last = {"R": "lid_home", "L": None}
        if STAGE in ("plush", "block_a", "block_b"):          # dev: the lid opened, then one toy
            if STAGE == "block_b":
                steps.pop()                                   # the right hand goes from the lid straight to block_b
            steps += [toy_step(STAGE, "lid_open" if STAGE == "block_b" else None, lambda c: st(c, "lid_open") == "done",
                               ov=0.2),
                      Step(f"{STAGE}_home", Home(TOYS[STAGE][0], T=1.5), lane=TOYS[STAGE][0], after=f"{STAGE}_pp",
                           overlap_s=0.2)]
        if STAGE in ("toys", "full", "blocks"):
            gate = lambda c: st(c, "lid_open") == "done"
            # the right hand comes back toward the lap between the lid and its block: straight from the lid, the
            # joint-space reach cut through the box's right wall (stuck on it, 10-40 N)
            # ... and the left hand starts once the right one is home WITH the trunk upright (Home trunk=True): planned from
            # the trunk block_b left turned / leaning, the left reach ran 4-6 cm right of the stage run into the box's left
            # wall (Middle3 on the rim, 30-60 N)
            over = lambda c: st(c, "R_home") in ("done", "failed", "skipped")
            steps.pop()                                       # the right hand goes from the lid straight to block_b
            if STAGE == "blocks":                             # dev: the full plan without the plush toy
                steps += [toy_step("block_b", "lid_open", gate, ov=0.2), toy_step("block_a", None, over)]
            elif ORDER == "a_first":
                # block_b (R), block_a (L), then the plush (L), the left hand back with the trunk in between
                steps += [toy_step("block_b", "lid_open", gate, ov=0.2), toy_step("block_a", None, over),
                          Step("L_mid", Home("L", T=L_MID_T, trunk=True, **HK("L_mid", "block_a_pp")), lane="L", after="block_a_pp",
                               overlap_s=0.2),
                          toy_step("plush", "L_mid", lambda c: st(c, "L_mid") == "done", ov=L_MID_OV)]
            else:
                steps += [toy_step("block_b", "lid_open", gate, ov=0.2), toy_step("plush", None, over),
                          # the left hand comes back with the trunk between its two toys (as the right hand does
                          # after block_b): reaching block_a straight from the plush's release, the trunk still
                          # swinging, the servoed descent ended 19 mm off and the pinch missed
                          Step("L_mid", Home("L", T=L_MID_T, trunk=True), lane="L", after="plush_pp", overlap_s=0.2,
                               when=plush_let_go),
                          toy_step("block_a", "L_mid", lambda c: gate(c) and plush_let_go(c), ov=L_MID_OV)]
            steps += [
                      # the right hand rests while the left one works: the leaning trunk carries both arms, and a right
                      # hand left over the box was pressed into it (40-70 N) and pushed the body off the chair
                      Step("R_home", Home("R", T=1.5, trunk=True, **HK("R_home", "block_b_pp")), lane="R", after="block_b_pp",
                           overlap_s=0.2),
                      # the left hand homes WITH the trunk and the shut waits for it: the shut's reach is only proven from
                      # the upright trunk (lid stage); from the trunk block_a left leaning the hook missed the lid's edge
                      # (lid 64.7 -> 67 deg, never pulled down; or jammed on it, 1488 N)
                      Step("L_home", (SH.SoftHome if "L_home" in SOFT else Home)("L", T=1.5, trunk=True, **SOFT.get("L_home", {}), **HK("L_home", "plush_pp" if (ORDER == "a_first" and STAGE != "blocks")
                                                                    else "block_a_pp")), lane="L", overlap_s=0.2,
                           after="plush_pp" if (ORDER == "a_first" and STAGE != "blocks") else "block_a_pp",
                           when=plush_let_go if (ORDER == "a_first" and STAGE != "blocks") else None)]
            last = {"R": "R_home", "L": "L_home"}
        if STAGE in ("lid", "full", "blocks") and SHUT_MODE == "flat":
            pf4 = dd.pad_frame(ctx, "R", FLAT_Q, fingers=("Index", "Middle", "Ring"), point="hook")
            jt, jkw = jt_steps("shut_reach", lambda c: flat_goals(c, pf4), after=last["R"],
                               when=lambda c: last["L"] is None or st(c, last["L"]) == "done", via=FLAT_VIA)
            steps += jt + [
                Step("shut_reach", Reach("R", goal=lambda c: flat_goals(c, pf4), shape=dd.PadShape(FLAT_Q, pf4[2]),
                                         size=0.03, obj=LID, standoff=0.0, T=FLAT_RT,
                                         via=lambda c: flat_goals(c, pf4)[0].p + np.array(FLAT_VIA)),
                     lane="R", **jkw),
                Step("lid_shut", NomPush("R", LID, 0.0, lambda c: -lid_frame(c)[1][:, 2], FLAT_Q, T=FLAT_T, abd=NOM.get("lid_shut", 0.0),
                                             parts=(LID,), f_set=3.0, f_max=8.0, retract_dir=(0, 0.3, -1.0),
                                             pre=flat_pre, rot_frac=FLAT_ROT, pad_loc=pf4[0], seek_max=FLAT_PRE[1] + 0.05), lane="R",
                     after="shut_reach", overlap_s=0.1),
                Step("shut_home", (JH.JointHome("R", gate="lid_shut", **JH_KW) if JH_KW is not None else
                                   (SH.SoftHome if "shut_home" in SOFT else Home)("R", T=1.5, **SOFT.get("shut_home", {}), **HK("shut_home", "lid_shut"))), lane="R", after="lid_shut", overlap_s=0.2),
            ]
        elif STAGE in ("lid", "full", "blocks"):
            shape2 = dd.PadShape(SHUT_Q, pf2[2])
            steps += [
                Step("shut_reach", Reach("R", goal=lambda c: shut_goals(c, pf2), shape=shape2, size=0.03, obj=LID,
                                         standoff=0.0, T=1.6,
                                         via=lambda c: shut_goals(c, pf2)[0].p + np.array(HOOK_VIA)),
                     lane="R", after=last["R"], when=lambda c: last["L"] is None or st(c, last["L"]) == "done"),
                Step("lid_shut", dd.LeafPush("R", LID, SHUT_MID, lambda c: -lid_frame(c)[1][:, 2], SHUT_Q, T=1.5,
                                             parts=(LID,), retract_dir=(0, 0.6, -0.8),
                                             pre=shut_pre, rot_frac=SHUT_ROT, pad_loc=pf2[0]), lane="R", after="shut_reach",
                     overlap_s=0.1),
                Step("press_reach", Reach("R", goal=lambda c: press_goals(c, pf3), shape=dd.PadShape(PRESS_Q, pf3[2]),
                                          size=0.03, obj=LID, standoff=0.0, T=0.8), lane="R", after="lid_shut",
                     overlap_s=0.15),
                Step("lid_press", dd.LeafPush("R", LID, 0.0, lambda c: -lid_frame(c)[1][:, 2], PRESS_Q, T=0.9,
                                              parts=(LID,), f_set=3.0, f_max=8.0, retract_dir=(0, 0.3, -1.0)),
                     lane="R", after="press_reach", overlap_s=0.1),
                Step("shut_home", Home("R", T=1.5), lane="R", after="lid_press", overlap_s=0.2),
            ]
        return Plan(*steps)


def _dump_log(policy, obs, a):
    import json
    d = os.environ.get("HGB_ADL_LOG_DIR")
    if d and policy.ex is not None and (a is None or int(obs["frame"]) % 60 == 0):
        with open(os.path.join(d, "plan_log.json"), "w") as fh:
            json.dump({"t": float(obs["t"]), "steps": policy.ex.summary(), "log": policy.ex.ctx.log}, fh, default=str)


_act = Policy.act


def _act_logged(self, obs):
    a = _act(self, obs)
    _dump_log(self, obs, a)
    return a


Policy.act = _act_logged
