"""Reference plan for microwave_leftovers (ADL-052) (2026-11-21); 12-06 (task v5): defaults = inner-face hook (MW_RHYAW -75,-60, RHZ 0.23, RHPRE 0, RHPREY 0, RHPREZ 0.08), pair place PYG 15 / PGY -0.04, POPEN 0.04, PLIFT 0.06, PRUP 0.06; 84.74; 12-06: blended close (L_close_reach ends when the nudged door < MW_FUNTIL 92 deg, flick MW_FT 0.9 s; 83.55; options MW_LPARK / MW_RHPREZ / MW_FRQ off); 11-30: default = rfling open + ArcClose (left pads on the outer face), no bowl yet.

A scripted policy on the public skill library + plan-local helpers (reference/_lib); it reads only `info` /
`obs` and the policy's private kinematic copy (ctx.kin): no simulator state, no glue.

    python reference/run_ref.py microwave_leftovers reference/microwave_leftovers/plan.py <out>

Stage env S16_STAGE (development only; the official run uses the default "full").
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import drawer_door as dd  # noqa: E402
from _lib import press_turn as PT  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills import button as B  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home  # noqa: E402

STAGE = os.environ.get("MW_STAGE", "pair_full")   # 12-05: two-hand PairHold bowl carry (was rpp_full)
ENV = lambda k, v: float(os.environ.get(k, v))   # noqa: E731  (dev knobs; defaults = the official values)

MW = "microwave"
DOOR_KEY, MIN_KEY = "microwave_btn_door", "microwave_btn_min"
# --- right index presses (door release, "1 min")
PRESS_GAP = 0.03          # m: the reach ends with the index tip this far in front of the key
# (yaw, tilt, roll) of the pointing finger (button.press_poses): into the panel (+y), tilted down, palm down first
# the door key (left hand: the key is left of the midline, the right arm cannot reach it without crossing the chest,
# plan-time IK 30-120 mm off with the keep-outs): the finger turned 20 deg (button.press_poses yaw), level, palm half
# turned / thumb up (offline IK probe: arm-only ok 2-3 mm)
# finger straight into the panel, thumb up FIRST: the hand then stays right of the free edge's path and the door
# pops to 24 deg (its coast, as in the mechanism rig); with the hand turned 20 deg the curled fingers stopped it at 12 deg
DOOR_YTR = ((0.0, 0.0, 90.0),)    # (earlier: (-20, 0, 45), (-20, 0, 90), (-20, -15, 45), (-20, -15, 0))
if os.environ.get("MW_DYTR"):
    DOOR_YTR = tuple(tuple(float(x) for x in g.split(",")) for g in os.environ["MW_DYTR"].split(";"))
# the "1 min" key (right hand): the finger pointing forward-left (yaw 45-60 toward the midline), ok 0.5-2.5 mm arm-only
MIN_YTR = ((-45.0, 0.0, 45.0), (-60.0, 0.0, 45.0), (-45.0, 0.0, 90.0), (-60.0, -15.0, 0.0))
F_SET_DOOR, F_MAX_DOOR = ENV("S16_FSD", "10.0"), 13.0   # N: the door key needs 7-8 N (rig; 8 N in a dev run); rubric C3 full <= 15 N
F_SET_MIN, F_MAX_MIN = 5.0, 7.5     # N: the "1 min" key needs ~4 N (dev run); rubric C3 full <= 8 N
# --- left hand hooks the ajar door's free edge and swings it open
HOOK_Q = {"L_index_mcp_flex": 0.5, "L_index_curl": 1.5, "L_middle_mcp_flex": 0.5, "L_middle_curl": 1.5,
          "L_ring_mcp_flex": 0.5, "L_ring_curl": 1.5, "L_little_mcp_flex": 0.5, "L_little_curl": 1.5,
          "L_index_mcp_abd": 0.0, "L_thumb_cmc_flex": 0.1, "L_thumb_cmc_abd": 0.6, "L_thumb_cmc_opp": 0.4,
          "L_thumb_mcp_flex": 0.15, "L_thumb_ip_flex": 0.15}   # fingers curled into a hook, thumb clear (the earlier SHUT_Q)
HOOK_EDGE_IN = ENV("S16_HEI", "0.015")   # m: the hooked pads land this far in from the free edge, on the inner face
HOOK_Z = ENV("S16_HZ", "0.13")           # m above the door's bottom edge (door 0.262 tall): mid-height
HOOK_PRE = ENV("S16_HPRE", "0.045")      # m: the reach ends with the pads this far beyond the free edge (they then
                                         # slide in behind it along the face)
HOOK_YAWS = tuple(float(x) for x in os.environ.get("S16_HYAW", "120,90,150").split(","))   # offline IK: ok at 24-45 deg
HOOK_STANDOFF = 0.012     # m: ... and this far off the inner face on the cavity side (the seek closes it)
OPEN_DEG = ENV("S16_OPEN", "85.0")       # chosen: past the 70 deg the rubric needs, short of the 100 deg stop
OPEN_T = ENV("S16_OT", "1.8")            # s: the swing (a person opens a door in ~1-2 s)
OPEN_ROT = ENV("S16_OROT", "0.6")        # chosen: the hooked hand turns by this fraction of the door's turn


def _qR(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def door_frame(ctx):
    i = ctx.info["object_names"].index(MW)
    return np.asarray(ctx.obs["obj_pos"][i], float), _qR(ctx.obs["obj_quat"][i])


def mwc(ctx):
    return ctx.info["constants"]["objects"][MW]


def key_point(ctx, k):
    return np.asarray(mwc(ctx)["buttons"][k]["centre_world"], float)


def extra(ctx, k, default=0.0):
    return float(ctx.obs.get("extra", {}).get(k, default))


def hook_goals(ctx, pf):
    """Left fingers hooked round the ajar door's free edge: distal pads on its inner face HOOK_EDGE_IN from the edge,
    the distal phalanges pointing back toward the hinge; the pose HOOK_PRE beyond the edge (LeafPush's `pre` slides the
    hand in behind it)."""
    p, R = door_frame(ctx)
    W = mwc(ctx)["door"]["width"]
    th = mwc(ctx)["door"]["thickness"]
    c = p + R @ np.array([W - HOOK_EDGE_IN, th, HOOK_Z])
    d = -R[:, 1]                          # opening direction at the inner face (toward the outer side)
    out = []
    for yaw in HOOK_YAWS:
        f = dd.rot_about(d, math.radians(yaw)) @ (-R[:, 0])
        G = dd.pad_pose(pf, c, d, f, HOOK_STANDOFF)
        out.append(Pose(G.p + HOOK_PRE * R[:, 0], G.R))
    return out


PUSH_Q = {"L_index_mcp_flex": 0.2, "L_index_curl": 0.25, "L_middle_mcp_flex": 0.2, "L_middle_curl": 0.25,
          "L_ring_mcp_flex": 0.25, "L_ring_curl": 0.3, "L_little_mcp_flex": 0.25, "L_little_curl": 0.3,
          "L_index_mcp_abd": 0.0, "L_thumb_cmc_flex": 0.1, "L_thumb_cmc_abd": 0.5, "L_thumb_cmc_opp": 0.4,
          "L_thumb_mcp_flex": 0.15, "L_thumb_ip_flex": 0.15}   # fingers nearly flat (the earlier PRESS_Q, left)
PUSH_R = ENV("S16_PR", "0.25")      # m from the hinge along the door: the push point on the inner face
PUSH_YAWS = tuple(float(x) for x in os.environ.get("S16_PYAW", "0,30,-30").split(","))
PUSH_STANDOFF = 0.02


def push_goals(ctx, pf):
    """Flat left finger pads on the ajar door's INNER face PUSH_R from the hinge at HOOK_Z, palm toward the door
    (pushing it open from the cavity side), fingers up turned by PUSH_YAWS about the push direction."""
    p, R = door_frame(ctx)
    th = mwc(ctx)["door"]["thickness"]
    c = p + R @ np.array([PUSH_R, th, HOOK_Z])
    d = -R[:, 1]
    return [dd.pad_pose(pf, c, d, dd.rot_about(d, math.radians(y)) @ np.array([0.0, 0.0, 1.0]), PUSH_STANDOFF)
            for y in PUSH_YAWS]


BACK_T = 0.016     # m: finger thickness: the back of the fingers is this far behind the pad point (dorsal side)


def back_frame(pf):
    """dd.pad_frame turned into the BACK of the fingers: the point on the dorsal side, the normal reversed (the left
    hand sweeps the door open with the back of its fingers, as people push a door aside with the back of the hand)."""
    loc, f, n = pf
    return (np.asarray(loc, float) - BACK_T * np.asarray(n, float), np.asarray(f, float), -np.asarray(n, float))


def back_goals(ctx, bf):
    """The back of the left fingers on the ajar door's INNER face PUSH_R from the hinge at HOOK_Z (the palm toward the
    cavity), fingers up turned by PUSH_YAWS about the push direction (the door's opening direction there)."""
    p, R = door_frame(ctx)
    th = mwc(ctx)["door"]["thickness"]
    c = p + R @ np.array([PUSH_R, th, HOOK_Z])
    d = -R[:, 1]
    return [dd.pad_pose(bf, c, d, dd.rot_about(d, math.radians(y)) @ np.array([0.0, 0.0, 1.0]), PUSH_STANDOFF)
            for y in PUSH_YAWS]


BK_R = ENV("MW_BR", "0.25")       # m from the hinge: the back of the left fingers on the inner face
BK_Z = ENV("MW_BZ", "0.13")       # m above the door's bottom edge
BK_ELEV = tuple(float(x) for x in os.environ.get("MW_BEL", "90").split(","))   # deg: fingers from "toward the hinge" (0) to up (90)
BK_SO = ENV("MW_BSO", "0.02")


def bk_goals(ctx, pf):
    """Back of the left fingers (pf = a pads frame; turned by back_frame) on the door's INNER face BK_R from the hinge,
    the fingers in the face's plane, BK_ELEV above the direction toward the hinge."""
    bf = back_frame(pf)
    p, R = door_frame(ctx)
    th = mwc(ctx)["door"]["thickness"]
    c = p + R @ np.array([BK_R, th, BK_Z])
    d = -R[:, 1]
    out = []
    for e in BK_ELEV:
        f = math.cos(math.radians(e)) * (-R[:, 0]) + math.sin(math.radians(e)) * np.array([0.0, 0.0, 1.0])
        out.append(dd.pad_pose(bf, c, d, f, BK_SO))
    return out


SHUT_EDGE_IN = ENV("S16_SEI", "0.015")   # m: the shutting hook's pads land this far in from the free edge (outer face)
SHUT_YAWS = tuple(float(x) for x in os.environ.get("S16_SYAW", "0,30,-30,60,-60").split(","))
FLAT_R = ENV("S16_FR", "0.25")            # m from the hinge: the flat pads push the outer face here
FLAT_YAWS = tuple(float(x) for x in os.environ.get("S16_FYAW", "0,30,-30,60").split(","))


def shut_hook_goals(ctx, pf):
    """Left fingers hooked round the open door's free edge from the cavity side: distal pads on its OUTER face
    SHUT_EDGE_IN from the edge, pulling it shut (push direction = the closing direction at the outer face)."""
    p, R = door_frame(ctx)
    W = mwc(ctx)["door"]["width"]
    c = p + R @ np.array([W - SHUT_EDGE_IN, 0.0, HOOK_Z])
    d = R[:, 1]
    return [dd.pad_pose(pf, c, d, dd.rot_about(d, math.radians(y)) @ (-R[:, 0]), HOOK_STANDOFF) for y in SHUT_YAWS]


def flat_goals(ctx, pf):
    """Flat left finger pads on the door's OUTER face FLAT_R from the hinge at HOOK_Z, fingers toward the free edge
    turned by FLAT_YAWS about the push (closing) direction."""
    p, R = door_frame(ctx)
    c = p + R @ np.array([FLAT_R, 0.0, HOOK_Z])
    d = R[:, 1]
    return [dd.pad_pose(pf, c, d, dd.rot_about(d, math.radians(y)) @ R[:, 0], PUSH_STANDOFF) for y in FLAT_YAWS]


def hook_pre(ctx):
    p, R = door_frame(ctx)
    return HOOK_PRE * R[:, 0]


class DoorLeaf(dd.Leaf):
    """dd.Leaf for the microwave door: its hinge is published under constants[...]["door"] and logged as extra
    microwave_door_q (dd.Leaf expects ["joint"] and <name>_q)."""

    def __init__(self, ctx, name: str):
        j = mwc(ctx)["door"]
        self.name, self.hinge = name, True
        self.axis = dd.unit(np.asarray(j["axis_world"], float))
        self.pivot = np.asarray(j["pivot_world"], float)
        self.range = tuple(float(x) for x in j["range"])

    def q(self, ctx) -> float:
        return extra(ctx, "microwave_door_q")


class DoorPush(dd.LeafPush):
    """dd.LeafPush on the microwave door (DoorLeaf)."""

    def start(self, ctx):
        if self.tol is None:
            self.tol = math.radians(1.0)
        super().start(ctx)
        self.leaf = DoorLeaf(ctx, self.leaf_name)
        self.q0 = self.q_cmd = self.leaf.q(ctx)


def st(c, name):
    return c.blackboard.get("steps", {}).get(name)



from hoigenbench.skills import motion as M  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.reach import ArmDriver, write  # noqa: E402

# --- RIGHT hand takes the ajar door by its free edge (fingers hooked round it onto the inner face, palm toward
# the person) and swings it open with a flick; the door coasts past 70 deg (hinge friction 0.15 N m: coast ~0.137 w^2 rad)
RHOOK_TIGHT = {k.replace("L_", "R_"): v for k, v in HOOK_Q.items()}
_c = ENV("MW_RHC", "0.7")      # finger curl (PIP+DIP) of the edge hook; MCP below
_m = ENV("MW_RHM", "0.25")
RHOOK_FLAT = {"R_index_mcp_flex": _m, "R_index_curl": _c, "R_middle_mcp_flex": _m, "R_middle_curl": _c,
              "R_ring_mcp_flex": ENV("MW_RLM", "0.35"), "R_ring_curl": ENV("MW_RLC", "0.9"),
              "R_little_mcp_flex": ENV("MW_RLM", "0.35"), "R_little_curl": ENV("MW_RLC", "0.9"),
              "R_index_mcp_abd": 0.0, "R_thumb_cmc_flex": ENV("MW_THF", "0.1"), "R_thumb_cmc_abd": ENV("MW_THA", "0.6"),
              "R_thumb_cmc_opp": ENV("MW_THO", "0.4"), "R_thumb_mcp_flex": 0.15, "R_thumb_ip_flex": 0.15}
RHOOK_Q = RHOOK_FLAT if os.environ.get("MW_RHQ", "flat") == "flat" else RHOOK_TIGHT
RH_IN = ENV("MW_RHIN", "0.07")        # m: pads this far in from the free edge on the inner face
RH_Z = ENV("MW_RHZ", "0.23")           # m above the door's bottom edge
RH_PRE = ENV("MW_RHPRE", "0")       # m: reach ends this far beyond the free edge (+door x), then slides in
RH_YAWS = tuple(float(x) for x in os.environ.get("MW_RHYAW", "-75,-60").split(","))
RH_SO = ENV("MW_RHSO", "0.006")        # m standoff off the inner face
FL_QREL = math.radians(ENV("MW_QREL", "40"))   # door angle at release
FL_W = ENV("MW_W", "2.4")              # rad/s at release
FL_TDEC = ENV("MW_TDEC", "0.25")       # s: hand deceleration after release
FL_LEAD = ENV("MW_LEAD", "0.010")      # m: pads lead the door face (push depth) during the pull
FL_ROT = ENV("MW_FROT", "0.5")
FL_BACK = ENV("MW_BACK", "0.04")     # m: after the flick the hand backs off the door's inner face


def rhook_goals(ctx, pf):
    p, R = door_frame(ctx)
    W = mwc(ctx)["door"]["width"]
    th = mwc(ctx)["door"]["thickness"]
    c = p + R @ np.array([W - RH_IN, th, RH_Z])
    d = -R[:, 1]
    out = []
    for yaw in RH_YAWS:
        f = dd.rot_about(d, math.radians(yaw)) @ (-R[:, 0])
        G = dd.pad_pose(pf, c, d, f, RH_SO)
        out.append(Pose(G.p + rh_pre(ctx), G.R))
    return out


RH_PREY = ENV("MW_RHPREY", "0")     # m: ... and this far out in front of the door (-door y) before the slide-in


def rh_pre(ctx):
    R = door_frame(ctx)[1]
    return RH_PRE * R[:, 0] - RH_PREY * R[:, 1] + np.array([0.0, 0.0, ENV("MW_RHPREZ", "0.08")])   # + a vertical pre (fingers-down hook)


RH_MODE = os.environ.get("MW_RHMODE", "side")
RT_DZ = ENV("MW_RTDZ", "0.045")     # m below the door's top edge: the pads (top mode: fingers down into the gap)
RT_PRE = ENV("MW_RTPRE", "0.06")    # m: the reach ends this far above, then descends into the gap
RT_TILTS = tuple(float(x) for x in os.environ.get("MW_RTTILT", "0,20,-20,40").split(","))


def rtop_goals(ctx, pf):
    """Right fingers pointing DOWN into the gap behind the ajar door's free top corner, pads on the inner face."""
    p, R = door_frame(ctx)
    dc = mwc(ctx)["door"]
    W, th, H = dc["width"], dc["thickness"], dc.get("height", 0.262)
    c = p + R @ np.array([W - RH_IN, th, H - RT_DZ])
    d = -R[:, 1]
    out = []
    for tl in RT_TILTS:
        f = dd.rot_about(d, math.radians(tl)) @ np.array([0.0, 0.0, -1.0])
        G = dd.pad_pose(pf, c, d, f, RH_SO)
        out.append(Pose(G.p + np.array([0.0, 0.0, RT_PRE]), G.R))
    return out


class ArcFling(Skill):
    """Hooked pads behind the door's free edge: slide in (pre), pull along the arc with rising speed (q ~ s^2) to q_rel
    at w_rel, decelerate the hand (the door leaves the fingers and coasts), hold. Open-loop wrist path from the door's
    measured angle at the start; reads obs only."""
    name = "arc_fling"

    def __init__(self, side, pre_fn, q_rel, w_rel, T_dec, lead, rot_frac, hand_q, pad_loc, T_pre=0.4):
        self.side, self.pre_fn, self.q_rel, self.w, self.T_dec = side, pre_fn, q_rel, w_rel, T_dec
        self.lead, self.rot_frac, self.hand_q, self.T_pre = lead, rot_frac, dict(hand_q), T_pre
        self.pad_loc = np.asarray(pad_loc, float)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = 6.0
        self.t_expected_end = None

    def start(self, ctx):
        self.leaf = DoorLeaf(ctx, MW)
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.to_wrist(ctx, rebase=True)
        drv.homing = False
        drv.keep_out = ctx.kin.default_keep_outs(ctx.scene, self.side, grasp=(MW,), cross_body=True)
        self.W0 = drv.commanded_wrist(ctx)
        self.pre = np.asarray(self.pre_fn(ctx), float)
        self.q0 = self.q_cmd = self.leaf.q(ctx)
        self.T = 2.0 * (self.q_rel - self.q0) / self.w
        self.d0 = -door_frame(ctx)[1][:, 1]
        self.phase, self.t_ph, self.k_pre, self.dep = "pre", ctx.t, 1.0, 0.0
        drv.track = dd._FnTrack(self.goal)
        self.t_expected_end = ctx.t + self.T_pre + self.T + self.T_dec + 0.5
        ctx.mark(skill=self.name, event="start", q0=round(math.degrees(self.q0), 1), T=round(self.T, 3))

    def goal(self, t):
        W0p = self.W0[0] - self.pre
        c0 = W0p + self.W0[1] @ self.pad_loc
        c1, _ = self.leaf.move(c0, np.eye(3), self.q0, self.q_cmd)
        Rr = dd.rot_about(self.leaf.axis, self.rot_frac * (self.q_cmd - self.q0)) @ self.W0[1]
        d = self.leaf.dir(self.d0, self.q0, self.q_cmd)
        return c1 - Rr @ self.pad_loc + self.k_pre * self.pre + self.dep * d, Rr

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, self.hand_q)
        ctx.cmd.stiff(f"{self.side}_hand", 1.0)
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        tau = ctx.t - self.t_ph
        if self.phase == "pre":
            self.k_pre = 1.0 - M.minjerk(tau / self.T_pre)
            if tau >= self.T_pre:
                self.k_pre, self.phase, self.t_ph = 0.0, "pull", ctx.t
                ctx.mark(skill=self.name, event="pull", q=round(math.degrees(self.leaf.q(ctx)), 1),
                         F=round(dd.hand_force_on(ctx, self.side, (MW,)), 1))
        elif self.phase == "pull":
            s = min(1.0, tau / self.T)
            self.q_cmd = self.q0 + (self.q_rel - self.q0) * s * s
            self.dep = self.lead * min(1.0, tau / 0.1)
            if s >= 1.0:
                self.phase, self.t_ph = "dec", ctx.t
                ctx.mark(skill=self.name, event="release", q=round(math.degrees(self.leaf.q(ctx)), 1))
        elif self.phase == "dec":
            u = min(1.0, tau / self.T_dec)
            self.q_cmd = self.q_rel + self.w * self.T_dec * (u - 0.5 * u * u)
            self.dep = self.lead - (self.lead + FL_BACK) * M.minjerk(u)     # leave along the inner normal while the door coasts
            if u >= 1.0:
                self.phase, self.t_ph = "hold", ctx.t
                ctx.mark(skill=self.name, event="dec_end", q=round(math.degrees(self.leaf.q(ctx)), 1))
        elif self.phase == "hold":
            self.dep = -FL_BACK
            if tau > 0.15:
                ctx.mark(skill=self.name, event="done", q=round(math.degrees(self.leaf.q(ctx)), 1))
                drv.update(ctx)
                return Status.DONE
        drv.update(ctx)
        return Status.RUNNING


CL_R = ENV("MW_CLR", "0.18")      # m from the hinge: the left pads on the door's OUTER face
CL_Z = ENV("MW_CLZ", "0.13")      # m above the door's bottom edge
CL_Y0 = ENV("MW_CLY0", "180")     # deg: finger direction about the push normal at the start (0 = toward the free edge, 180 = hinge)
CL_Y1 = ENV("MW_CLY1", "225")     # ... at the end of the sweep (the hand rolls from fingers-forward to fingers-down)
CL_YS = ENV("MW_CLYS", "0.5")      # the roll is done by this fraction of the sweep
CL_PRE_R = ENV("MW_CLPR", "0.06")  # m: the reach ends this far beyond (along the door) and ...
CL_PRE_N = ENV("MW_CLPN", "0.04")  # ... this far outside the outer face; the pre phase slides in


def door_R(q):
    """door frame rotation at angle q (rad, + = open): about the hinge axis (world -z)."""
    # 12-06: include the housing's yaw (task v3 turns the oven 25 deg); 0 on the old layout
    return dd.rot_about(np.array([0.0, 0.0, 1.0]), _YAW0) @ dd.rot_about(np.array([0.0, 0.0, -1.0]), q)


_YAW0 = 0.0


def close_pose(ctx, pf, q, yaw_deg, depth=0.0):
    """wrist pose: pads on the outer face (CL_R, CL_Z) of the door at angle q, pushed `depth` m into it."""
    p = np.asarray(mwc(ctx)["door"]["pivot_world"], float)
    R = door_R(q)
    c = p + R @ np.array([CL_R, 0.0, CL_Z])
    d = R[:, 1]
    return dd.pad_pose(pf, c, d, dd.rot_about(d, math.radians(yaw_deg)) @ R[:, 0], -depth)


def close_pre(ctx):
    q = extra(ctx, "microwave_door_q")
    R = door_R(q)
    return CL_PRE_R * R[:, 0] - CL_PRE_N * R[:, 1]


class ArcClose(Skill):
    """Left pads on the open door's outer face: slide in (pre), push it shut along its arc (minimum-jerk door-angle
    command, never more than LAG ahead of the measured door; the pads lead the face by `lead`), the hand rolling from
    yaw0 to yaw1 with the sweep; hold at the latch, back off. Per-tick IK through ArmDriver; reads obs only."""
    name = "arc_close"
    LAG = math.radians(12.0)

    def __init__(self, side, pf, hand_q, T=1.6, lead=0.008, q_end=-0.03, T_pre=0.5, T_hold=0.3, back=0.04):
        self.side, self.pf, self.hand_q, self.T, self.lead, self.q_end = side, pf, dict(hand_q), T, lead, q_end
        self.T_pre, self.T_hold, self.back = T_pre, T_hold, back
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = 8.0
        self.t_expected_end = None

    def start(self, ctx):
        self.leaf = DoorLeaf(ctx, MW)
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.to_wrist(ctx, rebase=True)
        drv.homing = False
        drv.keep_out = ctx.kin.default_keep_outs(ctx.scene, self.side, grasp=(MW,), cross_body=True,
                                                 **({"trunk": {"chair": True, "upper": True}} if ENV("MW_CLKO", "1") else {}))
        self.q0 = self.q_cmd = self.leaf.q(ctx)
        self.pre0 = close_pre(ctx)
        self.phase, self.t_ph, self.k_pre, self.dep, self.u = "pre", ctx.t, 1.0, 0.0, 0.0
        drv.track = dd._FnTrack(self.goal)
        ctx.mark(skill=self.name, event="start", q0=round(math.degrees(self.q0), 1))

    def goal(self, t):
        s = float(np.clip((self.q0 - self.q_cmd) / max(self.q0, 1e-3), 0.0, 1.0))
        sy = M.minjerk(min(1.0, s / max(CL_YS, 1e-3)))
        P = close_pose(self._ctx, self.pf, self.q_cmd, CL_Y0 + sy * (CL_Y1 - CL_Y0), self.dep)
        return P.p + self.k_pre * self.pre0, P.R

    def step(self, ctx):
        self._ctx = ctx
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, self.hand_q)
        ctx.cmd.stiff(f"{self.side}_hand", 1.0)
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        tau = ctx.t - self.t_ph
        qm = self.leaf.q(ctx)
        if self.phase == "pre":
            self.k_pre = 1.0 - M.minjerk(tau / self.T_pre)
            if tau >= self.T_pre:
                self.k_pre, self.phase, self.t_ph = 0.0, "push", ctx.t
                ctx.mark(skill=self.name, event="push", q=round(math.degrees(qm), 1))
        elif self.phase == "push":
            self.u = min(1.0, self.u + ctx.dt / self.T)
            qd = self.q0 + (self.q_end - self.q0) * M.minjerk(self.u)
            self.q_cmd = max(qd, qm - self.LAG)
            self.dep = self.lead * min(1.0, tau / 0.15)
            if self.u >= 1.0 and (qm < math.radians(1.0) or tau > self.T + 1.0):
                self.phase, self.t_ph = "hold", ctx.t
                ctx.mark(skill=self.name, event="shut", q=round(math.degrees(qm), 2),
                         latched=extra(ctx, "microwave_latched", 0.0))
        elif self.phase == "hold":
            if tau >= self.T_hold:
                self.phase, self.t_ph = "back", ctx.t
        elif self.phase == "back":
            u = M.minjerk(min(1.0, tau / 0.4))
            self.dep = self.lead - (self.lead + self.back) * u
            if u >= 1.0:
                ctx.mark(skill=self.name, event="done", q=round(math.degrees(qm), 2))
                drv.update(ctx)
                return Status.DONE
        drv.update(ctx)
        return Status.RUNNING


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        frameL = B.finger_frame(ctx, "L")
        _hq0 = mwc(ctx)["housing"]["quat"]          # the panel faces -y of the (turned) housing
        _yw0 = 2.0 * math.atan2(float(_hq0[3]), float(_hq0[0]))
        nrm = np.array([math.sin(_yw0), -math.cos(_yw0), 0.0])
        global _YAW0
        _YAW0 = _yw0
        kd = key_point(ctx, "door")
        unlatched = lambda c: extra(c, "microwave_latched", 1.0) < 0.5
        popped = lambda c: extra(c, "microwave_door_q") > math.radians(ENV("MW_POPQ", "8"))
        LMODE = os.environ.get("MW_LMODE", "rfling")
        RESUMED = bool(info.get("start")) and STAGE in ("bowl", "full_dev")   # DEV snapshot resume: later steps only
        # (v3 layout): the door key is right of the midline -> the RIGHT index presses it (step names kept)
        DS = os.environ.get("MW_DS") or ("R" if float(kd[0]) > -0.05 else "L")   # R index up to 5 cm left of the midline
        frameD = frameL if DS == "L" else B.finger_frame(ctx, "R")
        DYTR = DOOR_YTR if DS == "L" else ((0.0, -25.0, 90.0), (-15.0, -25.0, 90.0), (0.0, -35.0, 90.0), (0.0, -25.0, 45.0),
                                           (0.0, 0.0, 90.0), (-15.0, 0.0, 90.0))   # the panel faces the R shoulder (v3)
        steps = [
            Step("R_door_via0", B.JointReach(DS, lambda c: B.press_poses(c, DS, np.array([kd[0] + 0.10, -0.10, 0.92]), nrm, gap=0.0,
                                                                         yaw_tilt_roll=DYTR, frame=frameD),
                                             hand_q=B.point_q(DS), selfcol=0.005, min_T=0.9), lane=DS),
            # the key is 15 cm in from the table edge (v3): rise above the table first (a direct joint path hits its underside)
            Step("R_door_via", B.JointReach(DS, lambda c: B.press_poses(c, DS, kd + np.array([0.0, 0.0, ENV("MW_DVZ", "0.07")]), nrm,
                                                                        gap=ENV("MW_DVG", "0.12"), yaw_tilt_roll=DYTR, frame=frameD),
                                            hand_q=B.point_q(DS), selfcol=0.005, min_T=0.7), lane=DS, after="R_door_via0"),
            Step("L_door_reach", B.JointReach(DS, lambda c: B.press_poses(c, DS, kd, nrm, gap=PRESS_GAP,
                                                                          yaw_tilt_roll=DYTR, frame=frameD),
                                              hand_q=B.point_q(DS), selfcol=0.005, servo=True, min_T=0.6), lane=DS, after="R_door_via"),
            Step("L_door_press", PT.JointPress(DS, kd, nrm, (DOOR_KEY,), unlatched, F_set=F_SET_DOOR,
                                               F_max=F_MAX_DOOR, seek_max=0.06), lane=DS, after="L_door_reach"),
        ]
        if LMODE == "corner":
            from _lib import drvsync as DSY
            pfL = dd.pad_frame(ctx, "L", B.point_q("L"), fingers=("Index",), point="tips")
            pre = np.array([ENV("MW_LCX", "0.065"), ENV("MW_LCY", "0.012"), 0.0])
            steps += [
                Step("L_corner", DSY.synced(ArcFling("L", lambda c: pre, FL_QREL, FL_W, FL_TDEC, FL_LEAD, ENV("MW_LROT", "0.0"),
                                                      B.point_q("L"), pfL[0], T_pre=ENV("MW_LCT", "0.6"))),
                     lane="L", after="L_door_press"),
                Step("L_home1", Home("L", T=1.5), lane="L", after="L_corner", overlap_s=0.1),
            ]
            return Plan(*steps)
        if LMODE in ("rswipe", "rfling"):
            # the door pops to ~24 deg (the pressing hand is right of the free edge's path); the RIGHT hand, flat,
            # palm toward the person, fingers toward the hinge, enters the wedge behind the door from the right and
            # swipes it open (pads, then the fingertips, on the inner face)
            from _lib import drvsync as DSY
            from _lib import finehand as FH
            from _lib import retrace as RT
            from _lib import jointhome as JH
            RFLAT_Q = {k.replace("L_", "R_"): v for k, v in PUSH_Q.items()}
            RFLAT_Q.update({"R_thumb_cmc_abd": ENV("MW_RTA", "0.1"), "R_thumb_cmc_opp": ENV("MW_RTO", "0.0"),
                            "R_thumb_cmc_flex": ENV("MW_RTF", "0.0")})      # thumb flat beside the index (it hit the door first)
            pfR = dd.pad_frame(ctx, "R", RFLAT_Q, point="pads")
            if LMODE == "rfling":
                # flat right pads on the inner face; the wrist rides the door's arc with constant angular
                # acceleration (q ~ s^2) through 70 deg, so the door's inertia keeps it on the pads (no kicks), then the
                # hand decelerates and leaves along the inner normal while the door coasts on
                opening = ArcFling("R", rh_pre, math.radians(ENV("MW_RQREL", "110")), ENV("MW_RW", "2.2"),
                                   ENV("MW_RTDEC", "0.3"), ENV("MW_RLEAD", "0.008"), ENV("MW_RROT", "0.3"),
                                   RFLAT_Q, pfR[0], T_pre=ENV("MW_RTPRE", "0.5"))
            else:
                opening = DoorPush("R", MW, math.radians(OPEN_DEG), lambda c: -door_frame(c)[1][:, 1],
                                   RFLAT_Q, T=ENV("MW_OT", "2.0"), parts=(MW,), pre=rh_pre,
                                   rot_frac=ENV("MW_RROT", "0.3"), pad_loc=pfR[0],
                                   retract=ENV("MW_RRET", "0.05"), f_set=ENV("MW_RFS", "4.0"),
                                   T_pre=ENV("MW_RTPRE", "0.5"))
            steps += [
                (Step("L_home1", FH.JointPath("L", RT.Retrace("L").knots(hand_q=B.point_q("L"), skip_last=0),
                                             T=ENV("MW_LHT", "1.3")), lane="L", after="L_door_press")
                 if not os.environ.get("MW_LPARK") else
                 # 12-06: the left hand rests flat on the table right of the door's arc (at home its elbow stops the
                 # door at ~80 deg); pp_reach starts from there
                 Step("L_park", B.JointReach("L", lambda c: [dd.pad_pose(dd.pad_frame(c, "L", PUSH_Q, point="pads"),
                                              np.array([ENV("MW_LPX", "0.0"), ENV("MW_LPY", "-0.27"), ENV("MW_LPZ", "0.74")]),
                                              np.array([0.0, 0.0, -1.0]), dd.rot_about(np.array([0.0, 0.0, 1.0]), math.radians(yw)) @ np.array([0.0, 1.0, 0.0]),
                                              ENV("MW_LPSO", "0.012")) for yw in (0.0, -20.0, 20.0, -40.0)],
                                              hand_q=PUSH_Q, selfcol=0.005), lane="L", after="L_door_press")),
                Step("R_reach", B.JointReach("R", lambda c: rhook_goals(c, pfR), hand_q=RFLAT_Q, grasp=MW,
                                             selfcol=0.005, servo=True), lane="R", after="L_door_press",
                     overlap_s=0.15, when=popped),
                Step("R_open", DSY.synced(opening), lane="R", after="R_reach"),
                Step("R_home1", JH.JointHome("R", T=ENV("MW_RHT", "1.6"), scene=("table", "microwave", "microwave_housing")),
                     lane="R", after="R_open", overlap_s=0.1),
            ]
            if STAGE == "close2" and info.get("start"):
                CQ = PUSH_Q
                pfC = dd.pad_frame(ctx, "L", CQ, point="pads")
                def cgoal(c, extra_r=0.0, extra_n=0.0):
                    q = extra(c, "microwave_door_q")
                    R = door_R(q)
                    P = close_pose(c, pfC, q, CL_Y0)
                    return Pose(P.p + close_pre(c) + extra_r * R[:, 0] - extra_n * R[:, 1], P.R)
                return Plan(
                    Step("L_close_via", B.JointReach("L", lambda c: cgoal(c, ENV("MW_CLVR", "0.06"), ENV("MW_CLVN", "0.0")),
                                                     hand_q=CQ, grasp=MW, selfcol=0.005), lane="L"),
                    Step("L_close_reach", B.JointReach("L", lambda c: cgoal(c), hand_q=CQ, grasp=MW, selfcol=0.005,
                                                       servo=True), lane="L", after="L_close_via"),
                    Step("L_close", DSY.synced(ArcClose("L", pfC, CQ, T=ENV("MW_CLT", "2.6"), lead=ENV("MW_CLLEAD", "0.008"))),
                         lane="L", after="L_close_reach"),
                    Step("L_home3", JH.JointHome("L", T=1.6, scene=("table", "microwave", "microwave_housing")),
                         lane="L", after="L_close", overlap_s=0.1))
            if STAGE == "close" and info.get("start"):
                # DEV: left flat pads on the open door's OUTER face (FLAT_R from the hinge), push it shut
                CQ = PUSH_Q if os.environ.get("MW_CQ", "flat") == "flat" else HOOK_Q
                pfC = dd.pad_frame(ctx, "L", CQ, point="pads" if CQ is PUSH_Q else "hook")
                gfn = flat_goals if CQ is PUSH_Q else shut_hook_goals
                cpre = lambda c: -ENV("MW_CPRE", "0.03") * door_frame(c)[1][:, 1]
                return Plan(
                    Step("L_close_reach", B.JointReach("L", lambda c: [Pose(G.p + cpre(c), G.R) for G in gfn(c, pfC)],
                                                       hand_q=CQ, grasp=MW, selfcol=0.005, servo=True), lane="L"),
                    Step("L_close", DSY.synced(DoorPush("L", MW, math.radians(ENV("MW_CQT", "0")), lambda c: door_frame(c)[1][:, 1], CQ,
                                                        T=ENV("MW_CT", "1.6"), parts=(MW,), pre=cpre, rot_frac=ENV("MW_CROT", "1.0"),
                                                        pad_loc=pfC[0], retract=ENV("MW_CRET", "0.05"), f_set=ENV("MW_CFS", "4.0"))),
                         lane="L", after="L_close_reach"),
                    Step("L_home3", JH.JointHome("L", T=1.6, scene=("table", "microwave", "microwave_housing")),
                         lane="L", after="L_close", overlap_s=0.1))
            if STAGE in ("ho", "ho_full"):
                # right picks (CoverRim, near-right rim), hands over mid-air to the left (CoverRim, near rim),
                # left sets it on the turntable centre
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                import handoff as HO
                from _lib import coverrim as CR
                from _lib import rimgrip as RG
                RES = bool(info.get("start")) and STAGE == "ho"
                Hc = np.array([float(v) for v in os.environ.get("MW_HO", "0.06,0.0,0.90").split(",")])
                def Rz(d):
                    a = math.radians(d)
                    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
                HOV = 0.03
                BKO = {"mounted": "geom", "trunk": {"chair": True, "upper": True}}
                RAZ = tuple(float(x) for x in os.environ.get("MW_HRAZ", "-75").split(","))
                LAZ = tuple(float(x) for x in os.environ.get("MW_HLAZ", "-110").split(","))
                gR = lambda c: RG.rim_grasps(c, "R", "bowl", RAZ, shape=CR.CoverRimShape.of(c, "R", "bowl"), approach_deg=60)
                gL = lambda c: RG.rim_grasps(c, "L", "bowl", LAZ, shape=CR.CoverRimShape.of(c, "L", "bowl"), approach_deg=60)
                goalR = lambda c: Pose(Hc - np.array([0, 0, HOV]), Rz(ENV("MW_HRYAW", "0")))
                tt = mwc(ctx)["turntable"]
                goalL = lambda c: Pose(np.array([tt["centre_world"][0], tt["centre_world"][1], tt["top_z_world"]]),
                                       Rz(ENV("MW_HLYAW", "0")))
                give = Step("R_give", HO.Giver("R", "bowl", gR, goalR, apex=ENV("MW_HAPEX", "0.06"), hover=HOV, trunk=True,
                                               keep_out_kw=BKO), lane="R", **({} if RES else {"after": "R_home1"}))
                take = Step("L_take", HO.Taker("L", "bowl", gL, goalL, apex=ENV("MW_HLAPEX", "0.03"), trunk=True,
                                               keep_out_kw=BKO), lane="L",
                            when=lambda c: "ho_rhold" in c.blackboard)
                hs = ("table", "microwave", "microwave_housing")
                rh = Step("R_home2", JH.JointHome("R", T=1.6, scene=hs), lane="R", after="R_give", overlap_s=0.1)
                lh = Step("L_home2", JH.JointHome("L", T=1.6, scene=hs), lane="L", after="L_take", overlap_s=0.1)
                if RES:
                    return Plan(give, take, rh, lh)
                steps += [give, take, rh, lh]
                return Plan(*steps)
            if STAGE in ("rpp", "rpp_full", "pair_full"):
                # RIGHT hand side rim pinch (thumb on the cover, finger pads on the flared outer wall, pinch axis
                # 45 deg down-out = along the wall's normal at the pads), carried onto the turntable with a held lean
                from _lib import pickplace as PP
                RES = bool(info.get("start")) and STAGE == "rpp"
                AZS = tuple(float(x) for x in os.environ.get("MW_PAZ", "-20,-35,-5").split(","))
                THS = tuple(float(x) for x in os.environ.get("MW_PTH", "0,30,-30,60").split(","))
                UT = math.radians(ENV("MW_PUT", "53"))      # pinch axis below horizontal
                FZ = ENV("MW_PFZ", "0.035")                  # finger pad height over the bowl base
                def pgrasps(c):
                    o = c.scene.obj("bowl")
                    p0 = np.asarray(o.pos, float)
                    out = []
                    for az in AZS:
                        a_ = math.radians(az)
                        er = np.array([math.cos(a_), math.sin(a_), 0.0])
                        ez = np.array([0.0, 0.0, 1.0])
                        rf = 0.0795 - (0.053 - FZ) * 0.73 + 0.004       # outer wall radius at the finger pads (+ pad)
                        fin = p0 + rf * er + FZ * ez
                        u = math.cos(UT) * er - math.sin(UT) * ez
                        w = (0.058 - FZ) / math.sin(UT)                   # thumb pad on the cover top (z +0.0577)
                        cc = fin - 0.5 * w * u
                        a0 = np.cross(u, np.cross(np.array([0.0, 1.0, 0.0]), u))   # forward, made normal to u
                        a0 /= np.linalg.norm(a0)
                        for th in THS:
                            t_ = math.radians(th)
                            aa = math.cos(t_) * a0 + math.sin(t_) * np.cross(u, a0)
                            out.append({"c": cc, "u": u, "a": aa, "w": float(w), "fingers": int(ENV("MW_PNF", "3")), "az": az, "th": th})
                    return out
                tt = mwc(ctx)["turntable"]
                PYAW = ENV("MW_PYAW", "15")
                pa = math.radians(PYAW)
                Rg = np.array([[math.cos(pa), -math.sin(pa), 0], [math.sin(pa), math.cos(pa), 0], [0, 0, 1.0]])
                pgoal = lambda c: Pose(np.array([tt["centre_world"][0] + ENV("MW_PGX", "0.0"), tt["centre_world"][1] + ENV("MW_PGY", "0.0"),
                                                 tt["top_z_world"]]), Rg)
                if os.environ.get("MW_PGOAL"):
                    gx, gy, gz = [float(x) for x in os.environ["MW_PGOAL"].split(",")]
                    pgoal = lambda c: Pose(np.array([gx, gy, gz]), Rg)
                PKO = {"mounted": "geom", "trunk": {"chair": True, "upper": True}}
                BOWL = os.environ.get("MW_BOWL", "0") == "1"
                if BOWL:
                    sys.path.insert(0, str(Path(__file__).resolve().parent))
                    import ppx
                VB = [float(x) for x in os.environ.get("MW_VB", "0.07,-0.07,0.815").split(",")]
                VF = [float(x) for x in os.environ.get("MW_VF", "-0.29,-0.07,0.815").split(",")]
                pp = None if not BOWL else ppx.ViaPinchPickPlace("R", "bowl", pgrasps, pgoal, flip=False, trunk_hold={"at": "both"},
                                       obj_vias=(lambda c: [np.array(VB), np.array(VF)]) if os.environ.get("MW_VIA", "1") == "1" else None,
                                       via_base=[1, 3], seg=[(0.0, 0.42), (0.28, 0.42), (0.58, 0.42)],
                                       keep_out_kw=PKO, hold={"N_max": ENV("MW_PNMAX", "25"), "deep": ENV("MW_PDEEP", "0.012"),
                                                                **({"pads": ENV("MW_PPADS", "0")} if ENV("MW_PPADS", "0") > 0 else {})},
                                       effort=1.0, squeeze_max=ENV("MW_PSQ", "0.02"),
                                       apex=ENV("MW_PAPEX", "0.06"), hover=0.02, T_carry=ENV("MW_PTC", "2.4"),
                                       timeout_s=20.0)
                ps = Step("R_bowl", pp, lane="R", **({} if RES else {"after": "R_home1"})) if BOWL else None
                CAFT = "R_bowl" if BOWL else "R_home1"
                rh2 = Step("R_home2", JH.JointHome("R", T=1.8, scene=("table", "microwave", "microwave_housing")),
                           lane="R", after="R_bowl")
                PAIR = STAGE == "pair_full"
                if PAIR:
                    # 12-05: both hands on opposite sides of the small covered bowl (PairHold; bench 5/5),
                    # lifted, carried in front of the opening, slid in level and set on the turntable
                    from _lib import pairhold as PH
                    OFF = (0.0, 0.0, 0.057)                       # hold centre over the bowl base (bench sbowl)
                    tt_c = np.asarray(tt["centre_world"], float)
                    # 12-06: offsets along the oven's own axes (task v3 turns the oven 25 deg toward the person)
                    _hq = mwc(ctx)["housing"]["quat"]                # housing yaw from the scene constants (w x y z)
                    OYAW = math.degrees(2.0 * math.atan2(float(_hq[3]), float(_hq[0])))
                    OEX = np.array([math.cos(math.radians(OYAW)), math.sin(math.radians(OYAW)), 0.0])
                    OEY = np.array([-OEX[1], OEX[0], 0.0])
                    PG = tt_c + ENV("MW_PGX", "0.0") * OEX + ENV("MW_PGY", "-0.04") * OEY   # was -0.085 (bowl 8.5 cm off centre); -0.02 and deeper drop the bowl
                    PG[2] = tt["top_z_world"] + OFF[2]
                    VZ = ENV("MW_PVZ", "0.885")                   # m: hold-centre height of the level entry (bowl base 0.828)
                    def pvia(c, c0, g):
                        v2_ = g + ENV("MW_PVY", "-0.22") * OEY; v2_[2] = VZ
                        v1_ = 0.5 * (c0 + v2_) + np.array([0.0, ENV("MW_PV1Y", "-0.06"), 0.0]); v1_[2] = VZ + 0.03
                        return [v1_, v2_]
                    FUNC = {"wrist_flex": (-48.0, 54.0), "wrist_dev": (-8.0, 18.0), "forearm_pron": (-46.0, 66.0), "elbow_flex": (30.0, 130.0)}
                    def _dump_plan(c, nm, res):
                        dd_ = os.environ.get("MW_DUMP")
                        if dd_:
                            import json as _j
                            r_ = dict(res.report); r_["knot_c"] = [np.round(k_.c, 3).tolist() for k_ in res.knots]
                            Path(dd_).mkdir(parents=True, exist_ok=True)
                            (Path(dd_) / f"{nm}_{c.t:.2f}.json").write_text(_j.dumps(r_, default=str, indent=0))
                    YP, YG = ENV("MW_PYP", "0"), OYAW + ENV("MW_PYG", "15")   # deg: hold yaw at the pick / at the oven mouth (forearm lines)
                    HQO = PH.hand_shape(0.0, thumb={"thumb_cmc_flex": 0.25})
                    def ppre(c, cb):
                        # from the hands' rest on the thighs: rise in front of the chest, then over to before the bowl
                        k0_ = ([PH.Knot(np.array([float(x) for x in os.environ["MW_PK0"].split(",")]), PH.hold_rel(0.15, -20.0, -0.1), YP, HQO,
                                        soft=True, buf=0.02, w_yaw=20.0)] if os.environ.get("MW_PK0") else [])   # lift clear of the table edge first
                        return k0_ + [PH.Knot(np.array([ENV("MW_PAX", "0.03"), ENV("MW_PAY", "-0.17"), ENV("MW_PAZ2", "0.93")]),
                                        PH.hold_rel(0.15, -20.0, -0.1), YP, HQO, soft=True, buf=0.02, w_yaw=20.0),
                                PH.Knot(cb + np.array([0.0, ENV("MW_PV2Y", "-0.12"), ENV("MW_PV2Z", "0.06")]), PH.hold_rel(0.063 + ENV("MW_POPEN", "0.040"), -20.0, -0.1), YP, HQO,
                                        soft=True, buf=0.02, w_yaw=20.0)]
                    psteps, PST = PH.pick_carry_place("bowl", PG, half=0.063, el_deg=-20.0, fz=-0.1, hs=0.05, open_m=ENV("MW_POPEN", "0.040"),
                                                      center_off=OFF, lift_m=ENV("MW_PLIFT", "0.06"), via=pvia,
                                                      plan_kw={"functional": FUNC if os.environ.get("MW_PFUNC", "1") == "1" else True, **({"trunk_limit": dict(zip(("flex", "rot", "lat"), (float(x) for x in os.environ.get("MW_PTL", "25,30,10").split(","))))} if os.environ.get("MW_PTL", "25,30,10") else {})}, hold_kw={"F_hold": ENV("MW_PFH", "14"), "support_frac": 0.3},
                                                      thumb={"thumb_cmc_flex": 0.25}, retreat_up=ENV("MW_PRUP", "0.06"), tag="pp", pre=ppre, on_plan=_dump_plan, yaw=YP, w_yaw=ENV("MW_PWY", "30"))
                    psteps[0].after = "R_home1"                   # L_home1 ends first (4.1 s vs 9.5 s)
                    HQ = PH.hand_shape(0.05, thumb={"thumb_cmc_flex": 0.25})
                    PKW = {"functional": FUNC if os.environ.get("MW_PFUNC", "1") == "1" else True, "allow": ("microwave_turntable",), "trunk_limit": {"flex": 25.0, "rot": 30.0, "lat": 10.0}}
                    def pcarry(c):
                        # the hold turns from the pick yaw to YG on the way (yaws relative to the commanded hold now)
                        po_, Ro_ = PH.obj_pose(c, "bowl")
                        c0 = po_ + Ro_ @ np.asarray(OFF)
                        _, pl_ = PH._cmd_palms(c)
                        ax_ = pl_["R"] - pl_["L"]
                        y0 = math.degrees(math.atan2(ax_[1], ax_[0]))
                        v1, v2 = pvia(c, c0, PG)
                        cs = [c0 + np.array([0.0, 0.0, ENV("MW_PLIFT", "0.06")]), v1, v2, PG + np.array([0.0, 0.0, 0.04]), PG + np.array([0.0, 0.0, -0.008])]
                        ya = [y0, 0.5 * (y0 + YG), YG, YG, YG]
                        ks = PH.carry_knots(c, "bowl", cs, yaws=[a_ - y0 for a_ in ya], w_yaw=[0.0, 10.0, 30.0, 30.0, 30.0], lower_last=1,
                                            hand_q=HQ, center_off=OFF)
                        res = PH.plan_pair(c, ks, obj="bowl", held=True, **PKW)
                        _dump_plan(c, "carry", res)
                        return res
                    psteps[1] = Step("pp_carry", PH.PairMove(pcarry, obj="bowl", hold=True, center_off=OFF, name="pp_carry", timeout_s=25.0,
                                                             F_hold=ENV("MW_PFH", "14"), support_frac=0.3), lane="pair")
                    psteps[1].after, psteps[2].after = "pp_reach", "pp_carry"
                    hsx = ("table", "microwave", "microwave_housing")
                    # 12-06: set down on the turntable front, then the LEFT fingertips push the bowl in along the oven axis
                    def _bfront(c):
                        po_, _ = PH.obj_pose(c, "bowl")
                        p_ = po_ - 0.061 * OEY
                        p_[2] = tt["top_z_world"] + ENV("MW_PSHZ", "0.022")
                        return p_
                    PYTR = ((0.0, -20.0, 90.0), (0.0, -35.0, 90.0), (15.0, -20.0, 90.0), (-15.0, -20.0, 90.0), (0.0, 0.0, 90.0))
                    PUSH = os.environ.get("MW_PUSH", "0") == "1"
                    bsteps_pair = psteps + [Step("R_home2", JH.JointHome("R", T=1.8, scene=hsx), lane="R", after="pp_release")]
                    if PUSH:
                        bsteps_pair += [
                            Step("L_push_pre", B.JointReach("L", lambda c: B.press_poses(c, "L", _bfront(c), -OEY, gap=ENV("MW_PSHG", "0.04"),
                                                                                        yaw_tilt_roll=PYTR), hand_q=B.point_q("L"),
                                                            grasp="bowl", selfcol=0.005, min_T=1.2), lane="L", after="pp_release"),
                            Step("L_push", B.JointReach("L", lambda c: B.press_poses(c, "L", _bfront(c), -OEY, gap=-ENV("MW_PSH", "0.065"),
                                                                                    yaw_tilt_roll=PYTR), hand_q=B.point_q("L"),
                                                        grasp="bowl", selfcol=0.005, min_T=ENV("MW_PSHT", "1.6")), lane="L", after="L_push_pre"),
                            Step("L_home2", JH.JointHome("L", T=1.8, scene=hsx, trunk=os.environ.get("MW_H2TRK", "1") == "1"), lane="L", after="L_push")]
                    else:
                        bsteps_pair += [Step("L_home2", JH.JointHome("L", T=1.8, scene=hsx, trunk=os.environ.get("MW_H2TRK", "1") == "1"), lane="L", after="pp_release")]
                    CAFT = "L_home2"
                more = []
                if os.environ.get("MW_CLOSE", "1") == "1":
                    # ArcClose (left flat pads on the door's outer face), after the bowl is released
                    CQ = PUSH_Q
                    pfC = dd.pad_frame(ctx, "L", CQ, point="pads")
                    def cgoal(c, extra_r=0.0, extra_n=0.0):
                        q = extra(c, "microwave_door_q")
                        R = door_R(q)
                        P = close_pose(c, pfC, q, CL_Y0)
                        return Pose(P.p + close_pre(c) + extra_r * R[:, 0] - extra_n * R[:, 1], P.R)
                    hs = ("table", "microwave", "microwave_housing")
                    if os.environ.get("MW_CLMODE", "flick") == "flick":
                        # 12-06: near-hinge palm FLICK. Plan-time (probe, armplan posture adl): a flat L palm on
                        # the outer face of the 100-deg door is natural only <= 0.12 m from the hinge (thumb up, palm medial), and only
                        # for q >= ~55 (below, wrist ext 67 + IK misses: the shut door is 0.43 m ahead of the shoulder). So the palm
                        # swings the door from 100 to MW_FQ1 deg (one armplan JointPath, posture "adl") and the door coasts on to
                        # the latch, as people swing a microwave door shut. The reach comes from the lap UNDER the door's overhang
                        # to its outer side (no via behind the free edge, which put the forearm on the chair back).
                        from _lib import armplan as AP
                        FR, FY = ENV("MW_FR", "0.10"), ENV("MW_FY", "205")
                        def fpose(c, q, dep=0.0):
                            p = np.asarray(mwc(c)["door"]["pivot_world"], float)
                            R = door_R(q)
                            ctr = p + R @ np.array([FR, 0.0, CL_Z])
                            d = R[:, 1]
                            return dd.pad_pose(pfC, ctr, d, dd.rot_about(d, math.radians(FY)) @ R[:, 0], -dep)
                        def reach_plan(c):
                            q = extra(c, "microwave_door_q")
                            n = -door_R(q)[:, 1]
                            G = fpose(c, q, 0.0)
                            pre = Pose(G.p + ENV("MW_FPRE", "0.04") * n, G.R)
                            via = Pose(G.p + ENV("MW_FVN", "0.07") * n - np.array([0.0, 0.0, ENV("MW_FVZ", "0.15")]), G.R)
                            gl = [via, pre, G] if ENV("MW_FVIA", "0") else [pre, G]
                            if os.environ.get("MW_FRQ"):          # the same path goes on pushing the door to MW_FRQ deg (no glide, no pause)
                                gl = gl + [fpose(c, min(q, math.radians(ENV("MW_FRQ", "60"))), ENV("MW_FDEP", "0.006"))]
                            trk = os.environ.get("MW_FTRK", "Spine1_flex:0.0,Spine2_flex:-0.08,Spine1_rot:0.05,Spine2_rot:0.12,Chest_rot:0.2")
                            kwt = {"trunk": {kv.split(":")[0]: float(kv.split(":")[1]) for kv in trk.split(",")}} if trk else {}
                            res = AP.plan_path(c, "L", gl, hand_q=CQ, posture="adl", allow=(MW,),
                                               via_blend_m=ENV("MW_FVB", "0.03"), **kwt)
                            rp = res.report
                            print("S11gq reach", res.ok, "T", res.T, {k: rp.get(k) for k in ("min_clearance_mm", "path_worst", "posture_path", "feasible")},
                                  [(g.get("err_mm"), g.get("q_deg")) for g in rp.get("goals", [])][-1:], flush=True)
                            return res
                        def flick_plan(c):
                            q0 = extra(c, "microwave_door_q")
                            qs = np.linspace(q0, math.radians(ENV("MW_FQ1", "45")), 6)[1:]
                            res = AP.plan_path(c, "L", [fpose(c, q, ENV("MW_FDEP", "0.006")) for q in qs], hand_q=CQ,
                                               posture="adl", ignore=(MW,))
                            print("S11gq flick", res.ok, res.report.get("min_clearance_mm"), str(res.report.get("posture_path"))[:300], flush=True)
                            return res
                        more += [
                            Step("L_close_reach", AP.path_step("L", reach_plan), lane="L", after=CAFT,
                                 # the descent nudges the door; the flick starts right then (no glide to the old door pose)
                                 **({"until": (lambda c: extra(c, "microwave_door_q") < math.radians(ENV("MW_FUNTIL", "92")))}
                                    if os.environ.get("MW_FUNTIL", "92") else {})),
                            Step("L_close", AP.path_step("L", flick_plan, T=ENV("MW_FT", "0.9")), lane="L", after="L_close_reach"),
                            Step("L_home3", JH.JointHome("L", T=ENV("MW_H3T", "1.6"), scene=hs, trunk=os.environ.get("MW_HTRK", "1") == "1"),
                                 lane="L", after="L_close", overlap_s=0.1)]
                    else:
                        more += [
                            Step("L_close_via", B.JointReach("L", lambda c: cgoal(c, ENV("MW_CLVR", "0.20"), ENV("MW_CLVN", "0.0")),
                                                             hand_q=CQ, grasp=MW, selfcol=0.005), lane="L", after=CAFT,
                                 overlap_s=ENV("MW_CLOV", "0")),
                            Step("L_close_reach", B.JointReach("L", lambda c: cgoal(c), hand_q=CQ, grasp=MW, selfcol=0.005,
                                                               servo=True, **({"min_T": ENV("MW_CLRT", "0")} if ENV("MW_CLRT", "0") > 0 else {})), lane="L", after="L_close_via"),
                            Step("L_close", DSY.synced(ArcClose("L", pfC, CQ, T=ENV("MW_CLT", "5.0"), lead=ENV("MW_CLLEAD", "0.002"))),
                                 lane="L", after="L_close_reach"),
                            Step("L_home3", JH.JointHome("L", T=ENV("MW_H3T", "1.6"), scene=hs, trunk=os.environ.get("MW_HTRK", "1") == "1"), lane="L", after="L_close", overlap_s=0.1)]
                    CLHIP = ENV("MW_CLHIP", "0")
                    if CLHIP > 0:
                        from _lib import seathinge as SH
                        latched = lambda c: extra(c, "microwave_latched", 0.0) > 0.5
                        more += [Step("trunk_close", SH.SeatedHinge(CLHIP, ENV("MW_CLSP", "4"), T=ENV("MW_CLHT", "1.2"),
                                                                    until=latched, back=True), lane="trunk",
                                      after="L_close_via")]
                    if os.environ.get("MW_MIN", "1" if STAGE == "pair_full" else "0") == "1":
                        km = key_point(ctx, "min")
                        frameR = B.finger_frame(ctx, "R")
                        running = lambda c: extra(c, "microwave_running", 0.0) > 0.5
                        MYTR = DYTR + MIN_YTR    # v3 panel faces the R shoulder; vias above the table as for the door key
                        more += [
                            Step("R_min_via0", B.JointReach("R", lambda c: B.press_poses(c, "R", np.array([km[0] + ENV("MW_MV0X", "0.16"), ENV("MW_MV0Y", "-0.04"), ENV("MW_MV0Z", "0.95")]), nrm, gap=0.0,
                                                                                        yaw_tilt_roll=MYTR, frame=frameR),
                                                            hand_q=B.point_q("R"), selfcol=0.005, min_T=0.9), lane="R", after="L_close"),
                            Step("R_min_via", B.JointReach("R", lambda c: B.press_poses(c, "R", km + np.array([0.0, 0.0, 0.05]), nrm, gap=0.12,
                                                                                       yaw_tilt_roll=MYTR, frame=frameR),
                                                           hand_q=B.point_q("R"), selfcol=0.005, min_T=0.7), lane="R", after="R_min_via0"),
                            Step("R_min_reach", B.JointReach("R", lambda c: B.press_poses(c, "R", km, nrm, gap=PRESS_GAP,
                                                                                         yaw_tilt_roll=MYTR, frame=frameR),
                                                             hand_q=B.point_q("R"), selfcol=0.005, servo=True, min_T=0.6), lane="R",
                                 after="R_min_via"),
                            Step("R_min_press", PT.JointPress("R", km, nrm, (MIN_KEY,), running, F_set=F_SET_MIN,
                                                              F_max=F_MAX_MIN, seek_max=0.04), lane="R", after="R_min_reach"),
                            Step("R_home3", JH.JointHome("R", T=ENV("MW_H3T", "1.6"), scene=hs, trunk=os.environ.get("MW_HTRK", "1") == "1"), lane="R", after="R_min_press", overlap_s=0.1)]
                bsteps = [ps, rh2] if BOWL else (bsteps_pair if PAIR else [])
                if RES:
                    return Plan(*bsteps, *more)
                steps += [*bsteps, *more]
                if DS == "R":
                    steps = [st_ for st_ in steps if st_.name != "L_home1"]
                return Plan(*steps)
            if STAGE in ("bowl", "full_dev"):
                # probe: left cover grip at the near rim (coverrim), carried onto the turntable centre
                from _lib import coverrim as CR
                from _lib import rimgrip as RG
                BAZ = tuple(float(x) for x in os.environ.get("MW_BAZ", "-100,-90,-110").split(","))
                bgrasp = lambda c: RG.rim_grasps(c, "L", "bowl", BAZ, shape=CR.CoverRimShape.of(c, "L", "bowl"),
                                                  approach_deg=ENV("MW_BAPP", "60"))
                tt = mwc(ctx)["turntable"]
                bgoal = lambda c: Pose(np.array([tt["centre_world"][0], tt["centre_world"][1], tt["top_z_world"]]), np.eye(3))
                from _lib import seathinge as SH
                HIP = ENV("MW_HIP", "0")
                bi = ctx.info["object_names"].index("bowl")
                set_ok = lambda c: float(c.obs["obj_pos"][bi][0]) < -0.2 and float(c.obs["obj_pos"][bi][2]) < 0.80
                if HIP > 0:
                    steps += [Step("trunk_hinge", SH.SeatedHinge(HIP, ENV("MW_SPINE", "5"), T=1.2, until=set_ok, back=True),
                                   lane="trunk", after="R_open")]
                # the oven is a MOUNTED object: the default keep-out made it one 0.27 m capsule over the whole oven
                # (every knot inside the cavity 207-249 mm short); "geom" = its own collision geoms (cavity open, door exact)
                BKO = {"mounted": os.environ.get("MW_BKO", "geom")}
                bowl_step = Step("L_bowl", CR.CoverRimCarry("L", "bowl", bgrasp, bgoal, apex=ENV("MW_BAPEX", "0.10"),
                                                            trunk=(HIP <= 0), keep_out_kw=BKO),
                                 lane="L", **({} if RESUMED else {"after": "R_open"}),
                                 when=lambda c: c.t >= c.blackboard.setdefault("s9jz_h0", c.t) + (1.3 if HIP > 0 else 0.0))
                home2 = Step("L_home2", JH.JointHome("L", T=1.6, scene=("table", "microwave", "microwave_housing")),
                             lane="L", after="L_bowl", overlap_s=0.1)
                if RESUMED:
                    return Plan(bowl_step, home2)
                steps += [bowl_step, home2]
            return Plan(*steps)
        if LMODE == "hook":
            pf = dd.pad_frame(ctx, "L", HOOK_Q, point="hook")
            steps += [
                Step("L_hook_reach", B.JointReach("L", lambda c: hook_goals(c, pf), hand_q=HOOK_Q, grasp=MW,
                                                  selfcol=0.005, servo=True), lane="L", after="L_door_press",
                     overlap_s=0.15, when=popped),
                Step("L_open", DoorPush("L", MW, math.radians(OPEN_DEG), lambda c: -door_frame(c)[1][:, 1], HOOK_Q,
                                        T=OPEN_T, parts=(MW,), pre=hook_pre, rot_frac=OPEN_ROT, pad_loc=pf[0],
                                        retract=ENV("MW_HRET", "0.05"),
                                        retract_dir=tuple(float(x) for x in os.environ.get("MW_HRD", "0.6,-0.6,0.3").split(","))),
                     lane="L", after="L_hook_reach"),
                Step("L_home1", Home("L", T=1.5), lane="L", after="L_open", overlap_s=0.2),
            ]
            return Plan(*steps)
        if LMODE == "back":
            pfB = dd.pad_frame(ctx, "L", PUSH_Q, point="pads")
            bkpre = lambda c: ENV("MW_BPRE", "0.04") * door_frame(c)[1][:, 1] + ENV("MW_BPREX", "0.0") * door_frame(c)[1][:, 0]
            steps += [
                Step("L_bk_reach", B.JointReach("L", lambda c: [Pose(G.p + bkpre(c), G.R) for G in bk_goals(c, pfB)],
                                                hand_q=PUSH_Q, grasp=MW, selfcol=0.005, servo=True),
                     lane="L", after="L_door_press", overlap_s=0.15, when=popped),
                Step("L_open", DoorPush("L", MW, math.radians(OPEN_DEG), lambda c: -door_frame(c)[1][:, 1], PUSH_Q,
                                        T=ENV("MW_OT", "2.0"), parts=(MW,), pre=bkpre, rot_frac=ENV("MW_BROT", "1.0"),
                                        pad_loc=back_frame(pfB)[0], retract=ENV("MW_BRET", "0.05"),
                                        f_set=ENV("MW_BFS", "6.0")),
                     lane="L", after="L_bk_reach"),
                Step("L_home1", Home("L", T=1.5), lane="L", after="L_open", overlap_s=0.2),
            ]
            return Plan(*steps)
        steps += [Step("L_home1", Home("L", T=1.5), lane="L", after="L_door_press", overlap_s=0.2)]
        pfR = dd.pad_frame(ctx, "R", RHOOK_Q, point="hook")
        steps += [
            Step("R_hook_reach", B.JointReach("R", lambda c: (rtop_goals(c, pfR) if RH_MODE == "top" else rhook_goals(c, pfR)),
                                              hand_q=RHOOK_Q, grasp=MW,
                                              selfcol=0.005, servo=True), lane="R", after="L_door_press",
                 overlap_s=0.15, when=popped),
            Step("R_fling", ArcFling("R", lambda c: (np.array([0.0, 0.0, RT_PRE]) if RH_MODE == "top" else rh_pre(c)), FL_QREL, FL_W, FL_TDEC,
                                     FL_LEAD, FL_ROT, RHOOK_Q, pfR[0]), lane="R", after="R_hook_reach"),
            Step("R_home1", Home("R", T=1.5), lane="R", after="R_fling", overlap_s=0.1),
        ]
        return Plan(*steps)


def _dump_log(policy, obs, a):
    """Diagnostics only (never changes an action): the executor log to $HGB_ADL_LOG_DIR on finish and once a second."""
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
