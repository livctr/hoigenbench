"""Reference plan for kettle_fill (ADL-053, seated; 2026-11-21). Built in steps: R grasp / carry, a lid attempt, lever
lift from below (_lib/leverlift.py), lid flip, then fill to the line, close, return, switch, homes.

A scripted policy on the public skill library (Reach, Hold, Lift, Carry, Place, Release, Home, button.JointReach) plus
the shared helpers reference/_lib/{pour.py, press_turn.py, leverlift.py}. It reads only `info` / `obs` and
ctx.kin (object poses from obs, geometry from info["constants"], particles from obs, the lever / lid / switch angles from
obs extra); no simulator state, hooks, welds or assist.

    python reference/run_ref.py kettle_fill reference/kettle_fill/plan.py runs/kettle_fill

Right hand: a power grasp of the vertical handle (grasping's medium wrap round the bar, the fist thumb over the
fingers), 8 mm above the bar's middle so the little finger stays off the switch paddle, lift straight off the base,
carry the kettle (turned 45 deg CCW) to a staging pose 10 cm right of / 4 cm nearer than the fill pose, hold it there
while the left hand flips the lid and lifts the lever, then in under the spout (transport.Carry) as the lever passes
19 deg, hold while it fills, back over the base (turned back to its start heading), Place, Release (5 cm back off).
Then the same hand presses the open lid shut (index + middle pads on the lid's top face near its front, the wrist
turning 0.6 of the lid's turn, the command leading the lid by up to 0.35 rad so the pads follow it down to shut), goes
13 cm above the switch paddle, down onto it (button.JointReach with the trunk, press_turn.JointPress), back up to 13 cm
and home to the lap.
Left hand, lid: the tab does not overhang the glass, so a fingertip flicks it up by its front edge (leverlift.
LeverPush on a virtual lever, LidLever; plan-local "tip" contact mode); the lid stays open by hinge friction.
Left hand, lever: leverlift.planned_reach + LeverPush from below to 21 deg, let go backing off left (the kettle
comes in), then a planned reach to above the lever's end, wait there, and push it down from above (settle_T 0.4,
command lead 0.15 rad) when the kettle holds N_STOP particles; home to the lap.
Order note: the lid is closed after the set-down (by the carrying hand, which is then next to the hinge side): the open
lid's top face points to the handle side, away from the free left hand at the fill pose, so E8 follows E9 (M1 -1/10).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import leverlift as LL  # noqa: E402
from _lib import pour as PL  # noqa: E402
from _lib import press_turn as PT  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Skip, Step  # noqa: E402
from hoigenbench.skills import button as B  # noqa: E402
from hoigenbench.skills.grasp import Hold, Release  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home, Reach  # noqa: E402
from hoigenbench.skills.transport import Carry, Lift, Place  # noqa: E402

R, L, KET = "R", "L", "kettle"
AZ = -40.0            # deg: palm-contact azimuth round the handle bar (plan-time probe: with the trunk, IK 0 mm)
LIFT_DZ = 0.05        # m: straight up off the base (E3 needs 3 cm clear of every support)
POUR_GAP = 0.06       # m: the opening this far under the faucet outlet (feasibility: the rig's fill height)
OFF_X = 0.012         # m: the kettle this far +x of the outlet axis (the stream enters the opening's -x half)
LEVER_R = 0.115       # m: the faucet lever is lifted / pushed 15 mm from its free end (0.130 m from the pivot)
Q_ON = math.radians(21.0)    # lever lift end (range 25 deg; flow ~ 83 mL/s)
Q_OFF = math.radians(0.6)    # pushed down until below this (dead band 2 deg; X5 needs <= 2 deg at the end)
N_STOP = int(os.environ.get("S25_NSTOP", "212"))  # particles in the kettle: push the lever down (target 338 = the MAX
#   line). The hand waits above the lever, so ~0.7 s approach + ~0.9 s stroke of flow follow (~70 particles)
TRUNK = True          # the handle at x 0.395 needs a little trunk lean (plan-time probe)
MASS = 0.583          # kg: the empty kettle (constants)
STAGE_YAW = float(os.environ.get("S22_YAW", "45"))  # deg: the kettle turned this far about vertical (CCW from above)
#   for the fill: the lid tab (kettle -x) then faces the person's left-front, so the left index pokes it pointing
#   forward-right (v3: pointing +x at the tab was 43-97 mm out of the left arm's reach); turned back for the set-down
STAGE = (0.10, -0.04)  # m: the kettle waits this far (+x, -y) from its fill pose while the left hand works lid + lever
LEV_PARTS = ("faucet", "faucet_lever")
FILL_S = 6.0          # s: the push-down starts at the latest this long after the lift (if N_STOP was not reached)
RHYTHM = True         # scapulohumeral rhythm for every IK solve (as in the lever lift)
# ---- lid
TAB_HALF = 0.008      # m: the tab box's half length along the lid (a11_kettle builder: box 0.008 x 0.010 x 0.003)
LID_ZF = 0.003        # m: the pad's aim on the tab's front edge, above the hinge height (edge spans -0.001..+0.005;
#                       a 8 mm pad clears the glass rim corner only above ~+0.0015)
LID_BETA = 90.0       # deg: phase A push direction from the lid's "up" toward the hinge (90 = horizontal, at the edge)
LID_A_Q = math.radians(float(os.environ.get("S22_LID_A", "70")))   # phase A ends here
LID_TURN = float(os.environ.get("S22_LID_TURN", "0.0"))             # the hand turns with the lid (about its hinge)
LID_B = os.environ.get("S22_LID_B", "0") == "1"
LID_MODE = os.environ.get("S22_LID_MODE", "tip")
LID_YAWS = tuple(int(v) for v in os.environ.get("S22_LID_YAWS", "120,150,180,210,240").split(","))  # tip mode: yaw =
#   the palm normal's heading about the push from the lid's up (180 = palm down). v1a ("point", yaw 280: finger along
#   y, its curled fingers below the rim) hit the glass with ring / thumb at 5-9 N; v2 (point, finger down) failed the
#   reach (arm on the chest)
LID_OPEN = math.radians(92.0)   # past vertical: the lid's COM then rests it on its 95 deg stop (E4 needs 60)
LID_CLOSED = math.radians(1.0)  # the close stroke ends here (E8: crosses 5 deg; X6: <= 5 at the end)
LID_ZF_C = 0.002      # m: the close stroke's aim on the tab's front edge (its middle)
H_UP = float(os.environ.get("S25_H", "0.008"))  # m: the grasp this far above the bar's middle (f1: at the middle the
#   pinky's proximal phalanx and the palm's heel pressed the switch tip on while the kettle tipped 7 deg in the lift)
NOM_IN = os.environ.get("S25_NOM", "0") == "1"   # R_in / R_back with pour.NomCarry (f1: its restart-solved posture made
#   the arm jump branches at R_in's start, shoulder rot +22 / elbow -20 / clav prot -15 deg in 0.12 s: kettle flung)
IN_Q = Q_ON - math.radians(2.0)  # R_in starts when the lever passes this
#   (the left hand then lets go and backs off left while the kettle comes in: less water lost into the basin)
CL_S = float(os.environ.get("S25_CL_S", "0.062"))   # m: the close push on the lid's top face this far from the hinge
#   (the plate ends at 0.076, the tab at 0.090)
CL_MODES = tuple(os.environ.get("S25_CL_MODES", "pads").split(","))
CL_TURN = float(os.environ.get("S25_CL_TURN", "0.6"))   # the wrist turns with the lid by this fraction of its turn
DN_LEAD = float(os.environ.get("S25_DN_LEAD", "0.15"))  # rad: the push-down's command lead (f3a: at leverlift's 0.05
#   the finger pressed only 2.3 N on the lever's top and it stuck at 19.6 deg; its friction needs ~2.6 N at s 0.115)
REL_BACK = float(os.environ.get("S25_REL_BACK", "0.05"))  # m: the release backs the hand off the handle this far (f4a: 0.03,
#   then the lid-close reach swept the ring finger into the glass: the jolt dropped the lid shut untouched)
CL_LEAD = 0.35        # rad: the close stroke's command lead (f5a: at 0.05 the lid fell shut from ~27 deg ahead of the
#   finger, so no hand touched it at the 5 deg crossing: E8 missed); the finger now keeps pressing it down to shut
SW_VIA = 0.13         # m: the switch reach first goes to the pointing pose this far above the tip (f5a: one joint-space
#   path from the lid down to the switch ran the hand through the handle's top post and tipped the kettle 24 deg),
#   and comes back up to it before the home (f7b: homing from beside the handle, the index knocked it off the base)
SW_IN = 0.005         # m: the press aims this far in from the paddle's tip end along it (paddle 24 x 16 mm, tilted up
#   10 deg; f6a: aimed at the end itself the finger slid off its edge); the arm reach uses the trunk (f6a without
#   it: IK 24-29 mm short of every press pose)
HOME_T = 2.4          # s: hand-home duration (f2a: Home in 1.6 s from over the counter swept the left fingers over its
#   front edge, 113 N on the thumb)
SW_MARGIN = math.radians(4.0)   # the switch pressed this far past on_q (latches at 20 deg)
LID_S_B = 0.084       # m: phase B contact under the tab, from the hinge


def lever_q(ctx) -> float:
    return float(ctx.obs["extra"]["faucet_q"]) if isinstance(ctx.obs.get("extra"), dict) else 0.0


def kettle_count(ctx) -> int:
    return int(np.count_nonzero(PL.in_container_mask(ctx, KET)))


class LidLever(LL.Lever):
    """The kettle lid as a leverlift.Lever, re-bound to the kettle's live pose (bind). f_rel: the contact point at q = 0
    relative to the hinge in the kettle's x-z plane; beta: the push direction at q = 0, measured from the lid's up (+z)
    toward the hinge (+x). The virtual bar (perpendicular to the push, through the hinge) and its radius are solved so
    that face(0) = f_rel and tangent(0) = the push; both then turn rigidly with the lid."""

    def __init__(self, kc: dict, f_rel, beta_deg: float, direction: int = 1):
        lid = kc["lid"]
        self.fixture = "kettle_lid"
        self.q_key = "kettle_lid_q"
        self.P_loc = np.asarray(lid["pivot"], float)
        self.ax_loc = np.asarray(lid["axis"], float)
        b = math.radians(beta_deg)
        t0 = np.array([math.sin(b), 0.0, math.cos(b)])
        b0 = np.array([-math.cos(b), 0.0, math.sin(b)])
        f = np.array([f_rel[0], 0.0, f_rel[1]])
        self.s = float(f @ b0)
        self.radius = float(-(f @ t0))
        if self.s < 0:                          # keep s > 0: flip the bar direction (the face is unchanged)
            self.s, b0 = -self.s, -b0
        self.b0_loc = b0
        self.length = self.s
        self.axial = 0.0
        self.q_lo, self.q_hi = (float(v) for v in lid["range"])
        self.q0 = 0.0
        self.direction = 1 if direction >= 0 else -1
        self.pivot = self.P_loc.copy()
        self.axis = self.ax_loc.copy()
        self.dir0 = b0.copy()

    def tangent(self, q: float) -> np.ndarray:
        """The push direction (turns with the lid), the same for both stroke directions: a closing stroke
        (direction -1) keeps the same contact and push and only runs the angle down."""
        return LL._unit(np.cross(self.axis, self.bar_dir(q)))

    def bind(self, ctx) -> None:
        p, Rk = PL.obj_frame(ctx, KET)
        self.pivot = p + Rk @ self.P_loc
        self.axis = LL._unit(Rk @ self.ax_loc)
        self.dir0 = LL._unit(Rk @ self.b0_loc)


# ---- a "tip" contact mode for leverlift (plan-local): the pointing index's fingertip END pushes along the finger
# (poking the tab's front edge toward the hinge, palm down). leverlift has pad / radial / opposition contacts only, so
# this plan adds the mode for itself: contact_frame is wrapped for "tip" and falls through to leverlift's for the rest.
_CF = LL.contact_frame


def _contact_frame(ctx, side, mode, q=None):
    if mode != "tip":
        return _CF(ctx, side, mode, q)
    S = LL._SN[side]
    k = ctx.kin
    q = q if q is not None else LL.hand_q(side, "point")
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q)
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    g = LL._geom_of(k, f"{S}Index4")
    ctr = k.d.geom_xpos[g].copy()
    ax = k.d.geom_xmat[g].reshape(3, 3)[:, 2]
    tip = np.asarray(k.site(LL.B.tip_site(side)), float)
    ax = ax if float(ax @ (tip - ctr)) > 0 else -ax           # the distal capsule's axis toward the fingertip
    r, hl = float(k.m.geom_size[g][0]), float(k.m.geom_size[g][1])
    c = ctr + (hl + r - 0.001) * ax                          # the fingertip's end, 1 mm into the skin
    i2 = k.body_pose(f"{S}Index2").p
    p2 = k.body_pose(f"{S}Pinky2").p
    across = LL._unit(p2 - i2)
    palm_n = LL._unit(np.cross(ax, across) * (1.0 if side == "R" else -1.0))
    fd = LL._unit(palm_n - float(palm_n @ ax) * ax)           # "finger direction" for the yaw = the palm normal
    k.sync(ctx.obs["mj_qpos"])
    return W.R.T @ (c - W.p), W.R.T @ ax, W.R.T @ fd


LL.contact_frame = _contact_frame
LL.MODES.setdefault("tip", (None, "tip", ("Index4",)))


class Bind(Skill):
    """Claims nothing: calls fn(ctx) once, DONE."""
    name = "bind"
    claims = ()

    def __init__(self, fn):
        self.fn = fn

    def start(self, ctx) -> None:
        self.fn(ctx)

    def step(self, ctx) -> Status:
        return Status.DONE


class LidPush(LL.LeverPush):
    """LeverPush on a LidLever bound to the kettle's pose at the stroke's start (v1a: re-binding every tick chased the
    kettle the hand was pushing: runaway)."""

    def start(self, ctx) -> None:
        self.lever.bind(ctx)
        super().start(ctx)



class LidBar(LidLever):
    """The lid as a real lever: the bar = the lid's mid-plane from the hinge toward the tab (kettle -x), the contact
    s m out on its top face (radius = half the 4 mm plate). direction -1: the push closes it (LL.Lever's tangent)."""

    def __init__(self, kc: dict, s: float, direction: int = -1):
        lid = kc["lid"]
        self.fixture, self.q_key = "kettle_lid", "kettle_lid_q"
        self.P_loc = np.asarray(lid["pivot"], float)
        self.ax_loc = np.asarray(lid["axis"], float)
        d = np.asarray(lid["tab"], float) - self.P_loc
        d[2] = 0.0
        self.b0_loc = LL._unit(d)
        self.s, self.length, self.radius, self.axial = float(s), 2.0 * float(lid["radius"]), 0.002, 0.0
        self.q_lo, self.q_hi = (float(v) for v in lid["range"])
        self.q0 = 0.0
        self.direction = 1 if direction >= 0 else -1
        self.pivot, self.axis, self.dir0 = self.P_loc.copy(), self.ax_loc.copy(), self.b0_loc.copy()

    def tangent(self, q: float) -> np.ndarray:
        return LL.Lever.tangent(self, q)


class Policy(PlanPolicy):
    def build(self, info, ctx):
        if RHYTHM:
            ctx.kin.solve_defaults["rhythm"] = True
        ctx.kin.sync(ctx.obs["mj_qpos"])
        kc = info["constants"]["objects"][KET]
        h = kc["handle"]
        em = info["constants"]["objects"]["faucet"]["emitter"]
        outlet = np.asarray(em["outlet"], float)
        hs = PL.bar_hook_shape(ctx, R, radius=float(h["radius"]), thumb_closed=PL.THUMB_FIST)
        p0, R0 = PL.obj_frame(ctx, KET)
        R0 = PL.level_yaw(R0)
        H_MID = 0.5 * float(h["length"]) + H_UP

        def grasp_pose(c):
            return hs.wrist_for(PL.bar_view(c, KET, h), region=(H_MID, AZ))

        Ry = PL.rot_about((0.0, 0.0, 1.0), math.radians(STAGE_YAW)) @ R0

        def fill_goal(c, dxy=(0.0, 0.0)):
            p = outlet + np.array([OFF_X + dxy[0], dxy[1], -POUR_GAP - float(kc["opening"]["centre"][2])])
            return Pose(p, Ry)

        steps = lambda c: c.blackboard.get("steps", {})                               # noqa: E731
        full = lambda c: kettle_count(c) >= N_STOP                                    # noqa: E731
        off_done = lambda c: steps(c).get("L_down") == "done"                         # noqa: E731
        lever_away = lambda c: steps(c).get("L_lift") == "done"                       # noqa: E731

        # ---- lid: phase A = the tab's front edge flicked up (virtual lever), phase B = the underside pushed
        lid = kc["lid"]
        piv, tab = np.asarray(lid["pivot"], float), np.asarray(lid["tab"], float)
        fA = (tab[0] - TAB_HALF - piv[0], LID_ZF)
        lidA = LidLever(kc, fA, LID_BETA)
        lpA, reachA = LL.planned_reach(L, lidA, LID_A_Q, modes=(LID_MODE,), label="lid_a", turn_with=LID_TURN,
                                       yaws=LID_YAWS)
        lid_steps = [
            Step("L_bindA", Bind(lidA.bind), lane=L, after="R_carry"),
            Step("L_lid_reach", reachA, lane=L, after="L_bindA"),
            Step("L_lid", LidPush(L, lidA, lpA, LID_A_Q, ("kettle_lid",), F_touch=0.3, F_set=4.0, F_max=8.0,
                                  press_in=0.002, w_lift=0.8, lead_max=0.06, hold_s=0.15, drop=0.02,
                                  turn_with=LID_TURN), lane=L, after="L_lid_reach"),
        ]
        last_lid = "L_lid"
        if LID_B:
            lidB = LidLever(kc, (-LID_S_B, tab[2] - 0.003 - piv[2]), 0.0)
            lpB, reachB = LL.planned_reach(L, lidB, LID_OPEN, modes=("point", "pads"), label="lid_b", gap=0.012)
            lid_steps += [
                Step("L_bindB", Bind(lidB.bind), lane=L, after="L_lid"),
                Step("L_lidb_reach", reachB, lane=L, after="L_bindB"),
                Step("L_lidb", LidPush(L, lidB, lpB, LID_OPEN, ("kettle_lid",), F_set=4.0, F_max=8.0, hold_s=0.1,
                                       drop=0.03), lane=L, after="L_lidb_reach"),
            ]
            last_lid = "L_lidb"

        # ---- the lever lift from below and the push-down from above (leverlift)
        lev_up = LL.Lever(ctx, "faucet", s=LEVER_R)
        lev_dn = LL.Lever(ctx, "faucet", s=LEVER_R, direction=-1)
        lp_up, reach_up = LL.planned_reach(L, lev_up, Q_ON, modes=("side", "pads", "point"))
        lp_dn, reach_dn = LL.planned_reach(L, lev_dn, Q_OFF, modes=("point", "pads", "side"), label="leverpush_down")
        waited = lambda c: steps(c).get("L_fill") == "done"                           # noqa: E731
        # ---- lid close: the same fingertip on the tab's front edge, the angle run down
        lidC = LidBar(kc, CL_S)
        lpC, reachC = LL.planned_reach(R, lidC, LID_CLOSED, modes=CL_MODES, label="lid_c", turn_with=CL_TURN,
                                       gap=0.015)
        lever_off = lambda c: steps(c).get("L_down") in ("done", "failed")            # noqa: E731
        lever_up = lambda c: lever_q(c) >= IN_Q or lever_away(c)                       # noqa: E731
        placed = lambda c: steps(c).get("R_place") == "done"                          # noqa: E731
        hold_over = lambda c: steps(c).get("R_hold") == "done"                        # noqa: E731
        base = kc["base"]
        spot = np.asarray(base["pos"], float)[:2]

        def back_goal(c):
            return Pose(np.array([spot[0], spot[1], float(base["top_z"]) + 0.03]), R0)

        sw = kc["switch"]

        def carry2(*a, **kw):
            return PL.NomCarry(*a, hand_q=hs.at(1.0), **kw) if NOM_IN else Carry(*a, **kw)

        sw_aim = np.asarray(sw["tip"], float) - SW_IN * np.array([math.cos(math.radians(10.0)), 0.0,
                                                                   math.sin(math.radians(10.0))])

        def sw_point(c):
            p, Rk = PL.obj_frame(c, KET)
            return p + Rk @ sw_aim

        sw_goals = lambda c: PT.down_press_poses(c, R, sw_point(c), (0.0, -1.0, 0.0), gap=0.03)   # noqa: E731
        sw_via = lambda c: PT.down_press_poses(c, R, sw_point(c), (0.0, -1.0, 0.0), gap=SW_VIA)    # noqa: E731
        sw_on = PT.q_extra("kettle_switch_q", lo=float(sw["on_q"]) + SW_MARGIN)
        return Plan(
            Step("R_reach", Reach(R, goal=grasp_pose, shape=hs, size=2 * float(h["radius"]), obj=KET, trunk=TRUNK,
                                  upper_margin=0.01, lift=0.0), lane=R),
            Step("R_grasp", PL.HookGrasp(R, KET, hs), lane=R, after="R_reach", overlap_s=0.15),
            Step("R_hold", Hold(R, KET, hs, mass_kg=MASS, lose_s=1e6), lane=f"{R}_hand", after="R_grasp", until=placed),
            Step("R_lift", Lift(R, KET, dz=LIFT_DZ, T=0.8, trunk=TRUNK), lane=R, after="R_grasp"),
            Step("R_carry", PL.NomCarry(R, KET, goal=lambda c: fill_goal(c, STAGE), T=1.8, trunk=TRUNK, hand_q=hs.at(1.0),
                                        tol_deg=12.0), lane=R, after="R_lift", overlap_s=0.3),
            Step("R_stage", PT.HoldArm(R, until=lever_up, hand=False, timeout_s=40.0), lane=R, after="R_carry"),
            Step("R_in", carry2(R, KET, goal=fill_goal, T=1.0, trunk=TRUNK, tol_deg=12.0),
                 lane=R, after="R_stage", on_fail=Skip()),
            Step("R_wait", PT.HoldArm(R, until=lever_off, hand=False, timeout_s=40.0), lane=R, after="R_in"),
            Step("R_back", carry2(R, KET, goal=back_goal, T=1.6, trunk=TRUNK, tol_deg=12.0),
                 lane=R, after="R_wait"),
            Step("R_place", Place(R, KET, spot_xy=spot, surface_z=float(base["top_z"]), trunk=TRUNK), lane=R,
                 after="R_back", overlap_s=0.3),
            Step("R_release", Release(R, KET, hs, back_off=REL_BACK, up=0.07), lane=R, after="R_place", when=hold_over),
            Step("R_bindC", Bind(lidC.bind), lane=R, after="R_release"),
            Step("R_close_reach", reachC, lane=R, after="R_bindC"),
            Step("R_close", LidPush(R, lidC, lpC, LID_CLOSED, ("kettle_lid",), F_touch=0.3, F_set=3.0, F_max=8.0,
                                    press_in=0.004, w_lift=2.0, lead_max=CL_LEAD, hold_s=0.3, drop=0.02,
                                    turn_with=CL_TURN), lane=R, after="R_close_reach", on_fail=Skip()),
            Step("R_sw_via", B.JointReach(R, sw_via, hand_q=B.point_q(R), trunk=True, selfcol=0.005), lane=R,
                 after="R_close", overlap_s=0.2),
            Step("R_sw_reach", B.JointReach(R, sw_goals, hand_q=B.point_q(R), trunk=True, selfcol=0.005, servo=True),
                 lane=R, after="R_sw_via", overlap_s=0.2),
            Step("R_sw", PT.JointPress(R, sw_point, (0.0, 0.0, 1.0), ("kettle_switch",), sw_on, F_set=6.0, F_max=12.0,
                                       seek_max=0.06), lane=R, after="R_sw_reach", on_fail=Skip()),
            Step("R_sw_up", B.JointReach(R, sw_via, hand_q=B.point_q(R), trunk=True, selfcol=0.005), lane=R,
                 after="R_sw", overlap_s=0.2),
            Step("R_home", Home(R, T=HOME_T, trunk=True, fresh_start=True, nom_blend=True), lane=R, after="R_sw_up"),
            #   (no overlap: f8a's 0.2 s overlap with the JointReach ended in an exception inside Home)
            *lid_steps,
            Step("L_reach", reach_up, lane=L, after=last_lid, overlap_s=0.2),
            Step("L_lift", LL.LeverPush(L, lev_up, lp_up, Q_ON, LEV_PARTS, hold_s=0.1, drop=0.03, back=0.03,
                                        back_dir=(-1.0, -0.3, 0.0), release_T=0.5), lane=L, after="L_reach"),
            Step("L_fill", PT.Wait(FILL_S, until=full), lane="timer", after="L_lift"),
            Step("L_dn_reach", reach_dn, lane=L, after="L_lift", overlap_s=0.1),
            Step("L_hover", PT.HoldArm(L, until=waited, timeout_s=40.0), lane=L, after="L_dn_reach"),
            Step("L_down", LL.LeverPush(L, lev_dn, lp_dn, Q_OFF, LEV_PARTS, hold_s=0.2, drop=0.03, F_set=8.0, F_max=14.0,
                                        lead_max=DN_LEAD, press_in=0.006, settle_T=0.4), lane=L, after="L_hover"),
            Step("L_home", Home(L, T=HOME_T, fresh_start=True, nom_blend=True), lane=L, after="L_down", overlap_s=0.2),
        )
