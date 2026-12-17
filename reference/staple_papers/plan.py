"""staple_papers reference plan (2026-11-21). Task v3 (physics iterations 300).
Body v4 default, seated, unassisted, no glue; reads info / obs / ctx.kin only. Official run: 90.56, E1-E8,
audit OK.
Later changes (constants below, each with its reason): after the press the left hand rises and parks in front of the desk
edge, left of the stack (L_park: L_UP1, L_PARK), and goes home only with the trunk (L_home with R_home, via L_HVIA): the
old straight joint home re-pressed the stapler (2nd staple) and the pull then dragged the pinched stapler off the desk;
FlatHold gain K_FAST until 'held'; grip goal F_HOLD2 from the mouth to the set-down (C4: the head load unloaded the top
fingers); edge_place carry height PLACE_ABOVE (C5); T_LREACH 2.0 s and T_CARRY2 2.5 s (time for E8).
Earlier changes (all env-switchable, see the constants): STAPLE_IN 18/19 mm, RollCart touch/slide/flatten, HoldXY hold, left
reach after the insert (L_hover), PalmPress normal tilted back (L_NORMAL).
First draft: best 23.27 (E1-E3, no staple).
The docstring constants below are partly from the first draft; the code is current (T_lean first, r_target yaw choice
from the measured grip, IK joint carry, plain Cartesian insert, deep-JointPath left press).

Task choice: the pinch may have the thumb on either side; this plan
uses the palm-down pinch with the THUMB UNDER the overhang and the fingers on top.

Approach (helpers: _lib/flatpinch, _lib/edgepinch, _lib/finehand,
_lib/pickplace.PinchShape):
 R1 pick    flatpinch.plan_edge thumb under (n = (0,0,-1)) + pinch_lift_steps: the hand comes over the desk edge palm
            down, the thumb waits under the 25 mm overhang, the hook closes (the index drags the stack ~3 cm onto the
            thumb), FlatHold squeezes to F_GRIP, the pinch point rises LIFT (the flatpinch recipe, unchanged).
 R2 insert  one blended closed-loop Cartesian path of the stack's staple point (STAPLE_IN from its top-left corner,
            measured on the live stack) over the desk, to the front of the stapler's mouth, level into the mouth just
            over the anvil, then down until the stack touches the anvil. Over the path the hand turns the stack from its
            measured attitude to yaw 0 and PITCH near edge up (the thumb under the plate needs room over the desk:
            plan IK at pitch 0 put Thumb2 6 mm into the desk, at 8 deg it is 17 mm over it with all arm joints
            mid-range).
 L1 reach   the left hand comes up over the stapler arm (flat hand, palm 3 cm over the head) while the right carries.
 L2 press   palm straight down until the palm's force on the arm reaches F_PRESS, then up at once (one press).
 R3 pull    the stack's staple point back out of the mouth toward the body PULL m (rubric "out": >= 5 mm).
 R4 place   flatpinch.edge_place_steps: carry level to the set-down point (thumb geoms outside the desk edge),
            lower flat, open + roll about the thumb pad, back out, rise, home.
 L3 home    the left hand back to the lap after the press.
Constants (chosen here; reasons):
 GRIP_X 0.03, GRIP_IN 0.010   pinch 30 mm right of the stack's middle, 10 mm in from its near edge (the flatpinch recipe's values)
 F_GRIP 3.0 N, LIFT 0.08 m    the flatpinch recipe's values (the 11 g stack hangs nose-down in the pinch; 3 N keeps it)
 STAPLE_IN (0.010, 0.008)     staple point 10 mm in from the left edge, 8 mm in from the top edge (text: about 1 cm;
                              8 mm from the top keeps the point < 3 mm under the tilted underside: 8 x sin 10 deg)
 PITCH 8 deg                  near edge up at the stapler (see R2; corner square tolerance 3 mm under the underside)
 Z_IN 0.004                   the staple point 4 mm over the anvil while it slides in (mouth 12 mm high)
 F_PRESS 60 N                 palm force on the arm that ends the press; the head needs >= 33 N on the stack (rubric
                              F_DRIVE); the rig gives 43.8 N head force at 50 N applied (feasibility.md)
 PULL 0.05 m                  staple point back out of the mouth (driver 5 mm outside the outline needs 13 mm)
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import edgepinch as EP  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import flatpinch as FP  # noqa: E402
from _lib import jointpath as JP  # noqa: E402
from _lib import palmpress as PM  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import press_turn as PT  # noqa: E402
from _lib import seatlean as SL  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose, rotvec  # noqa: E402

E = os.environ.get
GRIP_X, GRIP_IN, F_GRIP, LIFT = 0.03, 0.010, 3.0, 0.08
STAPLE_IN = (float(E("SP_INLEFT", "0.018")), float(E("SP_INTOP", "0.019")))   # the head (24 x 26 mm) 6 mm inside the stack's left / top edges (a rig: at 13 / 13 the head edge sits on the stack edge and the squeeze squirts it out at 28-52 N; at 18 / 19 a soft pinch-point hold reaches 53.5 N, stack still, with 2 deg pitch / 4 deg roll)
#                                 (at 13 mm: the head (24 x 26 mm) wholly on the stack, over the anvil (a 4-10 mm corner left the head on the corner and the stack slid out)
PITCH_MAX = float(E("SP_PITCH", "30"))
Z_IN = 0.004
F_PRESS = float(E("SP_FPRESS", "48"))   # palm force on the arm that ends the press (rig: 42 N -> 36.5 N head)
L_STIFF = float(E("SP_LSTIFF", "1.6"))
PULL = 0.05
INS_YAWS = tuple(float(x) for x in E("SP_YAWS", "0").split(","))   # yaw 0 = the head square on the stack edge (clean; yaw 15 -> press ejects the stack and the sim blows up)
PRE_OFF = (0.0, float(E("SP_PREY", "-0.060")), float(E("SP_PREZ", "0.030")))   # pre-insert: staple point 60 mm in front of
#                                 the driver, 30 mm up (the hang varies 20-35 deg, the leading edge must clear the base)
THETA_D = float(E("SP_THETA", "12"))
THETA_P = float(E("SP_THETAP", "1.0"))   # pitch for the press (head square on the stack)  # the stack pitch (far edge down) once its leading edge rests on the anvil
STRIP_Y = float(E("SP_STRIP", str(0.014 + STAPLE_IN[1])))   # keeps the leading edge 14 mm in front of the driver (the earlier value at STAPLE_IN 13 mm)  # touch-down: staple point this far in front of the driver (edge on the base
#                                 top, in front of the head: base front 27 mm, head front 13 mm in front of the driver)
L_YAWS, L_TILT, L_DEEP = (-20.0, 10.0, 40.0), 20.0, 0.08
L_VIAS = tuple(tuple(float(x) for x in v.split(",")) for v in E("SP_LVIAS", "-0.08,-0.02,0.24;-0.10,0.02,0.28;-0.05,0.0,0.30").split(";"))
L_PRE = tuple(float(x) for x in E("SP_LPRE", "-0.03,-0.01,0.07").split(","))   # the heel comes down onto the arm from
#                                 above-left (the stack lies right of the head and rises toward the body)
LEAN_DEGS = tuple(float(x) for x in E("SP_LEANS", "0,8,12,16,20,24,28,32").split(","))        # candidate seated leans (palmpress.lean_for picks the smallest that solves)
ELBOW_MIN = float(E("SP_ELBOW", "45"))   # lean 28 deg; 35 gave a 24 deg lean whose press straightened the elbow
LEAN1 = float(E("SP_LEAN1", "20"))
L_NORMAL = tuple(float(x) for x in E("SP_LNORM", "0.2,0.45,1").split(","))   # the heel runs along -L_NORMAL: down AND back toward the
#                                 body / left: the leaned left arm's stiffness pushes along its length, so a straight-down
#                                 commanded press slid the stapler 18 mm away and 8 mm right on the desk (table
#                                 friction 0.3): the driver left the corner square (the earlier 'squirt')
HOLD_XY = E("SP_HOLDXY", "1") == "1"   # HoldXY (closed-loop xy hold of the staple point, frozen at the press) instead of HoldArm
HOLD_OFF = np.zeros(2)
ROLL_LOOP = E("SP_ROLL", "1") == "1"   # RollCart for the touch-down / slide / flatten (see RollCart)
ROLL_GOAL = float(E("SP_ROLLG", "-0.5"))   # deg; slightly left side down, so the leading edge meets the anvil plate, not the base's right edge
L_AFTER = E("SP_LAFTER", "r_in")   # the left reach runs with the carry and ends before the insert starts (a reach during the insert swayed the trunk, the touch-down lagged 9-11 mm and the stack yawed 12-20 deg; a reach after the insert moved the held stack 6-15 mm); earlier: r_in
L_PLAN_KW = dict(yaws=(-20.0, -10.0, 0.0), tilt=20.0, gap=0.03)   # a scan: heel, palm tilted 20 deg, yaw -20
UP = np.array([0.0, 0.0, 1.0])
# 2026-11-21: task v3 (physics iterations 300); time and the post-press chain
L_UP1 = tuple(float(x) for x in E("SP_LUP1", "-0.03,-0.04,0.07").split(","))   # after the press the left wrist
#                                 rises this far (m, world) from the hover first, then parks at L_PARK, in front of the
#                                 desk edge, left of the stack's path, until the right hand is done (the
#                                 straight joint home dropped the heel onto the arm again: a 2nd staple, the pull dragged
#                                 the pinched stapler 0.3-0.6 m; via up / back, then home on the leaned trunk: the hand
#                                 came down on the stack being pulled out, knocked it out of the pinch, then rested on the
#                                 desk top (73 N) and dragged the stack onto the lap when the trunk came back)
L_PARK = tuple(float(x) for x in E("SP_LPARK", "-0.105,0.118,0.197").split(","))   # park: offset (m, world) from
#                                 the left wrist's start (lap) position: 8 cm in front of the desk edge, 10 cm over the
#                                 desk, 10 cm left of the lap (the stack is placed right of it), palm down (the press
#                                 orientation). A park over the lap with the start orientation pressed the
#                                 upper arm 17-20 mm into the chest on the leaned trunk (M4): the arm had to extend back
L_PARK_R = E("SP_LPARKR", "hover")     # 'hover' = keep the press orientation at the park; 'home' = start orientation
L_HVIA = tuple(math.radians(float(x)) for x in E("SP_LHVIA", "40,110").split(","))   # L_home passes wrist flexion
#                                 40 deg and elbow flexion 110 deg at mid-path (fingers down, hand near the body, then the
#                                 relaxed lap pose): from the park the plain joint home extended the wrist (13 -> -24 deg)
#                                 while the trunk came back and ran the fingertips onto the desk top (L wrist 6.4 cm off)
PLACE_ABOVE = float(E("SP_ABOVE", "0.045"))   # edge_place carry height of the pinch point over the set-down
#                                 point (kit 0.025: the carry ended with the stack 6 deg nose-down, its far end on the
#                                 desk, held still 0.5 s: E6 fired there with the stack 15 mm up, so C5 (laid down <= 10 mm
#                                 when the grasp ends, at or before E6) failed)
K_FAST = float(E("SP_GK", "5e-3"))     # FlatHold width gain until 'held' (kit 2e-3: touch -> held took 3.25 s)
F_HOLD2 = float(E("SP_FHOLD", "4.5"))  # grip goal from the mouth to the set-down (at E4 the head load on the
#                                 corner unloaded the top fingers, middle 1.3 -> 0 N < the 0.5 N contact floor: C4 0; at
#                                 4.0: middle >= 1.5 N through the mouth)
V_PRESS = float(E("SP_VPRESS", "0.03"))   # PalmPress depth rate (0.05: a transient 61 N summed-hand spike ended the press at ~20 N head force)
T_LREACH = float(E("SP_TLR", "2.0"))   # left reach (earlier 2.4 s)
T_CARRY2 = float(E("SP_TC2", "2.5"))   # joint carry to the pre-insert pose (earlier 3.0 s; 2.5 s: same E1-E8, 0.5 s earlier)


def geom(ctx):
    bb = ctx.blackboard
    if "sp" in bb:
        return bb["sp"]
    C = ctx.info["constants"]["objects"]
    lo, hi = (np.asarray(v, float) for v in C["papers"]["aabb"])
    pap, st = ctx.scene.obj("papers"), ctx.scene.obj("stapler")
    g = dict(lo=lo, hi=hi)
    ctx.kin.sync(ctx.obs["mj_qpos"])                 # the left wrist's start pose (lap), for the park pose
    g["L_w0"] = (np.asarray(ctx.kin.wrist("L").p, float).copy(), np.asarray(ctx.kin.wrist("L").R, float).copy())
    g["staple_loc"] = np.array([lo[0] + STAPLE_IN[0], hi[1] - STAPLE_IN[1], lo[2]])
    g["driver"] = np.asarray(st.pos, float) + np.asarray(st.R, float) @ np.asarray(C["stapler"]["driver_local"], float)
    g["head_top"] = g["driver"] + np.array([0.0, 0.0, C["stapler"]["arm"]["top_z_rest"] - C["stapler"]["anvil_z_local"]])
    g["c_pick"] = (np.asarray(pap.pos, float) + np.asarray(pap.R, float)
                   @ np.array([GRIP_X, lo[1] + GRIP_IN, 0.5 * (lo[2] + hi[2])]))
    bb["sp"] = g
    return g


def plan_fn(ctx):
    g = geom(ctx)
    return FP.plan_edge(ctx, "R", "papers", g["c_pick"], [0, 0, -1], [0, 1, 0], thick=float(g["hi"][2] - g["lo"][2]),
                        g_thumb=0.008, g_fing=0.022, fingers=2, headings=(-45, -30, -15), tilts=(50, 65, 80),
                        shape=PP.PinchShape.of(ctx, "R"), close_frame=True, hits=True, hand_table_m=-0.004,
                        table_clear=0.006, back=0.07, level=E("SP_LEVEL", "1") == "1")


# ---- left hand: flat palm over the stapler head ------------------------------------------
def l_hand_q(ctx):
    q = {}
    for f in ("index", "middle", "ring", "little"):
        q[f"L_{f}_mcp_flex"], q[f"L_{f}_curl"], q[f"L_{f}_mcp_abd"] = 0.15, 0.2, 0.0
    q.update({"L_thumb_cmc_flex": 0.2, "L_thumb_cmc_abd": 0.3, "L_thumb_cmc_opp": 0.4, "L_thumb_mcp_flex": 0.15,
              "L_thumb_ip_flex": 0.15})
    return q


def l_knots(ctx, trunk=False):
    """Left hand: up in front of the desk edge, then the flat hand's palm 3 cm over the stapler arm above the head.
    trunk=True (the lean plan at t = 0): the over-head and press poses may lean the trunk; returns the knots and stores
    the lean in blackboard['sp_lean']."""
    g = geom(ctx)
    q = l_hand_q(ctx)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    w0 = k.wrist("L").p.copy()
    k.set_commanded(q)
    k._fk()
    W = k.wrist("L")
    loc = lambda p: W.R.T @ (np.asarray(p, float) - W.p)   # noqa: E731
    heel = 0.5 * (loc(k.body_pose("LeftHand_pad_thenar").p) + loc(k.body_pose("LeftHand_pad_hypothenar").p))
    kn = 0.5 * (loc(k.body_pose("LeftHandIndex2").p) + loc(k.body_pose("LeftHandPinky2").p))
    n_loc = FH.unit(loc(k.body_pose("LeftHandIndex4_pad").p) - loc(k.body_pose("LeftHandIndex4").p))
    palm = heel                                     # the palm heel presses (a scan: the mid-palm needs the arm
    f_loc = FH.unit(kn - heel)                      # straighter than it goes; heel + 20 deg tilt solves 0.5 mm)
    k.sync(ctx.obs["mj_qpos"])
    ko = FH.keep_outs(ctx, "L", cross_body=False)
    best = None
    for yaw in L_YAWS:
        y, tl = np.radians(yaw), np.radians(L_TILT)
        h = np.array([np.sin(y), np.cos(y), 0.0])
        R = FH.frame(n_loc, -UP * np.cos(tl) + h * np.sin(tl), f_loc, h * np.cos(tl) - UP * np.sin(tl))
        goal = Pose(g["head_top"] + np.array([0, 0, 0.03]) - R @ palm, R)
        above = Pose(g["head_top"] + np.array([0, -0.03, 0.10]) - R @ palm, R)   # over the raised stack (the
        lift = Pose(np.array([w0[0] - 0.03, -0.08, 0.90]), R)                     # hand swept it off at 0.84 m)
        sl = FH.solve(ctx, "L", lift, q, ko, trunk=False)
        ql = FH.arm_q(sl, "L", q)
        sa = FH.solve(ctx, "L", above, q, ko, seed=ql, trunk=trunk)
        qa = FH.arm_q(sa, "L", q)
        sg = FH.solve(ctx, "L", goal, q, ko, seed=qa, trunk=trunk)
        e = max(float(sl.pos_err_m), float(sa.pos_err_m), float(sg.pos_err_m))
        if best is None or e < best[0]:
            qg = FH.arm_q(sg, "L", q)
            deep = Pose(goal.p + np.array([0, 0, -L_DEEP]), R)          # the press goal: palm L_DEEP under the arm's
            sd = FH.solve(ctx, "L", deep, q, ko, seed=qg, trunk=False)  # top (the straight arm presses)
            best = (e, yaw, [ql, qa, qg], FH.arm_q(sd, "L", q))
        if e < 0.004:
            break
    k.sync(ctx.obs["mj_qpos"])
    ctx.mark(skill="plan", event="l_plan", err_mm=round(best[0] * 1e3, 1), yaw=best[1])
    names = set(best[2][1])                         # the lift knot has no trunk joints: they keep their command
    cur = EP.commanded(ctx, sorted(names))
    if trunk:
        ctx.blackboard["sp_lean"] = {n: v for n, v in best[2][2].items() if not n.startswith(("L_", "R_"))}
        ctx.mark(skill="plan", event="lean", lean={n: round(math.degrees(v), 1) for n, v in ctx.blackboard["sp_lean"].items()})
    ctx.blackboard["sp_l_hover"] = {n: best[2][2][n] for n in names}
    ctx.blackboard["sp_l_deep"] = {n: best[3].get(n, best[2][2][n]) for n in names}
    return [{n: kq.get(n, cur.get(n, best[2][1][n])) for n in names} for kq in best[2]]


def meas_wrist(ctx, side):
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return np.asarray(ctx.kin.wrist(side).p, float).copy()


def in_mouth(ctx):
    """The stack touches the stapler (anvil) and the driver lies within 25 mm of the stack's top-left corner."""
    g = geom(ctx)
    o = ctx.scene.obj("papers")
    dl = np.asarray(o.R, float).T @ (g["driver"] - np.asarray(o.pos, float))
    ok = (0.002 < dl[0] - g["lo"][0] < 0.025) and (0.002 < g["hi"][1] - dl[1] < 0.025) and -0.003 < dl[2] - g["lo"][2] < 0.006
    return ok and FP.piece_on(ctx, "papers", "stapler", F=0.02)


def _rexp(rv):
    a = float(np.linalg.norm(rv))
    return FH.rot_about(rv / a, a) if a > 1e-9 else np.eye(3)


class AttCart(EP.CartPath):
    """edgepinch.CartPath with the held piece's ATTITUDE closed too: the wrist turns (about the live pinch point) so
    that the piece's measured orientation follows a slerp from its start attitude to R_target(ctx) over the path;
    the remaining error is integrated (gain ka 1/s, clamp a_max). Why: a thin stack pinched at its edge rotates in the
    pinch when the carry accelerates (the hand turned 11 deg as planned, the stack slipped 14 deg nose-down
    and stayed there, its far edge dragging on the desk); an open-loop turn cannot know that."""

    def __init__(self, side, waypoints, T, *, obj, R_target, pivot, ka=3.0, a_max=0.6, **kw):
        super().__init__(side, waypoints, T, **kw)
        self.obj, self.R_target_fn, self.pivot, self.ka, self.a_max = obj, R_target, pivot, ka, a_max

    def start(self, ctx):
        super().start(ctx)
        self.Rp0 = np.asarray(ctx.scene.obj(self.obj).R, float).copy()
        self.lg = rotvec(np.asarray(self.R_target_fn(ctx), float) @ self.Rp0.T)
        self.ic = np.zeros(3)
        ctx.mark(skill="sp", event="att_start", turn_deg=round(math.degrees(float(np.linalg.norm(self.lg))), 1))

    def step(self, ctx):
        if EP.ArmDriver.of(ctx, self.side).superseded(self):
            return EP.Status.DONE
        self.tau = min(1.0, self.tau + ctx.dt / self.T)
        s = EP.M.minjerk(self.tau)
        d = self._path(s)
        meas = self._meas(ctx)
        err = d - meas
        self.corr = self.corr + self.ki * ctx.dt * err
        nc = float(np.linalg.norm(self.corr))
        if nc > self.corr_max:
            self.corr *= self.corr_max / nc
        R_ff = _rexp(self.lg * s)
        R_m = np.asarray(ctx.scene.obj(self.obj).R, float)
        e_r = rotvec(R_ff @ self.Rp0 @ R_m.T)                  # world-frame attitude error of the piece
        self.ic = self.ic + self.ka * ctx.dt * e_r
        na = float(np.linalg.norm(self.ic))
        if na > self.a_max:
            self.ic *= self.a_max / na
        Rt = _rexp(self.ic) @ R_ff
        pv = np.asarray(self.pivot(ctx), float)
        goal = pv + Rt @ (self.p0 - pv) + (d - (pv + Rt @ (self.m0 - pv))) + self.corr
        Rg = Rt @ self.R0
        for _ in range(2):
            p, R = self._fk_cmd(ctx)
            dp = goal - p
            dR = rotvec(Rg @ R.T)
            if float(np.linalg.norm(dp)) < 1e-4 and float(np.linalg.norm(dR)) < 1e-3:
                break
            dq = ctx.kin.jacobian_step(self.side, dp, dR, joints=self.names, w_rot=self.w_rot)
            for n_, v in dq.items():
                self.qc[n_] += float(np.clip(v, -self.dq_max, self.dq_max))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        EP.write(ctx, self.qc)
        if self.stiff_ is not None:
            ctx.cmd.stiff(f"{self.side}_arm", self.stiff_)
        if self.until is not None and self.until(ctx):
            ctx.mark(skill=self.name, event="until", tau=round(self.tau, 3), err_mm=np.round(err * 1e3, 1).tolist(),
                     att_deg=round(math.degrees(float(np.linalg.norm(e_r))), 1))
            return EP.Status.DONE
        if self.tau >= 1.0:
            if self.done_t is None:
                self.done_t = ctx.t
            settled = self.settle_tol is None or float(np.linalg.norm(err)) <= self.settle_tol
            if ctx.t - self.done_t >= self.hold_s and (settled or ctx.t - self.done_t >= self.hold_s + 1.0):
                ctx.mark(skill=self.name, event="done", err_mm=np.round(err * 1e3, 1).tolist(),
                         att_deg=round(math.degrees(float(np.linalg.norm(e_r))), 1))
                return EP.Status.DONE
        return EP.Status.RUNNING


class RollCart(EP.CartPath):
    """edgepinch.CartPath with the held stack's ROLL (the tilt of its near edge = the pinch line) closed too: the
    wrist turns about the live pinch point, about the horizontal axis along the stack's length, integrating the
    measured roll error toward roll_goal (gain ka 1/s, clamp a_max rad). Pitch is left free (the thumb-under pinch is a
    hinge in pitch), yaw is the plan's. Why: the joint carry ends with the stack rolled 3-4 deg right side down
    (arm tracking and trunk sway), so its leading edge meets the base's RIGHT edge first and the slide drags it
    there, yawing the stack 4-20 deg out of the corner square."""

    def __init__(self, side, waypoints, T, *, obj, pivot, roll_goal=0.0, ka=2.5, a_max=0.12, **kw):
        super().__init__(side, waypoints, T, **kw)
        self.obj, self.pivot, self.roll_goal, self.ka, self.a_max = obj, pivot, math.radians(roll_goal), ka, a_max

    def start(self, ctx):
        super().start(ctx)
        self.ic = 0.0
        self.pv0 = np.asarray(self.pivot(ctx), float)

    def step(self, ctx):
        if EP.ArmDriver.of(ctx, self.side).superseded(self):
            return EP.Status.DONE
        self.tau = min(1.0, self.tau + ctx.dt / self.T)
        s = EP.M.minjerk(self.tau)
        d = self._path(s)
        meas = self._meas(ctx)
        err = d - meas
        self.corr = self.corr + self.ki * ctx.dt * err
        nc = float(np.linalg.norm(self.corr))
        if nc > self.corr_max:
            self.corr *= self.corr_max / nc
        R_m = np.asarray(ctx.scene.obj(self.obj).R, float)
        roll = math.asin(float(np.clip(-R_m[2, 0], -1, 1)))
        h = np.array([R_m[0, 1], R_m[1, 1], 0.0])
        h = h / max(float(np.linalg.norm(h)), 1e-9)
        self.ic = float(np.clip(self.ic + self.ka * ctx.dt * (self.roll_goal - roll), -self.a_max, self.a_max))
        Rt = FH.rot_about(h, self.ic)            # +angle about h tilts the stack's x axis down (roll +); ic carries the sign of (goal - roll)
        pv = self.pv0 + (meas - self.m0)         # the pinch point moves with the path
        goal = pv + Rt @ (self.p0 - pv) + (d - (pv + Rt @ (self.m0 - pv))) + self.corr
        Rg = Rt @ self.R0
        for _ in range(2):
            p, R = self._fk_cmd(ctx)
            dp = goal - p
            dR = rotvec(Rg @ R.T)
            if float(np.linalg.norm(dp)) < 1e-4 and float(np.linalg.norm(dR)) < 1e-3:
                break
            dq = ctx.kin.jacobian_step(self.side, dp, dR, joints=self.names, w_rot=self.w_rot)
            for n_, v in dq.items():
                self.qc[n_] += float(np.clip(v, -self.dq_max, self.dq_max))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        EP.write(ctx, self.qc)
        if self.stiff_ is not None:
            ctx.cmd.stiff(f"{self.side}_arm", self.stiff_)
        if self.until is not None and self.until(ctx):
            ctx.mark(skill=self.name, event="until", tau=round(self.tau, 3), err_mm=np.round(err * 1e3, 1).tolist(),
                     roll=round(math.degrees(roll), 1), ic=round(math.degrees(self.ic), 1))
            return EP.Status.DONE
        if self.tau >= 1.0:
            if self.done_t is None:
                self.done_t = ctx.t
            settled = self.settle_tol is None or float(np.linalg.norm(err)) <= self.settle_tol
            if ctx.t - self.done_t >= self.hold_s and (settled or ctx.t - self.done_t >= self.hold_s + 1.0):
                ctx.mark(skill=self.name, event="done", err_mm=np.round(err * 1e3, 1).tolist(),
                         roll=round(math.degrees(roll), 1), ic=round(math.degrees(self.ic), 1))
                return EP.Status.DONE
        return EP.Status.RUNNING


class HoldXY(EP.CartPath):
    """Hold the stack's staple point over the driver in the horizontal plane (closed loop, integral ki, clamp
    corr_max; z is left to the arm posture: the anvil carries the stack) while the other hand reaches and starts the
    press; once freeze(ctx) holds (the head / the pressing hand is on) the correction may change by post_max at most, so it never winds up
    against the press (a closed-loop hold integrating through the press threw the stack out, thumb 567 N).
    Why: with the arm posture merely held (press_turn.HoldArm), the left reach sways the leaned trunk and the held
    stack wandered 6-15 mm: the driver ended 11-13 mm from the stack's left edge, the head's edge on the
    stack's edge, and the press squirted it out in a rig run."""

    def __init__(self, side, target, *, freeze, until, ki=float(E("SP_HKI", "10")), corr_max=0.04,
                 post_max=float(E("SP_HPOST", "0.006")), **kw):
        super().__init__(side, lambda c: [target(c)], 0.3, ki=ki, corr_max=corr_max, until=until, hold_s=30.0,
                         timeout_s=40.0, **kw)
        self.freeze, self.frozen, self.post_max = freeze, False, post_max

    def step(self, ctx):
        if not self.frozen and self.freeze(ctx):
            self.frozen = True
            ctx.mark(skill=self.name, event="freeze", corr_mm=np.round(self.corr * 1e3, 1).tolist())
            self.c_frz = self.corr.copy()
        st = super().step(ctx)
        if self.frozen:                      # after the head lands: at most post_max more correction (no windup)
            dc = self.corr - self.c_frz
            n = float(np.linalg.norm(dc))
            if n > self.post_max:
                self.corr = self.c_frz + dc * (self.post_max / n)
        return st

    def _meas(self, ctx):
        m = super()._meas(ctx)
        if hasattr(self, "W"):
            m = m.copy()
            m[2] = self.W[-1][2]             # no z loop: the error in z is zero
        return m


def _Rz(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])


def _Rx(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s_], [0, s_, c]])


def r_target(ctx):
    """The stack's attitude in the mouth: far end down PITCH (near edge up) and the yaw (about the vertical) among
    INS_YAWS whose wrist pose, with the grip MEASURED after the lift (the closing hook drags the stack 2-4 cm, so the
    grip is read, not assumed), solves best with the arm joints furthest from their limits (a scan:
    yaw 0 puts the forearm at 95 % pronation, yaw +15 keeps every arm joint >= 10 % from its limits, IK 0.1 mm)."""
    bb = ctx.blackboard
    if "sp_Rt" in bb:
        return bb["sp_Rt"]
    g, k = geom(ctx), ctx.kin
    o = ctx.scene.obj("papers")
    P0, R0 = np.asarray(o.pos, float), np.asarray(o.R, float)
    k.sync(ctx.obs["mj_qpos"])
    W = k.wrist("R")
    Tl_p, Tl_R = R0.T @ (np.asarray(W.p, float) - P0), R0.T @ np.asarray(W.R, float)
    pl = plan_fn(ctx)
    hq = EP.commanded(ctx, sorted(pl["grip"].q(pl["w_close"]).keys()))
    ko = FP.keep_outs(ctx, "R", -0.004)
    lo, hi = g["lo"], g["hi"]
    hang = math.degrees(math.asin(float(np.clip(-R0[2, 1], -1, 1))))     # nose-down angle the stack hangs at
    pitch = float(np.clip(hang, 8.0, PITCH_MAX))
    ctx.mark(skill="sp", event="hang", deg=round(hang, 1), pitch=round(pitch, 1))
    best = None
    arm = ("clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron",
           "wrist_flex", "wrist_dev")
    for yaw in INS_YAWS:
        R = _Rz(math.radians(yaw)) @ _Rx(-math.radians(pitch))
        low = min(float((R @ np.array([a, b, lo[2]]))[2]) for a in (lo[0], lo[0] + 0.03) for b in (hi[1], hi[1] - 0.03))
        op = np.zeros(3)
        op[:2] = g["driver"][:2] - (R @ g["staple_loc"])[:2]
        op[2] = g["driver"][2] + 0.0005 - low
        s_ = FH.solve(ctx, "R", Pose(op + R @ Tl_p, R @ Tl_R), hq, ko)
        q2 = FH.arm_q(s_, "R", hq)
        mg = 1.0
        for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev"):
            a, b = k.m.joint("R_" + j).range
            fr = (q2["R_" + j] - a) / (b - a)
            mg = min(mg, fr, 1 - fr)
        sc = float(s_.pos_err_m) * 1e3 + 50.0 * max(0.0, 0.12 - mg)
        ctx.mark(skill="sp", event="ins_yaw", yaw=yaw, err_mm=round(float(s_.pos_err_m) * 1e3, 1), margin=round(mg, 3))
        if best is None or sc < best[0]:
            best = (sc, yaw, R, op, q2)
    _, yaw, R, op, q2 = best
    knots = []                                      # joint-space carry to the pre-insert pose (a Cartesian
    s0 = np.asarray(o.pos, float)                   # path from the lift drifted to the shoulder-rotation / wrist
    for off, qs in ((PRE_OFF, q2), ):               # limits; the IK posture keeps them mid-range)
        sp_ = Pose(op + np.asarray(off, float) + R @ Tl_p, R @ Tl_R)
        s_ = FH.solve(ctx, "R", sp_, hq, ko, seed=qs)
        knots.append(FH.arm_q(s_, "R", hq))
    mid = Pose(0.5 * (s0 + op + np.asarray(PRE_OFF, float)) + np.array([0, 0, 0.03]) + R @ Tl_p, R @ Tl_R)
    s_ = FH.solve(ctx, "R", mid, hq, ko, seed=knots[0])
    knots.insert(0, FH.arm_q(s_, "R", hq))
    k.sync(ctx.obs["mj_qpos"])
    bb["sp_Rt"], bb["sp_yaw"] = R, yaw
    bb["sp_carry"] = [{f"R_{j}": kq[f"R_{j}"] for j in arm if f"R_{j}" in kq} for kq in knots]
    ctx.mark(skill="sp", event="carry_plan", yaw=yaw, mid_mm=round(float(s_.pos_err_m) * 1e3, 1))
    return R


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        bbk = ctx.blackboard
        if ROLL_LOOP:                        # roll closed on the stack about the pinch point (RollCart)
            CP, RK = RollCart, dict(obj="papers", pivot=lambda c: EP.obj_point("papers", plan_fn(c)["c_loc"])(c),
                                    roll_goal=ROLL_GOAL)
        else:
            CP, RK = EP.CartPath, {}
        sp = lambda c: EP.obj_point("papers", geom(c)["staple_loc"])(c)   # noqa: E731
        pp = lambda c: EP.obj_point("papers", plan_fn(c)["c_loc"])(c)     # noqa: E731

        def r_insert(c):
            d = geom(c)["driver"]
            s0 = sp(c)
            return [d + np.array([0.0, -0.012, Z_IN]),
                    d + np.array([0.0, 0.0, -0.001])]

        def on_anvil(c):
            return FP.piece_on(c, "papers", "stapler", F=0.02)

        def r_touch(c):
            d = geom(c)["driver"]
            return [d + np.array([0.0, -STRIP_Y - 0.003, 0.014]), d + np.array([0.0, -STRIP_Y, -0.004])]

        def r_slide(c, theta=None):
            """the pinch-point target of the final stack pose: measured yaw, pitch THETA_D, the staple point over the
            driver and the leading edge on the anvil top."""
            theta = THETA_D if theta is None else theta
            g = geom(c)
            o = c.scene.obj("papers")
            Rm = np.asarray(o.R, float)
            psi = math.atan2(Rm[1, 0], Rm[0, 0])
            Rf = _Rz(psi) @ _Rx(-math.radians(theta))
            sl = g["staple_loc"]
            el = np.array([sl[0], g["hi"][1], g["lo"][2]])
            pf = np.zeros(3)
            pf[:2] = g["driver"][:2] - (Rf @ sl)[:2]
            pf[2] = g["driver"][2] + 0.0004 - (Rf @ el)[2]
            tgt = Rf @ plan_fn(c)["c_loc"] + pf
            c.mark(skill="sp", event="slide_plan", psi=round(math.degrees(psi), 1), tgt=np.round(tgt, 4).tolist(),
                   pitch_now=round(math.degrees(math.asin(float(np.clip(-Rm[2, 1], -1, 1)))), 1))
            return [tgt]

        def r_pull(c):
            return [sp(c) + np.array([0.0, -PULL, 0.006])]

        def press_done(c):
            F = FH.link_force(c, "L", "stapler_top")
            bbk["l_peak"] = max(bbk.get("l_peak", 0.0), F)
            return F >= F_PRESS

        def l_down(c):
            return [meas_wrist(c, "L") + np.array([0.0, 0.0, -0.07])]

        def l_up(c):
            return [meas_wrist(c, "L") + np.array([0.0, 0.0, 0.05])]

        def l_plan0(c):                          # t = 0: the smallest seated lean that lets the left heel reach
            if "sp_lean" not in bbk:             # the arm over the head (palmpress.lean_for -> seatlean.plan_lean)
                bbk["sp_lean"], bbk["sp_lplan"] = PM.lean_for(c, "L", geom(c)["head_top"], degs=LEAN_DEGS,
                                                              elbow_min=ELBOW_MIN, **L_PLAN_KW)
            return bbk["sp_lean"]

        def l_plan(c):                           # at the reach: re-solved on the held lean, seeded by the t = 0 plan
            b = PM.plan(c, "L", geom(c)["head_top"], seed=bbk["sp_lplan"]["q"], **L_PLAN_KW)
            c.mark(skill="palm_press", event="plan", err_mm=round(b["err"] * 1e3, 1), yaw=b["yaw"])
            return b

        def press_done(c):
            F = FH.link_force(c, "L", "stapler_top")
            bbk["l_peak"] = max(bbk.get("l_peak", 0.0), F)
            return F >= F_PRESS

        # two-stage seated lean: LEAN1 deg for the pick (deeper leans broke the pick), the rest of the
        # press lean (palmpress.lean_for) while the lifted stack is carried (the insert is closed loop on the stack);
        # the trunk comes back with R_home (a lean while the stack sits in the mouth throws it out)
        st = [Step("T_lean", SL.SeatedLean(lambda c: min(LEAN1, l_plan0(c)), T=1.2,
                                           until=lambda c: bool(bbk.get("fp_held")), back=False), lane="T"),
              Step("T_lean2", SL.SeatedLean(lambda c: max(0.0, bbk["sp_lean"] - LEAN1), T=1.5, back=False,
                                            until=lambda c: bool(bbk.get("l_up"))), lane="T", after="T_lean"),
              Step("R_wait", PT.Wait(1.25), lane="R")]
        st += FP.pinch_lift_steps("R", "papers", plan_fn, key="fp", lift=LIFT, hold_s=0.3, F_goal=F_GRIP, T_slide=1.6,
                                  set_back=False, after="R_wait")
        hold = next(x.skill for x in st if x.name == "R_grip")   # gain / goal schedule on the kit FlatHold
        _hstep = hold.step

        def hold_step(c):
            hold.k = K_FAST if not bbk.get("fp_held") else 2e-3
            hold.F_goal = F_HOLD2 if (bbk.get("r_in") and not bbk.get("fp_open")) else F_GRIP
            return _hstep(c)
        hold.step = hold_step

        def l_up_knots(c):                       # up from the hover, then the park pose (IK, leaned trunk held)
            k = c.kin
            k.sync(c.obs["mj_qpos"])
            W = k.wrist("L")
            p0, R0 = np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()
            hq, ko, names = PM.flat_q("L"), FH.keep_outs(c, "L", cross_body=False), set(FH.arm_names(c.info, "L"))
            out, seed, errs = [], None, []
            pw, Rw = geom(c)["L_w0"]
            Rp = Rw if L_PARK_R == "home" else R0
            for p_, R_ in ((p0 + np.asarray(L_UP1), R0), (pw + np.asarray(L_PARK), Rp)):
                s_ = FH.solve(c, "L", Pose(p_, R_), hq, ko, seed=seed)
                seed = dict(s_.targets)
                errs.append(round(float(s_.pos_err_m) * 1e3, 1))
                out.append({n: v for n, v in s_.targets.items() if n in names})
            k.sync(c.obs["mj_qpos"])
            c.mark(skill="sp", event="l_up_plan", err_mm=errs)
            return out

        st += [
            Step("R_carry2", FH.JointPath("R", lambda c: (r_target(c), c.blackboard["sp_carry"])[1], T=T_CARRY2,
                                          claims=("R_arm",), name="r_carry2"), lane="R", after="R_lift"),
            # support-first insert: the pinch is a hinge in pitch, so the stack's leading edge is first set down
            # on the anvil plate in front of the head (closed loop on the measured staple point), then the hand slides
            # it in under the head while lowering the near end: the anvil carries the far end, the hand's height sets
            # the pitch (THETA_D at the end), no attitude control through the hinge is needed.
            Step("R_insA", CP("R", r_touch, T=1.6, point=sp, until=on_anvil, hold_s=0.6, name="r_touch",
                              ki=5.0, corr_max=0.06, **RK), lane="R", after="R_carry2",
                 **({} if L_AFTER == "r_in" else {"when": lambda c: bool(c.blackboard.get("l_there"))})),
            Step("R_insert", CP("R", r_slide, T=1.6, point=pp, hold_s=0.4, settle_tol=0.002, name="r_slide",
                                ki=4.0, corr_max=0.04, **RK), lane="R", after="R_insA"),
            # the head on a 12-deg sloped stack pushed it out of the throat (14 N head force, then it slid
            # out): lay the stack (nearly) flat on the anvil before the press, rotating it about its leading edge
            Step("R_flat", CP("R", lambda c: r_slide(c, THETA_P), T=0.9, point=pp, hold_s=0.3,
                              settle_tol=0.002, name="r_flat", ki=4.0, corr_max=0.04, **RK),
                 lane="R", after="R_insert"),
            Step("r_in", EP.set_key("r_in"), lane="Rk2", after="R_flat"),
            # a closed-loop hold (ki 6, 6 cm correction) fought the press as the head laid the stack
            # flat (thumb spike 567 N, stack ejected): hold the commanded arm posture instead (compliant, no windup)
            (Step("R_hold", HoldXY("R", lambda c: np.r_[geom(c)["driver"][:2] + HOLD_OFF, sp(c)[2]],
                                   freeze=lambda c: FP.piece_on(c, "papers", "stapler_top", F=0.5)
                                   or FH.link_force(c, "L", "stapler_top") > 8.0,
                                   until=lambda c: bool(c.blackboard.get("l_up")), point=sp, name="r_holdxy"),
                  lane="R", after="R_flat") if HOLD_XY else
             Step("R_hold", PT.HoldArm("R", until=lambda c: bool(c.blackboard.get("l_up")), stiff=1.0, hand=False,
                                       timeout_s=20.0), lane="R", after="R_flat")),
            # the left reach runs while the right sets the stack in (closed loop on the stack), not while it
            # holds it in the mouth (the reach swayed the trunk and moved the held stack 20 mm, the driver
            # ended 7 mm from the stack's left edge); the left hand then waits over the head until the stack is in
            Step("L_reach", JP.JointPathReach("L", PM.reach_target(l_plan), T=T_LREACH, pre=L_PRE, vias=L_VIAS),
                 lane="L", after=L_AFTER),
            Step("l_there", EP.set_key("l_there"), lane="Lk0", after="L_reach"),
            Step("L_hover", PT.HoldArm("L", until=lambda c: bool(c.blackboard.get("r_in")), stiff=1.0, hand=True,
                                       timeout_s=20.0), lane="L", after="L_reach"),
            Step("L_press", PM.PalmPress("L", lambda c: geom(c)["head_top"], ("stapler_top",), press_done,
                                         F_set=F_PRESS + 8.0, F_max=F_PRESS + 25.0, stiff_press=L_STIFF,
                                         normal=L_NORMAL, v_free=V_PRESS, v_press=V_PRESS),
                 lane="L", after="L_hover"),
            Step("l_up", EP.set_key("l_up"), lane="Lk", after="L_press"),
            Step("L_park", FH.JointPath("L", l_up_knots, T=1.4, name="l_up_park"), lane="L", after="L_press", overlap_s=0.1),
            Step("R_pull", EP.CartPath("R", r_pull, T=0.9, point=sp), lane="R", after="R_hold"),
        ]
        st += FP.edge_place_steps("R", "papers", plan_fn, key="fp", after="R_pull", home=False, above=PLACE_ABOVE)
        st.append(Step("R_home", FH.JointHome("R", T=2.0, trunk=True), lane="R", after="R_out2", overlap_s=0.1))
        # the left arm goes home with the trunk (R_home brings the lean back): on the leaned trunk the arm's home
        # posture puts the hand on the desk top
        st.append(Step("L_home", FH.JointHome("L", T=2.0, knots=lambda c: {"L_wrist_flex": L_HVIA[0], "L_elbow_flex": L_HVIA[1]}),
                       lane="L", after="R_out2", overlap_s=0.1))
        return Plan(*st)


if E("SP_DBG") == "1":
    FH.dump_log_hook(Policy)
