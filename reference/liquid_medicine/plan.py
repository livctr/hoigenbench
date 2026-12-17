"""liquid_medicine (ADL-059) reference plan (2026-11-21/22).

Approach (official start, healthy SMPL-X v4 body, seated; reads only info / obs / ctx.kin):
 1 door_open: R hooks the bar (handle family 'hook'), DoorRide to LM_DOOR 60 deg, opens the fingers while backing off
   along the door's normal, leaves downward under the door's overhang.
 2 cup_out: R sweeps the door wider from its inner side (LM_WEND 100 deg, so the forearm clears it), tripod on the cup
   wall (h 16 mm, thumb az -105), up / out / down at CUP_SPOT, release.
 3 bottle_out: R wrap (thumb on the body) at h 68 mm, out of the opening along -y, set at the work spot (-0.03, 0.12).
 4 cap_off: R holds the bottle; L palm pushes and turns the child-resistant cap off (PalmPushTurn, ~16 strokes), L tripod
   sets it on the table, lets go and lifts 7 cm off it (L_lift), then L_home (via in front of the table edge) after
   the pour's set-down.
 5 pour: R lifts, carries to a 75 deg pre-tilt with the mouth over the cup, TiltPour about the measured mouth at 20 deg/s
   until N_STOP 30 particles landed or falling (reach 35 mm), tilts back at 120 deg/s (LM_BRATE: at 60 deg/s the
   after-flow gave 39-40 = the edge of the 33-39 band; 120 gives 36-38), rights the bottle and sets it at the work spot.
 6 door_close: R lets go, passes in front of the open door's free edge with the fingers UP (palm toward -x, forearm
   hanging in front of the table edge, 11-14 cm off the edge), turns the fingers toward the hinge right of the outer
   face, lands the palm on it at radius 0.23 m, table + 26 cm (above the handle bar: lower, the thumb hooked the bar and
   pulled the door open again), walks it shut (palm-flat -> finger pads leaning in over the last 30 deg) to 3 deg past
   closed, holds 0.5 s, backs off to y -0.24 (clear of the table edge), joint-space home. Every trunk=True IK chain that
   feeds a JointPath uses trunk_mode 'always' ('auto' dropped the trunk keys at alternate knots).
Motion: Hermite / minimum-jerk joint paths through IK knots (FH.JointPath), blended steps (overlap_s); hand shapes are
constants, arm joint angles always come from IK on scene constants. IK joint_cost on the clavicle (body v4). The
scapulohumeral rhythm option is OFF in the door close: offline it drove the wrist to its flexion / deviation limits and
cut the pass's forearm clearance to 28 mm. Dev knobs: LM_* env (defaults = the official configuration); LM_STAGE picks how
far the plan goes."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import drawer_door as dd  # noqa: E402
from door import DoorRide  # noqa: E402
from _lib import finehand as FH  # noqa: E402
import numpy as np  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.grasp import api as gapi  # noqa: E402
from hoigenbench.grasp.families import handle  # noqa: E402
from hoigenbench.grasp.protocol import SetFlag  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.reach import Home  # noqa: E402

E = lambda k, d: float(os.environ.get(k, d))
DOOR_OPEN = math.radians(E("LM_DOOR", "60"))   # past ~70 deg the R arm runs out and the hook slips (door 73 -> 60)


def door_open(ctx, after=None):
    """R hooks the bar (handle family, grasp 'hook'), DoorRide to DOOR_OPEN, the family's release."""
    p = "door_"
    gs = handle.grasp_steps({}, "cabinet", "R", ctx, gapi.family_tune(handle, {"grasp": "hook"})).renamed(p)
    st = list(gs.steps)
    if after is not None:
        st[0].after = after
    ride = Step(f"{p}ride", DoorRide("R", "cabinet", DOOR_OPEN, T=E("LM_DT", "2.2"), lead_deg=E("LM_LEAD", "8"),
                                     extra_turn=E("LM_XT", "0")), lane="R", after=gs.grasped("R"))
    st.append(ride)
    st.append(Step(f"{p}flag", SetFlag(gapi.release_key("cabinet", p)), lane="flags", after=ride.name))
    # release (the family's release pulled the door 18 -> 12 deg, in one run 63 -> 0): open the fingers FIRST, then
    # back the wrist off along the door's outward normal (the bar's out axis turned with the door), then on
    hq = {n: 0.0 for n in FH.hand_names(ctx.info, "R")}
    hq.update({"R_thumb_cmc_abd": 0.5, "R_thumb_cmc_flex": 0.2})
    leaf = dd.Leaf(ctx, "cabinet")
    out0 = np.array(ctx.info["constants"]["objects"]["cabinet"]["handle"]["out_local"], float)

    def back(c):           # the knots keep the hand as it is (the hook): JointPath writes the knots' hand targets
        from hoigenbench.skills.kin import Pose
        from hoigenbench.skills.reach import commanded
        arm = FH.arm_names(c.info, "R")
        k = c.kin
        hnow = commanded(c, list(hq))
        k.sync(c.obs["mj_qpos"]); k.set_commanded(commanded(c, arm + list(hq))); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist("R")
        n = leaf.dir(out0, 0.0, leaf.q(c))
        ko = FH.keep_outs(c, "R")
        # the door at 65 deg overhangs the table's near edge (free edge at y -0.24, inside the body's reach only from
        # the outside face), so the hand leaves DOWNWARD: pull 3 cm out hooked, open while backing off along the door's
        # normal, then drop below the table top (z LM_DROPZ) in front of the table edge, under the door's overhang
        b1, b2, zd = E("LM_BACK1", "0.03"), E("LM_BACK2", "0.12"), E("LM_DROPZ", "0.68")
        p3 = W.p + b2 * n
        p3 = np.array([p3[0], min(p3[1], -0.08), zd])
        p4 = np.array([E("LM_P4X", "0.28"), -0.18, zd])      # then left under the overhang, clear of the free edge
        out = FH.chain(c, "R", [Pose(W.p + b1 * n, W.R), Pose(W.p + b2 * n, W.R), Pose(p3, W.R), Pose(p4, W.R)],
                       [hnow, hq, hq, hq], ko)
        return [q for q, _ in out]
    # d5: the hook's fingers point at the door face, so opening them first pushed the door shut (63 -> 0); d6: pulled back
    # 9 cm hooked (door 63 -> 78, it follows the hook), then opened: shut again. Now ONE path: back 4 cm hooked, then on
    # to 14 cm while the hand opens (the wrist retreats faster than the uncurling fingertips advance); d7: the door then
    # followed to 74 deg and Home swept the hand (outside the door's free edge) into its face: a third knot 12 cm toward
    # the body first
    st.append(Step(f"{p}back", FH.JointPath("R", back, E("LM_BACK_T", "1.4")), lane="R", after=f"{p}flag"))
    st.append(Step(f"{p}open", FH.HandTo("R", hq, E("LM_OPEN_T", "0.5")), lane="R_hand", after=f"{p}back"))
    return st, f"{p}open"


CUP_H, CUP_AZ = E("LM_CUPH", "0.016"), E("LM_CAZ", "-105")    # plan-time IK: R tripod pads 22 mm up the 31 mm cup, thumb az -90..-120 IK-clean (trunk ~13 deg)
CUP_SPOT = (E("LM_CUPX", "-0.06"), E("LM_CUPY", "0.19"))   # at (-0.10, 0.18) the chest guard blocked the pour carry   # the cup's place on the table: front, a little left (text step 2)
PINCH_KW = dict(F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0, seek_through_N=2.0, timeout_s=5.0, center=True)
CUP_GRIP = dict(grip_mode="depth", F_floor_N=E("LM_CUPF", "1.8"), grip_kw={"stiff_hand": 0.5}, trunk=True)
# a2-a5: the cup (6 g, wall flaring 2.7 deg) slid down out of a 1 N tripod at h 22 mm in the carries: pads lower, firmer
OPEN_Y = 0.04             # a point in front of the carcass (front face y 0.14): objects leave the opening along -y first


def _up():
    from hoigenbench.agents.adl.plans.bottle_pour import _up_frame
    return _up_frame()


def cup_out(ctx, after):
    """R tripod on the cup's wall (thumb in front), up 2 cm, out of the opening, down at CUP_SPOT, release.
    The reach passes a via left of the open door's free edge and above the table edge (the hand starts below the table
    top under the door's overhang after the door release)."""
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease, TripodPinch
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills import events as EV
    cup = ctx.scene.obj("dosing_cup")
    tz = float(ctx.scene.table_z)
    tri = ctx.hands["R"].shape("tripod", radius=cup.radius_at(CUP_H), h=CUP_H)
    via = (E("LM_CVX", "0.18"), E("LM_CVY", "-0.07"), tz + E("LM_CVZ", "0.13"))
    cb = lambda c: np.asarray(c.scene.obj("dosing_cup").base, float)
    leaf = dd.Leaf(ctx, "cabinet")
    leaf_q = lambda c: float(leaf.q(c))

    def up_left(c):         # a2: the reach from under the door's overhang went up through the free edge (door 66 -> 84):
        from hoigenbench.skills.reach import commanded   # first LEFT below the table top, then up in front of the edge
        hq = commanded(c, FH.hand_names(c.info, "R"))
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist("R")
        # b4: rising across the table edge the fingertips rubbed its front face (C4 2.4 s): back from the edge, then up
        pts = [np.array([E("LM_U1X", "0.22"), -0.21, tz - 0.04]), np.array([E("LM_U1X", "0.22"), -0.20, tz + 0.06])]
        if E("LM_WIDEN", "1"):
            # a3: with the door at 66 deg the R forearm met the door's inner face in the cup reach and carry (up to 80 N,
            # door 66 -> 88, the cup lost in the jolt): the open hand first sweeps the door wider from its inner side (the
            # hand moves on an arc about the hinge at radius LM_WR, LM_WD deg behind the door, to LM_WEND deg)
            hz = tz + E("LM_WZ", "0.12")
            hx, hy = c.info["constants"]["objects"]["cabinet"]["joint"]["pivot_world"][:2]
            r = E("LM_WR", "0.21")
            q0 = math.degrees(leaf_q(c))
            pts.append(np.array([hx - r * math.cos(math.radians(q0 - 18)), hy - r * math.sin(math.radians(q0 - 18)), hz]))
            for a in np.linspace(q0 - E("LM_WD", "8"), E("LM_WEND", "100"), 4):
                pts.append(np.array([hx - r * math.cos(math.radians(a)), hy - r * math.sin(math.radians(a)), hz]))
        pts.append(np.array([via[0], via[1], via[2]]))
        out = FH.chain(c, "R", [Pose(pp, W.R) for pp in pts], [hq] * len(pts), FH.keep_outs(c, "R"))
        c.mark(skill="up_left", event="plan", pts=[[round(float(v), 3) for v in pp] for pp in pts],
               ik_mm=[round(1e3 * so.pos_err_m, 1) for _, so in out])
        return [q for q, _ in out]
    return [
        Step("R_up_left", FH.JointPath("R", up_left, E("LM_ULT", "2.6")), lane="R", after=after),
        Step("R_cup_reach", Reach("R", goal=lambda c: tri.wrist_for(c.scene.obj("dosing_cup"), region=(CUP_H, CUP_AZ)),
                                  shape=tri, size=2 * cup.radius_at(CUP_H), obj="dosing_cup", T=E("LM_CRT", "1.4"),
                                  trunk=True, approach_v_max=0.12), lane="R", after="R_up_left", overlap_s=0.2),
        Step("R_cup_pinch", TripodPinch("R", "dosing_cup", tri, **dict(PINCH_KW, F_tip_N=E("LM_CUPF", "1.8"))), lane="R", after="R_cup_reach"),
        Step("R_cup_up", PinchCarry("R", "dosing_cup", goal=lambda c: Pose(cb(c) + [0, 0, 0.02], _up()), T=0.4, **CUP_GRIP),
             lane="R", after="R_cup_pinch"),
        Step("R_cup_out", PinchCarry("R", "dosing_cup", goal=lambda c: Pose(np.array([cb(c)[0], E("LM_CUPOY", "0.03"), tz + 0.05]), _up()),
                                     T=1.1, **CUP_GRIP), lane="R", after="R_cup_up"),
        Step("R_cup_place", PinchCarry("R", "dosing_cup", goal=lambda c: Pose(np.array([CUP_SPOT[0], CUP_SPOT[1], tz + 0.002]), _up()),
                                       T=E("LM_CPT", "1.5"), lower_to_contact=True, touch_h=0.015, place_tol_m=0.03, **CUP_GRIP),
             lane="R", after="R_cup_out"),   # c3: touched down 11 cm short
        Step("R_cup_settle", PinchHold("R", "dosing_cup", tri, grip_mode="depth"), lane="R", after="R_cup_place",
             until=EV.held_for(EV.stationary("dosing_cup"), 0.3)),
        Step("R_cup_release", PinchRelease("R", "dosing_cup", tri), lane="R", after="R_cup_settle"),
    ], "R_cup_release"


def _hold_kw():
    """The R wrap's hold. With the library regulator alone (ratio 2, alpha free) the grip fell from
    6 N to 0 while the pour carry tilted the bottle 15 -> 50 deg (palm and thumb contacts lost, slip 9 -> 400 mm/s): the
    bottle fell. LM_HK 1 = drink_water's pouring hand (bottle_pour L_HOLD_KW + brace 0.6, mirrored as bottle_backpack's
    R_HOLD_KW: thumb_alpha 0.3, pull_in, alpha_min 0.7, ratio 4.5 = C5's full band 4.5-6.2); 2 = 1 + the move brace
    (Flanagan & Wing 1997: grip force rises with the self-made load change of an arm movement)."""
    hk = int(E("LM_HK", "2"))
    kw = {}
    if hk >= 1:
        kw = {"thumb_alpha": 0.3, "pull_in": {"mcp": -0.2, "curl": 0.35, "cmc": 0.3}, "brace_alpha": 0.6,
              "alpha_min": E("LM_HAMIN", "0.7"), "ratio": E("LM_HRATIO", "4.5")}
    if hk >= 2:
        kw["move_alpha"] = E("LM_HMOVE", "0.9")
    return kw


def bottle_out(ctx, after):
    """R wrap (h 55 mm, az LM_RAZ -20: wrist front-left, plan-time IK: clean -60..20 only WITH the trunk lean; arm-only
    it misses by 22-47 mm) through a via in front of the opening, lift 2 cm, out of the opening, down at the
    work spot WORK (the push-turn spot, dev g1), then the arm holds still (press_turn.HoldArm)."""
    from hoigenbench.skills.grasp import Hold, WrapGrasp
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.transport import Carry, Lift
    from hoigenbench.skills.kin import Pose
    from _lib import press_turn as PT
    src = ctx.scene.obj("bottle")
    tz = float(ctx.scene.table_z)
    wrap = ctx.hands["R"].shape("wrap", radius=src.radius_at(0.05), obj=src, thumb="body")
    rh, raz = E("LM_RH", "0.068"), E("LM_RAZ", "-15")   # b2: at h 55 mm the palm heel pressed the floor lip (240 N)
    work = (E("LM_WX", "-0.03"), E("LM_WY", "0.12"))
    via = (E("LM_BVX", "0.22"), E("LM_BVY", "-0.05"), tz + E("LM_BVZ", "0.12"))   # c1/c2: (0.25, -0.03, 0.13) failed the reach   # a7: from the cup spot (behind the carcass
    # front plane) the fingers ran into the left wall (392 N): in front of the carcass first
    return [
        Step("R_bot_reach", Reach("R", goal=lambda c: wrap.wrist_for(c.scene.obj("bottle"), region=(rh, raz)), shape=wrap,
                                  size=2 * src.radius_at(0.05), obj="bottle", T=E("LM_BRT", "2.4"), trunk=True, via=via,
                                  approach_v_max=0.12, thumb_open_deg=20, blend=0.0),
             lane="R", after=after),   # c3: the transport blended into the approach, the fingers swept the bottle over
        Step("R_bot_grasp", WrapGrasp("R", "bottle", wrap), lane="R", after="R_bot_reach", overlap_s=0.15),
        Step("R_bot_hold", Hold("R", "bottle", wrap, mass_kg=0.2, lose_s=1e6, **_hold_kw()), lane="R_hand", after="R_bot_grasp",   # c5: "lost" at the L palm landing ended the plan
             until=lambda c: c.blackboard.get("steps", {}).get("R_ret_place" if E("LM_RET", "1") else "R_p_place") in ("done", "failed", "skipped")),
        Step("R_bot_lift", Lift("R", "bottle", dz=0.02, T=0.5, trunk=True), lane="R", after="R_bot_grasp"),
        Step("R_bot_out", Carry("R", "bottle", goal=lambda c: Pose(np.array([E("LM_OUTX", "0.30"), OPEN_Y, tz + 0.03]), _up()),
                                T=0.9, free_yaw=True, trunk=True), lane="R", after="R_bot_lift"),
        Step("R_bot_set", Carry("R", "bottle", goal=lambda c: Pose(np.array([work[0], work[1], tz + 0.003]), _up()),
                                T=1.3, free_yaw=True, trunk=True), lane="R", after="R_bot_out"),
        Step("R_bot_still", PT.HoldArm("R", stiff=1.4, hand=False, timeout_s=None,
                                       until=lambda c: c.blackboard.get("steps", {}).get("L_cap_place") == "done"),
             lane="R", after="R_bot_set"),
    ], "R_bot_set"


def cap_off(ctx, after):
    """The cap stage of plan_cap.py (dev run 15.09: 390 deg in 12 palm strokes, tripod cap pick to the table) on the
    bottle R brought to the work spot: the L palm pushes and turns the cap off, the L tripod sets it upright on the table."""
    import plan_cap as PC
    from pushturn import PALM_LOC, PalmPushTurn, pre_knots
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease, TripodPinch
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.executor import Skip
    from hoigenbench.skills import events as EV
    top_dz = float(ctx.info["constants"]["objects"]["cap"]["cr"]["shell_top_z"])
    done = lambda c: float(c.obs["extra"].get("cap_thread_engaged", 1.0)) < 0.5
    kw = dict(PC.PT_DEF)
    cap = ctx.scene.obj("cap")
    tri = ctx.hands["L"].shape("tripod", radius=cap.radius_at(PC.TRI_H), h=PC.TRI_H)
    pl = PALM_LOC * np.array([-1.0, 1.0, 1.0])
    pt = PalmPushTurn("L", "cap", top_dz, PC.HEAD, done, reach=False, palm_loc=pl, **kw)
    kn = pre_knots("L", "cap", top_dz, PC.HEAD, stroke_deg=kw.get("stroke_deg", 50.0), th_start_deg=kw.get("th_start_deg"))
    cs = PC.CAP_SPOT
    return [
        Step("L_pre", FH.JointPath("L", kn, 2.0), lane="L", after=after),
        Step("L_unscrew", pt, lane="L", after="L_pre", overlap_s=0.1),
        Step("L_reach_cap", Reach("L", goal=lambda c: tri.wrist_for(c.scene.obj("cap"), region=(PC.TRI_H, PC.TRI_AZ)), shape=tri,
                                  size=2 * cap.radius_at(PC.TRI_H), obj="cap", T=1.0), lane="L", after="L_unscrew"),
        Step("L_pinch", TripodPinch("L", "cap", tri, **PC.PINCH_KW), lane="L", after="L_reach_cap"),
        Step("L_cap_off", PinchCarry("L", "cap", goal=lambda c: Pose(np.asarray(c.scene.obj("cap").base, float) + [0, 0, 0.05], _up()),
                                     T=0.6, **PC.CAP_GRIP), lane="L", after="L_pinch"),
        Step("L_cap_place", PinchCarry("L", "cap", goal=lambda c: Pose(np.array([cs[0], cs[1], c.scene.table_z + 0.002]), _up()),
                                       T=1.0, lower_to_contact=True, **PC.CAP_GRIP), lane="L", after="L_cap_off", on_fail=Skip()),
        Step("L_cap_settle", PinchHold("L", "cap", tri, grip_mode="depth"), lane="L", after="L_cap_place",
             until=EV.held_for(EV.stationary("cap"), 0.3)),
        Step("L_cap_release", PinchRelease("L", "cap", tri), lane="L", after="L_cap_settle"),
        # the released tripod's open fingers hang round the cap (wrist 20 cm up, tips at the table), and
        # L_home's first move toward the body swept the L thumb through it (14.6 N at 79.6 s): the cap fell off the
        # table onto the L leg and the floor (M4 penetration LeftLeg-cap). The hand now lifts straight up off the cap
        # after letting go (LM_LLZ), and goes home from there
        Step("L_lift", FH.JointPath("L", _l_lift, E("LM_LLT", "0.8")), lane="L", after="L_cap_release"),
        Step("L_home", FH.JointHome("L", T=E("LM_LHT", "2.0"), knots=_l_home_via if E("LM_LHVIA", "1") else None),
             lane="L", after="L_lift"),
    ], "L_cap_release"


def _l_lift(c):
    """The L wrist LM_LLZ straight up from where the cap release left it (orientation and hand kept)."""
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.reach import commanded
    k = c.kin
    hq = commanded(c, FH.hand_names(c.info, "L"))
    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist("L")
    out = FH.chain(c, "L", [Pose(np.asarray(W.p, float) + [0.0, 0.0, E("LM_LLZ", "0.07")], W.R)], [hq], FH.keep_outs(c, "L"))
    c.mark(skill="L_lift", event="plan", ik_mm=[round(1e3 * so.pos_err_m, 1) for _, so in out])
    return [q for q, _ in out]


def _l_home_via(c):
    """L_home's via (JointHome passes it at mid-path). Before: the joint-space home from the cap spot (wrist
    5 cm behind the table's front edge, 20 cm up) dragged the L fingertips over the edge (42-64 N, 1.6-4.3 s: C4). The via
    = the wrist pulled back toward the body above the edge (LM_LHVY in front of it, LM_LHVZ over the top, x halfway to
    its rest x), so the descent to the lap runs in front of the edge; IK from the current command."""
    from hoigenbench.skills.kin import Pose
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist("L")
    x_rest = -0.10                                   # the L wrist at rest on the thigh (log t 0: -0.103, -0.198, 0.643)
    p = np.array([0.5 * (float(W.p[0]) + x_rest), E("LM_LHVY", "-0.17"), float(c.scene.table_z) + E("LM_LHVZ", "0.11")])
    sol = FH.solve(c, "L", Pose(p, W.R), {}, FH.keep_outs(c, "L"))
    c.mark(skill="L_home_via", event="plan", p=[round(float(v), 3) for v in p], ik_mm=round(1e3 * sol.pos_err_m, 1))
    return {n: float(v) for n, v in sol.targets.items() if n.startswith("L_") and n in FH.arm_names(c.info, "L")}


MOUTH_Z, RIM_Z = 0.1183, 0.031      # bottle mouth and cup rim heights above their bases (info constants)
POUR_TILT, POUR_MAX = E("LM_PTILT", "98"), E("LM_PMAX", "125")   # pour rig: the flow starts at 96-107 deg of tilt
N_STOP = E("LM_NSTOP", "30")   # g1: 34 -> 42 in the cup (after-flow 8 at 104 deg)
#   # stop at 20 -> 22 in the cup (the after-flow ~2 at 98 deg): 34 -> ~36 (line 36)
#        # rig: stop at 20 (in + falling) at 20 deg/s -> 35 in the cup (9.8 mL): the stream runs on
PRE_TILT, PRE_UP = E("LM_PRET", "75"), E("LM_PREUP", "0.02")   # the carry ends tilted PRE_TILT, the mouth PRE_UP above its pour
# height (lowered in the tilt). At 55 deg with the mouth 4 cm over the rim the base sat at z 0.743 and its rim edge
# 20 mm INTO the table: the hand was levered off the bottle (it fell on its side). At 75 deg the base edge is 17 mm up.
POUR_UP = E("LM_PUP", "0.025")       # the mouth this far over the cup rim while pouring
HAND_DIR = E("LM_HDIR", "-75")      # deg, world direction bottle -> wrist at the pour (plan-time IK: wrist in front of the
                                    # bottle, az 0..30, IK-clean at 90-125 deg tilt; az -30 is 13-18 mm short)
MOUTH_DX = E("LM_MDX", "0.010")   # at -6 mm the stream (it leaves the lower lip, 1.5 mm toward the
# bottle, and drifts 1-2.5 cm along the pour) fell past the cup's far wall; at -6 mm the hand's digits (they reach the
# shoulder, 2.5 cm from the mouth) sat on the cup's near wall and tipped it 15-29 deg. f1 at +10 mm: 22 of 22 in the cup.
#    # the mouth this far past the cup centre (away from the bottle; rig: -4..-8 mm)


def _Rz(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])


def _Ry(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, 0, s_], [0, 1.0, 0], [-s_, 0, c]])


def _cup_ok(cls):
    """cls (Carry / TiltPour) whose arm keep-outs leave out the dosing cup. The cup's keep-out capsule (radius
    19.5 + 10 mm, hemispherical top 30 mm over the rim) covers the spot where the wrap's fingers sit, under the bottle 5 cm
    from the mouth, when the mouth is 2 cm over the cup: the per-tick IK fled it (ik 90-132 mm) and the hand flung the
    cup. The fingers pass 2-3 cm right of the cup's wall there; a real touch would still show in the contacts (C4)."""
    from hoigenbench.skills.reach import ArmDriver

    class K(cls):
        def start(self, ctx):
            super().start(ctx)
            drv = ArmDriver.of(ctx, self.side)
            drv.keep_out = [k for k in (drv.keep_out or []) if getattr(k, "name", None) != "dosing_cup"]
    K.__name__ = cls.__name__
    return K


def _fresh(cls):
    """cls (Lift) that re-captures the hand-bottle transform at its start. The arm driver kept the object-mode
    capture from R_bot_lift (22 s); the L palm's 390 deg unscrew then spun the bottle ~57 deg in the R hand, so the pour
    carry's goals were mapped to the wrist through a stale transform: the integrator chased a 57 deg spin error about the
    bottle's own axis (meaningless for a round bottle) and rolled the hand onto the top of the bottle, the thumb hanging
    under the neck onto the cup (9 N). A fresh capture = the transform as it is now (as Carry._recover does)."""
    from hoigenbench.skills.reach import ArmDriver

    class K(cls):
        def start(self, ctx):
            if E("LM_FRESH", "1"):
                ArmDriver.of(ctx, self.side).mode = None
            super().start(ctx)
    K.__name__ = cls.__name__
    return K


def _measured_pivot(cls):
    """TiltPour whose pivot is the bottle mouth where it MEASURES now, expressed in the commanded object frame (the track
    end). The bottle hangs in the hand 2-3 deg less tilted and twisted ~14 deg (axis y 0.24): the commanded
    mouth was 27 mm (y) and 22 mm (z) off the real one, so the arc about the commanded mouth and the servo's goal (the
    commanded pivot) both aimed the real mouth at the wrong spot (it went into the cup's rim, the cup fell)."""
    from hoigenbench.skills.reach import ArmDriver

    class K(cls):
        def start(self, ctx):
            from _lib import pour as PL
            drv = ArmDriver.of(ctx, self.side)
            tr = drv.track
            if drv.mode == "object" and drv.obj == self.obj and tr is not None:
                b, Rb = PL.obj_frame(ctx, self.obj)
                m = b + Rb @ np.asarray(self.pivot_local, float)
                self.pivot_local = np.asarray(tr.R_end, float).T @ (m - np.asarray(tr.p_end, float))
                ctx.mark(skill="pour_pivot", event="plan", pivot_local=[round(float(v), 4) for v in self.pivot_local])
            super().start(ctx)
    K.__name__ = cls.__name__
    return K


def pour(ctx, after):
    """R lifts the bottle off the work spot, carries it (turned about its axis so the wrist is in front, HAND_DIR) to a
    55 deg pre-tilt with the mouth over the cup, tilts it about the mouth (TiltPour, top toward -x) until N_STOP particles
    are in the cup or falling, tilts back, carries it back to the work spot and sets it down (keeps holding)."""
    from _lib import pour as PL
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.transport import Carry, Lift, Place
    from hoigenbench.skills.executor import Skip
    tz = float(ctx.scene.table_z)
    work = (E("LM_WX", "-0.03"), E("LM_WY", "0.12"))
    store = {}
    src = ctx.scene.obj("bottle")
    hq = ctx.hands["R"].shape("wrap", radius=src.radius_at(0.05), obj=src, thumb="body").at(1.0)

    def pre_goal(c):          # c7: Carry calls the goal EVERY tick; recomputed from the moving wrist it spun the bottle
        if "pre" in store:    # (hd -77 -> +127 deg) and the pour tilted a wrong-way-up bottle: frozen at the first call
            return store["pre"]
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = np.asarray(k.wrist("R").p, float)
        b, Rb = PL.obj_frame(c, "bottle")
        hd = math.atan2(W[1] - b[1], W[0] - b[0])
        R = _Ry(-math.radians(PRE_TILT)) @ _Rz(math.radians(HAND_DIR) - hd) @ PL.level_yaw(Rb)
        cup = np.asarray(c.scene.obj("dosing_cup").base, float)
        mouth = np.array([cup[0] + MOUTH_DX, cup[1], tz + RIM_Z + POUR_UP + PRE_UP])
        store["R_up"] = _Rz(math.radians(HAND_DIR) - hd) @ PL.level_yaw(Rb)
        c.mark(skill="pour_pre", event="plan", hd=round(math.degrees(hd), 1), cup=[round(float(v), 3) for v in cup])
        store["pre"] = Pose(mouth - R @ np.array([0, 0, MOUTH_Z]), R)
        store["mouth"] = mouth
        return store["pre"]

    def aim_goal(c):          # the carry's goal shifted by the measured mouth's miss (the bottle hangs in the hand)
        if "aim" in store:
            return store["aim"]
        b, Rb = PL.obj_frame(c, "bottle")
        d = store["mouth"] - (b + Rb @ np.array([0, 0, MOUTH_Z]))
        n = float(np.linalg.norm(d))
        if n > 0.06:
            d *= 0.06 / n
        P = store["pre"]
        store["aim"] = Pose(np.asarray(P.p, float) + d, P.R)
        c.mark(skill="pour_aim", event="plan", d_mm=[round(1e3 * float(v), 1) for v in d])
        return store["aim"]

    def stop(c):
        a, b_ = PL.landed_or_falling(c, "bottle", "dosing_cup", reach_m=E("LM_REACH", "0.035"))   # splashed
        # particles 4-12 cm from the cup axis were counted as "falling toward it" (library reach 0.12) and stopped the pour
        return a + b_ >= N_STOP

    def back_goal(c):
        return Pose(np.array([work[0], work[1], tz + 0.02]), store.get("R_up", np.eye(3)))
    ax = lambda c: np.array([0.0, -1.0, 0.0])
    return [
        Step("R_p_lift", _fresh(Lift)("R", "bottle", dz=E("LM_PLZ", "0.06"), T=0.7, trunk=True), lane="R", after=after),
        Step("R_p_carry", (PL.NomCarry("R", "bottle", goal=pre_goal, T=E("LM_PCT", "1.8"), free_yaw=False, trunk=True,
                                       hand_q=hq, calm=True, cmd_slew=0.25, cmd_slew_deg=60.0, clearance_m=0.01)
                           if E("LM_NOMC", "0") else
                           _cup_ok(Carry)("R", "bottle", goal=pre_goal, T=E("LM_PCT", "1.8"), free_yaw=False, trunk=True,
                                          clearance_m=0.01, tol_deg=E("LM_CTOL", "90"))),
             lane="R", after="R_p_lift", overlap_s=0.2, on_fail=Skip()),   # "not arrived" on the bottle's spin
        # about its own axis (err 58 deg; the round bottle's yaw in the hand moved in the unscrew), not on its position
        Step("R_p_aim", _cup_ok(Carry)("R", "bottle", goal=aim_goal, T=E("LM_AIMT", "0.7"), free_yaw=False, trunk=True,
                                       tol_deg=E("LM_CTOL", "90")),
             lane="R", after="R_p_carry", overlap_s=0.0, on_fail=Skip()),   # water_plant's NomCarry (plan-time posture 20 mm off, cmd
        # slew 60 deg/s) lagged 4-12 cm, the IK hit the cup keep-out (ik 132 mm) and the R little finger flung the cup 47 cm
        # TiltPour's nom (a new trunk-lean nominal posture, Chest_rot -13 deg, set at its start after a Carry
        # that had none) jolted the bottle 7 cm up in 0.2 s at the tilt start (err 73 mm): 21 particles splashed out,
        # the cup was knocked over. nom off: the IK keeps the carry's posture family.
        Step("R_pour", _measured_pivot(_cup_ok(PL.TiltPour))("R", "bottle", np.array([0.0, 0.0, MOUTH_Z]), ax, POUR_TILT, stop, lower_m=PRE_UP,
                                   raise_m=E("LM_RAISE", "0.05"), back_upright_deg=E("LM_BUP", "60"), tilt_max_deg=POUR_MAX, rate_deg_s=E("LM_PRATE", "20"), back_rate_deg_s=E("LM_BRATE", "120"),
                                   creep_deg_s=5.0, flow_min=6.0, trunk=True, hand_q=hq,
                                   nom=bool(E("LM_TNOM", "0"))), lane="R", after="R_p_aim", overlap_s=0.0),
        # the tilt back to upright about the mouth (raise 3 cm) drove the base into the table next to the cup and
        # knocked it 9 cm: TiltPour tilts back to LM_BUP 60 deg (no flow below ~90) with the mouth raised 5 cm (the base's
        # low edge 2.6 cm over the table, 10 cm right of the mouth); the Carry rights it on the way to the work spot (its
        # path passes >= 6.6 cm from the cup's axis; 4.4 cm is contact)
        Step("R_p_back", Carry("R", "bottle", goal=back_goal, T=1.5, free_yaw=False, trunk=True), lane="R", after="R_pour",
             overlap_s=0.2),
        Step("R_p_place", Place("R", "bottle", spot_xy=work), lane="R", after="R_p_back", overlap_s=0.2, on_fail=Skip()),
        Step("R_p_still", PT_hold("R"), lane="R", after="R_p_place"),
    ], "R_p_place"


def PT_hold(side):
    from _lib import press_turn as PT
    return PT.HoldArm(side, stiff=1.4, hand=False, timeout_s=None)


def PT_hold_T(side, T):
    from _lib import press_turn as PT
    return PT.HoldArm(side, T=T, stiff=1.2, hand=True, timeout_s=None)


def bottle_return(ctx, after):
    """The bottle goes back into the cabinet upright (text: put the bottle back): the reverse of bottle_out. R (still
    holding it after the pour's set-down) lifts it 2 cm, carries it to the point in front of the opening (OPEN_Y), in to
    its start spot on the carcass floor and sets it down; door_close's R_release then lets go inside the carcass."""
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.transport import Carry, Lift, Place
    from hoigenbench.skills.executor import Skip
    spot = (E("LM_RTX", "0.34"), E("LM_RTY", "0.22"))
    fz = float(ctx.scene.support_z(spot))
    tz = float(ctx.scene.table_z)
    zz = max(fz, tz)
    return [
        Step("R_ret_lift", Lift("R", "bottle", dz=E("LM_RLZ", "0.025"), T=0.6, trunk=True), lane="R", after=after),
        Step("R_ret_out", Carry("R", "bottle", goal=lambda c: Pose(np.array([E("LM_ROX", "0.30"), OPEN_Y, zz + E("LM_ROZ", "0.03")]), _up()),
                                T=E("LM_ROT", "1.4"), free_yaw=True, trunk=bool(E("LM_RTR", "0"))), lane="R", after="R_ret_lift", overlap_s=0.15),
        Step("R_ret_in", Carry("R", "bottle", goal=lambda c: Pose(np.array([spot[0], spot[1], fz + E("LM_RIZ", "0.02")]), _up()),
                               T=E("LM_RIT", "1.1"), free_yaw=True, trunk=bool(E("LM_RTR", "0"))), lane="R", after="R_ret_out", overlap_s=0.15),
        Step("R_ret_place", Place("R", "bottle", spot_xy=spot, surface_z=fz, trunk=True), lane="R", after="R_ret_in",
             overlap_s=0.15, on_fail=Skip()),
    ], "R_ret_place"


def door_close(ctx, after):
    """Door close v2 (offline IK: clean from 79 deg to -3 deg, wrist extension <= 54 deg): R lets go of
    the bottle, goes round the open door's free edge to its outer face (hand flat, fingers toward the hinge, the forearm
    beyond the free edge so it never crosses the door), and walks the door shut with the palm centre at radius LM_CR on the
    face (pressed LM_CP into it). The fingers turn up as the door closes (b: 90 -> 20 deg from up toward the hinge) and,
    over the last 30 deg, lean 45 deg into the door (the finger pads push: palm-flat at closed needs wrist extension
    beyond its 64 deg range). It ends 3 deg past closed for the magnetic catch, backs off behind the table edge, homes."""
    from hoigenbench.skills.grasp import Release
    from hoigenbench.skills.kin import Pose
    tz = float(ctx.scene.table_z)
    src = ctx.scene.obj("bottle")
    wrap = ctx.hands["R"].shape("wrap", radius=src.radius_at(0.05), obj=src, thumb="body")
    leaf = dd.Leaf(ctx, "cabinet")
    hx, hy = ctx.info["constants"]["objects"]["cabinet"]["joint"]["pivot_world"][:2]
    th = float(ctx.info["constants"]["objects"]["cabinet"]["params"]["thickness"])
    # with the palm centre at table + 12 cm the closed-door pose put the R thumb round the handle bar (bar z
    # table + 2..16 cm, 2.8 cm out from the face at radius 0.265): R_back then pulled the door open by the bar (thumb 15-44
    # N, door 0 -> 22-27 deg; k2 / k3h1 the same). At table + 26 cm the thumb ends >= 38 mm from the bar's axis, above its
    # top (offline check), the palm still 6 cm below the door's top edge; IK <= 1 mm along the arc
    RC, ZC, PRESS = E("LM_CR", "0.23"), tz + E("LM_CZ", "0.26"), E("LM_CP", "0.005")
    B0, B1, QB, P1, QP = 90.0, 20.0, 60.0, 45.0, 30.0
    flat = {n: (math.radians(5.0) if "flex" in n and "thumb" not in n else 0.0) for n in FH.hand_names(ctx.info, "R")}

    def pose(qd, off=0.0, rr=None):
        q = math.radians(qd)
        u = np.array([-math.cos(q), -math.sin(q), 0.0]); n = np.array([math.sin(q), -math.cos(q), 0.0])
        b = math.radians(B1 + (B0 - B1) * min(1.0, max(0.0, qd / QB)))
        f = math.cos(b) * np.array([0, 0, 1.0]) + math.sin(b) * (-u)            # finger direction (wrist -x)
        xw, zw = -f, n                                                            # palm (-z) toward the door (-n)
        yw = np.cross(zw, xw)
        R0 = np.column_stack([xw, yw, zw])
        pa = math.radians(P1 * (1.0 - min(1.0, max(0.0, qd / QP))))
        Rl = FH.rot_about(yw, pa) @ R0
        if float(Rl[:, 0] @ n) < 0:
            Rl = FH.rot_about(yw, -pa) @ R0
        K = np.array([-(0.055 + 0.075 * pa / math.radians(P1)), -0.01, -0.016])   # palm centre -> finger pads
        C = np.array([hx, hy, ZC]) + (RC if rr is None else rr) * u + (th - PRESS + off) * n
        return Pose(C - Rl @ K, Rl)

    def solve(c, poses):
        # trunk_mode "always". With kin.solve's default "auto" a knot the arm alone reached returned NO trunk keys
        # (and seeded the next knot without them), so JointPath filled them with the START trunk: the executed knots
        # alternated between the leaned and the upright trunk (official 54.69, offline: wrist 10-13 cm off the IK
        # solution at knots 10/15/19/22/24/26/28, the fingertips inside the door's free edge -> door pushed 82 -> 96 deg)
        tm = "always" if E("LM_TMODE", "1") else "auto"
        out = FH.chain(c, "R", poses, [flat] * len(poses), FH.keep_outs(c, "R"), trunk=True, trunk_mode=tm)
        return out

    def approach(c):
        """Dense Cartesian knots (every 3 cm) round the free edge: A in front of the work spot, B / C in front of
        the free edge (the wrist 0.27 m in front of it: the fingers, pointing at the hinge, reach 18 cm ahead), D right
        of the outer face, then onto it. Offline (start postures of two runs): IK <= 4 mm,
        forearm and fingertips clear of the door slab until the palm lands. The earlier 3 knots swept the thumb through the
        free edge (f1: door 82 -> 92 deg, then the palm passed on its inner side)."""
        from scipy.spatial.transform import Rotation as Rot, Slerp
        from hoigenbench.skills.reach import commanded
        q0 = math.degrees(float(leaf.q(c)))
        store["q0"] = q0
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.set_commanded(commanded(c, FH.arm_names(c.info, "R", trunk=True))); k.mj.mj_kinematics(k.m, k.d)
        W0 = k.wrist("R")
        Rf = pose(q0).R
        apv = int(E("LM_APV", "2"))
        if apv == 2:
            # the earlier vias (fingers toward the hinge already in the pass) and upright pass at y -0.42..-0.47
            # both run the forearm into the chest after the pour's lean (offline check on the run's
            # whole logged posture incl. L arm + root: IK 24-92 mm short at the vias, body keep-out). Now the hand passes
            # in front of the free edge 11-14 cm off it with the fingers UP and the palm toward -x (the forearm hangs in
            # front of the table edge), and turns the fingers toward the hinge only right of the outer face (x hinge+0.07):
            # offline IK 0 mm (trunk_mode always), forearm axis >= 93 mm and fingers >= 78 mm from the door slab along the
            # pass (postures of official, h1, i2, g1, j1)
            def R_fing(a):         # fingers a deg from up toward +y, palm toward -x (wrist -x = fingers, palm = -z)
                a = math.radians(a)
                f = np.array([0.0, math.sin(a), math.cos(a)]); zw = np.array([1.0, 0.0, 0.0])
                return np.column_stack([-f, np.cross(zw, -f), zw])
            kn = ((-0.25, -0.28, 0.21, 0.0), (-0.09, -0.41, 0.24, 0.0), (0.08, -0.39, 0.22, 0.0), (0.07, -0.30, 0.16, 45.0))
            via = [np.array([hx + dx, hy + dy, tz + dz]) for dx, dy, dz, _ in kn]
            pts = [np.asarray(W0.p, float)] + via + [np.asarray(pose(q0, off=0.05).p), np.asarray(pose(q0).p)]
            Rs = [np.asarray(W0.R, float)] + [R_fing(a) for *_, a in kn] + [np.asarray(Rf)] * 2
        elif apv == 1:
            # with the fingers already pointing at the hinge in the pass in front of the free edge (tips 18 cm
            # ahead of the wrist, planned 4 cm clear of the edge) the executed wrist ran 6-12 cm nearer the door than the
            # knots (trunk lean-back short by ~6 deg, arm lag at 0.6 m/s) and the hand hit the free edge (82 -> 97-104
            # deg). Now the hand passes UPRIGHT (fingers up, palm toward the door's side, forearm mid-prone: a person's
            # reach round an open door), 13 cm clear of the edge, and turns the fingers toward the hinge only beyond the
            # door's outer face (x 12 cm right of the hinge), where the turn sweeps nothing
            qr = math.radians(q0)
            nn = np.array([math.sin(qr), -math.cos(qr), 0.0]); xw = np.array([0.0, 0.0, -1.0])
            Rup = np.column_stack([xw, np.cross(nn, xw), nn])
            ay = E("LM_APY", "-0.47")
            via = [np.array([hx + dx, hy + dy, tz + dz]) for dx, dy, dz in
                   ((-0.30, ay + 0.05, 0.12), (-0.10, ay, 0.12), (0.12, ay, 0.11), (0.12, -0.28, 0.11))]
            pts = [np.asarray(W0.p, float)] + via + [np.asarray(pose(q0, off=0.05).p), np.asarray(pose(q0).p)]
            Rs = [np.asarray(W0.R, float), Rup, Rup, Rup] + [np.asarray(Rf)] * (len(pts) - 4)
        else:
            via = [np.array([hx + dx, hy + dy, tz + dz]) for dx, dy, dz in
                   ((-0.33, -0.36, 0.12), (-0.13, -0.52, 0.12), (0.12, -0.52, 0.11), (0.12, -0.28, 0.11))]
            pts = [np.asarray(W0.p, float)] + via + [np.asarray(pose(q0, off=0.05).p), np.asarray(pose(q0).p)]
            Rs = [np.asarray(W0.R, float)] + [np.asarray(Rf)] * (len(pts) - 1)
        poses = []
        for j in range(len(pts) - 1):
            n = max(1, int(math.ceil(float(np.linalg.norm(pts[j + 1] - pts[j])) / 0.03)))
            sl = Slerp([0, 1], Rot.from_matrix([Rs[j], Rs[j + 1]]))
            for i in range(1, n + 1):
                poses.append(Pose(pts[j] + (i / n) * (pts[j + 1] - pts[j]), sl(i / n).as_matrix()))
        out = solve(c, poses)
        c.mark(skill="door_close", event="plan_in", q0=round(q0, 1), n=len(out), ik_mm=[round(1e3 * so.pos_err_m) for _, so in out])
        return [q for q, _ in out]

    def arc(c):
        q0 = math.degrees(float(leaf.q(c)))
        qs = list(np.linspace(min(q0, store.get("q0", q0)), 0.0, 6)) + [-3.0]
        poses = [pose(qd) for qd in qs]
        out = solve(c, poses)
        c.mark(skill="door_close", event="plan_arc", q0=round(q0, 1), ik_mm=[round(1e3 * so.pos_err_m, 1) for _, so in out])
        return [q for q, _ in out]
    def back(c):             # a separate step after the press hold (d2: the back-off right after the arc let the
        from hoigenbench.skills.reach import commanded   # door bounce off the catch 1 -> 23 deg)
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.set_commanded(commanded(c, FH.arm_names(c.info, "R", trunk=True))); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist("R")
        # from y -0.15 the home path hooked the up-pointing fingertips under the table's front edge (14 N on
        # three tips from 90.5 s, R wrist stuck 6.9 cm off its start: no E11): back to LM_BKY, the tips ~10 cm clear
        # after the bottle return this single-knot IK settled adducted (R_shoulder_abd 2.4 deg vs ~40 in the
        # installed run): the upper arm pressed the chest at 69 N in R_back -> R_home2. The target now sits
        # LM_BKX 10 cm further along +x: dev a4 abd 21.7 deg, IK 0.1 mm, no R arm-chest contact > 5 N after 78 s (a2 7 cm:
        # 16 deg, 9 N; a5 5 cm: 3 deg; seeding the IK with abd 40 deg: -5 deg, IK 11-24 mm)
        out = solve(c, [Pose(np.array([float(W.p[0]) + E("LM_BKX", "0.10"), E("LM_BKY", "-0.24"), tz + 0.07]), W.R)])
        c.mark(skill="door_close", event="plan_back", ik_mm=[round(1e3 * so.pos_err_m, 1) for _, so in out],
               abd=[round(math.degrees(v), 1) for q, _ in out for n, v in q.items() if "shoulder_abd" in n])
        return [q for q, _ in out]
    store = {}
    cl = ("R_arm", "R_hand", "trunk")
    return [
        Step("R_release", Release("R", "bottle", wrap, back_off=0.03, up=0.05), lane="R", after=after),
        Step("R_close_in", FH.JointPath("R", approach, E("LM_CIT", "3.0"), claims=cl), lane="R", after="R_release",
             overlap_s=0.2),
        Step("R_close", FH.JointPath("R", arc, E("LM_CLT", "4.5"), claims=cl), lane="R", after="R_close_in", overlap_s=0.1),
        # d2 (T 3.2, press 8 mm): the palm flung the 1.4 kg door ahead of the hand, it hit the catch at ~60 deg/s and
        # bounced back to 23 deg: slower (LM_CLT 4.5), lighter press (LM_CP 5 mm), and the palm stays on it LM_PHT s
        Step("R_press", PT_hold_T("R", E("LM_PHT", "0.5")), lane="R", after="R_close"),
        Step("R_back", FH.JointPath("R", back, E("LM_BKT", "1.0"), claims=cl), lane="R", after="R_press"),
        Step("R_home2", FH.JointHome("R", T=2.0, trunk=True), lane="R", after="R_back", overlap_s=0.2),
    ], "R_home2"


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        stage = int(E("LM_STAGE", "6"))
        st, last = door_open(ctx)
        if stage >= 2:
            s2, last = cup_out(ctx, last)
            st += s2
        if stage >= 3:
            s3, last = bottle_out(ctx, last)
            st += s3
            if stage >= 4:
                s4, last = cap_off(ctx, last)
                st += s4
            if stage >= 5:
                s5, last = pour(ctx, "L_cap_place")
                st += s5
            if stage >= 6:
                st = [x for x in st if x.name != "R_p_still"]
                if E("LM_RET", "1"):
                    sr, last = bottle_return(ctx, last)
                    st += sr
                s6, last = door_close(ctx, last)
                st += s6
                lh = int(E("LM_LHLATE", "2"))   # e1/c7: L's home at 72-74 s, while the R pour leaned and turned the trunk, put
                for x in st:                    # the L forearm 20 mm into the hips (M4) and the L upper arm on the chair (C4)
                    if x.name == "L_home" and lh:   # 2 = after the pour's set-down (the trunk is upright again; the L
                        x.after = {1: "R_close", 2: "R_p_place"}[lh]   # hand no longer waits 8-10 s over the table)
            return Plan(*st)
        # reach.Home's path rose over the table edge through the door (66 -> 4 deg): a joint-space home from under it
        st.append(Step("R_home", FH.JointHome("R", trunk=True), lane="R", after=last))
        return Plan(*st)
