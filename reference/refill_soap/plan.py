"""refill_soap (ADL-036), 2026-11-22. Reference plan on the public skill library + _lib helpers.

Stages (RS_STAGE picks how far the plan goes while developing; the official run uses the default):
  A door + refill out: the right hand hooks the bar and rides the door open (liquid_medicine's door_open, copied DoorRide,
    the same cabinet at the same place), lets go downward under the door's overhang, sweeps the door wider from its inner
    side (liquid_medicine's up_left), wraps the refill in the cabinet (h RS_RH, az RS_RAZ: plan-time IK, arm-only
    1.6 mm at h 0.09 az -40; trunk lean allowed), lifts it 2 cm, carries it out of the opening along -y and sets it on the
    table at SPOT (feasibility.md's class-A set-down spot), lets go.
Reads only info / obs / ctx.kin. Every pose comes from info["constants"] / obs and IK (no arm joint constants).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import drawer_door as dd  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from door import DoorClose, DoorRide  # noqa: E402
import numpy as np  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.grasp import api as gapi  # noqa: E402
from hoigenbench.grasp.families import handle  # noqa: E402
from hoigenbench.grasp.protocol import SetFlag  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

E = lambda k, d: float(os.environ.get(k, d))
CAB, DISP, PUMP, REF, RCAP = "cabinet", "dispenser", "pump", "refill", "refill_cap"
DOOR_OPEN = math.radians(E("RS_DOOR", "60"))   # liquid_medicine: past ~70 deg the R arm runs out and the hook slips
SPOT = (E("RS_SPX", "0.04"), E("RS_SPY", "0.14"))   # the refill's set-down spot (feasibility.md: (0.0-0.04, 0.10-0.16) class A;
# plan-time IK: L wrap az -160..-180 0.5 mm, R wrap az -40..0 0.2 mm arm-only; the carry stalls at (0.04, 0.14) on the
# way to (0.03, 0.11), 41 mm short; the straight carry from the opening met the carcass corner, now a via)
OPEN_Y = E("RS_OPY", "0.02")   # the refill leaves the opening along -y to this y (front face 0.14, refill r 34 mm)


def _up():
    return np.eye(3)


def fin(name):
    """The step has ended (done, failed or skipped): a hold whose place step failed must still let the release run."""
    return lambda c: c.blackboard.get("steps", {}).get(name) not in (None, "pending", "active")


def let_go(side, obj, shape, T=1.4, up=0.03, back_dir=None, then=None):
    """Open the hand on a set-down object and withdraw, as ONE joint path from the COMMANDED posture (the library
    Release re-bases the arm on the measured, sagging wrist; the hand dropped 3 cm while opening and tipped the set-down
    refill over): knot 1 the wrist 5 mm up with the hand open (shape at a = -1, thumb 25 deg away), knot 2 back from the
    object's axis by its diameter + 2 cm and `up` higher."""
    def knots(c):
        from hoigenbench.skills.reach import commanded
        hn = FH.hand_names(c.info, side)
        arm = FH.arm_names(c.info, side)
        k = c.kin
        hnow = commanded(c, hn)
        k.sync(c.obs["mj_qpos"]); k.set_commanded(commanded(c, arm + hn)); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(side)
        ho = {**hnow, **{n: v for n, v in shape.at(-1.0).items() if n in hnow}}
        tf = f"{side}_thumb_cmc_flex"
        if tf in ho:
            ho[tf] -= math.radians(25.0)
        o = c.scene.obj(obj)
        d = np.asarray(W.p, float) - np.asarray(o.base, float)
        d[2] = 0.0
        if back_dir is not None:     # a fixed horizontal retreat (back-left from the refill = toward the dispenser)
            d = np.array([back_dir[0], back_dir[1], 0.0])
        d /= max(1e-6, float(np.linalg.norm(d)))
        r = float(np.max(o.profile[:, 1])) if len(getattr(o, "profile", [])) else 0.03
        # the left middle fingertip stayed on the dispenser through the let-go, the home and the next reach (it
        # dragged it 3 cm, then the reach toppled it): open with a small rise, ease off 1.5 cm, then away
        P1 = Pose(np.asarray(W.p) + [0, 0, 0.008], W.R)
        P2 = Pose(np.asarray(W.p) + d * 0.015 + [0, 0, 0.015], W.R)
        P3 = Pose(np.asarray(W.p) + d * (2 * r + 0.03) + [0, 0, max(up, 0.015)], W.R)
        if then is not None:
            # the hand goes on, in the same blended path, to the next grasp's approach start (then(c) -> [(Pose,
            # hand q)]); the retreat is shorter and higher (fingers up off the bottle, clear of its neighbour)
            P3 = np.asarray(W.p) + d * E("RS_SWD", "0.04") + [0, 0, E("RS_SWZ", "0.05")]
            # from beside the refill straight on to the dispenser's approach start, the open fingers (they
            # reach 13-17 cm ahead of the wrist) swept across the dispenser's neck and toppled it: first back toward the
            # body until the wrist is RS_SWBY behind the dispenser's axis (fingertips >= 8 cm in front of it)
            P3[1] = min(P3[1], float(c.scene.obj(DISP).base[1]) - E("RS_SWBY", "0.25"))
            P3 = Pose(P3, W.R)
            nxt = then(c)
            out = FH.chain(c, side, [P1, P2, P3] + [P for P, _ in nxt], [ho, ho, ho] + [h for _, h in nxt],
                           FH.keep_outs(c, side))
            c.mark(skill="switch", event="plan", ik_mm=[round(1e3 * so.pos_err_m, 1) for _, so in out])
            return [q for q, _ in out]
        out = FH.chain(c, side, [P1, P2, P3], [ho, ho, ho], FH.keep_outs(c, side))
        return [q for q, _ in out]
    return FH.JointPath(side, knots, T)


def park(side, xyz, T=1.2):
    """The free hand to a waiting pose (wrist at xyz, its orientation kept) out of the other hand's work."""
    def knots(c):
        from hoigenbench.skills.reach import commanded
        hn = FH.hand_names(c.info, side)
        arm = FH.arm_names(c.info, side)
        k = c.kin
        hnow = commanded(c, hn)
        k.sync(c.obs["mj_qpos"]); k.set_commanded(commanded(c, arm + hn)); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(side)
        out = FH.chain(c, side, [Pose(np.asarray(xyz(c) if callable(xyz) else xyz, float), W.R)], [hnow], FH.keep_outs(c, side))
        return [q for q, _ in out]
    return FH.JointPath(side, knots, T)


def fresh(cls):
    """cls (an arm-driver skill: Reach) that starts from the FK of the commanded joints. FH.JointPath / JointHome
    write joint targets without touching the arm driver's wrist_cmd (its last IK goal), so the next driver skill planned
    its path from that stale pose: in dev runs the left Reach after the let-go path started
    from the refill's set-down pose 11 cm away and swung the open hand back through the dispenser (10-20 N) in 0.2 s.
    The library's own skills clear it the same way (reach.py Release fresh_start, the settle's end)."""
    from hoigenbench.skills.reach import ArmDriver

    class K(cls):
        def start(self, ctx):
            ArmDriver.of(ctx, self.side).wrist_cmd = None
            super().start(ctx)
    K.__name__ = cls.__name__
    return K


def approach_start(side, obj, gh, gaz, back=None, up=None):
    """The wrist pose a wrap Reach's straight final approach starts from (the grasp pose backed off along its
    approach direction by the Reach's standoff + lead + `back`, `up` higher), with the hand at its maximum grip aperture
    (Jeannerod): the hand arrives turned and open, so the Reach is only the straight approach (from the
    lap / a via the reach turned the open hand while it moved and swept its fingers into the dispenser)."""
    def f(c):
        from hoigenbench.skills.reach import approach_dir, mga_a
        o = c.scene.obj(obj)
        wrap = c.hands[side].shape("wrap", radius=o.radius_at(gh), obj=o, thumb="body")
        G = wrap.wrist_for(o, region=(gh, gaz))
        d = approach_dir(wrap, G.R)
        b = 0.09 + (E("RS_SWB", "0.03") if back is None else back)
        u = (E("RS_SWU", "0.03") if up is None else up)
        hq = wrap.at(mga_a(c, side, wrap, 2 * o.radius_at(gh)))
        return [(Pose(np.asarray(G.p) - b * d + np.array([0.0, 0.0, u]), G.R), hq)]
    return f


def nudge(side, dxyz, T=0.6):
    """The free hand straight off by dxyz (m, world) from its commanded wrist, orientation and hand kept (fingers
    clear of what it just let go before a joint-space home)."""
    def knots(c):
        from hoigenbench.skills.reach import commanded
        hn, arm, k = FH.hand_names(c.info, side), FH.arm_names(c.info, side), c.kin
        hnow = commanded(c, hn)
        k.sync(c.obs["mj_qpos"]); k.set_commanded(commanded(c, arm + hn)); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(side)
        out = FH.chain(c, side, [Pose(np.asarray(W.p) + np.asarray(dxyz, float), W.R)], [hnow], FH.keep_outs(c, side))
        return [q for q, _ in out]
    return FH.JointPath(side, knots, T)


def door_open(ctx, after=None):
    """liquid_medicine door_open: R hooks the bar (handle family 'hook'), DoorRide to DOOR_OPEN, then one
    path backs the hand off the bar along the door's normal while it opens and drops below the table top under the
    door's overhang (the free edge overhangs the table's near edge)."""
    p = "door_"
    gs = handle.grasp_steps({}, CAB, "R", ctx, gapi.family_tune(handle, {"grasp": "hook"})).renamed(p)
    st = list(gs.steps)
    if after is not None:
        st[0].after = after
    ride = Step(f"{p}ride", DoorRide("R", CAB, DOOR_OPEN, T=E("RS_DT", "2.2"), lead_deg=8.0), lane="R",
                after=gs.grasped("R"))
    st.append(ride)
    st.append(Step(f"{p}flag", SetFlag(gapi.release_key(CAB, p)), lane="flags", after=ride.name))
    hq = {n: 0.0 for n in FH.hand_names(ctx.info, "R")}
    hq.update({"R_thumb_cmc_abd": 0.5, "R_thumb_cmc_flex": 0.2})
    leaf = dd.Leaf(ctx, CAB)
    out0 = np.array(ctx.info["constants"]["objects"][CAB]["handle"]["out_local"], float)

    def back(c):
        from hoigenbench.skills.reach import commanded
        arm = FH.arm_names(c.info, "R")
        k = c.kin
        hnow = commanded(c, list(hq))
        k.sync(c.obs["mj_qpos"]); k.set_commanded(commanded(c, arm + list(hq))); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist("R")
        n = leaf.dir(out0, 0.0, leaf.q(c))
        ko = FH.keep_outs(c, "R")
        b1, b2, zd = 0.03, 0.12, 0.68
        p3 = W.p + b2 * n
        p3 = np.array([p3[0], min(p3[1], -0.08), zd])
        p4 = np.array([0.28, -0.18, zd])
        out = FH.chain(c, "R", [Pose(W.p + b1 * n, W.R), Pose(W.p + b2 * n, W.R), Pose(p3, W.R), Pose(p4, W.R)],
                       [hnow, hq, hq, hq], ko)
        return [q for q, _ in out]
    st.append(Step(f"{p}back", FH.JointPath("R", back, 1.4), lane="R", after=f"{p}flag"))
    st.append(Step(f"{p}open", FH.HandTo("R", hq, 0.5), lane="R_hand", after=f"{p}back"))
    return st, f"{p}open"


def refill_out(ctx, after):
    """R: up from under the door's overhang, the open hand sweeps the door wider from its inner side (liquid_medicine
    up_left: at 66 deg the R forearm met the door's inner face in the cabinet reach), wrap the refill, lift 2 cm, out of
    the opening along -y, set it down at SPOT, let go."""
    from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.transport import Carry, Lift, Place
    from hoigenbench.skills.executor import Skip
    src = ctx.scene.obj(REF)
    tz = float(ctx.scene.table_z)
    rh, raz = E("RS_RH", "0.09"), E("RS_RAZ", "-40")
    wrap = ctx.hands["R"].shape("wrap", radius=src.radius_at(rh), obj=src, thumb="body")
    leaf = dd.Leaf(ctx, CAB)
    piv = ctx.info["constants"]["objects"][CAB]["joint"]["pivot_world"]
    via = (E("RS_VX", "0.22"), E("RS_VY", "-0.05"), tz + E("RS_VZ", "0.12"))

    def up_left(c):
        from hoigenbench.skills.reach import commanded
        hq = commanded(c, FH.hand_names(c.info, "R"))
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist("R")
        pts = [np.array([0.22, -0.21, tz - 0.04]), np.array([0.22, -0.20, tz + 0.06])]
        if E("RS_WIDEN", "0"):   # the refill comes out past the door at 65 deg without the sweep; a door at ~65 deg is
            # where the hook can take the bar again to close it (liquid_medicine: past ~70 deg the R arm runs out)
            hz, r = tz + 0.12, 0.21
            q0 = math.degrees(float(leaf.q(c)))
            hx, hy = piv[:2]
            pts.append(np.array([hx - r * math.cos(math.radians(q0 - 18)), hy - r * math.sin(math.radians(q0 - 18)), hz]))
            for a in np.linspace(q0 - 8.0, E("RS_WEND", "100"), 4):
                pts.append(np.array([hx - r * math.cos(math.radians(a)), hy - r * math.sin(math.radians(a)), hz]))
        pts.append(np.array(via))
        out = FH.chain(c, "R", [Pose(pp, W.R) for pp in pts], [hq] * len(pts), FH.keep_outs(c, "R"))
        c.mark(skill="up_left", event="plan", ik_mm=[round(1e3 * so.pos_err_m, 1) for _, so in out])
        return [q for q, _ in out]

    def rb(c):
        return np.asarray(c.scene.obj(REF).base, float)
    return [
        Step("R_up_left", FH.JointPath("R", up_left, E("RS_ULT", "2.6")), lane="R", after=after),
        Step("R_ref_reach", Reach("R", goal=lambda c: wrap.wrist_for(c.scene.obj(REF), region=(rh, raz)), shape=wrap,
                                  size=2 * src.radius_at(rh), obj=REF, T=E("RS_RRT", "1.6"), trunk=True,
                                  approach_v_max=0.12, thumb_open_deg=20, blend=0.0),
             lane="R", after="R_up_left", overlap_s=0.2),
        Step("R_ref_grasp", WrapGrasp("R", REF, wrap), lane="R", after="R_ref_reach", overlap_s=0.15),
        Step("R_ref_hold", Hold("R", REF, wrap, mass_kg=0.25, lose_s=1e6), lane="R_hand", after="R_ref_grasp",
             until=fin("R_ref_place")),
        Step("R_ref_lift", Lift("R", REF, dz=0.02, T=0.5, trunk=True), lane="R", after="R_ref_grasp"),
        Step("R_ref_out", Carry("R", REF, goal=lambda c: Pose(np.array([rb(c)[0], OPEN_Y, tz + 0.03]), _up()),
                                T=1.0, free_yaw=True, trunk=True), lane="R", after="R_ref_lift"),
        # the straight carry to the spot met the carcass's front-left corner (fingers behind the refill) and the trunk-led
        # carry swung the free left hand 28 cm right: a via in front of the carcass, arm only, the yaw kept
        Step("R_ref_via", Carry("R", REF, goal=lambda c: Pose(np.array([E("RS_SVX", "0.11"), 0.03, tz + 0.06]), _up()),
                                T=E("RS_SVT", "1.0"), trunk=False), lane="R", after="R_ref_out", overlap_s=0.2),
        # at tz + 0.03 the arm-only carry sagged 2-3 cm and the refill's rim dragged on the table (set 31 mm short)
        Step("R_ref_set", Carry("R", REF, goal=lambda c: Pose(np.array([SPOT[0], SPOT[1], tz + 0.05]), _up()),
                                T=E("RS_SETT", "1.3"), trunk=False), lane="R", after="R_ref_via", overlap_s=0.2,
             on_fail=Skip()),
        # with overlap the Place started 0.2 s before the set carry arrived (refill at 0.15 of 0.04) and pushed it into
        # the carcass's front-left corner: the place starts only once the carry has arrived
        Step("R_ref_place", Place("R", REF, spot_xy=SPOT), lane="R", after="R_ref_set"),
        Step("R_ref_release", let_go("R", REF, wrap), lane="R", after="R_ref_place"),
        # parked where it let go, the right hand was in the way of the presented dispenser (it fell at the cap reach);
        # from a parked pose beside it every cap reach stopped 15-24 mm short (7 tries): home first (trunk upright, as
        # in drink_water, whose cap reach starts from the lap)
        Step("R_home1", FH.JointHome("R", T=1.6, trunk=True), lane="R", after="R_ref_release", overlap_s=0.1),
    ], "R_home1"


# ---- B / C: the closures off (drink_water's unscrew: the left hand presents the bottle tilted 50 deg toward the right
# forearm, the right tripod turns the closure in strokes). Values = drink_water's official tune (bottle_pour.tune(): pose
# 'tilted50', twist_kw TWIST_KW_C06N + edge margin 20, pinch_kw PINCH_KW_C06N, lid_grip, lid_place_kw, lid_release_kw)
TRIPOD_H = 0.008                 # drink_water: pad height on the 16 mm closure (the three tips balanced at 8 mm)
PINCH_KW = dict(F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0, seek_through_N=2.0, timeout_s=5.0, center=True)
TWIST_KW = dict(n_strokes=4, comply=True, stiff_comply=0.6, load_T=0.35, approach=0.015, return_T=0.6,
                regrip_seek_mm_s=50, regrip_feel_lost=True, regrip_open_a=-0.3, back_guard=True, regrip_seek_through_N=2.0,
                center_tripod=True, lift_freeze=True, edge_margin_end_deg=1.0, lift_off_m=0.025, lift_T=0.5,
                edge_margin_deg=20.0)
LID_GRIP = dict(grip_mode="depth", F_floor_N=1.0, grip_kw={"stiff_hand": 0.5, "stiff_ramp": True}, arm_rate_deg_s=150,
                ik_kw={"restarts": False})
LID_PLACE_KW = dict(touch_h=0.04, touch_v=0.04, touch_press_m=0.003, place_tol_m=0.04, ik_rescue_mm=30)
LID_RELEASE_KW = dict(soft=True, unpress=True, ik_kw={"restarts": False})
L_HOLD_KW = {"thumb_alpha": 0.3, "pull_in": {"mcp": -0.2, "curl": 0.35, "cmc": 0.3}, "brace_alpha": 0.6}
L_REACH_KW = dict(upper_margin=0.01, approach_v_max=0.15, approach_up=0.015, thumb_open_deg=30.0)
PRESENT_DX, PRESENT_Y, PRESENT_Z = -0.03, 0.472, 0.06   # drink_water tilted50: base from the t = 0 shoulder midpoint / table
PRESENT_TILT, PRESENT_DIR = 50.0, -45.0                  # deg: axis tilted 50 deg toward world az -45 (the right forearm)
HC_REF = 0.184                   # m: drink_water's (= the refill's) seated closure height: the dispenser is presented with
                                 # its closure where the refill's is (base moved up its tilted axis by 0.184 - its h_seat)
# per bottle: L wrap height / azimuth (plan-time IK with the trunk: dispenser h 0.055 az -170 1.4 mm; refill at
# SPOT az -160 2.1 mm; drink_water's -140 is 54-62 mm short here, the bottles stand further right), spot back, cap spot
# gripped at h 0.055 the left hand sits 6 cm below the pump (13 cm below the refill's cap at the same
# presentation): the right fingers' regrip hit it (170 N); h 0.045: the pump came off; 0.04: failed again
GRIP = {DISP: (E("RS_DH", "0.045"), E("RS_DAZ", "180")), REF: (0.055, E("RS_LAZ", "-162"))}   # refill az -162
                                 # (0.5 mm; -175: thumb_cmc_abd 5 deg from its range end, the R pinch then failed)   # arm-only (the right hand homes with
                                 # the trunk meanwhile): dispenser az 180 4.5 mm, refill az -170..-180 0.6 mm
BACK_DX = {DISP: 0.0, REF: 0.0}
HOLD_RATIO = {DISP: E("RS_DRAT", "3.0"), REF: 2.0}   # at 2.0 the dispenser swung 15-20 deg in the
                                 # left grip at the first pump stroke (in-hand slip 64 mm/s); 3.0 with the grip at h 0.045 held   # 4.0: slid more, dropped; 6.0: slid 2 cm, 45 s unscrew   # the left hold's grip-to-load ratio (drink_water's Hold default 2.0)
DISP_BACK = (E("RS_DBX", "-0.15"), E("RS_DBY", "0.07"))   # the open dispenser's place for the pour (back on its start
                                 # spot (-0.06, 0.20) the left arm's carry / place stalled 35-86 mm short; here
                                 # the wrap is 0.1 mm arm-only, the pour over it is IK-clean; clear of the
                                 # refill's presentation base (-0.03, 0.09) by 12 cm; the dispenser slides 2-3 cm
                                 # through the left grip when presented, the hand then sticks out under its base and
                                 # meets the table at (-0.13, 0.16): 7 cm from the near edge the wrist (10 cm in front of
                                 # the bottle) is over the edge, so the hand may hang below the table top)
POUR_HOLD = (E("RS_HX", "-0.05"), E("RS_HY", "0.10"), E("RS_HZ", "0.04"))   # at (-0.08, 0.12) the right arm's
                                 # carry stopped 54 mm short and the refill's mouth poured 7 cm behind the dispenser's
                                 # (443 in, 300 spilled): 3 cm nearer the right hand and 2 cm nearer the body   # the open dispenser's base, held by the
                                 # left hand (upright) through the pour: L wrap az 180 0.2 mm arm-only (wrist
                                 # (-0.10, 0.02, 0.83)); the pour over it: 0 mm at 70-150 deg, az -40 / -20; 6 cm
                                 # clear of the refill at SPOT
POUR_WAIT = (E("RS_WX", "-0.14"), E("RS_WY", "0.09"))   # where the left hand holds the open dispenser while the
                                 # right hand takes the refill at SPOT (18 cm left of it)
CAP_SPOT = {PUMP: (E("RS_PSX", "0.14"), E("RS_PSY", "0.09")), RCAP: (E("RS_CSX", "0.21"), E("RS_CSY", "0.08"))}   # at y 0.04 (4 cm from the table edge) the dropped cap rolled off onto the floor


def _link(ctx, name):
    import mujoco
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
    return np.asarray(k.d.xpos[mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_BODY, name)], float).copy()


def _tilt_frame(tilt_deg, dir_deg):
    from hoigenbench.agents.adl.plans.bottle_pour import _up_frame
    return _up_frame(tilt_deg, toward=(math.cos(math.radians(dir_deg)), math.sin(math.radians(dir_deg)), 0.0))


def _axis_frame(axis):
    a = np.asarray(axis, float) / max(np.linalg.norm(axis), 1e-9)
    t = math.degrees(math.acos(max(-1.0, min(1.0, float(a[2])))))
    return _tilt_frame(t, math.degrees(math.atan2(a[1], a[0]))) if t > 1e-3 else np.eye(3)


def present_pose(ctx, bot, cap):
    shL, shR = _link(ctx, "LeftArm"), _link(ctx, "RightArm")
    ch = 0.5 * (shL + shR)
    R = _tilt_frame(PRESENT_TILT, PRESENT_DIR)
    p = np.array([ch[0] + PRESENT_DX, max(-0.05, ch[1] + PRESENT_Y), float(ctx.scene.table_z) + PRESENT_Z])
    hc = float(ctx.info["constants"]["objects"][cap]["h_seat"])
    return Pose(p + R[:, 2] * (HC_REF - hc), R)


def unscrew(ctx, bot, cap, pfx, after_L, after_R, back_xy, keep=None, via=True, home=True, l_when=None,
            release_then=None):
    """L: wrap bot, lift, present (drink_water tilted50) until the closure is off, set bot back at back_xy, let go.
    R: tripod on the closure once the bottle is presented and still, strokes CCW until the thread frees (retries =
    drink_water's), lift it off along the bottle's axis, over its table spot, down, settle, let go."""
    from hoigenbench.skills import events as EV
    from hoigenbench.skills.executor import Retry, Skip
    from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
    from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease, TripodPinch
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.transport import Carry, Lift, Place, Present
    from hoigenbench.skills.twist import TwistStrokes
    o, lid = ctx.scene.obj(bot), ctx.scene.obj(cap)
    gh, gaz = GRIP[bot]
    wrap = ctx.hands["L"].shape("wrap", radius=o.radius_at(gh), obj=o, thumb="body")
    tri = ctx.hands["R"].shape("tripod", radius=lid.radius_at(TRIPOD_H), h=TRIPOD_H, axis_tilt_deg=45.0)
    pres = present_pose(ctx, bot, cap)
    spot = CAP_SPOT[cap]
    tz = float(ctx.scene.table_z)
    lid_axis = lambda c: (c.scene.obj(cap).base, c.scene.obj(cap).axis)
    free = lambda c: not bool((c.obs.get("extra") or {}).get(f"{cap}_thread_engaged", True))
    off = lambda c: c.blackboard.get("steps", {}).get(f"{pfx}R_lid_off") == "done"

    def near(c):
        b = c.scene.obj(bot)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(b.axis @ pres.R[:, 2])))))
        return float(np.linalg.norm(np.asarray(b.base) - pres.p)) <= 0.12 and ang <= 20.0

    def clear(c):            # the freed closure 5 cm up the bottle's live axis from its neck top
        b = c.scene.obj(bot)
        ax = np.asarray(b.axis, float)
        return Pose(np.asarray(b.base, float) + ax * (b.height + 0.05), _axis_frame(ax))

    def over(c):             # over its spot, upright, at least 12 cm over the table (drink_water lid_over_spot)
        z = max(float(c.scene.obj(cap).base[2]), tz + 0.12)
        return Pose(np.array([spot[0], spot[1], z]), np.eye(3))
    L, R = pfx + "L_", pfx + "R_"
    st = []
    if via and E("RS_LVIA", "1"):
        # from the lap the reach to the refill (wrist goal 4 cm past the table's near edge, 4 cm over the top)
        # swept the hand under the table edge (wrist stuck at (-0.04, 0.02, 0.67), the grasp closed on air twice; the earlier
        # blocker): first up over the edge, the reach blends on from there
        # (the same from JointHome's lap pose to the dispenser, wrist stuck at (-0.10, -0.08, 0.63); the via 2-3 cm
        # left of the grasp's wrist goal, 7 cm in front of the edge, 10 cm over the top)
        vx, vy, vz = ((E("RS_LVX", "-0.07"), E("RS_LVY", "-0.07"), E("RS_LVZ", "0.10")) if bot == REF else
                      (E("RS_LVXD", "-0.13"), E("RS_LVYD", "-0.05"), E("RS_LVZD", "0.12")))
        st.append(Step(L + "via", park("L", (vx, vy, tz + vz),
                                       T=E("RS_LVT", "0.9")), lane="L", after=after_L, when=l_when))
        l_when = None
        after_L = L + "via"
    st += [
        Step(L + "reach", fresh(Reach)("L", goal=lambda c: wrap.wrist_for(c.scene.obj(bot), region=(gh, gaz)), shape=wrap,
                                size=2 * o.radius_at(gh), trunk=bool(E("RS_LTR", "0")), obj=bot, **L_REACH_KW), lane="L", after=after_L,
             overlap_s=0.2 if after_L == L + "via" else 0.0, on_fail=Retry(L + "reach", max=1), when=l_when),
        # on the refill (r 34 mm, light, smooth) the palm seek pushed it 3-4 cm across the table and the wrap
        # closed with the fingertips only (palm False; it slipped out at the cap strokes / the presentation):
        # the library's opt-in push_stop_mm ends the seek once the bottle itself moves
        Step(L + "grasp", WrapGrasp("L", bot, wrap, grip=0.5, push_stop_mm=(E("RS_PUSH", "4") if bot == REF else None)),
             lane="L", after=L + "reach", overlap_s=0.15,
             on_fail=Retry(L + "reach", max=1)),
        # the light, smooth-walled dispenser slid 3 cm through the left grip (ratio 2.3) while Present tilted it 7 -> 38
        # deg in 0.6 s; then the hand stuck out under its base and met the table at the set-down (gripping 1 cm higher
        # put the left fingers in the way of the right tripod): a firmer grip (ratio HOLD_RATIO) and a slower presentation
        Step(L + "hold", Hold("L", bot, wrap, mass_kg=o.mass, lose_s=1e6, ratio=HOLD_RATIO[bot], **L_HOLD_KW), lane="L_hand", after=L + "grasp",
             until=fin(L + "place") if keep is None else keep[0], guard_trunk=True),
        Step(L + "lift", Lift("L", bot, dz=0.06, T=0.8, lifted_frac=0.7, stiff_arm=1.1), lane="L", after=L + "grasp"),
        Step(L + "present", Present("L", bot, goal=lambda c: pres, T=(E("RS_PRT", "0") or None), hold_T=None, stiff_arm=1.3, free_yaw=True), lane="L",
             after=L + "lift", overlap_s=0.4, until=off, guard_trunk=True),
    ]
    if keep is None:
        st += [
        # the straight set-down from the presentation swept the dispenser into the refill standing at SPOT (toppled):
        # upright first, 8 cm in front of its spot, then down
        # 8 cm in front of the spot was out of the arm's comfort (carry yaw 'not ok', 86 mm short): over the spot, 3 cm
        # further left (the hand is on the bottle's near side, away from the refill), 9 cm up
        Step(L + "back", Carry("L", bot, goal=lambda c: Pose(np.array([back_xy[0] + BACK_DX[bot], back_xy[1], tz + 0.09]), np.eye(3)),
                               T=1.4, free_yaw=True), lane="L", after=L + "present", on_fail=Skip()),
        # gripped at h 0.055 the left hand and forearm met the table (72 N) with the dispenser 2.5 cm up: grip 1 cm higher
        Step(L + "place", Place("L", bot, spot_xy=back_xy, free_yaw=True, T=1.0, upright=bool(E("RS_UPR", "1")),
                                timeout_s=E("RS_LPTO", "3.0")), lane="L", after=L + "back",
             on_fail=Skip()),
        Step(L + "release", let_go("L", bot, wrap, **({"then": release_then, "T": E("RS_SWT", "2.2")} if release_then
                                                       else {} if home else {"back_dir": (0.0, -1.0), "up": 0.05})),
             lane="L", after=L + "place"),
        # let go beside the set-down dispenser at the table's near edge, the next reach (to the refill) never left
        # the edge (no motion, grasp closed on air): the left arm homes first
        ]
        if home and release_then is None:
            st.append(Step(L + "home", FH.JointHome("L", T=1.4), lane="L", after=L + "relax", overlap_s=0.1))
            # the open hand homed to the lap had its fingers under the table top (they caught its underside on the
            # way up): the hand relaxes to its start shape while the arm homes (a working dispenser reach started
            # from the start pose)
            names = list(ctx.info["actuator_names"])
            init = np.asarray(ctx.info["init_targets"], float)
            hq0 = {n: float(init[names.index(n)]) for n in FH.hand_names(ctx.info, "L") if n in names}
            st.append(Step(L + "relax", FH.HandTo("L", hq0, 0.6), lane="L_hand", after=L + "release"))   # (JointHome claims the hand)
        endL = L + ("home" if home and release_then is None else "release")
    else:
        # the open dispenser is not set down before the pour (it slides 2-3 cm through the left wrap
        # while presented, the set-down then meets the table with the hand and the let-go dragged it): the left hand
        # turns it upright and holds it, base POUR_HOLD over the table, until `keep` (the pour is over)
        # the right hand's reach to the refill at SPOT stopped 2 cm right of its goal beside the held
        # dispenser (5 cm away) and tipped the refill over: the left hand first holds the dispenser upright at
        # POUR_WAIT (further left), and brings it to POUR_HOLD once the right hand has lifted the refill (keep[2])
        st.append(Step(L + "pourwait", Present("L", bot, goal=lambda c: Pose(np.array([POUR_WAIT[0], POUR_WAIT[1],
                                                                                         tz + POUR_HOLD[2]]), np.eye(3)),
                                               T=E("RS_PHT", "1.4"), stiff_arm=1.3, free_yaw=True), lane="L",
                       after=L + "present", until=keep[2], guard_trunk=True))
        st.append(Step(L + "pourhold", Present("L", bot, goal=lambda c: Pose(np.array([POUR_HOLD[0], POUR_HOLD[1],
                                                                                         tz + POUR_HOLD[2]]), np.eye(3)),
                                               T=E("RS_PHT2", "1.2"), stiff_arm=1.3, free_yaw=True), lane="L",
                       after=L + "pourwait", until=keep[1], guard_trunk=True))
        endL = L + "pourhold"
    st += [
        Step(R + "reach", (fresh(Reach) if E("RS_FRESHR", "1") else Reach)("R", goal=lambda c: tri.wrist_for(c.scene.obj(cap), region=(TRIPOD_H, None)), shape=tri,
                                size=2 * lid.radius_at(TRIPOD_H), obj=cap, other_arm_clear=0.005, stiff_arrive=1.0,
                                tilt_fail_deg=80.0), lane="R", after=after_R,
             on_fail=Retry(R + "reach", max=6),
             when=EV.all_of(lambda c: c.blackboard.get("steps", {}).get(L + "present") == "active", near,
                            EV.held_for(EV.stationary(bot, v=0.03, w=0.3), 0.5))),
        Step(R + "pinch", TripodPinch("R", cap, tri, **PINCH_KW), lane="R", after=R + "reach",
             on_fail=Retry(R + "reach", max=6)),
        Step(R + "unscrew", TwistStrokes("R", cap, lid_axis, tri, direction=+1, mate=bot, trunk=False, **TWIST_KW),
             lane="R", after=R + "pinch", until=EV.held_for(free, 1.5), on_fail=Retry(R + "reach", max=20)),
        Step(R + "lid_off", PinchCarry("R", cap, goal=clear, T=0.6, **LID_GRIP), lane="R", after=R + "unscrew",
             on_fail=Retry(R + "reach", max=6)),
        Step(R + "lid_over", PinchCarry("R", cap, goal=over, T=1.0, **LID_GRIP), lane="R", after=R + "lid_off",
             on_fail=Skip()),
        Step(R + "lid_place", PinchCarry("R", cap, goal=lambda c: Pose(np.array([spot[0], spot[1], tz + 0.002]), np.eye(3)),
                                         T=1.0, lower_to_contact=True, **{**LID_GRIP, **LID_PLACE_KW}), lane="R",
             after=R + "lid_over", on_fail=Skip()),
        Step(R + "lid_settle", PinchHold("R", cap, tri, grip_mode="depth"), lane="R", after=R + "lid_place",
             until=EV.held_for(EV.stationary(cap, v=0.004, w=0.05), 0.25), timeout_s=1.2, on_fail=Skip()),
        Step(R + "lid_release", PinchRelease("R", cap, tri, **LID_RELEASE_KW), lane="R", after=R + "lid_settle",
             on_fail=Skip()),
    ]
    return st, endL, R + "lid_release"


# ---- D: the pour. The right hand wraps the open refill at SPOT (az RS_PAZ: wrist in front of the bottle, hand_dir ~-84
# deg; plan time: the pour pose is IK-clean arm-only for az -40..20 at 90-150 deg of tilt), lifts it, carries it to a
# pre-tilt with its mouth over the dispenser's, tilts it about its mouth (top toward -x: about world -y) until N_STOP
# particles are in the dispenser or falling into it, tilts back, sets it down at SPOT. The left hand wraps the
# dispenser (its unscrew grasp) and keeps it on the table (HoldOnSupport) through the pour.
PAZ, PH = E("RS_PAZ", "-40"), E("RS_PH", "0.09")   # -40 = stage A's cabinet grasp, kept into the cabinet (E)
PRE_TILT, PRE_UP = E("RS_PRET", "70"), E("RS_PREUP", "0.02")   # the carry ends tilted PRE_TILT, the mouth PRE_UP above
POUR_TILT, POUR_MAX = E("RS_PTILT", "110"), E("RS_PMAX", "155")   # feasibility rig: the flow starts past ~95-100 deg;
                                 # 100 -> 150 deg over 6 s emptied 795 of 800
MOUTH_DX, MOUTH_DZ = E("RS_MDX", "0.008"), E("RS_MDZ", "0.006")   # rig: the refill's mouth 5 mm above the dispenser's,
                                 # 8 mm toward the refill: 96 % in; 15 mm above, centred: 43 %
AIM_MAX = E("RS_AIMMAX", "0.07")  # the aim step's largest shift (the bottle hangs in the hand, the dispenser is hand-held)
N_STOP = E("RS_NSTOP", "560")    # in + falling when the tilt-back starts (75 % = 573 of the 764 that fill it; the stream
                                 # runs on during the tilt-back)


def _no_ko(cls, names=(DISP, PUMP)):
    """cls (Carry / TiltPour) whose arm keep-outs leave out the dispenser (liquid_medicine _cup_ok: the target's
    keep-out capsule covers where the wrap's fingers sit, under the bottle 5 cm from the mouth, when the mouth is 2 cm
    over the target's: the per-tick IK fled it and the hand flung the cup). A real touch still shows in the contacts."""
    from hoigenbench.skills.reach import ArmDriver

    class K(cls):
        def start(self, ctx):
            super().start(ctx)
            drv = ArmDriver.of(ctx, self.side)
            drv.keep_out = [k for k in (drv.keep_out or []) if getattr(k, "name", None) not in names]
    K.__name__ = cls.__name__
    return K


def _measured_pivot(cls):
    """From liquid_medicine: TiltPour whose pivot is the bottle mouth where it MEASURES now, in the commanded object
    frame (the bottle hangs in the hand a few deg off its command: the arc about the commanded mouth aims the real mouth
    at the wrong spot)."""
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


def _track_mouth(cls, goal_fn):
    """TiltPour whose outlet servo follows goal_fn(ctx) (the hand-held dispenser's live mouth + the pour offset)
    instead of the spot planned at its start: the person watches both mouths."""
    class K(cls):
        def _servo(self, ctx, drv):
            self.piv_goal = np.asarray(goal_fn(ctx), float)
            super()._servo(ctx, drv)
    K.__name__ = cls.__name__
    return K


def pour(ctx, after_L, after_R):
    from _lib import pour as PL
    from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.transport import Carry, HoldOnSupport, Lift, Place
    from hoigenbench.skills.executor import Skip
    from hoigenbench.skills import events as EV
    tz = float(ctx.scene.table_z)
    src, dsp = ctx.scene.obj(REF), ctx.scene.obj(DISP)
    mz = float(ctx.info["constants"]["objects"][REF]["mouth_z"])
    dmz = float(ctx.info["constants"]["objects"][DISP]["mouth_z"])
    wrapR = ctx.hands["R"].shape("wrap", radius=src.radius_at(PH), obj=src, thumb="body")
    gh, gaz = GRIP[DISP]
    wrapL = ctx.hands["L"].shape("wrap", radius=dsp.radius_at(gh), obj=dsp, thumb="body")
    store = {}
    stp = lambda c, n: c.blackboard.get("steps", {}).get(n)

    def mouth_goal(c):
        d = np.asarray(c.scene.obj(DISP).base, float)
        return d + np.array([MOUTH_DX, 0.0, dmz + MOUTH_DZ])

    def live_mouth(c):        # where the refill's mouth belongs: by the held dispenser's mouth as it measures now
        b, Rb = PL.obj_frame(c, DISP)
        return b + Rb @ np.array([0.0, 0.0, dmz]) + np.array([MOUTH_DX, 0.0, MOUTH_DZ])

    def pre_goal(c):          # frozen at its first call (liquid_medicine: a goal re-planned from the moving bottle spun it)
        if "pre" not in store:
            _, Rb = PL.obj_frame(c, REF)
            Ry = PL.rot_about([0.0, -1.0, 0.0], math.radians(PRE_TILT))
            R = Ry @ PL.level_yaw(Rb)
            store["R_up"] = PL.level_yaw(Rb)
            # the carry runs while the left hand brings the dispenser to POUR_HOLD, so its goal is the nominal
            # mouth there (constants); the aim step then reads the live mouths
            m = np.array([POUR_HOLD[0] + MOUTH_DX, POUR_HOLD[1], tz + POUR_HOLD[2] + dmz + MOUTH_DZ + PRE_UP])
            store["pre"] = Pose(m - R @ np.array([0.0, 0.0, mz]), R)
        return store["pre"]

    def stop(c):
        a, b_ = PL.landed_or_falling(c, REF, DISP, reach_m=E("RS_REACH", "0.035"))   # liquid_medicine: the library
        # reach 0.12 counted splashed particles 4-12 cm off the axis as falling toward it
        if a + b_ >= N_STOP and "stop_t" not in store:
            store["stop_t"] = c.t
            c.mark(skill="pour_stop", event="stop", n_in=a, n_fall=b_)
        return a + b_ >= N_STOP

    def back_goal(c):
        return Pose(np.array([SPOT[0], SPOT[1], tz + 0.03]), store.get("R_up", np.eye(3)))

    def aim_goal(c):          # liquid_medicine: the pre-pour goal shifted by the measured mouth's miss (the bottle
        if "aim" in store:    # hangs in the hand), at most 4 cm
            return store["aim"]
        b, Rb = PL.obj_frame(c, REF)
        P = store["pre"]
        d = live_mouth(c) + np.array([0.0, 0.0, PRE_UP]) - (b + Rb @ np.array([0.0, 0.0, mz]))
        n = float(np.linalg.norm(d))
        if n > AIM_MAX:
            d *= AIM_MAX / n
        store["aim"] = Pose(np.asarray(P.p, float) + d, P.R)
        c.mark(skill="pour_aim", event="plan", d_mm=[round(1e3 * float(v), 1) for v in d])
        return store["aim"]
    aim = E("RS_AIM", "1") > 0
    PTR = E("RS_PTR", "1") > 0     # the pour carry / tilt lean the trunk (liquid_medicine's pour, trunk=True)
    st = [
        # straight from the pump's let-go the reach swept the fingers (they point at the refill from there)
        # into the refill and toppled it: up off the pump, home (arm only), then the reach from the lap (as C / B)
        Step("D_R_up", nudge("R", (0.0, -0.03, 0.05), 0.6), lane="R", after=after_R),
        Step("D_R_home", FH.JointHome("R", T=1.4, trunk=False), lane="R", after="D_R_up", overlap_s=0.1),
        Step("D_R_reach", fresh(Reach)("R", goal=lambda c: wrapR.wrist_for(c.scene.obj(REF), region=(PH, PAZ)), shape=wrapR,
                                size=2 * src.radius_at(PH), obj=REF, T=1.4, approach_v_max=0.12, thumb_open_deg=20),
             lane="R", after="D_R_home"),
        # the palm seek tipped the light open refill over (pushed at h 0.09): push_stop_mm as the left wrap (C)
        Step("D_R_grasp", WrapGrasp("R", REF, wrapR, push_stop_mm=E("RS_RPUSH", "4")), lane="R", after="D_R_reach",
             overlap_s=0.15),
        Step("D_R_hold", Hold("R", REF, wrapR, mass_kg=0.25, lose_s=1e6), lane="R_hand", after="D_R_grasp",
             until=lambda c: c.blackboard.get("refill_home", False)),
        Step("D_R_lift", Lift("R", REF, dz=0.05, T=0.7), lane="R", after="D_R_grasp"),
        # the pre-pour pose is frozen at the carry's first tick from the dispenser's live mouth: the carry waits
        # until the left hand holds the dispenser at POUR_HOLD
        Step("D_R_carry", _no_ko(Carry)("R", REF, goal=pre_goal, T=E("RS_PCT", "2.0"), free_yaw=False, trunk=PTR,
                                        tol_deg=E("RS_CTOL", "90")), lane="R",
             after="D_R_lift", overlap_s=0.2, on_fail=Skip()),
    ]
    if aim:
        st.append(Step("D_R_aim", _no_ko(Carry)("R", REF, goal=aim_goal, T=0.7, free_yaw=False, tol_deg=E("RS_CTOL", "90"),
                                                trunk=PTR),
                       lane="R", after="D_R_carry", on_fail=Skip(),
                       when=EV.all_of(lambda c: stp(c, "P_L_pourhold") == "active",
                                      EV.held_for(EV.stationary(DISP, v=0.03, w=0.3), 0.3))))
    st += [
        Step("D_R_pour", _track_mouth(_measured_pivot(_no_ko(PL.TiltPour)), live_mouth)("R", REF, np.array([0.0, 0.0, mz]), lambda c: np.array([0.0, -1.0, 0.0]), POUR_TILT,
                                     stop, lower_m=PRE_UP, raise_m=0.04, tilt_max_deg=POUR_MAX,
                                     # upright about the mouth, the refill's shoulder would sweep through the
                                     # dispenser's neck: back to 45 deg only, the carry to the cabinet turns it upright
                                     # while it moves right, away from the dispenser
                                     back_upright_deg=E("RS_BACKUP", "45"),
                                     rate_deg_s=E("RS_PRATE", "20"), back_rate_deg_s=45.0, creep_deg_s=E("RS_CREEP", "6"),
                                     flow_min=E("RS_FLOWMIN", "60"), hold_max_s=E("RS_HMAX", "12"), timeout_s=25.0,
                                     # 1-deg creep steps took the tilt 101 -> 124 deg over 20 s (443 in by 18 s)
                                     flow_creep_deg=E("RS_FCREEP", "2.5"), trunk=PTR, servo_max=E("RS_SMAX", "0.10"),
                                     nom=bool(E("RS_TNOM", "0"))),   # liquid_medicine: the nom jolted the bottle
             lane="R", after="D_R_aim" if aim else "D_R_carry", overlap_s=0.0),
    ]
    return st, "D_R_pour"


def disp_down(ctx, after_L):
    """After the pour the left hand sets the full dispenser down below where it held it (a short Place: a hand
    that slid under the base meets the table first, then it is let go from there), lets go, homes."""
    from hoigenbench.skills.executor import Skip
    from hoigenbench.skills.transport import Place
    dsp = ctx.scene.obj(DISP)
    gh, gaz = GRIP[DISP]
    wrapL = ctx.hands["L"].shape("wrap", radius=dsp.radius_at(gh), obj=dsp, thumb="body")
    return [
        Step("D_L_place", Place("L", DISP, spot_xy=POUR_HOLD[:2], free_yaw=True, T=1.0, timeout_s=E("RS_DPTO", "2.5")),
             lane="L", after=after_L, on_fail=Skip()),
        Step("D_L_release", let_go("L", DISP, wrapL), lane="L", after="D_L_place"),
    ], "D_L_release"



# ---- E (no re-screw yet): the right hand carries the refill (still in its grasp) back into the cabinet: in front of the
# opening, in along +y, down onto the cabinet's floor at its start spot, lets go and backs out
def refill_back(ctx, after_R):
    from hoigenbench.skills.grasp import Release
    from hoigenbench.skills.transport import Carry, Place
    tz = float(ctx.scene.table_z)
    src = ctx.scene.obj(REF)
    wrapR = ctx.hands["R"].shape("wrap", radius=src.radius_at(PH), obj=src, thumb="body")
    home = ctx.info["constants"]["objects"][CAB]["mount"]["box_world"]
    floor_z = float(home["centre"][2]) - float(home["half"][2]) + 0.015   # the bottom panel's top (panel 15 mm)
    xy0 = (0.30, 0.21)
    xy0 = tuple(np.asarray(ctx.scene.obj(REF).base, float)[:2])
    up = lambda c: np.eye(3)

    return [
        Step("E_R_via", Carry("R", REF, goal=lambda c: Pose(np.array([E("RS_SVX", "0.11"), 0.03, tz + 0.05]), up(c)),
                              T=1.2, free_yaw=True), lane="R", after=after_R),
        # the trunk-led carries wait until the left hand has let go of the full dispenser (a trunk move carries the
        # left shoulder)
        Step("E_R_front", Carry("R", REF, goal=lambda c: Pose(np.array([xy0[0], OPEN_Y, floor_z + 0.03]), up(c)),
                                T=1.2, trunk=True), lane="R", after="E_R_via", overlap_s=0.2, when=fin("D_L_release")),
        Step("E_R_in", Carry("R", REF, goal=lambda c: Pose(np.array([xy0[0], xy0[1], floor_z + 0.02]), up(c)),
                             T=1.2, trunk=True), lane="R", after="E_R_front", overlap_s=0.2),
        Step("E_R_place", Place("R", REF, spot_xy=xy0, surface_z=floor_z, trunk=True), lane="R", after="E_R_in"),
        Step("E_R_flag", SetFlag("refill_home"), lane="flags", after="E_R_place"),
        Step("E_R_release", let_go("R", REF, wrapR, up=0.0), lane="R", after="E_R_place"),
    ], "E_R_release"


# ---- F: the door closed by the hand that opened it: out of the opening, round the open door's free edge, the handle
# family's hook on the bar again, DoorClose (door.py: DoorRide run toward shut, 3 deg past closed for the catch), the
# fingers open while the wrist backs off along the door's outward normal, home
def door_shut(ctx, after):
    from hoigenbench.skills.reach import commanded
    p = "close_"
    tz = float(ctx.scene.table_z)
    piv = np.asarray(ctx.info["constants"]["objects"][CAB]["joint"]["pivot_world"], float)
    leaf = dd.Leaf(ctx, CAB)

    def out_round(c):         # wrist knots: back out of the opening, then round the free edge to the bar's outer side
        hq = commanded(c, FH.hand_names(c.info, "R"))
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist("R")
        q = float(leaf.q(c))
        fe = piv[:2] + 0.30 * np.array([-math.cos(q), -math.sin(q)])          # the free edge
        n = np.array([math.sin(q), -math.cos(q)])                              # the door's outward normal
        pts = [np.array([W.p[0], min(W.p[1], -0.02), tz + 0.12]),
               np.array([fe[0] - 0.02, fe[1] - 0.10, tz + 0.12]),
               np.array([*(fe + 0.10 * n + 0.05 * np.array([math.cos(q), math.sin(q)])), tz + 0.14])]
        out = FH.chain(c, "R", [Pose(pp, W.R) for pp in pts], [hq] * len(pts), FH.keep_outs(c, "R"))
        c.mark(skill="close_round", event="plan", q=round(math.degrees(q), 1), ik_mm=[round(1e3 * so.pos_err_m, 1) for _, so in out])
        return [q_ for q_, _ in out]
    st = [Step(f"{p}round", FH.JointPath("R", out_round, E("RS_CRT", "1.8")), lane="R", after=after)]
    gs = handle.grasp_steps({}, CAB, "R", ctx, gapi.family_tune(handle, {"grasp": "hook"})).renamed(p)
    g = list(gs.steps)
    g[0].after = f"{p}round"
    st += g
    shut = Step(f"{p}ride", DoorClose("R", CAB, math.radians(-3.0), T=E("RS_CLT", "2.5"), lead_deg=8.0, timeout_s=7.0),
                lane="R", after=gs.grasped("R"))
    st.append(shut)
    st.append(Step(f"{p}flag", SetFlag(gapi.release_key(CAB, p)), lane="flags", after=shut.name))
    hq = {n: 0.0 for n in FH.hand_names(ctx.info, "R")}
    hq.update({"R_thumb_cmc_abd": 0.5, "R_thumb_cmc_flex": 0.2})
    out0 = np.array(ctx.info["constants"]["objects"][CAB]["handle"]["out_local"], float)

    def back(c):
        arm = FH.arm_names(c.info, "R")
        k = c.kin
        hnow = commanded(c, list(hq))
        k.sync(c.obs["mj_qpos"]); k.set_commanded(commanded(c, arm + list(hq))); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist("R")
        n = leaf.dir(out0, 0.0, leaf.q(c))
        out = FH.chain(c, "R", [Pose(W.p + 0.03 * n, W.R), Pose(W.p + 0.10 * n, W.R)], [hnow, hq], FH.keep_outs(c, "R"))
        return [q for q, _ in out]
    st.append(Step(f"{p}back", FH.JointPath("R", back, 1.0), lane="R", after=f"{p}flag"))
    st.append(Step(f"{p}open", FH.HandTo("R", hq, 0.5), lane="R_hand", after=f"{p}back"))
    return st, f"{p}open"


def door_palm(ctx, after):
    """liquid_medicine's proven door close (reference/liquid_medicine/plan.py door_close,
    the same cabinet at the same place): the right hand, free inside the cabinet after the refill's let-go, backs out of
    the opening (RS_XO: wrist to y 0.00, 2 cm higher), passes in front of the open door's free edge with the fingers up and
    the palm toward -x (LM_APV 2 knots, hinge-relative), turns the fingers toward the hinge right of the outer face, lands
    the palm on the outer face at radius 0.23 (table + 26 cm: above the bar) and walks the door shut along the
    arc, 3 deg past closed for the catch; holds 0.5 s, backs off behind the table edge (y -0.24), homes."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    from hoigenbench.skills.reach import commanded
    from _lib import press_turn as PT
    tz = float(ctx.scene.table_z)
    leaf = dd.Leaf(ctx, CAB)
    hx, hy = ctx.info["constants"]["objects"][CAB]["joint"]["pivot_world"][:2]
    th = float(ctx.info["constants"]["objects"][CAB]["params"]["thickness"])
    RC, ZC, PRESS = E("RS_CR", "0.20"), tz + E("LM_CZ", "0.26"), E("LM_CP", "0.005")   # radius 0.20, not liquid_medicine's 0.23: at 0.23 the thumb tip lay round the door's free edge (x 0.150 = the edge; in an official run the back-off pulled the latched door open by it, 45 N, to 38 deg; in another the thumb was pinched between the edge and the carcass, door stopped at 3.6 deg, no E11)
    B0, B1, QB, P1, QP = 90.0, 20.0, 60.0, 45.0, 30.0
    flat = {n: (math.radians(5.0) if "flex" in n and "thumb" not in n else 0.0) for n in FH.hand_names(ctx.info, "R")}
    store = {}

    def pose(qd, off=0.0):
        q = math.radians(qd)
        u = np.array([-math.cos(q), -math.sin(q), 0.0]); n = np.array([math.sin(q), -math.cos(q), 0.0])
        b = math.radians(B1 + (B0 - B1) * min(1.0, max(0.0, qd / QB)))
        f = math.cos(b) * np.array([0, 0, 1.0]) + math.sin(b) * (-u)
        xw, zw = -f, n
        yw = np.cross(zw, xw)
        R0 = np.column_stack([xw, yw, zw])
        pa = math.radians(P1 * (1.0 - min(1.0, max(0.0, qd / QP))))
        Rl = FH.rot_about(yw, pa) @ R0
        if float(Rl[:, 0] @ n) < 0:
            Rl = FH.rot_about(yw, -pa) @ R0
        K = np.array([-(0.055 + 0.075 * pa / math.radians(P1)), -0.01, -0.016])
        C = np.array([hx, hy, ZC]) + RC * u + (th - PRESS + off) * n
        return Pose(C - Rl @ K, Rl)

    def solve(c, poses):
        return FH.chain(c, "R", poses, [flat] * len(poses), FH.keep_outs(c, "R"), trunk=True, trunk_mode="always")

    def R_fing(a):
        a = math.radians(a)
        f = np.array([0.0, math.sin(a), math.cos(a)]); zw = np.array([1.0, 0.0, 0.0])
        return np.column_stack([-f, np.cross(zw, -f), zw])

    def approach(c):
        q0 = math.degrees(float(leaf.q(c)))
        store["q0"] = q0
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.set_commanded(commanded(c, FH.arm_names(c.info, "R", trunk=True))); k.mj.mj_kinematics(k.m, k.d)
        W0 = k.wrist("R")
        Rf = pose(q0).R
        kn = ((-0.25, -0.28, 0.21, 0.0), (-0.09, -0.41, 0.24, 0.0), (0.08, -0.39, 0.22, 0.0), (0.07, -0.30, 0.16, 45.0))
        via = [np.array([hx + dx, hy + dy, tz + dz]) for dx, dy, dz, _ in kn]
        xo = np.array([float(W0.p[0]), min(float(W0.p[1]), E("RS_XO", "0.0")), float(W0.p[2]) + 0.02])
        pts = [np.asarray(W0.p, float), xo] + via + [np.asarray(pose(q0, off=0.05).p), np.asarray(pose(q0).p)]
        Rs = [np.asarray(W0.R, float), np.asarray(W0.R, float)] + [R_fing(a) for *_, a in kn] + [np.asarray(Rf)] * 2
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
        out = solve(c, [pose(qd) for qd in qs])
        c.mark(skill="door_close", event="plan_arc", q0=round(q0, 1), ik_mm=[round(1e3 * so.pos_err_m, 1) for _, so in out])
        return [q for q, _ in out]

    def back(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.set_commanded(commanded(c, FH.arm_names(c.info, "R", trunk=True))); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist("R")
        end = Pose(np.array([float(W.p[0]), E("LM_BKY", "-0.24"), tz + 0.07]), W.R)
        # the straight path down and back from the shut door (0.0 deg at 131-132 s) took the bar pull
        # (projection 33 mm, under the heel of the hand) along and swung the door open again to 38-44 deg (X9 0):
        # first RS_FBK straight off the door's face at the same height, then down behind the table edge
        fb = E("RS_FBK", "0.10")
        # (radius 0.20, straight back): the door still came along (0.0 -> 37 deg; index tip 221 N until 133.2 s):
        # the fingertips (z 1.07) lie over the door's top edge (z 1.062) and hooked it. First RS_FBU up along the
        # door's face (the tips rise off its top edge), then back, then down
        fu = E("RS_FBU", "0.04")
        W0 = np.asarray(W.p, float)
        out = solve(c, ([Pose(W0 + np.array([0.0, 0.0, fu]), W.R)] if fu > 0 else [])
                    + ([Pose(W0 + np.array([0.0, -fb, fu + 0.01]), W.R)] if fb > 0 else []) + [end])
        return [q for q, _ in out]
    cl = ("R_arm", "R_hand", "trunk")
    return [
        Step("F_close_in", FH.JointPath("R", approach, E("LM_CIT", "3.4"), claims=cl), lane="R", after=after, overlap_s=0.1),
        Step("F_close", FH.JointPath("R", arc, E("LM_CLT", "4.5"), claims=cl), lane="R", after="F_close_in", overlap_s=0.1),
        Step("F_press", PT.HoldArm("R", T=E("LM_PHT", "0.5"), stiff=1.2, hand=True, timeout_s=None), lane="R", after="F_close"),
        Step("F_back", FH.JointPath("R", back, E("LM_BKT", "1.8"), claims=cl), lane="R", after="F_press"),
    ], "F_back"


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        stage = os.environ.get("RS_STAGE", "F")   # dev knob; F = the whole plan
        st, last = door_open(ctx)
        s, last = refill_out(ctx, last)
        st += s
        if stage == "A":
            st.append(Step("R_home", FH.JointHome("R", trunk=True), lane="R", after=last))
            return Plan(*st)
        # C (before the pump head; the rubric orders only both closures before the pour): the refill's cap off,
        # the left hand presents the refill, sets it back at SPOT, lets go, homes
        # (from JointHome's lap pose the next reach went under the table edge; via a point over the edge it
        # toppled the dispenser: the left hand goes from the let-go straight on to the dispenser, staying over the table)
        # after JointHome the open left hand's fingers lay under the table top and caught its underside on the way
        # up (via never reached, the reach went under the edge): no home; the hand backs straight off the refill (-y)
        # and goes over the table to the dispenser's via
        # the left hand lets go of the refill and goes on in one blended path to the dispenser's approach start
        # (approach_start), turned and open; the right arm homes without the trunk (a trunk home moved the
        # left shoulder under the left hand's path), so the two run at once
        sw = E("RS_SW", "1") > 0
        s, lL, lR = unscrew(ctx, REF, RCAP, "C_", "R_ref_release", last, SPOT, home=E("RS_CHOME", "1") > 0,
                            release_then=approach_start("L", DISP, *GRIP[DISP]) if sw else None)
        st += s
        crt = E("RS_CRHT", "0") > 0
        st.append(Step("C_R_home", FH.JointHome("R", T=1.4, trunk=crt), lane="R", after=lR, overlap_s=0.1))
        if stage == "C":
            st.append(Step("L_homeC", FH.JointHome("L", trunk=True), lane="L", after=lL))
            return Plan(*st)
        # B: the pump head off; the left hand keeps the open dispenser (upright at POUR_HOLD) through the pour
        # the right arm's trunk home (C_R_home) ran during the left reach and carried the left shoulder with
        # it (the hand under the table edge; the wrist jumped 14 cm in 0.2 s into the dispenser): the left
        # hand starts once the trunk is home
        s, lL, lR = unscrew(ctx, DISP, PUMP, "P_", lL, "C_R_home", None, via=E("RS_PVIA", "0") > 0,
                            l_when=(lambda c: c.blackboard.get("steps", {}).get("C_R_home") == "done") if crt else None,
                            keep=(fin("D_L_place"), fin("D_R_pour") if stage >= "D" else (lambda c: False),
                                  fin("D_R_lift")))
        st += s
        if stage == "B":
            st.append(Step("R_homeB", FH.JointHome("R", trunk=True), lane="R", after=lR))
            return Plan(*st)
        s, lR = pour(ctx, lL, lR)
        st += s
        s, lL = disp_down(ctx, lL)
        st += s
        if stage >= "E":
            s, lR = refill_back(ctx, lR)
            st += s
        if stage >= "F":
            s, lR = (door_palm if E("RS_PALM", "1") else door_shut)(ctx, lR)
            st += s
        st.append(Step("L_homeC", FH.JointHome("L", trunk=False), lane="L", after=lL, overlap_s=0.1))
        st.append(Step("R_homeC", FH.JointHome("R", trunk=True), lane="R", after=lR, overlap_s=0.1))
        if E("RS_LCURL", "1") > 0:
            # the left hand, home on the lap from 121 s, rode forward with the trunk while the right arm put
            # the refill away and shut the door (trunk-led): its straight index / ring tips lay against the table's
            # near edge for 13 s (C4 0). The waiting hand rests loosely curled, and opens to its start shape as the
            # trunk comes home with the right arm
            names = list(ctx.info["actuator_names"])
            init = np.asarray(ctx.info["init_targets"], float)
            hq0 = {n: float(init[names.index(n)]) for n in FH.hand_names(ctx.info, "L") if n in names}
            curl = {n: (max(v, E("RS_CURL", "0.9")) if ("flex" in n and "thumb" not in n) else v) for n, v in hq0.items()}
            st.append(Step("L_curl", FH.HandTo("L", curl, 0.6), lane="L_hand", after="L_homeC"))
            st.append(Step("L_uncurl", FH.HandTo("L", hq0, 0.8), lane="L_hand", after="L_curl",
                           when=lambda c: c.blackboard.get("steps", {}).get("R_homeC") in ("active", "done")))
        return Plan(*st)
