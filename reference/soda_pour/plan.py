"""Reference plan for soda_pour (ADL-035, seated), task v2 (can yaw 100). 2026-12-12: BIMANUAL POUR (reference/_lib/bipour.py):
after the opening the left hand leaves the lid straight up, wraps the glass (pre-pose 10 cm back along the wrap's own
approach, glass = obstacle; library Reach + WrapGrasp), tilts it toward the can on its base edge (commanded 12 deg, measured ~23) and holds it
there in the world (Present) through the pour, then brings the HAND back to where it took the glass and lets go; both hands go home together.
The right hand leaves the ring 5 cm straight up (R_off) and wraps the can with the thumb opened 40 deg (20: the thumb tip struck the free open
can, 19 deg of tilt). Tuned to the official start: the concurrent two-arm stage is sensitive; perturbed starts fail.
--- earlier header ---
Reference plan for soda_pour (ADL-035, seated), task v2 (can yaw 100), 2026-12-12: 92.09, E1-E7 at the official start only.
Whole-arm clearance (reference/_lib/armclear.py): the trunk stays inside an absolute box (22 deg of
total forward lean; 30 for the carry / pour) instead of the free per-tick lean (a dev run: 33 + 25 deg at 287 deg/s, held 40 s); the left
top-press reach and the right ring-entry reach are armplan paths (can = obstacle for the left hand; the right wrist pose chosen from the
ring family by whole-arm posture, roll -30 row: the roll -15 row slips off the ring at 8.6 N); both homes are planned joint trajectories
(JointHome); mouth azimuth 210 -> 195.
Still open: M6 (glass never tilted), joints near stops for seconds (shoulder rotation both sides, L wrist deviation, R wrist
flexion 54-60 in the pour), brief L arm / hand touches on trunk and thigh (30-85 N), trunk 94 deg/s for 0.1 s at the wrap, perturbed starts.
--- earlier header ---
Reference plan for soda_pour (ADL-035, seated), task v2 (can yaw 100), 2026-12-12: 87.44, E1-E7 at the official start only.
Left top press (thumb + index astride the ring's line, TopPress) + right index ring pull (reference/_lib/ringpull.py:
straight index, nail side under the ring's free end, closed loop on the measured ring / fingertip, vertical force-regulated lift), left hand
home, then the earlier pour chain (right wrap, lift, carry (soft arrival), TiltPour, back, place, release, home), which first ran in that version.
Open: the glass is never tilted (M6), M4 (chest-left forearm, wrist speed, smoothness), table-edge grazes (C4), 43 s, and
perturbed layouts (0/7: the top press).
--- older header ---
Reference plan for soda_pour (ADL-035, seated). Dev score 1.57 (E1). Stage A came first; a later version (2026-11-24) wrote
the whole chain (steady, ring lift, wrap, carry, TiltPour, place, homes) but only the steps up to R_lift have run: the left
side wrap does not keep the can from tipping under the ring lift. Steps after R_lift are UNTESTED.

A scripted policy on the public skill library (Reach, Stabilise, Home) plus the shared helpers
reference/_lib/leverlift.py (planned_reach + LeverPush: a fingertip lifting a lever from below)
and reference/_lib/pour.py. It reads only `info` / `obs` and the policy's private kinematic copy
(ctx.kin): no simulator state, no glue, no assist.

    python reference/run_ref.py soda_pour reference/soda_pour/plan.py <out>

1. Left hand steadies the can: the library's steadying wrap (transport.steady_shape / steady_reach /
   Stabilise.recipe("steady")) on the can's left side (palm azimuth 180 / 160 deg), middle / ring / little round the
   body, thumb round its near side below the lid; the index rides as a passenger.
2. Right index under the ring: a pointing index (button.point_q) whose fingertip (the contact 8 mm toward the tip
   from the distal pad centre: the pad centre put the tip 10 mm past the 16 mm finger well into the lid, plan-time
   probe) slides along its own axis (forward-down ~25 deg, parallel to the flicked-up ring)
   into the finger well under the ring's end, the forearm semi-supinated (~50 deg; the pad faces up-forward-left),
   then lifts the ring along its arc (LeverPush) until the scored panel has folded in.
Constants below, each with its reason.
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
from _lib import ringpull as RP  # noqa: E402
from _lib import armclear as AC  # noqa: E402
from _lib import bipour as BP  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import DEFAULT_GROUPS, KeepOut  # noqa: E402
from hoigenbench.skills import transport  # noqa: E402
from hoigenbench.skills.grasp import Hold, Release, WrapGrasp  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home, Reach  # noqa: E402
from hoigenbench.skills.transport import Carry, Lift, Place  # noqa: E402
import os  # noqa: E402

CAN, TAB, PANEL, GLASS = "can", "can_tab", "can_panel", "glass"

# ---- ring lift (right index) ----
TIP = 0.008                # m: the contact moved this far from the distal pad centre toward the fingertip (plan-time probe:
                           # pad centre -> fingertip 6.3 mm into the lid past the well; 8 mm -> 0.5 mm clear)
RING_S = float(os.environ.get("SP_RS", 0.021))             # m: contact distance from the rivet along the ring (ring end 23.5 mm; well 14-30 mm)
RING_R = 0.0008            # m: half the 1.2 mm ring plate + margin (the face the fingertip pushes)
RING_GAP = 0.002           # m: the reach ends with the fingertip this far under the ring's underside
NTIP = float(os.environ.get("SP_NTIP", 0.006))   # m from the pad centre toward the tip (nail mode)
RING_MODE = os.environ.get("SP_RMODE", "ringnail")   # nail-side lift (plan-time gate: arc 0.0 mm, posture cost ~0)
RING_YAWS = tuple(float(v) for v in os.environ.get("SP_RYAWS", "180,210").split(","))    # deg about the push direction: 180 = finger along the ring toward the rivet
RING_TILTS = tuple(tuple(float(x) for x in t.split(":")) for t in os.environ.get("SP_RTILTS", "0:-30,0:30,0:0").split(","))   # (pitch, roll): roll -20 = forearm ~50 deg
                           # supinated (plan-time probe: 0.1 mm, 0 penetration, can clearance +0.5 mm)
CAN_KO_M = float(os.environ.get("SP_CKO", 0.001))           # m: the can's own hand-colliding geoms (hull, top pieces) as a plan keep-out, 1 mm clear
Q_TAB = math.radians(60.0)     # the lift's goal (text: the tab turns up to 60-90 deg; the panel folds by ~35 deg)
TAB_DONE = math.radians(float(os.environ.get("SP_TABD", 25.0)))   # the regulated lift leaves the tab at 30-60 deg after the pop (E2 needs 20)
PANEL_DONE = math.radians(60.0)  # obs extra can_panel_x (panel angle) past this: the can is open (E3 needs 45)
F_SET, F_MAX = float(os.environ.get("SP_FSET", 18.0)), float(os.environ.get("SP_FMAX", 26.0))  # N: lift force goal / cap (rig: the panel gives way at 15.4 N; C5 full <= 30 N)
LEAD_MAX = float(os.environ.get("SP_LEAD", 0.45))            # rad: the commanded ring angle may lead the measured one by this (x 21 mm = 9 mm) while
                           # the panel holds: the force builds from the arm's servo error
RING_STANDOFF = 0.03       # m: the final approach along the finger's own axis

# ---- steadying (left hand) ----
STEADY_H = float(os.environ.get('SP_LH', 0.055))           # m: palm height above the can's base (thumb well below the lid at 122 mm)
STEADY_AZ = (90.0, 70.0, 110.0)   # deg in the CAN frame (yaw 90: local az 90 = world -x): palm on the can's left side
                           # (the right index comes in from the near side; a dev run: local 180 put the hand in front)
STEADY_AZ_USE = None       # the library default azimuths (a dev run: local 90 pushed the can 4 cm right, grasp failed)
STEADY_F = 1.5           # N per digit (Stabilise steady; 2.5 tilted the can 1-5 deg)
STEADY_LOAD = 1.6          # kg: the left wrap's grip regulator holds this load (the 15 N ring lift - 3.7 N weight
                           # pulls the can up; a dev run: the light steadying wrap (Stabilise "steady") let it tilt 5 deg
                           # and slide 8 mm before the lift started)


def _cf(ctx, side, mode, q=None):
    """Plan-local "ringtip" contact: the pointing index's pad frame moved TIP toward the fingertip."""
    if mode == "ringtip":
        c, n, f = _CF(ctx, side, "point", q)
        return c + TIP * f, n, f
    if mode == "ringnail":   # the dorsal (nail) side of the pointing index's tip, palm down (how people start a tab)
        c, n, f = _CF(ctx, side, "point", q)
        r = float(ctx.kin.m.geom_size[LL._geom_of(ctx.kin, LL._SN[side] + "Index4")][0])
        return c - (2 * r + 0.002) * n + NTIP * f, -n, f
    return _CF(ctx, side, mode, q)


_CF = LL.contact_frame
LL.contact_frame = _cf
LL.MODES.setdefault("ringtip", (None, "pads", ("Index4",)))
LL.MODES.setdefault("ringnail", (None, "pads", ("Index4",)))


def ring_lever(ctx):
    T = ctx.info["constants"]["objects"][CAN]["tab"]
    p, R = PL.obj_frame(ctx, CAN)
    spec = {"pivot_world": p + R @ np.asarray(T["pivot_local"], float), "axis_world": R @ np.asarray(T["axis_local"], float),
            "tip_world": p + R @ np.asarray(T["ring_end_local"], float), "range": (0.0, math.radians(float(T["max_deg"]))),
            "q_closed": 0.0}
    return LL.Lever(ctx, CAN, spec=spec, q_key=f"{CAN}_tab_q", radius=RING_R, s=RING_S)


def refresh_lever(ctx, lev):
    """The ring's hinge follows the can (the steadying hand shifts / tips it by some mm): in a dev run, a lever fixed at its
    t = 0 pose was 19 mm off at the stroke's start."""
    T = ctx.info["constants"]["objects"][CAN]["tab"]
    p, R = PL.obj_frame(ctx, CAN)
    lev.pivot, lev.axis = p + R @ np.asarray(T["pivot_local"], float), LL._unit(R @ np.asarray(T["axis_local"], float))
    d = p + R @ np.asarray(T["ring_end_local"], float) - lev.pivot
    lev.axial = float(d @ lev.axis)
    lev.dir0 = LL._unit(d - lev.axial * lev.axis)


class RingPush(LL.LeverPush):
    def start(self, ctx):
        refresh_lever(ctx, self.lever)
        return super().start(ctx)

    def step(self, ctx):
        refresh_lever(ctx, self.lever)
        return super().step(ctx)


def can_still(ctx, hold_s=0.5, mm=1.0, deg=0.4):
    """True once the can has kept its pose (mm, deg) for hold_s."""
    p, R = PL.obj_frame(ctx, CAN)
    b = ctx.blackboard.setdefault("_can_still", {"p": p, "z": R[:, 2].copy(), "t": ctx.t})
    if np.linalg.norm(p - b["p"]) > 1e-3 * mm or math.degrees(math.acos(min(1.0, float(R[:, 2] @ b["z"])))) > deg:
        b.update(p=p, z=R[:, 2].copy(), t=ctx.t)
    return ctx.t - b["t"] >= hold_s


def ring_keep_outs(ctx, side):
    k = ctx.kin
    ko = k.default_keep_outs(ctx.scene, side, cross_body=True, mounted="geom", exclude=(CAN, TAB, PANEL))
    cg = tuple(k.m.geom(g).name for g in range(k.m.ngeom) if k.m.geom(g).name.startswith((f"{CAN}_hull", f"{CAN}_top")))
    return ko + [KeepOut("geom", cg, DEFAULT_GROUPS, CAN_KO_M, "can_body")]


class RingReach(Reach):
    """library Reach whose keep-outs drop the tab / panel capsules (the fingertip goes under the ring) and add the
    can's own hand-colliding geoms (the rim and the lid round the finger well) at CAN_KO_M."""

    def _other_hand_rule(self, ctx, s, obj, ko):
        ko = [k for k in (super()._other_hand_rule(ctx, s, obj, ko) or []) if getattr(k, "name", "") not in (TAB, PANEL)]
        return ko + [ring_keep_outs(ctx, s)[-1]]


def ring_reach(side, lev, q_target, fdir, **plan_kw):
    """leverlift.planned_reach with RingReach (same search, same approach rule)."""
    box: dict = {}

    def lp(c):
        if "p" not in box:
            refresh_lever(c, lev)
            p = LL.plan_push(c, side, lev, q_target, **plan_kw)
            if p is None:
                raise RuntimeError("soda_pour: no ring pose")
            box["p"] = p
            c.mark(skill="ring", side=side, event="plan", mode=p.mode, ytr=p.yaw_tilt_roll, comfort=round(p.cost, 2),
                   table=p.table)
        return box["p"]

    shp = LL._PlanShape(box)

    def goal(c):
        p = lp(c)
        shp.approach_dir_local = p.R.T @ LL._unit(fdir)
        return p.start

    return lp, RingReach(side, goal=goal, shape=shp, size=0.03, trunk=bool(plan_kw.get("trunk", False)), standoff=RING_STANDOFF, lead=0.0,
                         lift=0.02, obj=CAN)


def panel_open(ctx):
    ex = ctx.obs.get("extra") or {}
    return float(ex.get(f"{CAN}_panel_x", 0.0)) >= PANEL_DONE and float(ex.get(f"{CAN}_tab_q", 0.0)) >= TAB_DONE


# 2026-12-12 (motion-quality fixes): the glass stays standing on the table, untouched (BP 0; the left hand goes home
# after the top press and rests on the thigh; M6 "glass tilted" is given up, 4 points); the right wrap Reach is arm-only (WTK 0: trunk peak
# 27 deg/s, R Arm-Chest 43 N, was 103.5 deg/s / 94.6 N); the pour trunk box flex 30 -> 45 (PBF: the pouring elbow bends, was < 30 for 5.8 s);
# the right wrap reach starts once the press is decided (RWW L_press: there is no L_off step without the receiver). Env overrides still win.
for _k, _v in (("BP", "0"), ("WTK", "0"), ("PBF", "45"), ("RWW", "L_press")):
    os.environ.setdefault("SP_" + _k, _v)


def E(k, d):
    """Dev knob (env SP_<k>); the defaults are the reference."""
    return type(d)(os.environ.get("SP_" + k, d))


# ---- pour (right hand; plan-time scan) ----
L_AZ = tuple(float(a) for a in os.environ.get('SP_LAZ', '180,170,160').split(','))   # deg from world +x: the left palm on the can's left side (plan-time scan: 0.3 mm with an 8 deg
                               # trunk lean; the library's default -140 / -160 / -120 are 44-97 mm short)
L_HOLD_N = E("LHN", 15.0)      # N: the steadying wrap's total grip (the ring lift pulls the can up with ~11 N net)
W_H, W_AZ = E("WH", 0.06), E("WAZ", -40.0)   # right wrap: palm height on the can, palm on its near-right side (scan:
                               # pick 0.9 mm; the pour poses 0.5-0.8 mm with a 10-17 deg lean, upper arm 22-30 mm off the trunk)
PSI = E("PSI", 195.0)          # deg: world azimuth the mouth points to while pouring (left and a little toward the person)
PRE_TILT = E("PRET", 45.0)     # deg: tilt reached in the carry (no flow below ~80: feasibility rig B)
POUR_TILT, POUR_MAX = E("TILT", 86.0), E("TMAX", 108.0)
POUR_UP, PRE_UP = E("UP", 0.03), E("PREUP", 0.02)   # m: the mouth's lip above the glass rim while pouring / extra before
POUR_BACK = E("BACK", 0.03)   # dev runs: 0.012 overshot the glass (39 % spilled); 0.03: 5 % spill, 0 overflow; 0.045: 13 %   # m: the lip this far short of the glass axis (the stream leaves along the tilt direction)
LIP = np.array([0.026, 0.0, 0.1222])   # can frame: the mouth's outer end (constants mouth x1, z)
N_STOP = E("NSTOP", 395)       # particles in the glass + falling into it: tilt back (X4 full at 367)
MASS = 0.382


# ---- top press: the left thumb tip on the lid left of the ring well, the index tip on the lid right of the
# mouth, the arm pressing DOWN (palmpress.PalmPress force law). Statics: 15 N up at the ring end needs ~12-14 N down
# on each side of the ring's line for the table reaction to stay inside the 22 mm foot circle; a side wrap gives none.
from _lib import finehand as FH  # noqa: E402
from _lib import palmpress as PPR  # noqa: E402
from _lib import press_turn as PT  # noqa: E402



def top_q(side="L"):
    fm, fc, ab, op, tm = 0.6, 0.8, 0.7, 0.2, 0.4      # plan-time scan (tip span 52 mm)
    q = {}
    for f, (a, c) in dict(index=(fm, fc), middle=(fm + 0.1, fc), ring=(1.3, 1.9), little=(1.3, 1.9)).items():
        q[f"{side}_{f}_mcp_flex"], q[f"{side}_{f}_curl"], q[f"{side}_{f}_mcp_abd"] = a, c, 0.0
    q.update({f"{side}_thumb_cmc_flex": 0.2, f"{side}_thumb_cmc_abd": ab, f"{side}_thumb_cmc_opp": op,
              f"{side}_thumb_mcp_flex": tm, f"{side}_thumb_ip_flex": tm})
    return q


def _bottoms(sp, R):
    out = {}
    for c, r, nm in sp:
        w = R @ c
        key = "thumb" if "Thumb" in nm else "index" if "Index" in nm else None
        if key and (key not in out or w[2] - r < out[key][2]):
            out[key] = w - np.array([0.0, 0.0, r])
    return out


def top_pose(ctx, side, q, tw, fw, tilt_deg):
    """(wrist Pose with the thumb's / index's lowest points on tw / fw, press point in the wrist frame)."""
    sp = PPR.hand_spheres(ctx, side, q)
    g = FH.HandGeo(ctx, side, q)
    a, b = g.tip["thumb"], g.tip["index"]
    d = FH.unit(b - a)
    u = FH.unit(-(a + b) / 2 - float(-(a + b) / 2 @ d) * d)
    ax = FH.unit(fw - tw)
    R = FH.frame(d, ax, u, np.array([0.0, 0.0, 1.0]))
    if float(np.cross(ax, [0.0, 0.0, 1.0]) @ np.array([-1.0, -1.0, 0.0])) < 0:
        ax = -ax
    R = FH.rot_about(ax, math.radians(tilt_deg)) @ R
    for _ in range(30):
        bt = _bottoms(sp, R)
        v, tgt = bt["index"] - bt["thumb"], fw - tw
        c = np.cross(v, tgt)
        n = float(np.linalg.norm(c))
        if n < 1e-7:
            break
        R = FH.rot_about(c / n, 0.7 * math.atan2(n, float(v @ tgt))) @ R
    bt = _bottoms(sp, R)
    mid = 0.5 * (bt["thumb"] + bt["index"])
    return Pose(0.5 * (tw + fw) - mid, R), R.T @ mid


class TopReach(Reach):
    """Reach without the tab / panel keep-outs (the index arches over the tab's nose, 9 mm clear at plan time)."""

    def _other_hand_rule(self, ctx, s, obj, ko):
        return [k for k in (super()._other_hand_rule(ctx, s, obj, ko) or []) if getattr(k, "name", "") not in (TAB, PANEL)]


class TopPress(PPR.PalmPress):
    """PalmPress that ends 0.5 s after done(ctx) instead of waiting for its own retract to unload the hand (a dev run: the pre-loaded index
    stayed on the lid at 3-7 N through the 4 cm retract, the step timed out at 40 s); the Home that follows lifts the hand off."""

    def step(self, c):
        s_ = super().step(c)
        if self.done(c):
            self._t_done = getattr(self, "_t_done", None) or c.t
            if c.t - self._t_done > 0.5:
                from hoigenbench.skills.context import Status as _S
                return _S.DONE
        return s_


def _soft(skill, on=1):
    """A Carry that ends not_arrived (27-36 mm with the full can in dev runs) still hands over to TiltPour (SP_SOFTC=0: strict)."""
    if not on:
        return skill
    from hoigenbench.skills.context import Status as _S
    orig = skill.step
    skill.step = lambda c: (_S.DONE if (r := orig(c)) == _S.FAILED else r)
    return skill


class _FixShape:
    def __init__(self, q, R):
        self.q, self.approach_dir_local = dict(q), R.T @ np.array([0.0, 0.0, -1.0])

    def at(self, a):
        return dict(self.q)


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.sync(ctx.obs["mj_qpos"])
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}   # body v4
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        # the opening's lean = an earlier dev run's measured trunk posture (the ring lift needs the right shoulder over the can: at a 20 deg
        # lean the arm is 0.33 N/mm soft vertically and the straight index slips off the ring at 13.6 N); here it is reached
        # on ONE armplan path (<= 40 deg/s, the left arm clear of the chest, the idle right arm lifted off the thigh), not by an IK jump
        LS = E("LEANLAT", 1.0)
        LEAN_Q = {"Spine1_flex": 0.5484, "Spine1_lat": -0.1189 * LS, "Spine1_rot": 0.0455, "Spine2_flex": 0.1802, "Spine2_lat": -0.1765 * LS,
                  "Spine2_rot": 0.0707, "Chest_flex": -0.0055, "Chest_lat": -0.1478 * LS, "Chest_rot": 0.0042}
        if E("TB2", 0):
            AC.limit_trunk(ctx, between=LEAN_Q)
        # after the opening the trunk sits back (one armplan path of the right arm to a ready pose 10 cm off the can) and every
        # per-tick solve of the pour chain stays inside BOX (a dev run: the free trunk leaned 45-50 deg for 25 s with the left forearm
        # wedged between belly and thigh, 75 N)
        BOX = AC.trunk_box(ctx, flex=E("TBF", 22.0), lat=E("TBL", 5.0), rot=E("TBR", 14.0))
        SIT = AC.lean(ctx, flex=E("SITF", 15.0))
        if E("TB", 1):   # absolute trunk box for every solve (a dev run: the free trunk leaned 33 + 17 deg at 287 deg/s and stayed there 40 s)
            AC.limit_trunk(ctx, flex=E("TBF", 22.0), lat=E("TBL", 5.0), rot=E("TBR", 14.0))
        lev = ring_lever(ctx)
        fdir = -lev.bar_dir(0.0)                       # the finger's approach: along the ring toward the rivet
        can = ctx.scene.obj(CAN)
        tz = float(ctx.scene.table_z)
        p0, R0 = PL.obj_frame(ctx, CAN)
        spot = (float(p0[0]), float(p0[1]))
        ss = (transport.steady_shape(ctx, "L", CAN, h=STEADY_H) if E("L3F", 1) else
              ctx.hands["L"].shape("wrap", radius=can.radius_at(STEADY_H), obj=can, thumb="body", h=STEADY_H))
        wrap = ctx.hands["R"].shape("wrap", radius=can.radius_at(W_H), obj=can, thumb="body")
        lp, r_reach = ring_reach("R", lev, Q_TAB, fdir, modes=(RING_MODE,), yaws=RING_YAWS, tilts=RING_TILTS, trunk=bool(E("RTR", 0)),
                                 gap=RING_GAP, keep_out=ring_keep_outs(ctx, "R"))
        st = lambda c, n: c.blackboard.get("steps", {}).get(n)   # noqa: E731
        # closed-loop ring pull (ringpull.py): claw index, reach to the entry point, slide under, lift on the arc
        hqR = RP.claw_q("R", E("IMCP", -0.3), E("ICURL", 0.0))
        rbox: dict = {}

        def rcands(c):
            """ringpull.plan_wrist's family as wrist poses (no IK): {(pitch, yaw, roll): plan dict}."""
            kin = c.kin
            rf = RP.ring_frame(c, CAN)
            kin.sync(c.obs["mj_qpos"]); kin.set_commanded(c.cmd.targets); kin.set_commanded(hqR); kin.mj.mj_kinematics(kin.m, kin.d)
            W = kin.wrist("R")
            C, Rf = RP.finger_frame(kin, "R", E("RBACK", 0.003))
            c_loc, Rf_loc = W.R.T @ (C - W.p), W.R.T @ Rf
            kin.sync(c.obs["mj_qpos"])
            out = {}
            for pitch in (float(v) for v in os.environ.get("SP_RPITCH", "-20,-10").split(",")):
                for yaw in (float(v) for v in os.environ.get("SP_RYAW2", "0,-10,10").split(",")):
                    for roll in (float(v) for v in os.environ.get("SP_RROLL", "-30").split(",")):
                        Rt = RP._target_Rf(rf, rf.q, math.radians(roll), math.radians(yaw), math.radians(pitch))
                        Rw = Rt @ Rf_loc.T
                        under = rf.point(E("RSIN", 0.018), gap=0.0008)
                        entry = under - 0.022 * Rt[:, 0] + 0.004 * rf.n()
                        out[(pitch, yaw, roll)] = {"entry": Pose(entry - Rw @ c_loc, Rw), "under": Pose(under - Rw @ c_loc, Rw), "Rf": Rt, "c_loc": c_loc,
                                                   "Rf_loc": Rf_loc, "row": {"pitch": pitch, "yaw": yaw, "roll": roll}, "approach_local": Rw.T @ Rt[:, 0]}
            return out

        def rplan(c):
            if "p" not in rbox and E("RAP", 1):   # the family ranked by the WHOLE arm's posture at the bounded lean
                cs = rcands(c)
                nat, _ = AC.choose(c, "R", {k_: v["entry"] for k_, v in cs.items()}, hqR, allow=(CAN, TAB, PANEL), tag="ring ",
                                   margin_deg=E("RMARG", 12.0))
                rbox["p"] = cs[nat["key"]]
                rbox["p"]["row"].update(err_mm=round(nat["err_mm"], 2), cost=round(nat["cost"], 2), flags=nat["flags"], stop_margin=nat["limit_margin_deg"])
                c.mark(skill="ringpull", side="R", event="plan", row=rbox["p"]["row"])
            if "p" not in rbox:
                rbox["p"] = RP.plan_wrist(c, "R", CAN, hqR, keep_out=ring_keep_outs(c, "R"), trunk=bool(E("RTR", 1)),
                                          back=E("RBACK", 0.003), s_in=E("RSIN", 0.018),
                                          pitches=tuple(float(v) for v in os.environ.get("SP_RPITCH", "-20,-10").split(",")),
                                          yaws=tuple(float(v) for v in os.environ.get("SP_RYAW2", "0,-10,10").split(",")))
                c.mark(skill="ringpull", side="R", event="plan", row=rbox["p"]["row"])
            return rbox["p"]

        rshape = _FixShape(hqR, np.eye(3))

        def rgoal(c):
            p = rplan(c)
            rshape.approach_dir_local = np.asarray(p["approach_local"], float)
            return p["entry"]

        class SoftReach(RingReach):
            """A near miss of the entry pose is fine (RingPull's seek closes the loop on the measured fingertip)."""

            def step(self, c):
                s_ = super().step(c)
                from hoigenbench.skills.context import Status as _S
                return _S.DONE if s_ == _S.FAILED else s_

        if E("RP", 1):
            r_reach = SoftReach("R", goal=rgoal, shape=rshape, size=0.03, trunk=bool(E("RTR", 1)), standoff=E("RSO", 0.03), lead=0.0,
                                lift=0.02, obj=CAN)
            if E("RAP", 1):   # one armplan path (pre-entry 3 cm back along the finger, then the entry) instead of the per-tick-IK Reach
                def rgoals(c):
                    p = rplan(c)
                    back = p["entry"].R @ np.asarray(p["approach_local"], float)
                    return [Pose(p["entry"].p - E("RPRE", 0.03) * back, p["entry"].R), p["entry"]]
                r_reach = AC.reach("R", rgoals, hqR, allow=(CAN, TAB, PANEL), trunk="fixed", name="R_reach", v_peak=E("RV", 0.7),
                                   soft_mm=E("RSOFT", 12.0), settle_s=E("RSET", 0.4), plan_kw={"idle": None, "via_blend_m": 0.01},
                                   stiff=({"R_arm": E("RSTIFF", 2.0)} if E("RPST", 1) else None))   # the pull's arm stiffness from the reach on: RingPull calibrates its static offset at start()
            r_lift = RP.RingPull("R", CAN, TAB, "ring", rplan, done=panel_open, q_goal=Q_TAB, F_max=F_MAX, back=E("RBACK", 0.003),
                                 s_in=E("RSIN", 0.018), rate=math.radians(E("RRATE", 30.0)), lead=math.radians(E("RLEAD", 25.0)),
                                 lead_max=E("RLMAX", 0.045), stiff=E("RSTIFF", 2.0), turn_with=E("RTURN", 0.0), hand_q=hqR, back_lift=E("RBL", 0.007),
                                 lift_mode=os.environ.get("SP_RLM", "up"), back_deg=E("RBD", 0.0), F_set=E("RFS", 19.0), F_ramp=E("RFR", 2.0), e_lift=E("REL", 0.015))
        else:
            r_lift = RingPush("R", lev, lp, Q_TAB, (TAB,), done_q=TAB_DONE, F_set=F_SET, F_max=F_MAX, lead_max=LEAD_MAX, press_in=0.004,
                              until=panel_open, hold_max_s=3.0, drop=0.02)
        lifted = lambda c: st(c, "R_lift") in ("done", "failed")   # noqa: E731
        u = np.array([math.cos(math.radians(PSI)), math.sin(math.radians(PSI)), 0.0])
        k = np.cross([0.0, 0.0, 1.0], u)
        Rpsi = PL.rot_about([0.0, 0.0, 1.0], math.radians(PSI))

        # bimanual pour (_lib/bipour.py): the left hand wraps the glass low, tilts it toward the can on its base edge and holds it there
        # (Present) through the pour, then levels it, sets it down and goes home; the lip goal is the PLANNED tilted rim centre
        rc = (BP.Receiver(ctx, "L", GLASS, toward=-np.array([math.cos(math.radians(E("GPSI", PSI))), math.sin(math.radians(E("GPSI", PSI))), 0.0]), tilt_deg=E("GTILT", 12.0), lift=E("GLIFT", 0.015), h=E("GH", 0.06), pre_m=E("GPRE", 0.10), pre_out=E("GOUT", 0.0), pre_up=E("GUP", 0.02), final=os.environ.get("SP_GFIN", "lib"),
                          az=tuple(float(v) for v in os.environ.get("SP_GAZ", "165,150").split(",")),
                          **({"reach_kw": {"thumb_open_deg": E("GTO", 20.0)}} if E("GTO", 20.0) != 20.0 else {}), mass_kg=E("GM", 0.3), T_tilt=E("GTT", 1.2), T_level=E("GTL", 1.6), level_up=E("GLU", 0.008), set_down=os.environ.get("SP_GSET", "hand"), clearance_m=E("GCL", 0.002), place_kw={"timeout_s": E("GPT", 12.0)},
                          # the empty glass (0.2 kg) slides at ~1 N: the palm seek must stop on the glass's own motion, not on a 1 N palm reading
                          grasp_kw=(dict({"push_stop_mm": E("GPS", 0.0), "palm_min_N": E("GPN", 0.4)},
                                         **({"seek_dir": "horizontal"} if E("GSD", 0) else {})) if E("GPS", 0.0) > 0 else None)) if E("BP", 1) else None)

        def lip_goal(c, up):
            if rc is not None:
                return rc.rim(c, measured=bool(E("GRM", 0))) + np.array([0.0, 0.0, up]) - POUR_BACK * u
            g, _ = PL.obj_frame(c, GLASS)
            rim = float(c.info["constants"]["objects"][GLASS]["rim_z"])
            return g + np.array([0.0, 0.0, rim + up]) - POUR_BACK * u

        def pre_goal(c):
            R = PL.rot_about(k, math.radians(PRE_TILT)) @ Rpsi
            return Pose(lip_goal(c, POUR_UP + PRE_UP) - R @ LIP, R)

        def stop(c):
            a, b = PL.landed_or_falling(c, CAN, GLASS, reach_m=0.04)
            return a + b >= N_STOP

        def back_goal(c):
            return Pose(np.array([spot[0], spot[1], tz + 0.05]), R0)

        placed = lambda c: st(c, "R_place") in ("done", "failed", "skipped")   # noqa: E731
        EXIT = {"v_max": 0.7, "a_max": 4.0, "nom_blend": True}
        hq = wrap.at(1.0)
        tq = top_q("L")
        tw = p0 + R0 @ np.array([E("TTX", -0.012), E("TTY", 0.022), 0.1222])
        fw = p0 + R0 @ np.array([E("TFX", 0.010), E("TFY", -0.022), 0.1222 + E("TFZ", -0.012)])   # TFZ < 0 = the index pre-loaded (it is ~1 N/mm soft)
        tP, tloc = top_pose(ctx, "L", tq, tw, fw, E("TTILT", 0.0))
        gap = np.array([0.0, 0.0, E("TGAP", 0.02)])
        # hand-over: the left top press stays on the lid until the right hand has wrapped the can (dev runs: the wrap Reach's thumb struck the
        # free open can with 3-12 N: tilt 14 deg / toppled; an open can tips at ~0.7 N at its top)
        handed = lambda c: st(c, "R_grasp" if E("HOV", 0) == 1 else "R_wreach") in ("done", "failed")   # noqa: E731
        pressed = lambda c: PT.hand_force(c, "L", (CAN,)) >= E("TFOK", 20.0) and can_still(c)   # noqa: E731
        top = [
            Step("L_reach", (AC.reach("L", lambda c: Pose(tP.p + gap, tP.R), tq, allow=((CAN, TAB, PANEL) if E("LALLOW", 0) else ()), name="L_reach",
                                      v_peak=E("LV", 0.7), soft_mm=E("LSOFT", 12.0), T_min=E("LTMIN", 0.0),
                                      trunk=(LEAN_Q if E("LEAN", 0) else "search")) if E("LAP", 1) else
                             TopReach("L", goal=lambda c: Pose(tP.p + gap, tP.R), shape=_FixShape(tq, tP.R), size=0.05,
                                      trunk=True, standoff=0.04, lead=0.0, lift=0.02, obj=CAN,
                                      **({"track": {"trunk_rate": math.radians(E("LTR", 0.0))}} if E("LTR", 0.0) else {}))), lane="L"),
            Step("L_press", TopPress("L", 0.5 * (tw + fw), (CAN,), (handed if (E("BP", 1) and E("HOV", 0)) else lifted), hand_q=tq, heel=tloc,
                                          F_set=E("TF", 28.0), F_max=E("TFMAX", 46.0), v_free=0.02, v_press=E("TV", 0.02),
                                          seek_max=E("TSEEK", 0.25), hold_s=0.1, retract=0.04, timeout_s=40.0), lane="L",
                 after="L_reach"),
            Step("R_reach", r_reach, lane="R", after="L_reach", when=pressed),
        ]
        if E("LHS", 0.0):   # the pressing hand's digits stiffer (the index is ~1 N/mm soft: the thumb carried 80 % of the press)
            top.append(Step("L_stiff", RP.GroupStiff("L_hand", E("LHS", 0.0), lifted), lane="L_stiff", after="L_reach"))
        steps = [
            Step("L_reach", transport.steady_reach("L", CAN, ss, h=STEADY_H, az=L_AZ), lane="L"),
            Step("L_grasp", WrapGrasp("L", CAN, ss), lane="L", after="L_reach", overlap_s=0.15),
            Step("L_steady", Hold("L", CAN, ss, mass_kg=E("LM", 1.5), lose_s=1e6), lane="L_hand", after="L_grasp", until=lifted),
            Step("R_reach", r_reach, lane="R", after="L_reach", when=lambda c: st(c, "L_grasp") == "done" and can_still(c)),
            Step("R_lift", r_lift, lane="R", after="R_reach"),
            Step("L_release", Release("L", CAN, ss, back_off=0.04, up=0.02), lane="L", after="L_grasp", when=lifted),
            Step("L_home", Home("L", T=2.2, gate="L_release", **EXIT), lane="L", after="L_release", overlap_s=0.2),
            Step("R_wreach", Reach("R", goal=lambda c: wrap.wrist_for(c.scene.obj(CAN), region=(W_H, W_AZ)), shape=wrap,
                                   size=2 * can.radius_at(W_H), obj=CAN, trunk=bool(E("WTK", 1)), thumb_open_deg=E("RTO", 40),   # 20 -> 40: the thumb tip struck the free open can at the arrival (12 N, tilt 19 deg; 40: 6 deg)
                                   approach_v_max=E("WAV", 0.12), **({"T": E("WT", 0.0)} if E("WT", 0.0) else {}),
                                   **({"blend": E("WBL", 0.08)} if E("WBL", 0.08) != 0.08 else {}),
                                   **({"track": {"trunk_rate": math.radians(E("WTR", 0.0)), **({"trunk_acc": math.radians(E("WTA", 0.0))} if E("WTA", 0.0) else {})}} if E("WTR", 0.0) else {})), lane="R", after="R_lift",
                 when=lambda c: st(c, "L_release") in ("done", "failed")),
            Step("R_grasp", WrapGrasp("R", CAN, wrap), lane="R", after="R_wreach", overlap_s=0.15),
            Step("R_hold", Hold("R", CAN, wrap, mass_kg=MASS, lose_s=1e6), lane="R_hand", after="R_grasp", until=placed),
            Step("R_up", Lift("R", CAN, dz=0.05, T=0.7, trunk=True), lane="R", after="R_grasp"),
            Step("R_carry", _soft(Carry("R", CAN, goal=pre_goal, T=E("CT", 2.2), free_yaw=False, trunk=True), E("SOFTC", 1)), lane="R",
                 after="R_up", overlap_s=0.2),
            Step("R_pour", PL.TiltPour("R", CAN, LIP, lambda c: k, POUR_TILT, stop, lower_m=PRE_UP, raise_m=0.03,
                                       tilt_max_deg=POUR_MAX, rate_deg_s=E("RATE", 20.0), back_rate_deg_s=60.0,
                                       creep_deg_s=4.0, flow_min=E("FLOW", 40.0), trunk=True, hand_q=hq, nom=False),
                 lane="R", after="R_carry"),
            Step("R_back", Carry("R", CAN, goal=back_goal, T=2.2, free_yaw=False, trunk=True), lane="R", after="R_pour",
                 overlap_s=0.2),
            Step("R_place", Place("R", CAN, spot_xy=spot), lane="R", after="R_back", overlap_s=0.2),
            Step("R_release", Release("R", CAN, wrap, back_off=0.03, up=0.04), lane="R", after="R_place"),
            Step("R_home", (AC.home("R", gate="R_release", trunk=True, T=E("RHT", 1.6)) if E("JH", 1) else
                            Home("R", T=2.6, trunk=True, gate="R_release", trunk_ramp=True, **EXIT)), lane="R",
                 after="R_release", overlap_s=0.2),
        ]
        if E("MIR", 0):   # mirrored opening (can yaw 30, ring toward the left): R top press, L nail-side ring lift
            MY = -1.0
            tqR = top_q("R")
            twR = p0 + R0 @ np.array([E("TTX", -0.012), MY * E("TTY", 0.027), 0.1222])
            fwR = p0 + R0 @ np.array([E("TFX", 0.010), MY * E("TFY", -0.022), 0.1222])
            tPR, tlocR = top_pose(ctx, "R", tqR, twR, fwR, E("TTILT", 0.0))
            lpL, l_reach = ring_reach("L", lev, Q_TAB, fdir, modes=(RING_MODE,), yaws=RING_YAWS, tilts=RING_TILTS,
                                      trunk=bool(E("RTR", 0)), gap=RING_GAP, keep_out=ring_keep_outs(ctx, "L"))
            liftedL = lambda c: st(c, "L_lift") in ("done", "failed")   # noqa: E731
            pressedR = lambda c: PT.hand_force(c, "R", (CAN,)) >= E("TFOK", 20.0) and can_still(c)   # noqa: E731
            i = [x.name for x in steps].index("R_wreach")
            tail = []
            for x in steps[i:]:
                if x.name == "R_wreach":
                    x = Step("R_wreach", x.skill, lane="R", after="R_press")
                tail.append(x)
            steps = [
                Step("R_reach", TopReach("R", goal=lambda c: Pose(tPR.p + gap, tPR.R), shape=_FixShape(tqR, tPR.R), size=0.05,
                                         trunk=bool(E("RTT", 0)), standoff=0.04, lead=0.0, lift=0.02, obj=CAN), lane="R"),
                Step("R_press", PPR.PalmPress("R", 0.5 * (twR + fwR), (CAN,), liftedL, hand_q=tqR, heel=tlocR,
                                              F_set=E("TF", 28.0), F_max=E("TFMAX", 40.0), v_free=0.02, v_press=E("TV", 0.02),
                                              seek_max=E("TSEEK", 0.25), hold_s=0.1, retract=0.04, timeout_s=40.0), lane="R",
                     after="R_reach"),
                Step("L_reach", l_reach, lane="L", after="R_reach", when=pressedR),
                Step("L_lift", RingPush("L", lev, lpL, Q_TAB, (TAB,), done_q=TAB_DONE, F_set=F_SET, F_max=F_MAX,
                                        lead_max=LEAD_MAX, press_in=0.004, until=panel_open, hold_max_s=3.0,
                                        drop=0.02), lane="L", after="L_reach"),
                Step("L_home", Home("L", T=2.2, gate="L_lift", trunk=False, **EXIT), lane="L", after="L_lift", overlap_s=0.2),
            ] + tail
            return Plan(*steps)
        if E("TOP", 1):
            i = [x.name for x in steps].index("R_lift")
            steps = top + steps[i:]
            for x in steps:
                if x.name == "L_release":
                    steps.remove(x)
                    break
            for j, x in enumerate(steps):
                if x.name == "L_home":
                    steps[j] = Step("L_home", (AC.home("L", gate="L_press", T=E("LHT", 1.6)) if E("JH", 1) else
                                               Home("L", T=2.2, gate="L_press", trunk=False, **EXIT)), lane="L",
                                    after="L_press", overlap_s=0.2)
                if x.name == "R_wreach" and not E("SIT", 0):
                    steps[j] = Step("R_wreach", x.skill, lane="R", after="R_lift",
                                    when=lambda c: st(c, "L_press") in ("done", "failed"))
                elif x.name == "R_wreach":
                    steps[j] = Step("R_wreach", AC.boxed(x.skill, BOX), lane="R", after="R_ready")
            if E("SIT", 0):
                j = [x.name for x in steps].index("R_wreach")
                steps.insert(j, Step("R_ready", AC.reach("R", lambda c: wrap.wrist_for(c.scene.obj(CAN), region=(W_H, W_AZ), standoff=E("RDYB", 0.10)),
                                                         wrap.at(0.0), trunk=SIT, name="R_ready", v_peak=E("RDYV", 0.6), soft_mm=60.0, settle_s=0.05,
                                                         plan_kw={"idle": None}), lane="R", after="R_lift",
                                     when=lambda c: st(c, "L_off") in ("done", "failed")))
                j = [x.name for x in steps].index("L_home")   # the left hand first leaves the lid (trunk still), goes home once the trunk sits
                steps[j] = Step("L_home", AC.home("L", gate="L_off", T=E("LHT", 1.6)), lane="L", after="L_off",
                                when=lambda c: st(c, "R_ready") in ("done", "failed"))
                steps.insert(j, Step("L_off", AC.lift_off("L", tq, up=E("LOFF", 0.06), allow=(CAN, TAB, PANEL), T=E("LOFFT", 0.6)), lane="L",
                                     after="L_press"))
            if rc is not None:   # the left hand leaves the lid straight up, then holds / tilts the glass through the pour (no lap rest)
                j = [x.name for x in steps].index("L_home")
                poured = lambda c: st(c, "R_pour") in ("done", "failed")   # noqa: E731
                both = lambda c: st(c, "R_release") in ("done", "failed")   # noqa: E731
                steps[j:j + 1] = rc.steps(poured=poured, home_when=(both if E("GHW", 1) else None),
                                          final_when=((lambda c: st(c, os.environ.get("SP_GFWS", "R_wreach")) in ("done", "failed")) if E("GFW", 0) else None),
                                          pre=[Step("L_off", AC.lift_off("L", tq, up=E("LOFF", 0.06), allow=(CAN, TAB, PANEL), T=E("LOFFT", 0.6)),
                                                    lane="L", after="L_press")])
                if E("GFS", 0.0):   # the left final glass approach lands GFS m backed off (fingertip wrap as in an earlier dev run, not palm / thumb base)
                    for x in steps:
                        if x.name == "L_greach" and hasattr(x.skill, "goal"):
                            x.skill.goal = lambda c: rc._wrist(c, E("GFS", 0.0))
                if E("RHW", 1):   # the right home brings the trunk back: only after the left hand has let go of the glass (a dev run: the glass was dragged 86 mm)
                    for j, x in enumerate(steps):
                        if x.name == "R_home":
                            steps[j] = Step("R_home", x.skill, lane="R", after="R_release", overlap_s=0.2,
                                            when=lambda c: st(c, "L_grelease") in ("done", "failed"))
                t_ok = lambda c: rc.presented(c) or (st(c, "L_gtilt") == "active" and c.t - c.blackboard.setdefault("_t_gt", c.t) > rc.T_tilt + E("GWAIT", 1.0))   # noqa: E731
                for j, x in enumerate(steps):
                    if x.name == "R_pour":
                        steps[j] = Step("R_pour", x.skill, lane="R", after="R_carry", when=t_ok)
                    if x.name == "R_wreach" and E("GRW", 1):
                        steps[j] = Step("R_wreach", x.skill, lane="R", after=("R_pre" if (E("WPRE", 0.0) and E("ROFF", 0.05)) else "R_off" if E("ROFF", 0.05) else "R_lift"),
                                        when=(None if E("HOV", 0) else (lambda c: st(c, os.environ.get("SP_RWW", "L_off")) in ("done", "failed"))))
                    if x.name == "R_grasp" and E("HOV", 0) == 2:   # the grasp closes as the press lets go (dev runs: closing UNDER the press tipped the can)
                        steps[j] = Step("R_grasp", x.skill, lane="R", after="R_wreach", overlap_s=0.15, when=lambda c: st(c, "L_press") in ("done", "failed"))
                    if x.name == "R_wreach" and E("SEQ", 0):   # strictly one arm at a time while a reach is planned or a grasp closes: the right
                        # wrap starts once the left hand HOLDS the glass (Present keeps it in the world while the right arm moves the trunk)
                        steps[j] = Step("R_wreach", x.skill, lane="R", after="R_lift", when=lambda c: st(c, "L_ggrasp") in ("done", "failed"))
                    if x.name == "R_up" and E("UPG", 0):   # the can leaves the table once the left hand is off the lid and near the glass
                        steps[j] = Step("R_up", x.skill, lane="R", after="R_grasp", when=lambda c: st(c, os.environ.get("SP_UPW", "L_ggrasp")) in ("done", "failed"))
                if E("ROFF", 0.05):   # the right index leaves the lid straight up before the wrap reach (a dev run: the wrap Reach's departure tapped the
                    # can's top with Index4 3 N at 11.6 s: tilt 5.6 deg; an open can tips at ~0.7 N at its top)
                    j = [x.name for x in steps].index("R_wreach")
                    steps.insert(j, Step("R_off", AC.lift_off("R", hqR, up=E("ROFF", 0.05), allow=(CAN, TAB, PANEL), T=E("ROFFT", 0.5)), lane="R",
                                         after="R_lift"))
                    if E("WPRE", 0.0):   # then ONE planned path (can = obstacle) to the wrap pose backed off RPRE; the library Reach only makes
                        # the short final approach, once the left hand is away at the glass (dev runs: its thumb struck the free can 3-12 N)
                        steps.insert(j + 1, Step("R_pre", AC.reach("R", lambda c: wrap.wrist_for(c.scene.obj(CAN), region=(W_H, W_AZ), standoff=E("WPRE", 0.0)),
                                                                   wrap.at(0.0), allow=(), trunk="fixed", name="R_pre", v_peak=0.6, soft_mm=40.0,
                                                                   settle_s=0.05, plan_kw={"idle": None}), lane="R", after="R_off",
                                                 when=lambda c: st(c, "L_off") in ("done", "failed")))
            if E("PBF", 30.0):   # the pour pose (glass 22 cm deep, left of the midline, right hand) may lean further than the opening
                PBOX = AC.trunk_box(ctx, flex=E("PBF", 30.0), lat=E("PBL", 5.0), rot=E("TBR", 14.0))
                for x in steps:
                    if x.name == "R_carry":
                        AC.boxed(x.skill, PBOX)
            if not E("POUR", 1):   # the opening only (the pour chain after R_lift had not run in the earlier versions), both hands home
                i = [x.name for x in steps].index("R_wreach")
                steps = steps[:i] + [Step("R_home", (AC.home("R", gate="R_lift", trunk=True) if E("JH", 1) else
                                                     Home("R", T=2.6, trunk=True, gate="R_lift", trunk_ramp=True, **EXIT)), lane="R",
                                          after="R_lift", overlap_s=0.2)]
        return Plan(*steps)
