"""Reference plan: baby_bottle (ADL-027), 2026-11-24.

Chain (text.md): the left hand wraps the bottle's body and holds it on the table (grasp.Hold + transport.HoldOnSupport,
drink_water's re-screw hold); the right hand tripod-pinches the collar ring's skirt and turns it clockwise to its seat in
strokes (twist.TwistStrokes direction -1, the ring's angle from obs extra bottle_ring_phi); the right hand then picks the
cap by its rigid upper wall (sippy_cup's LidPP: _lib/pickplace.PinchPickPlace + repeated hover servo), sets it on the
ring and pushes it on in the grip until it is at its snapped height (CapPP._press_down; default BB_PIG=1. The
release + palm press route of sippy_cup, _lib/palmpress.PalmPress, is kept behind BB_PIG=0: a released cap tips over);
the left hand lets go; both hands go home (reach.Home, gated / finehand.JointHome).
STATUS: best full official run 40.02 (E1-E4); the cap snaps in the stage run BB_STAGE=capl.
Reads only info (constants), obs (object poses, contacts, extra) and ctx.kin.

Constants (each with its reason):
  RING_H -9 mm: tripod pads on the ring's skirt (ring frame z -16 .. +2.5 mm), under its snap bead (z -2 mm).
  CAP_DEPTH 8 mm: pads 8 mm under the cap's top, on its rigid wall (z 9.2 .. 44 mm), above its spring fingers.
  CAP_DROP 6 mm: set-down goal above the snapped height (rig: the cap rests ~6 mm up on the bead before the snap).
  F_SET / F_MAX 14 / 22 N: the cap snaps at 7-14 N (rig); C4 full credit <= 25 N.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hoigenbench.agents.adl import policy as _pol  # noqa: E402
from hoigenbench.agents.adl.plans import bottle_pour as BP  # noqa: E402
from hoigenbench.skills import events as EV  # noqa: E402
from hoigenbench.skills.executor import Plan, Retry, Skip, Step  # noqa: E402
from hoigenbench.skills.grasp import Hold, Release, WrapGrasp  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.pinch import PinchRelease, TripodPinch  # noqa: E402
from hoigenbench.skills.reach import Home, Reach  # noqa: E402
from hoigenbench.skills.transport import HoldOnSupport  # noqa: E402
from hoigenbench.skills.twist import TwistStrokes, stroke_start_az  # noqa: E402

from _lib import finehand as FH  # noqa: E402
from _lib import jointpath as JP  # noqa: E402
from _lib import level as LV  # noqa: E402
from _lib import palmpress as PM  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import press_turn as PT  # noqa: E402

BOT, RING, CAP = "bottle", "bottle_ring", "bottle_cap"


def E(k, d):
    return os.environ.get(k, d)       # DEV knobs (unset in the official run)


STAGE = E("BB_STAGE", "full")          # "cap": the cap steps alone (ring left loose) | "ring": stop after the ring
CAP_TRUNK = E("BB_CT", "1") == "1"
RING_H = float(E("BB_RH", "-0.009"))
HOLD_H = float(E("BB_HH", "0.06"))
HOLD_AZ = E("BB_HAZ", "-180")
WG_KW = json.loads(E("BB_WG", "{}"))
CAP_DEPTH = float(E("BB_CD", "0.008"))
CAP_DROP = float(E("BB_DROP", "0.006"))
PINCH_LOAD = float(E("BB_PL", "120"))
CAP_CX = float(E("BB_CX", "0.008"))
CAP_CAND, CAP_CY = E("BB_CAND", ""), float(E("BB_CY", "0.0"))   # "x": the pinch across the cap along world x (forearm from the body side)
GUARD_TRUNK = E("BB_GT", "0") == "1"
F_SET, F_MAX = float(E("BB_FS", "14")), float(E("BB_FM", "22"))
SCREW_KW = json.loads(E("BB_SCREW", '{"roll": true, "roll_gain_deg": 35}'))
TRI_TILT = E("BB_TILT", "")
L_TRUNK = E("BB_LT", "0") == "1"
L_WIDE = E("BB_LW", "1") == "1"
USE_HOLD = E("BB_UH", "1") == "1"
RREACH_KW = json.loads(E("BB_RR", '{"approach_v_max": 0.15, "thumb_open_deg": 20.0, "arrive_m": 0.005}'))
PINCH_X = json.loads(E("BB_PINCH", "{}"))
# the hold: the thumb at the regulator's full depth (drink_water's thumb_alpha 0.3 is for a palm-seated 0.5 kg bottle:
# here the thumb left the 52 g bottle at 22.6 s, d1), a squeeze floor, and the anticipatory brace while the ring is turned
HOLD_KW = json.loads(E("BB_HOLD", '{"thumb_alpha": 1.0, "alpha_min": 0.3, "brace_alpha": 0.6, "lose_s": 1.0}'))
TWIST_TRUNK = E("BB_TT", "0") == "1"
SEAT_DEG = float(E("BB_SEAT", "1.0"))
DWELL_S, SERVO_TOL_M, SERVO_N = 0.3, float(E("BB_STOL", "0.0012")), int(E("BB_SN", "6"))
LEVEL, LEVEL_TOL, LEVEL_MAX, LEVEL_GAIN = E("BB_LV", "1") == "1", float(E("BB_LVT", "1.5")), 20.0, float(E("BB_LVG", "1.0"))
PRESS_DEEP = 0.03
DIAG = E("BB_DIAG", "0") == "1"
# the servo's knots are solved WITHOUT range centering (w_center 3e-3 traded 4-11 mm of position for wrist range:
# DIAG2 base 4.2 mm / wc0 0.0 mm) and, in the low hover, without keep-outs (the push's end knot 30 mm under the
# set-down pose lies inside the bottle / ring / left-hand keep-outs: 29 mm; it is never reached, the cap stops)
PLACE_WC0 = E("BB_WC0", "1") == "1"
# the cap's yaw to the ring is turned to the nearest multiple of 22.5 deg in the hover (the snapped cap's finger
# spread at rest is 1.2-2.6 deg there and 4.1-4.8 deg at 7.5-15 deg; the rubric's limit is 5)
YAW_ALIGN, YAW_STEP, YAW_TOL = E("BB_YAW", "1") == "1", 22.5, float(E("BB_YAWT", "2.0"))
# the descent stops and the servo runs again when the cap is more than GATE_M off the ring's axis before it meets the bead
PRESS_SERVO, PRESS_STEP = E("BB_PS", "1") == "1", 0.0005
GATE2_M, V_DOWN2 = float(E("BB_GATE2", "0.0006")), float(E("BB_VD2", "0.015"))
# "trunk": the upper arm kept off the chest in the cap's IK (b3 / c0: Right Arm-Chest > 50 N for 12 s; c1: 0.1 s)
CAP_KO = json.loads(E("BB_KO", '{"containers": "exact", "trunk": true}'))
REL_MEAS = E("BB_RM", "1") == "1"
PRESS_GATE_M, PRESS_UNLOAD_N = float(E("BB_PGM", "0.00035")), float(E("BB_PUN", "3.0"))
PRESS_LEVEL_DEG, PRESS_LEVEL_GAIN = 0.4, float(E("BB_PLG", "0.4"))
R_HOME = E("BB_RHOME", "home")
GATE_M, GATE_N, SERVO_TOL2_M = float(E("BB_GATE", "0.001")), int(E("BB_GN", "5")), float(E("BB_STOL2", "0.0004"))
HOVER2, SERVO_TOL1_M = float(E("BB_HOV2", "0.010")), 0.003
HOVER, V_DOWN = float(E("BB_HOV", "0.045")), 0.04      # the cap comes in over the nipple (top 31 mm above the ring)
SNAP_DZ, SNAP_XY, SNAP_HOLD_S = 0.0008, 0.0015, 0.1
EXIT = {"withdraw": "up", "v_max": 0.7, "a_max": 4.0, "trunk_ramp": True, "nom_blend": True}
HOME_KW = json.loads(E("BB_HKW", "{}"))      # DEV: overrides for both Homes
L_HOME_SPLIT = E("BB_LHS", "0") == "1"   # DEV: L Home without the trunk, then the trunk back in joint space
# the first R reach goes out and forward, not straight up along the trunk (Arm-Chest 107 N -> ForeArm-Hips 31 N)
RR_T, RR_VIA = float(E("BB_RRT", "0")), json.loads(E("BB_RRV", "[0.17, -0.12, 0.95]"))
# homes by retracing each arm's first way out: reach.Home's via pulled the hand to the chest and
# lowered it along the trunk, where the per-tick IK flipped (75-343 N on the trunk in 9 variants)
RETRACE = E("BB_RET", "1") == "1"
RET_T = json.loads(E("BB_RETT", '{"L": 3.0, "R": 3.5}'))
# newest samples dropped: the R tripod came down on the ring from above (the palm on the cap would sweep it: a1 knocked
# the bottle over); R lifts off the cap first, while L lets go
RET_SKIP, RET_LIFT = json.loads(E("BB_RETS", '{"L": 3, "R": 8}')), float(E("BB_RETL", "0.05"))
RET_EVERY, RET_N = float(E("BB_RETE", "0.125")), int(E("BB_RETN", "14"))


def consts(ctx) -> dict:
    C = ctx.info["constants"]["objects"]
    return {"cap_z": float(C[CAP]["snap"]["cap_z_in_ring"]), "cap_h": float(ctx.scene.obj(CAP).height),
            "cap_r": float(ctx.scene.obj(CAP).radius), "run_torque": float(C[BOT]["thread"]["running_torque"])}


def phi_deg(ctx) -> float:
    return math.degrees(float(ctx.obs["extra"][f"{BOT}_ring_phi"]))


def ring_done(ctx) -> bool:
    return phi_deg(ctx) <= SEAT_DEG


# ---- the cap: pick by its upper wall, set on the ring, press --------------------------------------------------------
def cap_pinch(ctx) -> list:
    g = consts(ctx)
    o = ctx.scene.obj(CAP)
    R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    # CAP_CX along the finger row (world x here): the closing thumb slides the round cap along the row until only the
    # middle finger opposes it (r1: index 20 mm off the wall, a 2-pad pivot, the cap hangs 13 deg tilted)
    c = p + R @ np.array([CAP_CX, 0.0, g["cap_h"] - CAP_DEPTH])
    w = 2.0 * g["cap_r"]
    out = [{"c": c, "u": R[:, 1].copy(), "a": np.array([0.0, 0.0, -1.0]), "w": w, "fingers": 2}]
    cx = p + R @ np.array([0.0, CAP_CY, g["cap_h"] - CAP_DEPTH])
    for t in (30.0, 15.0, 0.0):
        a = np.radians(t)
        out.append({"c": cx, "u": R[:, 0].copy(), "a": R @ np.array([0.0, np.sin(a), -np.cos(a)]), "w": w, "fingers": 2})
    return out[1:] if CAP_CAND == "x" else out


def cap_goal(ctx) -> Pose:
    g = consts(ctx)
    r = ctx.scene.obj(RING)
    Rr, pr = np.asarray(r.R, float), np.asarray(r.pos, float)
    return Pose(pr + Rr @ np.array([0.0, 0.0, g["cap_z"] + CAP_DROP]), np.asarray(ctx.scene.obj(CAP).R, float).copy())


def snapped(ctx) -> bool:
    g = consts(ctx)
    r, c = ctx.scene.obj(RING), ctx.scene.obj(CAP)
    rel = np.asarray(r.R, float).T @ (np.asarray(c.pos, float) - np.asarray(r.pos, float))
    return abs(rel[2] - g["cap_z"]) <= SNAP_DZ and float(np.hypot(rel[0], rel[1])) <= SNAP_XY


def snapped_held(ctx) -> bool:
    bb = ctx.blackboard
    if not snapped(ctx):
        bb["bb_snap_t0"] = None
        return False
    if bb.get("bb_snap_t0") is None:
        bb["bb_snap_t0"] = ctx.t
    return ctx.t - bb["bb_snap_t0"] >= SNAP_HOLD_S


def press_hand() -> dict:
    q = PM.flat_q("R")
    q.update({"R_thumb_cmc_flex": 0.1, "R_thumb_cmc_abd": 0.0, "R_thumb_cmc_opp": 0.0, "R_thumb_mcp_flex": 0.1,
              "R_thumb_ip_flex": 0.1})
    return q


def cap_top(ctx):
    o = ctx.scene.obj(CAP)
    return np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([0.0, 0.0, consts(ctx)["cap_h"]])


PRESS_IN_GRIP = E("BB_PIG", "1") == "1"
CAP_PRE, CAP_PRE_T, CAP_PRE_TRUNK = E("BB_PRE", "0") == "1", float(E("BB_PRET", "1.2")), E("BB_PRETR", "1") == "1"
PRESS_GRIP, V_PRESS, PRESS_PAST = float(E("BB_PGR", "1.0")), float(E("BB_VPR", "0.015")), float(E("BB_PP", "0.04"))
PRESS_TILT = float(E("BB_PT", "45"))
PRESS_GAP = float(E("BB_PG", "0.03"))
PRESS_HEAD = tuple(float(x) for x in E("BB_PH", "-1,2,0").split(","))   # the forearm from the right shoulder to the midline
PRESS_YAWS = tuple(float(x) for x in E("BB_PY", "0,-10,10,-20,20,30").split(","))


def press_plan(ctx):
    bb = ctx.blackboard
    if "bb_pplan" not in bb:
        bb["bb_pplan"] = PM.plan(ctx, "R", cap_top(ctx), heading=PRESS_HEAD, yaws=PRESS_YAWS, tilt=PRESS_TILT,
                                 gap=PRESS_GAP, hand_q=press_hand())
        ctx.mark(event="bb_press_plan", err_mm=round(bb["bb_pplan"]["err"] * 1e3, 1), yaw=bb["bb_pplan"]["yaw"])
    return bb["bb_pplan"]


class CapPP(PP.PinchPickPlace):
    """sippy_cup's LidPP: PinchPickPlace with the hover servo repeated until the cap hangs within SERVO_TOL_M of the
    hover goal over the ring (at most SERVO_N passes)."""

    def _err(self, ctx):
        # the goal from the ring's pose NOW (the held bottle drifts a few mm while the cap is carried: j1 ended 4.4 mm off
        # the ring although the servo read 3 mm against the plan-time goal)
        o = ctx.scene.obj(self.obj)
        return (np.asarray(cap_goal(ctx).p, float) + np.array([0.0, 0.0, self.hover])) - np.asarray(o.pos, float)

    def _level(self, ctx):
        """(tilt deg of the cap's axis against the ring's, the world rotation that takes it there): _lib/level.py."""
        return LV.level_rotation(np.asarray(ctx.scene.obj(self.obj).R, float)[:, 2],
                                 np.asarray(ctx.scene.obj(RING).R, float)[:, 2], LEVEL_MAX, LEVEL_GAIN)

    def _ik(self, ctx, pose, hand_q, restart):
        if not getattr(self, "_place_ik", False):
            return super()._ik(ctx, pose, hand_q, restart)
        kin = ctx.kin
        ko = [] if getattr(self, "stage2", False) else kin.default_keep_outs(ctx.scene, self.side, grasp=self.obj,
                                                                              **self.keep_out_kw)
        names = [n for n in kin.actuator_names if (n.startswith(self.side + "_") and not PP._is_hand(n))
                 or n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
        held = kin.get(names) if self.trunk else {}
        # low hover: arm only (a trunk re-solve per pass moved the cap +-3 mm between passes, b2)
        sol = kin.solve(self.side, pose, trunk=self.trunk and not getattr(self, "stage2", False), keep_out=ko, hand_q=hand_q, iters=200, restarts=False,
                        w_center=0.0)
        other = "L_" if self.side == "R" else "R_"
        q = {k: float(v) for k, v in sol.targets.items() if not k.startswith(other) and not PP._is_hand(k)}
        return sol, {**held, **q}

    def _yaw(self, ctx):
        """(the cap's yaw to the ring minus the nearest multiple of YAW_STEP, deg; the world rotation that removes it)."""
        Rr, Rc = np.asarray(ctx.scene.obj(RING).R, float), np.asarray(ctx.scene.obj(self.obj).R, float)
        M = Rr.T @ Rc
        d = (math.degrees(math.atan2(M[1, 0], M[0, 0])) + 0.5 * YAW_STEP) % YAW_STEP - 0.5 * YAW_STEP
        return d, FH.rot_about(Rr[:, 2], -math.radians(d))

    def _diag(self, ctx, poses):
        """DEV (BB_DIAG=1): which keep-out binds the place knots (IK error per keep-out left out)."""
        k = ctx.kin
        ko = k.default_keep_outs(ctx.scene, self.side, grasp=self.obj, **self.keep_out_kw)
        names = [getattr(x, "name", "") for x in ko]
        var = {"all": ko, "none": []}
        for n in names:
            var["-" + n] = [x for x in ko if getattr(x, "name", "") != n]
        for tr in (True, False):
            for tag, kk in var.items():
                k.sync(ctx.obs["mj_qpos"])
                k.set_commanded(ctx.cmd.targets)
                row = []
                for P in poses:
                    sol = k.solve(self.side, P, trunk=tr, keep_out=kk, hand_q=self.q_grip, iters=200, restarts=False,
                                  w_center=3e-3)
                    row.append(f"{int(sol.ok)}/{sol.pos_err_m * 1e3:.1f}")
                print("DIAG", int(tr), tag, row, str(getattr(sol, "note", ""))[:200], flush=True)
        for tag, kw in (("base", {}), ("wc0", {"w_center": 0.0}), ("tol1", {"tol_pos": 0.001}), ("mar2", {"margin_deg": 2.0}),
                        ("it600", {"iters": 600}), ("wc0tol1", {"w_center": 0.0, "tol_pos": 0.001}),
                        ("tr_wc0tol1", {"w_center": 0.0, "tol_pos": 0.001, "trunk": True, "w_trunk": 3e-4})):
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(ctx.cmd.targets)
            row = []
            for P in poses:
                sol = k.solve(self.side, P, **{"trunk": False, "keep_out": [], "hand_q": self.q_grip, "iters": 200,
                                               "restarts": False, "w_center": 3e-3, **kw})
                sm = sol.summary()
                row.append(f"{int(sol.ok)}/{sol.pos_err_m * 1e3:.1f} mar {sm['min_margin_deg']:.0f} {min(sol.margins, key=sol.margins.get) if sol.margins else ''}")
            print("DIAG2", tag, row, flush=True)
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)

    def step(self, ctx):
        ph0 = self.phase
        if ph0 == "dwell":
            self._arm(ctx, [self.q_hov2[n] for n in self.names])
            self._grip(ctx)
            if ctx.t - self.t_dw >= DWELL_S:
                e = self._err(ctx)
                tilt, dR = self._level(ctx)
                yaw, dRy = self._yaw(ctx) if YAW_ALIGN else (0.0, np.eye(3))
                st2 = getattr(self, "stage2", False)
                need = (float(np.hypot(e[0], e[1])) > (SERVO_TOL2_M if st2 or HOVER2 <= 0 else SERVO_TOL1_M)
                        or tilt > LEVEL_TOL or abs(yaw) > YAW_TOL)
                if not need and not st2 and HOVER2 > 0:
                    # second hover just above the bead (the cap now round the nipple): the joint-space descent from
                    # the high hover drifted 3-9 mm sideways (u1, u2), and the bead takes ~1 mm
                    self.stage2, self.hover, self.n_srv, need = True, HOVER2, 0, True
                    ctx.mark(skill=self.name, event="hover2", err_mm=np.round(e * 1e3, 1).tolist())
                if need and self.n_srv < SERVO_N:
                    Wh, Wd = self.poses[3], self.poses[4]
                    if getattr(self, "stage2", False):
                        Wh = Pose(Wd.p + np.array([0.0, 0.0, self.hover]), Wd.R)
                    Rc = getattr(self, "Rc", np.eye(3))
                    if not (LEVEL and tilt > LEVEL_TOL):
                        dR = np.eye(3)
                    if abs(yaw) > YAW_TOL:
                        dR = dRy @ dR
                    if (LEVEL and tilt > LEVEL_TOL) or abs(yaw) > YAW_TOL:
                        # the hand turns about the cap (the pinch rarely holds the cap level: s1 17 deg, and a tilted
                        # cap jams on the bead): the wrist pose is rotated by dR about the cap's centre
                        c = np.asarray(ctx.scene.obj(self.obj).pos, float)
                        pw = Wh.p + self.E
                        self.E = c + dR @ (pw - c) - Wh.p
                        Rc = dR @ Rc
                    self.Rc = Rc
                    self.E = self.E + e
                    if getattr(self, "stage2", False):     # the press's end knot 30 mm under the set-down pose: the push
                        Wd = Pose(Wd.p - np.array([0.0, 0.0, PRESS_DEEP]), Wd.R)    # interpolates, it does not extrapolate
                    self._place_ik = PLACE_WC0
                    if DIAG and getattr(self, "stage2", False) and self.n_srv == 0:
                        self._diag(ctx, [Pose(Wh.p + self.E, Rc @ Wh.R), Pose(Wd.p + self.E, Rc @ Wd.R)])
                    c2, _, _ = self._chain(ctx, [Pose(Wh.p + self.E, Rc @ Wh.R), Pose(Wd.p + self.E, Rc @ Wd.R)],
                                           [self.q_grip, self.q_grip])
                    self._place_ik = False
                    self.q_hov, (self.q_hov2, self.q_down) = self.q_hov2, (c2[0], c2[1])
                    self.n_srv += 1
                    ctx.mark(skill=self.name, event="servo", err_mm=np.round(e * 1e3, 1).tolist(), n=self.n_srv,
                             tilt=round(tilt, 1), yaw=round(yaw, 1), ik=getattr(self, "_errs", None))
                    self.phase, self.t0 = "servo", ctx.t
                else:
                    ctx.mark(skill=self.name, event="servo_ok", err_mm=np.round(e * 1e3, 1).tolist(), n=self.n_srv)
                    self.phase, self.t0, self.zd = "down", ctx.t, 0.0
            return PP.Status.RUNNING
        if ph0 == "down" and PRESS_IN_GRIP:
            return self._press_down(ctx)
        st = super().step(ctx)
        if ph0 == "carry" and self.phase == "servo":
            self.E, self.n_srv = self._err(ctx), 1
        if ph0 == "servo" and self.phase == "down":
            self.phase, self.t_dw = "dwell", ctx.t
        return st


def _press_down(self, ctx):
    """PinchPickPlace's guarded descent, continued in the grip until the cap is snapped (a cap let go on the
    ring's bead, 4 mm above its snap, tipped over by itself within 0.6 s, tilt 33 deg, before any press could come):
    the pads tighten to PRESS_GRIP x the lift's grip when the cap meets the ring, the descent slows to V_PRESS, and
    the hand opens when the cap sits at its snapped height (snapped_held) or the descent is PRESS_PAST m under the
    plan's set-down height. The push is the pads' friction on the cap's wall (people push a snap cap on by its sides)."""
    import hoigenbench.skills.motion as _M
    from _lib.pickplace import support_force_ext
    from hoigenbench.skills.reach import commanded
    t = ctx.t
    bb = ctx.blackboard
    Fs = support_force_ext(ctx, self.obj)
    e = self._err(ctx)
    exy = float(np.hypot(e[0], e[1]))
    left = self.hover - self.zd
    touch = Fs > 0.3 and not bb.get("bb_met")
    if (not bb.get("bb_met") and exy > (GATE2_M if touch else GATE_M) and (touch or (left > 0.002 and self.zd > 0.002))
            and getattr(self, "n_gate", 0) < GATE_N and getattr(self, "stage2", False)):
        # off centre before the bead, or when the cap first touches it (still unloaded): stop here and let the hover
        # servo centre the cap again at this height (a cap pressed 2.5 mm off centre jams at 18 N, b2)
        f = self.zd / max(self.hover + PRESS_DEEP, 1e-3)
        self.q_hov2 = {n: self.q_hov2[n] + f * (self.q_down[n] - self.q_hov2[n]) for n in self.names}
        self.n_gate, self.hover, self.n_srv = getattr(self, "n_gate", 0) + 1, left, 0
        self.phase, self.t_dw = "dwell", t
        ctx.mark(skill=self.name, event="gate", exy_mm=round(exy * 1e3, 2), left_mm=round(left * 1e3, 1), n=self.n_gate,
                 touch=bool(touch))
        return PP.Status.RUNNING
    if touch:
        bb["bb_met"], bb["bb_zd_met"] = True, self.zd
        self.grip_load = self.grip_load * PRESS_GRIP
        ctx.mark(skill=self.name, event="met", support_N=round(Fs, 2), z_mm=round(self.zd * 1e3, 1),
                 exy_mm=round(float(np.hypot(*self._err(ctx)[:2])) * 1e3, 2), tilt=round(self._level(ctx)[0], 1),
                 yaw=round(self._yaw(ctx)[0], 1))
    v = V_PRESS if bb.get("bb_met") else (V_DOWN2 if getattr(self, "stage2", False) else self.v_down)
    if bb.get("bb_met") and exy > PRESS_GATE_M:
        # the push goes on only while the cap is centred (c1: 0.6 mm off the axis did not snap at 18 N; b3 / c0: 0.3 mm
        # snapped at 11 N); off centre the load is taken off (the cap slides on the bead only when unloaded) while the
        # press servo below moves the hand over the axis
        v = -V_PRESS if (Fs > PRESS_UNLOAD_N and self.zd > bb.get("bb_zd_met", 0.0)) else 0.0
        bb["bb_gate_s"] = bb.get("bb_gate_s", 0.0) + ctx.dt
    if PRESS_SERVO and getattr(self, "stage2", False) and t - getattr(self, "t_ps", -1.0) >= 0.1:
        # the push stays over the ring's axis: every 0.1 s the two knots are moved by half the measured offset (at most
        # 0.5 mm; b1: the open-loop push slid the cap 7 mm sideways on the bead while the arm gave way under the load)
        self.t_ps = t
        st = 0.5 * e[:2]
        n = float(np.linalg.norm(st))
        self.E = self.E + np.array([*(st if n <= PRESS_STEP else st * (PRESS_STEP / n)), 0.0])
        Wd, Rc = self.poses[4], getattr(self, "Rc", np.eye(3))
        tilt, _ = self._level(ctx)
        if LEVEL and tilt > PRESS_LEVEL_DEG:
            # ... and level: under the load the hand pitched the cap 0.6 -> 6.5 deg in 7 s and it jammed at 18 N (d1)
            _, dR = LV.level_rotation(np.asarray(ctx.scene.obj(self.obj).R, float)[:, 2],
                                      np.asarray(ctx.scene.obj(RING).R, float)[:, 2], 1.0, PRESS_LEVEL_GAIN)
            c, ph = np.asarray(ctx.scene.obj(self.obj).pos, float), Wd.p + np.array([0.0, 0.0, self.hover])
            self.E = c + dR @ (ph + self.E - c) - ph
            Rc = self.Rc = dR @ Rc
        self._place_ik = PLACE_WC0
        c2, _, _ = self._chain(ctx, [Pose(Wd.p + np.array([0.0, 0.0, self.hover]) + self.E, Rc @ Wd.R),
                                     Pose(Wd.p - np.array([0.0, 0.0, PRESS_DEEP]) + self.E, Rc @ Wd.R)],
                               [self.q_grip, self.q_grip])
        self._place_ik = False
        self.q_hov2, self.q_down = c2[0], c2[1]
    self.zd += v * ctx.dt * _M.minjerk(min(1.0, (t - self.t0) / 0.25))
    f = self.zd / max(self.hover + (PRESS_DEEP if getattr(self, "stage2", False) else 0.0), 1e-3)
    self._arm(ctx, [self.q_hov2[n] + f * (self.q_down[n] - self.q_hov2[n]) for n in self.names])
    self._grip(ctx)
    bb["bb_press_peak"] = max(bb.get("bb_press_peak", 0.0), Fs)
    if snapped_held(ctx) or self.zd > self.hover + PRESS_PAST:
        ctx.mark(skill=self.name, event="touch", support_N=round(Fs, 2), f=round(f, 2), snapped=snapped(ctx),
                 peak_N=round(bb["bb_press_peak"], 1), gated_s=round(bb.get("bb_gate_s", 0.0), 2))
        self.phase, self.t0, self.f_end = "open", t, f
        self.h_rel = commanded(ctx, list(self.q_open))
    return PP.Status.RUNNING


CapPP._press_down = _press_down


def cap_steps(after=None, when=None) -> list:
    pp = CapPP("R", CAP, grasp=cap_pinch, goal=cap_goal, tip=False, grip_load=PINCH_LOAD, k_grip=6e-3,
               open_margin=float(E("BB_OM", "0.04")), hover=HOVER, seek={"stop": 0.03, "v": 0.04}, v_down=V_DOWN, retreat=0.06,
               trunk=CAP_TRUNK, keep_out_kw=CAP_KO, timeout_s=30.0,
               effort=(float(E("BB_EFF", "1.0")) or None))
    capstep = Step("R_cappp", pp, lane="R", after=after, overlap_s=float(E("BB_COV", "0.2")) if after else 0.0, when=when)
    if PRESS_IN_GRIP:
        return [capstep]
    return [
        capstep,
        Step("R_preach", JP.JointPathReach("R", PM.reach_target(press_plan), T=1.0, vias=((0.0, -0.02, 0.06),),
                                           pre=(0.0, -0.02, 0.02)), lane="R", after="R_cappp",
             when=BP.step_is("R_cappp", "done")),
        Step("R_press", PM.PalmPress("R", cap_top, (CAP,), snapped_held, hand_q=press_hand(), F_touch=0.8, F_set=F_SET,
                                     F_max=F_MAX, v_free=0.035, v_press=float(E("BB_VP", "0.02")),
                                     seek_max=float(E("BB_SM", "0.16")), axis_max=0.012, hold_s=0.35, retract=0.04,
                                     retract_T=0.6, timeout_s=8.0, fk="commanded"), lane="R", after="R_preach"),
    ]


LAST_CAP = "R_cappp" if PRESS_IN_GRIP else "R_press"


class LightWrap(WrapGrasp):
    """WrapGrasp that also accepts, once its closure has run, the thumb opposing >= 2 long fingers (>= 0.5 N each,
    held 0.3 s): the 52 g bottle is pushed a few mm off the palm by the closing digits, and the text asks for 'the
    fingers on one side and the thumb on the other' (the rubric's grasp), not for a palm seat."""

    def step(self, ctx):
        from hoigenbench.skills.context import Status
        from hoigenbench.skills.grasp import grasp_links
        st = super().step(ctx)
        if st == Status.DONE:
            return st
        g5 = grasp_links(ctx, self.side, self.obj, min_N=0.5)
        light = ("thumb" in g5 and sum(f in g5 for f in ("index", "middle", "ring", "little")) >= 2
                 and ctx.scene.obj(self.obj).tilt_deg < 20.0)
        tc = getattr(self, "t_close", None)
        closed = tc is not None and ctx.t - tc >= self.close_T        # the closure has run its course
        self._lt0 = (getattr(self, "_lt0", None) or ctx.t) if (light and closed) else None
        if light and (st == Status.FAILED or (self._lt0 is not None and ctx.t - self._lt0 >= 0.3)):
            self._capture(ctx, palm=False)
            return Status.DONE
        return st


class MeasuredRelease(Release):
    """Release whose wrist track starts at the MEASURED wrist: HoldOnSupport's force servo leaves the arm's
    command ~27 mm under the hand, so the plain Release let the opening hand drop 27 mm down the bottle and its
    withdrawal squeezed the 52 g bottle out between index and thumb (flung 4 cm, fell over)."""

    def start(self, ctx):
        import hoigenbench.skills.motion as _M
        from hoigenbench.skills.reach import ArmDriver
        super().start(ctx)
        if not REL_MEAS:
            return
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        W = k.wrist(self.side)
        drv = ArmDriver.of(ctx, self.side)
        pc = np.asarray(drv.track.p_end, float).copy()
        drv.track = _M.PoseTrack(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())
        ctx.mark(event="bb_rel_meas", d_mm=np.round((np.asarray(W.p, float) - pc) * 1e3, 1).tolist())


def ko_drop(step, drop) -> None:
    """sippy_cup's ko_probe: the reach's keep-outs named in `drop` are left out. Here the ring's skirt hangs 16 mm down
    round the bottle's neck, so the tripod pads on the skirt are INSIDE reach.trim_under's capsule of the bottle under
    the target (bottle_under: made for a cap that sits on top of its bottle); the reach stopped 17-31 mm short (c2)."""
    from hoigenbench.skills.reach import ArmDriver
    inner = step.skill.__dict__.get("_s", step.skill)
    orig = inner.start

    def start(ctx):
        orig(ctx)
        ko = list(inner._ko or [])
        inner._ko = [k for k in ko if getattr(k, "name", "") not in drop]
        ArmDriver.of(ctx, inner.side).keep_out = inner._ko
        ctx.mark(event="bb_ko", step=step.name, names=[getattr(k, "name", "") for k in ko], drop=list(drop))
    inner.start = start


def record(step, rec) -> None:
    """The step's arm joints, measured every 0.25 s, into rec (a Reach has no gate hook): first run of the step only."""
    inner = step.skill.__dict__.get("_s", step.skill)
    o_start, o_step = inner.start, inner.step
    n = [0]

    def start(ctx):
        n[0] += 1
        o_start(ctx)

    def stepf(ctx):
        if n[0] <= 1:
            rec.gate(ctx)
        return o_step(ctx)
    inner.start, inner.step = start, stepf


def lift_knot(side, dz):
    def f(ctx):
        hn = FH.hand_names(ctx.info, side)
        cur = dict(FH.commanded(ctx, FH.arm_names(ctx.info, side) + hn))
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        W = k.wrist(side)
        sol = FH.solve(ctx, side, Pose(np.asarray(W.p, float) + np.array([0.0, 0.0, dz]), np.asarray(W.R, float)),
                       {n: cur[n] for n in hn}, None)
        k.sync(ctx.obs["mj_qpos"])
        ctx.mark(event="bb_ret_lift", side=side, err_mm=round(1e3 * float(sol.pos_err_m), 1))
        return [dict(cur, **({n: v for n, v in FH.arm_q(sol, side).items() if n in cur} if sol.pos_err_m < 0.01 else {}))]
    return f


def retrace_knots(side, rec, trunk=False):
    """The recorded way out backwards, then the start posture. Fingers: half way to the rest curl at the first knot,
    at it from the second (open fingers cut the table edge by 10-32 mm). trunk=True (one arm only): the trunk's
    lean from the cap's place goes back over the first two knots; the same arm joints on a leaned trunk put the hand
    3-7 cm lower and further forward than recorded (hand and forearm on the table, 46-57 N)."""
    def f(ctx):
        from hoigenbench.skills.kin import TRUNK
        init = ctx.info["init_targets"]
        iv = lambda nm: float(init[nm] if isinstance(init, dict) else init[ctx.cmd.index[nm]])
        hn = FH.hand_names(ctx.info, side)
        rest, cur = {nm: iv(nm) for nm in hn}, dict(FH.commanded(ctx, hn))
        ks = rec.knots(hand_q=rest, skip_last=int(RET_SKIP[side]))(ctx)
        if len(ks) > 1:
            ks[0] = dict(ks[0], **{nm: 0.5 * (cur[nm] + rest[nm]) for nm in hn})
        if trunk:
            tq = dict(FH.commanded(ctx, list(TRUNK)))
            for i, kq in enumerate(ks):
                w = 0.6 if (i == 0 and len(ks) > 2) else 1.0
                ks[i] = dict(kq, **{nm: tq[nm] + w * (iv(nm) - tq[nm]) for nm in TRUNK})
        return ks
    return f


def step_over(name):
    return lambda c: c.blackboard.get("steps", {}).get(name) in ("done", "skipped", "failed")


class Policy(_pol.PlanPolicy):
    def build(self, info, ctx):
        sc = ctx.scene
        bot = sc.obj(BOT)
        hL, hR = ctx.hands["L"], ctx.hands["R"]
        if STAGE == "cap":
            return Plan(*cap_steps(), Step("R_home", FH.JointHome("R", T=2.5, trunk=True), lane="R", after="R_press"))
        wrap = hL.shape("wrap", radius=bot.radius_at(HOLD_H), obj=bot, thumb="body")
        tripod = hR.shape("tripod", radius=float(info["constants"]["objects"][RING]["radius"]), h=RING_H,
                          **({"axis_tilt_deg": float(TRI_TILT)} if TRI_TILT else {}))
        haz = float(HOLD_AZ) if HOLD_AZ else None
        l_goal = lambda c: wrap.wrist_for(c.scene.obj(BOT), region=(HOLD_H, haz))
        wrap_app, l_open = wrap, 20.0
        if L_WIDE:
            # bottle_pour's l_wide (W's wide approach preshape, its straight-in angle chosen from the digits' swept
            # clearance): with the plain preshape the open thumb swept the 52 g bottle 45 mm aside in the reach (i1)
            from hoigenbench.grasp.families.power import choose_wide_shape
            wrap_app, rep = choose_wide_shape(ctx, "L", wrap, l_goal, BOT, approach_degs=(15.0, 30.0, 40.0),
                                              approach_up=0.015)
            l_open = 0.0
            ctx.mark(event="bb_wide", rep=str(rep)[:300])
        tq = consts(ctx)["run_torque"]
        # drink_water's seated re-screw arguments (bottle_pour TAIL_ARGS u3c10: fast re-grip cycle, homing on the measured
        # hand, a two-digit re-grip accepted) without its seat window; the ring's angle / seat / torque from this scene
        base = {k: v for k, v in BP.TAIL_ARGS["u3c10"]["screw_kw"].items() if k not in ("window_key", "use_live")}
        screw_kw = {**base, "n_strokes": 6, "mate": BOT, "trunk": TWIST_TRUNK, "remaining_fn": phi_deg,
                    "done_fn": ring_done, "torque_fn": lambda c: 2.0 * tq, "max_strokes": 24, "timeout_s": 40.0,
                    **SCREW_KW}
        pinch_kw = {"F_tip_N": 1.0, "touch_hold": True, "k_force": 0.6, "window_s": 3.0, "seek_through_N": 2.0,
                    "timeout_s": 5.0, "center": True, "min_tips": 2, "home_ki": 4.0, **PINCH_X}

        def ring_az(c):
            return stroke_start_az(c, "R", RING, tripod, mate=BOT, direction=-1, trunk=TWIST_TRUNK)

        hold_end = step_over(LAST_CAP) if STAGE in ("full", "capl") else step_over("R_release")
        steps = [
            Step("L_reach", Reach("L", goal=l_goal, shape=wrap_app,
                                  size=2 * bot.radius_at(HOLD_H), trunk=L_TRUNK, obj=BOT, thumb_open_deg=l_open,
                                  approach_up=0.015, upper_margin=0.01, approach_v_max=0.15), lane="L",
                 on_fail=Retry("L_reach", max=1)),
            Step("L_grasp", LightWrap("L", BOT, wrap_app, grip=0.5, **WG_KW), lane="L", after="L_reach", overlap_s=0.15,
                 on_fail=Retry("L_reach", max=1)),
            *((Step("L_hold", Hold("L", BOT, wrap, mass_kg=bot.mass, **HOLD_KW), lane="L_hand", after="L_grasp",
                    until=hold_end, guard_trunk=GUARD_TRUNK, on_fail=Skip()),) if USE_HOLD else ()),
            Step("L_hold_table", HoldOnSupport("L", BOT), lane="L", after="L_grasp", until=hold_end),
            Step("R_reach_ring", Reach("R", goal=lambda c: tripod.wrist_for(c.scene.obj(RING), region=(RING_H, ring_az(c))),
                                       shape=tripod, size=2 * tripod.radius, obj=RING, other_arm_clear=0.005,
                                       stiff_arrive=1.0, upper_margin=0.01, retry_branch=True,
                                       **({"T": RR_T} if RR_T else {}), **({"via": RR_VIA} if RR_VIA else {}), **RREACH_KW),
                 lane="R", when=BP.step_is("L_grasp", "done"), on_fail=Retry("R_reach_ring", max=2)),
            Step("R_pinch_ring", TripodPinch("R", RING, tripod, **pinch_kw), lane="R", after="R_reach_ring",
                 on_fail=Retry("R_reach_ring", max=2)),
            Step("R_screw", TwistStrokes("R", RING, None, tripod, direction=-1, **screw_kw), lane="R",
                 after="R_pinch_ring", until=EV.held_for(ring_done, 0.3), on_fail=Skip()),
            Step("R_release", PinchRelease("R", RING, tripod, soft=True, unpress=True, back_off=0.06), lane="R",
                 after="R_screw", on_fail=Skip()),
        ]
        if STAGE == "capl":      # DEV: the hold + the cap steps, the ring left loose
            steps = steps[:4 if USE_HOLD else 3] + cap_steps(when=BP.step_is("L_grasp", "done"))
            last = LAST_CAP
        elif STAGE == "full":
            if CAP_PRE:      # the arm back at its start posture first: the cap pick then starts as in the stage run
                steps.append(Step("R_prehome", FH.JointHome("R", T=CAP_PRE_T, trunk=CAP_PRE_TRUNK), lane="R",
                                  after="R_release"))
            steps += cap_steps(after="R_prehome" if CAP_PRE else "R_release")
            last = LAST_CAP
        else:
            last = "R_release"
        if RETRACE and STAGE == "full":
            from _lib.retrace import Retrace
            recs = {sd: Retrace(sd, every_s=RET_EVERY, n_max=RET_N) for sd in "LR"}
            plan = Plan(*steps,
                        Step("L_release", MeasuredRelease("L", BOT, wrap), lane="L", after="L_hold_table"),
                        Step("R_lift", FH.JointPath("R", lift_knot("R", RET_LIFT), T=0.8), lane="R", after=last),
                        Step("L_home", FH.JointPath("L", retrace_knots("L", recs["L"], trunk=True), T=RET_T["L"],
                                                    stiff={"L_arm": 1.0}, claims=("L_arm", "L_hand", "trunk")),
                             lane="L", after="L_release"),
                        Step("R_home", FH.JointPath("R", retrace_knots("R", recs["R"]), T=RET_T["R"], stiff={"R_arm": 1.0}),
                             lane="R", after="R_lift", when=BP.step_is("L_release", "done")))
            record(plan.by_name("L_reach"), recs["L"])
            record(plan.by_name("R_reach_ring"), recs["R"])
            ko_drop(plan.by_name("R_reach_ring"), (f"{BOT}_under",))
            return plan
        steps += [
            Step("L_release", MeasuredRelease("L", BOT, wrap), lane="L", after="L_hold_table"),
            Step("L_home", Home("L", T=1.8, trunk=not L_HOME_SPLIT, gate="L_release", **{**EXIT, **HOME_KW}), lane="L",
                 after="L_release", overlap_s=0.2),
            *((Step("L_trunk_home", FH.JointHome("L", T=1.5, trunk=True), lane="L", after="L_home"),) if L_HOME_SPLIT else ()),
            # gated, withdraw-first Home: the straight joint path home caught the index tip on the table
            # edge for 1.2 s and ended 53 mm off (d1, after the trunk keep-out changed the place posture)
            (Step("R_home", Home("R", T=2.0, trunk=False, gate=last, **{**{k: v for k, v in EXIT.items() if k != "trunk_ramp"}, **HOME_KW}),
                  lane="R", after=last) if R_HOME == "home" else
             Step("R_home", FH.JointHome("R", T=2.5, trunk=False), lane="R", after=last)),
        ]
        plan = Plan(*steps)
        if STAGE != "capl":
            ko_drop(plan.by_name("R_reach_ring"), (f"{BOT}_under",))
        return plan
