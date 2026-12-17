"""Reference plan for shoes_on_rack (ADL-071, seated, task v2: collar-opening shoes, start yaw 75 / 105),
2026-11-25. An earlier attempt with a closed shoe was blocked.

Approach: each hand takes the shoe on its own side by the HEEL COUNTER: thumb outside on the heel's back, index + middle
inside the collar (text: "the thumb on one side ... the fingers on the other"), with _lib/pickplace.PinchPickPlace
(arm-only IK: every knot solves at 0 mm on the official start), lifts, turns the toe to
straight away in ONE blended carry (75 -> 90 deg), sets the shoe on the rack held, lets go, retreats up and goes home
with _lib/jointhome.JointHome. Right shoe first, then the left (mirror image).

Constants (all poses from scene constants + IK):
  TILT 20 deg  the pinch rolled about the shoe's cross axis, wrist toward the body (fingers point forward-down): at 0
               the wrist flexes 23-41 deg; at 20 it is near neutral (scan: wrist flex 3-16, margin 6-22 deg).
  ROLL 25 deg  the hand rolled about the toe axis, thumb side down / outward: lifts the wrist deviation off its limit
               (margin 5 -> 22 deg at the pick); > 30 puts the tucked ring finger on the heel corner.
  DEPTH 0.022 m pad centres below the heel counter's top (80 mm).
  GX 0.085 m   each heel centre from the rack's middle: centres 17 cm apart (rubric 9-20 cm).
  GY 0.045 m   heel centre behind the rack's front edge (heel back 3 mm inside the board).
Env knobs SR_* are dev only (defaults = the reference).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import inhand as IH  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import jointtakeoff as JT  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import squeeze as SQ  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills import motion as _M  # noqa: E402
from hoigenbench.skills.motion import _exp  # noqa: E402

E = lambda k, d: os.environ.get(k, d)
F = lambda k, d: float(E(k, d))
TILT, ROLL, DEPTH = F("SR_TILT", "20"), F("SR_ROLL", "25"), F("SR_DEPTH", "0.022")
GX, GY = F("SR_GX", "0.085"), F("SR_GY", "0.045")
NF = int(F("SR_NF", "2"))
STAGE = E("SR_STAGE", "RL")          # dev: "RL" full chain; "rigR" / "rigL" = grip, lift 10 cm, hold (cut with --max-seconds)
KW = eval(E("SR_KW", "{}"))           # dev: PinchPickPlace keyword overrides
JHKW = eval(E("SR_JH", "{}"))         # dev: JointHome keyword overrides
TAKEOFF = eval(E("SR_OFF", "None"))  # dev: JointTakeoff keywords, e.g. {"T": 0.5, "abd": 0.3, "nom": {"shoulder_rot": -0.1, "elbow_flex": 0.35}} (arm-chest 48 -> 22 N, total 91.17)
OVERLAP = E("SR_OVL", "0") == "1"     # the left pick starts when the right shoe is released (the right hand homes meanwhile)
LEVEL = F("SR_LEVEL", "0.0")         # fraction of the measured in-hand toe-down tilt taken out at the place (1 = flat)
REPLAN_AT = eval(E("SR_AT", "(0.45, 0.75)"))   # carry fractions at which the place knots are re-planned from the in-hand pose
SQN = F("SR_SQN", "7.0")             # per-finger pad force of the balanced squeeze (_lib/squeeze.PadSqueeze); 0 = off
SQ_T = F("SR_SQT", "0.35")           # s of squeeze at the grasp before the lift
TOUCH_FRAC, TOUCH_TILT, F_MAX = F("SR_TF", "0.6"), F("SR_TT", "4.0"), F("SR_FMAX", "1.4")
SHOES = {"R": "shoe_right", "L": "shoe_left"}


class InhandPP(PP.PinchPickPlace):
    """PinchPickPlace whose place knots are re-planned IN the carry from the MEASURED in-hand pose (_lib/inhand.py).
    Why (a rig run): the heel pinch holds (0.5 mm / 0.6 deg slip in 9 s at 9-10 N per side), but in the
    lift the shoe pivots in the hand to ~19 deg toe-down and ~18 deg of yaw, so knots planned from its rest pose would set
    it down tilted and turned. At each fraction in carry_servo["at"] the in-hand transform X is measured, the hover /
    down / retreat knots are re-solved for the shoe AS HELD at the goal (levelled), and the rest of the carry blends onto
    the new hover knot (min-jerk, no stop). The hover servo and guarded descent then run unchanged."""

    def _carry_corr(self, ctx, tau, y):
        cs = self.carry_servo
        st = self.__dict__.setdefault("_cst", {"i": 0, "t": 0.0, "a": np.zeros(len(self.names)),
                                               "b": np.zeros(len(self.names)), "q0": dict(self.q_hov)})
        u = _M.minjerk(float(np.clip((tau - st["t"]) / max(self.Tc - st["t"], 0.3), 0.0, 1.0)))
        cur = st["a"] + u * (st["b"] - st["a"])
        if st["i"] < len(cs["at"]) and tau >= cs["at"][st["i"]] * self.Tc and self._F(ctx) > 0.3:
            st["i"] += 1
            c2, bad, Rm = self._inhand_knots(ctx)
            st["a"], st["t"] = cur, tau
            st["b"] = np.array([c2[0][k] - st["q0"][k] for k in self.names])
            self.q_hov, self.q_down = c2[0], c2[1]
            self.qs[3], self.qs[4] = c2[0], c2[1]
            self._mark_replan(ctx, "inhand_replan", round(tau / self.Tc, 2), Rm, bad)
        return np.asarray(y, float) + cur

    def _inhand_knots(self, ctx):
        """Hover / down / retreat knots for the shoe AS HELD NOW (measured in-hand transform) at the goal; the measured
        toe-down tilt is kept (LEVEL 0: the toe lands first, the heel follows in the pinch), the yaw set to the goal's."""
        X = IH.measure(ctx, self.side, self.obj)
        Rm, Rg = X[3], np.asarray(self.G.R, float)
        ym, yg = math.atan2(Rm[1, 0], Rm[0, 0]), math.atan2(Rg[1, 0], Rg[0, 0])
        if LEVEL < 1.0:
            Rg = IH.slerp(PP.rz(math.degrees(yg - ym)) @ Rm, Rg, LEVEL)
        up = np.array([0.0, 0.0, 1.0])
        Wd = IH.wrist_for(X, np.asarray(self.G.p, float), Rg)
        Wh = Pose(np.asarray(Wd.p) + self.hover * up, Wd.R)
        Wr = Pose(np.asarray(Wd.p) + self.retreat * up, Wd.R)     # straight up: a backward retreat hooked the heel
        c2, bad, _ = self._replan_chain(ctx, [Wh, Wd, Wr], [self.q_grip, self.q_grip, self.q_open])
        self.poses[3], self.poses[4], self.poses[5] = Wh, Wd, Wr
        self.qs[5] = c2[2]
        return c2, bad, Rm

    def _mark_replan(self, ctx, ev, frac, Rm, bad):
        tilt = math.degrees(math.acos(float(np.clip(Rm[2, 2], -1, 1))))
        ctx.mark(skill=self.name, event=ev, frac=frac, tilt_deg=round(tilt, 1),
                 yaw_deg=round(math.degrees(math.atan2(Rm[1, 0], Rm[0, 0])), 1), ik_bad=bad, errs=self._errs)

    def _grip(self, ctx):
        """After the close: a balanced squeeze (each finger pad and the thumb to its own measured force) on top of the
        closed aperture. Why (rig runs): with the summed-force loop the middle finger carried 1.6 N against the index's
        8.3 N, so the grip was a thumb-index pair whose contact line is near vertical: the shoe pivoted on it in the lift
        (+17 deg yaw, 15-25 deg toe-down) and swung in the carry."""
        if SQN <= 0 or self.phase not in ("carry", "servo", "down"):
            return super()._grip(ctx)
        qb = self.shape.q(self.ap, self.nf)
        if getattr(self, "_sq", None) is None:
            self._sq = SQ.PadSqueeze(self.side, self.obj, ("thumb",) + PP._FING[:self.nf], target_N=SQN,
                                     drift_mm=None, drift_deg=None)
            self._sq.start(ctx, qb)
        self._sq.update(ctx, qb)
        ctx.cmd.stiff(f"{self.side}_hand", 1.0)

    def _chain(self, ctx, poses, hand_qs):
        if getattr(self, "qs", None) is None:                         # plan time: the library chain (restarts)
            return super()._chain(ctx, poses, hand_qs)
        return self._replan_chain(ctx, poses, hand_qs)

    def _replan_chain(self, ctx, poses, hand_qs):
        """Arm-only IK, each knot seeded from the one before (the first from the current command), NO restarts: a
        restart could jump to another arm branch and the joint blend onto it swings the hand (92 mm off)."""
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        out, bad, err = [], 0, 0.0
        self._errs = []
        for P, hq in zip(poses, hand_qs):
            sol, q = self._ik(ctx, P, hq, restart=False)
            kin.set_commanded(q)
            self._errs.append((int(sol.ok), round(float(sol.pos_err_true_m if hasattr(sol, "pos_err_true_m") else sol.pos_err_m) * 1e3, 1)))
            out.append(q)
            bad += int(not sol.ok)
            err = max(err, float(sol.pos_err_m))
        kin.sync(ctx.obs["mj_qpos"])
        return out, bad, err

    def step(self, ctx):
        """The guarded descent ends when the shoe rests LEVEL on the rack (toe first, then the heel lowered in the pinch,
        which pivots freely in pitch), not at the first toe touch (let go with the heel 5 cm up = a drop)."""
        if self.phase != "down":
            ph = self.phase
            if ph == "carry" and ctx.t - getattr(self, "_t_closed", -9.0) < SQ_T:
                self.t0 = ctx.t                                 # hold at the grasp knot while the squeeze builds
            r = super().step(ctx)
            if ph == "close" and self.phase == "carry":
                self._t_closed = ctx.t
            if ph != "carry" and self.phase == "carry" or (ph == "carry" and self.phase != "carry" and getattr(self, "_sq", None)):
                ctx.mark(skill=self.name, event="squeeze", st=self._sq.summary() if getattr(self, "_sq", None) else None)
            if ph == "carry" and self.phase == "servo":         # the hover servo: position AND yaw from the in-hand pose
                c2, bad, Rm = self._inhand_knots(ctx)
                self.q_hov2, self.q_down = c2[0], c2[1]
                self._mark_replan(ctx, "servo_inhand", 1.0, Rm, bad)
            return r
        t = ctx.t
        if self.effort is not None:
            PP.grip_effort(ctx, self.side, self.effort, ("thumb",) + PP._FING[:getattr(self, "nf", 4)])
        self.zd += self.v_down * ctx.dt * _M.minjerk(min(1.0, (t - self.t0) / 0.25))
        f = self.zd / max(self.hover, 1e-3)
        self._arm(ctx, [self.q_hov2[n] + f * (self.q_down[n] - self.q_hov2[n]) for n in self.names])
        self._grip(ctx)
        Fs = PP.support_force_ext(ctx, self.obj)
        R = np.asarray(ctx.scene.obj(self.obj).R, float)
        tilt = math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1))))
        if (Fs > TOUCH_FRAC * self.mass * 9.81 and tilt < TOUCH_TILT) or f > F_MAX:
            ctx.mark(skill=self.name, event="touch", support_N=round(Fs, 2), f=round(f, 2), tilt=round(tilt, 1))
            self.phase, self.t0, self.f_end = "open", t, f
            self.h_rel = PP.commanded(ctx, list(self.q_open))
        return PP.Status.RUNNING


def grasp_fn(name: str, side: str):
    sx = 1.0 if side == "R" else -1.0

    def g(c):
        o = c.scene.obj(name)
        R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
        hc = c.info["constants"]["objects"][name]["heel_counter"]
        cen = np.array([0.5 * (hc["x_out"] + hc["x_in"]), 0.0, hc["z_top"] - DEPTH])
        Q = _exp(-math.radians(TILT) * R[:, 1])
        a, u = Q @ np.array([0.0, 0.0, -1.0]), Q @ R[:, 0]          # u = thumb -> fingers = toe-ward
        a = _exp(math.radians(ROLL) * sx * u) @ a
        return [{"c": p + R @ cen, "u": u, "a": a, "w": float(hc["thickness"]), "fingers": NF}]
    return g


def goal_fn(side: str, name: str):
    sx = 1.0 if side == "R" else -1.0

    def goal(c):
        if STAGE.startswith("rig"):                                   # the rig: put it back where it stood
            fz = c.blackboard.setdefault(f"sr_start_{name}", None)
            if fz is None:
                o = c.scene.obj(name)
                fz = c.blackboard[f"sr_start_{name}"] = Pose(np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy())
            return fz
        rack = c.info["constants"]["shoe_rack"]
        return Pose(np.array([sx * GX, float(rack["front_y"]) + GY, float(rack["z_top"])]), PP.rz(90.0))
    return goal


def pp_kw(side):
    kw = dict(trunk=False, flip=False, effort=1.0, sync=True, pre=0.14, apex=0.16, hover=0.13, v_down=0.08, grip_load=6.0,
              keep_out_kw={"containers": "exact"}, carry_servo={"at": REPLAN_AT})
    if STAGE.startswith("rig"):
        kw.update(apex=0.135, hover=0.135, servo=False, v_down=0.001, timeout_s=40.0, carry_servo=None)
    kw.update(KW)
    return kw


class Policy(PlanPolicy):
    def build(self, info, ctx):
        steps, prev = [], None
        sides = STAGE[3:] if STAGE.startswith("rig") else STAGE
        for side in sides:
            name = SHOES[side]
            sk = InhandPP(side, name, grasp_fn(name, side), goal_fn(side, name), **pp_kw(side))
            if TAKEOFF is not None and not STAGE.startswith("rig"):
                # _lib/jointtakeoff: elbow out before the hand rises from the lap (arm on chest 48 N)
                steps.append(Step(f"{side}_off", JT.JointTakeoff(side, **TAKEOFF), lane=side, after=prev))
                steps.append(Step(f"{side}_pp", sk, lane=side, after=f"{side}_off", overlap_s=0.05))
            else:
                steps.append(Step(f"{side}_pp", sk, lane=side, after=prev, overlap_s=0.2 if prev else 0.0))
            if STAGE.startswith("rig"):
                continue
            jh = {"retreat": "up", "scene": ("shoe_rack", name), **JHKW}
            steps.append(Step(f"{side}_home", JH.JointHome(side, **jh), lane=side, after=f"{side}_pp", overlap_s=0.0))
            prev = f"{side}_pp" if OVERLAP else f"{side}_home"
        return Plan(*steps)


def _dump_log(policy, obs, a):                  # dev log (plan marks only; reads nothing from the simulator)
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
