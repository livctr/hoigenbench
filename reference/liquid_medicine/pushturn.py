"""PalmPushTurn (2026-11-21; left-hand use too; plan-local to liquid_medicine): the child-resistant 'push down and turn'
cap turned by the PALM on its top.

Per stroke: down (the palm point descends on the cap's axis until the hand's force on the cap passes F_touch, then a
force loop holds F_set, capped at F_max) -> turn (once the force has been >= F_turn for 0.15 s the wrist turns about the
cap's axis at omega by `stroke` deg, the press loop still on) -> up (lift `lift` m: the shell springs up and the lugs
part) -> back (turn back in the air) -> down ... until done(ctx) (e.g. the thread disengaged) -> up -> DONE.
Arm in joint space as press_turn.JointPress: one or two damped Jacobian steps of the COMMANDED arm per tick toward the
palm-point / orientation goal (no ArmDriver re-solve); the start pose from one plan-time IK solve and a minimum-jerk
joint blend. Reads obs / constants / ctx.kin only. Torque reaches the cap only by the palm's contact friction."""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.context import Skill, SkillContext, Status

PALM_LOC = np.array([-0.020, 0.0, -0.022])   # m, palm-surface point in the hand link frame (RightHand capsules c2-c7:
                                             # centres x -0.002..-0.029, lowest surface z -0.021..-0.025)


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def flat_q(side):
    S = side
    q = {f"{S}_{f}_mcp_flex": 0.25 for f in ("index", "middle", "ring", "little")}
    q.update({f"{S}_{f}_curl": 0.35 for f in ("index", "middle", "ring", "little")})
    q.update({f"{S}_thumb_cmc_flex": 0.2, f"{S}_thumb_cmc_abd": 0.5, f"{S}_thumb_cmc_opp": 0.2,
              f"{S}_thumb_mcp_flex": 0.2, f"{S}_thumb_ip_flex": 0.15})
    return q


class PalmPushTurn(Skill):
    name = "palm_push_turn"

    def __init__(self, side, cap, top_dz, prox_dir, done, *, direction=+1, stroke_deg=50.0, F_touch=1.0, F_set=14.0,
                 F_max=22.0, F_turn=11.0, omega_deg_s=60.0, gap=0.03, lift=0.015, v_free=0.04, v_press=0.02,
                 T_reach=1.4, T_up=0.25, T_back=0.5, hand_q=None, max_strokes=14, timeout_s=40.0, dq_max=0.02,
                 k_axis=3.0, v_axis=0.02, axis_max=0.02, palm_loc=PALM_LOC, stiff=1.3, reach=True, s_max=0.09,
                 F_light=0.0, lead_max=0.02, clear=0.006, lat_clear=0.008, t_clear=1.0,
                 push_eng=0.002, seek_deg=15.0, omega_seek_deg_s=40.0, T_dwell=0.25, T_unload=0.3, unload_deg=15.0, F_unl=5.0,
                 th_start_deg=None):
        # lead_max = the commanded palm may run at most this far below the MEASURED palm (s ran to 28 mm,
        # 15 mm below the measured palm, then the arm flew off after "up"); clear = "back" (the turn back) starts only when
        # the measured palm is this far above the shell top with no force (c4: the turn back began in contact and dragged
        # the shell 65 -> 47 deg, out of its lug phase); lat_clear = the lateral axis correction runs only while the palm is
        # this far above the top (c4: the landing turned the shell 10 deg)
        self.lead_max, self.clear, self.lat_clear, self.t_clear = lead_max, clear, lat_clear, t_clear
        self.push_eng, self.seek, self.omega_seek = push_eng, math.radians(seek_deg), math.radians(omega_seek_deg_s)
        self.T_dwell, self.T_unload, self.unload, self.F_unl = T_dwell, T_unload, math.radians(unload_deg), F_unl
        self.th_start = None if th_start_deg is None else math.radians(th_start_deg)
        # F_light > 0: between strokes the palm stays ON the shell at F_light (< the 8 N spring preload: the shell
        # springs up, the lugs part) and the shell turns back with the palm, so the next press finds the lugs at the
        # same phase (one stroke short of the 60-deg lug pitch) instead of a random one (k8: ~10 deg of thread per
        # 50-deg stroke when lifting off)
        self.F_light = float(F_light)
        self.s_max = s_max
        self.reach = reach
        self.side, self.cap, self.top_dz, self.done = side, cap, float(top_dz), done
        self.prox = np.asarray(prox_dir, float)
        self.dirn, self.stroke = float(direction), math.radians(stroke_deg)
        self.F_touch, self.F_set, self.F_max, self.F_turn = F_touch, F_set, F_max, F_turn
        self.omega = math.radians(omega_deg_s)
        self.gap, self.lift, self.v_free, self.v_press = gap, lift, v_free, v_press
        self.T_reach, self.T_up, self.T_back = T_reach, T_up, T_back
        self.hand_q = dict(hand_q or flat_q(side))
        self.max_strokes, self.timeout_s, self.dq_max = max_strokes, timeout_s, dq_max
        self.k_axis, self.v_axis, self.axis_max = k_axis, v_axis, axis_max
        if side == "L" and palm_loc is PALM_LOC:          # LeftHand is RightHand mirrored in x (its x axis is distal)
            palm_loc = PALM_LOC * np.array([-1.0, 1.0, 1.0])
        self.palm_loc, self.stiff = np.asarray(palm_loc, float), stiff
        self.claims = (f"{side}_arm", f"{side}_hand")

    # geometry ---------------------------------------------------------------------------------------------------
    def _top(self, ctx):
        o = ctx.scene.obj(self.cap)
        R = np.asarray(o.R, float)
        return np.asarray(o.pos, float) + R[:, 2] * self.top_dz, R[:, 2]

    def _R(self, th):
        x = self.prox - float(self.prox @ [0, 0, 1.0]) * np.array([0, 0, 1.0])
        x /= np.linalg.norm(x)
        z = np.array([0.0, 0.0, 1.0])                      # palm normal (hand -z) points down
        y = np.cross(z, x)
        return Rz(self.dirn * th) @ np.column_stack([x, y, z])

    def _fk_cmd(self, ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded({**self.qc, **self.hand_q})
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        return W.p + W.R @ self.palm_loc, W.R.copy()

    def _palm_meas(self, ctx):
        ctx.kin.sync(ctx.obs["mj_qpos"])
        W = ctx.kin.wrist(self.side)
        return W.p + W.R @ self.palm_loc

    def _depth(self, ctx):
        top, ax = self._top(ctx)
        return float((top - self._palm_meas(ctx)) @ ax)      # > 0: the measured palm point is below the shell top

    def _force(self, ctx):
        from _lib.press_turn import hand_force
        return hand_force(ctx, self.side, (self.cap,))

    # run --------------------------------------------------------------------------------------------------------
    def start(self, ctx):
        from hoigenbench.skills.kin import ARM, Pose
        from hoigenbench.skills.reach import commanded
        from _lib import finehand as FH
        self.names = [f"{self.side}_{j}" for j in ARM[2:]]
        self.q0 = commanded(ctx, self.names)
        top, ax = self._top(ctx)
        self.th0 = -0.5 * self.stroke if self.th_start is None else self.th_start
        R = self._R(self.th0)
        P = Pose(top + ax * self.gap - R @ self.palm_loc, R)
        ko = FH.keep_outs(ctx, self.side)
        sol = FH.solve(ctx, self.side, P, self.hand_q, ko)
        self.q1 = {n: float(sol.targets.get(n, self.q0[n])) for n in self.names}
        ctx.mark(skill=self.name, event="plan", ik_mm=round(1e3 * sol.pos_err_m, 1), rot_deg=round(math.degrees(sol.rot_err_rad), 1),
                 ko_mm=round(1e3 * sol.keepout_violation_m, 1))
        self.qc = dict(self.q0)
        if not self.reach:
            self.q1 = dict(self.q0)
        self.phase, self.t_ph, self.s, self.th, self.lat = ("reach" if self.reach else "down"), ctx.t, -self.gap, self.th0, np.zeros(3)
        self.n, self.t_hi, self.peak, self.t0 = 0, None, 0.0, ctx.t
        self.cap_ang0 = None

    def _drive(self, ctx):
        from hoigenbench.skills.kin import rotvec
        from hoigenbench.skills.reach import write
        top, ax = self._top(ctx)
        goal = top + ax * (-self.s) + self.lat
        Rg = self._R(self.th)
        for _ in range(2):
            p, R = self._fk_cmd(ctx)
            dp = goal - p
            dq = ctx.kin.jacobian_step(self.side, dp, rotvec(Rg @ R.T), joints=self.names)
            for n, v in dq.items():
                self.qc[n] += float(np.clip(v, -self.dq_max, self.dq_max))
        write(ctx, {**self.qc, **self.hand_q})

    def step(self, ctx):
        from hoigenbench.skills.reach import blend, write
        dt = ctx.dt
        ctx.cmd.stiff(f"{self.side}_hand", 1.3)
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff)
        F = self._force(ctx)
        self.peak = max(self.peak, F)
        if ctx.t - self.t0 > self.timeout_s:
            ctx.mark(skill=self.name, event="timeout", strokes=self.n)
            return Status.FAILED
        if self.phase == "reach":
            u = min(1.0, (ctx.t - self.t_ph) / self.T_reach)
            u = u * u * u * (10 - 15 * u + 6 * u * u)
            self.qc = blend(self.q0, self.q1, u)
            write(ctx, {**self.qc, **self.hand_q})
            if u >= 1.0:
                self.phase, self.t_ph = "down", ctx.t
            return Status.RUNNING
        # keep the palm point on the cap's axis (measured), lateral only, while clear of the cap
        dm = self._depth(ctx)
        if F < self.F_touch and dm < -self.lat_clear:
            top, ax = self._top(ctx)
            e = top - self._palm_meas(ctx)
            e = e - float(e @ ax) * ax
            d = self.k_axis * dt * e
            nd = float(np.linalg.norm(d))
            if nd > self.v_axis * dt:
                d *= self.v_axis * dt / nd
            self.lat = self.lat + d
            m = float(np.linalg.norm(self.lat))
            if m > self.axis_max:
                self.lat *= self.axis_max / m
        if self.phase in ("down", "seek", "turn", "dwell", "unload"):
            Fs, Fm = (self.F_unl, self.F_unl + 2.0) if self.phase == "unload" else (self.F_set, self.F_max)
            if F > Fm:
                self.s -= self.v_press * dt
            elif F < Fs:
                self.s += (self.v_free if F < self.F_touch else self.v_press) * dt
            self.s = min(self.s, self.s_max, dm + self.lead_max)
            push = float(ctx.obs["extra"].get(f"{self.cap}_push", 0.0))
            thr = lambda: round(math.degrees(float(ctx.obs["extra"].get(f"{self.cap}_thread_angle", 0.0))), 1)
            if self.phase == "down":
                self.t_hi = (self.t_hi or ctx.t) if F >= self.F_turn else None
                if self.t_hi is not None and ctx.t - self.t_hi >= 0.15:
                    # the shell's lugs drop in only in a ~4-deg window (box lugs, 30 deg apart); felt as the shell
                    # giving way (push >= push_eng). Pressed but not in -> seek BACK (CW) first: the landing turns the
                    # shell ~10 deg CCW past the window it drove in (a1: +9, +10 deg)
                    eng = push >= self.push_eng
                    self.phase, self.t_ph = ("turn" if eng else "seek"), ctx.t
                    ctx.mark(skill=self.name, event="turn" if eng else "seek", n=self.n, F=round(F, 1),
                             s_mm=round(self.s * 1e3, 1), push_mm=round(push * 1e3, 2), cap_deg=thr())
            elif self.phase == "seek":
                self.th -= self.omega_seek * dt
                if push >= self.push_eng or self.th <= self.th0 - self.seek:
                    self.phase, self.t_ph = "turn", ctx.t
                    ctx.mark(skill=self.name, event="turn", n=self.n, F=round(F, 1), push_mm=round(push * 1e3, 2),
                             dth=round(math.degrees(self.th - self.th0), 1), cap_deg=thr())
            elif self.phase == "turn":
                self.th += self.omega * dt
                if self.th >= self.th0 + self.stroke or self.done(ctx):
                    self.phase, self.t_ph = "dwell", ctx.t
            elif self.phase == "dwell":          # lifting right as the lugs drove kicked the shell (+57 deg,
                if ctx.t - self.t_ph >= self.T_dwell:    # -1600 deg free spin) and threw the thread: settle, then unload
                    self.phase, self.t_ph = "unload", ctx.t
            else:
                # unload: ease the press to F_unl (< the 8 N preload: the shell springs up, its lugs part), then
                # turn back unload_deg with the palm still on the shell (it turns back with the palm, free), then lift.
                # The landing of the next stroke turns the shell ~10 deg CCW (b1: +11): starting it this far BEFORE the
                # window it drove in lets it drop in early in the next stroke instead of riding ~50 deg on the lug tops
                if self.unload <= 0.0 or push < 0.0005 or ctx.t - self.t_ph > 1.0:
                    if getattr(self, "t_u", None) is None:
                        self.t_u, self.th_u = ctx.t, self.th
                    u = 1.0 if self.unload <= 0.0 else min(1.0, (ctx.t - self.t_u) / self.T_unload)
                    self.th = self.th_u - self.unload * u * u * (3 - 2 * u)
                    if u >= 1.0:
                        self.n, self.t_u = self.n + 1, None
                        self.phase, self.t_ph, self.s_up = "up", ctx.t, min(self.s, dm + 0.002)
                        ctx.mark(skill=self.name, event="stroke_end", n=self.n, F=round(F, 1), peak=round(self.peak, 1),
                                 push_mm=round(1e3 * push, 2), cap_deg=thr())
        elif self.phase in ("up", "back") and self.F_light > 0.0:
            if F > self.F_light + 1.0:
                self.s -= self.v_press * dt
            elif F < self.F_light - 1.0:
                self.s += self.v_press * dt
            if self.phase == "up":
                if F < self.F_light + 1.5 or ctx.t - self.t_ph > 1.0:
                    if self.done(ctx) or self.n >= self.max_strokes:
                        ctx.mark(skill=self.name, event="done", strokes=self.n, peak=round(self.peak, 1))
                        self.F_light, self.phase, self.t_ph = 0.0, "up", ctx.t   # lift off as before
                        self.s_up = self.s
                    else:
                        self.phase, self.t_ph, self.th_b = "back", ctx.t, self.th
            else:
                u = min(1.0, (ctx.t - self.t_ph) / self.T_back)
                u = u * u * (3 - 2 * u)
                self.th = self.th_b + (self.th0 - self.th_b) * u
                if u >= 1.0:
                    self.phase, self.t_ph = "down", ctx.t
        elif self.phase == "up":
            u = min(1.0, (ctx.t - self.t_ph) / self.T_up)
            self.s = self.s_up - (self.s_up + self.lift) * u * u * (3 - 2 * u)
            clear = F < self.F_touch and dm < -self.clear
            if u >= 1.0 and (clear or ctx.t - self.t_ph > self.T_up + self.t_clear):
                if self.done(ctx) or self.n >= self.max_strokes:
                    ctx.mark(skill=self.name, event="done", strokes=self.n, peak=round(self.peak, 1))
                    return Status.DONE
                self.phase, self.t_ph, self.th_b = "back", ctx.t, self.th
        elif self.phase == "back":
            u = min(1.0, (ctx.t - self.t_ph) / self.T_back)
            u = u * u * (3 - 2 * u)
            self.th = self.th_b + (self.th0 - self.th_b) * u
            if u >= 1.0:
                self.phase, self.t_ph = "down", ctx.t
        if self.phase != getattr(self, "_ph_last", None):
            self._ph_last = self.phase
            ctx.mark(skill=self.name, event="ph", ph=self.phase, s_mm=round(1e3 * self.s, 1), dm_mm=round(1e3 * dm, 1),
                     F=round(F, 1), th=round(math.degrees(self.th), 1))
        self._drive(ctx)
        return Status.RUNNING


def pre_knots(side, cap, top_dz, prox_dir, *, gap=0.03, stroke_deg=50.0, direction=+1, via_up=0.10, via_back=0.10,
              hand_q=None, th_start_deg=None):
    """knots(ctx) for FH.JointPath: [via (palm via_up over the cap top and via_back toward the body), pre (palm gap over
    the top, the stroke's start heading)], IK on ctx.kin (warm-started)."""
    from hoigenbench.skills.kin import Pose
    from _lib import finehand as FH

    def knots(ctx):
        pt = PalmPushTurn(side, cap, top_dz, prox_dir, None, stroke_deg=stroke_deg, direction=direction, hand_q=hand_q)
        top, ax = pt._top(ctx)
        R = pt._R(-0.5 * pt.stroke if th_start_deg is None else math.radians(th_start_deg))
        x = R[:, 0] if side == "R" else -R[:, 0]      # toward the body (LeftHand's x axis is distal)
        ko = FH.keep_outs(ctx, side)
        Pv = Pose(top + np.array([0, 0, via_up]) + x * via_back - R @ pt.palm_loc, R)
        Pp = Pose(top + ax * gap - R @ pt.palm_loc, R)
        P0 = Pose(np.array([top[0] + (0.06 if side == "R" else -0.06), -0.12, 0.86]) - R @ pt.palm_loc, R)   # out from the lap, in front of the
        out = FH.chain(ctx, side, [P0, Pv, Pp], [pt.hand_q] * 3, ko)             # table edge, above its top
        ctx.mark(skill="pre_knots", ik_mm=[round(1e3 * s.pos_err_m, 1) for _, s in out])
        return [q for q, _ in out]
    return knots
