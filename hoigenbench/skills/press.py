"""PRESS: a digit pad presses a button to its actuation point, holds until the result shows, then lets go (once).

    Press("R", "remote", button_local=(0.065, 0.0, 0.0215), done=lambda c: bool(c.obs["extra"].get("tv_on")),
          digit="thumb")

The thumb (default) leaves its holding place on the object's face, hovers `hover` m over the button, comes down along
the button's normal at `press_mm_s` (slow near contact: the sim's fingertip effective mass makes fast taps several
times people's force), force-limited: the commanded depth only grows while the pad's
force on the object is under `F_max` and backs off above it (with no change of the result for `stall_s` at F_max the
press FAILS, so a plan can try once more instead of mashing). When `done(ctx)` turns true (the state a person sees:
the TV comes on) the depth is held `hold_s` s, then the thumb rises back to the hover pose and returns to where it
held the object. One press per run of the skill. The other fingers keep the targets and grip efforts they had (the
hold continues), and the arm is left to whatever holds it (Present keeps the held object on its pose closed-loop,
so the press does not push the aim off). Claims the hand only.

Kinematics on the private model (the hand frame only, the arm does not matter): the thumb joints that put the thumb
pad body at a target point with the pad's palmar offset facing the button (damped least squares on the 5 thumb
joints, warm-started, inside the joint ranges minus 6 deg). The button's pose in the hand frame comes from the
measured hand and object poses at the start of each phase (the hold keeps that relation).

Logged (ctx.mark): plan (button in the hand frame, IK residuals), contact (first pad touch: force, time), actuated
(the result showed: force, depth, time from contact), released, and the force profile summary (peak, mean while
pressed). Numbers in the logs are measured in the run (descriptive).
"""
from __future__ import annotations

import math

import numpy as np

from . import motion as M
from .context import GRIPS, Skill, SkillContext, Status
from .reach import blend, commanded, hand_actuators, hand_link, link_pose, obj_pose, write

SIDE = {"L": "Left", "R": "Right"}
THUMB = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")


def digit_force(ctx: SkillContext, side: str, obj: str, digit: str = "thumb") -> float:
    """Normal force (N) of one digit's links (incl. its pad) on `obj` this tick."""
    key = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}[digit]
    pre = f"{SIDE[side]}Hand{key}"
    tot = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(pre) and b == obj:
                tot += float(c["force"])
    return tot


class ThumbIK:
    """Thumb joints for a pad target in the hand frame (private model)."""

    def __init__(self, ctx: SkillContext, side: str):
        self.ctx, self.side = ctx, side
        S = SIDE[side]
        self.pad, self.dist = f"{S}HandThumb3_pad", f"{S}HandThumb3"
        self.names = [f"{side}_{j}" for j in THUMB]
        info = ctx.info
        ar = dict(zip(info["actuator_names"], np.asarray(info["actuator_ranges"], float)))
        jr = dict(zip(info["joint_names"], np.asarray(info["joint_ranges"], float)))
        m = math.radians(6.0)
        self.lo = np.array([max(ar[n][0], jr.get(n, ar[n])[0]) + m for n in self.names])
        self.hi = np.array([min(ar[n][1], jr.get(n, ar[n])[1]) - m for n in self.names])

    def fk(self, q_hand: dict, qt: np.ndarray):
        kin = self.ctx.kin
        q = dict(q_hand)
        q.update({n: float(v) for n, v in zip(self.names, qt)})
        kin.set_commanded(q)
        w = kin.wrist(self.side)
        p = w.R.T @ (kin.body_pose(self.pad).p - w.p)
        d = w.R.T @ (kin.body_pose(self.dist).p - w.p)
        return p, p - d

    def solve(self, q_hand: dict, target_h: np.ndarray, normal_h: np.ndarray, q0=None, iters: int = 40,
              w_dir: float = 0.0015):
        """Thumb joints (np.array, THUMB order) putting the pad body at target_h with its palmar offset along
        -normal_h (pointing into the surface; a weak preference: w_dir per unit vector, i.e. ~1.5 mm of position per
        radian: at 0.01 the solver gave up 10 mm of position for the direction); returns (q, pos_err_m)."""
        kin = self.ctx.kin
        qs = kin.d.qpos.copy()
        qt = np.array([q_hand[n] for n in self.names], float) if q0 is None else np.asarray(q0, float).copy()
        qt = np.clip(qt, self.lo, self.hi)
        n = -np.asarray(normal_h, float) / max(float(np.linalg.norm(normal_h)), 1e-9)

        def res(q):
            p, off = self.fk(q_hand, q)
            u = off / max(float(np.linalg.norm(off)), 1e-9)
            return np.r_[p - target_h, w_dir * (u - n), 1e-3 * (q - qt)]
        try:
            for _ in range(iters):
                r = res(qt)
                J = np.zeros((len(r), 5))
                for k in range(5):
                    dq = np.zeros(5)
                    dq[k] = 1e-4
                    J[:, k] = (res(qt + dq) - r) / 1e-4
                step = np.linalg.solve(J.T @ J + 1e-6 * np.eye(5), -J.T @ r)
                qt = np.clip(qt + np.clip(step, -0.15, 0.15), self.lo, self.hi)
                if float(np.linalg.norm(r[:3])) < 2e-4:
                    break
            err = float(np.linalg.norm(res(qt)[:3]))
        finally:
            kin.d.qpos[:] = qs
            kin._fk()
        return qt, err


class Press(Skill):
    name = "press"

    def __init__(self, side: str, obj: str, button_local, *, normal_local=(0.0, 0.0, 1.0), done=None,
                 digit: str = "thumb", hover: float = 0.008, pad_off: float = 0.0045, lift_T: float = 0.25,
                 approach_T: float = 0.35, press_mm_s: float = 12.0, F_max: float = 5.0, depth_max: float = 0.008,
                 hold_s: float = 0.25, release_T: float = 0.45, stall_s: float = 1.5, grip_thumb: float = 0.15,
                 timeout_s: float = 8.0, touch_N: float = 0.2, max_ik_mm: float | None = None):
        # max_ik_mm (opt-in): a press whose thumb solutions miss the button by more than this FAILS at once,
        # before the thumb moves (from the lateral pinch the thumb misses it by 62-88 mm; lifting it off its anvil
        # dropped the remote in a dev run)
        self.max_ik_mm = max_ik_mm
        if digit != "thumb":
            raise NotImplementedError("Press: thumb only (the slab hold presses with the thumb)")
        self.side, self.obj, self.digit = side, obj, digit
        self.button_local = np.asarray(button_local, float)
        self.normal_local = np.asarray(normal_local, float) / max(float(np.linalg.norm(normal_local)), 1e-9)
        self.done = done
        self.hover, self.pad_off, self.lift_T, self.approach_T = hover, pad_off, lift_T, approach_T
        self.press_mm_s, self.F_max, self.depth_max, self.hold_s = press_mm_s, F_max, depth_max, hold_s
        self.release_T, self.stall_s, self.grip_thumb, self.timeout_s, self.touch_N = release_T, stall_s, grip_thumb, timeout_s, touch_N
        self.claims = (f"{side}_hand",)
        self.t_expected_end = None

    # -- geometry -----------------------------------------------------------------------------------------------------
    def _button_in_hand(self, ctx: SkillContext):
        p_h, R_h = link_pose(ctx, hand_link(self.side))
        p_o, R_o = obj_pose(ctx, self.obj)
        b_w = p_o + R_o @ self.button_local
        n_w = R_o @ self.normal_local
        return R_h.T @ (b_w - p_h), R_h.T @ n_w

    def _done(self, ctx: SkillContext) -> bool:
        if self.done is None:
            return False
        try:
            return bool(self.done(ctx))
        except Exception:
            return False

    def start(self, ctx: SkillContext) -> None:
        s = self.side
        self.names = hand_actuators(ctx, s)
        self.q_hold = commanded(ctx, self.names)              # everything else keeps these targets
        self.g_hold = ctx.cmd.grip.copy()
        self.ik = ThumbIK(ctx, s)
        self.tn = self.ik.names
        self.qt_home = np.array([self.q_hold[n] for n in self.tn], float)
        b_h, n_h = self._button_in_hand(ctx)
        self.b_h, self.n_h = b_h, n_h / max(float(np.linalg.norm(n_h)), 1e-9)
        p_now, _ = self.ik.fk(self.q_hold, self.qt_home)
        # lift: the pad straight off the face it rests on (along the button normal), then over the button
        self.qt_lift, e0 = self.ik.solve(self.q_hold, p_now + self.n_h * self.hover, self.n_h, q0=self.qt_home)
        tgt = lambda dz: self.b_h + self.n_h * (self.pad_off + dz)
        self.qt_hover, e1 = self.ik.solve(self.q_hold, tgt(self.hover), self.n_h, q0=self.qt_lift)
        self.qt_deep, e2 = self.ik.solve(self.q_hold, tgt(-self.depth_max), self.n_h, q0=self.qt_hover)
        self.t0 = ctx.t
        self.phase = "lift"
        self.t_phase = ctx.t
        self.depth = -self.hover                               # commanded pad depth below the button top (m)
        self.t_contact = self.t_act = self.t_stall = None
        self.state0 = self._done(ctx)
        self.F_peak, self.F_sum, self.n_F = 0.0, 0.0, 0
        self.result = None
        self.t_expected_end = ctx.t + self.lift_T + self.approach_T + 1.5
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="plan", button_h_mm=[round(1e3 * float(v), 1) for v in b_h],
                 ik_err_mm=[round(1e3 * e, 2) for e in (e0, e1, e2)], already=self.state0)
        self.infeasible = self.max_ik_mm is not None and max(e0, e1, e2) * 1e3 > self.max_ik_mm
        if self.infeasible:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="infeasible", max_ik_mm=self.max_ik_mm)

    def _q_at_depth(self, depth: float) -> np.ndarray:
        """Thumb joints for a commanded pad depth (m below the button top; negative = above): linear in joint space
        between the hover and the deep solutions (both solved along the button normal; the path is short)."""
        u = (depth + self.hover) / max(self.hover + self.depth_max, 1e-9)
        return self.qt_hover + float(np.clip(u, 0.0, 1.0)) * (self.qt_deep - self.qt_hover)

    def _write(self, ctx: SkillContext, qt: np.ndarray) -> None:
        q = dict(self.q_hold)
        q.update({n: float(v) for n, v in zip(self.tn, qt)})
        write(ctx, q)
        ctx.cmd.grip[:] = self.g_hold
        ctx.cmd.effort(f"{self.side}_thumb", self.grip_thumb)

    def step(self, ctx: SkillContext) -> Status:
        s, t = self.side, ctx.t
        if getattr(self, "infeasible", False):
            return Status.FAILED
        F = digit_force(ctx, s, self.obj, self.digit)
        on = self._done(ctx) != self.state0
        if self.phase == "lift":
            u = (t - self.t_phase) / self.lift_T
            self._write(ctx, self.qt_home + M.minjerk(u) * (self.qt_lift - self.qt_home))
            if u >= 1.0:
                self.phase, self.t_phase = "approach", t
        elif self.phase == "approach":
            u = (t - self.t_phase) / self.approach_T
            self._write(ctx, self.qt_lift + M.minjerk(u) * (self.qt_hover - self.qt_lift))
            if u >= 1.0:
                self.phase, self.t_phase = "press", t
        elif self.phase == "press":
            if F >= self.touch_N and self.t_contact is None:
                self.t_contact = t
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="contact", F=round(F, 2),
                         depth_mm=round(self.depth * 1e3, 2))
            if F < self.F_max:
                self.depth = min(self.depth_max, self.depth + self.press_mm_s * 1e-3 * ctx.dt)
                self.t_stall = None
            else:
                self.depth = max(-self.hover, self.depth - 0.5 * self.press_mm_s * 1e-3 * ctx.dt)
                self.t_stall = t if self.t_stall is None else self.t_stall
            self._write(ctx, self._q_at_depth(self.depth))
            if self.t_contact is not None:
                self.F_peak = max(self.F_peak, F)
                self.F_sum += F
                self.n_F += 1
            if on:
                self.t_act = t
                self.phase, self.t_phase = "hold", t
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="actuated", F=round(F, 2),
                         depth_mm=round(self.depth * 1e3, 2),
                         after_contact_s=round(t - self.t_contact, 3) if self.t_contact is not None else None)
            elif (self.t_stall is not None and t - self.t_stall > self.stall_s) or (
                    self.depth >= self.depth_max - 1e-9 and t - self.t_phase > 2.0):
                self.result = "failed"
                self.phase, self.t_phase = "release", t
                self.q_rel0 = self._q_at_depth(self.depth)
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_actuation", F=round(F, 2),
                         depth_mm=round(self.depth * 1e3, 2))
        elif self.phase == "hold":
            self._write(ctx, self._q_at_depth(self.depth))
            self.F_peak = max(self.F_peak, F)
            self.F_sum += F
            self.n_F += 1
            if t - self.t_phase >= self.hold_s:
                self.result = "done"
                self.phase, self.t_phase = "release", t
                self.q_rel0 = self._q_at_depth(self.depth)
        elif self.phase == "release":
            u = (t - self.t_phase) / self.release_T
            if u < 0.5:
                qt = self.q_rel0 + M.minjerk(2 * u) * (self.qt_hover - self.q_rel0)
            else:
                qt = self.qt_hover + M.minjerk(2 * u - 1) * (self.qt_home - self.qt_hover)
            self._write(ctx, qt)
            if u >= 1.0:
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="released", result=self.result,
                         F_peak=round(self.F_peak, 2), F_mean=round(self.F_sum / max(self.n_F, 1), 2),
                         t_contact=self.t_contact, t_actuated=self.t_act)
                ctx.blackboard[f"press_result_{self.obj}"] = {"result": self.result, "F_peak": self.F_peak,
                                                             "t_contact": self.t_contact, "t_actuated": self.t_act}
                return Status.DONE if self.result == "done" else Status.FAILED
        return Status.RUNNING
