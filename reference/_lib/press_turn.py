"""Press / turn / knob helpers for reference plans (2026-11-21). Plan-local, NOT the core library.

Built on the core's button.py (ButtonPress / JointReach, promoted from a reset_gfci plan) and the handle family.
Everything reads info / obs / ctx.kin only (no simulator state), like the plans.

    hinge_const(ctx, parent, part)        a fixture part's published hinge (axis_world, pivot_world, ...) from constants
    hinge_point(ctx, parent, part, local, q)   a point fixed on a hinged part (local = its frame at q = 0) at angle q
    down_press_poses(ctx, side, point, toward_body, ...)
                                          wrist poses with the pointing index `gap` above `point`, pointing DOWN
                                          (tilted away from the body by -tilt deg), one per (yaw, tilt, roll)
    q_extra(name)                         predicate factory: obs extra[name] (rad) compared with a bound
    Wait(T)                               a lane-less timer step (claims nothing)
    JointPress(..., extra_joints=TRUNK_FLEX)   the press may bend the trunk forward (a low lever, standing body v4)
    JointPress(..., fk="lowpass" | "commanded" | "clav")   (opt-in; default "measured" = unchanged) where the per-tick
                                          FK takes the joints the press does NOT drive (clavicles, trunk): fk_sync;
                                          shared with leverlift.LeverPush and palmpress.PalmPress

Numbers are chosen per plan; the defaults here are only starting points (each plan documents what it used).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import button as B
from hoigenbench.skills.context import Skill, SkillContext, Status

TRUNK_FLEX = ("Spine1_flex", "Spine2_flex", "Chest_flex")   # JointPress extra_joints: bend forward only
# (finger yaw, tilt (deg; negative = the finger leans away from the body), roll of the palm about the finger), tried in
# order by button.JointReach (the first that solves cleanly wins). Chosen as a starting set for a downward press in
# front of a standing / seated body: the finger roughly continues the forearm (tilt -20 to -35), the palm medial or
# backward (roll 90 / 270 / 180).
DOWN_YTR = ((0.0, -25.0, 90.0), (0.0, -25.0, 180.0), (0.0, -25.0, 270.0), (0.0, -40.0, 90.0), (0.0, -10.0, 90.0),
            (0.0, -40.0, 180.0), (0.0, -10.0, 180.0))


def hinge_const(ctx: SkillContext, parent: str, part: str) -> dict:
    return dict(ctx.info["constants"]["objects"][parent][part])


def _rot(axis, ang):
    return B._rot_about(axis, ang)


def hinge_point(ctx: SkillContext, parent: str, part: str, local, q: float = 0.0, *, frame_R=None) -> np.ndarray:
    """World point of `local` (offset from the hinge pivot, in world axes at q = 0, unless frame_R maps it) rotated by q
    about the part's hinge axis."""
    h = hinge_const(ctx, parent, part)
    ax = np.asarray(h["axis_world"], float)
    pv = np.asarray(h["pivot_world"], float)
    v = np.asarray(local, float)
    if frame_R is not None:
        v = np.asarray(frame_R, float) @ v
    return pv + _rot(ax, q) @ v


def down_press_poses(ctx: SkillContext, side: str, point, toward_body, *, gap: float = 0.03, ytr=DOWN_YTR,
                     q: dict | None = None, frame=None) -> list:
    """button.press_poses for a surface facing up (normal +z): `toward_body` (horizontal, world) plays press_poses' `up`
    (its reference direction), so tilt < 0 leans the finger away from the body and roll 0 has the palm facing away."""
    tb = np.asarray(toward_body, float)
    tb = tb - tb[2] * np.array([0.0, 0.0, 1.0])
    tb /= np.linalg.norm(tb)
    return B.press_poses(ctx, side, point, (0.0, 0.0, 1.0), up=tb, gap=gap, yaw_tilt_roll=ytr, q=q, frame=frame)


def q_extra(name: str, lo: float | None = None, hi: float | None = None):
    """Predicate ctx -> bool: lo <= obs extra[name] <= hi (missing bounds ignored)."""
    def pred(c) -> bool:
        v = c.obs["extra"].get(name)
        if v is None:
            return False
        v = float(v)
        return (lo is None or v >= lo) and (hi is None or v <= hi)
    return pred


class Wait(Skill):
    """Claims nothing; DONE after T s (or when until(ctx) holds, if given)."""
    name = "wait"
    claims = ()

    def __init__(self, T: float, until=None, timeout_s: float | None = None):
        self.T, self.until = float(T), until
        self.timeout_s = timeout_s

    def start(self, ctx: SkillContext) -> None:
        self.t0 = ctx.t

    def step(self, ctx: SkillContext) -> Status:
        if self.until is not None and self.until(ctx):
            return Status.DONE
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


class HoldArm(Skill):
    """Claims the side's arm (and hand) and keeps their current commands at `stiff`, so an arm waiting between two steps
    does not drop to the executor's idle stiffness (executor._rest_idle_arms); DONE when until(ctx) holds (or after T)."""
    name = "hold_arm"

    def __init__(self, side: str, until=None, T: float | None = None, stiff: float = 1.0, hand: bool = True,
                 timeout_s: float | None = 15.0):
        self.side, self.until, self.T, self.stiff_v = side, until, T, float(stiff)
        self.claims = (f"{side}_arm",) + ((f"{side}_hand",) if hand else ())
        self.timeout_s = timeout_s

    def start(self, ctx: SkillContext) -> None:
        self.t0 = ctx.t

    def step(self, ctx: SkillContext) -> Status:
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_v)
        if self.until is not None and self.until(ctx):
            return Status.DONE
        if self.T is not None and ctx.t - self.t0 >= self.T:
            return Status.DONE
        return Status.RUNNING


FK_MODES = ("measured", "commanded", "clav", "lowpass")


def fk_sync(ctx: SkillContext, side: str, fk: str = "measured", state: dict | None = None, tau: float = 0.3) -> None:
    """(opt-in): set up the private model for the per-tick FK of a skill that drives only some joints
    (JointPress / PalmPress / LeverPush drive the side's arm below the clavicle, ARM[2:], plus extra_joints), before
    it puts its own commanded joints in. fk="measured" (default, the old behaviour): every joint as measured (obs), so
    the clavicle's and the trunk's own motion enters the commanded tip each tick and the full-gain Jacobian step
    answers it with an arm move; on a near-straight arm that loop can ring (sippy_cup PalmPress: 5-6 Hz, +-35 mm
    sideways before contact). "commanded": every actuated joint from the command (ctx.cmd.targets; the root
    stays measured): the drive is open loop on the command. "clav": only the side's two clavicle joints from the
    command, the rest measured (keeps the absorption of a trunk lean that sags; cuts the clavicle loop). "lowpass": the
    side's clavicles and the trunk as measured but first-order low-passed (time constant tau s, updated once per tick
    in `state`, a dict the skill owns and empties at its start): the static sag is still compensated (what "measured"
    buys: kettle_fill's lid flick and pet_water_bowl's lever lift FAIL with "commanded"), the
    loop's gain at the arm's few-Hz sway is cut ~10x."""
    if fk not in FK_MODES:
        raise ValueError(f"fk={fk!r}: expected one of {FK_MODES}")
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    if fk == "commanded":
        k.set_commanded(ctx.cmd.targets)
    elif fk == "clav":
        idx = ctx.cmd.index
        k.set_commanded({n: float(ctx.cmd.targets[idx[n]]) for n in (f"{side}_clav_elev", f"{side}_clav_prot")
                         if n in idx})
    elif fk == "lowpass":
        from hoigenbench.skills.kin import TRUNK
        if state is None:
            raise ValueError("fk='lowpass' needs the skill's state dict")
        if state.get("t") != ctx.t:
            names = [n for n in (f"{side}_clav_elev", f"{side}_clav_prot", *TRUNK) if n in ctx.cmd.index]
            m = k.get(names)
            f = state.get("q")
            if f is None:
                f = dict(m)
            else:
                a = 1.0 - math.exp(-float(ctx.dt) / max(float(tau), 1e-3))
                f = {n: f[n] + a * (m[n] - f[n]) for n in m}
            state["q"], state["t"] = f, ctx.t
        k.set_commanded(state["q"])


def hand_force(ctx: SkillContext, side: str, parts) -> float:
    """Summed contact force (N) of the side's hand links on `parts` this tick (obs contacts)."""
    return B.part_force(ctx, side, parts)


class JointPress(Skill):
    """Press a fixed button / lever with the pointing hand, in joint space (no ArmDriver): the commanded arm posture is
    moved by one damped Jacobian step per tick (kin.jacobian_step at the COMMANDED posture, wrist orientation held) so
    that the commanded index tip runs along -normal from where the reach left it; the tip is also kept on the button's
    axis from the measured fingertip. Force-limited seek: the depth s grows at v_free (before touch) / v_press while the
    hand's force on `parts` is under F_set, holds up to F_max, backs off above it; done(ctx) -> hold hold_s -> retract
    (back to the start posture on a min-jerk joint path over retract_T); DONE when the force is gone.
    FAILED when s passes seek_max without done(ctx). Why not button.ButtonPress: its ArmDriver re-solve at the press
    start dropped the standing body's hand onto the hip (toilet_flush dev run).
    extra_joints (opt-in): more joints the Jacobian may move (e.g. TRUNK_FLEX: a standing person bends forward to
    press a low lever; toilet_flush on body v4 ran the elbow into full extension 9 mm above the lever); any
    trunk joint adds the "trunk" claim. Default () = the arm below the clavicle only (unchanged).
    fk (opt-in): "measured" (default, unchanged) | "commanded" | "clav" | "lowpass" (time constant
    fk_tau s): where the per-tick FK takes the joints the press does not drive (fk_sync)."""
    name = "joint_press"

    def __init__(self, side: str, point, normal, parts, done, *, hand_q: dict | None = None, F_touch: float = 0.5,
                 F_set: float = 9.0, F_max: float = 13.0, v_free: float = 0.04, v_press: float = 0.03,
                 hold_s: float = 0.2, retract: float = 0.03, retract_T: float = 0.7, seek_max: float = 0.08,
                 k_axis: float = 3.0, v_axis: float = 0.03, axis_max: float = 0.03, stiff_press: float = 1.3,
                 dq_max: float = 0.02, timeout_s: float = 8.0, extra_joints: tuple = (), fk: str = "measured",
                 fk_tau: float = 0.3):
        if fk not in FK_MODES:
            raise ValueError(f"fk={fk!r}: expected one of {FK_MODES}")
        self.fk, self.fk_tau, self._fk_state = fk, float(fk_tau), {}
        self.side, self.point, self.done = side, point, done
        self.extra_joints = tuple(extra_joints)
        self.nrm = np.asarray(normal, float) / np.linalg.norm(normal)
        self.parts = (parts,) if isinstance(parts, str) else tuple(parts)
        self.hand_q = dict(hand_q) if hand_q else B.point_q(side)
        self.F_touch, self.F_set, self.F_max = F_touch, F_set, F_max
        self.v_free, self.v_press, self.hold_s = v_free, v_press, hold_s
        self.retract, self.retract_T, self.seek_max = retract, retract_T, seek_max
        self.k_axis, self.v_axis, self.axis_max = k_axis, v_axis, axis_max
        self.stiff_press, self.dq_max = stiff_press, dq_max
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if any(
            j.split("_")[0] in ("Spine1", "Spine2", "Chest") for j in self.extra_joints) else ())
        self.timeout_s = timeout_s

    def _btn(self, ctx):
        return np.asarray(self.point(ctx) if callable(self.point) else self.point, float)

    def _fk_cmd(self, ctx):
        k = ctx.kin
        fk_sync(ctx, self.side, self.fk, self._fk_state, self.fk_tau)
        k.set_commanded({**self.qc, **self.hand_q})
        k.mj.mj_kinematics(k.m, k.d)
        return np.asarray(k.site(B.tip_site(self.side)), float).copy(), k.wrist(self.side).R.copy()

    def _tip_meas(self, ctx):
        ctx.kin.sync(ctx.obs["mj_qpos"])
        return np.asarray(ctx.kin.site(B.tip_site(self.side)), float).copy()

    def start(self, ctx: SkillContext) -> None:
        from hoigenbench.skills.kin import ARM
        from hoigenbench.skills.reach import commanded
        self.names = [f"{self.side}_{j}" for j in ARM[2:]] + list(self.extra_joints)
        self.qc = commanded(ctx, self.names)
        self.q_start = dict(self.qc)                     # the retract returns here (joint space)
        self._fk_state = {}                              # fk="lowpass" filter (restarts with the step)
        self.tip0, self.R0 = self._fk_cmd(ctx)
        self.s, self.lat = 0.0, np.zeros(3)
        self.phase, self.t_phase, self.touch, self.peak = "seek", ctx.t, None, 0.0
        meas = self._tip_meas(ctx)
        ctx.mark(skill=self.name, side=self.side, event="start",
                 tip_err_mm=np.round((meas - self._btn(ctx)) * 1e3, 1).tolist(),
                 cmd_vs_meas_mm=np.round((self.tip0 - meas) * 1e3, 1).tolist())

    def _drive(self, ctx) -> None:
        """Move the commanded posture so its tip is at tip0 - s n + lat (one or a few damped Jacobian steps)."""
        from hoigenbench.skills.kin import rotvec
        from hoigenbench.skills.reach import write
        goal = self.tip0 - self.s * self.nrm + self.lat
        for _ in range(2):
            tip, R = self._fk_cmd(ctx)
            dp = goal - tip
            if float(np.linalg.norm(dp)) < 2e-4:
                break
            dq = ctx.kin.jacobian_step(self.side, dp, rotvec(self.R0 @ R.T), joints=self.names)
            for n, v in dq.items():
                self.qc[n] += float(np.clip(v, -self.dq_max, self.dq_max))
        write(ctx, {**self.qc, **self.hand_q})

    def step(self, ctx: SkillContext) -> Status:
        dt = ctx.dt
        ctx.cmd.stiff(f"{self.side}_hand", 1.3)
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_press if self.touch is not None else 1.0)
        F = hand_force(ctx, self.side, self.parts)
        self.peak = max(self.peak, F)
        if self.phase == "seek":
            if F < self.F_touch:                         # keep the measured tip on the button's axis until the touch
                e = self._btn(ctx) - self._tip_meas(ctx)
                e = e - float(e @ self.nrm) * self.nrm
                d = self.k_axis * dt * e
                n = float(np.linalg.norm(d))
                if n > self.v_axis * dt:
                    d *= self.v_axis * dt / n
                self.lat = self.lat + d
                m = float(np.linalg.norm(self.lat))
                if m > self.axis_max:
                    self.lat *= self.axis_max / m
            if F > self.F_touch and self.touch is None:
                self.touch = self.s
                ctx.mark(skill=self.name, event="touch", seek_mm=round(self.s * 1e3, 1))
            if self.done(ctx):
                self.phase, self.t_phase = "hold", ctx.t
                ctx.mark(skill=self.name, event="done", F=round(F, 1), peak=round(self.peak, 1),
                         seek_mm=round(self.s * 1e3, 1))
            elif F > self.F_max:
                self.s = max(0.0, self.s - self.v_press * dt)
            elif F < self.F_set:
                self.s += (self.v_free if self.touch is None else self.v_press) * dt
            if self.s > self.seek_max:
                ctx.mark(skill=self.name, event="failed", reason="not done", peak=round(self.peak, 1))
                return Status.FAILED
        elif self.phase == "hold":
            if F > self.F_max:
                self.s = max(0.0, self.s - self.v_press * dt)
            if ctx.t - self.t_phase >= self.hold_s:
                self.phase, self.t_phase, self.s0 = "retract", ctx.t, self.s
        elif self.phase == "retract":
            # back to the posture the press started from (the reach's end, `gap` above the button) on a minimum-jerk
            # JOINT path: Jacobian steps along the retreat flicked the hand at 2-3.7 m/s (toilet_flush dev run)
            from hoigenbench.skills.reach import blend, write
            if not hasattr(self, "q_hold"):
                self.q_hold = dict(self.qc)
            u = min(1.0, (ctx.t - self.t_phase) / self.retract_T)
            u = u * u * u * (10 - 15 * u + 6 * u * u)
            self.qc = blend(self.q_hold, self.q_start, u)
            write(ctx, {**self.qc, **self.hand_q})
            if u >= 1.0 and F < 0.05:
                ctx.mark(skill=self.name, event="released", peak=round(self.peak, 1))
                return Status.DONE
            return Status.RUNNING
        self._drive(ctx)
        return Status.RUNNING


def posture_now(ctx: SkillContext, side: str, trunk: bool = True) -> dict:
    """The commanded arm + hand (+ trunk) targets now: record at build time for JointHome."""
    from hoigenbench.skills.kin import ARM, TRUNK
    from hoigenbench.skills.reach import commanded, hand_actuators
    names = [f"{side}_{j}" for j in ARM] + list(hand_actuators(ctx, side)) + (list(TRUNK) if trunk else [])
    return commanded(ctx, names)


class JointHome(Skill):
    """Return the arm, hand (and trunk, if q_home has trunk joints) to a recorded posture along a minimum-jerk joint
    path of T s (then hold_s at it): the standing body's arm comes back to its hanging posture without a Cartesian
    detour (the library Home's wrist path from in front of the hip ran the hand / forearm into the hip at 57-67 N,
    toilet_flush dev run). Joint names not in the command are ignored."""
    name = "joint_home"

    def __init__(self, side: str, q_home: dict, T: float = 1.8, hold_s: float = 0.2, stiff: float = 1.0,
                 via_dp=None, timeout_s: float = 6.0):
        self.side, self.q1, self.T, self.hold_s, self.stiff_v = side, dict(q_home), float(T), float(hold_s), stiff
        self.via_dp = None if via_dp is None else np.asarray(via_dp, float)
        trunk = any(not (k.startswith("L_") or k.startswith("R_")) for k in self.q1)
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ())
        self.timeout_s = timeout_s

    def start(self, ctx: SkillContext) -> None:
        from hoigenbench.skills.reach import commanded
        self.q0 = commanded(ctx, list(self.q1))
        self.q1 = {k: v for k, v in self.q1.items() if k in self.q0}
        self.qc = None
        if self.via_dp is not None:
            # via_dp: the wrist first moves by this (world) while the joints head home: the path is a quadratic Bezier
            # in joint space through q_via (the start posture + via_dp by damped Jacobian steps, arm joints only) at
            # its middle, so one smooth movement leaves an obstacle first (no stop at the via)
            from hoigenbench.skills.kin import ARM
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(self.q0)
            k.mj.mj_kinematics(k.m, k.d)
            p0 = np.asarray(k.wrist(self.side).p, float).copy()
            arm = [f"{self.side}_{j}" for j in ARM[2:]]
            qv = dict(self.q0)
            for _ in range(8):
                dp = p0 + self.via_dp - np.asarray(k.wrist(self.side).p, float)
                for n, v in k.jacobian_step(self.side, dp, None, joints=arm).items():
                    qv[n] = qv.get(n, 0.0) + v
                k.set_commanded(qv)
                k.mj.mj_kinematics(k.m, k.d)
            k.sync(ctx.obs["mj_qpos"])
            self.qc = {n: 2.0 * qv[n] - 0.5 * (self.q0[n] + self.q1[n]) for n in self.q1}
        self.t0 = ctx.t

    def step(self, ctx: SkillContext) -> Status:
        from hoigenbench.skills import motion as M
        from hoigenbench.skills.reach import blend, write
        u = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T))
        if self.qc is None:
            write(ctx, blend(self.q0, self.q1, u))
        else:
            write(ctx, {n: (1 - u) ** 2 * self.q0[n] + 2 * u * (1 - u) * self.qc[n] + u * u * self.q1[n] for n in self.q1})
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_v)
        return Status.DONE if ctx.t - self.t0 >= self.T + self.hold_s else Status.RUNNING
