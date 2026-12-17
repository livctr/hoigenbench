"""Precision grasps on small objects: tripod and pad pinches, and carrying a light free object in them.

`grasp.py` re-exports TripodPinch / PadPinch from here.

    TripodPinch(side, obj, shape, grip=0.6)     thumb + index + middle pads on a cap / lid / knob (grasping type 14)
    PadPinch(side, obj, shape)                  thumb-index pad opposition (pills, cards, tabs; types 9 / 24 / 33)
    PinchCarry(side, obj, goal, T)              move a light pinched object (object frame, arm + hand)
    PinchHold(side, obj, shape)                 the hand lane alone (Lift / Carry / Place move the arm)
    PinchRelease(side, obj, shape)              unload, open radially, withdraw up the object's axis
    PinchGrip                                   the per-digit tip-force loop the three above share
    sync_driver(ctx, side, p, R, sol)           keep the side's ArmDriver at a command this module wrote

The validated recipe for a light free object (3 / 3 tuned + 5 / 5 held-out on the 3 g
cap): TripodPinch(F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0), then PinchCarry(grip_mode="depth",
F_floor_N=1.0, grip_kw={"stiff_hand": 0.5}) for lift / carry / place (lower_to_contact=True), then PinchRelease.

Closure is contact-gated: the wrist comes down the object's axis from wherever the reach left it (`standoff` m back
along `shape`'s approach direction) at `seek_mm_s`; the first pad to touch stops the approach, then the pads close to
a = 1 + squeeze over close_T with the efforts set first; DONE when the tripod predicate (exactly the three tips on the
object, nothing else, tips on the side wall, azimuth gap <= 180 deg: the rubric's rule, _b2util.tripod_state) has
held 0.2 s. The skill leaves `grasp_T_<obj>` (object frame in the hand frame), `q_contact_<obj>` (the hand at first
contact, for the regulator's alpha), `pinch_a_<obj>` (the closure depth) and `pinch_az_<obj>` (the thumb azimuth
about the object axis) on the blackboard. The in-hand roll (grasping.tripod_roll) is exposed for twist.TwistStrokes
through `shape.at(a, roll=r)`.

PinchCarry controls the OBJECT frame (goal = a kin.Pose for the object's base frame), mapped to the wrist through
`grasp_T_<obj>`, along one bell-shaped PoseTrack, closed-loop on the measured object pose (a slow integral correction
of the measured error, no stop-go). The grip runs through hoigenbench.skills.grip.GripRegulator with the object's
mass from the scene (the regulator's low-load regime: efforts at the channel floor, alpha regulating the closure
depth so the light object is neither crushed out of the pinch nor dropped) and the planned object acceleration fed
forward. `lower_to_contact=True` ends the carry as soon as the object rests on its support (a place), at low arm
stiffness; `until_m` is the arrival tolerance otherwise.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from . import _b2util as U
from .context import GRIPS, STIFF, Skill, SkillContext, Status


def sync_driver(ctx: SkillContext, side: str, p, R, sol=None) -> None:
    """Keep the ArmDriver (reach.ArmDriver, the side's shared arm state) consistent with an arm command this module
    wrote itself: its commanded wrist is this one and its track is dropped, so the next driver skill (Lift, Carry,
    Place, Release, Home) starts from here. Without it the driver kept the Reach's last wrist command and a Release
    after a carried pinch jumped the hand back to the reach's pose (the cap dragged 10 cm)."""
    try:
        from .reach import ArmDriver
        drv = ArmDriver.of(ctx, side)
    except Exception:
        return
    drv.wrist_cmd = (np.asarray(p, float).copy(), np.asarray(R, float).copy())
    drv.mode, drv.track, drv.obj, drv.cap = None, None, None, None
    if sol is not None and getattr(sol, "targets", None):
        drv.targets = dict(sol.targets)
        drv.ik = sol
    drv.vel = {}


class TripodPinch(Skill):
    name = "tripod_pinch"
    FINGERS = ("thumb", "index", "middle")

    def __init__(self, side: str, obj: str, shape, *, grip: float = 0.6, close_T: float = 0.3, squeeze: float = 0.15,
                 seek_mm_s: float = 60.0, touch_N: float = 0.5, hold_s: float = 0.2, az: float | None = None,
                 region_h: float | None = None, stiff_arm: float = 1.0, a_max: float = 2.5, dz: float = 0.0,
                 min_tips: int = 3, F_tip_N: float | None = None, k_force: float = 2.5, timeout_s: float = 3.5,
                 relieve_N: float | None = 4.0, touch_hold: bool = False, window_s: float = 1.6,
                 home_off=None, home_ki: float = 0.0, home_clip: float = 0.015, feel_lost: bool = False,
                 ik_kw: dict | None = None, seek_through_N: float | None = None, a_start: dict | None = None,
                 center: bool = False, arrive_mm: float = 5.0, fingers: tuple | None = None, view_fn=None,
                 state_fn=None, a_seek: float | None = None, seek_over_m: float = 0.015, stop_fn=None,
                 stop_lift_m: float = 0.0, center_ik_free: bool | None = None):
        self.side, self.obj, self.shape, self.grip, self.close_T, self.squeeze = side, obj, shape, grip, close_T, squeeze
        # (the precision family, hoigenbench/grasp/families/precision.py; all None = the behaviour before):
        # fingers: the digits this pinch uses (default the class's FINGERS); view_fn(ctx) -> the contact frame the shape
        # is placed on (an ObjectView-like object: base, axis, radius_at; e.g. a virtual vertical axis through a pinch
        # site of a pen lying on the table) instead of the object's own frame; state_fn(ctx, tips) -> (ok, info) the
        # grasp check instead of the rubric's tripod predicate; a_seek: the aperture held during the seek (else the
        # blackboard's pinch_a_<obj>, default 0 = the preshape); seek_over_m: how far past the contact pose the seek's
        # command runs (sag compensation; 15 mm as before)
        if fingers is not None:
            self.FINGERS = tuple(fingers)
        self.view_fn, self.state_fn, self.a_seek, self.seek_over_m = view_fn, state_fn, a_seek, float(seek_over_m)
        # stop_fn(ctx) -> bool: also ends the descent (e.g. a fingertip touching the table beside a low object: people
        # pick a pill or a coin with the fingertips on the table); then the command is frozen at the MEASURED standoff
        # (+ stop_lift_m) instead of the commanded one (no press into the support) and no digit feels further down
        self.stop_fn, self.stop_lift_m = stop_fn, float(stop_lift_m)
        self.center_ik_free = center_ik_free    # True: U.tripod_center_offset(ik_free=True) (no arm solve)
        self.support_stopped = False
        # arrive_mm: the seek has arrived when the measured hand is within this of the contact pose along the axis
        # (5 mm: the arm's usual 1-4 mm sag; a smaller value makes a sagging arm keep descending)
        self.arrive_m = 1e-3 * float(arrive_mm)
        self.seek_mm_s, self.touch_N, self.hold_s, self.az, self.region_h = seek_mm_s, touch_N, hold_s, az, region_h
        self.stiff_arm, self.a_max, self.dz, self.timeout_s = stiff_arm, a_max, dz, timeout_s
        self.min_tips = min_tips                 # < len(FINGERS): accept a degraded pinch (reported on the blackboard)
        # F_tip_N: each digit closes until ITS tip presses this hard (a per-digit force goal: 3-4 N for a twist, the
        # 0.6 N floor for a carry); None: the depth rule (touch depth + squeeze). The depth rule left the first digit
        # to touch at 0.5 N against 7-9 N on the others).
        self.F_tip_N, self.k_force = F_tip_N, k_force
        self.relieve_N = relieve_N              # depth rule: a digit above this force backs its depth off
        # touch_hold (with F_tip_N): each digit stops at its first-contact depth + squeeze and only TRIMS that depth
        # toward F_tip_N at k_force /s (+-0.4 / +0.8 units); a digit that loses the wall re-closes slowly (0.5 /s).
        # On a cap that swings with a hand-held bottle the fast loop hunted (each push moved the cap off the other
        # tips), while frozen targets let the cap settle into the pinch within 0.35 s.
        # window_s: the tripod may form (and hold hold_s) any time within close_T + window_s of first contact.
        self.touch_hold, self.window_s = touch_hold, window_s
        # homing: a world offset added to the commanded wrist goal (home_off: the arm's sag the caller
        # already measured, e.g. TwistStrokes' turn) and, with home_ki > 0, a lateral integral of the measured hand's
        # error from the goal while nothing touches (the seek). Without it a re-grip that did not come from a Reach
        # (whose ArmDriver homes) landed 4-10 mm off the cap and closed on one digit.
        self.home_off0, self.home_ki, self.home_clip = home_off, home_ki, home_clip
        self.feel_lost = feel_lost
        # ik_kw: keywords for the per-tick arm solve (a re-grip passes iters < 100 so the kinematics layer
        # does not restart from canonical seeds, the 4-deg margins its window was planned with and the posture it is
        # in as q_nom; with the defaults a re-grip at the window's edge restarted every tick, the clavicle swung 20
        # deg and the hand stalled 30-40 mm off its command)
        self.ik_kw = dict(ik_kw or {})
        self.seek_through_N = seek_through_N
        self.a_start = dict(a_start) if a_start else None
        self.center, self._off = center, None
        self.claims = (f"{side}_arm", f"{side}_hand")

    # -- geometry ------------------------------------------------------------------------------------------------
    def _h(self) -> float:
        return float(self.region_h if self.region_h is not None else self.shape.options.get("h", 0.011))

    def _view(self, ctx: SkillContext):
        return self.view_fn(ctx) if self.view_fn is not None else ctx.scene.obj(self.obj)

    def _frame(self, ctx: SkillContext):
        o = self._view(ctx)
        return np.asarray(o.base, float), U.unit(o.axis)

    def disturbed(self, ctx: SkillContext, move_m: float = 0.02, tilt_deg: float = 20.0) -> bool:
        """The object moved or tipped since the pinch started (a knock): the goal must not be chased."""
        c, axis = self._frame(ctx)
        return bool(np.linalg.norm(c - self.c0) > move_m or math.degrees(math.acos(float(np.clip(axis @ self.axis0, -1, 1)))) > tilt_deg)

    def wrist_goal(self, ctx: SkillContext, standoff: float):
        # during the close the contact frame is the object's pose at first contact: a cap the closing digits push
        # must not drag the wrist after it (the goal chased a tipping cap on the first shape: 2.8 m/s swings)
        o = self.o_frozen if getattr(self, "o_frozen", None) is not None else self._view(ctx)
        g = self.shape.wrist_for(o, region=(self._h(), self.az), standoff=standoff + self.dz)
        off = self._center(ctx, o)
        if off is not None and np.any(off):
            from .kin import Pose
            return Pose(np.asarray(g.p, float) + np.asarray(g.R, float) @ off, g.R)
        return g

    def _center(self, ctx: SkillContext, o):
        """center=True: the hand-frame offset that centres the shape's digits on the part (U.tripod_center_offset)."""
        if not self.center:
            return None
        if getattr(self, "_off", None) is None:
            if self.center_ik_free is None:
                self._off = U.tripod_center_offset(ctx, self.side, self.shape, o, self._h(), az=self.az if self.az is not None else -60.0)
            else:
                self._off = U.tripod_center_offset(ctx, self.side, self.shape, o, self._h(),
                                                   az=self.az if self.az is not None else -60.0, ik_free=self.center_ik_free)
        return self._off

    # -- lifecycle -----------------------------------------------------------------------------------------------
    def start(self, ctx: SkillContext) -> None:
        U.claim_arm(ctx, self.side, self)
        c, axis = self._frame(ctx)
        self.c0, self.axis0 = c.copy(), axis.copy()
        p_h, R_h = U.hand_pose(ctx, self.side)
        if self.az is None:
            # keep the thumb where the reach put it: the azimuth whose contact pose has the hand's rotation about the
            # object axis (the shape's own convention: wrist_for(region=(h, az)) turns the az-0 pose about the axis
            # by az). The earlier estimate, the hand's -y axis projected off the axis, is 76 deg off on the tripod
            # (the first shape; the harness always passed az): the contact pose swung 21 cm sideways
            R_ref = self.shape.wrist_for(self._view(ctx), region=(self._h(), 0.0), standoff=0.0).R
            self.az = U.wrap_deg(math.degrees(U.angle_about(R_ref, R_h, axis)))
        goal0 = self.wrist_goal(ctx, 0.0)
        # current standoff of the commanded wrist along the approach axis (from the private model, not the sagging arm)
        ctx.kin.set_commanded(ctx.cmd.targets)
        p_cmd = ctx.kin.wrist(self.side).p
        self.s0 = max(0.0, float((p_cmd - goal0.p) @ axis))
        self.t0 = ctx.t
        self.phase = "seek"
        self.a = float(ctx.blackboard.get(f"pinch_a_{self.obj}", 0.0)) if self.a_seek is None else float(self.a_seek)
        self.s_track = U.ScalarTrack(self.s0)
        # the command runs on past the contact pose (sag compensation); the stop is measured, not commanded
        ov = self.seek_over_m
        self.s_track.add(ctx.t, max((self.s0 + ov) / max(self.seek_mm_s * 1e-3, 1e-6), 0.5), -ov)
        self.s_frozen = None
        self.o_frozen = None
        self.a_hold = None
        self.t_touch = None
        self.t_ok_since = None
        self.off = np.zeros(3) if self.home_off0 is None else np.asarray(self.home_off0, float).copy()
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_arm)
        ctx.blackboard["stroke_phase"] = ctx.blackboard.get("stroke_phase", "approach")

    def _seek_af(self, t: float) -> dict:
        """Per-digit depths during the seek: the scalar preshape, or (a_start) each digit pre-closed toward the depth
        it is known to touch at, ramped over 0.25 s, so the three pads arrive on the part together (a re-grip whose
        middle closed last spent 0.5 s per stroke on thumb + index alone: half the rubric tripod's failures)."""
        if not self.a_start:
            return {f: self.a for f in self.FINGERS}
        u = U.minjerk((t - self.t0) / 0.25)
        return {f: self.a + u * (self.a_start.get(f, self.a) - self.a) for f in self.FINGERS}

    def _apply_hand(self, ctx: SkillContext, af: dict) -> None:
        U.apply_targets(ctx, U.hand_targets_per_finger(self.shape, af))
        a = max(af.values()) if af else 0.0
        e = self.grip * min(1.0, max(0.0, a))           # the efforts rise with the closure, set before the squeeze
        U.set_efforts(ctx, self.shape.channels, max(e, 0.05))
        U.set_efforts(ctx, self.shape.idle, 0.1)

    def step(self, ctx: SkillContext) -> Status:
        t = ctx.t
        tips = U.tip_forces(ctx, self.side, self.obj, self.FINGERS)
        touching = any(f >= self.touch_N for f in tips.values())
        if self.disturbed(ctx):
            ctx.mark(skill=self.name, event="disturbed", phase=self.phase, tips=tips)
            return Status.FAILED
        if self.phase == "seek":
            s = self.s_track.at(t)
            _, axis = self._frame(ctx)
            p_h, _ = U.hand_pose(ctx, self.side)
            d = p_h - self.wrist_goal(ctx, 0.0).p
            s_meas = float(d @ axis)
            lateral = float(np.linalg.norm(d - s_meas * axis))
            # arrival is measured: on the axis (lateral < 12 mm) and down to the contact pose; a hand still on its
            # way (an overlapped reach handed over early: s_meas -32 mm, 0 N, closed in the air) waits
            # the real arm stops 1-4 mm short of the commanded contact pose (sag); the command runs on to -15 mm
            arrived = lateral <= 0.012 and s_meas <= self.arrive_m
            if not touching and not arrived and s <= -self.seek_over_m + 1e-4 and t >= self.s_track.t_end + 0.5:
                ctx.mark(skill=self.name, event="not_arrived", s_meas_mm=1e3 * s_meas, lateral_mm=1e3 * lateral)
                return Status.FAILED
            # seek_through_N: a light touch (< seek_through_N) does not end the descent before the hand has
            # arrived; on a tilted cap the thumb touches first, low, and the fingers then curled over the cap's top
            # (the stroke re-grips)
            stop = (touching or arrived) if self.seek_through_N is None else (
                arrived or any(f >= self.seek_through_N for f in tips.values()))
            if not stop and self.stop_fn is not None and bool(self.stop_fn(ctx)):
                stop = self.support_stopped = True
            if stop:
                import copy as _copy
                self.phase = "close"
                self.t_touch = t
                self.o_frozen = _copy.copy(self._view(ctx))
                self.s_frozen = self.s_touch0 = (max(s, s_meas + self.stop_lift_m) if self.support_stopped else s)
                ctx.blackboard[f"q_contact_{self.obj}"] = ctx.hands[self.side].measured(ctx.obs)
                # contact-gated close per digit: each finger closes from the preshape until it feels the object,
                # then holds at touch depth + squeeze; a finger that never touches keeps closing to a_max
                self.a_f = self._seek_af(t)
                self.a_hold = {}
                self.a_touch = {}
                ctx.mark(skill=self.name, event="contact", s_cmd_mm=1e3 * s, s_meas_mm=1e3 * s_meas, tips=tips,
                         lateral_mm=round(1e3 * lateral, 2), home_off_mm=[round(1e3 * float(v), 2) for v in self.off],
                         center_mm=None if self._off is None else [round(1e3 * float(v), 2) for v in self._off])
        else:
            # a digit that has not found the wall after the close: feel down the axis for the skirt (<= 8 mm, 10 mm/s).
            # feel_lost: also a digit that touched and lost the wall again (a pad landed on the cap's top
            # edge and slid off it: the stroke re-grips, middle 0.9 -> 0 N)
            missing = len(self.a_hold) < len(self.FINGERS) if self.a_hold is not None else False
            if self.feel_lost and self.a_hold is not None:
                missing = missing or any(tips.get(f, 0.0) < self.touch_N for f in self.FINGERS)
            if missing and not self.support_stopped and t - self.t_touch > self.close_T and self.s_frozen > self.s_touch0 - 0.008:
                self.s_frozen -= 0.010 * ctx.dt
            s = self.s_frozen
        goal = self.wrist_goal(ctx, s)
        if self.home_ki > 0 and self.phase == "seek" and not touching:
            _, axis_h = self._frame(ctx)
            p_m, _ = U.hand_pose(ctx, self.side)
            e = goal.p - p_m
            e_lat = e - float(e @ axis_h) * axis_h
            self.off = U.clip_norm(self.off + self.home_ki * ctx.dt * e_lat, self.home_clip)
        p_goal = goal.p + self.off
        sol = U.solve_arm(ctx, self.side, p_goal, goal.R, **self.ik_kw)
        U.apply_targets(ctx, sol.targets)
        sync_driver(ctx, self.side, p_goal, goal.R, sol)
        ctx.blackboard["pinch_diag"] = {"ik_mm": round(1e3 * sol.pos_err_m, 1), "ik_deg": round(math.degrees(sol.rot_err_rad), 1),
                                        "phase": self.phase, "note": getattr(sol, "note", "")}
        if self.phase == "seek":
            self._apply_hand(ctx, self._seek_af(t))
        else:
            rate = (1.0 + self.squeeze) / max(self.close_T, 0.1)        # the shape's close in close_T, then on
            for f in self.FINGERS:
                F_f = tips.get(f, 0.0)
                if self.F_tip_N is not None and self.touch_hold:
                    if F_f >= self.touch_N:
                        if f not in self.a_touch:
                            self.a_touch[f] = self.a_f[f]
                            self.a_hold[f] = self.a_f[f] + self.squeeze
                        else:
                            step = self.k_force * ctx.dt * math.log(self.F_tip_N / max(F_f, 0.1))
                            self.a_hold[f] = float(np.clip(self.a_hold[f] + step, self.a_touch[f] - 0.4, self.a_touch[f] + 0.8))
                    elif f in self.a_touch:
                        self.a_hold[f] = min(self.a_touch[f] + 0.8, self.a_hold[f] + 0.5 * ctx.dt)
                    if f in self.a_hold:
                        d = float(np.clip(self.a_hold[f] - self.a_f[f], -rate * ctx.dt, rate * ctx.dt))
                        self.a_f[f] += d
                    else:
                        self.a_f[f] = min(self.a_max, self.a_f[f] + rate * ctx.dt)
                    continue
                if self.F_tip_N is not None and F_f >= self.touch_N:
                    # force-driven: the digit's depth follows log(F_goal / F) (multiplicative, k_force /s)
                    self.a_hold[f] = True
                    step = self.k_force * ctx.dt * math.log(self.F_tip_N / max(F_f, 0.1))
                    self.a_f[f] = float(np.clip(self.a_f[f] * math.exp(step) if self.a_f[f] > 0.3 else self.a_f[f] + 0.5 * step,
                                                0.0, self.a_max))
                elif f in self.a_hold and self.F_tip_N is None:
                    if self.relieve_N is not None and F_f > self.relieve_N:
                        # a digit pressing far harder than a pinch needs (the first to touch, pushed by the arrival:
                        # the thumb at 7.1 N) eases off instead of holding its depth
                        self.a_hold[f] = max(0.0, min(self.a_hold[f], self.a_f[f]) - 0.6 * ctx.dt)
                        self.a_f[f] = self.a_hold[f]
                    else:
                        self.a_f[f] = min(self.a_hold[f], self.a_f[f] + rate * ctx.dt)
                elif F_f >= self.touch_N and self.F_tip_N is None:
                    self.a_hold[f] = self.a_f[f] + self.squeeze
                else:
                    self.a_f[f] = min(self.a_max, self.a_f[f] + rate * ctx.dt)
            self._apply_hand(ctx, self.a_f)
            if self.state_fn is not None:
                ok, inf = self.state_fn(ctx, tips)
            else:
                ok, inf = U.tripod_state(ctx, self.side, self.obj, self.shape.radius, self.touch_N)
            if ok and self.F_tip_N is not None:
                ok = all(0.5 * self.F_tip_N <= tips.get(f, 0.0) <= 2.0 * self.F_tip_N for f in self.FINGERS)
            if ok:
                self.t_ok_since = self.t_ok_since or t
                if t - self.t_ok_since >= self.hold_s:
                    bb = ctx.blackboard
                    bb[f"grasp_T_{self.obj}"] = U.grasp_transform(ctx, self.side, self.obj)
                    bb[f"grasp_Tc_{self.obj}"] = U.grasp_transform_cmd(ctx, self.side, self.obj)
                    bb[f"pinch_af_{self.obj}"] = dict(self.a_f)
                    bb[f"pinch_a_{self.obj}"] = float(max(self.a_f.values()))
                    bb[f"pinch_az_{self.obj}"] = self.az
                    bb[f"pinch_shape_{self.obj}"] = self.shape
                    bb[f"grasp_shape_{self.obj}"] = self.shape
                    bb.pop(f"pinch_degraded_{self.obj}", None)
                    # a new pinch is a new grip: a PinchGrip left from an earlier carry of this object (the lid phase
                    # before a re-pinch) would restart the next carry from that grip's depths)
                    bb.pop(f"pinch_grip_{self.obj}", None)
                    ctx.mark(skill=self.name, event="done", tips=tips, gap_deg=inf["gap_deg"], af=dict(self.a_f))
                    return Status.DONE
            else:
                self.t_ok_since = None
                if t - self.t_touch > self.close_T + self.window_s:
                    n_on = sum(1 for f in self.FINGERS if tips.get(f, 0.0) >= self.touch_N)
                    if n_on >= self.min_tips and not inf["others"]:
                        # a degraded pinch (fewer digits than the shape): accepted when the caller allows it, and
                        # written down so the result says which digits held
                        bb = ctx.blackboard
                        bb[f"grasp_T_{self.obj}"] = U.grasp_transform(ctx, self.side, self.obj)
                        bb[f"grasp_Tc_{self.obj}"] = U.grasp_transform_cmd(ctx, self.side, self.obj)
                        bb[f"pinch_af_{self.obj}"] = dict(self.a_f)
                        bb[f"pinch_a_{self.obj}"] = float(max(self.a_f.values()))
                        bb[f"pinch_az_{self.obj}"] = self.az
                        bb[f"pinch_shape_{self.obj}"] = self.shape
                        bb[f"grasp_shape_{self.obj}"] = self.shape
                        bb[f"pinch_degraded_{self.obj}"] = inf["missing"]
                        bb.pop(f"pinch_grip_{self.obj}", None)
                        ctx.mark(skill=self.name, event="done_degraded", tips=tips, missing=inf["missing"], af=dict(self.a_f))
                        return Status.DONE
                    ctx.mark(skill=self.name, event="failed", info=inf, af=dict(self.a_f))
                    return Status.FAILED
        return Status.RUNNING


class PadPinch(TripodPinch):
    name = "pad_pinch"
    FINGERS = ("thumb", "index")


class PinchGrip:
    """Per-digit tip-force control of a pinch on a light object (2026-11-13). Generic: any pinch shape (its
    `channels` name the digits), any object (mass from the scene), either hand.

    Why not the regulator's common effort scale + one closure depth (grip.GripRegulator): on a 3 g cap the force a
    tip presses is set by posture (v3 fingers: 1.5-3.5 N per mm of target past contact, API.md 4.5), so one depth
    for three digits leaves the stiffest digit with the load and the others at the edge of contact, and a retreat
    of the common depth drops every tip off the wall at once (the regulator retreated alpha from
    ~4 N total to ~0.2 N in 0.1 s at the end of a lift and the cap fell). Here every digit has its own loop:

    mode "depth" (default; the validated one): efforts fixed at `effort`, each digit's
      depth tracks the goal on its own low-passed tip force (tau_F) with a dead band (`dead`, in log force), rate-
      limited, bounded to [contact - 0.3, contact + depth_max] shape units, ramped from the closing depth (no target
      step); with the hand stiffness channel at `stiff_hand` (0.5: a compliant pinch, people's low co-contraction on
      a light object) a millimetre of digit motion changes the force by a fraction of a newton instead of 1.5-3.5 N.
    mode "sat": each digit's flexion targets sit `depth_sat` (shape units; 1 unit past the shape's own
      squeeze = EXTRA_FLEX_RAD of flexion) past the depth at which the pinch closed, so its PD is saturated by its
      grip channel and the tip force is effort x cap, insensitive to millimetre posture changes; the channel effort
      tracks the per-digit goal with a multiplicative law (k_effort /s). A digit that loses the wall keeps
      closing until it finds it again (bounded by the depth), so every tip stays loaded. Two saturated opposing
      digits are a stable equilibrium (the stronger one advances until its PD desaturates). When the channel sits
      at its floor and the digit still presses more than `over` x the goal, the depth retreats (slowly) toward
      the closing depth, never below it. At the 5 % grip floor the saturated tips press 3-6 N on the cap (too much for
      3 g; 2 / 3 on the harness): kept for comparison and for heavier small objects.

    Goal per digit: max(F_floor, ratio x m |g + a| / (n mu)) with the planned acceleration (anticipation) and a
    slip / tilt reflex (the object moving > slip_mm in the hand frame within 0.1 s or tilting > tilt_deg from its
    pose at capture: goal x reflex_gain for reflex_s, after a 70 ms latency; Johansson & Westling 1987). F_floor
    0.6 N per tip is the light-object floor of grip.GripSpec (a CHOSEN value; people keep ~1 N over the slip force
    in light precision lifts, Westling & Johansson 1984)."""

    def __init__(self, info: dict, shape, af0: dict, *, mass_kg: float, mode: str = "depth", F_floor: float = 1.0,
                 ratio: float = 1.35, mu: float = 0.8, depth_sat: float = 1.0, k_effort: float = 8.0, effort: float = 0.3,
                 k_depth: float = 6.0, a_min: float = 0.6, a_max: float = 3.2, rate_max: float = 3.0, over: float = 2.0,
                 e_max: float = 0.6, slip_mm: float = 1.5, tilt_deg: float = 6.0, reflex_gain: float = 1.6,
                 reflex_s: float = 1.0, retreat: float = 0.3, ramp: float = 2.0, depth_max: float = 1.0,
                 stiff_hand: float | None = 0.5, tau_F: float = 0.06, dead: float = 0.35, e_start: dict | None = None,
                 e_ramp_s: float = 0.4, stiff_ramp: bool = False, stiff_from: float | None = None):
        self.shape, self.mode = shape, mode
        self.fingers = tuple(c.split("_")[1] for c in shape.channels)
        self.chan = {c.split("_")[1]: c for c in shape.channels}
        self.floor = float(info["grip_channels"].get("min_effective", 0.05))
        self.dt = 1.0 / float(info["control_hz"])
        self.mass, self.F_floor, self.ratio, self.mu = float(mass_kg), float(F_floor), float(ratio), float(mu)
        self.depth_sat, self.k_effort, self.effort, self.k_depth = depth_sat, k_effort, effort, k_depth
        self.a_min, self.a_max, self.rate_max, self.over, self.e_max = a_min, a_max, rate_max, over, e_max
        self.slip_mm, self.tilt_deg, self.reflex_gain, self.reflex_s = slip_mm, tilt_deg, reflex_gain, reflex_s
        self.retreat, self.ramp, self.depth_max = retreat, ramp, depth_max
        self.stiff_hand = stiff_hand            # hand stiffness channel while holding (None: leave it): a compliant
                                                # pinch (0.4-0.6) turns mm-scale jostle into small force changes
        # the measured tip force chatters tick to tick at ~1 N (soft pads at the 2 ms step: 0.25 -> 1.5 -> 0.5 N);
        # the depth loop acts on a low-passed force (tau_F) with a dead band (|log(F_goal / F)| < dead: no change),
        # else it fed the chatter back into the targets (seed 11)
        self.tau_F, self.dead = tau_F, dead
        self.F_f = {f: None for f in self.fingers}
        self.a0 = {f: float(af0.get(f, 1.15)) for f in self.fingers}       # the depth at which the pinch closed
        self.af = dict(self.a0)                                            # ramped from there (no target step)
        self.a_goal = {f: self.a0[f] + (depth_sat if mode == "sat" else 0.0) for f in self.fingers}
        self.ef = {f: (self.floor if mode == "sat" else effort) for f in self.fingers}
        # e_start: the per-digit efforts of the grip this one takes over (TwistStrokes' saturated turning
        # grip sits at the 5 % floor with deep targets); depth mode ramps from them to `effort` over e_ramp_s instead
        # of stepping 6x at the hand-over (the freed cap was squeezed out and re-caught the thread)
        self.e_start = {f: float(e_start[f]) for f in self.fingers if e_start and f in e_start} if e_start else None
        self.e_ramp_s, self.t_first = e_ramp_s, None
        # stiff_ramp: at a hand-over the hand stiffness ramps from the handing grip's (stiff_from, left on
        # the blackboard by TwistStrokes) to stiff_hand over e_ramp_s; the 1.0 -> 0.5 step at the first carry tick
        # halved every tip's force in 50 ms (thumb 2.4 -> 0.6 N, r2L_c06g seed 11)
        self.stiff_from = float(stiff_from) if (stiff_ramp and stiff_from is not None and stiff_hand is not None) else None
        self.stiff_now = stiff_hand
        self.t_stiff0 = None
        self.hist: list = []
        self.R_cap = None
        self.t_reflex_until = -1e9
        self.t_reflex_pending = None
        self.n_reflex = 0
        self.releasing = False

    def goal(self, a_planned=None) -> float:
        a = np.zeros(3) if a_planned is None else np.asarray(a_planned, float)
        load = self.mass * float(np.linalg.norm(np.array([0.0, 0.0, 9.81]) + a))
        return max(self.F_floor, self.ratio * load / (len(self.fingers) * self.mu))

    def _reflex(self, ctx: SkillContext, side: str, obj: str) -> None:
        t = ctx.t
        p_h, R_h = U.hand_pose(ctx, side)
        p_o, R_o = U.object_pose(ctx, obj)
        rel, Rrel = R_h.T @ (p_o - p_h), R_h.T @ R_o
        if self.R_cap is None:
            self.R_cap = Rrel
        self.hist.append((t, rel))
        while self.hist and self.hist[0][0] < t - 0.1 - 1e-9:
            self.hist.pop(0)
        slip = len(self.hist) >= 3 and float(np.linalg.norm(rel - self.hist[0][1])) * 1e3 > self.slip_mm
        tilt = math.degrees(math.acos(float(np.clip((Rrel[:, 2] @ self.R_cap[:, 2]), -1, 1)))) > self.tilt_deg
        if (slip or tilt) and self.t_reflex_pending is None and t > self.t_reflex_until - self.reflex_s + 0.25:
            self.t_reflex_pending = t + 0.07
        if self.t_reflex_pending is not None and t >= self.t_reflex_pending:
            self.t_reflex_pending = None
            self.t_reflex_until = t + self.reflex_s
            self.n_reflex += 1
            if tilt:                                    # the new pose becomes the reference (no reflex chain)
                self.R_cap = Rrel

    def update(self, ctx: SkillContext, side: str, obj: str, tips: dict, a_planned=None) -> tuple[dict, dict, dict]:
        """-> (hand targets for the pinch digits, {channel: effort}, diag)."""
        self._reflex(ctx, side, obj)
        Fg = self.goal(a_planned) * (self.reflex_gain if ctx.t < self.t_reflex_until else 1.0)
        dt = self.dt
        k = dt / max(self.tau_F, dt)
        for f in self.fingers:
            F_raw = float(tips.get(f, 0.0))
            self.F_f[f] = F_raw if self.F_f[f] is None else self.F_f[f] + k * (F_raw - self.F_f[f])
            F = self.F_f[f]
            err = math.log(Fg / max(F, 0.05))
            if abs(err) < self.dead:
                err = 0.0
            else:
                err -= math.copysign(self.dead, err)
            if self.mode == "sat":
                self.ef[f] = float(np.clip(self.ef[f] * math.exp(self.k_effort * dt * err), self.floor, self.e_max))
                lo, hi = self.a0[f], self.a0[f] + self.depth_sat
                if self.ef[f] <= self.floor + 1e-9 and F > self.over * Fg:
                    self.a_goal[f] = max(lo, self.a_goal[f] - self.retreat * dt)       # floor too strong: ease off
                elif F < Fg / self.over:
                    self.a_goal[f] = min(hi, self.a_goal[f] + self.rate_max * dt)      # a tip off the wall: deepen
                d = float(np.clip(self.a_goal[f] - self.af[f], -self.ramp * dt, self.ramp * dt))
                self.af[f] += d
            else:
                step = float(np.clip(self.k_depth * dt * err * max(self.af[f], 0.5), -self.rate_max * dt, self.rate_max * dt))
                lo = max(self.a_min, self.a0[f] - 0.3)
                hi = min(self.a_max, self.a0[f] + self.depth_max)
                self.af[f] = float(np.clip(self.af[f] + step, lo, hi))
                if self.e_start and f in self.e_start:
                    if self.t_first is None:
                        self.t_first = ctx.t
                    u = U.minjerk((ctx.t - self.t_first) / max(self.e_ramp_s, dt))
                    self.ef[f] = self.e_start[f] + u * (self.effort - self.e_start[f])
        if self.stiff_from is not None:
            if self.t_stiff0 is None:
                self.t_stiff0 = ctx.t
            u = U.minjerk((ctx.t - self.t_stiff0) / max(self.e_ramp_s, dt))
            self.stiff_now = self.stiff_from + u * (self.stiff_hand - self.stiff_from)
        q = U.hand_targets_per_finger(self.shape, self.af)
        eff = {self.chan[f]: self.ef[f] for f in self.fingers}
        diag = {"mode": self.mode, "F_goal": Fg, "af": {f: round(v, 3) for f, v in self.af.items()},
                "ef": {f: round(v, 3) for f, v in self.ef.items()}, "reflexes": self.n_reflex,
                "tips": {f: round(float(tips.get(f, 0.0)), 3) for f in self.fingers}}
        return q, eff, diag


def _pinch_grip(ctx: SkillContext, obj: str, shape, mode: str, **kw) -> PinchGrip:
    """The pinch's grip controller, shared by consecutive skills holding the same object (no re-initialisation jolt
    at a hand-over): blackboard["pinch_grip_<obj>"]."""
    bb = ctx.blackboard
    g = bb.get(f"pinch_grip_{obj}")
    if isinstance(g, PinchGrip) and g.mode == mode:
        return g
    af = bb.get(f"pinch_af_{obj}") or {c.split("_")[1]: float(bb.get(f"pinch_a_{obj}", 1.15)) for c in shape.channels}
    e_start = bb.pop(f"pinch_e_{obj}", None)              # left by a grip that hands over (TwistStrokes)
    if e_start is not None and "e_start" not in kw:
        kw = dict(kw, e_start=e_start)
    s_from = bb.pop(f"pinch_stiff_{obj}", None)           # the handing grip's hand stiffness (used with stiff_ramp)
    if s_from is not None and kw.get("stiff_ramp") and "stiff_from" not in kw:
        kw = dict(kw, stiff_from=s_from)
    g = PinchGrip(ctx.info, shape, af, mass_kg=float(ctx.scene.obj(obj).mass), mode=mode, **kw)
    bb[f"pinch_grip_{obj}"] = g
    return g


class PinchHold(Skill):
    """Hold a pinched light object (hand lane): the per-digit tip-force loop (PinchGrip) while arm skills (the
    Lift / Carry / Place on the ArmDriver, or anything else) move it; reads the planned object acceleration from
    blackboard["a_planned_<obj>"]. FAILED when fewer than two digits touch for 0.15 s. Ends by the plan's `until`
    (a Release then takes the hand)."""
    name = "pinch_hold"

    def __init__(self, side: str, obj: str, shape=None, *, grip_mode: str = "depth", timeout_s: float | None = None, **grip_kw):
        self.side, self.obj, self.shape, self.grip_mode, self.timeout_s = side, obj, shape, grip_mode, timeout_s
        self.grip_kw = grip_kw
        self.claims = (f"{side}_hand",)

    def start(self, ctx: SkillContext) -> None:
        self.shape = self.shape or ctx.blackboard.get(f"pinch_shape_{self.obj}")
        self.grip = _pinch_grip(ctx, self.obj, self.shape, self.grip_mode, **self.grip_kw)
        self.t_lost = None

    def step(self, ctx: SkillContext) -> Status:
        tips = U.tip_forces(ctx, self.side, self.obj, self.grip.fingers)
        q, eff, diag = self.grip.update(ctx, self.side, self.obj, tips, ctx.blackboard.get(f"a_planned_{self.obj}"))
        U.apply_targets(ctx, q)
        if self.grip.stiff_hand is not None:
            ctx.cmd.stiff(f"{self.side}_hand", getattr(self.grip, "stiff_now", None) or self.grip.stiff_hand)
        for ch, e in eff.items():
            ctx.cmd.effort(ch, e)
        U.set_efforts(ctx, self.shape.idle, 0.1)
        ctx.blackboard[f"grip_diag_{self.obj}"] = diag
        if sum(1 for f in self.grip.fingers if tips.get(f, 0.0) > 0.05) < 2:
            self.t_lost = self.t_lost or ctx.t
            if ctx.t - self.t_lost > 0.15:
                ctx.mark(skill=self.name, event="lost", tips=tips)
                return Status.FAILED
        else:
            self.t_lost = None
        return Status.RUNNING

    def stop(self, ctx: SkillContext) -> None:
        ctx.blackboard[f"pinch_a_{self.obj}"] = float(max(self.grip.af.values()))


class PinchCarry(Skill):
    name = "pinch_carry"

    def __init__(self, side: str, obj: str, goal: Callable[[SkillContext], object], T: float | None = None, *,
                 shape=None, lower_to_contact: bool = False, support: str = "table", until_m: float = 0.008,
                 stiff_arm: float | None = None, ratio: float = 1.35, F_floor_N: float = 0.6, trunk: bool = False,
                 grip_mode: str = "regulator", timeout_s: float = 6.0, preload_s: float = 0.0,
                 grip_kw: dict | None = None, free_yaw: bool = True, ki: float = 2.0, off_max: float = 0.03,
                 touch_h: float = 0.0, touch_v: float = 0.03, arm_rate_deg_s: float | None = None,
                 touch_press_m: float = 0.0, ik_kw: dict | None = None, q_nom_key: str | None = None,
                 place_tol_m: float | None = None, ik_rescue_mm: float | None = None):
        self.side, self.obj, self.goal, self.T, self.shape = side, obj, goal, T, shape
        # (a perturbed drink_water start: the lid place's warm IK lost the goal 23 cm away (residual 140-250 mm for 1.5 s),
        # the arm then swung, the cap touched the table EDGE 107 mm from its spot, "placed", released, and fell to the
        # floor). Both None = the behaviour before.
        # place_tol_m: with lower_to_contact, a touchdown farther than this (horizontally) from the goal is not a
        # place: the carry goes on toward the goal (and fails at its timeout instead of letting go off target).
        # ik_rescue_mm: when the per-tick solve has been this far from the goal for 0.2 s, it is solved again with
        # restarts (another IK branch; arm_rate_deg_s bounds the switch) and the better solution is used.
        self.place_tol_m = place_tol_m
        self.ik_rescue_mm = ik_rescue_mm
        self.t_ik_bad = None
        # q_nom_key: blackboard key of an arm posture the carry's solves pull toward (twist.
        # seat_approach_pose leaves the stroke window's posture there, so the part arrives over its mate in the IK branch
        # the seat and the strokes use)
        self.q_nom_key = q_nom_key
        self.lower_to_contact, self.support, self.until_m, self.F_floor_N = lower_to_contact, support, until_m, F_floor_N
        self.grip_mode = grip_mode              # "regulator": hoigenbench.skills.grip (with its light-object floor);
                                                # "posture": U.PostureGrip (the interim loop, kept for comparison);
                                                # "sat" / "depth": PinchGrip, the per-digit tip-force loop
        self.grip_kw = dict(grip_kw or {})
        self.ki, self.off_max = ki, off_max     # integral of the measured object position error (1/s, clip m): the
                                                # arm's sag / IK residual left the carried cap 10-30 mm off its goal
        self.free_yaw = free_yaw                # axisymmetric object: the goal's turn about the object's own axis is free;
                                                # keep the current one (a goal written as R = I turned the hand round the
                                                # cap by the cap's random yaw, up to 180 deg, into the table)
        self.preload_s = preload_s              # s the grip settles in its hold mode before the object moves (people's
                                                # preload phase: grip rises before the load, Johansson & Westling 1984)
        self.stiff_arm = stiff_arm if stiff_arm is not None else (0.6 if lower_to_contact else 1.0)
        self.ratio, self.trunk, self.timeout_s = ratio, trunk, timeout_s
        # touch_h / touch_v (with lower_to_contact): the carry ends touch_h above the goal and then comes
        # down at touch_v until the support carries the object, as people set a small part down; the 1.2 s place
        # met the table at 0.19 m/s (the arm's sag), the cap bounced and was then held 1-3 mm in the air, so the
        # release dropped it and it rocked for ~1 s before E7 (C4 tips-only 74-76 %, r2L_c06j s0 / s12)
        self.touch_h, self.touch_v, self.touch_press_m = float(touch_h), float(touch_v), float(touch_press_m)
        # arm_rate_deg_s: each arm joint target moves at most this fast (an IK branch change in the place swung the
        # shoulder 32 deg in 0.1 s and flung the cap out of the pinch: r2L_c06j s11)
        self.arm_rate_deg_s = arm_rate_deg_s
        # ik_kw: extra Kin.solve keywords for the carry (e.g. w_center: range centering; from the twist's end posture
        # the plain solve walked the arm to shoulder abduction 78 / wrist flexion -62 in the lid-off and the place then
        # swept the shoulder 90 deg and set the cap on the table edge: r2L_c06l s0)
        self.ik_kw = dict(ik_kw or {})
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ())
        self.reg = None

    def start(self, ctx: SkillContext) -> None:
        U.claim_arm(ctx, self.side, self)
        from hoigenbench.sim.contact_model import mu_load
        self.mu_load = mu_load
        bb = ctx.blackboard
        self.shape = self.shape or bb.get(f"pinch_shape_{self.obj}")
        self.p_rel, self.R_rel = U.grasp_transform_cmd(ctx, self.side, self.obj)      # continuous with the command
        self.q_contact = bb.get(f"q_contact_{self.obj}") or ctx.hands[self.side].measured(ctx.obs)
        self.a = float(bb.get(f"pinch_a_{self.obj}", 1.15))
        self.af = bb.get(f"pinch_af_{self.obj}") or {c.split("_")[1]: self.a for c in self.shape.channels}
        self.q_closed = U.hand_targets_per_finger(self.shape, self.af)
        p_o, R_o = U.object_pose(ctx, self.obj)
        g = self.goal(ctx)
        R_g = np.asarray(g.R, float)
        if self.free_yaw:
            # the swing that takes the current axis to the goal's axis, applied to the current rotation
            z_c, z_g = R_o[:, 2], R_g[:, 2]
            w = np.cross(z_c, z_g)
            ang = math.atan2(float(np.linalg.norm(w)), float(z_c @ z_g))
            R_g = (U.rot_about(w, ang) @ R_o) if np.linalg.norm(w) > 1e-9 else R_o.copy()
        p_goal = np.asarray(g.p, float).copy()
        self.touching_down = self.lower_to_contact and self.touch_h > 0
        if self.touching_down:
            p_goal[2] += self.touch_h
        d = float(np.linalg.norm(p_goal - p_o))
        T = self.T if self.T is not None else max(0.5, 0.7 + 2.4 * d)
        self.track = U.PoseTrack(p_o, R_o)
        self.t_end = self.track.add(ctx.t + self.preload_s, T, p=p_goal, R=R_g, label="carry")
        self.t_expected_end = self.t_end
        self.t_last_shift = ctx.t
        self.off = np.zeros(3)                  # the capture above is from the commanded wrist: the previous skill's
                                                # sag compensation is already in the new grasp transform
        self.mass = float(ctx.scene.obj(self.obj).mass)
        self.n_tips = len(self.shape.channels)
        # grip: the pinch's closure depth regulated to a per-tip goal (U.PostureGrip): the safety ratio over the
        # load's Coulomb bound, floored at F_floor_N for a very light part; one regulator and one finger balance are
        # shared by consecutive carries of the same object (no re-initialisation jolt at a hand-over).
        # (grip.py's GripRegulator, tried first here, has no floor: for the 3 g cap its goal is 0.05 N, it ran
        # the efforts to the channel floor and retreated the closure until the cap fell.)
        if self.grip_mode in ("sat", "depth"):
            self.reg = _pinch_grip(ctx, self.obj, self.shape, self.grip_mode, F_floor=self.F_floor_N, ratio=self.ratio,
                                   **self.grip_kw)
        elif self.grip_mode == "regulator":
            from .grip import GripRegulator, GripSpec
            self.reg = bb.get(f"grip_reg_{self.obj}") or GripRegulator(ctx.info, GripSpec(
                obj=self.obj, side=self.side, channels=tuple(self.shape.channels), mass_kg=self.mass, ratio=self.ratio,
                F_min_contact=self.F_floor_N, alpha_min=0.2))
            bb[f"grip_reg_{self.obj}"] = self.reg
        else:
            self.reg = bb.get(f"pinch_grip_{self.obj}") or U.PostureGrip(ctx.info, self.shape.channels,
                                                                         alpha0=float(bb.get(f"pinch_alpha_{self.obj}", 1.0)))
            bb[f"pinch_grip_{self.obj}"] = self.reg
        self.bal = bb.get(f"finger_balance_{self.obj}") or U.FingerBalance([c.split("_")[1] for c in self.shape.channels], dt=ctx.dt)
        bb[f"finger_balance_{self.obj}"] = self.bal
        self.t_lost = None
        self.alpha_light = float(bb.get(f"pinch_alpha_light_{self.obj}", 1.0))
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_arm)

    def _a_planned(self, t: float) -> np.ndarray:
        h = 1.0 / 60.0
        tl = t + 0.08
        p0, p1, p2 = self.track.at(tl - h)[0], self.track.at(tl)[0], self.track.at(tl + h)[0]
        return (p2 - 2.0 * p1 + p0) / (h * h)

    def step(self, ctx: SkillContext) -> Status:
        t = ctx.t
        p_o, R_o = U.object_pose(ctx, self.obj)
        p_t, R_t = self.track.at(t)
        if self.touching_down and t > self.t_end:
            # the guarded descent: down at touch_v from touch_h above the goal (to 1 cm past it) until contact
            p_t = p_t - np.array([0.0, 0.0, min(self.touch_v * (t - self.t_end), self.touch_h + 0.01)])
        # closed loop on the measured object position: an integral of the error (no stop-go); vertical only while
        # free of the support (a place ends on contact, it must not press the object into the table)
        if self.ki > 0:
            e = p_t - p_o
            if self.lower_to_contact and ctx.scene.contact_force(self.obj, self.support) > 0.05:
                e[2] = 0.0
            if self.touching_down:
                e[2] = 0.0          # no vertical integral: its windup in the descent overshot the goal by 22 mm and
                                    # met the table at 0.4 m/s (r2L_c06k s0); the guarded descent finds the height
            if float(np.linalg.norm(e)) < 0.05:
                self.off = U.clip_norm(self.off + self.ki * ctx.dt * e, self.off_max)
        elif t >= self.t_end - 0.3 and t - self.t_last_shift >= 0.15:
            err = p_t - p_o
            if 0.003 < float(np.linalg.norm(err)) < 0.05:
                self.track.shift_goal(0.5 * err, t, 0.3)
                self.t_last_shift = t
        p_h, R_h = U.wrist_from_object(p_t + self.off, R_t, self.p_rel, self.R_rel)
        ikw = self.ik_kw
        if self.q_nom_key and ctx.blackboard.get(self.q_nom_key):
            ikw = dict(ikw, q_nom=ctx.blackboard[self.q_nom_key])
        sol = U.solve_arm(ctx, self.side, p_h, R_h, trunk=self.trunk, **ikw)
        if self.ik_rescue_mm is not None:
            if 1e3 * float(sol.pos_err_m) > self.ik_rescue_mm:
                self.t_ik_bad = self.t_ik_bad if self.t_ik_bad is not None else t
                if t - self.t_ik_bad >= 0.2:
                    q_keep = ctx.kin.d.qpos.copy()
                    sol2 = U.solve_arm(ctx, self.side, p_h, R_h, trunk=self.trunk, **dict(ikw, restarts=True, iters=200))
                    ctx.mark(skill=self.name, event="ik_rescue_try", err_mm=round(1e3 * float(sol.pos_err_m), 1),
                             new_mm=round(1e3 * float(sol2.pos_err_m), 1))
                    if float(sol2.pos_err_m) >= float(sol.pos_err_m) - 0.005:
                        ctx.kin.d.qpos[:] = q_keep          # a rejected trial leaves the private model as it was
                        ctx.kin._fk()
                    if float(sol2.pos_err_m) < float(sol.pos_err_m) - 0.005:
                        ctx.mark(skill=self.name, event="ik_rescue", err_mm=round(1e3 * float(sol.pos_err_m), 1),
                                 new_mm=round(1e3 * float(sol2.pos_err_m), 1))
                        sol = sol2
                    self.t_ik_bad = t
            else:
                self.t_ik_bad = None
        if self.arm_rate_deg_s is not None:
            lim = math.radians(self.arm_rate_deg_s) * ctx.dt
            idx = ctx.cmd.index
            U.apply_targets(ctx, {k: float(ctx.cmd.targets[idx[k]]) + float(np.clip(v - float(ctx.cmd.targets[idx[k]]), -lim, lim))
                                  for k, v in sol.targets.items() if k in idx})
        else:
            U.apply_targets(ctx, sol.targets)
        sync_driver(ctx, self.side, p_h, R_h, sol)
        # grip: the regulator's efforts and closure depth on the pinch
        tips = U.tip_forces(ctx, self.side, self.obj)
        if self.grip_mode in ("sat", "depth"):
            q, eff, diag = self.reg.update(ctx, self.side, self.obj, tips, self._a_planned(t))
            U.apply_targets(ctx, q)
            if self.reg.stiff_hand is not None:
                ctx.cmd.stiff(f"{self.side}_hand", getattr(self.reg, "stiff_now", None) or self.reg.stiff_hand)
            for ch, e in eff.items():
                ctx.cmd.effort(ch, e)
            U.set_efforts(ctx, self.shape.idle, 0.1)
            ctx.blackboard[f"grip_diag_{self.obj}"] = diag
        elif self.grip_mode == "regulator":
            cmd = self.reg.update(ctx.obs, ctx.cmd.grip, a_planned=self._a_planned(t), t=t)
            ctx.cmd.grip[:] = cmd.grip
            # light object: the regulator's alpha (<= 1) cannot deepen the pinch when its efforts sit at the
            # channel floor and a tip loses the wall; a posture floor raises the closure (up to 2) toward the
            # per-tip force floor and gives way again above 1.5 x it
            F_mean = float(np.mean([tips.get(f, 0.0) for f in self.bal.fingers])) if tips else 0.0
            if F_mean > 0.05:
                step = 3.0 * ctx.dt * math.log(self.F_floor_N / max(F_mean, 0.05))
                self.alpha_light = float(np.clip(self.alpha_light * math.exp(step), 1.0, 2.0))
            alpha = max(cmd.alpha, self.alpha_light) if cmd.alpha >= 0.99 or F_mean < self.F_floor_N else cmd.alpha
            diag = {"F_goal": cmd.diag.get("F_goal"), "F_floor": cmd.diag.get("F_floor"), "F": cmd.diag.get("F"),
                    "alpha": alpha, "alpha_reg": cmd.alpha, "alpha_light": self.alpha_light, "beta": cmd.diag.get("beta"),
                    "e": float(cmd.grip.max())}
        else:
            load = self.mass * float(np.linalg.norm(np.array([0, 0, 9.81]) + self._a_planned(t)))
            mu = self.mu_load(max(self.reg.F, 0.5))
            F_goal = max(self.F_floor_N, self.ratio * load / (self.n_tips * mu))
            e, alpha = self.reg.update(tips, F_goal)
            U.set_efforts(ctx, self.shape.channels, e)
            diag = {"F_goal": F_goal, "F_tip_mean": self.reg.F, "alpha": alpha, "e": e}
        if self.grip_mode not in ("sat", "depth"):
            self.bal.update(tips)
            U.apply_targets(ctx, self.bal.apply(self.q_contact, self.q_closed, alpha, self.side))
            U.set_efforts(ctx, self.shape.idle, 0.1)
            ctx.blackboard[f"grip_diag_{self.obj}"] = {**diag, "balance": dict(self.bal.b)}
        # object still in hand?
        if len(tips) < 2:
            self.t_lost = self.t_lost or t
            if t - self.t_lost > 0.15:
                ctx.mark(skill=self.name, event="lost", tips=tips)
                return Status.FAILED
        else:
            self.t_lost = None
        off_goal = (self.place_tol_m is not None and
                    float(np.linalg.norm((self.track.at(1e9)[0] - p_o)[:2])) > self.place_tol_m)
        if (self.lower_to_contact and ctx.scene.contact_force(self.obj, self.support) > 0.3 and t > self.t_end - 0.6
                and off_goal):
            n_off = getattr(self, "_n_off", 0)
            err_xy = float(np.linalg.norm((self.track.at(1e9)[0] - p_o)[:2]))
            if n_off < 2:
                # set down off target: back up 3 cm and carry to the goal again (the IK rescue may find the branch now)
                p_g, R_g = self.track.at(1e9)
                self.track = U.PoseTrack(p_o, R_o)
                self.track.add(t, 0.4, p=p_o + np.array([0.0, 0.0, 0.03]), R=R_o, label="off_goal_up")
                self.t_end = self.track.add(t + 0.4, max(0.8, 0.7 + 2.4 * err_xy), p=p_g, R=R_g, label="off_goal_carry")
                self.off = np.zeros(3)
                self._n_off = n_off + 1
                ctx.mark(skill=self.name, event="touch_off_goal", err_mm=round(1e3 * err_xy, 1), retry=self._n_off)
            else:
                ctx.mark(skill=self.name, event="placed_off_goal", err_mm=round(1e3 * err_xy, 1))
                return Status.DONE
        elif self.lower_to_contact and ctx.scene.contact_force(self.obj, self.support) > 0.3 and t > self.t_end - 0.6:
            if self.touching_down and self.touch_press_m > 0:
                # leave the arm commanded touch_press_m lower: the next skills (PinchHold, PinchRelease) do not move
                # the arm, so the part stays seated on its support with a light press while the digits let go (held
                # 0-0.4 mm over the table, the released cap dropped and rocked ~1 s: r2L_c06k s12)
                # from the MEASURED part (the arm overshoots its descent command by up to 20 mm at stiffness 0.6, so a
                # press below the command left the cap 4-5 mm over the table: r2L_c06l s11)
                p_h2, R_h2 = U.wrist_from_object(p_o - np.array([0.0, 0.0, self.touch_press_m]), R_t,
                                                 self.p_rel, self.R_rel)
                sol2 = U.solve_arm(ctx, self.side, p_h2, R_h2, trunk=self.trunk, **self.ik_kw)
                U.apply_targets(ctx, sol2.targets)
                sync_driver(ctx, self.side, p_h2, R_h2, sol2)
            ctx.mark(skill=self.name, event="placed", err_mm=1e3 * float(np.linalg.norm(p_t - p_o)))
            return Status.DONE
        if self.touching_down:
            if t >= self.t_end + (self.touch_h + 0.01) / max(self.touch_v, 1e-3) + 0.5:
                ctx.mark(skill=self.name, event="no_touch", err_mm=1e3 * float(np.linalg.norm(p_t - p_o)))
                return Status.DONE
            return Status.RUNNING
        if t >= self.t_end:
            err = float(np.linalg.norm(self.track.at(t)[0] - p_o))
            if err <= self.until_m or t >= self.t_end + 0.8:
                ctx.mark(skill=self.name, event="arrived", err_mm=1e3 * err)
                return Status.DONE
        return Status.RUNNING

    def stop(self, ctx: SkillContext) -> None:
        ctx.blackboard[f"pinch_a_{self.obj}"] = (float(max(self.reg.af.values())) if isinstance(self.reg, PinchGrip)
                                                 else self.a)
        ctx.blackboard[f"pinch_alpha_{self.obj}"] = float(getattr(self.reg, "alpha", 1.0))
        ctx.blackboard[f"pinch_alpha_light_{self.obj}"] = float(getattr(self, "alpha_light", 1.0))


class PinchRelease(Skill):
    """Let go of a pinched object that rests on its support, as people do: unload the pads first (the digits back
    to just short of their contact depth, efforts to the channel floor, the hand stiffness back to 1), then open
    the digits radially to the preshape, and only once no digit touches withdraw the hand up the object's axis
    (`back_off` m, minimum jerk). Opening and withdrawing at once (or swinging the thumb away while it still
    presses) flicked the 3 g cap over). Leaves the ArmDriver at the withdrawn pose
    (sync_driver), so Home / Reach continue from there. DONE when withdrawn and free; never FAILED (an object that
    sticks to a pad is released by the timeout, reported)."""
    name = "pinch_release"

    def __init__(self, side: str, obj: str, shape=None, *, T_unload: float = 0.15, T_open: float = 0.35,
                 a_open: float = -0.3, back_off: float = 0.05, T_back: float = 0.5, stiff_arm: float = 0.9,
                 timeout_s: float = 3.0, soft: bool = False, unpress: bool = False, ik_kw: dict | None = None):
        self.side, self.obj, self.shape = side, obj, shape
        # soft: no stiffness steps while the digits still touch: the hand stiffness stays at the
        # holding grip's (0.5) through the unload and ramps to 1 while the digits open, the arm keeps its stiffness
        # until the withdrawal. The 0.5 -> 1 step at the first tick doubled every tip's force (thumb 2.1 -> 4.3 N)
        # and squirted the cap out at 0.12 m/s; it rocked ~1 s on the table before E7 (r2L_c06j s0 / s12)
        self.soft = soft
        # unpress: during the unload the arm command moves to where the hand IS (a place that ends with a press,
        # PinchCarry touch_press_m, leaves the command a few mm below the hand; letting go with it there dropped the
        # hand along the cap as the grip let go). ik_kw: Kin.solve keywords, as the carry that set the part down used
        self.unpress = unpress
        self.ik_kw = dict(ik_kw or {})
        self.T_unload, self.T_open, self.a_open, self.back_off, self.T_back = T_unload, T_open, a_open, back_off, T_back
        self.stiff_arm, self.timeout_s = stiff_arm, timeout_s
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        U.claim_arm(ctx, self.side, self)
        bb = ctx.blackboard
        self.shape = self.shape or bb.get(f"pinch_shape_{self.obj}")
        g = bb.get(f"pinch_grip_{self.obj}")
        self.af0 = dict(g.af) if isinstance(g, PinchGrip) else (bb.get(f"pinch_af_{self.obj}") or
                                                                {c.split("_")[1]: 1.0 for c in self.shape.channels})
        self.a_contact = dict(g.a0) if isinstance(g, PinchGrip) else dict(self.af0)
        self.fingers = tuple(self.af0)
        self.e0 = {c: float(ctx.cmd.grip[GRIPS.index(c)]) for c in self.shape.channels}
        self.floor = float(ctx.info["grip_channels"].get("min_effective", 0.05))
        ctx.kin.set_commanded(ctx.cmd.targets)
        w = ctx.kin.wrist(self.side)
        self.track = U.PoseTrack(w.p, w.R)
        if self.unpress:
            p_m, _ = U.hand_pose(ctx, self.side)
            self.track.add(ctx.t, self.T_unload, p=np.asarray(p_m, float))
        self.t0 = ctx.t
        self.t_back = None
        self.free_since = None
        self.t_expected_end = ctx.t + self.T_unload + self.T_open + self.T_back + 0.2
        self.s_hand0 = float(ctx.cmd.stiffness[STIFF.index(f"{self.side}_hand")])
        if not self.soft:
            ctx.cmd.stiff(f"{self.side}_arm", self.stiff_arm)

    def step(self, ctx: SkillContext) -> Status:
        t = ctx.t
        try:
            # an overlapped hand-over (the plan's Home with overlap_s): the next arm skill has claimed the driver; ending
            # here keeps this skill's sync_driver from dropping its track every tick (Home then failed with
            # AttributeError on the dropped track)
            from .reach import ArmDriver
            if ArmDriver.of(ctx, self.side).superseded(self):
                ctx.mark(skill=self.name, event="superseded")
                return Status.DONE
        except ImportError:
            pass
        u1 = U.minjerk((t - self.t0) / self.T_unload)
        u2 = U.minjerk((t - self.t0 - self.T_unload) / self.T_open)
        if u2 <= 0.0:
            # unload: from the held depth to 0.1 short of the contact depth, each digit
            af = {f: self.af0[f] + u1 * (min(self.a_contact[f], 1.0) - 0.1 - self.af0[f]) for f in self.fingers}
            q = U.hand_targets_per_finger(self.shape, af)
        else:
            a_c = {f: min(self.a_contact[f], 1.0) - 0.1 for f in self.fingers}
            q_c = U.hand_targets_per_finger(self.shape, a_c)
            q_o = self.shape.at(self.a_open)
            q = U.blend_targets(q_c, {k: q_o.get(k, v) for k, v in q_c.items()}, u2)
        U.apply_targets(ctx, q)
        for c in self.shape.channels:
            ctx.cmd.effort(c, self.e0[c] + u1 * (self.floor - self.e0[c]))
        U.set_efforts(ctx, self.shape.idle, 0.1)
        ctx.cmd.stiff(f"{self.side}_hand", 1.0 if not self.soft else self.s_hand0 + max(u2, 0.0) * (1.0 - self.s_hand0))
        touching = bool(U.hand_links_on(ctx, self.side, self.obj, 0.05))
        if touching:
            self.free_since = None
        elif self.free_since is None:
            self.free_since = t
        # the withdrawal starts as soon as the opening digits are free (overlapping the opening: no stop between)
        if self.t_back is None and u2 >= 0.3 and (
                (self.free_since is not None and t - self.free_since >= 0.03) or t - self.t0 > self.T_unload + self.T_open + 0.8):
            axis = U.unit(ctx.scene.obj(self.obj).axis)
            self.t_back = self.track.add(t, self.T_back, p=self.track.p_end + axis * self.back_off)
            if self.soft:
                ctx.cmd.stiff(f"{self.side}_arm", self.stiff_arm)
            self.t_expected_end = self.t_back
            if touching:
                ctx.mark(skill=self.name, event="sticky", links=U.hand_links_on(ctx, self.side, self.obj, 0.05))
        p, R = self.track.at(t)
        sol = U.solve_arm(ctx, self.side, p, R, **self.ik_kw)
        U.apply_targets(ctx, sol.targets)
        sync_driver(ctx, self.side, p, R, sol)
        if self.t_back is not None and t >= self.t_back and not touching:
            ctx.mark(skill=self.name, event="released")
            return Status.DONE
        return Status.RUNNING
