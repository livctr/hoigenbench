"""Grasp skills: close a preshaped hand on an object, gated on contact, then hold with regulated grip; release.

    WrapGrasp(side, obj, shape, grip=0.08, grip_thumb=0.15)    cylindrical / C-approach wrap (bottle, cup, cans)
    TripodPinch / PadPinch                                      see pinch.py; re-exported here
    Hold(side, obj, shape, mass_kg, a_planned=None)             keep a grasp with hoigenbench.skills.grip
    Release(side, obj, shape, T=0.5, back_off=0.04)             open, then back the hand off along the approach dir
    GuardedWrap(side, obj, shape, contact_pose, ...)            guarded slow insertion to the live contact
                                                                pose, corrective sub-movement on an early digit touch,
                                                                closure with the arm still (see its docstring)

WrapGrasp. Closure is contact-gated, not timed (the unassisted cup wrap's lesson, cup_of_water CFG["wrap"]): it
continues the Reach's wrist track (reach.ArmDriver: no stop at the hand-over), and once that track has ended the arm
keeps seeking in along the shape's approach direction at `seek_mm_s` (at most `seek_max`) until the palm presses the
object (`palm_min_N`); then the hand closes over `close_T` with the shape's validated recipe (HandShape.closure(u):
fingers clamp first, the thumb trails; else at(a)), passenger fingers (channels that do not wrap) kept at their
preshape, an opened thumb left by the reach faded back over the closure's first half, and the palm pressed along its
own normal (at most `press_max`) while it is light (the closure equilibrium otherwise pushes the object off the
palm: a floating-hand rig). Efforts: the shape's recipe unless given (fingers 0.06, passenger index 0.04, thumb 0.15
while closing, dropped to `grip_thumb_hold` once the thumb presses), idle channels at the floor, `efforts` overrides
per channel. DONE when palm + thumb + >= `min_long` (2) long fingers have pressed (>= 0.5 N per link, the rubric's
threshold) for 0.2 s with >= 70 % of the closure done, or (palm-less) thumb + >= 3 long fingers for 0.3 s after the
closure (reported `palm=False`); FAILED when the object tilts > 45 deg before the closure or no grasp 1 s after it.
The grasp facts go to the blackboard (grasp_T_<obj>, q_contact_<obj>, grasp_shape_<obj>).

Hold wraps grip.py's regulator: every tick
    cmd = reg.update(obs, grip_now, a_planned)   -> grip efforts; q = q_contact + alpha (q_closed - q_contact)
with a_planned from blackboard["a_planned_<obj>"] (written by Lift / Carry / Place) unless given; q_closed blends
from the commanded hand at the start to shape.at(1 + squeeze) over `finish_T` (passenger fingers keep their
targets); defaults ratio 2.0, alpha_min 0, k_track 1.5 /s (the regulator's 1.35 / -0.5 / 4 let the short cup slide
out of a palm-light grasp and collapsed a 40 N squeeze to 6 N within 0.1 s of lift-off). FAILED if the object leaves
the hand (no thumb or no long-finger contact for `lose_s`). Never DONE by itself (the plan's `until`).
Optional: `pull_in={"mcp": -0.2, "curl": 0.35, "cmc": 0.3}` + `thumb_alpha=0.3` seat the palm on a
free bottle (the closure leaves it pinched between the thumb and the proximal phalanges, palm 0 N; with them the
rubric's cyl holds 97-100 % of the hold); `palm_N` = an arm press toward the axis (no effect in the
air, kept off).

Release: the efforts ramp to the channel floor and the hand opens fully (shape.at(open_a = -1)) over T, the thumb also
swinging `thumb_away_deg` out of the wrap (radial abduction: retracing the closure only extends MCP / IP and the
proximal phalanx keeps pinching, the cup_of_water seed-4 lesson), the arm at `stiff_arm` (0.9: under body v3 the
gravity compensation follows the stiffness channel). Only once no digit touches the object (a palm leaning < 1.5 N
allowed) for 0.15 s, or after T + 0.6 s, the wrist withdraws away from the object's axis and from the palm and up by
2 r + 2 cm (backing out while the opened fingers still lay round the far side, then letting Home overlap in, knocked
the released bottle over); `t_expected_end` stays None until then so the next step cannot overlap early. DONE when
the withdrawal has ended and the hand has been free for 0.2 s.
"""
from __future__ import annotations

import math

import numpy as np

from . import motion as M
from .context import GRIPS, Skill, SkillContext, Status
from .reach import (FINGERS, ArmDriver, approach_dir, blend, commanded, finger_of_actuator, grasp_links,
                    hand_actuators, hand_link, link_pose, obj_pose, shape_fingers, wrap_holds, write)

try:                                    # skills._b2util; re-exported for plans
    from .pinch import TripodPinch      # noqa: F401
    from .pinch import PadPinch         # noqa: F401
except ImportError:                     # pragma: no cover (pinch.py not in the tree yet)
    TripodPinch = PadPinch = None


def _side_channels(side: str) -> list[str]:
    return [c for c in GRIPS if c.startswith(side + "_")]


def _measured_hand(ctx: SkillContext, side: str) -> dict[str, float]:
    hm = ctx.hands.get(side) if ctx.hands else None
    if hm is not None:
        try:
            return hm.measured(ctx.obs)
        except (NotImplementedError, KeyError):
            pass
    return {}


def thumb_check(ctx: SkillContext, shape, side: str) -> tuple[bool | None, list]:
    """shape.thumb_ok on the measured hand: (ok, violations), (None, []) when the layer cannot tell."""
    try:
        return shape.thumb_ok(_measured_hand(ctx, side))
    except (NotImplementedError, AttributeError, TypeError):
        return None, []


class WrapGrasp(Skill):
    name = "wrap_grasp"

    def __init__(self, side: str, obj: str, shape, *, grip: float | None = None, grip_thumb: float | None = None,
                 palm_first: bool = True, palm_min_N: float = 1.0, close_T: float = 1.2, squeeze: float = 1.0,
                 seek_mm_s: float = 20.0, timeout_s: float = 6.0, seek_max: float = 0.04, wait_palm_s: float = 2.0,
                 grip_thumb_hold: float | None = None, grip_idle: float = 0.05, min_long: int | None = None,
                 stiff_arm: float = 1.0, pre_T: float = 0.25, tilt_fail_deg: float = 45.0, press_max: float = 0.012,
                 press_mm_s: float = 10.0, efforts: dict | None = None, press_after: str = "close",
                 thumb_gate: bool = False, palm_seat_N: float = 0.5, gate_max_s: float = 0.8,
                 thumb_guard: bool = False, thumb_guard_N: float = 1.0, seek_dir: str | None = None,
                 push_stop_mm: float | None = None):
        self.side, self.obj, self.shape = side, obj, shape
        self.grip, self.grip_thumb, self.palm_first, self.palm_min_N = grip, grip_thumb, palm_first, palm_min_N
        self.close_T, self.squeeze, self.seek_mm_s, self.timeout_s = close_T, squeeze, seek_mm_s, timeout_s
        self.seek_max, self.wait_palm_s, self.grip_thumb_hold, self.grip_idle = seek_max, wait_palm_s, grip_thumb_hold, grip_idle
        self.min_long, self.stiff_arm, self.pre_T, self.tilt_fail_deg = min_long, stiff_arm, pre_T, tilt_fail_deg
        self.press_max, self.press_mm_s = press_max, press_mm_s
        self.efforts = dict(efforts or {})          # per-channel effort overrides (e.g. {"R_little": 0.12})
        self.press_after, self.thumb_gate, self.palm_seat_N, self.gate_max_s = press_after, thumb_gate, palm_seat_N, gate_max_s
        self.thumb_guard, self.thumb_guard_N = thumb_guard, thumb_guard_N   # see step()
        # seek_dir (opt-in): None = the contact seek runs along the shape's approach direction (as
        # before); "horizontal" = along its horizontal part (unit), for a reach that stopped a standoff short
        # horizontally: the C-approach of a short object rises 15-30 deg toward the object, so backing off along it
        # lowers the wrist and the forearm meets the table keep-out (the bench's cup: 22 mm IK error at 2 cm)
        self.seek_dir_mode = seek_dir
        # push_stop_mm (opt-in): the object's own measured displacement gates the approach - once it
        # has moved more than push_stop_mm (horizontally, since this skill started) the seek stops and the hand closes,
        # and during the closure the palm press stops growing once it has moved another push_stop_mm. With sourced
        # table friction (0.25 for aluminium) a light can slides before the palm reads palm_min_N, so the
        # force-gated seek drove it 17 mm (p90 41 mm) across the table. None = off (as before)
        self.push_stop_mm = push_stop_mm
        self.obj_xy0 = None
        self.obj_xy_close = None
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx)                                   # continue the reach's track
        drv.seek_dir = approach_dir(self.shape, tr.R_end)
        if self.seek_dir_mode == "horizontal":
            dh = np.array([drv.seek_dir[0], drv.seek_dir[1], 0.0])
            if float(np.linalg.norm(dh)) > 1e-6:
                drv.seek_dir = dh / float(np.linalg.norm(dh))
        self.fingers = shape_fingers(self.shape)
        self.n_long = self.min_long if self.min_long is not None else 2
        self.hand_names = hand_actuators(ctx, s)
        self.q_from = commanded(ctx, self.hand_names)
        self.q_pre = self.shape.at(0.0)
        # whatever thumb offset the reach left (an opened thumb for the approach) is kept until the closure and then
        # faded out over the closure's first half (the fingers clamp the object on the palm meanwhile)
        self.thumb_off = {k: self.q_from[k] - v for k, v in self.q_pre.items() if "thumb" in k and k in self.q_from}
        self.t0 = ctx.t
        self.obj_xy0 = self._obj_xy(ctx) if self.push_stop_mm is not None else None
        self.obj_xy_close = None
        self.phase = "seek" if self.palm_first else "close_wait"
        self.u_hold = 0.0
        self.touched = False
        self.pressing = False
        self.seek_cap = self.seek_max
        self.t_close = None
        self.held_since = None
        self.t_expected_end = max(tr.t_end, ctx.t) + self.close_T
        # efforts: given, else the shape's validated recipe (A: fingers 0.06, passenger index 0.04, thumb 0.15 while
        # closing, 0.05 holding), else 0.08 / 0.15 / 0.05
        chans = set(getattr(self.shape, "channels", ()) or ())
        eff = dict(getattr(self.shape, "efforts", None) or {})
        if self.grip_thumb_hold is None:
            self.grip_thumb_hold = eff.get(f"{s}_thumb_hold", 0.05)
        for c in _side_channels(s):
            if c in chans:
                if c.endswith("_thumb"):
                    g = self.grip_thumb if self.grip_thumb is not None else eff.get(c, 0.15)
                else:
                    g = self.grip if self.grip is not None else eff.get(c, 0.08)
            else:
                g = self.grip_idle
            ctx.cmd.effort(c, self.efforts.get(c, g))

    def _a(self, u: float) -> float:
        return M.minjerk(u / 0.75) + self.squeeze * M.minjerk((u - 0.5) / 0.5)

    def _begin_close(self, ctx: SkillContext, why: str) -> None:
        self.phase, self.t_close = "close", ctx.t
        self.t_expected_end = ctx.t + self.close_T
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="close", why=why,
                 seek_mm=round(ArmDriver.of(ctx, self.side).seek * 1e3, 1))

    def step(self, ctx: SkillContext) -> Status:
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        if ctx.scene.obj(self.obj).tilt_deg > self.tilt_fail_deg and self.phase != "close":
            ctx.mark(skill=self.name, side=s, event="object_toppled", obj=self.obj,
                     tilt=round(ctx.scene.obj(self.obj).tilt_deg, 1))
            return Status.FAILED
        g = grasp_links(ctx, s, self.obj, min_N=0.05)
        palm = g.get("palm", 0.0)
        track_done = t >= drv.track.t_end - 0.05
        # keep homing on the measured wrist until the hand first touches the object (then contact forces, not the
        # pose error, decide)
        if g:
            self.touched = True
        # until the first touch the whole measured error is integrated; after it only the vertical one, until thumb
        # and fingers are round the object (a height error left by the arm's sag puts the palm above its contact
        # band; correcting it vertically does not push the object)
        wrapped0 = "thumb" in g and sum(f in g for f in ("index", "middle", "ring", "little")) >= 2
        drv.homing = (not self.touched) or (not wrapped0 and self.phase != "done")
        drv.homing_mask = None if not self.touched else np.array([0.0, 0.0, 1.0])
        if self.phase in ("seek", "close_wait"):
            # the thumb touching first (palm and long fingers not yet on): advancing further pushes a free object with
            # the thumb tip and topples it (bottle_wrap_lift seeds 10 / 12: Thumb2 / Thumb3 at 3-4 N, the bottle
            # at 48-51 deg 0.2-0.4 s later); stop the seek there and close
            thumb_first = (self.thumb_guard and g.get("thumb", 0.0) >= self.thumb_guard_N and palm < 0.3
                           and not any(f in g for f in ("index", "middle", "ring", "little")))
            moved = self._obj_moved_mm(ctx, self.obj_xy0)
            if self.phase == "seek" and moved is not None and moved > self.push_stop_mm:
                self.seek_cap = drv.seek                          # no further advance: the object is being pushed
                self.press_after = "fingers"                      # palm press only once two long fingers wrap
                self._begin_close(ctx, "object_moved")
            elif self.phase == "seek" and thumb_first:
                self.seek_cap = drv.seek                          # no further advance
                self.press_after = "fingers"                      # palm press only once two long fingers wrap
                self._begin_close(ctx, "thumb_first")
            elif self.phase == "seek" and palm >= self.palm_min_N:
                self._begin_close(ctx, "palm")
            elif self.phase == "close_wait" and (g or track_done):
                self._begin_close(ctx, "contact" if g else "arrived")
            elif track_done and t - max(self.t0, drv.track.t_end) > self.wait_palm_s:
                self._begin_close(ctx, "wait_palm_timeout")
        wrapped = "thumb" in g and sum(f in g for f in ("index", "middle", "ring", "little")) >= 2
        if self.phase != "close" or palm < self.palm_min_N:
            # keep seeking in (also during the closure while the palm is light), slowly. Before the closure the seek
            # runs along the approach direction (at most seek_max); during it, along the palm normal (at most
            # press_max: along the oblique approach direction it pushed a free bottle 30 mm across the table)
            n_f = sum(f in g for f in ("index", "middle", "ring", "little"))
            start_press = self.phase == "close" and (self.press_after == "close" or n_f >= 2)
            if start_press and not self.pressing:
                # from the start of the closure the palm is pressed along its own normal (-z of the hand) while the
                # fingers wrap and before the thumb closes (the floating-hand rig, 2026-11-13: with a 3 mm
                # press the closure equilibrium leaves the palm at 0 N, the proximal phalanges and the thumb push the
                # object off it; a 10 mm press during the closure gives the palm 2-9 N and every case lifts)
                self.pressing = True
                R_h = link_pose(ctx, hand_link(s))[1]
                n = -R_h[:, 2]
                n = n / max(float(np.linalg.norm(n)), 1e-9)
                # continue from the current seek offset in the new direction (no jump in the command)
                drv.press = drv.press + drv.seek * drv.seek_dir
                drv.seek, drv.seek_dir = 0.0, n
                self.seek_cap = self.press_max
            cap = self.seek_cap if self.pressing else self.seek_max
            rate = (self.press_mm_s if self.pressing else self.seek_mm_s) * 1e-3
            if self.pressing and self.push_stop_mm is not None:
                if self.obj_xy_close is None:
                    self.obj_xy_close = self._obj_xy(ctx)
                mv = self._obj_moved_mm(ctx, self.obj_xy_close)
                if mv is not None and mv > self.push_stop_mm:
                    cap = min(cap, drv.seek)                      # the press pushes the object: hold it where it is
            if track_done and drv.seek < cap and self.palm_first:
                drv.seek = min(cap, drv.seek + rate * ctx.dt)
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
        if self.phase != "close":
            q = blend(self.q_from, self.q_pre, M.minjerk((t - self.t0) / self.pre_T))
            for k, d in self.thumb_off.items():
                q[k] = self.q_pre[k] + d
            write(ctx, q)
            return Status.RUNNING
        u = (t - self.t_close) / self.close_T - self.u_hold
        if self.thumb_gate:
            # contact-gated thumb: the closure pauses where the thumb would start (thumb_from) until the palm has
            # seated (>= palm_seat_N) or the palm press is used up, or for at most gate_max_s: fingers wrap -> palm
            # pressed on -> thumb closes (the floating-hand rig: the thumb closing early pushes the object off the palm)
            tf_ = float((getattr(self.shape, "options", None) or {}).get("thumb_from", 0.5))
            seated = palm >= self.palm_seat_N
            used = self.pressing and drv.seek >= self.seek_cap - 1e-6
            if u > tf_ and not (seated or used) and t - self.t_close < self.close_T * tf_ + self.gate_max_s:
                self.u_hold += u - tf_
                u = tf_
        # the validated closure recipe (fingers clamp the object on the palm before the thumb moves) when the shape
        # has it as one progress, else the aperture scalar with the squeeze overlapping the second half
        q = self.shape.closure(u) if hasattr(self.shape, "closure") else self.shape.at(self._a(u))
        # a passenger finger (a channel of the shape that does not wrap, e.g. the index out of a short cup) keeps its
        # preshape: closing it pressed its proximal phalanx on the rim with 6-14 N in the floating-hand rig
        wrap_f = tuple((getattr(self.shape, "options", None) or {}).get("fingers", ()) or ())
        if wrap_f:
            for k in q:
                f = finger_of_actuator(k)
                if f and f != "thumb" and f not in wrap_f and k in self.q_pre:
                    q[k] = self.q_pre[k]
        tf = float((getattr(self.shape, "options", None) or {}).get("thumb_from", 0.5))
        w = 1.0 - M.minjerk(u / max(tf, 1e-3))
        for k, d in self.thumb_off.items():
            if k in q:
                q[k] = q[k] + w * d
        write(ctx, q)
        # the thumb moves itself at grip_thumb (it has to overcome its own passive stiffness) and drops to its holding
        # effort once it presses the object: at 0.15 it pushed a free bottle 30 mm off the palm (2026-11-13 harness)
        if "thumb" in g and g["thumb"] >= 1.0 and u >= 0.6 and self.grip_thumb_hold is not None:
            ctx.cmd.effort(f"{s}_thumb", self.grip_thumb_hold)
        ok = wrap_holds(ctx, s, self.obj, self.fingers, self.n_long)
        # a finger wrap without palm contact (thumb + >= 3 long fingers, the closure complete) also counts: the palm
        # may sit a millimetre off a free object (Hold then decides whether it holds; reported as palm-less)
        g5 = grasp_links(ctx, s, self.obj, min_N=0.5)
        palmless = (u >= 1.0 and "thumb" in g5 and sum(f in g5 for f in ("index", "middle", "ring", "little")) >= 3)
        if ok or palmless:
            self.held_since = t if self.held_since is None else self.held_since
        else:
            self.held_since = None
        if self.held_since is not None and t - self.held_since >= (0.2 if ok else 0.3) and u >= 0.7:
            self._capture(ctx, palm=ok)
            return Status.DONE
        if u > 1.0 and t - self.t_close > self.close_T + 1.0:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_grasp",
                     contacts={k: round(v, 2) for k, v in grasp_links(ctx, s, self.obj, 0.05).items()})
            return Status.FAILED
        return Status.RUNNING

    def _obj_xy(self, ctx: SkillContext):
        return np.asarray(ctx.scene.obj(self.obj).pos, float)[:2].copy()

    def _obj_moved_mm(self, ctx: SkillContext, xy0):
        """Horizontal displacement (mm) of the object since xy0, or None when the gate is off."""
        if self.push_stop_mm is None or xy0 is None:
            return None
        return 1e3 * float(np.linalg.norm(self._obj_xy(ctx) - xy0))

    def _capture(self, ctx: SkillContext, palm: bool = True) -> None:
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.homing, drv.homing_mask = False, None
        p_h, R_h = link_pose(ctx, hand_link(s))
        p_o, R_o = obj_pose(ctx, self.obj)
        ctx.blackboard[f"grasp_T_{self.obj}"] = (R_o.T @ (p_h - p_o), R_o.T @ R_h)
        ctx.blackboard[f"q_contact_{self.obj}"] = _measured_hand(ctx, s)
        ctx.blackboard[f"grasp_shape_{self.obj}"] = self.shape
        if self.grip_thumb_hold is not None:
            ctx.cmd.effort(f"{s}_thumb", self.grip_thumb_hold)
        ok, viol = thumb_check(ctx, self.shape, s)
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="grasped", palm=palm, thumb_ok=ok, thumb_viol=viol,
                 contacts={k: round(v, 2) for k, v in grasp_links(ctx, s, self.obj, 0.05).items()})


class Hold(Skill):
    """Runs in parallel with transport / twist / pour skills of the same side (it claims only the hand)."""
    name = "hold"

    def __init__(self, side: str, obj: str, shape, mass_kg: float, *, ratio: float = 2.0, a_planned=None,
                 squeeze: float = 1.0, finish_T: float = 0.3, lose_s: float = 0.15, alpha_min: float = 0.0,
                 log_every: int = 6, palm_N: float | None = None, palm_band: tuple = (0.5, 2.5),
                 palm_rate_mm_s: float = 8.0, palm_max_mm: float = 15.0, palm_tau_s: float = 0.06,
                 thumb_alpha: float = 1.0, pull_in: dict | None = None, pull_T: float = 0.5,
                 brace_alpha: float | None = None, brace_key: str = "stroke_phase", brace_on=("close", "loaded"),
                 brace_in_T: float = 0.15, brace_out_T: float = 0.5, move_alpha: float | None = None,
                 move_lead_s: float = 0.15, move_v: float = 0.02, move_w_deg: float = 10.0,
                 digit_floor_N: float | None = None, digit_floor_rate: float = 1.5, digit_floor_max: float = 1.0,
                 **spec_kw):
        self.side, self.obj, self.shape, self.mass_kg, self.ratio, self.a_planned = side, obj, shape, mass_kg, ratio, a_planned
        self.squeeze, self.finish_T, self.lose_s, self.alpha_min, self.log_every = squeeze, finish_T, lose_s, alpha_min, log_every
        # palm seat: while the arm carries the held object in object mode (reach.ArmDriver), the
        # wrist's anchor in the object frame is moved toward the object's axis while the palm reads less than
        # palm_band[0] x palm_N and backed off above palm_band[1] x palm_N (palm_rate_mm_s, at most palm_max_mm): the
        # arm presses the palm on and the wrapped fingers take the reaction (an internal squeeze), as a person keeps a
        # bottle seated in the palm. None = off.
        self.palm_N, self.palm_band, self.palm_rate, self.palm_max = palm_N, tuple(palm_band), palm_rate_mm_s, palm_max_mm
        self.palm_tau = palm_tau_s
        # thumb_alpha < 1: the thumb's targets sit that fraction of the regulator's depth past its contact posture (a
        # thumb at the 5 % effort floor with its targets past contact pressed 11-13 N and held a free bottle 1-2 mm off
        # the palm against the fingers, in the harness): the thumb closes the wrap, the fingers and palm carry it
        self.thumb_alpha = float(thumb_alpha)
        # pull_in = {"mcp": rad, "curl": rad, "cmc": rad}: offsets on the long fingers' targets, ramped in over pull_T:
        # MCP a little open and PIP / DIP (curl) further closed puts the finger's force on its distal phalanges, which
        # sit past the object's equator and pull it into the palm, instead of the proximal phalanges next to the palm,
        # which push it off; ring / little CMC flexion cups the palm's ulnar side round the object (the palmar arch of
        # a power grasp). None = off.
        self.pull_in, self.pull_T = dict(pull_in or {}), pull_T
        # brace: while blackboard[brace_key] is in brace_on (the other hand's pinch / loaded turn on
        # the held object's lid: TwistStrokes and ThreadSeat write "close" / "loaded"), the regulator's alpha is floored
        # at brace_alpha (ramped in over brace_in_T, out over brace_out_T): an anticipatory squeeze, as people tighten the
        # holding hand before they turn a lid. Without it the hold sat at alpha 0 (fingers at their contact posture,
        # compliant) and the re-screw's clockwise drag rolled the bottle out of the palm in the first stroke (the
        # rescrew_air spec, seed 11: palm 10.7 -> 0 N, lost in stroke 2). None = off.
        self.brace_alpha, self.brace_key, self.brace_on = brace_alpha, brace_key, tuple(brace_on)
        self.brace_in_T, self.brace_out_T = brace_in_T, brace_out_T
        self.brace_w = 0.0
        # move brace (opt-in): while the arm carries the held object along a moving track (object
        # mode; the track sampled move_lead_s ahead: faster than move_v m/s or move_w_deg deg/s), the regulator's alpha is
        # floored at move_alpha (ramped like the brace): people raise grip force in phase with, or slightly ahead of, the
        # load changes of a self-made arm movement (Flanagan & Wing 1997 J Neurosci 17:1519) instead of relaxing to the
        # static minimum. Without it the regulator sat at alpha 0 through the bench's shake / 30 deg turn and the slip
        # reflex came too late (bench, soup can: lost in the turn in 4 of 4 trials). None = off.
        self.move_alpha, self.move_lead_s, self.move_v, self.move_w_deg = move_alpha, move_lead_s, move_v, move_w_deg
        self.move_wt = 0.0
        # digit floor (opt-in): the regulator trims ONE depth for all digits from the TOTAL normal
        # force; when two digits carry it (thumb + index proximal phalanx on a can) the others relax to ~0.2 N and the
        # wrap becomes a pinch the object pivots out of (bench soup can: lost in the shake's braking, 0 / 8). With
        # digit_floor_N, each wrapping long finger whose strongest contact reads below it gets its own extra depth
        # (rising at digit_floor_rate /s, at most digit_floor_max past the regulator's), falling again above twice the
        # floor. None = off.
        self.digit_floor_N, self.digit_floor_rate, self.digit_floor_max = digit_floor_N, digit_floor_rate, digit_floor_max
        self.digit_extra: dict = {}
        # ratio 2.0 (the top of people's 1.25-2 safety margin) and alpha_min 0 (the flexion targets never retreat short
        # of the measured contact posture): with the regulator's 1.35 / -0.5 (validated on the 100 mm glass with the palm
        # seated) the 80 mm cup, held by thumb and fingertips with the palm light, slid out at GF/LF 1.6 while being
        # set down (2026-11-13 harness, seed 0). k_track 1.5 /s (the regulator's default is 4): after the closure's
        # squeeze (40-60 N on the cup) the grip
        # relaxes over ~0.7 s instead of collapsing within 0.1 s at lift-off (seed 0, 2026-11-13: 40 -> 6 N in 0.1 s,
        # the cup slipped at 90 mm/s and dropped); people's grip after a squeeze relaxes over a similar time
        self.spec_kw = {"k_track": 1.5, **spec_kw}
        self.claims = (f"{side}_hand",)
        self.reg = None

    def start(self, ctx: SkillContext) -> None:
        from .grip import GripRegulator, GripSpec
        s = self.side
        chans = tuple(getattr(self.shape, "channels", ()) or ())
        self.reg = GripRegulator(ctx.info, GripSpec(obj=self.obj, side=s, channels=chans, mass_kg=float(self.mass_kg),
                                                    ratio=self.ratio, alpha_min=self.alpha_min, **self.spec_kw))
        self.hand_names = hand_actuators(ctx, s)
        self.q_from = commanded(ctx, self.hand_names)
        self.q_final = self.shape.at(1.0 + self.squeeze)
        # passenger fingers (channels of the shape that do not wrap: the index out of a short cup) keep the targets
        # WrapGrasp left them at; closing them here pressed the cup's rim and dropped it 0.55 s into every lift
        wrap_f = tuple((getattr(self.shape, "options", None) or {}).get("fingers", ()) or ())
        if wrap_f:
            for k in list(self.q_final):
                f = finger_of_actuator(k)
                if f and f != "thumb" and f not in wrap_f and k in self.q_from:
                    self.q_final[k] = self.q_from[k]
        self.q_contact = _measured_hand(ctx, s) or dict(self.q_from)
        fing = {c.split("_", 1)[1] for c in chans} or set(FINGERS)
        self.reg_names = [n for n in self.hand_names if finger_of_actuator(n) in fing and n in self.q_contact]
        self.t0 = ctx.t
        self.lost_since = None
        self.n = 0
        self.alpha = 1.0
        # palm seat state: the radial direction (object frame) from the palm toward the axis, the filtered palm force,
        # the press depth wanted / already folded into the driver's anchor, and which anchor that is
        R_h = link_pose(ctx, hand_link(s))[1]
        p_o, R_o = obj_pose(ctx, self.obj)
        v = R_o.T @ (-R_h[:, 2])                          # the palm normal (palm -> object) in the object frame
        v[2] = 0.0
        nv = float(np.linalg.norm(v))
        self.n_obj = v / nv if nv > 1e-6 else np.zeros(3)
        self.palm_f = grasp_links(ctx, s, self.obj, min_N=0.0).get("palm", 0.0)
        self.palm_d = 0.0
        self.palm_applied = 0.0
        self.palm_cap = None
        self.palm_nw = None

    def _palm_seat(self, ctx: SkillContext) -> None:
        drv = ArmDriver.of(ctx, self.side)
        F = grasp_links(ctx, self.side, self.obj, min_N=0.0).get("palm", 0.0)
        self.palm_f += min(1.0, ctx.dt / max(self.palm_tau, 1e-3)) * (F - self.palm_f)
        if drv.mode != "object" or drv.obj != self.obj or drv.cap is None:
            self.palm_cap = None
            return
        lo, hi = self.palm_band[0] * self.palm_N, self.palm_band[1] * self.palm_N
        if self.palm_f < lo:
            self.palm_d += self.palm_rate * 1e-3 * ctx.dt
        elif self.palm_f > hi:
            self.palm_d -= self.palm_rate * 1e-3 * ctx.dt
        self.palm_d = float(np.clip(self.palm_d, 0.0, self.palm_max * 1e-3))
        if self.palm_cap is not drv.cap:
            # a new capture anchored the commanded wrist, which already holds the depth folded in so far
            self.palm_cap = drv.cap
            self.palm_nw = drv.cap[1] @ self.n_obj
        delta = self.palm_d - self.palm_applied
        if abs(delta) > 1e-7:
            drv.cap[2][:] = drv.cap[2] + delta * self.palm_nw
            self.palm_applied = self.palm_d

    def _digit_floor_update(self, ctx: SkillContext) -> None:
        """Per long finger of the wrap: extra flexion depth while its strongest link on the object reads below the floor."""
        from .reach import finger_of_link, hand_forces
        mx: dict = {}
        for link, F in hand_forces(ctx, self.side, self.obj).items():
            seg = finger_of_link(self.side, link)
            if seg:
                mx[seg] = max(mx.get(seg, 0.0), F)
        wrap_f = tuple((getattr(self.shape, "options", None) or {}).get("fingers", ()) or ()) or (
            "index", "middle", "ring", "little")
        lo, rate, cap = float(self.digit_floor_N), float(self.digit_floor_rate) * ctx.dt, float(self.digit_floor_max)
        for f in wrap_f:
            if f == "thumb":
                continue
            e = self.digit_extra.get(f, 0.0)
            F = mx.get(f, 0.0)
            if F < lo:
                e = min(cap, e + rate)
            elif F > 2.0 * lo:
                e = max(0.0, e - rate)
            self.digit_extra[f] = e

    def _track_moving(self, ctx: SkillContext) -> bool:
        """The arm carries this object along a track that moves at t + move_lead_s (move brace)."""
        drv = ctx.blackboard.get(f"arm_{self.side}")
        if drv is None or getattr(drv, "mode", None) != "object" or getattr(drv, "obj", None) != self.obj:
            return False
        tr = getattr(drv, "track", None)
        if tr is None:
            return False
        h = 0.02
        tl = ctx.t + self.move_lead_s
        try:
            p1, R1 = tr.at(tl - h)
            p2, R2 = tr.at(tl + h)
        except Exception:                              # noqa: BLE001
            return False
        v = float(np.linalg.norm(np.asarray(p2) - np.asarray(p1))) / (2 * h)
        c = float(np.clip((np.trace(np.asarray(R1).T @ np.asarray(R2)) - 1.0) / 2.0, -1.0, 1.0))
        w = math.degrees(math.acos(c)) / (2 * h)
        return v > self.move_v or w > self.move_w_deg

    def _a_planned(self, ctx: SkillContext):
        if callable(self.a_planned):
            return self.a_planned(ctx)
        if self.a_planned is not None:
            return self.a_planned
        return ctx.blackboard.get(f"a_planned_{self.obj}")

    def step(self, ctx: SkillContext) -> Status:
        s, t = self.side, ctx.t
        cmd = self.reg.update(ctx.obs, ctx.cmd.grip, a_planned=self._a_planned(ctx), t=t)
        ctx.cmd.grip[:] = cmd.grip
        self.alpha = a = float(cmd.alpha)
        if self.brace_alpha is not None:
            on = ctx.blackboard.get(self.brace_key) in self.brace_on
            T_b = self.brace_in_T if on else self.brace_out_T
            self.brace_w = float(np.clip(self.brace_w + (1.0 if on else -1.0) * ctx.dt / max(T_b, 1e-3), 0.0, 1.0))
            if self.brace_w > 0.0:
                a = max(a, M.minjerk(self.brace_w) * float(self.brace_alpha))
                self.alpha = a
        if self.move_alpha is not None:
            on = self._track_moving(ctx)
            T_b = self.brace_in_T if on else self.brace_out_T
            self.move_wt = float(np.clip(self.move_wt + (1.0 if on else -1.0) * ctx.dt / max(T_b, 1e-3), 0.0, 1.0))
            if self.move_wt > 0.0:
                a = max(a, M.minjerk(self.move_wt) * float(self.move_alpha))
                self.alpha = a
        q_cl = blend(self.q_from, self.q_final, M.minjerk((t - self.t0) / self.finish_T))
        q = dict(q_cl)
        qc = self.q_contact
        if self.digit_floor_N is not None:
            self._digit_floor_update(ctx)
        for n in self.reg_names:
            if n in q_cl:
                an = a * self.thumb_alpha if "_thumb_" in n else a
                if self.digit_extra:
                    an = an + self.digit_extra.get(finger_of_actuator(n), 0.0)
                q[n] = qc[n] + an * (q_cl[n] - qc[n])
        if self.pull_in:
            w = M.minjerk((t - self.t0) / max(self.pull_T, 1e-3))
            for n in q:
                f = finger_of_actuator(n)
                if not f or f == "thumb":
                    continue
                for key, off in self.pull_in.items():
                    if n.endswith(f"_{key}_flex" if key in ("mcp", "cmc") else f"_{key}"):
                        q[n] = q[n] + w * float(off)
        write(ctx, q)
        if self.palm_N is not None:
            self._palm_seat(ctx)
        # the object left the hand?
        g = grasp_links(ctx, s, self.obj, min_N=0.2)
        lost = "thumb" not in g or not any(f in g for f in ("index", "middle", "ring", "little"))
        if lost:
            self.lost_since = t if self.lost_since is None else self.lost_since
        else:
            self.lost_since = None
        self.n += 1
        if self.n % self.log_every == 1:
            d = cmd.diag
            ok, viol = thumb_check(ctx, self.shape, s)
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grip", F=round(d.get("F", 0.0), 2),
                     L=round(d.get("L", 0.0), 3), F_goal=round(d.get("F_goal", 0.0), 2), mu=round(d.get("mu", 0.0), 3),
                     ratio=round(d.get("ratio", 0.0), 3), alpha=round(a, 3), beta=round(d.get("beta", 0.0), 4),
                     slip_mm_s=round(d.get("slip_mm_s", 0.0), 2), reflexes=d.get("reflexes"), thumb_ok=ok,
                     thumb_viol=viol, segs={k: round(v, 2) for k, v in g.items()},
                     **({"palm_f": round(self.palm_f, 2), "palm_mm": round(self.palm_d * 1e3, 1)} if self.palm_N is not None else {}))
        if self.lost_since is not None and t - self.lost_since >= self.lose_s:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="lost", segs={k: round(v, 2) for k, v in g.items()})
            return Status.FAILED
        return Status.RUNNING


class Release(Skill):
    name = "release"

    def __init__(self, side: str, obj: str, shape, *, T: float = 0.6, back_off: float | None = None, stiff_arm: float = 0.9,
                 up: float = 0.03, open_a: float = -1.0, thumb_away_deg: float = 25.0, back_T: float = 0.8,
                 timeout_s: float = 4.0, back_at: float = 0.6):
        self.side, self.obj, self.shape, self.T, self.back_off, self.stiff_arm = side, obj, shape, T, back_off, stiff_arm
        self.up, self.open_a, self.thumb_away_deg, self.back_T, self.timeout_s = up, open_a, thumb_away_deg, back_T, timeout_s
        self.back_at = back_at
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx, rebase=True)
        drv.trunk = False
        if self.back_off is None:
            # far enough that the opened fingers, which wrapped the far side, clear the object before the next skill
            # moves the arm sideways (4 cm left a bottle's far side under the fingertips: Home then knocked it over)
            o = ctx.scene.obj(self.obj)
            r = float(np.max(o.profile[:, 1])) if len(getattr(o, "profile", [])) else 0.03
            self.back_off = 2.0 * r + 0.02
        self.t_back_end = None                      # the withdrawal is planned once the hand is free (step)
        self.t_expected_end = None                  # unknown until then: the next step must not overlap early
        self.hand_names = hand_actuators(ctx, s)
        self.q0 = commanded(ctx, self.hand_names)
        self.q1 = self.shape.at(self.open_a)
        self.thumb_flex = f"{s}_thumb_cmc_flex"
        self.g0 = ctx.cmd.grip.copy()
        self.floor = float(ctx.info["grip_channels"].get("min_effective", 0.05))
        self.t0 = ctx.t
        self.free_since = None

    def step(self, ctx: SkillContext) -> Status:
        s, t = self.side, ctx.t
        u = min(1.0, (t - self.t0) / self.T)
        w = M.minjerk(u)
        for c in _side_channels(s):
            i = GRIPS.index(c)
            ctx.cmd.grip[i] = self.g0[i] + w * (min(self.floor, self.g0[i]) - self.g0[i])
        q = blend(self.q0, self.q1, w)
        if self.thumb_away_deg and self.thumb_flex in q:
            q[self.thumb_flex] = q[self.thumb_flex] - w * math.radians(self.thumb_away_deg)
        write(ctx, q)
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        drv.homing = False
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
        # free: no digit on the object any more (a palm still leaning lightly on it, < 1.5 N, does not hold it)
        gl = grasp_links(ctx, s, self.obj, min_N=0.05)
        touching = any(k != "palm" for k in gl) or gl.get("palm", 0.0) >= 1.5
        if touching:
            self.free_since = None
        elif self.free_since is None:
            self.free_since = t
        if self.t_back_end is None and ((self.free_since is not None and t - self.free_since >= 0.15 and u >= self.back_at)
                                        or u >= 1.0 and t - self.t0 >= self.T + 0.6):
            # withdraw only once the opened hand is free of the object (or after T + 0.6 s): away from the object's
            # axis and from the palm, and up (backing out while the opened fingers still lay round the far side
            # dragged released bottles / cups over: 2026-11-13 harness)
            tr = drv.track
            p0, R0 = tr.p_end.copy(), tr.R_end.copy()
            o = ctx.scene.obj(self.obj)
            radial = p0 - np.asarray(o.pos, float)
            radial[2] = 0.0
            radial = radial / max(float(np.linalg.norm(radial)), 1e-9)
            pout = R0[:, 2] / max(float(np.linalg.norm(R0[:, 2])), 1e-9)
            out = radial + pout
            out = out / max(float(np.linalg.norm(out)), 1e-9)
            self.t_back_end = tr.add(t, self.back_T, p=p0 + self.back_off * out + np.array([0.0, 0.0, self.up]),
                                     label="back_off")
            self.t_expected_end = self.t_back_end
        if (u >= 1.0 and self.t_back_end is not None and t >= self.t_back_end and self.free_since is not None
                and t - self.free_since >= 0.2):
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="released")
            return Status.DONE
        return Status.RUNNING


# =====================================================================================================================
# GuardedWrap (a new class: WrapGrasp and every existing default are unchanged)
# =====================================================================================================================
def hand_region(side: str, link: str) -> str | None:
    """'palm' (the hand link: palm, metacarpal heads and pads share it), 'thumb_base' (Thumb1: the thenar / thumb
    metacarpal), else the digit ('thumb', 'index', 'middle', 'ring', 'little') of a hand link name; None otherwise."""
    pre = hand_link(side)
    if not link.startswith(pre):
        return None
    rest = link[len(pre):]
    if rest == "":
        return "palm"
    if rest.startswith("Thumb1"):
        return "thumb_base"
    for k, v in (("Thumb", "thumb"), ("Index", "index"), ("Middle", "middle"), ("Ring", "ring"), ("Pinky", "little")):
        if rest.startswith(k):
            return v
    return None


class GuardedWrap(WrapGrasp):
    """A wrap that arrives round the object without pushing it, then closes with the arm still.

        GuardedWrap(side, obj, shape, contact_pose, v_ins=0.08, close_at_mm=6, react_far_mm=8, max_react=2, ...)

    contact_pose(ctx) -> kin.Pose: the hand-link pose at contact from the LIVE object pose (e.g. shape.wrist_for).
    Use after a Reach that ends at a pre-grasp station a few cm back along shape.approach_dir with the hand at a wide
    preshape (power.wide_shape). Phases:
    * insert: continues the reach's track with one min-jerk segment to the live contact pose (peak <= v_ins m/s,
      starting overlap_s before the reach's approach ends: one deceleration, no stop); the remaining path follows the
      object's measured position; the measured wrist error is homed while nothing touches. The hand keeps its wide
      approach posture.
    * contact gate (every tick, force >= eps_N on the object): the palm region (hand link: palm + metacarpal heads,
      or the thenar) touching -> the arm stops (blended over 0.12 s) and the closure starts; a DIGIT touching while the
      measured wrist is still > react_far_mm short of the contact pose -> a corrective sub-movement (stop, back off
      back_mm along the approach and side_mm away from the touch, open that digit further, insert again; at most
      max_react, with a refractory period while backing off); a digit touching nearer than that -> stop and close.
      Never pushes through a contact.
    * anticipatory closure: with no contact, the closure starts when the measured wrist is close_at_mm short of the
      contact pose (the hand finishes its insertion while the digits come round, as people start closing before the
      palm arrives). The closure is the shape's recipe re-timed (fingers_by, thumb_from: thumb and fingers together
      by default), over close_T, with whatever opening the approach added faded out over its first 40 %.
    * optional palm press (press_mm > 0): once the thumb and press_after_n long fingers touch, the palm is pressed
      along its normal (<= press_mm) while the palm is off and the object has moved < push_stop_mm since the closure.
    DONE when the thumb and min_long long fingers press >= 0.5 N for settle_s with >= 70 % of the closure (event
    'grasped' with palm = palm region >= 0.5 N; 'grasp_summary' with the corrective moves and the object's travel);
    FAILED when the object tilts > tilt_fail_deg before the closure or there is no grasp 1 s after it. Hold / Release
    work after it as after WrapGrasp (the blackboard facts are the same)."""
    name = "guarded_wrap"

    def __init__(self, side: str, obj: str, shape, contact_pose, *, v_ins: float = 0.08, T_ins_min: float = 0.3,
                 overlap_s: float = 0.15, eps_N: float = 0.08, close_T: float = 0.6, close_at_mm: float = 6.0,
                 react_far_mm: float = 8.0, max_react: int = 2, back_mm: float = 10.0, side_mm: float = 4.0,
                 react_T: float = 0.35, open_thumb: dict | None = None, open_finger: float = -1.0,
                 fingers_by: float = 0.5, thumb_from: float = 0.0, squeeze_from: float = 0.5,
                 thumb_squeeze_from: float = 0.75, press_mm: float = 0.0, press_after_n: int = 2,
                 push_stop_mm: float | None = 4.0, min_long: int = 2, settle_s: float = 0.15, timeout_s: float = 6.0,
                 tilt_fail_deg: float = 45.0, track_obj: bool = True, stiff_arm: float = 1.0,
                 track_reset: bool = False, **kw):
        super().__init__(side, obj, shape, min_long=min_long, stiff_arm=stiff_arm, tilt_fail_deg=tilt_fail_deg,
                         timeout_s=timeout_s, **kw)
        self.contact_pose = contact_pose
        # track_reset (opt-in): once grasped, the arm driver's tracking options a Reach(track={...}) set (reach.TRACK_KEYS:
        # IK continuity, homing anti-windup, ...) go back to the ArmDriver defaults, so the carries / place that follow
        # run as without them (power + reach tracking options: 7 / 20 soda held-out place timeouts with them persisting)
        self.track_reset = bool(track_reset)
        self.v_ins, self.T_ins_min, self.overlap_s, self.eps_N = v_ins, T_ins_min, overlap_s, eps_N
        self.close_T, self.close_at_mm, self.react_far_mm, self.max_react = close_T, close_at_mm, react_far_mm, max_react
        self.back_mm, self.side_mm, self.react_T = back_mm, side_mm, react_T
        self.open_thumb = dict(open_thumb if open_thumb is not None else
                               {"thumb_cmc_flex": -0.25, "thumb_mcp_flex": -0.2, "thumb_ip_flex": -0.3})
        self.open_finger = open_finger
        self.recipe = dict(fingers_by=fingers_by, thumb_from=thumb_from, squeeze_from=squeeze_from,
                           thumb_squeeze_from=thumb_squeeze_from)
        self.press_mm, self.press_after_n, self.push_stop_mm_c = press_mm, press_after_n, push_stop_mm
        self.settle_s, self.track_obj = settle_s, track_obj

    # ---- helpers --------------------------------------------------------------------------------------------------
    def _contacts(self, ctx: SkillContext) -> dict:
        """{region: (summed force, [contact dicts])} of this hand on the object."""
        out: dict = {}
        for c in ctx.obs["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                if b != self.obj:
                    continue
                k = hand_region(self.side, a)
                if k is None:
                    continue
                f, lst = out.get(k, (0.0, []))
                out[k] = (f + float(c["force"]), lst + [c])
        return out

    def _target(self, ctx: SkillContext):
        P = self.contact_pose(ctx)
        return np.asarray(P.p, float) + self.lat, np.asarray(P.R, float)

    def _rem_mm(self, ctx: SkillContext) -> float:
        """Remaining insertion (mm) of the MEASURED wrist along the approach direction to the live contact pose."""
        p_t, _ = self._target(ctx)
        pm, _ = link_pose(ctx, hand_link(self.side))
        return 1e3 * float((p_t - pm) @ self.d)

    def _stop_arm(self, ctx: SkillContext, T: float = 0.12) -> None:
        tr = ArmDriver.of(ctx, self.side).track
        p_now, _ = tr.at(ctx.t)
        tr.shift_goal(p_now - tr.p_end, ctx.t, T)

    def _insert(self, ctx: SkillContext, t0: float | None = None) -> None:
        tr = ArmDriver.of(ctx, self.side).track
        p_t, R_t = self._target(ctx)
        L = float(np.linalg.norm(p_t - tr.p_end))
        T = max(self.T_ins_min, 1.875 * L / max(self.v_ins, 1e-3))
        t0 = ctx.t if t0 is None else t0
        self.t_ins_end = tr.add(t0, T, p=p_t, R=R_t, label="insert")
        self.t_expected_end = self.t_ins_end + self.close_T
        self.p_goal = p_t.copy()

    def _moved_mm(self, ctx: SkillContext, xy0) -> float | None:
        return None if xy0 is None else round(1e3 * float(np.linalg.norm(self._obj_xy(ctx) - xy0)), 1)

    # ---- skill ----------------------------------------------------------------------------------------------------
    def start(self, ctx: SkillContext) -> None:
        import copy
        super().start(ctx)                                  # claims, efforts, fingers, q_from / q_pre, thumb offset
        self.obj_xy0 = self._obj_xy(ctx)
        tr = ArmDriver.of(ctx, self.side).track
        self.shape_c = copy.copy(self.shape)
        self.shape_c.options = dict(self.shape.options, **self.recipe)
        self.lat = np.zeros(3)
        self.d = approach_dir(self.shape, self.contact_pose(ctx).R)
        self.n_react, self.t_refr, self.react_info = 0, -1.0, []
        self.dig_off: dict = {}
        self.dig_off_t0, self.dig_off_T = None, self.react_T
        self.obj_xy_c = None
        self._insert(ctx, t0=max(ctx.t, tr.t_end - self.overlap_s))
        self.phase, self.t_close, self.pressing, self.press_d = "insert", None, False, 0.0
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="insert",
                 L_mm=round(1e3 * float(np.linalg.norm(self.p_goal - tr.at(ctx.t)[0])), 1),
                 T=round(self.t_ins_end - ctx.t, 3))

    def _begin_close(self, ctx: SkillContext, why: str) -> None:
        self.phase, self.t_close = "close", ctx.t
        self.t_expected_end = ctx.t + self.close_T
        self.obj_xy_c = self._obj_xy(ctx)
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="close", why=why,
                 rem_mm=round(self._rem_mm(ctx), 1), n_react=self.n_react, moved_mm=self._moved_mm(ctx, self.obj_xy0),
                 reach_diag=ctx.blackboard.get(f"reach_diag_{self.side}"))

    def _react(self, ctx: SkillContext, who: str, cl: list) -> None:
        s = self.side
        self.n_react += 1
        tr = ArmDriver.of(ctx, s).track
        p_c = np.mean([np.asarray(c["point"], float) for c in cl], axis=0)
        away = p_c - np.asarray(ctx.scene.obj(self.obj).pos, float)
        away[2] = 0.0
        away = away - (away @ self.d) * self.d
        na = float(np.linalg.norm(away))
        away = away / na if na > 1e-6 else np.zeros(3)
        self.lat = self.lat + 1e-3 * self.side_mm * away
        p_now, R_now = tr.at(ctx.t)
        back = p_now - 1e-3 * self.back_mm * self.d + 1e-3 * self.side_mm * away
        tr.shift_goal(p_now - tr.p_end, ctx.t, 0.1)                       # stop (blended)
        t_b = tr.add(ctx.t + 0.05, self.react_T, p=back, R=R_now, label="react_back")
        self.dig_off_t0, self.dig_off_T = ctx.t, self.react_T
        if who == "thumb":
            for suf, off in self.open_thumb.items():
                k = f"{s}_{suf}"
                self.dig_off[k] = self.dig_off.get(k, 0.0) + float(off)
        else:
            q_o = self.shape.at(self.open_finger)
            for k in self.hand_names:
                if finger_of_actuator(k) == who and (k.endswith("_mcp_flex") or k.endswith("_curl")):
                    self.dig_off[k] = min(0.0, q_o[k] - self.q_pre.get(k, q_o[k])) - 0.1
        self._insert(ctx, t0=t_b - 0.1)
        self.t_refr = t_b                                      # digit contacts are expected while backing off
        self.phase = "insert"
        info = {"who": who, "F": round(sum(float(c["force"]) for c in cl), 2), "rem_mm": round(self._rem_mm(ctx), 1),
                "away": [round(float(x), 2) for x in away], "n": self.n_react}
        self.react_info.append(info)
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="react", **info)

    def step(self, ctx: SkillContext) -> Status:
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        o = ctx.scene.obj(self.obj)
        if o.tilt_deg > self.tilt_fail_deg and self.phase != "close":
            ctx.mark(skill=self.name, side=s, event="object_toppled", obj=self.obj, tilt=round(o.tilt_deg, 1))
            return Status.FAILED
        touching = {k: v for k, v in self._contacts(ctx).items() if v[0] >= self.eps_N}
        if self.phase == "insert":
            if self.track_obj:
                p_t, _ = self._target(ctx)
                dp = p_t - self.p_goal
                if float(np.linalg.norm(dp)) > 0.002 and not touching:
                    drv.track.shift_goal(dp, t, 0.2)
                    self.p_goal = p_t.copy()
            drv.homing = not touching
            drv.homing_mask = None
            rem = self._rem_mm(ctx)
            digits = [k for k in touching if k not in ("palm", "thumb_base")]
            if "palm" in touching or "thumb_base" in touching:
                self._stop_arm(ctx)
                self._begin_close(ctx, "palm" if "palm" in touching else "thenar")
            elif digits and t < self.t_refr:
                pass
            elif digits:
                if rem > self.react_far_mm and self.n_react < self.max_react:
                    who = max(digits, key=lambda k: touching[k][0])
                    self._react(ctx, who, touching[who][1])
                else:
                    self._stop_arm(ctx)
                    self._begin_close(ctx, "digit_near" if rem <= self.react_far_mm else "digit_max_react")
            elif rem <= self.close_at_mm:
                self._begin_close(ctx, "near")
            elif t > self.t_ins_end + 0.6:
                self._begin_close(ctx, "insert_timeout")
        elif self.phase == "close":
            drv.homing = False
            n_f = sum(k in touching for k in ("index", "middle", "ring", "little"))
            if self.press_mm > 0 and not self.pressing and "thumb" in touching and n_f >= self.press_after_n:
                self.pressing = True
                nrm = -link_pose(ctx, hand_link(s))[1][:, 2]
                self.n_press = nrm / max(float(np.linalg.norm(nrm)), 1e-9)
            if self.pressing and "palm" not in touching:
                moved = self._moved_mm(ctx, self.obj_xy_c) or 0.0
                if self.push_stop_mm_c is None or moved < self.push_stop_mm_c:
                    inc = min(1e-3 * self.press_mm - self.press_d, 10e-3 * ctx.dt)
                    if inc > 0:
                        drv.press = drv.press + inc * self.n_press
                        self.press_d += inc
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
        if self.phase == "insert":
            q = blend(self.q_from, self.q_pre, M.minjerk((t - self.t0) / self.pre_T))
            for k, dd in self.thumb_off.items():
                q[k] = self.q_pre[k] + dd
            if self.dig_off:
                w = M.minjerk((t - self.dig_off_t0) / max(self.dig_off_T, 1e-3))
                for k, dd in self.dig_off.items():
                    if k in q:
                        q[k] = q[k] + w * dd
            write(ctx, q)
            return Status.RUNNING
        u = (t - self.t_close) / self.close_T
        q = self.shape_c.closure(u)
        wrap_f = tuple((getattr(self.shape, "options", None) or {}).get("fingers", ()) or ())
        if wrap_f:
            for k in q:
                f = finger_of_actuator(k)
                if f and f != "thumb" and f not in wrap_f and k in self.q_pre:
                    q[k] = self.q_pre[k]
        w = 1.0 - M.minjerk(u / 0.4)
        for off in (self.thumb_off, self.dig_off):
            for k, dd in off.items():
                if k in q:
                    q[k] = q[k] + w * dd
        write(ctx, q)
        g = grasp_links(ctx, s, self.obj, min_N=0.05)
        if "thumb" in g and g["thumb"] >= 1.0 and u >= 0.6 and self.grip_thumb_hold is not None:
            ctx.cmd.effort(f"{s}_thumb", self.grip_thumb_hold)
        g5 = grasp_links(ctx, s, self.obj, min_N=0.5)
        ok = "thumb" in g5 and sum(f in g5 for f in self.fingers) >= self.n_long
        self.held_since = (t if self.held_since is None else self.held_since) if ok else None
        if self.held_since is not None and t - self.held_since >= self.settle_s and u >= 0.7:
            self._capture(ctx, palm="palm" in g5)
            if self.track_reset:
                from .reach import TRACK_KEYS
                for k in TRACK_KEYS:
                    if hasattr(type(drv), k):
                        setattr(drv, k, getattr(type(drv), k))
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grasp_summary", n_react=self.n_react,
                     react=self.react_info, press_mm=round(1e3 * self.press_d, 1),
                     moved_mm=self._moved_mm(ctx, self.obj_xy0), reach_diag=ctx.blackboard.get(f"reach_diag_{s}"))
            return Status.DONE
        if u > 1.0 and t - self.t_close > self.close_T + 1.0:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_grasp",
                     contacts={k: round(v, 2) for k, v in grasp_links(ctx, s, self.obj, 0.05).items()})
            return Status.FAILED
        return Status.RUNNING
