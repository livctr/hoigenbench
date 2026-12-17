"""Recap / screw-down of a child-resistant (push-and-turn) cap at a person-like rate (2026-12-14). Opt-in, new file.

`ThreadReader(cap)`: the cap's thread state from obs["extra"] only (angle, engaged, shell push, shell spin), progress and
rate bookkeeping. No state writes.

`phased(Base)`: a PHASE-LOCKED palm push-and-turn built on a PalmPushTurn-like skill (liquid_medicine/pushturn.py; passed
in, so this module imports no task code). What it fixes (measured on pill_organizer):
- the shell's lugs drop in only in a ~4-deg window every `pitch_deg` (60); on the lug tops the palm slips on the shell
  and a window is ridden over above ~90 deg/s; a light back stroke that turns the shell < one pitch back gains NOTHING
  (same window again), a lifted back stroke loses ~20 deg to the landing twist (24-33 deg of thread per 53-deg stroke).
- here the palm stays on the shell at `F_light` (below the spring preload: lugs apart, the shell turns with the palm) and
  the back stroke is CLOSED ON THE MEASURED SHELL SPIN: it stops `lead_deg` behind the next window (one pitch back),
  then presses and creeps forward (`omega_creep_deg_s`) until the shell gives way (push >= push_eng), then drives at
  `omega_deg_s`. One pitch of thread per stroke. Before the first window is known (and after a missed one) the back
  stroke is lifted (the shell stays), so the search always moves on.
Marks: event "stroke" (n, gain_deg, cap_deg, rate_deg_s since the first engaged stroke), "window", "short", "miss".
"""
from __future__ import annotations

import math


class ThreadReader:
    def __init__(self, cap):
        self.cap, self.a0, self.t0 = cap, None, None

    def read(self, ctx):
        x = ctx.obs["extra"]
        g = lambda k, d=0.0: float(x.get(f"{self.cap}_{k}", d))
        return {"angle": g("thread_angle"), "engaged": g("thread_engaged") > 0.5, "push": g("push"), "spin": g("shell_spin")}

    def seated(self, ctx, seat_deg=3.0):
        r = self.read(ctx)
        return r["engaged"] and r["angle"] <= math.radians(seat_deg)

    def rate_deg_s(self, ctx):
        """Thread rate since the first call that found the thread engaged."""
        r = self.read(ctx)
        if not r["engaged"]:
            return 0.0
        if self.a0 is None:
            self.a0, self.t0 = r["angle"], ctx.t
        return math.degrees(self.a0 - r["angle"]) / max(ctx.t - self.t0, 1e-3)


def phased(Base):
    class PhasedPushTurn(Base):
        name = "phased_push_turn"

        def __init__(self, *a, pitch_deg=60.0, lead_deg=4.0, omega_back_deg_s=200.0, k_back=9.0, omega_creep_deg_s=30.0,
                     omega_search_deg_s=45.0, back_extra_deg=25.0, T_back_max=1.0, F_light=4.0, T_hold=0.05,
                     regrip=False, T_rg=0.2, rg_lead_deg=8.0, rg_max=2, **k):
            super().__init__(*a, F_light=F_light, **k)
            r = math.radians
            self.pitch, self.lead, self.w_back, self.k_back = r(pitch_deg), r(lead_deg), r(omega_back_deg_s), k_back
            self.w_creep, self.w_search, self.back_extra, self.T_back_max, self.T_hold = r(omega_creep_deg_s), r(omega_search_deg_s), r(back_extra_deg), T_back_max, T_hold
            # regrip=True: a back stroke that ends at its limit (th0 - back_extra: the arm's room, e.g. the chest) short of
            # the goal lifts the palm, turns it forward in the air by the shortfall + rg_lead and drags the shell on
            self.regrip, self.T_rg, self.rg_lead, self.rg_max, self.n_rg = bool(regrip), T_rg, r(rg_lead_deg), int(rg_max), 0
            self.reader = ThreadReader(self.cap)

        def start(self, ctx):
            super().start(ctx)
            self.phase, self.uW, self.t_hi, self.t_lo, self.thr_n = "down", None, None, None, None
            self.th_end = self.th0 + self.stroke

        def _reg(self, ctx, F, dm, lo, hi):
            if F > hi:
                self.s -= self.v_press * ctx.dt
            elif F < lo:
                self.s += (self.v_free if F < self.F_touch else self.v_press) * ctx.dt
            self.s = min(self.s, self.s_max, dm + self.lead_max)

        def _to(self, ctx, ph, **kw):
            self.phase, self.t_ph = ph, ctx.t
            if kw:
                ctx.mark(skill=self.name, **kw)

        def step(self, ctx):
            from hoigenbench.skills.context import Status
            dt = ctx.dt
            ctx.cmd.stiff(f"{self.side}_hand", 1.3)
            ctx.cmd.stiff(f"{self.side}_arm", self.stiff)
            F, dm, rd = self._force(ctx), self._depth(ctx), self.reader.read(ctx)
            self.peak = max(self.peak, F)
            push, u, thr = rd["push"], self.dirn * rd["spin"], math.degrees(rd["angle"])
            eng = push >= self.push_eng
            if ctx.t - self.t0 > self.timeout_s:
                ctx.mark(skill=self.name, event="timeout", strokes=self.n)
                return Status.FAILED
            ph = self.phase
            if ph in ("down", "press"):
                self._reg(ctx, F, dm, self.F_set, self.F_max)
                self.t_hi = (self.t_hi or ctx.t) if F >= self.F_turn else None
                if self.t_hi is not None and ctx.t - self.t_hi >= (0.15 if ph == "down" else self.T_hold):
                    self.t_hi = None
                    self._to(ctx, "drive" if eng else "creep")
            elif ph == "creep":
                self._reg(ctx, F, dm, self.F_set, self.F_max)
                w = self.w_search
                if self.uW is not None:                  # the window is expected one pitch behind the last one: fast up to it
                    ahead = (self.uW - self.pitch) - u - math.radians(4.0)
                    w = min(max(self.w_creep, 6.0 * ahead), 2.0 * self.w_search) if ahead > 0 else self.w_creep
                self.th += w * dt
                if eng:
                    self.uW = u
                    self._to(ctx, "drive", event="window", n=self.n, spin_deg=round(math.degrees(rd["spin"]), 1),
                             th=round(math.degrees(self.th), 1), cap_deg=round(thr, 1))
                elif self.th >= self.th_end:
                    self.uW = None                      # rode the lug tops to the end: search on with a lifted back stroke
                    self._to(ctx, "unload", event="miss", n=self.n, cap_deg=round(thr, 1))
            elif ph == "drive":
                self._reg(ctx, F, dm, self.F_set, self.F_max)
                self.th += self.omega * dt
                if eng:
                    self.uW, self.t_lo = u, None
                else:
                    self.t_lo = self.t_lo or ctx.t
                    if ctx.t - self.t_lo > 0.1:
                        self.t_lo = None
                        self._to(ctx, "creep")
                if self.th >= self.th_end or self.done(ctx):
                    self._to(ctx, "unload")
            elif ph == "unload":
                self._reg(ctx, F, dm, self.F_light - 1.0, self.F_light + 1.0)
                if (push < 0.0005 and F < self.F_light + 2.0) or ctx.t - self.t_ph > 0.5:
                    self.n += 1
                    gain = None if self.thr_n is None else round(self.thr_n - thr, 1)
                    self.thr_n = thr
                    ctx.mark(skill=self.name, event="stroke", n=self.n, gain_deg=gain, cap_deg=round(thr, 1), F=round(F, 1),
                             peak=round(self.peak, 1), rate_deg_s=round(self.reader.rate_deg_s(ctx), 1))
                    if self.done(ctx) or self.n >= self.max_strokes:
                        self.s_up = self.s
                        self._to(ctx, "up", event="done", strokes=self.n, peak=round(self.peak, 1))
                    elif self.uW is None:
                        self.s_up, self.th_b = self.s, self.th
                        self._to(ctx, "air_up")
                    else:
                        self.u_goal = self.uW - self.pitch - self.lead
                        self._to(ctx, "back")
            elif ph == "back":
                # closed on the MEASURED shell spin (a dev run: an open 240 deg/s command ran 58 deg ahead of the arm, hit its limit,
                # and the shell arrived during the press, 12 deg short or 10 over): proportional approach, then wait for
                # the shell to stand still
                self._reg(ctx, F, dm, self.F_light - 1.0, self.F_light + 1.0)
                e = u - self.u_goal                      # > 0: the shell still has to turn back this far
                at_lim = self.th <= self.th0 - self.back_extra
                if e > 0.0 and not at_lim:
                    self.th -= min(self.w_back, self.k_back * e + math.radians(3.0)) * dt
                du = abs(u - getattr(self, "_u_last", u)) / dt
                self._u_last = u
                self.t_still = (getattr(self, "t_still", None) or ctx.t) if du < math.radians(10.0) else None
                still = self.t_still is not None and ctx.t - self.t_still >= 0.05
                if self.regrip and at_lim and still and e > math.radians(1.5) and self.n_rg < self.rg_max:
                    self.n_rg += 1
                    self.s_up, self.th_b, self.th_rg, self.t_still = self.s, self.th, self.th + e + self.rg_lead, None
                    self._to(ctx, "rg_up", event="regrip", n=self.n, short_deg=round(math.degrees(e), 1))
                elif e <= 0.0 or (at_lim and still) or ctx.t - self.t_ph > self.T_back_max:
                    self.n_rg = 0
                    if e > math.radians(1.0):
                        ctx.mark(skill=self.name, event="short", n=self.n, short_deg=round(math.degrees(e), 1), th=round(math.degrees(self.th), 1))
                    self.th_end = min(max(self.th0 + self.stroke, self.th + self.pitch + self.lead + math.radians(6.0)),
                                      self.th0 + self.stroke + math.radians(8.0))
                    self.t_still = None
                    self._to(ctx, "press")
            elif ph == "rg_up":
                u_ = min(1.0, (ctx.t - self.t_ph) / self.T_up)
                self.s = self.s_up - (self.s_up + self.lift) * u_ * u_ * (3 - 2 * u_)
                if u_ >= 1.0 and ((F < self.F_touch and dm < -self.clear) or ctx.t - self.t_ph > self.T_up + 0.3):
                    self._to(ctx, "rg_fwd")
            elif ph == "rg_fwd":
                u_ = min(1.0, (ctx.t - self.t_ph) / self.T_rg)
                self.th = self.th_b + (self.th_rg - self.th_b) * u_ * u_ * (3 - 2 * u_)
                if u_ >= 1.0:
                    self._to(ctx, "rg_down")
            elif ph == "rg_down":
                self._reg(ctx, F, dm, self.F_light - 1.0, self.F_light + 1.0)
                if F >= self.F_light - 1.0 or ctx.t - self.t_ph > 0.8:
                    self._u_last = u
                    self._to(ctx, "back")
            elif ph in ("air_up", "up"):
                u_ = min(1.0, (ctx.t - self.t_ph) / self.T_up)
                self.s = self.s_up - (self.s_up + self.lift) * u_ * u_ * (3 - 2 * u_)
                if u_ >= 1.0 and ((F < self.F_touch and dm < -self.clear) or ctx.t - self.t_ph > self.T_up + self.t_clear):
                    if ph == "up":
                        return Status.DONE
                    self._to(ctx, "air_back")
            elif ph == "air_back":
                u_ = min(1.0, (ctx.t - self.t_ph) / self.T_back)
                self.th = self.th_b + (self.th0 - self.th_b) * u_ * u_ * (3 - 2 * u_)
                if u_ >= 1.0:
                    self.th_end = self.th0 + self.stroke
                    self._to(ctx, "down")
            if self.phase != getattr(self, "_ph_last", None):
                self._ph_last = self.phase
                ctx.mark(skill=self.name, event="ph", ph=self.phase, th=round(math.degrees(self.th), 1), F=round(F, 1),
                         push_mm=round(1e3 * push, 2), spin_deg=round(math.degrees(rd["spin"]), 1))
            self._drive(ctx)
            return Status.RUNNING

    return PhasedPushTurn


# ---- ORDINARY threaded closures (2026-12-14; opt-in, new names only: nothing above changes) --------------------------------
# A plain screw cap / pump collar (bottle.py thread: catches after 8 deg clockwise on the thread start, running torque
# ~0.06 N m) recapped with the FINGERTIPS at a person-like rate: tripod pick where the cap lies -> up -> over the neck on
# the bottle's live axis (twist.seat_approach_pose: the hand arrives at the stroke window's start) -> ThreadSeat (track:
# press 1-1.5 N, turn until the thread catches) -> TwistStrokes(-1) with long strokes and short re-grips -> release.
# The library's official re-screw tail (drink_water / bottle_backpack) turns 25 deg per 2.3 s stroke (11-13 deg/s);
# FAST_SCREW asks for the whole stroke window per stroke and trims the re-grip dwell times.
_CEN = {"w_center": 1e-4, "center_joints": ["wrist_flex", "wrist_dev", "clav_elev", "clav_prot"]}
PINCH_KW = dict(F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0, seek_through_N=2.0, timeout_s=5.0, center=True,
                dz=-0.002, a_seek=0.0)
CARRY_KW = {"grip_mode": "depth", "F_floor_N": 1.0, "grip_kw": {"stiff_hand": 0.5, "stiff_ramp": True}, "arm_rate_deg_s": 150,
            "ik_kw": {"restarts": False, **_CEN}}
SEAT_KW = {"control": "track", "drop_in": False, "grip_mode": "depth", "F_floor_N": 1.0,
           "grip_kw": {"stiff_hand": 1.0, "stiff_ramp": True}, "ik_kw": {"restarts": False, "margin_deg": 4.0, **_CEN},
           "arm_rate_deg_s": 150, "press_gain": 0.004, "tilt_gain": 2.0, "max_tries": 4, "dz_max": 0.0005,
           "dz_backoff": 3e-05, "push_N": 1.5}
SEAT_GOAL_KW = {"up_m": 0.04, "edge_margin_deg": 6.0, "weights": {"wrist_flex": 1.0, "wrist_dev": 1.0}, "pick": "span",
                "margin_deg": 10.0}
SLOW_SCREW = {"n_strokes": 30, "use_live": True, "load_T": 0.15, "approach": 0.012, "return_T": 0.3, "regrip_seek_mm_s": 80,
              "regrip_feel_lost": True, "regrip_open_a": -0.3, "back_guard": True, "regrip_seek_through_N": 2.0,
              "center_tripod": True, "lift_freeze": True, "min_turn_deg": 15.0, "edge_margin_deg": 5.0,
              "edge_margin_end_deg": 3.0, "path_margin_deg": 10.0, "back_home_ki": 2.0, "regrip_home_ki": 4.0,
              "comply": False, "pinch_min_tips": 2, "regrip_window_s": 0.6, "roll": False, "max_strokes": 40,
              "max_failed": 8, "timeout_s": 60, "regrip_branch_ik": True, "regrip_memory": False,
              "path_weights": {"wrist_flex": 1.0, "wrist_dev": 1.0}, "regrip_arrive_mm": 2.0, "seat_tol_deg": 3.0,
              "release_wait_s": 0.12, "release_open_T": 0.2, "release_unload_T": 0.08}   # = bottle_backpack SCREW_KW
# Measured (refill_soap refill cap, presented at 50 deg, exact resumes, thread 382 -> 0 deg):
# 120 deg/s strokes (below) 16.2 s = 23.6 deg/s, 8 strokes of 52-63 deg, slip 0.3-0.4, no failed re-grip;
# 180 deg/s + back 240 + return 0.25: 19.7 s (slip 0.4-0.8); n 7 at 150 deg/s: 19.3 s (3 failed re-pinches);
# SLOW_SCREW's 25-deg strokes: 5 deg/s over the first 7 s. A faster wrist turn only slips more.
FAST_SCREW = {**SLOW_SCREW, "n_strokes": 5, "max_strokes": 14, "timeout_s": 40, "turn_rate_deg_s": 120.0,
              "back_rate_deg_s": 180.0, "return_T": 0.3}


def seated_fn(cap, seat_deg=3.0):
    rd = ThreadReader(cap)
    return lambda ctx: rd.seated(ctx, seat_deg)


def ordinary(ctx, side, cap, bot, shape, pfx, after, *, h=0.008, lane=None, when_reach=None, when_carry=None, up_m=0.12,
             pinch_kw=None, carry_kw=None, seat_goal_kw=None, seat_kw=None, screw_kw=None, release_kw=None,
             seat_deg=3.0, held_s=0.25, retries=2, pick=True, trunk=False, reach_cls=None):
    """Steps (names pfx + reach / pinch / up / carry / seat / screw / release) for `side`'s tripod `shape` to recap `cap`
    onto `bot` (held still by the other hand: the plan's job). Returns (steps, last step name). `when_carry`: predicate
    the carry over the neck waits for (the bottle presented and still). Every dict is merged over this module's presets.
    `reach_cls`: the plan's Reach subclass (e.g. one that clears a stale arm driver after a joint-space move)."""
    from hoigenbench.skills import events as EV
    from hoigenbench.skills.executor import Retry, Step
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.pinch import PinchCarry, PinchRelease, TripodPinch
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.twist import ThreadSeat, TwistStrokes, seat_approach_pose
    import numpy as np
    lane = lane or side
    lid = ctx.scene.obj(cap)
    key = f"twist_window_{cap}_seat"
    N = lambda s: pfx + s
    lid_axis = lambda c: (c.scene.obj(cap).base, c.scene.obj(cap).axis)
    carry = {**CARRY_KW, **(carry_kw or {})}
    goal_kw = {**SEAT_GOAL_KW, "key": key, **(seat_goal_kw or {})}
    seatcarry = {"free_yaw": False, "q_nom_key": key + "_q", "ik_kw": {"restarts": False, "margin_deg": 4.0, **_CEN}}
    seat = {**SEAT_KW, "q_nom_key": key + "_q", **(seat_kw or {})}
    screw = {**FAST_SCREW, "window_key": key, **(screw_kw or {})}
    rel = {"soft": True, "unpress": True, "ik_kw": {"restarts": False}, "back_off": 0.06, **(release_kw or {})}
    fail = Retry(N("reach"), max=retries)

    def up_goal(c):
        lb = np.asarray(c.scene.obj(cap).base, float)
        top = float(np.asarray(c.scene.obj(bot).top, float)[2]) if hasattr(c.scene.obj(bot), "top") else lb[2]
        return Pose(np.array([lb[0], lb[1], max(lb[2] + 0.06, min(top + 0.03, lb[2] + up_m))]), np.eye(3))
    st = []
    if pick:
        st += [Step(N("reach"), (reach_cls or Reach)(side, goal=lambda c: shape.wrist_for(c.scene.obj(cap), region=(h, None)), shape=shape,
                                      size=2 * lid.radius_at(h), obj=cap, other_arm_clear=0.005, stiff_arrive=1.0,
                                      upper_margin=0.01, approach_v_max=0.15, trunk=trunk), lane=lane, after=after,
                    on_fail=fail, when=when_reach),
               Step(N("pinch"), TripodPinch(side, cap, shape, **{**PINCH_KW, **(pinch_kw or {})}), lane=lane, after=N("reach"),
                    on_fail=fail),
               Step(N("up"), PinchCarry(side, cap, goal=up_goal, T=0.9, **carry), lane=lane, after=N("pinch"), on_fail=fail)]
        after = N("up")
    if when_carry is not None and pick:
        # the picked cap is HELD while the bottle is not yet presented (a dev run: an idle lane between `up` and a carry gated
        # by `when` runs no grip loop: the cap slid out of the tripod in 4.5 s, 'lost' at the carry's first tick)
        from hoigenbench.skills.pinch import PinchHold
        st.append(Step(N("wait"), PinchHold(side, cap, shape, grip_mode="depth"), lane=lane, after=after, until=when_carry,
                       on_fail=fail))
        after, when_carry = N("wait"), None
    st += [
        Step(N("carry"), PinchCarry(side, cap, goal=lambda c: seat_approach_pose(c, side, cap, bot, shape, direction=-1, **goal_kw),
                                    **{**carry, **seatcarry}), lane=lane, after=after, when=when_carry, on_fail=fail),
        Step(N("seat"), ThreadSeat(side, cap, bot, lid_axis, shape, **seat), lane=lane, after=N("carry"), on_fail=fail),
        Step(N("screw"), TwistStrokes(side, cap, lid_axis, shape, direction=-1, mate=bot, trunk=False, **screw), lane=lane,
             after=N("seat"), until=EV.held_for(seated_fn(cap, seat_deg), held_s)),
        Step(N("release"), PinchRelease(side, cap, shape, **rel), lane=lane, after=N("screw")),
    ]
    return st, N("release")
