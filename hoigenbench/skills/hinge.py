"""Hinged leaves pushed by a hand: room doors, cabinet doors, lids (from open_lever_door's let-go and stance
problems). Library module, opt-in: nothing else in the library imports it. Uses only what a policy sees (info
constants, obs, ctx.kin): no simulator state.

    from hoigenbench.skills import hinge
    leaf = hinge.HingeLeaf(ctx, "door")                  # hinge axis / pivot / friction / damping / inertia from constants
    leaf.update(ctx); leaf.th, leaf.w                    # measured angle (rad) and speed (rad/s), once per tick
    w = leaf.letgo_speed(th_target)                      # speed at which a let-go now coasts to th_target
    guard = hinge.ContactGuard("R", ("door", "door_lever"))   # hand force cap + stance margin -> push scale
    reg = hinge.LetGoRegulator(leaf, th_target=...)      # per-tick push command, lets go at the needed speed
    Step("push", hinge.HingePushLetGo("R", "door", parts=("door", "door_lever"), open_q=OPEN), ...)

What the pieces are for (measured on open_lever_door's reference plan):

1. **Let-go speed.** The reference plan pushed the leaf open-loop (a commanded arc at a ramped 0.85 rad/s, let go
   at a commanded 16 deg). When the hand lost the lever early the door left at ~0.57 rad/s and coasted to 65-79 deg
   (held-out h4: X2 lost); when it held, the door hit the stop. Here the let-go waits for the MEASURED speed that coasts
   to a target angle, from the free-coast model of a hinge with Coulomb friction tau_f and viscous damping b (both in
   the task constants, as a person feels a door's heaviness): I dw/dt = -tau_f - b w, so a leaf leaving at w0 travels
     d(w0) = (I / b) [w0 - (tau_f / b) ln(1 + b w0 / tau_f)]        (b > 0; I w0^2 / (2 tau_f) when b = 0).
   I is the leaf's: constants `inertia` if given, else a uniform slab about its edge, m (w^2 + t^2) / 3.
   Check on the held-out h4 log: let-go at 16.2 deg, 0.57 rad/s -> model 72 deg, measured 78.6 deg (the model is
   conservative by ~6 deg there).
2. **Contact guard.** The standing stance's backward margin at rest is ~52 mm (COM 49 mm in front of the ankles,
   the functional base's rear edge 3.5 mm behind them); a hand pushing forward at height h with force F moves the
   required centre of pressure back by F h / (m g) (40 N at 1 m: 54 mm). The reference plan's dev runs lost the stance
   (step_back) in 6 of 11 runs with fingers pressing the door at 118-313 N. The guard reads the hand's contact force on
   the given parts (obs contacts) and the stance margin (obs extra stance_margin, the monitor's own number) and returns
   a scale: 1 = push freely, 0 = hold (no new push), < 0 = back off.
3. **Pre-lean.** `push_lean_m(ctx, F, h)`: the forward lean (m) that keeps the required COP where it was under a
   coming push F at hand height h, F h / (m g), bounded by standing.LEAN_MAX_M; hand it to standing.Lean before the push
   (an anticipatory postural adjustment).
"""
from __future__ import annotations

import math

import numpy as np

from . import motion as M
from .context import SIDE_LINK, Skill, SkillContext, Status

G = 9.81
W_TAU_S = 0.05            # s: low-pass of the measured hinge speed (chosen: 3 control ticks at 60 Hz)
TH_STOP_BACK_DEG = 7.0    # chosen: the default coast target is this far short of the leaf's stop (a door that ends near
                          # its stop without slamming into it)
W_MARGIN = 0.10           # chosen: let go only above (1 + this) x the model's let-go speed (the model's friction and
                          # inertia are estimates; on h4 it under-predicted the coast by ~6 deg)
W_MAX = 1.2               # rad/s: never push the leaf faster than this (open_lever_door X4: full credit <= 1.5 rad/s)
F_CAP_N = 40.0            # N: the guard holds (no new push) above this hand force on the leaf / handle (chosen: twice a
                          # door's ~10-20 N opening push; open_lever_door feasibility: 10 N for 0.3 s opens the door)
F_HARD_N = 70.0           # N: ... and backs off above this (chosen; the dev runs that fell pressed 118-313 N)
MARGIN_SOFT_M = 0.025     # m: the guard holds when the stance margin falls below this (chosen: half the rest margin)
MARGIN_HARD_M = 0.012     # m: ... and backs off below this (chosen)


def quat_R(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rot_about(axis, ang: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def coast_travel(w0: float, inertia: float, friction: float, damping: float) -> float:
    """rad a free leaf travels from speed w0 under Coulomb friction `friction` (N m) and damping `damping` (N m s/rad)."""
    w0 = abs(float(w0))
    if w0 <= 0.0:
        return 0.0
    tf, b = max(float(friction), 1e-6), float(damping)
    if b <= 1e-9:
        return inertia * w0 * w0 / (2.0 * tf)
    return (inertia / b) * (w0 - (tf / b) * math.log1p(b * w0 / tf))


def coast_speed(travel: float, inertia: float, friction: float, damping: float, w_hi: float = 20.0) -> float:
    """The let-go speed (rad/s) whose free coast covers `travel` rad (bisection on coast_travel)."""
    if travel <= 0.0:
        return 0.0
    lo, hi = 0.0, w_hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if coast_travel(mid, inertia, friction, damping) < travel:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class HingeLeaf:
    """A hinged object as the policy knows it: constants[objects][name] with a `joint` of type hinge (axis_world,
    pivot_world, range, frictionloss, damping). `update(ctx)` once per tick measures the angle (obs extra <name>_q when
    the task publishes it, else the leaf's pose about the axis relative to the first update) and its speed."""

    def __init__(self, ctx: SkillContext, name: str):
        c = ((ctx.info.get("constants") or {}).get("objects") or {}).get(name) or {}
        j = c.get("joint") or {}
        if j.get("type") != "hinge":
            raise ValueError(f"{name}: constants carry no hinge joint")
        self.name = name
        self.axis = np.asarray(j["axis_world"], float)
        self.axis /= np.linalg.norm(self.axis)
        self.pivot = np.asarray(j["pivot_world"], float)
        self.range = tuple(float(v) for v in j.get("range", (0.0, math.pi)))
        self.friction = float(j.get("frictionloss", 0.0))
        self.damping = float(j.get("damping", 0.0))
        stop = c.get("stop_deg")
        self.th_stop = math.radians(float(stop)) if stop is not None else self.range[1]
        m = c.get("leaf_mass", (c.get("moving") or {}).get("mass", c.get("mass")))
        if c.get("inertia") is not None:
            self.inertia = float(c["inertia"])
        elif m is not None and c.get("width") is not None:
            self.inertia = float(m) * (float(c["width"]) ** 2 + float(c.get("thickness", 0.0)) ** 2) / 3.0
        else:
            self.inertia = None
        self._i = list(ctx.info["object_names"]).index(name)
        self._R0 = None
        self.th = self.w = 0.0
        self._t = None

    def measure(self, ctx: SkillContext) -> float:
        ex = (ctx.obs.get("extra") or {}).get(f"{self.name}_q")
        if ex is not None:
            return float(np.asarray(ex).ravel()[0])
        R = quat_R(ctx.obs["obj_quat"][self._i])
        if self._R0 is None:
            self._R0 = R
        u = np.cross(self.axis, [1.0, 0.0, 0.0] if abs(self.axis[0]) < 0.9 else [0.0, 1.0, 0.0])
        v = R @ self._R0.T @ u
        return float(math.atan2(self.axis @ np.cross(u, v), u @ v))

    def update(self, ctx: SkillContext) -> None:
        if self._t is not None and abs(ctx.t - self._t) < 1e-9:
            return
        th = self.measure(ctx)
        if self._t is not None:
            dt = max(ctx.t - self._t, 1e-6)
            a = 1.0 - math.exp(-dt / W_TAU_S)
            self.w += a * ((th - self.th) / dt - self.w)
        self.th, self._t = th, ctx.t

    def letgo_speed(self, th_target: float | None = None, th: float | None = None) -> float | None:
        """The speed at which a let-go at angle `th` (default: the measured angle) coasts to th_target (default: the stop
        less TH_STOP_BACK_DEG); None when the constants give no inertia."""
        if self.inertia is None:
            return None
        th_t = self.th_stop - math.radians(TH_STOP_BACK_DEG) if th_target is None else float(th_target)
        th0 = self.th if th is None else float(th)
        return coast_speed(th_t - th0, self.inertia, self.friction, self.damping)

    def carry(self, p, R, th_from: float, th_to: float):
        """A pose rigidly attached to the leaf at angle th_from, carried to th_to."""
        Rd = rot_about(self.axis, th_to - th_from)
        return self.pivot + Rd @ (np.asarray(p, float) - self.pivot), Rd @ np.asarray(R, float)


def hand_force(ctx: SkillContext, side: str, parts) -> float:
    """Summed contact force (N) of the side's hand links on any of `parts` this tick (obs contacts)."""
    pre = f"{SIDE_LINK[side]}Hand"
    parts = (parts,) if isinstance(parts, str) else tuple(parts)
    tot = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(pre) and b in parts:
                tot += float(c["force"])
    return tot


def stance_margin(ctx: SkillContext) -> float | None:
    """The stance monitor's margin (m inside the functional base; < 0 outside), or None when not standing."""
    v = (ctx.obs.get("extra") or {}).get("stance_margin")
    if v is None:
        return None
    v = float(np.asarray(v).ravel()[0])
    return v if math.isfinite(v) else None


class ContactGuard:
    """How freely a standing hand may push on the environment this tick. scale = min(force term, margin term):
    the force term is 1 below f_cap, falls linearly to 0 at f_cap and to -1 at f_hard; the margin term likewise between
    margin_soft (1), margin_hard (0) and 0 m (-1); the force term is 1 up to f_cap, 0 (hold) up to f_hard and falls to
    -1 at 2 f_hard. A pushing skill multiplies its advance by max(scale, 0) and backs
    off in proportion to a negative scale. Off for a seated body (no stance channels: the margin term is 1)."""

    def __init__(self, side: str, parts, f_cap: float = F_CAP_N, f_hard: float = F_HARD_N,
                 margin_soft: float = MARGIN_SOFT_M, margin_hard: float = MARGIN_HARD_M):
        self.side, self.parts = side, tuple((parts,) if isinstance(parts, str) else parts)
        self.f_cap, self.f_hard = float(f_cap), float(f_hard)
        self.m_soft, self.m_hard = float(margin_soft), float(margin_hard)
        self.F, self.margin, self.scale, self.n_hold, self.min_margin, self.peak = 0.0, None, 1.0, 0, None, 0.0

    def update(self, ctx: SkillContext) -> float:
        self.F = hand_force(ctx, self.side, self.parts)
        self.peak = max(self.peak, self.F)
        if self.F <= self.f_cap:
            sf = 1.0
        elif self.F <= self.f_hard:
            sf = 0.0                                       # between the cap and the hard limit: hold (no new push)
        else:
            sf = -min(1.0, (self.F - self.f_hard) / max(self.f_hard, 1e-6))
        m = stance_margin(ctx)
        self.margin = m
        if m is None or m >= self.m_soft:
            sm = 1.0
        elif m >= self.m_hard:
            sm = (m - self.m_hard) / max(self.m_soft - self.m_hard, 1e-6)
        else:
            sm = -min(1.0, (self.m_hard - m) / max(self.m_hard, 1e-6))
        if m is not None:
            self.min_margin = m if self.min_margin is None else min(self.min_margin, m)
        self.scale = min(sf, sm)
        self.n_hold += int(self.scale < 1.0)
        return self.scale


def push_lean_m(ctx: SkillContext, force_n: float, hand_z: float, mass: float | None = None) -> float:
    """The forward lean (m, COM shift) that keeps the required centre of pressure in place under a forward hand push
    `force_n` at height `hand_z` above the floor: F h / (m g), h from the ankles; bounded by standing.LEAN_MAX_M."""
    from .standing import ANKLES, LEAN_MAX_M
    kin = ctx.kin
    kin.sync(ctx.obs["mj_qpos"])
    m_ = float(mass) if mass is not None else float(np.sum(kin.m.body_mass))
    za = 0.5 * float(kin.d.xanchor[kin.m.joint(ANKLES[0]).id][2] + kin.d.xanchor[kin.m.joint(ANKLES[1]).id][2])
    return float(min(LEAN_MAX_M, max(0.0, force_n * (hand_z - za) / (m_ * G))))


class LetGoRegulator:
    """The leaf-angle command of a hand that rides a hinged leaf, closed on the measured speed. Each tick
    `step(ctx, dt, scale)` returns the commanded leaf angle for the hand: the command leads the measured angle and
    accelerates toward w_des = the speed that coasts to th_target from the current angle (x (1 + w_margin), ramped in
    over t_acc, at most w_max); `letgo` turns True once the measured speed reaches it (th >= th_min) or the leaf
    reaches th_max (then `short` tells whether it was too slow). `scale` (ContactGuard) gates the lead: 1 free, 0 hold,
    < 0 the command falls back toward the measured angle. Without an inertia in the constants, w_des = w_fixed."""

    def __init__(self, leaf: HingeLeaf, th_target: float | None = None, w_margin: float = W_MARGIN,
                 w_max: float = W_MAX, w_fixed: float = 0.85, t_acc: float = 0.5, th_min: float = math.radians(8.0),
                 th_max: float = math.radians(30.0), lead_max: float = math.radians(4.0), k_w: float = 4.0):
        self.leaf = leaf
        self.th_target = leaf.th_stop - math.radians(TH_STOP_BACK_DEG) if th_target is None else float(th_target)
        self.w_margin, self.w_max, self.w_fixed, self.t_acc = float(w_margin), float(w_max), float(w_fixed), float(t_acc)
        self.th_min, self.th_max, self.lead_max, self.k_w = float(th_min), float(th_max), float(lead_max), float(k_w)
        self.th_cmd = None
        self.t0 = None
        self.letgo = self.short = False
        self.n_ok = 0
        self.w_need = None
        self.info = {}

    def need(self) -> float:
        w = self.leaf.letgo_speed(self.th_target)
        w = self.w_fixed if w is None else (1.0 + self.w_margin) * w
        return float(min(self.w_max, w))

    def step(self, ctx: SkillContext, dt: float, scale: float = 1.0) -> float:
        lf = self.leaf
        lf.update(ctx)
        if self.th_cmd is None:
            self.th_cmd, self.t0 = lf.th, ctx.t
        self.w_need = self.need()
        ramp = M.minjerk(min(1.0, (ctx.t - self.t0) / max(self.t_acc, 1e-3)))
        w_des = self.w_need * max(ramp, 0.15)
        w_cmd = w_des + self.k_w * (w_des - lf.w) * 0.1
        w_cmd = max(0.0, min(self.w_max, w_cmd))
        if scale >= 1.0:
            self.th_cmd += w_cmd * dt
        elif scale > 0.0:
            self.th_cmd += scale * w_cmd * dt
        else:                                           # back off: the command falls toward the measured angle
            self.th_cmd += max(lf.w, 0.0) * dt + scale * 2.0 * max(self.th_cmd - lf.th, 0.0) * dt / 0.1
        self.th_cmd = float(min(max(self.th_cmd, lf.th - self.lead_max), lf.th + self.lead_max))
        ok = lf.th >= self.th_min and lf.w >= self.w_need
        self.n_ok = self.n_ok + 1 if ok else 0
        if not self.letgo and (self.n_ok >= 2 or lf.th >= self.th_max):
            self.letgo = True
            self.short = self.n_ok < 2
            self.info = {"th_deg": round(math.degrees(lf.th), 1), "w": round(lf.w, 3), "w_need": round(self.w_need, 3),
                         "short": self.short}
        return self.th_cmd


class _FnTrack:
    def __init__(self, fn):
        self.fn = fn

    def at(self, t):
        return self.fn(t)


class HingePushLetGo(Skill):
    """Ride a hinged leaf with a hand already on it (a pressed lever, a handle or the palm on the leaf) and let go at the
    measured speed that coasts the leaf to th_target (LetGoRegulator), the push gated by a ContactGuard. The wrist
    goal is the commanded wrist at start carried rigidly about the hinge by the regulator's command (the ArmDriver
    tracks it). Let-go: over t_letgo the hand blends to `open_q` (a {actuator: value} posture, or None = keep), the
    wrist keeps moving with the leaf at the measured speed and backs off `back_off` m (up and away from the leaf's push
    face); DONE after t_letgo + 0.15 s. Marks 'push' and 'letgo' (angle, speed, needed speed, peak force, min margin)."""
    name = "hinge_push"

    def __init__(self, side: str, leaf: str, parts=None, open_q: dict | None = None, hold_q: dict | None = None,
                 th_target: float | None = None, guard: bool = True, t_letgo: float = 0.25, back_off: float = 0.06,
                 grip_effort: float | None = None, timeout_s: float = 6.0, relieve: float | None = None,
                 relieve_v: float = 0.10, stall_s: float | None = None, stall_deg: float = 0.5, **reg_kw):
        # opt-ins (a latched door, the guard holding ~40 N for 2 s, then a palm-to-fingertips contact switch
        # spiked 109-129 N and the stance was lost 0.4 s later while the force stayed ~33 N: backing the command off
        # to the measured angle cannot drop the press the hand started with). None = off, the old behaviour:
        # - relieve (m): while the guard's scale is negative, the wrist goal also moves up to `relieve` m off the push
        #   face (toward the person), in proportion to -scale, at <= relieve_v m/s; it returns when the scale is >= 0;
        # - stall_s (s): a leaf that has turned less than stall_deg since the push began after stall_s s is latched
        #   or blocked: let go (event 'stall', then the normal let-go).
        self.relieve, self.relieve_v = relieve, float(relieve_v)
        self.stall_s, self.stall_deg = stall_s, float(stall_deg)
        self.side, self.leaf_name = side, leaf
        self.parts = tuple(parts) if parts else (leaf,)
        self.open_q, self.hold_q = open_q, hold_q
        self.th_target, self.use_guard, self.reg_kw = th_target, bool(guard), reg_kw
        self.t_letgo, self.back_off, self.grip_effort = float(t_letgo), float(back_off), grip_effort
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s

    def start(self, ctx: SkillContext) -> None:
        from .reach import ArmDriver
        self.leaf = HingeLeaf(ctx, self.leaf_name)
        self.leaf.update(ctx)
        self.reg = LetGoRegulator(self.leaf, self.th_target, **self.reg_kw)
        self.guard = ContactGuard(self.side, self.parts) if self.use_guard else None
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.to_wrist(ctx, rebase=True)
        self.W0 = drv.commanded_wrist(ctx)
        self.th0 = self.leaf.th
        self.th_cmd, self.letgo_t, self.d_back = self.th0, None, 0.0
        self.d_relief, self.t_push0, self.stalled = 0.0, ctx.t, False
        c = ((ctx.info.get("constants") or {}).get("objects") or {}).get(self.leaf_name) or {}
        n = c.get("push_face_normal_world")
        self.away = -np.asarray(n, float) if n is not None else None   # push-face normal points at the person
        drv.track = _FnTrack(self.wrist_goal)
        drv.homing = False
        ctx.mark(skill=self.name, event="push", th=round(math.degrees(self.th0), 1), w_need=round(self.reg.need(), 3))

    def wrist_goal(self, t):
        p, R = self.leaf.carry(self.W0[0], self.W0[1], self.th0, self.th_cmd)
        if getattr(self, "d_relief", 0.0) and self.away is not None:
            p = p + self.d_relief * (rot_about(self.leaf.axis, self.th_cmd) @ (-self.away))
        if self.d_back:
            back = np.array([0.0, 0.0, 1.0])
            if self.away is not None:
                nb = rot_about(self.leaf.axis, self.th_cmd) @ (-self.away)   # toward the person, carried with the leaf
                back = back + 0.6 * nb
            p = p + self.d_back * back / np.linalg.norm(back)
        return p, R

    def step(self, ctx: SkillContext) -> Status:
        from .reach import ArmDriver, write
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        dt = ctx.dt
        scale = self.guard.update(ctx) if self.guard is not None else 1.0
        if self.letgo_t is None:
            self.th_cmd = self.reg.step(ctx, dt, scale)
            if self.relieve is not None:
                tgt = float(self.relieve) * max(0.0, -scale)
                self.d_relief += float(np.clip(tgt - self.d_relief, -self.relieve_v * dt, self.relieve_v * dt))
            if (self.stall_s is not None and not self.reg.letgo and ctx.t - self.t_push0 >= self.stall_s
                    and abs(self.leaf.th - self.th0) < math.radians(self.stall_deg)):
                self.reg.letgo, self.stalled = True, True
                self.reg.info = {"th_deg": round(math.degrees(self.leaf.th), 1), "w": round(self.leaf.w, 3),
                                 "stall": True}
                ctx.mark(skill=self.name, event="stall", th=round(math.degrees(self.leaf.th), 1),
                         t=round(ctx.t - self.t_push0, 2))
            if self.hold_q:
                write(ctx, self.hold_q)
            if self.grip_effort is not None:
                for f in ("thumb", "index", "middle", "ring", "little"):
                    ctx.cmd.effort(f"{self.side}_{f}", self.grip_effort)
            if self.reg.letgo:
                self.letgo_t = ctx.t
                self.th_cmd = min(self.th_cmd, self.leaf.th)     # drop the lead: no push after the decision
                ctx.mark(skill=self.name, event="letgo", **self.reg.info,
                         peak_N=round(self.guard.peak, 1) if self.guard else None,
                         min_margin_mm=(round(1e3 * self.guard.min_margin, 1)
                                        if self.guard and self.guard.min_margin is not None else None))
        else:
            self.leaf.update(ctx)
            u = ctx.t - self.letgo_t
            v = M.minjerk(min(1.0, u / max(self.t_letgo, 1e-3)))
            self.th_cmd = min(self.th_cmd + max(self.leaf.w, 0.0) * dt * (1.0 - v), self.leaf.th)
            self.d_back = self.back_off * v
            if self.open_q and self.hold_q:
                write(ctx, {k: self.hold_q.get(k, self.open_q[k]) + v * (self.open_q[k] - self.hold_q.get(k, self.open_q[k]))
                            for k in self.open_q})
            elif self.open_q:
                write(ctx, self.open_q)
            if u >= self.t_letgo + 0.15:
                ctx.mark(skill=self.name, event="released", th=round(math.degrees(self.leaf.th), 1),
                         w=round(self.leaf.w, 3))
                drv.update(ctx)
                return Status.DONE
        drv.update(ctx)
        return Status.RUNNING


class LeafSettle(Skill):
    """Watch a hinged leaf until it is at rest: DONE once |speed| <= w_rest for t_rest (a person waits to see the door
    stop before turning away; a policy that ends while the leaf still coasts ends the episode with it moving). No
    actuators are claimed. FAILED after timeout_s."""
    name = "leaf_settle"
    claims = ()

    def __init__(self, leaf: str, w_rest: float = math.radians(2.0), t_rest: float = 0.6, timeout_s: float = 8.0):
        self.leaf_name, self.w_rest, self.t_rest, self.timeout_s = leaf, float(w_rest), float(t_rest), timeout_s

    def start(self, ctx: SkillContext) -> None:
        self.leaf = HingeLeaf(ctx, self.leaf_name)
        self.leaf.update(ctx)
        self.t_still = None

    def step(self, ctx: SkillContext) -> Status:
        self.leaf.update(ctx)
        if abs(self.leaf.w) <= self.w_rest:
            self.t_still = ctx.t if self.t_still is None else self.t_still
            if ctx.t - self.t_still >= self.t_rest:
                ctx.mark(skill=self.name, event="at_rest", th=round(math.degrees(self.leaf.th), 1))
                return Status.DONE
        else:
            self.t_still = None
        return Status.RUNNING


class GuardedProgress:
    """Guard for an approach: the progress u (0..1) of a timed movement (a minimum-jerk joint path, a Cartesian approach)
    advanced by dt / T x the ContactGuard scale (1 free, 0 hold) and run back by |scale| dt / back_T when the scale is
    negative (the hand retreats along its own path). The dev runs of open_lever_door that lost the stance did so in
    the approach (fingers on the door face at 118-313 N), not in the push: a timed path keeps driving into whatever it
    meets, this one stops at the guard's force cap or stance margin."""

    def __init__(self, T: float, back_T: float | None = None):
        self.T = max(float(T), 1e-3)
        self.back_T = max(float(back_T) if back_T is not None else 0.5 * self.T, 1e-3)
        self.u, self.n_hold, self.n_back = 0.0, 0, 0

    def step(self, dt: float, scale: float = 1.0) -> float:
        if scale > 0.0:
            self.u += min(scale, 1.0) * dt / self.T
        elif scale < 0.0:
            self.u += max(scale, -1.0) * dt / self.back_T
            self.n_back += 1
        if scale < 1.0:
            self.n_hold += 1
        self.u = min(1.0, max(0.0, self.u))
        return self.u


D_SLOW_M = 0.05           # m: approach_scale starts slowing a timed approach this far from the named parts (chosen)
D_MIN_M = 0.01            # m: ... and reaches its floor s_min at this distance (chosen: about one tick of travel at
                          # the min-jerk peak speed of a 0.5 m, 1.1 s reach, ~0.85 m/s x 1/60 s = 14 mm)
S_MIN = 0.2               # chosen: the floor of the scale (a person's hand slows to ~0.1-0.2 m/s just before a touch)


def hand_distance(ctx: SkillContext, side: str, parts, dmax: float = 0.2) -> float:
    """Smallest distance (m) between the side's hand collision geoms and the collision geoms of `parts` (objects /
    fixtures by name, their body subtrees), exact (mj_geomDistance) on the private model synced to obs. dmax when
    nothing is closer; 0 when touching or penetrating. Private model only (no simulator state)."""
    kin = ctx.kin
    m = kin.m
    parts = (parts,) if isinstance(parts, str) else tuple(parts)
    cache = kin.__dict__.setdefault("_hx9_hand_dist_cache", {})
    key = (side, parts)
    if key not in cache:
        pre = f"{SIDE_LINK[side]}Hand"
        hand = [g for g in range(m.ngeom) if (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) != 0
                and (m.body(int(m.geom_bodyid[g])).name or "").startswith(pre)]
        obj = []
        for nm in parts:
            ent = ((((ctx.info.get("constants") or {}).get("objects")) or {}).get(nm) or {}).get("entity") or nm
            try:
                b0 = int(m.body(ent).id)
            except (KeyError, TypeError):
                continue
            sub = {b0}
            for bb in range(b0 + 1, m.nbody):
                if int(m.body_parentid[bb]) in sub:
                    sub.add(bb)
            obj += [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub
                    and (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) != 0]
        cache[key] = (tuple(hand), tuple(sorted(set(obj))))
    hand, obj = cache[key]
    if not hand or not obj:
        return float(dmax)
    kin.sync(ctx.obs["mj_qpos"])
    ft = np.zeros(6)
    best = float(dmax)
    for g in hand:
        for o in obj:
            best = min(best, float(kin.mj.mj_geomDistance(m, kin.d, g, o, best, ft)))
            if best <= 0.0:
                return 0.0
    return best


def approach_scale(ctx: SkillContext, side: str, parts, d_slow: float = D_SLOW_M, d_min: float = D_MIN_M,
                   s_min: float = S_MIN) -> float:
    """A scale in [s_min, 1] for a timed approach's progress from the hand's distance to `parts`
    (hand_distance): 1 beyond d_slow, falling linearly to s_min at d_min and below. Multiply GuardedProgress's
    scale by it while the guard's scale is positive: the hand arrives slowly, so the impact that lands before
    ContactGuard can react is smaller (a stress test: 83-157 N with the guard alone)."""
    d = hand_distance(ctx, side, parts, dmax=max(d_slow, 0.05) + 0.01)
    if d >= d_slow:
        return 1.0
    return float(s_min + (1.0 - s_min) * max(0.0, d - d_min) / max(d_slow - d_min, 1e-6))
