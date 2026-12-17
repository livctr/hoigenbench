"""Motion generation: smooth tracks and overlap blending, for the velocity feed-forward servo (API.md 4.5).

    tr = PoseTrack(p0, R0)                              # a wrist pose over time
    t_end = tr.add(t0, T=1.2, p=p1, R=R1, label="reach")          # min-jerk segment, slerp for rotation
    tr.add(t_end - 0.3, T=0.6, p=p2, label="in")        # starting before the previous ends = coarticulation
    p, R = tr.at(t); v = tr.speed(t); tr.vel(t) (m/s, analytic); tr.omega(t) (rad/s)
    tr.shift_goal(dp, from_t=t, T=0.3)                  # a blended correction of the remaining path (no stop)

    jt = JointTrack(q0)                                 # actuator-space targets (dict name -> value)
    jt.add(t0, T, q_goal, label="preshape")
    q = jt.at(t)

    bl = Blender()                                      # hand-over between skills on the same actuators
    bl.fade(names, t0, T)                               # the new owner's targets fade in with a min-jerk weight

Profiles: `minjerk(u)` and the asymmetric reach profile `bell(u, tpv=0.38)` (peak speed at 38 % of the movement,
longer deceleration, as human reach-to-grasp; hoigenbench/agents/reference/motion.py transport_profile). Overlapping
segments are summed as displacements (each segment contributes its own min-jerk displacement from its start pose),
so a correction added mid-flight blends in without a stop (cup_of_water.PoseTrack is the reference implementation;
this module generalises it to any number of overlapping segments and to joint space).

Continuity: every profile has zero velocity and zero acceleration at both ends (min-jerk: 10u^3 - 15u^4 + 6u^5; bell:
the regularised incomplete beta I_u(a, b) with a = 3, b = 1 + (a - 1)(1 - tpv) / tpv >= 3, so speed ~ u^2 at the
start and ~ (1 - u)^(b - 1) at the end), so a sum of segments is C2 in position whatever their overlap: no velocity
or acceleration jump at any segment start or end (tests/test_skills_motion.py checks this at 1 kHz). Rotations
compose as R(t) = prod_k exp(s_k(t) w_k) R0 (later segments on the left); with non-parallel rotation vectors the
angular velocity is continuous too (each factor is C2 in t).

Robust to tracking lag: a track is a pure function of time (no internal state advanced per tick), so a skill can
sample it at any t, re-time it (`shift`), cancel what has not started (`cancel_after`), or correct the rest of the
path from a measured error (`shift_goal`) without a discontinuity in the commanded targets. The body v3 servo adds
a feed-forward from the commanded targets' own velocity, which these C2 tracks give it cleanly.

Timing defaults (descriptive, from the reference controller): reach T = 0.7 + 2.4 x distance (s), close 0.3-0.5 s,
lift 0.6-0.8 s, place 0.8-1.2 s with the arm at stiffness 0.5-0.7, strokes 0.5-0.7 s each.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np


def minjerk(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def minjerk_vel(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return 30 * u * u * (1 - u) ** 2


def minjerk_acc(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return 60 * u * (1 - u) * (1 - 2 * u)


@lru_cache(maxsize=64)
def _bell_params(tpv: float, a: float) -> tuple[float, float]:
    from scipy.special import beta as B
    b = 1.0 + (a - 1.0) * (1.0 - tpv) / tpv
    return b, float(B(a, b))


def bell(u: float, tpv: float = 0.38, a: float = 3.0) -> float:
    """Asymmetric transport profile, position 0 -> 1, peak speed at u = tpv: the regularised incomplete beta
    I_u(a, b) with b = 1 + (a - 1)(1 - tpv) / tpv (speed ~ u^(a-1) (1-u)^(b-1)). Human reach-to-grasp peaks at 34-45 %
    of the movement with a longer deceleration (reference motion.transport_profile; Murphy 2006: 34 %); tpv = 0.5 with
    a = 3 is close to minimum jerk."""
    from scipy.special import betainc
    u = min(max(float(u), 0.0), 1.0)
    b, _ = _bell_params(float(tpv), float(a))
    return float(betainc(a, b, u))


def bell_vel(u: float, tpv: float = 0.38, a: float = 3.0) -> float:
    """d bell / du."""
    u = min(max(float(u), 0.0), 1.0)
    b, Bab = _bell_params(float(tpv), float(a))
    return float(u ** (a - 1.0) * (1.0 - u) ** (b - 1.0) / Bab)


def profile_fns(profile: str):
    """(position, velocity) functions of u for a profile name: "minjerk", "bell" (tpv 0.38) or "bell:<tpv>"."""
    if profile in ("minjerk", "", None):
        return minjerk, minjerk_vel
    if profile.startswith("bell"):
        tpv = float(profile.split(":")[1]) if ":" in profile else 0.38
        return (lambda u: bell(u, tpv)), (lambda u: bell_vel(u, tpv))
    if profile == "linear":
        return (lambda u: min(max(u, 0.0), 1.0)), (lambda u: 1.0 if 0.0 <= u <= 1.0 else 0.0)
    raise ValueError(f"unknown profile {profile!r}")


def reach_duration(distance_m: float) -> float:
    return 0.7 + 2.4 * float(distance_m)


def mga_width(size: float) -> float:
    """Maximum grip aperture (m) for an object `size` m wide: 0.75 size + 35 mm (reference motion.mga_width; Smeets &
    Brenner 1999 as cited there)."""
    return 0.75 * float(size) + 0.035


def mga_timing(dist: float) -> float:
    """Fraction of the reach at which the aperture peaks: 66 / 70 / 73 % for 20 / 30 / 40 cm (reference motion)."""
    return float(np.clip(0.66 + 0.35 * (float(dist) - 0.20), 0.60, 0.76))


def _rotvec(R: np.ndarray) -> np.ndarray:
    from .kin import rotvec
    return rotvec(R)


def _exp(w) -> np.ndarray:
    from .kin import expmap
    return expmap(w)


@dataclass
class Segment:
    t0: float
    T: float
    dp: np.ndarray | None
    dR: np.ndarray | None                      # rotation vector applied on top of the pose at t0 (slerp)
    label: str = ""
    profile: str = "minjerk"
    warp: object = None                        # Warp: a shared time map (PoseTrack.retime), None = real time

    @property
    def t1(self) -> float:
        return self.t0 + self.T

    def s(self, t: float) -> float:
        if self.warp is not None:
            t = self.warp(t)
        return profile_fns(self.profile)[0]((t - self.t0) / self.T)

    def sdot(self, t: float) -> float:
        k = 1.0
        if self.warp is not None:
            t, k = self.warp(t), self.warp.rate(t)
        u = (t - self.t0) / self.T
        if u <= 0.0 or u >= 1.0:
            return 0.0
        return k * profile_fns(self.profile)[1](u) / self.T


class Warp:
    """A monotonic time map tau(t) on [t0, t1] (identity outside), sampled densely and interpolated: the segments that
    share it are evaluated at tau(t), so their summed path is unchanged and only its timing is re-shaped."""

    def __init__(self, t: np.ndarray, tau: np.ndarray):
        self.t, self.tau = np.asarray(t, float), np.asarray(tau, float)
        self.t0, self.t1 = float(self.t[0]), float(self.t[-1])
        self.dtau = np.gradient(self.tau, self.t)

    def __call__(self, t: float) -> float:
        if t <= self.t0 or t >= self.t1:
            return float(t)
        return float(np.interp(t, self.t, self.tau))

    def rate(self, t: float) -> float:
        if t <= self.t0 or t >= self.t1:
            return 1.0
        return float(np.interp(t, self.t, self.dtau))


@dataclass
class PoseTrack:
    p0: np.ndarray
    R0: np.ndarray
    segments: list[Segment] = field(default_factory=list)

    def __post_init__(self):
        self.p0 = np.array(self.p0, float)
        self.R0 = np.array(self.R0, float) if self.R0 is not None else np.eye(3)
        self._p_end = self.p0.copy()
        self._R_end = self.R0.copy()
        for s in self.segments:                       # segments given at construction
            if s.dp is not None:
                self._p_end = self._p_end + s.dp
            if s.dR is not None:
                self._R_end = _exp(s.dR) @ self._R_end

    def add(self, t0: float, T: float, p=None, R=None, label: str = "", profile: str = "minjerk") -> float:
        """Append a segment that moves the END pose of the track (the pose all earlier segments reach) to p / R.
        Returns the segment's end time."""
        T = max(float(T), 1e-3)
        dp = None if p is None else np.asarray(p, float) - self._p_end
        dR = None if R is None else _rotvec(np.asarray(R, float) @ self._R_end.T)
        self.segments.append(Segment(float(t0), T, dp, dR, label, profile))
        if dp is not None:
            self._p_end = self._p_end + dp
        if dR is not None:
            self._R_end = _exp(dR) @ self._R_end
        return float(t0) + T

    def add_delta(self, t0: float, T: float, dp=None, dR=None, label: str = "", profile: str = "minjerk") -> float:
        """Append a relative segment: the end pose moves by dp (m) and rotates by dR (rotation vector, world frame)."""
        T = max(float(T), 1e-3)
        dp = None if dp is None else np.asarray(dp, float)
        dR = None if dR is None else np.asarray(dR, float)
        self.segments.append(Segment(float(t0), T, dp, dR, label, profile))
        if dp is not None:
            self._p_end = self._p_end + dp
        if dR is not None:
            self._R_end = _exp(dR) @ self._R_end
        return float(t0) + T

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.p0.copy(), self.R0.copy()
        for sg in self.segments:
            if t <= sg.t0 and (sg.warp is None or t <= sg.warp.t0):
                continue
            s = sg.s(t)
            if sg.dp is not None:
                p += s * sg.dp
            if sg.dR is not None:
                R = _exp(s * sg.dR) @ R
        return p, R

    def vel(self, t: float) -> np.ndarray:
        """Linear velocity (m/s), analytic."""
        v = np.zeros(3)
        for sg in self.segments:
            if sg.dp is not None and (sg.t0 < t < sg.t1 or sg.warp is not None):
                v += sg.sdot(t) * sg.dp
        return v

    def speed(self, t: float, dt: float = 1 / 60) -> float:
        """Linear speed (m/s) at t (analytic; `dt` is kept for the stub's signature)."""
        return float(np.linalg.norm(self.vel(t)))

    def omega(self, t: float, dt: float = 1e-3) -> np.ndarray:
        """Angular velocity (rad/s, world frame), by a central difference of at()."""
        R1, R2 = self.at(t - dt)[1], self.at(t + dt)[1]
        return _rotvec(R2 @ R1.T) / (2 * dt)

    def retime(self, t0: float, t1: float, profile: str = "minjerk", rho: float = 0.10, n: int = 600) -> float:
        """Re-time the segments lying inside [t0, t1] (the submovements of one reach) so that their summed path is
        travelled with ONE speed profile: the path length s (position plus rho m per rad of rotation) follows
        profile((t - t0) / (t1 - t0)) x the total length. The geometry is unchanged (the same via points, the same
        straight final approach); only the timing is: one bell instead of one bell per submovement. Segments added
        later (corrections, the next skill) run in real time. Returns the total length (m-equivalent)."""
        segs = [sg for sg in self.segments if sg.t0 >= t0 - 1e-9 and sg.t1 <= t1 + 1e-9 and sg.warp is None]
        if not segs or t1 <= t0:
            return 0.0
        ts = np.linspace(t0, t1, n)
        P, Rs = [], []
        for t in ts:
            p, R = self.at(t)
            P.append(p)
            Rs.append(R)
        P = np.asarray(P)
        ds = np.linalg.norm(np.diff(P, axis=0), axis=1)
        dth = np.array([np.linalg.norm(_rotvec(Rs[i + 1] @ Rs[i].T)) for i in range(n - 1)])
        ds = np.sqrt(ds ** 2 + (rho * dth) ** 2) + 1e-9 * (t1 - t0) / n       # strictly increasing
        L = np.concatenate([[0.0], np.cumsum(ds)])
        f = profile_fns(profile)[0]
        u = (ts - t0) / (t1 - t0)
        target = L[-1] * np.array([f(x) for x in u])
        tau = np.interp(target, L, ts)
        w = Warp(ts, tau)
        for sg in segs:
            sg.warp = w
        return float(L[-1])

    def active(self, t: float) -> list[Segment]:
        return [s for s in self.segments if s.t0 <= t < s.t1]

    def moving(self, t: float) -> bool:
        return bool(self.active(t))

    @property
    def p_end(self) -> np.ndarray:
        return self._p_end.copy()

    @property
    def R_end(self) -> np.ndarray:
        return self._R_end.copy()

    @property
    def t_end(self) -> float:
        return max((s.t1 for s in self.segments), default=0.0)

    def shift_goal(self, dp: np.ndarray, from_t: float, T: float, dR: np.ndarray | None = None) -> None:
        """Blended correction: move the remaining path by dp over T (no stop-and-correct). The correction is one more
        overlapping segment (a pure displacement, min-jerk over [from_t, from_t + T]), so it superimposes on whatever
        is still running: position, velocity and acceleration stay continuous, and the end pose moves by dp (and
        rotates by dR, a world rotation vector, if given). Call it every few ticks with the newly measured error and a
        T of 0.2-0.4 s for a smooth closed loop."""
        dp = np.asarray(dp, float)
        if float(np.linalg.norm(dp)) < 1e-9 and (dR is None or float(np.linalg.norm(dR)) < 1e-9):
            return
        self.add_delta(from_t, T, dp=dp, dR=dR, label="shift")

    def shift(self, dt: float, after: float = -np.inf) -> None:
        """Re-time: segments starting at or after `after` start dt later (e.g. a wait for contact)."""
        for s in self.segments:
            if s.t0 >= after:
                s.t0 += dt

    def cancel_after(self, t: float) -> int:
        """Drop the segments that start after t (not yet begun: no discontinuity); returns how many were dropped."""
        keep = [s for s in self.segments if s.t0 <= t]
        n = len(self.segments) - len(keep)
        if n:
            self.segments = keep
            self._p_end, self._R_end = self.p0.copy(), self.R0.copy()
            for s in keep:
                if s.dp is not None:
                    self._p_end = self._p_end + s.dp
                if s.dR is not None:
                    self._R_end = _exp(s.dR) @ self._R_end
        return n

    def rebase(self, t: float) -> None:
        """Fold the leading segments that have finished by t into p0 / R0 (keeps long-lived tracks short; the sampled
        poses do not change: rotations compose in list order, so only a finished prefix of the list is folded)."""
        k = 0
        while k < len(self.segments) and self.segments[k].t1 <= t and (self.segments[k].warp is None or t >= self.segments[k].warp.t1):
            sg = self.segments[k]
            if sg.dp is not None:
                self.p0 = self.p0 + sg.dp
            if sg.dR is not None:
                self.R0 = _exp(sg.dR) @ self.R0
            k += 1
        self.segments = self.segments[k:]


@dataclass
class JointTrack:
    q0: dict[str, float]
    segments: list[tuple[float, float, dict[str, float], str]] = field(default_factory=list)

    def __post_init__(self):
        self.q0 = {k: float(v) for k, v in self.q0.items()}
        self._end = dict(self.q0)
        self._profile: list[str] = ["minjerk"] * len(self.segments)
        for _, _, dq, _ in self.segments:
            for k, v in dq.items():
                self._end[k] = self._end.get(k, 0.0) + v

    def add(self, t0: float, T: float, q: dict[str, float], label: str = "", profile: str = "minjerk") -> float:
        """Move the END values of the listed actuators to q over [t0, t0 + T] (summed min-jerk displacements, as
        PoseTrack: overlaps coarticulate). A name not in q0 starts at its first goal (no motion)."""
        T = max(float(T), 1e-3)
        dq = {}
        for k, v in q.items():
            if k not in self._end:
                self.q0[k] = float(v)
                self._end[k] = float(v)
            dq[k] = float(v) - self._end[k]
            self._end[k] = float(v)
        self.segments.append((float(t0), T, dq, label))
        self._profile.append(profile)
        return float(t0) + T

    def at(self, t: float) -> dict[str, float]:
        q = dict(self.q0)
        for (t0, T, dq, _), prof in zip(self.segments, self._profile):
            if t <= t0:
                continue
            s = profile_fns(prof)[0]((t - t0) / T)
            for k, v in dq.items():
                q[k] += s * v
        return q

    def vel(self, t: float) -> dict[str, float]:
        v = {k: 0.0 for k in self.q0}
        for (t0, T, dq, _), prof in zip(self.segments, self._profile):
            u = (t - t0) / T
            if 0.0 < u < 1.0:
                sd = profile_fns(prof)[1](u) / T
                for k, x in dq.items():
                    v[k] += sd * x
        return v

    @property
    def q_end(self) -> dict[str, float]:
        return dict(self._end)

    @property
    def t_end(self) -> float:
        return max((t0 + T for t0, T, _, _ in self.segments), default=0.0)


class Blender:
    """Per-actuator cross-fade weights between an outgoing and an incoming owner."""

    def __init__(self):
        self.fades: dict[str, tuple[float, float]] = {}

    def fade(self, names, t0: float, T: float) -> None:
        for n in names:
            self.fades[n] = (t0, T)

    def weight(self, name: str, t: float) -> float:
        f = self.fades.get(name)
        if f is None:
            return 1.0
        t0, T = f
        return minjerk((t - t0) / T) if T > 0 else 1.0

    def mix(self, name: str, old: float, new: float, t: float) -> float:
        w = self.weight(name, t)
        return (1 - w) * old + w * new
