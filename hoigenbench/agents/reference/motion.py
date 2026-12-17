"""Motion primitives with coarticulation (synergies) for the reference controllers, on top of grasps.py.

Humans do not reach, then shape the hand, then grasp: the arm transport, the wrist rotation and the hand's preshape
run together (Jeannerod 1984; Paulignan et al. 1991). The wrist follows one bell-shaped (minimum-jerk) speed profile;
the grip aperture opens during the transport to a peak of about object size + 2-3 cm at ~60-70 % of the movement
time, then closes during the deceleration, so the hand meets the object as the transport ends. This module builds
such movements as ONE time-parameterized trajectory over the arm and hand (and optional trunk) actuators, and lets
successive segments overlap (coarticulation: a release blending into the next transport, a lean under the reach).

    from hoigenbench.agents.reference import motion as M, grasps as G

    syn = M.HandSynergy.from_grasp(1, "R", 0.0335, **G.VARIANTS["cup"]["shape"])
    ap = G.approach(1, "R", cup_axis, cup_base, 0.0335, region=(0.046, az), **place_kw)
    plan = M.plan_reach_to_grasp(pol, "R", ap, syn, size=0.067)          # one movement, arm + wrist + hand
    ok = yield from M.play(pol, plan, until=grasped)                       # inside a ScriptedPolicy-style script

API
* minjerk(u), minjerk_vel(u), window(u, a, b): the min-jerk position profile (0 -> 1), its derivative, and a min-jerk
  ramp that runs over [a, b] of u.
* HandSynergy(side, shape_fn): one scalar "aperture" a -> hand actuator targets. a = -1: open hand (the preshape with
  the long fingers mostly extended), 0: the grasp's preshape, 1: the contact shape, > 1: squeeze (shape_fn(1, s)).
  from_grasp(gtype, side, radius, **shape_kw) wraps grasps.shape; tabulated, so sampling is cheap. aperture_m(kin, a):
  thumb-tip / index-tip distance (the model's {S}HandThumbEnd / IndexEnd sites); a_for_width(kin, w).
* plan_reach_to_grasp(pol, side, ap, synergy, ...) -> ReachPlan: the wrist path is one cubic Bezier from the
  commanded wrist pose to ap.pos whose last tangent is the approach direction (so the hand arrives along the palm
  normal, no stop at a standoff), or a C1 spline through `vias`; arc-length parameterized and timed by ONE asymmetric
  bell (transport_profile: peak speed at tpv = 38 % of T, longer deceleration, as human reach-to-grasp); the
  orientation is slerped to ap.R from onset (done by u_rot of the path, optionally through R_mid at r_mid_at);
  clear_boxes keep the wrist AND fingertips above z_min in xy boxes (e.g. the table's front edge out of the lap; the
  lift is raised until they clear); the goal IK is exact (restarts, ~0.02 mm) and the extra goals (trunk lean) are
  applied in the planning IK. synergy=None: a plain transport (hand unchanged).
  Hand schedule: start posture -> synergy(a_peak) by u_peak (a_peak from size: MGA = 0.75 size + 35 mm, measured on
  the model as the thumb-index tip distance; u_peak = mga_timing(distance) = 66-73 %), -> a_pre as the measured
  wrist-goal distance falls from closure_dist to arrive_dist (closure triggered by distance, not time), then the
  final closure -> a_close over close_T, started on arrival, or EARLIER (coarticulated with the deceleration) at
  close_dist from the goal or when the time to contact (distance / speed) drops below close_tau.
* play(pol, plan, until=None, goal_fn=None, contact=None, ...): generator; plays the plan at the policy's control
  rate. Blended corrections, no stop-and-correct: goal_fn() (e.g. the object's current pose -> wrist goal) shifts the
  remaining path progressively; a homing term integrates the measured wrist error (goal - actual) into an offset
  once the hand is slow (actual speed < 5 cm/s, u >= u_home), converted to joint space with a damped Jacobian step;
  contact() (e.g. "palm seated", > 5 N) stops the homing integration and counts as arrival.
* Timeline: coarticulation. add(track, overlap=dt) starts a track dt before the previous one ends; where two tracks
  drive the same actuator the later one fades in over the overlap (min-jerk weight). MoveTrack(goal, T) is a min-jerk
  move that starts from whatever the timeline commands at its start time (so a release can overlap a transport).
  play_timeline(pol, tl, until=None).
* demo: `python -m hoigenbench.agents.reference.motion demo OUT --side L|R [--set key=json]` (no water, assist):
  one reach-to-grasp from the start pose (or from --set start_pose=[x,y,z]); prints the plan info, the events and
  the reach metrics (motion_demo.json). DEMO_DEFAULTS lists the keys.
* Metrics, exactly as the rubric computes them (tasks/drink_water/rubric.py M6 / M7): path_ratio(p),
  ldlj(p, hz, lo, hi) (8 Hz zero-phase low-pass, velocity-based LDLJ, Balasubramanian 2015), onset(p, hz, ...),
  reach_metrics(p, hz, lo, hi), log_reach(run_dir, side, t_end, t_start=0) from a run's log.npz,
  rubric_reaches(run_dir) from its score.json.

Units: m, rad, s. Hand frame ({S}Hand body): palm normal -z, thumb -y; fingers -x (right) / +x (left).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from hoigenbench.agents.reference import grasps as G

ARM = ("clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron",
       "wrist_flex", "wrist_dev")
ARM_NC = ARM[2:]                                   # without the clavicle (the integration convention for the reaches)
SIDE = {"L": "Left", "R": "Right"}
LONG = ("index", "middle", "ring", "little")
GRIPS = ("R_thumb", "R_index", "R_middle", "R_ring", "R_little", "L_thumb", "L_index", "L_middle", "L_ring", "L_little")
STIFF = ("trunk", "R_arm", "L_arm", "R_hand", "L_hand", "legs")
CURL_FREE = G.CURL_FREE                            # curl tendon per unit pip in free motion (dip = 2/3 pip)

# rubric constants (tasks/drink_water/rubric.py): M6 full credit <= 1.6, M7 smoothness passes at LDLJ >= -9
ONSET_V, ONSET_SUSTAIN_S, LDLJ_CUTOFF_HZ, LDLJ_MIN, RHO_FULL = 0.05, 0.1, 8.0, -9.0, 1.6


# ---- profiles ----------------------------------------------------------------------------------------------------
def minjerk(u: float) -> float:
    u = min(max(float(u), 0.0), 1.0)
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def minjerk_vel(u: float) -> float:
    """d minjerk / du (peak 1.875 at u = 0.5)."""
    u = min(max(float(u), 0.0), 1.0)
    return 30.0 * u * u * (1.0 - u) ** 2


def window(u: float, a: float, b: float) -> float:
    """A min-jerk ramp 0 -> 1 over u in [a, b]."""
    if b <= a:
        return float(u >= a)
    return minjerk((u - a) / (b - a))


# ---- kinematics on the planning model (drink_water_scripted.Kin) ------------------------------------------------
def _is_long_flexor(name: str) -> bool:
    return any(f"_{f}_" in name for f in LONG) and (name.endswith("_mcp_flex") or name.endswith("_curl"))


def set_targets_on_kin(kin, targets: dict) -> None:
    """Write actuator targets into the planning model's qpos (joint actuators directly; a `*_curl` tendon target as
    pip = curl / CURL_FREE, dip = 2/3 pip, the free-motion split), then forward kinematics."""
    m, d = kin.m, kin.d
    for n, v in targets.items():
        i = kin.idx.get(n)
        if i is not None and kin.qadr[i] >= 0:
            d.qpos[kin.qadr[i]] = v
        elif n.endswith("_curl"):
            pip = float(v) / CURL_FREE
            base = n[:-len("_curl")]
            for j, val in ((f"{base}_pip_flex", pip), (f"{base}_dip_flex", 2.0 * pip / 3.0)):
                try:
                    jid = m.joint(j).id
                except KeyError:
                    continue
                d.qpos[m.jnt_qposadr[jid]] = val
    kin.fk()


def site_pos(kin, name: str) -> np.ndarray:
    return kin.d.site_xpos[kin.m.site(name).id].copy()


def ik_dls(kin, tasks, joints, q_nom=None, w_nom=1e-3, iters=300, tol=1e-6, damping=1e-4, step=0.15):
    """Damped least squares on the planning model. tasks: ("pos", body, local_point, target_world, w) and
    ("rot", body, R_world, w). Returns (max position error m, max rotation error rad)."""
    m, d = kin.m, kin.d
    ids = np.array([kin.idx[j] for j in joints])
    qa, da = kin.qadr[ids], kin.dadr[ids]
    lo = np.maximum(kin.jlo[ids], kin.lo[ids])
    hi = np.minimum(kin.jhi[ids], kin.hi[ids])
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    q_nom = None if q_nom is None else np.asarray(q_nom, float)
    pe = re = np.inf
    for _ in range(iters):
        rows, es, pes, res_ = [], [], [0.0], [0.0]
        for t in tasks:
            if t[0] == "pos":
                _, body, loc, tgt, w = t
                b = m.body(body).id
                p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(loc, float)
                e = np.asarray(tgt, float) - p
                mujoco.mj_jac(m, d, jacp, None, p, b)
                rows.append(w * jacp[:, da])
                es.append(w * e)
                pes.append(float(np.linalg.norm(e)))
            else:
                _, body, Rt, w = t
                b = m.body(body).id
                e = Rot.from_matrix(np.asarray(Rt) @ d.xmat[b].reshape(3, 3).T).as_rotvec()
                mujoco.mj_jacBody(m, d, None, jacr, b)
                rows.append(w * jacr[:, da])
                es.append(w * e)
                res_.append(float(np.linalg.norm(e)))
        pe, re = max(pes), max(res_)
        J, e = np.vstack(rows), np.concatenate(es)
        if float(np.linalg.norm(e)) < tol:
            break
        q = d.qpos[qa].copy()
        H = J.T @ J + damping * np.eye(len(joints))
        g = J.T @ e
        if q_nom is not None:
            H += w_nom * np.eye(len(joints))
            g += w_nom * (q_nom - q)
        dq = np.clip(np.linalg.solve(H, g), -step, step)
        d.qpos[qa] = np.clip(q + dq, lo, hi)
        kin.fk()
    return pe, re


def commanded_qpos(pol) -> np.ndarray:
    """The planning model at the policy's commanded targets (base / trunk / everything else from the live state)."""
    k = pol.kin
    k.sync(pol.obs["mj_qpos"])
    set_targets_on_kin(k, {n: pol.tgt[pol.idx[n]] for n in pol.names
                           if not n.startswith(("Spine", "Neck", "Head"))})
    return k.d.qpos.copy()


# ---- hand synergy ------------------------------------------------------------------------------------------------
class HandSynergy:
    """aperture a -> hand actuator targets ({side}_... names). a in [-1, 0]: the open hand (a = -1: the preshape with
    the long-finger flexors scaled by open_scale) blended to the preshape (a = 0); a in [0, 1]: shape_fn(a) (0 = the
    grasp's preshape, 1 = contact); a > 1: shape_fn(1, squeeze=(a - 1) * squeeze_max) when the shape takes a squeeze.
    Tabulated on a grid (n per unit) and interpolated linearly, so sampling it every control tick is cheap."""

    def __init__(self, side: str, shape_fn: Callable[..., dict], open_scale: float = 0.3, squeeze_max: float = 0.0,
                 n: int = 40):
        self.side = side
        self.shape_fn = shape_fn
        pre = shape_fn(0.0)
        self.keys = sorted(pre)
        self.open = {k: (v * open_scale if _is_long_flexor(k) else v) for k, v in pre.items()}
        hi = 2.0 if squeeze_max > 0 else 1.0
        self.grid = np.linspace(-1.0, hi, int(n * (hi + 1.0)) + 1)
        tab = []
        for a in self.grid:
            if a <= 0.0:
                w = a + 1.0
                q = {k: (1 - w) * self.open[k] + w * pre[k] for k in self.keys}
            elif a <= 1.0:
                q = shape_fn(float(a))
            else:
                q = shape_fn(1.0, squeeze=float(a - 1.0) * squeeze_max)
            tab.append([q.get(k, pre[k]) for k in self.keys])
        self.tab = np.asarray(tab)

    @classmethod
    def from_grasp(cls, gtype, side: str, radius: float, open_scale: float = 0.3, squeeze_max: float = 0.0,
                   thumb_final=None, thumb_window=(0.4, 1.0), finger_squeeze=None, **shape_kw):
        """grasps.shape as a synergy. thumb_final (deg: cmc flex, cmc abd, cmc opp, mcp, ip): the thumb closes to
        this posture instead of the shape's (from the preshape thumb, over thumb_window of the closure), e.g. the hold
        posture the controller would set after the catch, so the grasp is complete the moment the hand closes.
        finger_squeeze ({finger: rad}, e.g. {"ring": 0.4, "little": 0.6}): extra flexion on that finger's MCP and curl
        (curl x CURL_FREE) at contact (ramped in over close 0.6 -> 1), for fingers the chord shape leaves too light."""
        kw = {k: v for k, v in shape_kw.items() if k != "squeeze"}
        sq0 = float(shape_kw.get("squeeze", 0.0) or 0.0)
        TH = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
        tf = None if thumb_final is None else {f"{side}_{k}": math.radians(v) for k, v in zip(TH, thumb_final)}
        pre_th = None

        def fn(c, squeeze=None):
            nonlocal pre_th
            q = G.shape(gtype, side, radius, close=c, squeeze=sq0 if squeeze is None else squeeze, **kw)
            if tf is not None:
                if pre_th is None:
                    q0 = G.shape(gtype, side, radius, close=0.0, squeeze=sq0, **kw)
                    pre_th = {k: q0[k] for k in tf}
                w = minjerk((c - thumb_window[0]) / max(thumb_window[1] - thumb_window[0], 1e-6))
                q.update({k: pre_th[k] + w * (tf[k] - pre_th[k]) for k in tf})
            if finger_squeeze:
                wf = minjerk((c - 0.6) / 0.4)
                for fn_, dx in finger_squeeze.items():
                    for k, gain in ((f"{side}_{fn_}_mcp_flex", 1.0), (f"{side}_{fn_}_curl", CURL_FREE)):
                        if k in q:
                            q[k] = q[k] + wf * gain * float(dx)
            return q
        return cls(side, fn, open_scale=open_scale, squeeze_max=squeeze_max)

    def vec(self, a: float) -> np.ndarray:
        a = float(np.clip(a, self.grid[0], self.grid[-1]))
        return np.array([np.interp(a, self.grid, self.tab[:, j]) for j in range(self.tab.shape[1])])

    def __call__(self, a: float) -> dict:
        return dict(zip(self.keys, self.vec(a)))

    def aperture_m(self, kin, a: float) -> float:
        """Thumb-tip to index-tip distance (m) of synergy(a) on the planning model (its current arm pose)."""
        q0 = kin.d.qpos.copy()
        set_targets_on_kin(kin, self(a))
        S = SIDE[self.side]
        w = float(np.linalg.norm(site_pos(kin, f"{S}HandThumbEnd") - site_pos(kin, f"{S}HandIndexEnd")))
        kin.d.qpos[:] = q0
        kin.fk()
        return w

    def a_for_width(self, kin, width: float, lo: float = -1.0, hi: float = 0.0) -> float:
        """The aperture parameter in [lo, hi] whose thumb-index width is closest to `width` (bisection; the width
        shrinks as a grows)."""
        wl, wh = self.aperture_m(kin, lo), self.aperture_m(kin, hi)
        if width >= wl:
            return lo
        if width <= wh:
            return hi
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if self.aperture_m(kin, mid) > width:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


# ---- reach-to-grasp ----------------------------------------------------------------------------------------------
def transport_profile(tpv: float = 0.38, a: float = 3.0) -> Callable[[float], float]:
    """Asymmetric bell-shaped transport: s(u) = the regularised incomplete beta I_u(a, b), speed ~ u^(a-1)(1-u)^(b-1),
    peak speed at u = tpv (b = 1 + (a - 1)(1 - tpv) / tpv). Human reach-to-grasp peaks at 34-45 % of the movement
    with a longer deceleration (Murphy 2006: 34 %); tpv = 0.5 with a = 3 is close to minimum jerk."""
    from scipy.special import betainc
    b = 1.0 + (a - 1.0) * (1.0 - tpv) / tpv
    return lambda u: float(betainc(a, b, min(max(float(u), 0.0), 1.0)))


def mga_width(size: float) -> float:
    """Maximum grip aperture for an object of width `size` (m): 0.75 size + 35 mm (Meulenbroek 2001,
    Smeets & Brenner 1999; bottle 68 mm -> 86 mm)."""
    return 0.75 * float(size) + 0.035


def mga_timing(dist: float) -> float:
    """Fraction of the movement at which the aperture peaks: 66 / 70 / 73 % for 20 / 30 / 40 cm reaches."""
    return float(np.clip(0.66 + 0.35 * (float(dist) - 0.20), 0.60, 0.76))


def _dist_to(x: np.ndarray, geom) -> float:
    """Distance from x to a point (center,) or a segment (a, b)."""
    if len(geom) == 1:
        return float(np.linalg.norm(x - np.asarray(geom[0], float)))
    a, b = np.asarray(geom[0], float), np.asarray(geom[1], float)
    ab = b - a
    u = float(np.clip((x - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(x - (a + u * ab)))


def _bezier(P, s):
    s = np.asarray(s, float)[..., None]
    return ((1 - s) ** 3) * P[0] + 3 * ((1 - s) ** 2) * s * P[1] + 3 * (1 - s) * s * s * P[2] + s ** 3 * P[3]


@dataclass
class ReachPlan:
    side: str
    T: float                         # transport time (s)
    close_T: float                   # closing time once the hand has arrived
    hold_T: float                    # after the closing
    arm: list                        # arm actuator names
    arm_idx: np.ndarray
    sig: np.ndarray                  # arc-fraction grid of the IK samples
    Q: np.ndarray                    # arm joint samples on sig
    path: np.ndarray                 # planned wrist positions on sig
    goal_pos: np.ndarray
    goal_R: np.ndarray
    synergy: HandSynergy
    hand_idx: np.ndarray
    h_start: np.ndarray
    u_peak: float                    # aperture peak (MGA) time / T
    a_peak: float
    a_pre: float                     # aperture reached as the hand arrives (distance-gated)
    a_close: float
    start_tgt: np.ndarray
    extra_idx: np.ndarray
    extra_start: np.ndarray
    extra_goal: np.ndarray
    extra_win: tuple
    profile: Callable[[float], float] = minjerk
    closure_dist: float = 0.10       # m: the pre-closure (MGA -> a_pre) starts this far from the goal ...
    arrive_dist: float = 0.012       # ... and ends here; the final closure (-> a_close) starts on arrival
    arrive_timeout: float = 0.8      # s after T: arrival anyway (the object may stop the hand short)
    close_dist: float | None = None  # m: start the final closure this far from the goal (coarticulated with the
                                     # deceleration; None: on arrival); with close_tau: the farthest it may start
    close_tau: float | None = None   # s: start it when the time to contact (distance / speed) drops below this
    grip: dict | None = None         # grip channel goals, ramped over the final closure
    tail_vec: np.ndarray | None = None    # two-stage grasp: the wrist ends the transport this far short of the goal
    wrap_frac: float = 0.6           # ... the fingers wrap first; after wrap_frac of close_T the palm comes in
    tail_T: float = 0.25             # ... along tail_vec over tail_T (a short blended tail)
    h_release: np.ndarray | None = None   # hand posture to pass through first (a release: open the current grip)
    release_u: float = 0.25          # ... reached by this fraction of T (hand clock), then on to synergy(a_peak)
    rel_syn: HandSynergy | None = None    # or: release along the HELD grasp's own synergy path, rel_a[0] -> rel_a[1]
    rel_a: tuple = (1.0, 0.0)        # (e.g. the cup recipe backwards: fingers open first, then the thumb backs out)
    shape_u0: float = 0.0            # the hand holds its start posture until this fraction of T, then shapes
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.spl = CubicSpline(self.sig, self.Q, axis=0, bc_type="clamped")

    @property
    def duration(self) -> float:
        """Nominal duration (time-only playback: arrival at T)."""
        return self.T + self.close_T + self.hold_T

    @property
    def settle_T(self) -> float:
        """Closing time after arrival (the palm tail may end after the fingers)."""
        tail_end = self.wrap_frac * self.close_T + self.tail_T if self.tail_vec is not None else 0.0
        return max(self.close_T, tail_end)

    @property
    def max_duration(self) -> float:
        return self.T + self.arrive_timeout + self.settle_T + self.hold_T

    def tail_weight(self, t_since_arrival: float) -> float:
        if self.tail_vec is None:
            return 0.0
        return minjerk((t_since_arrival - self.wrap_frac * self.close_T) / max(self.tail_T, 1e-6))

    @property
    def keys(self) -> np.ndarray:
        return np.concatenate([self.arm_idx, self.hand_idx, self.extra_idx]).astype(int)

    def arm_vec(self, t: float) -> np.ndarray:
        return self.spl(self.profile(t / self.T))

    def _map(self, v_rel: np.ndarray) -> np.ndarray:
        """A release-synergy vector in this plan's hand key order (keys it lacks keep the start posture)."""
        d = dict(zip(self.rel_syn.keys, v_rel))
        return np.array([d.get(k, h) for k, h in zip(self.synergy.keys, self.h_start)])

    def pre_weight(self, d: float) -> float:
        """Pre-closure progress from the hand-goal distance (closure is triggered by distance, not time)."""
        return minjerk((self.closure_dist - d) / max(self.closure_dist - self.arrive_dist, 1e-6))

    def hand_vec(self, t: float, a_cur: float | None = None) -> np.ndarray:
        if self.synergy is None:
            return self.h_start
        """Opening (time-based, start posture -> synergy(a_peak) by u_peak), then synergy(a_cur) (play() drives a_cur
        by distance and arrival; time-only playback uses the time schedule)."""
        u = t / self.T
        if u <= self.u_peak and a_cur is None:
            if self.rel_syn is not None:
                a0, a1 = self.rel_a
                if u <= self.release_u:
                    v = self.rel_syn.vec(a0 + window(u, 0.0, self.release_u) * (a1 - a0))
                    return self._map(v)
                w = window(u, self.release_u, self.u_peak)
                return (1 - w) * self._map(self.rel_syn.vec(a1)) + w * self.synergy.vec(self.a_peak)
            if self.h_release is not None:
                if u <= self.release_u:
                    w = window(u, 0.0, self.release_u)
                    return (1 - w) * self.h_start + w * self.h_release
                w = window(u, self.release_u, self.u_peak)
                return (1 - w) * self.h_release + w * self.synergy.vec(self.a_peak)
            w = window(u, self.shape_u0, self.u_peak)
            return (1 - w) * self.h_start + w * self.synergy.vec(self.a_peak)
        if a_cur is None:
            if u <= 1.0:
                a_cur = self.a_peak + window(u, self.u_peak, 1.0) * (self.a_pre - self.a_peak)
            else:
                a_cur = self.a_pre + minjerk((t - self.T) / max(self.close_T, 1e-6)) * (self.a_close - self.a_pre)
        return self.synergy.vec(a_cur)

    def extra_vec(self, t: float) -> np.ndarray:
        w = window(t / self.T, *self.extra_win)
        return self.extra_start + w * (self.extra_goal - self.extra_start)

    def sample(self, t: float, base: np.ndarray | None = None) -> np.ndarray:
        """Time-only sample (arrival assumed at T): for Timeline composition and previews."""
        v = (self.start_tgt if base is None else base).copy()
        v[self.arm_idx] = self.arm_vec(t)
        v[self.hand_idx] = self.hand_vec(t)
        if len(self.extra_idx):
            v[self.extra_idx] = self.extra_vec(t)
        return v

    def wrist_speed_profile(self, hz: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
        """Planned (commanded) wrist speed over the transport: (t, speed)."""
        t = np.arange(0.0, self.T + 1e-9, 1.0 / hz)
        sig = np.array([self.profile(x / self.T) for x in t])
        p = np.stack([np.interp(sig, self.sig, self.path[:, k]) for k in range(3)], axis=1)
        return t, np.linalg.norm(np.gradient(p, 1.0 / hz, axis=0), axis=1)


def _arm_clear_solve(k, side: str, tasks, arm, q_nom, w_nom, z_min: float, iters: int = 300,
                     fracs=(0.2, 0.45, 0.7), w_up: float = 0.6, passes: int = 4):
    """IK (tasks) with the forearm kept above z_min: after each solve, the forearm points at `fracs` between the elbow
    (the {Side}ForeArm origin) and the wrist that sit below z_min get a soft task pushing them up by the violation;
    re-solve (a few passes). Returns (pos_err, rot_err, worst remaining violation m)."""
    S = SIDE[side]
    fa, wr = f"{S}ForeArm", f"{S}Hand"
    extra = []
    e = ik_dls(k, tasks, arm, q_nom=q_nom, w_nom=w_nom, iters=iters)
    viol = 0.0
    for _ in range(passes):
        pe, Re = k.body(fa)
        pw, _ = k.body(wr)
        lw = Re.T @ (pw - pe)
        viol, new = 0.0, []
        for f in fracs:
            x = pe + Re @ (f * lw)
            v = z_min - float(x[2])
            if v > 0:
                viol = max(viol, v)
                new.append(("pos", fa, f * lw, x + np.array([0.0, 0.0, v + 0.003]), w_up))
        if not new:
            break
        extra = new
        e = ik_dls(k, list(tasks) + extra, arm, q_nom=q_nom, w_nom=w_nom, iters=iters)
    return e[0], e[1], viol


def plan_reach_to_grasp(pol, side: str, ap, synergy: HandSynergy, *, T: float | None = None,
                        size: float | None = None, a_peak: float | None = None, a_max: float = 0.9,
                        u_peak: float | None = None, a_pre: float | None = None, a_close: float = 1.0,
                        close_T: float = 0.5, hold_T: float = 0.0, approach_len: float = 0.06, lift: float = 0.04,
                        bow: float = 0.35, u_rot: float = 0.7, R_mid=None, r_mid_at: float = 0.5, n_wp: int = 16,
                        arm=None,
                        w_rot: float = 0.3, w_nom: float = 1e-4, extra: dict | None = None, extra_win=(0.0, 1.0),
                        grip: dict | None = None, vias=None, clear_boxes=None, goal_offset=None, tpv: float = 0.38,
                        closure_dist: float = 0.10, arrive_dist: float = 0.012,
                        arrive_timeout: float = 0.8, clear_from: float = 0.08, ik_restarts: int = 6,
                        w_nom_goal: float = 1e-6, close_dist: float | None = None,
                        close_tau: float | None = None, prof_a: float = 3.0, h_release: dict | None = None,
                        release_u: float = 0.25, release_synergy: HandSynergy | None = None,
                        release_a=(1.0, 0.0), palm_hold_off: float = 0.0, palm_hold_up: float = 0.0,
                        wrap_frac: float = 0.6, tail_T: float = 0.25, keep_out=None,
                        clear_to: float = 0.85, q_nom=None, w_q_nom: float = 1e-3, shape_u0: float = 0.0,
                        clear_links=(), app_step: float = 0.005, extra_lag=0.0,
                        arm_zmin: float | None = None) -> ReachPlan:
    """Plan one reach-to-grasp from the policy's commanded pose (call with pol.obs current).

    ap: a grasps.Approach (uses ap.pos, ap.R, ap.direction) or a tuple (pos, R, direction).
    T: transport time (default 0.7 + 2.4 x distance, ~1.5 s for 34 cm: humans take 0.9-1.3 s for 30 cm, but the PD
      arm lags a faster plan and cuts corners, e.g. the wrist went under the table edge at T 1.1 s). tpv: time to peak
      speed / T of the asymmetric transport profile (transport_profile; 0.5 + a=3 ~ minimum jerk).
    Aperture: size (object width) -> MGA = 0.75 size + 35 mm at u_peak (default mga_timing(distance)); a_peak
      overrides the width search (searched in [-1, a_max]; a > 0 is a partly closed preshape). a_pre (default a_peak:
      no pre-closure) is reached between closure_dist and arrive_dist from the goal; on arrival (within arrive_dist, or
      slow after T, or T + arrive_timeout) the hand closes to a_close over close_T.
    Path: cubic Bezier P0 (commanded wrist) -> P1 = P0 + bow (P2 - P0) + lift z -> P2 = goal - approach_len x direction
      -> P3 = goal (final tangent = approach direction); or a C1 spline through `vias`. The last approach_len (a
      Cartesian straight line along the approach direction) is IK-sampled every app_step m (500 iterations each), so
      the arm follows that line into the grasp instead of a joint-space blend. clear_boxes [(x0, x1, y0, y1,
      z_min), ...]: inside each xy box the path (except its last 15 %) stays above z_min; lift is raised in 1 cm steps
      until it does; keep_out [(center, radius) | (a, b, radius), ...]: spheres / capsules (segment a-b) the wrist and
      fingertips (+ clear_links: link bodies, e.g. "RightHandIndex2") stay out of over the same part (arc fraction
      clear_from .. clear_to). shape_u0: the hand keeps its start posture until this fraction of T (e.g. an open hand
      leaving a released object), then shapes toward the preshape
      of the path (e.g. around a cap and the bottle neck: the hand passes above, then comes down the cap axis), also
      fixed by raising the lift. Orientation slerped to ap.R from onset, done by arc fraction u_rot (through R_mid if given).
    extra: {actuator: goal} (e.g. a trunk lean) on window extra_win of u, applied in the planning IK too; extra_lag
      (rad per joint, a dict, or "measured"): plan for the extra joints settling that much short of their goals (a
      forward lean sits ~1 deg per spine joint short). arm_zmin (m): keep the forearm (points between elbow and wrist)
      above this height in the goal IK and the second half of the path (e.g. table top + forearm radius + margin: a
      forearm resting on the table propped the wrist ~10 mm high and stalled it ~14 mm short in integration).
    grip: {grip channel: value} reached over the final closure. h_release ({hand actuator: value}): a posture the hand
      passes through first, by release_u of T (e.g. an open hand to let go of the object it holds while the arm already
      leaves; combine with play(hand_lead=...)); or release_synergy (the held grasp's HandSynergy) + release_a
      (a_from, a_to): let go along that grasp's own path backwards (the cup recipe: fingers open, then the thumb backs
      out from under the rim; a straight joint blend hooked the cup and knocked it over). palm_hold_off (m): two-stage grasp (wrap first): the transport ends
      this far short of the goal along the approach, the fingers close (coarticulated as above), and after wrap_frac of
      close_T the palm comes the last palm_hold_off in over tail_T (blended, no stop). goal_offset: a known static wrist error to
      pre-compensate (added to the commanded goal). q_nom ({arm actuator: rad} or an array in `arm` order, rad): a
      nominal goal posture (e.g. right_cup's canonical cup-grasp posture): the goal IK starts there and is regularised
      toward it with weight w_q_nom (the path samples then blend start -> that goal posture), so the transport ends in
      the same arm configuration as a stepwise controller would (the default goal IK only stays near the START).
      info["q_goal_dev_deg"]: the solved goal posture's max deviation from q_nom."""
    if isinstance(ap, tuple):
        goal, Rg, dirn = (np.asarray(x, float) for x in ap)
    else:
        goal, Rg, dirn = np.asarray(ap.pos, float), np.asarray(ap.R, float), np.asarray(ap.direction, float)
    dirn = dirn / np.linalg.norm(dirn)
    if goal_offset is not None:
        goal = goal + np.asarray(goal_offset, float)
    tail_vec = None
    if palm_hold_off > 0 or palm_hold_up > 0:
        # two-stage: the transport ends palm_hold_off short (along the approach) and palm_hold_up higher, the fingers
        # wrap, then the palm comes in (and down) over a short blended tail (play): the palm meets the side, not the
        # rim, and the object stays put
        tail_vec = palm_hold_off * dirn - np.array([0.0, 0.0, palm_hold_up])
        goal = goal - tail_vec
    S = SIDE[side]
    body = f"{S}Hand"
    k = pol.kin
    arm = list(arm or [f"{side}_{j}" for j in ARM_NC])
    seed = commanded_qpos(pol)
    k.d.qpos[:] = seed
    k.fk()
    q0 = k.get(arm)
    p0, R0 = k.body(body)
    extra = dict(extra or {})
    ex_start = {n: float(pol.tgt[pol.idx[n]]) for n in extra}
    # the extra joints (e.g. a trunk lean) settle short of their targets under load: plan the arm for where they
    # will actually be (extra_lag rad per joint, against the direction of the move; "measured": the current
    # commanded - live difference of each joint)
    if extra_lag == "measured":
        live = {n: float(k.d.qpos[k.qadr[k.idx[n]]]) for n in extra}
        lag = {n: abs(pol.tgt[pol.idx[n]] - live[n]) for n in extra}
    elif isinstance(extra_lag, dict):
        lag = {n: float(extra_lag.get(n, 0.0)) for n in extra}
    else:
        lag = {n: float(extra_lag or 0.0) for n in extra}
    ex_plan = {n: extra[n] - math.copysign(lag[n], extra[n] - ex_start[n]) if extra[n] != ex_start[n] else extra[n]
               for n in extra}

    def put_extra(f):
        if extra:
            set_targets_on_kin(k, {n: ex_start[n] + f * (ex_plan[n] - ex_start[n]) for n in extra})
    put_extra(1.0)
    # goal posture first (from the start posture, the extra goals applied), then the path samples regularised toward
    # the start/goal blend (the extra goals blended by the same arc fraction)
    tasks_g = [("pos", body, (0, 0, 0), goal, 1.0), ("rot", body, Rg, w_rot)]
    base_q = k.d.qpos.copy()
    best = None
    rng = np.random.default_rng(0)
    ids = np.array([k.idx[j] for j in arm])
    qa = k.qadr[ids]
    lo = np.maximum(k.jlo[ids], k.lo[ids])
    hi = np.minimum(k.jhi[ids], k.hi[ids])
    # nominal goal posture (e.g. a canonical grasp posture): the goal IK starts there and is pulled toward it
    if q_nom is not None:
        qn = (np.array([q_nom[j] for j in arm], float) if isinstance(q_nom, dict) else np.asarray(q_nom, float))
        qn = np.clip(qn, lo, hi)
        w_goal = w_q_nom
    else:
        qn, w_goal = q0, w_nom_goal
    for trial in range(max(1, ik_restarts)):
        k.d.qpos[:] = base_q
        if q_nom is not None or trial:
            # trial 0 from the nominal posture (if any); restarts from perturbed ones (deterministic)
            k.d.qpos[qa] = qn if trial == 0 else np.clip(qn + rng.normal(0.0, 0.35, len(arm)), lo, hi)
            k.fk()
        if arm_zmin is not None:
            pe_, re_, av_ = _arm_clear_solve(k, side, tasks_g, arm, qn, w_goal, arm_zmin, iters=800)
            e = (pe_, re_)
        else:
            e = ik_dls(k, tasks_g, arm, q_nom=qn, w_nom=w_goal, iters=800)
        score = e[0] + 0.02 * e[1] + 1e-3 * float(np.linalg.norm(k.get(arm) - qn))
        if best is None or score < best[0] - 1e-4:
            best = (score, e, k.d.qpos.copy())
        if e[0] < 0.002 and e[1] < 0.02:
            break
    eg = best[1]
    k.d.qpos[:] = best[2]
    k.fk()
    qg = k.get(arm)
    q_goal_dev = None if q_nom is None else round(float(np.degrees(np.abs(qg - qn).max())), 2)
    k_goal = k.d.qpos.copy()
    p2 = goal - approach_len * dirn
    ss = np.linspace(0.0, 1.0, 801)

    def curve(lift_):
        if vias:
            pts = np.vstack([p0] + [np.asarray(v, float) for v in vias] + [p2, goal])
            pts[1:-2] += np.array([0.0, 0.0, lift_ - lift])
            kn = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            L = kn[-1]
            d0 = (pts[1] - pts[0]) / max(np.linalg.norm(pts[1] - pts[0]), 1e-9) * L * 0.5
            cs = CubicSpline(kn, pts, axis=0, bc_type=((1, d0), (1, dirn * L * 0.5)))
            return cs(ss * L)
        P = np.stack([p0, p0 + bow * (p2 - p0) + np.array([0.0, 0.0, lift_]), p2, goal])
        return _bezier(P, ss)

    if R_mid is None:
        sl = Slerp([0.0, 1.0], Rot.from_matrix(np.stack([R0, Rg])))
    else:
        sl = Slerp([0.0, r_mid_at, 1.0], Rot.from_matrix(np.stack([R0, np.asarray(R_mid, float), Rg])))
    sig = np.linspace(0.0, 1.0, n_wp + 1)
    pts_names = [body] + [f"{S}Hand{f}End" for f in ("Thumb", "Index", "Middle", "Ring", "Pinky")] + list(clear_links)
    h_open = {} if synergy is None else {n: float(pol.tgt[pol.idx[n]]) for n in synergy.keys}

    def build(lift_):
        """Path + IK samples + clearance violation (wrist AND fingertips, with the start and the MGA hand)."""
        B = curve(lift_)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))])
        sig_of = arc / arc[-1]
        # the straight final approach (approach_len along the palm normal) is sampled every app_step m, so the joint
        # spline follows the Cartesian line there (a coarse joint-space blend swept into the object on arrival)
        s_app = max(0.0, 1.0 - approach_len / max(arc[-1], 1e-6))
        n_app = int(np.ceil(approach_len / max(app_step, 1e-3)))
        grid = np.unique(np.concatenate([sig[sig <= s_app], np.linspace(s_app, 1.0, n_app + 1)]))
        k.d.qpos[:] = seed
        k.fk()
        Q, path, errs, viol = [q0], [p0], [], 0.0
        worst.clear()
        for s in grid[1:]:
            put_extra(window(s, *extra_win))
            p = np.array([np.interp(s, sig_of, B[:, j]) for j in range(3)])
            Rt = sl(min(1.0, minjerk(s / u_rot))).as_matrix()
            q_reg = q0 + s * (qg - q0) if q_nom is None else (1 - s) * q0 + s * qg
            tasks_s = [("pos", body, (0, 0, 0), p, 1.0), ("rot", body, Rt, w_rot)]
            if arm_zmin is not None and s >= 0.5:
                pe_, re_, _ = _arm_clear_solve(k, side, tasks_s, arm, q_reg, w_nom, arm_zmin,
                                              iters=500 if s >= s_app else 300)
                e = (pe_, re_)
            else:
                e = ik_dls(k, tasks_s, arm, q_nom=q_reg, w_nom=w_nom, iters=500 if s >= s_app else 300)
            errs.append(e)
            Q.append(k.get(arm))
            path.append(p)
            if (clear_boxes or keep_out) and clear_from <= s <= clear_to:
                qk = k.d.qpos.copy()
                for hand in ((h_open, synergy(min(a_peak_guess, 0.0))) if synergy is not None else ({},)):
                    set_targets_on_kin(k, hand)
                    for nm in pts_names:
                        x = k.d.site_xpos[k.m.site(nm).id] if nm.endswith("End") else k.body(nm)[0]
                        for (x0, x1, y0, y1, zmin) in (clear_boxes or ()):
                            if x0 <= x[0] <= x1 and y0 <= x[1] <= y1 and zmin - float(x[2]) > viol:
                                viol = zmin - float(x[2])
                                worst.update(s=round(float(s), 3), point=nm, xyz=np.round(x, 3).tolist())
                        for ko in (keep_out or ()):
                            pen = float(ko[-1]) - _dist_to(np.asarray(x, float), ko[:-1])
                            cen = ko[0]
                            if pen > viol:
                                viol = pen
                                worst.update(s=round(float(s), 3), point=nm, xyz=np.round(x, 3).tolist(),
                                             sphere=np.round(np.asarray(cen, float), 3).tolist())
                k.d.qpos[:] = qk
                k.fk()
        return B, arc, np.array(Q), np.array(path), errs, viol, grid, s_app
    a_peak_guess = 0.0 if a_peak is None else a_peak
    worst = {}
    lift_used = lift
    B, arc, Q, path, errs, viol, sig, s_app = build(lift_used)
    while viol > 0 and lift_used < 0.30:      # raise the path until the wrist and fingertips clear (e.g. table edge)
        lift_used = min(0.30, lift_used + max(0.01, round(viol, 2)))
        B, arc, Q, path, errs, viol, sig, s_app = build(lift_used)
    dist = float(np.linalg.norm(goal - p0))
    # hand: MGA from the object size, measured as the thumb-index tip distance on the model at the goal posture
    k.d.qpos[:] = k_goal
    k.fk()
    if a_peak is None:
        a_peak = 0.0 if (size is None or synergy is None) else synergy.a_for_width(k, mga_width(size), -1.0, a_max)
    a_pre = a_peak if a_pre is None else a_pre
    u_peak = mga_timing(dist) if u_peak is None else u_peak
    ap_m = (lambda a: None) if synergy is None else (lambda a: round(synergy.aperture_m(k, a), 4))
    info = {"ik_goal_err_mm": round(eg[0] * 1000, 2), "ik_goal_rot_deg": round(math.degrees(eg[1]), 2),
            "clear_violation_mm": round(max(viol, 0.0) * 1000, 1), "clear_worst": dict(worst),
            "q_goal_dev_deg": q_goal_dev,
            "ik_path_max_err_mm": round(max(e[0] for e in errs) * 1000, 2),
            "ik_approach_max_err_mm": round(max([e[0] for e, ss in zip(errs, sig[1:]) if ss >= s_app] or [0.0]) * 1000,
                                            2),
            "path_ratio_planned": round(float(arc[-1] / max(dist, 1e-6)), 3), "dist_m": round(dist, 4),
            "lift_used": round(lift_used, 3), "a_peak": round(float(a_peak), 3), "u_peak": round(float(u_peak), 3),
            "aperture_peak_m": ap_m(a_peak),
            "aperture_target_m": None if size is None else round(mga_width(size), 4),
            "aperture_pre_m": ap_m(a_pre)}
    if T is None:
        T = 0.7 + 2.4 * dist
    hand_idx = np.array([pol.idx[n] for n in synergy.keys] if synergy is not None else [], dtype=int)
    ex_idx = np.array([pol.idx[n] for n in extra], dtype=int)
    start = pol.tgt.copy()
    return ReachPlan(side=side, T=float(T), close_T=float(close_T), hold_T=float(hold_T), arm=arm,
                     arm_idx=np.array([pol.idx[n] for n in arm]), sig=sig, Q=Q, path=path, goal_pos=goal,
                     goal_R=Rg, synergy=synergy, hand_idx=hand_idx, h_start=start[hand_idx].copy(),
                     u_peak=float(u_peak), a_peak=float(a_peak), a_pre=float(a_pre), a_close=float(a_close),
                     start_tgt=start, extra_idx=ex_idx, extra_start=start[ex_idx].copy(),
                     extra_goal=np.array([extra[n] for n in extra], float), extra_win=tuple(extra_win),
                     profile=transport_profile(tpv, prof_a), closure_dist=float(closure_dist),
                     arrive_dist=float(arrive_dist), arrive_timeout=float(arrive_timeout), close_dist=close_dist,
                     close_tau=close_tau,
                     h_release=None if h_release is None else np.array([h_release[n] for n in synergy.keys]),
                     release_u=float(release_u), rel_syn=release_synergy, rel_a=tuple(release_a),
                     shape_u0=float(shape_u0), tail_vec=tail_vec, wrap_frac=float(wrap_frac),
                     tail_T=float(tail_T),
                     grip=grip, info=info)


# ---- playback with blended corrections ---------------------------------------------------------------------------
class _Homing:
    """Homing: once the hand is slow near the end, integrate the measured wrist error (goal - actual: the IK residual
    plus the static tracking error) into a Cartesian offset (time constant tau, clipped to corr_max), applied as a
    joint offset via a damped Jacobian step on the planning model; plus the progressive goal shift."""

    def __init__(self, pol, plan: ReachPlan, gain: float, tau: float, corr_max: float, u_home: float, v_still: float):
        self.pol, self.plan = pol, plan
        self.gain, self.tau, self.corr_max, self.u_home, self.v_still = gain, tau, corr_max, u_home, v_still
        self.est = np.zeros(3)
        self.dq = np.zeros(len(plan.arm_idx))
        self.body = f"{SIDE[plan.side]}Hand"

    def jac_step(self, t: float, delta: np.ndarray) -> np.ndarray:
        """Joint offset reproducing the Cartesian wrist offset delta at the planned posture of time t."""
        pol, plan, k = self.pol, self.plan, self.pol.kin
        k.sync(pol.obs["mj_qpos"])
        set_targets_on_kin(k, dict(zip(plan.arm, plan.arm_vec(t))))
        b = k.m.body(self.body).id
        jacp = np.zeros((3, k.m.nv))
        mujoco.mj_jac(k.m, k.d, jacp, None, k.d.xpos[b], b)
        J = jacp[:, k.dadr[plan.arm_idx]]
        return J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), delta)

    def update(self, t: float, shift: np.ndarray, v_act: float, p_act: np.ndarray, dt: float) -> np.ndarray:
        pol, plan, k = self.pol, self.plan, self.pol.kin
        u = t / plan.T
        k.sync(pol.obs["mj_qpos"])
        if u >= self.u_home and v_act < self.v_still and self.gain > 0:
            # integrate the measured goal error (IK residual + static tracking error) with time constant tau
            a = dt / (self.tau + dt)
            self.est = self.est + a * self.gain * ((plan.goal_pos + shift) - p_act)
            n = float(np.linalg.norm(self.est))
            if n > self.corr_max:
                self.est *= self.corr_max / n
        delta = shift + self.est
        n = float(np.linalg.norm(delta))
        if n > self.corr_max:
            delta *= self.corr_max / n
        # joint offset reproducing delta at the planned posture (damped pseudo-inverse, position only)
        set_targets_on_kin(k, dict(zip(plan.arm, plan.arm_vec(t))))
        b = k.m.body(self.body).id
        jacp = np.zeros((3, k.m.nv))
        mujoco.mj_jac(k.m, k.d, jacp, None, k.d.xpos[b], b)
        J = jacp[:, k.dadr[plan.arm_idx]]
        self.dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), delta)
        return self.dq


def play(pol, plan: ReachPlan, until: Callable[[], bool] | None = None, goal_fn: Callable[[], np.ndarray] | None = None,
         contact: Callable[[], bool] | None = None, home: bool = True, home_gain: float = 1.0, home_tau: float = 0.15,
         corr_max: float = 0.04, u_home: float = 0.9, v_still: float = 0.05, every: int = 2, stiff: dict | None = None,
         until_after: float = 0.0, hand_lead: float = 0.0, contact_freeze: bool = True, lead: float = 0.0,
         stiff_end: dict | None = None, end_frac: float = 0.3, trace: list | None = None, lag_gain: float = 0.0,
         lag_from: float = 0.5, home_until: float | None = None, home_max_T: float = 0.6):
    """Play `plan` at the policy's control rate (a generator yielding pol.action()); returns True if until() fired.

    The hand follows the plan's aperture schedule with closure triggered by distance: opening to MGA by u_peak; the
    pre-closure (a_peak -> a_pre) as the measured wrist-goal distance falls from closure_dist to arrive_dist; the final
    closure (-> a_close, grip ramped) starts on arrival: within arrive_dist, or slow (< v_still) after T, or
    contact() (e.g. palm touching), or T + arrive_timeout. Corrections are blended: goal_fn() -> current wrist goal
    shifts the path by (goal - planned goal) x profile(u); `home` integrates the measured wrist error (goal - actual)
    into an offset once the hand is slow (u >= u_home, speed < v_still): a smooth homing, no stop-and-correct. until() is checked from until_after s on.
    Tracking (the PD arm lags the plan; the hand arrived ~17 mm short at T in integration): lead (s) commands the arm
    at plan(t + lead) (feedforward time advance, ramped in over the first 30 % so the start stays gentle); stiff_end
    ({group: value}) raises those stiffness groups over the last end_frac of the transport; lag_gain integrates the
    measured lag (planned - actual wrist) from u >= lag_from into a joint offset (a lag-compensated target; 0 = off).
    trace: a list to append (t, p_actual, p_planned, d_goal) to every tick (diagnostics). home_until (m): after the
    closing, keep the homing running until the wrist is within this of the goal (at most home_max_T after arrival). info["d_at_T_mm"]: the
    wrist-goal distance when the plan's clock reaches T."""
    hz = float(pol.hz)
    dt = 1.0 / hz
    lidx = pol.links.index(f"{SIDE[plan.side]}Hand")
    hom = _Homing(pol, plan, home_gain if home else 0.0, home_tau, corr_max, u_home, v_still)
    g0, s0 = pol.grip.copy(), pol.stiff.copy()
    g1, s1 = g0.copy(), s0.copy()
    for kname, x in (plan.grip or {}).items():
        g1[GRIPS.index(kname)] = x
    for kname, x in (stiff or {}).items():
        s1[STIFF.index(kname)] = x
    dq = np.zeros(len(plan.arm_idx))
    p_prev, v_act = None, 0.0
    t_arr, a_arr, a_cur = None, None, plan.a_peak
    in_contact = False
    lag_acc = np.zeros(3)
    plan.info["d_at_T_mm"] = None
    s_end = s1.copy()
    for kname, x in (stiff_end or {}).items():
        s_end[STIFF.index(kname)] = x
    n_max = int(round((plan.max_duration + hand_lead) * hz))
    plan.info["t_arrive"] = None
    for i in range(1, n_max + 1):
        th = i * dt                              # hand clock
        t = max(0.0, th - hand_lead)             # arm clock
        u = t / plan.T
        p_act = np.asarray(pol.obs["link_pos"][lidx], float)
        v_act = 0.0 if p_prev is None else float(np.linalg.norm(p_act - p_prev)) / dt
        p_prev = p_act
        shift = np.zeros(3)
        if goal_fn is not None:
            shift = (np.asarray(goal_fn(), float) - plan.goal_pos) * plan.profile(u)
        d = float(np.linalg.norm(p_act - (plan.goal_pos + shift)))
        if t_arr is not None and plan.tail_vec is not None:
            shift = shift + plan.tail_weight(t - t_arr) * plan.tail_vec     # the palm's last mm, after the wrap
        if contact is not None and not in_contact and u > plan.u_peak and contact():
            in_contact = True                    # arrival (the closure starts) ...
            if contact_freeze:
                hom.gain = 0.0                   # ... and (optionally) stop integrating the goal error
            plan.info["t_contact"] = round(t, 3)
        if i % every == 0 or i == 1:
            dq = hom.update(t, shift, v_act, p_act, dt * every)
        # aperture state machine
        if t_arr is None:
            if th / plan.T > plan.u_peak:
                a_cur = plan.a_peak + plan.pre_weight(d) * (plan.a_pre - plan.a_peak)
            # tau coupling (Lee 1976): start the final closure when the time to contact d / speed falls below
            # close_tau (the closure then ends as the hand arrives, whatever the speed), within close_dist
            tau_ok = (plan.close_tau is not None and u > plan.u_peak and d <= (plan.close_dist or plan.closure_dist)
                      and d / max(v_act, 1e-3) <= plan.close_tau)
            dist_ok = plan.close_tau is None and d <= max(plan.arrive_dist, plan.close_dist or 0.0)
            arrived = (d <= plan.arrive_dist or dist_ok or tau_ok or (u >= 1.0 and v_act < v_still)
                       or t >= plan.T + plan.arrive_timeout or in_contact)
            if arrived:
                t_arr, a_arr = t, a_cur
                plan.info["t_arrive"] = round(t, 3)
                plan.info["d_arrive_mm"] = round(d * 1000, 1)
        else:
            a_cur = a_arr + minjerk((t - t_arr) / max(plan.close_T, 1e-6)) * (plan.a_close - a_arr)
        # feedforward lead (time advance), ramped in so the onset is not jerked
        t_cmd = t + lead * window(u, 0.0, 0.3) if lead > 0 else t
        p_plan = np.array([np.interp(plan.profile(t / plan.T), plan.sig, plan.path[:, k_]) for k_ in range(3)])
        if trace is not None:
            trace.append((round(t, 4), p_act.round(5).tolist(), p_plan.round(5).tolist(), round(d, 5)))
        if plan.info.get("d_at_T_mm") is None and t >= plan.T:
            plan.info["d_at_T_mm"] = round(d * 1000, 1)
        if lag_gain > 0 and u >= lag_from and t <= plan.T + 0.3:
            lag_acc = lag_acc + dt * lag_gain * (p_plan - p_act)
            nrm = float(np.linalg.norm(lag_acc))
            if nrm > corr_max:
                lag_acc *= corr_max / nrm
            hom_extra = lag_acc
        else:
            hom_extra = lag_acc
        v = pol.tgt.copy()
        qa_cmd = plan.arm_vec(t_cmd) + dq
        if np.any(hom_extra):
            qa_cmd = qa_cmd + hom.jac_step(t_cmd, hom_extra)
        v[plan.arm_idx] = np.clip(qa_cmd, pol.lo[plan.arm_idx], pol.hi[plan.arm_idx])
        uh = th / plan.T
        v[plan.hand_idx] = plan.hand_vec(th, None if (t_arr is None and uh <= plan.u_peak) else a_cur)
        if len(plan.extra_idx):
            v[plan.extra_idx] = plan.extra_vec(t)
        pol.tgt = np.clip(v, pol.lo, pol.hi)
        wc = 0.0 if t_arr is None else minjerk((t - t_arr) / max(plan.close_T, 1e-6))
        pol.grip = g0 + wc * (g1 - g0)
        pol.stiff = s0 + minjerk(u) * (s1 - s0)
        if stiff_end:
            pol.stiff = pol.stiff + window(u, 1.0 - end_frac, 1.0) * (s_end - s1)
        yield pol.action()
        if until is not None and t >= until_after and until():
            return True
        if t_arr is not None and t >= t_arr + plan.settle_T + plan.hold_T:
            # optional: keep homing (no new movement) until the wrist is within home_until of the goal
            if home_until is None or d <= home_until or t >= t_arr + home_max_T:
                break
    return False


# ---- coarticulation: overlapping segments ------------------------------------------------------------------------
class MoveTrack:
    """A min-jerk move of some actuators to `goal` ({name: value}) over T s, from whatever the timeline commands at
    the track's start (so it can start inside another track's motion)."""

    def __init__(self, pol, goal: dict, T: float):
        self.idx = np.array([pol.idx[n] for n in goal], dtype=int)
        self.goal = np.array(list(goal.values()), float)
        self.duration = float(T)
        self.start = None

    @property
    def keys(self):
        return self.idx

    def sample(self, t: float, base: np.ndarray) -> np.ndarray:
        if self.start is None:
            self.start = base[self.idx].copy()
        v = base.copy()
        v[self.idx] = self.start + minjerk(t / self.duration) * (self.goal - self.start)
        return v


class Timeline:
    """Tracks (anything with .duration, .keys (actuator indices) and .sample(t, base) -> full vector) placed in time.
    add(track, overlap=dt) starts it dt before the previous track ends (or at `at`). On actuators two active tracks
    share, the later track fades in over the overlap with a min-jerk weight; an actuator no track drives holds."""

    def __init__(self):
        self.items = []                  # (start, track, fade)

    def add(self, track, overlap: float = 0.0, at: float | None = None) -> float:
        if at is None:
            at = max([s + tr.duration for s, tr, _ in self.items], default=0.0) - overlap
        self.items.append((max(0.0, float(at)), track, max(float(overlap), 0.0)))
        return at

    @property
    def duration(self) -> float:
        return max([s + tr.duration for s, tr, _ in self.items], default=0.0)

    def sample(self, t: float, base: np.ndarray) -> np.ndarray:
        v = base.copy()
        for s, tr, fade in self.items:          # later tracks override / blend over earlier ones
            if t < s:
                continue
            tt = min(t - s, tr.duration)
            out = tr.sample(tt, v)
            keys = np.asarray(tr.keys, int)
            w = 1.0 if fade <= 0 else minjerk((t - s) / fade)
            v[keys] = (1 - w) * v[keys] + w * out[keys]
        return v


def play_timeline(pol, tl: Timeline, until: Callable[[], bool] | None = None):
    hz = float(pol.hz)
    base = pol.tgt.copy()
    n = int(round(tl.duration * hz))
    for i in range(1, n + 1):
        v = tl.sample(i / hz, base)
        pol.tgt = np.clip(v, pol.lo, pol.hi)
        base = pol.tgt.copy()
        yield pol.action()
        if until is not None and until():
            return True
    return False


# ---- metrics (as the rubric computes them) -----------------------------------------------------------------------
def path_ratio(p) -> float:
    from hoigenbench.rubric.signals import straightness
    return float(straightness(np.asarray(p, float)))


def ldlj(p, hz: float, lo: int = 0, hi: int | None = None, cutoff: float = LDLJ_CUTOFF_HZ) -> float:
    """The rubric's M7 smoothness: low-pass the WHOLE track (8 Hz, zero phase), then LDLJ over frames [lo, hi]."""
    from hoigenbench.rubric import hygiene as HY
    p = np.asarray(p, float)
    hi = len(p) - 1 if hi is None else hi
    v, j = HY.filtered_derivatives(p, hz, cutoff)
    return float(HY.ldlj(v, j, hz, lo, hi))


def onset(p, hz: float, start: int = 0, before: int | None = None) -> int | None:
    from hoigenbench.rubric import basics as B
    return B.onset(B.lin_speed(np.asarray(p, float), hz), hz, ONSET_V, start, before, ONSET_SUSTAIN_S)


def reach_metrics(p, hz: float, lo: int, hi: int) -> dict:
    """Path ratio (M6: full credit <= 1.6) and LDLJ (M7: >= -9) of the wrist track p over frames [lo, hi]."""
    p = np.asarray(p, float)
    seg = p[lo:hi + 1]
    sp = np.linalg.norm(np.gradient(seg, 1.0 / hz, axis=0), axis=1) if len(seg) > 2 else np.zeros(1)
    from scipy.signal import find_peaks
    pk, _ = find_peaks(sp, prominence=0.05 * max(sp.max(), 1e-9))
    return {"path_ratio": round(path_ratio(seg), 3), "ldlj": round(ldlj(p, hz, lo, hi), 2),
            "duration_s": round((hi - lo) / hz, 3), "v_peak": round(float(sp.max()), 3),
            "n_speed_peaks": int(len(pk)), "M6_full": bool(path_ratio(seg) <= RHO_FULL),
            "M7_pass": bool(ldlj(p, hz, lo, hi) >= LDLJ_MIN)}


def log_track(run_dir, link: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(t, positions, hz) of a link from a run's log.npz."""
    run_dir = Path(run_dir)
    d = np.load(run_dir / "log.npz")
    meta = json.loads((run_dir / "log_meta.json").read_text())
    li = meta["link_names"].index(link)
    return d["t"], d["link_pos"][:, li], float(meta["control_hz"])


def log_reach(run_dir, side: str, t_end: float, t_start: float = 0.0) -> dict:
    """Reach metrics of the {side} wrist from the first onset after t_start to t_end (s), from a run's log."""
    t, p, hz = log_track(run_dir, f"{SIDE[side]}Hand")
    a = int(np.searchsorted(t, t_start))
    b = int(np.searchsorted(t, t_end))
    on = onset(p, hz, a, b)
    if on is None:
        return {"onset": None}
    out = reach_metrics(p, hz, on, b)
    out.update(onset_t=round(float(t[on]), 3), end_t=round(float(t[min(b, len(t) - 1)]), 3))
    return out


def rubric_reaches(run_dir) -> dict:
    """{reach name: {"rho", "ldlj"}} from a scored run's score.json (M6 / M7 evidence)."""
    s = json.loads((Path(run_dir) / "score.json").read_text())
    it = {i["id"]: i for i in s["items"]}
    out = {}
    m6, m7 = it.get("M6", {}).get("evidence", {}), it.get("M7", {}).get("evidence", {})
    if isinstance(m6, str) or isinstance(m7, str):
        return out
    for r in (m6 or {}).get("reaches", []):
        out[r["name"]] = {"rho": r.get("rho"), "ldlj": (m7 or {}).get("ldlj", {}).get(r["name"])}
    return out


# ---- standalone demo / validation (no water, assist on) ----------------------------------------------------------
_COMMON = dict(T=None, hold_T=1.5, lift=0.06, u_peak=None, home=True, edge_dz=0.02, fingers_up=True,
               rise=(0.0, -0.05, 0.08), r_mid_at=0.25, clear_from=0.15, lift_after=0.0, contact=False, seat_N=5.0,
               home_tau=0.15, u_home=0.9, v_still=0.05, tpv=0.38, prof_a=3.0, close_dist=None, close_tau=None,
               stiff=1.4, lean=(0.15, 0.08), a_pre=None, start_pose=None, hand_lead=0.0)
DEMO_DEFAULTS = {
    # left hand -> bottle (type 1, natural thumb), out of the lap. Palm first: arrival = palm > 3 N (homing keeps
    # pressing), then the close; the palm then fills the azimuth gap and cyl(L, bottle) incl. wrap holds: E3 1.4 s
    # after onset, rho 1.48-1.50, LDLJ -8.4 / -8.5 (B3, B5; h 0.055 failed the wrap, gap 228 deg)
    "bottle": {**_COMMON, **dict(side="L", h=0.05, az=205.0, press=0.015, thumb="natural", size=0.068, a_peak=None,
                                 T=1.8, close_T=0.6, grip_close=0.5, rise=(0.0, -0.02, 0.05), lift_after=0.05,
                                 contact=True, contact_freeze=False, seat_N=3.0)},
    # right hand -> cup (VARIANTS["cup"]); from a hand pose over the table (start_pose, as at cap release). Closure on
    # arrival, normal homing: tilt 4.9 deg, LDLJ -9.3 (R16). Faster, smoother but tilting (5.4-6.7 deg, 15 mm push):
    # close_dist=0.06, prof_a=4, tpv=0.45, u_home=0.7, v_still=0.15, home_tau=0.1 -> LDLJ -7.2..-8.4 (R36-R40)
    "cup": {**_COMMON, **dict(side="R", h=0.052, az=-20.0, variant="cup", size=None, a_peak=0.0, close_T=0.5,
                              grip_close=0.3)},
    # right hand -> the cap on the PRESENTED bottle (type-14 tripod, down the cap axis), out of the lap
    # out of the lap in ONE rise-and-reach: no via, no fingers-up keyframe, a 10 cm straight final segment down the
    # cap axis (the hand comes from above, clear of the bottle), gentle start: E5 1.77-1.90 s after the plan, rho
    # 1.14-1.17, LDLJ -8.5 / -8.75 / -9.3 (CP10, CP11 T 2.2, CP12 approach 0.09)
    "cap_presented": {**_COMMON, **dict(side="R", h=0.011, preload=(0.016, 0.011), thumb_az=list(range(-180, 180, 30)),
                                        size=0.0304, a_peak=None, close_T=0.5, grip_close=1.0, close_dist=0.03,
                                        T=2.0, approach_len=0.10, standoff=0.03, lean=(0.0, 0.0), rise=None,
                                        fingers_up=False, prof_a=4.0, tpv=0.45, clear_from=0.1)},
    # right hand: grasp the cup first, then release it while already moving (hand_lead) to the cap on the TABLE
    "cap_table": {**_COMMON, **dict(side="R", h=0.011, preload=(0.005, 0.005), thumb_az=list(range(-180, 180, 30)),
                                    size=0.0304, a_peak=None, close_T=0.5, grip_close=1.0, close_dist=0.02,
                                    approach_len=0.05, standoff=0.03, start_pose=(0.20, 0.02, 0.82), via_cup=True,
                                    hand_lead=0.25, cap_spot=(0.27, 0.10), retreat=(0.03, 0.05), release_u=0.3)},
}
DEMO_SCAFFOLD_POSE = {"present_p": (-0.02, 0.00, 0.78), "present_q": (0.866, 0.354, 0.354, 0.0)}


def demo_policy(target: str, cfg: dict | None = None):
    """A drink_water_scripted.Policy whose script is a reach-to-grasp on `target` (DEMO_DEFAULTS keys): the left hand
    onto the bottle, the right hand onto the cup, onto the presented cap, or (cup first, then a release that overlaps
    the transport) onto the cap on the table. Each ends with the grasp held."""
    from hoigenbench.agents.reference.drink_water_scripted import Policy as Scripted
    from hoigenbench.agents.reference.drink_water_scripted import frame_from
    c = {**DEMO_DEFAULTS[target], **(cfg or {})}
    side = c["side"]
    S = SIDE[side]
    body = f"{S}Hand"
    sx = 1.0 if side == "L" else -1.0
    R_up = frame_from([sx, 0, 0], [0, 0, -1], [0.1 * sx, 0.35, 0.93], [sx, 0, 0])     # fingers up, palm medial
    g_side = GRIPS[5:] if side == "L" else GRIPS[:5]

    class Demo(Scripted):
        marks: list = []

        def lean_goal(self):
            if not any(c["lean"]):
                return {}
            return {"Spine1_flex": self.q0_spine + c["lean"][0], "Spine2_flex": c["lean"][1]}

        def edge(self):
            z_T = self.C["table"]["z_top"]
            return [(-0.6, 0.6, -0.02, 0.05, z_T + c["edge_dz"])]      # the table's front-edge strip

        def from_lap(self):
            return float(self.lp(body)[2]) < self.C["table"]["z_top"]

        def start_move(self, p_s):
            """A plain transport (no grasp) to a palm-down hand pose over the table, out of the lap if needed."""
            Rs = frame_from([sx, 0, 0], [0, 0, -1], [0.0, 1.0, 0.0], [0, 0, -1])
            lap = self.from_lap()
            pl = plan_reach_to_grasp(self, side, (np.asarray(p_s, float), Rs, np.array([0.0, 0.0, -1.0])), None,
                                     T=2.0, approach_len=0.03, lift=0.06, extra=self.lean_goal(),
                                     R_mid=R_up if lap else None, r_mid_at=0.25,
                                     vias=[self.lp(body) + np.array([0.0, -0.05, 0.08])] if lap else None,
                                     clear_boxes=self.edge(), clear_from=0.15, close_T=0.0)
            yield from play(self, pl, home=False)
            yield from self.hold(1.0)

        def grasp_plan(self, tgt, cc):
            """(ap, synergy, extra plan kwargs) for a target."""
            if tgt == "bottle":
                bp, bR = self.op("bottle")
                syn = HandSynergy.from_grasp(1, "L", 0.034, thumb=cc["thumb"])
                ap = G.approach(1, "L", bR[:, 2], bp, 0.034, region=(cc["h"], cc["az"]), standoff=0.04,
                                press=cc["press"])
                return [ap], syn
            if tgt == "cup":
                cp, cR = self.op("cup")
                V = G.VARIANTS[cc["variant"]]
                r = G.radius_at(G.REGIONS["cup.body"]["profile"], cc["h"])
                shp = dict(V["shape"])
                if cc.get("thumb_first") is not None:
                    shp["thumb_first"] = bool(cc["thumb_first"])        # False: the far-side fingers wrap first
                syn = HandSynergy.from_grasp(1, "R", r, **shp)
                place = {k: v for k, v in V["place"].items() if k != "lift"}
                if cc.get("taper"):
                    place["profile"] = G.REGIONS["cup.body"]["profile"]     # palm along the slanted side
                if cc.get("cup_press") is not None:
                    place["press"] = cc["cup_press"]
                return [G.approach(1, "R", cR[:, 2], cp, r, region=(cc["h"], cc["az"]), **place)], syn
            # caps: the tripod down the cap axis, one candidate per thumb azimuth (the best IK wins)
            cp, cR = self.op("cap")
            ax = cR[:, 2]
            ko = []
            if cc.get("ko_cap"):
                ko.append((cp + 0.008 * ax, cc["ko_cap"]))
            if cc.get("ko_bottle"):
                # the bottle body: a capsule from its base to the shoulder (the cap's base - 5 cm along the axis)
                bp, _ = self.op("bottle")
                ko.append((bp, cp - 0.05 * ax, cc["ko_bottle"]))
            self.keep_out = ko or None
            syn = HandSynergy.from_grasp(14, side, 0.0152, h=cc["h"], preload=tuple(cc["preload"]))
            aps = [G.approach(14, side, cR[:, 2], cp, 0.0152, region=(cc["h"], float(az)),
                              standoff=cc["standoff"]) for az in cc["thumb_az"]]
            return aps, syn

        def reach(self, tgt, cc, hand_lead=0.0, h_release=None, vias_extra=None, rel_syn=None):
            aps, syn = self.grasp_plan(tgt, cc)
            lap = self.from_lap()
            best = None
            for ap in aps:
                pl = plan_reach_to_grasp(
                    self, side, ap, syn, size=cc["size"], a_peak=cc["a_peak"], T=cc["T"], u_peak=cc["u_peak"],
                    a_pre=cc["a_pre"], close_T=cc["close_T"], tpv=cc["tpv"], prof_a=cc["prof_a"],
                    hold_T=cc["hold_T"], lift=cc["lift"], extra=self.lean_goal() if lap else {}, extra_win=(0.0, 0.8),
                    grip={k: (cc["grip_thumb"] if (k.endswith("_thumb") and cc.get("grip_thumb") is not None)
                              else cc["grip_close"]) for k in g_side}, clear_boxes=self.edge(),
                    R_mid=R_up if (lap and cc["fingers_up"]) else None, r_mid_at=cc["r_mid_at"],
                    vias=([self.lp(body) + np.asarray(cc["rise"], float)] if (lap and cc["rise"]) else vias_extra),
                    clear_from=cc["clear_from"], close_dist=cc["close_dist"], close_tau=cc["close_tau"],
                    approach_len=cc.get("approach_len", 0.06), ik_restarts=3 if len(aps) > 1 else 6,
                    bow=cc.get("bow", 0.35),
                    h_release=h_release, release_u=cc.get("release_u", 0.25), release_synergy=rel_syn,
                    release_a=tuple(cc.get("release_a", (1.0, -1.0))),
                    palm_hold_off=cc.get("palm_hold_off", 0.0), palm_hold_up=cc.get("palm_hold_up", 0.0),
                    wrap_frac=cc.get("wrap_frac", 0.6),
                    tail_T=cc.get("tail_T", 0.25), keep_out=getattr(self, "keep_out", None) if tgt.startswith("cap")
                    else None, clear_to=cc.get("clear_to", 0.85), shape_u0=cc.get("shape_u0", 0.0),
                    clear_links=tuple(cc.get("clear_links", ())))
                sc = pl.info["ik_goal_err_mm"] + 20 * pl.info["ik_goal_rot_deg"] + 0.5 * pl.info["clear_violation_mm"]
                if best is None or sc < best[0]:
                    best = (sc, pl, ap)
            plan = best[1]
            self.last_ap, self.last_syn = best[2], syn
            plan.info["n_candidates"] = len(aps)
            if tgt.startswith("cap"):
                plan.info["thumb_az"] = round(float(best[2].info.get("pad_az", [None])[0] or 0.0), 1) \
                    if isinstance(best[2].info.get("pad_az"), (list, tuple)) else None
            self.plans.append(plan)
            self.marks.append((round(self.obs["t"], 3), f"plan {tgt}"))
            obj = {"bottle": "bottle", "cup": "cup"}.get(tgt, "cap")
            palm = lambda: self.hand_forces(side, obj).get(body, 0.0) > cc["seat_N"]
            yield from play(self, plan, home=cc["home"], stiff={f"{side}_arm": cc["stiff"]},
                            contact=palm if cc["contact"] else None, home_tau=cc["home_tau"], u_home=cc["u_home"],
                            v_still=cc["v_still"], hand_lead=hand_lead,
                            contact_freeze=cc.get("contact_freeze", True))
            self.marks.append((round(self.obs["t"], 3), f"done {tgt}"))

        def run(self):
            self.plans = []
            self.q0_spine = self.tgt[self.idx["Spine1_flex"]]
            yield from self.hold(0.3)
            if target == "cap_presented":
                yield from self.hold(1.8)                 # the scaffold presents the bottle meanwhile
            if c.get("start_pose"):
                yield from self.start_move(c["start_pose"])
            if target == "cap_table" and c.get("via_cup"):
                cc = {**DEMO_DEFAULTS["cup"], **{k: v for k, v in (cfg or {}).items() if k.startswith("cup_")}}
                cc = {**cc, **{k[4:]: v for k, v in (cfg or {}).items() if k.startswith("cup_")}}
                cc["hold_T"] = 0.6
                yield from self.reach("cup", cc)
            if target == "cap_table" and c.get("via_cup") and c.get("release") == "right_cup":
                # let go of the cup with right_cup's validated release (fingers open, the thumb backs out along its
                # path in small steps, retreat along the outward normal and up); then the tripod reach
                from hoigenbench.agents.reference.assisted import right_cup as RC
                ap_c = self.last_ap
                self.lib = {"lc": RC.lib_cfg(), "r": G.radius_at(G.REGIONS["cup.body"]["profile"],
                                                                  DEMO_DEFAULTS["cup"]["h"]),
                            "n_out": -np.asarray(ap_c.direction, float), "off": np.zeros(3), "ap": ap_c}
                self.cup_frame = (ap_c.contact_pos, ap_c.R, np.asarray(ap_c.direction, float))
                self.marks.append((round(self.obs["t"], 3), "release cup (right_cup)"))
                if c.get("release_retreat", True):
                    yield from RC.cup_lib_release(self)
                else:
                    # right_cup's opening only (palm eased, fingers open, the thumb backs out along its path); the
                    # retreat becomes the first part of the tripod reach (a via along the outward normal and up)
                    lc, r_c, n_o = self.lib["lc"], self.lib["r"], self.lib["n_out"]
                    k = RC.sync_cmd(self)
                    p_cmd, _ = k.body("RightHand")
                    sol, _ = RC.solve(self, "R", [("RightHand", (0, 0, 0), p_cmd + 0.006 * n_o, 1.0),
                                                  ("rot", "RightHand", self.cup_frame[1], 0.3)])
                    yield from self.move(sol, 0.3, stiff={"R_arm": 0.7})
                    yield from self.move(RC.lib_shape(lc, r_c, 0.4), lc["release_T"], grip={k_: 1.0 for k_ in GRIPS[:5]})
                    for i in range(9, -1, -1):
                        yield from self.move(RC.lib_shape(lc, r_c, 0.4 * i / 10), lc.get("path_T") or RC.CFG["path_T"])
                    self.release_via = [self.lp(body) + c["retreat_via"][0] * n_o
                                        + np.array([0.0, 0.0, c["retreat_via"][1]])]
                self.marks.append((round(self.obs["t"], 3), "released"))
            self.t_plan = self.obs["t"]
            h_rel, vias_x, rel_syn = None, None, None
            if target == "cap_table" and c.get("via_cup") and c.get("release") != "right_cup":
                # let go of the cup: open (the cup synergy's open hand) while the wrist backs off the cup and rises,
                # the arm already on its way (hand_lead), then the tripod preshape forms during the transport
                h_rel = None
                rel_syn = self.last_syn                  # the cup recipe backwards (1 -> 0)
                d_cup = np.asarray(self.last_ap.direction, float)
                vias_x = ([self.lp(body) - c["retreat"][0] * d_cup + np.array([0.0, 0.0, c["retreat"][1]])]
                          if c["retreat"] else None)
            if getattr(self, "release_via", None):
                vias_x = self.release_via
            yield from self.reach(target, c, hand_lead=c["hand_lead"] if c.get("release") != "right_cup" else 0.0,
                                  h_release=h_rel, vias_extra=vias_x, rel_syn=rel_syn)
            self.plan = self.plans[-1]
            if c["lift_after"]:
                # lift the object a few cm (the assist's palm creep re-seats a welded bottle once it is off the table)
                k = self.kin
                k.d.qpos[:] = commanded_qpos(self)
                k.fk()
                pw, Rw = k.body(body)
                arm = self.plan.arm
                ik_dls(k, [("pos", body, (0, 0, 0), pw + np.array([0, 0, c["lift_after"]]), 1.0),
                           ("rot", body, Rw, 0.3)], arm, q_nom=k.get(arm), w_nom=1e-3)
                yield from self.move(dict(zip(arm, k.get(arm))), 1.0)
            yield from self.hold(1.5)

    return Demo


def _demo_main(argv=None):
    import argparse
    from hoigenbench.agents.reference.assisted.devtools import CapOff, HoldBottle, run
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--target", default=None, help="bottle | cup | cap_presented | cap_table")
    ap.add_argument("--side", default=None, help="(old) L = bottle, R = cup")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args(argv)
    target = a.target or {"L": "bottle", "R": "cup", None: "bottle"}[a.side]
    cfg = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            cfg[k] = json.loads(v)
        except json.JSONDecodeError:
            cfg[k] = v
    c = {**DEMO_DEFAULTS[target], **cfg}
    scaffolds = []
    if target == "cap_presented":
        scaffolds = [HoldBottle(DEMO_SCAFFOLD_POSE["present_p"], DEMO_SCAFFOLD_POSE["present_q"], t0=0.3, T=1.5)]
    elif target == "cap_table":
        scaffolds = [CapOff(tuple(c["cap_spot"]))]
    pols = []
    Demo = demo_policy(target, cfg)

    def make(info):
        p = Demo(info)
        pols.append(p)
        return p
    res = run(make, a.out, seconds=a.seconds, no_water=True, video=a.video, scaffolds=scaffolds,
              video_cams=["cam_hands"] if a.video else None)
    p = pols[0]
    ev = res["events"]
    e_id = {"bottle": "E3", "cup": "E8", "cap_presented": "E5", "cap_table": "E13"}[target]
    e_grasp = ev.get(e_id)
    out = {"target": target, "events": {k: ev[k] for k in ("E3", "E5", "E7", "E8", "E13") if ev.get(k) is not None},
           "plan": p.plan.info, "T": p.plan.T, "t_plan": p.t_plan, "marks": p.marks, "error": res.get("error")}
    if target == "bottle" and e_grasp is None:
        # the demo's lift rarely seats the palm (E3 = cyl incl. palm); report up to the assist's catch instead
        d = np.load(Path(a.out) / "log.npz")
        ab = d["extra/assist_bottle"]
        if (ab > 0).any():
            e_grasp = float(d["t"][int(np.argmax(ab > 0))]) + 0.2
            out["grasp_proxy"] = "assist catch + 0.2 s"
    if e_grasp is not None:
        out["grasp_t"] = e_grasp
        out["reach"] = log_reach(a.out, c["side"], e_grasp, max(0.0, p.t_plan - 0.05))
        out["time_to_grasp_s"] = round(e_grasp - p.t_plan, 3)
    if target in ("cup", "cap_table"):
        # the cup's stability from the cup reach on (X5: tilt <= 5 deg, drift <= 2 cm, lift <= 3 mm)
        d = np.load(Path(a.out) / "log.npz")
        tt, q, pz = d["t"], d["obj_quat"][:, 2], d["obj_pos"][:, 2]
        zax = Rot.from_quat(q[:, [1, 2, 3, 0]]).apply([0.0, 0.0, 1.0])
        tilt = np.degrees(np.arccos(np.clip(zax[:, 2], -1.0, 1.0)))
        i0 = int(np.searchsorted(tt, p.marks[0][0] if target == "cap_table" else p.t_plan))
        out["cup"] = {"tilt_max_deg": round(float(tilt[i0:].max()), 2),
                      "lift_mm": round(float(1000 * (pz[i0:, 2].max() - pz[i0, 2])), 2),
                      "drift_mm": round(float(1000 * np.linalg.norm(pz[i0:, :2] - pz[i0, :2], axis=1).max()), 2)}
    out["rubric_reaches"] = rubric_reaches(a.out)
    print(json.dumps(out, indent=1, default=str))
    (Path(a.out) / "motion_demo.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        _demo_main(sys.argv[2:])
