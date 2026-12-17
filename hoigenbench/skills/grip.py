"""Grip-force regulation for a held object, as people do it: a reusable skill for any grasp and hand.

    from hoigenbench.skills.grip import GripRegulator, GripSpec
    spec = GripSpec(obj="cup", side="R", channels=("R_thumb", "R_index", "R_middle", "R_ring", "R_little"),
                    mass_kg=0.39)                                  # from scene constants (object + its water)
    reg = GripRegulator(info, spec)
    ...
    cmd = reg.update(obs, grip_now, a_planned=a_cmd)               # every control tick while the object is held
    grip = cmd.grip            # (10,) grip channel efforts to send in the action
    alpha = cmd.alpha          # 0..1: how far the flexion targets sit past the contact posture (see below)
    cmd.diag                   # measured force, load, mu, goal, GF/LF, slip events, reflex count
    reg.release(t_now)         # start a clean release (efforts to the floor over release_T); cmd.releasing

What the regulator sees is what any policy sees (hoigenbench/agents/workspace/API.md): `info` (grip channel names
and their floor), `obs["contacts"]` (per link x object normal force, point, normal), object pose / velocity, the hand
link pose, and scene constants the caller turns into `GripSpec.mass_kg`. It reads nothing else.

Model:
* **Load estimate**: L = m |g + a|, the object's weight plus its inertial force, with m from the scene constants and
  a the low-passed finite difference of the observed object velocity (or, in anticipation, the caller's planned
  acceleration). Honest because tangential contact forces are not in a policy's observation (contacts carry normal
  force only), while the mass and the object's motion are; it is the load a person's grip must counter (Flanagan &
  Wing 1997, J Neurosci 17:1519, grip force follows m(g + a) during point-to-point arm movements with a 0.3 kg load).
* **Grip level**: F_goal = ratio x L / mu_eff, ratio 1.2-1.5 (the 20-50 % safety margin over the slip force, Westling &
  Johansson 1984, Exp Brain Res 53:277; Hiramatsu et al. 2015), mu_eff the load-weighted friction of the current
  contacts: the fingertip pads' load-dependent mu (hoigenbench.sim.contact_model.mu_load, the contact model the body
  publishes) and the policy's own XML friction for rigid links (`mu_rigid`, default 1.0).
* **Light-object floor** (2026-11-13): F_goal >= F_min_contact x (number of fingertip pads on the object; the
  grasp's channel count before any contact is measured). For a 3 g cap the ratio law asks for 0.05 N, the efforts
  ran to the channel floor, alpha retreated the closure and the cap fell out of the tripod.
  People do not let the grip force on a very light object go to zero: in precision-grip lifts the grip force
  stays about 1 N above the slip force even for the lightest loads (Westling & Johansson 1984, Exp Brain Res
  53:277, Fig. 3-4; Johansson & Westling 1984, Exp Brain Res 56:550, 200-800 g objects: not re-verified today).
  F_min_contact = 0.6 N per tip is a CHOSEN value in that range: 1.8 N on a tripod, 3 N on a five-finger wrap
  (the 0.2-0.45 kg glass needs ~5 N total: the floor does not bind there; tests/test_grip.py).
* **Control**: the grip channels scale the flexion torque caps, so with the flexion targets past contact (PD
  saturated) the normal force is proportional to effort; the regulator tracks F_goal with a multiplicative integral
  law on a common effort scale beta (the grasp's force pattern across fingers is kept), and when beta reaches the
  channel floor (info["grip_channels"]["min_effective"], 5 %) it lowers `alpha`, the depth of the flexion targets past
  the measured contact posture (q = q_contact + alpha (q_target - q_contact)), which de-saturates the PD. The caller
  applies alpha to its own targets (cup_of_water.CupPolicy.regulate_grip shows the pattern).
* **Anticipation**: with `a_planned` (the caller's planned object acceleration, e.g. the second difference of its
  object trajectory) the goal uses L_pred = m |g + a_planned| led by `lead_s`, so grip rises in phase with load as in
  lifting and transport (Johansson & Westling 1984, Exp Brain Res 56:550, grip and load forces increase in parallel;
  Flanagan & Wing 1993, Exp Brain Res 95:131, anticipatory grip modulation during arm movements).
* **Slip reflex**: micro-slip = the object moving in the hand frame faster than `slip_mm_s` (or more than `slip_mm` over
  `window_s`); after a latency of `reflex_latency_s` = 0.07 s the efforts step up by `reflex_gain` and the safety
  ratio is raised (latched, decaying back over `reflex_decay_s`). Johansson & Westling 1987, Exp Brain Res 66:141-154:
  the grip-force upgrade follows a slip by 74 +- 9 ms (abstract; verified 2026-11-13).
* **Release**: efforts ramp to the floor over `release_T` and alpha to 0, so extension (not scaled by the channels)
  opens the hand without fighting the flexors; `releasing` tells the caller to open its targets.

Object-agnostic: any object entity, any subset of the ten channels (wrap, cylindrical, tripod, pinch), either hand
(`side`); the hand link whose frame measures slip defaults to the side's palm.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

G = 9.81
PAD_LINK_SUFFIX = ("Index4", "Middle4", "Ring4", "Pinky4", "Thumb3")   # links whose object contacts are tip pads


@dataclass
class GripSpec:
    obj: str                                   # object entity name as it appears in obs["contacts"] / object_names
    side: str = "R"                            # "R" / "L": which hand's channels and palm link
    channels: tuple = ()                       # grip channel names used by this grasp; () = the side's five
    mass_kg: float = 0.3                       # load mass (scene constants: object + contents)
    ratio: float = 1.35                        # grip / slip-force safety ratio (1.2-1.5)
    ratio_max: float = 2.5                     # the ratio a slip reflex may raise it to
    mu_rigid: float = 1.0                      # friction of rigid hand links on the object (the policy's XML copy)
    mu_tip: Callable[[float], float] | None = None   # mu(F) of the tip pads; None = contact_model.mu_load
    k_track: float = 4.0                       # 1/s, gain of the multiplicative tracking law
    e_max: float = 1.0                         # effort scale ceiling (x the caller's base efforts)
    alpha_min: float = 0.0                     # may be negative: targets short of the contact posture (relaxing)
    a_tau: float = 0.12                        # s, low-pass of the measured object acceleration
    lead_s: float = 0.08                       # s, anticipation lead on the planned acceleration
    slip_mm_s: float = 6.0                     # mm/s in the hand frame counted as micro-slip
    slip_mm: float = 1.0                       # mm over window_s counted as micro-slip
    window_s: float = 0.1
    reflex_latency_s: float = 0.07             # Johansson & Westling 1987: 74 +- 9 ms
    reflex_gain: float = 1.4                   # effort step on a reflex
    reflex_ratio_step: float = 0.3             # safety ratio step on a reflex (latched, decays)
    reflex_decay_s: float = 4.0                # the ratio's return time constant after a reflex
    reflex_refractory_s: float = 0.25
    release_T: float = 0.4                     # s
    hand_link: str | None = None               # link whose frame measures slip (default: the side's palm)
    F_min: float = 0.2                         # N: below this measured force the tracking law idles
    F_min_contact: float = 0.6                 # N per fingertip pad on the object: the light-object floor on F_goal


@dataclass
class GripCommand:
    grip: np.ndarray                           # (10,) channel efforts
    alpha: float                               # flexion target depth past the contact posture, 0..1
    releasing: bool
    diag: dict = field(default_factory=dict)


class GripRegulator:
    """See the module docstring. Call `update` every tick while the object is held (from the load phase on)."""

    def __init__(self, info: dict, spec: GripSpec):
        self.spec = spec
        gc = info["grip_channels"]
        self.names = list(gc["names"])
        self.floor = float(gc.get("min_effective", 0.05))
        self.e_hi = float(gc.get("range", (0.0, 1.0))[1])
        side = spec.side
        chans = tuple(spec.channels) or tuple(n for n in self.names if n.startswith(side + "_"))
        self.idx = [self.names.index(c) for c in chans]
        self.links = list(info["link_names"])
        self.objs = list(info["object_names"])
        self.hand_link = spec.hand_link or ("RightHand" if side == "R" else "LeftHand")
        self.hand_prefix = "RightHand" if side == "R" else "LeftHand"
        self.dt = 1.0 / float(info["control_hz"])
        if spec.mu_tip is None:
            from hoigenbench.sim.contact_model import mu_load
            self.mu_tip = mu_load
        else:
            self.mu_tip = spec.mu_tip
        self.reset()

    # ---- state ----------------------------------------------------------------------------------------------------
    def reset(self) -> None:
        self.beta = 1.0                  # effort scale on the caller's base efforts
        self.alpha = 1.0
        self.base = None                 # the caller's efforts when regulation started (pattern across fingers)
        self.ratio = float(self.spec.ratio)
        self.v_prev = None
        self.a_filt = np.zeros(3)
        self.hist: deque = deque()       # (t, p_rel) object position in the hand frame
        self.pending: deque = deque()    # reflex times
        self.t_last_reflex = -1e9
        self.t_release = None
        self.grip_at_release = None
        self.n_slips = 0
        self.n_reflex = 0
        self.t0 = None
        self.diag: dict = {}

    # ---- observation helpers --------------------------------------------------------------------------------------
    def _pose(self, obs, name: str, is_obj: bool):
        from hoigenbench.sim.objects._geom import quat_to_mat
        if is_obj:
            i = self.objs.index(name)
            return np.asarray(obs["obj_pos"][i], float), quat_to_mat(obs["obj_quat"][i])
        i = self.links.index(name)
        return np.asarray(obs["link_pos"][i], float), quat_to_mat(obs["link_quat"][i])

    def measure(self, obs) -> tuple[float, float, dict]:
        """(total hand normal force on the object, load-weighted mu of those contacts, per-link forces)."""
        tot = num = 0.0
        per: dict[str, float] = {}
        for c in obs["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                if b == self.spec.obj and a.startswith(self.hand_prefix):
                    F = float(c["force"])
                    mu = self.mu_tip(F) if a.endswith(PAD_LINK_SUFFIX) else self.spec.mu_rigid
                    tot += F
                    num += mu * F
                    per[a] = per.get(a, 0.0) + F
        return tot, (num / tot if tot > 0 else self.spec.mu_rigid), per

    def load(self, obs, a_planned=None) -> tuple[float, float]:
        """(L_now, L_pred): m |g + a| from the observed object velocity (low-passed finite difference) and from the
        caller's planned acceleration (or L_now when none)."""
        v = np.asarray(obs["obj_vel"][self.objs.index(self.spec.obj)][:3], float)
        if self.v_prev is not None:
            a = (v - self.v_prev) / self.dt
            k = self.dt / max(self.spec.a_tau, self.dt)
            self.a_filt += k * (a - self.a_filt)
        self.v_prev = v.copy()
        g = np.array([0.0, 0.0, G])
        m = float(self.spec.mass_kg)
        L_now = m * float(np.linalg.norm(g + self.a_filt))
        if a_planned is None:
            return L_now, L_now
        L_pred = m * float(np.linalg.norm(g + np.asarray(a_planned, float)))
        return L_now, L_pred

    def slipping(self, t: float, obs) -> tuple[bool, float]:
        """Micro-slip of the object in the hand frame: (slipping, speed mm/s over the window)."""
        p_h, R_h = self._pose(obs, self.hand_link, False)
        p_o, _ = self._pose(obs, self.spec.obj, True)
        rel = R_h.T @ (p_o - p_h)
        self.hist.append((t, rel))
        while self.hist and self.hist[0][0] < t - self.spec.window_s - 1e-9:
            self.hist.popleft()
        if len(self.hist) < 3:
            return False, 0.0
        t0, p0 = self.hist[0]
        d = float(np.linalg.norm(rel - p0)) * 1e3
        dt = max(t - t0, self.dt)
        v = d / dt
        return (v > self.spec.slip_mm_s) or (d > self.spec.slip_mm), v

    # ---- the regulator --------------------------------------------------------------------------------------------
    def update(self, obs, grip_now, a_planned=None, t: float | None = None) -> GripCommand:
        s = self.spec
        t = float(obs["t"]) if t is None else float(t)
        grip_now = np.asarray(grip_now, float).copy()
        if self.base is None:
            self.base = grip_now.copy()
            self.t0 = t
        F, mu, per = self.measure(obs)
        L_now, L_pred = self.load(obs, a_planned)
        # anticipation: lead the planned load (the caller's trajectory is ahead of the measurement by the servo lag)
        L_goal = max(L_pred, 1e-3)
        # slip reflex: detect now, act after the human latency, then decay the raised ratio
        slip, v_rel = self.slipping(t, obs)
        if slip and t > self.t_last_reflex + s.reflex_refractory_s and self.t_release is None:
            self.pending.append(t + s.reflex_latency_s)
            self.t_last_reflex = t
            self.n_slips += 1
        fired = False
        while self.pending and self.pending[0] <= t + 1e-9:
            self.pending.popleft()
            fired = True
            self.n_reflex += 1
            self.ratio = min(s.ratio_max, self.ratio + s.reflex_ratio_step)
            self.beta = min(s.e_max, self.beta * s.reflex_gain)
            self.alpha = min(1.0, self.alpha + 0.25)
        if self.ratio > s.ratio:
            self.ratio = s.ratio + (self.ratio - s.ratio) * math.exp(-self.dt / max(s.reflex_decay_s, self.dt))
        F_goal = self.ratio * L_goal / max(mu, 0.2)
        n_tips = sum(1 for a in per if a.endswith(PAD_LINK_SUFFIX)) or len(self.idx)
        F_floor = s.F_min_contact * n_tips
        F_goal = max(F_goal, F_floor)                   # the light-object floor (module docstring)
        # release: efforts to the floor, alpha to 0 over release_T
        if self.t_release is not None:
            u = min(1.0, (t - self.t_release) / max(s.release_T, self.dt))
            grip = grip_now.copy()
            for i in self.idx:
                grip[i] = self.grip_at_release[i] + (self.floor - self.grip_at_release[i]) * u
            self.alpha = (1.0 - u) * self.alpha_at_release
            self.diag = {"F": F, "mu": mu, "L": L_now, "F_goal": F_goal, "beta": self.beta, "alpha": self.alpha,
                         "releasing": True, "u": u}
            return GripCommand(grip, self.alpha, True, dict(self.diag))
        # tracking: multiplicative integral law on the effort scale; at the floor, on the target depth instead
        if F > s.F_min and not fired:
            step = s.k_track * self.dt * math.log(F_goal / F)
            at_floor = all(self.base[i] * self.beta <= self.floor + 1e-9 for i in self.idx)
            if step < 0 and at_floor:
                # the channels are at their floor: retreat the flexion targets instead. Multiplicative down to 0.05,
                # then linear (alpha may go below 0 if alpha_min allows: targets a little short of the contact
                # posture, i.e. the fingers relax further; the slip reflex catches an over-relaxation)
                self.alpha = max(s.alpha_min, self.alpha * math.exp(step) if self.alpha > 0.05 else self.alpha + 0.1 * step)
            elif step > 0 and self.alpha < 1.0 - 1e-9:
                self.alpha = min(1.0, self.alpha * math.exp(step) + 0.1 * step if self.alpha > 0.05 else self.alpha + 0.1 * step)
            else:
                self.beta = float(np.clip(self.beta * math.exp(step), 1e-3, s.e_max / max(self.base[self.idx].max(), 1e-6)))
        grip = grip_now.copy()
        for i in self.idx:
            grip[i] = float(np.clip(self.base[i] * self.beta, self.floor, self.e_hi))
        self.diag = {"F": F, "mu": mu, "L": L_now, "L_pred": L_pred, "F_goal": F_goal, "F_floor": F_floor, "ratio": self.ratio,
                     "beta": self.beta, "alpha": self.alpha, "GF_over_LF": (F / L_now if L_now > 0 else None),
                     "grip_over_slip": (F * mu / L_now if L_now > 0 else None), "slip_mm_s": v_rel,
                     "slips": self.n_slips, "reflexes": self.n_reflex, "reflex_fired": fired, "per_link": per,
                     "releasing": False}
        return GripCommand(grip, self.alpha, False, dict(self.diag))

    def release(self, t: float) -> None:
        """Start a clean release at t: efforts ramp to the channel floor and alpha to 0 over release_T."""
        if self.t_release is None:
            self.t_release = float(t)
            self.grip_at_release = (self.base * self.beta if self.base is not None else np.ones(len(self.names))).copy()
            self.alpha_at_release = self.alpha


# ---- torque-driven grip for turning a part with the fingertips (2026-11-14) -----------------------------------------
@dataclass
class TwistGripSpec:
    """A pinch that must transmit a torque about the part's axis (a cap, a knob, a lid): the load is the turning torque
    T, carried by friction at n tip pads at radius r, so the slip limit per tip is T / (n r mu(F)) (Coulomb at the pad
    radius, the pad's load-dependent mu from the body's contact model). People raise grip force with the torque they
    must transmit and keep a safety margin over the slip limit (grip force scales with tangential torque in precision
    grips: Kinoshita et al. 1997 Exp Brain Res 115:119 -- not re-verified today; the 20-50 % margin over the slip force:
    Westling & Johansson 1984), so: goal per tip = ratio x the slip-limit share, floored per digit at floor_ratio x the
    slip-limit share (no tip may drop below its own slip limit mid-stroke) and at F_min (the light-object floor), capped
    at F_max (the hand is not maxed out). T comes from the caller (the part's published nominal torques: breakaway at
    the start of the turn, running once it moves; a person knows roughly how tight a bottle cap is) and is raised by
    the slip reflex when the part lags the hand (74 ms latency: Johansson & Westling 1987)."""
    radius: float                              # m, pad radius about the axis
    n_tips: int = 3
    ratio: float = 1.35
    floor_ratio: float = 1.0
    F_min: float = 1.0                         # N per tip (a CHOSEN light-object floor, as GripSpec.F_min_contact)
    F_max: float = 8.0                         # N per tip
    mu_tip: Callable[[float], float] | None = None
    k_up: float = 4.0                          # 1/s, depth gain toward the goal from below (squeeze quickly)
    k_down: float = 1.0                        # 1/s, depth gain from above (relax slowly)
    k_floor: float = 8.0                       # 1/s, depth gain while a tip is under its floor
    tau_F: float = 0.05                        # s, low-pass of the measured tip force (pads chatter tick to tick)
    dead: float = 0.15                         # dead band in log(F_goal / F)
    rate_max: float = 3.0                      # depth units / s
    lo_rel: float = -0.4                       # depth bounds relative to the depth the grip started at
    hi_rel: float = 1.4
    a_lost_rate: float = 1.5                   # depth units / s for a digit off the part (it closes until it touches)
    reflex_gain: float = 1.4
    reflex_latency_s: float = 0.07
    reflex_s: float = 0.6
    slip_deg_s: float = 40.0                   # part rotation lagging the hand's by more than this counts as slip
    # mode "depth": the closure depth sets the force (position control: 1.5-3.5 N per mm of target at hand
    # stiffness 1, so millimetres of arm lag swing the tips 0 <-> 2x). mode "sat": each digit's flexion targets sit
    # depth_sat past the depth it started at, so its flexors saturate at the grip channel's cap and the tip force is
    # effort x cap, insensitive to millimetre motion; the channel effort tracks the goal (k_effort /s) between the
    # channel floor and e_max (at the 5 % floor a saturated tip presses 3-6 N on the cap)
    mode: str = "sat"
    depth_sat: float = 0.8
    ramp: float = 2.0                          # depth units / s toward the saturated depth (no target step)
    k_effort: float = 4.0
    e_floor: float = 0.05
    e_max: float = 0.5
    F_per_effort: float = 80.0                 # N per unit effort of a saturated tip (5 % -> ~4 N), the effort's start
    over: float = 2.5                          # a tip above over x goal with its effort at the floor eases its depth


class TwistGrip:
    """Per-digit tip-force loop for a turning pinch (TwistGripSpec). Pure: the caller passes the measured tip forces,
    the torque it expects, and its slip estimate every tick; gets per-digit closure depths (shape units, the pinch's
    convention: 1 = contact, > 1 squeeze) back. Each digit's depth follows log(F_goal / F) of its own low-passed force
    (fast up, slow down, fastest while under its slip floor); a digit off the part closes slowly until it touches."""

    def __init__(self, spec: TwistGripSpec, af0: dict, dt: float):
        self.spec, self.dt = spec, float(dt)
        if spec.mu_tip is None:
            from hoigenbench.sim.contact_model import mu_load
            self.mu = mu_load
        else:
            self.mu = spec.mu_tip
        self.a0 = {f: float(v) for f, v in af0.items()}
        self.af = dict(self.a0)
        self.F = {f: None for f in af0}
        self.a_goal = {f: v + (spec.depth_sat if spec.mode == "sat" else 0.0) for f, v in self.a0.items()}
        self.ef = {f: None for f in af0}
        self.t_reflex_until = -1e9
        self.t_reflex_pending = None
        self.n_reflex = 0
        self.diag: dict = {}

    def goals(self, T: float, F_now: dict | None = None) -> tuple[dict, dict]:
        """(goal, floor) per tip (N) for the torque T (N m) at the tips' current forces (mu falls with load)."""
        s = self.spec
        out_g, out_f = {}, {}
        for f in self.af:
            Fm = max((F_now or {}).get(f) or 2.0, 0.5)
            share = T / (s.n_tips * s.radius * self.mu(Fm))
            out_f[f] = float(np.clip(s.floor_ratio * share, 0.0, s.F_max))
            out_g[f] = float(np.clip(max(s.ratio * share, s.F_min), s.F_min, s.F_max))
        return out_g, out_f

    def update(self, t: float, tips: dict, T: float, slipping: bool = False) -> dict:
        """-> per-digit depths for this tick. tips: {finger: N} (absent = no contact)."""
        s, dt = self.spec, self.dt
        if slipping and self.t_reflex_pending is None and t > self.t_reflex_until - s.reflex_s + 0.2:
            self.t_reflex_pending = t + s.reflex_latency_s
        if self.t_reflex_pending is not None and t >= self.t_reflex_pending:
            self.t_reflex_pending = None
            self.t_reflex_until = t + s.reflex_s
            self.n_reflex += 1
        T_eff = T * (s.reflex_gain if t < self.t_reflex_until else 1.0)
        k = dt / max(s.tau_F, dt)
        for f in self.af:
            raw = tips.get(f)
            if raw is None or raw < 0.3:
                self.F[f] = 0.0 if self.F[f] is None else self.F[f] + k * (float(raw or 0.0) - self.F[f])
            else:
                self.F[f] = float(raw) if self.F[f] is None else self.F[f] + k * (float(raw) - self.F[f])
        goal, floor = self.goals(T_eff, self.F)
        if s.mode == "sat":
            return self._update_sat(tips, goal, floor, T_eff)
        for f in self.af:
            F = self.F[f]
            lo, hi = self.a0[f] + s.lo_rel, self.a0[f] + s.hi_rel
            raw = tips.get(f)
            if raw is None or raw < 0.3:                     # off the part: close until it is felt again
                self.af[f] = float(min(hi, self.af[f] + s.a_lost_rate * dt))
                continue
            err = math.log(goal[f] / max(F, 0.05))
            if F < floor[f]:
                gain = s.k_floor
            elif abs(err) < s.dead:
                continue
            else:
                err -= math.copysign(s.dead, err)
                gain = s.k_up if err > 0 else s.k_down
            step = float(np.clip(gain * dt * err * max(self.af[f], 0.5), -s.rate_max * dt, s.rate_max * dt))
            self.af[f] = float(np.clip(self.af[f] + step, lo, hi))
        self.diag = {"T": T_eff, "goal": {f: round(v, 2) for f, v in goal.items()},
                     "floor": {f: round(v, 2) for f, v in floor.items()},
                     "F_filt": {f: round(v or 0.0, 2) for f, v in self.F.items()},
                     "af": {f: round(v, 3) for f, v in self.af.items()}, "reflexes": self.n_reflex}
        return dict(self.af)

    def _update_sat(self, tips: dict, goal: dict, floor: dict, T_eff: float) -> dict:
        s, dt = self.spec, self.dt
        for f in self.af:
            if self.ef[f] is None:
                self.ef[f] = float(np.clip(goal[f] / s.F_per_effort, s.e_floor, s.e_max))
            F = self.F[f]
            raw = tips.get(f)
            hi = self.a0[f] + s.depth_sat + 0.5
            if raw is None or raw < 0.3:                     # off the part: deepen (bounded) until it is felt again
                self.a_goal[f] = min(hi, self.a_goal[f] + s.a_lost_rate * dt)
            else:
                err = math.log(goal[f] / max(F, 0.05))
                if F < floor[f]:
                    err = max(err, 0.5)
                if abs(err) >= s.dead:
                    err -= math.copysign(s.dead, err)
                    self.ef[f] = float(np.clip(self.ef[f] * math.exp(s.k_effort * dt * err), s.e_floor, s.e_max))
                if self.ef[f] <= s.e_floor + 1e-9 and F > s.over * goal[f]:
                    self.a_goal[f] = max(self.a0[f] - 0.2, self.a_goal[f] - 0.3 * dt)   # the floor presses too hard
            d = float(np.clip(self.a_goal[f] - self.af[f], -s.ramp * dt, s.ramp * dt))
            self.af[f] = float(min(hi, self.af[f] + d))
        self.diag = {"T": T_eff, "mode": "sat", "goal": {f: round(v, 2) for f, v in goal.items()},
                     "floor": {f: round(v, 2) for f, v in floor.items()},
                     "F_filt": {f: round(v or 0.0, 2) for f, v in self.F.items()},
                     "af": {f: round(v, 3) for f, v in self.af.items()},
                     "ef": {f: round(v, 3) for f, v in self.ef.items()}, "reflexes": self.n_reflex}
        return dict(self.af)

    def efforts(self) -> dict | None:
        """Per-digit grip channel efforts (mode "sat"), None in mode "depth" (the caller sets a cap with headroom)."""
        if self.spec.mode != "sat" or any(v is None for v in self.ef.values()):
            return None
        return dict(self.ef)
