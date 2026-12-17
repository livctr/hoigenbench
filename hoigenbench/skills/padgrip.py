"""Pad-force grip regulation for a two-sided pinch (2026-11-24). Opt-in: nothing uses it unless asked.

Two regulators:
  sides=False (the first form): two "virtual apertures" of the shape. It moves the FINGERS only when the shape
      closes with the fingers alone (PulpShape: the thumb is nearly a fixed anvil), so on a seated object the thumb
      stays at ~1 N while the fingers reach 10 N (10 N sideways on the plug, the jam).
  sides=True: one force loop PER SIDE. Each side's joint targets move along that side's own press direction
      dq = Kp^-1 J_pad^T u (u = the line between the two sides' measured contact points, J_pad = that pad's
      Jacobian on its own joints): the joint-torque pattern that presses the pad along the pinch line and nothing
      else, scaled by an integrator on (N* - that side's measured normal force). Both sides reach the same N*
      along one line: no net force and no net moment on the object.

What it is: a closed loop on the MEASURED normal force of each side of a pinch (the thumb's links / the opposing
fingers' links on the object, from obs["contacts"]). It only writes finger joint targets (the shape's own postures at
two "virtual apertures", one for the thumb and one for the fingers): no force on any object, no weld, no assist.

  squeeze  s (m of aperture): ds/dt = k (N* - mean(N_thumb, N_fingers)), fast to close, slow to open
  balance  b (m): the thumb opens and the fingers close (or the reverse) by b while one side presses harder than the
           other (dead band, leak): the squeeze stays a pure internal force (an offset squeeze on a seated plug jams it:
           hair_dryer probe: withdrawal 15.9 N balanced, 22-38 N unbalanced)
  target   N* = clip(margin x L / (2 mu), N_min, N_max) per side, with the load L = m |g + a| + load(ctx):
           a = the plan's acceleration (anticipation) or, without one, the object's measured acceleration; `load` = the
           plan's expected extra tangential load (a pull). Grip force rises IN PARALLEL with the load (grip-load
           coupling, Johansson & Westling 1984) through a feed-forward (dN* / stiffness) ahead of the feedback.
  reflex   the object moving > slip_mm in the hand frame within 0.1 s: N* x reflex_gain for reflex_s after a 70 ms
           latency (Johansson & Westling 1987).

Human ranges (chosen defaults): N_min 1.5 N (light objects are held with a few newtons), margin 1.6 (precision-grip
safety margins 1.3-2), N_max 40 N per pad (maximal tip pinch 45-65 N, key pinch 70-100 N: Mathiowetz 1985 norms), so a
plan cannot ask for a superhuman pinch through this loop.

Use: PadHold (a Skill: close on the object, then hold it with the loop until told to stop) or PadForceGrip inside a
skill's own hand code (PinchPickPlace(pad_grip=...) in reference/_lib/pickplace.py).
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from . import _b2util as U
from .context import Skill, SkillContext, Status
from .reach import commanded, grip_effort, write

_G = np.array([0.0, 0.0, 9.81])


def pad_forces(ctx: SkillContext, side: str, obj: str) -> dict:
    """The pinch's two sides on `obj`: {"thumb": N, "fingers": N, "pulp": share of that force carried by the pad
    (pulp) geoms, "palm": N on the palm / other hand links, "by": {link: N}}. Normal forces, measured."""
    S = U.SIDE_LINK[side] + "Hand"
    out = {"thumb": 0.0, "fingers": 0.0, "palm": 0.0, "by": {}, "pt_thumb": None, "pt_fingers": None}
    pulp = 0.0
    acc = {"thumb": np.zeros(3), "fingers": np.zeros(3)}
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b != obj or not a.startswith(S):
                continue
            f = float(c["force"])
            out["by"][a] = out["by"].get(a, 0.0) + f
            rest = a[len(S):]
            if rest.startswith("Thumb"):
                out["thumb"] += f
                acc["thumb"] += f * np.asarray(c.get("point", np.zeros(3)), float)
            elif rest.startswith(("Index", "Middle", "Ring", "Pinky", "Little")):
                out["fingers"] += f
                acc["fingers"] += f * np.asarray(c.get("point", np.zeros(3)), float)
            else:
                out["palm"] += f
                continue
            if rest.endswith("_pad"):
                pulp += f
    tot = out["thumb"] + out["fingers"]
    for k_ in ("thumb", "fingers"):            # force-weighted contact point of each side (world), None = no contact
        if out[k_] > 1e-6:
            out["pt_" + k_] = acc[k_] / out[k_]
    # body v4 merges the pad geoms into their link's entity (no "..._pad" entity in obs["contacts"]): the pulp share
    # cannot be read there and is reported as -1 (unknown), not 0
    has_pad = any(n.endswith("_pad") for n in ctx.info.get("link_names", ()))
    out["pulp"] = (pulp / tot if tot > 1e-6 else 0.0) if has_pad else -1.0
    return out


_THUMB_J = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
_FING = ("index", "middle", "ring", "little")
_PAD = {"thumb": "Thumb3_pad", "index": "Index4_pad", "middle": "Middle4_pad", "ring": "Ring4_pad", "little": "Pinky4_pad"}


def pad_centres(ctx: SkillContext, side: str, fingers: int = 1) -> tuple:
    """MEASURED pad centres (world): (thumb pad, [opposing finger pads]); FK of obs on the policy's private copy."""
    k, S = ctx.kin, U.SIDE_LINK[side] + "Hand"
    k.sync(ctx.obs["mj_qpos"])
    return (np.asarray(k.body_pose(S + _PAD["thumb"]).p, float),
            [np.asarray(k.body_pose(S + _PAD[f]).p, float) for f in _FING[:fingers]])


def thumb_pad(side: str) -> Callable:
    """point(ctx) for a closed-loop reach (CartPath(point=...)): the measured thumb pad centre."""
    return lambda c: pad_centres(c, side, 1)[0]


def press_dirs(ctx: SkillContext, side: str, fingers: int, u, stiff: float = 1.0, pT=None, pF=None) -> tuple:
    """Per-side press directions at the MEASURED posture: ({actuator: rad per N} thumb, same for the fingers). A
    side's targets moved by N x its direction ask its position servos for the joint torques J_pad^T (N u) (thumb;
    -N u shared by the opposing fingers): the pad pressing N along the unit pinch line u (thumb -> fingers, world),
    with no tangential part. kp from info["kp"] x the hand's stiffness channel; a curl tendon (PIP + c DIP) takes the
    least-squares tendon force for its two joint torques. pT / pF: each side's measured contact point (world; default
    the pad centre): the Jacobian is taken there (a phalanx lying on a short face is loaded ahead of its pad centre)."""
    k, S = ctx.kin, U.SIDE_LINK[side] + "Hand"
    m, d = k.m, k.d
    k.sync(ctx.obs["mj_qpos"])
    kp = np.asarray(ctx.info["kp"], float) * max(float(stiff), 0.4)
    u = np.asarray(u, float)
    jac = np.zeros((3, m.nv))

    def side_dir(pad, names, F, pt=None):
        b = m.body(S + pad).id
        k.mj.mj_jac(m, d, jac, None, np.asarray(d.xpos[b] if pt is None else pt, float), b)
        tau, out = jac.T @ F, {}
        for n in names:
            i = k.index.get(n)
            if i is None or kp[i] <= 1e-9:
                continue
            if k.dadr[i] >= 0:
                out[n] = float(tau[k.dadr[i]] / kp[i])
            elif n in k.curl:
                qa, qb, c = k.curl[n]
                da, db = (int(m.jnt_dofadr[int(np.where(m.jnt_qposadr == q_)[0][0])]) for q_ in (qa, qb))
                out[n] = float((tau[da] + c * tau[db]) / (1.0 + c * c) / kp[i])
        return out
    dq_t = side_dir(_PAD["thumb"], [f"{side}_{j}" for j in _THUMB_J], u, pT)
    dq_f = {}
    for f in _FING[:fingers]:
        dq_f.update(side_dir(_PAD[f], [f"{side}_{f}_mcp_flex", f"{side}_{f}_curl"], -u / max(fingers, 1),
                             pF if fingers == 1 else None))
    return dq_t, dq_f


class PadForceGrip:
    """See the module docstring. shape: any pinch shape with q(w, fingers) -> hand joint targets (PulpShape,
    PinchShape, FlatPinchShape); w_contact: the commanded aperture at which the pads met the object (reset())."""

    def __init__(self, side: str, obj: str, shape, *, fingers: int = 1, mass_kg: float | None = None, mu: float = 1.0,
                 margin: float = 1.6, N_min: float = 1.5, N_max: float = 40.0, N_hold: float | None = None,
                 load: float | Callable | None = None, a_planned: Callable | None = None, k: float = 6e-3,
                 rate_close: float = 0.06, rate_open: float = 0.01, squeeze_max: float = 0.02, open_max: float = 0.004,
                 k_bal: float = 3e-3, bal_max: float = 0.004, bal_dead: float = 0.15, tau_F: float = 0.03,
                 stiffness: float = 2500.0, slip_mm: float = 1.5, reflex_gain: float = 1.5, reflex_s: float = 0.4,
                 stiff: float | None = None, mark_dt: float = 0.2, name: str = "pad_grip", lever: float = 0.0,
                 pad_d: float = 0.008, sides: bool = False, k_i: float = 10.0, rate_N: float = 80.0,
                 N_cmd_max: float = 90.0, effort: float | None = 1.0):
        # effort: the pinching digits' grip effort, written every tick in apply() (None: inherit; an idle hand
        # is left at 0.1 by the executor, which caps the force loop at a tenth of the fingers' strength)
        self.effort = effort
        # sides: one force loop per side along that side's press direction (module docstring). k_i (1/s): the
        # integrator on (N* - N_side), in newtons of commanded pad force; rate_N (N/s): its rate limit (a pinch force
        # rises over ~0.2-0.3 s); N_cmd_max: cap of the commanded press (the servo model's newtons, not the measured)
        self.sides, self.k_i, self.rate_N, self.N_cmd_max = bool(sides), float(k_i), float(rate_N), float(N_cmd_max)
        self.N_seek = 3.0
        # lever (m): how far the object's centre of mass lies from the pinch (a fork held by its handle end): the pads
        # also carry the moment L x lever over their contact patch (pad_d m across), so N* gets + L lever / pad_d
        self.lever, self.pad_d = float(lever), float(pad_d)
        self.side, self.obj, self.shape, self.nf = side, obj, shape, int(fingers)
        self.mass, self.mu, self.margin = mass_kg, float(mu), float(margin)
        self.N_min, self.N_max, self.N_hold = float(N_min), float(N_max), N_hold
        self.load, self.a_planned = load, a_planned
        self.k, self.rate_close, self.rate_open = k, rate_close, rate_open
        self.squeeze_max, self.open_max = squeeze_max, open_max
        self.k_bal, self.bal_max, self.bal_dead = k_bal, bal_max, bal_dead
        self.tau_F, self.stiffness = tau_F, stiffness
        self.slip_mm, self.reflex_gain, self.reflex_s = slip_mm, reflex_gain, reflex_s
        self.stiff, self.mark_dt, self.name = stiff, mark_dt, name
        self.w0 = None
        self.trace: list[tuple] = []          # (t, N*, N_thumb, N_fingers, s, b, pulp share): dev read-out
        self.peak = {"thumb": 0.0, "fingers": 0.0}
        self.n_reflex = 0

    # ---- state ---------------------------------------------------------------------------------------------------
    def reset(self, ctx: SkillContext, w_contact: float, b0: float = 0.0, q_contact: dict | None = None) -> None:
        """w_contact: the commanded aperture at contact; b0: the sides' offset then (thumb at w_contact + b0, fingers at
        w_contact - b0: a guarded close that stopped each side at its own touch). sides=True: q_contact = the hand
        targets at contact (default: the shape at those apertures); the loops press from there."""
        self.w0, self.s, self.b, self.b0 = float(w_contact), 0.0, float(b0), float(b0)
        if self.sides:
            if q_contact is None:
                qt, qf = self.shape.q(self.w0 + self.b0, self.nf), self.shape.q(self.w0 - self.b0, self.nf)
                q_contact = {n: (qt[n] if "thumb" in n else v) for n, v in qf.items()}
            self.qc, self.Nc, self._u = dict(q_contact), {"thumb": 0.0, "fingers": 0.0}, None
        self.Ft = self.Ff = None
        self.Nff = None
        self._v = self._a = None
        self._hist: list = []
        self._t_pending, self._t_until, self._t_mark = None, -1e9, -1e9
        if self.mass is None:
            try:
                self.mass = float(ctx.scene.obj(self.obj).mass)
            except Exception:
                self.mass = 0.0
        lo = getattr(self.shape, "w_real", None)
        self.w_lo = float(lo[0]) if lo is not None else 0.003

    def _accel(self, ctx: SkillContext) -> np.ndarray:
        if self.a_planned is not None:
            return np.asarray(self.a_planned(ctx), float)
        o = ctx.scene.obj(self.obj)
        v = np.asarray(getattr(o, "vel", np.zeros(6)), float)[:3]
        if self._v is None:
            self._v, self._a = v.copy(), np.zeros(3)
        a = (v - self._v) / max(ctx.dt, 1e-6)
        self._v = v.copy()
        al = ctx.dt / (0.05 + ctx.dt)
        self._a = self._a + al * (np.clip(a, -30.0, 30.0) - self._a)
        return self._a

    def _reflex(self, ctx: SkillContext) -> bool:
        t = ctx.t
        p_h, R_h = U.hand_pose(ctx, self.side)
        p_o, _ = U.object_pose(ctx, self.obj)
        rel = R_h.T @ (p_o - p_h)
        self._hist.append((t, rel))
        while self._hist and self._hist[0][0] < t - 0.1 - 1e-9:
            self._hist.pop(0)
        slip = len(self._hist) >= 3 and float(np.linalg.norm(rel - self._hist[0][1])) * 1e3 > self.slip_mm
        if slip and self._t_pending is None and t > self._t_until - self.reflex_s + 0.25:
            self._t_pending = t + 0.07
        if self._t_pending is not None and t >= self._t_pending:
            self._t_pending, self._t_until = None, t + self.reflex_s
            self.n_reflex += 1
        return t < self._t_until

    def target(self, ctx: SkillContext) -> float:
        """N per side for the present load (see the module docstring)."""
        if self.N_hold is not None:
            base = float(self.N_hold(ctx) if callable(self.N_hold) else self.N_hold)
        else:
            L = float(self.mass or 0.0) * float(np.linalg.norm(_G + self._accel(ctx)))
            if self.load is not None:
                L += float(self.load(ctx) if callable(self.load) else self.load)
            base = self.margin * (L / (2.0 * self.mu) + (L * self.lever / self.pad_d if self.lever else 0.0))
        if self.slip_mm and self._reflex(ctx):
            base *= self.reflex_gain
        return float(np.clip(base, self.N_min, self.N_max))

    # ---- the loop ------------------------------------------------------------------------------------------------
    def update(self, ctx: SkillContext) -> dict:
        """One control tick: measure, regulate, return the hand joint targets (the caller writes them)."""
        assert self.w0 is not None, "PadForceGrip.reset(ctx, w_contact) first"
        dt = ctx.dt
        pf = pad_forces(ctx, self.side, self.obj)
        al = dt / (self.tau_F + dt)
        self.Ft = pf["thumb"] if self.Ft is None else self.Ft + al * (pf["thumb"] - self.Ft)
        self.Ff = pf["fingers"] if self.Ff is None else self.Ff + al * (pf["fingers"] - self.Ff)
        self.peak["thumb"], self.peak["fingers"] = max(self.peak["thumb"], pf["thumb"]), max(self.peak["fingers"], pf["fingers"])
        N = self.target(ctx)
        if self.sides:
            return self._update_sides(ctx, pf, N)
        # feed-forward: the target's change, through the pinch's stiffness (parallel grip-load coupling)
        ff = 0.0 if self.Nff is None else (N - self.Nff) / max(self.stiffness, 1.0)
        self.Nff = N
        ds = float(np.clip(self.k * (N - 0.5 * (self.Ft + self.Ff)), -self.rate_open, self.rate_close)) * dt
        self.s = float(np.clip(self.s + ds + max(ff, 0.0), -self.open_max, self.squeeze_max))
        # balance: the harder-pressing side yields, the other follows (dead band as a share of the target; leak)
        e = self.Ft - self.Ff
        dead = self.bal_dead * max(N, self.N_min)
        e = 0.0 if abs(e) <= dead else e - math.copysign(dead, e)
        self.b = float(np.clip(self.b0 + (self.b - self.b0) * (1.0 - 0.2 * dt) + np.clip(self.k_bal * e, -0.02, 0.02) * dt, self.b0 - self.bal_max, self.b0 + self.bal_max))
        wt = max(self.w0 - self.s + self.b, self.w_lo)
        wf = max(self.w0 - self.s - self.b, self.w_lo)
        qt, qf = self.shape.q(wt, self.nf), self.shape.q(wf, self.nf)
        q = {n: (qt[n] if "thumb" in n else v) for n, v in qf.items()}
        self.last = {"N": N, "thumb": pf["thumb"], "fingers": pf["fingers"], "pulp": pf["pulp"], "s": self.s, "b": self.b}
        self.trace.append((ctx.t, N, pf["thumb"], pf["fingers"], self.s, self.b, pf["pulp"]))
        if self.mark_dt and ctx.t - self._t_mark >= self.mark_dt:
            self._t_mark = ctx.t
            ctx.mark(skill=self.name, event="grip", N=round(N, 1), thumb=round(pf["thumb"], 1),
                     fingers=round(pf["fingers"], 1), pulp=round(pf["pulp"], 2), s_mm=round(self.s * 1e3, 1),
                     b_mm=round(self.b * 1e3, 1), reflex=self.n_reflex)
        return q

    def _update_sides(self, ctx: SkillContext, pf: dict, N: float) -> dict:
        dt = ctx.dt
        pT, pFs = pad_centres(ctx, self.side, self.nf)
        a, b = pf["pt_thumb"], pf["pt_fingers"]
        # the pinch line: between the two sides' measured contact points (the pad centres until both touch), low-passed
        u = (b - a) if (a is not None and b is not None) else (np.mean(pFs, 0) - pT)
        u = u / (np.linalg.norm(u) + 1e-9)
        self._u = u if self._u is None else self._u + (dt / (0.1 + dt)) * (u - self._u)
        self._u = self._u / (np.linalg.norm(self._u) + 1e-9)
        dq_t, dq_f = press_dirs(ctx, self.side, self.nf, self._u, stiff=self.stiff if self.stiff is not None else 1.0,
                                 pT=a, pF=b)
        # feed-forward of the target's change (parallel grip-load coupling) + the integrator, per side
        ff = 0.0 if self.Nff is None else N - self.Nff
        self.Nff = N
        for k_, meas in (("thumb", self.Ft), ("fingers", self.Ff)):
            dN = float(np.clip(self.k_i * (N - meas), -self.rate_N, self.rate_N)) * dt
            # no wind-up in the air: a side that touches nothing only seeks with N_seek newtons of commanded press
            # (d4: both pads missed the plug and the commands ran to the 90 N cap)
            cap = self.N_cmd_max if meas > 0.05 else min(self.N_seek, self.N_cmd_max)
            self.Nc[k_] = float(np.clip(self.Nc[k_] + dN + ff, 0.0, max(cap, 0.0)))
        q = dict(self.qc)
        for n, g in dq_t.items():
            if n in q:
                q[n] += self.Nc["thumb"] * g
        for n, g in dq_f.items():
            if n in q:
                q[n] += self.Nc["fingers"] * g
        # where each side's contact sits on its pad: mm from the pad centre (pulp contact = a few mm; the round tip
        # of the distal capsule is ~10 mm ahead of it). -1 = that side is not in contact
        off = [(-1.0 if c_ is None else float(np.linalg.norm(c_ - p_)) * 1e3) for c_, p_ in ((a, pT), (b, np.mean(pFs, 0)))]
        self.last = {"N": N, "thumb": pf["thumb"], "fingers": pf["fingers"], "pulp": pf["pulp"], "s": self.Nc["thumb"],
                     "b": self.Nc["fingers"], "off_t": off[0], "off_f": off[1], "u": self._u.copy()}
        self.trace.append((ctx.t, N, pf["thumb"], pf["fingers"], self.Nc["thumb"], self.Nc["fingers"], off[0], off[1]))
        if self.mark_dt and ctx.t - self._t_mark >= self.mark_dt:
            self._t_mark = ctx.t
            ctx.mark(skill=self.name, event="grip", N=round(N, 1), thumb=round(pf["thumb"], 1),
                     fingers=round(pf["fingers"], 1), pulp=round(pf["pulp"], 2), s_mm=round(self.Nc["thumb"], 1),
                     b_mm=round(self.Nc["fingers"], 1), cmd_t=round(self.Nc["thumb"], 1), cmd_f=round(self.Nc["fingers"], 1),
                     off_t=round(off[0], 1), off_f=round(off[1], 1), reflex=self.n_reflex)
        return q

    def apply(self, ctx: SkillContext) -> dict:
        q = self.update(ctx)
        write(ctx, q)
        grip_effort(ctx, self.side, self.effort, ("thumb", "index", "middle", "ring")[:1 + self.nf])
        if self.stiff is not None:
            ctx.cmd.stiff(f"{self.side}_hand", self.stiff)
        return q


def held_key(side: str, obj: str) -> str:
    return f"padgrip_{side}_{obj}"


def held(side: str, obj: str) -> Callable:
    """Predicate for Step(when=...): PadHold has closed on the object and both sides carry their target."""
    return lambda c: bool((c.blackboard.get(held_key(side, obj)) or {}).get("held"))


class PadHold(Skill):
    """Close a pinch shape on `obj` and hold it with PadForceGrip until `hold_until(ctx)` (claims the hand only; the
    arm moves in another lane). Close: from the hand's present command to the shape at w_open (T_open), then each
    SIDE closes at v_close until it touches (>= touch_N) and waits there for the other (a guarded close: on a seated
    plug the first side to arrive otherwise pressed 76 N before the second touched), then the loop. ctx.blackboard[held_key(side,
    obj)] = {"held": True, "grip": the regulator} once both sides hold >= 0.8 N* for 0.15 s (padgrip.held(...) is the
    Step(when=...) predicate for the movement that loads the grip). Marks: closed, grip (every mark_dt), end."""
    name = "pad_hold"

    def __init__(self, side: str, obj: str, shape, w: float, *, fingers: int = 1, w_open: float | None = None,
                 T_open: float = 0.25, v_close: float = 0.06, touch_N: float = 0.3, hold_until: Callable | None = None,
                 timeout_s: float = 60.0, name: str | None = None, sides: bool | None = None, open_t: float = 0.003,
                 open_f: float | None = None, travel: float = 0.012, close_when: Callable | None = None, **grip_kw):
        # close_when(ctx): the hand keeps its open shape until this is true (start PadHold with the reach's last
        # stretch, so the hand lane holds the open hand while the arm closes in on the measured object)
        self.close_when = close_when
        # sides (default: on when the shape has close_step, i.e. PulpShape): the hand opens to shape.q_open(w, open_t,
        # open_f) (open_f default w_open - w), each side then closes along the pinch line until it touches (at most
        # `travel` m past its nominal touch), and the hold runs one force loop per side
        self.sides = hasattr(shape, "close_step") if sides is None else bool(sides)
        grip_kw.setdefault("sides", self.sides)
        self.open_t, self.open_f, self.travel = float(open_t), open_f, float(travel)
        self.side, self.obj, self.shape, self.w, self.nf = side, obj, shape, float(w), int(fingers)
        self.w_open = float(w_open) if w_open is not None else self.w + 0.02
        self.T_open, self.v_close, self.touch_N, self.hold_until = T_open, v_close, touch_N, hold_until
        self.grip = PadForceGrip(side, obj, shape, fingers=fingers, **grip_kw)
        self.claims = (f"{side}_hand",)
        self.timeout_s = timeout_s
        if name:
            self.name = name

    def start(self, ctx: SkillContext) -> None:
        self.q_open = self.shape.q(self.w_open, self.nf)
        if self.sides and hasattr(self.shape, "close_step"):
            of = self.open_f if self.open_f is not None else self.w_open - self.w
            self.x = self.shape.x_open(self.w, self.open_t, of)
            self.q_open = self.shape.q_of(self.x, self.nf)
            self.d_t, self.d_f, self.d_max = 0.0, 0.0, (self.open_t + self.travel, of + self.travel)
        self.q0 = commanded(ctx, list(self.q_open))
        self.t0, self.phase, self.ap, self._ok_t = ctx.t, "open", self.w_open, None
        self.ap_t = self.ap_f = self.w_open
        ctx.blackboard[held_key(self.side, self.obj)] = {"held": False, "grip": self.grip}

    def step(self, ctx: SkillContext) -> Status:
        from .motion import minjerk
        t = ctx.t
        if self.grip.stiff is not None:
            ctx.cmd.stiff(f"{self.side}_hand", self.grip.stiff)
        if self.phase == "open":
            u = minjerk(min(1.0, (t - self.t0) / max(self.T_open, 1e-3)))
            write(ctx, {n: self.q0[n] + u * (self.q_open[n] - self.q0[n]) for n in self.q_open})
            if u >= 1.0 and (self.close_when is None or self.close_when(ctx)):
                self.phase = "close"
        elif self.phase == "close" and self.sides and hasattr(self, "x"):
            pf = pad_forces(ctx, self.side, self.obj)
            tt, tf = pf["thumb"] >= self.touch_N, pf["fingers"] >= self.touch_N
            end = self.d_t >= self.d_max[0] and self.d_f >= self.d_max[1]
            if (tt and tf) or end:
                self.grip.reset(ctx, self.w, q_contact=self.shape.q_of(self.x, self.nf))
                self.phase = "hold"
                ctx.mark(skill=self.name, event="closed", thumb=round(pf["thumb"], 1), fingers=round(pf["fingers"], 1),
                         d_t_mm=round(self.d_t * 1e3, 1), d_f_mm=round(self.d_f * 1e3, 1), both=bool(tt and tf))
            else:
                # each side closes until ITS pad touches; a waiting side yields if the other's arrival loads it
                d = self.v_close * ctx.dt
                st = (d if self.d_t < self.d_max[0] else 0.0) if not tt else (-0.5 * d if pf["thumb"] > 3 * self.touch_N else 0.0)
                sf = (d if self.d_f < self.d_max[1] else 0.0) if not tf else (-0.5 * d if pf["fingers"] > 3 * self.touch_N else 0.0)
                self.x = self.shape.close_step(self.x, st, sf)
                self.d_t, self.d_f = self.d_t + st, self.d_f + sf
                write(ctx, self.shape.q_of(self.x, self.nf))
        elif self.phase == "close":
            pf = pad_forces(ctx, self.side, self.obj)
            lo = max(self.w - self.grip.squeeze_max, 0.003)
            tt, tf = pf["thumb"] >= self.touch_N, pf["fingers"] >= self.touch_N
            if (tt and tf) or (self.ap_t <= lo and self.ap_f <= lo):
                self.ap = 0.5 * (self.ap_t + self.ap_f)
                self.grip.reset(ctx, self.ap, b0=0.5 * (self.ap_t - self.ap_f))
                self.phase = "hold"
                ctx.mark(skill=self.name, event="closed", w_mm=round(self.ap * 1e3, 1), thumb=round(pf["thumb"], 1),
                         fingers=round(pf["fingers"], 1), b0_mm=round(self.grip.b0 * 1e3, 1))
            else:
                # the waiting side yields if the other's arrival loads it past 3 x touch_N (stays a light touch)
                d = self.v_close * ctx.dt
                self.ap_t = max(self.ap_t - d, lo) if not tt else (self.ap_t + 0.5 * d if pf["thumb"] > 3 * self.touch_N else self.ap_t)
                self.ap_f = max(self.ap_f - d, lo) if not tf else (self.ap_f + 0.5 * d if pf["fingers"] > 3 * self.touch_N else self.ap_f)
                qt, qf = self.shape.q(self.ap_t, self.nf), self.shape.q(self.ap_f, self.nf)
                write(ctx, {n: (qt[n] if "thumb" in n else v) for n, v in qf.items()})
        if self.phase == "hold":
            self.grip.apply(ctx)
            g = self.grip.last
            ok = min(g["thumb"], g["fingers"]) >= 0.8 * g["N"]
            self._ok_t = (self._ok_t if self._ok_t is not None else t) if ok else None
            st = ctx.blackboard[held_key(self.side, self.obj)]
            if not st["held"] and self._ok_t is not None and t - self._ok_t >= 0.15:
                st["held"] = True
                ctx.mark(skill=self.name, event="held", N=round(g["N"], 1), thumb=round(g["thumb"], 1),
                         fingers=round(g["fingers"], 1), pulp=round(g["pulp"], 2))
            if self.hold_until is not None and self.hold_until(ctx):
                ctx.mark(skill=self.name, event="end", peak_thumb=round(self.grip.peak["thumb"], 1),
                         peak_fingers=round(self.grip.peak["fingers"], 1), reflex=self.grip.n_reflex)
                return Status.DONE
        return Status.RUNNING
