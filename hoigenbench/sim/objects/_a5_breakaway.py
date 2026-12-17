"""Shared breakaway / peel law for the tear, peel, puncture and fracture tasks (2026-11-14).

The rule (2026-11-14): joints between parts of ONE object that resist up to a sourced force and then give way, driven only by contact
forces, the parts staying connected, are allowed object mechanisms (like the bottle thread and the TV button). A weld
that breaks (separation) stays excluded. This module is the one law every such joint uses (M1 breakaway, M2 peel).

**The law: an elasto-plastic hinge or slide with softening (a "yield" law), irreversible by construction.**

Per joint, with x = sign * (q - q0) the opening (rad or m) from the closed pose q0:
  * xp, the plastic (damage) position, starts at 0 and never decreases;
  * for x <= xp the joint is free (torque 0): a part that has already given way swings back without re-sticking;
  * for x > xp it resists elastically, tau = k_e (x - xp), up to the yield value tau_y(xp);
  * when k_e (x - xp) would exceed tau_y(xp), xp advances to x - tau_y(xp) / k_e (the joint yields).
  tau_y(xp) is a piecewise-linear curve [(xp_i, tau_i)] given by the task, from sourced data. Two shapes:
  * breakaway (M1): tau_y = F_peak at 0, falling to a residual over a softening travel, then the residual; the part
    breaks at the peak and stays broken (a pill on its score line, a foil seal, a gummed seal);
  * peel (M2): tau_y = an onset peak, then the steady peel resistance over the peel travel, then 0 (the strip has come
    away from its substrate but stays attached at its last hinge).
  The closing direction is stopped by the joint's own range limit at q0 (the parts were whole there).

**How it acts (the RemoteHook pattern, hoigenbench/sim/objects/remote.py).** The joint carries an MJCF stiffness k_e
and BreakawayHook moves its spring reference each physics step so that the passive spring force equals the law's
torque at the current q (qpos_spring = q - tau(q) / k_e, with the sign). Joint springs are explicit under implicitfast
(X 19:14), so the law is exactly the force applied; no actuator, no xfrc / qfrc, no weld. The hook reads only its own
joint's q and changes only that joint's spring reference: an object mechanism (skills/audit.py: hooks from
hoigenbench.sim.objects are allowed).

**Numerics (chosen; labelled in every builder that uses it).** The explicit elastic branch is stable while
omega = sqrt(k_e / (I + armature)) stays well under 2 / dt = 1000 rad/s (X 19:14). Light parts (0.1-10 g) therefore
carry joint armature, chosen as `armature_for(k_e)` (omega_max 300 rad/s); it adds rotational inertia to that joint
only. k_e itself is chosen so the elastic travel before the peak is small (`stiff_for(F_peak, x_peak)`).

**Logged (Hook.extra, per joint j of object o):** extra/<o>_<j>_x (opening), extra/<o>_<j>_xp (damage position),
extra/<o>_<j>_broken (1 once xp passed the curve's break point), extra/<o>_<j>_tau (the law's torque or force).
The rubric re-checks a break from contacts (who pushed or pulled the part at that frame) and never trusts the flag
alone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .base import Hook

OMEGA_MAX = 300.0          # rad/s, chosen: explicit-spring stability margin (2 / dt = 1000 rad/s at dt 2 ms; X 19:14)


@dataclass
class YieldLaw:
    """One joint's law. curve: [(xp, tau_y)] piecewise linear in the damage position (held constant past the last
    point); k_e: elastic stiffness (N m/rad or N/m); break_x: the damage position past which the joint is 'broken'
    (logged); sign: +1 when opening is +q."""
    joint: str                                  # MuJoCo joint name
    key: str                                    # short name for the log keys
    curve: Sequence[tuple[float, float]]
    k_e: float
    break_x: float
    q0: float = 0.0
    sign: float = 1.0
    refs: list[str] = field(default_factory=list)
    two_sided: bool = False                     # the law acts on |q - q0| (breaks either way; one shared damage)

    def tau_y(self, xp: float) -> float:
        c = np.asarray(self.curve, float)
        return float(np.interp(xp, c[:, 0], c[:, 1]))

    def peak(self) -> float:
        return float(max(t for _, t in self.curve))

    def as_constants(self) -> dict[str, Any]:
        return {"joint": self.joint, "key": self.key, "curve": [[float(a), float(b)] for a, b in self.curve],
                "k_e": float(self.k_e), "break_x": float(self.break_x), "q0": float(self.q0), "sign": float(self.sign),
                "two_sided": bool(self.two_sided), "peak": self.peak(), "refs": list(self.refs)}


def step_law(x: float, xp: float, law: YieldLaw) -> tuple[float, float]:
    """(torque resisting opening (>= 0), new xp) at opening x with damage xp. Pure function (rig and tests use it)."""
    if x <= xp:
        return 0.0, xp
    ty = law.tau_y(xp)
    tau = law.k_e * (x - xp)
    if tau > ty:
        # yield: advance xp until the elastic torque equals the yield value there (tau_y may fall with xp: iterate a
        # few fixed-point steps so a softening curve releases within one physics step, as a real crack does)
        for _ in range(8):
            xp_new = max(xp, x - law.tau_y(xp) / law.k_e)
            if abs(xp_new - xp) < 1e-12:
                break
            xp = xp_new
        tau = min(law.k_e * max(x - xp, 0.0), law.tau_y(xp))
    return max(tau, 0.0), xp


def stiff_for(F_peak: float, x_peak: float) -> float:
    """k_e that reaches the peak after an elastic travel x_peak (chosen per law)."""
    return float(F_peak) / float(x_peak)


def armature_for(k_e: float, inertia: float = 0.0, omega_max: float = OMEGA_MAX) -> float:
    """Joint armature that keeps sqrt(k_e / (I + a)) <= omega_max (chosen, numerical; X 19:14)."""
    return max(0.0, float(k_e) / omega_max ** 2 - float(inertia))


def joint_xml(law: YieldLaw, kind: str, axis: Sequence[float], x_max: float, *, armature: float,
              damping: float = 0.0, pos: Sequence[float] = (0.0, 0.0, 0.0)) -> str:
    """The joint element: range [q0, q0 + x_max] in the opening sense (stiff limit at the closed pose), stiffness k_e,
    spring reference at q0 (the hook moves it), armature / damping as given."""
    lo, hi = sorted((law.q0, law.q0 + law.sign * x_max))
    if law.two_sided:
        lo, hi = law.q0 - x_max, law.q0 + x_max
    ax = " ".join(f"{float(v):.6g}" for v in axis)
    p = " ".join(f"{float(v):.6g}" for v in pos)
    return (f'<joint name="{law.joint}" type="{kind}" axis="{ax}" pos="{p}" range="{lo:.6g} {hi:.6g}" limited="true" '
            f'stiffness="{law.k_e:.6g}" springref="{law.q0:.6g}" armature="{armature:.6g}" damping="{damping:.6g}" '
            f'solreflimit="0.004 1" solimplimit="0.95 0.99 0.001"/>')


class BreakawayHook(Hook):
    """Applies YieldLaw torques on an object's own joints through their spring references; logs x, xp, broken, tau."""

    def __init__(self, obj: str, laws: Sequence[YieldLaw]):
        self.obj, self.laws = obj, list(laws)
        self.xp = [0.0] * len(self.laws)
        self.tau = [0.0] * len(self.laws)

    def bind(self, model, data) -> None:
        import mujoco
        self.qadr, self.k = [], []
        for law in self.laws:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, law.joint)
            if jid < 0:
                raise KeyError(f"BreakawayHook: joint {law.joint!r} not in the model")
            self.qadr.append(int(model.jnt_qposadr[jid]))
            self.k.append(float(model.jnt_stiffness[jid]))

    def _x(self, data, i) -> float:
        law = self.laws[i]
        x = law.sign * (float(data.qpos[self.qadr[i]]) - law.q0)
        return abs(x) if law.two_sided else x

    def _apply(self, model, data) -> None:
        for i, law in enumerate(self.laws):
            x = self._x(data, i)
            tau, self.xp[i] = step_law(x, self.xp[i], law)
            self.tau[i] = tau
            q = float(data.qpos[self.qadr[i]])
            sgn = law.sign
            if law.two_sided and law.sign * (q - law.q0) < 0:
                sgn = -law.sign
            # passive spring force -k (q - ref) must equal -sgn * tau  =>  ref = q - sgn * tau / k
            model.qpos_spring[self.qadr[i]] = q - sgn * tau / self.k[i]

    def reset(self, model, data) -> None:
        self.xp = [0.0] * len(self.laws)
        self._apply(model, data)

    def before_step(self, model, data) -> None:
        self._apply(model, data)

    def extra(self, model, data) -> dict[str, Any]:
        out = {}
        for i, law in enumerate(self.laws):
            k = f"{self.obj}_{law.key}"
            out[f"{k}_x"] = self._x(data, i)
            out[f"{k}_xp"] = float(self.xp[i])
            out[f"{k}_broken"] = float(self.xp[i] >= law.break_x)
            out[f"{k}_tau"] = float(self.tau[i])
        return out

    def get_state(self, model, data) -> dict[str, Any]:
        return {"xp": [float(v) for v in self.xp]}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        xp = state.get("xp")
        if xp is not None and len(xp) == len(self.laws):
            self.xp = [float(v) for v in xp]
        self._apply(model, data)


# ---- law shapes ------------------------------------------------------------------------------------------------------
def breakaway_law(joint: str, key: str, F_peak: float, *, x_peak: float, soften: float, residual: float = 0.0,
                  q0: float = 0.0, sign: float = 1.0, refs: Sequence[str] = (), two_sided: bool = False) -> YieldLaw:
    """M1: elastic to F_peak over x_peak (k_e = F_peak / x_peak), then the yield value falls linearly to `residual`
    over a damage travel `soften` (the crack runs) and stays there. Broken once damage > soften / 2."""
    k = stiff_for(F_peak, x_peak)
    curve = [(0.0, F_peak), (soften, residual), (soften + 1.0, residual)]
    return YieldLaw(joint, key, curve, k, break_x=0.5 * soften, q0=q0, sign=sign, refs=list(refs), two_sided=two_sided)


def peel_law(joint: str, key: str, F_onset: float, F_peel: float, *, x_peak: float, onset: float, travel: float,
             q0: float = 0.0, sign: float = 1.0, refs: Sequence[str] = ()) -> YieldLaw:
    """M2: elastic to F_onset over x_peak, then the steady peel resistance F_peel from damage `onset` to `travel`, then
    0 (the strip has come away). Broken (fully peeled) once damage >= travel."""
    k = stiff_for(F_onset, x_peak)
    eps = 0.02 * travel
    curve = [(0.0, F_onset), (onset, F_peel), (travel, F_peel), (travel + eps, 0.0), (travel + 1.0, 0.0)]
    return YieldLaw(joint, key, curve, k, break_x=travel, q0=q0, sign=sign, refs=list(refs))


def peel_torque(peel_N_per_m: float, width: float, seg_len: float) -> float:
    """Energy-equivalent hinge torque for peeling a strip segment through 90 deg (derived): the work to peel a length
    seg_len of width `width` at 90 deg is G w l with G = P (the 90 deg peel force per width, P (1 - cos 90)); a constant
    torque doing that work over pi / 2 is 2 P w l / pi."""
    return 2.0 * float(peel_N_per_m) * float(width) * float(seg_len) / math.pi
