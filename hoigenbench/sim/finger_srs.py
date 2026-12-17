"""Hand v4 (OPT-IN, body option ``fingers: v4``; 2026-11-26): force-dependent
stiffness of a finger flexor that works at its force cap.

The artefact it corrects. A grip is commanded as a flexion target past the contact plus a grip effort e that scales
the flexor's cap (body.Actuation). Once the servo's demand exceeds the cap the actuator is a constant torque e x cap:
zero stiffness and zero damping against anything that pries the finger open, at every effort. A held handle is then
kept from turning by friction alone, which is why holds were only stable when squeezed far harder than the load needs.
A human finger is the opposite: its joint stiffness rises with the torque it exerts.

The law (per hand flexor actuator with a grip channel, flexion side only):
    saturated (servo demand > e x cap):  q_ref = max(q_ref, q)           (closing further is free: the squeeze follows
                                                                          the object, as before)
        cap' = min(cap_full, e x cap + K (q_ref - q)+ + kv (-qdot)+),    K = min(K_PER_NM x e x cap, kp)
    not saturated, or the effort was lowered:  q_ref = q, cap' = e x cap (the servo's own kp and kv act, as before)
so a finger pushed open by dq resists with K dq more torque, never above the full-effort cap (cap_full = the cap at
e = 1 with the same angle / velocity factors: the hand is never stronger than before), and never stiffer than the
unsaturated servo at the same stiffness channel (K <= kp). Nothing is added to the skin or the object: the torque is
the actuator's own, through its force range.

Source for K_PER_NM (opened): Milner & Franklin, IEEE Trans Biomed Eng 45:1363 (1998), Table IV (index finger, n = 5,
20 % MVC): net joint torque / single-joint stiffness MCP 0.80 N m / 7.25 N m/rad, 0.52 / 3.37; PIP 0.37 / 1.48,
0.36 / 2.48, i.e. 4.0-9.1 rad^-1 per N m where the flexors carry the load. 5 rad^-1 is the low-middle of that span.
The ratchet (q_ref follows flexion, holds against extension while the command stands) is a MODEL CHOICE: a person who
holds a tool keeps its posture against a load (reflex + voluntary), which a leaky reference would not.
"""
from __future__ import annotations

import numpy as np

K_PER_NM = 5.0          # rad^-1: joint stiffness per N m of flexor torque ([MF98] Table IV: 4.0-9.1)


class FingerSRS:
    """State and law for the actuators `idx` (indices into the first nu actuators)."""

    def __init__(self, idx: np.ndarray):
        self.idx = np.asarray(idx, int)
        self.q_ref = np.full(len(self.idx), np.nan)
        self.e_last = np.full(len(self.idx), np.nan)
        self.t_last = -1.0

    def caps(self, model, data, hi_e: np.ndarray, hi_full: np.ndarray, effort: np.ndarray) -> np.ndarray:
        """The flexion caps (len(idx)) for this step. hi_e / hi_full: the commanded-effort and full-effort caps of
        `idx` (angle / velocity factors applied); effort: their grip efforts."""
        i = self.idx
        q, v = data.actuator_length[i], data.actuator_velocity[i]
        kp, kv = model.actuator_gainprm[i, 0], -model.actuator_biasprm[i, 2]
        if data.time < self.t_last or np.isnan(self.q_ref).any():      # reset / first step
            self.q_ref, self.e_last = q.copy(), effort.copy()
        self.t_last = float(data.time)
        demand = kp * (data.ctrl[i] - q) - kv * v + model.actuator_biasprm[i, 0]
        sat = (demand > hi_e) & (effort >= self.e_last - 1e-9)
        self.q_ref = np.where(sat, np.maximum(self.q_ref, q), q)
        self.e_last = effort.copy()
        K = np.minimum(K_PER_NM * hi_e, kp)
        extra = K * np.maximum(self.q_ref - q, 0.0) + kv * np.maximum(-v, 0.0)
        return np.where(sat, np.minimum(np.maximum(hi_full, hi_e), hi_e + extra), hi_e)
