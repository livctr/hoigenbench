"""Velocity feed-forward for the position servos (body option ``dynamics: v3``; hoigenbench.sim.joint_dynamics).

    ff = FeedForward(model, actuation(model), control_hz)     # ff.ok: the model has dynamics v3
    ff.reset(targets0)                                         # after env.reset (no feed-forward on the first tick)
    data.ctrl[:] = ff.command(targets)                         # every policy tick, after the channels are set

A first-order position servo (closed-loop time constant tau = c / kp: dynamics v3) follows a target that moves at speed
v with a lag of tau v (~65 ms behind it; 2026-11-13: 3.7-8.5 deg on a 30 deg reach). The command sent to
the actuator is therefore the target plus tau(s) times the targets' velocity,

    ctrl = target + tau(s) v_ref + (M / kp(s)) a_ref,      tau(s) = (kv(s) + passive) / kp(s)  (<= TFF_MAX)

i.e. the position servo with velocity and acceleration references, kp (target - q) + kv (v_ref - qdot) + M a_ref (M:
the joint's diagonal of the joint-space mass matrix, segment + armature, at the current pose; tendon actuators get no
acceleration term). The references are estimated from the policy's own targets at the policy rate T = 1 / control_hz:

    v1 = (u_k - u_k-1) / T,  v0 = (u_k-1 - u_k-2) / T,
    v_ref = sign(v1) min(|v1|, K |v0|) if v1 and v0 have the same sign, else 0;   |v_ref| <= V_CAP of the joint's group
    a_ref = (v_ref - v_ref of the previous tick) / T;                               |a_ref| <= A_CAP of the group

So: a held target (the runner's settle, a policy holding its last action) gets none; a target that jumps once (a step
command) gets none on the tick of the jump nor after it (v0 or v1 is 0: no kick, the joint's step response is the
servo's own); a target moving smoothly gets its current velocity (v1 within K x the previous tick's; a sudden rise is
limited to K x the previous) and acceleration; zero-mean jitter in the targets (alternating sign) gets none.
Relaxed band (s < LEAK_S_MAX = 0.4, joint_dynamics; calibrations): there the setpoint is target + d with
d' = (w (q - target) - d) / LEAK_TAU, w = (0.4 - s) / 0.2 (1 at s = 0.2): the targets become soft intentions and a
relaxed limb settles onto whatever supports it (a relaxed joint has no fixed equilibrium). At s >= 0.4 d stays exactly
0, so the command is target + lead, unchanged.

Deterministic; its state is the last two targets, the last v_ref and d (env snapshots carry it). Under dynamics v2 (no
<custom> hgb_act_rlo/rhi/cpas) ``ok`` is False and env.step sends the targets unchanged.
"""
from __future__ import annotations

import numpy as np

from .joint_dynamics import A_CAP, LEAK_S_MAX, LEAK_TAU, S_MIN, TFF_MAX, V_CAP


K_RISE = 2.0                    # v_ref follows v1 up to K_RISE x the previous tick's velocity


class FeedForward:
    def __new__(cls, model=None, act=None, control_hz: float = 60.0):
        # a model built with impedance v4 gets FeedForwardV4 from any caller (rigs that construct FeedForward)
        if cls is FeedForward and getattr(act, "v4", False):
            cls = FeedForwardV4
        return super().__new__(cls)

    def __init__(self, model, act, control_hz: float):
        import mujoco
        self.ok = bool(getattr(act, "ok", False) and getattr(act, "gmap", False))
        self.act = act
        self.model = model
        self.T = 1.0 / float(control_hz)
        from .body import body_nu
        nb = self.nb = body_nu(model)       # the body's actuators (object actuators after them are not commanded)
        self.lo = model.actuator_ctrlrange[:nb, 0].copy()
        self.hi = model.actuator_ctrlrange[:nb, 1].copy()
        self.u1 = self.u2 = self.v1 = None
        self.dsp = None                                    # the relaxed setpoint's offset from the targets
        if self.ok:
            from .body import STIFFNESS_GROUPS
            self.vcap = np.array([V_CAP[STIFFNESS_GROUPS[g]] for g in act.group], float)
            self.acap = np.array([A_CAP[STIFFNESS_GROUPS[g]] for g in act.group], float)
            jact = model.actuator_trntype[:nb] == mujoco.mjtTrn.mjTRN_JOINT
            dof = np.where(jact, model.jnt_dofadr[np.where(jact, model.actuator_trnid[:nb, 0], 0)], 0)
            self.madr = model.M_rowadr[dof] + model.M_rownnz[dof] - 1   # the joint's diagonal in data.M (CSR rows)
            self.jact = jact

    def reset(self, targets) -> None:
        self.u1 = np.array(targets, float)
        self.u2 = self.u1.copy()
        self.v1 = np.zeros_like(self.u1)
        self.dsp = np.zeros_like(self.u1)

    def relax_weight(self) -> np.ndarray:
        """w per actuator: (LEAK_S_MAX - s) / (LEAK_S_MAX - S_MIN) of its stiffness group, clipped to [0, 1] (1 at
        s = 0.2, 0 at s >= LEAK_S_MAX = 0.4)."""
        s = np.asarray(self.act.stiffness, float)[self.act.group]
        return np.clip((LEAK_S_MAX - s) / (LEAK_S_MAX - S_MIN), 0.0, 1.0)

    def lead_time(self) -> np.ndarray:
        """tau(s) per actuator at the current stiffness channel (s), capped at TFF_MAX."""
        a = self.act
        g = np.maximum(np.asarray(a.gain, float), 1e-9)
        tau = (a.kv0 * np.sqrt(g) + a.cpas) / np.maximum(a.kp0 * g, 1e-12)
        return np.minimum(tau, TFF_MAX)

    def accel_time2(self, data) -> np.ndarray:
        """M / kp(s) (s^2) per joint actuator at the current pose (tendons 0), capped at TFF_MAX^2."""
        if data is None:
            return np.zeros_like(self.lo)
        import mujoco
        a = self.act
        kp = np.maximum(a.kp0 * np.maximum(np.asarray(a.gain, float), 1e-9), 1e-12)
        # the mass matrix from the composite inertias of the last mj_step1 (data.cinert / cdof, which env snapshots
        # restore), so a resumed run computes the same M as the original
        if isinstance(data, mujoco.MjData):
            mujoco.mj_crb(self.model, data)
        return np.where(self.jact, np.minimum(np.asarray(data.M)[self.madr] / kp, TFF_MAX ** 2), 0.0)

    def velocity(self, targets) -> np.ndarray:
        u = np.asarray(targets, float)
        v1 = (u - self.u1) / self.T
        v0 = (self.u1 - self.u2) / self.T
        same = (np.sign(v1) == np.sign(v0)) & (v1 != 0.0)
        v = np.where(same, np.sign(v1) * np.minimum(np.abs(v1), K_RISE * np.abs(v0)), 0.0)
        return np.clip(v, -self.vcap, self.vcap)

    def command(self, targets, data=None) -> np.ndarray:
        """The actuators' command for this tick's targets (and remember them). data: the MjData (its qM gives the
        acceleration term; None: velocity term only)."""
        u = np.asarray(targets, float)
        if not self.ok:
            return u.copy()
        if self.u1 is None:
            self.reset(u)
        v = self.velocity(u)
        acc = np.clip((v - self.v1) / self.T, -self.acap, self.acap)
        if data is not None:   # relaxed setpoint: offset -> w (q - u) with LEAK_TAU (stays exactly 0 while s >= 0.4)
            w = self.relax_weight()
            alpha = 1.0 - np.exp(-self.T / LEAK_TAU)
            self.dsp = self.dsp + alpha * (w * (np.asarray(data.actuator_length[:self.nb]) - u) - self.dsp)
        ctrl = np.clip(u + self.dsp + self.lead_time() * v + self.accel_time2(data) * acc, self.lo, self.hi)
        self.u2, self.u1, self.v1 = self.u1, u.copy(), v
        return ctrl

    def get_state(self) -> dict:
        return {k: None if getattr(self, k) is None else getattr(self, k).copy() for k in ("u1", "u2", "v1", "dsp")}

    def set_state(self, u1, u2, v1=None, dsp=None) -> None:
        self.u1 = np.array(u1, float)
        self.u2 = np.array(u2, float)
        self.v1 = np.zeros_like(self.u1) if v1 is None else np.array(v1, float)
        self.dsp = np.zeros_like(self.u1) if dsp is None else np.array(dsp, float)


# =====================================================================================================================
# Body option `impedance: v4` (joint_dynamics.K_V4): human joint stiffness
# plus a torque feed-forward from the body's own model, in place of MuJoCo's gravity compensation and v3's lead.
#
#     act = body.actuation(model)                     # act.v4: the model was built with impedance v4
#     ff = feedforward(model, control_hz)             # FeedForwardV4 under v4, FeedForward otherwise
#     data.ctrl[:] = ff.command(targets, data)        # every policy tick (env.step does this)
#     physics_step(model, data, ...)                  # body.Actuation.apply -> InternalModel, every physics step
#
# Per physics step (body.Actuation.apply, between mj_step1 and mj_step2), for every actuator a:
#     reference over the tick:  q_r(t) = u + d + v_ref t + a_ref t^2 / 2,  v_r(t) = v_ref + a_ref t   (t from the tick)
#     setpoint:                 ctrl = clip(q_r(t), ctrlrange)
#     feed-forward torque:      tau_ff = w_g(s) H(q_r) + [M(q_r) a_r + C(q_r, v_r) v_r] + (kv(s) + c_passive) v_r
#     actuator force:           clamp(kp(s) (ctrl - q) - kv(s) qdot + tau_ff,  caps(q, qdot))
# H: gravity minus the body's passive joint torques (limits v3's tissue torques, joint springs) -- what holds the pose;
# M, C: inertia (incl. armature) and Coriolis; all of the body at the reference pose (actuated joints at q_r, everything
# else at its measured position; mj_rne on a scratch MjData, evaluated at the tick's two ends and interpolated),
# projected on the actuators (joint actuators: the dof's torque; tendon actuators: the least-squares tendon force).
# v_ref and a_ref follow FeedForward's rule: a_ref is the change of the last tick's mean velocity v (0 when v is 0),
# |a_ref| <= joint_dynamics.A_CAP_V4 of the group (a planned movement's accelerations, not A_CAP's maximal wrist value),
# not extrapolated; v_ref = v + a_ref T / 2, the velocity at the tick's start (v4-fix, 2026-11-13: the former
# a_ref = 2 a - a_prev doubled a one-tick acceleration and echoed it with the opposite sign next tick, so jerky target
# streams became maximal-effort torque doublets; found in a Fable review). The
# inertial part [M a + C v] is bounded per actuator to joint_dynamics.FF_DYN_FRAC (0.5) x its current cap in that
# direction (the damping term is v3's lead in torque form, kp tau v, and is not). w_g(s) = 1 - the
# relaxed-band weight (0 at s = 0.2, 1 at s >= 0.4) for the trunk, arm and hand groups, 0 for the legs
# (joint_dynamics.FF_GRAVITY_GROUPS). The total is bounded by the caps (forcerange, scaled with angle and speed). u,
# v_ref, a_ref, d: FeedForwardV4 (the targets, their velocity / acceleration by FeedForward's rule, the relaxed band's
# offset). The plan covers one tick: physics steps past t = T without a new command (a caller stepping the env's data
# itself) hold q_r(T) at rest (static torque only), so the reference never runs away. Without a plan from
# FeedForwardV4 for this MjData (a private copy or a rig stepped with physics_step and ctrl = targets) the reference is
# ctrl itself, held: gravity feed-forward only.
# What the internal model knows: the body's own segments (masses, inertias, the numerical armature). Not held objects:
# a load in the hand is carried by the servo's stiffness until the policy corrects its targets (a sub-option ff_load --
# the objects only the hand touches, from what a policy observes -- is designed,
# not built).
class InternalModel:
    def __init__(self, model, act):
        import mujoco
        self.m = model
        self.s = mujoco.MjData(model)
        from .body import body_nu
        nu = body_nu(model)                     # the body's actuators only (object actuators come after them)
        jact = model.actuator_trntype[:nu] == mujoco.mjtTrn.mjTRN_JOINT
        jid = np.where(jact, model.actuator_trnid[:nu, 0], 0)
        self.jact = np.nonzero(jact)[0]
        self.dof = model.jnt_dofadr[jid[self.jact]].copy()
        self.qadr = model.jnt_qposadr[jid[self.jact]].copy()
        self.gear = model.actuator_gear[self.jact, 0].copy()
        # fixed tendons driven by an actuator (the finger curl): (actuator, dofs, coefficients)
        self.tend = []
        for a in np.nonzero(model.actuator_trntype[:nu] == mujoco.mjtTrn.mjTRN_TENDON)[0]:
            t = int(model.actuator_trnid[a, 0])
            adr, num = int(model.tendon_adr[t]), int(model.tendon_num[t])
            js = model.wrap_objid[adr:adr + num]
            cs = model.wrap_prm[adr:adr + num]
            ok = model.wrap_type[adr:adr + num] == mujoco.mjtWrap.mjWRAP_JOINT
            dofs = model.jnt_dofadr[js[ok]].copy()
            c = np.asarray(cs[ok], float)
            if len(dofs) and float(c @ c) > 0:
                self.tend.append((int(a), dofs, c / float(c @ c), float(model.actuator_gear[a, 0])))
        # the tendon projection as one sparse product: out[t_act] = sum_k W[k] tau[t_dof[k]]
        self.t_act = np.array([a for a, dofs, cn, g in self.tend for _ in dofs], int)
        self.t_dof = np.array([d for a, dofs, cn, g in self.tend for d in dofs], int)
        self.t_w = np.array([w / g for a, dofs, cn, g in self.tend for w in cn], float)
        from .body import STIFFNESS_GROUPS
        from .joint_dynamics import FF_GRAVITY_GROUPS
        self.grav_ok = np.array([STIFFNESS_GROUPS[g] in FF_GRAVITY_GROUPS for g in act.group], float)
        self.arm = model.dof_armature.copy()
        self.nu = nu
        self._g = np.zeros(model.nv)
        self._f = np.zeros(model.nv)
        # the body's own passive joint torques (limits v3's end-range tissue torques, joint springs such as the finger
        # PIP / DIP springs): compensated at the reference pose like gravity, so a held target is an equilibrium
        from .joint_limits import passive as passive_limits
        self.plim = passive_limits(model)
        sp = np.nonzero((model.jnt_stiffness > 0) & (model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE))[0]
        self.sp_q, self.sp_d = model.jnt_qposadr[sp].copy(), model.jnt_dofadr[sp].copy()
        self.sp_k, self.sp_ref = model.jnt_stiffness[sp].copy(), model.qpos_spring[self.sp_q].copy()

    def _project(self, tau_dof) -> np.ndarray:
        out = np.zeros(self.nu)
        out[self.jact] = tau_dof[self.dof] / self.gear
        if len(self.t_act):
            np.add.at(out, self.t_act, self.t_w * tau_dof[self.t_dof])
        return out

    def torques(self, data, q_set, v=None, a=None) -> tuple[np.ndarray, np.ndarray]:
        """(static, dynamics) per actuator at the reference: actuated joints at q_set (actuator units), the rest of
        the scene at data.qpos; static = gravity minus the body's passive joint torques (what holds the pose),
        dynamics = M a + C v (+ armature a) with v, a on the actuated joints (None: 0)."""
        import mujoco
        m, s = self.m, self.s
        s.qpos[:] = data.qpos
        s.qpos[self.qadr] = q_set[self.jact] * self.gear
        s.qvel[:] = 0.0
        s.qacc[:] = 0.0
        mujoco.mj_kinematics(m, s)
        mujoco.mj_comPos(m, s)
        mujoco.mj_comVel(m, s)                  # cvel = 0 (mj_rne reads cvel / cdof_dot, not qvel)
        mujoco.mj_rne(m, s, 0, self._g)
        hold = self._g.copy()                   # torque that holds the reference: gravity - passive torques
        if self.plim.ok:
            hold -= self.plim.torque(s.qpos)
        if len(self.sp_d):
            hold[self.sp_d] += self.sp_k * (s.qpos[self.sp_q] - self.sp_ref)
        g = self._project(hold)
        if v is None or (not np.any(v[self.jact]) and (a is None or not np.any(a[self.jact]))):
            return g, np.zeros(self.nu)
        s.qvel[self.dof] = v[self.jact] * self.gear
        if a is not None:
            s.qacc[self.dof] = a[self.jact] * self.gear
        mujoco.mj_comVel(m, s)
        mujoco.mj_rne(m, s, 1, self._f)
        self._f += self.arm * s.qacc
        return g, self._project(self._f - self._g)


class Plan:
    """The reference of one policy tick for one MjData (FeedForwardV4.command -> body.Actuation.apply). The internal
    model's torques are evaluated at the reference's start and end of the tick (ends: (static, dynamics) at t = 0 and
    t = T, filled on first use) and interpolated linearly per physics step."""
    __slots__ = ("data", "t0", "u", "v", "a", "T", "ends")

    def __init__(self, data, t0, u, v, a, T=1.0 / 60.0):
        self.data, self.t0, self.u, self.v, self.a, self.T = data, float(t0), u, v, a, float(T)
        self.ends = None

    def at(self, t: float, lo=None, hi=None):
        """(q, v) of the reference t s into the tick (q clipped to [lo, hi] if given)."""
        q = self.u + self.v * t + 0.5 * self.a * t * t
        if lo is not None:
            q = np.clip(q, lo, hi)
        return q, self.v + self.a * t


class FeedForwardV4(FeedForward):
    """FeedForward's reference estimate (targets, velocity, acceleration, relaxed offset) handed to the model's
    Actuation as a per-tick Plan; the torque feed-forward itself is applied every physics step (Actuation.apply)."""

    def __init__(self, model, act, control_hz: float):
        super().__init__(model, act, control_hz)
        self.ok = self.ok and bool(getattr(act, "v4", False))
        self.a1 = None
        if self.ok:                       # a planned movement's accelerations (the reference becomes a torque M a)
            from .body import STIFFNESS_GROUPS
            from .joint_dynamics import A_CAP_V4
            self.acap = np.array([A_CAP_V4[STIFFNESS_GROUPS[g]] for g in act.group], float)

    def reset(self, targets) -> None:
        super().reset(targets)
        self.a1 = np.zeros_like(self.u1)
        if self.ok:
            self.act.plan = None

    def command(self, targets, data=None) -> np.ndarray:
        u = np.asarray(targets, float)
        if not self.ok:
            return u.copy()
        if self.u1 is None:
            self.reset(u)
        v = self.velocity(u)
        # the acceleration: the change of v over the last tick as it is (zero for held targets and steps), |a| <=
        # A_CAP_V4; the velocity at the tick's start, v + a T / 2 (v is the mean over the last tick). The acceleration
        # is not extrapolated: the former 2 a - a_prev doubled any one-tick change and echoed it with the opposite sign
        # on the next tick (found in a Fable review)
        acc = np.where(v != 0.0, np.clip((v - self.v1) / self.T, -self.acap, self.acap), 0.0)
        if data is not None:   # relaxed setpoint (as dynamics v3; d stays exactly 0 while s >= 0.4)
            w = self.relax_weight()
            alpha = 1.0 - np.exp(-self.T / LEAK_TAU)
            self.dsp = self.dsp + alpha * (w * (np.asarray(data.actuator_length[:self.nb]) - u) - self.dsp)
            self.act.plan = Plan(data, data.time, u + self.dsp, self.v_start(v, acc), acc, self.T)
        ctrl = np.clip(u + self.dsp, self.lo, self.hi)
        self.u2, self.u1, self.v1, self.a1 = self.u1, u.copy(), v, acc
        return ctrl

    def v_start(self, v, acc) -> np.ndarray:
        """The reference velocity at the tick's start: v + a T / 2 where v != 0 (|.| <= V_CAP), else 0."""
        return np.where(v != 0.0, np.clip(v + 0.5 * self.T * acc, -self.vcap, self.vcap), 0.0)

    def get_state(self) -> dict:
        st = super().get_state()
        st["a1"] = None if self.a1 is None else self.a1.copy()
        return st

    def set_state(self, u1, u2, v1=None, dsp=None, a1=None, data=None) -> None:
        super().set_state(u1, u2, v1, dsp)
        self.a1 = np.zeros_like(self.u1) if a1 is None else np.array(a1, float)
        if self.ok and data is not None:      # the last tick's plan, as it was (replaced at the next command)
            self.act.plan = Plan(data, data.time, self.u1 + self.dsp, self.v_start(self.v1, self.a1), self.a1, self.T)


def effective_gains(info: dict, stiffness=None) -> tuple[np.ndarray, np.ndarray]:
    """(kp, kv) per actuator at the stiffness channel values `stiffness` ((6,) in info["stiffness_groups"]["names"]
    order; None: the default 1.0), from what a policy is given: info["kp"] / info["kv"] (s = 1) and info["kp_map"]
    (kp(s) = kp g(s), kv(s) = kv sqrt(g(s)), g piecewise linear through (0.2, rel_lo), (1, 1), (1.5, rel_hi)). E.g. the
    hold-a-load correction of a target: J^T (m g) / kp(s) per joint (API.md 4.5, impedance v4)."""
    from .joint_dynamics import gain_scale
    names = list(info["stiffness_groups"]["names"])
    grp = np.array([names.index(a["group"]) for a in info["actuators"]], int)
    s = np.ones(len(names)) if stiffness is None else np.clip(np.asarray(stiffness, float).reshape(-1),
                                                               *info["stiffness_groups"]["range"])
    km = info["kp_map"]
    g = gain_scale(s[grp], np.asarray(km["rel_lo"], float), np.asarray(km["rel_hi"], float))
    return np.asarray(info["kp"], float) * g, np.asarray(info["kv"], float) * np.sqrt(g)


def feedforward(model, control_hz: float, act=None):
    """The command shaping env.step applies for this model: FeedForwardV4 (impedance v4), FeedForward (dynamics v3:
    the lead), or a pass-through (dynamics v2; .ok False)."""
    from .body import actuation
    act = act if act is not None else actuation(model)
    if getattr(act, "v4", False):
        return FeedForwardV4(model, act, control_hz)
    return FeedForward(model, act, control_hz)
