"""Firm arm push along a held tool's axis (2026-12-08). Opt-in module.

Why: the body's arm is a joint PD servo (kp 30-400 N m/rad). At a seated tool posture the tip stiffness is only
~480 N/m along the tool and 220-270 N/m across it, so a force made by moving the IK goal "into" the surface needs
12-40 mm of overshoot and shifts the tip sideways as well (cam-out at 2-3 N). The joints are NOT the limit: the
torque limits allow > 100 N along the axis at the same posture. So the push is a FORCE FEED-FORWARD in joint
space: dq_i = (J(p)^T F)_i / kp_i added to the base joint targets (the same law as kin.load_offsets for a held weight),
F along the measured tool axis at the measured tool tip, trimmed by a slow integral loop on the measured contact force.
With the tip held by the surface the joints stay at the base posture (no sideways shift); the base path (hold, pronation
stroke, dig) runs underneath unchanged.

API
    AP.push_gate(ctx, side, q, p, axis, F)            plan-time: torque share per joint, K along / across (print + gate)
    AP.tare(ctx, side)                                at rest at the standoff (free space): zero of the arm-side reading
    AP.AxialPush(side, knots, T, tool=, others=, target=, sense=, ki=)   a FH.JointPath (knots None: hold) + the push
    AP.release(side, T, tool=)                        ramp the push force to 0 (use before any plain arm skill)
    AP.push_bias / AP.arm_force / AP.axial_force      the raw offsets / wrench from the servo torques / contact reading
Rules (measured): land by POSITION and start AxialPush in contact (the free-space bias moves the tip
sideways); trim only on holds (sense="arm" or "contact"); a moving base path (stroke, dig) runs with ki=0 on the carried
feed-forward; aim 5-15 % above the wanted net force. State is carried between consecutive AxialPush skills in
ctx.blackboard["axp_<side>"] (force, gain, bias, tare), so a hold, a turn and a release chain without a force step."""
from __future__ import annotations

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Status
from hoigenbench.skills.kin import arm_joints, SIDE, TRUNK
from hoigenbench.skills.reach import commanded, write

from . import finehand as FH


def _jac(ctx, side, p_world, names):
    kin = ctx.kin
    m, d = kin.m, kin.d
    ids = np.array([kin.index[n] for n in names])
    jp = np.zeros((3, m.nv))
    kin.mj.mj_jac(m, d, jp, None, np.asarray(p_world, float), m.body(f"{SIDE[side]}Hand").id)
    return jp[:, kin.dadr[ids]], ids


def push_bias(ctx, side, p_world, F_world, joints=None, stiff=1.0, comp=None):
    """{joint: dq} that makes the PD servos exert F_world (N, on the environment) at p_world (a point rigid with the hand,
    e.g. the held tool's tip). ctx.kin must hold the pose the Jacobian is wanted at (the executor syncs it every tick).
    comp: names of servo joints in series that are NOT biased (default the trunk; () = none). With the tip held, they
    yield and the arm follows, so the tip force would be C^-1 C_a F (smaller and skewed); the bias is therefore computed
    for F' = C_a^-1 C F (C = tip compliance of all joints, C_a = of the biased ones), which gives F at a held tip."""
    names = list(joints) if joints is not None else arm_joints(side)
    J, ids = _jac(ctx, side, p_world, names)
    kp = np.asarray(ctx.info["kp"], float)[ids] * max(float(stiff), 0.4)
    F = np.asarray(F_world, float)
    comp = [n for n in (TRUNK if comp is None else comp) if n in ctx.kin.index and n not in names]
    if comp:
        Jt, idt = _jac(ctx, side, p_world, comp)
        Ca = J @ np.diag(1.0 / kp) @ J.T
        Ct = Jt @ np.diag(1.0 / np.asarray(ctx.info["kp"], float)[idt]) @ Jt.T
        F = np.linalg.solve(Ca + 1e-9 * np.eye(3), (Ca + Ct) @ F)
    tau = J.T @ F
    return {n: float(tau[k] / kp[k]) for k, n in enumerate(names) if kp[k] > 1e-9}


def push_gate(ctx, side, q, p_world, axis, F, joints=None, label="push", share=0.5):
    """Plan-time gate at arm posture q ({joint: rad}; None = the current pose): the joint torques a push of F N along
    `axis` at p_world needs, as a share of each actuator's limit (ok = every share <= `share`), and the tip stiffness
    along / across the axis under the position servo alone. Returns a dict; prints one line."""
    kin = ctx.kin
    names = list(joints) if joints is not None else arm_joints(side)
    if q is not None:
        kin.sync(ctx.obs["mj_qpos"]); kin.set_commanded(ctx.cmd.targets); kin.set_commanded(q); kin._fk()
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    J, ids = _jac(ctx, side, p_world, names)
    kp = np.asarray(ctx.info["kp"], float)[ids]
    tau = J.T @ (a * float(F))
    fr = np.asarray(kin.m.actuator_forcerange[ids], float)
    lim = np.where(tau >= 0, fr[:, 1], -fr[:, 0])
    use = np.abs(tau) / np.maximum(lim, 1e-9)
    C = J @ np.diag(1.0 / kp) @ J.T
    k_ax = 1.0 / float(a @ C @ a)
    P = np.eye(3) - np.outer(a, a)
    ev = np.linalg.eigvalsh(P @ C @ P)
    k_lat = 1.0 / float(ev[-1])
    if q is not None:
        kin.sync(ctx.obs["mj_qpos"])
    worst = int(np.argmax(use))
    out = dict(ok=bool(use.max() <= share), worst=names[worst], share=float(use.max()), k_axis=k_ax, k_lat=k_lat,
               tau={n: float(t) for n, t in zip(names, tau)}, dq_deg={n: float(np.degrees(t / k)) for n, t, k in zip(names, tau, kp)})
    print(f"AXP gate {label}: F {F:.1f} N worst {names[worst]} {100 * use.max():.0f} % of its limit, K axis {k_ax:.0f} lat {k_lat:.0f} N/m, "
          f"max bias {max(abs(v) for v in out['dq_deg'].values()):.1f} deg -> {'OK' if out['ok'] else 'FAIL'}", flush=True)
    return out


def arm_torques(ctx, side, names):
    """Actuator torques of the arm joints from the servo law, tau = kp (q_target - q) - kv qdot (N m; stiffness 1.0),
    with the targets in force this tick and the measured joint state: the body's own sense of effort."""
    kin = ctx.kin
    ids = np.array([kin.index[n] for n in names])
    qt = np.array([ctx.cmd.targets[i] for i in ids], float)
    q = np.asarray(ctx.obs["mj_qpos"], float)[kin.qadr[ids]]
    qd = np.asarray(ctx.obs["mj_qvel"], float)[kin.dadr[ids]]
    return np.asarray(ctx.info["kp"], float)[ids] * (qt - q) - np.asarray(ctx.info["kv"], float)[ids] * qd


def _jac6(ctx, side, p_world, names):
    kin = ctx.kin
    m, d = kin.m, kin.d
    ids = np.array([kin.index[n] for n in names])
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    kin.mj.mj_jac(m, d, jp, jr, np.asarray(p_world, float), m.body(f"{SIDE[side]}Hand").id)
    return np.vstack([jp[:, kin.dadr[ids]], jr[:, kin.dadr[ids]]])


def arm_force(ctx, side, p_world, names, tare=None):
    """Wrench (6,: force N, moment N m about p_world; world, on the environment) estimated from the arm's actuator
    torques (least squares of J6^T w = tau - tare; tare = the torques at a free-space moment near the pose: gravity of
    the held tool, servo offsets; take it with AP.tare just before landing). Needs no contact data, so it also works
    in a recess, in granular material and while a torque is transmitted (the moment part takes the torque).
    ctx.kin must be synced to the measured pose."""
    J6 = _jac6(ctx, side, p_world, names)
    tau = arm_torques(ctx, side, names) - (0.0 if tare is None else np.asarray(tare, float))
    return np.linalg.lstsq(J6.T, tau, rcond=None)[0]


def tare(ctx, side, joints=None):
    """Store the arm's free-space actuator torques (call at rest at the standoff pose, e.g. from the landing path's
    knots function): the zero of arm_force for the next AxialPush chain."""
    names = list(joints) if joints is not None else arm_joints(side)
    ctx.blackboard[f"axp_tare_{side}"] = arm_torques(ctx, side, names)


def axial_force(ctx, tool, others, axis, cone=0.9):
    """Summed contact force (N) between entity `tool` and the entities in `others` (names, or prefixes ending in '*')
    along `axis`, over the contacts whose normal is within acos(cone) of the axis (the seat / floor contacts: side-wall
    contacts of a recess carry the TORQUE, 100-200 N at 0.5 N m, and would swamp the reading). Normal forces only: the
    obs carries no friction part, so the net push reads ~10 % high in a recess (aim 10 % above the wanted force) and is
    not usable while a torque is transmitted (use ki=0 for the turn: the carried feed-forward holds the push)."""
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    hit = lambda n: any((n.startswith(o[:-1]) if o.endswith("*") else n == o) for o in others)
    tot = 0.0
    for c in ctx.obs["contacts"]:
        if (c["a"] == tool and hit(c["b"])) or (c["b"] == tool and hit(c["a"])):
            na = abs(float(np.asarray(c["normal"], float) @ a))
            if na >= cone:
                tot += float(c["force"]) * na
    return tot


class AxialPush(FH.JointPath):
    """A FH.JointPath (base knots; None = hold the base pose for T s) plus a push of `target` N along the held tool's axis.

    tool: entity; tip / axis: in the tool frame (default the origin and +z: handle -> tip). others: entities the tip
    presses on (force feedback via axial_force), or force=callable(ctx) -> N. The commanded force goes from the carried
    value to gain x `target` in ramp_s (minimum jerk; gain = commanded / delivered, ff_gain at first, then learned and
    carried) and is then trimmed by an integral loop (ki 1/s, total within [0, f_max]); `contact_N`: the trim runs only
    while the measured force is above it (None: always; a free tip then advances by F / K).
    sense: "contact" (axial_force / force=; default when `others` / `force` is given) or "arm" (arm_force: the
    joint-torque estimate; call AP.tare at the standoff before landing). Measured (benches): at rest "arm" reads
    2-9 % high (0.5 N), "contact" 10-25 % high in a recess; neither is valid while the base path MOVES or transmits a
    torque (wall contacts / tracking lag), so run a turn or a stroke with ki=0: the carried feed-forward holds the push.
    START IT IN CONTACT (land by a plain position path with until=contact): in free space the bias moves the tip by
    C F, which is not along the axis (2.4 mm sideways at 1 N in the bench), so a tip aimed at a recess misses."""
    name = "axial_push"

    def __init__(self, side, knots, T, *, tool, others=(), force=None, target=6.0, tip=(0, 0, 0), axis=(0, 0, 1), ramp_s=0.6, ki=4.0,
                 f_max=None, contact_N=None, tau_f=0.06, joints=None, arm_stiff=1.0, log_every=0.25, ff_gain=1.5, comp=None, sense=None, **kw):
        self._hold = knots is None
        kn = (lambda c: [commanded(c, self._names(c))]) if self._hold else knots
        kw.setdefault("claims", (f"{side}_arm",))
        super().__init__(side, kn, T, **kw)
        self.tool, self.others, self.force = tool, tuple(others), force
        self.target, self.tip, self.axis = float(target), np.asarray(tip, float), np.asarray(axis, float)
        self.ramp_s, self.ki, self.f_max = float(ramp_s), float(ki), (float(f_max) if f_max is not None else max(4.0 * float(target), 4.0))
        self.ff_gain, self.comp = float(ff_gain), comp
        self.sense = sense if sense is not None else ("contact" if (others or force is not None) else "arm")
        self.contact_N, self.tau_f, self.joints, self.arm_stiff, self.log_dt = contact_N, float(tau_f), joints, float(arm_stiff), float(log_every)

    def _names(self, ctx):
        return list(self.joints) if self.joints is not None else arm_joints(self.side)

    def _state(self, ctx):
        st = ctx.blackboard.get(f"axp_{self.side}")
        if st:                                              # stale when another skill wrote the arm since
            cur = commanded(ctx, list(st["last"]))
            if any(abs(cur[n] - v) > 1e-9 for n, v in st["last"].items()):
                st = None
        return st

    def start(self, ctx):
        st = self._state(ctx)
        bias0 = dict(st["bias"]) if st else {}
        if self._hold and bias0:                            # the hold knot = the base (command minus the carried bias)
            names = self._names(ctx)
            cmd = commanded(ctx, names)
            base = {n: cmd[n] - bias0.get(n, 0.0) for n in names}
            self.knots_fn = lambda c: [base]
        super().start(ctx)
        if bias0:                                           # the path starts from the base, not from the biased command
            for k, n in enumerate(self.names):
                self.Q[0, k] -= bias0.get(n, 0.0)
            for i in range(1, len(self.Q) - 1):
                self.Mt[i] = (self.Q[i + 1] - self.Q[i - 1]) / max(self.S[i + 1] - self.S[i - 1], 1e-9)
        self.F0 = float(st["F"]) if st else 0.0
        self.g = float(st["gain"]) if st else self.ff_gain   # commanded / delivered force, learned while in contact
        self.I, self.Ff, self.t_start, self._tl = 0.0, (float(st.get("Ff", 0.0)) if st else 0.0), ctx.t, -1e9
        self.bias = bias0
        self.tare = np.asarray(st["tare"], float) if st and st.get("tare") is not None else None
        self.Fa, self.Fl = (float(st.get("Fa", 0.0)), np.asarray(st.get("Fl", np.zeros(3)), float)) if st else (0.0, np.zeros(3))
        self.trace = []

    def measured(self, ctx, a_world):
        if self.force is not None:
            return float(self.force(ctx))
        return axial_force(ctx, self.tool, self.others, a_world)

    def step(self, ctx):
        o = ctx.scene.obj(self.tool)
        Rt = np.asarray(o.R, float)
        a = Rt @ self.axis; a = a / np.linalg.norm(a)
        p = np.asarray(o.pos, float) + Rt @ self.tip
        names = self._names(ctx)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        Fc_obs = self.measured(ctx, a)
        if self.tare is None:
            self.tare = ctx.blackboard.get(f"axp_tare_{self.side}")
        if self.tare is None:                               # fallback (in light contact): tare out everything but the contact force seen now
            J, _ = _jac(ctx, self.side, p, names)
            self.tare = arm_torques(ctx, self.side, names) - J.T @ (a * Fc_obs)
        W = arm_force(ctx, self.side, p, names, self.tare)   # before this tick's write: the targets in force
        Fv = W[:3]
        self.Ma = getattr(self, "Ma", 0.0) + ctx.dt / max(self.tau_f, ctx.dt) * (float(W[3:] @ a) - getattr(self, "Ma", 0.0))
        al = ctx.dt / max(self.tau_f, ctx.dt)
        self.Fa += al * (float(Fv @ a) - self.Fa)
        self.Fl = self.Fl + al * ((Fv - (Fv @ a) * a) - self.Fl)
        status = super().step(ctx)                          # writes the base targets (and stiff / efforts)
        if FH.ArmDriver.of(ctx, self.side).superseded(self):
            return status
        F = float(Fv @ a) if self.sense == "arm" else Fc_obs
        self.Ff += al * (F - self.Ff)
        s_ = min(1.0, (ctx.t - self.t_start) / max(self.ramp_s, 1e-6))
        ff = self.F0 + (self.g * self.target - self.F0) * M.minjerk(s_)
        if self.ki > 0 and s_ >= 1.0 and (self.contact_N is None or self.Ff > self.contact_N):
            self.I += self.ki * (self.target - self.Ff) * ctx.dt
        self.I = float(np.clip(self.I, -ff, self.f_max - ff))
        Fc = float(np.clip(ff + self.I, 0.0, self.f_max))
        self.bias = push_bias(ctx, self.side, p, Fc * a, names, self.arm_stiff, self.comp)
        g = self.g
        if s_ >= 1.0 and self.target > 0 and self.Ff > 0.5 * self.target:
            g = float(np.clip(Fc / self.Ff, 0.5, 5.0))
        base = commanded(ctx, names)
        q = {n: base[n] + self.bias.get(n, 0.0) for n in names}
        write(ctx, q)
        ctx.blackboard[f"axp_{self.side}"] = dict(F=Fc, Ff=self.Ff, gain=g, tare=self.tare, Ma=self.Ma, Fa=self.Fa, Fl=self.Fl.copy(), bias=dict(self.bias), last=commanded(ctx, names), axis=a.copy(), tip=p.copy())
        self.trace.append((ctx.t, Fc, F))
        if ctx.t - self._tl >= self.log_dt:
            self._tl = ctx.t
            ctx.mark(skill=self.name, event="push", F_cmd=round(Fc, 2), F=round(self.Ff, 2))
        return status


def release(side, T=0.5, *, tool, name="axp_release", **kw):
    """Ramp the carried push force to 0 over T s at the base pose (hold); then any plain arm skill may follow."""
    return AxialPush(side, None, T, tool=tool, target=0.0, ramp_s=T, ki=0.0, name=name, **kw)
