"""Joint dynamics of the subject in its scene: step and minimum-jerk responses per joint, the inertia each joint
carries (physical vs armature), and stability stress tests at the scene's timestep.

    .venv/bin/python -m hoigenbench.validation.dynamics [--subject smplx/v1_1/neutral] [--dynamics v2|v3]
                                                         [--preset v3] [--only steps,track,inertia,stress,start]
    # -> results/body_v3/smplx/dynamics/<subject>_<preset>_dyn<dynamics>.json (+ a table on stdout)

**Rig.** drink_water's scene without the water particles (env.no_water_overrides; the bottle's water as a lumped
mass), the subject on the task's body (default preset v3) with the `dynamics` body option on top, from the settled
initial state, stepped with env.physics_step (root gravcomp cancelled, torque caps scaled with angle and speed, limits
v3's passive end-range torques), every actuator holding its initial target unless a test moves it.

**Step responses** (`steps`): from a free posture (FREE_ARM: the right arm lifted clear of the thigh, the other hand
and the table; the leg posture: hip +15 deg, knee 70, the right foot off the floor), one joint's target jumps by `delta`
and is held for STEP_S. Measured on the joint (physics rate): t10 / t63 / t90 (s from the jump to 10 / 63 / 90 % of
the realised change), peak speed (deg/s), overshoot (% of delta), the error at the end and the hold jitter (sd over
the last 0.2 s). Fingers move free of contact in the lifted hand.

**Minimum-jerk tracking** (`track`): the target follows a minimum-jerk profile (Flash & Hogan 1985) of `delta` in T,
updated at the policy rate (60 Hz, zero-order hold, as env.step applies a policy's targets); the lag is the largest
target - joint difference and the delay that best aligns the joint with the target.

**Inertia** (`inertia`): the diagonal of the joint-space mass matrix at the free posture, split into the links' own
inertia and the dof's armature, and the joint's damping and servo kv.

**Stress** (`stress`): fast full-effort swings of the right arm at stiffness 1.5, the forearm and hand thrown onto the
table top, a full-effort fist, and the scene's 3 s quiet hold: finite state, no MuJoCo warnings, solver iterations,
peak speeds, contact forces, and the hold's residual speed (jitter).

**Start pose** (`start`): the seated start's arm angles and limit margins, hand contacts (hand-thigh, hand-hand), a 3 s
settle (drift, speeds), and a 40 deg shoulder abduction step from it (must not stall on a contact).

Human references (REFS, verified 2026-11-13; citations in hoigenbench.sim.joint_dynamics) are the bands the step results
are compared with.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results" / "body_v3" / "smplx" / "dynamics"
D = np.deg2rad
R2D = np.rad2deg
SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}
C000 = {"set": "clinicians", "version": "v2", "id": "c000"}

# the right arm lifted clear of everything (hoigenbench.validation.functional_motion.FREE_ARM: abduction 45, so that the
# upper arm does not press the chest colliders, as 25 deg did with 175 N; elbow 70, forearm and wrist
# neutral)
FREE_ARM = {"R_shoulder_flex": 10.0, "R_shoulder_abd": 45.0, "R_shoulder_rot": 20.0, "R_elbow_flex": 70.0,
            "R_forearm_pron": 0.0, "R_wrist_flex": 0.0, "R_wrist_dev": 0.0}
# the same with the elbow at 30 deg: the hand low and away from the table's underside, for the shoulder and elbow steps
# that raise the hand (from FREE_ARM, elbow flexion and shoulder abduction put the fingers on the table: 68 N)
FREE_ARM_LOW = {**FREE_ARM, "R_elbow_flex": 30.0}
FREE_LEG_HIP, FREE_LEG_KNEE = 15.0, 70.0     # hip +15 deg, knee at 70: the right foot off the floor (extending the
                                             # knee alone drives the toes into it)
STEP_S = 1.2
CONTROL_HZ = 60.0

# (label, actuator, delta (deg; tendon actuators: tendon units), posture)
STEPS = [
    ("shoulder abduction +30", "R_shoulder_abd", 30.0, "arm_low"),
    ("shoulder extension -30", "R_shoulder_flex", -30.0, "arm"),
    ("elbow flexion +40", "R_elbow_flex", 40.0, "arm_low"),
    ("elbow extension -40", "R_elbow_flex", -40.0, "arm"),
    ("pronation +60", "R_forearm_pron", 60.0, "arm"),
    ("supination -60", "R_forearm_pron", -60.0, "arm"),
    ("wrist flexion +50", "R_wrist_flex", 50.0, "arm"),
    ("wrist extension -40", "R_wrist_flex", -40.0, "arm"),
    ("wrist ulnar deviation +25", "R_wrist_dev", 25.0, "arm"),
    ("head rotation +30", "Head_rot", 30.0, "arm"),
    ("head flexion +10", "Head_flex", 10.0, "arm"),
    ("neck flexion +15", "Neck1_flex", 15.0, "arm"),
    ("ankle plantarflexion +30", "R_ankle_plantar", 30.0, "leg"),
    ("ankle inversion +20", "R_ankle_inv", 20.0, "leg"),
    ("index MCP flexion +60", "R_index_mcp_flex", 60.0, "arm"),
    ("index MCP flexion +30", "R_index_mcp_flex", 30.0, "arm"),
    ("index curl +1.2", "R_index_curl", 1.2, "arm"),
    ("thumb CMC flexion +40", "R_thumb_cmc_flex", 40.0, "arm"),
    ("thumb MCP flexion +40", "R_thumb_mcp_flex", 40.0, "arm"),
]
# (label, actuator, delta, T s, posture)
TRACKS = [
    ("shoulder abduction 30 in 0.4 s", "R_shoulder_abd", 30.0, 0.4, "arm_low"),
    ("shoulder abduction 30 in 1.0 s", "R_shoulder_abd", 30.0, 1.0, "arm_low"),
    ("shoulder extension 30 in 0.5 s", "R_shoulder_flex", -30.0, 0.5, "arm"),
    ("elbow flexion 40 in 0.4 s", "R_elbow_flex", 40.0, 0.4, "arm_low"),
    ("pronation 60 in 0.4 s", "R_forearm_pron", 60.0, 0.4, "arm"),
    ("wrist flexion 50 in 0.4 s", "R_wrist_flex", 50.0, 0.4, "arm"),
    ("head rotation 30 in 0.5 s", "Head_rot", 30.0, 0.5, "arm"),
    ("index MCP flexion 60 in 0.25 s", "R_index_mcp_flex", 60.0, 0.25, "arm"),
]
INERTIA_JOINTS = ("R_clav_elev", "R_shoulder_flex", "R_shoulder_abd", "R_shoulder_rot", "R_elbow_flex",
                  "R_forearm_pron", "R_wrist_flex", "R_wrist_dev", "Neck1_flex", "Head_flex", "Head_rot",
                  "Spine1_flex", "R_hip_flex", "R_knee_flex", "R_ankle_plantar", "R_ankle_inv", "R_toe_flex",
                  "R_index_mcp_flex", "R_index_pip_flex", "R_thumb_cmc_flex", "R_thumb_ip_flex")

# Human references (references verifier, 2026-11-13; hoigenbench.sim.joint_dynamics REFS has the citations). A step
# command is a maximal-effort movement, so the bands are people's fastest movements scaled to the step's size; "src"
# is what was measured. Shoulder and head have no primary maximal-speed number (only reach durations / a perceptual
# test): their bands are wide and marked so.
REFS = {
    "finger": {"t90_s": (0.10, 0.25), "peak_deg_s": (500.0, 1400.0), "status": "verified",
               "src": "[LI23] rapid grip-release peak MCP 1260 (333), PIP 1394 (297), DIP 1110 (256) deg/s; thumb MCP "
                      "375 (154), IP 738 (197)"},
    "wrist": {"t90_s": (0.10, 0.20), "peak_deg_s": (600.0, 1100.0), "status": "verified",
              "src": "[SM93] maximal full-ROM flexion 1049, extension 914, ulnar 436, radial 356 deg/s over ~60 deg"},
    "pronation": {"t90_s": (0.10, 0.25), "peak_deg_s": (400.0, 1900.0), "status": "verified (full ROM only)",
                  "src": "[SM93] maximal full-ROM pronation 1898, supination 2202 deg/s; no source for a 60 deg MT"},
    "elbow": {"t90_s": (0.12, 0.25), "peak_deg_s": (330.0, 700.0), "status": "verified",
              "src": "[AD97] fast unopposed elbow flexion ~60 deg peaks 500-700 deg/s"},
    "shoulder": {"t90_s": (0.12, 0.30), "peak_deg_s": (150.0, 450.0), "status": "no primary maximal number",
                 "src": "reach-to-grasp MT ~0.96 s (Wolf 2025); 30 deg reach speed unverified"},
    "head": {"t90_s": (0.12, 0.35), "peak_deg_s": (150.0, 600.0), "status": "lower bound only",
             "src": "fast self-generated yaw 157 (34) deg/s (Ward 2010, perceptual test, not maximal)"},
    "ankle": {"t90_s": (0.12, 0.30), "peak_deg_s": (300.0, 1000.0), "status": "verified (full range)",
              "src": "[SR23] unloaded maximal plantarflexion 892 (136) deg/s, DF to PF"},
}
REF_OF = {"shoulder": "shoulder", "elbow": "elbow", "forearm_pron": "pronation", "wrist": "wrist", "Head": "head",
          "Neck1": "head", "ankle": "ankle", "index": "finger", "thumb": "finger", "middle": "finger"}


def ref_key(actuator: str) -> str | None:
    for k, v in REF_OF.items():
        if k in actuator:
            return v
    return None


def minjerk(t, T):
    s = np.clip(np.asarray(t, float) / T, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


# ---- the rig ------------------------------------------------------------------------------------------------------
class Rig:
    """drink_water without water, on `subject` / `body` (a task.yaml body block, default {preset: v3}), from the
    settled initial state."""

    def __init__(self, subject: dict | None = None, body: dict | None = None, water: bool = False,
                 settle: bool = True):
        from hoigenbench.sim.body import actuation
        from hoigenbench.sim.env import no_water_overrides
        from hoigenbench.sim.scene import build_scene
        from hoigenbench.tasks import load_task
        task = load_task("drink_water")
        ov = {"subject": dict(subject or SMPLX), "body": dict(body or {"preset": "v3"})}
        if not water:
            ov = no_water_overrides(task, ov)
        self.sc = build_scene(task, ov)
        self.m = self.sc.model
        self.d = mujoco.MjData(self.m)
        if settle:
            self.q0, self.v0, self.c0 = self.sc.initial_state()
        else:
            self.q0, self.v0, self.c0 = self.sc.pose_qpos.copy(), np.zeros(self.m.nv), self.sc.init_ctrl.copy()
        self.act = actuation(self.m)
        self.aidx = {n: i for i, n in enumerate(self.sc.actuator_names)}
        self.jidx = {n: i for i, n in enumerate(self.sc.joint_names)}
        self.reset()

    # state
    def reset(self, qpos=None, ctrl=None, qvel=None):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.q0 if qpos is None else qpos
        d.qvel[:] = (self.v0 if qpos is None else 0.0) if qvel is None else qvel
        d.ctrl[:] = self.c0 if ctrl is None else ctrl
        self.act.set_channels(m)
        if getattr(self.act, "v4", False):      # impedance v4: no reference plan left from an earlier test
            self.act.plan = None
        for h in self.sc.hooks:
            h.bind(m, d)
        mujoco.mj_forward(m, d)
        for h in self.sc.hooks:
            h.reset(m, d)
        mujoco.mj_forward(m, d)

    def snapshot(self):
        return self.d.qpos.copy(), self.d.ctrl.copy()

    def step(self, n: int = 1):
        from hoigenbench.sim.env import physics_step
        physics_step(self.m, self.d, self.sc.root_dof, self.sc.hooks, n, None, self.act)

    def run(self, seconds: float):
        self.step(int(round(seconds / self.m.opt.timestep)))

    # joints / actuators
    def dof(self, joint: str) -> int:
        return int(self.sc.joint_dadr[self.jidx[joint]])

    def q(self, joint: str) -> float:
        return float(self.d.qpos[self.sc.joint_qadr[self.jidx[joint]]])

    def length(self, actuator: str) -> float:
        return float(self.d.actuator_length[self.aidx[actuator]])

    def speed(self, actuator: str) -> float:
        return float(self.d.actuator_velocity[self.aidx[actuator]])

    def set_target(self, actuator: str, value: float, deg: bool = True):
        i = self.aidx[actuator]
        lo, hi = self.sc.ctrlrange[i]
        self.d.ctrl[i] = float(np.clip(D(value) if deg else value, lo, hi))

    def is_tendon(self, actuator: str) -> bool:
        return self.m.actuator_trntype[self.aidx[actuator]] == mujoco.mjtTrn.mjTRN_TENDON

    def warnings(self) -> int:
        return int(sum(self.d.warning[w].number for w in range(len(self.d.warning))))

    def body_subtree(self, name: str) -> set[int]:
        root = self.m.body(name).id
        out = set()
        for b in range(self.m.nbody):
            x = b
            while x > 0:
                if x == root:
                    out.add(b)
                    break
                x = self.m.body_parentid[x]
        return out

    def contact_force(self, bodies_a: set[int], bodies_b: set[int] | None = None) -> tuple[float, float]:
        """(summed normal force N, max penetration mm) of contacts between body sets (b None: anything outside a)."""
        m, d = self.m, self.d
        F, pen = 0.0, 0.0
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            ina, inb = b1 in bodies_a, b2 in bodies_a
            if bodies_b is None:
                hit = ina != inb
            else:
                hit = (ina and b2 in bodies_b) or (inb and b1 in bodies_b)
            if not hit or c.efc_address < 0:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            F += float(f6[0])
            pen = max(pen, -float(c.dist) * 1000)
        return F, pen

    def pose_free(self, posture: str, seconds: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
        """Move into the free posture from the settled start and wait; returns (qpos, ctrl)."""
        self.reset()
        if posture in ("arm", "arm_low"):
            for k, v in (FREE_ARM_LOW if posture == "arm_low" else FREE_ARM).items():
                self.set_target(k, v)
        elif posture == "leg":                      # functional_motion.leg_state: the foot off the floor
            for k, v in FREE_ARM.items():
                self.set_target(k, v)
            self.run(0.5)
            self.set_target("R_hip_flex", R2D(self.q("R_hip_flex")) + FREE_LEG_HIP)
            self.set_target("R_knee_flex", FREE_LEG_KNEE)
        self.run(seconds)
        return self.snapshot()


# ---- measurements -------------------------------------------------------------------------------------------------
def step_metrics(t, y, v, delta, y0) -> dict:
    """t (s from the jump), y joint value, v speed (both in deg or tendon units), commanded delta."""
    real = y[-1] - y0
    frac = (y - y0) / delta
    rfrac = (y - y0) / real if abs(real) > 1e-9 else frac

    def first(fr, lvl):
        k = np.nonzero(fr >= lvl)[0]
        return float(t[k[0]]) if len(k) else None
    hold = int(round(0.2 / max(t[1] - t[0], 1e-9)))
    vabs = np.abs(v)
    k = int(np.argmax(vabs))
    acc = np.gradient(v, t)
    return {"delta": delta, "realised": float(real), "t10_s": first(frac, 0.1), "t63_s": first(frac, 0.632),
            "t90_s": first(frac, 0.9), "t90_realised_s": first(rfrac, 0.9),
            "peak_speed": float(vabs[k]), "t_peak_s": float(t[k]),
            "peak_acc": float(np.abs(acc).max()),
            "overshoot_pct": float(max(0.0, (frac.max() - 1.0) * 100.0)),
            "final_err": float(delta - real), "hold_jitter": float(y[-hold:].std())}


def _run_ticks(rig: Rig, actuator: str, seconds: float, target_of_tick, ff: bool):
    """Policy ticks at CONTROL_HZ (env.step's physics steps per tick): the actuator's target of tick k is
    target_of_tick(k) (actuator units), the other targets held; with ff the command is servo.FeedForward's (as env.step
    under dynamics v3). Returns per physics step: t (s), joint value, speed, command (actuator units)."""
    from hoigenbench.sim.servo import feedforward
    dt = rig.m.opt.timestep
    i = rig.aidx[actuator]
    u = rig.d.ctrl.copy()
    fw = feedforward(rig.m, CONTROL_HZ, rig.act)
    fw.reset(u)
    per = 1.0 / CONTROL_HZ
    n_ticks = int(round(seconds * CONTROL_HZ))
    t, y, v, c = [], [], [], []
    k_step = 0
    for k in range(n_ticks):
        u[i] = float(np.clip(target_of_tick(k), *rig.sc.ctrlrange[i]))
        rig.d.ctrl[:] = fw.command(u, rig.d) if (ff and fw.ok) else u
        n = int(round((k + 1) * per / dt)) - int(round(k * per / dt))
        for _ in range(n):
            rig.step()
            k_step += 1
            t.append(k_step * dt)
            y.append(rig.length(actuator))
            v.append(rig.speed(actuator))
            c.append(rig.d.ctrl[i])
    return np.array(t), np.array(y), np.array(v), np.array(c)


def step_test(rig: Rig, actuator: str, delta: float, start, ff: bool = True) -> dict:
    qpos, ctrl = start
    rig.reset(qpos, ctrl)
    tendon = rig.is_tendon(actuator)
    conv = (lambda x: x) if tendon else R2D
    unconv = (lambda x: x) if tendon else D
    q0 = rig.length(actuator)
    y0 = conv(q0)
    i = rig.aidx[actuator]
    tgt = float(np.clip(q0 + unconv(delta), *rig.sc.ctrlrange[i]))
    commanded = conv(tgt) - y0
    w0 = rig.warnings()
    t, y, v, c = _run_ticks(rig, actuator, STEP_S, lambda k: tgt, ff)
    out = step_metrics(t, conv(y), conv(v), commanded, y0)
    out.update(actuator=actuator, units="tendon" if tendon else "deg", commanded=float(commanded),
               command_max=float(conv(np.max(np.abs(c - q0))) * np.sign(commanded)),
               finite=bool(np.isfinite(rig.d.qpos).all()), warnings=rig.warnings() - w0, ff=ff)
    return out


def track_test(rig: Rig, actuator: str, delta: float, T: float, start, ff: bool = True) -> dict:
    qpos, ctrl = start
    rig.reset(qpos, ctrl)
    tendon = rig.is_tendon(actuator)
    conv = (lambda x: x) if tendon else R2D
    unconv = (lambda x: x) if tendon else D
    q0 = rig.length(actuator)
    y0 = conv(q0)
    per = 1.0 / CONTROL_HZ
    t, y, v, c = _run_ticks(rig, actuator, T + 0.6, lambda k: q0 + unconv(delta) * float(minjerk(k * per, T)), ff)
    y = conv(y)
    dt = rig.m.opt.timestep
    n = len(t)
    ref = y0 + delta * minjerk(t, T)                           # the continuous profile
    err = ref - y
    shifts = np.arange(0, int(0.25 / dt))                      # delay that best aligns the joint with the profile
    sse = [np.sum((y[s:] - ref[:n - s]) ** 2) for s in shifts]
    delay = float(shifts[int(np.argmin(sse))] * dt)
    return {"actuator": actuator, "delta": delta, "T_s": T, "max_lag": float(np.max(np.abs(err))),
            "max_lag_pct": float(100.0 * np.max(np.abs(err)) / abs(delta)),
            "lag_at_mid": float(np.interp(T / 2, t, err)), "delay_s": delay,
            "overshoot_pct": float(max(0.0, ((y - y0) / delta).max() - 1.0) * 100.0),
            "final_err": float(err[-1]), "peak_speed": float(np.abs(conv(v)).max()),
            "profile_peak_speed": float(1.875 * abs(delta) / T),
            "hold_jitter": float(y[-int(0.2 / dt):].std()), "ff": ff}


def inertia_table(rig: Rig, start) -> dict:
    qpos, ctrl = start
    rig.reset(qpos, ctrl)
    m, d = rig.m, rig.d
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    out = {}
    for j in INERTIA_JOINTS:
        if j not in rig.jidx:
            continue
        dof = rig.dof(j)
        tot, arm = float(M[dof, dof]), float(m.dof_armature[dof])
        a = rig.aidx.get(j)
        out[j] = {"M_total": tot, "armature": arm, "physical": tot - arm, "armature_share": arm / tot,
                  "damping": float(m.dof_damping[dof]),
                  "kp": float(m.actuator_gainprm[a, 0]) if a is not None else None,
                  "kv": float(-m.actuator_biasprm[a, 2]) if a is not None else None}
    return out


# ---- stress tests -------------------------------------------------------------------------------------------------
IMPACT_STAGES = ({"R_shoulder_flex": -20.0, "R_shoulder_abd": 45.0, "R_shoulder_rot": 0.0, "R_elbow_flex": 125.0,
                  "R_forearm_pron": 60.0, "R_wrist_flex": 0.0, "R_wrist_dev": 0.0},
                 {"R_shoulder_flex": 80.0}, {"R_elbow_flex": 30.0})
ARM_A = ("R_shoulder_flex", "R_shoulder_abd", "R_shoulder_rot", "R_elbow_flex", "R_forearm_pron", "R_wrist_flex",
         "R_wrist_dev")


def _record(rig: Rig, seconds: float, every: int = 1, on_step=None) -> dict:
    """Step `seconds`; track finiteness, warnings, solver iterations, the largest joint speed."""
    m, d = rig.m, rig.d
    n = int(round(seconds / m.opt.timestep))
    w0 = rig.warnings()
    hinge = np.array([rig.dof(j) for j in rig.sc.joint_names])
    vmax, it_max, it_sum = 0.0, 0, 0
    for k in range(n):
        if on_step is not None:
            on_step(k)
        rig.step()
        if not np.isfinite(d.qvel).all():
            return {"finite": False, "at_s": k * m.opt.timestep}
        vmax = max(vmax, float(np.abs(d.qvel[hinge]).max()))
        it = int(d.solver_niter[0])
        it_max = max(it_max, it)
        it_sum += it
    return {"finite": True, "warnings": rig.warnings() - w0, "max_joint_speed_deg_s": float(R2D(vmax)),
            "solver_iter_max": it_max, "solver_iter_mean": it_sum / max(n, 1)}


def _hold_jitter(rig: Rig, seconds: float = 0.5, joints=None) -> dict:
    m, d = rig.m, rig.d
    js = joints or rig.sc.joint_names
    dofs = np.array([rig.dof(j) for j in js])
    n = int(round(seconds / m.opt.timestep))
    V, Q = np.zeros((n, len(dofs))), np.zeros((n, len(dofs)))
    its = np.zeros(n)
    for k in range(n):
        rig.step()
        its[k] = d.solver_niter[0]
        V[k] = d.qvel[dofs]
        Q[k] = d.qpos[rig.sc.joint_qadr[[rig.jidx[j] for j in js]]]
    rms = np.sqrt((V ** 2).mean(axis=0))
    worst = int(np.argmax(rms))
    return {"qvel_rms_max_deg_s": float(R2D(rms[worst])), "worst": js[worst],
            "qvel_rms_mean_deg_s": float(R2D(rms.mean())), "q_sd_max_deg": float(R2D(Q.std(axis=0).max())),
            "solver_iter_mean": float(its.mean()), "solver_iter_max": int(its.max())}


def stress_swings(rig: Rig) -> dict:
    """Full-effort bang-bang of the right arm between two far-apart postures every 0.25 s at stiffness 1.5."""
    A = {"R_shoulder_flex": 100.0, "R_shoulder_abd": 60.0, "R_shoulder_rot": -40.0, "R_elbow_flex": 10.0,
         "R_forearm_pron": 70.0, "R_wrist_flex": 60.0, "R_wrist_dev": 20.0}
    B = {"R_shoulder_flex": 10.0, "R_shoulder_abd": 15.0, "R_shoulder_rot": 30.0, "R_elbow_flex": 120.0,
         "R_forearm_pron": -60.0, "R_wrist_flex": -50.0, "R_wrist_dev": -10.0}
    start = rig.pose_free("arm")
    rig.reset(*start)
    s = np.ones(6)
    s[1] = 1.5                                       # R_arm
    s[3] = 1.5                                       # R_hand
    rig.act.set_channels(rig.m, s)
    per = int(round(0.25 / rig.m.opt.timestep))

    def on_step(k):
        tgt = A if (k // per) % 2 == 0 else B
        for a, v in tgt.items():
            rig.set_target(a, v)
        if (k // per) % 2 == 0:                      # the fingers open / close with the arm
            rig.set_target("R_index_mcp_flex", 85.0)
            rig.set_target("R_index_curl", 2.5, deg=False)
        else:
            rig.set_target("R_index_mcp_flex", 0.0)
            rig.set_target("R_index_curl", 0.0, deg=False)
    out = _record(rig, 2.0, on_step=on_step)
    if out["finite"]:
        rig.run(1.0)                                 # the last swing settles, then the hold is measured
        out["hold"] = _hold_jitter(rig, 0.5, list(ARM_A))
    rig.act.set_channels(rig.m)
    return out


def stress_impact(rig: Rig) -> dict:
    """The forearm and hand thrown down onto the table top: the arm brought up behind the table's edge and over it
    (IMPACT_STAGES, 1 s each; the hand ~0.3 m above the top), then the shoulder's flexion target stepped down to 15 deg
    at stiffness 1.5: the hand hits the top at ~1-2 m/s."""
    rig.reset()
    for stage in IMPACT_STAGES:
        for a, v in stage.items():
            rig.set_target(a, v)
        rig.run(1.0)
    hand = rig.m.body("RightHand").id
    lifted = rig.d.xpos[hand].copy()
    s = np.ones(6)
    s[1] = 1.5
    rig.act.set_channels(rig.m, s)
    rig.set_target("R_shoulder_flex", 15.0)
    arm = rig.body_subtree("RightShoulder")
    table = {b for b in range(rig.m.nbody) if "table" in rig.m.body(b).name.lower()}
    peakF, peakP, tF = 0.0, 0.0, None
    n = int(round(1.5 / rig.m.opt.timestep))
    w0 = rig.warnings()
    vmax, it_max = 0.0, 0
    for k in range(n):
        rig.step()
        F, P = rig.contact_force(arm, table)
        if F > peakF:
            peakF, tF = F, k * rig.m.opt.timestep
        peakP = max(peakP, P)
        vmax = max(vmax, float(np.linalg.norm(rig.d.cvel[hand][3:])))
        it_max = max(it_max, int(rig.d.solver_niter[0]))
    Fend, Pend = rig.contact_force(arm, table)
    out = {"finite": bool(np.isfinite(rig.d.qpos).all()), "warnings": rig.warnings() - w0,
           "hand_lifted_pos": lifted.tolist(), "peak_force_N": peakF, "t_peak_s": tF, "peak_penetration_mm": peakP,
           "rest_force_N": Fend, "rest_penetration_mm": Pend, "hand_peak_speed_m_s": vmax, "solver_iter_max": it_max,
           "hold": _hold_jitter(rig, 0.5, list(ARM_A))}
    rig.act.set_channels(rig.m)
    return out


def stress_fist(rig: Rig) -> dict:
    """Every right-hand flexor at full effort from the free arm (targets past closure): a fist, the fingers on the
    palm and the thumb on the fingers (a rigid object to the fingers)."""
    start = rig.pose_free("arm")
    rig.reset(*start)
    hand_acts = [a for a in rig.sc.actuator_names if a.startswith("R_") and rig.sc.actuator_meta[rig.aidx[a]]
                 .get("grip_channel")]
    for a in hand_acts:
        i = rig.aidx[a]
        rig.d.ctrl[i] = rig.sc.ctrlrange[i][1]
    out = _record(rig, 1.0)
    hand = rig.body_subtree("RightHand")
    out["hand_internal_force_N"] = rig.contact_force(hand, hand)[0] / 2 if out["finite"] else None
    joints = [j for j in rig.sc.joint_names if j.startswith("R_") and any(f in j for f in ("thumb", "index", "middle",
                                                                                           "ring", "little"))]
    out["hold"] = _hold_jitter(rig, 0.5, joints) if out["finite"] else None
    return out


def quiet_hold(rig: Rig, seconds: float = 3.0) -> dict:
    """The scene's settled start held for `seconds`: drift of the root and of every hinge, speeds at the end."""
    rig.reset()
    q0 = rig.d.qpos.copy()
    rec = _record(rig, seconds - 0.5)
    jit = _hold_jitter(rig, 0.5)
    qa = rig.sc.joint_qadr
    ra = rig.sc.root_qadr
    rec.update(jit)
    rec["root_drift_mm"] = float(np.linalg.norm(rig.d.qpos[ra:ra + 3] - q0[ra:ra + 3]) * 1000)
    dq = R2D(np.abs(rig.d.qpos[qa] - q0[qa]))
    k = int(np.argmax(dq))
    rec["joint_drift_max_deg"] = float(dq[k])
    rec["joint_drift_worst"] = rig.sc.joint_names[k]
    return rec


# ---- start pose ---------------------------------------------------------------------------------------------------
ARM_JOINTS = ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex",
              "wrist_dev")


def start_pose(rig: Rig) -> dict:
    """The seated start: arm angles and their margins to the range, hand contacts at the posed and the settled state,
    a 3 s settle, and a 40 deg abduction step of each arm from it."""
    m, d = rig.m, rig.d
    out = {"angles_deg": {}, "limit_margin_deg": {}}
    rig.reset(rig.sc.pose_qpos, rig.sc.init_ctrl)
    for s in "RL":
        for j in ARM_JOINTS:
            n = f"{s}_{j}"
            q = rig.q(n)
            lo, hi = rig.sc.joint_ranges[rig.jidx[n]]
            out["angles_deg"][n] = round(float(R2D(q)), 2)
            out["limit_margin_deg"][n] = round(float(R2D(min(q - lo, hi - q))), 2)
    R, L = rig.body_subtree("RightHand"), rig.body_subtree("LeftHand")
    thighs = {m.body("RightLeg").id, m.body("LeftLeg").id}

    def contacts():
        return {"hand_hand_N": rig.contact_force(R, L)[0], "right_hand_thigh_N": rig.contact_force(R, thighs)[0],
                "left_hand_thigh_N": rig.contact_force(L, thighs)[0],
                "right_hand_any_N": rig.contact_force(R)[0], "left_hand_any_N": rig.contact_force(L)[0]}
    out["posed_contacts"] = contacts()
    # minimum distance between the two hands' colliders
    gR = [g for g in range(m.ngeom) if m.geom_bodyid[g] in R and m.geom_contype[g] | m.geom_conaffinity[g]]
    gL = [g for g in range(m.ngeom) if m.geom_bodyid[g] in L and m.geom_contype[g] | m.geom_conaffinity[g]]
    ft = np.zeros(6)
    out["hand_gap_mm"] = float(min(mujoco.mj_geomDistance(m, d, a, b, 0.2, ft) for a in gR for b in gL) * 1000)
    rig.reset()
    out["settled_contacts"] = contacts()
    out["settle_3s"] = quiet_hold(rig, 3.0)
    out["settled_contacts_after_3s"] = contacts()
    out["abduction_step"] = {}
    for s in "RL":
        rig.reset()
        a = f"{s}_shoulder_abd"
        q0 = R2D(rig.q(a))
        rig.set_target(a, q0 + 40.0)
        rig.run(1.5)
        out["abduction_step"][s] = {"from_deg": float(q0), "reached_deg": float(R2D(rig.q(a))),
                                    "short_deg": float(q0 + 40.0 - R2D(rig.q(a))),
                                    "hand_hand_N": rig.contact_force(R, L)[0]}
    return out


# ---- the functional suite's protocols through env.step's command shaping -----------------------------------------
def shaped_functional_rig(variant: str = "smplx_v3", **kw):
    """A hoigenbench.validation.functional.Rig whose targets are kept apart from data.ctrl and turned into the actuator
    command once per 60 Hz tick by servo.FeedForward (velocity feed-forward and, below s = 1, the relaxed setpoint),
    exactly as env.step does under dynamics v3. The functional suite's own Rig writes ctrl directly and so measures the
    servo alone."""
    import math as _m
    from hoigenbench.sim.env import physics_step
    from hoigenbench.sim.servo import feedforward
    from hoigenbench.validation.functional import Rig as _Rig

    class ShapedRig(_Rig):
        def reset(self, qpos=None, qvel=None, ctrl=None):
            super().reset(qpos, qvel, ctrl)
            self.u = self.d.ctrl.copy()
            self.ff = feedforward(self.m, CONTROL_HZ, self.act)
            self.ff.reset(self.u)
            self._k = 0

        def set_target(self, a, deg):
            i = self.aidx[a]
            self.u[i] = float(np.clip(_m.radians(deg), *self.sc.ctrlrange[i]))
            return _m.degrees(self.u[i])

        def target(self, a):
            return _m.degrees(float(self.u[self.aidx[a]]))

        def hold_here(self, prefix=None):
            for i, j in enumerate(self.sc.actuator_joint):
                if j >= 0 and (prefix is None or self.sc.actuator_names[i].startswith(prefix)):
                    self.u[i] = float(np.clip(self.d.qpos[self.sc.joint_qadr[j]], *self.sc.ctrlrange[i]))

        def snapshot(self):
            return self.d.qpos.copy(), self.d.qvel.copy(), self.u.copy()

        def step(self, n=1):
            per = 1.0 / CONTROL_HZ
            for _ in range(n):
                t0, t1 = self._k * self.dt, (self._k + 1) * self.dt
                if self._k == 0 or int(t1 / per + 1e-9) != int(t0 / per + 1e-9):      # a new policy tick
                    self.d.ctrl[:] = self.ff.command(self.u, self.d)
                physics_step(self.m, self.d, self.sc.root_dof, self.sc.hooks, 1, None, self.act)
                self._k += 1

    return ShapedRig(variant, **kw)


# ---- impedance tests (2026-11-13; body option impedance v3 vs v4) ---------------------------------------------------
# HOLD_ARM: holding a glass in front of the body over the table (shoulder flexion 45, abduction 15, elbow 55,
# forearm and wrist neutral): the hand ~0.5 m in front of the shoulder and ~8 cm above the table top, reached from the
# seated start through IMPACT_STAGES[0] (behind the table's edge) and a higher shoulder flexion, touching nothing
HOLD_ARM = {"R_shoulder_flex": 45.0, "R_shoulder_abd": 15.0, "R_shoulder_rot": 0.0, "R_elbow_flex": 55.0,
            "R_forearm_pron": 0.0, "R_wrist_flex": 0.0, "R_wrist_dev": 0.0}
ARM_ACTS = ("R_clav_elev", "R_clav_prot", "R_shoulder_flex", "R_shoulder_abd", "R_shoulder_rot", "R_elbow_flex",
            "R_forearm_pron", "R_wrist_flex", "R_wrist_dev")


def _channels(rig: Rig, s_arm: float, s_hand: float | None = None) -> None:
    s = np.ones(6)
    s[1] = s_arm
    s[3] = s_arm if s_hand is None else s_hand
    rig.act.set_channels(rig.m, s)


def push_test(rig: Rig, s_arm: float = 1.0, force_N: float = 20.0, seconds: float = 2.5) -> dict:
    """push_kp1_vs_human.json's protocol: the free right arm (FREE_ARM_LOW, targets held), a static force on the hand
    (xfrc_applied at the hand's centre of mass) horizontal towards the body (world -y; the subject faces +y; 52 deg
    from the forearm axis, 67 deg from the shoulder-hand line), applied as a step and held. Displacement of the hand's centre of mass: at 0.06 / 0.1 / 0.2 / 0.3 s (the window of people's
    perturbation estimates: 60-250 ms after onset, before voluntary correction), the peak and the steady value (mean
    of the last 0.5 s, the servo alone: the rig makes no voluntary correction). Endpoint stiffness = F / displacement
    along F."""
    rig.reset()
    _channels(rig, s_arm)
    for k, v in FREE_ARM_LOW.items():
        rig.set_target(k, v)
    rig.run(2.0)
    m, d = rig.m, rig.d
    hand = m.body("RightHand").id
    fa, sh = m.body("RightForeArm").id, m.body("RightArm").id
    arm = rig.body_subtree("RightShoulder")
    contact0 = rig.contact_force(arm)[0]
    F = np.array([0.0, -force_N, 0.0])
    u = F / force_N
    p0 = d.xipos[hand].copy()
    fa_axis = d.xpos[hand] - d.xpos[fa]
    sh_line = d.xpos[hand] - d.xpos[sh]
    ang = lambda a, b: float(np.degrees(np.arccos(abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b))))
    dt = m.opt.timestep
    n = int(round(seconds / dt))
    disp = np.zeros((n, 3))
    for k in range(n):
        d.xfrc_applied[hand, :3] = F
        rig.step()
        disp[k] = d.xipos[hand] - p0
    d.xfrc_applied[hand, :3] = 0.0
    along = disp @ u
    t = (np.arange(n) + 1) * dt
    steady = float(along[t > seconds - 0.5].mean())
    k63 = np.nonzero(along >= 0.632 * steady)[0]
    out = {"s_arm": s_arm, "force_N": force_N, "direction": "world -y (horizontal, towards the body)",
           "arm_contact_N_before": contact0, "arm_contact_N_end": rig.contact_force(arm)[0],
           "angle_to_forearm_deg": ang(F, fa_axis), "angle_to_shoulder_hand_line_deg": ang(F, sh_line),
           "steady_disp_mm": steady * 1000, "steady_disp_norm_mm": float(np.linalg.norm(disp[t > seconds - 0.5].mean(0)) * 1000),
           "peak_disp_mm": float(along.max() * 1000), "t63_s": float(t[k63[0]]) if len(k63) else None,
           "endpoint_stiffness_N_per_m": force_N / max(steady, 1e-9)}
    for tw in (0.06, 0.1, 0.2, 0.3):
        x = float(np.interp(tw, t, along))
        out[f"disp_at_{int(tw * 1000)}ms_mm"] = x * 1000
        out[f"stiffness_at_{int(tw * 1000)}ms_N_per_m"] = force_N / max(x, 1e-9)
    rig.act.set_channels(rig.m)
    return out


def _tick_loop(rig: Rig, seconds: float, on_tick, ff: bool = True, on_step=None):
    """Policy ticks at CONTROL_HZ through env.step's command shaping; on_tick(k, t, u) edits the targets u in place
    (and may set loads); on_step() runs after every physics step."""
    from hoigenbench.sim.servo import feedforward
    dt = rig.m.opt.timestep
    per = 1.0 / CONTROL_HZ
    u = rig.d.ctrl.copy()
    fw = feedforward(rig.m, CONTROL_HZ, rig.act)
    fw.reset(u)
    for k in range(int(round(seconds * CONTROL_HZ))):
        on_tick(k, k * per, u)
        rig.d.ctrl[:] = fw.command(u, rig.d) if (ff and fw.ok) else u
        n = int(round((k + 1) * per / dt)) - int(round(k * per / dt))
        if on_step is None:
            rig.step(n)
        else:
            for _ in range(n):
                rig.step()
                on_step()


def load_test(rig: Rig, mass_kg: float, s_arm: float = 1.0, correct: bool = False, t_on: float = 0.5,
              t_off: float = 2.5, seconds: float = 4.0, ramp: float = 0.15) -> dict:
    """A held load appearing in the hand (a glass lifted off the table into it): HOLD_ARM, then a downward force
    m g on the hand's centre of mass ramped in over `ramp` s at t_on, held, ramped out at t_off (put down). The load
    is a force (no inertia), as the internal model does not know it either. correct=True: the policy corrects its
    targets like a person holding a posture voluntarily: from 150 ms after the load (reaction time) an integral of
    the arm's joint errors with a 0.3 s time constant. Hand drop (vertical, mm, + down) and joint errors."""
    rig.reset()
    _channels(rig, s_arm)
    for stage in (IMPACT_STAGES[0], {"R_shoulder_flex": HOLD_ARM["R_shoulder_flex"] + 20.0}, HOLD_ARM):
        for k, v in stage.items():
            rig.set_target(k, v)
        rig.run(1.0)
    rig.run(1.0)
    m, d = rig.m, rig.d
    hand = m.body("RightHand").id
    arm = rig.body_subtree("RightShoulder")
    z0 = float(d.xipos[hand][2])
    cmax = [rig.contact_force(arm)[0]]
    goal = {a: rig.d.ctrl[rig.aidx[a]] for a in ARM_ACTS}
    lat, Ti = 0.15, 0.3
    zs, ts = [], []

    def on_tick(k, t, u):
        f = np.clip((t - t_on) / ramp, 0.0, 1.0) - np.clip((t - t_off) / ramp, 0.0, 1.0)
        d.xfrc_applied[hand, 2] = -mass_kg * 9.81 * f
        if correct and t >= t_on + lat:
            for a in ARM_ACTS:
                i = rig.aidx[a]
                u[i] += (1.0 / CONTROL_HZ / Ti) * (goal[a] - rig.length(a))
        zs.append(z0 - float(d.xipos[hand][2]))
        ts.append(t)
        if k % 6 == 0:
            cmax[0] = max(cmax[0], rig.contact_force(arm)[0])
    _tick_loop(rig, seconds, on_tick)
    d.xfrc_applied[hand, :] = 0.0
    z, t = np.array(zs) * 1000, np.array(ts)
    hold = (t > t_off - 0.3) & (t <= t_off)
    after = t > t_off
    on = (t > t_on) & (t <= t_off)
    k_pk = int(np.argmax(np.where(on, z, -np.inf)))
    out = {"mass_kg": mass_kg, "s_arm": s_arm, "correct": correct, "hand_z_m": z0, "arm_contact_N_max": cmax[0],
           "peak_drop_mm": float(z[k_pk]),
           "t_peak_s": float(t[k_pk] - t_on), "drop_end_of_hold_mm": float(z[hold].mean()),
           "rise_after_release_mm": float(-z[after].min()), "residual_at_end_mm": float(z[-1])}
    if correct:
        within = np.nonzero(on & (t > t[k_pk]) & (np.abs(z) <= 2.0))[0]
        out["recovered_to_2mm_s"] = float(t[within[0]] - t_on) if len(within) else None
    rig.act.set_channels(rig.m)
    return out


def table_press(rig: Rig, s_arm: float = 1.0, T: float = 0.6) -> dict:
    """The hand lowered onto the table by a planned movement whose end lies below the table top (an aiming error of
    the plan): from IMPACT_STAGES' pose over the table, the shoulder's flexion target goes 80 -> 15 deg in T s
    (minimum jerk, through env.step's shaping), then held 1.5 s. Per physics step: the peak contact force (the impact;
    set by the hand's speed, its effective mass and the 2 ms contact, not by kp), the hand's speed at first contact,
    the force at the end (the press a held target past contact produces: kp x the target's depth) and the deepest
    penetration."""
    rig.reset()
    for stage in IMPACT_STAGES:
        for a, v in stage.items():
            rig.set_target(a, v)
        rig.run(1.0)
    _channels(rig, s_arm)
    rig.run(0.3)
    arm = rig.body_subtree("RightShoulder")
    table = {b for b in range(rig.m.nbody) if "table" in rig.m.body(b).name.lower()}
    i = rig.aidx["R_shoulder_flex"]
    q0 = rig.d.ctrl[i]
    q1 = D(15.0)
    rec = {"F": [], "P": [], "t": []}
    hand = rig.m.body("RightHand").id

    def on_tick(k, t, u):
        u[i] = q0 + (q1 - q0) * float(minjerk(t, T))

    t0 = float(rig.d.time)

    def on_step():
        F, P = rig.contact_force(arm, table)
        rec["F"].append(F)
        rec["P"].append(P)
        rec["t"].append(float(rig.d.time) - t0)
        rec.setdefault("v", []).append(float(np.linalg.norm(rig.d.cvel[hand][3:])))
    _tick_loop(rig, T + 1.5, on_tick, on_step=on_step)
    F, P, t, v = np.array(rec["F"]), np.array(rec["P"]), np.array(rec["t"]), np.array(rec["v"])
    k = int(np.argmax(F))
    first = np.nonzero(F > 0.5)[0]
    n_end = int(round(0.2 / rig.m.opt.timestep))
    out = {"s_arm": s_arm, "T_s": T, "peak_force_N": float(F[k]), "t_peak_s": float(t[k]),
           "end_force_N": float(F[-n_end:].mean()), "max_penetration_mm": float(P.max()),
           "first_contact_s": float(t[first[0]]) if len(first) else None,
           "hand_speed_at_contact_m_s": float(v[max(first[0] - 1, 0)]) if len(first) else None,
           "finite": bool(np.isfinite(rig.d.qpos).all()), "warnings": rig.warnings()}
    rig.act.set_channels(rig.m)
    return out


def tick_cost(rig: Rig, seconds: float = 2.0) -> dict:
    """Wall time per policy tick of the rig's scene holding still through env.step's shaping (no water)."""
    rig.reset()
    t0 = time.perf_counter()
    _tick_loop(rig, seconds, lambda k, t, u: None)
    n = int(round(seconds * CONTROL_HZ))
    return {"ms_per_tick": (time.perf_counter() - t0) / n * 1000, "ticks": n}


def impedance_suite(rig: Rig) -> dict:
    out = {"push": {f"s{s}": push_test(rig, s) for s in (0.5, 1.0, 1.5)},
           "load": {}, "press": {f"s{s}_T{T}": table_press(rig, s, T) for s in (0.5, 1.0, 1.5) for T in (0.6, 1.2)},
           "cost": tick_cost(rig)}
    for mass in (0.3, 0.6):
        for s in (1.0, 1.5):
            out["load"][f"{mass}kg_s{s}"] = load_test(rig, mass, s)
        out["load"][f"{mass}kg_s1.0_corrected"] = load_test(rig, mass, 1.0, correct=True)
    return out


# ---- driver -------------------------------------------------------------------------------------------------------
def run(subject: dict | None = None, preset: str = "v3", dynamics: str | None = None,
        only: tuple[str, ...] = ("inertia", "steps", "track", "stress", "start"), extra: dict | None = None) -> dict:
    body = {"preset": preset, **(extra or {})}
    if dynamics:
        body["dynamics"] = dynamics
    t0 = time.time()
    rig = Rig(subject, body)
    res = {"subject": dict(subject or SMPLX), "body": body, "resolved": rig.sc.body.options,
           "dt": float(rig.m.opt.timestep), "integrator": int(rig.m.opt.integrator), "refs": REFS}
    starts = {}

    def start(p):
        if p not in starts:
            starts[p] = rig.pose_free(p)
        return starts[p]
    if "inertia" in only:
        res["inertia"] = inertia_table(rig, start("arm"))
    if "steps" in only:
        res["steps"] = {}
        for label, a, delta, post in STEPS:
            if a in rig.aidx:
                r = step_test(rig, a, delta, start(post))
                r["ref"] = ref_key(a)
                res["steps"][label] = r
    if "track" in only:
        res["track"] = {lab: track_test(rig, a, dl, T, start(p)) for lab, a, dl, T, p in TRACKS if a in rig.aidx}
        res["track_no_ff"] = {lab: track_test(rig, a, dl, T, start(p), ff=False) for lab, a, dl, T, p in TRACKS
                              if a in rig.aidx}
    if "stress" in only:
        res["stress"] = {"swings": stress_swings(rig), "impact": stress_impact(rig), "fist": stress_fist(rig),
                         "quiet_hold": quiet_hold(rig)}
    if "start" in only:
        res["start"] = start_pose(rig)
    if "impedance" in only:
        res["impedance"] = impedance_suite(rig)
    res["wall_s"] = time.time() - t0
    return res


def table(res: dict) -> str:
    lines = []
    if "steps" in res:
        lines.append(f"{'step':32s} {'t63':>6s} {'t90':>6s} {'peak':>8s} {'over%':>6s} {'err':>6s}  ref")
        for k, r in res["steps"].items():
            ref = REFS.get(r.get("ref") or "", {})
            f = lambda x: f"{x:6.3f}" if x is not None else "     -"
            lines.append(f"{k:32s} {f(r['t63_s'])} {f(r['t90_s'])} {r['peak_speed']:8.1f} {r['overshoot_pct']:6.1f} "
                         f"{r['final_err']:6.2f}  t90 {ref.get('t90_s')} peak {ref.get('peak_deg_s')}")
    for key in ("track", "track_no_ff"):
        if key not in res:
            continue
        lines.append(f"{'min-jerk (' + key + ')':32s} {'lag':>6s} {'lag%':>6s} {'delay':>6s} {'over%':>6s} {'peak':>8s} "
                     f"{'profile':>8s}")
        for k, r in res[key].items():
            lines.append(f"{k:32s} {r['max_lag']:6.2f} {r.get('max_lag_pct', 0):6.1f} {r['delay_s']:6.3f} "
                         f"{r['overshoot_pct']:6.1f} {r['peak_speed']:8.1f} {r['profile_peak_speed']:8.1f}")
    if "inertia" in res:
        lines.append(f"{'dof':20s} {'M':>9s} {'arm':>9s} {'share':>6s} {'damp':>6s} {'kp':>7s} {'kv':>7s}")
        for k, r in res["inertia"].items():
            lines.append(f"{k:20s} {r['M_total']:9.2e} {r['armature']:9.2e} {r['armature_share']:6.2f} "
                         f"{r['damping']:6.3f} {r['kp'] or 0:7.2f} {r['kv'] or 0:7.3f}")
    if "stress" in res:
        lines.append(json.dumps(res["stress"], indent=1, default=float))
    if "start" in res:
        lines.append(json.dumps(res["start"], indent=1, default=float))
    return "\n".join(lines)


def _subject(s: str | None) -> dict:
    if not s:
        return dict(SMPLX)
    if s == "c000":
        return dict(C000)
    a, b, c = s.split("/")
    return {"set": a, "version": b, "id": c}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subject", default=None, help="set/version/id or c000 (default smplx/v1_1/neutral)")
    ap.add_argument("--preset", default="v3")
    ap.add_argument("--dynamics", default=None, help="body option dynamics on top of the preset (v2 | v3)")
    ap.add_argument("--only", default="inertia,steps,track,stress,start")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--tag", default="")
    ap.add_argument("--body", action="append", default=[], metavar="KEY=VALUE",
                    help="more body options on top of the preset (e.g. impedance=v4)")
    a = ap.parse_args(argv)
    subj = _subject(a.subject)
    extra = dict(kv.split("=", 1) for kv in a.body)
    res = run(subj, a.preset, a.dynamics, tuple(a.only.split(",")), extra)
    print(table(res))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{subj['id']}_{a.preset}_dyn{a.dynamics or 'preset'}{a.tag}.json"
    (out / name).write_text(json.dumps(res, indent=1, default=float))
    print("->", out / name, f"({res['wall_s']:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
