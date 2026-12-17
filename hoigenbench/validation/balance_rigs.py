"""Balance rigs for the standing body's balance v2: what the healthy standing adult can do with
`body: {preset: v3, stance: standing, balance: v2}` against the v1 controller (`balance: v1`, the default).

    python -m hoigenbench.validation.balance_rigs lean     # fore-aft / sideways lean commands: overshoot, settling
    python -m hoigenbench.validation.balance_rigs forces   # sustained hand forces (push / pull / sideways; rig)
    python -m hoigenbench.validation.balance_rigs pulses   # brief hand-force pulses (gasket proxies; rig)
    python -m hoigenbench.validation.balance_rigs fridge [--seeds 1-16]   # milk_to_fridge's refrigerator, 48 N gasket breakaway
    python -m hoigenbench.validation.balance_rigs falls    # fall detector: controlled lowering vs induced falls
    python -m hoigenbench.validation.balance_rigs low [--seeds ...]       # squat / hip-hinge low reach (skill)

Every run goes through hoigenbench.sim.env.Env (the body a policy drives), sway off. Rigs are labelled: a horizontal
force on the hand link (xfrc_applied) stands in for a door; the fridge rig couples the hand to the real door handle by a
spring-damper (a rig grip, applied as equal and opposite forces on both bodies every physics step; never in a task),
so the force the hand feels is the door's own gasket, hinge and inertia. Results: results/standing/b2/*.json.
Labels: measured / validated / derived / chosen / rig.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "standing" / "b2"
G = 9.81
FEET_XY = (0.0, -0.30)          # SB's standing spot (heels' midpoint), toes 7.5 cm behind a counter edge at y = 0


class _Task:
    def __init__(self, spec):
        self.id, self.spec, self.text = spec["id"], spec, ""


# the skill library's scene model wants a table: a small one 3 m in front, out of everything's way
FAR_TABLE = {"name": "table", "type": "table", "params": {"width": 0.4, "depth": 0.4, "height": 0.5,
                                                          "pos": [0.0, 3.0, 0.0]}}


def spec(balance: str = "v2", feet_xy=FEET_XY, furniture=(), objects=(), duration: float = 30.0) -> dict:
    furniture = list(furniture) if any(f.get("name") == "table" for f in furniture) else [FAR_TABLE, *furniture]
    body = {"preset": "v3", "stance": "standing"}
    if balance != "v1":
        body["balance"] = balance
    return {"id": "balance_rig", "subject": {"set": "smplx", "version": "v1_1", "id": "neutral"}, "body": body,
            "episode": {"duration_s": duration, "control_hz": 60, "sim_dt": 0.002},
            "physics": {"noslip_iterations": 10, "iterations": 300}, "assist": False,
            "initial_pose": "standing", "initial_pose_args": {"feet_xy": [float(feet_xy[0]), float(feet_xy[1])]},
            "scene": {"furniture": list(furniture), "objects": list(objects)}}


_CACHE: dict = {}


def make_env(balance: str = "v2", feet_xy=FEET_XY, furniture=(), objects=(), duration: float = 30.0,
             stance_end: bool = False, task=None):
    """A reset standing env. Bare scenes (no task given) are cached per (balance, feet, furniture, objects) and reset
    (an env build takes ~7 s; reset restores the settled initial state and the balance controller)."""
    from hoigenbench.sim.env import Env
    if task is not None:
        env = Env(task)
    else:
        key = json.dumps([balance, [round(float(v), 4) for v in feet_xy], list(furniture), list(objects)], sort_keys=True)
        env = _CACHE.get(key)
        if env is None:
            env = _CACHE[key] = Env(_Task(spec(balance, feet_xy, furniture, objects, 120.0)))
            if len(_CACHE) > 4:
                _CACHE.pop(next(iter(_CACHE)))
    env.stance_end = stance_end
    env.data.xfrc_applied[:] = 0.0
    obs = env.reset()
    return env, obs


def minjerk(a: float) -> float:
    a = float(np.clip(a, 0.0, 1.0))
    return a * a * a * (10 - 15 * a + 6 * a * a)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(max(0.0, c - hw), 3), round(min(1.0, c + hw), 3))


def idx(env, *names):
    n = list(env.info["actuator_names"])
    return [n.index(k) for k in names]


def lean_delta(env, ap_m: float = 0.0, ml_m: float = 0.0) -> np.ndarray:
    """Target changes (actuator space) for a lean of ap_m forward / ml_m to the right (balance v2's commands; the same
    rule as skills.standing.lean_targets): ankle_plantar -ap/h; hip_abd -+delta and ankle_inv +delta with
    delta = -ml / (K_ML_LEAN L_hip)."""
    from hoigenbench.sim import stance
    b = env.balance
    du = np.zeros(len(env.info["actuator_names"]))
    ia = idx(env, "R_ankle_plantar", "L_ankle_plantar")
    du[ia] = -ap_m / b.h
    if ml_m:
        L = getattr(b, "L_hip", 0.78)
        d = -ml_m / (stance.K_ML_LEAN * L)
        ih, ii = idx(env, "R_hip_abd", "L_hip_abd"), idx(env, "R_ankle_inv", "L_ankle_inv")
        du[ih] = [d, -d]
        du[ii] = [d, d]
    return du


def _series(env, obs, rows):
    e = obs["extra"]
    rows["com"].append(e["stance_com"])
    rows["cop"].append(e["stance_cop"])
    rows["margin"].append(e["stance_margin"])
    rows["lost"].append(e["stance_lost"])


# =====================================================================================================================
# 1. lean commands
# =====================================================================================================================
def lean_trial(ap_m: float = 0.0, ml_m: float = 0.0, T: float = 1.0, balance: str = "v2", feet_xy=FEET_XY,
               t0: float = 1.5, hold: float = 6.0) -> dict:
    """A lean command ramped (minimum jerk) over T from t0, held: COM final shift, overshoot past the final value,
    settling time (within 10 % of the shift or 3 mm), smallest margin, stance."""
    env, obs = make_env(balance, feet_xy, duration=t0 + T + hold + 1)
    u0 = np.asarray(obs["targets"], float).copy()
    du = lean_delta(env, ap_m, ml_m)
    rows = {"com": [], "cop": [], "margin": [], "lost": []}
    ts = []
    for k in range(int(round((t0 + T + hold) * env.control_hz))):
        t = (k + 1) / env.control_hz
        obs = env.step(u0 + minjerk((t - t0) / T) * du)
        _series(env, obs, rows)
        ts.append(t)
    ts = np.array(ts)
    com = np.asarray(rows["com"], float)
    c0 = com[(ts > t0 - 0.5) & (ts <= t0)].mean(0)
    fin = com[ts > ts[-1] - 1.0].mean(0)
    ax = 0 if abs(ap_m) >= abs(ml_m) else 1
    cmd = ap_m if ax == 0 else ml_m
    d = fin[ax] - c0[ax]
    sg = 1.0 if cmd >= 0 else -1.0
    after = ts >= t0
    over = float(max(0.0, (sg * (com[after, ax] - fin[ax])).max()))
    tol = max(0.1 * abs(d), 0.003)
    bad = np.flatnonzero(np.abs(com[:, ax] - fin[ax]) > tol)
    settle = float(ts[bad[-1]] - (t0 + T)) if len(bad) else 0.0
    lost = [int(x) for x in rows["lost"] if x]
    return {"balance": balance, "ap_cmd_mm": 1e3 * ap_m, "ml_cmd_mm": 1e3 * ml_m, "T": T,
            "lost": lost[0] if lost else 0, "lost_kind": env.balance.lost_info.get("kind"),
            "shift_mm": round(1e3 * d, 1), "overshoot_mm": round(1e3 * over, 1),
            "overshoot_pct": round(100 * over / max(abs(d), 1e-6), 1), "settle_after_ramp_s": round(settle, 2),
            "margin_min_mm": round(1e3 * float(np.nanmin(rows["margin"])), 1),
            "fbos_mm": (1e3 * np.asarray(env.balance.box)).round(1).tolist()}


LEAN_CASES = [dict(ap_m=a) for a in (0.02, 0.04, 0.06, 0.07, 0.08, -0.02, -0.03, -0.04)] + \
             [dict(ml_m=m) for m in (0.01, 0.02, 0.03, -0.01, -0.02, -0.03)] + \
             [dict(ap_m=a, T=0.6) for a in (0.04, -0.03)]


def lean_study(out: Path | None = OUT) -> dict:
    rows = []
    for c in LEAN_CASES:
        for bal in ("v2", "v1"):
            if bal == "v1" and c.get("ml_m"):
                continue
            r = lean_trial(balance=bal, **c)
            print(json.dumps(r), flush=True)
            rows.append(r)
    res = {"rows": rows, "note": "lean command ramped by minimum jerk over T from 1.5 s, held 6 s; v1 = the first "
                                 "controller (ankle targets only); v2 sideways = hip_abd / ankle_inv targets (lean_delta)"}
    _save(out, "lean.json", res)
    return res


# =====================================================================================================================
# 2. sustained hand forces and brief pulses (rig: xfrc_applied on the right hand link)
# =====================================================================================================================
DIRS = {"push": (0, -1, 0), "pull": (0, 1, 0), "right": (1, 0, 0), "left": (-1, 0, 0)}


def _door_arm(env, obs, grip=(0.17, 0.15, 1.0)):
    from hoigenbench.skills.kin import Pose
    from hoigenbench.validation.standing_tasks import context
    ctx = context(env, obs)
    kin = ctx.kin
    kin.sync(obs["mj_qpos"])
    kin.set_commanded(ctx.cmd.targets)
    sol = kin.solve("R", Pose(np.array(grip, float), np.array([[0, 0, 1.0], [-1.0, 0, 0], [0, -1.0, 0]])),
                    trunk=False, w_rot=0.05, iters=200, restarts=True)
    u1 = np.asarray(obs["targets"], float).copy()
    names = list(env.info["actuator_names"])
    for k, v in sol.targets.items():
        u1[names.index(k)] = v
    return u1


def force_trial(direction: str, newton: float, balance: str = "v2", lean_ap: float = 0.0, lean_ml: float = 0.0,
                arm: str = "hang", ramp: float = 1.0, hold: float = 5.0, t_force: float = 3.0,
                profile: str = "sustained", hold_s: float = 0.2, feet_xy=FEET_XY) -> dict:
    """profile 'sustained': ramped over `ramp` s from t_force, held `hold` s (SB's forces.json protocol);
    'pulse': ramp 0.15 s up, hold_s, 0.15 s down, then 3 s free (SB's force_pulses.json protocol). Lean commands
    ramped over 1.5 s from 0.5 s (before the force: an anticipatory lean)."""
    T_end = t_force + (ramp + hold if profile == "sustained" else 0.3 + hold_s + 3.0)
    env, obs = make_env(balance, feet_xy, duration=T_end + 1)
    u0 = np.asarray(obs["targets"], float).copy()
    u1 = _door_arm(env, obs) if arm == "door" else u0.copy()
    du = lean_delta(env, lean_ap, lean_ml)
    hand = env.model.body("RightHand").id
    vec = np.asarray(DIRS[direction], float)
    rows = {"com": [], "cop": [], "margin": [], "lost": []}
    ts = []
    for k in range(int(round(T_end * env.control_hz))):
        t = (k + 1) / env.control_hz
        u = u0 + minjerk(t / 1.5) * (u1 - u0) + minjerk((t - 0.5) / 1.5) * du
        if profile == "sustained":
            a = minjerk((t - t_force) / ramp)
        else:
            a = minjerk((t - t_force) / 0.15) - minjerk((t - t_force - 0.15 - hold_s) / 0.15)
        env.data.xfrc_applied[:] = 0.0
        env.data.xfrc_applied[hand, :3] = newton * a * vec
        obs = env.step(u)
        _series(env, obs, rows)
        ts.append(t)
    ts = np.array(ts)
    R = {k: np.asarray(v, float) for k, v in rows.items()}
    lost = [int(x) for x in R["lost"] if x]
    held = ts > ts[-1] - 1.5
    return {"balance": balance, "dir": direction, "N": newton, "profile": profile,
            **({"hold_s": hold_s} if profile == "pulse" else {}), "arm": arm,
            "lean_mm": [1e3 * lean_ap, 1e3 * lean_ml], "lost": lost[0] if lost else 0,
            "lost_kind": env.balance.lost_info.get("kind"),
            "t_lost_after_onset": round(float(env.balance.lost_t - t_force), 2) if lost else None,
            "margin_min_mm": round(1e3 * float(np.nanmin(R["margin"])), 1),
            "com_ap_range_mm": [round(1e3 * float(R["com"][ts > t_force, 0].min()), 1),
                                round(1e3 * float(R["com"][ts > t_force, 0].max()), 1)],
            "cop_ap_range_mm": [round(1e3 * float(np.nanmin(R["cop"][ts > t_force, 0])), 1),
                                round(1e3 * float(np.nanmax(R["cop"][ts > t_force, 0])), 1)],
            "com_end_mm": (1e3 * R["com"][held].mean(0)).round(1).tolist() if not lost else None,
            "cop_end_mm": (1e3 * np.nanmean(R["cop"][held], 0)).round(1).tolist() if not lost else None}


FORCE_CASES = [("push", 20, 0, "hang"), ("push", 30, 0, "hang"), ("push", 40, 0, "hang"), ("push", 40, 0.045, "hang"),
               ("push", 60, 0.06, "hang"), ("push", 80, 0.07, "hang"), ("pull", 20, 0, "hang"),
               ("pull", 30, 0, "hang"), ("pull", 40, 0, "hang"), ("pull", 48, 0, "hang"), ("pull", 60, 0, "hang"),
               ("pull", 60, -0.02, "hang"), ("right", 30, 0, "hang"), ("left", 30, 0, "hang"),
               ("right", 60, 0, "hang"), ("left", 60, 0, "hang"), ("push", 30, 0, "door"), ("push", 40, 0.045, "door"),
               ("pull", 30, 0, "door"), ("pull", 48, 0, "door"), ("right", 30, 0, "door"), ("left", 30, 0, "door")]
PULSE_CASES = [("pull", 48, 0.2, 0.0), ("pull", 48, 0.5, 0.0), ("pull", 48, 0.2, -0.02), ("pull", 60, 0.3, 0.0),
               ("pull", 40, 0.5, 0.0), ("push", 48, 0.3, 0.0), ("right", 30, 0.5, 0.0), ("left", 30, 0.5, 0.0)]


def force_study(out: Path | None = OUT, balances=("v2", "v1")) -> dict:
    rows = []
    for d, n, lean, arm in FORCE_CASES:
        for bal in balances:
            r = force_trial(d, float(n), bal, lean_ap=lean, arm=arm)
            print(json.dumps(r), flush=True)
            rows.append(r)
    res = {"rows": rows, "note": "rig: horizontal force on the right hand link (xfrc_applied), ramped 1 s from 3 s, "
                                 "held 5 s; arm hang (hand ~0.87 m) or door (grip at (0.17, 0.15, 1.0)); lean "
                                 "command ramped 1.5 s from 0.5 s"}
    _save(out, "forces.json", res)
    return res


def pulse_study(out: Path | None = OUT, balances=("v2", "v1")) -> dict:
    rows = []
    for d, n, hs, lean in PULSE_CASES:
        for bal in balances:
            r = force_trial(d, float(n), bal, lean_ap=lean, arm="door", profile="pulse", hold_s=hs)
            print(json.dumps(r), flush=True)
            rows.append(r)
    res = {"rows": rows, "note": "rig: force on the right hand link, arm at a 1.0 m grip; ramp 0.15 s up, hold, 0.15 s "
                                 "down, 3 s free (SB's protocol)"}
    _save(out, "pulses.json", res)
    return res


# =====================================================================================================================
# 3. the refrigerator door: its builder (gasket catch law 40 N at the handle, opens at 48.4 N in its rig; 11 kg door,
#    hinge friction, self-close cam), the hand coupled to the handle bar by a rig grip
# =====================================================================================================================
class GripCoupling:
    """RIG grip: a spring-damper between a point on the hand and a point on the handle, applied every physics step as
    equal and opposite forces (xfrc_applied, with the moment of the offset from each body's centre of mass). It stands
    in for a closed power grip on the bar so that the stance rig does not depend on a grasp. Never used in a task."""

    def __init__(self, hand: str, handle: str, k: float = 3000.0, c: float = 60.0):
        self.hand_n, self.handle_n, self.k, self.c = hand, handle, float(k), float(c)
        self.on = False
        self.F = np.zeros(3)

    def bind(self, model, data):
        self.bh, self.bd = model.body(self.hand_n).id, model.body(self.handle_n).id

    def attach(self, model, data, p_world):
        """Grip at p_world (the hand's and the handle's local points coincide there: no initial force)."""
        import mujoco
        mujoco.mj_kinematics(model, data)
        self.lh = data.xmat[self.bh].reshape(3, 3).T @ (np.asarray(p_world, float) - data.xpos[self.bh])
        self.ld = data.xmat[self.bd].reshape(3, 3).T @ (np.asarray(p_world, float) - data.xpos[self.bd])
        self.on = True

    def _pv(self, model, data, b, loc):
        import mujoco
        p = data.xpos[b] + data.xmat[b].reshape(3, 3) @ loc
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)   # world frame, about xpos
        return p, v6[3:] + np.cross(v6[:3], p - data.xpos[b])

    def reset(self, model, data):
        self.on = False

    def before_step(self, model, data):
        data.xfrc_applied[self.bh] = 0.0
        data.xfrc_applied[self.bd] = 0.0
        if not self.on:
            self.F = np.zeros(3)
            return
        ph, vh = self._pv(model, data, self.bh, self.lh)
        pd, vd = self._pv(model, data, self.bd, self.ld)
        F = self.k * (pd - ph) + self.c * (vd - vh)          # on the hand (toward the handle point)
        self.F = F
        for b, f, p in ((self.bh, F, ph), (self.bd, -F, pd)):
            data.xfrc_applied[b, :3] = f
            data.xfrc_applied[b, 3:] = np.cross(p - data.xipos[b], f)

    def after_step(self, model, data):
        pass

    def extra(self, model, data):
        return {}

    def constraint_contacts(self, model, data):
        return []

    def get_state(self, model, data):
        return {}


def fridge_task(balance: str = "v2", feet_xy=(0.20, -0.28)):
    """The milk_to_fridge scene (refrigerator, counter, tote, milk) with the chosen balance and feet."""
    import copy
    from hoigenbench.tasks import load_task
    t = load_task("milk_to_fridge")
    t = copy.copy(t)
    t.spec = copy.deepcopy(t.spec)
    body = dict(t.spec["body"])
    if balance != "v1":
        body["balance"] = balance
    t.spec["body"] = body
    t.spec["initial_pose_args"] = {"feet_xy": [float(feet_xy[0]), float(feet_xy[1])]}
    t.spec["assist"] = False
    return t


def fridge_trial(balance: str = "v2", feet_dxy=(0.0, 0.0), grip_dz: float = 0.0, T_pull: float = 1.0,
                 open_deg: float = 25.0, apa_mm: float = 0.0, apa_lead_s: float = 0.3, apa_T: float = 0.4,
                 release_back_s: float = 0.5, stiffness: float | None = None, k: float = 3000.0,
                 t_after: float = 3.0, seed: int | None = None, feet0=(0.20, -0.45)) -> dict:
    """Reach the right hand to the fridge handle (1.5 s), settle (0.7 s), grip (rig coupling), pull along the door's
    arc to open_deg over T_pull (IK waypoints, minimum-jerk time law): the arm leads, the force builds through the arm's
    compliance until the gasket gives, then the door follows the hand; then t_after s. APA: a lean back of apa_mm (balance v2 lean command) ramped over apa_T, finishing apa_lead_s
    before the pull starts (Santos, Kanekar & Aruin 2010: predictable perturbations, COP moves 306 +- 77 ms before);
    the lean returns over release_back_s once the door has opened 2 deg (what the person feels: the door gives)."""
    from hoigenbench.skills.kin import Pose
    from hoigenbench.validation.standing_tasks import context
    feet = (feet0[0] + float(feet_dxy[0]), feet0[1] + float(feet_dxy[1]))
    env, obs = make_env(task=fridge_task(balance, feet))
    m, d = env.model, env.data
    hook = GripCoupling("RightHand", "fridge_door_handle", k=k)
    hook.bind(m, d)
    env.hooks.append(hook)
    # RIG: the door leaf and the handle bar do not collide with the body (the coupling is the grip; the joint-space reach
    # would otherwise strike the door). The door's gasket, hinge, cam and inertia are untouched.
    for b in (m.body("fridge_door").id, m.body("fridge_door_handle").id):
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            m.geom_contype[g] = 0
            m.geom_conaffinity[g] = 0
    jd = m.joint("fridge_door_hinge")
    qd = lambda: math.degrees(float(d.qpos[m.jnt_qposadr[jd.id]]))
    bh = m.body("fridge_door_handle").id
    grip = d.xpos[bh] + d.xmat[bh].reshape(3, 3) @ np.array([0.0, 0.0, 0.13 + grip_dz])
    ctx = context(env, obs)
    kin = ctx.kin
    names = list(env.info["actuator_names"])
    u0 = np.asarray(obs["targets"], float).copy()

    def solve(p, cont=False):
        if not cont:                      # cont: from the previous solution (same arm branch), else from the start pose
            kin.sync(obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
        R = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
        s = kin.solve("R", Pose(np.asarray(p, float), R), trunk=False, w_rot=0.05, iters=200, restarts=not cont,
                      keep_out=ko)
        u = u0.copy()
        for kk, v in s.targets.items():
            u[names.index(kk)] = v
        return u, s
    from hoigenbench.skills.reach import keep_outs
    ko = [k_ for k_ in keep_outs(ctx, "R") if "fridge" not in str(getattr(k_, "name", ""))]
    wrist_off = np.array([-0.03, -0.08, 0.0])                  # the wrist behind / left of the palm on the bar
    u_grip, s1 = solve(grip + wrist_off)
    # the pull follows the door's arc about the hinge (the person knows the door swings): IK waypoints every 5 deg up to
    # open_deg, the joint targets interpolated along the arc angle with a minimum-jerk time law
    hinge = d.xpos[m.body("fridge_door").id][:2].copy()
    r_xy = grip[:2] - hinge
    th = np.arange(0.0, open_deg + 1e-9, 5.0)
    U, S = [u_grip], [s1]
    for a in th[1:]:
        c_, s_ = math.cos(math.radians(a)), math.sin(math.radians(a))
        Rz = np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]])
        p = np.r_[hinge + Rz[:2, :2] @ r_xy, grip[2]]
        u_, s2 = solve(p + Rz @ wrist_off, cont=True)
        U.append(u_)
        S.append(s2)
    U = np.array(U)

    def u_arc(a):
        return np.array([np.interp(a, th, U[:, j]) for j in range(U.shape[1])])
    du_lean = lean_delta(env, -1e-3 * apa_mm, 0.0) if apa_mm else np.zeros_like(u0)
    st = None if stiffness is None else np.ones(len(env.info.get("stiffness_groups", [])) or 6) * stiffness
    t_reach, t_grip = 1.5, 2.2
    t_pull0 = t_grip + max(0.3, apa_lead_s + apa_T + 0.05) if apa_mm else t_grip + 0.3
    t_apa0 = t_pull0 - apa_lead_s - apa_T
    t_end = t_pull0 + T_pull + t_after
    rows = {"t": [], "F": [], "door": [], "com": [], "cop": [], "margin": [], "preq": [], "lost": []}
    t_open, t_back = None, None
    lean_s = 0.0
    for kk in range(int(round(t_end * env.control_hz))):
        t = (kk + 1) / env.control_hz
        if not hook.on and t >= t_grip:
            hook.attach(m, d, d.xpos[m.body("RightHand").id] + d.xmat[m.body("RightHand").id].reshape(3, 3)
                        @ np.array([-0.08, 0.0, -0.02]))
        u = u0 + minjerk(t / t_reach) * (u_grip - u0) + (u_arc(open_deg * minjerk((t - t_pull0) / T_pull)) - u_grip)
        if apa_mm:
            if t_open is not None and t_back is None:
                t_back = t
            lean_s = minjerk((t - t_apa0) / apa_T) if t_back is None else \
                (1.0 - minjerk((t - t_back) / release_back_s)) * lean_s_at
            if t_back is None:
                lean_s_at = lean_s
            u = u + lean_s * du_lean
        act = u if st is None else {"targets": u, "stiffness": st}
        obs = env.step(act)
        e = obs["extra"]
        q = qd()
        if t_open is None and q > 2.0:
            t_open = t
        rows["t"].append(t); rows["F"].append(hook.F.copy()); rows["door"].append(q)
        rows["com"].append(e["stance_com"]); rows["cop"].append(e["stance_cop"]); rows["margin"].append(e["stance_margin"])
        rows["preq"].append(e.get("stance_preq", [np.nan, np.nan])); rows["lost"].append(e["stance_lost"])
    R = {kk: np.asarray(v, float) for kk, v in rows.items()}
    Fy = R["F"][:, 1]                                           # the door pulls the hand forward (+y): a pull
    Fm = np.linalg.norm(R["F"], axis=1)
    lost = [int(x) for x in R["lost"] if x]
    i_open = int(np.argmax(R["door"] > 0.5)) if (R["door"] > 0.5).any() else None
    pre = R["t"] < (R["t"][i_open] if i_open is not None else t_end)
    return {"balance": balance, "seed": seed, "feet": [round(feet[0], 3), round(feet[1], 3)], "grip_z": round(float(grip[2]), 3),
            "T_pull": T_pull, "apa_mm": apa_mm, "apa_lead_s": apa_lead_s,
            "ik_err_mm": round(1e3 * max(x.pos_err_m for x in S), 1), "open_deg_planned": open_deg,
            "lost": lost[0] if lost else 0, "lost_kind": env.balance.lost_info.get("kind"),
            "t_lost_rel_open": round(float(env.balance.lost_t - R["t"][i_open]), 2) if lost and i_open is not None else None,
            "breakaway_force_N": round(float(Fm[pre].max()), 1) if pre.any() else None,
            "peak_force_N": round(float(Fm.max()), 1), "peak_pull_N": round(float(Fy.max()), 1),
            "door_open_t": round(float(R["t"][i_open]), 2) if i_open is not None else None,
            "door_end_deg": round(float(R["door"][-1]), 1), "door_max_deg": round(float(R["door"].max()), 1),
            "margin_min_mm": round(1e3 * float(np.nanmin(R["margin"])), 1),
            "com_ap_range_mm": [round(1e3 * float(R["com"][:, 0].min()), 1), round(1e3 * float(R["com"][:, 0].max()), 1)],
            "cop_ap_range_mm": [round(1e3 * float(np.nanmin(R["cop"][:, 0])), 1),
                                round(1e3 * float(np.nanmax(R["cop"][:, 0])), 1)],
            "fbos_mm": (1e3 * np.asarray(env.balance.box)).round(1).tolist(),
            "_series": {kk: R[kk][::3].round(4).tolist() for kk in ("t", "door", "margin")} | {
                "F": Fm[::3].round(1).tolist(), "Fxyz": R["F"][::3].round(1).tolist(),
                "com_ap": R["com"][::3, 0].round(4).tolist(),
                "cop_ap": R["cop"][::3, 0].round(4).tolist()}}


# =====================================================================================================================
# 4. low reach: the skill library's LowReach / Rise (squat / hip hinge) on the standing body
# =====================================================================================================================
def run_skills(env, obs, skills, t_total: float, rows=None, load=None, on_done=None):
    """Run skills one after another through a bare SkillContext (start / step), every tick: the policy's own loop.
    load: (kg, t_on, t_off) a point load at the right hand (rig: weight + inertia, m (g - a))."""
    from hoigenbench.skills.context import Status
    from hoigenbench.validation.standing_tasks import context
    ctx = context(env, obs)
    queue = list(skills)
    cur, started = None, False
    hand = env.model.body("RightHand").id
    pv = vv = None
    for k in range(int(round(t_total * env.control_hz))):
        ctx.obs, ctx.t = obs, float(obs["t"])
        ctx.scene.update(obs)
        if cur is None and queue:
            cur, started = queue.pop(0), False
        if cur is not None:
            if not started:
                cur.start(ctx)
                started = True
            st = cur.step(ctx)
            if st != Status.RUNNING:
                if on_done is not None:
                    on_done(cur, ctx)
                cur = None
        env.data.xfrc_applied[:] = 0.0
        if load is not None:
            p = env.data.xipos[hand].copy()
            v = (p - pv) * env.control_hz if pv is not None else np.zeros(3)
            a = (v - vv) * env.control_hz if vv is not None else np.zeros(3)
            pv, vv = p, v
            if load[1] <= ctx.t <= load[2]:
                env.data.xfrc_applied[hand, :3] = load[0] * (np.array([0.0, 0.0, -G]) - np.clip(a, -30, 30))
        obs = env.step(ctx.cmd.as_action())
        if rows is not None:
            rows.append(obs)
    return ctx, obs


def low_trial(z: float, ahead: float = 0.15, x: float = 0.15, mode: str = "hinge", balance: str = "v2", T=None,
              feet_xy=FEET_XY, hold: float = 2.0, rise: bool = True, load_kg: float = 0.0, seed=None,
              rise_T=None, rise_lean_mm: float | None = None) -> dict:
    """LowReach the right palm centre to (x, toes + ahead, z), hold, Rise. Lowest palm / hand point reached, COM drop,
    smallest stance margin, COP range, stance outcome, joint angles at the bottom (measured)."""
    from hoigenbench.skills import standing as SS
    env, obs = make_env(balance, feet_xy, duration=40)
    b = env.balance
    toe = b.anchor[1] + 0.19 * float(b.fwd[1])
    tgt = np.array([float(feet_xy[0]) + x, float(toe + ahead), z])
    lr = SS.LowReach("R", tgt, T=T)
    lr_mode = SS.LowReach.__init__.__defaults__
    lr.mode = mode
    rows = []
    rkw = {} if rise_lean_mm is None else {"lean_mm": rise_lean_mm}
    sk = [lr] + ([_Hold(hold), SS.Rise("R", T=rise_T, **rkw)] if rise else [_Hold(hold)])
    t_total = 0.5 + (1.6 + 1.5 * 0.9 if T is None else T) + 0.6 + hold + ((rise_T or 3.5) + 0.6 if rise else 0) + 1.5
    m, d = env.model, env.data
    hand_ids = [m.body(n).id for n in env.info["link_names"] if n.startswith("RightHand")]
    z0 = float(d.subtree_com[b.hips][2])
    low_palm, low_hand, drop = 9.0, 9.0, 0.0
    bottom = {}
    ctx = None
    margins, cops, lost = [], [], 0
    vzs = []
    palm_end = {}

    class Tap(list):
        def append(self, o):
            nonlocal low_palm, low_hand, drop, lost
            e = o["extra"]
            margins.append(e["stance_margin"])
            cops.append(e["stance_cop"][0])
            vzs.append(float(e.get("stance_vz", 0.0)))
            pz = float((d.xpos[hand_ids[0]] + d.xmat[hand_ids[0]].reshape(3, 3) @ SS.PALM_LOCAL["R"])[2])
            hz = min(float(d.xpos[i][2]) for i in hand_ids)
            if pz < low_palm:
                low_palm = pz
                bottom.update({n: round(math.degrees(float(d.qpos[m.jnt_qposadr[m.joint(n).id]])), 1) for n in
                               ("R_hip_flex", "R_knee_flex", "R_ankle_plantar", "Spine1_flex", "Spine2_flex",
                                "Chest_flex")})
                bottom["palm_xyz"] = (d.xpos[hand_ids[0]] + d.xmat[hand_ids[0]].reshape(3, 3)
                                      @ SS.PALM_LOCAL["R"]).round(3).tolist()
            low_hand = min(low_hand, hz)
            drop = max(drop, z0 - float(d.subtree_com[b.hips][2]))
            if e["stance_lost"] and not lost:
                lost = int(e["stance_lost"])
    tap = Tap()
    ctx, obs = run_skills(env, obs, sk, t_total, tap, load=(load_kg, 0.0, 99.0) if load_kg else None,
                          on_done=lambda sk_, c: palm_end.update({sk_.name: (d.xpos[hand_ids[0]] + d.xmat[hand_ids[0]]
                                                                             .reshape(3, 3) @ SS.PALM_LOCAL["R"]).copy()}))
    plan = [r for r in ctx.log if r.get("event") == "low_reach_plan"]
    return {"balance": balance, "seed": seed, "mode": mode, "target": tgt.round(3).tolist(), "feet": list(feet_xy),
            "load_kg": load_kg, "lost": lost, "lost_kind": b.lost_info.get("kind"),
            "lost_t": round(b.lost_t, 2) if lost else None,
            "palm_lowest_z": round(low_palm, 3), "hand_lowest_z": round(low_hand, 3),
            "palm_end_xyz": palm_end["low_reach"].round(3).tolist() if "low_reach" in palm_end else None,
            "palm_err_mm": round(1e3 * float(np.linalg.norm(palm_end["low_reach"] - tgt)), 1) if "low_reach" in palm_end
            else None,
            "com_drop_mm": round(1e3 * drop, 1), "margin_min_mm": round(1e3 * float(np.nanmin(margins)), 1),
            "cop_ap_range_mm": [round(1e3 * float(np.nanmin(cops)), 1), round(1e3 * float(np.nanmax(cops)), 1)],
            "bottom_deg": bottom, "plan_last": (plan[0]["rows"][-1] if plan else None),
            "vz_min": round(float(min(vzs)), 3) if vzs else None, "vz_max": round(float(max(vzs)), 3) if vzs else None,
            "T": round(lr.T_run, 2) if hasattr(lr, "T_run") else None,
            "final_standing": bool(not lost and float(d.subtree_com[b.hips][2]) > z0 - 0.03)}


class _Hold:
    """Keep the targets for `secs` (a pause at the bottom of a low reach)."""
    name, claims = "hold", ()

    def __init__(self, secs: float):
        self.secs = float(secs)

    def start(self, ctx):
        self.t0 = float(ctx.t)

    def step(self, ctx):
        from hoigenbench.skills.context import Status
        return Status.DONE if ctx.t - self.t0 >= self.secs else Status.RUNNING


# =====================================================================================================================
# studies: fridge (tuned + held-out variations), low reach (heights x variations), falls
# =====================================================================================================================
def _rng_var(seed: int) -> dict:
    r = np.random.default_rng(1000 + int(seed))
    return {"feet_dxy": (round(float(r.uniform(-0.03, 0.03)), 3), round(float(r.uniform(-0.04, 0.04)), 3)),
            "grip_dz": round(float(r.uniform(-0.04, 0.04)), 3), "T_pull": round(float(r.uniform(0.8, 1.3)), 2)}


def fridge_study(seeds=tuple(range(1, 9)) + tuple(range(101, 121)), strategies=None, out: Path | None = OUT,
                 name: str = "fridge.json") -> dict:
    """Per seed: feet +-3 cm sideways / +-4 cm fore-aft, grip height +-4 cm, pull duration 0.8-1.3 s (seeded);
    strategies: v1 (the v1 controller), v2 no APA, v2 APA lean back 10 mm (0.3 s lead), v2 APA 15 mm. Seeds 1-8 were
    seen while choosing the APA; 101-120 are held out."""
    strategies = strategies or {"v1": {"balance": "v1"}, "v2": {"balance": "v2"},
                                "v2_apa10": {"balance": "v2", "apa_mm": 10.0, "apa_lead_s": 0.3, "apa_T": 0.8},
                                "v2_apa15": {"balance": "v2", "apa_mm": 15.0, "apa_lead_s": 0.3, "apa_T": 0.8}}
    rows = []
    for sd in seeds:
        v = _rng_var(sd)
        for strat, kw in strategies.items():
            r = fridge_trial(seed=sd, **v, **kw)
            r["strategy"], r["split"] = strat, "tuned" if sd < 100 else "held_out"
            r.pop("_series", None)
            print(json.dumps({k: r[k] for k in ("strategy", "seed", "lost", "lost_kind", "breakaway_force_N",
                                                 "door_end_deg", "margin_min_mm")}), flush=True)
            rows.append(r)
    summ = {}
    for strat in strategies:
        for split in ("tuned", "held_out"):
            rr = [r for r in rows if r["strategy"] == strat and r["split"] == split]
            if not rr:
                continue
            ok = [r for r in rr if not r["lost"] and r["door_end_deg"] > 10]
            summ[f"{strat}|{split}"] = {"n": len(rr), "kept_and_opened": len(ok), "wilson95": wilson(len(ok), len(rr)),
                                       "margin_min_mm_median": float(np.median([r["margin_min_mm"] for r in rr])),
                                       "breakaway_N_median": float(np.median([r["breakaway_force_N"] for r in rr])),
                                       "lost_kinds": sorted({str(r["lost_kind"]) for r in rr if r["lost"]})}
    res = {"rows": rows, "summary": summ, "note": "the task refrigerator (gasket 40 N at the handle, opens at 48 N in its "
           "rig), the right hand coupled to the bar by a rig grip (k 3000 N/m, c 60 N s/m); the pull follows the door's "
           "arc to 25 deg; success = stance kept AND the door open > 10 deg at the end"}
    _save(out, name, res)
    return res


LOW_HEIGHTS = (0.50, 0.40, 0.30, 0.20, 0.12, 0.06)


def low_study(heights=LOW_HEIGHTS, seeds=tuple(range(101, 111)), out: Path | None = OUT) -> dict:
    """The low reach at each height (palm target 0.15 m in front of the toes, 0.15 m right) on the nominal feet, then
    held-out variations (seeded): feet +-3 / +-4 cm, target +-4 cm sideways / +-5 cm fore-aft, a 0-1 kg point load at
    the hand (rig), descent T 1.8-3.0 s."""
    rows = []
    for z in heights:
        r = low_trial(z)
        r["split"] = "nominal"
        print(json.dumps({k: r[k] for k in ("target", "lost", "lost_kind", "palm_end_xyz", "palm_err_mm", "hand_lowest_z",
                                             "com_drop_mm", "margin_min_mm")}), flush=True)
        rows.append(r)
    for sd in seeds:
        g = np.random.default_rng(2000 + sd)
        for z in heights:
            feet = (round(float(g.uniform(-0.03, 0.03)), 3), round(-0.30 + float(g.uniform(-0.04, 0.04)), 3))
            r = low_trial(z, ahead=0.15 + float(g.uniform(-0.05, 0.05)), x=0.15 + float(g.uniform(-0.04, 0.04)),
                          feet_xy=feet, load_kg=round(float(g.uniform(0.0, 1.0)), 2), T=round(float(g.uniform(1.8, 3.0)), 2),
                          seed=sd)
            r["split"] = "held_out"
            print(json.dumps({k: r[k] for k in ("seed", "target", "lost", "lost_kind", "palm_err_mm", "margin_min_mm",
                                                 "load_kg", "T")}), flush=True)
            rows.append(r)
    summ = {}
    for z in heights:
        rr = [r for r in rows if r["split"] == "held_out" and abs(r["target"][2] - z) < 1e-6]
        ok = [r for r in rr if not r["lost"] and r["final_standing"]]
        summ[f"{z:.2f}"] = {"n": len(rr), "down_and_up_kept": len(ok), "wilson95": wilson(len(ok), len(rr)),
                            "palm_err_mm_median": float(np.median([r["palm_err_mm"] for r in rr if r["palm_err_mm"] is not None]))
                            if rr else None,
                            "margin_min_mm_median": float(np.median([r["margin_min_mm"] for r in rr])) if rr else None}
    res = {"rows": rows, "summary_held_out": summ, "note": "LowReach (hinge strategy: hip + knee + a little spine, ankles "
           "kept; balance v2) -> hold 2 s -> Rise (forward lean 25 mm in its second half); success = the stance kept "
           "down, at the bottom and back up"}
    _save(out, "low.json", res)
    return res


def low_ahead_study(out: Path | None = OUT) -> dict:
    """How far in front of the toes (and to the side) the palm gets at low heights (dishwasher racks over an open door,
    a tub's far side): z 0.40 / 0.25 x ahead 0.30 / 0.45 / 0.60 m (x 0.15), and x 0.30 / 0.40 (ahead 0.15); nominal
    feet, down-hold-up."""
    rows = []
    cases = [(z, ahead, 0.15) for z in (0.40, 0.25) for ahead in (0.30, 0.45, 0.60)] + \
            [(z, 0.15, x) for z in (0.40, 0.25) for x in (0.30, 0.40)]       # + to the side (a rack beside the feet)
    for z, ahead, x in cases:
        if True:
            r = low_trial(z, ahead=ahead, x=x)
            print(json.dumps({k: r[k] for k in ("target", "lost", "lost_kind", "palm_end_xyz", "palm_err_mm",
                                                 "margin_min_mm", "final_standing")}), flush=True)
            rows.append(r)
    res = {"rows": rows}
    _save(out, "low_ahead.json", res)
    return res


def counter_reach_study(out: Path | None = OUT) -> dict:
    """SB's balance rig (standing_tasks.balance_trial: a joint-space reach over a 0.90 m counter to 0.25 / 0.35 m in,
    held 3 s, back, with a 0 / 1 kg point load at the hand, normal and fast) under v1 and v2: v2 must not be worse at
    counter work than the controller SB measured."""
    from hoigenbench.validation import standing as ST
    from hoigenbench.validation import standing_tasks as STK
    orig = ST.task_spec
    rows = []
    rc = STK.ReachChecker(0.90)
    for y in (0.25, 0.35):
        r = rc.check({"kind": "wrap", "p": [0.13, y, 0.90], "radius": 0.033, "h": 0.05}, keep_targets=True)
        strat = "arm" if r["arm"]["reached"] else "trunk"
        tg = r[strat].get("targets")
        for bal in ("v1", "v2"):
            ST.task_spec = (lambda *a, _b=bal, **k: (lambda sp: (sp["body"].update({"balance": _b}) if _b != "v1"
                                                                 else None) or sp)(orig(*a, **k)))
            try:
                for m_ in (0.0, 1.0):
                    for T in (1.2, 0.6):
                        row = STK.balance_trial(tg, T=T, m_load=m_, counter_h=None)
                        row.update({"balance": bal, "y_in_from_edge": y, "strategy": strat})
                        print(json.dumps({k: row[k] for k in ("balance", "y_in_from_edge", "strategy", "T", "m_load",
                                                               "lost", "lost_kind", "margin_min_mm")}), flush=True)
                        rows.append(row)
            finally:
                ST.task_spec = orig
    res = {"rows": rows, "note": "SB's balance_trial (results/standing/README.md section 4) under v1 and v2"}
    _save(out, "counter_reach.json", res)
    return res


def fall_trial(kind: str, balance: str = "v2", **kw) -> dict:
    """kind: 'low' (a controlled LowReach to z; must NOT be a fall), 'collapse' (legs' stiffness channel to its
    minimum: the knees give way), 'push_back' / 'push_side' (a chest push of N for 0.3 s), 'topple' (a lean command
    far past the forward limit)."""
    if kind == "low":
        r = low_trial(kw.get("z", 0.1), T=kw.get("T"), balance=balance, rise=True)
        return {"kind": kind, "T": r["T"], "z": kw.get("z", 0.1), "lost": r["lost"], "lost_kind": r["lost_kind"],
                "com_drop_mm": r["com_drop_mm"], "v1_rule_would_fire": r["com_drop_mm"] > 150.0, "vz_min": r.get("vz_min")}
    env, obs = make_env(balance, duration=12)
    b = env.balance
    u0 = np.asarray(obs["targets"], float).copy()
    chest = env.model.body("Chest").id
    m, d = env.model, env.data
    hips = m.body("Hips").id
    z0 = float(d.subtree_com[hips][2])
    vz_min, t_lost, t_floor = 0.0, None, None
    floor_g = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0]
    trunk_b = {m.body(n).id for n in ("Hips", "Spine1", "Spine2", "Chest", "Head", "RightLeg", "LeftLeg")}
    if kind == "collapse_nostep":            # RIG: the step rules disabled (a functional base of +-10 m) so that the
        b.box = np.array([-10.0, 10.0, -10.0, 10.0])     # fall rules (descent speed, trunk on the floor) are tested alone
    for k in range(int(10.0 * env.control_hz)):
        t = (k + 1) / env.control_hz
        act = {"targets": u0}
        if kind in ("collapse", "collapse_nostep") and t > 1.0:
            st = np.ones(6)
            st[5] = 0.0                                   # clipped to the channel's minimum
            act["stiffness"] = st
        if kind == "topple":
            act["targets"] = u0 + lean_delta(env, 0.16 * minjerk((t - 1.0) / 1.0))
        d.xfrc_applied[:] = 0.0
        if kind.startswith("push") and 1.0 <= t < 1.3:
            d.xfrc_applied[chest, :3] = (0.0, -kw.get("N", 300.0), 0.0) if kind == "push_back" else (kw.get("N", 200.0), 0, 0)
        obs = env.step(act)
        vz_min = min(vz_min, float(obs["extra"].get("stance_vz", 0.0)))
        if obs["extra"]["stance_lost"] and t_lost is None:
            t_lost = t
        if t_floor is None:
            for i in range(d.ncon):
                c = d.contact[i]
                bb = {int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])}
                if 0 in bb and bb & trunk_b:
                    t_floor = t
                    break
    return {"kind": kind, "balance": balance, "lost": int(b.lost), "lost_kind": b.lost_info.get("kind"),
            "t_lost": round(t_lost, 2) if t_lost else None, "t_trunk_or_thigh_on_floor": round(t_floor, 2) if t_floor else None,
            "lead_s": round(t_floor - t_lost, 2) if t_floor and t_lost else None, "vz_min": round(vz_min, 2),
            "com_drop_mm": round(1e3 * (z0 - float(d.subtree_com[hips][2])), 1), "info": b.lost_info, **kw}


FALL_CASES = [("collapse_nostep", {}), ("low", {"z": 0.1, "T": 1.2}), ("low", {"z": 0.1, "T": 1.8}), ("low", {"z": 0.1, "T": 2.6}),
              ("low", {"z": 0.3, "T": 1.2}), ("collapse", {}), ("push_back", {"N": 300.0}),
              ("push_back", {"N": 150.0}), ("push_side", {"N": 250.0}), ("topple", {})]


def fall_study(out: Path | None = OUT) -> dict:
    rows = []
    for kind, kw in FALL_CASES:
        r = fall_trial(kind, **kw)
        print(json.dumps(r, default=str), flush=True)
        rows.append(r)
    res = {"rows": rows, "note": "controlled lowering must not be 'fell'; induced falls must be detected (and before "
                                 "the trunk / thighs reach the floor where they do)"}
    _save(out, "falls.json", res)
    return res


def _save(out, name, res):
    if out is None:
        return
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / name).write_text(json.dumps(res, indent=1, default=float))


# =====================================================================================================================
# CLI
# =====================================================================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scenario")
    ap.add_argument("--seeds", default="1-16")
    ap.add_argument("--balance", default="v2")
    a = ap.parse_args(argv)
    if a.scenario == "lean":
        lean_study()
    elif a.scenario == "forces":
        force_study()
    elif a.scenario == "pulses":
        pulse_study()
    elif a.scenario == "fridge":
        fridge_study()
    elif a.scenario == "low":
        low_study()
    elif a.scenario == "falls":
        fall_study()
    elif a.scenario == "all":
        lean_study(); force_study(); pulse_study(); fall_study(); low_study(); fridge_study()
    elif a.scenario == "counter":
        counter_reach_study()
    elif a.scenario == "extra":
        low_ahead_study()
        fridge_study(seeds=tuple(range(101, 117)), strategies={
            "v2_a6b": {"balance": "v2", "feet0": (0.20, -0.36)},
            "v2_apa10_a6b": {"balance": "v2", "feet0": (0.20, -0.36), "apa_mm": 10.0, "apa_lead_s": 0.3, "apa_T": 0.8},
            "v1_a6b": {"balance": "v1", "feet0": (0.20, -0.36)}}, name="fridge_a6b_stance.json")
    elif a.scenario == "rest":
        low_study(seeds=tuple(range(101, 107)))
        fridge_study(seeds=(1, 2, 3, 4) + tuple(range(101, 113)), strategies={
            "v1": {"balance": "v1"}, "v2": {"balance": "v2"},
            "v2_apa10": {"balance": "v2", "apa_mm": 10.0, "apa_lead_s": 0.3, "apa_T": 0.8}})
        pulse_study(); force_study(); lean_study()
    else:
        raise SystemExit(f"unknown scenario {a.scenario}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
