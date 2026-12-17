"""Scenario registry shared by the live viewer (viz/live.py) and the replay recorder (viz/replay.py).

A scenario turns a World into a Setup: an initial state, where the props go, and an open-loop PD plan (keyframes
blended with minimum-jerk interpolation; the targets of the real actuators plus the grip / stiffness channels). Plans
that press into something send the PD targets past the contact so the actuators push at their torque caps (the
same "full effort" idea as the self-collision stress tests, hoigenbench.sim.selfcollision). The scenarios are written for drink_water's
right hand (body v2: hand v2 + pads); actuators a body variant does not have are skipped (Plan.missing).

    from hoigenbench.viz.scenarios import SCENARIOS, build_setup
    setup = build_setup(world, "fist")

Each Scenario carries `accurate`: what an accurate simulation looks like, in plain words (shown by both viewers).
Pass/warn thresholds come from body v3's acceptance numbers (self-contact <= 2 mm, hand-hand <= 1 mm;
joint limits exceeded by <= 1-2 deg).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import mujoco
import numpy as np

from .world import CYL_HALF_H, CYL_R, OVERDRIVE_RAD, Plan, Setup, World

D = np.deg2rad
ARM = ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")
FINGERS = ("index", "middle", "ring", "little")
THUMB = ("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex")
LEG_WORDS = ("hip", "knee", "ankle", "toe")
# right forearm in front of the body, about 20 deg above horizontal, thumb up, palm facing medially
SHOW_R = {"R_shoulder_flex": D(30), "R_shoulder_abd": D(10), "R_shoulder_rot": D(0), "R_elbow_flex": D(80),
          "R_forearm_pron": 0.0, "R_wrist_flex": 0.0, "R_wrist_dev": 0.0}
HAND_CAM = {"focus": "RightHand", "distance": 0.45, "azimuth": -45.0, "elevation": -18.0}
BODY_CAM = {"focus": "Chest", "distance": 2.1, "azimuth": -60.0, "elevation": -12.0}


@dataclass
class Scenario:
    name: str
    title: str
    demonstrates: str              # one line: what it exercises
    accurate: str                  # plain language: what accurate looks like
    build: Callable[[World], Setup]
    thresholds: dict = field(default_factory=dict)   # metric -> (ok_max, warn_max[, "max" | "final"])


# =================================================================================================================
# helpers
# =================================================================================================================
def upper_idx(w: World, p: str = "R") -> np.ndarray:
    """Actuators of side p's arm and hand (clavicle to fingertips)."""
    return np.array([i for i, n in enumerate(w.scene.actuator_names)
                     if n.startswith(f"{p}_") and not any(x in n for x in LEG_WORDS)], np.int64)


def targets_for(w: World, q: np.ndarray, idx: np.ndarray, base: np.ndarray | None = None) -> np.ndarray:
    """PD targets holding configuration q on actuators idx (the rest from `base`, default the seated targets)."""
    t = np.array(w.c_seated if base is None else base, float)
    a = w.kin.actlen(q)
    t[idx] = a[idx]
    return t


def has(w: World, name: str) -> bool:
    return name in w.scene.actuator_names


def hi(w: World, name: str, frac: float = 1.0) -> float:
    lo_, hi_ = w.ctrlrange0[w.act(name)]
    return float(lo_ + frac * (hi_ - lo_))


def _keep(w: World, plan: Plan, d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if has(w, k):
            out[k] = v
        else:
            plan.missing.add(k)
    return out


def straight_fingers(w: World, p: str = "R") -> dict:
    """Joint angles (not targets): fingers and thumb straight (the hand's rest pose, qpos = 0)."""
    out = {}
    for f in FINGERS:
        for j in ("mcp_abd", "mcp_flex", "pip_flex", "dip_flex"):
            out[f"{p}_{f}_{j}"] = 0.0
    for j in THUMB:
        out[f"{p}_thumb_{j}"] = 0.0
    out[f"{p}_ring_cmc_flex"] = 0.0
    out[f"{p}_little_cmc_flex"] = 0.0
    return {k: v for k, v in out.items() if _joint_exists(w, k)}


def _joint_exists(w: World, name: str) -> bool:
    return mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0


def close_fingers(w: World, plan: Plan, p: str = "R", frac: float = 1.0, abd: float = 0.0) -> dict:
    """Targets: the four fingers flexed past closure (the grip actuators' range goes past the joint range)."""
    d = {}
    for f in FINGERS:
        d[f"{p}_{f}_mcp_flex"] = hi(w, f"{p}_{f}_mcp_flex", frac) if has(w, f"{p}_{f}_mcp_flex") else 0
        d[f"{p}_{f}_curl"] = hi(w, f"{p}_{f}_curl", frac) if has(w, f"{p}_{f}_curl") else 0
        d[f"{p}_{f}_mcp_abd"] = abd
    for f in ("ring", "little"):
        d[f"{p}_{f}_cmc_flex"] = hi(w, f"{p}_{f}_cmc_flex", 0.6) if has(w, f"{p}_{f}_cmc_flex") else 0
    return _keep(w, plan, d)


def palm(w: World, S: str = "Right") -> tuple[str, np.ndarray, np.ndarray]:
    """(body, local palm-centre point on the palmar skin, local palmar normal), from the rest pose (qpos0, palms
    down, hand frames world-aligned; hoigenbench.sim.selfcollision._palm)."""
    k, m = w.kin, w.model
    k.fk(m.qpos0)
    c = 0.5 * (k.d.xpos[m.body(f"{S}Hand").id] + k.d.xpos[m.body(f"{S}HandMiddle2").id])
    n_l = np.array([0.0, 0.0, -1.0])
    R = k.R(f"{S}Hand")
    hit = k.ray(c + 0.05 * (R @ n_l), -(R @ n_l), f"{S}Hand")
    loc = k.local(f"{S}Hand", hit if hit is not None else c + 0.012 * (R @ n_l))
    return f"{S}Hand", loc, n_l


def full_effort(w: World, q_c: np.ndarray, q_p: np.ndarray, idx: np.ndarray, gain: float = 1.5,
                base: np.ndarray | None = None) -> np.ndarray:
    """Targets past contact: from the contact configuration q_c along (q_p - q_c) until the involved actuators' PD
    torque reaches `gain` x their cap (hoigenbench.sim.selfcollision._full_effort)."""
    sc = w.scene
    a_c, a_p = w.kin.actlen(q_c), w.kin.actlen(q_p)
    t = np.array(w.c_seated if base is None else base, float)
    dirv = np.zeros(w.model.nu)
    dirv[idx] = (a_p - a_c)[idx]
    cap = np.where(dirv > 0, sc.forcerange[:, 1], -sc.forcerange[:, 0])
    dem = np.abs(sc.kp * dirv) / np.maximum(cap, 1e-9)
    if dem.max() <= 0:
        t[idx] = a_c[idx]
        return t
    sig = dem >= 0.2 * dem.max()
    s = gain / dem[sig].min()
    t[idx] = np.clip(a_c + s * dirv, w.ctrlrange0[:, 0], w.ctrlrange0[:, 1])[idx]
    return t


def surface(w: World, q: np.ndarray, body: str, direction, offset=(0, 0, 0), child: str | None = None,
            frac: float = 0.0) -> np.ndarray:
    """Local point (body frame) on `body`'s colliders, hit by a ray cast along `direction` (world) towards a point
    near the body (its origin, or `frac` of the way to `child`, plus `offset`)."""
    k = w.kin
    k.fk(q)
    p0 = k.d.xpos[k.bid(body)]
    c = p0 if child is None else p0 + frac * (k.d.xpos[k.bid(child)] - p0)
    c = c + np.asarray(offset, float)
    v = np.asarray(direction, float) / np.linalg.norm(direction)
    hit = k.ray(c - 0.3 * v, v, body)
    return k.local(body, hit if hit is not None else c)


def arm_joints(p: str = "R") -> list[str]:
    return [f"{p}_{j}" for j in ARM]


def hand_force_extra(w: World, a: list[str], b: list[str], key: str, b_subtree: bool = True
                     ) -> Callable[[World], dict]:
    """Contact normal force (N) between the subtrees of bodies `a` and the bodies `b` (their subtrees if
    b_subtree)."""
    ia = [i for r in a for i in w.subtree(r)]
    ib = ([i for r in b for i in w.subtree(r)] if b_subtree else [w.model.body(r).id for r in b]) if b else None

    def extra(world: World) -> dict:
        return {key: world.contact_force(ia, ib if ib is not None else ia)}
    return extra


def hand_self_extra(w: World, root: str = "RightHand") -> Callable[[World], dict]:
    """Normal force of contacts between parts of the same hand (fingers on the palm, thumb on the fingers)."""
    hb = np.zeros(w.model.nbody, bool)
    hb[w.subtree(root)] = True

    def extra(world: World) -> dict:
        m, d = world.model, world.data
        f6 = np.zeros(6)
        tot = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if hb[m.geom_bodyid[c.geom1]] and hb[m.geom_bodyid[c.geom2]]:
                mujoco.mj_contactForce(m, d, i, f6)
                tot += f6[0]
        return {"hand_self_N": tot}
    return extra


# =================================================================================================================
# scenarios
# =================================================================================================================
def _rom(w: World) -> Setup:
    R = upper_idx(w, "R")
    plan = Plan(w, w.c_seated)
    neutral = {"R_shoulder_flex": D(30), "R_shoulder_abd": D(25), "R_shoulder_rot": 0.0, "R_elbow_flex": D(70),
               "R_forearm_pron": 0.0, "R_wrist_flex": 0.0, "R_wrist_dev": 0.0}
    q_n = w.q_with(neutral)
    t_n = targets_for(w, q_n, R)
    plan.to(1.2, t_n, label="arm to neutral")
    jr = dict(zip(w.scene.joint_names, w.scene.joint_ranges))
    od = OVERDRIVE_RAD
    t = 1.2
    for j in ARM:
        n = f"R_{j}"
        if not has(w, n):
            plan.missing.add(n)
            continue
        lo, hi_ = jr[n]
        t0 = t
        plan.to(t + 0.6, {n: lo - od}, label=f"{n} to its lower limit and past")
        plan.hold(0.25)
        plan.to(plan.last.t + 0.9, {n: hi_ + od}, label=f"{n} to its upper limit and past")
        plan.hold(0.25)
        plan.to(plan.last.t + 0.5, {n: t_n[w.act(n)]})
        t = plan.last.t
        plan.active.append((t0, t, n))
    # hand: forearm in front, fingers straight
    q_s = w.q_with({**SHOW_R, **straight_fingers(w)})
    t_s = targets_for(w, q_s, R)
    plan.to(t + 1.0, t_s, label="hand in front, fingers straight")
    t = plan.last.t
    steps = [(f"R_thumb_{j}", [f"R_thumb_{j}"]) for j in THUMB]
    steps += [("R_index_mcp_abd", [f"R_{f}_mcp_abd" for f in FINGERS]),
              ("R_index_mcp_flex", [f"R_{f}_mcp_flex" for f in FINGERS]),
              ("R_index_pip_flex", [f"R_{f}_curl" for f in FINGERS]),
              ("R_little_cmc_flex", ["R_ring_cmc_flex", "R_little_cmc_flex"])]
    for shown, acts in steps:
        acts = [a for a in acts if has(w, a)]
        if not acts:
            plan.missing.add(shown)
            continue
        t0 = t
        lo_t = {a: w.ctrlrange0[w.act(a), 0] - (od if w.model.actuator_trntype[w.act(a)] == 0 else 0.0)
                for a in acts}
        hi_t = {a: w.ctrlrange0[w.act(a), 1] + (od if w.model.actuator_trntype[w.act(a)] == 0 else 0.0)
                for a in acts}
        plan.to(t + 0.5, lo_t, label=f"{shown.replace('R_index_', 'R_fingers_')}: lower limit and past")
        plan.hold(0.2)
        plan.to(plan.last.t + 0.7, hi_t, label=f"{shown.replace('R_index_', 'R_fingers_')}: upper limit and past")
        plan.hold(0.2)
        plan.to(plan.last.t + 0.4, {a: t_s[w.act(a)] for a in acts})
        t = plan.last.t
        plan.active.append((t0, t, shown))
    plan.to(t + 1.2, w.c_seated, label="back to rest")
    joints = arm_joints() + [f"R_thumb_{j}" for j in THUMB] + \
        ["R_index_mcp_abd", "R_index_mcp_flex", "R_index_pip_flex", "R_index_dip_flex", "R_little_mcp_abd",
         "R_little_mcp_flex", "R_little_pip_flex", "R_ring_cmc_flex", "R_little_cmc_flex"]
    return Setup(plan=plan, duration=plan.duration + 0.3, overdrive=True,
                 joints=[j for j in joints if _joint_exists(w, j)], camera=dict(BODY_CAM, distance=1.6,
                                                                               focus="RightArm"),
                 force_scale=0.002)


def _fist(w: World) -> Setup:
    R = upper_idx(w, "R")
    plan = Plan(w, w.c_seated)
    q_s = w.q_with({**SHOW_R, **straight_fingers(w)})
    t_s = targets_for(w, q_s, R)
    plan.to(1.2, t_s, label="raise the hand, fingers straight")
    plan.to(2.2, close_fingers(w, plan), grip={f"R_{f}": 1.0 for f in ("index", "middle", "ring", "little")},
            label="fingers into the palm")
    plan.to(2.9, _keep(w, plan, {"R_thumb_cmc_flex": D(35), "R_thumb_cmc_abd": D(10), "R_thumb_cmc_opp": D(45),
                                 "R_thumb_mcp_flex": hi(w, "R_thumb_mcp_flex"),
                                 "R_thumb_ip_flex": hi(w, "R_thumb_ip_flex")}),
            label="thumb over the fingers")
    plan.hold(2.3, label="full-effort fist")
    plan.to(plan.last.t + 0.9, t_s, label="open")
    plan.hold(0.4)
    return Setup(plan=plan, duration=plan.duration, joints=[j for j in (
        "R_index_mcp_flex", "R_index_pip_flex", "R_index_dip_flex", "R_little_mcp_flex", "R_little_pip_flex",
        "R_thumb_cmc_opp", "R_thumb_mcp_flex", "R_thumb_ip_flex") if _joint_exists(w, j)],
        extra=hand_self_extra(w), camera=dict(HAND_CAM, azimuth=-25.0), force_scale=0.0015)


def _thumb_across(w: World) -> Setup:
    R = upper_idx(w, "R")
    plan = Plan(w, w.c_seated)
    k = w.kin
    q_s = w.q_with({**SHOW_R, **straight_fingers(w)})
    t_s = targets_for(w, q_s, R)
    plan.to(1.2, t_s, label="raise the hand, fingers straight")
    tj = [f"R_thumb_{j}" for j in THUMB if _joint_exists(w, f"R_thumb_{j}")]
    try:
        tb, tl = k.site_local("RightHandThumbEnd")
        _, _, n_l = palm(w)
        k.fk(q_s)
        Rh = k.R("RightHand")
        base = k.d.xpos[k.bid("RightHandPinky2")] + Rh @ (0.012 * n_l)     # palmar side of the little MCP
        q_c = k.solve(q_s, tj, [(tb, tl, base, 1.0)])
        q_p = k.solve(q_c, tj, [(tb, tl, base - Rh @ (0.03 * n_l), 1.0)])
        idx = np.array([w.act(a) for a in tj if has(w, a)], np.int64)
        t_c = targets_for(w, q_c, idx, base=t_s)
        t_p = full_effort(w, q_c, q_p, idx, base=t_s)
    except Exception:                                   # a body without the sites: a fixed opposition posture
        t_c = t_s.copy()
        for a, v in {"R_thumb_cmc_flex": D(40), "R_thumb_cmc_opp": D(55), "R_thumb_mcp_flex": D(40),
                     "R_thumb_ip_flex": D(40)}.items():
            if has(w, a):
                t_c[w.act(a)] = v
        t_p = t_c
    plan.to(2.4, t_c, label="thumb tip to the little-finger base")
    plan.to(3.0, t_p, grip={"R_thumb": 1.0}, label="press at full effort")
    plan.hold(1.6, label="hold")
    plan.to(plan.last.t + 0.8, t_s, label="release")
    plan.hold(0.3)
    return Setup(plan=plan, duration=plan.duration, joints=[f"R_thumb_{j}" for j in THUMB
                                                            if _joint_exists(w, f"R_thumb_{j}")],
                 extra=hand_self_extra(w), camera=dict(HAND_CAM, azimuth=5.0, elevation=-12.0, distance=0.4),
                 force_scale=0.0015)


def _press_palm(w: World, q: np.ndarray, target: tuple[str, np.ndarray], push, palm_dir, joints: list[str],
                base: np.ndarray, S: str = "Right", extra_tasks: list | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(q at contact, targets at contact, targets pushing `push` further at full effort) for side S's palm on a
    point (body, local). extra_tasks: more IK tasks (e.g. keep the elbow out of the trunk)."""
    k = w.kin
    hb, hl, n_l = palm(w, S)
    k.fk(q)
    tgt = k.point(*target)
    tasks = [(hb, hl, tgt, 1.0), ("rot", hb, n_l, palm_dir, 0.15)] + list(extra_tasks or [])
    q_c = k.solve(q, joints, tasks)
    q_p = k.solve(q_c, joints, [(hb, hl, tgt + np.asarray(push, float), 1.0)] + tasks[1:])
    idx = np.array([w.act(j) for j in joints if has(w, j)], np.int64)
    return q_c, targets_for(w, q_c, idx, base=base), full_effort(w, q_c, q_p, idx, base=base)


def _hand_on_chest(w: World) -> Setup:
    R = upper_idx(w, "R")
    plan = Plan(w, w.c_seated)
    q0 = w.q_seated
    flat = {**straight_fingers(w), "R_thumb_cmc_abd": D(-30), "R_thumb_cmc_flex": D(-10)}   # thumb in the palm plane
    flat = {j: v for j, v in flat.items() if _joint_exists(w, j)}
    via = w.q_with({"R_shoulder_flex": D(45), "R_shoulder_abd": D(15), "R_shoulder_rot": D(25),
                    "R_elbow_flex": D(100), "R_forearm_pron": D(30), "R_wrist_flex": 0.0, "R_wrist_dev": 0.0, **flat})
    t_via = targets_for(w, via, R)
    plan.to(1.3, t_via, label="lift the arm")
    # right palm on the front of the chest; elbow kept forward and out so the forearm clears the trunk (the IK
    # ignores collisions; v2's chest hull is bulky, so the palm gets within ~3 cm and the push closes the gap)
    loc = surface(w, q0, "Chest", (0, -1, 0), offset=(0.02, 0.0, 0.05))
    w.kin.fk(q0)
    elbow = w.kin.d.xpos[w.kin.bid("RightArm")] + np.array([0.16, 0.20, -0.20])
    q_c, t_c, t_p = _press_palm(w, via, ("Chest", loc), (0, -0.06, 0), (0, -1, 0), arm_joints(), t_via,
                                extra_tasks=[("RightForeArm", np.zeros(3), elbow, 0.3)])
    plan.to(2.5, t_c, label="palm onto the chest")
    plan.to(3.2, t_p, label="press at full effort")
    plan.hold(1.8, label="hold")
    hand = ["RightHand"]
    return Setup(plan=plan, duration=plan.duration, joints=arm_joints(),
                 extra=hand_force_extra(w, hand, ["Chest", "Spine2", "Spine1"], "hand_chest_N", b_subtree=False),
                 camera=dict(BODY_CAM, focus="Chest", distance=1.1, azimuth=-55.0), force_scale=0.004)


def _arms_crossed(w: World) -> Setup:
    plan = Plan(w, w.c_seated)
    q0 = w.q_seated
    up = {}
    for p in "RL":
        up.update({f"{p}_shoulder_flex": D(45), f"{p}_shoulder_abd": D(10), f"{p}_shoulder_rot": D(20),
                   f"{p}_elbow_flex": D(100), f"{p}_forearm_pron": D(20), f"{p}_wrist_flex": 0.0,
                   f"{p}_wrist_dev": 0.0})
    q_up = w.q_with({**up, **straight_fingers(w, "R"), **straight_fingers(w, "L")})
    both = np.concatenate([upper_idx(w, "R"), upper_idx(w, "L")])
    t_up = targets_for(w, q_up, both)
    plan.to(1.3, t_up, label="arms forward")
    # right palm on the outside of the left upper arm (forearm nearer the chest), then the left palm on the right
    loc_l = surface(w, q0, "LeftArm", (1.0, 0.0, 0.0), child="LeftForeArm", frac=0.55)
    q_r, t_rc, t_rp = _press_palm(w, q_up, ("LeftArm", loc_l), (0.05, -0.02, 0.0), (1.0, -0.3, 0.0),
                                  arm_joints("R"), t_up)
    plan.to(2.6, t_rc, label="right palm to the left upper arm")
    loc_r = surface(w, q0, "RightArm", (-1.0, 0.0, 0.0), child="RightForeArm", frac=0.55)
    q_l, t_lc, t_lp = _press_palm(w, q_r, ("RightArm", loc_r), (-0.05, -0.02, 0.0), (-1.0, -0.3, 0.0),
                                  arm_joints("L"), t_rc, S="Left")
    plan.to(3.8, t_lc, label="left palm to the right upper arm")
    t_p = t_lp.copy()
    ri = upper_idx(w, "R")
    t_p[ri] = t_rp[ri]
    plan.to(4.5, t_p, label="hug at full effort")
    plan.hold(1.8, label="hold")
    return Setup(plan=plan, duration=plan.duration, joints=arm_joints("R") + arm_joints("L")[:4],
                 extra=hand_force_extra(w, ["RightForeArm"], ["LeftArm"], "arm_arm_N"),
                 camera=dict(BODY_CAM, focus="Chest", distance=1.3, azimuth=-70.0, elevation=-8.0),
                 force_scale=0.004)


def close_on(w: World, q: np.ndarray, geom: int, p: str = "R", S: str = "Right", step: float = D(2),
             clearance: float = 0.0005) -> np.ndarray:
    """Kinematic grasp: each finger's MCP flexes until its geoms come within `clearance` of `geom` (or its range
    ends), then PIP and DIP (DIP = 0.7 PIP) until the middle or distal phalanx does."""
    k, m = w.kin, w.model
    q = np.array(q, float)
    names = {"index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}

    def dist(bodies) -> float:
        k.fk(q)
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies]
        return min(mujoco.mj_geomDistance(m, k.d, geom, g, 0.05, None) for g in gs) if gs else 1.0

    for f, F in names.items():
        mcp, pip, dip = (f"{p}_{f}_{j}" for j in ("mcp_flex", "pip_flex", "dip_flex"))
        if not all(_joint_exists(w, j) for j in (mcp, pip, dip)):
            continue
        fb = set(w.subtree(f"{S}Hand{F}2"))
        mb = set(w.subtree(f"{S}Hand{F}3"))
        for joints, bodies, ratio in (((mcp,), fb, (1.0,)), ((pip, dip), mb, (1.0, 0.7))):
            for _ in range(80):
                adr = [w.qadr(j) for j in joints]
                old = q[adr].copy()
                his = [m.jnt_range[m.joint(j).id, 1] for j in joints]
                if all(q[a] >= h - 1e-6 for a, h in zip(adr, his)):
                    break
                for a, r, h in zip(adr, ratio, his):
                    q[a] = min(q[a] + r * step, h)
                if dist(bodies) < clearance:
                    q[adr] = old
                    break
    k.fk(q)
    return q


def approach(w: World, q0: np.ndarray, q1: np.ndarray, joints: list[str], geom: int, clearance: float = 0.0005,
             S: str = "Right") -> np.ndarray:
    """q0 -> q1 on `joints` (linear in joint space), stopped just before side S's thumb touches `geom`."""
    k, m = w.kin, w.model
    adr = [w.qadr(j) for j in joints]
    tb = set(w.subtree(f"{S}HandThumb1"))
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] in tb]
    q = np.array(q0, float)
    best = q.copy()
    for s_ in np.linspace(0.0, 1.0, 51)[1:]:
        q[adr] = q0[adr] + s_ * (q1[adr] - q0[adr])
        k.fk(q)
        if min(mujoco.mj_geomDistance(m, k.d, geom, g, 0.05, None) for g in gs) < clearance:
            break
        best = q.copy()
    k.fk(best)
    return best


def _cylinder_hold(w: World) -> Setup:
    k = w.kin
    R = upper_idx(w, "R")
    hb, hl, n_l = palm(w)
    fd_l = np.array([-1.0, 0.0, 0.0])                   # right hand: fingers along local -x at rest
    k.fk(w.q_seated)
    shoulder = k.d.xpos[k.bid("RightArm")].copy()
    P = shoulder + np.array([0.03, 0.36, -0.18])        # palm centre: in front of the shoulder, elbow ~90 deg
    # fingers straight, thumb out to the side in the palm plane (radial abduction) so the hand opens around it
    pre = {**straight_fingers(w), "R_thumb_cmc_flex": D(-25), "R_thumb_cmc_abd": D(-30), "R_thumb_cmc_opp": D(0)}
    pre = {j: v for j, v in pre.items() if _joint_exists(w, j)}
    q_guess = w.q_with({"R_shoulder_flex": D(35), "R_shoulder_abd": D(8), "R_shoulder_rot": D(0),
                        "R_elbow_flex": D(80), "R_forearm_pron": 0.0, **pre})
    tasks = [(hb, hl, P, 1.0), ("rot", hb, n_l, (-1.0, 0.0, 0.0), 0.3), ("rot", hb, fd_l, (0.0, 1.0, -0.15), 0.2)]
    q_pre = k.solve(q_guess, arm_joints(), tasks, iters=400)
    k.fk(q_pre)
    Rh = k.R(hb)
    p_palm = k.point(hb, hl)
    n_h, f_h = Rh @ n_l, Rh @ fd_l
    n_h[2] = f_h[2] = 0.0
    n_h /= max(np.linalg.norm(n_h), 1e-9)
    f_h /= max(np.linalg.norm(f_h), 1e-9)
    # power grasp: the cylinder lies across the distal palm (axis along the knuckle row, here vertical), 4 cm distal
    # of the palm centre (just short of the knuckles) so the fingers press it into the palm rather than sweeping it
    # towards the wrist; moved out along the palm normal until it clears every part of the open hand by 2 mm
    hand_geoms = [g for g in range(w.model.ngeom) if w.model.geom_bodyid[g] in set(w.subtree("RightHand"))]
    qa = w.cyl_qadr
    q_test = q_pre.copy()
    cyl_pos = None
    for gap in np.arange(0.0, 0.08, 0.002):
        axis = p_palm + 0.04 * f_h + n_h * (CYL_R + gap)
        axis[2] = p_palm[2] - 0.012
        q_test[qa:qa + 3], q_test[qa + 3:qa + 7] = axis, (1.0, 0.0, 0.0, 0.0)
        k.fk(q_test)
        dmin = min(mujoco.mj_geomDistance(w.model, k.d, w.g_cyl, g, 0.05, None) for g in hand_geoms)
        cyl_pos = axis.copy()
        if dmin >= 0.002:
            break
    shelf_top = cyl_pos[2] - CYL_HALF_H
    shelf_pos = np.array([cyl_pos[0], cyl_pos[1], shelf_top - 0.008])
    t_pre = targets_for(w, q_pre, R)
    # the grasp, found kinematically: each finger closes (MCP, then PIP + DIP) until it touches the cylinder; the
    # thumb swings from its open pose towards a point on the cylinder's proximal side until it touches
    q_test[qa:qa + 3], q_test[qa + 3:qa + 7] = cyl_pos, (1.0, 0.0, 0.0, 0.0)
    q_g = close_on(w, q_test, w.g_cyl)
    tj = [f"R_thumb_{j}" for j in THUMB if _joint_exists(w, f"R_thumb_{j}")]
    try:
        tb, tl = k.site_local("RightHandThumbEnd")
        side = -0.55 * f_h + 0.85 * n_h
        side /= np.linalg.norm(side)
        tip = cyl_pos + (CYL_R - 0.004) * side
        tip[2] = p_palm[2] + 0.03
        q_t = k.solve(q_g, tj, [(tb, tl, tip, 1.0)])
        q_g = approach(w, q_g, q_t, tj, w.g_cyl)
    except Exception:
        pass
    q_g[qa:qa + 7] = q_pre[qa:qa + 7]
    t_g = targets_for(w, q_g, R)
    # squeeze: every finger and thumb target 25 deg further than at contact, grip effort 100 %
    t_sq = t_g.copy()
    for f in FINGERS:
        for a_ in (f"R_{f}_mcp_flex", f"R_{f}_curl"):
            if has(w, a_):
                t_sq[w.act(a_)] = min(t_g[w.act(a_)] + D(25), w.ctrlrange0[w.act(a_), 1])
    for j in ("cmc_opp", "mcp_flex", "ip_flex"):
        a_ = f"R_thumb_{j}"
        if has(w, a_):
            t_sq[w.act(a_)] = min(t_g[w.act(a_)] + D(25), w.ctrlrange0[w.act(a_), 1])
    plan = Plan(w, t_pre)
    plan.hold(0.5, label="settle, hand open around the cylinder")
    plan.to(1.5, t_g, label="fingers and thumb close onto the cylinder")
    grip_on = {f"R_{f}": 1.0 for f in ("thumb", "index", "middle", "ring", "little")}
    plan.to(2.1, t_sq, grip=grip_on, label="squeeze at full effort")
    q_lift = k.solve(q_pre, arm_joints(), [(hb, hl, P + np.array([0.0, 0.0, 0.10]), 1.0)] + tasks[1:], iters=300)
    lift = targets_for(w, q_lift, np.array([w.act(j) for j in arm_joints() if has(w, j)], np.int64),
                       base=plan.last.targets)
    plan.to(3.7, lift, label="lift 10 cm")
    plan.hold(8.0, label="hold 8 s")
    state = {"rel0": None, "z0": None}
    hand_b = w.model.body("RightHand").id
    hand_set = w.subtree("RightHand")

    def rel(world: World) -> np.ndarray:
        d = world.data
        Rh = d.xmat[hand_b].reshape(3, 3)
        return Rh.T @ (d.xpos[world.b_cyl] - d.xpos[hand_b])

    def extra_reset(world: World) -> None:
        state["rel0"], state["z0"] = None, float(world.data.xpos[world.b_cyl][2])

    def extra(world: World) -> dict:
        d = world.data
        if world.t >= 3.7 and state["rel0"] is None:     # lifted: the reference for slip during the hold
            state["rel0"] = rel(world)
        slip = float(np.linalg.norm(rel(world) - state["rel0"]) * 1000) if state["rel0"] is not None else 0.0
        return {"slip_mm": slip, "lift_mm": float((d.xpos[world.b_cyl][2] - state["z0"]) * 1000),
                "grip_N": world.contact_force(hand_set, [world.b_cyl])}

    return Setup(plan=plan, duration=plan.duration, qpos=np.where(np.isnan(q_pre), w.q_seated, q_pre),
                 props={"cyl": (cyl_pos, np.array([1.0, 0, 0, 0])), "shelf": (shelf_pos, np.array([1.0, 0, 0, 0]))},
                 joints=[j for j in ("R_index_mcp_flex", "R_index_pip_flex", "R_little_mcp_flex", "R_thumb_cmc_opp",
                                     "R_thumb_mcp_flex", "R_elbow_flex", "R_shoulder_flex") if _joint_exists(w, j)],
                 extra=extra, extra_reset=extra_reset, camera=dict(HAND_CAM, distance=0.55, azimuth=-35.0),
                 force_scale=0.006, info={"cylinder": {"radius_m": CYL_R, "height_m": 2 * CYL_HALF_H,
                                                       "mass_kg": 0.4}})


def _pad_press(w: World) -> Setup:
    k = w.kin
    R = upper_idx(w, "R")
    m = w.model
    # palm down, forearm forward; the index curled like a finger about to press a key (its tip under the knuckle),
    # the other fingers tucked higher, thumb alongside. The press comes from the wrist: its PD target steps past
    # contact, so the push rises with the target error up to the wrist's torque cap. (Pressing with the finger's own
    # flexors alone, MCP or curl, makes the tip skid: with soft PIP/DIP the contact force runs along the finger.)
    pose = {"R_shoulder_flex": D(30), "R_shoulder_abd": D(10), "R_shoulder_rot": D(0), "R_elbow_flex": D(65),
            "R_forearm_pron": D(70), "R_wrist_flex": D(-10), "R_wrist_dev": 0.0, **straight_fingers(w),
            "R_index_mcp_flex": D(50), "R_index_pip_flex": D(45), "R_index_dip_flex": D(20)}
    for f in ("middle", "ring", "little"):
        pose.update({f"R_{f}_mcp_flex": D(85), f"R_{f}_pip_flex": D(100), f"R_{f}_dip_flex": D(60)})
    pose.update({"R_thumb_cmc_flex": D(-10), "R_thumb_cmc_abd": D(-15), "R_thumb_cmc_opp": 0.0,
                 "R_thumb_mcp_flex": D(10), "R_thumb_ip_flex": D(10)})           # thumb alongside, clear of the index
    pose = {j: v for j, v in pose.items() if _joint_exists(w, j)}
    q_up = w.q_with(pose)
    t_up = targets_for(w, q_up, R)
    # the block's top where the index pad is with the wrist flexed 10 deg further (contact)
    wc = D(0.0)
    q_c = w.q_with({"R_wrist_flex": wc}, q_up)
    k.fk(q_c)
    pad_b = [b for b in w.subtree("RightHandIndex4") if "pad" in m.body(b).name] or [m.body("RightHandIndex4").id]
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] in pad_b]
    low = min(k.d.geom_xpos[g][2] - m.geom_rbound[g] * (1.0 if m.geom_type[g] == 2 else 0.6) for g in gs)
    gl = min(gs, key=lambda g: k.d.geom_xpos[g][2])
    fd = k.R("RightHand") @ np.array([-1.0, 0.0, 0.0])        # finger direction (right hand: local -x)
    fd_h = np.array([fd[0], fd[1], 0.0]) / max(np.hypot(fd[0], fd[1]), 1e-9)
    xy = k.d.geom_xpos[gl][:2]
    half = m.geom_size[m.geom("viz_block").id]
    block_pos = np.array([xy[0], xy[1], low - half[2]])
    yaw = np.arctan2(fd_h[1], fd_h[0]) - np.pi / 2                # block's long axis (local y) along the finger
    block_quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    # start with the arm and index already over the block (qpos); the other fingers curl from their resting pose
    keep = set(arm_joints()) | {j for j in pose if "index" in j}
    q_start = w.q_with({j: v for j, v in pose.items() if j in keep})
    plan = Plan(w, targets_for(w, q_start, R))
    plan.hold(0.2, label="hand over the block")
    plan.to(0.9, t_up, label="other fingers tuck in")
    plan.to(1.9, {"R_wrist_flex": wc + D(2)}, grip={"R_index": 1.0}, stiffness={"R_hand": 1.5},
            label="wrist lowers the fingertip onto the block")
    plan.to(5.9, {"R_wrist_flex": wc + D(30)}, label="wrist target steps 30 deg past contact: the push rises")
    plan.hold(0.8, label="hold")
    plan.to(plan.last.t + 0.8, {"R_wrist_flex": D(-10)}, label="lift off")
    plan.hold(0.3)
    finger = w.subtree("RightHandIndex2")
    slide = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "RightHandIndex4_pad_slide")
    sq = int(m.jnt_qposadr[slide]) if slide >= 0 else None

    def extra(world: World) -> dict:
        out = {"press_N": world.contact_force(finger, [world.b_block])}
        if sq is not None:
            out["pad_mm"] = float(-world.data.qpos[sq] * 1000)     # pad travel towards the bone (+ = compressed)
        return out

    return Setup(plan=plan, duration=plan.duration, qpos=q_start, props={"block": (block_pos, block_quat)},
                 joints=[j for j in ("R_index_mcp_flex", "R_index_pip_flex", "R_index_dip_flex", "R_wrist_flex")
                         if _joint_exists(w, j)],
                 extra=extra, camera=dict(HAND_CAM, distance=0.42, azimuth=-10.0, elevation=-10.0),
                 force_scale=0.006)


def _seated_settle(w: World) -> Setup:
    q = w.q_seated.copy()                       # the settled seated state, lifted 6 cm, at rest
    r = w.scene.root_qadr
    q[r + 2] += 0.06
    plan = Plan(w, w.c_seated)
    plan.hold(4.0, label="dropped 6 cm onto the chair")
    weight = w.scene.body.mass_kg * 9.81
    human = [int(b) for b in np.nonzero(w.metrics.human_body)[0]]
    support = [w.model.body("chair").id, 0]
    chair = [w.model.body("chair").id]
    # contact v3 seats the pelvis and thighs on soft tissue (contact_model.SEAT_TISSUE_V3): they sink ~19 mm into the
    # pan by design (healthy adults compress 16.5-21.4 mm under the ischium: Al-Dirini 2015 / 2017); judged is the
    # depth beyond that tissue
    from ..sim import contact_model as _cm
    tissue = _cm.SEAT_TISSUE_ALLOW_M if w.body_options.get("contact") == "v3" and _cm.SEAT_TISSUE_LINKS else 0.0

    def extra(world: World) -> dict:
        m, d = world.model, world.data
        hb = world.metrics.human_body
        cb = np.zeros(m.nbody, bool)
        cb[chair] = True
        depth = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (hb[b1] and cb[b2]) or (hb[b2] and cb[b1]):
                depth = max(depth, -float(c.dist))
        v = float(np.linalg.norm(d.qvel[world.root_dof[:3]]))
        return {"support_ratio": world.contact_force(human, support) / weight, "seat_depth_mm": depth * 1000,
                "seat_depth_beyond_tissue_mm": max(0.0, depth - tissue) * 1000, "pelvis_speed": v}

    return Setup(plan=plan, duration=4.0, qpos=q, qvel=np.zeros(w.model.nv),
                 joints=[j for j in ("R_hip_flex", "R_knee_flex", "R_ankle_plantar", "Spine1_flex")
                         if _joint_exists(w, j)],
                 extra=extra, camera=dict(BODY_CAM, azimuth=-40.0), force_scale=0.0015)


# body v3 acceptance: full-effort self-contact <= 2 mm (hand on hand <= 1 mm), measured beyond any
# selfcol-v3 allowance (the self-collision metric); excluded pairs must not pass deeper than they start; limits <= 1-2 deg past.
PEN = {"pen_hand": (1.0, 2.0), "pen_body": (2.0, 3.0), "pen_excl_growth": (1.0, 2.0), "limit_excess": (1.0, 2.0)}
SCENARIOS: dict[str, Scenario] = {s.name: s for s in [
    Scenario("rom", "Range of motion", "each right-arm and right-hand joint driven to and 25 deg past its limits",
             "Each joint stops at the edge of its range (the shaded band) even though its actuator pushes at full "
             "strength past it: the excess stays under 1-2 deg. Where the arm meets the body first, contact stops it "
             "without sinking in.", _rom, dict(PEN)),
    Scenario("fist", "Full-effort fist", "fingers squeezed into the palm, thumb over them",
             "Fingertips land on the palm and the thumb rests on the fingers; nothing sinks into the palm: hand "
             "self-penetration stays under 1 mm and no joint passes its limit.", _fist, dict(PEN)),
    Scenario("thumb_across", "Thumb across the palm", "thumb tip to the base of the little finger (Kapandji 10)",
             "The thumb tip reaches the little finger's base and presses on it without passing into the palm "
             "(under 1 mm); the thumb joints stay inside their ranges.", _thumb_across, dict(PEN)),
    Scenario("hand_on_chest", "Hand on chest", "right palm pressed onto the chest at full effort",
             "The palm and fingers rest on the chest, carrying the push as contact force; no part of the hand sinks "
             "into the chest by more than 1-2 mm.", _hand_on_chest, dict(PEN)),
    Scenario("arms_crossed", "Arms crossed", "each palm hugging the opposite upper arm, forearms crossed",
             "The forearms touch and press on each other and the palms hug the upper arms; contact carries the load "
             "and no limb passes through another (under 2 mm).", _arms_crossed, dict(PEN)),
    Scenario("cylinder_hold", "Cylinder hold", "a 68 mm, 400 g cylinder in a power grasp, lifted 10 cm and held 8 s",
             "The cylinder rises with the hand and stays put in it: slip (its motion relative to the hand after "
             "the lift) under 2 mm through the 8 s hold, fingers wrapped around it without sinking in.", _cylinder_hold, {**PEN, "slip_mm": (2.0, 5.0)}),
    Scenario("pad_press", "Fingertip pad press", "index fingertip pad pressed on a block with a rising push",
             "The press force climbs smoothly while the soft fingertip pad compresses a few mm and stops (its travel "
             "is 4.5 mm); the finger bone never reaches the block and the fingertip does not skid.", _pad_press,
             dict(PEN)),
    Scenario("seated_settle", "Seated settle", "the seated body dropped 6 cm onto the chair",
             "The body lands without bouncing or sinking: seat and floor carry the whole weight (support / weight "
             "= 1 once settled), the pelvis comes to rest within about a second, and the depth in the seat settles "
             "within 3 mm of what the body's seated tissue gives (rigid colliders: 0; contact v3's soft pelvis and "
             "thighs: 25 mm allowed, ~19 mm modelled, ~23 mm measured by MRI) (the impact may press deeper for a "
             "moment).",
             _seated_settle, {**PEN, "seat_depth_beyond_tissue_mm": (3.0, 5.0, "final"),
                              "support_ratio": (1.03, 1.1, "final")}),
]}
assert tuple(SCENARIOS) == ("rom", "fist", "thumb_across", "hand_on_chest", "arms_crossed", "cylinder_hold",
                            "pad_press", "seated_settle")


def build_setup(world: World, name: str) -> Setup:
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; choose from {', '.join(SCENARIOS)}")
    s = SCENARIOS[name].build(world)
    s.info.setdefault("scenario", name)
    return s
