"""Drawer / door / lid helpers for reference plans (2026-11-21). Plan-local, NOT the core library.

Reads only info constants, obs and ctx.kin (through the public grasp / skill library). No simulator state, no glue.

    import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _lib import drawer_door as dd
    steps, last = dd.fixture_cycle(ctx, "drawer", "R", q_target=0.20, tag="open", after=None)
    steps2, last2 = dd.fixture_cycle(ctx, "drawer", "R", q_target=0.0, tag="shut", after=last)

`fixture_cycle` = one use of a jointed part (drawer slide, cabinet / oven door, box lid) by one hand: the grasp
library's handle family (bar wrap on a bar pull, tip pinch on a lid tab / a door's free edge: handle VERSION 2.x,
hoigenbench/grasp/families/handle.py) takes the part, its `actuate` moves the joint to q_target (obs extra <obj>_q),
the hold ends (flag) and the family's release opens the hand and withdraws; optionally Home. Each use gets its own
step-name prefix (GraspSteps.renamed), so one hand can open and later shut the same part.

Other helpers: `joint_q(ctx, name)` (obs extra), `leaf_info(ctx, name)` (axis / pivot / range from the constants).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.grasp import api as gapi
from hoigenbench.grasp.families import handle
from hoigenbench.grasp.protocol import SetFlag
from hoigenbench.skills.executor import Step
from hoigenbench.skills.reach import Home


def joint_q(ctx, name: str) -> float:
    """The part's joint position as the task logs it (obs extra <name>_q): m for a slide, rad for a hinge."""
    return float(ctx.obs["extra"].get(f"{name}_q", 0.0))


def leaf_info(ctx, name: str) -> dict:
    """The part's joint from the scene constants: type, axis_world, pivot_world (hinge), range, q_closed."""
    c = ctx.info["constants"]["objects"][name]
    j = dict(c.get("joint") or {})
    j["axis_world"] = np.asarray(j.get("axis_world", [1, 0, 0]), float)
    if "pivot_world" in j:
        j["pivot_world"] = np.asarray(j["pivot_world"], float)
    return j


def fixture_cycle(ctx, name: str, side: str, q_target: float, tag: str, after: str | None = None,
                  tune: dict | None = None, T: float | None = None, home: bool = True, home_T: float = 1.5,
                  overlap_s: float = 0.2, on_fail=None):
    """Steps for one hand to take part `name`, move its joint to q_target, let go (and go home).

    Returns (steps, last_arm_step_name). `after` = the step whose DONE starts the reach (None = at once).
    `tune` = handle-family overrides (e.g. {"actuate_fresh_capture": False}). T = the actuate's duration (None =
    the family's default from people's handle speeds)."""
    p = f"{tag}_"
    gs = handle.grasp_steps({}, name, side, ctx, gapi.family_tune(handle, tune or {})).renamed(p)
    st = list(gs.steps)
    if after is not None:
        st[0].after = after
        st[0].overlap_s = overlap_s
    kw = {} if T is None else {"T": T}
    act = list(gs.actuate(f"{p}act", q_target, after=gs.grasped(side), **kw))
    st += act
    last = [s.name for s in act if s.lane == side][-1]
    st.append(Step(f"{p}flag", SetFlag(gapi.release_key(name, p)), lane="flags", after=last))
    rel = list(gs.release(f"{p}flag"))
    st += rel
    last = [s.name for s in rel if s.lane == side][-1]
    if home:
        st.append(Step(f"{p}home", Home(side, T=home_T), lane=side, after=last, overlap_s=0.2))
        last = f"{p}home"
    if on_fail is not None:
        for s in st:
            if s.lane == side:
                s.on_fail = on_fail
    return st, last


def deg(x: float) -> float:
    return math.radians(float(x))


# ---- LeafPush: the hand's pads push a jointed part along its arc / slide (no grasp) -------------------------------------
# A person opens a lid by lifting its lip with the fingertips, shuts it by pressing its top, pushes a drawer shut with
# the fingers or palm: the hand stays on one face of the part and rides with it. The wrist pose is rigidly attached to
# the part's frame at the contact (it turns with a hinged leaf); the push depth is regulated by the measured hand force.
from hoigenbench.skills import motion as M  # noqa: E402
from hoigenbench.skills.context import Skill, SkillContext, Status  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import ArmDriver, write  # noqa: E402

PAD_SKIN = 0.007          # m: from the distal phalanx's axis to the pad skin (palmar side)
F_TOUCH = 0.6             # N: first touch
F_SET, F_MAX = 6.0, 14.0  # N: push force goal / back-off level (a lid needs ~3 N at its lip, a drawer ~6 N; chosen)
V_SEEK = 0.05             # m/s: the approach along the push direction before the touch
V_PRESS = 0.04            # m/s: the push-depth change rate (force loop)
PRESS_MAX = 0.04          # m: cap of the push depth
LAG = math.radians(6.0)   # rad (hinge): the commanded leaf angle runs at most this far ahead of the measured one
LAG_M = 0.02              # m (slide): ... of the measured slide position


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rot_about(axis, ang):
    a = unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


class Leaf:
    """A jointed part from its constants: `move(p, R, q0, q1)` maps a pose attached to the part at q0 to q1."""

    def __init__(self, ctx, name: str):
        j = leaf_info(ctx, name)
        self.name = name
        self.hinge = j.get("type", "hinge") == "hinge"
        self.axis = unit(j["axis_world"])
        self.pivot = j.get("pivot_world")
        self.range = tuple(float(x) for x in j.get("range", (0.0, 1.0)))

    def q(self, ctx) -> float:
        return joint_q(ctx, self.name)

    def move(self, p, R, q0, q1):
        if self.hinge:
            Rd = rot_about(self.axis, q1 - q0)
            return self.pivot + Rd @ (np.asarray(p, float) - self.pivot), Rd @ R
        return np.asarray(p, float) + (q1 - q0) * self.axis, R

    def dir(self, d, q0, q1):
        return rot_about(self.axis, q1 - q0) @ d if self.hinge else np.asarray(d, float)


def pad_frame(ctx, side: str, hand_q: dict, fingers=("Index", "Middle"), point: str = "pads"):
    """Pad point, finger direction and palmar normal of the hand in posture hand_q, in the wrist frame (private model).
    point "pads": the midpoint of the named fingers' distal pads (half-way along the distal phalanx, PAD_SKIN palmar),
    with the palm's finger direction and normal; "tips": their tip ends; "hook": the distal pads with the DISTAL
    phalanx's direction and pad normal (a curled hand hooked over an edge)."""
    k = ctx.kin
    pre = "RightHand" if side == "R" else "LeftHand"
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(hand_q)
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    kn = k.body_pose(f"{pre}Middle1").p
    ix = k.body_pose(f"{pre}Index1").p
    pk = k.body_pose(f"{pre}Pinky1").p
    f = unit(kn - W.p)
    a = unit(pk - ix)
    a = unit(a - f * float(a @ f))
    n = np.cross(f, a) if side == "R" else np.cross(a, f)      # palmar normal
    pads, ts = [], []
    for fg in fingers:
        dip = k.body_pose(f"{pre}{fg}3").p
        tip = np.asarray(k.site(f"{pre}{fg}End"), float)
        pads.append(tip if point == "tips" else 0.5 * (dip + tip))
        ts.append(unit(tip - dip))
    if point == "hook":
        f = unit(np.mean(ts, 0))
        f = unit(f - a * float(a @ f))
        n = np.cross(f, a) if side == "R" else np.cross(a, f)
    pad = np.mean(pads, 0) + (0.0 if point == "tips" else PAD_SKIN * n)
    k.sync(ctx.obs["mj_qpos"])
    return W.R.T @ (pad - W.p), W.R.T @ f, W.R.T @ n


def pad_pose(pf, c, d, f_w, standoff: float = 0.0, n_w=None) -> Pose:
    """The wrist pose that puts the pad point `standoff` m before world point c (along -d, d = the push direction),
    the palmar normal along d (or along n_w when given: a fingertip push), the fingers along f_w (made perpendicular
    to the normal)."""
    pad_loc, f_loc, n_loc = pf
    d = unit(d)
    nn = d if n_w is None else unit(n_w)
    f_w = unit(np.asarray(f_w, float) - nn * float(np.dot(f_w, nn)))
    A = np.stack([f_loc, n_loc, np.cross(f_loc, n_loc)], 1)
    B = np.stack([f_w, nn, np.cross(f_w, nn)], 1)
    U, _, Vt = np.linalg.svd(B @ A.T)
    R = U @ Vt
    return Pose(np.asarray(c, float) - standoff * d - R @ pad_loc, R)


def hand_force_on(ctx, side: str, parts) -> float:
    pre = "RightHand" if side == "R" else "LeftHand"
    parts = (parts,) if isinstance(parts, str) else tuple(parts)
    tot = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(pre) and b in parts:
                tot += float(c["force"])
    return tot


class PadShape:
    """A fixed hand posture for library Reach (approach along the palmar normal: pads first)."""

    def __init__(self, q: dict, approach_dir_local):
        self.q = dict(q)
        self.approach_dir_local = np.asarray(approach_dir_local, float)

    def at(self, a: float) -> dict:
        return dict(self.q)


class _FnTrack:
    def __init__(self, fn):
        self.fn = fn

    def at(self, t):
        return self.fn(t)


class LeafPush(Skill):
    """Push part `leaf` from where it is to q_target with the pads of a hand already in front of its face.

    Phases: seek (along d until the hand touches the part), push (the wrist rides with the part, the commanded joint
    position following a minimum-jerk profile of duration T but never more than LAG ahead of the measured one; the
    push depth regulated to F_SET), retract (back off RETRACT along -d, fingers kept). `d` = the push direction at the
    start (world), turned with the leaf. DONE after the retract; FAILED if no touch within seek_max."""
    name = "leaf_push"

    def __init__(self, side, leaf: str, q_target: float, d_fn, hand_q: dict, parts=None, T: float = 1.5,
                 tol: float | None = None, retract: float = 0.04, T_retract: float = 0.4, seek_max: float = 0.06,
                 f_set: float = F_SET, f_max: float = F_MAX, stiff: float = 1.0, timeout_s: float = 10.0,
                 retract_dir=None, keep_out_grasp=None, pre=None, T_pre: float = 0.5,
                 rot_frac: float = 1.0, pad_loc=None):
        self.side, self.leaf_name, self.q_target, self.d_fn = side, leaf, float(q_target), d_fn
        self.hand_q, self.parts = dict(hand_q), tuple(parts or (leaf,))
        self.T, self.retract, self.T_ret, self.seek_max = float(T), float(retract), float(T_retract), float(seek_max)
        self.f_set, self.f_max, self.stiff = f_set, f_max, stiff
        self.tol = tol
        self.retract_dir = retract_dir
        self.keep_out_grasp = keep_out_grasp
        self.rot_frac, self.pad_loc = float(rot_frac), (None if pad_loc is None else np.asarray(pad_loc, float))
        self.pre_spec, self.T_pre = pre, float(T_pre)      # a world vector or ctx -> vector (evaluated at start)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s
        self.t_expected_end = None

    def start(self, ctx):
        self.leaf = Leaf(ctx, self.leaf_name)
        if self.tol is None:
            self.tol = math.radians(1.0) if self.leaf.hinge else 0.004
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.to_wrist(ctx, rebase=True)
        drv.homing = False
        g = self.keep_out_grasp or self.parts
        drv.keep_out = ctx.kin.default_keep_outs(ctx.scene, self.side, grasp=tuple(g), cross_body=True)
        self.W0 = drv.commanded_wrist(ctx)
        self.pre_k = 0.0
        self.pre = self.pre_spec(ctx) if callable(self.pre_spec) else self.pre_spec
        if self.pre is not None:
            self.pre = np.asarray(self.pre, float)                 # the reach ended this far off the contact pose: settle onto it first
            self.W0 = (self.W0[0] - self.pre, self.W0[1])
            self.pre_k = 1.0
        self.d0 = unit(self.d_fn(ctx))
        self.q0 = self.leaf.q(ctx)
        self.q_cmd = self.q0
        self.seek, self.press, self.ret = 0.0, 0.0, 0.0
        self.phase, self.t_ph, self.peak = "seek", ctx.t, 0.0
        self.q_push0 = None
        drv.track = _FnTrack(self.goal)
        self.t_expected_end = ctx.t + self.T + 1.0
        ctx.mark(skill=self.name, event="start", leaf=self.leaf_name, q0=round(math.degrees(self.q0), 1)
                 if self.leaf.hinge else round(self.q0, 3), target=self.q_target)

    def goal(self, t):
        if self.rot_frac != 1.0 and self.pad_loc is not None and self.leaf.hinge:
            # the contact point rides the arc; the hand turns by rot_frac of the leaf's turn (a grip that rolls)
            c0 = self.W0[0] + self.W0[1] @ self.pad_loc
            c1, _ = self.leaf.move(c0, np.eye(3), self.q0, self.q_cmd)
            R = rot_about(self.leaf.axis, self.rot_frac * (self.q_cmd - self.q0)) @ self.W0[1]
            p = c1 - R @ self.pad_loc
        else:
            p, R = self.leaf.move(self.W0[0], self.W0[1], self.q0, self.q_cmd)
        d = self.leaf.dir(self.d0, self.q0, self.q_cmd)
        p = p + (self.seek + self.press) * d
        if self.pre_k > 0.0:
            p = p + self.pre_k * self.pre
        if self.ret:
            rd = d if self.retract_dir is None else unit(self.retract_dir)
            p = p - self.ret * rd
        return p, R

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, self.hand_q)
        ctx.cmd.stiff(f"{self.side}_hand", 1.0)
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff)
        dt = ctx.dt
        F = hand_force_on(ctx, self.side, self.parts)
        self.peak = max(self.peak, F)
        q = self.leaf.q(ctx)
        sgn = 1.0 if self.q_target >= self.q0 else -1.0
        lag = LAG if self.leaf.hinge else LAG_M
        if self.phase == "pre":
            pass
        if self.pre_k > 0.0 and self.phase == "seek":
            self.pre_k = 1.0 - M.minjerk((ctx.t - self.t_ph) / self.T_pre)
            if self.pre_k <= 0.0:
                self.pre_k, self.t_ph = 0.0, ctx.t
            drv.update(ctx)
            return Status.RUNNING
        if self.phase == "seek":
            if F > F_TOUCH or abs(q - self.q0) > (math.radians(1.0) if self.leaf.hinge else 0.003):
                self.phase, self.t_ph, self.q_push0 = "push", ctx.t, q
                ctx.mark(skill=self.name, event="touch", seek_mm=round(self.seek * 1e3, 1), F=round(F, 1))
            else:
                self.seek += V_SEEK * dt
                if self.seek > self.seek_max:
                    ctx.mark(skill=self.name, event="failed", reason="no touch")
                    drv.update(ctx)
                    return Status.FAILED
        if self.phase == "push":
            u = M.minjerk((ctx.t - self.t_ph) / self.T)
            q_plan = self.q_push0 + u * (self.q_target - self.q_push0)
            q_cap = q + sgn * lag
            self.q_cmd = min(q_plan, q_cap) if sgn > 0 else max(q_plan, q_cap)
            if (sgn > 0 and self.q_cmd < self.q0) or (sgn < 0 and self.q_cmd > self.q0):
                self.q_cmd = self.q0 if abs(self.q_cmd - self.q0) > 0 else self.q_cmd
            if F > self.f_max:
                self.press = max(-0.01, self.press - V_PRESS * dt)
            elif F < self.f_set:
                self.press = min(PRESS_MAX, self.press + V_PRESS * dt)
            if sgn * (self.q_target - q) <= self.tol:
                self.phase, self.t_ph = "retract", ctx.t
                ctx.mark(skill=self.name, event="reached", q=round(q, 4), peak=round(self.peak, 1))
            elif ctx.t - self.t_ph > self.T + 4.0:
                ctx.mark(skill=self.name, event="failed", reason="stalled", q=round(q, 4))
                drv.update(ctx)
                return Status.FAILED
        elif self.phase == "retract":
            u = M.minjerk((ctx.t - self.t_ph) / self.T_ret)
            self.ret = u * (self.retract + self.seek + max(self.press, 0.0))
            if u >= 1.0:
                ctx.mark(skill=self.name, event="done", q=round(q, 4), peak=round(self.peak, 1))
                drv.update(ctx)
                return Status.DONE
        drv.update(ctx)
        return Status.RUNNING
