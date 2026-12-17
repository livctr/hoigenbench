"""finehand: plan-local helpers for fine-hand reference plans (pinch / peel / twist).

Reads only info / obs / ctx.kin (like the plans): no simulator state, no hooks, no welds.

    from _lib import finehand as FH
    hg = FH.HandGeo(ctx, "R", q_hand)           # pad points / directions of a hand posture in the wrist frame
    R = FH.align(a_loc, a_w, b_loc, b_w)        # wrist orientation: a_loc -> a_w exactly, b_loc toward b_w
    sol = FH.solve(ctx, "R", Pose(p, R), q_hand, ko, seed=q_prev)   # one IK solve (plan time) from a seed posture
    qs = FH.chain(ctx, "R", poses, q_hands, ko)  # warm-started IK along a pose list (continuity, one branch)
    JointPath("R", knots_fn, T)                  # one smooth joint path through knots (Hermite on the wrist's travel,
                                                 # minimum-jerk progress: no stop at the knots); hand targets ride along
    HandTo("R", q_goal, T, efforts)              # the hand alone (lane "R_hand") to a posture, minimum jerk
    JointHome("R")                               # arm + hand back to the start posture (minimum jerk, hand later)
    link_force(ctx, "R", obj, finger=None)      # summed contact force of hand links (one finger) on an object

Why joint-space knots: the arm follows a smooth target stream best (body v3/v4 velocity feed-forward); plan-time IK
at the knots with warm starts keeps one posture branch, and the Hermite spline on the wrist's travel with a
minimum-jerk progress is C1 in the joints with zero velocity only at the path's ends (blended, no stop-go).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import ArmDriver, commanded, write

SIDE_NAME = {"L": "Left", "R": "Right"}
FINGERS = ("thumb", "index", "middle", "ring", "little")
LEG = ("hip_flex", "hip_abd", "hip_rot", "knee_flex", "ankle_plantar", "ankle_inv", "toe_flex")


def unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def rot_about(axis, ang):
    a = unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def align(a_loc, a_w, b_loc, b_w, wb: float = 0.2):
    """Rotation R (local -> world) taking a_loc onto a_w (weight 1) and b_loc toward b_w (weight wb): Wahba by SVD."""
    A = np.stack([unit(a_loc), wb * unit(b_loc)], 1)
    B = np.stack([unit(a_w), wb * unit(b_w)], 1)
    U, _, Vt = np.linalg.svd(B @ A.T)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def frame(a_loc, a_w, b_loc, b_w):
    """Rotation taking a_loc onto a_w EXACTLY and the component of b_loc normal to a_loc onto that of b_w."""
    def basis(a, b):
        a = unit(a)
        b = unit(np.asarray(b, float) - float(np.dot(b, a)) * a)
        return np.stack([a, b, np.cross(a, b)], 1)
    return basis(a_w, b_w) @ basis(a_loc, b_loc).T


def hand_names(info, side):
    return [n for n in info["actuator_names"] if n.startswith(f"{side}_") and n.split("_")[1] in FINGERS]


def arm_names(info, side, trunk=False):
    from hoigenbench.skills.kin import TRUNK
    out = [n for n in info["actuator_names"] if n.startswith(f"{side}_") and n.split("_")[1] not in FINGERS
           and not any(n.endswith(x) for x in LEG)]
    return (list(TRUNK) if trunk else []) + out


class HandGeo:
    """Pad points of a hand posture in the wrist ({S}Hand) frame, from the private model (pad bodies)."""

    def __init__(self, ctx, side, q):
        k, S = ctx.kin, SIDE_NAME[side]
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(q)
        k._fk()
        W = k.wrist(side)
        self.side, self.q = side, dict(q)

        def loc(p):
            return W.R.T @ (np.asarray(p, float) - W.p)
        self.pad = {"thumb": loc(k.body_pose(f"{S}HandThumb3_pad").p)}
        for f, b in (("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("little", "Pinky")):
            self.pad[f] = loc(k.body_pose(f"{S}Hand{b}4_pad").p)
        self.tip = {f: loc(p) for f, p in zip(FINGERS, k.fingertips(side))}
        self.knuckle = loc(k.body_pose(f"{S}HandIndex2").p)
        self.little_knuckle = loc(k.body_pose(f"{S}HandPinky2").p)
        k.sync(ctx.obs["mj_qpos"])

    def mid(self, a="index", b="thumb"):
        return 0.5 * (self.pad[a] + self.pad[b])

    def axis(self, a="index", b="thumb"):
        """Unit vector from pad a to pad b (the pinch axis)."""
        return unit(self.pad[b] - self.pad[a])

    def fingers_dir(self):
        """Unit wrist -> index knuckle direction (the hand's long axis)."""
        return unit(self.knuckle)

    def wrist_for(self, p_mid, R, a="index", b="thumb") -> Pose:
        return Pose(np.asarray(p_mid, float) - R @ self.mid(a, b), R)


def keep_outs(ctx, side, boxes=(), table=True, other_arm=True, body=True, cross_body=True, finger_table_m=None):
    """Table + body + other arm keep-outs (no object capsules) plus extra boxes [(centre, half, groups, margin, name)].
    finger_table_m: the fingers' clearance from the table top (default the kit's 3 mm; 0 lets a fingertip work at the
    table, e.g. under a thin card's edge)."""
    from hoigenbench.skills.kin import KeepOut
    ko = ctx.kin.default_keep_outs(ctx.scene, side, objects=False, table=table, other_arm=other_arm, body=body,
                                   cross_body=cross_body)
    if table and finger_table_m is not None:
        for i, k in enumerate(ko):
            if k.name == "table":
                ko[i] = KeepOut(k.kind, k.params, ("upper", "forearm", "hand"), k.margin, "table")
                ko.append(KeepOut(k.kind, k.params, ("fingers",), float(finger_table_m), "table_fingers"))
                break
    for c, h, groups, margin, name in boxes:
        ko.append(KeepOut("box", (np.asarray(c, float), np.asarray(h, float)), tuple(groups), margin, name))
    return ko


def solve(ctx, side, pose, hand_q, ko, seed=None, iters=150, trunk=False, restarts=None, **kw):
    """One IK solve of the wrist pose with the hand at hand_q, from `seed` ({joint: rad}) or the current command."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(ctx.cmd.targets)
    if seed:
        k.set_commanded(seed)
    sol = k.solve(side, pose, trunk=trunk, keep_out=ko, hand_q=hand_q, iters=iters, restarts=restarts,
                  err="final", **kw)
    return sol


def arm_q(sol, side, hand_q=None):
    other = "L_" if side == "R" else "R_"
    q = {k: v for k, v in sol.targets.items() if not k.startswith(other)}
    if hand_q:
        q.update(hand_q)
    return q


def chain(ctx, side, poses, hand_qs, ko, seed=None, iters=60, trunk=False, **kw):
    """Warm-started IK along poses (each from the previous solution): [(q dict incl. hand, sol)]."""
    out, q = [], seed
    for P, hq in zip(poses, hand_qs):
        sol = solve(ctx, side, P, hq, ko, seed=q, iters=iters, trunk=trunk, restarts=False, **kw)
        q = arm_q(sol, side, hq)
        out.append((q, sol))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return out


def link_force(ctx, side, obj, finger=None, palm=False):
    """Summed contact force (N) of hand links (all, one finger, or the palm) on obj (a name or a tuple) this tick."""
    S = SIDE_NAME[side] + "Hand"
    objs = (obj,) if isinstance(obj, str) else tuple(obj)
    fn = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}
    tot = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if not a.startswith(S) or b not in objs:
                continue
            if finger is not None and not a.startswith(S + fn[finger]):
                continue
            if palm and a not in (S, S + "_pad_thenar", S + "_pad_hypothenar"):
                continue
            tot += float(c["force"])
    return tot


def touching(ctx, prefix, obj, min_N=0.3):
    objs = (obj,) if isinstance(obj, str) else tuple(obj)
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(prefix) and b in objs and float(c["force"]) >= min_N:
                return True
    return False


class JointPath(Skill):
    """One smooth joint path from the current command through knots(ctx) -> [q dict] (same keys), in T s.

    The knots are parameterised by the wrist's travel (FK), interpolated by a monotone-free Hermite spline (Catmull-Rom
    tangents) and run on a minimum-jerk progress, so the arm never stops at a knot. `efforts` {channel: e} (constant)
    and `stiff` {group: s} are written every tick. `gate(ctx) -> scale in [0, 1]` slows / holds the progress (contact
    gating); `until(ctx)` ends it DONE early. `hold_s`: extra seconds at the end before DONE."""
    name = "joint_path"

    def __init__(self, side, knots, T, efforts=None, stiff=None, gate=None, until=None, hold_s=0.05, name=None,
                 claims=None, timeout_s=None, profile="minjerk", log_every=0.0):
        self.side, self.knots_fn, self.T = side, knots, float(T)
        self.efforts, self.stiff_ = dict(efforts or {}), dict(stiff or {})
        self.gate, self.until, self.hold_s = gate, until, float(hold_s)
        self.claims = tuple(claims) if claims else (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s if timeout_s is not None else self.T + 4.0
        self.profile = profile
        if name:
            self.name = name

    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        knots = self.knots_fn(ctx) if callable(self.knots_fn) else self.knots_fn
        names = list(knots[-1])
        q0 = commanded(ctx, names)
        Q = [q0] + [dict(q0, **kq) for kq in knots]
        self.names = names
        self.Q = np.array([[q[n] for n in names] for q in Q])
        kin = ctx.kin
        wp = []
        for q in Q:
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            kin.set_commanded(q)
            kin._fk()
            wp.append(kin.wrist(self.side).p.copy())
        kin.sync(ctx.obs["mj_qpos"])
        seg = np.array([np.linalg.norm(wp[i + 1] - wp[i]) + 0.02 * np.linalg.norm(self.Q[i + 1] - self.Q[i])
                        for i in range(len(wp) - 1)])
        self.S = np.concatenate([[0.0], np.cumsum(seg) / max(seg.sum(), 1e-9)])
        n = len(self.Q)
        self.Mt = np.zeros_like(self.Q)
        for i in range(1, n - 1):
            self.Mt[i] = (self.Q[i + 1] - self.Q[i - 1]) / max(self.S[i + 1] - self.S[i - 1], 1e-9)
        self.tau, self.t0, self.done_t = 0.0, ctx.t, None
        self.t_expected_end = ctx.t + self.T + self.hold_s
        ctx.mark(skill=self.name, event="start", knots=n - 1)

    def path(self, s_):
        S, Q, Mt = self.S, self.Q, self.Mt
        i = int(np.clip(np.searchsorted(S, s_, side="right") - 1, 0, len(S) - 2))
        h = S[i + 1] - S[i]
        t = float(np.clip((s_ - S[i]) / max(h, 1e-9), 0.0, 1.0))
        h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
        h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
        return h00 * Q[i] + h10 * h * Mt[i] + h01 * Q[i + 1] + h11 * h * Mt[i + 1]

    def progress(self):
        return M.minjerk(self.tau) if self.profile == "minjerk" else self.tau

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        scale = 1.0 if self.gate is None else float(np.clip(self.gate(ctx), 0.0, 1.0))
        self.tau = min(1.0, self.tau + scale * ctx.dt / self.T)
        write(ctx, dict(zip(self.names, self.path(self.progress()))))
        for ch, e in self.efforts.items():
            ctx.cmd.effort(ch, e)
        for g, s in self.stiff_.items():
            ctx.cmd.stiff(g, s)
        if self.until is not None and self.until(ctx):
            ctx.mark(skill=self.name, event="until", tau=round(self.tau, 3))
            return Status.DONE
        if self.tau >= 1.0:
            if self.done_t is None:
                self.done_t = ctx.t
            if ctx.t - self.done_t >= self.hold_s:
                return Status.DONE
        return Status.RUNNING


class HandTo(Skill):
    """The hand alone (claims only <side>_hand) from its current command to q_goal in T s (minimum jerk), with grip
    efforts; `until(ctx)` ends it early; after T it holds q_goal until `hold_until(ctx)` (None: DONE at T)."""
    name = "hand_to"

    def __init__(self, side, q_goal, T=0.4, efforts=None, until=None, hold_until=None, stiff=None, name=None,
                 timeout_s=8.0):
        self.side, self.q1, self.T = side, dict(q_goal), float(T)
        self.efforts, self.until, self.hold_until = dict(efforts or {}), until, hold_until
        self.stiff_ = stiff
        self.claims = (f"{side}_hand",)
        self.timeout_s = timeout_s
        if name:
            self.name = name

    def start(self, ctx):
        q1 = self.q1(ctx) if callable(self.q1) else self.q1
        self.q1 = q1
        self.q0 = commanded(ctx, list(q1))
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + self.T

    def step(self, ctx):
        u = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T))
        write(ctx, {n: self.q0[n] + u * (self.q1[n] - self.q0[n]) for n in self.q1})
        for ch, e in self.efforts.items():
            ctx.cmd.effort(ch, e)
        if self.stiff_ is not None:
            ctx.cmd.stiff(f"{self.side}_hand", self.stiff_)
        if self.until is not None and self.until(ctx):
            return Status.DONE
        if ctx.t - self.t0 >= self.T:
            if self.hold_until is None or self.hold_until(ctx):
                return Status.DONE
        return Status.RUNNING


class JointHome(Skill):
    """Arm (and hand) back to the start posture in joint space, minimum jerk; the hand relaxes in the second half."""
    name = "joint_home"

    def __init__(self, side, T=1.6, rest_s=0.4, trunk=False, knots=None, timeout_s=6.0, name=None):
        self.side, self.T, self.rest_s, self.trunk = side, float(T), float(rest_s), trunk
        self.knots_fn = knots
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ())
        self.timeout_s = timeout_s
        if name:
            self.name = name

    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        names = arm_names(ctx.info, self.side, self.trunk) + hand_names(ctx.info, self.side)
        init = ctx.info["init_targets"]
        self.q1 = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in names}
        self.q0 = commanded(ctx, names)
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + self.T
        self.via = None
        if self.knots_fn is not None:            # optional via (e.g. up and behind the table edge first)
            self.via = self.knots_fn(ctx)
        ctx.mark(skill=self.name, event="start")

    def step(self, ctx):
        tt = ctx.t - self.t0
        u = M.minjerk(tt / self.T)
        uh = M.minjerk((tt - 0.3 * self.T) / (0.7 * self.T))
        q = {}
        for n in self.q1:
            uu = uh if n.split("_")[1] in FINGERS else u
            a, b = self.q0[n], self.q1[n]
            if self.via is not None and n in self.via:
                # quadratic Bezier through the via's pull (passes near the via at u = 0.5, no stop)
                c = 2 * self.via[n] - 0.5 * (a + b)
                q[n] = (1 - uu) ** 2 * a + 2 * uu * (1 - uu) * c + uu ** 2 * b
            else:
                q[n] = a + uu * (b - a)
        write(ctx, q)
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        for f in FINGERS:
            ctx.cmd.effort(f"{self.side}_{f}", 0.3)
        return Status.DONE if tt >= self.T + self.rest_s else Status.RUNNING


def dump_log_hook(Policy, every=60):
    """Write the executor log to $HGB_ADL_LOG_DIR/plan_log.json on finish and every `every` frames (diagnostics)."""
    import json
    import os
    _act = Policy.act

    def act(self, obs):
        a = _act(self, obs)
        d = os.environ.get("HGB_ADL_LOG_DIR")
        if d and self.ex is not None and (a is None or int(obs["frame"]) % every == 0):
            with open(os.path.join(d, "plan_log.json"), "w") as fh:
                json.dump({"t": float(obs["t"]), "steps": self.ex.summary(), "log": self.ex.ctx.log}, fh, default=str)
        return a
    Policy.act = act
    return Policy
