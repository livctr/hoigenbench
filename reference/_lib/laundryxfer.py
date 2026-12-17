"""laundryxfer: standing laundry transfer on the body (2026-12-08). Opt-in: a NEW module, nothing else changes.

Pieces (all poses from constants / obs / IK; contact only):
  hand_local(ctx, side, hand_q, bodies)     wrist-frame points of hand bodies with the hand at hand_q (commanded FK)
  hook_q(side, mcp, curl)                   four fingers curled as a hook, thumb alongside
  HingeDoor(ctx, door)                      vertical-hinge door from the constants: bar(q), tangent(q), face point, q(ctx)
  door_open_steps(...)                      hook the vertical bar from its hinge side (hand-shake hand), pull along the arc
                                            (unlatch + swing), let go, hand out; optional inner-face push to q_wide
  door_close_steps(...)                     flat fingers on the outer face, swept along the arc until the door reads shut
  handover_pose / carry knots               see reference/load_washer/plan.py (the chain that uses this module)
"""
import math
import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose

from _lib import finehand as FH

SIDE_NAME = {"L": "Left", "R": "Right"}
Z = np.array([0.0, 0.0, 1.0])


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def hand_local(ctx, side, hand_q, bodies):
    k, S = ctx.kin, SIDE_NAME[side]
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(ctx.cmd.targets)
    k.set_commanded(hand_q)
    k._fk()
    W = k.wrist(side)
    R, p = np.asarray(W.R, float), np.asarray(W.p, float)
    out = {b: R.T @ (np.asarray(k.body_pose(f"{S}Hand{b}").p, float) - p) for b in bodies}
    k.sync(ctx.obs["mj_qpos"])
    return out


def hook_q(side, mcp=0.35, curl=1.1, thumb=None):
    q = {}
    for f in ("index", "middle", "ring", "little"):
        q[f"{side}_{f}_mcp_flex"], q[f"{side}_{f}_curl"], q[f"{side}_{f}_mcp_abd"] = mcp, curl, 0.0
    q.update({f"{side}_thumb_cmc_flex": 0.1, f"{side}_thumb_cmc_abd": 0.35, f"{side}_thumb_cmc_opp": 0.2,
              f"{side}_thumb_mcp_flex": 0.1, f"{side}_thumb_ip_flex": 0.1})
    q.update(thumb or {})
    return q


def flat_q(side, mcp=0.12, curl=0.15):
    q = hook_q(side, mcp, curl)
    return q


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class HingeDoor:
    """A door on a vertical hinge. q (rad, + = open). Points given at q = 0 are carried with the leaf."""

    def __init__(self, ctx, door):
        C = ctx.info["constants"]["objects"][door]
        self.name = door
        J = C["joint"]
        self.piv = np.asarray(J["pivot_world"], float)
        self.ax = unit(J["axis_world"])
        self.h0 = np.asarray(C["handle_pose0"]["pos"], float)
        self.len = float(C["handle"]["length"])
        self.rad = float(C["handle"]["radius"])
        self.bar0 = self.h0 + np.asarray(C["handle"].get("centre_local", [0.0, 0.0, self.len / 2]), float)   # bar centre, closed
        self.horizontal = abs(float(np.asarray(C["handle"].get("axis_local", [0, 0, 1]), float)[0])) > 0.5
        self.sgn = float(self.ax[2])                       # rotation about +z by sgn * q
        self.lea0 = unit([self.bar0[0] - self.piv[0], 0.0, 0.0])   # along the closed leaf, hinge -> free edge
        self.thick = abs(float(self.piv[1])) if False else 0.05

    def lea(self, q):
        return self.R(q) @ self.lea0

    def n_out(self, q):
        """Outward normal of the OUTER face (toward the subject when shut)."""
        return self.R(q) @ np.array([0.0, -1.0, 0.0])

    def R(self, q):
        return Rz(self.sgn * q)

    def at(self, p0, q):
        return self.piv + self.R(q) @ (np.asarray(p0, float) - self.piv)

    def tangent(self, p0, q):
        r = self.at(p0, q) - self.piv
        return unit(np.cross(self.ax, r))

    def q(self, ctx):
        return float(np.asarray(ctx.obs["extra"][self.name + "_q"]).reshape(-1)[0])


def hook_frame(ctx, side, hq):
    """Wrist-frame hook geometry of the curled fingers (index..ring): c (centroid of the finger joints + pads = inside the C),
    f (row axis index -> ring), d (C centroid -> its opening, normal to f: the direction the hand pulls a hooked bar)."""
    names = [f"{fg}{i}" for fg in ("Index", "Middle", "Ring") for i in ("2", "3", "4", "4_pad")]
    L = hand_local(ctx, side, hq, names)
    c = np.mean([L[n] for n in names], 0)
    f = unit(L["Ring4_pad"] - L["Index4_pad"])
    op = np.mean([0.5 * (L[fg + "2"] + L[fg + "4_pad"]) for fg in ("Index", "Middle", "Ring")], 0)
    d = op - c
    d = unit(d - f * float(d @ f))
    return {"c": c, "f": f, "d": d, "L": L}


def hook_pose(D, fr, q, yaw=0.0, sign=1.0, seat=0.0, shift=(0.0, 0.0, 0.0)):
    """Wrist pose with a HORIZONTAL bar inside the hook at door angle q: finger row along sign * leaf, the hook's opening toward
    the arc tangent turned back by `yaw` rad (the hand follows the door only part of the way). seat: the hand ahead of the bar
    along the pull axis (m; > 0 presses the C's back on the bar). shift: (leaf, pull axis, up) m."""
    b = D.at(D.bar0, q)
    t = D.tangent(D.bar0, q)
    tq = Rz(-D.sgn * yaw) @ t
    lq = Rz(-D.sgn * yaw) @ D.lea(q)
    Rw = FH.frame(fr["d"], tq, fr["f"], sign * lq)
    c_w = b + tq * seat + D.lea(q) * shift[0] + tq * shift[1] + Z * shift[2]
    return Pose(c_w - Rw @ fr["c"], Rw)


class Until(Skill):
    """Wait until fn(ctx) or timeout."""
    name = "until"

    def __init__(self, fn, timeout_s=3.0, name=None):
        self.fn, self.timeout_s = fn, float(timeout_s)
        if name:
            self.name = name

    def start(self, ctx):
        self.t0 = float(ctx.t)

    def step(self, ctx):
        return Status.DONE if (self.fn(ctx) or ctx.t - self.t0 > self.timeout_s) else Status.RUNNING


class HandTo(Skill):
    """Hand joints to hand_q in T s (minimum jerk)."""
    name = "hand_to"

    def __init__(self, side, hand_q, T=0.5, name=None):
        self.side, self.hq, self.T = side, hand_q, float(T)
        if name:
            self.name = name

    def start(self, ctx):
        from hoigenbench.skills.reach import commanded
        hq = self.hq(ctx) if callable(self.hq) else self.hq
        self.q1 = dict(hq)
        self.q0 = commanded(ctx, list(self.q1))
        self.t0 = float(ctx.t)

    def step(self, ctx):
        from hoigenbench.skills.reach import write
        s = min(1.0, (ctx.t - self.t0) / max(self.T, 1e-3))
        s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        write(ctx, {k: self.q0[k] + s * (self.q1[k] - self.q0[k]) for k in self.q1})
        return Status.DONE if s >= 1.0 else Status.RUNNING


def solve_knots(ctx, side, poses, hand_q, trunk=False, seed=None, tag="lx", iters=150, w_rot=0.5, table=False, restarts_first=True):
    """Chained IK -> ([arm(+trunk) knot dicts], [err mm])."""
    from _lib import edgepinch as EP
    ko = FH.keep_outs(ctx, side, table=table)
    out, errs, q = [], [], seed
    for i, P in enumerate(poses):
        so = FH.solve(ctx, side, P, hand_q, ko, seed=q, iters=iters, trunk=trunk, restarts=(restarts_first and i == 0 and seed is None), w_rot=w_rot)
        q = FH.arm_q(so, side, hand_q)
        out.append(EP.arm_only(ctx, side, q, trunk))
        errs.append(round(float(so.pos_err_true_m) * 1e3, 1))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    print(f"LX {tag} err mm", errs, flush=True)
    return out, errs


def door_open_steps(ctx, side, door, *, q_pull_deg=45.0, n=5, yaw_k=0.5, T_reach=1.8, T_in=0.7, T_pull=1.6, lead=0.035, mcp=0.3, curl=0.8,
                    curl_pre=0.25, up=0.08, back=0.012, trunk=True, after=None, tag="do", T_out=0.7, profile="minjerk", unlatch=0.07, T_unlatch=0.35):
    """Overhand hook of a horizontal door bar + pull along the arc. Steps: <tag>_shape (fingers nearly straight) + <tag>_reach
    (above and behind the bar) -> <tag>_in (down between the bar and the door) -> <tag>_hook (curl) -> <tag>_pull (door-fixed hook
    poses to q_pull, leading by `lead` m) -> <tag>_unhook + <tag>_out (up and out). Returns (steps, last, D)."""
    D = HingeDoor(ctx, door)
    hq, hq0 = hook_q(side, mcp, curl), hook_q(side, mcp, curl_pre)
    fr = hook_frame(ctx, side, hq)
    st = {}
    arm = (side + "_arm",) + (("trunk",) if trunk else ())

    def plan(c):
        if "k" not in st:
            qs = np.radians(np.linspace(0.0, q_pull_deg, n))
            best = None
            for sg in (1.0, -1.0):
                P_in = hook_pose(D, fr, 0.0, sign=sg, shift=(0.0, -back, 0.0))
                P_pre = hook_pose(D, fr, 0.0, sign=sg, shift=(0.0, -back, up))
                P_via = Pose(P_pre.p + np.array([0.0, -0.05, 0.03]), P_pre.R)
                kn, er = solve_knots(c, side, [P_in, P_pre, P_via], hq, trunk=trunk, tag=tag + f" sign {sg:+.0f} in/pre/via")
                if best is None or sum(er) < best[0]:
                    best = (sum(er), sg, kn)
            _, sg, kn = best
            pulls = [hook_pose(D, fr, q, yaw=yaw_k * q, sign=sg, seat=lead) for q in qs[1:]]
            P_un = hook_pose(D, fr, 0.0, sign=sg, seat=unlatch)
            ku, _ = solve_knots(c, side, [P_un], hq, trunk=trunk, seed=dict(kn[0], **hq), tag=tag + " unlatch")
            qe = qs[-1]
            P_out = hook_pose(D, fr, qe, yaw=yaw_k * qe, sign=sg, shift=(0.0, -0.02, up))
            kp, ep = solve_knots(c, side, pulls + [P_out], hq, trunk=trunk, seed=dict(kn[0], **hq), tag=tag + " pull.. out")
            st["k"] = {"reach": [kn[2], kn[1]], "in": [kn[0]], "pull": kp[:-1], "out": [kp[-1]], "un": ku}
        return st["k"]

    def pull_knots(c):                                   # from the measured door angle on (the unlatch leaves the door a few deg open)
        k_ = plan(c)
        i0 = int(np.searchsorted(np.radians(np.linspace(0.0, q_pull_deg, n))[1:], D.q(c) + math.radians(3.0)))
        return k_["pull"][min(i0, len(k_["pull"]) - 1):]

    s = [Step(tag + "_shape", HandTo(side, hq0, 0.8, name=tag + "_shape"), lane=side + "_hand", after=after),
         Step(tag + "_reach", FH.JointPath(side, lambda c: plan(c)["reach"], T_reach, name=tag + "_reach", claims=arm), lane=side, after=after),
         Step(tag + "_in", FH.JointPath(side, lambda c: plan(c)["in"], T_in, name=tag + "_in", claims=arm), lane=side, after=tag + "_reach"),
         Step(tag + "_hook", HandTo(side, hq, 0.4, name=tag + "_hook"), lane=side + "_hand", after=tag + "_in"),
         Step(tag + "_unlatch", FH.JointPath(side, lambda c: plan(c)["un"], T_unlatch, name=tag + "_unlatch", claims=arm, hold_s=0.3,
                                             until=lambda c: D.q(c) > math.radians(1.0)), lane=side, after=tag + "_hook"),
         Step(tag + "_pull", FH.JointPath(side, pull_knots, T_pull, name=tag + "_pull", claims=arm, profile=profile), lane=side, after=tag + "_unlatch"),
         Step(tag + "_unhook", HandTo(side, hq0, 0.3, name=tag + "_unhook"), lane=side + "_hand", after=tag + "_pull"),
         Step(tag + "_out", FH.JointPath(side, lambda c: plan(c)["out"], T_out, name=tag + "_out", claims=arm), lane=side, after=tag + "_pull")]
    return s, tag + "_out", D


def face_pose(ctx, side, D, hq, q, s, z, *, face="inner", use="dorsum", gap=0.0, pitch_deg=20.0, yaw=0.0, fingers="down", q_ori=None):
    """Wrist pose with the flat fingers (index..ring pads' centre) at the leaf's face, `s` m from the hinge at height z, `gap` m off
    it (< 0: commanded into it). face inner = the side toward the machine when shut (pushing there OPENS the door), outer = the
    subject's side (pushing there SHUTS it). use dorsum: the back of the fingers meets the face; palm: the pads do.
    Fingers point down (or up), tipped pitch_deg toward the free edge; yaw rad turns the hand back toward the closed-door frame."""
    L = hand_local(ctx, side, hq, ["Index4_pad", "Middle4_pad", "Ring4_pad", "Middle2", "Thumb3_pad"])
    c = (L["Index4_pad"] + L["Middle4_pad"] + L["Ring4_pad"]) / 3.0
    fdir = unit(c - L["Middle2"])                                   # knuckle -> pads
    row = unit(L["Ring4_pad"] - L["Index4_pad"])
    th = L["Thumb3_pad"] - c
    pal = np.cross(row, fdir)
    palmar = unit(pal) * (1.0 if float(pal @ th) > 0 else -1.0)     # palmar normal (the thumb's side)
    n_face = D.n_out(q) if face == "outer" else -D.n_out(q)         # outward normal of the touched face
    a = math.radians(pitch_deg)
    f_w = unit((-Z if fingers == "down" else Z) * math.cos(a) + D.lea(q) * math.sin(a))
    p_dir = Rz(-D.sgn * yaw) @ (n_face if use == "dorsum" else -n_face)
    if q_ori is not None:                                           # world-fixed hand orientation: as if the door stood at q_ori
        nf = D.n_out(q_ori) if face == "outer" else -D.n_out(q_ori)
        p_dir = nf if use == "dorsum" else -nf
        f_w = unit((-Z if fingers == "down" else Z) * math.cos(a) + D.lea(q_ori) * math.sin(a))
    Rw = FH.frame(palmar, p_dir, fdir, f_w)
    c_touch = c - palmar * 0.014 if use == "dorsum" else c          # dorsal surface ~ 14 mm behind the pads
    p = D.piv + D.lea(q) * s + (D.n_out(q) * 0.05 if face == "outer" else 0.0) + n_face * gap
    p = np.array([p[0], p[1], z])
    return Pose(p - Rw @ c_touch, Rw)


def door_push_steps(ctx, side, D, *, q_to_deg, face="inner", use="dorsum", s=0.33, z=1.0, press=0.03, gap_pre=0.05, n=5, T_reach=1.2, T_push=1.2,
                    trunk=False, after=None, tag="dp", yaw_k=0.0, pitch_deg=20.0, fingers="down", edge_via=0.08, hq=None, until=None, T_out=0.6, q_ori_deg=None):
    """Push the leaf with the flat fingers from the measured door angle to q_to (inner face: opens; outer face: shuts).
    Steps: <tag>_reach (round the free edge when face is inner, to gap_pre off the face) -> <tag>_push (door-fixed contact poses,
    commanded `press` m into the face) -> <tag>_out (back off the face). Returns (steps, last)."""
    hq = hq or flat_q(side)
    st = {}
    arm = (side + "_arm",) + (("trunk",) if trunk else ())

    def plan(c):
        if "k" not in st:
            q0 = D.q(c)
            q1 = math.radians(q_to_deg)
            kw = dict(face=face, use=use, pitch_deg=pitch_deg, fingers=fingers, q_ori=(None if q_ori_deg is None else math.radians(q_ori_deg)))
            pre = face_pose(c, side, D, hq, q0, s, z, gap=gap_pre, **kw)
            poses = []
            if face == "inner" and edge_via:                         # round the free edge: beyond it on the subject's side, then beyond it on the machine side
                r_edge = float(np.linalg.norm(D.bar0[:2] - D.piv[:2])) + 0.09
                for off in (0.03, -gap_pre):
                    pe = D.piv + D.lea(q0) * (r_edge + edge_via) + D.n_out(q0) * off
                    poses.append(Pose(pre.p + np.array([pe[0], pe[1], z]) - np.array([*(D.piv + D.lea(q0) * s - D.n_out(q0) * gap_pre)[:2], z]), pre.R))
            poses.append(pre)
            qs = np.linspace(q0, q1, n)
            poses += [face_pose(c, side, D, hq, q, s, z, gap=-press, yaw=yaw_k * (q - q0), **kw) for q in qs]
            poses.append(face_pose(c, side, D, hq, q1, s, z, gap=gap_pre, yaw=yaw_k * (q1 - q0), **kw))
            kn, er = solve_knots(c, side, poses, hq, trunk=trunk, tag=tag + f" {face} q {math.degrees(q0):.0f}->{q_to_deg:.0f} via/pre/push../out")
            m = len(poses) - n - 1
            st["k"] = {"reach": kn[:m], "push": kn[m:-1], "out": kn[-1:]}
        return st["k"]

    steps = [Step(tag + "_shape", HandTo(side, hq, 0.5, name=tag + "_shape"), lane=side + "_hand", after=after),
             Step(tag + "_reach", FH.JointPath(side, lambda c: plan(c)["reach"], T_reach, name=tag + "_reach", claims=arm), lane=side, after=after),
             Step(tag + "_push", FH.JointPath(side, lambda c: plan(c)["push"], T_push, name=tag + "_push", claims=arm, until=until), lane=side, after=tag + "_reach"),
             Step(tag + "_out", FH.JointPath(side, lambda c: plan(c)["out"], T_out, name=tag + "_out", claims=arm), lane=side, after=tag + "_push")]
    return steps, tag + "_out"


def flat_pose(ctx, side, hq, p, palmar_w, f_w, use="dorsum"):
    """Wrist pose with the flat fingers' pad centre (index..ring; use dorsum: the back of the fingers, 14 mm behind) at world p,
    the palmar normal along palmar_w and the fingers along f_w (world-fixed orientation)."""
    L = hand_local(ctx, side, hq, ["Index4_pad", "Middle4_pad", "Ring4_pad", "Middle2", "Thumb3_pad"])
    c = (L["Index4_pad"] + L["Middle4_pad"] + L["Ring4_pad"]) / 3.0
    fdir = unit(c - L["Middle2"])
    row = unit(L["Ring4_pad"] - L["Index4_pad"])
    pal = np.cross(row, fdir)
    palmar = unit(pal) * (1.0 if float(pal @ (L["Thumb3_pad"] - c)) > 0 else -1.0)
    Rw = FH.frame(palmar, unit(palmar_w), fdir, unit(f_w))
    return Pose(np.asarray(p, float) - Rw @ (c - palmar * 0.014 if use == "dorsum" else c), Rw)


def sweep_steps(ctx, side, pts_reach, pts_sweep, pts_out, palmar_w, f_w, *, use="dorsum", hq=None, T_reach=1.4, T_sweep=1.4, T_out=0.8, trunk=False,
                after=None, tag="sw", until=None):
    """A flat-hand sweep with a world-fixed hand orientation (e.g. the back of the hand pushing a door leaf open, the palm pushing it
    shut): <tag>_reach through pts_reach -> <tag>_sweep through pts_sweep (ends early when until(ctx)) -> <tag>_out. pts may be a
    callable ctx -> list (planned at the first step's start, e.g. from the measured door angle). Returns (steps, last)."""
    hq = hq or flat_q(side)
    st = {}
    arm = (side + "_arm",) + (("trunk",) if trunk else ())

    def plan(c):
        if "k" not in st:
            A, B, C = [list(x(c) if callable(x) else x) for x in (pts_reach, pts_sweep, pts_out)]
            poses = [flat_pose(c, side, hq, p, palmar_w, f_w, use) for p in A + B + C]
            kn, er = solve_knots(c, side, poses, hq, trunk=trunk, tag=tag + " reach/sweep/out")
            st["k"] = {"reach": kn[:len(A)], "sweep": kn[len(A):len(A) + len(B)], "out": kn[len(A) + len(B):]}
        return st["k"]

    steps = [Step(tag + "_shape", HandTo(side, hq, 0.5, name=tag + "_shape"), lane=side + "_hand", after=after),
             Step(tag + "_reach", FH.JointPath(side, lambda c: plan(c)["reach"], T_reach, name=tag + "_reach", claims=arm), lane=side, after=after),
             Step(tag + "_sweep", FH.JointPath(side, lambda c: plan(c)["sweep"], T_sweep, name=tag + "_sweep", claims=arm, until=until), lane=side, after=tag + "_reach"),
             Step(tag + "_out", FH.JointPath(side, lambda c: plan(c)["out"], T_out, name=tag + "_out", claims=arm), lane=side, after=tag + "_sweep")]
    return steps, tag + "_out"


class DoorWatch(Skill):
    """Blackboard <key>_q (deg) every tick."""
    name = "door_watch"

    def __init__(self, D, key="door"):
        self.D, self.key = D, key

    def start(self, ctx):
        pass

    def step(self, ctx):
        ctx.blackboard[self.key + "_q"] = math.degrees(self.D.q(ctx))
        return Status.RUNNING
