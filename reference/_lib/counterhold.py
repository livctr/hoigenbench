"""Two-hand counter-hold (2026-12-10): one hand keeps a thin plate / sheet / held item STILL while the other hand
peels, hooks or opens it. Opt-in: nothing uses this file unless a plan imports it.

Why (measured, unwrap_bandage): a hold that "has the object" still fails under the other hand's load
when (1) the load's lever to the hold is long (a hook 80 mm from a two-point side-edge pinch = 52 N mm on a pinch whose
couple arm is 16 mm at 4 N per digit), (2) a pinching digit is unloaded (thumb vs index + middle with the middle at
1.5 N: the hold turns 18 deg in-plane as soon as the first hand lets go), (3) an idle finger of the holding hand lies on
the part that has to move (the ring finger on the front sheet, 8.6 N). So the hold is planned AGAINST THE LOAD:

  couple_gate(points, N, mu, load_p, load_F, ...)   PLAN TIME statics: can point contacts (friction only, each with a
      small pad-patch torsion) carry the other hand's force at load_p? -> dict(margin, lever_mm, torque_Nmm, ...).
      margin < 1.5: move the hold toward the load, spread the digits across the torque axis, or raise N.
  edge_hold(ctx, side, pose, half, at=, ...)        a padpinch pad pinch across a thin plate's two side EDGES at `at`
      (m along the plate), pads on the plate's own edge only (z_off: behind a hinged leaf that must stay free), the
      other hand / other leaf as obstacles, reachable candidates first (padpinch.plan under the hood).
  hand_box(ctx, side, pose, ...)                    the other hand's nearby finger geoms as obstacle boxes (object frame).
  HoldWatch(key, obj, ref=, ...)                    the stays-put check: the held part's pose (or tracked points:
      cloth vertices) relative to the world / the holding hand, every tick: blackboard key + "_slide_mm", "_rot_deg",
      "_max_mm", "_ok". arm it with blackboard[key + "_arm"] = True (or at start); it never fails a plan by itself.
  ok(key) / slid(key)                               gates for the other hand's steps (when= / until=).
  load_feed(base, gain, side, entities, ...)        F_goal callable for padpinch.PadHold: the hold force follows the
      OTHER hand's measured force on the object (both hands in one force loop), low-passed and capped.
  ShapeHold(side, shape, key, entities, ...)        hand-only hold on a flatpick.TipShape (thumb vs index + middle) with
      EVERY digit in its own force loop (aperture for the thumb, an MCP offset per finger): no unloaded digit.
  LeafFollow(side, key, target_fn, angle_fn, tip_fn, q_goal, ...)   the working hand: a fingertip that follows a hinged
      leaf's measured pose with a lead and pushes it open, frozen while the hold is out of bounds (gate=ok(key)).
  ArmKeep(side, key, ...)                           the holding ARM claimed and its command kept for the whole phase.
  hold_steps(...)                                   pre-approach + PadSeat + PadHold + HoldWatch as executor Steps.

STATUS: couple_gate, ShapeHold, HoldWatch, ArmKeep are measured on the body (unwrap_bandage DEV resumes: the
hold moves 0.2 mm / 0.8 deg while the other hand opens the front sheet 8 deg). edge_hold / hold_steps (padpinch route)
plan reachable candidates but the one seat tried knocked the wrapper: NOT validated. load_feed is untested in a
passing run (a staged F_goal was used: low for the hand-over, high for the load). LeafFollow is DEV: it opens the sheet
the same 8 deg as the open-loop arc and keeps it open 1.5 s instead of 0.6 s, but the tip then stays 12 mm from its
target and the sheet shuts (cause not isolated).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose

_SN = {"R": "RightHand", "L": "LeftHand"}


# ======================================================================================================================
# Plan time
# ======================================================================================================================
def couple_gate(points, N, mu, load_p, load_F, *, axis=1, patch_mm=4.85, brace=()):
    """Friction-only statics of a pinch on a rigid plate. points: contact points (m, object frame) of the pinching
    digits, each pressing along +-e[axis] with N (float or per-point list, N); mu: friction. The load load_F (N, object
    frame) acts at load_p. Each contact gives a tangential friction force (|f| <= mu N, in the plane normal to the
    pinch axis) and a torsion about the pinch axis (<= mu N patch_mm / 2: a pad row on a thin edge). brace: extra
    one-sided point supports [(p, n, Fmax)] (a finger behind the plate: force s n, 0 <= s <= Fmax).
    -> dict(margin = largest load multiple the hold carries, lever_mm = the load's lever to the pinch centroid,
    torque_Nmm = the load's moment about the pinch axis through the centroid, need_N = N per digit for margin 1.5)."""
    from scipy.optimize import linprog
    P = np.atleast_2d(np.asarray(points, float))
    n = len(P)
    Ns = np.full(n, float(N)) if np.ndim(N) == 0 else np.asarray(N, float)
    ea = np.eye(3)[axis]
    t1, t2 = np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
    c = P.mean(axis=0)
    lp, lF = np.asarray(load_p, float), np.asarray(load_F, float)
    # unknowns: per contact (f1, f2, tau), per brace s, then the load scale lam; maximise lam
    nb = len(brace)
    nv = 3 * n + nb + 1
    A, b = np.zeros((6, nv)), np.zeros(6)
    for i in range(n):
        r = P[i] - c
        for j, t in enumerate((t1, t2)):
            A[:3, 3 * i + j] = t
            A[3:, 3 * i + j] = np.cross(r, t)
        A[3:, 3 * i + 2] = ea
    for k, (bp, bn, _) in enumerate(brace):
        bn = np.asarray(bn, float)
        A[:3, 3 * n + k] = bn
        A[3:, 3 * n + k] = np.cross(np.asarray(bp, float) - c, bn)
    A[:3, -1] = lF
    A[3:, -1] = np.cross(lp - c, lF)
    # the pinch-axis force component is carried by the normal forces themselves (bilateral for an opposed pinch)
    keep = [j for j in range(3) if j != axis] + [3, 4, 5]
    bounds = []
    for i in range(n):
        fm = mu * Ns[i] / math.sqrt(2.0)
        bounds += [(-fm, fm), (-fm, fm), (-mu * Ns[i] * patch_mm * 5e-4, mu * Ns[i] * patch_mm * 5e-4)]
    bounds += [(0.0, float(bm)) for _, _, bm in brace] + [(0.0, None)]
    cost = np.zeros(nv)
    cost[-1] = -1.0
    r = linprog(cost, A_eq=A[keep], b_eq=b[keep], bounds=bounds, method="highs")
    lam = float(r.x[-1]) if r.success else 0.0
    M = np.cross(lp - c, lF)
    return dict(margin=round(lam, 2), lever_mm=round(1e3 * float(np.linalg.norm((lp - c) - ((lp - c) @ ea) * ea)), 1),
                torque_Nmm=round(1e3 * float(M @ ea), 1), force_N=round(float(np.linalg.norm(lF)), 2),
                need_N=(round(float(np.mean(Ns)) * 1.5 / lam, 1) if lam > 1e-6 else None))


def hand_box(ctx, side, pose, pad=0.003, near=0.05, half=None, bodies=("Thumb", "Index", "Middle", "Ring", "Pinky")):
    """The finger geoms of hand `side` NOW that lie within `near` (m) of the object (its box `half`, or its origin) as
    obstacle boxes [(centre, R, half)] in the object frame pose = (pos, R): one box per geom (its bounding sphere)."""
    import mujoco
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.mj.mj_kinematics(k.m, k.d)
    pos, R = pose
    S = _SN[side]
    hb = np.zeros(3) if half is None else np.asarray(half, float)
    out = []
    for g in range(k.m.ngeom):
        bn = mujoco.mj_id2name(k.m, mujoco.mjtObj.mjOBJ_BODY, int(k.m.geom_bodyid[g])) or ""
        if not bn.startswith(S) or not any(b in bn for b in bodies):
            continue
        if not (k.m.geom_contype[g] | k.m.geom_conaffinity[g]):
            continue
        p = R.T @ (np.asarray(k.d.geom_xpos[g], float) - pos)
        r = float(k.m.geom_rbound[g])
        if float(np.linalg.norm(np.maximum(np.abs(p) - hb, 0.0))) - r > near:
            continue
        out.append((p, np.eye(3), np.full(3, r + pad)))
    return out


def edge_hold(ctx, side, pose, half, *, at=0.0, z_off=-0.0035, thick=0.0035, axis=1, signs=(1, -1), fingers=1,
              others=("tuck",), obstacles=(), phis=None, ko=None, top=6, verbose=None, **kw):
    """Pad pinch across the two side edges of a thin plate (object frame: x along the plate, `axis` across it, z its
    normal), at `at` (m along x). The pads are planned on a virtual slab z_off +- thick (so they meet the plate's own
    edge from the z_off side and stay off a second leaf on the other side); obstacles: [(centre, R, half)] in the
    OBJECT frame (the other leaf, hand_box of the other hand). -> [PadGrasp] reachable first, best first; each has
    .sign and .ik. kw goes to padpinch.plan (hand_axis=, margin=, prefer=...)."""
    from . import padpinch as PD
    h = np.asarray(half, float).copy()
    h[2] = float(thick)
    org = np.array([0.0, 0.0, float(z_off)])
    obst = [(np.asarray(c, float) - org, np.asarray(Ro, float), np.asarray(hh, float)) for c, Ro, hh in obstacles]
    off = np.zeros(3)
    off[0] = float(at)
    out = []
    for s in signs:
        gs = PD.plan(ctx, side, h, axis, sign=s, obstacles=obst, fingers=fingers, others=others, phis=phis, pose=pose,
                     top=top, origin=org, off=off, ko=ko, **kw)
        for g in gs:
            g.sign = s
            out.append(g)
    out.sort(key=lambda g: (g.ik["err_mm"] > 4.0 or g.ik["rot_deg"] > 5.0, g.cost))
    if verbose:
        for g in out[:verbose]:
            print("CH edge_hold cand sign", g.sign, "phi", round(math.degrees(g.phi)), "cost", round(float(g.cost), 3), "ik", g.ik,
                  "clear", g.report().get("clear_mm"), flush=True)
    return out


# ======================================================================================================================
# Run time
# ======================================================================================================================
def _rotdeg(Ra, Rb):
    c = 0.5 * (float(np.trace(Ra.T @ Rb)) - 1.0)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class HoldWatch(Skill):
    """Stays-put monitor (no claims, never FAILS). obj: scene object name or callable ctx -> (pos, R); ref: None =
    world, "L" / "R" = that hand's wrist frame (in-hand slide), or callable ctx -> (pos, R). points: object-frame
    points (m) whose displacement is tracked (default: the object's origin), or pts_fn(ctx) -> (n, 3) WORLD points
    (cloth vertices under a press). The reference is taken when blackboard[key + "_arm"] becomes True (arm=True: at
    start; set it False and True again to re-reference after a deliberate re-seat). Writes key + "_slide_mm" (worst
    point now), "_rot_deg", "_max_mm" / "_max_deg" (since armed), "_ok" (both within slide_mm / rot_deg now),
    "_slid_t" (first time out of bounds). Ends on blackboard[key + "_end"]."""
    name = "hold_watch"
    claims = ()

    def __init__(self, key, obj=None, *, ref=None, points=None, pts_fn=None, slide_mm=3.0, rot_deg=5.0, arm=True,
                 timeout_s=80.0, log_every=0.0):
        self.key, self.obj, self.ref, self.pts_fn = key, obj, ref, pts_fn
        self.points = None if points is None else np.atleast_2d(np.asarray(points, float))
        self.slide_mm, self.rot_deg, self.arm0, self.timeout_s, self.log_every = slide_mm, rot_deg, arm, timeout_s, log_every

    def _pose(self, ctx, what):
        if what is None:
            return np.zeros(3), np.eye(3)
        if callable(what):
            p, R = what(ctx)
            return np.asarray(p, float), np.asarray(R, float)
        if what in ("L", "R"):
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            k._fk()
            W = k.wrist(what)
            return np.asarray(W.p, float), np.asarray(W.R, float)
        o = ctx.scene.obj(what)
        return np.asarray(o.pos, float), np.asarray(o.R, float)

    def _state(self, ctx):
        rp, rR = self._pose(ctx, self.ref)
        if self.pts_fn is not None:
            W = np.atleast_2d(np.asarray(self.pts_fn(ctx), float))
            return (W - rp) @ rR, None
        op, oR = self._pose(ctx, self.obj)
        P = np.zeros((1, 3)) if self.points is None else self.points
        return ((op + P @ oR.T) - rp) @ rR, rR.T @ oR

    def start(self, ctx):
        bb = ctx.blackboard
        self.ref0 = None
        self.tn = ctx.t
        if self.arm0:
            bb[self.key + "_arm"] = True
        bb.setdefault(self.key + "_ok", False)
        self.t_expected_end = None

    def step(self, ctx):
        bb, k = ctx.blackboard, self.key
        if bb.get(k + "_end"):
            return Status.DONE
        if not bb.get(k + "_arm"):
            self.ref0 = None
            bb[k + "_ok"] = False
            return Status.RUNNING
        X, R = self._state(ctx)
        if self.ref0 is None:
            self.ref0 = (X.copy(), None if R is None else R.copy())
            bb[k + "_max_mm"], bb[k + "_max_deg"] = 0.0, 0.0
            bb.pop(k + "_slid_t", None)
        d = 1e3 * float(np.max(np.linalg.norm(X - self.ref0[0], axis=1))) if X.shape == self.ref0[0].shape else float("nan")
        a = 0.0 if R is None else _rotdeg(self.ref0[1], R)
        bb[k + "_slide_mm"], bb[k + "_rot_deg"] = d, a
        bb[k + "_max_mm"], bb[k + "_max_deg"] = max(bb[k + "_max_mm"], d), max(bb[k + "_max_deg"], a)
        good = d <= self.slide_mm and a <= self.rot_deg
        bb[k + "_ok"] = good
        if not good and (k + "_slid_t") not in bb:
            bb[k + "_slid_t"] = ctx.t
            ctx.mark(skill=self.name, event="slid", key=k, mm=round(d, 1), deg=round(a, 1))
        if self.log_every and ctx.t >= self.tn:
            self.tn = ctx.t + self.log_every
            print(f"CH watch {k} t {ctx.t:6.2f} slide_mm {d:5.1f} rot_deg {a:5.1f} max {bb[k + '_max_mm']:.1f} / {bb[k + '_max_deg']:.1f} ok {good}", flush=True)
        return Status.RUNNING


def ok(key):
    """when= / until= gate: the watched part is within bounds now."""
    return lambda ctx: bool(ctx.blackboard.get(key + "_ok"))


def slid(key):
    return lambda ctx: (key + "_slid_t") in ctx.blackboard


def hand_force(ctx, side, entities):
    S = _SN[side]
    f = 0.0
    for c in ctx.obs["contacts"]:
        a, b = c["a"], c["b"]
        if (a.startswith(S) and b in entities) or (b.startswith(S) and a in entities):
            f += float(c["force"])
    return f


def load_feed(base, gain, side, entities, *, F_max=14.0, tau=0.15, key=None):
    """F_goal(ctx) for the HOLDING hand's force loop: base + gain x the force of hand `side` (the working hand) on
    `entities`, low-passed (tau s), capped at F_max. key: also written to blackboard[key + "_Fgoal"]."""
    st = {"t": None, "f": 0.0}

    def F(ctx):
        f = hand_force(ctx, side, entities)
        if st["t"] is None:
            st["f"] = f
        else:
            a = min(1.0, max(0.0, (ctx.t - st["t"]) / max(tau, 1e-3)))
            st["f"] += a * (f - st["f"])
        st["t"] = ctx.t
        g = min(F_max, base + gain * st["f"])
        if key:
            ctx.blackboard[key + "_Fgoal"] = g
        return g
    return F


class ShapeHold(Skill):
    """Hand-only force-balanced hold on a parametric shape (flatpick.TipShape: thumb vs index + middle, q(ap) / w /
    over_m): EVERY pinching digit keeps its share of the load. The thumb's force is servoed with the aperture; each
    finger's with its own MCP-flexion offset (an unloaded finger closes until it carries share x F, an overloaded one
    backs off), so the hold has no in-plane couple when the other hand lets go. F_goal: N on the thumb, float or
    callable ctx -> N (load_feed). Writes blackboard key + "_F" = {digit: N}, "_bal" = min finger share / target,
    "_held" (thumb and every finger above F_min for 0.2 s), "_ap". Opens on blackboard[key + "_open"] (-> "_released")."""
    name = "shape_hold"
    DIG = {"thumb": "Thumb", "index": "Index", "middle": "Middle"}

    def __init__(self, side, shape, key, entities, *, ap0=None, F_goal=6.0, fingers=("index", "middle"), k_ap=0.0012, k_q=0.06,
                 dq_max=0.45, F_min=0.8, tau_f=0.06, efforts=1.0, T_open=0.4, open_m=0.02, timeout_s=70.0, log_every=0.0):
        self.side, self.shape, self.key, self.entities = side, shape, key, tuple(entities)
        self.ap0, self.F_goal, self.fingers = ap0, F_goal, tuple(fingers)
        self.k_ap, self.k_q, self.dq_max, self.F_min, self.tau_f = k_ap, k_q, dq_max, F_min, tau_f
        self.efforts, self.T_open, self.open_m, self.timeout_s, self.log_every = efforts, T_open, open_m, timeout_s, log_every
        self.claims = (f"{side}_hand",)

    def start(self, ctx):
        self.sh = self.shape(ctx) if callable(self.shape) else self.shape
        st = ctx.blackboard.get(self.key + "_state")
        self.ap = float(st["ap"]) if st else float(self.sh.w if self.ap0 is None else self.ap0)
        self.dq = dict(st["dq"]) if st else {f: 0.0 for f in self.fingers}
        self.Ff = {d: 0.0 for d in ("thumb",) + self.fingers}
        self.t_ok, self.t_rel, self.tn = None, None, ctx.t
        self.t_expected_end = None

    def _forces(self, ctx):
        S = _SN[self.side]
        F = {d: 0.0 for d in self.Ff}
        for c in ctx.obs["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                if b in self.entities and a.startswith(S):
                    for d in F:
                        if a.startswith(S + self.DIG[d]):
                            F[d] += float(c["force"])
        return F

    def _write(self, ctx, ap, scale=1.0):
        from hoigenbench.skills.reach import grip_effort, write
        q = dict(self.sh.q(ap))
        for f in self.fingers:
            q[f"{self.side}_{f}_mcp_flex"] = q[f"{self.side}_{f}_mcp_flex"] + scale * self.dq[f]
        grip_effort(ctx, self.side, self.efforts, ("thumb",) + self.fingers, 0.3)
        write(ctx, q)

    def step(self, ctx):
        bb, k = ctx.blackboard, self.key
        if self.t_rel is None and bb.get(k + "_open"):
            self.t_rel, self.ap_rel = ctx.t, self.ap
        if self.t_rel is not None:
            u = min(1.0, (ctx.t - self.t_rel) / self.T_open)
            u = u * u * (3.0 - 2.0 * u)
            self._write(ctx, self.ap_rel + u * (self.sh.w + self.open_m - self.ap_rel), scale=1.0 - u)
            if u >= 1.0:
                bb[k + "_released"], bb[k + "_held"] = True, False
                return Status.DONE
            return Status.RUNNING
        F = self._forces(ctx)
        a = min(1.0, ctx.dt / self.tau_f)
        for d in F:
            self.Ff[d] += a * (F[d] - self.Ff[d])
        Fg = float(self.F_goal(ctx) if callable(self.F_goal) else self.F_goal)
        share = Fg / max(len(self.fingers), 1)
        self.ap = float(np.clip(self.ap - self.k_ap * (Fg - self.Ff["thumb"]) * ctx.dt, self.sh.w - self.sh.over_m, self.sh.w + 0.004))
        for f in self.fingers:
            self.dq[f] = float(np.clip(self.dq[f] + self.k_q * (share - self.Ff[f]) * ctx.dt, -self.dq_max, self.dq_max))
        good = self.Ff["thumb"] >= self.F_min and all(self.Ff[f] >= self.F_min for f in self.fingers)
        self.t_ok = (self.t_ok if self.t_ok is not None else ctx.t) if good else None
        bb[k + "_F"] = {d: round(v, 2) for d, v in self.Ff.items()}
        bb[k + "_bal"] = round(min(self.Ff[f] for f in self.fingers) / max(share, 1e-6), 2) if self.fingers else 1.0
        bb[k + "_held"] = self.t_ok is not None and ctx.t - self.t_ok >= 0.2
        bb[k + "_ap"] = self.ap
        bb[k + "_state"] = dict(ap=self.ap, dq=dict(self.dq))
        if self.log_every and ctx.t >= self.tn:
            self.tn = ctx.t + self.log_every
            print(f"CH shape_hold {k} t {ctx.t:6.2f} F {bb[k + '_F']} goal {Fg:.1f} ap_mm {1e3 * self.ap:.1f} dq {({f: round(v, 2) for f, v in self.dq.items()})} held {bb[k + '_held']}", flush=True)
        self._write(ctx, self.ap)
        return Status.RUNNING


class ArmKeep(Skill):
    """The holding ARM claimed and kept: the arm's joint command at start is re-written every tick (stiff=None: the
    default arm stiffness), until blackboard key + "_end" / "_released". It makes the hold own the arm for the whole
    two-hand phase, so no later step or idle-lane rule can move it. Measured (dev runs): with nothing else
    commanding the arm the traces are identical with and without it; the 10-26 mm wrapper drifts seen in other dev runs were
    CONTACT (the other hand's retreat path dragging the wrapper, the two hands touching), not a relaxing arm. Do not
    use stiff=1.0 here without checking (a dev run: the hand sank 50 mm; cause not isolated)."""
    name = "arm_keep"

    def __init__(self, side, key, *, stiff=None, timeout_s=70.0):
        self.side, self.key, self.stiff, self.timeout_s = side, key, stiff, timeout_s
        self.claims = (f"{side}_arm",)

    def start(self, ctx):
        from hoigenbench.skills.reach import commanded
        from . import finehand as FH
        self.q = dict(commanded(ctx, FH.arm_names(ctx.info, self.side)))
        self.t_expected_end = None

    def step(self, ctx):
        from hoigenbench.skills.reach import write
        bb = ctx.blackboard
        if bb.get(self.key + "_end") or bb.get(self.key + "_released"):
            return Status.DONE
        if self.stiff:
            ctx.cmd.stiff(f"{self.side}_arm", float(self.stiff))
        write(ctx, self.q)
        return Status.RUNNING


class LeafFollow(Skill):
    """The WORKING hand's side of the pair: a fingertip that follows a hinged leaf (a wrapper's front sheet, a flap)
    and pushes it open, instead of an open-loop arc that loses the edge. Each tick the tip-centre target is
    target_fn(ctx, lead) = the contact point behind the leaf's edge at its MEASURED pose, turned `lead` rad ahead about
    the hinge; the wrist moves by the measured tip error (tip_fn), at most v_max, attitude fixed. gate(ctx) False (the
    counter-hold's ok(key) flag) freezes the push. DONE when angle_fn(ctx) >= q_goal for hold_s; FAILED on timeout.
    Writes blackboard key + "_q" (rad), "_err_mm", "_frozen_s"."""
    name = "leaf_follow"

    def __init__(self, side, key, target_fn, angle_fn, tip_fn, q_goal, *, lead=0.07, v_max=0.04, gate=None, hold_s=0.3,
                 timeout_s=8.0, log_every=0.0):
        self.side, self.key, self.target_fn, self.angle_fn, self.tip_fn = side, key, target_fn, angle_fn, tip_fn
        self.q_goal, self.lead, self.v_max, self.gate, self.hold_s, self.timeout_s, self.log_every = q_goal, lead, v_max, gate, hold_s, timeout_s, log_every
        self.claims = (f"{side}_arm", f"{side}_hand")       # the hand too: an unclaimed hand relaxes and the tip leaves

    def start(self, ctx):
        from hoigenbench.skills.reach import ArmDriver, commanded
        from . import finehand as FH
        from . import padpinch as PD
        ArmDriver.of(ctx, self.side).claim(self)
        self.arm = PD._Arm(self.side)
        self.arm.start(ctx)
        self.hand_q = dict(commanded(ctx, FH.hand_names(ctx.info, self.side)))
        _, self.R0 = self.arm.cmd_pose(ctx)
        self.t0, self.t_ok, self.frozen, self.tn = ctx.t, None, 0.0, ctx.t
        self.t_expected_end = ctx.t + 3.0

    def step(self, ctx):
        bb, k = ctx.blackboard, self.key
        q = float(self.angle_fn(ctx))
        bb[k + "_q"] = q
        if q >= self.q_goal:
            self.t_ok = ctx.t if self.t_ok is None else self.t_ok
            if ctx.t - self.t_ok >= self.hold_s:
                return Status.DONE
        else:
            self.t_ok = None
        if ctx.t - self.t0 > self.timeout_s:
            return Status.FAILED
        from hoigenbench.skills.reach import write
        write(ctx, self.hand_q)
        ctx.cmd.stiff(f"{self.side}_hand", 1.5)
        pc, _ = self.arm.cmd_pose(ctx)
        if self.gate is not None and not self.gate(ctx):
            self.frozen += ctx.dt
            bb[k + "_frozen_s"] = self.frozen
            self.arm.go(ctx, pc, self.R0, correct=False)
            return Status.RUNNING
        e = np.asarray(self.target_fn(ctx, self.lead if q < self.q_goal else 0.0), float) - np.asarray(self.tip_fn(ctx), float)
        n = float(np.linalg.norm(e))
        bb[k + "_err_mm"] = 1e3 * n
        st = e * min(1.0, self.v_max * ctx.dt / max(n, 1e-9))
        self.arm.go(ctx, pc + st, self.R0, correct=False)
        if self.log_every and ctx.t >= self.tn:
            self.tn = ctx.t + self.log_every
            print(f"CH leaf_follow {k} t {ctx.t:6.2f} q_deg {math.degrees(q):5.1f} err_mm {1e3 * n:5.1f} frozen_s {self.frozen:.2f}", flush=True)
        return Status.RUNNING


def hold_steps(side, obj, grasp, key, *, pre_knots, F_goal=6.0, F_hold=None, after=None, when=None, lane=None,
               entities=None, watch_ref=None, slide_mm=3.0, rot_deg=5.0, T_pre=2.4, seat_kw=None, grip_kw=None, log_every=0.0):
    """Steps of an edge / pad counter-hold: <side>_ch_pre (JointPath through pre_knots(ctx): the wrist at
    grasp.wrist(pos, R, back=...) with the hand at grasp.q_open()), <side>_ch_seat (padpinch.PadSeat: closed-loop seat
    + per-side force loop, blackboard key + "_held"), <side>_ch_hold (PadHold: F_hold float or callable, e.g.
    load_feed(...), until key + "_open"), and ch_watch_<key> (HoldWatch, armed by the plan: blackboard key + "_arm")."""
    from . import finehand as FH
    from . import padpinch as PD
    lane = lane or side
    gk = dict(grip_kw or {})
    if entities is not None:
        gk["entities"] = tuple(entities)
    sk = dict(edge_mm=0.3, tries=2, tol=0.003)
    sk.update(seat_kw or {})
    n = side + "_ch_"
    return [Step(n + "pre", FH.JointPath(side, pre_knots, T=T_pre, hold_s=0.2, stiff={side + "_arm": 1.0}, name=n + "pre"), lane=lane, after=after, when=when),
            Step(n + "seat", PD.PadSeat(side, obj, grasp, key, F_goal=F_goal, grip_kw=gk, **sk), lane=lane, after=n + "pre"),
            Step(n + "hold", PD.PadHold(side, obj, grasp, key, F_goal=(F_goal if F_hold is None else F_hold), timeout_s=70.0, **gk), lane=lane, after=n + "seat"),
            Step("ch_watch_" + key, HoldWatch(key, obj, ref=watch_ref, slide_mm=slide_mm, rot_deg=rot_deg, arm=False, log_every=log_every), lane="ch_watch_" + key)]
