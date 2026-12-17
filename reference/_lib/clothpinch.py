"""clothpinch: a reactive thumb-index pinch on CLOTH (flex) that presses, gathers a fold, squeezes and holds it by
contact force, with slip read from the cloth vertices near the pads (2026-12-02). Opt-in.
STATUS: bench-validated on a flat towel only (right hand, 3 of 4 starts); bar / heap cases and the left hand NOT passing.

Why: a fixed pinch SHAPE closing on cloth lifts the thumb off it (measured: thumb 0.66 ->
0.01 N); force alone reads 0 N in every failure (measured on dry_pot_towel). Here each pad (thumb, index) is driven
in WORLD space through its own digit Jacobian (private model at the MEASURED posture; the targets are integrated, so
target - posture sets the pad force through the low finger gains), on its own measured contact force:

  press   : each pad moves along -n (into the surface) until its cloth force reaches F_press (regulated, not a stop)
  gather  : (mode "gather") both pads slide toward each other in the surface plane, the normal force still regulated
            (a fold rises between them); mode "straddle" (pads on both sides of a free layer / edge / corner) skips it
  squeeze : each pad pushes toward the other along the pad-pad line to F_hold (both > F_touch needed)
  hold    : F_goal starts at F_hold, rises by F_step on slip (vertex drift > slip_up), never above F_max; any pad over
            F_ceil backs off; sets blackboard[key + "_held"] after both pads >= F_held for held_s
  open    : on blackboard[key + "_open"] the pads go back toward their open posture (T_open), key + "_released"

Slip (`SlipWatch`): at the hold start, the cloth vertices within r_slip of the pad midpoint are recorded in the WRIST
frame; slip = median drift of those vertices in that frame (m). blackboard[key + "_slip"], key + "_F" = (thumb, index).
Reads only info / obs / ctx.kin (no simulator state, no hooks). Lane: <side>_hand (the arm is someone else's).

    from _lib import clothpinch as CP
    plan = CP.plan_pinch(ctx, "R", p, n, u, w0=0.05)         # plan time: hand posture + wrist pose + IK knots
    steps = CP.pinch_lift_steps("R", "towel", plan, lift=0.15, hold_s=3.0)   # reach -> pinch -> lift -> hold
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import commanded, write

from _lib import finehand as FH

SIDE_NAME = {"L": "Left", "R": "Right"}
PAD_BODY = {"thumb": "HandThumb3_pad", "index": "HandIndex4_pad", "middle": "HandMiddle4_pad"}
DIGIT_JOINTS = {"thumb": ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex"),
                "index": ("index_mcp_abd", "index_mcp_flex", "index_curl"),
                "middle": ("middle_mcp_abd", "middle_mcp_flex", "middle_curl")}
LINK_PREFIX = {"thumb": "Thumb", "index": "Index", "middle": "Middle"}


def unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v * 0.0


def cloth_verts(ctx, cloth):
    """(N, 3) cloth vertex positions from obs (extra/<cloth>_verts, else obs particles)."""
    ex = ctx.obs.get("extra") or {}
    v = ex.get(f"{cloth}_verts")
    if v is None:
        v = ctx.obs["particles"]
    return np.asarray(v, float).reshape(-1, 3)


def digit_force(ctx, side, digit, cloth):
    """(N, n_contacts) summed contact force of one digit's links on the cloth this tick (obs contacts, >= 0.05 N)."""
    pre = SIDE_NAME[side] + "Hand" + LINK_PREFIX[digit]
    objs = (cloth,) if isinstance(cloth, str) else tuple(cloth)
    tot, n = 0.0, 0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(pre) and b in objs:
                tot += float(c["force"])
                n += 1
    return tot, n


def other_force(ctx, side, cloth, digits=("middle", "ring", "little"), palm=True):
    """Summed force of the hand's OTHER links on the cloth (a pinch should not lean on them)."""
    S = SIDE_NAME[side] + "Hand"
    names = {"middle": "Middle", "ring": "Ring", "little": "Pinky"}
    pre = tuple(S + names[d] for d in digits)
    tot = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b == cloth and (a.startswith(pre) or (palm and a in (S, S + "_pad_thenar", S + "_pad_hypothenar"))):
                tot += float(c["force"])
    return tot


class DigitJac:
    """Pad position and the 3 x n Jacobian of one digit's pad w.r.t. its actuator targets (private model)."""

    def __init__(self, ctx, side, digit):
        k = ctx.kin
        self.names = [f"{side}_{j}" for j in DIGIT_JOINTS[digit]]
        self.body = k.m.body(SIDE_NAME[side] + PAD_BODY[digit]).id
        q2d = {int(k.m.jnt_qposadr[j]): int(k.m.jnt_dofadr[j]) for j in range(k.m.njnt)}
        self.cols = []                       # per actuator: [(dof, weight), ...]
        for n in self.names:
            i = k.index[n]
            if k.qadr[i] >= 0:
                self.cols.append([(int(k.dadr[i]), 1.0)])
            else:                            # curl tendon: pip = v / (1 + c f), dip = f pip (kin.set_commanded's split)
                qa, qb, c = k.curl[n]
                f = 2.0 / 3.0
                s = 1.0 / (1.0 + c * f)
                self.cols.append([(q2d[qa], s), (q2d[qb], f * s)])

    def eval(self, ctx):
        k = ctx.kin
        p = k.d.xpos[self.body].copy()
        k.mj.mj_jac(k.m, k.d, k.jacp, k.jacr, p, self.body)
        J = np.zeros((3, len(self.names)))
        for i, col in enumerate(self.cols):
            for dof, w in col:
                J[:, i] += w * k.jacp[:, dof]
        return p, J


def dls(J, dx, lam=2e-5, w=None, dq_null=None):
    """Damped least squares dq for a pad displacement dx (joint weights w: larger = moves less); dq_null is projected
    into the null space (the thumb's 5 joints have 2 spare: keep them off their stops)."""
    W = np.diag(1.0 / np.asarray(w, float)) if w is not None else np.eye(J.shape[1])
    JW = J @ W
    Jp = W @ JW.T @ np.linalg.inv(JW @ JW.T + lam * np.eye(3))
    dq = Jp @ dx
    if dq_null is not None:
        dq = dq + (np.eye(J.shape[1]) - Jp @ J) @ np.asarray(dq_null, float)
    return dq


def fold_height(V, pa, pb, n, r=0.008):
    """Height (m, along n) of the cloth between two pads above the cloth just outside them: max over the vertices
    within r of the pad-pad segment (strictly between the pads), minus the median of the vertices 1-3 cm beyond each pad."""
    pa, pb, n = np.asarray(pa, float), np.asarray(pb, float), unit(n)
    ab = pb - pa
    ab = ab - n * float(ab @ n)
    L = float(np.linalg.norm(ab))
    if L < 1e-6:
        return 0.0
    e = ab / L
    X = V - pa
    s = X @ e
    lat = X - np.outer(s, e) - np.outer(X @ n, n)
    near = np.linalg.norm(lat, axis=1) < r
    h = V @ n
    mid = near & (s > 0.15 * L) & (s < 0.85 * L)
    base = near & (((s < -0.01) & (s > -0.03)) | ((s > L + 0.01) & (s < L + 0.03)))
    if not mid.any() or not base.any():
        return 0.0
    return float(h[mid].max() - np.median(h[base]))


class SlipWatch:
    """Vertices near the pad midpoint, recorded RELATIVE TO THE PAD MIDPOINT (wrist-frame axes) at start(); drift() =
    their median motion relative to the pads (m): cloth sliding out of the pinch, not the pads creeping in the hand."""

    def __init__(self, r=0.02, n_min=4):
        self.r, self.n_min, self.idx, self.rel0 = r, n_min, None, None

    def start(self, V, mid, W):
        d = np.linalg.norm(V - mid, axis=1)
        idx = np.where(d <= self.r)[0]
        if len(idx) < self.n_min:
            idx = np.argsort(d)[: self.n_min]
        self.idx = idx
        self.rel0 = (V[idx] - mid) @ W.R

    def drift(self, V, mid, W):
        if self.idx is None:
            return 0.0
        rel = (V[self.idx] - mid) @ W.R
        return float(np.median(np.linalg.norm(rel - self.rel0, axis=1)))


class ClothPinch(Skill):
    """Reactive cloth pinch (lane <side>_hand): press -> (gather) -> squeeze -> hold -> open. See the module doc.
    n: the surface normal (world, from the cloth toward the hand) or a callable ctx -> n; q_open: the open posture
    (dict, the reach's hand targets); digits: (thumb, finger), finger "index" (default) or "middle"."""
    name = "cloth_pinch"

    def __init__(self, side, cloth, key, n, q_open, *, mode="gather", finger="index", F_press=0.6, F_touch=0.15,
                 F_hold=4.0, F_held=1.2, F_step=1.0, F_max=10.0, F_ceil=12.0, v_press=0.04, v_gather=0.03,
                 d_squeeze=0.024, T_gather=2.5, k_n=0.02, k_s=0.012, v_max=0.08, slip_up=0.003, r_slip=0.02,
                 held_s=0.2, T_open=0.5, effort=0.7, e_rest=0.3, lead_max=0.9, tau_cm=0.3, k_mid=0.5, press_lost=True, timeout_s=60.0, verbose=0.0,
                 d_travel=0.015, h_fold=0.010, d_min=0.012, share_th=0.5, w_thumb=None):
        self.side, self.cloth, self.key, self.n0, self.q_open = side, cloth, key, n, dict(q_open)
        self.mode, self.digits = mode, ("thumb", finger)
        self.F_press, self.F_touch, self.F_hold, self.F_held = F_press, F_touch, F_hold, F_held
        self.F_step, self.F_max, self.F_ceil = F_step, F_max, F_ceil
        self.v_press, self.v_gather, self.d_squeeze, self.T_gather = v_press, v_gather, d_squeeze, T_gather
        self.k_n, self.k_s, self.v_max, self.slip_up, self.held_s = k_n, k_s, v_max, slip_up, held_s
        self.T_open, self.effort, self.e_rest, self.lead_max, self.tau_cm = T_open, effort, e_rest, lead_max, tau_cm
        self.watch = SlipWatch(r_slip)
        self.k_mid, self.press_lost = k_mid, press_lost
        self.d_travel, self.h_fold, self.d_min = d_travel, h_fold, d_min   # gather end (pad travel + fold height)
        # share of the gather closing done by the thumb (the rest by the finger; hang_hand_towel: a thumb that does half of it
        # runs its MCP / IP into hyperextension and wanders off the cloth); thumb DLS weights by joint-name substring
        # (larger = moves less; default {"cmc": 2} as before)
        self.share_th, self.w_thumb = share_th, dict(w_thumb or {"cmc": 2.0})
        self.claims = (f"{side}_hand",)
        self.timeout_s = timeout_s
        self.verbose = verbose
        self.log = []                         # (t, phase, F_thumb, F_finger, d_pads, slip, F_goal)

    # -- helpers ---------------------------------------------------------------------------------------------------
    def _n(self, ctx):
        n = self.n0(ctx) if callable(self.n0) else self.n0
        return unit(n)

    def _efforts(self, ctx):
        S = self.side
        for f in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{S}_{f}", self.effort if f in self.digits else self.e_rest)

    def start(self, ctx):
        self.jac = {d: DigitJac(ctx, self.side, d) for d in self.digits}
        names = [n for d in self.digits for n in self.jac[d].names]
        self.q = commanded(ctx, names)
        self.phase, self.t0, self.t_phase = ("press" if self.mode == "gather" else "squeeze"), ctx.t, ctx.t
        self.F_goal, self.t_held, self.slip, self.slip_ref, self.next_log = self.F_hold, None, 0.0, 0.0, 0.0
        self.peak = {d: 0.0 for d in self.digits}
        self.mid0 = None
        self.t_expected_end = ctx.t + 2.0
        ctx.blackboard[self.key + "_held"] = False
        ctx.mark(skill=self.name, event="start", mode=self.mode)

    def _set_phase(self, ctx, ph, **kw):
        self.phase, self.t_phase = ph, ctx.t
        ctx.mark(skill=self.name, event=ph, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in kw.items()})

    def step(self, ctx):
        bb, dt = ctx.blackboard, ctx.dt
        self._efforts(ctx)
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        th, fi = self.digits
        F = {d: digit_force(ctx, self.side, d, self.cloth)[0] for d in self.digits}
        for d in self.digits:
            self.peak[d] = max(self.peak[d], F[d])
        P, J = {}, {}
        for d in self.digits:
            P[d], J[d] = self.jac[d].eval(ctx)
        W = k.wrist(self.side)
        mid = 0.5 * (P[th] + P[fi])
        dpad = float(np.linalg.norm(P[th] - P[fi]))
        n = self._n(ctx)
        V = cloth_verts(ctx, self.cloth)
        if self.phase in ("hold",):
            self.slip = self.watch.drift(V, mid, W)
        fold = fold_height(V, P[th], P[fi], n) if self.phase in ("press", "gather", "squeeze") else 0.0
        bb[self.key + "_fold"] = fold
        bb[self.key + "_F"] = (F[th], F[fi])
        bb[self.key + "_slip"] = self.slip

        if self.phase != "open" and bb.get(self.key + "_open"):
            self._set_phase(ctx, "open", F_th=F[th], F_fi=F[fi])
            self.q_rel0 = dict(self.q)
        # per-pad world displacement this tick
        dx = {d: np.zeros(3) for d in self.digits}
        if self.phase == "press":
            for d in self.digits:
                e = self.F_press - F[d]
                v = self.v_press if F[d] < self.F_touch else float(np.clip(self.k_n * e / dt, -self.v_press, self.v_press))
                dx[d] = -n * v * dt
            if min(F.values()) >= self.F_touch and ctx.t - self.t_phase > 0.15:
                self.P_g0 = {d: P[d].copy() for d in self.digits}
                self._set_phase(ctx, "gather" if self.mode == "gather" else "squeeze", F_th=F[th], F_fi=F[fi], d=dpad)
            elif ctx.t - self.t_phase > 3.0:
                self.P_g0 = {d: P[d].copy() for d in self.digits}
                self._set_phase(ctx, "gather" if self.mode == "gather" else "squeeze", F_th=F[th], F_fi=F[fi], d=dpad,
                                note="press timeout")
        elif self.phase == "gather":
            for d, o in ((th, fi), (fi, th)):
                t = P[o] - P[d]
                t = unit(t - n * float(t @ n))
                e = self.F_press - F[d]
                vn = float(np.clip(self.k_n * e / dt, -self.v_press, self.v_press))
                sh = self.share_th if d == th else 1.0 - self.share_th
                dx[d] = (t * self.v_gather * 2.0 * sh - n * vn) * dt
            # end on pad travel (each pad >= d_travel in the surface plane) AND (a fold >= h_fold between the pads
            # OR d_squeeze reached); hard stop at d_min / T_gather (a dev run: ending on d_squeeze alone left ~5 mm of travel)
            trav = min(float(np.linalg.norm((P[d] - self.P_g0[d]) - n * float((P[d] - self.P_g0[d]) @ n))) for d in self.digits)
            ok = trav >= self.d_travel and (dpad <= self.d_squeeze or (self.h_fold is not None and fold >= self.h_fold))
            if ok or dpad <= self.d_min or ctx.t - self.t_phase > self.T_gather:
                self._set_phase(ctx, "squeeze", F_th=F[th], F_fi=F[fi], d=dpad, trav=trav, fold=fold,
                                why=("ok" if ok else "d_min" if dpad <= self.d_min else "timeout"))
        elif self.phase in ("squeeze", "hold"):
            if self.phase == "hold":
                if self.slip - self.slip_ref > self.slip_up and self.F_goal < self.F_max:
                    self.F_goal = min(self.F_max, self.F_goal + self.F_step)
                    self.slip_ref = self.slip
                    ctx.mark(skill=self.name, event="slip_up", slip=round(self.slip, 4), F_goal=self.F_goal)
            for d, o in ((th, fi), (fi, th)):
                a = unit(P[o] - P[d])
                e = self.F_goal - F[d]
                v = float(np.clip(self.k_s * e / dt, -self.v_max, self.v_max))
                v *= 2.0 * (self.share_th if d == th else 1.0 - self.share_th)   # the finger closes, the thumb anchors
                if F[d] > self.F_ceil:
                    v = -self.v_max
                if self.phase == "squeeze" and F[d] > self.F_touch and F[o] <= self.F_touch:
                    v = 0.0                        # one pad touching: it waits, the other closes (no push of a free layer)
                dx[d] = a * v * dt
                if self.press_lost and self.mode == "gather" and self.phase == "squeeze" and F[d] <= self.F_touch:
                    dx[d] = dx[d] - n * self.v_press * dt   # a pad that lost the cloth presses again (UNTESTED)
            if self.mid0 is None or (self.phase == "squeeze" and self.share_th != 0.5):
                self.mid0 = W.R.T @ (mid - W.p)    # with an uneven share the midpoint moves in the squeeze: fixed from the hold on
            err = mid - (W.p + W.R @ self.mid0)    # the pinch creeping in the hand: both pads move back together
            for d in self.digits:
                dx[d] = dx[d] - err * min(1.0, dt / self.tau_cm)
            both = min(F.values()) >= self.F_held
            if self.phase == "squeeze":
                if both:
                    self.t_held = self.t_held if self.t_held is not None else ctx.t
                    if ctx.t - self.t_held >= self.held_s:
                        self.watch.start(V, mid, W)
                        bb[self.key + "_held"] = True
                        self._set_phase(ctx, "hold", F_th=F[th], F_fi=F[fi], d=dpad, nv=len(self.watch.idx))
                else:
                    self.t_held = None
                if ctx.t - self.t_phase > 4.0 and self.phase == "squeeze":
                    bb[self.key + "_failed"] = True
        elif self.phase == "open":
            u = min(1.0, (ctx.t - self.t_phase) / self.T_open)
            for nme in self.q:
                if nme in self.q_open:
                    self.q[nme] = self.q_rel0[nme] + u * (self.q_open[nme] - self.q_rel0[nme])
            write(ctx, self.q)
            if u >= 1.0:
                bb[self.key + "_released"] = True
                return Status.DONE
            return Status.RUNNING
        # map the pad displacements to digit targets; keep target - posture bounded (anti-windup)
        for d in self.digits:
            nm = self.jac[d].names
            w = [next((v for k_, v in self.w_thumb.items() if k_ in x), 1.0) for x in nm] if d == "thumb" else None
            dq = dls(J[d], dx[d], w=w, dq_null=self._mid_pull(ctx, nm) if d == "thumb" else None)
            for x, v in zip(nm, dq):
                self.q[x] += float(v)
        self._clamp_lead(ctx)
        write(ctx, self.q)
        if self.verbose and ctx.t >= self.next_log:
            self.next_log = ctx.t + self.verbose
            row = (round(ctx.t, 2), self.phase, round(F[th], 2), round(F[fi], 2), round(dpad * 1e3, 1),
                   round(self.slip * 1e3, 1), round(self.F_goal, 1), round(other_force(ctx, self.side, self.cloth), 2), round(fold * 1e3, 1))
            self.log.append(row)
            print("CP", row, flush=True)
        return Status.RUNNING

    def _mid_pull(self, ctx, names):
        """Per-tick null-space pull of the thumb's joints toward the middle of their ranges (rate k_mid / s)."""
        k = ctx.kin
        rng = ctx.info["actuator_ranges"]
        out = []
        for x in names:
            i = k.index[x]
            lo, hi = float(rng[i][0]), float(rng[i][1])
            qm = float(k.d.qpos[k.qadr[i]]) if k.qadr[i] >= 0 else self.q[x]
            out.append(self.k_mid * ctx.dt * (0.5 * (lo + hi) - qm))
        return out

    def _clamp_lead(self, ctx):
        """Targets at most lead_max rad past the measured joint (curl: its tendon-split value) and inside ranges."""
        k = ctx.kin
        rng = ctx.info["actuator_ranges"]
        for x in self.q:
            i = k.index[x]
            if k.qadr[i] >= 0:
                qm = float(k.d.qpos[k.qadr[i]])
            else:
                qa, qb, c = k.curl[x]
                qm = float(k.d.qpos[qa]) + c * float(k.d.qpos[qb])
            lo, hi = rng[i]
            self.q[x] = float(np.clip(self.q[x], max(lo, qm - self.lead_max), min(hi, qm + self.lead_max)))

    def stop(self, ctx):
        ctx.mark(skill=self.name, event="stop", peak_th=round(self.peak[self.digits[0]], 2),
                 peak_fi=round(self.peak[self.digits[1]], 2))


# -- plan time --------------------------------------------------------------------------------------------------------
def open_shape(ctx, side, w0, fingers=1, in_range="natural"):
    """Open pinch posture (pickplace.PinchShape at aperture w0, `fingers` long fingers opposing): (q, centre, u, a)
    in the wrist frame (u thumb -> fingers, a approach). in_range "natural" (default; was the legacy bounds,
    which park the thumb on its CMC abduction stop and open the pads ~3.4 cm at w0 5 cm)."""
    from _lib import pickplace as PP
    shp = PP.PinchShape.of(ctx, side, in_range=in_range)
    print("CP open shape", in_range, "w0 %.3f real %.3f (thumb - mean finger pad)" % (w0, float(np.interp(w0, shp.GRID[:len(shp.w_real)], shp.w_real))), flush=True)
    q = shp.q(w0, fingers=fingers)
    c, u, a = shp.frame(w0)
    return q, np.asarray(c, float), unit(u), unit(a)


def plan_pinch(ctx, side, p, n, u, *, w0=0.05, a=None, h=0.012, pre=0.06, fingers=1, trunk=False, ko=None,
               via=(0.0, -0.12, 0.06), slide=None, verbose=True, in_range="natural"):
    """Plan-time: the open pinch over cloth point p (world), pads along u (thumb -> finger, in the surface plane),
    approaching along a (default -n), the pad midpoint h above p; IK knots via (wrist offset from pre: the hands start
    under the table, so the path first clears its near edge; None = no via), pre (pre m back along -a) and grasp.
    Returns dict(q_open, P_grasp, P_pre, knots=[(q_via,) q_pre, q_grasp], err_mm)."""
    p, n, u = np.asarray(p, float), unit(n), unit(u)
    a_w = unit(a) if a is not None else -n
    q_open, c_loc, u_loc, a_loc = open_shape(ctx, side, w0, fingers, in_range)
    R = FH.frame(u_loc, u, a_loc, a_w)
    c_w = p + n * h
    P_g = Pose(c_w - R @ c_loc, R)
    P_pre = Pose(P_g.p - (unit(slide) if slide is not None else a_w) * pre, R)   # slide: sideways onto an edge
    ko = ko if ko is not None else FH.keep_outs(ctx, side)
    s0 = FH.solve(ctx, side, P_g, q_open, ko, restarts=True, trunk=trunk)
    seed = FH.arm_q(s0, side, q_open)
    poses = [P_g, P_pre] + ([Pose(P_pre.p + np.asarray(via, float), R)] if via is not None else [])
    sols = FH.chain(ctx, side, poses, [q_open] * len(poses), ko, seed=seed, iters=120, trunk=trunk)[::-1]
    err = [float(so.pos_err_true_m) * 1e3 for _, so in sols]
    if verbose:
        print("CP plan (via) pre grasp err mm", [round(e, 1) for e in err], "wrist", np.round(P_g.p, 3).tolist(), flush=True)
    return {"q_open": q_open, "P_grasp": P_g, "P_pre": P_pre, "knots": [q for q, _ in sols], "err_mm": err,
            "sols": sols, "n": n, "u": u, "a": a_w, "p": p}


def lift_knots(ctx, side, plan, offsets, ko=None, trunk=False, w_rot=0.3):
    """IK knots (arm entries only) for wrist offsets (world, m) from the grasp pose, warm-started from the grasp."""
    from _lib import edgepinch as EP
    ko = ko if ko is not None else FH.keep_outs(ctx, side, table=False)
    P_g = plan["P_grasp"]
    poses = [Pose(P_g.p + np.asarray(o, float), P_g.R) for o in offsets]
    sols = FH.chain(ctx, side, poses, [plan["q_open"]] * len(poses), ko, seed=plan["knots"][-1], iters=150,
                    trunk=trunk, w_rot=w_rot)
    return [EP.arm_only(ctx, side, q, trunk) for q, _ in sols], sols


def pinch_lift_steps(side, cloth, plan_fn, *, key="cp", lift=((0.0, 0.0, 0.05), (0.0, -0.02, 0.15)), T_reach=1.8,
                     T_lift=1.6, hold_s=3.0, pinch_kw=None, after=None, trunk=False):
    """Steps: reach (one blended joint path pre -> grasp, hand open) -> ClothPinch -> lift (arm only, after held) ->
    a hold of hold_s (the pinch keeps regulating). plan_fn(ctx) -> plan_pinch dict (called at build time by the plan;
    pass the dict itself if already planned)."""
    from hoigenbench.skills.executor import Step
    st = {}

    def plan(ctx):
        if "p" not in st:
            st["p"] = plan_fn(ctx) if callable(plan_fn) else plan_fn
            st["lift"], _ = lift_knots(ctx, side, st["p"], lift, trunk=trunk)
        return st["p"]

    class _Pinch(ClothPinch):
        def start(self, ctx):
            pl = plan(ctx)
            self.n0, self.q_open = pl["n"], dict(pl["q_open"])
            return ClothPinch.start(self, ctx)

    kw = dict(pinch_kw or {})
    reach = FH.JointPath(side, lambda c: plan(c)["knots"], T_reach, name=f"{key}_reach")
    pinch = _Pinch(side, cloth, key, (0, 0, 1), {}, **kw)
    lift_s = FH.JointPath(side, lambda c: (plan(c), st["lift"])[1], T_lift, name=f"{key}_lift", hold_s=hold_s, claims=(f"{side}_arm",) + (("trunk",) if trunk else ()))
    return [Step(f"{key}_reach", reach, lane=side, after=after),
            Step(f"{key}_pinch", pinch, lane=f"{side}_hand", after=f"{key}_reach"),
            Step(f"{key}_lift", lift_s, lane=side, after=f"{key}_reach",
                 when=lambda c: bool(c.blackboard.get(key + "_held")))], pinch
