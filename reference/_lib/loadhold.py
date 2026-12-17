"""loadhold: LOAD-AWARE hold = a plan-time hold chooser + a run-time force-distributing hold (2026-12-03).
Opt-in; nothing imports it.

Why: five measured failures (cereal_milk cap, replace_tp_roll spindle, toolgrip spoon, unwrap_bandage wrapper, soda_pour can)
chose a two-pad pinch with the load's moment ABOUT the pinch axis, so only the pads' torsional friction (0.005-0.01 m x N)
resisted it. This module scores a hold by statics BEFORE the reach is planned.

Plan time
  * Contact(p, n, mu, mu_t, f_max, name): a soft-finger point contact on the object; p = point, n = unit normal INTO the
    object (the direction the digit pushes). All vectors of one problem in ONE frame (world at the grasp is the usual one).
  * load(F, at) -> wrench (F, tau) of a force F applied at `at`; gravity(mass, com) likewise.
  * capacity(contacts, wrenches, origin): LP. margin = the largest s such that the contacts can balance s x each wrench
    with every normal force <= f_max, inside linearised friction cones with torsion (|f_t| / mu + |tau_n| / mu_t <= f_n: the
    conservative L1 form of the soft-finger limit surface). Also the least-squeeze forces at s = 1 (the run-time targets).
    STATICS ONLY: a hold with margin can still give way by finger compliance (position actuators).
  * pinch_cands(ctx, side, c, faces, axis, ...): two-pad and three-jaw (thumb between index and middle, row along `axis`)
    candidates on opposed faces, thumb on either face, with their contacts, wrist poses and hand shapes.
  * choose(ctx, side, cands, wrenches, ...): margin first (>= need), then reach + posture by
    posture.natural_solve(backend="armplan") = armplan.plan_path(goals_only=True, posture="adl"), ranked by posture cost;
    prints the table; returns the best feasible Hold (or the best infeasible one with ok False).
Run time
  * LoadHold(side, obj, hold | key=...): per-digit force targets from the LP (x safety, floor .. ceiling), one common
    depth on the summed force + a per-digit depth on each digit's own error (measured contact forces), slip from the
    object's pose in the wrist frame (rate and total), a squeeze boost on slip (decays), contact-loss follow, and a
    re-seat flag (blackboard[key]["reseat"]) when the drift passes `reseat` (mm, deg): the plan must then set the
    object down / hand it over and grasp again (reseat is a FLAG + re-reference, not an in-air regrasp).
  * pick_steps(...): reach (armplan, posture="adl") -> close -> LoadHold -> lift; bench use.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose

# DERATED friction for the score (not the compiled values: skin on a prop compiles to mu 1.0-1.2, torsion 0.005-0.01 m).
# With the compiled values the LP passes holds that were MEASURED to fail (a spindle side pinch: margin 1.8; a
# cap: 2.5): soft contacts creep under torsion and the fingers are compliant along the pad
# tangents. So tangential friction counts half and torsion a fifth; a hold should carry its load by NORMAL forces.
MU, MU_T = 0.5, 0.002


# ---------------------------------------------------------------- statics
@dataclass
class Contact:
    p: np.ndarray
    n: np.ndarray
    mu: float = MU
    mu_t: float = MU_T
    f_max: float = 10.0
    name: str = ""
    digit: str | None = None     # which digit makes it (None: a support / the other hand / a push)


def load(F, at, origin=(0, 0, 0)):
    F = np.asarray(F, float)
    return F, np.cross(np.asarray(at, float) - np.asarray(origin, float), F)


def gravity(mass, com, origin=(0, 0, 0), g=9.81):
    return load((0.0, 0.0, -mass * g), com, origin)


def _tangents(n):
    n = n / np.linalg.norm(n)
    a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    return n, a, np.cross(n, a)


def capacity(contacts, wrenches, origin=(0, 0, 0), k=8, scale_m=0.05):
    """-> dict(margin, worst (index of the limiting wrench), forces {contact name: normal N at s = 1} or None,
    per (margin per wrench)). Moments are scaled by 1 / scale_m for conditioning only."""
    from scipy.optimize import linprog
    o = np.asarray(origin, float)
    nc = len(contacts)
    nv = 4 * nc                                     # per contact: fn, ft1, ft2, tz
    A = np.zeros((6, nv))
    ub_rows, ub = [], []
    for i, c in enumerate(contacts):
        n, t1, t2 = _tangents(np.asarray(c.n, float))
        r = np.asarray(c.p, float) - o
        for j, d in enumerate((n, t1, t2)):
            A[:3, 4 * i + j] = d
            A[3:, 4 * i + j] = np.cross(r, d) / scale_m
        A[3:, 4 * i + 3] = n / scale_m
        for a in range(k):
            th = 2 * math.pi * a / k
            for sg in (1.0, -1.0):
                row = np.zeros(nv)
                row[4 * i] = -1.0
                row[4 * i + 1], row[4 * i + 2] = math.cos(th) / c.mu, math.sin(th) / c.mu
                row[4 * i + 3] = sg / max(c.mu_t, 1e-9)
                ub_rows.append(row); ub.append(0.0)
        row = np.zeros(nv); row[4 * i] = 1.0
        ub_rows.append(row); ub.append(c.f_max)
    G, h = np.array(ub_rows), np.array(ub)
    bounds = [(0, None) if j % 4 == 0 else (None, None) for j in range(nv)]
    per, forces_all = [], []
    for F, tau in wrenches:
        w = np.concatenate([np.asarray(F, float), np.asarray(tau, float) / scale_m])
        # maximise s: A x + s w = 0
        c1 = np.zeros(nv + 1); c1[-1] = -1.0
        r1 = linprog(c1, A_ub=np.hstack([G, np.zeros((len(h), 1))]), b_ub=h, A_eq=np.hstack([A, w[:, None]]), b_eq=np.zeros(6),
                     bounds=bounds + [(0, 1e3)], method="highs")
        s = float(r1.x[-1]) if r1.status == 0 else 0.0
        per.append(s)
        fz = None
        if s >= 1.0:                                 # least squeeze at s = 1: minimise the largest normal force
            Gt = np.hstack([G, np.zeros((len(h), 1))])
            rows = [Gt]
            for i in range(nc):
                row = np.zeros(nv + 1); row[4 * i] = 1.0; row[-1] = -1.0
                rows.append(row[None])
            r2 = linprog(np.r_[1e-3 * (np.arange(nv) % 4 == 0), 1.0], A_ub=np.vstack(rows), b_ub=np.r_[h, np.zeros(nc)],
                         A_eq=np.hstack([A, np.zeros((6, 1))]), b_eq=-w, bounds=bounds + [(0, None)], method="highs")
            if r2.status == 0:
                fz = r2.x[0:nv:4]
        forces_all.append(fz)
    worst = int(np.argmin(per))
    forces = None
    if all(f is not None for f in forces_all):
        fm = np.max(np.array(forces_all), axis=0)
        forces = {(c.name or f"c{i}"): float(fm[i]) for i, c in enumerate(contacts)}
    return {"margin": float(min(per)), "worst": worst, "forces": forces, "per": [round(x, 2) for x in per]}


# ---------------------------------------------------------------- candidates
@dataclass
class Hold:
    key: str
    contacts: list
    digits: tuple
    Pg: Pose | None = None
    Pp: Pose | None = None
    hq_open: dict | None = None
    hq_close: dict | None = None
    grasp: dict | None = None
    margin: float = 0.0
    forces: dict | None = None
    per: list | None = None
    q: dict | None = None
    cost: float | None = None
    err_mm: float | None = None
    flags: list = field(default_factory=list)
    ok: bool = False
    why: str = ""


def pinch_cands(ctx, side, c, faces, axis, *, fingers=(1, 2), rows=(0.0,), toward=None, pre=0.07, over=0.010, margin=0.03,
                f_max=10.0, mu=MU, mu_t=MU_T, extra=(), tip=True, tag="", row_half=None):
    """Candidates on opposed faces. c: grip centre (world); faces: [(u, w)] = face normal direction (world) and face
    separation m; axis: the direction the finger row lies along for a three-jaw (world; projected off u). For each face
    and thumb side: fingers 1 (thumb + index, two pads) and 2 (thumb between index and middle). `toward` (world, or a
    list of directions to try) = where the hand comes from -> to c. `extra`: Contacts added to every candidate
    (a support, the other hand, a back-face push). row_half (m): how far from the face centre the face still exists
    along the row (a round cap: ~0.6 x radius); a middle pad beyond it is not counted as a contact (bench: on a 38 mm
    cap the middle pad never touched, 0 N in 3 of 3). The faces are taken as FLAT; pad points come from the hand's FK."""
    from . import pickplace as PP
    shape = PP.PinchShape.of(ctx, side, tip=tip)
    c = np.asarray(c, float)
    both = isinstance(toward, str) and toward == "both"          # both hand sides of the row (reach decides)
    tows = [None] if toward is None else ([1.0, -1.0] if both else ([toward] if np.ndim(toward) == 1 else list(toward)))
    ax0 = np.asarray(axis, float)
    out = []
    for fi, (u0, w) in enumerate(faces):
        u0 = np.asarray(u0, float) / np.linalg.norm(u0)
        if abs(float(u0 @ ax0)) > 0.95 * float(np.linalg.norm(ax0)):
            continue                                 # the row cannot lie along the face normal
        for sg in (1.0, -1.0):
            u = sg * u0                              # thumb -> fingers
            for nf in fingers:
                for row in rows:
                    for ti, tw in enumerate(tows):
                        if both:
                            tw = tw * np.cross(u, ax0 - (ax0 @ u) * u)
                        g = PP.handle_pinch(ctx, side, c, u, axis, w, fingers=max(nf, 2), tip=tip, shape=shape, toward=tw, row_deg=row)
                        a = np.asarray(g["a"], float)
                        if tw is not None and float(a @ np.asarray(tw, float)) < 0.3:
                            continue
                        # pad points from the hand's own FK at the closed aperture (measured on the bench: the thumb
                        # opposes the INDEX pad, the middle pad sits one pitch further along the row; it is not a
                        # symmetric chuck), in the world via the closed wrist pose
                        x_ = shape.x(w)
                        lv = getattr(shape, "_dm", None)
                        fk = shape._fk(x_, **({"dm": float(np.interp(x_[5] + x_[6], *lv))} if lv is not None else {}))
                        I_, M_ = (np.asarray(v, float).copy() for v in shape._im)
                        T_ = np.asarray(fk[0], float).copy()
                        shape.ctx.kin.sync(shape.q0)
                        Pc = PP._wrist_pose(shape, w, c, u, a)
                        Rc, pc = np.asarray(Pc.R, float), np.asarray(Pc.p, float)

                        def onface(X, sgn):          # the pad's point, put on its face plane (c -/+ w / 2 along u)
                            P = Rc @ X + pc
                            return P + (sgn * 0.5 * w - float((P - c) @ u)) * u
                        cs = [Contact(onface(T_, -1), u, mu, mu_t, f_max, "thumb", "thumb"), Contact(onface(I_, 1), -u, mu, mu_t, f_max, "index", "index")]
                        if nf == 2:
                            pm = onface(M_, 1)
                            if row_half is None or float(np.linalg.norm(pm - (c + 0.5 * w * u))) <= row_half:
                                cs.append(Contact(pm, -u, mu, mu_t, f_max, "middle", "middle"))
                        Pg = PP._wrist_pose(shape, w + margin, c, u, a)
                        Pp = Pose(np.asarray(Pg.p, float) - pre * a, Pg.R)
                        out.append(Hold(key=f"{tag}f{fi}{'+' if sg > 0 else '-'}n{nf}r{int(row)}t{ti}", contacts=cs + list(extra),
                                        digits=("thumb", "index") if nf == 1 else ("thumb", "index", "middle"), Pg=Pg, Pp=Pp,
                                        hq_open=shape.q(w + margin, fingers=nf), hq_close=shape.q(max(w - over, 0.002), fingers=nf),
                                        grasp=dict(g, fingers=nf)))
    return out


def score(cands, wrenches, origin=(0, 0, 0)):
    for h in cands:
        r = capacity(h.contacts, wrenches, origin)
        h.margin, h.forces, h.per = r["margin"], r["forces"], r["per"]
    return cands


def choose(ctx, side, cands, wrenches, origin=(0, 0, 0), *, need=1.5, tol_mm=3.0, allow=(), w_margin=0.3, max_reach=8,
           pin=None, verbose=True, reach=True, **solve_kw):
    """Score every candidate's wrench margin; solve reach + posture (armplan, posture="adl") for those with margin >= need
    (best margin first, at most max_reach); pick the lowest posture cost - w_margin x log(margin / need). -> Hold
    (hold.ok False and hold.why set when nothing passes: then it is the best by margin, with its reach if solved)."""
    from . import posture as PO
    score(cands, wrenches, origin)
    if pin is not None:
        cands = [h for h in cands if h.key == pin]
    good = sorted([h for h in cands if h.margin >= need], key=lambda h: -h.margin)[:max_reach]
    best = None
    for h in (good if reach else []):
        if h.Pg is None:
            h.ok, h.cost, h.err_mm = True, 0.0, 0.0
        else:
            hq = {k: float(v) for k, v in h.hq_open.items()}
            try:
                nr = PO.natural_solve(ctx, side, {"pre": h.Pp}, hand_q=hq, backend="armplan", tol_mm=tol_mm, allow=tuple(allow), **solve_kw)
                ng = PO.natural_solve(ctx, side, {"g": h.Pg}, hand_q=hq, backend="armplan", tol_mm=tol_mm, allow=tuple(allow), **solve_kw)
            except Exception as ex:  # noqa: BLE001  (a candidate the planner cannot even set up is simply not chosen)
                h.why = "reach: " + str(ex)[:60]
                continue
            h.q, h.cost, h.err_mm = ng.q, max(float(ng.cost), float(nr.cost)), max(float(ng.err_mm), float(nr.err_mm))
            h.flags, h.ok = list(ng.flags), bool(ng.ok and nr.ok)
            if not h.ok:
                h.why = f"reach {h.err_mm:.1f} mm"
        sc = (h.cost or 0.0) - w_margin * math.log(max(h.margin, 1e-6) / max(need, 1e-6)) * (need > 0) + (0.0 if h.ok else 1e3 + (h.err_mm or 0.0))
        if best is None or sc < best[0]:
            best = (sc, h)
    if verbose:
        print("LH candidates (key, margin, per-wrench, need N, cost, err mm, ok):", flush=True)
        for h in sorted(cands, key=lambda h: -h.margin):
            print("  ", h.key, round(h.margin, 2), h.per, None if h.forces is None else {k: round(v, 1) for k, v in h.forces.items()},
                  None if h.cost is None else round(h.cost, 2), None if h.err_mm is None else round(h.err_mm, 1), h.ok, h.why, flush=True)
    if best is None:
        h = max(cands, key=lambda h: h.margin)
        h.ok, h.why = (not reach and h.margin >= need), h.why or (f"margin {h.margin:.2f} < {need}" if h.margin < need else "not reached")
    else:
        h = best[1]
    if verbose:
        print("LH chosen", h.key, "margin", round(h.margin, 2), "ok", h.ok, h.why, flush=True)
    return h


# ---------------------------------------------------------------- run time
def rot_deg(Ra, Rb):
    return math.degrees(math.acos(float(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def _mk():
    from . import griphold as GH
    from . import inhand as IH

    class LoadHold(GH.GripHold):
        """Force-distributing hold on the chosen contacts. targets: {digit: N} (or hold= a Hold with LP forces, or
        blackboard[key]["hold"]); each x safety, clipped to [floor_N, ceil_N]. `at` (object frame point, default the
        origin) is where the drift is measured. Results: self.quality + blackboard[key] (drift, drift_max, slip, reseat,
        peak {digit: N}). Never ends (lane <side>_hand); lose_s as GripHold (default None: keep trying).
        The hand keeps its contact posture (stiff) and ONE common depth follows the summed target; a digit gets its own
        depth only under floor_N / over ceil_N. track=True also servoes each digit to its own target: measured to TURN
        the object (32 deg, bench: index and middle are antagonists about the thumb, so unequal targets are a
        commanded rotation). Leave it off."""
        name = "loadhold"

        def __init__(self, side, obj, *, hold=None, targets=None, key="lh", safety=1.5, floor_N=1.0, ceil_N=12.0, at=(0, 0, 0),
                     slip=(1.5, 1.5), slip_rate=(15.0, 20.0), boost=1.3, boost_max=2.0, boost_decay_s=4.0, reseat=(6.0, 8.0),
                     k_d=0.02, d_rate=0.5, band=0.25, lose_s=None, verbose=0.0, track=False, **kw):
            super().__init__(side, obj, N_target=1.0, lose_s=lose_s, digit_floor_N=None, **kw)
            self.hold, self.targets, self.key, self.safety, self.floor_N, self.ceil_N = hold, targets, key, safety, floor_N, ceil_N
            self.at, self.slip_th, self.rate_th, self.boost, self.boost_max, self.boost_decay = np.asarray(at, float), slip, slip_rate, boost, boost_max, boost_decay_s
            self.reseat_th, self.k_d, self.d_rate, self.band = reseat, k_d, d_rate, band
            self.verbose = float(verbose)
            self.track = bool(track)

        def _targets(self, ctx):
            b = ctx.blackboard.setdefault(self.key, {})
            if b.get("targets"):
                return b["targets"]
            h = self.hold or b.get("hold")
            t = dict(self.targets or {})
            if not t and h is not None and h.forces:
                for c in h.contacts:
                    if c.digit:
                        t[c.digit] = t.get(c.digit, 0.0) + h.forces.get(c.name, 0.0)
            ds = self.digits or tuple(t) or ("thumb", "index")
            return {d: float(np.clip(self.safety * t.get(d, 0.0), self.floor_N, self.ceil_N)) for d in ds}

        def start(self, ctx):
            h = self.hold or ctx.blackboard.setdefault(self.key, {}).get("hold")
            if self.digits is None and h is not None:
                self.digits = tuple(h.digits)
            super().start(ctx)
            self.T = self._targets(ctx)
            self.b = 1.0
            self.X0 = None
            self.Xp = None
            self.t_slip = -1e9
            self.worst = (0.0, 0.0)
            self.pk = {}
            self.n_slip = 0

        def _drift(self, ctx):
            X = IH.measure(ctx, self.side, self.obj)
            P = X[1] + X[0] @ self.at
            cur = (X[0], P)
            if self.X0 is None:
                self.X0 = self.Xp = cur
            mm, dg = 1e3 * float(np.linalg.norm(P - self.X0[1])), rot_deg(self.X0[0], X[0])
            v = (1e3 * float(np.linalg.norm(P - self.Xp[1])) / ctx.dt, rot_deg(self.Xp[0], X[0]) / ctx.dt)
            self.Xp = cur
            return mm, dg, v

        def step(self, ctx):
            s, t, dt = self.side, ctx.t, ctx.dt
            S = GH.sense(ctx, s, self.obj)
            per, G = S["per"], S["sum"]
            self.T = self._targets(ctx)
            touching = all(per.get(d, 0.0) > 0.2 for d in self.digits)
            b = ctx.blackboard.setdefault(self.key, {})
            mm = dg = 0.0
            if touching or self.X0 is not None:
                mm, dg, v = self._drift(ctx)
                self.vf = [x + min(1.0, dt / 0.1) * (y - x) for x, y in zip(getattr(self, "vf", (0.0, 0.0)), v)]
                self.worst = (max(self.worst[0], mm), max(self.worst[1], dg))
                slipping = self.vf[0] > self.rate_th[0] or self.vf[1] > self.rate_th[1] or mm > self.slip_th[0] * (1 + self.n_slip) or dg > self.slip_th[1] * (1 + self.n_slip)
                if slipping and t - self.t_slip > 0.3 and t - self.t0 > 0.3:
                    self.t_slip = t
                    self.n_slip += 1
                    self.b = min(self.boost_max, self.b * self.boost)
                    b["slip"] = (round(t, 2), round(mm, 1), round(dg, 1))
                    ctx.mark(skill=self.name, side=s, obj=self.obj, event="slip", mm=round(mm, 1), deg=round(dg, 1), boost=round(self.b, 2))
                if mm > self.reseat_th[0] or dg > self.reseat_th[1]:
                    if not b.get("reseat"):
                        ctx.mark(skill=self.name, side=s, obj=self.obj, event="reseat", mm=round(mm, 1), deg=round(dg, 1))
                    b["reseat"] = (round(t, 2), round(mm, 1), round(dg, 1))
                b["drift"], b["drift_max"] = (mm, dg), self.worst
            self.b = 1.0 + (self.b - 1.0) * math.exp(-dt / max(self.boost_decay, dt))
            goal = {d: min(0.85 * self.ceil_N, self.T[d] * self.b) for d in self.digits}
            w = min(1.0, (t - self.t0) / max(self.handover_T, dt))
            on = [d for d in self.digits if per.get(d, 0.0) > 0.2] or list(self.digits)
            Gg = sum(goal[d] for d in on)          # only the digits in contact count (a missing digit must not wind u up)
            self.G_goal += min(1.0, dt / 0.08) * w * (Gg - self.G_goal)
            Gd = sum(per.get(d, 0.0) for d in on)
            ff_bad = S["ff"] > self.ff_max
            du = float(np.clip(self.k_i * (self.G_goal - Gd), -self.rate, self.rate)) * dt
            if du > 0.0 and (ff_bad or max(per.get(d, 0.0) for d in self.digits) > 0.85 * self.ceil_N):
                du = 0.0                            # no deeper squeeze while a digit is at its ceiling
            self.u = float(np.clip(self.u + du, self.u_min, self.u_max))
            for d in self.digits:
                F = per.get(d, 0.0)
                self.pk[d] = max(self.pk.get(d, 0.0), F)
                nf = self.nf.get(d, F)
                lost_d = nf > self.follow_from_N and F < 0.3 * nf
                self.nf[d] = nf + min(1.0, dt / 0.2) * (F - nf) if not lost_d else nf * math.exp(-dt / 0.3)
                e = goal[d] * w - F
                if d == "thumb" and ff_bad:
                    self.x[d] = max(-self.floor_max, self.x[d] - self.ff_backoff * dt)
                elif lost_d:
                    self.x[d] = min(self.floor_max, self.x[d] + self.follow_rate * dt)
                    self.n_follow += 1
                elif F > self.ceil_N:
                    self.x[d] = max(-self.floor_max, self.x[d] - self.floor_rate * dt)
                elif F < self.floor_N and not ff_bad:
                    self.x[d] = min(self.floor_max, self.x[d] + self.floor_rate * dt)
                elif self.track and abs(e) > self.band * goal[d]:      # opt-in per-digit force tracking (see the class doc)
                    self.x[d] = float(np.clip(self.x[d] + float(np.clip(self.k_d * e, -self.d_rate, self.d_rate)) * dt, -self.floor_max, self.floor_max))
            meas = self._measured(ctx)
            q = {}
            for d in self.digits:
                tq = 0.0
                for n in self.joints[d]:
                    q[n] = self.q0[n] + self.o0[n] + (self.u + self.x[d]) * self.dir[n]
                    if n in meas:
                        tq = max(tq, self.kp[n] * abs(q[n] - meas[n]) / max(self.cap[n][1], 1e-6))
                if d in self.ch:
                    e_want = float(np.clip(self.cap_margin * tq, self.e_min, self.e_max))
                    tau_e = 0.05 if e_want > self.e[d] else self.e_tau
                    self.e[d] += min(1.0, dt / tau_e) * (e_want - self.e[d])
                    ctx.cmd.grip[self.ch[d]] = self.e[d]
            GH.write(ctx, q)
            b["peak"] = dict(self.pk)
            b["pads"] = {k: round(float(x), 2) for k, x in per.items() if x > 0.05}
            self.quality = {"G": G, "goal": goal, "drift": (mm, dg), "boost": self.b, "slips": self.n_slip, "status": "reseat" if b.get("reseat") else "ok"}
            self.n += 1
            if self.verbose and touching and not getattr(self, "_pts_done", False):
                self._pts_done = True
                h = self.hold or b.get("hold")
                print("LH contact points (world mm) measured", {k: np.round(1e3 * v, 0).tolist() for k, v in S["pts"].items()},
                      "planned", {} if h is None else {c.name: np.round(1e3 * np.asarray(c.p), 0).tolist() for c in h.contacts}, flush=True)
            if self.verbose and t >= getattr(self, "t_pr", 0.0):
                self.t_pr = t + self.verbose
                print(f"LH h t={t:.2f} drift={mm:.1f}mm/{dg:.1f}deg b={self.b:.2f} u={self.u:.3f} goal", {k: round(x, 1) for k, x in goal.items()},
                      "pads", {k: round(float(x), 1) for k, x in per.items() if x > 0.05}, "x", {k: round(x, 3) for k, x in self.x.items() if x}, flush=True)
            if self.n % (4 * self.log_every) == 1:
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="grip", goal={k: round(x, 1) for k, x in goal.items()},
                         segs={k: round(x, 2) for k, x in per.items()}, u=round(self.u, 4), x={k: round(x, 3) for k, x in self.x.items() if x},
                         drift=(round(mm, 1), round(dg, 1)), boost=round(self.b, 2))
            g_ok = any(per.get(d, 0.0) > 0.2 for d in self.digits)
            self.lost_since = None if g_ok else (t if self.lost_since is None else self.lost_since)
            if self.lose_s is not None and self.lost_since is not None and t - self.lost_since >= self.lose_s:
                return Status.FAILED
            return Status.RUNNING

        def rereference(self):
            """After a re-seat (object set down / handed over and re-closed): take the next tick's pose as the reference."""
            self.X0, self.n_slip, self.worst = None, 0, (0.0, 0.0)
    return LoadHold


def LoadHold(*a, **kw):
    return _mk()(*a, **kw)


def pick_steps(side, obj, plan, *, key="lh", prefix="lh", after=None, lift=0.05, T_reach=1.8, T_close=0.5, T_lift=1.0, allow=(),
               hold_kw=None, hold_cls=None):
    """Reach (pre -> grasp, armplan posture="adl") -> close -> hold (own lane, never ends) -> lift. plan(ctx) -> Hold (from
    choose()); stored in blackboard[key]["hold"]. hold_cls(side, obj, hold) builds another hold skill (bench baseline).
    Returns (steps, last step name)."""
    from . import armplan as AP
    from . import finehand as FH
    EFF = {f"{side}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}

    def p_reach(c):
        b = c.blackboard.setdefault(key, {})
        h = b["hold"] = plan(c)
        hq = {k: float(v) for k, v in h.hq_open.items()}
        res = AP.plan_path(c, side, [h.Pp, h.Pg], hand_q=hq, allow=(obj,) + tuple(allow), posture="adl", trunk="fixed", idle=None)
        print(AP.table(res.report, tag="LH reach "), flush=True)
        b["reach_err_mm"] = max(float(g["err_mm"]) for g in res.report["goals"])
        h0 = {k: float(c.cmd.targets[c.cmd.index[k]]) for k in hq}
        n_ = max(len(res.knots) - 1, 1)
        res.knots = [{**q_, **{k: h0[k] + min(1.0, 2.0 * i_ / n_) * (hq[k] - h0[k]) for k in hq}} for i_, q_ in enumerate(res.knots)]
        res.T = max(float(res.T), T_reach)
        return res

    def k_lift(c):
        h = c.blackboard[key]["hold"]
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
        W = k.wrist(side)
        W = Pose(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())
        k.sync(c.obs["mj_qpos"])
        sol = FH.solve(c, side, Pose(W.p + np.array([0.0, 0.0, lift]), W.R), h.hq_close, FH.keep_outs(c, side, table=False), iters=150)
        return [FH.arm_q(sol, side)]

    class _Close(FH.HandTo):
        def __init__(self):
            super().__init__(side, {}, T=T_close, efforts=EFF, name=prefix + "_close")
            self.q1 = lambda c: c.blackboard[key]["hold"].hq_close

    class _Hold(Skill):
        """Builds the hold at start (the Hold is known only then) and forwards to it."""
        name = prefix + "_hold"
        claims = (f"{side}_hand",)

        def start(self, c):
            h = c.blackboard[key]["hold"]
            self.inner = hold_cls(side, obj, h) if hold_cls else LoadHold(side, obj, hold=h, key=key, **(hold_kw or {}))
            self.inner.start(c)

        def step(self, c):
            return self.inner.step(c)

    steps = [Step(prefix + "_reach", AP.path_step(side, p_reach, name=prefix + "_reach"), lane=side, after=after),
             Step(prefix + "_close", _Close(), lane=side, after=prefix + "_reach"),
             Step(prefix + "_hold", _Hold(), lane=f"{side}_hand", after=prefix + "_close"),
             Step(prefix + "_lift", FH.JointPath(side, k_lift, T=T_lift, claims=(f"{side}_arm",), name=prefix + "_lift"), lane=side, after=prefix + "_close")]
    return steps, prefix + "_lift"
