"""Bounded trunk for per-tick tracking skills (2026-11-24). Opt-in.

Problem (measured in dust_bookshelf, milk_to_fridge, the wide-door work): a tracking skill that solves arm + trunk every
tick (`ArmDriver.trunk = True`) lets the trunk side-bend / rotate / swing by 30 deg within a second or two; the working
arm wedges on the chest or the idle arm cannot keep its rest pose.

Here the trunk is solved at PLAN time, at a few knots of the wrist path only, inside a box of total trunk angles; the
knot-to-knot change of every trunk joint is rate-capped; the knots are joined by a shape-preserving cubic (monotone
between knots, no overshoot, C1: no stop-go at the knots); the arm is then solved per tick on that trunk.

    tr = TR.plan(ctx, side, drv.desired_wrist, t0, t1, keep_out=drv.keep_out)      # in the skill's start(), prints the table
    drv.trunk = False
    ... each tick:  tr.apply(ctx, drv); drv.update(ctx); tr.apply(ctx, drv)

`plan` prints, per knot and per mid-point, the arm-only IK error on the bounded trunk (`tr.report`, `tr.max_err_mm`):
an error above ~10 mm is a wedge / miss in waiting: widen only the bound that binds (`tr.binding` names it).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.kin import TRUNK as TRUNK_JOINTS
from hoigenbench.skills.kin import Pose

SPLIT = {"flex": (0.45, 0.35, 0.20), "lat": (0.40, 0.35, 0.25), "rot": (0.10, 0.30, 0.60)}   # as leanreach.SPLIT
BODIES = ("Spine1", "Spine2", "Chest")
LIMIT_DEG = {"rot": (-15.0, 15.0), "lat": (-10.0, 10.0), "flex": (-5.0, 40.0)}   # total over the 3 joints, from upright


def _pchip(x, y, t):
    """Shape-preserving cubic Hermite through (x, y) at t (Fritsch-Carlson slopes; zero slope at both ends)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n == 1:
        return float(y[0])
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros(n)
    for i in range(1, n - 1):
        if d[i - 1] * d[i] > 0.0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    t = min(max(float(t), x[0]), x[-1])
    i = int(min(max(np.searchsorted(x, t) - 1, 0), n - 2))
    s = (t - x[i]) / h[i]
    return float((2 * s ** 3 - 3 * s ** 2 + 1) * y[i] + (s ** 3 - 2 * s ** 2 + s) * h[i] * m[i]
                 + (-2 * s ** 3 + 3 * s ** 2) * y[i + 1] + (s ** 3 - s ** 2) * h[i] * m[i + 1])


def box(ctx, limit_deg=None) -> dict:
    """{trunk joint: (lo, hi)} rad, absolute: the total limits (deg from the rest posture, per axis) split over the three
    spine joints (SPLIT) and clipped to the actuator ranges."""
    lim = dict(LIMIT_DEG, **(limit_deg or {}))
    idx, init, rng = ctx.cmd.index, np.asarray(ctx.info["init_targets"], float), ctx.info.get("actuator_ranges")
    names = list(ctx.info["actuator_names"])
    out = {}
    for ax, (lo, hi) in lim.items():
        for b, f in zip(BODIES, SPLIT[ax]):
            n = f"{b}_{ax}"
            if n not in idx:
                continue
            q0 = float(init[names.index(n)])
            a, c = q0 + math.radians(lo) * f, q0 + math.radians(hi) * f
            if rng is not None:
                r0, r1 = (float(v) for v in rng[idx[n]])
                a, c = max(a, r0), min(c, r1)
            out[n] = (a, c)
    return out


class TrunkRamp:
    def __init__(self, names, ts, Q, report, binding):
        self.names, self.ts, self.Q, self.report, self.binding = names, np.asarray(ts, float), np.asarray(Q, float), report, binding
        self.max_err_mm = max((r["err_mm"] for r in report), default=0.0)

    def at(self, t: float) -> dict:
        return {n: _pchip(self.ts, self.Q[:, j], t) for j, n in enumerate(self.names)}

    def apply(self, ctx, drv=None, t: float | None = None) -> dict:
        """Write the trunk for tick t; keeps the driver's own (stale) trunk targets equal to it, so the next skill
        that starts from `drv.targets` does not jump the trunk."""
        from hoigenbench.skills.reach import write
        q = self.at(ctx.t if t is None else t)
        write(ctx, q)
        if drv is not None and getattr(drv, "targets", None):
            for n, v in q.items():
                if n in drv.targets:
                    drv.targets[n] = v
        return q

    def totals_deg(self, t: float) -> dict:
        q = self.at(t)
        return {ax: round(math.degrees(sum(v for n, v in q.items() if n.endswith("_" + ax))), 1) for ax in ("flex", "lat", "rot")}


def split(windows, n=1, gap_s: float = 1.0) -> list:
    """Each (ta, tb) window cut into n holds (n: int or one int per window) with gap_s between them for the trunk's ramp
    (a long stroke set that crosses the workspace may need two postures; the check reports the ramps)."""
    out = []
    for i, (ta, tb) in enumerate(windows):
        k = int(n[i] if isinstance(n, (list, tuple)) else n)
        L = (tb - ta - (k - 1) * gap_s) / k
        out += [(ta + j * (L + gap_s), ta + j * (L + gap_s) + L) for j in range(k)]
    return out


GRID = {"flex": (0.0, 8.0, 16.0, 24.0, 32.0), "lat": (0.0, -5.0, 5.0, -10.0, 10.0), "rot": (0.0, -7.5, 7.5, -15.0, 15.0)}


def hold_posture(ctx, side: str, poses, prev: dict, *, keep_out=None, grid=None, limit_deg=None, w_rot: float = 0.5,
                 iters: int = 150, tol_mm: float = 5.0, gap_mm: float = 5.0, prefer: str = "prev") -> dict:
    """One trunk posture from which the ARM ALONE reaches every pose: `prev` (no trunk motion) first, then the grid of
    totals (deg from the rest posture, inside limit_deg), least motion from `prev` first (side bend x 1.5). Returns
    {"ok", "deg", "trunk", "err_mm" [per pose], "gap_mm" (smallest arm-trunk distance), "tried"}; ok False = least bad."""
    from _lib import leanreach as LR
    kin = ctx.kin
    gr, lim = dict(GRID, **(grid or {})), dict(LIMIT_DEG, **(limit_deg or {}))
    names = list(ctx.info["actuator_names"])
    init = np.asarray(ctx.info["init_targets"], float)
    rest = {n: float(init[names.index(n)]) for n in prev}
    # prefer "prev" (default): no trunk motion first, then least motion. "rest" (for the way BACK from a lean):
    # the posture nearest upright first; `prev` competes by its own distance from upright.
    back = prefer == "rest"
    cands = [(sum((1.5 if n.endswith("_lat") else 1.0) * abs(math.degrees(prev[n] - rest[n])) for n in prev) if back else 0.0,
              None, dict(prev))]
    for f in gr["flex"]:
        for la in gr["lat"]:
            for r in gr["rot"]:
                if not all(lim[a][0] - 1e-6 <= v <= lim[a][1] + 1e-6 for a, v in (("flex", f), ("lat", la), ("rot", r))):
                    continue
                q = LR.posture(ctx, f, la, r, base=rest)
                move = sum((1.5 if n.endswith("_lat") else 1.0) * abs(math.degrees(q[n] - prev[n])) for n in q)
                up = abs(f) + 1.5 * abs(la) + abs(r)
                cands.append((up + 0.1 * move if back else move + 0.3 * up, (f, la, r), q))
    cands.sort(key=lambda c: c[0])
    cmd0 = {n: float(ctx.cmd.targets[i]) for n, i in ctx.cmd.index.items()}
    best, tried = None, 0
    for _, deg, tq in cands:
        tried += 1
        warm, errs, gap = dict(cmd0, **tq), [], 1e9
        for P in poses:
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(warm)
            sol = kin.solve(side, P, trunk=False, keep_out=keep_out, w_rot=w_rot, iters=iters, restarts=not errs)
            e = 1e3 * float(sol.pos_err_m)
            errs.append(round(e, 1))
            if e <= 6 * tol_mm:
                warm.update({n: float(v) for n, v in sol.targets.items()})
            try:
                gap = min(gap, LR.gap_mm(ctx, side))
            except Exception:                                 # noqa: BLE001 (no pose scorer for this body)
                gap = min(gap, 1e3)
            if best is not None and e - tol_mm > best["bad"]:   # already worse than the best so far: next candidate
                break
        bad = max(max(errs) - tol_mm, 0.0) + 2.0 * max(gap_mm - gap, 0.0)
        r = {"ok": bad == 0.0, "deg": deg, "trunk": tq, "err_mm": errs, "gap_mm": round(gap, 1), "bad": bad}
        if len(errs) == len(poses) and (best is None or bad < best["bad"]):
            best = r
        if r["ok"]:
            break
    kin.sync(ctx.obs["mj_qpos"])
    kin.set_commanded(ctx.cmd.targets)
    best["tried"] = tried
    return best


def plan(ctx, side: str, wrist_at, t0: float, t1: float, *, knots=None, dt_knot: float = 0.8, limit_deg=None,
         rate_deg_s: float = 10.0, keep_out=None, w_rot: float = 0.5, iters: int = 150, tol_mm: float = 10.0,
         hold_end: bool = False, holds=None, grid=None, n_hold: int = 10, gap_mm: float = 5.0, dt_check: float = 0.4,
         label: str = "trunkramp", quiet: bool = False, prefer: str = "prev") -> TrunkRamp:
    """wrist_at(t) -> (p, R) of the wrist goal (e.g. `drv.desired_wrist`). knots: times in (t0, t1] at which the trunk is
    solved (default every dt_knot); the trunk at t0 is the commanded one. limit_deg: totals per axis from the rest
    posture (LIMIT_DEG). rate_deg_s: cap on every trunk JOINT's mean rate between knots. hold_end: the last knot keeps
    the trunk of the one before (no trunk motion into the hand-over). Leaves the kin model synced to the commanded pose.

    holds = [(ta, tb), ...] (PREFERRED for strokes; replaces `knots`): ONE trunk posture per window, held from ta to tb,
    found by `hold_posture` (a grid of total flex / lat / rot from the rest posture, least motion first, the first that
    lets the arm alone reach n_hold samples of the window within tol_mm / 2 with the arm gap_mm off the trunk); the
    trunk ramps between windows. A knot-by-knot warm chain flipped the side bend's sign and missed by 20-95 mm."""
    kin = ctx.kin
    names = [n for n in TRUNK_JOINTS if n in ctx.cmd.index]
    bx = box(ctx, limit_deg)
    hold_rep = []
    if holds:
        knots = [t for ab in holds for t in ab] + ([t1] if t1 > holds[-1][1] + 1e-6 else [])
    elif knots is None:
        n_k = max(1, int(math.ceil((t1 - t0) / dt_knot)))
        knots = [t0 + (t1 - t0) * (i + 1) / n_k for i in range(n_k)]
    ts = [float(t0)] + [float(t) for t in knots]
    cmd0 = {n: float(ctx.cmd.targets[i]) for n, i in ctx.cmd.index.items()}
    q_tr = {n: cmd0[n] for n in names}
    # the start posture may lie outside the box (e.g. a lean left by the pick): the box opens to include it
    bx = {n: (min(lo, q_tr.get(n, lo)), max(hi, q_tr.get(n, hi))) for n, (lo, hi) in bx.items()}
    Q, arms, free_err = [[q_tr[n] for n in names]], [dict(cmd0)], [0.0]
    warm = dict(cmd0)
    try:
        prev = dict(q_tr)
        for ta, tb in (holds or []):
            poses = [Pose(*(np.asarray(v, float) for v in wrist_at(t))) for t in np.linspace(ta, tb, n_hold)]
            r = hold_posture(ctx, side, poses, prev, keep_out=keep_out, grid=grid, limit_deg=limit_deg, w_rot=w_rot,
                             iters=iters, tol_mm=0.5 * tol_mm, gap_mm=gap_mm, prefer=prefer)
            hold_rep.append({"t": [round(ta, 2), round(tb, 2)], **{k: r[k] for k in ("ok", "deg", "err_mm", "gap_mm", "tried")}})
            prev = r["trunk"]
            Q += [[prev[n] for n in names]] * 2
        if holds and len(Q) < len(ts):
            Q.append(list(Q[-1]))
        for k, t in enumerate(ts[1:] if not holds else [], 1):
            p, R = wrist_at(t)
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(warm)
            sol = kin.solve(side, Pose(np.asarray(p, float), np.asarray(R, float)), trunk=True, trunk_mode="always",
                            trunk_bounds=bx, keep_out=keep_out, w_rot=w_rot, iters=iters, restarts=False)
            warm.update({n: float(v) for n, v in sol.targets.items()})
            free_err.append(1e3 * float(sol.pos_err_m))
            Q.append([float(warm[n]) for n in names])
        Q = np.asarray(Q, float)
        if hold_end and len(ts) > 2:
            Q[-1] = Q[-2]
        cap = math.radians(rate_deg_s)
        clipped = 0
        for k in range(1, len(ts)):                       # forward pass: no joint faster than the cap from the start on
            d = cap * (ts[k] - ts[k - 1])
            new = np.clip(Q[k], Q[k - 1] - d, Q[k - 1] + d)
            clipped += int(np.any(np.abs(new - Q[k]) > 1e-6))
            Q[k] = new
        tr = TrunkRamp(names, ts, Q, [], [])
        # the check: the arm alone on the bounded, rate-capped trunk, at every knot and every mid-point
        rep, bind = [], set()
        warm = dict(cmd0)
        tt = sorted(set(ts[1:]) | ({0.5 * (a + b) for a, b in zip(ts[:-1], ts[1:])} if not holds else
                                   {float(v) for v in np.arange(t0 + dt_check, t1, dt_check)}))
        for t in tt:
            p, R = wrist_at(t)
            q = tr.at(t)
            warm.update(q)
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(warm)
            sol = kin.solve(side, Pose(np.asarray(p, float), np.asarray(R, float)), trunk=False, keep_out=keep_out,
                            w_rot=w_rot, iters=iters, restarts=False)
            e = 1e3 * float(sol.pos_err_m)
            if e <= 3 * tol_mm:                           # a failed solve is not a warm start
                warm.update({n: float(v) for n, v in sol.targets.items()})
            at = [n for n in names if n in bx and (q[n] - bx[n][0] < 2e-3 or bx[n][1] - q[n] < 2e-3)]
            if e > tol_mm:
                bind.update(at)
            rep.append({"t": round(t, 2), "err_mm": round(e, 1), "rot_err_deg": round(math.degrees(float(sol.rot_err_rad)), 1),
                        "knot": t in ts, **tr.totals_deg(t), "at_bound": [n.replace("Spine", "S").replace("Chest", "C") for n in at]})
        tr.report, tr.binding = rep, sorted(bind)
        tr.max_err_mm = max((r["err_mm"] for r in rep), default=0.0)
    finally:
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
    if not quiet:
        for h in hold_rep:
            print(f"[{label}] hold {h['t']} ok {h['ok']} deg(flex, lat, rot) {h['deg']} err_mm {h['err_mm']} gap_mm {h['gap_mm']} tried {h['tried']}")
        print(f"[{label}] {len(ts) - 1} knots, rate-clipped {clipped}, max arm err {tr.max_err_mm:.1f} mm, binding {tr.binding}")
        for r in rep:
            print(f"[{label}] t {r['t']:6.2f} {'K' if r['knot'] else ' '} err {r['err_mm']:5.1f} mm rot {r['rot_err_deg']:4.1f}  "
                  f"flex {r['flex']:5.1f} lat {r['lat']:5.1f} rot {r['rot']:5.1f}  {' '.join(r['at_bound'])}")
    if ctx.log is not None:
        ctx.mark(skill=label, event="plan", holds=hold_rep, knots=len(ts) - 1, clipped=clipped, max_err_mm=round(tr.max_err_mm, 1),
                 binding=tr.binding, worst=[r for r in rep if r["err_mm"] > tol_mm][:8])
    return tr


class Bounded:
    """Wraps a transport skill that builds its wrist track in start() and has `side` and `t_end` (Carry, an insert):
    the trunk for the step is planned once (ONE posture for the last `hold_s` of the step, see `plan(holds=...)`), ramped
    from the commanded trunk, and the arm is solved per tick on it. `prefer="rest"` for the way back from a lean (the
    posture nearest upright that reaches), default "prev" (stay if the arm alone reaches). Other kw go to `plan`.
    A skill that started with `drv.trunk` False, or without t_end, runs unchanged."""

    def __init__(self, skill, hold_s: float = 0.05, n_hold: int = 3, **kw):
        self.__dict__.update(_s=skill, _kw=dict(kw, n_hold=n_hold), _hold=float(hold_s), _tr=None)

    def __getattr__(self, k):
        return getattr(self.__dict__["_s"], k)

    def __setattr__(self, k, v):
        setattr(self.__dict__["_s"], k, v)

    def _drv(self, ctx):
        from hoigenbench.skills.reach import ArmDriver
        return ArmDriver.of(ctx, self.__dict__["_s"].side)

    def start(self, ctx):
        s = self.__dict__["_s"]
        out = s.start(ctx)
        drv, t1 = self._drv(ctx), getattr(s, "t_end", None)
        if drv.trunk and t1 is not None and t1 > ctx.t + 0.1:
            self.__dict__["_tr"] = plan(ctx, s.side, drv.desired_wrist, ctx.t, float(t1), keep_out=drv.keep_out,
                                        holds=[(float(t1) - self.__dict__["_hold"], float(t1))],
                                        label=f"trunkramp:{getattr(s, 'name', '')}", **self.__dict__["_kw"])
            drv.trunk = False
        return out

    def step(self, ctx):
        s, tr = self.__dict__["_s"], self.__dict__["_tr"]
        drv = self._drv(ctx)
        if tr is None or drv.superseded(s):
            return s.step(ctx)
        tr.apply(ctx, drv)
        st = s.step(ctx)
        if not drv.superseded(s):
            tr.apply(ctx, drv)
        return st

    def stop(self, ctx):
        f = getattr(self.__dict__["_s"], "stop", None)
        return f(ctx) if f else None
