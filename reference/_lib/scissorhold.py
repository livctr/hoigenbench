"""scissorhold (2026-12-10): keep loop-held scissors (loopgrip.py: thumb + index through the loops) usable through a cut cycle.

Why: a 11 mm thumb / 16.6 mm index in 22 mm loops leaves the tool free to turn about the loop-to-loop axis (plan-time play 22-36 deg one
way, 16-20 the other): when the shut squeeze goes, gravity swings it to the jam in 0.2 s (measured 55-70 deg), and the free half sags shut.
What this module adds (all opt-in, nothing here edits loopgrip):
  pitch_play(...)        plan time: how far the tool can turn in the hand about the loop axis before a hand geom meets a tool geom.
  wedge_family(...)      plan time: per stroke-family knot, small index (abd, mcp, pip) and thumb offsets that WEDGE each digit in its loop
                         (proximal + middle phalanx / distal phalanx against opposite bars): play -> 6-12 deg each way. Returns a family
                         usable wherever loopgrip's is (LG.Stroke, LG.hand_at). Assume it only AFTER the lift (insertion needs the clearance).
  OpenHold               run time: holds the jaws open at a MEASURED hinge angle (servo on the commanded pivot angle) while the arm places them.
  in_hand_pitch(...)     run time: the tool's turn about its loop axis relative to a reference in-hand attitude (deg).
How to use it for a snip:
  1. work attitude with the DIGITS SLOPING DOWN ~0.2 (tool z . up = -0.2): gravity then loads the short-play (thumb) side; sloping up the
     tool swings 50-70 deg even with the wedges; steeper (-0.35) the loops slide off.
  2. ONE open per snip from the re-squeezed hold (the pitch ratchets 3-5 deg per open / close stroke; a squeeze brings it back).
  3. OpenHold while a tooltip.ToolTipServo puts the OPEN jaws' point on the stalk (it measures the tool, so the residual in-hand turn of
     a few deg is absorbed); gate the snip on "the moving target has arrived and err < 3 mm", not on the servo's first done flag.
  4. closing stroke (LG.Stroke start_phase="close"), other hand holding the leaf.
Limits (measured): pitch through 5-8 free strokes is NOT held within 5 deg (best 20 deg from the first stroke, a 5.4 deg band
after 3 strokes on the gravity-side stop); after >= 3 strokes the seated tool opens only 10-13 deg statically. A second snip worked with the
same blade elevation as the first (15 deg, 3 of 3) and lost the tool at 30 deg (1 of 1): pin the work attitude across snips."""
import math
import os
import pickle

import numpy as np

from hoigenbench.skills.context import Skill, Status
from . import loopgrip as LG

IDX_KEYS = ("index_mcp_abd", "index_mcp_flex", "index_pip_flex")
THB_KEYS = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
_IDX_STARTS = ((0, -10, 45), (0, -20, 50), (5, -15, 60), (-5, -5, 30), (0, 0, 20), (0, -30, 70))
_THB_STARTS = ((0, 0, 0, 0, 15), (0, 0, 0, 10, 25), (0, 5, 0, -10, 20), (0, -5, 5, 5, -10), (5, 0, -5, 0, 30))


def _Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _place(M, g, q, th_deg, theta_deg=0.0):
    """Hand at q, tool at the knot's in-hand pose turned by theta about the loop-to-loop axis (through the two loop centres)."""
    M.set_hand(q)
    M.set_tool(g["p_h"], g["R_h"], math.radians(th_deg))
    if theta_deg:
        pw, Rw = M.wrist()
        c = Rw.T @ (0.5 * (M.loop_c("base") + M.loop_c("part")) - pw)
        Rr = g["R_h"] @ _Ry(math.radians(theta_deg)) @ g["R_h"].T
        M.set_tool(c + Rr @ (g["p_h"] - c), g["R_h"] @ _Ry(math.radians(theta_deg)), math.radians(th_deg))


def _mind(M, geoms):
    best = (1.0, "", "")
    for a in geoms:
        for t in M.tool_geoms:
            d = M.mj.mj_geomDistance(M.m, M.d, a, t, 0.02, None)
            if d < best[0]:
                best = (float(d), M.m.geom(a).name, M.m.geom(t).name)
    return best


def _hand_geoms(M, token=""):
    m = M.m
    return [g for b in range(m.nbody) if m.body(b).name.startswith(f"{M.S}Hand") for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
            if token in m.geom(g).name]


def _play(M, g, q, th_deg, tol=-0.0007, step=1.0, lim=70.0):
    out = {}
    geoms = _hand_geoms(M)
    for sgn in (1, -1):
        a, hit = 0.0, None
        while a < lim:
            a += step
            _place(M, g, q, th_deg, sgn * a)
            b = _mind(M, geoms)
            if b[0] < tol:
                hit = b
                break
        out[sgn] = (a, hit)
    return out


def pitch_play(kin, side, tool, g, q=None, th_deg=None, **kw):
    """Plan time. g: a loopgrip family knot (p_h, R_h, q). Returns {+1: (deg, first hit), -1: (deg, first hit)}: the turn about the loop axis
    (+ = the blade toward the digits' knuckle side) at which a hand geom first penetrates a tool geom by 0.7 mm."""
    M = LG._Model(kin, side, tool)
    try:
        return _play(M, g, dict(q or g["q"]), math.degrees(g["th0"]) if th_deg is None else th_deg, **kw)
    finally:
        M.close()


def _solve(M, g, qb, th, keys, geoms, theta, starts, x_ref, w_reg, c0=0.0006, retro=False):
    from scipy.optimize import minimize

    def cost(x):
        q = dict(qb)
        for k, v in zip(keys, x):
            q[k] += v
        J = 0.0
        for k in keys:
            lo, hi = M.rng[k]
            J += 50 * (max(0, lo + 0.1 - q[k]) ** 2 + max(0, q[k] - hi + 0.1) ** 2)
        if retro:
            r = q["thumb_cmc_abd"] - 0.5 * q["thumb_cmc_flex"]
            J += 50 * (max(0, LG.RETRO[0] + 0.05 - r) ** 2 + max(0, r - LG.RETRO[1] + 0.05) ** 2)
        _place(M, g, q, th)
        d0 = _mind(M, geoms)[0]                      # clear at the nominal pose
        _place(M, g, q, th, theta)
        d1 = _mind(M, geoms)[0]                      # ... and jammed (0.4 mm in) at theta
        return J + 1e6 * max(0.0, c0 - d0) ** 2 + 1e6 * max(0.0, d1 + 0.0004) ** 2 + w_reg * float(np.sum((np.asarray(x) - x_ref) ** 2))

    best = None
    for x0 in starts:
        r = minimize(cost, np.asarray(x0, float), method="Nelder-Mead", options=dict(xatol=2e-3, fatol=1e-6, maxiter=400))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def wedge_family(kin, side, tool, fam, *, theta_index=3.0, theta_thumb=-3.0, w_reg=0.3, gain=1.0, cache=None, verbose=True):
    """Plan time (~3-4 min; pass cache=<file.pkl> to solve once). fam: loopgrip's stroke family {th_deg: knot}. Per knot (from th 8 outward,
    each tethered to the previous; two passes): index offsets that jam the loop on the index within theta_index deg of + turn, then thumb offsets that
    jam it within |theta_thumb| deg of - turn, both >= 0.6 mm clear at the nominal pose. Returns (fam_w, rows): fam_w has the same knots
    with q + gain * offsets (and "dq": the offsets); rows = per knot play before / after."""
    dq = None
    if cache and os.path.exists(cache):
        dq = pickle.load(open(cache, "rb"))
        if sorted(dq) != sorted(fam):
            dq = None
    rows = []
    if dq is None:
        M = LG._Model(kin, side, tool)
        try:
            ig, tg = _hand_geoms(M, "Index"), _hand_geoms(M, "Thumb")
            order = sorted(fam, key=lambda a: abs(a - 8))
            XI, xi = {}, None
            for th in order:                               # pass 1: the index wedge, outward from the first knot
                si = ([xi] if xi is not None else []) + [np.radians(s) for s in _IDX_STARTS]
                xi = _solve(M, fam[th], dict(fam[th]["q"]), th, IDX_KEYS, ig, theta_index, si[:(3 if xi is not None else 6)], xi if xi is not None else np.zeros(3), w_reg)
                XI[th] = np.asarray(xi, float)
            ks = sorted(fam)
            i0 = ks.index(order[0])
            if 0 < i0 < len(ks) - 1:                       # the first knot had no neighbour to tether to: interpolate it (keeps the family smooth)
                u = (ks[i0] - ks[i0 - 1]) / (ks[i0 + 1] - ks[i0 - 1])
                XI[ks[i0]] = (1 - u) * XI[ks[i0 - 1]] + u * XI[ks[i0 + 1]]
            dq, xt = {}, None
            for th in order:                               # pass 2: the thumb wedge on top
                g = fam[th]
                qb = dict(g["q"])
                for k, v in zip(IDX_KEYS, XI[th]):
                    qb[k] += float(v)
                st = ([xt] if xt is not None else []) + [np.radians(s) for s in _THB_STARTS]
                xt = _solve(M, g, qb, th, THB_KEYS, tg, theta_thumb, st[:(2 if xt is not None else 6)], xt if xt is not None else np.zeros(5), w_reg, retro=True)
                dq[th] = dict(zip(IDX_KEYS + THB_KEYS, [float(v) for v in list(XI[th]) + list(xt)]))
                q1 = {k: v + dq[th].get(k, 0.0) for k, v in g["q"].items()}
                p0, p1 = _play(M, g, dict(g["q"]), th, step=2.0), _play(M, g, q1, th, step=1.0)
                rows.append(dict(th=th, play0=(p0[1][0], p0[-1][0]), play=(p1[1][0], p1[-1][0])))
                if verbose:
                    print(f"SH wedge th {th:4.0f}: play +{p0[1][0]:.0f} / -{p0[-1][0]:.0f} -> +{p1[1][0]:.0f} / -{p1[-1][0]:.0f} deg; index d(abd, mcp, pip) "
                          f"{np.degrees(XI[th]).round(0).tolist()} thumb d {np.degrees(xt).round(0).tolist()}", flush=True)
        finally:
            M.close()
        if cache:
            pickle.dump(dq, open(cache, "wb"))
    out = {}
    for th, g in fam.items():
        g2 = dict(g)
        g2["q"] = {k: v + gain * dq[th].get(k, 0.0) for k, v in g["q"].items()}
        g2["dq"] = dict(dq[th])
        out[th] = g2
    return out, rows


def in_hand_pitch(ctx, side, tool, R_ref):
    """Run time: the tool's turn about its own y (loop-to-loop) axis relative to the in-hand attitude R_ref = LG.in_hand(...)[1], deg."""
    return math.degrees(LG._log(np.asarray(R_ref).T @ LG.in_hand(ctx, side, tool)[1])[1])


class OpenHold(Skill):
    """Hand only. Keeps the jaws open at q_goal deg (MEASURED hinge angle) until `until(ctx)`: the commanded pivot angle of the family is
    servoed on the measured one (the free half otherwise sags shut inside the loop play). Starts from blackboard[key] (where a
    LG.Stroke(end="open") left its commanded angle) and keeps it current there, so a closing LG.Stroke(th_start=blackboard[key]) follows on.
    Blackboard: key (commanded deg), key + "_q" (measured deg)."""
    name = "open_hold"

    def __init__(self, side, tool, fam, q_goal, until, *, key="lg_strokes_th", gain=3.0, name=None, timeout_s=30.0, verbose=False):
        self.side, self.tool, self.fam, self.q_goal, self.until, self.key, self.gain = side, tool, fam, float(q_goal), until, key, float(gain)
        self.claims, self.timeout_s, self.verbose = (f"{side}_hand",), timeout_s, verbose
        if name:
            self.name = name

    def start(self, ctx):
        if callable(self.fam):
            self.fam = self.fam(ctx)
        ks = sorted(self.fam)
        self.th = float(ctx.blackboard.get(self.key, 0.5 * (ks[0] + ks[-1])))
        self.t_pr = ctx.t

    def step(self, ctx):
        from hoigenbench.skills.reach import write
        q = LG.hinge_deg(ctx, self.tool)
        ks = sorted(self.fam)
        self.th = float(np.clip(self.th + self.gain * (self.q_goal - q) * ctx.dt, ks[0], ks[-1]))
        ctx.blackboard[self.key] = self.th
        ctx.blackboard[self.key + "_q"] = q
        write(ctx, LG.full_q(self.side, LG.hand_at(self.fam, self.th)))
        if self.verbose and ctx.t - self.t_pr >= 0.5:
            self.t_pr = ctx.t
            print(f"SH openhold t {ctx.t:.2f} q {q:.1f} deg th {self.th:.0f}", flush=True)
        return Status.DONE if self.until(ctx) else Status.RUNNING
