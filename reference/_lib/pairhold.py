"""pairhold: two hands on ONE object: a plan-time closed-chain solve (`plan_pair`) + a run-time reactive hold (`PairMove`)

STATUS (2026-12-02): opt-in; validated on a bench suite only.

    from _lib import pairhold as PH
    steps = PH.pick_carry_place("lettuce", goal_xyz, half=0.076, el_deg=-10)      # three Steps, lane "pair"
    # or by hand:
    res = PH.plan_pair(ctx, [PH.Knot(c, rel=PH.hold_rel(half + 0.03)), ...], obj="lettuce", held=False)
    Step("reach", PH.PairMove(lambda ctx: PH.plan_pair(...)), lane="pair")
    Step("carry", PH.PairMove(lambda ctx: PH.plan_pair(ctx, PH.carry_knots(ctx, obj, [c1, c2]), obj=obj, held=True),
                              obj=obj, hold=True), lane="pair")

(a) plan_pair: every knot is ONE configuration of both arms + the trunk (+ a free yaw of the hold about the vertical
    when w_yaw allows it), solved jointly by a bounded Levenberg-Marquardt: both wrist poses are fixed in the hold
    frame (c_k, Rz(yaw_k + psi_k)), so the chain L hand - object - R hand stays closed while the trunk turns. Hinges
    keep both arms, the hands and the held object clear (armplan.Model: exact mj_geomDistance on the sim's own pairs);
    boxes keep every joint inside the model limits, the functional ADL ranges (tools/joint_ranges.py table), the
    natural clavicle window and a TOTAL trunk lean limit. A second pass smooths all knots together. The clamped
    cubic spline that PairMove runs is then sampled: closed-chain deviation between knots, clearance, trunk rate (the
    times are stretched until trunk / joint / hand rates are inside their limits). An unreachable knot returns the
    nearest posture and `why` (joints on a bound, active clearance pairs).
(b) PairMove(hold=True): runs the spline and, every tick, from obs only:
    - squeeze: an integral loop on min(F_L, F_R) (summed hand-link contact force on the object) moves both palms
      along the palm-palm axis; the path waits at its start until the squeeze is there;
    - balance: F_L - F_R (a third body pushes on the object) shifts both palms toward the higher-force side;
    - follower: the R wrist is corrected to where the MEASURED object pose puts it (the hold relation captured when
      the squeeze was reached), except along the squeeze axis;
    - slip: object velocity vs palm velocity at the palm point (and the palm point's travel in the object frame);
      a slip raises the squeeze goal and slows the path;
    - set-down: in the last (`lower`) part the path ends as soon as a support carries the object.
Only obs / info / private kinematic models are used; nothing is attached to the object.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import ARM, TRUNK, Pose, rotvec
from hoigenbench.skills.reach import commanded, grip_effort, write

from . import armplan as AP

_SN = {"R": "Right", "L": "Left"}
PALM = {"R": np.array([-0.07, 0.0, -0.015]), "L": np.array([0.07, 0.0, -0.015])}    # palm centre in the wrist frame
FUNCTIONAL = {"wrist_flex": (-60.0, 54.0), "wrist_dev": (-17.0, 40.0), "forearm_pron": (-50.0, 70.5),
              "elbow_flex": (30.0, 130.0)}                                           # tools/joint_ranges.py ADL (deg)
TRUNK_LIMIT = {"flex": 20.0, "rot": 25.0, "lat": 5.0}        # TOTAL deg added over the 3 spine joints (two-hand carry:
TRUNK_REASON = "two-hand carry: the closed chain turns with the trunk (~22 deg)"   # the chain turns with the trunk)
W_POST = dict(AP.W_POST)
W_TRUNK = {"flex": 4.0, "rot": 1.2, "lat": 10.0}
WP, WR, WC = 1000.0, 150.0, 10000.0
TOL_MM, TOL_DEG = 2.0, 1.5
READY = ((25.0, 80.0, 0.0), (45.0, 100.0, 20.0), (10.0, 110.0, -20.0), (60.0, 60.0, 0.0))    # shoulder flex, elbow, shoulder rot (deg)
PRE_VIAS = ((0.10, -0.10, 0.10), (0.16, -0.14, 0.14), (0.06, -0.06, 0.08))       # (rise of via 1; dy, dz of via 2 vs the object)
FINGERS4 = ("index", "middle", "ring", "little")
THUMB = {"thumb_cmc_flex": 0.0, "thumb_cmc_abd": -0.3, "thumb_cmc_opp": 0.0, "thumb_mcp_flex": 0.2, "thumb_ip_flex": 0.2}


def _u(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_R(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def palm_pose(side, palm_pt, n_in, f) -> Pose:
    """Wrist pose with the palm centre at palm_pt, the palm facing n_in and the fingers along f."""
    zl = -_u(n_in)
    f = np.asarray(f, float)
    f = _u(f - float(f @ zl) * zl)
    xl = -f if side == "R" else f
    Rm = np.stack([xl, np.cross(zl, xl), zl], 1)
    return Pose(np.asarray(palm_pt, float) - Rm @ PALM[side], Rm)


def hold_rel(half, el_deg=0.0, fz=-0.3, dz=0.0) -> dict:
    """Both wrist poses in the hold frame (origin = the hold centre, x = from the L palm to the R palm, y = forward,
    z = up): palms `half` from the centre on the x axis, raised el_deg about the centre (negative = palms under the
    equator, carrying), fingers along (0, 1, fz), palm points shifted dz."""
    el = math.radians(el_deg)
    out = {}
    for side, sx in (("R", 1.0), ("L", -1.0)):
        p = np.array([sx * half * math.cos(el), 0.0, half * math.sin(el) + dz])
        n_in = np.array([-sx * math.cos(el), 0.0, -math.sin(el)])
        out[side] = palm_pose(side, p, n_in, (0.0, 1.0, fz))
    return out


def hand_shape(hs=0.15, curl_k=1.5, thumb_abd=-0.3, thumb=None) -> dict:
    """Open curved hands (both sides): MCP flexion hs, curl hs * curl_k, thumb beside the palm."""
    q = {}
    th = dict(THUMB, thumb_cmc_abd=thumb_abd, **(thumb or {}))
    for sd in ("R", "L"):
        for f in FINGERS4:
            q[f"{sd}_{f}_mcp_flex"] = hs
            q[f"{sd}_{f}_curl"] = hs * curl_k
        for k_, v in th.items():
            q[f"{sd}_{k_}"] = v
    return q


@dataclass
class Knot:
    """One hold configuration: centre c (world), nominal yaw (deg) of the hold frame about z, rel = {"L": Pose, "R":
    Pose} wrist poses in the hold frame, hand_q (hand joints, both sides), dt (s from the previous knot; None = auto),
    w_yaw (cost per rad of the yaw offset psi; 0 = free yaw), lower = the set-down part (PairMove ends on support)."""
    c: np.ndarray
    rel: dict
    yaw: float = 0.0
    hand_q: dict | None = None
    dt: float | None = None
    w_yaw: float = 0.0
    lower: bool = False
    drop: tuple = ()
    w_spin: float | None = None      # weight (per rad) of each hand's turn about its palm normal; None = rigid (WR)
    soft: bool = False               # a via: its residual does not make the plan infeasible
    buf: float = 0.0                 # extra clearance (m) asked at this knot (vias: room for the tracking lag)


@dataclass
class PairResult:
    ok: bool
    names: list
    Q: np.ndarray                    # (K + 1, n) incl. the start row
    t: np.ndarray                    # (K + 1,) knot times, t[0] = 0
    report: dict
    knots: list = field(default_factory=list)
    lower_from: float | None = None  # time from which the set-down part runs


class _Pair:
    """Both arms' armplan.Model on the shared private model + the bounds of the joint solve."""

    def __init__(self, ctx, obj, held, *, allow=(), ignore=(), margin=None, trunk_limit=None, natural=None,
                 limit_margin_deg=3.0, functional=True, w_post=None, w_trunk=None, relax=True):
        al = tuple(allow) + ((obj,) if obj else ())
        self.MR = AP.Model(ctx, "R", allow=al, ignore=ignore, margin=margin, other_moves=True)
        self.ML = AP.Model(ctx, "L", held=obj if (held and obj) else None, allow=al, ignore=ignore, margin=margin,
                           other_moves=True, held_other=True)
        self.k, self.relax = self.ML.k, relax
        self.na, self.nt = len(ARM), len(TRUNK)
        self.n = 2 * self.na + self.nt + 1
        ML, MR, na, nt = self.ML, self.MR, self.na, self.nt
        self.names = ML.arm + MR.arm + list(TRUNK)
        self.x0 = np.concatenate([ML.q0[:na], MR.q0[:na], ML.q0[na: na + nt], [0.0]])
        lo = np.concatenate([ML.lo[:na], MR.lo[:na], ML.lo[na: na + nt], [-math.pi]])
        hi = np.concatenate([ML.hi[:na], MR.hi[:na], ML.hi[na: na + nt], [math.pi]])
        self.hard_lo, self.hard_hi = lo.copy(), hi.copy()
        mar = math.radians(limit_margin_deg)
        win = dict(AP.NATURAL, **(natural or {}))
        if functional:
            win.update(FUNCTIONAL if functional is True else functional)
        self.bound_src = {}
        for i, n_ in enumerate(self.names[: 2 * na]):
            a, b = lo[i] + mar, hi[i] - mar
            j = n_.split("_", 1)[1]
            if j in win:
                a, b = max(a, math.radians(win[j][0])), min(b, math.radians(win[j][1]))
                self.bound_src[n_] = "functional" if j in FUNCTIONAL else "natural"
            lo[i], hi[i] = min(a, self.x0[i]), max(b, self.x0[i])       # widened to the start (never forces a jump)
        tl = dict(TRUNK_LIMIT, **{k_: v for k_, v in (trunk_limit or {}).items() if k_ != "reason"})
        self.trunk_limit = tl
        self.trunk_reason = (trunk_limit or {}).get("reason", TRUNK_REASON)
        for i, n_ in enumerate(TRUNK):
            ii, ax = 2 * na + i, n_.split("_")[1]
            n_ax = sum(1 for m_ in TRUNK if m_.endswith("_" + ax))
            lim = math.radians(tl[ax]) / n_ax
            lo[ii], hi[ii] = max(lo[ii], self.x0[ii] - lim), min(hi[ii], self.x0[ii] + lim)
            if ax == "flex":                                       # no leaning back to make room for the arms
                lo[ii] = max(lo[ii], min(self.x0[ii], -math.radians(tl.get("flex_back", 3.0)) / n_ax))
        self.lo, self.hi = lo, hi
        wp, wt = dict(W_POST, **(w_post or {})), dict(W_TRUNK, **(w_trunk or {}))
        self.wn = np.array([wp[n_.split("_", 1)[1]] for n_ in ML.arm] + [wp[n_.split("_", 1)[1]] for n_ in MR.arm]
                           + [wt[n_.split("_")[1]] for n_ in TRUNK] + [0.0])
        self.x_nom = self.x0.copy()
        self._hq = None
        self.cL = np.r_[np.arange(0, na), np.arange(2 * na, 2 * na + nt)]
        self.cR = np.r_[np.arange(na, 2 * na), np.arange(2 * na, 2 * na + nt)]

    def set(self, x, hand_q=None):
        na, nt = self.na, self.nt
        if hand_q and hand_q is not self._hq:
            self.k.set_commanded(hand_q)
            self._hq = hand_q
        self.MR.set(np.concatenate([x[na: 2 * na], x[2 * na: 2 * na + nt]]))
        self.ML.set(np.concatenate([x[:na], x[2 * na: 2 * na + nt]]))          # last: the held object rides on L

    def goals(self, kn: Knot, psi):
        Rz = rotz(math.radians(kn.yaw) + psi)
        return {s: (np.asarray(kn.c, float) + Rz @ kn.rel[s].p, Rz @ kn.rel[s].R) for s in ("L", "R")}

    def errs(self, x, kn: Knot):
        """(pos err mm, rot err deg) per side at x."""
        self.set(x, kn.hand_q)
        g, out = self.goals(kn, x[-1]), {}
        for s, M in (("L", self.ML), ("R", self.MR)):
            p, R = M.wrist()
            er = g[s][1].T @ rotvec(R @ g[s][1].T)
            if kn.w_spin is not None:
                er[2] *= kn.w_spin / WR
            out[s] = (1e3 * float(np.linalg.norm(p + R @ PALM[s] - g[s][0] - g[s][1] @ PALM[s])), math.degrees(float(np.linalg.norm(er))))
        return out

    def resid(self, x, kn: Knot, buf=0.0, tr_nom=None):
        na, nt, n = self.na, self.nt, self.n
        nq = na + nt
        self.set(x, kn.hand_q)
        g = self.goals(kn, x[-1])
        z = np.array([0.0, 0.0, 1.0])
        r, J = [], []
        for s, M, cols in (("L", self.ML, self.cL), ("R", self.MR, self.cR)):
            p, R = M.wrist()
            Jp, Jr = M.jac_wrist(nq)
            pg, Rg = g[s]
            a_w = R @ PALM[s]                                      # the position residual is taken at the PALM point, so a
            pg = pg + Rg @ PALM[s]                                 # free spin (w_spin) turns the hand about the palm centre
            Jp = Jp - _skew(a_w) @ Jr
            Jf = np.zeros((3, n))
            Jf[:, cols] = WP * Jp
            Jf[:, -1] = -WP * np.cross(z, pg - np.asarray(kn.c, float))
            r.append(WP * (p + a_w - pg)), J.append(Jf)
            W = (np.array([WR, WR, kn.w_spin])[:, None] * Rg.T) if kn.w_spin is not None else WR * np.eye(3)
            Jf = np.zeros((3, n))                                  # w_spin: the turn about the palm normal (goal z)
            Jf[:, cols] = W @ Jr
            Jf[:, -1] = -W @ z
            r.append(W @ rotvec(R @ Rg.T)), J.append(Jf)
        for M, cols in ((self.ML, self.cL), (self.MR, self.cR)):
            for v, mar, a, b, key, Jg in M.gaps(act=0.02 + kn.buf, nq=nq):
                if key in kn.drop or Jg is None:
                    continue
                h = M.req(key, mar, self.relax) + buf + kn.buf - v
                if h > 0:
                    Jf = np.zeros((1, n))
                    Jf[0, cols] = -WC * Jg
                    r.append(np.array([WC * h])), J.append(Jf)
        w = self.wn.copy()
        w[-1] = kn.w_yaw
        xn = self.x_nom
        if kn.soft and tr_nom is not None:                         # a via is no reason to move the trunk: it rides a
            w[2 * na: 2 * na + nt] = 25.0                          # blend from the start trunk to the goal's trunk
            xn = self.x_nom.copy()
            xn[2 * na: 2 * na + nt] = tr_nom
        r.append(w * (x - xn)), J.append(np.diag(w))
        return np.concatenate(r), np.vstack(J)

    def clear(self, x, kn: Knot):
        """(worst gap - required (m), (key, a, b, gap), {key: least gap}) at x for both arms."""
        self.set(x, kn.hand_q)
        worst, least = (9.0, None), {}
        for sd, M in (("L", self.ML), ("R", self.MR)):
            for v, mar, a, b, key, _ in M.gaps(act=0.06):
                kk = f"{sd}:{key}"
                if kk not in least or v < least[kk][0]:
                    least[kk] = (v, a, b)
                if key in kn.drop:
                    continue
                s_ = v - M.req(key, mar, self.relax)
                if s_ < worst[0]:
                    worst = (s_, (kk, a, b, v))
        return worst[0], worst[1], least

    def trunk_total(self, x):
        """{axis: deg} added over the spine joints vs the start."""
        out = {}
        for i, n_ in enumerate(TRUNK):
            ax = n_.split("_")[1]
            out[ax] = out.get(ax, 0.0) + math.degrees(float(x[2 * self.na + i] - self.x0[2 * self.na + i]))
        return out


def _lm(build, x, lo, hi, iters=40, step=0.25):
    x = np.clip(np.array(x, float), lo, hi)
    r, J = build(x)
    c, lam = float(r @ r), 1e-2
    for _ in range(iters):
        g, H = J.T @ r, J.T @ J
        done = False
        for _try in range(14):
            fr = ~(((x <= lo + 1e-9) & (g > 0)) | ((x >= hi - 1e-9) & (g < 0)))
            dx = np.zeros(len(x))
            Hf = H[np.ix_(fr, fr)]
            dx[fr] = -np.linalg.solve(Hf + lam * (np.diag(np.diag(Hf)) + 1e-6 * np.eye(int(fr.sum()))), g[fr])
            s = float(np.max(np.abs(dx)))
            if s > step:
                dx *= step / s
            xn = np.clip(x + dx, lo, hi)
            rn, Jn = build(xn)
            cn = float(rn @ rn)
            if cn < c:
                done = (c - cn) < 1e-7 * (1 + c) and float(np.max(np.abs(xn - x))) < 1e-5
                x, r, J, c, lam = xn, rn, Jn, cn, max(lam * 0.4, 1e-6)
                break
            lam *= 5.0
        else:
            break
        if done:
            break
    return x, c


def _interp_knots(a: Knot, b: Knot, n: int, soft_mid=False):
    """n - 1 knots strictly between a and b (linear in c / yaw / the rel poses), then b."""
    out = []
    for i in range(1, n):
        u = i / n
        rel = {}
        for s in ("L", "R"):
            rel[s] = Pose((1 - u) * a.rel[s].p + u * b.rel[s].p, AP._slerp(a.rel[s].R, b.rel[s].R, u))
        out.append(replace(b, c=(1 - u) * np.asarray(a.c, float) + u * np.asarray(b.c, float), rel=rel,
                           yaw=(1 - u) * a.yaw + u * b.yaw, dt=None if b.dt is None else b.dt / n, soft=soft_mid or b.soft,
                           buf=max(b.buf, 0.012) if soft_mid else b.buf))
    out.append(replace(b, dt=None if b.dt is None else b.dt / n))
    return out


def start_knot(ctx, P: _Pair, c=None) -> Knot:
    """The commanded configuration as a Knot (rel about c, default the midpoint of the commanded palms)."""
    P.set(P.x0)
    w = {"L": P.ML.wrist(), "R": P.MR.wrist()}
    if c is None:
        c = 0.5 * sum(w[s][0] + w[s][1] @ PALM[s] for s in ("L", "R"))
    return Knot(np.asarray(c, float), {s: Pose(w[s][0] - c, w[s][1]) for s in ("L", "R")})


def plan_pair(ctx, knots, *, obj=None, held=False, allow=(), ignore=(), margin=None, trunk_limit=None, natural=None,
              functional=True, w_post=None, w_trunk=None, w_cont=0.6, smooth=1.5, densify_m=0.05, v_peak=0.45,
              trunk_rate_dps=30.0, joint_rate_dps=160.0, dt_min=0.25, tol_mm=TOL_MM, tol_deg=TOL_DEG, psi_step_deg=25.0,
              iters=40, smooth_iters=5, verbose=False, repair=3, clear_tol_mm=2.0) -> PairResult:
    """Joint closed-chain plan of both arms + trunk through `knots` (Knot list) from the commanded posture.
    held=True: `obj` rides on the L hand in the collision model (as measured now) and may touch the R hand."""
    P = _Pair(ctx, obj, held, allow=allow, ignore=ignore, margin=margin, trunk_limit=trunk_limit, natural=natural,
              functional=functional, w_post=w_post, w_trunk=w_trunk)
    na, nt, n = P.na, P.nt, P.n
    k0 = start_knot(ctx, P, c=None if not knots else None)
    # densify on the palm-centre travel so the spline between knots stays on the closed chain
    dense, prev = [], None
    for kn in knots:
        if prev is not None and densify_m:
            d = float(np.linalg.norm(np.asarray(kn.c, float) - np.asarray(prev.c, float)))
            d = max(d, 0.15 * abs(math.radians(kn.yaw - prev.yaw)),
                    max(float(np.linalg.norm(kn.rel[s].p - prev.rel[s].p)) for s in ("L", "R")))
            dense += _interp_knots(prev, kn, max(1, int(math.ceil(d / densify_m))))
        else:
            dense.append(kn)
        prev = kn
    knots = dense
    K = len(knots)
    wc = np.concatenate([np.full(2 * na, w_cont), np.full(nt, 3.0 * w_cont), [w_cont]])
    X = np.zeros((K, n))
    xp = P.x0.copy()
    lo, hi = P.lo, P.hi
    tr_noms = [None] * K
    def seeds0(xp):
        out = [xp]
        for sf, ef, sr in READY:                                    # the start may be a poor seed (arms hanging under a
            sd = xp.copy()                                          # counter edge): a few "ready" postures, both arms alike
            for o in (0, na):
                sd[o + ARM.index("shoulder_flex")], sd[o + ARM.index("elbow_flex")] = math.radians(sf), math.radians(ef)
                sd[o + ARM.index("shoulder_rot")] = math.radians(sr)
            out.append(np.clip(sd, lo, hi))
        return out
    if any(kn.soft for kn in knots) and not knots[-1].soft:
        # the goal's trunk first: the vias then ride a monotone trunk blend instead of leaning back and forth
        best = None
        for sd in seeds0(xp):
            x, c = _lm(lambda x: P.resid(x, knots[-1]), sd, lo, hi, iters=iters)
            if best is None or c < best[1]:
                best = (x, c)
            e = P.errs(x, knots[-1])
            if max(e["L"][0], e["R"][0]) < tol_mm:
                break
        trg = best[0][2 * na: 2 * na + nt]
        tr_noms = [P.x0[2 * na: 2 * na + nt] + (i + 1) / K * (trg - P.x0[2 * na: 2 * na + nt]) for i in range(K)]
    for i, kn in enumerate(knots):
        def build(x, kn=kn, xp=xp, i=i):
            r, J = P.resid(x, kn, tr_nom=tr_noms[i])
            return np.concatenate([r, wc * (x - xp)]), np.vstack([J, np.diag(wc)])
        lo_i, hi_i = lo.copy(), hi.copy()
        ps = math.radians(psi_step_deg) if i else math.pi
        lo_i[-1], hi_i[-1] = xp[-1] - ps, xp[-1] + ps
        best = None
        seeds = seeds0(xp) if i == 0 else [xp]
        for sd in seeds:
            x, c = _lm(build, sd, lo_i, hi_i, iters=iters)
            if best is None or c < best[1]:
                best = (x, c)
            e = P.errs(x, kn)
            if max(e["L"][0], e["R"][0]) < tol_mm and max(e["L"][1], e["R"][1]) < tol_deg:
                break
        X[i] = xp = best[0]
    if smooth > 0 and K > 1:
        def build_all(xf):
            Xn = xf.reshape(K, n)
            rs, Js = [], []
            for i, kn in enumerate(knots):
                r, J = P.resid(Xn[i], kn, tr_nom=tr_noms[i])
                Jf = np.zeros((len(r), K * n))
                Jf[:, i * n: (i + 1) * n] = J
                rs.append(r), Js.append(Jf)
            seq = [P.x0] + [Xn[i] for i in range(K)]
            for a in range(1, K):                                   # second differences (the start row is fixed)
                rs.append(smooth * (seq[a - 1] - 2 * seq[a] + seq[a + 1]))
                Jf = np.zeros((n, K * n))
                for off, cf in ((-1, 1.0), (0, -2.0), (1, 1.0)):
                    i = a + off - 1
                    if i >= 0:
                        Jf[:, i * n: (i + 1) * n] += smooth * cf * np.eye(n)
                Js.append(Jf)
            return np.concatenate(rs), np.vstack(Js)
        xf, _ = _lm(build_all, X.reshape(-1), np.tile(lo, K), np.tile(hi, K), iters=smooth_iters, step=0.1)
        X = xf.reshape(K, n)
    # ---- report per knot ----
    rep = {"knots": [], "ok": True, "why": [], "trunk_limit": P.trunk_limit, "trunk_reason": P.trunk_reason}
    for i, kn in enumerate(knots):
        e = P.errs(X[i], kn)
        s_, w_, _ = P.clear(X[i], kn)
        tt = P.trunk_total(X[i])
        bad = max(e["L"][0], e["R"][0]) > tol_mm or max(e["L"][1], e["R"][1]) > tol_deg or s_ < -0.002
        row = {"k": i, "errL_mm": round(e["L"][0], 2), "errR_mm": round(e["R"][0], 2), "rotL_deg": round(e["L"][1], 2),
               "rotR_deg": round(e["R"][1], 2), "psi_deg": round(math.degrees(X[i, -1]), 1),
               "trunk_deg": {a: round(v, 1) for a, v in tt.items()}, "clear_mm": round(1e3 * s_, 1),
               "worst": None if w_ is None else (w_[0], w_[1], w_[2], round(1e3 * w_[3], 1)), "ok": not bad}
        row["soft"] = kn.soft
        if bad and not kn.soft:
            rep["ok"] = False
            at = [(P.names[j], "lo" if X[i, j] <= lo[j] + 1e-6 else "hi", round(math.degrees(X[i, j]), 1),
                   P.bound_src.get(P.names[j], "trunk limit" if j >= 2 * na else "model"))
                  for j in range(2 * na + nt) if X[i, j] <= lo[j] + 1e-6 or X[i, j] >= hi[j] - 1e-6]
            rep["why"].append({"k": i, "c": [round(float(v), 3) for v in kn.c], "errL_mm": row["errL_mm"],
                               "errR_mm": row["errR_mm"], "on_bound": at, "worst_pair": row["worst"]})
        rep["knots"].append(row)
    # ---- times ----
    names = P.names + sorted({k_ for kn in knots for k_ in (kn.hand_q or {})})
    hq0 = commanded(ctx, names[2 * na + nt:])
    Q = np.zeros((K + 1, len(names)))
    Q[0, : 2 * na + nt] = P.x0[:-1]
    Q[0, 2 * na + nt:] = [hq0[n_] for n_ in names[2 * na + nt:]]
    for i, kn in enumerate(knots):
        Q[i + 1, : 2 * na + nt] = X[i, :-1]
        Q[i + 1, 2 * na + nt:] = [(kn.hand_q or {}).get(n_, Q[i, 2 * na + nt + j]) for j, n_ in enumerate(names[2 * na + nt:])]
    palms = []
    for i in range(K + 1):
        P.set(np.r_[Q[i, : 2 * na + nt], 0.0])
        palms.append(np.concatenate([M.wrist()[0] + M.wrist()[1] @ PALM[s] for s, M in (("L", P.ML), ("R", P.MR))]))
    dts = []
    for i in range(K):
        d = max(float(np.linalg.norm(palms[i + 1][:3] - palms[i][:3])), float(np.linalg.norm(palms[i + 1][3:] - palms[i][3:])))
        dq = float(np.max(np.abs(Q[i + 1, : 2 * na + nt] - Q[i, : 2 * na + nt])))
        auto = max(1.3 * d / v_peak, 1.3 * math.degrees(dq) / joint_rate_dps, 0.08)
        dts.append(float(knots[i].dt) if knots[i].dt is not None else auto)
    tot = sum(dts)
    if tot < dt_min:
        dts = [d * dt_min / tot for d in dts]
    t = np.concatenate([[0.0], np.cumsum(dts)])
    from scipy.interpolate import CubicSpline
    scale = 1.0
    for _ in range(4):                                             # stretch until the sampled rates are inside
        sp = CubicSpline(t * scale, Q, axis=0, bc_type="clamped")
        ts = np.linspace(0.0, t[-1] * scale, max(40, int(t[-1] * scale * 30)))
        S = sp(ts)
        Rt = []
        for row in S:
            P.set(np.r_[row[: 2 * na + nt], 0.0])
            Rt.append(P.ML.trunk_rel())
        dt_s = float(ts[1] - ts[0])
        tr = max([math.degrees(float(np.linalg.norm(rotvec(Rt[i + 1] @ Rt[i].T)))) / dt_s for i in range(len(Rt) - 1)] or [0.0])
        jr = math.degrees(float(np.max(np.abs(np.diff(S[:, : 2 * na], axis=0))))) / dt_s
        f = max(tr / trunk_rate_dps, jr / joint_rate_dps)
        if f <= 1.02:
            break
        scale *= min(f, 3.0)
    t = t * scale
    # ---- the spline between knots: closed-chain deviation, clearance ----
    sp = CubicSpline(t, Q, axis=0, bc_type="clamped")
    ts = np.linspace(0.0, t[-1], max(40, 6 * K))
    dev_mm, dev_deg, cl = 0.0, 0.0, (9.0, None)
    allk = [k0] + knots
    viol = set()
    for tt_ in ts:
        row = sp(tt_)
        i = int(np.clip(np.searchsorted(t, tt_, side="right") - 1, 0, K - 1))
        kn = allk[i + 1]
        P.set(np.r_[row[: 2 * na + nt], 0.0], kn.hand_q)
        dev_i = dev_r = 0.0
        if held:
            (pl, Rl), (pr, Rr) = P.ML.wrist(), P.MR.wrist()
            a, b = kn.rel["L"], kn.rel["R"]
            dev_i = 1e3 * float(np.linalg.norm(Rl.T @ (pr - pl) - a.R.T @ (b.p - a.p)))
            dev_r = math.degrees(float(np.linalg.norm(rotvec((Rl.T @ Rr) @ (a.R.T @ b.R).T))))
            dev_mm, dev_deg = max(dev_mm, dev_i), max(dev_deg, dev_r)
        s_, w_, _ = P.clear(np.r_[row[: 2 * na + nt], 0.0], kn)
        if s_ < cl[0]:
            cl = (s_, w_, float(tt_))
        if s_ < -1e-3 * clear_tol_mm or (held and (dev_i > 3.0 or dev_r > 1.5)):
            viol.add(i)
    if viol and repair > 0 and K < 40:
        # the spline leaves the clear set between knots: split those segments (a knot on the straight hold line, solved
        # with the same hinges) and plan again
        new = []
        for i, kn in enumerate(knots):
            new += _interp_knots(allk[i], kn, 2, soft_mid=not held) if i in viol else [kn]
        kw = dict(obj=obj, held=held, allow=allow, ignore=ignore, margin=margin, trunk_limit=trunk_limit, natural=natural,
                  functional=functional, w_post=w_post, w_trunk=w_trunk, w_cont=w_cont, smooth=smooth, densify_m=0.0,
                  v_peak=v_peak, trunk_rate_dps=trunk_rate_dps, joint_rate_dps=joint_rate_dps, dt_min=dt_min, tol_mm=tol_mm,
                  tol_deg=tol_deg, psi_step_deg=psi_step_deg, iters=iters, smooth_iters=smooth_iters, verbose=verbose, clear_tol_mm=clear_tol_mm)
        P.k.sync(ctx.obs["mj_qpos"])
        res = plan_pair(ctx, new, repair=repair - 1, **kw)
        res.report["repairs"] = res.report.get("repairs", 0) + 1
        return res
    rep.update({"T": float(t[-1]), "trunk_rate_dps": round(tr, 1), "joint_rate_dps": round(jr, 1),
                "time_scale": round(scale, 2), "rigid_dev_mm": round(dev_mm, 2), "rigid_dev_deg": round(dev_deg, 2),
                "path_clear_mm": round(1e3 * cl[0], 1), "path_worst": cl[1], "path_worst_t": cl[2] if cl[1] else None,
                "trunk_total_deg": {a: round(v, 1) for a, v in P.trunk_total(X[-1]).items()},
                "max_err_mm": max([max(r_["errL_mm"], r_["errR_mm"]) for r_ in rep["knots"] if not r_["soft"]] or [0.0])})
    if held and dev_mm > 6.0:
        rep["ok"] = False
        rep["why"].append({"rigid_dev_mm": rep["rigid_dev_mm"], "note": "closed chain opens between knots: densify"})
    low = [i for i, kn in enumerate(knots) if kn.lower]
    res = PairResult(bool(rep["ok"]), names, Q, t, rep, knots, float(t[low[0]]) if low else None)
    if verbose:
        print(table(rep))
    P.k.sync(ctx.obs["mj_qpos"])
    return res


def table(rep, tag=""):
    ks = rep["knots"]
    out = [f"[pair {tag}] ok {rep['ok']} K {len(ks)} T {rep['T']:.2f}s (x{rep['time_scale']}) max err {rep['max_err_mm']} mm "
           f"rigid dev {rep['rigid_dev_mm']} mm / {rep['rigid_dev_deg']} deg  path clear {rep['path_clear_mm']} mm "
           f"{rep['path_worst']}  trunk {rep['trunk_rate_dps']} deg/s total {rep['trunk_total_deg']}  joints {rep['joint_rate_dps']} deg/s"]
    for r in ks:
        if not r["ok"] or r is ks[-1]:
            out.append(f"   k{r['k']}: L {r['errL_mm']} mm {r['rotL_deg']} deg  R {r['errR_mm']} mm {r['rotR_deg']} deg  psi {r['psi_deg']} "
                       f"trunk {r['trunk_deg']} clear {r['clear_mm']} {r['worst']}")
    for w in rep["why"]:
        out.append(f"   why: {w}")
    return "\n".join(out)


def _cmd_palms(ctx):
    """({side: commanded wrist Pose}, {side: commanded palm point}) on the private model."""
    k = getattr(ctx, "_armplan_kin", None)
    if k is None:
        k = ctx._armplan_kin = AP.Kin(ctx.info)
    k.sync(ctx.obs["mj_qpos"])
    tg = np.asarray(ctx.cmd.targets, float)
    k.set_commanded(tg if np.any(tg) else np.asarray(ctx.obs["targets"], float))
    w = {s: Pose(np.asarray(k.wrist(s).p, float).copy(), np.asarray(k.wrist(s).R, float).copy()) for s in ("L", "R")}
    k.sync(ctx.obs["mj_qpos"])
    return w, {s: w[s].p + w[s].R @ PALM[s] for s in ("L", "R")}


# ---- obs helpers ---------------------------------------------------------------------------------------------------
def obj_pose(ctx, obj):
    i = list(ctx.info["object_names"]).index(obj)
    return np.asarray(ctx.obs["obj_pos"][i], float).copy(), quat_R(ctx.obs["obj_quat"][i])


def obj_vel(ctx, obj):
    i = list(ctx.info["object_names"]).index(obj)
    v = np.asarray(ctx.obs["obj_vel"][i], float)
    return v[:3].copy(), v[3:6].copy()


def hand_force(ctx, side, obj):
    """(summed force N of the side's hand links on obj, force-weighted contact point or None)."""
    S = _SN[side] + "Hand"
    tot, pt = 0.0, np.zeros(3)
    for c in ctx.obs["contacts"]:
        a, b = c["a"], c["b"]
        if (a.startswith(S) and b == obj) or (b.startswith(S) and a == obj):
            f = float(c["force"])
            tot += f
            pt += f * np.asarray(c["point"], float)
    return tot, (pt / tot if tot > 1e-6 else None)


def support_force(ctx, obj, links=None):
    """Summed force on obj from everything that is not the body (table, drawer, other objects)."""
    links = links if links is not None else set(ctx.info.get("link_names") or ())
    tot = 0.0
    for c in ctx.obs["contacts"]:
        a, b = c["a"], c["b"]
        o = b if a == obj else (a if b == obj else None)
        if o is not None and o not in links and not o.startswith(("LeftHand", "RightHand")):
            tot += float(c["force"])
    return tot


def carry_knots(ctx, obj, centres, *, yaws=None, w_yaw=0.0, dts=None, lower_last=0, hand_q=None, center_off=(0, 0, 0)):
    """Knots that carry obj (as the COMMANDED hands hold it now) through `centres` (world positions of the object's
    hold centre = its origin + R_obj @ center_off). yaws: nominal turn (deg) of the hold about z per knot (default 0);
    w_yaw 0 = the solver picks the turn. lower_last: the last n knots are the set-down part."""
    k = getattr(ctx, "_armplan_kin", None)
    if k is None:
        k = ctx._armplan_kin = AP.Kin(ctx.info)
    k.sync(ctx.obs["mj_qpos"])
    tg = np.asarray(ctx.cmd.targets, float)
    k.set_commanded(tg if np.any(tg) else np.asarray(ctx.obs["targets"], float))
    po, Ro = obj_pose(ctx, obj)
    c0 = po + Ro @ np.asarray(center_off, float)
    rel = {}
    for s in ("L", "R"):
        w = k.wrist(s)
        rel[s] = Pose(np.asarray(w.p, float) - c0, np.asarray(w.R, float).copy())
    k.sync(ctx.obs["mj_qpos"])
    n = len(centres)
    out = []
    for i, c in enumerate(centres):
        out.append(Knot(np.asarray(c, float), rel, 0.0 if yaws is None else float(yaws[i]), hand_q,
                        None if dts is None else dts[i], w_yaw if not isinstance(w_yaw, (list, tuple)) else w_yaw[i],
                        lower=i >= n - lower_last, drop=("held-static", "held-objects") if i >= n - lower_last else ()))
    return out


# ---- run time ------------------------------------------------------------------------------------------------------
class PairMove(Skill):
    """Both arms + trunk along a plan_pair result (clamped cubic spline in time), with the reactive hold when
    hold=True (see the module docstring). plan: PairResult or plan(ctx) -> PairResult (planned when the step starts).

    hold parameters: F_hold (N per hand; default from mass_kg: safety * m g / (2 mu), inside [F_min, F_max]),
    ki (m / (N s)) squeeze integral gain, u_max (m per hand), kb balance gain, kf follower gain (1 / s),
    slip_v (m / s) / slip_d (m) reflex thresholds. quality: F_L, F_R, u, slip_mm, slip_events, support."""
    name = "pair_move"

    def __init__(self, plan, *, obj=None, hold=False, F_hold=None, mass_kg=None, mu=0.5, safety=2.0, F_min=4.0,
                 F_max=45.0, ki=0.0025, u_max=0.03, u_rate=0.04, u_touch=0.03, kb=0.0004, b_max=0.015, kf=3.0, kf_leak=3.0, f_max_m=0.015,
                 f_max_rad=0.2, slip_v=0.03, slip_d=0.004, stiff=1.5, effort=1.0, squeeze_wait_s=2.5,
                 support_frac=0.5, k_c=4.0, c_max=0.06, c_tol=0.004, c_wait_s=1.5, k_al=0.0, al_tol=0.006, al_wait_s=2.0, F_light=1.2, center_off=(0, 0, 0), lead="L", name=None, timeout_s=None,
                 allow_fail=False, on_plan=None, min_clear_mm=-6.0):
        self.plan, self.obj, self.hold = plan, obj, bool(hold)
        self.F_hold, self.mass_kg, self.mu, self.safety, self.F_min, self.F_max = F_hold, mass_kg, mu, safety, F_min, F_max
        self.ki, self.u_max, self.u_rate, self.kb, self.b_max, self.u_touch = ki, u_max, u_rate, kb, b_max, u_touch
        self.kf, self.kf_leak, self.f_max_m, self.f_max_rad = kf, kf_leak, f_max_m, f_max_rad
        self.slip_v, self.slip_d, self.stiff, self.effort = slip_v, slip_d, stiff, effort
        self.squeeze_wait_s, self.support_frac = squeeze_wait_s, support_frac
        self.k_c, self.c_max, self.c_tol, self.c_wait_s = k_c, c_max, c_tol, c_wait_s
        self.k_al, self.al_tol, self.al_wait_s, self.F_light = k_al, al_tol, al_wait_s, F_light
        self.center_off, self.lead = np.asarray(center_off, float), lead
        self.claims = ("R_arm", "R_hand", "L_arm", "L_hand", "trunk")
        self.timeout_s = timeout_s
        self.allow_fail, self.on_plan, self.min_clear_mm = allow_fail, on_plan, min_clear_mm
        self.quality = {}
        if name:
            self.name = name

    # -- helpers --
    def _kin(self, ctx):
        k = getattr(ctx, "_armplan_kin", None)
        if k is None:
            k = ctx._armplan_kin = AP.Kin(ctx.info)
        return k

    def _hands(self, ctx):
        """Measured wrist (p, R), palm point and the arm Jacobian (6 x 9) per side, on the private model at obs."""
        import mujoco
        k = self._kin(ctx)
        k.sync(ctx.obs["mj_qpos"])
        out = {}
        jp, jr = np.zeros((3, k.m.nv)), np.zeros((3, k.m.nv))
        for s in ("L", "R"):
            b = k.m.body(f"{_SN[s]}Hand").id
            p, R = k.d.xpos[b].copy(), k.d.xmat[b].reshape(3, 3).copy()
            mujoco.mj_jacBody(k.m, k.d, jp, jr, b)
            dadr = [k.dadr[k.index[f"{s}_{j}"]] for j in ARM]
            out[s] = (p, R, p + R @ PALM[s], np.vstack([jp[:, dadr], jr[:, dadr]]))
        return out

    def start(self, ctx):
        from scipy.interpolate import CubicSpline
        res = self.plan(ctx) if callable(self.plan) else self.plan
        self.res = res
        if self.on_plan is not None:
            self.on_plan(ctx, res)
        ctx.mark(skill=self.name, event="plan", ok=res.ok, T=round(float(res.t[-1]), 2), max_err_mm=res.report.get("max_err_mm"),
                 rigid_dev_mm=res.report.get("rigid_dev_mm"), path_clear_mm=res.report.get("path_clear_mm"),
                 trunk_rate=res.report.get("trunk_rate_dps"), why=str(res.report.get("why"))[:400])
        self.refused = None
        pc = res.report.get("path_clear_mm")
        if self.min_clear_mm is not None and pc is not None and pc < self.min_clear_mm:
            self.refused = f"plan refused: path clearance {pc} mm < {self.min_clear_mm} ({res.report.get('path_worst')})"
            ctx.mark(skill=self.name, event="failed", note=self.refused)
            res = PairResult(False, res.names, np.stack([res.Q[0], res.Q[0]]), np.array([0.0, 0.1]), res.report)
        self.names = list(res.names)
        self.sp = CubicSpline(res.t, res.Q, axis=0, bc_type="clamped")
        self.T, self.s, self.t0 = float(res.t[-1]), 0.0, ctx.t
        if self.timeout_s is not None:
            self.timeout_s = max(float(self.timeout_s), self.T + 8.0)
        self.u, self.b, self.cf = 0.0, 0.0, np.zeros(6)
        self.rel0, self.slip, self.slip_max, self.slip_events = None, {"L": 0.0, "R": 0.0}, 0.0, 0
        self.slow_until, self.prev_palm, self.vf = -1.0, None, {"L": 0.0, "R": 0.0}
        self.wait0, self.done_t, self.lifted, self.slip_ref = ctx.t, None, False, 0.0
        self.cc, self.centred, self.o_nom, self.aligned, self.al_t0 = np.zeros(3), False, None, False, None
        self.failed = None
        if self.hold:
            m = self.mass_kg
            if m is None:
                try:
                    m = float(ctx.info["constants"]["objects"][self.obj]["mass"])
                except Exception:                                   # noqa: BLE001
                    m = 0.5
            self.m = m
            F = self.F_hold if self.F_hold is not None else self.safety * m * 9.81 / (2.0 * self.mu)
            self.F0 = self.Ft = float(np.clip(F, self.F_min, self.F_max))
            self.links = set(ctx.info.get("link_names") or ())
            self.idx = {s: [self.names.index(f"{s}_{j}") for j in ARM] for s in ("L", "R")}

    def _sense(self, ctx):
        H = self._hands(ctx)
        FL, ptL = hand_force(ctx, "L", self.obj)
        FR, ptR = hand_force(ctx, "R", self.obj)
        po, Ro = obj_pose(ctx, self.obj)
        vo, wo = obj_vel(ctx, self.obj)
        return H, FL, FR, po, Ro, vo, wo, ptL, ptR

    def step(self, ctx):
        dt = ctx.dt
        if self.refused:
            return Status.FAILED
        ctx.cmd.stiff("R_arm", self.stiff), ctx.cmd.stiff("L_arm", self.stiff)
        for s in ("L", "R"):
            grip_effort(ctx, s, self.effort)
        if not self.hold:
            self.s = min(self.T, self.s + dt)
            write(ctx, dict(zip(self.names, (float(v) for v in self.sp(self.s)))))
            return Status.DONE if self.s >= self.T else Status.RUNNING
        H, FL, FR, po, Ro, vo, wo, ptL, ptR = self._sense(ctx)
        Fm = min(FL, FR)
        sup = support_force(ctx, self.obj, self.links)
        axis = _u(H["R"][2] - H["L"][2])                                  # from the L palm to the R palm
        # --- slip: object velocity vs palm velocity at the palm point, and the palm point's travel on the object ---
        rate = 1.0
        if self.rel0 is not None:
            for s in ("L", "R"):
                pp = H[s][2]
                if self.prev_palm is not None:
                    v_palm = (pp - self.prev_palm[s]) / dt
                    v_rel = vo + np.cross(wo, pp - po) - v_palm
                    v_t = v_rel - axis * float(axis @ v_rel)
                    self.vf[s] = 0.7 * self.vf[s] + 0.3 * float(np.linalg.norm(v_t))
                d_o = Ro.T @ (pp - po) - self.rel0[s][2]                  # travel on the object, without the part along
                a_o = Ro.T @ axis                                         # the squeeze axis (pad compression)
                self.slip[s] = float(np.linalg.norm(d_o - a_o * float(a_o @ d_o)))
            self.slip_max = max(self.slip_max, self.slip["L"], self.slip["R"])
            worst_v = max(self.vf.values())
            d_now = max(self.slip.values())
            if (worst_v > self.slip_v or d_now > self.slip_ref + self.slip_d) and ctx.t > self.slow_until:
                self.slip_events += 1
                self.slip_ref = d_now                                     # re-armed: the next event needs slip_d more
                self.Ft = min(self.F_max, self.Ft * 1.25 + 1.0)
                self.slow_until = ctx.t + 0.3
                ctx.mark(skill=self.name, event="slip", v=round(worst_v, 3), d_mm=round(1e3 * max(self.slip.values()), 1),
                         Ft=round(self.Ft, 1))
            if ctx.t < self.slow_until:
                rate = 0.4
        self.prev_palm = {s: H[s][2].copy() for s in ("L", "R")}
        # --- squeeze (integral on the weaker hand) and balance (third-body push) ---
        # --- centre: before the squeeze, both palms are servoed to where the MEASURED object is (the reach ends open
        # loop: arm sag and the balance shift leave the hands 2-3 cm short, and an off-centre squeeze pitches a box) ---
        if self.rel0 is None and not self.centred:
            if self.o_nom is None:
                _, plc = _cmd_palms(ctx)
                self.o_nom = 0.5 * (plc["L"] + plc["R"]) - (po + Ro @ self.center_off)
            e_c = (po + Ro @ self.center_off + self.o_nom) - 0.5 * (H["L"][2] + H["R"][2])
            if max(FL, FR) > 1.0:                                         # touching already: only the free directions
                e_c = e_c - axis * float(axis @ e_c)
            self.cc = self.cc + self.k_c * e_c * dt
            n_c = float(np.linalg.norm(self.cc))
            if n_c > self.c_max:
                self.cc *= self.c_max / n_c
            if float(np.linalg.norm(e_c)) < self.c_tol or ctx.t - self.wait0 > self.c_wait_s or self.k_c <= 0:
                self.centred = True
                self.wait0 = ctx.t
                ctx.mark(skill=self.name, event="centred", e_mm=round(1e3 * float(np.linalg.norm(e_c)), 1),
                         cc_mm=[round(1e3 * float(v), 1) for v in self.cc])
        # --- align: at a light touch, slide both palms until the MEASURED contact centroids straddle the object's centre
        # (a flat hand touches with the heel of the palm, 3-5 cm behind the palm point: a box squeezed there pitches) ---
        Ft = self.Ft
        if self.rel0 is None and self.centred and not self.aligned:
            Ft = self.F_light
            if self.al_t0 is None:
                self.al_t0 = ctx.t
            if Fm > 0.3 and ptL is not None and ptR is not None:
                hdir = _u(np.cross([0.0, 0.0, 1.0], axis))
                e_h = float(hdir @ (po + Ro @ self.center_off - 0.5 * (ptL + ptR)))
                self.cc = self.cc + self.k_al * hdir * e_h * dt
                if abs(e_h) < self.al_tol:
                    self.aligned = True
            if self.aligned or ctx.t - self.al_t0 > self.al_wait_s or self.k_al <= 0:
                self.aligned = True
                self.wait0 = ctx.t
                ctx.mark(skill=self.name, event="aligned", cc_mm=[round(1e3 * float(v), 1) for v in self.cc],
                         wait_s=round(ctx.t - self.al_t0, 2), F_L=round(FL, 1), F_R=round(FR, 1))
        du = 0.0 if not self.centred else self.u_touch if Fm < 0.3 else float(np.clip(self.ki * (Ft - Fm), -self.u_rate, self.u_rate))
        self.u = float(np.clip(self.u + du * dt, -0.01, self.u_max))                # closes at u_touch until both hands touch
        if self.rel0 is not None and abs(FL - FR) > 0.25 * self.Ft:
            self.b = float(np.clip(self.b + self.kb * (FL - FR) * dt, -self.b_max, self.b_max))
        # --- the path waits for the squeeze, then runs; the grasp relation is captured when the squeeze is there ---
        if self.rel0 is None:
            if self.centred and self.aligned and (Fm >= 0.7 * self.Ft or ctx.t - self.wait0 > self.squeeze_wait_s):
                if Fm < 0.3 * self.Ft:
                    self.failed = f"no squeeze: F_L {FL:.1f} F_R {FR:.1f} goal {self.Ft:.1f}"
                self.rel0 = {s: (Ro.T @ (H[s][0] - po), Ro.T @ H[s][1], Ro.T @ (H[s][2] - po)) for s in ("L", "R")}
                self.z0 = float(po[2])
                ctx.mark(skill=self.name, event="squeezed", F_L=round(FL, 1), F_R=round(FR, 1), u_mm=round(1e3 * self.u, 1),
                         wait_s=round(ctx.t - self.wait0, 2))
            rate = 0.0
        elif Fm < 0.35 * self.Ft:
            rate = min(rate, 0.3)                                         # grip is going: slow down, let the loop catch up
        if self.failed and not self.allow_fail:
            ctx.mark(skill=self.name, event="failed", note=self.failed)
            return Status.FAILED
        self.s = min(self.T, self.s + rate * dt)
        q = np.asarray(self.sp(self.s), float).copy()
        if sup < 0.2 * self.m * 9.81 and self.rel0 is not None and po[2] > self.z0 + 0.01:
            self.lifted = True
        # --- follower: the R wrist where the measured object puts it (not along the squeeze axis) ---
        fol = "R" if self.lead == "L" else "L"
        if self.rel0 is not None:
            p_des = po + Ro @ self.rel0[fol][0]
            R_des = Ro @ self.rel0[fol][1]
            e_p = p_des - H[fol][0]
            e_p = e_p - axis * float(axis @ e_p)
            e_r = rotvec(R_des @ H[fol][1].T)
            self.cf[:3] += (self.kf * e_p - self.kf_leak * self.cf[:3]) * dt      # leaky: a slip at the LEAD palm looks the
            self.cf[3:] += (self.kf * e_r - self.kf_leak * self.cf[3:]) * dt      # same and must not wind the follower up
            n_p, n_r = float(np.linalg.norm(self.cf[:3])), float(np.linalg.norm(self.cf[3:]))
            if n_p > self.f_max_m:
                self.cf[:3] *= self.f_max_m / n_p
            if n_r > self.f_max_rad:
                self.cf[3:] *= self.f_max_rad / n_r
        for s, sgn in (("L", 1.0), ("R", -1.0)):
            d6 = np.zeros(6)
            d6[:3] = axis * (sgn * self.u - self.b) + self.cc
            if s == fol:
                d6 += self.cf
            J = H[s][3]
            dq = J.T @ np.linalg.solve(J @ J.T + (0.03 ** 2) * np.eye(6), d6)
            q[self.idx[s]] += dq
        write(ctx, dict(zip(self.names, (float(v) for v in q))))
        self.quality = {"F_L": round(FL, 2), "F_R": round(FR, 2), "Ft": round(self.Ft, 1), "u_mm": round(1e3 * self.u, 1),
                        "b_mm": round(1e3 * self.b, 1), "slip_mm": round(1e3 * self.slip_max, 1),
                        "slip_events": self.slip_events, "support_N": round(sup, 1), "s": round(self.s, 2),
                        "cf_mm": round(1e3 * float(np.linalg.norm(self.cf[:3])), 1)}
        if int(round(ctx.t / dt)) % 6 == 0:
            ctx.mark(skill=self.name, event="hold", **self.quality)
        # --- set-down: in the lower part, end when a support carries the object ---
        lf = self.res.lower_from
        if self.lifted and lf is not None and self.s >= lf and sup >= self.support_frac * self.m * 9.81:
            ctx.mark(skill=self.name, event="set_down", support_N=round(sup, 1), s=round(self.s, 2), z=round(float(po[2]), 4))
            return Status.DONE
        if self.s >= self.T:
            if self.done_t is None:
                self.done_t = ctx.t
            if lf is None or ctx.t - self.done_t > 0.3:
                return Status.DONE
        return Status.RUNNING


def pick_carry_place(obj, goal, *, half, el_deg=0.0, fz=-0.3, dz=0.0, center_off=(0, 0, 0), open_m=0.035, gap_m=0.006,
                     lift_m=0.14, hs=0.15, hand_q=None, yaw=None, w_yaw=0.0, via=None, plan_kw=None, hold_kw=None,
                     pre=None, lane="pair", tag="pp", retreat_up=0.06, on_plan=None, w_spin=8.0, home_step=False, via_buf=0.02, thumb=None):
    """Three Steps (reach + close, squeeze + lift + carry + set down, open + retreat) that move obj with both hands.
    goal: world position of the hold centre at the set-down (callable(ctx) allowed). half: palm-to-centre distance at
    contact. yaw: nominal hold axis yaw deg at the pick (None = free: the solver picks it; w_yaw then 0).
    via: extra carry centres between lift and goal (list or callable(ctx, c0, goal))."""
    from hoigenbench.skills.executor import Step
    plan_kw, hold_kw = dict(plan_kw or {}), dict(hold_kw or {})
    # thumb (12-05, opt-in): thumb joint overrides for both shapes, e.g. {"thumb_cmc_flex": 0.25} keeps the CMC
    # flexion off its -3 deg stop (tools/joint_ranges.py flags the default 0.0 over a whole carry)
    hq = hand_q or hand_shape(hs, thumb=thumb)
    hq_open = hand_shape(max(0.0, hs - 0.1), thumb=thumb)
    st = {}

    def centre(ctx):
        po, Ro = obj_pose(ctx, obj)
        return po + Ro @ np.asarray(center_off, float)

    def note(ctx, res, nm):
        st[nm] = res.report
        if on_plan is not None:
            on_plan(ctx, nm, res)

    def reach(ctx):
        c = centre(ctx)
        wy = w_yaw if yaw is not None else 0.0
        y0 = 0.0 if yaw is None else (yaw(ctx) if callable(yaw) else yaw)
        st["yaw_nom"] = y0
        tail = [Knot(c, hold_rel(half + open_m, el_deg, fz, dz), y0, hq_open, w_yaw=wy, w_spin=w_spin),
                Knot(c, hold_rel(half + gap_m, el_deg, fz, dz), y0, hq, w_yaw=wy, w_spin=w_spin, dt=0.5)]
        if pre is not None:
            cands = [list(pre(ctx, c))]
        else:
            # vias: (1) the hands rise close to the body to above the object's level (clear of a counter edge), palms as
            # far apart as they hang; (2) above and before the object. A few heights are tried in order.
            w, pl = _cmd_palms(ctx)
            m0 = 0.5 * (pl["L"] + pl["R"])
            h0 = 0.5 * float(np.linalg.norm(pl["R"] - pl["L"]))
            cands = []
            for up, dy, dz_ in PRE_VIAS:
                c1 = np.array([0.6 * m0[0] + 0.4 * c[0], m0[1] + 0.04, max(m0[2], c[2] + up)])
                h1 = max(half + open_m + 0.03, 0.75 * h0)
                cands.append([Knot(c1, hold_rel(h1, el_deg, fz, dz), y0, hq_open, w_yaw=wy, w_spin=0.0, soft=True, buf=via_buf),
                              Knot(c + np.array([0.0, dy, dz_]), hold_rel(half + open_m + 0.03, el_deg, fz, dz), y0, hq_open,
                                   w_yaw=wy, w_spin=w_spin, soft=True, buf=via_buf)])
            w0 = w
            st["hang"] = Knot(m0, {s_: Pose(w0[s_].p - m0, w0[s_].R) for s_ in ("L", "R")}, 0.0,
                              commanded(ctx, list(hq)), w_yaw=300.0)
            st["via1"] = (m0, h0)
        best = None
        for pk in cands:
            res = plan_pair(ctx, pk + tail, obj=obj, held=False, **plan_kw)
            sc = (res.report["max_err_mm"] <= TOL_MM, min(res.report["path_clear_mm"], 0.0))
            if best is None or sc > best[0]:
                best = (sc, res)
            if res.ok and res.report["path_clear_mm"] >= -2.0:
                break
        res = best[1]
        note(ctx, res, "reach")
        return res

    def carry(ctx):
        c0 = centre(ctx)
        g = np.asarray(goal(ctx) if callable(goal) else goal, float)
        mid = list(via(ctx, c0, g)) if callable(via) else list(via or [])
        top = max(c0[2], g[2]) + lift_m
        cs = [c0 + np.array([0, 0, lift_m])] + (mid if mid else [np.array([g[0], g[1], top])])
        cs += [np.array([g[0], g[1], g[2] + 0.04]), g + np.array([0, 0, -0.008])]
        ks = carry_knots(ctx, obj, cs, w_yaw=w_yaw if yaw is not None else 0.0, lower_last=1, hand_q=hq, center_off=center_off)
        res = plan_pair(ctx, ks, obj=obj, held=True, **plan_kw)
        note(ctx, res, "carry")
        return res

    def release(ctx):
        k = getattr(ctx, "_armplan_kin")
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        w = {s: k.wrist(s) for s in ("L", "R")}
        k.sync(ctx.obs["mj_qpos"])
        pl = {s: np.asarray(w[s].p, float) + np.asarray(w[s].R, float) @ PALM[s] for s in ("L", "R")}
        c = 0.5 * (pl["L"] + pl["R"])
        ax = _u(pl["R"] - pl["L"])
        rel0 = {s: Pose(np.asarray(w[s].p, float) - c, np.asarray(w[s].R, float)) for s in ("L", "R")}
        rel1 = {s: Pose(rel0[s].p + (1.0 if s == "R" else -1.0) * ax * open_m, rel0[s].R) for s in ("L", "R")}
        ks = [Knot(c, rel1, 0.0, hq_open, w_yaw=200.0, dt=0.5),
              Knot(c + np.array([0, -0.03, retreat_up]), rel1, 0.0, hq_open, w_yaw=200.0)]
        res = plan_pair(ctx, ks, obj=obj, held=False, **plan_kw)
        note(ctx, res, "release")
        return res

    def home(ctx):
        w, pl = _cmd_palms(ctx)
        c = 0.5 * (pl["L"] + pl["R"])
        hk = st["hang"]
        m0, h0 = st["via1"]
        c1 = np.array([0.6 * m0[0] + 0.4 * c[0], m0[1] + 0.04, max(m0[2], c[2] + 0.02)])
        ks = [Knot(c + np.array([0.0, -0.10, 0.04]), hold_rel(half + open_m + 0.03, el_deg, fz, dz), 0.0, hq_open, w_spin=w_spin, soft=True, buf=via_buf),
              Knot(c1, hold_rel(max(half + open_m + 0.03, 0.75 * h0), el_deg, fz, dz), 0.0, hq_open, w_spin=0.0, soft=True, buf=via_buf), hk]
        res = plan_pair(ctx, ks, obj=obj, held=False, **plan_kw)
        note(ctx, res, "home")
        return res

    extra = [Step(f"{tag}_home", PairMove(home, name=f"{tag}_home", stiff=1.0, effort=0.3, timeout_s=14.0, min_clear_mm=None), lane=lane)] if home_step else []
    return [Step(f"{tag}_reach", PairMove(reach, name=f"{tag}_reach", timeout_s=12.0), lane=lane),
            Step(f"{tag}_carry", PairMove(carry, obj=obj, hold=True, center_off=center_off, name=f"{tag}_carry",
                                          timeout_s=25.0, **hold_kw), lane=lane),
            Step(f"{tag}_release", PairMove(release, name=f"{tag}_release", timeout_s=8.0), lane=lane)] + extra, st
