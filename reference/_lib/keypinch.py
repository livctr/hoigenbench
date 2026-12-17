"""Key (lateral) pinch: the thumb pad on the RADIAL SIDE of the index's middle (or proximal) phalanx,
the pinch line ACROSS the hand; a turn is forearm pronation / supination.

Why (measured): PinchShape / PulpShape pinch along the hand's LONG axis (thumb -> index (-0.94, -0.04,
0.33) in the wrist frame). Pinching the faces of a thumb-turn tab, a key bow or a card that way lays the forearm
sideways along the door, and the quarter turn is then not a forearm roll (start and end never both reachable). People
hold such things in a lateral pinch (Feix 16): the index flexed so that its middle phalanx lies across the forearm's
line, the other fingers curled under it as a backing, the thumb pad pressing the thin object onto the phalanx's side.
The object's plane then contains the forearm's line: rolling the forearm turns the object about that line.

KeyShape = one posture per aperture w (m of free gap between the thumb pad's surface and the phalanx's side surface =
the object's thickness there). The INDEX is the anvil: its posture is solved once and does not change with w; only the
thumb moves (so the pinch frame is fixed in the hand over the whole close / squeeze / open). Thumb joints stay inside
the hand v3 windows: CMC joints keep NATURAL_FRAC of their range clear of each end (PinchShape in_range="natural"),
MCP / IP inside skills.hand.THUMB_WINDOWS["pad"] (-9..30 / -15..45 deg) and END_MARGIN inside the joint range.

    from _lib import keypinch as KP
    ks = KP.KeyShape.of(ctx, "R", couple=-0.018, oblique_deg=8)   # see KeyShape.__init__ for the options
    c, u, a = ks.frame(w)                               # wrist frame: pinch point (mid-gap, on the phalanx's side),
                                                        #   unit thumb -> index, unit ROLL AXIS (forearm line, distal)
    l = ks.line()                                       # unit index phalanx direction (toward the fingertip)
    P = ks.wrist(c_w, u_w, a_w, t, lever=0.008)         # wrist Pose: pinch point at c_w (a point of the turn's axis),
                                                        #   pinch axis u_w (object face normal), roll axis a_w (the axis)
    q = ks.q(w)                                         # hand targets; w > thickness t: open; w < t: squeeze
                                                        #   (w down to -W_SQUEEZE is extrapolated: a force target)
    knots, rows = KP.roll_knots(ctx, "R", P, pivot, axis, (15, 30, ...), ks.q(t), ko)   # IK knots of a roll-turn
    Step("pinch", KP.KeyHold("R", ks, obj, "k", t=t, F_goal=8.0), lane="RH")            # needs the index ON the face first
    Step("turn", FH.JointPath("R", knots, T, claims=("R_arm",), until=...), lane="R", when=<blackboard "k_held">)

`couple` (m along the phalanx, + toward the fingertip): the thumb pad's centre this far from the index contact point
along the phalanx. For a TURN the two contacts must straddle the turn's axis (the squeeze is then itself the torque:
F x arm); wrist(..., lever=) puts the index contact `lever` m off the axis and the thumb at lever + couple. Which side:
the index must push the object the way it turns (right hand, supination = clockwise seen from the forearm: index
contact toward the fingertip, lever > 0, thumb toward the knuckle, couple < 0). Plan the knots PAST the wanted angle
(the object lags the hand: 14-19 deg at 0.22 N m, 8 N) and end the turn on the object's own angle (until=).
Opt-in: nothing uses this file unless a plan imports it.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.hand import END_MARGIN_DEG, THUMB_WINDOWS
from hoigenbench.skills.kin import Pose

from . import edgepinch as EP
from . import finehand as FH

_SN = {"R": "RightHand", "L": "LeftHand"}
_TH = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
_IX = ("index_mcp_flex", "index_curl")
_D = math.radians


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def _seg_pts(c, a, hl, n=5):
    return c[None, :] + np.linspace(-hl, hl, n)[:, None] * a[None, :]


class KeyShape:
    """Lateral pinch postures by aperture. See the module docstring. Read-outs: w_real (the grid's true gaps), fit_mm
    (per grid aperture: thumb surface point error), report() (joint values deg + margins, axis_deg = angle between the
    roll axis and the forearm's line)."""
    GRID = np.array([0.0, 0.002, 0.004, 0.007, 0.011, 0.016, 0.022, 0.03, 0.04])
    W_SQUEEZE = 0.012            # q(w) extrapolates this far below 0 (squeeze targets; clipped to the joint bounds)
    NATURAL_FRAC = 0.10          # thumb CMC joints: this fraction of the range kept clear of each end
    WINDOW_IN = 3.0              # deg: thumb MCP / IP planned this far inside the pad window's ends (a loaded joint gives ~1 deg)
    INDEX_MCP = (10.0, 80.0)     # deg: the index MCP's bounds (flexed, not at its end)
    INDEX_CURL = (10.0, 150.0)   # deg of the curl channel
    TUCK = (1.35, 1.7)           # rad: middle / ring / little MCP flexion and curl (the fist backing the index)

    @classmethod
    def of(cls, ctx, side: str, phalanx: str = "middle", couple: float = 0.0, turn: bool = True, along: float = 0.0,
           w_ref: float = 0.004, index=None, tuck=None, oblique_deg: float = 0.0) -> "KeyShape":
        key = f"kp_keyshape_{side}_{phalanx}_{couple:.4f}_{int(turn)}_{along:.2f}_{w_ref:.4f}_{index}_{tuck}_{oblique_deg:.1f}"
        if key not in ctx.blackboard:
            ctx.blackboard[key] = cls(ctx, side, phalanx, couple, turn, along, w_ref, index, tuck, oblique_deg)
        return ctx.blackboard[key]

    def __init__(self, ctx, side: str, phalanx: str = "middle", couple: float = 0.0, turn: bool = True,
                 along: float = 0.0, w_ref: float = 0.004, index=None, tuck=None, oblique_deg: float = 0.0):
        """phalanx: which index phalanx is the anvil. couple: see the module docstring. turn: prefer the phalanx
        ACROSS the roll axis (the finger then lies parallel to the plate / door the object is mounted on; False: the
        index posture nearest the seed MCP 55 / curl 70 deg).
        along: the index contact point along the phalanx's capsule, -1 (proximal end) .. 1 (distal end).
        index: (mcp_flex rad, curl rad) to pin the index instead of solving it. tuck: (mcp rad, curl rad) of the other
        three fingers. oblique_deg: the contact turned about the phalanx from its radial side toward its palmar side
        (the pinch axis is then that far from normal to the forearm's line: report()["axis_deg"]; the forearm leaves the
        object's plane by it at a neutral wrist. Use it to centre the wrist's deviation over a turn when the forearm
        cannot lie on the turn's axis, e.g. an elbow that cannot come down to the height of a low lock)."""
        from scipy.optimize import least_squares
        self.oblique = math.radians(float(oblique_deg))
        self.ctx, self.side, self.fingers = ctx, side, 1
        self.phalanx, self.couple, self.turn, self.along = phalanx, float(couple), bool(turn), float(along)
        self.tuck = tuple(self.TUCK if tuck is None else tuck)
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        k = ctx.kin
        self._body = {"middle": "Index3", "proximal": "Index2"}[phalanx]
        self._setup()
        lo, hi = [], []
        win = THUMB_WINDOWS["pad"]
        for v in _TH + _IX:
            i = k.index[f"{side}_{v}"]
            jl, jh = max(float(k.jlo[i]), float(k.alo[i])), min(float(k.jhi[i]), float(k.ahi[i]))
            if "cmc" in v:
                mg = self.NATURAL_FRAC * (jh - jl)
                a, b = jl + mg, jh - mg
            elif v in win:
                a, b = max(jl + _D(END_MARGIN_DEG), _D(win[v][0] + self.WINDOW_IN)), min(jh - _D(END_MARGIN_DEG), _D(win[v][1] - self.WINDOW_IN))
            else:
                r = self.INDEX_MCP if v == "index_mcp_flex" else self.INDEX_CURL
                a, b = max(jl, _D(r[0])), min(jh, _D(r[1]))
            lo.append(a)
            hi.append(b)
        self._lo, self._hi = np.array(lo), np.array(hi)
        rel = ctx.hands[side].relaxed()
        x0 = np.array([rel.get(f"{side}_{v}", 0.0) for v in _TH + _IX])
        x0[5:] = (_D(55.0), _D(70.0)) if index is None else index
        if index is not None:
            self._lo[5:], self._hi[5:] = np.minimum(self._lo[5:], x0[5:]), np.maximum(self._hi[5:], x0[5:])
        x0 = np.clip(x0, self._lo + 1e-6, self._hi - 1e-6)
        self._x0, self._span = x0, _D(20.0)

        def res(xv, w, xi=None, prev=None):
            x = xv if xi is None else np.r_[xv, xi]
            g = self._geo(x)
            e = list(1e3 * (g["Ts"] - (g["I"] - g["u"] * w + g["l"] * self.couple)))        # mm
            e += list(8.0 * (g["tn"] - g["u"]))                                             # the pad faces the phalanx
            e += list(2e3 * np.maximum(0.0, g["pen"]))                                      # thumb links out of the index
            if xi is None and self.turn:
                a = _unit(g["fa"] - (g["fa"] @ g["u"]) * g["u"])
                e += [6.0 * float(g["l"] @ a)]             # the phalanx across the roll axis (parallel to the mounting face)
            e += list(0.15 * (x[:len(xv)] - x0[:len(xv)]) / self._span)
            if prev is not None:
                e += list(0.3 * (xv - prev) / self._span)
            return np.asarray(e, float)

        def solve(w, xi, seeds, prev=None):
            n = 5 if xi is not None else 7
            best = None
            for s in seeds:
                r = least_squares(res, np.clip(s[:n], self._lo[:n] + 1e-6, self._hi[:n] - 1e-6), args=(w, xi, prev),
                                  bounds=(self._lo[:n], self._hi[:n]), diff_step=1e-3, max_nfev=120)
                if best is None or r.cost < best.cost:
                    best = r
            return best.x
        rng = np.random.default_rng(0)
        seeds = [x0] + [self._lo + rng.random(7) * (self._hi - self._lo) for _ in range(6)]
        if index is None:
            xr = solve(float(w_ref), None, seeds)
        else:
            xr = np.r_[solve(float(w_ref), x0[5:], seeds), x0[5:]]
        self.x_index = xr[5:].copy()
        i_ref = int(np.argmin(np.abs(self.GRID - w_ref)))
        xs = {}
        for order in (range(i_ref, len(self.GRID)), range(i_ref - 1, -1, -1)):   # outward from w_ref: each seeds the next
            prev = xr[:5]
            for i in order:
                prev = solve(float(self.GRID[i]), self.x_index, [prev], prev=prev)
                xs[i] = prev
        self.xs = np.array([np.r_[xs[i], self.x_index] for i in range(len(self.GRID))])
        gs = [self._geo(x) for x in self.xs]
        self.w_real = np.array([float((g["I"] - g["Ts"]) @ g["u"]) for g in gs])
        self.fit_mm = np.array([1e3 * float(np.linalg.norm(g["Ts"] - (g["I"] - g["u"] * w + g["l"] * self.couple)))
                                for g, w in zip(gs, self.GRID)])
        k.sync(self.q0)

    # ---- geometry ----------------------------------------------------------------------------------------------------
    def _setup(self):
        """Model constants: the anvil capsule and the thumb pad's surface offset (the policy's private kinematic model)."""
        k, s = self.ctx.kin, _SN[self.side]
        m, mj = k.m, k.mj
        bid = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n)   # noqa: E731
        caps = lambda b: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE]   # noqa: E731
        self._g_anvil = caps(bid(s + self._body))[0]
        self._g_index = [g for n in ("Index1", "Index2", "Index3", "Index4") for g in caps(bid(s + n))]
        self._g_thumb = [g for n in ("Thumb2", "Thumb3") for g in caps(bid(s + n))]
        self._r_anvil, self._hl_anvil = float(m.geom_size[self._g_anvil][0]), float(m.geom_size[self._g_anvil][1])
        pad = bid(s + "Thumb3_pad")
        self._pad_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == pad]
        self._sgn = None

    def _q(self, x) -> dict:
        s = self.side
        q = {f"{s}_{n}": float(v) for n, v in zip(_TH + _IX, x)}
        q[f"{s}_index_mcp_abd"] = 0.0
        for f in ("middle", "ring", "little"):
            q[f"{s}_{f}_mcp_flex"], q[f"{s}_{f}_curl"], q[f"{s}_{f}_mcp_abd"] = self.tuck[0], self.tuck[1], 0.0
        return q

    def _geo(self, x) -> dict:
        """Wrist-frame geometry of shape variables x: I (index contact point on the phalanx's radial side surface), u
        (unit thumb -> index = into that surface), l (phalanx direction toward the fingertip), Ts (thumb pad surface
        point), tn (thumb pad outward normal), fa (forearm line, unit, pointing distally), pen (thumb-link / index-link
        overlaps, m)."""
        k, s = self.ctx.kin, _SN[self.side]
        m, d = k.m, k.d
        k.sync(self.q0)
        k.set_commanded(self._q(x))
        k.mj.mj_kinematics(m, d)
        W = k.wrist(self.side)
        loc = lambda p: W.R.T @ (np.asarray(p, float) - W.p)   # noqa: E731
        rot = lambda v: W.R.T @ np.asarray(v, float)   # noqa: E731
        ax = lambda g: np.asarray(d.geom_xmat[g], float).reshape(3, 3)[:, 2]   # noqa: E731
        ga = self._g_anvil
        l = rot(ax(ga))
        prox = loc(k.body_pose(s + self._body).p)
        nxt = loc(k.body_pose(s + {"Index3": "Index4", "Index2": "Index3"}[self._body]).p)
        if l @ (nxt - prox) < 0:
            l = -l
        # radial = the phalanx's own flexion axis (the body axis nearest the ulnar -> radial line across the knuckles:
        # that line itself is ~13 deg oblique to the forearm, which would cone the forearm about the turn's axis)
        kn = loc(k.body_pose(s + "Index2").p) - loc(k.body_pose(s + "Pinky2").p)
        Rb = W.R.T @ np.asarray(k.body_pose(s + self._body).R, float)
        j = int(np.argmax(np.abs(Rb.T @ kn)))
        rad = Rb[:, j] * (1.0 if Rb[:, j] @ kn >= 0 else -1.0)
        rad = _unit(rad - (rad @ l) * l)
        if self.oblique:                           # the contact turned about the phalanx from its radial side toward its palmar side
            pal = loc(k.body_pose(s + "Index4_pad").p) - loc(k.body_pose(s + "Index4").p)
            pal = np.cross(l, rad) * (1.0 if np.cross(l, rad) @ pal >= 0 else -1.0)
            rad = _unit(math.cos(self.oblique) * rad + math.sin(self.oblique) * pal)
        gc = loc(d.geom_xpos[ga])
        I = gc + l * (self.along * self._hl_anvil) + rad * self._r_anvil
        P = k.body_pose(s + "Thumb3_pad")
        if self._sgn is None:                      # the pad disc's normal is the pad body's z; outward = away from the bone
            gb = self._g_thumb[-1]
            off = (P.p - d.geom_xpos[gb]) - ((P.p - d.geom_xpos[gb]) @ ax(gb)) * ax(gb)
            self._sgn = 1.0 if float(P.R[:, 2] @ off) >= 0 else -1.0
            self._pad_off = max(self._sgn * float(m.geom_pos[g][2]) + float(m.geom_size[g][0]) for g in self._pad_geoms)
        tn = rot(self._sgn * P.R[:, 2])
        Ts = loc(P.p) + tn * self._pad_off
        pen = []
        for gt in self._g_thumb:
            A = _seg_pts(loc(d.geom_xpos[gt]), rot(ax(gt)), float(m.geom_size[gt][1]))
            for gi in self._g_index:
                B = _seg_pts(loc(d.geom_xpos[gi]), rot(ax(gi)), float(m.geom_size[gi][1]))
                dmin = float(np.min(np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)))
                pen.append(float(m.geom_size[gt][0] + m.geom_size[gi][0]) - 0.001 - dmin)
        return {"I": I, "u": -rad, "l": l, "Ts": Ts, "tn": tn, "fa": np.array([-1.0, 0.0, 0.0]),
                "pen": np.array(pen), "T": loc(P.p)}

    # ---- the PinchShape-style interface --------------------------------------------------------------------------------
    def x(self, w: float) -> np.ndarray:
        w = float(w)
        wr, xs = self.w_real, self.xs
        if w < wr[0]:                              # squeeze targets: extrapolated along the last closing direction
            w = max(w, wr[0] - self.W_SQUEEZE)
            x = xs[0] + (xs[0] - xs[1]) * (wr[0] - w) / max(wr[1] - wr[0], 1e-6)
            return np.clip(x, self._lo, self._hi)
        w = min(w, wr[-1])
        return np.array([np.interp(w, wr, xs[:, j]) for j in range(xs.shape[1])])

    def q(self, w: float, fingers: int | None = None) -> dict:
        """Hand targets with a free gap w between the thumb pad and the phalanx's side (the index does not move)."""
        return self._q(self.x(w))

    def frame(self, w: float = 0.0):
        """(pinch point, unit thumb -> index, unit roll axis) in the wrist frame. The pinch point is mid-gap at the
        index contact (w / 2 off the phalanx's surface); the roll axis is the forearm's line (pointing distally) made
        normal to the pinch axis: the object's turn axis (a key's shaft, a tab's spindle) goes along it."""
        g = self._geo(self.x(w))
        self.ctx.kin.sync(self.q0)
        a = g["fa"] - (g["fa"] @ g["u"]) * g["u"]
        return g["I"] - g["u"] * (0.5 * w), g["u"], _unit(a)

    def line(self, w: float = 0.0) -> np.ndarray:
        """Unit direction of the anvil phalanx toward the fingertip (wrist frame)."""
        g = self._geo(self.x(w))
        self.ctx.kin.sync(self.q0)
        return g["l"]

    def wrist(self, c, u, a, w: float, lever: float = 0.0) -> Pose:
        """Wrist pose (world): the pinch point at c, thumb -> index along u, roll axis along a (made normal to u).
        lever (m): the INDEX contact shifted this far along the phalanx (+ toward the fingertip) off c, i.e. c is the
        point of the object's turn axis and the index presses `lever` from it (the thumb at lever + couple)."""
        cl, ul, al = self.frame(w)
        ll = self.line(w)
        u = _unit(u)
        a = _unit(np.asarray(a, float) - (np.asarray(a, float) @ u) * u)
        A = np.stack([ul, al, np.cross(ul, al)], 1)
        B = np.stack([u, a, np.cross(u, a)], 1)
        R = B @ A.T
        return Pose(np.asarray(c, float) - R @ (cl - ll * lever), R)

    def report(self, w: float = 0.0) -> dict:
        """Joint values (deg) with the margin to the nearer end of the joint's own range, the fit and the roll axis'
        angle to the forearm's line (axis_deg; 0 = a turn is pure pronation / supination; the wrist takes up the rest),
        line_deg = the phalanx's angle to the plane normal to the roll axis (0 = the finger lies parallel to the
        surface the object is mounted on)."""
        k, x = self.ctx.kin, self.x(w)
        out = {}
        for v, val in zip(_TH + _IX, x):
            i = k.index[f"{self.side}_{v}"]
            jl, jh = max(float(k.jlo[i]), float(k.alo[i])), min(float(k.jhi[i]), float(k.ahi[i]))
            out[v] = (round(math.degrees(val), 1), round(math.degrees(min(val - jl, jh - val)), 1))
        g = self._geo(x)
        k.sync(self.q0)
        out["axis_deg"] = round(math.degrees(math.asin(min(1.0, abs(float(g["u"] @ g["fa"]))))), 1)
        a = _unit(g["fa"] - (g["fa"] @ g["u"]) * g["u"])
        out["line_deg"] = round(math.degrees(math.asin(min(1.0, abs(float(g["l"] @ a))))), 1)
        out["gap_mm"] = round(1e3 * float((g["I"] - g["Ts"]) @ g["u"]), 2)
        out["normal_deg"] = round(math.degrees(math.acos(float(np.clip(g["tn"] @ g["u"], -1, 1)))), 1)
        out["pen_mm"] = round(1e3 * float(np.max(g["pen"])), 2)
        return out


# ---- roll-turn -----------------------------------------------------------------------------------------------------------
def roll_pose(P: Pose, pivot, axis, deg: float, back: float = 0.0) -> Pose:
    """P turned rigidly by deg about the object's axis through pivot (the pinch point stays where it is on the axis),
    then moved `back` m against the axis."""
    ax = _unit(axis)
    Rt = FH.rot_about(ax, math.radians(deg))
    pv = np.asarray(pivot, float)
    return Pose(pv + Rt @ (np.asarray(P.p, float) - pv) - ax * back, Rt @ np.asarray(P.R, float))


def arm_row(ctx, side: str, q: dict) -> dict:
    """Forearm / wrist values of an arm target dict (deg) and the least margin to their range ends."""
    k, out, mg = ctx.kin, {}, 1e9
    for j in ("forearm_pron", "wrist_flex", "wrist_dev"):
        n = f"{side}_{j}"
        if n in q and n in k.index:
            i = k.index[n]
            out[j] = round(math.degrees(q[n]), 1)
            mg = min(mg, math.degrees(min(q[n] - float(k.jlo[i]), float(k.jhi[i]) - q[n])))
    out["margin"] = round(mg, 1)
    return out


def roll_knots(ctx, side: str, P: Pose, pivot, axis, degs, hand_q: dict, ko, seed=None, iters: int = 100,
               arm_only: bool = True, **kw):
    """IK knots of a roll-turn: the grasp's wrist pose P turned about the object's axis by each of degs, warm-started
    along the list (one posture branch). -> ([q dict], [row dict(deg, err_mm, err_deg, forearm_pron, wrist_flex,
    wrist_dev, margin)]). arm_only: the knots carry no hand joints (run them with claims=(f"{side}_arm",) while a
    KeyHold owns the hand). kw -> kin.solve (trunk=True, margin_deg=...)."""
    hm = ctx.hands[side]
    knots, rows, q = [], [], seed
    for dg in degs:
        sol = FH.solve(ctx, side, roll_pose(P, pivot, axis, dg), hand_q, ko, seed=q, iters=iters, restarts=q is None, **kw)
        q = FH.arm_q(sol, side, hand_q)
        s = sol.summary()
        rows.append(dict(deg=dg, err_mm=round(s["pos_err_final_mm"], 1), err_deg=round(s["rot_err_final_deg"], 1),
                         **arm_row(ctx, side, q)))
        knots.append({n: v for n, v in q.items() if n not in hm.lo} if arm_only else dict(q))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return knots, rows


class KeyHold(EP.PinchHold):
    """EP.PinchHold on a KeyShape: the thumb closes from w_open onto an object of thickness t resting against the
    index's side, then holds F_goal N per side (dw/dt = -k (F_goal - min(thumb, index))); the squeeze target may go
    `deep` m below the thickness. Thumb / index efforts are commanded every tick (an uncommanded hand falls back to
    0.1); the tucked fingers at `e_rest`. blackboard[key + "_open"] opens it (sets key + "_released")."""
    name = "key_hold"

    def __init__(self, side, shape: KeyShape, obj, key, *, t: float, w_open=None, deep: float = 0.01, F_goal=5.0,
                 effort: float = 1.0, e_rest: float = 0.3, **kw):
        w_open = float(t) + 0.012 if w_open is None else w_open
        super().__init__(side, shape, obj, key, w_open=w_open, w_min=max(float(t) - deep, -shape.W_SQUEEZE),
                         F_goal=F_goal, **kw)
        self.effort, self.e_rest = float(effort), float(e_rest)

    def _efforts(self, ctx):                      # called by EP.PinchHold.step every tick
        for f in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{self.side}_{f}", self.effort if f in ("thumb", "index") else self.e_rest)
