"""flatpinch: palm-up flat pad pinch of a thin flat piece at a free edge (2026-11-21).

Plan-local (NOT the core library); reads only info / obs / ctx.kin (no simulator state, hooks, welds).

Why: a thumb-on-top pinch of a thin piece needs the fingers UNDER it. pickplace.PinchShape is a hook (pinch axis in the
palm plane: index DIP 34-42 mm under the piece) and edgepinch.FlatPinchShape (MCP 73 deg, straight fingers) puts the
metacarpals ~75 deg steep, out of the seated arm's reach. The human way to take a sheet off
a desk edge is the PALM-UP pinch: forearm supinated, fingers nearly straight and side by side under the edge (depth
one finger thickness), the opposed thumb pressing down on top onto the index / middle pads. The pinch axis is then
NORMAL to the palm, the hand lies flat in the piece's plane and the forearm comes in level, so the wrist is where a
seated arm reaches.

    from _lib import flatpinch as FP
    fp = FP.edge_pinch(ctx, "R", "napkin", c, n, d, floor_z=0.740)     # plan-time scan -> dict (poses, posture, ...)
    steps = FP.pinch_lift_steps(ctx, "R", "napkin", fp, key="nap")     # approach + slide under + close + lift + hold

PalmPinchShape is a drop-in shape for edgepinch.EdgeGrip / PinchHold (q(w, fingers), frame(w), w_real); plan_edge also
takes pickplace.PinchShape (shape=PP.PinchShape.of(ctx, "R")) for a free edge (thumb-up hook).

STATUS (2026-11-21): the FREE-EDGE pinch LIFTS a piece.
  * staple_papers stack (1 mm, 11 g, near edge 25 mm over the desk edge), the hook PinchShape through
    plan_edge(close_frame=True, hits=True), pinch 10 mm in from the edge, thumb-first seat, FlatHold F_goal 2:
    held at 1.1 / 1.1 N, lifted 5 cm with the table force 0 (thumb 2.7-4.4 N, fingers 2.8-4.5 N), set back, released;
    the task's own rubric fires E1 'Stack grasped' + E2 'Stack lifted'; audit OK; re-run bit-identical.
    Gap: the index fingertip rests on the table's front edge (~6 N) all through the
    grasp, so the stack is pinched by the thumb + MIDDLE pad.
  * card (wallet_card_cash, 15 mm overhang) NOT held: reach-limited (forearm pronation / wrist / shoulder at their
    limits at y = -7 mm, IK 7-14 mm) and the index / middle tips hit the table front edge (5-20 N).
  * plate rim thumb-under (PalmPinchShape) and napkin: unchanged from the first version (not reworked).
Later (2026-11-21): the PALM-DOWN, THUMB-UNDER pinch takes a piece off a desk edge.
  * plan_edge(n=(0,0,-1), shape=PP.PinchShape (hook), tilts=(50,65,80), headings=(-45,-30), close_frame=True,
    hits=True, hand_table_m=-0.004, g_thumb=0.008, g_fing=0.022, level=True): the hand comes over the edge palm
    down, the thumb waits under the overhang in front of the desk edge, the long fingers land on top; as the hook
    closes, the index DRAGS the piece ~3 cm off the edge onto the thumb (what people do with a card), then pinches.
    All arm joints mid-range, plan IK 0 mm (the thumb-on-top hook was at the pronation / wrist limits, IK 7-14 mm).
  * wallet_card_cash card (0.76 mm, 15 mm overhang): held thumb 2.0 N / index + middle 1.9 N, lifted 52-67 mm,
    table force 0, rubric E2 'Card lifted', audit OK, bit-identical re-run; official + three held-out starts all lift.
  * staple_papers stack: lifted with the fingers on TOP (nothing rests on the desk edge any more), E1 + E2.
  * level=True (level_pads): middle MCP bias so index AND middle load (the kit's grasp wants >= 2 long fingers).
  * NOT solved: the set-down / release of a thumb-under pinch (the piece rides on the thumb; set_off / set_gap are
    only a low drop), and the plate rim (279 g: a 0.32 Nm moment, needs a deep or two-handed rim grip).
Earlier: papers held 9 s without a lift; plan IK was always deterministic (the restart seeds are a fixed list),
a run-to-run difference was a code change; the force loop saturated because the shape cannot close below w_real[0].
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.kin import Pose

from . import finehand as FH
from . import pickplace as PP

_VARS = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex", "f_mcp_flex", "f_curl")
# natural windows: thumb MCP / IP kept small (the pad, not the nail, on the piece; no hyper-flexed thumb), fingers
# nearly straight (MCP 0-0.9, curl 0.1-0.8)
_LO = np.array([0.0, -0.3, 0.2, 0.0, 0.0, 0.0, 0.1])
_HI = np.array([1.4, 1.0, 1.5, 0.7, 0.7, 1.2, 1.1])
_X0 = np.array([0.9, 0.3, 1.0, 0.25, 0.2, 0.6, 0.45])


class PalmPinchShape:
    """Thumb pad pressing toward the palm onto the index (+ middle) pads, fingers nearly straight: one posture per
    aperture, solved on the private kinematic copy, cached per side (PalmPinchShape.of). Ring / little follow the
    index slightly more flexed (others='follow') or are tucked (others='tuck')."""
    GRID = np.array([0.002, 0.004, 0.006, 0.009, 0.013, 0.018, 0.025, 0.034, 0.045, 0.058])

    @classmethod
    def of(cls, ctx, side, fingers=2, others="follow"):
        key = f"fp_palmshape_{side}_{fingers}_{others}"
        if key not in ctx.blackboard:
            ctx.blackboard[key] = cls(ctx, side, fingers, others)
        return ctx.blackboard[key]

    def __init__(self, ctx, side, fingers=2, others="follow"):
        from scipy.optimize import minimize
        self.side, self.ctx, self.nf, self.others = side, ctx, fingers, others
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        xs, prev = [], _X0.copy()
        span = _HI - _LO
        for w in self.GRID:
            def cost(x, w=w, prev=prev):
                T, F, tn, fn, m, npal = self._fk(x)
                d = F - T
                n = float(np.linalg.norm(d))
                u = d / (n + 1e-9)
                return (400.0 * (n - w) ** 2 + 0.3 * (1 - tn @ u) + 0.3 * (1 + fn @ u)
                        + 1.0 * float(u @ m) ** 2 + 0.3 * (1 + float(u @ npal))
                        + 0.02 * float(np.sum(((x - _X0) / span) ** 2))
                        + 0.05 * float(np.sum(((x - prev) / span) ** 2)))
            r = minimize(cost, prev, bounds=list(zip(_LO, _HI)), method="L-BFGS-B", options={"maxiter": 300})
            xs.append(r.x)
            prev = r.x
        self.xs = np.array(xs)
        info = [self._fk(x) for x in self.xs]
        self.w_real = np.array([float(np.linalg.norm(f[1] - f[0])) for f in info])
        o = np.argsort(self.w_real)
        self.xs, self.w_real = self.xs[o], self.w_real[o]
        self.flat_deg = np.array([math.degrees(math.asin(min(1.0, abs(float(
            ((f[1] - f[0]) / np.linalg.norm(f[1] - f[0])) @ f[4]))))) for f in (info[i] for i in o)])
        ctx.kin.sync(self.q0)

    def _q(self, x, fingers=None):
        s, nf = self.side, (self.nf if fingers is None else fingers)
        q = {f"{s}_{n}": float(v) for n, v in zip(_VARS[:5], x[:5])}
        for i, f in enumerate(PP._FING):
            if i < nf:
                mcp, curl = float(x[5]), float(x[6])
            elif self.others == "follow":
                mcp, curl = float(x[5]) + 0.12 * (i - nf + 1), float(x[6]) + 0.12 * (i - nf + 1)
            else:
                mcp, curl = 1.35, 1.7
            q[f"{s}_{f}_mcp_flex"], q[f"{s}_{f}_curl"], q[f"{s}_{f}_mcp_abd"] = mcp, curl, 0.0
        return q

    def _fk(self, x):
        k, s = self.ctx.kin, PP._SN[self.side]
        k.sync(self.q0)
        k.set_commanded(self._q(x))
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        loc = lambda p: W.R.T @ (np.asarray(p, float) - W.p)
        T, T3 = loc(k.body_pose(s + "Thumb3_pad").p), loc(k.body_pose(s + "Thumb3").p)
        pads = [loc(k.body_pose(s + f + "4_pad").p) for f in ("Index", "Middle")[:max(1, min(2, self.nf))]]
        dists = [loc(k.body_pose(s + f + "4").p) for f in ("Index", "Middle")[:max(1, min(2, self.nf))]]
        F, F4 = np.mean(pads, 0), np.mean(dists, 0)
        mk = loc(k.body_pose(s + "Middle1").p)
        m = mk / (np.linalg.norm(mk) + 1e-9)
        pal = 0.5 * (loc(k.body_pose(s + "_pad_thenar").p) + loc(k.body_pose(s + "_pad_hypothenar").p))
        npal = pal - (pal @ m) * m
        tn, fn = T - T3, F - F4
        return (T, F, tn / (np.linalg.norm(tn) + 1e-9), fn / (np.linalg.norm(fn) + 1e-9), m,
                npal / (np.linalg.norm(npal) + 1e-9))

    def x(self, w):
        w = float(np.clip(w, self.w_real[0], self.w_real[-1]))
        return np.array([np.interp(w, self.w_real, self.xs[:, j]) for j in range(self.xs.shape[1])])

    def q(self, w, fingers=None):
        return self._q(self.x(w), fingers)

    def frame(self, w):
        """(centre between the pads, unit thumb -> fingers, unit hand heading (wrist -> middle knuckle, normal to u)) in
        the wrist frame at aperture w: a 'heading' then says where the hand points, so a level heading = a level hand."""
        x = self.x(w)
        T, F = self._fk(x)[:2]
        k, s = self.ctx.kin, PP._SN[self.side]
        W = k.wrist(self.side)
        a = W.R.T @ (k.body_pose(s + "Middle1").p - W.p)        # the hand's long axis (wrist -> middle knuckle)
        k.sync(self.q0)
        u = (F - T) / np.linalg.norm(F - T)
        a = a - (a @ u) * u
        return 0.5 * (T + F), u, a / np.linalg.norm(a)


# ---------------------------------------------------------------------------------------------------------------
# plan-time geometry: wrist pose, hand clearance, scan over approach headings / tilts
# ---------------------------------------------------------------------------------------------------------------
def wrist_pose(shape, w, c, u, a) -> Pose:
    """Wrist pose with the pinch centre at c, thumb -> fingers along u (world), finger heading along a (made normal
    to u)."""
    cl, ul, al = shape.frame(w)
    u = FH.unit(u)
    a = FH.unit(np.asarray(a, float) - float(np.dot(a, u)) * u)
    A = np.stack([ul, al, np.cross(ul, al)], 1)
    B = np.stack([u, a, np.cross(u, a)], 1)
    R = B @ A.T
    return Pose(np.asarray(c, float) - R @ cl, R)


def hand_zmin(ctx, side, q):
    """Lowest world z of the hand's collision geoms (palm, thumb, fingers) at the full posture q (private copy)."""
    import mujoco
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q)
    k.mj.mj_kinematics(k.m, k.d)
    m, d, S = k.m, k.d, FH.SIDE_NAME[side] + "Hand"
    zmin, who = 9.0, ""
    for g in range(m.ngeom):
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if not b.startswith(S) or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        R = d.geom_xmat[g].reshape(3, 3)
        t, sz, z = int(m.geom_type[g]), m.geom_size[g], float(d.geom_xpos[g][2])
        if t == 2:
            lo = z - sz[0]
        elif t == 3:
            lo = z - sz[0] - sz[1] * abs(R[2, 2])
        elif t == 6:
            lo = z - float(np.sum(np.abs(R[2, :]) * sz))
        else:
            lo = z - float(m.geom_rbound[g])
        if lo < zmin:
            zmin, who = lo, b
    k.sync(ctx.obs["mj_qpos"])
    return zmin, who


def keep_outs(ctx, side, hand_table_m=0.0):
    """finehand keep-outs with the hand (palm) and fingers allowed down to `hand_table_m` over the table top (the
    palm-up hand slides its dorsum just over the table)."""
    from hoigenbench.skills.kin import KeepOut
    ko = FH.keep_outs(ctx, side, cross_body=False, finger_table_m=hand_table_m)
    for i, k_ in enumerate(ko):
        if k_.name == "table":
            ko[i] = KeepOut(k_.kind, k_.params, ("upper", "forearm"), k_.margin, "table")
            ko.append(KeepOut(k_.kind, k_.params, ("hand",), float(hand_table_m), "table_hand"))
            break
    return ko


def scan(ctx, side, shape, c, n, d, w, *, headings=(-40, -20, 0, 20, 40), tilts=(0.0,), floor_z=None, ko=None,
         fingers=2, trunk=False, seed=None, verbose=False, w_hand=None, hits=None, grip=None, thumb_clear=None, hit_margin=0.002):
    """IK of the pinch pose over finger headings (deg, about the piece normal n, 0 = along d: from the edge INTO the
    piece) and tilts (deg, the pinch axis tilted about the edge line, + = fingers dipping). Thumb on the n side.
    Returns candidates sorted by score (pos err + clearance violation): dicts {err, rot, zmin, who, pose, q, hd, tl}.
    w places the pads' centre at c (pass the CLOSED aperture so the pads meet on c), w_hand (default w) is the
    posture solved / checked (the open hand); hits = names (e.g. (obj, "table")): the open hand's contacts with them
    at the pose (hand_hits) are penalised (3 x penetration depth + 2 mm per contact pair); thumb_clear (m): the pose
    is raised along n until the open thumb pad's centre is >= thumb_clear above c (the hook opens mostly by the
    fingers, so the open thumb would otherwise sit in the piece); the raise is returned as 'seat'."""
    n, d = FH.unit(n), FH.unit(d)
    d = FH.unit(d - (d @ n) * n)
    e = np.cross(n, d)
    ko = ko if ko is not None else keep_outs(ctx, side)
    wh = w if w_hand is None else w_hand
    qh = grip.q(wh) if grip is not None else shape.q(wh, fingers)
    out = []
    for hd in headings:
        a = FH.rot_about(n, math.radians(hd)) @ d
        for tl in tilts:
            Rt = FH.rot_about(np.cross(a, n), math.radians(tl))
            u, aa = Rt @ (-n), Rt @ a
            P = wrist_pose(shape, w, c, u, aa)
            seat = 0.0
            if thumb_clear is not None:
                Tw = P.p + P.R @ shape._fk(shape.x(wh))[0]
                seat = max(0.0, float(thumb_clear) - float((Tw - np.asarray(c, float)) @ n))
                P = Pose(P.p + n * seat, P.R)
            s = FH.solve(ctx, side, P, qh, ko, seed=seed, trunk=trunk)
            q = FH.arm_q(s, side, qh)
            zmin, who = hand_zmin(ctx, side, q)
            viol = 0.0 if floor_z is None else max(0.0, floor_z - zmin)
            hh = hand_hits(ctx, side, q, hits, margin=hit_margin) if hits else {}
            hv = sum(3 * max(0.0, -v) + 0.002 + 0.5 * max(0.0, 0.006 - v) for v in hh.values())
            out.append(dict(err=float(s.pos_err_m), rot=float(s.rot_err_rad), zmin=zmin, who=who, pose=P, q=q,
                            hd=hd, tl=tl, seat=seat, hits={f"{a}|{b}": round(v * 1e3, 1) for (a, b), v in hh.items()},
                            score=float(s.pos_err_m) + 3 * viol + 0.02 * float(s.rot_err_rad) + hv))
            if verbose:
                print(f"DBG scan hd {hd:+4.0f} tl {tl:+4.0f} err {s.pos_err_m*1e3:6.1f} mm rot {math.degrees(s.rot_err_rad):5.1f}"
                      f" zmin {zmin:.4f} ({who}) pron {q.get(side + '_forearm_pron', 0):+.2f} wfl {q.get(side + '_wrist_flex', 0):+.2f}"
                      f" elb {q.get(side + '_elbow_flex', 0):.2f} sh {q.get(side + '_shoulder_flex', 0):.2f}/{q.get(side + '_shoulder_abd', 0):.2f}/{q.get(side + '_shoulder_rot', 0):.2f} clav {q.get(side + '_clav_elev', 0):.2f} hits {out[-1]['hits']}")
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return sorted(out, key=lambda r: r["score"])


# ---------------------------------------------------------------------------------------------------------------
# the grasp as plan steps: reach -> slide onto the edge -> close + hold -> lift -> hold -> (set back, open, home)
# ---------------------------------------------------------------------------------------------------------------
class Grip:
    """Adapter for edgepinch.PinchHold: q(w) of a shape posed with `fingers` long fingers; `n_req` = how many of them
    must carry > 0.5 N for PinchHold's "held" (PinchHold reads .fingers for that check; FlatHold ignores it and
    accepts a held grip by load). Below the shape's smallest real aperture (w_real[0], ~4 mm for pickplace.PinchShape: the
    pads already touch a 1 mm piece at ~6 mm) the posture is EXTRAPOLATED along the shape's closing direction:
    the commanded pads keep closing past the touch, so the PD fingers can build the force a human squeeze makes
    (without it the loop saturated at ~0.5 N per side). Joints stay within the shape's own bounds."""

    def __init__(self, shape, fingers=2, n_req=None):
        self.shape, self.nq = shape, fingers
        self.fingers = fingers if n_req is None else n_req
        xs, wr = np.asarray(shape.xs, float), np.asarray(shape.w_real, float)
        self.w0, self.x0 = float(wr[0]), xs[0].copy()
        self.slope = (xs[1] - xs[0]) / max(float(wr[1] - wr[0]), 1e-6)
        lo, hi = (_LO, _HI) if isinstance(shape, PalmPinchShape) else (PP._LO, PP._HI)
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.bias = {}                                      # {joint: rad} added to every posture (level_pads)

    def q(self, w):
        if w >= self.w0:
            q = self.shape.q(w, self.nq)
        else:
            x = np.clip(self.x0 + (float(w) - self.w0) * self.slope, self.lo, self.hi)
            q = self.shape._q(x, self.nq)
        for j, v in self.bias.items():
            q[j] = q[j] + v
        return q


def level_pads(ctx, side, grip, P, n, w, lim=0.35):
    """The hook shape poses index and middle alike, so under a tilted / rolled wrist pose P the middle pad sits
    10-20 mm off the piece and the pinch is thumb + index only (the kit's grasp wants >= 2 long fingers). Returns the
    middle MCP flexion bias (rad, |.| <= lim) that puts the middle pad at the index pad's height along n at aperture
    w (secant on the private copy) and stores it in grip.bias."""
    k, S = ctx.kin, FH.SIDE_NAME[side] + "Hand"
    j = f"{side}_middle_mcp_flex"
    n = FH.unit(n)

    def gap(b):
        grip.bias = {j: b}
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(grip.q(w))
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(side)
        I, M_ = (np.asarray(k.body_pose(S + f + "4_pad").p, float) for f in ("Index", "Middle"))
        return float((P.R @ (W.R.T @ (M_ - I))) @ n)
    b0, b1 = 0.0, 0.1
    g0, g1 = gap(b0), gap(b1)
    for _ in range(6):
        if abs(g1 - g0) < 1e-7:
            break
        b0, b1, g0 = b1, float(np.clip(b1 - g1 * (b1 - b0) / (g1 - g0), -lim, lim)), g1
        g1 = gap(b1)
    grip.bias = {j: b1}
    k.sync(ctx.obs["mj_qpos"])
    return b1, g1


def hand_hits(ctx, side, q, others, margin=0.002):
    """Plan-time: hand / forearm geoms of `side` within a clearance of geoms whose body name contains any of `others`
    at the posture q on the private copy (mj_geomDistance, so clearances count, not only penetrations) ->
    {(hand body, other body): min signed distance m}. margin: m, or {name: m} per entry of `others`."""
    import mujoco
    k = ctx.kin
    m, d = k.m, k.d
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q)
    mujoco.mj_kinematics(m, d)
    S = FH.SIDE_NAME[side]
    bn = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
    col = lambda g: m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0
    hand = [g for g in range(m.ngeom) if col(g) and (bn(g).startswith(S + "Hand") or bn(g).startswith(S + "ForeArm"))]
    tgt = []
    for g in range(m.ngeom):
        b_ = bn(g)
        hit = [o for o in others if o in b_]
        if hit and col(g):
            tgt.append((g, margin.get(hit[0], 0.002) if isinstance(margin, dict) else float(margin)))
    out, ft = {}, np.zeros(6)
    for g2, mg in tgt:
        for g1 in hand:
            dist = mujoco.mj_geomDistance(m, d, g1, g2, mg, ft)
            if dist < mg:
                key = (bn(g1), bn(g2))
                out[key] = min(out.get(key, 9.0), float(dist))
    k.sync(ctx.obs["mj_qpos"])
    return out


def plan_edge(ctx, side, obj, c, n, d, *, shape=None, thick=0.006, g_thumb=0.006, g_fing=0.012, fingers=2,
              headings=(-30, 0, 30), tilts=(0.0,), floor_z=None, back=0.06, rise=0.0, via=None, key="fp", n_req=None,
              close_frame=False, hits=False, trunk=False, table_clear=0.006, hand_table_m=0.0, level=False):
    """Plan-time: the pinch at world point c (mid-plane of the piece at its edge), thumb on the n side of the piece
    (n = (0,0,1): thumb on top; (0,0,-1): thumb under), d = from the edge into the piece. The open hand comes in
    along d with clearance g_thumb (thumb side) / g_fing (finger side) around the piece (pad centres: + pad radii).
    Scans headings / tilts (scan()), picks the best, solves the pre pose `back` m outside the edge (and `rise` m up)
    and a via knot (world wrist point, default 0.12 m in front of the table edge at 0.84 m). Cached on the
    blackboard[key + '_plan'].
    close_frame=True places the CLOSED pads (aperture thick + pad radii) on c, then raises the wrist along n until
    the open thumb pad clears the top by g_thumb ('seat'; pinch_lift_steps lowers it back thumb-first before closing);
    the slide target is where the open pads' centre lands under that pose. hits=True scores the open hand's clearance
    to the piece (2 mm) and the table (table_clear) with mj_geomDistance. The plan is deterministic (kin.solve's
    restart seeds are a fixed list; re-runs give identical plans)."""
    bb = ctx.blackboard
    if key + "_plan" in bb:
        return bb[key + "_plan"]
    shape = shape or PalmPinchShape.of(ctx, side, fingers)
    n, d = FH.unit(n), FH.unit(d)
    PAD = 0.0052                                            # thumb pad r 3.2 mm + finger pad r 2 mm
    w_open = thick + PAD + g_thumb + g_fing
    w_close = thick + PAD
    c_open = np.asarray(c, float) + n * 0.5 * (g_thumb - g_fing)
    ko = keep_outs(ctx, side, hand_table_m)                  # < 0 lets the pads rest on a thin piece on the table
    grip = Grip(shape, fingers, n_req)
    hm = {obj: 0.002, "table": table_clear}
    if close_frame:
        cand = scan(ctx, side, shape, c, n, d, w_close, headings=headings, tilts=tilts, floor_z=floor_z, ko=ko,
                    fingers=fingers, w_hand=w_open, hits=(obj, "table") if hits else None, grip=grip, trunk=trunk,
                    thumb_clear=g_thumb + 0.0032 + 0.5 * thick, hit_margin=hm)
    else:
        cand = scan(ctx, side, shape, c_open, n, d, w_open, headings=headings, tilts=tilts, floor_z=floor_z, ko=ko,
                    fingers=fingers, hits=(obj, "table") if hits else None, trunk=trunk, hit_margin=hm)
    best = cand[0]
    P = best["pose"]
    if close_frame:                                         # where the open pads' centre lands under P (raised by seat)
        c_open = P.p + P.R @ shape.frame(w_open)[0]
    lev = level_pads(ctx, side, grip, P, n, w_close) if level and fingers >= 2 else (0.0, 0.0)
    a = FH.unit(P.R @ shape.frame(w_open)[2])               # the hand's heading in the world
    a_in = FH.unit(d - (d @ n) * n)
    pre = Pose(P.p - a_in * back + np.array([0, 0, rise]), P.R)
    qh = shape.q(w_open, fingers)
    s_pre = FH.solve(ctx, side, pre, qh, ko, seed=best["q"], trunk=trunk)
    q_pre = FH.arm_q(s_pre, side, qh)
    vp = np.asarray(via, float) if via is not None else np.array([pre.p[0], min(pre.p[1] - 0.06, -0.16), 0.86])
    s_via = FH.solve(ctx, side, Pose(vp, P.R), qh, ko, seed=q_pre, trunk=trunk)
    q_via = FH.arm_q(s_via, side, qh)
    o = ctx.scene.obj(obj)
    c_loc = np.asarray(o.R, float).T @ (np.asarray(c, float) - np.asarray(o.pos, float))
    co_loc = np.asarray(o.R, float).T @ (c_open - np.asarray(o.pos, float))
    out = dict(shape=shape, grip=grip, P=P, pre=pre, q_pre=q_pre, q_via=q_via, w_open=w_open,
               w_close=w_close, c_loc=c_loc, co_loc=co_loc, a=a, best=best, err_pre=float(s_pre.pos_err_m),
               err_via=float(s_via.pos_err_m), n=n, seat=float(best.get("seat", 0.0)), d=a_in,
               c=np.asarray(c, float).copy())                # the pinch point at rest (world), for set-downs
    ctx.kin.sync(ctx.obs["mj_qpos"])
    ctx.mark(skill="flatpinch", event="plan", obj=obj, hd=best["hd"], tl=best["tl"],
             err_mm=round(best["err"] * 1e3, 1), pre_mm=round(out["err_pre"] * 1e3, 1),
             via_mm=round(out["err_via"] * 1e3, 1), zmin=round(best["zmin"], 4), who=best["who"],
             w_open=round(w_open, 4), heading=np.round(a, 2).tolist(), hits=best.get("hits"),
             co=np.round(c_open, 4).tolist(), seat_mm=round(out["seat"] * 1e3, 1),
             level=[round(lev[0], 3), round(lev[1] * 1e3, 1)])
    bb[key + "_plan"] = out
    return out


class FlatHold:
    """Factory for a PinchHold variant (edgepinch.PinchHold subclass, built lazily so this module imports without
    edgepinch at the top): "held" is accepted by LOAD, not finger count: thumb > F_hold AND the long fingers together
    > F_hold for 0.12 s (F_hold = max(F_min, frac * F_goal)); a 1 mm sheet needs ~0.1 N per side for its weight, so
    one finger pad under the edge is a valid pinch. On SATURATION (w at w_min with min(thumb, fingers) < F_hold for
    sat_s) it re-opens to w_open and closes again (up to `retries`), setting blackboard[key + '_retry'] = count so an
    arm-lane step can re-slide (FlatSlide reads it)."""

    def __new__(cls, side, grip, obj, key, *, F_min=0.4, frac=0.5, sat_s=0.6, retries=1, **kw):
        from . import edgepinch as EP
        from hoigenbench.skills import motion as M
        from hoigenbench.skills.reach import write

        class _FlatHold(EP.PinchHold):
            name = "flat_hold"

            def start(self, ctx):
                super().start(ctx)
                self.t_sat, self.n_retry, self.t_reo = None, 0, None

            def step(self, ctx):
                bb, dt = ctx.blackboard, ctx.dt
                self._efforts(ctx)                      # EP.PinchHold(effort=, e_rest=), None = inherit
                th, fi, n = EP.side_forces(ctx, self.side, self.obj)
                F_hold = max(F_min, frac * self.F_goal)
                if self.phase not in ("open", "reopen") and bb.get(self.key + "_open"):
                    self.phase, self.t_rel, self.w_rel0 = "open", ctx.t, self.w
                    ctx.mark(skill=self.name, event="open", w=round(self.w, 4), thumb=round(th, 2), fingers=round(fi, 2))
                if self.phase == "reopen":
                    u = M.minjerk(min(1.0, (ctx.t - self.t_reo) / 0.3))
                    self.w = self.w_rel0 + u * (self.w_open - self.w_rel0)
                    if u >= 1.0 and bb.get(self.key + "_reslid", 0) >= self.n_retry:
                        self.phase = "close"
                        ctx.mark(skill=self.name, event="reclose", n=self.n_retry)
                    write(ctx, self.grip.q(self.w))
                    return EP.Status.RUNNING
                if self.phase == "close":
                    if th > self.F_touch and fi > self.F_touch:
                        self.phase = "hold"
                        ctx.mark(skill=self.name, event="touch", w=round(self.w, 4), thumb=round(th, 2), fingers=round(fi, 2), n=n)
                    else:
                        v = self.v_close * (0.4 if (th > self.F_touch or fi > self.F_touch) else 1.0)
                        self.w = max(self.w_min, self.w - v * dt)
                if self.phase == "hold":
                    F = min(th, fi)
                    self.w = float(np.clip(self.w - self.k * (self.F_goal - F) * dt, self.w_min, self.w_open))
                    ok = th > F_hold and fi > F_hold
                    self.t_ok = (self.t_ok if self.t_ok is not None else ctx.t) if ok else None
                    if self.t_ok is not None and ctx.t - self.t_ok >= 0.12 and not bb.get(self.key + "_held"):
                        bb[self.key + "_held"] = True
                        ctx.mark(skill=self.name, event="held", w=round(self.w, 4), thumb=round(th, 2), fingers=round(fi, 2), n=n)
                if self.phase in ("close", "hold") and not bb.get(self.key + "_held"):
                    sat = self.w <= self.w_min + 1e-4 and min(th, fi) < F_hold
                    self.t_sat = (self.t_sat if self.t_sat is not None else ctx.t) if sat else None
                    if self.t_sat is not None and ctx.t - self.t_sat >= sat_s:
                        ctx.mark(skill=self.name, event="saturated", w=round(self.w, 4), thumb=round(th, 2), fingers=round(fi, 2), n=n)
                        self.t_sat = None
                        if self.n_retry < retries:
                            self.n_retry += 1
                            bb[self.key + "_retry"] = self.n_retry
                            self.phase, self.t_reo, self.w_rel0 = "reopen", ctx.t, self.w
                if self.phase == "open":
                    u = M.minjerk(min(1.0, (ctx.t - self.t_rel) / self.T_open))
                    self.w = self.w_rel0 + u * (self.w_release - self.w_rel0)
                    write(ctx, self.grip.q(self.w))
                    if u >= 1.0:
                        bb[self.key + "_released"] = True
                        return EP.Status.DONE
                    return EP.Status.RUNNING
                write(ctx, self.grip.q(self.w))
                bb[self.key + "_w"] = self.w
                return EP.Status.RUNNING

        return _FlatHold(side, grip, obj, key, **kw)


def pinch_mid(ctx, side, fingers=2):
    """Measured midpoint between the thumb pad and the mean long-finger pad (FK of obs on the private copy)."""
    k, S = ctx.kin, FH.SIDE_NAME[side] + "Hand"
    k.sync(ctx.obs["mj_qpos"])
    T = np.asarray(k.body_pose(S + "Thumb3_pad").p, float)
    F = np.mean([np.asarray(k.body_pose(S + f + "4_pad").p, float) for f in ("Index", "Middle")[:max(1, min(2, fingers))]], 0)
    return 0.5 * (T + F)


def pinch_lift_steps(side, obj, plan_fn, *, key="fp", lift=0.05, hold_s=2.0, F_goal=2.0, set_back=True,
                     T_reach=1.8, T_slide=0.9, T_lift=1.2, after=None, w_min=-0.010, retries=0, set_off=None, set_gap=0.002):
    """Steps (hoigenbench.skills.executor.Step) for: reach (one blended joint path via a knot in front of the table
    edge), slide the open pinch onto the edge (closed-loop Cartesian), close + hold (edgepinch.PinchHold force loop),
    lift `lift` m closed on the piece's measured point, hold `hold_s`, then (set_back) lower it back, open, back out
    and home. plan_fn(ctx) -> plan_edge(...) dict (called lazily, at the first step's start)."""
    from hoigenbench.skills.executor import Step
    from . import edgepinch as EP
    L = side

    def reach(ctx):
        p = plan_fn(ctx)
        return [p["q_via"], p["q_pre"]]

    def slide(ctx):                                  # the measured pad midpoint onto the live piece's open-pinch point
        return [EP.obj_point(obj, plan_fn(ctx)["co_loc"])(ctx)]

    def pads(ctx):
        return pinch_mid(ctx, L, plan_fn(ctx)["grip"].fingers)

    def seat_wp(ctx):                                # thumb-first: lower the pads by the plan's raise (+2 mm) onto the top
        p = plan_fn(ctx)
        return [pads(ctx) - p["n"] * (p["seat"] + 0.002)]

    def thumb_on(ctx):
        return EP.side_forces(ctx, L, obj)[0] > 0.15

    def pt(ctx):
        return EP.obj_point(obj, plan_fn(ctx)["c_loc"])(ctx)

    def lift_wp(ctx):
        return [pt(ctx) + np.array([0, 0, lift])]

    def down_wp(ctx):                                # set_off = world offset of the set-down point (carry, then lower)
        if set_off is not None:
            o = np.asarray(set_off, float)
            return [pt(ctx) + o, pt(ctx) + o + np.array([0, 0, -lift + set_gap])]
        return [pt(ctx) + np.array([0, 0, -lift + set_gap])]

    def out_wp(ctx):
        p = plan_fn(ctx)
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        if float(p["n"][2]) < -0.5 and set_off is None:   # thumb under: the open hand straddles the piece: straight back in its plane
            w0 = np.asarray(k.wrist(L).p, float)
            return [w0 - p["d"] * 0.09]
        if set_off is not None:                      # back out against the approach (clear of the table edge)
            o = np.asarray(set_off, float)
            return [np.asarray(k.wrist(L).p, float) - p["d"] * (0.07 + max(0.0, float(o @ p["d"]))) + np.array([0, 0, 0.03])]
        return [np.asarray(k.wrist(L).p, float) - p["a"] * 0.05 + np.array([0, 0, 0.02])]

    hold = FlatHold(L, None, obj, key, w_open=0.03, F_goal=F_goal, w_min=w_min, retries=retries)
    _st = hold.start

    def _start(ctx):                                 # geometry from the lazy plan
        p = plan_fn(ctx)
        hold.grip, hold.w_open, hold.w_release = p["grip"], p["w_open"], p["w_open"]
        _st(ctx)
    hold.start = _start
    kw = dict(after=after) if after else {}
    st = [Step(f"{L}_reach", FH.JointPath(L, reach, T=T_reach), lane=L, **kw),
          Step(f"{L}_slide", EP.CartPath(L, slide, T=T_slide, point=pads, hold_s=0.15, settle_tol=0.002), lane=L,
               after=f"{L}_reach", overlap_s=0.1),
          Step(f"{L}_seat", EP.CartPath(L, seat_wp, T=0.5, point=pads, until=thumb_on), lane=L, after=f"{L}_slide"),
          Step(f"{L}_grip", hold, lane=f"{L}_hand", after=f"{L}_seat"),
          Step(f"{L}_lift", EP.CartPath(L, lift_wp, T=T_lift, point=pt, hold_s=hold_s), lane=L,
               after=f"{L}_seat", when=EP.held(key))]
    if set_back:
        st += [Step(f"{L}_down", EP.CartPath(L, down_wp, T=T_lift, point=pt, hold_s=0.2), lane=L, after=f"{L}_lift"),
               Step(f"{L}_open", EP.set_key(key + "_open"), lane=f"{L}k", after=f"{L}_down"),
               Step(f"{L}_out", EP.CartPath(L, out_wp, T=0.7), lane=L, after=f"{L}_open",
                    when=EP.released(key)),
               Step(f"{L}_home", FH.JointHome(L, T=1.6), lane=L, after=f"{L}_out", overlap_s=0.1)]
    return st


# ---------------------------------------------------------------------------------------------------------------
# set-down of a THUMB-UNDER pinch onto a support with a free edge (opt-in; the pick path above is unchanged)
# ---------------------------------------------------------------------------------------------------------------
def thumb_pad(ctx, side):
    """Measured thumb pad centre (FK of obs on the private copy)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    return np.asarray(k.body_pose(FH.SIDE_NAME[side] + "HandThumb3_pad").p, float).copy()


def thumb_beyond(ctx, side, e0, u, M=None, z_cut=None):
    """Smallest distance (m) of the thumb's collision geoms (Thumb1-3, pad) outside the edge plane through e0 with
    outward normal u ((x - e0) . u minus the geom's reach toward -u), over the geoms whose lowest point lies below
    z_cut (None: all). M = (R, t): world map applied to the measured geoms first (a planned pose of the held piece:
    x -> R x + t). Measured on the private copy (FK of obs)."""
    import mujoco
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    m, d, S = k.m, k.d, FH.SIDE_NAME[side] + "HandThumb"
    R_, t_ = (np.eye(3), np.zeros(3)) if M is None else (np.asarray(M[0], float), np.asarray(M[1], float))
    u, e0, best = FH.unit(np.asarray(u, float)), np.asarray(e0, float), 9.0
    for g in range(m.ngeom):
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if not b.startswith(S) or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        Rg = R_ @ d.geom_xmat[g].reshape(3, 3)
        c = R_ @ d.geom_xpos[g] + t_
        t, sz = int(m.geom_type[g]), m.geom_size[g]
        ext = lambda v: (sz[0] if t == 2 else sz[0] + sz[1] * abs(float(Rg[:, 2] @ v)) if t == 3
                         else float(np.sum(np.abs(Rg.T @ v) * sz[:3])) if t == 6 else float(m.geom_rbound[g]))
        if z_cut is not None and float(c[2]) - ext(np.array([0.0, 0, 1])) > z_cut:
            continue
        best = min(best, float((c - e0) @ u) - ext(u))
    return best


def table_edge(ctx):
    """(a point on the table's near (subject-side) edge at the top surface, the outward unit normal in the plane):
    from the scene constants' table polygon (the edge with the smallest y)."""
    T = ctx.info["constants"]["table"]
    y0 = min(float(p[1]) for p in T["polygon"])
    return np.array([0.0, y0, float(T["z_top"])]), np.array([0.0, -1.0, 0.0])


def piece_on(ctx, obj, support="table", F=0.1):
    """True when the piece touches `support` (an entity name part) with more than F newtons this tick."""
    return sum(float(c["force"]) for c in ctx.obs["contacts"]
               if obj in (c["a"], c["b"]) and (support in c["a"] or support in c["b"])) > F


def edge_place_steps(side, obj, plan_fn, *, key="fp", after=None, edge=None, margin=0.004, com_min=0.004,
                     x=None, above=0.025, T_carry=1.4, T_lower=1.0, drop=0.010, back=0.08, T_out=0.8, home=True,
                     support="table", target=None, F_stop=3.0, level=True, out0=0.012, out1=0.035, rise=0.012, roll=18.0, dip=0.008):
    """Steps that set a piece held in a thumb-UNDER pinch (plan_edge n = (0,0,-1)) back down on a support with a
    free edge (default: the table's near edge, table_edge) and let go: the reverse of the pick-up.

    Why: the thumb is under the piece, so the piece can only be laid where the thumb is OFF the support: lowering a
    thumb-under piece onto the desk pinches the thumb between them (532 N in a dev run). People put a card or a stack back
    the way they took it: overhanging the edge, the thumb under the overhang, then the thumb drops away and the hand
    backs out.
      * carry: the piece's pinch point (plan c_loc, measured on the piece) to `above` m over its set-down point; the
        set-down point keeps the piece's start height and puts every thumb geom that reaches below the support's top
        `margin` m outside the edge (thumb_beyond; the pad alone is not enough: the distal phalanx hit the desk) (measured at the carry's start: the pick drags the piece by 2-4 cm, so the thumb's place on the piece is
        read, not assumed); x: world x of the pinch point (default: its start x). target(ctx) -> world point replaces
        this rule.
        level=True turns the hand over the carry so the piece lies flat (a held piece hangs nose-down 10-15 deg in
        the pinch; levering it flat on the support instead squeezes the pinch to ~20 N).
      * lower: straight down until the pinch point is back at its rest height with the piece on the support (a held
        piece hangs nose-down 10-15 deg in the pinch, so its far end lands first and it pivots flat), or the support
        force passes F_stop (guard); short hold.
      * open: the hook opens (FlatHold open) while the arm holds the measured thumb pad still (the opening alone
        raised the stack 8 mm on the thumb) and rolls the hand `roll` deg about the thumb pad (axis d) toward
        the side that lifts the tucked ring / little knuckles off the overhang (holding still alone, they pressed it
        with 6 N and flipped the stack).
      * out: back along -d by out0 and DOWN `dip` m (at least until the thumb clears the piece's near edge, measured;
        the roll also drops the thumb pad 3 mm off the underside), then a second blended path (overlap 0.1 s) rises
        `rise` m (a rise blended into the first move lifted the near edge on the thumb and dragged the stack 55-60 mm
        off the desk) (the tucked knuckles leave the top: dragged level they swept the stack 25 mm sideways), then on back
        to `back` m and down `drop` m, then home. Any downward
        move while the tucked knuckles still rest on the overhang see-saws the piece on the edge (dev runs: the
        far end rose 30-50 mm).
    The piece's centre of mass must lie on the support: the plan marks 'com_in' (m inside the edge; < com_min is
    flagged 'com_short' in the log, the piece may tip)."""
    from hoigenbench.skills.executor import Step
    from . import edgepinch as EP
    L, bb = side, None
    TR = 0.0032                                      # thumb pad radius (as plan_edge's PAD split)

    def pt(ctx):
        return EP.obj_point(obj, plan_fn(ctx)["c_loc"])(ctx)

    def goal(ctx):
        b = ctx.blackboard
        if key + "_place" not in b:
            p = plan_fn(ctx)
            if target is not None:
                g = np.asarray(target(ctx), float)
            else:
                e0, u = edge if edge is not None else table_edge(ctx)
                e0, u = np.asarray(e0, float), FH.unit(np.asarray(u, float))
                P = pt(ctx)
                g = P.copy()
                g[2] = float(p["c"][2])
                g[0] = float(p["c"][0] if x is None else x) if abs(u[0]) < 0.5 else g[0]
                ax, ang, _ = lv.get(ctx)                         # the whole thumb (not only its pad) at the planned
                Rt = FH.rot_about(ax, ang)                       # set-down pose: levelled about P, moved to g
                s = thumb_beyond(ctx, L, e0, u, M=(Rt, g - Rt @ P), z_cut=float(e0[2]) + 0.002)
                g = g + u * (margin - s)
            o = ctx.scene.obj(obj)
            com = np.asarray(o.pos, float) + (g - pt(ctx))
            e0, u = edge if edge is not None else table_edge(ctx)
            ci = float((np.asarray(e0, float) - com) @ FH.unit(np.asarray(u, float)))
            b[key + "_place"] = g
            ctx.mark(skill="flatpinch", event="place_plan", goal=np.round(g, 4).tolist(), com_in_mm=round(ci * 1e3, 1),
                     flag="com_short" if ci < com_min else "")
        return b[key + "_place"]

    def carry_wp(ctx):
        return [goal(ctx) + np.array([0, 0, above])]

    def lower_wp(ctx):
        return [goal(ctx) + np.array([0, 0, -0.004])]

    def on_sup(ctx):                                 # flat on the support: the pinch point down at its rest height
        if piece_on(ctx, obj, support, F=F_stop):    # (a held piece hangs tilted 10-15 deg: its far end lands first)
            return True
        return piece_on(ctx, obj, support) and float(pt(ctx)[2]) <= float(goal(ctx)[2]) + 0.001

    def thumb(ctx):
        return thumb_pad(ctx, L)

    def drop_wp(ctx):
        return [thumb(ctx) + plan_fn(ctx)["n"] * drop]

    def out_wp(ctx):                                 # level back first (the thumb leaves the overhang), then down
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        w0, p = np.asarray(k.wrist(L).p, float), plan_fn(ctx)
        up, d_ = np.array([0.0, 0.0, rise]), FH.unit(p["d"])
        o = ctx.scene.obj(obj)                       # the thumb clears the piece's near edge (its extreme along -d)
        lo, hi = (np.asarray(v, float) for v in ctx.info["constants"]["objects"][obj]["aabb"])
        cs = [np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([a, b, 0.0]) for a in (lo[0], hi[0])
              for b in (lo[1], hi[1])]
        e_near = min(cs, key=lambda c: float(c @ d_))   # every thumb geom 8 mm past the near edge's plane (the pad
        o0 = max(out0, 0.008 - thumb_beyond(ctx, L, e_near, -d_))   # alone + 6 mm hooked it on the rise, q_h4)
        ctx.mark(skill="flatpinch", event="place_out", clear_mm=round(o0 * 1e3, 1))
        ctx.blackboard[key + "_out0"] = w0 - d_ * o0 + p["n"] * dip
        return [w0 - d_ * o0 + p["n"] * dip]

    def out2_wp(ctx):
        p, d_ = plan_fn(ctx), FH.unit(plan_fn(ctx)["d"])
        w1, up = ctx.blackboard[key + "_out0"], np.array([0.0, 0.0, rise])
        return [w1 - d_ * 0.02 + up, w1 - d_ * max(0.03, back - out0) + up + p["n"] * drop]

    class _Level:                                    # turn = (axis, angle, pivot): level the piece over the carry
        def __init__(self):
            self.v = None

        def get(self, ctx):
            if self.v is None:
                zo = np.asarray(ctx.scene.obj(obj).R, float)[:, 2]
                ax = np.cross(zo, [0.0, 0.0, 1.0])
                sn = float(np.linalg.norm(ax))
                ang = math.atan2(sn, float(zo[2])) if level else 0.0
                self.v = (ax / sn if sn > 1e-6 else np.array([1.0, 0, 0]), ang, pt)
                ctx.mark(skill="flatpinch", event="place_level", tilt_deg=round(math.degrees(ang), 1))
            return self.v

    lv = _Level()

    class _Carry(EP.CartPath):
        def start(self, ctx):
            self.turn = lv.get(ctx)
            super().start(ctx)

    class _Roll(EP.CartPath):                        # roll about the thumb pad so the tucked ulnar knuckles rise
        def start(self, ctx):
            k, S = ctx.kin, FH.SIDE_NAME[L] + "Hand"
            k.sync(ctx.obs["mj_qpos"])
            T0 = thumb(ctx)
            r = np.mean([np.asarray(k.body_pose(S + f).p, float) for f in ("Ring4", "Pinky4")], 0) - T0
            ax = FH.unit(plan_fn(ctx)["d"])
            sg = 1.0 if float(np.cross(ax, r)[2]) >= 0 else -1.0
            self.turn = (ax, sg * math.radians(roll), T0)
            ctx.mark(skill="flatpinch", event="place_roll", deg=round(sg * roll, 1),
                     knuckle_mm=np.round(r * 1e3, 0).tolist())
            super().start(ctx)

    kw = dict(after=after) if after else {}
    st = [Step(f"{L}_carry", _Carry(L, carry_wp, T=T_carry, point=pt), lane=L, **kw),
          Step(f"{L}_lower", EP.CartPath(L, lower_wp, T=T_lower, point=pt, until=on_sup, hold_s=0.1), lane=L,
               after=f"{L}_carry"),
          Step(f"{L}_open", EP.set_key(key + "_open"), lane=f"{L}k", after=f"{L}_lower"),
          Step(f"{L}_thold", _Roll(L, lambda ctx: [thumb(ctx) + plan_fn(ctx)["n"] * 0.003], T=0.4, point=thumb), lane=L,
               after=f"{L}_lower"),
          Step(f"{L}_out", EP.CartPath(L, out_wp, T=T_out), lane=L, after=f"{L}_thold", when=EP.released(key)),
          Step(f"{L}_out2", EP.CartPath(L, out2_wp, T=T_out), lane=L, after=f"{L}_out", overlap_s=0.1)]
    if home:
        st.append(Step(f"{L}_home", FH.JointHome(L, T=1.6), lane=L, after=f"{L}_out2", overlap_s=0.1))
    return st
