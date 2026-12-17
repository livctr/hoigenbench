"""flatpick: pick a THIN object (< ~25 mm high) lying flat on a table (2026-11-24). Opt-in.

Why: a top pad pinch (pickplace.PinchShape at mid-height) reads 3-13 mm short on every such object, with the digits
0-1 mm from the table: the thumb tip is ~10 mm beyond its pad centre, so the pads cannot
get down to the side faces. People take such objects with the fingerTIPS:

  (a) "side"  side tip pinch: thumb tip on one long side face, index + middle tips on the other, the distal phalanges
              steep and leaning inward (`lean_deg`), the tips 1-2 mm over the table, wrist high. The contact is the
              distal capsule's end sphere (thumb r 5.5 mm, fingers r 4 mm), i.e. 5-8 mm over the table.
  (b) "tilt"  (objects lower than the tips reach) the same pinch closed lightly, then the hand turns about the FINGER
              contact line: the thumb tip drags the near edge up by friction until the object stands on its far edge
              against the fingers, then the pinch closes on the raised object.
  (c) "edge"  slide to the table edge with flat fingers until it overhangs, then pinch top / bottom
              (flatpinch.edge_pinch does the pinch; only where an edge is within ~15 cm).

    from _lib import flatpick as FK
    m = FK.choose(ctx, "remote")                       # {"method": "side" | "tilt" | "edge", "why", "dims", ...}
    steps, key = FK.side_pinch_steps("R", "remote", after=None)     # reach, close, squeeze (8-10 N), lift, hold, carry
    ... ctx.blackboard[key]: {"shape", "q_hold" (hand command after the squeeze), "X" (in-hand pose), "row" (plan IK)}
    FK.Monitor("R", "remote", key)                     # optional lane: table force on the hand, in-hand drift, pad forces

STATUS: only (a) is sim-validated (tv_remote remote, official start and one dev start). (b) exists as side_pinch_steps(tilt_deg=)
but was NEVER run; (c) is only named by choose().
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose

from . import finehand as FH
from . import inhand
from . import squeeze as SQ

SN = {"R": "RightHand", "L": "LeftHand"}
DIST = {"thumb": "Thumb3", "index": "Index4", "middle": "Middle4"}
TV = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
UP = np.array([0.0, 0.0, 1.0])
_D = math.radians
# thumb MCP / IP stay in the hand v3 "pad" window (skills.hand.THUMB_WINDOWS), fingers away from their ends
_WIN = {"thumb_mcp_flex": (_D(-9.0), _D(30.0)), "thumb_ip_flex": (_D(-15.0), _D(45.0))}
_X0 = np.array([0.45, 0.75, 0.75, 0.15, 0.25, 0.75, 0.25, 0.75, 0.25])
_LO = np.array([-0.3, 0.0, 0.0, -0.15, -0.26, 0.05, 0.0, 0.05, 0.0])
_HI = np.array([1.2, 1.2, 1.4, 0.52, 0.78, 1.45, 1.1, 1.45, 1.1])


class TipShape:
    """Thumb tip opposing the index + middle tips across `w` (m), distal phalanges `lean_deg` inward of the hand's
    "down" axis, the three tips level. Solved once on the private kinematic copy (cache: TipShape.of).
    Frame (wrist frame): u = thumb -> fingers, d = down (the tips' common direction), c = the midpoint of the two
    contact points, low = the tips' lowest level along d. q(ap) = hand command at aperture ap (w - over .. w + open),
    opening / closing symmetrically about c with the tips staying level."""

    @classmethod
    def of(cls, ctx, side, w, lean_deg=20.0, **kw):
        key = f"flatpick_shape_{side}_{round(w * 1e3)}_{round(lean_deg)}"
        if key not in ctx.blackboard:
            ctx.blackboard[key] = cls(ctx, side, w, lean_deg, **kw)
        return ctx.blackboard[key]

    def __init__(self, ctx, side, w, lean_deg=20.0, open_m=0.03, over_m=0.014, tuck=0.6, skew_deg=0.0):
        from scipy.optimize import minimize
        import mujoco
        self.ctx, self.side, self.w, self.lean, self.tuck = ctx, side, float(w), _D(lean_deg), float(tuck)
        k = ctx.kin
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        self._g = {}
        for dg, b in DIST.items():
            bid = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_BODY, SN[side] + b)
            gs = [g for g in range(k.m.ngeom) if k.m.geom_bodyid[g] == bid and k.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE]
            self._g[dg] = (gs[0], bid, float(k.m.geom_size[gs[0]][0]), float(k.m.geom_size[gs[0]][1]))
        self.r = {dg: v[2] for dg, v in self._g.items()}
        lo, hi = _LO.copy(), _HI.copy()
        for j, v in enumerate(TV):
            i = k.index.get(f"{side}_{v}")
            if i is not None:
                jl, jh = max(float(k.jlo[i]), float(k.alo[i])), min(float(k.jhi[i]), float(k.ahi[i]))
                mg = 0.10 * (jh - jl) if "cmc" in v else 0.0
                lo[j], hi[j] = max(lo[j], jl + mg), min(hi[j], jh - mg)
            if v in _WIN:
                lo[j], hi[j] = max(lo[j], _WIN[v][0]), min(hi[j], _WIN[v][1])
        x0 = np.clip(_X0, lo, hi)
        ct, st = math.cos(self.lean), math.sin(self.lean)
        csk, ssk = math.cos(_D(skew_deg)), math.sin(_D(skew_deg))   # opt-in: index / middle level along cos d + sin v
        rt, rf = self.r["thumb"], self.r["index"]

        def geo(x):
            e, a = self._fk(x)
            ef = 0.5 * (e["index"] + e["middle"])
            U = ef - e["thumb"]
            n = float(np.linalg.norm(U))
            u = U / (n + 1e-9)
            s = a["thumb"] + a["index"] + a["middle"]
            d = FH.unit(s - (s @ u) * u)
            return e, a, ef, n, u, d

        def cost(x):
            e, a, ef, n, u, d = geo(x)
            v = np.cross(d, u)
            c = 4e4 * (n - (self.w + rt + rf)) ** 2
            c += float(np.sum((a["thumb"] - (ct * d + st * u)) ** 2))
            c += sum(float(np.sum((a[f] - (ct * d - st * u)) ** 2)) for f in ("index", "middle"))
            c += 4e4 * ((e["thumb"] @ d + rt) - (ef @ d + rf)) ** 2
            c += 4e4 * (((e["index"] - e["middle"]) @ (csk * d + ssk * v)) ** 2 + ((e["index"] - e["middle"]) @ u) ** 2)
            c += 4e4 * ((e["thumb"] - ef) @ v) ** 2
            return c + 0.01 * float(np.sum(((x - x0) / (hi - lo)) ** 2))
        r = minimize(cost, x0, bounds=list(zip(lo, hi)), method="L-BFGS-B", options={"maxiter": 300})
        xn = r.x
        e, a, ef, n, u, d = geo(xn)
        self.u, self.d = u, d
        self.v = np.cross(d, u)
        ct_pt = {"thumb": e["thumb"] + rt * u, "fing": ef - rf * u}
        self.c = 0.5 * (ct_pt["thumb"] + ct_pt["fing"])
        self.low = max(float(e[g] @ d) + self.r[g] for g in e)
        self.fit = {"w_mm": round(1e3 * (n - rt - rf), 1), "lean_deg": {g: round(math.degrees(math.acos(float(np.clip(a[g] @ d, -1, 1)))), 1) for g in a},
                    "lvl_mm": {g: round(1e3 * (self.low - float(e[g] @ d) - self.r[g]), 1) for g in e},
                    "contact_h_mm": {g: round(1e3 * self.r[g], 1) for g in e}}
        e0 = {g: e[g].copy() for g in e}

        def cost2(x, dw, prev):
            e, a = self._fk(x)
            c = 4e4 * float(np.sum((e["thumb"] - (e0["thumb"] - 0.5 * dw * u)) ** 2))
            c += sum(4e4 * float(np.sum((e[f] - (e0[f] + 0.5 * dw * u)) ** 2)) for f in ("index", "middle"))
            c += 0.2 * float(np.sum((a["thumb"] - (ct * d + st * u)) ** 2))
            c += 0.2 * sum(float(np.sum((a[f] - (ct * d - st * u)) ** 2)) for f in ("index", "middle"))
            return c + 0.02 * float(np.sum(((x - prev) / (hi - lo)) ** 2))
        self.ws, self.xs = [self.w], [xn]
        for sgn, span in ((1.0, open_m), (-1.0, over_m)):
            prev = xn
            for i in (1, 2):
                dw = sgn * span * i / 2
                rr = minimize(cost2, prev, args=(dw, prev), bounds=list(zip(lo, hi)), method="L-BFGS-B", options={"maxiter": 200})
                prev = rr.x
                self.ws.append(self.w + dw)
                self.xs.append(rr.x)
        o = np.argsort(self.ws)
        self.ws, self.xs = np.array(self.ws)[o], np.array(self.xs)[o]
        self.open_m, self.over_m = open_m, over_m
        k.sync(self.q0)

    def qx(self, x) -> dict:
        s = self.side
        q = {f"{s}_{n}": float(v) for n, v in zip(TV, x[:5])}
        for f, (m, c) in (("index", (x[5], x[6])), ("middle", (x[7], x[8])), ("ring", (x[7], x[8] + self.tuck)),
                          ("little", (x[7], x[8] + self.tuck))):
            q[f"{s}_{f}_mcp_flex"], q[f"{s}_{f}_curl"], q[f"{s}_{f}_mcp_abd"] = float(m), float(c), 0.0
        return q

    def q(self, ap: float) -> dict:
        return self.qx(np.array([np.interp(ap, self.ws, self.xs[:, i]) for i in range(self.xs.shape[1])]))

    def _fk(self, x):
        """({digit: tip-sphere centre}, {digit: distal axis}) in the wrist frame at shape variables x."""
        k = self.ctx.kin
        k.sync(self.q0)
        k.set_commanded(self.qx(x))
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        e, a = {}, {}
        for dg, (g, bid, r, hl) in self._g.items():
            p, z, o = np.asarray(k.d.geom_xpos[g], float), np.asarray(k.d.geom_xmat[g], float).reshape(3, 3)[:, 2], np.asarray(k.d.xpos[bid], float)
            ax = z if float((p - o) @ z) > 0 else -z
            e[dg], a[dg] = W.R.T @ (p + hl * ax - W.p), W.R.T @ ax
        return e, a

    def wrist(self, c_xy, z_table, u_w, clear=0.0015, pitch_deg=0.0) -> Pose:
        """Wrist pose: contact midpoint over c_xy, tips `clear` over the table, u -> u_w (horizontal, thumb ->
        fingers), d -> down, pitched pitch_deg about u (positive: the wrist moves to the far side of v)."""
        u_w = FH.unit(np.array([u_w[0], u_w[1], 0.0]))
        d_w = FH.rot_about(u_w, _D(pitch_deg)) @ (-UP)
        R = FH.frame(self.u, u_w, self.d, d_w)
        foot = self.c + (self.low - float(self.c @ self.d)) * self.d       # the table-level point under the centre
        return Pose(np.array([c_xy[0], c_xy[1], z_table + clear]) - R @ foot, R)


def dims(ctx, obj):
    """(centre xy world, long axis world, width axis world, L, W, H above the table, z_table) from the object's aabb."""
    C = ctx.info["constants"]
    bb = np.asarray(C["objects"][obj]["aabb"], float)
    o = ctx.scene.obj(obj)
    P, R = np.asarray(o.pos, float), np.asarray(o.R, float)
    ext = bb[1] - bb[0]
    il, iw = (0, 1) if ext[0] >= ext[1] else (1, 0)
    cen = P + R @ (0.5 * (bb[0] + bb[1]))
    zt = float(C["table"]["z_top"])
    return cen[:2].copy(), R[:, il].copy(), R[:, iw].copy(), float(ext[il]), float(ext[iw]), float(cen[2] + 0.5 * ext[2] - zt), zt


def choose(ctx, obj, edge_max=0.15, side_min_h=0.012):
    """Plan-time pick of the method from the object's box and the table: "side" (h >= side_min_h and the width fits a
    tip pinch), "edge" (lower, a table edge within edge_max of the object's near face), else "tilt"."""
    cxy, al, aw, L, W, H, zt = dims(ctx, obj)
    poly = np.asarray(ctx.info["constants"]["table"]["polygon"], float)
    d_edge = float(min(cxy[1] - poly[:, 1].min(), poly[:, 1].max() - cxy[1], cxy[0] - poly[:, 0].min(), poly[:, 0].max() - cxy[0]))
    out = {"dims_mm": [round(1e3 * v, 1) for v in (L, W, H)], "edge_mm": round(1e3 * d_edge)}
    if H >= side_min_h and W <= 0.085:
        return dict(out, method="side", why=f"h {1e3 * H:.0f} mm >= {1e3 * side_min_h:.0f}: tip spheres (4-5.5 mm) reach the side faces")
    why = (f"h {1e3 * H:.0f} mm too low for the tips" if H < side_min_h else
           f"width {1e3 * W:.0f} mm > 85: the side pinch holds but turns in the hand (wallet 94 mm: 7 mm / 10.4 deg)")
    if d_edge - 0.5 * W <= edge_max:
        return dict(out, method="edge", why=f"{why}; table edge {1e3 * d_edge:.0f} mm away (NOT built here: slide + flatpinch.edge_pinch)")
    return dict(out, method="tilt", why=f"{why}; no edge within {1e3 * edge_max:.0f} mm (tilt_deg option: NOT validated in sim)")


def plan_side(ctx, side, obj, *, lean_deg=20.0, clear=0.0015, pitches=(0.0, 12.0, -12.0, 24.0), along=0.0, trunk=False,
              w=None, verbose=True):
    """Scan thumb side x wrist pitch for the side tip pinch; returns the best {"shape", "pose", "sol", "u", "pitch",
    "err_mm", "rows"} (IK solved with the fingers allowed down to the table)."""
    from . import posescore as PS
    cxy, al, aw, L, W, H, zt = dims(ctx, obj)
    sh = TipShape.of(ctx, side, W if w is None else w, lean_deg)
    ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
    cxy = cxy + along * al[:2]
    best, rows = None, []
    for sg in (1.0, -1.0):
        for pt in pitches:
            pose = sh.wrist(cxy, zt, sg * aw, clear, pt)
            sol = FH.solve(ctx, side, pose, sh.q(sh.w + sh.open_m), ko, trunk=trunk, restarts=True)
            r = PS.score(ctx, side, sol)
            rows.append(PS.row(f"side u{sg:+.0f} pitch{pt:+.0f}", r))
            cand = dict(shape=sh, pose=pose, sol=sol, u=sg * aw, pitch=pt, err_mm=r["err_mm"], margin=r["margin_deg"], cxy=cxy, zt=zt, H=H)
            if best is None or (cand["err_mm"] + (0 if cand["margin"] >= 5 else 5)) < (best["err_mm"] + (0 if best["margin"] >= 5 else 5)) - 0.3:
                best = cand
    ctx.kin.sync(ctx.obs["mj_qpos"])
    best["rows"] = rows
    if verbose:
        print("FLATPICK shape", sh.fit, flush=True)
        for r in rows:
            print("FLATPICK", r, flush=True)
        print(f"FLATPICK best u {np.round(best['u'], 2).tolist()} pitch {best['pitch']} err {best['err_mm']:.1f} mm", flush=True)
    return best


class LazyHandTo(FH.HandTo):
    """FH.HandTo whose goal is a callable ctx -> q dict, evaluated at start (HandTo's __init__ wants a dict)."""

    def __init__(self, side, q_fn, **kw):
        super().__init__(side, {}, **kw)
        self.q1 = q_fn


def table_force(ctx, side):
    """Summed contact force (N) between this hand's links and the table this tick."""
    return sum(table_links(ctx, side).values())


def table_links(ctx, side):
    """{hand / arm link: N on the table} this tick (the arm counts too: a forearm resting on the edge shows here)."""
    S, out = SN[side][:-4], {}
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(S) and "table" in b:
                out[a] = out.get(a, 0.0) + float(c["force"])
    return out


def side_pinch_steps(side, obj, *, after=None, target_N=9.0, lift=0.10, hold_s=2.0, carry=(-0.20, 0.0, 0.0), lean_deg=20.0,
                     clear=0.0015, along=0.0, trunk=False, key=None, lane=None, T_reach=2.2, tilt_deg=0.0, pre_N=1.0,
                     end_hold_s=1.0, via_back=0.16,
                     squeeze_kw=None):
    """Steps: reach (via over the table edge, pre 8 cm up, down, hand open) -> close until thumb and a finger carry
    pre_N -> [tilt_deg > 0: turn the hand about the finger contact line, method (b)] -> squeeze.Squeeze to target_N
    per finger tip -> lift `lift` -> hold hold_s -> carry by `carry` (m, world) -> hold. Returns (steps, blackboard
    key). Every pose from scene constants + IK; the lift / carry are planned from the MEASURED wrist pose."""
    key = key or f"flatpick_{side}_{obj}"
    lane = lane or side
    dig = ("thumb", "index", "middle")

    def st(ctx):
        bb = ctx.blackboard
        if key not in bb:
            b = plan_side(ctx, side, obj, lean_deg=lean_deg, clear=clear, along=along, trunk=trunk)
            sh, P = b["shape"], b["pose"]
            ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
            q_open = sh.q(sh.w + sh.open_m)
            ye = min(float(p[1]) for p in ctx.info["constants"]["table"]["polygon"])
            via = Pose(np.array([P.p[0], ye - via_back, max(P.p[2] + 0.02, b["zt"] + 0.15)]), P.R)
            pre = Pose(P.p + 0.08 * UP, P.R)
            ch = FH.chain(ctx, side, [via, pre, P], [q_open] * 3, ko, trunk=trunk)
            b["knots"] = [c[0] for c in ch]
            b["errs"] = [round(1e3 * float(c[1].pos_err_true_m if hasattr(c[1], "pos_err_true_m") else c[1].pos_err_m), 1) for c in ch]
            print("FLATPICK reach errs_mm", b["errs"], flush=True)
            bb[key] = b
        return bb[key]

    def touching(ctx):
        F = SQ.pad_forces(ctx, side, obj, dig)
        return F["thumb"] >= pre_N and max(F["index"], F["middle"]) >= pre_N

    def close_q(ctx):
        sh = st(ctx)["shape"]
        return sh.q(sh.w - sh.over_m)

    def hold(ctx):
        b = st(ctx)
        return b.get("q_hold") or FH.hand_names(ctx.info, side) and {n: ctx.cmd.targets[n] for n in FH.hand_names(ctx.info, side)}

    def measured(sk, ctx):
        b = st(ctx)
        b["q_hold"] = dict(sk.q)
        b["X"] = inhand.measure(ctx, side, obj)
        b["sq"] = sk.reg.summary()
        print("FLATPICK squeeze", b["sq"], flush=True)
        ctx.mark(skill="flatpick", event="squeezed", F=SQ.pad_forces(ctx, side, obj, dig), status=sk.reg.status)

    def move_knots(d_fn, n=2):
        def knots(ctx):
            b = st(ctx)
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(ctx.cmd.targets)
            k._fk()
            W = k.wrist(side)
            k.sync(ctx.obs["mj_qpos"])
            dv = np.asarray(d_fn(ctx), float)
            ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
            hq = hold(ctx)
            ch = FH.chain(ctx, side, [Pose(W.p + dv * (i + 1) / n, W.R) for i in range(n)], [hq] * n, ko, trunk=trunk)
            return [c[0] for c in ch]
        return knots

    def tilt_knots(ctx):
        """Turn the wrist about the finger contact line (world axis v through the finger tips' table point)."""
        b = st(ctx)
        sh, P = b["shape"], b["pose"]
        e, _ = sh._fk(np.array([np.interp(sh.w, sh.ws, sh.xs[:, i]) for i in range(sh.xs.shape[1])]))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        ef = 0.5 * (e["index"] + e["middle"])
        piv = P.p + P.R @ (ef + (sh.low - float(ef @ sh.d)) * sh.d)
        ax = P.R @ sh.v
        ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
        hq = {n: ctx.cmd.targets[n] for n in FH.hand_names(ctx.info, side)}
        poses = []
        for i in range(1, 4):
            Rr = FH.rot_about(ax, _D(tilt_deg) * i / 3)
            poses.append(Pose(piv + Rr @ (P.p - piv), Rr @ P.R))
        ch = FH.chain(ctx, side, poses, [hq] * 3, ko, trunk=trunk)
        return [c[0] for c in ch]

    eff = {f"{side}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
    n = lambda s: f"{key}_{s}"
    steps = [Step(n("reach"), FH.JointPath(side, lambda c: st(c)["knots"], T=T_reach, name=n("reach")), lane=lane, **({"after": after} if after else {})),
             Step(n("close"), LazyHandTo(side, close_q, T=1.2, efforts=eff, until=touching, name=n("close")), lane=lane, after=n("reach"))]
    prev = n("close")
    if tilt_deg:
        steps.append(Step(n("tilt"), FH.JointPath(side, tilt_knots, T=1.0, efforts=eff, name=n("tilt")), lane=lane, after=prev))
        prev = n("tilt")
    steps += [Step(n("sq"), SQ.Squeeze(side, obj, dig, target_N=target_N, on_done=measured, name=n("sq"), **(squeeze_kw or {})), lane=lane, after=prev),
              Step(n("lift"), FH.JointPath(side, move_knots(lambda c: lift * UP), T=1.2, efforts=eff, hold_s=hold_s, name=n("lift")), lane=lane, after=n("sq")),
              Step(n("carry"), FH.JointPath(side, move_knots(lambda c: carry, n=3), T=1.6, efforts=eff, hold_s=end_hold_s, name=n("carry")), lane=lane, after=n("lift"))]
    return steps, key


class Monitor(Skill):
    """Log lane: max table force on the hand, pad forces, and the object's drift in the hand since the squeeze
    (blackboard[key]["X"]). Prints one FLATPICK MON line every `every` s; result in blackboard[key]["mon"]."""
    name = "flatpick_mon"
    claims = ()

    def __init__(self, side, obj, key, every=0.5, T=30.0):
        self.side, self.obj, self.key, self.every, self.T = side, obj, key, every, T
        self.timeout_s = T + 5

    def start(self, ctx):
        self.t0 = self.tn = ctx.t
        self.t_expected_end = ctx.t + self.T
        self.ft_max, self.d_max, self.a_max, self.z0 = 0.0, 0.0, 0.0, None

    def step(self, ctx):
        ft = table_force(ctx, self.side)
        if ft > self.ft_max:
            self.ft_max, self.ft_who = ft, {k: round(v, 1) for k, v in table_links(ctx, self.side).items()}
        b = ctx.blackboard.get(self.key, {})
        if ctx.t >= self.tn:
            self.tn += self.every
            z = float(ctx.scene.obj(self.obj).pos[2])
            self.z0 = z if self.z0 is None else self.z0
            F = SQ.pad_forces(ctx, self.side, self.obj, ("thumb", "index", "middle"))
            dm = da = float("nan")
            if "X" in b:
                R, x = inhand.measure(ctx, self.side, self.obj)[:2]
                dm = 1e3 * float(np.linalg.norm(x - b["X"][1]))
                da = math.degrees(math.acos(float(np.clip((np.trace(b["X"][0].T @ R) - 1) / 2, -1, 1))))
                self.d_max, self.a_max = max(self.d_max, dm), max(self.a_max, da)
            b["mon"] = dict(table_N_max=round(self.ft_max, 1), table_who=getattr(self, "ft_who", {}), drift_mm=round(dm, 1), drift_deg=round(da, 1), drift_mm_max=round(self.d_max, 1),
                            drift_deg_max=round(self.a_max, 1), dz_mm=round(1e3 * (z - self.z0)), F={k: round(v, 1) for k, v in F.items()})
            print(f"FLATPICK MON t={ctx.t:.2f} dz={1e3 * (z - self.z0):.0f}mm Ftab={ft:.1f} (max {self.ft_max:.1f} {getattr(self, 'ft_who', '')}) F={ {k: round(v, 1) for k, v in F.items()} } "
                  f"drift={dm:.1f}mm/{da:.1f}deg", flush=True)
        return Status.DONE if ctx.t - self.t0 > self.T else Status.RUNNING
