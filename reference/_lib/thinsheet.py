"""thinsheet (2026-12-08): thin rigid sheets and tabs: press-and-slide to the table edge + edge pick; anchored tab seat. Opt-in.

Why (measured): slidepick's rake lands its tips past a 0.8 mm card (0 N, 3 of 3) and its far detour knot
costs 2 s; a hinged tab pinched by padpinch creeps because BOTH pads run a force integrator (neutral common mode). The clothpick
lesson carries over: the ARM plants the pressing digits (force servo on the wrist height), and ONE pad is a position anchor.
Note: obs contacts name hand LINKS only (pad spheres report as their distal link): `pad_forces` returns (distal links, other links).

  flat_posture / plan_slide(ctx, side, obj, at=)      flat fingers, thumb clear, the palm raised about the fingertip line.
  PadSlide(side, obj, key, plan, remaining)           arm + hand Skill: fingertips pressed on the sheet's top by the ARM (F_press),
      then the sheet is slid along `dirn` until remaining(ctx) <= lead (measured pose), slower when the press is low; re-plants
      when the sheet lags the fingertips. DONE: blackboard[key + "_slid"].
  edge_pick_steps(side, obj, key=, after=)            flatpinch's thumb-under edge pinch planned from the MEASURED overhang, with a
      short detour knot over the pre-pinch pose (the hand is already at the edge), lift, hold.
  slide_pick_steps(side, obj, half, ...) -> steps     reach + PadSlide + edge_pick_steps (slide=False: the sheet already overhangs).
  AnchorTabSeat(...)                                  sheethold.TabSeat with the thumb as a position anchor + an arm trim on the part's root.
  plan_sheet_pinch / slide_posture                    EXPERIMENTAL plan-time helpers (padpinch on a sheet at a table edge): no natural
      pad-true thumb-under pinch exists there (wrist extension 47-63 deg); not used by the steps above.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose

from . import finehand as FH
from . import padpinch as PD
from . import pickplace as PP

_SN = {"L": "Left", "R": "Right"}
UP = np.array([0.0, 0.0, 1.0])


def _unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def plan_sheet_pinch(ctx, side, half, at, pose, *, edge_in=0.013, fingers=2, hand_axis=(0.0, 1.0, 0.2), cone_deg=20.0,
                     others=("open",), phis=None, top=4, verbose=True, table_drop=None, inward=(0.0, 1.0), w_nrm=6.0, margin=0.0025, **kw):
    table_drop = margin if table_drop is None else table_drop
    """Thumb-under pad pinch on a sheet box `half` (sheet frame: z = its normal, up) at `at` = (x, y) in the sheet frame; pose =
    (pos, R) of the sheet WHEN PINCHED (after the slide). The table is an obstacle: its edge `edge_in` m from the pinch point
    along +y of the sheet frame (None: no table, e.g. a tab in the air)."""
    half = np.asarray(half, float)
    off = (float(at[0]), float(at[1]), 0.0)
    obst = []
    if edge_in is not None:
        # the table top is dropped by the planner's margin: the finger pads lie ON the sheet over the table (0.8 mm above it), which
        # the 4 mm obstacle margin would forbid (the solve then turns the finger pads away: finger normal 76-130 deg off)
        obst.append((np.array([0.0, at[1] + edge_in + 0.3, -half[2] - table_drop - 0.2]), np.eye(3), np.array([0.6, 0.3, 0.2])))
    # padpinch's roll phi: the distal direction = cos(phi) x + sin(phi) y of the sheet frame. The digits must point INTO the sheet from
    # its free edge (`inward`, default +y), else the middle phalanges would lie in the sheet's plane and the pads turn away
    phi0 = math.degrees(math.atan2(float(inward[1]), float(inward[0])))
    phis = np.radians(phi0 + np.arange(-30, 31, 15)) if phis is None else phis
    best = []
    for sg in (1,):                                              # sign +1 = the thumb on the -z face (under)
        w0 = PD.Planner.W_NRM
        try:
            PD.Planner.W_NRM = float(w_nrm)                      # pad normals ON the pinch line matter more than on a thick box
            gs = PD.plan(ctx, side, half, 2, sign=sg, obstacles=obst, fingers=fingers, others=others, phis=phis, top=top, pose=pose,
                         off=off, hand_axis=hand_axis, cone_deg=cone_deg, margin=margin, **kw)
        except Exception as ex:  # noqa: BLE001
            print("TS plan fail sign", sg, str(ex)[:160], flush=True)
            continue
        finally:
            PD.Planner.W_NRM = w0
        for g in gs:
            under = float(g.u_o[2]) > 0.5                       # thumb -> finger = +z: the thumb is under the sheet
            if verbose:
                r = g.report()
                pa = r["parts"]
                print("TS cand phi", r["phi"], "cost", round(r["cost"], 2), "ik", r["ik"], "gap_mm", round(pa.get("gap_mm", 0), 1), "n_deg", round(pa.get("thumb_n_deg", 0)), round(pa.get("finger_n_deg", 0)),
                      "f", r["joints"]["f_mcp"], r["joints"]["f_curl"], "clear", r["clear_mm"][:2], flush=True)
            if under:
                best.append(g)
    best.sort(key=lambda g: (g.ik["err_mm"] > 4.0 or g.ik["rot_deg"] > 5.0, g.cost))
    if not best:
        raise RuntimeError("thinsheet: no thumb-under pad pinch")
    return best[0]


def slide_posture(ctx, g, *, clear=0.006, gap=0.003, t=0.001, n=5, verbose=True):
    """The pinch's finger posture with the THUMB raised: every thumb geom >= `clear` above the table plane (the plane `t` under
    the finger pads) and >= `gap` from the fingers, nearest in joint space to the pinch thumb. -> (q dict, x, min clearance m)."""
    pl = g.pl
    u_w = g.R_wo @ g.u_o
    F_w = g.c_w + g.R_wo @ g.pads_o()[1]
    G = pl.G
    is_th = np.array([b.startswith("Thumb") for b in G.body])[G.own]
    is_t3 = np.array([b.startswith(("Thumb3", "Thumb2")) for b in G.body])[G.own]          # the thumb's free links
    is_fi = np.array([b[:-1].endswith(("Index", "Middle", "Ring", "Pinky")) and b[-1] in "234" or b.endswith("_pad") and not b.startswith("Thumb") for b in G.body])[G.own]
    grids = [np.linspace(pl.lo[j], pl.hi[j], n) for j in range(5)]
    best = None
    x = g.x.copy()
    for a in grids[0]:
        for b in grids[1]:
            for c in grids[2]:
                for d in grids[3]:
                    for e in grids[4][:3]:
                        x[:5] = (a, b, c, d, e)
                        cost = float(np.sum(((x[:5] - g.x[:5]) / (pl.hi[:5] - pl.lo[:5] + 1e-9)) ** 2))
                        if best is not None and cost >= best[0]:
                            continue
                        P = pl._geo(x, g.others)["pts"]
                        h = (P - F_w) @ u_w - G.rad + t
                        if float(h[is_th].min()) < clear:
                            continue
                        dd = np.linalg.norm(P[is_t3][:, None, :] - P[is_fi][None, :, :], axis=2) - G.rad[is_t3][:, None] - G.rad[is_fi][None, :]
                        if float(dd.min()) < gap:
                            continue
                        best = (cost, x.copy(), float(h[is_th].min()), float(h[~is_th & ~pl.touch[G.own]].min()))
    pl._restore()
    if best is None:
        raise RuntimeError("thinsheet: no raised-thumb posture (clear %.1f mm, gap %.1f mm asked)" % (clear * 1e3, gap * 1e3))
    if verbose:
        print("TS slide posture: thumb deg", np.round(np.degrees(best[1][:5]), 1).tolist(), "pinch thumb deg", np.round(np.degrees(g.x[:5]), 1).tolist(),
              "thumb clear mm %.1f other-geom clear mm %.1f" % (best[2] * 1e3, best[3] * 1e3), flush=True)
    return pl._q(best[1], g.others), best[1], best[3]


# ======================================================================================================================
# Press-and-slide with the finger PADS planted by the arm
# ======================================================================================================================
from hoigenbench.skills.reach import ArmDriver, commanded, write  # noqa: E402

_TV = PP._VARS[:5]


def flat_posture(ctx, side, *, mcp=0.0, curl=0.05, nf=3, clear=0.005, gap=0.003, n=5, verbose=True):
    """Flat-finger press posture: `nf` long fingers nearly straight, pads facing one way, the thumb held where every thumb geom is
    >= `clear` above the pad plane and >= `gap` from the fingers. -> dict(q, c (pad centre, wrist frame), nrm (outward pad normal),
    fwd (distal direction), low (lowest non-pad geom over the pad plane, m)). Cached on the blackboard."""
    key = f"thinsheet_flat_{side}_{mcp}_{curl}_{nf}"
    if key in ctx.blackboard:
        return ctx.blackboard[key]
    k, S = ctx.kin, _SN[side] + "Hand"
    q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
    G = PD.HandGeoms.of(ctx, side)
    fing = PP._FING
    base = {}
    for i, f in enumerate(fing):
        base[f"{side}_{f}_mcp_flex"], base[f"{side}_{f}_curl"], base[f"{side}_{f}_mcp_abd"] = float(mcp), float(curl), 0.0
    lo, hi = [], []
    for v in _TV:
        i = k.index[f"{side}_{v}"]
        jl, jh = max(float(k.jlo[i]), float(k.alo[i])), min(float(k.jhi[i]), float(k.ahi[i]))
        mg = max(0.08 * (jh - jl), math.radians(10.5))                 # not parked on a stop (joint_ranges flags < 10 deg)
        lo.append(jl + mg), hi.append(jh - mg)
    is_th = np.array([b.startswith("Thumb") for b in G.body])[G.own]
    is_t3 = np.array([b.startswith(("Thumb3", "Thumb2")) for b in G.body])[G.own]
    is_fi = np.array([(b[:-1].endswith(("Index", "Middle", "Ring", "Pinky")) and b[-1] in "234") or (b.endswith("_pad") and not b.startswith("Thumb")) for b in G.body])[G.own]
    is_pad = np.array([b.endswith("_pad") or b[-1] == "4" for b in G.body])[G.own]

    def geo(q):
        k.sync(q0); k.set_commanded(q); k._fk()
        W = k.wrist(side)
        P = [k.body_pose(f"{S}{f.capitalize()}4_pad") for f in ("index", "middle", "ring")[:nf]]
        B = [k.body_pose(f"{S}{f.capitalize()}4") for f in ("index", "middle", "ring")[:nf]]
        c = W.R.T @ (np.mean([np.asarray(p.p, float) for p in P], 0) - W.p)
        nrm = _unit(W.R.T @ np.mean([np.asarray(p.R, float)[:, 2] for p in P], 0))
        fwd = W.R.T @ np.mean([np.asarray(p.p, float) - np.asarray(b.p, float) for p, b in zip(P, B)], 0)
        pads = [W.R.T @ (np.asarray(p.p, float) - W.p) for p in P]
        return c, nrm, _unit(fwd - (fwd @ nrm) * nrm), G.points(k, W), pads

    i_m = k.index[f"{side}_index_mcp_flex"]
    mcp_lo = max(float(k.jlo[i_m]), float(k.alo[i_m]))
    if verbose:
        print("TS index mcp_flex range deg %.0f..%.0f (asked %.0f)" % (math.degrees(mcp_lo), math.degrees(min(float(k.jhi[i_m]), float(k.ahi[i_m]))), math.degrees(mcp)), flush=True)
    best = None
    mid = [0.5 * (a + b) for a, b in zip(lo, hi)]
    for a in np.linspace(lo[0], hi[0], n):
        for b in np.linspace(lo[1], hi[1], n):
            for c_ in np.linspace(lo[2], hi[2], 3):
                for d in np.linspace(lo[3], hi[3], 3):
                    x = (a, b, c_, d, mid[4] if lo[4] > 0 else max(lo[4], 0.0))
                    q = dict(base, **{f"{side}_{v}": float(xv) for v, xv in zip(_TV, x)})
                    c, nrm, fwd, P, pads = geo(q)
                    dd = np.linalg.norm(P[is_t3][:, None, :] - P[is_fi][None, :, :], axis=2) - G.rad[is_t3][:, None] - G.rad[is_fi][None, :]
                    if float(dd.min()) < gap:
                        continue
                    h = -(P - c) @ nrm - G.rad                       # height of each sample's surface over the pad plane
                    back = -(P - c) @ fwd                            # m behind the pad centre (toward the wrist)
                    # the palm-raising turn about the pad line that puts every non-distal geom >= clear over the plane
                    need = np.where(~is_pad & (back > 0.01), (clear - h) / np.maximum(back, 0.01), -1.0)
                    r = max(0.0, float(need.max()))
                    cost = r + 0.02 * float(sum(((xv - m) / (hh - ll + 1e-9)) ** 2 for xv, m, ll, hh in zip(x, mid, lo, hi)))
                    if best is None or cost < best[0]:
                        best = (cost, q, c, nrm, fwd, float(h[~is_pad].min()), r, pads)
    k.sync(q0)
    if best is None:
        raise RuntimeError("thinsheet: no flat-finger posture with the thumb clear of the fingers")
    out = dict(q=best[1], c=best[2], nrm=best[3], fwd=best[4], low=best[5], raise_deg=math.degrees(math.asin(min(best[6], 0.9))), pads=best[7])
    if verbose:
        print("TS flat posture: thumb deg", [round(math.degrees(best[1][f"{side}_{v}"]), 1) for v in _TV], "lowest non-distal geom %.1f mm under the pad plane -> palm raised %.1f deg" % (-best[5] * 1e3, out["raise_deg"]), flush=True)
    ctx.blackboard[key] = out
    return out


def slide_wrist(fp, p, heading_deg, tilt_deg=0.0):
    """World wrist Pose with the flat posture's pad centre at p, pad normal down, the palm raised by fp["raise_deg"] + tilt_deg about
    the pad line (compiled geoms: the pad spheres sit flush with the distal capsule, so beyond a few degrees the capsule end
    probably takes the load; not measurable from the contact log), fingers
    pointing `heading_deg` from +y toward -x (world, table plane)."""
    th = math.radians(heading_deg)
    f_w = np.array([-math.sin(th), math.cos(th), 0.0])
    t = math.radians(fp.get("raise_deg", 0.0) + tilt_deg)
    n_w = _unit(-UP * math.cos(t) - f_w * math.sin(t))
    R = FH.frame(fp["nrm"], n_w, fp["fwd"], f_w)
    return Pose(np.asarray(p, float) - R @ fp["c"], R)


def pad_forces(ctx, side, ents):
    """(distal finger links N, other hand links N) on the entities this tick. The contact log has no pad entities (pad spheres report
    as their distal link), so "pad" here means the long fingers' distal links (Index4 / Middle4 / Ring4 / Pinky4)."""
    S = _SN[side] + "Hand"
    Fp = Fo = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b in ents and a.startswith(S):
                if a[-1] == "4" and "Thumb" not in a:
                    Fp += float(c["force"])
                else:
                    Fo += float(c["force"])
    return Fp, Fo


class PadSlide(Skill):
    """Press the flat finger pads on a sheet's top with the ARM (force servo on the wrist height, F_press) and slide the sheet along
    `dirn` (world xy) until remaining(ctx) <= 0 (m, from the measured pose). The slide speed scales with the measured press; when
    the sheet lags the pads by `lag` m the hand lifts, re-plants on the measured sheet and goes on (<= tries). Start with the wrist
    near plan["pre"] (pads `h0` over the sheet). DONE: blackboard[key + "_slid"] = True; FAILED: tries used up / timeout."""
    name = "pad_slide"

    def __init__(self, side, obj, key, plan, remaining, *, F_press=2.5, F_touch=0.3, v=0.15, v_down=0.05, kv=0.008, lag=0.015,
                 tries=3, h0=0.012, lift=0.012, k_stop=4.0, lead=0.003, v_end=0.015, at=(0.0, 0.0), dirn=(0.0, -1.0, 0.0), entities=None, timeout_s=12.0, tau_f=0.05,
                 depth_max=0.012, verbose=True):
        self.side, self.obj, self.key, self.plan, self.remaining = side, obj, key, plan, remaining
        self.F_press, self.F_touch, self.v, self.v_down, self.kv, self.lag, self.tries = F_press, F_touch, v, v_down, kv, lag, tries
        self.h0, self.lift, self.at, self.e = h0, lift, np.asarray(at, float), _unit(dirn)
        self.ents = tuple(entities) if entities else (obj,)
        self.tau_f, self.depth_max, self.verbose, self.k_stop, self.lead, self.v_end = tau_f, depth_max, verbose, k_stop, lead, v_end
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s

    def _at_w(self, ctx):
        pos, R = PD.obj_pose(ctx, self.obj)
        return pos + R @ np.array([self.at[0], self.at[1], 0.0])

    def start(self, ctx):
        ArmDriver.of(ctx, self.side).claim(self)
        pl = self.plan(ctx) if callable(self.plan) else self.plan
        self.fp, self.R = pl["fp"], pl["R"]
        self.arm = PD._Arm(self.side)
        self.arm.start(ctx)
        self.t0, self.n, self.Ff, self.Fo = ctx.t, 0, 0.0, 0.0
        self.stats = dict(F_min=9e9, F_max=0.0, cap_max=0.0, lag_max=0.0)
        self._plant(ctx)

    def _plant(self, ctx):
        """(Re)start over the measured sheet point: pads h0 above it."""
        self.p_ref = self._at_w(ctx) + UP * 0.0
        self.s, self.b, self.phase, self.tp = 0.0, -self.h0, "over", ctx.t
        self.pc0 = self.arm.cmd_pose(ctx)[0]
        self.obj0 = self._at_w(ctx)
        self.n += 1

    def _pad_target(self):
        return self.p_ref + self.e * self.s - UP * self.b

    def step(self, ctx):
        bb = ctx.blackboard
        Fp, Fo = pad_forces(ctx, self.side, self.ents)
        a = min(1.0, ctx.dt / self.tau_f)
        self.Ff += a * (Fp - self.Ff); self.Fo += a * (Fo - self.Fo)
        F = self.Ff + self.Fo
        rem = float(self.remaining(ctx))
        ph = self.phase
        if ph == "over":                                   # blend from where the wrist is to h0 over the sheet point
            u = M.minjerk(min(1.0, (ctx.t - self.tp) / 0.4))
            tgt = self._pad_target() - self.R @ self.fp["c"] * 0.0
            Pw = tgt - self.R @ self.fp["c"]
            self.arm.go(ctx, self.pc0 + u * (Pw - self.pc0), self.R)
            if u >= 1.0:
                self.phase = "down"
        else:
            if ph == "down":
                self.b += self.v_down * ctx.dt
                if F > self.F_touch:
                    self.phase, self.tp = "press", ctx.t
                elif self.b > self.depth_max:
                    self.phase, self.tp = "lift", ctx.t; self.why = "no_touch"
            elif ph in ("press", "slide"):
                self.b = float(np.clip(self.b + np.clip(self.kv * (self.F_press - F), -self.v_down, self.v_down) * ctx.dt, -0.005, self.depth_max))
                if ph == "press" and (F > 0.3 * self.F_press or ctx.t - self.tp > 1.0):
                    self.phase, self.tp = "slide", ctx.t
                    self.obj0 = self._at_w(ctx); self.s0 = self.s
                if self.phase == "slide":
                    sc = float(np.clip(F / self.F_press, 0.15, 1.0)) * min(1.0, (ctx.t - self.tp) / 0.3)
                    vv = min(self.v * sc, self.k_stop * max(rem, 0.0) + self.v_end)      # the arm lags the command: slow down on the MEASURED remainder
                    self.s += vv * ctx.dt
                    lag = (self.s - self.s0) - float((self._at_w(ctx) - self.obj0) @ self.e)
                    st = self.stats
                    st["F_min"], st["F_max"], st["cap_max"], st["lag_max"] = min(st["F_min"], self.Ff), max(st["F_max"], self.Ff), max(st["cap_max"], self.Fo), max(st["lag_max"], lag)
                    if rem <= self.lead:
                        self.phase, self.tp, self.why = "lift", ctx.t, "done"
                    elif lag > self.lag:
                        self.phase, self.tp, self.why = "lift", ctx.t, "lag"
            elif ph == "lift":
                self.b -= 0.06 * ctx.dt
                if self.b <= -self.lift:
                    ctx.mark(skill=self.name, event=self.why, n=self.n, rem_mm=round(rem * 1e3, 1), **{k_: round(float(v_), 3) for k_, v_ in self.stats.items()})
                    if self.verbose:
                        print("TS slide", self.why, "t %.2f try %d rem %.1f mm" % (ctx.t, self.n, rem * 1e3), {k_: round(float(v_), 3) for k_, v_ in self.stats.items()}, flush=True)
                    if self.why == "done" or rem <= 0.002:
                        bb[self.key + "_slid"], bb[self.key + "_slide_stats"] = True, dict(self.stats, tries=self.n, t=ctx.t)
                        write(ctx, self.fp["q"])
                        return Status.DONE
                    if self.n >= self.tries:
                        bb[self.key + "_slide_failed"] = self.why
                        return Status.FAILED
                    self._plant(ctx)
                    write(ctx, self.fp["q"])
                    return Status.RUNNING
            self.arm.go(ctx, self._pad_target() - self.R @ self.fp["c"], self.R, correct=(self.phase == "down"))
        write(ctx, self.fp["q"])
        bb[self.key + "_slide_F"] = (self.Ff, self.Fo)
        return Status.RUNNING


def plan_slide(ctx, side, obj, *, at=(0.0, 0.0), heading_deg=None, tilt_deg=0.0, h0=0.012, trunk=False, via_y=-0.18, via_dz=0.07, posture_kw=None, verbose=True):
    """Plan-time: the flat posture + wrist poses over the sheet's point `at` (sheet frame) -> dict(fp, R, q_pre, q_via, err_mm).
    heading_deg None: the best of a few finger headings (IK error, then the least wrist deviation)."""
    fp = flat_posture(ctx, side, **(posture_kw or {}))
    pos, Ro = PD.obj_pose(ctx, obj)
    p = pos + Ro @ np.array([at[0], at[1], 0.0]) + UP * h0
    ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
    sg = 1.0 if side == "R" else -1.0
    best = None
    for hd in ([heading_deg] if heading_deg is not None else [sg * v for v in (20.0, 40.0, 0.0, 60.0)]):
        P = slide_wrist(fp, p, hd, tilt_deg)
        sol = FH.solve(ctx, side, P, fp["q"], ko, restarts=True, trunk=trunk)
        err = float(sol.pos_err_true_m) * 1e3
        dev = abs(math.degrees(sol.targets.get(f"{side}_wrist_dev", 0.0)))
        if verbose:
            print("TS slide plan heading", hd, "err mm %.1f" % err, "wrist flex/dev/pron", [round(math.degrees(sol.targets.get(f"{side}_{j}", 0.0))) for j in ("wrist_flex", "wrist_dev", "forearm_pron")], flush=True)
        sc = (err > 3.0, round(err) if err > 3.0 else 0, dev)
        if best is None or sc < best[0]:
            best = (sc, hd, P, sol, err)
    _, hd, P, sol, err = best
    q_pre = FH.arm_q(sol, side, fp["q"])
    Pv = Pose(np.array([P.p[0], min(P.p[1] - 0.10, via_y), P.p[2] + via_dz]), P.R)
    q_via = FH.chain(ctx, side, [Pv], [fp["q"]], ko, seed=q_pre, iters=120, trunk=trunk)[0][0]
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return dict(fp=fp, R=P.R, P_pre=P, q_pre=q_pre, q_via=q_via, err_mm=err, heading=hd)


# ======================================================================================================================
# The pick: slide to the edge (if needed), then the thumb-under edge pinch, lift, hold
# ======================================================================================================================
def edge_pick_steps(side, obj, *, key="ts", after=None, lift=0.10, hold_s=2.0, F_goal=3.0, T_reach=0.9, T_slide=0.7, T_lift=0.8,
                    inset=0.025, inset_frac=0.6, from_above=True, trunk=True, pinch_kw=None, set_back=False, in_range=None):
    """The thumb-under pinch of a sheet that overhangs the table edge (flatpinch.plan_edge with slidepick's thumb-under recipe, planned
    from the MEASURED pose at the first step's start), lift, hold. from_above: the hand is already over the table edge (after a
    PadSlide): the detour knot is 3.5 cm over the pre-pinch pose, not flatpinch's far knot in front of the table (that costs 2 s).
    Steps: <side>_reach, _slide, _seat, _grip (hand lane, blackboard key + "_fp_held"), _lift; set_back=True adds flatpinch's
    _down, _open, _out, _home (the sheet is laid back where it was taken)."""
    from . import flatpinch as FP
    from . import slidepick as SP

    def plan_fn(ctx):
        bb = ctx.blackboard
        if key + "_fp_plan" not in bb:
            g = SP.geom(ctx, obj)
            c = np.array([g["cxy"][0], g["cxy"][1], g["zt"] + 0.5 * g["H"]]) + g["e"] * (g["he"] - min(inset, inset_frac * max(g["overhang"], 0.004)))
            kw = dict(thick=g["H"], g_thumb=0.008, g_fing=0.022, fingers=2, headings=((-45, -30, -15) if side == "R" else (45, 30, 15)), tilts=(50, 65, 80),
                      shape=(PP.PinchShape.of(ctx, side) if in_range is None else PP.PinchShape.of(ctx, side, in_range=in_range)), close_frame=True, hits=True, hand_table_m=-0.004, table_clear=0.006,
                      back=0.07, level=True, trunk=trunk, key=key + "_fp")
            kw.update(pinch_kw or {})
            pl = FP.plan_edge(ctx, side, obj, c, [0, 0, -1], -g["e"], **kw)
            if from_above:
                qh = pl["shape"].q(pl["w_open"], kw["fingers"])
                Pv = Pose(np.asarray(pl["pre"].p, float) + np.array([0.0, 0.0, 0.035]), pl["pre"].R)
                sv = FH.solve(ctx, side, Pv, qh, FH.keep_outs(ctx, side), seed=pl["q_pre"], trunk=trunk)
                pl["q_via"] = FH.arm_q(sv, side, qh)
                ctx.kin.sync(ctx.obs["mj_qpos"])
            print(f"TS edge pinch: overhang {1e3 * g['overhang']:.0f} mm err {1e3 * pl['best']['err']:.1f} mm hd {pl['best']['hd']} tl {pl['best']['tl']}", flush=True)
        return bb[key + "_fp_plan"]

    return FP.pinch_lift_steps(side, obj, plan_fn, key=key + "_fp", lift=lift, hold_s=hold_s, F_goal=F_goal, set_back=set_back, T_reach=T_reach,
                               T_slide=T_slide, T_lift=T_lift, after=after), plan_fn


def slide_pick_steps(side, obj, half, *, key="ts", after=None, over=0.020, edge_y=0.0, at=(0.0, 0.006), T_reach=1.3, slide_kw=None, pick_kw=None,
                     plan_kw=None, slide=True):
    """reach -> PadSlide (the sheet's near edge `over` m past the table's near edge at world y = edge_y) -> edge_pick_steps.
    `half`: the sheet's half sizes (sheet frame, y toward the far side). slide=False: the sheet already overhangs. -> (steps, plan_fn).
    Step names: key + "_reach", key + "_slide", then edge_pick_steps' names."""
    from hoigenbench.skills.executor import Step, Skip
    half = np.asarray(half, float)
    st = {}

    def plan(ctx):
        if "p" not in st:
            st["p"] = plan_slide(ctx, side, obj, at=at, **(plan_kw or {}))
        return st["p"]

    def remaining(ctx):
        pos, R = PD.obj_pose(ctx, obj)
        return float(pos[1] - half[1] - (edge_y - over))                  # the sheet centre's near edge vs the goal line

    steps = []
    if slide:
        kw = dict(after=after) if after else {}
        steps += [Step(key + "_reach", FH.JointPath(side, lambda c: [plan(c)["q_via"], plan(c)["q_pre"]], T_reach, name=key + "_reach", claims=(side + "_arm", side + "_hand")), lane=side, **kw),
                  Step(key + "_slide", PadSlide(side, obj, key, plan, remaining, at=at, **(slide_kw or {})), lane=side, after=key + "_reach", on_fail=Skip())]
        after = key + "_slide"
    ps, plan_fn = edge_pick_steps(side, obj, key=key, after=after, from_above=slide, **(pick_kw or {}))
    return steps + ps, plan_fn


# ======================================================================================================================
# Hinged tab: seat with ONE anchored pad
# ======================================================================================================================
from . import sheethold as SH  # noqa: E402


class AnchorTabSeat(SH.TabSeat):
    """sheethold.TabSeat with the THUMB as a position anchor in the hold: its joint target stays where the seat left it and only the
    finger's force loop runs (the thumb's force is the reaction). Why (measured): padpinch's hold integrates a force
    error on BOTH sides, which is neutral in the common mode: any imbalance walks the two pads together across the part (a hinged
    80 deg tab + its 150 g cup crept 7 mm in 2.8 s at 7 N per pad while the wrist stood still). One anchored pad removes the mode.
    anchor: "thumb" (default) | "finger" | None (= TabSeat)."""
    name = "tab_seat"

    def __init__(self, *a, anchor="thumb", root_ki=4.0, root_kp=0.0, root_max=0.006, root_db=0.0008, **kw):
        super().__init__(*a, **kw)
        self.anchor, self.root_ki, self.root_max, self._c, self._W = anchor, float(root_ki), float(root_max), np.zeros(3), None
        self.root_db, self.root_kp = float(root_db), float(root_kp)

    def _hold_tick(self, ctx):
        """root_ki > 0: the ARM is in the loop too: the wrist is trimmed (integral, translation only, <= root_max) so that the part's
        root stays where it was in the world when the seat ended (a pinch that pushes the part's base away is pulled back)."""
        if self.root_ki > 0.0 or self.root_kp > 0.0:
            if self._W is None:
                self._W = (np.asarray(self.W0[0], float).copy(), self.W0[1])
            e = np.asarray(self.T0[0], float) - np.asarray(self.pose_fn(ctx)[0], float)
            ne = float(np.linalg.norm(e))
            e = e * max(0.0, 1.0 - self.root_db / max(ne, 1e-9))      # dead band: a base that sticks 0.5 mm off must not wind the trim up
            self._c = (self._c + self.root_ki * ctx.dt * e) if self.root_kp <= 0.0 else self.root_kp * e     # root_kp: proportional (no wind-up)
            n = float(np.linalg.norm(self._c))
            if n > self.root_max:
                self._c *= self.root_max / n
            self.W0 = (self._W[0] + self._c, self._W[1])
        return super()._hold_tick(ctx)

    def start(self, ctx):
        super().start(ctx)
        gr, me = self.grip, self
        tick = gr.force_tick
        self._Fa = None

        def force_tick(ctx_, F_goal=None):
            if me.phase != "hold" or me.anchor is None:
                return tick(ctx_, F_goal=F_goal)
            if me._Fa is None:
                me._Fa = float(gr.Fc[me.anchor])
            tick(ctx_, F_goal=F_goal)
            gr.Fc[me.anchor] = me._Fa
        gr.force_tick = force_tick
