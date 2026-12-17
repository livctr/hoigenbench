"""wallet_card_cash card stage by a KEY pinch (thumb pad on top, the index's radial side under the card's
overhanging strip, phalanx along the table edge) planned from the measured card, then KeySeat's motion() hook carries the card:
lift, attitude servo (card frame -> wallet frame, about the pinch point), closed-loop lead-edge servo to the slot mouth and in,
hold, open, drop the hand away, withdraw along the index, home."""
import math, os
import numpy as np
from _lib import keypinch as KP, keyseat as KS, padpinch as PD, edgepinch as EP, finehand as FH
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose
E = os.environ.get
g = lambda k, d: float(E(k, str(d)))
T_CARD = 0.0008


def _rot(a, th):
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def sm(u):
    u = min(1.0, max(0.0, u)); return u * u * (3 - 2 * u)


LIFT0 = g("WK_LIFT", 0.03)


def key_steps(slot_geo, CH, after=None, obj="card", T=T_CARD, pfx="R_k", key="k", pe="WK_", home=True):
    """Generalized (obj / T / step prefix / KeySeat key / env-knob prefix pe falling back to WK_); defaults = the card stage."""
    def Ep(k, d=None):
        return E(pe + k[3:], E(k, d)) if pe != "WK_" else E(k, d)
    def g(k, d):
        return float(Ep(k, str(d)))
    ST = {}
    S = "R"

    def face(ctx):
        pos, Rm = PD.obj_pose(ctx, obj)
        pos, Rm = np.asarray(pos, float), np.asarray(Rm, float)
        h = (CH[0], CH[1])
        ax = [Rm[:, i] for i in range(2)]
        iy = int(np.argmax([abs(a[1]) for a in ax])); ix = 1 - iy
        out = ax[iy] * (-1.0 if ax[iy][1] > 0 else 1.0)
        ex = ax[ix] * (1.0 if ax[ix][0] > 0 else -1.0)
        c = pos + out * (h[iy] - g("WK_IN", 0.007)) + ex * g("WK_ALONGX", 0.0)
        th = math.radians(g("WK_PHYAW", 0.0))
        if abs(th) > 1e-6:     # yaw the phalanx toward the sheet's middle so the pinch LINE passes through the COM
            s = h[iy] - g("WK_IN", 0.007)          # (a key pinch is a hinge about its contact line: the 2 g notes sagged off it)
            c = pos + out * s + ex * (s * math.cos(th) / math.sin(th) + g("WK_ALONGX", 0.0))
            d = -ex * math.cos(th) - out * math.sin(th)
            return c, -Rm[:, 2] * (1.0 if Rm[2, 2] > 0 else -1.0), d / np.linalg.norm(d)
        return c, -Rm[:, 2] * (1.0 if Rm[2, 2] > 0 else -1.0), -ex

    def shape(ctx):
        ks = KP.KeyShape.of(ctx, S)
        if Ep("WK_TUCK"):     # a tighter fist behind the index (the middle finger met the table's front face at frac 0.56)
            ks.tuck = tuple(float(v) for v in Ep("WK_TUCK").split("/"))
        return ks

    def lead(ctx):
        o = ctx.scene.obj(obj)
        return np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([0.0, CH[1], 0.0])

    def frac(ctx):
        m, _, Rw = slot_geo(ctx)
        return float(Rw[:, 1] @ (lead(ctx) - m)) / (2 * CH[1])

    def knots(ctx):
        if "q" not in ST:
            ks = shape(ctx)
            P = KS.poses(ctx, ks, face(ctx), T, clear=g("WK_CLR", 0.005), drop=g("WK_DROP", 0.05), pad_true=True)
            qh = ks.q(T + 0.014)
            ko = FH.keep_outs(ctx, S)
            if g("WK_FRONT", 1.0) > 0:     # enter from the front (index slides +y under the overhang), not along the phalanx
                P["pre"] = Pose(np.asarray(P["down"].p, float) + np.array([0.0, -g("WK_FRONT", 0.035), 0.0]), P["down"].R)
            s1 = FH.solve(ctx, S, P["pre"], qh, ko, trunk=False)
            if s1.pos_err_m > 0.003 and g("WK_RETRY", 0) > 0:     # the notes' pre from home needs a global retry
                s1b = FH.solve(ctx, S, P["pre"], qh, ko, trunk=False, iters=500, restarts=True)
                print(f"WKEY pre retry {1e3 * s1.pos_err_m:.1f} -> {1e3 * s1b.pos_err_m:.1f} mm", flush=True)
                s1 = s1b if s1b.pos_err_m < s1.pos_err_m else s1
            q1 = FH.arm_q(s1, S, qh)
            pv1 = Pose(np.asarray(P["pre"].p, float) + np.array([0.0, -g("WK_V1Y", 0.04), 0.0]), P["pre"].R)
            sv1 = FH.solve(ctx, S, pv1, qh, ko, seed=q1, trunk=False, **({"iters": 500, "restarts": True} if g("WK_RETRY", 0) > 0 else {}))
            pv = Pose(np.asarray(P["pre"].p, float) + np.array([0.0, -g("WK_V0Y", 0.12), g("WK_V0Z", 0.06)]), P["pre"].R)
            s0 = FH.solve(ctx, S, pv, qh, ko, seed=FH.arm_q(sv1, S, qh), trunk=False, **({"iters": 500, "restarts": True} if g("WK_RETRY", 0) > 0 else {}))
            ST["q"] = [FH.arm_q(s0, S, qh), FH.arm_q(sv1, S, qh), q1]
            if g("WK_GATE", 1) > 0:    # plan-time gate: the wrist at the insert targets (card translated, attitude kept)
                m, _, Rw = slot_geo(ctx)
                ld = lead(ctx)
                seed = q1
                for nm, oy, oz, gdx in [("lift", None, None, 0.0)] + [(f"{a}@dx{x}", oy_, 0.0005, float(x)) for x in Ep("WK_GDX", "0").split("/") for a, oy_ in (("mouth-5", -0.005), ("frac.64", 0.64 * 2 * CH[1]))]:
                    dl = np.array([0.0, 0.0, LIFT0]) if oy is None else (m + Rw[:, 1] * oy + Rw[:, 2] * oz) - ld + np.array([gdx, g("WK_GDY", 0.0), g("WK_GDZ", 0.0)])
                    pw = np.asarray(P["seat"].p, float) + dl
                    yw = math.radians(g("WK_GYAW", 0.0)) if oy is not None else 0.0
                    Rz = np.array([[math.cos(yw), -math.sin(yw), 0.0], [math.sin(yw), math.cos(yw), 0.0], [0.0, 0.0, 1.0]])
                    piv = ld + dl
                    pg = Pose(piv + Rz @ (pw - piv), Rz @ np.asarray(P["seat"].R, float))
                    sg = FH.solve(ctx, S, pg, ks.q(T), ko, seed=seed, trunk=False)
                    seed = FH.arm_q(sg, S, qh)
                    if nm.startswith(Ep("WK_BIASAT", "mouth-5")):
                        ST["qb"] = {k: float(v) for k, v in sg.targets.items() if k.startswith("R_")}
                    mg = {k: round(v, 1) for k, v in (sg.margins or {}).items() if k.startswith("R_") and not any(f in k for f in ("index", "middle", "ring", "little", "thumb")) and v < 20}
                    el = {k: round(math.degrees(v), 1) for k, v in sg.targets.items() if k.startswith("R_") and ("elbow" in k or "wrist" in k or "shoulder" in k)}
                    print(f"WGATE {nm} dl {np.round(dl, 3).tolist()} err {1e3 * sg.pos_err_m:.1f} mm rot {math.degrees(sg.rot_err_rad):.1f} margins<20 {mg} q {el}", flush=True)
            print(f"WKEY v1 err {1e3 * sv1.pos_err_m:.1f}", flush=True)
            ctx.kin.sync(ctx.obs["mj_qpos"])
            print(f"WKEY pre {np.round(P['pre'].p, 3).tolist()} seat {np.round(P['seat'].p, 3).tolist()} err_mm pre {1e3 * s1.pos_err_m:.1f} via {1e3 * s0.pos_err_m:.1f}", flush=True)
        return ST["q"]

    LIFT, T_L = g("WK_LIFT", 0.03), g("WK_TL", 0.8)
    KA, ROTMAX = g("WK_KA", 3.0), math.radians(g("WK_ROTMAX", 40))
    D_IN, ZG = g("WK_DIN", 0.034), g("WK_ZG", 0.0005)
    targets = [(-g("WK_SB", 0.010), g("WK_SZ", 0.012), 0.004, 0.12, 4.0), (-0.005, ZG, 0.0008, g("WK_VM2", 0.04), g("WK_TMO2", 3.0)), (D_IN, ZG, 0.002, 0.03, 3.0)]
    if Ep("WK_VIA"):     # via point(s) "oy/oz[,oy/oz]" (mouth frame) so the carried card clears the opened left leaf
        targets = [(float(v.split("/")[0]), float(v.split("/")[1]), 0.008, g("WK_VV", 0.15), 4.0) for v in Ep("WK_VIA").split(",")] + targets
    PB = g("WK_PLACEBACK", 0.0)     # lift, hold PB s, set back down where it was, release (no carry): the notes carry pops
    if PB > 0:
        targets = []
    NT = len(targets)

    def motion(ctx, th):
        bb = ctx.blackboard
        if th < 0.3:
            return None
        dt = ctx.dt
        if "R" not in ST:
            ST.update(R=np.eye(3), ds=np.zeros(3), ph=0, t_ph=ctx.t, t_ok=None, t_end=None)
        if Ep("WK_TUCK2") and th > 0.3 + T_L and not ST.get("tk"):
            ST["tk"] = True
            shape(ctx).tuck = tuple(float(v) for v in Ep("WK_TUCK2").split("/"))
            print(f"WKEY tuck -> {shape(ctx).tuck} at t {ctx.t:.2f}", flush=True)
        d = np.array([0.0, -g("WK_LIFTY", 0.0), LIFT]) * sm((th - 0.3) / T_L)
        if PB > 0:
            d = d - np.array([0.0, -g("WK_LIFTY", 0.0), LIFT - g("WK_PBZ", 0.002)]) * sm((th - 0.3 - T_L - PB) / T_L)
        # attitude: card z -> wallet z, card x -> wallet x (signs matched), about the pinch point
        Rc = np.asarray(ctx.scene.obj(obj).R, float)
        _, _, Rw = slot_geo(ctx)
        zc = Rc[:, 2] * (1.0 if Rc[:, 2] @ Rw[:, 2] > 0 else -1.0)
        xc = Rc[:, 0] * (1.0 if Rc[:, 0] @ Rw[:, 0] > 0 else -1.0)
        e = np.cross(zc, Rw[:, 2]) + np.cross(xc, Rw[:, 0])
        s = float(np.linalg.norm(e))
        ang_err = math.degrees(math.asin(min(1.0, s / 1.0)))
        if th > g("WK_ROT0", 0.6) and s > 1e-5:
            Rn = _rot(e / s, KA * math.asin(min(1.0, s)) * dt) @ ST["R"]
            if math.acos(float(np.clip((np.trace(Rn) - 1) / 2, -1, 1))) <= ROTMAX:
                ST["R"] = Rn
        # lead-edge servo (after the lift)
        if th > 0.3 + T_L and ST["ph"] < len(targets):
            oy, oz, tol, vmax, tmo = targets[ST["ph"]]
            m, _, Rw = slot_geo(ctx)
            tgt = m + Rw[:, 1] * oy + Rw[:, 2] * oz
            err = tgt - lead(ctx)
            v = g("WK_G", 3.0) * err
            n = float(np.linalg.norm(v))
            if n > vmax:
                v = v * vmax / n
            ST["ds"] = ST["ds"] + v * dt
            en = float(np.linalg.norm(err))
            ok = en < tol and (ST["ph"] != NT - 2 or ang_err < g("WK_RTOL", 1.5))
            ST["t_ok"] = (ST["t_ok"] or ctx.t) if ok else None
            done_ph = (ST["t_ok"] is not None and ctx.t - ST["t_ok"] > 0.15) or ctx.t - ST["t_ph"] > tmo
            if ST["ph"] == NT - 1 and frac(ctx) >= g("WK_FSTOP", 0.64):
                done_ph = True
            if ST["ph"] == NT - 1:      # stall stop (the thumb meets the pocket panel): no integrator wind-up into it
                hist = ST.setdefault("fh", [])
                hist.append((ctx.t, frac(ctx)))
                old_ = [f for t_, f in hist if ctx.t - t_ >= g("WK_STALLT", 0.4)]
                if ctx.t - ST["t_ph"] > 0.6 and old_ and frac(ctx) - old_[-1] < g("WK_STALLF", 0.01):
                    print(f"WKEY stall at frac {frac(ctx):.3f}", flush=True)
                    done_ph = True
            if done_ph:
                print(f"WKEY t {ctx.t:.2f} phase {ST['ph']} done err {1e3 * en:.1f} mm ang {ang_err:.1f} deg frac {frac(ctx):.2f} timeout {ctx.t - ST['t_ph'] > tmo}", flush=True)
                ST.update(ph=ST["ph"] + 1, t_ph=ctx.t, t_ok=None)
        if ST["ph"] >= len(targets) and (PB <= 0 or th > 0.3 + 2 * T_L + PB):
            if ST["t_end"] is None:
                ST["t_end"] = ctx.t
            if ctx.t - ST["t_end"] > g("WK_HOLD", 0.6):
                if g("WK_TREL", 0) > 0 and not bb.get(key + "_open"):
                    seat.w_open = seat.w      # KeySeat's open aperture swings the index up through the card: no-op it
                bb[key + "_open"] = True
        if int(round(ctx.t / dt)) % int(g("WK_PRN", 50)) == 0:
            print(f"WKEY ik {1e3 * getattr(ST.get('arm'), 'ik_err', -1e-3):.1f} t {ctx.t:.2f} th {th:.2f} ph {ST['ph']} lead {np.round(lead(ctx), 4).tolist()} frac {frac(ctx):.2f} ang {ang_err:.1f} F {[round(v, 1) for v in bb.get(key + '_F', (0, 0, 0))]} slip {bb.get(key + '_slip_mm', 0):.1f}", flush=True)
        d = d + ST["ds"]
        Ws = bb[key + "_Ws"][0]
        d = d + KS.about(Ws + d, bb[key + "_c"] + d, ST["R"])
        return d, ST["R"]

    def out1(ctx):
        ctx.kin.sync(ctx.obs["mj_qpos"])
        w0 = np.asarray(ctx.kin.wrist(S).p, float)
        return [w0 + np.array([0.0, -g("WK_OBY", 0.004), -g("WK_ODN", 0.010)])]

    def out2(ctx):
        ctx.kin.sync(ctx.obs["mj_qpos"])
        w0 = np.asarray(ctx.kin.wrist(S).p, float)
        return [w0 + np.array([g("WK_OSX", 0.06), 0.0, 0.0]), w0 + np.array([g("WK_OSX", 0.06), -0.05, 0.02])]

    seat = KS.KeySeat(S, shape, key, face, t=T, entities=(obj,), F_goal=g("WK_F", 6.0), clear=g("WK_CLR", 0.005),
                      drop=g("WK_DROP", 0.05), motion=motion, slip_mm=g("WK_SLIP", 12.0), pad_true=True, timeout_s=40.0)
    _st0 = seat.step
    def _st(ctx, _st0=_st0):
        r = _st0(ctx)
        if "FAIL" in str(r):
            print(f"WKEY {pfx}seat FAILED t {ctx.t:.2f} lost {ctx.blackboard.get(key + '_lost')} slip {ctx.blackboard.get(key + '_slip_mm', 0):.1f} F {ctx.blackboard.get(key + '_F')}", flush=True)
        return r
    seat.step = _st
    if g("WK_BIAS", 0) > 0:
        seat.arm = BiasArm(S, ST, g("WK_BIAS", 0)); ST["arm"] = seat.arm
    elif g("WK_IK", 1) > 0:
        seat.arm = IKArm(S, every=int(g("WK_IKEVERY", 6)), dq_tick=g("WK_DQT", 0.012)); ST["arm"] = seat.arm; seat.arm.hq_fn = lambda c: shape(c).q(T)
    kw = dict(after=after) if after else {}
    def thumb_up(ctx):     # the thumb alone lifts off the card (cmc / mcp / ip extend), the index stays under it
        qc = FH.commanded(ctx, [f"{S}_thumb_cmc_flex", f"{S}_thumb_mcp_flex", f"{S}_thumb_ip_flex"]) if hasattr(FH, "commanded") else PD.commanded(ctx, [f"{S}_thumb_cmc_flex", f"{S}_thumb_mcp_flex", f"{S}_thumb_ip_flex"])
        dl = [math.radians(float(v)) for v in Ep("WK_TUP", "-15/-20/-20").split("/")]
        return {k: v + d_ for (k, v), d_ in zip(qc.items(), dl)}
    rel = [Step(pfx + "tup", LazyHandTo(S, thumb_up, T=g("WK_TREL", 0.5)), lane=S, after=pfx + "seat")] if g("WK_TREL", 0) > 0 else []
    out1_after = pfx + "tup" if rel else pfx + "seat"
    return [Step(pfx + "reach", FH.JointPath(S, knots, T=g("WK_TREACH", 1.8)), lane=S, **kw),
            Step(pfx + "seat", seat, lane=S, after=pfx + "reach")] + rel + [
            Step(pfx + "out1", EP.CartPath(S, out1, T=0.5, hold_s=0.05), lane=S, after=out1_after),
            Step(pfx + "out2", EP.CartPath(S, out2, T=1.0), lane=S, after=pfx + "out1"),
            Step(pfx + "home", FH.JointHome(S, T=1.6), lane=S, after=pfx + "out2", overlap_s=0.1)][:None if home else -1]
    return [Step(pfx + "reach", FH.JointPath(S, knots, T=g("WK_TREACH", 1.8)), lane=S, **kw),
            Step(pfx + "seat", seat, lane=S, after=pfx + "reach"),
            Step(pfx + "out1", EP.CartPath(S, out1, T=0.5, hold_s=0.05), lane=S, after=pfx + "seat"),
            Step(pfx + "out2", EP.CartPath(S, out2, T=1.0), lane=S, after=pfx + "out1"),
            Step(pfx + "home", FH.JointHome(S, T=1.6), lane=S, after=pfx + "out2", overlap_s=0.1)]


class IKArm(PD._Arm):
    """Once the key pinch holds, the wrist goal is reached by IK WITH body / table keep-outs (FH.solve, seeded from the
    current command, every `every` ticks) and the arm joints slew toward it (<= dq_tick rad per tick), so the elbow does not
    swivel into the chest as the plain damped-Jacobian servo did (Chest-RightArm 190-238 N)."""

    def __init__(self, side, every=6, dq_tick=0.012, **kw):
        super().__init__(side, **kw)
        self.every, self.dq_tick, self.n, self.qt = int(every), float(dq_tick), 0, None

    def go(self, ctx, p, R, correct=True):
        if not ctx.blackboard.get("k_held"):
            e = super().go(ctx, p, R, correct)
        if int(round(ctx.t / ctx.dt)) % 50 == 25:
            pc, _ = self.cmd_pose(ctx)
            print(f"WARM t {ctx.t:.2f} meas_err {1e3 * e:.1f} corr {np.round(1e3 * self.corr, 1).tolist()} goal-cmd {np.round(1e3 * (np.asarray(p) + self.corr - pc), 1).tolist()} q {[round(math.degrees(self.qc[n_]), 1) for n_ in self.names]}", flush=True)
        return e
        try:
            return self._go(ctx, p, R, correct)
        except Exception:
            import traceback, sys
            traceback.print_exc(); sys.stdout.flush(); raise

    def _go(self, ctx, p, R, correct=True):
        pm, _ = self.meas(ctx)
        err = np.asarray(p, float) - pm
        if correct:
            self.corr = self.corr + self.ki * ctx.dt * err
            nn = float(np.linalg.norm(self.corr))
            if nn > self.corr_max:
                self.corr *= self.corr_max / nn
        goal = np.asarray(p, float) + self.corr
        if self.qt is None or self.n % self.every == 0:
            hq = self.hq_fn(ctx)
            ko = FH.keep_outs(ctx, self.side, table=bool(g("WK_KOTAB", 0)))
            try:
                s = FH.solve(ctx, self.side, Pose(goal, np.asarray(R, float)), hq, ko, seed={**hq, **self.qc}, iters=int(g("WK_IKIT", 60)))
            except Exception:
                import traceback, sys
                traceback.print_exc(); sys.stdout.flush(); raise
            self.qt = {k: float(s.targets[k]) for k in self.names if k in s.targets}
            self.ik_err = float(s.pos_err_m)
            dmax = max(abs(v - self.qc[k]) for k, v in self.qt.items())
            if self.n == 0 or self.n % 60 == 0:
                print(f"WKEY ikarm t {ctx.t:.2f} err {1e3 * self.ik_err:.1f} mm jump {math.degrees(dmax):.1f} deg", flush=True)
        self.n += 1
        ks_ = list(self.qt)
        dv = np.array([self.qt[k] - self.qc[k] for k in ks_])
        nv = float(np.linalg.norm(dv))
        if nv > self.dq_tick:
            dv *= self.dq_tick / nv
        for k, v in zip(ks_, dv):
            self.qc[k] += float(v)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        from hoigenbench.skills.reach import write
        write(ctx, self.qc)
        return float(np.linalg.norm(err))


class BiasArm(PD._Arm):
    """The hold's damped-Jacobian wrist servo plus a posture pull toward the plan-time IK solution of the insert
    (ST["qb"], solved WITH body / table keep-outs): each tick the arm joints move kb*dt of the way to it, and the
    Jacobian iterations then restore the wrist goal, so the redundancy (elbow swivel) settles where the IK put it."""
    def __init__(self, side, ST, kb, **kw):
        super().__init__(side, **kw); self.ST, self.kb = ST, kb

    def go(self, ctx, p, R, correct=True):
        qb = self.ST.get("qb")
        if not getattr(self, "_pr", False):
            self._pr = True
            print(f"WBIAS qb {len(qb or {})} names {len(self.names)} common {len(set(self.names) & set(qb or {}))} {self.names}", flush=True)
        if qb and getattr(self, "qc", None):
            a = min(1.0, self.kb * ctx.dt)
            for n_ in self.names:
                if n_ in qb:
                    self.qc[n_] += a * (qb[n_] - self.qc[n_])
        e = super().go(ctx, p, R, correct)
        if int(round(ctx.t / ctx.dt)) % 50 == 25:
            pc, _ = self.cmd_pose(ctx)
            print(f"WARM t {ctx.t:.2f} meas_err {1e3 * e:.1f} corr {np.round(1e3 * self.corr, 1).tolist()} goal-cmd {np.round(1e3 * (np.asarray(p) + self.corr - pc), 1).tolist()} q {[round(math.degrees(self.qc[n_]), 1) for n_ in self.names]}", flush=True)
        return e


class LazyHandTo(FH.HandTo):
    """FH.HandTo with the goal computed at start (HandTo's __init__ copies q_goal with dict())."""
    def __init__(self, side, fn, T=0.4, **kw):
        super().__init__(side, {}, T=T, **kw); self.fn = fn

    def start(self, ctx):
        self.q1 = self.fn(ctx)
        print(f"WKEY thumb_up {[(k, round(math.degrees(v), 1)) for k, v in self.q1.items()]}", flush=True)
        return super().start(ctx)
