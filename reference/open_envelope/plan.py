"""open_envelope body plan (2026-11-30; 2026-12-03: task v3 layout, armplan slit posture). WORK IN PROGRESS.

R: flatpick side TIP pinch of the opener handle (thumb vs index + middle tips, the opener stays flat as it lay) -> lift ->
   carry outside the +x corner -> lower the tip to OE_ZT over the desk, OE_IN inside the top edge, pitched OE_PITCH tip
   down -> slit: one smooth joint path along -x (knots from IK on the in-hand pose measured after the lift) -> lift the
   blade along an arc about the strip's hinge (rolls the cut fold open) -> put the opener down right of the envelope.
L: fingertips (index + middle pads) press the envelope's left margin through the slit (steady), then lift.
Poses from scene constants + IK (wrist from the measured in-hand pose). No state writes.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import armplan as AP  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import flatpick as FK  # noqa: E402
from _lib import inhand as IH  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import posture as PO  # noqa: E402
from _lib.tipservo import TipServo  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

E = os.environ.get
S, L, OBJ, ENV = "R", "L", "opener", "envelope"
UP = np.array([0.0, 0.0, 1.0])
STAGE = int(E("OE_STAGE", "9"))
TIP = np.array([0.115, 0.0, 0.001])            # catalog blade tip (opener frame)
HX, HY, HT = 0.2413 / 2, 0.1048 / 2, 0.006      # envelope half length / half width / height (e4 ENVELOPE)
DSTRIP = 0.026                                  # f9 strip depth (hinge line at HY - D)
IN = float(E("OE_IN", "0.0015"))
ZT = float(E("OE_ZT", "0.005"))
PITCH = math.radians(float(E("OE_PITCH", "4")))
X0 = float(E("OE_X0", "0.020"))
X1 = float(E("OE_X1", "0.012"))
TS = float(E("OE_TS", "14.0"))
NK = int(E("OE_NK", "12"))
ALONG = float(E("OE_ALONG", "-0.062"))          # pinch centre on the handle (opener local x ~ -0.062)
GRIP_N = float(E("OE_N", "2.0"))
LZ = float(E("OE_LZ", "0.0025"))               # L pad point height above the envelope top (pad radius minus press)
LX = float(E("OE_LX", "0.020"))                 # L pads this far inside the envelope's left end
LY = float(E("OE_LY", "0.030"))                 # L pads this far below the hinge line
EFF = {f"{S}_{d}": float(E("OE_EFFT", "0.05")) for d in ("thumb", "index", "middle", "ring", "little")}     # transport grip effort
EFFS = {f"{S}_{d}": float(E("OE_EFFS", "0.08")) for d in ("thumb", "index", "middle", "ring", "little")}    # slitting grip effort
KEY = f"flatpick_{S}_{OBJ}"


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def env_pose(ctx):
    o = ctx.scene.obj(ENV)
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def obj_pose(ctx, name):
    import mujoco
    m, d = ctx.kin.m, None
    o = ctx.scene.obj(name)
    return np.asarray(o.pos, float), np.asarray(o.R, float)


class Hold(Skill):
    """Hold this arm + hand at the present command (stiffness 1 written every tick) until until(ctx)."""
    name = "hold"

    def __init__(self, side, until, timeout_s=60.0, name=None, efforts=None, tmax=None):
        self.side, self.until, self.timeout_s, self.efforts, self.tmax = side, until, timeout_s, dict(efforts or {}), tmax
        self.claims = (f"{side}_arm", f"{side}_hand")
        if name:
            self.name = name

    def start(self, ctx):
        FH.ArmDriver.of(ctx, self.side).claim(self)
        names = FH.arm_names(ctx.info, self.side) + FH.hand_names(ctx.info, self.side)
        self.q = FH.commanded(ctx, names)
        self.t0 = ctx.t

    def step(self, ctx):
        if FH.ArmDriver.of(ctx, self.side).superseded(self):
            return Status.DONE
        FH.write(ctx, self.q)
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        ctx.cmd.stiff(f"{self.side}_hand", 1.0)
        for ch, e in self.efforts.items():
            ctx.cmd.effort(ch, e)
        if self.tmax is not None and ctx.t - self.t0 > self.tmax:
            return Status.DONE
        return Status.DONE if self.until(ctx) else Status.RUNNING


class SlitServo(Skill):
    """The slit as a closed-loop tip path: nominal joint knots (trunk + arm, from IK) interpolated on a min-jerk progress;
    the MEASURED blade tip's error across the path (y, z) is integrated (gain / s) into the IK target, re-solved arm-only
    on the nominal trunk every `every` ticks. Sensing = the held opener's pose (legitimate: what the hand feels / sees)."""
    name = "slit_servo"

    def __init__(self, side, plan_fn, tip_fn, T, gain=3.0, every=3, lim=0.010, efforts=None, name=None, on_done=None,
                 trunk_ik=False, kw=None, trunk_rate_deg=12.0, arm_kw=None):
        self.arm_kw = dict(arm_kw or {})
        self.trunk_ik, self.kw, self.trate = trunk_ik, dict(kw or {}), math.radians(trunk_rate_deg)
        self.tq = None
        self.side, self.plan_fn, self.tip_fn, self.T = side, plan_fn, tip_fn, float(T)
        self.gain, self.every, self.lim, self.efforts = gain, every, lim, dict(efforts or {})
        self.claims = (f"{side}_arm", f"{side}_hand", "trunk")
        self.on_done = on_done
        self.timeout_s = self.T + 6.0
        if name:
            self.name = name

    def start(self, ctx):
        try:
            self._start(ctx)
        except Exception:
            import traceback
            traceback.print_exc()
            raise

    def _start(self, ctx):
        FH.ArmDriver.of(ctx, self.side).claim(self)
        d = self.plan_fn(ctx)        # {"Q": [q dict], "P": [tip target], "W": fn(p_tip, k_float) -> wrist Pose, "hq": hand q, "ko": ko}
        self.d = d
        names = sorted(set().union(*[set(q) for q in d["Q"]]))
        q0 = FH.commanded(ctx, names)
        self.names = names
        rows, prev = [], dict(q0)
        for q in d["Q"]:
            prev = {**prev, **q}
            rows.append([prev[n] for n in names])
        self.Q = np.array([[q0[n] for n in names]] + rows)
        self.P = np.array([d["P0"]] + list(d["P"]))
        self.tau, self.k, self.corr = 0.0, 0, np.zeros(3)
        self.q_arm = None
        self.t_done = None

    def _interp(self, A, s_):
        x = s_ * (len(A) - 1)
        i = int(min(len(A) - 2, max(0, math.floor(x))))
        f = x - i
        return A[i] + f * (A[i + 1] - A[i]), i + f

    def step(self, ctx):
        try:
            return self._step(ctx)
        except Exception:
            import traceback
            traceback.print_exc()
            raise

    def _step(self, ctx):
        if FH.ArmDriver.of(ctx, self.side).superseded(self):
            return Status.DONE
        from hoigenbench.skills import motion as M_
        self.tau = min(1.0, self.tau + ctx.dt / self.T)
        s_ = M_.minjerk(self.tau)
        qn, kf = self._interp(self.Q, s_)
        pref, _ = self._interp(self.P, s_)
        q = dict(zip(self.names, map(float, qn)))
        pm = self.tip_fn(ctx)
        e = pref - pm
        e[0] = 0.0
        self.corr = np.clip(self.corr + self.gain * ctx.dt * e, -self.lim, self.lim)
        self.k += 1
        if self.k % self.every == 0 or self.q_arm is None:
            trn = {n: v for n, v in q.items() if n.split("_")[0] in ("Spine1", "Spine2", "Chest")}
            seed = dict(q, **(self.tq or {})) if self.trunk_ik else q
            sol = FH.solve(ctx, self.side, self.d["W"](pref + self.corr, kf), self.d["hq"], self.d["ko"], seed=seed, iters=12, restarts=False,
                           trunk=self.trunk_ik, **(self.kw if self.trunk_ik else self.arm_kw))
            self.q_arm = {n: float(v) for n, v in FH.arm_q(sol, self.side, self.d["hq"]).items() if n.split("_")[0] not in ("Spine1", "Spine2", "Chest")}
            if self.trunk_ik:
                new_t = {n: float(v) for n, v in sol.targets.items() if n.split("_")[0] in ("Spine1", "Spine2", "Chest")}
                prev = self.tq or {n: q[n] for n in new_t if n in q}
                dmax = self.trate * ctx.dt * self.every
                self.tq = {n: prev.get(n, v) + float(np.clip(v - prev.get(n, v), -dmax, dmax)) for n, v in new_t.items()}
        q.update(self.q_arm)
        if self.trunk_ik and self.tq:
            q.update(self.tq)
        FH.write(ctx, q)
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        for ch, ef in self.efforts.items():
            ctx.cmd.effort(ch, ef)
        if self.k % 30 == 0:
            ctx.mark(skill=self.name, event="servo", s=round(s_, 3), e_mm=np.round(e * 1e3, 1).tolist(), corr_mm=np.round(self.corr * 1e3, 1).tolist())
        if self.tau >= 1.0:
            if self.t_done is None:
                self.t_done = ctx.t
            if ctx.t - self.t_done > 0.2:
                if self.on_done:
                    self.on_done(self, ctx)
                return Status.DONE
        return Status.RUNNING


class Mon(Skill):
    """Log lane: blade tip in the envelope frame, envelope slip, L / R forces."""
    name = "mon"

    def __init__(self, every=0.25, T=75.0):
        self.every, self.T = every, T
        self.claims = ()

    def start(self, ctx):
        self.t0, self.next = ctx.t, ctx.t
        self.pe0 = None
        self.li = 0

    def step(self, ctx):
        lg = getattr(ctx, "log", [])
        while getattr(self, "li", 0) < len(lg):
            e_ = lg[self.li]
            self.li = getattr(self, "li", 0) + 1
            if "step" in e_ or e_.get("event") in ("wp", "at", "fix", "until", "touch", "squeezed", "servo"):
                print("EV", {k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in e_.items()}, flush=True)
        if ctx.t >= self.next:
            self.next += self.every
            try:
                po, Ro = obj_pose(ctx, OBJ)
                pe, Re = env_pose(ctx)
                if self.pe0 is None:
                    self.pe0 = pe.copy()
                tip = Re.T @ (po + Ro @ TIP - pe)
                fl = {}
                for c in ctx.obs["contacts"]:
                    for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                        if a.startswith(("Left", "Right")) and (b.startswith(ENV) or b.startswith(OBJ) or b.startswith("letter") or "table" in b):
                            k = a[:5] + ":" + b.split("_")[0]
                            fl[k] = round(fl.get(k, 0.0) + float(c["force"]), 2)
                    if (c["a"].startswith(OBJ) and c["b"].startswith(ENV)) or (c["b"].startswith(OBJ) and c["a"].startswith(ENV)):
                        fl["op:env"] = round(fl.get("op:env", 0.0) + float(c["force"]), 2)
                    if (c["a"].startswith(OBJ) and c["b"].startswith("letter")) or (c["b"].startswith(OBJ) and c["a"].startswith("letter")):
                        fl["op:let"] = round(fl.get("op:let", 0.0) + float(c["force"]), 2)
                print(f"MON t {ctx.t:.2f} tip_env {np.round(tip * 1e3, 1).tolist()} op_z {1e3 * (po[2]):.1f} "
                      f"slip_mm {np.round((pe - self.pe0) * 1e3, 1).tolist()} F {fl}", flush=True)
            except Exception as ex:  # noqa: BLE001
                print("MON err", ex, flush=True)
        return Status.DONE if ctx.t - self.t0 > self.T else Status.RUNNING


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        bb = ctx.blackboard
        C = info["constants"]
        zt = float(C["table"]["z_top"])
        print("OE consts env", {k: v for k, v in C["objects"][ENV].items() if k in ("size", "dims", "aabb", "hx", "hy")}, flush=True)

        # ---------- R: pick the opener ----------
        pick, key = FK.side_pinch_steps(S, OBJ, after=None, target_N=GRIP_N, lift=0.04, hold_s=0.2,
                                         carry=(0.0, 0.06, 0.02), along=ALONG, key=KEY, end_hold_s=0.1)
        ko_fn = lambda c: FH.keep_outs(c, S, finger_table_m=0.0, other_arm=E("OE_OA", "1") == "1")

        def R_t():
            return Rz(math.pi) @ Ry(PITCH)

        DXY = np.array([float(E("OE_DX", "0.0")), float(E("OE_DY", "0.0")), 0.0])
        YAW1 = math.radians(float(E("OE_YAW1", "15")))     # opener yaw (tip toward -y) at the slit's far end, ramped from 0
        TRK = E("OE_TRK", "1") == "1"                      # trunk solved per knot (approach + slit)
        RB, LB = math.radians(float(E("OE_ROTB", "6"))), math.radians(float(E("OE_LATB", "5")))
        TB = {f"{j}_rot": (-RB, RB) for j in ("Spine1", "Spine2", "Chest")}
        TB.update({f"{j}_lat": (-LB, LB) for j in ("Spine1", "Spine2", "Chest")})
        TKW = {"trunk_bounds": TB} if E("OE_ROTB", "6") != "0" else {}
        if E("OE_WT", "0.0003"):
            TKW["w_trunk"] = float(E("OE_WT", "0.0003"))

        def tip_world(c, xloc, dz=0.0, yin=IN, plan=False):
            pe, Re = env_pose(c)
            if plan:
                pe = pe + DXY
            return pe + Re @ np.array([xloc, HY - yin, ZT + dz])

        def R_tl(c):
            pe, Re = env_pose(c)
            return Re @ R_t()

        def wrist_for_tip(c, p_tip, R):
            X = bb[key]["X2"]
            return IH.wrist_for(X, p_tip - R @ TIP, R)

        def hq(c):
            return bb[key].get("q_hold") or FH.commanded(c, FH.hand_names(c.info, S))

        def remeasure(c):
            bb[key]["X2"] = IH.measure(c, S, OBJ)

        trn = lambda n_: n_.split("_")[0] in ("Spine1", "Spine2", "Chest")

        def dbg(fn):
            def f(c):
                try:
                    return fn(c)
                except Exception:
                    import traceback
                    traceback.print_exc()
                    raise
            return f

        APON = E("OE_AP", "1") == "1"
        TL = {"flex": float(E("OE_TLF", "22")), "rot": float(E("OE_TLR", "5")), "lat": float(E("OE_TLL", "3")),
              "reason": "the L arm presses the envelope: trunk rotation wedges it on the chest"}

        def allow_names(c):
            m = c.kin.m
            return tuple(["table", OBJ] + [m.body(i).name for i in range(m.nbody) if m.body(i).name.startswith((ENV, "letter"))])

        def slit_goals(c, bias=None, plan=False):
            R = R_t()
            pe, Re = env_pose(c)
            xs = np.linspace(HX + X0, -HX - X1, NK + 1)
            fr = lambda x: float(np.clip((HX - x) / (2 * HX), 0.0, 1.0))
            b = np.zeros(3) if bias is None else bias
            return xs, [wrist_for_tip(c, tip_world(c, float(x), plan=plan) + b, Re @ Rz(YAW1 * fr(x)) @ R) for x in xs]

        def ap_lean(c):
            """ONE natural trunk lean for the whole slit (armplan goals_only, trunk search, rotation / lateral capped)."""
            if "LEAN" not in bb and E("OE_LEANPIN"):
                f1, f2, f3, ro, la = (math.radians(float(x)) for x in E("OE_LEANPIN").split(","))
                bb["LEAN"] = {"Spine1_flex": f1, "Spine2_flex": f2, "Chest_flex": f3}
                bb["LEAN"].update({f"{j}_rot": ro for j in ("Spine1", "Spine2", "Chest")})
                bb["LEAN"].update({f"{j}_lat": la for j in ("Spine1", "Spine2", "Chest")})
                print("OE lean PINNED deg", {k_: round(math.degrees(v), 1) for k_, v in bb["LEAN"].items()}, flush=True)
            if "LEAN" not in bb:
                xs, ps = slit_goals(c, plan=True)
                res = AP.plan_path(c, S, ps, hand_q=hq(c), held=OBJ, allow=allow_names(c), trunk="search", trunk_limit=TL,
                                   posture="adl", goals_only=True, held_other=True)
                print("OE AP lean", res.report.get("lean"), "goals", [(g["err_mm"], g["rot_deg"], (g.get("posture") or {}).get("cost")) for g in res.report["goals"]], flush=True)
                tn = [n_ for n_ in res.knots[-1] if trn(n_)]
                bb["LEAN"] = {n_: float(res.knots[-1][n_]) for n_ in tn}
                print("OE lean deg", {k_: round(math.degrees(v), 1) for k_, v in bb["LEAN"].items() if abs(v) > 0.005}, flush=True)
            return bb["LEAN"]

        def ap_knots(c, ps, trunk, tag):
            res = AP.plan_path(c, S, ps, hand_q=hq(c), held=OBJ, allow=allow_names(c), trunk=trunk, posture="adl",
                               goals_only=True, held_other=True)
            print(f"OE AP {tag}", [(g["err_mm"], g["rot_deg"], (g.get("posture") or {}).get("cost"), (g.get("posture") or {}).get("flags")) for g in res.report["goals"]], flush=True)
            return res.knots

        @dbg
        def pre_knots(c):
            """Trunk posture for the slit (solved at the planned slit's far end), hover over the planned slit start."""
            remeasure(c)
            R = R_t()
            if APON:
                lean = ap_lean(c)
                bb["TQ"] = dict(lean)
                ps = [wrist_for_tip(c, tip_world(c, HX + X0 + 0.03, 0.07, plan=True), R)]
                return [dict(k_, **lean) for k_ in ap_knots(c, ps, lean, "pre")]
            xt = float(E("OE_XT", str(-HX + 0.01)))
            solm = FH.solve(c, S, wrist_for_tip(c, tip_world(c, xt, plan=True), R), hq(c), ko_fn(c), trunk=True, restarts=True)
            tq = {k_: float(v) for k_, v in solm.targets.items() if trn(k_)}
            sc = float(E("OE_TSC", "1.0"))
            q0 = FH.commanded(c, list(tq))
            tq = {k_: q0[k_] + sc * (tq[k_] - q0[k_]) for k_ in tq}
            bb["TQ"] = tq
            print("OE trunk", {k_: round(math.degrees(v), 1) for k_, v in tq.items() if abs(v) > 0.02}, "far ik_mm", round(1e3 * float(solm.pos_err_m), 1), flush=True)
            for xx in (HX + X0, 0.0, -HX + 0.03, -HX - X1):
                sa = FH.solve(c, S, wrist_for_tip(c, tip_world(c, xx, plan=True), R), hq(c), ko_fn(c), seed=dict(tq), restarts=True)
                print(f"OE plan-check x {xx:+.3f} arm-on-trunk ik_mm {1e3 * sa.pos_err_m:.1f}", flush=True)
            ps = [wrist_for_tip(c, tip_world(c, HX + X0 + 0.03, 0.07, plan=True), R)]
            if TRK:
                ch = FH.chain(c, S, ps, [hq(c)], ko_fn(c), trunk=True, **TKW)
                print("OE pre ik_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
                return [{**x[0], **{k_: float(v) for k_, v in x[1].targets.items() if trn(k_)}} for x in ch]
            ch = FH.chain(c, S, ps, [hq(c)], ko_fn(c), seed=dict(tq))
            print("OE pre ik_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
            return [dict(x[0], **tq) for x in ch]

        @dbg
        def approach_knots(c):
            remeasure(c)
            R = R_tl(c)
            ps = [wrist_for_tip(c, tip_world(c, HX + X0 + 0.01, 0.025), R), wrist_for_tip(c, tip_world(c, HX + X0, 0.008), R),
                  wrist_for_tip(c, tip_world(c, HX + X0, 0.0), R)]
            if APON:
                return [dict(k_, **bb["TQ"]) for k_ in ap_knots(c, ps, "fixed", "approach")]
            if TRK:
                ch = FH.chain(c, S, ps, [hq(c)] * 3, ko_fn(c), trunk=True, **TKW)
                print("OE approach ik_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
                return [{**x[0], **{k_: float(v) for k_, v in x[1].targets.items() if trn(k_)}} for x in ch]
            ch = FH.chain(c, S, ps, [hq(c)] * 3, ko_fn(c), seed=dict(bb["TQ"]))
            print("OE approach ik_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
            return [x[0] for x in ch]

        def tip_meas(c):
            po, Ro = obj_pose(c, OBJ)
            return po + Ro @ TIP, Ro

        @dbg
        def adj_knots(c):
            """Closed-loop fix of the slit start: the MEASURED tip error (trunk / arm sag) is added to the target."""
            p_t = tip_world(c, HX + X0, 0.0)
            pm, Ro = tip_meas(c)
            e = p_t - pm
            bb["bias"] = bb.get("bias", np.zeros(3)) + e
            pe, Re = env_pose(c)
            pit = math.degrees(math.asin(float(np.clip(-(Ro @ np.array([1.0, 0, 0]))[2], -1, 1))))
            print(f"OE adj e_mm {np.round(e * 1e3, 1).tolist()} bias_mm {np.round(bb['bias'] * 1e3, 1).tolist()} pitch {pit:.1f}", flush=True)
            R = R_tl(c)
            ps = [wrist_for_tip(c, p_t + bb["bias"], R)]
            if APON:
                return [dict(k_, **bb["TQ"]) for k_ in ap_knots(c, ps, "fixed", "adj")]
            ch = FH.chain(c, S, ps, [hq(c)], ko_fn(c), trunk=TRK, **(TKW if TRK else {}))
            return [{**x[0], **{k_: float(v) for k_, v in x[1].targets.items() if trn(k_)}} for x in ch] if TRK else [x[0] for x in ch]

        @dbg
        def slit_knots(c):
            R = R_tl(c)
            xs = np.linspace(HX + X0, -HX - X1, NK + 1)[1:]
            pe, Re = env_pose(c)
            fr = lambda x: float(np.clip((HX - x) / (2 * HX), 0.0, 1.0))
            bias = bb.get("bias", np.zeros(3))
            ps = [wrist_for_tip(c, tip_world(c, float(x)) + bias, Re @ Rz(YAW1 * fr(x)) @ R_t()) for x in xs]
            if TRK:
                ch = FH.chain(c, S, ps, [hq(c)] * len(ps), ko_fn(c), trunk=True)
                out = [{**x[0], **{k_: float(v) for k_, v in x[1].targets.items() if trn(k_)}} for x in ch]
                print("OE slit trunk deg", [[round(math.degrees(o[k_])) for k_ in ("Spine1_flex", "Spine2_rot", "Chest_rot", "Chest_lat") if k_ in o] for o in out], flush=True)
            else:
                ch = FH.chain(c, S, ps, [hq(c)] * len(ps), ko_fn(c), seed=dict(bb["TQ"]))
                out = [x[0] for x in ch]
            print("OE slit ik_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
            bb["slit_done"] = False
            return out

        @dbg
        def slit_plan(c):
            R0 = R_t()
            xs = np.linspace(HX + X0, -HX - X1, NK + 1)[1:]
            pe, Re = env_pose(c)
            fr = lambda x: float(np.clip((HX - x) / (2 * HX), 0.0, 1.0))
            bias = bb.get("bias", np.zeros(3))
            Rs = [Re @ Rz(YAW1 * fr(x)) @ R0 for x in xs]
            P = [tip_world(c, float(x)) for x in xs]
            ps = [wrist_for_tip(c, p + bias, Rk) for p, Rk in zip(P, Rs)]
            if APON:
                Q = [dict(k_, **bb["TQ"]) for k_ in ap_knots(c, ps, "fixed", "slit")]
                Rall = [R_tl(c)] + Rs

                def W(p_tip, kf):
                    i = int(min(len(Rall) - 1, max(0, round(kf))))
                    return wrist_for_tip(c, p_tip + bias, Rall[i])
                return {"Q": Q, "P": P, "P0": tip_world(c, HX + X0), "W": W, "hq": hq(c), "ko": ko_fn(c)}
            ch = FH.chain(c, S, ps, [hq(c)] * len(ps), ko_fn(c), trunk=True, **TKW)
            Q = [{**x[0], **{k_: float(v) for k_, v in x[1].targets.items() if trn(k_)}} for x in ch]
            print("OE slit trunk deg", [[round(math.degrees(o[k_])) for k_ in ("Spine1_flex", "Spine2_rot", "Chest_rot", "Chest_lat") if k_ in o] for o in Q], flush=True)
            print("OE slit ik_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
            Rall = [R_tl(c)] + Rs

            def W(p_tip, kf):
                i = int(min(len(Rall) - 1, max(0, round(kf))))
                return wrist_for_tip(c, p_tip + bias, Rall[i])
            return {"Q": Q, "P": P, "P0": tip_world(c, HX + X0), "W": W, "hq": hq(c), "ko": ko_fn(c)}

        def slit_end(sk, c):
            bb["slit_done"] = True

        def flip_knots(c):
            # arc about the strip hinge (x axis through y_h, z = HT): the blade centre circles up and back over it
            pe, Re = env_pose(c)
            R0 = R_t()
            xe = -HX - X1
            yh = HY - DSTRIP
            out = []
            rr = (HY - IN) - yh
            for ang in np.radians([30, 60, 90, 120]):
                yl = yh + rr * math.cos(ang)
                zl = HT + rr * math.sin(ang) + 0.002
                p_tip = pe + Re @ np.array([xe, yl, zl])
                out.append(wrist_for_tip(c, p_tip, R0))
            ch = FH.chain(c, S, out, [hq(c)] * len(out), ko_fn(c))
            print("OE flip ik_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
            return [x[0] for x in ch]

        def lift_knots(c):
            k = c.kin
            k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
            W = k.wrist(S)
            k.sync(c.obs["mj_qpos"])
            ch = FH.chain(c, S, [Pose(W.p + np.array([0.0, -0.01, 0.025]), W.R), Pose(W.p + np.array([0.02, -0.03, 0.06]), W.R)], [hq(c)] * 2, ko_fn(c))
            return [x[0] for x in ch]

        def put_knots(c):
            R0 = Rz(math.pi)
            px, py = float(E("OE_PUTX", "0.36")), float(E("OE_PUTY", "0.04"))
            p1 = np.array([px, py, zt + 0.06])
            p2 = np.array([px, py, zt + 0.004])
            ps = [IH.wrist_for(bb[key]["X2"], p1, R0), IH.wrist_for(bb[key]["X2"], p2, R0)]
            if E("OE_PUTV", "1") == "1":     # a high via over the set-down spot (a nearer spot made the spline dip onto the envelope)
                k = c.kin
                k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
                W = k.wrist(S)
                k.sync(c.obs["mj_qpos"])
                pv = 0.5 * (np.asarray(W.p, float) + ps[0].p)
                pv[2] = max(float(W.p[2]), float(ps[0].p[2])) + float(E("OE_PUTVZ", "0.02"))
                ps = [Pose(pv, ps[0].R)] + ps
            ch = FH.chain(c, S, ps, [hq(c)] * len(ps), ko_fn(c), trunk=True, **TKW)
            print("OE put ik_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
            return [{**x[0], **{k_: float(v) for k_, v in x[1].targets.items() if trn(k_)}} for x in ch]

        def op_on_table(c):
            return any((("table" in x["a"] and x["b"].startswith(OBJ)) or ("table" in x["b"] and x["a"].startswith(OBJ))) and float(x["force"]) > 0.15
                       for x in c.obs["contacts"])

        def q_open(c):
            sh = bb[key]["shape"]
            return sh.q(sh.w + sh.open_m)

        def up_knots(c):
            k = c.kin
            k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
            W = k.wrist(S)
            k.sync(c.obs["mj_qpos"])
            ch = FH.chain(c, S, [Pose(W.p + 0.06 * UP, W.R)], [q_open(c)], ko_fn(c))
            return [ch[0][0]]

        JP = FH.JointPath
        n = lambda s_: f"oe_{s_}"
        steps = list(pick)
        steps += [Step(n("lw"), Hold(S, lambda c: bool(bb.get("L_lifted")) or E("OE_LLIFT", "0") != "1", efforts=EFF, name=n("lw")), lane=S, after=f"{key}_carry"),
                  Step(n("pre"), JP(S, pre_knots, T=2.4, efforts=EFF, hold_s=0.1, name=n("pre"), claims=(f"{S}_arm", f"{S}_hand", "trunk")), lane=S, after=n("lw")),
                  Step(n("wait"), Hold(S, lambda c: bool(bb.get("L_ready")), efforts=EFF, name=n("wait")), lane=S, after=n("pre")),
                  Step(n("appr"), JP(S, approach_knots, T=2.0, efforts=EFF, hold_s=0.3, name=n("appr"), claims=(f"{S}_arm", f"{S}_hand", "trunk")), lane=S, after=n("wait"))]
        CL = (f"{S}_arm", f"{S}_hand", "trunk")
        steps += [Step(n("adj1"), JP(S, adj_knots, T=0.7, efforts=EFF, hold_s=0.25, name=n("adj1"), claims=CL), lane=S, after=n("appr")),
                  Step(n("adj2"), JP(S, adj_knots, T=0.5, efforts=EFF, hold_s=0.25, name=n("adj2"), claims=CL), lane=S, after=n("adj1"))]
        if STAGE >= 2:
            slit_sk = (SlitServo(S, slit_plan, lambda c: tip_meas(c)[0], T=TS, gain=float(E("OE_G", "5.0")), lim=float(E("OE_LIM", "0.03")), efforts=EFFS, name=n("slit"),
                                 trunk_ik=E("OE_STRK", "0") == "1", kw=TKW,
                                 arm_kw=({"comfort": PO.COMFORT_ADL} if E("OE_SCOMF", "1") == "1" else {}))
                       if E("OE_SERVO", "1") == "1" else JP(S, slit_knots, T=TS, efforts=EFF, hold_s=0.2, name=n("slit"), claims=(f"{S}_arm", f"{S}_hand", "trunk")))
            steps += [Step(n("slit"), slit_sk, lane=S, after=n("adj2")),
                      Step(n("slitmark"), _Mark(slit_end), lane="mk", after=n("slit"))]
        if STAGE >= 3:
            steps += [Step(n("flip"), JP(S, lift_knots, T=1.2, efforts=EFF, hold_s=0.1, name=n("flip")), lane=S, after=n("slit")),
                      Step(n("put"), JP(S, put_knots, T=3.0, efforts=EFF, until=op_on_table, hold_s=0.1, name=n("put"), claims=(f"{S}_arm", f"{S}_hand", "trunk")), lane=S, after=n("flip")),
                      Step(n("open"), FH.HandTo(S, {}, T=0.4, name=n("open")) if False else FK.LazyHandTo(S, q_open, T=0.4, name=n("open")), lane=S, after=n("put")),
                      Step(n("up"), JP(S, up_knots, T=0.6, name=n("up")), lane=S, after=n("open"))]
            # ---------- E5-E7: roll the cut strip open, pull the letter out, slide it clear, unfold, home ----------
            LET = "letter"
            PRF = float(E("OE_PRF", "0.0"))             # the pad body point is on the skin (pad spheres r 2 mm inside it)

            def R_geo(c):
                if "Rgeo" not in bb:
                    hq_ = {f"R_index_{j}": v for j, v in (("mcp_flex", float(E("OE_PIF", "0.2"))), ("curl", float(E("OE_PIC", "0.2"))), ("mcp_abd", 0.0))}
                    hq_.update({f"R_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", 1.1), ("curl", 1.2))})
                    hq_.update({"R_thumb_cmc_abd": 0.3, "R_thumb_cmc_flex": 0.5})
                    hq_ = {k_: v for k_, v in hq_.items() if k_ in set(c.info["actuator_names"])}
                    g = FH.HandGeo(c, S, hq_)
                    pt = np.asarray(g.pad["index"], float)
                    bb["Rgeo"] = (hq_, pt, FH.unit(pt), FH.unit(g.knuckle - g.little_knuckle))
                return bb["Rgeo"]

            def R_frame(c, h_deg, p_deg):
                hq_, pt, f_loc, k_loc = R_geo(c)
                h, pitch = math.radians(h_deg), math.radians(p_deg)
                hd = np.array([-math.sin(h), math.cos(h), 0.0])
                side_w = np.array([-hd[1], hd[0], 0.0])          # left of the heading (little -> index, right palm-down hand)
                return FH.frame(f_loc, hd * math.cos(pitch) - UP * math.sin(pitch), k_loc, side_w)

            def pad_now(c, cmd=False):
                k = c.kin
                k.sync(c.obs["mj_qpos"])
                if cmd:
                    k.set_commanded(c.cmd.targets); k._fk()
                else:
                    k.mj.mj_kinematics(k.m, k.d)
                W = k.wrist(S)
                p = np.asarray(W.p, float) + np.asarray(W.R, float) @ R_geo(c)[1]
                k.sync(c.obs["mj_qpos"])
                return p

            def env_pt(c, y, z, x=None):
                pe, Re = env_pose(c)
                return pe + Re @ np.array([float(E("OE_RX", "0.04")) if x is None else x, y, z])

            HING, FOLDY, HZ = 0.0264, 0.0504, 0.006 - 0.00035
            ko_t = lambda c: FH.keep_outs(c, S, finger_table_m=0.0, table=False)

            def tip_path(c, pts, R, tag):
                """JP knots putting the MEASURED index pad on pts (wrist R fixed), trunk as commanded, bias = cmd - meas now."""
                hq_ = R_geo(c)[0]
                pt = R_geo(c)[1]
                bias = pad_now(c, cmd=True) - pad_now(c)
                bias = bias if np.linalg.norm(bias) < 0.03 else np.zeros(3)
                if tag in ("rin", "roll", "cin", "clift", "cdown", "cdrag") and "rbias" in bb:      # the free-air bias (a contact pollutes cmd - meas)
                    bias = bb["rbias"]
                if tag in ("fin", "flift", "fout") and "fbias" in bb:      # free-air bias before the flip
                    bias = bb["fbias"]
                kw_ = {"comfort": PO.COMFORT_ADL} if (E("OE_E5COMF", "1") == "1" and tag in ("cdown", "cdrag")) else {}
                ch = FH.chain(c, S, [Pose(p + bias - R @ pt, R) for p in pts], [hq_] * len(pts), ko_t(c), **kw_)
                print(f"OE {tag} bias_mm", np.round(1e3 * bias, 1).tolist(), "ik_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
                return [{k_: float(v) for k_, v in x[0].items() if not trn(k_)} for x in ch]

            RH, RP = float(E("OE_RHD", "0")), float(E("OE_RPD", "50"))
            Rroll = lambda c: R_frame(c, RH, RP)
            hz0 = HZ

            ENDY = float(E("OE_ENDY", "0.0524"))       # the cut strip's free end face (crease block, env frame y)

            def roll_pt(th_deg):
                """Pad skin point for strip angle th: on the end face (pressed OE_PEN in) at small angles, blended onto the
                strip's underside (the face that turns toward +y as it rises) by OE_THB deg."""
                th = math.radians(th_deg)
                r0 = math.hypot(ENDY - HING, float(E("OE_RZ", "0.0050")) - HZ) - float(E("OE_PEN", "0.0008"))
                ph0 = math.atan2(float(E("OE_RZ", "0.0050")) - HZ, ENDY - HING)
                w = float(np.clip(th_deg / float(E("OE_THB", "40")), 0.0, 1.0))
                r = (1 - w) * r0 + w * float(E("OE_RU", "0.020"))
                d = w * (0.00035 - float(E("OE_PENU", "0.0006")))
                a = th + (1 - w) * ph0
                return np.array([HING + r * math.cos(a) + d * math.sin(a), HZ + r * math.sin(a) - d * math.cos(a)])

            def roll_start(c):
                y, z = roll_pt(0.0)
                return env_pt(c, y, z)

            def rapp_wps(c):
                R = Rroll(c)
                p1 = roll_start(c)
                return [{"p": p1 + np.array([0.0, 0.006, 0.04]), "R": R, "T": 1.4, "servo": 1, "Tf": 0.3},
                        {"p": p1 + np.array([0.0, 0.006, 0.012]), "R": R, "T": 0.7, "servo": 2, "Tf": 0.3}]

            def rbias_mark(sk, c):
                bb["rbias"] = pad_now(c, cmd=True) - pad_now(c)
                print("OE rbias_mm", np.round(1e3 * bb["rbias"], 1).tolist(), flush=True)

            def rin_knots(c):
                p1 = roll_start(c)
                return tip_path(c, [p1 + np.array([0.0, 0.006, 0.004]), p1], Rroll(c), "rin")

            def roll_knots(c):
                ths = np.linspace(0.0, float(E("OE_ARCEND", "125")), 12)
                pts = [env_pt(c, *roll_pt(t)) for t in ths]
                return tip_path(c, pts, Rroll(c), "roll")

            def let_top(c):
                """Top of the letter's exposed part (world z) at the pull point: the letter body z + 3 panel layers."""
                o = c.scene.obj(LET)
                return float(np.asarray(o.pos, float)[2]) + 0.0025

            YO = float(E("OE_YO", "0.115"))      # letter pulled this far (+y)
            DXL = float(E("OE_DXL", "0.24"))     # then slid right
            DYL = float(E("OE_DYL", "0.05"))     # then toward the body
            PZ = float(E("OE_PZ", "0.003"))      # pad commanded this far into the letter

            def over_knots(c):
                R = Rroll(c)
                p = pad_now(c)
                y1 = HING + 0.006 + PRF * 0.5
                q = env_pt(c, y1, 0.0)
                bb["pull0"] = q
                return tip_path(c, [p + np.array([0.0, -0.005, 0.025]), np.array([q[0], q[1], p[2] + 0.03]), np.array([q[0], q[1], let_top(c) + PRF + 0.006])], R, "over")

            def down_knots(c):
                q = bb["pull0"]
                return tip_path(c, [np.array([q[0], q[1], let_top(c) + PRF - PZ])], Rroll(c), "down")

            def drag_knots(c):
                q = bb["pull0"]
                z = let_top(c) + PRF - PZ
                a = np.array([q[0], q[1] + YO, z])
                b = a + np.array([DXL, 0.0, 0.0])
                d_ = b + np.array([0.0, -DYL, 0.0])
                pts = [np.array([q[0], q[1] + YO * u, z]) for u in (0.33, 0.66, 1.0)] + [a + np.array([DXL * u, 0, 0]) for u in (0.33, 0.66, 1.0)] + [d_]
                return tip_path(c, pts, Rroll(c), "drag")

            def let_out(c):
                pe, Re = env_pose(c)
                o = c.scene.obj(LET)
                v = Re.T @ (np.asarray(o.pos, float) - pe)
                return v[1] - 0.0466 > HY + 0.004

            def up2_knots(c):
                p = pad_now(c)
                return tip_path(c, [p + np.array([0.0, 0.0, 0.05])], Rroll(c), "up2")

            CLT = (f"{S}_arm", f"{S}_hand")
            RHT = lambda c: R_geo(c)[0]
            E5 = E("OE_E5", "cpress")
            # Corner lift: the cut strip gapes ~25 deg (task v4 springback); the index, pointing left-forward and pitched
            # down, enters at the open +x corner low, advances -x so its nail / dorsum wedges under the strip's +x end, then
            # lifts and pulls toward the body so the strip passes 90 deg and stays open.
            XE = HX - 0.012                                   # the strip's +x end (corner 12 mm, corner_side +1)
            CH, CP = float(E("OE_CH", "60")), float(E("OE_CP", "45"))
            CY, CZ = float(E("OE_CY", "0.042")), float(E("OE_CZ", "0.0045"))
            CIN = float(E("OE_CIN", "0.020"))                 # advance past the strip end
            Rcor = lambda c: R_frame(c, CH, CP)

            def capp_wps(c):
                R = Rcor(c)
                a = env_pt(c, CY, 0.035, x=XE + 0.012)
                b = env_pt(c, CY, CZ + 0.006, x=XE + 0.010)
                return [{"p": a, "R": R, "T": 1.4, "servo": 1, "Tf": 0.3}, {"p": b, "R": R, "T": 0.7, "servo": 2, "Tf": 0.3}]

            def cin_knots(c):
                pts = [env_pt(c, CY, CZ, x=XE + 0.010), env_pt(c, CY, CZ, x=XE), env_pt(c, CY, CZ + 0.002, x=XE - CIN)]
                return tip_path(c, pts, Rcor(c), "cin")

            def clift_knots(c):
                xl = XE - CIN
                yz = [(CY - 0.002, 0.020), (CY - 0.008, 0.032), (0.030, 0.042), (float(E("OE_CYE", "0.018")), float(E("OE_CZE", "0.045")))]
                return tip_path(c, [env_pt(c, y, z, x=xl) for y, z in yz], Rcor(c), "clift")

            bb["_pre_e5"] = {st.name for st in steps}
            # cpress (task v4: the letter sits 10 mm right inside the envelope, so its top-right corner lies under the
            # unsealed corner, uncovered): the index pad comes down on that corner from above and drags the letter out (+y)
            # under the cut strip, which gapes ~25 deg (springback).
            PX, PY = float(E("OE_PX", "0.1165")), float(E("OE_PY", "0.026"))
            Rcp = lambda c: R_frame(c, float(E("OE_PH", "0")), float(E("OE_PP", "55")))

            def nat_seed(c, p, R, tag):
                """A natural arm posture (posture layer, kin backend with COMFORT_ADL) for the press pose, as the
                TipServo seed (the plain solve put the R wrist at 54-64.5 deg flexion for 9.9 s in E5)."""
                if E("OE_E5COMF", "1") != "1":
                    return None
                hq_, pt = R_geo(c)[0], R_geo(c)[1]
                nat = PO.natural_solve(c, S, {tag: Pose(p - R @ pt, R)}, hand_q=hq_, keep_out=ko_t(c), backend="kin")
                print(f"OE natseed {tag} cost", round(nat.cost, 3), "err_mm", round(nat.err_mm, 1), nat.flags, flush=True)
                return {k_: float(v) for k_, v in nat.q.items() if k_.startswith(S + "_") and not trn(k_)} if nat.q else None

            def cp_wps(c):
                R = Rcp(c)
                a = env_pt(c, PY, 0.030, x=PX)
                pe, Re = env_pose(c)
                b = env_pt(c, PY, 0.0, x=PX)
                b[2] = let_top(c) + 0.006
                sd = nat_seed(c, b, R, "cp")
                x_ = {"seed": sd} if sd else {}
                return [{"p": a, "R": R, "T": 1.4, "servo": 1, "Tf": 0.3, **x_}, {"p": b, "R": R, "T": 0.7, "servo": 2, "Tf": 0.3, **x_}]

            def cdown_knots(c):
                q = env_pt(c, PY, 0.0, x=PX)
                bb["pull0"] = q
                return tip_path(c, [np.array([q[0], q[1], let_top(c) + PRF - PZ])], Rcp(c), "cdown")

            CYO, CDX, CDY = float(E("OE_CYO", "0.070")), float(E("OE_CDX", "0")), float(E("OE_CDY", "0"))
            # second stroke: re-press the letter where it is already out (beyond the top edge) and pull it clear
            P2X, P2Y, P2O = float(E("OE_P2X", "0.06")), float(E("OE_P2Y", "0.020")), float(E("OE_P2O", "0.065"))

            def p2_pt(c):
                pe, Re = env_pose(c)
                return env_pt(c, HY + P2Y, 0.0, x=P2X)

            def p2_wps(c):
                R = Rcp(c)
                a = p2_pt(c); a[2] = let_top(c) + 0.03
                b = p2_pt(c); b[2] = let_top(c) + 0.006
                sd = nat_seed(c, b, R, "p2")
                x_ = {"seed": sd} if sd else {}
                return [{"p": a, "R": R, "T": 1.0, "servo": 1, "Tf": 0.3, **x_}, {"p": b, "R": R, "T": 0.5, "servo": 1, "Tf": 0.3, **x_}]

            def down2_knots(c):
                q = p2_pt(c); q[2] = let_top(c) + PRF - PZ
                bb["pull2"] = q
                return tip_path(c, [q], Rcp(c), "cdown")

            def drag2_knots(c):
                q = bb["pull2"]
                return tip_path(c, [q + np.array([0.0, P2O * u, 0.0]) for u in (0.5, 1.0)], Rcp(c), "cdrag")

            def cdrag_knots(c):
                YO, DXL, DYL = CYO, CDX, CDY
                q = bb["pull0"]
                z = let_top(c) + PRF - PZ
                a = np.array([q[0], q[1] + YO, z])
                b = a + np.array([DXL, 0.0, 0.0])
                d_ = b + np.array([0.0, -DYL, 0.0])
                pts = [np.array([q[0], q[1] + YO * u, z]) for u in (0.33, 0.66, 1.0)]
                if DXL > 0:
                    pts += [a + np.array([DXL * u, 0, 0]) for u in (0.33, 0.66, 1.0)]
                if DYL > 0:
                    pts += [d_]
                return tip_path(c, pts, Rcp(c), "cdrag")

            if E("OE_PROBE5"):            # DEV ONLY: E5 press-frame posture probe
                def _probe5(sk, c):
                    sys.path.insert(0, str(Path(__file__).resolve().parent))
                    import probe as _PR, traceback as _tb
                    try:
                        b = env_pt(c, PY, 0.0, x=PX); b[2] = let_top(c) + PRF - PZ
                        _PR.run_e5(c, S, {"R_frame": R_frame, "R_geo": R_geo, "b": b, "allow": allow_names(c) + ("letter",)})
                    except Exception:
                        print("P5 EXC", _tb.format_exc(), flush=True)
                steps += [Step(n("probe5"), _Mark(_probe5), lane="mk9", after=n("up"))]
            if E5 == "cpress":
                steps += [Step(n("capp"), TipServo(S, cp_wps, lambda c: R_geo(c)[1], RHT, ko=ko_t, name=n("capp")), lane=S, after=n("up")),
                          Step(n("rbm"), _Mark(rbias_mark), lane="mk7", after=n("capp")),
                          Step(n("down"), JP(S, cdown_knots, T=0.6, hold_s=0.2, name=n("down"), claims=CLT), lane=S, after=n("rbm")),
                          Step(n("drag"), JP(S, cdrag_knots, T=float(E("OE_DRAGT", "3.0")), hold_s=0.1, name=n("drag"), claims=CLT), lane=S, after=n("down")),
                          Step(n("up1"), JP(S, up2_knots, T=0.5, hold_s=0.0, name=n("up1"), claims=CLT), lane=S, after=n("drag")),
                          Step(n("p2app"), TipServo(S, p2_wps, lambda c: R_geo(c)[1], RHT, ko=ko_t, name=n("p2app")), lane=S, after=n("up1")),
                          Step(n("down2"), JP(S, down2_knots, T=0.5, hold_s=0.15, name=n("down2"), claims=CLT), lane=S, after=n("p2app")),
                          Step(n("drag2"), JP(S, drag2_knots, T=float(E("OE_DRAG2T", "2.5")), hold_s=0.2, name=n("drag2"), claims=CLT), lane=S, after=n("down2")),
                          Step(n("outmk"), _Mark(lambda sk, c: bb.__setitem__("L_release", True)), lane="mk6", after=n("drag2")),
                          Step(n("up2"), JP(S, up2_knots, T=0.6, hold_s=0.05, name=n("up2"), claims=CLT), lane=S, after=n("drag2"))]
            elif E5 == "corner":
                steps += [Step(n("capp"), TipServo(S, capp_wps, lambda c: R_geo(c)[1], RHT, ko=ko_t, name=n("capp")), lane=S, after=n("up")),
                          Step(n("rbm"), _Mark(rbias_mark), lane="mk7", after=n("capp")),
                          Step(n("cin"), JP(S, cin_knots, T=float(E("OE_CINT", "1.5")), hold_s=0.1, name=n("cin"), claims=CLT), lane=S, after=n("rbm")),
                          Step(n("roll"), JP(S, clift_knots, T=float(E("OE_CLT", "2.5")), hold_s=0.2, name=n("roll"), claims=CLT), lane=S, after=n("cin"))]
            else:
                steps += [Step(n("rapp"), TipServo(S, rapp_wps, lambda c: R_geo(c)[1], RHT, ko=ko_t, name=n("rapp")), lane=S, after=n("up")),
                          Step(n("rbm"), _Mark(rbias_mark), lane="mk7", after=n("rapp")),
                          Step(n("rin"), JP(S, rin_knots, T=0.8, hold_s=0.1, name=n("rin"), claims=CLT), lane=S, after=n("rbm")),
                          Step(n("roll"), JP(S, roll_knots, T=float(E("OE_ROLLT", "3.5")), hold_s=0.1, name=n("roll"), claims=CLT), lane=S, after=n("rin"))]
            last = n("up2") if E5 == "cpress" else n("roll")
            # ---------- E6: unfold the letter: flip P0 open (if still folded), then P2 toward the body ----------
            # Measured (dev runs): after the pull P0 (top panel, hinge = landmark row v1, free edge = v0) springs
            # open by itself only sometimes (once ~50 s; once it stalled ~20 deg for 3 s); once P0 is open, P2 (hinge v2, free
            # edge v3) rises to ~16 deg. The R index pad goes under each raised free edge and follows an arc about its hinge
            # so the nail lifts the panel past vertical; the crease springs it flat (lying partly over the envelope is allowed
            # by the rubric text). Wrist poses are chosen at plan time: clearance (exact geom distances to the letter and the
            # desk in the kin model at the measured letter state) first, then posture cost (PO.choose_hold).
            import mujoco as _mj
            FDI, FXI, FZE = float(E("OE_FDI", "0.012")), float(E("OE_FXI", "0.012")), float(E("OE_FZE", "0.006"))
            FA1 = float(E("OE_FA1", "105"))       # arc end: pad radius elevation about the hinge (deg)
            P0U = float(E("OE_P0U", "0.6"))       # P0 lift point: this share from the middle toward the +x end
            P0D, P0Z = float(E("OE_P0D", "0.012")), float(E("OE_P0Z", "0.007"))

            def LV(c):
                return np.asarray(c.obs["extra"]["letter_verts"], float).reshape(12, 3)

            def p0_open(c):
                V = LV(c)
                return bool(V[0:3, 2].max() - zt < 0.008 and np.linalg.norm(V[0:3].mean(0) - V[6:9].mean(0)) > 0.15)

            def p2_risen(c):
                return bool(LV(c)[9:12, 2].mean() - zt > float(E("OE_P2R", "0.012")))

            def hand_clear(c, q, hq_, names):
                """min distance (mm) of the R hand geoms to the named geoms in the kin model at q (letter at its measured state)."""
                k = c.kin
                k.sync(c.obs["mj_qpos"]); k.set_commanded({**dict(zip(c.info["actuator_names"], np.asarray(c.cmd.targets, float))), **q, **hq_}); k._fk()
                m, d = k.m, k.d
                hg = [i for i in range(m.ngeom) if (m.body(int(m.geom_bodyid[i])).name or "").startswith("RightHand")]
                out = {}
                for nm in names:
                    gi = [i for i in range(m.ngeom) if (m.geom(i).name or "").startswith(nm)]
                    if gi:
                        dm = min((_mj.mj_geomDistance(m, d, h, g, 0.05, None), h) for h in hg for g in gi)
                        out[nm] = round(1e3 * dm[0], 1)
                        out[nm + "@"] = m.body(int(m.geom_bodyid[dm[1]])).name.replace("RightHand", "")
                    else:
                        out[nm] = None
                k.sync(c.obs["mj_qpos"])
                return out

            def pick_pose(c, pad, cands, tag, need):
                """cands {(h, p): R}: IK the pad onto `pad`, keep the candidates with clearance >= need {geom prefix: mm}, rank by posture."""
                hq_, pt = R_geo(c)[0], R_geo(c)[1]
                ok, rows = {}, []
                for key, R in cands.items():
                    ch = FH.chain(c, S, [Pose(pad - R @ pt, R)], [hq_], ko_t(c))
                    q, sol = ch[0]
                    cl = hand_clear(c, q, hq_, list(need))
                    good = float(sol.pos_err_m) < 0.002 and all(cl[nm] is not None and cl[nm] >= v for nm, v in need.items())
                    rows.append((key, round(1e3 * float(sol.pos_err_m), 1), cl, good))
                    if good:
                        ok[key] = Pose(pad - R @ pt, R)
                for r_ in rows:
                    print(f"OE {tag} cand", r_, flush=True)
                if not ok:
                    best = max(rows, key=lambda r_: (r_[1] < 2.0, min(v for k_, v in r_[2].items() if v is not None and not k_.endswith("@"))))
                    print(f"OE {tag} NO clear candidate; using", best[0], flush=True)
                    return best[0]
                nat = PO.choose_hold(c, S, ok, backend="armplan", hand_q=hq_, trunk="fixed", allow=allow_names(c) + ("letter",), held_other=True, idle=None)
                print(f"OE {tag} hold", nat.key, "cost", round(nat.cost, 3), "err_mm", round(nat.err_mm, 1), nat.flags, flush=True)
                return nat.key

            def arc_pts(H, ax, p0, a1, n_=6):
                r = p0 - H
                a0 = math.degrees(math.atan2(r[2], float(np.linalg.norm(r[:2]))))
                out = []
                for a in np.linspace(a0, a1, n_)[1:]:
                    th = math.radians(a - a0)
                    out.append(H + r * math.cos(th) + np.cross(ax, r) * math.sin(th) + ax * float(ax @ r) * (1 - math.cos(th)))
                return out

            def p0_geo(c):
                V = LV(c)
                H = V[4] + P0U * (V[5] - V[4]); F = V[1] + P0U * (V[2] - V[1])
                dh = H - F; dh[2] = 0.0; dh = FH.unit(dh)              # horizontal, free edge -> hinge (+y)
                pe = F + dh * P0D; pe[2] = zt + P0Z
                ax = FH.unit(np.cross(-dh, UP))
                return H, F, dh, ax, pe

            def f0_wps(c):
                H, F, dh, ax, pe = p0_geo(c)
                if "f0_key" not in bb:
                    ks = [tuple(float(x) for x in E("OE_F0HP", "0,50").split(","))] if E("OE_F0HP", "0,50") else [(h_, p_) for h_ in (-15, 0, 15) for p_ in (30, 40, 50)]
                    bb["f0_key"] = pick_pose(c, pe, {k_: R_frame(c, *k_) for k_ in ks}, "f0", {"letter_p0": 3.0, "letter_p1": 2.0, "letter_p2": 2.0, "table": 3.0})
                R = R_frame(c, *bb["f0_key"])
                bb["f0_pe"] = pe
                # descend well in FRONT of P0's free edge (at 25 mm the finger landed on P0 and pressed it shut), then
                # slide in under the edge in f0in
                a_ = pe - dh * float(E("OE_F0A", "0.045")); a_[2] += float(E("OE_F0AZ", "0.02"))
                b_ = pe - dh * float(E("OE_F0B", "0.035"))
                print("OE f0 geo H", np.round(H, 3).tolist(), "F", np.round(F, 3).tolist(), "pe", np.round(pe, 3).tolist(), flush=True)
                return [{"p": a_, "R": R, "T": 1.2, "servo": 1, "Tf": 0.3}, {"p": b_, "R": R, "T": 0.6, "servo": 1, "Tf": 0.3}]

            def f0in_knots(c):
                return tip_path(c, [bb["f0_pe"]], R_frame(c, *bb["f0_key"]), "fin")

            def f0lift_knots(c):
                H, F, dh, ax, pe = p0_geo(c)
                return tip_path(c, arc_pts(H, ax, bb["f0_pe"], FA1), R_frame(c, *bb["f0_key"]), "flift")

            def f0out_knots(c):
                p = pad_now(c)
                return tip_path(c, [p + np.array([0.0, -0.03, 0.01])], R_frame(c, *bb["f0_key"]), "fout")

            def p2_geo(c, fdi=None, fxi=None, fze=None):
                V = LV(c)
                H, F = V[8].copy(), V[11].copy()                      # +x end of the hinge row (v2) and of the free edge (v3)
                ex = FH.unit(V[8] - V[6])
                dh = H - F; dh[2] = 0.0; dh = FH.unit(dh)              # horizontal, free edge -> hinge (-y)
                pe = F + dh * (FDI if fdi is None else fdi) - ex * (FXI if fxi is None else fxi)
                pe[2] = zt + (FZE if fze is None else fze)
                return H, F, ex, FH.unit(np.cross(-dh, UP)), pe

            def fl_wps(c):
                if "f2_key" not in bb:
                    if E("OE_F2K"):
                        bb["f2_key"] = tuple(float(x) for x in E("OE_F2K").split(","))
                    else:      # (heading, pitch, mm in from the free edge, mm in from the side edge, pad height mm)
                        best = None
                        for fdi in (3, 6, 10):
                            for fxi in (4, 7):
                                for fze in (7, 9):
                                    pe_ = p2_geo(c, fdi / 1e3, fxi / 1e3, fze / 1e3)[4]
                                    cands = {(h_, p_, fdi, fxi, fze): R_frame(c, h_, p_) for h_ in (25, 30, 35, 40) for p_ in (30, 40)}
                                    hq_, pt = R_geo(c)[0], R_geo(c)[1]
                                    for key, R in cands.items():
                                        q, sol = FH.chain(c, S, [Pose(pe_ - R @ pt, R)], [hq_], ko_t(c))[0]
                                        cl = hand_clear(c, q, hq_, ["letter_p2", "letter_p1", "table"])
                                        sc_ = min(cl["letter_p2"] - 1.5, cl["letter_p1"] - 2.0, cl["table"] - 3.0) - 0.5 * 1e3 * float(sol.pos_err_m)
                                        print("OE f2 cand", key, round(1e3 * float(sol.pos_err_m), 1), cl, round(sc_, 1), flush=True)
                                        if best is None or sc_ > best[0]:
                                            best = (sc_, key)
                        bb["f2_key"] = best[1]
                        print("OE f2 pick", best, flush=True)
                h_, p_, fdi, fxi, fze = bb["f2_key"]
                H, F, ex, ax, pe = p2_geo(c, fdi / 1e3, fxi / 1e3, fze / 1e3)
                bb["fl_pe"] = pe
                R = R_frame(c, h_, p_)
                fd = np.array([-math.sin(math.radians(h_)), math.cos(math.radians(h_)), 0.0])     # finger heading (horizontal)
                b_ = pe - fd * float(E("OE_FAX", "0.030"))          # enter along the finger axis (only the tip leads)
                a_ = b_ + np.array([0.0, 0.0, 0.035])
                print("OE fl geo H", np.round(H, 3).tolist(), "F", np.round(F, 3).tolist(), "pe", np.round(pe, 3).tolist(), flush=True)
                return [{"p": a_, "R": R, "T": 1.2, "servo": 1, "Tf": 0.3}, {"p": b_, "R": R, "T": 0.6, "servo": 1, "Tf": 0.3}]

            def fbias_mark(sk, c):
                bb["fbias"] = pad_now(c, cmd=True) - pad_now(c)
                print("OE fbias_mm", np.round(1e3 * bb["fbias"], 1).tolist(), flush=True)

            def fin_knots(c):
                return tip_path(c, [bb["fl_pe"]], R_frame(c, *bb["f2_key"][:2]), "fin")

            def flift_knots(c):
                H, F, ex, ax, _ = p2_geo(c)
                return tip_path(c, arc_pts(H, ax, bb["fl_pe"], FA1), R_frame(c, *bb["f2_key"][:2]), "flift")

            def fout_knots(c):
                p = pad_now(c)
                ex = FH.unit(LV(c)[8] - LV(c)[6])
                return tip_path(c, [p + ex * 0.03 + np.array([0.0, 0.0, 0.015]), p + ex * 0.06 + np.array([0.0, 0.0, 0.03])], R_frame(c, *bb["f2_key"][:2]), "fout")

            # Hook variant for P2 (OE_F2M=hook): a hooked index (MCP + PIP/DIP flexed) comes down BEYOND P2's raised free
            # edge (over the open P0), its tip segment pointing back toward the body; drawn toward the body it slides under
            # the edge (the thick middle phalanx stays outside), then the pad follows the arc about the hinge.
            def hk_geo(c, mcp, curl):
                key = f"hk_{mcp}_{curl}"
                if key not in bb:
                    # thumb adducted along the index (A), other fingers straight (they pass over P2's edge), index hooked
                    hq_ = {"R_index_mcp_flex": mcp, "R_index_curl": curl, "R_index_mcp_abd": 0.0,
                           "R_thumb_cmc_flex": 0.0, "R_thumb_cmc_abd": -0.3, "R_thumb_cmc_opp": 0.0, "R_thumb_mcp_flex": 0.2, "R_thumb_ip_flex": 0.2}
                    hq_.update({f"R_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", float(E("OE_HKFM", "0.0"))), ("curl", float(E("OE_HKFC", "0.1"))))})
                    hq_ = {k_: v for k_, v in hq_.items() if k_ in set(c.info["actuator_names"])}
                    g = FH.HandGeo(c, S, hq_)
                    bb[key] = (hq_, np.asarray(g.pad["index"], float), FH.unit(g.knuckle), FH.unit(g.knuckle - g.little_knuckle))
                return bb[key]

            def hk_R(c, mcp, curl, p_deg):
                hq_, pt, kn, kl = hk_geo(c, mcp, curl)
                pitch = math.radians(p_deg)
                hd = np.array([0.0, 1.0, 0.0])
                return FH.frame(kn, hd * math.cos(pitch) - UP * math.sin(pitch), kl, np.array([-1.0, 0.0, 0.0]))

            def hk_pts(c, fdi, fze):
                V = LV(c)
                u_ = float(E("OE_HKU", "0.7"))
                H = V[7] + u_ * (V[8] - V[7]); F = V[10] + u_ * (V[11] - V[10])
                dh = H - F; dh[2] = 0.0; dh = FH.unit(dh)
                pe = F + dh * fdi; pe[2] = zt + fze
                pb = F - dh * float(E("OE_HKO", "0.025")); pb[2] = zt + fze
                if E("OE_HKSX", "0.06"):          # enter from the +x side along the free edge (the hand stays near; beyond is 54 mm short)
                    ex_ = FH.unit(V[8] - V[6]); ex_[2] = 0.0; ex_ = FH.unit(ex_)
                    pb = pe + ex_ * float(E("OE_HKSX", "0.06"))
                return H, F, FH.unit(np.cross(-dh, UP)), pe, pb

            def hk_wps(c):
                if "hk_key" not in bb:
                    if E("OE_HKK", "0.0,1.8,20,0.008,0.018"):
                        bb["hk_key"] = tuple(float(x) for x in E("OE_HKK", "0.0,1.8,20,0.008,0.018").split(","))
                    else:
                        best = None
                        for mcp in (0.6, 0.9, 1.2):
                            for curl in (1.4, 1.8, 2.2):
                                for p_ in (0, 20, 40):
                                    for fdi, fze in ((0.010, 0.007), (0.015, 0.009)):
                                        hq_, pt = hk_geo(c, mcp, curl)[:2]
                                        R = hk_R(c, mcp, curl, p_)
                                        H, F, ax, pe, pb = hk_pts(c, fdi, fze)
                                        ch = FH.chain(c, S, [Pose(pb - R @ pt, R), Pose(pe - R @ pt, R)], [hq_] * 2, ko_t(c))
                                        e_ = max(float(x[1].pos_err_m) for x in ch) * 1e3
                                        c0 = hand_clear(c, ch[0][0], hq_, ["letter_p2", "letter_p1", "letter_p0", "table"])
                                        c1 = hand_clear(c, ch[1][0], hq_, ["letter_p1", "table"])
                                        sc_ = min(c0["letter_p2"] - 3, c0["letter_p1"] - 2, c0["letter_p0"] - 2, c0["table"] - 3, c1["letter_p1"] - 1, c1["table"] - 2) - 0.5 * e_
                                        print("OE hk cand", (mcp, curl, p_, fdi, fze), round(e_, 1), c0, c1, round(sc_, 1), flush=True)
                                        if best is None or sc_ > best[0]:
                                            best = (sc_, (mcp, curl, p_, fdi, fze))
                        bb["hk_key"] = best[1]
                        print("OE hk pick", best, flush=True)
                mcp, curl, p_, fdi, fze = bb["hk_key"]
                H, F, ax, pe, pb = hk_pts(c, fdi, fze)
                bb["fl_pe"] = pe
                R = hk_R(c, mcp, curl, p_)
                a_ = pb + np.array([0.0, 0.0, 0.035])
                print("OE hk geo H", np.round(H, 3).tolist(), "F", np.round(F, 3).tolist(), "pe", np.round(pe, 3).tolist(), flush=True)
                return [{"p": a_, "R": R, "T": 1.2, "servo": 1, "Tf": 0.3}, {"p": pb, "R": R, "T": 0.6, "servo": 1, "Tf": 0.3}]

            def hk_path(c, pts, tag):
                mcp, curl, p_ = bb["hk_key"][:3]
                hq_, pt = hk_geo(c, mcp, curl)[:2]
                R = hk_R(c, mcp, curl, p_)
                bias = bb.get("fbias", np.zeros(3))
                ch = FH.chain(c, S, [Pose(p + bias - R @ pt, R) for p in pts], [hq_] * len(pts), ko_t(c))
                print(f"OE {tag} ik_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
                return [{k_: float(v) for k_, v in x[0].items() if not trn(k_)} for x in ch]

            def hk_bias(sk, c):
                mcp, curl = bb["hk_key"][:2]
                hq_, pt = hk_geo(c, mcp, curl)[:2]
                k = c.kin
                k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
                Wc = k.wrist(S); pc = np.asarray(Wc.p, float) + np.asarray(Wc.R, float) @ pt
                k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
                Wm = k.wrist(S); pm = np.asarray(Wm.p, float) + np.asarray(Wm.R, float) @ pt
                k.sync(c.obs["mj_qpos"])
                bb["fbias"] = pc - pm
                print("OE hk fbias_mm", np.round(1e3 * bb["fbias"], 1).tolist(), flush=True)

            def hkin_knots(c):
                return hk_path(c, [bb["fl_pe"]], "hkin")

            def hklift_knots(c):
                V = LV(c)
                u_ = float(E("OE_HKU", "0.7"))
                H = V[7] + u_ * (V[8] - V[7])
                dh = H - (V[10] + u_ * (V[11] - V[10])); dh[2] = 0.0; dh = FH.unit(dh)
                bb["hk_H"], bb["hk_ax"] = H, FH.unit(np.cross(-dh, UP))
                return hk_path(c, arc_pts(H, FH.unit(np.cross(-dh, UP)), bb["fl_pe"], FA1), "hklift")

            def hkdown_knots(c):
                """Follow P2 over and down toward the body to FA2 (the nail side on its former underside), so a hand is on
                the letter as it lands (E6: a hand on it in the second before it rests)."""
                H, ax, p0 = bb["hk_H"], bb["hk_ax"], bb["fl_pe"]
                r = p0 - H
                a0 = math.degrees(math.atan2(r[2], float(np.linalg.norm(r[:2]))))
                off = float(E("OE_HKN", "0.014"))
                pts = []
                for a in np.linspace(FA1, float(E("OE_FA2", "172")), 6)[1:]:
                    th = math.radians(a - a0)
                    rr = r * math.cos(th) + np.cross(ax, r) * math.sin(th) + ax * float(ax @ r) * (1 - math.cos(th))
                    nrm = -np.cross(ax, FH.unit(rr))
                    w = float(np.clip((a - 90.0) / 45.0, 0.0, 1.0))
                    pts.append(H + rr + w * off * nrm)
                return hk_path(c, pts, "hkdown")

            def p2_over(c):
                """P2's opening angle (0 folded on P1, 180 flat open) past OE_P2TRIG deg: above ~25 deg its crease springs it on."""
                V = LV(c)
                a_ = FH.unit(V[9:12].mean(0) - V[6:9].mean(0)); b_ = FH.unit(V[3:6].mean(0) - V[6:9].mean(0))
                return bool(math.degrees(math.acos(float(np.clip(a_ @ b_, -1.0, 1.0)))) > float(E("OE_P2TRIG", "70")))

            def fpress_knots(c):
                """Chase the falling P2 down and press it flat (index pad, R_geo shape) where it lands, so a hand is on
                the letter (> 0.5 N, the rubric's contact threshold) as it comes to rest; the hook's lift is far below 0.5 N."""
                H, ax = bb["hk_H"], bb["hk_ax"]
                dh = np.cross(UP, ax); dh = FH.unit(np.array([dh[0], dh[1], 0.0]))     # free edge -> hinge (toward the body)
                q = H + dh * float(E("OE_FPD", "0.045"))
                q[2] = zt + float(E("OE_FPZ", "0.0045"))
                bb["fp_q"] = q
                R = R_frame(c, 0.0, float(E("OE_FPP", "45")))
                return tip_path(c, [q + np.array([0.0, 0.0, 0.02]), q], R, "fpress")

            def fpout_knots(c):
                return tip_path(c, [bb["fp_q"] + np.array([0.0, 0.0, float(E("OE_HKUP", "0.04"))])], R_frame(c, 0.0, float(E("OE_FPP", "45"))), "fpout")

            def hkout_knots(c):
                if E("OE_FA2", "172") != "0" or E("OE_HKUP"):       # straight up off the landed panel
                    return hk_path(c, [pad_now(c) + bb.get("fbias", np.zeros(3)) * 0 + np.array([0.0, 0.0, float(E("OE_HKUP", "0.04"))])], "hkout")
                p = pad_now(c) if False else bb["fl_pe"]
                return hk_path(c, [arc_pts(LV(c)[7], np.array([1.0, 0, 0]), p, FA1)[-1] + np.array([0.0, 0.03, 0.03])], "hkout")
            if E5 == "cpress" and E("OE_E6", "flip") == "flip":
                P0S = dbg(p0_open)
                LEANH = float(E("OE_LEANH", "5"))     # default 5; trunk lean (deg, total over 3 spine joints) after the P0 move, before the P2 hook

                def leanh_knots(c, n_=4):
                    """Lean the trunk LEANH deg with BOTH wrists held at their commanded WORLD poses (arm joints re-solved per
                    knot on that knot's trunk): a dev run's hook reach left the R elbow at 10.5-22 deg for 7.5 s; a plain lean
                    carried the idle L arm into the envelope."""
                    k = c.kin
                    an = list(c.info["actuator_names"])
                    tg = dict(zip(an, np.asarray(c.cmd.targets, float).tolist()))
                    k.sync(c.obs["mj_qpos"]); k.set_commanded(tg); k._fk()
                    W = {s_: Pose(np.asarray(k.wrist(s_).p, float).copy(), np.asarray(k.wrist(s_).R, float).copy()) for s_ in ("L", "R")}
                    sp = [j for j in ("Spine1_flex", "Spine2_flex", "Chest_flex") if j in tg]
                    fng = ("thumb", "index", "middle", "ring", "little")
                    RET = np.array([0.0] + [float(x) for x in E("OE_LEANHR", "-0.05,0.01").split(",")])   # R wrist (dy, dz) m over the lean (-y = toward the body)
                    out, cur = [], dict(tg)
                    for f in np.linspace(0.0, 1.0, n_ + 1)[1:]:
                        kn = {j: tg[j] + math.radians(LEANH) * float(f) / 3.0 for j in sp}
                        cur.update(kn)
                        for s_ in ("L", "R"):
                            k.sync(c.obs["mj_qpos"]); k.set_commanded(cur); k._fk()
                            arm = [a for a in an if a.startswith(f"{s_}_") and not any(t in a for t in fng)]
                            G = W[s_] if s_ == "L" else Pose(W[s_].p + float(f) * RET, W[s_].R)
                            sol = k.solve(s_, G, q_nom={a: cur[a] for a in arm}, iters=200, err="final")
                            for a, v in sol.targets.items():
                                if a in arm:
                                    kn[a] = float(v); cur[a] = float(v)
                            print(f"OE leanh f {f:.2f} {s_} ik_mm {1e3 * float(sol.pos_err_m):.2f}", flush=True)
                        out.append(kn)
                    k.sync(c.obs["mj_qpos"])
                    return out
                steps += [Step(n("f0app"), TipServo(S, dbg(f0_wps), lambda c: R_geo(c)[1], RHT, ko=ko_t, name=n("f0app")), lane=S, after=n("up2"), skip_if=P0S),
                          Step(n("f0bm"), _Mark(fbias_mark), lane="mk9", after=n("f0app"), skip_if=P0S),
                          Step(n("f0in"), JP(S, f0in_knots, T=float(E("OE_F0INT", "1.0")), hold_s=0.1, name=n("f0in"), claims=CLT), lane=S, after=n("f0bm"), skip_if=P0S),
                          Step(n("f0lift"), JP(S, f0lift_knots, T=float(E("OE_F0LT", "1.6")), hold_s=0.1, name=n("f0lift"), claims=CLT), lane=S, after=n("f0in"), skip_if=P0S),
                          Step(n("f0out"), JP(S, f0out_knots, T=0.5, hold_s=0.05, name=n("f0out"), claims=CLT), lane=S, after=n("f0lift"), skip_if=P0S),
                          Step(n("leanh"), JP(S, dbg(leanh_knots), T=float(E("OE_LEANHT", "0.8")), hold_s=0.05, name=n("leanh"), claims=("trunk",)),
                               lane=S, after=n("f0out"), when=lambda c: bool(bb.get("Lh_done")), skip_if=lambda c: LEANH == 0.0),
                          Step(n("p2w"), Hold(S, p2_risen, name=n("p2w"), tmax=float(E("OE_P2WT", "4.0"))), lane=S, after=n("leanh")),
                          ]
                if E("OE_PROBE"):            # DEV ONLY: plan-time probe at the P0-open state
                    def _probe(sk, c):
                        sys.path.insert(0, str(Path(__file__).resolve().parent))
                        import probe as _PR
                        import traceback as _tb
                        try:
                            _PR.run(c, S, {"LV": LV, "hand_clear": hand_clear, "ko_t": ko_t, "zt": zt})
                        except Exception:
                            print("PR EXC", _tb.format_exc(), flush=True)
                    steps += [Step(n("probe"), _Mark(_probe), lane="mk9", after=n("p2w"))]
                elif E("OE_F2M", "hook") == "hook":
                    HKP = lambda c: hk_geo(c, *bb["hk_key"][:2])[1] if "hk_key" in bb else R_geo(c)[1]
                    HKQ = lambda c: hk_geo(c, *bb["hk_key"][:2])[0] if "hk_key" in bb else RHT(c)
                    steps += [Step(n("flapp"), TipServo(S, dbg(hk_wps), HKP, HKQ, ko=ko_t, name=n("flapp")), lane=S, after=n("p2w")),
                              Step(n("fbm"), _Mark(hk_bias), lane="mk9", after=n("flapp")),
                              Step(n("fin"), JP(S, dbg(hkin_knots), T=float(E("OE_FINT", "1.2")), hold_s=0.1, name=n("fin"), claims=CLT), lane=S, after=n("fbm")),
                              Step(n("flift"), JP(S, dbg(hklift_knots), T=float(E("OE_FLT", "2.0")), hold_s=0.1, name=n("flift"), claims=CLT,
                                                    until=(p2_over if E("OE_FPRESS", "1") == "1" else None)), lane=S, after=n("fin"))]
                    if E("OE_FPRESS", "1") == "1":
                        steps += [Step(n("fdown"), JP(S, dbg(fpress_knots), T=float(E("OE_FPT", "0.5")), hold_s=float(E("OE_FPH", "0.4")), name=n("fdown"), claims=CLT), lane=S, after=n("flift")),
                                  Step(n("fout"), JP(S, dbg(fpout_knots), T=0.6, hold_s=0.05, name=n("fout"), claims=CLT), lane=S, after=n("fdown"))]
                    else:
                        steps += [Step(n("fdown"), JP(S, dbg(hkdown_knots), T=float(E("OE_FDT", "1.0")), hold_s=0.05, name=n("fdown"), claims=CLT), lane=S, after=n("flift"),
                                       skip_if=lambda c: E("OE_FA2", "172") == "0"),
                                  Step(n("fout"), JP(S, dbg(hkout_knots), T=0.6, hold_s=0.05, name=n("fout"), claims=CLT), lane=S, after=n("fdown"))]
                else:
                    steps += [Step(n("flapp"), TipServo(S, dbg(fl_wps), lambda c: R_geo(c)[1], RHT, ko=ko_t, name=n("flapp")), lane=S, after=n("p2w")),
                              Step(n("fbm"), _Mark(fbias_mark), lane="mk9", after=n("flapp")),
                              Step(n("fin"), JP(S, fin_knots, T=float(E("OE_FINT", "0.8")), hold_s=0.1, name=n("fin"), claims=CLT), lane=S, after=n("fbm")),
                              Step(n("flift"), JP(S, flift_knots, T=float(E("OE_FLT", "2.0")), hold_s=0.1, name=n("flift"), claims=CLT), lane=S, after=n("fin")),
                              Step(n("fout"), JP(S, fout_knots, T=0.6, hold_s=0.05, name=n("fout"), claims=CLT), lane=S, after=n("flift"))]
                last = n("probe") if E("OE_PROBE") else n("fout")
            if E5 != "cpress" and (STAGE >= 5 or E("OE_PULL", "1") == "1"):
                steps += [Step(n("over"), JP(S, over_knots, T=1.2, hold_s=0.05, name=n("over"), claims=CLT), lane=S, after=n("roll")),
                          Step(n("down"), JP(S, down_knots, T=0.6, hold_s=0.2, name=n("down"), claims=CLT), lane=S, after=n("over")),
                          Step(n("drag"), JP(S, drag_knots, T=float(E("OE_DRAGT", "5.0")), hold_s=0.2, name=n("drag"), claims=CLT), lane=S, after=n("down")),
                          Step(n("outmk"), _Mark(lambda sk, c: bb.__setitem__("L_release", True)), lane="mk6", after=n("drag")),
                          Step(n("up2"), JP(S, up2_knots, T=0.6, hold_s=0.05, name=n("up2"), claims=CLT), lane=S, after=n("drag"))]
                last = n("up2")
            if STAGE >= 9:
                steps += [Step(n("Rhome"), JH.JointHome(S, T=float(E("OE_HT", "3.0")), trunk=True, trunk_rate=float(E("OE_TR", "6")), retreat=None, scene=(OBJ, ENV, "letter")), lane=S, after=last)]
                if E("OE_LHW", "1") == "1":     # the L hand waited on the lap on the leaned trunk; re-seat it on the upright trunk
                    steps += [Step("L_home2", JH.JointHome("L", T=float(E("OE_LH2T", "1.5")), retreat=None, scene=(ENV, "letter"),
                                                           land_v=0.05, land_T=0.8, land_m=0.01), lane="L", after=n("Rhome"))]

        # ---------- L: steady the envelope's left part with a force-regulated palm-heel press ----------
        from _lib import palmpress as PM
        from _lib import press_turn as PT
        LPX = float(E("OE_LPX", "0.010"))      # press point this far inside the envelope's left end (outside the letter)
        LPY = float(E("OE_LPY", "0.041"))      # press point this far below the top edge (15 mm below the strip hinge)
        LHEAD = math.radians(float(E("OE_LHEAD", "20")))   # fingers point forward, turned this far to the left

        def L_point(c):
            pe, Re = env_pose(c)
            return pe + Re @ np.array([-HX + LPX, HY - LPY, HT])


        LAP = E("OE_LAP", "1") == "1"
        LCH = E("OE_LCH", "-30,45")                                   # pinned L hold "heading,pitch" (deg)
        LHS = [float(x) for x in E("OE_LHS", "-45,-30,-15,0,15,30").split(",")]
        LPS = [float(x) for x in E("OE_LPS", "45,60").split(",")]

        def L_geo(c):
            if "Lgeo" not in bb:
                hqL = {f"L_{f}_{j}": v for f in ("index", "middle") for j, v in (("mcp_flex", 0.15), ("curl", 0.15), ("mcp_abd", 0.0))}
                hqL.update({f"L_{f}_{j}": v for f in ("ring", "little") for j, v in (("mcp_flex", 1.0), ("curl", 1.1))})
                hqL.update({"L_thumb_cmc_abd": 0.3, "L_thumb_cmc_flex": 0.3})
                hqL = {k_: v for k_, v in hqL.items() if k_ in set(c.info["actuator_names"])}
                g = FH.HandGeo(c, L, hqL)
                pt = 0.5 * (g.pad["index"] + g.pad["middle"])
                bb["Lgeo"] = (hqL, pt, FH.unit(pt), FH.unit(g.knuckle - g.little_knuckle))
            return bb["Lgeo"]

        def L_frame(c, h_deg, p_deg):
            hqL, pt, f_loc, k_loc = L_geo(c)
            h, pitch = math.radians(h_deg), math.radians(p_deg)
            hd = np.array([-math.sin(h), math.cos(h), 0.0])
            side_w = np.array([hd[1], -hd[0], 0.0])           # right of the heading (little -> index knuckle for a left palm-down hand)
            return FH.frame(f_loc, hd * math.cos(pitch) - UP * math.sin(pitch), k_loc, side_w)

        def L_shape(c):
            if "Lshape" not in bb:
                hqL, pt, f_loc, k_loc = L_geo(c)
                bb["Lshape"] = (hqL, pt, L_frame(c, math.degrees(LHEAD), float(E("OE_LPITCH", "50"))))
            return bb["Lshape"]

        def L_plan(c):
            if "Lplan" not in bb and LAP:
                hqL, pt, f_loc, k_loc = L_geo(c)
                p = L_point(c)
                al = allow_names(c)
                keys = [tuple(float(x) for x in LCH.split(","))] if LCH else [(h_, p_) for h_ in LHS for p_ in LPS]
                goals = {}
                for k_ in keys:
                    R_ = L_frame(c, *k_)
                    goals[k_] = Pose(p + 0.02 * UP - R_ @ pt, R_)
                nat = PO.choose_hold(c, L, goals, backend="armplan", hand_q=hqL, trunk="fixed", allow=al, held_other=True, idle=None)
                print("OE L hold", nat.key, "cost", round(nat.cost, 3), "err_mm", round(nat.err_mm, 1), nat.flags, flush=True)
                R = L_frame(c, *nat.key)
                k = c.kin
                k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
                W0 = k.wrist(L)
                k.sync(c.obs["mj_qpos"])
                vz = zt + float(E("OE_LVZ", "0.10"))
                vy = float(E("OE_LVY", "-0.02"))
                via = [Pose(np.array([W0.p[0], min(float(W0.p[1]), vy), vz]), R)] if E("OE_LVIA", "1") == "1" else []
                print("OE L start wrist", np.round(W0.p, 3).tolist(), "via", [np.round(v.p, 3).tolist() for v in via], flush=True)
                res = AP.plan_path(c, L, via + [Pose(p + 0.06 * UP - R @ pt, R), Pose(p + 0.02 * UP - R @ pt, R)], hand_q=hqL, trunk="fixed",
                                   allow=al, posture="adl", held_other=True, idle=None)
                print(AP.table(res.report, "OE L reach "), flush=True)
                print("OE L reach goals", [(g_["err_mm"], (g_.get("posture") or {}).get("flags")) for g_ in res.report["goals"]], flush=True)
                bb["Lshape"] = (hqL, pt, R)
                bb["Lplan"] = {"knots": [{k_: float(v) for k_, v in q.items() if not trn(k_)} for q in res.knots], "T": float(res.T)}
            if "Lplan" not in bb:
                hqL, pt, R = L_shape(c)
                p = L_point(c)
                ye = min(float(p_[1]) for p_ in c.info["constants"]["table"]["polygon"])
                ps = [Pose(np.array([p[0] - 0.02, ye - 0.08, zt + 0.12]) - R @ pt, R), Pose(p + 0.06 * UP - R @ pt, R), Pose(p + 0.02 * UP - R @ pt, R)]
                ch = FH.chain(c, L, ps, [hqL] * 3, FH.keep_outs(c, L, finger_table_m=0.0))
                bb["Lplan"] = {"knots": [x[0] for x in ch]}
                print("OE L plan ik_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
            return bb["Lplan"]

        LF = float(E("OE_LF", "4.0"))
        pressed = lambda c: PT.hand_force(c, L, (ENV,)) >= 0.6 * LF
        DRAG = E("OE_DRAG", "0") == "1"
        LDEP = float(E("OE_LDEP", "0.004"))
        if DRAG:
            def Ld_wps1(c):
                hqL, pt, R = L_shape(c)
                p = L_point(c)
                bb["Ld_p0"] = p.copy()
                return [{"p": p + np.array([0.0, 0.0, 0.006]), "R": R, "T": 0.6}, {"p": p + np.array([0.0, 0.0, -LDEP]), "R": R, "T": 0.8}]

            def Ld_wps2(c):
                hqL, pt, R = L_shape(c)
                p = bb["Ld_p0"]
                return [{"p": p + np.array([0.0, 0.0, -LDEP]) + 0.5 * DXY, "R": R, "T": 1.2},
                        {"p": p + np.array([0.0, 0.0, -LDEP]) + DXY, "R": R, "T": 1.2}]
            lifted_op = lambda c: bool(bb.get("op_lifted"))
            steps += [Step("L_reach", JP(L, lambda c: L_plan(c)["knots"], T=2.4, hold_s=0.1, name="L_reach"), lane=L),
                      Step("L_press", TipServo(L, Ld_wps1, lambda c: L_shape(c)[1], lambda c: L_shape(c)[0], ko=lambda c: FH.keep_outs(c, L, finger_table_m=0.0, table=False), name="L_press"), lane=L, after="L_reach"),
                      Step("L_wait", Hold(L, lifted_op, name="L_wait"), lane=L, after="L_press"),
                      Step("L_drag", TipServo(L, Ld_wps2, lambda c: L_shape(c)[1], lambda c: L_shape(c)[0], ko=lambda c: FH.keep_outs(c, L, finger_table_m=0.0, table=False), name="L_drag"), lane=L, after="L_wait"),
                      Step("L_rdy", _Mark(lambda sk, c: bb.__setitem__("L_ready", True)), lane="mk3", after="L_drag"),
                      Step("L_hold", Hold(L, lambda c: bool(bb.get("L_release")), name="L_hold"), lane=L, after="L_drag"),
                      Step("op_up", _Mark(lambda sk, c: bb.__setitem__("op_lifted", True)), lane="mk4", after=f"{key}_lift")]
        from _lib import jointtakeoff as JT
        LOFF = E("OE_LOFF", "0") == "1"
        steps += [Step("L_off", JT.JointTakeoff(L, pose=None, T=0.7, abd=0.4), lane=L)] if (LOFF and not DRAG) else []
        LLIFT = E("OE_LLIFT", "0") == "1" and LAP

        def L_lift_plan(c):
            hqL, pt, f_loc, k_loc = L_geo(c)
            R = L_frame(c, *[float(x) for x in E("OE_LRDYR", "-30,45").split(",")])
            rx, ry, rz = (float(x) for x in E("OE_LRDY", "-0.20,0.03,0.11").split(","))
            res = AP.plan_path(c, L, [Pose(np.array([rx, ry, zt + rz]), R)], hand_q=hqL, trunk="fixed", allow=allow_names(c),
                               posture="adl", held_other=True, idle=None)
            print(AP.table(res.report, "OE L lift "), flush=True)
            res.knots = [{k_: float(v) for k_, v in q.items() if not trn(k_)} for q in res.knots]
            return res
        if LLIFT and not DRAG:
            steps += [Step("L_lift", AP.path_step(L, L_lift_plan, name="L_lift", hold_s=0.1), lane=L, after=f"{key}_carry"),
                      Step("L_lifted", _Mark(lambda sk, c: bb.__setitem__("L_lifted", True)), lane="mk5", after="L_lift")]
        LSH = E("OE_LSH", "1") == "1" and STAGE >= 3     # after the slit, re-press 14 mm nearer (the L middle finger lay on the strip, 4.5 N)
        LSHY = float(E("OE_LSHY", "0.014"))

        def L_point2(c):
            return L_point(c) - LSHY * (env_pose(c)[1] @ np.array([0.0, 1.0, 0.0]))

        def L_reach2_knots(c):
            hqL, pt, R = L_shape(c)
            p = L_point2(c)
            ch = FH.chain(c, L, [Pose(p + 0.02 * UP - R @ pt, R)], [hqL], FH.keep_outs(c, L, finger_table_m=0.0, table=False))
            print("OE L reach2 ik_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
            return [{k_: float(v) for k_, v in x[0].items() if not trn(k_)} for x in ch]
        steps += [] if DRAG else [Step("L_reach", JP(L, lambda c: L_plan(c)["knots"], T=float(E("OE_LT", "2.2")), hold_s=0.1, name="L_reach"), lane=L,
                       **({"after": "L_off"} if LOFF else ({"after": n("pre")} if LAP else {}))),
                  Step("L_press", LazyPress(L_shape, L, L_point, (ENV,), lambda c: bool(bb.get("L_shift" if LSH else "L_release")), F_touch=0.4, F_set=LF,
                                               F_max=2.2 * LF, v_free=0.02, v_press=0.008, seek_max=0.07, hold_s=0.1, retract=0.03,
                                               timeout_s=60.0), lane=L, after="L_reach"),
                  Step("L_rdy", _Mark(lambda sk, c: bb.__setitem__("L_ready", True)), lane="mk3", after="L_reach", when=pressed)]
        if LSH and not DRAG:
            steps += [Step("L_shm", _Mark(lambda sk, c: bb.__setitem__("L_shift", True)), lane="mk8", after=n("slit")),
                      Step("L_reach2", JP(L, L_reach2_knots, T=0.6, hold_s=0.05, name="L_reach2"), lane=L, after="L_press"),
                      Step("L_press2", LazyPress(L_shape, L, L_point2, (ENV,), lambda c: bool(bb.get("L_release")), F_touch=0.4, F_set=LF,
                                                 F_max=2.2 * LF, v_free=0.02, v_press=0.008, seek_max=0.07, hold_s=0.1, retract=0.03,
                                                 timeout_s=60.0), lane=L, after="L_reach2")]
        if STAGE >= 3:
            steps += ([Step("L_rel", _Mark(lambda sk, c: bb.__setitem__("L_release", True)), lane="mk2", after=n("flip"))] if E("OE_LREL", "drag") == "flip" else [])
            LHC = JointHomeW if E("OE_LHW", "1") == "1" else JH.JointHome
            steps += [Step("L_home", LHC(L, T=float(E("OE_LHT", "3.0")), retreat=E("OE_LRET", "up") or None, scene=(ENV, "letter"),
                                                  land_v=float(E("OE_LLV", "0.08")), land_T=float(E("OE_LLT", "1.2")), land_overlap=float(E("OE_LLO", "0.3")),
                                                  # with a 3 cm hover the L hand dragged on the table top, fell off its edge (50.5 N)
                                                  # and landed on the thigh (65.8 N, > 50 N 0.51 s): retreat higher, hover 10 cm above the rest
                                                  retreat_m=float(E("OE_LRM", "0.08")), land_m=float(E("OE_LLM", "0.10")), overlap=float(E("OE_LOV", "0.9"))),
                           lane=L, after="L_hold" if DRAG else ("L_press2" if LSH else "L_press")),
                      Step("Lh_m", _Mark(lambda sk, c: bb.__setitem__("Lh_done", True)), lane="mk11", after="L_home")]
        steps += [Step("mon", Mon(every=float(E("OE_MON", "0.25"))), lane="mon")]
        if E("OE_FROM", "") == "e6":      # DEV ONLY: resume from a snapshot taken at the end of drag2 (48.10 s)
            keep = {"oe_up2", "oe_f0app", "oe_f0bm", "oe_f0in", "oe_f0lift", "oe_f0out", "oe_p2w", "oe_flapp", "oe_fbm", "oe_fin", "oe_flift", "oe_fdown", "oe_fout", "oe_Rhome", "L_home", "L_home2", "mon"}
            for st in steps:
                if st.name not in keep:
                    st.skip_if = lambda c: True
        if E("OE_FROM", "") == "p2":      # DEV ONLY: resume from a snapshot at 54.00 s (P0 open, P2 raised)
            keep = {"oe_p2w", "oe_probe", "oe_Rhome", "L_home", "mon"} | set(E("OE_KEEP", "").split(","))
            for st in steps:
                if st.name not in keep:
                    st.skip_if = lambda c: True
        if E("OE_FROM", "") == "e5":      # DEV ONLY: resume from a snapshot taken after the opener set-down (R up done, L re-pressed)
            skip = set(bb.get("_pre_e5", set())) | {"L_reach", "L_press", "L_rdy", "L_shm", "L_reach2", "L_off", "L_lift", "L_lifted", "L_rel"}
            for st in steps:
                if st.name in skip:
                    st.skip_if = lambda c: True
        return Plan(*steps)


class JointHomeW(JH.JointHome):
    """JointHome whose rest is the side's WORLD wrist pose at the start (FK of info init_targets) solved on the
    PRESENT trunk (the R arm keeps the trunk leaned ~23 deg in E6; the plain rest joints on that trunk pressed the L hand
    into the thigh: 65.8-87.4 N, > 50 N 0.5-1.5 s in dev runs)."""
    def start(self, ctx):
        k, s = ctx.kin, self.side
        an = list(ctx.info["actuator_names"]); init = np.asarray(ctx.info["init_targets"], float)
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(dict(zip(an, init.tolist()))); k._fk()
        W0 = k.wrist(s); W0 = Pose(np.asarray(W0.p, float).copy(), np.asarray(W0.R, float).copy())
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
        arm = [n for n in an if n.startswith(f"{s}_") and n in set(k.arm_joints(s) if hasattr(k, "arm_joints") else an)]
        sol = k.solve(s, W0, q_nom={n: float(init[an.index(n)]) for n in arm}, iters=200, err="final")
        k.sync(ctx.obs["mj_qpos"])
        new = init.copy()
        for n_, v in sol.targets.items():
            if n_.startswith(f"{s}_") and n_ in an and not any(t in n_ for t in ("thumb", "index", "middle", "ring", "little")):
                new[an.index(n_)] = float(v)
        print(f"[JointHomeW] {s} rest on the present trunk: err_mm {1e3 * float(sol.pos_err_m):.1f}", flush=True)
        old_ = ctx.info["init_targets"]
        ctx.info["init_targets"] = new.tolist() if isinstance(old_, list) else new
        try:
            return super().start(ctx)
        finally:
            ctx.info["init_targets"] = old_


def LazyPress(shape_fn, *a, **kw):
    from _lib import palmpress as PM

    class _LP(PM.PalmPress):
        def start(self, ctx):
            hq, pt, R = shape_fn(ctx)
            self.hand_q = dict(hq)
            self.heel = np.asarray(pt, float)
            super().start(ctx)
    return _LP(*a, **kw)


class _Mark(Skill):
    name = "mark"
    claims = ()

    def __init__(self, fn):
        self.fn = fn

    def start(self, ctx):
        self.fn(self, ctx)

    def step(self, ctx):
        return Status.DONE
