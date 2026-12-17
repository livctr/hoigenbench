"""burner_stir reference plan (2026-11-22), built on earlier dev plans (the chain, the StirLoop, the roll-over route);
grip and lift from _lib/scoopgrip.Under.

Approach (official start, right hand only, contact-only; reads info constants, obs and ctx.kin; no sim state, hooks,
welds, teleports or assist; every pose from scene constants + IK, blended min-jerk joint paths, rhythm=True):
 1. Knob: _lib/knobturn.KnobTurn skirt pinch, counter-clockwise from medium (150) to 200 deg (low band 195-270).
 2. Spoon: reach in front of the handle end palm up, slide index + middle under it, thumb on top (scoop grip,
    PinchHold 3 N), lift 9 cm with the trunk.
 3. Carry: roll the spoon over about its handle during the move to the pot (a palm-up grip cannot stir), dip
    at the pot's far side to the stir attitude ABOVE the soup, re-measure the spoon in the wrist frame (obs) and plan the
    stir ring with the measured grip.
 4. Stir: StirLoop, one continuous joint-space ring (periodic spline of 12 IK knots, ramped rate, spiral entry) with a
    slow depth loop on the MEASURED bowl height (obs): the bowl centre is kept 4.9 cm over the pot base (soup level 5.4,
    the bowl's tip ~1 cm over the floor at el 60), so it sweeps the meatballs without scraping the pot.
 5. Return: lift out at the far side, roll back palm up over the rest, set the spoon down until the rest carries it,
    unload, open, slide back out, hand home.

Task v2 (spoon grasp: thumb + >= 1 opposed finger); this plan's defaults scored 95.77 in development.

Chosen constants (DEFAULTS below; dev overrides via env SP only when BS_DEV=1):
 - kt_F 13 N, kt_lead 30, kt_stroke 60, kt_goal 203: the knob pinch at the library's 6 N slipped (12 deg of knob per
   40 deg of hand, 5 strokes, 17.3 s); 13 N (a light pinch: adult pinch strength is ~70-100 N) turns it 26 deg per
   stroke: 2 strokes + a short third, knob at 203-204 by ~8 s. 203 = 8 deg inside the low band. With
   200 the turn ends after stroke 2 and that release's rise drags the fin back to ~120 deg: kept at 203.
 - kt_rel_wait 0.3 (KnobTurnS): the final release opens the pads in place before the hand rises (let go, then lift).
 - el5 60, roll5 -145: the stir attitude (spoon 60 deg down, turned 145 deg about its handle). At el 50 the tip
   rides onto the meatballs and the bowl leaves the soup; at el 60 the near rim clears the handle by ~3 cm at
   r 3 cm and the tip sits below the balls' equator; IK mid-range. Roll -145 keeps the index on the handle more often
   than -160 (53 % vs 0-43 % of stir frames; -175 drops the spoon); the grip is thumb against middle (+ index).
 - r_s 0.03, c_off 0: the ring radius / centre (rubric zone 1.5-7.5 cm; keeps the bowl off the wall).
 - z_t 0.049, z_lo 0.040, z_hi2 0.060, k_z 2.5: the depth loop's target and its two planned rings (in the zone
   ~95 % of stir frames, spoon-pot force ~0 N after the entry).
 - n_circ 6, t_circ 1.0: six circuits at 1 s each ("an easy pace": rubric full credit >= 0.5 s per circuit).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

REF = Path(__file__).resolve().parents[1]   # reference/ (_lib)
sys.path.insert(0, str(REF))
sys.path.insert(0, str(REF / "burner_stir"))
from _lib import edgepinch as EP  # noqa: E402
from _lib import scoopgrip as UN  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import knobturn as KT  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.kin import KeepOut, DEFAULT_GROUPS, Pose  # noqa: E402
from hoigenbench.skills.transport import support_force_ext  # noqa: E402

DEFAULTS = {"stop": "rs", "meas_ring": True, "kt_lead": 30, "kt_stroke": 60, "kt_F": 13, "kt_goal": 203, "c_off": 0.0,
            "r_s": 0.03, "n_circ": 6, "t_circ": 1.0, "el5": 60, "roll5": -145, "stir_mode": "loop", "k_z": 2.5,
            "z_t": 0.049, "z_lo": 0.040, "z_hi2": 0.060}
SP = {**DEFAULTS, **(json.loads(os.environ.get("SP", "{}")) if os.environ.get("BS_DEV") == "1" else {})}
g = lambda k, d: SP.get(k, d)  # noqa: E731

SIDE, KNOB, POT, SPOON = "R", "knob", "pot", "spoon"
BOWL = np.array([0.1125, 0.0, 0.005])          # the bowl centre, spoon frame (catalog / rubric BOWL_LOCAL)
CX = g("cx", -0.12)                           # pinch centre along the handle (spoon x; end at -0.15)
TILT = g("tilt", 30.0)                         # approach tilt toward the bowl end (deg)
W_H, W_OPEN = g("w_h", 0.0085), g("w_open", 0.030)      # TriGrip w = gap + 10 mm        # handle width; open aperture
F_GOAL = g("f_goal", 3.0)
EL, HEAD = g("el", 45.0), tuple(g("head", [0.3, -1.0]))
R_ST = g("r_st", 0.035)
N_CIRC, T_CIRC = g("n_circ", 3.4), g("t_circ", 1.2)
DY_SET = g("dy_set", -0.006)
Z_OVER = g("z_over", 0.15)                     # bowl height over the pot base when entering / leaving
IDX_MAX = g("idx_max", 1.0)                    # index press share (hover -> press)
TRUNK = g("trunk", True)
STOP = g("stop", "updown")                      # DEFAULT = the stage (pick, lift 9 cm, hold, set down); "full" = the whole chain (NOT working); carry / stir / return with the trunk (arm alone 40-105 mm off)



class KnobTurnS(KT.KnobTurn):
    """KnobTurn whose FINAL release opens the pads in place for kt_rel_wait s before the hand rises (at the 13 N
    pinch the index was still on the fin when the hand rose and turned the knob back 201 -> 119 deg)."""

    def _release_plan(self, ctx, final):
        super()._release_plan(ctx, final)
        w = float(g("kt_rel_wait", 0.3))
        if final and w > 0:
            sp = self.spl

            class _Delayed:
                T = sp.T + w

                def __call__(self_, t):
                    return sp(max(0.0, t - w))
            self.spl = _Delayed()
            self.t_expected_end = ctx.t + self.spl.T

def att(el_deg, head):
    """Spoon attitude: +x (bowl) pitched el_deg down, the handle heading `head` (xy) from the bowl."""
    h = np.array([head[0], head[1], 0.0]); h /= np.linalg.norm(h)
    el = math.radians(el_deg)
    u = np.array([h[0] * math.cos(el), h[1] * math.cos(el), math.sin(el)])
    x = -u
    z = np.array([0.0, 0.0, 1.0]) - x * x[2]; z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z], 1)


def pot_keep_outs(info, p, margin=0.010):
    c = info["constants"]["objects"][POT]
    lo, hi = c["aabb"]
    r_rim = max(-float(lo[0]), -float(lo[1]), float(hi[1]))
    R = np.asarray(c.get("R", np.eye(3)), float) if "R" in c else None
    return [KeepOut("capsule", (p.copy(), p + np.array([0.0, 0.0, float(hi[2])]), r_rim), DEFAULT_GROUPS, margin, "pot_body")]


class IdxDown(Skill):
    """Marks the time the squeeze held; TriGrip then brings the index down onto the top face (0.3 s)."""
    name = "idx_down"
    claims = ()

    def start(self, ctx):
        ctx.blackboard["sp_idx_t"] = ctx.t
        if g("hs", None):                         # grip co-contraction (hand stiffness) for the hold
            ctx.cmd.stiff(f"{SIDE}_hand", float(g("hs", 1.0)))
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + 0.4

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= g("idx_wait", 0.4) else Status.RUNNING


class SetF(Skill):
    """Sets a PinchHold's force goal (a firmer squeeze while the spoon is turned over and stirring) and ends."""
    name = "set_f"
    claims = ()
    timeout_s = 1.0

    def __init__(self, hold, F):
        self.hold, self.F = hold, float(F)

    def start(self, ctx):
        self.hold.F_goal = self.F
        ctx.mark(skill=self.name, event="F", F=self.F)
        self.t_expected_end = ctx.t

    def step(self, ctx):
        return Status.DONE


class StirLoop(Skill):
    """One continuous stir. The arm runs round a closed ring of IK knots (periodic Catmull-Rom in joint space, the
    angular rate ramped in and out, no stop at a knot) and the DEPTH is contact-aware: two rings are planned (bowl centre
    at z_lo / z_hi) and the command blends them by lam, which a slow integral law drives so that the MEASURED bowl
    centre height (obs) stays at z_t: in the soup, off the floor, whatever the pitch the grip has let go to. The entry
    blends from the current command (the hover) into the ring over T_in while the circle already turns (a spiral in)."""
    name = "sp_stir"

    def __init__(self, side, rings_fn, meas_z, z_lo, z_hi, z_t, n_circ, t_circ, claims, T_in=0.8, T_r=0.5, k=2.5,
                 rate=0.03, lam_lim=(-0.5, 1.5), name=None):
        self.side, self.rings_fn, self.meas_z = side, rings_fn, meas_z
        self.z_lo, self.z_hi, self.z_t = float(z_lo), float(z_hi), float(z_t)
        self.n_circ, self.t_circ, self.T_in, self.T_r, self.k, self.rate, self.lam_lim = n_circ, t_circ, T_in, T_r, k, rate, lam_lim
        self.claims = tuple(claims)
        self.T = n_circ * t_circ + T_r
        self.timeout_s = self.T + 4.0
        if name:
            self.name = name

    def start(self, ctx):
        from hoigenbench.skills.reach import ArmDriver, commanded
        ArmDriver.of(ctx, self.side).claim(self)
        lo, hi = self.rings_fn(ctx)
        self.names = list(lo[0])
        self.QL = np.array([[q[n] for n in self.names] for q in lo])
        self.QH = np.array([[q[n] for n in self.names] for q in hi])
        q0 = commanded(ctx, self.names)
        self.q0 = np.array([q0[n] for n in self.names])
        self.lam = (g("z_0", self.z_t) - self.z_lo) / (self.z_hi - self.z_lo)    # z_0: the ring's entry depth
        self.phi, self.t0, self.zf, self.t_log = 0.0, ctx.t, None, ctx.t
        self.QL0, self.QH0, self.t_bl, self.t_re = self.QL, self.QH, -1e9, ctx.t   # re-plan blend state
        self.t_expected_end = ctx.t + self.T
        ctx.mark(skill=self.name, event="start", knots=len(lo), lam=round(self.lam, 2))

    @staticmethod
    def _ss(x):
        x = min(1.0, max(0.0, x))
        return x * x * x * (10 - 15 * x + 6 * x * x)

    def ring(self, phi, lam, b=1.0):
        QL = (1 - b) * self.QL0 + b * self.QL
        QH = (1 - b) * self.QH0 + b * self.QH
        Q = (1 - lam) * QL + lam * QH
        n = len(Q)
        u = phi / (2 * math.pi) * n
        i = int(math.floor(u)); t = u - i
        p0, p1, p2, p3 = Q[(i - 1) % n], Q[i % n], Q[(i + 1) % n], Q[(i + 2) % n]
        return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)

    def step(self, ctx):
        from hoigenbench.skills.reach import ArmDriver, write
        if ArmDriver.of(ctx, self.side).superseded(self):
            return Status.DONE
        t = ctx.t - self.t0
        w = self._ss(t / self.T_r) * self._ss((self.T - t) / self.T_r) * 2 * math.pi / self.t_circ
        self.phi += w * ctx.dt
        z = float(self.meas_z(ctx))
        self.zf = z if self.zf is None else self.zf + (z - self.zf) * min(1.0, ctx.dt / 0.08)
        if t > self.T_in:
            v = max(-self.rate, min(self.rate, self.k * (self.z_t - self.zf)))
            self.lam = max(self.lam_lim[0], min(self.lam_lim[1], self.lam + v * ctx.dt / (self.z_hi - self.z_lo)))
        re = g("remeas", 0.0)                      # re-measure the grip and re-plan both rings every `re` s
        if re and t > self.T_in and ctx.t - self.t_re >= re and t < self.T - self.T_r:
            b_ = self._ss((ctx.t - self.t_bl) / g("T_bl", 0.3))
            self.QL0, self.QH0 = (1 - b_) * self.QL0 + b_ * self.QL, (1 - b_) * self.QH0 + b_ * self.QH
            lo, hi = self.rings_fn(ctx)
            self.QL = np.array([[q[n] for n in self.names] for q in lo])
            self.QH = np.array([[q[n] for n in self.names] for q in hi])
            self.t_bl = self.t_re = ctx.t
        b = self._ss((ctx.t - self.t_bl) / g("T_bl", 0.3))
        a = self._ss(t / self.T_in)
        write(ctx, dict(zip(self.names, (1 - a) * self.q0 + a * self.ring(self.phi, self.lam, b))))
        if ctx.t - self.t_log >= 0.5:
            self.t_log = ctx.t
            ctx.mark(skill=self.name, event="loop", turns=round(self.phi / (2 * math.pi), 2), z=round(self.zf, 4), lam=round(self.lam, 2))
        return Status.DONE if t >= self.T else Status.RUNNING


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        ctx.kin.sync(ctx.obs["mj_qpos"])
        tri = UN.Under(ctx.kin, ctx.obs["mj_qpos"], SIDE, b_end=-(0.15 + CX), lever=g("lever", 0.015), fb=tuple(g("fb", [0.0, 0.030])))
        z_tri, f_tri = tri.solve(*g("und0", [0.0, -40.0, 220.0]), span=tuple(g("und_span", [25.0, 40.0, 45.0])))
        fam = tri.family(z_tri)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="plan", event="under", fun=round(f_tri, 3), pyr=[round(math.degrees(v), 1) for v in z_tri[-3:]],
                 hand=[round(math.degrees(v)) for v in z_tri[:UN.NX]])
        gs = sorted(fam)
        Xf = np.array([fam[k][:UN.NX] for k in gs])
        bb = ctx.blackboard

        class TriGrip:
            """w = gap + 10 mm: the thumb pad's gap over the top face; the fingers wait 1.5 mm under the bottom face."""
            fingers = g("n_held", 1)

            @staticmethod
            def q(w, idx=None):
                gg = float(np.clip(w - 0.010, gs[0], gs[-1]))
                q_ = tri.q(np.array([np.interp(gg, gs, Xf[:, j]) for j in range(UN.NX)]))
                t_on = bb.get("sp_idx_on")            # index (+ ring) pressed onto the handle for the stir
                if t_on is not None:
                    now = bb["sp_now"]()
                    a_ = min(1.0, max(0.0, (now - t_on) / 0.3))
                    if bb.get("sp_idx_off") is not None:
                        a_ *= 1.0 - min(1.0, max(0.0, (now - bb["sp_idx_off"]) / 0.3))
                    for k_, v_ in (("index_mcp_flex", g("idx_f", 0.0)), ("index_curl", g("idx_c", 0.0)), ("index_mcp_abd", g("idx_a", 0.0)),
                                   ("ring_mcp_flex", g("ring_f", 0.0)), ("ring_curl", g("ring_c", 0.0)),
                                   ("little_mcp_flex", g("ring_f", 0.0)), ("little_curl", g("ring_c", 0.0))):
                        q_[f"{SIDE}_{k_}"] += a_ * v_
                return q_
        bb["sp_now"] = lambda: ctx.t
        eg = TriGrip()
        o, po = ctx.scene.obj(SPOON), ctx.scene.obj(POT)
        ps0, Rs0 = np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()
        pp0 = np.asarray(po.pos, float).copy()
        rc = info["constants"]["objects"]["rest"]
        top = float(rc["top_z_world"])
        c_loc = np.array([CX, 0.0, 0.004])
        u_loc = np.array([0.0, 1.0, 0.0])                 # thumb on the handle's right side (IK: the clean branch)
        t = math.radians(TILT)
        a_loc = np.array([math.sin(t), 0.0, -math.cos(t)])
        z_st = g("z_st", 0.004 + 0.0375 * math.sin(math.radians(EL)) + 0.005 * math.cos(math.radians(EL)) + 0.006)
        R_rest = att(0.0, (0.0, -1.0)) if abs(Rs0[1, 0] - 1.0) < 0.05 else Rs0
        rx = lambda dg: UN.rot(0, math.radians(dg))                       # spoon roll about its own axis (stage knobs)
        R_mid, R_st = att(20.0, tuple(g("head_mid", [0.15, -1.0]))) @ rx(g("roll_mid", 0.0)), att(EL, HEAD) @ rx(g("roll_st", 0.0))
        p_set = ps0 + np.array([0.0, DY_SET, 0.0])
        rest_box = (np.array([rc["pos"][0], rc["pos"][1], top - 0.01]), np.array([0.052, 0.112, 0.012]),
                    ("hand", "forearm", "upper", "fingers"), 0.004, "rest")
        pad_box = (np.array([0.32, 0.10, 0.79]), np.array([0.05, 0.03, 0.02]), ("hand", "forearm", "upper"), 0.01, "pad")
        KO = FH.keep_outs(ctx, SIDE, boxes=[rest_box, pad_box]) + pot_keep_outs(info, pp0)
        hq_open, hq_h = eg.q(W_OPEN, 0.0), eg.q(W_H, 1.0)

        Rb_loc = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])   # columns b = x, t = z, s = x x z = -y

        def wrist(Rs, ps, w):
            return tri.wrist(z_tri, ps + Rs @ c_loc, Rs @ Rb_loc)

        def grip_meas(ctx, key):
            """The spoon's pose in the wrist frame, MEASURED (obs: FK of qpos + the spoon's pose), kept on the
            blackboard: the turned-over spoon sits ~4 deg flatter / 13 deg more rolled than the planned grip (a2), which
            put the bowl tip into the pot's wall at the planned stir knots."""
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            Wm = k.wrist(SIDE)
            Rw, pw = np.asarray(Wm.R, float), np.asarray(Wm.p, float)
            o_ = ctx.scene.obj(SPOON)
            bb[key] = (Rw.T @ np.asarray(o_.R, float), Rw.T @ (np.asarray(o_.pos, float) - pw))
            Wp = wrist(Rs0, ps0, W_H)
            Rp = np.asarray(Wp.R, float).T @ Rs0
            pp_ = np.asarray(Wp.R, float).T @ (ps0 - np.asarray(Wp.p, float))
            ang = math.degrees(math.acos(float(np.clip((np.trace(Rp.T @ bb[key][0]) - 1) / 2, -1, 1))))
            ctx.mark(skill="plan", event=key, d_pos_mm=[round(v * 1e3, 1) for v in (bb[key][1] - pp_)], d_ang=round(ang, 1))
            return bb[key]

        def wrist_m(Rs, ps, key="sp_grip_m"):
            if not g("meas", True) or key not in bb:
                return wrist(Rs, ps, W_H)
            Rws, pws = bb[key]
            Rw = Rs @ Rws.T
            return Pose(np.asarray(ps, float) - Rw @ pws, Rw)

        def sp_of_bowl(Rs, b):
            return Rs, np.asarray(b, float) - Rs @ BOWL

        def knots(poses, hq, name, seed_key=None, store_key=None):
            """Warm-started IK chain with the trunk (arm alone misses the carry / stir poses by 40-105 mm).
            store_key: keep the current command (the pick posture) on the blackboard; seed_key: seed the chain from it
            (the set-down from the stir end misses by 66 mm, from the pick posture 2 mm)."""
            def fn(ctx):
                if store_key:
                    bb[store_key] = dict(ctx.cmd.targets) if isinstance(ctx.cmd.targets, dict) else {n: float(ctx.cmd.targets[i]) for n, i in ctx.cmd.index.items()}
                seed = bb.get(seed_key) if seed_key else None
                res = FH.chain(ctx, SIDE, poses, [hq] * len(poses), KO, seed=seed, iters=200, trunk=TRUNK)
                errs = [(round(s.pos_err_true_m * 1e3, 1), round(math.degrees(s.rot_err_true_rad), 1)) for _, s in res]
                ctx.mark(skill="plan", event=name, errs=errs)
                return [EP.arm_only(ctx, SIDE, q, trunk=TRUNK) for q, _ in res]
            return fn
        ARM = (f"{SIDE}_arm", "trunk") if TRUNK else (f"{SIDE}_arm",)

        from hoigenbench.skills import kin as KM
        JN = ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")
        SEEDQ = [{f"{SIDE}_{n}": math.radians(v) for n, v in zip(KM.ARM[2:], s_)} for s_ in KM.SEEDS]

        def margin(q):                                # smallest distance of an arm joint to its bound (deg)
            m_ = ctx.kin.m
            return min(math.degrees(min(q[f"{SIDE}_{n}"] - m_.jnt_range[m_.joint(f"{SIDE}_{n}").id][0],
                                        m_.jnt_range[m_.joint(f"{SIDE}_{n}").id][1] - q[f"{SIDE}_{n}"])) for n in JN)

        def knots_rs(poses_fn, hq, name, seed_key=None, multi=None):
            """IK per knot, warm from the previous knot; at the `multi` knots (default all) also from the library's
            restart seeds (kin.SEEDS overlaid on the warm posture); among the solutions within 3 mm / 3 deg the one with
            the widest joint margin wins (a warm / first-ok restart picks the sh_rot-at-bound branch)."""
            def fn(ctx):
                poses = poses_fn(ctx) if callable(poses_fn) else poses_fn
                q = bb.get(seed_key) if seed_key else None
                if q is None:
                    q = dict(ctx.cmd.targets) if isinstance(ctx.cmd.targets, dict) else {n: float(ctx.cmd.targets[i]) for n, i in ctx.cmd.index.items()}
                out, errs = [], []
                for i_, P in enumerate(poses):
                    seeds = [q] + ([dict(q, **sd) for sd in SEEDQ] if (multi is None or i_ in multi) else [])
                    cands = []
                    for sd in seeds:
                        s1 = FH.solve(ctx, SIDE, P, hq, KO, seed=sd, iters=300, trunk=TRUNK, restarts=False)
                        cands.append((s1.pos_err_true_m, s1.rot_err_true_rad, FH.arm_q(s1, SIDE, hq)))
                    ok = [c_ for c_ in cands if c_[0] < 0.003 and c_[1] < math.radians(3)] or sorted(cands, key=lambda c_: c_[0])[:1]
                    e_p, e_r, q = max(ok, key=lambda c_: margin(c_[2]))
                    out.append(q)
                    errs.append((round(e_p * 1e3, 1), round(math.degrees(e_r), 1), round(margin(q))))
                ctx.kin.sync(ctx.obs["mj_qpos"])
                ctx.mark(skill="plan", event=name, errs=errs,
                         arm=[{k[2:]: round(math.degrees(v)) for k, v in qq.items() if any(t in k for t in ("shoulder", "elbow", "forearm", "wrist"))} for qq in out[:3] + out[-1:]])
                bb[f"sp_q_{name}"] = out[-1]
                return [EP.arm_only(ctx, SIDE, qq, trunk=TRUNK) for qq in out]
            return fn

        SLIDE = g("slide", 0.075)

        def reach_knots(ctx):
            bb["sp_pre_q"] = dict(ctx.cmd.targets) if isinstance(ctx.cmd.targets, dict) else {n: float(ctx.cmd.targets[i]) for n, i in ctx.cmd.index.items()}
            P = wrist(Rs0, ps0, W_OPEN)
            pre = Pose(P.p + Rs0 @ np.array([-SLIDE, 0.0, g("pre", 0.0)]), P.R)
            via = Pose(pre.p + np.array([0.0, -g("via_y", 0.03), g("via", 0.04)]), P.R)
            res = FH.chain(ctx, SIDE, [via, pre], [hq_open, hq_open], KO, iters=200, trunk=g("reach_trunk", False))
            ctx.mark(skill="plan", event="reach", errs=[(round(s.pos_err_true_m * 1e3, 1), round(math.degrees(s.rot_err_true_rad), 1)) for _, s in res])
            return [q for q, _ in res]

        cl_open = z_tri[UN.NX:UN.NX + 3].copy()

        def pinch_meas(ctx):
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            W = k.wrist(SIDE)
            return np.asarray(W.p, float) + np.asarray(W.R, float) @ cl_open

        bowl_pt = EP.obj_point(SPOON, BOWL)
        org_pt = EP.obj_point(SPOON, (0.0, 0.0, 0.0))
        c_pick = ps0 + Rs0 @ c_loc

        # carried knots: lift, mid, over the pot entry
        b_mid = np.array(g("b_mid", [0.13, 0.27, 0.93]))
        b_in = pp0 + np.array([R_ST, 0.0, Z_OVER])
        carry_poses = [wrist(Rs0, ps0 + np.array([0, 0, g("lift", 0.09)]), W_H), wrist(*sp_of_bowl(R_mid, b_mid), W_H),
                       wrist(*sp_of_bowl(R_st, b_in), W_H)]
        if STOP in ("lift", "updown", "rs"):
            carry_poses = carry_poses[:g("n_lift", 1)]
        th0 = 0.0
        n_wp = int(round(N_CIRC * 16))
        circle = [pp0 + np.array([R_ST * math.cos(th0 + 2 * math.pi * N_CIRC * k / n_wp),
                                  R_ST * math.sin(th0 + 2 * math.pi * N_CIRC * k / n_wp), z_st]) for k in range(1, n_wp + 1)]
        th_end = th0 + 2 * math.pi * N_CIRC
        b_out = pp0 + np.array([R_ST * math.cos(th_end), R_ST * math.sin(th_end), Z_OVER])
        back_poses = [wrist(*sp_of_bowl(R_mid, b_mid), W_H), wrist(Rs0, p_set + np.array([0, 0, 0.04]), W_H)]

        def retreat_wp(ctx):                          # straight back out from under the handle (the way in)
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            return [np.asarray(k.wrist(SIDE).p, float) + Rs0 @ np.array([-SLIDE, 0.0, 0.0])]

        def retreat_knots(ctx):                       # then back over the table's front edge, toward the body (before going home)
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(ctx.cmd.targets)
            k._fk()
            W = k.wrist(SIDE)
            P = Pose(np.array(g("ret_p", [0.17, -0.20, 0.80])), np.asarray(W.R, float))
            res = FH.chain(ctx, SIDE, [P], [hq_open], KO, iters=200, trunk=False)
            ctx.mark(skill="plan", event="ret2", errs=[(round(s_.pos_err_true_m * 1e3, 1), round(math.degrees(s_.rot_err_true_rad), 1)) for _, s_ in res])
            return [EP.arm_only(ctx, SIDE, q) for q, _ in res]

        def down2():                                  # the hand back to its pick location on the rest: the fingers unload
            return Step("sp_down2", EP.CartPath(SIDE, [c_pick + np.array([0.0, DY_SET, g("dz_rel", 0.0)])], T=g("T_down2", 0.5), point=pinch_meas,
                                                hold_s=0.1, name="sp_down2"), lane=SIDE, after="sp_down")

        def ret_steps():
            return [Step("sp_ret", EP.CartPath(SIDE, retreat_wp, T=g("T_ret", 0.8), name="sp_ret"),
                         lane=SIDE, after="sp_down2", when=EP.released("sp")),
                    Step("sp_ret2", FH.JointPath(SIDE, retreat_knots, T=g("T_ret2", 1.0), claims=(f"{SIDE}_arm",), name="sp_ret2"),
                         lane=SIDE, after="sp_ret", overlap_s=0.15),
                    Step("home", FH.JointHome(SIDE, T=1.6, rest_s=1.0, trunk=True), lane=SIDE, after="sp_ret2", overlap_s=0.2)]

        ph = EP.PinchHold(SIDE, eg, SPOON, key="sp", F_goal=F_GOAL, w_open=W_OPEN, w_min=g("w_min", 0.002), k=g("k_hold", 6e-3))
        steps = []
        first = {}
        if not g("skip_knob", False):
            steps.append(Step("knob", KnobTurnS(SIDE, KNOB, q_goal_deg=g("kt_goal", 203.0), omega_deg_s=g("kt_omega", 50.0), ko_as_box=(SPOON,),
                                                  trim_deg=(10.0, 0.0), lead_deg=g("kt_lead", 12.0), stroke_deg=g("kt_stroke", 70.0),
                                                  F_goal=g("kt_F", 6.0)), lane=SIDE))
            first = dict(after="knob", overlap_s=0.2)
        stop = STOP
        steps += [
            Step("sp_reach", FH.JointPath(SIDE, reach_knots, T=g("T_reach", 1.8)), lane=SIDE, **first),
            Step("sp_desc", EP.CartPath(SIDE, [c_pick], T=g("T_desc", 1.0), point=pinch_meas, hold_s=0.15, name="sp_desc"),
                 lane=SIDE, after="sp_reach", overlap_s=0.15),
            Step("sp_keep", FH.HandTo(SIDE, hq_open, 0.1, hold_until=lambda c: c.blackboard.get("steps", {}).get("sp_desc") == "done"),
                 lane=f"{SIDE}_hand", after="sp_reach"),
            Step("sp_hold", ph, lane=f"{SIDE}_hand", after="sp_keep"),
        ]
        steps += [Step("sp_idx", IdxDown(), lane="flag2",
                       after="sp_desc", when=EP.held("sp"))]
        if stop != "grasp":
            steps += [
                Step("sp_lift", FH.JointPath(SIDE, knots(carry_poses, hq_h, "carry", store_key="sp_pick_q"), T=g("T_carry", 2.2),
                                             claims=ARM, name="sp_lift"),
                     lane=SIDE, after="sp_idx", when=EP.held("sp")),
            ]
        if stop == "updown":                          # stage test: pick, lift, hold, set down, let go (no stir)
            steps += [
                Step("sp_down", EP.CartPath(SIDE, [p_set + np.array([0.0, 0.0, -0.003])], T=g("T_down", 1.4), point=org_pt,
                                            until=lambda c: float(c.scene.obj(SPOON).pos[2]) < ps0[2] + 0.008 and support_force_ext(c, SPOON) > 0.25,
                                            hold_s=0.1, name="sp_down"),
                     lane=SIDE, after="sp_lift"),
                down2(),
                Step("sp_open", EP.set_key("sp_open"), lane="flag", after="sp_down2"),
            ] + ret_steps()
        elif stop == "rs":                            # roll-over route: roll over in the carry, dip at the far side, stir
            hd = np.array(g("rs_head", [1.0, -1.0]) + [0.0]); hd /= np.linalg.norm(hd)
            hdl = tuple(hd[:2])
            lean = g("lean_r", 0.030)
            R3 = att(g("el3", 38.0), hdl) @ rx(g("roll3", -125.0))
            K3 = wrist(*sp_of_bowl(R3, pp0 - lean * hd + np.array([0.0, 0.0, g("z3", 0.16)])), W_H)
            R5 = att(g("el5", 54.0), hdl) @ rx(g("roll5", -150.0))
            r_s, z_s = g("r_s", 0.032), g("z_s", 0.049)
            th0 = math.atan2(-hd[1], -hd[0])
            NC = g("nc", 12)

            def dip_poses(ctx):                       # to the stir attitude ABOVE the zone (bowl clear of the meatballs)
                grip_meas(ctx, "sp_grip_m")
                bb["sp_idx_on"], bb["sp_idx_off"] = ctx.t + g("idx_dt", 0.0), None
                return [wrist_m(*sp_of_bowl(R5, pp0 + np.array([r_s * math.cos(th0), r_s * math.sin(th0), g("z_hi", 0.075)])))]

            def ring_poses(ctx):                      # re-measured in the air at the stir attitude: down into the circle
                if g("meas_ring", True):
                    grip_meas(ctx, "sp_grip_m")
                cc = pp0 + g("c_off", 0.0) * hd                # circle centre shifted toward the hand (the bowl drifts out, a8)
                return [wrist_m(*sp_of_bowl(R5, cc + np.array([r_s * math.cos(th0 + g("dir", 1) * 2 * math.pi * k / NC),
                                                               r_s * math.sin(th0 + g("dir", 1) * 2 * math.pi * k / NC), z_s])))
                        for k in range(0, NC + 1)]
            n_k = int(round(N_CIRC * NC))
            cc0 = pp0 + g("c_off", 0.0) * hd
            NW = 16
            circ_pts = [cc0 + np.array([r_s * math.cos(th0), r_s * math.sin(th0), z_s])] + [
                cc0 + np.array([r_s * math.cos(th0 + g("dir", 1) * 2 * math.pi * k / NW), r_s * math.sin(th0 + g("dir", 1) * 2 * math.pi * k / NW), z_s])
                for k in range(1, int(round(N_CIRC * NW)) + 1)]
            ring_fn = knots_rs(ring_poses, hq_h, "ring", seed_key="sp_q_steep", multi=())

            def stir_knots(ctx):                      # [down at th0] + n_k ring knots
                one = ring_fn(ctx)
                return [one[0]] + [one[1 + k % NC] for k in range(n_k)]
            def rings_fn(ctx):                        # two closed rings (bowl centre at z_lo / z_hi), measured grip
                grip_meas(ctx, "sp_grip_m")
                cc = pp0 + g("c_off", 0.0) * hd
                out = []
                for zz in (g("z_lo", 0.036), g("z_hi2", 0.062)):
                    poses = [wrist_m(*sp_of_bowl(R5, cc + np.array([r_s * math.cos(th0 + g("dir", 1) * 2 * math.pi * k / NC),
                                                                    r_s * math.sin(th0 + g("dir", 1) * 2 * math.pi * k / NC), zz])))
                             for k in range(NC)]
                    out.append(knots_rs(poses, hq_h, f"ring{len(out)}", seed_key="sp_q_steep", multi=())(ctx))
                return out

            def bowl_z(ctx):                          # the bowl centre over the pot base, measured (obs)
                o_ = ctx.scene.obj(SPOON)
                return float((np.asarray(o_.pos, float) + np.asarray(o_.R, float) @ BOWL)[2] - pp0[2])
            def up_poses(c):
                if bb.get("sp_idx_on") is not None and g("idx_keep", False) is False:
                    bb["sp_idx_off"] = c.t
                if g("meas_up", False):
                    grip_meas(c, "sp_grip_m")
                return [wrist_m(*sp_of_bowl(R5, pp0 - lean * hd + np.array([0.0, 0.0, g("z_up", 0.16)])))]
            _unused = lambda c: [wrist_m(*sp_of_bowl(R5, pp0 - lean * hd + np.array([0.0, 0.0, g("z_up", 0.16)])))]
            K7 = wrist(Rs0, p_set + np.array([0, 0, g("z7", 0.04)]), W_H)
            steps += [
                Step("sp_roll", FH.JointPath(SIDE, knots_rs([K3], hq_h, "roll"), T=g("T_roll", 2.4), claims=ARM, name="sp_roll"),
                     lane=SIDE, after="sp_lift", overlap_s=0.15),
                Step("sp_firm", SetF(ph, g("f_stir", 5.0)), lane="flag3", after="sp_lift"),
                Step("sp_dip", FH.JointPath(SIDE, knots_rs(dip_poses, hq_h, "steep", multi=(0,)), T=g("T_dip", 1.6), claims=ARM, name="sp_dip", hold_s=g("dip_hold", 0.35)),
                     lane=SIDE, after="sp_roll", overlap_s=0.1),
                (Step("sp_stir", EP.CartPath(SIDE, circ_pts, T=N_CIRC * T_CIRC, point=bowl_pt, ki=g("ki", 2.0), corr_max=g("corr", 0.02),
                                             trunk=TRUNK, name="sp_stir"), lane=SIDE, after="sp_dip", overlap_s=0.05)
                 if g("stir_mode", "loop") == "cart" else
                 Step("sp_stir", StirLoop(SIDE, rings_fn, bowl_z, g("z_lo", 0.036), g("z_hi2", 0.062), g("z_t", 0.047), N_CIRC, T_CIRC, ARM,
                                          T_in=g("T_in", 0.8), k=g("k_z", 2.5)), lane=SIDE, after="sp_dip", overlap_s=0.05)
                 if g("stir_mode", "loop") == "loop" else
                 Step("sp_stir", FH.JointPath(SIDE, stir_knots, T=N_CIRC * T_CIRC, claims=ARM, name="sp_stir", profile=g("stir_prof", "minjerk"),
                                             stiff=({f"{SIDE}_arm": g("stir_stiff", 1.0)} if g("stir_stiff", None) else None)),
                     lane=SIDE, after="sp_dip", overlap_s=0.05)),
            ]
            if g("rs_ret", True):                     # back: lift out at the far side (rolled), roll back to palm up over the rest, set down
                steps += [
                    Step("sp_up", FH.JointPath(SIDE, knots_rs(up_poses, hq_h, "up", multi=()), T=g("T_up", 1.2), claims=ARM, name="sp_up"),
                         lane=SIDE, after="sp_stir", overlap_s=0.05),
                    Step("sp_back", FH.JointPath(SIDE, knots_rs([K7], hq_h, "back"), T=g("T_back", 2.4), claims=ARM, name="sp_back"),
                         lane=SIDE, after="sp_up", overlap_s=0.1),
                    Step("sp_soft", SetF(ph, F_GOAL), lane="flag3", after="sp_back"),
                    Step("sp_down", EP.CartPath(SIDE, [p_set + np.array([0.0, 0.0, -0.003])], T=g("T_down", 1.2), point=org_pt,
                                                until=lambda c: float(c.scene.obj(SPOON).pos[2]) < ps0[2] + 0.008 and support_force_ext(c, SPOON) > 0.25,
                                                hold_s=0.1, name="sp_down"), lane=SIDE, after="sp_back", overlap_s=0.1),
                    down2(),
                    Step("sp_open", EP.set_key("sp_open"), lane="flag", after="sp_down2"),
                ] + ret_steps()
            else:
                steps += [Step("sp_open", EP.set_key("sp_open"), lane="flag", after="sp_stir"),
                          Step("home", FH.JointHome(SIDE, T=1.6, rest_s=1.0, trunk=True), lane=SIDE, after="sp_stir", when=EP.released("sp"))]
        else:
            steps += [Step("sp_open", EP.set_key("sp_open"), lane="flag",
                           after="sp_desc" if stop == "grasp" else "sp_lift", when=EP.held("sp")),
                      Step("home", FH.JointHome(SIDE, T=1.6, rest_s=1.0, trunk=True), lane=SIDE,
                           after="sp_desc" if stop == "grasp" else "sp_lift", when=EP.released("sp"))]
        return Plan(*steps)


FH.dump_log_hook(Policy)
