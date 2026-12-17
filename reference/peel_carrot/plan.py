"""peel_carrot reference plan (2026-11-30): PressRolls (left index press + rolls between strokes). Builds on earlier plan-time probes.

Chain: one fixed trunk lean for the whole task. LEFT: key pinch on the crown (held like a key), crown lifted, tip on the
board; the carrot is turned by forearm roll between strokes. RIGHT: claw on the peeler handle as it lies (the use grip:
the blade already under the handle, the handle across the carrot), strokes from the crown to the tip on a force loop
(_lib/forcepath). No glue: the blade only slides on the rigid carrot (task adaptation 1).
Stage knob ST: 1 = left hold + lift, 2 = + right pick, 3 = + one stroke, 4 = + all strokes / rolls, 5 = + put-down / homes.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import edgepinch as EP  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import jointtakeoff as JT  # noqa: E402
from _lib import keypinch as KP  # noqa: E402
from _lib import posescore as PS  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import claw as CL  # noqa: E402
from _lib import inhand as IH  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

D = {"ST": 3, "claw": 0, "sqm": 0.08, "lean": [22.0, 5.0], "phig": -10.0, "hl": 0.07, "dz": 0.004, "phil": -10.0, "s0": 0.012, "w": 0.027, "wo": 0.050, "back": 0.035,
     "up": 0.03, "lift": 0.05, "psi": 0.0, "pull": 0.0, "FL": 10.0, "deep": 0.022, "TLr": 2.4, "TLl": 2.4, "TLoff": 0.6, "LIFT": 0, "ga": 0.065, "gdz": 0.002, "gboard": 1, "gb_dx": 0.035, "gb_s": 0.14, "noret": 1, "hseq": 1, "Rret": None, "Rret_m": 0.05, "Rret_T": 0.5, "gu": 1, "eff": 1.0, "gl": 80.0, "Rdel": 0.0, "pdx": 0.0, "pdy": 0.0, "apex": 0.08, "strokes": [[90.0, 0.06, 0.175, 0.012]], "s_up": 0.03, "s_hi": 0.08, "s_dB": 0.025, "s_k": 0.4, "s_F": 3.0, "s_tilt": 12.0, "R_topen": 1.5, "s_ds": 0.02, "s_v": 0.05, "s_tA": 1.0, "s_tD": 0.5, "pre": 0.06, "flip": 1}
# (2026-11-30): left index press + 3 rolls of ~90 deg between 4 strokes (PressRolls), strokes 35 -> 165 mm, handle yaw
# 25 -> 0 deg on the first stroke (near-crown reach), 0 on the rest (dev run: 90.94, coverage 58 %)
D.update({"press": 1, "rolls": [1, 1, 1], "pr_pitch": [45], "pr_yaw": [0, 20], "pr_roll": [0], "pr_T0": 1.4, "pr_gap": 0.02, "s_v": 0.06,
          "pr_F": 5.0, "s_yaw": 25, "s_yaw1": 0, "s_F": 3.0, "pr_dir": 1, "pr_lh": 0.025, "pr_mid": 0.02, "pr_v": 0.025, "pr_lx": 0.0,
          "pr_Tl": 0.5, "pr_dcap": 0.010,
          "strokes": [[90.0, 0.035, 0.165, 0.012]] + [[90.0, 0.035, 0.165, 0.012, None, 0.0, 0.0]] * 3})
# (2026-11-30): force loop restarts at 0 for every stroke (s_bcap 0; the carried blend drove each touch-down up to 24 mm
# into the skin and slipped the peeler in the pinch), blade target 6 mm deep, grip stiffness 1.5 in the strokes (dev run: 96.94, E6)
D.update({"hst": 1.5, "s_bcap": 0.0, "strokes": [[90.0, 0.035, 0.165, 0.006]] + [[90.0, 0.035, 0.165, 0.006, None, 0.0, 0.0]] * 3})
# (2026-11-30): (1) the peeler pick's reach gets one more via over its middle, 3 cm above the via -> pre chord (the
# joint-space segment sagged ~5 cm and swept the open thumb along the table: Thumb3 82 N at 4.9 s); pre / grasp knots unchanged;
# (2) the two return knots between strokes are solved with the upper arm kept 20 mm off the chest (s_uko; the arrival hit
# the chest at 77-99 N) and run at 0.75 x tA (s_ret); (3) strokes end at s 175 mm (was 165), close speed 0.04 (vc);
# (4) the final set-down 6 cm off the stroke line (gb_dx2; at 3.5 cm the descent stopped on the carrot's flank and the
# peeler slid 22 mm to the board when released) (dev run: 97.24, coverage 83 %, arm-chest 56 N 0.02 s)
D.update({"s_ret": 0.75, "vc": 0.04, "rvia": {"mids": [[0.5, 0.03]]}, "s_uko": 0.02, "gb_dx2": 0.06,
          "strokes": [[90.0, 0.035, 0.175, 0.006]] + [[90.0, 0.035, 0.175, 0.006, None, 0.0, 0.0]] * 3})
SP = {**D, **json.loads(os.environ.get("PC", "{}"))}
ST = int(SP["ST"])


def carrot(c):
    o = c.scene.obj("carrot")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def held_axis(ctx, psi_deg, lift, pull=0.0):
    """Carrot held with its tip where it lies, crown swung psi and raised `lift` -> (crown centre, axis, right)."""
    p, R = carrot(ctx)
    L = float(ctx.info["constants"]["objects"]["carrot"]["length"])
    T = p + R[:, 0] * L - np.array([0.0, pull, 0.0])
    zc = p[2] + lift
    el = math.asin((zc - T[2]) / L)
    h = np.array([math.sin(math.radians(psi_deg)), math.cos(math.radians(psi_deg)), 0.0])
    a = math.cos(el) * h - math.sin(el) * np.array([0, 0, 1.0])
    right = np.cross(a, [0, 0, 1.0])
    return T - L * a, a, right / np.linalg.norm(right)


def key_pose(ks, C, a, right, phi_deg, s0, w):
    """Left key pinch on the crown at s0: thumb on the `right` side at phi 0, on top at phi 90."""
    up = np.cross(right, a)
    f = math.radians(phi_deg)
    t = right * math.cos(f) + up * math.sin(f)
    return ks.wrist(C + a * s0, -t, -a, w)       # left hand: the shape's roll axis points PROXIMAL (measured)


def board_box(ctx, groups=("hand", "fingers"), margin=0.002):
    o = ctx.scene.obj("board")
    p = np.asarray(o.pos, float)
    zt = float(ctx.info["constants"]["table"]["z_top"])
    return (np.array([p[0], p[1], zt + 0.0075]), np.array([0.19, 0.125, 0.0075]), groups, margin, "board")


def lean_q(ctx):
    init = ctx.info["init_targets"]
    tr = {n: float(init[ctx.cmd.index[n]]) for n in ctx.info["actuator_names"] if n.split("_")[0] in ("Spine1", "Spine2", "Chest")}
    tr["Spine1_flex"] = math.radians(float(SP["lean"][0]))
    tr["Spine2_flex"] = math.radians(float(SP["lean"][1]))
    return tr


def no_hand(ctx, side, q):
    hm = ctx.hands[side]
    return {n: v for n, v in q.items() if n not in hm.lo}


def solve_chain(ctx, side, poses, hqs, ko, TR, tag, seed=None):
    """Warm-started IK on the fixed lean; prints the worst error and the largest knot step. -> [q incl. hand + TR]."""
    out, errs, q = [], [], seed
    for i, (P, hq) in enumerate(zip(poses, hqs)):
        so = FH.solve(ctx, side, P, hq, ko, seed={**(q or {}), **TR}, iters=150, trunk=False, restarts=q is None)
        errs.append(PS.score(ctx, side, so).get("err_mm", 0.0))
        q = {**FH.arm_q(so, side, hq), **TR}
        out.append(q)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    jump = max([abs(out[i][n] - out[i - 1][n]) for i in range(1, len(out)) for n in out[i] if n in out[i - 1]] or [0.0])
    print("KNOT", tag, "n", len(out), "err mm", [round(e, 1) for e in errs], "max step deg", round(math.degrees(jump), 1), flush=True)
    return out


# ---- LEFT: key pinch on the crown, lift ----------------------------------------------------------------------------
def lkey(ctx):
    bb = ctx.blackboard
    if "lkey" not in bb:
        bb["lkey"] = {"ks": KP.KeyShape.of(ctx, "L", oblique_deg=0.0), "TR": lean_q(ctx),
                      "ko": FH.keep_outs(ctx, "L", boxes=[board_box(ctx)])}
    return bb["lkey"]


def grasp_pose(ctx, ks, w):
    """Key pinch on the RESTING crown with the hand pitched as when the crown is lifted `hl` (plan-time probe)."""
    pg = float(SP.get("pullg", 0.0))       # plan-time what-if: the carrot laid pg m nearer (scene-change probe)
    C0, a0, rt = held_axis(ctx, 0.0, 0.0, pg)
    _, ah, _ = held_axis(ctx, 0.0, float(SP["hl"]), pg)
    uh = np.cross(rt, ah)
    f = math.radians(float(SP["phig"]))
    t = rt * math.cos(f) + uh * math.sin(f)
    return ks.wrist(C0 + a0 * float(SP["s0"]) + np.array([0, 0, float(SP.get("dz", 0.0))]), -t, -ah, w), ah


def l_reach(ctx):
    g = lkey(ctx)
    ks, TR, ko = g["ks"], g["TR"], g["ko"]
    w, wo = float(SP["w"]), float(SP["wo"])
    Pg, ah = grasp_pose(ctx, ks, w)
    so = FH.solve(ctx, "L", Pg, ks.q(w), ko, seed=TR, restarts=True)
    e0 = PS.score(ctx, "L", so).get("err_mm", 0.0)
    qg = {**FH.arm_q(so, "L", ks.q(w)), **TR}
    b, up = float(SP["back"]), float(SP["up"])
    if SP.get("vert", 1):
        sx = float(SP.get("side", 0.015))     # come in from the index's (left) side: the anvil slides down the carrot's flank
        vias = [Pose(Pg.p + np.array([-sx, 0, 0.008]), Pg.R), Pose(Pg.p + np.array([-sx, 0, up]) - ah * b, Pg.R)]
    else:
        vias = [Pose(Pg.p - ah * b, Pg.R), Pose(Pg.p - ah * b + np.array([0, 0, up]), Pg.R)]
    vias.append(Pose(np.array([Pg.p[0] - 0.03, -0.05, Pg.p[2] + 0.15]), Pg.R))     # in front of the table edge first
    qv = solve_chain(ctx, "L", vias, [ks.q(wo)] * 3, ko, TR, "L_vias", seed=qg)
    print("KNOT L_grasp err mm", round(e0, 1), flush=True)
    g["q_grasp"] = qg
    return [qv[2], qv[1], qv[0], {**qg, **ks.q(wo)}]


def l_lift(ctx):
    g = lkey(ctx)
    ks, TR, ko = g["ks"], g["TR"], g["ko"]
    w = float(SP["w"])
    poses = []
    for u in (0.25, 0.5, 0.75, 1.0):
        C, a, rt = held_axis(ctx, float(SP["psi"]) * u, float(SP["lift"]) * u, float(SP["pull"]) * u)
        phi = float(SP["phig"]) + (float(SP["phil"]) - float(SP["phig"])) * u
        poses.append(key_pose(ks, C, a, rt, phi, float(SP["s0"]), w))
    qs = solve_chain(ctx, "L", poses, [ks.q(w)] * len(poses), ko, TR, "L_lift", seed=g.get("q_grasp"))
    return [no_hand(ctx, "L", q) for q in qs]


class _KS:
    """KeyHold wants a shape at build time; the KeyShape is made at the reach (peel_banana's pattern)."""
    fingers = 1
    W_SQUEEZE = KP.KeyShape.W_SQUEEZE
    ctx = None

    def q(self, w):
        return _KS.ctx.blackboard["lkey"]["ks"].q(w)


def l_roll(k):
    def f(ctx):
        g = lkey(ctx)
        k_ = ctx.kin
        k_.sync(ctx.obs["mj_qpos"]); k_.mj.mj_kinematics(k_.m, k_.d)
        P = k_.wrist("L")
        p, R = carrot(ctx)
        deg = float(SP["rolls"][k - 1])
        degs = [deg * u for u in (0.25, 0.5, 0.75, 1.0)]
        seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.info["actuator_names"] if n.startswith("L_") and n not in ctx.hands["L"].lo}
        ax, pv = R[:, 0], p
        if SP.get("roll_ground", 1):
            # roll ON the board: turn about the lowest generatrix (the carrot rolls without sliding, the hand follows it)
            ax = np.array([R[0, 0], R[1, 0], 0.0]); ax /= np.linalg.norm(ax)
            pv = p - np.array([0.0, 0.0, float(ctx.info["constants"]["objects"]["carrot"]["r_crown"])])
        kn, rows = KP.roll_knots(ctx, "L", Pose(np.asarray(P.p, float), np.asarray(P.R, float)), pv, ax, degs, g["ks"].q(float(SP["w"]) - float(SP["deep"])), g["ko"], seed=seed)
        print("KNOT L_roll", k, rows, flush=True)
        ctx.mark(skill="l_roll", k=k, rows=rows)
        return kn
    return f



# ---- LEFT index press + roll. After the key pinch (E4) the left index tip holds the crown down on the board;
# between strokes it lifts, is put on the carrot's top again and slides sideways: the carrot rolls under it (the sim has
# no rolling resistance, so the finger stays on it through each stroke as the brake). Per-tick Jacobian drive at the
# COMMANDED posture (press_turn.JointPress's mechanism), depth on a force loop, joint-space min-jerk moves between presses.
from hoigenbench.skills import button as B  # noqa: E402
from hoigenbench.skills.kin import ARM as _ARM, rotvec as _rotvec  # noqa: E402
from hoigenbench.skills.reach import commanded as _commanded, write as _write, blend as _blend  # noqa: E402


def press_q():
    q = B.point_q("L")
    q.update({"L_index_mcp_flex": float(SP.get("pr_mcp", 0.35)), "L_index_curl": float(SP.get("pr_curl", 0.35))})
    return q


def _mj(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (10 - 15 * u + 6 * u * u)


def press_pose(ctx, hq, sp, gap, seed=None, x_off=0.0):
    """Arm targets with the L index tip `gap` above the carrot's top at sp m from the crown (measured carrot), the finger
    pointing down at pitch / yaw (SP pr_pitch, pr_yaw candidates); the best IK of the candidates."""
    top, _, _ = carrot_surface(ctx, sp, 90.0)
    tgt = top + np.array([x_off, 0.0, gap])
    fr = B.finger_frame(ctx, "L", hq)
    tip_loc, f_loc, n_loc = fr
    A = np.stack([f_loc, n_loc, np.cross(f_loc, n_loc)], 1)
    ko = FH.keep_outs(ctx, "L", boxes=[board_box(ctx)])
    best = None
    rows = []
    for pitch in SP.get("pr_pitch", [45.0]):
        for yaw in SP.get("pr_yaw", [20.0]):
            for roll in SP.get("pr_roll", [0.0]):
                b, y = math.radians(pitch), math.radians(yaw)
                fw = np.array([math.sin(y) * math.cos(b), math.cos(y) * math.cos(b), -math.sin(b)])
                n0 = np.array([0.0, 0.0, -1.0]) - fw * float(-fw[2])
                n0 /= np.linalg.norm(n0)
                K = np.array([[0, -fw[2], fw[1]], [fw[2], 0, -fw[0]], [-fw[1], fw[0], 0]])
                rr = math.radians(roll)
                nw = (np.eye(3) + math.sin(rr) * K + (1 - math.cos(rr)) * K @ K) @ n0
                Bm = np.stack([fw, nw, np.cross(fw, nw)], 1)
                U, _, Vt = np.linalg.svd(Bm @ A.T)
                R = U @ Vt
                W = Pose(tgt - R @ tip_loc, R)
                so = FH.solve(ctx, "L", W, hq, ko, seed=seed, iters=200, trunk=False, restarts=True)
                sc_ = PS.score(ctx, "L", so)
                k_ = ctx.kin
                k_.mj.mj_kinematics(k_.m, k_.d)
                e = 1e3 * float(np.linalg.norm(np.asarray(k_.site(B.tip_site("L")), float) - tgt))
                Rw = np.asarray(k_.wrist("L").R, float)
                ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R.T @ Rw) - 1) / 2))))
                rows.append((pitch, yaw, roll, round(e, 1), round(ang), round(float(sc_.get("fa_mm", 0.0)), 0)))
                if best is None or e < best[0] - 0.5:
                    best = (e, so, R)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    print("PRESS pose rows", rows, flush=True)
    names = [f"L_{j}" for j in _ARM]
    q = {n: float(best[1].targets[n]) for n in names if n in best[1].targets}
    return q, best[2], best[0]


class PressRolls(Skill):
    """k = 0: the first press (index tip on the crown's top, held until roll1); k = 1..n: lift, re-place on the new
    top, press, slide `pr_d` m towards -x (the carrot rolls under the tip), hold (flag rolled{k}); flag lrel: lift, DONE."""
    name = "pc_press"

    def __init__(self, n):
        self.n = int(n)
        self.claims = ("L_arm", "L_hand")
        self.timeout_s = 400.0

    def start(self, ctx):
        self.names = [f"L_{j}" for j in _ARM[2:]]
        self.hq = press_q()
        self.k = 0
        self.peak = 0.0
        self._move(ctx, float(SP.get("pr_T0", 1.0)))

    def _move(self, ctx, T):
        """Joint path (Catmull-Rom on a min-jerk clock) through vias: k = 0 (from the opened key pinch) away from the
        carrot's flank and up, then over the new top; k >= 1 (after the lift) a raised midpoint; ends `pr_gap` above the
        carrot's top at pr_s with the pointing hand."""
        sp, gap = float(SP.get("pr_s", 0.012)), float(SP.get("pr_gap", 0.012))
        hn = list(self.hq)
        an = [n_ for n_ in (f"L_{j}" for j in _ARM) if n_ in ctx.cmd.index]
        seed = _commanded(ctx, an)
        q0 = _commanded(ctx, an + hn)
        k_ = ctx.kin
        k_.sync(ctx.obs["mj_qpos"]); k_.set_commanded(ctx.cmd.targets); k_.mj.mj_kinematics(k_.m, k_.d)
        W0 = k_.wrist("L"); W0p, W0R = np.asarray(W0.p, float).copy(), np.asarray(W0.R, float).copy()
        k_.sync(ctx.obs["mj_qpos"])
        qf, R, e = press_pose(ctx, self.hq, sp, gap, seed=seed, x_off=float(SP.get("pr_x", 0.0)))
        ko = FH.keep_outs(ctx, "L", boxes=[board_box(ctx)])
        hcur = {n_: q0[n_] for n_ in hn}
        if self.k == 0:
            vias = [(np.array(SP.get("pr_v1", [-0.012, 0.0, 0.008])), hcur), (np.array(SP.get("pr_v2", [-0.015, 0.0, 0.035])), None)]
        else:
            k_.sync(ctx.obs["mj_qpos"]); k_.set_commanded(ctx.cmd.targets); k_.set_commanded(qf); k_.mj.mj_kinematics(k_.m, k_.d)
            Wf = np.asarray(k_.wrist("L").p, float).copy()
            k_.sync(ctx.obs["mj_qpos"])
            vias = [((Wf - W0p) * 0.5 + np.array([0.0, 0.0, float(SP.get("pr_mid", 0.012))]), None)]
        Q = [q0]
        errs = []
        sd = dict(seed)
        for dp, hq_ in vias:
            hq_v = hq_ if hq_ is not None else self.hq
            so = FH.solve(ctx, "L", Pose(W0p + dp, W0R), hq_v, ko, seed=sd, iters=150, trunk=False, restarts=False)
            errs.append(round(float(PS.score(ctx, "L", so).get("err_mm", 99.0)), 1))
            sd = {**sd, **{n_: float(so.targets[n_]) for n_ in an if n_ in so.targets}}
            Q.append({**sd, **hq_v})
        ctx.kin.sync(ctx.obs["mj_qpos"])
        Q.append({**sd, **qf, **self.hq})
        self.mnames = an + hn
        self.P = np.array([[q[n_] for n_ in self.mnames] for q in Q])
        dj = np.array([np.linalg.norm(self.P[i + 1][:len(an)] - self.P[i][:len(an)]) + 1e-3 for i in range(len(Q) - 1)])
        self.Tk = np.concatenate([[0.0], np.cumsum(dj) / dj.sum()])
        self.q_to = Q[-1]
        k_.sync(ctx.obs["mj_qpos"]); k_.set_commanded(ctx.cmd.targets); k_.set_commanded(self.q_to); k_.mj.mj_kinematics(k_.m, k_.d)
        tf = np.asarray(k_.site(B.tip_site("L")), float).copy()
        k_.sync(ctx.obs["mj_qpos"])
        top, _, _ = carrot_surface(ctx, sp, 90.0)
        print("PRESS movefk k", self.k, "final tip - top mm", np.round((tf - top) * 1e3, 1).tolist(), "top", np.round(top * 1e3, 1).tolist(), flush=True)
        self.phase, self.t0, self.T = "move", ctx.t, T
        ctx.mark(skill=self.name, event="move", k=self.k, err_mm=round(e, 1), via_err=errs)
        print("PRESS move k", self.k, "err mm", round(e, 1), "vias", errs, flush=True)

    def _dbg(self, ctx, tag):
        k_ = ctx.kin
        k_.sync(ctx.obs["mj_qpos"]); k_.mj.mj_kinematics(k_.m, k_.d)
        tm = np.asarray(k_.site(B.tip_site("L")), float).copy()
        wm = np.asarray(k_.wrist("L").p, float).copy()
        tc, _ = self._fk_cmd(ctx)
        wc = np.asarray(ctx.kin.wrist("L").p, float).copy()
        k_.sync(ctx.obs["mj_qpos"])
        top, _, _ = carrot_surface(ctx, float(SP.get("pr_s", 0.012)), 90.0)
        print("PRESS dbg", tag, round(ctx.t, 2), "tip meas-top mm", np.round((tm - top) * 1e3, 1).tolist(), "tip cmd-top", np.round((tc - top) * 1e3, 1).tolist(),
              "wrist meas-cmd", np.round((wm - wc) * 1e3, 1).tolist(), flush=True)

    def _fk_cmd(self, ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.set_commanded({**getattr(self, "qcl", {}), **self.qc, **self.hq})
        k.mj.mj_kinematics(k.m, k.d)
        return np.asarray(k.site(B.tip_site("L")), float).copy(), k.wrist("L").R.copy()

    def _drive(self, ctx):
        goal = self.tip0 + self.lat - np.array([0.0, 0.0, self.dep])
        for _ in range(2):
            tip, R = self._fk_cmd(ctx)
            dp = goal - tip
            if float(np.linalg.norm(dp)) < 2e-4:
                break
            dq = ctx.kin.jacobian_step("L", dp, _rotvec(self.R0 @ R.T), joints=self.names)
            for n_, v in dq.items():
                self.qc[n_] += float(np.clip(v, -0.02, 0.02))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        _write(ctx, {**getattr(self, "qcl", {}), **self.qc, **self.hq})

    def _servo(self, ctx, F):
        Fs = float(SP.get("pr_F", 3.0))
        v = float(np.clip(float(SP.get("pr_kF", 0.01)) * (Fs - F), -0.03, 0.03))
        self.dep += v * ctx.dt
        if self.touch is not None and self.phase in ("slide", "hold") and SP.get("pr_dcap") is not None:
            # never chase the carrot down its flank: a tip pressed beside it hooked the flank on the lift
            self.dep = min(self.dep, self.touch + float(SP["pr_dcap"]))

    def step(self, ctx):
        ctx.cmd.stiff("L_hand", 1.3)
        ctx.cmd.stiff("L_arm", float(SP.get("pr_stiff", 1.0)))
        F = B.part_force(ctx, "L", ("carrot",))
        self.peak = max(self.peak, F)
        t = ctx.t - self.t0
        bb = ctx.blackboard
        if self.phase == "move":
            u = _mj(t / self.T)
            y = _cr(self.P, self.Tk, u)
            _write(ctx, dict(zip(self.mnames, [float(v) for v in y])))
            if u >= 1.0:
                self.qc = {n_: self.q_to[n_] for n_ in self.names}
                self.qcl = {n_: self.q_to[n_] for n_ in self.mnames if n_ not in self.names and n_ not in self.hq}
                self.tip0, self.R0 = self._fk_cmd(ctx)
                ctx.kin.sync(ctx.obs["mj_qpos"])
                self.lat, self.dep, self.touch = np.zeros(3), 0.0, None
                self.phase, self.t0 = "seek", ctx.t
                self._dbg(ctx, "seek0")
            return Status.RUNNING
        if self.phase == "seek":
            if self.touch is None:
                self.dep += float(SP.get("pr_vs", 0.03)) * ctx.dt
                if SP.get("pr_ax", 1):
                    # keep the MEASURED tip over the target point until the touch (JointPress's axis term)
                    k_ = ctx.kin
                    k_.sync(ctx.obs["mj_qpos"]); k_.mj.mj_kinematics(k_.m, k_.d)
                    tm = np.asarray(k_.site(B.tip_site("L")), float).copy()
                    k_.sync(ctx.obs["mj_qpos"])
                    top, _, _ = carrot_surface(ctx, float(SP.get("pr_s", 0.012)), 90.0)
                    e = top - tm
                    e[2] = 0.0
                    d = 3.0 * ctx.dt * e
                    nd = float(np.linalg.norm(d))
                    if nd > 0.03 * ctx.dt:
                        d *= 0.03 * ctx.dt / nd
                    self.lat = self.lat + d
                if int(ctx.t * 60) % 12 == 0:
                    self._dbg(ctx, "seek")
                if F > 0.3:
                    self._dbg(ctx, "touch")
                    self.touch = self.dep
                    ctx.mark(skill=self.name, event="touch", k=self.k, dep_mm=round(self.dep * 1e3, 1))
                elif self.dep > 0.04:
                    ctx.mark(skill=self.name, event="no_touch", k=self.k)
                    self.touch = self.dep
            else:
                self._servo(ctx, F)
                if abs(F - float(SP.get("pr_F", 3.0))) < 1.0 or t > 1.0:
                    self.ok_t = getattr(self, "ok_t", 0.0) + ctx.dt
                if getattr(self, "ok_t", 0.0) > 0.12:
                    self.ok_t = 0.0
                    if self.k == 0 or getattr(self, "repress", False):
                        self.phase, self.t0 = "hold", ctx.t
                        bb[f"rolled{self.k}"] = True
                        self.repress = False
                        self._dbg(ctx, "pressed")
                        ctx.mark(skill=self.name, event="pressed", k=self.k, F=round(F, 2))
                    else:
                        self.phase, self.t0 = "slide", ctx.t
                        self.lat_seek = self.lat.copy()
                        ctx.mark(skill=self.name, event="slide", k=self.k, F=round(F, 2))
            self._drive(ctx)
            return Status.RUNNING
        if self.phase == "slide":
            # roll-gated slide: the tip slides towards -x (eased in) until the MEASURED carrot has turned pr_th deg since
            # the slide began (a person watches the carrot turn), or pr_d m
            if t <= ctx.dt * 1.5:
                self.R_sl = carrot(ctx)[1]
                self.x_sl = 0.0
            _, Rc = carrot(ctx)
            Rr = self.R_sl.T @ Rc
            rl = abs(math.degrees(math.atan2(Rr[2, 1], Rr[1, 1])))
            vmax = float(SP.get("pr_v", 0.04))
            v = vmax * min(1.0, t / 0.25)
            if rl < float(SP.get("pr_th", 85.0)) - float(SP.get("pr_lead", 10.0)) and self.x_sl < float(SP.get("pr_d", 0.05)):
                self.x_sl += v * ctx.dt
            else:
                self.slide_end = getattr(self, "slide_end", None) or ctx.t
            self.lat = np.array([float(SP.get("pr_dir", -1.0)) * self.x_sl, 0.0, 0.0]) + getattr(self, "lat_seek", np.zeros(3))
            self._servo(ctx, F)
            self._drive(ctx)
            u = 1.0 if (getattr(self, "slide_end", None) and ctx.t - self.slide_end > 0.15) else 0.0
            if u >= 1.0:
                self.slide_end = None
                ctx.mark(skill=self.name, event="slid", k=self.k, x_mm=round(self.x_sl * 1e3, 1), roll=round(rl, 1))
                print("PRESS slid k", self.k, "x mm", round(self.x_sl * 1e3, 1), "roll", round(rl, 1), flush=True)
                self._dbg(ctx, "slid")
                if SP.get("pr_rep", 1):
                    # the tip ends on the carrot's leading flank: unload slowly (a fast lift launched the squeezed carrot back
                    # 72 mm), lift off and press again on the new top before the stroke
                    self.repress = True
                    self.phase, self.t0 = "unload", ctx.t
                    return Status.RUNNING
                bb[f"rolled{self.k}"] = True
                ctx.mark(skill=self.name, event="rolled", k=self.k, F=round(F, 2), peak=round(self.peak, 1))
                self.phase, self.t0 = "hold", ctx.t
            return Status.RUNNING
        if self.phase == "hold":
            self._servo(ctx, F)
            self._drive(ctx)
            if bb.get("lrel"):
                if SP.get("pr_endu", 1) and not getattr(self, "end_unl", False):
                    self.end_unl = True
                    self.repress = False
                    self.phase, self.t0 = "unload", ctx.t
                else:
                    self.phase, self.t0, self.dep0 = "lift_end", ctx.t, self.dep
            elif self.k < self.n and bb.get(f"roll{self.k + 1}"):
                self.k += 1
                if SP.get("pr_nolift", 1):
                    # the tip is still on the top (re-pressed before the stroke): roll straight on; lifting off the top let the
                    # free-rolling carrot spring back 63-73 deg
                    self.phase, self.t0 = "slide", ctx.t
                    self.lat_seek = self.lat.copy()
                    ctx.mark(skill=self.name, event="slide", k=self.k, F=round(F, 2))
                else:
                    self.phase, self.t0, self.dep0 = "lift", ctx.t, self.dep
            return Status.RUNNING
        if self.phase == "unload":
            # leave the leading flank sideways (along its normal): lifting straight up dragged the flank up and rolled the
            # carrot back 190 deg
            if t <= ctx.dt * 1.5:
                self.lat_u0, self.dep_u0 = self.lat.copy(), self.dep
            Tu = float(SP.get("pr_Tu", 0.4))
            u = _mj(t / Tu)
            self.lat = self.lat_u0 + np.array([float(SP.get("pr_dir", -1.0)) * float(SP.get("pr_ux", 0.010)) * u, 0.0, 0.0])
            self.dep = self.dep_u0 - float(SP.get("pr_uz", 0.003)) * u
            self._drive(ctx)
            if u >= 1.0:
                self._dbg(ctx, "unloaded")
                self.phase, self.t0, self.dep0 = ("lift_end" if getattr(self, "end_unl", False) else "lift"), ctx.t, self.dep
            return Status.RUNNING
        if self.phase in ("lift", "lift_end"):
            Tl = float(SP.get("pr_Tl", 0.35 if self.phase == "lift" else 0.6))
            h = float(SP.get("pr_lh", 0.015) if self.phase == "lift" else 0.03)
            u = _mj(t / Tl)
            top = (self.touch if self.touch is not None else self.dep0)
            self.dep = self.dep0 + ((top - h) - self.dep0) * u
            if self.phase == "lift":
                if t <= ctx.dt * 1.5:
                    self.lat0 = self.lat.copy()
                self.lat = self.lat0 + np.array([float(SP.get("pr_dir", -1.0)) * float(SP.get("pr_lx", 0.006)) * u, 0.0, 0.0])
            self._drive(ctx)
            if u >= 1.0:
                if self.phase == "lift_end":
                    ctx.mark(skill=self.name, event="released", peak=round(self.peak, 1))
                    return Status.DONE
                self._move(ctx, float(SP.get("pr_Tm", 0.6)))
            return Status.RUNNING
        return Status.RUNNING


def left_steps():
    if SP.get("press"):
        return [
            Step("L_off", JT.JointTakeoff("L", T=float(SP["TLoff"]), abd=0.3, nom={"elbow_flex": 0.35}), lane="L"),
            Step("L_reach", FH.JointPath("L", l_reach, T=float(SP["TLr"]), name="L_reach", hold_s=0.1), lane="L", after="L_off"),
            Step("L_key", KP.KeyHold("L", _KS(), "carrot", "lk", t=float(SP["w"]), w_open=float(SP["wo"]), F_goal=float(SP["FL"]),
                                     deep=float(SP["deep"]), timeout_s=200.0, T_open=float(SP.get("Topen", 1.2))), lane="LH", after="L_reach"),
            Step("L_kwait", Wait(float(SP.get("kh", 2.0))), lane="F2", after="L_reach"),
            Step("L_open0", Flag("lk_open"), lane="F2", after="L_kwait"),
            Step("L_press", PressRolls(len(SP["strokes"]) - 1), lane="L", after="L_key"),
        ]
    return [
        Step("L_off", JT.JointTakeoff("L", T=float(SP["TLoff"]), abd=0.3, nom={"elbow_flex": 0.35}), lane="L"),
        Step("L_reach", FH.JointPath("L", l_reach, T=float(SP["TLr"]), name="L_reach", hold_s=0.1), lane="L", after="L_off"),
        Step("L_key", KP.KeyHold("L", _KS(), "carrot", "lk", t=float(SP["w"]), w_open=float(SP["wo"]), F_goal=float(SP["FL"]),
                                 deep=float(SP["deep"]), timeout_s=200.0, T_open=float(SP.get("Topen", 1.2))), lane="LH", after="L_reach"),
    ] + sum([[Step(f"L_roll{k}", FH.JointPath("L", l_roll(k), T=float(SP.get("TLroll", 1.5)), claims=("L_arm",), hold_s=0.2, name=f"L_roll{k}"), lane="L",
                    after=("L_reach" if k == 1 else f"L_rolled{k - 1}"), when=(lambda kk: (lambda c: bool(c.blackboard.get(f"roll{kk}"))))(k)),
               Step(f"L_rolled{k}", Flag(f"rolled{k}"), lane="L", after=f"L_roll{k}")] for k in range(1, len(SP.get("rolls", [])) + 1) if SP["rolls"][k - 1]], []) + ([Step("L_lift", FH.JointPath("L", l_lift, T=float(SP["TLl"]), claims=("L_arm",), hold_s=0.3, name="L_lift"), lane="L",
             after="L_reach", when=EP.held("lk"))] if SP["LIFT"] else [])


class Flag(Skill):
    """Sets a blackboard flag (the left hand's key pinch opens on it)."""
    name = "pc_flag"
    claims = ()

    def __init__(self, key):
        self.key = key
        self.timeout_s = 1.0

    def start(self, ctx):
        ctx.blackboard[self.key] = True
        ctx.mark(skill="pc_flag", event=self.key)

    def step(self, ctx):
        return Status.DONE


class Wait(Skill):
    """Stays seated and still for T s at the end (the episode ends when the plan does; the set-down peeler rocks a while)."""
    name = "pc_wait"
    claims = ()

    def __init__(self, T):
        self.T = float(T)
        self.timeout_s = self.T + 1.0
        self.t0 = None

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


# ---- RIGHT: three-jaw pinch on the peeler handle (thumb on the near flank, index + middle on the far flank) ----------
def peeler(c):
    o = c.scene.obj("peeler")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def g_handle(c):
    p, R = peeler(c)
    ctr = p + R @ np.array([float(SP["ga"]), 0.0, float(SP.get("gdz", 0.0))])
    b = math.radians(float(SP.get("ub", 0.0)))
    u = np.array([0.0, math.cos(b), -math.sin(b)]) * (1 if SP["gu"] else -1)
    return PP.handle_pinch(c, "R", ctr, u, R[:, 0], 0.022, fingers=int(SP.get("nf", 2)), row_deg=float(SP.get("row", 0.0)), toward=np.array(SP.get("tow", [0.0, 0.3, -1.0])))


def probe_c(ctx):
    g = g_claw(ctx)
    sh = CL.ClawShape.of(ctx, "R", g["axes"], dz=g["dz"], palm_gap=float(SP.get("pg", 0.003)), **{"h_c": 0.011, "psi_lim": (15.0, 35.0), "palm_max": 0.008, **SP.get("skw", {})})
    ko = FH.keep_outs(ctx, "R", table=False)
    for tw in SP.get("tws", [{}]):
        for lean in SP.get("leans", ([22, 5], [30, 5])):
            SP["lean"] = lean
            TR = lean_q(ctx)
            for k, v in tw.items():
                TR[k] = math.radians(v)
            out = []
            for hc in SP.get("hcs", (0.03, 0.05)):
                SP["hc"] = hc
                g = g_claw(ctx)
                P = PP._wrist_pose(sh, sh.w_grasp, g["c"], g["u"], g["a"])
                so = FH.solve(ctx, "R", P, sh.q(sh.w_grasp), ko, seed=TR, restarts=True, trunk=bool(SP.get("ptr", 0)))
                tq = {n: round(math.degrees(v)) for n, v in ctx.kin.get([n for n in ctx.kin.actuator_names if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]).items()} if SP.get("ptr") else {}
                r = PS.score(ctx, "R", so)
                out.append(f"hc{hc}:{r["err_mm"]:.0f} {tq}")
            print("ST tw", tw, "lean", lean, " ".join(out), "wrist", P.p.round(3), flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


def probe_r(ctx):
    print("ST trunk acts", [n for n in ctx.info["actuator_names"] if n.split("_")[0] in ("Spine1", "Spine2", "Chest")], flush=True)
    shape = PP.PinchShape.of(ctx, "R")
    ko = FH.keep_outs(ctx, "R", table=bool(SP.get("ptab", 1)), finger_table_m=SP.get("ftm"))
    for lean in SP.get("leans", ([22, 5], [30, 5], [22, 15])):
        SP["lean"] = lean
        TR = lean_q(ctx)
        for k, v in SP.get("tw", {}).items():
            TR[k] = math.radians(v)
        out = []
        for gu in (1, 0):
            for ub in SP.get("ubs", (0, 30)):
                for row in SP.get("rows", (-30, 0, 30)):
                    SP["gu"], SP["ub"], SP["row"] = gu, ub, row
                    g = g_handle(ctx)
                    P = PP._wrist_pose(shape, 0.022, g["c"], g["u"], g["a"])
                    so = FH.solve(ctx, "R", P, shape.q(0.022), ko, seed=TR, restarts=True)
                    r = PS.score(ctx, "R", so)
                    out.append(f"g{gu}/b{ub}/r{row}:{r['err_mm']:.0f}")
        print("ST lean", lean, " ".join(out), flush=True)
        k = ctx.kin
        k.set_commanded(TR)
        so = FH.solve(ctx, "R", P, shape.q(0.022), ko, seed=TR, restarts=False, iters=1)
        sh = np.asarray(k.body_pose("RightArm").p, float)
        el = np.asarray(k.body_pose("RightForeArm").p, float); wr = np.asarray(k.body_pose("RightHand").p, float)
        print("ST shoulder", sh.round(3), "upper", round(float(np.linalg.norm(el - sh)), 3), "fore", round(float(np.linalg.norm(wr - el)), 3),
              "target wrist", P.p.round(3), "dist", round(float(np.linalg.norm(P.p - sh)), 3), "pinch c", g["c"].round(3), "a", np.round(g["a"], 2), flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


def g_claw(c):
    """Handle claw on the peeler's round handle as it lies: thumb down the near flank, fingers down the far flank, palm on top."""
    p, R = peeler(c)
    ctr = p + R @ np.array([float(SP.get("hc", 0.04)), 0.0, 0.0])
    ax = R[:, 0]
    u = np.cross(ax, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    if u[1] < 0:
        u = -u
    at = math.radians(float(SP.get("atil", 0.0)))
    return {"c": ctr, "u": u, "a": math.cos(at) * np.array([0.0, 0.0, -1.0]) + math.sin(at) * u, "w": 0.022, "axes": (0.011, float(SP.get("rv", 0.07)), 0.011),
            "dz": float(SP.get("cdz", -0.004))}


# ---- RIGHT: peel strokes inside the pinch pick-and-place (after the carry, before the set-down) ---------------------
BLADE_LOC = np.array([0.135, 0.0, -0.003])     # blade centre in the peeler frame (a5_kitchen: x0 + 0.004 + bl / 2, BLADE_DROP)


def carrot_surface(ctx, s, phi_deg):
    """(point on the carrot's skin at s m from the crown, azimuth phi (90 = top, 0 = the +x flank), outward normal, axis)."""
    p, R = carrot(ctx)
    c = ctx.info["constants"]["objects"]["carrot"]
    L, r0, r1 = float(c["length"]), float(c["r_crown"]), float(c["r_tip"])
    a = R[:, 0]
    rt = np.cross(a, [0.0, 0.0, 1.0]); rt /= np.linalg.norm(rt)
    up = np.cross(rt, a)
    f = math.radians(phi_deg)
    n = math.cos(f) * rt + math.sin(f) * up
    return p + a * s + n * (r0 + (r1 - r0) * s / L), n, a


def peeler_at(ctx, s, phi_deg, depth, tilt=None, yaws=None):
    """Peeler frame pose with the blade centre pressed `depth` into the skin at (s, phi), handle across the carrot."""
    q, n, a = carrot_surface(ctx, s, phi_deg)
    x = np.cross(n, a); x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(n, x), n], 1)
    y0, y1 = float(SP.get("s_yaw", 0.0)), float(SP.get("s_yaw1", SP.get("s_yaw", 0.0)))
    if yaws is not None:
        y0, y1 = float(yaws[0]), float(yaws[1])
    yw = math.radians(float(np.interp(s, [0.035, 0.175], [y0, y1])))   # handle turned about the skin normal (+ = handle forward), eased along s
    if yw:
        Kn = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
        R = (np.eye(3) + math.sin(yw) * Kn + (1 - math.cos(yw)) * Kn @ Kn) @ R
    tl0 = float(SP.get("s_tilt", 0.0))
    tl0 = float(np.interp(s, [0.035, 0.175], [tl0, float(SP.get("s_tilt1", tl0))]))   # less tilt near the thin tip (the frame's far end met the board)
    th = -math.radians(tl0 if tilt is None else float(tilt))      # blade end down, handle (hand) end up: clears the board
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = (np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K) @ R
    bc = q + n * (0.0005 - depth)
    return bc - R @ BLADE_LOC, R


def _cr(P, T, t):
    """Catmull-Rom through joint vectors P at times T (zero velocity at both ends)."""
    i = int(np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2))
    h = T[i + 1] - T[i]
    u = float(np.clip((t - T[i]) / h, 0.0, 1.0))
    m = []
    for j in (i, i + 1):
        if j == 0 or j == len(T) - 1:
            m.append(np.zeros_like(P[0]))
        else:
            m.append((P[j + 1] - P[j - 1]) / (T[j + 1] - T[j - 1]))
    h00, h10, h01, h11 = 2*u**3 - 3*u**2 + 1, u**3 - 2*u**2 + u, -2*u**3 + 3*u**2, u**3 - u**2
    return h00 * P[i] + h10 * h * m[0] + h01 * P[i + 1] + h11 * h * m[1]


class StrokePP(PP.PinchPickPlace):
    """PinchPickPlace with peel strokes between the carry and the set-down: the in-hand pose is MEASURED at the carry's
    end (_lib/inhand), each stroke = above the start, blade on the skin just beyond the left hand, a smooth push to the
    tip end, lift; then back to the planned hover and the library's guarded set-down."""

    def __init__(self, *a, strokes=(), **kw):
        super().__init__(*a, **kw)
        self.strokes = list(strokes)
        self._sk = None

    def _targets(self, ctx, k):
        """Peeler-frame targets of segment k: 0 = up and over to above stroke 1's start; k = stroke k, then above the next
        start (or up, for the last)."""
        up, ds, v, hi = float(SP["s_up"]), float(SP["s_ds"]), float(SP["s_v"]), float(SP["s_hi"])
        tA, tD = float(SP["s_tA"]), float(SP["s_tD"])
        Z = np.array([0.0, 0.0, 1.0])
        def yws(j):
            return self.strokes[j][5:7] if len(self.strokes[j]) > 6 else None

        def above(j, h):
            phi, s0, s1, dep = self.strokes[j][:4]
            tl = self.strokes[j][4] if len(self.strokes[j]) > 4 else None
            po, Ro = peeler_at(ctx, s0, phi, 0.0, tl, yws(j))
            _, nrm, _ = carrot_surface(ctx, s0, phi)
            return po + nrm * h, Ro
        if k == 0:
            X = IH.measure(ctx, "R", "peeler")
            p1, R1 = above(0, hi)
            p2, R2 = above(0, up)
            return [(X[2] + Z * hi, X[3], tA, None), (p1, R1, tA, None), (p2, R2, tD, None)]
        phi, s0, s1, dep = self.strokes[k - 1][:4]
        tl = self.strokes[k - 1][4] if len(self.strokes[k - 1]) > 4 else None
        yk = yws(k - 1)
        tg = []
        dB = float(SP["s_dB"])
        po, Ro = peeler_at(ctx, s0, phi, dep, tl, yk)
        _, nrm, _ = carrot_surface(ctx, s0, phi)
        tg.append((po, Ro, tD, -nrm * dB))
        n = max(2, int(round((s1 - s0) / ds)))
        for j in range(1, n + 1):
            s = s0 + (s1 - s0) * j / n
            po, Ro = peeler_at(ctx, s, phi, dep, tl, yk)
            _, nrm, _ = carrot_surface(ctx, s, phi)
            tg.append((po, Ro, (s1 - s0) / n / v, -nrm * dB))
        self._ncont = n + 1
        po, Ro = peeler_at(ctx, s1, phi, 0.0, tl, yk)
        _, nrm, _ = carrot_surface(ctx, s1, phi)
        tg.append((po + nrm * up, Ro, tD, None))
        if k < len(self.strokes):
            fr_ = float(SP.get("s_ret", 0.5))      # return to the next start (0.5 x tA each knot in an earlier version)
            tg.append((po + nrm * up + Z * 0.02, Ro, fr_ * tA, None))
            p2, R2 = above(k, up)
            tg.append((p2, R2, float(SP.get("s_ret2", fr_)) * tA, None))   # the last return knot alone (upper arm met the chest on arrival)
        else:
            tg.append((po + Z * hi, Ro, tD, None))
        return tg

    def _plan_seg(self, ctx, k):
        X = IH.measure(ctx, "R", "peeler")
        ko = FH.keep_outs(ctx, "R", other_arm=bool(SP.get("s_oa", 1)))
        k_ = ctx.kin
        q0 = np.array([float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in self.names])
        seed = dict(zip(self.names, q0))
        off = np.zeros(3)
        if SP.get("s_off", 1) and k > 0:
            ctx.kin.sync(ctx.obs["mj_qpos"]); ctx.kin.mj.mj_kinematics(ctx.kin.m, ctx.kin.d)
            Wm = np.asarray(ctx.kin.wrist("R").p, float)
            Wc = self._fk_wrist(ctx, dict(zip(self.names, q0)))
            off = np.clip(Wc - Wm, -0.03, 0.03)
        T, P, PB, t, errs = [0.0], [q0], [q0], 0.0, []
        tgs = self._targets(ctx, k)
        nret = 2 if (0 < k < len(self.strokes)) else 0
        uko = SP.get("s_uko")
        ko_r = ko + ctx.kin.trunk_keep_outs("R", {"upper": float(uko)}) if uko else ko
        for ti, (po, Ro, dt, dn) in enumerate(tgs):
            W = IH.wrist_for(X, po, Ro)
            W = Pose(np.asarray(W.p, float) + off, W.R)
            so = FH.solve(ctx, "R", W, None, ko_r if ti >= len(tgs) - nret else ko, seed=seed, iters=150, trunk=False, restarts=False)
            errs.append(round(PS.score(ctx, "R", so).get("err_mm", 0.0), 1))
            seed = {**seed, **{n_: float(so.targets[n_]) for n_ in self.names if n_ in so.targets}}
            if dn is not None:
                sb = FH.solve(ctx, "R", Pose(np.asarray(W.p, float) + dn, W.R), None, ko, seed=seed, iters=150, trunk=False, restarts=False)
                qb = {**seed, **{n_: float(sb.targets[n_]) for n_ in self.names if n_ in sb.targets}}
                PB.append(np.array([qb[n_] for n_ in self.names]))
            else:
                PB.append(np.array([seed[n_] for n_ in self.names]))
            if SP.get("dbg"):
                k_ = ctx.kin
                k_.sync(ctx.obs["mj_qpos"]); k_.set_commanded(ctx.cmd.targets); k_.set_commanded(seed); k_.mj.mj_kinematics(k_.m, k_.d)
                Wf = k_.wrist("R")
                bw = np.asarray(Wf.R) @ (X[0] @ BLADE_LOC + X[1]) + np.asarray(Wf.p)
                bp = po + Ro @ BLADE_LOC
                print("DBG blade fk", np.round(bw * 1e3, 1).tolist(), "planned", np.round(bp * 1e3, 1).tolist(), "W", np.round(np.asarray(W.p) * 1e3, 1).tolist(), "Wfk", np.round(np.asarray(Wf.p) * 1e3, 1).tolist(), flush=True)
            t += dt
            T.append(t); P.append(np.array([seed[n_] for n_ in self.names]))
        if k == len(self.strokes):
            qh = np.array([self.q_hov[n_] for n_ in self.names])
            if SP.get("lvl", 1):
                # set-down re-planned from the MEASURED hold so the peeler lands level (it had turned ~7 deg in the pinch)
                G = self.G
                if SP.get("gb_dx2") is not None:
                    # the final set-down only, shifted off the carrot in x (the guarded descent stopped on the carrot's
                    # flank, 1.8 N support, 22 mm above the board, and the peeler slid down when released)
                    G = self.G = Pose(np.asarray(G.p, float) + np.array([float(SP["gb_dx2"]) - float(SP.get("gb_dx", 0.02)), 0.0, 0.0]), G.R)
                Wh = IH.wrist_for(X, np.asarray(G.p, float) + np.array([0, 0, self.hover]), np.asarray(G.R, float))
                Wd = IH.wrist_for(X, np.asarray(G.p, float) + np.array([0, 0, float(SP.get("lvl_dz", 0.002))]), np.asarray(G.R, float))
                sh_ = FH.solve(ctx, "R", Pose(np.asarray(Wh.p, float) + off, Wh.R), None, ko, seed=seed, iters=150, trunk=False, restarts=False)
                qh_ = {**seed, **{n_: float(sh_.targets[n_]) for n_ in self.names if n_ in sh_.targets}}
                sd_ = FH.solve(ctx, "R", Pose(np.asarray(Wd.p, float) + off, Wd.R), None, ko, seed=qh_, iters=150, trunk=False, restarts=False)
                qd_ = {**qh_, **{n_: float(sd_.targets[n_]) for n_ in self.names if n_ in sd_.targets}}
                errs.append(("lvl", round(PS.score(ctx, "R", sh_).get("err_mm", 0.0), 1), round(PS.score(ctx, "R", sd_).get("err_mm", 0.0), 1)))
                self.q_hov = dict(qh_)
                self.q_down = dict(qd_)
                qh = np.array([qh_[n_] for n_ in self.names])
            t += float(SP["s_tA"])
            T.append(t); P.append(qh); PB.append(P[-1])
        ctx.kin.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="stroke", event="plan", seg=k, errs=errs, T=round(t, 2), off_mm=np.round(off * 1e3, 1).tolist())
        print("KNOT seg", k, "err mm", errs, "off mm", np.round(off * 1e3, 1).tolist(), flush=True)
        self._sk = (np.array(T), np.array(P), np.array(PB))
        self._act = (T[1], T[self._ncont]) if k > 0 else (1e9, -1e9)
        self._b = min(getattr(self, "_b", 0.0), float(SP.get("s_bcap", 0.5)))
        self._seg = k

    def _fk_wrist(self, ctx, qd):
        k_ = ctx.kin
        k_.sync(ctx.obs["mj_qpos"])
        k_.set_commanded(qd)
        k_.mj.mj_kinematics(k_.m, k_.d)
        w = np.asarray(k_.wrist("R").p, float)
        k_.sync(ctx.obs["mj_qpos"])
        return w

    def step(self, ctx):
        if self.phase == "stroke":
            self.stiff_arm = float(SP.get("s_stiff", 1.1))
            if SP.get("gl2"):
                self.grip_load = float(SP["gl2"])   # a firmer pinch for the strokes only (in-hand slip about the pinch axis)
            t = ctx.t - self.t0
            T, P, PB = self._sk
            F = ctx.scene.contact_force("peeler_blade", "carrot")
            self._Ff = getattr(self, "_Ff", 0.0) + (F - getattr(self, "_Ff", 0.0)) * min(1.0, ctx.dt / 0.05)
            act = self._act[0] <= t <= self._act[1]
            b = getattr(self, "_b", 0.0)
            if act:
                b = float(np.clip(b + float(SP["s_k"]) * (float(SP["s_F"]) - self._Ff) * ctx.dt, -0.3, 1.2))
            self._b = b
            ya = _cr(P, T, min(t, T[-1]))
            yb = _cr(PB, T, min(t, T[-1]))
            y = list((1.0 - b) * ya + b * yb)
            if act and int(ctx.t * 60) % 15 == 0:
                ctx.mark(skill="stroke", event="f", F=round(F, 2), b=round(b, 3))
            self._arm(ctx, y)
            self._grip(ctx)
            if SP.get("hst"):
                ctx.cmd.stiff("R_hand", float(SP["hst"]))   # grip stiffness during the strokes (SOLVER_W9 10)
            if SP.get("dbg") and int(ctx.t * 60) % 15 == 0:
                k_ = ctx.kin
                k_.sync(ctx.obs["mj_qpos"]); k_.mj.mj_kinematics(k_.m, k_.d)
                wm = np.asarray(k_.wrist("R").p, float)
                wc = self._fk_wrist(ctx, dict(zip(self.names, y)))
                o = ctx.scene.obj("peeler")
                print("DBG t", round(ctx.t, 2), "seg", self._seg, "wrist meas-cmd mm", np.round((wm - wc) * 1e3, 1).tolist(), "peeler z", round(float(o.pos[2]) * 1e3, 1), flush=True)
            if t >= T[-1]:
                rolls = SP.get("rolls", [])
                k = self._seg
                if SP.get("press") and k == 0 and not ctx.blackboard.get("rolled0"):
                    return Status.RUNNING            # the left index holds the crown down before the first stroke
                if 0 < k < len(self.strokes) and k - 1 < len(rolls) and rolls[k - 1]:
                    ctx.blackboard[f"roll{k}"] = True
                    if not ctx.blackboard.get(f"rolled{k}"):
                        return Status.RUNNING        # hold above the next start while the left hand turns the carrot
                if self._seg < len(self.strokes):
                    self._plan_seg(ctx, self._seg + 1)
                    self.t0 = ctx.t
                else:
                    self.q_hov2 = self.q_hov
                    self.phase, self.t0, self.zd = "down", ctx.t, 0.0
                    if SP.get("gl2"):
                        self.grip_load = float(SP["gl"])
            return Status.RUNNING
        if self.phase == "open" and float(SP.get("R_topen", 0.0)) > 0:
            # a slow, even opening (the library's 0.3 s flick set the 40 g peeler rolling on its round handle for 12 s)
            t = ctx.t
            f = self.f_end
            self.y_rel = [self.q_hov2[n] + f * (self.q_down[n] - self.q_hov2[n]) for n in self.names]
            self._arm(ctx, self.y_rel)
            u = PP._M.minjerk((t - self.t0) / float(SP["R_topen"]))
            PP.write(ctx, PP.blend_q(self.h_rel, self.q_open, u))
            if u >= 1.0 and (self._F(ctx) < 0.1 or t - self.t0 > float(SP["R_topen"]) + 0.5):
                ctx.mark(skill=self.name, event="released")
                if SP.get("noret"):
                    # the library retreat blends to qs[5], planned at the skill start for the pre-stroke in-hand pose; after the
                    # board set-down it swept the upper arm into the chest (808 N). JointHome retreats from the measured release posture.
                    return self._done(ctx) if self.sync else Status.DONE
                self.phase, self.t0 = "retreat", t
            return Status.RUNNING
        ph = self.phase
        st = super().step(ctx)
        if ph == "carry" and self.phase in ("servo", "down") and self.strokes and self._sk is None:
            self._plan_seg(ctx, 0)
            self.phase, self.t0 = "stroke", ctx.t
            return Status.RUNNING
        return st


def goal_peeler(c):
    if SP.get("gboard") and "pgoal_b" not in c.blackboard and ST >= 3:
        # set the peeler down ON THE BOARD at the last stroke's end, loop leaning on the carrot's flank (a round handle on the
        # flat table rolls for the whole episode)
        phi, s0, s1, dep = SP["strokes"][-1][:4]
        po, Ro = peeler_at(c, float(SP.get("gb_s", s1)), phi, 0.0)
        c.blackboard["pgoal_b"] = Pose(po + np.array([float(SP.get("gb_dx", 0.02)), 0.0, float(SP.get("gb_dz", -0.004))]), Ro)
    if SP.get("gboard") and "pgoal_b" in c.blackboard:
        return c.blackboard["pgoal_b"]
    if "pgoal" not in c.blackboard:
        p, R = peeler(c)
        c.blackboard["pgoal"] = Pose(p + np.array([float(SP["pdx"]), float(SP["pdy"]), 0.0]), R)
    return c.blackboard["pgoal"]


def r_via(c, sk):
    """The library's auto via (behind the table's near edge, same point) + one more via over the path's middle, raised:
    the joint-space via -> pre segment sagged ~5 cm and swept the open thumb / fingers along the table top (Thumb3 69 N at
    4.9 s). The pre / grasp knots are unchanged."""
    from hoigenbench.skills.reach import Reach
    cfg = SP["rvia"]
    W0 = np.asarray(c.kin.wrist("R").p, float)
    pre = np.asarray(sk.poses[0].p, float)
    tz, edge = float(c.scene.table_z), float(Reach._edge_y(c))
    p1 = np.array([W0[0] + 0.35 * (pre[0] - W0[0]), min(W0[1], edge - 0.12), max(tz + 0.11, pre[2] - 0.01)])
    pts = [p1]
    for f, dz in cfg.get("mids", [[0.5, 0.03]]):
        p2 = p1 + float(f) * (pre - p1)
        p2[2] = max(p1[2], pre[2]) + float(dz)
        pts.append(p2)
    print("RVIA", np.round(np.array(pts), 3).tolist(), "pre", np.round(pre, 3).tolist(), flush=True)
    return np.array(pts)


def right_steps():
    global LREL
    LREL = "L_press" if SP.get("press") else "L_key"
    if SP.get("claw", 1):

        sk = CL.ClawPickPlace("R", "peeler", g_claw, goal_peeler, palm_gap=float(SP.get("pg", 0.003)), effort=float(SP["eff"]),
                              grip_load=float(SP["gl"]), apex=float(SP["apex"]), hover=0.03, v_down=0.04, timeout_s=16.0,
                              keep_out_kw={"table": bool(SP.get("ktab", 0))}, sync=True,
                              shape_kw={"h_c": 0.011, "psi_lim": (15.0, 35.0), "palm_max": 0.008, **SP.get("skw", {})})
    else:
      sk = StrokePP("R", "peeler", g_handle, goal_peeler, strokes=[tuple(x) for x in SP["strokes"]] if ST >= 3 else (), flip=bool(SP["flip"]), effort=float(SP["eff"]), grip_load=float(SP["gl"]),
                           apex=float(SP["apex"]), pre=float(SP["pre"]), hover=0.03, v_down=0.04, timeout_s=60.0,
                           keep_out_kw={"table": bool(SP.get("ktab", 0))}, squeeze_max=float(SP.get("sqm", 0.02)), sync=True,
                           open_margin=float(SP.get("om", 0.035)), v_close=float(SP.get("vc", 0.08)))
    if SP.get("rvia") and not SP.get("claw", 1):
        sk.via = lambda c, sk=sk: r_via(c, sk)
    if False:
      sk = PP.PinchPickPlace("R", "peeler", g_handle, goal_peeler, flip=bool(SP["flip"]), effort=float(SP["eff"]), grip_load=float(SP["gl"]),
                           apex=float(SP["apex"]), pre=float(SP["pre"]), hover=0.03, v_down=0.04, timeout_s=16.0,
                           keep_out_kw={"table": bool(SP.get("ktab", 0))}, squeeze_max=float(SP.get("sqm", 0.02)), sync=True)
    return [
        Step("R_off", JT.JointTakeoff("R", T=0.6, abd=0.3, nom={"elbow_flex": 0.35}), lane="R", after="L_reach"),
        Step("R_pp", sk, lane="R", after="R_off"),
        Step("R_home", JH.JointHome("R", T=float(SP.get("RhT", 1.8)), retreat=(np.array(SP["Rret"], float) if SP.get("Rret") else "up"), retreat_m=float(SP.get("Rret_m", 0.04)),
                                    retreat_T=float(SP.get("Rret_T", 0.4)), via=SP.get("Rvia"), scene=("peeler", "carrot"), land_T=float(SP.get("RlandT", 1.2)), land_v=float(SP.get("Rlandv", 0.08)), trunk=bool(SP.get("hseq"))), lane="R", after=(LREL if SP.get("hseq") else "R_pp")),
        Step("L_open", Flag("lk_open"), lane="F", after="R_pp"),
        Step("L_rel", Flag("lrel"), lane="F3", after="R_pp"),
        Step("L_home", JH.JointHome("L", T=2.0, trunk=not SP.get("hseq"), retreat="up", scene=("carrot",)), lane="L", after=LREL),
        Step("wait", Wait(float(SP.get("wait", 6.0))), lane="W", after="L_home"),
    ]


def probe_lgrasp(ctx):
    ks = KP.KeyShape.of(ctx, "L", oblique_deg=float(SP.get("ob", 0.0)))
    ko = FH.keep_outs(ctx, "L", boxes=[board_box(ctx)])
    C0, a0, rt = held_axis(ctx, 0.0, 0.0)
    w = float(SP["w"])
    for lean in SP.get("leans", ([15, 5], [22, 5], [28, 5])):
        SP["lean"] = lean
        TR = lean_q(ctx)
        out = []
        for hl in SP.get("hls", (0.0, 0.04, 0.07)):
            _, ah, _ = held_axis(ctx, 0.0, hl)
            uh = np.cross(rt, ah)
            for phi in SP.get("phis", (-30, -15, 0, 15)):
                t = rt * math.cos(math.radians(phi)) + uh * math.sin(math.radians(phi))
                P = ks.wrist(C0 + a0 * float(SP["s0"]), -t, -ah, w)
                so = FH.solve(ctx, "L", P, ks.q(w), ko, seed=TR, restarts=True)
                r = PS.score(ctx, "L", so)
                out.append(f"h{hl}/p{phi}:{r['err_mm']:.0f}/fa{r['fa_mm']:.0f}")
        print("ST lean", lean, " ".join(out), flush=True)
        k = ctx.kin
        k.set_commanded(TR)
        so = FH.solve(ctx, "R", P, shape.q(0.022), ko, seed=TR, restarts=False, iters=1)
        sh = np.asarray(k.body_pose("RightArm").p, float)
        el = np.asarray(k.body_pose("RightForeArm").p, float); wr = np.asarray(k.body_pose("RightHand").p, float)
        print("ST shoulder", sh.round(3), "upper", round(float(np.linalg.norm(el - sh)), 3), "fore", round(float(np.linalg.norm(wr - el)), 3),
              "target wrist", P.p.round(3), "dist", round(float(np.linalg.norm(P.p - sh)), 3), "pinch c", g["c"].round(3), "a", np.round(g["a"], 2), flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


def probe_lg2(ctx):
    ks = KP.KeyShape.of(ctx, "L", oblique_deg=0.0)
    ko = FH.keep_outs(ctx, "L", boxes=[board_box(ctx)])
    TR = lean_q(ctx)
    zb = float(ctx.info["constants"]["table"]["z_top"]) + 0.015
    w = float(SP["w"])
    k = ctx.kin
    for hl in SP.get("hls", (0.05, 0.07, 0.09)):
        out = []
        for phi in SP.get("phis", (-10, 0, 10)):
            for dz in SP.get("dzs", (0.0, 0.003, 0.006)):
                SP["hl"], SP["phig"], SP["dz"] = hl, phi, dz
                P, _ = grasp_pose(ctx, ks, w)
                for rep in range(2):
                    so = FH.solve(ctx, "L", P, ks.q(w), ko, seed=TR, restarts=True)
                    e = PS.score(ctx, "L", so).get("err_mm", 0.0)
                    zmin = min(float(k.body_pose(n).p[2]) for n in ("LeftHandIndex4", "LeftHandIndex3", "LeftHandThumb3", "LeftHandMiddle4", "LeftHandMiddle3"))
                    out.append(f"p{phi}/dz{dz*1e3:.0f}:{e:.0f}/z{(zmin - zb)*1e3:.0f}")
        print("ST hl", hl, " ".join(out), flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


class Policy(PlanPolicy):
    def build(self, info, ctx):
        _KS.ctx = ctx
        if SP.get("probe") == "lg2":
            probe_lg2(ctx)
        if SP.get("probe") == "c":
            probe_c(ctx)
        if SP.get("probe") == "r":
            probe_r(ctx)
        if SP.get("probe") == "lg":
            probe_lgrasp(ctx)
        steps = left_steps() + (right_steps() if ST >= 2 else [])
        return Plan(*steps)


FH.dump_log_hook(Policy)
