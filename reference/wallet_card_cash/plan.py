"""wallet_card_cash plan (2026-11-24).
Body v4, seated, unassisted, no glue; reads info / obs / ctx.kin only.

Stages (WC_STAGES, comma list):
 open   R index / middle fingertips catch the closed top leaf's free edge from the right (the 8 mm gap between the
        leaves' slabs at the edge), carry it on one blended joint path around the spine hinge and lay it open on its
        15 deg stop (leaf frictionloss holds it anywhere, so the fingers stay on its inner face all the way).
 card   flatpinch thumb-under pick of the card (the flatpinch recipe).
Constants (reasons):
 TIP_R 0.006      index fingertip radius used for the corner contact (measured from the model at plan time, printed)
 R_C 0.100        fingertip contact radius from the hinge on the leaf's inner face once it is under the leaf
 PEN 0.003        commanded fingertip depth into the leaf face (position-controlled push, ~1 N)
 HEAD 35 deg      fingers point left-forward (the right forearm comes from the right shoulder)
 PITCH -15..-50   fingertip pitch (down) from the catch to the lay-down
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import edgepinch as EP  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import flatpinch as FP  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import press_turn as PT  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

# 2026-12-12 (task v4): the key-pinch card stage (keystage.py, this directory) with these defaults.
_S11OE = dict(WC_KEY="1", WK_CLR="0.006", WK_FRONT="0.025", WK_SB="0.004", WK_IK="0", WK_LIFT="0.06", WK_LIFTY="0.05", WK_VIA="-0.04/0.06", WK_BIAS="1.5", WK_ROTMAX="10", WK_FSTOP="0.66", WK_STALLT="0.25", WK_STALLF="0.005", WK_TUCK2="1.57/1.7", WK_TREL="0.5", WK_TUP="-25/-35/-30", WK_ODN="0.005", WK_OBY="0.05", WK_RTOL="5", WK_HOLD="0.3", WK_GDX="0", WK_VM2="0.008", WK_DIN="0.042")
# 2026-12-12 (task v5): the same R key pinch picks the notes (keystage.key_steps, env prefix WN_), lifts them
# 6 cm, holds 0.4 s and sets them back down where they were (the notes carry to the pocket pops the 2 g stack out of the pinch),
# then releases and homes. WK_DIN 0.042: the card goes 66 % in (was 60 %, the threshold).
# 2026-12-12: the notes are taken in flatpinch's thumb-under PAD pinch (slidepick.slide_pick_steps rake=False on the 22 mm overhang, WN_FP=1):
# the key pinch is a hinge about its contact line and dropped the 2 g notes at the carry start; pad patches carry the moment. Insert (WN_FPINS) not working.
_S11OF = dict(WN_FP="1", WN_FPF="3", WC_STAGES="open,card,notes", WN_RETRY="1", WN_V0Y="0.06", WN_V1Y="0.03", WN_FRONT="0.035", WN_LIFTY="0", WN_TL="1.5",
              WN_SLIP="20", WN_ROTMAX="0.01", WN_LIFT="0.06", WN_F="6", WN_PLACEBACK="0.4")
# 2026-12-12 (task v6, 75 s): the notes go into the pocket: the pad pinch (headings -15 / 0, tilts 35 / 50) turns them to the leaf in the air,
# tooltip.ToolTipServo puts the MEASURED lead edge on the pocket mouth (tilt-only attitude) and slides it in until the thumb under the notes nears the
# leaf's edge (36 %), the hand opens and backs out, the index / middle tip pushes the trailing edge the rest of the way (67 %) and presses it (E5 touch).
# E6: the index / middle tips go in under the raised free end of the open left leaf and carry it round the spine onto the right leaf (close_knots), press, off, home.
_S11OH = dict(WN_FPINS="1", WN_FPEND="0.3", WN_FPATT="1", WN_FPCARRY="0.10/-0.03/0.04", WN_FPHAL="1.2", WN_FPKW='{"pinch_kw":{"headings":[-15,0],"tilts":[35,50]}}',
              WN_TTS="1", WN_TV1="0.05", WN_TTOL="0.002", WN_TZ="-0.0017", WN_TINY="-0.017", WN_TPUSH="1", WN_PPUSH="0.034", WN_CLOSE="1", WN_CTIPR="0.009", WN_CYL="-0.025", WN_CQEND="186", WN_CT="3.8")
# 2026-12-12: before the notes' release a 1 s JointPath swivels the elbow off the chest with the commanded wrist pose held
# (armguard IK, 20 mm clearance) while the pinch still holds them; the original CartPath back-out then no longer presses the chest.
_S11OI = dict(WN_BOGPRE="1", WN_BOGM="0.020")
# 2026-12-12: the notes are NOT levelled in the air (the pad pinch hinges them ~40 deg; levelling took wrist ext -67): a guarded IK
# approach (APPJ) brings them drooped 18 deg and yawed -15 vs the leaf to the mouth (wrist ~-45), the wrist slides in along the leaf and down
# (SLIDE, attitude held) so the gap flattens the notes in the hinge; release without the dip, push, press from the measured edge (PREPLAN).
_S11OL = dict(WN_FPKA="0", WN_TYAWF="0", WN_SLIDE="1", WN_TZ="-0.0028", WN_TROLL="0", WN_APPJ="1", WN_APPWF="-45", WN_TYAWL="-15", WN_TPITCH="-18",
              WN_TPREY="-0.054", WN_SLZ="0.014", WN_TDIP="0.0", WN_TOUT0="0.006", WN_TTOUT="2.2", WN_PZFLAT="1", WN_PZF="-0.0035", WN_PREPLAN="1",
              WN_FPTT="1.2", WN_TTOL="0.003", WN_BOGPRE="0", WN_SLY="0.036", WN_SLT="2.4")
for _k, _v in list(_S11OL.items()) + list(_S11OE.items()) + list(_S11OF.items()) + list(_S11OH.items()) + list(_S11OI.items()):
    os.environ.setdefault(_k, _v)
E = os.environ.get
STAGES = E("WC_STAGES", "open,card,slot").split(",")
R_C, PEN = float(E("WC_RC", "0.100")), float(E("WC_PEN", "0.006"))
HEAD, P0, P1 = float(E("WC_HEAD", "80")), float(E("WC_P0", "-10")), float(E("WC_P1", "10"))
Y_OFF = float(E("WC_YOFF", "0.0"))
T_OPEN = float(E("WC_TOPEN", "3.0"))
QS = [math.radians(v) for v in (180, 172, 160, 140, 115, 90, 65, 40, 22, float(E("WC_QEND", "8")))]
UP = np.array([0.0, 0.0, 1.0])
TRUNK_OPEN = int(E("WC_TRUNK", "0"))


def point_q(side):
    q = {}
    for f, (m, c) in (("index", (0.25, 0.25)), ("middle", (0.30, 0.30)), ("ring", (1.0, 1.0)), ("little", (1.1, 1.1))):
        q[f"{side}_{f}_mcp_flex"], q[f"{side}_{f}_curl"], q[f"{side}_{f}_mcp_abd"] = m, c, 0.0
    q.update({f"{side}_thumb_cmc_flex": 0.3, f"{side}_thumb_cmc_abd": 0.2, f"{side}_thumb_cmc_opp": 0.5,
              f"{side}_thumb_mcp_flex": 0.3, f"{side}_thumb_ip_flex": 0.3})
    return q


def geom(ctx):
    bb = ctx.blackboard
    if "wc" in bb:
        return bb["wc"]
    C = ctx.info["constants"]["objects"]["wallet"]
    w = ctx.scene.obj("wallet")
    P, R = np.asarray(w.pos, float), np.asarray(w.R, float)
    g = dict(P=P.copy(), R=R.copy(), H=P + R @ np.asarray(C["joint"]["pivot_local"], float), W=float(C["leaf"]["w"]),
             slab=float(C["leaf"]["slab"]), ex=R[:, 0].copy(), ey=R[:, 1].copy(), zt=float(FP.table_edge(ctx)[0][2]),
             y_edge=float(FP.table_edge(ctx)[0][1]), C=C)
    bb["wc"] = g
    return g


def leaf_state(ctx):
    """(fold angle rad between the leaves: 0 flat, pi closed; right leaf tilt rad; wallet xy)."""
    w, l = ctx.scene.obj("wallet"), ctx.scene.obj("wallet_left")
    zw, zl = np.asarray(w.R, float)[:, 2], np.asarray(l.R, float)[:, 2]
    return (float(np.arccos(np.clip(zw @ zl, -1, 1))), float(np.arccos(np.clip(zw[2], -1, 1))),
            np.asarray(w.pos, float)[:2].copy())


def open_knots(ctx):
    g = geom(ctx)
    hq = point_q("R")
    hg = FH.HandGeo(ctx, "R", hq)
    k = ctx.kin
    tip, kn = hg.tip["index"], hg.knuckle
    f_loc = FH.unit(tip - kn)
    n_loc = FH.unit(hg.pad["index"] - tip)           # tip centre -> pad: the palmar direction
    n_loc = FH.unit(n_loc - (n_loc @ f_loc) * f_loc)
    H, ex, ey = g["H"], g["ex"], g["ey"]
    yc = ey * Y_OFF
    hd = math.radians(HEAD)
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0)
    tipr = float(E("WC_TIPR", "0.004"))
    poses, qd = [], []
    c0 = H + ex * (g["W"] + 0.0005) + UP * (g["slab"] + 0.0005 - (H - g["P"])[2] + 0.0035)   # top slab's lower free corner (closed)
    c0 = np.array([c0[0], c0[1], g["zt"] + 0.0105]) + yc
    pre = c0 + ex * 0.035 + UP * 0.010
    seq = [("pre", pre, 0.0)]
    for i, q in enumerate(QS):
        s = i / (len(QS) - 1)
        n_in = ex * math.sin(q) + UP * math.cos(q)   # the left leaf's inner-face normal in the world
        e_r = -ex * math.cos(q) + UP * math.sin(q)   # hinge -> free edge
        a = min(1.0, (math.pi - q) / 0.6)            # 0: at the corner from outside; 1: under the leaf at R_C
        rad = (g["W"] + 0.0005) * (1 - a) + R_C * a
        ux = float(E("WC_UX", "0.3"))
        u = FH.unit((1 - a) * FH.unit(ux * ex - math.sqrt(1 - ux * ux) * UP) + a * n_in)
        zin = (H - g["P"])[2] - g["slab"]            # the inner face lies this far from the hinge axis along n_in
        p = H + e_r * rad - n_in * zin + u * (tipr - (PEN if i else 0.0)) + yc
        if i == 0:
            p[2] = max(p[2], g["zt"] + tipr + 0.0005)
        seq.append((f"q{math.degrees(q):.0f}", p, s))
    out, seed, errs = [], None, []
    for nm, p, s in seq:
        pt = math.radians(P0 + (P1 - P0) * s)
        f_w = np.array([-math.cos(hd) * math.cos(pt), math.sin(hd) * math.cos(pt), math.sin(pt)])
        f_w = ex * f_w[0] + ey * f_w[1] + UP * f_w[2]
        n_w = FH.unit(-UP - (-UP @ f_w) * f_w)
        Rw = FH.frame(f_loc, f_w, n_loc, n_w)
        if nm == "pre":                               # via: the wrist out in front of the table edge, above the top
            pw = p - Rw @ tip
            sv = FH.solve(ctx, "R", Pose(np.array([pw[0] + 0.02, g["y_edge"] - 0.15, g["zt"] + 0.13]), Rw), hq, ko)
            seed = FH.arm_q(sv, "R", hq)
            errs.append(round(float(sv.pos_err_m) * 1e3, 1))
            out.append(seed)
        sol = FH.solve(ctx, "R", Pose(p - Rw @ tip, Rw), hq, ko, seed=seed)
        seed = FH.arm_q(sol, "R", hq)
        errs.append(round(float(sol.pos_err_m) * 1e3, 1))
        out.append(seed)
    import mujoco
    for gi in range(k.m.ngeom):
        b = mujoco.mj_id2name(k.m, mujoco.mjtObj.mjOBJ_BODY, k.m.geom_bodyid[gi]) or ""
        if b.startswith("RightHandIndex") and (k.m.geom_contype[gi] or k.m.geom_conaffinity[gi]):
            print("WCGEOM", b, int(k.m.geom_type[gi]), np.round(k.m.geom_size[gi], 4).tolist(), np.round(k.m.geom_pos[gi], 4).tolist(), flush=True)
    print("WCPLAN tips", [np.round(p_, 4).tolist() for _, p_, _ in seq][:4], flush=True)
    k.sync(ctx.obs["mj_qpos"])
    ctx.blackboard["wc_tips"] = [np.asarray(p_, float) for _, p_, _ in seq]
    print("WCPLAN open errs_mm", errs, "H", np.round(H, 4).tolist(), "zt", g["zt"], "y_edge", g["y_edge"], flush=True)
    return out


def open_knots2(ctx):
    """The leaf starts sprung open (v3, ~30 deg). R index / middle pads go under its free edge from the right and push it
    over the spine on its inner face at radius R_C; the palm turns with the leaf (forearm from ~30 deg supination through neutral
    to pronation, palm down at the lay-down)."""
    g = geom(ctx)
    hq = point_q("R")
    if int(E("WC_FLAT", "1")):
        fc = float(E("WC_FC", "0.25"))
        for f_ in ("index", "middle", "ring", "little"):
            hq[f"R_{f_}_mcp_flex"], hq[f"R_{f_}_curl"] = fc, fc
    hg = FH.HandGeo(ctx, "R", hq)
    tip = hg.tip["index"]
    f_loc = FH.unit(tip - hg.knuckle)
    n_loc = FH.unit(hg.pad["index"] - tip)
    n_loc = FH.unit(n_loc - (n_loc @ f_loc) * f_loc)
    H, ex, ey = g["H"], g["ex"], g["ey"]
    q0 = leaf_state(ctx)[0]
    qend = math.radians(float(E("WC_QEND", "8")))
    nq = int(E("WC_NQ", "9"))
    hd = math.radians(HEAD)
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0)
    tipr = float(E("WC_TIPR", "0.004"))
    zin = (H - g["P"])[2] - g["slab"]
    yc = ey * Y_OFF
    def face(q, rad, off):
        n_in = ex * math.sin(q) + UP * math.cos(q)
        e_r = -ex * math.cos(q) + UP * math.sin(q)
        return H + e_r * rad - n_in * zin + n_in * off + yc
    seq = [("pre", face(q0, g["W"] + 0.03, tipr + 0.006), q0, 0.0),
           ("in", face(q0, float(E("WC_RIN", "0.10")), tipr + 0.001), q0, 0.0)]
    for i in range(1, nq + 1):
        q = q0 + (qend - q0) * i / nq
        rc = R_C + (float(E("WC_RC1", "0.08")) - R_C) * i / nq
        seq.append((f"q{math.degrees(q):.0f}", face(q, rc, tipr - PEN), q, i / nq))
    out, seed, errs = [], None, []
    lag = float(E("WC_LAG", "0.25"))
    for nm, p, q, s in seq:
        q2 = math.radians(float(E("WC_Q2", "50")))
        qp = (math.pi / 2 * min(1.0, max(0.0, (q - q2) / (math.pi / 2 - q2)))) if q <= math.pi / 2 else math.pi / 2 + (q - math.pi / 2) * lag
        n_w = -(ex * math.sin(qp) + UP * math.cos(qp))
        pt = math.radians(P0 + (P1 - P0) * s)
        hd = math.radians(HEAD + (float(E("WC_HEAD1", "80")) - HEAD) * s)
        f_w = ex * (-math.cos(hd) * math.cos(pt)) + ey * (math.sin(hd) * math.cos(pt)) + UP * math.sin(pt)
        f_w = FH.unit(f_w - (f_w @ n_w) * n_w)
        Rw = FH.frame(f_loc, f_w, n_loc, n_w)
        if nm == "pre":
            pw = p - Rw @ tip
            for vx, vy, vz in ((0.06, -0.25, float(E("WC_VZ0", "0.04"))), (0.03, -0.10, 0.10), (0.0, None, 0.0)):
                vp = np.array([pw[0] + vx, g["y_edge"] + vy, g["zt"] + vz]) if vy is not None else pw + np.array([float(E("WC_PX", "0.05")), 0.0, float(E("WC_PZ", "0.0"))])
                sv = FH.solve(ctx, "R", Pose(vp, Rw), hq, ko, seed=seed)
                seed = FH.arm_q(sv, "R", hq)
                errs.append(round(float(sv.pos_err_m) * 1e3, 1))
                out.append(seed)
        sol = FH.solve(ctx, "R", Pose(p - Rw @ tip, Rw), hq, ko, seed=seed, trunk=(TRUNK_OPEN and s > 0))
        if sol.pos_err_m > 0.004 and int(E("WC_RETRY", "1")):
            s2 = FH.solve(ctx, "R", Pose(p - Rw @ tip, Rw), hq, ko, seed=seed, trunk=(TRUNK_OPEN and s > 0), iters=500, restarts=True)
            if s2.pos_err_m < sol.pos_err_m:
                sol = s2
        seed = FH.arm_q(sol, "R", hq)
        errs.append(round(float(sol.pos_err_m) * 1e3, 1))
        if sol.pos_err_m > 0.005 and int(E("WC_DIAG", "0")):
            lim = {k_: round(v_, 1) for k_, v_ in sol.margins.items() if v_ < 3.0}
            cl = {k_: {g_: round(c_ * 1e3, 1) for g_, c_ in v_.items() if c_ < 0.01} for k_, v_ in sol.clearances.items()}
            print("WCDIAG", nm, "rot", round(math.degrees(sol.rot_err_rad), 1), "lim", lim, "cl", {k_: v_ for k_, v_ in cl.items() if v_}, "ko", round(sol.keepout_violation_m * 1e3, 1), flush=True)
        out.append(seed)
    # retreat: lift off the open leaf, then back out through the reach vias (the direct home path hit the table edge)
    pl = seq[-1][1] + UP * 0.06 + ex * 0.02
    sol = FH.solve(ctx, "R", Pose(pl - Rw @ tip, Rw), hq, ko, seed=seed)
    errs.append(round(float(sol.pos_err_m) * 1e3, 1))
    ctx.blackboard["wc_nret"] = 3
    out += [FH.arm_q(sol, "R", hq), out[1], out[0]]
    if TRUNK_OPEN:
        tk = sorted({k_ for q_ in out for k_ in q_ if not k_.startswith(("R_", "L_"))})
        from hoigenbench.skills.reach import commanded as _cmd
        base = _cmd(ctx, tk)
        out = [{**base, **q_} for q_ in out]
        print("WCPLAN trunk keys", tk, "end", {k_: round(math.degrees(out[-1][k_]), 1) for k_ in tk}, flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    ctx.blackboard["wc_tips"] = [np.asarray(p_, float) for _, p_, _, _ in seq]
    print("WCPLAN open2 q0", round(math.degrees(q0), 1), "y_edge", round(g["y_edge"], 3), "zt", round(g["zt"], 3), "H", np.round(H, 3).tolist(), "errs_mm", errs, flush=True)
    return out


class Log(Skill):
    name = "wc_log"
    claims = ()
    timeout_s = 90.0

    def __init__(self, every=0.2, T=60.0):
        self.every, self.T = every, T

    def start(self, ctx):
        self.t0 = self.tn = ctx.t
        self.t_expected_end = ctx.t + self.T

    def step(self, ctx):
        if ctx.t >= self.tn:
            self.tn += self.every
            q, tilt, xy = leaf_state(ctx)
            fl = FH.link_force(ctx, "R", "wallet_left")
            fw = FH.link_force(ctx, "R", "wallet")
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            tp = np.asarray(k.fingertips("R")[1], float)
            ft = sum(float(c["force"]) for c in ctx.obs["contacts"] if ("table" in c["a"] or "table" in c["b"]) and ("RightHand" in c["a"] or "RightHand" in c["b"]))
            print(f"WCLOG t={ctx.t:.2f} tip=({tp[0]:.4f},{tp[1]:.4f},{tp[2]:.4f}) Ftab={ft:.1f} fold={math.degrees(q):.1f} rtilt={math.degrees(tilt):.1f} "
                  f"xy=({xy[0]:.3f},{xy[1]:.3f}) F_R_left={fl:.2f} F_R_right={fw:.2f} lead={np.round(card_pt(ctx, (0, CH[1], 0)), 3).tolist()} "
                  f"te={np.round(card_pt(ctx, (0, -CH[1], 0)), 3).tolist()} Fcard={FH.link_force(ctx, 'R', 'card'):.1f} wr={np.round(k.wrist('R').p, 3).tolist()}", flush=True)
        return Status.DONE if ctx.t - self.t0 > self.T else Status.RUNNING


CH = (0.0428, 0.0270)   # card half sizes (ID-1, long side along the card's x)


def card_pt(ctx, v):
    c = ctx.scene.obj("card")
    return np.asarray(c.pos, float) + np.asarray(c.R, float) @ np.asarray(v, float)


CHN = (0.039, 0.03315)  # the folded notes' half sizes (bills_folded_2: 78 x 66.3 x 1 mm, long side along x)


def close_knots(ctx):
    """Close the wallet with the R index / middle tips: in from the front UNDER the open left leaf's raised free end (outer
    face), then round the spine hinge on the outer face (palm down, one fixed hand frame, as open_knots in reverse) until the leaf
    lies closed on the right leaf; then up and back toward the body. Built in the LIVE left-leaf frame (x across, spine at x 0;
    y along the spine; z out of the inner face) at the step start."""
    bb = ctx.blackboard
    if "wc_ck" in bb:
        return bb["wc_ck"]
    hq = point_q("R")
    hg = FH.HandGeo(ctx, "R", hq)
    tip, kn = hg.tip["index"], hg.knuckle
    f_loc = FH.unit(tip - kn)
    n_loc = FH.unit(hg.pad["index"] - tip)
    n_loc = FH.unit(n_loc - (n_loc @ f_loc) * f_loc)
    wl = ctx.scene.obj("wallet_left")
    p0, R0 = np.asarray(wl.pos, float), np.asarray(wl.R, float)
    ex, ey = FH.unit(np.array([1.0, 0.0, 0.0])), FH.unit(np.array([R0[0, 1], R0[1, 1], 0.0]))
    zh = float(E("WN_CZH", "-0.003"))                   # hinge height in the leaf frame (pocket gap -4..-1.5 mm, slab 2.5)
    zo = float(E("WN_CZO", "-0.0065"))                  # the leaf's outer face in the leaf frame
    tipr = float(E("WN_CTIPR", "0.008"))
    rc, ycl, pen = float(E("WN_CRC", "0.095")), float(E("WN_CYL", "-0.030")), float(E("WN_CPEN", "0.004"))
    h = p0 + R0 @ np.array([0.0, 0.0, zh])
    ax = R0[:, 1]
    fold = leaf_state(ctx)[0]
    ph_end = math.radians(float(E("WN_CQEND", "176"))) - fold
    zt = float(FP.table_edge(ctx)[0][2])
    seq = []
    for k in range(10):
        ph = ph_end * k / 9
        cl = np.array([-rc, ycl, zo - tipr + (pen if k else 0.0)])
        pw = h + FH.rot_about(ax, ph) @ (p0 + R0 @ cl - h)
        if k == 0:
            pw[2] = max(pw[2], zt + tipr + 0.001)
            n_out = FH.rot_about(ax, ph) @ R0[:, 2]
            pin = pw - n_out * float(E("WN_CINDN", "0.004"))
            pin[2] = max(pin[2], zt + tipr + 0.001)
            seq.append(("pre", pin - ey * 0.06, 0.0))
            seq.append(("in", pin, 0.0))
        seq.append((f"ph{math.degrees(ph):.0f}", pw, k / 9))
    last = seq[-1][1]
    seq.append(("off", last + UP * 0.035 - ey * 0.03, 1.0))
    seq.append(("off2", last + UP * 0.06 - ey * 0.14 - ex * 0.03, 1.0))
    hd = math.radians(float(E("WN_CHEAD", "80")))
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0)
    out, seed, errs = [], None, []
    P0c, P1c = float(E("WN_CP0", "0")), float(E("WN_CP1", "-10"))
    for nm, p, s_ in seq:
        pt = math.radians(P0c + (P1c - P0c) * s_)
        f_w = ex * (-math.cos(hd) * math.cos(pt)) + ey * (math.sin(hd) * math.cos(pt)) + UP * math.sin(pt)
        n_w = FH.unit(-UP - (-UP @ f_w) * f_w)
        Rw = FH.frame(f_loc, f_w, n_loc, n_w)
        sol = FH.solve(ctx, "R", Pose(p - Rw @ tip, Rw), hq, ko, seed=seed)
        seed = FH.arm_q(sol, "R", hq)
        errs.append(round(float(sol.pos_err_m) * 1e3, 1))
        out.append(seed)
    print(f"WCCLOSE plan t {ctx.t:.2f} fold {math.degrees(fold):.1f} in {np.round(seq[1][1], 3).tolist()} leafF {np.round(1e3 * (R0.T @ (seq[1][1] - p0)), 1).tolist()} errs {errs}", flush=True)
    bb["wc_ck"] = out
    return out


class _TipMon(Skill):
    """Dev: print the index tip (FK, point_q hand frame) in the live left-leaf frame."""
    name = "tipmon"; claims = ()
    def __init__(self, T=8.0):
        self.T, self.timeout_s = T, T + 1
    def start(self, ctx):
        self.t0, self.tp = ctx.t, -1
        self.hg = FH.HandGeo(ctx, "R", point_q("R"))
    def step(self, ctx):
        if ctx.t - self.tp >= 0.25:
            self.tp = ctx.t
            ctx.kin.sync(ctx.obs["mj_qpos"])
            W = ctx.kin.wrist("R"); wl = ctx.scene.obj("wallet_left")
            tw = np.asarray(W.p, float) + np.asarray(W.R, float) @ self.hg.tip["index"]
            print(f"TIPMON t {ctx.t:.2f} fold {math.degrees(leaf_state(ctx)[0]):.1f} tip {np.round(tw, 3).tolist()} leafF {np.round(1e3 * (np.asarray(wl.R, float).T @ (tw - np.asarray(wl.pos, float))), 1).tolist()}", flush=True)
        return Status.DONE if ctx.t - self.t0 > self.T else Status.RUNNING


def _ypr(Rl, ya, ro, pa):
    """Rl @ Rz(ya) @ Ry(ro) @ Rx(pa) (local axes, deg)."""
    ex, ey, ez = np.eye(3)
    return Rl @ FH.rot_about(ez, math.radians(ya)) @ FH.rot_about(ey, math.radians(ro)) @ FH.rot_about(ex, math.radians(pa))


def pocket_geo(ctx):
    """The bill pocket on the LEFT leaf (frame wallet_left): mouth centre on the pocket floor, -, leaf rotation."""
    C = ctx.info["constants"]["objects"]["wallet"]["bill_pocket"]
    w = ctx.scene.obj("wallet_left")
    P, R = np.asarray(w.pos, float), np.asarray(w.R, float)
    lo, hi = np.asarray(C["lo"], float), np.asarray(C["hi"], float)
    mouth = P + R @ np.array([(lo[0] + hi[0]) / 2 + float(E("WN_MX", "0.0")), lo[1], lo[2]])
    return mouth, mouth, R


def slot_geo(ctx):
    C = ctx.info["constants"]["objects"]["wallet"]["card_slot"]
    w = ctx.scene.obj("wallet")
    P, R = np.asarray(w.pos, float), np.asarray(w.R, float)
    lo, hi = np.asarray(C["lo"], float), np.asarray(C["hi"], float)
    mouth = P + R @ np.array([(lo[0] + hi[0]) / 2, lo[1], lo[2]])      # mouth centre on the slab top
    near = P + R @ np.array([(lo[0] + hi[0]) / 2, -0.047, lo[2]])      # the slab's near edge, same x
    return mouth, near, R


class YawCart(EP.CartPath):
    """CartPath that also turns the wrist about the vertical through the card's leading edge by minus the card's measured
    yaw (long side back along the slot), in step with the progress."""
    def start(self, ctx):
        c = ctx.scene.obj("card")
        R = np.asarray(c.R, float)
        yaw = math.atan2(R[1, 0], R[0, 0])
        yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
        piv = card_pt(ctx, (0.0, CH[1], 0.0))
        self.turn = (UP, -yaw * float(E("WC_YAWK", "1.0")), piv)
        print(f"WCSLOT carry yaw {math.degrees(yaw):.1f} deg", flush=True)
        return super().start(ctx)


def slot_steps(pfn):
    """Route B: the card's leading edge onto the 7 mm lip in front of the slot mouth (carry closed on the measured
    leading edge), let go, back out, then the thumb tip pushes the trailing edge in along the slot (+y) until home."""
    ey, ez = np.array([0.0, 1.0, 0.0]), UP
    lip_y = float(E("WC_LIPY", "0.4"))     # fraction of the lip from the slab's near edge to the mouth
    def lead(c):
        return card_pt(c, (0.0, CH[1], 0.0))
    def carry_wp(c):
        mouth, near, R = slot_geo(c)
        tgt = near + (mouth - near) * lip_y + np.array([float(E("WC_SX", "0.0")), 0.0, 0.0])
        bb = c.blackboard; bb["wc_lip"] = tgt
        return [tgt + ez * 0.045 - ey * 0.02, tgt + ez * 0.006, tgt + ez * float(E("WC_LZ", "0.0015"))]
    def thumb_tip(c):
        c.kin.sync(c.obs["mj_qpos"])
        return np.asarray(c.kin.fingertips("R")[0], float).copy()
    def out_wp(c):
        p = pfn(c)
        c.kin.sync(c.obs["mj_qpos"])
        w0 = np.asarray(c.kin.wrist("R").p, float)
        return [w0 - ez * float(E("WC_ODN", "0.02")), w0 - ez * float(E("WC_ODN", "0.02")) - ey * 0.05]
    def push_knots(c):
        te = card_pt(c, (0.0, -CH[1], 0.0))
        c.blackboard["wc_te"] = te
        print(f"WCSLOT te {np.round(te, 4).tolist()} lead {np.round(lead(c), 4).tolist()} lip {np.round(c.blackboard.get('wc_lip', te), 4).tolist()}", flush=True)
        hq = point_q("R")
        hg = FH.HandGeo(c, "R", hq)
        tip = hg.tip["index"]
        f_loc = FH.unit(tip - hg.knuckle)
        n_loc = FH.unit(hg.pad["index"] - tip)
        n_loc = FH.unit(n_loc - (n_loc @ f_loc) * f_loc)
        pt_ = math.radians(float(E("WC_PPITCH", "-40")))
        hd_ = math.radians(float(E("WC_PHEAD", "95")))
        f_w = np.array([-math.cos(hd_) * math.cos(pt_), math.sin(hd_) * math.cos(pt_), math.sin(pt_)])
        n_w = FH.unit(-UP - (-UP @ f_w) * f_w)
        Rw = FH.frame(f_loc, f_w, n_loc, n_w)
        ko = FH.keep_outs(c, "R", finger_table_m=0.0)
        out, seed, errs = [], None, []
        tps = [te - ey * 0.012 + ez * 0.03, te - ey * 0.006 + ez * float(E("WC_PZ0", "0.0045"))]
        d = float(E("WC_PUSH", "0.044"))
        tps += [te + ey * d + ez * 0.005]
        for p_ in tps:
            sol = FH.solve(c, "R", Pose(p_ - Rw @ tip, Rw), hq, ko, seed=seed)
            seed = FH.arm_q(sol, "R", hq)
            errs.append(round(float(sol.pos_err_m) * 1e3, 1))
            out.append(seed)
        c.kin.sync(c.obs["mj_qpos"])
        c.blackboard["wc_ptips"] = tps
        print("WCSLOT push errs_mm", errs, flush=True)
        return out
    def ptips(c):
        return [c.blackboard["wc_ptips"][2]]
    def idx_tip(c):
        c.kin.sync(c.obs["mj_qpos"])
        return np.asarray(c.kin.fingertips("R")[1], float).copy()
    def ppre_wp(c):
        te = card_pt(c, (0.0, -CH[1], 0.0))
        c.blackboard["wc_te"] = te
        print(f"WCSLOT te {np.round(te, 4).tolist()} lead {np.round(lead(c), 4).tolist()} lip {np.round(c.blackboard.get('wc_lip', te), 4).tolist()}", flush=True)
        return [te - ey * 0.018 + ez * 0.015, te - ey * 0.007 + ez * float(E("WC_PZ0", "0.004"))]
    def push_wp(c):
        te = c.blackboard["wc_te"]
        mouth, near, R = slot_geo(c)
        d = float(E("WC_PUSH", "0.046"))
        zf = near[2] + 0.003
        return [te + ey * (d * 0.5) + ez * (0.5 * (zf - te[2]) + 0.004), te + ey * (d - 0.004) + ez * (zf - te[2] + 0.002)]
    def lift_wp(c):
        c.kin.sync(c.obs["mj_qpos"])
        w0 = np.asarray(c.kin.wrist("R").p, float)
        return [w0 - ey * 0.03 + ez * 0.05]
    return [Step("R_carry", YawCart("R", carry_wp, T=float(E("WC_TCARRY", "2.2")), point=lead, hold_s=0.3, ki=6.0), lane="R", after="R_lift"),
            Step("R_open", EP.set_key("tc_fp_open"), lane="Rk", after="R_carry"),
            Step("R_out", EP.CartPath("R", out_wp, T=0.9), lane="R", after="R_open", when=EP.released("tc_fp")),
] + ([Step("R_ppre", FH.JointPath("R", lambda c: push_knots(c)[:2], T=1.3, hold_s=0.1, name="r_ppre"), lane="R", after="R_out"),
            Step("R_push", EP.CartPath("R", ptips, T=float(E("WC_TPUSH", "1.4")), point=idx_tip, hold_s=0.2, ki=4.0), lane="R", after="R_ppre")]
           if int(E("WC_PUSHON", "0")) else []) + [
        ] + (flat_push_steps("R_out") if int(E("WC_FLATPUSH", "1")) else []) + [
            Step("R_plift", EP.CartPath("R", lift_wp, T=0.6), lane="R", after=("R_fpush" if int(E("WC_FLATPUSH", "1")) else "R_push" if int(E("WC_PUSHON", "0")) else "R_out")),
            Step("R_home", FH.JointHome("R", T=1.6), lane="R", after="R_plift", overlap_s=0.1)]


def flat_hand_q():
    hq = point_q("R")
    fc = float(E("WC_FPC", "0.12"))
    for f_ in ("index", "middle", "ring", "little"):
        hq[f"R_{f_}_mcp_flex"], hq[f"R_{f_}_curl"] = fc, fc
    return hq


def flat_push_steps(after):
    """Route B: the card lies with its lead on the 7 mm lip and its trailing edge on the table; a flat hand (fingers extended,
    pointing +y, pads down) comes down behind the trailing edge and slides along the table top, the fingertips pushing the edge so the
    lead slides along the slab top into the slot (an edge push: no friction drive needed)."""
    ey, ez = np.array([0.0, 1.0, 0.0]), UP
    def mid_tip(c):
        c.kin.sync(c.obs["mj_qpos"])
        return np.asarray(c.kin.fingertips("R")[2], float).copy()
    def knots(c):
        te = card_pt(c, (0.0, -CH[1], 0.0))
        zt = float(FP.table_edge(c)[0][2])
        c.blackboard["wc_fte"] = te
        hq = flat_hand_q()
        hg = FH.HandGeo(c, "R", hq)
        tip = hg.tip["middle"]
        f_loc = FH.unit(tip - hg.knuckle)
        n_loc = FH.unit(hg.pad["middle"] - tip)
        n_loc = FH.unit(n_loc - (n_loc @ f_loc) * f_loc)
        pt_ = math.radians(float(E("WC_FPITCH", "-12")))
        hd_ = math.radians(float(E("WC_FHEAD", "90")))
        f_w = np.array([-math.cos(hd_) * math.cos(pt_), math.sin(hd_) * math.cos(pt_), math.sin(pt_)])
        n_w = FH.unit(-UP - (-UP @ f_w) * f_w)
        Rw = FH.frame(f_loc, f_w, n_loc, n_w)
        ko = FH.keep_outs(c, "R", finger_table_m=0.0)
        x0 = te[0] + float(E("WC_FX", "0.0"))
        zf = zt + float(E("WC_FZ", "0.007"))
        tps = [np.array([x0, te[1] - 0.035, zt + 0.03]), np.array([x0, te[1] - float(E("WC_FBACK", "0.008")), zf])]
        out, seed, errs = [], None, []
        for p_ in tps:
            sol = FH.solve(c, "R", Pose(p_ - Rw @ tip, Rw), hq, ko, seed=seed)
            seed = FH.arm_q(sol, "R", hq)
            errs.append(round(float(sol.pos_err_m) * 1e3, 1))
            out.append(seed)
        c.kin.sync(c.obs["mj_qpos"])
        c.blackboard["wc_fz"] = zf
        print(f"WCSLOT flat te {np.round(te, 4).tolist()} lead {np.round(card_pt(c, (0.0, CH[1], 0.0)), 4).tolist()} errs_mm {errs}", flush=True)
        return out
    def push_wp(c):
        te = c.blackboard["wc_fte"]
        p = np.array([te[0] + float(E("WC_FX", "0.0")), te[1] + float(E("WC_FPUSH", "0.036")), c.blackboard["wc_fz"]])
        return [p]
    return [Step("R_fpre", FH.JointPath("R", knots, T=float(E("WC_TFPRE", "1.4")), hold_s=0.1, name="r_fpre"), lane="R", after=after),
            Step("R_fpush", EP.CartPath("R", push_wp, T=float(E("WC_TFPUSH", "1.6")), point=mid_tip, hold_s=0.3, ki=4.0), lane="R", after="R_fpre")]


class LevelCart(EP.CartPath):
    """Route A carry: turn the hand about the card centre so the held card ends level (z up) with its long side along
    world x (yaw and the ~30 deg tip-pinch sag removed in one turn), in step with the progress; closed on the leading edge."""
    def start(self, ctx):
        c = ctx.scene.obj("card")
        Rc = np.asarray(c.R, float)
        xd = np.array([math.copysign(1.0, Rc[0, 0]), 0.0, 0.0])
        zd = np.array([0.0, 0.0, math.copysign(1.0, Rc[2, 2])])
        Rd = np.column_stack([xd, np.cross(zd, xd), zd])
        b = -math.radians(float(E("WC_PITCHB", "9.0"))) * xd[0]
        Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
        Rd = Rx @ Rd
        Rt = Rd @ Rc.T
        ang = math.acos(float(np.clip((np.trace(Rt) - 1) / 2, -1, 1)))
        ax = np.array([Rt[2, 1] - Rt[1, 2], Rt[0, 2] - Rt[2, 0], Rt[1, 0] - Rt[0, 1]])
        ax = ax / max(np.linalg.norm(ax), 1e-9)
        k = float(E("WC_LVK", "1.0"))
        self.turn = (ax, ang * k, card_pt(ctx, (0.0, 0.0, 0.0)))
        print(f"WCSLOT level turn {math.degrees(ang):.1f} deg axis {np.round(ax, 2).tolist()}", flush=True)
        return super().start(ctx)


def slotA_steps(pfn):
    """Route A: the slot mouth at the table's front edge; carry the card level, slide it in along the slot in the pinch (thumb under
    the card's trailing strip, below the slab), open, drop the hand away, then the index tip pushes the trailing edge home."""
    ey, ez = np.array([0.0, 1.0, 0.0]), UP
    D = float(E("WC_DIN", "0.028"))
    zc = float(E("WC_ZC", "0.0003"))
    def lead(c):
        return card_pt(c, (0.0, CH[1], 0.0))
    def te_pt(c):
        return card_pt(c, (0.0, -CH[1], 0.0))
    def carry_wp(c):
        mouth, near, R = slot_geo(c)
        m = mouth + np.array([float(E("WC_SX", "0.0")), 0.0, 0.0])
        c.blackboard["wc_mouth"] = m
        lip = m - ey * float(E("WC_LIPD", "0.004"))
        return [m - ey * 0.04 + ez * 0.02, lip + ez * float(E("WC_ZA", "0.005")), lip + ez * zc]
    def ins_wp(c):
        m, _, _ = slot_geo(c)
        m = m + np.array([float(E("WC_SX", "0.0")), 0.0, 0.0])
        print(f"WCSLOT ins mouth {np.round(m, 4).tolist()} lead {np.round(lead(c), 4).tolist()} te {np.round(te_pt(c), 4).tolist()}", flush=True)
        return [m + ey * D + ez * float(E("WC_ZI", "0.0003"))]
    def out_wp(c):
        c.kin.sync(c.obs["mj_qpos"])
        w0 = np.asarray(c.kin.wrist("R").p, float)
        return [w0 - ez * float(E("WC_ODN1", "0.012"))]
    def out2_wp(c):
        c.kin.sync(c.obs["mj_qpos"])
        w0 = np.asarray(c.kin.wrist("R").p, float)
        bk = float(E("WC_OBACK", "0.045"))
        return [w0 - ey * bk, w0 - ey * bk - ez * float(E("WC_ODN2", "0.015"))]
    def idx_tip(c):
        c.kin.sync(c.obs["mj_qpos"])
        return np.asarray(c.kin.fingertips("R")[1], float).copy()
    def ppre_wp(c):
        te = te_pt(c)
        c.blackboard["wc_te"] = te
        print(f"WCSLOT te {np.round(te, 4).tolist()} lead {np.round(lead(c), 4).tolist()} tip {np.round(idx_tip(c), 4).tolist()}", flush=True)
        return [te - ey * 0.03 + ez * float(E("WC_PZ1", "-0.004")), te - ey * 0.010 + ez * float(E("WC_PZ", "-0.002"))]
    def push_wp(c):
        te = c.blackboard["wc_te"]
        m = c.blackboard["wc_mouth"]
        pe = te + ey * float(E("WC_PUSH", "0.026"))
        pe[2] = m[2] + float(E("WC_PZE", "0.0004"))
        return [pe]
    def lift_wp(c):
        c.kin.sync(c.obs["mj_qpos"])
        w0 = np.asarray(c.kin.wrist("R").p, float)
        return [w0 - ey * 0.03 + ez * 0.03]
    st = [Step("R_carry", LevelCart("R", carry_wp, T=float(E("WC_TCARRY", "2.2")), point=lead, hold_s=0.3, ki=6.0), lane="R", after="R_lift"),
          Step("R_ins", EP.CartPath("R", ins_wp, T=float(E("WC_TINS", "1.2")), point=lead, hold_s=0.3, ki=4.0,
                                    turn=(np.array([1.0, 0, 0]), math.radians(float(E("WC_FLATT", "6.0"))), lead)), lane="R", after="R_carry"),
          Step("R_open", EP.set_key("tc_fp_open"), lane="Rk", after="R_ins"),
          Step("R_out1", EP.CartPath("R", out_wp, T=float(E("WC_TOUT1", "0.4")), hold_s=0.1), lane="R", after="R_open", when=EP.released("tc_fp")),
          Step("R_out", EP.CartPath("R", out2_wp, T=1.0), lane="R", after="R_out1")]
    last = "R_out"
    if int(E("WC_PUSHON", "1")):
        st += [Step("R_ppre", EP.CartPath("R", ppre_wp, T=1.0, point=idx_tip, hold_s=0.1, ki=4.0), lane="R", after="R_out"),
               Step("R_push", EP.CartPath("R", push_wp, T=float(E("WC_TPUSH", "1.0")), point=idx_tip, hold_s=0.2, ki=4.0), lane="R", after="R_ppre")]
        last = "R_push"
    st += [Step("R_plift", EP.CartPath("R", lift_wp, T=0.6), lane="R", after=last),
           Step("R_home", FH.JointHome("R", T=1.6), lane="R", after="R_plift", overlap_s=0.1)]
    return st


def slotC_steps(pfn):
    """Route C: CLOSED-LOOP card placement (tooltip.ToolTipServo on the MEASURED lead edge + card attitude = the wallet's frame),
    stand-off -> aligned at the mouth -> slide in D m while pinched (E3 fires in the pinch), open, drop the hand away (free air past the
    table edge), back out, home."""
    from _lib import tooltip as TT
    ey, ez = np.array([0.0, 1.0, 0.0]), UP
    D = float(E("WC_DIN", "0.010"))
    zg = float(E("WC_ZG", "0.0005"))
    def tip(c):
        o = c.scene.obj("card")
        return card_pt(c, (0.0, CH[1], 0.0)), np.asarray(o.R, float)
    def mk(off_y, off_z):
        def tgt(c):
            m, _, R = slot_geo(c)
            m = m + np.array([float(E("WC_SX", "0.0")), 0.0, 0.0])
            return m + ey * off_y + ez * off_z, R
        return tgt
    sv = lambda nm, tg, **kw: TT.ToolTipServo("R", tip, tg, nm, on_timeout="done", **kw)
    def out_wp(c):
        c.kin.sync(c.obs["mj_qpos"])
        w0 = np.asarray(c.kin.wrist("R").p, float)
        return [w0 + np.array([float(E("WC_OX1", "0.0")), 0.0, 0.0]) - ey * float(E("WC_OB1", "0.006")) - ez * float(E("WC_ODN1", "0.018"))]
    def out2_wp(c):
        c.kin.sync(c.obs["mj_qpos"])
        w0 = np.asarray(c.kin.wrist("R").p, float)
        bk = float(E("WC_OBACK", "0.03"))
        dn = float(E("WC_ODN2", "0.03"))
        sx = float(E("WC_OSX", "0.0"))
        if sx > 0:                                     # sideways exit along the card's trailing edge, then back + down
            return [w0 + np.array([sx, 0.0, 0.0]), w0 + np.array([sx, 0.0, 0.0]) - ey * bk - ez * dn]
        return [w0 - ez * dn, w0 - ey * bk - ez * (dn + 0.01)]
    st = [Step("R_sv1", sv("wc_sv1", mk(-float(E("WC_SB", "0.03")), float(E("WC_SZ", "0.012"))), tol=0.004, gain=4.0, v_max=float(E("WC_V1", "0.12")), timeout_s=4.0), lane="R", after="R_lift"),
          Step("R_sv2", sv("wc_sv2", mk(-0.006, zg), tol=0.0008, rot_tol_deg=float(E("WC_RTOL", "1.5")), hold_s=0.15, gain=3.0, v_max=0.04, timeout_s=float(E("WC_T2", "2.5"))), lane="R", after="R_sv1"),
          Step("R_sv3", sv("wc_sv3", mk(D, zg), tol=0.002, hold_s=0.2, gain=float(E("WC_G3", "2.5")), v_max=float(E("WC_V3", "0.03")), timeout_s=3.0), lane="R", after="R_sv2"),
          Step("R_open", EP.set_key("tc_fp_open"), lane="Rk", after="R_sv3"),
          Step("R_out1", EP.CartPath("R", out_wp, T=float(E("WC_TOUT1", "0.9")), hold_s=0.1), lane="R", after="R_open", **({} if int(E("WC_CONC", "0")) else dict(when=EP.released("tc_fp")))),
          Step("R_out", EP.CartPath("R", out2_wp, T=1.0), lane="R", after="R_out1")]
    last = "R_out"
    if int(E("WC_LPUSH", "0")):                        # approach 3: the LEFT index pushes the trailing edge while R stays parked
        def ltip(c):
            c.kin.sync(c.obs["mj_qpos"])
            return np.asarray(c.kin.fingertips("L")[1], float).copy(), np.eye(3)
        lx = float(E("WC_LX", "0.006"))                # push point: this far in from the card's left end
        def lpt(c, dy, dz):
            te = card_pt(c, (-CH[0] + lx, -CH[1], 0.0))
            return te + ey * dy + ez * dz
        def l_pre(c):
            return lpt(c, -0.03, 0.012), None
        def l_pre2(c):
            return lpt(c, -0.009, float(E("WC_LZ", "0.0"))), None
        def l_push(c):
            m, _, _ = slot_geo(c)
            p = lpt(c, 0.0, 0.0)
            if "wc_lp" not in c.blackboard:
                c.blackboard["wc_lp"] = p.copy()
                print(f"WCSLOT L push from {np.round(p, 4).tolist()} mouth {np.round(m, 4).tolist()}", flush=True)
            p0 = c.blackboard["wc_lp"]
            y = m[1] - 2 * CH[1] + float(E("WC_PIN", "0.040")) - 0.007
            return np.array([p0[0], y, m[2] + float(E("WC_LZE", "0.0"))]), None
        def l_back(c):
            c.kin.sync(c.obs["mj_qpos"])
            w0 = np.asarray(c.kin.wrist("L").p, float)
            return [w0 - ey * 0.05 + ez * 0.01]
        st = [x for x in st if x.name not in ("R_out", "R_home")]
        def l_out(c):
            c.kin.sync(c.obs["mj_qpos"])
            w0 = np.asarray(c.kin.wrist("L").p, float)
            return [w0 + np.array([0.03, -0.06, 0.06]), w0 + np.array([0.10, -0.06, 0.13])]
        st += [Step("L_out", EP.CartPath("L", l_out, T=float(E("WC_TLOUT", "1.0"))), lane="L", after=E("WC_LAFTER", "R_out1")),
               Step("L_pre", TT.ToolTipServo("L", ltip, l_pre, "wc_lpre", tol=0.004, gain=3.0, v_max=0.15, timeout_s=4.0, on_timeout="done"), lane="L", after="L_out"),
               Step("L_pre2", TT.ToolTipServo("L", ltip, l_pre2, "wc_lpre2", tol=0.002, gain=4.0, v_max=0.06, timeout_s=2.0, on_timeout="done"), lane="L", after="L_pre"),
               Step("L_push", TT.ToolTipServo("L", ltip, l_push, "wc_lpu", tol=0.002, hold_s=0.3, gain=3.0, v_max=0.04, timeout_s=3.0, on_timeout="done"), lane="L", after="L_pre2"),
               Step("L_back", EP.CartPath("L", l_back, T=0.7), lane="L", after="L_push"),
               Step("L_home", FH.JointHome("L", T=1.6), lane="L", after="L_back", overlap_s=0.1),
               Step("R_out", EP.CartPath("R", out2_wp, T=1.0), lane="R", after="L_push")]
        st += [Step("R_home", FH.JointHome("R", T=1.6), lane="R", after="R_out", overlap_s=0.1)]
        return st
    if int(E("WC_PUSHC", "1")):
        def itip(c):
            c.kin.sync(c.obs["mj_qpos"])
            return np.asarray(c.kin.fingertips("R")[1], float).copy(), np.eye(3)
        def te_now(c):
            return card_pt(c, (0.0, -CH[1], 0.0))
        def pre_t(c):
            te = te_now(c)
            if "wc_te0" not in c.blackboard:
                c.blackboard["wc_te0"] = te.copy()
                print(f"WCSLOT te {np.round(te, 4).tolist()} lead {np.round(card_pt(c, (0.0, CH[1], 0.0)), 4).tolist()} mouth {np.round(slot_geo(c)[0], 4).tolist()}", flush=True)
            return te - ey * float(E("WC_PB", "0.012")) + ez * float(E("WC_PZ", "-0.0015")), None
        def push_t(c):
            m, _, _ = slot_geo(c)
            te = c.blackboard["wc_te0"]
            y = m[1] - 2 * CH[1] + float(E("WC_PIN", "0.040"))       # the trailing edge's goal: lead PIN m past the mouth
            return np.array([te[0], y - 0.006, m[2] + float(E("WC_PZE", "-0.002"))]), None
        st += [Step("R_ppre", TT.ToolTipServo("R", itip, pre_t, "wc_pp", tol=0.003, gain=4.0, v_max=0.10, timeout_s=3.0, on_timeout="done"), lane="R", after="R_out"),
               Step("R_push", TT.ToolTipServo("R", itip, push_t, "wc_pu", tol=0.002, hold_s=0.2, gain=3.0, v_max=0.04, timeout_s=3.0, on_timeout="done"), lane="R", after="R_ppre")]
        last = "R_push"
    def back_wp(c):
        c.kin.sync(c.obs["mj_qpos"])
        w0 = np.asarray(c.kin.wrist("R").p, float)
        return [w0 - ez * 0.015, w0 - ez * 0.025 - ey * 0.05]
    st += [Step("R_pback", EP.CartPath("R", back_wp, T=0.9), lane="R", after=last),
           Step("R_home", FH.JointHome("R", T=1.6), lane="R", after="R_pback", overlap_s=0.1)]
    return st


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        st = [Step("log", Log(), lane="log")]
        if "open" in STAGES:
            def knots(c):
                bb = c.blackboard
                if "wc_open" not in bb:
                    try:
                        bb["wc_open"] = open_knots2(c)
                    except Exception:
                        import traceback; traceback.print_exc(); sys.stdout.flush(); raise
                return bb["wc_open"]
            def tip_pt(c):
                c.kin.sync(c.obs["mj_qpos"])
                return np.asarray(c.kin.fingertips("R")[1], float).copy()

            def tips(c, i0, i1):
                knots(c)
                return c.blackboard["wc_tips"][i0:i1]
            # joint path to the pre point (open loop), then closed on the measured index fingertip (the open
            # loop joint path ran the tip 5-7 mm right of and 3 mm under the plan, past the edge without a touch)
            st += [Step("R_oreach", FH.JointPath("R", lambda c: knots(c)[:4], T=float(E("WC_TREACH", "2.4")), name="r_reach"), lane="R"),
                   Step("R_ocatch", FH.JointPath("R", lambda c: knots(c)[4:5], T=0.8, hold_s=0.1, name="r_catch"), lane="R", after="R_oreach"),
                   Step("R_oopen", FH.JointPath("R", lambda c: knots(c)[5:-3], T=T_OPEN, hold_s=float(E("WC_HOLDO", "0.4")), name="r_open"), lane="R", after="R_ocatch"),
                   Step("R_oret", FH.JointPath("R", lambda c: knots(c)[-3:], T=float(E("WC_TRET", "1.6")), hold_s=0.05, name="r_oret"), lane="R", after="R_oopen"),
                   Step("R_ohome", FH.JointHome("R", T=1.4), lane="R", after="R_oret", overlap_s=0.1)]
        if int(E("WC_KEY", "0")) and "card" in STAGES:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import keystage as WK
            ks_ = WK.key_steps(slot_geo, CH, after=("R_ohome" if "open" in STAGES else None), home=(int(E("WN_NOHOME", "0")) == 0 or "notes" not in STAGES))
            if "notes" in STAGES:     # the same R key pinch takes the notes (a thin stack) into the left leaf's pocket
                if int(E("WN_FP", "0")):     # thumb-under PAD pinch on the overhang (pad patches carry a moment; the key pinch is a hinge)
                    from _lib import slidepick as SP
                    import json as _json
                    sp_, _ = SP.slide_pick_steps("R", "bills", after="R_khome", rake=False, lift=float(E("WN_FPLIFT", "0.05")), hold_s=float(E("WN_FPHOLD", "0.3")),
                                                 carry=tuple(float(v) for v in E("WN_FPCARRY", "0.15/-0.03/0.02").split("/")), end_hold_s=float(E("WN_FPEND", "1.0")),
                                                 F_goal=float(E("WN_FPF", "2.0")), trunk=False, **_json.loads(E("WN_FPKW", "{}")))
                    ks_ += sp_
                    if int(E("WN_FPINS", "0")):     # align the held notes to the leaf and slide the lead edge into the pocket
                        from _lib import edgepinch as EP_
                        def _lead(c):
                            o = c.scene.obj("bills")
                            return np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([0.0, CHN[1], 0.0005])
                        def _turn(c):
                            if "nturn" not in c.blackboard:
                                _, _, Rl = pocket_geo(c)
                                Rn = np.asarray(c.scene.obj("bills").R, float)
                                Re = Rl @ Rn.T
                                ang = math.acos(float(np.clip((np.trace(Re) - 1) / 2, -1, 1)))
                                ax = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
                                ax = ax / max(np.linalg.norm(ax), 1e-9)
                                c.blackboard["nturn"] = (ax, ang * float(E("WN_FPTURNK", "1.0")))
                                print(f"WNFP turn {math.degrees(ang):.1f} deg axis {np.round(ax, 2).tolist()} lead {np.round(_lead(c), 3).tolist()}", flush=True)
                            return c.blackboard["nturn"]
                        def _wp_al(c):
                            _turn(c)
                            m, _, Rl = pocket_geo(c)
                            zo = float(E("WN_FPZO", "0.00125"))
                            return [m + Rl[:, 1] * -0.04 + Rl[:, 2] * (zo + 0.01), m + Rl[:, 1] * -float(E("WN_FPPRE", "0.012")) + Rl[:, 2] * zo]
                        def _wp_in(c):
                            m, _, Rl = pocket_geo(c)
                            return [m + Rl[:, 1] * float(E("WN_FPDIN", "0.046")) + Rl[:, 2] * float(E("WN_FPZO", "0.00125"))]
                        class _Turn(tuple):
                            pass
                        def _mk_align():
                            sk = EP_.CartPath("R", _wp_al, T=float(E("WN_FPTAL", "2.2")), point=_lead, hold_s=0.3, name="r_nalign")
                            _s0 = sk.start
                            def _st(c, _s0=_s0, sk=sk):
                                ax, ang = _turn(c)
                                sk.turn = (ax, ang, _lead)
                                return _s0(c)
                            sk.start = _st
                            return sk
                        def _wp_up(c):
                            return [_lead(c) + np.array([0.0, float(E("WN_FPUPY", "0.0")), float(E("WN_FPUP", "0.03"))])]
                        def _mk_turn():
                            sk = EP_.CartPath("R", _wp_up, T=float(E("WN_FPTT", "1.8")), point=_lead, hold_s=0.3, name="r_nturn")
                            _s0 = sk.start
                            def _st(c, _s0=_s0, sk=sk):
                                ax, ang = _turn(c)
                                sk.turn = (ax, ang, _lead)
                                return _s0(c)
                            sk.start = _st
                            return sk
                        class _AttPath(EP_.CartPath):     # + closed-loop attitude: the commanded wrist turns by KA x (measured notes -> leaf error)
                            def step(self, ctx):
                                _, _, Rl = pocket_geo(ctx)
                                Rn = np.asarray(ctx.scene.obj("bills").R, float)
                                e = EP_.rotvec(Rl @ Rn.T)
                                n_ = float(np.linalg.norm(e))
                                if n_ > 1e-4:
                                    self.R0 = FH.rot_about(e / n_, min(n_, float(E("WN_FPKA", "1.5")) * ctx.dt * n_)) @ self.R0
                                if int(round(ctx.t / ctx.dt)) % 50 == 0:
                                    print(f"WNFP {self.name} t {ctx.t:.2f} att {math.degrees(n_):.1f} lead {np.round(_lead(ctx), 3).tolist()}", flush=True)
                                return super().step(ctx)
                        def _tts_steps():
                            from _lib import tooltip as TT
                            from hoigenbench.skills.context import Skill as _Sk, Status as _Stt
                            def _lp(c, v):
                                w = c.scene.obj("wallet_left")
                                return np.asarray(w.pos, float) + np.asarray(w.R, float) @ np.asarray(v, float)
                            def _tip(c):
                                return _lead(c), np.asarray(c.scene.obj("bills").R, float)
                            def _Rl(c):
                                Rl = np.asarray(c.scene.obj("wallet_left").R, float)
                                if not int(E("WN_TYAWF", "1")):
                                    pa0 = float(E("WN_TPITCH", "0"))     # the leaf-aligned target, then local yaw / roll / pitch (deg)
                                    return _ypr(Rl, float(E("WN_TYAWL", "0")), float(E("WN_TROLL", "0")), pa0)
                                Rn = np.asarray(c.scene.obj("bills").R, float)     # tilt-only target (the notes' yaw in the leaf plane is free)
                                zn, zl = Rn[:, 2], Rl[:, 2] * (1.0 if Rn[:, 2] @ Rl[:, 2] >= 0 else -1.0)
                                ax = np.cross(zn, zl); sn = float(np.linalg.norm(ax))
                                if sn < 1e-9:
                                    Rt = Rn
                                else:
                                    Rt = FH.rot_about(ax / sn, math.atan2(sn, float(zn @ zl))) @ Rn
                                pa = float(E("WN_TPITCH", "0"))     # opt-in: pitch the notes about the leaf x axis (deg; 0 = old)
                                return FH.rot_about(Rl[:, 0], math.radians(pa)) @ Rt if pa else Rt
                            def _Rleaf(c):
                                return np.asarray(c.scene.obj("wallet_left").R, float)
                            xm, zt, y0 = float(E("WN_TX", "-0.059")), float(E("WN_TZ", "-0.003")), float(E("WN_TPREY", "-0.050"))
                            def _app(c):
                                return _lp(c, [xm, y0 - float(E("WN_TAPY", "0.012")), zt + float(E("WN_TAPZ", "0.012"))]), _Rl(c)
                            def _pre(c):
                                return _lp(c, [xm, y0, zt]), _Rl(c)
                            def _ins(c):
                                t0 = c.blackboard.setdefault("wn_in_t0", c.t)
                                y = min(float(E("WN_TINY", "0.004")), y0 + float(E("WN_TINV", "0.015")) * (c.t - t0))
                                return _lp(c, [xm, y, zt]), _Rl(c)
                            class _Open(_Sk):
                                name = "wn_open"; claims = ()
                                def start(self, ctx):
                                    ctx.blackboard["slidepick_R_bills_fp_open"] = True
                                    print(f"WNTTS open t {ctx.t:.2f} leafF lead {np.round(1e3 * (_Rleaf(ctx).T @ (_lead(ctx) - np.asarray(ctx.scene.obj('wallet_left').pos, float))), 1).tolist()}", flush=True)
                                def step(self, ctx):
                                    return _Stt.DONE
                            def _slide(c):     # (opt-in WN_SLIDE): the drooped notes' lead enters the mouth; the wrist (attitude held) goes
                                # in along the leaf and DOWN so the gap flattens the notes in the pinch hinge (as the table did at the pick)
                                c.kin.sync(c.obs["mj_qpos"])
                                w0 = np.asarray(c.kin.wrist("R").p, float); Rl = _Rleaf(c)
                                a, b, a1 = float(E("WN_SLY", "0.030")), float(E("WN_SLZ", "0.010")), float(E("WN_SLY1", "0.008"))
                                print(f"WNSL start t {c.t:.2f} lead leafF {np.round(1e3 * (Rl.T @ (_lead(c) - np.asarray(c.scene.obj('wallet_left').pos, float))), 1).tolist()}", flush=True)
                                return [w0 + Rl[:, 1] * a1 - Rl[:, 2] * b * float(E("WN_SLZ1", "0.2")), w0 + Rl[:, 1] * a - Rl[:, 2] * b]
                            def _out(c):
                                c.kin.sync(c.obs["mj_qpos"])
                                w0 = np.asarray(c.kin.wrist("R").p, float)
                                Rl = _Rleaf(c)
                                d = -Rl[:, 1]; d = d - d[2] * np.array([0, 0, 1.0]); d = d / max(np.linalg.norm(d), 1e-9)
                                return [w0, w0 + d * float(E("WN_TOUT0", "0.015")) - np.array([0, 0, float(E("WN_TDIP", "0.010"))]),
                                        w0 + d * float(E("WN_TOUT1", "0.06")) + np.array([0, 0, float(E("WN_TRISE", "0.01"))])]
                            def _out_knots(c):     # (opt-in WN_BOG): the SAME back-out line as _out, as dense IK knots with the wrist
                                # attitude held and the upper arm / forearm kept clear of the trunk (armguard), so the elbow swivels away from the chest
                                from _lib import armguard as AG
                                from hoigenbench.skills.reach import commanded as _cmdq
                                bb = c.blackboard
                                if "wn_bog" in bb:
                                    return bb["wn_bog"]
                                wps = _out(c)
                                c.kin.sync(c.obs["mj_qpos"]); Rw = np.asarray(c.kin.wrist("R").R, float)
                                hn = list(FH.hand_names(c.info, "R")); hq = _cmdq(c, hn)
                                n = int(E("WN_BOGN", "8")); L = np.cumsum([0.0] + [np.linalg.norm(wps[i + 1] - wps[i]) for i in range(len(wps) - 1)])
                                pts = [np.interp(s_, L, [w[k] for w in wps]) for s_ in np.linspace(0, L[-1], n + 1)[1:] for k in range(3)]
                                pts = [np.array(pts[3 * i:3 * i + 3]) for i in range(n)]
                                ko0 = FH.keep_outs(c, "R")
                                ko = AG.with_guard(c, "R", ko0, margin=float(E("WN_BOGM", "0.010")), weight=float(E("WN_BOGW", "3.0")))
                                out, seed, seed0, rep = [], None, None, []
                                for p_ in pts:
                                    s0 = FH.solve(c, "R", Pose(p_, Rw), hq, ko0, seed=seed0, iters=200); seed0 = FH.arm_q(s0, "R"); g0 = AG.gaps(c, "R")
                                    sol = FH.solve(c, "R", Pose(p_, Rw), hq, ko, seed=seed, iters=int(E("WN_BOGI", "300"))); g = AG.gaps(c, "R")
                                    seed = FH.arm_q(sol, "R")
                                    rep.append((round(1e3 * float(sol.pos_err_m), 1), round(math.degrees(float(sol.rot_err_rad)), 1), round(g0["up_mm"], 1), round(g["up_mm"], 1), round(g["fa_mm"], 1)))
                                    out.append({k: v for k, v in seed.items() if k.startswith("R_") and k not in hn})
                                print(f"WNBOG plan t {c.t:.2f} (err mm, rot deg, up_mm unguarded, up_mm guarded, fa_mm) {rep}", flush=True)
                                print(f"WNBOG last {dict((k, round(math.degrees(v), 1)) for k, v in out[-1].items())}", flush=True)
                                bb["wn_bog"] = out
                                return out
                            def _app_knots(c):     # (opt-in WN_APPJ): the notes approach as guarded IK knots (armguard clearance + a wrist-flex
                                # comfort zone): the lead moves on a line to _app while the notes turn to the leaf attitude; replaces the arm-only servo
                                from _lib import armguard as AG
                                from hoigenbench.skills.reach import commanded as _cmdq
                                bb = c.blackboard
                                if "wn_appj" in bb:
                                    return bb["wn_appj"]
                                k = c.kin; k.sync(c.obs["mj_qpos"])
                                W = k.wrist("R"); pw, Rw = np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()
                                ld = np.asarray(_lead(c), float); Rn = np.asarray(c.scene.obj("bills").R, float)
                                p_t, R_t = _app(c)
                                Rrel = np.asarray(R_t, float) @ Rn.T
                                rv = EP_.rotvec(Rrel); ang = float(np.linalg.norm(rv)); ax = rv / max(ang, 1e-9)
                                hn = list(FH.hand_names(c.info, "R")); hq = _cmdq(c, hn)
                                ko = AG.with_guard(c, "R", FH.keep_outs(c, "R"), margin=float(E("WN_APPM", "0.015")), weight=float(E("WN_BOGW", "3.0")))
                                cf = {"zone_deg": {"wrist_flex": (float(E("WN_APPWF", "-50")), 40.0)}, "w": float(E("WN_APPCW", "3e-3"))}
                                n = int(E("WN_APPJN", "6")); out, seed, rep = [], None, []
                                for i in range(1, n + 1):
                                    u = i / n
                                    Ru = FH.rot_about(ax, u * ang) if ang > 1e-6 else np.eye(3)
                                    Ri = Ru @ Rw; pi = ld + u * (np.asarray(p_t, float) - ld) + Ru @ (pw - ld)
                                    sol = FH.solve(c, "R", Pose(pi, Ri), hq, ko, seed=seed, iters=int(E("WN_BOGI", "300")), comfort=cf); g = AG.gaps(c, "R")
                                    seed = FH.arm_q(sol, "R")
                                    q = {kk: v for kk, v in seed.items() if kk.startswith("R_") and kk not in hn}
                                    rep.append((round(1e3 * float(sol.pos_err_m), 1), round(math.degrees(float(sol.rot_err_rad)), 1), round(g["up_mm"], 1), round(math.degrees(q.get("R_wrist_flex", 0.0)), 1)))
                                    out.append(q)
                                print(f"WNAPPJ plan t {c.t:.2f} turn {math.degrees(ang):.1f} (err mm, rot deg, up_mm, wrist_flex) {rep}", flush=True)
                                bb["wn_appj"] = out
                                return out
                            def _swv_knots(c):     # (opt-in WN_BOGPRE): before the release, swivel the elbow off the chest with the
                                # COMMANDED wrist pose held (null-space move while the pinch still holds the notes)
                                from _lib import armguard as AG
                                from hoigenbench.skills.reach import commanded as _cmdq
                                k = c.kin; k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
                                W = k.wrist("R"); pw, Rw = np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()
                                hn = list(FH.hand_names(c.info, "R")); hq = _cmdq(c, hn)
                                ko = AG.with_guard(c, "R", FH.keep_outs(c, "R"), margin=float(E("WN_BOGM", "0.010")), weight=float(E("WN_BOGW", "3.0")))
                                cf = ({"zone_deg": {"wrist_flex": (float(E("WN_BOGWF", "-50")), 40.0)}, "w": float(E("WN_BOGCW", "3e-3"))} if int(E("WN_BOGCF", "0")) else None)
                                sol = FH.solve(c, "R", Pose(pw, Rw), hq, ko, iters=int(E("WN_BOGI", "300")), comfort=cf); g = AG.gaps(c, "R")
                                q = {kk: v for kk, v in FH.arm_q(sol, "R").items() if kk.startswith("R_") and kk not in hn}
                                print(f"WNBOG swivel t {c.t:.2f} err {1e3 * float(sol.pos_err_m):.1f} mm rot {math.degrees(float(sol.rot_err_rad)):.1f} up_mm {g['up_mm']:.1f} q {dict((kk, round(math.degrees(v), 1)) for kk, v in q.items())}", flush=True)
                                return [q]
                            def _push_steps():     # the pinch can take the lead only ~24 mm in (the thumb under the notes meets the leaf's near edge):
                                # after the release, the index fingertip pushes the notes' trailing edge along the leaf (+y) the rest of the way.
                                def _pk(c, key="wn_pk", meas=False):     # meas=True (opt-in WN_PREPLAN): the press from the MEASURED trailing edge
                                    bb = c.blackboard
                                    if key in bb:
                                        return bb[key]
                                    c.kin.sync(c.obs["mj_qpos"])
                                    hq = point_q("R")
                                    hq.update({"R_index_mcp_flex": float(E("WN_PIMCP", "0.15")), "R_index_curl": float(E("WN_PICURL", "0.15"))})
                                    hg = FH.HandGeo(c, "R", hq)
                                    tip, kn = hg.tip["index"], hg.knuckle
                                    f_loc = FH.unit(tip - kn)
                                    n_loc = FH.unit(hg.pad["index"] - tip); n_loc = FH.unit(n_loc - (n_loc @ f_loc) * f_loc)
                                    Rl = _Rleaf(c); o = c.scene.obj("bills")
                                    tr = np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([0.0, -CHN[1], 0.0005 + float(E("WN_PZ", "0.0"))])
                                    if int(E("WN_PZFLAT", "0")):     # the trailing edge at the flat notes' height (the released notes may tilt up)
                                        wl_ = np.asarray(c.scene.obj("wallet_left").pos, float); tl_ = Rl.T @ (tr - wl_); tl_[2] = float(E("WN_PZF", "-0.003")); tr = wl_ + Rl @ tl_
                                    pt = float(E("WN_PPITCH", "10"))
                                    f_w = FH.unit(Rl[:, 1] * math.cos(math.radians(pt)) - Rl[:, 2] * math.sin(math.radians(pt)))
                                    n_w = FH.unit(-Rl[:, 2] - (-Rl[:, 2] @ f_w) * f_w)
                                    Rw = FH.frame(f_loc, f_w, n_loc, n_w)
                                    tipr = float(E("WN_PTIPR", "0.007"))
                                    ey = Rl[:, 1]
                                    ko = FH.keep_outs(c, "R", finger_table_m=0.0)
                                    p2 = tr - ey * tipr + ey * float(E("WN_PPUSH", "0.024"))
                                    lz = Rl[:, 2]
                                    tre = p2 + ey * tipr - ey * float(E("WN_PLAG", "0.004"))     # the trailing edge after the push (the tip lags ~4 mm)
                                    if meas:
                                        tre = tr
                                    p4 = tre + ey * float(E("WN_PIN", "0.007")) + lz * (0.0005 + tipr - float(E("WN_PPEN", "0.003")))
                                    pts = [tr - ey * (tipr + 0.025) - lz * 0.012, tr - ey * (tipr + 0.004), p2, p2 + lz * 0.009, p4 + lz * 0.006, p4, p4 + lz * 0.014]
                                    out, seed, errs = [], None, []
                                    for p_ in pts:
                                        sol = FH.solve(c, "R", Pose(p_ - Rw @ tip, Rw), hq, ko, seed=seed)
                                        seed = FH.arm_q(sol, "R", hq)
                                        errs.append(round(float(sol.pos_err_m) * 1e3, 1)); out.append(seed)
                                    print(f"WNPUSH plan t {c.t:.2f} trail leafF {np.round(1e3 * (Rl.T @ (tr - np.asarray(c.scene.obj('wallet_left').pos, float))), 1).tolist()} errs {errs}", flush=True)
                                    bb[key] = out
                                    return out
                                return [Step("R_npre2", FH.JointPath("R", lambda c: _pk(c)[:2], T=float(E("WN_TPRE2", "1.2")), hold_s=0.05, name="r_npre2"), lane="R", after="R_nout"),
                                        Step("R_npush", FH.JointPath("R", lambda c: _pk(c)[2:3], T=float(E("WN_TPSH", "1.4")), hold_s=0.1, name="r_npush"), lane="R", after="R_npre2"),
                                        Step("R_nprs", FH.JointPath("R", ((lambda c: _pk(c, "wn_pk2", True)[3:6]) if int(E("WN_PREPLAN", "0")) else (lambda c: _pk(c)[3:6])), T=float(E("WN_TPRS", "1.2")), hold_s=float(E("WN_PHOLD", "0.4")), name="r_nprs"), lane="R", after="R_npush"),
                                        Step("R_npback", FH.JointPath("R", lambda c: _pk(c)[6:7] + _pk(c)[0:1], T=1.0, hold_s=0.0, name="r_npback"), lane="R", after="R_nprs")]
                            kw = dict(gain=float(E("WN_TG", "4.0")), w_rot=float(E("WN_TWR", "0.3")), on_timeout="done")
                            return [] + ([Step("R_nswv0", FH.JointPath("R", _swv_knots, T=float(E("WN_BOGPT0", "1.0")), hold_s=0.1, name="r_nswv0", claims=("R_arm",)), lane="R", after="R_nturn")] if int(E("WN_BOGPRE0", "0")) else []) + [
                                    Step("R_napp", (FH.JointPath("R", _app_knots, T=float(E("WN_APPJT", "2.6")), hold_s=0.1, name="r_napp", claims=("R_arm",)) if int(E("WN_APPJ", "0")) else TT.ToolTipServo("R", _tip, _app, "wnapp", tol=0.004, rot_tol_deg=5.0, v_max=float(E("WN_TV1", "0.08")), timeout_s=4.0, name="r_napp", **kw)), lane="R", after=("R_nswv0" if int(E("WN_BOGPRE0", "0")) else "R_nturn")),
                                    Step("R_npre", TT.ToolTipServo("R", _tip, _pre, "wnpre", tol=float(E("WN_TTOL", "0.0012")), rot_tol_deg=3.0, v_max=0.03, timeout_s=3.0, name="r_npre", **kw), lane="R", after="R_napp"),
                                    Step("R_nin", (EP_.CartPath("R", _slide, T=float(E("WN_SLT", "2.6")), hold_s=float(E("WN_SLH", "0.2")), name="r_nslide") if int(E("WN_SLIDE", "0")) else
                                                   TT.ToolTipServo("R", _tip, _ins, "wnin", tol=0.0015, rot_tol_deg=None, v_max=0.04, timeout_s=float(E("WN_TINT", "6.0")), name="r_nin", **kw)), lane="R", after="R_npre"),
                                    ] + ([Step("R_nswv", FH.JointPath("R", _swv_knots, T=float(E("WN_BOGPT", "1.0")), hold_s=0.1, name="r_nswv", claims=("R_arm",)), lane="R", after="R_nin")] if int(E("WN_BOGPRE", "0")) else []) + [
                                    Step("R_nopen", _Open(), lane="Rf", after=("R_nswv" if int(E("WN_BOGPRE", "0")) else "R_nin")),
                                    Step("R_nout", (FH.JointPath("R", _out_knots, T=float(E("WN_TTOUT", "1.6")), hold_s=0.05, name="r_nout", claims=("R_arm",)) if int(E("WN_BOG", "0")) else EP_.CartPath("R", _out, T=float(E("WN_TTOUT", "1.6")), hold_s=0.05, name="r_nout")), lane="R", after="R_nopen"),
                                    ] + (_push_steps() if int(E("WN_TPUSH", "0")) else []) + [
                                    ] + ([Step("R_cpre", FH.JointPath("R", lambda c: close_knots(c)[:2], T=float(E("WN_CTPRE", "1.4")), hold_s=0.05, name="r_cpre"), lane="R", after="R_npback"),
                                          Step("R_cclose", FH.JointPath("R", lambda c: close_knots(c)[2:-2], T=float(E("WN_CT", "3.2")), hold_s=float(E("WN_CHOLD", "0.4")), name="r_cclose"), lane="R", after="R_cpre"),
                                          Step("R_coff", FH.JointPath("R", lambda c: close_knots(c)[-2:], T=1.2, hold_s=0.0, name="r_coff"), lane="R", after="R_cclose"),
                                          ] + ([Step("R_ctmon", _TipMon(9.0), lane="Rmon", after="R_npback")] if int(E("WN_TIPMON", "0")) else []) + [
                                          Step("R_nhome", FH.JointHome("R", T=1.6), lane="R", after="R_coff", overlap_s=0.1)] if int(E("WN_CLOSE", "0")) else [
                                    Step("R_nhome", FH.JointHome("R", T=1.6), lane="R", after=("R_npback" if int(E("WN_TPUSH", "0")) else "R_nout"), overlap_s=0.1)])
                        if int(E("WN_FPGATE", "0")):     # diagnostic: full-arm IK of the leaf-aligned pre-insert wrist pose
                            from hoigenbench.skills.context import Skill as _Sk, Status as _Stt
                            class _Gate(_Sk):
                                name = "r_ngate"; claims = ()
                                def start(self, ctx):
                                    try:
                                        self._start(ctx)
                                    except Exception:
                                        import traceback; print("WNGATE ERR " + traceback.format_exc().replace(chr(10), " | ")[-900:], flush=True)
                                def _start(self, ctx):
                                    ctx.kin.sync(ctx.obs["mj_qpos"])
                                    W = ctx.kin.wrist("R"); pw, Rw = np.asarray(W.p, float), np.asarray(W.R, float)
                                    _, _, Rl = pocket_geo(ctx); m = pocket_geo(ctx)[0]
                                    Rn = np.asarray(ctx.scene.obj("bills").R, float); Re = Rl @ Rn.T; ld = _lead(ctx)
                                    from hoigenbench.skills.reach import commanded as _cmdq; qh = _cmdq(ctx, FH.hand_names(ctx.info, "R"))
                                    ko = FH.keep_outs(ctx, "R")
                                    from _lib import armguard as AG
                                    for dy in [float(v) for v in E("WN_GDY", "0").split("/")]:
                                      for nm, pre in (("pre12", -0.012 + dy), ("in30", 0.03 + dy)):
                                        for fr in [float(v) for v in E("WN_GFR", "1.0/0.75/0.5").split("/")]:
                                            Rf = FH.rot_about(*(lambda v: (v / max(np.linalg.norm(v), 1e-9), np.linalg.norm(v) * fr))(EP_.rotvec(Re)))
                                            if fr < 0:     # fr = -pitch: yaw-aligned leaf attitude pitched by fr deg about the leaf x axis
                                                Rf = FH.rot_about(Rl[:, 0], math.radians(fr)) @ Rl @ Rn.T
                                            if fr > 100:     # fr = 1000 + k: WN_GYP[k] = "yaw:roll:pitch" (local deg)
                                                ya_, ro_, pa_ = [float(v) for v in E("WN_GYP", "0:0:0").split("/")[int(fr) - 1000].split(":")]
                                                Rf = _ypr(Rl, ya_, ro_, pa_) @ Rn.T
                                            tgt = m + Rl[:, 1] * pre + Rl[:, 2] * 0.00125
                                            P = Pose(tgt + Rf @ (pw - ld), Rf @ Rw)
                                            for tr in (False,):
                                              for gm in ([None] + ([0.015] if int(E("WN_GGUARD", "1")) else [])):
                                                ko_ = ko if gm is None else AG.with_guard(ctx, "R", ko, margin=gm, weight=3.0)
                                                sg = FH.solve(ctx, "R", P, qh, ko_, trunk=tr, iters=500, restarts=True); g = AG.gaps(ctx, "R")
                                                aq = FH.arm_q(sg, "R")
                                                jj = {k[2:]: round(math.degrees(v), 1) for k, v in aq.items() if k in ("R_wrist_flex", "R_wrist_dev", "R_forearm_pron", "R_elbow_flex", "R_shoulder_abd", "R_shoulder_rot")}
                                                print(f"WNGATE dy {dy:.3f} {nm} turn {fr:.2f} guard {gm} err {1e3 * sg.pos_err_m:.1f} mm rot {math.degrees(sg.rot_err_rad):.1f} up_mm {g['up_mm']:.1f} {jj}", flush=True)
                                def step(self, ctx):
                                    return _Stt.DONE
                            ks_ += [Step("R_ngate", _Gate(), lane="Rg", after="slidepick_R_bills_carry")]
                        if int(E("WN_FPATT", "0")):
                            ks_ += [Step("R_nturn", _AttPath("R", _wp_up, T=float(E("WN_FPTT", "2.5")), point=_lead, hold_s=0.5, name="r_nturn", w_rot=float(E("WN_FPWROT", "0.5"))), lane="R", after="slidepick_R_bills_carry")]
                            if int(E("WN_TTS", "0")):     # closed-loop servo of the MEASURED lead edge + attitude (tooltip.ToolTipServo), release, out, home
                                ks_ += _tts_steps()
                            else:
                              ks_ += [
                                    Step("R_nalign", _AttPath("R", _wp_al, T=float(E("WN_FPTAL", "2.2")), point=_lead, hold_s=float(E("WN_FPHAL", "0.3")), settle_tol=float(E("WN_FPSET", "0.002")), name="r_nalign", w_rot=float(E("WN_FPWROT", "0.5"))), lane="R", after="R_nturn"),
                                    Step("R_nins", _AttPath("R", _wp_in, T=float(E("WN_FPTIN", "2.5")), point=_lead, hold_s=0.4, name="r_nins", w_rot=float(E("WN_FPWROT", "0.5"))), lane="R", after="R_nalign")]
                        sep = int(E("WN_FPSEP", "0"))
                        if int(E("WN_FPATT", "0")):
                            pass
                        else:
                          ks_ += [] if False else []
                        ks_ += [] if int(E("WN_FPATT", "0")) else ([Step("R_nturn", _mk_turn(), lane="R", after="slidepick_R_bills_carry"),
                                 Step("R_nalign", EP_.CartPath("R", _wp_al, T=float(E("WN_FPTAL", "2.2")), point=_lead, hold_s=0.3, name="r_nalign"), lane="R", after="R_nturn")]
                                if sep else [Step("R_nalign", _mk_align(), lane="R", after="slidepick_R_bills_carry")]) + [

                                Step("R_nins", EP_.CartPath("R", _wp_in, T=float(E("WN_FPTIN", "2.5")), point=_lead, hold_s=0.4, name="r_nins"), lane="R", after="R_nalign")]
                else:
                    ks_ += WK.key_steps(pocket_geo, CHN, after=("R_kout2" if int(E("WN_NOHOME", "0")) else "R_khome"), obj="bills", T=0.001, pfx="R_n", key="n", pe="WN_")
            if int(E("WK_PUSH", "0")):     # release in the slot, back off, flat-hand fingertip push on the trailing edge
                ks_ = [s_ for s_ in ks_ if s_.name not in ("R_kout2", "R_khome")]
                def back_wp(c):
                    c.kin.sync(c.obs["mj_qpos"])
                    w0 = np.asarray(c.kin.wrist("R").p, float)
                    return [w0 + np.array([0.0, -float(E("WK_BKY", "0.06")), -float(E("WK_BKZ", "0.015"))])]
                def ret_wp(c):
                    c.kin.sync(c.obs["mj_qpos"])
                    w0 = np.asarray(c.kin.wrist("R").p, float)
                    return [w0 + np.array([0.0, -0.01, 0.02]), w0 + np.array([0.0, -0.08, 0.03])]
                ks_ += [Step("R_kback", EP.CartPath("R", back_wp, T=0.8, hold_s=0.05), lane="R", after="R_kout1")]
                ks_ += flat_push_steps("R_kback")
                ks_ += [Step("R_pret", EP.CartPath("R", ret_wp, T=1.0), lane="R", after="R_fpush"),
                        Step("R_khome", FH.JointHome("R", T=1.6), lane="R", after="R_pret", overlap_s=0.1)]
            st += ks_
        elif "card" in STAGES:
            from _lib import thinsheet as TS
            kw = dict(lift=float(E("WC_LIFT", 0.06)), hold_s=float(E("WC_HOLD", 0.8)), F_goal=3.0, from_above=False, set_back=False,
                      pinch_kw=dict(g_thumb=0.014, g_fing=float(E("WC_GF", "0.022")), **({"tilts": tuple(float(v) for v in E("WC_TILTS").split("/"))} if E("WC_TILTS") else {}), **({"headings": tuple(float(v) for v in E("WC_HDS").split("/"))} if E("WC_HDS") else {})), T_slide=0.9, T_reach=1.8, T_lift=1.0, inset_frac=float(E("WC_INSF", "0.6")))
            sR, pfn = TS.edge_pick_steps("R", "card", key="tc", after=("R_ohome" if "open" in STAGES else None), **kw)
            wrel2 = float(E("WC_WREL2", "0.0"))
            if wrel2 > 0:                      # FlatHold resets w_release = w_open in its start: override AFTER it
                for s_ in sR:
                    sk = getattr(s_, "skill", None)
                    if sk is not None and hasattr(sk, "w_release") and hasattr(sk, "start"):
                        def _wrap(sk=sk, f0=sk.start):
                            def st_(ctx):
                                r = f0(ctx)
                                print("WCPLAN w_open", round(sk.w_open, 4), "-> w_release", wrel2, flush=True)
                                sk.w_release = wrel2
                                return r
                            return st_
                        sk.start = _wrap()
            wrel = float(E("WC_WREL", "0.0"))
            if wrel > 0:
                for s_ in sR:
                    sk = getattr(s_, "skill", None)
                    if sk is not None and hasattr(sk, "w_release"):
                        sk.w_release = wrel
                        print("WCPLAN w_release", wrel, getattr(s_, "name", "?"), flush=True)
            st += list(sR)
            if "slot" in STAGES:
                st += (slotC_steps(pfn) if int(E("WC_ROUTEC", "1")) else slotA_steps(pfn) if int(E("WC_ROUTEA", "0")) else slot_steps(pfn))
        return Plan(*st)
