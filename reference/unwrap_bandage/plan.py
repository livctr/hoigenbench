"""Reference plan: unwrap_bandage v5 (ADL-060). 2026-12-11: + E6 / E7 (E6TBL, code at the end): L lays the strip on the table (tab side down, pinch
kept), R carries tab_2 6 cm aside and sheds it, R pins the strip's pad with an index JointPress (2-3 N), L pulls tab_1 along the strip's -x axis
(the strip slips out of L's pinch, L holds tab_1 alone), L drops tab_1 8 cm away, both JointHome. 80.17 E1-E7.
Earlier (2026-12-11): E1-E5 on the jam-free v5: flap +
wrapper take-out, behind-the-back-sheet L hold + wrapper turn, index hook of the 11 mm pull edge (seal peels,
fold ~20 deg), tip-out (L tips the opened wrapper, the strip slides into R's cupped palm, R closes a fist), sensed
thumb press (ThumbPress: thumb pad down the distance gradient to the strip until >= 1 N, cap 3 N). E5: L lets the wrapper go, pad-pinches tab_1's 2 mm outer edge (padpinch.plan, least IK error), presses, pulls it 40 mm off along the strip. E6 / E7 not built (tab_2 out of L's reach).
Knobs: BAKED below (env overrides for DEV only).
Older header (kept): Reference plan: unwrap_bandage (ADL-060), 2026-11-24; 2026-11-30: the take-out made real
(E3 v3: the wrapper wholly out of the box): straight lift along the wrapper's axis 12 cm (was 6: the wrapper hit the front
wall when carried toward the body and dropped), carried to HOLD_C, then squeezed (the tips had slid to its top edge,
0.2 N < the rubric's 0.5 N contact) and held for the two-hand work (E4+ not built).
The stage-T code (pour the wrapper out into the right palm, UB_STAGE=tip) is a dead end kept for the record.

Chain: the right index fingertip lifts the box's flap by its 3 mm lip and pushes it past vertical (it stays on its fold
friction); the right hand takes the wrapper by its free top end in a tip pinch (thumb in front, index + middle behind);
[next stages: see the stage code below]. Reads only info (constants), obs (object poses, contacts, logged extra) and ctx.kin.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import commanded  # noqa: E402

from _lib import finehand as FH  # noqa: E402
from _lib import flatpick as FK  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import palmpress as PM  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])
D = math.radians


# (2026-12-11): every DEV knob of the official run pinned here (env still overrides, for DEV only).
BAKED = {"UB_E4ATK": "2.0", "UB_E4AZ": "0.009", "UB_THEAD": "-40", "UB_TTILT": "35", "UB_TTAZ": "-53", "UB_E4AKO": "0", "UB_E4AHH": "1", "UB_E4ARS": "[0]", "UB_E4AAS": "[-0.015]", "UB_E4": "1", "UB_HC": "[0.045, 0.11, 0.90]", "UB_E4BKO": "0", "UB_E4D": "1", "UB_E4CMODE": "hook", "UB_E4CCU": "0.6", "UB_E4CMC": "0.3", "UB_E4CAL": "[0,15,30]", "UB_E4CB": "-45", "UB_E4CE": "45", "UB_E4CT": "4.0", "UB_E4CSK": "0.004", "UB_E4CHS": "1.5", "UB_K13FULL": "1", "UB_FULL": "1", "UB_FLMODE": "hook", "UB_E4CTH_Q": "{\"thumb_cmc_abd\":0.0,\"thumb_cmc_flex\":0.3,\"thumb_mcp_flex\":0.9,\"thumb_ip_flex\":0.9}", "UB_WL": "0.082", "UB_PKD": "0.010", "UB_PKL": "0.15", "UB_E4CHH": "1", "UB_E4CTH": "40", "UB_E4ADN": "[\"+z_w\"]", "UB_E4DS": "1", "UB_E4DSAL": "[0,30,60,90,270,300,330]", "UB_LMOVE": "[[0.05,0,0.03],45,0,-40]", "UB_E4DSA": "0.7", "UB_E4DSB": "0.7", "UB_E4DSD": "0.010", "UB_E4DSO": "0.045", "UB_E4AROLL": "13", "UB_E4CLD": "0.002", "UB_TIPOUT": "1", "UB_PKO": "0.008", "UB_TOX2": "-0.6", "UB_TOTILT": "30", "UB_TOSHUT": "[1.5,2.2]", "UB_TOTP": "1", "UB_TPBO": "1.0", "UB_TPC": "3", "UB_TPT": "5", "UB_E5": "1", "UB_E5T0": "52", "UB_E5PHS": "15"}

# (2026-12-11): E6 table pin (UB_E6TBL): L lays the strip on the table, R pins its pad (index JointPress), L pulls tab_1 off.
BAKED.update({"UB_E6TBL": "1", "UB_E6W0": "0", "UB_E6GP": "1.8", "UB_NKPSK": "0.10", "UB_NKLF": "[0.75,0.6,0.5]", "UB_NKLE": "15",
              "UB_NKPL": "0.07", "UB_NKPLZ": "0.02", "UB_NKRS": "[0.06,0,0]", "UB_NKLY": "[45]", "UB_NKLD": "[[-0.05,-0.02],[-0.05,0]]"})

def E(k, d):
    return os.environ.get(k, BAKED.get(k, d))       # DEV knobs (unset in the official run: BAKED values)


STAGE = E("UB_STAGE", "pick")
# box geometry (s8_bandage.py KIT, read from info where published): 66 x 45 x 96 mm, flap 48 mm on the top back edge
BX, BY, BH, LIP, FLAP = 0.066, 0.045, float(E("UB_BOXH", "0.096")), 0.003, 0.048
EFF = lambda s: {f"{s}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
POINT = lambda s: {**{f"{s}_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", 1.35), ("curl", 1.3), ("mcp_abd", 0.0))},
                   f"{s}_index_mcp_flex": 0.12, f"{s}_index_curl": 0.08, f"{s}_index_mcp_abd": 0.0,
                   f"{s}_thumb_cmc_flex": 0.1, f"{s}_thumb_cmc_abd": 0.45, f"{s}_thumb_cmc_opp": 0.2, f"{s}_thumb_mcp_flex": 0.2, f"{s}_thumb_ip_flex": 0.2}
# the thumb stays out to the side while pointing (laid over the curled fingers it was trapped when they opened)
FLAT = lambda s: {**{f"{s}_{f}_{j}": v for f in ("index", "middle", "ring", "little") for j, v in (("mcp_flex", 0.25), ("curl", 0.25), ("mcp_abd", 0.0))},
                  f"{s}_thumb_cmc_flex": 0.1, f"{s}_thumb_cmc_abd": 0.45, f"{s}_thumb_cmc_opp": 0.2, f"{s}_thumb_mcp_flex": 0.2, f"{s}_thumb_ip_flex": 0.2}


def done(ctx, name):
    return ctx.blackboard.get("steps", {}).get(name) in ("done", "skipped")


def ctx_started(ctx, name, frac_s=1.2):
    """True once step `name` has been active for frac_s (or is done)."""
    st = ctx.blackboard.get("steps", {}).get(name)
    if st == "active":
        t0 = ctx.blackboard.setdefault("_t_" + name, ctx.t)
        return ctx.t - t0 >= frac_s
    return st in ("done", "skipped")


def tb(fn):
    def w(ctx, *a):
        try:
            return fn(ctx, *a)
        except Exception:
            import traceback
            traceback.print_exc(file=sys.stdout)
            sys.stdout.flush()
            raise
    return w


def errs(ch):
    return [round(1e3 * float(getattr(c[1], "pos_err_true_m", c[1].pos_err_m)), 1) for c in ch]


def tip_geo(ctx, side, hq, digit="index"):
    """(end-sphere centre, distal axis, radius) of a digit's distal capsule in the wrist frame at hand posture hq."""
    import mujoco
    k = ctx.kin
    bid = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_BODY, FK.SN[side] + FK.DIST[digit])
    g = [g for g in range(k.m.ngeom) if k.m.geom_bodyid[g] == bid and k.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE][0]
    r, hl = float(k.m.geom_size[g][0]), float(k.m.geom_size[g][1])
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(hq)
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    p, z, o = np.asarray(k.d.geom_xpos[g], float), np.asarray(k.d.geom_xmat[g], float).reshape(3, 3)[:, 2], np.asarray(k.d.xpos[bid], float)
    ax = z if float((p - o) @ z) > 0 else -z
    out = W.R.T @ (p + hl * ax - W.p), W.R.T @ ax, r
    k.sync(ctx.obs["mj_qpos"])
    return out


def tip_now(ctx, side, digit="index"):
    """Measured end-sphere centre of a digit (world)."""
    import mujoco
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.mj.mj_kinematics(k.m, k.d)
    bid = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_BODY, FK.SN[side] + FK.DIST[digit])
    g = [g for g in range(k.m.ngeom) if k.m.geom_bodyid[g] == bid and k.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE][0]
    hl = float(k.m.geom_size[g][1])
    p, z, o = np.asarray(k.d.geom_xpos[g], float), np.asarray(k.d.geom_xmat[g], float).reshape(3, 3)[:, 2], np.asarray(k.d.xpos[bid], float)
    ax = z if float((p - o) @ z) > 0 else -z
    return p + hl * ax


def flap_q_w(ctx):
    """The wrapper's front-sheet fold angle (deg), from the kin copy's joint (DEV monitor only)."""
    import mujoco
    k = ctx.kin
    j = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_JOINT, "wrapper_fold")
    if j < 0:
        return float("nan")
    return math.degrees(float(np.asarray(ctx.obs["mj_qpos"])[k.m.jnt_qposadr[j]]))


def flap_q(ctx):
    return float(np.asarray(ctx.obs["extra"]["box_flap_q"]).ravel()[0]) if "extra" in ctx.obs else float(ctx.obs.get("box_flap_q", 0.0))


# ---------------------------------------------------------------- stage A: the flap
FL_YAW = float(E("UB_FYAW", "25"))        # finger heading, deg toward -x from +y
FL_PIT = float(E("UB_FPIT", "30"))        # finger pitched down, deg
FL_ROLL = float(E("UB_FROLL", "0"))       # palm normal rolled from straight down about the finger, deg
FL_END = float(E("UB_FEND", "125"))       # flap angle at the end of the push, deg
FL_T = float(E("UB_FT", "3.2"))
FL_UND = float(E("UB_FUND", "0.0025"))    # tip sphere under the lip (m)
FL_FB = float(E("UB_FFB", "1.0"))
FL_BIAS = json.loads(E("UB_FBIAS", "[0, 0, 0]"))   # measured open-loop tip offset, fed forward (m)


R_OFF = json.loads(E("UB_ROFF", "[0.16, -0.13, 0.84]"))


def flap_plan(ctx):
    bb = ctx.blackboard
    if "flap" in bb:
        return bb["flap"]
    o = ctx.scene.obj("box")
    bp, bR = np.asarray(o.pos, float), np.asarray(o.R, float)
    hq = POINT("R")
    e, a, r = tip_geo(ctx, "R", hq)
    _, n_loc, _ = PM.heel_local(ctx, "R", hq)
    Hh = np.array([0.0, BY / 2, BH])                       # hinge line centre (box frame)

    def centre(th):                                        # the tip sphere's centre for flap angle th (box frame)
        lip = Hh + (FLAP + 0.0) * np.array([0.0, -math.cos(th), math.sin(th)])
        c_lip = lip + np.array([0.0, -(r - FL_UND), -(r + 0.0003)])
        c_und = Hh + 0.040 * np.array([0.0, -math.cos(th), math.sin(th)]) + (r + 0.0005) * np.array([0.0, -math.sin(th), -math.cos(th)])
        u = float(np.clip((th - D(18)) / D(27), 0.0, 1.0))
        return (1 - u) * c_lip + u * c_und
    fw = FH.rot_about(UP, D(FL_YAW)) @ np.array([0.0, math.cos(D(FL_PIT)), -math.sin(D(FL_PIT))])
    side = FH.unit(np.cross(fw, UP))
    nw = FH.rot_about(fw, D(FL_ROLL)) @ FH.unit(np.cross(side, fw))
    nw = nw if nw[2] < 0 else -nw
    R = FH.frame(a, bR @ fw, n_loc, bR @ nw)
    ths = [0.0, 0.0] + [D(x) for x in np.linspace(12, FL_END, 8)]
    cs = [centre(0.0) + np.array([0.0, -0.025, -0.003])] + [centre(t) for t in ths[1:]]
    bias = np.asarray(FL_BIAS, float)
    poses = [Pose(bp + bR @ c - R @ e - bias, R) for c in cs]
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0)
    via = Pose(poses[0].p + np.array([0.10, -0.10, 0.03]), R)
    off = Pose(np.asarray(R_OFF, float) - R @ e, R)          # over the lap, behind the table edge: up first, then forward
    ch = FH.chain(ctx, "R", [off, via] + poses, [hq] * (len(poses) + 2), ko)
    print("UB flap errs_mm", errs(ch), "tip r", round(r * 1e3, 1), flush=True)
    bb["flap"] = dict(k_in=[c[0] for c in ch[:3]], k_arc=[c[0] for c in ch[3:]], c0=bp + bR @ cs[0], e=e, R=R, poses=poses,
                      out=Pose(poses[-1].p + bR @ np.array([0.0, -0.05, 0.03]), R), hq=hq, ko=ko)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return bb["flap"]


def flap_arc_knots(ctx):
    """The arc re-solved with the tip's MEASURED offset at the pre-contact hold fed back (sensing; no contact yet)."""
    b = flap_plan(ctx)
    err = tip_now(ctx, "R") - b["c0"]
    err = np.clip(err, -0.012, 0.012) * FL_FB
    poses = [Pose(P.p - err, P.R) for P in b["poses"][1:]]
    ch = FH.chain(ctx, "R", poses, [b["hq"]] * len(poses), b["ko"])
    print("UB flap tip_err_mm", np.round(1e3 * err, 1).tolist(), "arc errs", errs(ch), flush=True)
    b["out"] = Pose(poses[-1].p + np.array([0.0, -0.05, 0.03]), b["R"])
    return [c[0] for c in ch]


def flap_out_knots(ctx):
    b = flap_plan(ctx)
    ch = FH.chain(ctx, "R", [b["out"]], [FLAT("R")], b["ko"])
    return [c[0] for c in ch]


# ---------------------------------------------------------------- the left hand steadies the box
LB_Z = float(E("UB_LBZ", "0.050"))        # hold height above the table
LB_IN = float(E("UB_LBIN", "0.012"))      # tips this far in from the box's left face
LB_N = float(E("UB_LBN", "1.5"))
LB_U = float(E("UB_LBU", "1"))           # -1 = thumb on the box's back face, fingers on the front (a supinated hand: room to pronate for the pour)
LB_PITS = json.loads(E("UB_LBP", "[20, 40, 60]"))
L_OFF = json.loads(E("UB_LOFF", "[-0.20, -0.13, 0.86]"))


def lbox_plan(ctx):
    bb = ctx.blackboard
    if "lbox" in bb:
        return bb["lbox"]
    o = ctx.scene.obj("box")
    bp, bR = np.asarray(o.pos, float), np.asarray(o.R, float)
    sh = FK.TipShape.of(ctx, "L", BY, 20.0)
    c = bp + bR @ np.array([-BX / 2 + LB_IN, 0.0, LB_Z])
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0)
    q_open = sh.q(sh.w + 0.022)
    best = None
    for pit in LB_PITS:
        d_w = bR @ np.array([math.cos(D(pit)), 0.0, -math.sin(D(pit))])
        R = FH.frame(sh.u, bR @ np.array([0.0, LB_U, 0.0]), sh.d, d_w)
        P = Pose(c - R @ sh.c, R)
        sol = FH.solve(ctx, "L", P, q_open, ko, restarts=True)
        err = 1e3 * float(getattr(sol, "pos_err_true_m", sol.pos_err_m))
        print(f"UB lbox pitch {pit:.0f} err {err:.1f} mm", flush=True)
        if best is None or err < best[0] - 0.5:
            best = (err, P, d_w)
    _, P, d_w = best
    pre = Pose(P.p - 0.05 * d_w, P.R)
    off = Pose(np.asarray(L_OFF, float), P.R)
    ch = FH.chain(ctx, "L", [off, pre, P], [q_open] * 3, ko)
    print("UB lbox errs_mm", errs(ch), flush=True)
    bb["lbox"] = dict(knots=[x[0] for x in ch], sh=sh, P=P, pre=pre, ko=ko, q_open=q_open)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return bb["lbox"]


def lbox_touch(ctx):
    return FH.link_force(ctx, "L", "box") >= LB_N


def keep_fn(side):
    def keep(ctx):
        return [commanded(ctx, FH.arm_names(ctx.info, side) + FH.hand_names(ctx.info, side))]
    return keep


def lbox_steps(release_after):
    def out(ctx):
        b = lbox_plan(ctx)
        ch = FH.chain(ctx, "L", [b["pre"]], [b["q_open"]], b["ko"])
        return [x[0] for x in ch]
    return [Step("L_box_reach", FH.JointPath("L", tb(lambda c: lbox_plan(c)["knots"]), T=2.4, hold_s=0.1, name="L_box_reach"), lane="L"),
            Step("L_box_close", FK.LazyHandTo("L", lambda c: lbox_plan(c)["sh"].q(BY - 0.012), T=0.8, efforts=EFF("L"), until=lbox_touch,
                                              name="L_box_close"), lane="L", after="L_box_reach"),
            Step("L_box_keep", FH.JointPath("L", keep_fn("L"), T=0.1, efforts=EFF("L"), hold_s=60.0, name="L_box_keep", timeout_s=70.0),
                 lane="L", after="L_box_close", until=lambda c: ctx_started(c, release_after)),
            Step("L_box_open", FK.LazyHandTo("L", lambda c: lbox_plan(c)["q_open"], T=0.4, name="L_box_open"), lane="L", after="L_box_keep"),
            Step("L_box_out", FH.JointPath("L", tb(out), T=0.6, name="L_box_out"), lane="L", after="L_box_open")]


# ---------------------------------------------------------------- stage B: the wrapper out of the box
WL, WT = float(E("UB_WL", "0.088")), 0.0032                    # wrapper length, thickness over both sheets (s8_bandage.py KIT)
PK_DOWN = float(E("UB_PKD", "0.016"))     # tip-sphere centres this far below the back sheet's top end
PK_OPEN = float(E("UB_PKO", "0.012"))     # approach aperture over the thickness
PK_TILTS = json.loads(E("UB_PKT", "[0, 15, 30]"))     # hand tilted toward the right arm about the pinch axis, deg
PK_PITS = json.loads(E("UB_PKP", "[0, 15, 25, 35, 45]"))   # wrist pitched toward the body, deg (smallest reachable is used)
PK_TUCK = float(E("UB_PKTK", "1.35"))    # ring / little curled away from the box's side wall
PK_LEAN = float(E("UB_PKLN", "8"))
PK_Y = float(E("UB_PKY", "0.004"))
PK_N = float(E("UB_PKN", "1.2"))
PK_LIFT = float(E("UB_PKL", "0.12"))     # straight out along the wrapper's axis until it is clear (was 0.06: dropped on the front wall)
HOLD_C = json.loads(E("UB_HC", "[0.05, 0.12, 0.92]"))   # higher (was 0.85): the wrapper's lower end clears the rim
SQ_AP = float(E("UB_SQ", "-0.004"))       # squeeze aperture once the wrapper is up    # where the wrapper's centre is held for the two-hand work


def wr_frame(ctx):
    o = ctx.scene.obj("wrapper")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def pick_plan(ctx):
    bb = ctx.blackboard
    if "pick" in bb:
        return bb["pick"]
    wp, wR = wr_frame(ctx)
    xw, yw, zw = wR[:, 0], wR[:, 1], wR[:, 2]
    sh = FK.TipShape.of(ctx, "R", WT, PK_LEAN, tuck=PK_TUCK)
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0)
    q_open = sh.q(sh.w + PK_OPEN)
    c = wp + wR @ np.array([WL / 2 - PK_DOWN, PK_Y, WT / 2 - 0.0003])
    foot = sh.c + (sh.low - float(sh.c @ sh.d)) * sh.d     # the tips' lowest point under the contact centre

    def pose(tilt, pit):
        d_w = FH.rot_about(zw, D(tilt)) @ (-xw)
        if d_w[0] > 0:
            d_w = FH.rot_about(zw, -D(tilt)) @ (-xw)          # tips lean toward -x: the wrist sits toward the right arm
        d_p = FH.rot_about(yw, D(pit)) @ d_w
        if float(d_p @ zw) > float(d_w @ zw):
            d_p = FH.rot_about(yw, -D(pit)) @ d_w            # tips lean away from the body: the wrist comes toward it
        u_w = FH.unit(-zw - float(-zw @ d_p) * d_p)
        R = FH.frame(sh.d, d_p, sh.u, u_w)
        return Pose(c + 0.004 * d_p - R @ foot, R)
    P = None
    for pit in PK_PITS:
        for tilt in PK_TILTS:
            P_ = pose(tilt, pit)
            sol = FH.solve(ctx, "R", P_, q_open, ko, restarts=True)
            err = 1e3 * float(getattr(sol, "pos_err_true_m", sol.pos_err_m))
            print(f"UB pick pitch {pit:.0f} tilt {tilt:.0f} err {err:.1f} mm", flush=True)
            if P is None and err < 2.0:
                P = P_
        if P is not None:
            break
    P = P if P is not None else P_
    R = P.R
    print("UB pick fit", sh.fit, "u", np.round(sh.u, 2).tolist(), "d", np.round(sh.d, 2).tolist(), flush=True)
    for nm, q_ in (("open", q_open), ("shut", sh.q(sh.w))):
        print("UB pick planned tips", nm, {dg[0]: np.round(1e3 * (wR.T @ (P.p + R @ tip_geo(ctx, "R", q_, dg)[0] - wp)), 1).tolist()
                                       for dg in ("thumb", "index", "middle")}, "c", np.round(1e3 * sh.c, 1).tolist(), "low", round(1e3 * sh.low, 1), flush=True)
    pre = Pose(P.p + 0.045 * xw, R)
    ch = FH.chain(ctx, "R", [pre, P], [q_open] * 2, ko)
    print("UB pick errs_mm", errs(ch), "u", np.round(R @ sh.u, 2).tolist(), "d", np.round(R @ sh.d, 2).tolist(), flush=True)
    bb["pick"] = dict(knots=[ch[0][0]], knots2=[ch[1][0]], sh=sh, P=P, R=R, ko=ko, q_open=q_open, xw=xw, Prel=(wR.T @ (P.p - wp), wR.T @ R))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return bb["pick"]


def pick_touch(ctx):
    f = {d: FH.link_force(ctx, "R", "wrapper", finger=d) for d in ("thumb", "index", "middle")}
    return f["thumb"] >= PK_N and f["index"] + f["middle"] >= PK_N


def wrist_cmd(ctx, side):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(ctx.cmd.targets)
    k._fk()
    W = k.wrist(side)
    k.sync(ctx.obs["mj_qpos"])
    return W


def wrist_meas(ctx, side):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k._fk()
    return k.wrist(side)


def lift_knots(ctx):
    """Straight out along the wrapper's own axis, then up and to the hold point in front of the chest (wrist attitude kept)."""
    b = pick_plan(ctx)
    W = wrist_cmd(ctx, "R")
    wp, wR = wr_frame(ctx)
    hq = commanded(ctx, FH.hand_names(ctx.info, "R"))
    p1 = W.p + PK_LIFT * b["xw"]
    p3 = W.p + (np.asarray(HOLD_C, float) - wp)
    p2 = 0.5 * (p1 + p3) + np.array([0.0, 0.0, 0.03])
    ch = FH.chain(ctx, "R", [Pose(p1, W.R), Pose(p2, W.R), Pose(p3, W.R)], [hq] * 3, b["ko"])
    print("UB lift errs_mm", errs(ch), flush=True)
    return [x[0] for x in ch]


TURN = float(E("UB_TURN", "1"))      # yaw (deg, about world z through the wrapper's centre) the right hand gives the wrapper
                                      # after the squeeze: it spins ~36 deg in the pinch during the lift (front sheet to the body-left)


TURN_HEAD = float(E("UB_THEAD", "-76"))                  # target heading (deg, atan2 y/x) of the front sheet's normal z_w, horizontal part
TURN_C = json.loads(E("UB_TC", "[-0.03, 0.145, 0.842]"))  # wrapper centre after the turn (left of the midline: the left pinch and the right hook
                                                         # both reach there in a plan-time probe)


def tilt_rot(tilt, az):
    """Rotation tilting world UP by tilt deg toward azimuth az (deg) in the horizontal plane."""
    if abs(tilt) < 1e-6:
        return np.eye(3)
    d = np.array([math.cos(D(az)), math.sin(D(az)), 0.0])
    return FH.rot_about(FH.unit(np.cross(UP, d)), D(tilt))


def tprobe(ctx, W, wp, wR, h0, hq):
    """Plan-time probe (DEV): wrapper centre TC x front-sheet heading -> right carry err, best left side-edge pinch, (opt) right hook arc."""
    kor = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    kol = FH.keep_outs(ctx, "L", finger_table_m=0.0)
    sh = FK.TipShape.of(ctx, "L", 0.040, 20.0)
    q_open = sh.q(0.040 + 0.02)
    for tc, hd, tl, az in [(tc, hd, tl, az) for tc in json.loads(E("UB_TPC", "[[-0.03,0.145,0.842]]")) for hd in json.loads(E("UB_TPH", "[-76]"))
                           for tl in json.loads(E("UB_TPT", "[0]")) for az in json.loads(E("UB_TPA", "[127]"))]:
        if True:
            yaw = (hd - h0 + 180.0) % 360.0 - 180.0
            dp = np.asarray(tc, float) - wp
            Rz = tilt_rot(tl, az) @ FH.rot_about(UP, D(yaw))
            wp2, wR2 = wp + dp, Rz @ wR
            sr = FH.chain(ctx, "R", [Pose(wp2 + Rz @ (W.p - wp), Rz @ W.R)], [hq], kor)
            er_r = errs(sr)[0]
            xw, yw, zw = wR2[:, 0], wR2[:, 1], wR2[:, 2]
            bl = None
            for a, dn, usg, rot in [(a, dn, usg, rot) for dn in json.loads(E("UB_TPDN", '["-z_w", "+z_w"]')) for a in json.loads(E("UB_TPAS", "[-0.03, -0.02, -0.01]")) for usg in json.loads(E("UB_TPUS", "[-1, 1]")) for rot in json.loads(E("UB_TPRS", "[0, 15, 30, 45, 60]"))]:
                d0 = {"+x_w": xw, "+z_w": zw, "-z_w": -zw}[dn]
                d_w = FH.rot_about(yw, D(rot)) @ d0
                R = FH.frame(sh.u, usg * yw, sh.d, d_w)
                P = Pose(wp2 + a * xw + E4A_Z * zw - R @ sh.c, R)
                ch = FH.chain(ctx, "L", [Pose(np.asarray(L_OFF, float), R), Pose(P.p - 0.05 * d_w, R), P], [q_open] * 3, kol)
                e = max(errs(ch)[1:])
                gap = None
                if e < 4.0 and er_r < 4.0:
                    gap = min(hands_gap(ctx, {**sr[0][0], **x[0]}) for x in ch[1:])
                    e = e + max(0.0, 15.0 - gap)
                if bl is None or e < bl[0]:
                    bl = (round(e, 1), gap, (a, dn, usg, rot)); blq = ch[-1][0]
            arc = None
            if E("UB_TPARC", "0") == "1" and er_r < 3 and bl[0] < 3:
                G = e4c_geo(ctx, dp, yaw, Rm=Rz)
                HH_LQ[0] = blq
                ab = e4c_arc(ctx, G, kor)
                arc = (round(ab[0], 1), "al", ab[4], "errs", errs(ab[1]), "hh", [round(hands_gap(ctx, x[0])) for x in ab[1]])
                HH_LQ[0] = None
            print("UB tprobe tc", tc, "head", hd, "tilt", tl, az, "R carry", er_r, "L pinch", bl, "R arc", arc, flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


def turn_knots(ctx):
    W = wrist_cmd(ctx, "R")
    wp, wR = wr_frame(ctx)
    hq = commanded(ctx, FH.hand_names(ctx.info, "R"))
    h0 = math.degrees(math.atan2(wR[1, 2], wR[0, 2]))
    yaw = (TURN_HEAD - h0 + 180.0) % 360.0 - 180.0
    dp = np.asarray(TURN_C, float) - wp
    if E("UB_TPROBE", "0") == "1":
        tprobe(ctx, W, wp, wR, h0, hq)
    ks = []
    TT, TA = float(E("UB_TTILT", "0")), float(E("UB_TTAZ", "127"))
    for f in (0.35, 0.7, 1.0):
        Rz = tilt_rot(TT * f, TA) @ FH.rot_about(UP, D(yaw * f))
        ks.append(Pose(wp + f * dp + np.array([0.0, 0.0, 0.01 * math.sin(math.pi * f)]) + Rz @ (W.p - wp), Rz @ W.R))
    ch = FH.chain(ctx, "R", ks, [hq] * 3, FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False))
    print("UB turn yaw", round(yaw, 1), "from heading", round(h0, 1), "dp_mm", np.round(1e3 * dp, 1).tolist(), "errs_mm", errs(ch), flush=True)
    return [x[0] for x in ch]


def pick_steps(after):
    return [Step("R_pick_reach", FH.JointPath("R", tb(lambda c: pick_plan(c)["knots"]), T=1.6, hold_s=0.3, efforts=EFF("R"), name="R_pick_reach"), lane="R", after=after),
            Step("R_pick_down", FH.JointPath("R", tb(lambda c: pick_plan(c)["knots2"]), T=1.2, hold_s=0.2, efforts=EFF("R"), name="R_pick_down"), lane="R", after="R_pick_reach"),
            Step("R_pick_close", FK.LazyHandTo("R", lambda c: pick_plan(c)["sh"].q(max(WT - 0.006, 0.0005)), T=1.0, efforts=EFF("R"),
                                               until=pick_touch, name="R_pick_close"), lane="R", after="R_pick_down"),
            Step("R_pick_lift", FH.JointPath("R", tb(lift_knots), T=3.0, efforts=EFF("R"), hold_s=0.3, name="R_pick_lift"),
                 lane="R", after="R_pick_close")]


class Mon(Skill):
    """Prints the stage state every `every` s (DEV log)."""
    name = "mon"
    claims = ()

    def __init__(self, T=75.0, every=0.25):
        self.T, self.every, self.timeout_s = T, every, T + 5

    def start(self, ctx):
        self.t0, self.tn = ctx.t, ctx.t

    def step(self, ctx):
        if ctx.t >= self.tn:
            self.tn += self.every
            b = ctx.scene.obj("box")
            w = ctx.scene.obj("wrapper")
            tip = tip_now(ctx, "R")
            wp_, wR_ = wr_frame(ctx)
            side = E("UB_MONS", "R")
            tw = {dg[0]: np.round(1e3 * (wR_.T @ (tip_now(ctx, side, dg) - wp_)), 1).tolist() for dg in ("thumb", "index", "middle")}
            if E("UB_MONH", "0") == "1":
                hq_ = commanded(ctx, FH.hand_names(ctx.info, side))
                Wm = wrist_meas(ctx, side)
                Wc = wrist_cmd(ctx, side)
                mt = {dg[0]: np.round(1e3 * (Wm.R.T @ (tip_now(ctx, side, dg) - Wm.p)), 1).tolist() for dg in ("thumb", "index", "middle")}
                ct = {dg[0]: np.round(1e3 * tip_geo(ctx, side, hq_, dg)[0], 1).tolist() for dg in ("thumb", "index", "middle")}
                print(f"MONH t {ctx.t:6.2f} wrist-frame tips meas {mt} cmd {ct} wrist err mm {np.round(1e3 * (Wm.p - Wc.p), 1).tolist()} "
                      f"rot err deg {round(math.degrees(math.acos(min(1.0, (np.trace(Wm.R.T @ Wc.R) - 1) / 2))), 1)}", flush=True)
            print(f"MONW t {ctx.t:6.2f} {side} tips in wrapper frame {tw} wr_x {np.round(wR_[:, 0], 2).tolist()} wr_z {np.round(wR_[:, 2], 2).tolist()}", flush=True)
            print(f"MON t {ctx.t:6.2f} flap {math.degrees(flap_q(ctx)):6.1f} box {np.round(1e3 * np.asarray(b.pos), 1).tolist()} "
                  f"wr {np.round(1e3 * np.asarray(w.pos), 1).tolist()} Rtip {np.round(1e3 * tip, 1).tolist()} "
                  f"fR {FH.link_force(ctx, 'R', 'box'):.2f} fRw {FH.link_force(ctx, 'R', ('wrapper', 'wrapper_front')):.2f} fLw {FH.link_force(ctx, 'L', ('wrapper', 'wrapper_front')):.2f} fq {flap_q_w(ctx):.1f} fL {FH.link_force(ctx, 'L', 'box'):.2f} pk {[round(FH.link_force(ctx, 'R', 'wrapper', finger=d), 2) for d in ('thumb', 'index', 'middle')]}", flush=True)
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def flap_steps():
    return [Step("R_flap_reach", FH.JointPath("R", tb(lambda c: flap_plan(c)["k_in"]), T=2.4, hold_s=0.3, name="R_flap_reach"), lane="R"),
            Step("R_flap_arc", FH.JointPath("R", tb(flap_arc_knots), T=FL_T, hold_s=0.2, name="R_flap_arc"),
                 lane="R", after="R_flap_reach", when=lambda c: done(c, "L_box_close")),
            Step("R_flap_out", FH.JointPath("R", tb(flap_out_knots), T=1.0, efforts=EFF("R"), name="R_flap_out"), lane="R", after="R_flap_arc")]


# ---------------------------------------------------------------- stage T: pour the wrapper out into the right palm
# The left hand (already on the box) closes its pinch, lifts the box and tips it about the box's depth axis (a pouring turn)
# over the right palm, which waits palm-up below the opening; the wrapper slides out (wrapper-box friction 0.5: the box's
# axis must point >= 27 deg below horizontal, i.e. a tilt >= 117 deg) and lands in the palm; the box is turned back,
# set down and released; the right hand cups the wrapper and carries it away / up (E3: lifted 3 cm, wholly outside the box).
TP_LIFT = float(E("UB_TLIFT", "0.12"))                 # box centre raised (m)
TP_MOVE = json.loads(E("UB_TMOVE", "[-0.02, -0.06]"))   # box centre moved in x, y while lifting (m)
TP_DEG = float(E("UB_TDEG", "140"))                    # tilt about the box's depth axis (deg)
TP_SGN = E("UB_TSGN", "auto")                          # +1: top toward +x (right); -1: toward -x; auto: by IK
TP_N = int(E("UB_TN", "6"))                            # knots in the tilt
TP_T = float(E("UB_TT", "3.6"))                        # lift + tilt duration
TP_HOLD = float(E("UB_THOLD", "1.5"))                  # held tilted
TP_PALM = json.loads(E("UB_TPALM", "[0.025, 0.0, -0.05]"))   # palm centre from the tilted opening's centre: (along the outflow, y, z)
LG_OVER = float(E("UB_LGO", "0.014"))                  # left pinch commanded this far past the box's depth
C_FWD = json.loads(E("UB_CFWD", "[-0.3, 1.0, 0.0]"))   # right fingers' heading while catching
C_AWAY = json.loads(E("UB_CAWAY", "[0.06, -0.04, 0.03]"))   # right palm moved away (with the wrapper) before the box turns back
CUP = lambda s, m, c: {**{f"{s}_{f}_{j}": v for f in ("index", "middle", "ring", "little") for j, v in (("mcp_flex", m), ("curl", c), ("mcp_abd", 0.0))},
                       f"{s}_thumb_cmc_flex": 0.1, f"{s}_thumb_cmc_abd": 0.45, f"{s}_thumb_cmc_opp": 0.2, f"{s}_thumb_mcp_flex": 0.2, f"{s}_thumb_ip_flex": 0.2}
C_OPEN = json.loads(E("UB_COPEN", "[0.25, 0.3]"))
C_SHUT = json.loads(E("UB_CSHUT", "[0.7, 0.7]"))
NOCATCH = E("UB_NOCATCH", "0") == "1"


def box_now(ctx):
    o = ctx.scene.obj("box")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def tip_plan(ctx):
    bb = ctx.blackboard
    if "tip" in bb:
        return bb["tip"]
    bp, bR = box_now(ctx)
    W = wrist_meas(ctx, "L")
    Gp, GR = bR.T @ (W.p - bp), bR.T @ W.R
    hq = commanded(ctx, FH.hand_names(ctx.info, "L"))
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0)
    up = np.array([0.0, 0.0, BH / 2])
    cen0 = bp + bR @ up
    cen1 = cen0 + np.array([TP_MOVE[0], TP_MOVE[1], TP_LIFT])
    yb = bR[:, 1]
    a = FH.unit(np.array([yb[0], yb[1], 0.0]))

    def wpose(cen, Rb):
        pB = cen - Rb @ up
        return Pose(pB + Rb @ Gp, Rb @ GR)
    best = None
    for sg in ((1, -1) if TP_SGN == "auto" else (int(TP_SGN),)):
        Rs = [FH.rot_about(a, sg * D(th)) @ bR for th in np.linspace(0.0, TP_DEG, TP_N + 1)]
        lift = [wpose(cen0 + np.array([0.0, 0.0, 0.025]), bR), wpose(0.5 * (cen0 + cen1) + np.array([0.0, 0.0, 0.02]), bR), wpose(cen1, bR)]
        tilt = [wpose(cen1, R_) for R_ in Rs[1:]]
        ch = FH.chain(ctx, "L", lift + tilt, [hq] * (len(lift) + len(tilt)), ko)
        e = errs(ch)
        print("UB tip sgn", sg, "errs_mm", e, flush=True)
        sc_ = max(e) - (3.0 if sg == 1 else 0.0)
        if best is None or sc_ < best[0]:
            best = (sc_, sg, ch, Rs, lift, tilt)
    _, sg, ch, Rs, lift, tilt = best
    Rf = Rs[-1]
    top = cen1 + Rf @ up
    out = Rf @ np.array([0.0, 0.0, 1.0])
    h = FH.unit(np.array([out[0], out[1], 0.0]))
    palm = top + TP_PALM[0] * h + np.array([0.0, TP_PALM[1], TP_PALM[2]])
    # turn back (reverse tilt) and set down where it was lifted to, then release
    back = [wpose(cen1, R_) for R_ in Rs[-2::-1]]
    place = [wpose(cen1 + np.array([0.0, 0.0, 0.5 * (cen0[2] - cen1[2])]), bR),
             wpose(np.array([cen1[0], cen1[1], cen0[2] + 0.004]), bR)]
    chb = FH.chain(ctx, "L", back + place, [hq] * (len(back) + len(place)), ko, seed=ch[-1][0])
    print("UB tip chosen sgn", sg, "palm", np.round(1e3 * palm, 1).tolist(), "top", np.round(1e3 * top, 1).tolist(),
          "out", np.round(out, 2).tolist(), "back errs", errs(chb), flush=True)
    bb["tip"] = dict(knots=[x[0] for x in ch], back=[x[0] for x in chb], palm=palm, h=h, sg=sg, ko=ko, hq=hq,
                     pre=Pose(wpose(np.array([cen1[0], cen1[1], cen0[2] + 0.004]), bR).p + np.array([-0.04, -0.03, 0.03]), bR @ GR))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return bb["tip"]


def catch_plan(ctx):
    bb = ctx.blackboard
    if "catch" in bb:
        return bb["catch"]
    t = tip_plan(ctx)
    hq = CUP("R", *C_OPEN)
    heel, n_loc, f_loc = PM.heel_local(ctx, "R", hq)
    pc = heel + 0.040 * f_loc
    fwd = FH.unit(np.asarray(C_FWD, float))
    R = FH.frame(n_loc, UP, f_loc, fwd)
    P = Pose(t["palm"] - R @ pc, R)
    via = Pose(P.p + np.array([0.06, -0.06, 0.05]), R)
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0)
    ch = FH.chain(ctx, "R", [via, P], [hq, hq], ko)
    aw = Pose(P.p + np.asarray(C_AWAY, float), R)
    print("UB catch errs_mm", errs(ch), "palm n", np.round(R @ n_loc, 2).tolist(), flush=True)
    bb["catch"] = dict(knots=[x[0] for x in ch], P=P, R=R, ko=ko, aw=aw, pc=pc)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return bb["catch"]


def away_knots(ctx):
    c = catch_plan(ctx)
    hq = commanded(ctx, FH.hand_names(ctx.info, "R"))
    W = wrist_cmd(ctx, "R")
    p1 = W.p + np.asarray(C_AWAY, float)
    ch = FH.chain(ctx, "R", [Pose(0.5 * (W.p + p1) + np.array([0.0, 0.0, 0.01]), W.R), Pose(p1, W.R)], [hq, hq], c["ko"])
    print("UB away errs_mm", errs(ch), flush=True)
    return [x[0] for x in ch]


WR_PARTS = ("wrapper", "wrapper_front")


def wrapper_in_palm(ctx):
    return FH.link_force(ctx, "R", WR_PARTS) > 0.002


def tip_steps():
    sL = {"L_arm": 1.0}
    def wait_until(c):
        if wrapper_in_palm(c):
            t0 = c.blackboard.setdefault("_landed_t", c.t)
            return c.t - t0 >= 0.5
        return done(c, "L_tip") and ctx_started(c, "L_tip", 99.0)
    return [
        Step("L_box_reach", FH.JointPath("L", tb(lambda c: lbox_plan(c)["knots"]), T=2.4, hold_s=0.1, name="L_box_reach"), lane="L"),
        Step("L_box_close", FK.LazyHandTo("L", lambda c: lbox_plan(c)["sh"].q(BY - 0.012), T=0.8, efforts=EFF("L"), until=lbox_touch,
                                          name="L_box_close"), lane="L", after="L_box_reach"),
        Step("L_box_keep", FH.JointPath("L", keep_fn("L"), T=0.1, efforts=EFF("L"), hold_s=60.0, name="L_box_keep", timeout_s=70.0),
             lane="L", after="L_box_close", until=lambda c: done(c, "R_flap_out")),
        Step("L_grip", FK.LazyHandTo("L", lambda c: lbox_plan(c)["sh"].q(BY - LG_OVER), T=0.6, efforts=EFF("L"), name="L_grip"),
             lane="L", after="L_box_keep"),
        Step("L_tip", FH.JointPath("L", tb(lambda c: tip_plan(c)["knots"]), T=TP_T, hold_s=TP_HOLD, efforts=EFF("L"), stiff=sL, name="L_tip"),
             lane="L", after="L_grip"),
        Step("L_back", FH.JointPath("L", tb(lambda c: tip_plan(c)["back"]), T=3.0, hold_s=0.2, efforts=EFF("L"), stiff=sL, name="L_back"),
             lane="L", after="L_tip", when=lambda c: NOCATCH or done(c, "R_away") or ctx_started(c, "R_away", 0.8)),
        Step("L_box_open", FK.LazyHandTo("L", lambda c: lbox_plan(c)["q_open"], T=0.4, name="L_box_open"), lane="L", after="L_back"),
        Step("L_box_out", FH.JointPath("L", tb(lambda c: [x[0] for x in FH.chain(c, "L", [tip_plan(c)["pre"]], [lbox_plan(c)["q_open"]], tip_plan(c)["ko"])]),
                                       T=0.8, name="L_box_out"), lane="L", after="L_box_open"),
        Step("L_home", JH.JointHome("L", scene=("box",)), lane="L", after="L_box_out"),
    ] + ([] if NOCATCH else [
        Step("R_catch", FH.JointPath("R", tb(lambda c: catch_plan(c)["knots"]), T=1.8, hold_s=0.1, stiff={"R_arm": 1.0}, name="R_catch"),
             lane="R", after="R_flap_out", when=lambda c: "tip" in c.blackboard),
        Step("R_wait", FH.JointPath("R", keep_fn("R"), T=0.1, hold_s=20.0, stiff={"R_arm": 1.0}, name="R_wait", timeout_s=25.0),
             lane="R", after="R_catch", until=wait_until),
        Step("R_cup", FK.LazyHandTo("R", lambda c: CUP("R", *C_SHUT), T=0.6, efforts=EFF("R"), name="R_cup"), lane="R", after="R_wait"),
        Step("R_away", FH.JointPath("R", tb(away_knots), T=1.4, hold_s=1.0, efforts=EFF("R"), stiff={"R_arm": 1.0}, name="R_away"),
             lane="R", after="R_cup"),
    ])


# ---------------------------------------------------------------- stage E4a (DEV only, UB_E4=1): hand-over for the peel
# The left hand takes the wrapper by its two side edges (pinch A of an earlier rig: a TipShape across the 40 mm width) while the
# right pinch still holds the top end; then the right hand lets go, so that it can re-take the front sheet's pull edge (B).
E4A = json.loads(E("UB_E4A", '[-0.015, "+x_w", 1, 0]'))   # [a (m along x_w), tips' direction, u sign, rot about y_w (deg)]
E4A_OVER = float(E("UB_E4AO", "0.006"))
E4A_Z = float(E("UB_E4AZ", "-0.0015"))   # tip centres this far along z_w from the back sheet's mid-plane: 4 mm spheres then touch only its side edges


HH_LQ = [None]   # a planned L hold q merged into hands_gap (plan-time gate)


def hands_gap(ctx, q):
    """Min distance (mm) between the left hand / forearm geoms at q (kin copy) and the right hand geoms (present pose)."""
    import mujoco
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded({**HH_LQ[0], **q} if HH_LQ[0] else q); k.mj.mj_kinematics(k.m, k.d)
    L, R = [], []
    for g in range(k.m.ngeom):
        if not (k.m.geom_contype[g] | k.m.geom_conaffinity[g]):
            continue
        bn = mujoco.mj_id2name(k.m, mujoco.mjtObj.mjOBJ_BODY, int(k.m.geom_bodyid[g])) or ""
        if bn.startswith("LeftHand") or bn == "LeftForeArm":
            L.append(g)
        elif bn.startswith("RightHand"):
            R.append(g)
    best = 1e9
    for a in L:
        for b in R:
            dd = mujoco.mj_geomDistance(k.m, k.d, a, b, 0.05, None)
            if dd < best:
                best = dd; HH_LAST[0] = (mujoco.mj_id2name(k.m, mujoco.mjtObj.mjOBJ_GEOM, a), mujoco.mj_id2name(k.m, mujoco.mjtObj.mjOBJ_GEOM, b))
    k.sync(ctx.obs["mj_qpos"])
    return round(1e3 * best, 1)


HH_LAST = [None]


def e4a_plan(ctx):
    bb = ctx.blackboard
    if "e4a" in bb:
        return bb["e4a"]
    wp, wR = wr_frame(ctx)
    xw, yw, zw = wR[:, 0], wR[:, 1], wR[:, 2]
    sh = FK.TipShape.of(ctx, "L", 0.040, 20.0, **({"tuck": float(E("UB_E4ATK", ""))} if E("UB_E4ATK", "") else {}))
    q_open = sh.q(0.040 + 0.02)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=E("UB_E4AKO", "1") == "1")
    if E("UB_E4AGRID", ""):           # DEV: planned shut digit positions (wrapper frame) per [a, rot, roll, z]
        import mujoco as _mj
        k = ctx.kin
        for a_, rot_, roll_, z_ in json.loads(E("UB_E4AGRID", "")):
            d_w = FH.rot_about(yw, D(rot_)) @ zw
            R = FH.rot_about(xw, D(roll_)) @ FH.frame(sh.u, -yw, sh.d, d_w)
            P = Pose(wp + a_ * xw + z_ * zw - R @ sh.c, R)
            ch = FH.chain(ctx, "L", [Pose(np.asarray(L_OFF, float), R), Pose(P.p - 0.05 * d_w, R), P], [q_open] * 3, ko)
            k.sync(ctx.obs["mj_qpos"]); k.set_commanded({**ch[-1][0], **sh.q(0.040 - E4A_OVER)}); k.mj.mj_kinematics(k.m, k.d)
            out = []
            for bn in ("LeftHandThumb3", "LeftHandIndex4", "LeftHandMiddle4"):
                bi = _mj.mj_name2id(k.m, _mj.mjtObj.mjOBJ_BODY, bn)
                out.append(np.round(1e3 * (wR.T @ (np.asarray(k.d.xpos[bi]) - wp)), 0).astype(int).tolist())
            k.sync(ctx.obs["mj_qpos"])
            print("UB e4a grid", [a_, rot_, roll_, z_], "errs", errs(ch), "T/I/M", out, "hh", round(min(hands_gap(ctx, x[0]) for x in ch[1:]), 1), flush=True)
    cands = [tuple(E4A)] if E("UB_E4A", "") else [(a, dn, usg, rot) for dn in json.loads(E("UB_E4ADN", '["-z_w"]')) for a in json.loads(E("UB_E4AAS", "[-0.03, -0.02, -0.01]"))
                                                   for usg in json.loads(E("UB_E4AUS", "[-1]")) for rot in json.loads(E("UB_E4ARS", "[15, 30, 45]"))]     # the turned hold
    best = None
    for a, dn, usg, rot in cands:
        d0 = {"+x_w": xw, "+z_w": zw, "-z_w": -zw}[dn]
        d_w = FH.rot_about(yw, D(rot)) @ d0
        R = FH.rot_about(xw, D(float(E("UB_E4AROLL", "0")))) @ FH.frame(sh.u, usg * yw, sh.d, d_w)   # opt-in roll about x_w
        P = Pose(wp + a * xw + E4A_Z * zw - R @ sh.c, R)
        ch = FH.chain(ctx, "L", [Pose(np.asarray(L_OFF, float), R), Pose(P.p - 0.05 * d_w, R), P], [q_open] * 3, ko)
        e = errs(ch)
        sc = max(e[1:])
        clr = None
        if E("UB_E4AHH", "0") == "1" and sc < 4.0:
            clr = min(hands_gap(ctx, x[0]) for x in ch[1:])
            sc = sc + max(0.0, 15.0 - clr) * 1.0
        print("UB e4a cand", (a, dn, usg, rot), "errs_mm", e, "hh_mm", clr, flush=True)
        if best is None or sc < best[0] - 0.5:
            best = (sc, ch, d_w, (a, dn, usg, rot))
    _, ch, d_w, pick = best
    if E("UB_E4AV", "0") == "1":      # DEV: planned wrist + open / shut tips in the wrapper frame
        import mujoco as _mj
        k = ctx.kin
        for nm, qq in (("open", q_open), ("shut", sh.q(0.040 - E4A_OVER))):
            k.sync(ctx.obs["mj_qpos"]); k.set_commanded({**ch[-1][0], **qq}); k.mj.mj_kinematics(k.m, k.d)
            out = {}
            for bn in ("LeftHand", "LeftHandThumb3", "LeftHandIndex4", "LeftHandMiddle4"):
                bi = _mj.mj_name2id(k.m, _mj.mjtObj.mjOBJ_BODY, bn)
                out[bn] = np.round(1e3 * (wR.T @ (np.asarray(k.d.xpos[bi]) - wp)), 0).tolist()
            print("UB e4a planned", nm, out, flush=True)
        k.sync(ctx.obs["mj_qpos"])
    print("UB e4a chosen", pick, "errs_mm", errs(ch), "wr", np.round(1e3 * wp, 1).tolist(), "head", round(math.degrees(math.atan2(wR[1, 2], wR[0, 2])), 1),
          "wx", np.round(xw, 2).tolist(), flush=True)
    if E("UB_E4ANOKO", "0") == "1":
        pass
    bb["e4a"] = dict(knots=[x[0] for x in ch], sh=sh, q_open=q_open, ko=ko, d_w=d_w)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return bb["e4a"]


def e4a_steps():
    return [Step("L_A_reach", FH.JointPath("L", tb(lambda c: e4a_plan(c)["knots"]), T=2.6, hold_s=0.2, stiff={"L_arm": 1.0}, name="L_A_reach"),
                 lane="L", after="L_box_out", when=lambda c: done(c, "R_turn" if TURN else "R_squeeze")),
            Step("L_A_close", FK.LazyHandTo("L", lambda c: e4a_plan(c)["sh"].q(0.040 - E4A_OVER), T=0.8, efforts=EFF("L"), name="L_A_close"),
                 lane="L", after="L_A_reach"),
            Step("L_A_hold", FH.JointPath("L", keep_fn("L"), T=0.1, efforts=EFF("L"), hold_s=50.0, name="L_A_hold", timeout_s=55.0),
                 lane="L", after="L_A_close"),
            Step("R_rel", FK.LazyHandTo("R", lambda c: pick_plan(c)["q_open"], T=0.6, name="R_rel"), lane="R", after="R_squeeze",
                 when=lambda c: ctx_started(c, "L_A_hold", 0.6)),
            Step("R_hold2", FH.JointPath("R", keep_fn("R"), T=0.1, hold_s=50.0, name="R_hold2", timeout_s=55.0), lane="R", after="R_rel")]


# ---------------------------------------------------------------- stage E4b (DEV only): right index opens the front sheet
# Like the box flap: the index tip behind the front sheet's inner top corner (above the back sheet's top end), then along the
# corner's arc about the wrapper's fold (hinge read from the kin copy), hand attitude fixed, to E4B_END deg.
E4B_END = float(E("UB_E4BE", "110"))
E4B_T = float(E("UB_E4BT", "3.0"))
E4B_TILT = float(E("UB_E4BTL", "0.4"))     # index axis = -x_w tilted this much toward -z_w (behind the front sheet)


def e4b_plan(ctx):
    import mujoco
    bb = ctx.blackboard
    if "e4b" in bb:
        return bb["e4b"]
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
    j = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_JOINT, "wrapper_fold")
    anc, ax = np.asarray(k.d.xanchor[j], float).copy(), FH.unit(np.asarray(k.d.xaxis[j], float))
    g = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_GEOM, "wrapper_frontg")
    gp, gR, gs = np.asarray(k.d.geom_xpos[g], float).copy(), np.asarray(k.d.geom_xmat[g], float).reshape(3, 3).copy(), np.asarray(k.m.geom_size[g], float)
    wp, wR = wr_frame(ctx)
    inner = -gR[:, 2] if float((wp - gp) @ gR[:, 2]) < 0 else gR[:, 2]           # toward the back sheet
    far = gR[:, 0] if float((gp - anc) @ gR[:, 0]) > 0 else -gR[:, 0]           # fold -> top edge
    corner = gp + far * gs[0] + inner * gs[2]
    sgn = 1.0 if float(np.cross(ax, corner - anc) @ (-inner)) > 0 else -1.0     # opening turns the corner outward (-inner)
    hq = POINT("R")
    e, a, r = tip_geo(ctx, "R", hq)
    _, n_loc, _ = PM.heel_local(ctx, "R", hq)
    xw, yw, zw = wR[:, 0], wR[:, 1], wR[:, 2]
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=E("UB_E4BKO", "1") == "1")
    best = None
    cand = []
    for al in (25.0, 50.0, 75.0):
        for b_ in (-zw, zw, yw, -yw):
            fw_ = FH.unit(-xw * math.cos(D(al)) + b_ * math.sin(D(al)))
            for nw0 in (yw, -yw, -zw, zw, xw):
                if abs(float(nw0 @ fw_)) < 0.9:
                    cand.append((fw_, nw0))
    for fw, nw0 in cand:
        nw = FH.unit(nw0 - (nw0 @ fw) * fw)
        R = FH.frame(a, fw, n_loc, nw)
        cs = []
        for th in np.radians(np.linspace(0.0, E4B_END, 9)):
            Rt = FH.rot_about(ax, sgn * th)
            c_ = anc + Rt @ (corner - anc)
            e_ = FH.unit(Rt @ far); n_ = FH.unit(Rt @ (-inner))
            cs.append(c_ + (r + 0.0003) * FH.unit(0.707 * e_ - 0.707 * n_))
        pre = cs[0] + 0.03 * FH.unit(-fw) + 0.0 * zw
        poses = [Pose(pre - R @ e, R)] + [Pose(c_ - R @ e, R) for c_ in cs]
        ch = FH.chain(ctx, "R", [Pose(poses[0].p + np.array([0.0, -0.05, 0.05]), R)] + poses, [hq] * (len(poses) + 1), ko)
        er = errs(ch)
        if E("UB_E4BV", "0") == "1":
            print("UB e4b cand fw", np.round(fw, 2).tolist(), "nw", np.round(nw, 2).tolist(), "errs", er, flush=True)
        n_ok = 0
        for x in er[1:]:                     # the pre pose and the arc knots reachable in a row (<= UB_E4BTH mm)
            if x > float(E("UB_E4BTH", "10")):
                break
            n_ok += 1
        sc_ = (n_ok, -sum(er[1:1 + max(n_ok, 1)]))
        if best is None or sc_ > best[0]:
            best = (sc_, ch, fw, nw)
    ch = best[1]
    n_ok = best[0][0]
    print("UB e4b chosen errs", errs(ch), "reachable knots", n_ok, "fw", np.round(best[2], 2).tolist(), "nw", np.round(best[3], 2).tolist(),
          "of", len(cand), "sgn", sgn, "corner", np.round(1e3 * corner, 1).tolist(), flush=True)
    bb["e4b"] = dict(k_in=[x[0] for x in ch[:3]], k_arc=[x[0] for x in ch[3:1 + n_ok]], ok=n_ok >= 6)
    k.sync(ctx.obs["mj_qpos"])
    return bb["e4b"]


def e4b_steps():
    def k_in(c):
        b = e4b_plan(c)
        return b["k_in"] if b["ok"] else [commanded(c, FH.arm_names(c.info, "R") + FH.hand_names(c.info, "R"))]

    def k_arc(c):
        b = e4b_plan(c)
        return b["k_arc"] if b["ok"] else [commanded(c, FH.arm_names(c.info, "R") + FH.hand_names(c.info, "R"))]
    return [Step("R_B_reach", FH.JointPath("R", tb(k_in), T=2.0, hold_s=0.2, stiff={"R_arm": 1.0}, name="R_B_reach"),
                 lane="R", after="R_rel"),
            Step("R_B_arc", FH.JointPath("R", tb(k_arc), T=E4B_T, hold_s=0.5, stiff={"R_arm": 1.0}, name="R_B_arc"),
                 lane="R", after="R_B_reach"),
            Step("R_hold3", FH.JointPath("R", keep_fn("R"), T=0.1, hold_s=40.0, stiff={"R_arm": 1.0}, name="R_hold3", timeout_s=45.0),
                 lane="R", after="R_B_arc")]


# ---------------------------------------------------------------- stage E4c: right index hooks the front sheet's pull edge
# from ABOVE (index pointing down along the wrapper, the other fingers curled), tip just behind the edge's inner corner and
# above the back sheet's top; then along the edge's arc about the fold to E4C_END deg (past the ~17 deg where gravity takes
# over), hand attitude fixed; then up and out. The seal (rigid sheet) lets go by ~7 deg.
E4C_END = float(E("UB_E4CE", "40"))
E4C_T = float(E("UB_E4CT", "2.0"))
E4C_ALS = json.loads(E("UB_E4CAL", "[15, 30, 45]"))
E4C_CURL = float(E("UB_E4CCU", "0.08"))     # index curl for the hook (POINT: 0.08 = straight)
E4C_MCP = float(E("UB_E4CMC", "0.12"))
HOOK = lambda s: {**POINT(s), f"{s}_index_curl": E4C_CURL, f"{s}_index_mcp_flex": E4C_MCP, **{f"{s}_{k}": v for k, v in json.loads(E("UB_E4CTH_Q", "{}")).items()}}   # thumb override
E4C_LEAD = float(E("UB_E4CLD", "0.002"))
E4C_BETA = float(E("UB_E4CB", "12"))
E4C_MODE = E("UB_E4CMODE", "press")
E4C_PRESS = float(E("UB_E4CPR", "0.0015"))         # tip centre's direction from the edge's inner corner, deg from the inner normal toward the top     # tip commanded this far past contact (outward) along the arc


def wr_geoms(k):
    import mujoco
    return [mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("wrapper_back", "wrapper_frontg")]


HC_LAST = [None]


def hand_clear(ctx, side, q, skip_index=True):
    """Min distance (mm) of the side's hand geoms (index distal excluded) to the wrapper sheets at arm+hand q (kin copy)."""
    import mujoco
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(q); k.mj.mj_kinematics(k.m, k.d);
    wg = wr_geoms(k)
    pre = FK.SN[side]
    best = 1e9
    for g in range(k.m.ngeom):
        bn = mujoco.mj_id2name(k.m, mujoco.mjtObj.mjOBJ_BODY, int(k.m.geom_bodyid[g])) or ""
        if not bn.startswith(pre) or (skip_index and (bn == pre + FK.DIST["index"] or "Index4" in bn)):
            continue
        if not ("Hand" in bn or "Thumb" in bn or "Index" in bn or "Middle" in bn or "Ring" in bn or "Pinky" in bn):
            continue
        for w in wg:
            d = mujoco.mj_geomDistance(k.m, k.d, g, w, 0.05, None)
            if d < best:
                best, HC_LAST[0] = d, (mujoco.mj_id2name(k.m, mujoco.mjtObj.mjOBJ_GEOM, g), mujoco.mj_id2name(k.m, mujoco.mjtObj.mjOBJ_GEOM, w))
    k.sync(ctx.obs["mj_qpos"])
    return round(1e3 * best, 1)


def e4c_geo(ctx, dp=(0.0, 0.0, 0.0), yaw=0.0, Rm=None):
    """The front sheet's fold (anchor, axis) and inner top corner, optionally moved rigidly (dp, yaw about world z through
    the wrapper's centre) to probe other holds."""
    import mujoco
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
    j = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_JOINT, "wrapper_fold")
    anc, ax = np.asarray(k.d.xanchor[j], float).copy(), FH.unit(np.asarray(k.d.xaxis[j], float))
    g = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_GEOM, "wrapper_frontg")
    gp, gR, gs = np.asarray(k.d.geom_xpos[g], float).copy(), np.asarray(k.d.geom_xmat[g], float).reshape(3, 3).copy(), np.asarray(k.m.geom_size[g], float)
    wp, wR = wr_frame(ctx)
    inner = -gR[:, 2] if float((wp - gp) @ gR[:, 2]) < 0 else gR[:, 2]
    far = gR[:, 0] if float((gp - anc) @ gR[:, 0]) > 0 else -gR[:, 0]
    corner = gp + far * gs[0] + inner * gs[2]
    Rz = FH.rot_about(UP, D(yaw)) if Rm is None else Rm      # full rotation (tilted turns)
    mv = lambda p: wp + np.asarray(dp, float) + Rz @ (p - wp)
    anc, corner, ax, inner, far = mv(anc), mv(corner), Rz @ ax, Rz @ inner, Rz @ far
    sgn = 1.0 if float(np.cross(ax, corner - anc) @ (-inner)) > 0 else -1.0
    return dict(anc=anc, ax=ax, corner=corner, inner=inner, far=far, sgn=sgn, wR=Rz @ wR, Rz=Rz, dp=np.asarray(dp, float), wp=wp)


def e4c_arc(ctx, G, ko, verbose=False):
    hq = HOOK("R")
    e, a, r = tip_geo(ctx, "R", hq)
    _, n_loc, _ = PM.heel_local(ctx, "R", hq)
    anc, ax, far, inner, sgn = G["anc"], G["ax"], G["far"], G["inner"], G["sgn"]
    side_w = FH.unit(np.cross(far, inner))
    c0 = G["corner"] + (r + 0.0003) * FH.unit(0.707 * far + 0.707 * inner)
    ths = np.radians(np.linspace(0.0, E4C_END, 7))
    best = None
    for al in E4C_ALS:
        bset = [side_w, -side_w, -inner, inner] + ([FH.unit(sa * side_w + sb * inner) for sa in (1, -1) for sb in (1, -1)] if E("UB_E4CDIAG", "1") == "1" else [])
        if E("UB_E4CBS", "") == "out":
            bset = [-inner]
        for b_ in bset:
            fw = FH.unit(-far * math.cos(D(al)) + b_ * math.sin(D(al)))
            for nw0 in (-inner, side_w, -side_w, inner, far, FH.unit(far - inner)):
                if abs(float(nw0 @ fw)) > 0.9:
                    continue
                nw = FH.unit(nw0 - (nw0 @ fw) * fw)
                if float(nw @ (-inner)) > float(E("UB_E4CNWMAX", "1.0")):     # the pad side away from the front sheet's edge
                    continue
                R = FH.frame(a, fw, n_loc, nw)
                cs = []
                for i, th in enumerate(ths):
                    Rt = FH.rot_about(ax, sgn * th)
                    cs.append(anc + Rt @ (c0 - anc) + E4C_LEAD * (i > 0) * FH.unit(Rt @ (-inner)))
                pre = c0 + 0.035 * far + 0.004 * inner
                poses = [Pose(pre + 0.04 * (-inner) + 0.03 * far - R @ e, R), Pose(pre - R @ e, R)] + [Pose(c_ - R @ e, R) for c_ in cs]
                ch = FH.chain(ctx, "R", poses, [hq] * len(poses), ko)
                er = errs(ch)
                sc = max(er[1:])
                if verbose:
                    print("UB e4c cand al", al, "b", np.round(G["wR"].T @ b_, 2).tolist(), "n", np.round(G["wR"].T @ nw0, 2).tolist(), "errs", er, flush=True)
                if sc < 12.0:
                    clr = min(hand_clear(ctx, "R", x[0]) for x in ch[:3])
                    sc = sc + max(0.0, 6.0 - clr) * 3.0       # the other fingers >= 6 mm from the sheets on the approach
                if E("UB_E4CHH", "0") == "1":                 # R hand >= UB_E4CHHM mm from L's hand / forearm along the whole hook
                    hhs, hpr = [], []
                    for x in ch:
                        hhs.append(hands_gap(ctx, x[0])); hpr.append(HH_LAST[0])
                    hh = min(hhs)
                    sc = sc + max(0.0, float(E("UB_E4CHHM", "12")) - hh) * 1.0
                    if verbose or E("UB_E4CHHV", "0") == "1":
                        print("UB e4c hh al", al, "errs", er, "hh", [round(v) for v in hhs], "sc", round(sc, 1), "pairs", hpr[2:], flush=True)
                if best is None or sc < best[0]:
                    best = (sc, ch, fw, nw, al)
    return best


def probe_holds(ctx):
    """Plan-time probe (DEV): for a rigidly moved wrapper (dp, yaw about world z through its centre), the IK errors of
    (1) the right hand's present wrist pose moved with it (the carry / turn), (2) the left side-edge pinch (e4a's candidates),
    (3) the right index hook arc (e4c)."""
    wp, wR = wr_frame(ctx)
    Wr = wrist_meas(ctx, "R")
    hr = commanded(ctx, FH.hand_names(ctx.info, "R"))
    kor = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    kol = FH.keep_outs(ctx, "L", finger_table_m=0.0)
    sh = FK.TipShape.of(ctx, "L", 0.040, 20.0)
    q_open = sh.q(0.040 + 0.02)
    for dp in json.loads(E("UB_PDPS", "[[0,0,0],[-0.04,0,0],[-0.08,0,0],[-0.06,-0.02,-0.03]]")):
        for yaw in json.loads(E("UB_PYAWS", "[30, 45, 60]")):
            Rz = FH.rot_about(UP, D(yaw))
            wp2, wR2 = wp + np.asarray(dp, float), Rz @ wR
            sr = FH.solve(ctx, "R", Pose(wp2 + Rz @ (Wr.p - wp), Rz @ Wr.R), hr, kor)
            er_r = round(1e3 * float(getattr(sr, "pos_err_true_m", sr.pos_err_m)), 1)
            xw, yw, zw = wR2[:, 0], wR2[:, 1], wR2[:, 2]
            bl = None
            for a, dn, usg, rot in [(a, dn, usg, rot) for dn in ("-z_w",) for a in (-0.03, -0.02, -0.01) for usg in (-1,) for rot in (15, 30, 45, 60)]:
                d0 = {"+x_w": xw, "+z_w": zw, "-z_w": -zw}[dn]
                d_w = FH.rot_about(yw, D(rot)) @ d0
                R = FH.frame(sh.u, usg * yw, sh.d, d_w)
                P = Pose(wp2 + a * xw + E4A_Z * zw - R @ sh.c, R)
                ch = FH.chain(ctx, "L", [Pose(np.asarray(L_OFF, float), R), Pose(P.p - 0.05 * d_w, R), P], [q_open] * 3, kol)
                e = max(errs(ch)[1:])
                if bl is None or e < bl[0]:
                    bl = (e, (a, usg, rot))
            G = e4c_geo(ctx, dp, yaw)
            sc, ch, fw, nw, al = e4c_arc(ctx, G, kor)
            if E("UB_PNOARC", "0") == "1":
                print("UB probe2 dp", dp, "yaw", yaw, "wr", np.round(1e3 * wp2, 0).tolist(), "R carry", er_r, "L pinch", bl, flush=True)
                continue
            print("UB probe2 dp", dp, "yaw", yaw, "wr", np.round(1e3 * wp2, 0).tolist(), "R carry", er_r, "L pinch", bl, "R arc", round(sc, 1), "al", al, flush=True)


def e4c_plan(ctx):
    bb = ctx.blackboard
    if "e4c" in bb:
        return bb["e4c"]
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=E("UB_E4CKO", "0") == "1")
    if E("UB_E4CPROBE", "0") == "2":
        probe_holds(ctx)
    if E("UB_E4CPROBE", "0") == "1":
        Wl = wrist_meas(ctx, "L")
        hl = commanded(ctx, FH.hand_names(ctx.info, "L"))
        kol = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
        for dp in json.loads(E("UB_E4CDPS", "[[0,0,0],[0.02,0,-0.04],[0.04,0,-0.06],[0.03,-0.02,-0.08],[0.05,0.02,-0.08],[0.06,0,-0.10]]")):
            for yaw in json.loads(E("UB_E4CYAWS", "[0, -30, 30]")):
                G = e4c_geo(ctx, dp, yaw)
                sc, ch, fw, nw, al = e4c_arc(ctx, G, ko)
                PL = Pose(G["wp"] + G["dp"] + G["Rz"] @ (Wl.p - G["wp"]), G["Rz"] @ Wl.R)
                ls_ = FH.solve(ctx, "L", PL, hl, kol)
                lc = [(None, ls_)]
                print("UB e4c probe dp", dp, "yaw", yaw, "R max err", sc, "al", al, "fw_w", np.round(G["wR"].T @ fw, 2).tolist(),
                      "nw_w", np.round(G["wR"].T @ nw, 2).tolist(), "L hold err", errs(lc), flush=True)
    G = e4c_geo(ctx, json.loads(E("UB_E4CDP", "[0,0,0]")), float(E("UB_E4CYAW", "0")))
    sc, ch, fw, nw, al = e4c_arc(ctx, G, ko, verbose=E("UB_E4CV", "0") == "1")
    clr = []
    for x in ch[:4]:
        clr.append((hand_clear(ctx, "R", x[0]), HC_LAST[0]))
    print("UB e4c chosen al", al, "errs", errs(ch), "clear_mm", clr, "fw_w", np.round(G["wR"].T @ fw, 2).tolist(), "nw_w", np.round(G["wR"].T @ nw, 2).tolist(),
          "sgn", G["sgn"], "corner", np.round(1e3 * G["corner"], 1).tolist(), flush=True)
    hq = HOOK("R")
    e, a, r = tip_geo(ctx, "R", hq)
    _, n_loc, _ = PM.heel_local(ctx, "R", hq)
    bb["e4c"] = dict(k_in=[x[0] for x in ch[:2]], k_arc=[x[0] for x in ch[2:]], ok=sc <= float(E("UB_E4CTH", "8")), far=G["far"], inner=G["inner"],
                     R=FH.frame(a, fw, n_loc, nw), e=e, r=r, ko=ko)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return bb["e4c"]


def e4c_targets(ctx):
    b = e4c_plan(ctx)
    G = e4c_geo(ctx)
    if E4C_MODE == "press":     # the fingertip pressed down on the pull edge's top (centre of its thickness), then dragged outward
        c0 = G["corner"] - 0.0003 * G["inner"] + (b["r"] - E4C_PRESS) * G["far"]
        pre = c0 + 0.03 * G["far"]
    else:
        c0 = G["corner"] + (b["r"] + 0.0003) * FH.unit(math.sin(D(E4C_BETA)) * G["far"] + math.cos(D(E4C_BETA)) * G["inner"])
        pre = c0 + 0.035 * G["far"] + 0.004 * G["inner"]
    cs = [c0]
    sink = float(E("UB_E4CSK", "0.0"))
    for i, th in enumerate(np.radians(np.linspace(0.0, E4C_END, 7))[1:]):
        Rt = FH.rot_about(G["ax"], G["sgn"] * th)
        cs.append(G["anc"] + Rt @ (c0 - G["anc"]) + E4C_LEAD * FH.unit(Rt @ (-G["inner"])) - sink * min(1.0, (i + 1) / 2.0) * FH.unit(Rt @ G["far"]))
    return G, pre, cs


def e4c_servo(which):
    """A short re-aim at the pre pose ("pre") or the start behind the pull edge ("c0"), from the CURRENT front-sheet
    geometry: the measured index-tip error is added to the running bias (the right arm tracks 5-15 mm off, pose-dependent; the
    left-held wrapper moves a few mm). which="down": from the pre pose onto c0 with the running bias."""
    def knots(ctx):
        b = e4c_plan(ctx)
        if not b["ok"]:
            return [commanded(ctx, FH.arm_names(ctx.info, "R") + FH.hand_names(ctx.info, "R"))]
        G, pre_tip, cs = e4c_targets(ctx)
        b.setdefault("bias", np.zeros(3))
        tgt = pre_tip if which in ("pre", "down") else cs[0]
        meas = tip_now(ctx, "R") - tgt
        if which != "down":
            if which == "c0" and E4C_MODE == "press":
                meas = meas - float(meas @ G["far"]) * G["far"]      # pressed into the edge by design: correct only across it
            b["bias"] = b["bias"] + meas
        else:
            tgt = cs[0]
        ch = FH.chain(ctx, "R", [Pose(tgt - b["bias"] - b["R"] @ b["e"], b["R"])], [HOOK("R")], b["ko"])
        print("UB e4c servo", which, "tip err_mm", np.round(1e3 * (G["wR"].T @ meas), 1).tolist(), "bias_mm", np.round(1e3 * (G["wR"].T @ b["bias"]), 1).tolist(),
              "errs", errs(ch), flush=True)
        return [x[0] for x in ch]
    return knots


def e4c_arc_knots(ctx):
    b = e4c_plan(ctx)
    if not b["ok"]:
        return [commanded(ctx, FH.arm_names(ctx.info, "R") + FH.hand_names(ctx.info, "R"))]
    G, pre_tip, cs = e4c_targets(ctx)
    d2 = tip_now(ctx, "R") - cs[0]
    if E4C_MODE == "press":
        d2 = d2 - float(d2 @ G["far"]) * G["far"]
    bias = b["bias"] + d2 * float(E("UB_E4CFB2", "1.0"))
    ch = FH.chain(ctx, "R", [Pose(c_ - bias - b["R"] @ b["e"], b["R"]) for c_ in cs[1:]], [HOOK("R")] * (len(cs) - 1), b["ko"])
    print("UB e4c arc tip-start offset_mm", np.round(1e3 * (G["wR"].T @ d2), 1).tolist(), "errs", errs(ch), flush=True)
    return [x[0] for x in ch]

def e4c_out_knots(ctx):
    """Up and away from the opened sheet: the measured pose, then 3 cm outward + 4 cm up along the wrapper (same attitude)."""
    b = e4c_plan(ctx)
    if not b["ok"]:
        return [commanded(ctx, FH.arm_names(ctx.info, "R") + FH.hand_names(ctx.info, "R"))]
    W = wrist_meas(ctx, "R")
    hq = HOOK("R")
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    ch = FH.chain(ctx, "R", [Pose(W.p + 0.02 * b["far"] - 0.015 * b["inner"], W.R), Pose(W.p + 0.05 * b["far"] - 0.03 * b["inner"], W.R)], [hq, hq], ko)
    print("UB e4c out errs", errs(ch), flush=True)
    return [x[0] for x in ch]


def e4c_steps(after):
    def k_in(c):
        b = e4c_plan(c)
        return b["k_in"] if b["ok"] else [commanded(c, FH.arm_names(c.info, "R") + FH.hand_names(c.info, "R"))]

    def k_arc(c):
        b = e4c_plan(c)
        return b["k_arc"] if b["ok"] else [commanded(c, FH.arm_names(c.info, "R") + FH.hand_names(c.info, "R"))]
    return ([Step("R_C_reach", FH.JointPath("R", tb(k_in), T=float(E("UB_E4CRT", "1.8")), hold_s=0.35, stiff={"R_arm": 1.0}, name="R_C_reach"),
                 lane="R", after=after),
            Step("R_C_fix1", FH.JointPath("R", tb(e4c_servo("pre")), T=0.5, hold_s=0.3, stiff={"R_arm": 1.0}, name="R_C_fix1"), lane="R", after="R_C_reach"),
            Step("R_C_fix2", FH.JointPath("R", tb(e4c_servo("pre")), T=0.4, hold_s=0.3, stiff={"R_arm": 1.0}, name="R_C_fix2"), lane="R", after="R_C_fix1"),
            Step("R_C_down", FH.JointPath("R", tb(e4c_servo("down")), T=0.8, hold_s=0.3, stiff={"R_arm": 1.0}, name="R_C_down"), lane="R", after="R_C_fix2"),
            Step("R_C_fix3", FH.JointPath("R", tb(e4c_servo("c0")), T=0.4, hold_s=0.3, stiff={"R_arm": 1.0}, name="R_C_fix3"), lane="R", after="R_C_down"),
            Step("R_C_arc", FH.JointPath("R", tb(e4c_arc_knots), T=E4C_T, hold_s=0.2, stiff={"R_arm": 1.0, **({"R_hand": float(E("UB_E4CHS", ""))} if E("UB_E4CHS", "") else {})}, name="R_C_arc"), lane="R", after="R_C_fix3"),
            Step("R_C_out", FH.JointPath("R", tb(e4c_out_knots), T=1.0, hold_s=0.1, stiff={"R_arm": 1.0}, name="R_C_out"), lane="R", after="R_C_arc")]
            + ([Step("R_hold4", FH.JointPath("R", keep_fn("R"), T=0.1, hold_s=40.0, stiff={"R_arm": 1.0}, name="R_hold4", timeout_s=45.0),
                 lane="R", after="R_C_out")] if E("UB_E4D", "1") != "1" else [])
            + (topinch_steps("R_C_out") if TOPINCH else tipout_steps("R_C_out") if TIPOUT else e4d_steps("R_C_out") if E("UB_E4D", "1") == "1" else []))


class Mon2(Skill):
    """DEV monitor: front-sheet angle, wrapper pose, pad in the wrapper frame, hand forces."""
    name = "mon2"
    claims = ()

    def __init__(self, T=75.0, every=0.25):
        self.T, self.every, self.timeout_s = T, every, T + 5

    def start(self, ctx):
        self.t0, self.tn = ctx.t, ctx.t

    def step(self, ctx):
        if ctx.t >= self.tn:
            self.tn += self.every
            wp_, wR_ = wr_frame(ctx)
            pad = np.asarray(ctx.scene.obj("bandage").pos, float)
            ti = tip_now(ctx, "R")
            print(f"M2 t {ctx.t:6.2f} fq {flap_q_w(ctx):6.1f} wr {np.round(1e3 * wp_, 1).tolist()} wx {np.round(wR_[:, 0], 2).tolist()} "
                  f"pad_w {np.round(1e3 * (wR_.T @ (pad - wp_)), 1).tolist()} Ri_w {np.round(1e3 * (wR_.T @ (ti - wp_)), 1).tolist()} "
                  f"fLw {FH.link_force(ctx, 'L', WR_PARTS):.2f} fRw {FH.link_force(ctx, 'R', WR_PARTS):.2f} fRfront {FH.link_force(ctx, 'R', 'wrapper_front'):.2f} fRback {FH.link_force(ctx, 'R', 'wrapper'):.2f} "
                  f"fRb {FH.link_force(ctx, 'R', ('bandage', 'bandage_m', 'bandage_p')):.2f} fRt {FH.link_force(ctx, 'R', ('tab_1', 'tab_2')):.2f}", flush=True)
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


# ---------------------------------------------------------------- stage E4d: the strip drawn out of the opened wrapper
# The right hand re-takes the pick's tip pinch at the wrapper's top end (same pose relative to the wrapper), now with the thumb
# on the strip's outer face (the front sheet is open) and index + middle behind the back sheet; then draws straight out along the
# wrapper's axis: the thumb's grip (hand-paper friction 1.0) beats the strip-sheet friction (0.5), the fingers slide off the back
# sheet's top and close on the strip's top end (+ tab_2). E4: the pad >= 86 mm from the wrapper's centre, the hand on it.
STRIP = ("bandage", "bandage_m", "bandage_p")
E4D_DRAW = float(E("UB_E4DD", "0.11"))
E4D_DZ = float(E("UB_E4DZ", "-0.0005"))
E4D_DX = float(E("UB_E4DX", "0.0"))


def strip_grasp(ctx, v, xw, Tm=None, als=None, verbose=False):
    """Best R tip pinch on the hanging strip end (verts v), optionally after a rigid move Tm = (Rm, pivot, dp)."""
    pk = pick_plan(ctx)
    sh, qo = pk["sh"], pk["q_open"]
    if E("UB_E4DSO", ""):
        qo = sh.q(float(E("UB_E4DSO", "")))      # a wider open aperture around the hanging strip
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    if Tm is not None:
        Rm, pv, dp = Tm
        v = (Rm @ (v - pv).T).T + pv + dp
        xw = Rm @ xw
    a_s = FH.unit(v[-1] - v[-3])
    n0 = FH.unit(xw - (xw @ a_s) * a_s)
    tgt = v[-1] - float(E("UB_E4DSD", "0.008")) * a_s
    best = None
    for sg in json.loads(E("UB_E4DSG", "[1, -1]")):
        for al in (als if als is not None else json.loads(E("UB_E4DSAL", "[-60, -30, 0, 30, 60, 90, -90]"))):
            dd = FH.rot_about(n0, D(al)) @ (-a_s)
            Rh = FH.frame(sh.u, sg * n0, sh.d, dd)
            Ps = Pose(tgt - Rh @ sh.c, Rh)
            ch_ = FH.chain(ctx, "R", [Pose(Ps.p - 0.04 * dd, Rh), Ps], [qo] * 2, ko)
            hh = min(hands_gap(ctx, x[0]) for x in ch_)
            sc = max(errs(ch_)) + max(0.0, 10.0 - hh)
            if verbose:
                print("UB sg cand", sg, al, errs(ch_), round(hh, 1), flush=True)
            if best is None or sc < best[0] - 0.5:
                best = (sc, ch_, (sg, al), a_s, round(hh, 1))
    return best


TIPOUT = E("UB_TIPOUT", "0") == "1"
TOPINCH = E("UB_TOPINCH", "0") == "1"   # R waits with an open pinch across the strip's exit path (not a palm catch)     # tip the opened wrapper so the strip slides out onto R's waiting palm
LMOVE = json.loads(E("UB_LMOVE", "null"))     # [dp, yaw, pitch, roll] the L arm moves the held wrapper once the hook is out


from _lib import counterhold as CH  # noqa: E402  (needed here for ArmMove)


class ArmMove(CH.ArmKeep):
    """DEV: CH.ArmKeep that, once step UB_LMOVEAFTER is done, carries the held wrapper by the rigid move LMOVE about
    its centre (L wrist IK at plan time, min-jerk joint blend over UB_LMOVET s), then keeps the new arm pose."""
    def start(self, ctx):
        super().start(ctx)
        self.q0, self.q1, self.ts = None, None, None

    def step(self, ctx):
        from hoigenbench.skills.reach import write
        bb = ctx.blackboard
        if bb.get(self.key + "_end") or bb.get(self.key + "_released"):
            return Status.DONE
        if TIPOUT:
            k = bb.get("to_k", 0)
            if self.q1 is None and k < 2 and done(ctx, ("R_C_out", "R_D_down" if TOPINCH else "R_T_catch")[k]):
                cl = tipout_move(ctx, k)
                self.q0 = dict(self.q)
                self.q1 = {kk: float(cl[0][0][kk]) for kk in self.q if kk in cl[0][0]}
                self.ts = ctx.t
            if self.q1 is not None:
                T = float(E("UB_TOMT", "2.0")) if k == 0 else float(E("UB_TOMT2", "2.0"))
                u = min(1.0, (ctx.t - self.ts) / T)
                s_ = u * u * u * (10 - 15 * u + 6 * u * u)
                self.q = {kk: self.q0[kk] + s_ * (self.q1.get(kk, self.q0[kk]) - self.q0[kk]) for kk in self.q0}
                if u >= 1.0:
                    bb[f"to_done{k}"] = True
                    bb[f"to_t{k}"] = ctx.t
                    bb["to_k"] = k + 1
                    self.q1 = None
            write(ctx, self.q)
            return Status.RUNNING
        if self.q1 is None and done(ctx, E("UB_LMOVEAFTER", "R_C_out")):
            wp, wR = wr_frame(ctx)
            W = wrist_meas(ctx, "L")
            if True:
                dp, yw_, pt, rl = LMOVE
                Rm = FH.rot_about(np.array([0.0, 1.0, 0.0]), D(rl)) @ FH.rot_about(np.array([1.0, 0.0, 0.0]), D(pt)) @ FH.rot_about(UP, D(yw_))
            PL = Pose(Rm @ (W.p - wp) + wp + np.asarray(dp, float), Rm @ W.R)
            cl = FH.chain(ctx, "L", [PL], [commanded(ctx, FH.hand_names(ctx.info, "L"))], FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False))
            ctx.kin.sync(ctx.obs["mj_qpos"])
            self.q0 = dict(self.q)
            self.q1 = {k: float(cl[0][0][k]) for k in self.q if k in cl[0][0]}
            self.ts = ctx.t
            print("UB lmove errs", errs(cl), "move", LMOVE, flush=True)
        if self.q1 is not None:
            T = float(E("UB_LMOVET", "2.0"))
            u = min(1.0, (ctx.t - self.ts) / T)
            s_ = u * u * u * (10 - 15 * u + 6 * u * u)
            self.q = {k: self.q0[k] + s_ * (self.q1.get(k, self.q0[k]) - self.q0[k]) for k in self.q0}
            if u >= 1.0:
                bb["lmove_done"] = True
                bb.setdefault("lmove_t", ctx.t)
        write(ctx, self.q)
        return Status.RUNNING


def strip_probe(ctx):
    """DEV: L moves the held wrapper rigidly (about the wrapper centre: yaw about world z, then pitch about world x,
    plus dp); per move: L's IK error for its moved wrist, the best R strip-end pinch (errs, hand gap)."""
    wp, wR = wr_frame(ctx)
    v = np.asarray(ctx.obs["extra"]["bandage_verts"], float).reshape(-1, 3)
    WL_ = wrist_meas(ctx, "L")
    hl = commanded(ctx, FH.hand_names(ctx.info, "L"))
    kol = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    for dp in json.loads(E("UB_SPDP", "[[0,0,0]]")):
        for yw_ in json.loads(E("UB_SPYAW", "[0]")):
            for pt in json.loads(E("UB_SPPIT", "[0]")):
                for rl in json.loads(E("UB_SPROL", "[0]")):
                    Rm = FH.rot_about(np.array([0.0, 1.0, 0.0]), D(rl)) @ FH.rot_about(np.array([1.0, 0.0, 0.0]), D(pt)) @ FH.rot_about(UP, D(yw_))
                    dpv = np.asarray(dp, float)
                    PL = Pose(Rm @ (WL_.p - wp) + wp + dpv, Rm @ WL_.R)
                    cl = FH.chain(ctx, "L", [PL], [hl], kol)
                    HH_LQ[0] = cl[0][0]
                    b = strip_grasp(ctx, v, wR[:, 0], (Rm, wp, dpv))
                    HH_LQ[0] = None
                    print("UB sprobe dp", dp, "yaw", yw_, "pitch", pt, "roll", rl, "L err", errs(cl), "R", (round(b[0], 1), errs(b[1]), b[2], "hh", b[4]),
                          "a_s", np.round(b[3], 2).tolist(), flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


def e4d_plan(ctx):
    bb = ctx.blackboard
    if "e4d" in bb:
        return bb["e4d"]
    if E("UB_SPROBE", "0") == "1":
        strip_probe(ctx)
    pk = pick_plan(ctx)
    wp, wR = wr_frame(ctx)
    pr, Rr = pk["Prel"]
    xw, zw = wR[:, 0], wR[:, 2]
    P = Pose(wp + wR @ pr + E4D_DZ * zw + E4D_DX * xw, wR @ Rr)
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    qo = pk["q_open"]
    if E("UB_E4DS", "0") == "1":      # the strip's free half hangs out of the opened wrapper: R pinches its end
        v = np.asarray(ctx.obs["extra"]["bandage_verts"], float).reshape(-1, 3)
        best = strip_grasp(ctx, v, xw, verbose=True)
        a_s = best[3]
        print("UB e4ds chosen", best[2], "errs", errs(best[1]), "hh", best[4], flush=True)
        ch = best[1]
        ctx.kin.sync(ctx.obs["mj_qpos"])
        bb["e4d"] = dict(k_in=[ch[0][0]], k_dn=[ch[1][0]], ko=ko, xw=FH.unit(float(E("UB_E4DSA", "1.0")) * a_s + float(E("UB_E4DSB", "0.0")) * xw), zw=0.0 * zw)
        return bb["e4d"]
    pre = Pose(P.p + 0.04 * xw + 0.01 * zw, P.R)
    ch = FH.chain(ctx, "R", [pre, P], [qo] * 2, ko)
    print("UB e4d errs", errs(ch), "clear", [hand_clear(ctx, "R", x[0], skip_index=False) for x in ch], flush=True)
    bb["e4d"] = dict(k_in=[ch[0][0]], k_dn=[ch[1][0]], ko=ko, xw=xw, zw=zw)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return bb["e4d"]


def e4d_touch(ctx):
    th = FH.link_force(ctx, "R", STRIP + ("tab_1", "tab_2"), finger="thumb")
    ba = FH.link_force(ctx, "R", WR_PARTS + STRIP + ("tab_2",), finger="index") + FH.link_force(ctx, "R", WR_PARTS + STRIP + ("tab_2",), finger="middle")
    return th >= 0.5 and ba >= 0.5


def e4d_draw_knots(ctx):
    b = e4d_plan(ctx)
    W = wrist_cmd(ctx, "R")
    hq = commanded(ctx, FH.hand_names(ctx.info, "R"))
    ks = [Pose(W.p + f * E4D_DRAW * b["xw"] + 0.02 * f * f * b["zw"], W.R) for f in (0.3, 0.65, 1.0)]
    ch = FH.chain(ctx, "R", ks, [hq] * 3, b["ko"])
    print("UB e4d draw errs", errs(ch), flush=True)
    return [x[0] for x in ch]


def e4d_steps(after):
    return [Step("R_D_reach", FH.JointPath("R", tb(lambda c: e4d_plan(c)["k_in"]), T=1.4, hold_s=0.1, stiff={"R_arm": 1.0}, name="R_D_reach"),
                 lane="R", after=after, when=lambda c: (not LMOVE) or bool(c.blackboard.get("lmove_done"))),
            Step("R_D_down", FH.JointPath("R", tb(lambda c: e4d_plan(c)["k_dn"]), T=0.9, hold_s=0.1, stiff={"R_arm": 1.0}, name="R_D_down"),
                 lane="R", after="R_D_reach"),
            Step("R_D_close", FK.LazyHandTo("R", lambda c: pick_plan(c)["sh"].q(float(E("UB_E4DC", "-0.002"))), T=0.9, efforts=EFF("R"),
                                            until=e4d_touch, name="R_D_close"), lane="R", after="R_D_down"),
            Step("R_D_sq", FK.LazyHandTo("R", lambda c: pick_plan(c)["sh"].q(float(E("UB_E4DSQ", "-0.005"))), T=0.5, efforts=EFF("R"),
                                         name="R_D_sq"), lane="R", after="R_D_close"),
            Step("R_D_draw", FH.JointPath("R", tb(e4d_draw_knots), T=float(E("UB_E4DT", "2.0")), efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=0.3,
                                          name="R_D_draw"), lane="R", after="R_D_sq"),
            Step("R_D_hold", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=40.0, name="R_D_hold", timeout_s=45.0),
                 lane="R", after="R_D_draw")]


# ---------------------------------------------------------------- tip-out catch (opt-in UB_TIPOUT=1, DEV)
def tipout_move(ctx, k):
    """L's two turns of the held wrapper about its fold axis y_w: k=0 about its centre until x_w's world z = UB_TOX1 (the
    opening level, the strip stays); k=1 about the opening's exit point until x_w's z = UB_TOX2 (opening down: the strip
    slides out onto R's palm). The front sheet stays facing down (z_w . down > 0). Returns (Rm, pivot)."""
    wp, wR = wr_frame(ctx)
    tz = float(E("UB_TOX1", "0.1")) if k == 0 else float(E("UB_TOX2", "-0.6"))
    pv = wp if k == 0 else (topinch_edge(ctx)[0] if TOPINCH else wp + wR @ np.asarray(json.loads(E("UB_TOEX", "[0.046, 0, 0.02]")), float))
    W = wrist_meas(ctx, "L")
    hl = commanded(ctx, FH.hand_names(ctx.info, "L"))
    kol = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    best = None
    for th in np.arange(-150.0, 150.1, 2.5):
        Rm = FH.rot_about(wR[:, 1], D(th))
        R2 = Rm @ wR
        if float(R2[2, 2]) > -0.2:      # z_w must keep pointing down (front sheet below)
            continue
        sc = abs(float(R2[2, 0]) - tz) * 100.0 + abs(th) * 0.02
        if best is None or sc < best[0]:
            best = (sc, th, Rm)
    sc, th, Rm = best
    dp = np.asarray(json.loads(E("UB_TODP", "[0, 0, 0]")), float) if k == 0 else np.zeros(3)
    PL = Pose(Rm @ (W.p - pv) + pv + dp, Rm @ W.R)
    cl = FH.chain(ctx, "L", [PL], [hl], kol)
    print("UB tipout move", k, "th", th, "xz", round(float((Rm @ wR)[2, 0]), 2), "L errs", errs(cl), flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return cl


def tipout_plan(ctx):
    """R's cupped palm UB_TODZ below and UB_TOOUT beyond the opening's exit point (measured wrapper, after L's first turn),
    palm up; finger heading by IK + hand gap (+ a small preference for pointing along the outflow)."""
    bb = ctx.blackboard
    if "tipout" in bb:
        return bb["tipout"]
    wp, wR = wr_frame(ctx)
    ex = wp + wR @ np.asarray(json.loads(E("UB_TOEX", "[0.046, 0, 0.02]")), float)
    xh = FH.unit(np.array([wR[0, 0], wR[1, 0], 0.0]))
    palm = ex + float(E("UB_TOOUT", "0.02")) * xh + np.array([0.0, 0.0, -float(E("UB_TODZ", "0.04"))])
    hq = CUP("R", *json.loads(E("UB_TOCUP", "[0.25, 0.3]")))
    heel, n_loc, f_loc = PM.heel_local(ctx, "R", hq)
    pc = heel + 0.040 * f_loc
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    if E("UB_TOPROBE", "0") == "1":
        out = []
        for dx in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
            for dy in (-0.10, -0.05, 0.0, 0.05):
                for dz in (0.0, 0.05, 0.10, 0.15):
                    for tl in (0, 30, 50):
                        nup = FH.unit(math.cos(D(tl)) * UP - math.sin(D(tl)) * xh)
                        res = []
                        for yw_ in range(0, 360, 60):
                            fwd = np.array([math.cos(D(yw_)), math.sin(D(yw_)), 0.0])
                            R = FH.frame(n_loc, nup, f_loc, fwd)
                            ch = FH.chain(ctx, "R", [Pose(palm + np.array([dx, dy, dz]) - R @ pc, R)], [hq], ko)
                            res.append((errs(ch)[0], yw_))
                        out.append((min(res)[0], min(res)[1], tl, [dx, dy, dz]))
        out.sort(key=lambda r: r[0])
        for r in out[:25]:
            print("UB toprobe", r, flush=True)
    rb = None
    for yw_ in json.loads(E("UB_TOYAW", "[0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]")):
        fwd = np.array([math.cos(D(yw_)), math.sin(D(yw_)), 0.0])
        nup = FH.unit(math.cos(D(float(E("UB_TOTILT", "0")))) * UP - math.sin(D(float(E("UB_TOTILT", "0")))) * xh)
        R = FH.frame(n_loc, nup, f_loc, fwd)
        P = Pose(palm - R @ pc, R)
        via = Pose(P.p + np.array([0.0, 0.0, -0.03]) + 0.04 * xh, R)
        ch = FH.chain(ctx, "R", [via, P], [hq, hq], ko)
        hh = min(hands_gap(ctx, x[0]) for x in ch)
        s2 = max(errs(ch)) + max(0.0, 15.0 - hh) + 2.0 * (1.0 - float(fwd @ xh))
        print("UB tipout cand yaw", yw_, "errs", errs(ch), "hh", round(hh, 1), flush=True)
        if rb is None or s2 < rb[0]:
            rb = (s2, yw_, ch, P, hh)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    aw = xh
    print("UB tipout plan exit", np.round(1e3 * ex).tolist(), "palm", np.round(1e3 * palm).tolist(), "R yaw", rb[1], "errs", errs(rb[2]),
          "hh", round(rb[4], 1), flush=True)
    bb["tipout"] = dict(knots=[x[0] for x in rb[2]], P=rb[3], ko=ko, aw=aw, hq=hq)
    return bb["tipout"]


def tipout_away_knots(ctx):
    to = tipout_plan(ctx)
    hq = commanded(ctx, FH.hand_names(ctx.info, "R"))
    W = wrist_cmd(ctx, "R")
    d = float(E("UB_TOAWD", "0.10"))
    ks = [Pose(W.p + f * d * to["aw"] + np.array([0.0, 0.0, 0.015 * f]), W.R) for f in (0.35, 0.7, 1.0)]
    ch = FH.chain(ctx, "R", ks, [hq] * 3, to["ko"])
    print("UB tipout away errs", errs(ch), flush=True)
    return [x[0] for x in ch]



def fold_now(ctx):
    return float(ctx.obs.get("extra", {}).get("wrapper_fold_q", 0.0))


def topinch_edge(ctx):
    """The front sheet's free edge (world, mid-width) and its fold angle, from the measured wrapper."""
    wp, wR = wr_frame(ctx)
    G = e4c_geo(ctx)
    a_loc = wR.T @ (G["anc"] - wp)
    q = fold_now(ctx)
    return wp + wR @ (a_loc + float(E("UB_TOSL", "0.093")) * np.array([math.cos(q), 0.0, math.sin(q)])), q


def topinch_plan(ctx):
    """After L's first turn: L's second turn (about the front sheet's free edge) is predicted; R's open thumb-index pinch
    is placed UB_TOJO beyond that edge along the strip's outflow, closing across the sheet (strip_grasp), so the sliding
    strip enters the jaws; the draw then pulls along the outflow."""
    bb = ctx.blackboard
    if "e4d" in bb:
        return bb["e4d"]
    wp, wR = wr_frame(ctx)
    pv, q = topinch_edge(ctx)
    tz = float(E("UB_TOX2", "-0.6"))
    best = None
    for th in np.arange(-150.0, 150.1, 2.5):
        Rm = FH.rot_about(wR[:, 1], D(th))
        R2 = Rm @ wR
        if float(R2[2, 2]) > -0.2:
            continue
        sc = abs(float(R2[2, 0]) - tz) * 100.0 + abs(th) * 0.02
        if best is None or sc < best[0]:
            best = (sc, th, Rm)
    _, th, Rm = best
    R2 = Rm @ wR
    a_s = R2 @ np.array([math.cos(q), 0.0, math.sin(q)])
    n_s = R2 @ np.array([-math.sin(q), 0.0, math.cos(q)])
    tgt = pv + float(E("UB_TOJO", "0.015")) * a_s - float(E("UB_TOJN", "0.002")) * n_s
    dsd = float(E("UB_E4DSD", "0.008"))
    v = np.stack([tgt + (dsd - 0.02) * a_s, tgt + (dsd - 0.01) * a_s, tgt + dsd * a_s])
    W = wrist_meas(ctx, "L")
    cl = FH.chain(ctx, "L", [Pose(Rm @ (W.p - pv) + pv, Rm @ W.R)], [commanded(ctx, FH.hand_names(ctx.info, "L"))],
                  FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False))
    HH_LQ[0] = cl[0][0]
    b = strip_grasp(ctx, v, n_s, verbose=True)
    HH_LQ[0] = None
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    print("UB topinch q", round(math.degrees(q), 1), "th", th, "edge", np.round(1e3 * pv).tolist(), "a_s", np.round(a_s, 2).tolist(), "chosen", b[2],
          "errs", errs(b[1]), "hh", b[4], "L errs", errs(cl), flush=True)
    ch = b[1]
    bb["e4d"] = dict(k_in=[ch[0][0]], k_dn=[ch[1][0]], ko=ko, xw=FH.unit(a_s + float(E("UB_TODRZ", "0.0")) * UP), zw=0.0 * a_s)
    return bb["e4d"]


def topinch_steps(after):
    wait = float(E("UB_TOWAIT", "1.0"))
    return [Step("R_D_reach", FH.JointPath("R", tb(lambda c: topinch_plan(c)["k_in"]), T=1.4, hold_s=0.1, stiff={"R_arm": 1.0}, name="R_D_reach"),
                 lane="R", after=after, when=lambda c: bool(c.blackboard.get("to_done0"))),
            Step("R_D_down", FH.JointPath("R", tb(lambda c: topinch_plan(c)["k_dn"]), T=0.9, hold_s=0.1, stiff={"R_arm": 1.0}, name="R_D_down"),
                 lane="R", after="R_D_reach"),
            Step("R_D_wait", FH.JointPath("R", keep_fn("R"), T=0.1, hold_s=0.1, stiff={"R_arm": 1.0}, name="R_D_wait"), lane="R", after="R_D_down",
                 when=lambda c: bool(c.blackboard.get("to_done1")) and c.t >= c.blackboard.get("to_t1", 1e9) + wait),
            Step("R_D_close", FK.LazyHandTo("R", lambda c: pick_plan(c)["sh"].q(float(E("UB_E4DC", "-0.002"))), T=0.9, efforts=EFF("R"),
                                            until=e4d_touch, name="R_D_close"), lane="R", after="R_D_wait"),
            Step("R_D_sq", FK.LazyHandTo("R", lambda c: pick_plan(c)["sh"].q(float(E("UB_E4DSQ", "-0.005"))), T=0.5, efforts=EFF("R"),
                                         name="R_D_sq"), lane="R", after="R_D_close"),
            Step("R_D_draw", FH.JointPath("R", tb(e4d_draw_knots), T=float(E("UB_E4DT", "2.0")), efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=0.3,
                                          name="R_D_draw"), lane="R", after="R_D_sq"),
            Step("R_D_hold", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=40.0, name="R_D_hold", timeout_s=45.0),
                 lane="R", after="R_D_draw")]


class ThumbPress(Skill):
    """Opt-in UB_TOTP: SENSED thumb press of the strip in R's fist. Each tick: the thumb-on-strip force (all thumb
    links, FH.link_force); while under target_N the thumb joints step (rate rad/s) down the numeric gradient of the thumb
    pad's distance to the nearest strip vertex (obs bandage_verts; hand-only FK on the measured arm), capped at past_max
    rad per joint; above cap_N they back off. DONE after hold_s at >= target_N or at timeout_s; self.q (thumb offsets)
    stays commanded (later keep_fn knots keep it)."""
    name = "thumb_press"

    def __init__(self, side="R", obj="bandage", *, target_N=1.0, cap_N=4.0, rate=0.6, past_max=0.8, hold_s=0.3, timeout_s=3.0, name=None):
        self.side, self.obj, self.tN, self.cN, self.rate, self.pm, self.hold_s, self.to = side, obj, target_N, cap_N, rate, past_max, hold_s, timeout_s
        self.claims = (f"{side}_hand",)
        if name:
            self.name = name

    def _pad(self, ctx, q):
        import mujoco
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(q); k._fk()
        b = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_BODY, ("Right" if self.side == "R" else "Left") + "HandThumb3_pad")
        gs = [g for g in range(k.m.ngeom) if k.m.geom_bodyid[g] == b]
        p = np.mean([k.d.geom_xpos[g] for g in gs], axis=0) if gs else np.asarray(k.d.xpos[b], float)
        return np.asarray(p, float)

    def start(self, ctx):
        names = FH.hand_names(ctx.info, self.side)
        self.q = dict(commanded(ctx, names)); self.q0 = dict(self.q)
        self.J = [n for n in names if "thumb" in n]
        self.t0 = self.tp = ctx.t; self.t_ok = None; self.Fmax = 0.0
        ctx.mark(skill=self.name, event="start", target_N=self.tN, joints=self.J)

    def step(self, ctx):
        dt = max(ctx.t - self.tp, 1e-3); self.tp = ctx.t
        F = float(FH.link_force(ctx, self.side, self.obj, finger="thumb")); self.Fmax = max(self.Fmax, F)
        if F < self.tN:
            v = np.asarray(ctx.obs["extra"]["bandage_verts"], float).reshape(-1, 3)
            p0 = self._pad(ctx, self.q)
            tgt = v[int(np.argmin(np.linalg.norm(v - p0, axis=1)))]
            d0 = float(np.linalg.norm(p0 - tgt)); g = {}
            for j in self.J:
                qq = dict(self.q); qq[j] += 0.01
                g[j] = (float(np.linalg.norm(self._pad(ctx, qq) - tgt)) - d0) / 0.01
            n = math.sqrt(sum(x * x for x in g.values())) or 1.0
            for j in self.J:
                self.q[j] = float(np.clip(self.q[j] - self.rate * dt * g[j] / n, self.q0[j] - self.pm, self.q0[j] + self.pm))
            self.t_ok = None
        elif F > self.cN:
            bo = float(E("UB_TPBO", "0"))      # back-off rate (rad/s) toward the start pose when over cap_N (0 = old slow decay)
            for j in self.J:
                self.q[j] = self.q[j] + (float(np.clip(self.q0[j] - self.q[j], -bo * dt, bo * dt)) if bo > 0 else 0.3 * (self.q0[j] - self.q[j]) * dt)
        else:
            self.t_ok = self.t_ok or ctx.t
        ctx.kin.sync(ctx.obs["mj_qpos"])
        from hoigenbench.skills.reach import write
        write(ctx, self.q)
        if (self.t_ok is not None and ctx.t - self.t_ok >= self.hold_s) or ctx.t - self.t0 >= self.to:
            ctx.blackboard["tp_done"] = True
            ctx.mark(skill=self.name, event="done", F=round(F, 2), Fmax=round(self.Fmax, 2), ok=self.t_ok is not None,
                     dq={j: round(self.q[j] - self.q0[j], 3) for j in self.J})
            return Status.DONE
        return Status.RUNNING


class E5Probe(Skill):
    """DEV gate (opt-in UB_E5PROBE): padpinch.plan for L on each tab's outer grab edge (a: tab only, b: tab + strip end
    sandwich), IK with L keep-outs (other arm on); prints candidates; then DONE (no motion)."""
    name = "e5probe"
    claims = ()

    def start(self, ctx):
        from _lib import padpinch as PD
        import json as _j
        ko = FH.keep_outs(ctx, "L", finger_table_m=0.0)
        v = np.asarray(ctx.obs["extra"]["bandage_verts"], float).reshape(-1, 3)
        for tn, sg in (("tab_1", -1.0), ("tab_2", 1.0)):
            pos, R = PD.obj_pose(ctx, tn)
            zs = (v - pos) @ R[:, 2]
            print("E5P", tn, "pos_mm", np.round(pos * 1e3, 1).tolist(), "z_w", np.round(R[:, 2], 2).tolist(), "strip verts z in tab frame mm", np.round(zs * 1e3, 1).tolist(), flush=True)
            for lab, half, off in (("edge", (0.0010, 0.0095, 0.0003), (sg * 0.0117, 0.0, 0.0)), ("sandwich", (0.006, 0.0095, 0.0011), (sg * 0.006, 0.0, 0.0))):
                try:
                    gs = PD.plan(ctx, "L", half, 2, sign=1, fingers=1, pose=(pos + R @ np.asarray(off), R), ko=ko, top=4, phis=np.radians(np.arange(0, 360, 45)))
                    for g in gs[:3]:
                        r = g.report()
                        print("E5P", tn, lab, "phi", r["phi"], "cost", r["cost"], "ik", r["ik"], "clear", r["clear_mm"][:2], flush=True)
                except Exception as ex:
                    print("E5P", tn, lab, "ERR", repr(ex)[:200], flush=True)
        ctx.kin.sync(ctx.obs["mj_qpos"])

    def step(self, ctx):
        return Status.DONE


E5 = E("UB_E5", "0") == "1"       # DEV: L lets the wrapper go, pad-pinches tab_1's outer grab edge, squeezes, pulls it off along the strip


def e5_plan(c):
    if "e5" in c.blackboard:
        return c.blackboard["e5"]
    from _lib import padpinch as PD
    tn = E("UB_E5TAB", "tab_1"); sg = -1.0 if tn == "tab_1" else 1.0
    pos, R = PD.obj_pose(c, tn)
    pc = pos + R @ np.array([sg * float(E("UB_E5OFF", "0.0117")), 0.0, 0.0])
    ko = FH.keep_outs(c, "L", finger_table_m=0.0)
    gs = PD.plan(c, "L", (0.0010, 0.0095, 0.0003), 2, sign=1, fingers=1, pose=(pc, R), ko=ko, top=4, phis=np.radians(np.arange(0, 360, float(E("UB_E5PHS", "45")))))
    g = min(gs, key=lambda g_: g_.ik["err_mm"] + 2.0 * g_.ik["rot_deg"])
    P, Ppre = g.wrist(pc, R), g.wrist(pc, R, back=float(E("UB_E5BACK", "0.03")))
    pull = Pose(np.asarray(P.p, float) + float(E("UB_E5PULL", "0.04")) * sg * R[:, 0] + float(E("UB_E5LIFT", "0.0")) * np.array([0, 0, 1.0]), P.R)
    ch = FH.chain(c, "L", [Ppre, P, pull], [g.q_open(), g.q_open(), g.q()], ko)
    print("E5 plan", tn, "phi", g.report()["phi"], "ik", g.ik, "chain errs", errs(ch), flush=True)
    c.blackboard["e5"] = dict(g=g, k=[x[0] for x in ch], tn=tn, sg=sg, R=R)
    return c.blackboard["e5"]


def e5_pull_knots(c):
    b = e5_plan(c)
    W = wrist_meas(c, "L")
    ko = FH.keep_outs(c, "L", finger_table_m=0.0)
    d = float(E("UB_E5PULL", "0.04")) * b["sg"] * b["R"][:, 0] + float(E("UB_E5LIFT", "0.0")) * np.array([0, 0, 1.0])
    ch = FH.chain(c, "L", [Pose(np.asarray(W.p, float) + 0.5 * d, np.asarray(W.R, float)), Pose(np.asarray(W.p, float) + d, np.asarray(W.R, float))],
                  [commanded(c, FH.hand_names(c.info, "L"))] * 2, ko)
    print("E5 pull errs", errs(ch), flush=True)
    return [x[0] for x in ch]


def e5_steps(after):
    from _lib import squeeze as SQ
    return [Step("L_E5_open", FK.LazyHandTo("L", lambda c: e5_plan(c)["g"].q_open(0.02, 0.02), T=0.6, name="L_E5_open"), lane="L", after=after),
            Step("L_E5_reach", FH.JointPath("L", tb(lambda c: e5_plan(c)["k"][:2]), T=float(E("UB_E5T", "2.0")), hold_s=0.2, stiff={"L_arm": 1.0}, name="L_E5_reach"),
                 lane="L", after="L_E5_open"),
            Step("L_E5_close", FK.LazyHandTo("L", lambda c: e5_plan(c)["g"].q(), T=0.5, name="L_E5_close"), lane="L", after="L_E5_reach"),
            Step("L_E5_sq", SQ.Squeeze("L", lambda: None, ("thumb", "index"), target_N=float(E("UB_E5N", "3.0")), timeout_s=2.0, drift_mm=50.0, drift_deg=120.0, name="L_E5_sq")
                 if False else FK.LazyHandTo("L", lambda c: e5_plan(c)["g"].q(0.004, 0.004), T=0.4, name="L_E5_sq"), lane="L", after="L_E5_close"),
            Step("L_E5_pull", FH.JointPath("L", tb(e5_pull_knots), T=float(E("UB_E5PT", "1.5")), hold_s=0.5, stiff={"L_arm": 1.0}, name="L_E5_pull"),
                 lane="L", after="L_E5_sq"),
            Step("L_E5_hold", FH.JointPath("L", keep_fn("L"), T=0.1, hold_s=30.0, stiff={"L_arm": 1.0}, name="L_E5_hold", timeout_s=35.0),
                 lane="L", after="L_E5_pull", **({"when": lambda c: c.blackboard.setdefault("e5_pulled", c.t) or True,
                                                   "until": lambda c: c.blackboard.get("r_shed") is not None} if E6TBL else {}))] + (e6t_steps() if E6TBL else [])


def tipout_steps(after):
    wait = float(E("UB_TOWAIT", "1.5"))
    return [Step("R_T_catch", FH.JointPath("R", tb(lambda c: tipout_plan(c)["knots"]), T=float(E("UB_TOCT", "1.6")), hold_s=0.3, stiff={"R_arm": 1.0},
                                           name="R_T_catch"), lane="R", after=after,
                 when=lambda c: bool(c.blackboard.get("to_done0"))),
            Step("R_T_wait", FH.JointPath("R", keep_fn("R"), T=0.1, hold_s=0.2, stiff={"R_arm": 1.0}, name="R_T_wait"), lane="R", after="R_T_catch",
                 when=lambda c: bool(c.blackboard.get("to_done1")) and c.t >= c.blackboard.get("to_t1", 1e9) + wait),
            Step("R_T_cup", FK.LazyHandTo("R", lambda c: {**CUP("R", *json.loads(E("UB_TOSHUT", "[0.6, 0.9]"))), **{"R_" + k_: v_ for k_, v_ in json.loads(E("UB_TOTH", "{}")).items()}}, T=0.6, efforts=EFF("R"), name="R_T_cup"),
                 lane="R", after="R_T_wait"),
            Step("R_T_away", FH.JointPath("R", tb(tipout_away_knots), T=float(E("UB_TOAT", "1.6")), hold_s=0.3, stiff={"R_arm": 1.0}, name="R_T_away"),
                 lane="R", after="R_T_cup"),
            *([Step("R_T_sq", __import__("_lib.squeeze", fromlist=["Squeeze"]).Squeeze("R", "bandage", tuple(json.loads(E("UB_TOSQ", "[]"))),
                    target_N=float(E("UB_TOSQN", "1.5")), hold_s=0.3, timeout_s=float(E("UB_TOSQT", "3.0")), past_max=float(E("UB_TOSQPM", "0.6")), drift_mm=float(E("UB_TOSQD", "5.0")), drift_deg=float(E("UB_TOSQDD", "10.0")),
                    name="R_T_sq"), lane="R", after="R_T_away")] if E("UB_TOSQ", "") else []),
            *([Step("e5probe", E5Probe(), lane="e5probe", when=lambda c: c.t >= float(E("UB_E5PROBE", "1e9")))] if E("UB_E5PROBE", "") else []),
            *([Step("R_T_tp", ThumbPress("R", "bandage", target_N=float(E("UB_TPN", "1.0")), cap_N=float(E("UB_TPC", "4.0")), rate=float(E("UB_TPR", "0.6")), past_max=float(E("UB_TPPM", "0.8")),
                    timeout_s=float(E("UB_TPT", "3.0")), name="R_T_tp"), lane="R", after="R_T_away")] if E("UB_TOTP", "0") == "1" else []),   # sensed thumb press (opt-in)   # sensed squeeze of the strip in the fist (opt-in)
            Step("R_T_hold", FH.JointPath("R", keep_fn("R"), T=0.1, hold_s=40.0, stiff={"R_arm": 1.0}, name="R_T_hold", timeout_s=45.0),
                 **({"until": lambda c: c.blackboard.get("e5_pulled") is not None and c.t >= c.blackboard["e5_pulled"] + float(E("UB_E6W0", "1.0"))} if E6TBL else {}),
                 lane="R", after="R_T_tp" if E("UB_TOTP", "0") == "1" else "R_T_sq" if E("UB_TOSQ", "") else "R_T_away")]


# ---------------------------------------------------------------- the counter-hold (reference/_lib/counterhold.py)
from _lib import counterhold as CH  # noqa: E402


class IdleHold(CH.ShapeHold):
    """DEV: ShapeHold whose idle digits (ring / little) blend to UB_IDLEQ (json {joint suffix: rad}, e.g.
    {"ring_mcp_flex": 0.0, "ring_curl": 1.6, ...}) over UB_IDLET s once step UB_IDLEAFTER is done; thumb / index /
    middle keep their per-digit force loops."""
    def _write(self, ctx, ap, scale=1.0):
        from hoigenbench.skills.reach import grip_effort, write
        q = dict(self.sh.q(ap))
        for f in self.fingers:
            q[f"{self.side}_{f}_mcp_flex"] = q[f"{self.side}_{f}_mcp_flex"] + scale * self.dq[f]
        iq = json.loads(E("UB_IDLEQ", "{}"))
        if iq and ctx.blackboard.get("steps", {}).get(E("UB_IDLEAFTER", "R_up")) == "done":
            t0 = ctx.blackboard.setdefault("_idle_t0", ctx.t)
            u = min(1.0, (ctx.t - t0) / float(E("UB_IDLET", "0.6")))
            u = u * u * (3.0 - 2.0 * u)
            for j, v in iq.items():
                k = f"{self.side}_{j}"
                q[k] = (1.0 - u) * float(q.get(k, v)) + u * float(v)
        grip_effort(ctx, self.side, self.efforts, ("thumb",) + self.fingers, 0.3)
        write(ctx, q)
CH_A = float(E("UB_CHA", "0.012")); CH_Z = float(E("UB_CHZ", "-0.0035")); CH_F = float(E("UB_CHF", "6")); CH_NF = int(E("UB_CHNF", "2"))
CH_HALF = (0.044, 0.020, 0.0003)
HOOK_P, HOOK_F = (0.048, 0.001, 0.0025), (0.0, 0.0, 0.65)       # the hook's contact (wrapper frame) and the seal's peel force there


def ch_plan(ctx):
    bb = ctx.blackboard
    if "ch_plan" in bb:
        return bb["ch_plan"]
    wp, wR = wr_frame(ctx)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0, other_arm=False)
    obst = [((0.0025, 0.0, 0.0022), np.eye(3), (0.0465, 0.0195, 0.0014))]                 # the front sheet (must stay free)
    if E("UB_CHRB", "1") == "1":
        hb = CH.hand_box(ctx, "R", (wp, wR), half=CH_HALF, near=0.02)
        print("CH R hand boxes", len(hb), "x_min_mm", round(1e3 * min(float(c[0] - h[0]) for c, _, h in hb), 1) if hb else None, flush=True)
        obst += hb
    phis = json.loads(E("UB_CHPHI", "null"))
    gs = CH.edge_hold(ctx, "L", (wp, wR), CH_HALF, at=CH_A, z_off=CH_Z, fingers=CH_NF, obstacles=obst, ko=ko, verbose=6,
                      phis=(None if phis is None else np.radians(phis)), signs=tuple(json.loads(E("UB_CHSG", "[1, -1]"))),
                      **({"hand_axis": json.loads(E("UB_CHHA", ""))} if E("UB_CHHA", "") else {}))
    g = gs[int(E("UB_CHPICK", "0"))]
    pts = g.pads_o()
    print("CH chosen sign", g.sign, "phi", round(math.degrees(g.phi)), "ik", g.ik, "pads_o", [np.round(1e3 * (np.asarray(v) + np.array([0.0, 0.0, CH_Z])), 1).tolist() for v in pts], flush=True)
    P1, P2 = g.wrist(wp, wR, back=0.05), g.wrist(wp, wR, back=0.012)
    ch = FH.chain(ctx, "L", [Pose(np.asarray(L_OFF, float), P1.R), P1, P2], [g.q_open()] * 3, ko)
    print("CH pre errs_mm", errs(ch), "hh_mm", [hands_gap(ctx, x[0]) for x in ch[1:]], flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    bb["ch_plan"] = dict(g=g, knots=[x[0] for x in ch])
    return bb["ch_plan"]


def ch_summary(ctx):
    bb = ctx.blackboard
    return f"max_slide_mm {bb.get('ch_max_mm', -1):.1f} max_rot_deg {bb.get('ch_max_deg', -1):.1f} slid_t {bb.get('ch_slid_t')}"


class ChMon(Skill):
    """DEV print: hold forces per side, clamp force on the front sheet, the watch."""
    name = "chmon"
    claims = ()

    def __init__(self, every=0.5):
        self.every, self.timeout_s = every, 80.0

    def start(self, ctx):
        self.tn = ctx.t

    def step(self, ctx):
        bb = ctx.blackboard
        if not bb.get("ch_arm") and bb.get("ch_held"):
            bb["ch_arm"] = True                                 # the watch's reference = the seated hold, before R lets go
        if ctx.t >= self.tn:
            self.tn = ctx.t + self.every
            print(f"CHM t {ctx.t:6.2f} L>back {CH.hand_force(ctx, 'L', ('wrapper',)):5.1f} L>front {CH.hand_force(ctx, 'L', ('wrapper_front',)):5.1f} "
                  f"R>w {CH.hand_force(ctx, 'R', WR_PARTS):5.1f} fold {math.degrees(float(ctx.obs.get('extra', {}).get('wrapper_fold_q', 0.0))):5.1f} "
                  f"slide {bb.get('ch_slide_mm', -1):5.1f} rot {bb.get('ch_rot_deg', -1):5.1f} F {bb.get('ch_F')} Fg {round(float(bb.get('ch_Fgoal') or 0), 1)} "
                  f"wr {np.round(1e3 * wr_frame(ctx)[0], 1).tolist()} {ch_summary(ctx)}", flush=True)
        return Status.RUNNING


def ch_steps():
    Fh = CH.load_feed(CH_F, float(E("UB_CHGAIN", "1.5")), "R", ("wrapper_front",), F_max=float(E("UB_CHFMAX", "12")), key="ch")
    st = CH.hold_steps("L", "wrapper", lambda c: ch_plan(c)["g"], "ch", pre_knots=tb(lambda c: ch_plan(c)["knots"]), F_goal=CH_F, F_hold=Fh,
                       after="L_box_out", when=lambda c: done(c, "R_turn"), entities=("wrapper",), watch_ref="L",
                       grip_kw=dict(balance=E("UB_CHBAL", "0") == "1"), seat_kw=dict(tries=int(E("UB_CHTRY", "2"))))
    return st + [Step("chmon", ChMon(), lane="chmon")]


# ---------------------------------------------------------------- R opens from its own pick pinch (no re-reach)
# After the pick the right index pad already lies behind the pull edge (contact at x_w 49, z_w 2-3) with the thumb in front
# and the middle on the back sheet. So: thumb + middle let go, the index stays, the wrist sinks a little along -x_w and
# turns about the wrapper's fold (the pull edge's own arc), pushing the front sheet open.
FL_SINK = float(E("UB_FLSINK", "0.002")); FL_DEG = float(E("UB_FLDEG", "25")); KF_T = float(E("UB_FLT", "2.5")); FL_F = float(E("UB_FLF", "10"))
FOLD_ANC = np.array([-0.044, 0.0, 0.00125])                     # the fold hinge in the wrapper frame (s8_bandage.py)


def fl_q(ctx):
    bb = ctx.blackboard
    if "fl_q" not in bb:
        q = dict(commanded(ctx, FH.hand_names(ctx.info, "R")))
        qo = pick_plan(ctx)["q_open"]
        for n, v in qo.items():
            if "thumb" in n or "middle" in n or (E("UB_FLRING", "1") == "1" and ("ring" in n or "little" in n)):
                q[n] = v
        bb["fl_q"] = q
    return bb["fl_q"]


def fl_knots(which):
    def knots(ctx):
        wp, wR = wr_frame(ctx)
        W = wrist_meas(ctx, "R")
        Wp, WR_ = np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()
        ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
        hq = commanded(ctx, FH.hand_names(ctx.info, "R"))
        if which == "sink":
            poses = [Pose(Wp - FL_SINK * wR[:, 0] + float(E("UB_FLIN", "0.0")) * wR[:, 2], WR_)]
        else:
            anc, ax = wp + wR @ FOLD_ANC, -wR[:, 1]
            poses = []
            for th in np.radians(np.linspace(0.0, FL_DEG, 6)[1:]):
                Rt = FH.rot_about(ax, th)
                poses.append(Pose(anc + Rt @ (Wp - anc), Rt @ WR_))
        ch = FH.chain(ctx, "R", poses, [hq] * len(poses), ko)
        print("K13 flick", which, "errs_mm", errs(ch), flush=True)
        return [x[0] for x in ch]
    return knots


def leaf_target(ctx, lead):
    """Tip-centre target (world) behind the front sheet's pull edge at its measured pose (the earlier c0 on the current geometry),
    turned `lead` rad ahead about the fold; once the sheet is 6-16 deg open the tip moves 3 mm down the inner face."""
    G, b = e4c_geo(ctx), e4c_plan(ctx)
    q = float(ctx.obs.get("extra", {}).get("wrapper_fold_q", 0.0))
    extra = float(E("UB_LFIN", "0.007")) * float(np.clip((q - D(float(E("UB_LFQ0", "3")))) / D(3.0), 0.0, 1.0))
    c0 = G["corner"] - extra * G["far"] + (b["r"] + 0.0003) * FH.unit(math.sin(D(E4C_BETA)) * G["far"] + math.cos(D(E4C_BETA)) * G["inner"])
    Rt = FH.rot_about(G["ax"], G["sgn"] * lead)
    return G["anc"] + Rt @ (c0 - G["anc"])


def arc2_knots(ctx):
    """Once the seal has let go, a fresh IK arc from the sheet's MEASURED angle: the tip INS mm inside the mouth, from 3 deg ahead of the sheet to UB_ARC2Q."""
    G, b = e4c_geo(ctx), e4c_plan(ctx)
    q = float(ctx.obs.get("extra", {}).get("wrapper_fold_q", 0.0))
    c_now = G["corner"] - float(E("UB_ARC2IN", "0.005")) * G["far"] + (b["r"] + 0.0003) * FH.unit(math.sin(D(E4C_BETA)) * G["far"] + math.cos(D(E4C_BETA)) * G["inner"])
    q2 = D(float(E("UB_ARC2Q", "45")))
    cs = [G["anc"] + FH.rot_about(G["ax"], G["sgn"] * dth) @ (c_now - G["anc"]) for dth in np.linspace(D(3.0), max(q2 - q, D(6.0)), 6)]
    bias = b.get("bias", np.zeros(3))
    ch = FH.chain(ctx, "R", [Pose(c_ - bias - b["R"] @ b["e"], b["R"]) for c_ in cs], [HOOK("R")] * len(cs), b["ko"])
    print("K13 arc2 from q_deg", round(math.degrees(q), 1), "errs", errs(ch), "tip_to_first_mm", np.round(1e3 * (G["wR"].T @ (cs[0] - tip_now(ctx, "R"))), 1).tolist(), flush=True)
    return [x[0] for x in ch]


def fl_steps(after):
    def go(c):
        c.blackboard["fl_on"] = True
        return True
    return [Step("R_thumb_off", FK.LazyHandTo("R", fl_q, T=0.7, name="R_thumb_off"), lane="R", after=after),
            Step("R_sink", FH.JointPath("R", tb(fl_knots("sink")), T=0.5, hold_s=0.3, stiff={"R_arm": 1.0}, name="R_sink"), lane="R", after="R_thumb_off", when=go),
            (Step("R_push", FH.JointPath("R", tb(fl_knots("arc")), T=KF_T, hold_s=0.3, stiff={"R_arm": 1.0, "R_hand": 1.5}, name="R_push"), lane="R", after="R_sink",
                  when=(CH.ok("ch") if E("UB_FLGATE", "1") == "1" else None)) if E("UB_FLMODE", "arc") == "arc" else
             Step("R_push", FK.LazyHandTo("R", lambda c: {**fl_q(c), "R_index_mcp_flex": fl_q(c)["R_index_mcp_flex"] + float(E("UB_FLCURL", "0.35"))},
                                          T=KF_T, name="R_push"), lane="R", after="R_sink", when=(CH.ok("ch") if E("UB_FLGATE", "1") == "1" else None))),
            Step("R_hold4", FH.JointPath("R", keep_fn("R"), T=0.1, hold_s=40.0, stiff={"R_arm": 1.0}, name="R_hold4", timeout_s=45.0), lane="R", after="R_push")]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        steps = flap_steps()
        if STAGE == "flap":
            return Plan(*steps, *lbox_steps("R_flap_out"), Step("mon", Mon(), lane="mon"))
        if STAGE in ("tip", "full"):
            steps += tip_steps()
            if E("UB_MON", "0") == "1":
                steps.append(Step("mon", Mon(), lane="mon"))
            return Plan(*steps)
        steps += pick_steps("R_flap_out") + lbox_steps("R_pick_lift")
        # DEV end of the chain so far: the wrapper is put back down on the table and both hands go home
        if STAGE == "e4c":             # DEV only: resume from a post-hand-over snapshot (left holds alone, right open)
            st = [Step("L_hold", FH.JointPath("L", keep_fn("L"), T=0.1, efforts=EFF("L"), hold_s=50.0, name="L_hold", timeout_s=55.0), lane="L"),
                  Step("R_wait", FH.JointPath("R", keep_fn("R"), T=0.1, hold_s=0.1, name="R_wait"), lane="R")]
            st += e4c_steps("R_wait") + [Step("mon2", Mon2(), lane="mon")]
            return Plan(*st)
        if STAGE == "k13":             # DEV only: resume from a post-turn snapshot (R holds the top, L free): hand-over + hook
            st = [Step("R_turn", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=0.05, name="R_turn"), lane="R"),
                  Step("R_keep", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=40.0, name="R_keep",
                                              timeout_s=45.0), lane="R", after="R_turn",
                       until=lambda c: ctx_started(c, "L_A_hold", 0.6) and FH.link_force(c, "L", WR_PARTS) >= 2.0),
                  Step("R_rel", FK.LazyHandTo("R", lambda c: pick_plan(c)["q_open"], T=0.6, name="R_rel"), lane="R", after="R_keep"),
                  Step("L_box_out", FH.JointPath("L", keep_fn("L"), T=0.1, hold_s=0.05, name="L_box_out"), lane="L")]
            st += [x for x in e4a_steps() if x.name.startswith("L_")] + (e4c_steps("R_rel") if E("UB_HOOK", "1") == "1" else [])
            st.append(Step("mon2", Mon2(every=float(E("UB_M2E", "0.5"))), lane="mon2"))
            return Plan(*st)
        if STAGE == "k13p":            # DEV: counterhold edge hold (padpinch seat + force loop + watch), then the hook
            st = [Step("R_turn", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=0.05, name="R_turn"), lane="R"),
                  Step("R_keep", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=40.0, name="R_keep",
                                              timeout_s=45.0), lane="R", after="R_turn",
                       until=lambda c: bool(c.blackboard.get("ch_held")) and ctx_started(c, "L_ch_hold", 0.6)),
                  Step("R_rel", FK.LazyHandTo("R", lambda c: pick_plan(c)["q_open"], T=0.6, name="R_rel"), lane="R", after="R_keep"),
                  Step("L_box_out", FH.JointPath("L", keep_fn("L"), T=0.1, hold_s=0.05, name="L_box_out"), lane="L")]
            st += ch_steps() + (e4c_steps("R_rel") if E("UB_HOOK", "1") == "1" else [])
            st.append(Step("mon2", Mon2(every=float(E("UB_M2E", "0.5"))), lane="mon2"))
            return Plan(*st)
        if STAGE == "k13s":            # DEV: the tip-shape hand-over + counterhold.ShapeHold (per-digit force loop) + watch, then the hook
            st = [Step("R_turn", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=0.05, name="R_turn"), lane="R"),
                  Step("R_keep", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=40.0, name="R_keep",
                                              timeout_s=45.0), lane="R", after="R_turn",
                       until=lambda c: bool(c.blackboard.get("ch_held")) and ctx_started(c, "L_A_hold", float(E("UB_CHSET", "1.2")))),
                  Step("R_rel", FK.LazyHandTo("R", lambda c: pick_plan(c)["q_open"], T=float(E("UB_RRELT", "0.6")), name="R_rel"), lane="R", after="R_keep"),
                  Step("L_box_out", FH.JointPath("L", keep_fn("L"), T=0.1, hold_s=0.05, name="L_box_out"), lane="L")]
            Fh = CH.load_feed(CH_F, float(E("UB_CHGAIN", "1.5")), "R", WR_PARTS, F_max=float(E("UB_CHFMAX", "12")), key="ch") if E("UB_CHFEED", "0") == "1" else \
                (lambda c: (FL_F if done(c, "R_C_reach") else CH_F))
            la = [x for x in e4a_steps() if x.name in ("L_A_reach", "L_A_close")]
            la.append(Step("L_A_hold", (IdleHold if E("UB_IDLEQ", "") else CH.ShapeHold)("L", lambda c: e4a_plan(c)["sh"], "ch", WR_PARTS, ap0=0.040 - E4A_OVER, F_goal=Fh,
                                                    log_every=float(E("UB_CHLOG", "0.5"))), lane="L", after="L_A_close"))
            if E("UB_CHANC", "1") == "1":
                la.append(Step("L_anchor", (ArmMove if (LMOVE or TIPOUT) else CH.ArmKeep)("L", "ch"), lane="L_arm", after="L_A_close"))
            st += la + (e4c_steps("R_rel") if E("UB_HOOK", "1") == "1" else [])
            st += [Step("ch_watch", CH.HoldWatch("ch", "wrapper", ref="L", arm=False), lane="ch_watch"), Step("chmon", ChMon(), lane="chmon"),
                   Step("mon2", Mon2(every=float(E("UB_M2E", "0.5"))), lane="mon2")]
            return Plan(*st)
        if STAGE == "k13f" or E("UB_K13FULL", "0") == "1":   # DEV: balanced counter-hold (L) + R opens from its own pick pinch (thumb off, index pushes)
            st = [Step("R_turn", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=0.05, name="R_turn"), lane="R"),
                  Step("R_keep", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=40.0, name="R_keep",
                                              timeout_s=45.0), lane="R", after="R_turn",
                       until=lambda c: bool(c.blackboard.get("ch_held")) and ctx_started(c, "L_A_hold", float(E("UB_CHSET", "1.5")))),
                  Step("L_box_out", FH.JointPath("L", keep_fn("L"), T=0.1, hold_s=0.05, name="L_box_out"), lane="L")]
            if E("UB_FULL", "0") == "1":      # the same flow in the full chain from t 0 (real squeeze + turn)
                st = steps + [Step("R_squeeze", FK.LazyHandTo("R", lambda c: pick_plan(c)["sh"].q(SQ_AP), T=0.6, efforts=EFF("R"), name="R_squeeze"), lane="R", after="R_pick_lift"),
                              Step("R_turn", FH.JointPath("R", tb(turn_knots), T=float(E("UB_TURNT", "2.2")), efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=0.2, name="R_turn"),
                                   lane="R", after="R_squeeze"),
                              st[1]]
            Fh = lambda c: (FL_F if c.blackboard.get("fl_on") else CH_F)
            la = [x for x in e4a_steps() if x.name in ("L_A_reach", "L_A_close")]
            la.append(Step("L_A_hold", (IdleHold if E("UB_IDLEQ", "") else CH.ShapeHold)("L", lambda c: e4a_plan(c)["sh"], "ch", WR_PARTS, ap0=0.040 - E4A_OVER, F_goal=Fh,
                                                    log_every=float(E("UB_CHLOG", "0"))), lane="L", after="L_A_close",
                           **({"until": lambda c: bool(c.blackboard.get("tp_done")) and c.t >= float(E("UB_E5T0", "0"))} if E5 else {})))
            if E("UB_CHANC2", "1") == "1":
                la.append(Step("L_anchor", (ArmMove if (LMOVE or TIPOUT) else CH.ArmKeep)("L", "ch"), lane="L_arm", after="L_A_close",
                               **({"until": lambda c: bool(c.blackboard.get("tp_done")) and c.t >= float(E("UB_E5T0", "0"))} if E5 else {})))
            if E5:
                la += e5_steps("L_A_hold")
            if E("UB_FLMODE", "arc") == "hook":      # gentle release (thumb + middle off), then the earlier re-reached hook
                def go(c):
                    c.blackboard["fl_on"] = True
                    return True
                st += la + [Step("R_thumb_off", FK.LazyHandTo("R", fl_q, T=0.7, name="R_thumb_off"), lane="R", after="R_keep"),
                            Step("R_rel", FK.LazyHandTo("R", lambda c: pick_plan(c)["q_open"], T=0.6, name="R_rel"), lane="R", after="R_thumb_off", when=go)]
                def up(c):
                    wp, wR = wr_frame(c)
                    W = wrist_meas(c, "R")
                    ch = FH.chain(c, "R", [Pose(np.asarray(W.p, float) + float(E("UB_FLUP", "0.05")) * wR[:, 0], np.asarray(W.R, float))],
                                  [commanded(c, FH.hand_names(c.info, "R"))], FH.keep_outs(c, "R", finger_table_m=0.0, other_arm=False))
                    print("K13 R_up errs_mm", errs(ch), flush=True)
                    return [x[0] for x in ch]
                st.append(Step("R_up", FH.JointPath("R", tb(up), T=0.9, hold_s=0.2, stiff={"R_arm": 1.0}, name="R_up"), lane="R", after="R_rel"))
                if E("UB_LF", "0") == "1":      # the hook follows the sheet (counterhold.LeafFollow) instead of the open-loop arc
                    st += [x for x in e4c_steps("R_up") if x.name in ("R_C_reach", "R_C_fix1", "R_C_fix2", "R_C_down", "R_C_fix3")]
                    fq = lambda c: float(c.obs.get("extra", {}).get("wrapper_fold_q", 0.0))
                    st += [Step("R_follow", CH.LeafFollow("R", "lf", leaf_target, fq, lambda c: tip_now(c, "R"), D(float(E("UB_LFQ", "40"))),
                                                          lead=D(float(E("UB_LFLEAD", "4"))), v_max=float(E("UB_LFV", "0.04")), gate=CH.ok("ch"),
                                                          timeout_s=float(E("UB_LFT", "7")), hold_s=float(E("UB_LFHOLD", "0.3")), log_every=0.25), lane="R", after="R_C_fix3")]
                    last = "R_follow"
                    if E("UB_ARC2", "0") == "1":
                        st.append(Step("R_arc2", FH.JointPath("R", tb(arc2_knots), T=float(E("UB_ARC2T", "1.4")), hold_s=0.2, stiff={"R_arm": 1.0, "R_hand": 1.5}, name="R_arc2"),
                                       lane="R", after="R_follow"))
                        last = "R_arc2"
                    st += [Step("R_hold4", FH.JointPath("R", keep_fn("R"), T=0.1, hold_s=40.0, stiff={"R_arm": 1.0, "R_hand": 1.5}, name="R_hold4", timeout_s=45.0), lane="R", after=last)]
                else:
                    st += e4c_steps("R_up")
            else:
                st += la + fl_steps("R_keep")
            st += [Step("ch_watch", CH.HoldWatch("ch", "wrapper", ref="L", arm=False), lane="ch_watch"), Step("chmon", ChMon(), lane="chmon"),
                   Step("mon2", Mon2(every=float(E("UB_M2E", "0.5"))), lane="mon2")]
            return Plan(*st)
        if STAGE == "e4dev":           # DEV only: resume from a hold snapshot (dev.py --from); the right pinch keeps its command
            st = [Step("R_squeeze", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=0.05, name="R_squeeze"), lane="R"),
                  Step("R_keep", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=40.0, name="R_keep",
                                              timeout_s=45.0), lane="R", after="R_squeeze", until=lambda c: ctx_started(c, "L_A_hold", 0.6)),
                  Step("R_rel", FK.LazyHandTo("R", lambda c: pick_plan(c)["q_open"], T=0.6, name="R_rel"), lane="R", after="R_keep"),
                  Step("L_box_out", FH.JointPath("L", keep_fn("L"), T=0.1, hold_s=0.05, name="L_box_out"), lane="L")]
            st += e4b_steps()
            st += [x for x in e4a_steps() if x.name.startswith("L_")]
            if E("UB_MON", "0") == "1":
                st.append(Step("mon", Mon(), lane="mon"))
            return Plan(*st)
        if E("UB_E4", "0") == "1":     # DEV: the full chain + hand-over (pinch A) + front-sheet opening (E4b)
            steps += [Step("R_squeeze", FK.LazyHandTo("R", lambda c: pick_plan(c)["sh"].q(SQ_AP), T=0.6, efforts=EFF("R"), name="R_squeeze"),
                           lane="R", after="R_pick_lift"),
                      Step("R_turn", FH.JointPath("R", tb(turn_knots), T=float(E("UB_TURNT", "2.2")), efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=0.2,
                                                  name="R_turn"), lane="R", after="R_squeeze"),
                      Step("R_keep", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), stiff={"R_arm": 1.0}, hold_s=40.0, name="R_keep",
                                                  timeout_s=45.0), lane="R", after="R_turn",
                           until=lambda c: ctx_started(c, "L_A_hold", 0.6) and FH.link_force(c, "L", WR_PARTS) >= 2.0),
                      Step("R_rel", FK.LazyHandTo("R", lambda c: pick_plan(c)["q_open"], T=0.6, name="R_rel"), lane="R", after="R_keep")]
            steps += [x for x in e4a_steps() if x.name.startswith("L_")] + (e4c_steps("R_rel") if E("UB_OPEN", "c") == "c" else e4b_steps())
            steps.append(Step("mon2", Mon2(every=float(E("UB_M2E", "0.5"))), lane="mon2"))
        elif E("UB_KEEP", "1") == "1":
            # the wrapper is out of the box and up: squeeze it (the tips had slid to its top edge, 0.2 N < the
            # rubric's 0.5 N "hand on it") and keep holding it where the two-hand work starts
            steps += [Step("R_squeeze", FK.LazyHandTo("R", lambda c: pick_plan(c)["sh"].q(SQ_AP), T=0.6, efforts=EFF("R"), name="R_squeeze"),
                           lane="R", after="R_pick_lift"),
                      Step("R_hold", FH.JointPath("R", keep_fn("R"), T=0.1, efforts=EFF("R"), hold_s=61.0, name="R_hold", timeout_s=66.0),
                           lane="R", after="R_squeeze"),
                      Step("L_home", JH.JointHome("L", scene=("box",)), lane="L", after="L_box_out")]
        else:
            steps += [Step("R_open", FK.LazyHandTo("R", lambda c: pick_plan(c)["q_open"], T=0.5, name="R_open"), lane="R", after="R_pick_lift"),
                      Step("R_home", JH.JointHome("R", scene=("box",)), lane="R", after="R_open"),
                      Step("L_home", JH.JointHome("L", scene=("box",)), lane="L", after="L_box_out")]
        if E("UB_MON", "0") == "1":
            steps.append(Step("mon", Mon(), lane="mon"))
        return Plan(*steps)


E6TBL = E("UB_E6TBL", "0") == "1"

def e6_tilt_knots(c):
    q0 = dict(keep_fn("R")(c)[0]); c.blackboard["e6_q0"] = q0
    q1 = dict(q0)
    for k_, v_ in json.loads(E("UB_E6GPJ", '{"R_forearm_pron": 1.0}')).items():
        q1[k_] = q0[k_] + float(E("UB_E6GP", "0")) * v_
    return [q1]


def side_move_knots(c, side, d):
    W = wrist_meas(c, side)
    ko = FH.keep_outs(c, side, finger_table_m=0.0)
    ch = FH.chain(c, side, [Pose(np.asarray(W.p, float) + f * np.asarray(d, float), np.asarray(W.R, float)) for f in (0.5, 1.0)],
                  [commanded(c, FH.hand_names(c.info, side))] * 2, ko)
    print("E7 move", side, "errs", errs(ch), flush=True)
    return [x[0] for x in ch]

# ---------------- opt-in UB_E6TBL: L lays the strip on the TABLE, R pins its pad with an index press (JointPress
# force loop), L pulls tab_1 out with its E5 pinch along the strip's -x axis; E7: L drops tab_1, both home.
TABLE_Z = 0.74


def _rot_between(a, b):
    a = FH.unit(np.asarray(a, float)); b = FH.unit(np.asarray(b, float))
    v = np.cross(a, b); s = float(np.linalg.norm(v)); cth = float(a @ b)
    if s < 1e-9:
        return np.eye(3), 0.0
    k = v / s; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    th = math.atan2(s, cth)
    return (lambda f: np.eye(3) + math.sin(f * th) * K + (1 - math.cos(f * th)) * K @ K), th


def Wp_slerp(R0, R1):
    """Half-way rotation between R0 and R1."""
    Rr = R1 @ R0.T
    ang = math.acos(max(-1.0, min(1.0, (np.trace(Rr) - 1) / 2)))
    if ang < 1e-6:
        return R0
    ax = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]]) / (2 * math.sin(ang))
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return (np.eye(3) + math.sin(ang / 2) * K + (1 - math.cos(ang / 2)) * K @ K) @ R0


def e6t_lay_knots(c):
    """Grid over (rotation fraction, pinch height, xy offset): the pinch point (tab_1) is the pivot; keep the first
    candidate (most rotation, lowest) whose final IK error <= UB_NKLE mm, else the least error."""
    from _lib import padpinch as PD
    pb, Rb = PD.obj_pose(c, "bandage")
    p1 = PD.obj_pose(c, "tab_1")[0]
    bz = Rb[:, 2]
    sgn = float(E("UB_NKLS", "0"))
    if sgn == 0.0:
        sgn = 1.0 if bz[2] >= 0 else -1.0
    rf, th = _rot_between(bz, (0.0, 0.0, sgn))
    W = wrist_meas(c, "L"); Wp, WR = np.asarray(W.p, float), np.asarray(W.R, float)
    ko = FH.keep_outs(c, "L", finger_table_m=0.0)
    hq = commanded(c, FH.hand_names(c.info, "L"))
    offs = json.loads(E("UB_NKLD", "[[0,0],[-0.03,0],[0,-0.03],[-0.03,-0.03],[0.03,0],[0,0.03]]"))
    p2 = PD.obj_pose(c, "tab_2")[0]
    amin = float(E("UB_NKLA", "0.0"))      # the strip must not land on the shed tab_2 (its exposed adhesive re-sticks)
    best = None
    for fr in json.loads(E("UB_NKLF", "[1.0, 0.75, 0.5]")):
        Rf = rf(fr) if callable(rf) else np.eye(3)
        for h in json.loads(E("UB_NKLH", "[0.012, 0.02, 0.03]")):
            for o in [(y, o2) for y in json.loads(E("UB_NKLY", "[0]")) for o2 in offs]:
                y_, o = o
                cy, sy = math.cos(math.radians(y_)), math.sin(math.radians(y_))
                Rg = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]) @ Rf
                pt = np.array([p1[0] + o[0], p1[1] + o[1], TABLE_Z + h])
                if amin > 0 and np.linalg.norm((Rg @ (pb - p1) + pt - p2)[:2]) < amin:
                    continue
                P = Pose(Rg @ (Wp - p1) + pt, Rg @ WR)
                ch = FH.chain(c, "L", [P], [hq], ko)
                e = errs(ch)[0]
                if best is None or e < best[0]:
                    best = (e, fr, h, (y_, o), P)
                if e <= float(E("UB_NKLE", "8")):
                    break
            if best is not None and best[0] <= float(E("UB_NKLE", "8")):
                break
        if best is not None and best[0] <= float(E("UB_NKLE", "8")):
            break
    e, fr, h, o, P = best
    Pm = Pose(0.5 * (Wp + np.asarray(P.p, float)), Wp_slerp(WR, np.asarray(P.R, float)))
    ch = FH.chain(c, "L", [Pm, P], [hq] * 2, ko)
    print("E6T tab_2", np.round(p2 * 1000).tolist(), "pad pred", np.round((rf(fr) if callable(rf) else np.eye(3)) @ (pb - p1) * 1000).tolist(), end=" ")
    print("E6T lay sgn", sgn, "rot_deg", round(math.degrees(th), 1), "frac", fr, "h", h, "off", o, "p1", np.round(p1 * 1000).tolist(),
          "W", np.round(Wp * 1000).tolist(), "errs", errs(ch), flush=True)
    return [x[0] for x in ch]


def e6t_pull_knots(c):
    from _lib import padpinch as PD
    pm, Rm = PD.obj_pose(c, "bandage_m") if False else PD.obj_pose(c, "bandage")
    pt1 = PD.obj_pose(c, "tab_1")[0]
    d = pt1 - pm; d[2] = 0.0; d = FH.unit(d)        # horizontal, from the pad toward tab_1 (the strip's -x end)
    v = float(E("UB_NKPL", "0.05")) * d + float(E("UB_NKPLZ", "0.01")) * np.array([0, 0, 1.0])
    W = wrist_meas(c, "L")
    ko = FH.keep_outs(c, "L", finger_table_m=0.0)
    ch = FH.chain(c, "L", [Pose(np.asarray(W.p, float) + f * v, np.asarray(W.R, float)) for f in (0.5, 1.0)],
                  [commanded(c, FH.hand_names(c.info, "L"))] * 2, ko)
    print("E6T pull dir", np.round(d, 2).tolist(), "errs", errs(ch), flush=True)
    return [x[0] for x in ch]


def e6t_press_point(c):
    from _lib import padpinch as PD
    if "e6t_pp" not in c.blackboard:
        pb, Rb = PD.obj_pose(c, "bandage")
        c.blackboard["e6t_pp"] = pb + float(E("UB_NKPX", "0.0")) * Rb[:, 0]
    return c.blackboard["e6t_pp"]


def e6t_via_knots(c):
    from hoigenbench.skills import button as B
    from _lib import press_turn as PT
    pp = np.array(e6t_press_point(c), float); pp[2] = max(pp[2], TABLE_Z + 0.001)
    ko = FH.keep_outs(c, "R", finger_table_m=0.0)
    pq = B.point_q("R")
    best = None
    for tbd in json.loads(E("UB_NKPTB", "[[0.0, -1.0, 0.0], [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]")):
        for P in PT.down_press_poses(c, "R", pp, tbd, gap=float(E("UB_NKPG", "0.03"))):
            ch = FH.chain(c, "R", [P], [pq], ko)
            e = errs(ch)[0]
            if best is None or e < best[0]:
                best = (e, ch, tbd)
    W = wrist_meas(c, "R")
    print("E6T R via pp", np.round(pp * 1000).tolist(), "Rw", np.round(np.asarray(W.p) * 1000).tolist(), "tb", best[2], end=" ", flush=True)
    print("E6T R via err", best[0], flush=True)
    return [x[0] for x in best[1]]


def e6t_steps():
    from hoigenbench.skills import button as B
    from _lib import press_turn as PT

    def flag(k):
        def f(c):
            c.blackboard[k] = c.t
            return True
        return f

    def pressed(c):
        F = FH.link_force(c, "R", "bandage")
        if F >= float(E("UB_NKPF", "1.5")):
            c.blackboard.setdefault("t_f0", c.t)
        else:
            c.blackboard.pop("t_f0", None)
        zmax = float(E("UB_NKPZ", "0"))
        if zmax > 0:
            from _lib import padpinch as PD
            if PD.obj_pose(c, "bandage")[0][2] > TABLE_Z + zmax:
                c.blackboard.pop("t_f0", None)
                return False
        return c.blackboard.get("t_f0") is not None and c.t >= c.blackboard["t_f0"] + float(E("UB_NKPFS", "0.2"))

    gp = float(E("UB_E6GP", "1.8"))
    side = json.loads(E("UB_NKRS", "[]"))     # R carries tab_2 aside (world offset, m) before it sheds it
    pre = ([Step("R_K_side", FH.JointPath("R", tb(lambda c: side_move_knots(c, "R", side)), T=float(E("UB_NKRST", "0.5")), hold_s=0.05,
                                          stiff={"R_arm": 1.0}, name="R_K_side"), lane="R", after="R_T_hold")] if side else [])
    return pre + [Step("R_E6_open", FK.LazyHandTo("R", lambda c: CUP("R", 0.0, 0.0), T=float(E("UB_E6OT", "0.4")), name="R_E6_open"), lane="R", after="R_K_side" if side else "R_T_hold"),
            Step("R_E6_tilt", FH.JointPath("R", tb(lambda c: e6_tilt_knots(c)), T=float(E("UB_E6GPT", "0.5")), hold_s=float(E("UB_E6GPH", "0.2")), stiff={"R_arm": 1.0}, name="R_E6_tilt"),
                 lane="R", after="R_E6_open"),
            Step("R_E6_untilt", FH.JointPath("R", tb(lambda c: [c.blackboard["e6_q0"]]), T=float(E("UB_E6GPT", "0.5")), hold_s=0.05, stiff={"R_arm": 1.0}, name="R_E6_untilt"),
                 lane="R", after="R_E6_tilt"),
            Step("R_K_shed", FH.JointPath("R", keep_fn("R"), T=0.1, hold_s=0.05, stiff={"R_arm": 1.0}, name="R_K_shed"), lane="R", after="R_E6_untilt", when=flag("r_shed")),
            Step("R_K_wait", FH.JointPath("R", keep_fn("R"), T=0.1, hold_s=8.0, stiff={"R_arm": 1.0}, name="R_K_wait", timeout_s=10.0), lane="R", after="R_K_shed",
                 until=lambda c: c.blackboard.get("t_laid") is not None),
            Step("R_K_via", FH.JointPath("R", tb(e6t_via_knots), T=float(E("UB_NKVT", "1.0")), hold_s=0.1, stiff={"R_arm": 1.0}, name="R_K_via"), lane="R", after="R_K_wait"),
            Step("R_K_press", PT.JointPress("R", e6t_press_point, (0.0, 0.0, 1.0), ("bandage",), lambda c: c.blackboard.get("t_pulled") is not None,
                                            hand_q=B.point_q("R"), F_touch=0.3, F_set=float(E("UB_NKPN", "2.5")), F_max=float(E("UB_NKPM", "4.0")),
                                            v_free=0.04, v_press=0.02, hold_s=0.2, seek_max=float(E("UB_NKPSK", "0.06")), timeout_s=12.0), lane="R", after="R_K_via"),
            Step("R_E7_home", JH.JointHome("R", scene=("box",)), lane="R", after="R_K_press"),
            Step("L_K_lay", FH.JointPath("L", tb(e6t_lay_knots), T=float(E("UB_NKLT", "1.0")), hold_s=0.1, stiff={"L_arm": 1.0}, name="L_K_lay"), lane="L", after="L_E5_hold"),
            Step("L_K_wait", FH.JointPath("L", keep_fn("L"), T=0.1, hold_s=8.0, stiff={"L_arm": 1.0}, name="L_K_wait", timeout_s=10.0), lane="L", after="L_K_lay",
                 when=flag("t_laid"), until=pressed),
            Step("L_K_pull", FH.JointPath("L", tb(e6t_pull_knots), T=float(E("UB_NKPT", "1.0")), hold_s=0.2, stiff={"L_arm": 1.0}, name="L_K_pull"), lane="L", after="L_K_wait"),
            Step("L_K_hold", FH.JointPath("L", keep_fn("L"), T=0.1, hold_s=float(E("UB_NKLHS", "0.4")), stiff={"L_arm": 1.0}, name="L_K_hold"), lane="L", after="L_K_pull",
                 when=flag("t_pulled")),
            Step("L_E7_open", FK.LazyHandTo("L", lambda c: CUP("L", 0.0, 0.0), T=0.4, name="L_E7_open"), lane="L", after="L_K_hold"),
            Step("L_E7_home", JH.JointHome("L", scene=("box",)), lane="L", after="L_E7_open")]
