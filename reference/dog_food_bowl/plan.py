"""dog_food_bowl v3: lid close = L hook pull (thumb tucked) on task v3.
Built on the dog_food_bowl v2 plan on _lib/stageplan: coarse full chain.

Stages: pick (R: ToolFist oblique power grip on the bar handle from above, outside the right wall; SeatSqueeze; Hold),
scoop (cup turned handle-up / mouth -x over the pile, plunge, drag -x, roll upright in the left part of the bin so the
hand stays inside the walls, lift), pour (carry over the bowl, tip the mouth away from the handle, back), return (lower
upright onto the pile at the left, open, out, home), lid_close (L: hook over the open lid's top edge, LeafPush to 0),
home. Knobs via _lib.knobs (HGB_KNOBS / env)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _lib import stageplan as SP, toolfist as TF, cylwrap as CW, drawer_door as dd, jointhome as JH  # noqa: E402
from _lib.knobs import knob  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
from hoigenbench.skills.reach import commanded, write  # noqa: E402

R, L, SC, LID = "R", "L", "scoop", "bin"
ST = knob("ST", -0.025)            # m along the handle (toward the cup) of the palm point from the handle centre
GAM = knob("GAM", 45.0)            # deg, oblique power grip
PHI = knob("PHI", 150.0)           # deg, thumb placement around the handle
SQ_N = knob("SQ_N", 150.0)          # N, measured squeeze target
TILT = knob("TILT", 62.0)          # deg, the dig tilt (62 with DHD 165 / DBETA 90; the earlier tip dig: 85)
DIP = knob("DIP", 0.010)           # m, centroid below the pile top in the dig
X0 = knob("X0", 0.03)              # m, dig start centroid x (world; bin interior centre x 0)
DRAG = knob("DRAG", 0.10)          # m, drag along -x
YD = knob("YD", 0.0)               # m, dig y offset from the interior centre
DIG_T = knob("DIG_T", 3.0)
ROLL_T = knob("ROLL_T", 2.0)
PSI_POUR = knob("PSI_POUR", -60.0)   # axis pour (tip pour: -90)  # deg, the cup's yaw over the bowl (handle direction)
POUR_TILT = knob("PTILT", 97.9)   # searched (first axis pour 105; tip 120)
POUR_HOLD = knob("PHOLD", 1.5)
S = {}


def C(ctx):
    return ctx.info["constants"]["objects"]


def rz(a_deg):
    a = math.radians(a_deg)
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def scoop(ctx):
    o = ctx.scene.obj(SC)
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def H(ctx):
    return float(C(ctx)[SC]["rim_z"])


def interior(ctx):
    it = C(ctx)[LID]["interior"]
    return np.asarray(it["centre_world"], float), np.asarray(it["half"], float)


def top(ctx):
    return float(C(ctx)[LID]["pile_top_world"])


def rim(ctx):
    return float(C(ctx)[LID]["rim_z_world"])


# ---------------------------------------------------------------- R: fist
def fist(ctx):
    if "tf" not in S:
        tf = TF.ToolFist(ctx, R, SC, "scoop_handle", tip=(-1, 0, 0), palm=(0, 0, 1), gamma=GAM, station=ST)
        S["tf"] = tf
        X = tf.X()
        qf, rep = tf.close(X)
        rth = tf.thumb_to(qf, X, phi=PHI, s_rng=(-0.02, 0.06), **({"margin": THUMB_OFF} if THUMB_OFF > 0 and THUMB_PHASE == "all" else {}))
        along = CW_unit(tf.F + tf.P)
        q_pre = tf.pre_shape(X, qf, offs=tuple(np.arange(0.0, 0.061, 0.01)), along=along, tol=0.004)
        S.update(tf=tf, X=X, qf=qf, along=along, q_pre=tclamp(q_pre, "all"), q_sq=tclamp(tf.squeeze(qf), "all"), dirs=tf.past_dirs(qf, X))
        p, Ro = scoop(ctx)
        S["p0"], S["R0"] = p, Ro
        print("S11FJ fist rep", rep, "thumb", str(rth)[:120], flush=True)
    return S


THUMB_OFF = knob("THUMB_OFF", 0.0)   # deg every R thumb joint is kept off its model stops (0 = off; padpinch rule 10.5)
THUMB_PHASE = str(knob("THUMB_PHASE", "all"))   # all: pre-shape, close, squeeze, hold (t1: palm 9 N, hand on the bin wall
                                                 # 162 N 3.3 s); hold: the grip forms as before, the thumb relaxes after it


def tclamp(q, phase=None):
    """The R thumb joints of a hand command clamped THUMB_OFF deg inside their model stops (unclamped, IP / MCP sat on their
    stops for 23 s, an unnatural look)."""
    if THUMB_OFF <= 0 or (phase is not None and phase != THUMB_PHASE):
        return q
    rng = S["tf"].rng
    q = dict(q)
    for j in ("cmc_abd", "cmc_opp", "cmc_flex", "mcp_flex", "ip_flex"):
        n = f"R_thumb_{j}"
        if n in q and n in rng:
            lo, hi = (math.radians(v) for v in rng[n])
            q[n] = min(max(q[n], lo + math.radians(THUMB_OFF)), hi - math.radians(THUMB_OFF))
    return q



def CW_unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def pick_goals(ctx):
    f = fist(ctx)
    G = f["tf"].wrist_for(f["X"], S["p0"], S["R0"])
    a = np.asarray(G.R) @ f["along"]
    return [Pose(np.asarray(G.p) - 0.07 * a + np.array([0, 0, 0.02]), G.R), Pose(np.asarray(G.p) - 0.012 * a, G.R),
            Pose(np.asarray(G.p), G.R)]


class Squeeze(TF.SeatSqueeze):
    def start(self, ctx):
        self.dirs = {k: dict(v) for k, v in S["dirs"].items()}
        self.q0 = dict(S["q_sq"])
        super().start(ctx)

    def step(self, ctx):   # the thumb stays THUMB_OFF inside its stops (the later write wins this tick)
        st = super().step(ctx)
        if THUMB_OFF > 0 and THUMB_PHASE == "all":
            write(ctx, tclamp(self.q))
        return st


def sq_done(sk, c):
    S["q_hold"] = tclamp(dict(sk.q))
    S["ref"] = CW.in_hand(c, R, SC)
    print("S11FJ squeeze ok", sk.ok, "F", {k: round(v) for k, v in sk.F.items()}, flush=True)


class Hold(Skill):
    """Keeps the squeezed hand command (efforts 1.0) until blackboard['s11fj_release']."""

    def __init__(self, name="R_hold"):
        self.name, self.claims = name, ("R_hand",)

    def start(self, ctx):
        if "q_hold" not in S:
            S["q_hold"] = commanded(ctx, list(S["q_sq"]))
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        write(ctx, S["q_hold"])
        for d in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"R_{d}", 1.0)
        return Status.DONE if ctx.blackboard.get("s11fj_release", False) else Status.RUNNING


def held_goal(ctx, p_base, R_cup):
    pc, Rc, _ = CW.in_hand(ctx, R, SC)
    Rw = np.asarray(R_cup) @ Rc.T
    return Pose(np.asarray(p_base, float) - Rw @ pc, Rw)


def yaw0():
    R0 = S["R0"]
    return math.degrees(math.atan2(R0[1, 0], R0[0, 0]))


POUR_MODE = str(__import__("os").environ.get("PMODE", "axis"))   # axis (was tip)
PBETA = knob("PBETA", 330.0)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def att(tilt_deg, psi=None, mode="tip"):
    """tip: mouth toward the cup's -x (away from the handle, handle up); roll: about the handle axis, mouth toward +y."""
    if mode == "axis":   # about a horizontal cup axis PBETA deg from the handle axis (plan-time probe: in ADL ranges)
        b = math.radians(PBETA)
        return rz(yaw0() if psi is None else psi) @ dd.rot_about(np.array([math.cos(b), math.sin(b), 0.0]), -math.radians(tilt_deg))
    if mode == "roll":
        return rz(yaw0() if psi is None else psi) @ rot_x(-math.radians(tilt_deg))
    return rz(yaw0() if psi is None else psi) @ rot_y(-math.radians(tilt_deg))


def cen(ctx, centroid, tilt_deg, psi=None):
    Rc = att(tilt_deg, psi)
    return held_goal(ctx, np.asarray(centroid, float) - Rc @ np.array([0, 0, H(ctx) / 2]), Rc)


def lift_goals(ctx):
    p, Ro = scoop(ctx)
    return [held_goal(ctx, p + np.array([-0.01, 0.0, 0.05]), Ro)]


def dig_y(ctx):
    c, h = interior(ctx)
    return c[1] + YD


# The dig attitude about any horizontal cup axis (as the axis pour): mouth heading DHD (world deg; 180 = -x) and tilt
# axis DBETA from the handle; the drag runs along the heading. DHD None = the earlier tip dig (mouth -x about yaw0).
# Plan-time scan (armplan posture adl): DHD 165 / DBETA 90 / TILT 62 = pron 50-53, wrist flex 50,
# elbow 64-85 (the f2 tip dig at TILT 85: pron 76, wrist flex 51-55).
_dhd = knob("DHD", None)
DHD = 165.0 if _dhd is None else (None if str(_dhd).lower() == "none" else float(_dhd))   # 165 ("none" = the earlier tip dig)
DBETA = knob("DBETA", 90.0)


def dpsi():
    return yaw0() if DHD is None else DHD - (DBETA + 90.0)


def dhv():
    if DHD is None:
        return np.array([-1.0, 0.0, 0.0])          # exact (the tip dig; no float noise for exact resumes)
    h = math.radians(DHD)
    return np.array([math.cos(h), math.sin(h), 0.0])


def datt(tilt_deg):
    if DHD is None:
        return att(tilt_deg)
    b = math.radians(DBETA)
    return rz(dpsi()) @ dd.rot_about(np.array([math.cos(b), math.sin(b), 0.0]), -math.radians(tilt_deg))


def dcen(ctx, centroid, tilt_deg):
    Rc = datt(tilt_deg)
    return held_goal(ctx, np.asarray(centroid, float) - Rc @ np.array([0, 0, H(ctx) / 2]), Rc)


def toscoop_goals(ctx):
    zt = top(ctx)
    y = dig_y(ctx)
    hv = dhv()
    s0 = np.array([X0, y, 0.0])
    return [dcen(ctx, s0 - 0.02 * hv + [0, 0, rim(ctx) + 0.05], 20.0), dcen(ctx, s0 - 0.01 * hv + [0, 0, zt + 0.06], TILT * 0.7),
            dcen(ctx, s0 + [0, 0, zt + 0.03], TILT)]


def dig_goals(ctx):
    zt = top(ctx)
    y = dig_y(ctx)
    s0 = np.array([X0, y, zt - DIP])
    return [dcen(ctx, s0, TILT), dcen(ctx, s0 + DRAG * dhv(), TILT)]


def roll_goals(ctx):
    p, Ro = scoop(ctx)
    pc = p + Ro @ np.array([0, 0, H(ctx) / 2])
    tilt_now = math.degrees(math.acos(np.clip(Ro[2, 2], -1, 1)))
    ctx.mark(skill="s11fj", event="roll_from", pc=[round(float(v), 4) for v in pc], tilt=round(tilt_now, 1))
    zt = top(ctx)
    o = 0.01 * dhv()
    return [dcen(ctx, [pc[0] + o[0], pc[1] + o[1], max(pc[2], zt - 0.01)], tilt_now * 0.5),
            dcen(ctx, [pc[0] + o[0], pc[1] + o[1], zt + 0.0], 0.0),
            dcen(ctx, [pc[0] + o[0], pc[1] + o[1], zt + 0.05], 0.0)]


def up_goals(ctx):
    p, Ro = scoop(ctx)
    pc = p + Ro @ np.array([0, 0, H(ctx) / 2])
    return [dcen(ctx, [pc[0], pc[1], rim(ctx) + 0.035 + H(ctx) / 2], 0.0)]


def bowl(ctx):
    return np.asarray(ctx.scene.obj("bowl").pos, float)


def carry_goals(ctx):
    b = bowl(ctx)
    zc = b[2] + 0.05 + 0.06 + H(ctx) / 2
    p, Ro = scoop(ctx)
    pc = p + Ro @ np.array([0, 0, H(ctx) / 2])
    mid = 0.5 * (pc + np.array([b[0], b[1], zc]))
    return [cen(ctx, [mid[0], mid[1], max(zc, rim(ctx) + 0.06 + H(ctx) / 2)], 0.0, 0.5 * (yaw0() + PSI_POUR)),
            cen(ctx, [b[0], b[1] - 0.01, zc], 0.0, PSI_POUR)]


def mouth_goal(ctx, mouth, tilt, psi):
    Rc = att(tilt, psi, POUR_MODE)
    return held_goal(ctx, np.asarray(mouth, float) - Rc @ np.array([0, 0, H(ctx)]), Rc)


PDX, PDY, PDZ = knob("PDX", -0.025), knob("PDY", -0.003), knob("PDZ", 0.049)   # searched (axis pour: X4 1/53, X3 52, C6 1.2 cm);   # m: mouth over the bowl; an earlier search gave X4 6/6, X3 14/14 at the stage stop; first: 0, -0.01, 0.05
P_T = knob("PT", 3.2)   # searched;   # s: the tip (first plan 2.0)


def pour_goals(ctx):
    b = bowl(ctx)
    m = np.array([b[0] + PDX, b[1] + PDY, b[2] + 0.05 + PDZ])
    return [mouth_goal(ctx, m + np.array([0, 0, 0.01]), 70.0, PSI_POUR), mouth_goal(ctx, m, POUR_TILT, PSI_POUR)]


def unpour_goals(ctx):
    b = bowl(ctx)
    m = np.array([b[0] + PDX, b[1] + PDY, b[2] + 0.05 + PDZ])
    zc = b[2] + 0.05 + 0.06 + H(ctx) / 2
    return [mouth_goal(ctx, m + np.array([0, 0, 0.015]), 70.0, PSI_POUR), cen(ctx, [b[0], b[1] - 0.01, zc], 0.0, PSI_POUR)]


RET_X = knob("RET_X", -0.07)


def ret_goals(ctx):
    c, h = interior(ctx)
    zt = top(ctx)
    y = c[1]
    return [cen(ctx, [0.10, y - 0.02, rim(ctx) + 0.06 + H(ctx) / 2], 0.0, 0.5 * (PSI_POUR + yaw0())),
            cen(ctx, [RET_X, y, rim(ctx) + 0.02 + H(ctx) / 2], 0.0),
            cen(ctx, [RET_X, y, zt + 0.006 + H(ctx) / 2], 0.0)]


def out_goals(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(R)
    a = np.asarray(W.R) @ S["along"]
    return [Pose(np.asarray(W.p) - 0.04 * a + np.array([0, 0, 0.02]), W.R),
            Pose(np.asarray(W.p) - 0.06 * a + np.array([0.02, -0.04, 0.10]), W.R)]


# ---------------------------------------------------------------- L: lid (an earlier plan's hook close, adapted)
HOOK_Q = {**{f"{f}_mcp_flex": 0.55 for f in ("index", "middle", "ring", "little")},
          **{f"{f}_curl": 1.35 for f in ("index", "middle", "ring", "little")},
          "index_mcp_abd": 0.0, "thumb_cmc_flex": 0.2, "thumb_cmc_abd": 0.4, "thumb_cmc_opp": 0.3, "thumb_mcp_flex": 0.3,
          "thumb_ip_flex": 0.3}


def hq(side, q):
    return {f"{side}_{k}": float(v) for k, v in q.items()}


def lidF(ctx):
    o = ctx.scene.obj(LID)
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def lid_n(ctx):
    return lidF(ctx)[1][:, 2]


def lid_hook_goals(ctx):
    if "hook_goal" in S:
        return S["hook_goal"]
    from _lib import finehand as FH
    p, Rl = lidF(ctx)
    D = float(C(ctx)[LID]["lid"]["size"][1])
    th = float(C(ctx)[LID]["lid"]["size"][2])
    q = hq(L, HOOK_Q)
    pf = dd.pad_frame(ctx, L, q, point="hook")
    ko = FH.keep_outs(ctx, L)
    n = Rl[:, 2]
    best = None
    for xo in (knob("SHUT_X", -0.03), 0.0, -0.06, 0.03):
        c = p + Rl @ np.array([xo, -D + knob("HOOK_IN", 0.012), th])
        for yaw in (0.0, 20.0, -20.0, 40.0, -40.0):
            f = dd.rot_about(n, math.radians(yaw)) @ Rl[:, 1]
            P = dd.pad_pose(pf, c, -n, f, 0.004)
            (qq, s_), = FH.chain(ctx, L, [P], [q], ko, iters=120)
            dev = abs(math.degrees(qq.get("L_wrist_dev", 0.0)))
            fl = abs(math.degrees(qq.get("L_wrist_flex", 0.0)))
            cost = s_.pos_err_m * 1e3 + 0.5 * max(0.0, dev - 15.0) + 0.3 * max(0.0, fl - 50.0)
            if best is None or cost < best[0]:
                best = (cost, P, f, (xo, yaw, round(s_.pos_err_m * 1e3, 1), round(dev, 1), round(fl, 1)))
    P, f = best[1], best[2]
    ctx.mark(skill="s11fj", event="hook_goal", cand=best[3])
    print("S11FJ hook_goal", best[3], flush=True)
    up = -Rl[:, 1]
    S["hook_goal"] = [Pose(P.p + 0.035 * up + 0.03 * n - 0.05 * np.array([0, 1.0, 0]), P.R),
                      Pose(P.p + 0.025 * up + 0.012 * n, P.R), P]
    return S["hook_goal"]


# ---------------------------------------------------------------- L: lid hook pull (task v3: lid starts at 85 deg)
# Curled fingers over the open lid's top edge, the distal pads on its OUTER face (the far side) HIN below the edge, thumb
# tucked beside the index (the thumb sticking out pressed the lid's inner face 22 N and the hook never formed).
# The hand comes over the edge from the person's side, drops behind it, then LeafPush pulls the lid toward the person and
# down to closed, the hand turning by HROT of the lid's angle (plan-time probe: fx -0.03
# yaw 60 rf 0.5 reaches 1.7 / 0.1 / 0.0 / 5.6 mm at lid 85 / 60 / 30 / 3 deg, no lean).
HQ2 = {**{f"{f}_mcp_flex": knob("HMCP", 0.55) for f in ("index", "middle", "ring", "little")},
       **{f"{f}_curl": knob("HCURL", 1.35) for f in ("index", "middle", "ring", "little")},
       "index_mcp_abd": 0.0, "thumb_cmc_flex": 0.0, "thumb_cmc_abd": 0.0, "thumb_cmc_opp": 0.0, "thumb_mcp_flex": 0.2,
       "thumb_ip_flex": 0.2}
HIN = knob("HIN", 0.012)               # m: pads this far below the lid's top (free) edge
HX = knob("HX", -0.03)                 # m: contact x in the lid frame
HYAW = knob("HYAW", 60.0)              # deg: fingers turned about the push direction
HROT = knob("HROT", 0.5)
HT = knob("HT", 2.5)                   # s: the pull stroke


def hook_contact(ctx):
    p, Rl = lidF(ctx)
    D = float(C(ctx)[LID]["lid"]["size"][1])
    th = float(C(ctx)[LID]["lid"]["size"][2])
    return p + Rl @ np.array([HX, -D + HIN, th]), Rl


def hook_pf(ctx):
    if "hook_pf" not in S:
        S["hook_pf"] = dd.pad_frame(ctx, L, hq(L, HQ2), fingers=("Index", "Middle", "Ring"), point="hook")
    return S["hook_pf"]


def hook2_goals(ctx):
    if "hook2" in S:
        return S["hook2"]
    pf = hook_pf(ctx)
    c, Rl = hook_contact(ctx)
    d, n, up = -Rl[:, 2], Rl[:, 2], -Rl[:, 1]
    P = dd.pad_pose(pf, c, d, dd.rot_about(d, math.radians(HYAW)) @ Rl[:, 1], 0.004)
    hi = knob("HUP", 0.05)
    S["hook2"] = [Pose(np.asarray(P.p) + hi * up - knob("HFRONT", 0.03) * n, P.R),   # above the edge, person's side
                  Pose(np.asarray(P.p) + hi * up + 0.004 * n, P.R),                    # over it, behind the face
                  P]
    print("S11FL hook2 c", np.round(c, 3), "lid", round(math.degrees(lid_q(ctx)), 1), flush=True)
    return S["hook2"]


# ---------------------------------------------------------------- L: lid SIDE hook + press (task v3)
# Phase 1: the L hand left of the lid, knuckles in front of it, curled fingers wrapped round its LEFT edge with the distal
# pads on the OUTER face (no finger crosses the inner face: the top-edge hook pushed the lid open that way); LeafPush pulls it
# toward the person and down to SQ_END (the hand turning SRF of the lid's turn), then slides out to the left. Phase 2: a
# flat hand presses the outer face near the free edge down to closed (a hook round the side edge would be pinched on the
# box wall at closing). Plan-time probe (iy 0.05 yaw 0 rf 0.5: 0 mm at 85/60/30/3 deg).
HQS = {**{f"{f}_mcp_flex": knob("SMCP", 0.6) for f in ("index", "middle", "ring", "little")},
       "index_curl": knob("SCURL", 1.0), "middle_curl": knob("SCURL", 1.0), "ring_curl": knob("SCURL_R", 0.8),
       "little_curl": knob("SCURL_R", 0.8), "index_mcp_abd": 0.0, "thumb_cmc_flex": 0.0, "thumb_cmc_abd": 0.0,
       "thumb_cmc_opp": 0.0, "thumb_mcp_flex": 0.2, "thumb_ip_flex": 0.2}
HQP = {**{f"{f}_mcp_flex": 0.15 for f in ("index", "middle", "ring", "little")}, **{f"{f}_curl": 0.15 for f in ("index", "middle", "ring", "little")},
       "index_mcp_abd": 0.0, "thumb_cmc_flex": 0.0, "thumb_cmc_abd": 0.0, "thumb_cmc_opp": 0.0, "thumb_mcp_flex": 0.1, "thumb_ip_flex": 0.1}
SOX, SIY, SYAW, SRF = knob("SOX", 0.03), knob("SIY", 0.05), knob("SYAW", 0.0), knob("SRF", 0.5)
SQ_END = knob("SQ_END", 32.0)          # deg: the hook hands over to the press here
SIDE_T, PRESS_T = knob("SIDE_T", 2.6), knob("PRESS_T", 1.4)
POX, PIY = knob("POX", 0.07), knob("PIY", 0.035)   # press pads: from the left edge / the free edge (m)


class LeafPushFresh(dd.LeafPush):
    """LeafPush that starts from the CURRENT commanded joints: after an SP.Move the L ArmDriver still holds the previous
    LeafPush's wrist_cmd, and a second LeafPush rebased onto it (s2: the hand jumped back 5 cm to the hook's end pose)."""

    def start(self, ctx):
        from hoigenbench.skills.reach import ArmDriver
        ArmDriver.of(ctx, self.side).wrist_cmd = None
        super().start(ctx)


def side_pf(ctx):
    if "side_pf" not in S:
        S["side_pf"] = dd.pad_frame(ctx, L, hq(L, HQS), fingers=("Index", "Middle", "Ring"), point="hook")
    return S["side_pf"]


def press_pf(ctx):
    if "press_pf" not in S:
        S["press_pf"] = dd.pad_frame(ctx, L, hq(L, HQP), fingers=("Index", "Middle"), point="pads")
    return S["press_pf"]


def lid_pt(ctx, ox, iy):
    p, Rl = lidF(ctx)
    W, D, th = (float(v) for v in C(ctx)[LID]["lid"]["size"])
    return p + Rl @ np.array([-W / 2 + ox, -D + iy, th]), Rl


def side_goals(ctx):
    if "side" in S:
        return S["side"]
    c, Rl = lid_pt(ctx, SOX, SIY)
    d, xl = -Rl[:, 2], Rl[:, 0]
    P = dd.pad_pose(side_pf(ctx), c, d, dd.rot_about(d, math.radians(SYAW)) @ xl, 0.004)
    S["side"] = [Pose(np.asarray(P.p) - knob("SVX", 0.09) * xl + knob("SVF", 0.0) * d, P.R), P]
    print("S11FO side c", np.round(c, 3), "lid", round(math.degrees(lid_q(ctx)), 1), flush=True)
    return S["side"]


def side_via(ctx):
    return side_goals(ctx)[:1]


def side_in(ctx):
    return side_goals(ctx)[1:]


def press_goals(ctx):
    c, Rl = lid_pt(ctx, POX, PIY)
    d = -Rl[:, 2]
    P = dd.pad_pose(press_pf(ctx), c, d, dd.rot_about(d, math.radians(knob("PYAW", -30.0))) @ Rl[:, 0], 0.004)   # probe_side shape=flat: 0 mm at 33/15/3 deg
    print("S11FO press c", np.round(c, 3), "lid", round(math.degrees(lid_q(ctx)), 1), flush=True)
    return [Pose(np.asarray(P.p) - 0.04 * d, P.R), Pose(np.asarray(P.p) - 0.01 * d, P.R)]


# The press as a planned joint path along the lid's closing arc (PRESS_MODE "arc"). In dev runs, at LeafPushFresh's
# start the L ArmDriver jerked the hand (0.97 m/s, a 4 cm dip and back) into the lid at 30 deg, which flew shut in 0.08 s
# and slammed the box (563-736 N); the touches were single frames, so E7's crossing rule passed in two of three runs.
# Here the pads ride the face from the lid's measured angle to closed (APRESS mm into the face), so the lid is pushed the
# whole sweep at the hand's pace (its hinge friction is 1.3x its gravity moment: it never runs ahead unless struck).
PRESS_MODE = str(knob("PRESS_MODE", "arc"))
APRESS = knob("APRESS", 0.006)   # l1: 3 mm gave ~0.5 N (pinky only), at E7's 0.5 N touch threshold
ARC_T = knob("ARC_T", 1.6)


def hinge(ctx):
    j = C(ctx)[LID]["joint"]
    return np.asarray(j["pivot_world"], float), np.asarray(j["axis_world"], float)


def press_arc_goals(ctx):
    c, Rl = lid_pt(ctx, POX, PIY)
    d = -Rl[:, 2]
    P = dd.pad_pose(press_pf(ctx), c, d, dd.rot_about(d, math.radians(knob("PYAW", -30.0))) @ Rl[:, 0], 0.004)
    piv, ax = hinge(ctx)
    q0 = lid_q(ctx)
    out = []
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        Rk = dd.rot_about(ax, -f * q0)
        out.append(Pose(piv + Rk @ (np.asarray(P.p) + APRESS * d - piv), Rk @ np.asarray(P.R)))
    print("S11FR press arc from lid", round(math.degrees(q0), 1), flush=True)
    return out


def lid_q(ctx):
    _, Rl = lidF(ctx)
    return math.acos(np.clip(Rl[2, 2], -1, 1))


# ---------------------------------------------------------------- checks
def held_ok(ctx):
    f = CW.grip_forces(ctx, R, SC)
    return (sum(f.values()) > 3.0, f"grip {sum(f.values()):.1f} N")


def load_n(ctx):
    """Kibble pieces inside the scoop's cup (rough: the cup's cylinder in its frame)."""
    p, Ro = scoop(ctx)
    o = ctx.scene.obj("kibble") if False else None
    try:
        X = np.asarray(ctx.obs["particles"]["kibble"], float)
    except Exception:  # noqa: BLE001
        return -1
    loc = (X - p) @ Ro
    r = np.hypot(loc[:, 0], loc[:, 1])
    return int(((r < 0.042) & (loc[:, 2] > -0.001) & (loc[:, 2] < H(ctx) + 0.016)).sum())


def scoop_ok(ctx):
    ok, why = held_ok(ctx)
    n = load_n(ctx)
    return (ok, f"{why}; load {n}")


ARM = ("R_arm",)
EFF = {f"R_{f}": 1.0 for f in ("thumb", "index", "middle", "ring", "little")}
DIG_ALLOW = ("scoop*", "kibble*", "bin_box_floor")


def stages(info, ctx):
    q_pre = lambda c: fist(c)["q_pre"]      # noqa: E731
    hook_q = hq(L, HOOK_Q)
    return [
        SP.Stage("pick", [
            SP.Move("R_reach", R, goals=pick_goals, hand_q=q_pre, allow=("scoop*",), T=2.2, settle=True, reach_tol=(6.0, 5.0)),
            SP.Hand("R_close", R, lambda c: S["q_sq"], 0.6, lane="R_hand", after="R_reach_settle", kw=dict(efforts=EFF)),
            SP.Raw(Step("R_sq", Squeeze(R, SC, {}, {}, target_N=SQ_N, link_cap_N=45.0, thumb_cap_N=knob("SQ_TC", 40.0), past_max=knob("SQ_PM", 1.2),
                                        caps={"middle": knob("SQ_MC", 25.0)}, on_done=sq_done, name="R_sq"),
                        lane="R_hand", after="R_close")),
            SP.Raw(Step("R_hold", Hold(), lane="R_hand", after="R_sq")),
            SP.Move("R_lift", R, goals=lift_goals, held=SC, allow=("scoop*", "bin*", "kibble*"), T=1.0, after="R_sq",
                    step_kw=dict(claims=ARM)),
        ], exit=held_ok),
        SP.Stage("scoop", [
            SP.Move("R_toscoop", R, goals=toscoop_goals, held=SC, allow=("scoop*", "kibble*"), T=2.0, after="R_lift", step_kw=dict(claims=ARM)),
            SP.Move("R_dig", R, goals=dig_goals, held=SC, allow=DIG_ALLOW, T=DIG_T, after="R_toscoop", step_kw=dict(claims=ARM, hold_s=0.3)),
            SP.Move("R_roll", R, goals=roll_goals, held=SC, allow=DIG_ALLOW, T=ROLL_T, after="R_dig", step_kw=dict(claims=ARM, hold_s=0.3)),
            SP.Move("R_up", R, goals=up_goals, held=SC, allow=("scoop*", "kibble*"), T=1.2, after="R_roll", step_kw=dict(claims=ARM, hold_s=0.5)),
        ], exit=scoop_ok, physics=True),
        SP.Stage("pour", [
            SP.Move("R_carry", R, goals=carry_goals, held=SC, allow=("scoop*", "kibble*"), T=2.2, after="R_up", step_kw=dict(claims=ARM)),
            SP.Move("R_pour", R, goals=pour_goals, held=SC, allow=("scoop*", "kibble*", "bowl*"), T=P_T, after="R_carry",
                    step_kw=dict(claims=ARM, hold_s=POUR_HOLD)),
            SP.Move("R_unpour", R, goals=unpour_goals, held=SC, allow=("scoop*", "kibble*", "bowl*"), T=1.6, after="R_pour",
                    step_kw=dict(claims=ARM, hold_s=0.3)),
        ], exit=held_ok, physics=True),
        SP.Stage("return", [
            SP.Move("R_ret", R, goals=ret_goals, held=SC, allow=("scoop*", "kibble*"), T=2.6, after="R_unpour",
                    step_kw=dict(claims=ARM, hold_s=0.3)),
            SP.Raw(Step("R_relflag", SP.Flag("s11fj_release"), lane="R_flag", after="R_ret")),
            SP.Hand("R_open", R, q_pre, 0.5, lane="R_hand", after="R_relflag"),
            SP.Move("R_out", R, goals=out_goals, hand_q=q_pre, allow=("scoop*", "kibble*", "bin*"), T=1.2, after="R_open"),
            SP.Raw(Step("R_home", JH.JointHome(R, T=1.8, retreat="up", scene=("bin_box", "bin")), lane=R, after="R_out")),   # was SP.Home (R hand on the bin front 287 N, 9 s)
        ], physics=True),
        SP.Stage("lid_close", [
            SP.Move("L_side_via", L, goals=side_via, hand_q=lambda c: hq(L, HQS), T=knob("SRT", 2.2), after="R_out",
                    step_kw=dict(stiff={"L_arm": 1.0})),
            SP.Move("L_side_in", L, goals=side_in, hand_q=lambda c: hq(L, HQS), allow=("bin",), T=0.8, after="L_side_via",
                    settle=True, step_kw=dict(stiff={"L_arm": 1.0}), settle_kw=dict(stiff={"L_arm": 1.0})),
            SP.Raw(Step("L_hook", dd.LeafPush(L, LID, math.radians(SQ_END), lambda c: -lid_n(c), hq(L, HQS), T=SIDE_T, parts=(LID,),
                                               f_set=3.0, f_max=8.0, retract=knob("SRET", 0.09), retract_dir=(1.0, 0.0, 0.0), rot_frac=SRF,   # s1: an up component lifted the lid 35 -> 51 (fingers wrapped round the edge)
                                               pad_loc=side_pf(ctx)[0], seek_max=0.04, keep_out_grasp=(LID, LID + "_box")),
                        lane=L, after="L_side_in_settle", overlap_s=0.1)),
            SP.Move("L_press_reach", L, goals=press_goals, hand_q=lambda c: hq(L, HQP), allow=("bin",), T=1.2, after="L_hook",
                    settle=True, step_kw=dict(stiff={"L_arm": 1.0}), settle_kw=dict(stiff={"L_arm": 1.0})),
        ] + ([
            SP.Raw(Step("L_press", LeafPushFresh(L, LID, 0.0, lambda c: -lid_n(c), hq(L, HQP), T=PRESS_T, parts=(LID,),
                                                f_set=3.0, f_max=8.0, retract=0.05, retract_dir=(0.0, 0.0, -1.0), rot_frac=1.0,
                                                seek_max=0.06, keep_out_grasp=(LID, LID + "_box")),
                        lane=L, after="L_press_reach_settle", overlap_s=0.1)),
        ] if PRESS_MODE != "arc" else [
            SP.Move("L_press", L, goals=press_arc_goals, hand_q=lambda c: hq(L, HQP), allow=("bin",), T=ARC_T,
                    after="L_press_reach_settle", step_kw=dict(stiff={"L_arm": 1.0})),
        ]) + [
            SP.Raw(Step("L_home", JH.JointHome(L, T=1.8, retreat="up", scene=("bin_box", "bin")), lane=L, after="L_press")),
        ], physics=True),
    ]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))
