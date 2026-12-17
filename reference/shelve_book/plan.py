"""shelve_book official-start reference (one right hand, seated).
1. tow: index + middle pads on the top cover draw the flat book toward the person until its tail overhangs the table's
   front edge (force-regulated, ends on the observed book), fingers lifted straight off;
2. tail pinch + pivot: palm up in front of the edge, long fingers under the tail, thumb on the top cover; the forearm
   pronates while the book turns about its fore-edge (which stays on the table) until it stands, spine up, by the
   bookcase's right panel; release;
3. spine web pinch (hoigenbench.grasp.webpinch) of the standing book, lift, in-air pitch to head up / spine toward the
   person while carried to the gap;
4. align in front of the gap, look again, slide down and back in, release with the centre of mass behind the board
   edge, push flush with a fingertip, hands home.
Knobs: the _FROZEN set below (single knobs may be overridden through the environment for dev runs). PROBE=1 prints
plan-time IK / clearances only.
Reads only info / obs / ctx.kin (scene object poses as observed); no hooks, welds or state writes."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _lib import finehand as FH, seatlean as SL
import geo as GEO
from hoigenbench.grasp import webpinch as WP
from hoigenbench.harness.policy import PlanPolicy
from hoigenbench.skills.executor import Plan, Step
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import commanded

# the frozen knob set of the official reference (dev runs may override single knobs through the environment)
_FROZEN = dict(
    STAGES="tip,pick,carry,insert,push,home",
    # spine web pinch of the standing book, in-air pitch (head up), insert / push / home
    HEAD="up", PH="57", ZC="0.95", LIFT="0.06", LIFT_DY="-0.05", YS_REL="0.085", CK_AX="x", UP="0.026", OPEN="0.08",
    LOWER_UP="0.010", EFF="0.5", SQ="1.5", IDLE="0", DZ_PRE="0.015", T_REACH="2.0",
    MIDA="0.25,-0.30,0.80;0.30,-0.10,1.00;0.27,0.02,1.02",
    CK="0.18,-0.04,1.01,45;0.14,-0.07,1.00,85;0.08,-0.05,0.99,89",
    # tow to the front edge, palm-up tail pinch, pivot about the fore-edge
    TIP_Y="0.04", TP_SEAT="0.008", TP_ROLL="25", TOW_G="3", TOW_LO="0.08", TOW_SA="3", TOW_F="16", TIP_CIN="0.19",
    TIP_OVER="2.0", ARC_N="8", T_TOW="2.6", TP_RET="0,-0.15,0.02", T_TPPRE="1.8", TP_TILT="8", TP_PUSHX="0.016",
)


def E(k, d=None):
    return os.environ.get(k, _FROZEN.get(k, d))
S = "R"
TH = 0.028                       # book thickness (catalog 2 x 0.014)
PH = float(E("PH", "35"))         # finger heading on the book at the gap (deg, + = fingers up-back)
ZC = float(E("ZC", "0.90"))      # spine grip height at the gap (m)
DEPTH = float(E("DEP", "0.025"))
YS_PRE = float(E("YS_PRE", "-0.015"))   # spine y in front of the gap at the carry's end
DZ_PRE = float(E("DZ_PRE", "0.025"))   # book's lowest point over the board at the carry's end
YS_REL = float(E("YS_REL", "0.093"))   # spine y at the release (CoM 20 mm behind the board edge; fingertips stay
                                       # in front of the row's spine line 0.16)
YS_PUSH = float(E("YS_PUSH", "0.146"))  # the pushing fingertip's end y (the spine ~8 mm further: 0.154 vs the row 0.16)
LIFT = float(E("LIFT", "0.08"))
SQ = float(E("SQ", "2.0"))       # closing aperture parameter (1 contact, 2 squeeze)
EFF = float(E("EFF", "0.8"))     # grip effort, thumb + long fingers
MARG = float(E("MARG", "-0.004"))  # web contact this far short of the spine (- = deeper)
UP = float(E("UP", "0.032"))     # fingers this far above the top cover on the way in
NMID = int(E("NMID", "2"))       # carry intermediate knots
STAGES = E("STAGES", "pick,carry,insert,push,home").split(",")
PROBE = E("PROBE", "0") == "1"
HEAD = E("HEAD", "down")         # head up = the tipped-book path (spine up on the table -> pitch +90 about x)
CK_AX = E("CK_AX", "y")          # carry turn axis (y: the head-down turn; x: the tipped book's pitch)
TK = E("TRUNK", "1") == "1"      # trunk joints in the carry / insert solves (a seated forward lean of ~10-17 deg)
from hoigenbench.skills.kin import TRUNK


def Ry(a):
    return FH.rot_about([0, 1, 0], a)


def book_geo(ctx):
    o = ctx.scene.obj("book")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def gap_x(ctx):
    l3, r1 = ctx.scene.obj("nb_l3"), ctx.scene.obj("nb_r1")
    return 0.5 * (float(l3.pos[0]) + float(r1.pos[0]) - TH)       # l3's right face, r1's left face (origins = faces)


def gap_book_pose(ctx, ys, dz=0.0):
    """Book pose (origin, R) upright head down in the gap, spine at y = ys, its lowest point dz over the board."""
    board = float(ctx.info["constants"]["objects"]["hutch"]["boards"][0]["z_top_world"])
    R = Ry(math.radians(90.0 if HEAD == "down" else -90.0))       # spine -y; down: head -z, top +x; up: head +z, top -x
    c = np.array([gap_x(ctx), ys + 0.08, board + 0.1175 + dz])     # box centre
    return c - R @ np.array([0, 0, 0.014]), R


class Plan_:
    def __init__(self, ctx, ph=None, zc=None):
        ph = PH if ph is None else ph
        zc = ZC if zc is None else zc
        k = ctx.kin
        k.solve_defaults["rhythm"] = True
        k.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        k.solve_defaults["joint_cost_relax"] = True
        self.ko = FH.keep_outs(ctx, S, finger_table_m=0.0)
        if TK:
            self.ko = self.ko + ctx.kin.trunk_keep_outs(S, {k: (v if v != "0" else False) for k, v in (("chair", True), ("upper", True), ("idle", E("IDLE", "keep"))) if v != "0"})
        init = ctx.info["init_targets"]
        self.trunk0 = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in TRUNK
                       if n in ctx.cmd.index}
        self.sh = WP.WebPinchShape.of(ctx, S, TH, depth=DEPTH, mcp_max=float(E("MCPMAX", "0.38")), open_m=float(E("OPEN", "0.06")))
        self.dep = self.sh.report["contact"]["depth_m"]
        bo, Rb = gap_book_pose(ctx, 0.08)
        fw = np.array([0, math.cos(math.radians(ph)), math.sin(math.radians(ph))])
        ew = np.array([gap_x(ctx), 0.08, zc])
        P = self.sh.wrist_pose(ew + self.dep * fw, [1.0, 0, 0], fw)
        c_loc, u_loc, f_loc, _ = self.sh.frame()
        self.c_loc, self.u_loc, self.f_loc = c_loc, u_loc, f_loc
        P = Pose(P.p - MARG * (P.R @ f_loc), P.R)                  # the hand as grasped (MARG deeper)
        self.Rhb = Rb.T @ P.R
        self.phb = Rb.T @ (P.p - bo)
        self.q_open, self.q_pre, self.q_sq = self.sh.q(-1.0), self.sh.q(0.0), self.sh.q(SQ)
        ff = [float(v) for v in E("FFLEX", "0.04,0.12,0.12,0.12").split(",")]   # long fingers pressed onto the cover
        for f, d in zip(("index", "middle", "ring", "little"), ff):
            self.q_sq[f"{S}_{f}_mcp_flex"] += d

    def hand_for_book(self, bo, Rb, out=0.0, up=0.0):
        R = Rb @ self.Rhb
        p = bo + Rb @ self.phb
        return Pose(p - out * (R @ self.f_loc) + up * (R @ self.u_loc), R)

    def book_for_hand(self, P):
        Rb = P.R @ self.Rhb.T
        return P.p - Rb @ self.phb, Rb

    def solve(self, ctx, P, hq, seed=None, iters=200, trunk=False, restarts=None, base=None):
        if base:                                                   # e.g. the held trunk lean
            seed = dict(base, **(seed or {}))
        sol = FH.solve(ctx, S, P, hq, self.ko, seed=seed, iters=iters,
                       restarts=(seed is None or base is not None) if restarts is None else restarts, trunk=trunk)
        q = FH.arm_q(sol, S, hq)
        q = {k: v for k, v in q.items() if k.startswith(S + "_") or (trunk and k in self.trunk0)}
        if TK:                                                     # every knot carries the trunk (unsolved: as the seed)
            q = dict({n: float((seed or {}).get(n, v)) for n, v in self.trunk0.items()}, **q)
        return q, sol


def report(tag, sol):
    print(f"[plan] {tag}: {sol.pos_err_m * 1e3:.1f} mm {math.degrees(sol.rot_err_rad):.1f} deg "
          f"ko {getattr(sol, 'keepout_violation_m', 0) * 1e3:.1f}", flush=True)


def fk_wrist(ctx, q):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(q); k._fk()
    return k.wrist(S)


def path_check(ctx, pl, Q, tag, n=24, skip=()):
    """FK along the JointPath-like spline through Q (list of arm dicts): book clearance + arm keep-outs."""
    names = [k for k in Q[0] if k in Q[-1]]
    A = np.array([[q[k] for k in names] for q in Q])
    worst = (np.inf, "", 0)
    kow = (np.inf, "", 0)
    C = ctx.info["constants"]
    for s_ in np.linspace(0, 1, n + 1):
        x = s_ * (len(Q) - 1)
        i = min(int(x), len(Q) - 2)
        t = x - i
        q = dict(zip(names, (1 - t) * A[i] + t * A[i + 1]))
        W = fk_wrist(ctx, q)
        bo, Rb = pl.book_for_hand(W)
        d, nm = GEO.clearance(C, bo, Rb, skip=skip)
        cl = ctx.kin.clearances(S, pl.ko)
        mko = min(((v, f"{a}:{g}") for a, gs in cl.items() for g, v in gs.items()), default=(np.inf, ""))
        lo = float(GEO.book_points(bo, Rb)[:, 2].min())
        if PROBE:
            print(f"   {tag} s={s_:.2f} book c=({bo[0]:+.3f},{bo[1]:+.3f},{bo[2]:.3f}) low {lo:.3f} clr {d * 1e3:6.1f} {nm:8s} "
                  f"ko {mko[0] * 1e3:6.1f} {mko[1]} pron {math.degrees(q.get('R_forearm_pron', 0)):.0f} "
                  f"wf {math.degrees(q.get('R_wrist_flex', 0)):.0f}", flush=True)
        if d < worst[0]:
            worst = (d, nm, s_)
        if mko[0] < kow[0]:
            kow = (mko[0], mko[1], s_)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    print(f"[plan] path {tag}: book clr {worst[0] * 1e3:.1f} mm ({worst[1]} at s {worst[2]:.2f}); arm ko {kow[0] * 1e3:.1f} mm "
          f"({kow[1]} at s {kow[2]:.2f})", flush=True)
    return worst, kow


def carry_knots(ctx, pl, q_l, q_G, lift, G1):
    """Intermediate carry knots: the book turns about the world y axis through the spine grip (head down) while the
    grip rises and moves left; waypoints (x, y, z of the grip, turn deg) from CK (';'-separated), each solved warm from
    both ends (forward chain from the lift, backward from the gap front); the better (error, then nearer the chord)."""
    g0 = lift.p + lift.R @ pl.c_loc
    g1 = G1.p + G1.R @ pl.c_loc
    wps = []
    for w in E("CK", f"0.17,{g0[1]:.3f},0.89,45;0.07,-0.03,0.93,80").split(";"):
        x, y, z, th = (float(v) for v in w.split(","))
        Rh = FH.rot_about([1, 0, 0] if CK_AX == "x" else [0, 1, 0], math.radians(th)) @ lift.R
        g = np.array([x, y, z])
        wps.append(Pose(g - Rh @ pl.c_loc, Rh))
    print("[plan] carry grip", np.round(g0, 3), "->", np.round(g1, 3), flush=True)
    names = [k for k in q_G if k in q_l]
    qa = np.array([q_l[k] for k in names]); qb = np.array([q_G[k] for k in names])
    n = len(wps)
    fw, bw = [], [None] * n
    q = q_l
    for P in wps:
        q, sol = pl.solve(ctx, P, pl.q_sq, seed=q, iters=200, trunk=TK, restarts=False)
        fw.append((q, sol))
    q = q_G
    for i in range(n - 1, -1, -1):
        q, sol = pl.solve(ctx, wps[i], pl.q_sq, seed=q, iters=200, trunk=TK, restarts=False)
        bw[i] = (q, sol)
    knots = []
    for i in range(n):
        s_ = (i + 1) / (n + 1)
        chord = qa + s_ * (qb - qa)
        cand = []
        for tag, (q, sol) in (("fw", fw[i]), ("bw", bw[i])):
            dq = float(np.linalg.norm(np.array([q[k] for k in names]) - chord))
            cand.append((sol.pos_err_m + 0.002 * dq + 0.5 * getattr(sol, "keepout_violation_m", 0), tag, q, sol, dq))
        cand.sort(key=lambda c: c[0])
        _, tag, q, sol, dq = cand[0]
        report(f"carry k{i} {tag} (dq {dq:.2f}; other {cand[1][3].pos_err_m * 1e3:.1f} mm)", sol)
        knots.append(q)
    return knots


TOWLOG = []
TTK = TK and E("TOW_TRUNK", "1") == "1"   # trunk in the tow solves (lean over the far book)


def turn_steps(ctx, pl, bo0, Rb0, steps):
    """Official start: the book lies spine right (yaw 90). A fingertip tow turns it -90 deg and draws it to the table
    edge: the index + middle pads press the top cover TOW_IN in from the spine middle and are drawn toward the person
    along a quarter arc (radius ARC_R) curving left; the book trails its centre of mass behind the contact, so the
    spine turns to face the pull. Returns (first step name for the pick to follow, planned book pose after the tow)."""
    cover = float(bo0[2]) + TH
    spine_mid = bo0 + Rb0 @ np.array([0, -0.08, 0])
    inward = Rb0 @ np.array([0, 1.0, 0])
    p0 = spine_mid + float(E("TOW_IN", "0.02")) * inward
    q_t = dict(pl.q_open)
    for f in ("index", "middle", "ring", "little"):
        q_t[f"{S}_{f}_mcp_flex"] = float(E("TOW_MCP", "0.12"))
        q_t[f"{S}_{f}_curl"] = float(E("TOW_CURL", "0.15"))
    for j, v in zip(("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex"),
                    [float(x) for x in E("TOW_THUMB", "0.35,0.0,0.0,0.25,0.25").split(",")]):
        q_t[f"{S}_{j}"] = v                                     # thumb tucked beside the index, off the cover
    pa, yw = math.radians(float(E("TOW_A", "55"))), math.radians(float(E("TOW_YAW", "0")))
    fw = np.array([-math.sin(yw) * math.cos(pa), math.cos(yw) * math.cos(pa), -math.sin(pa)])
    Rt = FH.align(pl.f_loc, fw, pl.u_loc, [0, 0, 1.0])
    # fingertip midpoint (index, middle) in the wrist frame at the tow posture
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(q_t); k._fk()
    W = k.wrist(S); tips = k.fingertips(S)
    tl = W.R.T @ (0.5 * (tips[1] + tips[2]) - W.p)
    k.sync(ctx.obs["mj_qpos"])
    if E("TOWPROBE") == "1":
        for a_ in (35, 55, 70):
            for y_ in (-30, 0, 15, 35):
                fw_ = np.array([-math.sin(math.radians(y_)) * math.cos(math.radians(a_)), math.cos(math.radians(y_)) * math.cos(math.radians(a_)), -math.sin(math.radians(a_))])
                R2 = FH.align(pl.f_loc, fw_, pl.u_loc, [0, 0, 1.0])
                k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(q_t); k._fk()
                out = []
                for tk in (False, True):
                    for pt in (np.r_[p0[:2], cover - 0.004], np.array([0.24, 0.03, cover - 0.004])):
                        q_, so = pl.solve(ctx, Pose(pt - R2 @ tl, R2), q_t, iters=200, trunk=tk)
                        out.append(f"{so.pos_err_m * 1e3:5.1f}")
                print(f"[tp] a {a_} yaw {y_}: arm start/end {out[0]}/{out[1]}  trunk {out[2]}/{out[3]}", flush=True)
    pen = float(E("TOW_PEN", "0.006"))
    R_ = float(E("ARC_R", "0.17")); th1 = math.radians(float(E("ARC_TH", "90")))
    c = p0[:2] + np.array([-R_, 0.0])
    via = np.array([float(p0[0]) - 0.02, float(E("TOW_VIA_Y", "-0.06")), cover + float(E("TOW_VIA_Z", "0.10"))])
    q_via, s_via = pl.solve(ctx, Pose(via - Rt @ tl, Rt), q_t, iters=200, trunk=TTK)
    report("tow via (in front of the table edge)", s_via)
    pts = [np.r_[p0[:2], cover + 0.03], np.r_[p0[:2], cover - pen]]
    for th in np.linspace(0, th1, int(E("ARC_N", "7")))[1:]:
        pts.append(np.r_[c + R_ * np.array([math.cos(th), -math.sin(th)]), cover - pen])
    pts.append(pts[-1] + np.array([0, 0, 0.035]))
    qs, q = [], q_via
    for i, pt in enumerate(pts):
        q, sol = pl.solve(ctx, Pose(pt - Rt @ tl, Rt), q_t, seed=q, iters=200, trunk=TTK)
        report(f"tow k{i} ({pt[0]:+.3f},{pt[1]:+.3f},{pt[2]:.3f})", sol)
        qs.append(q)
    NOTOW = E("TIP_NOTOW") == "1"                                 # dev: the book starts already towed (rig start)
    if not NOTOW:
      steps.append(Step("tow_reach", FH.JointPath(S, [q_via, qs[0]], T=float(E("T_TREACH", "1.3")), name="tow_reach"), lane=S))
    steps.append(Step("tow_down", FH.JointPath(S, qs[1:2], T=0.35, name="tow_down"), lane=S, after="tow_reach"))
    if E("TOWF", "1") == "1":                                   # force-regulated: hi / lo knot sets, blended
        import tow as TW
        his, los, q1, q2 = [], [], qs[1], qs[1]
        for pt in pts[1:-1]:
            q1, s1 = pl.solve(ctx, Pose(pt + np.array([0, 0, pen + 0.004]) - Rt @ tl, Rt), q_t, seed=q1, iters=150, trunk=TTK)
            q2, s2 = pl.solve(ctx, Pose(pt + np.array([0, 0, pen - float(E("TOW_LO", "0.035"))]) - Rt @ tl, Rt), q_t,
                              seed=q2, iters=150, trunk=TTK)
            his.append(q1); los.append(q2)
        print(f"[plan] tow hi/lo sets: worst {max(s1.pos_err_m, s2.pos_err_m) * 1e3:.1f} mm", flush=True)
        qs[1] = his[0]
        TOWLOG.clear()
        steps.append(Step("tow", TW.TowPath(S, his, los, T=float(E("T_TOW", "2.2")), f_des=float(E("TOW_F", "8")),
                                            gain=float(E("TOW_G", "1.5")), w0=0.3, log=TOWLOG, name="tow",
                                            stiff={"R_arm": float(E("TOW_SA", "1.3")), "R_hand": float(E("TOW_SH", "1.5"))},
                                            efforts={f"{S}_{f}": 1.0 for f in ("index", "middle", "ring", "little")}),
                          lane=S, after="tow_down"))
    else:
        steps.append(Step("tow", FH.JointPath(S, qs[2:-1], T=float(E("T_TOW", "2.2")), name="tow"), lane=S,
                          after="tow_down"))
    steps.append(Step("tow_up", FH.JointPath(S, qs[-1:], T=0.3, name="tow_up"), lane=S, after="tow"))
    # the planned pick pose: yaw 0, spine over the table edge by OVER
    Rb = np.eye(3)
    over = float(E("OVER", "0.04"))
    bo = np.array([float(E("PICK_X", "0.24")), -over + 0.08, float(bo0[2])])
    return "tow_up", bo, Rb


def tip_steps(ctx, pl, bo0, Rb0, steps):
    """The first stage from the OFFICIAL start (book flat, spine right, head away from the person).
    1. tow: index + middle pads on the top cover draw the book toward the person along its long axis until its tail
       overhangs the table's front edge (force-regulated, ends on the observed book position);
    2. tail pinch: the hand turns palm up in front of the table edge, the long fingers slide under the overhanging tail,
       the thumb closes on the top cover (the text's "thumb on the cover, fingers under its edge");
    3. pivot: the forearm pronates to neutral while the book turns about its fore-edge, which stays on the table (the
       book is not lifted), until it stands on its fore-edge, spine up; it is slid against the bookcase's right panel;
    4. release + withdraw toward the person. The spine pinch chain then takes the standing book.
    Returns (last step name, the planned standing book pose)."""
    import tow as TW
    C = ctx.info["constants"]
    cover = float(bo0[2]) + TH
    head = Rb0 @ np.array([1.0, 0, 0])                           # tail -> head (+y at the official start)
    tail_mid = bo0 + Rb0 @ np.array([-0.1175, 0, 0])
    y_t = float(E("TIP_Y", "0.045"))                             # the book centre's y after the tow
    D = float(bo0[1]) - y_t
    p0 = tail_mid + float(E("TIP_CIN", "0.09")) * head
    q_t = dict(pl.q_open)
    for f in ("index", "middle", "ring", "little"):
        q_t[f"{S}_{f}_mcp_flex"] = float(E("TOW_MCP", "0.12"))
        q_t[f"{S}_{f}_curl"] = float(E("TOW_CURL", "0.15"))
    for j, v in zip(("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex"),
                    [float(x) for x in E("TOW_THUMB", "0.35,0.0,0.0,0.25,0.25").split(",")]):
        q_t[f"{S}_{j}"] = v
    pa, yw = math.radians(float(E("TOW_A", "55"))), math.radians(float(E("TOW_YAW", "0")))
    fw = np.array([-math.sin(yw) * math.cos(pa), math.cos(yw) * math.cos(pa), -math.sin(pa)])
    Rt = FH.align(pl.f_loc, fw, pl.u_loc, [0, 0, 1.0])
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(q_t); k._fk()
    W = k.wrist(S); tips = k.fingertips(S)
    tl = W.R.T @ (0.5 * (tips[1] + tips[2]) - W.p)
    k.sync(ctx.obs["mj_qpos"])
    pen = float(E("TOW_PEN", "0.006"))
    y_end = max(float(p0[1]) - float(E("TIP_OVER", "1.25")) * D, float(E("TIP_YMIN", "-0.01")))
    via = np.array([float(p0[0]) + 0.02, float(E("TOW_VIA_Y", "-0.10")), cover + float(E("TOW_VIA_Z", "0.10"))])
    q_via, s_via = pl.solve(ctx, Pose(via - Rt @ tl, Rt), q_t, iters=200, trunk=TTK)
    report("tow via", s_via)
    pts = [np.r_[p0[:2], cover + 0.03], np.r_[p0[:2], cover - pen]]
    for y_ in np.linspace(float(p0[1]), y_end, int(E("ARC_N", "6")))[1:]:
        pts.append(np.array([p0[0], y_, cover - pen]))
    qs, q = [], q_via
    for i, pt in enumerate(pts):
        q, sol = pl.solve(ctx, Pose(pt - Rt @ tl, Rt), q_t, seed=q, iters=200, trunk=TTK)
        report(f"tow k{i} ({pt[0]:+.3f},{pt[1]:+.3f},{pt[2]:.3f})", sol)
        qs.append(q)
    his, los, q1, q2 = [], [], qs[1], qs[1]
    for pt in pts[1:]:
        q1, s1 = pl.solve(ctx, Pose(pt + np.array([0, 0, pen + 0.004]) - Rt @ tl, Rt), q_t, seed=q1, iters=150, trunk=TTK)
        q2, s2 = pl.solve(ctx, Pose(pt + np.array([0, 0, pen - float(E("TOW_LO", "0.035"))]) - Rt @ tl, Rt), q_t,
                          seed=q2, iters=150, trunk=TTK)
        his.append(q1); los.append(q2)
    print(f"[plan] tow hi/lo: last {max(s1.pos_err_m, s2.pos_err_m) * 1e3:.1f} mm; D {D:.3f} hand {p0[1]:.3f} -> {y_end:.3f}", flush=True)
    NOTOW = E("TIP_NOTOW") == "1"                                 # dev: the book starts already towed (rig start)
    if not NOTOW:
      steps.append(Step("tow_reach", FH.JointPath(S, [q_via, qs[0]], T=float(E("T_TREACH", "1.4")), name="tow_reach"), lane=S))
      steps.append(Step("tow_down", FH.JointPath(S, [his[0]], T=0.3, name="tow_down"), lane=S, after="tow_reach"))

    def towed(ctx):
        return float(book_geo(ctx)[0][1]) <= y_t + 0.002
    TOWLOG.clear()
    if not NOTOW:
      steps.append(Step("tow", TW.TowPath(S, his, los, T=float(E("T_TOW", "2.0")), f_des=float(E("TOW_F", "10")),
                                        gain=float(E("TOW_G", "1.5")), w0=0.3, log=TOWLOG, name="tow", until=towed, min_rate=float(E("TOW_MINR", "0.0")),
                                        stiff={"R_arm": float(E("TOW_SA", "1.3")), "R_hand": float(E("TOW_SH", "1.5"))},
                                        efforts={f"{S}_{f}": 1.0 for f in ("index", "middle", "ring", "little")}),
                      lane=S, after="tow_down"))

    # ---- the tail pinch (fingers under the overhanging tail, thumb on the top cover), in the book frame
    c_ = tail_mid + np.array([0, 0, 0.014]) + pl.dep * head
    roll = math.radians(float(E("TP_ROLL", "0")))                 # hand rolled toward neutral about the finger axis
    P2 = pl.sh.wrist_pose(c_, FH.rot_about(head, -roll) @ (Rb0 @ np.array([0, 0, -1.0])), head)
    P2 = Pose(P2.p - (MARG + float(E("TP_SEAT", "0.0"))) * (P2.R @ pl.f_loc), P2.R)
    Rhb2, phb2 = Rb0.T @ P2.R, Rb0.T @ (P2.p - bo0)

    def hand2(bo, Rb, out=0.0, up=0.0):
        R = Rb @ Rhb2
        return Pose(bo + Rb @ phb2 - out * (R @ pl.f_loc) + up * (R @ pl.u_loc), R)

    OUT2, UP2 = float(E("TP_OUT", "0.04")), float(E("TP_UP", "0.03"))
    R_T = np.array([[0, 0, -1.0], [1.0, 0, 0], [0, -1.0, 0]])     # head +y, spine +z, top cover -x
    panel_x = float(E("PANEL_X", "0.15"))                         # the hutch's right panel, outer face
    bo_T = np.array([panel_x + 0.001 + TH, float(E("STAND_Y", "0.0675")), float(bo0[2]) + 0.08])
    eff2 = {f"{S}_{f}": float(E("TP_EFF", "0.8")) for f in ("thumb", "index", "middle", "ring", "little")}

    def pivot_poses(bo, Rb, W0, n=3):
        a = Rb @ np.array([1.0, 0, 0])
        Pv = bo + Rb @ np.array([0, 0.08, 0]) + np.array([0, 0, -float(E("TP_PRESS", "0.003"))])
        out = []
        for th in np.linspace(0, 90, n + 1)[1:]:
            Rr = FH.rot_about(a, -math.radians(th))
            out.append(Pose(Pv + Rr @ (W0.p - Pv), Rr @ W0.R))
        Rc = FH.rot_about([0, 1.0, 0], math.radians(float(E("TP_TILT", "0"))))   # command tilted back: the pinch's
        Pb = np.array([bo_T[0] - 0.5 * TH, bo_T[1], bo_T[2] - 0.08])               # compliance leans the top to the panel
        RD = Rc @ R_T @ Rb.T
        bT = Pb + Rc @ (bo_T - Pb) + np.array([-float(E("TP_PUSHX", "0.003")), 0, -float(E("TP_PRESS", "0.003"))])
        out.append(Pose(RD @ (W0.p - bo) + bT, RD @ W0.R))
        return out

    # plan-time check on the nominal towed pose
    bo_n = np.array([bo0[0], min(y_t, float(bo0[1])), bo0[2]])
    q_pv, s_ = pl.solve(ctx, Pose(hand2(bo_n, Rb0, OUT2, UP2).p + np.array([float(v) for v in E("TP_VIA", "0,-0.02,-0.05").split(",")]), hand2(bo_n, Rb0).R), pl.q_open, seed=None)
    report("tp via (nominal)", s_)
    q_p2, s_ = pl.solve(ctx, hand2(bo_n, Rb0, OUT2, UP2), pl.q_open, seed=q_pv)
    report("tp pre (nominal)", s_)
    q_g2, s_ = pl.solve(ctx, hand2(bo_n, Rb0), pl.q_pre, seed=q_p2)
    report("tp grasp (nominal)", s_)
    if PROBE:
        ctx.kin.sync(ctx.obs["mj_qpos"]); ctx.kin.set_commanded(ctx.cmd.targets); ctx.kin.set_commanded(q_g2); ctx.kin._fk()
        cl = ctx.kin.clearances(S, pl.ko)
        print("[plan] tp grasp ko", sorted((round(v * 1e3, 1), f"{a}:{g}") for a, gs in cl.items() for g, v in gs.items())[:5],
              "tips", np.round(ctx.kin.fingertips(S), 3).tolist(), "q", {k_: round(math.degrees(v)) for k_, v in q_g2.items() if "R_" in k_ and not any(f in k_ for f in ("index", "middle", "ring", "little", "thumb"))}, flush=True)
        ctx.kin.sync(ctx.obs["mj_qpos"])
    print("[plan] tp wrist", np.round(hand2(bo_n, Rb0).p, 3), "pron", round(math.degrees(q_g2.get("R_forearm_pron", 0))),
          "wf", round(math.degrees(q_g2.get("R_wrist_flex", 0))), flush=True)
    q = q_g2
    for i, P in enumerate(pivot_poses(bo_n, Rb0, hand2(bo_n, Rb0))):
        q, s_ = pl.solve(ctx, P, pl.q_sq, seed=q, iters=150)
        report(f"pivot k{i} wrist {np.round(P.p, 3)} pron {math.degrees(q.get('R_forearm_pron', 0)):.0f}", s_)
    q_bk, s_ = pl.solve(ctx, Pose(P.p + np.array([0, -float(E("TP_BACK", "0.08")), 0.0]), P.R), pl.q_open, seed=q, iters=150)
    report("tp back (nominal)", s_)

    VIA2 = np.array([float(v) for v in E("TP_VIA", "0,-0.02,-0.05").split(",")])
    RET2 = np.array([float(v) for v in E("TP_RET", "0,-0.07,0.03").split(",")])

    def pre_knots(ctx):
        bo, Rb = book_geo(ctx)
        print("[live] book after the tow", np.round(bo, 4), "yaw", round(math.degrees(math.atan2(Rb[1, 0], Rb[0, 0])), 1), flush=True)
        q0 = commanded(ctx, list(q_p2))
        W0 = fk_wrist(ctx, q0)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        qr, sr = pl.solve(ctx, Pose(W0.p + RET2, W0.R), q_t, seed=q0, iters=150)
        report("tp retract (live)", sr)
        Pp = hand2(bo, Rb, OUT2, UP2)
        qa, sa = pl.solve(ctx, Pose(Pp.p + VIA2, Pp.R), pl.q_open, seed=q_pv, iters=150)
        report("tp via (live)", sa)
        qb, sb = pl.solve(ctx, Pp, pl.q_open, seed=qa, iters=150)
        report("tp pre (live)", sb)
        return [qa, qb] if NOTOW else [dict(qr, **{k_: v for k_, v in q_t.items()}), qa, qb]

    def live2(tag, up, hq):
        def fn(ctx):
            bo, Rb = book_geo(ctx)
            q, sol = pl.solve(ctx, hand2(bo, Rb, 0.0, up), hq, seed=commanded(ctx, list(q_p2)), iters=150)
            report(f"{tag} (live)", sol)
            return [q]
        return fn

    def pivot_knots(ctx):
        bo, Rb = book_geo(ctx)
        q0 = commanded(ctx, list(q_g2))
        W0 = fk_wrist(ctx, q0)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        ks, q = [], q0
        for i, P in enumerate(pivot_poses(bo, Rb, W0)):
            q, sol = pl.solve(ctx, P, pl.q_sq, seed=q, iters=150)
            report(f"pivot k{i} (live)", sol)
            ks.append(q)
        return ks

    def back_knots(ctx):
        q0 = commanded(ctx, list(q_g2))
        W0 = fk_wrist(ctx, q0)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        bo, Rb = book_geo(ctx)
        print("[live] book standing", np.round(bo, 4), "head", np.round(Rb[:, 0], 3), "spine", np.round(-Rb[:, 1], 3), flush=True)
        q, sol = pl.solve(ctx, Pose(W0.p + np.array([float(E("TP_BACKX", "0.0")), -float(E("TP_BACK", "0.08")), 0.0]), W0.R), pl.q_open, seed=q0, iters=150)
        report("tp back (live)", sol)
        return [q]

    def off_knots(ctx):                                          # fingers straight up off the cover (the tow ends on
        q0 = commanded(ctx, list(q_p2))                          # the observed book; no drag on the way out)
        W0 = fk_wrist(ctx, q0)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        qo, so = pl.solve(ctx, Pose(W0.p + np.array([float(v) for v in E("TOW_OFF", "0,0.01,0.05").split(",")]), W0.R), q_t, seed=q0, iters=150)
        report("tow off (live)", so)
        return [dict(qo, **{k_: v for k_, v in q_t.items()})]
    if not NOTOW:
        steps.append(Step("tow_off", FH.JointPath(S, off_knots, T=float(E("T_TOWOFF", "0.4")), name="tow_off"), lane=S, after="tow"))
    steps.append(Step("tp_pre", FH.JointPath(S, pre_knots, T=float(E("T_TPPRE", "1.5")), name="tp_pre"), lane=S, after=None if NOTOW else "tow_off"))
    steps.append(Step("tp_in", FH.JointPath(S, live2("tp_in", float(E("TP_UP0", "0.014")), pl.q_open), T=0.6, name="tp_in"), lane=S, after="tp_pre"))
    steps.append(Step("tp_seat", FH.JointPath(S, live2("tp_seat", float(E("TP_UP1", "0.008")), pl.q_pre), T=0.35, name="tp_seat"), lane=S, after="tp_in"))
    steps.append(Step("tp_close", FH.HandTo(S, pl.q_sq, T=0.4, efforts=eff2, name="tp_close"), lane=S, after="tp_seat"))
    steps.append(Step("pivot", FH.JointPath(S, pivot_knots, T=float(E("T_PIVOT", "2.0")), efforts=eff2, name="pivot"), lane=S, after="tp_close"))
    steps.append(Step("tp_release", FH.HandTo(S, pl.q_open, T=0.4, name="tp_release"), lane=S, after="pivot"))
    steps.append(Step("tp_back", FH.JointPath(S, back_knots, T=0.5, name="tp_back"), lane=S, after="tp_release"))
    return "tp_back", bo_T, R_T


class Policy(PlanPolicy):
    def build(self, info, ctx):
        if E("GRID") == "1":
            grid(ctx)
            return Plan()
        pl = Plan_(ctx)
        bo0, Rb0 = book_geo(ctx)
        print("[plan] book", np.round(bo0, 4), "yaw", round(math.degrees(math.atan2(Rb0[1, 0], Rb0[0, 0])), 1),
              "gap_x", round(gap_x(ctx), 4), "depth", round(pl.dep, 4), flush=True)
        steps = []
        hold_eff = {f"{S}_{f}": EFF for f in ("thumb", "index", "middle", "ring", "little")}
        first = None
        if "turn" in STAGES:
            first, bo0, Rb0 = turn_steps(ctx, pl, bo0, Rb0, steps)
        if "tip" in STAGES:
            first, bo0, Rb0 = tip_steps(ctx, pl, bo0, Rb0, steps)
            if E("TIP_ONLY") == "1":
                return Plan(*steps)

        G = pl.hand_for_book(bo0, Rb0)
        pre = pl.hand_for_book(bo0, Rb0, out=0.045, up=UP)
        q_pre, s_pre = pl.solve(ctx, pre, pl.q_open)
        report("pre", s_pre)
        q_g, s_g = pl.solve(ctx, G, pl.q_pre, seed=q_pre)
        report("grasp", s_g)
        if E("MIDR"):                                              # via knots relative to the pre pose
            vias = []
            for w in E("MIDR").split(";"):
                q_v, s_v = pl.solve(ctx, Pose(pre.p + np.array([float(v) for v in w.split(",")]), pre.R), pl.q_open, seed=q_pre)
                report(f"reach via (rel) {w}", s_v)
                vias.append(q_v)
            q_m = vias
        elif E("MIDA"):                                              # absolute via knots (wrist x,y,z;...)
            vias = []
            for w in E("MIDA").split(";"):
                q_v, s_v = pl.solve(ctx, Pose(np.array([float(v) for v in w.split(",")]), pre.R), pl.q_open, seed=q_pre)
                report(f"reach via {w}", s_v)
                vias.append(q_v)
            q_m = vias
        else:
            q_m, s_m = pl.solve(ctx, Pose(pre.p + np.array([float(v) for v in E("MID", "0,-0.10,0.07").split(",")]), pre.R),
                                pl.q_open, seed=q_pre)
            report("reach mid", s_m)
            q_m = [q_m]
        lift = Pose(G.p + np.array([0, float(E("LIFT_DY", "-0.01")), LIFT]), G.R)
        q_l, s_l = pl.solve(ctx, lift, pl.q_sq, seed=q_g)
        report("lift", s_l)
        # the carry's end: book upright head down in front of the gap, then the insertion knots
        bo1, Rb1 = gap_book_pose(ctx, YS_PRE, dz=DZ_PRE)
        G1 = pl.hand_for_book(bo1, Rb1)
        q_G, s_G = pl.solve(ctx, G1, pl.q_sq, seed=None, trunk=TK)
        report("gap_front", s_G)
        bo2, Rb2 = gap_book_pose(ctx, YS_PRE, dz=0.004)
        q2, s2 = pl.solve(ctx, pl.hand_for_book(bo2, Rb2), pl.q_sq, seed=q_G, iters=150, trunk=TK)
        report("ins_down", s2)
        bo3, Rb3 = gap_book_pose(ctx, YS_REL, dz=0.003)
        q3, s3 = pl.solve(ctx, pl.hand_for_book(bo3, Rb3), pl.q_sq, seed=q2, iters=150, trunk=TK)
        report("ins_back", s3)
        if E("INS_RS", "1") == "1":                                # also from scratch (restarts); keep the better
            q3b, s3b = pl.solve(ctx, pl.hand_for_book(bo3, Rb3), pl.q_sq, seed=None, iters=200, trunk=TK)
            report("ins_back (restarts)", s3b)
            if s3b.pos_err_m < s3.pos_err_m - 0.002:
                q3, s3 = q3b, s3b
        mids = carry_knots(ctx, pl, q_l, q_G, lift, G1)
        carry = [q_l] + mids + [q_G]
        path_check(ctx, pl, [q_l, q_G], "chord")
        path_check(ctx, pl, carry, "knots")
        path_check(ctx, pl, [q_G, q2, q3], "insert", skip=("nb_l3", "nb_r1"))
        if PROBE and E("PPROBE") == "1":
            ctx.kin.sync(ctx.obs["mj_qpos"]); ctx.kin.set_commanded(ctx.cmd.targets); ctx.kin.set_commanded(dict(q3, **pl.q_open)); ctx.kin._fk()
            W3 = ctx.kin.wrist(S)
            tips = ctx.kin.fingertips(S)
            tl = W3.R.T @ (0.5 * (tips[1] + tips[2]) - W3.p)
            ctx.kin.sync(ctx.obs["mj_qpos"])
            for zp in [float(v) for v in E("PP_Z", "0.04,0.055").split(",")]:
                for pa in [float(v) for v in E("PP_A", "0,15,30").split(",")]:
                    for yw in [float(v) for v in E("PP_YAW", "0,20").split(",")]:
                        fw = np.array([-math.sin(math.radians(yw)) * math.cos(math.radians(pa)), math.cos(math.radians(yw)) * math.cos(math.radians(pa)), -math.sin(math.radians(pa))])
                        Rp = FH.align(pl.f_loc, fw, pl.u_loc, [0, 0, 1.0])
                        tgt = np.array([gap_x(ctx), YS_REL - 0.012, 0.758 + zp])
                        qa_, sa = pl.solve(ctx, Pose(tgt - Rp @ tl, Rp), pl.q_open, seed=q3, iters=200, trunk=TK, restarts=True)
                        qb_, sb = pl.solve(ctx, Pose(tgt + np.array([0, YS_PUSH - YS_REL + 0.012, 0]) - Rp @ tl, Rp), pl.q_open, seed=qa_, iters=150, trunk=TK, restarts=False)
                        print(f"[pp] down zp {zp} pitch {pa} yaw {yw}: start {sa.pos_err_m*1e3:.1f} mm {math.degrees(sa.rot_err_rad):.0f} deg ko {getattr(sa,'keepout_violation_m',0)*1e3:.1f} end {sb.pos_err_m*1e3:.1f} mm ko {getattr(sb,'keepout_violation_m',0)*1e3:.1f}", flush=True)
        if PROBE:
            return Plan()

        def live(tag, out, up, hq):                              # re-solved from the book as seen at the step start
            def fn(ctx):
                bo, Rb = book_geo(ctx)
                seed = commanded(ctx, list(q_pre))
                q, sol = pl.solve(ctx, pl.hand_for_book(bo, Rb, out, up), hq, seed=seed, iters=150)
                report(f"{tag} (live)", sol)
                return [q]
            return fn
        steps.append(Step("reach", FH.JointPath(S, q_m + [q_pre], T=float(E("T_REACH", "1.3")), name="reach"), lane=S,
                          after=first))
        if "pick" not in STAGES:
            return Plan(*steps[:-1])
        steps.append(Step("slide", FH.JointPath(S, live("slide", 0.0, UP, pl.q_open), T=0.55, name="slide"), lane=S,
                          after="reach"))
        steps.append(Step("lower", FH.JointPath(S, live("lower", 0.0, float(E("LOWER_UP", "0.002")), pl.q_pre), T=0.4, name="lower"),
                          lane=S, after="slide"))
        steps.append(Step("close", FH.HandTo(S, pl.q_sq, T=0.45, efforts=hold_eff, name="close"), lane=S,
                          after="lower"))

        def lift_carry(ctx):
            q0 = commanded(ctx, list(q_g))
            W = fk_wrist(ctx, q0)
            ctx.kin.sync(ctx.obs["mj_qpos"])
            q, sol = pl.solve(ctx, Pose(W.p + np.array([0, float(E("LIFT_DY", "-0.01")), LIFT]), W.R), pl.q_sq, seed=q0,
                              iters=150)
            report("lift (live)", sol)
            ks = [q]
            if "carry" in STAGES:
                ks += mids + [q_G]
            return ks
        T_lc = float(E("T_LIFT", "0.7")) + (float(E("T_CARRY", "1.8")) if "carry" in STAGES else 0.0)
        steps.append(Step("lift", FH.JointPath(S, lift_carry, T=T_lc, efforts=hold_eff, name="lift"), lane=S,
                          after="close"))
        prev, q_prev = "lift", q_G
        def ins_knots(ctx, tags=("ins_down", "ins_back")):       # the book as seen now -> the gap (world-frame correction)
            bo, Rb = book_geo(ctx)
            q0 = commanded(ctx, list(q2))
            W = fk_wrist(ctx, q0)
            ctx.kin.sync(ctx.obs["mj_qpos"])
            ks, q = [], q0
            print("[live] book at the gap front", np.round(bo, 4), "head", np.round(Rb[:, 0], 3), "spine",
                  np.round(-Rb[:, 1], 3), flush=True)
            for tag, (bd, Rd) in (("ins_down", (bo2, Rb2)), ("ins_back", (bo3, Rb3))):
                if tag not in tags:
                    continue
                RD = Rd @ Rb.T
                P = Pose(RD @ (W.p - bo) + bd, RD @ W.R)
                best_ = None
                for sd in ([q] + ([q3] if tag == "ins_back" else [])):      # the plan-time release as a 2nd seed
                    qq, sol = pl.solve(ctx, P, pl.q_sq, seed=sd, iters=150, trunk=TK, restarts=False)
                    if best_ is None or sol.pos_err_m < best_[1].pos_err_m:
                        best_ = (qq, sol)
                q, sol = best_
                report(f"{tag} (live)", sol)
                ks.append(q)
            return ks
        if "insert" in STAGES:
            if E("INS2", "1") == "1":                              # align in front of the gap, look again, then in
                steps.append(Step("ins_align", FH.JointPath(S, lambda ctx: ins_knots(ctx, ("ins_down",)), T=float(E("T_ALIGN", "0.9")),
                                                            efforts=hold_eff, name="ins_align"), lane=S, after=prev))
                prev = "ins_align"
            steps.append(Step("insert", FH.JointPath(S, ins_knots, T=float(E("T_INS", "1.4")), efforts=hold_eff,
                                                     name="insert"), lane=S, after=prev))
            steps.append(Step("release", FH.HandTo(S, pl.q_open, T=0.4, efforts=hold_eff, name="release"), lane=S,
                              after="insert"))
            prev, q_prev = "release", dict(q3, **pl.q_open)
        if "push" in STAGES:
            fi = {"index": 1, "middle": 2}[E("PUSHF", "middle")]

            def tip_loc(ctx, q):
                k = ctx.kin
                W = fk_wrist(ctx, q)
                t = k.fingertips(S)[fi]
                k.sync(ctx.obs["mj_qpos"])
                return W.R.T @ (t - W.p)

            # plan-time push knots from the planned release (book at YS_REL in the gap), re-solved live from them
            # palm-down fingertip push (index + middle tips on the spine), fingers pointing forward-left and down
            Wr = fk_wrist(ctx, dict(q3, **pl.q_open))
            tips = ctx.kin.fingertips(S)
            tl0 = Wr.R.T @ (0.5 * (tips[1] + tips[2]) - Wr.p)
            ctx.kin.sync(ctx.obs["mj_qpos"])
            pa, yw = math.radians(float(E("PP_A", "25"))), math.radians(float(E("PP_YAW", "20")))
            fw = np.array([-math.sin(yw) * math.cos(pa), math.cos(yw) * math.cos(pa), -math.sin(pa)])
            Rp0 = FH.align(pl.f_loc, fw, pl.u_loc, [0, 0, 1.0])
            zp = float(ctx.info["constants"]["objects"]["hutch"]["boards"][0]["z_top_world"]) + float(E("ZP", "0.05"))
            # ZP low: book-board mu 1.0 tips a push applied above ~0.08 m (half the book's depth / mu)
            q_ps, s_ps = pl.solve(ctx, Pose(np.array([gap_x(ctx), YS_REL - 0.012, zp]) - Rp0 @ tl0, Rp0), pl.q_open,
                                  seed=q3, iters=200, trunk=TK, restarts=True)
            report("push start", s_ps)
            q_pe, s_pe = pl.solve(ctx, Pose(np.array([gap_x(ctx), YS_PUSH, zp]) - Rp0 @ tl0, Rp0), pl.q_open,
                                  seed=q_ps, iters=200, trunk=TK, restarts=False)
            report("push end", s_pe)

            def best(ctx, P, seeds, tag):
                out = None
                for sd in seeds:
                    q, sol = pl.solve(ctx, P, pl.q_open, seed=sd, iters=150, trunk=TK, restarts=False)
                    if out is None or sol.pos_err_m < out[1].pos_err_m:
                        out = (q, sol)
                report(tag, out[1])
                return out[0]

            def retreat_knots(ctx):
                q0 = commanded(ctx, list(q3))
                W = fk_wrist(ctx, q0)
                bo, Rb = book_geo(ctx)
                cb = bo + Rb @ np.array([0, 0, 0.014])
                ys_obs = float(cb[1] - 0.08)
                print("[live] book after release c", np.round(cb, 4), "spine y", round(ys_obs, 4), flush=True)
                P0 = Pose(W.p + np.array([float(E("RET_X", "0.015")), -0.01, 0.0]), W.R)    # fingers off the cover first
                q0b, s0b = pl.solve(ctx, P0, pl.q_open, seed=q0, iters=150, trunk=TK, restarts=False)
                report("retreat side (live)", s0b)
                P1 = Pose(W.p + np.array([float(E("RET_X", "0.015")), float(E("RET_Y", "-0.085")), 0.0]), W.R)  # back
                q1, s1 = pl.solve(ctx, P1, pl.q_open, seed=q0b, iters=150, trunk=TK, restarts=False)
                report("retreat (live)", s1)
                tgt = np.array([float(cb[0]), ys_obs - float(E("PRE_D", "0.04")), zp + 0.01])
                q2_ = best(ctx, Pose(tgt - Rp0 @ tl0, Rp0), [q_ps, q1], "push pre (live)")
                cache["push"] = (float(cb[0]), q2_)
                return [q0b, q1, q2_]

            def push_knots(ctx):
                xb, q0 = cache["push"]
                P = Pose(np.array([xb, YS_PUSH, zp]) - Rp0 @ tl0, Rp0)
                return [best(ctx, P, [commanded(ctx, list(q0)), q_pe], "push end (live)")]

            def pushed(ctx):                                     # the spine in line (observed): stop pushing
                bo, Rb = book_geo(ctx)
                return float((bo + Rb @ np.array([0, 0, 0.014]))[1] - 0.08) >= float(E("YS_DONE", "0.150"))
            cache = {}
            steps.append(Step("retreat", FH.JointPath(S, retreat_knots, T=float(E("T_RET", "1.0")), name="retreat"),
                              lane=S, after=prev))
            steps.append(Step("push", FH.JointPath(S, push_knots, T=float(E("T_PUSH", "1.2")), until=pushed, name="push"),
                              lane=S, after="retreat"))
            prev = "push"
        if "home" in STAGES:
            steps.append(Step("home", FH.JointHome(S, T=1.8, trunk=TK), lane=S, after=prev, overlap_s=0.1))
        return Plan(*steps)


FH.dump_log_hook(Policy) if hasattr(FH, "dump_log_hook") else None
