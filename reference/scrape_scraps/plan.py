"""scrape_scraps reference plan (2026-11-29; self-contained: base chain in ss_base.py). Route: R lid open -> R pull + under-rim grip + lift (base chain) ->
LEFT hand takes the plate's left rim from below (fingers under the well, thumb on the rim top; UR geometry in the plate
frame) -> R lets go -> L holds the plate over the bin tipped ~25 deg toward it -> (R fork scrape) -> ...
Env STAGE_END (s): stop after that many seconds of plan (dev). Knobs: LAZ LTILT LBIN LRHO ..."""
import os, sys, math, json, importlib.util, numpy as np
from pathlib import Path
# (2026-12-14): the earlier plan + its env knobs + the lid via / trunk-home fix, baked as defaults
# (motion-quality fixes: stroke end 0.11 / 0.07, swpre via, TIP2 45 deg lower, fork-down point), first setdefault wins
# (2026-12-14): motion-quality fixes (earlier knobs + fork-down back-out, elbow-down carry, slower R home, lid via / goal), first setdefault wins
os.environ.setdefault('MFLAT_UP', '[0,0,0.03]')
os.environ.setdefault('SW_PRE', '[[0.02,-0.08,0.10],[0,-0.12,0.30]]')
os.environ.setdefault('TIP_DT', '0.5')
os.environ.setdefault('HSWP', '0.3')
os.environ.setdefault('TIP_A', '25')
os.environ.setdefault('TIP_L', '[0.25,0.17,0.9]')
os.environ.setdefault('TIP2_QC', '')
os.environ.setdefault('SW2_END', '0.05')
os.environ.setdefault('TFUP', '1.0')
os.environ.setdefault('TIP_QC', '{"L_shoulder_abd": 40}')
os.environ.setdefault('TIP_WC', '0.1')
os.environ.setdefault('SHUT_QC', '{"R_elbow_flex": 35}')
os.environ.setdefault('SHUT_WC', '1')
os.environ.setdefault('FHOME', '1')
os.environ.setdefault('SHUT_AFTER', 'R_fhome')
os.environ.setdefault('SHUT_WHEN', '1')
os.environ.setdefault('TMF', '0.6')
os.environ.setdefault('TLO', '1.0')
os.environ.setdefault('FD_PRE', '[0,-0.08,0.02]')
os.environ.setdefault('MAT_QC', '{"L_shoulder_abd": 35}')
os.environ.setdefault('MAT_WC', '0.03')
os.environ.setdefault('SW_END', '0.07')
os.environ.setdefault('MAT_G', '[-0.15, 0.12]')
os.environ.setdefault('TFH', '3.0')
os.environ.setdefault('SHUT_VIA', '[-0.06,-0.22,-0.04]')
os.environ.setdefault('SHUT_GOFF', '[-0.045,-0.005,0]')
os.environ.setdefault('LH_T', '5.0')
os.environ.setdefault('LH_UP', '[0,0,0.05]')   # L home lands 5 cm above the rest wrist pose (spread_jam LandUpHome), no env needed
os.environ.setdefault('LH_LAND2', '1.5')   # hover until shut_home is done, then a slow soft 1.5 s landing (L_land step)
os.environ.setdefault('SW_END', '0.11')
os.environ.setdefault('SW_PRE', '[[0,-0.16,0.03],[0,-0.12,0.32]]')
os.environ.setdefault('TIP2_A', '45')
os.environ.setdefault('HTIP2', '0.5')
os.environ.setdefault('TIP2_L', '[0.27,0.17,0.88]')
os.environ.setdefault('FD_P', '[0.44,0.12,0.758]')
os.environ.setdefault('SW2_END', '0.07')
os.environ.setdefault('FK', '1')
os.environ.setdefault('FK_GATE', '1')
os.environ.setdefault('FORK', '1')
os.environ.setdefault('FORK_AFTER', 'fk_gate')
os.environ.setdefault('FDYAW', '-15')
os.environ.setdefault('FPRS', '1')
os.environ.setdefault('FDRAGZ', '0.0024')
os.environ.setdefault('FDLEN', '0.12')
os.environ.setdefault('FDDIR', '-97')
os.environ.setdefault('FVIA', '0,-0.04,0.04')
os.environ.setdefault('FROLL', '-15')
os.environ.setdefault('FDRAGX', '-0.065')
os.environ.setdefault('SCRAPE', '1')
os.environ.setdefault('SW_PRE', '[[0,-0.16,0.03],[0,-0.22,0.32]]')
os.environ.setdefault('TIP_WSW', '1')
os.environ.setdefault('TIP_AFTER', 'tt_ref')
os.environ.setdefault('TIP_A', '35')
os.environ.setdefault('SW_AFTER', 'swpre')
os.environ.setdefault('SW_TRUNK', '1')
os.environ.setdefault('SW_YAW', '20')
os.environ.setdefault('TIP_L', '[0.25,0.13,0.9]')
os.environ.setdefault('FHOLD_DEEP', '0.008')
os.environ.setdefault('FHOLD_CURL', '[1.3,1.1]')
os.environ.setdefault('SW_PITCH', '8')
os.environ.setdefault('SW_CLR', '0.004')
os.environ.setdefault('SW_BAND', '0.035')
os.environ.setdefault('FDOWN', '1')
os.environ.setdefault('SW_VIA', '')
os.environ.setdefault('SW_MAXERR', '0.015')
os.environ.setdefault('FD_P', '[0.48,0.13,0.758]')
os.environ.setdefault('FD_YAWS', '[-60,-45,-75,-90,-30]')
os.environ.setdefault('SW2', '1')
os.environ.setdefault('SW_END', '0.16')
os.environ.setdefault('TIP2', '1')
os.environ.setdefault('UNTIP_AFTER', 'tip2')
os.environ.setdefault('TSW', '8')
os.environ.setdefault('TSW2', '4')
os.environ.setdefault('TTIP', '2.0')
os.environ.setdefault('HTIP', '0.2')
os.environ.setdefault('TSWP', '1.6')
os.environ.setdefault('HSWP', '2.5')
os.environ.setdefault('TTIP2', '1.2')
os.environ.setdefault('HTIP2', '1.0')
os.environ.setdefault('SHUT_AFTER', 'fup')
os.environ.setdefault('TUT', '1.5')
os.environ.setdefault('TCA', '3.5')
os.environ.setdefault('SHUT_JPV', '1')
os.environ.setdefault('SHUT_VIA', '[-0.06,-0.16,-0.04]')
os.environ.setdefault('SHUT_VF', '0.4')
os.environ.setdefault('SHUT_TRUNK', '1')
# the dev knobs as plan defaults; an env value still overrides (dev only)
# (2026-11-30): lid reach = one blended joint-space path with the trunk lean ramped in (SHUT_JP); plate leveled
# while lowered onto the mat, fingers opened before the forearm retreat (MDFLAT, LOPENF). An env value still overrides (dev only).
os.environ.setdefault('SHUT_JP', '1')
os.environ.setdefault('SHUT_GI', '0')
os.environ.setdefault('SHUT_JPV', '0')
os.environ.setdefault('SHUT_LEANQ', '{"Spine1_flex": 18, "Spine2_flex": 5, "Spine2_rot": 1, "Chest_flex": 3, "Chest_rot": 4.7}')
os.environ.setdefault('TSR', '3.4')
os.environ.setdefault('MDZ', '0.0')
os.environ.setdefault('MFLAT', '1')
os.environ.setdefault('TMF', '1.2')
os.environ.setdefault('LOPENF', '1')
os.environ.setdefault('TMD', '1.2')
os.environ.setdefault('LIFT2', '[0, 0.03, 0.12]')
os.environ.setdefault('LTHUMB', '[0.020, -0.015, 0.024]')
os.environ.setdefault('LHOLD', '[0.054, 10, -0.003]')
os.environ.setdefault('LA', '[0, 0, -0.02]')
os.environ.setdefault('LPRE', '[-0.07, 0, -0.025]')
os.environ.setdefault('LTHOPEN', '[0.0, -0.015, 0.065]')
os.environ.setdefault('LDMID', '{}')
os.environ.setdefault('LFQ', '{"index_mcp_flex": 0.4, "middle_mcp_flex": 0.4, "ring_mcp_flex": 0.3}')
os.environ.setdefault('LOG_LH', '21')
os.environ.setdefault('LWAIT', '3.0')
os.environ.setdefault('LC', '[0.17, 0.04, 0.965]')
os.environ.setdefault('LTILT', '-3')
os.environ.setdefault('LROLL', '60')
os.environ.setdefault('LAZ', '195')
os.environ.setdefault('LAZG', '195')
os.environ.setdefault('LBA', 'R_open')
# (2026-11-30): R_out without the chair contact, then tip-dump the scraps off the low rim into the bin
os.environ.setdefault('ROUT_K3', '[0.05, 0.0]')
os.environ.setdefault('TIP', '1')
os.environ.setdefault('TIP_A', '55')
os.environ.setdefault('TIP_B', '-25')
os.environ.setdefault('HTIP', '5')
os.environ.setdefault('TIP_L', '[0.27, 0.19, 0.91]')
os.environ.setdefault('LFG2', '18')            # firmer pinch from the tip on
os.environ.setdefault('MAT', '1')              # plate carried to the drying mat, set down far side first, released, L home
os.environ.setdefault('TCA', '4.5')
os.environ.setdefault('MROT', '0')
os.environ.setdefault('MAT_G', '[-0.17, 0.13]')
os.environ.setdefault('SHUT', '1')             # lid shut: toys_in_lidded_bin's flat-hand stroke (R) after the L hand is home,
os.environ.setdefault('SHUT_AFTER', 'L_home')  # on a slow (2.5 s) forward lean planned as absolute trunk angles, arm-only reach
os.environ.setdefault('SHUT_TRUNK', '0')
os.environ.setdefault('SHUT_SYNC', '1')
os.environ.setdefault('SHUT_LEAN', '1')
os.environ.setdefault('SHUT_LEANQ', '{"Spine1_flex": 13, "Spine2_flex": 5, "Spine2_rot": 1, "Chest_flex": 3, "Chest_rot": 4.7}')
os.environ.setdefault('TSR', '2.2')
REF = Path(__file__).resolve().parent
sys.path.insert(0, str(REF.parent)); sys.path.insert(0, str(REF))
sys.path.insert(0, str(Path(__file__).resolve().parent))
_sp = importlib.util.spec_from_file_location("ss_base_plan", REF / "ss_base.py")   # the 11.18 reference (earlier chain)
BP = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(BP)
from _lib import underrim as UR, finehand as FH
from hoigenbench.harness.policy import PlanPolicy
from hoigenbench.skills.executor import Plan, Step, Skip
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose
E = os.environ.get
J = lambda n, d: json.loads(E(n, d))
CR = BP.CR
rotv = BP.rotv


def P_plate(ctx):
    return CR.plate_pose(ctx)


def say(*a):
    print("S9KF", *a, flush=True)


# ---------------- left-hand under-rim geometry, in the plate's body frame (computed at rest, t = 0) ----------------
def yaw_about(Wr, p, deg):
    """Wrist pose Wr (G frame) turned deg about the vertical through point p (G frame)."""
    Rz_ = Rz(math.radians(deg))
    return Pose(p + Rz_ @ (Wr.p - p), Rz_ @ Wr.R)


def lgeo(ctx, roll_deg=None, cache=True, yaw_deg=None):
    bb = ctx.blackboard
    if cache and "lgeo" in bb:
        return bb["lgeo"]
    import ss_roll as RL
    old = RL.ROLL[0]
    RL.enable(float(E("LROLL", "85")) if roll_deg is None else roll_deg)
    shk = J("LSHK", '{"mcp": 0.8, "curl": 0.6}')
    sh = UR.UnderShape.of(ctx, "L", **shk)
    if not getattr(sh, "_s9kc_dmid", False):
        for k_, v_ in J("LDMID", '{"middle_mcp_flex": 0.6, "middle_curl": 0.4, "index_mcp_flex": -0.1}').items():
            sh.q_fing[f"L_{k_}"] = sh.q_fing.get(f"L_{k_}", 0.0) + v_
        sh._s9kc_dmid = True
    G = UR.GraspFrame.at(ctx, "plate", 180.0, 0.129)
    rp = UR.RelPose(ctx, sh, G)
    hold = J("LHOLD", "[0.054, 10, -0.003]")
    yw = float(E("LYAW", "0")) if yaw_deg is None else yaw_deg
    D0_ = rp.support(*hold)[0]
    D = yaw_about(D0_, D0_.R @ sh.T0 + D0_.p, yw)
    if abs(yw) > 1e-6:                                  # re-seat (bisection on height) at the yawed attitude
        f_ = lambda h: min(v[0] for v in rp.dists(Pose(D.p + np.array([0, 0, h]), D.R), sh.thumb0).values()) - hold[2]
        lo, hi = -0.03, 0.03
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f_(mid) > 0 else (lo, mid)
        D = Pose(D.p + np.array([0, 0, lo]), D.R)
    th = J("LTHUMB", "[0.008, -0.015, 0.024]")
    tt = np.array([th[0], th[1], th[2] + 0.004])
    x_c, rep_c = rp.thumb_solve(D, tt)
    x_s, rep_s = rp.thumb_solve(D, tt - np.array([0, 0, 0.004 + float(E("LTSQ", "0.020"))]), x0=x_c, win_deg=4.0)
    xo, rep_o = rp.thumb_solve(D, np.array(J("LTHOPEN", "[0.0, -0.015, 0.045]")))
    Prest = P_plate(ctx)
    toP = lambda Wr: UR.compose(UR.inverse(Prest), UR.compose(G.rest, Wr))
    sh_ = lambda v: Pose(D.p + np.asarray(v, float), D.R)
    X = {"via": toP(sh_(J("LVIA", "[-0.12, 0.0, -0.07]"))), "pre": toP(sh_(J("LPRE", "[-0.08, 0.0, -0.035]"))), "A": toP(sh_(J("LA", "[-0.035, 0.0, -0.010]"))),
         "D0": toP(sh_([0, 0, -0.004])), "D": toP(D)}
    RL.ROLL[0] = old
    out = dict(shape=sh, x_c=x_c, x_s=x_s, X=X, q_open=sh.q(xo), q_c=sh.q(x_c), rep=(rep_c, rep_s))
    say("lgeo roll", RL.ROLL, "thumb", rep_c, rep_s, rep_o)
    if cache:
        bb["lgeo"] = out
    return out


def check0(ctx):
    g = lgeo(ctx)
    k = ctx.kin
    P = P_plate(ctx)
    sh = g["shape"]
    Wl, Pl = sh._fk(g["q_c"])
    Wt = UR.compose(P, g["X"]["D"])
    rz = {}
    for f_ in ("thumb", "index", "middle", "ring"):
        v_ = 1e3 * (P.R.T @ (Wt.R @ Pl[f_] + Wt.p - P.p))
        rz[f_] = (round(float(np.hypot(v_[0], v_[1]))), round(float(v_[2])))
    say("CHECK planned (r, z) plate mm", rz, "roll", E("LROLL", "85"), "thumbrep", g.get("rep"))
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(g["q_c"]); k._fk()
    Wk = k.wrist("L")
    say("CHECK wrist frame vs IK frame:", "k.wrist", np.round(Wk.p, 3).tolist(), "thumb local", np.round(Wk.R.T @ (k.body_pose("LeftHandThumb3_pad").p - Wk.p), 3).tolist(), "shape local", np.round(Pl["thumb"], 3).tolist())
    for nm, hq in (("D", g["q_c"]),):
        W = UR.compose(P, g["X"][nm])
        s = FH.solve(ctx, "L", W, hq, lko(ctx), iters=300)
        q = FH.arm_q(s, "L", hq)
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(q); k._fk()
        Wf = k.wrist("L")
        rel = {b[8:]: np.round(1e3 * (P.R.T @ (k.body_pose(b).p - P.p)), 0).astype(int).tolist() for b in ("LeftHandThumb3_pad", "LeftHandIndex4_pad", "LeftHandIndex3")}
        say("CHECK", nm, "err", round(1e3 * s.pos_err_m, 1), "wrist fk-target mm", np.round(1e3 * (Wf.p - W.p), 1).tolist(), rel)
    k.sync(ctx.obs["mj_qpos"])


def scan0(ctx):
    """t = 0 plan-time scan: L grip roll x grip azimuth x plate pose -> IK error and joint margins (no sim needed)."""
    k = ctx.kin
    P0 = P_plate(ctx)
    ko = lko(ctx)
    for roll, yw in J("S0_RY", "[[70, 0]]"):
        g = lgeo(ctx, roll, cache=False, yaw_deg=yw)
        hq = g["q_c"]
        H = g["X"]["D"]
        for c in J("S0_C", "[[0.20, 0.02, 0.95], [0.16, 0.06, 0.97], [0.0, 0.10, 0.82]]"):
            for azg in J("S0_AZG", "[180, 210, 240]"):
                row = []
                for a in J("S0_TILT", "[0, 15, 30]"):
                    bd = azg + 180.0
                    T = Pose(np.asarray(c, float), plate_R(P0, H, azg, bd, a))
                    Wt = UR.compose(T, H)
                    s = FH.solve(ctx, "L", Wt, hq, ko, iters=200, restarts=None)
                    q = FH.arm_q(s, "L", hq)
                    lim = []
                    for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev"):
                        n_ = "L_" + j; i = k.index[n_]
                        mrg = math.degrees(min(q[n_] - k.jlo[i], k.jhi[i] - q[n_]))
                        if mrg < 15:
                            lim.append(f"{j[:3]}{j.split('_')[-1][:3]}{mrg:.0f}")
                    row.append(f"t{a}:{1e3 * s.pos_err_m:.0f}mm/{math.degrees(s.rot_err_rad):.0f}d pr{math.degrees(q['L_forearm_pron']):.0f} dv{math.degrees(q['L_wrist_dev']):.0f} fl{math.degrees(q['L_wrist_flex']):.0f}"
                               f"{'[' + ','.join(lim) + ']' if lim else ''}")
                say("S0 roll", roll, "yaw", yw, "c", c, "azg", azg, " | ".join(row))


class Once(Skill):
    """Runs fn(ctx) at its start (plan-time work), DONE at once."""
    name = "once"; claims = ()

    def __init__(self, fn):
        self.fn = fn

    def start(self, ctx):
        self.fn(ctx)

    def step(self, ctx):
        return Status.DONE


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def lgrip_world(ctx, name):
    """World wrist pose of grip knot `name`, the grip turned about the plate's axis to the plate's world-left side."""
    g = lgeo(ctx)
    P = P_plate(ctx)
    bb = ctx.blackboard
    if "lpsi" not in bb:
        a = math.radians(float(E("LAZ", "180")))
        dw = np.array([math.cos(a), math.sin(a), 0.0])
        dp = P.R.T @ dw
        bb["lpsi"] = math.atan2(dp[1], dp[0]) - math.pi
    return UR.compose(P, UR.compose(Pose(np.zeros(3), Rz(bb["lpsi"])), g["X"][name]))


def lko(ctx):
    return FH.keep_outs(ctx, "L", finger_table_m=0.001)


def l_reach_knots(ctx):
    if E("LBACK", "1") == "1":
        return l_reach_back(ctx)
    return l_reach_fwd(ctx)


def l_reach_back(ctx):
    """Plan the approach BACKWARD from the grip: D solved with restarts, then D0, A, pre, via each seeded from the
    previous (so the approach stays in the grip's IK branch); returns [via, pre, A] knots."""
    g = lgeo(ctx)
    ko = lko(ctx)
    D = lgrip_world(ctx, "D")
    sD = FH.solve(ctx, "L", D, g["q_c"], ko, iters=300, restarts=True)
    qD = FH.arm_q(sD, "L", g["q_c"])
    names = ("D0", "A", "pre", "via")
    poses = [lgrip_world(ctx, n) for n in names]
    ch = FH.chain(ctx, "L", poses, [g["q_open"]] * 4, ko, seed=qD, iters=200)
    k = ctx.kin
    jt = []
    prev = qD
    for q, s_ in ch:
        jt.append(round(max(abs(math.degrees(q[n] - prev[n])) for n in q if n in prev and n.split("_")[1] not in FH.FINGERS), 0))
        prev = q
    say("L back D err_mm", round(1e3 * sD.pos_err_m, 1), "rot", round(math.degrees(sD.rot_err_rad), 1),
        "chain errs_mm", dict(zip(names, [round(1e3 * float(s_.pos_err_m), 1) for q, s_ in ch])), "jumps_deg", jt,
        "D", np.round(D.p, 3).tolist(), "via", np.round(poses[-1].p, 3).tolist(),
        "qD", {j: round(math.degrees(qD["L_" + j])) for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")})
    qs = [q for q, s_ in ch]
    return [qs[3], qs[2], qs[1]]


def l_reach_fwd(ctx):
    g = lgeo(ctx)
    ko = lko(ctx)
    Wp = lgrip_world(ctx, "pre")
    via = Pose(np.array([Wp.p[0] - 0.03, min(Wp.p[1] - 0.12, -0.10), max(Wp.p[2] - 0.02, 0.80)]), Wp.R)
    poses = [via, Wp, lgrip_world(ctx, "A")]
    ch = FH.chain(ctx, "L", poses, [g["q_open"]] * 3, ko, iters=200)
    say("L reach errs_mm", [round(1e3 * float(s.pos_err_m), 1) for q, s in ch], "rot_deg", [round(math.degrees(float(s.rot_err_rad)), 1) for q, s in ch], "targets", [np.round(p.p, 3).tolist() for p in poses],
        "fing_dir", np.round(poses[-1].R @ g["shape"].e_f, 2).tolist(), "palm_n", np.round(poses[-1].R @ g["shape"].e_n, 2).tolist())
    return [q for q, s in ch]


def l_in_knots(ctx):
    g = lgeo(ctx)
    ch = FH.chain(ctx, "L", [lgrip_world(ctx, "D0"), lgrip_world(ctx, "D")], [g["q_open"]] * 2, lko(ctx), iters=200)
    say("L in errs_mm", [round(1e3 * float(s.pos_err_m), 1) for q, s in ch], "rot_deg", [round(math.degrees(float(s.rot_err_rad)), 1) for q, s in ch])
    return [q for q, s in ch]


def r_out_knots(ctx):
    """R wrist out of the under-rim grip: down along the plate normal, then radially out and down, in the plate frame."""
    k = ctx.kin
    P = P_plate(ctx)
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk(); Wc = k.wrist("R")
    n = P.R[:, 2]
    rad = Wc.p - P.p; rad = rad - (rad @ n) * n; rad = rad / max(1e-9, np.linalg.norm(rad))
    names_h = [nm for nm in ctx.cmd.index if nm.startswith("R_") and nm.split("_")[1] in FH.FINGERS]
    hq = FH.commanded(ctx, names_h)
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.001)
    poses = [Pose(Wc.p - 0.03 * n, Wc.R), Pose(Wc.p - 0.06 * n + 0.07 * rad, Wc.R),
             Pose(Wc.p - 0.08 * n + np.array(J("ROUT_K3", "[0.10, -0.05]"))[0] * rad + np.array([0, J("ROUT_K3", "[0.10, -0.05]")[1], 0.0]), Wc.R)]
    poses = poses[:int(E("ROUT_N", "3"))]
    ch = FH.chain(ctx, "R", poses, [hq] * len(poses), ko, iters=150)
    say("R out errs_mm", [round(1e3 * float(s.pos_err_m), 1) for q, s in ch])
    return [UR._arm_only(q) for q, s in ch]


def l_plate_knots(ctx, targets, tag):
    """[(name, centre, R)] plate poses -> L arm knots via the COMMANDED wrist's pose in the plate frame now."""
    k = ctx.kin
    P = P_plate(ctx)
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk(); Wc = k.wrist("L")
    H = UR.compose(UR.inverse(P), Wc)
    names_h = [nm for nm in ctx.cmd.index if nm.startswith("L_") and nm.split("_")[1] in FH.FINGERS]
    hq = FH.commanded(ctx, names_h)
    ko = lko(ctx)
    out, err = [], {}
    for nm, c, R in targets:
        tq = {}
        if tag.startswith("L mdown") and E("MDLEAN"):      # a small forward lean lowers the shoulder: the plate reaches the mat
            from _lib import leanreach as LR
            lq = J("MDLEAN", "{}")
            tq = {n: math.radians(float(lq.get(n, 0.0))) for n in LR.trunk_names(ctx)}
        kw_ = {}
        if tag.startswith("L tip") and E("TIP_QC"):        # pull the L arm toward an elbow-down posture (same wrist pose)
            kw_ = dict(q_cont={k_: math.radians(float(v_)) for k_, v_ in J("TIP_QC", "{}").items()}, w_cont=float(E("TIP_WC", "1.0")))
        if (tag.startswith("L carry") or tag.startswith("L mdown")) and E("MAT_QC"):   # elbow-down pull on the carry / set-down
            kw_ = dict(q_cont={k_: math.radians(float(v_)) for k_, v_ in J("MAT_QC", "{}").items()}, w_cont=float(E("MAT_WC", "0.1")))
        s = FH.solve(ctx, "L", UR.compose(Pose(np.asarray(c, float), R), H), hq, ko, iters=200, seed=(tq or None), **kw_)
        q = FH.arm_q(s, "L", hq)
        err[nm] = round(s.pos_err_m * 1e3, 1)
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(q)
        out.append({**UR._arm_only(q), **tq})
    say(tag, "errs_mm", err, "c0", np.round(P.p, 3).tolist())
    return out


def tilt_R(P, ntgt):
    n = P.R[:, 2]
    ax = np.cross(n, ntgt); s = np.linalg.norm(ax)
    if s < 1e-9:
        return P.R.copy()
    return rotv(ax, math.atan2(s, float(n @ ntgt))) @ P.R


def plate_R(P, H, az_g, b_deg, a_deg):
    """Plate attitude: level, turned so the grip (wrist in plate frame H) points to world azimuth az_g, then tipped
    a_deg down toward azimuth b_deg."""
    R0 = tilt_R(P, np.array([0.0, 0.0, 1.0]))
    v = R0 @ H.p
    az0 = math.atan2(v[1], v[0])
    R1 = Rz(math.radians(az_g) - az0) @ R0
    b = math.radians(b_deg)
    return rotv(np.array([-math.sin(b), math.cos(b), 0.0]), math.radians(a_deg)) @ R1


def low_c(L, b_deg, a_deg):
    b, a = math.radians(b_deg), math.radians(a_deg)
    d = np.array([math.cos(b), math.sin(b), 0.0])
    return np.asarray(L, float) - 0.129 * math.cos(a) * d + np.array([0.0, 0.0, 0.129 * math.sin(a)])


def l_bin_knots(ctx):
    P = P_plate(ctx)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk(); Wc = k.wrist("L")
    H = UR.compose(UR.inverse(P), Wc)
    if E("SCAN"):
        names_h = [nm for nm in ctx.cmd.index if nm.startswith("L_") and nm.split("_")[1] in FH.FINGERS]
        hq = FH.commanded(ctx, names_h)
        ko = lko(ctx) if not E("SC_KO") else FH.keep_outs(ctx, "L", finger_table_m=0.001, other_arm=False)
        s0 = FH.solve(ctx, "L", UR.compose(P, H), hq, ko, iters=200)
        say("SCAN identity err_mm", round(1e3 * s0.pos_err_m, 1), "W", np.round(Wc.p, 3).tolist())
        q0 = FH.arm_q(s0, "L", hq)
        say("Q0", {j: (round(math.degrees(q0["L_" + j])), round(math.degrees(k.jlo[k.index["L_" + j]])), round(math.degrees(k.jhi[k.index["L_" + j]])))
                   for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")})
        for L in J("SC_L", "[[0.28, 0.12, 0.93], [0.30, 0.16, 0.93], [0.28, 0.09, 0.93]]"):
            for azg in J("SC_AZG", "[180, 200, 225, 250, 270]"):
                row = []
                for bd in J("SC_B", "[0, 20, 45, 70]"):
                    a = float(E("LTILT", "30"))
                    T = Pose(low_c(L, bd, a) if len(L) == 3 else np.asarray(L[:3], float), plate_R(P, H, azg, bd, a))
                    Wt = UR.compose(T, H)
                    s = FH.solve(ctx, "L", Wt, hq, ko, iters=200, **({"trunk": True, **CR.ikw(ctx)} if E("SC_TRUNK") else {}))
                    q = FH.arm_q(s, "L", hq)
                    lim = []
                    for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev"):
                        n_ = "L_" + j; i = k.index[n_]
                        mrg = math.degrees(min(q[n_] - k.jlo[i], k.jhi[i] - q[n_]))
                        if mrg < 10:
                            lim.append(f"{j[:6]}{mrg:.0f}")
                    if E("SC_Q"):
                        say("Q", azg, bd, {j: (round(math.degrees(q["L_" + j])), round(math.degrees(k.jlo[k.index["L_" + j]])), round(math.degrees(k.jhi[k.index["L_" + j]])))
                                           for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")})
                    row.append(f"W{np.round(Wt.p, 2).tolist()} b{bd}:{1e3 * s.pos_err_m:.0f}mm/{math.degrees(s.rot_err_rad):.0f}d{'[' + ','.join(lim) + ']' if lim else ''}")
                say("SCAN L", L, "azg", azg, " ".join(row))
        return [UR._arm_only(FH.commanded(ctx, [n for n in ctx.cmd.index if n.startswith("L_")]))]
    a = float(E("LTILT", "10")); azg = float(E("LAZG", "175")); bd = float(E("LTAZ", str(azg + 180.0)))
    c = np.array(J("LC", "[0.19, 0.10, 0.96]"))
    if E("LRISE", "1") == "1":                       # rise in place above the bin rim first, then over
        P0n = P.R[:, 2]; a_now = math.degrees(math.acos(max(-1.0, min(1.0, P0n[2]))))
        u = np.array([P.p[0] + float(E("LU_DX", "0")), P.p[1], c[2] + 0.005])
        m = np.array([0.5 * (P.p[0] + c[0]), 0.5 * (P.p[1] + c[1]), c[2] + 0.01])
        Ru = plate_R(P, H, float(E("LAZ", "180")), bd, 0.5 * (a + min(a_now, 20.0)))
        return l_plate_knots(ctx, [("U", u, Ru), ("M", m, plate_R(P, H, 0.5 * (azg + float(E("LAZ", "180"))), bd, a)),
                                   ("B", c, plate_R(P, H, azg, bd, a))], "L bin")
    m = 0.5 * (P.p + c) + np.array([0, 0, 0.03])
    Rm = plate_R(P, H, 0.5 * (azg + float(E("LAZ", "180"))), bd, 0.5 * a)
    return l_plate_knots(ctx, [("M", m, Rm), ("B", c, plate_R(P, H, azg, bd, a))], "L bin")


def LST():
    v = E("LASTIFF", "1.3")
    return {"L_arm": float(v)} if v else None


def l_hold_knots(ctx):
    return [UR._arm_only(FH.commanded(ctx, [n for n in ctx.cmd.index if n.startswith("L_")]))]


class PLog(Skill):
    """Every 0.25 s: plate pose / tilt, digit forces of both hands on the plate, scraps on the plate / in the bin."""
    name = "s9kc_log"; claims = (); timeout_s = 400.0

    def start(self, ctx):
        self.tn = ctx.t; self.t_expected_end = ctx.t + 300

    def step(self, ctx):
        if ctx.t >= self.tn:
            self.tn += float(E("LOG_DT", "0.25"))
            P = P_plate(ctx)
            n = P.R[:, 2]
            tilt = math.degrees(math.acos(max(-1, min(1, n[2]))))
            az = math.degrees(math.atan2(n[1], n[0]))
            F = {}
            for s in ("L", "R"):
                F[s] = [round(FH.link_force(ctx, s, "plate", finger=f), 1) for f in ("thumb", "index", "middle", "ring", "little")] + \
                       [round(FH.link_force(ctx, s, "plate", palm=True), 1)]
            low = P.p + 0.129 * np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0]) * math.cos(math.radians(tilt)) \
                - np.array([0, 0, 0.129 * math.sin(math.radians(tilt))])
            if E("LOG_LH") and ctx.t > float(E("LOG_LH")):
                k = ctx.kin
                k.sync(ctx.obs["mj_qpos"]); k._fk()
                rel = {}
                for b in ("LeftHandThumb3_pad", "LeftHandIndex4_pad", "LeftHandIndex3", "LeftHandIndex2", "LeftHandMiddle4_pad"):
                    rel[b[8:]] = np.round(1e3 * (P.R.T @ (k.body_pose(b).p - P.p)), 0).astype(int).tolist()
                k.set_commanded(ctx.cmd.targets); k._fk()
                relc = {b[8:]: np.round(1e3 * (P.R.T @ (k.body_pose(b).p - P.p)), 0).astype(int).tolist() for b in ("LeftHandThumb3_pad", "LeftHandIndex3")}
                cts = sorted({(c["a"] if c["b"] == "plate" else c["b"])[8:] for c in ctx.obs["contacts"] if "plate" in (c["a"], c["b"]) and "Left" in c["a"] + c["b"]})
                say(f"t {ctx.t:.2f} LH meas(plate frame mm) {rel} cmd {relc} contacts {cts}")
            say(f"t {ctx.t:.2f} plate c {np.round(P.p, 3).tolist()} tilt {tilt:.1f} az {az:.0f} low {np.round(low, 3).tolist()} F {F}")
        return Status.RUNNING


BIN_C = np.array([0.34, 0.16])


def scrape_knots(ctx, key):
    """Lateral fork sweeps across the held plate toward the bin. From the MEASURED plate, scraps and in-hand fork:
    push direction d = plate centre -> bin centre (in the plate plane), the fork's tines along lhat (perpendicular), pitched
    SW_PITCH deg tip-down, its tip SW_CLR m above the plate top; bands chosen so every scrap's lateral offset is covered."""
    from _lib import thintool as TT, inhand as IH
    b = ctx.blackboard[key]
    X = IH.measure(ctx, "R", "fork")
    P = P_plate(ctx)
    n = P.R[:, 2]
    top = P.p + 0.024 * n
    dh = np.array([BIN_C[0] - P.p[0], BIN_C[1] - P.p[1], 0.0]) + np.array(J("SW_DOFF", "[0, 0, 0]"))
    d = dh - (dh @ n) * n; d /= np.linalg.norm(d)
    lh = np.cross(n, d)                                   # left of the push direction (back-left for a push to the back-right)
    pcs = list(ctx.info["constants"]["objects"]["scraps"]["pieces"])
    sl = []
    for nm in pcs:
        o = np.asarray(ctx.scene.obj(nm).pos, float) - top
        if abs(o @ n) < 0.03 and np.hypot(o @ d, o @ lh) < 0.13:
            sl.append((float(o @ d), float(o @ lh)))
    scan = J("SW_SCAN", "null")
    if scan and "sw_scan" not in ctx.blackboard:
        ctx.blackboard["sw_scan"] = 1
        res = []
        for yw, pt in scan:
            os.environ["SW_YAW"], os.environ["SW_PITCH"] = str(yw), str(pt)
            qs = scrape_knots(ctx, key)
            res.append((float(np.mean(b["sweep_err"][len(J("SW_VIA", "[]") or []):])), yw, pt))
        res.sort()
        say("SWEEP scan", [(round(1e3 * e_, 1), y_, p_) for e_, y_, p_ in res])
        os.environ["SW_YAW"], os.environ["SW_PITCH"] = str(res[0][1]), str(res[0][2])
    pitch = math.radians(float(E("SW_PITCH", "10")))
    clr = float(E("SW_CLR", "0.003"))
    tipl = np.array([0.099, 0.0, 0.0])
    xf = math.cos(pitch) * lh - math.sin(pitch) * n
    zf = math.sin(pitch) * lh + math.cos(pitch) * n
    Rf = np.column_stack([xf, np.cross(zf, xf), zf])
    ay = math.radians(float(E("SW_YAW", "0")))          # fork turned about the plate normal (relaxes the forearm)
    Kx = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    Rf = (np.eye(3) + math.sin(ay) * Kx + (1 - math.cos(ay)) * Kx @ Kx) @ Rf
    width = float(E("SW_BAND", "0.045"))
    ls = sorted(v[1] for v in sl)
    if not ls:                                            # nothing left on the plate (second pass)
        say("SWEEP nothing left")
        return [FH.commanded(ctx, [n_ for n_ in ctx.cmd.index if n_.startswith("R_")])]
    bands = []
    while ls:
        lo = ls[0]
        bands.append(lo + width + 0.005)                 # tip lateral position: the band covers [tip - width - 5 mm, tip]
        ls = [v for v in ls if v > lo + width]
    bands = J("SW_BANDS", "null") or bands
    s0 = min([v[0] for v in sl] + [0.0]) - float(E("SW_BACK", "0.035"))
    s1 = float(E("SW_END", "0.165"))
    if E("SW2_END") and "sweep_q" in b:                 # the second pass ends shorter (less arm reach)
        s1 = float(E("SW2_END"))
    W = lambda s, l, up: IH.wrist_for(X, top + s * d + l * lh + (clr + up) * n - Rf @ tipl, Rf)
    poses = []
    for lt in bands:
        poses += [W(s0, lt, 0.05), W(s0, lt, 0.0)] + [W(s0 + f * (s1 - s0), lt, 0.0) for f in (0.33, 0.67, 1.0)] + [W(s1, lt, 0.05)]
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0)
    if E("SW_VIA"):                                   # out from under the plate first (toward the person, up), then over it
        Wc = TT.cur_wrist(ctx, "R")
        vias = [Pose(Wc.p + np.array(v_), Wc.R) for v_ in J("SW_VIA", "[[0, -0.12, 0.05], [0, -0.14, 0.25]]")]
        poses = vias + poses
    trk = E("SW_TRUNK", "0") == "1"
    ch = FH.chain(ctx, "R", poses, [b["q_hold"]] * len(poses), ko, seed=b.get("lift_q"), iters=150, **({"trunk": True} if trk else {}))
    if E("SW_MAXERR") and not E("SW_VIA") and not ctx.blackboard.get("sw_scanning"):   # drop strokes the arm cannot reach
        nv = 6; ok = []
        for i_, lt in enumerate(bands):
            e_ = [float(x[1].pos_err_m) for x in ch[i_ * nv:(i_ + 1) * nv]]
            say("SWEEP band", round(1e3 * lt), "max_err_mm", round(1e3 * max(e_), 1))
            if max(e_) <= float(E("SW_MAXERR")): ok.append(i_)
        if len(ok) < len(bands) and ok:
            poses = [pp for i_ in ok for pp in poses[i_ * nv:(i_ + 1) * nv]]
            bands = [bands[i_] for i_ in ok]
            ch = FH.chain(ctx, "R", poses, [b["q_hold"]] * len(poses), ko, seed=b.get("lift_q"), iters=150, **({"trunk": True} if trk else {}))
    say("SWEEP scraps (s,l) mm", [(round(1e3 * a), round(1e3 * c)) for a, c in sl], "bands", [round(1e3 * v) for v in bands],
        "yaw", E("SW_YAW", "0"), "pitch", E("SW_PITCH", "10"), "s0 s1", round(1e3 * s0), round(1e3 * s1), "d", np.round(d, 2).tolist(), "errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch])
    b["sweep_q"] = [x[0] for x in ch]; b["sweep_err"] = [float(x[1].pos_err_m) for x in ch]
    return [x[0] for x in ch]


def scrape_steps(key, after):
    EFF = {f"R_{dg}": 1.0 for dg in ("thumb", "index", "middle", "ring", "little")}
    out = [Step("sweep1", FH.JointPath("R", lambda c: scrape_knots(c, key), T=float(E("TSW", "8.0")), efforts=EFF, hold_s=0.2,
                                       name="sweep1"), lane="R", after=E("SW_AFTER", after))]
    if E("SW2"):                                          # a second pass over what is still on the plate (re-measured)
        out += [Step("sweep2", FH.JointPath("R", lambda c: scrape_knots(c, key), T=float(E("TSW2", "6.0")), efforts=EFF, hold_s=0.2,
                                            name="sweep2"), lane="R", after="sweep1")]
    out += [Step("sweep", FH.JointPath("R", lambda c: [FH.commanded(c, [n_ for n_ in c.cmd.index if n_.startswith("R_")])], T=0.1,
                                       efforts=EFF, name="sweep"), lane="R", after=out[-1].name)]
    return out


FSL = {}


def fslide_knots(ctx, info):
    """Move the fork away from the bin's left wall before the thintool drag. Right hand vertical ('karate'):
    ulnar edge (little finger + hypothenar) on the table on the fork's bin side, fingers along the fork, palm toward
    it; a lateral push of FSD m (perpendicular to the fork, away from the bin) moves the whole fork without turning it
    (contact spread along the handle and tines). Knots from the release: down along the plate normal, above the slot,
    in the slot, pushed, lifted. Bin box as a keep-out."""
    if "kn" in FSL:
        return FSL["kn"]
    from _lib import thintool as TT0
    S = "R"; UPv = np.array([0, 0, 1.0])
    zt = float(info["constants"]["table"]["z_top"])
    names_h = [nm for nm in ctx.cmd.index if nm.startswith("R_") and nm.split("_")[1] in FH.FINGERS]
    q = {nm: 0.0 for nm in names_h}
    for f in ("index", "middle", "ring", "little"):
        q[f"R_{f}_mcp_flex"] = float(E("FSFLEX", "0.10")); q[f"R_{f}_curl"] = float(E("FSCURL", "0.15"))
    q.update({"R_thumb_cmc_flex": 0.35, "R_thumb_cmc_abd": 0.1, "R_thumb_mcp_flex": 0.3, "R_thumb_ip_flex": 0.2})
    q = {k_: v for k_, v in q.items() if k_ in names_h}
    hg = FH.HandGeo(ctx, S, q)
    p, R = TT0._pose(ctx, "fork")
    u = R @ np.array([1.0, 0, 0]); u[2] = 0; u = u / np.linalg.norm(u)
    nn = np.array([u[1], -u[0], 0.0])
    if nn[0] < 0: nn = -nn                                   # toward the bin (+x)
    Rw = FH.frame(hg.knuckle, u, hg.little_knuckle - hg.knuckle, -UPv)
    at = float(E("FSAT", "0.03"))                           # little pad along the fork (tool x)
    pad = p + at * u + float(E("FSGAP", "0.019")) * nn
    pad[2] = zt + float(E("FSZ", "0.007"))
    P = lambda t: Pose(t - Rw @ hg.pad["little"], Rw)
    D = float(E("FSD", "0.085"))
    bin_c = np.array([0.34, 0.06, zt + 0.085])
    ko = FH.keep_outs(ctx, S, boxes=[(bin_c, np.array([0.10, 0.10, 0.085]), ("hand", "fingers", "forearm"), 0.006, "bin")],
                      finger_table_m=0.0)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk(); Wc = k.wrist("R")
    Pp = P_plate(ctx); npl = Pp.R[:, 2]
    hq0 = FH.commanded(ctx, names_h)
    ch0 = FH.chain(ctx, S, [Pose(Wc.p - 0.03 * npl, Wc.R)], [hq0], ko, iters=150)
    poses = [P(pad + float(E("FSUP", "0.05")) * UPv + 0.02 * nn), P(pad + 0.012 * UPv), P(pad), P(pad - D * nn),
             P(pad - D * nn + 0.07 * UPv)]
    ch = FH.chain(ctx, S, poses, [q] * len(poses), ko, seed=ch0[0][0], iters=200)
    say("FSLIDE fork", np.round(p, 3).tolist(), "u", np.round(u, 2).tolist(), "errs_mm",
        [round(1e3 * float(x[1].pos_err_m), 1) for x in ch0 + ch])
    FSL["kn"] = [UR._arm_only(ch0[0][0])] + [x[0] for x in ch]
    return FSL["kn"]


def hsweep_knots(ctx):
    """Right-hand sweep of the scraps off the held plate toward the bin (no fork). Hand vertical, little-finger edge
    down CLR above the plate top, fingers along lh (in-plane, perpendicular to the push d = plate centre -> bin centre),
    dorsum leading; strokes planned in the plate frame from the MEASURED plate and scraps at the step start."""
    S = "R"
    P = P_plate(ctx)
    n = P.R[:, 2]
    top = P.p + 0.024 * n
    dh = np.array([BIN_C[0] - P.p[0], BIN_C[1] - P.p[1], 0.0]) + np.array(J("HS_DOFF", "[0, 0, 0]"))
    d = dh - (dh @ n) * n; d /= np.linalg.norm(d)
    lh = np.cross(n, d)
    pcs = list(ctx.info["constants"]["objects"]["scraps"]["pieces"])
    sl = []
    for nm in pcs:
        o = np.asarray(ctx.scene.obj(nm).pos, float) - top
        if abs(o @ n) < 0.03 and np.hypot(o @ d, o @ lh) < 0.13:
            sl.append((float(o @ d), float(o @ lh)))
    names_h = [nm for nm in ctx.cmd.index if nm.startswith("R_") and nm.split("_")[1] in FH.FINGERS]
    q = {nm: 0.0 for nm in names_h}
    for f in ("index", "middle", "ring", "little"):
        q[f"R_{f}_mcp_flex"] = float(E("HS_FLEX", "0.10")); q[f"R_{f}_curl"] = float(E("HS_CURL", "0.15"))
    q.update({"R_thumb_cmc_flex": 0.35, "R_thumb_cmc_abd": 0.1, "R_thumb_mcp_flex": 0.3, "R_thumb_ip_flex": 0.2})
    q = {k_: v for k_, v in q.items() if k_ in names_h}
    hg = FH.HandGeo(ctx, S, q)
    if E("HS_SCAN") and not ctx.blackboard.get("hs_scanning"):
        ctx.blackboard["hs_scanning"] = True
        saved = {k_: os.environ.get(k_) for k_ in ("HS_ROLL", "HS_YAW", "HS_LPAD")}
        for yw in J("SC_HYAW", "[0, -20, -40, -60]"):
            for rl in J("SC_HROLL", "[0, 30, 60]"):
                for lp_ in J("SC_HLP", "[0.075, 0.05]"):
                    os.environ.update({"HS_ROLL": str(rl), "HS_YAW": str(yw), "HS_LPAD": str(lp_)})
                    say("SCAN yaw", yw, "roll", rl, "lp", lp_)
                    hsweep_knots(ctx)
        for k_, v in saved.items():
            if v is None: os.environ.pop(k_, None)
            else: os.environ[k_] = v
        return [UR._arm_only(FH.commanded(ctx, [nm for nm in ctx.cmd.index if nm.startswith("R_")]))]
    roll = math.radians(float(E("HS_ROLL", "0")))       # + turns the palm toward the plate (little edge stays down)
    dn = -math.cos(roll) * n + math.sin(roll) * d
    Rw = FH.frame(hg.knuckle, lh, hg.little_knuckle - hg.knuckle, dn)
    yaw = math.radians(float(E("HS_YAW", "0")))        # fingers turned about the plate normal (+ = tips toward the bin)
    Rw = FH.rot_about(n, -yaw) @ Rw
    pts = [hg.pad["little"], hg.little_knuckle, hg.tip["little"], 0.5 * (hg.pad["little"] + hg.little_knuckle), hg.knuckle] + \
          [hg.pad[f] for f in ("index", "middle", "ring")] + [hg.tip[f] for f in ("index", "middle", "ring", "thumb")] + [hg.pad["thumb"]]
    low = max(float((Rw @ p) @ (-n)) - float((Rw @ hg.pad["little"]) @ (-n)) for p in pts)   # lowest point below the pad
    clr = float(E("HS_CLR", "0.004"))
    lp = float(E("HS_LPAD", "0.075"))
    s0 = min([v[0] for v in sl] + [0.0]) - float(E("HS_BACK", "0.035"))
    s1 = float(E("HS_END", "0.15"))
    W = lambda s, l, up: Pose(top + s * d + l * lh + (clr + low + up) * n - Rw @ hg.pad["little"], Rw)
    poses = [W(s0, -0.10, float(E("HS_A0", "0.07"))), W(s0, lp, float(E("HS_A1", "0.035"))), W(s0, lp, 0.0)] + [W(s0 + f * (s1 - s0), lp, 0.0) for f in (0.33, 0.67, 1.0)] + \
            [W(s1, lp, 0.05), W(s1 - 0.03, lp - 0.12, 0.08)]
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk(); Wc = k.wrist("R")
    t1 = J("HS_T1", "[0, -0.01, 0.17]")
    if t1:
        poses = [Pose(Wc.p + np.asarray(t1, float), Rw)] + poses
    ko = FH.keep_outs(ctx, S, finger_table_m=0.0)
    ch = FH.chain(ctx, S, poses, [q] * len(poses), ko, iters=150)
    say("HSWEEP scraps (s,l) mm", [(round(1e3 * a), round(1e3 * c)) for a, c in sl], "s0 s1", round(1e3 * s0), round(1e3 * s1),
        "d", np.round(d, 2).tolist(), "n", np.round(n, 2).tolist(), "low_mm", round(1e3 * low, 1), "W0", np.round(poses[2].p, 3).tolist(),
        "errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], "rot_deg", [round(math.degrees(float(x[1].rot_err_rad))) for x in ch])
    return [x[0] for x in ch]


_GH = {}


def _keep_gh(gh):
    _GH["L"] = gh
    return gh


def tip_knots(ctx):
    """Tip the held plate further so the scraps slide off its low rim into the bin. Target: plate normal tipped TIP_A deg
    downhill toward azimuth TIP_B (default: plate centre -> bin centre), low rim point at TIP_L (over the bin opening, above
    the rim); a mid knot at half tilt. Plate poses -> L arm knots through the commanded wrist-in-plate frame."""
    P = P_plate(ctx)
    if E("LFG2") and "L" in _GH:                       # a firmer pinch from the tip on (the hand-over keeps LFG)
        _GH["L"].F_goal = float(E("LFG2"))
        say("LFG2", _GH["L"].F_goal)
    if E("TIP_SCAN") and not ctx.blackboard.get("tip_scanning"):
        ctx.blackboard["tip_scanning"] = True
        sv = {k_: os.environ.get(k_) for k_ in ("TIP_A", "TIP_B", "TIP_L")}
        for a_ in J("SC_TA", "[25, 32, 40]"):
            for b_ in J("SC_TB", "[0, 20, 45, 70]"):
                for L_ in J("SC_TL", "[[0.27, 0.14, 0.915], [0.27, 0.14, 0.95], [0.26, 0.17, 0.915]]"):
                    os.environ.update({"TIP_A": str(a_), "TIP_B": str(b_), "TIP_L": json.dumps(L_)})
                    say("TSCAN a", a_, "b", b_, "L", L_)
                    tip_knots(ctx)
        for k_, v in sv.items():
            if v is None: os.environ.pop(k_, None)
            else: os.environ[k_] = v
        return [UR._arm_only(FH.commanded(ctx, [n for n in ctx.cmd.index if n.startswith("L_")]))]
    a = math.radians(float(E("TIP_A", "40")))
    if E("TIP_B"):
        b = math.radians(float(E("TIP_B")))
    else:
        b = math.atan2(BIN_C[1] - P.p[1], BIN_C[0] - P.p[0])
    d = np.array([math.cos(b), math.sin(b), 0.0]); z = np.array([0.0, 0.0, 1.0])
    L = np.array(J("TIP_L", "[0.285, 0.12, 0.92]"), float)
    c = L - 0.129 * math.cos(a) * d + 0.129 * math.sin(a) * z
    nt = math.cos(a) * z + math.sin(a) * d
    am = 0.5 * (a + math.acos(max(-1.0, min(1.0, float(P.R[2, 2])))))
    nm = math.cos(am) * z + math.sin(am) * d; nm /= np.linalg.norm(nm)
    cm = 0.5 * (P.p + c) + np.array([0.0, 0.0, float(E("TIP_MZ", "0.01"))])
    tg = [("M", cm, tilt_R(P, nm)), ("T", c, tilt_R(P, nt))]
    if E("TIP_C2"):                                    # optional extra knot: more tilt at the end
        a2 = math.radians(float(E("TIP_A2", "50"))); L2 = np.array(J("TIP_C2", "[0.285, 0.12, 0.92]"), float)
        tg.append(("T2", L2 - 0.129 * math.cos(a2) * d + 0.129 * math.sin(a2) * z, tilt_R(P, math.cos(a2) * z + math.sin(a2) * d)))
    if "q_pretip" in ctx.blackboard and E("TIP2"):      # the second (dump) tip keeps the first tip's pre-tip pose
        pass
    else:
        ctx.blackboard["q_pretip"] = UR._arm_only(FH.commanded(ctx, [n for n in ctx.cmd.index if n.startswith("L_")]))
    say("TIP b_deg", round(math.degrees(b)), "c", np.round(c, 3).tolist(), "P", np.round(P.p, 3).tolist())
    return l_plate_knots(ctx, tg, "L tip")


MAT_C = np.array([-0.26, 0.14, 0.74])


def _hand_dir(ctx, P):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk(); Wc = k.wrist("L")
    h = Wc.p - P.p; h[2] = 0.0
    return h / max(1e-9, np.linalg.norm(h))


def mat_knots(ctx, down=False):
    """Carry the held plate from over the bin to the drying mat: level it in place, carry level at MZ, then far side
    (away from the hand) THG deg down onto the mat. down=True: only the touch knot (MPRESS below the touch)."""
    P = P_plate(ctx)
    h = _hand_dir(ctx, P)
    z = np.array([0.0, 0.0, 1.0])
    th = math.radians(float(E("THG", "12")))
    nf = math.cos(th) * z - math.sin(th) * h            # far side (-h) down
    nf /= np.linalg.norm(nf)
    if E("MROT", "1") == "0":                           # keep the measured attitude (translate only): no regrip-risking turn
        if not down:
            ctx.blackboard["R_carry"] = P.R.copy()
        Rk = ctx.blackboard.get("R_carry", P.R)
        th = math.acos(max(-1.0, min(1.0, float(Rk[2, 2]))))
        nf = Rk[:, 2]
    hc = max(0.06 * math.sin(th), 0.105 * math.sin(th) - 0.006 * math.cos(th), 0.129 * math.sin(th) - 0.018 * math.cos(th))
    g = np.array(J("MAT_G", "[-0.24, 0.15]"), float)
    cs = np.array([g[0], g[1], MAT_C[2] + hc - float(E("MPRESS", "0.004"))])
    if down and E("MDFLAT", "0") == "1":                # level the plate while lowering it: it rests flat on the mat
        cf = np.array([g[0], g[1], MAT_C[2] + float(E("MDZ", "0.0"))])
        return l_plate_knots(ctx, [("D", cf, tilt_R(P, z))], "L mdown flat")
    if down:
        return l_plate_knots(ctx, [("D", cs, tilt_R(P, nf))], "L mdown")
    mz = float(E("MZ", "0.86"))
    k1 = P.p + np.array(J("MK1", "[-0.03, -0.02, 0.0]"), float)
    k2 = np.array([0.5 * (P.p[0] + g[0]), 0.5 * (P.p[1] + g[1]), mz])
    n2 = math.cos(0.5 * th) * z - math.sin(0.5 * th) * h; n2 /= np.linalg.norm(n2)
    tg = ([("U0", P.p + np.array([0.0, 0.0, float(E("MU0", "0.035"))]), P.R)] if E("MU0") else []) + [("U", k1, tilt_R(P, z)), ("M", k2, tilt_R(P, n2)), ("A", cs + np.array([0, 0, float(E("MA", "0.03"))]), tilt_R(P, nf))]
    return l_plate_knots(ctx, tg, "L carry")


def mflat_knots(ctx):
    """Far side on the mat; straighten the long fingers under the plate while the wrist lowers the near side, so
    the plate comes to rest flat on the mat before the hand opens and slides out."""
    P = P_plate(ctx)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk(); Wc = k.wrist("L")
    H = UR.compose(UR.inverse(P), Wc)
    names_h = [nm for nm in ctx.cmd.index if nm.startswith("L_") and nm.split("_")[1] in FH.FINGERS]
    hq = FH.commanded(ctx, names_h)
    v = float(E("LOF_V", "0.05"))
    for f in ("index", "middle", "ring", "little"):
        for j in ("mcp_flex", "curl"):
            if f"L_{f}_{j}" in hq:
                hq[f"L_{f}_{j}"] = v
    if E("MFLAT_UP"):                                  # the plate is already flat: the opened hand just rises (no dash along the table)
        s = FH.solve(ctx, "L", Pose(Wc.p + np.array(J("MFLAT_UP", "[0, 0, 0.03]")), Wc.R), hq, lko(ctx), iters=200)
        say("L mflat_up errs_mm", round(1e3 * float(s.pos_err_m), 1))
        return [{**UR._arm_only(FH.arm_q(s, "L", hq)), **hq}]
    g = np.array(J("MAT_G", "[-0.24, 0.15]"), float)
    c = np.array([g[0], g[1], MAT_C[2] + float(E("MDZ", "0.0"))])
    s = FH.solve(ctx, "L", UR.compose(Pose(c, tilt_R(P, np.array([0.0, 0.0, 1.0]))), H), hq, lko(ctx), iters=200)
    q = FH.arm_q(s, "L", hq)
    say("L mflat errs_mm", round(1e3 * float(s.pos_err_m), 1), "c0", np.round(P.p, 3).tolist())
    return [{**UR._arm_only(q), **hq}]


def lout_knots(ctx):
    """Release: the commanded L wrist goes down + outward (toward the hand side), sliding the fingers out from under
    the plate as its near side comes down, then up and out."""
    P = P_plate(ctx)
    h = _hand_dir(ctx, P)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk(); Wc = k.wrist("L")
    names_h = [nm for nm in ctx.cmd.index if nm.startswith("L_") and nm.split("_")[1] in FH.FINGERS]
    hq = FH.commanded(ctx, names_h)
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0)
    z = np.array([0.0, 0.0, 1.0])
    o = J("LOUT", "[[0, 0], [0.02, -0.015], [0.07, -0.015], [0.10, 0.05]]")
    poses = [Pose(Wc.p + a_ * h + b_ * z, Wc.R) for a_, b_ in o]
    kwo = (dict(q_cont={k_: math.radians(float(v_)) for k_, v_ in J("LOUT_QC", "{}").items()}, w_cont=float(E("LOUT_WC", "0.1")))
           if E("LOUT_QC") else {})                    # elbow-down pull on the release slide-out
    ch = FH.chain(ctx, "L", poses, [hq] * len(poses), ko, iters=150, **kwo)
    say("L out errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch])
    out = [UR._arm_only(x[0]) for x in ch]
    if E("LOPENF", "0") == "1":                        # straighten the long fingers first (they stay under the well)
        fo = {f"L_{f}_{j}": float(E("LOF_V", "0.05")) for f in ("index", "middle", "ring", "little") for j in ("mcp_flex", "curl")}
        fo = {k_: v for k_, v in fo.items() if k_ in ctx.cmd.index}
        out = [{**q, **fo} for q in out]
    return out


class Policy(PlanPolicy):
    def build(self, info, ctx):
        base = BP.Policy.build(self, info, ctx)
        steps = [s for s in base.steps if s.name not in ("R_tip", "log")]
        held_l = lambda c: bool(c.blackboard.get("lh_held"))
        rel_r = lambda c: bool(c.blackboard.get("ur_released"))
        gl = lambda c: lgeo(c)
        new = [Step("plog", PLog(), lane="log"),
               Step("lgeo", Once(scan0 if E("SCAN0") else check0 if E("CHECK0") else lgeo), lane="Lplan"),
               ]
        from _lib import jointtakeoff as JT
        new += [Step("L_off", JT.JointTakeoff("L", T=0.6, abd=0.3, nom={"shoulder_rot": 0.1, "elbow_flex": 0.35}), lane="L",
                       after=E("L_AFTER", "R_lift"))]
        new += [Step("L_reach", FH.JointPath("L", l_reach_knots, T=float(E("TLR", "2.2")), hold_s=0.0, stiff=LST()), lane="L", after="L_off"),
                Step("L_in", FH.JointPath("L", l_in_knots, T=float(E("TLI", "0.8")), hold_s=0.05, stiff=LST()), lane="L", after="L_reach"),
                Step("L_thumb", _keep_gh(BP.PS.GripHold("L", "plate", gl, "lh", F_goal=float(E("LFG", "10")), stiff=float(E("LHSTIFF", "1.5")),
                                               timeout_s=200.0, k=float(E("LK", "3.0")), s_max=float(E("LSMAX", "3.0")),
                                               dq={f"L_{k_}": v for k_, v in J("LFQ", '{"index_mcp_flex": 0.4, "middle_mcp_flex": 0.4, "index_curl": 0.3, "middle_curl": 0.3, "ring_mcp_flex": 0.3}').items()})),
                     lane="L_hand", after="L_in"),
                Step("R_open", UR._SetKey("ur_open"), lane="Rk", after="L_in", when=held_l),
                Step("R_out", FH.JointPath("R", r_out_knots, T=float(E("TRO", "1.2")), hold_s=0.0), lane="R", after="R_open", when=rel_r),
                Step("L_wait", FH.JointPath("L", l_hold_knots, T=float(E("LWAIT", "1.5")), hold_s=0.0, claims=("L_arm",),
                                            stiff=LST()), lane="L", after="R_out"),
                Step("L_bin", FH.JointPath("L", l_bin_knots, T=float(E("TLB", "3.0")), hold_s=float(E("HLB", "3.0")),
                                           claims=("L_arm",), stiff=LST()), lane="L", after=E("LBA", "L_wait"), when=(rel_r if E("LBA", "L_wait") != "L_wait" else None))]
        if E("FSLIDE", "0") == "1":                  # push the fork off the bin wall first (replaces R_out)
            new = [x for x in new if x.name != "R_out"]
            new += [Step("R_out", FH.JointPath("R", lambda c: fslide_knots(c, info), T=float(E("TFS", "4.5")), hold_s=0.1,
                                                efforts={f"R_{d}": 0.6 for d in FH.FINGERS}), lane="R", after="R_open", when=rel_r)]
        if E("FORK", "0") == "1":                    # thintool fork pick after the R hand leaves the plate
            import ttl as TT
            fs, key = TT.pick_steps(info, "R", dict(TT.FORK, drag=(float(E("FDRAGX", "0.060")), 0.0, float(E("FDRAGZ", "-0.004")))), prefix="tt", after=E("FORK_AFTER", "R_out"), takeoff=False, ovh=float(E("FOVH", "0.050")), drag_len=float(E("FDLEN", "0.22")))
            new += fs + [Step("tt_mon", TT.Monitor("R", TT.FORK, key, every=0.5), lane="ttmon")]
            if E("SCRAPE", "0") == "1":
                if E("SW_PRE"):                         # out from under the plate (vias) before the tip, sweep after
                    def swpre_knots(c, key=key):
                        from _lib import thintool as TT0
                        Wc = TT0.cur_wrist(c, "R"); b_ = c.blackboard[key]; c.blackboard["swpre_t0"] = c.t
                        if E("FHOLD_DEEP"):                 # lighter over-closure after the lift (squeeze creep test)
                            from _lib import keypinch as KP0
                            import ttl as TTq
                            b_["q_hold"] = KP0.KeyShape.of(c, "R").q(float(TTq.FORK["w"]) - float(E("FHOLD_DEEP")))
                            if E("FHOLD_CURL"):              # the free fingers curled toward the palm (clear of the plate)
                                mc, cu = J("FHOLD_CURL", "[1.2, 1.0]")
                                for f_ in E("FHOLD_FING", "middle,ring,little").split(","):
                                    for j_, v_ in ((f"R_{f_}_mcp_flex", mc), (f"R_{f_}_curl", cu)):
                                        if j_ in b_["q_hold"]: b_["q_hold"][j_] = v_
                            say("FHOLD_DEEP", E("FHOLD_DEEP"), {k_: round(v_, 2) for k_, v_ in b_["q_hold"].items() if "middle" in k_ or "ring" in k_})
                        ps = [Pose(Wc.p + np.array(v_), Wc.R) for v_ in J("SW_PRE", "[]")]
                        ch = FH.chain(c, "R", ps, [b_["q_hold"]] * len(ps), FH.keep_outs(c, "R", finger_table_m=0.0), seed=b_.get("lift_q"), iters=150)
                        say("SWPRE errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch])
                        return [x[0] for x in ch]
                    EFF_ = {f"R_{dg}": 1.0 for dg in ("thumb", "index", "middle", "ring", "little")}
                    new += [Step("swpre", FH.JointPath("R", swpre_knots, T=float(E("TSWP", "2.0")), efforts=EFF_, hold_s=float(E("HSWP", "0.1")),
                                                       name="swpre"), lane="R", after=fs[-1].name)]
                new += scrape_steps(key, after=fs[-1].name)
                if E("FDOWN"):                          # the fork laid down level on the counter, then the hand opens and lifts
                    def fdown_knots(c, key=key):
                        from _lib import inhand as IH0, thintool as TT0
                        b_ = c.blackboard[key]
                        X = IH0.measure(c, "R", "fork")
                        p_, R_ = TT0._pose(c, "fork")
                        x_ = R_[:, 0]; xh = np.array([x_[0], x_[1], 0.0]); xh /= np.linalg.norm(xh)
                        ax = np.cross(x_, xh); sn = np.linalg.norm(ax); cs = float(x_ @ xh)
                        if sn > 1e-6:
                            ax /= sn; Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                            Rc = np.eye(3) + sn * Kx + (1 - cs) * Kx @ Kx
                        else:
                            Rc = np.eye(3)
                        tg = np.array(J("FD_P", "[0.17, 0.06, 0.758]"), float)
                        best = None
                        for yw in J("FD_YAWS", "[0, 30, -30, 60, -60, 90]"):
                            a_ = math.radians(yw); Rz = np.array([[math.cos(a_), -math.sin(a_), 0], [math.sin(a_), math.cos(a_), 0], [0, 0, 1.0]])
                            ps = [IH0.wrist_for(X, tg + np.array([0, 0, dz]), Rz @ Rc @ R_) for dz in (0.06, 0.0)]
                            if E("FD_PRE"):                # first back the fork out from over the bin (fingers clear its front face)
                                ps = [IH0.wrist_for(X, p_ + np.array(J("FD_PRE", "[0,-0.08,0.02]"), float), R_)] + ps
                            ch_ = FH.chain(c, "R", ps, [b_["q_hold"]] * len(ps), FH.keep_outs(c, "R", finger_table_m=0.0), iters=200)
                            e_ = max(float(x[1].pos_err_m) for x in ch_)
                            say("FDOWN yaw", yw, "err_mm", round(1e3 * e_, 1))
                            if best is None or e_ < best[0]: best = (e_, ch_)
                            if e_ < 0.005: break
                        ch = best[1]
                        say("FDOWN errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], "fork", np.round(p_, 3).tolist())
                        b_["fd_q"] = ch[-1][0]
                        return [x[0] for x in ch]

                    def fopen_knots(c, key=key):
                        from _lib import keypinch as KP0
                        q_ = dict(c.blackboard[key]["fd_q"])
                        q_.update(KP0.KeyShape.of(c, "R").q(0.03))
                        return [q_]
                    EFF_ = {f"R_{dg}": 1.0 for dg in ("thumb", "index", "middle", "ring", "little")}
                    new += [Step("fdown", FH.JointPath("R", fdown_knots, T=float(E("TFD", "2.0")), efforts=EFF_, hold_s=0.1, name="fdown"),
                                 lane="R", after="sweep"),
                            Step("fopen", FH.JointPath("R", fopen_knots, T=0.5, hold_s=0.2, name="fopen"), lane="R", after="fdown")]
                    def fup_knots(c, key=key):
                        from _lib import thintool as TT0
                        Wc = TT0.cur_wrist(c, "R")
                        q_ = {k_: v_ for k_, v_ in c.blackboard[key]["fd_q"].items()}
                        from _lib import keypinch as KP0
                        hq = KP0.KeyShape.of(c, "R").q(0.03)
                        ch = FH.chain(c, "R", [Pose(Wc.p + np.array(J("FUP", "[0.06, 0.0, 0.14]")), Wc.R)], [hq], FH.keep_outs(c, "R", finger_table_m=0.0), iters=150)
                        say("FUP err_mm", round(1e3 * float(ch[0][1].pos_err_m), 1))
                        return [ch[0][0]]
                    new += [Step("fup", FH.JointPath("R", fup_knots, T=float(E("TFUP", "1.5")), hold_s=0.1, name="fup"), lane="R", after="fopen")]
                    if E("FHOME"):                      # R hand back to the lap after the fork, before the lid stroke
                        from _lib import jointhome as JH0
                        new += [Step("R_fhome", JH0.JointHome("R", T=float(E("TFH", "1.6")), retreat="up", scene=("table", "bin_box")),
                                     lane="R", after="fup", when=((lambda c: bool(c.blackboard.get("lh_released"))) if E("FHOME_WHEN") else None))]
            if E("SCRAPE", "0") == "2":                 # tool-tip servo scrape
                import fs as FS2
                new += FS2.scrape2_steps(key, after=fs[-1].name)
        if E("FK", "0") == "1":                      # fork side tip pinch + lift (+ scrape), after FK_T0 s
            import fs as FS
            new += FS.steps(info, float(E("FK_T0", "25.0")))
        if E("HSW", "0") == "1":                     # right-hand sweep (no fork)
            new += [Step("hsweep", FH.JointPath("R", hsweep_knots, T=float(E("THS", "4.5")), hold_s=0.2,
                                                efforts={f"R_{dg}": float(E("HS_EFF", "0.6")) for dg in FH.FINGERS}),
                         lane="R", after=E("HSW_AFTER", "L_bin"))]
        if E("TIP", "0") == "1":                     # tip-dump off the low rim
            new += [Step("tip", FH.JointPath("L", tip_knots, T=float(E("TTIP", "2.5")), hold_s=float(E("HTIP", "2.5")),
                                             claims=("L_arm",), stiff=LST()), lane="L", after=E("TIP_AFTER", "L_bin"), timeout_s=20.0,
                         when=((lambda c: "swpre_t0" in c.blackboard and c.t >= c.blackboard["swpre_t0"] + float(E("TIP_DT") or (float(E("TSWP", "2.0")) + 0.1)))
                               if E("TIP_WSW") else None))]
        if E("TIP2"):                                # after the fork strokes, tip further: what the fork left slides off
            def tip2_knots(c):
                sv_ = {k_: os.environ.get(k_) for k_ in ("TIP_A", "TIP_L", "TIP_QC")}
                os.environ["TIP_A"] = E("TIP2_A", "55"); os.environ["TIP_L"] = E("TIP2_L", "[0.27, 0.19, 0.91]")
                if os.environ.get("TIP2_QC") is not None:     # the dump tip's own elbow-down pull ("" = none)
                    os.environ["TIP_QC"] = os.environ["TIP2_QC"]
                try:
                    return tip_knots(c)
                finally:
                    for k_, v_ in sv_.items():
                        if v_ is None: os.environ.pop(k_, None)
                        else: os.environ[k_] = v_
            new += [Step("tip2", FH.JointPath("L", tip2_knots, T=float(E("TTIP2", "1.5")), hold_s=float(E("HTIP2", "1.5")),
                                              claims=("L_arm",), stiff=LST()), lane="L", after=E("TIP2_AFTER", "sweep"), timeout_s=20.0)]
        if E("MAT", "0") == "1":                     # plate to the drying mat, release, L home
            from _lib import jointhome as JH
            new += [Step("untip", FH.JointPath("L", lambda c: [c.blackboard["q_pretip"]], T=float(E("TUT", "2.0")), hold_s=0.3,
                                               claims=("L_arm",), stiff=LST()), lane="L", after=E("UNTIP_AFTER", "tip"), timeout_s=20.0)]
            new += [Step("carry", FH.JointPath("L", mat_knots, T=float(E("TCA", "3.5")), hold_s=0.1, claims=("L_arm",), stiff=LST()),
                         lane="L", after="untip", timeout_s=20.0),
                    Step("mdown", FH.JointPath("L", lambda c: mat_knots(c, down=True), T=float(E("TMD", "0.8")), hold_s=0.2,
                                               claims=(("L_arm", "trunk") if E("MDLEAN") else ("L_arm",)), stiff=LST()), lane="L", after="carry", timeout_s=20.0),
                    Step("lopen", UR._SetKey("lh_open"), lane="Lk", after="mdown"),
                    *([Step("mflat", FH.JointPath("L", mflat_knots, T=float(E("TMF", "1.2")), hold_s=0.2, claims=("L_arm", "L_hand"),
                                                  stiff=LST()), lane="L", after="lopen", timeout_s=20.0,
                            when=lambda c: bool(c.blackboard.get("lh_released")))] if E("MFLAT", "0") == "1" else []),
                    Step("lout", FH.JointPath("L", lout_knots, T=float(E("TLO", "1.8")), hold_s=0.1,
                                              claims=(("L_arm", "L_hand") if E("LOPENF", "0") == "1" else ("L_arm",)), stiff=LST()),
                         lane="L", after=("mflat" if E("MFLAT", "0") == "1" else "lopen"), timeout_s=20.0,
                         when=(lambda c: bool(c.blackboard.get("lh_released"))) if E("LOPENF", "0") == "1" else None)]
            if E("LHOME", "1") == "1":
                _LHC = JH.JointHome
                if E("LH_UP"):
                    class _LandUp(JH.JointHome):
                        """As spread_jam's LandUpHome: final rest = the rest wrist pose moved by LH_UP (world xyz) via IK."""
                        def __init__(self, side, *a, up=None, **kw):
                            super().__init__(side, *a, **kw)
                            self.up = None if up is None else np.asarray(up, float)

                        def _plan(self, ctx):
                            super()._plan(ctx)
                            if self.up is None or self.traj is None:
                                return
                            s_, k_ = self.side, ctx.kin
                            arm_ = [n for n in self.q1 if n.startswith(f"{s_}_")]
                            self._set(ctx, self.q1)
                            w1_ = k_.wrist(s_)
                            sol_ = k_.solve(s_, Pose(np.asarray(w1_.p, float) + self.up, np.asarray(w1_.R, float)),
                                            q_nom={n: self.q1[n] for n in arm_}, iters=200, err="final")
                            err_ = float(sol_.pos_err_m)
                            if err_ <= 0.008:
                                q1_ = dict(self.q1)
                                q1_.update({n: float(sol_.targets[n]) for n in arm_ if n in sol_.targets})
                                self.q1 = q1_
                                self.traj.q1 = q1_
                            k_.sync(ctx.obs["mj_qpos"])
                            ctx.mark(skill=self.name, side=s_, event="land_up", err_mm=round(1e3 * err_, 1), used=bool(err_ <= 0.008))
                            print(f"P14f land_up {s_} err {1e3 * err_:.1f} used {err_ <= 0.008}", flush=True)
                    _LHC = lambda side, **kw: _LandUp(side, up=J("LH_UP", "[0,0,0.05]"), **kw)
                new += [Step("L_home", _LHC("L", T=float(E("LH_T", "1.6")), **({"land_T": J("LH_LAND", "[0.6, 0.15]")[0], "land_v": J("LH_LAND", "[0.6, 0.15]")[1]} if E("LH_LAND") else {}), **({"land_m": float(E("LH_LANDM"))} if E("LH_LANDM") else {}), retreat=E("LH_RETREAT", "up"), scene=("table", "bin_box", "plate")), lane="L",
                             after=E("LHOME_AFTER", "lout"))]
        if E("SHUT", "0") == "1":                    # lid shut with toys_in_lidded_bin's flat-hand stroke (TL = its plan)
            TL = BP.TL; dd = BP.dd
            from _lib import jointhome as JH
            pf4 = dd.pad_frame(ctx, "R", TL.FLAT_Q, fingers=("Index", "Middle", "Ring"), point="hook")
            from _lib import drvsync as DS
            _sy = (lambda sk: DS.synced(sk)) if E("SHUT_SYNC", "1") == "1" else (lambda sk: sk)
            sh_after = E("SHUT_AFTER", "carry")
            if E("SHUT_JP", "0") == "1":             # ONE blended joint-space path: the trunk lean ramps over the whole
                from _lib import leanreach as LR      # reach (no separate pre-lean), arm knots = IK on the leaned trunk

                def shut_knots(c):
                    lq = J("SHUT_LEANQ", "{}")
                    tn = list(LR.trunk_names(c))
                    t1 = {n: math.radians(float(lq.get(n, 0.0))) for n in tn}
                    t0 = FH.commanded(c, tn)
                    fq = {k_: v for k_, v in TL.FLAT_Q.items() if k_ in c.cmd.index}
                    cur = FH.commanded(c, [n for n in c.cmd.index if n.startswith("R_")])
                    ko = FH.keep_outs(c, "R")
                    G = TL.flat_goals(c, pf4)[int(E("SHUT_GI", "1"))]      # yaw -20 (the goal Reach chose): the hand comes home clear of the bin
                    if E("SHUT_GOFF"):                   # goal shifted (lower on the lid / nearer the body): less straight elbow
                        G = Pose(G.p + np.array(J("SHUT_GOFF", "[0, 0, 0]"), float), G.R)
                    vf = float(E("SHUT_VF", "0.5"))
                    tv = {n: t0[n] + vf * (t1[n] - t0[n]) for n in tn}
                    Pv = Pose(G.p + np.array(J("SHUT_VIA", "[0.12, -0.2, 0.08]")), G.R)
                    sv = FH.solve(c, "R", Pv, fq, ko, seed={**cur, **tv}, iters=200)
                    qv = {k_: v for k_, v in FH.arm_q(sv, "R", fq).items() if k_.startswith("R_")}
                    kq_ = {}
                    if E("SHUT_QC"):                     # pull the goal posture toward a bent elbow (clavicle / shoulder take up the reach)
                        kq_ = dict(q_cont={k_: math.radians(float(v_)) for k_, v_ in J("SHUT_QC", "{}").items()}, w_cont=float(E("SHUT_WC", "1.0")))
                    sg = FH.solve(c, "R", G, fq, ko, seed={**qv, **t1}, iters=200, **kq_)
                    qg = {k_: v for k_, v in FH.arm_q(sg, "R", fq).items() if k_.startswith("R_")}
                    keys = sorted(set(qv) & set(qg))
                    kv = {**{k_: qv[k_] for k_ in keys}, **tv}
                    kg = {**{k_: qg[k_] for k_ in keys}, **t1}
                    say("SHUT_JP errs_mm", round(1e3 * float(sv.pos_err_m), 1), round(1e3 * float(sg.pos_err_m), 1),
                        {k_: round(math.degrees(kg[k_])) for k_ in ("R_shoulder_flex", "R_shoulder_abd", "R_elbow_flex", "R_wrist_flex", "R_clav_elev", "R_clav_prot") if k_ in kg}, "G", np.round(G.p, 3).tolist())
                    return ([kv] if E("SHUT_JPV", "1") == "1" else []) + [kg]
                new += [Step("shut_reach", _sy(FH.JointPath("R", shut_knots, T=float(E("TSR", "3.0")), hold_s=0.1,
                                                            claims=("R_arm", "R_hand", "trunk"))),
                             lane="R", after=sh_after, timeout_s=20.0, on_fail=Skip(),
                             when=((lambda c: bool(c.blackboard.get("lh_released"))) if E("SHUT_WHEN") else None))]
            elif E("SHUT_LEAN"):                       # a slow forward lean first (R arm still), then an arm-only reach
                from _lib import leanreach as LR

                def lean_knots(c):
                    q = UR._arm_only(FH.commanded(c, [n for n in c.cmd.index if n.startswith("R_")]))
                    if E("SHUT_LEANQ"):                # absolute trunk posture (deg), the rest of the trunk upright
                        lq = J("SHUT_LEANQ", "{}")
                        q.update({n: math.radians(float(lq.get(n, 0.0))) for n in LR.trunk_names(c)})
                    else:
                        q.update(LR.posture(c, flex=float(E("SHUT_LEAN")), lat=float(E("SHUT_LAT", "0")), rot=float(E("SHUT_ROT", "0"))))
                    say("LEAN knot", {k_: round(math.degrees(v), 1) for k_, v in q.items() if k_[:5] in ("Spine", "Chest")})
                    return [q]
                new += [Step("lean", FH.JointPath("R", lean_knots, T=float(E("TLEAN", "2.5")), hold_s=0.05,
                                                  claims=("R_arm", "trunk")), lane="R", after=sh_after, timeout_s=20.0, on_fail=Skip())]
                sh_after = "lean"
            if E("SHUT_JP", "0") != "1":
                new += [Step("shut_reach", _sy(BP.Reach("R", goal=lambda c: TL.flat_goals(c, pf4), shape=dd.PadShape(TL.FLAT_Q, pf4[2]),
                                                size=0.03, obj=TL.LID, standoff=0.0, trunk=E("SHUT_TRUNK", "0") == "1", T=float(E("TSR", "2.2")),
                                                via=lambda c: TL.flat_goals(c, pf4)[0].p + np.array(J("SHUT_VIA", "[0.12, -0.2, 0.08]")))),
                         lane="R", after=sh_after, on_fail=Skip())]
            new += [Step("lid_shut", TL.NomPush("R", TL.LID, 0.0, lambda c: -TL.lid_frame(c)[1][:, 2], TL.FLAT_Q, T=TL.FLAT_T,
                                                abd=TL.NOM.get("lid_shut", 0.0), parts=(TL.LID,), f_set=3.0, f_max=8.0,
                                                retract_dir=(0, 0.3, -1.0), pre=TL.flat_pre, rot_frac=TL.FLAT_ROT, pad_loc=pf4[0],
                                                seek_max=TL.FLAT_PRE[1] + 0.05), lane="R", after="shut_reach", overlap_s=0.1, on_fail=Skip()),
                    Step("shut_home", JH.JointHome("R", gate="lid_shut", retreat="up", scene=("bin_box",), trunk=E("SHUT_TRUNK", "0") == "1"), lane="R",
                         after="lid_shut", overlap_s=0.2, on_fail=Skip())]
            if E("LH_LAND2"):                        # L hand hovers (LH_UP) until the lid stage is done (trunk upright), then a slow soft final landing
                new += [Step("L_land", JH.JointHome("L", T=float(E("LH_LAND2")), retreat=None, land_m=0.0, scene=("table", "bin_box", "plate")), lane="L",
                             after="shut_home", on_fail=Skip())]
        if E("SHUT", "0") == "2":                    # lid shut with toys' hook (pull the top edge) + flat press
            TL = BP.TL; dd = BP.dd
            from _lib import jointhome as JH
            pf2 = dd.pad_frame(ctx, "R", TL.SHUT_Q, point="hook")
            pf3 = dd.pad_frame(ctx, "R", TL.PRESS_Q)
            new += [Step("shut_reach", BP.Reach("R", goal=lambda c: TL.shut_goals(c, pf2), shape=dd.PadShape(TL.SHUT_Q, pf2[2]),
                                                size=0.03, obj=TL.LID, standoff=0.0, trunk=E("SHUT_TRUNK", "0") == "1", T=float(E("TSR", "2.0")),
                                                via=lambda c: TL.shut_goals(c, pf2)[0].p + np.array(J("HOOK_VIA", "[0.0, -0.10, 0.12]"))),
                         lane="R", after=E("SHUT_AFTER", "carry"), on_fail=Skip()),
                    Step("lid_shut", dd.LeafPush("R", TL.LID, TL.SHUT_MID, lambda c: -TL.lid_frame(c)[1][:, 2], TL.SHUT_Q, T=1.8,
                                                 parts=(TL.LID,), retract_dir=(0, 0.6, -0.8), pre=TL.shut_pre, rot_frac=TL.SHUT_ROT,
                                                 pad_loc=pf2[0]), lane="R", after="shut_reach", overlap_s=0.1, on_fail=Skip()),
                    Step("press_reach", BP.Reach("R", goal=lambda c: TL.press_goals(c, pf3), shape=dd.PadShape(TL.PRESS_Q, pf3[2]),
                                                 size=0.03, obj=TL.LID, standoff=0.0, trunk=E("SHUT_TRUNK", "0") == "1", T=0.8), lane="R", after="lid_shut", overlap_s=0.15, on_fail=Skip()),
                    Step("lid_press", dd.LeafPush("R", TL.LID, 0.0, lambda c: -TL.lid_frame(c)[1][:, 2], TL.PRESS_Q, T=0.9,
                                                  parts=(TL.LID,), f_set=3.0, f_max=8.0, retract_dir=(0, 0.3, -1.0)),
                         lane="R", after="press_reach", overlap_s=0.1, on_fail=Skip()),
                    Step("shut_home", JH.JointHome("R", gate="lid_press", retreat="up", scene=("bin_box",), trunk=E("SHUT_TRUNK", "0") == "1"), lane="R",
                         after="lid_press", overlap_s=0.2, on_fail=Skip())]
        for s in steps:
            if s.name == "R_lift":
                pass
        return Plan(*steps, *new)


FH.dump_log_hook(Policy)
