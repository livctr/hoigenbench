"""rice_to_pot v7 plan (ported from an earlier bench plan; its tuned knobs pinned as defaults; lid close = open L pads on the lid stay 68 deg)
Bench plan: pick (PW) + lift | dig (SD.ToolPath + push) | carry + pour | set-down + release.
Knobs = env vars. STAGES=pick,dig,pour,set."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _lib import stageplan as SP, cylwrap as CW, finehand as FH, powerwrap as PW, scoopdig as SD, drawer_door as dd  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402

R, D = "R", "cup"
S = {}
E = lambda k, d: type(d)(os.environ.get(k, d))  # noqa: E731
STAGES = os.environ.get("STAGES", "pick,dig,pour,set,lid").split(",")
TIP = E("TIP", -1.0)
BED_C, BED_Z = (E("BX", -0.02), E("YC", 0.116)), E("BEDZ", 0.817)
AZ, TILT, DEP, BACK, SWEEP, PUSH = E("AZ", 180.0), E("TILT", 60.0), E("DEP", 0.03), E("BACK", 0.0), E("SWEEP", 0.056), E("PUSH", 28.0)
PX, PY, PZ = 0.24, 0.20, 0.856
PSI, BETA, PTILT = E("PSI", -45.0), E("BETA", 135.0), E("PTILT", 95.0)


def cup(ctx):
    o = ctx.scene.obj(D)
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def grasp(ctx):
    g, G, tf = SD.grasp(ctx, R, D, "cup_handle", tip=TIP, station=E("ST", -0.02))
    p0, R0 = cup(ctx)
    S.update(tf=tf, g=g, p0=p0, R0=R0)
    print("RP grasp rep", {k: v[1] for k, v in g.rep.items()}, "thumb", g.thumb_mode, "cup at", p0.round(3), "wrist goal", np.asarray(G.p).round(3), flush=True)
    return g, G


def lift_goals(ctx):
    ih = CW.in_hand(ctx, R, D)
    p, Ro = cup(ctx)
    return [SD.wrist_pose(ih, p + np.array([0, 0.03 * dz / 0.10, dz]), Ro) for dz in (0.05, 0.10)]


class Mon(Skill):
    def __init__(self):
        self.name, self.claims, self.ref, self.tl = "rpmon", (), None, -1.0

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        if "p0" not in S or ctx.t - self.tl < 0.5:
            return Status.RUNNING
        self.tl = ctx.t
        p, Ro = cup(ctx)
        F = PW.digit_forces(ctx, R, D)
        ih = CW.in_hand(ctx, R, D)
        if self.ref is None and ctx.blackboard.get("pw_ready"):
            self.ref = ih
        sl = CW.slip(self.ref, ih) if self.ref is not None else (0.0, 0.0)
        tilt = math.degrees(math.acos(float(np.clip(Ro[2, 2], -1, 1))))
        ax = ctx.blackboard.get("axp_R") or {}
        print(f"RP t {ctx.t:.1f} cup {p.round(3)} rise {1e3 * (p[2] - S['p0'][2]):.0f} tilt {tilt:.1f} rdy {int(bool(ctx.blackboard.get('pw_ready')))} slip {sl[1]:.1f} deg {sl[0]:.1f} mm | F "
              f"{' '.join(f'{k[:2]} {round(v)}' for k, v in F.items())} | tbl {FH.link_force(ctx, R, 'table'):.0f} can {FH.link_force(ctx, R, 'canister'):.0f} pot {FH.link_force(ctx, R, 'pot'):.0f} | push {ax.get('F', 0):.0f}", flush=True)
        return Status.RUNNING


class WaitReady(Skill):
    def __init__(self, timeout=5.0):
        self.name, self.claims, self.timeout = "wait_ready", (), timeout

    def start(self, ctx):
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + self.timeout

    def step(self, ctx):
        return Status.DONE if (ctx.blackboard.get("pw_ready", False) or ctx.t - self.t0 > self.timeout) else Status.RUNNING


def held_ok(ctx):
    f = CW.grip_forces(ctx, R, D)
    return (sum(f.values()) > 3.0, f"grip {sum(f.values()):.1f} N")


def _rh(ctx, on):
    """Opt-in (RH=1): scapulohumeral-rhythm IK (clavicle elevation <= c + k x humeral elevation) for the dig knots, off after."""
    if E("RH", 1.0):  # pinned on
        ctx.kin.solve_defaults["rhythm"] = {"k": 10.0 / 120.0, "c_deg": E("RH_C", 14.0), "w": 1.0} if on else None
    return False


def TP(name, poses, T, after, **kw):
    return SP.Raw(Step(name, SD.ToolPath(R, D, poses, T, name=name, **kw), lane=R, after=after))

# ---- lid close (the earlier hook close, ported unchanged in method): L index + middle hooked over the open lid's top edge, dd.LeafPush to 0
L, LID = "L", "canister"
HOOK_Q = {**{f"{f}_mcp_flex": 0.55 for f in ("index", "middle", "ring", "little")}, **{f"{f}_curl": 1.35 for f in ("index", "middle", "ring", "little")},
          "index_mcp_abd": 0.0, "thumb_cmc_flex": 0.2, "thumb_cmc_abd": 0.4, "thumb_cmc_opp": 0.3, "thumb_mcp_flex": 0.3, "thumb_ip_flex": 0.3}
hook_q = {f"L_{k}": float(v) for k, v in HOOK_Q.items()}


def lidF(ctx):
    o = ctx.scene.obj(LID)
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def lid_n(ctx):
    return lidF(ctx)[1][:, 2]


def lid_hook_goals(ctx):
    if "hook_goal" in S:
        return S["hook_goal"]
    p, Rl = lidF(ctx)
    lc = ctx.info["constants"]["objects"][LID]["lid"]
    Dl, th = float(lc["size"][1]), float(lc["size"][2])
    pf = dd.pad_frame(ctx, L, hook_q, point="hook")
    ko = FH.keep_outs(ctx, L)
    n = Rl[:, 2]
    best = None
    for xo in (E("SHUT_X", 0.0), 0.03, -0.03, 0.06, -0.06):
        c = p + Rl @ np.array([xo, -Dl + E("HOOK_IN", 0.012), th])
        for yaw in (0.0, 20.0, -20.0, 40.0, -40.0):
            f = dd.rot_about(n, math.radians(yaw)) @ Rl[:, 1]
            P = dd.pad_pose(pf, c, -n, f, 0.004)
            (qq, s_), = FH.chain(ctx, L, [P], [hook_q], ko, iters=120)
            dev, fl = abs(math.degrees(qq.get("L_wrist_dev", 0.0))), abs(math.degrees(qq.get("L_wrist_flex", 0.0)))
            cost = s_.pos_err_m * 1e3 + 0.5 * max(0.0, dev - 15.0) + 0.3 * max(0.0, fl - 50.0)
            if best is None or cost < best[0]:
                best = (cost, P, f, (xo, yaw, round(s_.pos_err_m * 1e3, 1), round(dev, 1), round(fl, 1)), c)
    P = best[1]
    S["hook_c"] = best[4]
    print("LID hook_goal (x off, yaw, IK mm, dev, flex)", best[3], "lid frame pos", p.round(3), "n", n.round(2), flush=True)
    up = -Rl[:, 1]
    S["hook_goal"] = [Pose(P.p + 0.035 * up + 0.02 * n - 0.05 * np.array([0, 1.0, 0]), P.R), Pose(P.p + 0.025 * up + 0.012 * n, P.R), P]
    return S["hook_goal"]


def wrist_now(ctx, side):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(side)
    return np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()


def r_clear_goals(ctx):
    """Clear the cup handle that overhangs the table edge: up and LEFT (away from the handle), then toward the body past the edge."""
    p, Rw = wrist_now(ctx, R)
    return [Pose(p + np.array([-0.4 * E("CLR_X", 0.10), -0.02, E("CLR_Z", 0.09)]), Rw), Pose(p + np.array([-E("CLR_X", 0.10) - 0.03, -E("CLR_Y", 0.14), 0.03]), Rw)]


def arc_knots(ctx):
    """Lid close by following the hinge arc: the hooked pad point rides with the lid, the hand turns half as much (wrist range)."""
    Pg, c = S["hook_goal"][-1], S["hook_c"]
    p, Rl = lidF(ctx)
    ax, n = Rl[:, 0], Rl[:, 2]
    q0 = math.acos(float(np.clip(n[2], -1, 1)))
    sg = 1.0 if (dd.rot_about(ax, 0.2) @ n)[2] > n[2] else -1.0
    poses = []
    for a in np.linspace(0, E("ARC_OVER", 1.03), 8)[1:]:
        dl = sg * a * q0
        Rr, Rh = dd.rot_about(ax, dl), dd.rot_about(ax, E("ROTF", 0.5) * dl) @ np.asarray(Pg.R)
        ck = p + Rr @ (c - p)
        poses.append(Pose(ck + Rh @ (np.asarray(Pg.R).T @ (np.asarray(Pg.p) - c)), Rh))
    out = FH.chain(ctx, L, poses, [hook_q] * len(poses), FH.keep_outs(ctx, L), iters=120)
    print("LID arc q0 deg", round(math.degrees(q0), 1), "sign", sg, "IK mm", [round(1e3 * s_.pos_err_m, 1) for _, s_ in out], flush=True)
    return [q for q, _ in out]


def l_up_knots(ctx):
    p, Rw = wrist_now(ctx, L)
    (q, s_), = FH.chain(ctx, L, [Pose(p + np.array([0, -0.03, 0.07]), Rw)], [hook_q], FH.keep_outs(ctx, L), iters=100)
    return [q]


OPEN_Q = {**{f"{f}_mcp_flex": 0.2 for f in ("index", "middle", "ring", "little")}, **{f"{f}_curl": 0.2 for f in ("index", "middle", "ring", "little")},
          "index_mcp_abd": 0.0, "thumb_cmc_flex": 0.1, "thumb_cmc_abd": 0.3, "thumb_cmc_opp": 0.2, "thumb_mcp_flex": 0.15, "thumb_ip_flex": 0.15}
open_q = {f"L_{k}": float(v) for k, v in OPEN_Q.items()}


def l_tip_knots(ctx):
    """Tip the upright lid forward: the hooked fingers, behind its top edge, translate toward the person and a little down."""
    p, Rw = wrist_now(ctx, L)
    d = np.array([0, -E("TIP_Y", 0.10), -E("TIP_Z", 0.035)])
    out = FH.chain(ctx, L, [Pose(p + 0.5 * d, Rw), Pose(p + d, Rw)], [hook_q] * 2, FH.keep_outs(ctx, L), iters=120)
    print("LID tip IK mm", [round(1e3 * s_.pos_err_m, 1) for _, s_ in out], flush=True)
    return [q for q, _ in out]


def lid_pad_pose(ctx, pf, ang_off, standoff):
    """Open-hand pad pose on the lid's outer face near its front edge, for the lid turned ang_off rad further closed than it is now."""
    p, Rl = lidF(ctx)
    lc = ctx.info["constants"]["objects"][LID]["lid"]
    Dl, th = float(lc["size"][1]), float(lc["size"][2])
    ax, n = Rl[:, 0], Rl[:, 2]
    sg = 1.0 if (dd.rot_about(ax, 0.2) @ n)[2] > n[2] else -1.0
    Rr = dd.rot_about(ax, sg * ang_off)
    e, nt = Rr @ (-Rl[:, 1]), Rr @ n
    c = p + (Dl - E("PAD_IN", 0.025)) * e + E("PAD_X", -0.06) * ax + th * nt
    return dd.pad_pose(pf, c, -nt, dd.rot_about(nt, math.radians(E("PAD_YAW", 120.0))) @ e, standoff)


def l_over_goals(ctx):
    pf = dd.pad_frame(ctx, L, open_q, point="pads")
    n = lidF(ctx)[1][:, 2]
    print("LID after tip: angle deg", round(math.degrees(math.acos(float(np.clip(n[2], -1, 1)))), 1), flush=True)
    P1 = lid_pad_pose(ctx, pf, 0.0, E("PAD_SO", 0.03))
    if not E("OVER_VIA", 1.0):
        return [P1, lid_pad_pose(ctx, pf, 0.0, 0.004)]
    # come over the lid's top edge from in front and above, then down behind it (a straight move went through the lid)
    p, Rl = lidF(ctx)
    lc = ctx.info["constants"]["objects"][LID]["lid"]
    Dl = float(lc["size"][1])
    e, nn = -Rl[:, 1], Rl[:, 2]
    top = p + Dl * e + E("PAD_X", -0.06) * Rl[:, 0]
    pad_w = np.asarray(P1.R) @ pf[0]
    V0 = Pose(np.asarray(P1.p) + (top + np.array([0.0, -E("V0_Y", 0.05), E("V0_Z", 0.14)]) - (np.asarray(P1.p) + pad_w)), P1.R)
    V1 = Pose(np.asarray(P1.p) + (top + E("V1_E", 0.03) * e + E("V1_N", 0.07) * nn - (np.asarray(P1.p) + pad_w)), P1.R)
    return [V0, V1, P1, lid_pad_pose(ctx, pf, 0.0, 0.004)]


def l_lower_knots(ctx):
    pf = dd.pad_frame(ctx, L, open_q, point="pads")
    n = lidF(ctx)[1][:, 2]
    q0 = math.acos(float(np.clip(n[2], -1, 1)))
    poses = [lid_pad_pose(ctx, pf, a * q0, -E("PRESS", 0.012)) for a in np.linspace(0, E("ARC_OVER", 1.0), 7)[1:]]   # 1.0 pinned (hookf)
    out = FH.chain(ctx, L, poses, [open_q] * len(poses), FH.keep_outs(ctx, L), iters=120)
    print("LID lower from deg", round(math.degrees(q0), 1), "IK mm", [round(1e3 * s_.pos_err_m, 1) for _, s_ in out], flush=True)
    return [q for q, _ in out]


def l_up_open_knots(ctx):
    p, Rw = wrist_now(ctx, L)
    poses = [Pose(p + np.array([0, -0.02, 0.07]), Rw)]
    if E("UP2_Y", 0.0) > 0:  # opt-in: pull the open hand back over the table's front edge before JointHome (fingertips hooked the edge in RH=1)
        poses.append(Pose(p + np.array([0, -0.02 - E("UP2_Y", 0.0), 0.07 + E("UP2_Z", 0.0)]), Rw))
    out = FH.chain(ctx, L, poses, [open_q] * len(poses), FH.keep_outs(ctx, L), iters=100)
    print("L_up IK mm", [round(1e3 * s_.pos_err_m, 1) for _, s_ in out], flush=True)
    return [q for q, _ in out]


def l_home_via(ctx):
    """Opt-in (HV_EL deg): JointHome via with the L elbow flexed HV_EL more than the straight-line midpoint, so the fingertips come down
    behind the table's front edge (RH=1: they caught on the edge top at 42.8 s and the hand stopped 5 cm high)."""
    init = ctx.info["init_targets"]; n = "L_elbow_flex"
    b = float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]); a = float(FH.commanded(ctx, [n])[n])
    return {n: 0.5 * (a + b) + math.radians(E("HV_EL", 40.0))}


# ---- LIDMODE=hookf (pinned default 12-10; LOW_HOLD 0, ARC_OVER 1.0; OUT_HOLD 0.3, LEV_HOLD 0.3 pinned): hook the open lid's top edge from the FRONT (elbow low), pull it along the arc to HK_TP deg, then pads lower it
def _lid_ang(ctx):
    return math.degrees(math.acos(float(np.clip(lid_n(ctx)[2], -1, 1))))


def _hk_fr(TH):
    a = math.radians(TH)
    return np.array([0, -math.cos(a), math.sin(a)]), np.array([0, math.sin(a), math.cos(a)])


def hookf_pose(ctx, TH, standoff):
    C = ctx.info["constants"]["objects"][LID]
    h = np.asarray(C["joint"]["pivot_world"], float); Dl, th = float(C["lid"]["size"][1]), float(C["lid"]["size"][2])
    pfh = dd.pad_frame(ctx, L, hook_q, point="hook")
    e, n = _hk_fr(TH)
    cc = h + (Dl - E("HK_IN", 0.012)) * e + E("HK_X", -0.09) * np.array([1.0, 0, 0]) + th * n
    return dd.pad_pose(pfh, cc, -n, dd.rot_about(n, math.radians(E("HK_YAW", -30.0))) @ (-e), standoff)


def hookf_goals(ctx):
    a = _lid_ang(ctx); e, n = _hk_fr(a)
    P = hookf_pose(ctx, a, 0.004)
    print("LID hookf from deg", round(a, 1), flush=True)
    return [Pose(np.asarray(P.p) + E("HK_AE", 0.035) * e - E("HK_AN", 0.03) * n, P.R), P]


def hookf_pull_knots(ctx):
    a = _lid_ang(ctx)
    poses = [hookf_pose(ctx, x, -E("HK_PRESS", 0.01)) for x in np.linspace(a, E("HK_TP", 45.0), 5)[1:]]
    out = FH.chain(ctx, L, poses, [hook_q] * len(poses), FH.keep_outs(ctx, L), iters=120)
    print("LID hookf pull IK mm", [round(1e3 * s_.pos_err_m, 1) for _, s_ in out], flush=True)
    return [q for q, _ in out]


def hookf_pad_goals(ctx):
    pf = dd.pad_frame(ctx, L, open_q, point="pads")
    print("LID after pull: angle deg", round(_lid_ang(ctx), 1), flush=True)
    return [lid_pad_pose(ctx, pf, 0.0, E("PAD_SO", 0.03)), lid_pad_pose(ctx, pf, 0.0, 0.004)]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        st = [SP.Stage("pick", [
            SP.Raw(Step("rpmon", Mon(), lane="mon0")),
            *PW.pick_steps(R, D, grasp, key="pw", prefix="R_pw", allow=("table*",), servo_kw=dict(log_every=2.0)),
            SP.Raw(Step("wait_ready", WaitReady(), lane="flag", after="R_pw_close")),
            SP.Move("R_lift", R, goals=lift_goals, held=D, allow=("cup*", "table*"), T=1.6, after="wait_ready", step_kw=dict(claims=("R_arm",), hold_s=E("LIFT_HOLD", 0.3))),
        ], exit=held_ok)]
        last = "R_lift"
        if "dig" in STAGES:
            P = SD.dig_poses(BED_C, BED_Z, az=AZ, tilt=TILT, depth=DEP, back=BACK, sweep=SWEEP, enter=E("ENTER", 0.05), enter_z=E("ENTERZ", 0.045), roll_fwd=E("ROLLF", 0.0), roll_tilt=E("RTILT", 8.0), roll_z=E("ROLLZ", 0.007), lift=E("LIFT", 0.10))
            P[5] = (np.asarray(P[5][0], float) + np.array([0.0, -E("LIFT_DY", 0.0), E("LIFT_DZ", 0.0)]), P[5][1])   # v7: lifted cup clear of the 68 deg lid
            via = SD.pose((E("VIAX", 0.17), 0.08, BED_Z + 0.16), AZ + 180.0 + E("VIAPSI", -25.0), AZ, 20.0)
            st.append(SP.Stage("dig", [
                TP("R_dig_in", lambda c: _rh(c, True) or [via, P[0], P[1]], E("T_IN", 3.0), last),
                TP("R_dig", lambda c: _rh(c, True) or P[2:4], E("T_DIG", 2.5), "R_dig_in", push=PUSH, axis=SD.push_axis(TILT, E("PDOWN", 35.0)), hold_s=E("DIG_HOLD", 0.2)),
                TP("R_dig_out", lambda c: _rh(c, False) or P[4:], E("T_OUT", 2.2), "R_dig", hold_s=E("OUT_HOLD", 0.3)),
            ]))
            last = "R_dig_out"
            if E("LEVT", 22.0) > 0:      # level by a tip-off toward the bin's middle (beta 0), then upright and still
                pm = P[5][0] + P[5][1][:, 2] * SD.RIM
                st.append(SP.Stage("level", [TP("R_level", lambda c: [SD.pose(pm, AZ + 180.0, AZ + 180.0, E("LEVT", 22.0)), SD.pose(pm, AZ + 180.0, AZ + 180.0, 3.0)], E("T_LEV", 1.8), last, hold_s=E("LEV_HOLD", 0.3))]))
                last = "R_level"
        if "pour" in STAGES:
            b = np.array([math.cos(math.radians(BETA)), math.sin(math.radians(BETA))])
            cx = np.array([PX, PY]) - E("POFF", 0.06) * b
            st.append(SP.Stage("pour", [
                TP("R_carry", lambda c: [SD.pose((E("CVX", 0.16), E("CVY", 0.10), PZ + 0.08), PSI, BETA, 5.0), SD.pose((*cx, PZ + 0.09), PSI, BETA, 5.0)], E("T_CARRY", 3.0), last, hold_s=E("CARRY_HOLD", 0.3)),   # via right of the bin (lid)
                TP("R_pour", lambda c: [SD.pose((*(cx + 0.01 * b), PZ + 0.08), PSI, BETA, 0.5 * PTILT), SD.pose((*(cx + 0.02 * b), PZ + 0.075), PSI, BETA, PTILT)], E("T_POUR", 0.9), "R_carry", hold_s=E("POUR_HOLD", 0.15)),
                TP("R_unpour", lambda c: [SD.pose((*cx, PZ + 0.09), PSI, BETA, 5.0)], E("T_UNP", 0.7), "R_pour"),
            ]))
            last = "R_unpour"
        if "set" in STAGES:
            st.append(SP.Stage("set", [
                TP("R_back", lambda c: [(S["p0"] + np.array([0, 0, 0.17]), S["R0"]), (S["p0"] + np.array([0, 0, 0.05]), S["R0"]), (S["p0"] + np.array([0, 0, 0.004]), S["R0"])], E("T_BACK", 3.6), last, hold_s=0.3),
                *SD.release_steps(R, D, lambda c: S["g"].q_open, key="pw", prefix="R_sd", after="R_back"),
            ]))
        if "lid" in STAGES:
            if os.environ.get("LIDMODE", "hookf") == "pads":
                shut = [SP.Raw(Step("L_lower", FH.JointPath(L, l_lower_knots, E("T_SHUT", 1.6), name="L_lower", hold_s=0.4), lane=L, after="L_over")),
                        SP.Raw(Step("L_up", FH.JointPath(L, l_up_open_knots, E("T_UP", 0.9), name="L_up"), lane=L, after="L_lower"))]
                last_l = "L_up"
            elif os.environ.get("LIDMODE", "hookf") == "hookf":
                shut = [SP.Raw(Step("L_pull", FH.JointPath(L, hookf_pull_knots, E("T_PULL", 1.2), name="L_pull", hold_s=0.15), lane=L, after="L_over")),
                        SP.Move("L_pads", L, goals=hookf_pad_goals, hand_q=open_q, allow=("canister*",), T=E("T_PADS", 0.8), after="L_pull", reach_tol=(8.0, 8.0)),
                        SP.Raw(Step("L_lower", FH.JointPath(L, l_lower_knots, E("T_SHUT", 1.6), name="L_lower", hold_s=E("LOW_HOLD", 0.0)), lane=L, after="L_pads")),
                        SP.Raw(Step("L_up", FH.JointPath(L, l_up_open_knots, E("T_UP", 0.9), name="L_up"), lane=L, after="L_lower"))]
                last_l = "L_up"
            elif os.environ.get("LIDMODE") == "two":
                shut = [SP.Raw(Step("L_tip", FH.JointPath(L, l_tip_knots, E("T_TIP", 1.3), name="L_tip", hold_s=0.2), lane=L, after="L_shut_reach")),
                        SP.Move("L_over", L, goals=l_over_goals, hand_q=open_q, allow=("canister*",), T=1.8, after="L_tip", reach_tol=(8.0, 8.0)),
                        SP.Raw(Step("L_lower", FH.JointPath(L, l_lower_knots, E("T_SHUT", 1.6), name="L_lower", hold_s=0.4), lane=L, after="L_over")),
                        SP.Raw(Step("L_up", FH.JointPath(L, l_up_open_knots, 0.9, name="L_up"), lane=L, after="L_lower"))]
                last_l = "L_up"
            elif os.environ.get("LIDMODE", "arc") == "arc":
                shut = [SP.Raw(Step("L_shut", FH.JointPath(L, arc_knots, E("T_SHUT", 3.0), name="L_shut", hold_s=0.3), lane=L, after="L_shut_reach_settle")),
                        SP.Raw(Step("L_up", FH.JointPath(L, l_up_knots, 0.9, name="L_up"), lane=L, after="L_shut"))]
                last_l = "L_up"
            else:
                shut = [SP.Raw(Step("L_shut", dd.LeafPush(L, LID, 0.0, lambda c: -lid_n(c), hook_q, T=E("T_SHUT", 2.6), parts=(LID,), rot_frac=0.5, f_set=E("FSET", 2.0),
                                                           f_max=max(25.0, 3 * E("FSET", 2.0)), retract_dir=(0, -0.6, 0.8), keep_out_grasp=(LID + "_box",)), lane=L, after="L_shut_reach_settle", overlap_s=0.1))]
                last_l = "L_shut"
            st.append(SP.Stage("lid_close", [
                SP.Move("R_clear", R, goals=r_clear_goals, hand_q=lambda c: S["g"].q_open, allow=("table*",), T=E("T_CLR", 1.6), after="R_sd_retreat", reach_tol=(15.0, 10.0)),
                SP.Home("R_home", R, T=1.8, after="R_clear"),
                (SP.Move("L_over", L, goals=l_over_goals, hand_q=open_q, allow=("canister*",), T=E("T_OVER", 1.6), after="R_sd_retreat", reach_tol=(8.0, 8.0)) if os.environ.get("LIDMODE", "hookf") == "pads"
                 else SP.Move("L_over", L, goals=hookf_goals, hand_q=hook_q, allow=("canister*",), T=E("T_OVER", 1.6), after="R_sd_retreat", reach_tol=(8.0, 8.0)) if os.environ.get("LIDMODE", "hookf") == "hookf"
                 else SP.Move("L_shut_reach", L, goals=lambda c: lid_hook_goals(c)[:2], hand_q=hook_q, allow=("canister*",), T=2.0, after="R_sd_retreat") if os.environ.get("LIDMODE") == "two"
                 else SP.Move("L_shut_reach", L, goals=lid_hook_goals, hand_q=hook_q, allow=("canister*",), T=2.0, after="R_sd_retreat", settle=True)),
                *shut,
                SP.Home("L_home", L, T=E("T_LH", 1.8), after=last_l, kw=(dict(knots=l_home_via) if E("HV_EL", 40.0) else {})),
            ]))
        return SP.plan(st)
