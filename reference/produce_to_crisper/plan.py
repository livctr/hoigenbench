# 2026-12-04 (v11): official 80.34, E1-E7 (the v10 reference + lettuce claw GL 40 / SQ 0.08; drawer push at x 0.72 over 3 s, DP_OVER 0.015; planned home DP_PH + joint settle DP_PH2 (new); DC_WW cleared).
"""produce_to_crisper reference plan, task v10 (2026-12-04: the v9 reference + CR_PULL 0.32 / CR_TP 2.4
(crisper pulled to q ~0.244); official v10 = 43.16 E1-E3, stance lost 60.5 s in the drawer push; the v9 reference
on v10 = 42.56). Stages: fridge door bar pull to ~31 deg + planned exit round the free edge (E1); standing bend + finger hook over the
crisper's front wall (E2); apple2, apple1 by pinch with planned reaches and carries; the lettuce by a one-hand claw, Cartesian carry
round the cabinet corner (lands in the drawer, then rolls); drawer push (swings the door, stance lost); door close; arm home.
No environment variable is read."""
# + AP_SERVO; + lettuce (v4 small head) by the apple chain with a claw (AP_CLAW, LT_ overrides), final arm home (P_HOME2), DEV_ stages
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hoigenbench.harness.policy import PlanPolicy
from hoigenbench.skills.executor import Plan, Step
from _lib import hingedoor as HD
_D = {'P_RF': '1', 'P_TRUNK': '1', 'P_PULL': '33', 'P_PATH': '1', 'P_EXIT': '1', 'EX_NO': '0.045', 'EX_S': '0.86', 'P_CR2': '1', 'CR_BEND': '40,15', 'P_AP': 'apple2', 'AP_TC': '2.4', 'CR_KEEP': '1', 'AP_TH': '0', 'AP_TR': '0', 'AP_HTR': '0', 'AP_VIA': '2', 'AP_HOV': '0.22', 'AP_APEX': '0.04', 'AP_X': '0.53', 'AP_MID': '0.30,-0.06', 'AP_GL': '11', 'AP_SQ': '0.04', 'AP_Y': '0.056', 'AP_REL': '0.075', 'AP_NF': '3', 'AP_RET': '0.15', 'P_DRW': '1', 'DP_VZ': '1.02', 'DP_TP': '2.0', 'DP_OVER': '0.015', 'AP_LIFT': '0.18', 'DP_PTR': '0', 'DP_PUTR': '0', 'DP_F': '0.87,0,-0.5', 'DP_NOHOME': '1', 'DP_X': '0.72', 'P_DC': '1', 'P_AP1': '1', 'A1_PRE': '', 'A1_TPRE': '0.9', 'A1_TPRE2': '0.8', 'A1_PRE2': '0.33,-0.10,1.165', 'A1_GL': '20', 'A1_X': '0.56', 'A1_Y': '0.155', 'A1_TC': '2.7', 'A1_HOV': '0.10', 'A1_TOPEN': '0.9', 'A1_CV': '', 'DP_TV': '0.9', 'AP_VD': '0.18', 'AP_VC': '0.12', 'AP_SR': '0.05', 'DP_T': '3.0', 'AP_OM': '0.045', 'DC_T2': '2.6', 'DC_WW': '', 'DC_TRK': '1', 'DC_TRKROT': '25', 'DC_T1': '2.9', 'P_TSTIFF': '1.5,0.3,11,1.0', 'P_TLIM': '0.1,25,0.1', 'P_TLIMT': '7.5', 'CR_ZP': '1.035', 'CR_BZ': '0.03', 'DC_TRKRATE': '8', 'P_LET': '1', 'LT_CLAW': '1', 'LT_X': '0.68', 'LT_Y': '0.20', 'LT_CV': '0.15,0.02,1.17;0.36,-0.10,1.17;0.60,-0.10,1.17;0.68,0.04,1.18', 'LT_GL': '40', 'LT_REL': '0.03', 'LT_TC': '3.2', 'LT_SQ': '0.08', 'LT_OM': '0.06', 'LT_CHEAD': '25', 'LT_GYAW': '-95', 'LT_CVYAW': '1', 'LT_CDZ': '0.02', 'LT_SHKW': '{"thumb_lim":{"cmc_flex":[8,null],"cmc_abd":[null,79],"mcp_flex":[-4,null]},"psi_lim":[-0.005,0.005]}', 'LT_CAP': '{"depth":0.001,"hold_s":0.0,"per_digit":true,"distal":true,"balance":true}', 'LT_SERVO': '0', 'LT_LIFTV': '0,-0.10,0.10', 'DC_QNOM': 'R_elbow_flex:50,R_shoulder_rot:30,R_forearm_pron:-25', 'D_SPIN': '-30,36,46', 'CR_Z': '0.965', 'CR_DG': '10,20,0.3', 'CR_Y': '0.275', 'CR_AP': '1', 'CR_SV': '1', 'CR_PULL': '0.32', 'YL_apple2': '0.09', 'AP_ARM': '{"posture":"adl"}', 'AP_GYW': '30', 'AP_PLAN': '1', 'AP_TS': '1.4', 'AP_PREV': '0,0.03,0.10', 'AP_PMID': '0.33,-0.03,1.06;0.52,-0.03,1.06', 'AP_PSTOP': '1', 'AP_SKSTOP': '0.07', 'AP_PRETRY': '1', 'AP_P2': '1', 'YL_apple1': '0.175', 'A1_GYW': '0', 'A1_PREV': '0,-0.03,0.10', 'LT_PREV': '0,0,0.12', 'LT_RVIA': '0.48,-0.12,1.11', 'LT_SKSTOP': '', 'P_HOME2': '1', 'H2_TRK': '1', 'H2_T': '2.5', 'CR_PH': '1', 'CR_TH': '0', 'P_XEXIT': '1', 'XE_TP': '2.4', 'XE_PRE': 'R_shoulder_abd:10,R_elbow_flex:20', 'XE_TOL': '25', 'P_TROT2': '3,25,3', 'CR_PHKW': '{"margin":{"fing":0.03,"hand":0.03,"fa":0.025},"v_peak":0.45}', 'CR_TP': '2.4', 'DP_JH': '1', 'DP_PH': '1', 'DP_PH2': '1.0'}
E = lambda k, d=None: _D.get(k, d)   # DEV: env overrides (pinned: _D only)
_E = E
_ALL = lambda: _D



TRUNK_J = ("Spine1_flex", "Spine1_lat", "Spine1_rot", "Spine2_flex", "Spine2_lat", "Spine2_rot", "Chest_flex", "Chest_lat", "Chest_rot")

def exit_plan(cc):
    """The hand from just off the door bar round the leaf's free edge to the rest wrist, the trunk back to its start
    posture (rate-capped), ONE armplan path (posture adl) planned from obs: the leaf + bins at their live angle are
    obstacles. XE_VIA = door-frame vias (s, n, dz;...) before the rest goal (default none: the planner routes)."""
    from _lib import armplan as AP
    from _lib import stageplan as SP
    from hoigenbench.skills.kin import Pose
    init = cc.info["init_targets"]
    gi = lambda n: float(init[n] if isinstance(init, dict) else init[cc.cmd.index[n]])
    rest_p, rest_R = cc.blackboard["rest_wrist"]
    goals = []
    if E("XE_VIA"):
        q = HD.door_q(cc); piv = np.asarray(HD.DOOR.piv if hasattr(HD, "DOOR") else (1.181, 0.0, 0.0), float)
        ed = np.array([-math.cos(q), -math.sin(q), 0.0]); no = np.array([math.sin(q), -math.cos(q), 0.0])
        kk = cc.kin; kk.sync(cc.obs["mj_qpos"]); W0 = kk.wrist("R")
        for w_ in E("XE_VIA").split(";"):
            s_, n_, dz_ = (float(v) for v in w_.split(","))
            goals.append(Pose(np.array([piv[0], piv[1], 0.0]) + s_ * ed + n_ * no + np.array([0, 0, float(W0.p[2]) + dz_]),
                              np.asarray(rest_R, float)))
    arm = [n for n in cc.info["actuator_names"] if n.startswith("R_") and not any(f in n for f in ("thumb", "index", "middle", "ring", "little"))]
    qpre = {n: gi(n) for n in arm + list(TRUNK_J)}
    for k_, v_ in (kv.split(":") for kv in E("XE_PRE", "R_shoulder_abd:8,R_elbow_flex:15").split(",")):
        qpre[k_] += math.radians(float(v_))
    goals.append(AP.fk(cc, "R", qpre))   # pre-rest: the start posture, arm a little out (rest itself is in the upper-arm keep-out)
    hk = [n for n in cc.info["actuator_names"] if n.startswith("R_") and any(f in n for f in ("thumb", "index", "middle", "ring", "little"))]
    res = AP.plan_path(cc, "R", goals, hand_q={k: gi(k) for k in hk}, posture="adl", trunk={n: gi(n) for n in TRUNK_J},
                       trunk_rate_dps=float(E("XE_TRATE", "30")), v_peak=float(E("XE_VP", "0.6")),
                       tol_mm=float(E("XE_TOL", "15")), tol_deg=20.0)
    SP.log_plan(cc, "exit", res)
    print(AP.table(res.report, tag="S11fc exit "), flush=True)
    return res

def exit_move(after):
    from _lib import stageplan as SP
    return [SP.Move("exit", "R", plan=exit_plan, after=after, reach_tol=(15.0, 20.0)).steps()[0],
            Step("exit_home", HD.JointHome("R", trunk=False, T=float(E("XE_TH", "1.0"))), lane="R", after="exit")]

def stages(info, ctx):
    """The rebuilt (planned) stages for tools/gate.py."""
    from _lib import stageplan as SP
    return [SP.Stage("EX", [SP.Move("exit", "R", plan=exit_plan, reach_tol=(15.0, 20.0))], physics=True)]

TASK = "produce_to_crisper"
GATE_REST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate_rest.json")

def gate_setup(ctx):
    """gate only: the rest wrist = the official start's frame-0 R hand (as HD.setup records it at build); data in gate_rest.json."""
    import json as _j
    g_ = _j.load(open(GATE_REST))
    ctx.blackboard["rest_wrist"] = (np.asarray(g_["rh_pos"], float), HD.quat_R(np.asarray(g_["rh_quat"], float)))
    it_ = ctx.info["init_targets"]
    it_ = {n: float(it_[n] if isinstance(it_, dict) else it_[i_]) for i_, n in enumerate(ctx.info["actuator_names"])}
    it_.update({n: float(g_["qpos0"][n]) for n in ctx.info["actuator_names"] if n in g_["qpos0"]})
    ctx.info["init_targets"] = it_

def home_move(name, hand_keys, after, T=None, side="R", via=None, kw=None):
    """The arm (and the named hand joints) back to the start posture's wrist pose by ONE armplan path planned from
    obs when the step starts (posture adl, trunk fixed), every scene geom at its live pose as an obstacle (stageplan Move).
    via(ctx) -> [Pose] optional vias before the home goal."""
    from _lib import armplan as AP
    from _lib import stageplan as SP
    def plan(cc):
        init = cc.info["init_targets"]
        gi = lambda n: float(init[n] if isinstance(init, dict) else init[cc.cmd.index[n]])
        arm = [n for n in cc.info["actuator_names"] if n.startswith(side + "_") and n not in hand_keys
               and not any(f in n for f in ("thumb", "index", "middle", "ring", "little"))]
        goal = AP.fk(cc, side, {n: gi(n) for n in arm})
        goals = (list(via(cc)) if via else []) + [goal]
        res = AP.plan_path(cc, side, goals, hand_q={k: gi(k) for k in hand_keys}, posture="adl", trunk="fixed",
                           **(kw or {}))
        SP.log_plan(cc, name, res)
        print(AP.table(res.report, tag=f"S11fc {name} "), flush=True)
        return res
    mv = SP.Move(name, side, plan=plan, T=T, after=after)
    return mv.steps()[0]

def crisper_steps(ctx, steps, last):
    from hoigenbench.skills import button as B
    from _lib import drawer_door as dd
    from _lib import standbend as SB
    from _lib import barhook as BH
    F = lambda k, d: float(E(k, d))
    sp_, kn_ = (float(x) for x in E("CR_BEND", "30,10").split(","))
    bkw = {"spine_split": tuple(float(v) for v in E("CR_SPLIT").split(","))} if E("CR_SPLIT") else {}
    steps.append(Step("bend", SB.Bend(sp_, kn_, F("CR_TB", "2.2"), **bkw), lane="B", after=last)); last = "bend"
    hook = BH.hq({"mcp": F("CR_MCP", "0.45"), "curl": F("CR_CURL", "1.3"), "row": 0.0})
    pf = dd.pad_frame(ctx, "R", hook, point="hook")
    X, YW, ZH = F("CR_X", "0.56"), F("CR_Y", "0.240"), F("CR_Z", "0.935")
    ZP = F("CR_ZP", "1.005")
    d, f = np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])
    P = lambda y, z: dd.pad_pose(pf, np.array([X, y, z]), d, f, 0.0)
    G = ("fridge_crisper_l", "fridge_crisper_l_box")
    guard = {"links": "arm", "f_cap": F("CR_FCAP", "15"), "f_hard": F("CR_FHARD", "45"), "on_block": "done"}
    seq = [("cr_pre", P(YW - 0.035, ZP), F("CR_T1", "2.4"), True, guard),
           ("cr_in", P(YW, ZP), 0.8, False, None),
           ("cr_down", P(YW, ZH), 0.8, False, None),
           ("cr_pull", P(YW - F("CR_PULL", "0.19"), ZH), F("CR_TP", "2.0"), E("CR_PTR", "1") == "1", None)]
    if E("CR_DG"):
        # cr_down stops on the hand's contact force / the stance margin (the hook lands on the front wall's top and
        # pressed ~15 N there, which moved the required COP back: stance lost step_back at 18.8 s with a 0.3 deg different
        # pull); cr_pull then keeps the hand's MEASURED height (its z offset from the commanded cr_down pose)
        fc_, fh_, bs_ = (float(v) for v in E("CR_DG").split(","))
        seq[2] = ("cr_down", seq[2][1], seq[2][2], False, {"links": "hand", "f_cap": fc_, "f_hard": fh_, "on_block": "done",
                                                            "block_s": bs_, "margin_soft": 0.02, "margin_hard": 0.008})
        P_dn, P_pl = seq[2][1], seq[3][1]
        def pull_goal(cc, P_dn=P_dn, P_pl=P_pl):
            kk = cc.kin; kk.sync(cc.obs["mj_qpos"]); W = np.asarray(kk.wrist("R").p, float)
            dz = float(W[2] - P_dn.p[2]) + float(E("CR_PDZ", "0"))
            cc.mark(skill="cr_pull", event="meas_dz", dz_mm=round(1e3 * dz, 1))
            return [Pose(np.asarray(P_pl.p, float) + np.array([0.0, 0.0, dz]), np.asarray(P_pl.R, float))]
        seq[3] = ("cr_pull", pull_goal, seq[3][2], seq[3][3], None)
    from hoigenbench.skills.kin import Pose
    if E("CR_AP"):
        # cr_pre as ONE armplan path (posture adl, trunk fixed = the bent posture, drawer + lip as obstacles): the
        # timed JointReach from the bend swept the index over the crisper lip at 18-39 N (stance lost once at 18.9 s)
        from _lib import armplan as AP
        P_pre = seq[0][1]
        def pre_plan(cc, P_pre=P_pre):
            res = AP.plan_path(cc, "R", [P_pre], hand_q=dict(hook), posture="adl", trunk="fixed", idle=None)
            print(AP.table(res.report, tag="S11u cr_pre "), flush=True)
            h0 = {k: float(cc.cmd.targets[cc.cmd.index[k]]) for k in hook}
            n_ = max(len(res.knots) - 1, 1)
            res.knots = [{**q_, **{k: h0[k] + min(1.0, 2.0 * i_ / n_) * (float(hook[k]) - h0[k]) for k in hook}} for i_, q_ in enumerate(res.knots)]
            return res
        steps.append(Step("cr_pre", AP.path_step("R", pre_plan, name="cr_pre"), lane="R", after=last)); last = "cr_pre"
        seq = seq[1:]
    for nm, pose, T, tr, gd in seq:
        gf = pose if callable(pose) else (lambda p_: (lambda cc: [p_]))(pose)
        skw = {"servo": True} if (E("CR_SV") and nm == "cr_in") else {}   # cr_in servos out its static error
        steps.append(Step(nm, B.JointReach("R", gf, hook, T=T, trunk=tr, grasp=G, guard=gd, **skw),
                          lane="R", after=last)); last = nm
    if E("CR_REL", "1") == "1":
        YO = YW - F("CR_PULL", "0.19")
        steps.append(Step("cr_up", B.JointReach("R", (lambda cc: [P(YO, ZP + 0.01)]), hook, T=0.8, grasp=G), lane="R", after=last)); last = "cr_up"
        # CR_BK / CR_BX / CR_BZ = how far back / sideways / up cr_back takes the hook (the thumb met the fridge
        # front at 180 N when the apple reach started from only 6 cm back)
        PBK = dd.pad_pose(pf, np.array([X + F("CR_BX", "0"), YO - F("CR_BK", "0.06"), ZP + 0.01 + F("CR_BZ", "0")]), d, f, 0.0)
        steps.append(Step("cr_back", B.JointReach("R", (lambda cc: [PBK]), hook, T=F("CR_TBK", "0.8"), grasp=G), lane="R", after=last)); last = "cr_back"
        if E("CR_XF"):
            # carry the hook (fingers still down) left past the cabinet's left wall, in front of the fridge front,
            # before the apple reach turns the fingers forward (they met the wall's front edge at 180 N)
            PXF = dd.pad_pose(pf, np.array([float(v) for v in E("CR_XF").split(",")]), d, f, 0.0)
            steps.append(Step("cr_xf", B.JointReach("R", (lambda cc: [PXF]), hook, T=F("CR_TXF", "1.0"), grasp=G), lane="R", after=last)); last = "cr_xf"
        if not (E("CR_KEEP") and E("CR_NOHOME")):
            if E("CR_PH"):
                # cr_home as ONE armplan path (posture adl, trunk fixed in the bend) to the start arm posture's
                # wrist pose, the door leaf + bins at their live angle as obstacles (the joint-space home swept the hand
                # through the lowest bin's free-edge corner at a ~30 deg door and pushed it to 52 deg)
                import json as _json
                steps.append(home_move("cr_home", hook, after=last, T=(F("CR_TH", "0") or None), kw=_json.loads(E("CR_PHKW", "{}"))))
            else:
                steps.append(Step("cr_home", HD.JointHome("R", trunk=E("CR_HTR", "0") == "1", T=F("CR_TH", "1.8")), lane="R", after=last))
        if E("CR_KEEP"):
            last = ("cr_xf" if E("CR_XF") else "cr_back") if E("CR_NOHOME") else "cr_home"
        else:
            steps.append(Step("unbend", SB.Unbend(F("CR_TU", "2.2")), lane="B", after=("cr_back" if E("CR_PAR") else "cr_home"))); last = "unbend"
    return last


def apple_steps(ctx, steps, last, name, ov=None):
    from _lib import pickplace as PP
    from hoigenbench.skills.kin import Pose
    ov = dict(ov or {})
    E = lambda k, d=None: ov.get(k, _E(k, d))
    F = lambda k, d: float(E(k, d))
    o = ctx.info["constants"]["objects"]
    def goal(c):
        lo = float(o[name]["aabb"][0][2])
        gy = math.radians(F("AP_GYAW", "0"))      # a round item may be set down turned (the hand heading follows)
        Rz = np.array([[math.cos(gy), -math.sin(gy), 0.0], [math.sin(gy), math.cos(gy), 0.0], [0.0, 0.0, 1.0]])
        # YL_<item> = the goal's y as an offset behind the MEASURED crisper lip (the earlier absolute AP_Y assumed a
        # 0.217 m pull; the robust hook pulls ~0.195 and apple2 at that y met the front wall's top)
        yl_ = _E(f"YL_{name}")
        gy_ = float(np.asarray(c.scene.obj("fridge_crisper_l").pos, float)[1]) + float(yl_) if yl_ else F("AP_Y", "0.065")
        return Pose(np.array([F("AP_X", "0.57"), gy_, 0.796 + F("AP_DZ", "0.01") - lo]), Rz @ np.asarray(c.scene.obj(name).R, float))
    def grasp(c):
        if E("AP_CLAW"):
            from _lib import claw as CL
            gs = CL.top_claw(c, name, "R", dz=F("AP_CDZ", "0"), headings=tuple(float(v) for v in E("AP_CHEAD", "0,25,-25,50").split(",")),
                             tilts=tuple(float(v) for v in E("AP_CTILT", "0").split(",")))
            for g in gs:
                g["fingers"] = 4
            return gs
        gs = PP.top_pinches(c, name, depth=F("AP_DEP", "0.04"), across=tuple(E("AP_ACR", "y,x").split(",")), tilts=(0.0,))
        if E("AP_GYW"):
            # ONE pinned candidate: the first top pinch with its pinch axis turned AP_GYW deg about the vertical
            # (plan-time natural-hold search: yaw 30 = no posture flag from the bent stance)
            a_ = math.radians(F("AP_GYW", "0"))
            Rz_ = np.array([[math.cos(a_), -math.sin(a_), 0.0], [math.sin(a_), math.cos(a_), 0.0], [0.0, 0.0, 1.0]])
            gs = [{**gs[0], "u": Rz_ @ np.asarray(gs[0]["u"], float)}]
        for g in gs:
            g["fingers"] = int(E("AP_NF", "2"))
        return gs
    kw = {"hover": F("AP_HOV", "0.10"), "apex": F("AP_APEX", "0.03"), "v_down": F("AP_VD", "0.10"), "pre": 0.12, "open_margin": F("AP_OM", "0.06"),
          "v_close": F("AP_VC", "0.08"), "squeeze_rate": F("AP_SR", "0.03"),
          "grip_load": F("AP_GL", "7.0"), "squeeze_max": F("AP_SQ", "0.02"), "T_carry": F("AP_TC", "1.9"), "retreat": F("AP_RET", "0.07"), "effort": 1.0, "seek": {"trunk": True, "settle_max": 0.6, "n": 2, **({"stop": F("AP_SKSTOP", "0.03")} if E("AP_SKSTOP") else {})}, "T_reach": F("AP_TREACH", "2.0"),
          **({} if E("AP_CLAW") else {"shape": lambda c: PP.PinchShape.of(c, "R", in_range="natural")}),
          "mid_obj": (lambda c: np.asarray(c.scene.obj(name).pos, float)[:2].copy()) if not E("AP_MID") else
                     (lambda c: np.array([float(v) for v in E("AP_MID").split(",")]))}
    def via(c):
        from hoigenbench.skills.reach import Reach
        W0, ob = np.asarray(c.kin.wrist("R").p, float), np.asarray(c.scene.obj(name).pos, float)
        top = float(o[name]["aabb"][1][2])
        hi = np.array([ob[0], ob[1] - F("AP_VY", "0.13"), ob[2] + top + F("AP_VZ", "0.20")])
        if E("AP_VPTS"):
            # back-out points blended into the reach spline (were separate stop-go JointReach steps AP_PRE / AP_PRE2)
            return [np.array([float(v) for v in s_.split(",")]) for s_ in E("AP_VPTS").split(";")] + [hi]
        if W0[2] >= float(c.scene.table_z) + 0.03 or E("AP_VIA") == "2":
            return [hi]
        return [np.array([W0[0] + 0.35 * (ob[0] - W0[0]), min(W0[1], float(Reach._edge_y(c)) - 0.10), float(c.scene.table_z) + 0.14]), hi]
    if E("AP_VIA", "1") in ("1", "2"):
        kw["via"] = via
    if E("AP_SERVO", "1") == "0":
        # no hover servo (its fresh restart IK swung the wrist 37 mm in 0.1 s and shook the head out of the claw)
        kw["servo"] = False
    th = {"at": "both", "upright": True} if E("AP_TH", "1") == "1" else None
    from hoigenbench.skills.reach import commanded as _cmd

    if E("AP_CLAW"):
        from _lib import claw as CL
        _Base = CL.ClawPickPlace
        kw["palm_gap"] = F("AP_PG", "0.004")
        if E("AP_SEEK", "1") != "1":
            kw.pop("seek")
        if E("AP_CAP"):
            import json as _json
            kw["cap"] = _json.loads(E("AP_CAP"))
        if E("AP_SHKW"):
            import json as _json
            kw["shape_kw"] = _json.loads(E("AP_SHKW"))
    elif E("AP_ARM"):
        # the reach (start -> pre -> grasp) as ONE armplan path (posture adl, body + table keep-outs, trunk fixed =
        # the bent posture), planned from the measured state when the step starts (the library's knot-by-knot reach
        # had 4 bad IK knots and drove the hand into the hips 66 N / the table 50-100 N from home)
        import json as _json
        from _lib import apreach as APR
        _Base = APR.APReachPP
        kw["ap_kw"] = _json.loads(E("AP_ARM"))
        kw["ap_dwell"] = F("AP_DWELL", "0.2")
        kw["ap_T_scale"] = F("AP_TS", "1.0")   # stretch the planned reach (tracking lag cut the fridge corner)
    else:
        _Base = PP.PinchPickPlace
    class StallPP(_Base):
        # let go once the held item's base is within AP_REL m of the drawer floor (rubric: a let-go <= 8 cm above
        # where it comes to rest is allowed), even if the descent stalls (thumb base on the drawer's front wall)
        def step(self, ctx):
            if self.phase == "down" and E("AP_REL"):
                zb = float(np.asarray(ctx.scene.obj(name).pos, float)[2])
                if zb <= 0.796 + float(E("AP_REL")):
                    ctx.mark(skill=self.name, event="touch", support_N=-1.0, f=round(self.zd / max(self.hover, 1e-3), 2), zb=round(zb, 3))
                    self.phase, self.t0, self.f_end = "open", ctx.t, self.zd / max(self.hover, 1e-3)
                    self.h_rel = _cmd(ctx, list(self.q_open))
            if self.phase == "retreat" and E("AP_LIFT") and not getattr(self, "_lifted", False):
                # retreat straight up from where the hand let go (the library knot also moves it back, which
                # dragged the drawer out to its 0.30 stop by the thumb on the front wall)
                self._lifted = True
                kk = ctx.kin; kk.sync(ctx.obs["mj_qpos"]); W = kk.wrist(self.side)
                lv = np.array([float(v) for v in E("AP_LIFTV").split(",")]) if E("AP_LIFTV") else np.array([0.0, 0.0, float(E("AP_LIFT"))])
                # AP_LIFTV = a retreat vector (m): up AND back out (a straight lift put the index on the shelf's front edge)
                sol, qn = self._arm_solve(ctx, Pose(np.asarray(W.p, float) + lv, np.asarray(W.R, float).copy()), self.q_open, self.names)
                self.qs = list(self.qs); self.qs[5] = {**self.qs[5], **qn}
                ctx.mark(skill=self.name, event="lift", w=np.round(np.asarray(W.p, float), 3).tolist())
            return super().step(ctx)

    if E("AP_PRE"):
        # back out of the fridge front first (a reach from the drawer straight to the counter met the cabinet's left wall)
        from hoigenbench.skills import button as B
        pre = np.array([float(v) for v in E("AP_PRE").split(",")])
        def pre_goal(cc):
            kk = cc.kin; kk.sync(cc.obs["mj_qpos"]); W = kk.wrist("R")
            return [Pose(pre, np.asarray(W.R, float).copy())]
        steps.append(Step(f"{name}_pre", B.JointReach("R", pre_goal, None, T=F("AP_TPRE", "1.0"), trunk=False), lane="R", after=last)); last = f"{name}_pre"
        if E("AP_PRE2"):
            # second back-out point left of the cabinet's left wall (going straight from the first one to the
            # counter swung the fingers into the wall's front edge, 23-62 N, stance lost)
            pre2 = np.array([float(v) for v in E("AP_PRE2").split(",")])
            def pre2_goal(cc):
                kk = cc.kin; kk.sync(cc.obs["mj_qpos"]); W = kk.wrist("R")
                return [Pose(pre2, np.asarray(W.R, float).copy())]
            steps.append(Step(f"{name}_pre2", B.JointReach("R", pre2_goal, None, T=F("AP_TPRE2", "1.0"), trunk=False), lane="R", after=last)); last = f"{name}_pre2"
    class PlanPP(StallPP):
        # the carry (grasp -> lift -> hover over the goal) as ONE armplan path planned when the close ends, from
        # the MEASURED hold (carry_goals: commanded wrist vs the measured object), held object + body + furniture
        # keep-outs, posture adl, trunk fixed; the set-down posture by the same model (goals_only). The library carry
        # interpolated three IK knots in joint space and swept the upper arm into the chest (77-172 N).
        def start(self, ctx):
            if not (E("AP_PREV") or E("AP_RVIA")) or not E("AP_ARM"):
                return super().start(ctx)
            # the reach = ONE armplan path start -> [AP_RVIA wrist vias] -> pre -> grasp, with the pre pose at
            # AP_PREV (m, from the grasp wrist; default the library's pre along the approach): APReachPP.start otherwise
            import json as _json
            from _lib import armplan as AP
            from _lib import apreach as APR
            if E("AP_CLAW"):
                # the claw (lettuce) by the same planned reach: ClawPickPlace.start builds the claw shape, then
                # PinchPickPlace.start (poses, knots, seek start)
                from _lib import claw as CL
                CL.ClawPickPlace.start(self, ctx)
            else:
                PP.PinchPickPlace.start(self, ctx)
            Wg = self.poses[1]
            self.poses = list(self.poses)
            if E("AP_PREV"):
                self.poses[0] = Pose(np.asarray(Wg.p, float) + np.array([float(v) for v in E("AP_PREV").split(",")]), np.asarray(Wg.R, float))
            vias = [Pose(np.array([float(v) for v in s_.split(",")]), np.asarray(self.poses[0].R, float)) for s_ in E("AP_RVIA", "").split(";") if s_]
            hq = {n: float(v) for n, v in self.q_open.items()}
            kw_ = {"trunk": "fixed", "via_blend_m": 0.04 if vias else 0.0, **self.ap_kw}
            # the path ends at the seek's stop pose when the seek is on (the library's reach does; APReachPP ended at
            # the grasp and the seek then drove 30 mm further down: apple pressed into the counter at 40 N)
            end_ = self.W_st if (self.seek is not None and E("AP_PSTOP", "1") == "1") else self.poses[1]
            def plan_seg(goals_, allow_, q0_=None, tag="APReach "):
                kq = {} if q0_ is None else {"q_start": q0_}
                res_ = AP.plan_path(ctx, self.side, goals_, hand_q=hq, allow=allow_, **kw_, **kq)
                print(AP.table(res_.report, tag=tag), flush=True)
                if E("AP_PRETRY") and not self._goals_ok(res_):
                    # a goal not reached (the pre's LM IK from the commanded start sank into a branch through
                    # the crisper, 236 mm off) -> re-plan from the MEASURED arm posture, then without the posture hinge;
                    # keep the first plan whose goals are all reached, else the one with the smallest worst goal error
                    ctx.kin.sync(ctx.obs["mj_qpos"])
                    qm = {n: float(v) for n, v in ctx.kin.get(list(self.names)).items()}
                    for i_, kx in enumerate(({"q_start": q0_ or qm} if q0_ else {"q_start": qm}, {"q_start": q0_ or qm, "posture": None, "seed": 1})):
                        r2 = AP.plan_path(ctx, self.side, goals_, hand_q=hq, allow=allow_, **{**kw_, **kx})
                        print(AP.table(r2.report, tag=f"{tag}retry{i_} ").splitlines()[0][:200], flush=True)
                        if self._gerr(r2) < self._gerr(res_):
                            res_ = r2
                        if self._goals_ok(res_):
                            break
                return res_
            if E("AP_P2"):
                # two segments: start -> [vias] -> pre with the target apple as an OBSTACLE (one path with
                # allow=apple let the open fingers sweep the apple's top on the way to the pre and knock it 5 cm), then
                # pre -> end with the apple allowed; the knots run as ONE spline (no stop at the pre)
                ra = plan_seg(vias + [self.poses[0]], (), tag="APReach A ")
                rb = plan_seg([end_], (self.obj,), q0_=dict(ra.knots[-1]), tag="APReach B ")
                res = AP.Result(ok=bool(ra.ok and rb.ok), knots=list(ra.knots) + list(rb.knots), T=float(ra.T) + float(rb.T),
                                report=rb.report, goals_q=list(ra.goals_q) + list(rb.goals_q))
            else:
                res = plan_seg(vias + [self.poses[0], end_], (self.obj,))
            ctx.mark(skill=self.name, event="apreach", ok=bool(res.ok), T=round(float(res.T), 2), n=len(res.knots))
            T = float(res.T) * self.ap_T_scale
            f, q_end = APR.joint_path_fn(ctx, self.side, list(self.names), dict(self.q_start), res.knots, T)
            g = lambda tau, f=f: f(tau)
            g.T = T + self.ap_dwell
            self._spl_reach, self.Tr = g, g.T
            self.qs = list(self.qs)
            if end_ is self.poses[1]:
                self.qs[1] = dict(zip(self.names, q_end))
            else:
                self.q_st = dict(zip(self.names, q_end))
            self.t_expected_end = ctx.t + self.Tr + 0.6 + self.Tc + 1.5

        @staticmethod
        def _gerr(res):
            return max([float(g.get("err_mm", 1e9)) for g in res.report.get("goals", [])] or [1e9])
        def _goals_ok(self, res):
            return all(g.get("ok", False) for g in res.report.get("goals", [])) and self._gerr(res) < 3.0
        def step(self, ctx):
            ph0 = self.phase
            r = super().step(ctx)
            if ph0 != "carry" and self.phase == "carry":
                self._plan_carry(ctx)
            return r

        def _plan_carry(self, ctx):
            import json as _json
            from _lib import armplan as AP
            from _lib import apreach as APR
            o_ = ctx.scene.obj(self.obj)
            p0, R0 = np.asarray(o_.pos, float).copy(), np.asarray(o_.R, float).copy()
            G = self.G
            up = np.array([0.0, 0.0, 1.0])
            ops = [(p0 + F("AP_PLIFT", "0.08") * up, R0)]
            for s_ in (E("AP_PMID") or "").split(";"):
                # object-frame vias round the fridge's front-left corner (the straight line from the counter to the
                # crisper runs through the fridge's left wall; the planner's RRT dipped onto the counter and dropped it)
                if s_:
                    ops.append((np.array([float(v) for v in s_.split(",")]), np.asarray(G.R, float)))
            ops.append((np.asarray(G.p, float) + self.hover * up, np.asarray(G.R, float)))
            # the set-down posture AP_PDN m above the goal (the let-go is allowed <= 8 cm above the rest; at the floor the
            # forearm cannot clear the crisper's lip, plan time 30 mm short); StallPP lets go at AP_REL anyway
            ops_dn = [(np.asarray(G.p, float) + F("AP_PDN", "0.04") * up, np.asarray(G.R, float))]
            gl = AP.carry_goals(ctx, self.side, self.obj, ops + ops_dn)
            hq = {n: float(v) for n, v in self.q_grip.items()}
            kw_ = {"posture": "adl", "trunk": "fixed", "idle": None, "via_blend_m": 0.03, **_json.loads(E("AP_PKW", "{}"))}
            res = AP.plan_path(ctx, self.side, gl[:-1], hand_q=hq, held=self.obj, allow=(self.obj,), **kw_)
            print(AP.table(res.report, tag="S11w carry "), flush=True)
            T = float(res.T) * F("AP_PTS", "1.0")
            q0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in self.names}
            f, q_end = APR.joint_path_fn(ctx, self.side, list(self.names), q0, res.knots, T)
            self._spl_carry, self.Tc = f, T
            qh = dict(zip(self.names, q_end))
            # the descent as a PATH from the hover knot (one posture branch: the library's descent blends hover -> down
            # in joint space)
            rd = AP.plan_path(ctx, self.side, [gl[-1]], hand_q=hq, held=self.obj, allow=(self.obj, "fridge_crisper_l_box"),
                              q_start={**res.knots[-1]}, posture="adl", trunk="fixed", idle=None)
            print(AP.table(rd.report, tag="S11w down "), flush=True)
            qd = {n: float(rd.knots[-1][n]) for n in self.names if n in rd.knots[-1]}
            dq_ = max(abs(math.degrees(qd[n] - qh[n])) for n in qd if n in qh)
            self.qs = list(self.qs); self.qs[3] = qh; self.qs[4] = {**self.qs[4], **qd}
            self.q_hov, self.q_down = self.qs[3], self.qs[4]
            g0 = res.report.get("goals", [{}])
            ctx.mark(skill=self.name, event="plan_carry", ok=bool(res.ok), T=round(T, 2), n=len(res.knots),
                     clear_mm=res.report.get("min_clearance_mm"), down_dq_deg=round(dq_, 1), down_err_mm=[round(float(g.get("err_mm", -1)), 1) for g in rd.report.get("goals", [])],
                     err_mm=[round(float(g.get("err_mm", -1)), 1) for g in g0])

    class CartPP(PlanPP):
        # CartPP inherits PlanPP's planned reach (AP_PREV / AP_RVIA + AP_ARM); its carry stays the Cartesian route
        # the carry as a Cartesian route of the wrist (AP_CV = "x,y,z;x,y,z;..." then the planned hover), sampled
        # every AP_CDS m and solved arm-only knot by knot (warm start = the previous knot), wrist attitude held; the
        # knots are blended by overlapped minimum-jerk segments (no stop). Why: the library carry interpolates ONE apex
        # knot in joint space, and its path round the fridge's left wall (7 cm gap) cannot be steered.
        def step(self, ctx):
            ph0 = self.phase
            r = StallPP.step(self, ctx)
            if ph0 != "carry" and self.phase == "carry" and E("AP_CV"):
                self._cart(ctx)
            return r

        def _cart(self, ctx):
            kk = ctx.kin; kk.sync(ctx.obs["mj_qpos"])
            W0 = np.asarray(kk.wrist(self.side).p, float)
            R = np.asarray(self.poses[1].R, float)
            pts = [W0] + [np.array([float(v) for v in s_.split(",")]) for s_ in E("AP_CV").split(";")] + [np.asarray(self.poses[3].p, float)]
            ds = F("AP_CDS", "0.05")
            samp = []
            for a_, b_ in zip(pts[:-1], pts[1:]):
                n_ = max(1, int(math.ceil(np.linalg.norm(b_ - a_) / ds)))
                samp += [a_ + (b_ - a_) * (k_ + 1) / n_ for k_ in range(n_)]
            prev = _cmd(ctx, self.names)
            knots, errs, tips = [prev], [], []
            Rh = np.asarray(self.poses[3].R, float)
            dR = Rh @ R.T
            dyaw = math.atan2(dR[1, 0], dR[0, 0])
            Ls = np.cumsum([np.linalg.norm(b_ - a_) for a_, b_ in zip([W0] + samp[:-1], samp)])
            for k_, p_ in enumerate(samp):
                last_ = k_ == len(samp) - 1
                Rk = R
                if E("AP_CVYAW"):
                    # the hand heading turns with the route (arc-length share, min-jerk), from the grasp's to the hover's
                    u_ = float(Ls[k_] / Ls[-1]); u_ = u_ * u_ * u_ * (10 - 15 * u_ + 6 * u_ * u_)
                    a_ = u_ * dyaw
                    Rk = np.array([[math.cos(a_), -math.sin(a_), 0.0], [math.sin(a_), math.cos(a_), 0.0], [0.0, 0.0, 1.0]]) @ R
                sol, q_ = self._arm_solve(ctx, Pose(p_, Rk), self.q_grip, self.names, base=prev)
                if last_ and E("AP_CVQH", "0") == "1":
                    q_ = self.qs[3]
                knots.append(q_); prev = q_
                errs.append(round(float(sol.pos_err_m) * 1e3, 1))
                kk.set_commanded(q_); ft = np.asarray(kk.fingertips(self.side), float)
                tips.append([round(float(ft[:, 0].min()), 3), round(float(ft[:, 0].max()), 3), round(float(ft[:, 1].max()), 3), round(float(ft[:, 2].min()), 3)])
            kk.sync(ctx.obs["mj_qpos"])
            L_ = [max(float(np.linalg.norm(b_ - a_)), 1e-3) for a_, b_ in zip([W0] + samp[:-1], samp)]
            ov = F("AP_COV", "0.5")
            k_T = self.Tc / (sum(L_) * (1 - ov) + ov * L_[-1])
            timing, t_ = [], 0.0
            for l_ in L_:
                timing.append((t_, k_T * l_)); t_ += (1 - ov) * k_T * l_
            self._spl_carry = self._spline(knots, timing)
            self.qs = list(self.qs); self.qs[3] = knots[-1]; self.q_hov = knots[-1]
            ctx.mark(skill=self.name, event="cart_carry", n=len(samp), err_mm=errs, tips=tips, T=round(self._spl_carry.T, 2), dyaw=round(math.degrees(dyaw), 1),
                     pts=np.round(np.array(pts), 3).tolist())

    if E("AP_GYW"):
        kw["flip"] = False
    sk = (CartPP if E("AP_CV") else PlanPP if E("AP_PLAN") else StallPP)("R", name, grasp, goal, trunk_hold=th, trunk=E("AP_TR", "1") == "1" and th is None, sync=True, timeout_s=20.0, **kw)
    sk.T_open = F("AP_TOPEN", "1.5")
    if E("AP_CLAW") and not hasattr(sk, "ap_kw"):
        # the planned-reach attributes APReachPP sets (the claw has its own base class)
        import json as _json
        sk.ap_kw, sk.ap_dwell, sk.ap_T_scale = _json.loads(E("AP_ARM") or "{}"), F("AP_DWELL", "0.2"), F("AP_TS", "1.0")
    steps.append(Step(f"{name}_pp", sk, lane="R", after=last)); last = f"{name}_pp"
    if E("AP_UPHOME"):
        from hoigenbench.skills import button as B
        from _lib import drawer_door as dd
        from _lib import barhook as BH
        flat = BH.hq({"mcp": 0.1, "curl": 0.15, "row": 0.0})
        pfu = dd.pad_frame(ctx, "R", flat, point="pads")
        PU = dd.pad_pose(pfu, np.array([F("AP_X", "0.57"), F("DP_UY", "0.03"), F("DP_UZ", "1.15")]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0]), 0.0)
        steps.append(Step(f"{name}_up", B.JointReach("R", lambda cc: [PU], flat, T=1.0, trunk=False, grasp=("fridge_crisper_l", "fridge_crisper_l_box", name)), lane="R", after=last)); last = f"{name}_up"
    if not E("P_DRW"):
        steps.append(Step(f"{name}_home", HD.JointHome("R", trunk=E("AP_HTR", "1") == "1", T=1.8), lane="R", after=last)); last = f"{name}_home"
    if E("CR_KEEP") and not E("P_DRW"):
        from _lib import standbend as SB
        steps.append(Step("unbend", SB.Unbend(F("CR_TU", "2.2")), lane="B", after=last)); last = "unbend"
    return last


from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.reach import ArmDriver, body_keep_outs, write


class ExitTime(Skill):
    """Once the door pull's exit path starts (its "path" mark), set hingedoor.T_PATH (read per tick by the exit's
    path_pose; the pull before it is finished by then) so the exit alone gets a new duration."""
    name = "exit_time"
    claims = ()

    def __init__(self, T):
        self.T = float(T)

    def start(self, ctx):
        self.n0 = 0

    def step(self, ctx):
        for m in ctx.log[self.n0:]:
            if m.get("skill") == "wrap_pull" and m.get("event") == "path":
                HD.T_PATH = self.T
                ctx.mark(skill=self.name, event="set", T=self.T)
                return Status.DONE
        self.n0 = len(ctx.log)
        return Status.RUNNING


class CartPath(Skill):
    """Wrist along a door-frame path (doorswing.DoorFramePath built at start from the commanded wrist), per-tick IK."""
    name = "cart_path"

    def __init__(self, side, mk, T, hand_q, trunk=True, timeout_s=12.0, qnom=None):
        self.side, self.mk, self.T, self.hq, self.trunk, self.timeout_s = side, mk, float(T), dict(hand_q), trunk, timeout_s
        self.qnom = qnom
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ())

    def start(self, ctx):
        from _lib import drvsync as DSY
        DSY.sync(ctx, self.side)
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.wrist_cmd, drv.mode = None, None
        drv.to_wrist(ctx, rebase=True)
        drv.keep_out = body_keep_outs(ctx, self.side)
        drv.trunk = self.trunk
        p0, R0 = drv.commanded_wrist(ctx)
        self.t0 = ctx.t
        self._nom = False
        if self.qnom:
            # a nominal arm posture for the per-tick IK (elbow bent, forearm mid-prone): from a post-lettuce start the
            # straight-elbow branch swept the upper arm across the chest round the door's free edge (242 N at 69.8 s)
            drv.q_nom = {k: math.radians(v) for k, v in self.qnom.items()}
            self._nom = True
        self.path = self.mk(ctx, np.asarray(p0, float), np.asarray(R0, float), self.T)
        drv.track = HD._FnTrack(lambda t: self.path.pose(t))
        drv.homing = False
        self.tr = None
        if E("DC_TRK") and self.trunk:
            # the trunk planned at a few knots of the path inside a box (_lib/trunkramp), the arm per tick on it:
            # the free per-tick trunk let the arm wedge on the chest reaching round the door's free edge (150-370 N)
            from _lib import trunkramp as TRK
            r_ = float(E("DC_TRKROT", "20"))
            self.tr = TRK.plan(ctx, self.side, lambda t: self.path.pose(t), ctx.t, ctx.t + getattr(self.path, "T", self.T),
                               limit_deg={"rot": (-r_, r_), "flex": (-5.0, float(E("DC_TRKFLEX", "15")))},
                               rate_deg_s=float(E("DC_TRKRATE", "10")), keep_out=drv.keep_out, dt_knot=float(E("DC_TRKDT", "0.8")),
                               label="dc_trk")
            drv.trunk = False
            ctx.mark(skill=self.name, event="trk", max_err_mm=round(float(getattr(self.tr, "max_err_mm", -1)), 1), binding=str(getattr(self.tr, "binding", ""))[:80])
        ctx.mark(skill=self.name, event="path", pts=np.round(self.path.pts, 3).tolist(), q=round(math.degrees(HD.door_q(ctx)), 1))

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, self.hq)
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        if self.tr is not None:
            self.tr.apply(ctx, drv)
        drv.update(ctx)
        if self.tr is not None:
            self.tr.apply(ctx, drv)
        if int(round(ctx.t / ctx.dt)) % 12 == 0:
            ctx.mark(skill=self.name, event="dbg", q=round(math.degrees(HD.door_q(ctx)), 2), goal=np.round(self.path.pose(ctx.t)[0], 3).tolist(),
                     meas=np.round(np.asarray(ctx.kin.wrist(self.side).p, float), 3).tolist() if False else None)
        if ctx.t - self.t0 >= getattr(self.path, "T", self.T) + 0.2:
            if self._nom:
                drv.q_nom = None
            return Status.DONE
        return Status.RUNNING


class SegTimed:
    """A DoorFramePath re-timed per knot segment: segment k (knot k -> k+1, arc fractions from the spline's
    samples) gets its own duration D[k]; the segments are overlapped minimum-jerk moves (start of k+1 = start of k +
    (1 - ov) D[k]), so the hand never stops, the wedge exit can be quick and the pass beside the body slow (one
    minimum jerk over the whole path put its peak speed exactly in that pass)."""

    def __init__(self, base, D, ov):
        from hoigenbench.skills import motion as M_
        self.b, self.M = base, M_
        n = len(base.pts) - 1
        D = (list(D) + [D[-1]] * n)[:n]
        idx = [min(40 * k, len(base.Ln) - 1) for k in range(n + 1)]
        self.L = [float(base.Ln[i]) for i in idx]; self.L[-1] = 1.0
        self.D, self.tau = D, []
        t_ = 0.0
        for d_ in D:
            self.tau.append(t_); t_ += (1 - ov) * d_
        self.T = self.tau[-1] + D[-1]
        self.t0, self.pts = base.t0, base.pts
        base.T = self.T

    def share(self, t):
        return min(1.0, max(0.0, (t - self.t0) / self.T))

    def pose(self, t):
        tt = t - self.t0
        u = self.L[0] + sum((self.L[k + 1] - self.L[k]) * self.M.minjerk(min(1.0, max(0.0, (tt - self.tau[k]) / self.D[k])))
                            for k in range(len(self.D)))
        b = self.b
        p = np.array([np.interp(u, b.Ln, b.S[:, k]) for k in range(3)])
        return p, b.slerp([min(1.0, b.rot_k * u)]).as_matrix()[0]


def door_close_steps(ctx, steps, last):
    from _lib import doorswing as DS
    F = lambda k, d: float(E(k, d))
    door = DS.Door.of(ctx, "fridge_door")
    rest_p, rest_R = ctx.blackboard["rest_wrist"]
    hq0 = {}
    S, ZE = F("DC_S", "0.88"), F("DC_Z", "1.10")
    def mk_in(cc, p0, R0, T):
        q = HD.door_q(cc)
        wps = [(S - 0.04, -0.14, ZE - 0.08), (S, -0.02, ZE - 0.03), (S, F("DC_NO", "0.16"), ZE)]
        if E("DC_W0"):
            # a world-frame first waypoint (the hand back toward the body before it heads for the free edge)
            w0 = np.array([float(v) for v in E("DC_W0").split(",")])
            wps = [door.sn(w0, q) + (float(w0[2]),)] + wps
        if E("DC_WW"):
            # world-frame vias first (x, y, z; ";"-separated): out of the leaf-cabinet wedge down and back past the
            # hip (the earlier dp_back2 -> rest route) as one blended path, then round the free edge
            wps = [door.sn(np.array([float(v) for v in w_.split(",")]), q) + (float(w_.split(",")[2]),) for w_ in E("DC_WW").split(";")] + wps
        if E("DC_WS"):
            # door-frame waypoints first (s, n, z; ";"-separated): from the post-push pose (hand between the leaf
            # and the cabinet) the old first segment ran the fingers into the door bins and swung the door to 120 deg
            wps = [tuple(float(v) for v in w_.split(",")) for w_ in E("DC_WS").split(";")] + wps
        path = DS.DoorFramePath(door, q, p0, R0, wps, door.world(F("DC_SE", "0.81"), F("DC_NE", "0.13"), ZE, q), rest_R, T=T, t0=cc.t)
        if E("DC_SEGT"):
            path = SegTimed(path, [float(v) for v in E("DC_SEGT").split(",")], F("DC_SOV", "0.4"))
        return path
    def mk_close(cc, p0, R0, T):
        q = HD.door_q(cc)
        wps = [] if not E("DC_MID") else [tuple(float(v) for v in E("DC_MID").split(","))]
        return DS.DoorFramePath(door, q, p0, R0, wps, rest_p, rest_R, T=T, t0=cc.t)
    # DC_PAR: start dc_in right after dp_back, alongside the unbend, its per-tick IK arm-only (DC_TR0) so the hand
    # follows the world path while the trunk rises (a joint-space hold during the unbend swung the fingers into the
    # right crisper)
    aft = "dp_back" if E("DC_PAR") else last
    if E("DC_DLY"):
        # start dc_in DC_DLY s after dp_back, i.e. during the unbend's last part (the unbend has no expected end,
        # so overlap_s cannot be used)
        steps.append(Step("dc_wait", HD.Rest(F("DC_DLY", "1.5")), lane="R", after="dp_back")); aft = "dc_wait"
    qn_ = {k_: float(v_) for k_, v_ in (kv.split(":") for kv in E("DC_QNOM").split(","))} if E("DC_QNOM") else None
    steps.append(Step("dc_in", CartPath("R", mk_in, F("DC_T1", "3.2"), hq0, trunk=E("DC_TR0") != "1", qnom=qn_), lane="R",
                      after=aft)); last = "dc_in"
    steps.append(Step("dc_close", CartPath("R", mk_close, F("DC_T2", "3.6"), hq0, trunk=E("DC_TR0") != "1"), lane="R", after=last)); last = "dc_close"
    if E("DP_NOUNB"):
        from _lib import standbend as SB
        steps.append(Step("dunbend", SB.Unbend(F("DP_TU", "2.2")), lane="B", after=last)); last = "dunbend"
    return last


class PlanJP(Skill):
    """ONE armplan path planned from the MEASURED state when the step starts (goals_fn(ctx) -> [Pose]; posture adl,
    trunk fixed, body + furniture keep-outs, hand shape hq, allow = what the hand may touch), run as FH.JointPath (no
    stop at a via); the progress is gated by the arm's contact force on furniture (f_cap -> f_hard N: slows, holds).
    settle: a closed-loop corrective sub-movement at the end (AP.settle_goal + a short fixed-trunk plan) when the
    measured wrist is > settle_tol m off the last goal."""
    name = "plan_jp"

    def __init__(self, side, goals_fn, hq, allow=(), kw=None, T_scale=1.0, f_cap=15.0, f_hard=45.0, settle=0.0, name=None):
        self.side, self.goals_fn, self.hq, self.allow = side, goals_fn, dict(hq or {}), tuple(allow)
        self.kw, self.T_scale, self.f_cap, self.f_hard, self.settle = dict(kw or {}), float(T_scale), f_cap, f_hard, float(settle)
        if name:
            self.name = name
        self.timeout_s = 20.0

    def _gate(self, ctx):
        pre = ("Right" if self.side == "R" else "Left")
        F_ = 0.0
        for c in ctx.obs["contacts"]:
            for a_, b_ in ((c["a"], c["b"]), (c["b"], c["a"])):
                if str(a_).startswith(pre) and (str(b_).startswith("fridge") or b_ == "table") and b_ not in self.allow:
                    F_ += float(c["force"])
        return 1.0 if F_ <= self.f_cap else max(0.0, (self.f_hard - F_) / (self.f_hard - self.f_cap))

    def _plan(self, ctx, goals, kw2=None):
        from _lib import armplan as AP
        kw_ = {"posture": "adl", "trunk": "fixed", "idle": None, **self.kw, **(kw2 or {})}
        res = AP.plan_path(ctx, self.side, goals, hand_q=self.hq, allow=self.allow, **kw_)
        print(AP.table(res.report, tag=f"{self.name} "), flush=True)
        ctx.mark(skill=self.name, event="plan", ok=bool(res.ok), T=round(float(res.T), 2), n=len(res.knots),
                 err_mm=[round(float(g.get("err_mm", -1)), 1) for g in res.report.get("goals", [])],
                 clear_mm=res.report.get("min_clearance_mm"))
        return res

    def start(self, ctx):
        from _lib import finehand as FH
        self.goals = self.goals_fn(ctx)
        res = self._plan(ctx, self.goals)
        kn = [dict(self.hq, **k) for k in res.knots]
        self.jp = FH.JointPath(self.side, kn, float(res.T) * self.T_scale, gate=self._gate, hold_s=0.1, name=self.name)
        self.jp.start(ctx)
        self.phase = "path"
        self.t_expected_end = self.jp.t_expected_end + (0.6 if self.settle else 0.0)

    def step(self, ctx):
        st = self.jp.step(ctx)
        if st != Status.DONE:
            return st
        if self.phase == "path" and self.settle:
            from _lib import armplan as AP
            from _lib import finehand as FH
            kk = ctx.kin; kk.sync(ctx.obs["mj_qpos"])
            e = float(np.linalg.norm(np.asarray(kk.wrist(self.side).p, float) - np.asarray(self.goals[-1].p, float)))
            ctx.mark(skill=self.name, event="end_err", err_mm=round(e * 1e3, 1))
            self.phase = "settle"
            if e > self.settle:
                g2 = AP.settle_goal(ctx, self.side, self.goals[-1])
                res = self._plan(ctx, [g2], {"posture": "adl"})
                self.jp = FH.JointPath(self.side, [dict(self.hq, **k) for k in res.knots], max(0.4, float(res.T)), gate=self._gate,
                                       hold_s=0.1, name=self.name + "_settle")
                self.jp.start(ctx)
                return Status.RUNNING
        if self.phase in ("path", "settle"):
            kk = ctx.kin; kk.sync(ctx.obs["mj_qpos"])
            e = float(np.linalg.norm(np.asarray(kk.wrist(self.side).p, float) - np.asarray(self.goals[-1].p, float)))
            ctx.mark(skill=self.name, event="done_err", err_mm=round(e * 1e3, 1))
            self.phase = "done"
        return Status.DONE


def drawer_push_steps(ctx, steps, last):
    from hoigenbench.skills import button as B
    from _lib import drawer_door as dd
    from _lib import standbend as SB
    from _lib import barhook as BH
    F = lambda k, d: float(E(k, d))
    sp_, kn_ = (float(x) for x in E("CR_BEND", "40,15").split(","))
    keep = bool(E("CR_KEEP")) and bool(E("P_AP"))
    if not keep:
        steps.append(Step("dbend", SB.Bend(sp_, kn_, 2.2, key="dbend"), lane="B", after=last)); last = "dbend"
    flat = BH.hq({"mcp": 0.1, "curl": 0.15, "row": 0.0})
    pf = dd.pad_frame(ctx, "R", flat, point="pads")
    X, Z = F("DP_X", "0.60"), F("DP_Z", "0.90")
    d, f = np.array([0.0, 1.0, 0.0]), np.array([float(v) for v in E("DP_F", "0,0,-1").split(",")])
    P = lambda y: dd.pad_pose(pf, np.array([X, y, Z]), d, f, 0.0)
    G = ("fridge_crisper_l", "fridge_crisper_l_box")
    yf = lambda cc: 0.226 - float(cc.obs["extra"].get("fridge_crisper_l_q", 0.0))
    guard = {"links": "arm", "f_cap": 15.0, "f_hard": 45.0, "on_block": "done"}
    if E("DP_UP"):
        PU = dd.pad_pose(pf, np.array([X, F("DP_UY", "0.03"), F("DP_UZ", "1.15")]), d, f, 0.0)
        steps.append(Step("dp_up", B.JointReach("R", lambda cc: [PU], flat, T=1.0, trunk=False, grasp=G), lane="R", after=last)); last = "dp_up"
    if E("DP_PLAN"):
        # the approach (via + pre) as ONE planned path (posture adl, trunk fixed in the bend, crisper allowed),
        # plan time: no R posture flag, sup -46 (the JointReach pair: sup -80); DP_PLAN = "via" keeps the via
        import json as _json
        PV = lambda y: dd.pad_pose(pf, np.array([X, y, F("DP_VZ", "1.07")]), d, f, 0.0)
        gf = (lambda cc: [PV(yf(cc) - 0.07), P(yf(cc) - 0.04)]) if E("DP_PLAN") == "via" else (lambda cc: [P(yf(cc) - 0.04)])
        al_ = G if E("DP_ALLOW") is None else tuple(x for x in E("DP_ALLOW").split(",") if x)
        steps.append(Step("dp_appr", PlanJP("R", gf, flat, allow=al_, kw=_json.loads(E("DP_PKW", "{}")), T_scale=F("DP_PTS", "1.0"),
                                           settle=F("DP_SETTLE", "0")), lane="R", after=last)); last = "dp_appr"
    elif E("DP_VIA", "1") == "1":
        PV = lambda y: dd.pad_pose(pf, np.array([X, y, F("DP_VZ", "1.07")]), d, f, 0.0)
        steps.append(Step("dp_via", B.JointReach("R", lambda cc: [PV(yf(cc) - 0.07)], flat, T=F("DP_TV", "1.2"), trunk=False, grasp=G, guard=guard), lane="R", after=last)); last = "dp_via"
    if not E("DP_PLAN"):
        steps.append(Step("dp_pre", B.JointReach("R", lambda cc: [P(yf(cc) - 0.04)], flat, T=F("DP_TP", "2.2"), trunk=E("DP_PTR", "1") == "1", grasp=G, guard=guard), lane="R", after=last)); last = "dp_pre"
    steps.append(Step("dp_push", B.JointReach("R", lambda cc: [P(0.226 + F("DP_OVER", "0.005"))], flat, T=F("DP_T", "2.2"), trunk=E("DP_PUTR", "1") == "1", grasp=G), lane="R", after=last)); last = "dp_push"
    if E("DP_NOHOME"):
        # back off the drawer front and up (the old back + arm-only home in the bend swept the fingers into the
        # fridge front and the hand onto the thigh), then unbend with the arm held; the door close follows
        PB = dd.pad_pose(pf, np.array([X, 0.226 - F("DP_BY", "0.10"), Z + F("DP_BUP", "0.10")]), d, f, 0.0)
        steps.append(Step("dp_back", B.JointReach("R", lambda cc: [PB], flat, T=F("DP_TB", "1.0"), grasp=G), lane="R", after=last)); last = "dp_back"
        if E("DP_B2"):
            b2 = [float(v) for v in E("DP_B2").split(",")]
            PB2 = dd.pad_pose(pf, np.array(b2), d, f, 0.0)
            steps.append(Step("dp_back2", B.JointReach("R", lambda cc: [PB2], flat, T=F("DP_TB2", "1.2"), grasp=G), lane="R", after=last)); last = "dp_back2"
        if E("DP_NOUNB"):
            # stay bent for the door close (the unbend follows dc_close, door_close_steps): saves the 2.5 s unbend
            # before dc_in, and the bent trunk keeps the chest out of the hand's way round the door's free edge
            return last
        # DP_UNOV: start the unbend with dp_back2 (after dp_back) instead of after it (saves ~1.3 s)
        steps.append(Step("dunbend", SB.Unbend(F("DP_TU", "2.2"), **({} if keep else {"key": "dbend"})), lane="B",
                          after=(E("DP_UNAFTER") or ("dp_back" if E("DP_UNOV") and E("DP_B2") else last)), overlap_s=F("DP_UNOS", "0.0"))); last = "dunbend"
        if E("DP_PH"):
            # a PLANNED home after the push (armplan from the measured state to the t-0 rest wrist, posture adl,
            # trunk fixed, every fridge geom incl. the door leaf a keep-out): DP_JH's joint-space home swung the hand
            # into the open leaf (224 N, door flung to 119 deg)
            import json as _json
            from hoigenbench.skills.kin import Pose as _Pose
            steps.append(Step("dp_home2", PlanJP("R", lambda cc: [_Pose(np.asarray(cc.blackboard["rest_wrist"][0], float), np.asarray(cc.blackboard["rest_wrist"][1], float))],
                                                 flat, allow=(), kw=_json.loads(E("DP_PHKW", "{}")), T_scale=F("DP_PHTS", "1.0"),
                                                 settle=F("DP_PHSET", "0"), name="dp_phome"), lane="R", after=last)); last = "dp_home2"
            if E("DP_PH2"):
                # the planned home ends ~0.1 m off the rest wrist (plan infeasible); a short joint-space home
                # from there to the exact t-0 posture (a small move, clear of the leaf), so the close starts as before
                steps.append(Step("dp_home3", HD.JointHome("R", trunk=False, T=F("DP_PH2", "1.0")), lane="R", after=last)); last = "dp_home3"
        elif E("DP_JH"):
            from _lib import jointhome as JH
            rv = tuple(float(v) for v in E("DP_JHR", "0,-1,0").split(","))
            steps.append(Step("dp_home2", JH.JointHome("R", T=F("DP_TH2", "1.6"), retreat=rv, retreat_m=F("DP_JHM", "0.18"), retreat_T=F("DP_JHT", "0.6"),
                                                       scene=("fridge", "fridge_crisper_l_box", "fridge_crisper_l", "fridge_door_leaf")), lane="R", after=last)); last = "dp_home2"
        elif E("DP_HOME2"):
            steps.append(Step("dp_home2", HD.JointHome("R", trunk=False, T=F("DP_TH2", "1.8")), lane="R", after=last, overlap_s=F("DP_HOV", "0.0"))); last = "dp_home2"
        return last
    steps.append(Step("dp_back", B.JointReach("R", lambda cc: [P(0.226 - 0.08)], flat, T=0.9, grasp=G), lane="R", after=last)); last = "dp_back"
    steps.append(Step("dp_home", HD.JointHome("R", trunk=False, T=1.8), lane="R", after=last))
    steps.append(Step("dunbend", SB.Unbend(2.2, **({} if keep else {"key": "dbend"})), lane="B", after="dp_home")); last = "dunbend"
    return last


from hoigenbench.skills.context import Skill as _Skill


class TStiff(_Skill):
    """Trunk co-contraction for the door pull: the trunk stiffness channel ramps 1.0 -> S (min jerk, R s) from t0,
    holds, and ramps back to 1.0 from t1 (episode time). Claims nothing (the stiffness buffer persists between ticks)."""
    name = "tstiff"

    def __init__(self, S, t0, t1, R):
        self.S, self.t0, self.t1, self.R = float(S), float(t0), float(t1), float(R)
        self.claims, self.timeout_s = (), self.t1 + self.R + 5.0

    def start(self, ctx):
        pass

    def step(self, ctx):
        from hoigenbench.skills import motion as M
        from hoigenbench.skills.context import Status
        t = ctx.t
        u = M.minjerk(min(1.0, max(0.0, (t - self.t0) / self.R))) * (1.0 - M.minjerk(min(1.0, max(0.0, (t - self.t1) / self.R))))
        ctx.cmd.stiff("trunk", 1.0 + (self.S - 1.0) * u)
        return Status.DONE if t >= self.t1 + self.R else Status.RUNNING


class Settle(_Skill):
    """Wait (claims nothing) until the stance margin has stayed >= mg for 0.3 s (after tmin), at most tmax s, so the
    next stage starts from a settled body whatever the previous stage's transient left."""
    name = "settle"
    claims = ()

    def __init__(self, tmin, tmax, mg):
        self.tmin, self.tmax, self.mg = float(tmin), float(tmax), float(mg)
        self.timeout_s = self.tmax + 1.0

    def start(self, ctx):
        self.t0, self.ok0 = ctx.t, None

    def step(self, ctx):
        from hoigenbench.skills.hinge import stance_margin
        m = stance_margin(ctx)
        u = ctx.t - self.t0
        if m is not None and m >= self.mg:
            self.ok0 = ctx.t if self.ok0 is None else self.ok0
        else:
            self.ok0 = None
        if (u >= self.tmin and self.ok0 is not None and ctx.t - self.ok0 >= 0.3) or u >= self.tmax:
            ctx.mark(skill=self.name, event="done", u=round(u, 2), margin=None if m is None else round(1e3 * m, 1))
            return Status.DONE
        return Status.RUNNING


class TLimBack(_Skill):
    """Put the door pull's per-solve trunk caps back to the tuned (3, 25, 3) once the pull is over (later stages'
    solves read kin.solve_defaults)."""
    name = "tlim_back"
    claims, timeout_s = (), 2.0

    def __init__(self, lim, t_at=0.0):
        self.lim, self.t_at = dict(lim), float(t_at)
        self.timeout_s = self.t_at + 2.0

    def start(self, ctx):
        pass

    def step(self, ctx):
        from hoigenbench.skills.context import Status
        if ctx.t < self.t_at:
            return Status.RUNNING
        ctx.kin.solve_defaults["trunk_limit_deg"] = dict(self.lim)
        HD.TRUNK_LIM.update(self.lim)
        return Status.DONE


def _late(ctx, steps, last, st_):
    """The late stages by name: let (the lettuce by the apple chain: A1_ then LT_ override AP_), drw, dc, home."""
    if st_ == "let":
        ov = {"AP_" + k[3:]: v for k, v in _ALL().items() if k.startswith("A1_")}
        ov.update({"AP_" + k[3:]: v for k, v in _ALL().items() if k.startswith("LT_")})
        return apple_steps(ctx, steps, last, "lettuce", ov)
    if st_ == "drw":
        return drawer_push_steps(ctx, steps, last)
    if st_ == "dc":
        return door_close_steps(ctx, steps, last)
    if st_ == "home":
        # H2_TRK: the trunk home too (a dev run ended with the trunk at rot -18 / lat 11 from the door close, L hand 93 mm off)
        steps.append(Step("R_home2", HD.JointHome("R", trunk=E("H2_TRK") == "1", T=float(E("H2_T", "1.8"))), lane="R", after=last,
                          overlap_s=float(E("H2_OV", "0.0")))); return "R_home2"
    raise ValueError(st_)


class Policy(PlanPolicy):
    def build(self, info, ctx):
        HD.AZ = float(E("P_AZ", "-40")); HD.TILT = float(E("P_TILT", "45")); HD.QB0 = float(E("P_QB0", "1")); HD.QB1 = float(E("P_QB1", "6"))
        HD.PATH = E("P_PATH", "0") == "1"
        HD.RADIAL_FREE = E('P_RF', '0') == '1'
        for k_, v_ in {'LOAD_LEAN_K': 0.7, 'RATE': 18.0}.items():
            setattr(HD, k_, v_)
        HD.TRUNK_LATE = True
        HD.T_PATH = float(E("P_TPATH", "3.6"))
        if E("P_HUPD"):
            # the exit path waits this long after the fingers start to open (0: the hand left the bar with the
            # fingers still on it)
            HD.HU_PDELAY = float(E("P_HUPD"))
        HD.ROT_K = 4.0
        if E("P_TROT"): HD.TRUNK_LIM["rot"] = float(E("P_TROT"))
        _TLIM0 = dict(HD.TRUNK_LIM)
        if E("P_TLIM"):
            # per-solve trunk step caps (deg per 60 Hz tick: kin's trunk_limit_deg is relative to the warm start,
            # so it is a rate cap); the 3 deg flex default let the pull's breakaway flex the trunk at 174 deg/s
            HD.TRUNK_LIM.update(dict(zip(("flex", "rot", "lat"), (float(v) for v in E("P_TLIM").split(",")))))
        if E("P_EXIT"):
            def exit_fn(cc, pull, W, s0, n0, p0):
                z0 = float(p0[2]); S = float(E("EX_S", "0.86")); NO = float(E("EX_NO", "0.04"))
                # EX_Z: the four waypoints' drops below the bar (default 0, 4, 10, 16 cm): dropped lower, the arm hangs
                # more and the shoulder leaves its extension stop (upper arm on the chest 157 N at 9.83 s)
                z1, z2, z3, z4 = (float(v) for v in E("EX_Z", "0,0.04,0.10,0.16").split(","))
                return [W(s0 + 0.01, n0 + NO, z0 - z1), W(S, n0 + NO, z0 - z2), W(S, -0.02, z0 - z3),
                        W(S - 0.04, float(E("EX_NI", "-0.14")), z0 - z4), np.asarray(pull.rest[0], float)]
            HD.EXIT_FN = exit_fn
        if E("P_XEXIT"):
            # the door-frame exit ends just off the bar (first waypoint only, HD.T_PATH = XE_TP); the trunk box
            # does not shrink in it; the way round the free edge to rest is a planned stage (exit_move, after R_pull)
            NO_ = float(E("EX_NO", "0.04")); DZ_ = float(E("XE_DZ", "0.0"))
            def _xexit(cc, pull, W, s0, n0, p0):
                z0 = float(p0[2]); S_ = float(E("EX_S", "0.86"))
                # the earlier version's first three exit waypoints: off the bar, past the free edge, round it to the leaf's inner side
                return [W(s0 + 0.01, n0 + NO_, z0), W(S_, n0 + NO_, z0 - 0.04), W(S_, float(E("XE_N3", "-0.02")), z0 - 0.10)]
            HD.EXIT_FN = _xexit
            HD.T_PATH = float(E("XE_TP", "0.8")); HD.U_TRUNK = 1.01
        if E("D_SPIN"):
            # the wrap's palm azimuth turns about the bar by D_SPIN[0] deg as the door goes D_SPIN[1] -> D_SPIN[2] deg
            # (plan-time posture layer: a fixed world azimuth flexes the wrist 54-75 deg at 40-47 deg door; turned -30..-45
            # about the bar the same grasp is inside the ADL windows)
            from hoigenbench.skills import motion as _M
            _sa, _s0, _s1 = (float(v) for v in E("D_SPIN").split(","))
            _ga0 = HD.grip_angles
            def _ga(q, _ga0=_ga0):
                az, tl = _ga0(q)
                u = _M.minjerk(min(1.0, max(0.0, (math.degrees(q) - _s0) / max(_s1 - _s0, 1e-6))))
                return az + u * _sa, tl
            HD.grip_angles = _ga
        if E("D_BARH"):
            HD.BAR_H = float(E("D_BARH"))
        HD.configure(q_pull_deg=float(E("P_PULL", "18")))
        HD.setup(ctx)
        if E("DEV_STAGES"):
            # DEV ONLY: build the named late stages from a snapshot; trunk caps as after TLimBack,
            # rest wrist = the official start's (frame 0)
            _qR = HD.quat_R
            HD.TRUNK_LIM.clear(); HD.TRUNK_LIM.update(_TLIM0)
            v_ = [float(x) for x in E("DEV_REST").split(",")]
            ctx.blackboard["rest_wrist"] = (np.array(v_[:3]), _qR(np.array(v_[3:])))
            steps, last = [], None
            for st_ in E("DEV_STAGES").split(","):
                last = _late(ctx, steps, last, st_)
            return Plan(*(steps + [Step("rest", HD.Rest(float(E("P_REST", "1.5"))), lane="watch", after=last)]))
        steps, last = HD.open_steps(ctx, "R", q_wide_deg=None, trunk=E("P_TRUNK", "0") == "1", pull_timeout_s=30.0)
        if E("P_TSTIFF"):
            S_, t0_, t1_, R_ = (float(v) for v in E("P_TSTIFF").split(","))
            steps.append(Step("tstiff", TStiff(S_, t0_, t1_, R_), lane="tstiff"))
        if E("P_TLIM"):
            if E("P_TLIMT"):
                steps.append(Step("tlim_back", TLimBack(_TLIM0, float(E("P_TLIMT"))), lane="tlimb"))
            else:
                steps.append(Step("tlim_back", TLimBack(_TLIM0), lane="tlimb", after=last))
        if E("P_XEXIT"):
            steps += exit_move(after="R_pull"); last = "exit_home"
        if E("P_TROT2"):
            # the exit's trunk-rotation rate cap (P_TROT, from P_TLIMT) ends with the pull: later stages get the
            # tuned caps back (P_TROT2 = flex,rot,lat deg per solve)
            steps.append(Step("tlim_back2", TLimBack(dict(zip(("flex", "rot", "lat"), (float(v) for v in E("P_TROT2").split(","))))),
                              lane="tlimb2", after="R_pull"))
        if E("P_TEXIT"):
            steps.append(Step("exit_time", ExitTime(float(E("P_TEXIT"))), lane="watch2", after="R_reach"))
        TK = {"L_shoulder_flex": float(E("P_TKS", "0.4")), "L_elbow_flex": float(E("P_TKE", "0.5"))}
        if E("P_TUCK"):
            steps.append(Step("L_tuck", HD.ArmTuck("L", TK, T=2.0, delay=float(E("P_TKD", "2.5"))), lane="L", after="R_reach"))
        if E("P_WIDE"):
            more, last = HD.arc_steps(ctx, "R", float(E("P_WIDE")), "inner", after=last, tag="wide", via=E("P_VIA", "1") == "1",
                                      f_set=float(E("P_FSET", "8")), f_max=float(E("P_FMAX", "20")), T=float(E("P_TW", "2.5")))
            steps += more
        if E("P_HOME"):
            steps.append(Step("R_home1", HD.JointHome("R", trunk=True, T=float(E("P_THOME", "1.8"))), lane="R", after=last, overlap_s=0.1)); last = "R_home1"
            steps.append(Step("rest1", HD.Rest(float(E("P_REST1", "1.5"))), lane="watch", after=last)); last = "rest1"
        if E("P_CR"):
            from _lib import drawer_door as dd
            from _lib import standbend as SB
            if E("P_BEND"):
                sp_, kn_ = (float(x) for x in E("P_BEND").split(","))
                steps.append(Step("bend", SB.Bend(sp_, kn_, float(E("P_TB", "2.2"))), lane="B", after=last)); last = "bend"
            more, last = dd.fixture_cycle(ctx, "fridge_crisper_l", "R", float(E("P_CRQ", "0.20")), "cr", after=last, home=E("P_CRH", "1") == "1")
            steps += more
        if E("P_SETTLE"):
            a_ = [float(v) for v in E("P_SETTLE").split(",")]
            steps.append(Step("settle1", Settle(a_[0], a_[1], a_[2] / 1e3), lane="settle", after=last)); last = "settle1"
        if E("P_CR2"):
            last = crisper_steps(ctx, steps, last)
        if E("P_SETTLE2"):
            a_ = [float(v) for v in E("P_SETTLE2").split(",")]
            steps.append(Step("settle2", Settle(a_[0], a_[1], a_[2] / 1e3), lane="settle", after=last)); last = "settle2"
        if E("P_AP"):
            last = apple_steps(ctx, steps, last, E("P_AP"))
        if E("P_AP1"):
            # the second apple by the same chain; A1_<knob> overrides AP_<knob>
            ov = {"AP_" + k[3:]: v for k, v in _ALL().items() if k.startswith("A1_")}
            last = apple_steps(ctx, steps, last, "apple1", ov)
        if E("P_LET"):
            last = _late(ctx, steps, last, "let")
        if E("P_DRW"):
            last = drawer_push_steps(ctx, steps, last)
        if E("P_DC"):
            last = door_close_steps(ctx, steps, last)
        if E("P_HOME2"):
            last = _late(ctx, steps, last, "home")
        if E("P_CLOSE"):
            more, last = HD.bar_close_steps(ctx, "R", after=last, q_end_deg=float(E("P_QEND", "0")), rate_dps=float(E("P_CRATE", "14")), lean=float(E("P_CLEAN", "0")))
            steps += more
        if E("P_TUCK"):
            steps.append(Step("L_untuck", HD.ArmTuck("L", {k: -v for k, v in TK.items()}, T=1.5), lane="L", after=last))
        return Plan(*(steps + [Step("rest", HD.Rest(float(E("P_REST", "1.5"))), lane="watch", after=last)]))

def _dump_log(policy, obs, a):
    import json
    d = os.environ.get("HGB_ADL_LOG_DIR")
    if d and policy.ex is not None and (a is None or int(obs["frame"]) % 30 == 0):
        with open(os.path.join(d, "plan_log.json"), "w") as fh:
            json.dump({"t": float(obs["t"]), "steps": policy.ex.summary(), "log": policy.ex.ctx.log}, fh, default=str)
_act = Policy.act
def _act_logged(self, obs):
    a = _act(self, obs); _dump_log(self, obs, a); return a
Policy.act = _act_logged
