"""scrape_scraps reference (2026-11-26; builds on earlier dev stages).
Right hand only, no fork: lid open (toys_in_lidded_bin's tab lift, LID = bin) -> plate pulled to the table edge ->
overhang grasp (set_place_setting's plate stage, ss_*.py) -> lift -> carry over the bin -> tip -> mat -> lid shut -> home."""
import os, sys, math, json, importlib.util, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
for k_, v_ in {"PULL_YT": "0.035", "PULL_DMAX": "0.2", "TH": "0", "FG": "10", "THOPEN_AT": "[0.0, -0.015, 0.050]", "THUMB": "[0.014, -0.015, 0.024]", "PULL_XT": "0.10", "AZ": "-60", "PULL_RT": "0.046", "PULL_DX": "0.03", "PULL_YAW": "125", "PULL_EXTRA": "0.02"}.items():
    os.environ.setdefault(k_, v_)
_sp = importlib.util.spec_from_file_location("tlb_plan", HERE.parent / "toys_in_lidded_bin" / "plan.py")
TL = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(TL)
TL.LID = "bin"
from _lib import drawer_door as dd
from hoigenbench.skills.reach import Reach
from _lib import underrim as UR, finehand as FH
import ss_plate_stage as PS, ss_carry_release as CR, ss_pullplate as PP
from hoigenbench.harness.policy import PlanPolicy
from hoigenbench.skills.executor import Plan, Step
from hoigenbench.skills.kin import Pose
from _lib.inhand import slerp as slerpR
E = os.environ.get
J = lambda n, d: json.loads(E(n, d))
SIDE, OBJ = "R", "plate"
STAGES = E("STAGES", "plate").split(",")


def rotv(axis, ang):
    a = np.asarray(axis, float); n = np.linalg.norm(a)
    if n < 1e-12 or abs(ang) < 1e-12:
        return np.eye(3)
    a = a / n; K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def level_R(R):
    z = R[:, 2]; ax = np.cross(z, [0.0, 0.0, 1.0]); s = np.linalg.norm(ax)
    return rotv(ax, math.asin(min(1.0, s))) @ R if s > 1e-9 else R.copy()


def _init_seed(ctx):
    it = ctx.info["init_targets"]
    if not isinstance(it, dict):
        it = {n: float(it[i]) for n, i in ctx.cmd.index.items()}
    return {n: float(v) for n, v in it.items() if n.startswith(f"{SIDE}_") or n.startswith(("Spine", "Chest"))}


def _cur_seed(ctx):
    return {n: float(ctx.cmd.targets[i]) for n, i in ctx.cmd.index.items() if n.startswith(f"{SIDE}_") or n.startswith(("Spine", "Chest"))}


def plate_knots(ctx, targets, tag):
    """targets: [(name, centre xyz, R)] plate poses -> arm(+trunk) knots, wrist = T o inv(P_now) o W_cmd."""
    k = ctx.kin
    ko = FH.keep_outs(ctx, SIDE, finger_table_m=0.001)
    P = CR.plate_pose(ctx)
    k.sync(ctx.obs["mj_qpos"]); k._fk(); Wm = k.wrist(SIDE)
    k.set_commanded(ctx.cmd.targets); k._fk(); Wc = k.wrist(SIDE)
    H = UR.compose(UR.inverse(P), Wm if E("HMEAS", "1") == "1" else Wc)
    ctx.mark(skill="s9gf", event=tag + "_wrist", cmd_minus_meas_mm=np.round((Wc.p - Wm.p) * 1e3, 1).tolist())
    k.sync(ctx.obs["mj_qpos"])
    names_h = [n for n in ctx.cmd.index if n.startswith(f"{SIDE}_") and n.split("_")[1] in FH.FINGERS]
    hq = FH.commanded(ctx, names_h)
    out, err, seed, wpl = [], {}, None, {}
    for n, c, R in targets:
        Wg = UR.compose(Pose(np.asarray(c, float), R), H)
        s = FH.solve(ctx, SIDE, Wg, hq, ko, seed=(seed if seed is not None else (_init_seed(ctx) if tag == "lift_plan" else _cur_seed(ctx))), iters=200, trunk=True, restarts=None, **CR.ikw(ctx))
        q = FH.arm_q(s, SIDE, hq); err[n] = round(s.pos_err_m * 1e3, 1)
        if seed is not None:
            err[n + "_jump"] = round(max(abs(math.degrees(q[j] - seed[j])) for j in q if j in seed), 0)
        seed = q
        out.append(UR._arm_only(q))
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(q); k._fk()
        wpl[n] = np.round(k.wrist(SIDE).p, 3).tolist() + np.round(Wg.p, 3).tolist() + [round(math.degrees(v), 1) for j, v in q.items() if j.startswith(("Spine", "Chest"))]
        if E("SCAN"):
            wpl[n + "_arm"] = str(PS.cfg.arm_report(ctx, q))
    k.sync(ctx.obs["mj_qpos"])
    ctx.mark(skill="s9gf", event=tag, err=err, c0=np.round(P.p, 3).tolist(), wpl=wpl)
    return out


def lift_knots(ctx):
    P = CR.plate_pose(ctx)
    z = P.R[:, 2]; ax = np.cross(z, [0.0, 0.0, 1.0]); a0 = math.asin(min(1.0, np.linalg.norm(ax)))
    c0 = P.p
    l2 = c0 + np.array(J("LIFT2", "[0.05, 0.03, 0.12]"))
    T = [("L0", c0 + [0, 0, 0.012], rotv(ax, 0.8 * a0) @ P.R), ("L1", c0 + [0, 0, 0.04], rotv(ax, a0) @ P.R), ("L2", l2, rotv(ax, a0) @ P.R)]
    return plate_knots(ctx, T, "lift_plan")


def tip_axis(P):
    """Unit horizontal axis a and tilt a0 (rad) such that rotv(a, a0) @ P.R is level."""
    z = P.R[:, 2]; ax = np.cross(z, [0.0, 0.0, 1.0]); s = np.linalg.norm(ax)
    return (ax / s if s > 1e-6 else np.array([1.0, 0.0, 0.0])), math.asin(min(1.0, s))


RP = 0.129      # plate rim radius (constants: dinner_plate rim)


def edge_pose(Rl, e, th, phi):
    """Plate pose (centre, R) with its LOW rim point at e, tilted th (rad) down toward azimuth phi; Rl = the level plate
    turned about the vertical so that its measured low side points to phi."""
    d = np.array([math.cos(phi), math.sin(phi), 0.0]); tax = np.array([-d[1], d[0], 0.0])     # rotv(tax, th) lowers the d side
    c = np.asarray(e, float) - RP * math.cos(th) * d + np.array([0.0, 0.0, RP * math.sin(th)])
    return c, rotv(tax, th) @ Rl


def tip_knots(ctx):
    """From the MEASURED in-hand plate (it hangs at its pivot tilt a0, low side at azimuth az0): rise so the low rim
    clears the bin's rim, bring the low rim over the opening (EDGE) turned to azimuth PHI, tip about the low rim to TILT."""
    P = CR.plate_pose(ctx)
    ax, a0 = tip_axis(P)
    z = P.R[:, 2]; az0 = math.atan2(z[1], z[0])            # the low side's azimuth now
    Rl0 = rotv(ax, a0) @ P.R
    Z = [0.0, 0.0, 1.0]
    e0 = P.p + RP * math.cos(a0) * np.array([math.cos(az0), math.sin(az0), 0.0]) - [0.0, 0.0, RP * math.sin(a0)]
    def targets(phi_d, edge, tilt_d, t0_d):
        phi = math.radians(phi_d); Rl = rotv(Z, phi - az0) @ Rl0
        if len(edge) == 2:                                   # [k, z]: the low rim k m short of the bin's centre along the tip direction
            edge = [0.34 - edge[0] * math.cos(phi), 0.16 - edge[0] * math.sin(phi), edge[1]]
        t0 = math.radians(t0_d) if t0_d is not None else a0
        e = np.asarray(edge, float)
        em = np.array([e0[0] + 0.3 * (e[0] - e0[0]), e0[1] + 0.3 * (e[1] - e0[1]), e[2] + 0.01])
        T = [("M", *edge_pose(rotv(Z, 0.3 * (phi - az0)) @ Rl0, em, a0 + 0.3 * (t0 - a0), az0 + 0.3 * (phi - az0))), ("C", *edge_pose(Rl, e, t0, phi))]
        n = int(E("NTIP", "2")); tl = math.radians(tilt_d)
        return T + [(f"T{i}", *edge_pose(Rl, e, t0 + (tl - t0) * i / n, phi)) for i in range(1, n + 1)]
    if E("SCAN") == "2":
        for yw in J("SC_YAW", "[0, -40, 40]"):
            for xy in J("SC_XY", "[[0.11, 0.05], [0.18, 0.02], [0.25, -0.02]]"):
                Ry = rotv(Z, math.radians(yw)) @ P.R
                plate_knots(ctx, [(f"z{int(zc * 100)}", np.array([xy[0], xy[1], zc]), Ry) for zc in J("SC_Z", "[0.90, 0.94, 0.98, 1.02]")], f"scan yaw {yw} xy {xy}")
        return [UR._arm_only(_cur_seed(ctx))]
    if E("SCAN"):
        for phi_d in J("SC_PHI", "[0, 20, 40, 60]"):
            for edge in J("SC_EDGE", "[[0.28, 0.10, 0.94], [0.30, 0.13, 0.94], [0.27, 0.14, 0.94]]"):
                for tilt_d in J("SC_TILT", "[45, 55]"):
                    plate_knots(ctx, targets(phi_d, edge, tilt_d, None), f"scan {phi_d} {edge} {tilt_d}")
        return [UR._arm_only(_cur_seed(ctx))]
    t0e = E("TILT0")
    return plate_knots(ctx, targets(float(E("PHI", "20")), J("EDGE", "[0.30, 0.13, 0.94]"), float(E("TILT", "50")), float(t0e) if t0e else None), "tip_plan")


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        cl = (f"{SIDE}_arm", f"{SIDE}_hand", "trunk")
        st = UR.scoop_steps(SIDE, OBJ, PS.plan_fn, F_goal=float(E("FG", "8")), carry=False,
                            T_carry=2.4, hold_s=0.6, T_tilt=float(E("TT", "0.7")), T_scoop=float(E("TS", "0.8")),
                            hand_stiff=float(E("HSTIFF", "1.5")), stiff_arm=None)
        fq = J("FQ", '{}')
        for s in st:
            if s.name.endswith("_ur_thumb"):
                s.skill = PS.GripHold(SIDE, OBJ, PS.plan_fn, "ur", F_goal=float(E("FG", "8")), stiff=float(E("HSTIFF", "1.5")),
                                      dq={f"{SIDE}_{k}": v for k, v in fq.items()})
                s.skill.s_max = float(E("SMAX", "3.0"))
        held = lambda ctx: bool(ctx.blackboard.get("ur_held"))
        st = [s for s in st if not s.name.endswith(("_ur_reach", "_ur_carry", "_ur_open", "_ur_out", "_ur_home"))]
        cur = lambda c: [UR._arm_only(FH.commanded(c, [n for n in c.cmd.index if n.startswith(f"{SIDE}_")]))]
        st += [Step(f"{SIDE}_wait", FH.JointPath(SIDE, cur, T=float(E("TWAIT", "0.8")), hold_s=0.0, claims=(f"{SIDE}_arm",)), lane=SIDE,
                    after=f"{SIDE}_ur_scoop", when=held)]
        st += [Step(f"{SIDE}_lift", FH.JointPath(SIDE, lift_knots, T=float(E("TLIFT", "3.0")), hold_s=0.3,
                                                 claims=(f"{SIDE}_arm", "trunk")), lane=SIDE, after=f"{SIDE}_wait"),
               Step(f"{SIDE}_tip", FH.JointPath(SIDE, tip_knots, T=float(E("TTIP", "4.0")), hold_s=float(E("HOLD_TIP", "2.0")),
                                                claims=(f"{SIDE}_arm", "trunk")), lane=SIDE, after=f"{SIDE}_lift")]
        pf = dd.pad_frame(ctx, "R", TL.LIFT_Q, point="tips")
        lid = [Step("lid_reach", Reach("R", goal=lambda c: TL.lift_goals(c, pf), shape=dd.PadShape(TL.LIFT_Q, pf[1]), size=0.03, obj=TL.LID,
                                       standoff=0.02, T=float(E("LID_RT", "1.6"))), lane="R"),
               Step("lid_open", TL.NomPush("R", TL.LID, math.radians(float(E("LID_DEG", "70"))), lambda c: TL.lid_frame(c)[1][:, 2], TL.LIFT_Q,
                                           T=float(E("LID_OT", "2.0")), parts=(TL.LID,), T_retract=0.6, tol=math.radians(5.0)), lane="R", after="lid_reach", overlap_s=0.1)]
        head = [Step("log", PS.Log(), lane="log"), *lid,
                Step(f"{SIDE}_pull_reach", FH.JointPath(SIDE, PS.pull_reach_knots, T=float(E("TPR", "2.6")), hold_s=0.0, claims=cl,
                                                        stiff={f"{SIDE}_hand": 1.5, f"{SIDE}_arm": 1.3}), lane=SIDE, after="lid_open"),
                Step(f"{SIDE}_pull", PP.PullDrag(claims=cl), lane=SIDE, after=f"{SIDE}_pull_reach"),
                Step(f"{SIDE}_ur_reach", FH.JointPath(SIDE, PS.reach_knots, T=float(E("TR", "2.8")), hold_s=0.2, claims=cl), lane=SIDE,
                     after=f"{SIDE}_pull")]
        return Plan(*head, *st)




FH.dump_log_hook(Policy)
