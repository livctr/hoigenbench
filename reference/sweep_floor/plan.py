"""sweep_floor v15 reference (2026-12-06, task v15): the earlier chain + sw2 handle lean ramped 2 -> -6 deg along the stroke (SF_TH_sw2 "2,-6": the stroke end no longer needs R pronation at its cap), broom-back wall knots leaned 8 deg toward the wall (SF_BACKLEAN) and the broom yawed -25 deg about its handle on the way back (SF_BROT_back). 85.22 (previous versions: 85.21, 84.93)."""
import os as _os
# 2026-12-06 (task v16: debris patch 3 cm toward the pan / 6 cm toward the person): gather strokes shifted with the patch, the go via
# lower, an R elbow comfort zone (>= 35 deg, 7-58.5 s), a third sweep-in stroke sw3 offset toward the right foot; 84.84, E1-E7.
for _k, _v in {'SF_DXY': '(-0.03,-0.06)', 'SF_DXYB': '(-0.03,0.0)', 'SF_GOVY': '-0.06', 'SF_GRT0': '7.0', 'SF_GRT1': '58.5', 'SF_GREL': '35', 'SF_SW3': '1', 'SF_SWL_sw3': '0.25', 'SF_SWD_sw3': '0.0', 'SF_GRT2': '64', 'SF_SWLATA_sw3': '0.07', 'SF_SWLATB_sw3': '0.03', 'SF_SWPHI_sw3': '-10', 'SF_TH_sw3': '2,-4'}.items():
    _os.environ.setdefault(_k, _v)
for _k, _v in {'SF_BACKLEAN': '8', 'SF_BROT_back': '-25', 'SF_AZ': '0', 'SF_BEND': '0', 'SF_LAZ': '315', 'SF_LH': '0.86', 'SF_TRK': '1', 'SF_DBG': '0', 'SF_GR': '5', 'SF_BACK': '-0.006', 'SF_GAM': '30', 'SF_T_go': '5', 'SF_SDT': '0.3', 'SF_LOGN': '1', 'SF_TRKSEG': "('none',)", 'SF_ALPHA': '0.5', 'SF_PSTEP': '0.002', 'SF_FMIN': '0.3', 'SF_FMAX': '1.5', 'SF_SEQ': "[('u1',(0.42,0.13),(0.3,0.01),(0,0),4,None,{'band':(0.15,1.0),'on':('floor','debris')}),('v1',[((0.48,0.07),(-0.71,-0.71),0,0.07)],0,0,3),('u2',(0.48,0.07),(0.37,-0.04),(0,0),4,None,{'band':(0.15,1.0),'on':('floor','debris')}),('v5',[((0.55,-0.12),(-1,0),0,0.07)],0,0,2.5),('sw',(0.0,0.26),(0.0,-0.02),(4,4),6,(0,-1),{'band':(0.15,1.0),'up':0.0,'on':('floor','debris','dustpan')}),('sw2',(0.0,0.2),(0.0,0.0),(4,4),5,(0,-1),{'band':(0.15,1.0),'up':-0.015,'on':('floor','debris','dustpan')})]", 'SF_OVR': '0.03', 'SF_TFLEX': '0', 'SF_V5': '1', 'SF_V6': '1', 'SF_SWFL': '31', 'SF_SWRO': '0', 'SF_SWTT': '6', 'SF_GATE2': '1', 'SF_LALPHA': '0.4', 'SF_LPSTEP': '0.003', 'SF_LFMIN': '2.0', 'SF_SWD': '0.04', 'SF_LPAN': '0', 'SF_NOTRK': "('v5','sw2','sw3')", 'SF_TSCH': "[('T_go','R_up',26,0,4.0),('T_up','R_u2',25,10,3.0)]", 'SF_PAN_AFTER5': 'T_up', 'SF_PILE_LAST': 'u2', 'SF_LTS': '(1.0,)', 'SF_LHS': '(0.84,)', 'SF_LAZS': '(30,)', 'SF_SWL': '0.31', 'SF_GATEDT': '1.0', 'SF_GATEMAX': '4.0', 'SF_REST': '1', 'SF_LSTIFF': '1', 'SF_LGH': '5', 'SF_LCHK': '0', 'SF_LPF': '(0.105,)', 'SF_TAIL': '1', 'SF_SWLATA': '0.0', 'SF_SWLATB': '0.02', 'SF_SWN': "('sw','sw2')", 'SF_SWL_sw2': '0.25', 'SF_SWLATA_sw2': '0.0', 'SF_SWD_sw2': '0.0', 'SF_SWLATB_sw2': '0.0', 'SF_SWD_AFTER': 'R_sw', 'SF_LGAM': '-45', 'SF_LCL': '2', 'SF_LCLR': '0.008', 'SF_RESTZ': '0.0', 'SF_BACKUP': '0.03', 'SF_RAFTER': 'R_back', 'SF_ROUTE': "[('pu',5.0,[(0.19,-0.17,0.05,8,-6.0),(0.15,-0.14,0.22,4,-12.0),('G',-0.16,-0.08,1.18,0.0,-8,90.0)]),('pt',3.0,[('G',-0.16,-0.08,1.18,0.0,0,70.0),('G',-0.16,-0.08,1.2,0.0,10,70.0),('G',-0.16,-0.08,1.23,0.0,20,70.0),('G',-0.16,-0.08,1.23,0.0,30,70.0),('G',-0.16,-0.08,1.21,0.0,40,70.0)]),('pd',1.5,[('G',-0.16,-0.08,1.23,0.0,42.0,70.0)]),('pb',3.0,[('G',-0.16,-0.08,1.23,0.0,30,70.0),('G',-0.16,-0.08,1.23,0.0,20,70.0),('G',-0.16,-0.08,1.2,0.0,10,70.0),('G',-0.16,-0.08,1.18,0.0,0,70.0)]),('pdn',3.0,[(0.15,-0.075,0.25,5,0),(0.19,-0.075,0.04,10,0),(0.195,-0.075,0.001,10,0)])]", 'SF_TB': '(8,16,6,2)', 'SF_SWD_sw3': '0.14', 'SF_SWL_sw3': '0.20', 'SF_RNOREL': '0', 'SF_HRETM_L': '0.08', 'SF_BACKDX': '-0.05', 'SF_HRET_L': 'up', 'SF_LRELT': '1.5', 'SF_TH_sw2': '2,-6', 'SF_LJC': '5', 'SF_LJCW': '5', 'SF_RCOMF': "(3.5,58.5,0.1,{'forearm_pron':(-30.0,62.0),'wrist_flex':(-40.0,45.0)})"}.items():
    _os.environ.setdefault(_k, _v)
if _os.environ.get('SF_SW3', '0') == '1':   # a third sweep-in stroke (per-stroke knobs SF_*_sw3)
    _os.environ['SF_SWN'] = "('sw','sw2','sw3')"; _os.environ['SF_SEQ'] = _os.environ['SF_SEQ'][:-1] + ",('sw3',(0.0,0.2),(0.0,0.0),(4,4),5,(0,-1),{'band':(0.15,1.0),'up':-0.015,'on':('floor','debris','dustpan')})]"

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _lib import pour as PL  # noqa: E402
from _lib import jointpath as JP  # noqa: E402
from _lib import cylwrap as CW  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402

STAGE = os.environ.get("SF_STAGE", "probe")
E = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
RH = 0.012


def _gb(g):
    g = (g,) if isinstance(g, str) else tuple(g)
    return g + ("bin",) if os.environ.get("SF_NOBIN", "0") == "1" else g


def solve(ctx, side, G, hand_q=None, trunk=False, grasp=("broom",), seed=None, **kw):
    k = ctx.kin
    ko = k.default_keep_outs(ctx.scene, side, grasp=_gb(grasp), cross_body=True, mounted="geom", containers="exact")
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(ctx.cmd.targets)
    sol = k.solve(side, G, keep_out=ko, hand_q=hand_q, iters=200, restarts=True, err="final", trunk=trunk, **kw)
    k.sync(ctx.obs["mj_qpos"])
    return sol


class Wait(Skill):
    name = "wait"
    claims = ()

    def __init__(self, T):
        self.T = T

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def probe(ctx):
    k = ctx.kin
    p, R = PL.obj_frame(ctx, "broom")
    u = R[:, 2]
    print("OBJF broom", np.round(p, 3), np.round(u, 3), "lean deg", round(math.degrees(math.acos(u[2])), 2), flush=True)
    for b in ("RightHand", "LeftHand", "RightArm"):
        print("BODY", b, np.round(k.body_pose(b).p, 3))
    rows = []
    for gam in (0.0, 20.0, 40.0, 60.0):
        for ts in (1.0, -1.0):
            try:
                w = CW.CylWrap(ctx, "R", RH, 0.30, gamma=(gam,), thumb_side=ts, palm_az=0.0)
            except Exception as e:  # noqa: BLE001
                print("CW fail", gam, ts, repr(e)[:200]); continue
            rep = {k_: v for k_, v in w.report.items() if k_ not in ("q", "c", "t")}
            print("CW", gam, ts, str(rep)[:700], flush=True)
            for H in (0.85, 0.95, 1.05):
                for az in range(0, 360, 30):
                    Ro = R @ rz(math.radians(az))
                    W = w.wrist_pose(p + u * H, Ro)
                    sol = solve(ctx, "R", W, hand_q=w.q(1.0))
                    rows.append((round(sol.pos_err_true_m * 1e3, 1), round(math.degrees(sol.rot_err_true_rad), 1), round(sol.penetration_m * 1e3, 1), gam, ts, H, az))
    rows.sort(key=lambda r: r[0] + r[1] + 5 * r[2])
    for r in rows[:25]:
        print("PR", r, flush=True)



from _lib import finehand as FH  # noqa: E402
_B = {}
UP = np.array([0.0, 0.0, 1.0])


def asolve(ctx, side, G, hq, seed=None, restarts=None, trunk=False):
    k = ctx.kin
    ko = k.default_keep_outs(ctx.scene, side, grasp=_gb(("broom",)), cross_body=True, mounted="geom", containers="exact")
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets)
    if seed:
        k.set_commanded(seed)
    sol = k.solve(side, G, keep_out=ko, hand_q=hq, iters=200, restarts=(seed is None) if restarts is None else restarts, err="final", trunk=trunk)
    k.sync(ctx.obs["mj_qpos"])
    q = {n: v for n, v in sol.targets.items() if (n.startswith(side + "_") or (trunk and not n.startswith("L_"))) and n not in hq}
    return sol.pos_err_true_m * 1e3 + math.degrees(sol.rot_err_true_rad), 1e3 * sol.penetration_m, q


def upright_frame(p, R, lean_deg=0.0, pull=0.0):
    """Broom frame with the handle `lean_deg` from vertical (toward the wall, +x), head pivot kept; yaw kept."""
    u = R[:, 2]
    tgt = np.array([math.sin(math.radians(lean_deg)), 0.0, math.cos(math.radians(lean_deg))])
    ax = np.cross(u, tgt); s_ = np.linalg.norm(ax)
    if s_ < 1e-9:
        return p, R
    ax /= s_; a = math.asin(min(1.0, s_))
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    Rr = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    return p + np.array([-pull, 0, 0]), Rr @ R


def plan_take(ctx):
    if "w" in _B:
        return _B
    p, R = PL.obj_frame(ctx, "broom"); u = R[:, 2]
    cands = [(E("SF_GAM", 60), E("SF_HR", 0.95), E("SF_AZ", 0))] if "SF_AZ" in os.environ else [(g, H, az) for g in (60.0, 40.0) for H in (0.95, 1.05) for az in (0, 30, 330)]
    best = None
    for gam, H, az in cands:
        w = _B.setdefault(("w", gam), CW.CylWrap(ctx, "R", RH, 0.30, gamma=(gam,), thumb_side=E("SF_RTS", -1.0), palm_az=0.0))   # SF_RTS
        Ro = R @ rz(math.radians(az))
        hq = w.q(-1.0)
        Q, Er = [], []
        q = None
        for back in (0.0, 0.03, w.standoff):
            W = w.wrist_pose(p + u * H, Ro, back=back)
            e, pen, q = asolve(ctx, "R", W, hq, seed=q)
            Q.insert(0, {**q, **(hq if back > 0 else w.q(0.0))}); Er.insert(0, (round(e, 1), round(pen, 1)))
        # upright poses with the same in-hand pose
        qs, U = Q[-1], []
        for lean in (4.0, 0.0):
            p2, R2 = upright_frame(p, R, lean)
            W = w.wrist_pose(p2 + R2[:, 2] * H, R2 @ rz(math.radians(az)))
            e, pen, qs = asolve(ctx, "R", W, w.q(1.0), seed=qs)
            U.append(qs); Er.append((round(e, 1), round(pen, 1)))
        sc = max(e_ + 5 * pn for e_, pn in Er)
        print("TAKE cand", gam, H, az, Er, flush=True)
        if best is None or sc < best[0]:
            best = (sc, gam, H, az, w, Q, U)
    sc, gam, H, az, w, Q, U = best
    Wg = w.wrist_pose(p + u * H, R @ rz(math.radians(az)))
    print("TAKE pick", gam, H, az, "wristR cols", np.round(Wg.R, 2).tolist(), "wrist p", np.round(Wg.p, 3), "approach world", np.round(Wg.R @ w.approach_local, 2), flush=True)
    print("TAKE arm q deg", {n: round(math.degrees(v), 0) for n, v in Q[-1].items() if "thumb" not in n and "index" not in n and "middle" not in n and "ring" not in n and "little" not in n}, flush=True)
    print("KEYS", sorted(U[-1].keys()), flush=True)
    _B.update(w=w, Q=Q, U=U, H=H, az=az, gam=gam)
    ctx.mark(skill="plan_take", gam=gam, H=H, az=az, score=round(sc, 1))
    return _B


class Mon(Skill):
    """Logs broom lean, wall / floor / hand contact forces every dt."""
    name = "mon"
    claims = ()

    def __init__(self, dt=0.25):
        self.dt = dt

    def start(self, ctx):
        self.tl = -1e9
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        if ctx.t - self.tl >= self.dt:
            self.tl = ctx.t
            p, R = PL.obj_frame(ctx, "broom")
            ctx.mark(skill="mon", lean=round(math.degrees(math.acos(min(1, R[2, 2]))), 1), ux=round(float(R[0, 2]), 3), uy=round(float(R[1, 2]), 3), p=np.round(p, 3).tolist(),
                     F={k_: round(v, 1) for k_, v in CW.grip_forces(ctx, "R", "broom").items()})
        return Status.RUNNING


def take_steps(ctx):
    S = []
    w = lambda c: plan_take(c)["w"]  # noqa: E731
    S.append(Step("mon", Mon(), lane="M"))
    bend = E("SF_BEND", 0)
    if bend:
        S.append(Step("w0", Wait(0.4), lane="B"))
        S.append(Step("bend", SB.Bend(bend, E("SF_KNEE", 10), E("SF_TB", 2.0)), lane="B", after="w0"))
    S.append(Step("R_reach", FH.JointPath("R", lambda c: plan_take(c)["Q"][:-1], E("SF_TR", 1.8), name="R_reach"), lane="R", **({"after": "bend"} if bend else {})))
    S.append(Step("R_seat", FH.JointPath("R", lambda c: plan_take(c)["Q"][-1:], 0.6, name="R_seat"), lane="R", after="R_reach"))
    S.append(Step("R_grasp", CW.CylGrasp("R", "broom", w, targets=dict(thumb=E("SF_FT", 8), index=4, middle=4, ring=4, little=2)), lane="R", after="R_seat"))
    S.append(Step("R_hold", CW.CylHold("R", "broom"), lane="R_hand", after="R_grasp"))

    def up_knots(c):
        g = c.blackboard["cylwrap"]["broom"]["q"]
        return [{**q, **g} for q in plan_take(c)["U"]]
    S.append(Step("R_up", FH.JointPath("R", up_knots, E("SF_TU", 2.0), name="R_up", claims=("R_arm",)), lane="R", after="R_grasp"))
    S.append(Step("w_up", Wait(E("SF_WU", 3.0)), lane="R", after="R_up"))
    return S



LANES = eval(os.environ.get("SF_LANES", "[((-0.08, 0.36), (0.05, -0.13)), ((0.20, 0.36), (0.05, -0.13))]"))
TH = eval(os.environ.get("SF_TH", "(30.0, 12.0)"))       # handle tilt (deg) at the stroke's start / end
PRESS = E("SF_PRESS", 0.003)


def broom_pose(xy, d, th, dz=0.0, sgn=1.0):
    """Broom frame (p, R): head bottom centre over xy, handle tilted th deg toward the pull direction d, head square to d."""
    d = np.array([d[0], d[1], 0.0]); d /= np.linalg.norm(d)
    t = math.radians(th)
    u = math.cos(t) * UP + math.sin(t) * d
    x = sgn * np.cross(UP, d)
    y = np.cross(u, x)
    return np.array([xy[0], xy[1], 0.03 * math.sin(t) - PRESS + dz]), np.column_stack([x, y, u])


def rel_wrist(ctx, side="R"):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    Wp, WR = np.array(k.wrist(side).p), np.array(k.wrist(side).R)
    p, R = PL.obj_frame(ctx, "broom")
    return R.T @ (Wp - p), R.T @ WR


def stroke_plan(ctx):
    """All stroke knots, once, from the measured in-hand pose: per lane [above start, start, end, above end]."""
    if "S" in _B:
        return _B["S"]
    rp, rR = rel_wrist(ctx)
    hq = dict(ctx.blackboard["cylwrap"]["broom"]["q"])
    seed0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in plan_take(ctx)["Q"][-1] if n not in hq}
    best = None
    p0, R0 = PL.obj_frame(ctx, "broom")
    via = []
    for dp in ((0.0, 0.12, 0.07), (-0.02, 0.36, 0.07)):          # forward past the right toes before any yaw (the head caught the foot)
        ev, _, seed0 = asolve(ctx, "R", Pose(p0 + np.array(dp) + R0 @ rp, R0 @ rR), hq, seed=seed0, restarts=True, trunk=True)
        via.append(seed0)
        print("STROKE via", dp, round(ev, 1), flush=True)
    _B["via"] = via
    for sgn in (1.0,):
        out, errs, seed = [], [], seed0
        for a, b in LANES:
            a, b = np.array(a), np.array(b)
            d = b - a
            ks = []
            for xy, th, dz in ((a, TH[0], 0.05), (a, TH[0], 0.0), ((a + b) / 2, (TH[0] + TH[1]) / 2, 0.0), (b, TH[1], 0.0), (b, TH[1], 0.05)):
                p, R = broom_pose(xy, d, th, dz, sgn)
                e, pen, seed = asolve(ctx, "R", Pose(p + R @ rp, R @ rR), hq, seed=seed, restarts=True, trunk=True)
                ks.append(seed)
                if dz == 0.0:
                    print("STROKE knot", np.round(xy, 2), e.__round__(1), {n: round(math.degrees(v)) for n, v in seed.items() if not n.startswith("R_")}, flush=True); errs.append((round(e, 1), round(pen, 1)))
            out.append(ks)
        sc = max(e_ + 5 * pn for e_, pn in errs)
        print("STROKE sgn", sgn, "rel", np.round(rp, 3), errs, flush=True)
        if best is None or sc < best[0]:
            best = (sc, out, sgn, errs)
    ctx.mark(skill="stroke_plan", sgn=best[2], errs=best[3])
    _B["S"] = best[1]
    return _B["S"]


def particles(ctx):
    m, d = ctx.kin.m, None
    return None


def sweep_steps(ctx):
    S, prev = [], "R_up"
    for i in range(len(LANES)):
        S.append(Step(f"R_go{i}", FH.JointPath("R", (lambda c, i=i: ([stroke_plan(c)[i - 1][4]] if i else (stroke_plan(c) and _B['via'])) + stroke_plan(c)[i][:2]), E("SF_TG", 2.5), name=f"R_go{i}", claims=("R_arm",)), lane="R", after=prev))
        S.append(Step(f"R_pull{i}", FH.JointPath("R", (lambda c, i=i: stroke_plan(c)[i][2:4]), E("SF_TP", 2.0), name=f"R_pull{i}", claims=("R_arm",)), lane="R", after=f"R_go{i}"))
        prev = f"R_pull{i}"
    S.append(Step("w_sw", Wait(1.0), lane="R", after=prev))
    return S



def probe2(ctx):
    p, R = PL.obj_frame(ctx, "broom"); u = R[:, 2]
    k = ctx.kin
    ko = k.default_keep_outs(ctx.scene, "R", grasp=_gb(("broom",)), cross_body=True, mounted="geom", containers="exact")
    w = CW.CylWrap(ctx, "R", RH, 0.30, gamma=(E("SF_GAM", 60),), thumb_side=E("SF_RTS", -1.0), palm_az=0.0)   # SF_RTS
    hq = w.q(1.0)
    end = np.array(eval(os.environ.get("SF_END", "(0.05, -0.12)")))
    for H in (0.95, 1.05):
        for az in (0, 30, 60, 90, 300, 330):
            Ro = R @ rz(math.radians(az))
            W = w.wrist_pose(p + u * H, Ro)
            e0, pen0, q0 = asolve(ctx, "R", W, hq)
            rp, rR = R.T @ (np.array(W.p) - p), R.T @ np.array(W.R)
            for phi in (-90, -60, -120):
                d = np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi))])
                for sgn in (1.0, -1.0):
                    for trunk in (False, True):
                        errs, seed = [], q0
                        for xy, th in ((end - 0.48 * d, TH[0]), (end - 0.24 * d, (TH[0] + TH[1]) / 2), (end, TH[1])):
                            pb, Rb = broom_pose(xy, d, th, 0.0, sgn)
                            k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(seed)
                            sol = k.solve("R", Pose(pb + Rb @ rp, Rb @ rR), keep_out=ko, hand_q=hq, iters=200, restarts=True, err="final", trunk=trunk)
                            k.sync(ctx.obs["mj_qpos"])
                            seed = {n: v for n, v in sol.targets.items() if n not in hq}
                            errs.append(round(sol.pos_err_true_m * 1e3 + math.degrees(sol.rot_err_true_rad) + 5e3 * sol.penetration_m, 1))
                        print("P2", max(errs), "H", H, "az", az, "take", round(e0, 1), "phi", phi, "sgn", sgn, "trunk", trunk, errs, flush=True)




PX = E("SF_PX", 0.04)            # pan / pile centre x
PANY = E("SF_PANY", -0.20)       # pan origin y when in use (mouth +y; lip front at +0.11, back at -0.11)


def _sf_tb():
    """Per-joint trunk IK box from SF_TB = (flex_lo, flex_hi, rot, lat) deg (keeps the IK from leaning back)."""
    from hoigenbench.skills.kin import TRUNK
    f0, f1, ro, la = eval(os.environ["SF_TB"])
    return {n: ((math.radians(f0), math.radians(f1)) if n.endswith("flex") else (-math.radians(la), math.radians(la)) if n.endswith("lat")
                else (-math.radians(ro), math.radians(ro))) for n in TRUNK}


def gsolve(ctx, side, G, hq, obj, seed=None, trunk=False, restarts=None):
    k = ctx.kin
    ko = k.default_keep_outs(ctx.scene, side, grasp=_gb((obj,)), cross_body=True, mounted="geom", containers="exact")
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets)
    if seed:
        k.set_commanded(seed)
    sol = k.solve(side, G, keep_out=ko, hand_q=hq, iters=200, restarts=(seed is None) if restarts is None else restarts, err="final", trunk=trunk,
                  **({"trunk_bounds": _sf_tb()} if trunk and os.environ.get("SF_TB") else {}),
                  **({"joint_cost": {"forearm_pron": E("SF_LJC", 0.0), **({"wrist_flex": E("SF_LJCW", 0.0)} if E("SF_LJCW", 0.0) else {})}} if side == "L" and E("SF_LJC", 0.0) and ctx.t > E("SF_LJC_T0", 56.0) else {}))   # + wrist flexion (SF_LJCW)
    _rc = eval(os.environ.get("SF_RCOMF", "None"))   # R forearm / wrist comfort zones during the strokes: (t0, t1, w, {joint: (lo, hi) deg}) or a list (first match)
    _rc = next((w_ for w_ in ([_rc] if isinstance(_rc, tuple) else (_rc or [])) if w_[0] <= ctx.t <= w_[1]), None)
    if _rc and side == "R":
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets)
        if seed:
            k.set_commanded(seed)
        sol = k.solve(side, G, keep_out=ko, hand_q=hq, iters=200, restarts=(seed is None) if restarts is None else restarts, err="final", trunk=trunk,
                      **({"trunk_bounds": _sf_tb()} if trunk and os.environ.get("SF_TB") else {}),
                      comfort={"joints": tuple(_rc[3]), "w": float(_rc[2]), "zone_deg": dict(_rc[3])})   # L forearm rotation costly after the sweep
    k.sync(ctx.obs["mj_qpos"])
    oth = "L_" if side == "R" else "R_"
    q = {n: v for n, v in sol.targets.items() if (n.startswith(side + "_") or (trunk and not n.startswith(oth))) and n not in hq}
    return sol.pos_err_true_m * 1e3, math.degrees(sol.rot_err_true_rad), 1e3 * sol.penetration_m, q


def broom_keys():
    """name -> (xy, d, th, dz) broom poses of the whole sweep."""
    K = {}
    dn = (0.0, -1.0)
    for i, x in enumerate((E("SF_XL", -0.07), E("SF_XR", 0.20))):
        K[f"push{i}a"] = ((x, -0.16), dn, 15.0, 0.0)
        K[f"push{i}b"] = ((x, -0.02), dn, 25.0, 0.0)
        a, b = np.array((x, 0.36)), np.array((PX, 0.05))
        K[f"pull{i}a"] = (tuple(a), tuple(b - a), 35.0, 0.0)
        K[f"pull{i}b"] = (tuple(b), tuple(b - a), 12.0, 0.0)
    K["fina"] = ((PX, 0.13), dn, 15.0, 0.0)
    K["finb"] = ((PX, PANY + 0.08), dn, 0.0, 0.003)
    return K


def pan_geo(ctx):
    m = ctx.kin.m
    return np.array(m.geom("dustpan_handle").pos, float)


def probe3(ctx):
    p, R = PL.obj_frame(ctx, "broom"); u = R[:, 2]
    w = CW.CylWrap(ctx, "R", RH, 0.30, gamma=(60.0,), thumb_side=-1.0, palm_az=0.0)
    hq = w.q(1.0)
    K = broom_keys()
    if E("SF_PR", 1):
        for H in (0.95, 1.05):
            for az in (0, 30, 60, 300, 330):
                W = w.wrist_pose(p + u * H, R @ rz(math.radians(az)))
                e0, r0, pen0, q0 = gsolve(ctx, "R", W, hq, "broom")
                rp, rR = R.T @ (np.array(W.p) - p), R.T @ np.array(W.R)
                for sgn in (1.0, -1.0):
                    for trunk in (False, True):
                        row, seed = {}, q0
                        for nm, (xy, d, th, dz) in K.items():
                            pb, Rb = broom_pose(np.array(xy), d, th, dz, sgn)
                            e, r, pen, seed = gsolve(ctx, "R", Pose(pb + Rb @ rp, Rb @ rR), hq, "broom", seed=seed, trunk=trunk, restarts=True)
                            row[nm] = round(e + r + 5 * pen)
                        print("P3R", max(row.values()), "H", H, "az", az, "take", round(e0 + r0, 1), "sgn", sgn, "trunk", trunk, row, flush=True)
    # left hand on the dustpan handle
    pp, PR = PL.obj_frame(ctx, "dustpan")
    hl = pan_geo(ctx)
    print("PAN frame", np.round(pp, 3), np.round(PR, 2).tolist(), "handle local", np.round(hl, 3), flush=True)
    for gam in (60.0, 40.0):
        for ts in (-1.0, 1.0):
            try:
                wl = CW.CylWrap(ctx, "L", 0.011, 0.30, gamma=(gam,), thumb_side=ts, palm_az=0.0)
            except Exception as ex:  # noqa: BLE001
                print("CWL fail", gam, ts, repr(ex)[:200]); continue
            hql = wl.q(1.0)
            for Hh in (0.80, 0.88):
                for az in range(0, 360, 45):
                    hc = np.array([hl[0], hl[1], Hh])
                    row, seed = {}, None
                    for nm, (xy, yaw, dz, tilt) in {"wall": (pp[:2], 0.0, 0.0, 0.0), "use": ((PX, PANY), 90.0, 0.0, 0.0), "lift": ((PX, PANY), 90.0, 0.06, 15.0)}.items():
                        Ro = rz(math.radians(yaw)) @ PR
                        if tilt:
                            Ro = PL.rot_about((1.0, 0.0, 0.0), math.radians(-tilt)) @ Ro     # lip up: rotate about world x (mouth +y)
                        po = np.array([xy[0], xy[1], pp[2] + dz])
                        W = wl.wrist_pose(po + Ro @ hc, Ro @ rz(math.radians(az)))
                        e, r, pen, seed = gsolve(ctx, "L", W, hql, "dustpan", seed=seed, restarts=True)
                        row[nm] = round(e + r + 5 * pen)
                    print("P3L", max(row.values()), "gam", gam, "ts", ts, "H", Hh, "az", az, row, flush=True)


class Policy(PlanPolicy):
    def build(self, info, ctx):
        if STAGE == "probe3":
            probe3(ctx)
            return Plan(Step("w", Wait(0.1), lane="R"))
        return Plan(*full_steps(ctx))


def probe4(ctx):
    pp, PR = PL.obj_frame(ctx, "dustpan")
    hl = pan_geo(ctx)
    k = ctx.kin
    for b in ("LeftHand", "LeftArm", "LeftForeArm"):
        print("BODY", b, np.round(k.body_pose(b).p, 3))
    for gam in (60.0, 30.0, 0.0):
        for ts in (-1.0, 1.0):
            wl = CW.CylWrap(ctx, "L", 0.011, 0.30, gamma=(gam,), thumb_side=ts, palm_az=0.0)
            hql = wl.q(1.0)
            for Hh in (0.78, 0.86):
                for az in range(0, 360, 45):
                    for trunk in (False, True):
                        W = wl.wrist_pose(pp + PR @ np.array([hl[0], hl[1], Hh]), PR @ rz(math.radians(az)))
                        e, r, pen, q = gsolve(ctx, "L", W, hql, "dustpan", trunk=trunk)
                        print("P4", round(e + r + 5 * pen), "e", round(e), "r", round(r), "pen", round(pen, 1), "gam", gam, "ts", ts, "H", Hh, "az", az, "tr", trunk, "wrist", np.round(W.p, 2), flush=True)


_P0 = Policy.build


def _build(self, info, ctx):
    if STAGE == "probe4":
        probe4(ctx)
        return Plan(Step("w", Wait(0.1), lane="R"))
    return _P0(self, info, ctx)


Policy.build = _build


def pan_pose(xy, yaw, dz=0.0, tilt=0.0, PR0=None, z0=0.0):
    """Dustpan frame: origin over xy, mouth turned `yaw` deg CCW from +x, lip raised by `tilt` deg."""
    Ro = rz(math.radians(yaw)) @ PR0
    if tilt:
        ax = rz(math.radians(yaw)) @ np.array([0.0, 1.0, 0.0])
        Ro = PL.rot_about(ax, math.radians(-tilt)) @ Ro
    return np.array([xy[0], xy[1], z0 + dz]), Ro


def probe5(ctx):
    pp, PR = PL.obj_frame(ctx, "dustpan")
    hl = pan_geo(ctx)
    wl = CW.CylWrap(ctx, "L", 0.011, 0.30, gamma=(60.0,), thumb_side=-1.0, palm_az=0.0)
    hql = wl.q(1.0)
    for Hh in (0.80, 0.86):
        hc = np.array([hl[0], hl[1], Hh])
        for az in (0, 45, 90, 135, 315):
            Rz = rz(math.radians(az))
            W = wl.wrist_pose(pp + PR @ hc, PR @ Rz)
            e0, r0, pen0, q0 = gsolve(ctx, "L", W, hql, "dustpan", trunk=True)
            for yaw, xy in ((90, (-0.08, -0.20)), (90, (0.0, -0.20)), (90, (0.0, -0.15)), (45, (-0.16, -0.12)), (45, (-0.20, -0.08)), (0, (-0.33, -0.20)), (0, (-0.33, -0.14))):
                row, seed = {}, q0
                for nm, dz, tilt in (("use", 0.0, 0.0), ("lift", 0.06, 15.0)):
                    po, Ro = pan_pose(xy, yaw, dz, tilt, PR, pp[2])
                    e, r, pen, seed = gsolve(ctx, "L", wl.wrist_pose(po + Ro @ hc, Ro @ Rz), hql, "dustpan", seed=seed, restarts=True, trunk=True)
                    row[nm] = (round(e), round(r), round(pen, 1))
                print("P5L", max(a + b + 5 * c for a, b, c in row.values()).__round__(), "H", Hh, "az", az, "wall", round(e0 + r0 + 5 * pen0), "yaw", yaw, xy, row, flush=True)
    p, R = PL.obj_frame(ctx, "broom"); u = R[:, 2]
    w = CW.CylWrap(ctx, "R", RH, 0.30, gamma=(60.0,), thumb_side=-1.0, palm_az=0.0)
    hq = w.q(1.0)
    K = {}
    for x in (-0.07, 0.20):
        for th in (0.0, -12.0):
            K[f"pa{x}{th}"] = ((x, -0.16), (0, -1.0), th)
            K[f"pb{x}{th}"] = ((x, -0.02), (0, -1.0), th)
    for phi, a, b in ((-135, (0.10, 0.14), (-0.06, -0.02)), (180, (0.25, -0.14), (-0.12, -0.14)), (180, (0.25, -0.20), (-0.12, -0.20)), (-90, (-0.04, 0.13), (-0.04, -0.12))):
        d = (math.cos(math.radians(phi)), math.sin(math.radians(phi)))
        K[f"s{phi}{b}a"] = (a, d, 15.0); K[f"s{phi}{b}b"] = (b, d, 0.0)
    for H in (0.95,):
        for az in (0, 30):
            W = w.wrist_pose(p + u * H, R @ rz(math.radians(az)))
            e0, r0, pen0, q0 = gsolve(ctx, "R", W, hq, "broom")
            rp, rR = R.T @ (np.array(W.p) - p), R.T @ np.array(W.R)
            for sgn in (1.0, -1.0):
                row, seed = {}, q0
                for nm, (xy, d, th) in K.items():
                    pb, Rb = broom_pose(np.array(xy), d, th, 0.0, sgn)
                    e, r, pen, seed = gsolve(ctx, "R", Pose(pb + Rb @ rp, Rb @ rR), hq, "broom", seed=seed, trunk=True, restarts=True)
                    row[nm] = round(e + r + 5 * pen)
                print("P5R az", az, "sgn", sgn, row, flush=True)


_P1 = Policy.build


def _build1(self, info, ctx):
    if STAGE == "probe5":
        probe5(ctx)
        return Plan(Step("w", Wait(0.1), lane="R"))
    return _P1(self, info, ctx)


Policy.build = _build1


class Call(Skill):
    name = "call"
    claims = ()

    def __init__(self, fn):
        self.fn = fn

    def start(self, ctx):
        self.fn(ctx)

    def step(self, ctx):
        return Status.DONE


def probe6(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    for b in ("LeftArm", "RightArm", "Hips", "LeftHand"):
        print("BODY", b, np.round(k.body_pose(b).p, 3))
    pp, PR = PL.obj_frame(ctx, "dustpan")
    hl = pan_geo(ctx)
    wl = CW.CylWrap(ctx, "L", 0.011, 0.30, gamma=(60.0,), thumb_side=-1.0, palm_az=0.0)
    hql = wl.q(1.0)
    for Hh in (0.84,):
        hc = np.array([hl[0], hl[1], Hh])
        for az in (0, 45, 90, 135, 270, 315):
            Rz = rz(math.radians(az))
            W = wl.wrist_pose(pp + PR @ hc, PR @ Rz)
            e0, r0, pen0, q0 = gsolve(ctx, "L", W, hql, "dustpan")
            for yaw, xy in ((90, (-0.06, -0.20)), (90, (0.0, -0.20)), (90, (0.04, -0.20)), (90, (0.0, -0.14)), (45, (-0.20, -0.14))):
                row, seed = {}, q0
                for nm, dz, tilt in (("use", 0.0, 0.0), ("lift", 0.06, 15.0)):
                    po, Ro = pan_pose(xy, yaw, dz, tilt, PR, pp[2])
                    e, r, pen, seed = gsolve(ctx, "L", wl.wrist_pose(po + Ro @ hc, Ro @ Rz), hql, "dustpan", seed=seed, restarts=True)
                    row[nm] = (round(e), round(r), round(pen, 1))
                print("P6L", max(a + b + 5 * c for a, b, c in row.values()).__round__(), "az", az, "wall", round(e0 + r0 + 5 * pen0), "yaw", yaw, xy, row, flush=True)
    p, R = PL.obj_frame(ctx, "broom"); u = R[:, 2]
    w = CW.CylWrap(ctx, "R", RH, 0.30, gamma=(60.0,), thumb_side=-1.0, palm_az=0.0)
    hq = w.q(1.0)
    K = {}
    dn = (0.0, -1.0)
    for x in (-0.07, 0.20):
        K[f"pa{x}"] = ((x, -0.16), dn, -5.0); K[f"pb{x}"] = ((x, 0.0), dn, -5.0)
        K[f"fa{x}"] = ((x, 0.36), dn, 30.0); K[f"fb{x}"] = ((x, 0.36), dn, 20.0); K[f"fc{x}"] = ((x, 0.10), dn, 10.0)
    K["ga"] = ((0.0, 0.13), dn, 10.0); K["gb"] = ((0.0, -0.12), dn, 0.0)
    for H in (0.95, 1.05):
        for az in (0, 30, 330):
            W = w.wrist_pose(p + u * H, R @ rz(math.radians(az)))
            e0, r0, pen0, q0 = gsolve(ctx, "R", W, hq, "broom")
            rp, rR = R.T @ (np.array(W.p) - p), R.T @ np.array(W.R)
            for sgn in (1.0, -1.0):
                row, seed = {}, q0
                for nm, (xy, d, th) in K.items():
                    pb, Rb = broom_pose(np.array(xy), d, th, 0.0, sgn)
                    e, r, pen, seed = gsolve(ctx, "R", Pose(pb + Rb @ rp, Rb @ rR), hq, "broom", seed=seed, restarts=True)
                    row[nm] = round(e + r + 5 * pen)
                print("P6R", max(row.values()), "H", H, "az", az, "take", round(e0 + r0 + 5 * pen0), "sgn", sgn, row, flush=True)


_P2 = Policy.build


def _build2(self, info, ctx):
    if STAGE == "probe6":
        return Plan(Step("w0", Wait(0.4), lane="B"), Step("bend", SB.Bend(E("SF_BEND", 25), E("SF_KNEE", 15), E("SF_TB", 2.5)), lane="B", after="w0"),
                    Step("pr", Call(probe6), lane="R", after="bend"))
    return _P2(self, info, ctx)


Policy.build = _build2
from _lib import standbend as SB  # noqa: E402


# ---------------- full chain ----------------
from _lib import jointhome as JH  # noqa: E402
SGN = E("SF_SGN", -1.0)
PUSE = (E("SF_PX", 0.05), E("SF_PANY", -0.21))
XL, XR = E("SF_XL", -0.07), E("SF_XR", 0.20)
DN = (0.0, -1.0)


def JPath(side, *a, **kw):
    kw.setdefault("stiff", {f"{side}_arm": E("SF_ST", 1.0)})
    return FH.JointPath(side, *a, **kw)


def droop(c, side):
    """Commanded-minus-measured wrist position (m): the arm's present tracking offset, added to the next targets."""
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k._fk()
    pa = np.array(k.wrist(side).p)
    k.set_commanded(c.cmd.targets); k._fk()
    pc = np.array(k.wrist(side).p)
    k.sync(c.obs["mj_qpos"])
    d = pc - pa
    n = np.linalg.norm(d)
    return d * min(1.0, 0.04 / max(n, 1e-9)) * E("SF_DROOP", 1.0)


def reseat(side):
    """Seat knot re-solved on the posture measured when the arm is at the standoff (the base shifts as the arms extend)."""
    def f(c):
        if side == "R":
            b = r_take(c); p, R = PL.obj_frame(c, "broom"); w = b["w"]
            G = w.wrist_pose(p + R[:, 2] * b["H"], R @ rz(math.radians(b["az"])), back=E("SF_BACK", 0.0))
            obj = "broom"
        else:
            b = plan_L(c); p, R = PL.obj_frame(c, "dustpan"); w = b["w"]
            G = w.wrist_pose(p + R @ b["hc"], R @ rz(math.radians(b["az"])), back=E("SF_LBACK", 0.0))
            G0 = w.wrist_pose(p + R @ b["hc"], R @ rz(math.radians(b["az"])))
            _B["Lperp"] = np.array(G0.R).T @ (p + R @ b["hc"] - np.array(G0.p))
            print("LPERP model", np.round(_B["Lperp"] * 1e3, 1).tolist(), "axis", np.round(np.array(G0.R).T @ R[:, 2], 2).tolist(), flush=True)
            obj = "dustpan"
        seed = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B[side + "names"]}
        dr = droop(c, side)
        e, r, pen, q = gsolve(c, side, Pose(np.array(G.p) + dr, G.R), w.q(0.0), obj, seed=seed, restarts=False)
        print("RESEAT", side, round(e, 1), round(r, 1), round(pen, 1), "droop mm", np.round(dr * 1e3, 1), flush=True)
        return [{**q, **w.q(0.0)}]
    return f


def bpose(xy, d, th, dz=0.0):
    d = np.array([d[0], d[1], 0.0]); d /= np.linalg.norm(d)
    t = math.radians(th)
    u = math.cos(t) * UP + math.sin(t) * d
    x = SGN * np.cross(UP, d)
    return np.array([xy[0], xy[1], 0.03 * abs(math.sin(t)) - PRESS + dz]), np.column_stack([x, np.cross(u, x), u])


def relw(ctx, side, obj):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    Wp, WR = np.array(k.wrist(side).p), np.array(k.wrist(side).R)
    p, R = PL.obj_frame(ctx, obj)
    return R.T @ (Wp - p), R.T @ WR


def chain(ctx, side, obj, poses, tag, tol=12.0):
    """Arm-only joint knots that carry the held `obj` through `poses` [(p, R)], from the measured in-hand pose."""
    rp, rR = relw(ctx, side, obj)
    hq = dict(ctx.blackboard["cylwrap"][obj]["q"])
    seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in _B[side + "names"]}
    out, errs = [], []
    for p, R in poses:
        G = Pose(p + R @ rp, R @ rR)
        trk = bool(E("SF_TRK", 0)) and side == "R"
        e, r, pen, q = gsolve(ctx, side, G, hq, obj, seed=seed, restarts=False, trunk=trk)
        if e + r + 5 * pen > tol:
            e2, r2, pen2, q2 = gsolve(ctx, side, G, hq, obj, seed=seed, restarts=True, trunk=trk)
            if e2 + r2 + 5 * pen2 < e + r + 5 * pen:
                e, r, pen, q = e2, r2, pen2, q2
        seed = q
        out.append(q); errs.append((round(e), round(r), round(pen, 1)))
    print("CHAIN", tag, round(ctx.t, 2), errs, flush=True)
    ctx.mark(skill="chain", tag=tag, errs=errs)
    return out


def plan_L(ctx):
    if "L" in _B:
        return _B["L"]
    pp, PR = PL.obj_frame(ctx, "dustpan")
    hl = pan_geo(ctx)
    wl = CW.CylWrap(ctx, "L", 0.011, 0.30, gamma=(60.0,), thumb_side=-1.0, palm_az=0.0)
    hq, best = wl.q(-1.0), None
    cands = [(E("SF_LAZ", 45), E("SF_LH", 0.84))] if "SF_LAZ" in os.environ else [(az, H) for H in (0.80, 0.86) for az in (0, 45, 90, 315)]
    for az, H in cands:
        hc, Rz = np.array([hl[0], hl[1], H]), rz(math.radians(az))
        Q, Er, q = [], [], None
        for back in (0.0, 0.03, wl.standoff):
            e, r, pen, q = gsolve(ctx, "L", wl.wrist_pose(pp + PR @ hc, PR @ Rz, back=back), hq, "dustpan", seed=q)
            Q.insert(0, {**q, **(hq if back > 0 else wl.q(0.0))}); Er.insert(0, round(e + r + 5 * pen))
        qs = Q[-1]
        for xy, yaw, dz in ((pp[:2], 45.0, 0.04), (PUSE, 90.0, 0.04), (PUSE, 90.0, 0.0)):
            po, Ro = pan_pose(xy, yaw, dz, 0.0, PR, pp[2])
            e, r, pen, qs = gsolve(ctx, "L", wl.wrist_pose(po + Ro @ hc, Ro @ Rz), wl.q(1.0), "dustpan", seed={n: v for n, v in qs.items() if n not in hq}, restarts=True)
            Er.append(round(e + r + 5 * pen))
        print("LPLAN cand", az, H, Er, flush=True)
        if best is None or max(Er) < best[0]:
            best = (max(Er), az, H, Q)
    _B["L"] = dict(w=wl, Q=best[3], PR=PR, pp=pp, az=best[1], hc=np.array([hl[0], hl[1], best[2]]))
    _B["Lnames"] = [n for n in best[3][0] if n not in hq]
    ctx.mark(skill="plan_L", az=best[1], H=best[2], score=best[0])
    return _B["L"]


def r_take(c):
    b = plan_take(c)
    if "p0" not in _B:
        _B["p0"], _B["R0"] = PL.obj_frame(c, "broom")
        _B["Rnames"] = [n for n in b["Q"][-1] if n.startswith("R_") and not any(f in n for f in ("thumb", "index", "middle", "ring", "little"))]
        print("RNAMES", _B["Rnames"], flush=True)
    return b


def stroke(a, b, th, d=None, lift=0.05, dzb=0.0):
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) if d is None else d
    return [bpose(a, d, th[0], lift), bpose(a, d, th[0]), bpose((a + b) / 2, d, (th[0] + th[1]) / 2, dzb / 2), bpose(b, d, th[1], dzb), bpose(b, d, th[1], lift + dzb)]


def R_seg(name):
    def f(c):
        p0, R0 = _B["p0"], _B["R0"]
        up = lambda xy, dz: upright_frame(np.array([xy[0], xy[1], p0[2] + dz]), R0, 0.0)  # noqa: E731
        Lip = PUSE[1] + 0.11
        if name == "go":
            P = [up((p0[0] - 0.02, p0[1] + 0.14), 0.07), up((p0[0] - 0.04, -0.12), 0.07)] + stroke((XR, -0.17), (XR, -0.02), (E("SF_PTH", -5), E("SF_PTH", -5)), d=DN)[:1]
        elif name == "push0":
            P = stroke((XR, -0.17), (XR, -0.02), (E("SF_PTH", -5), E("SF_PTH", -5)), d=DN)[1:]
        elif name == "push1":
            P = stroke((XL, -0.17), (XL, -0.02), (E("SF_PTH", -5), E("SF_PTH", -5)), d=DN)
        elif name == "pull0":
            P = stroke((XL - 0.02, 0.36), (PUSE[0] - 0.02, 0.10), (20, 10))
        elif name == "pull1":
            P = stroke((XR + 0.01, 0.36), (PUSE[0] + 0.02, 0.10), (20, 10))
        elif name == "fin":
            P = stroke((PUSE[0], 0.17), (PUSE[0], Lip + E("SF_FIN", 0.0)), (10, 0), d=DN, dzb=0.003)
        elif name == "back":
            _dx = E("SF_BACKDX", 0.0)   # set the broom down _dx from its start place (- = away from the wall) so it tips onto the wall
            P = [up((p0[0] - 0.04, -0.12), 0.07), up((p0[0] - 0.02 + _dx, p0[1] + 0.14), 0.07), up((p0[0] - 0.02 + _dx, p0[1]), 0.03), up((p0[0] - 0.02 + _dx, p0[1]), 0.0), (p0 + np.array([_dx, 0.0, 0.0]), R0)]
        return chain(c, "R", "broom", P, name)
    return f


def L_seg(name):
    def f(c):
        b = plan_L(c)
        pp, PR = b["pp"], b["PR"]
        if name == "place":
            P = [pan_pose(pp[:2], 0.0, 0.04, 0.0, PR, pp[2]), pan_pose(((pp[0] + PUSE[0]) / 2, PUSE[1] + 0.02), 45.0, 0.04, 0.0, PR, pp[2]), pan_pose(PUSE, 90.0, 0.04, 0.0, PR, pp[2]),
                 pan_pose(PUSE, 90.0, -0.002, 0.0, PR, pp[2])]
        else:
            ret = (E("SF_RX", -0.09), E("SF_RY", -0.225))
            P = [pan_pose(ret, 90.0, -0.002, 0.0, PR, pp[2])]
        return chain(c, "L", "dustpan", P, name)
    return f


def RT():
    g = E("SF_GR", 1.0)
    return dict(thumb=8 * g, index=4 * g, middle=4 * g, ring=4 * g, little=2 * g)


def full_steps(ctx):
    S = [Step("mon", Mon(), lane="M"), Step("w0", Wait(0.4), lane="B")]
    S.append(Step("bend", SB.Bend(E("SF_BEND", 25), E("SF_KNEE", 15), E("SF_TB", 2.2)) if E("SF_BEND", 25) else Wait(0.1), lane="B", after="w0"))
    w = lambda c: r_take(c)["w"]  # noqa: E731
    wl = lambda c: plan_L(c)["w"]  # noqa: E731
    S.append(Step("R_reach", JPath("R", lambda c: r_take(c)["Q"][:-1], 1.8, name="R_reach"), lane="R", after="bend"))
    S.append(Step("R_seat", JPath("R", reseat("R"), 0.6, name="R_seat"), lane="R", after="R_reach"))
    S.append(Step("R_grasp", CW.CylGrasp("R", "broom", w, targets=RT()), lane="R", after="R_seat"))
    S.append(Step("R_hold", CW.CylHold("R", "broom", targets={k_: v * E("SF_GRH", 1.0) for k_, v in RT().items()}), lane="R_hand", after="R_grasp"))
    S.append(Step("L_reach", JPath("L", lambda c: plan_L(c)["Q"][:-1], 1.8, name="L_reach"), lane="L", after="bend"))
    S.append(Step("L_seat", JPath("L", reseat("L"), 0.6, name="L_seat"), lane="L", after="L_reach"))
    S.append(Step("L_grasp", CW.CylGrasp("L", "dustpan", wl, targets=dict(thumb=6, index=3, middle=3, ring=3, little=2), name="L_grasp"), lane="L", after="L_seat"))
    S.append(Step("L_hold", CW.CylHold("L", "dustpan"), lane="L_hand", after="L_grasp"))

    def up_knots(c):
        g = c.blackboard["cylwrap"]["broom"]["q"]
        return [{n: v for n, v in {**q, **g}.items() if n in _B["Rnames"]} for q in r_take(c)["U"]]
    S.append(Step("R_up", JPath("R", up_knots, 1.6, name="R_up", claims=("R_arm",)), lane="R", after="R_grasp"))
    prev = "R_up"
    for nm, T in (("go", 3.0), ("push0", 1.6), ("push1", 3.2)):
        S.append(Step("R_" + nm, JPath("R", R_seg(nm), E("SF_T_" + nm, T), name="R_" + nm, claims=("R_arm",)), lane="R", after=prev)); prev = "R_" + nm
    S.append(Step("L_place", JPath("L", L_seg("place"), E("SF_TPL", 3.5), name="L_place", claims=("L_arm",)), lane="L", after="R_push1"))
    for nm, T in (("pull0", 4.0), ("pull1", 4.0)):
        S.append(Step("R_" + nm, JPath("R", R_seg(nm), E("SF_T_" + nm, T), name="R_" + nm, claims=("R_arm",)), lane="R", after=prev)); prev = "R_" + nm
    S.append(Step("R_fin", JPath("R", R_seg("fin"), E("SF_T_fin", 4.0), name="R_fin", claims=("R_arm",)), lane="R", after="R_pull1")); prev = "R_fin"
    if E("SF_REP", 1):
        S.append(Step("R_fin2", JPath("R", R_seg("fin"), E("SF_T_fin", 4.0), name="R_fin2", claims=("R_arm",)), lane="R", after=prev)); prev = "R_fin2"
    S.append(Step("L_ret", JPath("L", L_seg("ret"), 2.5, name="L_ret", claims=("L_arm",)), lane="L", after=prev))
    S.append(Step("L_rel", CW.CylRelease("L", wl, 0.6, name="L_rel"), lane="L_hand", after="L_ret"))
    S.append(Step("L_home", JH.JointHome("L", scene=("dustpan", "bin")), lane="L", after="L_rel"))
    S.append(Step("R_back", JPath("R", R_seg("back"), E("SF_T_back", 5.0), name="R_back", claims=("R_arm",)), lane="R", after=prev))
    S.append(Step("R_rel", CW.CylRelease("R", w, 0.6, name="R_rel"), lane="R_hand", after="R_back"))
    S.append(Step("R_home", JH.JointHome("R", scene=("broom", "walls")), lane="R", after="R_rel"))
    S.append(Step("unbend", SB.Unbend(2.5) if E("SF_BEND", 25) else Wait(0.1), lane="B", after="R_home"))
    S.append(Step("w_end", Wait(1.5), lane="B", after="unbend"))
    return S


def dbg_pose(tag):
    def f(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k._fk()
        row = {b: np.round(k.body_pose(b).p, 3).tolist() for b in ("Hips", "RightArm", "LeftArm")}
        row.update(Rw=np.round(k.wrist("R").p, 3).tolist(), Lw=np.round(k.wrist("L").p, 3).tolist())
        k.set_commanded(c.cmd.targets); k._fk()
        cm = dict(Rw_cmd=np.round(k.wrist("R").p, 3).tolist(), Lw_cmd=np.round(k.wrist("L").p, 3).tolist(), hips_cmd=np.round(k.body_pose("Hips").p, 3).tolist(), sh_cmd=np.round(k.body_pose("RightArm").p, 3).tolist())
        k.sync(c.obs["mj_qpos"])
        print("DBG", tag, round(c.t, 2), row, cm, flush=True)
    return f


_F0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F0(ctx)
    if E("SF_DBG", 0):
        S.append(Step("d0", Call(dbg_pose("bend_done")), lane="D", after="bend"))
        S.append(Step("d1", Call(dbg_pose("seat_done")), lane="D", after="R_seat"))
    return S


# ---------------- diagnosis ----------------
from hoigenbench.skills.kin import TRUNK  # noqa: E402


class Dbg(Skill):
    """Every dt: commanded vs measured (wrist R/L, right shoulder, chest), trunk targets, broom pose in the wrist frame."""
    name = "dbg"
    claims = ()

    def __init__(self, dt=0.5, t0=3.5):
        self.dt, self.t_from = dt, t0

    def start(self, ctx):
        self.tl = -1e9
        self.t_expected_end = ctx.t + 1e6
        self.rel0 = None

    def step(self, c):
        if c.t < self.t_from or c.t - self.tl < self.dt:
            return Status.RUNNING
        self.tl = c.t
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k._fk()
        B = ("RightArm", "Chest", "Hips")
        m = {b: np.array(k.body_pose(b).p) for b in B}
        Wm, WR = np.array(k.wrist("R").p), np.array(k.wrist("R").R)
        Lm = np.array(k.wrist("L").p)
        k.set_commanded(c.cmd.targets); k._fk()
        cm = {b: np.array(k.body_pose(b).p) for b in B}
        Wc, WRc = np.array(k.wrist("R").p), np.array(k.wrist("R").R)
        Lc = np.array(k.wrist("L").p)
        k.sync(c.obs["mj_qpos"])
        p, R = PL.obj_frame(c, "broom")
        rp, rR = WR.T @ (p - Wm), WR.T @ R          # broom in the measured wrist frame
        if self.rel0 is None and "broom" in c.blackboard.get("cylwrap", {}):
            self.rel0 = (rp, rR)
        slip = ""
        if self.rel0:
            dR = self.rel0[1].T @ rR
            slip = f"slip_mm {np.round((rp - self.rel0[0]) * 1e3).tolist()} slip_deg {round(math.degrees(math.acos(max(-1, min(1, (np.trace(dR) - 1) / 2)))), 1)}"
        dWR = WRc.T @ WR
        tr = {n: round(math.degrees(float(c.cmd.targets[c.cmd.index[n]])), 1) for n in TRUNK if n in c.cmd.index}
        tr = {n: v for n, v in tr.items() if abs(v) > 0.05}
        print("DBG", round(c.t, 2), "Rw c-m mm", np.round((Wc - Wm) * 1e3).tolist(), "rot", round(math.degrees(math.acos(max(-1, min(1, (np.trace(dWR) - 1) / 2)))), 1),
              "Lw", np.round((Lc - Lm) * 1e3).tolist(), "sh", np.round((cm["RightArm"] - m["RightArm"]) * 1e3).tolist(), "chest", np.round((cm["Chest"] - m["Chest"]) * 1e3).tolist(),
              "hips", np.round((cm["Hips"] - m["Hips"]) * 1e3).tolist(), "trunk_cmd", tr, "| head", np.round(p, 3).tolist(), "u", np.round(R[:, 2], 2).tolist(), slip, flush=True)
        return Status.RUNNING


_C0 = chain


def chain(ctx, side, obj, poses, tag, tol=12.0):  # noqa: F811
    out = _C0(ctx, side, obj, poses, tag, tol)
    if E("SF_DBG", 0):
        print("CHAINPLAN", tag, "obj p", [np.round(p, 3).tolist() for p, _ in poses], "non-arm keys", {n: round(math.degrees(v), 1) for n, v in out[-1].items() if not n.startswith(side + "_")}, flush=True)
    return out


_F1 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F1(ctx)
    if E("SF_DBG", 0):
        S.append(Step("dbg", Dbg(E("SF_DBGDT", 0.5)), lane="D2"))
    return S


# ---------------- closed-loop tool servo for the broom ----------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toolservo as TS  # noqa: E402
SERVO = bool(E("SF_SERVO", 1))
_C1 = chain


def chain(ctx, side, obj, poses, tag, tol=12.0):  # noqa: F811
    if _B.get("raw"):
        return poses
    return _C1(ctx, side, obj, poses, tag, tol)


def servo_log(sk):
    print("SERVO", sk.name, "ik", max(sk.errs), "dz", round(sk.dz * 1e3, 1), "trk", sk.terr[::max(1, int(E("SF_LOGN", 2)))], flush=True)
    if sk.name in ("R_sw", "L_keep") or E("SF_ERRS", 0):
        print("SERVOERR", sk.name, sk.errs, flush=True)


def R_servo(nm, T, trunk=False):
    def poses(c):
        _B["raw"] = True
        try:
            P = R_seg(nm)(c)
        finally:
            _B["raw"] = False
        return [(p, R, p[2] < 0.02) for p, R in P]

    def sol(c, G, seed):
        hq = dict(c.blackboard["cylwrap"]["broom"]["q"])
        sd = seed or {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Rnames"]}
        e, r, pen, q = gsolve(c, "R", G, hq, "broom", seed=sd, restarts=False, trunk=trunk)
        if e + r + 5 * pen > E("SF_RTOL", 8.0):
            e2, r2, pen2, q2 = gsolve(c, "R", G, hq, "broom", seed=sd, restarts=True, trunk=trunk)
            jump = max(abs(q2[n] - sd.get(n, q2[n])) for n in q2)
            if e2 + r2 + 5 * pen2 < 0.5 * (e + r + 5 * pen) and jump < E("SF_JUMP", 0.35):
                e, r, pen, q = e2, r2, pen2, q2
        return e + r + 5 * pen, q
    return TS.ToolServo("R", poses, T, lambda c: PL.obj_frame(c, "broom"), sol, dt=E("SF_SDT", 0.2), alpha=E("SF_ALPHA", 0.35),
                        floor=(E("SF_FMIN", 1.5), E("SF_FMAX", 8.0), ("broom",), ("floor",)), stiff={"R_arm": E("SF_ST", 1.0)}, name="R_" + nm, log=servo_log, press_step=E("SF_PSTEP", 0.004))


_JP0 = JPath


def JPath(side, knots, T, name=None, **kw):  # noqa: F811
    nm = (name or "")[2:]
    if SERVO and side == "R" and nm in ("go", "push0", "push1", "pull0", "pull1", "fin", "fin2", "back"):
        return R_servo("fin" if nm == "fin2" else nm, T, trunk=bool(E("SF_TRK", 0)) and nm in eval(os.environ.get("SF_TRKSEG", "('go',)")))
    return _JP0(side, knots, T, name=name, **kw)


# ===================== generic stroke sequence, per-stroke piece counts =====================
SEQ = eval(os.environ.get("SF_SEQ", "[]"))   # [(name, a_xy, b_xy, (th0, th1), T, dref | None)]
_SEQ = {s[0]: s for s in SEQ}
_RS0 = R_seg
OVR = E("SF_OVR", 0.0)


def R_seg(name):  # noqa: F811
    if name == "go" and SEQ:
        def f(c):
            p0, R0 = _B["p0"], _B["R0"]
            up = lambda xy, dz: upright_frame(np.array([xy[0], xy[1], p0[2] + dz]), R0, 0.0)  # noqa: E731
            s = SEQ[0]
            return chain(c, "R", "broom", [up((p0[0] - 0.02, p0[1] + 0.14), 0.07), up((p0[0] - 0.04 + E("SF_GOVX", 0.0), -0.12 + E("SF_GOVY", 0.0)), 0.07)] + _stk(s)[:1], name)
        return f
    if name in _SEQ and name.startswith("v"):   # via: (name, [(xy, d, th, dz), ...], _, _, T)
        def fv(c):
            p0, R0 = _B["p0"], _B["R0"]
            return chain(c, "R", "broom", [upright_frame(np.array([p0[0] + xy[0], p0[1] + xy[1], p0[2] + dz]), R0, 0.0) if d == "up" else bpose(xy, d, th, dz)
                                           for xy, d, th, dz in _SEQ[name][1]], name)
        return fv
    if name in _SEQ:
        return lambda c: chain(c, "R", "broom", _stk(_SEQ[name])[(1 if name == SEQ[0][0] else 0):], name)
    return _RS0(name)


def _stk(s):
    a, b = np.array(s[1], float), np.array(s[2], float)
    m = (b - a) / np.linalg.norm(b - a)
    d = np.array(s[5], float) if len(s) > 5 and s[5] is not None else None
    o = s[6] if len(s) > 6 else {}
    P = stroke(a, b + o.get("ovr", OVR) * m, s[3], d=d, lift=E("SF_LIFT", 0.05))
    return [((p + np.array([0, 0, o.get("up", 0.0)])) if p[2] < 0.02 else p, R) for p, R in P]


def pcount(tag):
    def f(c):
        X = np.array(c.obs["particles"], float).reshape(-1, 3)
        if "X0" not in _B:
            _B["X0"] = X.copy(); _B["Xp"] = X.copy()
        mv = np.linalg.norm(X[:, :2] - _B["Xp"][:, :2], axis=1)
        med = np.median(X[:, :2], axis=0)
        r = np.linalg.norm(X[:, :2] - med, axis=1)
        p, R = PL.obj_frame(c, "broom")
        print("PCOUNT", tag, round(c.t, 2), "moved_this", int((mv > 0.02).sum()), "moved_total", int((np.linalg.norm(X[:, :2] - _B["X0"][:, :2], axis=1) > 0.02).sum()),
              "median", np.round(med, 3).tolist(), "piled15", int((r < 0.15).sum()), "x", np.round([X[:, 0].min(), X[:, 0].max()], 2).tolist(),
              "y", np.round([X[:, 1].min(), X[:, 1].max()], 2).tolist(), "head", np.round(p, 3).tolist(), flush=True)
        _B["Xp"] = X.copy()
        print("TRUNK", tag, {n: round(math.degrees(float(c.cmd.targets[i])), 1) for n, i in c.cmd.index.items() if not n.startswith(("R_", "L_")) and abs(float(c.cmd.targets[i])) > 0.005}, flush=True)
    return f


_JP1 = JPath


def JPath(side, knots, T, name=None, **kw):  # noqa: F811
    nm = (name or "")[2:]
    if side == "R" and nm in _SEQ:
        o = _SEQ[nm][6] if len(_SEQ[nm]) > 6 else {}
        sk = R_servo(nm, T, trunk=o.get("trunk", nm not in eval(os.environ.get("SF_NOTRK", "()"))))
        if "band" in o:
            sk.floor = (o["band"][0], o["band"][1], sk.floor[2], tuple(o.get("on", sk.floor[3])))
        return sk
    return _JP1(side, knots, T, name=name, **kw)


_F2 = full_steps


def full_steps(ctx):  # noqa: F811
    if not SEQ:
        return _F2(ctx)
    S = [s for s in _F2(ctx) if s.name not in ("R_push0", "R_push1", "R_pull0", "R_pull1", "R_fin", "R_fin2", "L_place", "L_ret", "L_rel", "L_home", "R_back", "R_rel", "R_home", "unbend", "w_end")]
    if not E("SF_LPAN", 1):
        S = [s for s in S if not s.name.startswith("L_")]
    prev = "R_go"
    S.append(Step("pc0", Call(pcount("start")), lane="PC", after="R_go"))
    for s in SEQ:
        nm = "R_" + s[0]
        S.append(Step(nm, JPath("R", R_seg(s[0]), s[4], name=nm, claims=("R_arm",)), lane="R", after=prev))
        S.append(Step("pc_" + s[0], Call(pcount(s[0])), lane="PC", after=nm))
        prev = nm
    return S


def probe7(c):
    """Reach map of the HELD broom (measured in-hand pose): IK error (mm, with trunk) per travel direction / tilt / head xy."""
    global SGN
    rp, rR = relw(c, "R", "broom")
    hq = dict(c.blackboard["cylwrap"]["broom"]["q"])
    seed = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Rnames"]}
    ys = eval(os.environ.get("SF_PYS", "(-0.12, 0.0, 0.1, 0.2, 0.3)"))
    for dn, d in eval(os.environ.get("SF_PDIRS", '(("-y", (0, -1)), ("diag", (-1, -1)), ("-x", (-1, 0)), ("+x", (1, 0)))')):
        for th in eval(os.environ.get("SF_PTHS", "(-15, 0, 12, 25)")):
            for x in eval(os.environ.get("SF_PXS", "(-0.12, 0.05, 0.22)")):
                row = []
                for y in ys:
                    p, R = bpose((x, y), d, th)
                    e, r, pen, q = gsolve(c, "R", Pose(p + R @ rp, R @ rR), hq, "broom", seed=seed, restarts=True, trunk=True)
                    row.append(round(e + r + 5 * pen))
                print("REACH", dn, "th", th, "x", x, "y", ys, row, flush=True)


_F3 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F3(ctx)
    if E("SF_PROBE7", 0):
        S = [s for s in S if s.name in ("mon", "w0", "bend", "R_reach", "R_seat", "R_grasp", "R_hold", "R_up", "R_go")]
        S.append(Step("p7", Call(probe7), lane="R", after="R_go"))
    return S


def probe8(c):
    """Left-hand reach of the HELD dustpan (arm-only, present trunk): IK error per pan (x, y, yaw), on the floor and lifted 4 cm."""
    b = plan_L(c)
    pp, PR = b["pp"], b["PR"]
    rp, rR = relw(c, "L", "dustpan")
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    seed = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    for yaw in eval(os.environ.get("SF_PYAWS", "(45, 60, 75, 90)")):
        for x in eval(os.environ.get("SF_PLXS", "(-0.20, -0.16, -0.12, -0.08)")):
            row = []
            for y in eval(os.environ.get("SF_PLYS", "(-0.22, -0.18, -0.14)")):
                er = []
                for dz in (0.0, 0.04):
                    p, R = pan_pose((x, y), yaw, dz, 0.0, PR, pp[2])
                    e, r, pen, q = gsolve(c, "L", Pose(p + R @ rp, R @ rR), hq, "dustpan", seed=seed, restarts=True, trunk=False)
                    er.append(round(e + r + 5 * pen))
                row.append(tuple(er))
            print("LREACH yaw", yaw, "x", x, "y(-0.22,-0.18,-0.14)", row, flush=True)


_F4 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F4(ctx)
    if E("SF_PROBE8", 0):
        S.append(Step("p8", Call(probe8), lane="L", after="L_grasp"))
    return S


# ===================== pan stage (left-hand pan servo, sweep-in, tools back, homes) =====================
PAN45 = eval(os.environ.get("SF_PAN45", "(-0.14, -0.16)"))
PYAW = E("SF_PYAW", 45.0)


def L_servo(nm, T, hold=False):
    def poses(c):
        b = plan_L(c)
        pp, PR = b["pp"], b["PR"]
        tgt = pan_pose(PAN45, PYAW, 0.0, 0.0, PR, pp[2])
        if hold:
            return [(tgt[0], tgt[1], True), (tgt[0], tgt[1], True)]
        mid = ((pp[0] + PAN45[0]) / 2, (pp[1] + PAN45[1]) / 2)
        P = [pan_pose(pp[:2], 0.0, 0.04, 0.0, PR, pp[2]), pan_pose(mid, PYAW / 2, 0.045, 0.0, PR, pp[2]), pan_pose(PAN45, PYAW, 0.03, 0.0, PR, pp[2])]
        return [(p, R, False) for p, R in P] + [(tgt[0], tgt[1], False)]

    def sol(c, G, seed):
        hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
        sd = seed or {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
        e, r, pen, q = gsolve(c, "L", G, hq, "dustpan", seed=sd, restarts=False, trunk=False)
        return e + r + 5 * pen, q
    return TS.ToolServo("L", poses, T, lambda c: PL.obj_frame(c, "dustpan"), sol, dt=E("SF_SDT", 0.2), alpha=E("SF_LALPHA", 0.2),
                        floor=(E("SF_LFMIN", 1.0), E("SF_LFMAX", 12.0), ("dustpan",), ("floor",)) if hold else None, stiff={"L_arm": E("SF_ST", 1.0)}, name="L_" + nm, log=servo_log,
                        press_step=0.001)


def pan_count(tag):
    def f(c):
        X = np.array(c.obs["particles"], float).reshape(-1, 3)
        p, R = PL.obj_frame(c, "dustpan")
        I = {"lo": [-0.147, -0.104, 0.0], "hi": [0.147, 0.107, 0.08]}   # approx. of the rubric's interior box (log only)
        n = -1
        if I is not None:
            Y = (X - p) @ R
            n = int(np.all((Y >= np.array(I["lo"])) & (Y <= np.array(I["hi"])), axis=1).sum())
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
        print("PANCOUNT", tag, round(c.t, 2), "in_pan", n, "pan p", np.round(p, 3).tolist(), "yaw", round(math.degrees(math.atan2(-R[1, 1], -R[0, 1])), 1), "tilt", round(tilt, 1), flush=True)
    return f


class TrunkTo(Skill):
    """Ramp the commanded trunk (minimum-jerk, T s) to a total flexion `flex` deg (split 0.45 / 0.35 / 0.20), side bend and twist 0."""
    name = "trunk_to"
    claims = ()

    def __init__(self, flex, T):
        self.flex, self.T = float(flex), float(T)

    def start(self, ctx):
        from hoigenbench.skills.kin import TRUNK
        self.t0 = ctx.t
        self.q0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in TRUNK}
        sp = {"Spine1_flex": 0.45, "Spine2_flex": 0.35, "Chest_flex": 0.20}
        self.q1 = {n: math.radians(self.flex) * sp.get(n, 0.0) for n in TRUNK}
        print("TRUNKTO", round(ctx.t, 2), {n: round(math.degrees(v), 1) for n, v in self.q0.items()}, "->", self.flex, flush=True)

    def step(self, ctx):
        from _lib.finehand import write
        from hoigenbench.skills import motion as M
        u = M.minjerk(min(1.0, (ctx.t - self.t0 + ctx.dt) / self.T))
        write(ctx, {n: (1 - u) * self.q0[n] + u * self.q1[n] for n in self.q0})
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


_F5 = full_steps
PAN_AFTER = os.environ.get("SF_PAN_AFTER", "R_cL")
SW_NAMES = eval(os.environ.get("SF_SWN", "('sw',)"))


def full_steps(ctx):  # noqa: F811
    S = _F5(ctx)
    if not E("SF_PANSTG", 0):
        return S
    w = lambda c: r_take(c)["w"]  # noqa: E731
    wl = lambda c: plan_L(c)["w"]  # noqa: E731
    last = "R_" + SEQ[-1][0]
    Thold = E("SF_THOLD", 30.0)
    if E("SF_LLATE", 1):
        L0 = [s for s in S if s.name.startswith("L_")]
        S = [s for s in S if not s.name.startswith("L_")]
        S.append(Step("T_up", TrunkTo(E("SF_TFLEX", 20.0), E("SF_TUP", 3.0)), lane="B", after=PAN_AFTER))
        S.append(Step("L_reach", _JP0("L", lambda c: plan_L(c)["Q"][:-1], 1.8, name="L_reach"), lane="L", after="T_up"))
        S.append(Step("L_seat", _JP0("L", reseat("L"), 0.6, name="L_seat"), lane="L", after="L_reach"))
        S += [s for s in L0 if s.name in ("L_grasp", "L_hold")]
        S.append(Step("L_place", L_servo("place", E("SF_TPL", 3.2)), lane="L", after="L_grasp"))
    else:
        S.append(Step("L_place", L_servo("place", E("SF_TPL", 3.2)), lane="L", after=PAN_AFTER))
    S.append(Step("pn0", Call(pan_count("placed")), lane="PC2", after="L_place"))
    S.append(Step("L_keep", L_servo("keep", Thold, hold=True), lane="L", after="L_place"))
    S.append(Step("pn1", Call(pan_count("swept")), lane="PC2", after=last))
    S.append(Step("L_rel", CW.CylRelease("L", wl, 0.6, name="L_rel"), lane="L_hand", after=last))
    S.append(Step("L_home", JH.JointHome("L", scene=("dustpan", "bin")), lane="L", after="L_rel"))
    S.append(Step("R_back", JPath("R", R_seg("back"), E("SF_T_back", 5.0), name="R_back", claims=("R_arm",)), lane="R", after=last))
    S.append(Step("R_rel", CW.CylRelease("R", w, 0.6, name="R_rel"), lane="R_hand", after="R_back"))
    S.append(Step("R_home", JH.JointHome("R", scene=("broom", "walls")), lane="R", after="R_rel"))
    S.append(Step("pn2", Call(pan_count("end")), lane="PC2", after="R_home"))
    S.append(Step("w_end", Wait(1.5), lane="B", after="R_home"))
    return S


# ===================== sweep-in aimed at the MEASURED dustpan frame (read at step start) =====================
def _pan_axis(c):
    """(lip centre M, mouth direction m) of the dustpan as it lies now (xy)."""
    p, R = PL.obj_frame(c, "dustpan")
    m = -np.array(R[:2, 1], float)
    m /= np.linalg.norm(m)
    return np.array(p[:2], float) + 0.11 * m, m


_RS1 = R_seg
SW_VIA = os.environ.get("SF_SWVIA", "v5")


def R_seg(name):  # noqa: F811
    if not E("SF_SWMEAS", 1) or not (E("SF_PANSTG", 0) or E("SF_V5", 0)):
        return _RS1(name)
    if name in SW_NAMES:
        def f(c):
            M, m = _pan_axis(c)
            s = list(_SEQ[name])
            o = dict(s[6]) if len(s) > 6 else {}
            o["ovr"] = 0.0
            rgt = np.array([m[1], -m[0]])
            En = lambda k, d: E(k + "_" + name, E(k, d))  # noqa: E731  (per-stroke overrides, e.g. SF_SWL_sw2)
            a, b = M + En("SF_SWL", 0.28) * m + En("SF_SWLATA", 0.0) * rgt, M - En("SF_SWD", 0.01) * m + En("SF_SWLATB", 0.0) * rgt
            _ph = math.radians(En("SF_SWPHI", 0.0)); _d = np.array([-m[0] * math.cos(_ph) + m[1] * math.sin(_ph), -m[0] * math.sin(_ph) - m[1] * math.cos(_ph)])   # head normal rotated by SWPHI from the motion
            _th = os.environ.get("SF_TH_" + name) or os.environ.get("SF_TH")   # handle lean (deg, + = top toward the pan) per stroke
            if _th:
                s[3] = tuple(float(v_) for v_ in _th.split(",")) if "," in _th else (float(_th), float(_th))   # "th0,th1" ramps the lean along the stroke
            _up = os.environ.get("SF_DUP_" + name) or os.environ.get("SF_DUP")   # head height offset (m) ADDED to the stroke's 'up'
            if _up:
                o["up"] = float(o.get("up", 0.0)) + float(_up)
            s = s[:3] + [s[3], s[4], tuple(_d), o]
            s[1], s[2] = tuple(a), tuple(b)
            print("SWAIM", name, round(c.t, 2), "M", np.round(M, 3).tolist(), "m", np.round(m, 3).tolist(), "a", np.round(a, 3).tolist(), "b", np.round(b, 3).tolist(), flush=True)
            return chain(c, "R", "broom", _stk(s), name)
        return f
    if name == SW_VIA and name in _SEQ:
        def fv(c):
            M, m = _pan_axis(c)
            p0, R0 = _B["p0"], _B["R0"]
            V = list(_SEQ[name][1])
            V[-1] = (tuple(M + E("SF_SWL", 0.28) * m + E("SF_SWLATV", 0.0) * np.array([m[1], -m[0]])), tuple(-m), V[-1][2], V[-1][3])
            return chain(c, "R", "broom", [upright_frame(np.array([p0[0] + xy[0], p0[1] + xy[1], p0[2] + dz]), R0, 0.0) if d == "up" else bpose(xy, d, th, dz)
                                           for xy, d, th, dz in V], name)
        return fv
    return _RS1(name)


def _trunk_post(flex=0.0, rot=0.0, lat=0.0):
    r = math.radians
    return {"Spine1_flex": 0.45 * r(flex), "Spine2_flex": 0.35 * r(flex), "Chest_flex": 0.20 * r(flex), "Spine1_lat": 0.3 * r(lat), "Spine2_lat": 0.4 * r(lat), "Chest_lat": 0.3 * r(lat),
            "Spine1_rot": 0.1 * r(rot), "Spine2_rot": 0.4 * r(rot), "Chest_rot": 0.5 * r(rot)}


def probe9(c):
    """Arm-only reach of the held broom along the measured sweep-in line, per prescribed trunk posture."""
    rp, rR = relw(c, "R", "broom")
    hq = dict(c.blackboard["cylwrap"]["broom"]["q"])
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Rnames"]}
    M, m = _pan_axis(c)
    us = eval(os.environ.get("SF_P9U", "(0.34, 0.28, 0.2, 0.12, 0.05, -0.01, -0.03)"))
    for th in eval(os.environ.get("SF_P9TH", "(0,)")):
        for rot in eval(os.environ.get("SF_P9ROT", "(0, 15, -15)")):
            for flex in eval(os.environ.get("SF_P9FLEX", "(0, 10, 20, 30, 40)")):
                row = []
                sd = dict(seed0); sd.update(_trunk_post(flex, rot))
                for u in us:
                    p, R = bpose(tuple(M + u * m), tuple(-m), th)
                    e, r, pen, q = gsolve(c, "R", Pose(p + R @ rp, R @ rR), hq, "broom", seed=sd, restarts=True, trunk=False)
                    row.append(round(e + r + 5 * pen))
                print("REACH9 th", th, "rot", rot, "flex", flex, "u", us, row, flush=True)


_F6 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F6(ctx)
    if E("SF_PROBE9", 0):
        S.append(Step("p9", Call(probe9), lane="PC3", after="pn0"))
    return S


def probe10(c):
    """Best arm-only reach over prescribed trunk postures: R + broom head grid per travel direction; L + pan origin grid per yaw."""
    posts = eval(os.environ.get("SF_P10POST", "((0,0),(20,0),(40,0),(0,15),(20,15),(40,15))"))
    rp, rR = relw(c, "R", "broom")
    hq = dict(c.blackboard["cylwrap"]["broom"]["q"])
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Rnames"]}
    xs, ys = eval(os.environ.get("SF_P10X", "(-0.05, 0.05, 0.15, 0.25)")), eval(os.environ.get("SF_P10Y", "(-0.10, -0.04, 0.02, 0.08, 0.14)"))
    for dn, d in (("-x", (-1, 0)), ("diag", (-1, -1)), ("-y", (0, -1))):
        for x in xs:
            row = []
            for y in ys:
                best = (999, None)
                for fl, ro in posts:
                    sd = dict(seed0); sd.update(_trunk_post(fl, ro))
                    p, R = bpose((x, y), d, 0)
                    e, r, pen, q = gsolve(c, "R", Pose(p + R @ rp, R @ rR), hq, "broom", seed=sd, restarts=True, trunk=False)
                    best = min(best, (round(e + r + 5 * pen), (fl, ro)))
                row.append(best)
            print("REACH10 R", dn, "x", x, "y", ys, row, flush=True)
    b = plan_L(c)
    pp, PR = b["pp"], b["PR"]
    lp, lR = relw(c, "L", "dustpan")
    hql = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    seedl = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    for yaw in eval(os.environ.get("SF_P10YAW", "(0, 25, 45)")):
        for x in eval(os.environ.get("SF_P10LX", "(-0.16, -0.10, -0.04)")):
            row = []
            lys = eval(os.environ.get("SF_P10LY", "(-0.16, -0.10, -0.04, 0.02, 0.08)"))
            for y in lys:
                best = (999, None)
                for fl, ro in ((0, 0), (20, 0), (40, 0), (20, -15), (40, -15)):
                    sd = dict(seedl); sd.update(_trunk_post(fl, ro))
                    p, R = pan_pose((x, y), yaw, 0.0, 0.0, PR, pp[2])
                    e, r, pen, q = gsolve(c, "L", Pose(p + R @ lp, R @ lR), hql, "dustpan", seed=sd, restarts=True, trunk=False)
                    best = min(best, (round(e + r + 5 * pen), (fl, ro)))
                row.append(best)
            print("REACH10 L yaw", yaw, "x", x, "y", lys, row, flush=True)


_F7 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F7(ctx)
    if E("SF_PROBE10", 0):
        S.append(Step("p10", Call(probe10), lane="PC3", after="pn0"))
    return S


# ===================== prescribed trunk schedule (arm-only tool servos read its prediction), frontal pan =====================
class TrunkSched(Skill):
    """Minimum-jerk ramp of the commanded trunk to (flex, rot, lat) deg in T s; publishes its prediction so arm-only tool
    servos solve for the trunk as it will be at their next tick."""
    name = "trunk_sched"
    claims = ()

    def __init__(self, flex, rot, T, lat=0.0):
        self.tg, self.T = (float(flex), float(rot), float(lat)), float(T)

    def at(self, t):
        from hoigenbench.skills import motion as M
        u = M.minjerk(float(np.clip((t - self.t0) / self.T, 0.0, 1.0)))
        return {n: (1 - u) * self.q0[n] + u * self.q1[n] for n in self.q0}

    def start(self, ctx):
        from hoigenbench.skills.kin import TRUNK
        self.t0 = ctx.t
        self.q0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in TRUNK}
        tp = _trunk_post(self.tg[0], self.tg[1], self.tg[2])
        self.q1 = {n: tp.get(n, 0.0) for n in TRUNK}
        _B["trunk_pred"] = self.at
        print("TRUNKSCHED", self.name, round(ctx.t, 2), "->", self.tg, "T", self.T, flush=True)

    def step(self, ctx):
        from _lib.finehand import write
        write(ctx, self.at(ctx.t + ctx.dt))
        if ctx.t - self.t0 >= self.T:
            if _B.get("trunk_pred") == self.at:
                _B["trunk_pred"] = None
            return Status.DONE
        return Status.RUNNING


_GS0 = gsolve


def gsolve(ctx, side, G, hq, obj, seed=None, trunk=False, restarts=None):  # noqa: F811
    pr = _B.get("trunk_pred")
    if pr is not None and not trunk and seed is not None and "Spine1_flex" not in seed:
        seed = dict(seed); seed.update(pr(ctx.t + E("SF_SDT", 0.2)))
    return _GS0(ctx, side, G, hq, obj, seed=seed, trunk=trunk, restarts=restarts)


def L_servo(nm, T, hold=False):  # noqa: F811
    def poses(c):
        b = plan_L(c)
        pp, PR = b["pp"], b["PR"]
        tgt = pan_pose(PAN45, PYAW, 0.0, 0.0, PR, pp[2])
        if hold:
            return [(tgt[0], tgt[1], True), (tgt[0], tgt[1], True)]
        mid = eval(os.environ["SF_PMID"]) if "SF_PMID" in os.environ else ((pp[0] + PAN45[0]) / 2, (pp[1] + PAN45[1]) / 2)
        lf = E("SF_PLIFT", 0.045)
        y0 = E("SF_PYAW0", 0.0)
        P = [pan_pose(pp[:2], y0, 0.04, 0.0, PR, pp[2]), pan_pose(mid, (y0 + PYAW) / 2, lf, 0.0, PR, pp[2]), pan_pose(PAN45, PYAW, 0.03, 0.0, PR, pp[2])]
        return [(p, R, False) for p, R in P] + [(tgt[0], tgt[1], False)]

    def sol(c, G, seed):
        hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
        sd = seed or {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
        e, r, pen, q = gsolve(c, "L", G, hq, "dustpan", seed=sd, restarts=False, trunk=False)
        if e + r + 5 * pen > E("SF_RTOL", 8.0) and E("SF_LRST", 1):
            e2, r2, pen2, q2 = gsolve(c, "L", G, hq, "dustpan", seed=sd, restarts=True, trunk=False)
            jump = max(abs(q2[n] - sd.get(n, q2[n])) for n in q2)
            if e2 + r2 + 5 * pen2 < 0.5 * (e + r + 5 * pen) and jump < E("SF_LJUMP", 0.5):
                e, r, pen, q = e2, r2, pen2, q2
        return e + r + 5 * pen, q
    return TS.ToolServo("L", poses, T, lambda c: PL.obj_frame(c, "dustpan"), sol, dt=E("SF_SDT", 0.2), alpha=E("SF_LALPHA", 0.2),
                        floor=(E("SF_LFMIN", 1.0), E("SF_LFMAX", 12.0), ("dustpan",), ("floor",)) if hold else None, stiff={"L_arm": E("SF_ST", 1.0)}, name="L_" + nm, log=servo_log,
                        press_step=0.001)


TSCH = eval(os.environ.get("SF_TSCH", "[]"))   # [(step name, after step, flex, rot, T)]
_F8 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F8(ctx)
    for nm, aft, fl, ro, T in TSCH:
        sk = TrunkSched(fl, ro, T)
        sk.name = nm
        S.append(Step(nm, sk, lane="B", after=aft))
    return S


# ===================== task v5 (pan starts standing in front of the feet): take the handle where it stands, hold, sweep in, lift / tip / return =====================
def plan_L(ctx):  # noqa: F811
    if "L" in _B:
        return _B["L"]
    pp, PR = PL.obj_frame(ctx, "dustpan")
    hl = pan_geo(ctx)
    best = None
    for ts in eval(os.environ.get("SF_LTS", "(-1.0,)")):
        wl = CW.CylWrap(ctx, "L", 0.011, 0.30, gamma=(E("SF_LGAM", 60.0),), thumb_side=ts, palm_az=0.0, pF=eval(os.environ.get("SF_LPF", "(0.075, 0.09, 0.105)")), clr=E("SF_LCLR", 0.004))
        print("LWRAP", {k_: v_ for k_, v_ in wl.report.items() if k_ in ("pF", "gamma", "score", "opp_deg", "finger_deg", "gaps_mm", "pre_clear_mm", "pre_open", "approach_deg", "pre_worst", "pre_gap0_mm")}, flush=True)
        hq = wl.q(-1.0)
        for H in eval(os.environ.get("SF_LHS", "(0.84, 0.74, 0.64)")):
            for az in eval(os.environ.get("SF_LAZS", "(0, 45, 90, 135, 180, 225, 270, 315)")):
                hc, Rz = np.array([hl[0], hl[1], H]), rz(math.radians(az))
                Q, Er, q = [], [], None
                for back in (0.0, 0.03, wl.standoff):
                    e, r, pen, q = gsolve(ctx, "L", wl.wrist_pose(pp + PR @ hc, PR @ Rz, back=back), hq, "dustpan", seed=q)
                    Q.insert(0, {**q, **(hq if back > 0 else wl.q(0.0))}); Er.insert(0, round(e + r + 5 * pen))
                print("LPLAN5 cand ts", ts, "az", az, "H", H, Er, flush=True)
                if best is None or max(Er) < best[0] - 1e-9:
                    best = (max(Er), az, H, Q, wl, hq)
    _B["L"] = dict(w=best[4], Q=best[3], PR=PR, pp=pp, az=best[1], hc=np.array([hl[0], hl[1], best[2]]))
    _B["Lnames"] = [n for n in best[3][0] if n not in best[5]]
    print("LPLAN5 best", best[:3], flush=True)
    ctx.mark(skill="plan_L5", az=best[1], H=best[2], score=best[0])
    return _B["L"]


def _lsol(c, G, seed):
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    sd = seed or {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    e, r, pen, q = gsolve(c, "L", G, hq, "dustpan", seed=sd, restarts=False, trunk=False)
    return e + r + 5 * pen, q


def L5(nm, T, poses, hold=False):
    """Pan servo: poses(c, pp, PR) -> [(p, R)] from the pan pose measured at the step's start."""
    def pf(c):
        pp, PR = PL.obj_frame(c, "dustpan")
        return [(np.array(p, float), np.array(R, float), hold) for p, R in poses(c, np.array(pp, float), np.array(PR, float))]
    return TS.ToolServo("L", pf, T, lambda c: PL.obj_frame(c, "dustpan"), _lsol, dt=E("SF_SDT", 0.2), alpha=E("SF_LALPHA", 0.2),
                        floor=(E("SF_LFMIN", 1.0), E("SF_LFMAX", 12.0), ("dustpan",), ("floor",)) if hold else None, stiff={"L_arm": E("SF_ST", 1.0)}, name="L_" + nm, log=servo_log,
                        press_step=E("SF_LPSTEP", 0.001))


def _flag(k):
    def f(c):
        _B[k] = True
    return f


def _keep(c, pp, PR):
    if "pan0" not in _B:
        _B["pan0"] = (pp.copy(), PR.copy()); _B["pan0_t"] = c.t
    return [_B["pan0"], _B["pan0"]]


def _tilted(pp, PR, xyz, tip_deg, yaw_deg=0.0):
    """Pan frame at origin xyz, turned yaw about z from PR, then tipped `tip_deg` lip-down (+) / lip-up (-) about its own x axis."""
    Ro = rz(math.radians(yaw_deg)) @ PR
    Ro = PL.rot_about(Ro[:, 0], math.radians(tip_deg) * E("SF_TIPSGN", 1.0)) @ Ro
    return np.array(xyz, float), Ro


V5 = bool(E("SF_V5", 0))
_F9 = full_steps


def full_steps(ctx):  # noqa: F811
    if not V5:
        return _F9(ctx)
    S = [s for s in _F9(ctx) if not s.name.startswith("L_")]
    names = [s[0] for s in SEQ]
    pile_last = "R_" + os.environ.get("SF_PILE_LAST", "cR")
    last = "R_" + SEQ[-1][0]
    w = lambda c: r_take(c)["w"]  # noqa: E731
    wl = lambda c: plan_L(c)["w"]  # noqa: E731
    pa = os.environ.get("SF_PAN_AFTER5", pile_last)
    S.append(Step("L_reach", _JP0("L", lambda c: plan_L(c)["Q"][:-1], E("SF_TLR", 2.0), name="L_reach"), lane="L", after=pa))
    S.append(Step("L_seat", _JP0("L", reseat("L"), 0.6, name="L_seat"), lane="L", after="L_reach"))
    S.append(Step("L_grasp", CW.CylGrasp("L", "dustpan", wl, targets=dict(thumb=6, index=3, middle=3, ring=3, little=2), name="L_grasp"), lane="L", after="L_seat"))
    S.append(Step("L_hold", CW.CylHold("L", "dustpan"), lane="L_hand", after="L_grasp"))
    S.append(Step("pn0", Call(pan_count("taken")), lane="PC2", after="L_grasp"))
    S.append(Step("L_keep", L5("keep", 200.0, _keep, hold=True), lane="L", after="L_grasp", until=lambda c: bool(_B.get("sw_done"))))
    for s_ in S:
        if s_.name == "R_" + os.environ.get("SF_SWGATE", "sw"):
            s_.when = lambda c: c.state_of("L_keep") if False else ("pan0" in _B and c.t > _B.get("pan0_t", 1e9) + E("SF_GATEDT", 0.6))
    S.append(Step("pn1", Call(pan_count("swept")), lane="PC2", after=last))
    S.append(Step("R_back", JPath("R", R_seg("back"), E("SF_T_back", 6.0), name="R_back", claims=("R_arm",)), lane="R", after=last))
    S.append(Step("swd", Call(_flag("sw_done")), lane="PC3", after=os.environ.get("SF_SWD_AFTER", last)))
    S.append(Step("R_rel", CW.CylRelease("R", w, 0.6, name="R_rel"), lane="R_hand", after="R_back"))
    S.append(Step("R_home", JH.JointHome("R", scene=("broom", "walls")), lane="R", after="R_rel"))
    S.append(Step("pn2", Call(pan_count("end")), lane="PC2", after="R_home"))
    S.append(Step("w_end", Wait(1.5), lane="B", after="R_home"))
    return S


def probe11(c):
    """Per prescribed trunk posture: arm-only reach of the held broom along the sweep-in line AND of the left wrap to the standing pan's handle."""
    rp, rR = relw(c, "R", "broom")
    hq = dict(c.blackboard["cylwrap"]["broom"]["q"])
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Rnames"]}
    pp, PR = PL.obj_frame(c, "dustpan")
    hl = pan_geo(c)
    W = {ts: CW.CylWrap(c, "L", 0.011, 0.30, gamma=(E("SF_LGAM", 60.0),), thumb_side=ts, palm_az=0.0) for ts in eval(os.environ.get("SF_LTS", "(-1.0, 1.0)"))}
    pts = eval(os.environ.get("SF_P11R", "((0.0,0.26),(0.0,0.12),(0.0,-0.02),(0.0,-0.05))"))
    for fl in eval(os.environ.get("SF_P11FL", "(0, 15, 30, 45)")):
        for ro in eval(os.environ.get("SF_P11RO", "(-15, 0, 15)")):
            for la in eval(os.environ.get("SF_P11LA", "(0,)")):
                tp = _trunk_post(fl, ro, la)
                row = []
                for th in eval(os.environ.get("SF_P11TH", "(0,)")):
                    for pt in pts:
                        x, y = pt[:2]
                        sd = dict(seed0); sd.update(tp)
                        p, R = bpose((x, y), pt[2:] if len(pt) > 2 else (0, -1), th)
                        e, r, pen, q = gsolve(c, "R", Pose(p + R @ rp, R @ rR), hq, "broom", seed=sd, restarts=True, trunk=False)
                        row.append(round(e + r + 5 * pen))
                L = []
                for ts, wl in W.items():
                    for H in eval(os.environ.get("SF_LHS", "(0.84, 0.74)")):
                        for az in eval(os.environ.get("SF_LAZS", "(45, 90, 180, 225)")):
                            sd = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_")}
                            sd = {n: v for n, v in sd.items() if n not in wl.q(-1.0)}; sd.update(tp)
                            e, r, pen, q = gsolve(c, "L", wl.wrist_pose(pp + PR @ np.array([hl[0], hl[1], H]), PR @ rz(math.radians(az))), wl.q(-1.0), "dustpan", seed=sd, restarts=True, trunk=False)
                            L.append((round(e + r + 5 * pen), ts, H, az))
                L.sort()
                print("REACH11 flex", fl, "rot", ro, "lat", la, "R", row, "L best", L[:4], flush=True)


_F10 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F10(ctx)
    if E("SF_PROBE11", 0):
        S.append(Step("p11", Call(probe11), lane="PC3", after="R_" + os.environ.get("SF_PILE_LAST", "cR")))
    return S


# ===================== task v6 (pan yawed 30 deg about its handle, head 0.23 m) =====================
_F11 = full_steps
_swgate = lambda c: ("pan0" in _B and c.t > _B.get("pan0_t", 1e9) + E("SF_GATEDT", 0.6))  # noqa: E731


def full_steps(ctx):  # noqa: F811
    S = _F11(ctx)
    if not E("SF_V6", 0):
        return S
    sk = TrunkSched(E("SF_SWFL", 30.0), E("SF_SWRO", -15.0), E("SF_SWTT", 6.0))
    sk.name = "T_sw"
    S.append(Step("T_sw", sk, lane="B", after="R_" + SW_VIA, when=_swgate))
    return S


_PL5 = plan_L


def plan_L(ctx):  # noqa: F811
    if "panpre" not in _B:
        pp, PR = PL.obj_frame(ctx, "dustpan")
        _B["panpre"] = (np.array(pp, float), np.array(PR, float))
    return _PL5(ctx)


def _keep(c, pp, PR):  # noqa: F811
    if "pan0" not in _B:
        _B["pan0"] = _B["panpre"] if (E("SF_KEEPPRE", 1) and "panpre" in _B) else (pp.copy(), PR.copy())
        _B["pan0_t"] = c.t
    return [_B["pan0"], _B["pan0"]]


class PanMon(Skill):
    """Log only: pan pose, pieces in the pan, broom head, commanded trunk flex, every `every` s."""
    name = "panmon"
    claims = ()

    def __init__(self, every=0.5):
        self.every, self.tl = every, -1e9

    def start(self, ctx):
        pass

    def step(self, ctx):
        if ctx.t - self.tl >= self.every:
            self.tl = ctx.t
            X = np.array(ctx.obs["particles"], float).reshape(-1, 3)
            p, R = PL.obj_frame(ctx, "dustpan")
            Y = (X - p) @ R
            n = int(np.all((Y >= np.array([-0.147, -0.104, -0.005])) & (Y <= np.array([0.147, 0.107, 0.10])), axis=1).sum())
            bp, bR = PL.obj_frame(ctx, "broom")
            m = -np.array(R[:2, 1]); M0 = np.array(p[:2]) + 0.11 * m
            hb = np.array(bp[:2]) - M0
            s_ = Y[:, 1] + 0.11   # pieces: distance past the lip edge (pan frame +y), negative = outside
            print("PANMON", round(ctx.t, 2), "pan", np.round(p, 3).tolist(), "yaw", round(math.degrees(math.atan2(m[1], m[0])), 1), "tilt", round(math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2])))), 1),
                  "in", n, "head s/c/z", [round(float(hb @ m), 3), round(float(hb @ np.array([m[1], -m[0]])), 3), round(float(bp[2]), 3)], "pcs s", np.round(np.percentile(s_, [0, 25, 50, 75, 100]), 2).tolist(),
                  "zmax", round(float(X[:, 2].max()), 3), "Fpan", round(TS.contact_force(ctx, ("dustpan",), ("floor",)), 1), flush=True)
        return Status.RUNNING


_F12 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F12(ctx)
    if E("SF_PANMON", 0):
        S.append(Step("panmon", PanMon(E("SF_PANMON", 0.5)), lane="MON", after=os.environ.get("SF_PAN_AFTER5", "T_up")))
    return S


def pan_frame(lip_xyz, phi_deg, tip_deg, twist_deg=0.0):
    """Pan frame (origin, R) with its lip centre at lip_xyz, the mouth pointing along azimuth phi, tipped lip-down by tip
    (lip-up when negative), rolled `twist` about the mouth direction."""
    Ro = rz(math.radians(phi_deg + 90.0)) @ PL.rot_about(np.array([1.0, 0.0, 0.0]), math.radians(tip_deg))
    if twist_deg:
        mdir = Ro @ np.array([0.0, -1.0, 0.0])
        Ro = PL.rot_about(mdir, math.radians(twist_deg)) @ Ro
    return np.array(lip_xyz, float) - Ro @ np.array([0.0, -0.11, 0.0]), Ro


def bin_geo(c):
    p, R = PL.obj_frame(c, "bin") if "bin" in c.scene.objects else (np.array([-0.43, 0.03, 0.0]), np.eye(3))
    return np.array(p, float)


def probe12(c):
    """Left hand (as it holds the pan now): reach of pan poses over the bin, per trunk posture."""
    rp, rR = relw(c, "L", "dustpan")
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    names = [n for n in _B["Lnames"]]
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in names}
    print("PROBE12 rel", np.round(rp, 3).tolist(), flush=True)
    for (bx, by, zl), (fl, ro) in [(a, b) for a in eval(os.environ.get("SF_P12CFG", "((-0.43, 0.03, 0.71),)")) for b in eval(os.environ.get("SF_P12POST", "((0,0),(20,0),(20,-20),(40,0),(40,-20))"))]:
        tp = _trunk_post(fl, ro, 0.0)
        print("REACH12 cfg", bx, by, zl, flush=True)
        for phi in eval(os.environ.get("SF_P12PHI", "(90, 60, 30, 0, -30, -60)")):
            row = []
            for tip in eval(os.environ.get("SF_P12TIP", "(-10, 30, 45, 60)")):
                back = E("SF_P12BACK", 0.05)
                lip = (bx - back * math.cos(math.radians(phi)), by - back * math.sin(math.radians(phi)), zl)
                o, Ro = pan_frame(lip, phi, tip)
                sd = dict(seed0); sd.update(tp)
                e, r, pen, q = gsolve(c, "L", Pose(o + Ro @ rp, Ro @ rR), hq, "dustpan", seed=sd, restarts=True, trunk=False)
                row.append((round(e), round(r), round(pen)))
            print("REACH12 flex", fl, "rot", ro, "phi", phi, row, flush=True)


_F13 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F13(ctx)
    if E("SF_PROBE12", 0):
        S.append(Step("p12", Call(probe12), lane="PC3", after=os.environ.get("SF_P12_AFTER", "pn0")))
    return S


# ---------------- lift the pan lip-up, tip it over the bin, set it back, let go, home ----------------
def _pan_lip(pp, PR):
    m = -np.array(PR[:, 1], float)
    return np.array(pp, float) + 0.11 * m, math.degrees(math.atan2(m[1], m[0]))


def _bin_lip(phi):
    bx, by = eval(os.environ.get("SF_BINXY", "(-0.43, 0.03)"))
    back = E("SF_TBACK", 0.05)
    return np.array([bx - back * math.cos(math.radians(phi)), by - back * math.sin(math.radians(phi)), E("SF_TZ", 0.72)])


def _lift_poses(c, pp, PR):
    lip, phi0 = _pan_lip(pp, PR)
    up, phi = E("SF_LIPUP", 15.0), E("SF_TPHI", 0.0)
    P = [pan_frame(lip + np.array([0, 0, 0.03]), phi0, up * -0.6), pan_frame(lip + np.array([0, 0, 0.12]), phi0, -up)]
    for f in eval(os.environ.get("SF_LVIA", "(0.5,)")):
        P.append(pan_frame((1 - f) * (lip + np.array([0, 0, 0.12])) + f * _bin_lip(phi) + np.array([0, 0, E("SF_LVIAZ", 0.05)]), phi0 + f * (phi - phi0), -up))
    P.append(pan_frame(_bin_lip(phi), phi, -up))
    return P


def _tip_poses(c, pp, PR):
    phi = E("SF_TPHI", 0.0)
    return [pan_frame(_bin_lip(phi), phi, a) for a in (E("SF_TIP", 50.0) * 0.5 - E("SF_LIPUP", 15.0) * 0.5, E("SF_TIP", 50.0))]


def _ret_poses(c, pp, PR):
    p0, R0 = _B["panpre"]
    lip0, phi0 = _pan_lip(p0, R0)
    phi = E("SF_TPHI", 0.0)
    P = [pan_frame(_bin_lip(phi), phi, 0.0)]
    for f in eval(os.environ.get("SF_LVIA", "(0.5,)")):
        P.append(pan_frame((1 - f) * _bin_lip(phi) + f * (lip0 + np.array([0, 0, 0.12])) + np.array([0, 0, E("SF_LVIAZ", 0.05)]), phi + f * (phi0 - phi), 0.0))
    P += [pan_frame(lip0 + np.array([0, 0, 0.04]), phi0, 0.0), pan_frame(lip0 + np.array([0, 0, 0.002]), phi0, 0.0)]
    return P


def bin_count(tag):
    def f(c):
        X = np.array(c.obs["particles"], float).reshape(-1, 3)
        bx, by = eval(os.environ.get("SF_BINXY", "(-0.43, 0.03)"))
        n = int(((abs(X[:, 0] - bx) < 0.163) & (abs(X[:, 1] - by) < 0.11) & (X[:, 2] < 0.38)).sum())
        print("BINCOUNT", tag, round(c.t, 2), "in_bin", n, "floor", int((X[:, 2] < 0.02).sum()), flush=True)
    return f


_F14 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F14(ctx)
    if not E("SF_TIPSTG", 0):
        return S
    S = [s for s in S if s.name not in ("w_end", "pn2")]
    wl = lambda c: plan_L(c)["w"]  # noqa: E731
    for nm, fl, ro, T, aft in eval(os.environ.get("SF_TSCH2", "[]")):
        sk = TrunkSched(fl, ro, T)
        sk.name = nm
        S.append(Step(nm, sk, lane="B", after=aft))
    S.append(Step("L_lift", L5("lift", E("SF_TLIFT", 4.0), _lift_poses), lane="L", after="L_keep"))
    S.append(Step("pn3", Call(pan_count("lifted")), lane="PC2", after="L_lift"))
    S.append(Step("L_tip", L5("tip", E("SF_TTIP", 2.0), _tip_poses), lane="L", after="L_lift"))
    S.append(Step("L_dwell", Wait(E("SF_TDW", 1.0)), lane="L", after="L_tip"))
    S.append(Step("bn0", Call(bin_count("tipped")), lane="PC2", after="L_dwell"))
    S.append(Step("L_ret", L5("ret", E("SF_TRET", 5.0), _ret_poses), lane="L", after="L_dwell"))
    S.append(Step("L_rel", CW.CylRelease("L", wl, 0.6, name="L_rel"), lane="L_hand", after="L_ret"))
    S.append(Step("L_home", JH.JointHome("L", scene=("dustpan", "bin")), lane="L", after="L_rel"))
    S.append(Step("pn2", Call(pan_count("end")), lane="PC2", after="L_home"))
    S.append(Step("w_end", Wait(1.5), lane="B2", after="L_home"))
    return S


def _pan_settled(c):
    """The held pan is back at its stored pose (10 mm / 3 deg), on the floor, for SF_GATEDT s after the hold began."""
    if "pan0" not in _B or c.t < _B.get("pan0_t", 1e9) + E("SF_GATEDT", 0.6):
        return False
    if _B.get("pan_ok"):
        return True
    pp, PR = PL.obj_frame(c, "dustpan")
    p0, R0 = _B["pan0"]
    dy = abs(math.degrees(math.atan2(PR[1, 1], PR[0, 1]) - math.atan2(R0[1, 1], R0[0, 1])))
    ok = np.linalg.norm(np.array(pp[:2]) - p0[:2]) < E("SF_GATEMM", 12.0) * 1e-3 and dy < E("SF_GATEDEG", 3.0) and pp[2] < 0.004
    if ok or c.t > _B["pan0_t"] + E("SF_GATEMAX", 5.0):
        _B["pan_ok"] = True
        print("PANGATE", round(c.t, 2), "ok", ok, "pan", np.round(pp, 3).tolist(), "dyaw", round(dy, 1), flush=True)
    return bool(_B.get("pan_ok"))


_F15 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F15(ctx)
    if E("SF_GATE2", 0):
        for s_ in S:
            if s_.name in ("R_" + os.environ.get("SF_SWGATE", "sw"), "T_sw"):
                s_.when = _pan_settled
    return S


# ---------------- restore the dragged pan through the AIR (lift 1 cm, turn, set down), then hold it ----------------
def _rest_poses(c, pp, PR):
    p0, R0 = _B["panpre"]
    dz = E("SF_RESTZ", 0.012)
    up = np.array([0, 0, dz])
    return [(pp + up, PR), (p0 + up, R0), (p0 + np.array([0, 0, E("SF_RESTZ1", 0.001)]), R0)]


_F16 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F16(ctx)
    if not E("SF_REST", 0):
        return S
    g = E("SF_LGH", 2.5)
    S.append(Step("L_firm", L5("firm", E("SF_TFIRM", 0.6), lambda c, pp, PR: [(pp, PR)]), lane="L", after="L_grasp"))
    S.append(Step("L_rest", L5("rest", E("SF_TREST", 2.5), _rest_poses), lane="L", after="L_firm"))
    for s_ in S:
        if s_.name == "L_keep":
            s_.after = "L_rest"
        if s_.name == "L_grasp" and E("SF_LGT", 1.0) != 1.0:
            k = E("SF_LGT", 1.0)
            s_.skill = CW.CylGrasp("L", "dustpan", lambda c: plan_L(c)["w"], targets=dict(thumb=6 * k, index=3 * k, middle=3 * k, ring=3 * k, little=2 * k), name="L_grasp")
        if s_.name == "L_hold":
            s_.skill = CW.CylHold("L", "dustpan", targets=dict(thumb=6 * g, index=3 * g, middle=3 * g, ring=3 * g, little=2 * g))
    return S


def _lchk(tag):
    def f(c):
        b = plan_L(c); p, R = PL.obj_frame(c, "dustpan")
        k = c.kin; k.sync(c.obs["mj_qpos"]); W = k.wrist("L"); Wp, WR = np.array(W.p, float), np.array(W.R, float)
        k.set_commanded(c.cmd.targets); k._fk(); Wc = k.wrist("L"); Wcp = np.array(Wc.p, float); k.sync(c.obs["mj_qpos"])
        r = WR.T @ (p + R @ b["hc"] - Wp)
        print("LPERP", tag, round(c.t, 2), "meas", np.round(r * 1e3, 1).tolist(), "model", np.round(_B.get("Lperp", np.zeros(3)) * 1e3, 1).tolist(), "wrist cmd-meas mm", np.round((Wcp - Wp) * 1e3, 1).tolist(), flush=True)
    return f


_F17 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F17(ctx)
    if E("SF_LCHK", 1) and any(s_.name == "L_seat" for s_ in S):
        S.append(Step("lchk0", Call(_lchk("seat")), lane="PC4", after="L_seat"))
        S.append(Step("lchk1", Call(_lchk("grasp")), lane="PC4", after="L_grasp"))
    return S


class ArmStiff(Skill):
    """Hold an arm's present command at full stiffness while another step works the hand (the executor idles an unclaimed arm
    at 0.5: measured here, a bent-over arm sagged 12 mm during the grasp and dragged the pan)."""
    name = "arm_stiff"

    def __init__(self, side, s=1.0):
        self.side, self.s, self.claims = side, s, (f"{side}_arm",)

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        ctx.cmd.stiff(f"{self.side}_arm", self.s)
        return Status.RUNNING


_F18 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F18(ctx)
    if E("SF_LSTIFF", 0) and any(s_.name == "L_grasp" for s_ in S):
        S.append(Step("L_stiff", ArmStiff("L", E("SF_LSTIFF", 1.0)), lane="L_as", after="L_seat", until=lambda c: c.blackboard.get("steps", {}).get("L_grasp") in ("done", "failed")))
    return S


# ---------------- hold the restored pan by POSE (2 mm into the floor, no floor-force press: the press slid the hand down the handle) ----------------
class KeepServo(TS.ToolServo):
    """ToolServo that reaches its last pose in T s and then holds it until the step's `until`."""

    def step(self, ctx):
        if ctx.t - self.t0 > self.T:
            self.t0 = ctx.t - self.T
        return super().step(ctx)


def _keep2_poses(c):
    p0, R0 = _B["panpre"]
    if "pan0" not in _B:
        _B["pan0"] = (p0.copy(), R0.copy()); _B["pan0_t"] = c.t
    g = (p0 - np.array([0, 0, E("SF_KEEPZ", 0.002)]), R0, False)
    return [g, g]


_F19 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F19(ctx)
    if not E("SF_KEEP2", 0):
        return S
    for s_ in S:
        if s_.name == "L_keep":
            sk = KeepServo("L", _keep2_poses, E("SF_TKEEP", 1.2), lambda c: PL.obj_frame(c, "dustpan"), _lsol, dt=E("SF_SDT", 0.2), alpha=E("SF_LALPHA", 0.2),
                           floor=None, stiff={"L_arm": E("SF_ST", 1.0)}, name="L_keep", log=None)
            sk.timeout_s = 1e6
            s_.skill = sk
    return S


# ---------------- left wrap scan (gamma x thumb side x azimuth x height x trunk flex), arm only ----------------
def probe13(c):
    pp, PR = PL.obj_frame(c, "dustpan")
    hl = pan_geo(c)
    m = c.kin.m
    print("P13 handle geom pos", np.round(hl, 3).tolist(), "size", np.round(m.geom("dustpan_handle").size, 3).tolist(), "pan", np.round(pp, 3).tolist(), flush=True)
    rows = []
    for g in eval(os.environ.get("SF_P13G", "(0,15,30,45,60)")):
        for ts in eval(os.environ.get("SF_P13TS", "(-1.0, 1.0)")):
            wl = CW.CylWrap(c, "L", 0.011, 0.30, gamma=(g,), thumb_side=ts, palm_az=0.0)
            for fl in eval(os.environ.get("SF_P13FL", "(31,48)")):
                tp = _trunk_post(fl, 0, 0)
                for H in eval(os.environ.get("SF_P13H", "(0.74,0.80,0.86)")):
                    for az in eval(os.environ.get("SF_P13AZ", "range(0, 360, 30)")):
                        sd = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_")}
                        sd = {n: v for n, v in sd.items() if n not in wl.q(-1.0)}; sd.update(tp)
                        e, r, pen, q = gsolve(c, "L", wl.wrist_pose(pp + PR @ np.array([hl[0], hl[1], H]), PR @ rz(math.radians(az))), wl.q(0.0), "dustpan", seed=sd, restarts=True, trunk=False)
                        rows.append((round(e + r + 5 * pen), g, ts, fl, H, az, round(e), round(r), round(pen, 1)))
    rows.sort()
    for r_ in rows[:40]:
        print("P13", r_, flush=True)
    for g in eval(os.environ.get("SF_P13G", "(0,15,30,45,60)")):
        print("P13 best g", g, [r_ for r_ in rows if r_[1] == g][:5], flush=True)


_F20 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F20(ctx)
    if E("SF_PROBE13", 0):
        S.append(Step("p13", Call(probe13), lane="PC3", after="T_up"))
    return S


# ---------------- tails (holds end so the releases can start; left release / home; trunk up), DEV pickle + resume ----------------
import pickle  # noqa: E402


def _st(c, n):
    if n in _B.get("resume_done", ()):
        return "done"
    return c.blackboard.get("steps", {}).get(n)


def _save_pkl(c):
    out = {"B": {}, "cyl": {}, "steps": dict(c.blackboard.get("steps", {})), "t": c.t}
    for src, dst in ((_B, out["B"]), (c.blackboard.get("cylwrap", {}), out["cyl"])):
        for k, v in src.items():
            try:
                pickle.dumps(v); dst[k] = v
            except Exception as e:  # noqa: BLE001
                print("PKL skip", k, type(e).__name__, str(e)[:80], flush=True)
    pickle.dump(out, open(os.environ["SF_PKL"] + (".pre" if c.t < 58.0 else ""), "wb"))
    print("PKL saved", round(c.t, 2), sorted(out["B"]), sorted(out["cyl"]), flush=True)


def _exit_vec(side, obj, m):
    """World retreat for an opened wrap: the handle leaves out of the open U of the fingers: the wrist backs radially
    away from the handle axis."""
    def f(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k._fk()
        S = "Right" if side == "R" else "Left"
        X = lambda b: np.array(k.d.xpos[k.m.body(S + b).id], float)  # noqa: E731
        p, R = PL.obj_frame(c, obj)
        u = np.array(R, float)[:, 2]
        o = np.array(p, float) + (np.array(R, float) @ pan_geo(c) * np.array([1, 1, 0]) if obj == "dustpan" else 0.0)
        w = X("Hand")
        h = o + u * float((w - o) @ u)
        d = w - h; d -= u * float(d @ u); d /= max(np.linalg.norm(d), 1e-9)
        print("EXITVEC", side, round(c.t, 2), np.round(d, 2).tolist(), "handle-wrist mm", np.round(1e3 * (h - w), 0).tolist(), flush=True)
        return m * d
    return f


_F21 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F21(ctx)
    names = {s.name for s in S}
    tip = bool(E("SF_TIPSTG", 0))
    if E("SF_TAIL", 0):
        wl = lambda c: plan_L(c)["w"]  # noqa: E731
        if not tip:
            S = [s for s in S if s.name not in ("w_end", "pn2")]
            S.append(Step("L_rel", CW.CylRelease("L", wl, 0.6, name="L_rel"), lane="L_hand", after="L_keep"))
            S.append(Step("L_home", JH.JointHome("L", scene=("dustpan", "bin")), lane="L", after="L_rel"))
        for s_ in S:
            if s_.name in ("L_home", "R_home"):
                sd = s_.name[0]
                s_.skill = JH.JointHome(sd, scene=("dustpan", "bin") if sd == "L" else ("broom", "walls"), retreat=(_exit_vec(sd, "dustpan" if sd == "L" else "broom", E("SF_HRETM_" + sd, 0.07)) if os.environ.get("SF_HRET_" + sd, "exit") == "exit" else os.environ["SF_HRET_" + sd]), retreat_m=E("SF_HRETM_" + sd, 0.07),
                                        retreat_T=E("SF_HRETT", 0.6))
        lrel_after = "L_ret" if tip else "L_keep"
        for s_ in S:
            if s_.name == "R_hold":
                s_.until = lambda c: _st(c, "R_back") == "done"
            if s_.name == "L_hold":
                s_.until = lambda c, a=lrel_after: _st(c, a) == "done"
        sk = TrunkSched(0.0, 0.0, E("SF_TEND", 2.5)); sk.name = "T_end"
        S.append(Step("T_end", sk, lane="B", after="L_home", when=lambda c: _st(c, "R_home") == "done"))
        if not tip:
            S.append(Step("pn2", Call(pan_count("end")), lane="PC2", after="T_end"))
            S.append(Step("w_end", Wait(1.5), lane="B2", after="T_end"))
    if os.environ.get("SF_PKL") and not os.environ.get("SF_RESUME"):
        S.append(Step("pkl", Call(_save_pkl), lane="PKL", after="swd"))
        if "SF_PKLT" in os.environ:
            S.append(Step("pkl0", Call(_save_pkl), lane="PKL0", when=lambda c: c.t >= E("SF_PKLT", 52.0) - 1e-6))
    if os.environ.get("SF_RESUME"):
        d = pickle.load(open(os.environ["SF_RESUME"], "rb"))
        _B.update(d["B"]); ctx.blackboard.setdefault("cylwrap", {}).update(d["cyl"])
        done = {n for n, v in d["steps"].items() if v in ("done", "skipped")} | ({"R_sw", "pc_sw", "L_keep", "pn1", "swd", "T_sw"} if d["t"] > 58.0 else set())
        S = [s for s in S if s.name not in done]
        _B["resume_done"] = done
        for s_ in S:
            if s_.after in done:
                s_.after = None
        print("RESUME from", d["t"], "steps", [s.name for s in S], flush=True)
    return S


# ---------------- probe14 (pan poses by lip point / azimuth / tip, best over trunk postures; prints the wrist) ----------------
def probe14(c):
    rp, rR = relw(c, "L", "dustpan")
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    posts = eval(os.environ.get("SF_P14POST", "((48,0),(20,0),(0,0),(20,30),(20,-30),(0,30),(0,-30))"))
    print("PROBE14 rel", np.round(rp, 3).tolist(), "posts", posts, flush=True)
    for lip in eval(os.environ.get("SF_P14LIP", "((-0.33,-0.05,0.70),)")):
        for tip in eval(os.environ.get("SF_P14TIP", "(35,45,60)")):
            for phi in eval(os.environ.get("SF_P14PHI", "range(-180,180,30)")):
                o, Ro = pan_frame(lip, phi, tip)
                G = Pose(o + Ro @ rp, Ro @ rR)
                row = []
                for fl, ro in posts:
                    sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
                    e, r, pen, q = gsolve(c, "L", G, hq, "dustpan", seed=sd, restarts=True, trunk=False)
                    row.append(round(e + r + 5 * pen))
                print("P14 lip", lip, "tip", tip, "phi", phi, "wrist", np.round(G.p, 2).tolist(), "best", min(row), "post", posts[int(np.argmin(row))], flush=True)


_F22 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F22(ctx)
    if E("SF_PROBE14", 0):
        S = [s for s in S if s.name in ("mon", "R_hold", "L_hold", "panmon")]
        for s_ in S:
            s_.until = None
        S.append(Step("p14", Call(probe14), lane="PC3"))
    return S


# ---------------- probe15 (bin-independent tip-pose map / chained route; JSON rows with clearance data) ----------------
def _p15_solve(c, G, hq, seed, restarts):
    import panpts as PP
    k = c.kin
    ko = k.default_keep_outs(c.scene, "L", grasp=("dustpan", "bin"), cross_body=True, mounted="geom", containers="exact")
    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(seed)
    _tk = bool(_B.get("p15trunk"))
    sol = k.solve("L", G, keep_out=ko, hand_q=hq, iters=200, restarts=restarts, err="final", trunk=_tk)
    q = {n: v for n, v in sol.targets.items() if (n.startswith("L_") or (_tk and n.split("_")[0] in ("Spine1", "Spine2", "Chest", "Hips", "Spine"))) and n not in hq}
    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(seed); k.set_commanded(q); k.set_commanded(hq); k._fk()
    m, d = k.m, k.d
    mar = []
    for n, v in q.items():
        try:
            a = m.actuator(n)
            if int(a.trntype[0]) != 0:
                continue
            lo, hi = m.jnt_range[int(a.trnid[0])]
            mar.append((round(math.degrees(min(v - lo, hi - v)), 1), n))
        except Exception:
            pass
    mar.sort()
    arm, body = [], []
    for g in range(m.ngeom):
        if (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) == 0:
            continue
        bn = k._body_names[int(m.geom_bodyid[g])]
        if bn.startswith("LeftForeArm") or bn.startswith("LeftHand"):
            arm.append(g)
        elif any(s in bn for s in ("Hips", "Spine", "Chest", "Neck", "Head", "Leg", "Foot", "Toe", "RightArm", "RightForeArm", "RightShoulder")):
            body.append(g)

    def corners(g):
        cen, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        R = d.geom_xmat[g].reshape(3, 3)
        return [d.geom_xpos[g] + R @ (cen + h * np.array(s)) for s in ((-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1), (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1))]
    ap = np.array([p for g in arm for p in corners(g)])
    Wp, WR = np.array(k.wrist("L").p), np.array(k.wrist("L").R)
    # the pan as the solved hand carries it
    rp, rR = _B["p15rel"]
    Rp = WR @ rR.T; op = Wp - Rp @ rp
    pw = PP.pan_world(op, Rp)
    dmin, dn = 9.0, ""
    for g in body:
        cen, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        R = d.geom_xmat[g].reshape(3, 3)
        loc = (pw - d.geom_xpos[g]) @ R - cen
        dd = float(np.min(PP.d_box(loc, -h, h)))
        if dd < dmin:
            dmin, dn = dd, k._body_names[int(m.geom_bodyid[g])]
    sh = k.body_pose("LeftArm").p
    k.sync(c.obs["mj_qpos"])
    return dict(e=round(sol.pos_err_true_m * 1e3, 1), r=round(math.degrees(sol.rot_err_true_rad), 1), pen=round(1e3 * sol.penetration_m, 1), wrist=np.round(Wp, 3).tolist(),
                sh=np.round(sh, 3).tolist(), mar=mar[:3], pan_body=(round(dmin * 1e3), dn), armlo=np.round(ap.min(0), 3).tolist(), armhi=np.round(ap.max(0), 3).tolist(),
                arm_zmin_pt=np.round(ap[np.argmin(ap[:, 2])], 3).tolist(), po=np.round(op, 4).tolist(), pR=np.round(Rp, 4).tolist()), q, ap


def probe15(c):
    import json as _j
    rp, rR = relw(c, "L", "dustpan"); _B["p15rel"] = (rp, rR)
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    out = open(os.environ["SF_P15OUT"], "w")
    p, R = PL.obj_frame(c, "dustpan")
    print("P15 rel", np.round(rp, 3).tolist(), "pan", np.round(p, 3).tolist(), "lipdir", np.round(R @ np.array([0, -1.0, 0]), 3).tolist(), flush=True)
    if "SF_P15CH" in os.environ:
        for nm, keys, nsub in eval(os.environ["SF_P15CH"]):
            sd = dict(seed0); prev = None
            for i in range(len(keys) - 1):
                a, b = np.array(keys[i], float), np.array(keys[i + 1], float)
                for s in np.linspace(0, 1, nsub + 1)[(1 if i else 0):]:
                    w = a + s * (b - a)
                    o, Ro = pan_frame(w[:3], w[3], w[4])
                    sd.update(_trunk_post(w[5], w[6], 0.0))
                    row, q, ap = _p15_solve(c, Pose(o + Ro @ rp, Ro @ rR), hq, sd, False)
                    if row["e"] + row["r"] + 5 * row["pen"] > 10:
                        row2, q2, ap2 = _p15_solve(c, Pose(o + Ro @ rp, Ro @ rR), hq, sd, True)
                        if row2["e"] + row2["r"] + 5 * row2["pen"] < 0.5 * (row["e"] + row["r"] + 5 * row["pen"]):
                            row, q, ap = row2, q2, ap2; row["rst"] = 1
                    jump = max(abs(q[n] - sd.get(n, q[n])) for n in q) if prev is not None else 0.0
                    sd.update(q); prev = q
                    row.update(ch=nm, key=np.round(w, 3).tolist(), jump=round(math.degrees(jump), 1), arm=np.round(ap, 3).tolist())
                    out.write(_j.dumps(row) + "\n"); out.flush()
        out.close(); print("P15 done", flush=True); return
    posts = eval(os.environ.get("SF_P15POST", "((0,0),(15,0),(30,0),(15,20),(15,-20),(30,20),(30,-20),(0,20),(0,-20))"))
    for lip in eval(os.environ["SF_P15LIP"]):
        for tip in eval(os.environ.get("SF_P15TIP", "(40,)")):
            for phi in eval(os.environ.get("SF_P15PHI", "range(-180,180,30)")):
                o, Ro = pan_frame(lip, phi, tip)
                G = Pose(o + Ro @ rp, Ro @ rR)
                best = None
                for fl, ro in posts:
                    sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
                    row, q, ap = _p15_solve(c, G, hq, sd, True)
                    sc_ = row["e"] + row["r"] + 5 * row["pen"]
                    if best is None or sc_ < best[0] - 0.5:
                        row.update(lip=list(lip), tip=tip, phi=phi, post=(fl, ro), score=round(sc_, 1), arm=np.round(ap, 3).tolist())
                        best = (sc_, row)
                    if sc_ < 3.0:
                        break
                out.write(_j.dumps(best[1]) + "\n"); out.flush()
    out.close(); print("P15 done", flush=True)


_F23 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F23(ctx)
    if E("SF_PROBE15", 0):
        S = [s for s in S if s.name in ("mon", "R_hold", "L_hold", "panmon")]
        for s_ in S:
            s_.until = None
        S.append(Step("p15", Call(probe15), lane="PC3"))
    return S


# ---------------- probe16 (wrap azimuth about the handle x pan poses: is there ONE wrap that serves floor hold, lift, carry and tip?) ----------------
def probe16(c):
    rp, rR = relw(c, "L", "dustpan")
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    hc = np.array([0.0, 0.09, 0.0])
    P = eval(os.environ["SF_P16P"])
    posts = eval(os.environ.get("SF_P16POST", "((0,0),(15,0),(30,0),(15,-20),(15,20))"))
    for dl in eval(os.environ.get("SF_P16D", "range(-180,180,30)")):
        Rd = rz(math.radians(dl))
        rp2, rR2 = hc + Rd @ (rp - hc), Rd @ rR
        _B["p15rel"] = (rp2, rR2)
        out = []
        for nm, lip, phi, tip, pst in P:
            o, Ro = pan_frame(lip, phi, tip)
            best = None
            for fl, ro in (pst or posts):
                sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
                row, q, ap = _p15_solve(c, Pose(o + Ro @ rp2, Ro @ rR2), hq, sd, True)
                sc_ = row["e"] + row["r"] + 5 * row["pen"]
                if best is None or sc_ < best[0] - 0.5:
                    best = (sc_, fl, ro, row)
                if sc_ < 3.0:
                    break
            out.append("%s %d(%d,%d)b%d/w%.2f" % (nm, round(best[0]), best[1], best[2], best[3]["pan_body"][0], best[3]["wrist"][2]))
        print("P16 d", dl, " ".join(out), flush=True)


_F24 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F24(ctx)
    if E("SF_PROBE16", 0):
        S = [s for s in S if s.name in ("mon", "R_hold", "L_hold", "panmon")]
        for s_ in S:
            s_.until = None
        S.append(Step("p16", Call(probe16), lane="PC3"))
    return S


# ---------------- probe17 (whole-body IK, trunk free: level lift / swing at the sweep pose) ----------------
def probe17(c):
    rp, rR = relw(c, "L", "dustpan"); _B["p15rel"] = (rp, rR); _B["p15trunk"] = True
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    M, m = _pan_axis(c)
    az0 = math.degrees(math.atan2(m[1], m[0]))
    print("P17 lip", np.round(M, 3).tolist(), "az", round(az0, 1), "trunk cmd", {n: round(math.degrees(float(c.cmd.targets[c.cmd.index[n]])), 1) for n in c.cmd.index if n.split("_")[0] in ("Spine1", "Spine2", "Chest")}, flush=True)
    for xy in eval(os.environ.get("SF_P17XY", "(None,)")):
        L = M if xy is None else np.array(xy, float)
        for tip in eval(os.environ.get("SF_P17TIP", "(0,)")):
            for phi in eval(os.environ.get("SF_P17PHI", "(None,90,120,150,180,-150,-120,-90)")):
                ph = az0 if phi is None else phi
                out = []; sd = dict(seed0)
                for z in eval(os.environ.get("SF_P17Z", "(0.02,0.09,0.18,0.27,0.36,0.45)")):
                    o, Ro = pan_frame((L[0], L[1], z), ph, tip)
                    row, q, ap = _p15_solve(c, Pose(o + Ro @ rp, Ro @ rR), hq, sd, False)
                    s1 = row["e"] + row["r"] + 5 * row["pen"]
                    if s1 > 5:
                        row2, q2, ap2 = _p15_solve(c, Pose(o + Ro @ rp, Ro @ rR), hq, sd, True)
                        if row2["e"] + row2["r"] + 5 * row2["pen"] < s1:
                            row, q, ap = row2, q2, ap2
                    s1 = row["e"] + row["r"] + 5 * row["pen"]
                    if s1 < 10:
                        sd.update(q)
                    tr = {n: round(math.degrees(v)) for n, v in q.items() if not n.startswith("L_")}
                    fl = sum(v for n, v in tr.items() if n.endswith("flex")); ro = sum(v for n, v in tr.items() if n.endswith("rot")); la = sum(v for n, v in tr.items() if n.endswith("lat"))
                    out.append("z%.2f %d[f%d r%d l%d]b%d/w%.2f/m%s" % (z, round(s1), fl, ro, la, row["pan_body"][0], row["wrist"][2], row["mar"][0][0] if row["mar"] else "-"))
                print("P17 xy", None if xy is None else list(xy), "tip", tip, "phi", round(ph), " ".join(out), flush=True)
    _B["p15trunk"] = False


_F25 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F25(ctx)
    if E("SF_PROBE17", 0):
        S = [s for s in S if s.name in ("mon", "R_hold", "L_hold", "panmon")]
        for s_ in S:
            s_.until = None
        S.append(Step("p17", Call(probe17), lane="PC3"))
    return S


# ---------------- route stage (SF_ROUTE=[(name, T, [(x, y, z, phi, tip), ...]), ...]; SF_RTRUNK=[(name, flex, rot, T, after), ...]) ----------------
def _route_poses(keys):
    def f(c, pp, PR):
        return [pan_frame(k[:3], k[3], k[4]) for k in keys]
    return f


_F26 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F26(ctx)
    if "SF_ROUTE" not in os.environ:
        return S
    S = [s for s in S if s.name not in ("w_end", "pn2")]
    prev = "L_keep" if any(s.name == "L_keep" for s in S) else None
    prev = os.environ.get("SF_RAFTER", prev)  # start the route after another step (e.g. R_back: broom out of the pan)
    for nm, T, keys in eval(os.environ["SF_ROUTE"]):
        S.append(Step("L_" + nm, L5(nm, T, _route_poses(keys)), lane="L", after=prev))
        S.append(Step("pc_" + nm, Call(pan_count(nm)), lane="PC2", after="L_" + nm))
        S.append(Step("bc_" + nm, Call(bin_count(nm)), lane="PC4", after="L_" + nm))
        prev = "L_" + nm
    for nm, fl, ro, T, aft in eval(os.environ.get("SF_RTRUNK", "[]")):
        sk = TrunkSched(fl, ro, T); sk.name = nm
        S.append(Step(nm, sk, lane="B", after=(aft if any(s.name == aft for s in S) else None)))
    for s_ in S:
        if s_.name == "L_hold":
            s_.until = lambda c, a=prev: _st(c, a) == "done"
        if s_.name == "L_rel":
            s_.after = prev
    if E("SF_RNOREL", 1):
        S = [s for s in S if s.name not in ("L_rel", "L_home", "T_end")]
        S.append(Step("w_end", Wait(1.0), lane="B2", after=prev))
    return S


# ---------------- broom back lifts the head straight up first (SF_BACKUP m), so it does not sweep across the pan ----------------
_RS9 = R_seg


def R_seg(name):  # noqa: F811
    if name == "back" and E("SF_BACKUP", 0.0) > 0:
        def f(c):
            out = _RS9(name)(c)
            if not _B.get("raw"):
                return out
            p, R = PL.obj_frame(c, "broom")
            return [(np.array(p, float) + np.array([0.0, 0.0, E("SF_BACKUP", 0.0)]), np.array(R, float))] + list(out)
        return f
    return _RS9(name)


# ---------------- start the route SF_RDELAY s after R_back STARTS (broom lifted out of the pan first: SF_BACKUP) ----------------
_F27 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F27(ctx)
    if "SF_RDELAY" not in os.environ or "SF_ROUTE" not in os.environ:
        return S
    rb = next((s for s in S if s.name == "R_back"), None)
    S.append(Step("rmark", Call(lambda c: _B.__setitem__("rb_t", c.t)), lane="PC5", after=(rb.after if rb else None)))
    first = "L_" + eval(os.environ["SF_ROUTE"])[0][0]
    for s_ in S:
        if s_.name == first or (s_.name.startswith("T_r") and s_.after == "R_back"):
            s_.after = None
            s_.when = lambda c: "rb_t" in _B and c.t >= _B["rb_t"] + E("SF_RDELAY", 1.5)
    return S


# ---------------- probe18 (re-grip wrap x CHAINED lift / carry / tip from the set-down pan; prints error + joint jump per knot) ----------------
def _p18_wrap(c):
    if "p18w" not in _B:
        _B["p18w"] = CW.CylWrap(c, "L", 0.011, 0.30, gamma=(E("SF_LGAM", 60.0),), thumb_side=E("SF_P18TS", -1.0), palm_az=0.0, pF=eval(os.environ.get("SF_LPF", "(0.075, 0.09, 0.105)")))
    return _B["p18w"]


def _p18_rel(c, daz, H):
    wl = _p18_wrap(c)
    hl = pan_geo(c)
    G = wl.wrist_pose(np.array([hl[0], hl[1], H]), rz(math.radians(daz)))
    return np.array(G.p, float), np.array(G.R, float)


def probe18(c):
    pp, PR = PL.obj_frame(c, "dustpan"); pp, PR = np.array(pp, float), np.array(PR, float)
    wl = _p18_wrap(c); hq = wl.q(1.0)
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    rp0, rR0 = relw(c, "L", "dustpan")
    print("P18 pan", np.round(pp, 3).tolist(), "yaw", round(math.degrees(math.atan2(-PR[1, 1], -PR[0, 1])), 1), "L", {k_: (np.round(v_, 3).tolist() if hasattr(v_, "tolist") else v_) for k_, v_ in _B.get("L", {}).items() if k_ in ("az", "hc")}, "rel0", np.round(rp0, 3).tolist(), flush=True)
    keys = eval(os.environ["SF_P18K"])
    fl0, ro0 = eval(os.environ.get("SF_P18T0", "(15,-20)"))
    for H in eval(os.environ.get("SF_P18H", "(0.74,)")):
        for daz in eval(os.environ.get("SF_P18D", "range(-180,180,30)")):
            rp, rR = (rp0, rR0) if daz == "cur" else _p18_rel(c, daz, H)
            _B["p15rel"] = (rp, rR)
            for mode in ("seed", "rst"):
                sd = dict(seed0); sd.update(_trunk_post(fl0, ro0))
                out, qprev, worst, wj = [], None, 0.0, 0.0
                for i, k in enumerate([None] + list(keys)):
                    if k is None:
                        o, Ro, fl, ro = pp, PR, fl0, ro0
                    else:
                        o, Ro = pan_frame(k[:3], k[3], k[4]); fl, ro = k[5], k[6]
                    sd.update(_trunk_post(fl, ro))
                    row, q, ap = _p15_solve(c, Pose(o + Ro @ rp, Ro @ rR), hq, sd, (i == 0 and mode == "rst"))
                    s1 = row["e"] + row["r"] + 5 * row["pen"]
                    jump = 0.0 if qprev is None else max(abs(math.degrees(q[n] - qprev[n])) for n in q if n in qprev and n.startswith("L_"))
                    if i > 0 and s1 > 8:
                        row2, q2, ap2 = _p15_solve(c, Pose(o + Ro @ rp, Ro @ rR), hq, sd, True)
                        s2 = row2["e"] + row2["r"] + 5 * row2["pen"]
                        j2 = max(abs(math.degrees(q2[n] - qprev[n])) for n in q2 if n in qprev and n.startswith("L_"))
                        out.append("[r%d j%d]" % (round(s2), round(j2)))
                    sd.update(q); qprev = q
                    worst = max(worst, s1 if i > 0 else 0.0); wj = max(wj, jump)
                    out.append("%d/j%d/b%d/w%.2f/m%s" % (round(s1), round(jump), row["pan_body"][0], row["wrist"][2], row["mar"][0][0] if row["mar"] else "-"))
                print("P18 H", H, "d", daz, mode, "worst", round(worst), "jmax", round(wj), " ".join(out), flush=True)


_F28 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F28(ctx)
    if E("SF_PROBE18", 0):
        S = [s for s in S if s.name in ("mon",)]
        S.append(Step("p18", Call(probe18), lane="PC3"))
    return S


# ---------------- probe19 = probe18 over several chains (keys (x, y, z, phi, tip[, flex, rot])), interpolated, trunk free optional ----------------
def _interp_keys(k0, keys, n):
    L = len(keys[0])
    out, a = [], np.array(list(k0[:5]) + list(k0[5:L]), float)
    for k in keys:
        b = np.array(k[:L], float)
        d = b - a; d[3] = (d[3] + 180.0) % 360.0 - 180.0
        m = max(1, int(math.ceil(max(abs(d[3]) / n[0], np.linalg.norm(d[:3]) / n[1], abs(d[4]) / n[0]))))
        for j in range(1, m + 1):
            out.append(tuple(a + d * j / m))
        a = a + d
    return out


def probe19(c):
    pp, PR = PL.obj_frame(c, "dustpan"); pp, PR = np.array(pp, float), np.array(PR, float)
    wl = _p18_wrap(c); hq = wl.q(1.0)
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") or n.split("_")[0] in ("Spine1", "Spine2", "Chest")}
    lip0 = pp + PR @ np.array([0.0, -0.11, 0.0])
    ph0 = math.degrees(math.atan2(-PR[1, 1], -PR[0, 1]))
    k0 = (lip0[0], lip0[1], lip0[2], ph0, 0.0) + tuple(eval(os.environ.get("SF_P18T0", "(15,-20)")))
    _B["p15trunk"] = bool(E("SF_P19TK", 1))
    stp = eval(os.environ.get("SF_P19N", "(10.0, 0.06)"))
    chains = eval(os.environ["SF_P19C"])
    for H in eval(os.environ.get("SF_P18H", "(0.74,)")):
        for daz in eval(os.environ.get("SF_P18D", "range(-180,180,30)")):
            rp, rR = _p18_rel(c, daz, H)
            _B["p15rel"] = (rp, rR)
            for cn, keys in chains.items():
                ks = [None] + _interp_keys(k0, keys, stp)
                sd = dict(seed0); out, qprev, worst, wj, wjs = [], dict(seed0), 0.0, 0.0, 0.0
                rows = []
                for i, k in enumerate(ks):
                    o, Ro = (pp, PR) if k is None else pan_frame(k[:3], k[3], k[4])
                    if not _B["p15trunk"]:
                        sd.update(_trunk_post(*(k0[5:7] if k is None else k[5:7])))
                    best = None
                    for rs in ((False, True) if i == 0 else (False,)):
                        row, q, ap = _p15_solve(c, Pose(o + Ro @ rp, Ro @ rR), hq, sd, rs)
                        s1 = row["e"] + row["r"] + 5 * row["pen"]
                        if best is None or s1 < best[0] - 1.0:
                            best = (s1, row, q)
                    s1, row, q = best
                    jump = 0.0 if qprev is None else max(abs(math.degrees(q[n] - qprev[n])) for n in q if n in qprev)
                    sd.update(q); qprev = q
                    tr = {n: math.degrees(v) for n, v in q.items() if not n.startswith("L_")}
                    fl = sum(v for n, v in tr.items() if n.endswith("flex")); ro = sum(v for n, v in tr.items() if n.endswith("rot"))
                    worst = max(worst, s1); wj = max(wj, jump)
                    out.append("%d/j%d/f%d,r%d/b%d/w%.2f,%.2f,%.2f" % (round(s1), round(jump), fl, ro, row["pan_body"][0], row["wrist"][0], row["wrist"][1], row["wrist"][2]))
                    rows.append(dict(k=None if k is None else [round(x, 3) for x in k], s=round(s1, 1), q={n: round(v, 4) for n, v in q.items()}, wrist=row["wrist"], sh=row["sh"], mar=row["mar"][:2], pb=row["pan_body"]))
                print("P19 H", H, "d", daz, cn, "worst", round(worst), "jmax", round(wj), " ".join(out), flush=True)
                if os.environ.get("SF_P19OUT"):
                    with open(os.environ["SF_P19OUT"], "a") as fh:
                        fh.write(json.dumps(dict(H=H, d=daz, chain=cn, worst=worst, jmax=wj, rows=rows)) + "\n")
    _B["p15trunk"] = False


_F29 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F29(ctx)
    if E("SF_PROBE19", 0):
        S = [s for s in S if s.name in ("mon",)]
        S.append(Step("p19", Call(probe19), lane="PC3"))
    return S


# ---------------- re-grip on the set-down pan + second route (SF_RG=1) ----------------
def _rg_solve(c, G, hq, sd, tag, tol=6.0, trunk=False):
    e, r, pen, q = gsolve(c, "L", G, hq, "dustpan", seed=sd, restarts=False, trunk=trunk)
    s1, jump = e + r + 5 * pen, 0.0
    if s1 > tol:
        e2, r2, pen2, q2 = gsolve(c, "L", G, hq, "dustpan", seed=sd, restarts=True, trunk=trunk)
        j2 = max(abs(math.degrees(q2[n] - sd.get(n, q2[n]))) for n in q2)
        if e2 + r2 + 5 * pen2 < s1 - 1.0 and j2 < E("SF_RGJMAX", 45.0):
            jump, q, s1 = j2, q2, e2 + r2 + 5 * pen2
        else:
            print("RGSOLVE", tag, "restart rejected: err", round(e2 + r2 + 5 * pen2, 1), "jump", round(j2), flush=True)
    print("RGSOLVE", tag, round(c.t, 2), "err", round(s1, 1), "jump", round(jump), flush=True)
    return s1, q


def _rg_exit(c):
    wl = _p18_wrap(c)
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k._fk()
    Wp, WR = np.array(k.wrist("L").p), np.array(k.wrist("L").R)
    seed = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") or n in _trunk_post()}
    out = []
    for i, m in enumerate(eval(os.environ.get("SF_RGEX", "(0.03, 0.06)"))):
        G = Pose(Wp - WR @ wl.approach_local * m, WR)
        s1, q = _rg_solve(c, G, wl.q(-1.0), seed, "exit%d" % i)
        seed.update(q); out.append({**q, **wl.q(-1.0)})
    return out


def _rg_knots(c):
    wl = _p18_wrap(c)
    p, R = PL.obj_frame(c, "dustpan"); p, R = np.array(p, float), np.array(R, float)
    hl = pan_geo(c)
    a0, h0 = E("SF_RGA0", 105.0), E("SF_RGH0", 0.74)
    a1, h1 = E("SF_RGD", 150.0), E("SF_RGH", 0.68)
    wb = bool(E("SF_RGWB", 1))
    seed = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") or n in TRUNK}
    if not wb:
        seed.update(_trunk_post(*eval(os.environ.get("SF_RGTR", "(30,-25)"))))
    nv = int(E("SF_RGNV", 3))
    out = []
    for i in range(1, nv + 1):
        u = i / nv
        a, h = a0 + u * (a1 - a0), h0 + u * (h1 - h0)
        G = wl.wrist_pose(p + R @ np.array([hl[0], hl[1], h]), R @ rz(math.radians(a)), back=wl.standoff + E("SF_RGARC", 0.02) * math.sin(math.pi * u))
        s1, q = _rg_solve(c, G, wl.q(-1.0), seed, "via%d" % i, trunk=wb)
        seed.update(q); out.append({**q, **wl.q(-1.0)})
    for i, (b, hs) in enumerate(((0.03, -1.0), (E("SF_RGBACK", 0.0), 0.0))):
        G = wl.wrist_pose(p + R @ np.array([hl[0], hl[1], h1]), R @ rz(math.radians(a1)), back=b)
        s1, q = _rg_solve(c, G, wl.q(hs), seed, "seat%d" % i, trunk=wb)
        seed.update(q); out.append({**q, **wl.q(hs)})
    _B["rg_knots"] = out
    return out


def _lsol_wb(c, G, seed):
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    sd = dict(seed) if seed else {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") or n in TRUNK}
    for n in TRUNK:
        sd.setdefault(n, float(c.cmd.targets[c.cmd.index[n]]))
    e, r, pen, q = _wbsolve(c, G, hq, sd)
    for n in TRUNK:
        q.setdefault(n, sd[n])
    return e + r + 5 * pen, {n: v for n, v in q.items() if n.startswith("L_") or n in TRUNK}


def _wbsolve(c, G, hq, sd):
    """whole-body (left arm + trunk) solve with the trunk kept from leaning back / sideways (SF_WBFL, SF_WBLAT deg per joint) and pulled
    toward the seed (continuity, SF_WBCONT)."""
    k = c.kin
    ko = k.default_keep_outs(c.scene, "L", grasp=_gb(("dustpan",)), cross_body=True, mounted="geom", containers="exact")
    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(sd)
    fl0, fl1 = eval(os.environ.get("SF_WBFL", "(0.0, 25.0)")); la = E("SF_WBLAT", 4.0)
    tb = {}
    for n in TRUNK:
        if n.endswith("flex"):
            tb[n] = (math.radians(fl0), math.radians(fl1))
        elif n.endswith("lat"):
            tb[n] = (-math.radians(la), math.radians(la))
        elif n.endswith("rot") and "SF_WBRO" in os.environ:  # bounded trunk rotation (per joint; Spine1 <= 5)
            r_ = min(E("SF_WBRO", 12.5), 5.0) if n.startswith("Spine1") else E("SF_WBRO", 12.5)
            tb[n] = (-math.radians(r_), math.radians(r_))
    wc = E("SF_WBCONT", 0.05)
    sol = k.solve("L", G, keep_out=ko, hand_q=hq, iters=200, restarts=False, err="final", trunk=True, trunk_bounds=tb,
                  q_cont=({n: v for n, v in sd.items() if n.startswith("L_") or n in TRUNK} if wc > 0 else None), w_cont=wc)
    k.sync(c.obs["mj_qpos"])
    q = {n: v for n, v in sol.targets.items() if (n.startswith("L_") or n in TRUNK) and n not in hq}
    return sol.pos_err_true_m * 1e3, math.degrees(sol.rot_err_true_rad), 1e3 * sol.penetration_m, q


def L5wb(nm, T, poses):
    """L5 with a whole-body (arm + trunk) re-solve, seeded from the last solution (continuation along the probe19 chain)."""
    def pf(c):
        pp, PR = PL.obj_frame(c, "dustpan")
        return [(np.array(p, float), np.array(R, float), False) for p, R in poses(c, np.array(pp, float), np.array(PR, float))]
    return TS.ToolServo("L", pf, T, lambda c: PL.obj_frame(c, "dustpan"), _lsol_wb, dt=E("SF_SDT", 0.2), alpha=E("SF_LALPHA", 0.2),
                        floor=None, stiff={"L_arm": E("SF_ST", 1.0)}, name="L_" + nm, log=servo_log, press_step=E("SF_LPSTEP", 0.001))


_F30 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F30(ctx)
    if not E("SF_RG", 0) or "SF_ROUTE" not in os.environ:
        return S
    last = "L_" + eval(os.environ["SF_ROUTE"])[-1][0]
    S = [s for s in S if s.name not in ("w_end",)]
    wl = lambda c: _p18_wrap(c)  # noqa: E731
    S.append(Step("L_open", CW.CylRelease("L", wl, E("SF_RGOT", 0.5), name="L_open"), lane="L_hand", after=last))
    S.append(Step("L_rx", JPath("L", _rg_exit, E("SF_RGXT", 0.6), name="L_rx"), lane="L", after="L_open"))
    S.append(Step("L_rg", JPath("L", _rg_knots, E("SF_RGT", 1.8), name="L_rg"), lane="L", after="L_rx"))
    fl, ro = eval(os.environ.get("SF_RGTR", "(30,-25)"))
    sk = TrunkSched(fl, ro, E("SF_RGT", 1.8)); sk.name = "T_rg"
    if not E("SF_RGWB", 1):
        S.append(Step("T_rg", sk, lane="B", after="L_rx"))
    S.append(Step("L_grasp2", CW.CylGrasp("L", "dustpan", wl, targets=dict(thumb=6, index=3, middle=3, ring=3, little=2), name="L_grasp2"), lane="L", after="L_rg"))
    S.append(Step("pc_rg", Call(pan_count("rg")), lane="PC2", after="L_grasp2"))
    prev = "L_grasp2"
    for nm, T, keys in eval(os.environ.get("SF_ROUTE2", "[]")):
        S.append(Step("L_" + nm, L5wb(nm, T, _route_poses(keys)) if E("SF_R2WB", 1) else L5(nm, T, _route_poses(keys)), lane="L", after=prev))
        S.append(Step("pc_" + nm, Call(pan_count(nm)), lane="PC2", after="L_" + nm))
        S.append(Step("bc_" + nm, Call(bin_count(nm)), lane="PC4", after="L_" + nm))
        prev = "L_" + nm
    for nm, fl_, ro_, T, aft in eval(os.environ.get("SF_RTRUNK2", "[]")):
        sk = TrunkSched(fl_, ro_, T); sk.name = nm
        S.append(Step(nm, sk, lane="B", after=aft))
    hold_end = prev
    S.append(Step("L_hold2", CW.CylHold("L", "dustpan"), lane="L_hand", after="L_grasp2", until=lambda c, a=hold_end: _st(c, a) == "done"))
    if E("SF_RGREL", 0):
        S.append(Step("L_rel2", CW.CylRelease("L", wl, 0.6, name="L_rel2"), lane="L_hand", after="L_hold2"))
        S.append(Step("L_home2", JH.JointHome("L", scene=("dustpan", "bin"), retreat=_exit_vec("L", "dustpan", E("SF_HRETM_L", 0.07)), retreat_m=E("SF_HRETM_L", 0.07), retreat_T=E("SF_HRETT", 0.6)), lane="L", after="L_rel2"))
        sk = TrunkSched(0.0, 0.0, E("SF_TEND", 2.5)); sk.name = "T_end2"
        S.append(Step("T_end2", sk, lane="B", after="L_home2"))
        S.append(Step("pn3", Call(pan_count("end")), lane="PC2", after="T_end2"))
        S.append(Step("w_end", Wait(1.5), lane="B2", after="T_end2"))
    else:
        S.append(Step("w_end", Wait(1.0), lane="B2", after=prev))
    return S


# ---------------- dev resume at a later snapshot: drop the steps already done (SF_DONE="(names)") ----------------
_F31 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F31(ctx)
    if os.environ.get("SF_DONE") and os.environ.get("SF_RESUME"):
        dn = set(eval(os.environ["SF_DONE"]))
        S = [s for s in S if s.name not in dn]
        for s_ in S:
            if s_.after in dn:
                s_.after = None
            if s_.name in ("T_r1",) or (s_.when is not None and s_.name.startswith("L_") and s_.name[2:] in [r[0] for r in eval(os.environ.get("SF_ROUTE", "[]"))]):
                s_.when = None
        print("SF_DONE kept", [s.name for s in S], flush=True)
    return S


# ---------------- re-grip knots v2: the new wrap's seat is on another arm branch: solve it with restarts, chain back out, reconfigure in free space ----------------
def _hand_handle_gap(c, qa, qb, n=9):
    """min distance (m) of the left hand / forearm bodies to the pan handle segment along the linear joint path qa -> qb."""
    k = c.kin
    p, R = PL.obj_frame(c, "dustpan"); p, R = np.array(p, float), np.array(R, float)
    hl = pan_geo(c)
    a, b = p + R @ np.array([hl[0], hl[1], 0.08]), p + R @ np.array([hl[0], hl[1], 0.92])
    pan_c = p + R @ np.array([0.0, 0.0, 0.03])
    bodies = [i for i in range(k.m.nbody) if k._body_names[i].startswith(("LeftHand", "LeftForeArm"))]
    best = (9.0, "")
    for j in range(n + 1):
        u = j / n
        q = {nm: qa[nm] + u * (qb[nm] - qa[nm]) for nm in qb if nm in qa}
        k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(q); k._fk()
        for i in bodies:
            x = np.array(k.d.xpos[i], float)
            t = float(np.clip((x - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1))
            dd = np.linalg.norm(x - (a + t * (b - a)))
            dp = np.linalg.norm((x - pan_c)[:2]) if x[2] < 0.15 else 9.0
            if min(dd, dp) < best[0]:
                best = (min(dd, dp), k._body_names[i])
    k.sync(c.obs["mj_qpos"])
    return best


def _rg_knots2(c):
    wl = _p18_wrap(c)
    p, R = PL.obj_frame(c, "dustpan"); p, R = np.array(p, float), np.array(R, float)
    hl = pan_geo(c)
    a1, h1 = E("SF_RGD", 150.0), E("SF_RGH", 0.68)
    wb = bool(E("SF_RGWB", 1))
    cur = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") or n in TRUNK}
    hc = p + R @ np.array([hl[0], hl[1], h1]); Rw = R @ rz(math.radians(a1))
    # 1) the seat on the new wrap: best of seeded / restarts
    G = wl.wrist_pose(hc, Rw, back=E("SF_RGBACK", 0.0))
    e, r, pen, q0 = gsolve(c, "L", G, wl.q(0.0), "dustpan", seed=cur, restarts=False, trunk=wb)
    best = (e + r + 5 * pen, q0)
    for i in range(int(E("SF_RGNR", 4))):
        e, r, pen, q = gsolve(c, "L", G, wl.q(0.0), "dustpan", seed=cur, restarts=True, trunk=wb)
        if e + r + 5 * pen < best[0] - 0.5:
            best = (e + r + 5 * pen, q)
    seat = best[1]
    print("RG2 seat err", round(best[0], 1), "jump vs now", round(max(abs(math.degrees(seat[n] - cur[n])) for n in seat if n in cur)), flush=True)
    # 2) chain back out from the seat: 0.03, standoff, far (+ lift)
    out_rev, sd = [], dict(cur); sd.update(seat)
    for b, dz, hs in ((0.03, 0.0, -1.0), (wl.standoff, 0.0, -1.0), (wl.standoff + E("SF_RGFAR", 0.0), E("SF_RGUP", 0.22), -1.0)):
        G = wl.wrist_pose(hc, Rw, back=b); G = Pose(np.array(G.p) + np.array([0, 0, dz]), G.R)
        s1, q = _rg_solve(c, G, wl.q(hs), sd, "back%.2f" % b, trunk=wb)
        sd.update(q); out_rev.append({**q, **wl.q(hs)})
    # 3) the old branch: retreat from the present wrap along its approach line, then farther + up
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k._fk()
    Wp, WR = np.array(k.wrist("L").p), np.array(k.wrist("L").R)
    out, sd = [], dict(cur)
    for m, dz in ((0.03, 0.0), (0.06, 0.0), (0.06 + E("SF_RGFAR", 0.0), E("SF_RGUP", 0.22))):
        G = Pose(Wp - WR @ wl.approach_local * m + np.array([0, 0, dz]), WR)
        s1, q = _rg_solve(c, G, wl.q(-1.0), sd, "out%.2f" % m, trunk=False)
        sd.update(q); out.append({**q, **wl.q(-1.0)})
    if E("SF_RG2", 1) == 4:
        # via the arm's rest posture (hand open): branch A -> rest -> branch B, far knot chosen by the hand-handle gap
        init, an = np.asarray(c.info["init_targets"], float), list(c.info["actuator_names"])
        rest = {n: float(init[an.index(n)]) for n in out[1] if n in an and n.startswith("L_") and n not in wl.q(-1.0)}
        rest.update(wl.q(-1.0)); [rest.setdefault(n, cur.get(n, 0.0)) for n in out[1]]
        fr = float(E("SF_RGREST", 0.6))
        mid = {n: out[1][n] + fr * (rest[n] - out[1][n]) for n in out[1]}
        best = None
        sd_new = dict(cur); sd_new.update(out_rev[1])
        for b in eval(os.environ.get("SF_RGBS", "(0.06, 0.10, 0.14, 0.18)")):
            for dz in eval(os.environ.get("SF_RGDZS", "(-0.10, -0.05, 0.0, 0.05)")):
                G = wl.wrist_pose(hc, Rw, back=b); G = Pose(np.array(G.p) + np.array([0, 0, dz]), G.R)
                e, r, pen, qn = gsolve(c, "L", G, wl.q(-1.0), "dustpan", seed=sd_new, restarts=False, trunk=wb)
                if e + r + 5 * pen > 8:
                    continue
                qn = {**qn, **wl.q(-1.0)}
                for n in out[1]:
                    qn.setdefault(n, cur.get(n, 0.0))
                for n in out_rev[1]:
                    qn.setdefault(n, out_rev[1][n])
                mid2 = dict(mid); [mid2.setdefault(n, qn[n]) for n in qn]
                g = min(_hand_handle_gap(c, out[1], mid2)[0], _hand_handle_gap(c, mid2, qn)[0], _hand_handle_gap(c, qn, out_rev[1])[0])
                if best is None or g > best[0]:
                    best = (g, b, dz, qn, mid2)
        print("RG2 rest-route best gap mm", None if best is None else (round(best[0] * 1e3), best[1], best[2]), flush=True)
        K = out[:2] + [best[4], best[3]] + out_rev[:2][::-1] + [{**seat, **wl.q(0.0)}]
    elif E("SF_RG2", 1) == 3:
        # exit UP along the (vertical) handle and off its top, reconfigure above the pan, come down to the new standoff
        ax = R[:, 2]
        outs, sd = [], dict(cur)
        for dz in eval(os.environ.get("SF_RGUPS", "(0.10, 0.20, 0.28)")):
            G = Pose(Wp + ax * dz, WR)
            s1, q = _rg_solve(c, G, wl.q(-1.0), sd, "up%.2f" % dz, trunk=False)
            if s1 > 10:
                break
            sd.update(q); outs.append({**q, **wl.q(-1.0)})
        ups, sd = [], dict(cur); sd.update(out_rev[1])
        for dz in eval(os.environ.get("SF_RGUPS", "(0.10, 0.20, 0.28)")):
            G = wl.wrist_pose(hc, Rw, back=wl.standoff); G = Pose(np.array(G.p) + ax * dz, G.R)
            s1, q = _rg_solve(c, G, wl.q(-1.0), sd, "nup%.2f" % dz, trunk=wb)
            if s1 > 10:
                break
            sd.update(q); ups.append({**q, **wl.q(-1.0)})
        n_ = min(len(outs), len(ups))
        print("RG2 up levels", len(outs), len(ups), flush=True)
        K = outs[:n_] + ups[:n_][::-1] + out_rev[:2][::-1] + [{**seat, **wl.q(0.0)}]
    elif E("SF_RG2", 1) == 2:
        K = out_rev[::-1] + [{**seat, **wl.q(0.0)}]
    elif E("SF_RGSRCH", 1):
        # search the free-space pair (old-branch out knot, new-branch far knot) whose linear joint path keeps the hand farthest from the handle
        best = None
        sd_new = dict(cur); sd_new.update(out_rev[1])
        for b in eval(os.environ.get("SF_RGBS", "(0.10, 0.14, 0.18)")):
            for dz in eval(os.environ.get("SF_RGDZS", "(0.0, 0.08, 0.16)")):
                G = wl.wrist_pose(hc, Rw, back=b); G = Pose(np.array(G.p) + np.array([0, 0, dz]), G.R)
                e, r, pen, qn = gsolve(c, "L", G, wl.q(-1.0), "dustpan", seed=sd_new, restarts=False, trunk=wb)
                if e + r + 5 * pen > 8:
                    continue
                qn = {**qn, **wl.q(-1.0)}
                for n in out_rev[1]:
                    qn.setdefault(n, out_rev[1][n])
                for io, qo in enumerate(out[:2]):
                    qo2 = dict(qo); [qo2.setdefault(n, cur.get(n, 0.0)) for n in qn]
                    g1 = _hand_handle_gap(c, qo2, qn)[0]
                    g2 = _hand_handle_gap(c, qn, out_rev[1])[0]
                    sc_ = min(g1, g2)
                    if best is None or sc_ > best[0]:
                        best = (sc_, b, dz, io, qn)
        print("RG2 search best gap mm", None if best is None else (round(best[0] * 1e3), best[1], best[2], best[3]), flush=True)
        if best is not None:
            K = out[:best[3] + 1] + [best[4]] + out_rev[:2][::-1] + [{**seat, **wl.q(0.0)}]
        else:
            K = out + out_rev[::-1] + [{**seat, **wl.q(0.0)}]
    else:
        K = out + out_rev[::-1] + [{**seat, **wl.q(0.0)}]
    names = [n for n in K[-1]]
    for kq in K:
        for n in names:
            kq.setdefault(n, cur.get(n, 0.0))
    prev = dict(cur, **wl.q(-1.0))
    for i, kq in enumerate(K):
        g = _hand_handle_gap(c, prev, kq)
        big = {n: round(math.degrees(kq[n] - prev[n])) for n in kq if n in prev and abs(kq[n] - prev[n]) > math.radians(20)}
        print("RG2 seg", i, "gap mm", round(g[0] * 1e3), g[1], "big", big, flush=True)
        prev = kq
    _B["rg_knots"] = K
    return K


_F32 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F32(ctx)
    if E("SF_RG", 0) and E("SF_RG2", 1):
        S = [s for s in S if s.name != "L_rx"]
        for s_ in S:
            if s_.name == "L_rg":
                s_.skill = JPath("L", _rg_knots2, E("SF_RGT", 2.6), name="L_rg")
                s_.after = "L_open"
        if E("SF_RG2", 1) == 2:
            S.append(Step("L_rgh", JH.JointHome("L", T=E("SF_RGHT", 1.2), scene=("dustpan", "bin"), retreat=_exit_vec("L", "dustpan", E("SF_HRETM_L", 0.07)), retreat_m=E("SF_HRETM_L", 0.07), retreat_T=E("SF_HRETT", 0.6)), lane="L", after="L_open"))
            for s_ in S:
                if s_.name == "L_rg":
                    s_.after = "L_rgh"
    return S


# ---------------- probe20 = right-hand take of the standing pan + chained (whole-body) lift / carry / tip (SF_P20C chains, SF_P20D wraps) ----------------
def _wrap_side(c, side, ts):
    key = ("p20w", side, ts)
    if key not in _B:
        _B[key] = CW.CylWrap(c, side, 0.011, 0.30, gamma=(E("SF_P20GAM", 60.0),), thumb_side=ts, palm_az=0.0, pF=eval(os.environ.get("SF_LPF", "(0.075, 0.09, 0.105)")))
    return _B[key]


def _rel_side(c, side, ts, daz, H):
    wl = _wrap_side(c, side, ts)
    hl = pan_geo(c)
    G = wl.wrist_pose(np.array([hl[0], hl[1], H]), rz(math.radians(daz)))
    return np.array(G.p, float), np.array(G.R, float)


def probe20(c):
    side = os.environ.get("SF_P20S", "R")
    pp, PR = PL.obj_frame(c, "dustpan"); pp, PR = np.array(pp, float), np.array(PR, float)
    lip0 = pp + PR @ np.array([0.0, -0.11, 0.0]); ph0 = math.degrees(math.atan2(-PR[1, 1], -PR[0, 1]))
    k0 = (lip0[0], lip0[1], lip0[2], ph0, 0.0)
    stp = eval(os.environ.get("SF_P19N", "(10.0, 0.06)"))
    chains = eval(os.environ["SF_P20C"])
    cur = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith(side + "_") or n in TRUNK}
    for ts in eval(os.environ.get("SF_P20TS", "(-1.0, 1.0)")):
        wl = _wrap_side(c, side, ts); hq = wl.q(1.0)
        for H in eval(os.environ.get("SF_P20H", "(0.74,)")):
            for daz in eval(os.environ.get("SF_P20D", "range(-180,180,30)")):
                rp, rR = _rel_side(c, side, ts, daz, H)
                for cn, keys in chains.items():
                    ks = [None] + _interp_keys(k0, keys, stp)
                    sd = dict(cur); out, qprev, worst, wj = [], None, 0.0, 0.0
                    for i, k in enumerate(ks):
                        o, Ro = (pp, PR) if k is None else pan_frame(k[:3], k[3], k[4])
                        G = Pose(o + Ro @ rp, Ro @ rR)
                        best = None
                        for rs in ((False, True, True, True) if i == 0 else (False,)):
                            e, r, pen, q = gsolve(c, side, G, hq, "dustpan", seed=sd, restarts=rs, trunk=True)
                            s1 = e + r + 5 * pen
                            if best is None or s1 < best[0] - 0.5:
                                best = (s1, q)
                        s1, q = best
                        for n in TRUNK:
                            q.setdefault(n, sd.get(n, 0.0))
                        jump = 0.0 if qprev is None else max(abs(math.degrees(q[n] - qprev[n])) for n in q if n in qprev)
                        sd.update(q); qprev = dict(q)
                        tr = {n: math.degrees(v) for n, v in q.items() if n in TRUNK}
                        fl = sum(v for n, v in tr.items() if n.endswith("flex")); ro = sum(v for n, v in tr.items() if n.endswith("rot")); la = sum(v for n, v in tr.items() if n.endswith("lat"))
                        if i > 0:
                            worst = max(worst, s1); wj = max(wj, jump)
                        c.kin.sync(c.obs["mj_qpos"]); c.kin.set_commanded(c.cmd.targets); c.kin.set_commanded(sd); c.kin._fk()
                        wz = float(np.array(c.kin.wrist(side).p)[2]); c.kin.sync(c.obs["mj_qpos"])
                        out.append("%d/j%d/f%d,r%d,l%d/w%.2f" % (round(s1), round(jump), fl, ro, la, wz))
                    print("P20", side, "ts", ts, "H", H, "d", daz, cn, "worst", round(worst), "jmax", round(wj), " ".join(out), flush=True)


_F33 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F33(ctx)
    if E("SF_PROBE20", 0):
        S = [s for s in S if s.name in ("mon",)]
        S.append(Step("p20", Call(probe20), lane="PC3"))
    return S


# ---------------- probe21 = high-branch chains (re-grip seat -> lift -> candidates) with a BOUNDED trunk; COM vs the functional base ----------------
def _m9y_tb():
    fl0, fl1 = eval(os.environ.get("M9_FL", "(-1.5, 10.0)")); ro = E("M9_RO", 7.0); la = E("M9_LA", 2.0)
    tb = {}
    for n in TRUNK:
        if n.endswith("flex"):
            tb[n] = (math.radians(fl0), math.radians(fl1))
        elif n.endswith("lat"):
            tb[n] = (-math.radians(la), math.radians(la))
        elif n.endswith("rot"):
            r_ = min(ro, 5.0) if n.startswith("Spine1") else ro
            tb[n] = (-math.radians(r_), math.radians(r_))
    return tb


def _m9y_solve(c, G, hq, sd, restarts=False):
    k = c.kin
    ko = k.default_keep_outs(c.scene, "L", grasp=("dustpan", "bin"), cross_body=True, mounted="geom", containers="exact")
    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(sd)
    sol = k.solve("L", G, keep_out=ko, hand_q=hq, iters=200, restarts=restarts, err="final", trunk=True, trunk_bounds=_m9y_tb(),
                  q_cont={n: v for n, v in sd.items() if n.startswith("L_") or n in TRUNK}, w_cont=E("M9_WC", 0.05))
    q = {n: v for n, v in sol.targets.items() if (n.startswith("L_") or n in TRUNK) and n not in hq}
    return sol.pos_err_true_m * 1e3, math.degrees(sol.rot_err_true_rad), 1e3 * sol.penetration_m, q


_M9 = {}


def _m9y_eval(c, q, hq, full=False):
    import mujoco
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(q); k.set_commanded(hq); k._fk()
    m, d = k.m, k.d
    if "root" not in _M9:
        hid = m.body("Hips").id
        _M9["root"] = int(m.body_rootid[hid])
        _M9["bodies"] = [i for i in range(m.nbody) if int(m.body_rootid[i]) == _M9["root"]]
        _M9["mass"] = float(sum(m.body_mass[i] for i in _M9["bodies"]))
    bs = _M9["bodies"]
    cb = sum(m.body_mass[i] * d.xipos[i] for i in bs) / _M9["mass"]
    Wp, WR = np.array(k.wrist("L").p), np.array(k.wrist("L").R)
    rp, rR = _B["p15rel"]
    Rp = WR @ rR.T; op = Wp - Rp @ rp
    pcom = op + Rp @ np.array([0.0, 0.03, 0.20])          # pan COM (0.55 kg: pan 55 %, handle 45 % over z 0.08-0.92)
    mp = 0.55 + 0.006
    com = (cb * _M9["mass"] + pcom * mp) / (_M9["mass"] + mp)
    anc = np.array(eval(os.environ.get("M9_ANC", "(0.0005, -0.5105)")))
    box = eval(os.environ.get("M9_FBOS", "(-0.005, 0.146, -0.100, 0.099)"))
    ap, ml = com[1] - anc[1], com[0] - anc[0]
    marg = min(ap - box[0], box[1] - ap, ml - box[2], box[3] - ml)
    tr = {n: math.degrees(v) for n, v in q.items() if n in TRUNK}
    fl = sum(v for n, v in tr.items() if n.endswith("flex")); ro = sum(v for n, v in tr.items() if n.endswith("rot")); la = sum(v for n, v in tr.items() if n.endswith("lat"))
    mar = []
    for n, v in q.items():
        if n.startswith("L_") and n.split("_")[1] not in ("clav", "shoulder", "elbow", "forearm", "wrist"):
            continue
        try:
            a = m.actuator(n)
            if int(a.trntype[0]) != 0:
                continue
            lo, hi = m.jnt_range[int(a.trnid[0])]
            mar.append((round(math.degrees(min(v - lo, hi - v)), 1), n))
        except Exception:
            pass
    mar.sort()
    sh = np.array(k.body_pose("LeftArm").p)
    row = dict(w=np.round(Wp, 3).tolist(), sh=np.round(sh, 3).tolist(), com=np.round(com[:2], 4).tolist(), cb=np.round(cb[:2], 4).tolist(),
               ap=round(ap, 4), ml=round(ml, 4), marg=round(marg, 4), fl=round(fl, 1), ro=round(ro, 1), la=round(la, 1), mar=mar[:3],
               po=np.round(op, 4).tolist(), pR=np.round(Rp, 4).tolist())
    if full:
        arm, body = [], []
        for g in range(m.ngeom):
            if (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) == 0:
                continue
            bn = k._body_names[int(m.geom_bodyid[g])]
            if bn.startswith("LeftForeArm") or bn.startswith("LeftHand"):
                arm.append(g)
            elif int(m.body_rootid[int(m.geom_bodyid[g])]) == _M9["root"] and not bn.startswith("LeftArm"):
                body.append(g)

        def corners(g):
            cen, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            R = d.geom_xmat[g].reshape(3, 3)
            return [d.geom_xpos[g] + R @ (cen + h * np.array(s)) for s in ((-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1), (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1))]
        row["arm"] = np.round(np.array([p for g in arm for p in corners(g)]), 3).tolist()
        # body geoms as oriented boxes (for pan-body clearance offline)
        row["body"] = [dict(n=k._body_names[int(m.geom_bodyid[g])], p=np.round(d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ m.geom_aabb[g][:3], 4).tolist(),
                            R=np.round(d.geom_xmat[g].reshape(3, 3), 4).tolist(), h=np.round(m.geom_aabb[g][3:], 4).tolist()) for g in body]
    k.sync(c.obs["mj_qpos"])
    return row


def probe21(c):
    pp, PR = PL.obj_frame(c, "dustpan"); pp, PR = np.array(pp, float), np.array(PR, float)
    wl = _p18_wrap(c); hq = wl.q(1.0)
    H, daz = E("SF_RGH", 0.68), E("SF_RGD", 150.0)
    _B["p15rel"] = _p18_rel(c, daz, H)
    if os.environ.get("M9_REL"):
        _rl = json.load(open(os.environ["M9_REL"]))
        print("P21 REL nominal", np.round(_B["p15rel"][0], 4).tolist(), "-> measured", np.round(_rl["rp"], 4).tolist(), flush=True)
        _B["p15rel"] = (np.array(_rl["rp"], float), np.array(_rl["rR"], float))
    if E("M9_RELNOW", 0):
        _rn = relw(c, "L", "dustpan"); _B["p15rel"] = (np.array(_rn[0], float), np.array(_rn[1], float))
        print("P21 RELNOW", np.round(_B["p15rel"][0], 4).tolist(), flush=True)
    rp, rR = _B["p15rel"]
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") or n in TRUNK}
    # calibration: COM of the present state (no solve) vs the monitor's
    r0 = _m9y_eval(c, {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n in TRUNK}, {})
    ex = c.obs.get("extra") or {}
    print("P21 CAL kin_com", r0["cb"], "monitor com", np.round(np.asarray(ex.get("stance_com", [np.nan, np.nan]), float), 4).tolist(),
          "fbos", np.round(np.asarray(ex.get("stance_fbos", [np.nan] * 4), float), 3).tolist(), "margin", ex.get("stance_margin"), flush=True)
    lip0 = pp + PR @ np.array([0.0, -0.11, 0.0])
    ph0 = math.degrees(math.atan2(-PR[1, 1], -PR[0, 1]))
    k0 = (lip0[0], lip0[1], lip0[2], ph0, 0.0)
    stp = eval(os.environ.get("SF_P19N", "(10.0, 0.06)"))
    pre = eval(os.environ.get("M9_PRE", "[(-0.22,0.06,0.08,135,-3),(-0.25,0.0,0.22,175,-6)]"))
    out = open(os.environ["M9_OUT"], "a")
    # prefix chain (seat + lift), solved once
    sd = dict(seed0)
    o, Ro = pp, PR
    best = None
    for rs in (False, True):
        e, r, pen, q = _m9y_solve(c, Pose(o + Ro @ rp, Ro @ rR), hq, sd, rs)
        s1 = e + r + 5 * pen
        if best is None or s1 < best[0] - 1.0:
            best = (s1, q)
    sd.update(best[1]); worst = best[0]
    ks = _interp_keys(k0, pre, stp) if pre else []
    qprev = dict(best[1]); wj = 0.0
    for k_ in ks:
        o, Ro = pan_frame(k_[:3], k_[3], k_[4])
        e, r, pen, q = _m9y_solve(c, Pose(o + Ro @ rp, Ro @ rR), hq, sd)
        s1 = e + r + 5 * pen
        wj = max(wj, max(abs(math.degrees(q[n] - qprev[n])) for n in q if n in qprev)); qprev = q
        worst = max(worst, s1); sd.update(q)
    rl = _m9y_eval(c, sd, hq)
    print("P21 PRE seat", round(best[0], 1), "worst", round(worst, 1), "jmax", round(wj), "lift-end", rl["w"], "fl", rl["fl"], "ro", rl["ro"], "marg", rl["marg"], flush=True)
    sdl = dict(sd); kl = ks[-1] if ks else k0
    if os.environ.get("M9_SEEDQ"):
        sdl = dict(seed0); sdl.update(json.loads(os.environ["M9_SEEDQ"])); kl = tuple(eval(os.environ["M9_K0"]))
        rl = _m9y_eval(c, sdl, hq)
        print("P21 SEEDQ k0", kl, "w", rl["w"], "fl", rl["fl"], "ro", rl["ro"], "la", rl["la"], "marg", rl["marg"], flush=True)
    for cn, keys in eval(os.environ["M9_C"]).items():
        sd = dict(sdl); qprev = dict(sdl); worst, wj, rows = 0.0, 0.0, []
        kk = _interp_keys(kl, keys, stp)
        for i, k_ in enumerate(kk):
            o, Ro = pan_frame(k_[:3], k_[3], k_[4])
            e, r, pen, q = _m9y_solve(c, Pose(o + Ro @ rp, Ro @ rR), hq, sd)
            s1 = e + r + 5 * pen
            j = max(abs(math.degrees(q[n] - qprev[n])) for n in q if n in qprev); qprev = q
            worst = max(worst, s1); wj = max(wj, j); sd.update(q)
            last = i == len(kk) - 1
            ev = _m9y_eval(c, sd, hq, full=last)
            ev.update(k=[round(x, 3) for x in k_], s=round(s1, 1), j=round(j, 1), e=round(e, 1), r=round(r, 1), pen=round(pen, 1),
                      q={n: round(math.degrees(v), 1) for n, v in q.items() if n in TRUNK or (n.startswith("L_") and n.split("_")[1] in ("clav", "shoulder", "elbow", "forearm", "wrist"))})
            rows.append(ev)
        fin = rows[-1]
        mm = min(r_["marg"] for r_ in rows)
        print("P21X", cn, "maxfl", max(r_["fl"] for r_ in rows), "maxro", max(abs(r_["ro"]) for r_ in rows), "maxla", max(abs(r_["la"]) for r_ in rows),
              "per-knot s", [r_["s"] for r_ in rows], "marg", [round(r_["marg"] * 1e3) for r_ in rows], flush=True)
        print("P21", cn, "worst", round(worst, 1), "jmax", round(wj), "minmarg", round(mm, 3), "end s", fin["s"], "w", fin["w"], "sh", fin["sh"], "fl", fin["fl"], "ro", fin["ro"], "marg", fin["marg"],
              "mar", fin["mar"][:2], flush=True)
        out.write(json.dumps(dict(chain=cn, worst=worst, jmax=wj, rows=rows)) + "\n"); out.flush()
    out.close()


def probe22(c):
    """grid of END poses (lip x, y, z, az, tip) solved from the seed posture WITH restarts (any branch); bounded trunk."""
    wl = _p18_wrap(c); hq = wl.q(1.0)
    _rl = json.load(open(os.environ["M9_REL"])); _B["p15rel"] = (np.array(_rl["rp"], float), np.array(_rl["rR"], float))
    rp, rR = _B["p15rel"]
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") or n in TRUNK}
    seed0.update(json.loads(os.environ["M9_SEEDQ"]))
    out = open(os.environ["M9_OUT"], "a")
    for x in eval(os.environ["M9_GX"]):
        for y in eval(os.environ["M9_GY"]):
            for az in eval(os.environ["M9_GA"]):
                for tip in eval(os.environ.get("M9_GT", "(40,)")):
                    z = E("M9_GZ", 0.45)
                    o, Ro = pan_frame((x, y, z), az, tip)
                    e, r, pen, q = _m9y_solve(c, Pose(o + Ro @ rp, Ro @ rR), hq, dict(seed0), restarts=bool(E("M9_RS", 1)))
                    ev = _m9y_eval(c, {**seed0, **q}, hq, full=bool(E("M9_FULL", 0)))
                    ev.update(k=[x, y, z, az, tip], s=round(e + r + 5 * pen, 1), e=round(e, 1), r=round(r, 1), pen=round(pen, 1),
                              q={n: round(math.degrees(v), 1) for n, v in q.items() if n in TRUNK or (n.startswith("L_") and n.split("_")[1] in ("clav", "shoulder", "elbow", "forearm", "wrist"))})
                    out.write(json.dumps(ev) + "\n"); out.flush()
    out.close()
    print("P22 done", flush=True)


_F91 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F91(ctx)
    if E("M9_PROBE21", 0):
        S = [s for s in S if s.name in ("mon",)]
        S.append(Step("p21", Call(probe21), lane="PC3"))
    if E("M9_PROBE22", 0):
        S = [s for s in S if s.name in ("mon",)]
        S.append(Step("p22", Call(probe22), lane="PC3"))
    return S


# ---------------- probe23 = END-pose reach per grip (wrap az about the handle x grip height) over the bin; bounded trunk ----------------
def probe23(c):
    wl = _p18_wrap(c); hq = wl.q(1.0)
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") or n in TRUNK}
    if os.environ.get("M9_SEEDQ"):
        seed0.update(json.loads(os.environ["M9_SEEDQ"]))
    out = open(os.environ["M9_OUT"], "a")
    bc = np.array(eval(os.environ.get("S23_BC", "(-0.41,-0.35)")), float)
    for H in eval(os.environ.get("S23_H", "(0.60,)")):
        for daz in eval(os.environ.get("S23_D", "range(0,360,30)")):
            _B["p15rel"] = _p18_rel(c, daz, H) if not E("S23_RELNOW", 0) else tuple(np.array(x, float) for x in relw(c, "L", "dustpan")); rp, rR = _B["p15rel"]
            best = None
            if E("S23_SEAT", 0):
                pp0, PR0 = PL.obj_frame(c, "dustpan"); pp0, PR0 = np.array(pp0, float), np.array(PR0, float)
                e0, r0, pen0, q0 = _m9y_solve(c, Pose(pp0 + PR0 @ rp, PR0 @ rR), hq, dict(seed0), restarts=True)
                ev0 = _m9y_eval(c, {**seed0, **q0}, hq)
                print("P23SEAT", H, daz, "e", round(e0, 1), "r", round(r0, 1), "pen", round(pen0, 1), "w", ev0["w"], "fl", ev0["fl"], "ro", ev0["ro"], "marg", ev0["marg"], flush=True)
            for az in eval(os.environ.get("S23_A", "(0,30,60,210,240,270,300,330)")):
                for tip in eval(os.environ.get("S23_T", "(35,)")):
                    for back, tw in [(b_, t_) for b_ in eval(os.environ.get("S23_BK", "(0.05,)")) for t_ in eval(os.environ.get("S23_TW", "(0.0,)"))]:
                        u = np.array([math.cos(math.radians(az)), math.sin(math.radians(az))])
                        xy = bc - back * u; z = E("S23_Z", 0.42)
                        o, Ro = pan_frame((xy[0], xy[1], z), az, tip, tw)
                        e, r, pen, q = _m9y_solve(c, Pose(o + Ro @ rp, Ro @ rR), hq, dict(seed0), restarts=bool(E("M9_RS", 1)))
                        ev = _m9y_eval(c, {**seed0, **q}, hq)
                        s1 = e + r + 5 * pen
                        row = dict(H=H, daz=daz, tw=tw, k=[round(xy[0], 3), round(xy[1], 3), z, az, tip], s=round(s1, 1), e=round(e, 1), r=round(r, 1), pen=round(pen, 1),
                                   w=ev["w"], fl=ev["fl"], ro=ev["ro"], la=ev["la"], marg=ev["marg"], mar=ev["mar"][:2])
                        out.write(json.dumps(row) + "\n"); out.flush()
                        if best is None or s1 < best["s"]:
                            best = row
            print("P23", H, daz, "best", best["k"], "s", best["s"], "w", best["w"], "fl", best["fl"], "ro", best["ro"], "la", best["la"], "marg", best["marg"], "mar", best["mar"], flush=True)
    out.close()


_S9JN23 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _S9JN23(ctx)
    if E("S23_PROBE", 0):
        S = [s for s in S if s.name in ("mon",)]
        S.append(Step("p23", Call(probe23), lane="PC3"))
    return S


# ---------------- probeX (tip-pose map for bin placement: lip / mouth azimuth / tip x trunk posture, bin keep-out dropped, posture cost) ----------------
def probeX(c):
    import json as _json
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _lib import posture as PO
    rp, rR = relw(c, "L", "dustpan")
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    k = c.kin
    ko0 = k.default_keep_outs(c.scene, "L", grasp=_gb(("dustpan",)), cross_body=True, mounted="geom", containers="exact")
    ko = [x for x in ko0 if "bin" not in repr(x)[:200]]
    print("PX ko", len(ko0), "->", len(ko), "rel", np.round(rp, 3).tolist(), flush=True)
    posts = eval(os.environ.get("PX_POST", "((0,0),(10,0),(0,-15),(10,-15))"))
    out = open(os.environ["PX_OUT"], "w")
    for tip in eval(os.environ.get("PX_TIP", "(45,)")):
        for phi in eval(os.environ.get("PX_PHI", "(-20,0,20)")):
            for lx in eval(os.environ.get("PX_X", "(-0.45,-0.35)")):
                for ly in eval(os.environ.get("PX_Y", "(-0.3,-0.15)")):
                    for lz in eval(os.environ.get("PX_Z", "(0.35,)")):
                        o, Ro = pan_frame((lx, ly, lz), phi, tip)
                        G = Pose(o + Ro @ rp, Ro @ rR)
                        best = None
                        for fl, ro in posts:
                            sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
                            k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(sd)
                            sol = k.solve("L", G, keep_out=ko, hand_q=hq, iters=200, restarts=True, err="final", trunk=False)
                            q = {n: v for n, v in sol.targets.items() if n.startswith("L_") and n not in hq}
                            qa = dict(sd); qa.update(q)
                            try:
                                terms = PO.posture_terms(qa, c, "L")
                                pc = PO.cost_of(terms); fl_ = PO.flags_of(terms)
                            except Exception as ex:  # noqa: BLE001
                                pc, fl_ = -1, repr(ex)[:80]
                            e = sol.pos_err_true_m * 1e3; r = math.degrees(sol.rot_err_true_rad); pen = 1e3 * sol.penetration_m
                            sc = e + r + 5 * pen + 3 * max(pc, 0)
                            row = {"tip": tip, "phi": phi, "lip": [lx, ly, lz], "post": [fl, ro], "e": round(e, 1), "r": round(r, 1), "pen": round(pen, 1),
                                   "pc": round(pc, 2), "flags": fl_, "wrist": np.round(G.p, 3).tolist(), "sc": round(sc, 1)}
                            if best is None or sc < best["sc"]:
                                best = row
                        k.sync(c.obs["mj_qpos"])
                        out.write(_json.dumps(best) + "\n"); out.flush()
                        print("PX", _json.dumps(best), flush=True)
    out.close()


_FX0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FX0(ctx)
    if E("SF_PROBEX", 0):
        S = [s for s in S if s.name in ("mon", "R_hold", "L_hold", "panmon")]
        for s_ in S:
            s_.until = None
        S.append(Step("px", Call(probeX), lane="PC3"))
    return S


# ---------------- probeY (re-grip spin about the handle axis x height: seat on the standing pan + tip over the bin) ----------------
def _spin_rel(rp, rR, s_deg, dh, ax=(0.0, 0.09)):
    Rz_ = rz(math.radians(s_deg))
    a = np.array([ax[0], ax[1], 0.0])
    p = Rz_ @ (np.array(rp, float) - a) + a + np.array([0.0, 0.0, dh])
    return p, Rz_ @ np.array(rR, float)


def _px_solve(c, G, hq, ko, sd):
    from _lib import posture as PO
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(sd)
    sol = k.solve("L", G, keep_out=ko, hand_q=hq, iters=200, restarts=True, err="final", trunk=False)
    q = {n: v for n, v in sol.targets.items() if n.startswith("L_") and n not in hq}
    qa = dict(sd); qa.update(q)
    terms = PO.posture_terms(qa, c, "L")
    pc = PO.cost_of(terms)
    e = sol.pos_err_true_m * 1e3; r = math.degrees(sol.rot_err_true_rad); pen = 1e3 * sol.penetration_m
    k.sync(c.obs["mj_qpos"])
    return e + r + 5 * pen + 3 * pc, {"e": round(e, 1), "r": round(r, 1), "pen": round(pen, 1), "pc": round(pc, 2), "flags": PO.flags_of(terms)}, q


def probeY(c):
    import json as _json
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    rp0, rR0 = relw(c, "L", "dustpan")
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    k = c.kin
    ko = [x for x in k.default_keep_outs(c.scene, "L", grasp=_gb(("dustpan",)), cross_body=True, mounted="geom", containers="exact") if "bin" not in repr(x)[:200]]
    pp, PR = PL.obj_frame(c, "dustpan"); pp = np.array(pp, float); PR = np.array(PR, float)
    out = open(os.environ["PY_OUT"], "w")
    seat_posts = eval(os.environ.get("PY_SPOST", "((10,0),(20,0))"))
    tip_posts = eval(os.environ.get("PY_TPOST", "((0,0),(5,-15))"))
    for s in eval(os.environ.get("PY_S", "range(-120,121,30)")):
        for dh in eval(os.environ.get("PY_DH", "(0.0,-0.08)")):
            rp, rR = _spin_rel(rp0, rR0, s, dh)
            best_seat = None
            for fl, ro in seat_posts:
                sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
                sc, info, _ = _px_solve(c, Pose(pp + PR @ rp, PR @ rR), hq, ko, sd)
                if best_seat is None or sc < best_seat[0]:
                    best_seat = (sc, dict(info, post=[fl, ro]))
            best_tip = None
            for tip in eval(os.environ.get("PY_TIP", "(45,)")):
                for phi in eval(os.environ.get("PY_PHI", "(-30,-15,0,15)")):
                    for lip in eval(os.environ.get("PY_LIP", "((-0.38,-0.22,0.38),(-0.38,-0.15,0.38))")):
                        o, Ro = pan_frame(lip, phi, tip)
                        G = Pose(o + Ro @ rp, Ro @ rR)
                        for fl, ro in tip_posts:
                            sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
                            sc, info, _ = _px_solve(c, G, hq, ko, sd)
                            if best_tip is None or sc < best_tip[0]:
                                best_tip = (sc, dict(info, post=[fl, ro], phi=phi, lip=lip, tip=tip, wrist=np.round(G.p, 3).tolist()))
            row = {"s": s, "dh": dh, "seat_sc": round(best_seat[0], 1), "seat": best_seat[1], "tip_sc": round(best_tip[0], 1), "tipr": best_tip[1]}
            out.write(_json.dumps(row) + "\n"); out.flush()
            print("PY", _json.dumps(row), flush=True)
    out.close()


_FY0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FY0(ctx)
    if E("SF_PROBEY", 0):
        S = [s for s in S if s.name in ("mon", "R_hold", "L_hold", "panmon")]
        for s_ in S:
            s_.until = None
        S.append(Step("py", Call(probeY), lane="PC3"))
    return S


# ---------------- probeZ (take grip thumb side / palm azimuth / height: seat on the standing pan + tip over the bin) ----------------
def probeZ(c):
    import json as _json
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    k = c.kin
    ko = [x for x in k.default_keep_outs(c.scene, "L", grasp=_gb(("dustpan",)), cross_body=True, mounted="geom", containers="exact") if "bin" not in repr(x)[:200]]
    pp, PR = PL.obj_frame(c, "dustpan"); pp = np.array(pp, float); PR = np.array(PR, float)
    hl = pan_geo(c)
    out = open(os.environ["PZ_OUT"], "w")
    for ts in eval(os.environ.get("PZ_TS", "(1.0,)")):
        wl = CW.CylWrap(c, "L", 0.011, 0.30, gamma=(E("SF_LGAM", 60.0),), thumb_side=ts, palm_az=0.0, pF=eval(os.environ.get("SF_LPF", "(0.125,)")))
        hq = wl.q(-1.0)
        for H in eval(os.environ.get("PZ_H", "(0.74, 0.80)")):
            for az in eval(os.environ.get("PZ_AZ", "range(0,360,30)")):
                hc, Rz_ = np.array([hl[0], hl[1], H]), rz(math.radians(az))
                G0 = wl.wrist_pose(pp + PR @ hc, PR @ Rz_, back=0.0)
                rp = PR.T @ (np.array(G0.p, float) - pp); rR = PR.T @ np.array(G0.R, float)
                bs = None
                for fl, ro in eval(os.environ.get("PZ_SPOST", "((15,0),(31,0))")):
                    sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
                    sc, info, _ = _px_solve(c, G0, hq, ko, sd)
                    if bs is None or sc < bs[0]:
                        bs = (sc, dict(info, post=[fl, ro]))
                bt = None
                for tip in eval(os.environ.get("PZ_TIP", "(45,)")):
                    for phi in eval(os.environ.get("PZ_PHI", "(-20,0,15)")):
                        for lip in eval(os.environ.get("PZ_LIP", "((-0.34,-0.25,0.38),(-0.34,-0.15,0.38))")):
                            o, Ro = pan_frame(lip, phi, tip)
                            G = Pose(o + Ro @ rp, Ro @ rR)
                            for fl, ro in eval(os.environ.get("PZ_TPOST", "((0,0),(8,-12),(8,12))")):
                                sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
                                sc, info, _ = _px_solve(c, G, hq, ko, sd)
                                if bt is None or sc < bt[0]:
                                    bt = (sc, dict(info, post=[fl, ro], phi=phi, lip=lip, tip=tip, wrist=np.round(G.p, 3).tolist()))
                row = {"ts": ts, "H": H, "az": az, "seat_sc": round(bs[0], 1), "seat": bs[1], "tip_sc": round(bt[0], 1), "tipr": bt[1]}
                out.write(_json.dumps(row) + "\n"); out.flush()
                print("PZ", _json.dumps(row), flush=True)
    out.close()


_FZ0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FZ0(ctx)
    if E("SF_PROBEZ", 0):
        S = [s for s in S if s.name in ("mon", "R_hold", "L_hold", "panmon")]
        for s_ in S:
            s_.until = None
        S.append(Step("pz", Call(probeZ), lane="PC3"))
    return S


# ---------------- probeW (per take grip: tip poses by WRIST place / mouth azimuth; prints where the lip lands) ----------------
def probeW(c):
    import json as _json
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    k = c.kin
    ko = [x for x in k.default_keep_outs(c.scene, "L", grasp=_gb(("dustpan",)), cross_body=True, mounted="geom", containers="exact") if "bin" not in repr(x)[:200]]
    pp, PR = PL.obj_frame(c, "dustpan"); pp = np.array(pp, float); PR = np.array(PR, float)
    hl = pan_geo(c)
    out = open(os.environ["PW_OUT"], "w")
    for ts, gam, H, az in eval(os.environ.get("PW_GRIPS", "((1.0,-60,0.84,315),(1.0,-60,0.84,0))")):
        wl = CW.CylWrap(c, "L", 0.011, 0.30, gamma=(gam,), thumb_side=ts, palm_az=0.0, pF=eval(os.environ.get("SF_LPF", "(0.125,)")))
        hq = wl.q(-1.0)
        hc, Rz_ = np.array([hl[0], hl[1], H]), rz(math.radians(az))
        G0 = wl.wrist_pose(pp + PR @ hc, PR @ Rz_, back=0.0)
        rp = PR.T @ (np.array(G0.p, float) - pp); rR = PR.T @ np.array(G0.R, float)
        for tip in eval(os.environ.get("PW_TIP", "(45,)")):
            for phi in eval(os.environ.get("PW_PHI", "(-30,-15,0,15,30)")):
                for wx in eval(os.environ.get("PW_X", "(-0.15,-0.05,0.05)")):
                    for wy in eval(os.environ.get("PW_Y", "(-0.30,-0.20,-0.10)")):
                        for wz in eval(os.environ.get("PW_Z", "(1.0,1.1)")):
                            _, Ro = pan_frame((0, 0, 0), phi, tip)
                            W = np.array([wx, wy, wz]); o = W - Ro @ rp
                            lip = o + Ro @ np.array([0.0, -0.11, 0.0])
                            G = Pose(W, Ro @ rR)
                            bt = None
                            for fl, ro in eval(os.environ.get("PW_TPOST", "((0,0),(8,-12))")):
                                sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
                                sc, info, _ = _px_solve(c, G, hq, ko, sd)
                                if bt is None or sc < bt[0]:
                                    bt = (sc, dict(info, post=[fl, ro]))
                            row = {"grip": [ts, gam, H, az], "tip": tip, "phi": phi, "W": [wx, wy, wz], "lip": np.round(lip, 3).tolist(), "back": np.round(o + Ro @ np.array([0, 0.11, 0]), 3).tolist(), "sc": round(bt[0], 1), **bt[1]}
                            out.write(_json.dumps(row) + "\n"); out.flush()
    out.close()


_FW0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FW0(ctx)
    if E("SF_PROBEW", 0):
        S = [s for s in S if s.name in ("mon", "R_hold", "L_hold", "panmon")]
        for s_ in S:
            s_.until = None
        S.append(Step("pw", Call(probeW), lane="PC3"))
    return S


# ---------------- closed-loop L seat (SF_LCL=n corrective sub-moves on the MEASURED handle vs the wrap model, before L_grasp) ----------------
def _lcl(i):
    def f(c):
        b = plan_L(c); p, R = PL.obj_frame(c, "dustpan"); w = b["w"]
        k = c.kin; k.sync(c.obs["mj_qpos"]); k._fk(); W = k.wrist("L"); Wp, WR = np.array(W.p, float), np.array(W.R, float)
        k.set_commanded(c.cmd.targets); k._fk(); Wc = k.wrist("L"); Wcp, WcR = np.array(Wc.p, float), np.array(Wc.R, float); k.sync(c.obs["mj_qpos"])
        G0 = w.wrist_pose(p + R @ b["hc"], R @ rz(math.radians(b["az"])))
        # where the wrist should be (measured handle, model offset) minus where it is: add to the command
        dpos = np.array(G0.p, float) - Wp
        dR = np.array(G0.R, float) @ WR.T
        g = E("SF_LCLG", 1.0)
        n = np.linalg.norm(dpos); dpos = dpos * min(1.0, E("SF_LCLCAP", 0.025) / max(n, 1e-9)) * g
        Rt = dR @ WcR if E("SF_LCLROT", 1) else WcR
        seed = {nm: float(c.cmd.targets[c.cmd.index[nm]]) for nm in _B["Lnames"]}
        e, r, pen, q = gsolve(c, "L", Pose(Wcp + dpos, Rt), w.q(0.0), "dustpan", seed=seed, restarts=False)
        ang = math.degrees(math.acos(float(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
        print("LCL", i, round(c.t, 2), "err mm", np.round(dpos / max(g, 1e-9) * 1e3, 1).tolist(), "rot deg", round(ang, 1), "ik", round(e, 1), round(r, 1), round(pen, 1), flush=True)
        return [{**q, **w.q(0.0)}]
    return f


_FCL0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FCL0(ctx)
    n = int(E("SF_LCL", 0))
    if n <= 0 or not any(s.name == "L_seat" for s in S):
        return S
    prev = "L_seat"
    for i in range(n):
        S.append(Step(f"L_cl{i}", _JP0("L", _lcl(i), E("SF_LCLT", 0.4), name=f"L_cl{i}"), lane="L", after=prev))
        prev = f"L_cl{i}"
    for s_ in S:
        if s_.name in ("L_grasp", "L_stiff"):
            s_.after = prev
    return S


# ---------------- probeV (wrap scan: gamma x pF x az: wrap score, pre-shape clearance, seat at the take trunk, tip over the v9 bin) ----------------
def probeV(c):
    import json as _json
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    k = c.kin
    ko = [x for x in k.default_keep_outs(c.scene, "L", grasp=_gb(("dustpan",)), cross_body=True, mounted="geom", containers="exact") if "bin" not in repr(x)[:200]]
    pp, PR = PL.obj_frame(c, "dustpan"); pp = np.array(pp, float); PR = np.array(PR, float)
    hl = pan_geo(c)
    out = open(os.environ["PV_OUT"], "w")
    for ts in eval(os.environ.get("PV_TS", "(1.0,)")):
        for gam in eval(os.environ.get("PV_GAM", "(-60,-45,-30,-15,0)")):
            for pf in eval(os.environ.get("PV_PF", "(0.09,0.105,0.125)")):
                wl = CW.CylWrap(c, "L", 0.011, 0.30, gamma=(gam,), thumb_side=ts, palm_az=0.0, pF=(pf,), clr=E("SF_LCLR", 0.004))
                rep = {k_: v_ for k_, v_ in wl.report.items() if k_ in ("score", "pre_clear_mm", "pre_open", "pre_worst", "pre_gap0_mm")}
                rep["palm"] = wl.report.get("gaps_mm", {}).get("palm")
                print("PVWRAP", ts, gam, pf, rep, flush=True)
                hq = wl.q(-1.0)
                for H in eval(os.environ.get("PV_H", "(0.84,)")):
                    for az in eval(os.environ.get("PV_AZ", "(0,30,60,330)")):
                        hc, Rz_ = np.array([hl[0], hl[1], H]), rz(math.radians(az))
                        G0 = wl.wrist_pose(pp + PR @ hc, PR @ Rz_, back=0.0)
                        rp = PR.T @ (np.array(G0.p, float) - pp); rR = PR.T @ np.array(G0.R, float)
                        bs = None
                        for fl, ro in eval(os.environ.get("PV_SPOST", "((31,0),)")):
                            sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
                            sc, info, _ = _px_solve(c, G0, hq, ko, sd)
                            if bs is None or sc < bs[0]:
                                bs = (sc, dict(info, post=[fl, ro]))
                        bt = None
                        for tip in eval(os.environ.get("PV_TIP", "(45,)")):
                            for phi in eval(os.environ.get("PV_PHI", "(-80,-65,-50)")):
                                for lip in eval(os.environ.get("PV_LIP", "((-0.42,0.335,0.343),(-0.42,0.30,0.343))")):
                                    o, Ro = pan_frame(lip, phi, tip)
                                    G = Pose(o + Ro @ rp, Ro @ rR)
                                    for fl, ro in eval(os.environ.get("PV_TPOST", "((10,-10),(15,-20))")):
                                        sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
                                        sc, info, _ = _px_solve(c, G, hq, ko, sd)
                                        if bt is None or sc < bt[0]:
                                            bt = (sc, dict(info, post=[fl, ro], phi=phi, lip=lip, tip=tip, wrist=np.round(G.p, 3).tolist()))
                        row = {"ts": ts, "gam": gam, "pf": pf, "wrap": rep, "H": H, "az": az, "seat_sc": round(bs[0], 1), "seat": bs[1], "tip_sc": round(bt[0], 1), "tipr": bt[1]}
                        out.write(_json.dumps(row) + "\n"); out.flush()
    out.close()


_FV0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FV0(ctx)
    if E("SF_PROBEV", 0):
        S = [s for s in S if s.name in ("mon", "R_hold", "L_hold", "panmon")]
        for s_ in S:
            s_.until = None
        S.append(Step("pv", Call(probeV), lane="PC3"))
    return S


# ---------------- tip stage helpers: explicit bin lip (SF_TLIP=(x, y, z)) and L_lift delayed after R_back starts (SF_LIFTDLY s) ----------------
_BL0 = _bin_lip


def _bin_lip(phi):  # noqa: F811
    if "SF_TLIP" in os.environ:
        return np.array(eval(os.environ["SF_TLIP"]), float)
    return _BL0(phi)


_FT0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FT0(ctx)
    if not E("SF_TIPSTG", 0) or "SF_LIFTDLY" not in os.environ:
        return S
    rb = next((s for s in S if s.name == "R_back"), None)
    S.append(Step("rmark2", Call(lambda c: _B.__setitem__("rb2_t", c.t)), lane="PC6", after=(rb.after if rb else None)))
    for s_ in S:
        if s_.name == "L_lift":
            s_.after = None
            s_.when = lambda c: "rb2_t" in _B and c.t >= _B["rb2_t"] + E("SF_LIFTDLY", 1.5)
    return S


# ---------------- probeR (route poses from the MEASURED in-hand pan pose: IK per key x trunk posture, bin keep-out on/off) ----------------
def probeR(c):
    k = c.kin
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    k.sync(c.obs["mj_qpos"]); k._fk(); W = k.wrist("L"); Wp, WR = np.array(W.p, float), np.array(W.R, float)
    pp, PR = PL.obj_frame(c, "dustpan"); pp, PR = np.array(pp, float), np.array(PR, float)
    rp, rR = WR.T @ (pp - Wp), WR.T @ PR
    lip, phi0 = _pan_lip(pp, PR)
    print("PR0 pan lip", np.round(lip, 3).tolist(), "phi", round(phi0, 1), "wrist", np.round(Wp, 3).tolist(), flush=True)
    ko_all = k.default_keep_outs(c.scene, "L", grasp=_gb(("dustpan",)), cross_body=True, mounted="geom", containers="exact")
    ko_nb = [x for x in ko_all if "bin" not in repr(x)[:200]]
    keys = list(eval(os.environ["PR_KEYS"]))
    if "PR_ABOUT" in os.environ:   # pan poses tipped about the WRIST of the reference pose (lip, phi, tip): (dz, tip) per entry
        lp, ph, t0 = eval(os.environ["PR_ABOUT"])
        o0, R0_ = pan_frame(lp, ph, t0); W0 = o0 - (R0_ @ rR.T) @ rp
        for dz, th in eval(os.environ.get("PR_TH", "((0,0),(0,15),(0,30),(0,45))")):
            Rd = PL.rot_about(R0_[:, 0], math.radians(th - t0))
            keys.append(("about", W0 + Rd @ (o0 - W0) + np.array([0, 0, dz]), Rd @ R0_, th))
    for key in keys:
        if key[0] == "about":
            o, Ro = key[1], key[2]; key = ("about", key[3], np.round(o + Ro @ np.array([0.0, -0.11, 0.0]), 3).tolist())
        else:
            o, Ro = pan_frame(key[:3], key[3], key[4])
        WRt = Ro @ rR.T; G = Pose(o - WRt @ rp, WRt)
        best = None
        for fl, ro in eval(os.environ.get("PR_POST", "((31,0),(15,-20),(15,0))")):
            for nb, ko in (("bin", ko_all), ("nobin", ko_nb)):
                sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
                sc, info, _ = _px_solve(c, G, hq, ko, sd)
                print("PR", key, [fl, ro], nb, info, "wrist", np.round(G.p, 3).tolist(), flush=True) if E("PR_ALL", 0) else None
                if best is None or sc < best[0]:
                    best = (sc, [fl, ro], nb, info)
        print("PRB", key, best[1], best[2], best[3], "wrist", np.round(G.p, 3).tolist(), flush=True)


_FR0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FR0(ctx)
    if E("SF_PROBER", 0):
        S = [s for s in S if s.name in ("mon", "R_hold", "L_hold")]
        for s_ in S:
            s_.until = None
        S.append(Step("pr", Call(probeR), lane="PC3"))
    return S


# ---------------- about-wrist emptying route (SF_ABOUT=1): lift + spin to a level pose (mouth toward the person), tip about the WRIST, un-tip, back ----------------
def _ab_rel(c, pp, PR):
    if "ab_rel" not in _B:
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k._fk(); W = k.wrist("L"); Wp, WR = np.array(W.p, float), np.array(W.R, float)
        _B["ab_rel"] = (WR.T @ (pp - Wp), WR.T @ PR, Wp.copy(), pp.copy(), PR.copy())
        print("ABREL", round(c.t, 2), "wrist", np.round(Wp, 3).tolist(), flush=True)
    return _B["ab_rel"]


def _ab_level(rp, rR, Wp, phi):
    Ro = pan_frame((0, 0, 0), phi, 0.0)[1]
    return np.array(Wp, float) + (Ro @ rR.T) @ rp, Ro


def _ab_tip(rp, rR, W0, phi, th, dz=0.0, dfw=0.0):
    o0, R0 = _ab_level(rp, rR, W0, phi)
    Rd = PL.rot_about(R0[:, 0], math.radians(th))
    m = np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi)), 0.0])
    return W0 + Rd @ (o0 - W0) + np.array([0, 0, dz]) - dfw * m, Rd @ R0


def _ab_keys(c, pp, PR):
    """All route keys: (name, o, R)."""
    rp, rR, Ws, p_s, R_s = _ab_rel(c, pp, PR)
    W0 = np.array(eval(os.environ.get("SF_AW0", "(-0.144, -0.004, 1.183)")), float)
    phiT = E("SF_APHI", -50.0)
    lip0, phi0 = _pan_lip(p_s, R_s)
    K = []
    Wl = Ws + np.array([0, 0, E("SF_ALZ", 0.05)])
    aup = E("SF_AUP", 0.0)
    if aup:   # tilt the pan back about its rear bottom edge (handle toward the person, lip up), then lift
        piv = p_s + R_s @ np.array([0.0, 0.1085, 0.0]); Ru = PL.rot_about(R_s[:, 0], -math.radians(aup))
        p_t, R_t = piv + Ru @ (p_s - piv), Ru @ R_s
        K.append(("lift_t", p_t, R_t))
        K.append(("lift0", p_t + np.array([0, 0, E("SF_ALZ", 0.05)]), R_t))
    else:
        K.append(("lift0", p_s + np.array([0, 0, E("SF_ALZ", 0.05)]), R_s))
    nsp = int(E("SF_ANSP", 4))
    for i in range(1, nsp + 1):
        f = i / nsp
        o, R = _ab_level(rp, rR, (1 - f) * Wl + f * W0, phi0 + f * (phiT - phi0))
        K.append(("spin%d" % i, o, R))
    dzT, dfT = E("SF_ATZ", 0.0), E("SF_ATFW", 0.0)
    TH = eval(os.environ.get("SF_ATH", "(15, 30, 45)"))
    thT = TH[-1]
    for th in TH:
        o, R = _ab_tip(rp, rR, W0, phiT, th, dzT * th / thT, dfT * th / thT)
        K.append(("tip%d" % th, o, R))
    return K


def _ab_sel(prefix):
    def f(c, pp, PR):
        return [(o, R) for n, o, R in _ab_keys(c, pp, PR) if n.startswith(prefix)]
    return f


def _ab_ret(c, pp, PR):
    K = _ab_keys(c, pp, PR)
    d = {n: (o, R) for n, o, R in K}
    TH = eval(os.environ.get("SF_ATH", "(15, 30, 45)"))
    rp, rR, Ws, p_s, R_s = _B["ab_rel"]
    W0 = np.array(eval(os.environ.get("SF_AW0", "(-0.144, -0.004, 1.183)")), float)
    P = [_ab_tip(rp, rR, W0, E("SF_APHI", -50.0), th) for th in list(TH[:-1])[::-1]] + [_ab_tip(rp, rR, W0, E("SF_APHI", -50.0), 0.0)]
    nsp = int(E("SF_ANSP", 4))
    P += [d["spin%d" % i] for i in range(nsp - 1, 0, -1)]
    P += [d["lift0"], (p_s + np.array([0, 0, 0.03]), R_s), (p_s + np.array([0, 0, 0.012]), R_s), (p_s + np.array([0, 0, 0.002]), R_s)]
    return P


def probeA(c):
    """Plan-time check of every about-route key at the trunk posture(s) PR_POST."""
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    pp, PR = PL.obj_frame(c, "dustpan"); pp, PR = np.array(pp, float), np.array(PR, float)
    k = c.kin
    ko_all = k.default_keep_outs(c.scene, "L", grasp=_gb(("dustpan",)), cross_body=True, mounted="geom", containers="exact")
    rp, rR, Ws, _, _ = _ab_rel(c, pp, PR)
    for n, o, Ro in _ab_keys(c, pp, PR):
        WRt = Ro @ rR.T; G = Pose(o - WRt @ rp, WRt)
        lip = o + Ro @ np.array([0.0, -0.11, 0.0])
        row = []
        for fl, ro in eval(os.environ.get("PR_POST", "((15,-20),)")):
            sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
            sc, info, _ = _px_solve(c, G, hq, ko_all, sd)
            row.append(([fl, ro], info))
        print("PA", n, "lip", np.round(lip, 3).tolist(), "wrist", np.round(G.p, 3).tolist(), row, flush=True)


if E("SF_ABOUT", 0):
    _lift_poses = lambda c, pp, PR: [(o, R) for n, o, R in _ab_keys(c, pp, PR) if n.startswith("lift") or n.startswith("spin")]  # noqa: E731
    _tip_poses = _ab_sel("tip")
    _ret_poses = _ab_ret

_FA0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FA0(ctx)
    if E("SF_PROBEA", 0):
        S = [s for s in S if s.name in ("mon", "R_hold", "L_hold")]
        for s_ in S:
            s_.until = None
        S.append(Step("pa", Call(probeA), lane="PC3"))
    return S


def probeG(c):
    """Grid over the about-route reference (W0, phi, final tip, rise): IK / posture at the level and tipped keys + the tipped lip line."""
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    seed0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Lnames"]}
    pp, PR = PL.obj_frame(c, "dustpan"); pp, PR = np.array(pp, float), np.array(PR, float)
    k = c.kin
    ko_all = k.default_keep_outs(c.scene, "L", grasp=_gb(("dustpan",)), cross_body=True, mounted="geom", containers="exact")
    rp, rR, Ws, _, _ = _ab_rel(c, pp, PR)
    for W0, phi, th, dz in eval(os.environ["PG_GRID"]):
        W0 = np.array(W0, float); out = []
        for nm, (o, Ro) in (("lev", _ab_tip(rp, rR, W0, phi, 0.0)), ("tip", _ab_tip(rp, rR, W0, phi, th, dz))):
            WRt = Ro @ rR.T; G = Pose(o - WRt @ rp, WRt)
            best = None
            for fl, ro in eval(os.environ.get("PR_POST", "((15,-20),(25,-20))")):
                sd = dict(seed0); sd.update(_trunk_post(fl, ro, 0.0))
                sc, info, _ = _px_solve(c, G, hq, ko_all, sd)
                if best is None or sc < best[0]:
                    best = (sc, [fl, ro], info)
            out.append((nm, best[1], best[2]))
            if nm == "tip":
                L = [np.round(o + Ro @ np.array([x, -0.11, 0.0]), 3).tolist() for x in (-0.147, 0.0, 0.147)]
                cl = []
                for th_ in range(20, int(th) + 1, 5):
                    o_, R_ = _ab_tip(rp, rR, W0, phi, th_, dz * th_ / th)
                    C = np.array([o_ + R_ @ np.array([x, y, z]) for x in (-0.15, 0.15) for y in (-0.11, 0.11) for z in (0.0, 0.08)])
                    wall = 1e3 * (C[:, 0].min() + 0.60)
                    inb = (C[:, 0] > -0.584) & (C[:, 0] < -0.276) & (C[:, 1] > 0.285) & (C[:, 1] < 0.515)
                    intr = 1e3 * max([0.318 - z for z in C[inb, 2]] + [0.0])
                    cl.append((th_, round(wall), round(intr)))
                out.append(("clear wall/bin mm", cl))
        print("PG", W0.round(3).tolist(), phi, th, dz, "lipL/C/R", L, out, flush=True)


_FG0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FG0(ctx)
    if E("SF_PROBEG", 0):
        S = [s for s in S if s.name in ("mon", "R_hold", "L_hold")]
        for s_ in S:
            s_.until = None
        S.append(Step("pg", Call(probeG), lane="PC3"))
    return S


# ---------------- hold the standing pan on the floor while the broom backs out and the trunk changes (SF_APRE=1), then lift ----------------
_FP0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FP0(ctx)
    if not (E("SF_TIPSTG", 0) and E("SF_APRE", 0)):
        return S
    def keep_pose(c, pp, PR):
        if "apre" not in _B:
            _B["apre"] = (pp.copy(), PR.copy())
        return [_B["apre"], _B["apre"]]
    S.append(Step("L_pre", L5("pre", E("SF_APRET", 1.5), keep_pose, hold=True), lane="L", after="L_keep"))
    for s_ in S:
        if s_.name == "L_lift":
            s_.after = "L_pre"
    return S


# ---------------- servo tick for the emptying route only (SF_ASDT; SF_SDT is shared with the sweep servos) ----------------
_FD0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FD0(ctx)
    if E("SF_TIPSTG", 0) and E("SF_ABOUT", 0):
        for s_ in S:
            if s_.name in ("L_pre", "L_lift", "L_tip", "L_ret") and hasattr(s_.skill, "dt"):
                s_.skill.dt = E("SF_ASDT", 0.1)
    return S


# ---------------- lift + spin, tip and return as armplan JointPaths with the held pan (SF_AP=1), posture "adl" ----------------
from _lib import pickplace as _PPk  # noqa: E402


def _wrist_now(c):
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k._fk(); W = k.wrist("L")
    return np.array(W.p, float), np.array(W.R, float)


def _ak_tip_keys(c, pp, PR):
    """Tip from the MEASURED level pan: about the wrist up to SF_ATHS, then about a pivot SF_APIV of the way wrist -> lip."""
    Wp, WR = _wrist_now(c)
    ax = np.array(PR[:, 0], float); ax[2] = 0.0; ax /= max(np.linalg.norm(ax), 1e-9)
    TH = eval(os.environ.get("SF_ATH", "(15, 30, 45)")); thT = TH[-1]
    ths, f, dzT = E("SF_ATHS", 90.0), E("SF_APIV", 0.0), E("SF_ATZ", 0.0)
    lipl = np.array([0.0, -E("SF_LIPL", 0.12), 0.0])
    K = []
    for th in TH:
        t1 = min(th, ths)
        R1 = PL.rot_about(ax, math.radians(t1)); o, Ro = Wp + R1 @ (pp - Wp), R1 @ PR
        if th > ths:
            pv = Wp + f * (o + Ro @ lipl - Wp)
            R2 = PL.rot_about(ax, math.radians(th - ths)); o, Ro = pv + R2 @ (o - pv), R2 @ Ro
        K.append((o + np.array([0, 0, dzT * th / thT]), Ro))
    _B["ak_tip"] = (pp.copy(), PR.copy(), K)
    return K


def _ak_ret_keys(c, pp, PR):
    p0, R0, K = _B["ak_tip"]
    P = list(K[:-1])[::-1] + [(p0, R0)]
    d = {n: (o, R) for n, o, R in _ab_keys(c, pp, PR)}
    nsp = int(E("SF_ANSP", 4))
    _, _, _, p_s, R_s = _B["ab_rel"]
    P += [d["spin%d" % i] for i in range(nsp - 1, 0, -1)]
    P += [d["lift0"], (p_s + np.array([0, 0, 0.03]), R_s), (p_s + np.array([0, 0, E("SF_RETZ", 0.004)]), R_s)]
    return P


class APPath(FH.JointPath):
    """Pan route keys(c, pp, PR) -> [(o, R)] from the pan measured at the start -> wrist goals (grip as measured now) ->
    ONE armplan path (held pan, posture adl, trunk fixed) -> JointPath on L_arm only (the hand hold keeps its lane)."""

    def __init__(self, nm, keys, Tmin):
        super().__init__("L", None, Tmin, claims=("L_arm",), name="L_" + nm, hold_s=0.1)
        self.keys, self.Tmin = keys, float(Tmin)

    def start(self, ctx):
        from _lib import armplan as AP
        if E("SF_APGRIP", 1.0) != 1.0 and not _B.get("apgrip"):   # firmer hold from the lift on (grip check)
            reg = ctx.blackboard["cylwrap"]["dustpan"]["reg"]
            reg.tg.update({d_: v_ * E("SF_APGRIP", 1.0) for d_, v_ in reg.tg.items()}); _B["apgrip"] = True
            print("APGRIP", round(ctx.t, 2), {d_: round(v_, 2) for d_, v_ in reg.tg.items()}, flush=True)
        pp, PR = PL.obj_frame(ctx, "dustpan"); pp, PR = np.array(pp, float), np.array(PR, float)
        Wp, WR = _wrist_now(ctx)
        rp, rR = WR.T @ (pp - Wp), WR.T @ PR
        K = self.keys(ctx, pp, PR)
        goals = [Pose(o - (Ro @ rR.T) @ rp, Ro @ rR.T) for o, Ro in K]
        hq = dict(ctx.blackboard["cylwrap"]["dustpan"]["q"])
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"]); kin.set_commanded(ctx.cmd.targets)
        pst = os.environ.get("SF_APPOST", "adl")
        res = AP.plan_path(ctx, "L", goals, hand_q=hq, held="dustpan", allow=eval(os.environ.get("SF_APALLOW", "('bin', 'floor')")),
                           posture=(pst if pst != "none" else None), trunk="fixed", idle=None, v_peak=E("SF_APV", 0.9),
                           via_blend_m=E("SF_APVB", 0.0), rrt=bool(E("SF_APRRT", 1)))
        kin.sync(ctx.obs["mj_qpos"])
        rows = [(round(float(g.get("err_mm", -1)), 1), (g.get("posture") or {}).get("cost")) for g in res.report.get("goals", [])]
        print("APPATH", self.name, round(ctx.t, 2), "ok", res.ok, "T", round(float(res.T), 2), "goals", rows,
              "path", {k_: res.report.get(k_) for k_ in ("posture_path", "min_clear_mm", "trunk_total_deg") if k_ in res.report}, flush=True)
        self.knots_fn = [{k_: float(v) for k_, v in q.items() if k_.startswith("L_") and not _PPk._is_hand(k_)} for q in res.knots]
        self.T = max(float(res.T) * E("SF_APTS", 1.0), self.Tmin)
        ctx.mark(skill=self.name, event="appath", T=self.T, ok=bool(res.ok), err=rows)
        super().start(ctx)


_FK0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FK0(ctx)
    if not (E("SF_TIPSTG", 0) and E("SF_ABOUT", 0) and E("SF_AP", 0)):
        return S
    lift = lambda c, pp, PR: [(o, R) for n, o, R in _ab_keys(c, pp, PR) if n.startswith("lift") or n.startswith("spin")]  # noqa: E731
    for s_ in S:
        if s_.name == "L_lift":
            s_.skill = APPath("lift", lift, E("SF_TLIFT", 4.0))
        elif s_.name == "L_tip" and E("SF_APTIP", 1):
            s_.skill = APPath("tip", _ak_tip_keys, E("SF_TTIP", 2.0))
        elif s_.name == "L_ret" and E("SF_APRET2", 1):
            s_.skill = APPath("ret", _ak_ret_keys, E("SF_TRET", 5.0))
    return S


# ---------------- split lift (SF_APSPLIT=1): a short lift-off path, then the spin path planned with the grip re-measured in the air ----------------
class APPath2(APPath):
    def __init__(self, nm, keys_list, Tmins):
        super().__init__(nm, keys_list[0], Tmins[0])
        self.kl, self.Tl, self.ph = keys_list, Tmins, 0

    def step(self, ctx):
        st = super().step(ctx)
        if st == Status.DONE and self.ph + 1 < len(self.kl):
            self.ph += 1
            self.keys, self.Tmin = self.kl[self.ph], self.Tl[self.ph]
            self.start(ctx)
            return Status.RUNNING
        return st


_FK1 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FK1(ctx)
    if not (E("SF_TIPSTG", 0) and E("SF_ABOUT", 0) and E("SF_AP", 0) and E("SF_APSPLIT", 0)):
        return S
    k_lift = lambda c, pp, PR: [(o, R) for n, o, R in _ab_keys(c, pp, PR) if n.startswith("lift")]  # noqa: E731
    k_spin = lambda c, pp, PR: [(o, R) for n, o, R in _ab_keys(c, pp, PR) if n.startswith("spin")]  # noqa: E731
    for s_ in S:
        if s_.name == "L_lift":
            s_.skill = APPath2("lift", [k_lift, k_spin], [E("SF_TLIFT0", 1.5), E("SF_TLIFT", 4.0)])
    return S


# ---------------- emptying keyed on the bin constants (SF_NG=1): the level pan hung with its handle top at G over the
# bin's near side (G = interior centre + (SF_NGDX, SF_NGDY), rim + SF_NGH), mouth along SF_NGPHI, tipped lip-down about the
# handle top (the pan swings heel-first over the bin); lift + spin = APPath2 (lift-off, then spin re-planned in the air) ----------------
def _ng_bin(c):
    b = c.info["constants"]["bin"]
    lo, hi = np.array(b["interior_world"]["lo"], float), np.array(b["interior_world"]["hi"], float)
    return 0.5 * (lo + hi), float(b["rim_z"])


_NG_TOP = np.array([0.0, 0.09, 0.92])   # handle top in the pan frame (builder: handle at y D/2 - 0.02 up to handle_len)


def _ng_G(c):
    ce, rim = _ng_bin(c)
    return np.array([ce[0] + E("SF_NGDX", 0.01), ce[1] + E("SF_NGDY", -0.34), rim + E("SF_NGH", 0.95)])


def _ng_pan(G, phi, th):
    R0 = rz(math.radians(phi + 90.0))
    o0 = np.array(G, float) - R0 @ _NG_TOP
    Rd = PL.rot_about(R0[:, 0], math.radians(th))
    return np.array(G, float) + Rd @ (o0 - np.array(G, float)), Rd @ R0


def _ng_start(c, pp, PR):
    if "ng_s" not in _B:
        _B["ng_s"] = (pp.copy(), PR.copy())
    return _B["ng_s"]


def _ng_lift(c, pp, PR):
    p_s, R_s = _ng_start(c, pp, PR)
    return [(p_s + np.array([0, 0, E("SF_ALZ", 0.05)]), R_s)]


def _ng_spin(c, pp, PR):
    p_s, R_s = _ng_start(c, pp, PR)
    top_s = p_s + R_s @ _NG_TOP + np.array([0, 0, E("SF_ALZ", 0.05)])
    m = -R_s[:, 1]; phi0 = math.degrees(math.atan2(m[1], m[0]))
    phiT = E("SF_NGPHI", -90.0); G = _ng_G(c)
    dphi = (phiT - phi0 + 180.0) % 360.0 - 180.0 + 360.0 * E("SF_NGWRAP", 0.0)
    K, n = [], int(E("SF_ANSP", 4))
    for i in range(1, n + 1):
        f = i / n
        K.append(_ng_pan((1 - f) * top_s + f * G + np.array([0, 0, E("SF_NGARC", 0.0) * math.sin(math.pi * f)]), phi0 + f * dphi, 0.0))
    return K


def _ng_tip(c, pp, PR):
    G = _ng_G(c); phiT = E("SF_NGPHI", -90.0)
    return [_ng_pan(G, phiT, th) for th in eval(os.environ.get("SF_NGTH", "(10, 20, 30, 36, 42)"))]


def _ng_ret(c, pp, PR):
    G = _ng_G(c); phiT = E("SF_NGPHI", -90.0)
    p_s, R_s = _B["ng_s"]
    P = [_ng_pan(G, phiT, th) for th in eval(os.environ.get("SF_NGRTH", "(20, 0)"))]
    P += list(_ng_spin(c, pp, PR))[::-1][1:]
    P += [(p_s + np.array([0, 0, E("SF_ALZ", 0.05)]), R_s), (p_s + np.array([0, 0, 0.02]), R_s), (p_s + np.array([0, 0, E("SF_RETZ", 0.004)]), R_s)]
    return P


def _ng_probe(c):
    """PLAN-TIME: natural IK (armplan goals_only, held pan, posture adl, trunk as commanded now) of every emptying key."""
    from _lib import armplan as AP
    pp, PR = PL.obj_frame(c, "dustpan"); pp, PR = np.array(pp, float), np.array(PR, float)
    Wp, WR = _wrist_now(c); rp, rR = WR.T @ (pp - Wp), WR.T @ PR
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    kin = c.kin; kin.sync(c.obs["mj_qpos"]); kin.set_commanded(c.cmd.targets)
    trk = "fixed"
    if os.environ.get("SF_NGPTRV"):
        fl, ro = eval(os.environ["SF_NGPTRV"]); trk = _trunk_post(fl, ro, 0.0)
    K = [("spin%d" % i, o, R) for i, (o, R) in enumerate(_ng_spin(c, pp, PR)) if i == int(E("SF_ANSP", 4)) - 1] + \
        [("tip%s" % th, o, R) for th, (o, R) in zip(eval(os.environ.get("SF_NGTH", "(10, 20, 30, 36, 42)")), _ng_tip(c, pp, PR))]
    goals = [Pose(o - (Ro @ rR.T) @ rp, Ro @ rR.T) for _, o, Ro in K]
    res = AP.plan_path(c, "L", goals, hand_q=hq, held="dustpan", allow=("bin", "floor"), posture="adl", trunk=trk, idle=None, goals_only=True)
    for (n, o, Ro), g, G_ in zip(K, res.report.get("goals", []), goals):
        print("NGPROBE", n, "wrist", np.round(G_.p, 3).tolist(), "lip", np.round(o + Ro @ np.array([0, -0.13, 0]), 3).tolist(), "err_mm", round(float(g.get("err_mm", -1)), 1),
              "post", (g.get("posture") or {}).get("cost"), "flags", (g.get("posture") or {}).get("flags"), "why", [b_.get("what", "")[:60] + " %.0f" % b_.get("gain_mm", 0) for b_ in ((g.get("why") or {}).get("blockers") or [])][:3], flush=True)


_FN0 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FN0(ctx)
    if not (E("SF_TIPSTG", 0) and E("SF_ABOUT", 0) and E("SF_NG", 0)):
        return S
    for s_ in S:
        if s_.name == "L_lift":
            if E("SF_NGPROBE", 0):
                def _pm(c):
                    for des in eval(os.environ.get("SF_NGDES", "[None]")):
                        if des is not None:
                            for k_, v_ in zip(("SF_NGDX", "SF_NGDY", "SF_NGH", "SF_NGPHI", "SF_NGPTRV"), des):
                                os.environ[k_] = str(v_)
                            print("NGDES", des, flush=True)
                        _ng_probe(c)
                s_.skill = Call(_pm)
            else:
                s_.skill = APPath2("lift", [_ng_lift, _ng_spin], [E("SF_TLIFT0", 1.5), E("SF_TLIFT", 4.0)])
                s_.timeout_s = E("SF_TLIFT0", 1.5) + 2.0 * E("SF_TLIFT", 4.0) + 6.0   # APPath2: the step timeout must cover both phases
        elif s_.name == "L_tip":
            s_.skill = APPath("tip", _ng_tip, E("SF_TTIP", 2.0)) if E("SF_APTIP", 0) else L5("tip", E("SF_TTIP", 2.0), _ng_tip)
            if hasattr(s_.skill, "dt"):
                s_.skill.dt = E("SF_ASDT", 0.1)
        elif s_.name == "L_ret":
            s_.skill = APPath("ret", _ng_ret, E("SF_TRET", 5.0)) if E("SF_APRET2", 1) else L5("ret", E("SF_TRET", 5.0), _ng_ret)
            s_.timeout_s = 2.0 * E("SF_TRET", 5.0) + 8.0
    return S


# ---------------- resume sanitizer (DEV only): drop `after` links to steps the resume removed ----------------
_FN1 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FN1(ctx)
    if os.environ.get("SF_RESUME"):
        nm = {s.name for s in S}
        for s_ in S:
            if s_.after and s_.after not in nm:
                s_.after = None
    return S


# ---------------- PLAN-TIME gate (SF_GATE=1, DEV only): at L_lift run gate.run (armplan goals_only IK of grip x bin x
# tip designs on the planner's private model) and exit; nothing is commanded ----------------
_FN2 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FN2(ctx)
    if E("SF_GATE", 0):
        import sys as _sys
        _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import gate2 as _gate
        for s_ in S:
            if s_.name == "L_lift":
                s_.skill = Call(lambda c: _gate.run(c, PL.obj_frame, _wrist_now))
                s_.timeout_s = 1e6
    return S


# ---------------- plan-time reach probe for broom knots (SF_RPROBE="[(x, y, dx, dy, th), ...]", DEV only) ----------------
def _rprobe(c):
    rp, rR = relw(c, "R", "broom")
    hq = dict(c.blackboard["cylwrap"]["broom"]["q"])
    p0, _ = PL.obj_frame(c, "broom")
    print("RPROBE rel", np.round(rp, 3).tolist(), "head", np.round(p0, 3).tolist(), flush=True)
    for x, y, dx, dy, th in eval(os.environ["SF_RPROBE"]):
        p, R = bpose((x, y), (dx, dy), th)
        out = []
        for trk in (False, True):
            e, r, pen, q = _GS0(c, "R", Pose(p + R @ rp, R @ rR), hq, "broom", seed=None, trunk=trk, restarts=True)
            out.append((round(e), round(r), round(pen, 1), {n: round(math.degrees(v)) for n, v in q.items() if n.startswith(("Spine1_flex", "Chest_rot", "R_forearm", "R_wrist", "R_shoulder_rot", "R_elbow"))}))
        print("RPROBE", (x, y, dx, dy, th), "hand", np.round(p + R @ rp, 3).tolist(), out, flush=True)


_FPR = full_steps


def full_steps(ctx):  # noqa: F811
    S = _FPR(ctx)
    if os.environ.get("SF_RPROBE"):
        S.append(Step("rprobe", Call(_rprobe), lane="PRB", after=os.environ.get("SF_RPA", "R_go")))
    return S


# ---------------- slower left release of the standing dustpan (SF_LRELT s; a 0.6 s opening flicks the 1 m handle over) ----------------
_F_S11GL = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F_S11GL(ctx)
    for s_ in S:
        if s_.name == "L_rel" and "SF_LRELT" in os.environ:
            s_.skill = CW.CylRelease("L", lambda c: plan_L(c)["w"], E("SF_LRELT", 0.6), name="L_rel")
    return S


# ---------------- grip-based route keys ('G', gx, gy, gz, phi, tip, al): the pan's handle grasp point (pan-local (0, 0.09, 0.84)) at
# (gx, gy, gz), the pan upright with its mouth along azimuth phi, then tipped `tip` deg about the horizontal axis at azimuth `al` through the
# grip (al = phi + 90 is the old lip-down tip). A tip axis turned toward the left forearm's azimuth makes the tip mostly pronation + wrist
# flexion instead of wrist deviation (the deviation is at its stop, so the IK escaped into supination in the plan-time gate). ----------------
_RP_S11GN = _route_poses


def _gn_pose(k):
    _, gx, gy, gz, ph, th, al = k
    g = np.array([gx, gy, gz], float); Hl = np.array([0.0, 0.09, 0.84])
    R0 = rz(math.radians(ph + 90.0)); p0 = g - R0 @ Hl
    Ra = PL.rot_about(np.array([math.cos(math.radians(al)), math.sin(math.radians(al)), 0.0]), math.radians(th))
    return g + Ra @ (p0 - g), Ra @ R0


def _route_poses(keys):  # noqa: F811
    if not any(len(k) == 7 for k in keys):
        return _RP_S11GN(keys)
    def f(c, pp, PR):
        return [_gn_pose(k) if len(k) == 7 else pan_frame(k[:3], k[3], k[4]) for k in keys]
    return f


# ---------------- broom yaw about its own handle axis per stage (SF_BROT_<stage> deg, knots >= SF_BROTK_<stage>) and a lean toward the wall
# for the broom-back wall knots (SF_BACKLEAN deg, knots 2..n-2 of the raw back list: the upright knots beside the hip need R pronation at its cap) ----------------
_RS_GP = R_seg


def R_seg(name):  # noqa: F811
    def f(c):
        out = _RS_GP(name)(c)
        if not _B.get("raw"):
            return out
        rot, k0, lean = E("SF_BROT_" + name, 0.0), int(E("SF_BROTK_" + name, 1)), E("SF_BACKLEAN", 0.0) if name == "back" else 0.0
        if not rot and not lean:
            return out
        res = []
        for i, (p, Rb) in enumerate(out):
            p, Rb = np.array(p, float), np.array(Rb, float)
            if lean and 2 <= i <= len(out) - 2:
                p, Rb = upright_frame(p, Rb, lean)
                p, Rb = np.array(p, float), np.array(Rb, float)
            if rot and i >= k0:
                r_ = E("SF_BROTF_" + name, rot) if i == len(out) - 1 else rot   # yaw at the last knot (the set-down at the wall)
                Rb = Rb @ rz(math.radians(r_))
            res.append((p, Rb))
        return res
    return f


# ---------------- park the broom upright beside the right hip (elbow bent) while the L hand takes the pan, then return it to the
# sweep-in start (R elbow < 10 deg for 15.4 s holding the broom at arm's length). R_park: lift the head SF_GRLIFT m, carry the broom
# to an upright pose picked by a plan-time IK grid gate (elbow / motion-quality ranges / keep-out; SF_GRPARK pins a grid index). R_unpark: back over the
# recorded sweep-in start, lowered onto it, when the pan is placed; R_sw follows. ----------------
_GR_RN = ("R_shoulder_flex", "R_shoulder_abd", "R_shoulder_rot", "R_elbow_flex", "R_forearm_pron", "R_wrist_flex", "R_wrist_dev")


def _gr_grid():
    return [(x, y, yw, ln, dz) for x in eval(os.environ.get("SF_GRX", "(0.34,0.40)")) for y in eval(os.environ.get("SF_GRY", "(-0.12,-0.06)"))
            for yw in eval(os.environ.get("SF_GRYAW", "(0.0,20.0,40.0)")) for ln in eval(os.environ.get("SF_GRLEAN", "(0.0,)")) for dz in eval(os.environ.get("SF_GRDZS", "(0.04,0.08)"))]


def _gr_frame(x, y, yw, ln, dz):
    pc, Rc = _B["gr_sw0"]   # the broom as it stands at the end of v5 (upright, head lifted): keep its grip-consistent yaw
    return upright_frame(np.array([x, y, pc[2] + dz]), Rc @ rz(math.radians(yw)), ln)


def _gr_gate(c):
    """Plan-time gate: IK of every upright park candidate with the present grip; returns (index, frame). Row ok = IK err < 8 mm / 6 deg,
    keep-out pen < 0.5 mm, elbow 40-110, pron -50..66, wrist flex -50..45, dev -15..27 (model stop 30, ADL ulnar 40), shoulder rot < 60, abd < 40; best = min flex + abd - 0.3 elbow."""
    rp, rR = relw(c, "R", "broom"); hq = dict(c.blackboard["cylwrap"]["broom"]["q"])
    seed = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Rnames"]}
    best, rows = None, []
    for i, (x, y, yw, ln, dz) in enumerate(_gr_grid()):
        p, R = _gr_frame(x, y, yw, ln, dz)
        e, r, pen, q = gsolve(c, "R", Pose(p + R @ rp, R @ rR), hq, "broom", seed=seed, restarts=True, trunk=False)
        d = {n[2:]: math.degrees(q.get(n, 0.0)) for n in _GR_RN}
        ok = (e < 8 and r < 6 and pen < 0.5 and 40 <= d["elbow_flex"] <= 110 and -50 <= d["forearm_pron"] <= 66 and -50 <= d["wrist_flex"] <= 45
              and -15 <= d["wrist_dev"] <= 27 and d["shoulder_rot"] < 60 and d["shoulder_abd"] < 40)
        sc = d["shoulder_flex"] + max(d["shoulder_abd"], 0.0) - 0.3 * d["elbow_flex"]
        rows.append((i, x, y, yw, ln, dz, round(e), round(r), round(pen, 1), {k: round(v) for k, v in d.items()}, ok, round(sc)))
        if ok and (best is None or sc < best[0]):
            best = (sc, i)
    for row in rows:
        print("GRGATE", *row, flush=True)
    pin = os.environ.get("SF_GRPARK", "21")   # gate pick pinned
    i = int(pin) if pin not in (None, "") else (best[1] if best else None)
    print("GRPICK", i, "best", best, flush=True)
    c.mark(skill="grgate", pick=i, ok=bool(best))
    if i is None:
        return None
    return i, _gr_frame(*_gr_grid()[i])


def _gr_servo(nm, posefn, T):
    s = R_servo("back", T)   # same IK / floor / stiffness settings as the strokes; poses replaced below
    s.poses_fn = posefn
    s.name = nm
    return s


def _gr_park_poses(c):
    p, R = PL.obj_frame(c, "broom"); p, R = np.array(p, float), np.array(R, float)
    _B["gr_sw0"] = (p.copy(), R.copy())
    g = _gr_gate(c)
    lift = np.array([0.0, 0.0, E("SF_GRLIFT", 0.04)])
    if g is None:
        return [(p + lift, R, False), (p, R, True)]
    _, (pk, Rk) = g
    _B["gr_park"] = (np.array(pk, float), np.array(Rk, float))
    mid = 0.5 * (p + lift + pk) + np.array([0.0, 0.0, 0.03])
    return [(p + lift, R, False), (mid, Rk, False), (np.array(pk, float), np.array(Rk, float), False)]


def _gr_unpark_poses(c):
    p, R = _B["gr_sw0"]; lift = np.array([0.0, 0.0, E("SF_GRLIFT", 0.04)])
    out = []
    if "gr_park" in _B:
        pk, _ = _B["gr_park"]
        out.append((0.5 * (p + lift + pk) + np.array([0.0, 0.0, 0.03]), R, False))
    return out + [(p + lift, R, False), (p.copy(), R.copy(), True)]


_F_S11GR = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F_S11GR(ctx)
    if not E("SF_GRPK", 1):
        return S
    sw = next(s for s in S if s.name == "R_sw")
    gate = sw.when
    S.append(Step("R_park", _gr_servo("R_park", _gr_park_poses, E("SF_GRTP", 2.5)), lane="R", after="R_v5"))
    S.append(Step("R_unpark", _gr_servo("R_unpark", _gr_unpark_poses, E("SF_GRTU", 3.0)), lane="R", after="R_park",
                  when=lambda c: "pan0" in _B and c.t > _B.get("pan0_t", 1e9) + E("SF_GRUDT", -1.5)))
    sw.after = "R_unpark"
    sw.when = gate
    return S


# ---------------- plan-time IK gate for the u1 start pose (handle lean th, lean direction d, start offset, trunk free or fixed) ----------------
def _gr_gate2(c):
    rp, rR = relw(c, "R", "broom"); hq = dict(c.blackboard["cylwrap"]["broom"]["q"])
    seed = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in _B["Rnames"]}
    s = list(_SEQ["u1"])
    for th, dv, off, trk, yw in eval(os.environ.get("GR2_SPEC", "[(0,None,(0,0),False,0)]")):
        a = np.array(s[1], float) + np.array(off, float); b = np.array(s[2], float) + np.array(off, float)
        d = (b - a) if dv is None else np.array(dv, float)
        for lift in (E("SF_LIFT", 0.05), 0.0):
            p, R = bpose(a, d, th, lift); R = R @ rz(math.radians(yw))
            e, r, pen, q = gsolve(c, "R", Pose(p + R @ rp, R @ rR), hq, "broom", seed=seed, restarts=True, trunk=trk)
            dd = {n[2:]: round(math.degrees(v)) for n, v in q.items() if n in _GR_RN or "flex" in n and "Spine" in n}
            print("GR2", th, off, trk, yw, lift, round(e), round(r), round(pen, 1), dd, flush=True)


_F_S11GR2 = full_steps


def full_steps(ctx):  # noqa: F811
    S = _F_S11GR2(ctx)
    if os.environ.get("GR2_SPEC"):
        S.append(Step("gr_gate2", Call(_gr_gate2), lane="PRB", when=lambda c: c.t > E("GR2_T", 10.4)))
    return S


# ---------------- far-reach knobs (search): extra trunk flexion after T_go (SF_GRTF deg over SF_GRTT s; 0 = off), an elbow comfort zone
# (SF_GREL..120 deg) from SF_GRT0 s to 16 s during the go end / u1, u1 duration SF_GRU1T s ----------------
if E("SF_GRTF", 0.0) > 0:
    TSCH.append(("T_go2", "T_go", E("SF_GRTF", 36.0), 0.0, E("SF_GRTT", 1.5)))
if "SF_GRT0" in os.environ:
    _O = {'forearm_pron': (-30.0, 62.0), 'wrist_flex': (-40.0, 45.0)}
    os.environ["SF_RCOMF"] = repr([(3.5, E("SF_GRT0", 9.8), 0.1, _O), (E("SF_GRT0", 9.8), E("SF_GRT1", 16.0), 0.1, dict(_O, elbow_flex=(E("SF_GREL", 35.0), 120.0))), (E("SF_GRT1", 16.0), E("SF_GRT2", 58.5), E("SF_GRW", 0.1), _O)])
if "SF_GRU1T" in os.environ:
    _u = list(_SEQ["u1"]); _u[4] = E("SF_GRU1T", 4.0); _SEQ["u1"] = tuple(_u); SEQ[0] = tuple(_u)


# ---------------- shift the pile-gather strokes (u*, v* absolute xy) by SF_DXY = (dx, dy) with the debris patch (task v16) ----------------
_DXY = eval(os.environ.get("SF_DXY", "(0.0, 0.0)"))
if any(_DXY):
    for _i, _s in enumerate(SEQ):
        _s = list(_s)
        if _s[0].startswith("u"):
            _s[1] = (_s[1][0] + _DXY[0], _s[1][1] + _DXY[1]); _DB = eval(os.environ.get("SF_DXYB", repr(_DXY))); _s[2] = (_s[2][0] + _DB[0], _s[2][1] + _DB[1])
        elif _s[0].startswith("v"):
            _s[1] = [(((xy[0] + _DXY[0], xy[1] + _DXY[1]) if d != "up" else xy), d, th, dz) for xy, d, th, dz in _s[1]]
        SEQ[_i] = tuple(_s); _SEQ[_s[0]] = SEQ[_i]
