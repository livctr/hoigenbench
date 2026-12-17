"""Reference plan (work in progress) for hair_dryer v4 (ADL-039, seated). 2026-12-14: official 38.34,
events E1 E2 E3 E5, audit OK (before: 37.70 E1 E2 E5).
Chain: R unplugs (pad pinch pull, _lib/padpinch) and lifts the plug; R hands it to L
(pad pinch handover); L parks it; R barrel-claws the dryer and holds it GRIP UP in the air (q_nom hold); L carries the plug
round the upright grip (PlugCircle, per-knot attitude table); L lets the plug go (the loops stay on the grip, ~1.07 turns
measured to the end); L JointHomes, then opens the drawer by its bar (dd.fixture_cycle) and JointHomes.
Latest changes: PadHold balance=True on both plug holds, circle start TH0 200 deg (on the park side of
the grip: TH0 0 drove the L index/middle into the dryer during L_toC and knocked it out of R's claw), L_prehome JointHome before
the drawer reach (the bar wrap from the wind pose failed), knobs L_FW / RHO_END (dev only, off by default).
Not reached: E4 (>= 2 turns held: only ~1.07 stays; transient 2.0-2.7 peaks in dev resumes), place, close, home.
Reads only info / obs / ctx.kin; knobs via _lib.knobs (dev), defaults are the plan."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _lib import stageplan as SP, padpinch as PD, drawer_door as dd, jointhome as JH, claw as CL, pickplace as PP  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.reach import ArmDriver  # noqa: E402
from hoigenbench.skills import motion as MO  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
from _lib.knobs import knob  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

R, L = "R", "L"
Q_OPEN = knob("Q_OPEN", 0.27)          # m: E5 needs 0.24 (dryer 0.206 deep + 3 cm)
AXIS = int(knob("AXIS", 0))            # pinched box axis: 0 = across the width (thumb left, index right)
SIGN = int(knob("SIGN", 1))
PHI = knob("PHI", -1.0)                # deg: fixed roll (>= 0) or -1 = the planner's best reachable
PRE = knob("PRE", 0.05)                # m: pre pose back along the distal direction
F_GOAL = knob("F_GOAL", 20.0)          # N per side: withdrawal ~15.5 N needs >= 7.8 N per side at mu 1
PULL = knob("PULL", 0.035)
T_PULL = knob("T_PULL", 1.2)
OPEN = knob("OPEN", 0.008)
HA = (knob("HAX", 0.0), knob("HAY", 0.87), knob("HAZ", 0.5))
S = {}


def C(ctx):
    return ctx.info["constants"]["objects"]["plug"]


def grasp(ctx):
    if "g" not in S:
        pos, Rm = PD.obj_pose(ctx, "plug")
        h = np.asarray(C(ctx)["body_half"], float)
        obst = [(np.array([0.0, h[1] + 0.02, 0.0]), np.eye(3), np.array([0.035, 0.02, 0.038]))]   # the face plate
        phis = np.radians(np.arange(0, 360, 20)) if PHI < 0 else [math.radians(PHI)]
        gs = PD.plan(ctx, R, h, AXIS, sign=SIGN, obstacles=obst, pose=(pos, Rm), top=4, hand_axis=HA, phis=phis, fingers=int(knob('R_FING', 1)))
        g = gs[0]
        S["g"] = g
        r = g.report()
        print("PADGRASP", r, flush=True)
        ctx.mark(skill="k12c", event="grasp", **{k: str(v) for k, v in r.items()})
    return S["g"]


def open_q(ctx):
    return grasp(ctx).q_open(OPEN, OPEN)


def pre_pose(ctx):
    pos, Rm = PD.obj_pose(ctx, "plug")
    return grasp(ctx).wrist(pos, Rm, back=PRE)


LP, LZ = 30.0, 0.06


def exit_goals(ctx):
    from hoigenbench.skills.motion import _exp, _rotvec
    W0 = ctx.kin.wrist(R)
    f = ctx.kin.fingertips(R)[1:4].mean(0) - W0.p
    f[2] = 0.0
    f /= np.linalg.norm(f)
    ax = np.cross(f, np.array([0.0, 0.0, 1.0]))
    R0 = _exp(ax / np.linalg.norm(ax) * math.radians(LP)) @ np.asarray(W0.R, float)
    v0 = Pose(np.asarray(W0.p, float) + np.array([0.0, 0.0, LZ]), R0)
    pre = pre_pose(ctx)
    p1 = np.array([W0.p[0] + 0.5 * (pre.p[0] - W0.p[0]), -0.06, 0.74 + 0.10])
    return [v0, Pose(p1, _exp(0.5 * _rotvec(np.asarray(pre.R) @ R0.T)) @ R0)]


def withdrawal(ctx):
    p, _ = PD.obj_pose(ctx, "plug")
    return float((p - np.asarray(C(ctx)["seated_pos"], float)) @ np.asarray(C(ctx)["pull_axis_world"], float))


def unplugged(ctx):
    w = withdrawal(ctx)
    m = ctx.blackboard.get("pk_mon") or {}
    held = min(m.get("F", (0, 0))) > 1.0
    return (w >= float(C(ctx)["exit_d"]) and held, f"withdrawal {w * 1e3:.1f} mm held {held} mon {m}")


def lift_goals(ctx):
    """Lift, then carry ~20 cm toward the midline (commanded-wrist goals would be better; measured here as in an earlier plan)."""
    W = ctx.kin.wrist(R)
    p, Rw = np.asarray(W.p, float), np.asarray(W.R, float)
    d = np.array([knob("CAR_X", 0.0), knob("CAR_Y", 0.0), knob("CAR_Z", 0.0)])
    return [Pose(p + np.array([0.0, -0.03, 0.04]), Rw), Pose(p + np.array([0.0, -0.03, 0.04]) + 0.5 * d, Rw), Pose(p + np.array([0.0, -0.03, 0.04]) + d, Rw)]


_ps = PD.PadHold.step
_st = {"t": -1.0, "p0": None}


def _mon_step(self, ctx):
    r = _ps(self, ctx)
    if ctx.t - _st["t"] >= 0.25:
        _st["t"] = ctx.t
        p, _ = PD.obj_pose(ctx, "plug")
        if _st["p0"] is None:
            _st["p0"] = p.copy()
        m = ctx.blackboard.get(self.key + "_mon") or {}
        print(f"HDB t {ctx.t:.2f} plug {p.round(3).tolist()} moved {1e3 * np.linalg.norm(p - _st['p0']):.0f} mm F {[round(float(v), 1) for v in m.get('F', (0, 0))]} Fc {[round(float(v), 1) for v in m.get('Fc', (0, 0))]} "
              f"drift {m.get('drift', 0):.1f} edge {[None if v is None else round(float(v), 1) for v in m.get('edge', (None, None))]} other {m.get('other', 0):.1f} lost {m.get('lost')}", flush=True)
    return r


PD.PadHold.step = _mon_step


def drawer_open(ctx):
    q = dd.joint_q(ctx, "drawer")
    return (q >= 0.24, f"drawer q {q:.3f}")


# ---- in-air handover R -> L: R presents the plug, L pad-pinches its free z faces, R lets go -------------
HO_P = (knob("HO_X", 0.15), knob("HO_Y", 0.08), knob("HO_Z", 0.95))   # m: plug centre at the handover (plan-time search)
HO_PSI = knob("HO_PSI", 45.0)          # deg: R wrist turn about world z while presenting (blades toward forward-left)
HO_T = knob("HO_T", 1.6)
L_HAW = (1.0, -0.4, 0.2)               # world: where the L hand's long axis should point (from the left, slightly up)
L_PHI = knob("L_PHI", 0.0)             # deg: pinned roll (plan-time search best at the handover pose)
L_F = knob("L_F", 10.0)                # N per side
L_FW = knob("L_FW", 0.0)               # N per side from the wind start (L_toC) on; 0 = L_F (old behaviour)


def l_hold_F(ctx):
    """The L plug hold force: L_F, raised to L_FW once the wind starts (c2: the cord pulls the plug out of a 10 N pinch)."""
    return L_FW if (L_FW > 0 and ctx.blackboard.get("wind_start")) else L_F
L_PRE = knob("L_PRE", 0.05)


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def present_goals(ctx):
    pos, _ = PD.obj_pose(ctx, "plug")
    W = ctx.kin.wrist(R)
    Rz = rotz(math.radians(HO_PSI))
    return [Pose(np.asarray(HO_P, float) + Rz @ (np.asarray(W.p, float) - pos), Rz @ np.asarray(W.R, float))]


def r_obst(ctx, pos, Rm, near=0.05):
    hg = PD.HandGeoms.of(ctx, R)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.mj.mj_kinematics(k.m, k.d)
    d = k.d
    Rg = d.geom_xmat[hg.gid].reshape(-1, 3, 3)
    p = d.geom_xpos[hg.gid] + np.einsum("nij,nj->ni", Rg, hg.loc)
    pl = (p - pos) @ Rm
    return [(q, np.eye(3), np.array([r, r, r])) for q, r in zip(pl, hg.rad) if np.linalg.norm(q) < near]


def grasp_L(ctx):
    if "gL" not in S:
        pos, Rm = PD.obj_pose(ctx, "plug")
        h = np.asarray(C(ctx)["body_half"], float)
        ha = np.asarray(L_HAW, float)
        ha = tuple(Rm.T @ (ha / np.linalg.norm(ha)))
        phis = np.radians([L_PHI, L_PHI + 30.0, L_PHI - 30.0])
        gs = PD.plan(ctx, L, h, 2, sign=1, obstacles=r_obst(ctx, pos, Rm), pose=(pos, Rm), top=3, hand_axis=ha, phis=phis, fingers=int(knob("L_FING", 1)))
        S["gL"] = gs[0]
        r = gs[0].report()
        print("PADGRASP_L", r, flush=True)
        ctx.mark(skill="s11fq", event="grasp_L", **{k: str(v) for k, v in r.items()})
    return S["gL"]


def l_pre(ctx):
    pos, Rm = PD.obj_pose(ctx, "plug")
    return grasp_L(ctx).wrist(pos, Rm, back=L_PRE)


def handed(ctx):
    m = ctx.blackboard.get("pkL_mon") or {}
    F = m.get("F", (0, 0))
    rel = bool(ctx.blackboard.get("pk_released"))
    p, _ = PD.obj_pose(ctx, "plug")
    return (min(F) > 1.0 and rel, f"L F {F} R released {rel} plug {np.round(p, 3)}")


def handover_stage():
    return SP.Stage("handover", [
        SP.Move("R_present", R, goals=present_goals, held="plug", allow=("plug*",), T=HO_T, after=("Lop_home" if int(knob("OPEN_FIRST", 0)) == 2 else "R_lift"),
                step_kw={"claims": ("R_arm",)}),
        SP.Move("L_reach", L, goals=lambda c: [l_pre(c)], hand_q=lambda c: grasp_L(c).q_open(OPEN, OPEN), after="R_present",
                allow=("plug*",), settle=True),
        SP.Raw(Step("L_seat", PD.PadSeat(L, "plug", grasp_L, "pkL", F_goal=L_F, grip_kw=dict(open_t=OPEN, open_f=OPEN)),
                    lane="L", after="L_reach_settle")),
        SP.Raw(Step("L_hold", PD.PadHold(L, "plug", grasp_L, "pkL", F_goal=l_hold_F, open_t=OPEN, open_f=OPEN, timeout_s=120.0, balance=bool(knob("BAL", 1))),
                    lane="L_hand", after="L_seat")),
        SP.Raw(Step("R_letgo", SP.Flag("pk_open"), lane="R_flag", after="L_seat")),
        SP.Raw(Step("HO_wait", SP.WaitFor("HO_wait", lambda c: bool(c.blackboard.get("pk_released")), timeout_s=3.0),
                    lane="R_flag", after="R_letgo")),
    ], exit=handed, exit_on="HO_wait", physics=True)


# ---- R picks the dryer by the barrel (claw from above) and holds it at the wind pose; L parks, then circles the plug -------
PARK = (knob("PK_X", -0.06), knob("PK_Y", 0.02), knob("PK_Z", 0.93))   # m: plug centre while R fetches the dryer
GRIP_C = (knob("GC_X", 0.10), knob("GC_Y", 0.14), knob("GC_Z", 1.02))  # m: grip centre at the wind pose
W_YAW = knob("W_YAW", 155.0)           # deg: dryer yaw at the wind pose (v4 rest 160; L circle reach needs <= 155)
ST = knob("ST", 0.0)                   # m: claw station along the barrel (+ = toward the nozzle)
RHO = knob("RHO", 0.095)                # m: plug circle radius (rig: 0.07 -> 2.65 turns, 0.10 -> 1.7 in 3 circles; the L hand's tucked fingers reach 8-9 cm in-plane)
S_W = knob("S_W", 0.085)                # m: circle station from the grip root (the L knuckles clear the butt cap)
N_W = knob("N_W", 4.0)                 # circles
T_W = knob("T_W", 3.2)                 # s per circle
TH0 = knob("TH0", 200.0)             # deg: start angle (e1 = +y forward, e2 = up): -90 = under the grip
W_TILT = knob("W_TILT", 30.0)           # deg: dryer rolled grip side down at the wind pose (L hand clear of grip + R forearm)
C_SHIFT = knob("C_SHIFT", 0.007)        # m: claw plan centre shifted toward the thumb side
THUMB_LIM = {"cmc_abd": (None, 55.0), "cmc_opp": (None, 84.0)}   # deg: joint ranges 60.8 / 90 minus 6


def barrel_claw(ctx):
    o = ctx.scene.obj("dryer")
    Rm, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    c = p + Rm @ np.array([ST, 0.0, 0.04])
    ax = Rm[:, 0]
    u = np.cross(ax, [0.0, 0.0, 1.0]); u /= np.linalg.norm(u)
    if u[1] < 0:
        u = -u
    # the plan's centre is shifted toward the thumb side (-u) by C_SHIFT so that the open thumb passes the barrel's
    # widest point with room on the vertical descent (thumb_lim keeps the open thumb inside its joint range: the default
    # bounds come from the actuator range, CMC abduction 84 deg planned vs the joint's 60.8 stop: p1 the thumb landed on top)
    c = c - C_SHIFT * u
    return [{"c": c, "u": u, "a": np.array([0.0, 0.0, -1.0]), "axes": (0.04, 0.10, 0.04), "dz": -0.008, "fingers": 4}]


AIR = int(knob("AIR", 1))                 # 1 = wind in the air with the grip UP, 0 = the earlier tilted pose
G_EL, G_AZ, G_ROLL = knob("G_EL", 65.0), knob("G_AZ", 270.0), knob("G_ROLL", 60.0)   # deg: grip direction + roll about it (plan-time gate pass)
ROOT = (knob("RT_X", 0.10), knob("RT_Y", 0.05), knob("RT_Z", 0.92))                  # m: grip root at the wind pose
# per-knot L attitude (th 0..315 / 45): tilt of the plug->wrist line off the grip axis toward the knot, roll about it
ATT_B = [knob("AB%d" % i, v) for i, v in enumerate((0, 0, 0, 0, 50, 25, 0, 0))]
ATT_G = [knob("AG%d" % i, v) for i, v in enumerate((0, 0, 30, 30, -60, -60, -30, 0))]


def _rv(v):
    from scipy.spatial.transform import Rotation as Ro
    return Ro.from_rotvec(np.asarray(v, float)).as_matrix()


def _align(a, b):
    """Minimal rotation taking unit vector b onto a."""
    a = np.asarray(a, float) / np.linalg.norm(a); b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(b, a); sn = np.linalg.norm(v); cs = float(a @ b)
    return _rv(v / sn * math.atan2(sn, cs)) if sn > 1e-9 else np.eye(3)


def air_dryer_R(ctx):
    ax_l = np.asarray(ctx.info["constants"]["objects"]["dryer"]["grip"]["axis_local"], float)
    e, z = math.radians(G_EL), math.radians(G_AZ)
    g = np.array([math.cos(e) * math.cos(z), math.cos(e) * math.sin(z), math.sin(e)])
    return _rv(g * math.radians(G_ROLL)) @ _align(g, ax_l)


def wind_goal(ctx):
    if AIR:
        Rd = air_dryer_R(ctx)
        a_l = np.asarray(ctx.info["constants"]["objects"]["dryer"]["grip"]["a_local"], float)
        return Pose(np.asarray(ROOT, float) - Rd @ a_l - np.array([0.0, 0.0, 0.03]), Rd)
    gc = np.asarray(GRIP_C, float)
    a = math.radians(-W_TILT)                 # rolled about the barrel axis, grip side down (away from the R forearm)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])
    Rz = rotz(math.radians(W_YAW)) @ Rx
    hov = 0.03
    return Pose(gc - Rz @ np.array([-0.04, 0.10, 0.016]) - np.array([0.0, 0.0, hov]), Rz)


QNOM = {"R_clav_elev": 0.007, "R_clav_prot": 0.0, "R_shoulder_flex": 0.84, "R_shoulder_abd": 0.691, "R_shoulder_rot": 0.939,
        "R_elbow_flex": 1.568, "R_forearm_pron": -1.302, "R_wrist_flex": -0.996, "R_wrist_dev": 0.436}   # the plan-time hold posture


QN_W = (0.176, -0.028, 0.903)     # m: the R wrist at the plan-time hold


def att(th):
    """Interpolated (periodic) per-knot attitude: tilt b, roll g (deg) at circle angle th (rad)."""
    x = (math.degrees(th) % 360.0) / 45.0; i = int(x) % 8; f = x - int(x); j = (i + 1) % 8
    dg = (ATT_G[j] - ATT_G[i] + 180.0) % 360.0 - 180.0
    return ATT_B[i] + f * (ATT_B[j] - ATT_B[i]), ATT_G[i] + f * dg


def plug_R(th):
    """Plug orientation at angle th: the plug->wrist direction (measured at L_toC, plug frame) onto the tilted grip axis."""
    ctr, e1, e2 = wind_frame(); u = S["wu"]
    rr = math.cos(th) * e1 + math.sin(th) * e2
    b, g = att(th)
    up = math.cos(math.radians(b)) * u + math.sin(math.radians(b)) * rr
    return _rv(up * math.radians(g)) @ _align(up, S["v_pw"])


def air_wrist(th):
    Rp = plug_R(th)
    return Pose(circ_pt(th) + Rp @ S["t_pw"], Rp @ S["R_pw"])


class ClawHoldPP(CL.ClawPickPlace):
    """ClawPickPlace that holds at the end of its carry (hover over the goal) until blackboard[gate]."""
    def __init__(self, *a, gate=None, qnom=None, **kw):
        super().__init__(*a, **kw)
        self.gate, self.qnom = gate, qnom

    def _ik(self, ctx, pose, hand_q, restart):
        """The carry IK pulled toward a plan-time hold posture (clavicle low, elbow out: without it the arm jammed the
        R upper arm into the chest 500-940 N; the body keep-out guards only the forearm and hand)."""
        if not self.qnom:
            return super()._ik(ctx, pose, hand_q, restart)
        kin = ctx.kin; orig = kin.solve
        near = float(np.linalg.norm(np.asarray(pose.p, float) - np.array(QN_W))) < knob("QN_R", 0.15)
        if not near:                            # a4: the pull on the reach / grasp knots spoiled the grasp (12-39 mm)
            return super()._ik(ctx, pose, hand_q, restart)
        def s2(*a, **kw):
            kw.setdefault("q_nom", self.qnom); kw.setdefault("joint_cost", {"clav_elev": 20, "clav_prot": 20, "shoulder_abd": 3, "shoulder_rot": 3})
            return orig(*a, **kw)
        kin.solve = s2
        try:
            return super()._ik(ctx, pose, hand_q, restart)
        finally:
            kin.solve = orig

    def step(self, ctx):
        if self.gate and getattr(self, "phase", None) == "carry" and ctx.t - self.t0 >= self.Tc and not ctx.blackboard.get(self.gate):
            self._arm(ctx, self._spl_carry(self.Tc))
            self._grip(ctx)
            ctx.blackboard[self.gate + "_at"] = True
            ctx.blackboard["wound_at"] = True
            return Status.RUNNING
        return super().step(ctx)


def wind_frame():
    if "wf" in S:                                                    # measured at L_toC: the held dryer's grip axis
        return S["wf"]
    gc = np.asarray(GRIP_C, float)
    u = rotz(math.radians(W_YAW)) @ np.array([0.0, 1.0, 0.0])      # grip root -> butt
    root = gc - 0.05 * u
    ctr = root + S_W * u
    e1 = np.cross(np.array([0.0, 0.0, 1.0]), u)                      # horizontal, perpendicular to the grip
    return ctr, e1 / np.linalg.norm(e1), np.array([0.0, 0.0, 1.0])


def measure_wind(ctx):
    """The circle frame from the dryer's MEASURED pose (the claw held the grip 3 cm under GRIP_C, so a circle
    about the planned centre ran the L hand into the grip and knocked the dryer out of the claw)."""
    g = ctx.info["constants"]["objects"]["dryer"]["grip"]
    o = ctx.scene.obj("dryer")
    Rm, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    root = p + Rm @ np.asarray(g["a_local"], float)
    u = Rm @ np.asarray(g["axis_local"], float)
    e1 = np.cross(np.array([0.0, 0.0, 1.0]), u); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1); e2 /= np.linalg.norm(e2)
    if e2[2] < 0:
        e1, e2 = -e1, -e2
    S["wf"] = (root + S_W * u, e1, e2)
    S["wu"] = u
    ctx.mark(skill="s11ft", event="wind_frame", ctr=np.round(S["wf"][0], 3).tolist(), u=np.round(u, 3).tolist())
    return S["wf"]


def toC_goals(ctx):
    """L carries the plug to the circle start and turns its hand about z so its long axis lies along the grip (butt -> root)."""
    ctx.blackboard["wind_start"] = True
    pos, Rp0 = PD.obj_pose(ctx, "plug")
    measure_wind(ctx)
    ctx.kin.sync(ctx.obs["mj_qpos"])            # measured posture (padpinch's servos leave the commanded one in kin)
    W = ctx.kin.wrist(L)
    if AIR:                                     # wrist in the plug frame (measured), then the knot attitude
        Rp0 = np.asarray(Rp0, float)
        S["t_pw"] = Rp0.T @ (np.asarray(W.p, float) - pos); S["R_pw"] = Rp0.T @ np.asarray(W.R, float)
        S["v_pw"] = S["t_pw"] / np.linalg.norm(S["t_pw"])
        ctx.mark(skill="s11ir", event="toC", t_pw=np.round(S["t_pw"], 3).tolist())
        return [air_wrist(math.radians(TH0))]
    f = ctx.kin.fingertips(L)[1:4].mean(0) - np.asarray(W.p, float)
    u = S["wu"]
    dpsi = math.atan2(-u[1], -u[0]) - math.atan2(f[1], f[0])
    dpsi = (dpsi + math.pi) % (2 * math.pi) - math.pi
    Rz = rotz(dpsi * knob("TOC_TURN", 1.0))
    # the minimal rotation taking the wrist -> plug direction onto -u (toward the root along the measured,
    # tilted grip); a yaw + pitch left it 48 deg off and the L palm met the butt cap
    from hoigenbench.skills.motion import _exp
    w2p = pos - np.asarray(W.p, float); w2p /= np.linalg.norm(w2p)
    ax = np.cross(w2p, -u); sn = np.linalg.norm(ax); cs = float(w2p @ -u)
    Rz = _exp(ax / sn * math.atan2(sn, cs)) if sn > 1e-9 else np.eye(3)
    tgt = circ_pt(math.radians(TH0))
    return [Pose(tgt + Rz @ (np.asarray(W.p, float) - pos), Rz @ np.asarray(W.R, float))]


RHO_END = knob("RHO_END", 0.0)         # m: spiral, the radius goes linearly RHO -> RHO_END over the sweep (0 = constant RHO)


def circ_pt(th):
    ctr, e1, e2 = wind_frame()
    rho = RHO
    if RHO_END > 0:
        f = min(1.0, max(0.0, (th - math.radians(TH0)) / (2 * math.pi * N_W)))
        rho = RHO + (RHO_END - RHO) * f
    return ctr + rho * (math.cos(th) * e1 + math.sin(th) * e2)


def plug_to_goals(target_fn):
    def f(ctx):
        pos, _ = PD.obj_pose(ctx, "plug")
        W = ctx.kin.wrist(L)
        return [Pose(np.asarray(target_fn(ctx), float) + (np.asarray(W.p, float) - pos), np.asarray(W.R, float))]
    return f


class PlugCircle(Skill):
    """L wrist carries the pinched plug round N circles about the grip (constant hand attitude, padpinch's wrist servo)."""
    name = "plug_circle"

    def __init__(self, side, N, T_c, th0, flag):
        self.side, self.N, self.T_c, self.th0, self.flag = side, N, T_c, math.radians(th0), flag
        self.claims = (f"{side}_arm",)
        self.timeout_s = N * T_c + 3.0

    def start(self, ctx):
        ArmDriver.of(ctx, self.side).claim(self)
        self.arm = PD._Arm(self.side)
        self.arm.start(ctx)
        pos, _ = PD.obj_pose(ctx, "plug")
        ctx.kin.sync(ctx.obs["mj_qpos"])        # measured posture (w1: a stale kin state shifted the circle by 16 cm)
        W = ctx.kin.wrist(self.side)
        self.off, self.R0, self.p0 = np.asarray(W.p, float) - pos, np.asarray(W.R, float), pos.copy()
        self.t0 = ctx.t
        self.T = self.N * self.T_c
        self.t_expected_end = ctx.t + self.T
        ctx.mark(skill=self.name, event="start", p0=np.round(pos, 3).tolist())

    def step(self, ctx):
        s = min(1.0, (ctx.t - self.t0) / self.T)
        # angle: smooth start / stop (min-jerk on the whole sweep keeps a blended trajectory)
        th = self.th0 + 2 * math.pi * self.N * MO.minjerk(s)
        if AIR:
            Wt = air_wrist(th)
            e = self.arm.go(ctx, np.asarray(Wt.p, float), np.asarray(Wt.R, float))
        else:
            tgt = circ_pt(th)
            e = self.arm.go(ctx, tgt + self.off, self.R0)
        if s >= 1.0:
            ctx.blackboard[self.flag] = True
            ctx.mark(skill=self.name, event="done", err_mm=round(e * 1e3, 1))
            return Status.DONE
        return Status.RUNNING


def r_away_goals(ctx):
    pos, _ = PD.obj_pose(ctx, "plug")
    W = ctx.kin.wrist(R)
    d = np.asarray(W.p, float) - pos
    d[2] = 0.0
    d /= max(np.linalg.norm(d), 1e-6)
    return [Pose(np.asarray(W.p, float) + 0.05 * d + np.array([0.0, 0.0, 0.03]), np.asarray(W.R, float))]


def wound(ctx):
    return (bool(ctx.blackboard.get("wound")), "wound flag")


def wrap_stages():
    return [
        SP.Stage("pick", [
            SP.Move("R_away", R, goals=r_away_goals, after="HO_wait", T=0.8),
            SP.Move("L_park", L, goals=plug_to_goals(lambda c: PARK), held="plug", allow=("plug*",), after="HO_wait", T=1.2,
                    step_kw={"claims": ("L_arm",)}),
            SP.Raw(Step("R_pick", ClawHoldPP(R, "dryer", barrel_claw, wind_goal, gate=knob("R_GATE", "r_place"), qnom=(QNOM if AIR and knob("QN", 1) else None), grip_load=knob("GRIP_LOAD", 10.0), squeeze_max=knob("SQZ", 0.05), shape_kw={"h_c": 0.04, "thumb_lim": THUMB_LIM},
                                             timeout_s=60.0, T_carry=knob("T_CARRY", 2.0),
                                             trunk=bool(knob("PICK_TRUNK", 0))),
                        lane="R", after="R_away")),
        ], physics=True),
        SP.Stage("wrap", [
            SP.Raw(Step("W_wait", SP.WaitFor("W_wait", lambda c: bool(c.blackboard.get("wound_at")), timeout_s=20.0),
                        lane="W_flag", after="L_park")),
            SP.Move("L_toC", L, goals=toC_goals, held="plug", allow=("plug*", "dryer*"),
                    after="W_wait", T=1.2, step_kw={"claims": ("L_arm",)}),
            SP.Raw(Step("L_circle", PlugCircle(L, N_W, T_W, TH0, "wound"), lane="L", after="L_toC")),
        ], exit=wound, exit_on="L_circle", physics=True),
    ]


def stages(info, ctx):
    tune = {"actuate_v": knob("V_OPEN", 0.07)}   # m/s mean handle speed: the default 0.14 lost the bar at q 0.16 (a1); 0.07 opens (d3)
    # the library Home landed the L hand in the lap (L hand|L thigh 99 N, Hips|LeftHand 96 N) -> JointHome
    jh = int(knob("L_JH", 1))
    st_open, last_open = dd.fixture_cycle(ctx, "drawer", L, Q_OPEN, "Lop", home=not jh, tune=tune)
    if jh:
        st_open.append(Step("Lop_home", JH.JointHome(L, T=knob("L_JH_T", 1.8), trunk=bool(knob("L_JH_TR", 1)), retreat="up", scene=("drawer",)),
                            lane=L, after=last_open, overlap_s=0.2))
    first = int(knob("OPEN_FIRST", 0))   # 1: L opens the drawer and goes home before R leaves the lap (one arm at a time)
    st_open[0].after = None if first == 1 else knob("OPEN_AFTER", "R_lift")     # one arm drives the trunk at a time
    pre_op = []
    if first == 0 and int(knob("END_OPEN", 1)):   # after the circles L lets the plug go (loops stay, a6), then opens
        pre_op = [SP.Raw(Step("L_letgo", SP.Flag("pkL_open"), lane="L_flag", after="L_circle")),
                  SP.Raw(Step("L_relwait", SP.WaitFor("L_relwait", lambda c: bool(c.blackboard.get("pkL_released")), timeout_s=3.0),
                              lane="L_flag", after="L_letgo"))]
        st_open[0].after = "L_relwait"
        if knob("PRE_JH", 1.5) > 0:   # the bar wrap from the wind pose failed (eff 0.06, L thumb on its own middle finger): home L first
            pre_op.append(SP.Raw(Step("L_prehome", JH.JointHome(L, T=knob("PRE_JH", 1.5), trunk=bool(knob("L_JH_TR", 1)), retreat="up", scene=("dryer",)),
                                      lane=L, after="L_relwait")))
            st_open[0].after = "L_prehome"
    op = SP.Stage("open", pre_op + [SP.Raw(x) for x in st_open], exit=drawer_open, exit_on=st_open[-1].name, physics=True)
    return ([op] if first == 1 else []) + [
        SP.Stage("unplug", [
            SP.Move("R_exit", R, goals=exit_goals, hand_q=open_q, after=("Lop_home" if first == 1 else SP.FIRST), reach_tol=(15.0, 10.0)),
            SP.Move("R_reach", R, goals=lambda c: [pre_pose(c)], hand_q=open_q, after="R_exit", settle=True),
            SP.Raw(Step("R_pinchpull", PD.PadPinchPull(R, "plug", grasp, "pk", axis=lambda c: np.asarray(C(c)["pull_axis_world"], float),
                                                       dist=PULL, T=T_PULL, F_goal=F_GOAL, F_pull=knob("F_PULL", F_GOAL),
                                                       regrips=int(knob("REGRIPS", 2)), hold_s=0.3,
                                                       grip_kw=dict(open_t=OPEN, open_f=OPEN, stiff=(knob("STIFF", 0.0) or None), balance=(knob("BAL", 1) >= 2)),
                                                       pull_kw=dict(slip_mm=knob("SLIP", 20.0), edge_abort=knob("EDGE", 1.5))),
                        lane="R", after="R_reach_settle")),
            SP.Raw(Step("R_hold", PD.PadHold(R, "plug", grasp, "pk", F_goal=F_GOAL, open_t=OPEN, open_f=OPEN, stiff=(knob("STIFF", 0.0) or None), balance=bool(knob("BAL", 1))),
                        lane="R_hand", after="R_pinchpull")),
            SP.Move("R_lift", R, goals=lift_goals, held="plug", allow=("plug*",), T=knob("T_LIFT", 1.0), after="R_pinchpull",
                    step_kw={"claims": ("R_arm",)}),
        ], exit=unplugged, exit_on="R_pinchpull", physics=True),
    ] + ([op] if first == 2 else []) + ([handover_stage()] if int(knob("HANDOVER", 1)) else []) + (wrap_stages() if int(knob("WRAP", 1)) else []) + ([] if (first or int(knob("NO_OPEN", 0))) else [op])


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))
