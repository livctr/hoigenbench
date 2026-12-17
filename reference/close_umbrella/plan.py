"""Note (2026-12-10): default STG = the chain baked then (pick | slide | release | gather: E1-E4, 49.93). Opt-in stage lay2 (STG=...,gather,lay2): L lets go,
R lays the gathered umbrella on the table, lets go, retreats, both hands home (E7's motion, but E5 / E6 are NOT done so E7 cannot fire); PR_N > 0 adds the palm-roll probe (does not work).
Stages roll / lay are dev probes.
close_umbrella plan (2026-12-10): pick (R power-wrap of the handle, lift to a hold pose clear of the head and table) | slide (L pad
pinch on the runner tube, monitored pull along the shaft past the catch to ribs <= 15 deg) | release (L lets go, home). E1-E3 only: the
gores, strap, snap and set-down are NOT attempted. Knobs = env vars; STG=pick,slide,release."""
import math, os, sys
# 2026-12-13 (task v7: strap sewn on gore 7): the knobs of a dev run (E1-E7 77.25) pinned as defaults; set BEFORE the older
# v5 / v6 pins below (setdefault: the first wins). Chain: pick | slide | release | gather | og co-move | strap pinch (PK) | L carry wind (W2KN) |
# L gather wrap (pwrap, PAZT) + L orbit -40 deg presses the snap with the middle fingertip against the thumb across the bundle (R holds still) | lay2.
for _k, _v in {'HX': '0.20', 'HY': '-0.18', 'HZ': '0.78', 'UX': '0', 'UY': '0.5', 'UZ': '0.87', 'OGHOME': '0', 'TPY': '-0.18', 'TPZ': '0.78', 'TPX': '0.30', 'TUX': '-0.30', 'TUY': '0.40', 'TUZ': '0.87', 'PK': '1', 'W_V1': '0.05', 'WPHIS': '300,330,0', 'WSIGN': '1', 'WOUTF': '0.14', 'W2OUT': '0.0', 'W2OUTU': '0.0', 'PK_PHI': '330', 'PK_VA': '0.04', 'T_PKC': '0.6', 'PK_DOWN': '0.04', 'WLINK': '-1', 'PK_DEEP': '0.0', 'PK_DT': '0.02', 'PK_DF': '0.02', 'PK_CARRY': '1', 'T_CARRY': '5', 'W2KN': '-10,-17,0;-19,-6,15;-15,7,30;-5,12.5,30', 'RROLL': '-100', 'T_ROLL': '3', 'PK_ROLL': '0', 'PK_FIN': '1', 'PAZT': '1', 'CRK': '0', 'THL': '0', 'STG': 'pick,slide,release,gather,og,wrap,lay2', 'P_ORB': '-44', 'T_PW2': '1.0', 'LZ': '0.7875'}.items():
    os.environ.setdefault(_k, _v)
# v5 bake (2026-12-12): the knobs of the baked run pinned as defaults (an env var still overrides for dev)
for _k, _v in {"STG": "pick,slide,release,gather,ratchet,fin,lay2", "NRK": "6", "CLAMP": "3", "LOOSE": "0.35", "T_LO": "0.6", "FWD": "0.1",
               "T_PRESS": "2.0", "P_ORB": "50", "PWAZ": "-90", "PAZ": "165",
               # v6 (77.76 E1-E7): fingertips at the tip, +50 deg orbit while R counter-rolls 30 deg (tip onto the root), thumb lifted,
               # hand slid 50 mm down the shaft, thumb re-closed at 40 N onto the snap; the hand stays closed 3 s after the counter-roll
               "P_F": "20", "P_TH": "40", "T_PORB": "2.5", "CRK": "-30", "THL": "1", "TH_LIFT": "0.6", "THS": "0.05", "THG": "1.0", "T_PW2": "3.0"}.items():
    os.environ.setdefault(_k, _v)
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _lib import stageplan as SP, cylwrap as CW, finehand as FH, powerwrap as PW, scoopdig as SD  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402

R, L, U = "R", "L", "umbrella"
S = {}
E = lambda k, d: type(d)(os.environ.get(k, d))  # noqa: E731
STG = os.environ.get("STG", "pick,slide,release,gather").split(",")   # add ",lay2" for the set-down ending (49.81)


def um(ctx):
    o = ctx.scene.obj(U)
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def grasp(ctx):
    from _lib import toolfist as TF
    tf = TF.ToolFist(ctx, R, U, "umbrella_handle", tip=(0.0, 0.0, E("TIPS", 1.0)), palm=(E("PFX", 1.0), E("PFY", 0.0), 0.0), extra=("umbrella_shaft",))
    g = PW.plan(tf, gamma=E("GAMMA", 20.0), station=E("ST", 0.0), mcp_deg=E("MCP", 70.0))
    o = ctx.scene.obj(U)
    G = tf.wrist_for(g.X, np.asarray(o.pos, float), np.asarray(o.R, float))
    p0, R0 = um(ctx)
    S.update(tf=tf, g=g, p0=p0, R0=R0)
    print("CU grasp rep", {k: v[1] for k, v in g.rep.items()}, "thumb", g.thumb_mode, "umbrella at", p0.round(3), "axis", R0[:, 2].round(3),
          "wrist goal", np.asarray(G.p).round(3), flush=True)
    return g, G


def rot_to(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


HOLD_P = np.array([E("HX", 0.10), E("HY", -0.12), E("HZ", 0.86)])     # r4: (0.84, u -0.45 0.45 0.77) closed the ribs onto the head
HOLD_U = np.array([E("UX", -0.35), E("UY", 0.60), E("UZ", 0.72)])


def Rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def roll_scan(ctx, ih, Ro, tag, P0, U0):
    """Plan-time table (dev only, ROLLSCAN=1): natural IK (posture.choose_hold) of the R arm holding the umbrella at foot P, axis U, rolled about its shaft."""
    from _lib import posture as PO
    ko = FH.keep_outs(ctx, R)
    hq = dict(S["g"].q_fist) if "g" in S else None
    U0 = U0 / np.linalg.norm(U0)
    for dp in ([(0.0, 0.0, 0.0)] if E("RS1", 0) else ((0.0, 0.0, 0.0), (0.08, 0.0, 0.0), (0.08, 0.0, -0.06), (0.14, 0.04, -0.04))):
        P = P0 + np.array(dp)
        g0 = SD.wrist_pose(ih, P, rot_to(Ro[:, 2], U0) @ Ro)
        r = PO.choose_hold(ctx, R, PO.spin(g0, P, U0, range(int(E("RSA", -90)), int(E("RSB", 90)) + 1, 15)), hand_q=hq, keep_out=ko, verbose=False)
        print("ROLLSCAN", tag, "dp", dp, flush=True)
        print(r.table(tag), flush=True)


def hscan(ctx, ih, Ro):
    """Dev: natural R arm IK of the hold for a grid of foot positions x shaft axes x roll; print chosen wrist / shoulder / elbow."""
    from _lib import posture as PO
    ko = FH.keep_outs(ctx, R)
    hq = dict(S["g"].q_fist) if "g" in S else None
    J = ("R_wrist_dev", "R_wrist_flex", "R_forearm_pron", "R_shoulder_rot", "R_shoulder_abd", "R_elbow_flex")
    Ps = [tuple(float(v) for v in r.split(",")) for r in os.environ.get("HSP", "0.10,-0.12,0.86;0.16,-0.14,0.80;0.20,-0.18,0.78;0.22,-0.10,0.76;0.14,-0.22,0.76").split(";")]
    Us = [tuple(float(v) for v in r.split(",")) for r in os.environ.get("HSU", "-0.35,0.60,0.72;0,0,1;0,0.5,0.87;0.3,0.4,0.87;-0.3,0.3,0.9;0.5,0,0.87;0,-0.4,0.92;0.4,-0.3,0.87").split(";")]
    for P, U0 in (zip(Ps, Us) if E("HSZIP", 0) else [(a, b) for a in Ps for b in Us]):
        if True:
            u = np.array(U0) / np.linalg.norm(U0)
            g0 = SD.wrist_pose(ih, np.array(P), rot_to(Ro[:, 2], u) @ Ro)
            r = PO.choose_hold(ctx, R, PO.spin(g0, np.array(P), u, range(-150, 151, 30)), hand_q=hq, keep_out=ko, verbose=False)
            q = r.q
            print("HSCAN P", P, "U", tuple(np.round(u, 2)), "roll", r.key, "err", round(r.err_mm, 1), "cost", round(r.cost, 2),
                  " ".join(f"{j[2:]} {math.degrees(q.get(j, float('nan'))):.0f}" for j in J), "flags", r.flags[:4], flush=True)


QN_LIFT, QN_REP = {}, {}        # natural-IK nominal postures (filled at goal time; plan_path's q_nom draws the arm there)
WP_NAT = {"wrist_dev": E("WPDEV", 2.4)}


def nat_fill(ctx, qn, goal, tag):
    """The most natural R arm posture (posture.choose_hold, ADL comfort) for the hold goal -> qn (arm joints only)."""
    qn.clear()
    if not E("QNAT", 1):
        return
    from _lib import posture as PO
    hq = dict(S["g"].q_fist) if "g" in S else None
    r = PO.choose_hold(ctx, R, {0: goal}, hand_q=hq, keep_out=FH.keep_outs(ctx, R), verbose=False)
    qn.update({k: v for k, v in r.q.items() if k.startswith("R_") and "thumb" not in k and "index" not in k and "middle" not in k
               and "ring" not in k and "little" not in k})
    print("QNAT", tag, "err", round(r.err_mm, 1), " ".join(f"{k[2:]} {math.degrees(v):.0f}" for k, v in qn.items()), flush=True)


def lift_goals(ctx):
    ih = CW.in_hand(ctx, R, U)
    p, Ro = um(ctx)
    if E("HSCAN", 0):
        hscan(ctx, ih, Ro)
    if E("ROLLSCAN", 0):
        roll_scan(ctx, ih, Ro, "hold", HOLD_P, HOLD_U)
        if not E("RS1", 0):
            roll_scan(ctx, ih, Ro, "work", WORK_P, WORK_U / np.linalg.norm(WORK_U))
    Rt = rot_to(Ro[:, 2], HOLD_U) @ Ro @ Rz(E("ROLL", 0.0))
    Rm = rot_to(Ro[:, 2], Ro[:, 2] + 0.5 * (HOLD_U / np.linalg.norm(HOLD_U) - Ro[:, 2])) @ Ro @ Rz(0.5 * E("ROLL", 0.0))
    gs = [SD.wrist_pose(ih, p + np.array([0, -0.03, 0.06]), Ro), SD.wrist_pose(ih, 0.5 * (p + HOLD_P) + np.array([0, 0, 0.03]), Rm),
          SD.wrist_pose(ih, HOLD_P, Rt)]
    nat_fill(ctx, QN_LIFT, gs[-1], "lift")
    return gs


RUN = "umbrella_runner"
F_GOAL, OPEN, PRE = E("F_GOAL", 12.0), E("OPEN", 0.010), E("PRE", 0.05)


def rgrasp(ctx):
    if "rg" not in S:
        from _lib import padpinch as PD
        pos, Rm = PD.obj_pose(ctx, RUN)
        h = np.asarray(ctx.info["constants"]["objects"][RUN]["half"], float)
        obst = [(np.array([0.0, 0.0, 0.0165 + 0.004 + 0.045]), np.eye(3), np.array([0.2, 0.2, 0.045]))]       # the stretcher fan above the runner
        phis = np.radians(np.arange(E("PHI0", 40.0), E("PHI1", 100.0) + 1, 20)) if E("PHI", 60.0) < 0 else [math.radians(E("PHI", 60.0))]
        ua = um(ctx)[1][:, 2]
        ha = np.array([E("HAX", 0.75), E("HAY", 0.66), E("HAZ", 0.07)]) + E("HAU", 0.9) * ua     # from the handle side: clear of the closing ribs
        HA = tuple(ha / np.linalg.norm(ha))
        best, ko = None, FH.keep_outs(ctx, L)
        for ax in ((0, 1) if E("AXO", 1) < 0 else (int(E("AXO", 1)),)):          # r7-r12: axis 1 / sign 1 / phi 60-80 seats; axis 0 phi 40 (r13, r15) does not
            for sg in ((1, -1) if E("SGO", 1) == 0 else (int(E("SGO", 1)),)):
                try:
                    gs = PD.plan(ctx, L, h, ax, sign=sg, obstacles=obst, pose=(pos, Rm), top=int(E("TOP", 5)), phis=phis, off=(0.0, 0.0, E("OFFZ", -0.007)), hand_axis=HA, cone_deg=E("CONE", 60.0))
                except Exception as ex:  # noqa: BLE001
                    print("PADGRASP none", ax, sg, str(ex)[:80], flush=True)
                    continue
                for g in gs:           # r5 / r6: the planner's best needed wrist ext 57 + dev 25 (seat 13 mm short): rank by the arm IK too
                    (qq, s_), = FH.chain(ctx, L, [g.wrist(pos, Rm)], [g.q_open(OPEN, OPEN)], ko, iters=120)
                    dev, fl = abs(math.degrees(qq.get("L_wrist_dev", 0.0))), abs(math.degrees(qq.get("L_wrist_flex", 0.0)))
                    c = s_.pos_err_m * 1e3 + 0.5 * max(0.0, dev - 15.0) + 0.3 * max(0.0, fl - 40.0) + 20.0 * g.cost
                    print("PADCAND", ax, sg, round(math.degrees(g.phi)) if hasattr(g, "phi") else "?", "ik mm", round(s_.pos_err_m * 1e3, 1), "dev", round(dev), "flex", round(fl), "cost", round(c, 1), flush=True)
                    if best is None or c < best[3]:
                        best = (g, ax, sg, c)
        S["rg"] = best[0]
        r = best[0].report()
        print("PADGRASP axis", best[1], "sign", best[2], {k: r[k] for k in ("phi", "cost", "parts")}, "wrist", np.asarray(best[0].wrist(pos, Rm).p).round(3), "runner", pos.round(3), flush=True)
    return S["rg"]


def r_open_q(ctx):
    return rgrasp(ctx).q_open(OPEN, OPEN)


def r_pre(ctx):
    from _lib import padpinch as PD
    pos, Rm = PD.obj_pose(ctx, RUN)
    return [rgrasp(ctx).wrist(pos, Rm, back=PRE)]


def slid(ctx, q_min=0.2025):
    q = float(ctx.obs.get("extra", {}).get("umbrella_runner", -1.0)) if isinstance(ctx.obs.get("extra"), dict) else -1.0
    return (q >= q_min, f"runner travel {q:.3f} m")


class Mon(Skill):
    def __init__(self):
        self.name, self.claims, self.tl = "cumon", (), -1.0

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        if "p0" not in S or ctx.t - self.tl < 0.5:
            return Status.RUNNING
        self.tl = ctx.t
        p, Ro = um(ctx)
        F = PW.digit_forces(ctx, R, U)
        print(f"CU t {ctx.t:.1f} foot {p.round(3)} axis {Ro[:, 2].round(2)} rdy {int(bool(ctx.blackboard.get('pw_ready')))} | F "
              f"{' '.join(f'{k[:2]} {round(v)}' for k, v in F.items())} | tbl {FH.link_force(ctx, R, 'table'):.0f} | turns {w2_turns(ctx):.2f} bx {Ro[:, 0].round(2)}", flush=True)
        return Status.RUNNING


class BFlag(Skill):
    def __init__(self, key, val):
        self.name, self.claims, self.key, self.val = "bflag", (), key, val

    def start(self, ctx):
        for k_, v_ in (self.key.items() if isinstance(self.key, dict) else [(self.key, self.val)]):
            ctx.blackboard[k_] = v_
        print("BFLAG", self.key, self.val, "t", round(ctx.t, 2), "turns", round(w2_turns(ctx), 2), flush=True)
        self.t_expected_end = ctx.t

    def step(self, ctx):
        return Status.DONE


_PW_STEP = PW.WrapServo.step


def _pw_step(self, ctx):                 # blackboard pw_loose = fraction of the way from the servo's fist toward the open hand
    lo = float(ctx.blackboard.get("pw_loose", 0.0) or 0.0)
    if lo > 0.0 and self.key == "pw" and getattr(self, "q", None):
        from hoigenbench.skills.reach import write as _w
        qo = S["g"].q_open if "g" in S else {}
        if not getattr(self, "_lo_said", False):
            self._lo_said = True
            print("LOOSE uses", "g.q_open" if qo else "zeros", flush=True)
        _w(ctx, {j: v * (1.0 - lo) + qo.get(j, v) * lo for j, v in self.q.items()})
        return Status.RUNNING
    return _PW_STEP(self, ctx)


PW.WrapServo.step = _pw_step


class WaitReady(Skill):
    def __init__(self, timeout=5.0, timer=False):
        self.name, self.claims, self.timeout, self.timer = "wait_ready", (), timeout, timer

    def start(self, ctx):
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + self.timeout

    def step(self, ctx):
        return Status.DONE if ((ctx.blackboard.get("pw_ready", False) and not self.timer) or ctx.t - self.t0 > self.timeout) else Status.RUNNING


def held_ok(ctx):
    f = CW.grip_forces(ctx, R, U)
    return (sum(f.values()) > 3.0, f"grip {sum(f.values()):.1f} N")


# ---- re-pose the held umbrella to a work pose, then the L hand gathers the bundle (closes the ribs, lays the gores): E4
WORK_P = np.array([E("WX", 0.12), E("WY", -0.16), E("WZ", 0.84)])
WORK_U = np.array([E("WUX", -0.85), E("WUY", 0.35), E("WUZ", 0.39)])
S_G = E("SG", 0.41)                       # shaft coordinate (m from the foot) of the gathering hand's centre
GOBJ = ("umbrella_canopy", "umbrella", "umbrella_runner", "umbrella_strap")


def repose_goals(ctx):
    ih = CW.in_hand(ctx, R, U)
    p, Ro = um(ctx)
    u = WORK_U / np.linalg.norm(WORK_U)
    Rt = rot_to(Ro[:, 2], u) @ Ro
    Rm = rot_to(Ro[:, 2], Ro[:, 2] + 0.5 * (u - Ro[:, 2])) @ Ro
    gs = [SD.wrist_pose(ih, 0.5 * (p + WORK_P), Rm), SD.wrist_pose(ih, WORK_P, Rt)]
    if E("QNREP", 1):
        nat_fill(ctx, QN_REP, gs[-1], "repose")
    return gs


def gc(ctx):
    p, Ro = um(ctx)
    return p + S_G * Ro[:, 2], Ro


def canopy_r95(ctx):
    ex = ctx.obs.get("extra", {})
    V = np.asarray(ex["canopy_verts"], float).reshape(-1, 3)
    p, Ro = um(ctx)
    w = V - p
    rad = np.linalg.norm(w - np.outer(w @ Ro[:, 2], Ro[:, 2]), axis=1)
    return float(np.percentile(rad, 95)), float(np.degrees(np.max(np.asarray(ex["umbrella_ribs"], float))))


def gwrap(ctx):
    if "gw" not in S:
        pc, Ro = gc(ctx)
        ko, best = FH.keep_outs(ctx, L), None
        azs = np.arange(E("AZ0", 0.0), 360.0, E("AZS", 45.0)) if E("GAZ", 225.0) < 0 else [E("GAZ", 225.0)]
        for az in azs:
            for ts in ((1.0, -1.0) if E("GTS", -1.0) == 0 else (E("GTS", -1.0),)):
                try:
                    w = CW.CylWrap(ctx, L, radius=E("GR", 0.03), height=0.10, palm_az=float(az), thumb_side=ts)
                except Exception as ex:  # noqa: BLE001
                    print("GCAND none", az, ts, str(ex)[:80], flush=True)
                    continue
                (qq, s_), = FH.chain(ctx, L, [w.wrist_pose(pc, Ro)], [w.q(-1.0)], ko, iters=120)
                dev, fl = abs(math.degrees(qq.get("L_wrist_dev", 0.0))), abs(math.degrees(qq.get("L_wrist_flex", 0.0)))
                c = s_.pos_err_m * 1e3 + 0.5 * max(0.0, dev - 15.0) + 0.3 * max(0.0, fl - 40.0)
                print("GCAND az", az, "ts", ts, "ik mm", round(s_.pos_err_m * 1e3, 1), "rot", round(float(getattr(s_, "rot_err_deg", -1.0)), 1), "dev", round(dev), "flex", round(fl), "cost", round(c, 1), flush=True)
                if best is None or c < best[1]:
                    best = (w, c, az, ts)
        S["gw"] = best[0]
        print("GWRAP az", best[2], "ts", best[3], "cost", round(best[1], 1), "centre", pc.round(3), flush=True)
    return S["gw"]


def orbit_goals(ctx):
    pc, Ro = gc(ctx)
    out = []
    for dz in np.linspace(0.0, E("ORB", 100.0), int(E("ORB_N", 5)))[1:]:
        a = math.radians(dz)
        Rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
        out.append(gwrap(ctx).wrist_pose(pc, Ro @ Rz))
    return out


class Gather(Skill):
    """Close the wrap onto the bundle (q -> first contact at the planned radius), then a per-digit force regulator keeps squeezing: the ribs
    fold (1-DOF linkage) and the gores are laid by the closing digits. Never ends by itself (`until`)."""

    def __init__(self, T=1.2, targets=None, wrap=None, name="gather"):
        self.name, self.claims, self.T, self.wrapfn = name, (f"{L}_hand",), float(T), wrap
        self.tg = {"thumb": E("G_TH", 4.0), "index": E("G_F", 3.0), "middle": E("G_F", 3.0), "ring": E("G_F", 3.0), "little": 2.0, **(targets or {})}

    def start(self, ctx):
        from hoigenbench.skills.reach import commanded
        self.w = (self.wrapfn or gwrap)(ctx)
        self.qa = commanded(ctx, list(self.w.q_contact))
        self.t0, self.reg, self.tl = ctx.t, None, -1.0
        self.dirs = self.w.press_dirs()
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        from hoigenbench.skills.reach import write
        t = ctx.t - self.t0
        if t < self.T:
            u = t / self.T
            u = u * u * (3 - 2 * u)
            write(ctx, {n: self.qa[n] * (1 - u) + self.w.q_contact[n] * u for n in self.qa})
            for d in CW.DIGITS:
                ctx.cmd.effort(f"{L}_{d}", 1.0)
        else:
            if self.reg is None:
                self.reg = CW._Reg(L, GOBJ, self.w.q_contact, self.dirs, self.tg, rate=0.6, past_max=E("GPAST", 1.2))
            if not hasattr(self, "tg0"):
                self.tg0 = dict(self.reg.tg)
            k_ = float(ctx.blackboard.get("g_clamp", E("FWD", 1.0) if self.name == "hold2" else 1.0))
            self.reg.tg = {d: v * k_ for d, v in self.tg0.items()}
            if self.name == "press" and ctx.blackboard.get("th_lift") is not None:   # lift the thumb off (past < 0), slide, re-close
                if ctx.blackboard["th_lift"]:
                    self.reg.tg["thumb"] = 0.0
                    if not getattr(self, "_thl", False):
                        self.reg.past["thumb"], self._thl = -E("TH_LIFT", 0.6), True
                elif getattr(self, "_thl", False):
                    self.reg.past["thumb"], self._thl = max(0.0, self.reg.past["thumb"]), False
            self.reg.update(ctx)
        if ctx.t - self.tl >= 0.5:
            self.tl = ctx.t
            r, rb = canopy_r95(ctx)
            ex_ = ctx.obs.get("extra", {})
            print(f"{self.name.upper()} snap {float(ex_.get('umbrella_snap', 0)):.0f} press {float(ex_.get('umbrella_snap_press', 0)):.1f} turns {w2_turns(ctx):.2f} tipd {w2_tipd(ctx) * 1e3:.0f} mm |", end=" ")
            print(f"GATHER t {ctx.t:.1f} r95 {r * 1e3:.0f} mm ribs max {rb:.1f} deg F {self.reg.row() if self.reg else CW.grip_forces(ctx, L, GOBJ)} past {({d: round(v, 2) for d, v in self.reg.past.items()} if self.reg else {})}", flush=True)
        return Status.RUNNING


def gathered(ctx):
    r, rb = canopy_r95(ctx)
    if r <= E("G_R95", 0.057) and rb <= 15.0:
        S.setdefault("g_ok", ctx.t)
    else:
        S.pop("g_ok", None)
    return "g_ok" in S and ctx.t - S["g_ok"] >= E("G_HOLD", 1.0)


# ---- in-air strap winding (stage "strap"): the R hand re-poses the gathered umbrella to a "torch" hold (leaning the other way, so the strap's rib is
# uphill and the strap drapes over the bundle by gravity), the L hand carries the strap end round and presses the fastener
from hoigenbench.skills.reach import commanded, write  # noqa: E402


class WOpen(Skill):
    def __init__(self, side, qfn, T=0.6, name="open_to"):
        self.name, self.claims, self.side, self.qfn, self.T = name, (f"{side}_hand",), side, qfn, float(T)

    def start(self, ctx):
        self.q1 = dict(self.qfn(ctx))
        self.q0, self.t0 = commanded(ctx, list(self.q1)), ctx.t
        self.t_expected_end = ctx.t + self.T

    def step(self, ctx):
        u = min(1.0, (ctx.t - self.t0) / self.T)
        u = u * u * (3 - 2 * u)
        write(ctx, {n: self.q0[n] * (1 - u) + self.q1[n] * u for n in self.q1})
        return Status.DONE if u >= 1.0 else Status.RUNNING


class WFlag(Skill):
    def __init__(self, key):
        self.name, self.claims, self.key = "flag_" + key, (), key

    def start(self, ctx):
        self.t_expected_end = ctx.t + 0.1

    def step(self, ctx):
        ctx.blackboard[self.key] = True
        return Status.DONE


TORCH_P = np.array([E("TPX", -0.15), E("TPY", -0.10), E("TPZ", 0.80)])
TORCH_U = np.array([E("TUX", 0.75), E("TUY", 0.0), E("TUZ", 0.66)])


def torch_goals(ctx):
    ih = CW.in_hand(ctx, R, U)
    p, Ro = um(ctx)
    u = TORCH_U / np.linalg.norm(TORCH_U)
    a, out = Ro[:, 2], []
    for f in (0.35, 0.7, 1.0):
        m = a + f * (u - a)
        out.append(SD.wrist_pose(ih, p + f * (TORCH_P - p), rot_to(a, m / np.linalg.norm(m)) @ Ro @ Rz(f * E("TROLL", 0.0))))
    return out


def strap_stage():
    return SP.Stage("strap", [
        SP.Raw(Step("L_sopen", WOpen(L, lambda c: gwrap(c).q(-1.0), T=0.6, name="L_sopen"), lane="L_hand", after="L_gather")),
        SP.Move("L_sclear", L, goals=lambda c: [gwrap(c).wrist_pose(gc(c)[0], gc(c)[1] @ Rz(E("ORB", 100.0)), back=0.10)], hand_q=lambda c: gwrap(c).q(-1.0),
                allow=("umbrella*",), T=1.2, after="L_sopen", reach_tol=(30.0, 25.0)),
        SP.Home("L_shome", L, T=1.8, after="L_sclear"),
        SP.Move("R_torch", R, goals=torch_goals, held=U, allow=("umbrella*",), T=E("T_TORCH", 3.2), after="L_sclear", step_kw=dict(claims=("R_arm",), hold_s=0.5)),
        SP.Raw(Step("s_wait", WaitReady(timeout=E("T_SW", 1.5), timer=True), lane="flag4", after="R_torch")),
    ], physics=True)


def shaft_frame(ctx):
    """(foot, a, u, h): a = the shaft axis, u = the up-most direction perpendicular to it, h = a x u (cross-section coordinates)."""
    p, Ro = um(ctx)
    a = Ro[:, 2]
    u = np.array([0.0, 0.0, 1.0]) - a[2] * a
    u /= np.linalg.norm(u)
    return p, a, u, np.cross(a, u)


def strap_frame(ctx, k):
    """Flap frame (centre, R) of strap link k: x = along the strap toward the tip, y ~ the shaft axis, z = x cross y (the thin normal)."""
    V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
    a = um(ctx)[1][:, 2]
    d = V[k + 1] - V[k]
    d /= np.linalg.norm(d)
    z = np.cross(d, a)
    z /= np.linalg.norm(z)
    return 0.5 * (V[k] + V[k + 1]), np.stack([d, np.cross(z, d), z], 1)


def rot_about(a, deg):
    t = math.radians(deg)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(t) * K + (1.0 - math.cos(t)) * K @ K


class ReachTab(Skill):
    """Plan-time gate table (dev, stage "reach"): the L pad pinch on the hanging strap tail (3 links, both thumb sides, phi every 30 deg), then for
    the reachable grasps the IK of the carried link along an orbit round the bundle in both senses (W1 = toward the body first, W2 = away first),
    the hand rolled psi about the shaft. IK only: the keep-outs hold the table / body / other arm, NOT the umbrella."""

    def __init__(self):
        self.name, self.claims = "reach_tab", ()

    def start(self, ctx):
        from _lib import padpinch as PD
        self.t_expected_end = ctx.t + 0.1
        p, a, u, h = shaft_frame(ctx)
        V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
        N = len(V) - 1
        ko = FH.keep_outs(ctx, L, table=True)
        HB, rows = np.array([0.02, 0.01, 0.0006]), []
        print("REACH foot", p.round(3), "a", a.round(2), "u", u.round(2), "h", h.round(2), flush=True)
        for k in (N - 2, N - 5, N - 8):
            c, Rf = strap_frame(ctx, k)
            print("REACH link", k, "centre world", c.round(3), "h u mm", round(float((c - p) @ h) * 1e3), round(float((c - p) @ u) * 1e3), "dir", Rf[:, 0].round(2), flush=True)
            for sign in (1, -1):
                try:
                    gs = PD.plan(ctx, L, HB, 2, sign=sign, phis=np.radians(np.arange(0.0, 360.0, 30.0)), off=(0.0, 0.0, 0.0), pose=(c, Rf), ik=True, ko=ko, top=12)
                except Exception as ex:  # noqa: BLE001
                    print("REACH plan failed", k, sign, str(ex)[:120], flush=True)
                    continue
                print("REACH pinch link", k, "sign", sign, "(phi: err_mm rot flex dev pron)", {round(math.degrees(g.phi)): (g.ik["err_mm"], g.ik["rot_deg"], g.ik["wrist_flex"], g.ik["wrist_dev"], g.ik["pron"]) for g in gs}, flush=True)
                rows += [(k, sign, g, c, Rf) for g in gs]
        ok = [r for r in rows if r[2].ik["err_mm"] <= 6.0 and r[2].ik["rot_deg"] <= 6.0]
        ok.sort(key=lambda r: max(0.0, abs(r[2].ik["wrist_flex"]) - 45) + 2 * max(0.0, abs(r[2].ik["wrist_dev"]) - 15) + max(0.0, abs(r[2].ik["pron"]) - 60) + r[2].ik["err_mm"])
        print("REACH reachable pinches", len(ok), "of", len(rows), flush=True)
        seen, pick = set(), []
        for r in ok:
            key = (r[1], round(math.degrees(r[2].phi)))
            if key not in seen:
                seen.add(key)
                pick.append(r)
        W1 = [(-14, -10), (-12, 5), (-3, 11.5), (5, 9), (8, 1), (7, -3)]
        for k, sign, g, c, Rf in pick[:int(E("REACH_N", 6))]:
            s0 = float((c - p) @ a)
            for wn, knots in (("W1", W1), ("W2", [(-x, y) for x, y in W1])):
                for hh, uu in knots:
                    ck, res = p + s0 * a + 0.01 * hh * h + 0.01 * uu * u, []
                    for psi in range(-180, 180, 45):
                        (qq, s_), = FH.chain(ctx, L, [g.wrist(ck, rot_about(a, psi) @ Rf)], [g.q_open(OPEN, OPEN)], ko, iters=120)
                        res.append((round(s_.pos_err_m * 1e3, 1), psi, round(float(getattr(s_, "rot_err_deg", -1.0))), round(math.degrees(qq.get("L_wrist_flex", 0.0))), round(math.degrees(qq.get("L_wrist_dev", 0.0))), round(math.degrees(qq.get("L_forearm_pron", 0.0)))))
                    res.sort()
                    print("REACH orbit link", k, "sign", sign, "phi", round(math.degrees(g.phi)), wn, "knot hu cm", (hh, uu), "best (err_mm psi rot flex dev pron)", res[:3], flush=True)

    def step(self, ctx):
        return Status.DONE


def reach_stage():
    return SP.Stage("reach", [
        SP.Raw(Step("L_sopen", WOpen(L, lambda c: gwrap(c).q(-1.0), T=0.6, name="L_sopen"), lane="L_hand", after="L_gather")),
        SP.Move("L_sclear", L, goals=lambda c: [gwrap(c).wrist_pose(gc(c)[0], gc(c)[1] @ Rz(E("ORB", 100.0)), back=0.10)], hand_q=lambda c: gwrap(c).q(-1.0),
                allow=("umbrella*",), T=1.2, after="L_sopen", reach_tol=(30.0, 25.0)),
        SP.Raw(Step("reach_tab", ReachTab(), lane="flag4", after="L_sclear")),
    ], physics=True)


# ---- stage "wind" (bench): pinch the hanging strap tail, carry it round the bundle toward the body, over the top and down the far side, let go
def wind_grasp(ctx):
    if "wg" not in S:
        from _lib import padpinch as PD
        V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
        k = len(V) - 3 + int(E("WLINK", 0))
        c, Rf = w2_nom(ctx, k) if "w2" in STG else strap_frame(ctx, k)
        gs = []
        for sg in [int(x) for x in os.environ.get("WSIGN", "1").split(",")]:
            gs += PD.plan(ctx, L, np.array([0.02, 0.01, 0.0006]), 2, sign=sg, phis=np.radians([float(x) for x in os.environ.get("WPHIS", "300,270,330,240").split(",")]),
                          off=(0.0, 0.0, 0.0), pose=(c, Rf), ik=True, ko=FH.keep_outs(ctx, L, table=True), top=int(E("PK_TOP", 6)))
        print("WIND pinch link", k, "centre", c.round(3), "(phi: err_mm rot flex dev pron)", {round(math.degrees(g.phi)): (g.ik["err_mm"], g.ik["rot_deg"], g.ik["wrist_flex"], g.ik["wrist_dev"], g.ik["pron"]) for g in gs}, flush=True)
        def _app(g):                    # the approach (back) direction of each grasp in the strap frame (x to the tip, y ~ shaft, z normal)
            return np.round(Rf.T @ (np.asarray(g.wrist(c, Rf, back=0.04).p, float) - np.asarray(g.wrist(c, Rf, back=0.0).p, float)) / 0.04, 2).tolist()
        print("PK grasps (phi sign: err flex dev pron back_dir)", [(round(math.degrees(g.phi)), g.sign if hasattr(g, "sign") else None, g.ik["err_mm"], g.ik["wrist_flex"], g.ik["wrist_dev"], g.ik["pron"], _app(g)) for g in gs], flush=True)
        ok = [g for g in gs if g.ik["err_mm"] <= 4.0 and g.ik["rot_deg"] <= 5.0]
        if os.environ.get("PK_PHI"):
            ok = [g for g in ok if round(math.degrees(g.phi)) % 360 == int(os.environ["PK_PHI"])] or ok
        ok.sort(key=lambda g: max(0.0, abs(g.ik["wrist_flex"]) - 45) + 2 * max(0.0, abs(g.ik["wrist_dev"]) - 15) + max(0.0, abs(g.ik["pron"]) - 60) + g.ik["err_mm"])
        S["wg"], S["wk"] = ok[0], k
        print("WIND grasp phi", round(math.degrees(ok[0].phi)), flush=True)
    return S["wg"]


def wind_frame(ctx):
    wind_grasp(ctx)
    return strap_frame(ctx, S["wk"])


WKN = [tuple(float(v) for v in r.split(",")) for r in os.environ.get("WKN", "-14,-10,-20;-12,5,-45;-3,11.5,-45;5,9,-45;8,1,-45;7.5,-3,-45").split(";")]


def carry_goals(ctx):
    """Wrist knots carrying the pinched link along WKN = (h cm, u cm, psi deg) in the shaft cross-section; psi = the link's roll about the shaft from its
    hanging direction (-u). The other links follow by their hinges (the chain bends at the pinch)."""
    g = wind_grasp(ctx)
    p, a, u, h = shaft_frame(ctx)
    c0, _ = wind_frame(ctx)
    s0 = float((c0 - p) @ a)
    Rref = np.stack([-u, a, h], 1)
    out = [g.wrist(p + s0 * a + 0.01 * hh * h + 0.01 * uu * u, rot_about(a, psi) @ Rref) for hh, uu, psi in WKN]
    print("WIND carry from hu mm", round(float((c0 - p) @ h) * 1e3), round(float((c0 - p) @ u) * 1e3), "s0", round(s0, 3), "knots", WKN, flush=True)
    return out


def l_wback(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(L)
    p, a, u, h = shaft_frame(ctx)
    return [Pose(np.asarray(W.p, float) + E("WBH", 0.07) * h + E("WBU", 0.03) * u, np.asarray(W.R, float))]


class RHold(Skill):
    """Keeps an arm at its commanded joint targets while other steps run (never ends by itself: `until`)."""

    def __init__(self, side, name="arm_keep"):
        self.name, self.claims, self.side = name, (f"{side}_arm",), side

    def start(self, ctx):
        self.q = commanded(ctx, [f"{self.side}_{j}" for j in ("clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")])
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        write(ctx, self.q)
        return Status.RUNNING


def wpre_goals(ctx):
    g = wind_grasp(ctx)
    c, Rf = wind_frame(ctx)
    p, a, u, h = shaft_frame(ctx)
    via = p + float((c - p) @ a) * a + E("WVH", -0.15) * h + E("WVU", -0.12) * u
    return [g.wrist(via, Rf, back=E("WBACK", 0.04)), g.wrist(c, Rf, back=E("WBACK", 0.04))]


def wind_stage():
    from _lib import flappinch as FP
    ST = "umbrella_strap"
    return SP.Stage("wind", [
        # the R arm must stay claimed: an unclaimed arm sags under the umbrella within 2 s (w1: axis z 0.64 -> -0.10); a Move to the "current" pose
        # shifts it instead (w4: the in-hand IK is 17 mm off and the bundle opened), so RHold re-writes the commanded joint targets
        SP.Raw(Step("R_whold", RHold(R), lane="R_keep", after="L_gather", until=lambda c: bool(c.blackboard.get("w_done", False)), timeout_s=90.0)),
        SP.Raw(Step("L_sopen", WOpen(L, lambda c: gwrap(c).q(-1.0), T=0.6, name="L_sopen"), lane="L_hand", after="L_gather")),
        SP.Move("L_sclear", L, goals=lambda c: [gwrap(c).wrist_pose(gc(c)[0], gc(c)[1] @ Rz(E("ORB", 100.0)), back=0.10)], hand_q=lambda c: gwrap(c).q(-1.0),
                allow=("umbrella*",), T=1.2, after="L_sopen", reach_tol=(30.0, 25.0)),
        # w7: with allow=("umbrella*",) and one goal the L arm went THROUGH the bundle (the handle pivoted 30 deg in the R fist, R thumb 0 N): a via
        # knot on the body side below the bundle, and no contact allowed
        SP.Move("L_wpre", L, goals=wpre_goals, hand_q=lambda c: wind_grasp(c).q_open(OPEN, OPEN),
                T=E("T_WPRE", 3.0), after="L_sclear", reach_tol=(30.0, 25.0), step_kw=dict(claims=("L_arm", "L_hand"), hold_s=0.2)),
        SP.Raw(Step("L_wpinch", FP.FlapPinch(L, wind_grasp, wind_frame, "ws", entities=(ST,), support="thumb", F_goal=E("WF", 2.0), back=E("WBACK", 0.04), name="L_wpinch"),
                    lane=L, after="L_wpre")),
        SP.Raw(Step("L_whold", FP.FlapHold(L, wind_grasp, wind_frame, "ws", entities=(ST,), support="thumb", F_goal=E("WF", 2.0), name="L_whold"), lane="Lh", after="L_wpinch")),
        SP.Move("L_carry", L, goals=carry_goals, allow=("umbrella*",), T=E("T_CARRY", 5.0), after="L_wpinch", reach_tol=(40.0, 30.0),
                step_kw=dict(claims=("L_arm",), hold_s=E("W_HOLD", 0.8))),
        SP.Raw(Step("L_wrel", WFlag("ws_open"), lane="flag5", after="L_carry")),
        SP.Raw(Step("w_wait1", WaitReady(timeout=0.6, timer=True), lane="flag5", after="L_wrel")),
        SP.Move("L_wback", L, goals=l_wback, allow=("umbrella*",), T=1.0, after="w_wait1", reach_tol=(40.0, 30.0), step_kw=dict(claims=("L_arm",), hold_s=0.1)),
        SP.Raw(Step("w_wait2", WaitReady(timeout=E("T_WEND", 2.5), timer=True), lane="flag5", after="L_wback")),
        SP.Raw(Step("w_done", WFlag("w_done"), lane="flag5", after="w_wait2")),
    ], physics=True)


# ---- stage "w2": the strap now hangs OUTSIDE the bundle from gore 2's edge (near-low side). L pinches the tail, carries it COUNTER-clockwise (view from the
# handle: under the bundle to the far side, up, over the top, down the near side), lets go (the tail hangs down the near side over the root), then wraps the
# bundle at the strap station (palm on the near side, on the tail) and squeezes: the thumb folds the tail end under the bundle onto the receiving zone and presses
S_W = E("SW", 0.30)
W2KN = [tuple(float(v) for v in r.split(",")) for r in os.environ.get("W2KN", "4,-20,-30;9,-10,-45;9,0,-45;6,9,-45;-3,11.5,-45;-9,6,-30;-9,-1,-15;-6.5,-3.5,0").split(";")]


def w2_turns(ctx):
    V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
    p, a, u, h = shaft_frame(ctx)
    x, y = (V - p) @ h, (V - p) @ u
    rho = np.hypot(x, y)
    ok = (rho >= 0.005) & (rho <= 0.06)
    d = (np.diff(np.arctan2(y, x)) + np.pi) % (2 * np.pi) - np.pi
    d[~(ok[:-1] & ok[1:])] = 0.0
    return abs(float(d.sum())) / (2 * np.pi)


def w2_tipd(ctx):
    V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
    return float(np.min(np.linalg.norm(V[1:5] - V[-1], axis=1)))


def w2_hu(ctx, X):
    p, a, u, h = shaft_frame(ctx)
    return np.round([float((X - p) @ h) * 1e3, float((X - p) @ u) * 1e3, float((X - p) @ a) * 1e3]).tolist()


def w2_frozen(ctx, k=None):
    """The pinched link's frame, frozen at the first call (after the settle wait): live centre, NOMINAL hanging orientation (x = -u, y = the shaft, z = h).
    A live frame under FlapPinch ran away (c1: the thumb pushed the limp tail, the frame moved, the hand followed it 16 cm)."""
    if "wf0" not in S:
        S["wf0"] = w2_nom(ctx, S["wk"])
        print("W2 frozen pinch frame at t", round(ctx.t, 2), "centre hus", w2_hu(ctx, S["wf0"][0]), flush=True)
    # live while the link stays within 2 cm of where it was frozen (FlapPinch reads its touch signal from the flap riding up on the thumb: a
    # frozen frame gave "touch NONE" in c2 / c10), frozen beyond that (a live frame alone ran away in c1)
    live = strap_frame(ctx, S["wk"])
    return live if float(np.linalg.norm(live[0] - S["wf0"][0])) <= E("W_LIVE", 0.02) else S["wf0"]


def w2_nom(ctx, k):
    """The MEASURED frame of strap link k (use only when the tail is still: W2Still). A computed hanging place was 25-30 mm off (c11)."""
    return strap_frame(ctx, k)


def w2_clear(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(L)
    p, a, u, h = shaft_frame(ctx)
    r = np.asarray(W.p, float) - p
    r = r - (r @ a) * a
    r /= np.linalg.norm(r)
    return [Pose(np.asarray(W.p, float) + E("W2CL", 0.08) * r, np.asarray(W.R, float))]


def w2_unhook(ctx):
    q = dict(gwrap(ctx).q(-1.0))
    for f_ in ("index", "middle", "ring", "little"):
        for j, v in (("mcp_flex", 0.05), ("curl", 0.08)):
            if f"L_{f_}_{j}" in q:
                q[f"L_{f_}_{j}"] = v
    S["unhook"] = q
    return q


def w2_pre_goals(ctx):
    g = wind_grasp(ctx)
    c, Rf = w2_nom(ctx, S["wk"])
    p, a, u, h = shaft_frame(ctx)
    via = c + E("W2VH", -0.10) * h + E("W2VU", 0.06) * u
    print("W2 pinch link centre (h,u,s mm)", w2_hu(ctx, c), "world", c.round(3), "strap hu", [w2_hu(ctx, v)[:2] for v in np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)[::3]], flush=True)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(L)
    # c3 / c4: the gather hand's fingers stay hooked over the bundle unless it first backs straight out toward the body (c2 did by chance)
    out = [g.wrist(via, Rf, back=E("WBACK", 0.04)), g.wrist(c, Rf, back=E("WBACK", 0.04))]
    if E("PK_VA", 0.0):                  # come DOWN onto the strap's upper edge (pads straddle it), not across it
        out = [g.wrist(c + E("PK_VA", 0.0) * Rf[:, 1] + E("PK_VZ", 0.0) * Rf[:, 2], Rf, back=E("WBACK", 0.04)), g.wrist(c, Rf, back=E("WBACK", 0.04))]
        if E("PK_DOWN", 0.0):            # end ABOVE the final grasp (same orientation), then pk_seat descends straight down (the tip links curl)
            g0 = g.wrist(c, Rf, back=0.0)
            out = [Pose(np.asarray(g0.p, float) + (E("PK_DOWN", 0.0) + E("PK_VA", 0.0)) * Rf[:, 1], np.asarray(g0.R, float)),
                   Pose(np.asarray(g0.p, float) + E("PK_DOWN", 0.0) * Rf[:, 1], np.asarray(g0.R, float))]
    if E("WRY", 0.0):                    # first move the high L hand out to the left (world +y), clear of the upright bundle
        out.insert(0, Pose(np.asarray(W.p, float) + np.array([0.0, E("WRY", 0.0), E("WRZ", 0.0)]), np.asarray(W.R, float)))
    if os.environ.get("WK1"):            # cumulative world offsets (m) of the L wrist before the via (leave the leaning bundle first)
        d, pre = np.zeros(3), []
        for r in os.environ["WK1"].split(";"):
            d = d + np.array([float(v) for v in r.split(",")])
            pre.append(Pose(np.asarray(W.p, float) + d, np.asarray(W.R, float)))
        out = pre + out
    return out


def w2_out(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(L)
    p, a, u, h = shaft_frame(ctx)
    # lift the palm straight off first (c10: backing out at once dragged the fingertips over the bundle: the umbrella jerked and the tail swung +-6 cm)
    r = np.asarray(W.p, float) - p
    r = r - (r @ a) * a
    r /= np.linalg.norm(r)
    p1 = np.asarray(W.p, float) + E("W2LIFT", 0.05) * r
    if E("WOUTF", 0.0):                    # pull the hand straight back along its own fingers (the tips sit between gores at r ~35 mm)
        ft = np.asarray(k.fingertips(L), float)[1:]
        df = np.asarray(W.p, float) - ft.mean(0)
        df /= np.linalg.norm(df)
        p1 = np.asarray(W.p, float) + E("WOUTF", 0.10) * df
        print("PK wout along fingers", df.round(2), "radial", r.round(2), flush=True)
    return [Pose(p1, np.asarray(W.R, float)), Pose(p1 - E("W2OUT", 0.12) * h + E("W2OUTU", 0.02) * u, np.asarray(W.R, float))]


class W2Still(Skill):
    """Waits until the pinched strap link moves slower than `v` m/s for `hold` s (the tail is a slow pendulum after any bump), or `timeout`.
    hand_q: keeps the L hand in that posture meanwhile (an unclaimed hand relaxes open and its index pushed the tail 6 cm: c11)."""

    def __init__(self, v=0.02, hold=0.4, timeout=6.0, hand_q=None, name="w2_still"):
        self.name, self.claims, self.v, self.hold, self.timeout, self.hq = name, ((f"{L}_hand",) if hand_q else ()), v, hold, timeout, hand_q

    def start(self, ctx):
        self.t0, self.tq, self.pl = ctx.t, None, None
        self.t_expected_end = ctx.t + self.timeout

    def step(self, ctx):
        if self.hq:
            write(ctx, self.hq(ctx))
        V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
        c = 0.5 * (V[-3] + V[-2])
        sp = 1.0 if self.pl is None else float(np.linalg.norm(c - self.pl)) / max(ctx.dt, 1e-6)
        self.pl = c
        self.tq = (self.tq if self.tq is not None else ctx.t) if sp <= self.v else None
        if (self.tq is not None and ctx.t - self.tq >= self.hold) or ctx.t - self.t0 >= self.timeout:
            print(f"W2 still ({self.name}) t {ctx.t:.2f} waited {ctx.t - self.t0:.2f} s speed {sp * 1e3:.0f} mm/s link at", w2_hu(ctx, c), flush=True)
            return Status.DONE
        return Status.RUNNING


def w2_carry_goals(ctx):
    g = wind_grasp(ctx)
    p, a, u, h = shaft_frame(ctx)
    c0, _ = wind_frame(ctx)
    s0 = float((c0 - p) @ a)
    Rref = np.stack([-u, a, h], 1)
    out = [g.wrist(p + s0 * a + 0.01 * hh * h + 0.01 * uu * u, rot_about(a, psi) @ Rref) for hh, uu, psi in W2KN]
    print("W2 carry from", w2_hu(ctx, c0), "knots", W2KN, flush=True)
    return out


def w2_back(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(L)
    p, a, u, h = shaft_frame(ctx)
    return [Pose(np.asarray(W.p, float) + E("W2BH", -0.05) * h + E("W2BU", -0.02) * u + E("W2BA", 0.03) * a, np.asarray(W.R, float))]


def w2_pc(ctx):
    p, Ro = um(ctx)
    return p + S_W * Ro[:, 2], Ro


def pwrap(ctx):
    if "pw2" not in S:
        pc, Ro = w2_pc(ctx)
        ko, best = FH.keep_outs(ctx, L), None
        azs, taz = [float(x) for x in os.environ.get("PAZ", "225").split(",")], None
        if E("PAZT", 0.0):
            pb = Ro.T @ (np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)[-1] - pc)
            taz = math.degrees(math.atan2(pb[1], pb[0]))
            azs = [taz + d for d in range(-90, 91, 15)]
            print("PTIP body az", round(taz), "tipd mm", round(w2_tipd(ctx) * 1e3), flush=True)
        for az in azs:
            try:
                w = CW.CylWrap(ctx, L, radius=E("PR", 0.04), height=0.10, palm_az=az, thumb_side=E("PTS", -1.0))
            except Exception as ex:  # noqa: BLE001
                print("PCAND none", az, str(ex)[:80], flush=True)
                continue
            (qq, s_), = FH.chain(ctx, L, [w.wrist_pose(pc, Ro)], [w.q(-1.0)], ko, iters=120)
            dev, fl = abs(math.degrees(qq.get("L_wrist_dev", 0.0))), abs(math.degrees(qq.get("L_wrist_flex", 0.0)))
            c = s_.pos_err_m * 1e3 + 0.5 * max(0.0, dev - 15.0) + 0.3 * max(0.0, fl - 40.0)
            rp = getattr(w, "report", {}) or {}
            if taz is not None and rp.get("thumb_az") is not None:
                c += 0.3 * abs((float(rp["thumb_az"]) - taz + 180.0) % 360.0 - 180.0)
            if os.environ.get("PWAZ"):           # aim the palm at a world azimuth in the shaft cross-section (h,u) (-90 = palm under the bundle)
                p_, a_, u_, h_ = shaft_frame(ctx)
                wr = np.asarray(w.wrist_pose(pc, Ro).p, float) - pc
                waz = math.degrees(math.atan2(wr @ u_, wr @ h_))
                c += 0.3 * abs((waz - E("PWAZ", -90.0) + 180.0) % 360.0 - 180.0)
                print("PCAND waz", az, round(waz), "cost", round(c, 1), flush=True)
            print("PCAND az", az, "ik mm", round(s_.pos_err_m * 1e3, 1), "dev", round(dev), "flex", round(fl), "cost", round(c, 1),
                  {k_: rp.get(k_) for k_ in ("thumb_az", "thumb_z_mm", "finger_z_mm", "finger_az", "thumb_touch", "depth_mm")}, flush=True)
            if best is None or c < best[1]:
                best = (w, c, az)
        S["pw2"] = best[0]
        p, a, u, h = shaft_frame(ctx)
        print("PWRAP az", best[2], "cost", round(best[1], 1), "centre", pc.round(3), "body x in (h,u)", np.round([Ro[:, 0] @ h, Ro[:, 0] @ u], 2), flush=True)
    return S["pw2"]


def w2_orbit(ctx):
    pc, Ro = w2_pc(ctx)
    out = []
    for i_, dz in enumerate(np.linspace(0.0, E("P_ORB", 0.0), 4)[1:]):   # ORB_AX: + a slide along the shaft axis (m), ramped over the knots
        out.append(pwrap(ctx).wrist_pose(pc + Ro[:, 2] * E("ORB_AX", 0.0) * (i_ + 1) / 3.0, Ro @ Rz(dz)))
    return out


def crk_goals(ctx):                     # R counter-rolls the umbrella (-az) under L's fingertips on the strap tip, so the root comes to the tip
    ih = CW.in_hand(ctx, R, U)
    p, Ro = um(ctx)
    return [SD.wrist_pose(ih, p, Ro @ Rz(a)) for a in np.linspace(0.0, E("CRK", 0.0), 4)[1:]]




def tip_dist(ctx):                      # measured distance strap tip -> nearest patch point (0..6 cm from the root, 1 cm pitch), from strap_verts
    V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
    ll = float(np.linalg.norm(V[1] - V[0]))
    def at(s_):
        k = min(int(s_ // ll), len(V) - 2); f = (s_ - k * ll) / ll
        return V[k] * (1 - f) + V[k + 1] * f
    d = min(float(np.linalg.norm(at(0.01 * k) - V[-1])) for k in range(7))
    if d <= E("ORB_STOP", 0.0):
        print("ORB_STOP t", round(ctx.t, 3), "tip d mm", round(d * 1e3, 1), flush=True)
    return d

def _strap_tip_rn(ctx):
    V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
    p, Ro = um(ctx); a = Ro[:, 2]; tip = V[-1]
    r = tip - p; r = r - (r @ a) * a
    return tip, r / max(np.linalg.norm(r), 1e-6)

def fpr_tip(ctx):                       # v9 velcro: the MEASURED L fingertip chosen at the first call (nearest to the strap tip)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    F = np.asarray(ctx.kin.fingertips(L), float)
    bb = ctx.blackboard
    if "fpr_k" not in bb:
        tip, _ = _strap_tip_rn(ctx)
        ks = [int(x) for x in str(os.environ.get("FPR_DIG", "1,2,3")).split(",")]
        bb["fpr_k"] = min(ks, key=lambda k: float(np.linalg.norm(F[k] - tip)))
        tip_, rn_ = _strap_tip_rn(ctx); p_, Ro_ = um(ctx); a_ = Ro_[:, 2]
        for k_ in range(5):
            d_ = F[k_] - tip_
            print("FPRD", k_, "d mm", round(float(np.linalg.norm(d_)) * 1e3, 1), "axial", round(float(d_ @ a_) * 1e3, 1), "radial", round(float(d_ @ rn_) * 1e3, 1), flush=True)
        print("FPR t", round(ctx.t, 2), "digit", bb["fpr_k"], "tip-digit mm", round(float(np.linalg.norm(F[bb["fpr_k"]] - tip)) * 1e3, 1), flush=True)
    return F[bb["fpr_k"]].copy(), None

def fpr_tgt(ctx):                       # the strap tip, pushed FPR_IN inward (toward the shaft) + FPR_OUT along its outward normal for the pad
    tip, rn = _strap_tip_rn(ctx)
    return tip + rn * (E("FPR_OUT", 0.006) - E("FPR_IN", 0.008)), None

def fpr_hold(ctx):                      # done once the tab is engaged and has stayed engaged FPR_HOLD s
    ex = ctx.obs.get("extra", {})
    bb = ctx.blackboard
    if float(ex.get("umbrella_snap", 0.0)) > 0.5:
        t0 = bb.setdefault("fpr_eng_t", ctx.t)
        return ctx.t - t0 >= E("FPR_HOLD", 0.3)
    bb.pop("fpr_eng_t", None)
    return False

def fsl_goals(ctx):                     # slide the (relaxed) L wrap along the shaft so digit FSL_K's pad comes over the MEASURED strap tip
    from hoigenbench.skills.reach import link_pose
    wp, wR = link_pose(ctx, "LeftHand")
    ctx.kin.sync(ctx.obs["mj_qpos"])
    F = np.asarray(ctx.kin.fingertips(L), float)
    tip, rn = _strap_tip_rn(ctx); p_, Ro_ = um(ctx); a = Ro_[:, 2]
    k = int(E("FSL_K", 2))
    d = F[k] - tip
    g = -(d @ a) * a * E("FSL_GAIN", 1.0) + a * E("FSL_OFF", 0.0) - rn * E("FSL_IN", 0.0)
    for k_ in range(5):
        d_ = F[k_] - tip
        print("FSLD", k_, "axial", round(float(d_ @ a) * 1e3, 1), "radial", round(float(d_ @ rn) * 1e3, 1), flush=True)
    print("FSL t", round(ctx.t, 2), "digit", k, "move mm", (g * 1e3).round(1), flush=True)
    return [Pose(wp + g, wR)]

def tfix_goals(ctx):                    # v9 velcro: slide the pressing L hand by the MEASURED offset tip -> nearest patch site (tangent to the bundle), plus TFIX_IN inward
    from hoigenbench.skills.reach import link_pose
    wp, wR = link_pose(ctx, "LeftHand")
    V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
    p, Ro = um(ctx)
    a = Ro[:, 2]
    ll = float(np.linalg.norm(V[1] - V[0]))
    def at(s_):
        k = min(int(s_ // ll), len(V) - 2); f = (s_ - k * ll) / ll
        return V[k] * (1 - f) + V[k + 1] * f
    tip = V[-1]
    sites = [at(0.01 * k) for k in range(7)]
    j = int(np.argmin([np.linalg.norm(q - tip) for q in sites]))
    d = sites[j] - tip
    r = tip - p; r = r - (r @ a) * a; rn = r / max(np.linalg.norm(r), 1e-6)
    dt = d - (d @ rn) * rn
    g = E("TFIX", 1.0) * dt - E("TFIX_IN", 0.003) * rn
    print("TFIX t", round(ctx.t, 2), "site", j, "d mm", round(float(np.linalg.norm(d)) * 1e3, 1), "move mm", (g * 1e3).round(1), flush=True)
    return [Pose(wp + g, wR)]

def tpush_goals(ctx):                   # push the L hand so its thumb goes straight in toward the shaft (onto the strap tip over the root)
    from hoigenbench.skills.reach import link_pose
    wp, wR = link_pose(ctx, "LeftHand")
    th, _ = link_pose(ctx, "LeftHandThumb3")
    p, Ro = um(ctx)
    a = Ro[:, 2]
    r = th - p
    rr = r - (r @ a) * a
    d = -rr / max(np.linalg.norm(rr), 1e-6)
    print("TPUSH t", round(ctx.t, 2), "thumb rho mm", round(float(np.linalg.norm(rr)) * 1e3), "dir", d.round(2), flush=True)
    return [Pose(wp + E("THP", 0.0) * d - E("THS", 0.0) * a, wR)]


def w2_snapped(ctx):
    return float(ctx.obs.get("extra", {}).get("umbrella_snap", 0.0)) >= 0.5


class W2Log(Skill):
    def __init__(self, tag):
        self.name, self.claims, self.tag = "w2log_" + tag, (), tag

    def start(self, ctx):
        self.t_expected_end = ctx.t + 0.1

    def step(self, ctx):
        V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
        p, Ro = um(ctx)
        print(f"W2LOG {self.tag} t {ctx.t:.2f} turns {w2_turns(ctx):.2f} tipd {w2_tipd(ctx) * 1e3:.0f} mm snap {w2_snapped(ctx)} r95 {canopy_r95(ctx)[0] * 1e3:.0f} foot {p.round(3)} axis {Ro[:, 2].round(2)} strap hu",
              [w2_hu(ctx, v)[:2] for v in V], flush=True)
        return Status.DONE


# ---- stage "og" (dev gate): L leaves the gather, R re-poses the umbrella to the wrap pose (TORCH_P / TORCH_U), the tail settles, then a plan-time
# table: L pad pinch on the tail link + the IK of the pinched link carried on a circle (radius OGR cm) round the bundle at the strap root's station
class OrbGate(Skill):
    def __init__(self):
        self.name, self.claims = "orb_gate", ()

    def start(self, ctx):
        from _lib import padpinch as PD
        self.t_expected_end = ctx.t + 0.1
        p, a, u, h = shaft_frame(ctx)
        V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
        N = len(V) - 1
        ko = FH.keep_outs(ctx, L, table=True)
        print("OG t", round(ctx.t, 2), "foot", p.round(3), "a", a.round(2), "u", u.round(2), "h", h.round(2), "turns", round(w2_turns(ctx), 2), flush=True)
        print("OG strap hus mm", [w2_hu(ctx, v) for v in V[::2]], flush=True)
        s0 = float((V[0] - p) @ a)
        k = N - 1
        c, Rf = strap_frame(ctx, k)
        rows = []
        for sign in (1, -1):
            try:
                gs = PD.plan(ctx, L, np.array([0.02, 0.01, 0.0006]), 2, sign=sign, phis=np.radians(np.arange(0.0, 360.0, 30.0)), off=(0.0, 0.0, 0.0), pose=(c, Rf), ik=True, ko=ko, top=12)
            except Exception as ex:  # noqa: BLE001
                print("OG plan failed", sign, str(ex)[:100], flush=True)
                continue
            print("OG pinch link", k, "sign", sign, {round(math.degrees(g.phi)): (g.ik["err_mm"], g.ik["wrist_flex"], g.ik["wrist_dev"], g.ik["pron"]) for g in gs}, flush=True)
            rows += [(sign, g) for g in gs if g.ik["err_mm"] <= 6.0]
        rows.sort(key=lambda r: max(0.0, abs(r[1].ik["wrist_flex"]) - 45) + 2 * max(0.0, abs(r[1].ik["wrist_dev"]) - 15) + max(0.0, abs(r[1].ik["pron"]) - 60) + r[1].ik["err_mm"])
        Rref = np.stack([-u, a, h], 1)
        R_ = E("OGR", 9.0)
        for sign, g in rows[:int(E("OGN", 3))]:
            print("OG orbit sign", sign, "phi", round(math.degrees(g.phi)), "(theta: psi err flex dev pron)", flush=True)
            KN = [tuple(float(v) for v in r.split(",")) for r in os.environ["OGK"].split(";")] if os.environ.get("OGK") else [(R_, th) for th in range(0, 360, 30)]
            for rr, th in KN:
                t_ = math.radians(th)
                ck = p + s0 * a + 0.01 * rr * (math.sin(t_) * h - math.cos(t_) * u)
                res = []
                for psi in range(-180, 180, 30):
                    (qq, s_), = FH.chain(ctx, L, [g.wrist(ck, rot_about(a, psi) @ Rref)], [g.q_open(OPEN, OPEN)], ko, iters=120)
                    res.append((round(s_.pos_err_m * 1e3, 1), psi, round(math.degrees(qq.get("L_wrist_flex", 0.0))), round(math.degrees(qq.get("L_wrist_dev", 0.0))), round(math.degrees(qq.get("L_forearm_pron", 0.0)))))
                ok = [r for r in res if r[0] <= 5.0]
                print("OG r", rr, "th", th, "ok psi", [(r[1], r[2], r[3], r[4]) for r in ok], flush=True)

    def step(self, ctx):
        return Status.DONE


def torch_um(ctx):
    """The umbrella pose knots of the torch move (foot, R) and the current pose."""
    p, Ro = um(ctx)
    u = TORCH_U / np.linalg.norm(TORCH_U)
    a, out = Ro[:, 2], []
    for f in (0.35, 0.7, 1.0):
        m = a + f * (u - a)
        out.append((p + f * (TORCH_P - p), rot_to(a, m / np.linalg.norm(m)) @ Ro @ Rz(f * E("TROLL", 0.0))))
    return p, Ro, out


def co_goals(ctx):
    """R carries the umbrella to the wrap pose while the L gather hand moves rigidly with the bundle (it supports it: R alone drops the
    umbrella from the gather pose, og3 38.7 s)."""
    p, Ro, kn = torch_um(ctx)
    ih = CW.in_hand(ctx, R, U)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(L)
    Wp, WR = np.asarray(W.p, float), np.asarray(W.R, float)
    S["co_L"] = [Pose(pt + Rt @ Ro.T @ (Wp - p), Rt @ Ro.T @ WR) for pt, Rt in kn]
    gs = [SD.wrist_pose(ih, pt, Rt) for pt, Rt in kn]
    if E("QNTOR", 1):
        nat_fill(ctx, QN_TOR, gs[-1], "torch")
    return gs


QN_TOR = {}


def og_stage():
    return SP.Stage("og", [
        SP.Move("R_co", R, goals=co_goals, held=U, allow=("umbrella*",), T=E("T_CO", 3.0), after="L_gather", step_kw=dict(claims=("R_arm",), hold_s=0.3),
                plan_kw=dict(q_nom=QN_TOR, w_post=WP_NAT)),
        SP.Move("L_co", L, goals=lambda c: S["co_L"] if "co_L" in S else (co_goals(c) and S["co_L"]), allow=("umbrella*",), T=E("T_CO", 3.0), after="L_gather", step_kw=dict(claims=("L_arm",), hold_s=0.3)),
        SP.Raw(Step("R_ohold", RHold(R), lane="R_keep", after="R_co", until=lambda c: bool(c.blackboard.get("rfix_go" if E("RFIX", 1) else "w_done", False)), timeout_s=60.0)),
        SP.Raw(Step("L_sopen", WOpen(L, lambda c: gwrap(c).q(-1.0), T=0.6, name="L_sopen"), lane="L_hand", after="L_co")),
        SP.Raw(Step("L_sflat", WOpen(L, w2_unhook, T=0.5, name="L_sflat"), lane="L_hand", after="L_sopen")),
        SP.Move("L_wout", L, goals=w2_out, hand_q=lambda c: S["unhook"], allow=("umbrella*",), T=E("T_WOUT", 1.4), after="L_sflat", reach_tol=(30.0, 25.0)),
        *([SP.Home("L_ohome", L, T=1.8, after="L_wout")] if E("OGHOME", 1) else []),
        # the L release nudges the umbrella 15-25 deg in R's fist (thumb 0 N): R re-poses it to the wrap pose (measured in-hand pose)
        *([SP.Raw(Step("rfix_go", WFlag("rfix_go"), lane="flag6", after="L_wout")),
           SP.Move("R_fix", R, goals=torch_goals, held=U, allow=("umbrella*",), T=E("T_RFIX", 1.2), after="rfix_go", step_kw=dict(claims=("R_arm",), hold_s=0.2),
                   plan_kw=dict(q_nom=QN_TOR, w_post=WP_NAT)),
           SP.Raw(Step("R_ohold2", RHold(R), lane="R_keep2", after="R_fix", until=lambda c: bool(c.blackboard.get("w_done", False) or c.blackboard.get("rroll_go", False)), timeout_s=60.0))] if E("RFIX", 1) else []),
        SP.Raw(Step("og_still", W2Still(v=E("W_V1", 0.03), hold=0.3, timeout=E("T_WST1", 8.0), name="og_still"), lane="flag5",
                    after="R_fix" if E("RFIX", 1) else ("L_ohome" if E("OGHOME", 1) else "L_wout"))),
        *([SP.Raw(Step("og_tab", OrbGate(), lane="flag4", after="og_still"))] if "wrap" not in STG else (pk_steps() if E("PK", 0) else wrap_steps())),
    ], physics=True)


def wrap_steps():
    """Free-hand strap wrap (after the og release at the wrap pose): L pad-pinches the strap tip, carries it on an inward spiral round the bundle
    (W2KN knots h,u,psi in the shaft cross-section at the tip's station), logs."""
    from _lib import flappinch as FP
    ST = "umbrella_strap"
    oq = lambda c: wind_grasp(c).q_open(E("W_OPENP", 0.02), E("W_OPENP", 0.02))  # noqa: E731
    return [
        SP.Move("L_wpre", L, goals=w2_pre_goals, hand_q=oq, T=E("T_WPRE", 2.0), after="og_still", reach_tol=(30.0, 25.0), step_kw=dict(claims=("L_arm", "L_hand"), hold_s=0.2)),
        SP.Raw(Step("w_settle2", W2Still(v=E("W_V2", 0.03), timeout=E("T_WSET2", 3.0), hand_q=oq, name="w_settle2"), lane="L_hand", after="L_wpre")),
        SP.Raw(Step("L_wpinch", FP.FlapPinch(L, wind_grasp, lambda c: w2_frozen(c), "ws", entities=(ST,), support="thumb", F_goal=E("WF", 2.0), back=E("WBACK", 0.04), open_c=E("W_OPENC", 0.02), sup_max=E("W_SUPMAX", 0.012), name="L_wpinch"),
                    lane=L, after="w_settle2")),
        SP.Raw(Step("L_whold", FP.FlapHold(L, wind_grasp, wind_frame, "ws", entities=(ST,), support="thumb", F_goal=E("WF", 2.0), name="L_whold"), lane="Lh", after="L_wpinch")),
        SP.Raw(Step("w2log_a", W2Log("pinched"), lane="flag5", after="L_wpinch")),
        SP.Move("L_carry", L, goals=w2_carry_goals, allow=("umbrella*",), T=E("T_CARRY", 5.0), after="L_wpinch", reach_tol=(40.0, 30.0),
                step_kw=dict(claims=("L_arm",), hold_s=E("W_HOLD", 0.4))),
        SP.Raw(Step("w2log_b", W2Log("carried"), lane="flag5", after="L_carry")),
        SP.Raw(Step("w_wait9", WaitReady(timeout=1.0, timer=True), lane="flag5", after="w2log_b")),
        SP.Raw(Step("w2log_c", W2Log("held"), lane="flag5", after="w_wait9")),
    ]


def w2_stage():
    from _lib import flappinch as FP, wipe as WP_
    global FLAT_L
    FLAT_L = {k.replace("R_", "L_", 1): v for k, v in WP_.FLAT_R.items()}
    ST = "umbrella_strap"
    done = lambda c: bool(c.blackboard.get("w_done", False))  # noqa: E731
    return SP.Stage("w2", [
        SP.Raw(Step("R_whold", RHold(R), lane="R_keep", after="L_gather", until=done, timeout_s=90.0)),
        SP.Raw(Step("L_sopen", WOpen(L, lambda c: gwrap(c).q(-1.0), T=0.6, name="L_sopen"), lane="L_hand", after="L_gather")),
        # a FLAT hand + a radial clear pressed the thumb on the canopy (45 N) and the hooked fingers dragged the umbrella down: keep the wind stage's release
        # c5: with q(-1) alone the fingers stay hooked over the far side and the hand drags the umbrella with it: extend the four fingers (thumb as q(-1))
        SP.Raw(Step("L_sflat", WOpen(L, w2_unhook, T=0.5, name="L_sflat"), lane="L_hand", after="L_sopen")),
        SP.Raw(Step("w_settle", WaitReady(timeout=E("T_WSET", 0.3), timer=True), lane="flag5", after="L_sflat")),
        # c5 / c6: the pinch pre-shape (hand_q of L_wpre) is applied at once: on the bundle it CLOSES the hand round it and the arm drags the umbrella
        # away. Back straight out toward the body with the open hand first, then shape the pinch
        SP.Move("L_wout", L, goals=w2_out, hand_q=lambda c: S["unhook"], allow=("umbrella*",), T=E("T_WOUT", 1.4), after="w_settle", reach_tol=(30.0, 25.0)),
        SP.Raw(Step("w_still1", W2Still(v=E("W_V1", 0.03), hold=0.3, timeout=E("T_WST1", 8.0), name="w_still1"), lane="flag5", after="L_wout")),
        SP.Move("L_wpre", L, goals=w2_pre_goals, hand_q=lambda c: wind_grasp(c).q_open(E("W_OPENP", 0.02), E("W_OPENP", 0.02)),
                T=E("T_WPRE", 2.6), after="w_still1", reach_tol=(30.0, 25.0), step_kw=dict(claims=("L_arm", "L_hand"), hold_s=0.2)),
        SP.Raw(Step("w_settle2", W2Still(v=E("W_V2", 0.03), timeout=E("T_WSET2", 4.0), hand_q=lambda c: wind_grasp(c).q_open(E("W_OPENP", 0.02), E("W_OPENP", 0.02)), name="w_settle2"), lane="L_hand", after="L_wpre")),
        SP.Raw(Step("L_wpinch", FP.FlapPinch(L, wind_grasp, lambda c: w2_frozen(c), "ws", entities=(ST,), support="thumb", F_goal=E("WF", 2.0), back=E("WBACK", 0.04), open_c=E("W_OPENC", 0.02), sup_max=E("W_SUPMAX", 0.012), name="L_wpinch"),
                    lane=L, after="w_settle2")),
        SP.Raw(Step("L_whold", FP.FlapHold(L, wind_grasp, wind_frame, "ws", entities=(ST,), support="thumb", F_goal=E("WF", 2.0), name="L_whold"), lane="Lh", after="L_wpinch")),
        SP.Raw(Step("w2log_a", W2Log("pinched"), lane="flag5", after="L_wpinch")),
        SP.Move("L_carry", L, goals=w2_carry_goals, allow=("umbrella*",), T=E("T_CARRY", 6.0), after="L_wpinch", reach_tol=(40.0, 30.0),
                step_kw=dict(claims=("L_arm",), hold_s=E("W_HOLD", 0.4))),
        SP.Raw(Step("w2log_b", W2Log("carried"), lane="flag5", after="L_carry")),
        SP.Raw(Step("L_wrel", WFlag("ws_open"), lane="flag5", after="w2log_b")),
        SP.Raw(Step("w_wait1", WaitReady(timeout=0.5, timer=True), lane="flag5", after="L_wrel")),
        SP.Move("L_wback", L, goals=w2_back, allow=("umbrella*",), T=0.8, after="w_wait1", reach_tol=(40.0, 30.0), step_kw=dict(claims=("L_arm",), hold_s=0.1)),
        SP.Raw(Step("w2log_c", W2Log("released"), lane="flag5", after="L_wback")),
        SP.Move("L_ppre", L, goals=lambda c: [pwrap(c).wrist_pose(*w2_pc(c), back=E("PBACK", 0.10))], hand_q=lambda c: pwrap(c).q(-1.0), after="w2log_c",
                T=E("T_PPRE", 1.6), reach_tol=(30.0, 25.0)),
        SP.Move("L_pseat", L, goals=lambda c: [pwrap(c).wrist_pose(*w2_pc(c), back=0.0)], hand_q=lambda c: pwrap(c).q(-1.0), allow=("umbrella*",),
                T=E("T_PSEAT", 1.3), after="L_ppre", reach_tol=(30.0, 25.0)),
        SP.Raw(Step("L_press", Gather(T=E("T_PCLOSE", 1.0), targets={"thumb": E("P_TH", 18.0), "index": E("P_F", 5.0), "middle": E("P_F", 5.0), "ring": E("P_F", 5.0), "little": 3.0},
                                      wrap=pwrap, name="press"), lane="L_hand", after="L_pseat", until=lambda c: bool(c.blackboard.get("p_open", False)), timeout_s=20.0)),
        SP.Raw(Step("p_wait", WaitReady(timeout=E("T_PRESS", 3.0), timer=True), lane="flag5", after="L_pseat")),
        *([SP.Move("L_porbit", L, goals=w2_orbit, allow=("umbrella*",), T=E("T_PORB", 1.5), after="p_wait", reach_tol=(40.0, 30.0), step_kw=dict(claims=("L_arm",), hold_s=0.3))]
          if E("P_ORB", 0.0) != 0.0 else []),
        SP.Raw(Step("w2log_d", W2Log("pressed"), lane="flag5", after="L_porbit" if E("P_ORB", 0.0) != 0.0 else "p_wait")),
        SP.Raw(Step("p_open", WFlag("p_open"), lane="flag5", after="w2log_d")),
        SP.Raw(Step("L_popen", WOpen(L, lambda c: pwrap(c).q(-1.0), T=0.6, name="L_popen"), lane="L_hand", after="p_open")),
        SP.Move("L_pclear", L, goals=lambda c: [pwrap(c).wrist_pose(*w2_pc(c), back=0.10)], hand_q=lambda c: pwrap(c).q(-1.0),
                allow=("umbrella*",), T=1.0, after="L_popen", reach_tol=(30.0, 25.0)),
        SP.Raw(Step("w2log_e", W2Log("let_go"), lane="flag5", after="L_pclear")),
        SP.Raw(Step("w_done", WFlag("w_done"), lane="flag5", after="w2log_e")),
        SP.Home("L_home3", L, T=2.0, after="L_pclear"),
    ], physics=True)


def stages(info, ctx):
        st = [SP.Stage("pick", [
            SP.Raw(Step("cumon", Mon(), lane="mon0")),
            *PW.pick_steps(R, U, grasp, key="pw", prefix="R_pw", allow=("table*", "umbrella*"), servo_kw=dict(log_every=2.0)),
            SP.Raw(Step("wait_ready", WaitReady(), lane="flag", after="R_pw_close")),
            SP.Move("R_lift", R, goals=lift_goals, held=U, allow=("umbrella*", "table*"), T=E("T_LIFT", 2.0), after="wait_ready",
                    step_kw=dict(claims=("R_arm",), hold_s=0.5), plan_kw=dict(q_nom=QN_LIFT, w_post=WP_NAT)),
        ], exit=held_ok)]
        if "slide" in STG:
            from _lib import padpinch as PD
            st.append(SP.Stage("slide", [
                SP.Move("L_reach", L, goals=r_pre, hand_q=r_open_q, after="R_lift", settle=True, T=E("T_LR", 2.4)),
                SP.Raw(Step("L_pinchpull", PD.PadPinchPull(L, RUN, rgrasp, "rk", axis=lambda c: -um(c)[1][:, 2], dist=E("PULL", 0.225), T=E("T_PULL", 3.4), done=lambda c: slid(c, E("Q_DONE", 0.209))[0],
                                                           F_goal=F_GOAL, F_pull=F_GOAL, regrips=2, hold_s=0.6, grip_kw=dict(open_t=OPEN, open_f=OPEN), seat_kw=dict(moved_max=E("MOVED", 0.05)),
                                                           pull_kw=dict(slip_mm=30.0)), lane="L", after="L_reach_settle")),
            ], exit=slid, exit_on="L_pinchpull", physics=True))
        if "release" in STG:
            from _lib import padpinch as PD

            def l_clear(ctx):
                pos, Rm = PD.obj_pose(ctx, RUN)
                return [rgrasp(ctx).wrist(pos, Rm, back=E("CLR", 0.07))]
            st.append(SP.Stage("release", [
                SP.Move("L_clear", L, goals=l_clear, hand_q=r_open_q, allow=("umbrella*",), T=1.4, after="L_pinchpull", reach_tol=(20.0, 15.0)),
                SP.Home("L_home", L, T=2.2, after="L_clear"),
            ]))
        if "gather" in STG:
            st.append(SP.Stage("gather", [
                SP.Move("R_repose", R, goals=repose_goals, held=U, allow=("umbrella*",), T=E("T_REP", 2.4), after="L_home",
                        step_kw=dict(claims=("R_arm",), hold_s=0.4), plan_kw=dict(q_nom=QN_REP, w_post=WP_NAT)),
                SP.Move("L_gpre", L, goals=lambda c: [gwrap(c).wrist_pose(*gc(c), back=E("GBACK", 0.14))], hand_q=lambda c: gwrap(c).q(-1.0), after="R_repose",
                        settle=True, T=E("T_GPRE", 2.2)),
                SP.Move("L_gseat", L, goals=lambda c: [gwrap(c).wrist_pose(*gc(c), back=0.0)], hand_q=lambda c: gwrap(c).q(-1.0), allow=("umbrella*",),
                        T=E("T_GSEAT", 1.6), after="L_gpre_settle", reach_tol=(30.0, 25.0)),
                # the first seat pushes the rib fan closed and ends short (g1: wrist 4 cm out); the second seats the palm on the closed bundle
                SP.Move("L_gseat2", L, goals=lambda c: [gwrap(c).wrist_pose(*gc(c), back=E("GBACK2", 0.0))], hand_q=lambda c: gwrap(c).q(-1.0), allow=("umbrella*",),
                        T=E("T_GSEAT2", 1.2), after="L_gseat", reach_tol=(30.0, 25.0)),
                # the closed hand lays only the gores under its pads; they stay laid (hinge friction), so the hand then orbits round the shaft
                # (the wrap pose turned about the axis) and its pads sweep the other gores over: the winding stroke
                SP.Raw(Step("L_gather", Gather(), lane="L_hand", after="L_gseat2", until=gathered, timeout_s=E("T_GATHER", 9.0))),
                SP.Raw(Step("g_wait", WaitReady(timeout=E("T_GCLOSE", 1.8), timer=True), lane="flag2", after="L_gseat2")),
                SP.Move("L_orbit", L, goals=orbit_goals, allow=("umbrella*",), T=E("T_ORB", 3.5), after="g_wait", reach_tol=(40.0, 30.0),
                        step_kw=dict(claims=("L_arm",), hold_s=0.3)),
            ], physics=True))
        if "roll" in STG:              # DEV PROBE: one roll stroke of the held umbrella about its shaft (bench rig: - sense winds the strap)
            def roll_goals(ctx):
                ih = CW.in_hand(ctx, R, U)
                p, Ro = um(ctx)
                return [SD.wrist_pose(ih, p, Ro @ Rz(a)) for a in np.linspace(0.0, E("RROLL", -90.0), 4)[1:]]
            st.append(SP.Stage("roll", [
                SP.Move("R_roll", R, goals=roll_goals, held=U, allow=("umbrella*",), T=E("T_ROLL", 2.5), after="L_orbit",
                        step_kw=dict(claims=("R_arm",), hold_s=0.3)),
            ], physics=True))
        if "r2" in STG:                # move the L grip from the gather station down over the strap root (pwrap at SW 0.30) first
            st.append(SP.Stage("r2", [
                SP.Raw(Step("L_sopen", WOpen(L, lambda c: gwrap(c).q(-1.0), T=0.6, name="L_sopen"), lane="L_hand", after="L_gather")),
                SP.Raw(Step("L_sflat", WOpen(L, w2_unhook, T=0.5, name="L_sflat"), lane="L_hand", after="L_sopen")),
                SP.Raw(Step("w_settle", WaitReady(timeout=E("T_WSET", 0.3), timer=True), lane="flag5", after="L_sflat")),
                SP.Move("L_wout", L, goals=w2_out, hand_q=lambda c: S["unhook"], allow=("umbrella*",), T=E("T_WOUT", 1.4), after="w_settle", reach_tol=(30.0, 25.0)),
                SP.Move("L_ppre", L, goals=lambda c: [pwrap(c).wrist_pose(*w2_pc(c), back=E("PBACK", 0.10))], hand_q=lambda c: pwrap(c).q(-1.0), after="L_wout",
                        T=E("T_PPRE", 1.6), reach_tol=(30.0, 25.0)),
                SP.Move("L_pseat", L, goals=lambda c: [pwrap(c).wrist_pose(*w2_pc(c), back=0.0)], hand_q=lambda c: pwrap(c).q(-1.0), allow=("umbrella*",),
                        T=E("T_PSEAT", 1.3), after="L_ppre", reach_tol=(30.0, 25.0)),
                SP.Raw(Step("L_press", Gather(T=E("T_PCLOSE", 1.0), targets={"thumb": E("P_TH", 4.0), "index": E("P_F", 3.0), "middle": E("P_F", 3.0), "ring": E("P_F", 3.0), "little": 2.0},
                                              wrap=pwrap, name="press"), lane="L_hand", after="L_pseat", until=lambda c: bool(c.blackboard.get("p_open", False)), timeout_s=40.0)),
                SP.Raw(Step("p_wait", WaitReady(timeout=E("T_PRESS", 1.5), timer=True), lane="flag5", after="L_pseat")),
            ], physics=True))
        if "ratchet" in STG:           # R rolls the umbrella about its shaft inside the L gather grip (+ sense winds the strap by
            # gravity, probe rp75c: 0.06 -> 0.26 turn per ~68 deg), then loosens its fist (cage kept), turns back round the handle, re-closes; repeat
            NRK, ARK = int(E("NRK", 4)), E("ARK", 70.0)

            def rk_goals(sign):
                def f(ctx):
                    ih = CW.in_hand(ctx, R, U)
                    p, Ro = um(ctx)
                    return [SD.wrist_pose(ih, p, Ro @ Rz(a)) for a in np.linspace(0.0, sign * ARK, 4)[1:]]
                return f
            prev, rs = ("p_wait" if "r2" in STG else "L_orbit"), []
            if "r2" not in STG and E("LHOLD", 1.0):   # a live L regulator on the gather wrap (L_gather ends once gathered: then g_clamp had no effect)
                rs.append(SP.Raw(Step("L_hold2", Gather(T=E("T_LH", 0.3), wrap=gwrap, name="hold2"), lane="L_hand", after="L_gather",
                                      until=lambda c: bool(c.blackboard.get("p_open", False) or c.blackboard.get("h2_end", False)), timeout_s=90.0)))
            for i in range(NRK):
                rs += [SP.Move(f"R_rk{i}", R, goals=rk_goals(1.0), held=U, allow=("umbrella*",), T=E("T_RK", 2.0), after=prev,
                               step_kw=dict(claims=("R_arm",), hold_s=0.2)),
                       SP.Raw(Step(f"lo{i}", BFlag({"pw_loose": E("LOOSE", 0.35), "g_clamp": E("CLAMP", 1.0)}, 1), lane="flag5", after=f"R_rk{i}")),
                       SP.Raw(Step(f"lw{i}", WaitReady(timeout=E("T_LO", 0.4), timer=True), lane="flag5", after=f"lo{i}")),
                       SP.Move(f"R_bk{i}", R, goals=rk_goals(-1.0), allow=("umbrella*",), T=E("T_BK", 1.6), after=f"lw{i}",
                               step_kw=dict(claims=("R_arm",), hold_s=0.2)),
                       SP.Raw(Step(f"lc{i}", BFlag({"pw_loose": 0.0, "g_clamp": E("FWD", 1.0)}, 0), lane="flag5", after=f"R_bk{i}")),
                       SP.Raw(Step(f"lcw{i}", WaitReady(timeout=E("T_LC", 0.6), timer=True), lane="flag5", after=f"lc{i}"))]
                prev = f"lcw{i}"
            st.append(SP.Stage("ratchet", rs, physics=True))
        if "fin" in STG:               # after the wind, L moves from the gather grip onto the wound strap (pwrap at SW over the tip) and presses
            st.append(SP.Stage("fin", [
                SP.Raw(Step("h2e", BFlag({"h2_end": True, "g_clamp": 1.0}, 1), lane="flag5", after=prev)),
                SP.Raw(Step("L_sopen", WOpen(L, lambda c: gwrap(c).q(-1.0), T=0.6, name="L_sopen"), lane="L_hand", after="h2e")),
                SP.Raw(Step("L_sflat", WOpen(L, w2_unhook, T=0.5, name="L_sflat"), lane="L_hand", after="L_sopen")),
                SP.Raw(Step("w_settle", WaitReady(timeout=E("T_WSET", 0.3), timer=True), lane="flag5", after="L_sflat")),
                SP.Move("L_wout", L, goals=w2_out, hand_q=lambda c: S["unhook"], allow=("umbrella*",), T=E("T_WOUT", 1.4), after="w_settle", reach_tol=(30.0, 25.0)),
                SP.Move("L_ppre", L, goals=lambda c: [pwrap(c).wrist_pose(*w2_pc(c), back=E("PBACK", 0.10))], hand_q=lambda c: pwrap(c).q(-1.0), after="L_wout",
                        T=E("T_PPRE", 1.6), reach_tol=(30.0, 25.0)),
                SP.Move("L_pseat", L, goals=lambda c: [pwrap(c).wrist_pose(*w2_pc(c), back=0.0)], hand_q=lambda c: pwrap(c).q(-1.0), allow=("umbrella*",),
                        T=E("T_PSEAT", 1.3), after="L_ppre", reach_tol=(30.0, 25.0)),
                SP.Raw(Step("L_press", Gather(T=E("T_PCLOSE", 1.0), targets={"thumb": E("P_TH", 18.0), "index": E("P_F", 5.0), "middle": E("P_F", 5.0), "ring": E("P_F", 5.0), "little": 3.0},
                                              wrap=pwrap, name="press"), lane="L_hand", after="L_pseat", until=lambda c: bool(c.blackboard.get("p_open", False)), timeout_s=20.0)),
                SP.Raw(Step("p_wait", WaitReady(timeout=E("T_PRESS", 3.0), timer=True), lane="flag5", after="L_pseat")),
                *([SP.Move("L_porbit", L, goals=w2_orbit, allow=("umbrella*",), T=E("T_PORB", 1.5), after="p_wait", reach_tol=(40.0, 30.0), step_kw=dict(claims=("L_arm",), hold_s=0.3))]
                  if E("P_ORB", 0.0) != 0.0 else []),
                *([SP.Move("R_crk", R, goals=crk_goals, held=U, allow=("umbrella*",), T=E("T_PORB", 1.5), after="p_wait", step_kw=dict(claims=("R_arm",), hold_s=0.3))]
                  if E("CRK", 0.0) != 0.0 else []),
                *([SP.Raw(Step("tp_wait", WaitReady(timeout=E("T_TPW", 1.2), timer=True), lane="flag7", after="L_porbit")),
                   SP.Move("L_tpush", L, goals=tpush_goals, allow=("umbrella*",), T=E("T_TP", 0.6), after="tp_wait", reach_tol=(40.0, 30.0),
                           step_kw=dict(claims=("L_arm",), hold_s=0.3))] if (E("THP", 0.0) != 0.0 or E("THS", 0.0) != 0.0) else []),
                *([SP.Raw(Step("th_on", BFlag({"th_lift": True, "g_clamp": E("THG", 1.0)}, 1), lane="flag8", after="L_porbit")),
                   SP.Raw(Step("th_w", WaitReady(timeout=E("T_THL", 0.4), timer=True), lane="flag8", after="th_on")),
                   SP.Move("L_tslide", L, goals=tpush_goals, allow=("umbrella*",), T=E("T_TP", 0.6), after="th_w", reach_tol=(40.0, 30.0),
                           step_kw=dict(claims=("L_arm",), hold_s=0.3)),
                   SP.Raw(Step("th_off", BFlag({"th_lift": False, "g_clamp": 1.0}, 1), lane="flag8", after="L_tslide"))] if E("THL", 0.0) else []),
                *([SP.Raw(Step("p_wait2", WaitReady(timeout=E("T_PW2", 0.6), timer=True), lane="flag6", after="R_crk"))] if E("CRK", 0.0) != 0.0 else []),
                SP.Raw(Step("p_open", WFlag("p_open"), lane="flag5", after="p_wait2" if E("CRK", 0.0) != 0.0 else ("L_porbit" if E("P_ORB", 0.0) != 0.0 else "p_wait"))),
            ], physics=True))
        if "lay" in STG:               # DEV (not baked): L lets go, R lays the gathered umbrella on the table (strap trailing toward the body), R lets go
            from hoigenbench.skills.reach import commanded, write

            class OpenTo(Skill):
                def __init__(self, side, qfn, T=0.6, name="open_to"):
                    self.name, self.claims, self.side, self.qfn, self.T = name, (f"{side}_hand",), side, qfn, float(T)

                def start(self, ctx):
                    self.q1 = dict(self.qfn(ctx))
                    self.q0, self.t0 = commanded(ctx, list(self.q1)), ctx.t
                    self.t_expected_end = ctx.t + self.T

                def step(self, ctx):
                    u = min(1.0, (ctx.t - self.t0) / self.T)
                    u = u * u * (3 - 2 * u)
                    write(ctx, {n: self.q0[n] * (1 - u) + self.q1[n] * u for n in self.q1})
                    return Status.DONE if u >= 1.0 else Status.RUNNING

            class Flag(Skill):
                def __init__(self, key):
                    self.name, self.claims, self.key = "flag_" + key, (), key

                def start(self, ctx):
                    self.t_expected_end = ctx.t + 0.1

                def step(self, ctx):
                    ctx.blackboard[self.key] = True
                    return Status.DONE

            LAY_P = np.array([E("LX", 0.30), E("LY", 0.12), E("LZ", 0.79)])
            LAY_U = np.array([-1.0, 0.0, E("LUZ", 0.04)])

            def lay_goals(ctx):
                ih = CW.in_hand(ctx, R, U)
                p, Ro = um(ctx)
                u = LAY_U / np.linalg.norm(LAY_U)
                Rt = rot_to(Ro[:, 2], u) @ Ro
                Rm = rot_to(Ro[:, 2], Ro[:, 2] + 0.6 * (u - Ro[:, 2])) @ Ro
                return [SD.wrist_pose(ih, LAY_P + np.array([0.0, -0.10, 0.10]), Rm), SD.wrist_pose(ih, LAY_P + np.array([0.0, -0.06, 0.03]), Rt),
                        SD.wrist_pose(ih, LAY_P, Rt)]

            def r_up(ctx):
                k = ctx.kin
                k.sync(ctx.obs["mj_qpos"]); k._fk()
                W = k.wrist(R)
                return [Pose(np.asarray(W.p, float) + np.array([0.03, -0.05, 0.10]), np.asarray(W.R, float))]

            def laid(ctx):
                p, Ro = um(ctx)
                return (abs(Ro[2, 2]) <= math.sin(math.radians(20.0)) and p[2] <= 0.74 + 0.05, f"foot z {p[2]:.3f} axis z {Ro[2, 2]:.2f}")
            st.append(SP.Stage("lay", [
                SP.Raw(Step("L_gopen", OpenTo(L, lambda c: gwrap(c).q(-1.0), T=0.6, name="L_gopen"), lane="L_hand", after="L_gather")),
                SP.Move("L_gclear", L, goals=lambda c: [gwrap(c).wrist_pose(gc(c)[0], gc(c)[1] @ Rz(E("ORB", 100.0)), back=0.10)], hand_q=lambda c: gwrap(c).q(-1.0),
                        allow=("umbrella*",), T=1.2, after="L_gopen", reach_tol=(30.0, 25.0)),
                SP.Home("L_home2", L, T=2.0, after="L_gclear"),
                SP.Move("R_lay", R, goals=lay_goals, held=U, allow=("umbrella*", "table*"), T=E("T_LAY", 3.0), after="L_gclear",
                        step_kw=dict(claims=("R_arm",), hold_s=0.4)),
                SP.Raw(Step("R_relflag", Flag("pw_release"), lane="flag3", after="R_lay")),
                SP.Raw(Step("R_open", OpenTo(R, lambda c: S["g"].q_open, T=0.8, name="R_open"), lane="R_hand", after="R_relflag")),
                SP.Move("R_up", R, goals=r_up, hand_q=lambda c: S["g"].q_open, allow=("umbrella*", "table*"), T=1.2, after="R_open", reach_tol=(30.0, 25.0)),
                SP.Home("R_home", R, T=2.2, after="R_up"),
            ], exit=laid, exit_on="R_up", physics=True))
        if "reach" in STG:             # dev: plan-time reach table
            st.append(reach_stage())
        if "wind" in STG:              # bench: in-air strap winding, phase 1
            st.append(wind_stage())
        if "strap" in STG:
            st.append(strap_stage())
        if "w2" in STG:
            st.append(w2_stage())
        if "og" in STG:                # dev gate
            st.append(og_stage())
        if "lay2" in STG:              # L lets go; R lays the gathered umbrella on the table, tip away, strap trailing left; R lets go; a flat R palm rolls it over the strap
            from _lib import wipe as WP
            from hoigenbench.skills.reach import commanded, write, ArmDriver
            from hoigenbench.skills import motion as MM

            class OpenTo(Skill):
                def __init__(self, side, qfn, T=0.6, name="open_to"):
                    self.name, self.claims, self.side, self.qfn, self.T = name, (f"{side}_hand",), side, qfn, float(T)

                def start(self, ctx):
                    self.q1 = dict(self.qfn(ctx))
                    self.q0, self.t0 = commanded(ctx, list(self.q1)), ctx.t
                    self.t_expected_end = ctx.t + self.T

                def step(self, ctx):
                    u = min(1.0, (ctx.t - self.t0) / self.T)
                    u = u * u * (3 - 2 * u)
                    write(ctx, {n: self.q0[n] * (1 - u) + self.q1[n] * u for n in self.q1})
                    return Status.DONE if u >= 1.0 else Status.RUNNING

            class Flag(Skill):
                def __init__(self, key):
                    self.name, self.claims, self.key = "flag_" + key, (), key

                def start(self, ctx):
                    self.t_expected_end = ctx.t + 0.1

                def step(self, ctx):
                    ctx.blackboard[self.key] = True
                    return Status.DONE

            LAY_P = np.array([E("LX", 0.30), E("LY", 0.12), E("LZ", 0.79)]) 
            LAY_U = np.array([E("LUX", -1.0), E("LUY", 0.0), E("LUZ", 0.04)])
            ST_R, R_B = E("ST_R", 0.30), E("R_B", 0.05)
            FLATQ = dict(WP.FLAT_R)

            def lay_goals(ctx):
                ih = CW.in_hand(ctx, R, U)
                p, Ro = um(ctx)
                u = LAY_U / np.linalg.norm(LAY_U)
                Rt = rot_to(Ro[:, 2], u) @ Ro
                Rm = rot_to(Ro[:, 2], Ro[:, 2] + 0.6 * (u - Ro[:, 2])) @ Ro
                return [SD.wrist_pose(ih, LAY_P + np.array([0.0, -0.10, 0.10]), Rm), SD.wrist_pose(ih, LAY_P + np.array([0.0, -0.06, 0.03]), Rt), 
                        SD.wrist_pose(ih, LAY_P, Rt)]

            def ustate(ctx):
                p, Ro = um(ctx)
                a = Ro[:, 2].copy(); a[2] = 0.0; a /= np.linalg.norm(a)
                d = np.cross(-a, [0.0, 0.0, 1.0])                 # the - sense (rig E): the top of the bundle moves along d
                top = p + ST_R * Ro[:, 2] + np.array([0.0, 0.0, R_B])
                V = (np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3) - p) @ Ro
                rho = np.hypot(V[:, 0], V[:, 1]); ok = (rho >= 0.005) & (rho <= 0.06)
                dth = (np.diff(np.arctan2(V[:, 1], V[:, 0])) + np.pi) % (2 * np.pi) - np.pi
                dth[~(ok[:-1] & ok[1:])] = 0.0
                return dict(p=p, a=a, d=d, top=top, turns=abs(float(dth.sum())) / (2 * np.pi), phi=math.degrees(math.atan2(Ro[2, 1], Ro[2, 0])))

            def fr_(ctx):
                if "fr" not in S:
                    S["fr"] = WP.hand_frame(ctx, R, FLATQ)
                return S["fr"]

            def ppre(ctx):
                k = ctx.kin
                k.sync(ctx.obs["mj_qpos"]); k._fk()
                W = k.wrist(R)
                u = ustate(ctx)
                if S.setdefault("ppre_n", 0) == 0:
                    S["ppre_n"] = 1
                    return [Pose(np.asarray(W.p, float) + np.array([0.03, -0.05, 0.10]), np.asarray(W.R, float))]
                return [WP.flat_wrist_pose(fr_(ctx), u["top"] - 0.06 * (-u["d"]), -u["d"], lift=E("PR_LIFT", 0.03))]

            class PalmRoll(Skill):
                """Rolling-pin strokes with a flat palm on the lying bundle (fingers pointing away, across the shaft): press (force servo along -z), stroke 2 * d (the bundle
                rolls d under the hand, from the fingers to the heel on an away stroke), lift, return. First AWAY from the strap side (this lays the trailing strap out
                straight), then BACK over the strap (winds it) until `turns` or back at the start."""

                def __init__(self, n=10, d=0.09, F_goal=6.0, T=0.9, lift=0.03, turns=0.95, away=0.24):
                    self.name, self.claims = "palm_roll", (f"{R}_arm", f"{R}_hand")
                    self.n, self.d, self.F_goal, self.T, self.lift, self.turns, self.away = int(n), float(d), float(F_goal), float(T), float(lift), float(turns), float(away)

                def start(self, ctx):
                    drv = ArmDriver.of(ctx, R)
                    drv.claim(self)
                    drv.to_wrist(ctx, rebase=True)
                    drv.seek_dir, drv.seek, drv.homing = np.array([0.0, 0.0, -1.0]), 0.0, False
                    drv.keep_out = WP.surface_keep_outs(ctx, R, U, "table")
                    u = ustate(ctx)
                    self.k, self.phase, self.tp, self.acc, self.pl, self.sg = 0, "touch", ctx.t, 0.0, None, 1.0
                    self.q0, self.f0 = u["top"].copy(), -u["d"]
                    self.t_expected_end = ctx.t + 1e6

                def step(self, ctx):
                    drv = ArmDriver.of(ctx, R)
                    if drv.superseded(self):
                        return Status.DONE
                    write(ctx, FLATQ)
                    F = WP.hand_force(ctx, R, "umbrella*")
                    u = ustate(ctx)
                    if self.pl is not None:
                        self.acc += (u["phi"] - self.pl + 180.0) % 360.0 - 180.0
                    self.pl = u["phi"]
                    s = float((u["top"] - self.q0) @ self.f0)
                    dt, t = ctx.dt, ctx.t - self.tp
                    row = f"roll {self.acc:.0f} deg travel {s * 1e3:.0f} mm turns {u['turns']:.2f} r95 {canopy_r95(ctx)[0] * 1e3:.0f} foot {u['p'].round(3)} a {u['a'].round(2)} Fstrap {WP.hand_force(ctx, R, 'umbrella_strap'):.1f}"
                    if self.phase == "touch":
                        drv.seek += (0.06 if F < 0.3 else 0.01) * dt if F < 0.6 * self.F_goal else 0.0
                        if F >= 0.6 * self.F_goal or drv.seek > 0.06:
                            print(f"PR stroke {self.k} sg {self.sg:+.0f} touch F {F:.1f} seek {drv.seek * 1e3:.0f} mm | {row}", flush=True)
                            drv.track.add_delta(ctx.t, self.T, dp=self.sg * 2.0 * self.d * (-u["d"]), label="roll")
                            self.phase, self.tp = "roll", ctx.t
                    elif self.phase == "roll":
                        drv.seek = float(np.clip(drv.seek + float(np.clip(0.008 * (self.F_goal - F), -0.02, 0.02)) * dt, -self.lift, 0.07))
                        if t >= self.T + 0.1:
                            self.phase, self.tp, self.s0, self.k = "lift", ctx.t, drv.seek, self.k + 1
                    elif self.phase == "lift":
                        w = MM.minjerk(min(1.0, t / 0.35))
                        drv.seek = self.s0 * (1.0 - w) - self.lift * w
                        if w >= 1.0:
                            print(f"PR stroke {self.k} done | {row}", flush=True)
                            if self.sg > 0 and s >= self.away:
                                self.sg = -1.0
                            if self.k >= self.n or (self.sg < 0 and (u["turns"] >= self.turns or s <= E("PR_SMIN", -0.02))):
                                drv.update(ctx)
                                return Status.DONE
                            ctx.kin.sync(ctx.obs["mj_qpos"])
                            W = ctx.kin.wrist(R)
                            palm = W.p + W.R @ S["fr"]["palm"]
                            dp = u["top"] - (0.06 if self.sg > 0 else -0.03) * (-u["d"]) - palm
                            dp[2] = 0.0
                            drv.track.add_delta(ctx.t, 0.55, dp=dp, label="ret")
                            self.phase, self.tp = "ret", ctx.t
                    elif self.phase == "ret":
                        if t >= 0.6:
                            self.phase, self.tp = "touch", ctx.t
                    drv.update(ctx)
                    return Status.RUNNING

            def r_side(ctx):
                k = ctx.kin
                k.sync(ctx.obs["mj_qpos"]); k._fk()
                W = k.wrist(R)
                return [Pose(np.asarray(W.p, float) + np.array([E("RSX", 0.05), E("RSY", -0.18), 0.02]), np.asarray(W.R, float))]

            def laid(ctx):
                p, Ro = um(ctx)
                return (abs(Ro[2, 2]) <= math.sin(math.radians(20.0)) and p[2] <= 0.74 + 0.05, f"foot z {p[2]:.3f} axis z {Ro[2, 2]:.2f}")
            st.append(SP.Stage("lay2", [
                *([SP.Raw(Step("L_popen", WOpen(L, lambda c: pwrap(c).q(-1.0), T=0.6, name="L_popen"), lane="L_hand", after="p_open")),
                   SP.Raw(Step("L_pflat", WOpen(L, w2_unhook, T=0.4, name="L_pflat"), lane="L_hand", after="L_popen")),
                   SP.Move("L_pout", L, goals=w2_out, hand_q=lambda c: S["unhook"], allow=("umbrella*",), T=E("T_WOUT", 1.4), after="L_pflat", reach_tol=(30.0, 25.0)),
                   SP.Home("L_home3", L, T=2.0, after="L_pout")] if ("fin" in STG or E("PK_FIN", 0)) else []),
                *([] if ("w2" in STG or "fin" in STG or E("PK_FIN", 0)) else [
                SP.Raw(Step("L_gopen", OpenTo(L, lambda c: gwrap(c).q(-1.0), T=0.6, name="L_gopen"), lane="L_hand", after="L_gather")),
                SP.Move("L_gclear", L, goals=lambda c: [gwrap(c).wrist_pose(gc(c)[0], gc(c)[1] @ Rz(E("ORB", 100.0)), back=0.10)], hand_q=lambda c: gwrap(c).q(-1.0),
                        allow=("umbrella*",), T=1.2, after="L_gopen", reach_tol=(30.0, 25.0)),
                SP.Home("L_home2", L, T=2.0, after="L_gclear")]),
                SP.Move("R_lay", R, goals=lay_goals, held=U, allow=("umbrella*", "table*"), T=E("T_LAY", 3.2), after="w_done" if "w2" in STG else ("L_pout" if ("fin" in STG or E("PK_FIN", 0)) else "L_gclear"),
                        step_kw=dict(claims=("R_arm",), hold_s=0.4)),
                SP.Raw(Step("R_relflag", Flag("pw_release"), lane="flag3", after="R_lay")),
                SP.Raw(Step("R_open", OpenTo(R, lambda c: S["g"].q_open, T=0.8, name="R_open"), lane="R_hand", after="R_relflag")),
                SP.Move("R_up", R, goals=ppre, hand_q=lambda c: S["g"].q_open, allow=("umbrella*", "table*"), T=1.2, after="R_open", reach_tol=(30.0, 25.0)),
                *([SP.Move("R_ppre", R, goals=ppre, hand_q=lambda c: FLATQ, allow=("umbrella*", "table*"), T=E("T_PPRE", 1.6), after="R_up", reach_tol=(30.0, 25.0)),
                   SP.Raw(Step("R_proll", PalmRoll(n=E("PR_N", 0), d=E("PR_D", 0.09), F_goal=E("PR_F", 6.0), T=E("PR_T", 0.9), turns=E("PR_TURNS", 0.95), away=E("PR_AWAY", 0.24)), lane="R", after="R_ppre"))]
                  if E("PR_N", 0) > 0 else []),          # DEV, off by default (the lying bundle is a flat fan, the palm shoves it instead of rolling it)
                # off_b: a home straight from above the handle dragged it off the table front (ring / middle 1-13 N): retreat toward the body first
                SP.Move("R_side", R, goals=r_side, hand_q=lambda c: S["g"].q_open, allow=("umbrella*", "table*"), T=1.0, after="R_proll" if E("PR_N", 0) > 0 else "R_up", reach_tol=(30.0, 25.0)),
                SP.Home("R_home", R, T=2.2, after="R_side"),
            ], exit=laid, exit_on="R_home", physics=True))
        return st


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))


# ---- plain pad pinch of the strap tip on the LIVE link frame (after the swing decays), FlapHold force loop, contact log
class PKLog(Skill):
    def __init__(self, tag):
        self.name, self.claims, self.tag = "pklog_" + tag, (), tag

    def start(self, ctx):
        self.t_expected_end = ctx.t + 0.1

    def step(self, ctx):
        F = {}
        for c in ctx.obs["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                if b == "umbrella_strap" and a.startswith("Left"):
                    F[a] = round(F.get(a, 0.0) + float(c["force"]), 2)
        V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
        p, Ro = um(ctx)
        print(f"PKLOG {self.tag} t {ctx.t:.2f} L-on-strap {F} turns {w2_turns(ctx):.2f} axis {Ro[:, 2].round(2)} tip {V[-1].round(3)} hold {ctx.blackboard.get('ws_F')}",
              flush=True)
        return Status.DONE


def pk_seat_goals(ctx):
    g = wind_grasp(ctx)
    c, Rf = strap_frame(ctx, S["wk"])
    print("PK seat live centre hus", w2_hu(ctx, c), "vs planned", w2_hu(ctx, S["wf0"][0]) if "wf0" in S else None, flush=True)
    if E("PK_DOWN", 0.0):
        g0 = g.wrist(c, Rf, back=0.0)
        return [Pose(np.asarray(g0.p, float) + 0.5 * E("PK_DOWN", 0.0) * Rf[:, 1], np.asarray(g0.R, float)), Pose(np.asarray(g0.p, float) - E("PK_DEEP", 0.0) * Rf[:, 1], np.asarray(g0.R, float))]
    return [g.wrist(c, Rf, back=E("PK_B1", 0.015)), g.wrist(c, Rf, back=E("PK_B0", 0.0))]


class WKeep(WOpen):
    """WOpen that keeps writing its final hand targets (never ends by itself: `until`); a finished WOpen leaves the hand to reopen."""

    def step(self, ctx):
        WOpen.step(self, ctx)
        return Status.RUNNING


def pk_tug(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(L)
    V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
    d = V[-1] - V[-3]
    d /= np.linalg.norm(d)
    return [Pose(np.asarray(W.p, float) + E("PK_TUG", 0.02) * d, np.asarray(W.R, float))]


def r_roll_goals(ctx):
    """The R wrist rotated about the umbrella shaft line (foot p, axis a) by RROLL deg in RRN knots (the bundle rolls in the fist)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(R)
    p, a, u, h = shaft_frame(ctx)
    n = int(E("RRN", 4))
    out = []
    for i in range(1, n + 1):
        Q = rot_about(a, E("RROLL", 60.0) * i / n)
        out.append(Pose(p + Q @ (np.asarray(W.p, float) - p), Q @ np.asarray(W.R, float)))
    print("RROLL", E("RROLL", 60.0), "turns", round(w2_turns(ctx), 2), flush=True)
    return out


def l_feed_goals(ctx):
    """The L wrist moved toward the shaft along the strap's free run (tip -> tangent) by LFEED m (the strap winds on as the bundle rolls)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(L)
    p, a, u, h = shaft_frame(ctx)
    d = p - np.asarray(W.p, float)
    d -= float(d @ a) * a
    d /= np.linalg.norm(d)
    n = int(E("RRN", 4))
    return [Pose(np.asarray(W.p, float) + E("LFEED", 0.03) * i / n * d + E("LFEEDU", 0.0) * i / n * u, np.asarray(W.R, float)) for i in range(1, n + 1)]


def press_pt(ctx):
    V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
    return V[-1] + E("PRB", 0.2) * (V[-2] - V[-1])


def press_n(ctx):
    p, a, u, h = shaft_frame(ctx)
    r = press_pt(ctx) - p
    r -= float(r @ a) * a
    return r / np.linalg.norm(r)


def press_pre_goals(ctx):
    from hoigenbench.skills import button as BT
    p, a, u, h = shaft_frame(ctx)
    X, n = press_pt(ctx), press_n(ctx)
    V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
    dd = [float(np.linalg.norm(V[-1] - V[k])) for k in range(7)]
    print("PRESS pre tip hu", w2_hu(ctx, V[-1]), "zone d mm", [round(x * 1e3) for x in dd], "snap", ctx.obs["extra"].get("umbrella_snap"), flush=True)
    if E("PSCAN", 1):
        ko, best = FH.keep_outs(ctx, L), None
        grid = [(y, t, r) for y in (-60.0, -30.0, 0.0, 30.0, 60.0) for t in (-30.0, 0.0, 30.0) for r in (-90.0, 0.0, 90.0, 180.0)]
        cands = BT.press_poses(ctx, L, X, n, up=a, gap=E("PGAP", 0.03), yaw_tilt_roll=grid, q=BT.point_q(L))
        for ytr, g in zip(grid, cands):
            (qq, s_), = FH.chain(ctx, L, [g], [BT.point_q(L)], ko, iters=80)
            c = s_.pos_err_m * 1e3 + 0.5 * max(0.0, abs(math.degrees(qq.get("L_wrist_dev", 0.0))) - 15.0) + 0.3 * max(0.0, abs(math.degrees(qq.get("L_wrist_flex", 0.0))) - 45.0)
            if best is None or c < best[0]:
                best = (c, ytr, g, s_.pos_err_m * 1e3)
        print("PSCAN best ytr", best[1], "ik mm", round(best[3], 1), "cost", round(best[0], 1), flush=True)
        return [best[2]]
    return [BT.press_poses(ctx, L, X, n, up=a, gap=E("PGAP", 0.03), yaw_tilt_roll=((0.0, E("PTILT", 0.0), E("PROLL", 0.0)),), q=BT.point_q(L))[0]]


class LazyPress(Skill):
    """press_turn.JointPress built at start from the live strap tip (point + radial normal); L index presses the snap."""
    name = "lazy_press"

    def __init__(self):
        self.claims = ("L_arm", "L_hand")

    def start(self, ctx):
        from _lib import press_turn as PT
        n = press_n(ctx)
        self.jp = PT.JointPress(L, press_pt, n, ("umbrella_strap",), lambda c: float(c.obs["extra"].get("umbrella_snap", 0)) > 0.5,
                                F_set=E("PF_SET", 12.0), F_max=E("PF_MAX", 16.0), seek_max=E("PSEEK", 0.06), hold_s=0.3, timeout_s=E("T_PRESS2", 6.0))
        self.jp.start(ctx)
        self.t_expected_end = getattr(self.jp, "t_expected_end", ctx.t + 6.0)

    def step(self, ctx):
        st = self.jp.step(ctx)
        ex = ctx.obs["extra"]
        if int(ctx.t * 50) % 25 == 0:
            print(f"PRESS t {ctx.t:.2f} F {WP_hand(ctx):.1f} snap {ex.get('umbrella_snap')} press {float(ex.get('umbrella_snap_press', 0)):.1f} st {st}", flush=True)
        return st


def WP_hand(ctx):
    from _lib import wipe as WP_
    return WP_.hand_force(ctx, L, "umbrella_strap")


def sq_centre(ctx):
    p, Ro = um(ctx)
    s_ = float((press_pt(ctx) - p) @ Ro[:, 2]) + E("SQDS", 0.0)
    return p + s_ * Ro[:, 2], Ro


def sqwrap(ctx):
    """L power wrap round the wound bundle at the strap station (palm-az scan, min IK error), to squeeze the snap shut."""
    if "sqw" not in S:
        pc, Ro = sq_centre(ctx)
        ko, best = FH.keep_outs(ctx, L), None
        azs = [E("SQAZ", -1.0)] if E("SQAZ", -1.0) >= 0 else np.arange(0.0, 360.0, 45.0)
        for az in azs:
            for ts in (-1.0, 1.0):
                try:
                    w = CW.CylWrap(ctx, L, radius=E("SQR", 0.058), height=0.10, palm_az=float(az), thumb_side=ts)
                except Exception as ex:  # noqa: BLE001
                    continue
                (qq, s_), = FH.chain(ctx, L, [w.wrist_pose(pc, Ro)], [w.q(-1.0)], ko, iters=120)
                dev, fl = abs(math.degrees(qq.get("L_wrist_dev", 0.0))), abs(math.degrees(qq.get("L_wrist_flex", 0.0)))
                c = s_.pos_err_m * 1e3 + 0.5 * max(0.0, dev - 15.0) + 0.3 * max(0.0, fl - 40.0)
                print("SQCAND az", az, "ts", ts, "ik mm", round(s_.pos_err_m * 1e3, 1), "dev", round(dev), "flex", round(fl), "pron", round(math.degrees(qq.get("L_forearm_pron", 0.0))), "cost", round(c, 1), flush=True)
                if best is None or c < best[1]:
                    best = (w, c, az, ts)
        S["sqw"] = best[0]
        print("SQWRAP az", best[2], "ts", best[3], "cost", round(best[1], 1), "centre", pc.round(3), flush=True)
    return S["sqw"]


def sq_q(ctx, a):
    q = dict(sqwrap(ctx).q(min(a, 1.0)))
    if a > 1.0:
        for k in q:
            if any(f in k for f in ("index", "middle", "ring", "little", "thumb")) and not any(x in k for x in ("abd", "spread", "rot", "cmc")):
                q[k] += (a - 1.0)
    return q


class SqLog(Skill):
    name = "sq_log"

    def __init__(self, T=3.0):
        self.T, self.claims = T, ()

    def start(self, ctx):
        self.t0, self.t_expected_end = ctx.t, ctx.t + self.T

    def step(self, ctx):
        ex = ctx.obs["extra"]
        if int(ctx.t * 50) % 10 == 0:
            V = np.asarray(ex["strap_verts"], float).reshape(-1, 3)
            print(f"SQ t {ctx.t:.2f} snap {ex.get('umbrella_snap')} press {float(ex.get('umbrella_snap_press', 0)):.1f} Fstrap {WP_hand(ctx):.1f} tip-zone mm {[round(float(np.linalg.norm(V[-1] - V[k])) * 1e3) for k in range(7)]} r95 {canopy_r95(ctx)[0] * 1e3:.0f}", flush=True)
        if float(ex.get("umbrella_snap", 0)) > 0.5:
            ctx.blackboard["sq_done"] = True
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING




def _xs(ctx, X):
    """(az deg, r m, s m) of world point X in the shaft cross-section (h, u) about the shaft line."""
    p, a, u, h = shaft_frame(ctx)
    d = np.asarray(X, float) - p
    return math.degrees(math.atan2(float(d @ u), float(d @ h))), float(np.linalg.norm(d - float(d @ a) * a)), float(d @ a)


def tpwrap(ctx):
    """L wrap round the wound bundle whose closed THUMB pad lands on the strap tip link (press_pt): the CylWrap is rotated about the
    shaft and shifted so the thumb pad sits over press_pt, the fingers wrap the far side, so the hand's own grip reacts the thumb press."""
    if "tpw" not in S:
        p, a, u, h = shaft_frame(ctx)
        Ro = um(ctx)[1]
        X = press_pt(ctx)
        azX, rX, sX = _xs(ctx, X)
        ko, best = FH.keep_outs(ctx, L), None
        tss = [E("TPTS", 0.0)] if E("TPTS", 0.0) else (-1.0, 1.0)
        for ts in tss:
            for rad in [float(x) for x in os.environ.get("TPR", "0.04,0.045,0.05").split(",")]:
                try:
                    w = CW.CylWrap(ctx, L, radius=rad, height=0.10, palm_az=0.0, thumb_side=ts)
                except Exception as ex:  # noqa: BLE001
                    print("TPCAND fail", ts, rad, ex, flush=True)
                    continue
                P1 = w._pts(w.q(1.0))
                tp = P1[w.part[os.environ.get("TPD", "Thumb3_pad")]].mean(axis=0)
                thp = P1[w.part["Thumb3_pad"]].mean(axis=0)
                c0 = p + sX * a
                W0 = w.wrist_pose(c0, Ro)
                T0 = np.asarray(W0.p, float) + np.asarray(W0.R, float) @ tp
                azT, rT, sT = _xs(ctx, T0)
                Q = rot_about(a, -(azX - azT))          # +deg about a moves u toward h (az decreases)
                eX = (X - p) - float((X - p) @ a) * a
                eX /= np.linalg.norm(eX)
                pc = p + (sX - (sT - sX)) * a + (rX + E("TPIN", 0.0) - rT) * eX
                R2 = Q @ Ro
                (qq, s_), = FH.chain(ctx, L, [w.wrist_pose(pc, R2)], [w.q(-1.0)], ko, iters=120)
                dev, fl = abs(math.degrees(qq.get("L_wrist_dev", 0.0))), abs(math.degrees(qq.get("L_wrist_flex", 0.0)))
                c = s_.pos_err_m * 1e3 + 0.5 * max(0.0, dev - 15.0) + 0.3 * max(0.0, fl - 40.0)
                print("TPCAND ts", ts, "rad", rad, "thumb az/r/s", round(azT), round(rT * 1e3), round((sT - sX) * 1e3), "X az/r", round(azX), round(rX * 1e3), "thumb-X mm", round(float(np.linalg.norm(np.asarray(W0.R, float) @ (thp - tp))) * 1e3),
                      "ik mm", round(s_.pos_err_m * 1e3, 1), "dev", round(dev), "flex", round(fl), "pron", round(math.degrees(qq.get("L_forearm_pron", 0.0))),
                      "elb", round(math.degrees(qq.get("L_elbow_flex", qq.get("L_elbow", 0.0)))), "cost", round(c, 1), flush=True)
                if best is None or c < best[1]:
                    best = (w, c, pc, R2, ts, rad)
        S["tpw"], S["tpw_pc"], S["tpw_R"] = best[0], best[2], best[3]
        print("TPWRAP ts", best[4], "rad", best[5], "cost", round(best[1], 1), flush=True)
    return S["tpw"]


def tp_pose(ctx, back):
    w = tpwrap(ctx)
    return w.wrist_pose(S["tpw_pc"], S["tpw_R"], back=back)


def tp_via(ctx):
    """Lift the L wrist straight up (shaft-frame u) by TPUP m before the wrap approach (do not sweep the wound strap)."""
    if E("TPUP", 0.05) <= 0:
        return []
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(L)
    u = shaft_frame(ctx)[2]
    return [Pose(np.asarray(W.p, float) + E("TPUP", 0.05) * u, np.asarray(W.R, float))]


def tp_q(ctx, a):
    q = dict(tpwrap(ctx).q(min(a, 1.0)))
    if a > 1.0:
        for k in q:
            if any(f in k for f in ("index", "middle", "ring", "little", "thumb")) and not any(x in k for x in ("abd", "spread", "rot", "cmc")):
                q[k] += (a - 1.0) * (E("TPTHK", 1.0) if "thumb" in k else 1.0)
    return q


def tp_rot_goals(ctx):
    """The L wrist (wrapped, thumb on the tip) rotated about the shaft line so the tip slides onto the root (female f0 ~ V[0]):
    angle = TPRK x (az(root) - az(tip)) + TPROT deg, TPN knots."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(L)
    p, a, u, h = shaft_frame(ctx)
    V = np.asarray(ctx.obs["extra"]["strap_verts"], float).reshape(-1, 3)
    dz = _xs(ctx, V[0])[0] - _xs(ctx, V[-1])[0]
    dz = (dz + 180.0) % 360.0 - 180.0
    ang = float(np.clip(-(E("TPRK", 1.0) * dz + E("TPROT", 0.0)), -E("TPRMAX", 25.0), E("TPRMAX", 25.0)))
    n = int(E("TPN", 3))
    print("TPROT root-tip daz", round(dz, 1), "rot", round(ang, 1), flush=True)
    out = []
    for i in range(1, n + 1):
        Q = rot_about(a, ang * i / n)
        out.append(Pose(p + Q @ (np.asarray(W.p, float) - p), Q @ np.asarray(W.R, float)))
    return out


def pk_steps():
    from _lib import flappinch as FP
    ST = "umbrella_strap"
    oq = lambda c: wind_grasp(c).q_open(E("W_OPENP", 0.02), E("W_OPENP", 0.02))  # noqa: E731
    return [
        SP.Raw(Step("pk_wait", W2Still(v=E("PK_V0", 0.015), hold=0.3, timeout=E("T_PKW0", 4.0), name="pk_wait"), lane="flag5", after="og_still")),
        SP.Move("L_wpre", L, goals=w2_pre_goals, hand_q=oq, T=E("T_WPRE", 2.0), after="pk_wait", reach_tol=(30.0, 25.0), step_kw=dict(claims=("L_arm", "L_hand"), hold_s=0.2)),
        SP.Raw(Step("pk_still", W2Still(v=E("W_V2", 0.015), hold=0.3, timeout=E("T_WSET2", 3.0), hand_q=oq, name="pk_still"), lane="L_hand", after="L_wpre")),
        SP.Move("L_pkseat", L, goals=pk_seat_goals, hand_q=oq, T=E("T_PKS", 0.7), after="pk_still", reach_tol=(20.0, 20.0), step_kw=dict(claims=("L_arm",), hold_s=0.1)),
        SP.Raw(Step("L_pkclose", WKeep(L, lambda c: wind_grasp(c).q(E("PK_DT", 0.002), E("PK_DF", 0.002)), T=E("T_PKC", 0.3), name="L_pkclose"), lane="L_hand", after="L_pkseat",
                    until=lambda c: bool(c.blackboard.get("pk_open", False)), timeout_s=60.0)),
        SP.Raw(Step("pk_w0", WaitReady(timeout=E("T_PKC", 0.3) + 0.3, timer=True), lane="flag5", after="L_pkseat")),
        SP.Raw(Step("pklog_a", PKLog("closed"), lane="flag5", after="pk_w0")),
        *([SP.Raw(Step("L_whold", FP.FlapHold(L, wind_grasp, wind_frame, "ws", entities=(ST,), support="thumb", F_goal=E("WF", 2.0), name="L_whold"), lane="Lh", after="L_pkclose"))] if E("PK_FH", 0) else []),
        SP.Raw(Step("pk_w1", WaitReady(timeout=E("T_PKW1", 0.6), timer=True), lane="flag5", after="pklog_a")),
        SP.Raw(Step("pklog_b", PKLog("held"), lane="flag5", after="pk_w1")),
        *([SP.Move("L_pklift", L, goals=pk_tug, T=0.8, after="pklog_b", reach_tol=(30.0, 25.0), step_kw=dict(claims=("L_arm",), hold_s=0.1)),
           SP.Raw(Step("pklog_c", PKLog("tugged"), lane="flag5", after="L_pklift"))] if not E("PK_CARRY", 0) else
          [SP.Move("L_pklift", L, goals=w2_carry_goals, allow=("umbrella*",), T=E("T_CARRY", 5.0), after="pklog_b", reach_tol=(40.0, 30.0),
                   step_kw=dict(claims=("L_arm",), hold_s=E("W_HOLD", 0.3))),
           SP.Raw(Step("pklog_c", PKLog("carried"), lane="flag5", after="L_pklift")),
           SP.Raw(Step("w2log_c", W2Log("carried"), lane="flag6", after="L_pklift"))]),
        *([SP.Raw(Step("rroll_go", WFlag("rroll_go"), lane="flag7", after="pklog_c")),
           SP.Move("R_roll", R, goals=r_roll_goals, held=U, allow=("umbrella*",), T=E("T_ROLL", 3.0), after="rroll_go", step_kw=dict(claims=("R_arm",), hold_s=0.3)),
           *([SP.Move("L_feed", L, goals=l_feed_goals, allow=("umbrella*",), T=E("T_ROLL", 3.0), after="rroll_go", reach_tol=(40.0, 30.0), step_kw=dict(claims=("L_arm",), hold_s=0.3))] if E("LFEED", 0.0) else []),
           SP.Raw(Step("R_ohold3", RHold(R), lane="R_keep3", after="R_roll", until=lambda c: bool(c.blackboard.get("w_done", False)), timeout_s=60.0)),
           SP.Raw(Step("w2log_r", W2Log("rolled"), lane="flag7", after="R_roll")),
           SP.Raw(Step("pklog_r", PKLog("rolled"), lane="flag8", after="R_roll"))] if E("PK_ROLL", 0) else []),
        *([SP.Raw(Step("pk_open", WFlag("pk_open"), lane="flag8", after="pklog_r" if E("PK_ROLL", 0) else "pklog_c"))] if (E("PK_PRESS", 0) or E("PK_SQ", 0) or E("PK_TP", 0) or E("PK_FIN", 0)) else []),
        *([SP.Move("L_sqpre", L, goals=lambda c: [sqwrap(c).wrist_pose(*sq_centre(c), back=E("SQB", 0.06)), sqwrap(c).wrist_pose(*sq_centre(c), back=0.0)],
                   hand_q=lambda c: sq_q(c, -1.0), allow=("umbrella*",), T=E("T_SQPRE", 2.0), after="pk_open", reach_tol=(40.0, 30.0), step_kw=dict(claims=("L_arm", "L_hand"), hold_s=0.2)),
           SP.Raw(Step("L_sqclose", WKeep(L, lambda c: sq_q(c, E("SQA", 1.4)), T=E("T_SQC", 1.0), name="L_sqclose"), lane="L_hand", after="L_sqpre",
                       until=lambda c: bool(c.blackboard.get("sq_open", False)), timeout_s=E("T_SQH", 4.0))),
           SP.Raw(Step("sq_log", SqLog(E("T_SQH", 4.0)), lane="flag8", after="L_sqpre")),
           SP.Raw(Step("w2log_p", W2Log("pressed"), lane="flag9", after="sq_log"))] if E("PK_SQ", 0) else []),
        *([SP.Move("L_ppre", L, goals=press_pre_goals, hand_q=lambda c: __import__("hoigenbench.skills.button", fromlist=["x"]).point_q(L), allow=("umbrella*",),
                   T=E("T_PPRE", 1.5), after="pk_open", reach_tol=(30.0, 25.0), step_kw=dict(claims=("L_arm", "L_hand"), hold_s=0.2)),
           SP.Raw(Step("L_press", LazyPress(), lane="L_press", after="L_ppre", timeout_s=E("T_PRESS2", 6.0) + 2.0)),
           SP.Raw(Step("w2log_p", W2Log("pressed"), lane="flag8", after="L_press"))] if E("PK_PRESS", 0) else []),
        *([SP.Move("L_tppre", L, goals=lambda c: tp_via(c) + [tp_pose(c, E("TPB", 0.06)), tp_pose(c, 0.0)], hand_q=lambda c: tp_q(c, -1.0), allow=("umbrella*",),
                   T=E("T_TPPRE", 2.0), after="pk_open", reach_tol=(40.0, 30.0), step_kw=dict(claims=("L_arm", "L_hand"), hold_s=0.2)),
           SP.Raw(Step("L_tpclose", WKeep(L, lambda c: tp_q(c, E("TPA", 1.3)), T=E("T_TPC", 1.0), name="L_tpclose"), lane="L_hand", after="L_tppre",
                       until=lambda c: bool(c.blackboard.get("tp_open", False)), timeout_s=E("T_TPH", 5.0))),
           SP.Raw(Step("tp_w", WaitReady(timeout=E("T_TPC", 1.0) + 0.3, timer=True), lane="flagtp1", after="L_tppre")),
           *([SP.Move("L_tprot", L, goals=tp_rot_goals, allow=("umbrella*",), T=E("T_TPROT", 1.5), after="tp_w", reach_tol=(40.0, 30.0),
                      step_kw=dict(claims=("L_arm",), hold_s=0.2))] if E("TPRK", 1.0) or E("TPROT", 0.0) else []),
           SP.Raw(Step("sq_log", SqLog(E("T_TPH", 5.0)), lane="flagtp2", after="L_tppre")),
           SP.Raw(Step("w2log_p", W2Log("pressed"), lane="flagtp3", after="sq_log"))] if E("PK_TP", 0) else []),
        *([SP.Move("L_ppre", L, goals=lambda c: [pwrap(c).wrist_pose(*w2_pc(c), back=E("PBACK", 0.10))], hand_q=lambda c: pwrap(c).q(-1.0), after="pk_open",
                   T=E("T_PPRE", 1.6), reach_tol=(30.0, 25.0), step_kw=dict(claims=("L_arm", "L_hand"), hold_s=0.2)),
           SP.Move("L_pseat", L, goals=lambda c: [pwrap(c).wrist_pose(*w2_pc(c), back=0.0)], hand_q=lambda c: pwrap(c).q(-1.0), allow=("umbrella*",),
                   T=E("T_PSEAT", 1.3), after="L_ppre", reach_tol=(30.0, 25.0), step_kw=dict(claims=("L_arm", "L_hand"), hold_s=0.2)),
           SP.Raw(Step("L_fpress", Gather(T=E("T_PCLOSE", 1.0), targets={"thumb": E("P_TH", 18.0), "index": E("P_F", 5.0), "middle": E("P_F", 5.0), "ring": E("P_F", 5.0), "little": 3.0},
                                          wrap=pwrap, name="press"), lane="L_hand", after="L_pseat", until=lambda c: bool(c.blackboard.get("p_open", False)), timeout_s=20.0)),
           SP.Raw(Step("fp_wait", WaitReady(timeout=E("T_PRESS", 3.0), timer=True), lane="flagf1", after="L_pseat")),
           *([SP.Move("L_porbit", L, goals=w2_orbit, allow=("umbrella*",), T=E("T_PORB", 1.5), after="fp_wait", reach_tol=(40.0, 30.0), step_kw=dict(claims=("L_arm",), hold_s=0.3),
                      step_opts=(dict(until=lambda c: tip_dist(c) <= E("ORB_STOP", 0.0)) if E("ORB_STOP", 0.0) else {}))]
             if E("P_ORB", 0.0) != 0.0 else [SP.Raw(Step("L_porbit", WaitReady(timeout=0.1, timer=True), lane="flagf4", after="fp_wait"))]),
           *([SP.Move("R_crk", R, goals=crk_goals, held=U, allow=("umbrella*",), T=E("T_PORB", 1.5), after="fp_wait", step_kw=dict(claims=("R_arm",), hold_s=0.3))]
             if E("CRK", 0.0) != 0.0 else []),
           *([SP.Raw(Step("th_on", BFlag({"th_lift": True, "g_clamp": E("THG", 1.0)}, 1), lane="flagf2", after="L_porbit")),
              SP.Raw(Step("th_w", WaitReady(timeout=E("T_THL", 0.4), timer=True), lane="flagf2", after="th_on")),
              SP.Move("L_tslide", L, goals=tpush_goals, allow=("umbrella*",), T=E("T_TP", 0.6), after="th_w", reach_tol=(40.0, 30.0), step_kw=dict(claims=("L_arm",), hold_s=0.3)),
              SP.Raw(Step("th_off", BFlag({"th_lift": False, "g_clamp": 1.0}, 1), lane="flagf2", after="L_tslide"))] if E("THL", 0.0) else []),
           *([SP.Raw(Step("fsl_rel", BFlag({"g_clamp": E("FSL_GC", 0.15)}, 1), lane="flagq1", after="L_porbit")),
              SP.Raw(Step("fsl_w", WaitReady(timeout=E("FSL_W", 0.3), timer=True), lane="flagq1", after="fsl_rel")),
              SP.Move("L_fsl", L, goals=fsl_goals, allow=("umbrella*",), T=E("T_FSL", 0.6), after="fsl_w", reach_tol=(40.0, 30.0), step_kw=dict(claims=("L_arm",), hold_s=0.2)),
              SP.Raw(Step("fsl_on", BFlag({"g_clamp": E("FSL_GC2", 1.0)}, 1), lane="flagq1", after="L_fsl"))] if E("FSL", 0.0) else []),
           *([SP.Raw(Step("L_fpr", __import__("_lib.tooltip", fromlist=["x"]).ToolTipServo(L, fpr_tip, fpr_tgt, "fpr", tol=0.002, gain=E("FPR_G", 4.0), v_max=E("FPR_V", 0.05),
                      lead_max=E("FPR_LEAD", 0.012), block_s=5.0, timeout_s=E("FPR_TO", 1.5), on_timeout="done", hold_until=fpr_hold, hold_max_s=E("FPR_HMAX", 1.5)),
                      lane="L_arm", after="L_porbit", timeout_s=6.0))] if E("FPR", 0.0) else []),
           *([SP.Move("L_tfix", L, goals=tfix_goals, allow=("umbrella*",), T=E("T_TFIX", 0.5), after="L_porbit", reach_tol=(40.0, 30.0),
                      step_kw=dict(claims=("L_arm",), hold_s=0.3))] if E("TFIX", 0.0) else []),
           SP.Raw(Step("p_wait2", WaitReady(timeout=E("T_PW2", 0.6), timer=True), lane="flagf6", after="fsl_on" if E("FSL", 0.0) else ("L_fpr" if E("FPR", 0.0) else ("L_tfix" if E("TFIX", 0.0) else "L_porbit")))),
           SP.Raw(Step("p_open", WFlag("p_open"), lane="flagf6", after="p_wait2")),
           SP.Raw(Step("fin_done", WFlag("w_done"), lane="flagf7", after="p_open")),
           SP.Raw(Step("sq_log", SqLog(E("T_FINLOG", 9.0)), lane="flagf3", after="L_pseat")),
           SP.Raw(Step("w2log_p", W2Log("pressed"), lane="flagf5", after="sq_log"))] if E("PK_FIN", 0) else []),
        SP.Raw(Step("pk_w2", WaitReady(timeout=0.4, timer=True), lane="flag5", after="w2log_p" if (E("PK_PRESS", 0) or E("PK_SQ", 0) or E("PK_TP", 0) or E("PK_FIN", 0)) else "pklog_c")),
        SP.Raw(Step("pklog_d", PKLog("end"), lane="flag5", after="pk_w2")),
    ]
