"""door_locks v3 chain stage (2026-11-27): right-hand THUMB-UP tip pinch on the hanging knob's collar.

Imported by plan.py (DL_CHAIN=4, the default); `steps(ctx, DLN, after)` gets the plan's helpers as a namespace DLN (knob_pose,
track, door, keep, tip_geo, Grip, SetFlag, R_TH, R_IX). Reads only info / obs / ctx.kin (no simulator state, no glue).
  1. pick: thumb-index tip pinch on the collar (pinch line u = f x a, fingers down, tilted TAU_P from the knob axis toward
     azimuth AZ_P; flip +1 = thumb on the body side), middle / ring / little curled out of the way (an earlier plan's M_CURL). The hand is
     held open (claimed) while an arm-only servo puts the tips' PREDICTED closed midpoint on the collar, then it closes.
  2. carry: a joint-space blend from the pick posture to the window posture (both IK, one arm branch: a Cartesian slerp path
     switched branches mid-way), each knot re-solved on the straight collar path pulled back from the door (the blend alone
     bulged 13 mm into the door). The chain trails out of the hand's open side (fingertips tilted toward the pin).
  3. insert + slide: arm-only CartPath servo on the MEASURED knob head (the pinch keeps the hand lane): in to D_IN, then to
     the closed end with the depth not servoed (the trailing thumb rides 3 mm over the track face; an integral push in depth
     pressed it on the window's lip end: 60-125 N, stance lost).
  4. release (the pinch opens), straight back 12 cm, then a joint path home through a mid knot in front of the body, away
     from the door (the library home swung the hand onto the door's knob ball / turn).
DL_J_* env knobs are dev-only; defaults are the tuned values."""
import math
import os

import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

from _lib import edgepinch as EP, finehand as FH, posescore as PS
from hoigenbench.skills import standing
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose

ENV, S, X, Y, Z = os.environ.get, "R", *np.eye(3)
FL = lambda k, v: float(ENV("DL_" + k, v))  # noqa: E731
TAU_P, AZ_P = FL("J_TAUP", "28"), FL("J_AZP", "122")      # deg: pick: tilt from the knob axis, azimuth of the tilt
TAU_W, TH_W = FL("J_TAUW", "28"), FL("J_THW", "50")       # deg: window: tilt, tilt direction from the chain direction (c.f > 0)
CZ = FL("J_CZ", "0.0105")                                 # m: pinch point on the knob axis from the head centre (collar 6-12 mm)
CURL = [math.radians(float(v)) for v in ENV("DL_J_CURL", "90,115").split(",")]   # middle / ring / little mcp, curl
CL = FL("J_CL", "0.006")                                  # m: tip aperture over the collar pinch distance on the approach
F_GOAL = FL("J_F", "2.0")                                 # N per side (C5: summed <= 10 N)
D_PRE, D_IN, D_SL = FL("J_DPRE", "0.022"), FL("J_DIN", "0.005"), FL("J_DSL", "0.005")   # m: head depth before / after in, slide
NK = int(FL("J_NK", "8"))
LIFT, BACK = FL("J_LIFT", "0.03"), FL("J_BACK", "0.04")   # m: mid-carry lift / pull-back off the straight collar path
T_CARRY = FL("J_TC", "2.0")
DL = None


def curled(q):
    """The plan's tip-pinch shape with the middle / ring / little fingers curled out of the way (an earlier plan's M_CURL)."""
    q = dict(q)
    for n in list(q):
        b = n.lower()
        if any(f in b for f in ("middle", "ring", "little")):
            if "mcp_flex" in b:
                q[n] = CURL[0]
            elif "curl" in b:
                q[n] = CURL[1]
    return q


def tb(ctx):
    return standing.trunk_box(ctx, {"flex": (-1, FL("J_FLEX", "5")), "rot": (-FL("J_ROT", "3"), FL("J_ROT", "3")), "lat": (-1.5, 1.5)})


def frames(ctx):
    pk, Rk = DL.knob_pose(ctx)
    o, s_ax, d_ax, t = DL.track(ctx)
    win = o + s_ax * float(np.mean(t["window_s"]))
    pin = np.asarray(DL.door(ctx)["chain"]["pin_world"], float)
    return pk, Rk, o, s_ax, d_ax, t, win, pin


def grasp_pick(ctx, g, pk, a, dist):
    ang = math.radians(AZ_P)
    f = np.array([math.cos(ang), math.sin(ang), 0.0])
    u = np.cross(f, a)
    dd = -math.cos(math.radians(TAU_P)) * a + math.sin(math.radians(TAU_P)) * f
    return g.wrist(pk + a * CZ, u, dd, dist), dd


def grasp_win(ctx, g, head, d_ax, win, pin, dist):
    cd = pin - (win + d_ax * 0.019); cd -= d_ax * float(cd @ d_ax); cd /= np.linalg.norm(cd)
    th_c = math.degrees(math.atan2(cd[2], cd[0]))
    ang = math.radians(th_c + TH_W)
    f = np.array([math.cos(ang), 0.0, math.sin(ang)])
    u = np.cross(f, d_ax)
    dd = -math.cos(math.radians(TAU_W)) * d_ax + math.sin(math.radians(TAU_W)) * f
    return g.wrist(head + d_ax * CZ, u, dd, dist)


def hand_free(q, ctx):
    return {k: v for k, v in q.items() if k not in ctx.hands[S].lo}


class PinchHoldW(EP.PinchHold):
    """PinchHold that holds the hand at w_open (claimed) until blackboard[go] is set, then closes as usual."""
    def __init__(self, *a, go=None, **kw):
        super().__init__(*a, **kw)
        self.go = go

    def step(self, ctx):
        if self.go and not ctx.blackboard.get(self.go):
            self._efforts(ctx)
            EP.write(ctx, self.grip.q(self.w_open))
            return Status.RUNNING
        return super().step(ctx)


class Mon(Skill):
    """Dev log: knob, tips vs collar, track s / d / z, per-link hand forces on knob / chain / door / track, every 0.1 s."""
    name = "mon"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0, self.tn = ctx.t, ctx.t

    def step(self, ctx):
        if ctx.t >= self.tn:
            self.tn += FL("J_MDT", "0.1")
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"]); k._fk()
            tips = k.fingertips(S)
            pk, Rk = DL.knob_pose(ctx)
            col = pk + Rk @ np.array([0.0, 0.0, CZ])
            hf = {}
            for ob in ("chain_knob", "door_chain", "door", "door_track"):
                try:
                    f = EP.hand_forces(ctx, S, ob)
                except Exception:
                    f = {}
                for kk, v in f.items():
                    if v > 0.05:
                        hf[f"{ob[:6]}:{kk.replace('RightHand', '')}"] = round(v, 2)
            print(f"MON {ctx.t:.2f} knob {np.round(pk * 1e3, 1).tolist()} ax {np.round(Rk[:, 2], 2).tolist()} mid-col "
                  f"{np.round((0.5 * (tips[0] + tips[1]) - col) * 1e3, 1).tolist()} th {np.round((tips[0] - col) * 1e3, 1).tolist()} ix {np.round((tips[1] - col) * 1e3, 1).tolist()} tipd {1e3 * np.linalg.norm(tips[0] - tips[1]):.1f} "
                  f"sdz {[round(1e3 * float(ctx.obs['extra'][f'door_knob_{c}']), 1) for c in 'sdz']} F {hf}", flush=True)
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def plan_chain(ctx, g, ko):
    pk, Rk, o, s_ax, d_ax, t, win, pin = frames(ctx)
    a = Rk[:, 2]
    dist = 2 * DL.door(ctx)["params"]["collar_r"] + DL.R_TH + DL.R_IX
    qc, qo = g.qd(dist), g.qd(dist + CL)
    KW = dict(trunk=True, trunk_bounds=tb(ctx))
    PL = (np.array([0.0, -1.0, 0.0]), 0.0)
    Pp, dd = grasp_pick(ctx, g, pk, a, dist)
    sol = FH.solve(ctx, S, Pp, qc, ko, iters=200, restarts=True, **KW)
    print("CHAIN4 pick", PS.row("pick", PS.score(ctx, S, sol, plane=PL)), flush=True)
    q_pick = FH.arm_q(sol, S, qc)
    Ppo, _ = grasp_pick(ctx, g, pk, a, dist + CL)
    sol = FH.solve(ctx, S, Ppo, qo, ko, seed=q_pick, iters=200, **KW)
    print("CHAIN4 pick_open", PS.row("pick_open", PS.score(ctx, S, sol, plane=PL)), flush=True)
    q_open = FH.arm_q(sol, S, qo)
    sol = FH.solve(ctx, S, Pose(Ppo.p - dd * FL("J_PRE", "0.05"), Ppo.R), qo, ko, seed=q_open, iters=200, **KW)
    print("CHAIN4 pick_pre", PS.row("pick_pre", PS.score(ctx, S, sol, plane=PL)), flush=True)
    q_pre = FH.arm_q(sol, S, qo)
    # window (head D_PRE out) and the carry: tips' midpoint path + wrist slerp (the knob rigid in the hand)
    Pw = grasp_win(ctx, g, win + d_ax * D_PRE, d_ax, win, pin, dist)
    c0, c1 = pk + a * CZ, win + d_ax * (D_PRE + CZ)
    R0, R1 = np.asarray(Pp.R, float), np.asarray(Pw.R, float)
    cl = np.asarray(R0, float).T @ (c0 - np.asarray(Pp.p, float))     # tips' midpoint in the wrist frame
    solw = FH.solve(ctx, S, Pw, qc, ko, iters=200, restarts=True, **KW)
    q_win = FH.arm_q(solw, S, qc)
    print("CHAIN4 win_pre", PS.row("win_pre", PS.score(ctx, S, solw, plane=PL)), flush=True)
    if True:                                     # joint-space blend pick -> window (one arm branch); FK check of the knob path
        k = ctx.kin
        aw = R0.T @ a                                                    # knob axis in the wrist frame (rigid in the hand)
        knots = []
        for i in range(1, NK + 1):
            sb = i / NK
            qb = {k_: (1 - sb) * q_pick[k_] + sb * q_win.get(k_, q_pick[k_]) for k_ in q_pick}
            k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(qb); k._fk()
            W = k.wrist(S)
            c = np.asarray(W.p, float) + np.asarray(W.R, float) @ cl
            ax = np.asarray(W.R, float) @ aw
            eye = c + ax * (DL.door(ctx)["chain"]["knob_len_m"] - CZ)
            hd = c - ax * CZ
            ys = [float(k.body_pose(f"RightHand{f}").p[1]) for f in ("Index3", "Index4", "Thumb3", "Middle3", "Pinky3")]
            print(f"CHAIN4 jknot {i} c {np.round(c * 1e3, 1).tolist()} head {np.round(hd * 1e3, 1).tolist()} ax {np.round(ax, 2).tolist()} pin-eye {1e3 * np.linalg.norm(eye - pin):.0f} max-y {1e3 * max(ys):.0f}", flush=True)
            if i < NK:                               # the blend's orientation, the position on the straight line, pulled back
                ct = (1 - sb) * c0 + sb * c1 + d_ax * (math.sin(math.pi * sb) * BACK) + Z * (math.sin(math.pi * sb) * LIFT)
                Rb = np.asarray(W.R, float)
                so = FH.solve(ctx, S, Pose(ct - Rb @ cl, Rb), qc, ko, seed={**qb, **qc}, iters=150, **KW)
                qq = FH.arm_q(so, S, qc)
                jj = max(abs(qq[k_] - qb.get(k_, qq[k_])) for k_ in qq if not k_.startswith("L_"))
                print(f"CHAIN4   fix c {np.round(ct * 1e3, 1).tolist()} err {so.summary()['pos_err_final_mm']:.1f} dq {math.degrees(jj):.0f}", PS.row("f", PS.score(ctx, S, so, plane=PL)), flush=True)
                qb = qq
            knots.append(hand_free(qb, ctx))
        k.sync(ctx.obs["mj_qpos"])
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return dict(q_pre=q_pre, q_open=q_open, q_pick=q_pick, knots=knots, dist=dist, win=win, d_ax=d_ax, s_ax=s_ax, o=o, t=t)


def steps_chain(ctx, g, ko, after):
    B = plan_chain(ctx, g, ko)
    dist = B["dist"]
    hand3, arm = (f"{S}_arm", f"{S}_hand", "trunk"), (f"{S}_arm", "trunk")
    d_ax, s_ax = B["d_ax"], B["s_ax"]
    seated = lambda c: float(c.obs["extra"]["door_knob_s"]) <= FL("J_SEAT", "0.0070") and 0.0025 < float(c.obs["extra"]["door_knob_d"]) < 0.0055  # noqa: E731
    head = lambda c: DL.knob_pose(c)[0]  # noqa: E731

    def tips_mid(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"])
        tips = k.fingertips(S)
        return 0.5 * (tips[0] + tips[1])

    cl_c, cl_o = DL.tip_geo(ctx, g.qd(dist))[0], DL.tip_geo(ctx, g.qd(dist + CL))[0]
    dcl = np.asarray(cl_c, float) - np.asarray(cl_o, float)          # tips' midpoint shift on closing (wrist frame)
    print("CHAIN4 dcl mm", np.round(dcl * 1e3, 1).tolist(), flush=True)

    def tips_pred(c):                            # where the tips' midpoint will be once closed to the collar
        k = c.kin
        k.sync(c.obs["mj_qpos"])
        tips = k.fingertips(S)
        return 0.5 * (tips[0] + tips[1]) + np.asarray(k.wrist(S).R, float) @ dcl

    def col_now(c):
        pk, Rk = DL.knob_pose(c)
        return pk + Rk @ np.array([0.0, 0.0, CZ])
    st = [
        Step("c_via", FH.JointPath(S, [B["q_pre"], B["q_open"]], FL("J_TV", "1.6"), name="c_via", claims=hand3, hold_s=0.1), lane="RH", after=after),
        Step("c_trim", EP.CartPath(S, lambda c: [col_now(c)], 0.5, point=tips_pred, ki=4.0, corr_max=0.02, hold_s=0.2,
                                   settle_tol=0.0015, name="c_trim"), lane=S, after="c_via"),
        Step("c_go", DL.SetFlag("c_go"), lane=S, after="c_trim"),
        Step("c_pinch", PinchHoldW(S, g, "chain_knob", "c", w_open=g.w_of(dist + CL), w_min=g.w_of(dist - FL("J_WM", "0.012")),
                                   F_goal=F_GOAL, v_close=0.02, T_open=0.4, go="c_go"), lane="RH", after="c_via"),
    ]
    st.append(Step("c_wait", Rest(0.05), lane=S, after="c_trim", when=lambda c: bool(c.blackboard.get("c_held"))))
    st.append(Step("c_carry", FH.JointPath(S, B["knots"], T_CARRY, claims=arm, name="c_carry", hold_s=0.15), lane=S, after="c_wait"))
    win = B["win"]
    if True:
        st.append(Step("c_in", EP.CartPath(S, lambda c: [win + d_ax * D_PRE, win + d_ax * D_IN], FL("J_TI", "0.9"), point=head, ki=4.0,
                                           corr_max=0.02, hold_s=0.25, settle_tol=0.001, name="c_in"), lane=S, after="c_carry"))
        last = "c_in"
    if True:
        end = B["o"] + s_ax * (B["t"]["head_r"] - 0.002) + d_ax * D_SL
        o_ = B["o"]

        def head_sz(c):                          # the head with its depth read as D_SL: the servo corrects s and z only
            h = DL.knob_pose(c)[0]
            return h - d_ax * float((h - o_) @ d_ax) + d_ax * D_SL
        st.append(Step("c_slide", EP.CartPath(S, lambda c: [end], FL("J_TS", "1.2"), point=head_sz, ki=4.0, corr_max=0.02, hold_s=0.3,
                                              until=seated, name="c_slide"), lane=S, after=last))
        st.append(Step("c_hold", Rest(0.3), lane=S, after="c_slide"))
        st.append(Step("c_open", DL.SetFlag("c_open"), lane=S, after="c_hold"))

        def back(c):
            k = c.kin
            k.sync(c.obs["mj_qpos"])
            return [np.asarray(k.wrist(S).p, float) + d_ax * FL("J_BK", "0.12")]
        if True:
            st.append(Step("c_back", EP.CartPath(S, back, FL("J_TB", "0.9"), name="c_back"), lane=S, after="c_open", when=lambda c: bool(c.blackboard.get("c_released"))))
        last = "c_back"
        if True:                                  # own way home: a mid knot low in front of the body, away from the door, then the rest posture
            def home_knots(c):
                k = c.kin
                k.sync(c.obs["mj_qpos"])
                W = k.wrist(S)
                names = [n for n in hand_free(B["q_pick"], c) if not n.startswith("L_")]
                jq = lambda qp, n: float(qp[k.m.jnt_qposadr[k.m.joint(n).id]])  # noqa: E731
                qr = {n: jq(REST["qpos"], n) for n in names}
                qn = {n: jq(k.d.qpos, n) for n in names}
                Rm = Slerp([0, 1], Rot.from_matrix([np.asarray(W.R, float), REST["R"]]))(0.5).as_matrix()
                pm = np.array([0.5 * (W.p[0] + REST["p"][0]), FL("J_HMY", "-0.17"), 0.5 * (W.p[2] + REST["p"][2]) + FL("J_HMZ", "0.0")])
                qs = {n: 0.5 * (qn[n] + qr[n]) for n in names}
                so = FH.solve(c, S, Pose(pm, Rm), None, DL.keep(c), seed=qs, iters=200, trunk=True, trunk_bounds=tb(c))
                print("CHAIN4 home mid", PS.row("hm", PS.score(c, S, so, plane=(np.array([0.0, -1.0, 0.0]), 0.0))), flush=True)
                qm = hand_free(FH.arm_q(so, S), c)
                return [qm, {k_: qr.get(k_, v) for k_, v in qm.items()}]
            st.append(Step("c_home", FH.JointPath(S, home_knots, FL("J_THM", "2.0"), claims=arm, name="c_home", hold_s=0.4), lane=S, after="c_back"))
            last = "c_home"
    return st, last


REST = {}


class Rest(Skill):
    name = "rest"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING




def steps(ctx, dln, after):
    """The chain stage after step `after`; ends with the arm at its t = 0 posture. Call at build time (t = 0: the rest)."""
    global DL
    DL = dln
    class GripC(dln.Grip):
        def q(self, w):
            return curled(self.shape.q(w, 1))
    g, ko = GripC(ctx), dln.keep(ctx)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    W = k.wrist(S)
    REST.update(qpos=np.asarray(k.d.qpos, float).copy(), p=np.asarray(W.p, float).copy(), R=np.asarray(W.R, float).copy())
    st, last = steps_chain(ctx, g, ko, after)
    if ENV("DL_J_MON"):
        st.append(Step("mon", Mon(FL("J_MON", "30")), lane="dbg"))
    return st, last
