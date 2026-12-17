"""Bench: the cabinet stroke bench (ck_kz) with the ideal knob weld REPLACED by an L-hand pad pinch on the 30 mm knob
head (padpinch PadSeat + PadHold; the knob head as a 30 x 30 x 17 mm box stand-in, pinched across its local x).
KG=0: keep the bench's knob stand-in (KFIX env) for an R-only layout check."""
import importlib.util, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
_sp = importlib.util.spec_from_file_location("s11kz_plan", os.path.join(HERE, "ck_kz.py"))
BP = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(BP)
from _lib import stageplan as SP, padpinch as PD  # noqa: E402
from _lib.knobs import knob  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402

L, K = "L", "cab_knob"
HALF = np.array([0.015, 0.015, 0.0085]); ORG = (0.0, 0.0, -0.0165)
OBST = [(np.array([0.0, 0.0, 0.0265]), np.eye(3), np.array([0.15, 0.15, 0.010])),     # the door slab (object frame, rel. box centre)
        (np.array([0.0, 0.0, 0.0125]), np.eye(3), np.array([0.009, 0.009, 0.004]))]   # the rose
G = {}
FG = knob("FG", 6.0)                 # N per side
PHI = knob("PHI", 270.0)
PRE = knob("PRE", 0.04)


def grasp(ctx):
    if "g" not in G:
        pos, Rm = PD.obj_pose(ctx, K)
        gs = PD.plan(ctx, L, HALF, int(knob("AX", 0)), sign=int(knob("SG", -1)), obstacles=OBST, origin=ORG, pose=(pos, Rm), top=1,
                     phis=[math.radians(PHI)], fingers=int(knob("NF", 1)))
        G["g"] = gs[0]
        print("S11LA PADGRASP", gs[0].ik, gs[0].report(), flush=True)
    return G["g"]


class FrozenSeat(PD._Seat):
    """The seat targets the knob pose measured at the seat's START (frozen), not every tick: a closed-loop
    target on a knob whose door swings at 0.3 N chased the knob into the door (knob +15 mm, door 110 -> 106)."""
    def start(self, ctx):
        self.fz = PD.obj_pose(ctx, self.obj)
        super().start(ctx)

    def _target(self, ctx):
        return self.g.wrist(self.fz[0], self.fz[1], shift=self.shift)


class NullArm(PD._Arm):
    """Opt-in (ESEAT_TAGS): the seat's arm with a NULL-SPACE elbow term (same wrist pose): elbow pulled toward
    (seat-start elbow x,y + ESEAT_OUT_<TAG> dx,dy) and / or down to <= shoulder z - ESEAT_LOW_<TAG> (one-sided)."""
    def __init__(self, side, tag):
        super().__init__(side); self.tag = tag.upper(); self.E0 = None

    def go(self, ctx, p, R, correct=True):
        err = super().go(ctx, p, R, correct)
        k = ctx.kin; m, d = k.m, k.d
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(self.qc); k.mj.mj_kinematics(k.m, k.d)
        S = "Right" if self.side == "R" else "Left"
        be, bs, bw = m.body(S + "ForeArm").id, m.body(S + "Arm").id, m.body(S + "Hand").id
        E, Sh = d.xpos[be].copy(), d.xpos[bs].copy()
        if self.E0 is None:
            self.E0 = E.copy()
        de, mask = np.zeros(3), np.zeros(3)
        out = str(knob("ESEAT_OUT_" + self.tag, ""))
        if out:
            dx, dy = [float(x) for x in out.split(",")]
            de[0], de[1] = self.E0[0] + dx - E[0], self.E0[1] + dy - E[1]; mask[0] = mask[1] = 1
        lo = knob("ESEAT_LOW_" + self.tag, 0.0)
        if lo > 0 and E[2] > Sh[2] - lo:
            de[2] = Sh[2] - lo - E[2]; mask[2] = 1
        if mask.any():
            ids, lo_, hi_, lo_m, hi_m = k._limits(self.names, 2.0)
            da = k.dadr[ids]
            k.mj.mj_jac(m, d, k.jacp, k.jacr, d.xpos[bw], bw)
            J = np.vstack([k.jacp[:, da].copy(), self.w_rot * k.jacr[:, da].copy()])
            k.mj.mj_jac(m, d, k.jacp, k.jacr, E, be)
            Je = k.jacp[:, da].copy()[mask > 0]
            N = np.eye(len(da)) - np.linalg.pinv(J, rcond=1e-3) @ J
            A = Je @ N
            dq0 = A.T @ np.linalg.solve(A @ A.T + 1e-3 * np.eye(A.shape[0]), de[mask > 0])
            dq = np.clip(knob("ESEAT_K", 3.0) * ctx.dt * dq0, -knob("ESEAT_DQ", 0.01), knob("ESEAT_DQ", 0.01))
            q = d.qpos[k.qadr[ids]]
            dq = np.clip(q + dq, lo_m, hi_m) - q
            for n_, v in zip(self.names, dq):
                self.qc[n_] += float(v)
            k.sync(ctx.obs["mj_qpos"])
            PD.write(ctx, self.qc)
            if int(ctx.t * 60) % 30 == 0:
                print("S11NP nullarm t %.2f dz %+.3f de %s dq %.4f" % (ctx.t, E[2] - Sh[2], np.round(de, 3), float(np.abs(dq).max())), flush=True)
        else:
            k.sync(ctx.obs["mj_qpos"])
        return err


class FrozenPadSeat(PD.PadSeat):
    def start(self, ctx):
        PD.ArmDriver.of(ctx, self.side).claim(self)
        g = self.grasp(ctx) if callable(self.grasp) else self.grasp
        self.arm = (NullArm(self.side, self.key) if self.key in str(knob("ESEAT_TAGS", "")).split(",") else PD._Arm(self.side)); self.arm.start(ctx)   # opt-in ESEAT_TAGS
        self.grip = PD._Grip(self.side, g, self.obj, self.key, F_goal=self.F_goal, **self.grip_kw)
        self.seat = (FrozenSeat if int(knob("FROZEN", 1)) else PD._Seat)(self.arm, self.grip, name=self.name, **self.seat_kw)
        d = (knob("KG_SHIFT", 0.0) if self.side == "L" else      # opt-in (v10 friction hinge): pre-shift the L frozen seat target along -u_o (mm)
             knob("KG_SHIFT_R", 0.0) if self.key in ("c1", "c2") else 0.0)   # and the R door-shut seats only (KG_SHIFT_R)
        if d:
            self.seat.shift0 = -np.asarray(g.u_o, float) * d * 1e-3
        self.seat.start(ctx)
        self.t_expected_end = ctx.t + 1.5
        ctx.mark(skill=self.name, event="start", phi=round(math.degrees(g.phi)), axis=g.axis)


def open_q(ctx):
    return grasp(ctx).q_open(knob("OPEN", 0.010), knob("OPEN", 0.010))


def pre_pose(ctx):
    pos, Rm = PD.obj_pose(ctx, K)
    return grasp(ctx).wrist(pos, Rm, back=PRE)


class KMon(Skill):
    """Prints the door angle, knob drift (mm) and knob turn about its axis (deg) from the moment the L pinch holds."""
    name, claims = "kmon", ()

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6; self.ref = None; self.last = -1; self.mx = [0.0, 0.0, 0.0]

    def step(self, ctx):
        o = ctx.scene.obj(K)
        p, R = np.asarray(o.pos, float), np.asarray(o.R, float)
        dq = math.degrees(float(ctx.obs["extra"].get("cab_door_q", float("nan"))))
        if self.ref is None and ctx.blackboard.get("kg_held") and dq >= knob("KREF", 108.0):
            self.ref = (p.copy(), R.copy(), dq)
            print(f"S11LA held t {ctx.t:.2f} door {dq:.1f}", flush=True)
        if self.ref is not None:
            dr = R.T @ self.ref[1]
            ang = math.degrees(math.atan2(dr[1, 0], dr[0, 0]))
            v = [np.linalg.norm(p - self.ref[0]) * 1e3, abs(ang), abs(dq - self.ref[2])]
            self.mx = [max(a, b) for a, b in zip(self.mx, v)]
            if int(ctx.t) != self.last:
                self.last = int(ctx.t)
                print(f"S11LA t {ctx.t:.0f} door {dq:.1f} knob drift {v[0]:.1f} mm turn {ang:.1f} deg | max {self.mx[0]:.1f} mm {self.mx[1]:.1f} deg door {self.mx[2]:.1f}"
                      f" F {ctx.blackboard.get('kg_F')} lost {ctx.blackboard.get('kg_lost')}", flush=True)
        return Status.RUNNING


def _rot(ax, a):
    import mujoco
    R = np.zeros(9); q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, ax, a); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)


def door_q(ctx):
    return math.degrees(float(ctx.obs["extra"].get("cab_door_q", 0.0)))


def open_knots(ctx, q_to=None):
    """L arm knots that carry the pinched knob along the door's arc from its current angle to Q_OPEN deg, keeping
    the measured wrist-in-knob transform. BENCH ONLY: the hinge anchor / axis are read from the model (a18 constants do
    not publish the door joint); a task plan needs them from the builder constants."""
    import mujoco
    from hoigenbench.skills.reach import commanded
    from _lib import finehand as FH
    h = ctx.info["constants"]["objects"]["cab"]["hinge"]     # hinge from the scene constants (no env access)
    a, ax = np.asarray(h["pivot_world"], float), np.asarray(h["axis_world"], float)
    q0 = float(ctx.obs["extra"]["cab_door_q"])
    ctx.kin.sync(ctx.obs["mj_qpos"])
    p0, R0 = PD.obj_pose(ctx, K)
    W = ctx.kin.wrist(L)
    tp, tR = R0.T @ (np.asarray(W.p) - p0), R0.T @ np.asarray(W.R)
    names = FH.arm_names(ctx.info, L)
    q = commanded(ctx, names)
    hq = commanded(ctx, [n for n in ctx.info["actuator_names"] if n.startswith("L_") and n not in names])
    out, errs = [], []
    from hoigenbench.skills.kin import Pose
    for qd in np.linspace(q0, math.radians(knob("Q_OPEN", 110.0) if q_to is None else q_to), int(knob("LNKN", 6)) if q_to is None else int(knob("LCN", 8)))[1:]:
        Rq = _rot(ax, qd - q0)
        p, R = a + Rq @ (p0 - a), Rq @ R0
        G = Pose(p + R @ tp, R @ tR)
        s1 = FH.solve(ctx, L, G, hq, None, seed=q, iters=100, restarts=False)
        q = {n: float(s1.targets.get(n, q[n])) for n in names}
        out.append(dict(q)); errs.append(round(float(s1.pos_err_true_m) * 1e3, 1))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    print("S11LA open knots err_mm", errs, "elbow", [round(math.degrees(k["L_elbow_flex"])) for k in out],
          "clav", [round(math.degrees(k["L_clav_elev"])) for k in out], flush=True)
    return out


def stages(info, ctx):
    st = BP.stages(info, ctx)
    if not int(knob("KG", 1)):
        return st
    items = [it for it in st[0].items if it.name != "knobhold"]
    OPEN = bool(int(knob("LOPEN", 0)))
    for it in items:
        if it.name == "R_land":
            it.step.when = lambda c: bool(c.blackboard.get("kg_held")) and door_q(c) >= knob("KREF", 108.0)
        if it.name == "R_present" and OPEN:
            it.step.when = lambda c: door_q(c) >= knob("KREF", 108.0)
    items[2:2] = [SP.Raw(Step("kmon", KMon(), lane="mon3")),
                  SP.Move("L_reach", L, goals=lambda c: [pre_pose(c)], hand_q=open_q, after=knob("L_AFTER", "R_lift"), settle=True, T=knob("T_LREACH", 2.0)),
                  SP.Raw(Step("L_seat", FrozenPadSeat(L, K, grasp, "kg", F_goal=knob("FG_L", FG), moved_max=knob("MOVED", 0.015), edge_mm=knob("EDGE", 3.0), grip_kw=dict(open_t=knob("OPEN", 0.010), open_f=knob("OPEN", 0.010))),
                              lane=L, after="L_reach_settle")),
                  SP.Raw(Step("L_hold", PD.PadHold(L, K, grasp, "kg", F_goal=knob("FG_L", FG), timeout_s=400.0, open_t=knob("OPEN", 0.010), open_f=knob("OPEN", 0.010)),
                              lane="L_hand", after="L_seat"))]
    if OPEN:
        from _lib import finehand as FH
        items.insert(6, SP.Raw(Step("L_open", FH.JointPath(L, open_knots, T=knob("T_OPEN", 3.0), stiff={"L_arm": 1.0}, hold_s=0.3, name="L_open",
                                                         claims=("L_arm",)), lane=L, after="L_seat")))
    return [SP.Stage(st[0].name, items, exit=st[0].exit)]


def gate_l(info, ctx):
    from _lib import finehand as FH
    pos, Rm = PD.obj_pose(ctx, K)
    print("S11LA KNOB", np.round(pos, 3), np.round(Rm, 3).tolist(), flush=True)
    names = FH.arm_names(info, L)
    for ax in (0, 1):
        for sg in (1, -1):
            for g in PD.plan(ctx, L, HALF, ax, sign=sg, obstacles=OBST, origin=ORG, pose=(pos, Rm), top=12, phis=np.radians(np.arange(0, 360, 30))):
                sol = FH.solve(ctx, L, g.wrist(pos, Rm), g.q_open(), None, iters=150, restarts=True)
                q = {n[2:]: round(math.degrees(v)) for n, v in sol.targets.items() if n in names}
                if g.ik["err_mm"] < 10 or int(knob("GATEALL", 0)):
                    print(f"S11LA GATE ax {ax} sg {sg} phi {math.degrees(g.phi):.0f} err {g.ik['err_mm']} rot {g.ik['rot_deg']} q {q}", flush=True)
            ctx.kin.sync(ctx.obs["mj_qpos"])


class Policy(PlanPolicy):
    def build(self, info, ctx):
        if int(knob("GATEL", 0)):
            gate_l(info, ctx)
            if int(knob("GATEONLY", 0)):
                raise SystemExit("gate only")
        return SP.plan(stages(info, ctx))
