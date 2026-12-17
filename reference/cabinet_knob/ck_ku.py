"""Bench plan: R power grip on the cradle tool (MODE wrap = powerwrap, tf = ToolFist + SeatSqueeze baseline), lift, then a load rig:
a test force at the tool tip (xfrc on the tool body) ramped to M / lever in each direction of LOADS, in-hand rotation logged."""
import math, os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _lib import stageplan as SP, toolfist as TF, cylwrap as CW, finehand as FH, powerwrap as PW, rollhold as RH  # noqa: E402
from _lib.knobs import knob  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
from hoigenbench.skills.reach import commanded, write  # noqa: E402
import ck_bs as BS  # noqa: E402
import mujoco  # noqa: E402

R, D = "R", "driver"
MODE = knob("MODE", "wrap")
GAM, ST = knob("GAM", 20.0), knob("ST", 0.0)
PCX, MCP = knob("PCX", 0.060), knob("MCP", 60.0)
TPHI, TS0, TS1 = knob("TPHI", 150.0), knob("TS0", 0.0), knob("TS1", 0.045)
RG = knob("RG", -62.5)            # grasp roll about the tool axis
LIFT = knob("LIFT", 0.14)
MOM = knob("MOM", 1.8)            # N m about the handle centre
LOADS = knob("LOADS", "down,up,left,right")
T_RAMP, T_HOLD = knob("T_RAMP", 1.0), knob("T_HOLD", 2.0)
FSC = knob("FSC", 1.0)            # scale on the per-digit floors
SQ_N = knob("SQ_N", 150.0)
TURN = knob("TURN", 0.0)
SLOT = int(knob("SLOT", 1))    # tip into the cabinet screw slot, turn the screw (rig torque on the screw, friction-like)       # bench (b): sweep (deg) about the tool axis after a TPRE pre-rotation
EFF = {f"R_{f}": 1.0 for f in ("thumb", "index", "middle", "ring", "little")}
S = {}


def rax(u, d):
    u = np.asarray(u, float) / np.linalg.norm(u); a = math.radians(d)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def tool(ctx):
    o = ctx.scene.obj(D)
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def fist(ctx):
    if "tf" in S:
        return S
    if BS.TOOL == "box":
        tf = RH.BoxFist(ctx, R, D, "driver_handle", toward="obj", palm_axis=int(knob("PAX", -1)))
    else:
        tf = TF.ToolFist(ctx, R, D, "driver_handle", tip=(0, 0, 1), palm=(1, 0, 0), gamma=GAM, station=ST, pc=(0.085, 0.010))
    p0, R0 = tool(ctx)
    if MODE == "wrap":
        g = PW.plan(tf, gamma=GAM, station=ST, pc=(PCX, 0.010), mcp_deg=MCP, thumb_phi=TPHI, thumb_s=(TS0, TS1), pre_along=tf.P)
        print('K13C open pre-shape gap mm', g.open_gap_mm, 'dirs', {k: {j[2:]: round(v, 2) for j, v in w.items()} for k, w in g.dirs.items()}, flush=True)
        S.update(g=g, X=g.X, qf=g.q_fist, q_pre=(g.q_open if knob('PRE', 'open') == 'open' else g.q_pre), dirs=g.dirs, along=g.along, q_sq=g.q_fist, tmode=g.thumb_mode)
        print("K13C wrap rep", g.rep, "thumb", g.thumb, "mode", g.thumb_mode, "margins", {k: float(v) for k, v in g.margins.items()}, "prox", g.prox_gaps, "palm", g.palm_gap, flush=True)
    else:
        X = tf.X(); qf, rep = tf.close(X)
        along = tf.F + tf.P; along = along / np.linalg.norm(along)
        S.update(X=X, qf=qf, along=along, q_pre=tf.pre_shape(X, qf, offs=tuple(np.arange(0.0, 0.061, 0.01)), along=along, tol=0.004),
                 q_sq=tf.squeeze(qf), dirs=tf.past_dirs(qf, X))
        print("K13C tf rep", rep, flush=True)
    S.update(tf=tf, p0=p0, R0=R0, ax=R0[:, 2].copy(), Rg=rax(R0[:, 2], RG) @ R0)
    return S


def pick_goals(ctx):
    f = fist(ctx)
    G = f["tf"].wrist_for(f["X"], f["p0"], f["Rg"])
    a = np.asarray(G.R) @ f["along"]
    if MODE == "wrap":                                  # straight down the palm normal; the last 2 cm are the guarded R_down
        return [Pose(np.asarray(G.p) - 0.10 * a, G.R), Pose(np.asarray(G.p) - knob('HOVER', 0.03) * a, G.R)]
    return [Pose(np.asarray(G.p) - 0.07 * a + np.array([0, 0, 0.02]), G.R), Pose(np.asarray(G.p) - 0.012 * a, G.R), Pose(np.asarray(G.p), G.R)]


def down_goals(ctx):
    f = fist(ctx)
    G = f["tf"].wrist_for(f["X"], f["p0"], f["Rg"])
    a = np.asarray(G.R) @ f["along"]
    return [Pose(np.asarray(G.p) + knob("OVER", 0.006) * a, G.R)]


def palm_on(ctx):
    F = FH.link_force(ctx, R, D, palm=True) + sum(FH.link_force(ctx, R, D, finger=f) for f in ("index", "middle", "ring", "little"))
    if F > knob("PALM_N", 2.0):
        p, _ = tool(ctx)
        print(f"K13C palm on the handle at t {ctx.t:.2f}: {F:.1f} N, tool moved {1e3 * np.linalg.norm(p - S['p0']):.1f} mm", flush=True)
        return True
    return False


class Squeeze(TF.SeatSqueeze):
    def start(self, ctx):
        self.dirs = {k: dict(v) for k, v in S["dirs"].items()}
        self.q0 = dict(S["q_sq"])
        super().start(ctx)


def sq_done(sk, c):
    S["q_hold"] = dict(sk.q)
    c.blackboard["pw_ready"] = True
    print("K13C squeeze ok", sk.ok, "F", {k: round(v) for k, v in sk.F.items()}, flush=True)


class Hold(Skill):
    def __init__(self, name="R_hold"):
        self.name, self.claims = name, ("R_hand",)

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        write(ctx, S["q_hold"])
        for d in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"R_{d}", 1.0)
        return Status.RUNNING


def held_goal(ctx, p_tip, R_tool):
    pc, Rc, _ = S["ih"]
    Rw = np.asarray(R_tool) @ Rc.T
    return Pose(np.asarray(p_tip, float) - Rw @ pc, Rw)


def lift_goals(ctx):
    S["ih"] = CW.in_hand(ctx, R, D)
    p, Ro = tool(ctx)
    dr = -knob('DRAW', 0.0) * Ro[:, 2]
    return [held_goal(ctx, p + np.array([0, 0, 0.5 * LIFT]), Ro), held_goal(ctx, p + dr + np.array([0, 0, LIFT]), Ro)]


class LoadRig(Skill):
    """Test loads on the held tool: force F = MOM / lever at the tool tip (world direction per phase), ramp T_RAMP, hold T_HOLD, ramp off,
    0.5 s rest. Logs per phase the peak / end in-hand rotation (deg) and shift (mm) vs the reference before the first load."""
    def __init__(self):
        self.name, self.claims = "loadrig", ()

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6
        self.t0, self.i, self.ref, self.pk, self.res = ctx.t + 0.5, 0, None, [0.0, 0.0], []
        self.phases = [p for p in str(LOADS).split(",") if p]
        m = BS.ENV.model
        self.b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, D)
        self.lever = abs(BS.hc_z())
        self.Tp = 2 * T_RAMP + T_HOLD + 0.5
        self.mid = False

    def step(self, ctx):
        d = BS.ENV.data
        if ctx.t < self.t0:
            return Status.RUNNING
        ih = CW.in_hand(ctx, R, D)
        m = BS.ENV.model
        aid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        self.xf_seen = d.xfrc_applied[self.b].copy()                  # what the physics saw since the last tick (read back before rewriting)
        self.arm_tq = {n[2:]: round(float(d.actuator_force[aid(n)]), 2) for n in ("R_shoulder_flex", "R_elbow_flex", "R_wrist_flex", "R_wrist_dev", "R_forearm_pron")}
        if self.ref is None:
            rise = tool(ctx)[0][2] - S["p0"][2]
            print(f"K13C REF arm torques {self.arm_tq}; tool rose {1e3 * rise:.0f} mm after the lift ->", "LIFTED" if rise > 0.6 * LIFT else "INVALID (not lifted: cradle may carry the load)", flush=True)
            self.ref = ih
            F = PW.digit_forces(ctx, R, D)
            print("K13C REF grip", {k: round(v) for k, v in F.items()}, "table", PW.contact_table(ctx, R, D, S["tf"].hc, S["tf"].tip, S["tf"].palm_face), flush=True)
            k = ctx.kin; k.sync(ctx.obs["mj_qpos"]); k._fk(); W = k.wrist(R); tf = S["tf"]
            print("K13C hand axes world: fingers", (W.R @ tf.F).round(2), "palm normal", (W.R @ tf.P).round(2), "tool axis", tool(ctx)[1][:, 2].round(2), flush=True)
        if self.i >= len(self.phases):
            d.xfrc_applied[self.b] = 0.0
            if not self.res or self.res[-1] != "END":
                self.res.append("END")
                mm, dg = CW.slip(self.ref, ih)
                print(f"K13C LOADS DONE residual {dg:.2f} deg {mm:.1f} mm; grip", {k: round(v) for k, v in TF.grip_forces(ctx, R, D).items()}, flush=True)
                jm = S["tf"].joint_margins(ctx) if hasattr(S["tf"], "joint_margins") else None
                print("K13C joint margins", jm, flush=True)
                ctx.blackboard["k13c_done"] = True
            return Status.RUNNING
        ph = self.phases[self.i]
        tt = ctx.t - self.t0 - self.i * self.Tp
        p, Ro = tool(ctx)
        ax = Ro[:, 2]
        lat = np.cross([0, 0, 1.0], ax); lat = lat / np.linalg.norm(lat)
        dirn = {"down": np.array([0, 0, -1.0]), "up": np.array([0, 0, 1.0]), "left": lat, "right": -lat}.get(ph)
        s = min(1.0, tt / T_RAMP) if tt < T_RAMP + T_HOLD else max(0.0, 1.0 - (tt - T_RAMP - T_HOLD) / T_RAMP)
        if ph.startswith("roll"):                       # torque about the tool axis (N m = MOM_ROLL), sign from the name
            tq = (1.0 if ph.endswith("+") else -1.0) * knob("MOM_ROLL", 0.5) * s * ax
            d.xfrc_applied[self.b, :3] = 0.0; d.xfrc_applied[self.b, 3:] = tq
        else:
            Fv = dirn * (MOM / self.lever) * s
            d.xfrc_applied[self.b, :3] = Fv
            d.xfrc_applied[self.b, 3:] = np.cross(p - d.xipos[self.b], Fv)
        mm, dg = CW.slip(self.ref, ih)
        self.pk = [max(self.pk[0], dg), max(self.pk[1], mm)]
        if not self.mid and tt >= T_RAMP + 0.5 * T_HOLD:
            self.mid = True
            F = PW.digit_forces(ctx, R, D)
            self.midrec = (round(dg, 2), {k: round(v) for k, v in F.items()}, PW.contact_table(ctx, R, D, S["tf"].hc, S["tf"].tip, S["tf"].palm_face))
            print(f"K13C   mid {ph}: xfrc read back {self.xf_seen.round(2)} arm torques {self.arm_tq} tip z {p[2]:.4f}", flush=True)
        if tt >= self.Tp:
            print(f"K13C LOAD {ph}: peak {self.pk[0]:.2f} deg {self.pk[1]:.1f} mm | end(after unload) {dg:.2f} deg {mm:.1f} mm | mid-hold {self.midrec[0]} deg grip {self.midrec[1]}\n     table {self.midrec[2]}", flush=True)
            self.i += 1; self.pk = [0.0, 0.0]; self.mid = False
            if int(knob("REREF", 0)):
                self.ref = ih
        return Status.RUNNING


def held_ok(ctx):
    f = CW.grip_forces(ctx, R, D)
    return (sum(f.values()) > 3.0, f"grip {sum(f.values()):.1f} N")


ARM = ("R_arm",)


def stages(info, ctx):
    q_pre = lambda c: fist(c)["q_pre"]  # noqa: E731
    floors = {k: v * FSC for k, v in PW.FLOORS.items()}
    if int(knob("TFLOOR0", 1)):
        floors["thumb"] = 0.0 if knob("TMODE", "lock") == "lock" else floors["thumb"]
    if MODE == "wrap":
        grip = [SP.Raw(Step("R_wrap", PW.WrapServo(R, D, lambda c: S["qf"], lambda c: S["dirs"], floors=floors, key="pw", name="R_wrap", log_every=1.0, stiff=knob("STIFF", 1.5), ceil=knob("CEIL", 2.5), past0=lambda c: ({"thumb": knob("TLOCK", 0.25)} if S.get("tmode") == "lock" else {})),
                            lane="R_hand", after="R_close"))]
    else:
        grip = [SP.Raw(Step("R_sq", Squeeze(R, D, {}, {}, target_N=SQ_N, link_cap_N=45.0, thumb_cap_N=40.0, past_max=1.2, on_done=sq_done, name="R_sq"), lane="R_hand", after="R_close")),
                SP.Raw(Step("R_hold", Hold(), lane="R_hand", after="R_sq"))]
    if MODE == "wrap" and int(knob("HELPER", 1)):          # the library pick (PW.pick_steps), as a task plan would use it
        def grasp(c):
            f = fist(c)
            return f["g"], f["tf"].wrist_for(f["X"], f["p0"], f["Rg"])
        pick = PW.pick_steps(R, D, grasp, key="pw", prefix="R_pw", allow=("drawer_drawer_ins_*",), floors=floors, stiff=knob("STIFF", 1.5), ceil=knob("CEIL", 2.5),
                             servo_kw=dict(log_every=1.0))
        return [SP.Stage("pick", [
            SP.Raw(Step("tmon", TMon(), lane="mon0")),
            *pick,
            SP.Raw(Step("wait_ready", WaitReady(), lane="flag", after="R_pw_close")),
            SP.Move("R_lift", R, goals=lift_goals, held=D, allow=("driver*", "drawer_drawer_ins_*"), T=1.6, after="wait_ready", step_kw=dict(claims=ARM, hold_s=0.3)),
            *([SP.Raw(Step("loadrig", LoadRig(), lane="mon", after="R_lift"))] if not TURN else [
                SP.Raw(Step("turnrig", SlotRig() if SLOT else TurnRig(), lane="mon")),
                SP.Raw(Step("R_pre", FH.JointPath(R, lambda c: _chain(c, _turn_goals(c, 0.0, knob("TPRE", -45.0))), T=knob("T_PRE", 1.5), stiff={"R_arm": 1.0}, hold_s=0.3,
                                                  name="R_pre", claims=ARM), lane=R, after="R_lift")),
                *([SP.Raw(Step("R_present", FH.JointPath(R, lambda c: _chain(c, _slot_goals(c, "present")), T=knob("T_PRES", 1.5), stiff={"R_arm": 1.0}, hold_s=0.3,
                                                       name="R_present", claims=ARM), lane=R, after="R_pre")),
                   SP.Raw(Step("R_corr1", FH.JointPath(R, lambda c: _chain(c, _slot_goals(c, "corr1")), T=0.6, stiff={"R_arm": 1.0}, hold_s=0.3,
                                                       name="R_corr1", claims=ARM), lane=R, after="R_present")),
                   SP.Raw(Step("R_corr2", FH.JointPath(R, lambda c: _chain(c, _slot_goals(c, "corr2")), T=0.5, stiff={"R_arm": 1.0}, hold_s=0.3,
                                                       name="R_corr2", claims=ARM), lane=R, after="R_corr1")),
                   SP.Raw(Step("R_corr3", FH.JointPath(R, lambda c: _chain(c, _slot_goals(c, "corr3")), T=0.6, stiff={"R_arm": 1.0}, hold_s=0.3,
                                                       name="R_corr3", claims=ARM), lane=R, after="R_corr2")),
                   SP.Raw(Step("R_insert", FH.JointPath(R, lambda c: _chain(c, _slot_goals(c, "insert")), T=knob("T_INS", 1.0), stiff={"R_arm": 1.0}, hold_s=0.4,
                                                       name="R_insert", claims=ARM), lane=R, after="R_corr3", until=dropped)),
                   SP.Raw(Step("R_seek", FH.JointPath(R, lambda c: _chain(c, _slot_goals(c, "seek")), T=knob("T_SEEK", 3.0), stiff={"R_arm": 1.0}, hold_s=0.2,
                                                       name="R_seek", claims=ARM), lane=R, after="R_insert", until=dropped, skip_if=lambda c: "pivot" in S)),
                   SP.Raw(Step("knobhold", KnobHold(), lane="mon2", after="R_lift"))] if SLOT else []),
                SP.Raw(Step("turn_on", SP.Flag("k13c_turn"), lane="flag", after="R_seek" if SLOT else "R_pre")),
                SP.Raw(Step("R_turn", ServoTurn() if SLOT and int(knob("SERVO", 1)) else FH.JointPath(R, lambda c: _chain(c, _slot_turn_goals(c) if SLOT else _turn_goals(c, knob("TPRE", -45.0), knob("TPRE", -45.0) + TURN)), T=knob("T_TURN", 2.5),
                                                   stiff={"R_arm": 1.0}, hold_s=0.5, name="R_turn", claims=ARM), lane=R, after="turn_on")),
                SP.Raw(Step("turn_off", Unflag("k13c_turn"), lane="flag", after="R_turn"))]),
        ], exit=held_ok)]
    return [
        SP.Stage("pick", [
            SP.Raw(Step("tmon", TMon(), lane="mon0")),
            SP.Move("R_reach", R, goals=pick_goals, hand_q=q_pre, allow=(("driver*", "drawer_drawer_ins_*") if MODE != "wrap" else ()), T=2.4, settle=True, reach_tol=(6.0, 5.0)),
            *([SP.Move("R_down", R, goals=down_goals, hand_q=q_pre, allow=("driver*", "drawer_drawer_ins_*"), T=0.8, after="R_reach_settle", step_opts=dict(until=palm_on),
                       step_kw=dict(hold_s=0.2), reach_tol=(8.0, 6.0))] if MODE == "wrap" else []),
            SP.Hand("R_close", R, lambda c: S["q_sq"], knob("T_CLOSE", 0.6), lane="R_hand", after="R_down" if MODE == "wrap" else "R_reach_settle", kw=dict(efforts=EFF)),
            *grip,
            SP.Raw(Step("wait_ready", WaitReady(), lane="flag", after="R_close")),
            SP.Move("R_lift", R, goals=lift_goals, held=D, allow=("driver*", "drawer_drawer_ins_*"), T=1.6, after="wait_ready", step_kw=dict(claims=ARM, hold_s=0.3)),
            SP.Raw(Step("loadrig", LoadRig(), lane="mon", after="R_lift")),
        ], exit=held_ok),
    ]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))


class WaitReady(Skill):
    def __init__(self, timeout=knob("WAIT", 2.5)):
        self.name, self.claims, self.timeout = "wait_ready", (), timeout

    def start(self, ctx):
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + self.timeout

    def step(self, ctx):
        if ctx.blackboard.get("pw_ready", False) or ctx.t - self.t0 > self.timeout:
            p, _ = tool(ctx)
            print(f"K13C ready {ctx.blackboard.get('pw_ready', False)} at t {ctx.t:.2f}; tool moved {1e3 * np.linalg.norm(p - S['p0']):.1f} mm; F", {k: round(v) for k, v in TF.grip_forces(ctx, R, D).items()}, flush=True)
            return Status.DONE
        return Status.RUNNING


class TMon(Skill):
    """Prints the first hand contacts on the tool and when the tool first moves > 3 mm (which links, wrist error to the grasp pose)."""
    def __init__(self):
        self.name, self.claims, self.n, self.moved = "tmon", (), 0, False

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        if "p0" not in S or self.moved:
            return Status.RUNNING
        p, _ = tool(ctx)
        tab = PW.contact_table(ctx, R, D, S["tf"].hc, S["tf"].tip, S["tf"].palm_face)
        mv = 1e3 * np.linalg.norm(p - S["p0"])
        if (tab and self.n < 6) or mv > 3.0:
            self.n += 1
            k = ctx.kin; k.sync(ctx.obs["mj_qpos"]); k._fk(); W = k.wrist(R)
            G = S["tf"].wrist_for(S["X"], S["p0"], S["Rg"])
            dw = np.asarray(G.R).T @ (np.asarray(W.p) - np.asarray(G.p))
            print(f"K13C TMON t {ctx.t:.2f} tool moved {mv:.1f} mm; wrist - goal (wrist frame, mm) {(1e3 * dw).round(1)}; contacts {tab}", flush=True)
            self.moved = mv > 3.0
        return Status.RUNNING


# ---- bench (b): a turn about the tool axis by an arm sweep (seeded IK chain) against a resisting torque (rig) ----------
def _chain(ctx, goals):
    names = FH.arm_names(ctx.info, R)
    q = commanded(ctx, names)
    hq = {k: v for k, v in ctx.blackboard.get("pw_q", S["qf"]).items() if k.startswith("R_")}
    ko = FH.keep_outs(ctx, R, table=False)
    out = []
    rk = {"rhythm": {"k": 10.0 / 120.0, "c_deg": knob("TURN_RHC", 4.0), "w": (knob("SD_RHW", knob("TURN_RHW", 5.0)) if ctx.blackboard.get("sd_rhy") else knob("TURN_RHW", 5.0))}} if int(knob("TURN_RHY", 0)) and (ctx.blackboard.get("k13f_phase") or ctx.blackboard.get("sd_rhy")) else {}   # sd_rhy (plan SD_RHY opt-in) = the set-down V2..P too   # opt-in: no shrug in the stroke sweeps
    if ctx.blackboard.get("sd_elow") and knob("SD_ELOW_DZ", 0.0) > 0:   # opt-in: elbow-low point row in the set-down IK (no wing)
        ctx.kin.sync(ctx.obs["mj_qpos"]); E0, S0 = np.asarray(ctx.kin.body_pose("RightForeArm").p, float), np.asarray(ctx.kin.body_pose("RightArm").p, float)
        rk = dict(rk, extra_points=[("RightForeArm", (0.0, 0.0, 0.0), np.array([E0[0], E0[1], S0[2] - knob("SD_ELOW_DZ", 0.0)]), knob("SD_ELOW_W", 0.3))])
    elif knob("TURN_ELOW_DZ", 0.0) > 0 and (any(str(ctx.blackboard.get("k13f_phase") or "").startswith(p_) for p_ in str(knob("TURN_ELOW_PH", "turn")).split(","))
                                            or ("tk" in str(knob("TURN_ELOW_PH", "turn")).split(",") and ctx.blackboard.get("np_tk"))):   # opt-in: elbow-low row in the stroke knots' IK (no wing)
        ctx.kin.sync(ctx.obs["mj_qpos"]); E0, S0 = np.asarray(ctx.kin.body_pose("RightForeArm").p, float), np.asarray(ctx.kin.body_pose("RightArm").p, float)
        rk = dict(rk, extra_points=[("RightForeArm", (0.0, 0.0, 0.0), np.array([E0[0], E0[1], S0[2] - knob("TURN_ELOW_DZ", 0.0)]), knob("TURN_ELOW_W", 0.3))])
    for G in goals:
        s1 = FH.solve(ctx, R, G, hq, ko, seed=q, iters=100, restarts=False, margin_deg=float(knob("MARG", 5.0)), **rk)
        if float(getattr(s1, "pos_err_true_m", s1.pos_err_m)) > 0.001:
            s2 = FH.solve(ctx, R, G, hq, ko, seed=q, iters=150, restarts=True, margin_deg=float(knob("MARG", 5.0)), **rk)
            if float(getattr(s2, "pos_err_true_m", s2.pos_err_m)) < float(getattr(s1, "pos_err_true_m", s1.pos_err_m)):
                s1 = s2
        q = FH.arm_q(s1, R, hq); out.append((q, s1))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    jj = lambda n: [round(math.degrees(q[n])) for q, _ in out]
    print("K13C chain err_mm", [round(float(getattr(s, "pos_err_true_m", s.pos_err_m)) * 1e3, 1) for _, s in out], "pron", jj("R_forearm_pron"),
          "wflex", jj("R_wrist_flex"), "wdev", jj("R_wrist_dev"), "elbow", jj("R_elbow_flex"), "sh_rot", jj("R_shoulder_rot"), "clav", jj("R_clav_elev"), flush=True)
    return [{k: q[k] for k in names} for q, _ in out]


def _turn_goals(ctx, d0, d1):
    if "turn0" not in S:
        P, Rt0 = tool(ctx)
        S["turn0"] = (P.copy(), Rt0.copy())
    P, Rt0 = S["turn0"]
    S["ih"] = CW.in_hand(ctx, R, D)
    n = max(1, int(round(abs(d1 - d0) / 5.0)))
    return [held_goal(ctx, P, rax(Rt0[:, 2], d0 + (d1 - d0) * i / n) @ Rt0) for i in range(1, n + 1)]


class TurnRig(Skill):
    """While blackboard['k13c_turn']: a resisting torque MOM_ROLL about the tool axis, opposing the sweep; logs the tool's roll, tip drift, in-hand slip."""
    def __init__(self):
        self.name, self.claims, self.rec = "turnrig", (), None

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6
        self.b = mujoco.mj_name2id(BS.ENV.model, mujoco.mjtObj.mjOBJ_BODY, D)

    def step(self, ctx):
        d = BS.ENV.data
        on = ctx.blackboard.get("k13c_turn", False)
        p, Ro = tool(ctx)
        if on:
            ih = CW.in_hand(ctx, R, D)
            if self.rec is None:
                self.rec = dict(p0=p.copy(), R0=Ro.copy(), ih0=ih, roll=[], drift=[], slip=[], t0=ctx.t)
            r = self.rec
            ax = r["R0"][:, 2]
            sgn = 1.0 if knob("TURN", 90.0) > 0 else -1.0
            d.xfrc_applied[self.b, :3] = 0.0
            d.xfrc_applied[self.b, 3:] = -sgn * knob("MOM_ROLL", 0.5) * Ro[:, 2]
            r["roll"].append(math.degrees(math.atan2(float(np.cross(r["R0"][:, 0], Ro[:, 0]) @ ax), float(r["R0"][:, 0] @ Ro[:, 0]))))
            r["drift"].append(1e3 * float(np.linalg.norm(p - r["p0"])))
            r["tilt"] = max(r.get("tilt", 0.0), math.degrees(math.acos(float(np.clip(Ro[:, 2] @ ax, -1, 1)))))
            r["slip"].append(CW.slip(r["ih0"], ih)[1])
        elif self.rec is not None and "done" not in self.rec:
            r = self.rec; r["done"] = True
            d.xfrc_applied[self.b] = 0.0
            F = PW.digit_forces(ctx, R, D)
            print(f"K13C TURN t {r['t0']:.2f}-{ctx.t:.2f}: tool roll {r['roll'][-1]:.1f} deg (min {min(r['roll']):.1f} max {max(r['roll']):.1f}) against {knob('MOM_ROLL', 0.5)} N m; "
                  f"tip drift max {max(r['drift']):.1f} mm end {r['drift'][-1]:.1f}; axis tilt max {r['tilt']:.1f} deg; in-hand slip max {max(r['slip']):.2f} deg end {r['slip'][-1]:.2f}; grip",
                  {k: round(v) for k, v in F.items()}, flush=True)
            print("K13C joint margins", {k: round(float(v), 1) for k, v in S["tf"].joint_margins(ctx).items() if "thumb" in k or "wrist" in k or "pron" in k}, flush=True)
        return Status.RUNNING


class Unflag(Skill):
    def __init__(self, key):
        self.key, self.name, self.claims = key, "unflag", ()

    def start(self, ctx):
        self.t_expected_end = ctx.t

    def step(self, ctx):
        ctx.blackboard[self.key] = False
        return Status.DONE

# ---- slot-engaged turn on the real cabinet screw -------------------------------------------------------------------------
SCREW = "cab_knob_screw"
HH = 0.0014 + float(os.environ.get("SLOTD", "0.0012"))   # head top above the bearing face


def screw_frame(ctx):
    m, d = BS.ENV.model, BS.ENV.data
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, SCREW)
    Rs = d.xmat[b].reshape(3, 3).copy()
    return d.xpos[b].copy(), Rs, b


def _align(Rt, zt):
    z = Rt[:, 2]; v = np.cross(z, zt); s_ = np.linalg.norm(v); c_ = float(z @ zt)
    if s_ < 1e-9:
        return Rt
    return rax(v / s_, math.degrees(math.atan2(s_, c_))) @ Rt


def _slot_goals(ctx, which):
    ps, Rs, _ = screw_frame(ctx)
    zs = Rs[:, 2]; head = ps + HH * zs
    S["ih"] = CW.in_hand(ctx, R, D)
    if "Rins" not in S:
        P0, Rt0 = S["turn0"]
        S["Rins"] = _align(rax(Rt0[:, 2], knob("TPRE", -70.0)) @ Rt0, -zs)
        ang = math.degrees(math.atan2(float(np.cross(Rs[:, 0], S["Rins"][:, 0]) @ zs), float(Rs[:, 0] @ S["Rins"][:, 0])))
        print(f"K13C SLOT blade vs slot angle {ang:.1f} deg (0 / 180 = aligned)", flush=True)
        dl = (ang + 90.0) % 180.0 - 90.0                 # align the blade with the slot's CURRENT angle (mod 180)
        S["Rins"] = rax(zs, -dl) @ S["Rins"]
        print(f"K13C SLOT re-aimed the blade by {-dl:.1f} deg about the screw axis", flush=True)
    Rt = S["Rins"]
    p_now, _ = tool(ctx)
    if which == "present":
        tgt = head + knob("STANDOFF", 0.025) * zs
        S["last_tgt"] = tgt
        n = 5
        return [held_goal(ctx, p_now + (tgt - p_now) * i / n, Rt) for i in range(1, n + 1)]
    so = head + (knob("NEAR", 0.003) if which in ("corr3", "insert") else knob("STANDOFF", 0.025)) * zs
    if which.startswith("corr"):                       # closed loop on the measured tip (obs): shift the commanded tip by the remaining error
        _, Ro = tool(ctx)
        e = S.get("last_tgt", so) - p_now              # error vs the previous step's intended tip
        S["off"] = S.get("off", np.zeros(3)) + e
        S["last_tgt"] = so
        Rerr = Rt @ Ro.T                                 # orientation closed loop too (the blade's roll matters for the slot)
        S["Roff"] = Rerr @ S.get("Roff", np.eye(3))
        print(f"K13C SLOT {which}: orientation error {math.degrees(math.acos(float(np.clip((np.trace(Rerr) - 1) / 2, -1, 1)))):.1f} deg", flush=True)
        tilt = math.degrees(math.acos(float(np.clip(Ro[:, 2] @ (-zs), -1, 1))))
        print(f"K13C SLOT {which}: tip error {1e3 * np.linalg.norm(e):.1f} mm (axial {1e3 * float(e @ zs):.1f}, across slot {1e3 * float(e @ Rs[:, 1]):.2f}), axis tilt {tilt:.1f} deg", flush=True)
        return [held_goal(ctx, so + S["off"], S["Roff"] @ Rt)]
    off = S.get("off", np.zeros(3))
    if which == "seek":                                # light press on the head, slide across the slot until the blade drops in
        a = Rs[:, 1]; dep = head - knob("SEEK_DEP", 0.0006) * zs
        xs = np.arange(-knob("SEEK_W", 0.002), knob("SEEK_W", 0.002) + 1e-9, 0.00025)
        return [held_goal(ctx, dep + off + x * a, S.get("Roff", np.eye(3)) @ Rt) for x in xs]
    tgt = head - knob("SEEK_DEP", 0.0006) * zs
    return [held_goal(ctx, so + off + (tgt - so) * i / 3, S.get("Roff", np.eye(3)) @ Rt) for i in range(1, 4)]


def dropped(ctx):
    ps, Rs, _ = screw_frame(ctx)
    zs = Rs[:, 2]; p, _ = tool(ctx)
    ax = float((p - (ps + HH * zs)) @ zs)
    if ctx.t - S.get("t_seek_log", -1) > 0.2:
        S["t_seek_log"] = ctx.t; _, Ro = tool(ctx)
        ang = math.degrees(math.atan2(float(np.cross(Rs[:, 0], Ro[:, 0]) @ zs), float(Rs[:, 0] @ Ro[:, 0])))
        print(f"K13C SEEK t {ctx.t:.2f} axial {1e3 * ax:.2f} across {1e3 * float((p - ps) @ Rs[:, 1]):.2f} along {1e3 * float((p - ps) @ Rs[:, 0]):.2f} blade-slot {ang:.1f} deg", flush=True)
    if ax < -knob("DROP", 0.0007):
        S["pivot"] = p + S.get("off", np.zeros(3)) - knob("PRESS", 0.0008) * zs
        print(f"K13C SLOT dropped in at t {ctx.t:.2f}: axial {1e3 * ax:.2f} mm across {1e3 * float((p - ps) @ Rs[:, 1]):.2f}", flush=True)
        return True
    return False


class KnobHold(Skill):
    """Bench stand-in for the L hand on the knob: a damping torque on the knob (test load, not in any task run)."""
    def __init__(self):
        self.name, self.claims = "knobhold", ()

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6
        self.b = mujoco.mj_name2id(BS.ENV.model, mujoco.mjtObj.mjOBJ_BODY, "cab_knob")

    def step(self, ctx):
        d = BS.ENV.data
        w = d.cvel[self.b][:3]
        d.xfrc_applied[self.b, 3:] = -np.clip(knob("KH_C", 0.5) * w, -0.5, 0.5)
        if not hasattr(self, "x0"):                       # the hand holds the knob where it is (spring-damper; it also keeps the door from swinging)
            self.x0 = d.xpos[self.b].copy()
        F = -knob("KH_K", 400.0) * (d.xpos[self.b] - self.x0) - knob("KH_D", 3.0) * d.cvel[self.b][3:]
        nF = np.linalg.norm(F)
        d.xfrc_applied[self.b, :3] = F if nF < 15.0 else F * 15.0 / nF
        return Status.RUNNING


def _slot_turn_goals(ctx):
    S["ih"] = CW.in_hand(ctx, R, D)
    Rt = S["Rins"]
    if "pivot" not in S:
        print("K13C SLOT no drop: turning anyway", flush=True)
        S["pivot"] = tool(ctx)[0] + S.get("off", np.zeros(3))
    P = S["pivot"]
    n = max(1, int(round(abs(TURN) / 5.0)))
    return [held_goal(ctx, P, S.get("Roff", np.eye(3)) @ rax(Rt[:, 2], TURN * i / n) @ Rt) for i in range(1, n + 1)]


class SlotRig(Skill):
    """While k13c_turn: friction-like resisting torque MOM_ROLL on the screw (only while it turns tighter); logs screw turn, blade depth, lateral offset."""
    def __init__(self):
        self.name, self.claims, self.rec = "slotrig", (), None

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        d = BS.ENV.data
        ps, Rs, b = screw_frame(ctx)
        zs = Rs[:, 2]; head = ps + HH * zs
        on = ctx.blackboard.get("k13c_turn", False)
        p, Ro = tool(ctx)
        if on:
            if self.rec is None:
                self.rec = dict(x0=Rs[:, 0].copy(), z0=zs.copy(), ih0=CW.in_hand(ctx, R, D), turn=[], ax=[], lat=[], slip=[], t0=ctx.t, prev=0.0, acc=0.0)
            r = self.rec
            w = float(d.cvel[b][:3] @ (-zs))
            d.xfrc_applied[b, :3] = 0.0
            d.xfrc_applied[b, 3:] = knob("MOM_ROLL", 0.3) * math.tanh(max(w, 0.0) / 0.3) * zs
            a = math.degrees(math.atan2(float(np.cross(r["x0"], Rs[:, 0]) @ (-r["z0"])), float(r["x0"] @ Rs[:, 0])))
            da = (a - r["prev"] + 180) % 360 - 180; r["acc"] += da; r["prev"] = a
            v = p - head
            r["turn"].append(r["acc"]); r["ax"].append(1e3 * float(v @ zs)); r["lat"].append(1e3 * float(np.linalg.norm(v - (v @ zs) * zs))); r.setdefault("acr", []).append(1e3 * float(v @ Rs[:, 1]))
            r["slip"].append(CW.slip(r["ih0"], CW.in_hand(ctx, R, D))[1])
            r.setdefault("Rt0", Ro.copy())
            troll = math.degrees(math.atan2(float(np.cross(r["Rt0"][:, 0], Ro[:, 0]) @ Ro[:, 2]), float(r["Rt0"][:, 0] @ Ro[:, 0])))
            k = ctx.kin; k.sync(ctx.obs["mj_qpos"]); k._fk(); W = k.wrist(R)
            r.setdefault("W0", np.asarray(W.R).copy())
            wroll = math.degrees(math.atan2(float(np.cross(r["W0"] @ np.array([0, 0, 1.0]), np.asarray(W.R) @ np.array([0, 0, 1.0])) @ Ro[:, 2]), float((r["W0"] @ np.array([0, 0, 1.0])) @ (np.asarray(W.R) @ np.array([0, 0, 1.0])))))
            if len(r["turn"]) % 15 == 0:
                m = BS.ENV.model; cs = []
                for i in range(d.ncon):
                    c = d.contact[i]; n1, n2 = m.geom(c.geom1).name, m.geom(c.geom2).name
                    if "tool_tip" in (n1, n2) or "tool_shaft" in (n1, n2):
                        f6 = np.zeros(6); mujoco.mj_contactForce(m, d, i, f6)
                        cs.append(f"{n1}/{n2} {1e3 * c.dist:.2f}mm {f6[0]:.1f}N")
                print("K13C CONT", cs[:6], flush=True)
                print(f"K13C SLOTR t {ctx.t:.2f} tool roll {troll:.1f} wrist roll {wroll:.1f} screw {r['acc']:.1f} axial {r['ax'][-1]:.2f} tq_rig {float(d.xfrc_applied[b, 3:] @ zs):.3f}", flush=True)
            if len(r["turn"]) % 30 == 0:
                print(f"K13C SLOT t {ctx.t:.2f} screw {r['acc']:.1f} deg axial {r['ax'][-1]:.2f} mm lat {r['lat'][-1]:.2f} (across {r['acr'][-1]:.2f}) mm slip {r['slip'][-1]:.2f}", flush=True)
        elif self.rec is not None and "done" not in self.rec:
            r = self.rec; r["done"] = True
            d.xfrc_applied[b] = 0.0
            ins = np.mean(np.array(r["ax"]) < 0.3)
            F = PW.digit_forces(ctx, R, D)
            print(f"K13C SLOTTURN t {r['t0']:.2f}-{ctx.t:.2f}: screw turned {r['acc']:.1f} deg (max {max(r['turn']):.1f}) of {TURN} vs {knob('MOM_ROLL', 0.3)} N m; blade in slot {100 * ins:.0f} % "
                  f"(axial min {min(r['ax']):.2f} max {max(r['ax']):.2f} mm), lateral max {max(r['lat']):.2f} mm; in-hand slip max {max(r['slip']):.2f} deg; grip", {k: round(v) for k, v in F.items()}, flush=True)
            print("K13C joint margins", {k: round(float(v), 1) for k, v in S["tf"].joint_margins(ctx).items() if "thumb" in k or "wrist" in k or "pron" in k}, flush=True)
        return Status.RUNNING



def _rotvec(Rm):
    a = math.acos(float(np.clip((np.trace(Rm) - 1) / 2, -1, 1)))
    if a < 1e-9:
        return np.zeros(3)
    return a / (2 * math.sin(a)) * np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]])


def axial_force(ctx, zs):
    m, d = BS.ENV.model, BS.ENV.data
    F = 0.0
    for i in range(d.ncon):
        c = d.contact[i]; n1, n2 = m.geom(c.geom1).name, m.geom(c.geom2).name
        if ("tool_tip" in (n1, n2) or "tool_shaft" in (n1, n2)) and (n1.startswith(SCREW) or n2.startswith(SCREW)):
            f6 = np.zeros(6); mujoco.mj_contactForce(m, d, i, f6)
            nrm = np.asarray(c.frame[:3]); sgn = 1.0 if n2.startswith(SCREW) else -1.0
            F += float(sgn * f6[0] * (nrm @ (-zs)))
    return F


class ServoTurn(Skill):
    """Closed-loop stroke with the blade in the slot: roll advances at RATE deg/s (paused while the blade lags the slot by > LAG deg),
    tip held on the screw axis and the tool axis on the screw axis by integral feedback on the measured tool pose, axial press regulated
    to FAX N from the tip-screw contact forces; IK every EVERY ticks, seeded from the commanded arm."""
    def __init__(self, name="R_servo"):
        self.name, self.claims = name, ARM

    def start(self, ctx):
        FH.ArmDriver.of(ctx, R).claim(self)
        self.names = FH.arm_names(ctx.info, R)
        self.th, self.dep, self.off, self.roff, self.n = 0.0, knob("DEP0", 0.0012), np.array(S.get("off", np.zeros(3))), np.zeros(3), 0
        self.t_expected_end = ctx.t + knob("T_SERVO", 4.0)
        self.q = commanded(ctx, self.names)
        self.hq = {k: v for k, v in ctx.blackboard.get("pw_q", S["qf"]).items() if k.startswith("R_")}
        self.ko = FH.keep_outs(ctx, R, table=False)
        S["ih"] = CW.in_hand(ctx, R, D)

    def step(self, ctx):
        if FH.ArmDriver.of(ctx, R).superseded(self):
            return Status.DONE
        self.n += 1
        ps, Rs, _ = screw_frame(ctx)
        zs = Rs[:, 2]; head = ps + HH * zs
        p, Ro = tool(ctx)
        fax = axial_force(ctx, zs)
        lag = math.degrees(math.atan2(float(np.cross(Rs[:, 0], Ro[:, 0]) @ (-zs)), float(Rs[:, 0] @ Ro[:, 0])))
        lag = (lag + 90.0) % 180.0 - 90.0
        dt = ctx.dt
        if abs(lag) < knob("LAG", 6.0) and fax > 0.5 * knob("FAX", 4.0):
            self.th = min(TURN, self.th + knob("RATE", 60.0) * dt)
        self.dep = float(np.clip(self.dep + knob("KF", 0.0004) * (knob("FAX", 4.0) - fax) * dt, 0.0, knob("DEPMAX", 0.04)))
        Rd = rax(-zs, self.th) @ S["Rins"]
        Rd = _align(Rd, -zs)
        pd = head - self.dep * zs
        e = pd - p; e_ax = float(e @ zs); e_lat = e - e_ax * zs
        self.off += knob("KI", 3.0) * e_lat * dt
        self.roff += knob("KIR", 3.0) * _rotvec(Rd @ Ro.T) * dt
        if self.n % int(knob("EVERY", 3)) == 0 or self.n == 1:
            Rc = rax(self.roff, math.degrees(np.linalg.norm(self.roff))) if np.linalg.norm(self.roff) > 1e-9 else np.eye(3)
            G = held_goal(ctx, pd + self.off + knob("KP", 1.0) * e_lat, Rc @ rax(_rotvec(Rd @ Ro.T), math.degrees(np.linalg.norm(_rotvec(Rd @ Ro.T))) * knob("KPR", 0.5)) @ Rd if np.linalg.norm(_rotvec(Rd @ Ro.T)) > 1e-9 else Rc @ Rd)
            s1 = FH.solve(ctx, R, G, self.hq, self.ko, seed=self.q, iters=int(knob("ITERS", 40)), restarts=False, margin_deg=float(knob("MARG", 5.0)))
            q = FH.arm_q(s1, R, self.hq)
            self.q = {k: q[k] for k in self.names}
            ctx.kin.sync(ctx.obs["mj_qpos"])
        write(ctx, self.q)
        ctx.cmd.stiff("R_arm", knob("STIFFA", 1.0))
        S.setdefault("ps0", ps.copy())
        if self.n % 15 == 0:
            print(f"K13C SERVO screw moved {1e3 * float((ps - S['ps0']) @ zs):.2f} mm along z", end=" ", flush=True)
            print(f"K13C SERVO t {ctx.t:.2f} th {self.th:.1f} lag {lag:.1f} fax {fax:.1f} N dep {1e3 * self.dep:.2f} lat {1e3 * np.linalg.norm(e_lat):.2f} mm ax_err {1e3 * e_ax:.2f}", flush=True)
        if self.th >= TURN or ctx.t > self.t_expected_end:
            return Status.DONE
        return Status.RUNNING
