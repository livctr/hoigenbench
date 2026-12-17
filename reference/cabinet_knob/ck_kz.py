"""Bench plan: powerwrap pick + lift (the ck_ku stages), then the AXIAL PUSH skill (_lib/axialpush.py):
TOOL=driver: closed-loop present to the cross recess, land, (a) hold PUSH_N for T_HOLD s, (b) turn TURN deg against the head hinge's friction
while pushing, release. TOOL=stick: present to the wall, land, (c) hold PUSH_N for T_HOLD s, release. All measurements are read back."""
import importlib.util, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import ck_bs as BS  # noqa: E402
DRV = BS.TOOL == "driver"
for k, v in (dict(MODE="wrap", GAM="45", MCP="70", RG="-132.5", LIFT="0.06", TPRE="-70", SLOT="0", TURN="0") if DRV else
             dict(MODE="wrap", GAM="20", MCP="70", RG="-90", LIFT="0.13", SLOT="0", TURN="0")).items():
    os.environ.setdefault(k, v)
_sp = importlib.util.spec_from_file_location("s11ku_plan", os.path.join(HERE, "ck_ku.py"))
B0 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(B0)
from _lib import stageplan as SP, finehand as FH, powerwrap as PW, cylwrap as CW, axialpush as AP  # noqa: E402
from _lib.knobs import knob  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
import mujoco  # noqa: E402

R, D, S, ARM = "R", "driver", B0.S, ("R_arm",)
CABT = BS.TARGET == "cab"
TGT = "cab_knob_screw" if CABT else "fix_head" if DRV else "fix"
OTH = ("cab_knob_screw",) if CABT else ("fix*",)
CYCLES = int(knob("CYCLES", 7 if CABT else 0))
PUSH_N, T_HOLD = knob("PUSH_N", 6.0 if DRV else 20.0), knob("T_HOLD", 3.5)
AIM = knob("AIM", 1.1 if DRV else 1.0)      # commanded target = AIM x PUSH_N (the obs reads ~10 % high in a recess)
TURNB, T_TURN = knob("TURNB", 100.0), knob("T_TURN", 3.0)
SYM = 90.0
rax, tool, held_goal = B0.rax, B0.tool, B0.held_goal


def target(ctx):
    """Head-top centre (driver) / wall face point (stick), outward axis zs, a channel direction xs."""
    if DRV:
        o = ctx.scene.obj(TGT); Rs = np.asarray(o.R, float)
        return np.asarray(o.pos, float) + (BS.HH_CAB if CABT else BS.HH) * Rs[:, 2], Rs[:, 2], Rs[:, 0]
    pt, Rt = BS.target_pose()
    return pt, Rt[:, 2], Rt[:, 0]


def _goals(ctx, which):
    top, zs, xs = target(ctx)
    S["ih"] = CW.in_hand(ctx, R, D)
    p_now, Ro = tool(ctx)
    if "Rins" not in S:
        Rt = B0._align(Ro, -zs)
        if DRV:
            ang = math.degrees(math.atan2(float(np.cross(xs, Rt[:, 0]) @ zs), float(xs @ Rt[:, 0])))
            dl = (ang + SYM / 2) % SYM - SYM / 2
            Rt = rax(zs, -dl) @ Rt
            print(f"K13F aim: wing vs channel {ang:.1f} deg -> re-aimed by {-dl:.1f} deg", flush=True)
        S["Rins"] = S["Rins0"] = Rt
    if which == "back":                                 # ratchet: out to the 3 mm standoff, roll back to the nearest channel (mod 90) of the screw's CURRENT angle
        R0_ = B0._align(S["Rins0"], -zs)
        ang = math.degrees(math.atan2(float(np.cross(xs, R0_[:, 0]) @ zs), float(xs @ R0_[:, 0])))
        dl = (ang + SYM / 2) % SYM - SYM / 2
        S["Rins"] = rax(zs, -dl) @ R0_
        so = top + knob("NEAR", 0.003) * zs
        S["last_tgt"] = so
        Ra = B0._align(Ro, -zs)
        w = B0._rotvec(S["Rins"] @ Ra.T); th = math.degrees(np.linalg.norm(w)); n = max(2, int(round(th / 12.0)))
        print(f"K13F back: re-aim {-dl:.1f} deg, roll back {th:.1f} deg", flush=True)
        off = S.get("off", np.zeros(3)); Rf = S.get("Roff", np.eye(3))
        bo = top + knob("BACK_OUT", 0.003) * zs                # retreat straight out first (no roll), then roll back there
        return [held_goal(ctx, so + off, Rf @ Ra), held_goal(ctx, bo + off, Rf @ Ra), held_goal(ctx, bo + off, Rf @ Ra)] + [held_goal(ctx, bo + off, Rf @ rax(w / max(np.linalg.norm(w), 1e-9), th * k / n) @ Ra) for k in range(1, n + 1)]
    Rt = S["Rins"]
    if which == "present":
        tgt = top + knob("STANDOFF", 0.020) * zs
        S["last_tgt"] = tgt
        return [held_goal(ctx, p_now + (tgt - p_now) * i / 5, Rt) for i in range(1, 6)]
    so = top + (knob("NEAR", 0.003) if which in ("corr3", "corr4", "corr5", "land") else knob("STANDOFF", 0.020)) * zs
    if which.startswith("corr"):
        e = S.get("last_tgt", so) - p_now
        S["off"] = S.get("off", np.zeros(3)) + e
        S["last_tgt"] = so
        S["Roff"] = (Rt @ Ro.T) @ S.get("Roff", np.eye(3))
        tilt = math.degrees(math.acos(float(np.clip(Ro[:, 2] @ (-zs), -1, 1))))
        print(f"K13F {which}: tip error {1e3 * np.linalg.norm(e):.1f} mm, axis tilt {tilt:.1f} deg", flush=True)
        return [held_goal(ctx, so + S["off"], S["Roff"] @ Rt)]
    AP.tare(ctx, R)                                     # free space, at rest at the 3 mm standoff
    off = S.get("off", np.zeros(3))                     # land: straight in, to LAND_DEP below the top (driver) / past the face (stick)
    tgt = top - knob("LAND_DEP", 0.0015 if DRV else 0.02) * zs
    return [held_goal(ctx, so + off + (tgt - so) * i / 3, S.get("Roff", np.eye(3)) @ Rt) for i in range(1, 4)]


def true_force(ctx):
    """Bench read-back: the full contact force (normal + friction) of the target on the tool, along the tool axis (N, + = pushing in)."""
    if BS.ENV is None:          # task plan: no env read-back
        return 0.0, 0.0
    m, d = BS.ENV.model, BS.ENV.data
    tb = m.body("driver").id
    a = d.xmat[tb].reshape(3, 3)[:, 2]
    tot = np.zeros(3)
    for i in range(d.ncon):
        c = d.contact[i]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        n1, n2 = m.body(b1).name, m.body(b2).name
        if (n1 == "driver" and n2.startswith(("fix", "cab"))) or (n2 == "driver" and n1.startswith(("fix", "cab"))):
            f6 = np.zeros(6); mujoco.mj_contactForce(m, d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]        # force on geom2, world
            tot += fw if n2.startswith(("fix", "cab")) else -fw   # force of the tool ON the target
    return float(tot @ a), float(np.linalg.norm(tot - (tot @ a) * a))


def hand_push(ctx):
    """Bench read-back: the full contact force of the right hand ON the tool along the tool axis (N): the arm's push."""
    if BS.ENV is None:
        return 0.0
    m, d = BS.ENV.model, BS.ENV.data
    tb = m.body("driver").id
    a = d.xmat[tb].reshape(3, 3)[:, 2]
    tot = np.zeros(3)
    for i in range(d.ncon):
        c = d.contact[i]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b1 != tb and b2 != tb:
            continue
        o = m.body(b2 if b1 == tb else b1).name
        if o.startswith("Right"):
            f6 = np.zeros(6); mujoco.mj_contactForce(m, d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]
            tot += -fw if b1 == tb else fw
    return float(tot @ a)


def landed(ctx):
    top, zs, _ = target(ctx)
    p, _ = tool(ctx)
    F = AP.axial_force(ctx, D, OTH, zs)
    if F > knob("LAND_N", 0.8):
        print(f"K13F landed t {ctx.t:.2f}: obs force {F:.2f} N, tip depth {-1e3 * float((p - top) @ zs):.2f} mm", flush=True)
        return True
    return False


class Mon(Skill):
    """Per-tick read-back while blackboard k13f_phase is set: true axial / lateral force, tip position, tool axis, head angle."""
    def __init__(self):
        self.name, self.claims, self.rec, self.ph = "mon", (), {}, None

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6

    def _head(self):
        if not DRV:
            return 0.0
        if CABT:
            return S.get("thread", 0.0)
        m, d = BS.ENV.model, BS.ENV.data
        return math.degrees(float(d.qpos[m.jnt_qposadr[m.joint("fix_hinge").id]]))

    def step(self, ctx):
        if CABT:
            track(ctx)
        ph = ctx.blackboard.get("k13f_phase")
        if ph != self.ph and self.ph is not None and self.ph.startswith(("hold", "turn")):
            self.report(ctx, self.ph)
        self.ph = ph
        if ph is None:
            return Status.RUNNING
        top, zs, _ = target(ctx)
        p, Ro = tool(ctx)
        fa, fl = true_force(ctx)
        r = self.rec.setdefault(ph, dict(hp=[], dep=[], t=[], fa=[], fl=[], p=[], ax=[], head=[], obs=[], ih0=CW.in_hand(ctx, R, D), slip=[], roll0=Ro.copy(), roll=[]))
        st = ctx.blackboard.get("axp_R", {})
        r["hp"].append(hand_push(ctx)); r["dep"].append(-1e3 * float((p - top) @ zs)); r["t"].append(ctx.t); r["fa"].append(fa); r["fl"].append(fl); r["p"].append(p.copy()); r["ax"].append(Ro[:, 2].copy()); r["head"].append(self._head())
        r["obs"].append((st.get("F", 0.0), st.get("Ff", 0.0))); r["slip"].append(CW.slip(r["ih0"], CW.in_hand(ctx, R, D))[1])
        r["roll"].append(math.degrees(math.atan2(float(np.cross(r["roll0"][:, 0], Ro[:, 0]) @ Ro[:, 2]), float(r["roll0"][:, 0] @ Ro[:, 0]))))
        if len(r["t"]) % 30 == 0:
            print(f"K13F {ph} t {ctx.t:.2f} F true {fa:.2f} (lat {fl:.2f}) cmd {st.get('F', 0):.2f} obs {st.get('Ff', 0):.2f} ARM est {st.get('Fa', 0):.2f} torque {st.get('Ma', 0):.2f} N m (lat {np.linalg.norm(st.get('Fl', np.zeros(3))):.2f}) hand true {r['hp'][-1]:.2f} N; depth {-1e3 * float((p - top) @ zs):.2f} mm lat {1e3 * np.linalg.norm((p - top) - ((p - top) @ zs) * zs):.2f} mm; "
                  f"tilt {math.degrees(math.acos(float(np.clip(Ro[:, 2] @ (-zs), -1, 1)))):.2f} deg; head {self._head():.1f} tool roll {r['roll'][-1]:.1f} deg", flush=True)
        return Status.RUNNING

    def report(self, ctx, ph):
        r = self.rec[ph]
        t = np.array(r["t"]); fa = np.array(r["fa"]); P = np.array(r["p"]); A = np.array(r["ax"])
        w = t >= t[0] + knob("T_SKIP", 0.8 if ph == "hold" else 0.0)      # after the force ramp
        w3 = w & (t <= t[w][0] + 3.0) if ph == "hold" else w
        am = A[w3].mean(0); am /= np.linalg.norm(am)
        wob = np.degrees(np.arccos(np.clip(A[w3] @ am, -1, 1)))
        wob0 = np.degrees(np.arccos(np.clip(A[w3] @ A[w3][0], -1, 1)))
        drift = np.linalg.norm(P[w3] - P[w3][0], axis=1)
        hd = np.array(r["head"])
        _, zs, _ = target(ctx)
        tilt = np.degrees(np.arccos(np.clip(A[w3] @ (-zs), -1, 1)))
        print(f"K13F RESULT {ph}: {t[w3][0]:.2f}-{t[w3][-1]:.2f} s ({t[w3][-1] - t[w3][0]:.2f} s) axial force true mean {fa[w3].mean():.2f} min {fa[w3].min():.2f} max {fa[w3].max():.2f} N "
              f"(share of frames >= {PUSH_N:.0f} N x 0.95: {100 * np.mean(fa[w3] >= 0.95 * PUSH_N):.0f} %); axis wobble vs mean max {wob.max():.2f} deg, vs start max {wob0.max():.2f} deg, tilt to target axis max {tilt.max():.2f}; "
              f"HAND push mean {np.array(r['hp'])[w3].mean():.2f} N (0.5 s means min {min(np.array(r['hp'])[w3][i:i + 30].mean() for i in range(0, max(1, w3.sum() - 29), 15)):.2f}); depth min {np.array(r['dep'])[w3].min():.2f} max {np.array(r['dep'])[w3].max():.2f} mm; "
              f"tip drift max {1e3 * drift.max():.2f} mm; head turned {hd[-1] - hd[0]:.1f} deg; tool roll {r['roll'][-1]:.1f} deg; in-hand slip max {max(r['slip']):.2f} deg; lateral force max {np.array(r['fl'])[w3].max():.2f} N", flush=True)
        if ph in ("hold", "turn"):
            F = PW.digit_forces(ctx, R, D)
            print("K13F grip", {k: round(v) for k, v in F.items()}, "margins", {k: round(float(v), 1) for k, v in S["tf"].joint_margins(ctx).items() if "thumb" in k or "wrist" in k or "pron" in k}, flush=True)


def track(ctx):
    """cab: obs-side screw-vs-knob turn (accumulated, + = tighter) and tool roll; bench read-back of the true thread angle. Stall detector for `tight`."""
    Rs = np.asarray(ctx.scene.obj("cab_knob_screw").R, float); Rk = np.asarray(ctx.scene.obj("cab_knob").R, float)
    Rr = Rk.T @ Rs
    a = math.degrees(math.atan2(Rr[1, 0], Rr[0, 0]))
    if "sk_prev" in S:
        S["sk_acc"] = S.get("sk_acc", 0.0) + ((a - S["sk_prev"] + 180) % 360 - 180)
    S["sk_prev"] = a
    _, Ro = tool(ctx)
    if "tr_prev" in S:
        S["tr_acc"] = S.get("tr_acc", 0.0) + math.degrees(math.atan2(float(np.cross(S["tr_prev"][:, 0], Ro[:, 0]) @ Ro[:, 2]), float(S["tr_prev"][:, 0] @ Ro[:, 0])))
    S["tr_prev"] = Ro.copy()
    S.setdefault("hist", []).append((ctx.t, S.get("sk_acc", 0.0), S.get("tr_acc", 0.0)))
    S["door"] = math.degrees(float(ctx.obs["extra"].get("cab_door_q", 0.0)))   # obs (no env read-back)


def tight(ctx):
    """Obs-side stall: over the last 0.5 s the tool rolled > 8 deg tighter while the screw followed < 1.5 deg (after the first 25 deg of a stroke: slot clearance)."""
    if ctx.blackboard.get("k13f_tight"):
        return True
    if abs(S.get("sk_acc", 0.0)) >= knob("STOP_TURN", 1e9):     # obs-side turn count reached (phi0 from the scene constants - ~29 deg): stop before the seat ramp
        ctx.blackboard["k13f_tight"] = True
        print(f"K13F DONE (turn count) at t {ctx.t:.2f}: screw turned {S.get('sk_acc', 0):.1f} deg by obs; thread angle (true) {S.get('thread', 0):.1f} deg from the seat", flush=True)
        return True
    h = S.get("hist", [])
    if len(h) < 40 or "stroke_tr0" not in S:
        return False
    t1, s1, r1 = h[-1]; t0, s0, r0 = h[-31]
    if abs(r1 - S["stroke_tr0"]) > 25.0 and abs(r1 - r0) > 8.0 and abs(s1 - s0) < 1.5:
        if abs(S.get("sk_acc", 0.0)) < knob("TIGHT_MIN", 0.0):     # a stall far from the expected seat = a missed landing / cam-out: end this stroke only
            print(f"K13F MISS (stall) at t {ctx.t:.2f}: screw turned {S.get('sk_acc', 0):.1f} deg by obs; next cycle re-lands", flush=True)
            S.pop("stroke_tr0", None)
            return True
        ctx.blackboard["k13f_tight"] = True
        print(f"K13F TIGHT (stall) at t {ctx.t:.2f}: screw turned {S.get('sk_acc', 0):.1f} deg by obs; thread angle (true) {S.get('thread', 0):.1f} deg from the seat", flush=True)
        return True
    return False


class Phase(Skill):
    def __init__(self, ph):
        self.name, self.claims, self.ph = f"phase_{ph}", (), ph

    def start(self, ctx):
        self.t_expected_end = ctx.t + 0.1

    def step(self, ctx):
        ctx.blackboard["k13f_phase"] = self.ph
        if self.ph and self.ph.startswith("turn"):
            S["stroke_tr0"] = S.get("tr_acc", 0.0)
            print(f"K13F {self.ph} starts t {ctx.t:.2f}: thread {S.get('thread', 0):.1f} deg from the seat, screw turned (obs) {S.get('sk_acc', 0):.1f}, door {S.get('door', 0):.1f}", flush=True)
        return Status.DONE



def turn_knots(ctx):
    P, Rt = tool(ctx)
    S["ih"] = CW.in_hand(ctx, R, D)
    AP.push_gate(ctx, R, None, P, Rt[:, 2], PUSH_N, label="turn start")
    n = max(1, int(round(abs(TURNB) / 5.0)))
    top, zs, _ = target(ctx)
    Pb = P if not int(knob("ONAXIS", 1)) else top - float((top - P) @ zs) * zs      # pivot on the target axis at the current depth
    ctx.blackboard["np_tk"] = True    # the stroke knots' IK (TURN_ELOW_PH "tk" in ck_ku._chain)
    try:
        return B0._chain(ctx, [held_goal(ctx, Pb, rax(-zs, TURNB * i / n) @ B0._align(Rt, -zs)) for i in range(1, n + 1)])
    finally:
        ctx.blackboard["np_tk"] = False


def _skr(i):
    """skip_if for R_rel<i>: True once the screw is tight AND i is past the stroke that seated it (that stroke's
    release still runs; the old plan re-ran a 0.4 s release for every skipped stroke: a 3.3 s frozen arm)."""
    import re

    def f(c):
        if not c.blackboard.get("k13f_tight"):
            return False
        ph = c.blackboard.setdefault("np_tight_ph", str(c.blackboard.get("k13f_phase") or ""))
        m = re.search(r"(\d+)$", ph)
        return bool(m) and i > int(m.group(1))
    return f


def jp(name, which, T, after, **kw):
    return SP.Raw(Step(name, FH.JointPath(R, lambda c: B0._chain(c, _goals(c, which)), T=T, stiff={"R_arm": 1.0}, hold_s=0.3, name=name, claims=ARM), lane=R, after=after, **kw))


def stages(info, ctx):
    floors = dict(PW.FLOORS)

    def grasp(c):
        f = B0.fist(c)
        return f["g"], f["tf"].wrist_for(f["X"], f["p0"], f["Rg"])
    pick = PW.pick_steps(R, D, grasp, key="pw", prefix="R_pw", allow=("drawer_drawer_ins_*",), floors=floors, stiff=knob("STIFF", 1.5), ceil=knob("CEIL", 2.5), servo_kw=dict(log_every=1.0))
    others = OTH
    akw = dict(tool=D, others=others, stiff={"R_arm": 1.0}, claims=ARM, ki=knob("KI", 4.0), ff_gain=knob("FFG", 1.5), sense=knob("SENSE", "contact"), contact_N=knob("CONTACT_N", 0.3))
    steps = [SP.Raw(Step("tmon", B0.TMon(), lane="mon0")), SP.Raw(Step("mon", Mon(), lane="mon")), *pick,
             SP.Raw(Step("wait_ready", B0.WaitReady(), lane="flag", after="R_pw_close")),
             SP.Move("R_lift", R, goals=B0.lift_goals, held=D, allow=("driver*", "drawer_drawer_ins_*"), T=1.6, after="wait_ready", step_kw=dict(claims=ARM, hold_s=0.3))]
    last = "R_lift"
    if DRV:
        steps.append(SP.Raw(Step("R_pre", FH.JointPath(R, lambda c: B0._chain(c, B0._turn_goals(c, 0.0, knob("TPRE", -70.0))), T=1.5, stiff={"R_arm": 1.0}, hold_s=0.3, name="R_pre", claims=ARM), lane=R, after=last)))
        last = "R_pre"
    steps += [jp("R_present", "present", 1.5, last), jp("R_corr1", "corr1", 0.6, "R_present"), jp("R_corr2", "corr2", 0.5, "R_corr1"), jp("R_corr3", "corr3", 0.6, "R_corr2"), jp("R_corr4", "corr4", 0.4, "R_corr3"), jp("R_corr5", "corr5", 0.4, "R_corr4"),
              jp("R_land", "land", knob("T_LAND", 1.5), "R_corr5", until=landed),
              SP.Raw(Step("ph_hold", Phase("hold"), lane="flag", after="R_land")),
              SP.Raw(Step("R_push", AP.AxialPush(R, None, T_HOLD + 0.8, target=AIM * PUSH_N, ramp_s=knob("RAMP", 0.7), hold_s=0.0, name="R_push", **akw), lane=R, after="R_land"))]
    last = "R_push"
    if CABT:
        tkw = {**akw, "ki": knob("KI_TURN", 0.0)}
        sk = lambda c: bool(c.blackboard.get("k13f_tight"))  # noqa: E731
        steps.insert(2, SP.Raw(Step("knobhold", (KnobPress() if os.environ.get("KFIX") == "3" else KnobFix()) if os.environ.get("KFIX") else B0.KnobHold(), lane="mon2", after="R_lift")))
        for i in range(1, CYCLES + 1):
            steps += [SP.Raw(Step(f"ph_turn{i}", Phase(f"turn{i}"), lane="flag", after=last, skip_if=sk)),
                      SP.Raw(Step(f"R_turn{i}", AP.AxialPush(R, turn_knots, T_TURN, target=knob("TURN_N", AIM * PUSH_N), ramp_s=0.3, hold_s=0.2, name=f"R_turn{i}", **tkw), lane=R, after=last, until=tight, skip_if=sk)),
                      SP.Raw(Step(f"ph_rel{i}", Phase(f"rel{i}"), lane="flag", after=f"R_turn{i}")),
                      SP.Raw(Step(f"R_rel{i}", AP.release(R, 0.4, tool=D, others=others, stiff={"R_arm": 1.0}, claims=ARM, name=f"R_rel{i}"), lane=R, after=f"R_turn{i}",
                                  **({"skip_if": _skr(i)} if int(knob("RELSKIP", 0)) else {})))]   # opt-in RELSKIP: no re-release after the stroke that seated the screw
            last = f"R_rel{i}"
            if i < CYCLES:
                steps += [jp(f"R_back{i}", "back", knob("T_BACK", 1.8), last, skip_if=sk), jp(f"R_corrA{i}", "corr4", knob("T_CORR", 0.4), f"R_back{i}", skip_if=sk), jp(f"R_corrB{i}", "corr5", knob("T_CORR", 0.4), f"R_corrA{i}", skip_if=sk)]
                cl = f"R_corrB{i}"
                for j in range(int(knob("NCORR_X", 0))):       # extra closed-loop passes at the standoff after the back roll
                    steps += [jp(f"R_corrX{i}_{j}", "corr5", knob("T_CORR", 0.4), cl, skip_if=sk)]; cl = f"R_corrX{i}_{j}"
                steps += [jp(f"R_land{i}", "land", knob("T_LAND", 1.5), cl, until=landed, skip_if=sk),
                          SP.Raw(Step(f"R_push{i}", AP.AxialPush(R, None, knob("T_REPUSH", 0.9), target=AIM * PUSH_N, ramp_s=0.5, hold_s=0.0, name=f"R_push{i}", **akw), lane=R, after=f"R_land{i}", skip_if=sk))]
                last = f"R_push{i}"
        steps += [SP.Raw(Step("ph_end", Phase(None), lane="flag", after=last))]
        return [SP.Stage("bench", steps, exit=B0.held_ok)]
    if DRV and TURNB:
        steps += [SP.Raw(Step("ph_turn", Phase("turn"), lane="flag", after="R_push")),
                  SP.Raw(Step("R_turn", AP.AxialPush(R, turn_knots, T_TURN, target=knob("TURN_N", AIM * PUSH_N), ramp_s=0.3, hold_s=0.3, name="R_turn", **{**akw, "ki": knob("KI_TURN", 0.0)}), lane=R, after="R_push"))]
        last = "R_turn"
    steps += [SP.Raw(Step("ph_rel", Phase("release"), lane="flag", after=last)),
              SP.Raw(Step("R_rel", AP.release(R, 0.6, tool=D, others=others, stiff={"R_arm": 1.0}, claims=ARM), lane=R, after=last)),
              SP.Raw(Step("ph_end", Phase(None), lane="flag", after="R_rel"))]
    return [SP.Stage("bench", steps, exit=B0.held_ok)]


class KnobFix(Skill):
    """Bench stand-in: weld the knob to the door at its current pose (an ideal L-hand hold, flat or as it droops)."""
    def __init__(self):
        self.name, self.claims = "knobfix", ()

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6
        m, d = BS.ENV.model, BS.ENV.data
        e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "s11kz_knobfix")
        b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
        R1 = d.xmat[b1].reshape(3, 3)
        q1i = np.zeros(4); mujoco.mju_negQuat(q1i, d.xquat[b1]); rq = np.zeros(4); mujoco.mju_mulQuat(rq, q1i, d.xquat[b2])
        m.eq_data[e, 0:3] = 0.0; m.eq_data[e, 3:6] = R1.T @ (d.xpos[b2] - d.xpos[b1]); m.eq_data[e, 6:10] = rq; m.eq_data[e, 10] = float(os.environ.get("KTS", "1"))
        d.eq_active[e] = 1
        self.e, self.b2, self.p0 = e, b2, d.xpos[b2].copy()
        print(f"S11KZ knobfix on at t {ctx.t:.2f}", flush=True)

    def step(self, ctx):
        d = BS.ENV.data
        if int(ctx.t * 2) != getattr(self, "_l", -1) and int(ctx.t) % 5 == 0:
            self._l = int(ctx.t * 2)
            print(f"S11KZ knob drift {np.linalg.norm(d.xpos[self.b2] - self.p0) * 1000:.2f} mm t {ctx.t:.1f}", flush=True)
        return Status.RUNNING


class KnobPress(Skill):
    """Bench stand-in for an L palm pressing the knob toward the door: a constant force KP N along the knob's +z (no torque, no damping)."""
    def __init__(self):
        self.name, self.claims = "knobpress", ()

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6
        self.b = mujoco.mj_name2id(BS.ENV.model, mujoco.mjtObj.mjOBJ_BODY, "cab_knob")
        print(f"S11KZ knobpress {knob('KP', 10.0)} N on at t {ctx.t:.2f}", flush=True)

    def step(self, ctx):
        d = BS.ENV.data
        d.xfrc_applied[self.b, :3] = knob("KP", 10.0) * d.xmat[self.b].reshape(3, 3)[:, 2]
        d.xfrc_applied[self.b, 3:] = 0.0
        return Status.RUNNING


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))
