"""trim_leaves v6 reference plan, 2026-12-10 (official 85.66, E1-E6; previous version 85.61) (take, THREE two-hand snips bottom-first (leaf_0, leaf_1, leaf_2; blade elevation pinned to 15 deg),
the R hand parked clear of the L forearm before the top leaf (R_park2), clippings aside, lay-back on the tray, homes).
Built on the v5 plan / a dev plan (loop take, gates), the leaf pinch (_lib/flappinch.py) and tip servo (_lib/tooltip.py) and
the scissor hold (_lib/scissorhold.py: wedge family, OpenHold). The benched knobs are pinned below (PINNED); NCUT=3 enables the unsolved
3-leaf chain (the second open after a snip loses the tool). No glue, no assist."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _lib import stageplan as SP, finehand as FH, loopgrip as LG, pickplace as PP, flappinch as FP, tooltip as TT, padpinch as PD  # noqa: E402
from hoigenbench.skills import motion as MO  # noqa: E402
from _lib.knobs import knob as _knob  # noqa: E402

# 2026-12-10: the benched configuration pinned as defaults (HGB_KNOBS / env still override): the gate knobs, the leaf pinch,
# the scissor hold (wedge family after the lift, digits sloping down 0.2, one open per snip, OpenHold, snip gated on the target's arrival).
PINNED = {"TH_HOLD": -12, "LCLR": 0.012, "PRON_W": 0.003, "PRON_OK": 62, "NUPS": "-0.2", "DYS": "-40,-20,0,20,40", "ELS": "15", "PIN_X": 0.85,
          "PET": 0.06, "DROOP": 35, "NCUT": 3, "LAY": 1, "Q_CUT": 22, "LEAVES": "leaf_0,leaf_1,leaf_2", "PIN_E": 0.012, "MON_DT": 1.0, "LPHIS": "260,255,265,250,270,245",
          "SUPG": 1, "SEATK": 1, "OPENHOLD": 1, "Q_HOLD": 23, "T_ASIDE": 0.9, "T_OUT": 0.5,
          # 2026-12-10 (motion-quality bar; exact-resume trials): rhythm IK after the first leaf, elbow-down lay-back,
          # withdraw back toward the body, rhythm in the R homing via, R approach overlapped with L's pinch on leaves 1-2
          "RHY_T": 20, "RHY_C": 14, "T_BACK": 1.6, "LAY_JC": 30, "LAY_ABD": 25, "HOME_RHY": 1, "HOLD_OPEN": 0.1, "T_HOME_R": 1.6,
          "OUT_DY": -0.06, "OUT_DZ": 0.01,   # an earlier version had "OVL_LEAVES": "leaf_1,leaf_2"
          # 2026-12-10 (stop-go; trials): R approach overlapped with L's pinch on every leaf, jaws opened at the
          # stand-off and the tip servo started while L finishes its pinch, R's approach released from L_up's start, a ready move of R (toward the body)
          # in parallel with L's aside / up before leaf_1, slower leaf_2 park
          "OVL_LEAVES": "leaf_0,leaf_1,leaf_2", "T_APPR_O0": 3.2, "JOPEN_EARLY": 1, "APPR_HOLD": 0, "TIP_EARLY": 1, "PARK_LEAVES": "leaf_1,leaf_2",
          "PARK_PAR1": 2, "T_RET0": 0.8, "T_PARK1": 1.6, "RW_DLY1": 1.4, "T_APPR_O1": 3.2, "PARK_D1": "0.06,-0.04,-0.04", "T_PARK2": 1.5, "RW_DLY2": 0.6, "T_APPR_O2": 3.2,
          "RHY_T": 15,   # rhythm from 15 s (the leaf_1 ready move starts before 20 s; a dev run had clav > 20 for 10 s)
          # 2026-12-10 (R SUPINATION 50-67 for 33 s in a trial): signed cut-attitude cap (supination <= 50,
          # SUP_OK) instead of |pron| vs 62, and a one-sided comfort barrier on the R forearm beyond 40 deg supination in the R knot IK from 6.3 s
          "SUP_OK": 50, "SUPC_W": 0.01,
          # 2026-12-10 (supination; exact-resume trials): leaf_2's tip servo keeps the tool's own
          # attitude (no 13-14 deg blade square-up turn, ROTF2 0) on a shorter leg (stand-off SAFE2 1.5 cm instead of 7), scapulohumeral rhythm with the
          # forearm barrier (no leaf_0 shrug), L's aside starts 0.1 s after the jaws shut (the clipping comes away within the rubric's 1 s), and a lower
          # rhythm offset in the R homing via (clavicle <= 20)
          "SUPC_RHY": 1, "ROTF2": 0.0, "SAFE2": 0.015, "ASIDE_SHUT": 1, "ASIDE_DLY": 0.1, "RHY_C_HOME": 8,
          "DYS2": "30"}   # leaf_2 cut attitude yawed 30 deg (dyaw 20 put R wrist extension at 60-65 for 4 s)


def knob(name, default, **kw):
    if name in PINNED:
        default = str(PINNED[name]) if isinstance(default, str) else type(default)(PINNED[name])
    return _knob(name, default, **kw)
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
from hoigenbench.skills.reach import commanded  # noqa: E402

R, L, TOOL = "R", "L", dict(name="scissors")
P, S = {}, {}
TH_HOLD = knob("TH_HOLD", -6.0)
LIFT = knob("LIFT", 0.06)
RATE = knob("RATE", 60.0)
LEAVES = [s for s in str(knob("LEAVES", "leaf_2,leaf_1,leaf_0")).split(",") if s]
CUT_D, CUT_R, BACK = knob("CUT_D", 0.014), knob("CUT_R", 0.028), knob("BACK", 0.04)
SIGNS = [int(v) for v in str(knob("SIGNS", "1,-1")).split(",")]
GATE = int(knob("GATE", 0))
WC = knob("WC", 0.0)                       # range-centering weight for the cut / approach / adv solves (0 = the baked take)
DROOP = math.radians(knob("DROOP", 35.0))


def log(*a):
    print("S11LL", *a, flush=True)


def prep(ctx):
    if not P:
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        P.update(LG.prepare(k, R, TOOL, x0=LG.X0_R, rest=("tray*",)))
        k.sync(ctx.obs["mj_qpos"])
        log(f"prepare: grip cost {P['G']['info']['cost']:.2f} rest clr {P['G']['rest_clr'] * 1000:.1f} mm")
    return P


SUP_KEYS = ("index_mcp_abd", "index_mcp_flex", "index_pip_flex")


def fam_s(ctx):
    """The stroke family with the index WEDGED in its loop (plan-time pitch-play scan, sup_<tag>.pkl offsets per knot)."""
    if "fam_s" not in S and int(knob("SUP_LIB", 1)):          # the library path (_lib/scissorhold.py); SUP_LIB=0: the dev pickles
        from _lib import scissorhold as SH
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        S["fam_s"], _ = SH.wedge_family(k, R, prep(ctx)["tool"], prep(ctx)["fam"], gain=knob("SUP_GAIN", 1.0))
        k.sync(ctx.obs["mj_qpos"])
    if "fam_s" not in S:
        import pickle
        sup = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sup_%s.pkl" % knob("SUP_TAG", "b")), "rb"))
        skip = [float(v) for v in str(knob("SUP_SKIP", "8")).split(",") if v]
        ks = [k for k in sorted(sup) if k not in skip]
        out = {}
        for th, g in prep(ctx)["fam"].items():
            lo = max([k for k in ks if k <= th], default=ks[0]); hi = min([k for k in ks if k >= th], default=ks[-1])
            u = 0.0 if hi == lo else (th - lo) / (hi - lo)
            dl = sup[lo].get("dq") or dict(zip(SUP_KEYS, sup[lo]["x"])); dh = sup[hi].get("dq") or dict(zip(SUP_KEYS, sup[hi]["x"]))
            g2 = dict(g); q = dict(g["q"])
            for kk in dl:
                q[kk] = q[kk] + ((1 - u) * float(dl[kk]) + u * float(dh[kk])) * knob("SUP_GAIN", 1.0)
            g2["q"] = q; out[th] = g2
        S["fam_s"] = out
    return S["fam_s"]


def fam_(ctx):
    return fam_s(ctx) if ctx.blackboard.get("k13n_seated") else prep(ctx)["fam"]


def sup_dq(ctx, th):
    """Wedge offsets {joint: rad} at a commanded pivot angle (linear between the family's knots)."""
    f0, f1 = prep(ctx)["fam"], fam_s(ctx)
    ks = sorted(f0); th = min(max(th, ks[0]), ks[-1])
    for a_, b_ in zip(ks[:-1], ks[1:]):
        if a_ <= th <= b_:
            u = (th - a_) / (b_ - a_)
            return {k: ((1 - u) * (f1[a_]["q"][k] - f0[a_]["q"][k]) + u * (f1[b_]["q"][k] - f0[b_]["q"][k])) / max(1e-6, knob("SUP_GAIN", 1.0)) for k in f0[a_]["q"]}
    return {}


class OpenHold(Skill):
    """Keep the jaws OPEN at q_goal (measured hinge angle) while the arm places them: the loop play lets the free half swing shut
    under gravity / a touch; the commanded pivot angle is servoed on the measured one. Writes its commanded angle to blackboard[key]."""

    def __init__(self, side, tool, fam, q_goal, until, key="lg_strokes_th", gain=3.0, name="open_hold", timeout_s=30.0):
        self.side, self.tool, self.fam, self.q_goal, self.until, self.key, self.gain = side, tool, fam, float(q_goal), until, key, float(gain)
        self.name, self.claims, self.timeout_s = name, (f"{side}_hand",), timeout_s

    def start(self, ctx):
        if callable(self.fam):
            self.fam = self.fam(ctx)
        self.th = float(ctx.blackboard.get(self.key, 24.0)); self.t_pr = ctx.t

    def step(self, ctx):
        from hoigenbench.skills.reach import write
        q = LG.hinge_deg(ctx, self.tool); ks = sorted(self.fam)
        self.th = float(np.clip(self.th + self.gain * (self.q_goal - q) * ctx.dt, ks[0], ks[-1]))
        ctx.blackboard[self.key] = self.th
        write(ctx, LG.full_q(self.side, LG.hand_at(self.fam, self.th)))
        if ctx.t - self.t_pr >= 0.5:
            self.t_pr = ctx.t; log(f"openhold t {ctx.t:.2f} q {q:.1f} th {self.th:.0f}")
        return Status.DONE if self.until(ctx) else Status.RUNNING


from _lib import scissorhold as _SH  # noqa: E402
OpenHold = _SH.OpenHold               # the library version (same behaviour as the dev class above)


class HeldStroke(LG.Stroke):
    """LG.Stroke with the wedge offsets and a servo on the MEASURED in-hand pitch about the loop axis: pitch error -> the split between
    the index wedge (pushes the tool to -pitch) and the thumb wedge (pushes it to +pitch)."""

    def start(self, ctx):
        self.fam = prep(ctx)["fam"]
        super().start(ctx)
        bb = ctx.blackboard
        if "k13n_Rref" not in bb:
            bb["k13n_Rref"] = LG.in_hand(ctx, self.side, self.tool)[1]
        self.u = float(bb.get("k13n_u", 0.0)); self.t_pr = ctx.t

    def pitch(self, ctx):
        Rr = ctx.blackboard["k13n_Rref"].T @ LG.in_hand(ctx, self.side, self.tool)[1]
        return math.degrees(LG._log(Rr)[1])

    def _write(self, ctx):
        from hoigenbench.skills.reach import write
        e = self.pitch(ctx); um = knob("SV_UM", 0.6)
        self.u = float(np.clip(self.u + knob("SV_KI", 0.03) * e * ctx.dt, -um, um)); a_ = float(np.clip(self.u + knob("SV_KP", 0.02) * e, -um, um))
        ctx.blackboard["k13n_u"] = self.u
        q = dict(LG.hand_at(self.fam, self.th)); g0 = knob("SUP_GAIN", 1.0)
        for k, v in sup_dq(ctx, self.th).items():
            q[k] = q[k] + v * (g0 + a_ if k.startswith("index") else g0 - a_)
        write(ctx, LG.full_q(self.side, q))
        if ctx.t - self.t_pr >= 0.5:
            self.t_pr = ctx.t; log(f"held t {ctx.t:.2f} th {self.th:.0f} q {LG.hinge_deg(ctx, self.tool):.1f} pitch {e:.1f} u {self.u:.2f}")


def hq(q):
    return LG.full_q(R, q)


def hold_q(ctx):
    return hq(LG.hand_at(fam_(ctx), TH_HOLD))


def hold_q_s(ctx):
    return hq(LG.hand_at(fam_s(ctx), TH_HOLD))


def rax(u, d):
    u = np.asarray(u, float) / np.linalg.norm(u); a = math.radians(d)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def slerp(R0, R1, u):
    return R0 @ LG._rotvec(u * LG._log(R0.T @ R1))


def _keep(k, obj):
    """Keep a reference to a skill object (S[k]) for a trigger on its live state."""
    S[k] = obj
    return obj


def _shut_since(ctx, j):
    """Opt-in ASIDE_SHUT: s since snip j's jaws reached shut (-1 if not yet / off). L's aside then starts on the shut, not after the
    squeeze dwell + the step's end (a dev run: leaf_1 came away 1.8 s after the stroke; the rubric's off window is 1 s)."""
    if not int(knob("ASIDE_SHUT", 0)):
        return -1.0
    o = S.get(f"stroke{j}")
    ts = getattr(o, "cur", {}).get("t_shut") if o is not None else None
    return -1.0 if ts is None else ctx.t - ts


def safe_k(leaf):
    """Per-leaf stand-off SAFE<j> (default SAFE): a shorter servo leg (the barrier-protected approach chain goes nearer)."""
    return knob("SAFE" + str(leaf)[-1], knob("SAFE", 0.07))


def supn(servo):
    """Null-space posture term for a ToolTipServo (opt-in SUPN): after each of its Jacobian ticks, while the R forearm
    is supinated beyond SUPC_Z deg, pronate the commanded forearm by up to SUPN_R deg/s and restore the commanded wrist pose with
    one Jacobian step on the other arm joints (the elbow swivel takes it up). The servo's own step is pure DLS (no posture term),
    so the forearm otherwise drifts with the moving target (a dev run: sup 66.6 in the leaf_2 servo)."""
    if not int(knob("SUPN", 0)):
        return servo
    from hoigenbench.skills.kin import rotvec as _rv
    from hoigenbench.skills.reach import write as _wr
    ost = servo.start

    st_ = {}

    def start(ctx):
        r0 = ost(ctx)
        arm = servo.arm
        og = arm.go

        def go(ctx, p, Rm, correct=True):
            r = og(ctx, p, Rm, correct)
            if int(knob("SUPN", 0)) == 2 and (not str(knob("SUPN_KEYS", "")) or servo.key in str(knob("SUPN_KEYS", "")).split(",")):       # comfort re-solve of the commanded wrist pose every SUPN_K ticks, blended in by SUPN_B
                st_["n"] = st_.get("n", 0) + 1
                if st_["n"] % int(knob("SUPN_K", 5)) == 0 and arm.qc.get(f"{arm.side}_forearm_pron", 0.0) < -math.radians(knob("SUPN_TRIG", knob("SUPC_Z", 40.0))) \
                        and ctx.blackboard.get(servo.key + "_err_mm", 99.0) > knob("SUPN_ERR", 0.0):
                    pc, Rc = arm.cmd_pose(ctx)
                    if "ko" not in st_:
                        st_["ko"] = FH.keep_outs(ctx, arm.side, table=True)
                    h_ = commanded(ctx, FH.hand_names(ctx.info, arm.side))
                    cf = {"joints": ("forearm_pron", "wrist_dev", "wrist_flex"), "w": {"forearm_pron": knob("SUPN_WP", 0.01), "wrist_dev": knob("SUPN_WD", 0.003), "wrist_flex": knob("SUPN_WF", 0.0)},
                          "zone_deg": {"forearm_pron": (-knob("SUPC_Z", 40.0), 90.0)}}
                    sol = FH.solve(ctx, arm.side, Pose(pc, Rc), h_, st_["ko"], seed=dict(arm.qc), iters=100, restarts=False, margin_deg=5.0, comfort=cf)
                    if float(sol.pos_err_true_m) < knob("SUPN_POS", 0.002) and math.degrees(float(sol.rot_err_true_rad)) < knob("SUPN_ROT", 1.0):
                        qs = FH.arm_q(sol, arm.side, h_)
                        b_ = knob("SUPN_B", 0.3)
                        for n_ in arm.names:
                            if n_ in qs:
                                arm.qc[n_] += b_ * (qs[n_] - arm.qc[n_])
                        ctx.kin.sync(ctx.obs["mj_qpos"])
                        _wr(ctx, arm.qc)
                return r
            if int(knob("SUPN", 0)) != 1:
                return r
            pj = f"{arm.side}_forearm_pron"
            z = -math.radians(knob("SUPC_Z", 40.0))
            if pj in arm.qc and arm.qc[pj] < z:
                pc0, Rc0 = arm.cmd_pose(ctx)
                arm.qc[pj] += min(z - arm.qc[pj], math.radians(knob("SUPN_R", 10.0)) * ctx.dt)
                pc1, Rc1 = arm.cmd_pose(ctx)
                oth = [n for n in arm.names if n != pj]
                dq = ctx.kin.jacobian_step(arm.side, pc0 - pc1, _rv(Rc0 @ Rc1.T), joints=oth, w_rot=1.0)
                for n_, v in dq.items():
                    arm.qc[n_] += float(np.clip(v, -arm.dq_max, arm.dq_max))
                ctx.kin.sync(ctx.obs["mj_qpos"])
                _wr(ctx, arm.qc)
            return r
        arm.go = go
        return r0
    servo.start = start
    return servo


def supc(tag=None):
    """Comfort barrier on the R forearm only: zero above -SUPC_Z deg (supination side), rising to the range end (kin COMFORT, Morrey 50).
    Opt-in (SUPC_WF > 0, chain tags in SUPC_WF_TAGS): the same one-sided barrier on R wrist EXTENSION beyond SUPC_WFZ deg (a dev run: the forearm
    barrier pushed leaf_2's approach into wrist extension 60-65 for 4 s)."""
    c = {"joints": ("forearm_pron",), "w": {"forearm_pron": knob("SUPC_W", 0.0)}, "zone_deg": {"forearm_pron": (-knob("SUPC_Z", 40.0), 90.0)}}
    if knob("SUPC_WF", 0.0) > 0 and tag is not None and tag in str(knob("SUPC_WF_TAGS", "approach leaf_2")).split(","):
        c = {"joints": ("forearm_pron", "wrist_flex"), "w": {**c["w"], "wrist_flex": knob("SUPC_WF", 0.0)},
             "zone_deg": {**c["zone_deg"], "wrist_flex": (-knob("SUPC_WFZ", 50.0), 90.0)}}
    return c


def chain(ctx, side, poses, hqs, tag, ko=None, wc=0.0):
    names = FH.arm_names(ctx.info, side)
    q = commanded(ctx, names)
    ko = ko or FH.keep_outs(ctx, side, table=True, finger_table_m=0.0)
    out = []
    for Pz, h in zip(poses, hqs):
        xk = {}
        if ctx.t >= knob("RHY_T", 1e9):        # scapulohumeral rhythm (+ joint comfort) in the knot IK from RHY_T on (a dev run: R clav_elev 25-34 deg from 26 s)
            xk["rhythm"] = {"c_deg": knob("RHY_C_LAY", knob("RHY_C", 4.0)) if tag in ("back", "down", "withdraw") else knob("RHY_C", 4.0)}
            if int(knob("RHY_COMF", 0)):
                xk["comfort"] = True
        if side == R and knob("SUPC_W", 0.0) > 0 and ctx.t >= knob("SUPC_T", 6.3) and tag not in tuple(str(knob("SUPC_SKIP", "")).split(",")):
            xk["comfort"] = supc(tag)        # R forearm kept out of deep supination (one-sided barrier beyond SUPC_Z) in the knot IK
            if int(knob("SUPC_RHY", 0)) and "rhythm" not in xk:     # a dev run bought the forearm with a shrug before RHY_T (clav 36 at 8-15.7 s)
                xk["rhythm"] = {"c_deg": knob("RHY_C", 4.0)}
            if knob("SUPC_JC", 0.0) > 0:
                xk["joint_cost"] = {"clav_elev": knob("SUPC_JC", 0.0), "clav_prot": knob("SUPC_JC", 0.0)}
            if int(knob("SUPC_TICK", 0)):    # the same barrier (R joint only) in the per-tick solves (servo / tracking), via the plan's solve defaults
                ctx.kin.solve_defaults["comfort"] = {"joints": ("R_forearm_pron",), "w": {"R_forearm_pron": knob("SUPC_WT", knob("SUPC_W", 0.0))},
                                                     "zone_deg": {"R_forearm_pron": (-knob("SUPC_Z", 40.0), 90.0)}, "tick": True}
        if tag in ("back", "down", "withdraw") and knob("LAY_JC", 0.0) > 0:   # elbow kept down in the lay-back (a dev run: elbow at shoulder height 1.75 + 1.77 s)
            xk["q_nom"] = {f"{side}_shoulder_abd": math.radians(knob("LAY_ABD", 15.0))}
            xk["joint_cost"] = {"shoulder_abd": knob("LAY_JC", 0.0)}
        s1 = FH.solve(ctx, side, Pz, h, ko, seed=q, iters=100, restarts=False, margin_deg=5.0, w_center=wc, **xk)
        if float(s1.pos_err_true_m) > 0.001:
            s2 = FH.solve(ctx, side, Pz, h, ko, seed=q, iters=150, restarts=True, margin_deg=5.0, w_center=wc, **xk)
            if float(s2.pos_err_true_m) < float(s1.pos_err_true_m):
                s1 = s2
        q = FH.arm_q(s1, side, h); out.append((q, s1))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    jj = lambda n: [round(math.degrees(q[n])) for q, _ in out]  # noqa: E731
    sd = side
    log(f"chain {tag} err_mm", [round(float(s.pos_err_true_m) * 1e3, 1) for _, s in out], "rot_deg",
        [round(math.degrees(float(s.rot_err_true_rad)), 1) for _, s in out], "pron", jj(f"{sd}_forearm_pron"), "wflex",
        jj(f"{sd}_wrist_flex"), "wdev", jj(f"{sd}_wrist_dev"), "elbow", jj(f"{sd}_elbow_flex"))
    S.setdefault("ik", []).append((tag, max(float(s.pos_err_true_m) for _, s in out)))
    keys = list(out[0][0])
    return [{k: q[k] for k in keys} for q, _ in out]


# ---------------- R: take (bench) ----------------
def tool0(ctx):
    if "p0" not in S:
        S["p0"], S["R0"] = LG.tool_pose_now(ctx, TOOL)
    return S["p0"], S["R0"]


def pre_goals(ctx):
    p, Rt = tool0(ctx)
    return [LG.wrist_pose(prep(ctx)["ins"][-1][1], p, Rt, lam=0.03)]


def pre_ins_goals(ctx):
    """M5: one planned path through the pre pose AND the insert knots (no stop at the pre pose)."""
    p, Rt = tool0(ctx)
    seq = list(reversed(prep(ctx)["ins"]))
    k = int(knob("M5_SKIP", 1))
    return [LG.wrist_pose(prep(ctx)["ins"][-1][1], p, Rt, lam=0.03)] + [LG.wrist_pose(g, p, Rt) for _, g in seq[::k]] + ([] if (len(seq) - 1) % k == 0 else [LG.wrist_pose(seq[-1][1], p, Rt)])


def pre_ins_hq(ctx):
    seq = list(reversed(prep(ctx)["ins"]))
    k = int(knob("M5_SKIP", 1))
    return [hq(prep(ctx)["ins"][-1][1]["q"])] + [hq(g["q"]) for _, g in seq[::k]] + ([] if (len(seq) - 1) % k == 0 else [hq(seq[-1][1]["q"])])


def ins_knots(ctx):
    p, Rt = tool0(ctx)
    seq = list(reversed(prep(ctx)["ins"]))
    kn = chain(ctx, R, [LG.wrist_pose(g, p, Rt) for _, g in seq], [hq(g["q"]) for _, g in seq], "insert")
    cl = LG.env_clearance(ctx, R, kn, ("tray*",))
    log("gate insert hand-tray mm", [round(c[0] * 1000, 1) for c in cl])
    return kn


def lift_knots(ctx):
    p, Rt = LG.tool_pose_now(ctx, TOOL)
    S["ih"] = LG.in_hand(ctx, R, TOOL)
    S["p_l"], S["R_l"] = p + np.array([0, 0, LIFT]), Rt
    h = hold_q(ctx)
    return chain(ctx, R, [LG.wrist_for(S["ih"], p + np.array([0, 0, 0.5 * LIFT]), Rt), LG.wrist_for(S["ih"], S["p_l"], Rt)],
                 [h, h], "lift")


# ---------------- geometry of a stalk ----------------
def stalk(ctx, leaf):
    """(node point, unit stalk axis) of the leaf; frozen once its snip has started (the frame falls with the clipping)."""
    fz = S.setdefault("frozen", {})
    if leaf in fz:
        return fz[leaf]
    p, Rl = leaf_frame(ctx, leaf)
    return p.copy(), Rl[:, 0].copy()


def leaf_frame(ctx, leaf):
    """The leaf's frame (gate: S['rot'][leaf] = deg turns it about the stem's axis, a synthetic azimuth)."""
    o = ctx.scene.obj(leaf)
    p, Rl = np.asarray(o.pos, float), np.asarray(o.R, float)
    d = S.get("rot", {}).get(leaf)
    if S.get("dz"):
        p = p + np.array([0.0, 0.0, S["dz"]])
    if d:
        st = np.asarray(ctx.scene.obj("plant").pos, float)
        Rz = rax([0, 0, 1], d)
        p = st + Rz @ (p - st); p[2] = float(o.pos[2]) + S.get("dz", 0.0); Rl = Rz @ Rl
    return p, Rl


def work_R(el, nup):
    n = np.array([-1.0, 0.0, nup]); n /= np.linalg.norm(n)
    e = math.radians(el)
    x = np.array([0.0, math.cos(e), math.sin(e)]); x = x - (x @ n) * n; x /= np.linalg.norm(x)
    return np.stack([x, np.cross(n, x), n], 1)


def jaw_point(ctx, r):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    m, d = k.m, k.d
    b, pt = m.body("scissors").id, m.body("scissors_part").id
    Rb, Rp = d.xmat[b].reshape(3, 3), d.xmat[pt].reshape(3, 3)
    xb, xp = np.array([1.0, 0, 0]), Rb.T @ Rp[:, 0]
    bis = xb + xp; bis /= np.linalg.norm(bis)
    return r * bis + np.array([0, 0, 0.002]), bis


def cut_R(ctx, leaf, verbose=False):
    """Blade plane square to the stalk: tool +z (digits) along s * stalk axis, the hand's natural scissors attitude
    (digits sloping up, blades el above level). Each candidate is scored on the whole in-plane approach (stand-off,
    backed-off, cut): IK error + hand clearance to the plant and every leaf >= CLR_MIN on all three knots."""
    key = ("Rc", leaf)
    if key in S:
        return S[key]
    c, ax = stalk(ctx, leaf)
    names = FH.arm_names(ctx.info, R)
    q0 = commanded(ctx, names)
    ko = FH.keep_outs(ctx, R, table=True)
    h = hold_q(ctx)
    ih = S.get("ih") or (P["G"]["p_h"], P["G"]["R_h"])
    pj = CUT_R * np.array([1.0, 0, 0]) + np.array([0, 0, 0.002])
    best = None
    PULL = {}
    if knob("PRON_PULLW", 0.0) > 0:                                   # opt-in IK pull of the R forearm rotation (elbow swivel) toward PRON_PULL deg
        PULL = {"q_cont": {"R_forearm_pron": math.radians(knob("PRON_PULL", -40.0))}, "w_cont": knob("PRON_PULLW", 0.0)}
    if knob("SUPC_W", 0.0) > 0:
        PULL = {"comfort": supc()}
    for sg in SIGNS:
        for el in [float(v) for v in str(knob("ELS", "30,15,45")).split(",")]:
            for nup in [float(v) for v in str(knob("NUPS", "0.25,0.45")).split(",")]:
                for dy in [float(v) for v in str(knob("DYS" + str(leaf)[-1], knob("DYS", "0,20,-20,40"))).split(",")]:   # opt-in per-leaf DYS<j>
                    Rw = work_R(el, nup)
                    yaw = math.atan2(sg * ax[1], sg * ax[0]) - math.atan2(Rw[1, 2], Rw[0, 2]) + math.radians(dy)
                    Rc = rax([0, 0, 1], math.degrees(yaw)) @ Rw
                    pt = c + CUT_D * ax - Rc @ pj
                    bw = Rc[:, 0]
                    q, err, kn = q0, 0.0, []
                    for off in (BACK + safe_k(leaf), BACK, 0.0):
                        sol = FH.solve(ctx, R, LG.wrist_for(ih, pt - off * bw, Rc), h, ko, seed=q, iters=100, restarts=False, margin_deg=5.0, w_center=WC, **PULL)
                        if float(sol.pos_err_true_m) > 0.002:
                            s2 = FH.solve(ctx, R, LG.wrist_for(ih, pt - off * bw, Rc), h, ko, seed=q, iters=120, restarts=True, margin_deg=5.0, w_center=WC, **PULL)
                            sol = s2 if float(s2.pos_err_true_m) < float(sol.pos_err_true_m) else sol
                        q = FH.arm_q(sol, R, h); kn.append(q)
                        err += float(sol.pos_err_true_m) + 0.02 * float(sol.rot_err_true_rad)
                    cl = min(x[0] for x in LG.env_clearance(ctx, R, kn, ("plant", "leaf_*"), dmax=0.04))
                    el_deg = math.degrees(kn[-1]["R_elbow_flex"])
                    e = err + 3 * max(0.0, knob("CLR_MIN", 0.012) - cl) + 0.0005 * max(0.0, 35.0 - el_deg)
                    pr = max(abs(math.degrees(q["R_forearm_pron"])) for q in kn)
                    sup_ = max(-math.degrees(q["R_forearm_pron"]) for q in kn)       # + = SUPINATION (forearm_pron is + for pronation)
                    if knob("SUP_OK", 0.0) <= 0:
                        e += knob("PRON_W", 0.0005) * max(0.0, pr - (knob("PRON_OK2", knob("PRON_OK", 60.0)) if ctx.t > 20 else knob("PRON_OK", 60.0)))   # PRON_OK2 = leaves after the first
                    else:                                                             # signed: supination capped at SUP_OK (~50), pronation at PRON_OK
                        pro_ = max(math.degrees(q["R_forearm_pron"]) for q in kn)
                        e += knob("SUP_W", 0.003) * max(0.0, sup_ - knob("SUP_OK", 50.0)) + knob("PRON_W", 0.0005) * max(0.0, pro_ - knob("PRON_OK", 60.0))
                    if knob("WEXT_W", 0.0) > 0 and leaf in str(knob("WEXT_LEAVES", "leaf_2")).split(","):   # opt-in R wrist-extension cap in the cut attitude choice
                        e += knob("WEXT_W", 0.0) * max(0.0, max(-math.degrees(q["R_wrist_flex"]) for q in kn) - knob("WEXT_OK", 50.0))
                    pr = round(sup_)
                    if S.get("Lq") is not None and err < 0.01:
                        clL = min(x[0] for x in LG.env_clearance(ctx, R, [{**q, **S["Lq"]} for q in kn], ("LeftHand*", "LeftForeArm*"), dmax=0.06))
                        e += 2 * max(0.0, knob("LCLR", 0.04) - clL)
                        cl = min(cl, clL)
                    if verbose:
                        log(f"  cutR {leaf} s{sg:+d} el {el:.0f} nup {nup:.2f} dyaw {dy:+.0f}: err {err * 1e3:.1f} clr {cl * 1000:.1f} elbow {el_deg:.0f} -> {e * 1000:.1f} | sup {sup_:.0f} q " + " ".join(f"{j[2:]}:{math.degrees(v):.0f}" for j, v in kn[-1].items() if j.startswith("R_") and not any(t in j for t in ("thumb", "index", "middle", "ring", "pinky"))))
                    S.setdefault("cands", []).append((round(e * 1000, 1), sg, el, nup, dy, round(cl * 1000, 1), round(el_deg), round(pr), round(err * 1000, 1)))
                    if best is None or e < best[0] - 1e-4:
                        best = (e, sg, el, nup, dy, Rc, cl, el_deg)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    log("cut top5 (score, sign, el, nup, dyaw, clr, elbow, SUPmax(+=sup), ikerr)", sorted(S.pop("cands", []))[:5])
    log(f"cut attitude {leaf}: digits {best[1]:+d} x stalk, blade el {best[2]:.0f}, slope {best[3]:.2f}, dyaw {best[4]:+.0f}, score {best[0] * 1000:.1f}, min clr (plant/leaves/L) {best[6] * 1000:.1f} mm, elbow {best[7]:.0f}")
    S[key] = best[5]
    return best[5]


def cut_goal(ctx, leaf, back):
    """Tool base pose that puts the jaw point (bisector, CUT_R) at the stalk point CUT_D from the stem, backed out by
    `back` along the bisector (the stalk then sits beyond the blade tips: the open jaws come at it in their plane)."""
    c, ax = stalk(ctx, leaf)
    Rc = cut_R(ctx, leaf)
    pj, bis = jaw_point(ctx, CUT_R)
    return c + CUT_D * ax - Rc @ pj - back * (Rc @ bis), Rc


def approach_knots(leaf):
    def f(ctx):
        S["ih"] = LG.in_hand(ctx, R, TOOL)
        if int(knob("LAWARE", 1)):
            S["Lq"] = commanded(ctx, FH.arm_names(ctx.info, L) + FH.hand_names(ctx.info, L))
        p0_, R0_ = LG.tool_pose_now(ctx, TOOL)
        if int(knob("IH_OPEN", 0)):                                   # plan for the OPEN tool's in-hand pose (it pitches about the loop axis when the squeeze goes)
            import json as _json
            D = _json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), str(knob("IH_FILE", "ih_open.json")))))
            ph_, Rh_ = S["ih"]
            S["ih"] = (ph_ + np.asarray(D["dp"], float), Rh_ @ np.asarray(D["dR"], float))
            k_ = ctx.kin; k_.sync(ctx.obs["mj_qpos"]); W_ = k_.wrist(R)
            p0_, R0_ = np.asarray(W_.p) + np.asarray(W_.R) @ S["ih"][0], np.asarray(W_.R) @ S["ih"][1]
            S.pop(("Rc", leaf), None)
        p1, R1 = cut_goal(ctx, leaf, BACK)
        _, bis = jaw_point(ctx, CUT_R)
        bw = R1 @ bis
        ps = p1 - safe_k(leaf) * bw                              # stand-off: further out along the jaws' bisector
        h = hold_q(ctx)
        st = np.asarray(ctx.scene.obj("plant").pos, float)
        pv = 0.5 * (p0_ + ps); pv[1] = min(pv[1], st[1] - knob("VIA_DY", 0.13)); pv[2] = max(pv[2], ps[2])   # round the front of the pot
        WP = [LG.wrist_for(S["ih"], p0_ + u * (pv - p0_), slerp(R0_, R1, 0.6 * u)) for u in (0.5, 1.0)]
        WP += [LG.wrist_for(S["ih"], pv + u * (ps - pv), slerp(R0_, R1, 0.6 + 0.4 * u)) for u in (0.5, 1.0)]
        if not int(knob("APPR_PS", 1)):                               # stop at the stand-off (jaws are opened there, the tip servo goes in)
            WP += [LG.wrist_for(S["ih"], ps + u * (p1 - ps), R1) for u in (0.5, 1.0)]
        kn = chain(ctx, R, WP, [h] * len(WP), f"approach {leaf}", wc=WC)
        cl = LG.env_clearance(ctx, R, kn, ("plant", "leaf_*"), dmax=0.03)
        log(f"gate approach {leaf} hand-plant mm", [round(x[0] * 1000, 1) for x in cl])
        return kn
    return f


def adv_knots(leaf, back, freeze=False):
    def f(ctx):
        if freeze:
            S.setdefault("frozen", {})[leaf] = stalk(ctx, leaf)
        S["ih"] = LG.in_hand(ctx, R, TOOL)
        p1, R1 = cut_goal(ctx, leaf, back)
        k = ctx.kin
        h = commanded(ctx, FH.hand_names(ctx.info, R))
        o = ctx.scene.obj("scissors")
        pj, _ = jaw_point(ctx, CUT_R)
        c, ax = stalk(ctx, leaf)
        err = (np.asarray(o.pos, float) + np.asarray(o.R, float) @ pj) - (c + CUT_D * ax)
        log(f"adv {leaf} back {back}: jaw - stalk {np.round(err * 1000, 1).tolist()} mm q {LG.hinge_deg(ctx, TOOL):.1f}")
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk(); Wc = k.wrist(R); k.sync(ctx.obs["mj_qpos"])
        return chain(ctx, R, [Pose(np.asarray(Wc.p) + (p1 - np.asarray(o.pos, float)), np.asarray(Wc.R))], [h], f"adv{back} {leaf}", wc=WC)
    return f


# ---------------- L: hold the leaf ----------------
def lshape(ctx):
    if "LS" not in S:
        S["LS"] = PP.PinchShape.of(ctx, L, tip=True)
    return S["LS"]


def leaf_pinch(ctx, leaf, w, back=0.0, lift=0.0):
    """Wrist pose of a tip pinch on the leaf blade, PIN mm in from its tip edge: thumb under, index over, the fingers
    coming in from the tip along the blade toward the stalk."""
    p, Rl = leaf_frame(ctx, leaf)
    Ls = S.get("pet", knob("PET", 0.06)); hx = 0.035; hy = 0.0225
    dpin = knob("PIN", 0.022)
    bx = Rl @ np.array([math.cos(DROOP), 0, -math.sin(DROOP)])        # along the blade, outward
    bn = Rl @ np.array([math.sin(DROOP), 0, math.cos(DROOP)])         # blade normal (up side)
    mode = S.get("lmode", {}).get(leaf, knob("LMODE", "near"))
    if mode == "tip":                                                 # from the tip toward the stalk
        c = p + Rl @ np.array([Ls, 0, 0]) + (2 * hx - dpin) * bx; a = -bx
    else:                                                             # across the blade from its edge facing away from the body (+y)
        by = Rl[:, 1] * (1.0 if Rl[1, 1] < 0 else -1.0)               # unit across the blade, pointing toward the body
        c = p + Rl @ np.array([Ls, 0, 0]) + S.get("pinx", {}).get(leaf, knob("PIN_X", 0.6)) * 2 * hx * bx + (hy - knob("PIN_E", 0.012)) * (by if mode == "near" else -by)
        a = -by if mode == "near" else by
        ph = math.radians(S.get("lphi", {}).get(leaf, 0.0))            # fingers come in obliquely: + = from the tip side
        a = math.cos(ph) * a - math.sin(ph) * bx
    S["Lc"] = c
    pz = PP._wrist_pose(lshape(ctx), w, c, bn, a)
    return Pose(np.asarray(pz.p) - back * a + np.array([0, 0, lift]), pz.R)


def best_lphi(ctx, leaf):
    """Pick the pinch's approach roll in the blade plane: smallest IK error, the elbow kept >= 35 deg (no straight arm)."""
    d = S.setdefault("lphi", {})
    if ("phi_ok", leaf) in S:
        return d[leaf]
    pin = dict(kv.split(":") for kv in str(knob("LPHI", "")).split(",") if kv)
    if leaf in pin:
        d[leaf] = float(pin[leaf]); S[("phi_ok", leaf)] = True
        log(f"L pinch roll {leaf}: {d[leaf]:+.0f} deg (pinned)")
        return d[leaf]
    Ls = lshape(ctx)
    ko = FH.keep_outs(ctx, L, table=True, other_arm=False)
    q = commanded(ctx, FH.arm_names(ctx.info, L))
    best = None
    for ph in (0.0, 25.0, 50.0, -25.0, 70.0):
        d[leaf] = ph
        h = Ls.q(0.0, fingers=2)
        sol = FH.solve(ctx, L, leaf_pinch(ctx, leaf, 0.0), h, ko, seed=q, iters=150, restarts=True, margin_deg=5.0)
        qa = FH.arm_q(sol, L, h)
        el = math.degrees(qa["L_elbow_flex"])
        e = float(sol.pos_err_true_m) + 0.01 * float(sol.rot_err_true_rad) + 0.001 * max(0.0, 35.0 - el)
        log(f"  lphi {leaf} {ph:+.0f}: err {sol.pos_err_true_m * 1e3:.1f} mm rot {math.degrees(float(sol.rot_err_true_rad)):.1f} elbow {el:.0f} wflex {math.degrees(qa['L_wrist_flex']):.0f} pron {math.degrees(qa['L_forearm_pron']):.0f}")
        if best is None or e < best[0]:
            best = (e, ph)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    d[leaf] = best[1]; S[("phi_ok", leaf)] = True
    log(f"L pinch roll {leaf}: {best[1]:+.0f} deg (score {best[0] * 1000:.1f})")
    return best[1]


def lpre_knots(leaf):
    def f(ctx):
        best_lphi(ctx, leaf)
        S["lih"] = None
        Ls = lshape(ctx)
        h = Ls.q(0.035, fingers=2)
        return chain(ctx, L, [leaf_pinch(ctx, leaf, 0.035, back=0.05, lift=0.02), leaf_pinch(ctx, leaf, 0.035, back=0.0)], [h, h],
                     f"L pre {leaf}", ko=FH.keep_outs(ctx, L, table=True, other_arm=False))
    return f


def lcorr_knots(leaf):
    """Incremental correction of the L hand's static error: the thumb / index distal midpoint at the COMMANDED pose
    minus the MEASURED one, added to the commanded wrist (hand kept open)."""
    def f(ctx):
        k = ctx.kin
        bs = ("LeftHandThumb3", "LeftHandIndex3")
        k.sync(ctx.obs["mj_qpos"]); mm = np.mean([k.d.xpos[k.m.body(b).id] for b in bs], 0).copy()
        k.set_commanded(ctx.cmd.targets); k._fk(); mc = np.mean([k.d.xpos[k.m.body(b).id] for b in bs], 0).copy(); Wc = k.wrist(L)
        k.sync(ctx.obs["mj_qpos"])
        dlt = (mc - mm) * knob("LCORR_G", 1.0)
        log(f"L corr {leaf}: cmd - meas tips {np.round((mc - mm) * 1000, 1).tolist()} mm")
        h = commanded(ctx, FH.hand_names(ctx.info, L))
        return chain(ctx, L, [Pose(np.asarray(Wc.p) + dlt, np.asarray(Wc.R))], [h], f"L corr {leaf}", ko=FH.keep_outs(ctx, L, table=True, other_arm=False))
    return f


def lclose(ctx):
    return lshape(ctx).q(knob("LW", 0.0), fingers=2)


def laside_knots(leaf):
    def f(ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk(); Wc = k.wrist(L); k.sync(ctx.obs["mj_qpos"])
        h = commanded(ctx, FH.hand_names(ctx.info, L))
        pp = np.asarray(ctx.scene.obj("plant").pos, float)
        i = LEAVES.index(leaf)
        goal = np.array([pp[0] - 0.17 + 0.04 * i, pp[1] - 0.10 + 0.03 * i, float(ctx.scene.table_z) + knob("DROP_H", 0.10)])
        W1 = Pose(np.asarray(Wc.p) + np.array([0.0, 0.0, 0.03]), np.asarray(Wc.R))
        W2 = Pose(np.asarray(Wc.p) + (goal - np.asarray(Wc.p)) * np.array([1, 1, 0]) + np.array([0, 0, goal[2] - float(Wc.p[2])]), np.asarray(Wc.R))
        return chain(ctx, L, [W1, W2], [h, h], f"L aside {leaf}", ko=FH.keep_outs(ctx, L, table=True, other_arm=False))
    return f


def lopen(ctx):
    return lshape(ctx).q(0.04, fingers=2)


# ---------------- R: lay back ----------------
def back_knots(ctx):
    g = LG.hand_at(P["fam"], TH_HOLD)
    G = P["fam"][min(P["fam"], key=lambda a: abs(a - TH_HOLD))]
    h = hq(g)
    p, Rt = LG.tool_pose_now(ctx, TOOL)
    pa = S["p0"] + np.array([0, 0, 0.05])
    WP = [LG.wrist_pose(G, p + u * (pa - p), slerp(Rt, S["R0"], u)) for u in (0.5, 1.0)]
    WP.append(LG.wrist_pose(G, S["p0"] + np.array([0, 0, 0.02]), S["R0"]))
    WP.append(LG.wrist_pose(G, S["p0"] + np.array([0, 0, knob("BACK_H", 0.008)]), S["R0"]))
    return chain(ctx, R, WP, [h] * 4, "back")


def down_knots(ctx):
    g = P["G"]
    return chain(ctx, R, [LG.wrist_pose(g, S["p0"] + np.array([0, 0, knob("DOWN_Z", 0.001)]), S["R0"])], [hq(g["q"])], "down")


def out_knots(ctx):
    INS = P["ins"]
    W = LG.relative_path(ctx, R, [g for _, g in INS])
    up = W[-1]
    W.append(Pose(np.asarray(up.p) + np.array([0, knob("OUT_DY", -0.03), knob("OUT_DZ", 0.06)]), up.R))
    return chain(ctx, R, W, [hq(g["q"]) for _, g in INS[1:]] + [hq(INS[-1][1]["q"])], "withdraw")


def home_via(side):
    def f(ctx):
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"]); kin.set_commanded(ctx.cmd.targets); kin.mj.mj_kinematics(kin.m, kin.d)
        W = kin.wrist(side)
        p = np.array([float(W.p[0]), min(float(W.p[1]), -0.12), max(float(ctx.scene.table_z) + 0.10, float(W.p[2]) - 0.08)])
        xk = {"rhythm": {"c_deg": knob("RHY_C_HOME", knob("RHY_C_LAY", knob("RHY_C", 4.0)))}} if (int(knob("HOME_RHY", 0)) and side == R) else {}   # no shrug in the R homing via (a dev run: clav 28, elbow at shoulder height)
        sol = kin.solve(side, Pose(p, W.R), trunk=False, iters=200, restarts=False, **xk)
        kin.sync(ctx.obs["mj_qpos"])
        return FH.arm_q(sol, side)
    return f


# ---------------- monitors / gate ----------------
class Mon(Skill):
    def __init__(self):
        self.name, self.claims, self.t_last = "mon", (), -1.0

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6
        self.p0 = {n: np.asarray(ctx.scene.obj(n).pos, float).copy() for n in ctx.scene.objects if n.startswith("leaf_")}
        self.pp = np.asarray(ctx.scene.obj("plant").pos, float).copy()

    def step(self, ctx):
        if ctx.t - self.t_last >= knob("MON_DT", 0.5):
            self.t_last = ctx.t
            ents = ("scissors", "scissors_part")
            ft, fi = FH.link_force(ctx, R, ents, finger="thumb"), FH.link_force(ctx, R, ents, finger="index")
            fl = FH.link_force(ctx, L, tuple(self.p0))
            fpl = FH.link_force(ctx, R, ("plant",)) + FH.link_force(ctx, L, ("plant",))
            mv = {n[5:]: round(float(np.linalg.norm(np.asarray(ctx.scene.obj(n).pos, float) - p)) * 1000) for n, p in self.p0.items()}
            pm = round(float(np.linalg.norm(np.asarray(ctx.scene.obj("plant").pos, float) - self.pp)) * 1000)
            if int(knob("MONL", 0)):
                k = ctx.kin; k.sync(ctx.obs["mj_qpos"])
                tp = {b: np.round(k.d.xpos[k.m.body(b).id], 3).tolist() for b in ("LeftHandThumb3", "LeftHandIndex3")}
                lf = LEAVES[0]; o = ctx.scene.obj(lf); pl, Rl = np.asarray(o.pos, float), np.asarray(o.R, float)
                Ls = S.get("pet", knob("PET", 0.06))
                bc = pl + Rl @ np.array([Ls + 0.035 * math.cos(DROOP), 0, -0.035 * math.sin(DROOP)])
                log(f"   L tips {tp} | {lf} node {np.round(pl, 3).tolist()} blade ctr {np.round(bc, 3).tolist()} target {np.round(S.get('Lc', np.zeros(3)), 3).tolist()}")
            log(f"t {ctx.t:5.2f} q {LG.hinge_deg(ctx, TOOL):5.1f} sci z {float(ctx.scene.obj('scissors').pos[2]):.3f} thumb {ft:4.1f} index {fi:4.1f} "
                f"L-leaf {fl:4.2f} N hand-plant {fpl:4.1f} N plant mv {pm} mm leaves mv {mv}")
        return Status.RUNNING


class Gate(Skill):
    """Plan-time gate: the grip / family / insert solve, the cut attitude of every dead leaf (R) and the leaf pinch (L)."""
    def __init__(self):
        self.name, self.claims = "gate", ()

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1.0

    def step(self, ctx):
        prep(ctx)
        sweep = [float(v) for v in str(knob("SWEEP", "")).split(",") if v]
        if sweep:
            lf0 = LEAVES[0]
            base = math.degrees(math.atan2(stalk(ctx, lf0)[1][1], stalk(ctx, lf0)[1][0]))
            for az in sweep:
                S["rot"] = {lf0: az - base}
                S.pop(("Rc", lf0), None)
                cut_R(ctx, lf0)
                p1, R1 = cut_goal(ctx, lf0, 0.0)
                h = hold_q(ctx)
                kn = chain(ctx, R, [LG.wrist_for((P["G"]["p_h"], P["G"]["R_h"]), p1, R1)], [h], f"sweep R az {az:.0f}")
                Ls = lshape(ctx)
                for md in ("front", "near", "tip"):
                    S["lmode"] = {lf0: md}
                    chain(ctx, L, [leaf_pinch(ctx, lf0, 0.0)], [Ls.q(0.0, fingers=2)], f"sweep L {md} az {az:.0f}",
                          ko=FH.keep_outs(ctx, L, table=True, other_arm=False))
            return Status.DONE
        for lf in LEAVES:
            c, ax = stalk(ctx, lf)
            log(f"gate {lf}: node {np.round(c, 3).tolist()} axis {np.round(ax, 2).tolist()}")
            cut_R(ctx, lf, verbose=bool(int(knob("VERB", 0))))
            p1, R1 = cut_goal(ctx, lf, 0.0)
            pb, _ = cut_goal(ctx, lf, BACK)
            h = hold_q(ctx)
            kn = chain(ctx, R, [LG.wrist_for((P["G"]["p_h"], P["G"]["R_h"]), pb, R1), LG.wrist_for((P["G"]["p_h"], P["G"]["R_h"]), p1, R1)], [h, h], f"gate R cut {lf}")
            cl = LG.env_clearance(ctx, R, kn, ("plant",), dmax=0.03)
            log(f"gate R {lf} hand-plant clr mm", [(round(x[0] * 1000, 1), x[1], x[2]) for x in cl])
            Ls = lshape(ctx)
            best_lphi(ctx, lf)
            kl = chain(ctx, L, [leaf_pinch(ctx, lf, 0.035, back=0.05, lift=0.02), leaf_pinch(ctx, lf, 0.035), leaf_pinch(ctx, lf, 0.0)],
                       [Ls.q(0.035, fingers=2)] * 2 + [Ls.q(0.0, fingers=2)], f"gate L pinch {lf}", ko=FH.keep_outs(ctx, L, table=True, other_arm=False))
            # R and L hand-hand distance at the cut (both posed)
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"]); k.set_commanded({**kn[1], **kl[2]}) if hasattr(k, "set_commanded") else None
        log("gate ik max err", [(t, round(e * 1000, 1)) for t, e in S.get("ik", [])])
        return Status.DONE


def rot_angle(Ra, Rb):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Ra.T @ Rb) - 1) / 2))))


class Gate2(Skill):
    """Gate (live, after lift [+ jaw open]): measured in-hand pose; per synthetic azimuth of LEAVES[0] and petiole
    length: R cut attitude + approach path on the MEASURED ih (hand-plant clr), L pinch (modes x rolls), R-hand vs L-arm clr
    with both posed at the cut."""
    def __init__(self):
        self.name, self.claims = "gate2", ()

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1.0

    def step(self, ctx):
        prep(ctx)
        ihm = LG.in_hand(ctx, R, TOOL)
        S["ih"] = ihm
        log(f"G2 measured ih: dp {np.round((ihm[0] - P['G']['p_h']) * 1000, 1).tolist()} mm, turn {rot_angle(ihm[1], P['G']['R_h']):.1f} deg vs nominal, q {LG.hinge_deg(ctx, TOOL):.1f}")
        if int(knob("NOMIH", 0)):
            S["ih"] = (P["G"]["p_h"], P["G"]["R_h"])
        ihu = S["ih"]
        lf0 = LEAVES[0]
        base = math.degrees(math.atan2(stalk(ctx, lf0)[1][1], stalk(ctx, lf0)[1][0]))
        Ls = lshape(ctx)
        kol = FH.keep_outs(ctx, L, table=True, other_arm=False)
        for azs in [v for v in str(knob("SWEEP", "135,150")).split(",")]:
            az, dz = (float(x) for x in (azs.split("/") + ["0"])[:2])
            S["rot"] = {lf0: az - base}; S["dz"] = dz
            log(f"G2 ---- az {az:.0f} dz {dz:+.3f}")
            for pet in [float(v) for v in str(knob("PETS", "0.06")).split(",")]:
                S["pet"] = pet
                S["Lq"] = None
                S.pop(("Rc", lf0), None)
                S["ih"] = ihu
                cut_R(ctx, lf0)
                kn = approach_knots(lf0)(ctx)
                S["ih"] = ihu
                for rnd in range(int(knob("G2ROUNDS", 2))):
                    best = None
                    for md in ("front", "near", "tip"):
                        for ph in (0.0, 25.0, -25.0, 50.0, -50.0):
                            for px in [float(v) for v in str(knob("PINXS", "0.6,0.85,1.0")).split(",")]:
                                S["lmode"] = {lf0: md}; S["lphi"] = {lf0: ph}; S["pinx"] = {lf0: px}
                                h = Ls.q(0.0, fingers=2)
                                sol = FH.solve(ctx, L, leaf_pinch(ctx, lf0, 0.0), h, kol, seed=commanded(ctx, FH.arm_names(ctx.info, L)), iters=150, restarts=True, margin_deg=5.0)
                                qa = FH.arm_q(sol, L, h)
                                el = math.degrees(qa["L_elbow_flex"])
                                err = float(sol.pos_err_true_m)
                                if err > 0.004 or el < knob("LEL_MIN", 30.0):
                                    continue
                                cl = min(x[0] for x in LG.env_clearance(ctx, R, [{**q, **qa} for q in kn[-3:]], ("LeftHand*", "LeftForeArm*"), dmax=0.08))
                                log(f"   Lc {md} phi {ph:+.0f} px {px}: err {err*1e3:.1f} elbow {el:.0f} pron {math.degrees(qa['L_forearm_pron']):.0f} wflex {math.degrees(qa['L_wrist_flex']):.0f} clr {cl*1e3:.0f}")
                                sc_ = -min(cl, 0.05) + err + 0.0002 * abs(math.degrees(qa["L_forearm_pron"]))
                                if best is None or sc_ < best[0]:
                                    best = (sc_, md, ph, px, el, err, qa, cl)
                    ctx.kin.sync(ctx.obs["mj_qpos"])
                    if best is None:
                        log(f"G2 az {az:.0f}: NO L pinch"); break
                    qa = best[6]
                    log(f"G2 az {az:.0f} r{rnd}: L {best[1]} phi {best[2]:+.0f} pinx {best[3]} elbow {best[4]:.0f} wflex {math.degrees(qa['L_wrist_flex']):.0f} pron {math.degrees(qa['L_forearm_pron']):.0f} err {best[5]*1e3:.1f} | clr vs R last3 {best[7]*1e3:.0f} mm")
                    S["lmode"] = {lf0: best[1]}; S["lphi"] = {lf0: best[2]}; S["pinx"] = {lf0: best[3]}
                    if int(knob("G2RL", 0)):
                        S["Lq"] = qa
                        S.pop(("Rc", lf0), None)
                        S["ih"] = ihu
                        cut_R(ctx, lf0)
                        kn = approach_knots(lf0)(ctx)
                        S["ih"] = ihu
                    cL = LG.env_clearance(ctx, R, [{**q, **qa} for q in kn], ("LeftHand*", "LeftForeArm*"), dmax=0.08)
                    log(f"G2 az {az:.0f} r{rnd}: R approach vs L arm mm", [round(x[0] * 1000) for x in cL], cL[-1][1:])
                S["Lq"] = None
            S.pop("pet", None)
        log("gate ik max err", [(t, round(e * 1000, 1)) for t, e in S.get("ik", [])])
        return Status.DONE


class SetT(Skill):
    """Records the time it runs at under key."""
    def __init__(self, key):
        self.name, self.claims, self.key = f"sett_{key}", (), key

    def start(self, ctx):
        self.t_expected_end = ctx.t + 0.02

    def step(self, ctx):
        ctx.blackboard[self.key] = ctx.t
        return Status.DONE


class SetFlag(Skill):
    def __init__(self, key):
        self.name, self.claims, self.key = f"flag_{key}", (), key

    def start(self, ctx):
        self.t_expected_end = ctx.t + 0.02

    def step(self, ctx):
        ctx.blackboard[self.key] = True
        return Status.DONE


# ======================================================================================================================
# flap pinch (L) + tool-tip servo (R)
# ======================================================================================================================
BENCH = str(knob("BENCH", ""))
SUP = str(knob("SUP", "thumb"))                 # the digit UNDER the blade = the support (touches first)
LSIGN = 1 if SUP == "thumb" else -1              # padpinch sign +1: the thumb on the box's -z face (under)
HB = (0.035, 0.0225, 0.0006)                     # blade half sizes (constants blade_half)
GAP_S, OPEN_C, BACK_L = knob("GAP_S", 0.003), knob("OPEN_C", 0.012), knob("BACK_L", 0.035)
T_ADV = knob("T_ADV", 2.0)
K_STALK = knob("K_STALK", 2.83e5)                # N/m per interface: kappa 4e10 x pi (1.5 mm)^2 (constants K_N_m)


def lg(*a):
    print("K13M", *a, flush=True)


def node_ax(ctx, leaf):
    """(node, unit axis) of the stalk at its ROOT, from the plant's pose + constants (the leaf frame swings once the blade is held)."""
    C = ctx.scene.constants["objects"][leaf]
    o = ctx.scene.obj("plant")
    pp, Rp = np.asarray(o.pos, float), np.asarray(o.R, float)
    return pp + Rp @ np.asarray(C["node_local"], float), Rp @ np.asarray(C["dir_local"], float)


def stalk(ctx, leaf):          # noqa: F811  (overrides the earlier leaf-frame version)
    fz = S.setdefault("frozen", {})
    if leaf in fz:
        return fz[leaf]
    return node_ax(ctx, leaf)


def blade_frame(ctx, leaf):
    """(centre, R) of the leaf blade's box now (x along the blade outward, z its upper face normal)."""
    p, Rl = leaf_frame(ctx, leaf)
    Ls = float(ctx.scene.constants["objects"][leaf]["petiole_len"])
    c, s = math.cos(DROOP), math.sin(DROOP)
    return p + Rl @ np.array([Ls + HB[0] * c, 0, -HB[0] * s]), Rl @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def lgrasp(ctx, leaf, sup=None, verbose=True):
    key = ("lg", leaf, sup or SUP)
    if key not in S:
        sign = 1 if (sup or SUP) == "thumb" else -1
        fr = blade_frame(ctx, leaf)
        sgn = 1.0 if leaf_frame(ctx, leaf)[1][1, 1] < 0 else -1.0         # which box edge (+y / -y) faces the body
        off = ((2 * knob("PIN_X", 0.85) - 1) * HB[0], sgn * (HB[1] - knob("PIN_E", 0.012)), 0.0)
        base = 270.0 if sign * sgn > 0 else 90.0                           # fingers into the blade from its near edge
        d = -1.0 if base > 180 else 1.0                                    # toward 180 = coming from the tip side
        pin = str(knob("LPHIS", ""))
        phis = [float(v) for v in pin.split(",") if v] or [base, base + 30 * d, base + 60 * d, 180.0, base - 30 * d]
        ko = FH.keep_outs(ctx, L, table=True, other_arm=False)
        S[key] = FP.flap_grasp(ctx, L, HB, fr, sign=sign, phis=phis, off=off, ko=ko, verbose=bool(int(knob("LVERB", 0))), rank=(lambda g: 3 * max(0.0, abs(g.ik["wrist_flex"]) - 50) + 2 * max(0.0, abs(g.ik["pron"]) - 60) + 2 * max(0.0, abs(g.ik["wrist_dev"]) - 15)), tag=f"K13M flap {leaf} sup={sup or SUP}")
        ctx.kin.sync(ctx.obs["mj_qpos"])
        g = S[key]
        lg(f"L flap grasp {leaf} support {sup or SUP}:", None if g is None else (round(math.degrees(g.phi)), g.ik))
    return S[key]


def l_open_q(ctx, leaf):
    g = lgrasp(ctx, leaf)
    return g.q(-GAP_S, -OPEN_C) if SUP == "thumb" else g.q(-OPEN_C, -GAP_S)


def l_up_goal(leaf):
    def f(ctx):
        W = lgrasp(ctx, leaf).wrist(*blade_frame(ctx, leaf), back=BACK_L)
        return [Pose(np.asarray(W.p) + np.array([0, 0, knob("LIFT_L", 0.0)]), np.asarray(W.R))]
    return f


def tension(ctx, leaf):
    """N in the stalk at its root interface (+ = pull): the bond's axial stretch x its stiffness."""
    m = ctx.kin.m
    j = m.joint(f"{leaf}_c0_sx").id
    return K_STALK * float(ctx.obs["mj_qpos"][m.jnt_qposadr[j]])


class LGate(Skill):
    def __init__(self):
        self.name, self.claims = "lgate", ()

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1
        for lf in LEAVES:
            for sup in [s for s in str(knob("LSUPS", "thumb")).split(",")]:
                g = lgrasp(ctx, lf, sup)
                if g is None:
                    continue
                h = g.q(-OPEN_C, -OPEN_C)
                sol = FH.solve(ctx, L, g.wrist(*blade_frame(ctx, lf)), h, FH.keep_outs(ctx, L, table=True, other_arm=False), iters=150, restarts=True, margin_deg=5.0)
                q = FH.arm_q(sol, L, h)
                ctx.kin.sync(ctx.obs["mj_qpos"])
                cl = LG.env_clearance(ctx, L, [q], ("plant", "leaf_*"), dmax=0.05)[0]
                lg(f"LGATE {lf} sup {sup}: phi {math.degrees(g.phi):.0f} elbow {math.degrees(q['L_elbow_flex']):.0f} pron {math.degrees(q['L_forearm_pron']):.0f} "
                   f"wflex {math.degrees(q['L_wrist_flex']):.0f} wdev {math.degrees(q['L_wrist_dev']):.0f} sh_rot {math.degrees(q.get('L_shoulder_rot', 0)):.0f} | hand-plant/leaves clr {cl[0] * 1e3:.1f} mm ({cl[1]} vs {cl[2]})")
                if int(knob("LGATE_POST", 0)):                                   # posture variants of the same pinch pose (arm redundancy)
                    from _lib import armplan as AP
                    for mg, w in [(4.0, 60.0), (12.0, 200.0), (16.0, 400.0), (20.0, 800.0)]:
                        for tr in ("fixed", "free"):
                            try:
                                r = AP.plan_path(ctx, L, [g.wrist(*blade_frame(ctx, lf))], hand_q=h, allow=("leaf_*",), posture={"margin_deg": mg, "w": w}, trunk=tr, goals_only=True)
                                qq = r.goals_q[0] if r.goals_q else r.knots[-1]
                                lg(f"LGATE_POST {lf} sup {sup} mg {mg} w {w} trunk {tr}: ok {r.ok} err {r.report.get('goals', [{}])[0].get('err_mm') if r.report.get('goals') else None} elbow {math.degrees(qq['L_elbow_flex']):.0f} pron {math.degrees(qq['L_forearm_pron']):.0f} wflex {math.degrees(qq['L_wrist_flex']):.0f} wdev {math.degrees(qq['L_wrist_dev']):.0f}")
                            except Exception as ex:
                                lg(f"LGATE_POST {lf} mg {mg} trunk {tr}: EXC {ex!r}")
                            ctx.kin.sync(ctx.obs["mj_qpos"])

    def step(self, ctx):
        return Status.DONE


class Pull(Skill):
    """BENCH a: the holding arm pulls the pinched blade along the stalk until the stalk carries F_pull, keeps it there T s (slow trim on the
    measured tension), reports the slip."""

    def __init__(self, leaf, key, F_pull=1.0, T=2.0, v=0.008):
        self.leaf, self.key, self.F, self.T, self.v = leaf, key, F_pull, T, v
        self.name, self.claims, self.timeout_s = "L_pull", ("L_arm",), 40.0

    def start(self, ctx):
        self.arm = PD._Arm(L)
        self.arm.start(ctx)
        self.p, self.R = self.arm.cmd_pose(ctx)
        self.ax = node_ax(ctx, self.leaf)[1]
        self.ph, self.d, self.t0, self.rec = "ramp", 0.0, ctx.t, []
        self.T0 = tension(ctx, self.leaf)
        self.top0 = np.asarray(ctx.scene.obj("leaf_6").pos, float).copy()
        self.s0 = float(ctx.blackboard.get(self.key + "_slip_mm", 0.0))
        self.t_expected_end = ctx.t + 10
        lg(f"pull start t {ctx.t:.2f}: tension at rest {self.T0:+.3f} N, slip so far {self.s0:.2f} mm, F {ctx.blackboard.get(self.key + '_F')}")

    def step(self, ctx):
        bb = ctx.blackboard
        Tn = tension(ctx, self.leaf) - self.T0
        top = float(np.linalg.norm(np.asarray(ctx.scene.obj("leaf_6").pos, float) - self.top0))
        if int(ctx.t * 60) % 20 == 0:
            lg(f"pull t {ctx.t:.2f} {self.ph} d {self.d * 1e3:.1f} mm tension {Tn:+.2f} N plant top moved {top * 1e3:.1f} mm slip {bb.get(self.key + '_slip_mm', 0):.2f} mm F {np.round(bb.get(self.key + '_F', (0, 0)), 2).tolist()}")
        if self.ph == "ramp":
            self.d += self.v * ctx.dt
            if Tn >= self.F or self.d > 0.04 or bb.get(self.key + "_lost") or top > knob("TOP_MAX", 0.004):
                self.F = min(self.F, max(Tn, 0.05))
                lg(f"pull ramp end t {ctx.t:.2f}: tension {Tn:.2f} N after {self.d * 1e3:.1f} mm of wrist travel, lost {bool(bb.get(self.key + '_lost'))}")
                self.ph, self.t0 = "hold", ctx.t
        else:
            self.d += float(np.clip(0.004 * (self.F - Tn), -0.004, 0.004)) * ctx.dt
            self.rec.append((Tn, float(bb.get(self.key + "_slip_mm", 0.0)), bb.get(self.key + "_F", (0, 0))))
            if ctx.t - self.t0 >= self.T:
                Ts = np.array([r[0] for r in self.rec]); sl = np.array([r[1] for r in self.rec]); Fs = np.array([r[2] for r in self.rec])
                lg(f"BENCH_A RESULT {self.leaf}: tension mean {Ts.mean():.2f} min {Ts.min():.2f} max {Ts.max():.2f} N over {self.T:.1f} s | slip during pull+hold "
                   f"{sl.max() - self.s0:.2f} mm (end {sl[-1]:.2f}, before pull {self.s0:.2f}) | pinch F support {Fs[:, 0].mean():.2f} closer {Fs[:, 1].mean():.2f} N | "
                   f"lost {bool(bb.get(self.key + '_lost'))} | target {self.F:.2f} N | PASS {bool(Ts.min() >= 0.8 * self.F and sl.max() - self.s0 < 3.0 and not bb.get(self.key + '_lost'))}")
                bb["bench_a_done"] = True
                return Status.DONE
        self.arm.go(ctx, self.p + self.d * self.ax, self.R, correct=False)
        return Status.RUNNING


def l_steps(i, lf, lastL, bench=False):
    j = lf[-1]
    key = f"fp{j}"
    fr = lambda c, lf=lf: blade_frame(c, lf)      # noqa: E731
    gr = lambda c, lf=lf: lgrasp(c, lf)           # noqa: E731
    pk = {"posture": {"margin_deg": knob(f"LUP_MG{j}", 4.0), "w": knob(f"LUP_W{j}", 60.0)}} if knob(f"LUP_MG{j}", 0.0) > 0 else {}   # L wrist extension
    st = [SP.Move(f"L_up{j}", L, goals=l_up_goal(lf), hand_q=(lambda c, lf=lf: l_open_q(c, lf)), allow=("leaf_*",), T=knob("T_LUP", 2.2), after=lastL, plan_kw=pk,
                  step_kw=dict(claims=("L_arm", "L_hand"), hold_s=0.1)),
          SP.Raw(Step(f"L_pinch{j}", FP.FlapPinch(L, gr, fr, key, entities=(lf,), support=SUP, F_goal=knob("LF", 1.5), gap_s=GAP_S, open_c=OPEN_C, back=BACK_L,
                                                  T_in=knob("T_LIN", 1.0), name=f"L_pinch{j}"), lane=L, after=f"L_up{j}")),
          SP.Raw(Step(f"L_hold{j}", FP.FlapHold(L, gr, fr, key, entities=(lf,), support=SUP, F_goal=knob("LF", 1.5), name=f"L_hold{j}"), lane="Lh", after=f"L_pinch{j}"))]
    if bench:
        st.append(SP.Raw(Step("L_pull", Pull(lf, key), lane=L, after=f"L_pinch{j}")))
    return st


def tip_fn(ctx):
    o = ctx.scene.obj("scissors")
    pj, _ = jaw_point(ctx, CUT_R)
    return np.asarray(o.pos, float) + np.asarray(o.R, float) @ pj, np.asarray(o.R, float)


def tip_target(leaf):
    """Jaw point's target: the stalk point CUT_D from the stem, approached IN the blade plane along the measured bisector from the stand-off
    (SAFE + BACK out, where the jaws were opened): T_SET s to settle the attitude there, then in over T_ADV. Attitude target = the tool's own
    attitude at the start turned the least that puts the blade plane square to the stalk (the in-plane direction stays the hand's)."""
    def f(ctx):
        c, ax = stalk(ctx, leaf)
        _, bis = jaw_point(ctx, CUT_R)
        key = ("tadv", leaf)
        if key not in S:
            Rc = cut_R(ctx, leaf)
            Rt = np.asarray(ctx.scene.obj("scissors").R, float)
            z0, z1 = Rt[:, 2], Rc[:, 2]
            w = np.cross(z0, z1)
            sn = float(np.linalg.norm(w))
            ang = math.atan2(sn, float(z0 @ z1))
            ang = ang * knob("ROTF" + str(leaf)[-1], 1.0)        # opt-in fraction of the square-up turn (0 = keep the tool's own attitude; default 1 = unchanged)
            Rm = TT._exp(w / sn * ang) if sn > 1e-9 else np.eye(3)
            if math.degrees(ang) > knob("ROT_MAX", 25.0):
                lg(f"tip servo {leaf}: blade plane {math.degrees(ang):.1f} deg off: NOT corrected (position only)")
                Rm = np.eye(3)
            S[key] = (ctx.t, Rm @ Rt)
            lg(f"tip servo {leaf}: blade plane {math.degrees(ang):.1f} deg off square at the stand-off; tool vs planned attitude {math.degrees(float(np.linalg.norm(LG._log(Rc.T @ Rt)))):.1f} deg")
        t0, Rt = S[key]
        u = MO.minjerk(float(np.clip((ctx.t - t0 - knob("T_SET", 0.8)) / T_ADV, 0.0, 1.0)))
        back = (1.0 - u) * (BACK + safe_k(leaf)) + u * knob("TIP_BACK", 0.0)
        ctx.blackboard["tarr_" + leaf] = bool(u >= 1.0)      # the moving target has arrived at the stalk
        return c + CUT_D * ax - back * (Rt @ bis), (Rt if int(knob("TIP_ROT", 1)) else None)
    return f


def arm_only(side, fn):
    def f(ctx):
        names = FH.arm_names(ctx.info, side)
        return [{k: q[k] for k in names if k in q} for q in fn(ctx)]
    return f


def park_knots(ctx):
    """The R wrist shifted by PARK_D (world x, y, z), attitude and hand held."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk(); Wc = k.wrist(R); k.sync(ctx.obs["mj_qpos"])
    d = np.array([float(v) for v in str(knob("PARK_D" + S.get("park_j", ""), knob("PARK_D", "0.09,0.0,-0.03"))).split(",")])
    h = commanded(ctx, FH.hand_names(ctx.info, R))
    return chain(ctx, R, [Pose(np.asarray(Wc.p) + 0.5 * d, np.asarray(Wc.R)), Pose(np.asarray(Wc.p) + d, np.asarray(Wc.R))], [h, h], "park")


def leaf_steps(i, lf, lastR, lastL):
    j = lf[-1]
    bb = lambda c: c.blackboard                   # noqa: E731
    rh = lambda c: commanded(c, FH.hand_names(c.info, R))   # noqa: E731
    park = []
    if i > 0 and lf in str(knob("PARK_LEAVES", "leaf_2")).split(","):     # R (holding the scissors) moves clear of the L forearm's path before L reaches the next leaf (a dev run: L forearm hit the R hand 77 N)
        park = [jp(R, f"R_park{j}", (lambda c, j=j: (S.__setitem__("park_j", j), park_knots(c))[1]), knob(f"T_PARK{j}", knob("T_PARK", 1.0)), lastR, hold_s=0.1)]
        lastR0 = lastR
        lastR = f"R_park{j}"
    pp_ = int(knob(f"PARK_PAR{j}", knob("PARK_PAR", 0)))      # 1 = L_up after the R retreat, 2 = L_up after L's own hold (park only fills R's wait)
    lup_after = "R_sq" if i == 0 else (({0: lastR, 1: lastR0}.get(pp_, lastL)) if park else lastL)
    st = park + l_steps(i, lf, lup_after)
    if int(knob("TIPONLY", 0)):       # servo bench: the SHUT scissors' jaw point to TIP_BACK in front of the held leaf's stalk (no jaw-open, no cut)
        st += [SP.Raw(Step(f"R_wait{j}", SP.LazyHand(R, hold_q, 0.3, name=f"R_wait{j}", hold_until=(lambda c, k=f"fp{j}_held": bool(c.blackboard.get(k))), timeout_s=30.0), lane=R, after=lastR)),
               jp(R, f"R_appr{j}", approach_knots(lf), knob("T_APPR", 2.2), f"R_wait{j}", hold_s=0.2),
               SP.Raw(Step(f"R_tip{j}", supn(TT.ToolTipServo(R, tip_fn, tip_target(lf), f"tip{j}", tol=knob("TIP_TOL", 0.003), timeout_s=knob("TIP_TO", 7.0), on_timeout="done", w_max=knob("TIP_WMAX", 0.3),
                                                        rot_gain=knob("TIP_KR", 1.5), hold_until=(lambda c: False), hold_max_s=knob("TIP_HOLD", 2.0), name=f"R_tip{j}")), lane=R, after=f"R_appr{j}")),
               SP.Raw(Step(f"R_hh{j}", SP.LazyHand(R, hold_q, 0.1, name=f"R_hh{j}", hold_until=(lambda c: False), timeout_s=40.0), lane="Rh", after=f"R_appr{j}"))]
        return st, f"R_tip{j}", f"L_hold{j}"
    ovl = lf in str(knob("OVL_LEAVES", "")).split(",")     # R approaches while L pinches (starts when L reaches its pre-pinch pose), jaws open only once HELD
    wk = f"lup{j}_done" if ovl else f"fp{j}_held"
    rdl = knob(f"RW_DLY{j}", -1.0)          # >= 0: R's approach released RW_DLY s after L_up starts (not at its end)
    if ovl:
        st += [SP.Raw(Step(f"L_upd{j}", SetFlag(wk), lane=f"Lf{j}", after=f"L_up{j}"))]
        if rdl >= 0:
            st += [SP.Raw(Step(f"L_upt{j}", SetT(f"lupt{j}"), lane=f"Lt{j}", after=lup_after))]
    rel = (lambda c, k=wk: bool(c.blackboard.get(k))) if rdl < 0 or not ovl else (lambda c, k=wk, kt=f"lupt{j}", d=rdl: bool(c.blackboard.get(k)) or (c.blackboard.get(kt) is not None and c.t >= c.blackboard[kt] + d))
    st += [SP.Raw(Step(f"R_wait{j}", SP.LazyHand(R, hold_q, 0.3, name=f"R_wait{j}", hold_until=rel, timeout_s=30.0), lane=R, after=lastR)),
           jp(R, f"R_appr{j}", approach_knots(lf), knob(f"T_APPR_O{j}", knob("T_APPR_O", 2.2)) if ovl else knob("T_APPR", 2.2), f"R_wait{j}", hold_s=knob("APPR_HOLD", 0.2))]
    jearly = ovl and int(knob("JOPEN_EARLY", 0))   # jaws opened at the stand-off while L finishes its pinch; the tip servo waits for HELD (TIP_EARLY: does not)
    if ovl and not jearly:
        st += [SP.Raw(Step(f"R_wh{j}", SP.LazyHand(R, hold_q, 0.1, name=f"R_wh{j}", hold_until=(lambda c, k=f"fp{j}_held": bool(c.blackboard.get(k))), timeout_s=30.0), lane=R, after=f"R_appr{j}"))]
    st += [SP.Raw(Step(f"R_jopen{j}", LG.Stroke(R, TOOL, fam_, strokes=int(knob("SEATK", 1)), q_open=knob("Q_CUT", 30.0), rate=RATE, th_start=TH_HOLD,
                                                end="open", key=f"lg_strokes", name=f"R_jopen{j}"), lane=R, after=(f"R_wh{j}" if (ovl and not jearly) else f"R_appr{j}"))),
           SP.Raw(Step(f"R_tip{j}", supn(TT.ToolTipServo(R, tip_fn, tip_target(lf), f"tip{j}", tol=knob("TIP_TOL", 0.003), timeout_s=knob("TIP_TO", 7.0), on_timeout=str(knob("TIP_ONTO", "done")), w_max=knob("TIP_WMAX", 0.3), rot_gain=knob("TIP_KR", 1.5),
                                                    hold_until=(lambda c, k=f"lg_snip{j}": bool(c.blackboard.get(k + "_end"))), name=f"R_tip{j}")), lane=R, after=f"R_jopen{j}",
                       when=((lambda c, k=f"fp{j}_held": bool(c.blackboard.get(k))) if (jearly and not int(knob("TIP_EARLY", 0))) else None))),
           SP.Raw(Step(f"R_hh{j}", (OpenHold(R, TOOL, fam_, knob("Q_HOLD", 24.0), (lambda c, k=f"tip{j}", lf=lf: bool(c.blackboard.get(k + "_done") and c.blackboard.get("tarr_" + lf) and c.blackboard.get(k + "_err_mm", 99.0) < knob("SNIP_TOL", 3.0))), name=f"R_hh{j}") if int(knob("OPENHOLD", 0)) else
                                    SP.LazyHand(R, rh, 0.1, name=f"R_hh{j}", hold_until=(lambda c, k=f"tip{j}_done": bool(c.blackboard.get(k))), timeout_s=30.0)), lane="Rh", after=f"R_jopen{j}")),
           SP.Raw(Step(f"R_snip{j}", _keep(f"stroke{j}", LG.Stroke(R, TOOL, fam_, strokes=1, q_shut=1.5, rate_close=knob("RATE_CUT", 40.0), q_open=knob("Q_FLICK", 22.0), rate=knob("RATE_FLICK", 60.0), dwell=knob("DW_FLICK", 0.0),
                                               th_start=lambda c: c.blackboard.get("lg_strokes_th", 30.0) - (knob("FLICK_BACK", 14.0) if int(knob("SNIP_FLICK", 0)) else 0.0), start_phase=("open" if int(knob("SNIP_FLICK", 0)) else "close"),
                                               squeeze_s=0.4, key=f"lg_snip{j}", name=f"R_snip{j}")), lane="Rh", after=f"R_hh{j}")),
           SP.Raw(Step(f"R_snipd{j}", SetFlag(f"lg_snip{j}_end"), lane="Rh", after=f"R_snip{j}")),
           SP.Raw(Step(f"R_hk{j}", SP.LazyHand(R, rh, 0.1, name=f"R_hk{j}", hold_until=(lambda c, k=f"R_ret{j}_go": bool(c.blackboard.get(k))), timeout_s=30.0), lane="Rh", after=f"R_snipd{j}")),
           SP.Raw(Step(f"R_retgo{j}", SetFlag(f"R_ret{j}_go"), lane=R, after=f"R_tip{j}")),
           jp(R, f"R_ret{j}", adv_knots(lf, BACK, freeze=True), knob(f"T_RET{j}", 0.8), f"R_retgo{j}", hold_s=0.1),
           SP.Raw(Step(f"L_aside{j}", FH.JointPath(L, arm_only(L, laside_knots(lf)), knob("T_ASIDE", 1.8), name=f"L_aside{j}", claims=("L_arm",), stiff={"L_arm": 1.5}, hold_s=0.1),
                       lane=L, after=f"L_pinch{j}", when=(lambda c, k=f"lg_snip{j}_end", j=j: bool(c.blackboard.get(k)) or _shut_since(c, j) >= knob("ASIDE_DLY", 0.1)))),
           SP.Raw(Step(f"L_rel{j}", SetFlag(f"fp{j}_open"), lane=L, after=f"L_aside{j}"))]
    return st, f"R_ret{j}", f"L_hold{j}"



def jp(side, name, knots, T, after, when=None, **kw):
    return SP.Raw(Step(name, FH.JointPath(side, knots, T, name=name, claims=(f"{side}_arm", f"{side}_hand"),
                                          stiff={f"{side}_arm": knob("STIFF", 1.5)}, **kw), lane=side, after=after, when=when))


def lazy(side, name, qf, T, after):
    return SP.Raw(Step(name, SP.LazyHand(side, qf, T, name=name), lane=side, after=after))


def stages(info, ctx):
    if GATE:
        return [SP.Stage("gate", [SP.Raw(Step("gate", Gate(), lane="flag"))])]
    if int(knob("LGATE", 0)):
        return [SP.Stage("gate", [SP.Raw(Step("gate", LGate(), lane="flag"))])]
    if BENCH == "a":
        return [SP.Stage("bench_a", [SP.Raw(Step("mon", Mon(), lane="mon"))] + l_steps(0, LEAVES[0], SP.FIRST, bench=True))]
    q_pre = lambda c: hq(prep(c)["ins"][-1][1]["q"])  # noqa: E731
    st = [SP.Raw(Step("mon", Mon(), lane="mon")),
          SP.Move("R_pre", R, goals=pre_goals, hand_q=q_pre, allow=("scissors*", "tray*"), T=knob("T_PRE", 2.2), after=SP.FIRST,
                  step_kw=dict(claims=("R_arm", "R_hand"), hold_s=0.2)),
          jp(R, "R_ins", ins_knots, knob("T_INS", 1.6), "R_pre", hold_s=0.2),
          lazy(R, "R_sq", hold_q, 0.4, "R_ins"),
          jp(R, "R_lift", lift_knots, knob("T_LIFT", 1.2), "R_sq", hold_s=0.2)]
    if int(knob("M5B", 0)):
        st = [SP.Raw(Step("mon", Mon(), lane="mon")),
              SP.Move("R_pre", R, goals=pre_ins_goals, hand_q=pre_ins_hq, allow=("scissors*", "tray*"), T=knob("T_PI", 3.4), after=SP.FIRST,
                      step_kw=dict(claims=("R_arm", "R_hand"), hold_s=knob("HOLD_PI", 0.1))),
              lazy(R, "R_sq", hold_q, knob("T_SQ", 0.3), "R_pre"),
              jp(R, "R_lift", lift_knots, knob("T_LIFT", 1.2), "R_sq", hold_s=0.2)]
    lastR, lastL = "R_lift", SP.FIRST
    if int(knob("SUPG", 0)):          # seat the index wedge after the lift; every later hold / stroke uses fam_s
        st += [lazy(R, "R_seat", hold_q_s, knob("T_SEAT", 0.5), "R_lift"), SP.Raw(Step("R_seatd", SetFlag("k13n_seated"), lane=R, after="R_seat"))]
        lastR = "R_seatd"
    if BENCH == "s":                  # bench (a): cut stand-off attitude, N open / close strokes in the air, hold
        lf = LEAVES[0]
        st += [jp(R, "R_appr0", approach_knots(lf), knob("T_APPR", 2.2), lastR, hold_s=0.3)]
        after = "R_appr0"
        if int(knob("SEATN", 0)):     # gravity seat: open, dwell (the tool settles on its short-play side), close
            st += [SP.Raw(Step("R_seatk", LG.Stroke(R, TOOL, fam_, strokes=int(knob("SEATN", 0)), q_open=knob("Q_CUT", 20.0), rate=RATE, th_start=TH_HOLD, dwell=knob("SEAT_DW", 1.2), key="lg_seat", name="R_seatk"), lane=R, after="R_appr0"))]
            after = "R_seatk"
        st += [SP.Raw(Step("R_strk", (HeldStroke if int(knob("HELD", 0)) else LG.Stroke)(R, TOOL, fam_, strokes=int(knob("NSTRK", 5)), q_open=knob("Q_CUT", 20.0), rate=RATE, th_start=(lambda c: c.blackboard.get("k13n_th", TH_HOLD)), q_shut=knob("Q_SHUT", 1.5), key="lg_bench", name="R_strk"), lane=R, after=after)),
               SP.Raw(Step("R_hend", SP.LazyHand(R, hold_q, 0.3, name="R_hend", hold_until=(lambda c: False), timeout_s=1.0), lane=R, after="R_strk"))]
        return [SP.Stage("trim", st)]
    if int(knob("GATE2", 0)):
        st += [] if not int(knob("G2OPEN", 1)) else [SP.Raw(Step("R_jopen0", LG.Stroke(R, TOOL, fam_, strokes=1, q_open=knob("Q_CUT", 30.0), rate=RATE, th_start=TH_HOLD,
                                                end="open", name="R_jopen0"), lane=R, after="R_lift")),
               ]
        st += [SP.Raw(Step("G2", Gate2(), lane=R, after="R_jopen0" if int(knob("G2OPEN", 1)) else "R_lift"))]
        return [SP.Stage("trim", st)]
    n_cut = int(knob("NCUT", 0))            # 0 = the baked partial (take + lay-back + homes); NCUT=3: the snip chain (in development)
    for i, lf in enumerate(LEAVES[:n_cut]):
        new, lastR, lastL = leaf_steps(i, lf, lastR, lastL)
        st += new
    if int(knob("LAY", 1)):
        st += [jp(R, "R_back", back_knots, knob("T_BACK", 2.4), lastR, hold_s=0.2),
               jp(R, "R_open", down_knots, knob("T_DOWN", 0.7), "R_back", hold_s=knob("HOLD_OPEN", 0.3)),
               jp(R, "R_out", out_knots, knob("T_OUT", 1.6), "R_open", hold_s=0.1),
               SP.Raw(Step("R_home", FH.JointHome(R, T=knob("T_HOME_R", 2.2), knots=home_via(R)), lane=R, after="R_out"))]
        if lastL != SP.FIRST:
            st.append(SP.Raw(Step("L_home", FH.JointHome(L, T=2.2, knots=home_via(L)), lane=L, after=lastL)))
    return [SP.Stage("trim", st)]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))
