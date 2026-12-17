"""Reference plan for open_book v2 (page-clip bookmark), 2026-12-06.
Official 81.50, events E1-E7, audit OK. An earlier version (81.57)
took the clip off with the RIGHT hand at arm's length (R elbow 2.5-29 deg for 7.2 s: below the motion-quality bar); here the LEFT hand
does it (the clip turns over with its leaf to the left page's outer edge; rubric v2 C2 accepts either hand). Stages (_lib/stageplan):
open:   R lap exit, reach (trunk search), PadSeat pad pinch across the clip tab's y faces (thumb near, index far: the pinch
        line is parallel to the spine, a pivot grasp), lift the pinch point along an arc about the spine to 150 deg (hand
        orientation fixed), release; the turned half falls flat on the left (C5 / X4 lost: it flops past vertical).
remove: R JointHome; then L lap exit, pre-pose (trunk search), gentle PadSeat on the clip's measured (flipped) pose, slide it
        8 cm along -x off the leaf and down onto the table left of the book, release, lift straight up, L JointHome.
The L reach leans the trunk 12 deg forward (X_exit), so the L pinch keeps the elbow >= 50 (was 26);
the L seat closes at 25 mm/s, squeezes with kf 30 and accepts the approach at 6 mm (was 2 s of frozen hand); the idle R arm
(re-solved for the lean) blends back to its start joints with the trunk (FollowTrunk). Pinned from a dev run (exact resume, 82.03).
(The R seat had a frozen straight arm): R_reach trunk lean LEAN1 8 (R elbow >= 33.7), R seat TOL1 .006 / VCL1 .025 / KF1 30, R release in the
lift tail (ROVL .35), L close VCL2 .04 / KF2 45 (84.19). Off by default: LFOL (L FollowTrunk), XOVL.
Reads only info / obs / ctx.kin; knobs via _lib.knobs (dev); defaults are the plan."""
import math
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from _lib import stageplan as SP, padpinch as PD, jointhome as JH, seatlean as SL  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
from _lib.knobs import knob  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.kin import Pose, ARM  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.reach import commanded, write  # noqa: E402

R = "R"
AXIS = int(knob("AXIS", 1))
SIGN = int(knob("SIGN", 1))
PHI = knob("PHI", 210.0)            # pinned (210 seats; 180 knocks the clip on approach)
PHI2 = knob("PHI2", 30.0)           # pinned (the L hand seats at 30)
PRE = knob("PRE", 0.04)
F_GOAL = knob("F_GOAL", 3.0)
OPEN = knob("OPEN", 0.010)
OPEN_F = knob("OPEN_F", 0.003)
EFF = knob("EFF", 0.35)
VCL = knob("VCL", 0.015)
FT = knob("FT", 0.3)
GKW = dict(open_t=OPEN, open_f=OPEN_F, effort=EFF, v_close=VCL, F_touch=FT)
OPEN2 = knob("OPEN2", 0.012)
OPEN2_F = knob("OPEN2_F", 0.006)
GKW2 = dict(GKW, open_t=OPEN2, open_f=OPEN2_F, v_close=knob("VCL2", 0.04), F_touch=knob("FT2", 0.15), effort=knob("EFF2", 0.25),
            kf=knob("KF2", 45.0))   # VCL2 / KF2 shorten the still close + squeeze; .04 / 45
LEAN2 = knob("LEAN2", 12.0)          # forward trunk lean (deg) for the L reach, so the L pinch keeps the elbow >= 30
TOL2 = knob("TOL2", 0.006)          # L seat approach tolerance (0.002 timed out at 5 mm: +0.8 s still)
LEAN1 = knob("LEAN1", 8.0)          # forward trunk lean (deg) for the R reach, so the R pinch keeps the elbow >= 30
TOL1 = knob("TOL1", 0.006)          # R seat approach tolerance (the R seat froze 1.2 s)
ROVL = knob("ROVL", 0.35)          # R release starts this long before the lift's expected end (still lift tail)
LFOL = knob("LFOL", 0.0)          # idle L arm blends back to its lap joints with the trunk return (FollowTrunk, T_min s)
XOVL = knob("XOVL", 0.0)          # L exit starts this long before R_home1's expected end
GKW1 = dict(GKW, v_close=knob("VCL1", 0.025), kf=knob("KF1", 30.0))   # R seat close / squeeze like GKW2
LIFT_DEG = knob("LIFT_DEG", 150.0)
T_LIFT = knob("T_LIFT", 5.0)
SLIDE = knob("SLIDE", 0.08)
T_SLIDE = knob("T_SLIDE", 2.0)
WAIT2 = knob("WAIT2", 0.6)
DROP = knob("DROP", 0.0025)
K_ROT = knob("K_ROT", 0.0)
HA = None if knob("HA", 0.0) == 0 else (knob("HAX", -1.0), knob("HAY", 0.3), knob("HAZ", -0.4))
S = {}


class FollowTrunk(Skill):
    """The idle arm resting on the lap was re-solved for the L reach's trunk lean (elbow 76 -> 86); as the trunk sits
    back it blends its joints back to their start values in step with the trunk's return (fraction of the commanded spine
    flex already undone), so the hand stays on the lap instead of ending 4 cm above it. DONE when the trunk is back."""
    name = "follow_trunk"

    def __init__(self, side, q_home, flex_home, timeout_s=10.0, T_min=None):
        self.side, self.qh, self.fh, self.timeout_s = side, dict(q_home), float(flex_home), timeout_s
        self.T_min = T_min   # (idle L arm): also blend by time (min-jerk over T_min s) so it always finishes
        self.claims = (f"{side}_arm",)

    def _flex(self, ctx):
        return sum(commanded(ctx, SL.FLEX).values())

    def start(self, ctx):
        self.q0, self.f0 = commanded(ctx, list(self.qh)), self._flex(ctx)
        self.t_expected_end = ctx.t + 2.0
        self.t0 = ctx.t

    def step(self, ctx):
        span = self.f0 - self.fh
        if self.T_min is not None:
            x = float(np.clip((ctx.t - self.t0) / self.T_min, 0.0, 1.0))
            ut = x * x * x * (10 - 15 * x + 6 * x * x)
            u = ut if abs(span) < 0.02 else max(ut, float(np.clip((self.f0 - self._flex(ctx)) / span, 0.0, 1.0)))
        else:
            u = 1.0 if abs(span) < 1e-3 else float(np.clip((self.f0 - self._flex(ctx)) / span, 0.0, 1.0))
        write(ctx, {k: self.q0[k] + u * (self.qh[k] - self.q0[k]) for k in self.qh})
        return Status.DONE if u >= 0.999 else Status.RUNNING


def C(ctx, o="bookmark"):
    return ctx.info["constants"]["objects"][o]


def obstacles(ctx, flat=False):
    """Book + table boxes in the clip's object frame (from world boxes). flat: the book lies open (both halves)."""
    pos, Rm = PD.obj_pose(ctx, "bookmark")
    bp, _ = PD.obj_pose(ctx, "book")
    Wb, Lb, _ = C(ctx, "book")["board"]
    H = float(C(ctx, "book")["thickness"])
    if flat:
        bw = (np.array([bp[0], bp[1], 0.74 + 0.6 * H / 2]), np.array([Wb, Lb / 2, 0.6 * H / 2]))
    else:
        bw = (np.array([bp[0] + Wb / 2, bp[1], 0.74 + H / 2]), np.array([Wb / 2, Lb / 2, H / 2]))
    tw = (np.array([pos[0], pos[1], 0.72]), np.array([0.3, 0.3, 0.02]))
    out = []
    for c, h in (bw, tw):
        Ro = Rm.T
        out.append((Ro @ (c - pos), Ro, h))
    return out


def grasp(ctx, key="g", flat=False, side=R):
    if key not in S:
        pos, Rm = PD.obj_pose(ctx, "bookmark")
        h = np.asarray(C(ctx)["tab_half"], float)
        ph = PHI if key == "g" else PHI2
        phis = np.radians(np.arange(0, 360, 30)) if ph < 0 else [math.radians(ph)]
        kw = {} if HA is None else {"hand_axis": HA}
        gs = PD.plan(ctx, side, h, AXIS, sign=SIGN, obstacles=obstacles(ctx, flat), pose=(pos, Rm), top=6, phis=phis, **kw)
        for g in gs:
            print("PADGRASP", key, "cand", g.report(), getattr(g, "ik", None), flush=True)
        S[key] = gs[0]
        ctx.mark(skill="s11hh", event="grasp_" + key, **{k: str(v) for k, v in gs[0].report().items()})
    return S[key]


S2 = "L" if knob("S2L", 1) else R          # the hand that takes the clip off (L: the clip lies on the left page)


def grasp2(ctx):
    return grasp(ctx, "g2", flat=True, side=S2)


def exit2_goals(ctx):
    W0 = ctx.kin.wrist(S2)
    pre = pre_pose2(ctx)
    p1 = np.array([W0.p[0] + 0.5 * (pre.p[0] - W0.p[0]), -0.06, 0.74 + 0.10])
    from hoigenbench.skills.motion import _exp, _rotvec
    R0 = np.asarray(W0.R, float)
    return [Pose(np.asarray(W0.p, float) + np.array([0.0, 0.0, 0.06]), R0),
            Pose(p1, _exp(0.6 * _rotvec(np.asarray(pre.R) @ R0.T)) @ R0)]


def open_q2(ctx):
    return grasp2(ctx).q_open(OPEN2, OPEN2_F)


def pre_pose2(ctx):
    pos, Rm = PD.obj_pose(ctx, "bookmark")
    return grasp2(ctx).wrist(pos, Rm, back=PRE)


def slide_goals(ctx):
    """Slide the clip off the leaf along -x (out of the open book's left edge), then down to just above the table."""
    W = ctx.kin.wrist(S2)
    pos, Rm = PD.obj_pose(ctx, "bookmark")
    h = np.asarray(C(ctx)["tab_half"], float)
    low = pos[2] - float(np.abs(Rm[2]) @ h)
    w = np.asarray(W.p, float)
    return [Pose(w + np.array([-SLIDE, 0.0, 0.004]), np.asarray(W.R, float)),
            Pose(w + np.array([-SLIDE - 0.006, 0.0, (0.74 + DROP) - low]), np.asarray(W.R, float))]


def lower_goals(ctx):
    W = ctx.kin.wrist(R)
    pos, Rm = PD.obj_pose(ctx, "bookmark")
    h = np.asarray(C(ctx)["tab_half"], float)
    low = pos[2] - float(np.abs(Rm[2]) @ h)                 # the tab's lowest point
    return [Pose(np.asarray(W.p, float) + np.array([0.0, 0.0, 0.7405 - low]), np.asarray(W.R, float))]


def up_goals(ctx):
    W = ctx.kin.wrist(S2)
    return [Pose(np.asarray(W.p, float) + np.array([0.0, 0.0, 0.05]), np.asarray(W.R, float))]


def open_q(ctx):
    return grasp(ctx).q_open(OPEN, OPEN_F)


def pre_pose(ctx):
    pos, Rm = PD.obj_pose(ctx, "bookmark")
    return grasp(ctx).wrist(pos, Rm, back=PRE)


def exit_goals(ctx):
    W0 = ctx.kin.wrist(R)
    pre = pre_pose(ctx)
    p1 = np.array([W0.p[0] + 0.5 * (pre.p[0] - W0.p[0]), -0.06, 0.74 + 0.10])
    from hoigenbench.skills.motion import _exp, _rotvec
    R0 = np.asarray(W0.R, float)
    return [Pose(np.asarray(W0.p, float) + np.array([0.0, 0.0, 0.06]), R0),
            Pose(p1, _exp(0.6 * _rotvec(np.asarray(pre.R) @ R0.T)) @ R0)]


def spine(ctx):
    return np.asarray(ctx.obs["mj_xanchor"] if False else S["spine"], float)


def lift_goals(ctx):
    W = ctx.kin.wrist(R)
    pos, _ = PD.obj_pose(ctx, "bookmark")
    bp, _ = PD.obj_pose(ctx, "book")
    sp = np.array([bp[0], pos[1], bp[2]])                  # the spine hinge axis (the book frame is ON the axis)
    r = pos - sp
    out = []
    n = int(knob("NKNOT", 8))
    for i in range(1, n + 1):
        th = math.radians(LIFT_DEG) * i / n
        c, s = math.cos(th), math.sin(th)
        Ry = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])        # turn toward -x about the spine (axis -y)
        p = sp + Ry @ r
        a = K_ROT * th
        ca, sa = math.cos(a), math.sin(a)
        Rh = np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]])
        Wp = p + Rh @ (np.asarray(W.p, float) - pos)              # the hand rolls K_ROT x th about the pinch line
        out.append(Pose(Wp, Rh @ np.asarray(W.R, float)))
    return out


def lifted(ctx):
    return (False, "gate: watch the hinges")


def opened(ctx):
    pos, _ = PD.obj_pose(ctx, "bookmark")
    return (pos[0] < -0.15, f"clip at x {pos[0]:.3f} (turned over to the left)")


def removed(ctx):
    pos, _ = PD.obj_pose(ctx, "bookmark")
    return (pos[2] < 0.75, f"clip at {np.round(pos, 3).tolist()}")


def stages(info, ctx):
    global LQ0, LF0
    LQ0 = commanded(ctx, [f"{S2}_{j}" for j in ARM]) if S2 != R else {}   # idle L arm start joints (t 0)
    LF0 = sum(commanded(ctx, SL.FLEX).values())
    return [SP.Stage("open", [
        SP.Move("R_exit", R, goals=exit_goals, hand_q=open_q, after=SP.FIRST, reach_tol=(15.0, 10.0)),
        SP.Move("R_reach", R, goals=lambda c: [pre_pose(c)], hand_q=open_q, after="R_exit", settle=True,
                plan_kw=({"trunk": SL.lean_targets(ctx, LEAN1)} if LEAN1 > 0 else {"trunk": "search"})),
        SP.Raw(Step("R_seat", PD.PadSeat(R, "bookmark", grasp, "pk", F_goal=F_GOAL, grip_kw=GKW1, edge_mm=knob("EDGE", 0.5), tries=int(knob("TRIES", 1)), tol=TOL1),
                    lane="R", after="R_reach_settle")),
        SP.Raw(Step("R_hold", PD.PadHold(R, "bookmark", grasp, "pk", F_goal=F_GOAL, **GKW1), lane="R_hand", after="R_seat")),
        SP.Move("R_lift", R, goals=lift_goals, held="bookmark", allow=("bookmark*", "book*"), T=T_LIFT, after="R_seat",
                plan_kw=({"trunk": "search"} if knob("LTRUNK", 1) else {}), step_kw={"claims": ("R_arm",)}),
        SP.Raw(Step("R_rel", SP.Flag("pk_open"), lane="R_flag", after="R_lift", overlap_s=ROVL)),   # open in the lift tail
        SP.Raw(Step("R_wait", SP.Rest(WAIT2), lane="R_flag2", after="R_rel")),
    ], exit=opened, exit_on="R_wait", physics=True),
        SP.Stage("remove", [
        SP.Raw(Step("R_home1", JH.JointHome(R, T=knob("JH_T", 1.8), trunk=True, retreat="up", scene=("book", "bookmark")), lane="R",
                    after=None)) if S2 != R else SP.Raw(Step("R_none", SP.Rest(0.0), lane="R_flag", after=None)),
        SP.Move("X_exit", S2, goals=exit2_goals, hand_q=open_q2, after=("R_home1" if (S2 != R and knob("SERIAL", 1)) else None),
                reach_tol=(15.0, 10.0), plan_kw=({"trunk": SL.lean_targets(ctx, LEAN2)} if LEAN2 > 0 else {}),
                step_opts=({"overlap_s": XOVL} if XOVL > 0 else {})) if S2 != R else SP.Raw(Step("X_none", SP.Rest(0.0), lane="X_flag", after=None)),
        SP.Move("X_pre2", S2, goals=lambda c: [pre_pose2(c)], hand_q=open_q2, after=("X_exit" if S2 != R else None), settle=True,
                allow=(("book*",) if S2 == R else ()), plan_kw={"trunk": "search"}),
        SP.Raw(Step("X_seat2", PD.PadSeat(S2, "bookmark", grasp2, "pk2", F_goal=F_GOAL, grip_kw=GKW2, edge_mm=knob("EDGE", 0.5), tries=int(knob("TRIES", 1)), tol=TOL2),
                    lane=S2, after="X_pre2_settle")),
        SP.Raw(Step("X_hold2", PD.PadHold(S2, "bookmark", grasp2, "pk2", F_goal=F_GOAL, **GKW2), lane=S2 + "_hand", after="X_seat2")),
        SP.Move("X_slide", S2, goals=slide_goals, held="bookmark", allow=("bookmark*", "book*", "table*"), T=T_SLIDE, after="X_seat2",
                step_kw={"claims": (S2 + "_arm",)}),
        SP.Raw(Step("X_rel2", SP.Flag("pk2_open"), lane="X_flag", after="X_slide")),
        SP.Move("X_up", S2, goals=up_goals, allow=("bookmark*",), T=0.6, after="X_rel2", step_opts={"overlap_s": -0.45}),
        SP.Raw(Step("X_home", JH.JointHome(S2, T=knob("JH_T", 1.8), trunk=True, retreat="up", scene=("book", "bookmark")), lane=S2, after="X_up")),
    ] + ([SP.Raw(Step("L_follow", FollowTrunk(S2, LQ0, LF0, T_min=LFOL), lane=S2, after=None))] if (LFOL > 0 and LEAN1 > 0 and S2 != R) else [])
      + ([SP.Raw(Step("R_follow", FollowTrunk(R, commanded(ctx, [f"{R}_{j}" for j in ARM]), sum(commanded(ctx, SL.FLEX).values())),
                      lane="R", after="X_up"))] if (LEAN2 > 0 and S2 != R) else []), exit=removed, exit_on="X_home", physics=True)]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))
