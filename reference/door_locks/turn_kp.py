"""door_locks stage A (thumb-turn tab) with the library key pinch (_lib/keypinch.py KeyShape; tab 88.4 deg in the pinch).
A module: plan.py imports steps / keep.
Right hand: index's middle phalanx side on the tab's +x face (finger hanging down in front of the rose plate), thumb pad
on the -x face above the axis, forearm along the door normal; the quarter turn = forearm supination about the spindle."""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _lib import edgepinch as EP  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import keypinch as KP  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

ENV = os.environ.get
S = "R"
X, Y, Z = np.eye(3)
COUPLE = float(ENV("KP_COUPLE", "-0.018"))   # m: thumb pad along the phalanx from the index contact (- = toward the knuckle = up)
LEVER = float(ENV("KP_LEVER", "0.008"))      # m: index contact (capsule centre) below the spindle
DEPTH = float(ENV("KP_DEPTH", "0.0155"))     # m: the pinch point in front of the rose plate's face (tab spans 4..22 mm)
GAP = 0.003                                  # m: index side off the tab's face during the reach
PRE = 0.05
BACK = float(ENV("KP_BACK", "0.005"))    # m: the reach ends this far short along the spindle (a2: arrival tap on the plate 5.6 N)
F_GOAL = float(ENV("KP_F", "8"))
ARC = tuple(float(v) for v in ENV("KP_ARC", "15,30,45,60,75,90,105").split(","))
T_REACH, T_TURN = 1.3, float(ENV("KP_TT", "1.8"))   # 1.6 -> 1.8 (v3 + trunk: thumb tap on the rose 68 -> 48 N)
TURN_DONE = math.radians(float(ENV("KP_DONE", "87")))
ALPHA = float(ENV("KP_ALPHA", "0"))          # deg: the roll axis tilted below the door normal (hand coming from below)


def door(ctx):
    return ctx.info["constants"]["objects"]["door"]


def turn_q(ctx):
    return float(ctx.obs["extra"]["door_turn_q"])


def keep(ctx):
    c, h = np.array([0.0, 0.5, 1.2]), np.array([1.5, 0.5, 1.3])
    return FH.keep_outs(ctx, S, table=False, boxes=[(c, h, ("upper", "forearm"), 0.02, "door_arm"),
                                                    (c, h, ("hand",), 0.005, "door_hand")])


class SetFlag(Skill):
    name = "flag"

    def __init__(self, key):
        self.key, self.claims, self.timeout_s = key, (), 1.0

    def start(self, ctx):
        ctx.blackboard[self.key] = True

    def step(self, ctx):
        return Status.DONE


class Rest(Skill):
    name = "rest"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def plan(ctx, ko):
    t = door(ctx)["turn"]
    th = np.asarray(t["tab_half"], float)
    piv_h = np.asarray(t["pivot_world"], float)
    rose_y = -float(door(ctx)["params"]["rose_depth"])
    piv = np.array([piv_h[0], rose_y - DEPTH, piv_h[2]])           # the point of the spindle the pinch sits on
    thick = 2 * th[0]
    ks = KP.KeyShape.of(ctx, S, couple=COUPLE, oblique_deg=float(ENV('KP_OBL', '8')))
    print("KEYSHAPE index deg", np.round(np.degrees(ks.x_index), 1).tolist(), "fit mm", np.round(ks.fit_mm, 2).tolist(), flush=True)
    for w in (thick, thick + 0.012):
        print("KEYSHAPE w", w, ks.report(w), flush=True)
    a = FH.rot_about(X, math.radians(-ALPHA)) @ Y
    Pg = ks.wrist(piv, X, a, thick, lever=LEVER)
    q_hold, q_open = ks.q(thick), ks.q(thick + 0.012)
    P0 = Pose(Pg.p + X * GAP - Y * BACK, Pg.R)        # the reach ends short of the plate; the seat closes both gaps
    poses = [("pre", Pose(P0.p - Y * PRE, P0.R)), ("grasp", P0)]
    res, rows, q = {}, [], None
    for nm, P in poses:
        sol = FH.solve(ctx, S, P, q_open, ko, seed=q, iters=200 if q is None else 100, restarts=q is None)
        q = FH.arm_q(sol, S, q_open)
        res[nm] = q
        s = sol.summary()
        rows.append(dict(pose=nm, err_mm=round(s["pos_err_final_mm"], 1), err_deg=round(s["rot_err_final_deg"], 1), **KP.arm_row(ctx, S, q)))
    KW = dict(margin_deg=float(ENV("KP_MG", "6")), trunk=ENV("KP_TRUNK", "1") == "1")   # on by default (v3 stance: arm-only no longer reaches)
    knots, trows = KP.roll_knots(ctx, S, Pg, piv, Y, ARC, q_hold, ko, seed=q, **KW)
    if ENV("KP_PROBE"):
        k = ctx.kin
        for i in (0, len(knots) - 2):
            k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(knots[i]); k._fk()
            print("KEYIK knot", ARC[i], "shoulder", np.round(k.shoulder(S), 3).tolist(), "elbow", np.round(k.body_pose("RightForeArm").p, 3).tolist(),
                  "wrist", np.round(k.wrist(S).p, 3).tolist(), {n[2:]: round(math.degrees(v)) for n, v in knots[i].items() if "R_" in n or "spine" in n.lower()}, flush=True)
        k.sync(ctx.obs["mj_qpos"])
    qb = knots[-2] if len(knots) > 1 else knots[-1]
    kb, brows = KP.roll_knots(ctx, S, KP.roll_pose(Pg, piv, Y, 0.0, back=0.04), piv - Y * 0.04, Y, (ARC[-2],), q_open, ko,
                              seed=dict(qb, **q_open), arm_only=False, **KW)
    for r in rows + trows + brows:
        print("KEYIK", r, flush=True)
        ctx.mark(skill="plan", row=str(r))
    return dict(ks=ks, res=res, knots=knots, back=kb[0], piv=piv, thick=thick, q_open=q_open)


def steps(ctx, ko):
    A = plan(ctx, ko)
    ks, res = A["ks"], A["res"]

    def wrist(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"])
        return np.asarray(k.wrist(S).p, float)
    return [
        Step("a_reach", FH.JointPath(S, [res["pre"], res["grasp"]], T_REACH, name="a_reach"), lane=S),
        Step("a_seat", EP.CartPath(S, lambda c: [wrist(c) - X * (GAP + 0.004) + Y * BACK * (GAP + 0.004) / GAP], 0.4, name="a_seat",
                                   until=lambda c: EP.side_forces(c, S, "door_turn")[1] > 0.5), lane=S, after="a_reach"),
        Step("a_pinch", KP.KeyHold(S, ks, "door_turn", "a", t=A["thick"], F_goal=F_GOAL, v_close=0.05, T_open=0.3,
                                   deep=float(ENV("KP_DEEP", "0.012")), k=float(ENV("KP_K", "2e-3"))),
             lane="RH", after="a_seat"),
        Step("a_turn", FH.JointPath(S, A["knots"], T_TURN, claims=(f"{S}_arm",), hold_s=0.3,
                                    until=lambda c: turn_q(c) >= TURN_DONE, name="a_turn"), lane=S, after="a_seat",
             when=lambda c: bool(c.blackboard.get("a_held"))),
        Step("a_open", SetFlag("a_open"), lane=S, after="a_turn"),
        Step("a_back", FH.JointPath(S, [A["back"], res["pre"]], 0.9, name="a_back"), lane=S, after="a_open",
             when=lambda c: bool(c.blackboard.get("a_released"))),
    ], "a_back"


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        ctx.kin.solve_defaults["rhythm"] = True
        ko = keep(ctx)
        if ENV("KP_PROBE"):
            plan(ctx, ko)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        st, last = steps(ctx, ko)
        st += [Step("home", FH.JointHome(S, T=1.6), lane=S, after=last), Step("rest", Rest(1.2), lane="watch", after="home")]
        return Plan(*st)


