"""The bench protocol: the steps the bench appends after a family's grasp (API.md section 3).

    plan = protocol.bench_plan(gs, name, side, ctx, start)      # gs: api.GraspSteps; start: {xy, yaw_deg}

grasped -> bench_lift (the object 10 cm straight up, its attitude kept, 0.8 s) -> bench_hold (3 s at the lift pose,
closed loop) -> bench_shake (15 cm sideways toward the body midline) -> bench_turn (a 30 deg wrist turn: the object
rotated about the forearm direction through the wrist, i.e. supination of the right hand / pronation of the left by
the same sign convention) -> bench_unturn (back) -> place back at the start spot (the family's `place`, else
skills.transport.Place, upright) -> bench_flag (raises the release flag: the family's hold ends) -> the family's
release -> bench_home (skills.reach.Home with the trunk).

Every step here is a library skill (skills/transport.py Carry and Place, skills/reach.py Home); goals are functions of
the context (the object's measured pose, the hand link's pose from obs). Tolerances are loose on purpose: a Carry step
fails only when the object is more than 6 cm / 35 deg off its goal 2 s after the movement should have ended; for the
hold, shake and turn steps that failure is skipped (an arm a few cm short of a bench pose is not a drop: the family's
hold step fails, and aborts the plan, when the object really leaves the hand); a failed lift aborts. The turn is
computed from the object's and the hand's measured poses when it starts (the shake may end short), the unturn from
those when it starts. The metrics judge the stages from the log, not from the step status.
The numbers below are the bench contract's protocol (chosen, not validated).
"""
from __future__ import annotations

import math

import numpy as np

from . import api

LIFT_T = 0.8              # s
TURN_T = 0.5              # s, each way
TOL_M = 0.06              # m   (Carry tolerance: see the module docstring)
TOL_DEG = 35.0            # deg
HOLD_TOL_DEG = 30.0


class SetFlag:
    """A step that sets ctx.blackboard[key] = True and is DONE at once; claims nothing (a protocol marker)."""

    def __new__(cls, key: str):
        from hoigenbench.skills.context import Skill, Status

        class _SetFlag(Skill):
            name = "set_flag"
            claims = ()
            timeout_s = None

            def __init__(self, k):
                self.key = k

            def start(self, ctx):
                ctx.blackboard[self.key] = True
                ctx.mark(skill=self.name, event="set", key=self.key)

            def step(self, ctx):
                ctx.blackboard[self.key] = True
                return Status.DONE

        return _SetFlag(key)


def _rot(axis, deg: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def hand_pose(ctx, side: str) -> tuple[np.ndarray, np.ndarray]:
    from hoigenbench.skills.reach import hand_link, link_pose
    return link_pose(ctx, hand_link(side))


def carry_step(name: str, side: str, obj: str, goal, *, after: str, T: float | None = None,
               hold_T: float | None = 0.0, overlap_s: float = 0.0):
    """The default transport: skills.transport.Carry of the OBJECT frame to goal(ctx) (a kin.Pose)."""
    from hoigenbench.skills.executor import Step
    from hoigenbench.skills.transport import Carry
    return Step(name, Carry(side, obj, goal=goal, T=T, hold_T=hold_T, tol_m=TOL_M, tol_deg=TOL_DEG), lane=side,
                after=after, overlap_s=overlap_s)


def _skip_on_fail(step):
    """Hold / shake / turn steps: an arm that falls a few cm short of a bench pose is not a dropped object (the family's
    hold step fails, and aborts the plan, when the object leaves the hand): the protocol goes on to the place."""
    from hoigenbench.skills.executor import Skip
    step.on_fail = Skip()
    return step


def place_steps(name: str, side: str, obj: str, spot_xy, yaw_deg: float | None, *, after: str) -> list:
    """The default place: skills.transport.Place at the start spot, upright (the catalog's rest attitude)."""
    from hoigenbench.skills.executor import Step
    from hoigenbench.skills.transport import Place
    return [Step(name, Place(side, obj, spot_xy=[float(spot_xy[0]), float(spot_xy[1])], trunk=False), lane=side,
                 after=after, overlap_s=0.2)]


def _frozen(key: str, fn):
    """goal(ctx) computed once (on first use) and cached on the blackboard."""
    def goal(c):
        bb = c.blackboard
        if key not in bb:
            bb[key] = fn(c)
        return bb[key]
    return goal


def bench_steps(gs: api.GraspSteps, name: str, side: str, ctx, start: dict) -> list:
    """The protocol steps (lift .. home) for a family's GraspSteps; `start` = {xy, yaw_deg} of the object's start."""
    from hoigenbench.skills.executor import Step
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.reach import Home
    P = api.STEP_PREFIX_BENCH
    grasped = gs.grasped(side)
    transport = gs.transport or (lambda n, goal, *, after, T=None, hold_T=0.0:
                                 carry_step(n, side, name, goal, after=after, T=T, hold_T=hold_T))
    sgn = 1.0 if side == "R" else -1.0          # sideways toward the midline: -x for the right hand, +x for the left

    def lift_pose(c):
        o = c.scene.obj(name)
        return Pose(np.asarray(o.pos, float) + np.array([0.0, 0.0, api.LIFT_DZ]), np.asarray(o.R, float).copy())

    lift_goal = _frozen(f"{P}lift_goal_{name}", lift_pose)

    def shake_pose(c):
        g = lift_goal(c)
        return Pose(np.asarray(g.p, float) + np.array([-sgn * api.SHAKE_DX, 0.0, 0.0]), np.asarray(g.R, float).copy())

    shake_goal = _frozen(f"{P}shake_goal_{name}", shake_pose)

    def turn_pose(c):
        # from where the object and the hand ARE when the turn starts (the shake may have ended a few cm short)
        o = c.scene.obj(name)
        hp, hR = hand_pose(c, side)
        # the forearm direction ~ the hand link's distal axis (hand frame: fingers -x right, +x left), horizontal
        ax = -hR[:, 0] if side == "R" else hR[:, 0]
        ax = ax - np.array([0.0, 0.0, ax[2]]) if abs(ax[2]) < 0.9 else ax
        Rt = _rot(ax, sgn * api.SHAKE_TURN_DEG)
        return Pose(hp + Rt @ (np.asarray(o.pos, float) - hp), Rt @ np.asarray(o.R, float))

    def unturn_pose(c):
        hp, hR = hand_pose(c, side)
        o = c.scene.obj(name)
        ax = -hR[:, 0] if side == "R" else hR[:, 0]
        ax = ax - np.array([0.0, 0.0, ax[2]]) if abs(ax[2]) < 0.9 else ax
        Rt = _rot(ax, -sgn * api.SHAKE_TURN_DEG)
        return Pose(hp + Rt @ (np.asarray(o.pos, float) - hp), Rt @ np.asarray(o.R, float))

    turn_goal = _frozen(f"{P}turn_goal_{name}", turn_pose)
    unturn_goal = _frozen(f"{P}unturn_goal_{name}", unturn_pose)

    steps = [
        transport(f"{P}lift", lift_goal, after=grasped, T=LIFT_T, hold_T=0.0),
        _skip_on_fail(transport(f"{P}hold", lift_goal, after=f"{P}lift", T=0.3, hold_T=api.HOLD_S)),
        _skip_on_fail(transport(f"{P}shake", shake_goal, after=f"{P}hold", T=None, hold_T=0.0)),
        _skip_on_fail(transport(f"{P}turn", turn_goal, after=f"{P}shake", T=TURN_T, hold_T=0.2)),
        _skip_on_fail(transport(f"{P}unturn", unturn_goal, after=f"{P}turn", T=TURN_T, hold_T=0.0)),
    ]
    place = gs.place or (lambda n, spot_xy, yaw_deg, *, after: place_steps(n, side, name, spot_xy, yaw_deg, after=after))
    pl = list(place(f"{P}place", start["xy"], start.get("yaw_deg"), after=f"{P}unturn"))
    steps += pl
    last_place = [s.name for s in steps if s.lane == side][-1]
    steps.append(Step(f"{P}flag", SetFlag(api.release_key(name)), lane="bench", after=last_place))
    rel = list(gs.release(f"{P}flag"))
    steps += rel
    last = [s.name for s in rel if s.lane == side]
    # for the evaluator: which steps place and which release (arm lane)
    gs.meta.setdefault("bench", {}).update({"place_steps": [s.name for s in pl if s.lane == side],
                                            "release_steps": [s.name for s in rel if s.lane == side]})
    steps.append(Step(f"{P}home", Home(side, trunk=True), lane=side, after=last[-1] if last else f"{P}flag",
                      overlap_s=0.2))
    return steps


def bench_plan(gs: api.GraspSteps, name: str, side: str, ctx, start: dict):
    from hoigenbench.skills.executor import Plan
    return Plan(*gs.all_steps(), *bench_steps(gs, name, side, ctx, start))


def grasp_only_plan(gs: api.GraspSteps, name: str, side: str, ctx, hold_s: float = 1.0):
    """The family's grasp alone (no lift): for debugging a pickup. The hold ends hold_s after the grasped step."""
    from hoigenbench.skills.executor import Plan, Step
    from hoigenbench.harness.plan import Wait
    P = api.STEP_PREFIX_BENCH
    st = [Step(f"{P}wait", Wait(hold_s), lane="bench", after=gs.grasped(side)),
          Step(f"{P}flag", SetFlag(api.release_key(name)), lane="bench", after=f"{P}wait")]
    return Plan(*gs.all_steps(), *st)


# ---- fixtures: grasp the handle, open, hold, close, release (the fixture builders; API.md section 3b) ---------------
ACTUATE_T = 1.2           # s for each movement of the default actuate


def fixture_const(ctx, name: str) -> dict:
    """The fixture's constants (objects/fixtures.py): joint {type slide|hinge, axis_world, pivot_world, range, q_closed},
    handle_pose0, ...; the joint's q is obs extra f"{name}_q"."""
    c = ((ctx.info.get("constants") or {}).get("objects") or {}).get(name) or {}
    j = c.get("joint") or {}
    if j.get("type") not in ("slide", "hinge"):
        raise ValueError(f"{name}: constants.joint.type slide | hinge needed for the actuate protocol (got {j.get('type')})")
    return c


def fixture_joint(ctx, name: str) -> dict:
    return fixture_const(ctx, name)["joint"]


def q_closed(j: dict) -> float:
    return float(j.get("q_closed", j.get("q0", (j.get("range") or [0.0])[0])))


def q_open(obj: dict, const: dict) -> float:
    """Where the protocol opens the fixture to: the entry's `actuate.q_open` if given, else the per-type rule
    (api.FIXTURE_OPEN: drawer +0.10 m, cabinet_door +30 deg, lever its range's upper stop, knob +90 deg), else 80 % of
    the range from q_closed; clipped to the joint range."""
    j = const["joint"]
    a = obj.get("actuate") or {}
    lo, hi = (float(v) for v in j.get("range", (0.0, 0.0)))
    qc = q_closed(j)
    if a.get("q_open") is not None:
        q = float(a["q_open"])
    else:
        rule = api.FIXTURE_OPEN.get(str(const.get("fixture") or ""))
        if rule and rule[0] == "delta":
            q = qc + float(rule[1]) * (1.0 if hi - qc >= qc - lo else -1.0)
        elif rule and rule[0] == "range_hi":
            q = hi if abs(hi - qc) >= abs(lo - qc) else lo
        else:
            q = qc + 0.8 * ((hi - qc) if abs(hi - qc) >= abs(qc - lo) else (lo - qc))
    return float(min(max(q, lo), hi))


def handle_pose(ctx, name: str, q: float):
    """kin.Pose of the handle frame at joint displacement q: fixtures.handle_pose_at (pure geometry from the constants)
    when available, else the measured handle moved along the joint by q - q_now."""
    from hoigenbench.skills.kin import Pose
    const = fixture_const(ctx, name)
    try:
        from hoigenbench.sim.objects.fixtures import handle_pose_at
        p, R = handle_pose_at(const, float(q))
        return Pose(np.asarray(p, float), np.asarray(R, float))
    except Exception:                                               # noqa: BLE001
        j = const["joint"]
        q_now = float((ctx.obs.get("extra") or {}).get(f"{name}_q", q_closed(j)))
        return actuated_pose(ctx, name, float(q) - q_now)


def actuated_pose(ctx, name: str, dq: float):
    """The handle frame moved along its joint by dq (m for a slide, rad for a hinge) from where it is now."""
    from hoigenbench.skills.kin import Pose
    j = fixture_joint(ctx, name)
    o = ctx.scene.obj(name)
    ax = np.asarray(j["axis_world"], float)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
    if j["type"] == "slide":
        return Pose(np.asarray(o.pos, float) + ax * float(dq), np.asarray(o.R, float).copy())
    piv = np.asarray(j["pivot_world"], float)
    Rt = _rot(ax, math.degrees(float(dq)))
    return Pose(piv + Rt @ (np.asarray(o.pos, float) - piv), Rt @ np.asarray(o.R, float))


def _pose_now(ctx, name: str):
    from hoigenbench.skills.kin import Pose
    o = ctx.scene.obj(name)
    return Pose(np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy())


def default_actuate(side: str, name: str):
    """actuate(step_name, q_target, *, after, T=None) -> [Step]: a closed-loop Carry of the handle frame to its pose at
    q_target (skills.transport.Carry; the handle is the logged object), the bench's default when the family has none."""
    def actuate(n, q_target, *, after, T=None):
        goal = _frozen(f"bench_actuate_goal_{n}", lambda c: handle_pose(c, name, q_target))
        return [carry_step(n, side, name, goal, after=after, T=T or ACTUATE_T, hold_T=0.0)]
    return actuate


def actuate_steps(gs: api.GraspSteps, obj: dict, name: str, side: str, ctx) -> list:
    """bench_open (actuate to q_open) -> bench_ahold (1 s) -> bench_close (actuate to q_closed) -> bench_flag -> the
    family's release -> bench_home."""
    from hoigenbench.skills.executor import Step
    from hoigenbench.skills.reach import Home
    P = api.STEP_PREFIX_BENCH
    grasped = gs.grasped(side)
    const = fixture_const(ctx, name)
    qo, qc = q_open(obj, const), q_closed(const["joint"])
    act0 = gs.actuate or default_actuate(side, name)

    def act(step_name, q, *, after):
        """Contract: actuate(step_name, q_target, *, after, T=None) (the object is the one the GraspSteps were made
        for). A callable that takes `step_name=` as a keyword gets (object name, q, after=, step_name=) instead."""
        import inspect
        try:
            kw = "step_name" in inspect.signature(act0).parameters
        except (TypeError, ValueError):
            kw = False
        return list(act0(name, q, after=after, step_name=step_name) if kw else act0(step_name, q, after=after))

    opn = list(act(f"{P}open", qo, after=grasped))
    last_open = [s.name for s in opn if s.lane == side][-1]
    transport = gs.transport or (lambda n, goal, *, after, T=None, hold_T=0.0:
                                 carry_step(n, side, name, goal, after=after, T=T, hold_T=hold_T))
    here = _frozen(f"{P}ahold_goal_{name}", lambda c: _pose_now(c, name))
    # hold open 1 s closed-loop on the handle (an unclaimed arm below the table top would rest at lower stiffness)
    steps = opn + [_skip_on_fail(transport(f"{P}ahold", here, after=last_open, T=0.2, hold_T=api.FIXTURE_HOLD_S))]
    cls = [_skip_on_fail(s) for s in act(f"{P}close", qc, after=f"{P}ahold")]
    steps += cls
    last_close = [s.name for s in cls if s.lane == side][-1]
    steps.append(Step(f"{P}flag", SetFlag(api.release_key(name)), lane="bench", after=last_close))
    rel = list(gs.release(f"{P}flag"))
    steps += rel
    last = [s.name for s in rel if s.lane == side]
    steps.append(Step(f"{P}home", Home(side, trunk=True), lane=side, after=last[-1] if last else f"{P}flag",
                      overlap_s=0.2))
    gs.meta.setdefault("bench", {}).update({"protocol": "actuate", "q_open": qo, "q_closed": qc,
                                            "open_steps": [s.name for s in opn if s.lane == side],
                                            "close_steps": [s.name for s in cls if s.lane == side], "place_steps": [],
                                            "release_steps": [s.name for s in rel if s.lane == side]})
    return steps
