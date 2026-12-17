"""B1 transport skills on the fake world of test_skills_reach (no MuJoCo): Lift, Carry, Present, Place, Stabilise."""
from __future__ import annotations

import numpy as np

from hoigenbench.skills.context import Status
from hoigenbench.skills.kin import Pose
from test_skills_reach import FakeShape, FakeWorld, contact, setup_module  # noqa: F401
from test_skills_grasp import GRASP, _contacts


def _held_world():
    w = FakeWorld(hand0=(0.08, 0.20, 0.79), obj0=(0.13, 0.22, 0.74))
    w.held = True
    w.step()
    return w


def test_lift_raises_the_object_and_feeds_the_planned_load():
    from hoigenbench.skills.transport import Lift
    w = _held_world()
    lift = Lift("R", "cup", dz=0.08, T=0.8)
    acc = []
    lift.start(w.ctx)
    st = Status.RUNNING
    for _ in range(180):
        w.step()
        st = lift.step(w.ctx)
        acc.append(np.asarray(w.ctx.blackboard["a_planned_cup"]))
        if st != Status.RUNNING:
            break
    assert st == Status.DONE
    assert abs(w.obj_p[2] - 0.82) < 0.004
    acc = np.array(acc)
    assert acc[:, 2].max() > 0.5 and acc[:, 2].min() < -0.5    # up then braking: a min-jerk 8 cm lift in 0.8 s
    assert lift.t_expected_end is not None


def test_carry_arrives_and_present_holds():
    from hoigenbench.skills.transport import Carry, Present
    w = _held_world()
    goal = Pose(np.array([0.05, 0.12, 0.80]), np.eye(3))
    c = Carry("R", "cup", goal=lambda ctx: goal, T=1.0)
    assert w.run(c, 4.0) == Status.DONE
    assert np.linalg.norm(w.obj_p - goal.p) < 0.01
    goal2 = Pose(np.array([0.00, 0.10, 0.84]), np.eye(3))
    p = Present("R", "cup", goal=lambda ctx: goal2, T=0.8)
    assert w.run(p, 3.0) == Status.RUNNING                     # never DONE by itself
    assert np.linalg.norm(w.obj_p - goal2.p) < 0.01


def test_place_lowers_until_support_contact():
    from hoigenbench.skills.transport import Place
    w = _held_world()
    w.obj_p = w.obj_p + np.array([0.0, 0.0, 0.08])
    w._rel = None
    w.step()
    pl = Place("R", "cup", spot_xy=(0.10, 0.18), T=0.8)
    pl.start(w.ctx)
    st = Status.RUNNING
    for _ in range(360):
        if w.held and w.obj_p[2] <= 0.7405:                    # the support takes the object
            w.held = False
            w.contacts = [contact("cup", "table", 2.0)]
        w.step()
        st = pl.step(w.ctx)
        if st != Status.RUNNING:
            break
    assert st == Status.DONE
    assert np.linalg.norm(w.obj_p[:2] - [0.10, 0.18]) < 0.005
    assert w.cmd.stiffness[1] < 1.0                            # compliant arm for the set-down
    assert any(r.get("event") == "touch" for r in w.ctx.log)


def test_stabilise_holds_and_flags():
    from hoigenbench.skills.transport import Stabilise
    w = FakeWorld(hand0=(0.08, 0.20, 0.79))
    w.contacts = _contacts(GRASP)
    w.step()
    s = Stabilise("R", "cup", FakeShape(), hold_N=4.0, stiff_arm=0.5)
    s.start(w.ctx)
    assert s.sub is None                                       # already round the object: straight to the hold
    for _ in range(60):
        w.step()
        assert s.step(w.ctx) == Status.RUNNING
    assert w.ctx.blackboard["stabilised_cup"] is True
    assert w.cmd.stiffness[1] == 0.5
    s.stop(w.ctx)
    assert w.ctx.blackboard["stabilised_cup"] is False
