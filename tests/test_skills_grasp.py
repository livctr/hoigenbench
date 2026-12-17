"""B1 grasp skills on the fake world of test_skills_reach (no MuJoCo): WrapGrasp, Hold, Release."""
from __future__ import annotations

import numpy as np

from hoigenbench.skills.context import GRIPS, Status
from test_skills_reach import NAMES, FakeShape, FakeWorld, contact, setup_module  # noqa: F401

GRASP = [("RightHand", 1.5), ("RightHandThumb3", 1.0), ("RightHandMiddle3", 1.0), ("RightHandRing3", 0.8),
         ("RightHandPinky3", 0.7)]


def _contacts(pairs, obj="cup"):
    return [contact(a, obj, F) for a, F in pairs]


def test_wrapgrasp_seeks_then_closes_on_palm_contact():
    from hoigenbench.skills.grasp import WrapGrasp
    w = FakeWorld(hand0=(0.10, 0.10, 0.80))
    hs = FakeShape()
    g = WrapGrasp("R", "cup", hs, close_T=0.6, seek_mm_s=20.0)
    g.start(w.ctx)
    p0 = w.wrist_cmd().p.copy()
    for _ in range(30):                                     # 0.5 s: no contact -> seeking in, hand at the preshape
        w.step()
        assert g.step(w.ctx) == Status.RUNNING
    moved = w.wrist_cmd().p - p0
    assert 0.006 < -moved[2] < 0.012                        # ~20 mm/s along the approach direction (hand -z = down here)
    assert abs(w.cmd.targets[NAMES.index("R_middle_mcp_flex")] - hs.at(0.0)["R_middle_mcp_flex"]) < 1e-6
    w.contacts = _contacts([("RightHand", 1.5)])            # the palm meets the object -> closure starts
    w.step()
    g.step(w.ctx)
    assert g.phase == "close"
    st = Status.RUNNING
    for k in range(120):
        if k == 20:
            w.contacts = _contacts(GRASP)
        w.step()
        st = g.step(w.ctx)
        if st != Status.RUNNING:
            break
    assert st == Status.DONE
    bb = w.ctx.blackboard
    assert {"grasp_T_cup", "q_contact_cup", "grasp_shape_cup"} <= set(bb)
    assert w.cmd.grip[GRIPS.index("R_thumb")] == 0.05       # thumb drops to its holding effort
    assert w.cmd.grip[GRIPS.index("R_index")] == 0.05       # idle channel at the floor
    assert w.cmd.targets[NAMES.index("R_middle_mcp_flex")] > hs.at(0.7)["R_middle_mcp_flex"]


def test_wrapgrasp_fails_when_fingers_never_land():
    from hoigenbench.skills.grasp import WrapGrasp
    w = FakeWorld(hand0=(0.10, 0.10, 0.80))
    g = WrapGrasp("R", "cup", FakeShape(), close_T=0.5)
    w.contacts = _contacts([("RightHand", 2.0)])
    st = w.run(g, 4.0)
    assert st == Status.FAILED


def test_hold_lowers_an_excess_grip_and_detects_a_drop():
    from hoigenbench.skills.grasp import Hold
    w = FakeWorld(hand0=(0.10, 0.10, 0.80))
    hs = FakeShape()
    w.cmd.grip[:] = 0.3
    w.cmd.targets[[NAMES.index(n) for n in hs.at(2.0)]] = list(hs.at(1.6).values())
    w.contacts = _contacts([(a, 12.0) for a, _ in GRASP])  # 60 N on a 0.2 kg object: far above the goal
    h = Hold("R", "cup", hs, mass_kg=0.2)
    st = w.run(h, 1.5)
    assert st == Status.RUNNING
    assert w.cmd.grip[GRIPS.index("R_middle")] < 0.3       # the regulator brought the effort down
    assert w.cmd.grip[GRIPS.index("R_index")] == 0.3       # a channel outside the shape is untouched
    w.contacts = []                                        # the object leaves the hand
    st = w.run(h, 1.0, start=False)
    assert st == Status.FAILED


def test_release_opens_ramps_grip_and_backs_off():
    from hoigenbench.skills.grasp import Release
    w = FakeWorld(hand0=(0.10, 0.10, 0.80))
    hs = FakeShape()
    w.cmd.grip[:] = 0.3
    w.contacts = _contacts(GRASP)
    r = Release("R", "cup", hs, T=0.5, back_off=0.04, up=0.02)
    r.start(w.ctx)
    p0 = w.wrist_cmd().p.copy()
    st = Status.RUNNING
    for k in range(240):
        if k == 25:
            w.contacts = []
        w.step()
        st = r.step(w.ctx)
        if st != Status.RUNNING:
            break
    assert st == Status.DONE
    assert np.allclose(w.cmd.grip[:5], 0.05)
    d = w.wrist_cmd().p - p0
    assert np.linalg.norm(d) > 0.05 and d[2] > 0.03          # withdrew (away from the object and the palm) and up
    assert w.cmd.stiffness[1] == 0.9
