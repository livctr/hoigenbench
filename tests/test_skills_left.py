"""Left-hold additions on fake worlds (no MuJoCo): Hold's finger pull-in and thumb share, Present's free
turn about the object's axis (transport.best_yaw), Lift's lean, CounterTwist riding on the holder's track.
Physics: hoigenbench/validation/adl_left_harness.py (results/adl/left)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from hoigenbench.skills.context import Status
from hoigenbench.skills.kin import IKSolution
from test_skills_reach import NAMES, FakeKin, FakeShape, FakeWorld, contact, setup_module  # noqa: F401

GRASP = [("RightHand", 3.0), ("RightHandThumb3", 3.0), ("RightHandMiddle3", 2.0), ("RightHandRing3", 2.0),
         ("RightHandPinky3", 1.0)]


def _held_world():
    w = FakeWorld(hand0=(0.10, 0.10, 0.80))
    hs = FakeShape()
    w.cmd.grip[:] = 0.1
    w.cmd.targets[[NAMES.index(n) for n in hs.at(1.0)]] = list(hs.at(1.0).values())
    w.contacts = [contact(a, "cup", F) for a, F in GRASP]
    return w, hs


def test_hold_pull_in_moves_the_finger_force_distally_and_thumb_alpha_lightens_the_thumb():
    from hoigenbench.skills.grasp import Hold
    w0, hs = _held_world()
    h0 = Hold("R", "cup", hs, mass_kg=0.2)
    assert w0.run(h0, 1.0) == Status.RUNNING
    w1, _ = _held_world()
    h1 = Hold("R", "cup", hs, mass_kg=0.2, pull_in={"mcp": -0.2, "curl": 0.3}, thumb_alpha=0.0)
    assert w1.run(h1, 1.0) == Status.RUNNING
    q0 = {n: w0.cmd.targets[NAMES.index(n)] for n in hs.at(1.0)}
    q1 = {n: w1.cmd.targets[NAMES.index(n)] for n in hs.at(1.0)}
    assert q1["R_middle_mcp_flex"] == pytest.approx(q0["R_middle_mcp_flex"] - 0.2, abs=0.02)
    assert q1["R_middle_curl"] == pytest.approx(q0["R_middle_curl"] + 0.3, abs=0.02)
    # thumb_alpha 0: the thumb's target stays at its measured contact posture (no squeeze past it)
    assert q1["R_thumb_cmc_flex"] < q0["R_thumb_cmc_flex"] + 1e-9
    assert q1["R_thumb_cmc_flex"] == pytest.approx(hs.at(1.0)["R_thumb_cmc_flex"], abs=1e-6)


class YawKin(FakeKin):
    """IK that reaches every goal; its wrist flexion = the goal's turn about world z (so mid-range = turn 0)."""

    def reachable(self, side, goal, **kw):
        sol = self.solve(side, goal, **kw)
        yaw = math.atan2(goal.R[1, 0], goal.R[0, 0])
        sol.targets["R_wrist_flex"] = yaw
        return sol


def test_best_yaw_picks_the_turn_that_centres_the_wrist():
    from hoigenbench.skills.reach import ArmDriver
    from hoigenbench.skills.transport import best_yaw, rot_z
    w = FakeWorld(hand0=(0.10, 0.10, 0.80))
    w.kin = w.ctx.kin = YawKin(w)
    w.kin.set_commanded(w.cmd.targets)
    w.info["joint_names"] = ["R_wrist_flex"]
    w.info["joint_ranges"] = [[-1.2, 1.2]]
    w.obs["mj_qpos"] = np.zeros(3)
    drv = ArmDriver.of(w.ctx, "R")
    drv.claim(object())
    drv.capture(w.ctx, "cup")
    R_g = rot_z(70.0)                                  # a goal whose own turn would bend the wrist by 70 deg
    R, rep = best_yaw(w.ctx, "R", drv, w.obj_p + [0.0, 0.0, 0.1], R_g, w_turn=0.0, w_palm_up=0.0, step_deg=10.0)
    turn = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    assert abs(turn) <= 10.0 + 1e-6                    # the chosen turn brings the wrist back near mid-range
    assert np.allclose(R[:, 2], R_g[:, 2])             # only the turn about the object's own axis changes


def test_lift_lean_tilts_the_top_away_from_the_palm():
    from hoigenbench.skills.reach import ArmDriver
    from hoigenbench.skills.transport import Lift
    w = FakeWorld(hand0=(0.10, 0.10, 0.80))
    w.cmd.targets[3:6] = [math.pi / 2, 0.0, 0.0]     # palm normal (-z of the hand) horizontal, facing +y
    w.step()
    w.held = True
    lf = Lift("R", "cup", dz=0.05, T=0.5, lean_deg=12.0)
    lf.start(w.ctx)
    drv = ArmDriver.of(w.ctx, "R")
    _, R_end = drv.track.at(10.0)
    palm_n = -w.wrist_cmd().R[:, 2]
    palm_n[2] = 0.0
    palm_n /= np.linalg.norm(palm_n)
    ax = R_end[:, 2]
    assert math.degrees(math.acos(ax[2])) == pytest.approx(12.0, abs=0.5)
    assert float(ax[:2] @ palm_n[:2]) > 0.0           # the top leans the way the palm faces (palm on the low side)


def test_counter_twist_rides_on_the_holders_object_track():
    from hoigenbench.skills import motion as M
    from hoigenbench.skills.reach import ArmDriver
    from hoigenbench.skills.twist import CounterTwist
    from test_skills_twist import AzKin, make_ctx
    ctx = make_ctx(AzKin())
    o = ctx.scene.obj("bottle")
    drv = ArmDriver.of(ctx, "L")
    drv.mode, drv.obj = "object", "bottle"
    p0, R0 = np.asarray(o.pos, float), np.eye(3)
    drv.track = M.PoseTrack(p0, R0)
    ct = CounterTwist("L", "bottle", None, deg=20.0, lid="cap", ride=True, announce_frac=0.5)
    assert ct.claims == ()                             # it rides: the holder keeps the arm
    ct.start(ctx)
    assert ctx.blackboard["counter_twist_deg_cap"] == pytest.approx(10.0)
    ctx.blackboard["stroke_phase"], ctx.blackboard["stroke_T"] = "loaded", 0.5
    for i in range(60):
        ctx.t = i / 60
        ct.step(ctx)
    _, R = drv.track.at(ctx.t)
    ax = np.asarray(o.axis, float)
    ang = math.degrees(math.atan2(R[1, 0], R[0, 0])) if abs(ax[2]) > 0.99 else None
    assert ang == pytest.approx(-20.0, abs=0.5)       # turned against the lid's anticlockwise stroke
    ctx.blackboard["stroke_phase"] = "back"
    for i in range(60):
        ctx.t += 1 / 60
        ct.step(ctx)
    _, R = drv.track.at(ctx.t)
    assert math.degrees(math.atan2(R[1, 0], R[0, 0])) == pytest.approx(0.0, abs=0.5)
    ct.stop(ctx)
    assert "counter_twist_deg_cap" not in ctx.blackboard


def test_place_keeps_lowering_slowly_until_the_support_carries_the_object():
    from hoigenbench.skills.reach import ArmDriver
    from hoigenbench.skills.transport import Place
    w = FakeWorld(hand0=(0.10, 0.10, 0.80))
    w.held = True
    pl = Place("R", "cup", spot_xy=(0.13, 0.22), T=0.4, down_T=0.3, seek_down_mm_s=10.0, seek_down_max_mm=30.0)
    assert w.run(pl, 1.5) == Status.RUNNING           # nothing touches: no "placed"
    drv = ArmDriver.of(w.ctx, "R")
    z_goal = pl.down[2]
    z_now = drv.track.at(w.t)[0][2]
    assert 0.004 < z_goal - z_now <= 0.030 + 1e-6      # lowered past the planned depth, slowly and bounded
    w.contacts = [contact("cup", "table", 2.0)]
    z0 = drv.track.at(w.t)[0][2]
    w.run(pl, 0.3, start=False)
    assert drv.track.at(w.t)[0][2] == pytest.approx(z0, abs=5e-4)   # touched: no more seeking (one tick in flight)
