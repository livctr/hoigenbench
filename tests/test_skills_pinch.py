"""TripodPinch / PinchCarry on a fake context (no MuJoCo): contact-gated per-digit close, the disturbance guard,
the carry's object-frame control and force floor. The physics harness is hoigenbench/validation/adl_b2_harness.py."""
from __future__ import annotations

import numpy as np
import pytest

from hoigenbench.skills import _b2util as U
from hoigenbench.skills.context import Command, GRIPS, STIFF, SkillContext, Status
from hoigenbench.skills.kin import IKSolution, Pose
from hoigenbench.skills.pinch import PinchCarry, TripodPinch

FING = ("thumb", "index", "middle", "ring", "little")
TIP = {"thumb": "RightHandThumb3", "index": "RightHandIndex4", "middle": "RightHandMiddle4"}


def fake_info():
    hand = [f"R_{f}_{j}" for f in FING for j in ("mcp_flex", "curl")]
    arm = [f"R_{j}" for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")]
    names = arm + hand
    return {"actuator_names": names, "init_targets": np.zeros(len(names)), "control_hz": 60,
            "grip_channels": {"names": list(GRIPS), "min_effective": 0.05, "range": [0, 1]},
            "link_names": ["RightHand"] + list(TIP.values()), "object_names": ["cap", "table_obj"],
            "joint_names": hand, "tendon_actuators": [], "actuators": [{"name": n, "kind": "joint", "target": n} for n in names],
            "constants": {"table": {"z_top": 0.74, "polygon": [[-0.6, 0], [0.6, 0], [0.6, 0.8], [-0.6, 0.8]]},
                          "objects": {"cap": {"entity": "cap", "R_cap": 0.0152, "height": 0.016, "mass": 0.003,
                                              "h_free": 0.1875, "phi_eng": 6.8068}}, "particles": {}}}


class FakeShape:
    kind, side, radius = "tripod", "R", 0.0152
    options = {"h": 0.011}
    channels = ("R_thumb", "R_index", "R_middle")
    idle = ("R_ring", "R_little")

    def at(self, a, roll=None):
        return {f"R_{f}_{j}": float(a) for f in ("thumb", "index", "middle") for j in ("mcp_flex", "curl")}

    def wrist_for(self, obj, region=(0.011, 0.0), standoff=0.0):
        axis = np.asarray(obj.axis, float)
        return Pose(np.asarray(obj.base, float) + axis * (0.1 + standoff), np.eye(3))


class FakeKin:
    """The 'arm' is perfect: the commanded wrist is wherever the last solve asked."""

    def __init__(self):
        self.p = np.array([0.1, 0.0, 0.95])
        self.R = np.eye(3)

    def sync(self, q):
        pass

    def set_commanded(self, targets):
        pass

    def wrist(self, side):
        return Pose(self.p.copy(), self.R.copy())

    def solve(self, side, goal, **kw):
        self.p, self.R = np.asarray(goal.p, float).copy(), np.asarray(goal.R, float).copy()
        return IKSolution(True, 0.0, 0.0, {"R_elbow_flex": 1.0})


class FakeHand:
    def measured(self, obs):
        return {f"R_{f}_{j}": 0.0 for f in FING for j in ("mcp_flex", "curl")}


class World:
    """A cap on the table at (0.2, 0.1); tips 'touch' it when the wrist is within touch_s of the contact pose and the
    finger's closure a_f >= a_touch[finger]."""

    def __init__(self, a_touch=None, forces=None):
        self.info = fake_info()
        self.ctx = SkillContext(info=self.info, dt=1 / 60)
        from hoigenbench.validation.adl_b2_harness import B2Scene
        self.ctx.scene = B2Scene(self.info)
        self.ctx.kin = FakeKin()
        self.ctx.hands = {"R": FakeHand()}
        nu = len(self.info["actuator_names"])
        self.ctx.cmd = Command(np.zeros(nu), np.ones(len(STIFF)), np.ones(len(GRIPS)), {n: i for i, n in enumerate(self.info["actuator_names"])})
        self.cap = np.array([0.2, 0.1, 0.74])
        self.cap_q = np.array([1.0, 0, 0, 0])
        self.a_touch = a_touch or {"thumb": 1.0, "index": 0.8, "middle": 1.25}
        self.forces = forces or {"thumb": 1.0, "index": 1.0, "middle": 1.0}
        self.t = 0.0
        self.held = False

    def obs(self):
        k = self.ctx.kin
        hand_p = k.p
        contacts = []
        if self.held:        # the cap rides with the hand
            self.cap = hand_p - np.array([0, 0, 0.1])
        near = abs(float((hand_p - (self.cap + np.array([0, 0, 0.1])))[2])) < 0.003
        idx = self.ctx.cmd.index
        for f, link in TIP.items():
            a_f = float(self.ctx.cmd.targets[idx[f"R_{f}_mcp_flex"]])
            if (near and a_f >= self.a_touch[f]) or self.held:
                az = {"thumb": -90, "index": 30, "middle": 150}[f]
                pt = self.cap + 0.0152 * np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0]) + [0, 0, 0.011]
                contacts.append({"a": link, "b": "cap", "force": self.forces[f], "point": pt, "normal": np.zeros(3)})
        return {"t": self.t, "contacts": contacts, "obj_pos": [self.cap, np.zeros(3)], "obj_quat": [self.cap_q, [1, 0, 0, 0]],
                "obj_vel": [np.zeros(6), np.zeros(6)], "link_pos": [hand_p] + [hand_p] * 3, "link_quat": [[1, 0, 0, 0]] * 4,
                "extra": {}, "qpos": np.zeros(len(self.info["joint_names"])), "tendon_length": np.zeros(0),
                "grip": self.ctx.cmd.grip.copy(), "particles": None}

    def run(self, skill, seconds, start=True):
        if start:
            self.ctx.obs = self.obs()
            self.ctx.scene.update(self.ctx.obs)
            skill.start(self.ctx)
        st = Status.RUNNING
        for _ in range(int(seconds * 60)):
            self.t += 1 / 60
            self.ctx.t = self.t
            self.ctx.obs = self.obs()
            self.ctx.scene.update(self.ctx.obs)
            st = skill.step(self.ctx)
            if st != Status.RUNNING:
                skill.stop(self.ctx)
                break
        return st


def test_tripod_pinch_closes_each_digit_until_it_touches():
    w = World()
    w.ctx.kin.p = w.cap + np.array([0, 0, 0.1 + 0.03])        # 3 cm back along the axis (a reach left it there)
    sk = TripodPinch("R", "cap", FakeShape(), grip=0.3, squeeze=0.15, az=-90.0)
    st = w.run(sk, 4.0)
    assert st == Status.DONE
    bb = w.ctx.blackboard
    af = bb["pinch_af_cap"]
    # each digit stopped at its own touch depth + squeeze (the middle needed to close further than the index)
    assert af["middle"] > af["thumb"] > af["index"]
    assert abs(af["index"] - (0.8 + 0.15)) < 0.1 and abs(af["middle"] - (1.25 + 0.15)) < 0.1
    assert "grasp_T_cap" in bb and "q_contact_cap" in bb and bb["pinch_az_cap"] == -90.0
    assert w.ctx.cmd.grip[GRIPS.index("R_index")] >= 0.05


def test_tripod_pinch_fails_when_the_object_is_knocked():
    w = World()
    w.ctx.kin.p = w.cap + np.array([0, 0, 0.1 + 0.03])
    sk = TripodPinch("R", "cap", FakeShape(), az=-90.0)
    w.ctx.obs = w.obs(); w.ctx.scene.update(w.ctx.obs); sk.start(w.ctx)
    w.cap = w.cap + np.array([0.05, 0, 0])                    # the cap slides away during the seek
    st = w.run(sk, 0.5, start=False)
    assert st == Status.FAILED
    assert any(m.get("event") == "disturbed" for m in w.ctx.log)


def test_pinch_carry_moves_the_object_frame_and_keeps_a_force_floor():
    w = World()
    w.ctx.kin.p = w.cap + np.array([0, 0, 0.1 + 0.03])
    pinch = TripodPinch("R", "cap", FakeShape(), az=-90.0)
    assert w.run(pinch, 4.0) == Status.DONE
    w.held = True
    goal = w.cap + np.array([0.0, 0.0, 0.05])
    carry = PinchCarry("R", "cap", lambda c: Pose(goal, np.eye(3)), T=0.8, shape=FakeShape())
    st = w.run(carry, 2.0)
    assert st == Status.DONE
    assert np.linalg.norm(w.cap - goal) < 0.01                 # the OBJECT reached the goal (object-frame control)
    d = w.ctx.blackboard["grip_diag_cap"]
    assert d["F_goal"] >= 3 * 0.6 - 1e-6                       # the 3 g cap: the regulator's per-tip floor, not ratio x load
    assert w.ctx.cmd.grip[GRIPS.index("R_thumb")] >= 0.05
    assert "pinch_alpha_cap" in w.ctx.blackboard


def test_pinch_carry_fails_when_the_object_leaves_the_hand():
    w = World()
    w.ctx.kin.p = w.cap + np.array([0, 0, 0.1 + 0.03])
    assert w.run(TripodPinch("R", "cap", FakeShape(), az=-90.0), 4.0) == Status.DONE
    w.held = False
    w.forces = {"thumb": 0.0, "index": 0.0, "middle": 0.0}
    carry = PinchCarry("R", "cap", lambda c: Pose(w.cap + [0, 0, 0.05], np.eye(3)), T=0.8, shape=FakeShape())
    assert w.run(carry, 1.0) == Status.FAILED


def test_tripod_state_predicate_rules():
    w = World()
    w.held = True
    w.ctx.obs = w.obs(); w.ctx.scene.update(w.ctx.obs)
    ok, inf = U.tripod_state(w.ctx, "R", "cap", 0.0152)
    assert ok and inf["gap_deg"] <= 180
    w.ctx.obs["contacts"].append({"a": "RightHand", "b": "cap", "force": 1.0, "point": w.cap, "normal": np.zeros(3)})
    w.ctx.scene.update(w.ctx.obs)
    ok, inf = U.tripod_state(w.ctx, "R", "cap", 0.0152)
    assert not ok and inf["others"] == ["RightHand"]


# ---- B2b (2026-11-13): az from the reach, touch-hold close, the per-digit hold, free yaw, the pinch release ----------
class RotShape(FakeShape):
    """wrist_for turns the az-0 pose about the object axis by az (the convention of hand.HandShape / grasping)."""
    R0 = U.rot_about([1.0, 0.0, 0.0], np.pi)                     # palm down

    def wrist_for(self, obj, region=(0.011, 0.0), standoff=0.0):
        az = region[1] or 0.0
        axis = np.asarray(obj.axis, float)
        R = U.rot_about(axis, np.radians(az)) @ self.R0
        return Pose(np.asarray(obj.base, float) + axis * (0.1 + standoff) + R @ np.array([0.02, 0, 0]), R)


def test_tripod_pinch_keeps_the_reach_azimuth_in_the_shape_convention():
    w = World()
    sh = RotShape()
    w.ctx.obs = w.obs()
    w.ctx.scene.update(w.ctx.obs)
    R_h = sh.wrist_for(w.ctx.scene.obj("cap"), region=(0.011, 37.0)).R
    q = __import__("scipy.spatial.transform", fromlist=["Rotation"]).Rotation.from_matrix(R_h).as_quat()
    w.ctx.obs["link_quat"][0] = [q[3], q[0], q[1], q[2]]
    sk = TripodPinch("R", "cap", sh)                              # az=None: keep the thumb where the reach put it
    sk.start(w.ctx)
    assert sk.az == pytest.approx(37.0, abs=0.5)
    assert np.allclose(sk.wrist_goal(w.ctx, 0.0).R, R_h, atol=1e-6)


def test_touch_hold_close_holds_each_first_contact_depth_and_trims_slowly():
    w = World(forces={"thumb": 1.8, "index": 1.0, "middle": 1.0})
    w.ctx.kin.p = w.cap + np.array([0, 0, 0.1 + 0.03])
    sk = TripodPinch("R", "cap", FakeShape(), az=-90.0, squeeze=0.05, F_tip_N=1.0, touch_hold=True, k_force=0.6)
    assert w.run(sk, 4.0) == Status.DONE
    af = w.ctx.blackboard["pinch_af_cap"]
    # index / middle stopped at their own touch depths (0.8 / 1.25) + squeeze (inside the force band: no trim); the
    # thumb pressing 1.8 N against a 1 N goal trims its depth back, slowly (k_force 0.6 /s), never below touch - 0.4
    assert abs(af["index"] - 0.85) < 0.05 and abs(af["middle"] - 1.30) < 0.05     # +- one tick of closing
    assert 0.6 <= af["thumb"] < 1.05 - 0.005


def test_pinch_grip_depth_mode_deepens_a_digit_that_lost_the_wall_within_bounds():
    from hoigenbench.skills.pinch import PinchGrip
    w = World()
    w.held = True
    w.ctx.obs = w.obs()
    w.ctx.scene.update(w.ctx.obs)
    g = PinchGrip(w.info, FakeShape(), {"thumb": 1.0, "index": 0.9, "middle": 1.2}, mass_kg=0.003, mode="depth",
                  F_floor=1.0, stiff_hand=0.5)
    for k in range(60):                                           # 1 s: index off the wall, the others at the goal
        w.ctx.t = k / 60
        q, eff, d = g.update(w.ctx, "R", "cap", {"thumb": 1.0, "index": 0.0, "middle": 1.1})
    assert g.af["index"] > 0.9 + 0.5 and g.af["index"] <= 0.9 + 1.0 + 1e-9      # deepened, bounded by depth_max
    assert abs(g.af["thumb"] - 1.0) < 1e-9 and abs(g.af["middle"] - 1.2) < 1e-9  # inside the dead band: untouched
    assert set(eff) == {"R_thumb", "R_index", "R_middle"} and d["F_goal"] == pytest.approx(1.0)


def test_pinch_carry_free_yaw_keeps_the_objects_own_turn():
    w = World()
    w.ctx.kin.p = w.cap + np.array([0, 0, 0.1 + 0.03])
    assert w.run(TripodPinch("R", "cap", FakeShape(), az=-90.0), 4.0) == Status.DONE
    w.held = True
    yaw = U.rot_about([0, 0, 1.0], 2.5)                           # the cap turned 143 deg about its axis
    q = __import__("scipy.spatial.transform", fromlist=["Rotation"]).Rotation.from_matrix(yaw).as_quat()
    w.cap_q = np.array([q[3], q[0], q[1], q[2]])
    carry = PinchCarry("R", "cap", lambda c: Pose(w.cap + [0, 0, 0.05], np.eye(3)), T=0.8, shape=FakeShape(),
                       grip_mode="depth")
    w.ctx.obs = w.obs(); w.ctx.scene.update(w.ctx.obs)
    carry.start(w.ctx)
    assert np.allclose(carry.track.R_end, yaw, atol=1e-6)        # upright goal, the yaw kept (not turned back to I)


def test_pinch_release_unloads_opens_then_withdraws_up_the_axis_and_syncs_the_driver():
    from hoigenbench.skills.pinch import PinchRelease
    from hoigenbench.skills.reach import ArmDriver
    w = World()
    w.ctx.kin.p = w.cap + np.array([0, 0, 0.1 + 0.03])
    assert w.run(TripodPinch("R", "cap", FakeShape(), az=-90.0), 4.0) == Status.DONE
    p0 = w.ctx.kin.p.copy()
    w.forces = {"thumb": 0.0, "index": 0.0, "middle": 0.0}       # the digits leave the cap as they open
    st = w.run(PinchRelease("R", "cap", FakeShape(), back_off=0.05), 2.5)
    assert st == Status.DONE
    assert w.ctx.kin.p[2] - p0[2] == pytest.approx(0.05, abs=0.005)   # withdrawn up the (vertical) cap axis
    drv = ArmDriver.of(w.ctx, "R")
    assert np.allclose(drv.wrist_cmd[0], w.ctx.kin.p, atol=1e-6)      # the next driver skill starts from here


def test_pinch_grip_stiff_ramp_eases_the_hand_stiffness_at_a_hand_over():
    from hoigenbench.skills.pinch import PinchGrip
    w = World()
    w.held = True
    w.ctx.obs = w.obs()
    w.ctx.scene.update(w.ctx.obs)
    kw = dict(mass_kg=0.003, mode="depth", F_floor=1.0, stiff_hand=0.5, e_ramp_s=0.4)
    g = PinchGrip(w.info, FakeShape(), {"thumb": 1.0, "index": 1.0, "middle": 1.0}, stiff_ramp=True, stiff_from=1.0, **kw)
    s = []
    for k in range(40):
        w.ctx.t = 10.0 + k / 60
        g.update(w.ctx, "R", "cap", {"thumb": 1.0, "index": 1.0, "middle": 1.0})
        s.append(g.stiff_now)
    assert s[0] == pytest.approx(1.0) and s[-1] == pytest.approx(0.5)            # 1 -> 0.5 over e_ramp_s
    assert all(b <= a + 1e-12 for a, b in zip(s, s[1:])) and 0.6 < s[12] < 0.9    # monotone, no step
    off = PinchGrip(w.info, FakeShape(), {"thumb": 1.0, "index": 1.0, "middle": 1.0}, stiff_from=1.0, **kw)
    off.update(w.ctx, "R", "cap", {"thumb": 1.0, "index": 1.0, "middle": 1.0})
    assert off.stiff_now == 0.5                                                 # default: no ramp


def test_pinch_release_soft_keeps_the_stiffness_until_the_digits_open():
    from hoigenbench.skills.pinch import PinchRelease
    w = World()
    w.ctx.kin.p = w.cap + np.array([0, 0, 0.1 + 0.03])
    assert w.run(TripodPinch("R", "cap", FakeShape(), az=-90.0), 4.0) == Status.DONE
    w.ctx.cmd.stiff("R_hand", 0.5)
    w.ctx.cmd.stiff("R_arm", 0.6)
    rel = PinchRelease("R", "cap", FakeShape(), soft=True)
    w.ctx.obs = w.obs(); w.ctx.scene.update(w.ctx.obs)
    rel.start(w.ctx)
    rel.step(w.ctx)
    assert w.ctx.cmd.stiffness[STIFF.index("R_hand")] == pytest.approx(0.5)     # no 0.5 -> 1 step at the first tick
    assert w.ctx.cmd.stiffness[STIFF.index("R_arm")] == pytest.approx(0.6)      # the arm keeps its stiffness
    hard = PinchRelease("R", "cap", FakeShape())
    hard.start(w.ctx)
    hard.step(w.ctx)
    assert w.ctx.cmd.stiffness[STIFF.index("R_hand")] == pytest.approx(1.0)     # default unchanged


def test_pinch_carry_touchdown_ends_above_the_goal_then_descends_until_contact():
    w = World()
    w.ctx.kin.p = w.cap + np.array([0, 0, 0.1 + 0.03])
    assert w.run(TripodPinch("R", "cap", FakeShape(), az=-90.0), 4.0) == Status.DONE
    w.held = True
    goal = w.cap + np.array([0.0, 0.0, -0.01])
    carry = PinchCarry("R", "cap", lambda c: Pose(goal, np.eye(3)), T=0.5, shape=FakeShape(), grip_mode="depth",
                       lower_to_contact=True, touch_h=0.02, touch_v=0.03)
    w.ctx.obs = w.obs(); w.ctx.scene.update(w.ctx.obs)
    carry.start(w.ctx)
    assert carry.track.p_end[2] == pytest.approx(goal[2] + 0.02)                # the carry ends 2 cm above the goal
    carry.ki = 1e-12                                                            # (practically) no position integral here
    w.ctx.t = carry.t_end
    carry.step(w.ctx)
    z_top = w.ctx.kin.p[2]
    w.ctx.t = carry.t_end + 0.5
    st = carry.step(w.ctx)                                                      # 0.5 s into the descent at 3 cm/s
    assert st == Status.RUNNING                                                 # no contact yet: still coming down
    assert z_top - w.ctx.kin.p[2] == pytest.approx(0.015, abs=1e-6)             # the commanded wrist 15 mm lower
