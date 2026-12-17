"""Pour on a fake context (no MuJoCo): the first-flow angle from a container's interior profile, the pour side from
the source's position relative to the target, the fill loop with in-flight particles and the spill guard."""
from __future__ import annotations

import math

import numpy as np
import pytest

from hoigenbench.skills import _b2util as U
from hoigenbench.skills.context import Command, GRIPS, STIFF, SkillContext, Status
from hoigenbench.skills.kin import IKSolution, Pose
from hoigenbench.skills.pour import Pour, first_flow_deg
from tests.test_skills_pinch import FakeHand, fake_info


def test_first_flow_angle_of_a_cylinder():
    prof = [[0.0, 0.03], [0.2, 0.03]]                          # a 20 cm cylinder, r 30 mm, mouth at the top
    V = math.pi * 0.03 ** 2
    assert first_flow_deg(prof, 0.2, V * 0.2) == pytest.approx(0.0, abs=2.0)        # full: pours at once
    th_half = first_flow_deg(prof, 0.2, V * 0.1)                                     # half full
    # geometry: the surface through the lip reaches the far wall at the base when tan(theta) = 0.2 / 0.06 -> 73 deg
    # for an empty-corner solution; for half volume the exact answer is atan(0.1 / 0.03) = 73.3 deg
    assert th_half == pytest.approx(math.degrees(math.atan2(0.1, 0.03)), abs=3.0)
    th_q = first_flow_deg(prof, 0.2, V * 0.05)
    assert th_q > th_half
    assert first_flow_deg(prof, 0.2, 0.0) == 90.0


class PourKin:
    def __init__(self):
        self.p, self.R = np.array([-0.1, 0.2, 0.9]), np.eye(3)
        self.calls = []

    def sync(self, q):
        pass

    def set_commanded(self, t):
        pass

    def wrist(self, side):
        return Pose(self.p.copy(), self.R.copy())

    def solve(self, side, goal, **kw):
        self.calls.append(kw)
        self.p, self.R = np.asarray(goal.p, float).copy(), np.asarray(goal.R, float).copy()
        return IKSolution(True, 0.0, 0.0, {"L_elbow_flex": 1.0})

    def reachable(self, side, goal, trunk=False, **kw):
        return IKSolution(True, 0.0, 0.0, {})


class PourWorld:
    """Source left of the target. The source pose follows the command (perfect arm); particles leave the source
    once its tilt passes the first-flow angle and land in the target 0.3 s later, a few beside it when asked."""

    def __init__(self, spill=False):
        info = fake_info()
        info["object_names"] = ["bottle", "cup"]
        info["link_names"] = ["LeftHand"]
        info["constants"]["objects"] = {
            "bottle": {"entity": "bottle", "radius": 0.034, "height": 0.2, "shoulder_z": 0.15, "mouth_z": 0.198, "mass": 0.2,
                       "interior_profile": [[0.003, 0.032], [0.15, 0.032], [0.198, 0.0109]]},
            "cup": {"entity": "cup", "outer_radius": 0.035, "rim_z": 0.08, "inner_height": 0.075, "mass": 0.2,
                    "interior_profile": [[0.005, 0.027], [0.08, 0.032]], "V_cup": 0.0002055}}
        info["constants"]["particles"] = {"entity": "water", "N": 300, "v_p": 2.8e-7, "start_container": "bottle", "mass_each": 8.6e-5}
        self.info = info
        self.ctx = SkillContext(info=info, dt=1 / 60)
        from hoigenbench.validation.adl_b2_harness import B2Scene
        self.ctx.scene = B2Scene(info)
        self.ctx.kin = PourKin()
        self.ctx.hands = {"L": FakeHand()}
        nu = len(info["actuator_names"])
        self.ctx.cmd = Command(np.zeros(nu), np.ones(len(STIFF)), np.ones(len(GRIPS)), {n: i for i, n in enumerate(info["actuator_names"])})
        self.src = np.array([-0.1, 0.2, 0.85])
        self.R = np.eye(3)
        self.cup = np.array([0.1, 0.2, 0.74])
        rng = np.random.default_rng(0)
        n = 300
        self.P = self.src + np.c_[rng.uniform(-0.025, 0.025, n), rng.uniform(-0.025, 0.025, n), rng.uniform(0.01, 0.12, n)]
        self.state = np.zeros(n, int)            # 0 in source, 1 in flight, 2 in cup, 3 spilled
        self.t_leave = np.full(n, np.inf)
        self.spill = spill
        self.t = 0.0
        self.theta_first = 55.0

    def obs(self):
        tilt = math.degrees(math.acos(float(np.clip(self.R[2, 2], -1, 1))))
        mouth = self.src + self.R @ np.array([0, 0, 0.198])
        in_src = np.where(self.state == 0)[0]
        if tilt > self.theta_first and len(in_src):
            k = in_src[:4]
            self.state[k] = 1
            self.t_leave[k] = self.t
        fly = np.where(self.state == 1)[0]
        self.P[fly] = mouth - np.array([0, 0, 0.02]) * (self.t - self.t_leave[fly])[:, None] * 5
        land = fly[self.t - self.t_leave[fly] > 0.3]
        for i in land:
            if self.spill and i % 7 == 0:
                self.state[i] = 3
                self.P[i] = self.cup + np.array([0.08, 0.0, 0.0])
            else:
                self.state[i] = 2
                n_in = int((self.state == 2).sum())
                z = 0.005 + n_in * 2.8e-7 / (math.pi * 0.03 ** 2)
                self.P[i] = self.cup + np.array([0.0, 0.0, z])
        if not hasattr(self, "P0"):
            self.P0 = self.P - self.src
        src_pts = np.where(self.state == 0)[0]
        self.P[src_pts] = self.src + (self.R @ self.P0[src_pts].T).T
        q = U.rv(self.R)
        from scipy.spatial.transform import Rotation as Rot
        qq = Rot.from_matrix(self.R).as_quat()
        I = np.array([1.0, 0, 0, 0])
        o = {"t": self.t, "contacts": [], "obj_pos": [self.src.copy(), self.cup.copy()],
             "obj_quat": [np.r_[qq[3], qq[:3]], I], "obj_vel": [np.zeros(6)] * 2, "link_pos": [self.ctx.kin.p],
             "link_quat": [I], "extra": {}, "qpos": np.zeros(10), "tendon_length": np.zeros(0), "grip": np.ones(10),
             "particles": self.P.copy()}
        return o

    def follow(self):
        # the held source follows the commanded wrist with the grasp transform (identity here)
        self.src = self.ctx.kin.p.copy()
        self.R = self.ctx.kin.R.copy()

    def run(self, skill, seconds):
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
            self.follow()
            if st != Status.RUNNING:
                break
        return st


def test_pour_fills_to_the_target_and_tips_toward_it():
    w = PourWorld()
    pour = Pour("L", "bottle", "cup", fill=0.5, rate_deg_s=40.0, carry_T=0.8, ik_kw={"w_center": 3e-4})
    st = w.run(pour, 20.0)
    assert st == Status.DONE and w.ctx.blackboard["poured"] is True
    f = w.ctx.scene.fill_fraction("cup")
    assert 0.4 <= f <= 0.65                                    # within the lead's tolerance of the 0.5 target
    assert pour.u[0] > 0.99                                    # the source on the -x side pours toward +x
    assert all(c.get("w_center") == 3e-4 for c in w.ctx.kin.calls)   # ik_kw forwarded to every solve
    assert abs(w.R[2, 2] - 1.0) < 0.02                        # back upright at the end
    ev = [m["event"] for m in w.ctx.log if m.get("skill") == "pour"]
    assert ev[:2] == ["start", "flow"] and "stop" in ev


def test_pour_spill_guard_slows_down_and_moves_inward():
    w = PourWorld(spill=True)
    pour = Pour("L", "bottle", "cup", fill=0.5, rate_deg_s=40.0, carry_T=0.8)
    w.run(pour, 20.0)
    assert pour.spills >= 1 and pour.rate < 40.0
    assert any(m.get("event") == "spill" for m in w.ctx.log)


def test_pour_from_a_source_hanging_in_the_hand_tilts_from_vertical_and_closes_the_loop():
    """B2b: the held bottle hangs 15 deg in a palm-less wrap. theta is measured from VERTICAL (R_up = the source
    levelled), the hang fades out over the approach, and a hand that tilts the source short of the command (a
    rotating grip) is caught by the measured-tilt integral."""
    w = PourWorld()
    w.R = U.rot_about([1.0, 0.0, 0.0], np.radians(15.0))        # hanging 15 deg about x (sideways to the pour)
    lag = {"k": 0.0}

    def follow():                                               # the hand loses 10 % of the commanded tilt in the grip
        w.src = w.ctx.kin.p.copy()
        R = w.ctx.kin.R.copy()
        w.R = U.ex(-0.1 * U.rv(R)) @ R if lag["k"] else R
    w.follow = follow
    pour = Pour("L", "bottle", "cup", fill=0.5, rate_deg_s=40.0, carry_T=0.8)
    lag["k"] = 1.0
    st = w.run(pour, 20.0)
    assert st == Status.DONE
    assert abs(pour.R_up[2, 2] - 1.0) < 1e-9                    # theta measured from vertical
    assert pour.off_th > 0.0                                    # the integral added tilt the grip lost
    f = w.ctx.scene.fill_fraction("cup")
    assert 0.4 <= f <= 0.65
