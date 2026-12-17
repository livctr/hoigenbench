"""B1 skills on a fake world (no MuJoCo): Reach, Home and the shared ArmDriver.

The fake: the arm is a pose actuator (R_wx/wy/wz position, R_wr0..2 rotation vector), so Kin.solve is exact and the
measured wrist is the commanded one plus an optional sag; one cylinder object that follows the wrist rigidly once
`world.held` is set. tests/test_skills_grasp.py and test_skills_transport.py import FakeWorld from here.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Command, GRIPS, STIFF, SkillContext, Status
from hoigenbench.skills.kin import IKSolution, Pose
from hoigenbench.skills.scene import ObjectView

ARMQ = ("R_wx", "R_wy", "R_wz", "R_wr0", "R_wr1", "R_wr2")
HANDQ = ("R_thumb_cmc_flex", "R_thumb_ip_flex", "R_index_mcp_flex", "R_middle_mcp_flex", "R_middle_curl",
         "R_ring_mcp_flex", "R_little_mcp_flex")
NAMES = ARMQ + HANDQ + ("Spine1_flex",)


def _rv(R):
    from hoigenbench.skills.reach import rv
    return rv(R)


def _ex(w):
    from hoigenbench.skills.reach import ex
    return ex(w)


def _mat_quat(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


class FakeKin:
    def __init__(self, world):
        self.w = world
        self.q = None

    def sync(self, qpos):
        pass

    def set_commanded(self, targets):
        self.q = np.asarray(targets, float).copy()

    def _pose(self, q):
        i = [NAMES.index(n) for n in ARMQ]
        return Pose(q[i[:3]].copy(), _ex(q[i[3:]]))

    def wrist(self, side):
        return self._pose(self.q)

    def default_keep_outs(self, scene, side, exclude=()):
        return []

    def shoulder(self, side):
        return np.array([0.16, -0.38, 1.0])

    def solve(self, side, goal, **kw):
        w = _rv(goal.R)
        t = {"R_wx": goal.p[0], "R_wy": goal.p[1], "R_wz": goal.p[2], "R_wr0": w[0], "R_wr1": w[1], "R_wr2": w[2]}
        if kw.get("trunk"):
            t["Spine1_flex"] = 0.1
        self.w.n_solve += 1
        return IKSolution(True, 0.0, 0.0, {k: float(v) for k, v in t.items()})


class FakeScene:
    def __init__(self, world):
        self.w = world
        self.table_z = 0.74
        self.constants = {"table": {"z_top": 0.74, "polygon": [[-0.6, 0.0], [0.6, 0.0], [0.6, 0.8], [-0.6, 0.8]]}}
        self.names = ["cup"]
        prof = np.array([[0.0, 0.030], [0.08, 0.035]])
        self.o = ObjectView("cup", "cylinder", 0.2, 0.08, prof)

    def update(self, obs):
        self.o.pos = np.asarray(obs["obj_pos"][0], float)
        self.o.quat = np.asarray(obs["obj_quat"][0], float)
        self.o.vel = np.asarray(obs["obj_vel"][0], float)
        self.contacts = obs["contacts"]

    def obj(self, name):
        return self.o

    def support_z(self, xy):
        return self.table_z

    def contact_force(self, a, b):
        return float(sum(c["force"] for c in self.contacts if {c["a"], c["b"]} == {a, b}))

    def touching(self, prefix, obj, min_N=0.5):
        return sorted({c["a"] if c["b"] == obj else c["b"] for c in self.contacts
                       if obj in (c["a"], c["b"]) and (c["a"] if c["b"] == obj else c["b"]).startswith(prefix)
                       and c["force"] >= min_N})


class FakeShape:
    side = "R"
    channels = ("R_thumb", "R_middle", "R_ring", "R_little")
    idle = ("R_index",)
    approach_dir_local = np.array([0.0, 0.0, -1.0])
    kind = "wrap"
    options: dict = {}

    def at(self, a):
        return {"R_thumb_cmc_flex": 0.3 + 0.2 * a, "R_thumb_ip_flex": 0.2 * max(a, 0), "R_index_mcp_flex": 0.1,
                "R_middle_mcp_flex": 0.4 * a, "R_middle_curl": 0.5 * a, "R_ring_mcp_flex": 0.4 * a,
                "R_little_mcp_flex": 0.4 * a}

    def thumb_ok(self, q):
        return True, []

    def wrist_for(self, obj, region=(0.05, 0.0), standoff=0.0):
        return Pose(np.asarray(obj.pos) + np.array([0.06, -0.02, 0.05]), _ex([0.0, -math.pi / 2, 0.0]))


class FakeHand:
    def __init__(self, world):
        self.w = world

    def measured(self, obs):
        return {n: float(self.w.cmd.targets[NAMES.index(n)]) for n in HANDQ}

    def relaxed(self):
        return {n: 0.1 for n in HANDQ}

    def aperture_m(self, q):
        return None


class FakeWorld:
    """Steps a perfect-tracking body: the measured wrist = the commanded IK pose + `sag`; the object rides with the
    wrist while `held`; `contacts` is set by the test."""

    def __init__(self, hand0=(0.10, -0.20, 0.64), obj0=(0.13, 0.22, 0.74)):
        self.n_solve = 0
        self.t = 0.0
        self.sag = np.zeros(3)
        self.held = False
        self.contacts: list[dict] = []
        nu = len(NAMES)
        init = np.zeros(nu)
        init[:3] = hand0
        w0 = _rv(_ex([0.0, 0.0, 0.0]))
        init[3:6] = w0
        self.info = {"actuator_names": list(NAMES), "init_targets": init, "control_hz": 60,
                     "actuator_ranges": np.array([[-10.0, 10.0]] * nu), "link_names": ["RightHand", "RightForeArm"],
                     "object_names": ["cup"], "grip_channels": {"names": list(GRIPS), "min_effective": 0.05,
                                                                 "range": (0.0, 1.0)},
                     "stiffness_groups": {"names": list(STIFF), "members": [["Spine1_flex"], list(ARMQ), [], list(HANDQ), [], []]}}
        self.cmd = Command(targets=init.copy(), stiffness=np.ones(len(STIFF)), grip=np.ones(len(GRIPS)),
                           index={n: i for i, n in enumerate(NAMES)})
        self.obj_p = np.array(obj0, float)
        self.obj_q = np.array([1.0, 0, 0, 0])
        self.obj_v = np.zeros(6)
        self.kin = FakeKin(self)
        self.scene = FakeScene(self)
        self.ctx = SkillContext(info=self.info, scene=self.scene, kin=self.kin, hands={"R": FakeHand(self)},
                                cmd=self.cmd, dt=1 / 60)
        self._rel = None
        self.obs = self._obs()
        self.ctx.obs, self.ctx.t = self.obs, 0.0
        self.scene.update(self.obs)

    def wrist_cmd(self):
        return self.kin._pose(self.cmd.targets)

    def _obs(self):
        w = self.wrist_cmd()
        p = w.p + self.sag
        if self.held:
            if self._rel is None:
                self._rel = (w.R.T @ (self.obj_p - w.p), w.R.T @ _quat_mat(self.obj_q))
            p_new = w.p + w.R @ self._rel[0]
            self.obj_v = np.r_[(p_new - self.obj_p) * 60, 0, 0, 0]
            self.obj_p = p_new
            self.obj_q = _mat_quat(w.R @ self._rel[1])
        else:
            self._rel = None
            self.obj_v = np.zeros(6)
        return {"t": self.t, "frame": int(round(self.t * 60)), "link_pos": np.array([p, p - [0, 0.25, 0]]),
                "link_quat": np.array([_mat_quat(w.R), [1, 0, 0, 0]]), "obj_pos": np.array([self.obj_p]),
                "obj_quat": np.array([self.obj_q]), "obj_vel": np.array([self.obj_v]), "contacts": list(self.contacts),
                "mj_qpos": np.zeros(3), "extra": {}, "targets": self.cmd.targets.copy()}

    def step(self):
        self.t += 1 / 60
        self.obs = self._obs()
        self.ctx.obs, self.ctx.t = self.obs, self.t
        self.scene.update(self.obs)

    def run(self, skill, seconds, until=None, start=True):
        if start:
            skill.start(self.ctx)
        st = Status.RUNNING
        for _ in range(int(round(seconds * 60))):
            self.step()
            st = skill.step(self.ctx)
            if st != Status.RUNNING or (until and until(self)):
                break
        return st


def _quat_mat(q):
    from hoigenbench.skills.reach import quat_mat
    return quat_mat(q)


def contact(a, b, F):
    return {"a": a, "b": b, "force": float(F), "point": [0, 0, 0], "normal": [0, 0, 1]}


def _pose_track_ok():
    try:
        M.PoseTrack(np.zeros(3), np.eye(3)).add(0.0, 1.0, p=np.ones(3))
        return True
    except NotImplementedError:
        return False


def setup_module(module):
    if not _pose_track_ok():                                   # PoseTrack not available: the stand-in
        from hoigenbench.agents.adl.harness.b1_standin import PoseTrackSI, bell
        M.PoseTrack, M.bell = PoseTrackSI, bell


# ---- tests ------------------------------------------------------------------------------------------------------------
def test_reach_over_the_edge_and_arrives():
    from hoigenbench.skills.reach import Reach
    w = FakeWorld()
    hs = FakeShape()
    r = Reach("R", goal=lambda c: hs.wrist_for(c.scene.obj("cup")), shape=hs, size=0.064, trunk=True, obj="cup")
    zs, ys = [], []
    r.start(w.ctx)
    st = Status.RUNNING
    for _ in range(int(4 * 60)):
        w.step()
        st = r.step(w.ctx)
        p = w.wrist_cmd().p
        zs.append(p[2])
        ys.append(p[1])
        if st != Status.RUNNING:
            break
    assert st == Status.DONE
    zs, ys = np.array(zs), np.array(ys)
    # the wrist is above the table top + 5 cm when it crosses the table's near edge (y = 0)
    k = int(np.argmax(ys > 0.0))
    assert zs[k] > 0.74 + 0.05
    goal = hs.wrist_for(w.scene.obj("cup"))
    assert np.linalg.norm(w.wrist_cmd().p - goal.p) < 0.012
    assert w.cmd.targets[NAMES.index("Spine1_flex")] == 0.1             # trunk claimed -> the IK may lean it
    # smooth: no per-tick jump of the commanded wrist larger than 2.5 cm (60 Hz)
    path = np.c_[np.zeros(len(zs)), ys, zs]
    assert np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) < 0.025


def test_reach_hand_opens_then_preshapes():
    from hoigenbench.skills.reach import Reach
    w = FakeWorld()
    hs = FakeShape()
    r = Reach("R", goal=lambda c: hs.wrist_for(c.scene.obj("cup")), shape=hs, size=0.064, obj="cup")
    r.start(w.ctx)
    vals = []
    for _ in range(int(r.T_run * 60) + 5):
        w.step()
        r.step(w.ctx)
        vals.append(w.cmd.targets[NAMES.index("R_middle_mcp_flex")])
    vals = np.array(vals)
    assert vals.min() < -0.15                               # opened past the preshape (a = -0.5 -> -0.2)
    assert abs(vals[-1] - hs.at(0.0)["R_middle_mcp_flex"]) < 1e-6   # settled to the preshape at arrival


def test_reach_follows_a_moving_goal_without_jumps():
    from hoigenbench.skills.reach import Reach
    w = FakeWorld()
    hs = FakeShape()
    r = Reach("R", goal=lambda c: hs.wrist_for(c.scene.obj("cup")), shape=hs, obj="cup")
    r.start(w.ctx)
    prev = w.wrist_cmd().p
    jumps = []
    st = Status.RUNNING
    for k in range(int(5 * 60)):
        if k == 40:
            w.obj_p = w.obj_p + np.array([0.03, 0.02, 0.0])     # the object is moved mid-reach
        w.step()
        st = r.step(w.ctx)
        p = w.wrist_cmd().p
        jumps.append(np.linalg.norm(p - prev))
        prev = p
        if st != Status.RUNNING:
            break
    assert st == Status.DONE
    assert np.linalg.norm(w.wrist_cmd().p - hs.wrist_for(w.scene.obj("cup")).p) < 0.012
    assert max(jumps) < 0.025


def test_homing_removes_a_sag():
    from hoigenbench.skills.reach import Reach
    w = FakeWorld()
    w.sag = np.array([0.0, 0.0, -0.01])                      # the arm sags 1 cm under gravity
    hs = FakeShape()
    r = Reach("R", goal=lambda c: hs.wrist_for(c.scene.obj("cup")), shape=hs, obj="cup", arrive_m=0.004)
    st = w.run(r, 6.0)
    assert st == Status.DONE                                # the measured wrist reached the goal within 4 mm
    goal = hs.wrist_for(w.scene.obj("cup"))
    assert w.wrist_cmd().p[2] > goal.p[2] + 0.005           # by commanding above it


def test_arm_driver_handover_is_continuous():
    from hoigenbench.skills.reach import ArmDriver
    w = FakeWorld(hand0=(0.10, 0.10, 0.80), obj0=(0.15, 0.12, 0.74))
    ctx = w.ctx
    drv = ArmDriver.of(ctx, "R")
    tr = drv.to_wrist(ctx, rebase=True)
    tr.add(0.0, 1.0, p=tr.p_end + np.array([0.02, 0.0, 0.0]))
    for _ in range(30):
        w.step()
        drv.update(ctx)
    p_before = w.wrist_cmd().p.copy()
    w.held = True
    otr = drv.capture(ctx, "cup")                           # object mode from the commanded wrist: no jump
    w.step()
    drv.update(ctx)
    assert np.linalg.norm(w.wrist_cmd().p - p_before) < 0.003
    otr.add(ctx.t, 0.8, p=otr.p_end + np.array([0.0, 0.0, 0.05]))
    for _ in range(80):
        w.step()
        drv.update(ctx)
    assert abs(w.obj_p[2] - (0.74 + 0.05)) < 0.004            # the object went up 5 cm
    a = ctx.blackboard.get("a_planned_cup")
    assert a is not None and a.shape == (3,)
    p_before = w.wrist_cmd().p.copy()
    drv.to_wrist(ctx, rebase=True)
    w.step()
    drv.update(ctx)
    assert np.linalg.norm(w.wrist_cmd().p - p_before) < 0.003
    assert drv.mode == "wrist"


def test_home_goes_back_behind_the_edge_to_rest():
    from hoigenbench.skills.reach import Home
    w = FakeWorld(hand0=(0.10, -0.20, 0.64))
    # put the commanded wrist over the table first
    w.cmd.targets[:3] = (0.15, 0.15, 0.80)
    w.step()
    h = Home("R")
    ys, zs = [], []
    h.start(w.ctx)
    st = Status.RUNNING
    for _ in range(int(6 * 60)):
        w.step()
        st = h.step(w.ctx)
        p = w.wrist_cmd().p
        ys.append(p[1])
        zs.append(p[2])
        if st != Status.RUNNING:
            break
    assert st == Status.DONE
    ys, zs = np.array(ys), np.array(zs)
    assert np.allclose(w.cmd.targets[:3], (0.10, -0.20, 0.64), atol=1e-6)
    below = zs < 0.74
    assert not np.any(below & (ys > -0.02))                  # never below the table top while over the table


def test_reach_passes_near_a_via_point():
    from hoigenbench.skills.reach import Reach
    w = FakeWorld(hand0=(0.10, 0.05, 0.80))
    hs = FakeShape()
    via = np.array([0.30, 0.10, 0.95])
    r = Reach("R", goal=lambda c: hs.wrist_for(c.scene.obj("cup")), shape=hs, obj="cup", via=via)
    r.start(w.ctx)
    d_min, st = 1.0, Status.RUNNING
    for _ in range(int(6 * 60)):
        w.step()
        st = r.step(w.ctx)
        d_min = min(d_min, float(np.linalg.norm(w.wrist_cmd().p - via)))
        if st != Status.RUNNING:
            break
    assert st == Status.DONE
    assert d_min < 0.06                                     # blended, so near rather than through the point
