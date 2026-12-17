"""TwistStrokes / CounterTwist / ThreadSeat on a fake context (no MuJoCo): the window arc, stroke sizing for an exact
count with the counter-twist and measured slip, the torque-based tip-force goal, the seat's press-turn catch and its
labelled drop-in fallback. Physics: hoigenbench/validation/adl_b2_harness.py (results/adl/twist)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from hoigenbench.skills import _b2util as U
from hoigenbench.skills.context import Command, GRIPS, STIFF, SkillContext, Status
from hoigenbench.skills.kin import IKSolution, Pose
from hoigenbench.skills.twist import CounterTwist, ThreadSeat, TorqueGrip, TwistStrokes, plan_window
from tests.test_skills_pinch import FakeHand, FakeShape, fake_info

PHI_ENG = 6.8068


class AzKin:
    """Feasible only for thumb azimuths inside [lo, hi] (the pose encodes az in p.x, see AzShape)."""

    def __init__(self, lo=-100, hi=-20):
        self.lo, self.hi = lo, hi
        self.p, self.R = np.array([0.1, 0.0, 0.95]), np.eye(3)

    def sync(self, q):
        pass

    def set_commanded(self, t):
        pass

    def wrist(self, side):
        return Pose(self.p.copy(), self.R.copy())

    def solve(self, side, goal, **kw):
        az = U.wrap_deg(float(goal.p[0]) * 1000.0)
        ok = self.lo <= az <= self.hi
        self.p, self.R = np.asarray(goal.p, float).copy(), np.asarray(goal.R, float).copy()
        return IKSolution(ok, 0.0 if ok else 0.05, 0.0, {"R_elbow_flex": 1.0})


class AzShape(FakeShape):
    def wrist_for(self, obj, region=(0.011, 0.0), standoff=0.0):
        h, az = region
        return Pose(np.array([U.wrap_deg(az) / 1000.0, 0.0, 0.9 + standoff]), np.eye(3))


def make_ctx(kin, extra=None):
    info = fake_info()
    info["constants"]["objects"]["bottle"] = {"entity": "bottle", "radius": 0.034, "height": 0.2, "shoulder_z": 0.15,
                                              "mouth_z": 0.198, "mass": 0.2}
    info["object_names"] = ["cap", "bottle"]
    ctx = SkillContext(info=info, dt=1 / 60)
    from hoigenbench.validation.adl_b2_harness import B2Scene
    ctx.scene = B2Scene(info)
    ctx.kin, ctx.hands = kin, {"R": FakeHand(), "L": FakeHand()}
    nu = len(info["actuator_names"])
    ctx.cmd = Command(np.zeros(nu), np.ones(len(STIFF)), np.ones(len(GRIPS)), {n: i for i, n in enumerate(info["actuator_names"])})
    I = np.array([1.0, 0, 0, 0])
    ctx.obs = {"t": 0.0, "contacts": [], "obj_pos": [np.array([0.0, 0.2, 0.924]), np.array([0.0, 0.2, 0.74])],
               "obj_quat": [I, I], "obj_vel": [np.zeros(6)] * 2, "link_pos": [np.array([0.1, 0, 0.95])] * 4,
               "link_quat": [I] * 4, "extra": extra or {"cap_thread_engaged": 1.0, "cap_thread_angle": 0.0, "cap_thread_h": 0.184},
               "qpos": np.zeros(10), "tendon_length": np.zeros(0), "grip": np.ones(10), "particles": None}
    ctx.scene.update(ctx.obs)
    return ctx


def test_plan_window_finds_the_feasible_arc():
    ctx = make_ctx(AzKin(-100, -20))
    w = plan_window(ctx, "R", AzShape(), np.zeros(3), np.array([0, 0, 1.0]), 0.011)
    assert w is not None and w["lo"] == -100 and w["hi"] == -20 and w["span"] == 80
    assert set(w["q_at"]) == set(range(-100, -19, 10))
    # an arc across the +-180 seam
    ctx = make_ctx(AzKin(-180, -150))
    ctx.kin.lo, ctx.kin.hi = -180, -150
    w = plan_window(ctx, "R", AzShape(), np.zeros(3), np.array([0, 0, 1.0]), 0.011)
    assert w["span"] == 30 and w["lo"] == -180
    assert plan_window(make_ctx(AzKin(5, 4)), "R", AzShape(), np.zeros(3), np.array([0, 0, 1.0]), 0.011) is None


def test_stroke_sizing_for_an_exact_count():
    ctx = make_ctx(AzKin(-100, 0))
    sk = TwistStrokes("R", "cap", None, AzShape(), direction=+1, n_strokes=3, mate="bottle", slip0=0.03)
    sk.start(ctx)
    assert sk.window["span"] == 100 and sk.phase == "approach"
    # remaining 390 deg, 3 strokes, 20 deg of roll, no counter-twist: 130 per stroke -> (130 - 20) / 0.97 = 113 deg
    sk.k = 0
    w = sk._plan_stroke(ctx)
    assert sk.cur["remaining_deg"] == pytest.approx(math.degrees(PHI_ENG))
    assert sk.cur["target_deg"] == pytest.approx(130.0, abs=0.1)
    assert w == pytest.approx(min((130 - 20) / 0.97, 100 - 2 * 5), abs=0.1)
    assert sk.cur["window_limited"] is True                     # 113 > the 90 deg the window allows
    # with the other hand's 30 deg counter-twist announced, the wrist share fits the window
    ctx.blackboard["counter_twist_deg_cap"] = 30.0
    w = sk._plan_stroke(ctx)
    assert w == pytest.approx((130 - 20 - 30) / 0.97, abs=0.1) and not sk.cur["window_limited"]
    # after two strokes of 150 deg the last one runs the thread out with its overshoot
    ctx.obs["extra"]["cap_thread_angle"] = math.radians(300.0)
    sk.k = 2
    w = sk._plan_stroke(ctx)
    assert sk.cur["target_deg"] == pytest.approx(90.0 + sk.overshoot_deg, abs=0.1)
    # measured slip feeds the next stroke's over-rotation
    sk.slip_est = 0.2
    sk.k = 0
    ctx.obs["extra"]["cap_thread_angle"] = 0.0
    w = sk._plan_stroke(ctx)
    assert w == pytest.approx(min((130 - 20 - 30) / 0.8, 90.0), abs=0.1)   # clipped to the window's usable span


def test_thread_remaining_and_done():
    ctx = make_ctx(AzKin())
    assert U.thread_remaining_deg(ctx, "cap", +1) == pytest.approx(math.degrees(PHI_ENG))
    assert U.thread_remaining_deg(ctx, "cap", -1) == pytest.approx(0.0)
    ctx.obs["extra"]["cap_thread_engaged"] = 0.0
    assert U.thread_remaining_deg(ctx, "cap", +1) == 0.0
    assert U.thread_remaining_deg(ctx, "cap", -1) == pytest.approx(math.degrees(PHI_ENG))


def test_torque_grip_goal_is_human_level():
    info = fake_info()
    tg = TorqueGrip(info, ("R_thumb", "R_index", "R_middle"), torque=0.12, radius=0.0152, ratio=1.35)
    goal = tg.goal(3.0)
    # Coulomb bound 0.12 / (3 x 0.0152 x mu) ~ 2.6 N at mu 1; x 1.35 safety -> about 3-4 N per tip
    assert 2.5 < goal < 4.5
    e, a = tg.update({"thumb": 1.0, "index": 1.0, "middle": 1.0})
    assert a > 1.0                                              # too little force: the posture deepens
    for _ in range(200):
        e, a = tg.update({"thumb": 8.0, "index": 8.0, "middle": 8.0})
    assert a < 0.5 and 0.15 <= e <= 1.0                         # too much: it backs off; the effort cap keeps headroom


def test_counter_twist_follows_the_stroke_phase():
    ctx = make_ctx(AzKin())
    ctx.blackboard["grasp_T_bottle"] = (np.array([0.0, 0.0, -0.1]), np.eye(3))
    ct = CounterTwist("L", "bottle", None, deg=30.0, lid="cap")
    ct.start(ctx)
    assert ctx.blackboard["counter_twist_deg_cap"] == 30.0
    ctx.blackboard["stroke_phase"] = "loaded"
    ctx.blackboard["stroke_T"] = 0.5
    for i in range(40):
        ctx.t = i / 60
        ct.step(ctx)
    ang = ct.ang.at(ctx.t)
    assert ang == pytest.approx(-30.0, abs=0.5)                 # turned against the lid's CCW stroke
    ctx.blackboard["stroke_phase"] = "release"                  # the twisting hand is still on: hold
    ctx.t += 0.3
    ct.step(ctx)
    assert ct.ang.at(ctx.t) == pytest.approx(-30.0, abs=0.5)
    ctx.blackboard["stroke_phase"] = "back"                     # tips off: turn back
    for i in range(40):
        ctx.t += 1 / 60
        ct.step(ctx)
    assert ct.ang.at(ctx.t) == pytest.approx(0.0, abs=0.5)
    ct.stop(ctx)
    assert "counter_twist_deg_cap" not in ctx.blackboard


class SeatWorld:
    """A free cap held above the neck; the thread catches once the cap rests on the mate and has turned CW by 8 deg
    (press mode), or never (to exercise the drop-in fallback)."""

    def __init__(self, catches=True):
        self.ctx = make_ctx(AzKin(-180, 180), extra={"cap_thread_engaged": 0.0, "cap_thread_angle": PHI_ENG, "cap_thread_h": 0.1875})
        self.ctx.kin = SeatKin(self)
        self.catches = catches
        self.cap = np.array([0.0, 0.2, 0.74 + 0.1875 + 0.008])     # 8 mm above the rest height
        self.ctx.kin.p = self.cap.copy()                             # the hand frame sits on the held cap
        self.yaw = 0.0
        self.resting = False
        self.held = True
        self.t = 0.0

    def obs(self):
        o = self.ctx.obs
        o["t"] = self.t
        h = self.cap[2] - 0.74
        self.resting = h <= 0.1875 + 1e-4
        if self.resting:
            self.cap[2] = 0.74 + 0.1875
        o["obj_pos"][0] = self.cap.copy()
        o["obj_quat"][0] = np.array([math.cos(self.yaw / 2), 0, 0, math.sin(self.yaw / 2)])
        o["contacts"] = []
        if self.resting:
            o["contacts"].append({"a": "cap", "b": "bottle", "force": 1.0, "point": self.cap, "normal": np.zeros(3)})
        if self.held:
            for link, az in (("RightHandThumb3", -90), ("RightHandIndex4", 30), ("RightHandMiddle4", 150)):
                pt = self.cap + 0.0152 * np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0]) + [0, 0, 0.008]
                o["contacts"].append({"a": link, "b": "cap", "force": 1.0, "point": pt, "normal": np.zeros(3)})
        if self.resting and self.catches and self.yaw <= -math.radians(8.0):
            o["extra"]["cap_thread_engaged"] = 1.0
        self.ctx.scene.update(o)
        return o

    def run(self, skill, seconds, start=True):
        if start:
            self.obs()
            skill.start(self.ctx)
        st = Status.RUNNING
        for _ in range(int(seconds * 60)):
            self.t += 1 / 60
            self.ctx.t = self.t
            self.obs()
            st = skill.step(self.ctx)
            if st != Status.RUNNING:
                skill.stop(self.ctx)
                break
        return st


class SeatKin(AzKin):
    """The held cap follows the commanded object pose (perfect arm) until it rests on the mate."""

    def __init__(self, world):
        super().__init__(-180, 180)
        self.w = world

    def solve(self, side, goal, **kw):
        w = self.w
        if w.held:
            p_obj = np.asarray(goal.p) + goal.R @ w.p_rel if hasattr(w, "p_rel") else np.asarray(goal.p)
            w.cap = np.array([p_obj[0], p_obj[1], max(p_obj[2], 0.74 + 0.1875)])
            R_obj = goal.R @ w.R_rel if hasattr(w, "R_rel") else goal.R
            w.yaw = math.atan2(R_obj[1, 0], R_obj[0, 0])
        self.p, self.R = np.asarray(goal.p, float).copy(), np.asarray(goal.R, float).copy()
        return IKSolution(True, 0.0, 0.0, {"R_elbow_flex": 1.0})


def _seat(world):
    world.ctx.blackboard["grasp_T_cap"] = (np.zeros(3), np.eye(3))
    world.ctx.blackboard["pinch_a_cap"] = 1.1
    world.ctx.blackboard["q_contact_cap"] = FakeHand().measured(None)
    world.p_rel, world.R_rel = np.zeros(3), np.eye(3)
    return ThreadSeat("R", "cap", "bottle", None, FakeShape(), push_N=1.0, lower_mm_s=40.0, turn_rate_deg_s=90.0,
                      catch_turn_deg=30.0)


def test_thread_seat_presses_and_catches_in_the_human_way():
    w = SeatWorld(catches=True)
    sk = _seat(w)
    st = w.run(sk, 6.0)
    assert st == Status.DONE
    bb = w.ctx.blackboard
    assert bb["seat_mode_cap"] == "press" and bb["twist_live_cap"] is True
    ev = [m["event"] for m in w.ctx.log if m.get("skill") == "thread_seat"]
    assert ev[:3] == ["aligned", "rest", "caught"]
    assert w.yaw < -math.radians(7.9) and w.resting


def test_thread_seat_drop_in_is_the_labelled_fallback():
    w = SeatWorld(catches=False)
    sk = _seat(w)
    # the cap never catches in the press mode: after catch_turn_deg the skill drops it in (fallback), re-pinches,
    # turns again, and gives up honestly when it still does not catch
    st = w.run(sk, 12.0)
    ev = [m["event"] for m in w.ctx.log if m.get("skill") == "thread_seat"]
    assert "no_catch" in ev and sk.mode == "drop_in"
    assert st == Status.FAILED


# ---- the hand-over from the plan's pinch ------------------------------------------------------------------------------
def _tips_at(ctx, az_deg, F=1.0, r=0.0152, z=0.008):
    p_c = np.asarray(ctx.obs["obj_pos"][0], float)
    return [{"a": f"RightHand{l}", "b": "cap", "force": F,
             "point": p_c + np.array([r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), z]), "normal": np.zeros(3)}
            for l, a in zip(("Thumb3", "Index4", "Middle4"), az_deg)]


def test_from_pinch_needs_the_rubric_tripod_and_says_why_not():
    # interim26's hand-over: three tips at 1 N on the side wall but a 184 deg azimuth gap -> not live, reason logged
    ctx = make_ctx(AzKin(-100, 0))
    ctx.obs["contacts"] = _tips_at(ctx, (-128, 140, 56))
    ctx.scene.update(ctx.obs)
    sk = TwistStrokes("R", "cap", None, AzShape(), direction=+1, n_strokes=3, mate="bottle")
    sk.start(ctx)
    ev = [m for m in ctx.log if m.get("skill") == "twist_strokes" and m.get("event") in ("from_pinch", "not_live")]
    assert ev[-1]["event"] == "not_live" and any("gap 184" in w for w in ev[-1]["why"]) and sk.phase == "approach"
    # the same tips 132 deg apart: the stroke turns from the held pinch
    ctx = make_ctx(AzKin(-100, 0))
    ctx.obs["contacts"] = _tips_at(ctx, (0, 132, -132))
    ctx.scene.update(ctx.obs)
    sk = TwistStrokes("R", "cap", None, AzShape(), direction=+1, n_strokes=3, mate="bottle")
    sk.start(ctx)
    assert any(m.get("event") == "from_pinch" for m in ctx.log) and sk.phase == "turn"


def test_net_hand_force_is_the_push_on_the_part():
    ctx = make_ctx(AzKin(-100, 0))
    n = np.array([1.0, 0.0, 0.0])
    # contact normals point from entity a to entity b: a hand link (a) pushing the cap (b) along +x
    ctx.obs["contacts"] = [{"a": "RightHandIndex4", "b": "cap", "force": 2.0, "point": np.zeros(3), "normal": n},
                           {"a": "cap", "b": "RightHandThumb3", "force": 3.0, "point": np.zeros(3), "normal": n}]
    F = U.net_hand_force(ctx, "R", "cap")
    # index pushes the cap +2 x; the thumb (b) receives +3 x from the cap, i.e. pushes the cap -3 x
    assert F == pytest.approx([-1.0, 0.0, 0.0])


# ---- ThreadSeat(control="track") ---------------------------------------------------------------------------------------
class SeatWorldAxial(SeatWorld):
    """SeatWorld whose part-mate contact presses along the mate's axis (the track mode's press loop reads the axial
    component of the contact force)."""

    def obs(self):
        o = super().obs()
        for c in o["contacts"]:
            if {c["a"], c["b"]} == {"cap", "bottle"}:
                c["normal"] = np.array([0.0, 0.0, 1.0])
        self.ctx.scene.update(o)
        return o


def test_thread_seat_track_aligns_lowers_presses_and_catches():
    w = SeatWorldAxial(catches=True)
    w.cap = np.array([0.0, 0.2, 0.74 + 0.1875 + 0.030])            # carried in 30 mm above the thread start
    w.ctx.kin.p = w.cap.copy()
    w.ctx.blackboard["grasp_T_cap"] = (np.zeros(3), np.eye(3))
    w.ctx.blackboard["pinch_a_cap"] = 1.1
    w.ctx.blackboard["pinch_af_cap"] = {"thumb": 1.1, "index": 1.1, "middle": 1.1}
    w.ctx.blackboard["q_contact_cap"] = FakeHand().measured(None)
    w.p_rel, w.R_rel = np.zeros(3), np.eye(3)
    sk = ThreadSeat("R", "cap", "bottle", None, FakeShape(), control="track", drop_in=False, push_N=1.0,
                    lower_mm_s=40.0, turn_rate_deg_s=90.0, catch_turn_deg=30.0)
    st = w.run(sk, 6.0)
    assert st == Status.DONE
    ev = [m["event"] for m in w.ctx.log if m.get("skill") == "thread_seat"]
    assert ev[:4] == ["start_track", "aligned", "rest", "caught"]
    bb = w.ctx.blackboard
    assert bb["seat_mode_cap"] == "press" and bb["twist_live_cap"] is True and "pinch_af_cap" in bb
    assert w.yaw < -math.radians(7.9) and w.resting
