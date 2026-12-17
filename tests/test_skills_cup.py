"""Stabilise(mode="steady") on the fake world of test_skills_reach (no MuJoCo).

The fake contact model: the palm touches once the arm has sought in 4 mm; each wrap digit touches when its commanded
flexion passes a threshold and presses harder the further its target goes past it (1 N + 20 N/rad); contact points sit
round the cup so the rubric's azimuth-gap rule holds when palm, thumb and three fingers touch.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.context import STIFF, Status
from test_skills_reach import FakeShape, FakeWorld, setup_module  # noqa: F401

CUP = np.array([0.13, 0.22, 0.74])
AZ = {"RightHand": 0.0, "RightHandMiddle3": 60.0, "RightHandRing3": 100.0, "RightHandPinky3": 140.0,
      "RightHandThumb3": -145.0}
TOUCH = {"R_middle_mcp_flex": ("RightHandMiddle3", 0.30), "R_ring_mcp_flex": ("RightHandRing3", 0.34),
         "R_little_mcp_flex": ("RightHandPinky3", 0.42), "R_thumb_cmc_flex": ("RightHandThumb3", 0.45)}


def _pt(link, z=0.04):
    a = math.radians(AZ[link])
    return list(CUP + np.array([0.032 * math.cos(a), 0.032 * math.sin(a), z]))


def _contacts(w, skill):
    out = []
    if skill.phase != "seek" or skill.seek_d >= 0.004:
        out.append({"a": "RightHand", "b": "cup", "force": 1.5, "point": _pt("RightHand"), "normal": [-1, 0, 0]})
    idx = w.cmd.index
    for act, (link, q0) in TOUCH.items():
        q = float(w.cmd.targets[idx[act]])
        if q > q0:
            out.append({"a": link, "b": "cup", "force": 1.0 + 20.0 * (q - q0), "point": _pt(link), "normal": [0, 0, 1]})
    return out


def _run(w, s, seconds):
    s.start(w.ctx)
    st = Status.RUNNING
    for _ in range(int(seconds * 60)):
        w.contacts = _contacts(w, s)
        w.step()
        st = s.step(w.ctx)
        if st != Status.RUNNING:
            break
    return st


def test_steady_closes_each_digit_at_touch_then_flags():
    from hoigenbench.skills.transport import Stabilise
    w = FakeWorld(hand0=(0.18, 0.20, 0.79))
    w.step()
    s = Stabilise("R", "cup", FakeShape(), mode="steady", stiff_hand=0.6, flag_tilt_deg=3.0)
    st = _run(w, s, 6.0)
    assert st == Status.RUNNING                                  # never DONE by itself
    assert s.phase == "hold"
    assert set(s.a_touch) == {"middle", "ring", "little", "thumb"} and not s.missed
    assert "index" not in s.digits                               # the passenger index is not closed
    ev = [r["event"] for r in w.ctx.log if r.get("skill") == "stabilise"]
    assert ev.index("wrap") < ev.index("touch") < ev.index("hold")
    assert w.ctx.blackboard["stabilised_cup"] is True
    assert w.cmd.stiffness[STIFF.index("R_hand")] == 0.6
    # the per-digit trim brings each digit near F_digit (1 N on its strongest link), not a squeeze
    F = {c["a"]: c["force"] for c in w.contacts}
    assert all(0.6 <= F[k] <= 1.6 for k in ("RightHandMiddle3", "RightHandRing3", "RightHandPinky3")), F
    s.stop(w.ctx)
    assert w.ctx.blackboard["stabilised_cup"] is False
    assert w.cmd.stiffness[STIFF.index("R_hand")] == 1.0


def test_steady_does_not_flag_without_three_long_fingers():
    from hoigenbench.skills.transport import Stabilise
    w = FakeWorld(hand0=(0.18, 0.20, 0.79))
    w.step()
    TOUCH_SAVE = dict(TOUCH)
    TOUCH["R_little_mcp_flex"] = ("RightHandPinky3", 9.0)        # the little finger never reaches the cup
    try:
        s = Stabilise("R", "cup", FakeShape(), mode="steady", a_max=3.0)
        _run(w, s, 8.0)
        assert w.ctx.blackboard["stabilised_cup"] is False
        assert "little" in s.missed or "little" not in s.a_touch
    finally:
        TOUCH.clear()
        TOUCH.update(TOUCH_SAVE)


def test_steady_lift_loop_lowers_the_hand_while_the_cup_is_lifted():
    from hoigenbench.skills.transport import Stabilise
    w = FakeWorld(hand0=(0.18, 0.20, 0.79))
    w.step()
    s = Stabilise("R", "cup", FakeShape(), mode="steady")
    s.start(w.ctx)
    o = w.ctx.scene.obj("cup")
    o.pos = o.pos + np.array([0.0, 0.0, 0.002])                  # base 2 mm up
    for _ in range(30):
        s._lift_loop(w.ctx, o)
    assert s.pz < -0.001
    o.pos = o.pos - np.array([0.0, 0.0, 0.002])                  # back on the table: the offset relaxes
    pz = s.pz
    for _ in range(30):
        s._lift_loop(w.ctx, o)
    assert pz < s.pz <= 0.0


def test_wrap_mode_is_unchanged_default():
    from hoigenbench.skills.transport import Stabilise
    s = Stabilise("R", "cup", FakeShape())
    assert s.mode == "wrap"
    try:
        Stabilise("R", "cup", FakeShape(), mode="squeeze")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown mode accepted")


def test_steady_lets_go_itself_after_release_after_s():
    from hoigenbench.skills.transport import Stabilise
    w = FakeWorld(hand0=(0.18, 0.20, 0.79))
    w.step()
    s = Stabilise("R", "cup", FakeShape(), mode="steady", release_after_s=0.5)
    s.start(w.ctx)
    st, z0, events = Status.RUNNING, None, []
    for _ in range(int(12.0 * 60)):
        c = _contacts(w, s)
        if s.phase == "let_go":                                   # the palm only leans once the hand opens
            c = [dict(x, force=min(x["force"], 1.2)) if x["a"] == "RightHand" else x for x in c]
            z0 = z0 if z0 is not None else float(w.wrist_cmd().p[2])
        w.contacts = c
        w.step()
        st = s.step(w.ctx)
        if st != Status.RUNNING:
            break
    events = [r["event"] for r in w.ctx.log if r.get("skill") == "stabilise"]
    assert st == Status.DONE
    assert "let_go" in events and "let_go_done" in events
    assert w.ctx.blackboard["stabilised_cup"] is False
    assert float(w.wrist_cmd().p[2]) - z0 > 0.04                 # lifted straight up before ending


def test_steady_regrip_after_the_grasp_breaks():
    from hoigenbench.skills.transport import Stabilise
    w = FakeWorld(hand0=(0.18, 0.20, 0.79))
    w.step()
    s = Stabilise("R", "cup", FakeShape(), mode="steady", regrip=True, regrip_after_s=0.4)
    s.start(w.ctx)
    broken_at = None
    for i in range(int(10.0 * 60)):
        c = _contacts(w, s)
        if s.phase == "hold" and w.ctx.blackboard.get("stabilised_cup") and broken_at is None:
            broken_at = i
        if broken_at is not None and i - broken_at < 60 and s.phase == "hold":
            c = [x for x in c if x["a"] != "RightHand"]           # the palm knocked off for 1 s
        w.contacts = c
        w.step()
        s.step(w.ctx)
    events = [r["event"] for r in w.ctx.log if r.get("skill") == "stabilise"]
    assert "regrip" in events
    assert events.count("hold") >= 2                              # closed again after the re-grasp
