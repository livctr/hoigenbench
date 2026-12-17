"""Reference-plan gaps G10 (open-container keep-outs) and G16 (renamed family steps). No
simulation."""
import inspect
from types import SimpleNamespace

import mujoco
import pytest

from hoigenbench.grasp import api
from hoigenbench.skills import kin as K
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Retry, Step

XML = """<mujoco><worldbody>
<body name="tote" pos="0.2 0.1 0.8"><freejoint/>
  <geom name="tote_floor" type="box" pos="0 0 0.0015" size="0.18 0.11 0.0015"/>
  <geom name="tote_n" type="box" pos="0 -0.1085 0.06" size="0.18 0.0015 0.06"/>
  <geom name="tote_f" type="box" pos="0 0.1085 0.06" size="0.18 0.0015 0.06"/>
  <geom name="tote_l" type="box" pos="-0.1785 0 0.06" size="0.0015 0.107 0.06"/>
  <geom name="tote_r" type="box" pos="0.1785 0 0.06" size="0.0015 0.107 0.06"/>
</body>
<body name="can" pos="0 0.3 0.8"><freejoint/>
  <geom name="can_body" type="cylinder" pos="0 0 0.05" size="0.037 0.05"/>
  <geom name="can_rim" type="cylinder" pos="0 0 0.101" size="0.035 0.001"/>
</body>
<body name="solo" pos="0.5 0 0.8"><freejoint/><geom type="sphere" size="0.03"/></body>
</worldbody></mujoco>"""


def _kin():
    k = object.__new__(K.Kin)
    k.mj, k.m = mujoco, mujoco.MjModel.from_xml_string(XML)
    return k


def test_open_container_detection():
    k = _kin()
    assert len(k.open_container_geoms("tote")) == 5          # floor + 4 walls, the centre is air
    assert k.open_container_geoms("can") == ()               # solid: the centre is inside the body cylinder
    assert k.open_container_geoms("solo") == ()              # one geom
    assert len(k.open_container_geoms("can", force=True)) == 2
    assert k.open_container_geoms("nope") == ()


def test_container_defaults_unchanged():
    sig = inspect.signature(K.Kin.default_keep_outs).parameters
    assert sig["containers"].default is None                 # None = the side's mode, default "capsule"
    k = _kin()
    k.container_mode = {}
    k.set_container_keep_outs("geom", "R")
    assert k.container_mode == {"R": "geom"}
    k.set_container_keep_outs(["tote"])
    assert k.container_mode == {"R": ("tote",), "L": ("tote",)}


class _Nop(Skill):
    name = "nop"
    claims = ()

    def step(self, ctx):
        return Status.DONE


def _gs():
    steps = [Step("R_reach", _Nop(), "R", on_fail=Retry("R_reach")),
             Step("R_wrap", _Nop(), "R", after="R_reach", when=api.step_over("R_reach")),
             Step("R_hold", _Nop(), "R_hand", after="R_wrap", until=api.hold_until("can_a"))]

    def release(after):
        return [Step("R_release", _Nop(), "R", after=after, when=api.step_over("R_hold"))]
    return api.GraspSteps(steps=steps, hold_step="R_hold", release=release)


def test_renamed_steps_and_predicates():
    gs = _gs().renamed("c2_")
    names = [s.name for s in gs.steps]
    assert names == ["c2_R_reach", "c2_R_wrap", "c2_R_hold"]
    assert gs.steps[1].after == "c2_R_reach" and gs.steps[0].on_fail.step == "c2_R_reach"
    assert gs.hold_step == "c2_R_hold" and gs.grasped("R") == "c2_R_wrap" and gs.check("R") == []
    rel = gs.release("my_place")
    assert rel[0].name == "c2_R_release" and rel[0].after == "my_place"
    ctx = SimpleNamespace(blackboard={"steps": {"R_reach": "running", "c2_R_reach": "done", "c2_R_hold": "running"}})
    assert gs.steps[1].when(ctx) is True                      # reads the renamed step's status
    assert rel[0].when(ctx) is False
    hold = gs.steps[2].until
    ctx.blackboard[api.release_key("can_a")] = True          # the shared key no longer ends a renamed hold
    assert hold(ctx) is False
    ctx.blackboard[api.release_key("can_a", "c2_")] = True
    assert hold(ctx) is True
    assert api.release_key("can_a", "c2_") == "grasp_release_can_a@c2_"
    assert _gs().renamed("") is not None and [s.name for s in _gs().renamed("").steps][0] == "R_reach"


def test_renamed_twice_in_one_plan():
    from hoigenbench.skills.executor import Plan
    a, b = _gs().renamed("c1_"), _gs().renamed("c2_")
    Plan(*(a.steps + a.release("c1_R_hold") + b.steps + b.release("c2_R_hold")))   # no duplicate names
    with pytest.raises(AssertionError):
        Plan(*(_gs().steps + _gs().steps))


def test_home_and_handle_hx7_defaults():
    from hoigenbench.grasp.families import handle as H
    from hoigenbench.skills import reach as RC
    h = RC.Home("R")
    assert h.via_check is True and h.via_err_m == 0.03 and h.lift_out == "auto"   # act only where the old path fails
    assert RC.Home("R", via_check=False, lift_out=False).via_check is False
    assert H._front_normal(None, {}) is None
    n = H._front_normal(SimpleNamespace(scene=None), {"mount": {"front_normal_world": [0, -2.0, 0]}})
    assert abs(n[1] + 1.0) < 1e-9                                               # unit, published frame if no scene
