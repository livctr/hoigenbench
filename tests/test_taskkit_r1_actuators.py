"""Object-owned actuators (R1 adhesive patches): the composer appends them after the body's and writes
<numeric hgb_body_nu>; nothing changes for scenes without them. Fast checks without the body."""
import mujoco
import numpy as np

from hoigenbench.sim import scene as SC
from hoigenbench.sim.body import body_nu
from hoigenbench.sim.objects.base import ObjectParts


class _Body:
    actuator_names = ["a0", "a1"]


def test_no_object_actuators_adds_nothing():
    parts = [ObjectParts(name="x"), ObjectParts(name="y")]
    assert SC._object_actuator_xml(parts) == ""
    assert SC._object_actuator_custom(_Body(), parts) == ""


def test_object_actuators_declared_on_parts():
    p = ObjectParts(name="lid")
    p.actuator = '<general name="lid_adh_0" body="lid_adh_0" gainprm="0" biastype="affine" biasprm="2 0 0"/>'
    p.actuator_ctrl = {"lid_adh_0": 0.0}
    assert SC._object_actuator_xml([ObjectParts(name="x"), p]) == p.actuator
    assert SC._object_actuator_custom(_Body(), [p]) == '<numeric name="hgb_body_nu" data="2"/>'


def test_body_nu_reads_the_numeric():
    xml = """<mujoco><custom><numeric name="hgb_body_nu" data="1"/></custom><worldbody><body name="b">
      <joint name="j" type="hinge"/><geom size="0.1"/><body name="c" pos="0 0 0.3"><geom size="0.05"/></body></body>
      </worldbody><actuator><position name="p" joint="j"/><general name="g" body="c" gainprm="0" biastype="affine"
      biasprm="1 0 0"/></actuator></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    assert m.nu == 2 and body_nu(m) == 1
    m2 = mujoco.MjModel.from_xml_string(xml.replace('<custom><numeric name="hgb_body_nu" data="1"/></custom>', ""))
    assert body_nu(m2) == 2


def test_ctrl_full():
    class S:
        object_actuator_names: list = []
        object_ctrl = None
        ctrl_full = SC.Scene.ctrl_full
    s = S()
    c = np.arange(3.0)
    assert s.ctrl_full(c) is c                      # no object actuators: the same array (bit-identical paths)
    s.object_actuator_names, s.object_ctrl = ["lid_adh_0"], np.array([0.0])
    assert s.ctrl_full(c).tolist() == [0.0, 1.0, 2.0, 0.0]
