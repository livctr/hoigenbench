"""Handle VERSION 2.7: edge grips on hinged panels without handle geometry (microwave door, raised toilet lid).
No simulation: a two-body MJCF compiled with MuJoCo, geometry only."""
import math

import mujoco
import numpy as np

from hoigenbench.grasp.families import handle as H

DOOR = """<mujoco><worldbody><body name="door" pos="0 0 0">
<joint name="hinge" type="hinge" axis="0 0 -1" range="0 1.745"/>
<geom name="door_slab" type="box" pos="0.165 0.015 0.1" size="0.165 0.015 0.1" mass="1"/>
</body></worldbody></mujoco>"""


def test_version_and_constants():
    assert H.VERSION in ("2.7", "2.8") and H.CUSTOM_FIXTURES is True
    assert 0.0 < H.MW_EDGE_MIN_DEG < 12.0                  # below the microwave's pop-open angle (12 deg)
    assert 45.0 <= H.LID_EDGE_MIN_DEG < H.LID_EDGE_ARC_DEG < 90.0 + 12.0
    assert all(-0.03 < s < 0.0 for s in H.LID_EDGE_STATIONS)


def test_slab_lever_door_geometry():
    m = mujoco.MjModel.from_xml_string(DOOR)
    j = H._model_joint(m, "door")
    g = H._slab_lever(m, "door_slab", j, +1.0)
    assert np.allclose(g["z_b"], [1.0, 0.0, 0.0])            # from the hinge side to the free edge
    assert math.isclose(g["length"], 0.33, abs_tol=1e-9)
    assert math.isclose(g["radius"], 0.015, abs_tol=1e-9)    # half the door's thickness
    assert np.allclose(g["out_b"], [0.0, -1.0, 0.0])         # +q (axis -z) swings the free edge toward -y: the thumb's face
    assert np.allclose(g["p_bh"], [0.0, 0.015, 0.1])
    gl = H._slab_lever(m, "door_slab", j, -1.0)               # driven toward -q: the other face
    assert np.allclose(gl["out_b"], [0.0, 1.0, 0.0])
