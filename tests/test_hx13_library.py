"""kin.IKSolution final-error fields, the handle family's custom-fixture adapter helpers (no sim)."""
import math

import numpy as np

from hoigenbench.grasp.families import handle as H
from hoigenbench.skills.kin import IKSolution


def test_iksolution_final_fields_fall_back():
    s = IKSolution(True, 0.003, 0.01, {})                     # a stub / rig solution: no final fields
    assert s.pos_err_true_m == 0.003 and s.rot_err_true_rad == 0.01 and s.ok_true is True
    s2 = IKSolution(True, 0.003, 0.01, {}, pos_err_final_m=0.08, rot_err_final_rad=0.2, ok_final=False)
    assert s2.pos_err_m == 0.003 and s2.pos_err_true_m == 0.08 and s2.ok_true is False
    sm = s2.summary()
    assert sm["pos_err_mm"] == 3.0 and sm["pos_err_final_mm"] == 80.0 and sm["ok_final"] is False


def test_adapter_frame_and_root():
    # a hinge about +y through the origin; a box arm along +x from 0 to 70 mm, 16 mm proud (the toilet flush lever)
    j = {"type": "hinge", "axis_b": np.array([0.0, 1.0, 0.0]), "pos_b": np.zeros(3)}
    g = H._grip_from_geom(np.array([0.035, -0.016, 0.0]), np.eye(3), np.array([0.035, 0.005, 0.006]), 6, j)
    assert np.allclose(g["z_b"], [1.0, 0.0, 0.0]) and np.allclose(g["p_bh"], [0.0, -0.016, 0.0])
    assert math.isclose(g["length"], 0.07) and math.isclose(g["radius"], 0.006)
    R = H._frame_b(g["z_b"], np.array([0.0, -1.0, 0.0]))
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and np.allclose(R[:, 2], g["z_b"])
    # a grip pointing along its own 'out' (a lever pointing at the user) still gets a right-handed frame
    R2 = H._frame_b(np.array([0.0, -1.0, 0.0]), np.array([0.0, -1.0, 0.0]))
    assert np.allclose(R2.T @ R2, np.eye(3), atol=1e-12) and math.isclose(float(np.linalg.det(R2)), 1.0)


def test_q_open_override_and_version():
    assert H.VERSION in ("2.6", "2.7", "2.8") and H.CUSTOM_FIXTURES is True
    assert H.q_open_for({"fixture": "sash", "q_open": 0.32, "joint": {"range": [0.0, 0.32]}}) == 0.32
    assert H.q_open_for({"fixture": "drawer", "joint": {"range": [0.0, 0.3]}}) == 0.10       # ordinary: unchanged
