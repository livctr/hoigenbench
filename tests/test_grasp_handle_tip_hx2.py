"""The lever-tip lateral pinch (handle_tip.py) is opt-in; its tune mapping; the shared key-grip skills'
direction hooks."""
from __future__ import annotations

import numpy as np

from hoigenbench.grasp.families import handle as H
from hoigenbench.grasp.families import handle_tip as HT


def test_default_is_the_bar_wrap():
    assert H.TUNE["lever_grasp"] == "auto"     # 2.5: tip recipe on faucet levers, wrap elsewhere
    assert H.TUNE["grasp_by_fixture"]["lever"] == "wrap"
    assert H.TUNE["actuate_rot_frac"] is None              # the Actuate held-point option only acts with a fraction


def test_tune_lt_maps_keys_without_touching_the_family_tune():
    T = HT.tune_lt(dict(H.TUNE, lt_b0=0.05))
    assert T["kl_b0"] == 0.05 and T["lt_b0"] == 0.05
    assert T["kl_side_gap"] == HT.LT_TUNE["lt_side_gap"]
    assert T["grip_margin"] == HT.LT_TUNE["lt_grip_margin"]
    assert T["actuate_corr_clip"] is False
    assert H.TUNE["grip_margin"] == 2.0 and "kl_b0" in H.TUNE and H.TUNE["kl_b0"] == 0.04


def test_direction_hooks():
    assert hasattr(H.KnobLateralGrasp, "_dirs") and hasattr(H.KnobLateralRelease, "_dirs")
    assert HT.LeverTipGrasp._dirs is not H.KnobLateralGrasp._dirs
    assert HT.LeverTipRelease._dirs is not H.KnobLateralRelease._dirs
    assert issubclass(HT.LeverTipActuate, H.Actuate) and issubclass(HT.LeverTipHold, H.KnobLateralHold)


def test_held_point_arc_formula():
    """Actuate's actuate_rot_point: the held point follows the hinge's arc while the hand turns by the fraction."""
    piv = np.array([0.0, 0.2, 0.9])
    ax = np.array([-1.0, 0.0, 0.0])
    p_o0, R_o0 = piv + np.array([0.0, -0.012, 0.0]), np.eye(3)       # the handle frame at capture
    p_w0, R_w0 = np.array([0.02, 0.05, 0.88]), np.eye(3)             # the wrist at capture
    c0 = piv + np.array([0.0, -0.10, 0.0])                            # the held point (on the lever's axis)
    q, frac = np.radians(25.0), 0.0
    dR = H._rotv(ax, q)
    R_goal = H._slerp_R(R_o0, dR @ R_o0, frac)
    p_goal = piv + dR @ (c0 - piv) - (R_goal @ R_o0.T) @ (c0 - p_o0)
    dRg = R_goal @ R_o0.T                                             # transport.wrist_for_object
    p_w, R_w = p_goal + dRg @ (p_w0 - p_o0), dRg @ R_w0
    held = p_w + R_w @ (R_w0.T @ (c0 - p_w0))                         # where the hand's held point goes
    assert np.allclose(held, piv + dR @ (c0 - piv), atol=1e-9)
    assert np.allclose(R_w, np.eye(3))                                # frac 0: the hand does not turn
