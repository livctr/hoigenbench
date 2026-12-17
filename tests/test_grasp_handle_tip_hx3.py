"""The lever-tip force drive (handle_tip lt_force_drive) and Actuate's rot_point "contacts" are opt-in;
the force-drive actuator's arc pose and its hinge-torque force measure (no simulation)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from hoigenbench.grasp.families import handle as H
from hoigenbench.grasp.families import handle_tip as HT


def test_force_drive_is_opt_in():
    assert HT.LT_TUNE["lt_force_drive"] is False
    assert HT.LT_TUNE["lt_fd_lead_push_m"] == 0.045         # used only with the force drive
    assert issubclass(HT.LeverTipForceActuate, HT.LeverTipActuate)
    assert H.TUNE.get("actuate_rot_point") is None          # the family has no default held point
    T = HT.tune_lt(dict(H.TUNE))
    assert T["lt_force_drive"] is False and T["kl_force_drive"] is False


def _actuator(q0=0.0, qt=0.4363, rot_frac=0.0, rot_pt=None):
    a = HT.LeverTipForceActuate.__new__(HT.LeverTipForceActuate)
    piv = np.array([0.0, 0.3, 0.9])
    a.side, a.obj = "R", "lever"
    a.j = {"type": "hinge", "pivot_world": piv, "axis_world": np.array([-1.0, 0.0, 0.0])}
    a.T = {"actuate_rot_frac": rot_frac}
    a.q0, a.qt, a.fd_sg, a.fd_r = q0, qt, 1.0, 0.1
    a._rot_pt = rot_pt
    return a, piv


def test_pose_rot_frac_one_is_rigid_rotation_about_the_pivot():
    """With frac 1 (no held point) the commanded handle frame turns rigidly about the pivot (the family's arc)."""
    from hoigenbench.sim.objects import fixtures as FX
    a, piv = _actuator(rot_frac=1.0)
    ax = a.j["axis_world"]
    p_m, R_m = piv + np.array([0.0, -0.1, 0.0]), np.eye(3)
    a.fd_ref, a.fd_n = (p_m, R_m), (p_m, R_m)
    a.c = {"joint": a.j}
    orig = FX.handle_pose_at
    FX.handle_pose_at = lambda c, q: (piv + H._rotv(ax, q) @ (p_m - piv), H._rotv(ax, q) @ R_m)
    try:
        p, R = a._pose(0.3)
    finally:
        FX.handle_pose_at = orig
    dR = H._rotv(ax, 0.3)
    assert np.allclose(p, piv + dR @ (p_m - piv)) and np.allclose(R, dR)


def test_drive_force_is_the_hinge_torque_over_the_radius():
    """An upward 5 N push 0.1 m from a hinge whose axis is -x (so +q lifts) reads +5 N; the summed normal force counts
    every hand contact (the squeeze), the thumb's apart."""
    a, piv = _actuator()
    up = np.array([0.0, 0.0, 1.0])
    pt = piv + np.array([0.0, -0.1, 0.0])
    contacts = [  # the index under the lever pushing up 5 N (hand = geom1: force on the lever = +f n)
        {"a": "RightHandIndex3", "b": "lever", "force": 5.0, "point": pt, "normal": up},
        # the thumb on top pressing down 2 N, listed with the lever first (force on the lever = -f n)
        {"a": "lever", "b": "RightHandThumb3", "force": 2.0, "point": pt, "normal": up},
    ]
    ctx = SimpleNamespace(obs={"contacts": contacts})
    F, Fs, Fth, Fo = a.drive_force(ctx)
    tau_dir = float(np.cross(pt - piv, up) @ a.j["axis_world"])      # sign of an upward push's torque about the axis
    assert tau_dir > 0
    assert np.isclose(F, 3.0) and np.isclose(Fs, 7.0) and np.isclose(Fth, 2.0) and np.isclose(Fo, 5.0)


def test_contact_centroid_is_force_weighted():
    ctx = SimpleNamespace(obs={"contacts": [
        {"a": "RightHandIndex3", "b": "bar", "force": 3.0, "point": np.array([0.0, 0.0, 0.0]), "normal": np.zeros(3)},
        {"a": "bar", "b": "RightHand", "force": 1.0, "point": np.array([0.4, 0.0, 0.0]), "normal": np.zeros(3)},
        {"a": "LeftHand", "b": "bar", "force": 9.0, "point": np.array([9.0, 9.0, 9.0]), "normal": np.zeros(3)},
    ]})
    assert np.allclose(H._hand_contact_centroid(ctx, "R", "bar"), [0.1, 0.0, 0.0])


def test_fresh_capture_and_reach_check_are_opt_in():
    from hoigenbench.skills.transport import Carry
    # 2026-11-15: "auto" = on for the drawer class only (tests/test_grasp_handle_hx5.py)
    assert H.TUNE["actuate_fresh_capture"] == "auto" and tuple(H.TUNE["actuate_fresh_capture_fixtures"]) == ("drawer",)
    assert H.TUNE["bw_free_reach_check"] is False and H.TUNE["bw_free_reach_scales"][0] == 1.0
    assert issubclass(H.FreshCarry, Carry)
    st = H._fresh_transport("R", "door")("bench_ahold", lambda c: None, after="x", T=0.2, hold_T=1.0)
    assert isinstance(st.skill, H.FreshCarry) and st.lane == "R"
