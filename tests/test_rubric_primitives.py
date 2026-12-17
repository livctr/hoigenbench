"""Shared rubric primitives: basics, signals (swing-twist, yaw, tilt, paths), containers (fill height), hygiene."""
import numpy as np
import pytest

from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.containers import Profile

HZ = 60.0
DEG = np.pi / 180


# ---- basics ---------------------------------------------------------------------------------------------------------
def test_ramp():
    assert B.ramp(0.05, 0.1, 0.3) == 1.0
    assert B.ramp(0.3, 0.1, 0.3) == 0.0
    assert B.ramp(0.2, 0.1, 0.3) == pytest.approx(0.5)
    assert B.ramp(float("nan"), 0.1, 0.3) == 0.0
    np.testing.assert_allclose(B.ramp(np.array([0.0, 0.2, 1.0]), 0.1, 0.3), [1.0, 0.5, 0.0])


def test_clean_episodes_merges_short_gaps_and_drops_short_episodes():
    m = np.zeros(40, bool)
    m[2:10] = True          # 8 frames
    m[11:20] = True         # 1-frame gap (16.7 ms < 30 ms) -> merged with the above
    m[22:30] = True         # 2-frame gap (33 ms) -> kept apart
    m[33:35] = True         # 2 frames = 33 ms < 50 ms -> dropped
    m[37:40] = True         # 3 frames = 50 ms -> kept
    c = B.clean_episodes(m, HZ)
    s, e = B.runs(c)
    assert list(zip(s, e)) == [(2, 20), (22, 30), (37, 40)]


def test_held_for_and_first_held():
    m = np.zeros(100, bool)
    m[10:20] = True          # 10 frames < 12
    m[30:45] = True          # 15 frames >= 0.2 s
    assert B.first_held(m, HZ, 0.2) == 30
    assert B.first_held(m, HZ, 0.2, start=31) == 31
    assert B.first_held(m, HZ, 0.2, start=35) is None   # [35, 47) not all True
    assert B.first_held(m, HZ, 0.2, before=30) is None
    assert B.first_true(m, None) is None


def test_window_semantics():
    assert B.window(None, 10, 100) is None
    assert B.window(5, None, 100) == slice(5, 100)
    assert B.window(5, 10, 100) == slice(5, 11)
    assert B.window(5, 10, 100, a_open=True, b_open=True) == slice(6, 10)
    assert B.ev_lt(1, 2) and not B.ev_lt(None, 2) and not B.ev_lt(1, None) and B.ev_le(2, 2)


def test_stationary_forward_looking():
    T = 120
    p = np.zeros((T, 3))
    p[60:, 0] = np.arange(T - 60) * 0.001          # 6 cm/s from frame 60
    q = np.tile([1.0, 0, 0, 0], (T, 1))
    st = B.stationary(p, q, HZ)
    assert st[0] and st[28] and not st[40]             # still for 0.5 s only up to frame ~29
    spin = q.copy()
    spin[:, 0], spin[:, 3] = np.cos(np.arange(T) * 0.01), np.sin(np.arange(T) * 0.01)   # 1.2 rad/s
    assert not B.stationary(np.zeros((T, 3)), spin, HZ).any()


# ---- signals --------------------------------------------------------------------------------------------------------
def test_swing_twist_recovers_twist():
    d = np.array([0.0, 0.0, 1.0])
    for tw in (-2.5, -0.3, 0.0, 0.7, 3.0):
        q = S.qmul(S.qaxis([1.0, 0.5, 0.0], 0.8), S.qaxis(d, tw))          # swing (axis ⟂ d) * twist about d
        sw, t, ang = S.swing_twist(q, d)
        assert ang == pytest.approx(tw, abs=1e-9)
        np.testing.assert_allclose(np.abs(S.qmul(sw, t)), np.abs(q), atol=1e-12)
        assert abs(np.dot(sw[1:], d)) < 1e-12                            # swing has no component along d


def test_forearm_twist_ignores_elbow_flexion():
    T = 200
    ts = np.linspace(0, 1, T)
    psi_true = 1.5 * np.sin(2 * np.pi * ts) + 2.0 * ts                      # pronation back and forth, drifting
    flex = 0.8 * ts                                                        # elbow flexes meanwhile
    d_local = np.array([-1.0, 0, 0])                                       # forearm axis in the hand frame
    q_up = np.tile(S.qaxis([0, 0, 1.0], 0.3), (T, 1))
    q_fore = S.qmul(q_up, S.qaxis(np.broadcast_to([0, 1.0, 0], (T, 3)), flex))
    q_hand = S.qmul(q_fore, S.qaxis(np.broadcast_to(d_local, (T, 3)), psi_true))
    elbow = np.zeros((T, 3))
    wrist = elbow + 0.25 * S.qrot(q_hand, np.broadcast_to(d_local, (T, 3)))
    psi = S.forearm_twist(q_up, q_hand, elbow, wrist)
    np.testing.assert_allclose(psi - psi[0], psi_true - psi_true[0], atol=1e-9)


def test_relative_yaw_unwraps_and_sign():
    T = 400
    ang = np.linspace(0, 6.807, T)                                         # 390 deg CCW about +z
    qb = np.tile(S.qaxis([0, 1.0, 0], 0.4), (T, 1))                        # bottle tilted: yaw is about ITS axis
    qc = S.qmul(qb, S.qaxis(np.broadcast_to([0, 0, 1.0], (T, 3)), ang))
    phi = S.relative_yaw(qb, qc)
    np.testing.assert_allclose(phi, ang, atol=1e-9)


def test_tilt_path_and_polygon():
    assert S.tilt(S.qaxis([1.0, 0, 0], 0.3)) == pytest.approx(0.3)
    p = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0.0]])
    assert S.path_length(p) == pytest.approx(2.0)
    assert S.straightness(p) == pytest.approx(2 / np.sqrt(2))
    poly = [[-0.6, 0], [0.6, 0], [0.6, 0.8], [-0.6, 0.8]]
    assert S.point_in_polygon([0.0, 0.4], poly) and not S.point_in_polygon([0.7, 0.4], poly)
    assert S.polygon_edge_distance(np.array([0.5, 0.4]), poly) == pytest.approx(0.1)
    assert not S.inset_inside(np.array([0.58, 0.4]), poly, 0.03)


# ---- containers -----------------------------------------------------------------------------------------------------
def test_fill_height_tapered_profile():
    prof = Profile([[0.003, 0.032], [0.098, 0.038]])                       # tapered cup, inner height 0.095
    H = 0.095
    for f in (0.1, 0.5, 0.75, 0.99):
        h = f * H
        r = 0.032 + 0.006 * f
        V = np.pi * h * (0.032 ** 2 + 0.032 * r + r ** 2) / 3                # frustum
        assert prof.height_for_volume(V) == pytest.approx(h, rel=1e-9)
        assert prof.volume_to(h) == pytest.approx(V, rel=1e-9)
    assert prof.height_for_volume(10.0) == pytest.approx(H)                 # overfill clips at the rim
    assert prof.height_for_volume(0.0) == 0.0
    # piecewise profile with a cylinder segment and a narrowing segment
    bottle = Profile([[0.0, 0.03], [0.1, 0.03], [0.12, 0.01]])
    V = np.pi * 0.03 ** 2 * 0.05
    assert bottle.height_for_volume(V) == pytest.approx(0.05)
    hs = np.linspace(0, 0.12, 50)
    np.testing.assert_allclose(bottle.height_for_volume(bottle.volume_to(hs)), hs, atol=1e-10)


def test_interior_test_in_moving_frame():
    prof = Profile([[0.003, 0.032], [0.098, 0.038]])
    pos = np.array([[0.1, 0.2, 0.74], [0.1, 0.2, 0.74]])
    quat = np.array([[1.0, 0, 0, 0], S.qaxis([1.0, 0, 0], np.pi / 2)])     # upright, then on its side
    pts = np.array([[[0.1, 0.2, 0.79], [0.1, 0.25, 0.79]],
                    [[0.1, 0.15, 0.74], [0.1, 0.2, 0.79]]])
    ins = prof.inside(pts, pos, quat)
    assert ins.tolist() == [[True, False], [True, False]]


# ---- hygiene --------------------------------------------------------------------------------------------------------
def test_ldlj_min_jerk_reach():
    hz = 120.0
    t = np.arange(0, 1.5, 1 / hz)

    def mj(s):
        s = np.clip(s, 0, 1)
        return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5

    x = 0.4 * mj(t - 0.25)                                                  # one 1-s reach starting at 0.25 s
    v, j = HY.filtered_derivatives(np.stack([x, 0 * x, 0 * x], -1), hz, cutoff_hz=0)
    a, b = int(0.25 * hz), int(1.25 * hz)
    val = HY.ldlj(v, j, hz, a, b)
    assert val == pytest.approx(-np.log(720 / 1.875 ** 2), abs=0.15)       # -5.32
    x2 = 0.2 * mj(2 * (t - 0.25)) + 0.2 * mj(2 * (t - 0.75))               # two sub-movements, same span
    v2, j2 = HY.filtered_derivatives(np.stack([x2, 0 * x2, 0 * x2], -1), hz, cutoff_hz=0)
    assert HY.ldlj(v2, j2, hz, a, b) < val - 0.5
    # the 8 Hz low-pass used by rubrics barely changes a smooth reach
    vf, jf = HY.filtered_derivatives(np.stack([x, 0 * x, 0 * x], -1), hz, cutoff_hz=8.0)
    assert HY.ldlj(vf, jf, hz, a, b) == pytest.approx(val, abs=0.3)


def test_joint_limits_and_self_penetration():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from fixtures.synth import Synth

    from hoigenbench.rubric.contacts import ContactTable
    sy = Synth(1.0)
    sy.contact("LeftHand", "LeftHandThumb1", np.arange(10), [0, 0, 0.6], [0, 0, 1.0], 2.0, 0.02)   # adjacent: ok
    sy.contact("LeftHand", "LeftLeg", np.arange(10), [0, 0, 0.6], [0, 0, 1.0], 2.0, 0.003)
    log = sy.build()
    log.arrays["qpos"][5, 7] = 2.0 + 3 * DEG                                 # range is [-2, 2]
    jl = HY.joint_limit_excess(log)
    assert jl["max_excess_rad"] == pytest.approx(3 * DEG, abs=1e-5) and jl["frame"] == 5
    sp = HY.self_penetration(ContactTable(log), log)
    assert sp["depth"] == pytest.approx(0.003) and sp["pair"] == "LeftHand-LeftLeg"
    assert frozenset(("LeftHand", "LeftHandThumb1")) in HY.adjacent_pairs(log)
