"""hoigenbench.grasp.priors: keypoint layout, similarity alignment, hand v3 retargeting round trip.
Synthetic data only (no dataset, no MANO file needed; the MANO test skips when the user's model is absent)."""
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hoigenbench.grasp.priors import keypoints as K
from hoigenbench.grasp.priors.retarget import HandRetargeter, umeyama


@pytest.fixture(scope="module")
def rt():
    return HandRetargeter("R")


def test_layout_complete():
    assert len(K.NAMES) == 21 and sorted(K.OURS) == list(range(21))
    assert sorted(K.MANO_TO_CANON.values()) == sorted(set(range(21)) - set(K.TIPS))


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(6, 3))
    R = Rotation.random(random_state=3).as_matrix()
    Y = 1.3 * X @ R.T + np.array([0.1, -0.2, 0.3])
    s, R2, t = umeyama(X, Y)
    assert abs(s - 1.3) < 1e-9 and np.allclose(R2, R, atol=1e-9)
    assert np.allclose(s * X @ R2.T + t, Y, atol=1e-9)


def _feasible_q(rt, rng):
    """A posture inside the ranges and the thumb comfort margin, with free-motion DIP = 2/3 PIP."""
    q = rt.lo + rng.uniform(0.25, 0.75, len(rt.lo)) * (rt.hi - rt.lo)
    for f in rt.pip:
        q[rt.dip[f]] = np.clip(rt.FREE_RATIO * q[rt.pip[f]], rt.lo[rt.dip[f]], rt.hi[rt.dip[f]])
    return q


def test_round_trip_bones(rt):
    rng = np.random.default_rng(0)
    for k in range(3):
        q = _feasible_q(rt, rng)
        kp = rt.keypoints(q)
        R = Rotation.random(random_state=k).as_matrix()
        res = rt.fit(1.12 * kp @ R.T + np.array([0.3, -0.1, 0.5]))      # any frame, any hand size
        qf = np.array([res.q[j] for j in rt.joints])
        err = np.degrees(np.abs(qf - q))
        assert res.resid_mm[1:].max() < 3.0, res.resid_mm
        assert np.median(err) < 1.0 and err.max() < 8.0, (rt.joints[int(np.argmax(err))], err.max())
        assert abs(res.T[0] - 1 / 1.12) < 0.02


def test_left_is_mirror_of_right(rt):
    rng = np.random.default_rng(5)
    kp = rt.keypoints(_feasible_q(rt, rng))
    rl = HandRetargeter("L")
    a, b = rt.fit(kp), rl.fit(K.mirror_x(kp))
    for j, v in a.q.items():
        assert abs(b.q["L" + j[1:]] - v) < math.radians(0.5), j


def test_targets_roundtrip(rt):
    rng = np.random.default_rng(7)
    q = _feasible_q(rt, rng)
    t = rt.targets_from_q(q)
    q2 = rt.q_from_targets(t)
    assert np.allclose(q, q2, atol=1e-9)                # free-motion DIP ratio: exact
    assert all(n.endswith("_curl") or n in rt.joints for n in t)


def test_thumb_margin_respected(rt):
    rng = np.random.default_rng(9)
    q = rt.lo + rng.uniform(0.02, 0.98, len(rt.lo)) * (rt.hi - rt.lo)
    res = rt.fit(rt.keypoints(q))
    assert res.thumb["ok"] and min(res.thumb["margin_deg"].values()) >= 6.0 - 1e-6


def test_mano_rodrigues_and_optional_model():
    from hoigenbench.grasp.priors.mano import Mano, _rodrigues, find_model
    aa = np.array([[0.3, -0.2, 0.9], [0.0, 0.0, 0.0]])
    assert np.allclose(_rodrigues(aa), Rotation.from_rotvec(aa).as_matrix(), atol=1e-12)
    try:
        find_model("right")
    except FileNotFoundError:
        pytest.skip("the user's MANO model is not installed")
    m = Mano.load("right")
    v, j = m.forward(np.zeros(48), np.zeros(10), flat_hand_mean=True)
    assert v.shape == (778, 3) and j.shape == (16, 3)
    assert np.allclose(j, m.J_regressor @ m.v_template, atol=1e-9)    # rest pose: joints at the template's


def test_power_prior_declines_without_prior(monkeypatch):
    from hoigenbench.grasp.priors import power_prior
    monkeypatch.delenv("HGB_GRASP_PRIOR", raising=False)
    with pytest.raises(NotImplementedError):
        power_prior.load_prior(None)


def test_round_wrap_descriptor_and_targets():
    from hoigenbench.grasp.priors.geometry import contact_targets, plan_wrap_seeds, round_wrap_descriptor
    # a synthetic right-hand side wrap on a vertical cylinder r 33 mm, H 120 mm: palm at azimuth 30 deg, 60 mm up,
    # knuckle line tilted 15 deg (index end up), thumb tip 110 deg the other way round at palm height + 10 mm
    r, H, az_p = 0.033, 0.12, math.radians(30)
    kp = np.zeros((21, 3))
    n = np.array([math.cos(az_p), math.sin(az_p), 0.0])
    tang = np.cross([0, 0, 1.0], n)
    mcp = n * (r + 0.02) + np.array([0, 0, 0.06])
    kline = math.cos(math.radians(15)) * np.array([0, 0, 1.0]) - math.sin(math.radians(15)) * tang
    kp[5], kp[17] = mcp + 0.04 * kline, mcp - 0.04 * kline
    at = az_p - math.radians(110)
    kp[4] = np.array([math.cos(at), math.sin(at), 0]) * r + np.array([0, 0, 0.07])
    ai = az_p + math.radians(90)
    kp[8] = np.array([math.cos(ai), math.sin(ai), 0]) * r + np.array([0, 0, 0.06])
    d = round_wrap_descriptor(kp, (0, 0, 0), (0, 0, 1), H, radius=r)
    assert abs(d["tilt_deg"] - 15) < 1e-6 and abs(d["thumb_az_deg"] + 110) < 1e-6 and abs(d["h_palm_m"] - 0.06) < 1e-9
    assert abs(d["thumb_dz_m"] - 0.01) < 1e-9 and d["side_wrap"]
    s = plan_wrap_seeds([d, d], height=0.10)
    assert abs(s["tilt_deg"] - 15) < 1e-6 and abs(s["h_m"] - 0.05) < 1e-9
    t = contact_targets(d, 0.03, 0.10)
    assert abs(np.linalg.norm(t["thumb_tip"][0][:2]) - 0.03) < 1e-9 and abs(t["palm"][0][2] - 0.05) < 1e-9
