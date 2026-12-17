"""hoigenbench.skills.hand on the drink_water info (SMPL-X v3 hands): the 3-finger C-approach wrap on the 80 mm cup,
the left hand's direct wrap solve (the mirror of the right), tripod / pad pinch shapes inside the v3 thumb ranges,
thumb comfort, apertures, the closure recipe and the placement frames. Plans are cached on disk by grasp_wrap
(first run ~6 s per plan)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from hoigenbench.skills.hand import HandModel


@pytest.fixture(scope="module")
def dw():
    from hoigenbench.sim.env import Env, no_water_overrides
    from hoigenbench.skills.scene import SceneModel
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    env = Env(task, overrides=no_water_overrides(task))
    obs = env.reset()
    sc = SceneModel(env.info)
    sc.update(obs)
    return env.info, obs, sc


@pytest.fixture(scope="module")
def cup_wrap(dw):
    info, _, sc = dw
    cup = sc.obj("cup")
    return HandModel(info, "R").shape("wrap", radius=cup.radius_at(0.06), obj=cup, fingers=("middle", "ring", "little"))


def test_cup_wrap_three_fingers(dw, cup_wrap):
    info, _, sc = dw
    hs = cup_wrap
    rep = hs.plan_report
    assert hs.options["h"] == 0.06 and hs.options["tilt_deg"] == 15.0
    rim = sc.obj("cup").height * 1e3
    z = {k: v["z_mm"] for k, v in rep.items() if isinstance(v, dict) and "z_mm" in v}
    assert not any(k.startswith("index") for k in z)                  # the index takes no part in the wrap
    assert max(v for k, v in z.items() if k.split("_")[0] in ("middle", "ring", "little")) < rim - 10
    assert min(v for k, v in z.items() if k.split("_")[0] in ("middle", "ring", "little")) > 10   # above the table
    assert 50.0 <= z["thumb_tip"] <= rim - 12                          # the thumb pad on the body, below the rim
    assert rep["_pen_max_mm"] < 0.5
    assert hs.T_obj[0][2] > 0.030                                      # the wrist >= 30 mm above the table
    assert set(hs.channels) >= {"R_thumb", "R_middle", "R_ring", "R_little"} and hs.efforts["R_index"] == 0.04
    # the aperture scalar: continuous, open wider than closed, squeeze past contact on the flexors
    qs = [hs.at(a) for a in np.linspace(-1, 2, 61)]
    for q0, q1 in zip(qs, qs[1:]):
        assert max(abs(q1[k] - q0[k]) for k in q0) < 0.25
    hm = HandModel(info, "R")
    assert hm.aperture_m(hs.at(-1.0)) > hm.aperture_m(hs.at(1.0)) + 0.02
    assert hs.at(2.0)["R_middle_curl"] > hs.at(1.0)["R_middle_curl"]
    assert hs.at(2.0)["R_index_mcp_flex"] == pytest.approx(hs.at(1.0)["R_index_mcp_flex"])   # no index squeeze
    # targets stay 6 deg inside every joint range
    for a in (-1.0, 0.0, 1.0, 2.0):
        for k, v in hs.at(a).items():
            if not k.endswith("_curl"):
                assert hs.lo[k] + math.radians(6) - 1e-9 <= v <= hs.hi[k] - math.radians(6) + 1e-9, k
    ok, viol = hs.thumb_ok(hs.at(1.0))
    assert ok, viol


def test_closure_recipe(cup_wrap):
    hs = cup_wrap
    q4 = hs.closure(0.4)                                              # fingers at contact, thumb not yet moving
    for k in ("R_middle_mcp_flex", "R_ring_curl", "R_little_mcp_flex"):
        assert q4[k] == pytest.approx(hs._clip(hs.q_closed)[k], abs=1e-6)
    assert q4["R_thumb_mcp_flex"] == pytest.approx(hs._clip(hs.q_pre)["R_thumb_mcp_flex"], abs=1e-9)
    q1 = hs.closure(1.0)
    assert q1["R_middle_curl"] == pytest.approx(hs.at(2.0)["R_middle_curl"], abs=1e-9)
    assert q1["R_thumb_ip_flex"] == pytest.approx(hs.at(2.0)["R_thumb_ip_flex"], abs=1e-9)


def test_wrist_for_frames(dw, cup_wrap):
    _, _, sc = dw
    cup = sc.obj("cup")
    hs = cup_wrap
    a = hs.wrist_for(cup, region=(None, 0.0))
    b = hs.wrist_for(cup, region=(None, 90.0))
    # rotating the azimuth by 90 deg rotates the pose about the cup axis
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(b.p - cup.base, Rz @ (a.p - cup.base), atol=1e-9) and np.allclose(b.R, Rz @ a.R, atol=1e-9)
    s = hs.wrist_for(cup, region=(None, 0.0), standoff=0.04)
    d = (a.p - s.p) / 0.04
    assert np.allclose(d, hs.approach_dir(a.R), atol=1e-9)
    n = -a.R[:, 2]                                                    # the C approach: 40 deg off the palm normal
    assert math.degrees(math.acos(np.clip(d @ n, -1, 1))) == pytest.approx(40.0, abs=1e-6)
    up = hs.wrist_for(cup, region=(0.07, 0.0))
    assert np.allclose(up.p - a.p, cup.axis * 0.01, atol=1e-9)


def test_left_wrap_is_the_mirror_of_the_right(dw):
    info, _, sc = dw
    b = sc.obj("bottle")
    hr = HandModel(info, "R").shape("wrap", radius=b.radius_at(0.05), obj=b)
    hl = HandModel(info, "L").shape("wrap", radius=b.radius_at(0.05), obj=b)
    M, D = np.diag([1.0, -1.0, 1.0]), np.diag([-1.0, 1.0, 1.0])         # mirror plane through the palm azimuth
    assert np.linalg.norm(M @ hr.T_obj[0] - hl.T_obj[0]) < 1e-4
    assert np.allclose(M @ hr.T_obj[1] @ D, hl.T_obj[1], atol=1e-4)
    for k, v in hr.q_closed.items():
        assert hl.q_closed["L" + k[1:]] == pytest.approx(v, abs=1e-4)
    # upright: index knuckle above the little finger's, as for the right hand
    assert hl.plan_report["index_tip"]["z_mm"] > hl.plan_report["little_tip"]["z_mm"]


def test_tripod_and_pinch_inside_v3_ranges(dw):
    info, _, sc = dw
    cap = sc.obj("cap")
    for side in ("R", "L"):
        hm = HandModel(info, side)
        tr = hm.shape("tripod", radius=cap.radius, h=0.011)
        pn = hm.shape("pinch", radius=0.01)
        for hs in (tr, pn):
            q = hs.at(1.0)
            for k, v in hs.q_closed.items():                         # the solved posture itself, unclipped
                if not k.endswith("_curl"):
                    assert hs.lo[k] <= v <= hs.hi[k], (side, hs.kind, k)
            ok, viol = hs.thumb_ok(q)
            assert ok, (side, hs.kind, viol)
            ws = [hm.aperture_m(hs.at(a)) for a in (-1.0, 0.0, 0.5, 1.0)]
            assert all(x >= y - 1e-4 for x, y in zip(ws, ws[1:])), ws  # the aperture closes monotonically
        assert tr.channels == (f"{side}_thumb", f"{side}_index", f"{side}_middle")
        assert tr.approach_dir_local[2] < -0.8                        # down the cap axis, roughly along the palm normal
        p = tr.wrist_for(cap, region=(None, 0.0))
        assert np.all(np.isfinite(p.p)) and abs(np.linalg.det(p.R) - 1.0) < 1e-9


def test_relaxed_and_measured(dw):
    info, obs, _ = dw
    hm = HandModel(info, "R")
    r = hm.relaxed()
    assert set(r) == set(hm.names) and len(r) == 19
    meas = hm.measured(obs)
    assert set(meas) == set(hm.names)
    assert max(abs(meas[k] - r[k]) for k in r if not k.endswith("_curl")) < math.radians(15)   # the hand rests there
