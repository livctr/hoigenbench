"""Pure-geometry tests of the precision family (no simulator): surface sampling, applicability, pinch-site search,
grasp-type choice and the tip-contact targets."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from hoigenbench.grasp.families import precision as PR

Q_LIE = [0.7071068, 0.0, 0.7071068, 0.0]


def cap():
    return {"name": "cap", "kind": "free", "mass": 0.003,
            "parts": [{"name": "body", "primitive": "cylinder", "size": [0.0152, 0.008], "pos": [0, 0, 0.008]}]}


def pen():
    return {"name": "pen", "kind": "free", "mass": 0.0056,
            "parts": [{"name": "barrel", "primitive": "cylinder", "size": [0.0042, 0.0735], "pos": [0, 0, 0.0042],
                       "quat": Q_LIE}]}


def spoon():
    return {"name": "spoon", "kind": "free", "mass": 0.03,
            "parts": [{"name": "handle", "primitive": "box", "size": [0.0525, 0.0065, 0.0015], "pos": [-0.045, 0, 0.0065],
                       "graspable": True},
                      {"name": "bowl", "primitive": "ellipsoid", "size": [0.031, 0.02, 0.006], "pos": [0.0665, 0, 0.006],
                       "graspable": False}]}


def test_part_points_lie_on_the_primitive():
    P = PR.part_points({"primitive": "cylinder", "size": [0.01, 0.02], "pos": [0, 0, 0.02]})
    r = np.hypot(P[:, 0], P[:, 1])
    assert np.all(r <= 0.01 + 1e-9) and P[:, 2].min() >= -1e-9 and P[:, 2].max() <= 0.04 + 1e-9
    B = PR.part_points({"primitive": "box", "size": [0.01, 0.02, 0.005]})
    assert np.allclose(np.abs(B).max(0), [0.01, 0.02, 0.005])
    S = PR.part_points({"primitive": "sphere", "size": [0.012]})
    assert np.allclose(np.linalg.norm(S, axis=1), 0.012)


def test_dims_and_com():
    d = PR.dims(pen())
    assert abs(d[0] - 0.147) < 2e-3 and abs(d[1] - 0.0084) < 1e-3
    assert np.allclose(PR.object_com(cap()), [0, 0, 0.008])


def test_applicable_by_geometry():
    assert PR.applicable(cap()) > 0.5
    assert PR.applicable(pen()) > 0.5
    assert PR.applicable(spoon()) > 0.5              # the handle is a thin rod although the bowl is 40 mm wide
    bottle = {"kind": "free", "mass": 0.5, "parts": [{"primitive": "cylinder", "size": [0.034, 0.1], "pos": [0, 0, 0.1]}]}
    assert PR.applicable(bottle) == 0.0
    fixture = dict(cap(), kind="fixture_part")
    assert PR.applicable(fixture) == 0.0


def test_pen_is_pinched_across_its_barrel_near_the_centre():
    sites = PR.plan_site(pen(), np.zeros(3), np.eye(3), 0.0, toward_xy=(0.0, -0.4))
    s = sites[0]
    assert abs(2 * s.half_width - 0.0084) < 1.5e-3            # across the barrel
    assert abs(s.thumb_dir_w[0]) < 0.2                         # pinch line across x (the barrel lies along x)
    assert s.thumb_dir_w[1] < 0                                # thumb toward the shoulder side (-y)
    assert np.linalg.norm(s.base_w[:2]) < 0.012                # near the centre of mass


def test_spoon_has_a_tall_site_at_the_raised_handle_end():
    sp = spoon()
    sp["parts"][0]["quat"] = [0.999, 0.0, 0.047, 0.0]          # handle tilted up toward its far end (YCB-like)
    sites = PR.plan_site(sp, np.zeros(3), np.eye(3), 0.0, toward_xy=(0.0, -0.4), k=5)
    assert any(s.top >= PR.H_PAD - 1e-3 for s in sites)


def test_choose_type_by_size():
    sites = PR.plan_site(cap(), np.zeros(3), np.eye(3), 0.0, toward_xy=(0.0, -0.4))
    assert PR.choose_type(sites[0], cap()) == 14               # a 30 mm cap: tripod
    s = PR.plan_site(pen(), np.zeros(3), np.eye(3), 0.0, toward_xy=(0.0, -0.4))[0]
    assert PR.choose_type(s, pen()) in (24, 9)                # a thin rod: a pinch across it
    pill = {"kind": "free", "mass": 0.00035, "parts": [{"primitive": "cylinder", "size": [0.005, 0.002], "pos": [0, 0, 0.002]}]}
    s = PR.plan_site(pill, np.zeros(3), np.eye(3), 0.0, toward_xy=(0.0, -0.4))[0]
    assert PR.choose_type(s, pill) == 24


def test_antipodal_rule_rejects_oblique_lines_across_a_box():
    box = {"kind": "free", "mass": 0.03, "parts": [{"primitive": "box", "size": [0.05, 0.0075, 0.004], "pos": [0, 0, 0.004]}]}
    for s in PR.plan_site(box, np.zeros(3), np.eye(3), 0.0, toward_xy=(0.3, -0.4), k=5):
        assert 2 * s.half_width <= PR.ANTIPODAL_TOL * 0.015 + 0.001 + 1e-6


def test_tip_targets_rest_on_the_support_for_a_flat_object():
    view = SimpleNamespace(base=np.array([0.1, 0.2, 0.74]), axis=np.array([0, 0, 1.0]))
    dirs = {"thumb": np.array([0.0, -1.0, 0.0]), "index": np.array([0.0, 1.0, 0.0])}
    T = PR.tip_targets(view, 0.005, dirs, h_t=0.0015)          # a 2 mm key: below the tip hemisphere
    for f, p in T.items():
        assert abs(p[2] - (0.74 + 0.0004)) < 1e-9
        assert 0.005 < abs(p[1] - 0.2) < 0.005 + PR.R_TIP + 1e-9
    T2 = PR.tip_targets(view, 0.005, dirs, h_t=0.007)          # taller: the hemisphere touches the wall at h_t
    assert abs(T2["index"][2] - (0.74 + 0.007 - PR.R_TIP)) < 1e-9


def test_stable_heights_keep_pads_near_the_equator_of_a_lying_cylinder():
    batt = {"kind": "free", "mass": 0.023, "parts": [{"primitive": "cylinder", "size": [0.00725, 0.025],
                                                      "pos": [0, 0, 0.00725], "quat": Q_LIE}]}
    s = PR.plan_site(batt, np.zeros(3), np.eye(3), 0.0, toward_xy=(0.0, -0.4))[0]
    h = PR.stable_heights(batt, np.zeros(3), np.eye(3), s, 0.0)
    r, lim = 0.00725, 0.00725 * math.sin(math.radians(PR.WALL_TILT_MAX_DEG))
    assert len(h) >= 3
    assert np.all(np.abs(h - r) <= lim + 0.0015)               # within the 30-deg band about the axis (1 mm bins)
    hc = PR.stable_heights(cap(), np.zeros(3), np.eye(3), PR.plan_site(cap(), np.zeros(3), np.eye(3), 0.0,
                                                                        toward_xy=(0.0, -0.4))[0], 0.0)
    assert hc.min() < 0.002 and hc.max() > 0.014               # an upright cylinder: every height


def test_site_centre_lies_on_the_graspable_parts():
    sp = spoon()                                               # its COM is over the (non-graspable) bowl
    for s in PR.plan_site(sp, np.zeros(3), np.eye(3), 0.0, toward_xy=(0.0, -0.4), k=5):
        assert 2 * s.half_width <= 0.013 + 1.5e-3              # across the 13 mm handle, never obliquely across its end
    key = {"kind": "free", "mass": 0.006, "parts": [
        {"primitive": "box", "size": [0.01, 0.0115, 0.0011], "pos": [-0.0115, 0, 0.0011], "graspable": True},
        {"primitive": "box", "size": [0.0115, 0.004, 0.0011], "pos": [0.01, 0, 0.0011], "graspable": False}]}
    assert PR.plan_site(key, np.zeros(3), np.eye(3), 0.0, toward_xy=(0.0, -0.4))   # the bow's centroid gives a site
