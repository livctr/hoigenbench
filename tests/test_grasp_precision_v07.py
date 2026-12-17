"""Pure-geometry tests of precision v0.7 (the sweep pinch for low objects promoted into
hoigenbench/grasp/families/precision.py): the low / compact split, the low-object pinch sites, and that compact
objects keep v0.5's entry point. No simulator."""
import numpy as np

from hoigenbench.grasp.families import precision as PR

Q_LIE = [0.7071068, 0.0, 0.7071068, 0.0]


def cap():
    return {"name": "cap", "kind": "free", "mass": 0.003,
            "parts": [{"name": "body", "primitive": "cylinder", "size": [0.0152, 0.008], "pos": [0, 0, 0.008]}]}


def pen():
    return {"name": "pen", "kind": "free", "mass": 0.0056,
            "parts": [{"name": "barrel", "primitive": "cylinder", "size": [0.0042, 0.0735], "pos": [0, 0, 0.0042],
                       "quat": Q_LIE}]}


def key():
    return {"name": "key", "kind": "free", "mass": 0.006,
            "parts": [{"name": "blade", "primitive": "box", "size": [0.03, 0.0115, 0.001], "pos": [0, 0, 0.001]}]}


def test_version_and_entry_points():
    assert PR.VERSION == "0.7"
    assert callable(PR.grasp_steps) and callable(PR.grasp_steps_v05)
    assert PR.TUNE["low_mode"] is True and PR.LOW_TOP_MAX == 0.015
    assert PR.TUNE["tilt_deg"] == 25.0                     # v0.5's keys unchanged


def test_low_split_by_height():
    assert not PR.is_low(cap())          # 16 mm: v0.5's pad tripod
    assert PR.is_low(pen())              # 8.4 mm lying rod: the sweep pinch
    assert PR.is_low(key())


def test_low_sites_cross_a_lying_pen_near_its_centre():
    sites = PR.low_sites(pen(), np.zeros(3), np.eye(3), 0.0, toward_xy=(0.0, -0.4))
    assert sites
    s = sites[0]
    assert abs(2 * s.half_width - 0.0084) < 1.5e-3       # across the barrel
    d = np.asarray(s.thumb_dir_w, float)
    assert abs(d[0]) < 0.2                               # the pinch line is across the barrel (barrel along x)
    assert np.linalg.norm(np.asarray(s.base_w, float)[:2]) < 0.035
