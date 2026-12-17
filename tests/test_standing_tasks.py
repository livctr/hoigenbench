"""Standing adapter (hoigenbench/skills/standing.py) and the standing bench spec (validation/standing_tasks.py):
pure-Python checks, no simulation."""
import copy
import math

import numpy as np
import pytest

from hoigenbench.skills import standing as S
from hoigenbench.skills.kin import Pose


def _rotz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_tilt_zero_is_identity():
    P = Pose(np.array([0.1, 0.0, 1.0]), _rotz(30))
    Q = S.tilt_pose(P, np.array([0.1, 0.1, 0.95]), 0.0)
    assert np.allclose(Q.p, P.p) and np.allclose(Q.R, P.R)
    Q2 = S.tilt_pose_palm(P, np.array([0.1, 0.1, 0.95]), 0.03, 0.0, "R")
    assert np.allclose(Q2.p, P.p) and np.allclose(Q2.R, P.R)


def test_tilt_centre_raises_wrist_and_keeps_distance():
    c0 = np.array([0.13, 0.15, 0.95])
    P = Pose(c0 + np.array([0.0, -0.10, 0.0]), np.eye(3))
    Q = S.tilt_pose(P, c0, 25.0)
    assert Q.p[2] > P.p[2]                                   # the wrist rises as the fingers go down
    assert abs(np.linalg.norm(Q.p - c0) - np.linalg.norm(P.p - c0)) < 1e-9
    assert np.allclose(Q.R @ Q.R.T, np.eye(3), atol=1e-9)


@pytest.mark.parametrize("side", ["R", "L"])
def test_tilt_palm_lowers_fingers_and_keeps_pivot(side):
    c0 = np.array([0.0, 0.2, 0.95])
    # a hand whose fingers point along +x world (right hand: fingers are local -x -> R[:, 0] = -x world)
    R = np.column_stack([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]]) if side == "R" else \
        np.column_stack([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    P = Pose(np.array([-0.06, 0.16, 0.95]), R)
    f0 = R @ (np.array([-1.0, 0, 0]) if side == "R" else np.array([1.0, 0, 0]))
    Q = S.tilt_pose_palm(P, c0, 0.03, 30.0, side)
    f1 = Q.R @ (np.array([-1.0, 0, 0]) if side == "R" else np.array([1.0, 0, 0]))
    assert f1[2] < f0[2] - 0.3                               # fingers down by ~sin 30
    n = (P.p + 0.06 * f0) - c0
    n[2] = 0.0
    n /= np.linalg.norm(n)
    pivot = c0 + 0.03 * n
    assert abs(np.linalg.norm(Q.p - pivot) - np.linalg.norm(P.p - pivot)) < 1e-9


def test_adapt_skill_classes_and_claims():
    from hoigenbench.skills.reach import Home, Reach
    r = Reach("R", goal=lambda c: None, trunk=True)
    S.adapt_skill(r, {"lean": "auto"})
    assert type(r).__name__ == "StandingReach" and "legs" in r.claims and "trunk" in r.claims
    assert r.TRUNK_BOX_DEG == S.TRUNK_BOX_DEG and Reach.TRUNK_BOX_DEG is None   # the seated class is untouched
    S.adapt_skill(r)                                          # idempotent without options
    assert r.claims.count("legs") == 1
    r2 = Reach("R", goal=lambda c: None)
    S.adapt_skill(r2)
    assert "legs" not in r2.claims                            # the lean coupling is off by default
    S.adapt_skill(r, {"trunk": False, "lean": 0})
    assert "trunk" not in r.claims and "legs" not in r.claims and r.trunk is False
    h = Home("R", trunk=True)
    S.adapt_skill(h)
    assert type(h).__name__ == "StandingHome" and "legs" in h.claims
    assert S.standing_class(type(h)) is type(h)


def test_adapt_plan_leaves_other_skills():
    from hoigenbench.skills.executor import Plan, Step
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.context import Skill

    class Other(Skill):
        claims = ("R_hand",)
    p = Plan(Step("a", Reach("R", goal=lambda c: None), lane="R"), Step("b", Other(), lane="R_hand"))
    S.adapt_plan(p, None)
    assert type(p.steps[0].skill).__name__ == "StandingReach" and type(p.steps[1].skill) is Other


def test_wilson():
    from hoigenbench.validation.standing_tasks import wilson
    lo, hi = wilson(0, 20)
    assert lo == 0.0 and 0.15 < hi < 0.17
    lo, hi = wilson(10, 20)
    assert 0.29 < lo < 0.31 and 0.69 < hi < 0.71


def test_standing_bench_spec():
    from hoigenbench.validation import standing_tasks as T
    spec = {"scene": {"furniture": [{"name": "table"}, {"name": "chair"}],
                      "objects": [{"name": "o", "on_table": [0.15, 0.24]}]}, "body": {"preset": "v3"},
            "initial_pose": "seated_hands_under_table", "title": "x"}
    pl = {"xy": [0.15, 0.24], "dx": 0.02, "dy": 0.02}
    T.standing_bench_spec(spec, "R", pl, 0.90)
    assert spec["body"]["stance"] == "standing" and spec["initial_pose"] == "standing"
    assert len(spec["scene"]["furniture"]) == 1 and spec["scene"]["furniture"][0]["params"]["height"] == 0.90
    assert np.allclose(spec["scene"]["objects"][0]["on_table"], [T.SPOT["R"][0] + 0.02, T.SPOT["R"][1] + 0.02])
    assert pl["xy"] == spec["scene"]["objects"][0]["on_table"] and pl["seated_xy"] == [0.15, 0.24]
    assert spec["initial_pose_args"]["feet_xy"] == list(T.FEET_XY)
