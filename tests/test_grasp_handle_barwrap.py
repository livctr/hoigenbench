"""The bar wrap (hoigenbench/grasp/families/handle.py, grasp="wrap"): the vectorised segment distance and the
plane-bounded clearance used by the swept-clearance planner (pure), and the plan on the drink_water drawer rig
(kinematic only: the private model, no physics run; ~20 s with the scene build and the optimisation)."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from hoigenbench.grasp.families import handle as H

REPO = Path(__file__).resolve().parents[1]


def _brute(a0, a1, b0, b1, n=401):
    s = np.linspace(0, 1, n)
    P = a0[None] + s[:, None] * (a1 - a0)[None]
    Q = b0[None] + s[:, None] * (b1 - b0)[None]
    return float(np.min(np.linalg.norm(P[:, None] - Q[None], axis=2)))


def test_seg_seg_many_matches_brute_force():
    rng = np.random.default_rng(3)
    A, B = rng.normal(size=(40, 3)), rng.normal(size=(40, 3))
    B[:5] = A[:5]                                      # degenerate segments (spheres)
    P, Q = rng.normal(size=3), rng.normal(size=3)
    d = H._seg_seg_many(A, B, P, Q)
    ref = np.array([_brute(a, b, P, Q) for a, b in zip(A, B)])
    assert np.allclose(d, ref, atol=5e-3)
    # parallel segments
    d = H._seg_seg_many(np.array([[0, 1.0, 0]]), np.array([[1.0, 1, 0]]), np.zeros(3), np.array([2.0, 0, 0]))
    assert d[0] == pytest.approx(1.0)


def test_clearances_face_rectangle_and_table():
    ob = {"bar": (np.zeros(3), np.array([0.1, 0, 0]), 0.005), "posts": [],
          "planes": [(np.array([0, 0.03, 0.0]), np.array([0, -1.0, 0]),
                      (np.array([0, 0.03, 0.0]), np.array([1.0, 0, 0]), 0.05, np.array([0, 0, 1.0]), 0.05)),
                     (np.array([0, 0, -0.1]), np.array([0, 0, 1.0]), None)]}
    A = np.array([[0.0, 0.04, 0.0], [0.2, 0.04, 0.0], [0.0, 0.0, -0.105]])   # into the face; beyond its edge; below the table
    r = np.array([0.002, 0.002, 0.002])
    dbar, dpost, dplane = H._clearances(A, A.copy(), r, ob)
    assert dplane[0] == pytest.approx(-0.012)        # 10 mm behind the face + radius
    assert dplane[1] == pytest.approx(0.1 + 0.04 - 0.002, abs=0.2)   # outside the face rectangle: only the table counts
    assert dplane[1] > 0
    assert dplane[2] == pytest.approx(-0.007)
    assert dbar[0] == pytest.approx(0.04 - 0.005 - 0.002)


def test_defaults_wrap_v2():
    assert H.TUNE["grasp"] == "auto" and H.VERSION in ("2", "2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "2.7", "2.8")      # 2.1 = v2 + R2s_g reaches; then 2.2, 2.3, 2.4
    assert all(H.TUNE["grasp_by_fixture"][k] == "wrap" for k in ("drawer", "cabinet_door", "lever"))
    assert H.TUNE["bw_actuate_unload"] is False and H.TUNE["bw_release_unload"] is False and H.TUNE["knob"] == "off"
    assert 2 in H.GRASP_TYPES and 15 in H.GRASP_TYPES


@pytest.fixture(scope="module")
def drawer_ctx(tmp_path_factory):
    sys.path.insert(0, str(Path(__file__).parent))
    from fixtures.handle_rig import make_env
    from hoigenbench.skills.executor import Plan, PlanExecutor
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        task, env, item, pert = make_env("drawer", "R", 0, {}, tmp_path_factory.mktemp("drawer_bw"))
        obs = env.reset()
    ex = PlanExecutor(env.info, Plan())
    ctx = ex.ctx
    ctx.obs, ctx.t = obs, 0.0
    ctx.scene.update(obs)
    ctx.kin.sync(obs["mj_qpos"])
    ctx.cmd.targets[:] = obs["targets"]
    return ctx


def test_barwrap_plan_on_drawer(drawer_ctx):
    ctx = drawer_ctx
    gs = H.grasp_steps({"name": "fx", "kind": "fixture_part"}, "fx", "R", ctx, {})        # v2 default = the wrap
    assert gs.check("R") == []
    assert gs.grasp_type == 2 and gs.grasped("R") == "R_hook" and callable(gs.actuate)
    # the planned descent clears the bar, posts, face and table (the hook approach: -6 mm), overhand on this bar
    assert gs.meta["clear_mm"] > 0.5
    assert gs.meta["s"] == -1
    # the thumb's wrap posture puts its pulp on the bar (sampling fit), inside the comfort envelope
    tw = gs.meta["fits_mm"]["thumb_wrap"]
    assert not tw["fallback"] and abs(tw["gap_err_mm"]) < 1.0 and gs.meta["thumb_ok"]
    shape = gs.shape
    # the approach direction is the planned descent (unit, in the hand frame); the closure flexes every long finger
    assert np.linalg.norm(shape.approach_dir_local) == pytest.approx(1.0)
    q0, q1 = shape.at(0.0), shape.at(1.0)
    for f in ("index", "middle"):
        assert q1[f"R_{f}_curl"] > q0[f"R_{f}_curl"]
