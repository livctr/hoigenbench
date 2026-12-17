"""Additions to the handle family (hoigenbench/grasp/families/handle.py): the knob's lateral (key) pinch
on its fin (plan_knob_lateral: kinematic only, the private model, no physics run; ~30-40 s with the scene build and the
grid of solves) and the free vessel's reach keep-out wiring (pure)."""
from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from hoigenbench.grasp.families import handle as H

REPO = Path(__file__).resolve().parents[1]


def test_k4_defaults():
    T = H.TUNE
    assert T["knob"] in ("off", "lateral", "tripod")
    for k in ("kl_sigs", "kl_alphas", "kl_betas", "kl_b0", "kl_side_gap", "kl_thumb_open_m", "kl_squeeze_m", "kl_tol_deg"):
        assert k in T
    assert T["kl_lost_any"] is True and T["bw_free_target_keepout"] is False and T["kl_servo"] is None
    # the drawer / lever / door paths do not read any kl_* key (their defaults are unchanged)
    assert T["grasp_by_fixture"] == {"drawer": "wrap", "cabinet_door": "wrap", "lever": "wrap", "sliding_door": "wrap"}


def test_sdf_helpers():
    P = np.array([[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.0, 0.02]])
    d = H._sdf_box(P, np.array([0.01, 0.01, 0.01]))
    assert d[0] == pytest.approx(-0.01) and d[1] == pytest.approx(0.02) and d[2] == pytest.approx(0.01)
    c = H._sdf_cyl(P, 0.02, 0.0, 0.01)
    assert c[0] == pytest.approx(0.0, abs=1e-12) and c[1] == pytest.approx(0.01) and c[2] == pytest.approx(0.01)


@pytest.fixture(scope="module")
def knob_ctx(tmp_path_factory):
    sys.path.insert(0, str(Path(__file__).parent))
    from fixtures.handle_rig import make_env
    from hoigenbench.skills.executor import Plan, PlanExecutor
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        task, env, item, pert = make_env("knob", "R", 0, {}, tmp_path_factory.mktemp("knob_k4"))
        obs = env.reset()
    ex = PlanExecutor(env.info, Plan())
    ctx = ex.ctx
    ctx.obs, ctx.t = obs, 0.0
    ctx.scene.update(obs)
    ctx.kin.sync(obs["mj_qpos"])
    ctx.cmd.targets[:] = obs["targets"]
    return ctx


def test_knob_lateral_plan(knob_ctx):
    """The key pinch fits the fin (the index's radial side on one face, the thumb pad on the other) and the chosen
    grip is reachable all along the 90 deg turn on the rig's vertical panel."""
    ctx = knob_ctx
    T = H._tune({"knob": "lateral"})
    p = H.plan_knob_lateral(ctx, "R", "fx", T)
    assert p["fit_mm"] < 4.0
    assert p["q_arc"] == pytest.approx(math.radians(90.0))
    best = [r for r in p["rows"] if r["sig"] == p["sig"] and r["alpha"] == p["alpha"] and r["beta"] == p["beta"]][0]
    assert best["ok"]
    x = p["index_contact_K_mm"]
    assert abs(abs(x[0]) - 4.0) < 4.0 and 25.0 < x[2] < 37.0      # on the fin's face (8 mm wide, 25-37 mm off the panel)
    sh = p["shape"]
    S = "R"
    # the preshape opens the thumb only; the squeeze closes it further (the index is the anvil)
    for k in (f"{S}_index_curl", f"{S}_index_mcp_flex"):
        assert sh.q_pre[k] == pytest.approx(sh.q_closed[k])
    ok, viol = sh.thumb_ok(sh.q_closed)
    assert ok, viol
