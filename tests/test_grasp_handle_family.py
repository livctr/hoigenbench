"""Handle family (hoigenbench/grasp/families/handle.py): the family contract, applicable() on the catalog, and the hook
plan on the drink_water drawer rig (kinematic only: the private model, no physics run; ~10 s for the scene build)."""
from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from hoigenbench.grasp import api
from hoigenbench.grasp.families import handle as H

REPO = Path(__file__).resolve().parents[1]


def test_family_contract_fields():
    assert H.FAMILY == "handle"
    assert 15 in H.GRASP_TYPES
    assert callable(H.applicable) and callable(H.grasp_steps)
    assert api.check_family(H) == []


def test_applicable_on_catalog():
    cat = {o["name"]: o for o in api.catalog_objects()}
    if "drawer_pull_bar" not in cat:
        pytest.skip("catalog without drawer_pull_bar")
    assert H.applicable(cat["drawer_pull_bar"], "actuate") == 1.0
    # not implemented yet: knobs, free handled vessels (0 until they are)
    for n in ("stove_knob", "mug_ceramic_11oz"):
        if n in cat:
            assert H.applicable(cat[n], "actuate") == 0.0
    # other families' objects are not the handle family's
    for n in ("water_bottle_500ml", "tv_remote", "pill_tablet"):
        if n in cat:
            assert H.applicable(cat[n], "lift-hold-place") == 0.0


def test_actuate_targets():
    c = {"fixture": "drawer", "joint": {"range": [0.0, 0.3]}}
    assert H.q_open_for(c) == pytest.approx(0.10)
    c = {"fixture": "lever", "joint": {"range": [0.0, math.radians(40)]}}
    assert H.q_open_for(c) == pytest.approx(math.radians(40))
    c = {"fixture": "cabinet_door", "joint": {"range": [0.0, 2.0]}}
    assert H.q_open_for(c) == pytest.approx(math.radians(30))


@pytest.fixture(scope="module")
def drawer_ctx(tmp_path_factory):
    sys.path.insert(0, str(Path(__file__).parent))
    from fixtures.handle_rig import make_env
    from hoigenbench.skills.executor import Plan, PlanExecutor
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        task, env, item, pert = make_env("drawer", "R", 0, {}, tmp_path_factory.mktemp("drawer"))
        obs = env.reset()
    ex = PlanExecutor(env.info, Plan())
    ctx = ex.ctx
    ctx.obs, ctx.t = obs, 0.0
    ctx.scene.update(obs)
    ctx.kin.sync(obs["mj_qpos"])
    ctx.cmd.targets[:] = obs["targets"]
    return ctx


def test_hook_plan_on_drawer(drawer_ctx):
    ctx = drawer_ctx
    gs = H.grasp_steps({"name": "fx", "kind": "fixture_part"}, "fx", "R", ctx, {"grasp": "hook"})   # v2 default: the wrap
    assert gs.check("R") == []
    assert gs.grasp_type == 15 and gs.grasped("R") == "R_hook"
    assert callable(gs.meta["actuate"])
    # sized from the hand and the bar: the finger column fits behind the bar (axis to the drawer front 28 mm)
    assert gs.meta["need_clear_mm"] < gs.meta["clearance_mm"] + 5.0
    # overhand (palm above the bar) for a horizontal pull below the shoulder
    assert gs.meta["s"] == -1
    shape = gs.shape
    q0, q1 = shape.at(0.0), shape.at(1.0)
    # the closure flexes every long finger's curl
    for f in ("index", "middle", "ring", "little"):
        assert q1[f"R_{f}_curl"] > q0[f"R_{f}_curl"]
    # release + actuate step factories produce steps in the arm lane
    rel = gs.release("R_x")
    assert rel and rel[0].lane == "R" and rel[0].after == "R_x"
    act = gs.actuate("bench_open", 0.1, after="R_hook")        # API 3b: (step_name, q_target, *, after, T=None)
    assert act and act[0].lane == "R" and act[0].name == "bench_open" and act[0].skill.obj == "fx"
