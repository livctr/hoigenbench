"""Skill-library additions: recipes and opt-in options; no simulation.

The options are opt-in: a skill built without them has exactly the attributes it had before (defaults None), and the
recipes only fill constructor arguments.
"""
from __future__ import annotations

import math
import types

import numpy as np
import pytest

from hoigenbench.skills import transport as T
from hoigenbench.skills.pour import POUR_RECIPES, Pour
from hoigenbench.skills.twist import TRIPOD_PINCH_KW, TWIST_RECIPES, TwistStrokes


class _Shape:
    radius = 0.04
    options = {"h": 0.011}
    channels = ["R_thumb", "R_index", "R_middle"]

    def wrist_for(self, obj, region=(0.0, None), standoff=0.0):
        return ("pose", region, standoff)


def test_carry_defaults_off():
    c = T.Carry("L", "bottle", goal=lambda ctx: None)
    assert c.clearance_m is None and c.soften_keep_out is None
    p = T.Present("L", "bottle", goal=lambda ctx: None)
    assert p.clearance_m is None and p.soften_keep_out is None and p.hold_T is None


def test_carry_clearance_raises_tilted_goal():
    prof = np.array([[0.0, 0.033], [0.15, 0.033], [0.20, 0.014], [0.23, 0.014]])
    obj = types.SimpleNamespace(profile=prof, radius=0.033, height=0.23)
    ctx = types.SimpleNamespace(scene=types.SimpleNamespace(obj=lambda n: obj, table_z=0.75))
    c = T.Carry("L", "bottle", goal=lambda ctx: None, clearance_m=0.02)
    th = math.radians(40.0)
    R = np.array([[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]])
    q = c._clear(ctx, np.array([0.0, 0.3, 0.75 + 0.03]), R)
    low = q[2] - 0.033 * math.sin(th)                      # the base rim's lowest point
    assert low == pytest.approx(0.75 + 0.02, abs=1e-9)
    # an upright goal already clear is never lowered
    q2 = c._clear(ctx, np.array([0.0, 0.3, 0.80]), np.eye(3))
    assert q2[2] == pytest.approx(0.80)


def test_pour_recipe():
    p = Pour.recipe("L", "bottle", "cup")
    assert p.v3 and p.trunk is False and p.pour_az == 0.0 and p.fill == 0.75
    assert list(p.mouth_offset) == [0.02, 0.025] and p.rate == 22
    assert Pour.recipe("R", "bottle", "cup").pour_az == 180.0
    assert Pour.recipe("L", "bottle", "cup", rate_deg_s=15, fill=0.5).rate == 15
    POUR_RECIPES["bottle_to_cup"]["ik_kw"]["center_joints"].append("x")      # the recipe is deep-copied per call
    try:
        assert "x" in Pour.recipe("L", "b", "c").ik_kw["center_joints"]
    finally:
        POUR_RECIPES["bottle_to_cup"]["ik_kw"]["center_joints"].remove("x")
    with pytest.raises(ValueError):
        Pour.recipe("L", "b", "c", name="nope")
    d = Pour("L", "bottle", "cup")                           # defaults untouched
    assert d.v3 is False and d.trunk is True and tuple(d.mouth_offset) == (0.01, 0.04)


def test_stabilise_recipe_and_reach():
    s = T.Stabilise.recipe("R", "cup", _Shape(), release_flag="poured")
    assert s.mode == "steady" and s.passenger == {"mcp_flex": -0.5} and s.release_flag == "poured"
    assert T.Stabilise("R", "cup", _Shape()).mode == "wrap"
    r = T.steady_reach("R", "cup", _Shape(), h=0.06)
    assert r.feasible == "project" and r.trunk is True
    obj = types.SimpleNamespace()
    ctx = types.SimpleNamespace(scene=types.SimpleNamespace(obj=lambda n: obj))
    cands = r.goal(ctx)
    assert [a for a, _ in cands] == list(T.STEADY_AZ["R"])
    r2 = T.steady_reach("R", "cup", _Shape(), az=-30.0, tracking=False, trunk=False)
    assert [a for a, _ in r2.goal(ctx)] == [-30.0] and r2.trunk is False


def test_twist_recipes():
    t = TwistStrokes.recipe("R", "cap", None, _Shape(), mate="bottle")
    assert t.direction == 1 and t.n_strokes == 4 and t.center_tripod and t.comply
    t2 = TwistStrokes.recipe("R", "cap", None, _Shape(), name="rescrew_cap", n_strokes=12)
    assert t2.direction == -1 and t2.n_strokes == 12 and t2.roll_gain_deg == 0.0 and t2.pinch_min_tips == 2
    d = TwistStrokes("R", "cap", None, _Shape())
    assert d.n_strokes == 3 and d.center_tripod is False and d.min_turn_deg == 45.0
    assert TRIPOD_PINCH_KW["center"] is True and set(TWIST_RECIPES) == {"unscrew_cap", "rescrew_cap"}
