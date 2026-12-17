"""Additions to the handle family (hoigenbench/grasp/families/handle.py): the free vessel's C-handle spec
(pure, from the catalog), applicable() for handled vessels, the per-fixture defaults that keep the drawer and the lever
on the validated bar-wrap paths, the joint servo's profile bookkeeping, and the palm-side posture rule on the cabinet door
(kinematic only: the private model, no physics run; ~25 s with the scene build and the optimisation)."""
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


@pytest.fixture(scope="module")
def catalog():
    return {o["name"]: o for o in api.load_catalog()["objects"]}


def test_free_handle_spec_mug(catalog):
    fh = H.free_handle_spec(catalog["mug_ceramic_11oz"])
    assert fh is not None and fh["part"] == "handle_grip"
    # catalog: grip capsule r 6 mm, half-length 26 mm at x 68 mm; wall radius 40 mm -> 22 mm for the fingers
    assert fh["rb"] == pytest.approx(0.006) and fh["L"] == pytest.approx(0.052)
    assert fh["clearance"] == pytest.approx(0.022, abs=1e-6) and fh["axis_to_face"] == pytest.approx(0.028, abs=1e-6)
    assert np.allclose(fh["out"], [1.0, 0.0, 0.0]) and np.allclose(fh["axis"], [0.0, 0.0, 1.0])
    assert fh["p0"][2] < fh["p0"][2] + fh["L"] and len(fh["posts"]) == 2
    assert fh["mass"] == pytest.approx(0.33)


def test_applicable_handled_vessels(catalog, monkeypatch):
    # the free C-handle grasp does not work yet: applicable() stays 0 (the selector keeps the power wrap)
    for n in ("mug_ceramic_11oz", "electric_kettle_1p7l", "milk_jug_halfgal", "watering_can_2l"):
        assert H.applicable(catalog[n], "lift-hold-place") == 0.0
    # once enabled: the mug and the kettle's 21 mm C handle qualify, handles with no room behind the grip (the catalog's
    # jug / watering-can parts overlap the body) do not
    monkeypatch.setattr(H, "FREE_HANDLE_APPLICABLE", True)
    assert H.applicable(catalog["mug_ceramic_11oz"], "lift-hold-place") == pytest.approx(0.8)
    assert H.applicable(catalog["electric_kettle_1p7l"], "lift-hold-place") == pytest.approx(0.7)
    assert H.applicable(catalog["milk_jug_halfgal"], "lift-hold-place") == 0.0
    assert H.applicable(catalog["watering_can_2l"], "lift-hold-place") == 0.0
    # fixtures unchanged
    assert H.applicable(catalog["drawer_pull_bar"], "actuate") == pytest.approx(1.0)


def test_k3_defaults_scope():
    T = H.TUNE
    # the servo, the carried hold effort and the release touch guard are on for the cabinet door (and the touch guard
    # for free vessels); the drawer and the lever keep v2's open-loop path and release
    for k in ("actuate_servo", "hold_eff_carry", "bw_touch_guard"):
        assert T[k] == "auto"
    assert T["actuate_servo_fixtures"] == ("cabinet_door",) and T["hold_eff_carry_fixtures"] == ("cabinet_door",)
    assert T["hold_thumb_pull_fixtures"] == () and T["servo_brake_m"] == 0.0      # tried, off (k3_d8, k3_d7)
    for fx in ("drawer", "lever"):
        assert fx not in T["actuate_servo_fixtures"] and fx not in T["bw_touch_guard_fixtures"]
    assert T["bw_side_rule"] == "posture" and T["servo_unload"] == 0.0
    assert 0 < T["servo_lead_m"] < T["servo_lead_max_m"]


def test_servo_on_by_fixture():
    a = H.Actuate("R", "fx", 0.5, H.TUNE)
    for fx, on in (("cabinet_door", True), ("drawer", False), ("lever", False), ("knob", False)):
        a.c = {"fixture": fx}
        assert a._servo_on() is on
    a.T = dict(H.TUNE, actuate_servo=True)
    a.c = {"fixture": "drawer"}
    assert a._servo_on() is True


def test_part_segment_capsule_axis():
    a, b, r = H._part_segment({"primitive": "capsule", "size": [0.006, 0.026], "pos": [0.068, 0.0, 0.052],
                               "quat": [0.0, 1.0, 0.0, 0.0]})
    assert r == pytest.approx(0.006)
    assert sorted([a[2], b[2]]) == pytest.approx([0.026, 0.078])
    assert a[0] == pytest.approx(0.068) and b[0] == pytest.approx(0.068)


@pytest.fixture(scope="module")
def door_ctx(tmp_path_factory):
    sys.path.insert(0, str(Path(__file__).parent))
    from fixtures.handle_rig import make_env
    from hoigenbench.skills.executor import Plan, PlanExecutor
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        task, env, item, pert = make_env("cabinet_door", "R", 0, {}, tmp_path_factory.mktemp("door_k3"))
        obs = env.reset()
    ex = PlanExecutor(env.info, Plan())
    ctx = ex.ctx
    ctx.obs, ctx.t = obs, 0.0
    ctx.scene.update(obs)
    ctx.kin.sync(obs["mj_qpos"])
    ctx.cmd.targets[:] = obs["targets"]
    return ctx


def test_door_palm_side_posture_rule(door_ctx):
    """Both palm sides clear the cabinet door's bar; v2 took the larger clearance (s = -1: forearm pronation and
    shoulder rotation at the IK limit margin along the arc), the posture rule takes the comfortable side (s = +1)."""
    ctx = door_ctx
    p = H.plan_barwrap(ctx, "R", "fx", H._tune({}))
    assert p["s"] == 1
    post = {d["s"]: d["posture"] for d in p["sides"]}
    assert post[1] < post[-1]
    p2 = H.plan_barwrap(ctx, "R", "fx", H._tune({"bw_side_rule": "clearance"}))
    assert p2["s"] == -1
