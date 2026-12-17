"""The power family (hoigenbench/grasp/families/power.py) and its opt-in skill arguments: fast checks only (no
simulation). The bench trials live in results/grasp/power/."""
from __future__ import annotations

import inspect

import pytest


def test_family_contract():
    from hoigenbench.grasp import api
    from hoigenbench.grasp.families import power as P
    assert api.check_family(P) == []
    assert P.FAMILY == "power"
    assert set(P.GRASP_TYPES) <= {1, 2, 3, 10, 11, 17, 26} and 11 not in P.GRASP_TYPES


def test_wrap_azimuths_scale_with_radius():
    from hoigenbench.grasp.families import power as P
    a = P.wrap_azimuths(0.034)
    # calibrated on the validated drink_water bottle plan (r 34 mm): 35 / 80 / 120 deg, thumb -145 deg
    assert a["finger_az"] == pytest.approx((35.0, 80.0, 120.0), abs=0.05)
    assert a["thumb_az"] == pytest.approx(-145.0, abs=0.05)
    thin, wide = P.wrap_azimuths(0.015), P.wrap_azimuths(0.045)
    assert thin["finger_az"][2] > a["finger_az"][2] > wide["finger_az"][2]       # thinner: wrapped further round
    assert -200.0 <= thin["thumb_az"] <= -90.0 and -200.0 <= wide["thumb_az"] <= -90.0


def test_round_part_and_applicable():
    from hoigenbench.grasp.families import power as P
    can = {"name": "can", "mass": 0.38, "support": {"pose": "upright"},
           "parts": [{"name": "body", "primitive": "cylinder", "size": [0.033, 0.061], "pos": [0, 0, 0.061]}]}
    rp = P.round_part(can)
    assert rp["kind"] == "cyl" and rp["radius"] == pytest.approx(0.033) and rp["z1"] == pytest.approx(0.122)
    assert P.applicable(can) == 0.7                                       # no grasp list in the entry
    can = dict(can, grasps=[{"feix": 3}])
    assert P.applicable(can) == 1.0
    ball = {"name": "apple", "support": {"pose": "upright"},
            "parts": [{"name": "body", "primitive": "sphere", "size": [0.038], "pos": [0, 0, 0.038]}]}
    assert P.round_part(ball)["kind"] == "sphere" and P.applicable(ball) == 0.0      # no sphere shape yet
    cap = {"name": "cap", "support": {"pose": "upright"},
           "parts": [{"name": "body", "primitive": "cylinder", "size": [0.015, 0.008], "pos": [0, 0, 0.008]}]}
    assert P.applicable(cap) == 0.0                                                    # too short for a wrap
    jug = dict(can, mass=1.99)
    assert P.applicable(jug) == 0.0                                                    # handle family
    neck = dict(can, parts=[dict(can["parts"][0], pos=[0, 0, 0.2])])
    assert P.applicable(neck) == 0.0                                                   # not standing on its base
    mug = dict(can, grasps=[{"feix": 15}, {"feix": 3}])
    assert P.applicable(mug) == 0.6                                                    # no handle part: body wrap
    handled = dict(mug, parts=can["parts"] + [{"name": "handle_grip", "role": "handle", "primitive": "capsule",
                                               "size": [0.006, 0.03], "pos": [0.05, 0, 0.05]}])
    assert P.applicable(handled) == 0.0                                                # v2.1: side handle declined
    lying = dict(can, support={"pose": "on_side"})
    assert P.applicable(lying) == 0.0
    huge = dict(can, parts=[dict(can["parts"][0], size=[0.08, 0.06])])
    assert P.applicable(huge) == 0.0


def test_catalog_power_entries_classified():
    from hoigenbench.grasp import api
    from hoigenbench.grasp.families import power as P
    try:
        objs = api.catalog_objects()
    except FileNotFoundError:
        pytest.skip("no catalog yet")
    for name in ("soda_can_12oz", "food_can_soup", "water_bottle_500ml"):
        o = next((x for x in objs if x["name"] == name), None)
        if o is not None:
            assert P.applicable(o) > 0.5, name


def test_opt_in_defaults_unchanged():
    """New skill arguments are opt-in: their defaults keep the old behaviour (drink_water's official plan uses these)."""
    from hoigenbench.skills.grasp import WrapGrasp
    from hoigenbench.validation.grasp_wrap import plan_wrap
    sig = inspect.signature(WrapGrasp.__init__)
    assert sig.parameters["seek_dir"].default is None
    assert sig.parameters["push_stop_mm"].default is None
    assert sig.parameters["thumb_guard"].default is False
    sp = inspect.signature(plan_wrap)
    for k in ("finger_az", "thumb_window", "cmc_margin_deg"):
        assert sp.parameters[k].default is None


def test_more_opt_in_defaults_unchanged():
    """Later opt-in arguments of the power family's skill files: defaults keep the previous behaviour."""
    from hoigenbench.skills.grasp import Hold
    from hoigenbench.skills.transport import Stabilise
    sh = inspect.signature(Hold.__init__)
    assert sh.parameters["move_alpha"].default is None
    assert sh.parameters["digit_floor_N"].default is None
    assert sh.parameters["brace_alpha"].default is None
    ss = inspect.signature(Stabilise.__init__)
    assert ss.parameters["seek_keepouts"].default is None


def test_envelope_profile_and_tip_force():
    from hoigenbench.grasp.families import power as P
    jar = {"name": "jar", "parts": [
        {"name": "body", "primitive": "cylinder", "size": [0.031, 0.044], "pos": [0, 0, 0.044]},
        {"name": "lid", "primitive": "cylinder", "size": [0.035, 0.007], "pos": [0, 0, 0.095]}]}
    env = P.envelope_profile(jar)
    assert env[0, 1] == pytest.approx(0.031) and env[-1, 1] == pytest.approx(0.035)
    assert env[-1, 0] == pytest.approx(0.102, abs=1e-3)
    assert (env[:, 1] > 0).all()                                  # no zero-radius seam between stacked parts
    # tipping force m g r / h: a 50 g bottle of base radius 24 mm pushed at 5 cm tips at ~0.24 N
    assert P.tip_force(0.05, 0.024, 0.05) == pytest.approx(0.235, abs=0.01)


def test_guarded_reach_is_a_reach():
    from hoigenbench.grasp.families import power as P
    from hoigenbench.skills.reach import Reach
    G = P.guarded_reach_class()
    assert issubclass(G, Reach)
    r = G("L", goal=lambda c: None, guard_m=0.01, guard_approach_m=None)
    assert r.guard_m == 0.01 and r.guard_approach_m is None


def test_wide_shape_copy_keeps_the_original():
    """wide_shape returns a modified COPY (the reach / grasp of drink_water's C2 option use it, the hold keeps the
    original): approach posture opened, closed postures and the original shape untouched."""
    import numpy as np
    from hoigenbench.grasp.families import power as P
    from hoigenbench.skills.hand import HandShape
    q_pre = {"L_thumb_cmc_flex": 0.5, "L_thumb_mcp_flex": 0.0, "L_index_mcp_flex": 0.6, "L_index_curl": 0.6}
    q_open = {k: (0.3 * v if not k.startswith("L_thumb") else v) for k, v in q_pre.items()}
    q_cl = {k: v + 0.4 for k, v in q_pre.items()}
    lo = {k: -1.0 for k in q_pre}
    hi = {k: 2.0 for k in q_pre}
    hs = HandShape("wrap", "L", 0.034, {"fingers_by": 0.4, "thumb_from": 0.5, "approach_deg": 40.0}, q_open=q_open,
                   q_pre=q_pre, q_closed=q_cl, q_squeezed=q_cl, lo=lo, hi=hi)
    w = P.wide_shape(hs, approach_deg=15.0)
    assert w is not hs and hs.q_pre == q_pre and w.q_closed == hs.q_closed
    assert w.q_pre["L_thumb_cmc_flex"] < q_pre["L_thumb_cmc_flex"]          # thumb opened
    assert w.q_pre["L_index_curl"] < q_pre["L_index_curl"]                  # fingers at the open posture
    assert np.allclose(np.linalg.norm(w.approach_dir_local), 1.0)
    assert not np.allclose(w.approach_dir_local, hs.approach_dir_local)


# ---- power v2.0 (guarded pipeline) and skills.grasp.GuardedWrap ----------------------------------------------------
def test_guarded_wrap_is_additive():
    """GuardedWrap is a new WrapGrasp subclass; WrapGrasp's own defaults are untouched (drink_water uses it)."""
    from hoigenbench.skills.grasp import GuardedWrap, WrapGrasp
    assert issubclass(GuardedWrap, WrapGrasp)
    sw = inspect.signature(WrapGrasp.__init__)
    assert sw.parameters["palm_min_N"].default == 1.0 and sw.parameters["close_T"].default == 1.2
    assert sw.parameters["seek_mm_s"].default == 20.0 and sw.parameters["press_max"].default == 0.012
    sg = inspect.signature(GuardedWrap.__init__)
    assert sg.parameters["press_mm"].default == 0.0          # no palm press by default (it pushed sliding objects)
    assert sg.parameters["max_react"].default == 2 and sg.parameters["v_ins"].default == 0.08
    g = GuardedWrap("R", "can", None, lambda c: None)
    assert g.close_T == 0.6 and g.recipe["thumb_from"] == 0.0


def test_hand_region_classes():
    from hoigenbench.skills.grasp import hand_region
    assert hand_region("R", "RightHand") == "palm"               # palm + metacarpal heads + pads share the hand link
    assert hand_region("R", "RightHandThumb1") == "thumb_base"
    assert hand_region("R", "RightHandThumb3") == "thumb"
    assert hand_region("L", "LeftHandPinky2") == "little"
    assert hand_region("R", "LeftHandIndex2") is None and hand_region("R", "table") is None


def test_power_v2_pipeline_and_seek_restore():
    """v2.0 defaults to the guarded pipeline; TUNE_SEEK restores the v1.3 values of every key v2.0 changed."""
    from hoigenbench.grasp.families import power as P
    assert P.VERSION.startswith("2.") and P.TUNE["pipeline"] == "guarded"
    seek = {**P.TUNE, **P.TUNE_SEEK}
    assert seek["approach_up"] == 0.0 and seek["reach_kw"] == {"lead": 0.08, "approach_v_max": 0.15}
    assert seek["move_alpha"] is None and seek["digit_floor_N"] is None and seek["feasible"] is False
    assert seek["tip_guard_N"] is None and seek["standoff"] == 0.02 and seek["thumb_open_deg"] == 20.0
    for k in ("station_m", "v_ins", "close_at_mm", "feas_cands", "wide_thumb"):
        assert k in P.TUNE
    assert "track" not in seek["reach_kw"] and P.TUNE["guard_kw"].get("track_reset") is True     # v2.2 R1 options


def test_power_grasp_steps_dispatch(monkeypatch):
    from hoigenbench.grasp.families import power as P
    calls = []
    monkeypatch.setattr(P, "grasp_steps_seek", lambda *a, **k: calls.append("seek"))
    monkeypatch.setattr(P, "grasp_steps_guarded", lambda *a, **k: calls.append("guarded"))
    P.grasp_steps({}, "x", "R", None, {"pipeline": "seek"})
    P.grasp_steps({}, "x", "R", None, None)
    assert calls == ["seek", "guarded"]
