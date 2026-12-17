"""Library opt-ins without simulation.
- standing: StandingHome trunk_ramp / pace="margin" (+ _PacedTrack), StandingReach trunk_box, the recipe constants;
- button: JointReach guard= validation (G22) and the G23 driver reset is wired;
- handle 2.8: a K-schema fixture published under kind "sliding_door" is read as fixture class "sliding_door";
- grasp catalog re-map of three rows (bookmark_card, tp_spindle, wooden_spoon)."""
import types

import numpy as np
import pytest

from hoigenbench.skills import button as B
from hoigenbench.skills import standing as S
from hoigenbench.skills.reach import Home, Reach


def test_paced_track_lags_and_passes_attributes():
    class Tr:
        p_end = np.array([1.0, 2.0, 3.0])

        def at(self, t):
            return t

    pt = S._PacedTrack(Tr())
    assert pt.at(2.0) == 2.0
    pt.lag = 0.5
    assert pt.at(2.0) == 1.5
    assert np.allclose(pt.p_end, [1.0, 2.0, 3.0])


def test_standing_home_opt_ins_default_off_and_validated():
    h = S.adapt_skill(Home("L", trunk=True), None, {})
    assert isinstance(h, S.StandingHomeMixin)
    assert h.st_trunk_ramp is False and h.st_pace is None
    h2 = S.adapt_skill(Home("L", trunk=True), None, dict(S.HOME_PACED_KW))
    assert h2.st_trunk_ramp is True and h2.st_pace == "margin"
    with pytest.raises(ValueError):
        S.adapt_skill(Home("L"), None, {"pace": "fast"})


def test_standing_reach_trunk_box():
    r = Reach("L", goal=lambda c: None, shape=None, trunk=True)
    S.adapt_skill(r, {"tilt": 0, "via": None, "trunk_box": S.TRUNK_BOX_LEFT_REACH}, None)
    assert r.TRUNK_BOX_DEG["lat"] == (-6.0, 1.5) and r.TRUNK_BOX_DEG["flex"] == (-1.0, 12.0)
    assert S.TRUNK_BOX_DEG["lat"] == (-1.5, 1.5)          # the module default is untouched
    r2 = Reach("L", goal=lambda c: None, shape=None, trunk=True)
    with pytest.raises(ValueError):
        S.adapt_skill(r2, {"trunk_box": {"twist": (0, 1)}}, None)


def test_joint_reach_guard_validation():
    jr = B.JointReach("R", [], guard=True)
    assert jr.guard == {}
    assert B.JointReach("R", []).guard is None
    with pytest.raises(ValueError):
        B.JointReach("R", [], guard={"f_capp": 10})
    with pytest.raises(TypeError):
        B.JointReach("R", [], guard=3)
    assert B._arm_prefixes("L") == ("LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand")
    assert hasattr(B.JointReach, "_step")                  # G23: step() wraps _step() and resets the driver


def test_handle_sliding_door_adapter():
    from hoigenbench.grasp.families import handle as H
    assert H.VERSION == "2.8" and H.TUNE["grasp_by_fixture"]["sliding_door"] == "wrap"
    c = {"kind": "sliding_door", "fixture": "sliding_door", "handle": {"type": "bar"}, "joint": {"type": "slide"},
         "handle_pose0": {"pos": [0, 0, 1], "quat": [1, 0, 0, 0]}, "open_success_m": 0.60}
    ctx = types.SimpleNamespace(info={"constants": {"objects": {"patio": c, "other": {"kind": "fixture"}}}})
    out = H.fixture_const(ctx, "patio")
    assert out["kind"] == "fixture" and out["fixture"] == "sliding_door" and out["q_open"] == 0.60
    assert c["kind"] == "sliding_door"                      # the published constants are not modified
    assert H.q_open_for(out) == 0.60
    assert H.fixture_const(ctx, "other") == {"kind": "fixture"}


def test_catalog_remap_rows():
    from hoigenbench.grasp import api
    bm = api.catalog_object("bookmark_card")
    assert not api.validate_entry(bm) and not api.is_benchable(bm)
    assert not bm.get("alt_families")
    assert all(t.get("id") != "ADL-029" for t in api.catalog_object("card_id1")["tasks"])
    sp = api.catalog_object("tp_spindle")
    assert sp["family"] == "power" and sp["alt_families"] == []
    ws = api.catalog_object("wooden_spoon")
    assert ws["family"] == "power" and ws["alt_families"] == []
