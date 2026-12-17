"""Opt-ins added to button.JointReach (G8) and hinge.approach_scale (G7); the standalone
open_lever_door L3 reference plan. No simulation."""
from pathlib import Path

import pytest

from hoigenbench.skills import button, hinge

ROOT = Path(__file__).resolve().parents[1]


def test_joint_reach_defaults_are_the_old_path():
    jr = button.JointReach("R", [], {})
    assert jr.max_err is None and jr.trunk_fallback is False and jr.servo is False
    assert jr.claims == ("R_arm", "R_hand")
    assert button.JointReach("R", [], {}, trunk_fallback=True).claims == ("R_arm", "R_hand", "trunk")


@pytest.mark.parametrize("d,want", [(0.2, 1.0), (0.05, 1.0), (0.01, 0.2), (0.0, 0.2), (0.03, 0.2 + 0.8 * 0.5)])
def test_approach_scale_ramp(monkeypatch, d, want):
    monkeypatch.setattr(hinge, "hand_distance", lambda ctx, side, parts, dmax=0.2: d)
    assert hinge.approach_scale(None, "R", ("door",)) == pytest.approx(want)


def test_open_lever_door_reference_is_standalone():
    src = (ROOT / "reference/open_lever_door/plan.py").read_text()
    assert "HX8_VARIANT" not in src and "spec_from_file_location" not in src   # (HGB_ADL_LOG_DIR: diagnostics only)
    assert "class LeverOpenV2(LeverOpen)" in src and 'hinge.LeafSettle(DOOR)' in src
