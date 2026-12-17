"""The live body's versions of the hand-level checks that fail on MuJoCo 4.0.1 only in LEGACY configurations
(2026-11-15): test_selfcollision::test_stress_v3[fist] (c000, hull colliders,
body preset v2), test_hand_motion / test_joint_limits fists (c000's body-v2 hand). The tasks run the SMPL-X v1.1 neutral
body with body preset v3 (hand v3, pads, capsule colliders, contact v3, selfcol v3, limits v3): its full-effort fist
holds still on both engines (hold jitter 0.0014 deg on 3.14, 0.027 deg on 4.0.1; bound 0.2)."""
import pytest

from hoigenbench.sim import selfcollision as SC

SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}


def _smplx_ok() -> bool:
    try:
        from hoigenbench.sim import smplx_body
        return smplx_body.model_file("neutral").exists()
    except Exception:                                    # noqa: BLE001
        return False


@pytest.mark.skipif(not _smplx_ok(), reason="the SMPL-X model files / generated neutral subject are absent")
def test_live_body_fist_stress_holds_still():
    """test_stress_v3[fist]'s bounds on the task body (SMPL-X neutral, preset v3, capsule colliders)."""
    r = SC.run_stress(SC.stress_scene("v3", "capsule", subject=SMPLX, preset="v3"), "fist")
    assert r["error"] is None
    assert r["checked_hold"]["depth_mm"] <= 2.0, r["checked_hold"]
    assert r["hand_hand_hold"]["depth_mm"] <= 1.1, r["hand_hand_hold"]
    assert r["excluded_growth"]["depth_mm"] <= 5.0, r["excluded_growth"]
    assert r["hold_jitter_deg"] < 0.2
