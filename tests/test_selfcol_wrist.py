"""The hand never touches its own forearm inside the wrist's range (colliders.FOREARM_WRIST_CLEAR).

On SMPL-X neutral, preset v3, the base fit's distal forearm capsules reach 23.5 / 14.1 mm past the wrist joint into
the carpus, and the ring metacarpal's capsule (HandRing1_c1, a palm body with its own CMC joint, checked against the
forearm) runs into them once the wrist extends past ~45 deg (30 deg with the hand flat): 150-240 N in the force probe,
200-225 N in ADL run interim14. With the wrist clearance on, the forearm's colliders end at the plane through the wrist
joint and no checked hand-vs-own-forearm pair touches anywhere in the wrist's range, whatever the fingers do; nothing is
excluded to get there.
"""
from __future__ import annotations

import numpy as np
import pytest

from hoigenbench.sim import colliders as C


def _smplx_ok() -> bool:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from fixtures.drink_water_v1 import smplx_available
    try:
        return smplx_available()
    except Exception:
        return False


SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}
needs_smplx = pytest.mark.skipif(not _smplx_ok(), reason="the SMPL-X model files / generated neutral subject are absent")


def _tip(c, o, u) -> float:
    return max(float((c.p0 - o) @ u), float((c.p1 - o) @ u)) + c.radius


def test_clip_to_plane():
    o, u = np.zeros(3), np.array([1.0, 0.0, 0.0])
    inside = C.Capsule(np.array([-0.10, 0.0, 0.0]), np.array([-0.05, 0.0, 0.0]), 0.02)        # tip at -30 mm
    crossing = C.Capsule(np.array([-0.10, 0.01, 0.0]), np.array([0.0, 0.01, 0.0]), 0.02)      # tip at +20 mm
    flipped = C.Capsule(np.array([0.01, 0.0, 0.0]), np.array([-0.10, 0.0, 0.0]), 0.02)        # far end first
    beyond = C.Capsule(np.array([0.01, 0.0, 0.0]), np.array([0.03, 0.0, 0.0]), 0.02)          # all past the plane
    a, b, c, d = C.clip_to_plane([inside, crossing, flipped, beyond], o, u, 0.0)
    assert np.allclose(a.p0, inside.p0) and np.allclose(a.p1, inside.p1) and a.radius == inside.radius
    for cap in (b, c):
        assert _tip(cap, o, u) == pytest.approx(0.0, abs=1e-12)
        assert cap.radius == 0.02
    assert np.allclose(b.p1[1:], [0.01, 0.0])          # shortened along its own axis
    assert _tip(d, o, u) <= 1e-12 or d.radius == pytest.approx(0.002)


def test_flag_and_environment(monkeypatch):
    monkeypatch.setattr(C, "FOREARM_WRIST_CLEAR", False)
    monkeypatch.delenv("HGB_FOREARM_WRIST_CLEAR", raising=False)
    assert not C.wrist_clear()
    monkeypatch.setenv("HGB_FOREARM_WRIST_CLEAR", "1")
    assert C.wrist_clear()
    monkeypatch.setattr(C, "FOREARM_WRIST_CLEAR", True)
    monkeypatch.setenv("HGB_FOREARM_WRIST_CLEAR", "0")
    assert not C.wrist_clear()
    monkeypatch.delenv("HGB_FOREARM_WRIST_CLEAR")
    assert C.wrist_clear()


@needs_smplx
def test_forearm_capsules_end_at_the_wrist(monkeypatch):
    """Flag off: the base fit, unchanged (and it does reach into the carpus). Flag on: only the capsules that passed
    the wrist plane change, and none passes it; the left forearm is the right one's mirror image."""
    sk = C.skin(SMPLX)
    base = C._body_capsules_world(tuple(sorted(SMPLX.items())))
    monkeypatch.setenv("HGB_FOREARM_WRIST_CLEAR", "0")
    off = C.body_capsules_world(SMPLX)
    assert off is base or all(np.allclose(a.as_list(), b.as_list()) for a, b in zip(off["RightForeArm"],
                                                                                    base["RightForeArm"]))
    o, u = C.wrist_plane(sk, "Right")
    assert max(_tip(c, o, u) for c in base["RightForeArm"]) > 0.010
    monkeypatch.setenv("HGB_FOREARM_WRIST_CLEAR", "1")
    on = C.body_capsules_world(SMPLX)
    for side in ("Right", "Left"):
        o, u = C.wrist_plane(sk, side)
        assert max(_tip(c, o, u) for c in on[f"{side}ForeArm"]) <= C.WRIST_PLANE_T0 + 1e-9
        for c0, c1 in zip(base[f"{side}ForeArm"], on[f"{side}ForeArm"]):
            if _tip(c0, o, u) <= C.WRIST_PLANE_T0:
                assert np.allclose(c0.as_list(), c1.as_list())
    for link in on:                                      # every other link: the base fit
        if not link.endswith("ForeArm"):
            assert on[link] is base[link]
    # the hand cache's key (hand_forearm) does not depend on the flag
    monkeypatch.setenv("HGB_FOREARM_WRIST_CLEAR", "0")
    k0 = C.hand_forearm(SMPLX)
    monkeypatch.setenv("HGB_FOREARM_WRIST_CLEAR", "1")
    assert C.hand_forearm(SMPLX) == k0


@needs_smplx
def test_no_hand_forearm_contact_in_the_wrist_range(monkeypatch):
    """Kinematic sweep of both wrists over their ranges (10 deg grid, limits included), the hand flat (MCPs
    hyperextended, CMCs extended: the worst state) and in a fist: no checked hand-vs-own-forearm pair in contact with
    the wrist clearance on, and the pairs stay checked (none excluded to get there). Flag off reproduces the bug."""
    from hoigenbench.sim import selfcollision as SC
    res = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("HGB_FOREARM_WRIST_CLEAR", flag)
        scene = SC.stress_scene("v3", "capsule", subject=SMPLX, preset="v3")
        res[flag] = SC.wrist_sweep(scene, states=("flat", "fist"), step=10)
    for side in ("Left", "Right"):
        on, off = res["1"]["sides"][side], res["0"]["sides"][side]
        assert on["n_checked"] == off["n_checked"] and on["n_pairs"] == off["n_pairs"]
        assert on["flex_range_deg"] == [-70.0, 80.0] and on["dev_range_deg"] == [-20.0, 30.0]
        for st in ("flat", "fist"):
            assert on["states"][st]["checked_in_contact"] == 0, on["states"][st]["pairs"][:3]
            assert on["states"][st]["min_checked_distance_mm"] > 1.0
        bug = [p for p in off["states"]["flat"]["pairs"] if p["checked"] and p["grid_contact"]]
        assert bug and all("Ring1" in p["geom2"] or "Ring1" in p["geom1"] for p in bug)
