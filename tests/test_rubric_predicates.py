"""Grasp predicates cyl / tripod on hand-made logs, and turn-stroke detection."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.synth import B0_XY, I4, Synth, cyl_pt, frame_q  # noqa: E402

from hoigenbench.rubric import Context  # noqa: E402
from hoigenbench.rubric import grasp as G  # noqa: E402
from hoigenbench.rubric import strokes as ST  # noqa: E402
from hoigenbench.rubric.anatomy import SOMA  # noqa: E402

DEG = np.pi / 180
LH, RH = SOMA.hand("L"), SOMA.hand("R")
CYL_L = [("LeftHand", 225, 0.09), ("LeftHandThumb3", 125, 0.12), ("LeftHandIndex2", 275, 0.12),
         ("LeftHandIndex4", 0, 0.12), ("LeftHandMiddle4", 345, 0.10), ("LeftHandRing4", 330, 0.08),
         ("LeftHandPinky4", 315, 0.06)]


def _scene(T_s=1.0):
    sy = Synth(T_s)
    zT = sy.C["table"]["z_top"]
    sy.set_obj("bottle", [B0_XY[0], B0_XY[1], zT], I4)
    sy.set_obj("cap", [B0_XY[0], B0_XY[1], zT + 0.188], I4)
    sy.set_obj("cup", [0.13, 0.22, zT], I4)
    return sy


def _cyl(contacts=CYL_L, knuckles_vertical=True, extra=None, dropout=None):
    sy = _scene()
    q = frame_q([0, 1, 0], [0, 0, -1]) if knuckles_vertical else frame_q([0, 1, 0], [1, 0, 0])
    p0 = sy.obj("bottle")[0][0] + [-0.075, -0.075, 0.08]
    sy.set_hand("L", np.tile(p0, (sy.T, 1)), np.tile(q, (sy.T, 1)))
    allf = np.arange(sy.T)
    for link, az, z in contacts:
        f = allf if dropout != link else np.delete(allf, [30])
        sy.obj_contact(link, "bottle", f, cyl_pt(0.034, az, z), 4.0)
    if extra:
        extra(sy, allf)
    ctx = Context(sy.build())
    return G.cyl(ctx, LH, "bottle", below_z=0.17, forbid=("cap",))


def test_cyl_holds_for_a_power_grasp():
    p = _cyl()
    assert p.holds.all()
    assert np.degrees(p.gap.max()) == pytest.approx(125, abs=1)      # index tip (0) -> thumb (125)


def test_cyl_component_failures():
    no_thumb = [c for c in CYL_L if "Thumb" not in c[0]]
    assert not _cyl(no_thumb).holds.any()
    assert _cyl(no_thumb).failing()["thumb"] == 1.0
    two_fingers = [c for c in CYL_L if not c[0].endswith(("Ring4", "Pinky4"))]
    assert not _cyl(two_fingers).holds.any()
    one_side = [(l, az * 0.25, z) for l, az, z in CYL_L]                  # all azimuths within 90 deg
    assert _cyl(one_side).failing()["wrap"] == 1.0
    assert _cyl(knuckles_vertical=False).failing()["knuckles"] == 1.0     # fingers over the top
    high = [(l, az, 0.18 if l == "LeftHandIndex4" else z) for l, az, z in CYL_L]
    assert _cyl(high).failing()["placement"] == 1.0                       # a contact on the neck
    cap_touch = _cyl(extra=lambda sy, f: sy.obj_contact("LeftHandThumb3", "cap", f, cyl_pt(0.015, 0, 0.01), 2.0))
    assert not cap_touch.holds.any()


def test_cyl_survives_single_frame_contact_dropout():
    assert _cyl(dropout="LeftHandThumb3").holds.all()       # 17 ms gap merged into the contact episode


def _tripod(tips=((("RightHandThumb3", 0), ("RightHandIndex4", 120), ("RightHandMiddle4", 240))), rho=0.015,
            extra=None):
    sy = _scene()
    allf = np.arange(sy.T)
    for link, az in tips:
        sy.obj_contact(link, "cap", allf, cyl_pt(rho, az, 0.01), 2.0, top=rho < 0.01)
    if extra:
        extra(sy, allf)
    return G.tripod(Context(sy.build()), RH, "cap", radius=0.015)


def test_tripod():
    assert _tripod().holds.all()
    assert _tripod(tips=(("RightHandThumb3", 0), ("RightHandIndex4", 120))).failing()["tips"] == 1.0
    assert _tripod(tips=(("RightHandThumb3", 0), ("RightHandIndex4", 30), ("RightHandMiddle4", 60))
                   ).failing()["surround"] == 1.0
    assert _tripod(rho=0.005).failing()["edge"] == 1.0                    # pressing on the top face
    palm = _tripod(extra=lambda sy, f: sy.obj_contact("RightHand", "cap", f, cyl_pt(0.015, 60, 0.01), 2.0))
    assert palm.failing()["only_tips"] == 1.0
    prox = _tripod(extra=lambda sy, f: sy.obj_contact("RightHandIndex3", "cap", f, cyl_pt(0.015, 90, 0.01), 2.0))
    assert not prox.holds.any()


def test_max_azimuth_gap():
    az = np.radians(np.array([[0, 120, 240, np.nan], [0, 10, np.nan, np.nan], [0, np.nan, np.nan, np.nan],
                              [350, 10, 170, np.nan]]))
    np.testing.assert_allclose(np.degrees(G.max_azimuth_gap(az)), [120, 350, 360, 180], atol=1e-9)


# ---- strokes ----------------------------------------------------------------------------------------------------
def _phi_strokes(n=3, total=390.0, stroke_f=36, rel_f=18, counter_deg=0.0, start=10):
    """phi (deg) rising in n grip strokes separated by releases."""
    T = start + n * (stroke_f + rel_f) + 20
    phi = np.zeros(T)
    grips = []
    contact = np.zeros(T, bool)
    f = start
    for k in range(n):
        s = np.linspace(0, 1, stroke_f)
        seg = phi[f - 1] + total / n * (3 * s ** 2 - 2 * s ** 3)
        phi[f:f + stroke_f] = seg
        contact[f:f + stroke_f] = True
        grips.append((f, f + stroke_f - 1))
        f += stroke_f
        phi[f:f + rel_f] = phi[f - 1] - (counter_deg if k < n - 1 else 0)
        f += rel_f
    phi[f:] = phi[f - 1]
    return np.radians(phi), grips, contact


def test_turn_strokes_and_releases():
    phi, grips, contact = _phi_strokes()
    d = ST.gated_increments(phi, np.ones(len(phi), bool))
    allst, prod = ST.turn_strokes(grips, d, +1)
    assert len(prod) == 3
    assert [round(np.degrees(s.dphi)) for s in prod] == [130, 130, 130]
    gaps = ST.release_gaps(prod, contact, d, +1, 60.0)
    assert [g.valid for g in gaps] == [True, True]
    assert gaps[0].release_s == pytest.approx(18 / 60)
    _, prod_sc = ST.turn_strokes(grips, d, -1)                            # wrong direction: none productive
    assert prod_sc == []


def test_invalid_releases():
    phi, grips, contact = _phi_strokes(counter_deg=15.0)
    d = ST.gated_increments(phi, np.ones(len(phi), bool))
    _, prod = ST.turn_strokes(grips, d, +1)
    gaps = ST.release_gaps(prod, contact, d, +1, 60.0)
    assert not any(g.valid for g in gaps) and np.degrees(gaps[0].counter) == pytest.approx(15, abs=1e-6)
    phi, grips, contact = _phi_strokes(rel_f=2)                          # 33 ms release: too short
    d = ST.gated_increments(phi, np.ones(len(phi), bool))
    _, prod = ST.turn_strokes(grips, d, +1)
    assert not any(g.valid for g in ST.release_gaps(prod, contact, d, +1, 60.0))


def test_small_turns_are_not_productive():
    phi, grips, _ = _phi_strokes(n=4, total=4 * 40.0)
    d = ST.gated_increments(phi, np.ones(len(phi), bool))
    assert ST.turn_strokes(grips, d, +1)[1] == []


def test_gated_increments_ignore_rotation_off_the_threads():
    phi = np.radians(np.r_[np.zeros(10), np.linspace(0, 200, 20), np.full(10, 200.0)])
    on = np.ones(len(phi), bool)
    on[12:25] = False
    d = ST.gated_increments(phi, on)
    assert np.degrees(d.sum()) < 200 - 100


def test_reversal_total_deadband():
    rng = np.random.default_rng(0)
    T = 600
    x = np.radians(np.linspace(0, 300, T) + rng.normal(0, 0.15, T))      # jitter, no real reversal
    d = ST.gated_increments(x, np.ones(T, bool))
    assert np.degrees(ST.reversal_total(d, np.ones(T, bool), +1)) < 1.0
    y = np.radians(np.r_[np.linspace(0, 100, 50), np.linspace(100, 80, 20), np.linspace(80, 200, 50)])
    d = ST.gated_increments(y, np.ones(len(y), bool))
    assert np.degrees(ST.reversal_total(d, np.ones(len(y), bool), +1)) == pytest.approx(20, abs=1.1)
    assert np.degrees(ST.reversal_total(d, np.zeros(len(y), bool), +1)) == 0.0
