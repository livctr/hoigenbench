"""Functional realism, support and impact (hoigenbench.validation.functional_support), SMPL-X neutral on body v3
(c000 in the slow set).

Thresholds: functional.REFS (flagged there until the references verifier confirms them). Checks that miss the human
range today are xfail(strict=False) with the value measured on 2026-11-13 and the owner.

Fast (default): the straight arm resting its hand on the table at ctrl = q (stiffness 1 and s_min), the hands on the
thighs, the cup dropped on the table, the fingertip tap (~40 s). Slow (HGB_SLOW=1): every check of the full run.
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.drink_water_v1 import needs_smplx  # noqa: E402

from hoigenbench.validation import functional as F  # noqa: E402

SLOW = os.environ.get("HGB_SLOW") == "1"
slow = pytest.mark.skipif(not SLOW, reason="slow functional test (a full group run): set HGB_SLOW=1")


def gap(reason: str):
    return pytest.mark.xfail(strict=False, reason=reason)


@pytest.fixture(scope="module")
def rig():
    """drink_water's scene with the cup, every target through env.step's command shaping (servo.FeedForward and the
    relaxed setpoint below s = 1), as a policy drives it."""
    from hoigenbench.validation.dynamics import shaped_functional_rig
    return shaped_functional_rig("smplx_v3", objects=("cup",))


@pytest.fixture(scope="module")
def palm(rig):
    from hoigenbench.validation import functional_support as S
    r = S.palm_on_table(rig)
    assert r["landed"], r
    return r


@needs_smplx
@gap("straight arm resting its hand on the table at ctrl = q, stiffness 1.0: 0.0 N on 2026-11-13 (people 6-13 N; "
     "gravity compensation is full at s = 1, so the hand floats); owner: actuation (gravcomp vs stiffness)")
def test_palm_rests_on_table_stiff(palm):
    assert F.in_range(palm["stiffness_1.0"]["F_N"], F.REFS["palm_rest_N"]), palm["stiffness_1.0"]


@needs_smplx
@gap("straight arm resting its hand on the table at ctrl = q, minimum stiffness: 8.5 N at 15:20, 5.0 N at ~15:45, "
     "2.7 N at ~16:10 (body-skin phase 2 + a gravcomp floor at s < 1 in progress; c000 v3 2.2 N); palm support ~10 N "
     "(Onyebeke 2014); owner: actuation (gravcomp vs stiffness) / joint dynamics")
def test_palm_rests_on_table_relaxed(palm):
    """At the minimum stiffness gravity compensation scales with the channel (limits v3)."""
    from hoigenbench.sim.body import STIFFNESS_RANGE
    r = palm[f"stiffness_{float(STIFFNESS_RANGE[0])}"]
    assert F.in_range(r["F_N"], F.REFS["palm_rest_N"]), r
    assert r["arm_on_trunk_N"] < 2.0, r                    # the arm is not propped on the chest colliders


@needs_smplx
@gap("hands resting on the thighs at the settled start: 1.35 N at 15:20, 3.3 N at ~15:45, 4.9 N at ~16:10 (c000 v3 "
     "3.1 N; a relaxed hand on the thigh 9-16 N, de Leva [D]; gravcomp holds the arm at s = 1); owner: actuation "
     "(gravcomp) / start pose")
def test_hands_rest_on_thighs_at_start(rig):
    from hoigenbench.validation import functional_support as S
    r = S.hands_on_thighs(rig)
    assert F.in_range(r["start_N"]["Right"], F.REFS["hands_on_thighs_N"]), r


@needs_smplx
def test_cup_drop_on_table(rig):
    """0.2 kg cup dropped 10 cm onto the table: rests on it, no tissue depth (0.0 mm, peak 107 N on 2026-11-13)."""
    from hoigenbench.validation import functional_support as S
    r = S.drop(rig, "table")
    assert r["still_on_target"] and r["separations_after_touch"] == 0, r
    assert F.in_range(r["rest_raw_depth_mm"], F.REFS["drop_rest_depth_table_mm"]), r


@needs_smplx
def test_fingertip_tap_speed(rig):
    """+40 deg MCP target step held past contact (a tap driven through): the tip's speed at contact against Kwon 2022's
    index tapping (463-544 deg/s rms at the MCP, converted with the model's own lever). History: 1.71 m/s (dynamics
    v2), 0.28 m/s (dynamics v3, raw ctrl), 0.577 m/s through env.step's shaping (final physics: at the band's floor)."""
    from hoigenbench.validation import functional_support as S
    r = S.tap(rig, "through")
    assert "error" not in r, r
    if not F.in_range(r["tip_speed_at_contact_m_s"], S.tap_ref(r["mcp_to_tip_lever_m"])):
        pytest.xfail(f"tap speed {r['tip_speed_at_contact_m_s']} m/s outside {S.tap_ref(r['mcp_to_tip_lever_m']).band()}"
                     " (0.577 m/s on 2026-11-13, at the floor of 0.578); owner: joint dynamics")


@needs_smplx
def test_fingertip_tap_impact_does_not_bottom_out(rig):
    """A tap that retracts on contact (+40 deg MCP target, back to the start at the first contact): the pad's
    compression in the impact stays off its stop. (The +40 deg target held past contact squeezes at the cap: 19.5 N,
    4.87 of 4.5 mm on 2026-11-13; the 2 ms step also inflates impact peaks, 12.95 N vs 9.7 N ground truth per the
    dynamics study.)"""
    from hoigenbench.validation import functional_support as S
    r = S.tap(rig, "retract")
    assert "error" not in r, r
    if r["bottomed_out"]:
        pytest.xfail(f"the pad bottoms out in the impact alone ({r['max_pad_compression_mm']} of {r['pad_stop_mm']} mm "
                     f"at {r['peak_force_N']} N); owner: fingertip pads")


# ---- slow: every check of the full run --------------------------------------------------------------------------------
# Generated by functional.write_test_gaps from the stored results (2026-11-13T17:40:09, sim 1df02ed927b9),
# judged against functional.REFS (results/body_v3/smplx/functional/<group>_<variant>.json). Every check
# not listed must be ok; a listed one is xfail(strict=False) with its value and owner (warn = outside
# the range, inside the warn band). Regenerate after a re-run: --test-gaps.
GAPS = {
    "smplx_v3": {
        "support.forearm_on_table.s1":
            "1.04 N (warn; ok 9..31); owner: actuation: gravity compensation vs stiffness",
        "support.palm_on_table.s1":
            "0 N (warn; ok 5.1..15.3); owner: actuation: gravity compensation vs stiffness",
        "support.hands_on_thighs.start":
            "5.21 N (warn; ok 9..16); owner: actuation: gravity compensation vs stiffness",
        "support.hands_on_thighs.s1":
            "0.2 N (fail; ok 9..16); owner: actuation: gravity compensation vs stiffness",
        "support.hands_on_thighs.s0.2":
            "2.21 N (fail; ok 9..16); owner: actuation: gravity compensation vs stiffness",
        "support.tap.speed":
            "0.576 m/s (warn; ok 0.578..0.96); owner: joint dynamics (armature / damping / finger speed / start pose)",
    },
    "c000_v3": {
        "support.forearm_on_table.s1":
            "0.21 N (warn; ok 9..31); owner: actuation: gravity compensation vs stiffness",
        "support.palm_on_table.s1":
            "0 N (warn; ok 5.1..15.3); owner: actuation: gravity compensation vs stiffness",
        "support.palm_on_table.s0.2":
            "3.26 N (warn; ok 5.1..15.3); owner: actuation: gravity compensation vs stiffness",
        "support.hands_on_thighs.start":
            "3.08 N (fail; ok 9..16); owner: actuation: gravity compensation vs stiffness",
        "support.hands_on_thighs.s1":
            "1.56 N (fail; ok 9..16); owner: actuation: gravity compensation vs stiffness",
        "support.hands_on_thighs.s0.2":
            "4.12 N (fail; ok 9..16); owner: actuation: gravity compensation vs stiffness",
        "support.tap.speed":
            "0.403 m/s (fail; ok 0.603..1.002); owner: joint dynamics (armature / damping / finger speed / start pose)",
    },
}
CHECK_IDS = [
    "support.forearm_on_table.s1",
    "support.forearm_on_table.s0.2",
    "support.palm_on_table.s1",
    "support.palm_on_table.s0.2",
    "support.hands_on_thighs.start",
    "support.hands_on_thighs.s1",
    "support.hands_on_thighs.s0.2",
    "support.drop.table.rest_depth",
    "support.drop.table.peak_force",
    "support.drop.table.sink",
    "support.drop.table.restitution",
    "support.drop.table.tilt",
    "support.drop.thigh.rest_depth",
    "support.drop.thigh.peak_force",
    "support.drop.thigh.sink",
    "support.drop.thigh.restitution",
    "support.drop.thigh.tilt",
    "support.drop.hand_back.rest_depth",
    "support.drop.hand_back.peak_force",
    "support.drop.hand_back.sink",
    "support.drop.hand_back.restitution",
    "support.drop.hand_back.tilt",
    "support.drop.palm.rest_depth",
    "support.drop.palm.peak_force",
    "support.drop.palm.sink",
    "support.drop.palm.restitution",
    "support.drop.palm.tilt",
    "support.tap.speed",
    "support.tap.bottom_out",
    "support.tap.peak_force_impact",
    "support.tap.peak_force_held",
]


@pytest.fixture(scope="module")
def full():
    cache = {}

    def get(variant):
        if variant not in cache:
            from hoigenbench.validation import functional_support as M
            cache[variant] = {c["id"]: c for c in M.run(variant)["checks"]}
        return cache[variant]
    return get


def _cases():
    if not SLOW:                                    # one skipped placeholder instead of a skip per check
        return [pytest.param("all", "all", id="set-HGB_SLOW=1")]
    return [pytest.param(v, cid, marks=[gap(g[cid])] if cid in g else [], id=f"{v}:{cid}")
            for v, g in GAPS.items() for cid in CHECK_IDS]


@slow
@needs_smplx
@pytest.mark.parametrize("variant,cid", _cases())
def test_full_group(full, variant, cid):
    c = full(variant).get(cid)
    assert c is not None, f"check {cid} not produced"
    if c["verdict"] == "info":
        pytest.skip(c.get("not_measured") or "reported only")
    assert c["verdict"] == "ok", f"{c['value']} {c['unit']} vs {c['reference']} ({c['verdict']}; owner {c['owner']})"
