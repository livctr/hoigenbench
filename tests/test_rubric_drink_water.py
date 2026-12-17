"""drink_water rubric on synthetic logs: do-nothing ~0, scripted ideal >= 95, targeted failures lose the right
points, events land where the script puts them, and a 2-minute log evaluates fast."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.synth import drink_water_log, null_log  # noqa: E402

from hoigenbench.rubric import evaluate  # noqa: E402
from hoigenbench.tasks import load_task  # noqa: E402


@pytest.fixture(scope="module")
def rubric():
    return load_task("drink_water").load_rubric()


@pytest.fixture(scope="module")
def ideal(rubric):
    return evaluate(rubric, drink_water_log())


def pts(res):
    return {it["id"]: it["points"] for it in res["items"]}


def lost(res, ref):
    a, b = pts(res), pts(ref)
    return {k: round(b[k] - a[k], 3) for k in a if abs(b[k] - a[k]) > 1e-6}


def test_rubric_structure(rubric):
    assert sum(i.pts for i in rubric.items) == 100
    assert rubric.max_by_category() == {"motion": 25, "contact": 30, "manipulation": 45}
    assert [e.id for e in rubric.events] == [f"E{i}" for i in range(1, 17)]
    assert [i.id for i in rubric.items] == [f"M{i}" for i in range(1, 9)] + [f"C{i}" for i in range(1, 10)] + \
        [f"X{i}" for i in range(1, 11)]
    assert {i.id for i in rubric.items if i.multiplier == "progress"} == {"M2", "M7", "C8"}
    assert {i.id for i in rubric.items if i.gate} == {"M8", "X2", "X3", "X4", "X5", "X7", "X8", "X9", "X10"}


def test_do_nothing_scores_about_zero(rubric):
    res = evaluate(rubric, null_log())
    assert res["total"] <= 2, [(i["id"], i["points"]) for i in res["items"] if i["points"]]
    assert res["progress"] == 0


def test_ideal_scores_high(ideal):
    assert ideal["total"] >= 95, [(i["id"], i["points"], i["note"]) for i in ideal["items"] if i["score"] < 1]
    assert ideal["progress"] == 1.0
    for it in ideal["items"]:
        assert it["note"], it["id"]


def test_ideal_event_times(ideal):
    t = {e["id"]: e["t"] for e in ideal["events"]}
    expect = {"E3": 2.5, "E5": 4.0, "E7": 7.9, "E8": 9.1, "E9": 11.0, "E10": 13.8, "E12": 15.0, "E13": 16.8,
              "E15": 20.5}
    for k, v in expect.items():
        assert t[k] == pytest.approx(v, abs=0.05), k
    order = [t[f"E{i}"] for i in (1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16)]
    assert order == sorted(order)
    assert 3.0 <= t["E4"] <= 3.4 and 6.4 < t["E6"] < 7.0 and 19.7 < t["E14"] < 20.3 and 22.0 < t["E16"] < 23.0


def test_two_unscrew_strokes(rubric, ideal):
    res = evaluate(rubric, drink_water_log(n_unscrew=2))
    lo = lost(res, ideal)
    assert set(lo) == {"M3", "C3"}
    assert lo["M3"] == pytest.approx(1.0)                 # 2 / max(2, 3) strokes
    assert lo["C3"] == pytest.approx(1.25)                # count rule 0.5 x 2.5; the single gap is valid
    m3 = next(i for i in res["items"] if i["id"] == "M3")
    assert "only 2 productive strokes" in m3["note"]


def test_cap_popped_off_without_rotation(rubric, ideal):
    res = evaluate(rubric, drink_water_log(pop_cap=True))
    it = {i["id"]: i for i in res["items"]}
    for k in ("X3", "X4", "X9", "X10"):
        assert it[k]["gated"] and it[k]["points"] == 0, k
    assert "0 deg of rotation" in it["X3"]["note"]
    assert it["M3"]["points"] == 0 and it["C3"]["points"] == 0
    assert set(lost(res, ideal)) == {"M1", "M3", "C3", "X3", "X4", "X9", "X10"}


def test_cap_pushed_back_on_without_threading(rubric, ideal):
    res = evaluate(rubric, drink_water_log(push_cap_on=True))
    it = {i["id"]: i for i in res["items"]}
    assert not it["X9"]["gated"] and it["X9"]["points"] == 0 and "pushed on" in it["X9"]["note"]
    assert it["M4"]["points"] == 0 and it["C7"]["points"] == 0
    assert res["events"][13]["frame"] is not None                         # E14: seated by height alone


def test_pour_start_ignores_particles_outside_at_t0(rubric, ideal):
    log = drink_water_log()
    P = log.arrays["particles"]
    stay = np.flatnonzero(np.all(P[0] == P[-1], axis=1))[:5]            # particles that never leave the bottle
    P[:, stay] = [0.4, 0.5, 0.75]                                         # parked on the table from t=0
    res = evaluate(rubric, log)
    t = {e["id"]: e["t"] for e in res["events"]}
    t0 = {e["id"]: e["t"] for e in ideal["events"]}
    assert t["E9"] == t0["E9"] and t["E10"] == t0["E10"]


def test_overfill(rubric, ideal):
    res = evaluate(rubric, drink_water_log(fill=1.0))
    assert lost(res, ideal) == {"X6": pytest.approx(6.0, abs=0.2)}
    x6 = next(i for i in res["items"] if i["id"] == "X6")
    assert x6["evidence"]["f"] == pytest.approx(1.0, abs=0.01)


def test_spill_ten_percent(rubric, ideal):
    res = evaluate(rubric, drink_water_log(spill_frac=0.10))
    assert lost(res, ideal) == {"X7": pytest.approx(8.0)}
    x7 = next(i for i in res["items"] if i["id"] == "X7")
    assert x7["evidence"]["s"] == pytest.approx(0.10, abs=0.002)


def test_left_hand_touches_cup(rubric, ideal):
    res = evaluate(rubric, drink_water_log(left_touch_cup=True))
    lo = lost(res, ideal)
    assert set(lo) == {"C8"}
    assert lo["C8"] == pytest.approx(4 * (1 - (1.5 - 1.0) / 1.4), abs=0.1)     # T_v = 1 s
    c8 = next(i for i in res["items"] if i["id"] == "C8")
    assert "LeftHandPinky4-cup" in c8["note"]


def test_never_returning_home(rubric, ideal):
    res = evaluate(rubric, drink_water_log(return_home=False))
    lo = lost(res, ideal)
    assert lo["M8"] == pytest.approx(3.0)
    assert lo["M1"] == pytest.approx(0.5)                 # E15 < E16 fails
    assert set(lo) == {"M1", "M8", "M2", "M7", "C8"}      # the last three via progress 15/16
    assert res["progress"] == pytest.approx(15 / 16)


def test_two_minute_log_is_fast(rubric):
    log = drink_water_log(duration_s=121.0, extra_contacts=100_000)
    assert log.T == 7260 and len(log["contact_frame"]) >= 100_000
    t0 = time.perf_counter()
    res = evaluate(rubric, log)
    assert time.perf_counter() - t0 < 30
    assert res["total"] >= 95



@pytest.mark.parametrize("n_unscrew", [4, 5])
def test_three_to_five_unscrew_strokes_full_count(rubric, n_unscrew):
    """C3 gives full count credit for 3-5 productive strokes (user decision 2026-11-14; was exactly 3)."""
    res = evaluate(rubric, drink_water_log(n_unscrew=n_unscrew))
    c3 = next(i for i in res["items"] if i["id"] == "C3")
    assert c3["points"] == pytest.approx(4.0), c3["note"]
    assert "needs 3-5" in c3["note"]


def test_rescrew_short_strokes_full_credit(rubric):
    """CHOICE 11 (2026-11-14): an upright re-screw on the table in 13 strokes of 30 deg, each driven by the hand
    turning about the bottle axis, earns full M4 and C7 (before: 0 productive strokes of >= 45 deg)."""
    res = evaluate(rubric, drink_water_log(n_screw=13, duration_s=32.0, return_home=False))
    it = {i["id"]: i for i in res["items"]}
    assert it["C7"]["points"] == pytest.approx(2.0), it["C7"]["note"]
    assert "needs >= 3" in it["C7"]["note"]
    assert it["M4"]["points"] == pytest.approx(3.0), it["M4"]["note"]
    assert "hand rotation about the bottle axis" in it["M4"]["note"]


def test_rescrew_finger_gaiting_fails_m4(rubric):
    """CHOICE 11: the cap turns through the re-screw but the palm does not -> M4 0; the strokes still count (C7)."""
    res = evaluate(rubric, drink_water_log(screw_hand_still=True))
    it = {i["id"]: i for i in res["items"]}
    assert it["M4"]["points"] == 0, it["M4"]["note"]
    assert it["C7"]["points"] == pytest.approx(2.0), it["C7"]["note"]


def test_unscrew_rules_unchanged_by_rescrew_choice(rubric):
    """CHOICE 11 touches only the screw phase: 6 unscrew strokes still get half count credit on C3."""
    res = evaluate(rubric, drink_water_log(n_unscrew=7))          # the synth's first stroke is not productive: 6
    c3 = next(i for i in res["items"] if i["id"] == "C3")
    assert "n_un = 6" in c3["note"]
    assert c3["points"] == pytest.approx((2.5 * 0.5 + 1.5 * 1.0)), c3["note"]


def test_e14_needs_cap_on_the_bottle_axis(rubric, ideal):
    """CHOICE 12 (2026-11-14): a cap carried past the bottle at the seat's height, axis upright, 5 cm beside the
    bottle axis and not touching the bottle, must not fire E14 (it used to: height + tilt only)."""
    from hoigenbench.rubric.signals import qrot
    log = drink_water_log()
    e13 = ideal["events"][12]["frame"]
    e14 = ideal["events"][13]["frame"]
    assert e13 is not None and e14 is not None
    oi = log.object_index
    pb = log.arrays["obj_pos"][:, oi["bottle"]]
    qb = log.arrays["obj_quat"][:, oi["bottle"]]
    h_seat = log.constants["objects"]["cap"]["h_seat"]
    fr = np.arange(e13 + 15, e13 + 30)                       # 0.25 s, after E13, well before the real seat
    assert fr[-1] < e14
    log.arrays["obj_pos"][fr, oi["cap"]] = pb[fr] + qrot(qb[fr], np.tile([0.05, 0.0, h_seat], (len(fr), 1)))
    log.arrays["obj_quat"][fr, oi["cap"]] = qb[fr]
    res = evaluate(rubric, log)
    f14 = res["events"][13]["frame"]
    assert f14 is not None and f14 > fr[-1], f14


def test_c6_needs_screwing(rubric):
    """CHOICE 12: a cap re-pinched and pushed on without turning earns no C6 (tripod while re-screwing)."""
    res = evaluate(rubric, drink_water_log(push_cap_on=True))
    c6 = next(i for i in res["items"] if i["id"] == "C6")
    assert c6["points"] == 0 and "no re-screwing" in c6["note"], c6["note"]
