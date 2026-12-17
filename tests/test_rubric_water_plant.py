"""water_plant rubric (DRAFT) on synthetic logs (tasks/water_plant/fakes.py): do-nothing ~0, the scripted
ideal >= 95, one fake per event (each must not fire the event it imitates and must lose the item that names the
action), targeted manner failures that lose only their own item, and the evaluation speed. No simulator."""
import importlib.util
import time
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.tasks import load_task

_spec = importlib.util.spec_from_file_location(
    "water_plant_fakes", Path(__file__).resolve().parents[1] / "tasks" / "water_plant" / "fakes.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)


@pytest.fixture(scope="module")
def rubric():
    return load_task("water_plant").load_rubric()


@pytest.fixture(scope="module")
def ideal(rubric):
    return evaluate(rubric, F.success_log())


def pts(res):
    return {it["id"]: it["points"] for it in res["items"]}


def lost(res, ref):
    a, b = pts(res), pts(ref)
    return {k: round(b[k] - a[k], 3) for k in a if abs(b[k] - a[k]) > 1e-6}


def ev(res):
    return {e["id"]: e["frame"] for e in res["events"]}


def item(res, iid):
    return next(i for i in res["items"] if i["id"] == iid)


def test_rubric_structure(rubric):
    assert sum(i.pts for i in rubric.items) == 100
    assert rubric.max_by_category() == {"motion": 25, "contact": 30, "manipulation": 45}
    assert [e.id for e in rubric.events] == [f"E{i}" for i in range(1, 10)]
    assert [i.id for i in rubric.items] == [f"M{i}" for i in range(1, 9)] + [f"C{i}" for i in range(1, 7)] + \
        [f"X{i}" for i in range(1, 7)]
    assert {i.id for i in rubric.items if i.multiplier == "progress"} == {"M2", "M7", "C4"}
    assert {i.id for i in rubric.items if i.gate} == {"M4", "M8", "C2", "C3", "C5", "X2", "X4", "X5", "X6"}


def test_do_nothing_scores_about_zero(rubric):
    res = evaluate(rubric, F.null_log())
    assert res["total"] <= 2, [(i["id"], i["points"]) for i in res["items"] if i["points"]]
    assert res["progress"] == 0


def test_ideal_scores_high(ideal):
    assert ideal["total"] >= 95, [(i["id"], i["points"], i["note"]) for i in ideal["items"] if i["score"] < 1]
    assert ideal["progress"] == 1.0
    for it in ideal["items"]:
        assert it["note"], it["id"]


def test_ideal_event_order(ideal):
    t = {e["id"]: e["t"] for e in ideal["events"]}
    order = [t[f"E{i}"] for i in range(1, 10)]
    assert order == sorted(order)
    assert 1.9 < t["E2"] < 2.5 and 5.0 < t["E4"] < 5.6


def test_ideal_water_numbers(ideal):
    x3 = item(ideal, "X3")
    assert x3["evidence"]["soil_ml"] == pytest.approx(430 * 2.8e-7 * 1e6, abs=1.0)
    assert item(ideal, "X4")["evidence"]["spill_ml"] == pytest.approx(0.0, abs=0.01)


# ---- fakes: the imitated event must not fire, the named items must be lost ----------------------------------------
@pytest.mark.parametrize("name", sorted(F.EXPLOITS))
def test_exploit(rubric, ideal, name):
    from hoigenbench.taskkit.testing import check_expectations
    spec = F.EXPLOITS[name]
    res = evaluate(rubric, F.success_log(**spec.get("kw", {})))
    why = check_expectations(res, spec, ideal)
    assert not why, (name, why)


def test_knocked_can_water_in_pot_not_counted(rubric):
    res = evaluate(rubric, F.success_log(mode="knock"))
    x3 = item(res, "X3")
    assert x3["evidence"]["unpoured_in_pot_ml"] > 20
    assert "not counted" in x3["note"]


def test_teleported_water_not_counted(rubric):
    res = evaluate(rubric, F.success_log(mode="teleport"))
    assert item(res, "X3")["evidence"]["unpoured_in_pot_ml"] > 100
    assert item(res, "X3")["points"] == 0


def test_other_hand_loses_left_hand_items(rubric):
    res = evaluate(rubric, F.success_log(hand="L"))
    assert item(res, "M4")["gated"]                              # E3 (a right-hand lift) never happened
    assert res["total"] <= 10, res["total"]


# ---- targeted manner failures lose only their own item -------------------------------------------------------------
def test_spill_loses_only_x4(rubric, ideal):
    res = evaluate(rubric, F.success_log(spill_frac=0.15))      # ~18 mL on the table, ~102 mL still on the soil
    lo = lost(res, ideal)
    assert set(lo) <= {"X4", "M3", "X3"}, lo
    assert lo["X4"] > 2
    assert "X3" not in lo or lo["X3"] < 1.0


def test_two_bouts_lose_half_c3(rubric, ideal):
    res = evaluate(rubric, F.success_log(n_bouts=2))
    lo = lost(res, ideal)
    assert lo.get("C3") == pytest.approx(1.5)
    assert set(lo) == {"C3"}, lo


def test_crushing_grip_loses_only_c2(rubric, ideal):
    res = evaluate(rubric, F.success_log(grip_scale=8.0))
    assert set(lost(res, ideal)) == {"C2"}
    assert item(res, "C2")["points"] == 0


def test_pushed_before_grasp_loses_only_c5(rubric, ideal):
    res = evaluate(rubric, F.success_log(push_before=0.05))
    lo = lost(res, ideal)
    assert "C5" in lo and lo["C5"] == pytest.approx(4.0)
    assert set(lo) <= {"C5", "M6", "X6"}, lo


def test_slow_loses_only_time(rubric, ideal):
    res = evaluate(rubric, F.success_log(slow=3.0))
    lo = lost(res, ideal)
    assert set(lo) <= {"M5", "M7"}, lo
    assert lo["M5"] == pytest.approx(3.0)


def test_no_return(rubric, ideal):
    res = evaluate(rubric, F.success_log(return_home=False))
    lo = lost(res, ideal)
    assert ev(res)["E9"] is None
    assert set(lo) - {"M2", "M7", "C4"} == {"M1", "M5", "M8"}, lo     # M2 / M7 / C4 scale with progress 8/9


def test_pot_pushed_loses_end_state(rubric, ideal):
    res = evaluate(rubric, F.success_log(pot_shift=0.05))
    lo = lost(res, ideal)
    assert set(lo) <= {"X6", "C4"}, lo
    assert lo["X6"] == pytest.approx(5 / 4)


def test_evaluates_fast(rubric):
    log = F.success_log(slow=8.0)                               # ~110 s episode
    t0 = time.time()
    evaluate(rubric, log)
    assert time.time() - t0 < 20


def test_set_down_touchdown_not_counted(rubric, ideal):
    """CHOICE 6: a set-down that touches the table 0.3 s before the can is still does not cost X2."""
    res = evaluate(rubric, F.success_log(early_touch=0.3))
    assert "X2" not in lost(res, ideal), lost(res, ideal)
