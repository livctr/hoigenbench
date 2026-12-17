"""produce_to_crisper rubric on synthetic logs (tasks/produce_to_crisper/fakes.py, on the task's
real rest frame): structure, do-nothing ~0, scripted success >= 95, the EXPLOITS, slowness, speed. No simulator."""
import importlib.util
import time
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import check_expectations
from hoigenbench.tasks import load_task

TASK = "produce_to_crisper"
_spec = importlib.util.spec_from_file_location(f"{TASK}_fakes", Path(__file__).parents[1] / "tasks" / TASK / "fakes.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)


@pytest.fixture(scope="module")
def rubric():
    return load_task(TASK).load_rubric()


@pytest.fixture(scope="module")
def ideal(rubric):
    return evaluate(rubric, F.success_log())


def pts(res):
    return {it["id"]: it["points"] for it in res["items"]}


def lost(res, ref):
    a, b = pts(res), pts(ref)
    return {k: round(b[k] - a[k], 3) for k in a if abs(b[k] - a[k]) > 1e-6}


def test_structure(rubric):
    assert sum(i.pts for i in rubric.items) == 100
    assert rubric.max_by_category() == {"motion": 25, "contact": 30, "manipulation": 45}
    assert [e.id for e in rubric.events] == [f"E{i}" for i in range(1, 8)]
    assert {i.id for i in rubric.items if i.multiplier == "progress"} == {"M2", "M6", "C5"}
    assert {i.id for i in rubric.items if i.gate} == {"M5", "C2", "C4", "C6", "X4", "X5", "X6"}   # X4 E3, X5 E1+E3


def test_do_nothing(rubric):
    res = evaluate(rubric, F.null_log())
    assert res["total"] <= 2 and res["progress"] == 0


def test_success(ideal):
    assert ideal["total"] >= 95, [(i["id"], i["points"], i["note"]) for i in ideal["items"] if i["score"] < 1]
    assert ideal["progress"] == 1.0 and all(it["note"] for it in ideal["items"])


@pytest.mark.parametrize("name", sorted(F.EXPLOITS))
def test_exploits(rubric, ideal, name):
    spec = F.EXPLOITS[name]
    why = check_expectations(evaluate(rubric, F.success_log(**spec.get("kw", {}))), spec, ideal)
    assert not why, (name, why)


def test_item_left_out_costs_a_third_of_x3(rubric, ideal):
    res = evaluate(rubric, F.success_log(skip=("apple2",)))
    assert abs(pts(res)["X3"] - 10.0) < 1e-6


def test_slow_loses_only_time(rubric, ideal):
    res = evaluate(rubric, F.success_log(duration=120.0, slow=2.5))
    lo = lost(res, ideal)
    assert {k for k, v in lo.items() if v > 0} == {"M3"}, lo        # only time is lost (smoothness may improve)


def test_speed(rubric):
    log = F.success_log(duration=120.0)
    t0 = time.time()
    evaluate(rubric, log)
    assert time.time() - t0 < 20


def test_lettuce_between_two_hands_counts(rubric, ideal):
    """CHOICE 9: the 152 mm head held between the two hands is a transfer; under one palm it is not."""
    two = evaluate(rubric, F.success_log(lettuce_hands="two"))
    assert abs(pts(two)["C1"] - pts(ideal)["C1"]) < 1e-6 and abs(pts(two)["X3"] - pts(ideal)["X3"]) < 1e-6
    one = evaluate(rubric, F.success_log(lettuce_hands="one"))
    assert abs(pts(one)["C1"] - pts(ideal)["C1"] * 2 / 3) < 1e-6
