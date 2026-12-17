"""push_in_chair rubric on synthetic logs (tasks/produce_to_crisper/fakes.py, on the task's
real rest frame): structure, do-nothing ~0, scripted success >= 95, the EXPLOITS, slowness, speed. No simulator."""
import importlib.util
import time
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import check_expectations
from hoigenbench.tasks import load_task

TASK = "push_in_chair"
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
    assert [e.id for e in rubric.events] == [f"E{i}" for i in range(1, 7)]
    assert {i.id for i in rubric.items if i.multiplier == "progress"} == {"M2", "M6", "C4"}
    assert {i.id for i in rubric.items if i.gate} == {"M5", "C2", "C5", "X2", "X3", "X4", "X5"}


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


def test_manner_by_the_seat_or_a_foot(rubric, ideal):
    """Pushing by the seat (not the back) or with a foot keeps the outcome, loses manner items only."""
    lo = lost(evaluate(rubric, F.success_log(by_seat=True)), ideal)
    assert "C1" in lo and not {k for k in lo if k.startswith("X")}, lo
    lo = lost(evaluate(rubric, F.success_log(kick=True)), ideal)
    assert "C4" in lo and not {k for k in lo if k.startswith("X")}, lo


def test_shove_loses_force_only(rubric, ideal):
    lo = lost(evaluate(rubric, F.success_log(shove=True)), ideal)
    assert "C2" in lo and not {k for k in lo if k.startswith("X")}, lo


def test_partial_push_partial_credit(rubric, ideal):
    res = evaluate(rubric, F.success_log(push_m=0.22))      # seat front ends ~3 cm short of the edge
    assert pts(res)["X1"] == 0 and 0 < pts(res)["X3"] < 7


def test_slow_loses_only_time(rubric, ideal):
    res = evaluate(rubric, F.success_log(duration=60.0, slow=2.5))
    lo = lost(res, ideal)
    assert {k for k, v in lo.items() if v > 0} == {"M3"}, lo        # only time is lost (smoothness may improve)


def test_speed(rubric):
    log = F.success_log(duration=120.0)
    t0 = time.time()
    evaluate(rubric, log)
    assert time.time() - t0 < 20
