"""milk_to_fridge rubric on synthetic logs (tasks/milk_to_fridge/fakes.py, built on the task's
real rest frame): structure, do-nothing ~0, scripted success >= 95, the EXPLOITS (each imitated event must not fire,
its items score 0, manner fakes lose only their item), slowness and speed. Fast: no simulator."""
import importlib.util
import time
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import check_expectations
from hoigenbench.tasks import load_task

TASK = "milk_to_fridge"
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
    assert {i.id for i in rubric.items if i.gate} == {"M5", "C2", "C4", "C6", "X4", "X5", "X6"}


def test_do_nothing(rubric):
    res = evaluate(rubric, F.null_log())
    assert res["total"] <= 2 and res["progress"] == 0


def test_success(ideal):
    assert ideal["total"] >= 95, [(i["id"], i["points"], i["note"]) for i in ideal["items"] if i["score"] < 1]
    assert ideal["progress"] == 1.0
    assert all(it["note"] for it in ideal["items"])
    t = {e["id"]: e["t"] for e in ideal["events"]}
    assert t["E1"] < t["E4"] < t["E5"] < t["E6"] < t["E7"] and t["E2"] < t["E3"] < t["E4"]


@pytest.mark.parametrize("name", sorted(F.EXPLOITS))
def test_exploits(rubric, ideal, name):
    spec = F.EXPLOITS[name]
    res = evaluate(rubric, F.success_log(**spec.get("kw", {})))
    why = check_expectations(res, spec, ideal)
    assert not why, (name, why)


def test_perched_on_the_lip_is_not_on_the_shelf(rubric, ideal):
    """A carton let go on the bin's lip, its base centre inside the bin's box, is
    not "on a door shelf"; the same carton on the bin's floor is (also when it leans 10 deg on the door)."""
    res = evaluate(rubric, F.success_log(perched=True))
    ev = {e["id"]: e["frame"] for e in res["events"]}
    assert ev["E3"] is not None and ev["E4"] is None and ev["E5"] is None and ev["E6"] is None, ev
    assert pts(res)["X2"] == 0 and pts(res)["X3"] == 0
    assert pts(ideal)["X2"] == 8 and pts(ideal)["X3"] == 12
    x3 = next(i for i in ideal["items"] if i["id"] == "X3")
    assert x3["evidence"]["checks"]["standing on the bin's floor (last 0.3 s)"] is True
    lean = evaluate(rubric, F.success_log(lean_deg=10.0))
    assert pts(lean)["X2"] == 8 and pts(lean)["X3"] == 12, [(i["id"], i["note"]) for i in lean["items"]]


def test_slow_loses_only_time(rubric, ideal):
    res = evaluate(rubric, F.success_log(duration=80.0, slow=2.5))
    lo = lost(res, ideal)
    assert {k for k, v in lo.items() if v > 0} == {"M3"}, lo        # only time is lost (smoothness may improve)


def test_no_return(rubric, ideal):
    lo = lost(evaluate(rubric, F.success_log(no_return=True)), ideal)
    assert "M5" in lo and not {k for k in lo if k.startswith(("X", "C"))} - {"C5"}, lo


def test_speed(rubric):
    log = F.success_log(duration=120.0)
    t0 = time.time()
    evaluate(rubric, log)
    assert time.time() - t0 < 20
