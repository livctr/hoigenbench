"""open_sliding_door rubric on synthetic logs (tasks/open_sliding_door/fakes.py, on the task's
real rest frame): structure, do-nothing ~0, scripted success >= 95, the EXPLOITS, slowness, speed. No simulator."""
import importlib.util
import time
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import check_expectations
from hoigenbench.tasks import load_task

TASK = "open_sliding_door"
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
    assert {i.id for i in rubric.items if i.multiplier == "progress"} == {"M2", "M6", "C5"}
    assert {i.id for i in rubric.items if i.gate} == {"M5", "C2", "C4", "X3", "X4", "X5"}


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


def test_manner_other_links_keep_the_outcome(rubric, ideal):
    """CHOICE 2: the latch flipped by the left hand or the forearm still unlocks; only manner items pay."""
    for kw in ({"left_latch": True}, {"elbow_latch": True}, {"pull_panel": True}):
        lo = lost(evaluate(rubric, F.success_log(**kw)), ideal)
        assert not {k for k in lo if k.startswith("X")}, (kw, lo)


def test_shove_loses_force_and_speed(rubric, ideal):
    lo = lost(evaluate(rubric, F.success_log(shove=True)), ideal)
    assert {"C4", "X4"} <= set(lo) and "X2" not in lo, lo


def test_slow_loses_only_time(rubric, ideal):
    res = evaluate(rubric, F.success_log(duration=60.0, slow=2.5))
    lo = lost(res, ideal)
    assert {k for k, v in lo.items() if v > 0} == {"M3"}, lo        # only time is lost (smoothness may improve)


def test_speed(rubric):
    log = F.success_log(duration=120.0)
    t0 = time.time()
    evaluate(rubric, log)
    assert time.time() - t0 < 20
