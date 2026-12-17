"""open_lever_door rubric on synthetic logs (tasks/open_lever_door/fakes.py): structure,
do-nothing ~0, scripted success >= 95, one fake per event (the imitated event must not fire, the named item scores
0), targeted manner failures lose only their own items. Fast: no simulator."""
import importlib.util
import time
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.tasks import load_task

TASK = "open_lever_door"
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


PROG = {"M2", "M6", "C5"}       # progress-multiplied hygiene items shrink with any missed event (by design)


def lost_np(res, ref):
    return {k: v for k, v in lost(res, ref).items() if k not in PROG}


def ev(res):
    return {e["id"]: e["frame"] for e in res["events"]}


def test_structure(rubric):
    assert sum(i.pts for i in rubric.items) == 100
    assert rubric.max_by_category() == {"motion": 25, "contact": 30, "manipulation": 45}
    assert [e.id for e in rubric.events] == [f"E{i}" for i in range(1, 8)]
    assert {i.id for i in rubric.items if i.multiplier == "progress"} == {"M2", "M6", "C5"}
    assert {i.id for i in rubric.items if i.gate} == {"M5", "C2", "C4", "C6", "X3", "X4", "X5"}


def test_do_nothing(rubric):
    res = evaluate(rubric, F.null_log())
    assert res["total"] <= 2, [(i["id"], i["points"]) for i in res["items"] if i["points"]]
    assert res["progress"] == 0


def test_success(ideal):
    assert ideal["total"] >= 95, [(i["id"], i["points"], i["note"]) for i in ideal["items"] if i["score"] < 1]
    assert ideal["progress"] == 1.0
    for it in ideal["items"]:
        assert it["note"], it["id"]
    t = {e["id"]: e["t"] for e in ideal["events"]}
    assert t["E1"] < t["E2"] < t["E3"] < t["E4"] < t["E6"] < t["E7"] and t["E3"] < t["E5"]


@pytest.mark.parametrize("name", sorted(F.EXPLOITS))
def test_exploits(rubric, name):
    spec = F.EXPLOITS[name]
    kw, no_fire, zero = spec.get("kw", {}), spec.get("no_events", []), spec.get("zero", [])
    res = evaluate(rubric, F.success_log(**kw))
    e = ev(res)
    for x in no_fire:
        assert e[x] is None, (name, x, e)
    p = pts(res)
    for x in zero:
        assert p[x] == 0, (name, x, p[x])


def test_door_opened_without_the_lever_earns_nothing_of_the_outcome(rubric, ideal):
    res = evaluate(rubric, F.success_log(no_lever=True))
    assert res["total"] < 30, lost(res, ideal)


def test_manner_elbow_on_the_lever_keeps_the_outcome(rubric, ideal):
    """CHOICE 2: an elbow on the lever still opens the door; only the manner items pay."""
    res = evaluate(rubric, F.success_log(elbow=True))
    assert pts(res)["X1"] == pts(ideal)["X1"] and pts(res)["X2"] == pts(ideal)["X2"]
    assert not {k for k in lost(res, ideal) if k.startswith("X")}, lost(res, ideal)
    assert "C1" in lost(res, ideal)


def test_manner_left_hand(rubric, ideal):
    res = evaluate(rubric, F.success_log(left_hand=True))
    assert pts(res)["X2"] == pts(ideal)["X2"]
    assert "C1" in lost(res, ideal)


def test_manner_shoulder_push(rubric, ideal):
    res = evaluate(rubric, F.success_log(shoulder_push=True))
    # CHOICE 5: C4 sums the chest's push and the hand's press on the lever as one NET force (32 N here, 0.14 pt)
    assert set(lost(res, ideal)) <= {"C3", "C4", "C5"} and "C3" in lost(res, ideal)


def test_manner_slam(rubric, ideal):
    res = evaluate(rubric, F.success_log(slam=True))
    lo = lost(res, ideal)
    assert {"C4", "X4"} <= set(lo) and pts(res)["X2"] == pts(ideal)["X2"], lo


def test_bracing_on_the_frame(rubric, ideal):
    assert set(lost(evaluate(rubric, F.success_log(brace_wall=True)), ideal)) == {"C5"}


def test_slow_loses_only_time(rubric, ideal):
    res = evaluate(rubric, F.success_log(duration=40.0, slow=3.0))
    assert set(lost(res, ideal)) <= {"M3"} and "M3" in lost(res, ideal)


def test_no_return(rubric, ideal):
    lo = lost_np(evaluate(rubric, F.success_log(no_return=True)), ideal)
    assert set(lo) <= {"M1", "M5"} and "M5" in lo


def test_lever_not_far_enough(rubric):
    """Pressed only 20 deg (< the 27 deg release): no unlatch, no outcome."""
    res = evaluate(rubric, F.success_log(lever_deg=20.0))
    assert ev(res)["E2"] is None and ev(res)["E3"] is None and pts(res)["X2"] == 0


def test_second_push_from_a_stall(rubric):
    """The door stalls at 50 deg and a later shove opens it: E4 still needs the body contact before 45 deg (it had
    it), X5 (one continuous push) is lost."""
    res = evaluate(rubric, F.success_log(second_push=True))
    assert pts(res)["X5"] == 0


def test_speed(rubric):
    log = F.success_log(duration=120.0)
    t0 = time.time()
    evaluate(rubric, log)
    assert time.time() - t0 < 20
