"""set_place_setting rubric (DRAFT) on synthetic logs: do-nothing ~0, scripted ideal >= 95, and the fakes of
tasks/set_place_setting/fakes.py EXPLOITS (docs/AUTHORING.md section 9). Fast: no simulator."""
import importlib.util
import time
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.tasks import load_task

_F = Path(__file__).resolve().parents[1] / "tasks" / "set_place_setting" / "fakes.py"
_spec = importlib.util.spec_from_file_location("set_place_setting_fakes", _F)
fakes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fakes)


@pytest.fixture(scope="module")
def rubric():
    return load_task("set_place_setting").load_rubric()


@pytest.fixture(scope="module")
def ideal(rubric):
    return evaluate(rubric, fakes.success_log())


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
    assert [e.id for e in rubric.events] == [f"E{i}" for i in range(1, 11)]
    assert [i.id for i in rubric.items] == [f"M{i}" for i in range(1, 8)] + [f"C{i}" for i in range(1, 6)] + \
        [f"X{i}" for i in range(1, 7)]
    assert {i.id for i in rubric.items if i.multiplier == "progress"} == {"M2", "M6", "C5"}
    assert {i.id for i in rubric.items if i.gate} == {"M7", "X1", "X2", "X3", "X4", "X5", "X6"}


def test_do_nothing_scores_about_zero(rubric):
    res = evaluate(rubric, fakes.null_log())
    assert res["total"] <= 2, [(i["id"], i["points"]) for i in res["items"] if i["points"]]
    assert res["progress"] == 0


def test_ideal_scores_high(ideal):
    assert ideal["total"] >= 95, [(i["id"], i["points"], i["note"]) for i in ideal["items"] if i["score"] < 1]
    assert ideal["progress"] == 1.0
    for it in ideal["items"]:
        assert it["note"], it["id"]


def test_ideal_event_order(ideal):
    t = {e["id"]: e["t"] for e in ideal["events"]}
    order = [t[f"E{i}"] for i in range(1, 11)]
    assert order == sorted(order)


def test_left_hand_may_do_the_left_side(rubric, ideal):
    """Either hand may move a piece (CHOICE 1): the left hand laying the napkin and the fork costs nothing."""
    res = evaluate(rubric, fakes.success_log(hands={"napkin": "L", "fork": "L"}))
    assert res["total"] >= ideal["total"] - 1.0, lost(res, ideal)


def test_other_orders_allowed(rubric, ideal):
    """Knife first, then napkin, fork, plate: allowed (only napkin before fork, pieces off before the plate)."""
    res = evaluate(rubric, fakes.success_log(order=("knife", "napkin", "fork", "plate")))
    assert item(res, "M1")["score"] == pytest.approx(1.0)
    assert res["total"] >= ideal["total"] - 1.0, lost(res, ideal)


def test_fork_before_napkin_breaks_order(rubric):
    res = evaluate(rubric, fakes.success_log(order=("fork", "napkin", "knife", "plate")))
    assert item(res, "M1")["score"] < 1.0


@pytest.mark.parametrize("name", list(fakes.EXPLOITS))
def test_exploits(rubric, ideal, name):
    kw, exp = fakes.EXPLOITS[name]
    res = evaluate(rubric, fakes.success_log(**kw))
    e = ev(res)
    lo = lost(res, ideal)
    for eid in exp.get("events_none", []):
        assert e[eid] is None, (name, eid)
    for iid in exp.get("zero", []):
        it = item(res, iid)
        assert it["points"] == 0 or it.get("gated"), (name, iid, it["note"])
    if "lost" in exp:
        assert set(lo) == set(exp["lost"]), (name, lo, [item(res, k)["note"] for k in lo])
        for k, v in exp["lost"].items():
            assert lo[k] == pytest.approx(v, abs=0.05), (name, k, lo[k], item(res, k)["note"])
    for iid in exp.get("lost_includes", []):
        assert iid in lo, (name, iid, lo)
    if "max_total" in exp:
        assert res["total"] <= exp["max_total"], (name, res["total"], lo)


def test_two_minute_log_is_fast(rubric):
    log = fakes.success_log(duration_s=121.0)
    t0 = time.time()
    evaluate(rubric, log)
    assert time.time() - t0 < 20.0
