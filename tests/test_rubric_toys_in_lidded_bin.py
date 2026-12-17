"""toys_in_lidded_bin rubric (DRAFT) on synthetic logs: do-nothing ~0, scripted ideal >= 95, and the fakes of
tasks/toys_in_lidded_bin/fakes.py EXPLOITS (docs/AUTHORING.md section 9). Fast: no simulator."""
import importlib.util
import time
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.tasks import load_task

_F = Path(__file__).resolve().parents[1] / "tasks" / "toys_in_lidded_bin" / "fakes.py"
_spec = importlib.util.spec_from_file_location("toys_in_lidded_bin_fakes", _F)
fakes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fakes)


@pytest.fixture(scope="module")
def rubric():
    return load_task("toys_in_lidded_bin").load_rubric()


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
    assert [i.id for i in rubric.items] == [f"M{i}" for i in range(1, 8)] + [f"C{i}" for i in range(1, 7)] + \
        [f"X{i}" for i in range(1, 7)]
    assert {i.id for i in rubric.items if i.multiplier == "progress"} == {"M2", "M6", "C6"}
    assert {i.id for i in rubric.items if i.gate} == {"M7", "X2", "X3", "X4", "X5", "X6"}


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


def test_right_hand_does_everything(rubric, ideal):
    res = evaluate(rubric, fakes.success_log(hands={"plush": "R", "block_a": "R"}))
    assert res["total"] >= ideal["total"] - 1.0, lost(res, ideal)


def test_toys_in_any_order(rubric, ideal):
    res = evaluate(rubric, fakes.success_log(order=("block_b", "plush", "block_a")))
    assert res["total"] >= ideal["total"] - 1.0, lost(res, ideal)


def test_lid_fully_open_is_fine(rubric, ideal):
    res = evaluate(rubric, fakes.success_log(lid_open_deg=94.0))
    assert res["total"] >= ideal["total"] - 1.0, lost(res, ideal)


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


def _relabel_after(log, ent, f0, new_link="LeftForeArm", tap=None):
    """Review probes: hand-toy_box contact records from frame f0 on become the left forearm's (a forearm close); with tap =
    (frame, n) a hand record of n frames is kept just before f0 (a tap, then the forearm)."""
    import copy
    import numpy as np
    from hoigenbench.rubric.anatomy import SOMA
    lg = copy.deepcopy(log)
    E = list(lg.meta["entity_names"])
    hands = {E.index(l) for s in ("R", "L") for l in SOMA.hand(s).links if l in E}
    fa = SOMA.hand("L").forearm
    ie, il = E.index(ent), E.index(fa)
    A = lg.arrays
    a, b, fr = A["contact_a"].astype(int), A["contact_b"].astype(int), A["contact_frame"].astype(int)
    m = (fr >= f0) & (((a == ie) & np.isin(b, list(hands))) | ((b == ie) & np.isin(a, list(hands))))
    a2, b2 = a.copy(), b.copy()
    a2[m & (a != ie)] = il
    b2[m & (b != ie)] = il
    A["contact_a"], A["contact_b"] = a2.astype(A["contact_a"].dtype), b2.astype(A["contact_b"].dtype)
    return lg


def test_choice5_forearm_close_keeps_the_chain(rubric, ideal):
    """CHOICE 5 (a review finding): the door / lid shut by the forearm (no hand) still fires E9; only manner items
    (allowed contacts, which link) may be lost."""
    e = ev(ideal)["E9"]
    f0 = int(e) - 90                                  # the closing sweep: from 1.5 s before the latch / shut
    lg = _relabel_after(fakes.success_log(), "toy_box", f0)
    res = evaluate(rubric, lg)
    assert ev(res)["E9"] is not None, lost(res, ideal)
    assert res["total"] >= ideal["total"] - 8.0, lost(res, ideal)
