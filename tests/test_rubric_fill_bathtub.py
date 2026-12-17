"""fill_bathtub rubric (v2, 2026-11-22: standing, trip-lever drain) on synthetic
logs (tasks/fill_bathtub/fakes.py, built on the task's real rest frame): structure, do-nothing ~0, scripted success >= 95,
the EXPLOITS (each imitated event must not fire, its items score 0; manner fakes lose only their item), slowness, speed,
the v2 readings (the faucet angle past 180 deg, the trip lever's angle without its extra). No simulator."""
import importlib.util
import time
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import check_expectations
from hoigenbench.tasks import load_task

TASK = "fill_bathtub"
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
    assert {i.id for i in rubric.items if i.gate} == {"M5", "C3", "C5", "X3", "X4", "X5"}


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


def test_slow_loses_only_time(rubric, ideal):
    res = evaluate(rubric, F.success_log(slow=2.5))
    lo = lost(res, ideal)
    # only the active time is lost (the slowed fake's reach sits on the placeholder LDLJ limit: M6 may move)
    assert "M3" in lo and {k for k, v in lo.items() if v > 0} <= {"M3", "M6"}, lo


def test_faucet_first_loses_order_and_water(rubric, ideal):
    """The faucet turned on before the drain is closed: the first water drains away (plant model); M1 loses."""
    lo = lost(evaluate(rubric, F.success_log(faucet_first=True)), ideal)
    assert "M1" in lo, lo


def test_speed(rubric):
    log = F.success_log()
    t0 = time.time()
    evaluate(rubric, log)
    assert time.time() - t0 < 60          # a 12-minute log


def test_v2_faucet_past_180_reads_warm(ideal):
    """v2: the 270-deg Posi-Temp arc puts the warm band at 185-214 deg; the pose-derived angle must not fold back."""
    ev = {e["id"]: e.get("t") for e in ideal["events"]}
    assert ev["E3"] is not None
    x3 = next(i for i in ideal["items"] if i["id"] == "X3")
    assert x3["score"] > 0.99, x3["note"]


def test_v2_trip_lever_from_linkage_without_extra(rubric, ideal):
    """C1 reads extra/tub_trip_q; without it, the lever angle the linkage gives from the plunger's logged pose."""
    log = F.success_log()
    log.arrays.pop("extra/tub_trip_q", None)
    res = evaluate(rubric, log)
    c1 = next(i for i in res["items"] if i["id"] == "C1")
    assert c1["score"] == 1.0, c1["note"]


def test_v2_drain_reach_side_agnostic(ideal):
    """M4 follows the hand that first touches the drain control (the left one in the fake)."""
    m4 = next(i for i in ideal["items"] if i["id"] == "M4")
    assert "left hand" in m4["note"] and m4["score"] == 1.0, m4["note"]


def test_v2_trip_lever_seats_before_full_travel(rubric):
    """The plunger seats with the lever at ~75 % of its travel and the lever ends up 0.05 s later (as in a logged run): C1
    full; a lever that stops at 75 % (never flipped fully up) loses the travel half."""
    import numpy as np
    for end_frac, want in ((1.0, 1.0), (0.75, 0.5)):
        log = F.success_log()
        sq = np.asarray(log.arrays["extra/tub_stopper_q"]).ravel()
        k = int(np.flatnonzero(sq <= 0.001)[0])
        trav = 40 * np.pi / 180
        q = np.zeros(len(sq))
        q[k - 3:k] = np.linspace(0.2, 0.7, 3) * trav
        q[k] = 0.75 * trav
        q[k + 1:] = end_frac * trav
        q[k + 1:k + 3] = np.minimum(q[k + 1:k + 3], [0.85 * trav, 0.95 * trav])
        log.arrays["extra/tub_trip_q"] = q.reshape(np.asarray(log.arrays["extra/tub_trip_q"]).shape)
        c1 = next(i for i in evaluate(rubric, log)["items"] if i["id"] == "C1")
        assert abs(c1["score"] - want) < 1e-9, (end_frac, c1["note"])
