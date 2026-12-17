"""make_toast rubric (ADL-008, PENDING_PHYSICS) on fake logs: structure, do-nothing ~0, the scripted ideal >= 95, and
every EXPLOITS entry of tasks/make_toast/fakes.py (fakes must not fire the event they imitate and lose the item named
after it; manner failures lose only their own item). The bread bag is the planned a4_bag envelope grafted onto the real 3.14 rest
frame (fakes.rest()). Fast: no simulator."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("make_toast")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=5,   # v2: E1, E4, E5, E6, E8
                gated={"M7", "X7"}, progress={"M2", "M4", "C3"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()


def test_real_rest_without_bag_scores_zero():
    """v2: the real null run (no bag since v2) scores <= 2 and makes no progress."""
    from hoigenbench.rubric import evaluate
    from hoigenbench.taskkit import fakes as F
    res = evaluate(T.rubric, F.null_log(F.rest_log("make_toast"), 10.0))
    assert res["total"] <= 2.0 and res["progress"] == 0



def test_latch_needs_the_lever_pose():
    """CHOICE 2: the success log with its logged lever travel shifted 2 cm off the carriage's pose (a tampered or
    broken log) earns no latch (E6)."""
    import numpy as np

    from hoigenbench.rubric import evaluate
    log = T.fakes.success_log()
    log.arrays["extra/toaster_lever_q"] = np.asarray(log.arrays["extra/toaster_lever_q"]) + 0.02
    res = evaluate(T.rubric, log)
    assert {e["id"]: e["frame"] for e in res["events"]}["E6"] is None
