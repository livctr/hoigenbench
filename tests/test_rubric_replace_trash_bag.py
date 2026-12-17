"""replace_trash_bag rubric (ADL-016, PENDING_PHYSICS) on fake logs: structure, do-nothing ~0, the scripted ideal >= 95, and
every EXPLOITS entry of tasks/replace_trash_bag/fakes.py (fakes must not fire the event they imitate and lose the item named
after it; manner failures lose only their own item). The two bags are the planned a4_bag open_box grafted onto the real 3.14 rest
frame (fakes.rest()). Fast: no simulator."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("replace_trash_bag")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=9,
                gated={"M7", "M8", "X8"}, progress={"M2", "M3", "M5", "C3", "C7"})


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
    """The real 3.14 null run has no bags (pending): every bag item must fail cleanly, not crash the rubric."""
    from hoigenbench.rubric import evaluate
    from hoigenbench.taskkit import fakes as F
    res = evaluate(T.rubric, F.null_log(F.rest_log("replace_trash_bag"), 10.0))
    assert res["total"] <= 2.0 and res["progress"] == 0
