"""chip_bag_clip rubric (ADL-077, PENDING_PHYSICS) on fake logs: structure, do-nothing ~0, the scripted ideal >= 95, and
every EXPLOITS entry of tasks/chip_bag_clip/fakes.py (fakes must not fire the event they imitate and lose the item named
after it; manner failures lose only their own item). The bag is built (task v2): fakes.rest() is the real rest log
as is, the scripted vertices come from the same a4_bag builder (task v2 adds closed_on_nothing and
clip_resting_open_on_film to EXPLOITS). Fast: no simulator."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("chip_bag_clip")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=7,
                gated={"M7", "X5", "X6"}, progress={"M2", "M4", "C3"})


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
    """The real rest log's null run (task v2: the built bag, the clip at rest) must score ~0, not crash the rubric."""
    from hoigenbench.rubric import evaluate
    from hoigenbench.taskkit import fakes as F
    res = evaluate(T.rubric, F.null_log(F.rest_log("chip_bag_clip"), 10.0))
    assert res["total"] <= 2.0 and res["progress"] == 0
