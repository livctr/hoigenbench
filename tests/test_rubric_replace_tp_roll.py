"""replace_tp_roll rubric (DRAFT) on fake logs (tasks/replace_tp_roll/fakes.py, taskkit FakeLog on the real rest
frame): structure, do-nothing, the scripted ideal against the spindle, tube and roll checks, the exploit fakes, speed."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("replace_tp_roll")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=4)   # v6: upright post, 4 events


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()
