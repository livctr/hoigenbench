"""refill_soap rubric (DRAFT) on fake logs (tasks/refill_soap/fakes.py, taskkit FakeLog on the real rest
frame): structure, do-nothing, the scripted ideal (door, two threads, pour, re-screw, return, close), the exploit fakes,
speed."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("refill_soap")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=12)


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()
