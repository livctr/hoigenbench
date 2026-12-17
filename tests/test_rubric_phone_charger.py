"""phone_charger rubric (PENDING_PHYSICS) on fake logs (tasks/phone_charger/fakes.py, taskkit FakeLog on the real rest
frame): structure, do-nothing, the scripted ideal (steady, pinch, align, insert, release; the plug grafted), the exploit fakes,
speed."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("phone_charger")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=7)


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()
