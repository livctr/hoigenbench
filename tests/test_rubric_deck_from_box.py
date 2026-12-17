"""deck_from_box rubric (DRAFT) on fake logs (tasks/deck_from_box/fakes.py, taskkit FakeLog on the real
rest frame): structure, do-nothing, the scripted ideal against the tuck box checks, the exploit fakes, speed."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("deck_from_box")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=6)


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()
