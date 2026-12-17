"""lamp_bulb rubric (task pending_physics) on fake logs (tasks/lamp_bulb/fakes.py, taskkit FakeLog on the real
rest frame): structure, do-nothing, the scripted ideal against the planned thread signals, the exploit fakes, speed."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("lamp_bulb")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=8)   # v3: E2 / E3 / E10 retired


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()
