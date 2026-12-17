"""toothpaste_brush rubric (ADL-003; pending_physics) on synthetic logs (tasks/toothpaste_brush/fakes.py): do-nothing
~0, scripted success >= 95, the EXPLOITS table, and speed. No simulator."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("toothpaste_brush")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=6,
                gated={"M5", "C1", "C2", "C3", "X4"}, progress={"M2", "M4", "C4"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()
