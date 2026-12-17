"""juice_straw rubric (ADL-032) on synthetic logs (tasks/juice_straw/fakes.py): do-nothing ~0, scripted success
>= 95, the EXPLOITS table (one fake per event, the recurring holes, targeted manner failures), and speed. No simulator."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("juice_straw")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=9,
                gated={"M3", "M7", "M8", "C2", "C3", "C4", "C6", "X4", "X5", "X6"}, progress={"M2", "M6", "C5"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()
