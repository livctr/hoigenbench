"""open_envelope rubric (ADL-022; pending_physics) on synthetic logs (tasks/unwrap_bandage/fakes.py): do-nothing ~0,
scripted success >= 95, the EXPLOITS table (the recurring holes, targeted manner failures), and speed. No simulator."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("unwrap_bandage")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=7,
                gated={"M6", "M7", "C1", "C2", "C3", "C5", "X5", "X6"}, progress={"M2", "M5", "C4"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()
