"""split_pill rubric (ADL-061, PENDING_PHYSICS) on synthetic logs (tasks/split_pill/fakes.py): do-nothing ~0,
scripted success >= 95, the EXPLOITS table (one fake per event plus targeted manner failures), and speed. No simulator.
The split itself is written against the planned breakaway law (source/feasibility.md section 4)."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("split_pill")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=8,
                gated={"M3", "M7", "M8", "C2", "C3", "C4", "C6", "X5"}, progress={"M2", "M6", "C5"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()
