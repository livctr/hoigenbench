"""hair_dryer (ADL-039) rubric tests on fake logs (no simulator): docs/AUTHORING.md section 9."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("hair_dryer")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=8,
                gated={"M6", "X5"}, progress={"M2", "M5", "C3"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()
