"""wring_sponge rubric (ADL-064, DRAFT) on fake logs: structure, do-nothing ~0, the scripted ideal >= 95, and every
EXPLOITS entry of tasks/wring_sponge/fakes.py (fakes must not fire the event they imitate and lose the item named after
it; manner failures lose only their own item). Fast: no simulator."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("wring_sponge")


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
