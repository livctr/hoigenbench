"""dry_pot_towel rubric (ADL-057, draft since 2026-11-15) on fake logs: structure, do-nothing ~0 (on the fakes'
null log and on the raw 4.0.1 rest log with the real towel on its bar), the scripted ideal >= 95, and every EXPLOITS entry of
tasks/dry_pot_towel/fakes.py (fakes must not fire the event they imitate and lose the item named after it; manner
failures lose only their own item). Fast: no simulator."""
import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit import fakes as F
from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("dry_pot_towel")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=8,
                gated={"M5", "M7", "C1", "C2", "C3", "C5", "C6", "X3", "X4", "X5", "X6"}, progress={"M2", "M4", "C4"})


def test_do_nothing():
    T.do_nothing()


def test_do_nothing_raw_rest_log():
    res = evaluate(T.rubric, F.null_log(F.rest_log("dry_pot_towel"), 60.0))
    assert res["total"] <= 2.0 and res["progress"] == 0


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()
