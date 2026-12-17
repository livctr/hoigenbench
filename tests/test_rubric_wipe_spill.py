"""wipe_spill rubric (ADL-015, DRAFT) on synthetic logs (tasks/wipe_spill/fakes.py): do-nothing ~0, scripted success
>= 95, the EXPLOITS table, targeted losses and speed. No simulator."""
import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("wipe_spill")


def _pts(res):
    return {it["id"]: it["points"] for it in res["items"]}


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=9,
                gated={"M3", "M7", "M8", "C1", "C2", "C3", "C4", "X4", "X5", "X6"}, progress={"M2", "M6", "C5"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_targeted_losses():
    ideal = _pts(T.ideal)
    for kw, item in (({"slow": 2.5}, "M4"), ({"no_return": True}, "M7"), ({"sweeps_per_row": 1}, "X3"),
                     ({"towel_force": 40.0}, "C3")):
        res = _pts(evaluate(T.rubric, T.fakes.success_log(**kw)))
        assert res[item] < ideal[item] - 1e-6, (kw, item, res[item])


def test_fast():
    T.fast()
