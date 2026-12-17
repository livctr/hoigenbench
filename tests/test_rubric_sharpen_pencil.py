"""sharpen_pencil rubric (ADL-097, DRAFT) on synthetic logs (tasks/sharpen_pencil/fakes.py): do-nothing ~0, scripted
success >= 95, the EXPLOITS table (one fake per event plus targeted manner failures that lose only their own item),
and speed. No simulator."""
import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("sharpen_pencil")


def _pts(res):
    return {it["id"]: it["points"] for it in res["items"]}


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=9,
                gated={"M3", "M7", "M8", "C2", "C3", "C4", "X4", "X5", "X6"}, progress={"M2", "M6", "C5"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_targeted_losses():
    ideal = _pts(T.ideal)
    for kw, item in (({"left_touches_pencil": True}, "C4"), ({"drop": True}, "X6"), ({"slow": 3.0}, "M4"),
                     ({"no_return_hands": True}, "M7")):
        res = _pts(evaluate(T.rubric, T.fakes.success_log(**kw)))
        assert res[item] < ideal[item] - 1e-6, (kw, item, res[item])


def test_net_rotation():
    """CHOICE SP-1: back-and-forth motion earns only its net forward turn (the first forward half-stroke)."""
    for turn in ("wiggle", "ratchet_unloaded", "ratchet_out"):
        res = _pts(evaluate(T.rubric, T.fakes.success_log(turn=turn)))
        assert res["X3"] <= 0.9, (turn, res["X3"])   # v5: N_FULL 6 -> 4 scales one half-stroke 0.6 -> 0.9 pts (~0.2 turn)
    res = _pts(evaluate(T.rubric, T.fakes.success_log(turn="stroked")))
    assert res["X3"] == pytest.approx(18.0)


def test_fast():
    T.fast()
