"""clean_mirror (ADL-063) through the kit's standard tests: structure, do-nothing, the synthetic success and every
EXPLOITS fake (tasks/clean_mirror/fakes.py), plus the wiping-pass proxy. No simulator: the fakes start from
source/rest_log."""
import importlib.util
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import TaskTests
from hoigenbench.tasks import load_task

T = TaskTests("clean_mirror")
_spec = importlib.util.spec_from_file_location(
    "cm_fakes", Path(__file__).resolve().parents[1] / "tasks" / "clean_mirror" / "fakes.py")
FK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FK)


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=10,
                gated={"M5", "M6", "M7", "C1", "C2", "C3", "C4", "C6", "X8", "X9"}, progress={"M2", "M4", "C5"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    res = T.success(min_total=97.0)
    t = {e["id"]: e["t"] for e in res["events"]}
    assert t["E1"] < t["E2"] < t["E4"] < t["E5"] < t["E6"] < t["E8"] < t["E9"] < t["E10"]
    assert t["E1"] < t["E3"] < t["E5"] and t["E6"] < t["E7"] < t["E9"]


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def _x5(res):
    return next(it for it in res["items"] if it["id"] == "X5")


def test_clean_proxy():
    """Three strokes per row cover 100 % twice; one stroke per row leaves the rows' unshared bands at one pass; a dry
    wipe earns half of the full coverage."""
    rub = load_task("clean_mirror").load_rubric()
    full = _x5(evaluate(rub, FK.success_log()))
    one = _x5(evaluate(rub, FK.success_log(wipe="one_pass")))
    dry = _x5(evaluate(rub, FK.success_log(spray=False)))
    assert full["evidence"]["wiped_twice_frac"] >= 0.9 and full["score"] == pytest.approx(1.0)
    assert one["evidence"]["wiped_twice_frac"] < 0.9
    assert dry["score"] == pytest.approx(0.5)


def test_fast():
    T.fast(duration_s=121.0)
