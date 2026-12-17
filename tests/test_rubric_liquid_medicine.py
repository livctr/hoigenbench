"""liquid_medicine (ADL-059) through the kit's standard tests: structure, do-nothing, the synthetic success and every
EXPLOITS fake (tasks/liquid_medicine/fakes.py), plus the push-and-turn evidence. No simulator: the fakes start from
source/rest_log."""
import importlib.util
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import TaskTests
from hoigenbench.tasks import load_task

T = TaskTests("liquid_medicine")
_spec = importlib.util.spec_from_file_location(
    "lm_fakes", Path(__file__).resolve().parents[1] / "tasks" / "liquid_medicine" / "fakes.py")
FK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FK)


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=11,
                gated={"M5", "M6", "M7", "C1", "C3", "C5", "C6", "X6", "X8", "X9"}, progress={"M2", "M4", "C4"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    res = T.success(min_total=97.0)
    t = {e["id"]: e["t"] for e in res["events"]}
    assert t["E2"] < t["E3"] < t["E5"] < t["E6"] < t["E7"] < t["E8"] < t["E9"] < t["E10"] < t["E11"]
    assert t["E2"] < t["E4"]


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_dose_band():
    """The dose item ramps from +-10 % (full) to +-40 % (none) of the 10 mL line, counted in particles."""
    rub = load_task("liquid_medicine").load_rubric()
    got = {}
    for n in (36, 39, 46, 30, 21):
        res = evaluate(rub, FK.success_log(pour_frac=n / 150))
        got[n] = next(it for it in res["items"] if it["id"] == "X5")["score"]
    assert got[36] == pytest.approx(1.0) and got[39] == pytest.approx(1.0)   # 39 = 10.9 mL: inside +-10 %
    assert 0.0 < got[46] < 1.0 and 0.0 < got[30] < 1.0
    assert got[21] == pytest.approx(0.0)


def test_fast():
    T.fast(duration_s=121.0)
