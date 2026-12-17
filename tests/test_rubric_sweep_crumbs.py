"""sweep_crumbs (ADL-062) through the kit's standard tests: structure, do-nothing, the synthetic success and every
EXPLOITS fake (tasks/sweep_crumbs/fakes.py). No simulator: the fakes start from source/rest_log (with the crumbs'
particle positions)."""
import importlib.util
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import TaskTests
from hoigenbench.tasks import load_task

T = TaskTests("sweep_crumbs")
_spec = importlib.util.spec_from_file_location(
    "sc_fakes", Path(__file__).resolve().parents[1] / "tasks" / "sweep_crumbs" / "fakes.py")
FK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FK)


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=8,
                gated={"M5", "M6", "M8", "C1", "C2", "C3", "C4", "C6", "X3", "X5", "X6"}, progress={"M2", "M4", "C5"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    res = T.success(min_total=97.0)
    t = {e["id"]: e["t"] for e in res["events"]}
    assert t["E2"] < t["E3"] < t["E4"] < t["E5"] < t["E6"] < t["E7"] < t["E8"] and t["E1"] < t["E3"]


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_partial_sweep():
    """One stroke moves a third of the crumbs: X3 and X4 pay that share."""
    rub = load_task("sweep_crumbs").load_rubric()
    res = evaluate(rub, FK.success_log(strokes=1))
    it = {i["id"]: i for i in res["items"]}
    assert 0.2 < it["X4"]["score"] < 0.5 and 0.2 < it["X3"]["score"] < 0.5


def test_fast():
    T.fast(duration_s=76.0)
