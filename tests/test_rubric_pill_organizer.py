"""pill_organizer (ADL-014) through the kit's standard tests: structure, do-nothing, the synthetic success and every
EXPLOITS fake (tasks/pill_organizer/fakes.py), plus the one-tablet count. No simulator: the fakes start from
source/rest_log."""
import importlib.util
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import TaskTests
from hoigenbench.tasks import load_task

T = TaskTests("pill_organizer")
_spec = importlib.util.spec_from_file_location(
    "po_fakes", Path(__file__).resolve().parents[1] / "tasks" / "pill_organizer" / "fakes.py")
FK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FK)


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=8,
                gated={"M5", "M6", "C2", "C4", "C5", "C6", "X4", "X5", "X6", "X7", "X8"}, progress={"M2", "M4", "C3"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    res = T.success(min_total=97.0)
    t = {e["id"]: e["t"] for e in res["events"]}
    assert t["E1"] < t["E2"] < t["E3"] < t["E5"] < t["E6"] < t["E8"]
    assert t["E4"] < t["E5"] and t["E3"] < t["E7"] < t["E8"]


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_one_tablet_count():
    """X4: one tablet full credit, two 0.3, three 0 (reading 3)."""
    rub = load_task("pill_organizer").load_rubric()
    got = {}
    for n in (1, 2, 3):
        res = evaluate(rub, FK.success_log(n_drop=n))
        got[n] = next(it for it in res["items"] if it["id"] == "X4")["score"]
    assert got[1] == pytest.approx(1.0) and got[2] == pytest.approx(0.3) and got[3] == pytest.approx(0.0)


def test_fast():
    T.fast(duration_s=121.0)
