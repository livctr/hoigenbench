"""rice_to_pot (ADL-051) through the kit's standard tests: structure, do-nothing, the synthetic success and every
EXPLOITS fake (tasks/rice_to_pot/fakes.py), plus the amount ramp. No simulator: the fakes start from source/rest_log."""
import importlib.util
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import TaskTests
from hoigenbench.tasks import load_task

T = TaskTests("rice_to_pot")
_spec = importlib.util.spec_from_file_location(
    "rtp_fakes", Path(__file__).resolve().parents[1] / "tasks" / "rice_to_pot" / "fakes.py")
FK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FK)


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=10,
                gated={"M5", "M6", "C1", "C2", "C4", "C5", "X5"}, progress={"M2", "M4", "C3"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    res = T.success(min_total=97.0)
    t = {e["id"]: e["t"] for e in res["events"]}
    assert t["E1"] <= t["E2"] < t["E3"] < t["E4"] < t["E5"] < t["E6"] < t["E7"] < t["E8"] < t["E9"] < t["E10"]


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_amount_ramp():
    """X4: full within +-10 % of a level cup, partial to +-35 %, 0 beyond (counted in particles in the pot)."""
    rub = load_task("rice_to_pot").load_rubric()
    L = FK.LEVEL_N
    got = {}
    for frac in (1.0, 0.92, 0.75, 0.6):
        res = evaluate(rub, FK.success_log(n_pour=int(frac * L)))
        got[frac] = next(it for it in res["items"] if it["id"] == "X4")["score"]
    assert got[1.0] == pytest.approx(1.0) and got[0.92] == pytest.approx(1.0)
    assert 0.0 < got[0.75] < 1.0
    assert got[0.6] == pytest.approx(0.0)


def test_fast():
    T.fast(duration_s=61.0)
