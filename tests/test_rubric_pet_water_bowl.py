"""pet_water_bowl (ADL-090) through the kit's standard tests: structure, do-nothing, the synthetic success and every
EXPLOITS fake (tasks/pet_water_bowl/fakes.py). No simulator: the fakes start from source/rest_log."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("pet_water_bowl")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=10,
                gated={"M6", "C1", "C6", "X2", "X4", "X5", "X6", "X7"}, progress={"M2", "M4", "C3"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    res = T.success(min_total=97.0)
    t = {e["id"]: e["t"] for e in res["events"]}
    assert t["E2"] < t["E3"] < t["E4"] < t["E6"] < t["E7"] < t["E8"] < t["E9"] < t["E10"]
    assert t["E5"] < t["E6"]


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast(duration_s=121.0)
