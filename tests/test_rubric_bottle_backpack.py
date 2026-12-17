"""bottle_backpack (ADL-089) through the kit's standard tests: structure, do-nothing, the synthetic success and every
EXPLOITS fake (tasks/bottle_backpack/fakes.py). No simulator: the fakes start from source/rest_log."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("bottle_backpack")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=8,
                gated={"M5", "M6", "C7", "X3", "X4", "X5", "X7"}, progress={"M2", "M4", "C3"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    res = T.success(min_total=97.0)
    t = {e["id"]: e["t"] for e in res["events"]}
    assert t["E1"] < t["E2"] < t["E4"] < t["E5"] < t["E6"] < t["E7"] < t["E8"]
    assert t["E3"] < t["E4"]


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast(duration_s=121.0)
