"""scrub_toilet (ADL-067) through the kit's standard tests: structure, do-nothing, the synthetic success and
every EXPLOITS fake (tasks/scrub_toilet/fakes.py). Fast: no simulator (the fakes start from the task's rest_log)."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("scrub_toilet")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=8,
                gated={"M5", "C4", "X5"}, progress={"M2", "M4", "C3"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    res = T.success(min_total=97.0)
    t = {e["id"]: e["t"] for e in res["events"]}
    order = [t[f"E{i}"] for i in range(1, 9)]
    assert order == sorted(order)


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast(duration_s=121.0)
