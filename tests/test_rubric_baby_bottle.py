"""baby_bottle (ADL-027) through the kit's standard tests: structure, do-nothing, the synthetic success and every
EXPLOITS fake (tasks/baby_bottle/fakes.py). No simulator: the fakes start from tasks/baby_bottle/source/rest_log."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("baby_bottle")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=8,
                gated={"M6", "M7", "M8", "C6", "X5"}, progress={"M2", "M4", "C3"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    res = T.success(min_total=97.0)
    t = {e["id"]: e["t"] for e in res["events"]}
    assert [t[f"E{i}"] for i in range(2, 9)] == sorted(t[f"E{i}"] for i in range(2, 9))


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast(duration_s=121.0)
