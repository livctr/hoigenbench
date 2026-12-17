"""The template task (tasks/_template) through the kit's standard tests: structure, do-nothing, the synthetic success
and every EXPLOITS fake. A real task copies this file to tests/test_rubric_<slug>.py and changes the slug. Fast: no
simulator (the fakes start from tasks/_template/source/rest_log)."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("_template")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=6,
                gated={"M3", "M8", "X3", "X4", "X5"}, progress={"M2", "M6", "C3"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    res = T.success(min_total=99.0)
    t = {e["id"]: e["t"] for e in res["events"]}
    assert [t[f"E{i}"] for i in range(1, 7)] == sorted(t[f"E{i}"] for i in range(1, 7))


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast(duration_s=121.0)
