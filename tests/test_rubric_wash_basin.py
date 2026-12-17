"""wash_basin (ADL-004) through the kit's standard tests: structure, do-nothing, the synthetic success and every EXPLOITS
fake (tasks/wash_basin/fakes.py), plus the lever-angle and label reconstruction. No simulator: the fakes start from
source/rest_log."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hoigenbench.taskkit.testing import TaskTests, evaluate

T = TaskTests("wash_basin")
TASK = Path(__file__).resolve().parents[1] / "tasks" / "wash_basin"


def _load(name):
    s = importlib.util.spec_from_file_location(f"wash_basin_{name}", TASK / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=7,
                gated={"M5", "M6", "C5", "X3", "X4", "X5", "X6"}, progress={"M2", "M4", "C3"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    res = T.success(min_total=99.0)
    t = {e["id"]: e["t"] for e in res["events"]}
    assert t["E1"] < t["E2"] < t["E4"] < t["E5"] < t["E7"]
    assert abs(t["E2"] - t["E3"]) < 0.1 and t["E6"] < t["E7"]


def test_labels_rebuilt_from_lever_poses():
    """The warm label comes from the lever poses, not the hook's extras: hot only with the extra rewritten to 36 C
    still reads 49 C, and the success reads the faucet law's mix of its scripted angles (34.2 C)."""
    fk, rb = _load("fakes"), _load("rubric")
    ok = {i["id"]: i for i in evaluate(rb.build_rubric(), fk.success_log())["items"]}
    assert abs(ok["X4"]["evidence"]["mean_c"] - 34.2) < 0.3
    bad = {i["id"]: i for i in evaluate(rb.build_rubric(), fk.success_log(open_cold=False, tamper_mix=36.0))["items"]}
    assert abs(bad["X4"]["evidence"]["mean_c"] - 49.0) < 0.1 and bad["X4"]["points"] == 0


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast(duration_s=121.0)
