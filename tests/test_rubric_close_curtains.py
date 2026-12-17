"""close_curtains rubric on synthetic logs (no simulator; tasks/close_curtains/fakes.py). Status draft: the cloth is
MuJoCo 4.0.1 flex, scored from extra/<cloth>_verts."""
from __future__ import annotations

import time

import pytest

from hoigenbench.rubric.engine import evaluate
from hoigenbench.taskkit.testing import TaskTests

TT = TaskTests("close_curtains")


def test_structure():
    TT.structure(split={'motion': 25.0, 'contact': 30.0, 'manipulation': 45.0}, n_events=8,
                 gated={'C2', 'M6', 'C1', 'X4', 'C4', 'M5', 'C5', 'M3'}, progress={'M4', 'C3', 'M2'})


def test_do_nothing():
    TT.do_nothing(max_total=2.0)


def test_success():
    res = TT.success(min_total=95.0)
    assert [e["id"] for e in res["events"]] == ['E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8']


@pytest.mark.parametrize("name", TT.exploit_names())
def test_exploit(name):
    TT.exploit(name)


def test_fast():
    log = TT.fakes.success_log(duration_s=121.0)
    t0 = time.perf_counter()
    evaluate(TT.rubric, log)
    assert time.perf_counter() - t0 < 20.0
