"""zip_jacket rubric on synthetic logs (no simulator; tasks/zip_jacket/fakes.py). Status pending_physics: the
jacket and its zipper are planned (a27_zip_jacket), scored from their logged frames and tooth chains."""
from __future__ import annotations

import time

import pytest

from hoigenbench.rubric.engine import evaluate
from hoigenbench.taskkit.testing import TaskTests

TT = TaskTests("zip_jacket")


def test_structure():
    TT.structure(split={'motion': 25.0, 'contact': 30.0, 'manipulation': 45.0}, n_events=6,
                 gated={'M3', 'M5', 'M6', 'C1', 'C2', 'C4', 'C5', 'X2', 'X3'}, progress={'M2', 'M4', 'C3', 'X4'})


def test_do_nothing():
    TT.do_nothing(max_total=2.0)


def test_success():
    res = TT.success(min_total=95.0)
    assert [e["id"] for e in res["events"]] == ['E1', 'E2', 'E3', 'E4', 'E5', 'E6']


@pytest.mark.parametrize("name", TT.exploit_names())
def test_exploit(name):
    TT.exploit(name)


def test_fast():
    log = TT.fakes.success_log(duration_s=121.0)
    t0 = time.perf_counter()
    evaluate(TT.rubric, log)
    assert time.perf_counter() - t0 < 20.0
