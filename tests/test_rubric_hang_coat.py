"""hang_coat rubric (ADL-074, draft since 2026-11-15) on fake logs: structure, do-nothing ~0 (on the fakes' null log
and on the raw 4.0.1 rest log with the real coat on the console table), the scripted ideal >= 95, and every EXPLOITS entry of tasks/hang_coat/fakes.py
(fakes must not fire the event they imitate and lose the item named after it; manner failures lose only their own
item). Plus the loop-winding measure on hand-made polygons. Fast: no simulator."""
import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit import fakes as F
from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("hang_coat")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=6,
                gated={"M7", "C1", "C4", "C5", "C6", "X2", "X3", "X4", "X5"}, progress={"M2", "M4", "M8", "C3"})


def test_do_nothing():
    T.do_nothing()


def test_do_nothing_raw_rest_log():
    res = evaluate(T.rubric, F.null_log(F.rest_log("hang_coat"), 20.0))
    assert res["total"] <= 2.0 and res["progress"] == 0


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()


def test_winding_reads_one_round_the_shank_and_zero_beside_it():
    from hoigenbench.rubric.engine import Context
    log = T.fakes.success_log()
    ctx = Context(log, T.rubric)
    import importlib.util
    spec = importlib.util.spec_from_file_location("hc_rub", "tasks/hang_coat/rubric.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    w, along = R.winding(ctx)["hook_m"]
    assert abs(abs(w[-1]) - 1.0) < 0.05 and along[-1]       # hung by the loop on the middle hook at the end
    wl, _ = R.winding(ctx)["hook_l"]
    assert abs(wl[-1]) < 0.25                                # the neighbouring hook is not inside the loop
    assert abs(w[0]) < 0.25                                  # at the start the loop hangs over the table end
