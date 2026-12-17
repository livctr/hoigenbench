"""soda_pour (ADL-035) through the kit's standard tests: structure, do-nothing, the synthetic success and every EXPLOITS
fake (tasks/soda_pour/fakes.py), plus the fill ramp. No simulator: the fakes start from source/rest_log."""
import importlib.util
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import TaskTests
from hoigenbench.tasks import load_task

T = TaskTests("soda_pour")
_spec = importlib.util.spec_from_file_location(
    "sp_fakes", Path(__file__).resolve().parents[1] / "tasks" / "soda_pour" / "fakes.py")
FK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FK)


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=7,
                gated={"M5", "M6", "M7", "C2", "C3", "C6", "X5", "X6"}, progress={"M2", "M4", "C4"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    res = T.success(min_total=97.0)
    t = {e["id"]: e["t"] for e in res["events"]}
    assert t["E1"] <= t["E2"] < t["E3"] < t["E4"] < t["E5"] < t["E6"] < t["E7"]


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fill_ramp():
    """X4 ramps from a quarter full (0) to half full (full) of the glass's rim volume, counted in particles."""
    rub = load_task("soda_pour").load_rubric()
    got = {}
    for n in (400, 368, 275, 180):
        res = evaluate(rub, FK.success_log(n_pour=n))
        got[n] = next(it for it in res["items"] if it["id"] == "X4")["score"]
    assert got[400] == pytest.approx(1.0) and got[368] == pytest.approx(1.0)
    assert 0.0 < got[275] < 1.0
    assert got[180] == pytest.approx(0.0)


def test_fast():
    T.fast(duration_s=61.0)


def _rubric_module():
    spec = importlib.util.spec_from_file_location(
        "sp_rubric", Path(__file__).resolve().parents[1] / "tasks" / "soda_pour" / "rubric.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Ctx:
    def __init__(self, f1):
        self.f1 = f1

    def event(self, k):
        return self.f1 if k == "E1" else None


@pytest.mark.parametrize("l_on,r_on,f1,want", [
    (True, False, 5, "L"),     # the left hand touches the can first (top press) -> the left reach is the M4 segment
    (False, True, 5, "R"),     # right-first -> R
    (True, True, 5, "R"),      # both -> the old default R
    (False, False, 5, "R"),    # neither -> R
    (True, False, None, "R"),  # E1 undetected -> R
])
def test_plausible_reach_side(monkeypatch, l_on, r_on, f1, want):
    """M4's smoothness segment is the reach of the hand touching the can at E1."""
    import numpy as np
    R = _rubric_module()
    links = {"L": R.K.hand("L").links, "R": R.K.hand("R").links}
    got = {}

    def touching(ctx, a, b=None, threshold=None):
        on = l_on if a == links["L"] else r_on
        return np.array([False] * 5 + [on] * 5)

    def plaus(objects, furniture=None, reach=None, **kw):
        got["reach"] = reach
        return lambda ctx: None

    monkeypatch.setattr(R.K, "touching", touching)
    monkeypatch.setattr(R.K, "check_plausibility", plaus)
    R.check_plausible(_Ctx(f1))
    assert got["reach"][0] == want


def test_order_same_frame():
    """M1 accepts E2 and E3 in the same frame (the tab snap crosses both thresholds in one 60 Hz frame)."""
    m1 = next(i for i in load_task("soda_pour").load_rubric().items if i.id == "M1")

    class C:
        events = {"E1": 1.0, "E2": 9.634, "E3": 9.634, "E4": 12.0, "E5": 15.0, "E6": 20.0, "E7": 30.0}

    class Rev(C):
        events = dict(C.events, E2=9.700)    # the panel open before the tab is lifted: still a failed constraint
    assert m1.check(C()).score == pytest.approx(1.0)
    assert m1.check(Rev()).score == pytest.approx(0.8)
