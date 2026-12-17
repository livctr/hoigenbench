"""fold_blanket rubric (ADL-075, PENDING_PHYSICS) on fake logs: structure, do-nothing ~0 (on the grafted rest frame and
on the raw 3.14 rest log that has no throw), the scripted ideal >= 95, every EXPLOITS entry of tasks/fold_blanket/fakes.py
(fakes must not fire the event they imitate and lose the item named after it; manner failures lose only their own item),
and the intrinsic fold measure on hand-made vertex sets. Fast: no simulator."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit import fakes as F
from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("fold_blanket")
TASK = Path(__file__).resolve().parents[1] / "tasks" / "fold_blanket"


def _mod(name):
    spec = importlib.util.spec_from_file_location(f"fb_{name}", TASK / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=6,
                gated={"M7", "M8", "C1", "C3", "C4", "C5", "C6", "X3", "X4", "X5", "X6"},
                progress={"M2", "M4", "M5", "C2"})


def test_do_nothing():
    T.do_nothing()


def test_do_nothing_raw_rest_log():
    res = evaluate(T.rubric, F.null_log(F.rest_log("fold_blanket"), 90.0))
    assert res["total"] <= 2.0 and res["progress"] == 0


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()


def test_mirror_images_are_an_involution_and_the_start_is_not_folded():
    R, Fk = _mod("rubric"), _mod("fakes")
    for pat in ("xy", "xx", "yy"):
        P = R.partner_index(21, 25, pat)
        for c in range(3):                                   # each image's image set contains the vertex itself
            assert all(v in set(P[P[v, c]]) | {P[v, c]} for v in range(0, 525, 37))
    V0 = Fk.world(Fk.folded_start())
    for pat in ("xy", "xx", "yy"):                           # the off-centre start never reads as folded in half twice
        P = R.partner_index(21, 25, pat)
        d = np.linalg.norm(V0[P] - V0[:, None], axis=-1).max(-1)
        assert (d <= R.STACK_R_M).mean() < 0.3
    q = Fk.quarter()                                         # the scripted strip reads folded under "xx" only
    P = R.partner_index(21, 25, "xx")
    assert (np.linalg.norm(q[P] - q[:, None], axis=-1).max(-1) <= R.STACK_R_M).mean() > 0.95


def _run(**kw):
    res = evaluate(T.rubric, _mod("fakes").success_log(**kw))
    return ({it["id"]: it for it in res["items"]}, {e["id"]: e["frame"] for e in res["events"]}, res)


def test_choice5_shoulder_height_sagging_hold_is_shaken_out():
    """CHOICE 5: spread at shoulder height (1.385 m), corners 1.0 m apart, the 1.27 m edge sagging and a quarter of
    the throw on the floor: the hold the text describes is 'shaken out' (it was not under 70 % / 10 %)."""
    items, ev, _ = _run(low_hold=True)
    assert ev["E3"] is not None
    assert items["X1"]["points"] == 5.0
    assert items["C1"]["points"] > 0 and items["M8"]["points"] > 0


def test_choice6_throw_brushing_the_body_keeps_c2():
    """CHOICE 6: the hanging throw against the chest and both forearms while it is folded costs nothing."""
    items, ev, res = _run(brush_body=True)
    ref = evaluate(T.rubric, _mod("fakes").success_log())
    assert abs(items["C2"]["points"] - {i["id"]: i["points"] for i in ref["items"]}["C2"]) < 1e-9
    assert abs(res["total"] - ref["total"]) < 1e-6
