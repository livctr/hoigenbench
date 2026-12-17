"""scrape_scraps (ADL-055) through the kit's standard tests: structure, do-nothing, the synthetic success and every
EXPLOITS fake (tasks/scrape_scraps/fakes.py). No simulator: the fakes start from source/rest_log."""
import importlib.util
from pathlib import Path

import pytest

from hoigenbench.rubric import evaluate
from hoigenbench.taskkit.testing import TaskTests
from hoigenbench.tasks import load_task

T = TaskTests("scrape_scraps")
_spec = importlib.util.spec_from_file_location(
    "ss_fakes", Path(__file__).resolve().parents[1] / "tasks" / "scrape_scraps" / "fakes.py")
FK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FK)


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=9,
                gated={"M5", "M6", "M7", "C1", "C2", "C3", "C4", "C6", "X4", "X6", "X7", "X8"},
                progress={"M2", "M4", "C5"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    res = T.success(min_total=97.0)
    t = {e["id"]: e["t"] for e in res["events"]}
    assert t["E1"] < t["E4"] < t["E5"] < t["E6"] < t["E7"] < t["E9"] and t["E6"] < t["E8"] < t["E9"]
    assert t["E2"] < t["E5"] and t["E3"] < t["E4"]


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_scraps_count():
    """X3 counts the scraps moved into the bin: 3 of 6 scraped = half."""
    rub = load_task("scrape_scraps").load_rubric()
    res = evaluate(rub, FK.success_log(n_scrape=3))
    x3 = next(it for it in res["items"] if it["id"] == "X3")
    assert x3["score"] == pytest.approx(0.5)


def test_fast():
    T.fast(duration_s=76.0)


def test_real_rest_contacts_per_piece():
    """On the REAL rest log (a simulated null run, not a fake) every scrap's resting contact with the
    plate is logged under its own entity, so the rubric's per-piece tests see it: all six touch the
    plate. Before this fix the builder's group entity `scraps` swallowed every scrap contact,
    on_plate was always False and X4 / X7 / X3 were mis-scored (the kit's fakes write per-piece contacts themselves,
    so only the real rest log can catch a builder-level entity mismatch)."""
    import numpy as np
    from hoigenbench.rubric.engine import Context
    from hoigenbench.taskkit import fakes as F
    sp = importlib.util.spec_from_file_location(
        "ss_rubric", Path(__file__).resolve().parents[1] / "tasks" / "scrape_scraps" / "rubric.py")
    R = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(R)
    log = F.rest_log("scrape_scraps")
    ctx = Context(log, R.build_rubric())
    E = log.meta["entity_names"]
    used = {E[int(i)] for i in np.r_[log.arrays["contact_a"], log.arrays["contact_b"]]}
    pieces = R.sc(ctx).pieces
    assert "scraps" not in E, "group entity `scraps` is back: it re-labels every piece's contacts"
    assert set(pieces) <= used, f"pieces without any logged contact at rest: {sorted(set(pieces) - used)}"
    plate = R.K.obj_entities(ctx, R.PLATE)
    for pc in pieces:   # raw records (the 2-frame rest log is too short for the cleaned episodes on_plate uses)
        on = ctx.ct.touch([pc], plate, threshold=R.K.OBJ_TOUCH_N)
        assert on[0] and on[-1], f"{pc}: no logged resting contact with the plate"
