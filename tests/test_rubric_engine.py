"""Rubric engine: validation, gates, progress multiplier, error isolation, lazy events, score.json schema, I/O."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.synth import null_log  # noqa: E402

from hoigenbench.rubric import Event, Item, ItemResult, Rubric, evaluate, evaluate_run  # noqa: E402


def ok(score, note="fine"):
    return lambda ctx: ItemResult(score, {"x": np.float32(1.5), "arr": np.arange(2), "nan": float("nan")}, note)


def boom(ctx):
    raise ZeroDivisionError("bad divide")


def toy(items=None, events=None):
    items = items or [Item("A", "motion", "Body", "a", 40, ok(1.0)),
                      Item("B", "contact", "Hand", "b", 30, boom),
                      Item("C", "manipulation", "Cup", "c", 30, ok(0.5), multiplier="progress",
                           gate=lambda ctx: (ctx.event("E1") is not None, "E1 missing"), gate_label="E1")]
    events = events if events is not None else [
        Event("E1", "first", lambda ctx: 3),
        Event("E2", "needs E3", lambda ctx: None if ctx.event("E3") is None else ctx.event("E3") - 1),
        Event("E3", "never", lambda ctx: None)]
    return Rubric("toy", "Toy", items, events)


def test_validation():
    with pytest.raises(ValueError, match="sum to 90"):
        Rubric("t", "t", [Item("A", "motion", "", "", 90, ok(1))])
    with pytest.raises(ValueError, match="duplicate"):
        Rubric("t", "t", [Item("A", "motion", "", "", 50, ok(1)), Item("A", "motion", "", "", 50, ok(1))])
    with pytest.raises(ValueError, match="category"):
        Rubric("t", "t", [Item("A", "dance", "", "", 100, ok(1))])


def test_evaluate_gates_progress_errors_and_schema():
    log = null_log(2.0)
    res = evaluate(toy(), log)
    assert set(res) == {"task", "title", "total", "max", "by_category", "progress", "events", "items", "log"}
    assert res["progress"] == pytest.approx(1 / 3, abs=1e-4)                # floats rounded to 5 d.p.
    ev = {e["id"]: e for e in res["events"]}
    assert ev["E1"]["frame"] == 3 and ev["E1"]["t"] == pytest.approx(3 / 60)
    assert ev["E2"]["frame"] is None and ev["E3"]["t"] is None          # E2 depends on the later, undetected E3
    it = {i["id"]: i for i in res["items"]}
    assert set(it["A"]) == {"id", "category", "part", "requirement", "pts", "score", "multiplier", "gated", "gate",
                            "points", "note", "evidence"}
    assert it["A"]["points"] == 40 and it["A"]["evidence"] == {"x": 1.5, "arr": [0, 1], "nan": None}
    assert it["B"]["points"] == 0 and "ZeroDivisionError" in it["B"]["note"] and "bad divide" in it["B"]["note"]
    assert it["C"]["multiplier"] == pytest.approx(1 / 3, abs=1e-4)
    assert it["C"]["points"] == pytest.approx(30 * 0.5 / 3, abs=1e-4)
    assert it["C"]["gate"] == "E1" and not it["C"]["gated"]
    assert res["total"] == pytest.approx(40 + 5, abs=1e-3)
    assert res["by_category"]["motion"] == {"points": 40.0, "max": 40.0}
    assert res["log"]["n_frames"] == log.T and res["log"]["error"] is None
    json.dumps(res)                                                     # serialisable


def test_failing_gate_and_event_detector_error():
    items = [Item("A", "motion", "", "a", 100, ok(1.0), gate=lambda ctx: (ctx.event("E1") is not None, "no E1"),
                  gate_label="E1")]
    events = [Event("E1", "broken", lambda ctx: 1 / 0)]
    res = evaluate(Rubric("t", "t", items, events), null_log(1.0))
    a = res["items"][0]
    assert a["gated"] and a["points"] == 0 and a["note"] == "Gated: no E1"
    assert res["events"][0]["frame"] is None and "ZeroDivisionError" in res["events"][0]["note"]


def test_event_cycle_is_an_undetected_event():
    events = [Event("E1", "a", lambda ctx: ctx.event("E2")), Event("E2", "b", lambda ctx: ctx.event("E1"))]
    res = evaluate(Rubric("t", "t", [Item("A", "motion", "", "", 100, ok(1))], events), null_log(1.0))
    assert all(e["frame"] is None for e in res["events"])


def test_evaluate_run_writes_score_json(tmp_path):
    null_log(3.0).save(tmp_path)
    res = evaluate_run(tmp_path)                                        # task id from constants.json
    on_disk = json.loads((tmp_path / "score.json").read_text())
    assert on_disk == json.loads(json.dumps(res))
    assert res["task"] == "drink_water" and len(res["items"]) == 27 and res["total"] <= 2
