"""hoigenbench/skills/solve_store.py: frozen plan-time solves (the MuJoCo 4.0.1 flip).

Off is a plain call; a recording returns the live value; "use" returns the recorded value bit for bit; a miss is solved
live; the grasp-shape solves of agents/reference/grasps.py go through it."""
import json

import numpy as np
import pytest

from hoigenbench.skills import solve_store as SS


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(SS, "STORE_FILE", tmp_path / "store.json")
    monkeypatch.setattr(SS, "_recording", {})
    monkeypatch.setattr(SS, "_record_path", None)
    monkeypatch.setattr(SS, "_store", None)
    monkeypatch.setattr(SS, "_mode", None)
    monkeypatch.setattr(SS.atexit, "register", lambda f: None)
    yield tmp_path
    SS._mode, SS._store = None, None


def test_exact_round_trip():
    v = {"q": {"a": 0.1 + 0.2, "b": -1e-300}, "c": np.array([[1.0 / 3.0, 2.0], [np.pi, -0.0]]), "t": (1, "x", 2.5),
         "l": [np.float64(0.7), np.int64(3), None, True], "i": np.arange(3)}
    w = SS._dec(json.loads(json.dumps(SS._enc(v))))
    assert w["q"] == v["q"] and w["t"] == v["t"] and w["l"] == [0.7, 3, None, True]
    assert w["c"].dtype == v["c"].dtype and np.array_equal(w["c"], v["c"]) and np.array_equal(w["i"], v["i"])


def test_off_is_a_plain_call(store):
    SS.set_mode("off")
    calls = []
    assert SS.frozen("t", lambda: 42, (1,), lambda: calls.append(1)) == 42
    assert calls == []                                   # no fingerprinting, no store access


def test_record_merge_use(store):
    rec = store / "rec.json"
    SS.set_mode("record", str(rec))
    n = {"solve": 0}

    def solve():
        n["solve"] += 1
        return {"x": np.array([0.1, 0.2]), "cost": 1.5}
    fp = lambda: ("solver-a", "hand-a")                  # noqa: E731
    live = SS.frozen("t", solve, (0.0152, 0.008), fp)
    SS._flush()
    out = SS.merge([str(rec)])
    assert out["added"] == 1 and out["clashes"] == []
    SS.set_mode("use")
    got = SS.frozen("t", solve, (0.0152, 0.008), fp)
    assert n["solve"] == 1 and np.array_equal(got["x"], live["x"]) and got["cost"] == live["cost"]
    # another argument, solver or hand: a miss, solved live
    SS.frozen("t", solve, (0.0153, 0.008), fp)
    SS.frozen("t", solve, (0.0152, 0.008), lambda: ("solver-b", "hand-a"))
    SS.frozen("t", solve, (0.0152, 0.008), lambda: ("solver-a", "hand-b"))
    assert n["solve"] == 4 and SS.stats()["hit"] >= 1


def test_grasp_shape_solve_through_the_store(store):
    """A tripod solve recorded and then used returns the live solution exactly (c000, the module's default hand)."""
    from hoigenbench.agents.reference import grasps as G
    G.clear_caches()
    SS.set_mode("record", str(store / "rec.json"))
    live = G.tripod_solve(0.0152, G.TRI_H)
    SS._flush()
    SS.merge([str(store / "rec.json")])
    G.clear_caches()
    SS.set_mode("use")
    used = G.tripod_solve(0.0152, G.TRI_H)
    assert SS._stats["hit"] >= 1
    assert used["q"] == live["q"] and used["cost"] == live["cost"] and np.array_equal(used["facing"], live["facing"])
    G.clear_caches()
