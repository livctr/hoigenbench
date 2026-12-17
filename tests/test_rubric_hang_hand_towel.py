"""hang_hand_towel rubric on synthetic logs (no simulator; tasks/hang_hand_towel/fakes.py). Status pending_physics: the cloth is
MuJoCo 4.0.1 flex, scored from extra/<cloth>_verts."""
from __future__ import annotations

import time

import pytest

from hoigenbench.rubric.engine import evaluate
from hoigenbench.taskkit.testing import TaskTests

TT = TaskTests("hang_hand_towel")


def test_structure():
    # v2 (2026-12-08): ring -> bar; C4 (ring swing) removed, its 5 points to X2
    TT.structure(split={'motion': 25.0, 'contact': 25.0, 'manipulation': 50.0}, n_events=6,
                 gated={'C2', 'M5', 'M6', 'C5', 'C1', 'M3', 'X4'}, progress={'M2', 'M4', 'C3'})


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


import pytest  # noqa: E402


@pytest.mark.skip(reason="v1 ring evidence; v2 (2026-12-08) has no ring: bar_cross is covered by the fakes/exploits")
def test_hht_r8_real_hang_end_state():
    """The v1 rubric choices on a REAL hang (a rig run, end state, ring swung 3.67 deg; source/evidence):
    the towel is through the ring with its halves crossing the ring's plane only below the ring: threaded by the new
    measure (the old one counted 197 crossings 'outside'), by mass on both sides; but its hems hang 14.8 cm apart
    (halves 50 / 26 cm), which the old side-of-plane difference read as 0.9 cm: not even."""
    import json

    import numpy as np

    from hoigenbench.taskkit import cloth as CL
    from hoigenbench.taskkit.check import load_module, task_dir
    d = task_dir("hang_hand_towel")
    R = load_module(d / "rubric.py", "hgb_task_hang_hand_towel_rubric_t")
    C = json.loads((d / "source" / "rest_log" / "constants.json").read_text())["objects"]
    tw, rg = C["towel"], C["ring"]
    V = np.load(d / "source" / "evidence" / "e0_Vend.npy")
    F = np.asarray(tw["faces"]).reshape(-1, 3)
    assert len(V) == tw["n_vert"]
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    th = np.radians(3.67)
    c = np.asarray(rg["pivot"]) + rg["rod_centre_r"] * np.array([-np.sin(th), 0, -np.cos(th)])
    n = np.array([np.cos(th), 0, -np.sin(th)])
    vm = np.asarray(tw["vertex_mass"]) / np.sum(tw["vertex_mass"])
    hems = (np.asarray(tw["regions"]["edge_y0"]), np.asarray(tw["regions"]["edge_y1"]))
    old = CL.through_ring(V, F, c, n, rg["inner_r"], R.OUT_MARGIN)
    assert old["crosses_inside"] > 0 and old["crosses_outside"] > 100 and old["drop_diff_m"] < 0.02
    r = R.ring_cross(V, E, c, n, rg["inner_r"], rg["outer_d"] / 2, vm, hems)
    assert r["inside"] == old["crosses_inside"] and r["outside"] == 0
    assert min(r["front"], r["back"]) >= R.SIDE_MIN and abs(r["front"] + r["back"] - 1) < 1e-6
    assert 0.13 < r["drop_diff"] < 0.16 and r["drop_diff"] > R.EVEN_M
    # the exemption is only BELOW the ring: the same crossings lifted to the ring's height count as outside
    up = V + [0, 0, 0.30]
    assert R.ring_cross(up, E, c + [0, 0.20, 0], n, rg["inner_r"], rg["outer_d"] / 2, vm, hems)["outside"] > 0
