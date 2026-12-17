"""fold_towel rubric on synthetic cloth logs (no simulator; the task is pending_physics). The cloth measures have their
own tests (tests/test_taskkit_cloth.py)."""
from __future__ import annotations

import pytest

from hoigenbench.taskkit.testing import TaskTests

TT = TaskTests("fold_towel")


# ---- the rubric ----------------------------------------------------------------------------------------------------
def test_structure():
    TT.structure(split={"motion": 25.0, "contact": 30.0, "manipulation": 45.0}, n_events=8,
                 gated={"M3", "M5", "M6", "C1", "C2", "C4", "C5", "X5", "X6"}, progress={"M2", "M4", "C3"})


def test_do_nothing():
    TT.do_nothing(max_total=2.0)


def test_success():
    res = TT.success(min_total=95.0)
    assert [e["id"] for e in res["events"]] == [f"E{i}" for i in range(1, 9)]


@pytest.mark.parametrize("name", TT.exploit_names())
def test_exploit(name):
    TT.exploit(name)


def test_fast():
    import time
    from hoigenbench.rubric.engine import evaluate
    log = TT.fakes.success_log(duration_s=121.0)
    t0 = time.perf_counter()
    evaluate(TT.rubric, log)
    assert time.perf_counter() - t0 < 20.0


# ---- v3: E4 "laid flat" reads the towel, not the cloth bunched inside the pinching fingers ---------
def _held_log(V, bunch=0.0, jitter=0.0, dur=5.0):
    """The towel shape V held by L / R index-thumb pinches at its two far corners from 1 s to the end; `bunch` raises the
    cloth within 2 cm of each corner (the gathers in the fingers); `jitter` = +-z per frame, alternating (solver noise)."""
    import numpy as np
    from hoigenbench.taskkit import cloth_fakes as CFk
    F = TT.fakes
    fl = CFk.ClothLog(dur, F.constants(), "seated", entities=["towel", "table"], supports={"table": F.Z_T, "floor": 0.0})
    V = np.array(V, float)
    for c in (F.C01, F.C11):
        near = np.linalg.norm(V[:, :2] - V[c, :2], axis=1) < 0.02
        V[near, 2] += bunch
    Vt = np.repeat(V[None], fl.T, 0)
    Vt[:, :, 2] += jitter * np.where(np.arange(fl.T) % 2 == 0, 1.0, -1.0)[:, None]
    fl.cloth_set("towel", Vt)
    fl.pinch("R", "towel", 1.0, dur, vertex=F.C11)
    fl.pinch("L", "towel", 1.0, dur, vertex=F.C01)
    return fl.build()


def _flat(log):
    from hoigenbench.rubric.engine import Context
    from hoigenbench.taskkit.check import load_module, task_dir
    R = load_module(task_dir("fold_towel") / "rubric.py", "hgb_task_fold_towel_rubric_t")
    ctx = Context(log)
    return R, ctx, R.flat_mask(ctx)


def test_e4_held_flat_passes():
    """(c) a flat towel held at its far edge, with a 2.5 cm bunch inside each pinch and 1 mm frame-to-frame jitter (6 cm/s
    raw, as in two earlier runs) reads laid flat; the old rule (every vertex, raw speed) did not."""
    import numpy as np
    from hoigenbench.taskkit import cloth as CLk
    R, ctx, m = _flat(_held_log(TT.fakes.flat(), bunch=0.025, jitter=0.001))
    assert m[int(2.0 * ctx.hz):].any()
    assert np.nanmax(CLk.verts(ctx, "towel")[-1, :, 2]) - R.sc(ctx).z_T > R.FLAT_DZ      # the bunch alone would fail
    assert not CLk.settled(ctx, "towel", R.SETTLE_V, R.SETTLE_S).any()                     # raw speed would fail


def test_e4_held_bunched_or_doubled_fails():
    """(a) a towel held bunched up, or doubled over, is not laid flat."""
    F = TT.fakes
    Vd = F.CF.fold(F.flat(), [0.0, F.CENTRE[1], 0], [1, 0, 0], 3.14159, +1)
    for V in (F.crumpled(), Vd):
        _, _, m = _flat(_held_log(V))
        assert not m.any()


def test_e4_held_in_air_fails():
    """(b) a towel held up in the air (flat, 3 cm above the table, or hanging) is not laid flat."""
    F = TT.fakes
    for V in (F.flat(z=F.Z_T + 0.03 + F.TH / 2), F.hanging()):
        _, _, m = _flat(_held_log(V))
        assert not m.any()


def test_e4_held_real_log():
    """(c, real log) the best run (the Hugging Face dataset's runs/fold_towel): the towel laid back and held at its far
    edge by both pinches reads laid flat while held (E4 12.0 s); earlier runs with a 2.0-2.7 cm hem ridge 6-15 cm from
    the fingers (not the cloth in the pinch) did not. The runs folder: $HGB_RUNS, default ../hoigenbench-hf/runs next
    to the repo."""
    import os
    from pathlib import Path
    from hoigenbench.rubric.engine import evaluate_run
    runs = Path(os.environ.get("HGB_RUNS") or Path(__file__).resolve().parents[2] / "hoigenbench-hf" / "runs")
    run = runs / "fold_towel"
    if not (run / "log.npz").exists():
        pytest.skip(f"fold_towel log not present ({run})")
    res = evaluate_run(run, "fold_towel", write=False)
    ev = {e["id"]: e["t"] for e in res["events"]}
    assert ev["E4"] is not None and ev["E4"] < 12.5
