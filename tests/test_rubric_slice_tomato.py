"""slice_tomato rubric (ADL-049; pending_physics) on synthetic logs (tasks/slice_tomato/fakes.py): do-nothing ~0, scripted success
>= 95, the EXPLOITS table (the recurring holes, targeted manner failures), and speed. No simulator."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("slice_tomato")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=8,
                gated={"M6", "M7", "C1", "C2", "C3", "C5", "X4", "X6"}, progress={"M2", "M5", "C4"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()


def test_round_fruit_end_slice_logged():
    """v7: the official run (the Hugging Face dataset's runs/slice_tomato; 4 real lattice separations at
    24.75 / 16.5 / 8.25 / 0 mm, the first an end slice whose fruit bottom is ~8 mm over the board) re-scores to 4
    distinct cuts; under v6 it gave 3. The runs folder: $HGB_RUNS, default ../hoigenbench-hf/runs next to the repo."""
    import os
    from pathlib import Path
    from hoigenbench.rubric.engine import Context, Log
    runs = Path(os.environ.get("HGB_RUNS") or Path(__file__).resolve().parents[2] / "hoigenbench-hf" / "runs")
    run = runs / "slice_tomato"
    if not (run / "log.npz").exists():
        pytest.skip(f"official slice_tomato log not present ({run})")
    ctx = Context(Log.load(run), T.rubric)
    M = T.rubric.events[0].detect.__globals__
    d = M["distinct_cuts"](ctx)
    assert len(d) == 4, [round(c["pos"], 4) for c in d]
    assert all(c["real"] for c in d)
