"""The grasp-only exposure (grasp_library on, skills off) gets the frozen grasp-shape solves: only
the store module (sanitized, under a stub hoigenbench.skills package: no skill is exposed) and its file re-keyed for the
workspace's _grasp_impl.py, plus a pinned copy next to the official run's grasp_impl.py. A full replay gave 52/52 store
hits, bit-exact, in the workspace venv and through the pinned copy; this test checks the files and the keys without a
subprocess."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.drink_water_v1 import smplx_available  # noqa: E402


def test_grasp_only_workspace_ships_only_the_store(tmp_path_factory):
    if not smplx_available():
        pytest.skip("the store's SMPL-X entries need the SMPL-X neutral body")
    from hoigenbench.agents.claude_code import prepare_run
    root = tmp_path_factory.mktemp("n3_go")
    ctx = prepare_run("drink_water", out_root=root / "results", runs_root=root / "runs", run_id="go", build_scene=False,
                      grasp_library=True, skills="off")
    lib = ctx.ws / "lib" / "hoigenbench"
    assert (lib / "grasping.py").exists() and (lib / "_grasp_impl.py").exists()
    assert sorted(p.name for p in (lib / "skills").iterdir()) == ["__init__.py", "solve_store.json", "solve_store.py"]
    for d in ("harness", "validation", "grasp", "agents/reference"):
        assert not (lib / d).exists(), d
    assert not (ctx.run_dir / "skills_lib").exists()
    ws_store = json.loads((lib / "skills" / "solve_store.json").read_text())
    assert len(ws_store["entries"]) >= 50
    assert (ctx.run_dir / "solve_store.json").read_bytes() == (lib / "skills" / "solve_store.json").read_bytes()
    src = (lib / "skills" / "solve_store.py").read_text()
    compile(src, "solve_store.py", "exec")
    assert "def write_for" in src and "def frozen" in src
