"""Skill harness in physics (one seed each, ~20-40 s): the ported cap pinch-carry spec through the official runner with
the audit and the standard metrics, and the example spec through tools/skilltest.py inside a skills-v1 workspace."""
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.drink_water_v1 import smplx_available  # noqa: E402


@pytest.fixture(autouse=True)
def _smplx():
    if not smplx_available():
        pytest.skip("drink_water runs the SMPL-X neutral body: no SMPL-X install")


def test_cap_pinch_spec_seed0(tmp_path):
    from hoigenbench.harness.runner import run_spec
    from hoigenbench.harness.spec import load_spec
    spec = load_spec("cap_pinch_carry", overrides={"seeds": {"tuned": [0], "held_out": []},
                                                    "runner": {"keyframe_cams": ["cam_hands"]}})
    sm = run_spec(spec, tag="t", root=tmp_path, log=lambda *a: None)
    assert sm["tuned"]["n_success"] == 1, sm["rows"]
    base = tmp_path / "cap_pinch_carry" / "t"
    r = json.loads((base / "seed0" / "metrics.json").read_text())
    m = r["metrics"]
    assert r["audit"]["ok"] is True and r["run"]["error"] is None and r["rig"]["cap"]["via"] == "free_joint"
    assert [s for s, v in m["steps"].items() if v["status"] != "done"] == []
    cap = m["objects"]["cap"]
    assert 40 < cap["lift_max_mm"] < 60 and cap["goal_err_mm"] < 10 and cap["end_on_support"] and cap["holder"] == "R"
    seg = m["contacts"]["cap"]["segments"]
    assert min(seg[s]["on_frac"] for s in ("thumb", "index", "middle")) > 0.9 and seg["palm"]["on_frac"] == 0.0
    assert m["grip"]["cap"]["slip_held"]["pos_mm_max"] < 10 and m["grip"]["cap"]["grip_load_med"] > 1
    assert {"reach", "lift", "carry"} <= set(m["smoothness"]) and m["smoothness"]["carry"]["n_peaks"] >= 1
    assert "R_arm" in m["joint_margins"] and "depth_mm" in m["self_penetration"]
    assert r["keyframes"] and all((base / "seed0" / k).exists() for k in r["keyframes"])
    assert (base / "report.md").exists() and (base / "report.html").exists() and (base / "summary.json").exists()
    assert (base / "seed0" / "log.npz").exists() and not (base / "seed0" / "scene.xml").exists()


def test_skilltest_tool_in_a_v1_workspace(tmp_path):
    from hoigenbench.agents.claude_code import _tool_env, prepare_run
    ctx = prepare_run("drink_water", out_root=tmp_path / "results", runs_root=tmp_path / "runs", run_id="w1",
                      build_scene=False, skills="v1")
    env = _tool_env(ctx)
    env.pop("PYTHONPATH", None)
    r = subprocess.run([str(ctx.ws / ".venv/bin/python"), "tools/skilltest.py", "run", "tools/skilltest_example.yaml",
                        "--seeds", "0", "--tag", "t", "--keyframes", "none"],
                       capture_output=True, text=True, cwd=ctx.ws, env=env, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    base = ctx.ws / "skill_runs" / "example_wrap_lift" / "t"
    res = json.loads((base / "seed0" / "metrics.json").read_text())
    assert res["run"]["error"] is None and res["metrics"]["steps"]["reach"]["status"] in ("done", "failed")
    assert res["audit"]["available"] is False                       # the audit module is not shipped to workspaces
    assert (base / "report.md").exists()
    assert res["out"].startswith(str(ctx.ws)) and res["build"]["plan"]["steps"][0] == "reach"
