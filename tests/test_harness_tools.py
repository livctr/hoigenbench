"""The workspace tools on a real body v2 + pads workspace (tools/simulate.py inside the workspace venv, dict actions,
cheap keyframes, the summary's hand-contact and channel sections) and the CLI's keyframe / body flags."""
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import pytest

from hoigenbench.agents.claude_code import REPO, prepare_run

DICT_POLICY = '''
import numpy as np


class Policy:
    def __init__(self, info):
        self.q0 = np.asarray(info["init_targets"], float).copy()
        self.k = info["actuator_names"].index("R_index_curl")
        self.hi = float(np.asarray(info["actuator_ranges"])[self.k, 1])

    def act(self, obs):
        q = self.q0.copy()
        q[self.k] = self.hi                      # squeeze target past closure
        stiff = np.ones(6)
        stiff[1] = 1.4                           # R_arm
        grip = np.ones(10)
        grip[1] = 0.3                            # R_index
        return {"targets": q, "stiffness": stiff, "grip": grip}
'''


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    root = tmp_path_factory.mktemp("tools")
    ctx = prepare_run("drink_water", out_root=root / "results", runs_root=root / "runs", run_id="tools",
                      body={"hand": "v2", "pads": "on"})
    assert ctx.prep.get("body_doc") == "scene", ctx.prep
    return ctx.ws


def run_tool(ws: Path, *args, timeout=600):
    env = {"PATH": f"{ws / '.venv/bin'}:/usr/bin:/bin", "HOME": str(Path.home()), "MUJOCO_GL": "egl"}
    return subprocess.run([str(ws / ".venv/bin/python"), *args], cwd=ws, env=env, capture_output=True, text=True,
                          timeout=timeout)


def test_scene_artifacts(ws):
    b = (ws / "scene/body.md").read_text()
    assert "Body: hand v2, pads on; 88 actuators (80 joint, 8 tendon)" in b
    assert "Provisional" not in b and "## `obs` keys at reset" in b and "`tendon_length`" in b
    assert all((ws / "scene" / f"{c}.png").exists() for c in ("cam_front", "cam_side", "cam_top", "cam_hands"))
    assert "hand **v2**, soft pads **on**" in (ws / "API.md").read_text()


def test_starter_policy_and_keyframes(ws):
    r = run_tool(ws, "tools/simulate.py", "--seconds", "0.5", "--keyframes", "0.25,0.5", "--name", "starter")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    out = ws / "sim_runs/starter"
    for cam in ("cam_hands", "cam_front"):
        assert (out / f"keyframes_{cam}.jpg").exists()
        assert (out / f"keyframe_{cam}_0.25.png").exists()
    assert not list(out.glob("*.mp4"))                               # keyframes without a video
    assert "policy phase cut at 0.50 s (--seconds)" in r.stdout and "body: hand v2, pads on" in r.stdout
    assert "CHANNELS stiffness and grip at their defaults (1.0) throughout" in r.stdout
    assert "ERROR" not in r.stdout


def test_dict_actions_channels_and_hand_contacts(ws):
    (ws / "policy_dict.py").write_text(DICT_POLICY)
    r = run_tool(ws, "tools/simulate.py", "--policy", "policy_dict.py", "--seconds", "0.5", "--every", "0.25",
                 "--name", "dict", "--json")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    S = json.loads(r.stdout.splitlines()[0])
    assert S["run"]["error"] is None
    assert S["channels"]["varied"] == ["R_arm", "R_index"]
    assert S["channels"]["rows"][-1] == [1.4, 0.3]
    assert set(S["hands"]) <= {"Right", "Left"} and S["hands"]          # hands rest on the thighs
    text = (ws / "sim_runs/dict/summary.txt").read_text()
    assert "HAND CONTACTS per link" in text and "R_arm" in text and "R_index" in text
    import numpy as np
    with np.load(ws / "sim_runs/dict/log.npz") as z:
        assert z["stiffness"].shape[1] == 6 and z["grip"].shape[1] == 10
        assert np.isclose(z["grip"][-1, 1], 0.3)


def test_cli_run_keyframes_and_body_flags(tmp_path):
    out = tmp_path / "run"
    r = subprocess.run([sys.executable, "-m", "hoigenbench.cli", "run", "drink_water", "--policy", "null", "--out",
                        str(out), "--max-seconds", "0.2", "--keyframes", "0.1", "--keyframe-cams", "cam_front",
                        "--body-hand", "v2", "--pads", "on"], cwd=REPO, capture_output=True, text=True, timeout=600,
                       env={**os.environ, "MUJOCO_GL": "egl"})
    assert r.returncode == 0, r.stderr[-3000:]
    meta = json.loads((out / "log_meta.json").read_text())
    assert meta["body"]["hand"] == "v2" and meta["body"]["pads"] == "on"
    assert meta["keyframes"] == ["keyframe_cam_front_0.10.png"] and (out / "keyframe_cam_front_0.10.png").exists()
    assert not list(out.glob("*.mp4"))
