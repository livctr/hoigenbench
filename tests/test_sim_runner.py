"""Runner: keyframe PNGs without video, video for a subset of cameras, dict actions and motion.npz channels logged."""
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest

from hoigenbench.log import Log
from hoigenbench.sim.env import Env
from hoigenbench.sim.runner import load_policy, run_policy
from hoigenbench.tasks import load_task

NOOBJ = {"scene": {"objects": []}}


@pytest.fixture(scope="module")
def task():
    return load_task("drink_water")


def test_keyframes_without_video(task, tmp_path):
    log = run_policy(task, "null", tmp_path, max_seconds=0.5, overrides=NOOBJ, keyframes=[0.2, 0.0, 5.0],
                     video_size=(160, 120))
    names = sorted(p.name for p in tmp_path.glob("keyframe_*.png"))
    want = sorted(f"keyframe_{c}_{t:.2f}.png" for c in ("cam_hands", "cam_front") for t in (0.0, 0.2, 5.0))
    assert names == want
    assert not list(tmp_path.glob("video_*.mp4"))
    assert sorted(log.meta["keyframes"]) == want
    assert any("past the episode" in n for n in log.meta["notes"])


def test_video_subset_and_fps(task, tmp_path):
    import imageio.v2 as imageio

    run_policy(task, "null", tmp_path, video=True, video_cams=["cam_top"], video_fps=10, max_seconds=1.0,
               overrides=NOOBJ, video_size=(160, 120), keyframes=[0.5], keyframe_cams=["cam_side"])
    assert [p.name for p in tmp_path.glob("video_*.mp4")] == ["video_cam_top.mp4"]
    assert [p.name for p in tmp_path.glob("keyframe_*.png")] == ["keyframe_cam_side_0.50.png"]
    rd = imageio.get_reader(str(tmp_path / "video_cam_top.mp4"))
    n = rd.count_frames()
    rd.close()
    assert 18 <= n <= 22                                   # 2 s (1 s + 1 s settle) at 10 fps


class ChannelPolicy:
    def __init__(self, info):
        self.q = np.asarray(info["init_targets"]).copy()
        self.k = 0

    def act(self, obs):
        self.k += 1
        if self.k > 20:
            return None
        s = np.full(6, 0.5 if self.k > 10 else 1.0)
        return {"targets": self.q, "stiffness": s, "grip": np.full(10, 0.2)}


def test_channels_logged_and_held(task, tmp_path):
    log = run_policy(task, ChannelPolicy, tmp_path, overrides=NOOBJ)
    L = Log.load(tmp_path)
    assert L.meta["error"] is None and L.meta["policy_end_frame"] == 20
    assert L["stiffness"].shape == (L.T, 6) and L["grip"].shape == (L.T, 10)
    assert np.all(L["stiffness"][0] == 1) and np.allclose(L["stiffness"][1:11], 1) and np.allclose(L["stiffness"][11:21], 0.5)
    assert np.allclose(L["stiffness"][21:], 0.5) and np.allclose(L["grip"][1:], 0.2)    # held through the settle
    assert L.meta["stiffness_groups"][1] == "R_arm" and L.meta["grip_channels"][-1] == "L_little"
    assert {a["name"] for a in L.meta["actuators"]} == set(L.meta["actuator_names"])


def test_motion_npz_with_channels(task, tmp_path):
    env = Env(task, overrides=NOOBJ)
    q = env.info["init_targets"]
    T = 12
    np.savez(tmp_path / "motion.npz", targets=np.tile(q, (T, 1)), actuator_names=np.array(env.info["actuator_names"]),
             stiffness=np.full((T, 6), 0.7), grip=np.full((T, 10), 0.4))
    log = run_policy(task, load_policy(tmp_path / "motion.npz"), tmp_path / "run", env=env)
    assert log.meta["error"] is None and log.meta["policy_end_frame"] == T
    assert np.allclose(log["stiffness"][1:], 0.7) and np.allclose(log["grip"][1:], 0.4)
    np.savez(tmp_path / "bad.npz", targets=np.tile(q, (T, 1)), stiffness=np.ones((T, 5)))
    log = run_policy(task, load_policy(tmp_path / "bad.npz"), tmp_path / "bad", env=env)
    assert log.meta["error"] and "stiffness" in log.meta["error"]
