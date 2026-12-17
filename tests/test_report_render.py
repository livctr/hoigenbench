"""Renderer, scene views, keyframe strips and video on a toy MJCF (no dependency on the sim package)."""
import os

os.environ.setdefault("MUJOCO_GL", "egl")

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from hoigenbench.report.render import (Renderer, VideoWriter, annotate, keyframe_strip, render_scene_views,
                                       save_png, visual_xml)


def toy_model(styled: bool = True) -> mujoco.MjModel:
    v = visual_xml(floor=True) if styled else {"visual": "", "asset": "", "worldbody":
                                                '<geom name="floor" type="plane" size="2 2 0.05" rgba=".7 .7 .7 1"/>'}
    xml = f"""
    <mujoco model="toy">
      <visual>{v['visual']}</visual>
      <asset>{v['asset']}</asset>
      <worldbody>
        {v['worldbody']}
        <camera name="cam_front" pos="0 -1.6 0.9" xyaxes="1 0 0 0 0.45 0.9"/>
        <camera name="cam_top" pos="0 0 2.2" xyaxes="1 0 0 0 1 0"/>
        <body name="table" pos="0 0.2 0.37">
          <geom type="box" size="0.4 0.3 0.02" pos="0 0 0.35" rgba="0.55 0.42 0.3 1"/>
        </body>
        <body name="ball" pos="0 0.2 1.0">
          <freejoint/>
          <geom type="sphere" size="0.06" rgba="0.2 0.45 0.85 1"/>
        </body>
      </worldbody>
    </mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


@pytest.mark.parametrize("styled", [True, False])
def test_render_named_camera(styled):
    m = toy_model(styled)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    with Renderer(m, 320, 240) as r:
        img = r.render(d, "cam_front")
        top = r.render(d, "cam_top")
        free = r.render(d, None)
    for a in (img, top, free):
        assert a.shape == (240, 320, 3) and a.dtype == np.uint8
        assert a.std() > 5, "image is flat"
    # no black background: the top rows are sky (skybox or painted gradient), not 0
    assert img[:10].mean() > 60
    assert not np.array_equal(img, top)


def test_unknown_camera_raises():
    m = toy_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    with Renderer(m, 64, 48) as r, pytest.raises(KeyError, match="cam_front"):
        r.render(d, "nope")


def test_offscreen_buffer_grows():
    m = toy_model(styled=False)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    with Renderer(m, 1000, 700) as r:
        assert r.render(d, "cam_front").shape == (700, 1000, 3)


def test_render_scene_views(tmp_path):
    m = toy_model()
    scene = SimpleNamespace(model=m, constants={"cameras": ["cam_front", "cam_top"]})
    paths = render_scene_views(scene, tmp_path / "scene", width=160, height=120)
    assert [p.name for p in paths] == ["cam_front.png", "cam_top.png"]
    assert all(p.stat().st_size > 1000 for p in paths)


def test_keyframes_and_video(tmp_path):
    m = toy_model()
    d = mujoco.MjData(m)
    frames, labels = [], []
    with Renderer(m, 160, 128) as r, VideoWriter(tmp_path / "video_cam_front.mp4", fps=30) as vw:
        for k in range(30):
            mujoco.mj_step(m, d)
            img = r.render(d, "cam_front")
            vw.append(img)
            if k % 10 == 0:
                frames.append(img)
                labels.append(f"t = {d.time:.2f} s")
    strip = keyframe_strip(frames, labels)
    assert strip.shape[0] == 128 + 8 and strip.shape[1] == 3 * 160 + 4 * 4
    grid = keyframe_strip(frames, labels, ncols=2)
    assert grid.shape[0] == 2 * 128 + 3 * 4
    save_png(strip, tmp_path / "keyframes.png")
    assert (tmp_path / "keyframes.png").exists()
    assert (tmp_path / "video_cam_front.mp4").stat().st_size > 1000
    assert annotate(frames[0], "hello").shape == frames[0].shape
