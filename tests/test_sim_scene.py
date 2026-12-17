"""Scene composer: compile, entity map, constants, cameras, overrides, errors, standalone XML."""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hoigenbench.sim.env import Env
from hoigenbench.sim.scene import build_scene, merged_spec

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.drink_water_v1 import task_v1  # noqa: E402  (drink_water task version 1: c000, body v2)


@pytest.fixture(scope="module")
def task():
    return task_v1()


@pytest.fixture(scope="module")
def scene(task):
    return build_scene(task, overrides={"scene": {"objects": []}, "body": {"hand": "v1", "pads": "off"}})   # v1-hand layout


def test_compiles_without_objects(scene):
    m = scene.model
    assert m.opt.timestep == pytest.approx(0.002)
    assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    for cam in ("cam_front", "cam_side", "cam_top", "cam_hands"):
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam) >= 0
    s = scene.summary()
    json.dumps(s)
    assert s["n_links"] == 53 and s["n_joints"] == 90 and s["nu"] == 90 and s["hand"] == "v1"


def test_entities(scene):
    E = scene.entities
    assert E[:53] == scene.link_names
    assert "table" in E and "chair" in E and E[-1] == "floor"
    m = scene.model
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        e = scene.geom_entity[g]
        name = m.body(b).name
        if name in scene.link_names:
            assert E[e] == name
        elif name in ("table", "chair"):
            assert E[e] == name
        elif m.geom(g).name == "floor":
            assert E[e] == "floor"


def test_constants(scene):
    c = scene.constants
    assert c["task"] == "drink_water"
    assert c["world"]["subject_facing"] == [0, 1, 0] and c["world"]["gravity"] == pytest.approx(-9.81)
    assert c["table"]["z_top"] == pytest.approx(0.74) and c["table"]["entity"] == "table"
    assert len(c["table"]["polygon"]) == 4 and c["table"]["thickness"] == pytest.approx(0.03)
    poly = np.array(c["table"]["polygon"])
    assert poly[:, 1].min() == pytest.approx(0.0)                     # near edge at y = 0
    area = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    assert area > 0                                                    # counter-clockwise
    assert c["chair"]["entity"] == "chair" and c["chair"]["z_seat"] > 0.3
    assert c["subject"]["mass_kg"] == pytest.approx(62.24, abs=0.05)
    assert c["cameras"] == ["cam_front", "cam_side", "cam_top", "cam_hands"]
    assert c["objects"] == {}
    json.dumps(c)


def test_pose_seated(scene):
    info = scene.pose_info
    assert info["feet_flat_on_floor"]
    assert all(70 < a < 95 for a in info["hip_flexion_deg"].values())
    assert info["knee_front_y"] > 0.0                                  # knees under the table
    assert info["table_underside_clearance_m"] > 0.05
    assert max(info["wrist_z"].values()) < scene.constants["table"]["z_top"] - 0.05
    q = scene.init_ctrl
    assert np.all(q >= scene.ctrlrange[:, 0]) and np.all(q <= scene.ctrlrange[:, 1])


def test_unknown_type_raises(task):
    with pytest.raises(ValueError, match="unknown type 'no_such_thing'"):
        build_scene(task, overrides={"objects": [{"name": "x", "type": "no_such_thing", "on_table": [0, 0.2]}]})


def test_overrides_merge(task):
    spec = merged_spec(task, {"objects": [], "episode": {"duration_s": 5}})
    assert spec["scene"]["objects"] == [] and spec["episode"]["duration_s"] == 5
    assert spec["episode"]["control_hz"] == 60 and len(spec["scene"]["furniture"]) == 2


def test_standalone_xml(task, scene, tmp_path):
    env = Env(task, scene=scene, workdir=tmp_path)
    m2 = mujoco.MjModel.from_xml_path(env.scene_xml_path)
    assert m2.nq == scene.model.nq and m2.nu == scene.model.nu and m2.nkey == 1
    d2 = mujoco.MjData(m2)
    mujoco.mj_resetDataKeyframe(m2, d2, 0)
    q, _, c = scene.initial_state()
    assert np.allclose(d2.qpos, q, atol=1e-7) and np.allclose(d2.ctrl, c, atol=1e-7)
