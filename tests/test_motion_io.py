"""hoigenbench.motion_io: save_motion / load_motion round trip on a tiny synthetic motion, the accessors, and (when the
repo's motions/ folder is present) one real motion file. No simulator."""
from pathlib import Path

import numpy as np
import pytest

from hoigenbench.motion_io import FORMAT, VERSION, load_motion, save_motion

REPO = Path(__file__).resolve().parents[1]


def synthetic(T=5):
    rng = np.random.default_rng(0)
    q = rng.normal(size=(T, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    arrays = {
        "t": np.arange(T, dtype=np.float64) / 30.0, "src_frame": np.arange(T, dtype=np.int32) * 2,
        "root_pos": rng.normal(size=(T, 3)).astype(np.float32), "root_quat": q,
        "qpos": rng.normal(size=(T, 2)).astype(np.float32), "joint_names": np.array(["R_elbow_flex", "L_elbow_flex"]),
        "joint_ranges": np.array([[0.0, 2.5], [0.0, 2.5]], np.float32),
        "link_pos": rng.normal(size=(T, 2, 3)).astype(np.float32),
        "link_quat": np.repeat(q[:, None], 2, axis=1), "link_names": np.array(["Hips", "RightHand"]),
        "link_parents": np.array([-1, 0], np.int16),
        "obj_pos": rng.normal(size=(T, 1, 3)).astype(np.float32), "obj_quat": q[:, None].copy(),
        "object_names": np.array(["bottle"]),
        "obj_joint_q": np.linspace(0, 1, T, dtype=np.float32)[:, None], "obj_joint_names": np.array(["cap"]),
        "grip": np.zeros((T, 10), np.float32), "grip_channels": np.array([f"g{i}" for i in range(10)]),
        "stiffness": np.ones((T, 6), np.float32), "stiffness_groups": np.array([f"s{i}" for i in range(6)]),
        "contact_pairs": np.array([[1, 2], [0, 3]], np.int16),
        "contact_force": np.array([[0.0, 1.0], [2.0, 0.0], [0.4, 0.0], [3.0, 5.0], [0.0, 0.0]], np.float32)[:T],
        "entity_names": np.array(["Hips", "RightHand", "bottle", "chair"]),
        "extra/thread_angle": np.linspace(0, 3, T, dtype=np.float32),
        "verts/towel": rng.normal(size=(T, 3, 3)).astype(np.float32), "verts_idx/towel": np.array([0, 5, 9], np.int32),
    }
    return arrays, {"task": "synthetic", "fps": 30.0, "score": {"total": 12.5}}


def test_round_trip(tmp_path):
    arrays, meta = synthetic()
    p = tmp_path / "m" / "synthetic.npz"
    size = save_motion(p, arrays, meta)
    assert size == p.stat().st_size > 0
    m = load_motion(p)
    assert m.meta["format"] == FORMAT and m.meta["version"] == VERSION and m.meta["score"]["total"] == 12.5
    assert m.task == "synthetic" and m.fps == 30.0 and m.T == 5
    assert m.duration_s == pytest.approx(4 / 30.0)
    for k in ("t", "src_frame", "root_pos", "root_quat", "qpos", "joint_ranges", "link_pos", "link_quat",
              "link_parents", "obj_pos", "obj_quat", "obj_joint_q", "grip", "stiffness", "contact_pairs",
              "contact_force"):
        a = getattr(m, k)
        np.testing.assert_array_equal(a, arrays[k], err_msg=k)
        assert a.dtype == arrays[k].dtype, k
        assert a.ndim < 2 or a.flags["C_CONTIGUOUS"], k
    assert m.joint_names == ["R_elbow_flex", "L_elbow_flex"] and m.entity_names[2] == "bottle"
    np.testing.assert_array_equal(m.extra["thread_angle"], arrays["extra/thread_angle"])
    np.testing.assert_array_equal(m.verts["towel"], arrays["verts/towel"])
    np.testing.assert_array_equal(m.verts_idx["towel"], arrays["verts_idx/towel"])
    # accessors
    pos, quat = m.link("RightHand")
    np.testing.assert_array_equal(pos, arrays["link_pos"][:, 1])
    np.testing.assert_array_equal(m.obj("bottle")[0], arrays["obj_pos"][:, 0])
    np.testing.assert_array_equal(m.obj_joint("cap"), arrays["obj_joint_q"][:, 0])
    assert m.frame_at(2.1 / 30.0) == 2
    np.testing.assert_allclose(m.contact_force_between("RightHand", "bottle"), [0.0, 2.0, 0.4, 3.0, 0.0])
    np.testing.assert_allclose(m.contact_force_between("Hips"), [1.0, 0.0, 0.0, 5.0, 0.0])
    assert m.touching("RightHand", "bottle").tolist() == [False, True, False, True, False]


def test_deterministic_bytes(tmp_path):
    arrays, meta = synthetic()
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    save_motion(a, arrays, meta)
    save_motion(b, arrays, meta)
    assert a.read_bytes() == b.read_bytes()


def test_rejects_object_arrays_and_foreign_files(tmp_path):
    arrays, meta = synthetic()
    with pytest.raises(TypeError):
        save_motion(tmp_path / "x.npz", {**arrays, "bad": np.array([{"a": 1}], dtype=object)}, meta)
    np.savez(tmp_path / "plain.npz", meta=np.array('{"format": "other"}'), t=np.zeros(2))
    with pytest.raises(ValueError):
        load_motion(tmp_path / "plain.npz")


def test_real_motion_file():
    files = sorted((REPO / "motions").glob("*.npz"))
    if not files:
        pytest.skip("no motions/*.npz in this checkout")
    p = next((f for f in files if f.stem == "drink_water"), files[0])
    m = load_motion(p)
    assert m.task == p.stem and m.T > 1 and m.fps > 0
    assert np.all(np.diff(m.t) > 0)
    J, L, O = len(m.joint_names), len(m.link_names), len(m.object_names)
    assert m.qpos.shape == (m.T, J) and m.joint_ranges.shape == (J, 2)
    assert m.link_pos.shape == (m.T, L, 3) and m.link_quat.shape == (m.T, L, 4)
    assert m.obj_pos.shape == (m.T, O, 3) and m.obj_quat.shape == (m.T, O, 4)
    assert m.contact_force.shape == (m.T, len(m.contact_pairs))
    assert np.allclose(np.linalg.norm(m.link_quat, axis=-1), 1.0, atol=1e-3)
    assert np.isfinite(m.link_pos).all() and np.isfinite(m.qpos).all()
    hand, _ = m.link("RightHand")
    assert hand.shape == (m.T, 3)
