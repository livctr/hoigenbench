"""Snapshots (dev tools): a resumed run continues bit for bit (full scene with water; the thread hook mid-blend after a
re-engagement), water <-> no-water restores, refusals, the no-water scene's mass, info keys of the official run."""
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest

from hoigenbench.sim.env import Env, SnapshotError, no_water_overrides, physics_state, set_physics_state
from hoigenbench.sim.objects._standalone import TABLE_Z, CapTurner, Gripper, Standalone, build_parts
from hoigenbench.sim.runner import run_policy
from hoigenbench.tasks import load_task


@pytest.fixture(scope="module")
def task():
    return load_task("drink_water")


class Wiggle:
    """Time-indexed (a pure function of obs["frame"]): arm targets, stiffness and grip all vary."""
    starts = []

    def __init__(self, info):
        self.q0 = np.asarray(info["init_targets"], float).copy()
        names = info["actuator_names"]
        self.idx = [i for i, n in enumerate(names) if n.startswith(("R_shoulder", "R_elbow", "L_shoulder"))]
        Wiggle.starts.append((info["start"], dict(info["dev_args"])))

    def act(self, obs):
        k = int(obs["frame"])
        q = self.q0.copy()
        q[self.idx] += 0.15 * np.sin(0.2 * k)
        return {"targets": q, "stiffness": np.full(6, 0.6 + 0.4 * np.cos(0.1 * k)),
                "grip": np.full(10, 0.3 + 0.2 * np.sin(0.15 * k))}


def _cmp(A, B, k0):
    n = min(B.T, A.T - k0)
    assert n > 10
    for key in ("t", "qpos", "link_pos", "obj_pos", "obj_quat", "particles", "stiffness", "grip"):
        if key in A.arrays:
            assert np.array_equal(A.arrays[key][k0:k0 + n], B.arrays[key][:n]), key
    for key in [k for k in A.arrays if k.startswith("extra/")]:
        assert np.array_equal(A.arrays[key][k0:k0 + n], B.arrays[key][:n], equal_nan=True), key
    ca, cb = A.arrays["contact_frame"], B.arrays["contact_frame"]
    sa, sb = (ca >= k0) & (ca < k0 + n), cb < n
    assert np.array_equal(A.arrays["contact_force"][sa], B.arrays["contact_force"][sb])


def test_resume_is_exact_with_water(task, tmp_path):
    Wiggle.starts.clear()
    A = run_policy(task, Wiggle, tmp_path / "A", max_seconds=0.6, save_at=[0.25, 0.0, 99.0])
    assert A.meta["snapshots"] == ["state_0.00.npz", "state_0.25.npz"]
    assert any("not written" in n for n in A.meta["notes"])
    B = run_policy(task, Wiggle, tmp_path / "B", start=tmp_path / "A" / "state_0.25.npz", max_seconds=0.35,
                   dev_args={"phase": "x"})
    assert B.meta["start_frame"] == 15 and B.t[0] == A.t[15]
    assert B.T == A.T - 15                                  # same end: 0.25 + 0.35 s, then the settle phase
    _cmp(A, B, 15)
    assert Wiggle.starts[0] == (None, {})
    st, dev = Wiggle.starts[1]
    assert st["frame"] == 15 and abs(st["t"] - A.t[15]) < 1e-12 and dev == {"phase": "x"}
    C = run_policy(task, Wiggle, tmp_path / "C", start=tmp_path / "A" / "state_0.00.npz", max_seconds=0.6)
    _cmp(A, C, 0)


def test_thread_state_mid_blend_is_exact():
    """Re-engage the thread (a cap resting on the thread start turned CW), snapshot during the relpose blend,
    continue in a fresh model: identical to the original."""
    def make():
        parts = build_parts([("threaded_bottle", "bottle", {"engaged": False, "fill_count": 0},
                              [0.0, 0.2, TABLE_Z], None)])
        return Standalone(parts, grippers=[Gripper("gb", "bottle", True)])

    sim = make()
    hook = sim.hooks[0]
    turner = CapTurner(sim)
    sim.step(100)
    turner.update()
    n = 0
    while not hook.engaged and n < 3000:
        turner.step(-1)
        n += 1
    assert hook.engaged and hook.n_engage == 1
    for _ in range(30):
        turner.step(-1)
    assert hook.blend is not None
    arrays, hs = physics_state(sim.model, sim.data, sim.hooks)
    sim2 = make()
    set_physics_state(sim2.model, sim2.data, arrays, json.loads(json.dumps(hs)), sim2.hooks)
    t2 = CapTurner(sim2)
    t2.yaw, t2._last = turner.yaw, turner._last
    qa, qb = [], []
    for _ in range(400):                                    # through the blend's end and on toward the seat
        turner.step(-1)
        t2.step(-1)
        qa.append(sim.data.qpos.copy())
        qb.append(sim2.data.qpos.copy())
    assert np.array_equal(np.array(qa), np.array(qb))
    assert hook.get_state(sim.model, sim.data) == sim2.hooks[0].get_state(sim2.model, sim2.data)


def test_water_and_no_water_restores(task, tmp_path):
    A = run_policy(task, Wiggle, tmp_path / "A", max_seconds=0.2, save_at=[0.1])
    dry = no_water_overrides(task)
    env = Env(task, overrides=dry, workdir=tmp_path / "dry")
    assert len(env.scene.particle_body) == 0
    obs = env.restore(tmp_path / "A" / "state_0.10.npz")
    assert any("dropped" in n for n in env.restore_notes)
    i = env.scene.object_names.index("bottle")
    assert np.allclose(obs["obj_pos"][i], A.arrays["obj_pos"][6, i], atol=1e-6)
    for _ in range(5):
        obs = env.step(obs["targets"])
    D = run_policy(task, Wiggle, tmp_path / "D", overrides=dry, max_seconds=0.2, save_at=[0.1])
    assert D.meta["no_water"] and "particles" not in D.arrays
    W = Env(task, workdir=tmp_path / "W")
    obs = W.restore(tmp_path / "D" / "state_0.10.npz")
    assert any("placed" in n for n in W.restore_notes)
    from hoigenbench.sim.objects._geom import inside_profile, quat_to_mat
    c = W.scene.constants["objects"]["bottle"]
    loc = (obs["particles"] - obs["obj_pos"][i]) @ quat_to_mat(obs["obj_quat"][i])
    assert inside_profile(loc, c["interior_profile"]).mean() > 0.97
    for _ in range(5):
        obs = W.step(obs["targets"])


def test_refusals_and_info(task, tmp_path):
    env = Env(task, overrides={"scene": {"objects": []}}, workdir=tmp_path)
    assert env.info["start"] is None and env.info["dev_args"] == {}
    run_policy(task, "null", tmp_path / "A", max_seconds=0.05, save_at=[0.0])
    with pytest.raises(SnapshotError, match="different scene"):
        env.restore(tmp_path / "A" / "state_0.00.npz")      # objects removed: another scene
    z = dict(np.load(tmp_path / "A" / "state_0.00.npz"))
    meta = json.loads(str(z["meta"]))
    meta["source_hash"], meta["base_hash"] = "0" * 16, "0" * 16
    z["meta"] = np.array(json.dumps(meta))
    np.savez(tmp_path / "old.npz", **z)
    with pytest.raises(SnapshotError, match="sources changed"):
        Env(task, workdir=tmp_path / "B").restore(tmp_path / "old.npz")


def test_no_water_bottle_mass(task):
    full, dry = Env(task).model, Env(task, overrides=no_water_overrides(task)).model
    tot = lambda m, names: sum(float(m.body_mass[m.body(n).id]) for n in names)
    bodies = ["bottle", "bottle_neck"]
    water = sum(float(full.body_mass[b]) for b in range(full.nbody) if (full.body(b).name or "").startswith("water_"))
    assert water > 0.05
    assert abs(tot(dry, bodies) - (tot(full, bodies) + water)) < 1e-6      # XML rounding of the particles
    assert full.body_ipos[full.body("bottle").id][2] > dry.body_ipos[dry.body("bottle").id][2]   # COM lower
