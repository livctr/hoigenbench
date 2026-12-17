"""Assisted manipulation (hoigenbench.sim.assist): off by default; when on, the holders leave every existing id alone,
the assist state is logged and snapshots restore it exactly."""
import numpy as np

from hoigenbench.sim.env import Env, no_water_overrides
from hoigenbench.tasks import load_task


def test_assist_off_by_default():
    task = load_task("drink_water")
    env = Env(task, overrides=no_water_overrides(task))
    assert env.assist is None and env.info["assist"] is None
    assert "assist_bottle" not in env.scene.xml


def test_assist_scene_and_snapshot(tmp_path):
    task = load_task("drink_water")
    base = Env(task, overrides=no_water_overrides(task))
    env = Env(task, overrides=no_water_overrides(task, {"assist": True}))
    m0, m = base.model, env.model
    assert (m.ngeom, m.nq, m.nu, m.nbody, m.neq) == (m0.ngeom, m0.nq, m0.nu, m0.nbody + 2, m0.neq + 6)
    assert all(m.body(i).name == m0.body(i).name for i in range(m0.nbody))
    assert env.info["assist"]["touch_N"] == 0.5
    a = env.info["init_targets"]

    obs = env.reset()
    env.assist.cfg["off_ticks"] = 10 ** 6            # the hand is not really grasping: never let go in this test
    env.assist._take("bottle", "L")                  # as if the left hand had grasped it: the bottle follows the hand
    assert env.assist.extra(m, env.data) == {"assist_bottle": 1.0, "assist_cap": 0.0}
    for _ in range(10):
        obs = env.step(a)
    snap = env.save_snapshot(tmp_path / "s.npz", obs)
    ref = []
    for _ in range(20):
        env.step(a)
        ref.append(env.data.qpos.copy())
    env.restore(snap)
    assert env.assist.held["bottle"].owner == "L" and env.assist.held["bottle"].mode == "follow"
    for k in range(20):
        env.step(a)
        assert np.array_equal(env.data.qpos, ref[k]), k


def test_rescrew_catches_and_seats():
    """A pinched free cap brought near the neck is guided onto the thread start, turns with the hand (here a faked
    steady CW hand twist), catches the thread and screws down to the seat."""
    import mujoco
    from hoigenbench.agents.reference.assisted.devtools import CapOff, HoldBottle, make_env
    from hoigenbench.sim.objects._geom import quat_to_mat
    task, env = make_env(no_water=True, scaffolds=[CapOff(), HoldBottle([-0.17, 0.20, 0.74], t0=0.0, T=0.05)])
    m, d = env.model, env.data
    a = env.info["init_targets"]
    env.reset()
    A = env.assist
    A.cfg["off_ticks"] = 10 ** 6                              # no real fingers on the cap in this test
    for _ in range(6):
        env.step(a)
    # the cap 5 mm above the thread start, centred and aligned
    pb, qb = d.xpos[m.body("bottle").id].copy(), d.xquat[m.body("bottle").id].copy()
    j = m.joint("cap_free").id
    qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
    d.qpos[qa:qa + 3] = pb + quat_to_mat(qb) @ np.array([0, 0, A.h_free + 0.005])
    d.qpos[qa + 3:qa + 7] = qb
    d.qvel[va:va + 6] = 0.0
    mujoco.mj_forward(m, d)
    hand = A.b_hand["R"]
    real = A._twist_rate
    A._twist_rate = lambda body: -1.5 if body == hand else real(body)    # the right hand turning CW at 1.5 rad/s
    A._take("cap", "R")
    assert A.held["cap"].mode == "guide"
    modes = set()
    for _ in range(int(7.0 * env.control_hz)):
        env.step(a)
        modes.add(A.held["cap"].mode)
        if A.thread.engaged and abs(A._cap_rel()[0][2] - A.h_seat) < 0.0003:
            break
    assert {"guide", "start", "thread"} <= modes, modes
    assert A.thread.engaged
    assert abs(A._cap_rel()[0][2] - A.h_seat) < 0.0003, A._cap_rel()[0][2] - A.h_seat


def test_unscrewed_cap_is_left_to_the_fingers():
    """When the thread lets go, the free cap is held by the pinch alone: no weld or holder constrains it (a 3 g cap
    under any constraint closed stiff loops the solver could not resolve)."""
    from hoigenbench.agents.reference.assisted.devtools import HoldBottle, make_env
    task, env = make_env(no_water=True, scaffolds=[HoldBottle([-0.17, 0.20, 0.74], t0=0.0, T=0.05)])
    a = env.info["init_targets"]
    env.reset()
    A = env.assist
    A.cfg["off_ticks"] = 10 ** 6
    for _ in range(6):
        env.step(a)
    hand = A.b_hand["R"]
    real_rate = A._twist_rate
    A._twist_rate = lambda body: 2.0 if body == hand else real_rate(body)      # CCW: unscrewing
    A._take("cap", "R")
    assert A.held["cap"].mode == "thread"
    from hoigenbench.sim.objects._geom import quat_to_mat
    modes, d = [], env.data
    for _ in range(int(6.0 * env.control_hz)):
        env.step(a)
        h = A.held["cap"]
        modes.append(h.mode)
        if h.mode == "liftoff":                     # the hand pulls along the axis: its grip on the cap moves up
            h.off_p = h.off_p + 0.0005 * (quat_to_mat(d.xquat[hand]).T @ A._axis())
        if h.mode == "follow":
            break
    assert "liftoff" in modes and not A.thread.engaged and A.held["cap"].mode == "follow", modes[-5:]
    assert A._cap_rel()[0][2] >= A.h_free + 0.017
    d = env.data
    assert d.eq_active[A.holder["cap"][1]] == 0
    assert all(d.eq_active[A.hand_weld[(s, "cap")]] == 0 for s in ("L", "R"))
