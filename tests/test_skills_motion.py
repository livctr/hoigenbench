"""hoigenbench.skills.motion: profiles, PoseTrack / JointTrack continuity with overlapping segments and shift_goal.
No scene (pure numpy): the continuity claims are checked at 1 kHz around every segment start / end."""
from __future__ import annotations

import numpy as np

from hoigenbench.skills.kin import expmap, rotvec
from hoigenbench.skills.motion import (Blender, JointTrack, PoseTrack, bell, bell_vel, mga_timing, mga_width, minjerk,
                                       profile_fns, reach_duration)


def _track():
    tr = PoseTrack(np.array([0.10, -0.20, 0.65]), np.eye(3))
    t1 = tr.add(0.0, 0.7, p=[0.12, -0.12, 0.86], label="up")
    t2 = tr.add(0.35, 1.2, p=[0.10, 0.10, 0.80], R=expmap([0.0, 0.4, -0.6]), label="over", profile="bell")
    tr.add(t2 - 0.3, 0.6, p=[0.11, 0.12, 0.78], R=expmap([0.1, 0.45, -0.6]), label="in")
    tr.shift_goal(np.array([0.006, -0.004, 0.002]), from_t=1.1, T=0.3)           # a mid-flight correction
    return tr, (t1, t2)


def test_bell_profile():
    u = np.linspace(0, 1, 20001)
    v = np.array([bell_vel(x) for x in u])
    assert abs(u[np.argmax(v)] - 0.38) < 1e-3                        # peak speed at 38 %
    assert bell(0.0) == 0.0 and abs(bell(1.0) - 1.0) < 1e-12
    s = np.array([bell(x) for x in u])
    assert np.all(np.diff(s) >= -1e-12)                              # monotone
    assert np.allclose(np.gradient(s, u)[100:-100], v[100:-100], atol=2e-3)
    assert v[0] == 0.0 and v[-1] == 0.0 and bell_vel(1e-3) < 1e-4    # zero speed and acceleration at both ends
    assert abs(bell(0.5, tpv=0.5) - 0.5) < 1e-9


def test_helpers():
    assert abs(reach_duration(0.5) - 1.9) < 1e-12
    assert abs(mga_width(0.068) - 0.086) < 1e-12
    assert 0.6 <= mga_timing(0.3) <= 0.76
    f, fv = profile_fns("bell:0.45")
    assert abs(f(1.0) - 1.0) < 1e-12 and fv(0.0) == 0.0


def test_posetrack_end_pose_exact():
    tr, _ = _track()
    p, R = tr.at(10.0)
    assert np.allclose(p, tr.p_end) and np.allclose(R, tr.R_end)
    assert np.allclose(tr.p_end, np.array([0.11, 0.12, 0.78]) + [0.006, -0.004, 0.002])
    p0, R0 = tr.at(0.0)
    assert np.allclose(p0, tr.p0) and np.allclose(R0, np.eye(3))
    assert abs(tr.t_end - max(s.t1 for s in tr.segments)) < 1e-12


def test_posetrack_no_velocity_or_acceleration_jumps():
    """At every segment start / end the one-sided velocities and accelerations agree (C2), and over the whole track the
    sampled velocity changes by no more than the peak acceleration x dt between 1 ms samples."""
    tr, _ = _track()
    eps = 1e-5
    joins = sorted({s.t0 for s in tr.segments} | {s.t1 for s in tr.segments})
    for t in joins:
        v_minus, v_plus = tr.vel(t - eps), tr.vel(t + eps)
        assert np.linalg.norm(v_plus - v_minus) < 1e-3, (t, v_minus, v_plus)
        a_minus = (tr.vel(t - eps) - tr.vel(t - 2 * eps)) / eps
        a_plus = (tr.vel(t + 2 * eps) - tr.vel(t + eps)) / eps
        assert np.linalg.norm(a_plus - a_minus) < 0.05, (t, a_minus, a_plus)
    dt = 1e-3
    ts = np.arange(-0.1, tr.t_end + 0.1, dt)
    P = np.array([tr.at(t)[0] for t in ts])
    V = np.diff(P, axis=0) / dt
    A = np.diff(V, axis=0) / dt
    assert np.max(np.linalg.norm(np.diff(V, axis=0), axis=1)) <= np.max(np.linalg.norm(A, axis=1)) * dt + 1e-9
    assert np.max(np.linalg.norm(A, axis=1)) < 6.0                   # m/s^2: no spikes (smooth profiles only)
    Va = np.array([tr.vel(t) for t in ts[:-1] + dt / 2])             # analytic velocity matches the samples
    assert np.max(np.linalg.norm(Va - V, axis=1)) < 1e-3
    assert np.linalg.norm(tr.vel(-0.05)) == 0.0 and np.linalg.norm(tr.vel(tr.t_end + 0.05)) == 0.0


def test_posetrack_rotation_continuous():
    tr, _ = _track()
    dt = 1e-3
    ts = np.arange(0.0, tr.t_end + 0.05, dt)
    W = np.array([tr.omega(t) for t in ts])
    assert np.max(np.linalg.norm(np.diff(W, axis=0), axis=1)) < 0.05       # rad/s per ms
    for t in sorted({s.t0 for s in tr.segments} | {s.t1 for s in tr.segments}):
        assert np.linalg.norm(tr.omega(t + 2e-4, 1e-4) - tr.omega(t - 2e-4, 1e-4)) < 0.02


def test_shift_goal_blends_without_stop():
    """A correction while moving: the speed never dips to 0 between the original start and end (no stop-and-go)."""
    tr = PoseTrack(np.zeros(3), np.eye(3))
    tr.add(0.0, 1.0, p=[0.3, 0.0, 0.0])
    tr.shift_goal(np.array([0.0, 0.03, 0.0]), from_t=0.5, T=0.4)
    sp = np.array([tr.speed(t) for t in np.arange(0.10, 0.86, 0.01)])
    assert sp.min() > 0.02
    assert np.allclose(tr.at(2.0)[0], [0.3, 0.03, 0.0])
    tr.shift_goal(np.zeros(3), from_t=1.0, T=0.3)                   # a zero correction adds nothing
    assert len(tr.segments) == 2


def test_cancel_rebase_shift():
    tr, _ = _track()
    samples = [tr.at(t)[0] for t in (0.2, 0.6, 1.0)]
    n = len(tr.segments)
    tr.rebase(0.8)                                                    # folds the finished "up" segment
    assert len(tr.segments) == n - 1
    for t, p in zip((0.2, 0.6, 1.0), samples):
        if t >= 0.8:
            assert np.allclose(tr.at(t)[0], p)
    tr2, _ = _track()
    dropped = tr2.cancel_after(1.0)
    assert dropped == 2                                               # "in" (t0 1.25) and the shift (t0 1.1)
    assert np.allclose(tr2.at(0.9)[0], _track()[0].at(0.9)[0])
    tr3, _ = _track()
    tr3.shift(0.5, after=0.3)
    assert np.allclose(tr3.at(0.3)[0], _track()[0].at(0.3)[0])


def test_jointtrack_continuity_and_end():
    q0 = {"a": 0.0, "b": 1.0}
    jt = JointTrack(q0)
    t1 = jt.add(0.0, 1.0, {"a": 1.0}, "first")
    jt.add(t1 - 0.4, 0.8, {"a": 0.5, "b": 0.0, "c": 2.0}, "second", profile="bell")
    assert jt.at(5.0) == {"a": 0.5, "b": 0.0, "c": 2.0}
    assert jt.q_end == {"a": 0.5, "b": 0.0, "c": 2.0}
    eps = 1e-5
    for t in (0.0, 0.6, 1.0, 1.4):
        vm, vp = jt.vel(t - eps), jt.vel(t + eps)
        assert all(abs(vm[k] - vp[k]) < 1e-3 for k in vm)
    ts = np.arange(0, 1.6, 1e-3)
    A = np.array([jt.at(t)["a"] for t in ts])
    assert np.max(np.abs(np.diff(A, 2))) < 3e-5                    # acceleration < 30 rad/s^2 (per ms^2)
    assert np.max(np.abs(np.diff(A, 3))) < 1e-6                    # bounded jerk (< 1000 rad/s^3): C2, no acceleration steps


def test_blender():
    bl = Blender()
    bl.fade(["x"], 1.0, 0.5)
    assert bl.mix("x", 0.0, 1.0, 0.9) == 0.0 and bl.mix("x", 0.0, 1.0, 1.6) == 1.0
    assert abs(bl.mix("x", 0.0, 1.0, 1.25) - minjerk(0.5)) < 1e-12
    assert bl.weight("y", 0.0) == 1.0


def test_rotvec_expmap_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        w = rng.normal(size=3)
        w *= rng.uniform(0, 3.1) / np.linalg.norm(w)
        assert np.allclose(rotvec(expmap(w)), w, atol=1e-6)


def test_retime_one_bell_same_path():
    """PoseTrack.retime: three overlapping submovements re-timed as one movement keep their end pose and their path
    (sampled positions lie on the original path) and have a single speed peak."""
    from scipy.signal import find_peaks
    from hoigenbench.skills.motion import PoseTrack

    def build():
        tr = PoseTrack(np.zeros(3), np.eye(3))
        tr.add(0.0, 0.675, p=[0.05, -0.05, 0.2])
        tr.add(0.45, 0.54, p=[0.15, 0.25, 0.15])
        te = tr.add(0.87, 0.63, p=[0.18, 0.33, 0.12])
        return tr, te
    raw, te = build()
    rt, _ = build()
    rt.retime(0.0, te, "bell:0.42")
    ts = np.arange(0.0, te + 1e-9, 1 / 240)
    P0 = np.array([raw.at(t)[0] for t in ts])
    P1 = np.array([rt.at(t)[0] for t in ts])
    assert np.allclose(P1[-1], [0.18, 0.33, 0.12], atol=1e-9)
    Pf = np.array([raw.at(t)[0] for t in np.arange(0.0, te + 1e-9, 1 / 2000)])
    d = np.min(np.linalg.norm(P1[:, None, :] - Pf[None, :, :], axis=2), axis=1)
    assert d.max() < 2e-3                                  # on the original path
    v0 = np.linalg.norm(np.gradient(P0, 1 / 240, axis=0), axis=1)
    v1 = np.linalg.norm(np.gradient(P1, 1 / 240, axis=0), axis=1)
    assert len(find_peaks(v0, prominence=0.05 * v0.max())[0]) >= 2
    assert len(find_peaks(v1, prominence=0.05 * v1.max())[0]) == 1
