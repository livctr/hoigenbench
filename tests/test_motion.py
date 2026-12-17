"""Motion primitives (hoigenbench.agents.reference.motion): profiles, the rubric-exact metrics, the coarticulation
Timeline, the hand synergy and an offline reach-to-grasp plan on the real scene (no simulation steps)."""
import math

import numpy as np
import pytest

from hoigenbench.agents.reference import grasps as G
from hoigenbench.agents.reference import motion as M

HZ = 60.0


def _minjerk_track(dist=0.3, T=1.2, pad=0.5, hz=HZ):
    t = np.arange(0.0, T + 2 * pad, 1.0 / hz)
    u = np.clip((t - pad) / T, 0.0, 1.0)
    x = dist * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
    p = np.zeros((len(t), 3))
    p[:, 0] = x
    lo, hi = int(round(pad * hz)), int(round((pad + T) * hz))
    return p, lo, hi


def test_profiles():
    assert M.minjerk(0.0) == 0.0 and M.minjerk(1.0) == 1.0 and abs(M.minjerk(0.5) - 0.5) < 1e-12
    f = M.transport_profile(0.38)
    u = np.linspace(0, 1, 2001)
    s = np.array([f(x) for x in u])
    assert abs(s[0]) < 1e-12 and abs(s[-1] - 1.0) < 1e-9 and np.all(np.diff(s) >= -1e-12)
    v = np.gradient(s, u)
    assert abs(u[v.argmax()] - 0.38) < 0.01          # time to peak speed (human reach-to-grasp: 34-45 %)
    assert abs(M.mga_width(0.068) - 0.086) < 1e-9     # MGA = 0.75 D + 35 mm
    assert abs(M.mga_timing(0.2) - 0.66) < 1e-9 and abs(M.mga_timing(0.4) - 0.73) < 1e-9


def test_metrics_match_reference_values():
    p, lo, hi = _minjerk_track()
    assert abs(M.path_ratio(p[lo:hi + 1]) - 1.0) < 1e-6
    ld = M.ldlj(p, HZ, lo, hi)
    assert -6.0 < ld < -5.0                          # ideal minimum jerk: -5.32 (8 Hz low-pass shifts it a little)
    # two sub-movements (stop-and-go) in one window: clearly less smooth
    p2, lo2, hi2 = _minjerk_track(dist=0.15, T=0.6, pad=0.5)
    tail = p2[lo2:hi2 + 1] + p2[hi2]
    q = np.vstack([p2[:hi2 + 1], np.repeat(p2[hi2:hi2 + 1], 20, 0), tail, np.repeat(tail[-1:], 30, 0)])
    hi_q = hi2 + 20 + len(tail)
    assert M.ldlj(q, HZ, lo2, hi_q) < ld - 1.0
    # semicircle path ratio pi / 2
    th = np.linspace(0, math.pi, 400)
    arc = np.stack([np.cos(th), np.sin(th), 0 * th], 1)
    assert abs(M.path_ratio(arc) - math.pi / 2) < 1e-3
    r = M.reach_metrics(p, HZ, lo, hi)
    assert r["M6_full"] and r["M7_pass"] and r["n_speed_peaks"] == 1


class _Pol:
    def __init__(self, names):
        self.names = list(names)
        self.idx = {n: i for i, n in enumerate(names)}


def test_timeline_overlap_is_continuous():
    pol = _Pol(["a", "b"])
    tl = M.Timeline()
    tl.add(M.MoveTrack(pol, {"a": 1.0}, 1.0))
    t2 = tl.add(M.MoveTrack(pol, {"a": 0.0, "b": 1.0}, 1.0), overlap=0.4)
    assert abs(t2 - 0.6) < 1e-12 and abs(tl.duration - 1.6) < 1e-12
    base = np.zeros(2)
    ts = np.arange(0, tl.duration + 1e-9, 1 / HZ)
    vals = []
    for t in ts:
        base = tl.sample(t, base)
        vals.append(base.copy())
    vals = np.array(vals)
    assert np.max(np.abs(np.diff(vals[:, 0]))) < 0.05          # no jump where the second track takes over
    assert abs(vals[-1, 0]) < 1e-6 and abs(vals[-1, 1] - 1.0) < 1e-6
    assert vals[:, 0].max() < 1.0                               # coarticulated: "a" turns back before reaching 1


@pytest.fixture(scope="module")
def scene_pol(tmp_path_factory):
    from hoigenbench.agents.reference.assisted.devtools import make_env
    from hoigenbench.agents.reference.drink_water_scripted import Policy
    _, env = make_env(no_water=True, workdir=tmp_path_factory.mktemp("motion"))
    obs = env.reset()
    pol = Policy(env.info)
    pol.obs = obs
    return pol


def test_hand_synergy_aperture(scene_pol):
    pol = scene_pol
    syn = M.HandSynergy.from_grasp(1, "L", 0.034, thumb="natural")
    k = pol.kin
    k.d.qpos[:] = M.commanded_qpos(pol)
    k.fk()
    w = [syn.aperture_m(k, a) for a in (-1.0, 0.0, 0.5, 1.0)]
    assert w[0] >= w[1] > w[2] > w[3]                           # the aperture closes as a grows
    a = syn.a_for_width(k, M.mga_width(0.068), -1.0, 0.9)
    assert abs(syn.aperture_m(k, a) - M.mga_width(0.068)) < 0.004
    assert set(syn.keys) == set(G.shape(1, "L", 0.034, close=0.0, thumb="natural"))


def test_plan_reach_to_grasp_offline(scene_pol):
    """One reach from the lap to the bottle: accurate goal IK, clears the table edge (wrist and fingertips), one speed
    peak at ~38 % of the transport, the aperture peak at the MGA width."""
    pol = scene_pol
    bp, bR = pol.op("bottle")
    syn = M.HandSynergy.from_grasp(1, "L", 0.034, thumb="natural")
    ap = G.approach(1, "L", bR[:, 2], bp, 0.034, region=(0.05, 205.0), standoff=0.04, press=0.006)
    from hoigenbench.agents.reference.drink_water_scripted import frame_from
    z_T = pol.C["table"]["z_top"]
    lean = {"Spine1_flex": pol.tgt[pol.idx["Spine1_flex"]] + 0.15, "Spine2_flex": 0.08}
    plan = M.plan_reach_to_grasp(pol, "L", ap, syn, size=0.068, T=1.8, extra=lean, extra_win=(0.0, 0.8),
                                 vias=[pol.lp("LeftHand") + np.array([0.0, -0.05, 0.08])],
                                 clear_boxes=[(-0.6, 0.6, -0.02, 0.05, z_T + 0.02)], clear_from=0.15,
                                 R_mid=frame_from([1, 0, 0], [0, 0, -1], [0.1, 0.35, 0.93], [1, 0, 0]), r_mid_at=0.25)
    info = plan.info
    assert info["ik_goal_err_mm"] < 2.0 and info["ik_path_max_err_mm"] < 5.0
    assert info["clear_violation_mm"] == 0.0
    assert abs(info["aperture_peak_m"] - M.mga_width(0.068)) < 0.004
    t, sp = plan.wrist_speed_profile(HZ)
    from scipy.signal import find_peaks
    pk, _ = find_peaks(sp, prominence=0.05 * sp.max())
    assert len(pk) == 1 and 0.3 < t[pk[0]] / plan.T < 0.5
    # time-only sampling is continuous and ends at the planned arm goal
    v0, v1 = plan.sample(0.0), plan.sample(plan.duration)
    assert np.all(np.isfinite(v0)) and np.allclose(v1[plan.arm_idx], plan.Q[-1], atol=1e-6)
