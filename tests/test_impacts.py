"""Tests for hoigenbench.validation.impacts (impact metrics, the refsafe audit, the step override). Light: no scene."""
import mujoco
import numpy as np
import pytest

from hoigenbench.validation import impacts as I

TINY = """<mujoco><option timestep="0.002"/>
<worldbody>
  <geom name="floor" type="plane" size="1 1 0.1" solref="0.02 1"/>
  <body name="a" pos="0 0 0.1"><freejoint/><geom name="ga" type="sphere" size="0.02" solref="0.003 1" priority="1"/></body>
  <body name="b" pos="0.1 0 0.1"><freejoint/><geom name="gb" type="sphere" size="0.02" solref="-5000 -50"/></body>
  <body name="c" pos="0.2 0 0.1"><joint name="h" type="hinge" range="-1 1" solreflimit="0.004 1"/>
    <geom name="gc" type="box" size="0.02 0.02 0.02" solref="0.004 1" solmix="3"/></body>
</worldbody></mujoco>"""


def test_audit_flags_below_4ms_and_scales():
    m = mujoco.MjModel.from_xml_string(TINY)
    a = I.audit_model(m)
    below = [r for r in a["below_4ms"]]
    assert any(r["kind"] == "geom (own)" and r["solref"][0] == pytest.approx(0.003) for r in below)
    r3 = next(r for r in below if r["solref"][0] == pytest.approx(0.003))
    # 3 ms: clamped to 4 ms at dt 2 ms, to 3 ms at dt 1 ms -> K x (4/3)^2, B x 4/3
    assert r3["K_ratio_1ms_vs_2ms"] == pytest.approx((4 / 3) ** 2)
    assert r3["B_ratio_1ms_vs_2ms"] == pytest.approx(4 / 3)
    lim = next(r for r in a["rows"] if r["kind"] == "joint limit")
    assert lim["K_ratio_1ms_vs_2ms"] == pytest.approx(1.0)          # exactly 2 dt at 2 ms: unchanged at 1 ms
    direct = next(r for r in a["rows"] if r["solref"][0] < 0)
    assert direct["direct"] and direct["K_ratio_1ms_vs_2ms"] == 1.0  # no refsafe clamp on direct solref


def test_mix_solref_rules():
    m = mujoco.MjModel.from_xml_string(TINY)
    g = {n: m.geom(n).id for n in ("floor", "ga", "gb", "gc")}
    sr, how = I.mix_solref(m, g["ga"], g["gc"])
    assert how == "priority" and sr[0] == pytest.approx(0.003)
    sr, how = I.mix_solref(m, g["gb"], g["gc"])
    assert how.startswith("min") and sr[0] == pytest.approx(-5000)
    sr, how = I.mix_solref(m, g["gc"], g["floor"])                  # solmix 3 : 1
    assert sr[0] == pytest.approx(0.75 * 0.004 + 0.25 * 0.02)


@pytest.mark.parametrize("dt", [0.002, 0.001, 0.0005, 0.0002])
def test_series_metrics_half_sine(dt):
    """A 10 ms half-sine of 5 N sampled per step: impulse and duration right at every dt; the 500 Hz filtered peak
    within a few % of the raw (the pulse is band-limited well below 500 Hz)."""
    T, A = 0.010, 5.0
    t = np.arange(1, int(0.05 / dt) + 1) * dt
    tc = t - dt                                   # step start
    F = np.where((tc >= 0.005) & (tc < 0.005 + T), A * np.sin(np.pi * (tc + 0.5 * dt - 0.005) / T), 0.0)
    F = np.maximum(F, 0.0)
    r = I.series_metrics(t, F, np.zeros_like(F), dt, window=0.03)
    assert r["impulse_Ns"] == pytest.approx(2 * A * T / np.pi, rel=0.04)       # midpoint rule, 5 samples at 2 ms
    assert r["duration_ms"] == pytest.approx(10.0, abs=dt * 1e3 + 1e-9)
    assert r["peak_fir500_N"] == pytest.approx(r["peak_raw_N"], rel=0.08)


def test_filter_attenuates_single_step_spike():
    """A one-step spike (the first-touch damping force of a 2-dt-stiff contact) is attenuated by the 500 Hz filter
    more at 0.2 ms than at 2 ms: the band-limited metric differs from the raw per-step peak."""
    out = {}
    for dt in (0.002, 0.0002):
        t = np.arange(1, int(0.03 / dt) + 1) * dt
        F = np.zeros_like(t)
        F[int(0.01 / dt)] = 100.0
        out[dt] = I.series_metrics(t, F, np.zeros_like(F), dt)["peak_fir500_N"]
    assert out[0.0002] < 0.25 * out[0.002]


def test_scene_dt_restores_build_scene():
    import hoigenbench.sim.scene as S
    orig = S.build_scene
    with I.scene_dt(0.001):
        assert S.build_scene is not orig
    assert S.build_scene is orig
    with I.scene_dt(None):
        assert S.build_scene is orig


def test_light_tips_off_by_default_and_same_static_law():
    """contact_model.LIGHT_TIPS is off (pad_params unchanged); its pulp limit gives the same static law at its inertia."""
    from hoigenbench.sim import contact_model as cm
    from hoigenbench.sim.pads import _impedance
    assert cm.LIGHT_TIPS is False
    base = cm.pad_params("v3")
    assert "armature" not in base["tip"]
    try:
        cm.LIGHT_TIPS = True
        light = cm.pad_params("v3")
    finally:
        cm.LIGHT_TIPS = False
    assert light["tip"]["armature"] == pytest.approx(0.001) and light["tip"]["damping"] == pytest.approx(2.0)
    assert cm.pad_params("v3") == base

    def law(c, tip, mass):
        sr, si = tip["slide_solref"], tip["slide_solimp"]
        K = 1.0 / (si[1] * sr[0]) ** 2
        r = np.maximum(tip["slide_margin"] - (0.0045 - c), 0.0)
        im = _impedance(r / si[2], si[0], si[1], si[3], si[4])
        return tip["stiffness"] * c + np.where(r > 0, mass * K * im ** 2 * r / (1 - im), 0.0)
    c = np.linspace(0.0005, 0.0042, 40)
    f0 = law(c, {**cm.TIP_PULP_V3}, 0.032)
    f1 = law(c, {**cm.TIP_PULP_V3, **cm.TIP_LIGHT_V3}, 0.003)
    assert np.allclose(f1, f0, rtol=0.03, atol=0.01)
    assert cm.TIP_LIGHT_V3["slide_solref"][0] >= 0.004 - 1e-9        # refsafe-compatible at dt 2 ms
