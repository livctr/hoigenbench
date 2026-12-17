"""Standing body balance v2: body option `balance: v2` (hoigenbench.sim.stance). Default v1 = the original
controller and monitor, unchanged; seated bodies untouched. SMPL-X neutral, preset v3. ~2-3 min."""
from __future__ import annotations

import numpy as np
import pytest

from hoigenbench.sim import body as B
from hoigenbench.sim import stance

SUBJ = {"set": "smplx", "version": "v1_1", "id": "neutral"}


def _smplx_available() -> bool:
    try:
        B.body_dir(SUBJ)
        return True
    except Exception:
        return False


needs_smplx = pytest.mark.skipif(not _smplx_available(), reason="SMPL-X model files not installed")


# ---- options (no simulation) ----------------------------------------------------------------------------------------
def test_balance_option_default_off_and_validated():
    o = B.body_options(B.resolve_body({"preset": "v3"}))
    assert "balance" not in o and "stance" not in o
    o = B.body_options(B.resolve_body({"preset": "v3", "stance": "standing"}))
    assert "balance" not in o                                   # v1 is the default: not listed
    o = B.body_options(B.resolve_body({"preset": "v3", "stance": "standing", "balance": "v2"}))
    assert o["balance"] == "v2"
    with pytest.raises(ValueError, match="balance"):
        B.body_options({"balance": "v2"})                       # needs stance: standing
    with pytest.raises(ValueError, match="balance"):
        B.body_options({"stance": "standing", "balance": "v3"})


@needs_smplx
def test_numeric_carries_v2_only_when_asked():
    spec = B.resolve_body({"preset": "v3", "stance": "standing"})
    hand, pads = B.hand_option(spec)
    v1 = B.load_body(SUBJ, hand=hand, pads=pads, limits="v3", options=B.body_options(spec))
    spec2 = B.resolve_body({"preset": "v3", "stance": "standing", "balance": "v2"})
    v2 = B.load_body(SUBJ, hand=hand, pads=pads, limits="v3", options=B.body_options(spec2))
    num = lambda bd: bd.custom_xml.split('name="hgb_stance" data="')[1].split('"')[0].split()
    assert len(num(v1)) == 4 and len(num(v2)) == 5 and num(v2)[4] == "2"
    assert v1.body_xml == v2.body_xml and v1.actuator_xml == v2.actuator_xml


# ---- the required COP (pure arithmetic on a stand-in) ---------------------------------------------------------------
class _B:
    """Just enough of a Balance for _preq."""
    _preq = stance.Balance._preq

    def __init__(self):
        self.mass = 75.0
        self.anchor = np.array([0.0, 0.0, 0.07])
        self.fwd = np.array([0.0, 1.0, 0.0])
        self.rgt = np.array([1.0, 0.0, 0.0])
        self.z_floor = 0.0
        self.Fc = np.zeros(3)
        self.Mc = np.zeros(3)
        self.Fx = np.zeros(3)
        self.Mx = np.zeros(3)


def test_required_cop_is_com_projection_without_loads():
    b = _B()
    b._preq(np.array([0.01, 0.05, 0.95]))
    assert np.allclose(b.preq, [0.05, 0.01], atol=1e-12) and np.allclose(b.ext, 0.0, atol=1e-12)


@pytest.mark.parametrize("F,z,shift", [(48.0, 1.0, 48.0 * 1.0 / (75 * 9.81)), (-30.0, 0.9, -30.0 * 0.9 / (75 * 9.81))])
def test_required_cop_shifts_by_the_hand_moment(F, z, shift):
    """A horizontal pull F (+ forward, on the hand at height z) needs the COP F z / (m g) further forward: a person
    pulling a door leans back while the COP stays mid-foot -- the v1 monitor (COM only) called that a step back."""
    b = _B()
    p = np.array([0.0, 0.40, z])
    f = np.array([0.0, F, 0.0])
    b.Fc, b.Mc = f, np.cross(p, f)
    b._preq(np.array([0.0, 0.05, 0.95]))
    assert b.ext[0] == pytest.approx(shift, rel=1e-9)
    assert b.ext[1] == pytest.approx(0.0, abs=1e-12)


def test_v1_constants_unchanged():
    """The default standing body's constants are what the earlier standing results were made with."""
    assert stance.FALL_DROP_M == 0.15 and stance.FBOS_FRONT == 0.845 and stance.FBOS_BACK == 0.245
    assert stance.TOTAL_KP == 1.50 and stance.DELAY_S == 0.10 and stance.YIELD_TAU_S == 1.0


# ---- dynamics (the body a policy drives) ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def rigs():
    if not _smplx_available():
        pytest.skip("SMPL-X model files not installed")
    from hoigenbench.validation import balance_rigs
    return balance_rigs


def test_v2_quiet_stance_and_extras(rigs):
    env, obs = rigs.make_env("v2", duration=6)
    u = env.info["init_targets"].copy()
    for _ in range(120):
        obs = env.step(u)
    e = obs["extra"]
    assert e["stance_balance"] == 2 and e["stance_lost"] == 0
    for k in ("stance_preq", "stance_ext_shift", "stance_ext_force", "stance_ref", "stance_lean", "stance_vz"):
        assert k in e
    assert 0.03 < e["stance_com"][0] < 0.07 and e["stance_margin"] > 0.03
    assert abs(e["stance_preq"][0] - e["stance_com"][0]) < 1e-6          # no external load: required COP = COM


def test_v2_snapshot_round_trip(rigs, tmp_path):
    env, obs = rigs.make_env("v2", duration=6)
    u = env.info["init_targets"].copy()
    for _ in range(30):
        obs = env.step(u)
    p = env.save_snapshot(tmp_path / "s.npz", obs)
    ref = [env.step(u)["mj_qpos"].copy() for _ in range(20)]
    env.restore(p)
    got = [env.step(u)["mj_qpos"].copy() for _ in range(20)]
    assert max(float(np.abs(a - b).max()) for a, b in zip(ref, got)) == 0.0


def test_v2_lean_without_overshoot(rigs):
    r = rigs.lean_trial(ap_m=0.04, T=1.0, hold=4.0)
    assert r["lost"] == 0 and r["overshoot_mm"] < 5.0 and abs(r["shift_mm"] - 40.0) < 8.0


def test_v2_controlled_squat_is_not_a_fall(rigs):
    """A low reach that lowers the COM by > 0.3 m (v1's 0.15 m rule would call it a fall) keeps the stance."""
    r = rigs.low_trial(0.15, rise=False, hold=1.0)
    assert r["lost"] == 0 and r["com_drop_mm"] > 250.0 and r["hand_lowest_z"] < 0.12
