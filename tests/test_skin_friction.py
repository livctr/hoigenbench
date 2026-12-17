"""Skin friction check (2026-11-14): contact_model.SKIN_STATE (off by default), the bottle's cap_knurl
(off by default) and the skin friction rig (hoigenbench/validation/skin_friction_rig.py)."""
from __future__ import annotations

import numpy as np
import pytest

from hoigenbench.sim import contact_model as cm


@pytest.fixture
def skin_state():
    old = cm.SKIN_STATE
    yield lambda s: setattr(cm, "SKIN_STATE", s)
    cm.SKIN_STATE = old


def test_skin_state_off_is_the_law():
    assert cm.SKIN_STATE is None
    assert cm.skin_scale() == 1.0
    for F in (0.3, 1.0, 3.0, 5.0, 12.0, 30.0):
        assert cm.mu_load(F) == cm.mu_law(F)
    from hoigenbench.sim.pads import runtime_law
    law = runtime_law()
    assert law[:4] == [cm.MU_LOAD_FIT[0], cm.MU_LOAD_FIT[1], cm.MU_LOAD_BAND[0], cm.MU_LOAD_BAND[1]]
    assert cm.hand_skin("v3", {}) == dict(cm.HAND_SKIN_V3)
    assert cm.pad_params("v3")["common"]["friction"] == (cm.MU_SKIN, 0.0, 0.0)


@pytest.mark.parametrize("state,scale", [("washed", 0.35), ("dry", 0.6), (0.5, 0.5)])
def test_skin_state_scales_glabrous_skin(skin_state, state, scale):
    skin_state(state)
    assert cm.skin_scale() == pytest.approx(scale)
    for F in (0.5, 2.0, 5.0, 20.0):
        assert cm.mu_load(F) == pytest.approx(scale * cm.mu_law(F))
    from hoigenbench.sim.pads import dynamic_friction, runtime_law
    law = runtime_law()
    assert law[0] == pytest.approx(scale * cm.MU_LOAD_FIT[0]) and law[1] == cm.MU_LOAD_FIT[1]
    assert law[2:4] == pytest.approx([scale * cm.MU_LOAD_BAND[0], scale * cm.MU_LOAD_BAND[1]])
    assert dynamic_friction({}, 9)[0] == pytest.approx(scale * cm.mu_law(cm.F_REF))
    mu, mt, mr = (float(x) for x in cm.hand_skin("v3", {})["friction"].split())
    mu0, mt0, _ = (float(x) for x in cm.HAND_SKIN_V3["friction"].split())
    assert mu == pytest.approx(scale * mu0, rel=1e-5) and mt == pytest.approx(scale * mt0, rel=1e-4)
    assert cm.hand_skin("v3", {})["priority"] == cm.HAND_SKIN_V3["priority"]
    assert cm.pad_params("v3")["common"]["friction"][0] == pytest.approx(scale * cm.MU_SKIN)
    assert cm.hand_skin("v2", {"friction": "1.2 0.01 0.0002"}) == {"friction": "1.2 0.01 0.0002"}    # v2 untouched


@pytest.mark.parametrize("bad", [0.0, 1.2, -0.3])
def test_skin_state_never_adds_grip(skin_state, bad):
    skin_state(bad)
    with pytest.raises(ValueError):
        cm.skin_scale()


def test_flat_rig_static_friction_is_the_law(skin_state):
    """Slip onset of the SMPL-X index tip pad and of a rigid phalanx-sized capsule on a flat plate."""
    from hoigenbench.validation import skin_friction_rig as S
    for state, s in ((None, 1.0), ("washed", 0.35)):
        r = S.flat_one("tip", 3.0, state)
        assert r["onset"]["mu_s"] == pytest.approx(s * cm.mu_law(3.0), rel=0.04)
        assert r["kinetic"]["5"]["mu_k"] == pytest.approx(s * cm.mu_law(3.0), rel=0.04)
        r = S.flat_one("phalanx", 5.0, state)
        assert r["onset"]["mu_s"] == pytest.approx(s * 1.0, rel=0.04)
    assert cm.SKIN_STATE is None                      # the rig restores the default


def test_cap_rig_first_slip_on_a_flat():
    """One tip pad centred on a flat of the task's cap: first slip at the pad's own mu(F); the 16 flats then make the pad
    re-catch (form closure), so gross slip needs more."""
    from hoigenbench.validation import skin_friction_rig as S
    r = S.cap_one(3.0, 0.0, None, 0)
    assert r["onset"]["mu_eff"] == pytest.approx(r["mu_pad_law"], rel=0.05)
    assert r["gross"]["mu_eff"] > 1.15 * r["mu_pad_law"]


def _bottle(params: dict):
    from hoigenbench.sim.objects.base import BuildContext
    from hoigenbench.sim.objects.bottle import build_threaded_bottle
    base = {"neck_version": 3, "smooth_walls": True, "thread_coast_stop": True, "fill_count": 0}
    return build_threaded_bottle("bottle", {**base, **params}, BuildContext(pos=np.zeros(3)))


def test_cap_knurl_off_is_bit_identical():
    a, b = _bottle({}), _bottle({"cap_knurl": 0, "knurl_depth": 0.0004, "knurl_width": 0.5})
    assert a.worldbody == b.worldbody and a.assets == b.assets and a.contact == b.contact


def test_cap_knurl_geometry():
    import mujoco
    bp = _bottle({"cap_knurl": 60})
    for prefix in ("cap_core_", "cap_engaged_core_"):
        n = bp.worldbody.count(f'name="{prefix}')
        assert n == 61, (prefix, n)
    xml = (f'<mujoco><asset>{bp.assets}</asset><worldbody>{bp.worldbody}</worldbody><contact>{bp.contact}</contact>'
           f'<equality>{bp.equality}</equality></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    ribs = [g for g in range(m.ngeom) if m.geom(g).name.startswith("cap_engaged_core_") and m.geom(g).name != "cap_engaged_core_0"]
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cb = m.body("cap_engaged").id
    r_out = [np.linalg.norm((d.geom_xpos[g] - d.xpos[cb])[:2]) + m.geom_size[g][0] for g in ribs]
    assert np.allclose(r_out, 0.0152, atol=2e-6)          # rib faces on the cap's radius
    with pytest.raises(ValueError):
        _bottle({"cap_knurl": 60, "knurl_depth": 0.002})
