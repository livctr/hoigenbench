"""Object-on-support friction (2026-11-14): contact_model.SUPPORT_FRICTION (OFF by default) and the rig
hoigenbench/validation/support_friction_rig.py."""
from __future__ import annotations

import numpy as np
import pytest

from hoigenbench.sim import contact_model as cm


@pytest.fixture
def support_on():
    old = cm.SUPPORT_FRICTION
    cm.SUPPORT_FRICTION = True
    yield
    cm.SUPPORT_FRICTION = old


def _drink_parts():
    from hoigenbench.validation import support_friction_rig as S
    return [S._table_part(), S.object_part("bottle")[0], S.object_part("cup")[0]]


def test_off_by_default_adds_nothing():
    assert cm.SUPPORT_FRICTION is False
    parts = _drink_parts()
    assert cm.support_pairs_xml(parts) == "" and cm.support_custom_xml(parts) == ""
    assert cm.skin_material_pairs_xml("v3", "<body/>", None, parts) == ""
    assert cm.skin_material_custom_xml("v3", parts) == ""


def test_pairs_cover_the_right_geoms(support_on):
    parts = _drink_parts()
    q = cm.support_pairs(parts)
    objs = {x["geom1"] for x in q}
    assert {x["material"] for x in q} == {"pet", "glass"}
    assert all(x["mu"] == cm.SUPPORT_MU[x["material"]] for x in q)
    assert not any(n.startswith("cap") for n in objs)                     # run-time switched colliders left out
    assert not any("_neck_core" in n for n in objs)
    assert not any(n.startswith(("bottle_wall", "bottle_shoulder", "bottle_base", "cup_wall")) for n in objs)  # 0/2 shells
    assert {x["geom2"] for x in q} == {"table_top", "table_leg0", "table_leg1", "table_leg2", "table_leg3"}
    assert all(abs(x["friction"][2] - 0.01 * x["mu"]) < 1e-12 and x["friction"][3] == 0.001 for x in q)
    xml = cm.support_pairs_xml(parts)
    assert xml.count("<pair ") == len(q) == 70


def test_mix_contact_is_mujocos_rule():
    """mix_contact reproduces the dynamic contact MuJoCo 3.14 builds for two geoms (equal and different priority)."""
    import mujoco
    for pr in ("0", "1"):
        xml = f"""<mujoco><worldbody>
<geom name="a" type="box" size="0.5 0.5 0.01" condim="3" friction="0.9 0.005 0.0001" solref="0.02 1" solmix="1"/>
<body pos="0 0 0.019"><freejoint/><geom name="b" type="box" size="0.02 0.02 0.01" condim="4" friction="0.7 0.01 0.001"
 solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" margin="0.0005" priority="{pr}"/></body></worldbody></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        assert d.ncon > 0
        c = d.contact[0]
        A = {"condim": 3, "friction": [0.9, 0.005, 0.0001], "solref": [0.02, 1.0], "solimp": [0.9, 0.95, 0.001, 0.5, 2.0],
             "solmix": 1.0, "margin": 0.0, "gap": 0.0, "priority": 0}
        B = {"condim": 4, "friction": [0.7, 0.01, 0.001], "solref": [0.004, 1.0], "solimp": [0.95, 0.99, 0.001, 0.5, 2.0],
             "solmix": 10.0, "margin": 0.0005, "gap": 0.0, "priority": int(pr)}
        mc = cm.mix_contact(A, B)
        assert c.dim == mc["condim"]
        assert np.allclose(c.friction, mc["friction"]) and np.allclose(c.solref, mc["solref"])
        assert np.allclose(c.solimp, mc["solimp"])


def test_explicit_pair_replaces_the_dynamic_contact():
    import mujoco
    base = """<mujoco><option timestep="0.002" cone="elliptic"/><worldbody>
<geom name="top" type="box" size="0.5 0.5 0.01" condim="3" friction="1 0.005 0.0001"/>
<body name="b" pos="0 0 0.0299"><freejoint/><geom name="box" type="box" size="0.02 0.02 0.02" mass="0.2" condim="4"
 friction="1 0.01 0.001"/></body></worldbody><contact>PAIR</contact></mujoco>"""
    for pair, mu in (("", 1.0), ('<pair geom1="box" geom2="top" condim="4" friction="0.3 0.3 0.003 0.001 0.001"/>', 0.3)):
        m = mujoco.MjModel.from_xml_string(base.replace("PAIR", pair))
        d = mujoco.MjData(m)
        for _ in range(100):
            mujoco.mj_step(m, d)
        assert d.ncon == 4 and all(np.isclose(d.contact[i].friction[0], mu) for i in range(d.ncon))


def test_support_audit_accepts_the_pairs_and_flags_tampering(support_on):
    import mujoco
    from hoigenbench.validation import support_friction_rig as S
    obj, ent = S.object_part("cup")
    m, d, hooks, n = S.build("", obj, True, extra_custom=cm.support_custom_xml([S._table_part(), obj]))
    assert n > 0 and m.npair >= n
    rep = cm.support_pairs_audit(m)
    assert rep["ok"] and len(rep["pairs"]) == n
    i = next(iter(rep["pairs"]))
    m.pair_friction[i, 0] = 0.9
    assert not cm.support_pairs_audit(m)["ok"]


def test_tip_or_slide_matches_statics():
    """The drink_water cup pushed at mid-height by a frictionless probe: at mu 1.0 it tips near m g d / h, with glass on
    the table (0.3) it slides at mu m g first."""
    from hoigenbench.validation import support_friction_rig as S
    off = S.tip_one("cup", 0.04, False)
    on = S.tip_one("cup", 0.04, True)
    assert off["onset"]["mode"] == "tip"
    assert off["onset"]["F_probe_N"] == pytest.approx(off["support"]["F_tip_N"], rel=0.15)
    assert on["onset"]["mode"] == "slide"
    assert on["onset"]["F_probe_N"] == pytest.approx(0.30 * on["support"]["mass_kg"] * 9.81, rel=0.08)
    assert cm.SUPPORT_FRICTION is False


def _table(params_extra: dict | None = None):
    from hoigenbench.sim.objects.base import BuildContext
    from hoigenbench.sim.objects.furniture import build_table
    from hoigenbench.validation.support_friction_rig import TABLE
    return build_table("table", {**TABLE, **(params_extra or {})}, BuildContext(pos=np.zeros(3)))


def test_per_scene_switch_on_the_table():
    """`support_friction: true` in the table's params turns the pairs on for that scene without the module flag;
    absent, the table part is byte-for-byte the old one and nothing is added."""
    from hoigenbench.validation import support_friction_rig as S
    assert cm.SUPPORT_FRICTION is False
    cup = S.object_part("cup")[0]
    t0, t_off, t_on = _table(), _table({"support_friction": False}), _table({"support_friction": True})
    assert "support_friction" not in t0.constants["_top"]["table"]
    assert t0.worldbody == t_on.worldbody == t_off.worldbody
    assert cm.support_pairs_xml([t0, cup]) == "" and cm.support_custom_xml([t0, cup]) == ""
    assert cm.support_pairs_xml([t_off, cup]) == ""
    xml = cm.support_pairs_xml([t_on, cup])
    assert xml.count("<pair ") == len(cm.support_pairs([t_on, cup])) == 35
    assert "hgb_support" in cm.support_custom_xml([t_on, cup])
    assert cm.skin_material_pairs_xml("v3", "<body/>", None, [t_on, cup]) == xml


def test_per_scene_switch_in_a_scene():
    """A task spec whose table has support_friction: true compiles with the pairs, and the audit helper accepts them."""
    import copy
    from hoigenbench.sim.env import no_water_overrides
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    furn = copy.deepcopy(task.spec["scene"]["furniture"])
    for it in furn:
        if it["type"] == "table":
            it["params"] = {**it["params"], "support_friction": True}
    sc = build_scene(task, overrides=no_water_overrides(task, {"scene": {"furniture": furn}}))
    rep = cm.support_pairs_audit(sc.model)
    assert len(rep["pairs"]) == 70 and rep["ok"]
