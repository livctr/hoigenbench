"""Body v3 integration (docs/CONTRACT.md section 10.5): the `body: {preset: v3}` preset builds drink_water's full
scene with every v3 option active (capsule colliders, contact v3, self-collision v3 pairs, limits v3), and the scene settles
under the null policy without self-penetration beyond the allowances or joint-limit excess."""
import sys
import types
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hoigenbench.sim import body as B
from hoigenbench.sim import joint_limits as JL
from hoigenbench.sim import selfcollision as SC
from hoigenbench.sim.scene import build_scene, merged_spec
from hoigenbench.tasks import load_task

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.drink_water_v1 import task_v1  # noqa: E402  (drink_water task version 1: c000, body v2)

V3 = {"preset": "v3"}
SETTLE_S = 3.0


# ---- the preset and how it resolves (no simulation) --------------------------------------------------------------
def test_preset_resolution():
    assert B.BODY_PRESETS["v3"] == {"hand": "v3", "pads": "on", "colliders": "capsule", "contact": "v3",
                                    "selfcol": "v3", "limits": "v3",          # hand v3: the anatomical thumb (2026-11-13)
                                    "dynamics": "v3"}                         # joint dynamics v3 (2026-11-13)
    # impedance / grip_floor (2026-11-13, the v4 option) are body keys outside the presets: they default to v3 / 0.05
    assert set(B.BODY_PRESETS["v2"]) == set(B.BODY_PRESETS["v3"]) == set(B.BODY_KEYS) - {"impedance", "grip_floor"}
    assert B.resolve_body({"preset": "v3"}) == B.BODY_PRESETS["v3"]
    assert B.resolve_body({"preset": "v3", "limits": "stiff"})["limits"] == "stiff"     # explicit keys win
    assert B.resolve_body({"hand": "v2", "pads": "on"}) == {"hand": "v2", "pads": "on"}  # no preset: unchanged
    with pytest.raises(ValueError, match="preset"):
        B.resolve_body({"preset": "v9"})
    with pytest.raises(ValueError, match="unknown"):
        B.resolve_body({"colider": "capsule"})
    assert load_task("drink_water").spec["body"] == {"preset": "v3"}     # drink_water task version 2 (2026-11-13)
    task = task_v1()                                                     # version 1: body v2, `limits: stiff`
    assert (task.spec["body"].get("limits"), task.spec["body"].get("preset")) == ("stiff", None)
    # an override naming a preset replaces task.yaml's block (version 1's `limits: stiff` must not leak into v3)
    assert B.resolve_body(merged_spec(task, {"body": V3})["body"]) == B.BODY_PRESETS["v3"]
    assert B.resolve_body(merged_spec(task, {"body": {**V3, "selfcol": "v2"}})["body"])["selfcol"] == "v2"
    # without a preset an override is merged key by key, as before
    assert merged_spec(task, {"body": {"colliders": "capsule"}})["body"] == {**task.spec["body"], "colliders": "capsule"}
    # a task.yaml that names the preset, with an override on top
    t3 = types.SimpleNamespace(id="t", spec={**task.spec, "body": {"preset": "v3"}})
    assert B.resolve_body(merged_spec(t3, {"body": {"limits": "stiff"}})["body"]) == \
        {**B.BODY_PRESETS["v3"], "limits": "stiff"}


def test_preset_cli_and_viz():
    import argparse

    from hoigenbench.agents.claude_code import body_cli_args
    from hoigenbench.cli import _add_body_args, _body_overrides
    from hoigenbench.viz import parse_body_args
    p = argparse.ArgumentParser()
    _add_body_args(p)
    assert _body_overrides(p.parse_args(["--body-preset", "v3"])) == {"body": V3}
    assert _body_overrides(p.parse_args(["--body-preset", "v3", "--body", "selfcol=v2", "--pads", "off"])) == \
        {"body": {**V3, "selfcol": "v2", "pads": "off"}}
    assert _body_overrides(p.parse_args([])) is None
    assert parse_body_args(None, "v3") == B.BODY_PRESETS["v3"]
    assert body_cli_args({**V3, "selfcol": "v2"}) == ["--body-preset", "v3", "--body", "selfcol=v2"]


@pytest.mark.parametrize("margin, want_mm", [(0.0, 12.0), (-0.010, 2.0), (-0.015, 0.0)])
def test_contact_depth_counts_beyond_allowance(margin, want_mm):
    """selfcol v3 checks a rest overlap with a negative pair margin (an allowance): the logged contact depth (what
    drink_water's M7 self-penetration check reads) is the depth beyond it; with margin 0 (body v2) the plain depth."""
    from hoigenbench.sim.contacts import ContactAggregator
    xml = f"""<mujoco><worldbody>
<geom name="a" type="capsule" size="0.03 0.05" pos="0 0 0" euler="0 90 0"/>
<body pos="0 0 0.048"><freejoint/><geom name="b" type="capsule" size="0.03 0.05" euler="0 90 0" mass="1"/></body>
</worldbody>
<contact><pair geom1="a" geom2="b" margin="{margin}"/></contact></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    agg = ContactAggregator(m, np.array([0, 1]), np.array([-1, -1]), ["A", "B"])
    agg.add_step(m, d)
    tc = agg.finish()
    got = float(tc.depth.max()) * 1e3 if len(tc) else 0.0
    assert abs(got - want_mm) < 0.05, (margin, got)


def test_contact_v3_needs_noslip():
    task = load_task("drink_water")
    with pytest.raises(ValueError, match="noslip"):
        build_scene(task, overrides={"scene": {"objects": []}, "body": V3, "physics": {"noslip_iterations": 0}})


# ---- the full drink_water scene on body v3 ------------------------------------------------------------------------
@pytest.fixture(scope="module")
def v3_scene():
    return build_scene(load_task("drink_water"), overrides={"body": V3})


def _human_colliders(m):
    hb = set(SC.human_body_ids(m).tolist())
    return hb, [g for g in range(m.ngeom) if m.geom_bodyid[g] in hb and (m.geom_contype[g] or m.geom_conaffinity[g])]


def test_every_v3_option_active(v3_scene):
    sc, m = v3_scene, v3_scene.model
    assert (sc.body.hand, sc.body.pads, sc.body.limits) == ("v3", "on", "v3")
    assert sc.body.options == {"colliders": "capsule", "contact": "v3", "selfcol": "v3", "dynamics": "v3",
                               "impedance": "v3", "grip_floor": "0.05"}           # v4 option keys at their defaults
    assert m.opt.noslip_iterations > 0 and sc.object_names and sc.particle_body.size > 0   # the whole scene
    # W2: capsules, plus the pads' sphere clusters and (2026-11-13) the SMPL-X trunk's convex pieces
    from hoigenbench.sim import colliders as C
    pieces = C.trunk_pieces(C.skin(sc.body.subject)) == "hull"
    hb, geoms = _human_colliders(m)
    T = mujoco.mjtGeom
    for g in geoms:
        bn = m.body(m.geom_bodyid[g]).name
        want = T.mjGEOM_SPHERE if SC.is_pad_name(bn) else (
            T.mjGEOM_MESH if pieces and bn in C.TRUNK_LINKS else T.mjGEOM_CAPSULE)
        assert m.geom_type[g] == want, (bn, m.geom(g).name, m.geom_type[g])
    n_pad = sum(SC.is_pad_name(m.body(m.geom_bodyid[g]).name) for g in geoms)
    # 14 pads x2 hands: 5 dynamic tips with 9 points each (contact v3's ring, 2026-11-13) + thenar + hypothenar with 7
    assert n_pad == 10 * 9 + 4 * 7
    # W3: priority 1 on every colliding human geom
    assert (m.geom_priority[geoms] == 1).all()
    # W4: human-human contacts only through explicit pairs (with their own impedance)
    ps = SC.pair_set(m, sc.body.exclude_source)
    s = SC.summary(ps)
    assert s["dynamic_human_human_pairs"] == 0 and s["explicit_pairs"] > 9000
    hh = [i for i in range(m.npair) if m.geom_bodyid[m.pair_geom1[i]] in hb and m.geom_bodyid[m.pair_geom2[i]] in hb]
    assert len(hh) == s["explicit_pairs"]
    # soft pairs: trunk-thigh and neck-clavicle (SOFT_*), arm-trunk (2026-11-13: the trunk's measured
    # tissue law, selfcollision.arm_tissue_law, impedance from 0.3)
    soft = np.all(np.isclose(m.pair_solimp[hh][:, :3], SC.SOFT_SOLIMP[:3]), axis=1)
    arm_soft = (m.pair_solimp[hh][:, 0] < 0.9) & ~soft
    assert np.allclose(m.pair_solref[hh][~(soft | arm_soft)], SC.V3_SOLREF)
    for i in np.array(hh)[soft]:
        names = [m.body(m.geom_bodyid[m.pair_geom1[i]]).name, m.body(m.geom_bodyid[m.pair_geom2[i]]).name]
        assert SC._leg_axial(*names) or SC._neck_shoulder(*names), names
    for i in np.array(hh)[arm_soft]:
        assert SC._arm_trunk_key(m.body(m.geom_bodyid[m.pair_geom1[i]]).name, m.body(m.geom_bodyid[m.pair_geom2[i]]).name)
    assert sc.body.selfcol is not None
    # W5: coupled limits as limited fixed tendons, passive end-range torques in <custom>
    limited = {m.tendon(i).name for i in range(m.ntendon) if m.tendon_limited[i]}
    stems = {"shoulder_er_abd", "hamstrings", "thumb_conjunct", "thumb_retro"} | \
        {f"{f}_mcp_abd_flex_{e}" for f in ("index", "middle", "ring", "little") for e in ("hi", "lo")}
    assert limited == {f"{s_}_{st}" for s_ in "RL" for st in stems}, limited
    assert JL.passive(m).ok


def _limit_excess_deg(m, d, jids) -> tuple[float, str]:
    """Largest excess (deg) over the box limits of `jids` and the limited tendons (coupled limits), and its name."""
    q = d.qpos[m.jnt_qposadr[jids]]
    lo, hi = m.jnt_range[jids, 0], m.jnt_range[jids, 1]
    ex = np.maximum(0.0, np.maximum(q - hi, lo - q)) * m.jnt_limited[jids]
    names = [m.joint(j).name for j in jids]
    t = np.nonzero(m.tendon_limited)[0]
    tex = np.maximum(0.0, np.maximum(d.ten_length[t] - m.tendon_range[t, 1], m.tendon_range[t, 0] - d.ten_length[t]))
    allx = np.r_[ex, tex]
    k = int(np.argmax(allx))
    return float(np.degrees(allx[k])), (names + [m.tendon(i).name for i in t])[k]


def _contact_beyond_allowance(m, d, hb) -> tuple[float, str]:
    """Deepest human-human contact beyond its pair's allowance (m): -dist - max(0, -margin) (capsule / sphere pairs
    honour a negative margin exactly, selfcollision.margin_factor)."""
    best, who = 0.0, ""
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom[0]], m.geom_bodyid[c.geom[1]]
        if b1 in hb and b2 in hb:
            v = -c.dist - max(0.0, -c.includemargin)
            if v > best:
                best, who = v, f"{m.body(b1).name}-{m.body(b2).name}"
    return best, who


def test_v3_settles_under_null_policy(v3_scene):
    """3 s of the null policy (initial targets held) in the full scene: stable, at rest, no checked self-penetration
    beyond the allowances > 1 mm, no box or coupled limit exceeded by > 1 deg."""
    from hoigenbench.sim.env import Env
    env = Env(load_task("drink_water"), scene=v3_scene)
    assert env.info["body"]["colliders"] == "capsule" and env.info["body"]["limits"] == "v3"
    m, d = env.model, env.data
    env.reset()
    hb = set(SC.human_body_ids(m).tolist())
    jids = np.array([m.joint(n).id for n in v3_scene.joint_names])
    ps = SC.pair_set(m)
    checked = ps.mask(checked=True, adjacent=False)
    pen, lim, geo, logged = (0.0, ""), (0.0, ""), (0.0, -1), 0.0
    ents = env.scene.entities
    human = {i for i, e in enumerate(ents) if e in set(v3_scene.link_names)}
    n = int(round(SETTLE_S * env.control_hz))
    for k in range(n):
        env.step(env.info["init_targets"])
        c = _contact_beyond_allowance(m, d, hb)
        pen = max(pen, c)
        tc = env.last_contacts                     # what the log (and M7's self-penetration check) records
        hh = [i for i in range(len(tc)) if tc.a[i] in human and tc.b[i] in human]
        logged = max([logged] + [float(tc.depth[i]) for i in hh])
        lim = max(lim, _limit_excess_deg(m, d, jids))
        if k % 30 == 29:                              # W4's geometric metric (every checked pair), every 0.5 s
            geo = max(geo, SC.frame_penetration(m, d, ps, mask=checked, beyond_allowance=True))
    dof = m.jnt_dofadr[jids]
    speed = float(np.abs(d.qvel[dof]).max())
    print(f"\nv3 null {SETTLE_S:.0f} s: contact beyond allowance {pen[0] * 1e3:.2f} mm ({pen[1]}), geometric "
          f"{geo[0] * 1e3:.2f} mm ({ps.body_pair(geo[1]) if geo[1] >= 0 else '-'}), limit excess {lim[0]:.2f} deg "
          f"({lim[1]}), final max joint speed {speed:.3f} rad/s")
    assert pen[0] <= 1e-3, pen
    assert logged <= 1e-3, logged                     # logged depths count beyond the allowances too
    assert geo[0] <= 1e-3, (geo[0], ps.body_pair(geo[1]))
    assert lim[0] <= 1.0, lim
    assert speed < 0.2, speed                         # settled
