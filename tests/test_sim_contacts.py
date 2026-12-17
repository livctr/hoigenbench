"""Contact aggregation: per-(entity pair) records equal to mj_contactForce sums; particles skipped; hook contacts."""
import mujoco
import numpy as np
import pytest

from hoigenbench.sim.contacts import ContactAggregator
from hoigenbench.sim.env import physics_step
from hoigenbench.sim.scene import build_scene
from hoigenbench.tasks import load_task


@pytest.fixture(scope="module")
def scene():
    return build_scene(load_task("drink_water"), overrides={"objects": []})


def _reference(m, d, ge, gg):
    """Per-pair (a<b) normal force sum and force-weighted point/normal, with mj_contactForce, one contact at a time."""
    f6 = np.zeros(6)
    out = {}
    for i in range(d.ncon):
        c = d.contact[i]
        a, b = ge[c.geom1], ge[c.geom2]
        if c.efc_address < 0 or a < 0 or b < 0 or a == b or (gg[c.geom1] >= 0 and gg[c.geom1] == gg[c.geom2]):
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        n = c.frame[:3].copy()
        if a > b:
            a, b, n = b, a, -n
        r = out.setdefault((a, b), [0.0, np.zeros(3), np.zeros(3)])
        r[0] += f6[0]
        r[1] += f6[0] * c.pos
        r[2] += f6[0] * n
    return out


def test_matches_mj_contact_force(scene):
    m = scene.model
    q, v, c = scene.initial_state()
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, c
    agg = ContactAggregator(m, scene.geom_entity, scene.geom_group, scene.entities)
    refs = []
    agg.begin()
    for _ in range(9):
        physics_step(m, d, scene.root_dof, (), 1, agg)
        refs.append(_reference(m, d, scene.geom_entity, scene.geom_group))
    tc = agg.finish()
    keys = set().union(*refs)
    assert len(keys) >= 4
    E = scene.entities
    for a, b in keys:
        F = sum(r.get((a, b), [0.0])[0] for r in refs)
        FP = sum((r[(a, b)][1] for r in refs if (a, b) in r), np.zeros(3))
        FN = sum((r[(a, b)][2] for r in refs if (a, b) in r), np.zeros(3))
        i = np.nonzero((tc.a == a) & (tc.b == b))[0]
        if F / 9 <= 1e-3:
            continue
        assert len(i) == 1, (E[a], E[b])
        i = i[0]
        assert tc.force[i] == pytest.approx(F / 9, rel=1e-6)
        assert np.allclose(tc.point[i], FP / F, atol=1e-9)
        assert np.allclose(tc.normal[i], FN / np.linalg.norm(FN), atol=1e-9)
    assert np.all(tc.a < tc.b)
    # orientation: a foot (link, lower index) on the floor: the normal points from the foot down into the floor
    fl = E.index("floor")
    for s in ("LeftFoot", "RightFoot"):
        i = np.nonzero((tc.a == E.index(s)) & (tc.b == fl))[0]
        if len(i):
            assert tc.normal[i[0], 2] < -0.9
    # the pelvis sits on the chair
    i = np.nonzero((tc.a == E.index("Hips")) & (tc.b == E.index("chair")))[0]
    assert len(i) == 1 and tc.force[i[0]] > 100


def test_particles_and_hooks_and_depth():
    xml = """<mujoco><option timestep="0.002" cone="elliptic"/><worldbody>
      <geom name="floor" type="plane" size="1 1 .1"/>
      <body name="box" pos="0 0 0.05"><freejoint/><geom type="box" size=".1 .1 .05" mass="1"/></body>
      <body name="p0" pos="0 0 0.11"><freejoint/><geom type="sphere" size=".01" mass=".01"/></body>
      <body name="p1" pos="0 0 0.13"><freejoint/><geom type="sphere" size=".01" mass=".01"/></body>
      </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    entities = ["box", "water", "floor"]
    ge = np.array([2, 0, 1, 1])               # floor, box, p0, p1
    gg = np.array([-1, -1, 0, 0])             # p0, p1 in one unlogged group
    agg = ContactAggregator(m, ge, gg, entities)
    for _ in range(200):
        mujoco.mj_step(m, d)
    agg.begin()
    for _ in range(9):
        mujoco.mj_step(m, d)
        agg.add_step(m, d)
    tc = agg.finish([("water", "box", 2.0, np.array([0, 0, 0.1]), np.array([0, 0, -1.0]))])
    pairs = {(entities[a], entities[b]): i for i, (a, b) in enumerate(zip(tc.a, tc.b))}
    assert ("water", "water") not in pairs
    assert set(pairs) == {("box", "water"), ("box", "floor")}
    i = pairs[("box", "water")]
    # geometric: the two particles' weight (~0.196 N) plus the hook's 2 N
    assert tc.force[i] == pytest.approx(2.0 + 0.02 * 9.81, rel=0.05)
    assert tc.normal[i][2] > 0.99                               # box (a) -> water (b): up
    assert tc.force[pairs[("box", "floor")]] == pytest.approx(1.02 * 9.81, rel=0.05)
    assert tc.depth[pairs[("box", "floor")]] >= 0
    assert tc.as_dicts(entities)[0]["a"] in entities


@pytest.mark.parametrize("shape", ["capsule", "mesh", "ellipsoid"])
def test_depth_beyond_allowance_every_geom_type(shape):
    """A selfcol-v3-style explicit pair with an overlap allowance A (negative pair margin) logs its depth beyond A for
    every geom type: MuJoCo 3.14's analytic capsule-capsule collider reports dist = -D at margin -A, its convex
    collider (mesh, ellipsoid) shrinks only the capsule by |margin| / 2 (dist = -(D + A) at margin -2A); both give
    includemargin - dist = D - A. (Until 2026-11-13 a mesh pair logged D + A.)"""
    big = {"capsule": 'type="capsule" size="0.05 0.15" euler="0 90 0"',
           "mesh": 'type="mesh" mesh="m"', "ellipsoid": 'type="ellipsoid" size="0.15 0.1 0.12"'}[shape]
    verts = " ".join(f"{x * 0.15} {y * 0.1} {z * 0.12}" for x in (-1, 1) for y in (-1, 1) for z in (-1, 1))
    A, D = 0.012, 0.015                          # allowance, true depth: 3 mm beyond the allowance
    # the engine's allowance per metre of negative margin (selfcollision.margin_factor probes it): 0.5 for the convex
    # collider up to MuJoCo 3.16, 1.0 from 3.17 (the full margin is honoured and the depth reported as is)
    from hoigenbench.sim.selfcollision import margin_factor
    factor = 1.0 if shape == "capsule" else margin_factor(mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_MESH)
    xml = (f'<mujoco><asset><mesh name="m" vertex="{verts}"/></asset><worldbody>'
           f'<body name="a"><geom name="a" {big}/></body>'
           f'<body name="b" pos="0.01 0 0.5"><joint type="slide" axis="0 0 1"/>'
           f'<geom name="b" type="capsule" size="0.04 0.05" euler="90 0 0"/></body>'
           f'</worldbody><contact><pair geom1="a" geom2="b" margin="{-A / factor}"/></contact></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    lo, hi = 0.0, 0.5                            # deepest at z = 0, apart at 0.5
    for _ in range(60):                          # put b at true depth D
        m.body_pos[2, 2] = z = 0.5 * (lo + hi)
        mujoco.mj_kinematics(m, d)
        lo, hi = (z, hi) if mujoco.mj_geomDistance(m, d, 0, 1, 1.0, None) < -D else (lo, z)
    mujoco.mj_forward(m, d)
    agg = ContactAggregator(m, np.array([0, 1]), np.array([-1, -1]), ["a", "b"])
    agg.begin()
    agg.add_step(m, d)
    tc = agg.finish()
    assert len(tc) == 1
    assert tc.depth[0] == pytest.approx(D - A, abs=2e-4)
    assert tc.depth_raw[0] == pytest.approx(D + A * (1.0 / factor - 1.0), abs=2e-4)
