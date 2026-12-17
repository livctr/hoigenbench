"""hoigenbench.skills.scene on the drink_water info (no-water scene, built once): object views from the constants and
from the XML fallback, masses, support surfaces, contacts, and fill fraction against the rubric's container maths."""
from __future__ import annotations

import numpy as np
import pytest

from hoigenbench.skills.scene import SceneModel, height_for_volume


@pytest.fixture(scope="module")
def dw():
    from hoigenbench.sim.env import Env, no_water_overrides
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    env = Env(task, overrides=no_water_overrides(task))
    obs = env.reset()
    return env.info, obs


@pytest.fixture(scope="module")
def scene(dw):
    info, obs = dw
    s = SceneModel(info)
    s.update(obs)
    return s


def test_objects_from_constants(scene):
    cup, bottle, cap = scene.obj("cup"), scene.obj("bottle"), scene.obj("cap")
    assert cup.kind == "cone" and bottle.kind == "cylinder" and cap.kind == "cap"
    assert abs(cup.radius_at(0.0) - 0.030) < 2e-4 and abs(cup.radius_at(0.08) - 0.035) < 2e-4   # 3 mm wall
    assert abs(cup.height - 0.08) < 1e-9
    assert abs(bottle.radius_at(0.10) - 0.034) < 1e-9 and abs(bottle.radius_at(0.19) - 0.0137) < 1e-4  # neck
    assert abs(cap.radius - 0.0152) < 1e-9
    assert np.allclose(cup.base, [0.13, 0.22, 0.74], atol=0.01) and cup.tilt_deg < 1.0
    assert np.allclose(cup.top, cup.base + [0, 0, 0.08], atol=1e-3)
    assert np.allclose(cup.to_world(cup.to_local([0.2, 0.3, 0.9])), [0.2, 0.3, 0.9])


def test_masses_from_xml(scene):
    # no-water mode: the 77 g fill rides in the bottle as a rigid load; the free cap is not part of the bottle
    assert abs(scene.obj("bottle").mass - 0.277) < 0.002
    assert abs(scene.obj("cup").mass - 0.2) < 1e-6 and abs(scene.obj("cap").mass - 0.003) < 1e-6


def test_xml_fallback_matches_constants(scene):
    for name, tol_r, tol_h in (("cup", 0.002, 0.003), ("bottle", 0.002, 0.003), ("cap", 0.001, 0.002)):
        o = scene.obj(name)
        prof, h, kind = scene._from_xml(name)
        assert abs(h - o.height) < tol_h, (name, h, o.height)
        for z in np.linspace(0.1, 0.9, 5) * o.height:
            if name == "bottle" and z > 0.14:              # the shoulder / neck: the XML bins are coarse there
                continue
            assert abs(np.interp(z, prof[:, 0], prof[:, 1]) - o.radius_at(z)) < tol_r, (name, z)


def test_xml_fallback_used_without_constants(dw):
    info, obs = dw
    info2 = dict(info)
    info2["constants"] = {k: v for k, v in info["constants"].items() if k != "objects"}
    s = SceneModel(info2)
    s.update(obs)
    assert s.obj("cup").source == "xml" and abs(s.obj("cup").radius - 0.035) < 0.002


def test_support_and_contacts(scene):
    assert scene.support_z((0.0, 0.3)) == scene.table_z and scene.support_z((0.0, -0.3)) == 0.0
    scene.contacts = [{"a": "RightHandIndex4", "b": "cup", "force": 2.0}, {"a": "cup", "b": "RightHand", "force": 3.0},
                      {"a": "RightHandIndex4", "b": "cup", "force": 1.0}, {"a": "LeftHand", "b": "cup", "force": 0.2}]
    assert scene.contact_force("cup", "RightHandIndex4") == 3.0
    assert scene.touching("RightHand", "cup") == ["RightHand", "RightHandIndex4"]
    assert scene.touching("LeftHand", "cup") == [] and scene.touching("LeftHand", "cup", min_N=0.1) == ["LeftHand"]
    scene.contacts = []


def test_fill_fraction_matches_rubric(scene):
    from hoigenbench.rubric.containers import Profile
    cup = scene.obj("cup")
    prof = np.asarray(cup.extra["interior_profile"], float)
    rng = np.random.default_rng(0)
    pts = []
    while len(pts) < 300:                                   # particles uniformly in the lower part of the interior
        x, y, z = rng.uniform(-0.032, 0.032), rng.uniform(-0.032, 0.032), rng.uniform(0.006, 0.05)
        if np.hypot(x, y) <= np.interp(z, prof[:, 0], prof[:, 1]) - 0.001:
            pts.append(cup.to_world([x, y, z]))
    outside = [cup.to_world([0.0, 0.0, 0.15]), cup.to_world([0.06, 0.0, 0.03])]
    scene.particles = np.array(pts + outside)
    assert scene.particles_inside("cup") == 300
    P = Profile(prof)
    want = P.height_for_volume(300 * scene.v_p) / float(cup.extra["inner_height"])
    assert abs(scene.fill_fraction("cup") - want) < 1e-6
    assert abs(height_for_volume(prof, 300 * scene.v_p) - P.height_for_volume(300 * scene.v_p)) < 1e-6
    assert scene.particles_in_flight("cup") == 1            # the one over the mouth
    assert 0.0 < scene.volume_fraction("cup") < 1.0
    scene.particles = None
    assert scene.fill_fraction("cup") == 0.0
