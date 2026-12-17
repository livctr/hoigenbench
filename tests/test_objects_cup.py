"""cup: constants against the analytic frustum, and a drop test (200 particles poured in from above: all stay inside,
the cup stays put and upright, nothing jitters afterwards)."""
import math

import numpy as np
import pytest

from hoigenbench.sim.objects import particles as P
from hoigenbench.sim.objects.base import ObjectParts
from hoigenbench.sim.objects.cup import cup_dims
from hoigenbench.sim.objects._geom import quat_to_mat
from hoigenbench.sim.objects._standalone import TABLE_Z, Standalone, build_parts


def test_cup_constants():
    (parts,) = build_parts([("cup", "cup", {}, [0.1, 0.2, TABLE_Z], None)])
    c = parts.constants["cup"]
    d = cup_dims({})
    rb, rt, H = d["rb"], d["rt"], d["H"]
    assert c["V_cup"] == pytest.approx(math.pi * H / 3 * (rb * rb + rb * rt + rt * rt), rel=1e-6)
    assert c["rim_z"] == pytest.approx(c["interior_profile"][-1][0])
    assert c["inner_height"] == pytest.approx(c["rim_z"] - c["interior_profile"][0][0])
    assert c["outer_radius"] > rt
    assert parts.entities == {"cup": ["cup"]} and parts.object_frames == {"cup": "cup"}
    # the fill is sized so that the pour must be stopped deliberately: all the water overfills the cup
    (bp,) = build_parts([("threaded_bottle", "bottle", {"fill_count": 0}, [0, 0.2, TABLE_Z], None)])
    pc = bp.constants["_top"]["particles"]
    from hoigenbench.sim.objects.bottle import bottle_dims
    total = bottle_dims({})["N"] * pc["v_p"]
    from hoigenbench.sim.objects._geom import profile_volume
    V75 = profile_volume(c["interior_profile"], c["interior_profile"][0][0] + 0.75 * H)
    assert total >= 1.3 * V75 and total > c["V_cup"]


def test_cup_holds_dropped_particles():
    cup_pos = np.array([0.1, 0.2, TABLE_Z])
    (cup,) = build_parts([("cup", "cup", {}, cup_pos, None)])
    d = cup_dims({})
    pp = dict(P.PARTICLE_DEFAULTS)
    n = 200
    init = P.random_in_cylinder(n, pp["radius"], d["rb"], 0.0, packing=0.25) + cup_pos + np.array([0, 0, 0.03])
    names = P.particle_names("drop", n)
    drops = ObjectParts(name="drop", worldbody=P.particle_bodies_xml(names, init, 2.8e-4, pp), particles=names)
    sim = Standalone([cup, drops])
    sim.step(1250)                                          # 2.5 s
    pts = sim.particle_pos(names)
    inside = sim.count_inside("cup", pts)
    p, q = sim.body_pose("cup")
    tilt = math.degrees(math.acos(quat_to_mat(q)[2, 2]))
    v = np.abs(sim.data.qvel).max()
    assert inside == n
    assert np.linalg.norm(p - cup_pos) < 0.002 and tilt < 1.0
    assert v < 0.02
