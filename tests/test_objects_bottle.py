"""threaded_bottle: geometry/constants sanity and the 3 s rest test (cap seated, 0 leaks, no jitter).

Run: .venv/bin/python -m pytest -q tests/test_objects_bottle.py -s   (numbers go to results/objects/rest.json)
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from hoigenbench.sim.objects import bottle as B
from hoigenbench.sim.objects._geom import profile_volume
from hoigenbench.sim.objects._standalone import TABLE_Z, Standalone, build_parts, rel_pose

OUT = Path(__file__).resolve().parent.parent / "results" / "objects"


def _save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, default=float))


def test_constants_and_geometry():
    (parts,) = build_parts([("threaded_bottle", "bottle", {"fill_count": 0}, [0, 0.2, TABLE_Z], None)])
    c = parts.constants
    b, cap = c["bottle"], c["cap"]
    for k in ("entity", "up_axis", "radius", "height", "shoulder_z", "mouth_z", "mouth_radius", "interior_profile"):
        assert k in b
    for k in ("entity", "parent", "R_cap", "height", "h_seat", "h_free", "phi_eng", "pitch"):
        assert k in cap
    assert cap["parent"] == "bottle"
    # thread arithmetic and the decided 3-stroke design (phi_eng 360-420 deg)
    assert cap["h_free"] - cap["h_seat"] == pytest.approx(cap["pitch"] * cap["phi_eng"] / (2 * math.pi), abs=2e-6)
    assert 360 <= math.degrees(cap["phi_eng"]) <= 420
    # the seated cap covers the mouth; the shoulder is below the seated cap's skirt
    assert b["mouth_z"] < cap["h_seat"] + cap["height"]
    assert b["shoulder_z"] < cap["h_seat"]
    prof = np.array(b["interior_profile"])
    assert np.all(np.diff(prof[:, 0]) > 0)
    assert prof[-1, 0] == pytest.approx(b["mouth_z"])
    assert prof[-1, 1] == pytest.approx(b["mouth_radius"])
    assert 4.5e-4 < profile_volume(prof) < 6.5e-4          # a "500 ml" bottle
    # clearances (the free cap meets the neck only through its cylinder proxies): the lip clears the neck cylinder,
    # catches on the thread envelope, and the skirt clears the thread envelope
    d = B.bottle_dims({})
    assert d["neck_out"] < d["lip_in"] < d["thread_r"] < d["skirt_in"]
    assert d["z_thread_top"] < d["h_free"] < d["z_thread_top"] + 0.001
    # naming: every body/geom prefixed with its object's name
    import re
    for nm in re.findall(r'name="([^"]+)"', parts.worldbody):
        assert nm.startswith(("bottle", "cap")), nm
    assert parts.entities["cap"] == ["cap", "cap_engaged"] and parts.object_frames == {"bottle": "bottle", "cap": "cap"}


def test_rest_3s():
    parts = build_parts([("threaded_bottle", "bottle", {}, [-0.1, 0.2, TABLE_Z], None),
                         ("cup", "cup", {}, [0.1, 0.2, TABLE_Z], None)])
    sim = Standalone(parts)
    m, d = sim.model, sim.data
    hook = sim.hooks[0]
    names = parts[0].particles
    N = len(names)
    assert N == parts[0].constants["_top"]["particles"]["N"]
    assert set(parts[0].init_qpos) >= set(names)
    assert sim.count_inside("bottle", sim.particle_pos(names)) == N
    p_start, q_start = sim.body_pose("bottle")
    cup_start, _ = sim.body_pose("cup")
    t0 = time.time()
    h_err, speeds, inside, forces = [], [], [], []
    for k in range(1500):                                   # 3 s
        sim.step(1)
        if k % 25 == 0:
            p_rel, q_rel = rel_pose(sim, "bottle", "cap")
            h_err.append(p_rel[2] - hook.h_seat)
            speeds.append(float(np.abs(d.qvel[m.jnt_dofadr[m.joint("bottle_free").id]:][:6]).max()))
            inside.append(sim.count_inside("bottle", sim.particle_pos(names)))
            forces.append(hook.constraint_contacts(m, d)[0][2])
    wall = time.time() - t0
    p_end, q_end = sim.body_pose("bottle")
    cup_end, _ = sim.body_pose("cup")
    vmax = np.abs(d.qvel.reshape(-1)).max()
    lin_p = np.array([np.linalg.norm(d.qvel[m.jnt_dofadr[m.joint(n).id]:][:3]) for n in names])
    ex = hook.extra(m, d)
    res = {
        "N": N, "cap_h_err_mm_max": 1000 * float(np.abs(h_err).max()), "engaged": ex["cap_thread_engaged"],
        "leaks": int(N - min(inside)), "bottle_disp_mm": 1000 * float(np.linalg.norm(p_end - p_start)),
        "bottle_speed_max_last1s": float(max(speeds[-20:])), "cup_disp_mm": 1000 * float(np.linalg.norm(cup_end - cup_start)),
        "particle_speed_max_end": float(lin_p.max()), "constraint_contact_N_min": float(min(forces)),
        "wall_s_per_sim_s": wall / 3.0, "ncon": int(d.ncon),
    }
    _save("rest.json", res)
    print("\nrest:", res)
    assert res["engaged"] == 1.0
    assert res["cap_h_err_mm_max"] < 0.05
    assert res["leaks"] == 0
    assert res["bottle_disp_mm"] < 0.2 and res["cup_disp_mm"] < 0.2
    assert res["bottle_speed_max_last1s"] < 5e-3              # m/s or rad/s: stationary
    assert res["particle_speed_max_end"] < 5e-3
    assert res["constraint_contact_N_min"] >= 1.0
    assert ex["cap_thread_angle"] == pytest.approx(0.0, abs=1e-3)
    assert ex["cap_thread_h"] == pytest.approx(hook.h_seat, abs=5e-5)
    assert np.isfinite(vmax)
