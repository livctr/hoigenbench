"""Pouring the granular water from the uncapped bottle into the cup with a careful scripted controller (mocap-held
bottle): the cup must reach 65-85 % of its height with < 0.5 % spill, the mouth must not jam, and the run must stay
fast. Also checks that count_in_cup * v_p matches the settled bed's visible height. Numbers (incl. the fill-vs-time
curve and wall time per simulated second) go to results/objects/pour.json.
"""
import json
import time
from pathlib import Path

import mujoco

from hoigenbench.sim.objects._geom import fill_height, inside_profile
from hoigenbench.sim.objects.particles import bed_surface_height
from hoigenbench.sim.objects._standalone import TABLE_Z, Gripper, Standalone, build_parts, scripted_pour

OUT = Path(__file__).resolve().parent.parent / "results" / "objects"


def test_pour_three_quarters():
    bx, cx = -0.10, 0.10
    parts = build_parts([("threaded_bottle", "bottle", {"engaged": False}, [bx, 0.2, TABLE_Z], None),
                         ("cup", "cup", {}, [cx, 0.2, TABLE_Z], None)])
    sim = Standalone(parts, grippers=[Gripper("gb", "bottle", True, solref="0.01 1")])
    m, d = sim.model, sim.data
    # the cap is off: put it on the table behind the bottle
    ja = m.jnt_qposadr[m.joint("cap_free").id]
    d.qpos[ja:ja + 7] = [bx, 0.32, TABLE_Z + 0.0005, 1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    sim.step(50)
    t0 = time.time()
    res = scripted_pour(sim, "gb", target_fill=0.75, lead_particles=40, mouth_above_rim=0.04, tilt_max=130.0,
                        rate=15.0, back_s=1.0)
    wall = time.time() - t0
    sim_s = d.time - 0.1
    hist = res.pop("history")
    # wall time during the pouring itself
    res["wall_s"] = wall
    res["sim_s"] = sim_s
    res["wall_s_per_sim_s"] = wall / sim_s
    res["pour_duration_s"] = res["t_pour_stop"] - res["t_pour_start"]
    first = next(h for h in hist if h[1] == "pour" and h[5] + h[4] > 0)
    res["tilt_at_first_outflow_deg"] = first[2]
    # flow continuity while pouring (no jam): particles leaving the bottle per 0.1 s
    pour = [h for h in hist if h[1] == "pour" and h[0] >= res["t_pour_start"]]
    outflow = [pour[i][3] - pour[i + 3][3] for i in range(0, len(pour) - 3, 3)]
    res["outflow_per_0.09s_min_max"] = (min(outflow), max(outflow)) if outflow else None
    # v_p check: the bed's visible height in the cup vs the height from count * v_p
    C = sim.constants
    cupc, v_p = C["objects"]["cup"], C["particles"]["v_p"]
    names = parts[0].particles
    L = sim.to_local("cup", sim.particle_pos(names))
    inc = inside_profile(L, cupc["interior_profile"])
    h_vis, phi_b = bed_surface_height(L[inc], C["particles"]["radius"], cupc["interior_profile"])
    res["fill_visible"] = h_vis / cupc["inner_height"]          # half-bulk-packing interface
    res["cup_bulk_packing"] = phi_b
    res["fill_from_v_p"] = fill_height(inc.sum() * v_p, cupc["interior_profile"]) / cupc["inner_height"]
    res["history_columns"] = ["t", "phase", "tilt_deg", "n_bottle", "n_cup", "n_outside", "fill"]
    res["history"] = hist[::2]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pour.json").write_text(json.dumps(res, indent=1, default=float))
    print("\npour:", {k: v for k, v in res.items() if k != "history"})
    assert 0.65 <= res["fill"] <= 0.85
    assert res["spill_frac"] < 0.005
    assert res["tilt_at_first_outflow_deg"] <= 110.0           # pours at a realistic tilt
    assert res["pour_duration_s"] < 10.0
    assert res["outflow_per_0.09s_min_max"][1] > 5              # a real stream, not a trickle
    assert abs(res["fill_visible"] - res["fill_from_v_p"]) < 0.04
    assert res["wall_s_per_sim_s"] < 10.0                      # loose: the machine is shared
