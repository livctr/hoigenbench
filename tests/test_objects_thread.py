"""The cap's thread, end to end with the full water fill: unscrew in 3 strokes with releases, lift off, put back,
re-screw in strokes (re-engagement without a snap, seating at h_seat, no over-tightening), seat stiffness under
fingertip loads, and a capped bottle turned upside down (no leaks).

The "hand" is a speed-controlled torque on the cap (3 rad/s, <= 0.3 N m; CapTurner) and mocap welds for holding
the bottle and carrying the cap. Numbers go to results/objects/thread.json.
"""
import json
import math
from pathlib import Path

import numpy as np

from hoigenbench.sim.objects._geom import quat_to_mat
from hoigenbench.sim.objects._standalone import TABLE_Z, CapTurner, Gripper, Standalone, build_parts, rel_pose, smoothstep

OUT = Path(__file__).resolve().parent.parent / "results" / "objects"


def test_unscrew_lift_rescrew_seat():
    parts = build_parts([("threaded_bottle", "bottle", {}, [0.0, 0.2, TABLE_Z], None)])
    sim = Standalone(parts, grippers=[Gripper("gb", "bottle", True), Gripper("gc", "cap", False, solref="0.02 1")])
    m, d = sim.model, sim.data
    hook = sim.hooks[0]
    names = parts[0].particles
    c = sim.constants["objects"]["cap"]
    h_seat, h_free, phi_eng = c["h_seat"], c["h_free"], c["phi_eng"]
    turner = CapTurner(sim)
    res: dict = {"breakaway_torque_Nm": c["breakaway_torque"], "running_torque_Nm": c["running_torque"]}
    sim.step(100)
    turner.update()

    # extra/* vs poses while engaged: h from the pose, yaw change vs follower angle
    consistency = []

    def check_extra():
        if hook.engaged and hook.blend is None:
            ex = hook.extra(m, d)
            p_rel, _ = rel_pose(sim, "bottle", "cap")
            consistency.append((abs(ex["cap_thread_h"] - p_rel[2]),
                                abs((ex["cap_thread_angle"] - phi0) - (turner.yaw - yaw0))))

    phi0, yaw0 = hook.extra(m, d)["cap_thread_angle"], turner.yaw

    # ---- unscrew: 3 strokes of ~135 deg CCW with 0.3 s releases
    strokes, releases = [], []
    for k in range(4):
        if not hook.engaged:
            break
        turned, dur = turner.stroke(+1, 135.0, on_step=check_extra)
        strokes.append({"deg": turned, "s": dur, "phi_deg": math.degrees(hook.extra(m, d)["cap_thread_angle"]),
                        "engaged_after": bool(hook.engaged)})
        lo, hi = turner.release(0.3, on_step=check_extra)
        releases.append({"counter_rot_deg": -lo, "coast_deg": hi})
    res["unscrew_strokes"] = strokes
    res["unscrew_releases"] = releases
    res["unscrew_total_deg"] = math.degrees(turner.yaw - yaw0)
    res["extra_consistency_max"] = {"h_mm": 1000 * max(x[0] for x in consistency),
                                    "angle_deg": math.degrees(max(x[1] for x in consistency))}
    assert len(strokes) == 3, strokes                      # 3 natural strokes free the cap
    assert not hook.engaged
    assert res["unscrew_total_deg"] >= math.degrees(phi_eng) - 1.0
    assert all(r["counter_rot_deg"] <= 10.0 for r in releases[:2])
    assert res["extra_consistency_max"]["h_mm"] < 0.2 and res["extra_consistency_max"]["angle_deg"] < 1.0
    p_rel, _ = rel_pose(sim, "bottle", "cap")
    res["h_after_release_mm_minus_hfree"] = 1000 * (p_rel[2] - h_free)

    # ---- lift the cap off the neck
    sim.attach("gc", True)
    g0, _ = sim.gripper_pose("gc")
    for k in range(300):
        sim.set_gripper("gc", g0 + np.array([0, 0, 0.03 * smoothstep(k / 250)]))
        sim.step(1)
    p_rel, _ = rel_pose(sim, "bottle", "cap")
    res["lifted_h_minus_hfree_mm"] = 1000 * (p_rel[2] - h_free)
    res["lifted_bottle_cap_force_N"] = sim.contact_force("bottle", "cap")
    assert p_rel[2] > h_free + 0.005 and res["lifted_bottle_cap_force_N"] == 0.0 and not hook.engaged

    # ---- put it back on the neck (carried by the gripper, set down on the thread start, released)
    pb, qb = sim.body_pose("bottle")
    Rb = quat_to_mat(qb)
    hi_pt = pb + Rb @ np.array([0, 0, h_free + 0.006])
    lo_pt = pb + Rb @ np.array([0, 0, h_free + 0.0008])
    pc0, _ = sim.gripper_pose("gc")
    for k in range(250):
        sim.set_gripper("gc", pc0 + (hi_pt - pc0) * smoothstep(k / 200), qb)
        sim.step(1)
    for k in range(200):
        sim.set_gripper("gc", hi_pt + (lo_pt - hi_pt) * smoothstep(k / 150), qb)
        sim.step(1)
    sim.attach("gc", False)
    for k in range(150):
        sim.step(1)
    turner.update()
    p_rel, _ = rel_pose(sim, "bottle", "cap")
    res["placed_h_minus_hfree_mm"] = 1000 * (p_rel[2] - h_free)
    assert not hook.engaged and abs(p_rel[2] - h_free) < 0.001

    # ---- re-screw: CW strokes; record the engagement and the cap's motion around it
    log = []
    eng = {}

    def on_step():
        p_rel, _ = rel_pose(sim, "bottle", "cap")
        log.append((float(d.time), bool(hook.engaged), float(p_rel[2]), turner.yaw,
                    float(hook.extra(m, d)["cap_thread_h"]), float(np.linalg.norm(d.qvel[m.jnt_dofadr[m.joint("cap_free").id]:][:3]))))
        if hook.engaged and not eng:
            eng.update({"t": float(d.time), "h_thread_minus_hfree_mm": 1000 * (log[-1][4] - h_free),
                        "h_cap_minus_hfree_mm": 1000 * (p_rel[2] - h_free),
                        "phi_deg": math.degrees(hook.extra(m, d)["cap_thread_angle"]), "yaw": turner.yaw,
                        "cw_before_catch_deg": math.degrees(yaw_place - turner.yaw)})

    yaw_place = turner.yaw
    sc_strokes = []
    for k in range(5):
        turned, dur = turner.stroke(-1, 135.0, timeout=1.5, on_step=on_step)
        lo, hi = turner.release(0.3, on_step=on_step)
        p_rel, _ = rel_pose(sim, "bottle", "cap")
        sc_strokes.append({"deg": turned, "s": dur, "h_minus_hseat_mm": 1000 * (p_rel[2] - h_seat),
                           "counter_rot_deg": hi})
        if hook.engaged and abs(p_rel[2] - h_seat) < 0.0002:
            break
    res["screw_strokes"] = sc_strokes
    res["engagement"] = eng
    assert eng, "never re-engaged"
    # no snap: cap speed and per-step h change during the 0.3 s after the engagement (before it, the free cap spins
    # on the thread start and wobbles a little)
    i_e = next(i for i, x in enumerate(log) if x[1])
    win = log[i_e: i_e + 150]
    res["engagement_cap_speed_max_mps"] = max(x[5] for x in win)
    res["engagement_h_step_max_mm"] = 1000 * max(abs(win[i + 1][2] - win[i][2]) for i in range(len(win) - 1))
    p_rel, q_rel = rel_pose(sim, "bottle", "cap")
    res["seated_h_err_mm"] = 1000 * (p_rel[2] - h_seat)
    res["cw_engagement_to_seat_deg"] = math.degrees(eng["yaw"] - turner.yaw)
    res["cw_place_to_seat_deg"] = math.degrees(yaw_place - turner.yaw)
    res["engagement_window"] = [(round(x[0] - eng["t"], 3), x[1], round(1000 * (x[2] - h_free), 3), round(x[5], 4))
                                for x in win[::5]]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "thread.json").write_text(json.dumps(res, indent=1, default=float))
    assert abs(eng["h_thread_minus_hfree_mm"]) < 0.5           # engages at the thread start
    assert res["engagement_cap_speed_max_mps"] < 0.02 and res["engagement_h_step_max_mm"] < 0.05
    assert abs(res["seated_h_err_mm"]) < 0.35                  # rubric's seat test (and the task's 1.5 mm)
    assert res["cw_engagement_to_seat_deg"] >= 0.9 * math.degrees(phi_eng)

    # ---- no over-tightening, and seat stiffness under fingertip loads
    axis = d.xmat[m.body("bottle").id].reshape(3, 3)[:, 2]
    ex_axis = d.xmat[m.body("bottle").id].reshape(3, 3)[:, 0]

    def hold(w, sec=0.5):
        hs, tilts = [], []
        for k in range(int(sec / 0.002)):
            sim.step(1, xfrc={"cap_engaged": w})             # fingertip loads land on the engaged colliders
            p_rel, q_rel = rel_pose(sim, "bottle", "cap")
            hs.append(p_rel[2] - h_seat)
            tilts.append(math.degrees(math.acos(min(1.0, quat_to_mat(q_rel)[2, 2]))))
        return {"h_err_mm": 1000 * float(np.mean(hs[-50:])), "h_err_max_mm": 1000 * float(np.abs(hs).max()),
                "tilt_deg": float(np.max(tilts)), "phi_deg": math.degrees(hook.extra(m, d)["cap_thread_angle"])}

    res["load_cw_0.3Nm_1s"] = hold(np.r_[0, 0, 0, -0.3 * axis], 1.0)
    res["load_push10N_cw0.1Nm"] = hold(np.r_[-10 * axis, -0.1 * axis])
    res["load_radial10N"] = hold(np.r_[10 * ex_axis, 0, 0, 0])
    res["load_pull10N"] = hold(np.r_[10 * axis, 0, 0, 0])
    sim.step(100)
    p_rel, _ = rel_pose(sim, "bottle", "cap")
    res["seated_h_err_after_loads_mm"] = 1000 * (p_rel[2] - h_seat)
    assert res["load_cw_0.3Nm_1s"]["h_err_max_mm"] < 0.05 and res["load_cw_0.3Nm_1s"]["phi_deg"] > -0.5
    assert abs(res["load_push10N_cw0.1Nm"]["h_err_mm"]) < 0.3
    assert res["load_radial10N"]["tilt_deg"] < 1.0
    assert abs(res["seated_h_err_after_loads_mm"]) < 0.05

    # ---- capped bottle upside down and back (slowly, 2 s each way): no leaks, cap stays seated
    p0, q0 = sim.body_pose("bottle")
    sim.attach("gb", True)
    for k in range(2000):
        th = math.pi * smoothstep(min(k, 1000) / 900) * (1 - smoothstep((k - 1000) / 900) if k > 1000 else 1)
        sim.set_gripper("gb", p0 + np.array([0, 0, 0.25 * math.sin(th / 2) + 0.12 * smoothstep(k / 300)]),
                        np.array([math.cos(th / 2), math.sin(th / 2), 0, 0]))
        sim.step(1)
    P = sim.particle_pos(names)
    p_rel, _ = rel_pose(sim, "bottle", "cap")
    res["inverted_leaks"] = len(names) - sim.count_inside("bottle", P)
    res["inverted_h_err_mm"] = 1000 * (p_rel[2] - h_seat)
    assert res["inverted_leaks"] == 0 and hook.engaged and abs(res["inverted_h_err_mm"]) < 0.3

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "thread.json").write_text(json.dumps(res, indent=1, default=float))
    print("\nthread:", json.dumps(res, indent=1, default=float))


def test_unscrewed_cap_collides():
    """A cap compiled engaged has all-zero body-level collision bits on its free body; the hook must refresh them when
    it frees the cap, or the cap falls through the table and the fingers (found by the object-level oracle)."""
    import mujoco
    parts = build_parts([("threaded_bottle", "bottle", {}, [0.0, 0.2, TABLE_Z], None)])
    sim = Standalone(parts, grippers=[Gripper("gb", "bottle", True)])
    m, d = sim.model, sim.data
    hook = sim.hooks[0]
    cap = m.body("cap").id
    assert m.body_conaffinity[cap] == 0                      # as compiled (engaged)
    hook._set_engaged(m, d, False)
    assert m.body_conaffinity[cap] != 0 and m.body_conaffinity[m.body("cap_engaged").id] == 0
    ja = m.jnt_qposadr[m.joint("cap_free").id]
    d.qpos[ja:ja + 7] = [0.15, 0.35, TABLE_Z + 0.02, 1, 0, 0, 0]
    d.qvel[m.jnt_dofadr[m.joint("cap_free").id]:][:6] = 0.0
    mujoco.mj_forward(m, d)
    sim.step(500)
    assert TABLE_Z - 0.002 < d.xpos[cap][2] < TABLE_Z + 0.01, d.xpos[cap]
    hook._set_engaged(m, d, True)                            # and back: the free cap's bits are cleared again
    assert m.body_conaffinity[cap] == 0
