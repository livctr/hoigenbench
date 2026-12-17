"""hoigenbench.skills.grip: the regulator on synthetic observations (no physics): load estimate, grip level, anticipation
in phase with the planned load, the 70 ms slip reflex, the release ramp, and the floor hand-over to alpha."""
import math

import numpy as np
import pytest

from hoigenbench.skills.grip import G, GripRegulator, GripSpec

HZ = 60.0
NAMES = ["R_thumb", "R_index", "R_middle", "R_ring", "R_little", "L_thumb", "L_index", "L_middle", "L_ring", "L_little"]


def make_info():
    return {"grip_channels": {"names": NAMES, "min_effective": 0.05, "range": [0.0, 1.0]},
            "link_names": ["RightHand", "RightHandThumb3", "RightHandIndex4"], "object_names": ["cup"], "control_hz": HZ}


def make_obs(t, F_links, p_obj=(0.0, 0.0, 0.1), v_obj=(0.0, 0.0, 0.0), p_hand=(0.0, -0.1, 0.1)):
    contacts = [{"a": link, "b": "cup", "force": F, "point": np.zeros(3), "normal": np.array([0, 1.0, 0])}
                for link, F in F_links.items() if F > 0.05]
    I = np.array([1.0, 0.0, 0.0, 0.0])
    return {"t": t, "contacts": contacts, "obj_pos": [np.asarray(p_obj, float)], "obj_quat": [I],
            "obj_vel": [np.r_[np.asarray(v_obj, float), 0, 0, 0]], "link_pos": [np.asarray(p_hand, float)] * 3,
            "link_quat": [I] * 3}


def test_load_and_goal_at_rest():
    reg = GripRegulator(make_info(), GripSpec(obj="cup", mass_kg=0.4, ratio=1.35, mu_rigid=1.0))
    obs = make_obs(0.0, {"RightHand": 5.0, "RightHandIndex4": 3.0})
    cmd = reg.update(obs, np.full(10, 0.2))
    L = 0.4 * G
    assert abs(cmd.diag["L"] - L) < 1e-6
    # the pad's mu (contact_model.mu_load at 3 N, ~1.0) and the rigid palm's 1.0 give F_goal = ratio L / mu
    assert 1.2 * L < cmd.diag["F_goal"] < 1.6 * L
    assert cmd.diag["GF_over_LF"] == pytest.approx(8.0 / L)


def test_tracks_down_to_the_goal_and_keeps_the_pattern():
    """Too much grip: the common effort scale falls (fingers keep their ratios); it never goes below the floor."""
    reg = GripRegulator(make_info(), GripSpec(obj="cup", mass_kg=0.4, ratio=1.35, k_track=6.0))
    base = np.array([0.3, 0.1, 0.2, 0.2, 0.2] + [1.0] * 5)
    grip = base.copy()
    for k in range(120):
        obs = make_obs(k / HZ, {"RightHand": 20.0, "RightHandIndex4": 10.0})   # 30 N against a 3.9 N load
        cmd = reg.update(obs, grip)
        grip = cmd.grip
    assert grip[0] < base[0] and grip[1] >= 0.05
    assert np.allclose(grip[5:], 1.0)                                    # the other hand untouched
    assert grip[0] / grip[2] == pytest.approx(base[0] / base[2], rel=1e-6) or grip[0] == 0.05
    # at the floor the regulator lowers alpha instead
    assert cmd.alpha < 1.0


def test_anticipation_leads_the_measured_load():
    """With a planned upward acceleration the goal rises before the object moves."""
    reg = GripRegulator(make_info(), GripSpec(obj="cup", mass_kg=0.4, ratio=1.35))
    obs = make_obs(0.0, {"RightHand": 6.0})
    c0 = reg.update(obs, np.full(10, 0.2))
    c1 = reg.update(make_obs(1 / HZ, {"RightHand": 6.0}), c0.grip, a_planned=np.array([0, 0, 3.0]))
    assert c1.diag["L_pred"] > c0.diag["L"] * 1.25
    assert c1.diag["F_goal"] > c0.diag["F_goal"] * 1.25


def test_slip_reflex_latency_and_release():
    reg = GripRegulator(make_info(), GripSpec(obj="cup", mass_kg=0.4, ratio=1.35, reflex_latency_s=0.07))
    grip = np.full(10, 0.2)
    t_slip = None
    fired_at = None
    for k in range(60):
        t = k / HZ
        z = 0.1 - (0.02 * (t - 0.3) if t > 0.3 else 0.0)                 # the object starts sliding at 0.3 s, 20 mm/s
        cmd = reg.update(make_obs(t, {"RightHand": 6.0}, p_obj=(0, 0, z)), grip)
        grip = cmd.grip
        if t_slip is None and cmd.diag["slips"] > 0:
            t_slip = t
        if fired_at is None and cmd.diag["reflex_fired"]:
            fired_at = t
    assert t_slip is not None and fired_at is not None
    assert 0.05 <= fired_at - t_slip <= 0.1                               # ~70 ms after detection
    assert reg.ratio > 1.35 and reg.beta > 1.0
    # release: efforts ramp to the floor, alpha to 0
    reg.release(1.0)
    for k in range(30):
        cmd = reg.update(make_obs(1.0 + k / HZ, {"RightHand": 6.0}), grip)
        grip = cmd.grip
    assert cmd.releasing and np.allclose(grip[:5], 0.05) and cmd.alpha == pytest.approx(0.0)


def test_other_hand_and_channel_subset():
    reg = GripRegulator(make_info(), GripSpec(obj="cup", side="L", channels=("L_thumb", "L_index")))
    assert reg.hand_link == "LeftHand" and reg.idx == [5, 6]


def test_light_object_floor_on_a_tripod_pinch():
    """A 3 g cap in a tripod: the ratio law asks for ~0.05 N; the floor keeps F_goal at F_min_contact per tip pad
    (3 x 0.6 N), so the efforts do not run to the channel floor and alpha stays up (2026-11-13).
    On the glass (0.4 kg, ~5 N goal) the floor does not bind: test_load_and_goal_at_rest's bounds hold unchanged."""
    info = make_info()
    info["link_names"] = ["RightHand", "RightHandThumb3", "RightHandIndex4", "RightHandMiddle4"]
    info["object_names"] = ["cap"]
    spec = GripSpec(obj="cap", channels=("R_thumb", "R_index", "R_middle"), mass_kg=0.003, ratio=1.35)
    reg = GripRegulator(info, spec)
    contacts = {"RightHandThumb3": 1.0, "RightHandIndex4": 1.0, "RightHandMiddle4": 1.0}
    grip = np.full(10, 0.3)
    for k in range(120):
        obs = make_obs(k / HZ, contacts)
        obs["contacts"] = [{**c, "b": "cap"} for c in obs["contacts"]]
        obs["link_pos"] = [np.array([0.0, -0.1, 0.1])] * 4
        obs["link_quat"] = [np.array([1.0, 0, 0, 0])] * 4
        cmd = reg.update(obs, grip)
        grip = cmd.grip
    assert cmd.diag["F_floor"] == pytest.approx(1.8)
    assert cmd.diag["F_goal"] == pytest.approx(1.8)
    # measured 3 N total (the fake contacts never yield) vs the 1.8 N goal: the efforts come down to the floor and
    # alpha retreats a little; without the floor the goal is ~0.04 N and alpha collapses much further
    alpha_floor = cmd.alpha
    # without the floor the goal would be ~0.04 N and the efforts would be at the channel floor by now
    reg0 = GripRegulator(info, GripSpec(obj="cap", channels=("R_thumb", "R_index", "R_middle"), mass_kg=0.003, F_min_contact=0.0))
    grip = np.full(10, 0.3)
    for k in range(120):
        obs = make_obs(k / HZ, contacts)
        obs["contacts"] = [{**c, "b": "cap"} for c in obs["contacts"]]
        obs["link_pos"] = [np.array([0.0, -0.1, 0.1])] * 4
        obs["link_quat"] = [np.array([1.0, 0, 0, 0])] * 4
        cmd0 = reg0.update(obs, grip)
        grip = cmd0.grip
    assert grip[NAMES.index("R_index")] == pytest.approx(0.05) and cmd0.alpha < alpha_floor
    assert cmd0.diag["F_goal"] < 0.1 and cmd0.alpha == pytest.approx(0.0)


# ---- torque-driven turning grip ---------------------------------------------------------------------------------------
def test_twist_grip_goal_follows_the_torque_and_floors_each_digit():
    from hoigenbench.skills.grip import TwistGrip, TwistGripSpec
    mu = lambda F: 1.0
    g = TwistGrip(TwistGripSpec(radius=0.0152, mu_tip=mu, mode="depth"), {"thumb": 1.0, "index": 1.0, "middle": 1.0}, 1 / 60)
    goal_b, floor_b = g.goals(0.12)
    goal_r, floor_r = g.goals(0.06)
    # Coulomb share 0.12 / (3 x 0.0152) = 2.63 N per tip, x 1.35; the running torque halves it (the 1 N floor binds)
    assert goal_b["thumb"] == pytest.approx(1.35 * 2.63, abs=0.02) and floor_b["thumb"] == pytest.approx(2.63, abs=0.01)
    assert goal_r["thumb"] == pytest.approx(1.35 * 1.316, abs=0.02) and goal_r["thumb"] < goal_b["thumb"]
    # a digit under its slip floor squeezes faster than one merely under its goal
    a0 = dict(g.af)
    for _ in range(10):
        g.update(0.0, {"thumb": 1.0, "index": 3.2, "middle": 3.6}, 0.12)
    assert g.af["thumb"] - a0["thumb"] > 2.0 * max(g.af["index"] - a0["index"], 1e-6)
    # a digit off the part closes slowly until it touches
    before = g.af["middle"]
    g.update(0.2, {"thumb": 3.5, "index": 3.5}, 0.12)
    assert g.af["middle"] > before


def test_twist_grip_saturated_mode_sets_force_by_effort_and_ramps_depth():
    from hoigenbench.skills.grip import TwistGrip, TwistGripSpec
    g = TwistGrip(TwistGripSpec(radius=0.0152, mu_tip=lambda F: 1.0), {"thumb": 0.9, "index": 0.9, "middle": 0.9}, 1 / 60)
    g.update(0.0, {"thumb": 1.0, "index": 1.0, "middle": 1.0}, 0.12)
    e0 = dict(g.efforts())
    assert all(0.05 <= v <= 0.5 for v in e0.values())
    assert g.af["thumb"] == pytest.approx(0.9 + 2.0 / 60, abs=1e-6)     # ramped toward the saturated depth, no step
    for k in range(60):
        g.update(k / 60, {"thumb": 1.0, "index": 8.0, "middle": 3.6}, 0.12)
    e = g.efforts()
    assert e["thumb"] > e0["thumb"] and e["index"] < e0["index"]           # weak digit up, strong digit down
    assert g.af["thumb"] == pytest.approx(0.9 + 0.8, abs=1e-6)
