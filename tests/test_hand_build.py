"""The hand's structure (CONTRACT.md section 10.3): names, sizing against the subject's body.xml, joints, actuators,
strength, contact, pad anchors and left/right mirror symmetry. Fast: no long simulations."""
import time

import mujoco
import numpy as np
import pytest

from hoigenbench.sim import hand as H
from hoigenbench.sim.hand import HandSim, build_hand, subject_dims

D = np.deg2rad
FINGERS = ("index", "middle", "ring", "little")
SOMA = {"index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}


@pytest.fixture(scope="module")
def right():
    return build_hand("Right")


@pytest.fixture(scope="module")
def left():
    return build_hand("Left")


def test_names_and_interface(right, left):
    for hp, S, p in ((right, "Right", "R"), (left, "Left", "L")):
        assert hp.side == S
        bodies = set(hp.entity_map)
        for f in ("Index", "Middle", "Ring", "Pinky"):
            assert {f"{S}Hand{f}{k}" for k in (1, 2, 3, 4)} <= bodies
            assert hp.entity_map[f"{S}Hand{f}1"] == f"{S}Hand"           # metacarpals count as the palm
            assert hp.entity_map[f"{S}Hand{f}4"] == f"{S}Hand{f}4"
        assert {f"{S}HandThumb{k}" for k in (1, 2, 3)} <= bodies
        joints = {j["name"]: j for j in hp.joints}
        expect = [f"{p}_thumb_cmc_flex", f"{p}_thumb_cmc_abd", f"{p}_thumb_cmc_opp", f"{p}_thumb_mcp_flex",
                  f"{p}_thumb_ip_flex", f"{p}_ring_cmc_flex", f"{p}_little_cmc_flex"]
        for f in FINGERS:
            expect += [f"{p}_{f}_mcp_flex", f"{p}_{f}_mcp_abd", f"{p}_{f}_pip_flex", f"{p}_{f}_dip_flex"]
        assert sorted(joints) == sorted(expect)
        for f in FINGERS:
            assert joints[f"{p}_{f}_pip_flex"]["kind"] == "coupled"
            assert joints[f"{p}_{f}_mcp_flex"]["kind"] == "actuated"
        acts = {a["name"]: a for a in hp.actuators}
        for f in FINGERS:
            a = acts[f"{p}_{f}_curl"]
            assert a["kind"] == "tendon" and a["target"] == f"{p}_{f}_curl" and a["grip_channel"] == f"{p}_{f}"
            assert acts[f"{p}_{f}_mcp_flex"]["grip_channel"] == f"{p}_{f}"
            assert acts[f"{p}_{f}_mcp_abd"]["grip_channel"] is None
        assert all(acts[n]["grip_channel"] == f"{p}_thumb" for n in acts if "_thumb_" in n)
        assert hp.grip_channels == [f"{p}_{a}" for a in ("thumb", "index", "middle", "ring", "little")]
        assert all(a["group"] == f"{p}_hand" for a in hp.actuators)
        assert len(hp.actuators) == 5 + 2 + 4 * 3
        assert hp.palm_inertial_xml.startswith("<inertial")
        assert set(hp.relaxed_pose) >= set(acts)


def test_sizing_matches_body_xml(right):
    """Joint positions = the subject's body.xml offsets; hand length and mass = the subject's."""
    dims, dl = subject_dims(None, "Right"), subject_dims(None, "Left")
    pos = right.info["rest_joint_pos"]
    off = {k: 0.5 * (v + dl["offsets"][k]) for k, v in dims["offsets"].items()}    # both sides' mean (symmetric)
    dims["mass"] = 0.5 * (dims["mass"] + dl["mass"])
    for f in ("Index", "Middle", "Ring", "Pinky"):
        p2 = np.array(pos[f"RightHand{f}2"])
        assert np.allclose(p2, off[f + "2"], atol=1e-6)
        assert np.allclose(np.array(pos[f"RightHand{f}3"]) - p2, off[f + "3"], atol=1e-6)
        assert np.allclose(np.array(pos[f"RightHand{f}4"]) - np.array(pos[f"RightHand{f}3"]), off[f + "4"], atol=1e-6)
    assert np.allclose(pos["RightHandThumb1"], off["Thumb1"], atol=1e-6)
    assert np.allclose(np.array(pos["RightHandThumb2"]) - pos["RightHandThumb1"], off["Thumb2"], atol=1e-6)
    assert abs(np.linalg.norm(np.array(pos["RightHandThumb3"]) - pos["RightHandThumb2"])
               - np.linalg.norm(off["Thumb3"])) < 1e-6
    # hand length (wrist joint -> middle fingertip) vs subject.json (wrist crease -> tip), within 1.5 cm
    assert abs(right.info["hand_length_m"] * 100 - right.info["subject_hand_length_cm"]) < 1.5
    # hand + pads = the subject's hand mass (body.xml); without pads the hand alone carries it
    assert abs(right.info["mass_kg"] + right.info["pad_mass_kg"] - dims["mass"]) < 1e-6
    assert right.info["pad_mass_kg"] == pytest.approx(0.018, abs=1e-6)
    assert abs(build_hand("Right", pads=False).info["mass_kg"] - dims["mass"]) < 1e-6
    bs = np.array(right.info["bone_scale"])
    assert bs.min() > 0.8 and bs.max() < 1.2
    print("bone_scale", bs.round(3), "g", right.info["skin_scale_g"], "hand length", right.info["hand_length_m"],
          "mass", right.info["mass_kg"])


def test_ranges_and_strength(right):
    acts = {a["name"]: a for a in right.actuators}
    for n, a in acts.items():
        lo, hi = a["ctrlrange"]
        assert lo < 0 < hi or n.endswith("cmc_flex"), n
        if "_abd" in n:
            continue
        assert a["cap_flex"] >= 2.0 * a["cap_ext"], (n, a["cap_flex"], a["cap_ext"])     # flexors much stronger
        assert a["kp"] * 0.6 >= a["cap_flex"], n        # a 0.6 rad margin past closure reaches the cap
    j = {x["name"]: x for x in right.joints}
    assert j["R_index_pip_flex"]["range"][1] == pytest.approx(D(105))
    assert j["R_thumb_cmc_opp"]["range"][1] >= D(45)
    # PIP/DIP passive springs: equal compliance ratio -> DIP = 2/3 PIP in free motion
    pip, dip = j["R_index_pip_flex"], j["R_index_dip_flex"]
    c = dip["tendon_coef"]
    assert (c / dip["stiffness"]) / (1.0 / pip["stiffness"]) == pytest.approx(2 / 3)


def test_pad_anchors(right):
    pads = right.pad_anchors
    assert sorted(a.kind for a in pads) == ["hypothenar", "thenar", "tip", "tip", "tip", "tip", "tip"]
    tips = {a.body for a in pads if a.kind == "tip"}
    assert tips == {f"RightHand{f}" for f in ("Thumb3", "Index4", "Middle4", "Ring4", "Pinky4")}
    for a in pads:
        assert abs(np.linalg.norm(a.normal) - 1) < 1e-9 and abs(np.linalg.norm(a.axis) - 1) < 1e-9
        assert abs(np.dot(a.normal, a.axis)) < 0.35
        assert 0.005 < a.width < 0.03 and 0.005 < a.length < 0.04
        assert a.entity == right.entity_map[a.body]
    palm = [a for a in pads if a.kind != "tip"]
    assert all(a.body == "RightHand" for a in palm)
    # finger pads face palmar (right hand: -z at rest); the thumb pad faces ulnar (+y) at rest
    for a in pads:
        if a.kind == "tip" and "Thumb" not in a.body:
            assert a.normal[2] < -0.9
    thumb = next(a for a in pads if a.body == "RightHandThumb3")
    assert thumb.normal[1] > 0.8


def test_mirror_symmetry(right, left):
    """The same joint angles give mirror-image hands (x -> -x in the native frame)."""
    sims = {S: HandSim([hp], wrist_pos={S: (0, 0, 0)}, gravity=False) for S, hp in (("Right", right), ("Left", left))}
    rng = np.random.default_rng(0)
    for trial in range(5):
        q = {}
        for j in right.joints:
            lo, hi = j["range"]
            q[j["name"][2:]] = rng.uniform(lo, hi)
        pts = {}
        for S, sim in sims.items():
            m, d = sim.model, sim.data
            d.qpos[:] = 0
            d.qpos[3] = 1
            for k, v in q.items():
                d.qpos[sim.qadr[f"{S[0]}_{k}"]] = v
            mujoco.mj_kinematics(m, d)
            pts[S] = np.array([sim.site(f"{S}Hand{f}End") for f in ("Thumb", "Index", "Middle", "Ring", "Pinky")])
        assert np.abs(pts["Left"] - pts["Right"] * [-1, 1, 1]).max() < 1e-9
    # same signs: +flexion moves every fingertip palmward on both sides
    for S, sim in sims.items():
        m, d = sim.model, sim.data
        d.qpos[:] = 0
        d.qpos[3] = 1
        mujoco.mj_kinematics(m, d)
        z0 = sim.site(f"{S}HandIndexEnd")[2]
        d.qpos[sim.qadr[f"{S[0]}_index_mcp_flex"]] = 0.3
        mujoco.mj_kinematics(m, d)
        assert sim.site(f"{S}HandIndexEnd")[2] < z0 - 0.01


def test_colliders_recessed_behind_pads(right):
    """Every pad's footprint has a cavity of the pad's stop + 0.5 mm behind its face (rays into the rigid colliders,
    pads not inserted), so the pads, not the rigid colliders, take the load."""
    sim = HandSim([right], wrist_pos={"Right": (0, 0, 0)}, gravity=False)
    sim.reset_pose({}, relaxed=False)
    m, d = sim.model, sim.data
    rec = right.info["pad_recess"]
    for a in right.pad_anchors:
        b = m.body(a.body).id
        R, o = d.xmat[b].reshape(3, 3), d.xpos[b]
        n = R @ np.array(a.normal)
        ax = R @ np.array(a.axis)
        ax = ax - (ax @ n) * n
        ax /= np.linalg.norm(ax)
        w = np.cross(n, ax)
        c = o + R @ np.array(a.pos)
        need = rec["tip" if a.kind == "tip" else "palm"]["depth"]
        for u in np.linspace(-0.5, 0.5, 7):
            for v in np.linspace(-0.5, 0.5, 5):
                p = c + u * a.length * ax + v * a.width * w + 2e-4 * n
                dist = mujoco.mj_ray(m, d, p, -n, None, 1, -1, np.zeros(1, np.int32))
                assert dist < 0 or dist - 2e-4 >= need - 1e-4, (a.body, a.kind, u, v, dist)


def test_rest_pose_has_no_self_contact(right):
    sim = HandSim([right], wrist_pos={"Right": (0, 0, 0)}, gravity=False)
    sim.reset_pose({}, relaxed=False)
    mujoco.mj_collision(sim.model, sim.data)
    assert sim.data.ncon == 0
    sim.reset_pose({})                                              # the relaxed pose
    mujoco.mj_collision(sim.model, sim.data)
    assert all(c.dist > -0.001 for c in sim.data.contact[:sim.data.ncon])


def test_build_is_cached_and_fast(right):
    t = time.perf_counter()
    build_hand("Right")
    assert time.perf_counter() - t < 1.0
