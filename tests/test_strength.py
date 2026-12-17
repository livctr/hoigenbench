"""Per-subject strength (hoigenbench.sim.strength) and its measurement in sim (hoigenbench.validation.strength):
c000's caps are exactly body.py's / hand.py's constants (its past results reproduce), other profiles scale with age,
sex and body mass, the isometric rig reads the caps x torque-angle factor at the test angles, and the grip
dynamometer squeezes a 48 mm cylinder."""
import numpy as np
import pytest

from hoigenbench.sim import strength as ST
from hoigenbench.sim.body import BODY_JOINTS, load_body
from hoigenbench.sim import smplx_body as S

C000 = {"set": "clinicians", "version": "v2", "id": "c000"}
SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}
smplx_only = pytest.mark.skipif(not S.model_file("neutral").exists(), reason="SMPL-X model files not installed")


def test_c000_is_the_anchor():
    """c000's profile is REFERENCE and every factor is exactly 1.0: its caps are BODY_JOINTS' / STRENGTH's bit for
    bit (compared on the built body: v2 hand, preset v3 limits)."""
    assert ST.profile(C000) == ST.REFERENCE
    assert all(ST.factor(g, ST.profile(C000)) == 1.0 for g in ST.HARBO)
    assert ST.grip_factor(C000) == 1.0 and ST.thumb_factor(C000) == 1.0
    b = load_body(C000, hand="v2", pads="on", limits="v3")
    caps = {a.name: (a.cap_pos, a.cap_neg) for a in b.actuators}
    for st, jds in BODY_JOINTS.items():
        for jd in jds:
            for p in ("R_", "L_") if st not in ("Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head") else ("",):
                name = f"{p}{jd.suffix}" if p else f"{st}_{jd.suffix}"
                if name in caps:
                    assert caps[name] == (jd.cap[0], jd.cap[1]), name
    from hoigenbench.sim.hand import STRENGTH, FINGER_SHARE
    assert caps["R_index_mcp_flex"][0] == STRENGTH["mcp_flex"][0] * FINGER_SHARE["Index"]
    assert caps["R_thumb_cmc_flex"][0] == STRENGTH["thumb_cmc_flex"][0]


def test_profile_scaling_directions():
    """[HAR]'s regressions: younger -> stronger, female -> weaker, taller / heavier -> stronger (each alone, from c000's
    profile; wrist flexion in women has no mass term); both sexes = between men and women; no gain below REF_AGE.
    The grip norm: [MAT]'s age groups (men 30-34: 121.8 lb)."""
    ref = dict(ST.REFERENCE)
    for g in ST.HARBO:
        assert ST.factor(g, {**ref, "age": 40.0}) > 1.0
        assert ST.factor(g, {**ref, "sex": "female"}) < ST.factor(g, {**ref, "sex": None}) < 1.0
        assert ST.factor(g, {**ref, "mass_kg": 80.0}) > 1.0 and ST.factor(g, {**ref, "stature_m": 1.80}) > 1.0
        assert ST.factor(g, {**ref, "age": 25.0}) == ST.factor(g, {**ref, "age": 30.0})
    assert ST.harbo("knee_ext", {**ref, "sex": "male"}) == pytest.approx(
        -107.9 - 1.40 * ref["age"] + 158.0 * ref["stature_m"] + 1.75 * ref["mass_kg"])
    assert ST.grip_norm_n({**ref, "age": 31.0}) == pytest.approx(121.8 * ST.LB_N)
    assert ST.grip_norm_n({**ref, "sex": None, "age": 31.0}) == pytest.approx(0.5 * (121.8 + 78.7) * ST.LB_N)
    assert ST.grip_norm_n(ref) == pytest.approx(89.7 * ST.LB_N)
    # the thumb: [MAT] palmar pinch (men 60-64 21.8 lb; men 30-34 24.7, women 19.3): pinch hardly declines
    assert ST.thumb_factor({**C000, "age": 31.0}) == pytest.approx(24.7 / 21.8)
    assert ST.thumb_factor({**C000, "age": 31.0, "sex": "female"}) == pytest.approx(19.3 / 21.8)


@smplx_only
def test_smplx_neutral_caps_scaled():
    """SMPL-X neutral: both sexes, 30 y, its own mass; caps = c000's x the group factor; gains unchanged."""
    p = ST.profile(SMPLX)
    assert p["sex"] is None and p["age"] == 30.0 and 72 < p["mass_kg"] < 80 and 1.70 < p["stature_m"] < 1.75
    b = load_body(SMPLX, hand="v2", pads="on", limits="v3")
    c = load_body(C000, hand="v2", pads="on", limits="v3")
    cs = {a.name: a for a in c.actuators}
    for a in b.actuators:
        if a.name in ("R_knee_flex", "R_elbow_flex", "Spine1_flex", "R_index_mcp_flex", "R_thumb_cmc_flex"):
            if a.group.endswith("_hand"):
                f = ST.thumb_factor(SMPLX) if "thumb" in a.name else ST.grip_factor(SMPLX)
            else:
                f = ST.factor(ST.group_of({"R_knee_flex": "Shin", "R_elbow_flex": "ForeArm", "Spine1_flex": "Spine1"}[
                    a.name]), p)
            assert a.cap_pos == pytest.approx(cs[a.name].cap_pos * f, rel=1e-12), a.name
            assert a.kp == cs[a.name].kp and a.kv == cs[a.name].kv


def test_isometric_rig_reads_the_caps():
    """The isometric rig on c000: a joint without a torque-angle relation reads its cap (wrist, pronation, shoulder
    rotation) within 1 %, the elbow its cap x the [FL] angle factor at 90 deg; the lock holds the test angle."""
    from hoigenbench.validation import strength as V
    rig = V._rig(C000)
    for joint, end, ang, pose, cap in (("R_wrist_flex", 1, 0.0, {"elbow_flex": 90.0}, 15.0),
                                       ("R_forearm_pron", -1, 0.0, {"elbow_flex": 90.0}, 8.0),
                                       ("R_shoulder_rot", 1, 0.0, {"shoulder_abd": 0.0, "elbow_flex": 90.0}, 35.0)):
        r = V.measure_isometric(rig, joint, end, ang, pose)
        assert abs(r["q_deg"] - ang) < 0.2 and abs(r["actuator_Nm"] - cap) < 0.01 * cap, r
    r = V.measure_isometric(rig, "R_elbow_flex", 1, 90.0, {"shoulder_abd": 0.0})
    want = 42.0 * np.cos(0.52 * np.deg2rad(90.0 - 65.0))
    assert abs(r["q_deg"] - 90.0) < 0.2 and abs(r["actuator_Nm"] - want) < 0.01 * want, r


def _compile(b):
    import mujoco
    return mujoco.MjModel.from_xml_string(
        f'<mujoco><compiler angle="radian" autolimits="true"/><size memory="64M"/><default>{b.default_xml}</default>'
        f'<asset>{b.assets_xml}</asset><worldbody>{b.body_xml}</worldbody><tendon>{b.tendon_xml}</tendon>'
        f'<equality>{b.equality_xml}</equality><contact>{b.contact_xml}</contact><actuator>{b.actuator_xml}'
        f'</actuator><custom>{b.custom_xml}</custom></mujoco>')


def test_v3_hip_flexor_floor_and_v2_unchanged():
    """limits v3 raises the hip flexors' deep-flexion floor to body.V3_ANGLE_FLOOR (0.40); body v2 keeps JDef's 0.30."""
    from hoigenbench.sim.body import V3_ANGLE_FLOOR
    for limits, want in (("v3", V3_ANGLE_FLOOR[("Leg", "hip_flex")][0]), ("stiff", 0.30)):
        b = load_body(C000, hand="v2", pads="on", limits=limits)
        a = {x.name: x for x in b.actuators}
        assert a["R_hip_flex"].angle[2] == want and a["L_hip_flex"].angle[2] == want
        assert a["R_hip_flex"].angle[5] == 0.30 and a["R_knee_flex"].angle[2] == 0.3


def test_v3_gravcomp_follows_stiffness():
    """limits v3: a body's gravity compensation = min(stiffness of its group, 1); body v2: always 1."""
    from hoigenbench.sim.body import STIFFNESS_GROUPS, actuation
    s = np.ones(len(STIFFNESS_GROUPS))
    s[STIFFNESS_GROUPS.index("R_arm")] = 0.2
    s[STIFFNESS_GROUPS.index("R_hand")] = 0.5
    for limits in ("v3", "stiff"):
        m = _compile(load_body(C000, hand="v2", pads="on", limits=limits))
        act = actuation(m)
        act.set_channels(m, stiffness=s)
        gc = {n: m.body_gravcomp[m.body(n).id] for n in ("RightForeArm", "RightHandIndex2", "LeftForeArm", "Chest")}
        if limits == "v3":
            assert gc == {"RightForeArm": 0.2, "RightHandIndex2": 0.5, "LeftForeArm": 1.0, "Chest": 1.0}, gc
            act.set_channels(m)                                  # back to the defaults: full compensation
            assert m.body_gravcomp[m.body("RightForeArm").id] == 1.0
        else:
            assert all(v == 1.0 for v in gc.values()), gc


@smplx_only
def test_smplx_seated_knee_lift():
    """Functional (red-team audit): seated on drink_water's chair (no table), hands lifted off the thighs, the right
    hip driven to 132 deg lifts the knee past 110 deg (a healthy adult: 110-120 deg; body v2's floor stopped at 96)."""
    import copy
    import mujoco
    from hoigenbench.sim.env import physics_step, settle
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    furn = [f for f in copy.deepcopy(task.spec["scene"]["furniture"]) if f.get("type") != "table"]
    sc = build_scene(task, overrides={"scene": {"objects": [], "furniture": furn}, "subject": SMPLX,
                                      "body": {"preset": "v3"}})
    m = sc.model
    q0, v0, c0 = settle(sc, 1.5)
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, c0
    for h in sc.hooks:
        h.bind(m, d)
        h.reset(m, d)
    mujoco.mj_forward(m, d)
    for side in "RL":
        d.ctrl[m.actuator(f"{side}_shoulder_flex").id] += np.radians(45.0)
        d.ctrl[m.actuator(f"{side}_elbow_flex").id] = np.radians(100.0)
    physics_step(m, d, sc.root_dof, sc.hooks, int(1.0 / m.opt.timestep))
    d.ctrl[m.actuator("R_hip_flex").id] = np.radians(132.0)
    physics_step(m, d, sc.root_dof, sc.hooks, int(2.5 / m.opt.timestep))
    assert np.degrees(d.qpos[m.jnt_qposadr[m.joint("R_hip_flex").id]]) > 110.0
