"""Body v2 force channels (CONTRACT.md section 10.5): the stiffness channel (kp * s, kv * sqrt(s) per group), the grip
channel (flexion caps * max(e, 0.05) per finger), dict actions, info/obs keys, the planning copy, cap scaling."""
import importlib.util
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hoigenbench.sim import body as B
from hoigenbench.sim.env import ActionError, Env, physics_step, set_channels
from hoigenbench.sim.objects.base import ObjectParts, register
from hoigenbench.sim.scene import build_scene

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.drink_water_v1 import task_v1  # noqa: E402  (drink_water task version 1: c000, body v2)

D = np.deg2rad
HAND_V2 = importlib.util.find_spec("hoigenbench.sim.hand") is not None
HANDS = ["v1"] + (["v2"] if HAND_V2 else [])
R_CYL, H_CYL = 0.034, 0.17


@register("_test_grip_cylinder")
def _cyl(name, params, ctx):
    """A fixed (mocap) cylinder, and a stiff weld that pins the right hand (palm) where it is: the wrap geometry
    cannot change, so the fingers' squeeze measures their flexion caps."""
    wb = (f'<body name="{name}" mocap="true" pos="0 0 2">'
          f'<geom name="{name}_g" type="cylinder" size="{R_CYL} {H_CYL / 2}" condim="4" '
          f'friction="1.0 0.01 0.001" rgba="0.3 0.5 0.9 1"/></body>')
    eq = f'<weld name="{name}_hand" body1="RightHand" solref="0.004 1" active="false"/>'
    return ObjectParts(name=name, worldbody=wb, equality=eq, entities={name: [name]}, object_frames={name: name})


@pytest.fixture(scope="module")
def env():
    return Env(task_v1(), overrides={"objects": [], "body": {"hand": "v1", "pads": "off"}})   # v1-hand names


def test_info_and_obs_keys(env):
    info = env.info
    sg, gc = info["stiffness_groups"], info["grip_channels"]
    assert sg["names"] == list(B.STIFFNESS_GROUPS) and sg["range"] == [0.2, 1.5] and sg["default"] == 1.0
    assert gc["names"] == list(B.GRIP_CHANNELS) and gc["default"] == 1.0
    members = dict(zip(sg["names"], sg["members"]))
    assert "R_elbow_flex" in members["R_arm"] and "R_wrist_flex" in members["R_arm"]
    assert "R_clav_elev" in members["R_arm"] and "Neck1_rot" in members["trunk"] and "L_knee_flex" in members["legs"]
    assert sum(len(v) for v in sg["members"]) == len(info["actuator_names"])
    chans = dict(zip(gc["names"], gc["actuators"]))
    assert set(chans["R_index"]) == {f"RightHandIndex{k}_flex" for k in (2, 3, 4)}
    assert "RightHandThumb1_abd" not in chans["R_thumb"]
    meta = {a["name"]: a for a in info["actuators"]}
    assert meta["R_elbow_flex"]["kind"] == "joint" and meta["R_elbow_flex"]["group"] == "R_arm"
    assert meta["R_elbow_flex"]["cap_flex"] > meta["R_elbow_flex"]["cap_ext"] > 0
    assert len(info["joint_names"]) == 90
    obs = env.reset()
    assert obs["stiffness"].shape == (6,) and obs["grip"].shape == (10,) and obs["tendon_length"].shape == (0,)
    assert np.all(obs["stiffness"] == 1) and np.all(obs["grip"] == 1)


def test_dict_actions(env):
    obs = env.reset()
    q = env.info["init_targets"]
    s = np.full(6, 0.5)
    g = np.linspace(0, 1, 10)
    obs = env.step({"targets": q, "stiffness": s, "grip": g})
    assert np.allclose(obs["stiffness"], s) and np.allclose(obs["grip"], g)
    m = env.model
    i = env.info["actuator_names"].index("R_elbow_flex")
    assert m.actuator_gainprm[i, 0] == pytest.approx(0.5 * env.scene.kp[i])
    assert -m.actuator_biasprm[i, 2] == pytest.approx(np.sqrt(0.5) * env.scene.kv[i])
    obs = env.step({"targets": q, "stiffness": np.full(6, 9.0), "grip": -np.ones(10)})   # clipped
    assert np.allclose(obs["stiffness"], 1.5) and np.allclose(obs["grip"], 0.0)
    j = env.info["actuator_names"].index("RightHandIndex2_flex")
    hi0 = env.scene.forcerange[j, 1]
    assert 0 < m.actuator_forcerange[j, 1] <= B.GRIP_MIN * hi0 * 1.11            # max(e, 0.05) x cap (x angle/vel)
    obs = env.step(q)                                                             # ndarray: channels back to defaults
    assert np.all(obs["stiffness"] == 1) and np.all(obs["grip"] == 1)
    assert m.actuator_gainprm[i, 0] == pytest.approx(env.scene.kp[i])
    for bad in ({"targets": q, "stiffness": np.ones(5)}, {"stiffness": np.ones(6)}, {"targets": q, "foo": 1},
                {"targets": q, "grip": np.full(10, np.nan)}):
        with pytest.raises(ActionError):
            env.step(bad)


def test_caps_scale_with_angle_and_speed(env):
    """Torque-angle (cos law, floor) and torque-velocity (concentric drop, eccentric plateau) multipliers."""
    act = env.act
    i = env.info["actuator_names"].index("R_knee_flex")
    L = np.zeros(env.model.nu)
    V = np.zeros(env.model.nu)
    flo, fhi = act.factors(L, V)
    assert flo[i] == pytest.approx(0.3)                         # knee extension at full extension: the floor [AND]
    L[i] = D(67)
    flo, fhi = act.factors(L, V)
    assert flo[i] == pytest.approx(1.0)                         # extension peaks at 67 deg of flexion
    fhi0 = fhi[i]
    V[i] = -3.0                                                  # extending fast: concentric for the extensors
    flo, fhi = act.factors(L, V)
    assert flo[i] == pytest.approx(0.58, abs=1e-6)              # [AND] knee extension: 0.58 of isometric at 3 rad/s
    assert fhi[i] / fhi0 == pytest.approx(1 + B.ECC_GAIN * 3 / (3 + B.ECC_HALF))   # the flexors work eccentrically
    V[i] = -1.0
    assert act.factors(L, V)[0][i] == pytest.approx(0.82, abs=1e-6)
    g = env.info["actuator_names"].index("RightHandIndex2_flex")
    V[:] = 5.0
    L[:] = 0.0
    assert act.factors(L, V)[1][g] == pytest.approx(1.0)       # fingers: no angle/speed scaling


def _push_deflection(s: float, env: Env) -> dict:
    ai = {n: i for i, n in enumerate(env.info["actuator_names"])}
    A = {"R_shoulder_flex": 0.0, "R_shoulder_abd": D(20), "R_elbow_flex": D(130), "R_shoulder_rot": 0.0,
         "R_forearm_pron": 0.0, "R_wrist_flex": 0.0, "R_wrist_dev": 0.0}
    Bp = {**A, "R_shoulder_flex": D(45), "R_shoulder_abd": D(15), "R_elbow_flex": D(100)}
    m, d = env.model, env.data
    hb, cb = m.body("RightHand").id, m.body("Chest").id
    rel = lambda: d.xmat[cb].reshape(3, 3).T @ (d.xpos[hb] - d.xpos[cb])
    env.reset()
    q0 = env.info["init_targets"].copy()
    tA, tB = q0.copy(), q0.copy()
    for n in A:
        tA[ai[n]], tB[ai[n]] = A[n], Bp[n]
    stiff = np.ones(6)
    stiff[B.STIFFNESS_GROUPS.index("R_arm")] = s
    for k in range(60):               # up in front of the table edge, then forward above the table
        env.step({"targets": q0 + (tA - q0) * (k + 1) / 60, "stiffness": stiff})
    for k in range(60):
        env.step({"targets": tA + (tB - tA) * (k + 1) / 60, "stiffness": stiff})
    a = {"targets": tB, "stiffness": stiff}
    for _ in range(90):
        env.step(a)
    p0 = rel()
    out = {}
    for f in ((10.0, 0, 0), (0, 0, -10.0)):
        d.xfrc_applied[hb, :3] = f
        for _ in range(120):
            env.step(a)
        out[f] = float(np.linalg.norm(rel() - p0))
        d.xfrc_applied[hb, :3] = 0
        for _ in range(90):
            env.step(a)
    assert d.xpos[hb][2] > 0.9                                   # in free space above the table
    return out


def test_stiffness_channel_scales_deflection(env):
    """A 10 N push on the wrist (arm in free space): the deflection (in the chest frame) scales with 1/s, so
    s = 0.3 vs 1.5 on R_arm deflects ~5x more."""
    lo, hi = _push_deflection(0.3, env), _push_deflection(1.5, env)
    for f in lo:
        r = lo[f] / hi[f]
        assert 4.0 < r < 6.0, (f, lo[f], hi[f], r)
        assert hi[f] > 0.002


CLOSE = {   # right-hand wrap targets (rad) around the r = 34 mm cylinder
    "v1": {**{f"RightHand{f}{k}_flex": D(a) for f in ("Index", "Middle", "Ring", "Pinky")
              for k, a in ((2, 55), (3, 60), (4, 50))},
           "RightHandThumb1_abd": D(-25), "RightHandThumb1_flex": D(15), "RightHandThumb2_flex": D(25),
           "RightHandThumb3_flex": D(40)},
    "v2": {**{f"R_{f}_mcp_flex": D(55) for f in ("index", "middle", "ring", "little")},
           **{f"R_{f}_curl": D(60) * (1 + 2 / 3 * 2 / 3) for f in ("index", "middle", "ring", "little")},
           "R_thumb_cmc_abd": D(30), "R_thumb_cmc_opp": D(40), "R_thumb_cmc_flex": D(15), "R_thumb_mcp_flex": D(20),
           "R_thumb_ip_flex": D(30)},
}


def _grip_squeeze(hand: str, efforts: list[float]) -> dict:
    """Squeeze on a fixed r = 34 mm cylinder held in the pinned palm: (summed normal force of the four fingers, summed
    force of the right hand's grip-channel actuators) per effort. The hand wraps at full effort, every flexion target
    is then set past closure (saturating), and on that same wrap the five right-hand channels are set to each e."""
    task = task_v1()
    chair = [f for f in task.spec["scene"]["furniture"] if f["type"] == "chair"]
    sc = build_scene(task, overrides={"body": {"hand": hand, "pads": "off"}, "scene": {"furniture": chair, "objects": [
        {"name": "cyl", "type": "_test_grip_cylinder", "pos": [0, 0, 1]}]}})
    m = sc.model
    d = mujoco.MjData(m)
    q0, _, c0 = sc.initial_state()
    ji = {n: sc.joint_qadr[i] for i, n in enumerate(sc.joint_names)}
    ai = {n: i for i, n in enumerate(sc.actuator_names)}
    arm = {"R_shoulder_flex": D(10), "R_shoulder_abd": D(10), "R_shoulder_rot": 0.0, "R_elbow_flex": D(90),
           "R_forearm_pron": 0.0, "R_wrist_flex": 0.0, "R_wrist_dev": 0.0}
    hand_act = [a for a in sc.actuator_meta if a["group"] == "R_hand"]
    d.qpos[:] = q0
    for n, v in arm.items():
        d.qpos[ji[n]] = v
    open_thumb = {"RightHandThumb1_abd": D(25), "RightHandThumb1_flex": D(-19)} if hand == "v1" else \
        {"R_thumb_cmc_abd": D(35)}
    for j in sc.body.joints:                                     # open hand: fingers straight, thumb abducted
        if j.link.startswith("RightHand") and j.link != "RightHand":
            d.qpos[ji[j.name]] = np.clip(open_thumb.get(j.name, 0.0), *j.range)
    mujoco.mj_forward(m, d)
    hb, mb, cb = m.body("RightHand").id, m.body("RightHandMiddle2").id, m.body("cyl").id
    n_palm = d.xmat[hb].reshape(3, 3) @ np.array([0, 0, -1.0])
    palm = d.xpos[hb] + 0.7 * (d.xpos[mb] - d.xpos[hb])         # power grasp: the axis near the knuckles
    top = -np.inf
    for g in range(m.body_geomadr[hb], m.body_geomadr[hb] + m.body_geomnum[hb]):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            top = max(top, float(((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - palm) @ n_palm).max()))
    mc = m.body_mocapid[cb]
    d.mocap_pos[mc] = palm + n_palm * (top + R_CYL + 0.001)
    d.mocap_quat[mc] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    cg = m.geom("cyl_g").id
    hand_geoms = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("RightHand")]
    pen = min(mujoco.mj_geomDistance(m, d, cg, g, 0.05, None) for g in hand_geoms)
    if pen < 0.001:                                              # nothing of the open hand inside the cylinder
        d.mocap_pos[mc] += n_palm * (0.001 - pen)
    eq = m.equality("cyl_hand").id                               # pin the palm: world pose in the hand frame
    Rh = d.xmat[hb].reshape(3, 3)
    m.eq_data[eq, :] = 0
    m.eq_data[eq, 3:6] = -Rh.T @ d.xpos[hb]
    m.eq_data[eq, 6:10] = d.xquat[hb] * np.array([1, -1, -1, -1])
    m.eq_data[eq, 10] = 1.0
    d.eq_active[eq] = 1
    ctrl = c0.copy()
    for n, v in arm.items():
        ctrl[ai[n]] = v
    for a_ in hand_act:                                          # a moderate wrap (cf. tests/test_sim_grasp.py)
        ctrl[ai[a_["name"]]] = np.clip(CLOSE[hand].get(a_["name"], 0.0), *a_["range"])
    d.ctrl[:] = ctrl
    # the four fingers (the thumb, opposing them on a fixed cylinder, slides when the effort changes)
    fingers = np.array([e >= 0 and sc.entities[e].startswith(tuple(f"RightHand{f}" for f in ("Index", "Middle", "Ring",
                                                                                            "Pinky")))
                        for e in sc.geom_entity])
    gi = np.array([ai[a_["name"]] for a_ in hand_act if a_["grip_channel"]])
    f6 = np.zeros(6)

    def run(seconds, measure=0.0):
        steps = int(round(seconds / m.opt.timestep))
        acc, n_acc = 0.0, 0
        act_acc = np.zeros(len(gi))
        for k in range(steps):
            physics_step(m, d, sc.root_dof, (), 1)
            if k >= steps - int(round(measure / m.opt.timestep)):
                for i in range(d.ncon):
                    con = d.contact[i]
                    g1, g2 = con.geom1, con.geom2
                    if con.efc_address >= 0 and cb in (m.geom_bodyid[g1], m.geom_bodyid[g2]) and \
                            (fingers[g1] or fingers[g2]):
                        mujoco.mj_contactForce(m, d, i, f6)
                        acc += f6[0]
                act_acc += d.actuator_force[gi] / sc.forcerange[gi, 1]       # fraction of the full cap
                n_acc += 1
        return acc / max(n_acc, 1), act_acc / max(n_acc, 1)

    set_channels(m)
    mujoco.mj_forward(m, d)
    p0 = d.xpos[hb].copy()
    run(0.8)                                                      # wrap at full effort
    for a_ in hand_act:                                           # then squeeze: every flexion target past closure
        if a_["grip_channel"]:
            i = ai[a_["name"]]
            d.ctrl[i] = min(d.actuator_length[i] + a_["cap_flex"] / a_["kp"] + 0.3, a_["range"][1])
    run(0.5)
    out = {}
    for e in efforts:
        grip = np.ones(10)
        grip[:5] = e
        set_channels(m, None, grip)
        out[e] = run(0.6, measure=0.2)
    out["moved_m"] = float(np.linalg.norm(d.xpos[hb] - p0))
    set_channels(m)
    return out


def test_grip_channel_scales_squeeze():
    """v1 hand curled on the cylinder: the four fingers' squeeze is ~ proportional to the grip effort."""
    f = _grip_squeeze("v1", [1.0, 0.3, 0.6])
    assert f[1.0][0] > 50.0 and f["moved_m"] < 0.03, f
    sat = f[1.0][1] > 0.95
    assert np.allclose(f[0.3][1][sat], 0.3, atol=0.04)
    assert 0.24 < f[0.3][0] / f[1.0][0] < 0.40, f
    assert 0.50 < f[0.6][0] / f[1.0][0] < 0.70, f


@pytest.mark.skipif(not HAND_V2, reason="hoigenbench.sim.hand not available")
def test_grip_channel_v2_actuators():
    """v2 hand: the saturated flexion actuators (joints and curl tendons) deliver ~ e x their caps."""
    f = _grip_squeeze("v2", [1.0, 0.3])
    sat = f[1.0][1] > 0.95                                     # actuators squeezing at their cap at e = 1
    assert sat.sum() >= 3, f                                  # (this wrap is v1-shaped: few v2 fingers touch)
    assert np.allclose(f[0.3][1][sat], 0.3, atol=0.04), f[0.3][1][sat]


def test_planning_copy_matches(env, tmp_path):
    """A planning copy loaded from scene.xml, stepped with physics_step after set_channels, reproduces the env."""
    env.reset()
    q = env.info["init_targets"].copy()
    q[env.info["actuator_names"].index("R_elbow_flex")] += 0.4
    s = np.ones(6)
    s[1] = 0.4
    m2 = mujoco.MjModel.from_xml_path(env.scene_xml_path)
    d2 = mujoco.MjData(m2)
    mujoco.mj_resetDataKeyframe(m2, d2, 0)
    assert np.abs(d2.qpos - env.data.qpos).max() < 1e-7          # the keyframe is the initial state
    d2.qpos[:], d2.qvel[:] = env.data.qpos, env.data.qvel       # full precision and warm start, for an exact replay
    d2.qacc_warmstart[:] = env.data.qacc_warmstart
    set_channels(m2, s, None)
    for _ in range(30):
        env.step({"targets": q, "stiffness": s})
        d2.ctrl[:] = q
        physics_step(m2, d2, n=env._steps_for_tick(env.frame - 1))
    assert np.abs(d2.qpos - env.data.qpos).max() < 1e-6
