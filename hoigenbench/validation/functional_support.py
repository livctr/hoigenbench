"""Functional realism, group 2: limbs resting on supports, impacts, a fingertip tap (hoigenbench.validation.functional).

Every protocol runs through env.step's command shaping (validation.dynamics.shaped_functional_rig: targets turned into
the actuator command once per 60 Hz tick by servo.FeedForward, with the relaxed setpoint below s = 1), as a policy
gets it. Rest at ctrl = q ("hold what you have", the policy's relaxed default): the limb is brought onto the support,
then every
arm target is set to the current joint angle and the body runs 1.5 s at stiffness 1.0 and 1.5 s at 0.2. A human
resting a relaxed forearm on a table lets part of the limb's weight onto it; with gravity compensation routed through the
servos the sim carries none unless the policy commands penetration.
* forearm on the table: over the table by an overhead path (shoulder flexion 165, elbow 130), then lowered with the
  forearm about 5 deg below horizontal (elbow = 95 - shoulder flexion), palm down, until 2 N of forearm / hand contact;
* palm on the table: the straight arm lowered from overhead until the hand touches;
* hands on the thighs: the start pose (the pose solver puts the palms 8 mm into the thighs), then ctrl = q.

Impacts: drink_water's 0.2 kg cup (its builder, no water), upright, its base 10 cm above the target surface (ray cast
at the drop point), released at rest: peak contact force, deepest raw penetration, resting raw depth after 1.5 s,
separations after the first touch (bounces), rebound height, settle time (force within 10 % of its final value).
Targets: the table top, the crown of the exposed right thigh (right arm lifted; the highest thigh surface across its
45 % point), the back of the right hand resting on the thigh, the palm of a supinated right hand held in front of the
body. Tipping (the cup's tilt) is reported apart from the vertical restitution of its centre of mass (measured while
the cup is within 10 deg of upright), so a cup rolling over its rim is not a bounce.

Fingertip tap: the hand palm-down over the table, pointing (middle / ring / little curled, thumb tucked), the index
tip lowered to <= 25 mm above the table (the curled knuckles may rest on it), then the index MCP target stepped +40
deg: the tip's speed at contact, peak tip force, the pad's compression and whether it reaches its stop (bottoms
out).
"""
from __future__ import annotations


import math

import mujoco
import numpy as np

from hoigenbench.validation.functional import ARM, HAND, TRUNK, Rig, check

G = "Support and impact"
RARM = ["RightShoulder", "RightArm", "RightForeArm", "RightHand"]
RHAND = HAND["Right"]
OVERHEAD = {"R_shoulder_flex": 165.0, "R_shoulder_abd": 10.0, "R_shoulder_rot": 0.0, "R_elbow_flex": 130.0,
            "R_forearm_pron": 70.0, "R_wrist_flex": 0.0, "R_wrist_dev": 0.0}


# ---- rest on supports --------------------------------------------------------------------------------------------------
def _rest(rig: Rig, ents_limb, support, prefix=("R_",)) -> dict:
    """ctrl = q on the arm(s), then 1.5 s at stiffness 1.0 and 1.5 s at s_min (arm / hand groups; trunk and legs at
    1.0): support force, depth, joint sag."""
    from hoigenbench.sim.body import STIFFNESS_RANGE
    rig.hold_here(prefix)
    out = {}
    for s in (1.0, float(STIFFNESS_RANGE[0])):
        rig.stiffness_groups({"R_arm": s, "L_arm": s, "R_hand": s, "L_hand": s})
        q0 = {j: rig.q(j) for j in ("R_shoulder_flex", "R_elbow_flex")}
        rig.run(1.5)
        c = rig.contacts(ents_limb, support)
        out.setdefault("contact_z", {})[f"s{s:g}"] = None if c["z"] is None else round(c["z"], 4)
        by = {e: round(rig.contacts([e], support)["F"], 2) for e in ("RightArm", "RightForeArm", "RightHand")}
        out[f"stiffness_{s}"] = {"F_N": round(c["F"], 2), "raw_mm": round(c["raw_mm"], 2), "n": c["n"], "by_link_N": by,
                                 "arm_on_trunk_N": round(rig.contacts(RARM, TRUNK)["F"], 2),
                                 "sag_deg": {j: round(q0[j] - rig.q(j), 2) for j in q0}}
    rig.stiffness(None)
    return out


ABDUCTIONS = (40.0, 55.0, 25.0)       # approach abductions tried in turn; a landing counts only with the upper arm off
                                      # the trunk (2026-11-13: the SMPL-X chest colliders stop a forward-lowered arm at
                                      # abd 10-25 and prop its weight; see functional_selfpen.arm_lowering)
TRUNK_FREE_N = 2.0


LEAN = {"R_hip_flex": 15.0, "L_hip_flex": 15.0}     # added to the start's: a lean from the hips


def park_cup(rig: Rig) -> None:
    """Move the cup (if any) onto the floor out of reach: the rest tests must not land on it."""
    m, d = rig.m, rig.d
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cup")
    if b < 0:
        return
    jq, jv = m.jnt_qposadr[m.body_jntadr[b]], m.jnt_dofadr[m.body_jntadr[b]]
    d.qpos[jq:jq + 7] = [1.2, -0.6, 0.0005, 1.0, 0.0, 0.0, 0.0]
    d.qvel[jv:jv + 6] = 0.0
    mujoco.mj_forward(m, d)


FOREARM_JOINTS = ["Spine1_flex", "Spine2_flex", "Chest_flex", "R_clav_prot", "R_shoulder_flex", "R_shoulder_abd",
                  "R_shoulder_rot", "R_elbow_flex"]


def forearm_on_table(rig: Rig) -> dict:
    """The forearm laid on the table top, palm down: the arm brought over the table by an overhead path (abduction
    40), the trunk leant from the hips (+15 deg: drink_water's chair puts the shoulder 38 cm behind the table edge,
    more than the upper arm's length), then IK (spine flexion, clavicle, shoulder, elbow) puts the elbow 3 cm in from
    the table edge (elbow 7 cm in from the edge, wrist 24 cm further and 2.5 cm lower: the forearm is thicker at the
    elbow), 6 cm over the top; then lowered in 2 mm IK steps until 2 N of arm contact (on SMPL-X v3 the distal upper
    arm / elbow lands first and the forearm stays just clear: an elbow rest; the
    targets go below the top: the spine servos trail their targets by ~4 deg under the leaning trunk).
    Rest: ctrl = q on every joint."""
    from hoigenbench.validation.functional import ik
    ents = ["RightArm", "RightForeArm"] + RHAND
    rig.reset()
    park_cup(rig)
    rig.move({**OVERHEAD, "R_shoulder_abd": 40.0}, 1.5, hold=0.3)
    rig.move({"R_shoulder_flex": 110.0, "R_elbow_flex": 30.0, "R_forearm_pron": 80.0, "R_wrist_flex": -15.0}, 1.0,
             hold=0.2)
    rig.move({k: rig.target(k) + v for k, v in LEAN.items()}, 1.0, hold=0.3)
    x = float(rig.body_pos("RightArm")[0]) + 0.05
    top = float(rig.sc.constants["table"]["z_top"])
    landed, res = None, None
    for k in range(0, 90):              # down to 12 cm below the table: the spine servos lag their IK targets by ~4 deg
        h = 0.06 - 0.002 * k
        tg = {"RightForeArm": (x + 0.02, 0.07, top + h), "RightHand": (x - 0.02, 0.31, top + h - 0.025)}
        sol, res = ik(rig, tg, FOREARM_JOINTS)
        rig.move(sol, 1.5 if k == 0 else 0.08, hold=0.5 if k == 0 else 0.0)
        c = rig.contacts(ents, ["table"])
        if c["F"] > 2.0:
            landed = {"step": k, "hover_m": round(h, 3), "ik_residual_mm": round(res * 1e3, 1), "F_N": round(c["F"], 2),
                      "contact_z": None if c["z"] is None else round(c["z"], 4),
                      "by_link_N": {e: round(rig.contacts([e], ["table"])["F"], 2)
                                    for e in ("RightArm", "RightForeArm", "RightHand")},
                      "joints": {j: round(rig.q(j), 1) for j in FOREARM_JOINTS},
                      "arm_on_trunk_N": round(rig.contacts(RARM, TRUNK)["F"], 2)}
            break
    out = {"landed": landed, "ik_residual_mm": None if res is None else round(res * 1e3, 1)}
    if landed:
        rig.run(0.2)
        out.update(_rest(rig, ents, ["table"], prefix=None))
    else:
        out["stalled"] = {"elbow_pos": rig.body_pos("RightForeArm").round(3).tolist(),
                          "arm_on_trunk_N": round(rig.contacts(RARM, TRUNK)["F"], 2),
                          "joints": {j: round(rig.q(j), 1) for j in FOREARM_JOINTS}}
    out["arm_subtree_mass_kg"] = round(float(rig.m.body_subtreemass[rig.m.body("RightArm").id]), 3)
    out["forearm_hand_mass_kg"] = round(float(rig.m.body_subtreemass[rig.m.body("RightForeArm").id]), 3)
    return out


def palm_on_table(rig: Rig) -> dict:
    tries = []
    landed = None
    for abd in ABDUCTIONS:
        rig.reset()
        park_cup(rig)
        rig.move({**OVERHEAD, "R_shoulder_abd": abd}, 1.5, hold=0.3)
        rig.move({"R_elbow_flex": 0.0}, 1.0, hold=0.3)
        for flex in np.arange(160.0, 40.0, -2.0):
            rig.move({"R_shoulder_flex": float(flex)}, 0.1)
            c = rig.contacts(RHAND, ["table"])
            if c["F"] > 2.0 and rig.contacts(RARM, TRUNK)["F"] < TRUNK_FREE_N:
                landed = {"abd": abd, "flex_target": float(flex), "flex": round(rig.q("R_shoulder_flex"), 1),
                          "F_N": round(c["F"], 2)}
                break
        if landed:
            break
        tries.append({"abd": abd, "stalled_flex": round(rig.q("R_shoulder_flex"), 1),
                      "arm_trunk_N": round(rig.contacts(RARM, ["Chest", "Spine2", "Spine1", "Hips"])["F"], 1),
                      "hand_z": round(float(rig.body_pos("RightHand")[2]), 3)})
    out = {"landed": landed, "failed_approaches": tries}
    if landed:
        rig.run(0.3)
        out.update(_rest(rig, ["RightForeArm"] + RHAND, ["table"], prefix=None))
    return out


def hands_on_thighs(rig: Rig) -> dict:
    rig.reset()
    thighs = ["RightLeg", "LeftLeg"]
    start = {s: round(rig.contacts(HAND[s], thighs)["F"], 2) for s in ("Right", "Left")}
    from hoigenbench.sim.body import STIFFNESS_RANGE
    rest = {}
    rig.hold_here(("R_", "L_"))
    for s in (1.0, float(STIFFNESS_RANGE[0])):
        rig.stiffness_groups({"R_arm": s, "L_arm": s, "R_hand": s, "L_hand": s})
        rig.run(1.5)
        rest[f"stiffness_{s}"] = {side: round(rig.contacts(HAND[side] + [f"{side}ForeArm"], thighs)["F"], 2)
                                  for side in ("Right", "Left")}
    rig.stiffness(None)
    return {"start_N": start, "ctrl_eq_q": rest}


# ---- drops ---------------------------------------------------------------------------------------------------------------
def _surface(rig: Rig, xy, exclude_body: int) -> tuple[float, str]:
    """z of the first surface below (x, y) (ray from 2 m), and its entity."""
    m, d = rig.m, rig.d
    gid = np.array([-1], np.int32)
    pnt = np.array([xy[0], xy[1], 2.0])
    dist = mujoco.mj_ray(m, d, pnt, np.array([0.0, 0.0, -1.0]), None, 1, exclude_body, gid)
    if dist < 0:
        return float("nan"), ""
    e = rig.sc.geom_entity[gid[0]]
    return 2.0 - dist, (rig.sc.entities[e] if e >= 0 else m.body(m.geom_bodyid[gid[0]]).name)


def palm_normal(rig: Rig) -> np.ndarray:
    """World direction out of the right palm: the thenar pad's slide axis (local z of the pad body)."""
    m = rig.m
    for n in ("RightHand_pad_thenar", "RightHand_pad_hypothenar"):
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        if b >= 0:
            return rig.d.xmat[b].reshape(3, 3)[:, 2].copy()
    return np.array([np.nan] * 3)


def palm_centre(rig: Rig) -> np.ndarray:
    """Midpoint of the wrist (RightHand origin) and the middle-finger MCP (RightHandMiddle2 origin)."""
    return 0.5 * (rig.body_pos("RightHand") + rig.body_pos("RightHandMiddle2"))


def palm_up_pose(rig: Rig) -> dict | None:
    """A supinated right hand in front of the body (palm normal within ~50 deg of up: forearm supination runs out at
    -88 deg and leaves the palm facing ~30 deg medially; in front of the table edge, touching nothing)."""
    tried = []
    for flex, abd, rot, elb in ((0, 40, 10, 75), (0, 45, 0, 70), (-10, 45, 10, 80), (0, 50, 20, 65), (10, 45, 10, 70)):
        rig.reset()
        rig.move({"R_shoulder_flex": flex, "R_shoulder_abd": abd, "R_shoulder_rot": rot, "R_elbow_flex": elb,
                  "R_forearm_pron": -85.0, "R_wrist_flex": 0.0, "R_wrist_dev": 0.0}, 1.0, hold=0.8)
        n = palm_normal(rig)
        p = palm_centre(rig)
        ext = rig.external_force(RARM + RHAND)
        z, ent = _surface(rig, p[:2], -1)
        tried.append({"pose": [flex, abd, rot, elb], "n_z": round(float(n[2]), 3), "external_N": round(ext, 2),
                      "ray": ent})
        if n[2] > 0.65 and ext < 1.0 and ent in RHAND:
            return {"pose": [flex, abd, rot, elb], "palm_normal": n.round(3).tolist(), "palm_pos": p.round(3).tolist(),
                    "tried": tried}
    return {"error": "no palm-up pose found", "tried": tried}


def thigh_crown(rig: Rig, frac: float = 0.45) -> np.ndarray:
    """xy of the right thigh's crown at `frac` of hip -> knee: the highest RightLeg surface point on a line across the
    thigh (ray casts every 4 mm over +-5 cm, perpendicular to the thigh in the horizontal plane)."""
    hip, knee = rig.body_pos("RightLeg"), rig.body_pos("RightShin")
    c = hip + frac * (knee - hip)
    ax = (knee - hip)[:2]
    ax = ax / max(np.linalg.norm(ax), 1e-9)
    perp = np.array([-ax[1], ax[0]])
    best, bxy = -np.inf, c[:2]
    for o in np.arange(-0.05, 0.0501, 0.004):
        xy = c[:2] + o * perp
        z, ent = _surface(rig, xy, -1)
        if ent == "RightLeg" and z > best:
            best, bxy = z, xy
    return bxy


def drop(rig: Rig, where: str, T: float = 1.5) -> dict:
    """The cup dropped 10 cm (base to surface) onto `where`: table | thigh | hand_back | palm."""
    m, d = rig.m, rig.d
    rig.reset()
    info = {}
    if where == "thigh":
        from hoigenbench.validation.functional_motion import FREE_ARM
        rig.move(FREE_ARM, 1.0, hold=0.8)
        xy = thigh_crown(rig)
        target = ["RightLeg"]
    elif where == "hand_back":
        xy = palm_centre(rig)[:2]
        target = RHAND
        info["palm_normal"] = palm_normal(rig).round(3).tolist()
    elif where == "palm":
        pose = palm_up_pose(rig)
        info.update(pose)
        if "error" in pose:
            return info
        xy = np.array(pose["palm_pos"][:2])
        target = RHAND
    else:
        xy = np.array([0.30, 0.30])
        target = ["table"]
    cup = m.body("cup").id
    jq = m.jnt_qposadr[m.body_jntadr[cup]]
    jv = m.jnt_dofadr[m.body_jntadr[cup]]
    # park the cup far away while ray casting, then place it
    d.qpos[jq:jq + 3] = [2.0, 2.0, 1.0]
    mujoco.mj_forward(m, d)
    z, ent = _surface(rig, xy, cup)
    info.update({"drop_xy": np.round(xy, 4).tolist(), "surface_z": round(z, 4), "surface_entity": ent})
    if ent not in target:
        info["error"] = f"the ray under the drop point hits {ent}, not {target}"
        return info
    rig.hold_here()
    d.qpos[jq:jq + 3] = [xy[0], xy[1], z + 0.10]
    d.qpos[jq + 3:jq + 7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[jv:jv + 6] = 0.0
    mujoco.mj_forward(m, d)
    n = int(T / rig.dt)
    t = np.arange(1, n + 1) * rig.dt
    F, raw, zc, Fo = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    zcom, vz, tilt = np.zeros(n), np.zeros(n), np.zeros(n)
    others = [e for e in rig.sc.entities if e not in target and e != "cup"]
    vel = np.zeros(6)
    for i in range(n):
        rig.step(1)
        c = rig.contacts(["cup"], target)
        F[i], raw[i], zc[i] = c["F"], c["raw_mm"], d.xpos[cup][2]
        Fo[i] = rig.contacts(["cup"], others)["F"]
        zcom[i] = d.xipos[cup][2]
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, cup, vel, 0)
        vz[i] = vel[5]
        tilt[i] = np.degrees(np.arccos(np.clip(d.xmat[cup].reshape(3, 3)[2, 2], -1.0, 1.0)))
    touch = np.nonzero(F > 0)[0]
    if len(touch) == 0:
        info["error"] = "the cup never touched the target"
        return info
    i0 = touch[0]
    on = (F[i0:] + Fo[i0:]) > 0                     # a separation: the cup touches nothing at all for >= 3 steps
    free = ~on
    runs, k = 0, 0
    for f in free:
        k = k + 1 if f else 0
        runs += int(k == 3)
    sep = runs
    # vertical restitution of the centre of mass while the cup is still near upright (tilt < 10 deg): tipping over the
    # rim lifts the base's centre and must not count as a bounce
    v_in = float(-vz[max(0, i0 - 1)])
    w = slice(i0, min(n, i0 + int(0.3 / rig.dt)))
    upright = tilt[w] < 10.0
    v_up = float(max(0.0, vz[w][upright].max())) if upright.any() else 0.0
    zw = zcom[w][upright] if upright.any() else zcom[w]
    jmin = int(np.argmin(zw))
    bounce_mm = float((zw[jmin:].max() - zw[jmin]) * 1e3) if len(zw) else 0.0
    Ff = F[-1]
    ok = np.abs(F[i0:] - Ff) < 0.1 * max(Ff, 0.2)
    ts = None
    for k in range(len(ok)):
        if ok[k:].all():
            ts = float(t[i0 + k] - t[i0])
            break
    info.update({"weight_N": round(0.2 * 9.81, 3), "peak_force_N": round(float(F.max()), 2),
                 "max_raw_depth_mm": round(float(raw.max()), 2), "rest_raw_depth_mm": round(float(raw[-1]), 2),
                 "rest_force_N": round(float(Ff), 2), "rest_other_contacts_N": round(float(Fo[-1]), 2),
                 "separations_after_touch": sep, "impact_speed_m_s": round(v_in, 3),
                 "restitution": round(v_up / v_in, 3) if v_in > 1e-3 else None,
                 "vertical_bounce_mm": round(bounce_mm, 2), "rebound_mm": round(bounce_mm, 2),
                 "max_tilt_deg": round(float(tilt[i0:].max()), 1), "final_tilt_deg": round(float(tilt[-1]), 1),
                 "tipped": bool(tilt[i0:].max() > 30.0), "settle_s": ts,
                 "still_on_target": bool(F[-1] > 0.2), "cup_final_z": round(float(zc[-1]), 4)})
    return info


POINTING = {f"R_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", 80.0), ("curl", 150.0))}
POINTING.update({"R_thumb_cmc_flex": 60.0, "R_thumb_mcp_flex": 40.0, "R_thumb_ip_flex": 40.0})


def tap_lever(rig: Rig) -> float:
    """MCP joint (RightHandIndex2 origin) to the index tip pad's centre (m), at the current pose."""
    import mujoco as _mj
    b = _mj.mj_name2id(rig.m, _mj.mjtObj.mjOBJ_BODY, "RightHandIndex4_pad")
    tip = rig.body_pos("RightHandIndex4_pad") if b >= 0 else rig.body_pos("RightHandIndex4")
    return float(np.linalg.norm(tip - rig.body_pos("RightHandIndex2")))


def tap_ref(lever: float):
    """Kwon 2022's index tapping (rms MCP angular velocity 463-544 deg/s) as a tip speed at contact with this lever:
    from the rms tip speed (463 deg/s x lever) to a sinusoidal tapping cycle's peak (sqrt 2 x 544 deg/s x lever), the
    speed a tap reaches at contact. (~0.6-0.8 m/s is the rms tip speed for a ~75-85 mm lever.)"""
    from hoigenbench.validation.functional import REFS, Ref
    lo = math.radians(463.0) * lever
    hi = math.sqrt(2.0) * math.radians(544.0) * lever
    r = REFS["tap_speed_m_s"]
    return Ref(round(lo, 3), round(hi, 3), "m/s", f"index tapping 463-544 deg/s rms at the MCP; with this model's "
               f"{lever * 1e3:.0f} mm MCP-to-tip lever: rms {lo:.2f} m/s to peak {hi:.2f} m/s", r.source, r.verified,
               warn=(round(0.67 * lo, 3), round(1.33 * hi, 3)))


# ---- fingertip tap -------------------------------------------------------------------------------------------------------
def contact_angle(rig: Rig, tipg, tableg, a_lo: float, a_hi: float) -> float | None:
    """The index MCP angle (deg) at which the tip reaches the table, other joints frozen (kinematics only; bisection
    on the tip-table distance)."""
    m = rig.m
    d = mujoco.MjData(m)
    d.qpos[:] = rig.d.qpos
    qa = rig.sc.joint_qadr[rig.jidx["R_index_mcp_flex"]]
    fp = np.zeros(6)

    def gap(a):
        d.qpos[qa] = math.radians(a)
        mujoco.mj_kinematics(m, d)
        return min(mujoco.mj_geomDistance(m, d, int(x), int(y), 0.5, fp) for x in tipg for y in tableg)
    if gap(a_hi) > 0:
        return None
    lo, hi = a_lo, a_hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def tap(rig: Rig, mode: str = "through") -> dict:
    """mode "through": the MCP target stepped +40 deg and held past contact (the finger squeezes at its cap after the
    impact); "retract": the same +40 deg step, the target taken back to its start on the first contact (a tap: the
    impact without the squeeze; through env.step's shaping the retraction lands at the next 60 Hz tick); "surface":
    the target stepped only to the contact angle (+1 deg): the servo decelerates the finger onto the table (a placement,
    ~0.02 m/s at contact, not an impact)."""
    m, d = rig.m, rig.d
    tipg = rig.body_geoms(["RightHandIndex4"])
    tableg = rig.entity_geoms(["table"])
    fp = np.zeros(6)

    def gap() -> float:
        return min(mujoco.mj_geomDistance(m, d, int(a), int(b), 0.5, fp) for a in tipg for b in tableg)

    tries = []
    for abd in ABDUCTIONS:
        rig.reset()
        park_cup(rig)
        rig.move({**OVERHEAD, "R_shoulder_abd": abd}, 1.5, hold=0.3)
        rig.move({"R_shoulder_flex": 80.0, "R_elbow_flex": 30.0, "R_forearm_pron": 85.0, "R_wrist_flex": -10.0,
                  "R_index_mcp_flex": 0.0, "R_index_curl": 10.0, **POINTING}, 1.0, hold=0.3)
        for flex in np.arange(80.0, 10.0, -1.0):
            if gap() <= 0.025:
                break
            rig.move({"R_shoulder_flex": float(flex)}, 0.05)
        rig.hold_here(("R_",))
        rig.run(0.5)
        g0 = gap()
        others = rig.contacts(RHAND, ["table"])["F"]
        tip = rig.contacts(["RightHandIndex4"], ["table"])["F"]
        ok = 0.0 < g0 <= 0.04 and tip <= 0.05          # the curled fingers' knuckles may rest on the table
        tries.append({"abd": abd, "gap_mm": round(g0 * 1e3, 1), "flex": round(rig.q("R_shoulder_flex"), 1),
                      "hand_table_N": round(others, 2)})
        if ok:
            break
    else:
        return {"error": "could not place the index tip 0-40 mm above the table", "tries": tries}
    pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "RightHandIndex4_pad_slide")
    stop = -float(m.jnt_range[pad, 0]) if pad >= 0 else float("nan")
    tip_b = m.body("RightHandIndex4").id
    lever = tap_lever(rig)
    a0 = rig.target("R_index_mcp_flex")
    goal = a0 + 40.0
    if mode == "surface":
        ac = contact_angle(rig, tipg, tableg, rig.q("R_index_mcp_flex"), rig.q("R_index_mcp_flex") + 40.0)
        if ac is None:
            return {"mode": mode, "error": "the tip does not reach the table within +40 deg"}
        goal = a0 + (ac - rig.q("R_index_mcp_flex")) + 1.0
    rig.set_target("R_index_mcp_flex", goal)
    n = int(0.6 / rig.dt)
    F, comp, v, w = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    vel = np.zeros(6)
    retracted = False
    for i in range(n):
        rig.step(1)
        w[i] = rig.qd("R_index_mcp_flex")
        F[i] = rig.contacts(["RightHandIndex4"], ["table"])["F"]
        if mode == "retract" and not retracted and F[i] > 0:
            rig.set_target("R_index_mcp_flex", a0)
            retracted = True
        comp[i] = -float(d.qpos[m.jnt_qposadr[pad]]) if pad >= 0 else 0.0
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, tip_b, vel, 0)
        v[i] = float(np.linalg.norm(vel[3:]))
    touch = np.nonzero(F > 0)[0]
    if len(touch) == 0:
        return {"gap_mm": round(g0 * 1e3, 1), "error": "the tip never touched the table"}
    i0 = touch[0]
    return {"mode": mode, "commanded_deg": round(goal - a0, 2),
            "gap_mm": round(g0 * 1e3, 1), "tip_speed_at_contact_m_s": round(float(v[max(0, i0 - 1)]), 3),
            "mcp_speed_at_contact_deg_s": round(float(w[max(0, i0 - 1)]), 1), "mcp_to_tip_lever_m": round(lever, 4),
            "time_to_contact_s": round(float((i0 + 1) * rig.dt), 3), "peak_force_N": round(float(F.max()), 2),
            "max_pad_compression_mm": round(float(comp.max()) * 1e3, 3), "pad_stop_mm": round(stop * 1e3, 3),
            "bottomed_out": bool(comp.max() >= stop - 2e-4), "final_force_N": round(float(F[-1]), 2)}


# ---- run ----------------------------------------------------------------------------------------------------------------
def run(variant: str = "smplx_v3") -> dict:
    # every protocol through env.step's command shaping (servo.FeedForward: velocity feed-forward and, below s = 1,
    # the relaxed setpoint), as a policy gets it (validation.dynamics.shaped_functional_rig)
    from hoigenbench.validation.dynamics import shaped_functional_rig
    rig = shaped_functional_rig(variant, objects=("cup",))
    res = {"meta": rig.meta(), "checks": []}
    C = res["checks"]
    fo = forearm_on_table(rig)
    res["forearm_on_table"] = fo
    from hoigenbench.sim.body import STIFFNESS_RANGE
    s_min = float(STIFFNESS_RANGE[0])
    W = fo["arm_subtree_mass_kg"] * 9.81
    for s in (1.0, s_min):
        r = fo.get(f"stiffness_{s}")
        C.append(check(f"support.forearm_on_table.s{s:g}", G,
                       f"A relaxed forearm resting on the table lets its weight onto it (stiffness {s:g})",
                       "table force from the upper arm + forearm + hand after 1.5 s at ctrl = q (trunk leant from the "
                       "hips; the elbow may rest too, Onyebeke's elbow was unsupported)", r["F_N"] if r else None, "N",
                       "forearm_rest_N", "gravcomp", {**(r or fo), "pct_arm_weight": round(100 * r["F_N"] / W, 1)
                                                       if r else None},
                       not_measured=None if r else "the arm never reached the table"))
    pa = palm_on_table(rig)
    res["palm_on_table"] = pa
    try:                                    # secondary: the same protocol with a fixed setpoint (raw ctrl, no shaping)
        pr = palm_on_table(Rig(variant, objects=("cup",)))
        res["palm_on_table_raw_ctrl"] = pr
    except Exception as e:                  # noqa: BLE001
        pr = {"error": str(e)}
    for s in (1.0, s_min):
        r = pa.get(f"stiffness_{s}")
        rr = pr.get(f"stiffness_{s}") or {}
        C.append(check(f"support.palm_on_table.s{s:g}", G,
                       f"A relaxed straight arm rests its hand on the table (stiffness {s:g})",
                       "table force from the hand + forearm after 1.5 s at ctrl = q, through env.step's shaping "
                       "(the relaxed setpoint below s = 0.4)", r["F_N"] if r else None, "N",
                       "palm_rest_N", "gravcomp", {**(r or pa), "raw_ctrl_F_N": rr.get("F_N")},
                       not_measured=None if r else "the hand never reached the table (see failed_approaches)"))
    ht = hands_on_thighs(rig)
    res["hands_on_thighs"] = ht
    C.append(check("support.hands_on_thighs.start", G, "Hands resting on the thighs at the start carry a relaxed "
                   "hand's weight", "right hand on the thighs at the settled start (pose targets 8 mm into the thigh)",
                   ht["start_N"]["Right"], "N", "hands_on_thighs_N", "gravcomp", ht))
    for s in (1.0, s_min):
        C.append(check(f"support.hands_on_thighs.s{s:g}", G, f"Hands left on the thighs at ctrl = q (stiffness {s:g})",
                       "right hand + forearm on the thighs after 1.5 s at ctrl = q",
                       ht["ctrl_eq_q"][f"stiffness_{s}"]["Right"], "N", "hands_on_thighs_N", "gravcomp"))
    res["drops"] = {}
    for where, key, owner in (("table", "drop_rest_depth_table_mm", "contact"),
                              ("thigh", "drop_rest_depth_thigh_mm", "tissue"),
                              ("hand_back", "drop_rest_depth_hand_mm", "tissue"),
                              ("palm", "drop_rest_depth_hand_mm", "pads")):
        r = drop(rig, where)
        res["drops"][where] = r
        nm = r.get("error") or (None if r.get("still_on_target") else "the cup slid or bounced off the target")
        sub = {k: r.get(k) for k in ("peak_force_N", "max_raw_depth_mm", "separations_after_touch", "restitution",
                                     "vertical_bounce_mm", "max_tilt_deg", "tipped", "settle_s", "still_on_target",
                                     "cup_final_z", "error")}
        lbl = where.replace("_", " ")
        C.append(check(f"support.drop.{where}.rest_depth", G,
                       f"A 0.2 kg cup dropped 10 cm onto the {lbl} rests at a tissue-like depth",
                       "raw penetration of the cup into the target 1.5 s after the drop",
                       r.get("rest_raw_depth_mm"), "mm", key, owner, sub, not_measured=nm))
        C.append(check(f"support.drop.{where}.peak_force", G, f"Cup dropped onto the {lbl}: impact peak force",
                       "peak cup-target normal force (per physics step, 2 ms)", r.get("peak_force_N"), "N",
                       "drop_info_N", owner, sub))
        C.append(check(f"support.drop.{where}.sink", G, f"Cup dropped onto the {lbl}: sink depth at impact",
                       "deepest raw cup-target penetration during the impact", r.get("max_raw_depth_mm"), "mm",
                       "drop_info_mm", owner, sub))
        C.append(check(f"support.drop.{where}.restitution", G, f"Cup dropped onto the {lbl}: vertical restitution",
                       "upward / impact speed of the cup's centre of mass while it is still upright (tilt < 10 deg); "
                       "tipping is reported separately", r.get("restitution"), "", "drop_info_restitution", owner,
                       {k: r.get(k) for k in ("restitution", "vertical_bounce_mm", "impact_speed_m_s",
                                              "separations_after_touch")}))
        C.append(check(f"support.drop.{where}.tilt", G, f"Cup dropped onto the {lbl}: tipping",
                       "largest tilt of the cup after the impact (it rolls over its rim when > ~30 deg)",
                       r.get("max_tilt_deg"), "deg", "drop_info_tilt", owner,
                       {k: r.get(k) for k in ("max_tilt_deg", "final_tilt_deg", "tipped")}))
    tp = tap(rig, "through")
    res["tap"] = tp
    ts = tap(rig, "retract")
    res["tap_retract"] = ts
    res["tap_surface"] = tap(rig, "surface")
    C.append(check("support.tap.speed", G, "A fingertip tap lands at a human tap speed",
                   "index tip speed at contact after a +40 deg MCP target step (tip <= 25 mm above the table)",
                   tp.get("tip_speed_at_contact_m_s"), "m/s",
                   tap_ref(tp["mcp_to_tip_lever_m"]) if "mcp_to_tip_lever_m" in tp else "tap_speed_m_s", "dynamics", tp,
                   not_measured=tp.get("error")))
    C.append(check("support.tap.bottom_out", G, "The fingertip pad does not bottom out in a tap's impact",
                   "pad compression reaching its stop in a tap that retracts on contact (+40 deg MCP target, back to "
                   "the start at the first contact): the impact, not a squeeze at the cap", (1.0 if ts.get("bottomed_out") else 0.0)
                   if "bottomed_out" in ts else None, "", "tap_bottom_out", "pads", ts, not_measured=ts.get("error")))
    C.append(check("support.tap.peak_force_impact", G, "Fingertip tap: impact peak force",
                   "peak tip force of a tap that retracts on contact (per 2 ms step: a dynamics study measured "
                   "12.95 N at 2 ms vs 9.7 N ground truth on a rigid table at 0.5 m/s)", ts.get("peak_force_N"), "N",
                   "drop_info_N", "pads", ts, not_measured=ts.get("error")))
    C.append(check("support.tap.peak_force_held", G, "Fingertip tap held past contact: peak force (the squeeze)",
                   "peak tip force with the +40 deg target held past contact (mostly the command squeezing at the cap)",
                   tp.get("peak_force_N"), "N", "drop_info_N", "pads", tp, not_measured=tp.get("error")))
    return res


if __name__ == "__main__":
    import json
    import sys
    r = run(sys.argv[1] if len(sys.argv) > 1 else "smplx_v3")
    for c in r["checks"]:
        print(c["verdict"], c["id"], c["value"], c["unit"])
    print(json.dumps({k: v for k, v in r.items() if k != "checks"}, indent=1, default=str)[:6000])
