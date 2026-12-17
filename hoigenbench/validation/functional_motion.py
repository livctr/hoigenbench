"""Functional realism, group 1: free movement and functional strength (hoigenbench.validation.functional).

Every measurement here runs in drink_water's scene without the table (the chair alone): free movement must not meet
it. Step responses: from a free pose (the right arm lifted clear of the thighs, the trunk and the other hand:
shoulder flexion 10, abduction 45, rotation 20 deg, elbow 70, forearm and wrist neutral; an earlier free pose at
abduction 25 pressed the upper arm on the chest colliders with 175 N on 2026-11-13), one
actuator's target is stepped and the joint recorded for 1.5 s at the benchmark's physics step: peak speed, t90 (90 % of
the change the joint actually makes), overshoot (% of the commanded step), final error. The ankle is stepped from a
lifted foot (right arm free, hip flexed 15 deg past the start, knee at 70: foot off the floor; extending the knee
alone drives the toes into the floor), the neck from the start pose (Head_rot). Fingers: MCP flexion
+60 deg; PIP through the curl tendon (+90 deg of curl; t90 of the PIP joint's own change); thumb CMC flexion +40 deg.

Minimum-jerk tracking: the same free pose, a human-paced minimum-jerk command (shoulder abduction 30 deg in 0.4 and
1.0 s, elbow 40 in 0.4, wrist 50 in 0.4, pronation 60 in 0.4, index MCP 60 in 0.25) issued at the policy rate through
servo.FeedForward, as env.step does for a policy (dynamics v3): max lag behind the command (% of the amplitude) and the
delay at half amplitude (ms); the bare servo's lag is reported as a secondary number. Steps get no feed-forward.

Functional strength: a seated knee lift (the right arm lifted off the thigh first: a PD-held hand on the thigh is a
rigid strut that stops the thigh; hip flexion target 132 deg, knee held at 90, the table removed so that the thigh
cannot hit its underside), the straight right arm held horizontal (shoulder flexion 90, reached over the table) with
1 kg hung at the hand for 3 s, and a seated forward lean of 40 deg commanded with both arms free (hips +20 each,
Spine1 / Spine2 / Chest +20 / 3 each): the lean reached, as the Chest link's pitch change (= pelvis + spine flexion;
the Hips -> Neck1 chord, also reported, turns only 0.36-0.76 of each spine joint's rotation and read 31 deg for a
lean that reached every target). With the hands left on the thighs the held arms brace the trunk (constraint torque -80 N m on Spine1).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.validation.functional import ARM, HAND, Rig, check, minjerk

FREE_ARM = {"R_shoulder_flex": 10.0, "R_shoulder_abd": 45.0, "R_shoulder_rot": 20.0, "R_elbow_flex": 70.0,
            "R_forearm_pron": 0.0, "R_wrist_flex": 0.0, "R_wrist_dev": 0.0}


OPEN_HAND = {**{f"R_{f}_{j}": v for f in ("index", "middle", "ring", "little") for j, v in (("mcp_flex", 10.0),
                                                                                         ("curl", 20.0))},
             "R_thumb_cmc_flex": 30.0, "R_thumb_mcp_flex": 10.0, "R_thumb_ip_flex": 10.0}


def open_hands(sides=("R",)) -> dict:
    """A loosely open hand (fingers nearly straight) for the given sides: lifting a hand whose fingertips hook the
    other hand's drags it along (2026-11-13: the SMPL-X start had the index tips hooked with 590 N)."""
    out = {}
    for s in sides:
        out.update({f"{s}_{k[2:]}": v for k, v in OPEN_HAND.items()})
    return out


def start_contacts(rig: Rig) -> dict:
    """At the settled start: hand-hand force, and each arm joint's distance to its range limits."""
    rig.reset()
    hh = rig.contacts(HAND["Right"] + ["RightForeArm"], HAND["Left"] + ["LeftForeArm"])
    margins = {}
    for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev"):
        for side in ("R", "L"):
            n = f"{side}_{j}"
            lo, hi = np.degrees(rig.sc.joint_ranges[rig.jidx[n]])
            q = rig.q(n)
            margins[n] = round(float(min(q - lo, hi - q)), 1)
    return {"hand_hand_N": round(hh["F"], 1), "hand_hand_raw_mm": round(hh["raw_mm"], 1),
            "joint_margin_deg": margins, "min_margin_deg": min(margins.values()),
            "min_margin_joint": min(margins, key=margins.get)}


def free_arms(sides=("R",)) -> dict:
    """FREE_ARM for the given sides (mirror-symmetric joint names: the same angles on the left)."""
    out = {}
    for s in sides:
        out.update({f"{s}_{k[2:]}": v for k, v in FREE_ARM.items()})
    return out
G = "Free movement"
GS = "Functional strength"

# (label, actuator, joint, delta deg, peak-speed reference, t90 reference, state). Amplitudes follow the references'
# protocols where one exists: wrist ~60 deg (Schoenmarklin & Marras 1993), elbow ~60 deg (Adamovich 1997), unloaded
# plantarflexion (Sci Rep 2023), index MCP / PIP (Li 2023).
STEPS = [
    ("wrist_flex+60", "R_wrist_flex", "R_wrist_flex", 60, "wrist_peak_speed", "wrist_t90", "free"),
    ("wrist_ext-60", "R_wrist_flex", "R_wrist_flex", -60, "wrist_peak_speed", "wrist_t90", "free"),
    ("pronation+60", "R_forearm_pron", "R_forearm_pron", 60, "pron_peak_speed", "pron_t90", "free"),
    ("elbow_flex+60", "R_elbow_flex", "R_elbow_flex", 60, "elbow_peak_speed", "elbow_t90", "free"),
    ("elbow_ext-60", "R_elbow_flex", "R_elbow_flex", -60, "elbow_peak_speed", "elbow_t90", "free"),
    ("shoulder_abd+30", "R_shoulder_abd", "R_shoulder_abd", 30, "shoulder_peak_speed", "shoulder_t90", "free"),
    ("shoulder_flex+30", "R_shoulder_flex", "R_shoulder_flex", 30, "shoulder_peak_speed", "shoulder_t90", "free"),
    ("neck_rot+30", "Head_rot", "Head_rot", 30, "neck_peak_speed", "neck_t90", "start"),
    ("ankle_plantar+50", "R_ankle_plantar", "R_ankle_plantar", 50, "ankle_peak_speed", "ankle_t90", "leg"),
    ("ankle_dorsi-10", "R_ankle_plantar", "R_ankle_plantar", -10, "ankle_dorsi_peak_speed", "ankle_t90", "leg"),
    ("index_mcp+60", "R_index_mcp_flex", "R_index_mcp_flex", 60, "finger_mcp_peak_speed", "finger_t90", "free"),
    ("index_pip_curl+90", "R_index_curl", "R_index_pip_flex", 90, "finger_pip_peak_speed", "finger_t90", "free"),
    ("thumb_cmc+40", "R_thumb_cmc_flex", "R_thumb_cmc_flex", 40, "thumb_peak_speed", "thumb_t90", "free"),
]
TRACKS = [("shoulder_abd30_T0.4", "R_shoulder_abd", 30, 0.4), ("shoulder_abd30_T1.0", "R_shoulder_abd", 30, 1.0),
          ("elbow40_T0.4", "R_elbow_flex", 40, 0.4), ("wrist50_T0.4", "R_wrist_flex", 50, 0.4),
          ("pronation60_T0.4", "R_forearm_pron", 60, 0.4), ("index_mcp60_T0.25", "R_index_mcp_flex", 60, 0.25)]


# ---- poses ----------------------------------------------------------------------------------------------------------
def free_state(rig: Rig) -> tuple[tuple, dict]:
    """The free right-arm pose (fingers opened, then settled 1.5 s from the start): state and its external contact
    force."""
    rig.reset()
    rig.move(open_hands(("R", "L")), 0.3, hold=0.1)
    rig.move(FREE_ARM, 1.0, hold=1.0)
    ents = ARM["Right"] + HAND["Right"]
    return rig.snapshot(), {"external_contact_N": round(rig.external_force(ents), 3),
                            "angles": {k: round(rig.q(k), 2) for k in FREE_ARM},
                            "hand_pos": rig.body_pos("RightHand").round(4).tolist()}


def leg_state(rig: Rig) -> tuple[tuple, dict]:
    """The right foot lifted off the floor (right arm free, hip +15 deg, knee 70), settled."""
    rig.reset()
    rig.move(open_hands(("R", "L")), 0.3, hold=0.1)
    rig.move(FREE_ARM, 1.0, hold=0.3)
    rig.move({"R_hip_flex": rig.target("R_hip_flex") + 15.0, "R_knee_flex": 70.0}, 0.8, hold=1.0)
    ents = ["RightFoot", "RightToeBase"]
    return rig.snapshot(), {"foot_contact_N": round(rig.external_force(ents), 3), "knee_deg": round(rig.q("R_knee_flex"), 1),
                            "foot_z": round(float(rig.body_pos("RightFoot")[2]), 4)}


# ---- measurements ----------------------------------------------------------------------------------------------------
def step_response(rig: Rig, state, actuator: str, joint: str, delta: float, T: float = 1.5) -> dict:
    rig.reset(*state) if state is not None else rig.reset()
    q0 = rig.q(joint)
    a0 = rig.target(actuator)
    tgt = rig.set_target(actuator, a0 + delta)
    cmd = tgt - a0                                  # the commanded change after clipping (actuator units)
    n = int(round(T / rig.dt))
    t = np.arange(1, n + 1) * rig.dt
    q = np.empty(n)
    v = np.empty(n)
    for i in range(n):
        rig.step(1)
        q[i], v[i] = rig.q(joint), rig.qd(joint)
    change = q[-1] - q0
    prog = (q - q0) / change if abs(change) > 1e-6 else np.zeros(n)
    t90 = float(t[np.argmax(prog >= 0.9)]) if (prog >= 0.9).any() else None
    t10 = float(t[np.argmax(prog >= 0.1)]) if (prog >= 0.1).any() else None
    same_units = actuator == joint
    over = float(max(0.0, (np.max(np.sign(cmd) * (q - q0)) - abs(cmd)) / abs(cmd) * 100)) if same_units and cmd else \
        float(max(0.0, (np.max(prog) - 1.0) * 100))
    return {"q0_deg": round(q0, 2), "commanded_deg": round(cmd, 2), "change_deg": round(float(change), 2),
            "peak_speed_deg_s": round(float(np.max(np.abs(v))), 1), "t90_s": t90, "t10_s": t10,
            "overshoot_pct": round(over, 2),
            "final_error_deg": round(float(q0 + cmd - q[-1]), 2) if same_units else None,
            "hold_jitter_deg": float(np.std(q[-100:])),
            "trace": {"t": t[::5].round(4).tolist(), "q": q[::5].round(3).tolist()}}


def track(rig: Rig, state, actuator: str, amp: float, T: float, ff: bool = True) -> dict:
    """A minimum-jerk command of `amp` deg in T s, issued at the policy rate (task control_hz) with the targets held
    between ticks. ff: through servo.FeedForward, as env.step does for a policy (dynamics v3); False: the bare servo.
    Lag = the command (the continuous minimum-jerk reference) minus the joint, max over time, % of the amplitude."""
    from hoigenbench.sim.servo import FeedForward
    rig.reset(*state)
    j = actuator
    i = rig.aidx[j]
    hz = float(rig.sc.spec.get("episode", {}).get("control_hz", 60))
    u = rig.d.ctrl.copy()
    a0 = float(np.degrees(u[i]))
    q0 = rig.q(j)
    fw = FeedForward(rig.m, rig.act, hz)
    fw.reset(u)
    use_ff = bool(ff and fw.ok)
    n_ticks = int(round((T + 0.5) * hz))
    ts, ref, q = [], [], []
    k_step = 0
    for k in range(n_ticks):
        u[i] = float(np.clip(np.radians(a0 + amp * minjerk((k + 1) / hz / T)), *rig.sc.ctrlrange[i]))
        rig.d.ctrl[:] = fw.command(u, rig.d) if use_ff else u
        n = int(round((k + 1) / hz / rig.dt)) - int(round(k / hz / rig.dt))
        for _ in range(n):
            rig.step(1)
            k_step += 1
            t = k_step * rig.dt
            ts.append(t)
            ref.append(a0 + amp * minjerk(t / T))
            q.append(rig.q(j))
    ts, ref, q = np.array(ts), np.array(ref), np.array(q)
    lag = np.sign(amp) * (ref - q - (a0 - q0))      # relative to the start offset
    half_ref = ts[np.argmax(np.sign(amp) * (ref - a0) >= abs(amp) / 2)]
    reached = np.sign(amp) * (q - q0) >= abs(amp) / 2
    half_q = float(ts[np.argmax(reached)]) if reached.any() else None
    over = float(max(0.0, (np.max(np.sign(amp) * (q - q0)) - abs(amp)) / abs(amp) * 100))
    return {"amplitude_deg": amp, "T_s": T, "feed_forward": use_ff, "control_hz": hz,
            "max_lag_deg": round(float(lag.max()), 2), "max_lag_pct": round(float(lag.max() / abs(amp) * 100), 1),
            "delay_at_half_ms": round((half_q - half_ref) * 1e3, 1) if half_q is not None else None,
            "overshoot_pct": round(over, 2), "final_error_deg": round(float(lag[-1]), 2)}


def knee_rig(variant: str, shaped: bool = False) -> Rig:
    """drink_water's chair alone (no table, no objects): the knee-lift scene. shaped: targets go through env.step's
    command shaping (servo.FeedForward, the relaxed setpoint below s = 1), as a policy's do
    (validation.dynamics.shaped_functional_rig)."""
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    chair = [f for f in task.spec["scene"]["furniture"] if f.get("type") == "chair"]
    extra = {"scene": {"objects": [], "furniture": chair}}
    if shaped:
        from hoigenbench.validation.dynamics import shaped_functional_rig
        return shaped_functional_rig(variant, extra=extra)
    return Rig(variant, extra=extra)


def knee_lift(variant: str | Rig, hands: str = "off", arm_s: float = 1.0) -> dict:
    """Seated knee lift without the table: hip flexion target 132 deg (ctrlrange max), knee held at 90. hands "off":
    the right arm is lifted to FREE_ARM first; "on": the hands stay resting on the thighs (ctrl = q on the arms).
    arm_s: the stiffness channel of the arm and hand groups (trunk and legs at 1.0)."""
    rig = variant if isinstance(variant, Rig) else knee_rig(variant)
    rig.reset()
    start = rig.q("R_hip_flex")
    if hands == "off":
        rig.move(open_hands(("R", "L")), 0.3, hold=0.1)
        rig.move(FREE_ARM, 1.0, hold=0.3)
    else:
        rig.hold_here(("R_", "L_"))
    rig.stiffness_groups({"R_arm": arm_s, "L_arm": arm_s, "R_hand": arm_s, "L_hand": arm_s})
    rig.run(0.3)
    rig.set_target("R_hip_flex", 132.0)
    rig.set_target("R_knee_flex", 90.0)
    peak = start
    for _ in range(int(2.5 / rig.dt / 10)):
        rig.step(10)
        peak = max(peak, rig.q("R_hip_flex"))
    ai = rig.aidx["R_hip_flex"]
    dof = rig.sc.joint_dadr[rig.jidx["R_hip_flex"]]
    out = {"hands": hands, "arm_stiffness": arm_s, "start_hip_flex_deg": round(start, 1),
           "hip_flex_deg": round(rig.q("R_hip_flex"), 1),
           "peak_hip_flex_deg": round(peak, 1), "target_deg": rig.target("R_hip_flex"),
           "actuator_Nm": round(float(rig.d.actuator_force[ai]), 2),
           "cap_now_Nm": round(float(rig.m.actuator_forcerange[ai, 1]), 2),
           "passive_Nm": round(float(rig.d.qfrc_passive[dof]), 2),
           "constraint_Nm": round(float(rig.d.qfrc_constraint[dof]), 2),
           "foot_z_mm": round(float(rig.body_pos("RightFoot")[2]) * 1e3, 1),
           "leg_subtree_mass_kg": round(float(rig.m.body_subtreemass[rig.m.body("RightLeg").id]), 2),
           "hand_on_right_thigh_N": round(rig.contacts(HAND["Right"] + HAND["Left"], ["RightLeg"])["F"], 2),
           "external_contact_N": round(rig.external_force(["RightLeg", "RightShin", "RightFoot", "RightToeBase"]), 2)}
    rig.stiffness(None)
    return out


def arm_horizontal(rig: Rig, load_kg: float = 1.0) -> dict:
    """Straight right arm forward at shoulder height (over the table, via an overhead path), then 1 kg at the hand."""
    rig.reset()
    rig.move({"R_shoulder_flex": 165.0, "R_shoulder_abd": 10.0, "R_shoulder_rot": 0.0, "R_elbow_flex": 130.0,
              "R_forearm_pron": 70.0, "R_wrist_flex": 0.0, "R_wrist_dev": 0.0}, 1.5, hold=0.3)
    rig.move({"R_shoulder_flex": 90.0, "R_shoulder_abd": 0.0, "R_elbow_flex": 0.0}, 1.2, hold=1.0)
    q_flex0 = rig.q("R_shoulder_flex")
    hand0 = rig.body_pos("RightHand")
    hb = rig.m.body("RightHand").id
    ai = rig.aidx["R_shoulder_flex"]
    rig.d.xfrc_applied[hb, 2] = -9.81 * load_kg
    sat = 0
    n = int(3.0 / rig.dt)
    for _ in range(n):
        rig.step(1)
        if rig.d.actuator_force[ai] >= rig.m.actuator_forcerange[ai, 1] * 0.999:
            sat += 1
    sag = q_flex0 - rig.q("R_shoulder_flex")
    drop = float(hand0[2] - rig.body_pos("RightHand")[2]) * 1e3
    out = {"flex_before_deg": round(q_flex0, 2), "flex_after_deg": round(rig.q("R_shoulder_flex"), 2),
           "sag_deg": round(sag, 2), "hand_drop_mm": round(drop, 1),
           "elbow_after_deg": round(rig.q("R_elbow_flex"), 2),
           "shoulder_actuator_Nm": round(float(rig.d.actuator_force[ai]), 2),
           "shoulder_cap_Nm": round(float(rig.m.actuator_forcerange[ai, 1]), 2),
           "saturated_frac": round(sat / n, 3), "load_kg": load_kg,
           "arm_external_contact_N": round(rig.external_force(ARM["Right"] + HAND["Right"]), 2)}
    rig.d.xfrc_applied[hb] = 0.0
    return out


def trunk_incl(rig: Rig) -> float:
    """Chord inclination (deg, + = forward): the Hips -> Neck1 line vs vertical (a clinical-style chord; it turns only
    0.36-0.76 of each spine joint's rotation, since each joint rotates only the part above it)."""
    p = rig.body_pos("Neck1") - rig.body_pos("Hips")
    return math.degrees(math.atan2(p[1], p[2]))


def chest_pitch(rig: Rig) -> float:
    """Pitch (deg, + = forward) of the Chest link's up axis (local z: link frames are world-aligned at the T-pose):
    changes by the sum of pelvis + spine flexion."""
    z = rig.body_mat("Chest")[:, 2]
    return math.degrees(math.atan2(z[1], z[2]))


def trunk_lean(rig: Rig, total: float = 40.0, hands: str = "off", arm_s: float = 1.0) -> dict:
    """Seated forward lean: hips +total/2 each, Spine1 / Spine2 / Chest +total/6 each. hands "off": both arms lifted
    to FREE_ARM first; "on": the hands stay on the thighs (ctrl = q on the arms). arm_s: arm / hand stiffness."""
    rig.reset()
    if hands == "off":
        rig.move(open_hands(("R", "L")), 0.3, hold=0.1)
        rig.move(free_arms(("R", "L")), 1.0, hold=0.5)
    else:
        rig.hold_here(("R_", "L_"))
    rig.stiffness_groups({"R_arm": arm_s, "L_arm": arm_s, "R_hand": arm_s, "L_hand": arm_s})
    rig.run(0.3)
    i0 = trunk_incl(rig)
    p0 = chest_pitch(rig)
    hip = total / 2
    sp = (total - hip) / 3
    tg = {"R_hip_flex": rig.target("R_hip_flex") + hip, "L_hip_flex": rig.target("L_hip_flex") + hip}
    for a in ("Spine1_flex", "Spine2_flex", "Chest_flex"):
        tg[a] = rig.target(a) + sp
    rig.move(tg, 1.5, hold=1.5)
    got = {a: round(rig.target(a), 1) for a in tg}
    out = {"hands": hands, "arm_stiffness": arm_s, "commanded_deg": total,
           "lean_deg": round(chest_pitch(rig) - p0, 2), "chest_pitch_start_deg": round(p0, 2),
           "chord_lean_deg": round(trunk_incl(rig) - i0, 2), "chord_start_deg": round(i0, 2),
           "targets_set": got, "joints_deg": {a: round(rig.q(a), 1) for a in tg},
           "hands_on_thighs_N": round(rig.contacts(HAND["Right"] + HAND["Left"], ["RightLeg", "LeftLeg"])["F"], 1),
           "spine1_constraint_Nm": round(float(rig.d.qfrc_constraint[rig.sc.joint_dadr[rig.jidx["Spine1_flex"]]]), 1),
           "buttocks_on_seat_N": round(rig.contacts(["Hips"], ["chair"])["F"], 1)}
    rig.stiffness(None)
    return out


# ---- run ---------------------------------------------------------------------------------------------------------------
def run(variant: str = "smplx_v3", steps=None, tracks=None, strength: bool = True) -> dict:
    rig = knee_rig(variant)          # drink_water's chair alone: free movement must not meet the table (2026-11-13
                                     # ~16:00: the free pose's knuckles touched its underside, 12 N, and a +30 deg
                                     # shoulder flexion stopped at 20 deg against it with 102 N)
    fs, finfo = free_state(rig)
    ls, linfo = leg_state(rig)
    st = start_contacts(rig)
    res = {"meta": rig.meta(), "start": st, "free_pose": finfo, "leg_pose": linfo, "steps": {}, "tracks": {},
           "strength": {}, "checks": []}
    C = res["checks"]
    C.append(check("motion.start.hand_hand", G, "The start pose does not interlock the hands",
                   "hand-hand (and forearm) contact force at the settled start", st["hand_hand_N"], "N",
                   "start_hand_hand_N", "dynamics", st))
    C.append(check("motion.start.joint_margin", G, "The start pose keeps every arm joint away from its limits",
                   "smallest distance of an arm joint to its range limit at the settled start",
                   st["min_margin_deg"], "deg", "start_joint_margin_deg", "dynamics", st))
    C.append(check("motion.free_pose.contact", G, "The free test pose touches nothing",
                   "external contact force on the right arm / hand in the free pose (fingers opened first)",
                   finfo["external_contact_N"], "N", "start_hand_hand_N", "dynamics", finfo))
    for label, act, joint, delta, ref_v, ref_t, st in STEPS:
        if steps is not None and label not in steps:
            continue
        if not rig.has(act):
            continue
        state = {"free": fs, "leg": ls, "start": None}[st]
        r = step_response(rig, state, act, joint, delta)
        res["steps"][label] = r
        claim_j = label.split("+")[0].split("-")[0].replace("_", " ")
        C.append(check(f"motion.step.{label}.peak_speed", G, f"{claim_j}: fast step peak speed is human-like",
                       f"peak joint speed after a {delta:+d} deg target step (free pose)", r["peak_speed_deg_s"],
                       "deg/s", ref_v, "dynamics", {"t90_s": r["t90_s"]}))
        C.append(check(f"motion.step.{label}.t90", G, f"{claim_j}: fast step movement time is human-like",
                       f"time to 90 % of the joint's change after a {delta:+d} deg target step", r["t90_s"], "s",
                       ref_t, "dynamics", {"change_deg": r["change_deg"]}))
        C.append(check(f"motion.step.{label}.overshoot", G, f"{claim_j}: step ends without large overshoot",
                       "overshoot beyond the commanded step", r["overshoot_pct"], "%", "overshoot_pct", "dynamics"))
    for label, act, amp, T in TRACKS:
        if tracks is not None and label not in tracks:
            continue
        if not rig.has(act):
            continue
        r = track(rig, fs, act, amp, T, ff=True)
        r0 = track(rig, fs, act, amp, T, ff=False)
        res["tracks"][label] = {"feed_forward": r, "servo_only": r0}
        C.append(check(f"motion.track.{label}", G, f"{act}: a human-paced minimum-jerk command is realised",
                       f"max lag behind a {amp} deg minimum-jerk command in {T} s, as a policy gets it (60 Hz ticks "
                       "through servo.FeedForward), % of amplitude", r["max_lag_pct"], "% of amplitude",
                       "track_lag_pct", "dynamics", {"delay_at_half_ms": r["delay_at_half_ms"],
                                                     "overshoot_pct": r["overshoot_pct"], "feed_forward": r["feed_forward"],
                                                     "servo_only_lag_pct": r0["max_lag_pct"]}))
        C.append(check(f"motion.track.{label}.servo_only", G, f"{act}: the bare servo's lag (secondary)",
                       f"the same command without the feed-forward (servo alone), % of amplitude", r0["max_lag_pct"],
                       "% of amplitude", "servo_only_info", "dynamics", {"delay_at_half_ms": r0["delay_at_half_ms"]}))
    if strength:
        from hoigenbench.sim.body import STIFFNESS_RANGE
        s_min = float(STIFFNESS_RANGE[0])
        kr = rig
        kl = knee_lift(kr)
        res["strength"]["knee_lift"] = kl
        C.append(check("motion.strength.knee_lift", GS, "Seated knee lift reaches a healthy adult's hip flexion",
                       "hip flexion reached seated, hands off the thighs, knee at 90 deg, target 132 deg (table "
                       "removed)", kl["hip_flex_deg"], "deg", "knee_lift_deg", "strength",
                       {"actuator_Nm": kl["actuator_Nm"], "cap_now_Nm": kl["cap_now_Nm"], "passive_Nm": kl["passive_Nm"],
                        "note": "hip-flexor torque-angle floor body.V3_ANGLE_FLOOR = 0.40 (functional calibration, "
                                "no verified torque source; 0.30 gives 96.6 deg)"}))
        sr = knee_rig(variant, shaped=True)       # the strut protocols as a policy drives them (relaxed setpoint)
        res["strength"]["strut_rig"] = "validation.dynamics.shaped_functional_rig (servo.FeedForward per 60 Hz tick)"
        for s in (1.0, s_min):
            k = knee_lift(sr, "on", s)
            res["strength"][f"knee_lift_hands_on_s{s:g}"] = k
            C.append(check(f"motion.strength.knee_lift_hands_on_s{s:g}", GS,
                           f"A hand resting on the thigh does not stop a knee lift (arm stiffness {s:g})",
                           "hip flexion reached with the hands left on the thighs at ctrl = q (strut test)",
                           k["hip_flex_deg"], "deg", "knee_lift_deg", "dynamics",
                           {"hand_on_right_thigh_N": k["hand_on_right_thigh_N"], "constraint_Nm": k["constraint_Nm"]}))
        ah = arm_horizontal(rig)
        res["strength"]["arm_horizontal_1kg"] = ah
        C.append(check("motion.strength.arm_horizontal_1kg", GS, "The straight arm holds 1 kg horizontally",
                       "shoulder sag after 3 s with 1 kg at the hand, arm forward at 90 deg", ah["sag_deg"], "deg",
                       "arm_horizontal_sag_deg", "strength", {"saturated_frac": ah["saturated_frac"],
                                                              "hand_drop_mm": ah["hand_drop_mm"]}))
        tl = trunk_lean(rig)
        res["strength"]["trunk_lean_40"] = tl
        C.append(check("motion.strength.trunk_lean_40", GS, "Seated forward lean of 40 deg is reachable",
                       "chest pitch change when 40 deg of hip + spine flexion are commanded, arms free",
                       tl["lean_deg"], "deg", "trunk_lean_deg", "strength",
                       {"joints_deg": tl["joints_deg"], "chord_lean_deg": tl["chord_lean_deg"]}))
        for s in (1.0, s_min):
            t2 = trunk_lean(sr, 40.0, "on", s)
            res["strength"][f"trunk_lean_40_hands_on_s{s:g}"] = t2
            C.append(check(f"motion.strength.trunk_lean_40_hands_on_s{s:g}", GS,
                           f"Hands resting on the thighs do not brace a forward lean (arm stiffness {s:g})",
                           "chest pitch change, 40 deg commanded, hands left on the thighs at ctrl = q (strut test)",
                           t2["lean_deg"], "deg", "trunk_lean_deg", "dynamics",
                           {"hands_on_thighs_N": t2["hands_on_thighs_N"],
                            "spine1_constraint_Nm": t2["spine1_constraint_Nm"]}))
    return res


if __name__ == "__main__":
    import json
    import sys
    r = run(sys.argv[1] if len(sys.argv) > 1 else "smplx_v3")
    for c in r["checks"]:
        print(c["verdict"], c["id"], c["value"], c["unit"])
    print(json.dumps({k: v for k, v in r.items() if k not in ("checks", "steps")}, indent=1, default=str)[:3000])
