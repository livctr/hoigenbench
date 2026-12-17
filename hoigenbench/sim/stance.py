"""Standing body: a static stance (feet planted, no stepping), body option ``stance: standing`` (off by default).

    task.yaml:  body: {preset: v3, stance: standing}            # + sway: on for physiological postural sway
                initial_pose: standing                          # the default initial pose when stance is standing

What it adds (2026-11-14; standing body, static stance):

1. **Weight through the feet.** Nothing new holds the body up. As in the seated body, MuJoCo's gravity compensation
   acts only on the trunk, arms and hands, through their (capped) hinge actuators, and its share on the free root is
   cancelled (body.cancel_root_gravcomp); the pelvis and the legs have none. Measured on a standing T-pose (preset v3,
   fixed targets): the feet carry 99.6 % of body weight at 0.5 s and the body falls forward within 1.5 s at s = 1 and at
   s = 1.5 (the two ankle servos, 600 N m/rad at s = 1, are below the toppling stiffness mgh ~ 670 N m/rad). Standing
   therefore needs the balance controller below; it acts only through the leg actuators, inside their caps.

2. **The standing pose** (``standing``, registered in poses.POSES): feet flat on the floor, heel centres
   HEEL_SEP_M apart, each foot turned out TOE_OUT_DEG, knees KNEE_DEG, trunk at SMPL-X's rest orientation, the whole
   body leaning about the ankles until the centre of mass is COM_AHEAD_M in front of the ankle joints, arms hanging
   (ARM_REST_DEG), hands relaxed. Leg-leg collider overlaps of the pose get an allowance plus LEG_TISSUE_MARGIN_M.
   Body option ``legs: v4``: heels HEEL_SEP_V4_M apart, toe-out TOE_OUT_V4_DEG (Daffin et al. 2024, young adults), and
   every leg-leg pair closer than LEG_TISSUE_MARGIN_M in the pose gets margin - distance (no pressing after the settle).

3. **Balance** (``Balance``; run every physics step by body.Actuation.apply, like gravity compensation): the brain's
   postural controller as a delayed PID on the body's own centre of mass (Peterka 2002's independent-channel model),
   output as torques on the leg actuators (their bias term, so the actuator caps bound servo + balance together):
     A/P (ankle strategy; Winter 1995):  tau_ankles = m g (r - a) - tau_passive + Kp e^ + Kd v^ + Ki int e^ (+ sway)
     M/L (hip load/unload; Winter 1995): tau_hips   = Kp_ml e_ml^ + Kd_ml v_ml^ + Ki_ml int e_ml^ (+ sway noise)
   e^, v^: the centre of mass's error / velocity DELAY_S ago (sensory + transmission delay), then a first-order
   activation filter (ACT_TAU_S). r: the reference centre of mass (where it was at reset, moved forward by h x the
   policy's ankle dorsiflexion target beyond its initial value: a voluntary lean); a: the ankle joints' midpoint.
   tau_passive: the ankles' own passive tissue torque (limits v3) at the reset pose, which the internal model knows.
   The ankle servos keep their stiffness (0.90 mgh, ~ the intrinsic 0.91 mgh of Loram & Lakie 2002) for fast
   perturbations, but their setpoint yields toward the ankle's angle (YIELD_TAU_S), as muscles' short-range stiffness
   does; the slow regulation is the neural loop's: Kp = TOTAL_KP x mgh, total damping TOTAL_KD x mgh s (Peterka et al.
   2018 / van der Kooij & Peterka 2011, healthy adults).
   The tau_hips pair (+ on the right hip's abduction, - on the left's) shifts the pelvis sideways, so the feet's vertical
   loads change (Winter's load / unload mechanism).

4. **Where it stops.** The physics bounds everything: the centre of pressure cannot leave the feet and the torques
   cannot exceed the caps. People choose to step well before that, so the monitor (``Balance.lost``) declares the
   stance lost when the extrapolated centre of mass (Hof et al. 2005: c + v / omega0) stays outside the functional base
   of support (FBOS_*) for STEP_HOLD_S, when a foot leaves the floor, or when the body falls. env.Env then ends the
   episode (StanceLost) and obs["extra"]["stance_*"] carries the state every tick.

Numbers and their labels (calibrated / validated / derived / descriptive): results/body_v3/smplx/standing/README.md.
"""
from __future__ import annotations

import math

import numpy as np

G = 9.81
D = np.deg2rad

# ---- the standing pose -----------------------------------------------------------------------------------------------
HEEL_SEP_M = 0.17           # heel centres apart: McIlroy & Maki 1997 (Clin Biomech 12:66, abstract; n = 262): 0.17 m
TOE_OUT_DEG = 7.0           # ... and 14 deg between the feet's long axes: 7 deg toe-out each (derived)
KNEE_DEG = 1.0              # Hasegawa et al. 2017 (J Anat 230:619, EOS + force plate, n = 136): knee -1.6 deg (IQR
                            # -4.8..1.8) = straight; 1 deg keeps it off this body's -1.3 deg hyperextension stop
COM_AHEAD_M = 0.048         # CALIBRATED: Hasegawa 2017: the ankle joint 4.8 cm behind the gravity line through the COP
PRELOAD_M = 0.0015          # the heels start this far into the floor (the feet are loaded from the first step)
ARM_REST_DEG = {"shoulder_flex": 0.0, "shoulder_abd": 8.0, "shoulder_rot": 0.0, "elbow_flex": 12.0,
                "forearm_pron": 0.0, "wrist_flex": 0.0, "wrist_dev": 0.0}   # descriptive: arms hanging, palms to thighs
LEG_TISSUE_MARGIN_M = 0.005  # leg-leg pairs: allowance = their overlap in the pose + this (inner thigh / knee tissue);
                            # in this stance the skins are 1-9 mm apart while the capsules overlap 20-33 mm (fit)
LEG = ("hip_flex", "hip_abd", "hip_rot", "knee_flex", "ankle_plantar", "ankle_inv")
# Body option legs: v4 (2026-11-21). Under v3 a leg-leg pair a few mm
# apart in the pose gets no allowance, and the 3 s standing settle closes that gap by ~2 mm: push_in_chair started with
# RightShin_c0-LeftShin_c0 1.9 mm apart in the pose, touching after the settle, pressing 143-155 N while the targets
# were held (657 N on a thigh pair at a 0.24 m stance). v4 = an age-matched sourced stance + a continuous allowance:
# [DAF] Daffin, Innes & Stuelcken, Musculoskelet Sci Pract 69:102896 (2024), Tab 2, n = 150, 18-30 y (the body's AGE is
#       30), self-selected stance from foot tracings, session 1: foot width (FW, "the distance between the midlines of the
#       two heels") 19.4 +- 4.1 cm; feet opening angle (FOA, between the lines from each heel's midpoint to the distal
#       end of the great toe) 9.5 +- 10.2 deg. Sessions 2-3 (18.8, 18.4 cm) narrowed with familiarity; session 1 is the
#       one-visit self-selection McIlroy & Maki 1997 measured (all ages, 0.17 m).
HEEL_SEP_V4_M = 0.194       # [DAF] FW. The heel point below (the Foot capsule's rearmost sole-level end) lies on the
                            # heel's skin midline: SMPL-X neutral 134.8 vs 135.1 mm from the T-pose midline (1.6 mm
                            # from the rear-footprint midline), so heel_sep is FW by Daffin's definition
TPOSE_HALLUX_TOE_IN_DEG = 3.1   # MEASURED (SMPL-X neutral skin, T-pose): each foot's heel point -> great-toe tip line
                            # points 3.1 deg medially (both feet; heel -> 2nd-toe tip 1.9 deg laterally). The pose's
                            # toe-out yaw is relative to the T-pose foot, so v3's 7 deg gives FOA 7.8 deg
TOE_OUT_V4_DEG = 9.5 / 2 + TPOSE_HALLUX_TOE_IN_DEG   # [DAF] FOA 9.5 deg between the heel-hallux lines (DERIVED: 7.85)

# ---- balance (Peterka-type delayed PID, normalised by mgh) --------------------------------------------------------------
TOTAL_KP = 1.50             # total ankle stiffness / mgh (DERIVED design value): Peterka et al. 2018 (Front Neurol
                            # 9:1045, Table 1; 40 healthy adults, surface tilt, eyes closed) Kp/mgh 1.51 +- 0.13 (neural,
                            # passive not estimated); van der Kooij & Peterka 2011 (J Comput Neurosci 30:759) 1.29 neural
                            # + 0.055 passive = 1.35
TOTAL_KD = 0.50             # total ankle damping / (mgh s): Peterka 2018 0.517, vdK 2011 0.43 + 0.094 (derived)
KI = 0.30                   # integral gain / (mgh / s) (design: the trim of a held load or a raised arm in ~3-5 s)
YIELD_TAU_S = 1.0           # the ankle servos' setpoint follows the ankle's own angle with this time constant (design):
                            # their stiffness (0.90 mgh at s = 1, close to the intrinsic 0.91 mgh of Loram & Lakie 2002,
                            # measured with brief 1 deg perturbations) acts on fast perturbations only, as muscles' short-range
                            # stiffness does; at low frequency the neural loop alone holds the lean (Peterka's model: passive
                            # ~0.05 mgh). A fixed setpoint made the servos fight every compensating lean (a raised arm left
                            # the COM 40 mm forward; a 1 kg load at the hand toppled the body)
KI_TORQUE_CAP = 40.0        # N m: the integral's torque is bounded (anti-windup)
DELAY_S = 0.10              # lumped sensory + transmission delay: vdK 2011 0.097 s (with activation dynamics);
                            # Peterka 2018 0.144 s (without); automatic postural responses 73-110 ms (Horak & Nashner 1986)
ACT_TAU_S = 0.04            # first-order muscle activation (vdK 2011: second order, omega 16.8 rad/s)
KP_ML, KD_ML, KI_ML = 0.30, 0.30, 0.08    # M/L hip pair, / mgh (/ s) (design; the hips' and ankles' servos already make
                            # the side-to-side parallelogram stable: 2 x (1000 + 300) N m/rad vs the toppling ~ 2.2 x mg / h)
SWAY_TAU_S = 1.0            # sway noise (body option sway: on): white noise low-passed with this time constant (design;
                            # 0.25 s gave a COP mean velocity 3x people's for the same RMS)
SWAY_TORQUE = (1.9, 0.0)    # N m rms (A/P, M/L) of the sway noise torque. A/P CALIBRATED (seed 0) to the COP RMS of Alonso et al.
                            # 2012 (Clinics 67:1433, Table 1; 100 adults 27 y, eyes open, 60 s): 3.8 mm A/P (geometric mean).
                            # M/L: 0 -- the hips' abduction servos (1000 N m/rad at s = 1) make side-to-side sway ~10x
                            # smaller than people's (2.1 mm) at any noise that does not rock the feet (a stated fail)
SWAY_SEED = 0               # the noise sequence (deterministic; the same every episode)

# ---- where the stance is lost -------------------------------------------------------------------------------------------
# Functional base of support, as fractions of foot length from the heel (A/P) and of the half-width (M/L):
# King, Judge & Wolfson 1994 (J Gerontol 49:M258, abstract): the functional base of support is 0.60 +- 0.07 of foot
# length (< 60 y), forward lean 66 % and backward lean 34 % of it; with the quiet-stance COP at 0.445 of foot length
# (Teranishi 2013) that is 0.845 forward and 0.245 backward (derived). Schieppati et al. 1994 (abstract): maximal A/P COP
# displacement ~60 % of foot length. Holbein & Redfern 1997 (abstract): functional limits ~60 % of the distance to the
# base-of-support edges (lateral).
FBOS_FRONT = 0.845
FBOS_BACK = 0.245
FBOS_LAT = 0.60
STEP_HOLD_S = 0.10          # the extrapolated COM outside the functional base this long = a step (design)
LIFT_M = 0.005              # a foot whose sole is this high off the floor ...
LIFT_HOLD_S = 0.10          # ... this long has left it (design)
FALL_DROP_M = 0.15          # the COM this much below its reset height = fallen (design; balance v1 only)

# ---- balance v2 (body option ``balance: v2``, default v1 = everything above, unchanged) --------------------------------
# What v2 changes (balance, squat, hand loads):
#  * monitor: the extrapolated centre of mass of the REQUIRED centre of pressure (the static ZMP of gravity + every
#    external force on the body other than the soles' floor support: hand loads, a hip on a counter, a rig's
#    xfrc_applied) + v / omega0, against the same functional base; a pull with a lean-back is not a 'step_back' (review
#    finding (b)). omega0 from the current COM height.
#  * fall: the COM descends faster than FALL_VZ_MPS, or a floor contact by the trunk, head, upper arms or thighs.
#    No COM-drop rule: a controlled squat / hip hinge is not a fall (review finding (a)).
#  * lean commands: fore-aft = the ankle_plantar targets beyond their start (as v1: lean = -h dtheta), sideways = the
#    hip_abd targets' antisymmetric part (lean = -L_hip (dR - dL) / 2, L_hip the hips' height above the ankles); the
#    controller's reference follows them through a critically damped filter (REF_OMEGA) with the inverted pendulum's
#    feed-forward COP (x_d - a_d / omega0^2): an anticipatory postural adjustment that moves the COP first, no overshoot
#    (review finding (c)). The ankle servos no longer jump with the targets (their setpoint is the low-passed ankle angle).
#  * compensatory postural adjustment (CPA): the sensed external moment (as a COP shift) is fed to the ankles after
#    DELAY_S, so a sustained or sudden hand load is answered by the COP within ~0.1-0.15 s (review finding (d)).
#  * the ankles' passive tissue torque of the internal model follows the current pose (a squat dorsiflexes them).
FALL_VZ_MPS = 1.3           # Bourke, O'Donovan & OLaighin 2008 (Med Eng Phys 30:937, abstract read): a trunk vertical
                            # velocity threshold of -1.3 m/s separated simulated falls from normal ADL with 100 % accuracy
                            # (5 young adults, optical motion capture); Wu 2000 (J Biomech 33:1497, abstract): falls reach
                            # 2-3x the trunk velocities of normal activities incl. floor pick-ups and tub transfers. Here
                            # applied to the COM (derived: the trunk carries ~2/3 of the mass)
FALL_VZ_HOLD_S = 0.03       # ... for this long (design: no single-step spike, 15 physics steps)
VZ_TAU_S = 0.02             # low-pass of the COM's vertical velocity for that test (design)
FALL_LINKS = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "RightShoulder", "LeftShoulder",
              "RightArm", "LeftArm", "RightLeg", "LeftLeg")   # a floor contact by any of these = on the ground: a
                            # fall ("an unexpected event in which the participant comes to rest on the ground, floor or
                            # lower level": Lamb et al. 2005, J Am Geriatr Soc 53:1618, ProFaNE). Knees (Shin), forearms
                            # and hands may touch the floor (kneeling, a hand on the floor while reaching)
REF_OMEGA = 5.0             # rad/s: the lean reference's critically damped filter (design: 95 % of a step in 0.95 s)
K_ML_LEAN = 0.65            # CALIBRATED (balance_rigs.py lean): the COM's sideways shift per unit of the geometric
                            # L_hip x (dR - dL) / 2 when the ankle_inv targets move with the hip_abd ones (the helper
                            # skills.standing.lean_targets does): 0.55-0.8 measured over +-1..4 deg (the ankle_inv and
                            # hip_abd servos share the frontal-plane load); the reference then matches the posture
ANKLE_FF_MARGIN = math.radians(3.0)   # ankle_ff: the commanded-posture ankle angle stays this far inside the joint's range
                            # (design; = skills.standing.LOW_LIMIT_MARGIN_DEG)
REF_FREEZE_MPS = 0.002      # the integral is frozen while the reference moves faster than this (design: no wind-up,
                            # hence no overshoot, during a commanded lean)
CPA_GAIN = 1.0              # the sensed external moment's share fed forward to the ankles (design: the internal model
                            # cancels the load it feels; latency DELAY_S, cf. automatic postural responses 73-110 ms,
                            # Horak & Nashner 1986)
CPA_ML_GAIN = 1.0           # ... to the hip pair (M/L; chosen from balance_rigs.py: 0 / 0.5 lost a 30 N sideways pull at
                            # a 1.0 m grip, 1.0 held it; -0.5 / -1 worse)
EFFERENCE = True            # efference copy of the commanded posture (a Smith predictor on the COM): the controller adds
                            # to its delayed COM sample how far the commanded posture's COM has moved since, so a
                            # self-generated trunk bend or arm raise is answered without the sensory delay: the
                            # anticipatory postural adjustment of voluntary movement (Massion 1992, Prog Neurobiol
                            # 38:35; Alexandrov, Frolov & Massion 1998, Exp Brain Res 118:210: hips, knees and ankles
                            # move with a trunk bend so that the COM stays over the feet) (design)
EFF_GAIN = 1.0              # its weight (design)
SENSE_EVERY_S = 0.01        # the xfrc / passive-torque refresh period of the controller (design; contacts per tick)


class Balance:
    """The standing body's postural controller and stance monitor for one model (body.Actuation owns it).

    Every physics step (``apply``, between mj_step1 and mj_step2): the delayed PID above, written into the leg
    actuators' bias (biasprm[:, 0]); under impedance v4 added to the internal model's torque that Actuation.apply_v4
    wrote there. State (delay line, integrators, activation filter, monitor timers) belongs to one MjData: a new MjData
    (a settle, a planning copy stepped with this model) resets it from that data's current pose; env.Env.reset resets it
    explicitly and its snapshots save / restore it (``get_state`` / ``set_state``)."""

    LOST_NAMES = ("", "step_forward", "step_back", "step_side", "foot_lifted", "fell")

    def __init__(self, model, act=None, params: np.ndarray | None = None):
        import mujoco
        self.m = model
        p = np.asarray(params if params is not None else [], float)
        self.sway_on = bool(p[0]) if len(p) > 0 else False
        self.seed = int(p[1]) if len(p) > 1 else 0
        self.sway_rms = (float(p[2]), float(p[3])) if len(p) > 3 else SWAY_TORQUE
        self.dt = float(model.opt.timestep)
        self.n = max(1, int(round(DELAY_S / self.dt)))
        self.hips = model.body("Hips").id
        nm = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        self.a_ank = np.array([nm("R_ankle_plantar"), nm("L_ankle_plantar")])
        self.a_hip = np.array([nm("R_hip_abd"), nm("L_hip_abd")])
        self.j_ank = np.array([model.joint("R_ankle_plantar").id, model.joint("L_ankle_plantar").id])
        self.idx = np.r_[self.a_ank, self.a_hip]
        self.base = np.zeros(4)              # the bias the leg actuators had before balance (v3: 0)
        self.act = act
        # the soles: every collider of the feet / toes (capsules), for the support polygon and the lift check
        self.sole = {}
        for side in ("Right", "Left"):
            gs = []
            for bn in (f"{side}Foot", f"{side}ToeBase"):
                b = model.body(bn).id
                gs += [g for g in range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b])
                       if (model.geom_contype[g] or model.geom_conaffinity[g])
                       and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE]
            self.sole[side] = np.array(gs, int)
        self.noise = None
        self.data = None
        self.lost, self.lost_t, self.lost_info = 0, -1.0, {}
        self.version = int(p[4]) if len(p) > 4 else 1        # balance v2: the numeric's 5th field
        if self.version >= 2:
            self._init_v2(model)

    def _init_v2(self, model) -> None:
        """balance v2: geom classes for the external-load sensing and the fall test."""
        import mujoco
        m = model
        root = m.body_rootid
        self.is_body_b = np.array([root[b] == self.hips for b in range(m.nbody)])
        self.is_body_g = self.is_body_b[m.geom_bodyid]
        self.is_world_g = m.geom_bodyid == 0
        self.is_floor_g = self.is_world_g & (m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        self.is_sole_g = np.zeros(m.ngeom, bool)
        for gs in self.sole.values():
            self.is_sole_g[gs] = True
        fall_b = [m.body(n).id for n in FALL_LINKS if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0]
        self.is_fall_g = np.isin(m.geom_bodyid, fall_b) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
        self.body_ids = np.flatnonzero(self.is_body_b)
        self.j_hip = np.array([model.joint("R_hip_abd").id, model.joint("L_hip_abd").id])
        self.k_every = max(1, int(round(SENSE_EVERY_S / self.dt)))
        # efference copy: the body's hinge actuators -> their joints (ankles and toes excluded: balance owns them)
        self.kd = mujoco.MjData(model)
        ac, qa = [], []
        for a in range(model.nu):
            if model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
                continue
            j = int(model.actuator_trnid[a, 0])
            if not self.is_body_b[model.jnt_bodyid[j]] or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
                continue
            n = model.joint(j).name
            if "ankle" in n or "toe" in n:
                continue
            ac.append(a)
            qa.append(int(model.jnt_qposadr[j]))
        self.eff_act, self.eff_qadr = np.array(ac, int), np.array(qa, int)
        self.foot_b = (model.body("RightFoot").id, model.body("LeftFoot").id)
        # ankle_ff (body option, balance v2 only): see _ankle_ff
        self.ankle_ff = self.version >= 2 and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "hgb_ankle_ff") >= 0
        self.q_ank = np.array([int(model.jnt_qposadr[j]) for j in self.j_ank])
        self.ank_rng = (float(model.jnt_range[self.j_ank, 0].max()), float(model.jnt_range[self.j_ank, 1].min()))

    # ---- noise (sway on) ----------------------------------------------------------------------------------------------
    def _noise(self, step: int) -> np.ndarray:
        if not self.sway_on:
            return np.zeros(2)
        if self.noise is None:                   # 2^16 steps (131 s at 2 ms), deterministic from the seed
            rng = np.random.default_rng(self.seed + 7919)
            w = rng.standard_normal((1 << 16, 2))
            a = 1.0 - math.exp(-self.dt / SWAY_TAU_S)
            y = np.zeros_like(w)
            s = np.zeros(2)
            for k in range(len(w)):              # first-order low-pass, scaled to unit variance
                s = s + a * (w[k] - s)
                y[k] = s
            y /= y[2000:].std(0)
            self.noise = y * np.asarray(self.sway_rms, float)
        return self.noise[step % len(self.noise)]

    # ---- geometry -----------------------------------------------------------------------------------------------------
    def sole_points(self, data, side: str) -> np.ndarray:
        """(k, 3) the bottom points of a foot's capsule ends (world)."""
        m = self.m
        out = []
        for g in self.sole[side]:
            R = data.geom_xmat[g].reshape(3, 3)
            p, h, r = data.geom_xpos[g], m.geom_size[g, 1], m.geom_size[g, 0]
            out.append(p + R[:, 2] * h - (0, 0, r))
            out.append(p - R[:, 2] * h - (0, 0, r))
        return np.array(out)

    def fbos(self, data) -> np.ndarray:
        """The functional base of support as an (ap_lo, ap_hi, ml_lo, ml_hi) box in the stance frame, relative to the
        ankle midpoint: A/P from the feet's length (heel back to toe tip along forward), M/L from the soles' extent."""
        P = np.vstack([self.sole_points(data, "Right"), self.sole_points(data, "Left")])[:, :2] - self.anchor[:2]
        ap = P @ self.fwd[:2]
        ml = P @ self.rgt[:2]
        L0, L1 = ap.min() - self.heel_extra, ap.max() + self.toe_extra
        fl = L1 - L0
        half = 0.5 * (ml.max() - ml.min())
        mid = 0.5 * (ml.max() + ml.min())
        return np.array([L0 + FBOS_BACK * fl, L0 + FBOS_FRONT * fl, mid - FBOS_LAT * half, mid + FBOS_LAT * half])

    # ---- state ------------------------------------------------------------------------------------------------------------
    def reset(self, model, data) -> None:
        import mujoco
        self.data = data
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        c = data.subtree_com[self.hips].copy()
        self.anchor = 0.5 * (data.xanchor[self.j_ank[0]] + data.xanchor[self.j_ank[1]])
        R = data.xmat[self.hips].reshape(3, 3)
        f = R @ np.array([0.0, -1.0, 0.0])            # native frame: the subject faces -y
        f[2] = 0.0
        self.fwd = f / np.linalg.norm(f)
        self.rgt = np.cross(self.fwd, [0.0, 0.0, 1.0])
        self.mass = float(model.body_subtreemass[self.hips])
        self.h = float(c[2] - self.anchor[2])
        self.ref = c.copy()
        self.z0 = float(c[2])
        self.ank_t0 = float(np.mean(data.ctrl[self.a_ank]))
        # the colliders' sole spans the heel's and the toes' contact points; the skin reaches further (heel pad, toe
        # tips): FOOT_* add it so the functional base is measured on the foot's length (see calibration note)
        self.heel_extra, self.toe_extra = self.FOOT_EXTRA
        self.buf = np.tile(np.r_[c, 0.0, 0.0, 0.0], (self.n, 1))
        self.k = 0
        self.prev = c.copy()
        self.integ = np.zeros(2)
        # the internal model's hold: gravity about the ankles minus the ankles' own passive tissue torque at this pose
        # (limits v3's end-range terms: ~7 N m per ankle at quiet stance's ~5 deg of dorsiflexion), as impedance v4's
        # internal model holds the trunk and arms (gravity - passive). Without it the body was pushed back ~30 mm and the
        # integral took ~10 s to unwind it.
        from .joint_limits import passive as _passive
        pl = _passive(model)
        dof = model.jnt_dofadr[self.j_ank]
        self.tp0 = float(pl.torque(data.qpos)[dof].sum()) if pl.ok else 0.0
        # the activation starts at the torque that holds this pose (the person was standing before t = 0)
        self.out = np.array([self.mass * G * float((self.ref - self.anchor) @ self.fwd) - self.tp0, 0.0])
        self.t_out = 0.0        # time the extrapolated COM has been outside the functional base
        self.t_lift = np.zeros(2)
        self.lost, self.lost_t, self.lost_info = 0, -1.0, {}
        self.dy = np.asarray(data.actuator_length[self.a_ank] - data.ctrl[self.a_ank], float)   # servo setpoint drift
        self.box = self.fbos(data)
        self.last = {}
        # intrinsic (servo) stiffness / damping of the two ankles at the current stiffness channel, for the neural part
        self._gains()
        if self.version >= 2:
            self._reset_v2(model, data)

    def _reset_v2(self, model, data) -> None:
        r = self.ref - self.anchor
        self.r0 = np.array([float(r @ self.fwd), float(r @ self.rgt)])
        self.xd, self.vd, self.ad = self.r0.copy(), np.zeros(2), np.zeros(2)
        self.buf2 = np.tile(np.r_[self.xd, self.vd, 0.0, 0.0], (self.n, 1))
        self.abd_t0 = np.asarray(data.ctrl[self.a_hip], float).copy()
        self.L_hip = float(0.5 * (data.xanchor[self.j_hip[0]][2] + data.xanchor[self.j_hip[1]][2]) - self.anchor[2])
        self.th_bar = np.asarray(data.actuator_length[self.a_ank], float).copy()   # the ankle servos' setpoint
        if self.ankle_ff:
            self.th_ank0, self.th_y = self.th_bar.copy(), np.zeros(2)
            self.th_sol = float(self.th_bar.mean())
            self._ankle_ff(model, data, first=True)
        self.tp = self.tp0
        self.vz = 0.0
        self.t_fast = 0.0
        self.i_step = 0
        self.Fc, self.Mc = np.zeros(3), np.zeros(3)          # contacts: external force / moment about the origin
        self.Fx, self.Mx = np.zeros(3), np.zeros(3)          # rigs: xfrc_applied on the body
        self.z_floor = float(min(self.sole_points(data, s)[:, 2].min() for s in ("Right", "Left")))
        self.ext = np.zeros(2)                                # COP shift the external load needs (ap, ml)
        self.preq = self.r0.copy()
        self.lean = np.zeros(2)
        self.fall_link = ""
        self.sense_external(model, data)
        self._xfrc(model, data)
        self._preq(data.subtree_com[self.hips])
        self.xpost = self._posture_com(model, data) if EFFERENCE else np.zeros(2)
        self.buf3 = np.tile(self.xpost, (self.n, 1))

    FOOT_EXTRA = (0.024, 0.007)  # m: skin beyond the colliders' sole ends at the heel (heel pad radius) and the toe tips

    def _gains(self) -> None:
        m = self.m
        kp = -m.actuator_biasprm[self.a_ank, 1]
        kv = -m.actuator_biasprm[self.a_ank, 2]
        mgh_ = self.mass * G * self.h
        self.k_int = float(kp.sum())
        self.d_int = float(kv.sum())
        self.kp_n = TOTAL_KP * mgh_                               # N m / rad of lean (the servos yield: YIELD_TAU_S)
        self.kd_n = max(0.0, TOTAL_KD * mgh_ - self.d_int)
        self.ki_n = KI * mgh_
        self.kp_ml, self.kd_ml, self.ki_ml = KP_ML * mgh_, KD_ML * mgh_, KI_ML * mgh_
        self._gain_key = (self.k_int, self.d_int)

    def get_state(self) -> np.ndarray:
        if self.data is None:
            return np.zeros(0)
        v1 = np.r_[self.ref, self.anchor, self.fwd, self.z0, self.ank_t0, self.k, self.prev, self.integ, self.out,
                   self.t_out, self.t_lift, self.lost, self.lost_t, self.dy, self.tp0, self.buf.ravel()]
        if self.version < 2:
            return v1
        return np.r_[v1, self.xd, self.vd, self.ad, self.abd_t0, self.L_hip, self.th_bar, self.tp, self.vz, self.t_fast,
                     self.i_step, self.Fc, self.Mc, self.Fx, self.Mx, self.z_floor, self.ext, self.preq, self.lean,
                     self.buf2.ravel(), self.xpost, self.buf3.ravel(),
                     *(([self.th_ank0, self.th_y, [self.th_sol, self.th_sol0]]) if self.ankle_ff else ())]

    def set_state(self, state, model, data) -> None:
        """Inverse of get_state for `data` (env snapshots). Reads data, never writes it (the snapshot's derived
        quantities stay as restored)."""
        s = np.asarray(state, float)
        if not len(s):
            return
        self.data = data
        self.mass = float(model.body_subtreemass[self.hips])
        self.heel_extra, self.toe_extra = self.FOOT_EXTRA
        self.ref, self.anchor, self.fwd = s[0:3].copy(), s[3:6].copy(), s[6:9].copy()
        self.rgt = np.cross(self.fwd, [0.0, 0.0, 1.0])
        self.z0, self.ank_t0, self.k = float(s[9]), float(s[10]), int(s[11])
        self.prev, self.integ, self.out = s[12:15].copy(), s[15:17].copy(), s[17:19].copy()
        self.t_out, self.t_lift = float(s[19]), s[20:22].copy()
        self.lost, self.lost_t = int(s[22]), float(s[23])
        self.lost_info = {"kind": self.LOST_NAMES[self.lost], "t": self.lost_t} if self.lost else {}
        self.last = {}
        self.dy = s[24:26].copy()
        self.tp0 = float(s[26])
        self.buf = s[27:27 + 6 * self.n].reshape(self.n, 6).copy()
        self.h = float(self.ref[2] - self.anchor[2])
        self.box = self.fbos(data)
        self._gains()
        if self.version >= 2:
            q = s[27 + 6 * self.n:]
            r = self.ref - self.anchor
            self.r0 = np.array([float(r @ self.fwd), float(r @ self.rgt)])
            self.xd, self.vd, self.ad, self.abd_t0 = q[0:2].copy(), q[2:4].copy(), q[4:6].copy(), q[6:8].copy()
            self.L_hip, self.th_bar = float(q[8]), q[9:11].copy()
            self.tp, self.vz, self.t_fast, self.i_step = float(q[11]), float(q[12]), float(q[13]), int(q[14])
            self.Fc, self.Mc, self.Fx, self.Mx = q[15:18].copy(), q[18:21].copy(), q[21:24].copy(), q[24:27].copy()
            self.z_floor, self.ext, self.preq, self.lean = float(q[27]), q[28:30].copy(), q[30:32].copy(), q[32:34].copy()
            self.buf2 = q[34:34 + 6 * self.n].reshape(self.n, 6).copy()
            o = 34 + 6 * self.n
            self.xpost = q[o:o + 2].copy()
            self.buf3 = q[o + 2:o + 2 + 2 * self.n].reshape(self.n, 2).copy()
            if self.ankle_ff:
                o += 2 + 2 * self.n
                self.th_ank0, self.th_y = q[o:o + 2].copy(), q[o + 2:o + 4].copy()
                self.th_sol, self.th_sol0 = float(q[o + 4]), float(q[o + 5])
            self.fall_link = ""

    # ---- every physics step -------------------------------------------------------------------------------------------
    def apply(self, model, data, base_bias: np.ndarray | None = None) -> None:
        if self.data is not data:
            self.reset(model, data)
        if self.version >= 2:
            return self._apply_v2(model, data, base_bias)
        kp = -model.actuator_biasprm[self.a_ank, 1]
        kv = -model.actuator_biasprm[self.a_ank, 2]
        if (float(kp.sum()), float(kv.sum())) != self._gain_key:     # the legs' stiffness channel changed
            self._gains()
        dt = self.dt
        c = data.subtree_com[self.hips].copy()
        v = (c - self.prev) / dt
        self.prev = c
        old = self.buf[self.k].copy()
        self.buf[self.k] = np.r_[c, v]
        self.k = (self.k + 1) % self.n
        ch, vh = old[:3] - self.anchor, old[3:]
        h = self.h
        lean = -(float(np.mean(data.ctrl[self.a_ank])) - self.ank_t0) * h      # dorsiflexion target -> lean forward
        r_ap = float((self.ref - self.anchor) @ self.fwd) + lean
        r_ml = float((self.ref - self.anchor) @ self.rgt)
        x_ap, x_ml = float(ch @ self.fwd), float(ch @ self.rgt)
        v_ap, v_ml = float(vh @ self.fwd), float(vh @ self.rgt)
        e_ap, e_ml = x_ap - r_ap, x_ml - r_ml
        self.integ += dt * np.array([e_ap, e_ml])
        lim = np.array([KI_TORQUE_CAP / max(self.ki_n / h, 1e-9), KI_TORQUE_CAP / max(self.ki_ml / h, 1e-9)])
        self.integ = np.clip(self.integ, -lim, lim)
        mg = self.mass * G
        nz = self._noise(int(round(data.time / dt)))
        t_ap = mg * r_ap - self.tp0 + (self.kp_n * e_ap + self.kd_n * v_ap + self.ki_n * self.integ[0]) / h + nz[0]
        t_ml = (self.kp_ml * e_ml + self.kd_ml * v_ml + self.ki_ml * self.integ[1]) / h + nz[1]
        a = 1.0 - math.exp(-dt / ACT_TAU_S)
        self.out += a * (np.array([t_ap, t_ml]) - self.out)
        # the ankle servos' setpoint yields toward the ankle's angle (kp x drift added to their bias)
        self.dy += (dt / YIELD_TAU_S) * (np.asarray(data.actuator_length[self.a_ank] - data.ctrl[self.a_ank]) - self.dy)
        b = np.zeros(4) if base_bias is None else np.asarray(base_bias, float)
        model.actuator_biasprm[self.idx, 0] = b + np.array([0.5 * self.out[0] + kp[0] * self.dy[0],
                                                            0.5 * self.out[0] + kp[1] * self.dy[1],
                                                            0.5 * self.out[1], -0.5 * self.out[1]])
        self._monitor(model, data, c, v)

    def _monitor(self, model, data, c, v) -> None:
        if self.lost:
            return
        dt = self.dt
        w0 = math.sqrt(G / max(self.h, 0.3))
        x = (c - self.anchor)[:2] + v[:2] / w0
        xap, xml = float(x @ self.fwd[:2]), float(x @ self.rgt[:2])
        lo_ap, hi_ap, lo_ml, hi_ml = self.box
        out = max(xap - hi_ap, lo_ap - xap, xml - hi_ml, lo_ml - xml)
        self.t_out = self.t_out + dt if out > 0 else 0.0
        for i, side in enumerate(("Right", "Left")):
            zmin = float(self.sole_points(data, side)[:, 2].min())
            self.t_lift[i] = self.t_lift[i] + dt if zmin > LIFT_M else 0.0
        self.last = {"xcom_ap": xap, "xcom_ml": xml, "margin": -out}
        kind = 0
        if c[2] < self.z0 - FALL_DROP_M:
            kind = 5
        elif (self.t_lift >= LIFT_HOLD_S).any():
            kind = 4
        elif self.t_out >= STEP_HOLD_S:
            kind = 1 if xap > hi_ap else 2 if xap < lo_ap else 3
        if kind:
            self.lost, self.lost_t = kind, float(data.time)
            self.lost_info = {"kind": self.LOST_NAMES[kind], "t": float(data.time), "xcom_ap_mm": 1000 * xap,
                              "xcom_ml_mm": 1000 * xml, "fbos_mm": [round(1000 * b, 1) for b in self.box]}

    # ---- balance v2 ------------------------------------------------------------------------------------------------------
    def sense_external(self, model, data) -> None:
        """The external force / moment (about the world origin) of every contact on the body except the soles on the
        floor (hands on handles, a hip against a counter, a knee on the floor ...). Contact forces are only valid after
        mj_step2, so this runs once per control tick from extra() (env._obs) and at reset; the controller and monitor use
        the latest value (<= one tick old; the controller adds DELAY_S on top). The body's own sense of the load it
        carries or pushes (hand and foot receptors), not simulator state handed to a policy."""
        import mujoco
        F, M = np.zeros(3), np.zeros(3)
        f6 = np.zeros(6)
        n = data.ncon
        if n:
            g1, g2 = np.asarray(data.contact.geom1[:n]), np.asarray(data.contact.geom2[:n])
            ok = (g1 >= 0) & (g2 >= 0)                 # flex (cloth) contacts carry geom -1: not counted here
            g1, g2 = np.where(ok, g1, 0), np.where(ok, g2, 0)
            b1, b2 = self.is_body_g[g1] & ok, self.is_body_g[g2] & ok
            one = b1 != b2
            sole_floor = ok & ((self.is_sole_g[g1] & self.is_world_g[g2]) | (self.is_sole_g[g2] & self.is_world_g[g1]))
            for i in np.flatnonzero(one & ~sole_floor):
                con = data.contact[i]
                mujoco.mj_contactForce(model, data, int(i), f6)
                R = con.frame.reshape(3, 3)
                f = R.T @ f6[:3]                       # world: the force geom1 exerts on geom2
                t = R.T @ f6[3:]
                sg = 1.0 if b2[i] else -1.0            # the force ON the body's geom
                F += sg * f
                M += sg * (np.cross(con.pos, f) + t)
        self.Fc, self.Mc = F, M

    def _xfrc(self, model, data) -> None:
        """Rig forces (xfrc_applied on the body's links, at their centres of mass): validation rigs only."""
        X = data.xfrc_applied[self.body_ids]
        nz = np.flatnonzero(np.abs(X).sum(1) > 0)
        F, M = np.zeros(3), np.zeros(3)
        for i in nz:
            b = self.body_ids[i]
            F += X[i, :3]
            M += np.cross(data.xipos[b], X[i, :3]) + X[i, 3:]
        self.Fx, self.Mx = F, M

    def _preq(self, c) -> None:
        """Required COP: the point on the floor about which gravity + the external forces have no horizontal moment
        (their static ZMP). Without external forces = the COM's ground projection."""
        mg = self.mass * G
        W = np.array([0.0, 0.0, -mg]) + self.Fc + self.Fx
        Mo = np.cross(c, [0.0, 0.0, -mg]) + self.Mc + self.Mx
        zf = self.z_floor
        if W[2] > -0.2 * mg:                                    # (an upward load of > 80 % body weight: undefined)
            p = np.array(c[:2], float)
        else:
            p = np.array([(zf * W[0] - Mo[1]) / W[2], (Mo[0] + zf * W[1]) / W[2]])
        d = p - self.anchor[:2]
        self.preq = np.array([float(d @ self.fwd[:2]), float(d @ self.rgt[:2])])
        dc = (np.asarray(c[:2], float) - self.anchor[:2])
        self.ext = self.preq - np.array([float(dc @ self.fwd[:2]), float(dc @ self.rgt[:2])])

    def _posture_com(self, model, data) -> np.ndarray:
        """Efference copy: the COM (A/P, M/L from the ankle midpoint) of the COMMANDED posture (the body's hinge targets;
        ankles and toes as measured) with the feet where they are: one forward-kinematics pass on a private MjData, then
        the rigid transform that puts the commanded feet back on the measured ones (mean of the two feet)."""
        import mujoco
        from scipy.spatial.transform import Rotation
        kd = self.kd
        kd.qpos[:] = data.qpos
        kd.qpos[self.eff_qadr] = data.ctrl[self.eff_act]
        mujoco.mj_kinematics(model, kd)
        mujoco.mj_comPos(model, kd)
        rv, tr = [], []
        for b in self.foot_b:
            Rm, Rc = data.xmat[b].reshape(3, 3), kd.xmat[b].reshape(3, 3)
            Rcorr = Rm @ Rc.T
            rv.append(Rotation.from_matrix(Rcorr).as_rotvec())
            tr.append((Rcorr, data.xpos[b] - Rcorr @ kd.xpos[b]))
        R = Rotation.from_rotvec(np.mean(rv, 0)).as_matrix()
        t = np.mean([data.xpos[b] - R @ kd.xpos[b] for b in self.foot_b], 0)
        c = R @ kd.subtree_com[self.hips] + t - self.anchor
        return np.array([float(c @ self.fwd), float(c @ self.rgt)])

    def _ankle_ff(self, model, data, first: bool = False) -> None:
        """ankle_ff: the ankle angle (both sides alike) at which the COMMANDED posture, feet where they are, has its COM
        on the balance reference self.xd: two Newton steps per sensing tick on the private MjData (dCOM / dankle = -the
        COM's height above the ankles). th_ff carries its CHANGE since reset, added to the ankle measured then; the
        servos' setpoint is th_ff + the yield state (apply). A voluntary knee bend then takes the ankles with it
        (dorsiflexion in a squat) instead of dragging on the servos' short-range stiffness, which threw the COM back
        (stance lost backward at knee 17-24 deg)."""
        import mujoco
        kd, a = self.kd, self.th_sol
        hz = max(float(data.subtree_com[self.hips][2] - self.anchor[2]), 0.3)
        for _ in range(2):
            kd.qpos[:] = data.qpos
            kd.qpos[self.eff_qadr] = data.ctrl[self.eff_act]
            kd.qpos[self.q_ank] = a
            mujoco.mj_kinematics(model, kd)
            mujoco.mj_comPos(model, kd)
            b = self.foot_b[0]
            R = data.xmat[b].reshape(3, 3) @ kd.xmat[b].reshape(3, 3).T
            c = R @ (kd.subtree_com[self.hips] - kd.xpos[b]) + data.xpos[b] - self.anchor
            a = float(np.clip(a + (float(c @ self.fwd) - self.xd[0]) / hz, self.ank_rng[0] + ANKLE_FF_MARGIN,
                              self.ank_rng[1] - ANKLE_FF_MARGIN))
        if first:
            self.th_sol0 = a
        self.th_sol = a

    def _apply_v2(self, model, data, base_bias) -> None:
        kp = -model.actuator_biasprm[self.a_ank, 1]
        kv = -model.actuator_biasprm[self.a_ank, 2]
        if (float(kp.sum()), float(kv.sum())) != self._gain_key:
            self._gains()
        dt = self.dt
        c = data.subtree_com[self.hips].copy()
        v = (c - self.prev) / dt
        self.prev = c
        self.i_step += 1
        if self.i_step % self.k_every == 0:            # rig forces and the ankles' passive torque at this pose
            self._xfrc(model, data)
            from .joint_limits import passive as _passive
            pl = _passive(model)
            if pl.ok:
                self.tp = float(pl.torque(data.qpos)[model.jnt_dofadr[self.j_ank]].sum())
            if EFFERENCE:
                self.xpost = self._posture_com(model, data)
            if self.ankle_ff:
                self._ankle_ff(model, data)
        h0 = self.h
        # the policy's lean commands -> the reference, through a critically damped filter (+ its acceleration)
        lean_ap = -(float(np.mean(data.ctrl[self.a_ank])) - self.ank_t0) * h0
        d_abd = np.asarray(data.ctrl[self.a_hip], float) - self.abd_t0
        lean_ml = -K_ML_LEAN * self.L_hip * 0.5 * float(d_abd[0] - d_abd[1])
        self.lean = np.array([lean_ap, lean_ml])
        w = REF_OMEGA
        self.ad = w * w * (self.r0 + self.lean - self.xd) - 2.0 * w * self.vd
        self.vd = self.vd + dt * self.ad
        self.xd = self.xd + dt * self.vd
        self._preq(c)
        # delay line: the measured COM and the desired one at the same (delayed) time, and the sensed external load
        old, old2, old3 = self.buf[self.k].copy(), self.buf2[self.k].copy(), self.buf3[self.k].copy()
        self.buf[self.k] = np.r_[c, v]
        self.buf2[self.k] = np.r_[self.xd, self.vd, self.ext]
        self.buf3[self.k] = self.xpost
        self.k = (self.k + 1) % self.n
        ch, vh = old[:3] - self.anchor, old[3:]
        x = np.array([float(ch @ self.fwd), float(ch @ self.rgt)])
        vv = np.array([float(vh @ self.fwd), float(vh @ self.rgt)])
        x = x + EFF_GAIN * (self.xpost - old3)        # + what the commanded posture has moved since (efference copy)
        e = x - old2[0:2]
        ev = vv - old2[2:4]
        self.integ += dt * e * (np.abs(old2[2:4]) < REF_FREEZE_MPS)   # no integration while the reference moves
        lim = np.array([KI_TORQUE_CAP / max(self.ki_n / h0, 1e-9), KI_TORQUE_CAP / max(self.ki_ml / h0, 1e-9)])
        self.integ = np.clip(self.integ, -lim, lim)
        mg = self.mass * G
        hz = max(float(c[2] - self.anchor[2]), 0.3)
        p_ff = self.xd[0] - self.ad[0] * hz / G                 # inverted pendulum: the COP that makes x_d's acceleration
        nz = self._noise(int(round(data.time / dt)))
        t_ap = (mg * p_ff - self.tp + (self.kp_n * e[0] + self.kd_n * ev[0] + self.ki_n * self.integ[0]) / h0
                + CPA_GAIN * mg * old2[4] + nz[0])
        t_ml = (self.kp_ml * e[1] + self.kd_ml * ev[1] + self.ki_ml * self.integ[1]) / h0 + CPA_ML_GAIN * mg * old2[5] \
            + nz[1]
        a = 1.0 - math.exp(-dt / ACT_TAU_S)
        self.out += a * (np.array([t_ap, t_ml]) - self.out)
        # the ankle servos: short-range stiffness about the low-passed ankle angle (they do not jump with the targets)
        L = np.asarray(data.actuator_length[self.a_ank], float)
        if self.ankle_ff:      # setpoint = the commanded posture's ankle angle + the yield toward the measured one
            ff = self.th_ank0 + (self.th_sol - self.th_sol0)
            self.th_y += (dt / YIELD_TAU_S) * (L - ff - self.th_y)
            self.th_bar = ff + self.th_y
        else:
            self.th_bar += (dt / YIELD_TAU_S) * (L - self.th_bar)
        u = np.asarray(data.ctrl[self.a_ank], float)
        b = np.zeros(4) if base_bias is None else np.asarray(base_bias, float)
        model.actuator_biasprm[self.idx, 0] = b + np.array([0.5 * self.out[0] + kp[0] * (self.th_bar[0] - u[0]),
                                                            0.5 * self.out[0] + kp[1] * (self.th_bar[1] - u[1]),
                                                            0.5 * self.out[1], -0.5 * self.out[1]])
        self._monitor_v2(model, data, c, v)

    def _monitor_v2(self, model, data, c, v) -> None:
        dt = self.dt
        self.vz += (1.0 - math.exp(-dt / VZ_TAU_S)) * (float(v[2]) - self.vz)
        if self.lost:
            return
        hz = max(float(c[2] - self.anchor[2]), 0.3)
        w0 = math.sqrt(G / hz)
        vh = v[:2]
        xap = float(self.preq[0] + (vh @ self.fwd[:2]) / w0)
        xml = float(self.preq[1] + (vh @ self.rgt[:2]) / w0)
        lo_ap, hi_ap, lo_ml, hi_ml = self.box
        out = max(xap - hi_ap, lo_ap - xap, xml - hi_ml, lo_ml - xml)
        self.t_out = self.t_out + dt if out > 0 else 0.0
        for i, side in enumerate(("Right", "Left")):
            zmin = float(self.sole_points(data, side)[:, 2].min())
            self.t_lift[i] = self.t_lift[i] + dt if zmin > LIFT_M else 0.0
        self.t_fast = self.t_fast + dt if self.vz < -FALL_VZ_MPS else 0.0
        on_floor = ""
        n = data.ncon
        if n:
            g1, g2 = np.asarray(data.contact.geom1[:n]), np.asarray(data.contact.geom2[:n])
            ok = (g1 >= 0) & (g2 >= 0)
            g1, g2 = np.where(ok, g1, 0), np.where(ok, g2, 0)
            hit = ok & ((self.is_fall_g[g1] & self.is_floor_g[g2]) | (self.is_fall_g[g2] & self.is_floor_g[g1]))
            if hit.any():
                i = int(np.flatnonzero(hit)[0])
                g = int(g1[i] if self.is_fall_g[g1[i]] else g2[i])
                on_floor = model.body(int(model.geom_bodyid[g])).name
        self.last = {"xcom_ap": xap, "xcom_ml": xml, "margin": -out}
        kind = 0
        if self.t_fast >= FALL_VZ_HOLD_S or on_floor:
            kind = 5
        elif (self.t_lift >= LIFT_HOLD_S).any():
            kind = 4
        elif self.t_out >= STEP_HOLD_S:
            kind = 1 if xap > hi_ap else 2 if xap < lo_ap else 3
        if kind:
            self.lost, self.lost_t = kind, float(data.time)
            self.lost_info = {"kind": self.LOST_NAMES[kind], "t": float(data.time), "xcom_ap_mm": 1000 * xap,
                              "xcom_ml_mm": 1000 * xml, "fbos_mm": [round(1000 * b, 1) for b in self.box],
                              "vz_mps": round(self.vz, 3), "floor_contact": on_floor, "balance": "v2"}


def cop_and_loads(model, data, balance: Balance | None = None) -> dict:
    """Floor contacts of the feet: centre of pressure (world xy), vertical load per foot (N), total."""
    import mujoco
    f6 = np.zeros(6)
    tot, M = 0.0, np.zeros(2)
    per = {"Right": 0.0, "Left": 0.0}
    sole = {} if balance is None else {int(g): s for s, gs in balance.sole.items() for g in gs}
    for i in range(data.ncon):
        con = data.contact[i]
        b1, b2 = model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]
        if b1 != 0 and b2 != 0:
            continue
        g = con.geom2 if b1 == 0 else con.geom1
        side = sole.get(int(g))
        if side is None:
            continue
        mujoco.mj_contactForce(model, data, i, f6)
        fz = abs(f6[0] * con.frame[2])          # normal force times the normal's vertical component
        per[side] += fz
        tot += fz
        M += fz * con.pos[:2]
    cop = M / tot if tot > 1e-9 else np.full(2, np.nan)
    return {"cop": cop, "load_R": per["Right"], "load_L": per["Left"], "load": tot}


def extra(model, data, balance: Balance) -> dict:
    """obs["extra"] entries of the standing body (flat arrays; logged as extra/stance_*)."""
    cl = cop_and_loads(model, data, balance)
    c = data.subtree_com[balance.hips]
    a = balance.anchor
    rel = lambda p: np.array([float((p[:2] - a[:2]) @ balance.fwd[:2]), float((p[:2] - a[:2]) @ balance.rgt[:2])])
    last = balance.last or {}
    f = lambda v: [float(x) for x in np.asarray(v, float).ravel()]      # JSON-safe (env snapshots keep obs extra)
    return {"stance_com": f(rel(c)),                                 # A/P, M/L from the ankle midpoint (m)
            "stance_xcom": f([last.get("xcom_ap", np.nan), last.get("xcom_ml", np.nan)]),
            "stance_cop": f(rel(cl["cop"]) if np.isfinite(cl["cop"]).all() else [np.nan, np.nan]),
            "stance_fbos": f(balance.box),                           # functional base (ap_lo, ap_hi, ml_lo, ml_hi)
            "stance_margin": float(last.get("margin", np.nan)),      # m inside the functional base (< 0: outside)
            "stance_loads": f([cl["load_R"], cl["load_L"]]),         # N, vertical
            "stance_torque": f(balance.out),                         # N m: balance torque (ankles A/P, hip pair M/L)
            "stance_lost": int(balance.lost),                        # 0 standing, else Balance.LOST_NAMES index
            **(_extra_v2(model, data, balance) if balance.version >= 2 else {})}


def _extra_v2(model, data, balance: Balance) -> dict:
    """balance v2's extra channels (and the once-per-tick sensing of external contact forces; see sense_external).
    Under v2 stance_xcom / stance_margin are the monitor's: the required COP + v / omega0."""
    balance.sense_external(model, data)
    balance._preq(data.subtree_com[balance.hips])
    f = lambda v: [float(x) for x in np.asarray(v, float).ravel()]
    F = balance.Fc + balance.Fx
    fh = [float(F[:2] @ balance.fwd[:2]), float(F[:2] @ balance.rgt[:2])]
    return {"stance_balance": 2,
            "stance_preq": f(balance.preq),                          # required COP (A/P, M/L from the ankle midpoint)
            "stance_ext_shift": f(balance.ext),                      # its shift from the COM projection (the hand loads)
            "stance_ext_force": f(fh + [float(F[2])]),               # external force on the body (A/P, M/L, up; N)
            "stance_ref": f(balance.xd),                             # the controller's desired COM (A/P, M/L)
            "stance_lean": f(balance.lean),                          # the commanded lean (A/P, M/L; m)
            "stance_vz": float(balance.vz)}                          # COM vertical velocity (m/s, low-passed)


# =====================================================================================================================
# The standing initial pose (poses.POSES["standing"])
# =====================================================================================================================
FEET_XY = (0.0, -0.35)      # default: the heels' midpoint (world), the subject facing +y (toes ~0.1 m from y = 0)


def standing(model, body, top: dict, feet_xy=None, heel_sep: float | None = None, toe_out_deg: float | None = None,
             knee_deg: float = KNEE_DEG, com_ahead: float = COM_AHEAD_M, preload: float = PRELOAD_M,
             arm: dict | None = None, **_):
    """Standing, feet planted (see the module docstring). Unknowns: the pelvis' position (it keeps SMPL-X's rest
    orientation, i.e. the trunk upright as in the T-pose) and the six hinges of each leg; equations: each foot flat
    on the floor (heel centre at its place, turned out toe_out_deg), both knees at knee_deg, the centre of mass com_ahead
    in front of the ankle joints' midpoint. One least-squares solve (exact: residual ~1e-12).
    heel_sep / toe_out_deg default to HEEL_SEP_M / TOE_OUT_DEG, or HEEL_SEP_V4_M / TOE_OUT_V4_DEG under body option
    legs: v4 (which also gives every leg-leg pair closer than LEG_TISSUE_MARGIN_M an allowance; see LEG above)."""
    import mujoco
    from scipy.optimize import brentq, least_squares
    from scipy.spatial.transform import Rotation
    from . import poses as P
    from .body import SIDE_PREFIX, WORLD_FROM_NATIVE
    from .body import V4_OPTION_CHOICES
    legs_v4 = (getattr(body, "options", None) or {}).get("legs", V4_OPTION_CHOICES["legs"][0]) == "v4"
    if heel_sep is None:
        heel_sep = HEEL_SEP_V4_M if legs_v4 else HEEL_SEP_M
    if toe_out_deg is None:
        toe_out_deg = TOE_OUT_V4_DEG if legs_v4 else TOE_OUT_DEG
    x_c, y_c = (float(v) for v in (feet_xy if feet_xy is not None else FEET_XY))
    kin = P._Kin(model, body)
    m = model
    ref = {j.name: float(j.ref) for j in body.joints}
    sides = ("Right", "Left")
    # 1. the flat foot in the native frame (qpos0: every link frame world-aligned): poses.py's rule, the plantarflexion
    # that puts the heel's (Foot) and the forefoot's (ToeBase; its capsule under the MTP joint is the ball of the foot)
    # lowest points at one height; the generator's rest inversion (ankle_inv = its ref) keeps the sole level sideways
    kin.set({}, root_pos=np.array([0.0, 0.0, 1.0]), root_quat=np.array([1.0, 0.0, 0.0, 0.0]))
    flat = {}
    for side in sides:
        p = SIDE_PREFIX[side]

        def heel_minus_toe(x, side=side, p=p):
            kin.set({f"{p}_ankle_plantar": x, f"{p}_ankle_inv": ref[f"{p}_ankle_inv"]})
            return kin.points([f"{side}Foot"])[:, 2].min() - kin.points([f"{side}ToeBase"])[:, 2].min()
        flat[side] = float(brentq(heel_minus_toe, D(-15), D(15), xtol=1e-9))
        kin.set({f"{p}_ankle_plantar": 0.0})
    kin.set({f"{SIDE_PREFIX[s]}_ankle_plantar": flat[s] for s in sides})
    # the toes: SMPL-X's rest toes are lifted (their tips ~6 mm above the ball); relaxed toes rest on the floor, so
    # they are flexed until the tips' capsule ends touch the sole plane (then the toe flexors can press them when the
    # body leans forward)
    toe = {}
    for side in sides:
        p = SIDE_PREFIX[side]
        gT = kin.geoms(f"{side}ToeBase")

        def ends(gs):
            out = []
            for g in gs:
                R, pg, h, r = kin.d.geom_xmat[g].reshape(3, 3), kin.d.geom_xpos[g], m.geom_size[g, 1], m.geom_size[g, 0]
                out += [pg + R[:, 2] * h - (0, 0, r), pg - R[:, 2] * h - (0, 0, r)]
            return np.array(out)
        sole_z = min(kin.points([f"{side}Foot"])[:, 2].min(), kin.points([f"{side}ToeBase"])[:, 2].min())
        tip_i = int(np.argmin(ends(gT)[:, 1]))                       # native -y = forward: the most distal end

        def tip_gap(x, p=p, tip_i=tip_i):
            kin.set({f"{p}_toe_flex": x})
            return ends(gT)[tip_i, 2] - sole_z
        toe[side] = float(brentq(tip_gap, D(-20), D(40), xtol=1e-9)) if tip_gap(D(-20)) * tip_gap(D(40)) < 0 else 0.0
        kin.set({f"{p}_toe_flex": toe[side]})
    R_foot0 = {s: kin.d.xmat[kin.bid(f"{s}Foot")].reshape(3, 3).copy() for s in sides}
    # the heel centre (foot frame): the rearmost sole-level end of the Foot link's capsules, at its bottom
    heel_local = {}
    for side in sides:
        b = kin.bid(f"{side}Foot")
        ends = []
        for g in kin.geoms(f"{side}Foot"):
            R, pg, h, r = kin.d.geom_xmat[g].reshape(3, 3), kin.d.geom_xpos[g], m.geom_size[g, 1], m.geom_size[g, 0]
            ends += [pg + R[:, 2] * h - (0, 0, r), pg - R[:, 2] * h - (0, 0, r)]
        ends = np.array(ends)
        ends = ends[ends[:, 2] < ends[:, 2].min() + 0.008]
        heel_local[side] = R_foot0[side].T @ (ends[np.argmax(ends[:, 1])] - kin.d.xpos[b])   # native +y = backwards
    # 2. targets: world frame (the root turned 180 deg about z: the subject faces +y, right = +x)
    Rw = Rotation.from_quat([WORLD_FROM_NATIVE[1], WORLD_FROM_NATIVE[2], WORLD_FROM_NATIVE[3],
                             WORLD_FROM_NATIVE[0]]).as_matrix()
    tgt = {}
    for side in sides:
        sgn = 1.0 if side == "Right" else -1.0
        yaw = Rotation.from_rotvec([0.0, 0.0, -sgn * D(toe_out_deg)]).as_matrix()
        tgt[side] = (yaw @ Rw @ R_foot0[side], np.array([x_c + sgn * heel_sep / 2, y_c, -preload]))
    quat = WORLD_FROM_NATIVE.copy()
    angles: dict[str, float] = {k: float(v) for k, v in P._rest_fingers(body, "relaxed").items() if k in kin.qadr}
    for side in sides:
        for j, v in (arm or ARM_REST_DEG).items():
            angles[f"{SIDE_PREFIX[side]}_{j}"] = float(D(v))
        angles[f"{SIDE_PREFIX[side]}_toe_flex"] = toe[side]
    legn = [f"{SIDE_PREFIX[s]}_{j}" for s in sides for j in LEG]
    bF = {s: kin.bid(f"{s}Foot") for s in sides}
    jR, jL = m.joint("R_ankle_plantar").id, m.joint("L_ankle_plantar").id
    hips = kin.bid("Hips")

    def res_all(x):
        a = dict(angles)
        a.update(dict(zip(legn, x[2:])))
        kin.set(a, root_pos=np.array([x_c, x[0], x[1]]), root_quat=quat)
        out = []
        for s in sides:
            R = kin.d.xmat[bF[s]].reshape(3, 3)
            heel = kin.d.xpos[bF[s]] + R @ heel_local[s]
            Rt, hw = tgt[s]
            out += list((heel - hw) * 10.0)
            out += list(Rotation.from_matrix(R @ Rt.T).as_rotvec())
        out += [a["R_knee_flex"] - D(knee_deg), a["L_knee_flex"] - D(knee_deg)]
        mujoco.mj_comPos(kin.m, kin.d)             # (_Kin.set runs mj_kinematics only: subtree_com needs this)
        com = kin.d.subtree_com[hips]
        ank = 0.5 * (kin.d.xanchor[jR] + kin.d.xanchor[jL])
        out.append(((com[1] - ank[1]) - com_ahead) * 10.0)
        return np.array(out)
    x0 = np.r_[y_c + 0.05, 0.93, [ref.get(n, 0.0) + (D(knee_deg) if n.endswith("knee_flex") else 0.0) for n in legn]]
    sol = least_squares(res_all, x0, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
    a = dict(angles)
    a.update(dict(zip(legn, (float(v) for v in sol.x[2:]))))
    root_pos = np.array([x_c, float(sol.x[0]), float(sol.x[1])])
    kin.set(a, root_pos=root_pos, root_quat=quat)
    allow, excludes = {}, []
    if getattr(body, "selfcol", None) is not None:
        from .selfcollision import pose_allowances
        allow = pose_allowances(kin.m, kin.d)
        legs = {s: (f"{s}Leg_", f"{s}Shin_") for s in sides}

        def leg_leg(k):
            return (k[0].startswith(legs["Right"]) and k[1].startswith(legs["Left"])) or \
                (k[0].startswith(legs["Left"]) and k[1].startswith(legs["Right"]))
        if legs_v4:     # every leg-leg pair closer than the margin: allowance = margin - signed distance (continuous;
            # = v3's overlap + margin for the overlapping pairs, and margin - gap for the pairs just apart)
            from .selfcollision import pair_set, signed_distances
            ps = pair_set(kin.m)
            idx = np.nonzero(ps.mask(checked=True, adjacent=False))[0]
            dist = signed_distances(kin.m, kin.d, ps.g1[idx], ps.g2[idx])
            for j in np.nonzero(dist < LEG_TISSUE_MARGIN_M)[0]:
                k = tuple(sorted((ps.names["geom"][int(ps.g1[idx[j]])], ps.names["geom"][int(ps.g2[idx[j]])])))
                if leg_leg(k):          # (pose_allowances' overlap = -dist for the overlapping ones: same value)
                    allow[k] = LEG_TISSUE_MARGIN_M - float(dist[j])
        else:
            for k in list(allow):
                if leg_leg(k):
                    allow[k] = allow[k] + LEG_TISSUE_MARGIN_M
    else:
        excludes = P._overlaps(kin, body)
    mujoco.mj_comPos(kin.m, kin.d)
    com = kin.d.subtree_com[hips].copy()
    ank = 0.5 * (kin.d.xanchor[jR] + kin.d.xanchor[jL])
    info = {"stance": "standing", "root_pos": root_pos.tolist(), "com": com.tolist(), "ankle_mid": ank.tolist(),
            "com_ahead_of_ankles_m": float(com[1] - ank[1]), "com_height_m": float(com[2]),
            "angles_deg": {k: round(float(np.rad2deg(v)), 3) for k, v in a.items()
                           if k[2:] in LEG or k[2:] in (arm or ARM_REST_DEG) or k[2:] == "toe_flex"},
            "feet_xy": [x_c, y_c], "heel_sep_m": heel_sep, "toe_out_deg": toe_out_deg, "knee_deg": knee_deg,
            "residual": float(np.abs(sol.fun).max()), "excludes": excludes}
    if legs_v4:
        info["legs"] = "v4"
    if allow:
        info["selfcol_allow_mm"] = {"-".join(k): round(v * 1000, 2) for k, v in allow.items()}
    return P.PoseResult(root_pos=root_pos, root_quat=quat, angles=a, excludes=excludes, info=info, allow=allow)


def register() -> None:
    from . import poses
    if "standing" not in poses.POSES:
        poses.register_pose("standing")(standing)
