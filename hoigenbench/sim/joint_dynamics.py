"""Joint dynamics of body option ``dynamics: v3`` (task.yaml ``body:``; preset v3): armature, damping, servo kv and the
stiffness channel's gain map, per joint. ``dynamics: v2`` (the default) keeps body.xml's uniform armature 0.02 and
damping 2 on every body hinge and hand.py's 20 Hz critically damped finger servos, bit for bit.

Why (2026-11-13): under v2 the armature was 90 % of the wrist's, the forearm's and the ankle's inertia and 92 % of a
finger MCP's; the wrist and forearm took 0.34 s to 90 % of a step and the fingers 34-40 ms at 2500 deg/s.

**The servo.** Every actuated joint is a position servo whose closed loop is first order: the joint's total damping c
(passive + the actuator's kv) and its kp set the time constant tau = c / kp (t90 = 2.3 tau, peak speed delta / tau for
a step that does not saturate the cap); the segment's own inertia only shapes the first few ms. A step command is a
maximal-effort movement, so TAU is set from people's fastest movements (REFS: wrist, elbow, ankle, finger peak speeds),
PASSIVE_DAMPING from passive viscosity measurements, and the servo's kv is the rest, kv = kp tau - passive. The servo
damping stays inside the torque cap (the actuator's kv), so a saturated joint's speed is set by the cap and, for body
hinges, by its torque-velocity relation (body.Actuation), not by a viscous term.

**Armature: a numerical aid only.** Two MuJoCo facts set the least inertia a dof may have at h = 2 ms (measured with
the 1-dof rigs and the full-effort fist of hoigenbench.validation.dynamics):
1. implicitfast integrates damping implicitly (M + h c) but solves constraints (contacts, limits) with the plain
   inertia M; a dof with h c / M above ~2.5 pressed against a 2 dt-stiff constraint limit-cycles (stable at 2.5, 1-2
   rad/s oscillation at 3);
2. implicitfast drops a force-clamped actuator's kv from the implicit step, so a saturated light dof gets its damping
   explicitly and flips between its caps unless M >~ h kv cap / (cap + opposite cap).
So a dof gets armature = max(0, h c_max / R_MAX - I) (c_max: its damping at the top of the stiffness channel; I: the
segment's own inertia about the hinge, distal links rigid, at qpos0): none where its own inertia suffices (shoulder,
elbow, neck, trunk, hip, knee), a part of it at the wrist and forearm, and most of the finger, toe and ankle inertia,
whose segments are tiny for their servos' kp. With tau ~ 0.06 s this is v2's "every servo <= 20 Hz" rule in disguise
(sqrt(kp / M) <= sqrt(2 R_MAX / (tau h))); what changes from v2 is the damping (v2's fingers had tau = 16 ms and closed
in 35 ms): the armature now only sets a ~1 ms velocity relaxation, not the movement.

**Stiffness channel map.** s in [0.2, 1.5] (range and meaning unchanged: relative impedance) maps to a gain scale g(s),
kp = kp1 g, kv = kv1 sqrt(g) (constant damping ratio): g = REL_LO + (1 - REL_LO) (s - 0.2) / 0.8 below s = 1 (joint
stiffness linear in co-contraction, from a relaxed person's passive stiffness at s = 0.2 to kp1 at 1), g = 1 + (REL_HI
- 1) (s - 1) / 0.5 above (v2's kp s with REL_HI = 1.5). REL_LO = passive stiffness / kp1 where a measurement exists
(REFS), else 0.2 (= v2: g = s). Stored per actuator in the model (<custom> hgb_act_rlo / hgb_act_rhi), read by
body.Actuation.set_channels.

**Velocity feed-forward** (hoigenbench.sim.servo): a first-order servo lags a smooth target by tau(s) = (kv(s) +
passive) / kp(s); env.step adds tau(s) x the targets' velocity to the command (<custom> hgb_act_cpas: the passive
damping on each actuator's joint).

REFS (references verifier, 2026-11-13; [P] primary, [S] secondary):
  [LI23] Li et al., Biomimetics 8:244 (2023): rapid grip-and-release, 22 adults: peak flexion MCP 1260 (333), PIP
         1394 (297), DIP 1110 (256), thumb MCP 375 (154), thumb IP 738 (197) deg/s [P].
  [SM93] Schoenmarklin & Marras, Int J Ind Ergon 11:207 (1993): maximal full-ROM movements: wrist flexion 1049,
         extension 914, ulnar 436, radial 356; supination 2202, pronation 1898 deg/s [P].
  [CH10] Charles & Hogan 2010 (via Salmond et al. 2017): 15 deg wrist steps 281 ms fast, 652 ms comfortable [S].
  [AD97] Adamovich, Levin & Feldman, J Neurophysiol 77:1460 (1997): fast elbow flexion ~60 deg peaks 500-700 deg/s [P].
  [SR23] Sci Rep 2023 (doi 10.1038/s41598-023-50275-1): unloaded maximal plantarflexion 892 (136) deg/s, 18-39 y [P].
  [FO12] Formica et al., J Neurophysiol 108:1158 (2012): relaxed passive stiffness wrist flexion 0.55, extension 1.02,
         radial 1.71, ulnar 1.25, pronation 0.24, supination 0.19 N m/rad [P].
  [SA17] Salmond et al., J Neurophysiol 117:1239 (2017): passive wrist damping 0.014-0.09 N m s/rad across studies;
         0.028 (FE) / 0.038 (RUD) from a damping ratio of 0.26; hand inertia 0.0023 / 0.0026 kg m^2 [S/P].
  [WW86] Wiegner & Watts, JNNP 49:1171 (1986): relaxed elbow stiffness 0.40-1.8 N m/rad [P].
  [MU16] Murai et al., IEEE EMBC (2016): glenohumeral viscosity 0.053 joint only, 0.107 with muscles (cadaver) [P].
  [LE14] Lee, Krebs & Hogan, IEEE TNSRE 22:1104 (2014): relaxed seated ankle DP K 15.6, B 0.34; IE K 8.6, B 0.15 [P].
  [SH20] Shi et al., Front Bioeng Biotechnol 8:592637 (2020): finger MCP passive stiffness 0.033-0.047 N m/rad [P].
  [PA05] Artif Organs (2005): denervated knee B 0.41 (0.21) N m s/rad (paraplegic: passive tissue only) [P].
  [GO98] Gomi & Osu, J Neurosci 18:8965 (1998): joint stiffness linear in |torque|; zero-torque intercepts (the
         relaxed arm) shoulder 10.8 (5.1-16.7), elbow 8.7 (5.7-13.4) N m/rad; viscosity intercepts 0.63 / 0.76 [P].
  [FR03] Franklin et al., Exp Brain Res 151:145 (2003): strong co-contraction (unstable field) +82 shoulder, +39 elbow
         N m/rad over the null field: ~95 / ~50 total [P, totals derived].
  [MI95] Milner et al., Exp Brain Res 107:293 (1995): wrist maximal co-contraction 19.5, at the stability limit 32,
         flexors at 62-80 % MVC 28.6, extensors 45 N m/rad [P].
  [LE14b] Lee, Krebs & Hogan, IEEE TNSRE 22:971 (2014): active ankle sagittal stiffness 41-80 (TA) / 45-119 (soleus)
         N m/rad at 10-30 % MVC [P].
  [LU17] Ludvig et al., Exp Brain Res 235:2959 (2017): passive resting knee stiffness ~29 N m/rad [derived].
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

DT_REF = 0.002                  # s: the scenes' timestep (drink_water sim_dt); the armature rule is for this step
R_MAX = 2.0                     # h c_max / (I + armature) <= R_MAX at the top of the channel (s = 1.5); at s = 1
                                # h c / M <= 1.63. Rule 1 is unstable at 3; rule 2 (cap flips) needs M >~ 0.4-0.75 h kv
                                # (a full-effort fist with M = 0.6 h kv at s = 1 holds at 0.02 deg/s)
DAMPING_RATIO_PASSIVE = 0.26    # [SA17]'s passive damping ratio, for joints with a passive stiffness but no viscosity
S_MIN, S_MAX = 0.2, 1.5         # body.STIFFNESS_RANGE

# ---- closed-loop time constants tau = c / kp (s), by link stem and hinge suffix (None: the stem's default) ---------
# Steps are maximal-effort movements: tau ~ delta / peak speed of people's fastest movements of that size.
# wrist 0.055: 50 deg -> 900 deg/s, t90 0.13 s ([SM93] maximal flexion 1049 / extension 914 deg/s over ~60 deg);
# pronation 0.065: 60 deg -> 920 deg/s ([SM93] maximal full-ROM 1898-2202 deg/s); elbow 0.065: 60 deg -> 920 deg/s
# unsaturated, the cap and its torque-velocity relation take it to [AD97]'s 500-700; ankle 0.065: 60 deg -> 920 deg/s
# ([SR23] 892 for the full DF-PF range); shoulder, neck, head: no primary number, v2's ~0.067 kept (0.065).
TAU_DEFAULT = 0.065
TAU: dict[tuple[str, str | None], float] = {
    ("Hand", None): 0.055,
    # wrist deviation 0.08: 30 deg -> 380 deg/s ([SM93] maximal ulnar 436, radial 356 deg/s over the full range)
    ("Hand", "wrist_dev"): 0.08,
    # trunk and legs (hip, knee) keep v2's total damping (kv + 2) / kp: their responses were not in question
    ("Spine1", None): 42.0 / 800.0, ("Spine2", None): 42.0 / 800.0, ("Chest", None): 42.0 / 800.0,
    ("Leg", None): 52.0 / 1000.0, ("Shin", None): 42.0 / 800.0,
}
# fingers: [LI23] rapid grip-and-release peaks 1110-1394 deg/s (MCP / PIP / DIP) over ~80-90 deg -> tau 0.07 (90 deg:
# 1300 deg/s, t90 0.16 s; 60 deg: 860 deg/s); the thumb's MCP peaks at 375 deg/s and its IP at 738: tau 0.1 for the
# thumb's CMC and MCP (40 deg: 400 deg/s), 0.07 for its IP
TAU_FINGER = 0.07
TAU_THUMB = {"thumb_cmc_flex": 0.10, "thumb_cmc_abd": 0.10, "thumb_cmc_opp": 0.10, "thumb_mcp_flex": 0.10,
             "thumb_ip_flex": 0.07}

# ---- passive joint damping (N m s / rad) -------------------------------------------------------------------------
# wrist [SA17] 0.028 FE / 0.038 RUD; forearm rotation: 2 x 0.26 x sqrt(K I) with [FO12]'s 0.22 N m/rad and I 0.0013 kg
# m^2 (0.009); elbow: 2 x 0.26 x sqrt(1.1 x 0.054) with [WW86]'s mid 1.1 N m/rad (0.13); shoulder [MU16] 0.107 (joint +
# muscles, cadaver); ankle [LE14] 0.34 (DP) / 0.15 (IE); knee [PA05] 0.41; hip: no source, the knee's; toe: no source,
# 0.01; clavicle, trunk, neck, head: no source, 0.1-1.0 (a few % of the servo's damping; they matter only when relaxed).
PASSIVE_DAMPING: dict[tuple[str, str | None], float] = {
    ("Spine1", None): 1.0, ("Spine2", None): 1.0, ("Chest", None): 1.0,
    ("Neck1", None): 0.2, ("Neck2", None): 0.2, ("Head", None): 0.1,
    ("Shoulder", None): 0.1, ("Arm", None): 0.107,
    ("ForeArm", "elbow_flex"): 0.13, ("ForeArm", "forearm_pron"): 0.009,
    ("Hand", "wrist_flex"): 0.028, ("Hand", "wrist_dev"): 0.038,
    ("Leg", None): 0.41, ("Shin", None): 0.41,
    ("Foot", "ankle_plantar"): 0.34, ("Foot", "ankle_inv"): 0.15, ("ToeBase", None): 0.01,
}
# fingers: 2 x 0.26 x sqrt(K I) with [SH20]'s MCP 0.04 N m/rad and I 3.3e-5 kg m^2: 6e-4; the DIP gets hand.DIP_SCALE x
FINGER_PASSIVE_DAMPING = 6e-4

# ---- kp overrides (N m / rad) ---------------------------------------------------------------------------------------
# Forearm rotation inherited the elbow's kp 150 (body.GAINS per stem): its 7-8 N m cap is reached 2.7 deg from the
# target (cap / kp = 0.05 rad; every other body hinge 0.1-0.4 rad), and with tau 0.065 s it would need kv 9.7, i.e.
# armature 0.012 kg m^2 = 9x the forearm's own rotational inertia. kp 30: cap / kp = 0.23 rad, like the wrist's.
KP: dict[tuple[str, str | None], float] = {("ForeArm", "forearm_pron"): 30.0}

# ---- armature floors (kg m^2) where the rule's diagonal inertia overstates what the solver sees -------------------------
# The armature rule uses each hinge's own (diagonal) inertia. In the cervical chain (Neck1 -> Neck2 -> Head, three hinges
# per short link) the inertia a joint presents with its distal joints free (the articulated inertia, 1 / (M^-1)_ii) is
# 10-50x smaller: 0.002-0.006 kg m^2 at zero armature (v2's 0.02 per dof gave 0.027-0.046). Pushed into its range limit
# at full effort, a clamped actuator's kv acts explicitly (rule 2) on that small inertia and the joint limit-cycles at
# the stop: 60-120 deg/s rms, 1-2.7 deg past the box (joint-limit rig, dynamics v3, 2026-11-13; v2: <= 0.14 deg). A floor of
# 0.005 on the nine cervical / head hinges restores articulated inertias of 0.009-0.019 (>= 0.4 h kv_max): worst
# 0.25 deg past the box, 0.004 deg/s at the stop. Other light dofs (wrist, forearm, toe, ankle, fingers) stay within
# 0.45 deg without one.
ARMATURE_FLOOR: dict[tuple[str, str | None], float] = {("Neck1", None): 0.005, ("Neck2", None): 0.005,
                                                       ("Head", None): 0.005}

# ---- stiffness channel map: g(0.2) = REL_LO (relaxed), g(1.5) = REL_HI -----------------------------------------------
# REL_LO = a relaxed person's joint stiffness / kp1: shoulder [GO98] 10.8 / 250, elbow [GO98] 8.7 / 150 (the relaxed
# arm's zero-torque intercepts; fully passive tissue is lower: elbow [WW86] 0.4-1.8); clavicle: no source, the
# shoulder's ratio; wrist [FO12] FE ~0.8 (flexion 0.55, extension 1.02) / 40, RUD ~1.5 / 40; forearm rotation [FO12]
# 0.22 / 30; ankle [LE14] 15.6 / 300 (DP), 8.6 / 300 (IE); knee [LU17] ~29 / 800. Trunk, neck, head, hip, toe: no
# relaxed value, 0.2 (= v2's kp s; the trunk holds the seated posture).
# REL_HI stays 1.5 (s >= 1 is v2's kp s). NOTE: kp1 itself is already above people's strong co-contraction stiffness
# for the shoulder (250 vs ~95 N m/rad, [FR03]), elbow (150 vs ~50) and ankle (300 vs ~120 at 30 % MVC, [LE14b]); the
# wrist's 40 is within it (20-45, [MI95]). Lowering kp1 would change every s >= 1 behaviour (holding loads, tracking):
# an open decision.
REL_LO_DEFAULT, REL_HI_DEFAULT = 0.2, 1.5
REL_LO: dict[tuple[str, str | None], float] = {
    ("Arm", None): 10.8 / 250.0, ("Shoulder", None): 10.8 / 250.0,
    ("ForeArm", "elbow_flex"): 8.7 / 150.0, ("ForeArm", "forearm_pron"): 0.22 / 30.0,
    ("Hand", "wrist_flex"): 0.8 / 40.0, ("Hand", "wrist_dev"): 1.5 / 40.0,
    ("Shin", None): 29.0 / 800.0,
    ("Foot", "ankle_plantar"): 15.6 / 300.0, ("Foot", "ankle_inv"): 8.6 / 300.0,
}
REL_HI: dict[tuple[str, str | None], float] = {}
# fingers: [SH20] MCP 0.04 N m/rad / kp1 6 (index); the same ratio for every finger and thumb actuator (ASSUMED for the
# curl, the abduction, the CMC and the thumb)
FINGER_REL_LO, FINGER_REL_HI = 0.04 / 6.0, 1.5

# ---- feed-forward: |v_ref| <= V_CAP of the actuator's stiffness group (rad/s) ----------------------------------------
# people's maximal peak speeds: fingers 22-24 rad/s [LI23], wrist 16-18, forearm 33-38 [SM93], ankle 16 [SR23]
V_CAP = {"trunk": 6.0, "R_arm": 20.0, "L_arm": 20.0, "R_hand": 25.0, "L_hand": 25.0, "legs": 16.0}
# |a_ref| <= A_CAP (rad/s^2): people's maximal peak accelerations, wrist 210-280 rad/s^2, forearm rotation 630-790
# ([SM93]); trunk and legs: no source, a fraction of the arm's. Dynamics v3 only (a setpoint offset there); impedance
# v4 uses A_CAP_V4 (below), because there the acceleration becomes a torque.
A_CAP ={"trunk": 50.0, "R_arm": 300.0, "L_arm": 300.0, "R_hand": 800.0, "L_hand": 800.0, "legs": 200.0}
TFF_MAX = 0.15                  # s: the feed-forward lead time is capped (a relaxed joint's tau grows ~1 / sqrt(g))
# Relaxed setpoint (hoigenbench.sim.servo; CALIBRATIONS): in the relaxed band s < LEAK_S_MAX the servo's setpoint
# relaxes toward the joint's actual position with time constant LEAK_TAU, by the fraction w = (LEAK_S_MAX - s) /
# (LEAK_S_MAX - S_MIN) (all of it at s = 0.2, none at s >= 0.4): a relaxed joint has no fixed equilibrium and yields to
# large, slow displacements, which a linear spring does not. At moderate co-contraction people still hold an
# equilibrium (placing a cup at s 0.4-0.7 does not let the arm sink), so s >= LEAK_S_MAX is unchanged.
LEAK_TAU = 0.3
LEAK_S_MAX = 0.4


# =====================================================================================================================
# Body option `impedance: v4` (needs dynamics v3; off by default; human joint stiffness and internal-model
# feed-forward). People hold and move their limbs with LOW joint stiffness
# and a feed-forward torque from an internal model of their own limb dynamics; stiffness rises with co-contraction
# when needed. Here: kp(s) through three anchors per joint (relaxed s = 0.2, normal posture / movement s = 1, high
# co-contraction s = 1.5; the same piecewise-linear map g(s) as dynamics v3 with REL_LO = K(0.2) / K(1), REL_HI =
# K(1.5) / K(1)), and servo.InternalModelFF: gravity + inertia + Coriolis of the body at the commanded trajectory
# (mj_rne, every physics step) instead of MuJoCo's gravity compensation and v3's lead.
#
# What s means under v4 (the channel's range and the policy interface are unchanged):
#   s = 0.2  relaxed: passive joint stiffness; the internal model drops the limb's weight (gravity feed-forward x 0)
#            and the setpoint yields (v3's leak), so the limb rests on what is under it;
#   s = 1    the default: the stiffness a person has during normal unloaded posture and movement against gravity;
#   s = 1.5  high co-contraction (stabilising an unstable load, bracing).
# REFERENCES (2026-11-13 literature check; [P] read in the primary,
# [S] secondary, [D] derived here, [A] assumed):
#   [FM03] Franklin & Milner, Exp Brain Res 152:211 (2003), Table 2: posture (arm in a sling at shoulder height),
#          ~10 mm pulse-step, zero-torque intercepts Rss 6.55, Ree 10.24 N m/rad; slopes Rss 3.03 |tau_s|, Ree 3.11
#          |tau_e| N m/rad per N m [P].
#   [BU00] Burdet et al., J Biomech 33:1705 (2000), Table 1: mid-reach (0.4 m, 1 s), 8 mm / 300 ms perturbation, 2
#          subjects: Kss 40.3 / 23.6, Kee 21.3 / 14.7 N m/rad [P]; Gomi & Kawato 1997 typical Kss 30, Kee 20 [S, via
#          BU00 Table 1].
#   [FR03] Franklin et al., Exp Brain Res 151:145 (2003): unstable (divergent) field, after adaptation, +82
#          shoulder, +39 elbow N m/rad over the null field [P].
#   [GO98] Gomi & Osu, J Neurosci 18:8965 (1998): zero-torque intercepts Rss 10.8, Ree 8.7 N m/rad [P].
#   [MI95] Milner et al., Exp Brain Res 107:293 (1995): wrist co-contraction at the limit of stability 0.56 N m/deg
#          = 32 N m/rad, maximal unloaded co-contraction 19.5 [P]; [DS91] de Serres & Milner, Exp Brain Res 86:451
#          (1991): relaxed wrist ~3 N m/rad for 3-10 deg steps [S, via Milner 2002 Exp Brain Res 143:406];
#          [FA21] Falzarano et al., Front Hum Neurosci 15:726841 (2021): +-10 deg ramps, self-selected grip 0.43-0.61,
#          40 % grip 1.30-1.48 N m/rad [P, extraction].
#   [MF98] Milner & Franklin, IEEE TBME 45:1363 (1998), Table IV: index finger at 20 % MVC fingertip force, MCP
#          1.64-7.25, PIP 0.59-2.48, DIP 0.08-0.35 N m/rad (5 men, 4 mm, 130-150 ms) [P].
#   [LE14] / [LE14b] Lee, Krebs & Hogan 2014: relaxed seated ankle 15.6 (DP) / 8.6 (IE); active 41-119 N m/rad
#          at 10-30 % MVC [P].
#   [FO12] Formica et al. 2012: relaxed wrist 0.55-1.71, pronation 0.24 / supination 0.19 N m/rad [P].
#   [WW86] Wiegner & Watts 1986: relaxed elbow 0.4-1.8 N m/rad [P abstract]. [SH20] Shi 2020: MCP 0.033-0.047 [P].
#   [GM01] Gardner-Morse & Stokes, J Biomech 34:457 (2001): standing trunk at 20 % effort, 14.5 N/mm at T12 ->
#          143-573 N m/rad (the authors' 0.1-0.2 m lever) [P]; [MG07] Moorhouse & Granata 2007: 1280 N/m at 20 % MVE
#          -> 115-157 N m/rad (0.30-0.35 m, D).
#   [QU13] Quaine et al., ISB 2013 (conference abstract): neck extension 31-487 N m/rad at 20-70 % MVC (30 ms).
# Joints without data at an anchor keep dynamics v3's value there (trunk, neck, head, hip, knee, toe: no unloaded
# measurement; v3's kp is inside or near the active human ranges: trunk 800 per joint = 267 N m/rad for the three
# joints in series vs 115-573 at 20 % effort, neck 150 / 150 / 80 = 42 in series vs 31-487 at 20-70 % MVC).
#
# K_V4[(stem, suffix)] = (K at s = 0.2, K at s = 1, K at s = 1.5) in N m/rad.
#   shoulder (glenohumeral, flex / abd / rot: only horizontal-plane flexion data exist, used for all three)
#     s 1: 30 = [BU00] / Gomi & Kawato movement values (23.6-40.3; 30), and [FM03]'s posture intercept plus its slope
#          times the seated arm's gravity torque (6.55 + 3.03 x ~7.7 N m = 30): two routes agree (D);
#     s 0.2: 10.8 [GO98] (dynamics v3's relaxed value, kept); s 1.5: 30 + 82 [FR03] = 112 (D).
#   elbow: s 1: 20 = [BU00] 14.7-21.3, Gomi & Kawato 20; [FM03] 10.24 + 3.11 x ~3 N m = 19.6 (D); s 0.2: 8.7 [GO98];
#     s 1.5: 20 + 39 [FR03] = 59 (D).
#   clavicle: no data; the glenohumeral ratios (v3 kp 400 x 30 / 250 = 48) [A].
#   wrist flexion: s 1: 3 [DS91]; s 0.2: 0.8 [FO12] (v3's); s 1.5: 30 ([MI95] 32 at the stability limit, 19.5 maximal
#     unloaded co-contraction). wrist deviation: [FO12]'s passive RUD / FE ratio (1.5 / 0.8) on the FE anchors [A].
#   forearm rotation: s 0.2: 0.22 [FO12]; no active data: s 1 and 1.5 as wrist flexion [A].
#   ankle: s 0.2: 15.6 / 8.6 [LE14]; s 1: 40 (the low end of [LE14b]'s 41-119 at 10-30 % MVC; seated, foot on the
#     floor); s 1.5: 119 [LE14b]; inversion: the DP anchors x [LE14]'s passive IE / DP ratio 0.55 [A].
K_V4: dict[tuple[str, str | None], tuple[float, float, float]] = {
    ("Arm", None): (10.8, 30.0, 112.0),
    ("Shoulder", None): (10.8 * 48.0 / 30.0, 48.0, 112.0 * 48.0 / 30.0),
    ("ForeArm", "elbow_flex"): (8.7, 20.0, 59.0),
    ("ForeArm", "forearm_pron"): (0.22, 3.0, 30.0),
    ("Hand", "wrist_flex"): (0.8, 3.0, 30.0),
    ("Hand", "wrist_dev"): (1.5, 5.6, 56.0),
    ("Foot", "ankle_plantar"): (15.6, 40.0, 119.0),
    ("Foot", "ankle_inv"): (8.6, 22.0, 66.0),
}
# Fingers and thumb (hand.py's actuators; scaled in body.load_body, hand.py untouched): [MF98]'s 20 % MVC joint
# stiffness spans MCP 1.64-7.25 and PIP 0.59-2.48 N m/rad. s = 1 at its low end (light grip and posture), s = 1.5
# at its high end: index MCP 6 -> 2 (s 1), 6 (s 1.5); the curl tendon (PIP stiffness = tendon kp) 4 -> 0.6, 2.0.
# The other hand actuators (MCP abduction, thumb, ring / little CMC): no data, the MCP's scale (1/3) [A]. Relaxed: [SH20]
# 0.04 N m/rad over the index MCP's kp. (scale of dynamics v3's kp, REL_LO, REL_HI)
FINGER_V4 = {"curl": (0.6 / 4.0, 0.04 / 0.6, 2.0 / 0.6), "default": (2.0 / 6.0, 0.04 / 2.0, 3.0)}
# Gravity feed-forward per stiffness group: the internal model holds the trunk, the arms and the hands up; the
# seated legs rest on the seat and the floor (dynamics v3 gave them no gravity compensation either; compensating
# them lifts the feet and unloads the thighs). A leg lift is made by the servo error, as in v3.
FF_GRAVITY_GROUPS = ("trunk", "R_arm", "L_arm", "R_hand", "L_hand")
# The inertial feed-forward's acceleration reference under v4 (2026-11-13). Under dynamics v3 the acceleration
# estimate entered the command
# as (M / kp) a, a setpoint offset the stiff servo absorbed; under v4 it is a torque M a, so its cap is the largest
# acceleration a *planned* movement of that segment has, not A_CAP's maximal wrist value (SM93) applied to the whole
# arm (300 rad/s^2 x the shoulder's 0.2 kg m^2 = a maximal-effort burst from one 17 ms tick of target noise).
#   arm 100: a 30 deg minimum-jerk reach in 0.4 s peaks at 19 rad/s^2 (5.77 x amplitude / T^2), a fast 0.25 s reach
#       of 45 deg at ~72; the fastest ~60 deg elbow flexions ([AD97] 500-700 deg/s peak) at ~100-170 (D, bell-shaped
#       profile). The wrist and forearm rotation are in the arm group: their maximal accelerations are higher ([SM93]
#       210-790), but their kp at s = 1 is 3 N m/rad, so even their small M a moves them several degrees per glitch.
#   trunk 20: seated trunk flexion in a reach (~20 deg in 0.5 s: 8 rad/s^2), x2.5 (D; no measured maximum).
#   legs 100: no seated-leg data; half of A_CAP (A). hand 800: A_CAP's (fingers' rapid grip-and-release, [LI23]
#       ~22 rad/s over ~1.4 rad: ~570 rad/s^2, D).
# Design values (labelled D / A), not validations.
A_CAP_V4 = {"trunk": 20.0, "R_arm": 100.0, "L_arm": 100.0, "R_hand": 800.0, "L_hand": 800.0, "legs": 100.0}
# The feed-forward's inertial part (M a + C v of the body along the reference) per actuator is bounded to FF_DYN_FRAC x
# the actuator's current cap in that direction (body.Actuation.apply_v4). The reference is an *estimate* of the
# policy's intention from 60 Hz finite differences, so no glitch in it may command more than half the joint's strength;
# a deliberate maximal effort still reaches the cap through the servo (a large target error). Human plans stay far below
# it (derived on this body: the 30 deg / 0.4 s shoulder reach M a = 0.23 x 19 = 4.4 N m, 7 % of the 61 N m cap; the
# fastest elbow flexion 0.054 x 170 = 9 N m, 20 % of 47). Not bounded: the gravity / passive part H (the caps clamp the
# total) and the damping term (kv + c_passive) v_r, which is v3's velocity lead in torque form (kp tau v) and is bounded
# through v_ref by the velocity rule and V_CAP (bounding it braked normal head turns: (kv + c) v = 10 N m for 30 deg in
# 0.5 s against half the 13.4 N m cap; lag 0.8 -> 10.6 %). Design value (D).
FF_DYN_FRAC = 0.5


# Numerical armature under v4: the same rule (h c_max / (I + armature) <= R_MAX) with v4's servo damping and at the
# scene's step h (body.load_body(dt=)), so lower kp and a smaller step both lower it. Floors: the cervical floor scales
# with h (it serves rule 2, M >~ 0.4-0.75 h kv); the glenohumeral flexion / rotation hinges keep 0.005 kg m^2 at any
# step: at qpos0 (the T-pose, abduction 90) their axes coincide (the Cardan singularity outside the joint range) and
# with no armature MuJoCo reports a singular inertia matrix while the scene is posed (0.005: none).
ARMATURE_FLOOR_V4: dict[tuple[str, str | None], float] = {("Arm", "shoulder_flex"): 0.005, ("Arm", "shoulder_rot"): 0.005}


def armature_floor_v4(stem: str, suffix: str | None, h: float) -> float:
    return max(lookup(ARMATURE_FLOOR, stem, suffix, 0.0) * h / DT_REF, ARMATURE_FLOOR_V4.get((stem, suffix), 0.0))


def k_v4(stem: str, suffix: str | None):
    """(kp at s = 1, REL_LO, REL_HI) of a body hinge under impedance v4, or None (keep dynamics v3's)."""
    k = K_V4.get((stem, suffix)) or K_V4.get((stem, None))
    if k is None:
        return None
    lo, one, hi = k
    return one, lo / one, hi / one


def finger_v4(actuator: str) -> tuple[float, float, float]:
    """(kp scale vs dynamics v3, REL_LO, REL_HI) of a hand actuator under impedance v4."""
    return FINGER_V4["curl" if actuator.endswith("_curl") else "default"]


def lookup(table: dict, stem: str, suffix: str | None, default):
    v = table.get((stem, suffix))
    if v is None:
        v = table.get((stem, None), default)
    return v


def gain_scale(s, rel_lo, rel_hi):
    """g(s): linear from g(S_MIN) = rel_lo to g(1) = 1, and from 1 to g(S_MAX) = rel_hi (arrays broadcast)."""
    s = np.asarray(s, float)
    rel_lo, rel_hi = np.asarray(rel_lo, float), np.asarray(rel_hi, float)
    lo = rel_lo + (1.0 - rel_lo) * (s - S_MIN) / (1.0 - S_MIN)
    hi = 1.0 + (rel_hi - 1.0) * (s - 1.0) / (S_MAX - 1.0)
    return np.where(s <= 1.0, lo, hi)


def g_max(rel_hi: float) -> float:
    """The largest gain scale of the channel (at S_MAX, or 1 if REL_HI < 1)."""
    return max(1.0, float(rel_hi))


def servo(kp: float, tau: float, passive: float, rel_hi: float = REL_HI_DEFAULT) -> tuple[float, float]:
    """(kv, c_max) of a servo with closed-loop time constant tau: kv = kp tau - passive (>= 0) and the dof's damping at
    the top of the stiffness channel, kv sqrt(g_max) + passive."""
    kv = max(0.0, kp * tau - passive)
    return kv, kv * math.sqrt(g_max(rel_hi)) + passive


def armature(c_max: float, inertia: float = 0.0, dt: float = DT_REF) -> float:
    """The armature a dof needs so that h c_max / (inertia + armature) <= R_MAX (0 if its own inertia suffices)."""
    return max(0.0, dt * c_max / R_MAX - max(inertia, 0.0))


# ---- composite inertia about a hinge (the segment's own inertia, at qpos0) -----------------------------------------
def _quat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _vec(s: str | None, n: int, default=0.0) -> np.ndarray:
    if not s:
        return np.full(n, default, float)
    return np.array([float(v) for v in s.split()], float)


def _inertial(el: ET.Element) -> tuple[float, np.ndarray, np.ndarray]:
    """(mass, com in the body frame, inertia about the com in the body frame) of a body's <inertial> (0 if none)."""
    ine = el.find("inertial")
    if ine is None:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    m = float(ine.get("mass", 0.0))
    c = _vec(ine.get("pos"), 3)
    if ine.get("fullinertia"):
        a = _vec(ine.get("fullinertia"), 6)
        I = np.array([[a[0], a[3], a[4]], [a[3], a[1], a[5]], [a[4], a[5], a[2]]])
    else:
        I = np.diag(_vec(ine.get("diaginertia"), 3))
    if ine.get("quat"):
        R = _quat(_vec(ine.get("quat"), 4))
        I = R @ I @ R.T
    return m, c, I


def hinge_inertias(root: ET.Element, names: set[str] | None = None) -> dict[str, float]:
    """{hinge name: the inertia of everything distal to it about its axis (kg m^2)} for the body tree under `root` at
    qpos0 (bodies rigid; each hinge at its body's origin plus its pos). `names`: only these hinges."""
    out: dict[str, float] = {}
    pose: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    order: list[ET.Element] = []

    def walk(el, R, p):
        bp = _vec(el.get("pos"), 3)
        bR = _quat(_vec(el.get("quat"), 4)) if el.get("quat") else np.eye(3)
        Rw, pw = R @ bR, p + R @ bp
        pose[id(el)] = (Rw, pw)
        order.append(el)
        for c in el.findall("body"):
            walk(c, Rw, pw)
    walk(root, np.eye(3), np.zeros(3))
    sub: dict[int, list] = {}

    def collect(el) -> list:
        items = []
        m, c, I = _inertial(el)
        Rw, pw = pose[id(el)]
        if m > 0:
            items.append((m, pw + Rw @ c, Rw @ I @ Rw.T))
        for ch in el.findall("body"):
            items += collect(ch)
        sub[id(el)] = items
        return items
    collect(root)
    for el in order:
        Rw, pw = pose[id(el)]
        for j in el.findall("joint"):
            if j.get("type", "hinge") != "hinge":
                continue
            n = j.get("name")
            if names is not None and n not in names:
                continue
            a = Rw @ _vec(j.get("axis"), 3, 0.0)
            a = a / (np.linalg.norm(a) or 1.0)
            o = pw + Rw @ _vec(j.get("pos"), 3)
            tot = 0.0
            for m, com, I in sub[id(el)]:
                r = com - o
                d = r - (r @ a) * a
                tot += float(a @ I @ a) + m * float(d @ d)
            out[n] = tot
    return out
