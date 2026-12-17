"""The subject: a SOMA-X rigid body (body.xml) made controllable for the benchmark (body v2).

body.xml (``assets/people/<set>/<version>/<id>/body.xml``) carries kinematics, inertia, joint damping/armature,
colliders and finger limits only. SMPL-X subjects (set ``smplx``, version ``v1_1``, id ``neutral`` | ``male`` |
``female``: the stock SMPL-X model at betas 0) get a body.xml in the same format, links named as SOMA's, generated
locally on first use from the user's model files (hoigenbench.sim.smplx_body; ``body_dir``). DEFAULT_SUBJECT stays c000.
A subject.json may give hinge values at qpos0 (``rest_pose.joint_refs``, ``subject_joint_refs``: SMPL-X's rest legs are
abducted 4 deg, so hip_abd and ankle_inv read +4 there) that replace BODY_JOINTS' ``ref``: joint angles stay anatomical. Its non-finger links turn about three hinges ``<Link>_x, _y, _z`` (intrinsic XYZ
Euler angles about the T-pose axes): two of them gimbal-lock in the useful range (the shoulder with the arm hanging,
the forearm at a 90 degree elbow), and some are DoFs a human joint does not have. Body v2 (CONTRACT.md section 10.2)
replaces them, link by link, with **anatomical hinges**:

* Names ``R_`` / ``L_`` + joint (``R_shoulder_flex``), ``<Link>_flex|lat|rot`` on the midline. Positive = flexion /
  abduction / pronation / internal rotation / elevation / protraction / plantarflexion / inversion / ulnar deviation,
  the same sign on both sides (left axes = right axes mirrored: (ax, ay, az) -> (ax, -ay, -az)).
* Removed DoFs (fixed at the T-pose value): the clavicle's axial rotation, the elbow's carrying-angle hinge, the
  wrist's twist (pronation belongs to the forearm), knee rotation and ab/adduction, the ankle's third DoF and the toes'
  two minor DoFs.
* Hinge order (MuJoCo applies a body's hinges intrinsically, in order) puts every gimbal singularity outside the joint
  ranges: trunk/neck/head flex -> lat -> rot (singular at lat = +-90 deg); hip flex -> abd -> rot (abd = +-90);
  shoulder flex -> abd -> rot (the OpenSim arm_flex/arm_add/arm_rot sequence; singular at abd = +-90 deg, the humerus
  pointing straight lateral or medial, so abd is limited to 85 deg: overhead reaches go through flexion);
  elbow flex -> pronation and wrist flex -> deviation (two orthogonal hinges, never singular).
* The shoulder's zero is the anatomical one (arm hanging, abd = 0), via ``ref``: qpos0 = the T-pose with
  shoulder_abd = 90 deg. Every link frame (body pos/quat, geoms, inertia) is SOMA's unchanged, so link poses at a
  physical pose are identical to v1's (tests/test_sim_body.py checks FK against the raw body.xml).

Native frame: z up, the subject faces -y, left = +x; qpos0 = SOMA's T-pose (palms down, fingers along +-x) with every
link frame aligned with the world. The benchmark's world frame faces +y: the root is turned 180 deg about z
(``WORLD_FROM_NATIVE``); hinge angles are unchanged.

Actuation (CONTRACT.md section 10.5): one position actuator per actuated hinge or tendon, ctrlrange = range (finger
flexion actuators go ``cap_flex / kp`` past it, so a finger closed on an object can squeeze up to its cap), and
direction-dependent torque caps (``forcerange`` = (-cap_neg, +cap_pos), also the joint's ``actuatorfrcrange``) from the
literature, scaled to the subject's profile (``hoigenbench.sim.strength``: age, sex or both sexes, height, body mass;
BODY_JOINTS' caps are c000's, its factor exactly 1.0), times the per-side ``subject.strength``. At run time
``Actuation`` (driven by ``hoigenbench.sim.env``) scales the caps with joint angle and velocity (torque-angle and
Hill-type torque-velocity relations; Anderson et al. 2007, Frey-Law et al. 2012), applies the stiffness channel (kp * s, kv * sqrt(s) per group) and the grip channel
(flexion caps * max(e, 0.05) per finger). Everything it needs is stored in the model (``<custom><numeric hgb_*>``), so a
planning copy loaded from scene.xml behaves the same when stepped with ``physics_step``.

Gravity compensation is routed through the actuators: ``gravcomp="1"`` on every link but the pelvis and the legs,
``actuatorgravcomp`` + ``actuatorfrcrange`` on every hinge, so holding a limb up costs torque. Under limits v3 it
follows the stiffness channel (GRAVCOMP_BY_STIFFNESS): body_gravcomp = min(s, 1) of the body's group, so a relaxed limb
rests its weight on a support. The legs get none: seated,
the seat and floor carry them (compensating them lifted the feet 3 cm off the floor). MuJoCo also applies the links'
compensation to the free root (unclamped), which would lift ~88% of the body's weight off the chair;
``cancel_root_gravcomp`` removes it between mj_step1 and mj_step2 (``hoigenbench.sim.env.physics_step`` does this).

Hands: ``hand="v1"`` keeps body.xml's fingers (hinges ``<Link>_abd`` / ``<Link>_flex``, ranges from body.xml);
``hand="v2"`` replaces everything distal to the wrist joints with ``hoigenbench.sim.hand.build_hand`` (metacarpals,
opposable thumb, tendon-coupled fingers), and ``pads="on"`` adds ``hoigenbench.sim.pads`` soft pads (v2 only).
Colliders: body.xml's (hulls, capsules, spheres; option ``colliders: hull``) or, with ``colliders: capsule`` (body
v3, hand v2 only), capsules fitted to the SOMA-X skin (``hoigenbench.sim.colliders``) on every link.

Sources (ranges, deg): [AAOS] the "AAOS normal" set as tabulated by Greene & Heckman, The Clinical Measurement of
Joint Motion (AAOS, 1994) and Norkin & White (neither book was reachable; the values are reproduced by secondary
sources). It is NOT the 1965 handbook (Joint Motion: Method of Measuring and
Recording): the 1965 lower-limb averages are hip flexion 113, extension 28, abduction 48, adduction 31, IR 35, ER 48;
knee 134; ankle dorsiflexion 18, plantarflexion 48; inversion 33, eversion 18 (Roaas & Andersson 1982, Table 1).
Thoracolumbar 80/25/35/45 and MTP 45/70 were found in no reachable reproduction (unverified). [SOU] Soucie et al., Haemophilia
17:500 (2011); [WP] White & Panjabi, Clinical Biomechanics of the Spine, 2nd ed. (1990) (regional split of the
thoracolumbar ROM); [PAN] Panjabi et al., Spine 13:726 (1988) (cervical split); [LUD] Ludewig et al., J Bone Joint
Surg Am 91:378 (2009) (clavicle). Strength (BODY_JOINTS' caps, peak isometric N m: clinicians/v2/c000, a healthy
60.6-year-old 62.2 kg man: literature values for older men or scaled to its age and size, see each joint; other
subjects: these x hoigenbench.sim.strength.cap_factor ([HAR]'s regressions on age, height and mass), measured by
hoigenbench.validation.strength): [HOL] Holzbaur et al., J Biomech 40:2442 (2007);
[HUG] Hughes et al., Am J Sports Med 27:651 (1999); [VID] Vidt et al., J Biomech 45:334 (2012); [ASK] Askew et al.,
Clin Orthop 222:261 (1987); [DEL] Delp, Grierson & Buchanan, J Biomech 29:1371 (1996); [VAS] Vasavada, Li & Delp, Spine
26:1904 (2001); [MCN] McNeill et al., Spine 5:529 (1980); [AND] Anderson, Madigan & Nussbaum, J Biomech 40:3105 (2007)
(hip/knee/ankle, incl. torque-angle-velocity); [HAR] Harbo et al., Eur J Appl Physiol 112:267 (2012); [GON] Goncalves
et al., PeerJ 9:e11521 (2021) (hip abd/rot); [FON] da Fonseca et al., World J Orthop (2025) (inversion/eversion);
[FL] Frey-Law et al., J Appl Biomech 28:726 (2012) (elbow torque-angle-velocity); [MAY] Mayer et al., Int J Sports Med
15 (1994) (shoulder torque-velocity).
"""
from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..assets import ASSETS_DIR
from ..assets import data_root as _assets_data_root

DEFAULT_DATA_ROOT = ASSETS_DIR      # the vendored subjects (see data_root)
DEFAULT_SUBJECT = {"set": "clinicians", "version": "v2", "id": "c000"}
# native body frame -> world frame: 180 degrees about z (wxyz)
WORLD_FROM_NATIVE = np.array([0.0, 0.0, 0.0, 1.0])
SKIN_RGBA = "0.80 0.66 0.56 1"

D = np.deg2rad

# ---- channels (CONTRACT.md section 10.5) ---------------------------------------------------------------------------
STIFFNESS_GROUPS = ("trunk", "R_arm", "L_arm", "R_hand", "L_hand", "legs")
STIFFNESS_RANGE = (0.2, 1.5)
GRIP_CHANNELS = tuple(f"{p}_{f}" for p in "RL" for f in ("thumb", "index", "middle", "ring", "little"))
GRIP_RANGE = (0.0, 1.0)
GRIP_MIN = 0.05                      # the flexion cap never drops below 5% (a finger can always move)
ECC_GAIN = 0.10                      # eccentric plateau: caps rise to 1.1x when the joint is forced backwards [AND]
ECC_HALF = 0.5                       # rad/s at which half of the eccentric gain is reached
FV_MIN = 0.10                        # floor of the concentric torque-velocity factor

X, Y, Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
NX, NY, NZ = (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)
FV_GENERIC = ((0.85, 0.65), (0.85, 0.65))   # concentric factor at 1 and 3 rad/s, (+ direction, - direction)


@dataclass(frozen=True)
class JDef:
    """One anatomical hinge of a body link (right side / midline; the left side mirrors the axis)."""
    suffix: str
    axis: tuple                      # native body frame (= the parent's frame at the T-pose), positive direction
    range: tuple                     # deg (lo, hi)
    cap: tuple                       # peak isometric torque (N m): (+ direction, - direction)
    ref: float = 0.0                 # deg: the joint value at the T-pose (qpos0)
    angle: tuple = ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0))   # torque-angle (c2, c3 deg, floor) per direction: cap *
                                                        # clip(cos(c2 (q - c3)), floor, 1)  [AND]'s form
    vel: tuple = FV_GENERIC          # torque-velocity: concentric factor at 1 and 3 rad/s, per direction


# Per link stem: hinges in order (proximal first). Ranges: see the module docstring's sources; the thoracolumbar and
# cervical totals [AAOS] are split over the three joints by [WP] / [PAN]'s regional proportions.
BODY_JOINTS: dict[str, list[JDef]] = {
    # trunk: AAOS thoracolumbar flex 80 / ext 25, lateral 35, rotation 45; split lumbar / lower / upper thoracic
    # (flex 50/34/17 %, lateral 27/41/32 %, rotation 11/30/59 % [WP]). Caps: flex 100 / ext 150, lateral 100,
    # rotation 50 ([MCN] men 33.5 y, standing, about L5: flex 149 / ext 210, lateral 143 / 151; scaled for age and
    # mass; rotation: no source). Every joint carries the full moment.
    "Spine1": [JDef("flex", X, (-15, 40), (100, 150)), JDef("lat", NY, (-10, 10), (100, 100)),
               JDef("rot", Z, (-5, 5), (50, 50))],
    "Spine2": [JDef("flex", X, (-10, 27), (100, 150)), JDef("lat", NY, (-15, 15), (100, 100)),
               JDef("rot", Z, (-14, 14), (50, 50))],
    "Chest": [JDef("flex", X, (-8, 15), (100, 150)), JDef("lat", NY, (-12, 12), (100, 100)),
              JDef("rot", Z, (-27, 27), (50, 50))],
    # neck + head: AAOS cervical flex 45 / ext 45, lateral 45, rotation 60; split lower (C5-T1) / mid (C2-C5) / upper
    # (C0-C2) (flex 34/33/33 %, lateral 31/52/16 %, rotation 19/22/58 % [PAN]). Caps [VAS] (men 32 y, 77 kg, about
    # C7-T1) flex 30 / ext 52, lateral 36, rotation 15, scaled: 22 / 40, 27, 11.
    "Neck1": [JDef("flex", X, (-15, 15), (22, 40)), JDef("lat", NY, (-14, 14), (27, 27)),
              JDef("rot", Z, (-12, 12), (11, 11))],
    "Neck2": [JDef("flex", X, (-15, 15), (22, 40)), JDef("lat", NY, (-23, 23), (27, 27)),
              JDef("rot", Z, (-13, 13), (11, 11))],
    "Head": [JDef("flex", X, (-15, 15), (22, 40)), JDef("lat", NY, (-8, 8), (27, 27)),
             JDef("rot", Z, (-35, 35), (11, 11))],
    # clavicle (sternoclavicular): elevation 45 / depression 10 [AAOS]; protraction 15-20 / retraction 25 [AAOS],
    # [LUD]. Caps: shrug/protraction forces of several hundred N at ~0.15 m (unverified scaling): 60/40, 50/50.
    "Shoulder": [JDef("clav_elev", Y, (-10, 40), (60, 40)), JDef("clav_prot", Z, (-25, 20), (50, 50))],
    # glenohumeral: flexion 180 / extension 60 [AAOS] ([SOU] 164); abduction limited to 85 by the Cardan singularity
    # (adduction 40, cross-body); rotation internal 70 / external 90 [AAOS]. Caps: abd 38 / add 55 ([VID] men ~75 y:
    # 31.7 / 54.4; [HOL] young men 74.4 / 93.7 at 60 deg abduction; [HAR]); flex 40 / ext 50, IR 35 / ER 22: no
    # verified source (attributed to [HUG] before; its abstract has no values). Torque-angle: flexion and abduction
    # weaken as the arm rises (UNVERIFIED: "45 -> 36 -> 28 N m at 30/60/90 deg flexion" was attributed to [HUG]);
    # torque-velocity [MAY] 0.81 / 0.70 at 1 / 3 rad/s.
    "Arm": [JDef("shoulder_flex", NX, (-60, 180), (40, 50), angle=((0.6, 0.0, 0.4), (0.0, 0.0, 1.0)),
                 vel=((0.81, 0.70), (0.81, 0.70))),
            JDef("shoulder_abd", Y, (-40, 85), (38, 55), ref=90.0, angle=((0.5, 0.0, 0.5), (0.0, 0.0, 1.0)),
                 vel=((0.81, 0.70), (0.81, 0.70))),
            JDef("shoulder_rot", X, (-90, 70), (35, 22), vel=((0.81, 0.70), (0.81, 0.70)))],
    # elbow 0-150 [AAOS] ([SOU] 143.5); pronation 80 / supination 80 [AAOS] ([SOU] 77.7 / 82.4). Caps: flex 42 /
    # ext 38 ([HOL] young men 79.5 / 60.5, [VID] men ~75 y 53.5 / 46.2, [HAR]); pronation 7 / supination 8 ([ASK]
    # men, mean 43 y: 7.2 / 8.9).
    # Torque-angle and -velocity of the elbow [FL]: peak at 65 deg, flexion 0.9 at 15 and 110 deg, extension 0.76 /
    # 0.86; velocity factors 0.71 / 0.53 (flexion), 0.75 / 0.60 (extension) at 1 / 3 rad/s.
    "ForeArm": [JDef("elbow_flex", Z, (-5, 145), (42, 38), angle=((0.52, 65.0, 0.5), (0.75, 65.0, 0.5)),
                     vel=((0.71, 0.53), (0.75, 0.60))),
                JDef("forearm_pron", X, (-80, 80), (7, 8))],
    # wrist flexion 80 / extension 70, ulnar 30 / radial 20 [AAOS]. Caps: flex 15 / ext 9 ([HOL] young men 25.6 /
    # 14.0, [DEL] young men 12.2 / 7.1, [VID] men ~75 y 13.7 / 11.3), ulnar 8 / radial 9 ([DEL] 9.5 / 11.0).
    "Hand": [JDef("wrist_flex", NY, (-70, 80), (15, 9)), JDef("wrist_dev", NZ, (-20, 30), (8, 9))],
    # hip flexion 120-127 / extension 20 ([AAOS] 1994-era set, [SOU]), abduction 45 / adduction 25 ([AAOS] 1994-era
    # set; NOT the 1965 handbook, whose averages are 113 / 28, 48 / 31), rotation 45/45.
    # Caps: flex 115 / ext 165 ([AND] men 55-65, C1 = torque / (body weight x height) 0.107 / 0.171: 111 / 177 N m
    # at 62 kg x 1.70 m; their men, 87.7 kg, 161 / 257; [HAR]), abd 80 / add 80 ([GON], -24..-34% with age), IR 50
    # / ER 38 (no verified source). Torque-angle and -velocity [AND] (flexion: c2 .712, c3 -11 deg; extension: .922,
    # 67 deg;
    # velocity 0.88/0.63 and 0.84/0.54 at 1/3 rad/s).
    "Leg": [JDef("hip_flex", NX, (-20, 125), (115, 165), angle=((0.712, -11.0, 0.3), (0.922, 67.0, 0.3)),
                 vel=((0.88, 0.63), (0.84, 0.54))),
            JDef("hip_abd", Y, (-25, 45), (80, 80)), JDef("hip_rot", Z, (-45, 45), (50, 38))],
    # knee 0-135 [AAOS] 1994-era set (1965 handbook 134; [SOU] 133). Caps: flex 80 / ext 165 ([AND] men 55-65,
    # C1 0.081 / 0.156: 84 / 161 N m at 62 kg x 1.70 m; [HAR] isometric extension, men 60-69: 230 +- 41 at 81 kg;
    # 179 N m, quoted here before, is Harbo's isokinetic 90 deg/s cell for men 50-59). [AND]: flexion c2 .986, c3 30 deg;
    # extension 1.225, 67 deg; velocity 0.85/0.63 (flex), 0.82/0.58 (ext).
    "Shin": [JDef("knee_flex", X, (-5, 140), (80, 165), angle=((0.986, 30.0, 0.3), (1.225, 67.0, 0.3)),
                  vel=((0.85, 0.63), (0.82, 0.58)))],
    # ankle plantarflexion 50 / dorsiflexion 20 [AAOS] 1994-era set (1965 handbook 48 / 18; [SOU] 49/12), inversion
    # 35 / eversion 15 [AAOS] 1994-era set (1965 handbook 33 / 18). Caps: PF 110
    # / DF 30 ([AND] men 55-65, C1 0.114 / 0.028: 118 / 29 N m at 62 kg x 1.70 m), inversion 28 / eversion 25
    # ([FON] 37/33 isokinetic, scaled; not verified). [AND] (angles as
    # plantarflexion): PF c2 1.444, c3 -32 deg; DF 1.293, +16 deg; velocity 0.65/0.44 and 0.65/0.35.
    "Foot": [JDef("ankle_plantar", X, (-20, 50), (110, 30), angle=((1.444, -32.0, 0.3), (1.293, 16.0, 0.3)),
                  vel=((0.65, 0.44), (0.65, 0.35))),
             JDef("ankle_inv", NY, (-15, 35), (28, 25))],
    # toes (MTP, lumped): flexion 40 / extension 60 ([AAOS] 1st MTP 45/70). Caps 10 / 5 (toe flexors 6-14 N m,
    # Goldmann & Brueggemann, J Anat 221:187 (2012); extension unverified).
    "ToeBase": [JDef("toe_flex", X, (-60, 40), (10, 5))],
}
SIDE_PREFIX = {"Right": "R", "Left": "L"}
# limits v3: torque-angle floors (fraction of the cap) that replace JDef.angle's where [AND]'s cosine fit runs past its
# data. Hip flexion: cos(0.712 (q + 11 deg)) reaches 0 at 115 deg; with body v2's 0.30 floor (40 N m on SMPL-X
# neutral) a seated knee lift (drink_water's chair, hands off the thighs, knee ~90 deg) stops at 96 deg against the
# leg's weight and the v3 passive moment; 0.40 reaches 117 deg (0.50: 127), within the 110-120 deg a healthy adult
# lifts the knee seated (the 1994-era [AAOS] hip flexion 120 deg; the 1965 handbook average is 113; the 110-120 deg
# seated knee lift itself has no verified source). A functional calibration: no verified deep-flexion torque
# data. Body v2 (limits stiff / soft) keeps 0.30, so c000's drink_water v1 results are unchanged.
V3_ANGLE_FLOOR: dict[tuple[str, str], tuple[float | None, float | None]] = {("Leg", "hip_flex"): (0.40, None)}


def _angle_params(st: str, jd: "JDef", limits_v3: bool) -> tuple:
    """ActuatorSpec.angle (c2+, c3+ rad, floor+, c2-, c3- rad, floor-) of a body hinge; limits v3: V3_ANGLE_FLOOR."""
    (c2p, c3p, flp), (c2n, c3n, fln) = jd.angle
    if limits_v3 and (st, jd.suffix) in V3_ANGLE_FLOOR:
        fp, fn = V3_ANGLE_FLOOR[(st, jd.suffix)]
        flp, fln = (flp if fp is None else fp), (fln if fn is None else fn)
    return (c2p, D(c3p), flp, c2n, D(c3n), fln)
# PD gains per link stem (v1's: stiff enough to hold the pose and a 0.5 kg load to < 1 deg, damping ~critical or
# above, stable at 2 ms with implicitfast, also at stiffness 1.5)
GAINS: dict[str, tuple[float, float]] = {
    "Spine1": (800, 40), "Spine2": (800, 40), "Chest": (800, 40), "Neck1": (150, 8), "Neck2": (150, 8),
    "Head": (80, 4), "Shoulder": (400, 20), "Arm": (250, 15), "ForeArm": (150, 8), "Hand": (40, 2),
    "Leg": (1000, 50), "Shin": (800, 40), "Foot": (300, 15), "ToeBase": (40, 2),
}
TRUNK_STEMS = ("Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head")
ARM_STEMS = ("Shoulder", "Arm", "ForeArm", "Hand")
LEG_STEMS = ("Leg", "Shin", "Foot", "ToeBase")

# v1 fingers (hand="v1"): ranges from body.xml (normal active ranges of healthy adults). Flexion caps: a
# fingertip force of ~40 N needs ~3 Nm at the MCP, ~1.5 at the PIP, ~0.7 at the DIP; extension caps 1/3 of flexion
# (extensor cross-section ~1/3 of the flexors': Brand & Hollister, Clinical Mechanics of the Hand, 1999).
_F = dict
FINGER_JOINTS: dict[str, dict] = {
    "Thumb1_abd": _F(kp=4.0, kv=0.2, cap=(2.5, 2.5)),
    "Thumb1_flex": _F(kp=4.0, kv=0.2, cap=(3.0, 1.0)),
    "Thumb2_flex": _F(kp=3.0, kv=0.15, cap=(2.0, 0.7)),
    "Thumb3_flex": _F(kp=1.5, kv=0.08, cap=(0.8, 0.3)),
    "2_abd": _F(kp=1.5, kv=0.08, cap=(0.7, 0.7)),
    "2_flex": _F(kp=3.0, kv=0.15, cap=(3.0, 1.0)),
    "3_flex": _F(kp=2.0, kv=0.1, cap=(1.5, 0.5)),
    "4_flex": _F(kp=1.2, kv=0.06, cap=(0.7, 0.25)),
}
V1_FINGER = {"Thumb": "thumb", "Index": "index", "Middle": "middle", "Ring": "ring", "Pinky": "little"}

# ---- contact parameters ----------------------------------------------------------------------------------------
# Body geoms: friction 1.0 (MuJoCo takes the max of the pair), condim 3. v1 hands: condim 4 with a torsional
# coefficient so a pad resists spin, skin friction 1.2 (dry skin on plastic/glass 0.5-1.5); see tests/test_sim_grasp.py.
# The v2 hand sets its own (hoigenbench.sim.hand.SKIN). These are `contact: v2`; `contact: v3` takes the sets in
# hoigenbench.sim.contact_model (derived from fingerpad measurements).
BODY_CONTACT = dict(friction="1.0 0.005 0.0001", condim="3")
HAND_CONTACT = dict(friction="1.2 0.01 0.0002", condim="4")
GRAVCOMP_SKIP = LEG_STEMS            # link stems without gravity compensation (see docstring)
# limits v3: each gravity-compensated body's compensation = min(stiffness of its group, 1). With full compensation a
# limb held at ctrl = q never rests its weight: a straight arm lowered onto the table put 0.0 N on it at stiffness 1.0
# and 0.2 alike (an external review's audit), and "stiffness 0.2" never relaxed. At s >= 1
# (the default) nothing changes; at s = 0.2 the servos carry 20 % of the limb's weight and the support the rest.
GRAVCOMP_BY_STIFFNESS = True


def data_root() -> Path:
    return _assets_data_root()


def body_dir(subject: dict | None = None) -> Path:
    """The subject's folder (body.xml, subject.json): data_root()/people/<set>/<version>/<id>; SMPL-X subjects (set
    "smplx") are generated locally into hoigenbench/assets/people/smplx/ on first use (hoigenbench.sim.smplx_body)."""
    s = {**DEFAULT_SUBJECT, **(subject or {})}
    if s["set"] == "smplx":
        from . import smplx_body
        return smplx_body.ensure(s)
    return data_root() / "people" / s["set"] / s["version"] / s["id"]


def subject_joint_refs(subject: dict | None) -> dict[str, float]:
    """{hinge suffix: deg} hinge values at the subject's qpos0 that differ from BODY_JOINTS' refs, from subject.json
    `rest_pose.joint_refs` (generated SMPL-X bodies, whose rest legs are abducted 4 deg: hip_abd, ankle_inv), so the
    joint angles stay anatomical (hip abduction 0 = the vertical thigh). SOMA subjects have none: {}."""
    try:
        js = json.loads((body_dir(subject) / "subject.json").read_text())
    except (OSError, ValueError):
        return {}
    return {str(k): float(v) for k, v in ((js.get("rest_pose") or {}).get("joint_refs") or {}).items()}


def stem(link: str) -> str:
    return link.removeprefix("Left").removeprefix("Right")


def side_of(link: str) -> str | None:
    return "Left" if link.startswith("Left") else "Right" if link.startswith("Right") else None


def side(link: str) -> int:
    """+1 right / midline, -1 left."""
    return -1 if link.startswith("Left") else 1


def is_hand_link(link: str) -> bool:
    return re.fullmatch(r"(Left|Right)Hand(\w*)", link) is not None


def mirror_axis(axis, left: bool) -> tuple:
    """A hinge axis (a pseudovector) mirrored through the body's sagittal plane x = 0: (ax, -ay, -az)."""
    a = tuple(float(v) for v in axis)
    return (a[0], -a[1], -a[2]) if left else a


def joint_name(link: str, suffix: str) -> str:
    s = side_of(link)
    return f"{SIDE_PREFIX[s]}_{suffix}" if s else f"{link}_{suffix}"


def stiffness_group(link: str) -> str:
    st, s = stem(link), side_of(link)
    if st in TRUNK_STEMS:
        return "trunk"
    if st in LEG_STEMS:
        return "legs"
    p = SIDE_PREFIX[s]
    return f"{p}_arm" if st in ARM_STEMS else f"{p}_hand"


@dataclass
class JointSpec:
    name: str
    link: str                  # the MuJoCo body the hinge moves
    kind: str                  # "body" | "finger" (v1 hand) | "hand" (v2 hand)
    range: tuple[float, float]  # rad
    kp: float
    kv: float
    cap: float                 # max(cap_pos, cap_neg), for summaries
    finger: bool
    cap_pos: float = 0.0       # N m in the + direction (flexion, ...)
    cap_neg: float = 0.0       # N m (magnitude) in the - direction
    actuated: bool = True      # False: tendon-coupled (driven through a tendon actuator)
    group: str = ""
    grip: str | None = None
    axis: tuple = ()
    ref: float = 0.0


@dataclass
class ActuatorSpec:
    name: str
    kind: str                  # "joint" | "tendon"
    target: str                # joint or tendon name
    ctrlrange: tuple[float, float]
    kp: float
    kv: float
    cap_pos: float             # forcerange = (-cap_neg, cap_pos)
    cap_neg: float
    group: str
    grip: str | None = None
    angle: tuple = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)   # c2+, c3+ (rad), floor+, c2-, c3-, floor-
    vel: tuple = (0.0, 0.0, 0.0, 0.0)               # b+, c+, b-, c-: concentric factor (1 + b w) / (1 + c w)
    ecc: float = 0.0           # eccentric gain (ECC_GAIN for body joints, 0 for fingers)

    def meta(self) -> dict:
        return {"name": self.name, "kind": self.kind, "target": self.target,
                "range": [float(self.ctrlrange[0]), float(self.ctrlrange[1])], "kp": float(self.kp),
                "kv": float(self.kv), "cap_flex": float(self.cap_pos), "cap_ext": float(self.cap_neg),
                "group": self.group, "grip_channel": self.grip}


@dataclass
class Body:
    subject: dict
    path: Path
    mass_kg: float
    stature_m: float
    link_names: list[str]
    link_parents: list[int]
    joints: list[JointSpec]    # skeletal hinges (actuated and tendon-coupled), not pad joints
    assets_xml: str            # children of <asset>
    body_xml: str              # the <body name="Hips"> element (root placed via root_pos / root_quat)
    contact_xml: str           # children of <contact>
    actuator_xml: str          # children of <actuator>
    excludes: list[tuple[str, str]] = field(default_factory=list)
    actuators: list[ActuatorSpec] = field(default_factory=list)
    tendon_xml: str = ""       # children of <tendon>
    equality_xml: str = ""     # children of <equality>
    default_xml: str = ""      # children of <default>
    custom_xml: str = ""       # children of <custom> (the actuation metadata, see Actuation)
    entity_map: dict[str, str] = field(default_factory=dict)   # non-link body -> entity (metacarpals, pads)
    pad_bodies: list[str] = field(default_factory=list)
    hand: str = "v1"
    pads: str = "off"
    strength: dict = field(default_factory=lambda: {"right": 1.0, "left": 1.0})
    relaxed_hand: dict[str, float] = field(default_factory=dict)   # joint/tendon-actuator name -> relaxed value
    hand_parts: dict = field(default_factory=dict)
    pad_parts: Any = None
    exclude_source: dict = field(default_factory=dict)   # (a, b) sorted -> body.xml | hand | pads | pose | selfcol_v3:..
    selfcol: Any = None        # selfcol v3: hoigenbench.sim.selfcollision.SelfcolSpec (pairs, table); None = v2
    limits: str = "soft"        # the joint-limit option used (hand.LIMIT_CHOICES)
    options: dict = field(default_factory=dict)   # the body-v3 options used (body_options())

    @property
    def joint_names(self) -> list[str]:
        return [j.name for j in self.joints]

    @property
    def actuator_names(self) -> list[str]:
        return [a.name for a in self.actuators]


def _fmt(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.atleast_1d(v))


def _fv_coeffs(f1: float, f3: float) -> tuple[float, float]:
    """(b, c) of the concentric torque-velocity factor (1 + b w) / (1 + c w) through f(1) = f1, f(3) = f3 (the
    rational form of Hill's / [AND]'s relation)."""
    c = (f3 + 2.0 - 3.0 * f1) / (3.0 * (f1 - f3))
    b = f1 - 1.0 + f1 * c
    return b, c


def hand_option(spec_body: dict | None) -> tuple[str, str]:
    b = spec_body or {}
    hand = str(b.get("hand", "v1")).lower()
    pads = b.get("pads", "off")
    pads = "on" if pads in (True, "on", "On", "true", "yes", 1) else "off"
    if hand not in ("v1", "v2", "v3"):
        raise ValueError(f"body.hand must be v1, v2 or v3, not {hand!r}")
    return hand, pads


# Body v3 options (docs/CONTRACT.md section 10.5): one key per option group, read from task.yaml `body:` and passed through
# load_body -> build_hand as `options`. The first value of each tuple is the default (= body v2, unchanged).
BODY_OPTION_CHOICES: dict[str, tuple[str, ...]] = {
    "colliders": ("hull", "capsule"),     # convex hulls + capsules (v2) | capsules fitted to the skin (v3)
    "contact": ("v2", "v3"),              # friction / condim / pad layout
    "selfcol": ("v2", "v3"),              # self-collision filtering (excludes) and contact stiffness
    "dynamics": ("v2", "v3"),             # joint armature / damping / servo kv (v2: body.xml's uniform armature 0.02,
                                          # damping 2; 20 Hz finger servos) | v3: per joint (JOINT_DYNAMICS_V3)
    # (2026-11-13; OFF by default):
    "impedance": ("v3", "v4"),            # v3: the dynamics option's servos as they are | v4 (needs dynamics v3): human
                                          # joint stiffness kp(s) (joint_dynamics.K_V4, FINGER_V4) + the internal-model
                                          # torque feed-forward (servo.InternalModel) instead of gravcomp and the lead
    "grip_floor": ("0.05", "0.02", "0.01"),   # the grip channel's floor (GRIP_MIN): max(e, floor) x the flexion cap
}
# Standing body (2026-11-14; hoigenbench.sim.stance; OFF by default). Kept out of BODY_OPTION_CHOICES so a
# seated body's options (info["body"], the workspace's task.yaml) stay exactly as they were: these keys appear in
# body_options() only when set to a non-default value.
STANCE_OPTION_CHOICES: dict[str, tuple[str, ...]] = {
    "stance": ("seated", "standing"),     # standing: feet planted, the balance controller in the body (stance.Balance)
    "sway": ("off", "on"),                # standing only: physiological postural sway (stance.SWAY_TORQUE, seeded)
    "balance": ("v1", "v2"),              # standing only: v2 = required-COP stance monitor (hand
                                          # loads counted), fall = descent speed / trunk on the floor (no 0.15 m drop
                                          # rule: squats allowed), fore-aft + sideways lean without overshoot, CPA;
                                          # stance.py "balance v2". v1 = the original controller and monitor, unchanged
    "ankle_ff": ("off", "on"),            # OPT-IN (2026-11-25; standing + balance v2): on = the ankle servos' setpoint follows
                                          # the ankle angle the COMMANDED hip / knee / trunk posture needs to keep the COM on
                                          # the balance reference (efference copy; stance.py "ankle_ff"): a heels-down squat.
                                          # off = the setpoint only yields to the measured angle (YIELD_TAU_S)
}


# Body v4 (2026-11-21). Same convention as STANCE_OPTION_CHOICES: a key
# appears in body_options() only when it differs from its default (the tuple's first value). v4 is the default; the
# pre-v4 body is `body: {shoulder: v3, legs: v3}`.
V4_OPTION_CHOICES: dict[str, tuple[str, ...]] = {
    "shoulder": ("v4", "v3"),             # DEFAULT v4 since 2026-11-21. v3: the clavicle hinges pivot at SMPL-X's collar joint (47 mm off the
                                          # midline, 56 mm below the GH centre) | v4: at the sternoclavicular joint
                                          # (SC_* below), the elevation axis perpendicular to the rest clavicle
    "legs": ("v4", "v3"),                 # DEFAULT v4 since 2026-11-21. standing only: v3 = the original stance (stance.standing) | v4: the standing
                                          # rest pose without the knee/shin-on-shin contact (stance.py "legs v4")
    "ankle": ("soucie", "wb"),            # OPT-IN (2026-11-25; limits v3 only): dorsiflexion limit = soucie: 12.7-13.8 deg passive
                                          # goniometry | wb: 39 deg weight-bearing lunge, knee flexed (joint_limits [BAU])
    "chest": ("v4", "overhead"),          # OPT-IN (2026-11-21): overhead = the chest's shoulder-top hulls trimmed clear
                                          # of the raised arm (colliders.chest_overhead_pieces; trunk-hull subjects only)
    "fingers": ("v3", "v4"),              # OPT-IN (2026-11-26; hand v4): v4 = a finger flexor working at its
                                          # force cap keeps a force-dependent joint stiffness (hoigenbench.sim.finger_srs;
                                          # Milner & Franklin 1998) instead of being a constant torque. Needs dynamics v3
}
# The sternoclavicular (SC) rotation centre, sourced (body v4):
# [KB] Klein Breteler, Spoor & van der Helm, J Biomech 32:1191 (1999), Tab 3 (cadaver, upright, arm hanging): SC
#      rotation centre 22.5 mm lateral of the incisura jugularis (IJ); GH centre 141 mm lateral, 10 mm below and 57 mm
#      behind the SC centre; GH 163.7 mm from the midline.
# [MOBL] Holzbaur, Murray & Delp, Ann Biomed Eng 33:829 (2005) model (also Seth et al. 2016): SC 25.5 mm lateral of
#      IJ; GH 145 mm lateral, 14 mm below and 24 mm behind the SC; GH 170 mm from the midline.
# [LUD] Ludewig et al., JBJS Am 91:378 (2009), Tab I (n = 12, relaxed standing, arm at side): clavicle retraction
#      19.2 deg, elevation 5.9 deg (ISB; the SC->AC line).
SC_LATERAL_M = 0.024           # SC centre from the midline: mean of [KB] 22.5 and [MOBL] 25.5 mm (not scaled)
SC_ABOVE_GH_M = 0.012          # SC centre above the GH centre: mean of [KB] 10 and [MOBL] 14 mm (x body scale)
SC_AHEAD_OF_GH_M = 0.0405      # SC centre in front of the GH centre: mean of [KB] 57 and [MOBL] 24 mm (x body scale)
SC_GH_LATERAL_REF_M = 0.1669   # the two models' GH distance from the midline (163.7, 170): body scale = GH_x / this
CLAV_RETRACTION_DEG = 19.2     # [LUD] rest retraction: the elevation axis is horizontal, perpendicular to the clavicle
CLAV_ELEVATION_DEG = 5.9       # [LUD] rest elevation (a check of the SC->AC line; ISB's elevation axis is horizontal)


def sc_pivot(shoulder_el: ET.Element, arm_el: ET.Element) -> tuple[tuple, tuple, dict]:
    """Body v4: the clavicle hinges' pivot in a (right or left) Shoulder link's frame and the right-side elevation
    axis (mirror_axis makes the left one). Positions come from body.xml: the Shoulder link's offset from the Chest
    (on the midline, frames world-aligned at rest; native x = left, y = back, z = up) and the GH centre (the Arm
    link's origin). Returns (pos, elev_axis_right, info)."""
    sh = np.array([float(v) for v in shoulder_el.get("pos", "0 0 0").split()])
    gh = np.array([float(v) for v in arm_el.get("pos", "0 0 0").split()])          # in the Shoulder frame
    sgn = 1.0 if sh[0] > 0 else -1.0                                               # +1 left, -1 right
    gh_mid = abs(sh[0] + gh[0])                                                    # GH from the midline
    scale = gh_mid / SC_GH_LATERAL_REF_M
    pos = np.array([sgn * SC_LATERAL_M - sh[0], gh[1] - SC_AHEAD_OF_GH_M * scale, gh[2] + SC_ABOVE_GH_M * scale])
    r = np.deg2rad(CLAV_RETRACTION_DEG)
    axis = (float(np.sin(r)), float(np.cos(r)), 0.0)
    v = gh - pos
    info = {"scale": scale, "pivot_from_collar_mm": (pos * 1000).round(1).tolist(),
            "gh_from_pivot_mm": (v * 1000).round(1).tolist(),
            "gh_slope_deg": float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))),
            "gh_retraction_deg": float(np.degrees(np.arctan2(v[1], abs(v[0]))))}
    return tuple(float(x) for x in pos), axis, info


def v4_env_defaults() -> dict[str, str]:
    """HGB_BODY_DEFAULTS="shoulder=v4,legs=v4": V4_OPTION_CHOICES defaults for this process (testing a default flip
    on every run path: hgb run, run_ref.py, workers). Unset = the code defaults. A task.yaml key still wins."""
    out = {}
    for kv in filter(None, os.environ.get("HGB_BODY_DEFAULTS", "").replace(" ", "").split(",")):
        k, _, v = kv.partition("=")
        if k not in V4_OPTION_CHOICES or v not in V4_OPTION_CHOICES[k]:
            raise ValueError(f"HGB_BODY_DEFAULTS: {kv!r} (keys {tuple(V4_OPTION_CHOICES)})")
        out[k] = v
    return out


def body_options(spec_body: dict | None = None) -> dict[str, str]:
    """The body-v3 options of a task.yaml `body:` block (or a load_body `options` dict), validated, defaults filled.
    STANCE_OPTION_CHOICES' keys are included only when not at their default."""
    b = spec_body or {}
    out = {}
    for k, choices in BODY_OPTION_CHOICES.items():
        v = str(b.get(k, choices[0])).lower()
        if v not in choices:
            raise ValueError(f"body.{k} must be one of {choices}, not {v!r}")
        out[k] = v
    env_def = v4_env_defaults()
    for k, choices in {**STANCE_OPTION_CHOICES, **V4_OPTION_CHOICES}.items():
        v = str(b.get(k, env_def.get(k, choices[0]))).lower()
        if v not in choices:
            raise ValueError(f"body.{k} must be one of {choices}, not {v!r}")
        if v != choices[0]:
            out[k] = v
    if out.get("sway") == "on" and out.get("stance") != "standing":
        raise ValueError("body.sway: on needs body.stance: standing")
    if out.get("ankle_ff") == "on" and out.get("balance") != "v2":
        raise ValueError("body.ankle_ff: on needs body.balance: v2")
    if out.get("balance") == "v2" and out.get("stance") != "standing":
        raise ValueError("body.balance: v2 needs body.stance: standing")
    return out


# Named bodies (docs/CONTRACT.md section 10.5). task.yaml `body: {preset: v3}` = BODY_PRESETS["v3"], with the
# block's explicit keys on top (`body: {preset: v3, limits: stiff}`). A task.yaml override whose `body:` names a preset
# replaces the task's whole block (merge_body), so `overrides={"body": {"preset": "v3"}}` gives body v3 on any task.
# "v2" is drink_water's body v2 (task.yaml: hand v2, pads on, limits stiff, the rest at the defaults).
BODY_PRESETS: dict[str, dict[str, str]] = {
    "v2": {"hand": "v2", "pads": "on", "colliders": "hull", "contact": "v2", "selfcol": "v2", "limits": "stiff",
           "dynamics": "v2"},
    "v3": {"hand": "v3", "pads": "on", "colliders": "capsule", "contact": "v3", "selfcol": "v3", "limits": "v3",
           "dynamics": "v3"},
    # OPT-IN (2026-11-26): preset v3 + hand v4 (fingers: v4). Not a default; `body: {preset: v3h4}`.
    "v3h4": {"hand": "v3", "pads": "on", "colliders": "capsule", "contact": "v3", "selfcol": "v3", "limits": "v3",
             "dynamics": "v3", "fingers": "v4"},
}
BODY_KEYS = ("hand", "pads", "limits", *BODY_OPTION_CHOICES)     # every key a `body:` block may set (+ preset)


def resolve_body(spec_body: dict | None) -> dict:
    """A task.yaml `body:` block with its `preset` expanded: BODY_PRESETS[preset], then the block's other keys on
    top; no `preset` key in the result. A block without a preset comes back as a copy. Unknown keys raise (a typo
    would otherwise silently build body v2)."""
    b = dict(spec_body or {})
    bad = sorted(set(b) - {"preset", *BODY_KEYS, *STANCE_OPTION_CHOICES, *V4_OPTION_CHOICES})
    if bad:
        raise ValueError(f"unknown task.yaml body key(s) {bad}; known: preset, {', '.join(BODY_KEYS)}, "
                         f"{', '.join(STANCE_OPTION_CHOICES)}")
    name = b.pop("preset", None)
    if name is None or str(name).lower() in ("", "none"):
        return b
    name = str(name).lower()
    if name not in BODY_PRESETS:
        raise ValueError(f"body.preset must be one of {tuple(BODY_PRESETS)}, not {name!r}")
    return {**BODY_PRESETS[name], **b}


def merge_body(base: dict | None, override: dict | None) -> dict:
    """task.yaml's `body:` block with an override's on top, key by key, except that an override naming a `preset`
    replaces the whole block (the preset sets every key; the override's own keys still win over it)."""
    override = dict(override or {})
    if override.get("preset") is not None:
        return override
    return {**(base or {}), **override}


def load_body(subject: dict | None = None, root_pos=(0.0, 0.0, 0.95), root_quat=WORLD_FROM_NATIVE,
              extra_excludes: list[tuple[str, str]] = (), hand_contact: dict | None = None,
              body_contact: dict | None = None, gain_scale: dict | None = None,
              gravcomp_skip: tuple[str, ...] = GRAVCOMP_SKIP, hand: str = "v1", pads: str = "off",
              strength: dict | None = None, limits: str | None = None, options: dict | None = None,
              selfcol_allow: dict | None = None, dt: float | None = None) -> Body:
    """Read body.xml and return its MJCF pieces with anatomical hinges, actuators, ranges, caps, gravcomp, contact
    parameters, and (hand="v2", pads="on") the new hand and its soft pads.

    `extra_excludes`: body pairs whose contacts are excluded (e.g. pairs that overlap in the seated pose).
    `selfcol_allow`: selfcol v3 only: {(geom_a, geom_b): overlap m} in the initial pose (poses.py), checked with that
    allowance instead of excluded (hoigenbench.sim.selfcollision).
    `hand_contact` / `body_contact`: geom attribute overrides. `gain_scale`: {"kp": s, "kv": s} multipliers.
    `strength`: {"right": s, "left": s} cap multipliers for each side's arm, hand and leg (default subject.strength).
    `options`: body-v3 options (BODY_OPTION_CHOICES; body_options() fills the defaults = body v2).
    `dt`: the scene's physics step (impedance v4 sizes the numerical armature for it; ignored otherwise: dynamics v3's
    armature is sized for joint_dynamics.DT_REF = 2 ms)."""
    options = body_options(options)
    # impedance v4 (joint_dynamics.K_V4, servo.InternalModel): human kp(s) and the internal-model
    # torque feed-forward instead of MuJoCo's gravity compensation (no gravcomp on the links or the hand)
    imp_v4 = options.get("impedance") == "v4"
    if imp_v4 and options.get("dynamics") != "v3":
        raise ValueError("body.impedance: v4 needs body.dynamics: v3 (preset v3 has it)")
    from . import joint_dynamics as _JDY
    h_arm = float(dt) if (imp_v4 and dt) else _JDY.DT_REF    # the step the numerical armature is sized for
    hand_v4: dict[str, tuple] = {}                         # impedance v4: hand actuators' servo data (armature below)
    subject = {**DEFAULT_SUBJECT, **(subject or {})}
    strength = {"right": 1.0, "left": 1.0, **(subject.get("strength") or {}), **(strength or {})}
    # joint limits v3 (hoigenbench.sim.joint_limits): age/sex-adjusted ranges, coupled limits, passive torques
    limits_v3 = str(limits or os.environ.get("HGB_BODY_LIMITS", "soft")).lower() == "v3"
    v3_ranges: dict = {}
    if limits_v3:
        from . import joint_limits as JL
        v3_ranges = JL.v3_body_ranges(subject, ankle=options.get("ankle", V4_OPTION_CHOICES["ankle"][0]))
    st_side = {"Right": float(strength["right"]), "Left": float(strength["left"]), None: 1.0}
    from .strength import cap_factor, grip_factor, thumb_factor   # per-subject caps; c000 = BODY_JOINTS
    gf, tf = grip_factor(subject), thumb_factor(subject)   # v1 fingers (the v2 hand applies them in hand.build_hand)
    if hand not in ("v1", "v2", "v3"):
        raise ValueError(f"hand must be 'v1', 'v2' or 'v3', not {hand!r}")
    if pads == "on" and hand == "v1":
        raise ValueError("pads='on' needs hand='v2' or 'v3' (the pads anchor on the v2 hand)")
    hand_v2 = hand in ("v2", "v3")        # v3 = the v2 hand with hand.THUMB_V3's thumb kinematics
    capsules = None                       # colliders: capsule: {link: capsules in the link frame}
    if options["colliders"] == "capsule":
        if not hand_v2:
            raise ValueError("colliders='capsule' needs hand='v2' or 'v3' (the v1 hand keeps body.xml's palm hull)")
        from . import colliders as colliders_mod
        capsules = colliders_mod.body_colliders(subject, chest=options.get("chest", "v4"))   # capsules; trunk pieces where colliders.py gives them
    d = body_dir(subject)
    path = d / "body.xml"
    joint_refs = subject_joint_refs(subject)       # per-subject hinge values at qpos0 (SMPL-X: legs abducted 4 deg)
    if not path.exists():
        raise FileNotFoundError(f"no body.xml for subject {subject} at {path} (vendored: clinicians/v2; "
                                f"SMPL-X: set smplx, version v1_1, id neutral | male | female)")
    root = ET.parse(path).getroot()
    from . import contact_model as _cm                     # body option contact (v2 = the constants above)
    hand_contact = {**_cm.hand_contact(options["contact"], HAND_CONTACT), **(hand_contact or {})}
    body_contact = {**_cm.body_contact(options["contact"], BODY_CONTACT), **(body_contact or {})}
    gs = {"kp": 1.0, "kv": 1.0, **(gain_scale or {})}

    hips = root.find("worldbody/body")
    assert hips is not None and hips.get("name") == "Hips", "body.xml must start with the Hips body"
    hips.set("pos", _fmt(root_pos))
    hips.set("quat", _fmt(root_quat))
    soma_links = {b.get("name") for b in hips.iter("body")}
    by_name = {b.get("name"): b for b in hips.iter("body")}

    # ---- hand v2: replace everything distal to the wrist joints ------------------------------------------------
    hand_parts: dict = {}
    extra_assets, tendons, equalities, hand_excl = [], [], [], []
    entity_map: dict[str, str] = {}
    hand_bodies: set[str] = set()
    hand_joint_spec: dict[str, dict] = {}
    relaxed: dict[str, float] = {}
    if hand_v2:
        from . import hand as hand_mod

        for s in ("Right", "Left"):
            hp = hand_mod.build_hand(s, subject, pads=(pads == "on"), limits=limits,   # recessed colliders only under real pads
                                     options=options, hand=hand, **({"gravcomp": False} if imp_v4 else {}))
            hand_parts[s] = hp
            hb = by_name[f"{s}Hand"]
            for ch in list(hb):
                if ch.tag in ("geom", "body", "site") or (ch.tag == "inertial" and hp.palm_inertial_xml):
                    hb.remove(ch)
            if hp.palm_inertial_xml:
                hb.insert(0, ET.fromstring(hp.palm_inertial_xml))
            frag = ET.fromstring(f"<frag>{hp.palm_children_xml}</frag>")
            for ch in frag:
                hb.append(ch)
            for b in hb.iter("body"):
                if b is not hb:
                    hand_bodies.add(b.get("name"))
            extra_assets.append(hp.assets_xml)
            tendons.append(hp.tendon_xml)
            equalities.append(hp.equality_xml)
            hand_excl += [tuple(p) for p in (hp.excludes or _parse_excludes(hp.contact_xml))]
            entity_map.update({k: v for k, v in hp.entity_map.items() if k != v})
            for j in hp.joints:
                hand_joint_spec[j["name"]] = {**j, "side": s}
            relaxed.update(hp.relaxed_pose)
    else:
        for k, v in V1_FINGER_REST.items():
            for s in ("Right", "Left"):
                relaxed[f"{s}Hand{k}"] = v

    # ---- pads ---------------------------------------------------------------------------------------------------
    pad_parts = None
    pad_bodies: list[str] = []
    pad_excl: list[tuple[str, str]] = []
    default_xml = ""
    if pads == "on":
        from . import pads as pads_mod

        anchors = [a for s in ("Right", "Left") for a in hand_parts[s].pad_anchors]
        pad_parts = pads_mod.build_pads(anchors, _cm.pad_params(options["contact"]))
        names_now = {b.get("name"): b for b in hips.iter("body")}
        for anchor, xml in pad_parts.children_xml.items():
            frag = ET.fromstring(f"<frag>{xml}</frag>")
            for ch in frag:
                names_now[anchor].append(ch)
                for b in ch.iter("body"):
                    pad_bodies.append(b.get("name"))
                    if imp_v4:   # impedance v4: no gravcomp on the pads either; the internal model carries their 2 g
                        b.attrib.pop("gravcomp", None)   # (v4-fix; with it they were held twice, 36 g over 14 bodies)
        entity_map.update(pad_parts.entity_map)
        pad_excl = _parse_excludes(pad_parts.contact_xml)
        default_xml = pad_parts.default_xml
    pad_set = set(pad_bodies)

    # ---- walk the tree: joints, gravcomp, contact attributes, links, actuators -----------------------------------
    link_names, link_parents, joints, acts = [], [], [], []
    mass = 0.0
    # joint dynamics v3 (hoigenbench.sim.joint_dynamics): {actuator: (rel_lo, rel_hi, passive damping)}, {hinge: c_max}
    from . import joint_dynamics as JDY
    dyn_v3 = options.get("dynamics") == "v3"
    dyn_act: dict[str, tuple[float, float, float]] = {}
    dyn_cmax: dict[str, float] = {}
    dyn_floor: dict[str, float] = {}       # joint_dynamics.ARMATURE_FLOOR per hinge

    shoulder_v4 = options.get("shoulder", V4_OPTION_CHOICES["shoulder"][0]) == "v4"
    sc_info: dict[str, dict] = {}

    def body_joint_xml(js: JointSpec, armature: str, damping: str, pos=None) -> ET.Element:
        a = {"name": js.name, "type": "hinge", "axis": _fmt(js.axis), "limited": "true", "range": _fmt(js.range),
             "armature": armature, "damping": damping, "actuatorgravcomp": "true", "actuatorfrclimited": "true",
             "actuatorfrcrange": _fmt((-js.cap_neg, js.cap_pos))}
        if js.ref:
            a["ref"] = f"{js.ref:.9g}"
        if pos is not None:
            a["pos"] = _fmt(pos)
        if limits_v3 and JL.BODY_LIMIT_SOLREF:
            a["solreflimit"], a["solimplimit"] = JL.BODY_LIMIT_SOLREF, JL.BODY_LIMIT_SOLIMP
        return ET.Element("joint", a)

    def walk(el: ET.Element, parent_link: int):
        nonlocal mass
        name = el.get("name")
        is_pad = name in pad_set
        is_link = name in soma_links and not is_pad
        idx = parent_link
        if is_link:
            idx = len(link_names)
            link_names.append(name)
            link_parents.append(parent_link)
        inert = el.find("inertial")
        mass += float(inert.get("mass")) if inert is not None else 0.0
        st, sd = stem(name), side_of(name)
        if is_pad:
            for c in el.findall("body"):
                walk(c, idx)
            return
        if parent_link >= 0 and st not in gravcomp_skip and name not in hand_bodies and not imp_v4:
            el.set("gravcomp", "1")
        if st in BODY_JOINTS and name in soma_links:
            # anatomical hinges replace body.xml's x/y/z triplet
            old = el.findall("joint")
            arm = old[0].get("armature", "0.02") if old else "0.02"
            dmp = old[0].get("damping", "2") if old else "2"
            for j in old:
                el.remove(j)
            kp, kv = GAINS[st]
            grp = stiffness_group(name)
            jpos, axis_over = None, {}
            if shoulder_v4 and st == "Shoulder":       # body v4: the clavicle pivots at the SC joint (sc_pivot)
                arm_el = next(c for c in el.findall("body") if stem(c.get("name", "")) == "Arm")
                jpos, ax_e, sc_info[name] = sc_pivot(el, arm_el)
                axis_over = {"clav_elev": ax_e}
            for k, jd in enumerate(BODY_JOINTS[st]):
                sf = cap_factor(st, subject, jd.suffix)          # the subject's profile (1.0 for c000)
                cp, cn = jd.cap[0] * sf * st_side[sd], jd.cap[1] * sf * st_side[sd]
                rd = v3_ranges[(st, jd.suffix)]["range"] if (st, jd.suffix) in v3_ranges else jd.range
                kp_j, kv_j, dmp_j = kp, kv, dmp
                if dyn_v3:      # joint dynamics v3 (joint_dynamics): passive damping, kv = kp tau - passive
                    kp_j = JDY.lookup(JDY.KP, st, jd.suffix, kp)
                    pas = JDY.lookup(JDY.PASSIVE_DAMPING, st, jd.suffix, float(dmp))
                    rlo = JDY.lookup(JDY.REL_LO, st, jd.suffix, JDY.REL_LO_DEFAULT)
                    rhi = JDY.lookup(JDY.REL_HI, st, jd.suffix, JDY.REL_HI_DEFAULT)
                    tau_j = JDY.lookup(JDY.TAU, st, jd.suffix, JDY.TAU_DEFAULT)
                    k4 = JDY.k_v4(st, jd.suffix) if imp_v4 else None
                    if k4 is not None:                  # impedance v4: human anchors (K at s = 0.2 / 1 / 1.5)
                        kp_j, rlo, rhi = k4
                    kv_j, c_max = JDY.servo(kp_j, tau_j, pas, rhi)
                    dmp_j = f"{pas:.9g}"
                    dyn_act[joint_name(name, jd.suffix)] = (rlo, rhi, pas)
                    dyn_cmax[joint_name(name, jd.suffix)] = c_max
                    dyn_floor[joint_name(name, jd.suffix)] = JDY.lookup(JDY.ARMATURE_FLOOR, st, jd.suffix, 0.0) \
                        if not imp_v4 else JDY.armature_floor_v4(st, jd.suffix, h_arm)
                js = JointSpec(name=joint_name(name, jd.suffix), link=name, kind="body",
                               range=(D(rd[0]), D(rd[1])), kp=kp_j, kv=kv_j, cap=max(cp, cn), finger=False,
                               cap_pos=cp, cap_neg=cn, group=grp,
                               axis=mirror_axis(axis_over.get(jd.suffix, jd.axis), sd == "Left"),
                               ref=float(D(joint_refs.get(jd.suffix, jd.ref))))
                el.insert(k, body_joint_xml(js, arm, dmp_j, jpos))
                joints.append(js)
                (bp, cp_), (bn, cn_) = _fv_coeffs(*jd.vel[0]), _fv_coeffs(*jd.vel[1])
                acts.append(ActuatorSpec(name=js.name, kind="joint", target=js.name, ctrlrange=js.range,
                                         kp=kp_j * gs["kp"], kv=kv_j * gs["kv"], cap_pos=cp, cap_neg=cn, group=grp,
                                         angle=_angle_params(st, jd, limits_v3),
                                         vel=(bp, cp_, bn, cn_), ecc=ECC_GAIN))
            if hand_v2 and st == "Hand":
                hp = hand_parts[sd]
                for a in hp.actuators:
                    if imp_v4 and "rel_lo" in a:       # impedance v4: finger kp at [MF98]'s range (FINGER_V4); kv
                        r, rlo4, rhi4 = JDY.finger_v4(a["name"])   # keeps hand.py's time constant
                        p_ = float(a["cpas"])
                        a = {**a, "kp": a["kp"] * r, "kv": max(0.0, (a["kv"] + p_) * r - p_), "rel_lo": rlo4,
                             "rel_hi": rhi4}
                        hand_v4[a["name"]] = (a["kind"], a["target"], a["kv"] * float(np.sqrt(JDY.g_max(rhi4))) + p_)
                    cp, cn = a["cap_flex"] * st_side[sd], a["cap_ext"] * st_side[sd]
                    lo, hi = (float(x) for x in a["ctrlrange"])
                    if a.get("grip_channel") and a["kp"] > 0:
                        hi += cp / a["kp"]                     # flexion targets may go past closure
                    acts.append(ActuatorSpec(name=a["name"], kind=a["kind"], target=a["target"], ctrlrange=(lo, hi),
                                             kp=a["kp"] * gs["kp"], kv=a["kv"] * gs["kv"], cap_pos=cp, cap_neg=cn,
                                             group=a.get("group") or f"{SIDE_PREFIX[sd]}_hand",
                                             grip=a.get("grip_channel")))
                    if dyn_v3 and "rel_lo" in a:              # hand.build_hand's dynamics-v3 channel data
                        dyn_act[a["name"]] = (a["rel_lo"], a["rel_hi"], a["cpas"])
        elif hand == "v1" and is_hand_link(name) and name in soma_links:
            for j in el.findall("joint"):
                jn = j.get("name")
                kind = jn.rsplit("_", 1)[1]
                s = st.removeprefix("Hand")                    # Thumb1 / Index2
                key = f"{s}_{kind}" if s.startswith("Thumb") else f"{s[-1]}_{kind}"
                e = FINGER_JOINTS[key]
                rng = tuple(float(x) for x in j.get("range").split())
                f_ = tf if s.startswith("Thumb") else gf
                cp, cn = e["cap"][0] * f_ * st_side[sd], e["cap"][1] * f_ * st_side[sd]
                finger = next(v for k_, v in V1_FINGER.items() if s.startswith(k_))
                grip = f"{SIDE_PREFIX[sd]}_{finger}" if kind == "flex" else None
                grp = f"{SIDE_PREFIX[sd]}_hand"
                js = JointSpec(name=jn, link=name, kind="finger", range=rng, kp=e["kp"], kv=e["kv"], cap=max(cp, cn),
                               finger=True, cap_pos=cp, cap_neg=cn, group=grp, grip=grip)
                joints.append(js)
                j.set("limited", "true")
                j.set("range", _fmt(rng))
                j.set("actuatorgravcomp", "true")
                j.set("actuatorfrclimited", "true")
                j.set("actuatorfrcrange", _fmt((-cn, cp)))
                hi = rng[1] + (cp / e["kp"] if grip else 0.0)
                acts.append(ActuatorSpec(name=jn, kind="joint", target=jn, ctrlrange=(rng[0], hi),
                                         kp=e["kp"] * gs["kp"], kv=e["kv"] * gs["kv"], cap_pos=cp, cap_neg=cn,
                                         group=grp, grip=grip))
        elif name in hand_bodies:
            s_ = st_side[sd]
            for j in el.findall("joint"):
                jn = j.get("name")
                spec = hand_joint_spec.get(jn)
                if spec is None or j.get("type", "hinge") != "hinge":
                    continue
                if s_ != 1.0 and j.get("actuatorfrcrange"):
                    lo_, hi_ = (float(x) for x in j.get("actuatorfrcrange").split())
                    j.set("actuatorfrcrange", _fmt((lo_ * s_, hi_ * s_)))
                cp, cn = spec.get("cap_flex", 0.0) * s_, spec.get("cap_ext", 0.0) * s_
                joints.append(JointSpec(name=jn, link=name, kind="hand", range=tuple(spec["range"]),
                                        kp=spec.get("kp", 0.0), kv=spec.get("kv", 0.0), cap=max(cp, cn), finger=True,
                                        cap_pos=cp, cap_neg=cn, actuated=spec.get("kind") == "actuated",
                                        group=f"{SIDE_PREFIX[sd]}_hand", grip=spec.get("grip_channel")))
        if capsules is not None and name in capsules and name in soma_links:
            _set_capsule_geoms(el, name, capsules[name], extra_assets)
        if name in soma_links and name not in hand_bodies:
            # (contact v3: the pelvis' and thighs' seated soft tissue, contact_model.body_link_contact)
            attrs = hand_contact if is_hand_link(name) else _cm.body_link_contact(options["contact"], name, body_contact)
            for g in el.findall("geom"):
                for k_, v in attrs.items():
                    g.set(k_, v)
                g.set("rgba", SKIN_RGBA)
        for c in el.findall("body"):
            walk(c, idx)

    walk(hips, -1)
    dyn_xml = ""
    if dyn_v3:
        # armature: only what implicitfast needs at 2 ms for the hinge's damping beyond the segment's own inertia
        inertia = JDY.hinge_inertias(hips, set(dyn_cmax))
        for j in hips.iter("joint"):
            if j.get("name") in dyn_cmax:
                n_ = j.get("name")
                j.set("armature", f"{max(JDY.armature(dyn_cmax[n_], inertia.get(n_, 0.0), h_arm), dyn_floor[n_]):.6g}")
        if imp_v4 and hand_v4:   # the hand's armature by the same rule for its v4 servos at the scene's step
            hand_armature_v4(hips, hand_v4, hand_joint_spec, h_arm)
        dyn_xml = dynamics_custom_xml(acts, dyn_act)
        if imp_v4:
            dyn_xml += '<numeric name="hgb_impedance" data="4"/>'
    if options.get("fingers") == "v4":                       # hand v4: finger_srs.FingerSRS in Actuation.apply
        if options.get("dynamics") != "v3" or imp_v4:
            raise ValueError("body.fingers: v4 needs body.dynamics: v3 and impedance v3 (preset v3 has both)")
        dyn_xml += '<numeric name="hgb_fingers" data="4"/>'
    if options.get("grip_floor", "0.05") != "0.05":          # grip channel floor (default GRIP_MIN: nothing added)
        dyn_xml += f'<numeric name="hgb_grip_min" data="{float(options["grip_floor"]):.9g}"/>'
    if options.get("stance") == "standing":   # standing body (stance.Balance, run by Actuation.apply)
        if options["colliders"] != "capsule":
            raise ValueError("body.stance: standing needs body.colliders: capsule (the feet's capsules are its soles)")
        from . import stance as _st
        dyn_xml += (f'<numeric name="hgb_stance" data="{int(options.get("sway") == "on")} {_st.SWAY_SEED} '
                    f'{_st.SWAY_TORQUE[0]:.9g} {_st.SWAY_TORQUE[1]:.9g}'
                    f'{" 2" if options.get("balance") == "v2" else ""}"/>')   # 5th field = balance v2
        if options.get("ankle_ff") == "on":       # the ankle servos' setpoint follows the commanded posture
            dyn_xml += '<numeric name="hgb_ankle_ff" data="1"/>'

    assets = root.find("asset")
    assets_xml = "".join(ET.tostring(m, encoding="unicode") for m in (assets if assets is not None else []))
    if hand_v2:
        # drop meshes of the removed v1 hand geoms
        used = {g.get("mesh") for g in hips.iter("geom") if g.get("mesh")}
        assets_xml = "".join(ET.tostring(m, encoding="unicode") for m in (assets if assets is not None else [])
                             if m.tag != "mesh" or m.get("name") in used)
        assets_xml += "".join(extra_assets)
    present = {b.get("name") for b in hips.iter("body")}
    excludes: list[tuple[str, str]] = []
    exclude_source: dict[tuple[str, str], str] = {}

    def add_ex(pairs, src: str):
        for a, b in pairs:
            if a in present and b in present and (a, b) not in excludes and (b, a) not in excludes:
                excludes.append((a, b))
                exclude_source[tuple(sorted((a, b)))] = src

    contact = root.find("contact")
    if contact is not None:
        base = [(e.get("body1"), e.get("body2")) for e in contact.findall("exclude")]
        if hand_v2:           # the v2 hand brings its own excludes
            base = [p for p in base if not any(is_hand_link(n) for n in p)]
        add_ex(base, "body.xml")
    add_ex(hand_excl, "hand")
    add_ex(pad_excl, "pads")
    add_ex([tuple(p) for p in extra_excludes], "pose")
    contact_xml = "".join(f'<exclude body1="{a}" body2="{b}"/>' for a, b in excludes)
    selfcol = None
    if options["selfcol"] == "v3":
        # recomputed on the final colliders: parent-child filtered by MuJoCo, pads' joint neighbours and pairs that
        # overlap at rest excluded, everything else an explicit <pair> (allowances for rest / initial-pose overlaps)
        from .selfcollision import proxy_geoms_xml, v3_for_body
        for link, geoms in proxy_geoms_xml(subject, options["colliders"]).items():   # self-collision-only stand-ins
            for g in geoms:
                by_name[link].append(ET.fromstring(g))
        selfcol = v3_for_body(assets_xml, ET.tostring(hips, encoding="unicode"), "".join(tendons), default_xml,
                              allow=selfcol_allow, extra_excludes=[tuple(p) for p in extra_excludes])
        excludes, exclude_source = list(selfcol.excludes), dict(selfcol.exclude_source)
        contact_xml = selfcol.contact_xml
        default_xml = default_xml + selfcol.default_xml
    act_xml = []
    for a in acts:
        tgt = f'joint="{a.target}"' if a.kind == "joint" else f'tendon="{a.target}"'
        act_xml.append(f'<position name="{a.name}" {tgt} kp="{a.kp:.6g}" kv="{a.kv:.6g}" '
                       f'ctrlrange="{_fmt(a.ctrlrange)}" forcerange="{_fmt((-a.cap_neg, a.cap_pos))}"/>')
    if hand_v2 and any(st_side[s] != 1.0 for s in ("Right", "Left")):
        tendons = [_scale_tendon_frc(t, st_side[s]) for t, s in zip(tendons, ("Right", "Left"))]
    limit_tendon_xml, plim_xml = "", ""
    if limits_v3:                        # body coupled limits (fixed tendons) + passive end-range torques (<custom>)
        limit_tendon_xml, plim_xml, _, _ = JL.body_v3_parts(subject, joints, st_side, hand=hand)
        if GRAVCOMP_BY_STIFFNESS:        # gravity compensation follows the stiffness channel
            plim_xml += gravcomp_groups_xml(hips, hand_bodies | pad_set)
    sj = d / "subject.json"
    stature = None
    if sj.exists():
        info = json.loads(sj.read_text())
        stature = info.get("achieved", {}).get("stature_cm") or info.get("targets", {}).get("height_cm")
    return Body(subject=subject, path=path, mass_kg=float(mass),
                stature_m=float(stature) / 100 if stature else float("nan"),
                link_names=link_names, link_parents=link_parents, joints=joints, assets_xml=assets_xml,
                body_xml=ET.tostring(hips, encoding="unicode"), contact_xml=contact_xml,
                actuator_xml="".join(act_xml), excludes=excludes, actuators=acts,
                tendon_xml="".join(tendons) + limit_tendon_xml,
                equality_xml="".join(equalities), default_xml=default_xml,
                custom_xml=custom_xml(acts) + plim_xml + dyn_xml,
                entity_map=entity_map, pad_bodies=pad_bodies, hand=hand, pads=pads,
                strength={"right": st_side["Right"], "left": st_side["Left"]}, relaxed_hand=relaxed,
                hand_parts=hand_parts, pad_parts=pad_parts, exclude_source=exclude_source, selfcol=selfcol,
                limits=str(limits or os.environ.get("HGB_BODY_LIMITS", "soft")).lower(), options=dict(options))


# relaxed v1 fingers resting on a thigh (rad, flexion positive)
V1_FINGER_REST = {
    "Index2_flex": D(12), "Index3_flex": D(15), "Index4_flex": D(8),
    "Middle2_flex": D(12), "Middle3_flex": D(15), "Middle4_flex": D(8),
    "Ring2_flex": D(14), "Ring3_flex": D(18), "Ring4_flex": D(8),
    "Pinky2_flex": D(16), "Pinky3_flex": D(20), "Pinky4_flex": D(8),
    "Thumb1_flex": D(5), "Thumb2_flex": D(10), "Thumb3_flex": D(10),
}


def hand_armature_v4(hips: ET.Element, hand_v4: dict, hand_joint_spec: dict, h: float) -> None:
    """impedance v4: re-size the v2 hand's armature (hand.py sizes it for dynamics v3's finger servos at 2 ms) for the
    v4 servos at step h, by joint_dynamics' rule: joint actuators max(0, h c_max / R_MAX - I) (I: the hinge's own
    inertia, distal links rigid); the curl tendon as hand.py does it (its PIP sees the tendon's armature x (1 +
    DIP_COEF^2 / DIP_SCALE), its DIP DIP_SCALE x that)."""
    from . import joint_dynamics as JDY
    from .hand import DIP_COEF, DIP_SCALE
    joint_t = {tgt: c for kind, tgt, c in hand_v4.values() if kind == "joint"}
    inertia = JDY.hinge_inertias(hips, set(joint_t))
    want = {n: JDY.armature(c, inertia.get(n, 0.0), h) for n, c in joint_t.items()}
    for kind, tgt, c in hand_v4.values():
        if kind != "tendon":
            continue
        arm = JDY.armature(c, 0.0, h) * (1.0 + DIP_COEF ** 2 / DIP_SCALE)
        for jn, sp in hand_joint_spec.items():
            if sp.get("tendon") == tgt:
                want[jn] = arm * (DIP_SCALE if jn.endswith("_dip_flex") else 1.0)
    for j in hips.iter("joint"):
        if j.get("name") in want:
            j.set("armature", f"{want[j.get('name')]:.6g}")


def gravcomp_groups_xml(hips: ET.Element, hand_bodies: set[str]) -> str:
    """limits v3: <text hgb_gc_bodies> "body:group;..." of every body with gravity compensation, its stiffness group
    (STIFFNESS_GROUPS index; hand sub-bodies and pads: the side's hand), for Actuation.set_channels
    (GRAVCOMP_BY_STIFFNESS)."""
    items = []
    for b in hips.iter("body"):
        n = b.get("name")
        if not float(b.get("gravcomp", "0") or 0):
            continue
        if n in hand_bodies or is_hand_link(n):
            grp = f"{SIDE_PREFIX[side_of(n) or 'Right']}_hand"
        else:
            grp = stiffness_group(n)
        items.append(f"{n}:{STIFFNESS_GROUPS.index(grp)}")
    return f'<text name="hgb_gc_bodies" data="{";".join(items)}"/>' if items else ""


def _set_capsule_geoms(el: ET.Element, link: str, caps, assets: list | None = None) -> None:
    """colliders: capsule: replace a link's body.xml geoms by its skin-fitted capsules (hoigenbench.sim.colliders;
    link frame), or trunk pieces where colliders.body_colliders gives them (mesh assets go to `assets`). Inertia is
    unaffected: every body.xml link has an explicit <inertial>."""
    old = el.findall("geom")
    at = list(el).index(old[0]) if old else len(el.findall("inertial")) + len(el.findall("joint"))
    for g in old:
        el.remove(g)
    for k, c in enumerate(caps):
        if hasattr(c, "geom_attrs"):          # a trunk piece (colliders.Ellipsoid / Hull): its own geom (+ mesh asset)
            attrs, asset = c.geom_attrs(link, k)
            if asset and assets is not None:
                assets.append(asset)
            el.insert(at + k, ET.Element("geom", attrs))
            continue
        el.insert(at + k, ET.Element("geom", {"name": f"{link}_c{k}", "type": "capsule",
                                              "fromto": _fmt(np.r_[c.p0, c.p1]), "size": f"{c.radius:.9g}"}))


def _parse_excludes(xml: str) -> list[tuple[str, str]]:
    return re.findall(r'<exclude\s+body1="([^"]+)"\s+body2="([^"]+)"', xml or "")


def _scale_tendon_frc(xml: str, s: float) -> str:
    def rep(m):
        lo, hi = (float(x) for x in m.group(1).split())
        return f'actuatorfrcrange="{lo * s:.9g} {hi * s:.9g}"'
    return re.sub(r'actuatorfrcrange="([^"]+)"', rep, xml)


# ---- actuation metadata stored in the model -------------------------------------------------------------------
# one <numeric> per column, each of length nu (MuJoCo reads at most 500 values per attribute)
CUSTOM_COLS = ("group", "grip", "kp", "kv", "lo", "hi", "c2p", "c3p", "flp", "c2n", "c3n", "fln", "bp", "cp", "bn",
               "cn", "ecc")


def custom_xml(acts: list[ActuatorSpec]) -> str:
    if len(acts) > 500:
        raise ValueError("more than 500 actuators: split the hgb_act_* numerics")
    cols = {
        "group": [STIFFNESS_GROUPS.index(a.group) for a in acts],
        "grip": [GRIP_CHANNELS.index(a.grip) if a.grip else -1 for a in acts],
        "kp": [a.kp for a in acts], "kv": [a.kv for a in acts],
        "lo": [-a.cap_neg for a in acts], "hi": [a.cap_pos for a in acts],
        **{k: [a.angle[i] for a in acts] for i, k in enumerate(("c2p", "c3p", "flp", "c2n", "c3n", "fln"))},
        **{k: [a.vel[i] for a in acts] for i, k in enumerate(("bp", "cp", "bn", "cn"))},
        "ecc": [a.ecc for a in acts],
    }
    return "".join(f'<numeric name="hgb_act_{k}" data="{_fmt(cols[k])}"/>' for k in CUSTOM_COLS)


# ---- joint dynamics v3 (hoigenbench.sim.joint_dynamics): the stiffness channel's gain map and the servo constants ----
DYN_COLS = ("rlo", "rhi", "cpas")          # g(0.2), g(1.5), passive damping on the actuator's joint (N m s / rad)


def dynamics_custom_xml(acts: list[ActuatorSpec], dyn_act: dict[str, tuple[float, float, float]]) -> str:
    """<numeric hgb_act_rlo / _rhi / _cpas> (one value per actuator) for body option dynamics v3; actuators without an
    entry get v2's map (g(0.2) = 0.2, g(1.5) = 1.5: kp s) and no passive damping."""
    from . import joint_dynamics as JDY
    vals = [dyn_act.get(a.name, (JDY.REL_LO_DEFAULT, JDY.REL_HI_DEFAULT, 0.0)) for a in acts]
    return "".join(f'<numeric name="hgb_act_{k}" data="{_fmt([v[i] for v in vals])}"/>' for i, k in enumerate(DYN_COLS))


def body_nu(model) -> int:
    """How many of the model's actuators are the body's: the first body_nu(model) (object-owned
    actuators, e.g. an adhesive patch, are appended after the body's and are never driven by a policy). The custom
    numeric hgb_body_nu when the scene has object actuators (scene.py writes it), else the size of hgb_act_kp, else
    model.nu. A scene without object actuators: body_nu(model) == model.nu."""
    import mujoco
    if not isinstance(model, mujoco.MjModel):          # a duck-typed stand-in (unit tests): every actuator is the body's
        return int(getattr(model, "nu", len(model.actuator_ctrlrange)))
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "hgb_body_nu")
    if i >= 0:
        return int(round(float(model.numeric_data[model.numeric_adr[i]])))
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "hgb_act_kp")
    if i >= 0:
        return min(int(model.numeric_size[i]), int(model.nu))
    return int(model.nu)


class Actuation:
    """Run-time actuation of a compiled hoigenbench model: the stiffness and grip channels and the torque-angle and
    torque-velocity scaling of the caps (CONTRACT.md section 10.5).

    Built from the model's ``hgb_act_*`` custom numeric fields, so a planning copy loaded from scene.xml gets the same
    behaviour. ``set_channels`` rewrites the actuators' kp/kv (gainprm/biasprm) and the base caps; ``apply`` (called
    by ``hoigenbench.sim.env.physics_step`` between mj_step1 and mj_step2, every physics step) writes
    cap(q, qdot) = base cap * clip(cos(c2 (q - c3)), floor, 1) * fv(qdot) into ``actuator_forcerange`` and the joint's
    ``actuatorfrcrange`` (which also bounds the gravity compensation). fv: concentric (1 + b w) / (1 + c w) >= FV_MIN,
    eccentric 1 + ECC_GAIN w / (w + ECC_HALF)."""

    def __init__(self, model):
        import mujoco

        nu = body_nu(model)                 # the body's actuators come first; object actuators (after) are not driven
        self.nu = nu
        names = {model.numeric(i).name: i for i in range(model.nnumeric)}
        self.ok = nu > 0 and all(f"hgb_act_{k}" in names and model.numeric_size[names[f"hgb_act_{k}"]] == nu
                                 for k in CUSTOM_COLS)
        if not self.ok:
            return

        def num(k):
            i = names[f"hgb_act_{k}"]
            a = model.numeric_adr[i]
            return np.array(model.numeric_data[a:a + nu], float)

        self.group = num("group").astype(int)
        self.grip = num("grip").astype(int)
        self.kp0, self.kv0 = num("kp"), num("kv")
        self.lo0, self.hi0 = num("lo"), num("hi")
        self.c2p, self.c3p, self.flp, self.c2n, self.c3n, self.fln = (num(k) for k in ("c2p", "c3p", "flp", "c2n",
                                                                                     "c3n", "fln"))
        self.bp, self.cp, self.bn, self.cn = (num(k) for k in ("bp", "cp", "bn", "cn"))
        self.ecc = num("ecc")
        self.jact = np.nonzero(model.actuator_trntype[:nu] == mujoco.mjtTrn.mjTRN_JOINT)[0]
        self.jid = model.actuator_trnid[self.jact, 0].copy()
        self.grip_mask = self.grip >= 0
        self.stiffness = np.ones(len(STIFFNESS_GROUPS))
        self.grip_effort = np.ones(len(GRIP_CHANNELS))
        self.lo_base, self.hi_base = self.lo0.copy(), self.hi0.copy()
        self.dynamic = True               # angle/velocity scaling on
        # limits v3: gravity compensation scaled by the stiffness channel (GRAVCOMP_BY_STIFFNESS)
        self.gc_body, self.gc_group, self.gc0 = np.zeros(0, int), np.zeros(0, int), np.zeros(0)
        tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, "hgb_gc_bodies")
        if tid >= 0:
            a, sz = model.text_adr[tid], model.text_size[tid]
            raw = bytes(model.text_data[a:a + sz]).decode().rstrip("\x00")
            pairs = [t.rsplit(":", 1) for t in raw.split(";") if t]
            ids = [(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n), int(g)) for n, g in pairs]
            ids = [(b, g) for b, g in ids if b >= 0]
            self.gc_body = np.array([b for b, _ in ids], int)
            self.gc_group = np.array([g for _, g in ids], int)
            self.gc0 = model.body_gravcomp[self.gc_body].copy()
        # ---- joint dynamics v3 (hoigenbench.sim.joint_dynamics) -------------------------------------------------------
        # <numeric hgb_act_rlo / rhi / cpas> present: the stiffness channel maps s to the gain scale g(s) (the relaxed
        # end g(0.2) = rlo) instead of s; absent (dynamics v2): g = s, exactly as before.
        self.gmap = all(f"hgb_act_{k}" in names and model.numeric_size[names[f"hgb_act_{k}"]] == nu for k in DYN_COLS)
        if self.gmap:
            self.rlo, self.rhi, self.cpas = num("rlo"), num("rhi"), num("cpas")
        self.gain = np.ones(nu)             # the current gain scale g per actuator (kp = kp0 g, kv = kv0 sqrt(g))
        # ---- impedance v4 / grip floor (joint_dynamics.K_V4, servo.InternalModel) ----------------------------------
        # <numeric hgb_impedance> = 4: every physics step, apply() sets the setpoint from the tick's Plan (servo.
        # FeedForwardV4) and writes the internal model's torque into the actuators' bias (biasprm[:, 0]).
        self.v4 = "hgb_impedance" in names and self.gmap and \
            int(model.numeric_data[model.numeric_adr[names["hgb_impedance"]]]) == 4
        self.plan = None                    # servo.Plan of the current tick (set by FeedForwardV4.command)
        self.im = None                      # servo.InternalModel (created on first use)
        self.tau_ff = np.zeros(nu)          # the last feed-forward torque written (diagnostics)
        self._static_cache = None           # (data, ctrl, steps used, static torque) without a plan
        self.grip_min = float(model.numeric_data[model.numeric_adr[names["hgb_grip_min"]]]) \
            if "hgb_grip_min" in names else GRIP_MIN
        self.srs = None                     # hand v4 (<numeric hgb_fingers> = 4): finger_srs.FingerSRS
        if "hgb_fingers" in names and self.gmap and not self.v4:
            from .finger_srs import FingerSRS
            self.srs = FingerSRS(np.nonzero(self.grip_mask)[0])
        # ---- standing body (<numeric hgb_stance>: body option stance: standing) -------------------------------------
        self.balance = None                 # stance.Balance: the postural controller, every physics step (apply)
        if "hgb_stance" in names:
            from .stance import Balance
            i = names["hgb_stance"]
            a = model.numeric_adr[i]
            self.balance = Balance(model, self, np.array(model.numeric_data[a:a + model.numeric_size[i]], float))

    def set_channels(self, model, stiffness=None, grip=None) -> None:
        """Set the stiffness (6,) and grip (10,) channels (None = defaults 1.0); values are clipped to their ranges."""
        if not self.ok:
            return
        s = np.ones(len(STIFFNESS_GROUPS)) if stiffness is None else \
            np.clip(np.asarray(stiffness, float).reshape(-1), *STIFFNESS_RANGE)
        e = np.ones(len(GRIP_CHANNELS)) if grip is None else np.clip(np.asarray(grip, float).reshape(-1), *GRIP_RANGE)
        if s.shape != self.stiffness.shape or e.shape != self.grip_effort.shape:
            raise ValueError(f"stiffness must have shape ({len(STIFFNESS_GROUPS)},) and grip ({len(GRIP_CHANNELS)},)")
        if not np.array_equal(s, self.stiffness) or not hasattr(self, "_gains_set"):
            sa = s[self.group]
            # -- joint dynamics v3 block: g(s) from the model's map, else g = s --
            if self.gmap:
                from .joint_dynamics import gain_scale
                sa = gain_scale(sa, self.rlo, self.rhi)
            self.gain = sa
            # -- end joint dynamics v3 block --
            kp, kv = self.kp0 * sa, self.kv0 * np.sqrt(sa)
            n = self.nu
            model.actuator_gainprm[:n, 0] = kp
            model.actuator_biasprm[:n, 1] = -kp
            model.actuator_biasprm[:n, 2] = -kv
            if len(self.gc_body):
                model.body_gravcomp[self.gc_body] = self.gc0 * np.minimum(s[self.gc_group], 1.0)
            self._gains_set = True
        self.stiffness = s
        self.grip_effort = e
        g = np.ones(self.nu)
        g[self.grip_mask] = np.maximum(e[self.grip[self.grip_mask]], self.grip_min)
        self.hi_base = self.hi0 * g
        self.lo_base = self.lo0.copy()
        if not self.dynamic:
            self._write(model, self.lo_base, self.hi_base)

    def _write(self, model, lo, hi) -> None:
        fr = model.actuator_forcerange
        fr[:self.nu, 0] = lo
        fr[:self.nu, 1] = hi
        jr = model.jnt_actfrcrange
        jr[self.jid, 0] = lo[self.jact]
        jr[self.jid, 1] = hi[self.jact]

    def factors(self, length: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(f_lo, f_hi): the cap multipliers at actuator lengths (joint angles) and velocities."""
        fhi = np.cos(self.c2p * (length - self.c3p))
        np.clip(fhi, self.flp, 1.0, out=fhi)
        flo = np.cos(self.c2n * (length - self.c3n))
        np.clip(flo, self.fln, 1.0, out=flo)
        vp = np.maximum(velocity, 0.0)
        vn = np.maximum(-velocity, 0.0)
        fhi *= np.maximum((1.0 + self.bp * vp) / (1.0 + self.cp * vp), FV_MIN)
        fhi *= 1.0 + self.ecc * vn / (vn + ECC_HALF)
        flo *= np.maximum((1.0 + self.bn * vn) / (1.0 + self.cn * vn), FV_MIN)
        flo *= 1.0 + self.ecc * vp / (vp + ECC_HALF)
        return flo, fhi

    def apply(self, model, data) -> None:
        """Per physics step, after mj_step1 (actuator_length/velocity current), before mj_step2."""
        if not self.ok:
            return
        if self.dynamic:
            flo, fhi = self.factors(data.actuator_length[:self.nu], data.actuator_velocity[:self.nu])
            self._write(model, self.lo_base * flo, self.hi_base * fhi)
        if self.srs is not None and self.dynamic:      # hand v4 (fingers: v4): stiffness of a saturated finger flexor
            i = self.srs.idx
            g = np.maximum(self.grip_effort[self.grip[i]], self.grip_min)
            model.actuator_forcerange[i, 1] = self.srs.caps(model, data, self.hi_base[i] * fhi[i], self.hi0[i] * fhi[i], g)
            jm = np.isin(self.jact, i)
            model.jnt_actfrcrange[self.jid[jm], 1] = model.actuator_forcerange[self.jact[jm], 1]
        if self.v4:
            self.apply_v4(model, data)
        if self.balance is not None:        # standing: the balance torque on the legs' actuators (their bias; under v4
            bal = self.balance              # added to the internal model's torque apply_v4 just wrote there)
            bal.apply(model, data, model.actuator_biasprm[bal.idx, 0].copy() if self.v4 else None)

    def gravity_weight(self) -> np.ndarray:
        """impedance v4: the gravity feed-forward's weight per actuator, 1 - the relaxed band's weight of its group
        (0 at s = 0.2, 1 at s >= LEAK_S_MAX), times 0 for the groups without it (the legs)."""
        from .joint_dynamics import LEAK_S_MAX, S_MIN
        s = self.stiffness[self.group]
        w = np.clip((s - S_MIN) / (LEAK_S_MAX - S_MIN), 0.0, 1.0)
        if self.im is not None:
            w = w * self.im.grav_ok
        return w

    def apply_v4(self, model, data) -> None:
        """impedance v4 (servo.InternalModel): the setpoint from the tick's plan and the feed-forward torque."""
        from .servo import InternalModel
        from . import joint_dynamics as JDY
        if self.im is None or self.im.m is not model:
            self.im = InternalModel(model, self)
        pl = self.plan
        n = self.nu
        lo, hi = model.actuator_ctrlrange[:n, 0], model.actuator_ctrlrange[:n, 1]
        if pl is not None and pl.data is data:
            if pl.ends is None:                 # the model at the tick's two ends, interpolated per step
                q0, v0 = pl.at(0.0, lo, hi)
                q1, v1 = pl.at(pl.T, lo, hi)
                pl.ends = (self.im.torques(data, q0, v0, pl.a), self.im.torques(data, q1, v1, pl.a))
            t = max(0.0, float(data.time) - pl.t0)
            (g0, d0), (g1, d1) = pl.ends
            if t <= pl.T:                       # within the tick (always, under env.step)
                q, v = pl.at(t, lo, hi)
                f = t / pl.T
                kv = -model.actuator_biasprm[:n, 2]
                # the inertial part (M a + C v), at most FF_DYN_FRAC of the current cap each way (v4-fix: no glitch
                # in the estimated acceleration may command a maximal burst). The damping term is v3's velocity lead
                # in torque form (kp tau v = (kv + c) v) and the static part is clamped with the total
                fr = model.actuator_forcerange
                dyn = np.clip(d0 + f * (d1 - d0), JDY.FF_DYN_FRAC * fr[:n, 0], JDY.FF_DYN_FRAC * fr[:n, 1])
                tau = self.gravity_weight() * (g0 + f * (g1 - g0)) + dyn + (kv + self.cpas) * v
            else:                               # past the tick with no new command (a caller stepping this data
                q = pl.at(pl.T, lo, hi)[0]       # itself): hold the reference's end at rest, static torque only
                tau = self.gravity_weight() * g1
            data.ctrl[:n] = q
        else:                                   # no plan for this data (a private copy, a rig): the static torque
            ctrl = np.asarray(data.ctrl[:n], float)  # at ctrl, refreshed when ctrl changes and every 25 steps
            c = self._static_cache
            if c is None or c[0] is not data or c[2] >= 25 or not np.array_equal(c[1], ctrl):
                c = [data, ctrl.copy(), 0, self.im.torques(data, ctrl)[0]]
            c[2] += 1
            self._static_cache = c
            tau = self.gravity_weight() * c[3]
        model.actuator_biasprm[:n, 0] = tau
        self.tau_ff = tau


_ACTUATION: "OrderedDict[int, tuple[Any, Actuation]]" = OrderedDict()
ACTUATION_CACHE = 64            # models remembered (least recently used dropped; the entry keeps its model alive)


def actuation(model) -> Actuation:
    """The Actuation of `model` (one per model object, created on first use; it holds the model's channel state)."""
    k = id(model)
    hit = _ACTUATION.get(k)
    if hit is not None and hit[0] is model:
        _ACTUATION.move_to_end(k)
        return hit[1]
    while len(_ACTUATION) >= ACTUATION_CACHE:
        _ACTUATION.popitem(last=False)
    a = Actuation(model)
    if a.ok:
        a.set_channels(model)
    _ACTUATION[k] = (model, a)
    return a


# ---- physics helpers -------------------------------------------------------------------------------------------
def root_dofs(model) -> np.ndarray:
    """The free root's 6 dof indices (the Hips joint)."""
    j = model.joint("Hips").id
    a = model.jnt_dofadr[j]
    return np.arange(a, a + 6)


def cancel_root_gravcomp(model, data, root_dof: np.ndarray, base_applied: np.ndarray | None = None) -> None:
    """Call between mj_step1 and mj_step2: remove the links' gravity compensation that MuJoCo applies to the free root,
    so gravcomp acts only through the (capped) hinge actuators and the full weight rests on the supports."""
    if base_applied is None:
        data.qfrc_applied[root_dof] = -data.qfrc_gravcomp[root_dof]
    else:
        data.qfrc_applied[root_dof] = base_applied - data.qfrc_gravcomp[root_dof]


def hinge_angles(R_local: np.ndarray, axes) -> np.ndarray:
    """The angles (q1, q2, q3) of three intrinsic hinges about orthonormal `axes` (each a signed basis vector, as for
    the trunk, hips and shoulder triplets) with R_local = R(a1, q1) R(a2, q2) R(a3, q3)."""
    from scipy.spatial.transform import Rotation

    A = np.array(axes, float).T                  # columns a1, a2, a3
    sgn = 1.0
    if np.linalg.det(A) < 0:                     # left-handed: flip the first axis
        A[:, 0] *= -1
        sgn = -1.0
    a = Rotation.from_matrix(A.T @ R_local @ A).as_euler("XYZ")
    a[0] *= sgn
    return a
