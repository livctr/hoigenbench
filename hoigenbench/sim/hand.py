"""The hand (CONTRACT.md section 10.3): a SOMA-X hand sized to the subject, with metacarpals, an opposable thumb,
tendon-coupled fingers, skin-fitted colliders and direction-dependent strength.

    from hoigenbench.sim.hand import build_hand
    hp = build_hand("Right", {"set": "clinicians", "version": "v2", "id": "c000"})   # pads=True: meant to carry pads
    # hp.palm_children_xml goes inside <body name="RightHand"> after its wrist joints, hp.palm_inertial_xml replaces
    # that body's <inertial>; hp.assets_xml / tendon_xml / actuator_xml / contact_xml go into the matching sections.
    # Pads: build_pads(hp.pad_anchors) (hoigenbench.sim.pads); insert_pads(hp, pad_parts) does the XML. A hand used
    # WITHOUT pads must be built with pads=False (otherwise its colliders have empty cavities under the pads).
    # Tests / QC: HandSim([hp], wrist_pos=..., pads=True) = a floating hand welded to a mocap body.

Geometry (adapted, by copying, from an earlier internal hand model, 2026-09; see the functions marked "from the
earlier hand model")
* The SOMA-X v0.3 right-hand rig (bind skin, skinning weights, bind and T-pose joint frames; Apache-2.0, NVIDIA
  SOMA-X, exported with an internal tool) is copied to hand_data/soma_hand_rig_right.npz.
  SMPL-X subjects (hoigenbench.sim.smplx_body) bring their own rig in the same format, generated from SMPL-X's
  right-hand skin and placed exactly where their body.xml says (`rig(rig_key(subject))`; bone_scale = 1, g = 1; their
  synthesized metacarpal joints and weights: smplx_body._hand_rig). The thumb's TACO axes below are turned from SOMA's
  bind thumb onto theirs (`R_thumb_axes`); caches derived from such a rig carry its subject's name (rig_tag).
* Sizing. The subject's body.xml (built from the same SOMA-X skeleton for this subject's identity)
  gives the wrist->MCP, phalanx and thumb offsets and, through its fitted distal capsules, the fingertip lengths.
  The rest skeleton puts every joint at the subject's position (metacarpal bases, which body.xml lacks, at the rig's
  scaled by the finger's wrist->MCP ratio); `bone_scale` (24,) = subject / rig bone length, and the skin's
  thickness scale is SOMA's rule, g = geometric mean of bone_scale. For clinicians/v2/c000: bone_scale 0.87-1.12,
  g = 0.970, hand length (wrist joint -> middle tip) 18.4 cm vs subject.json 18.5 cm. Both sides use the mean of the
  right and mirrored-left body.xml (they differ by ~1e-5 m), so the left hand is the exact mirror of the right.
* Rest pose (qpos = 0): the fingers straight as in body.xml's T-pose (SOMA t_pose), the thumb straight along its
  metacarpal (SOMA bind pose; the T-pose bends the thumb 31 deg at the MCP). The rig skin is linear-blend skinned to
  that skeleton (bone = [R_rest | p_subject] * g * bind^-1, each rest rotation aligned to the subject's bone).
* Bodies: `{Side}Hand` (palm: heel, proximal thenar and hypothenar), metacarpals `{Side}Hand{Index,Middle,Ring,
  Pinky}1` (index and middle CMC fixed), `{Side}HandThumb1..3` (thumb metacarpal, proximal, distal phalanx),
  `{Side}Hand{Index,...}2..4` (phalanges). All body frames are world-aligned at rest, like body.xml's (native frame:
  fingers along -x for the right hand, palm towards -z, thumb towards -y).
* Colliders: one capsule per proximal/middle phalanx (robust least-squares fit to its skin vertices), convex hulls
  (<= 64 vertices, split by a plane search while they bulge > 2 mm out of the skin) for the palm pieces and the
  distal phalanges. Skin vertices belong to the joint with the largest skinning weight; the thenar (thumb CMC
  weights) and hypothenar (little CMC weights) are split along their metacarpal: the proximal part (the eminence's
  bulk) stays on the palm, the distal part moves with the ray. Body option `colliders: capsule` (body v3):
  every collider a capsule instead (_capsule_geoms, hoigenbench.sim.colliders.fit_hand_capsules); pads, mass and
  inertia unchanged.
* Pads (pads=True, CONTRACT.md 10.4): pad anchors (centre on the outer skin hull, palmar normal, long axis, size) on
  each distal phalanx (the pulp, kept clear of the middle phalanx) and at the apex of the thenar / hypothenar
  eminences (palm frame: radial / ulnar third of the palm, 15-60 % of its length). Every rigid collider is recessed
  `stop + 0.5 mm` (5 mm at the tips, 6.5 mm on the palm) behind each pad face: the distal hull and any palm hull
  reaching into a pad's footprint are clipped by a plane at that depth (dorsal and side surfaces unchanged).
* Mass: the subject's hand mass from body.xml (sum of the Hand subtree) spread over the voxelised closed skin; each
  body gets the voxels nearest to its skin vertices, and its inertia from those voxels. With pads, each pad's mass
  (2 g tip, 4 g palm: pads.py) comes off its anchor body's pulp voxels, so hand + pads = the subject's hand mass.

Joints (anatomical; positive = flexion / abduction (away from the middle finger; the middle finger's + is radial) /
opposition, on both sides; left = mirror image of right). Ranges, degrees, from:
  [AAOS] the "AAOS normal" set (Greene & Heckman, AAOS 1994 / the 1965 handbook; books not reachable, values as
         reproduced by secondary sources): finger MCP 0-90 (hyperext. 45 passive),
         PIP 0-100, DIP 0-90; thumb MCP 0-50, IP 0-80 (hyperext. 20). CMC abduction 0-70: found in no reachable
         reproduction (unverified).
  [HUME] Hume et al., J Hand Surg Am 15:240 (1990): active MCP 100, PIP 105, DIP 85; thumb MCP 56, IP 73 (these
         maximal values are not in the abstract, which gives the functional ADL postures MCP 61, PIP 60, DIP 39,
         thumb MCP 21, IP 18: unverified as quoted).
  [LIN]  Lin, Wu, Huang, IEEE HUMO 2000: MCP abduction -15..15, PIP 0..110, DIP 0..90.
  [ELS]  El-Shennawy et al., J Hand Surg Am 26:1030 (2001): CMC flexion-extension arcs index 11, middle 7, ring 20,
         little 27 deg (index and middle are therefore fixed here).
  [COO]  Cooney et al., J Bone Joint Surg Am 63:1371 (1981): thumb CMC flexion-extension arc 53, abduction-adduction
         42, axial rotation 17 deg.
  [BAR]  Barakat, Field & Taylor, Hand 8:179-182 (2013), n = 100: CMC palmar abduction 61.2 +- 4.4, radial abduction
         62.9 +- 4.3, retroposition 31 +- 4 deg, MCP flexion 60 +- 5.5 / extension 8, IP flexion 88 / extension 12.
         (Before 2026-11-13 this docstring quoted "radial abduction ~55": wrong.)
  [KAP]  Kapandji, "Biomechanics of the thumb", in Tubiana (ed.) The Hand vol. 1, Saunders 1981, 404-422; Imaeda, An
         & Cooney, Hand Clin 8:9-15 (1992) (the citation "Kapandji, Hand Clin 8:1 (1992)" used here before 2026-11-13
         does not exist): the thumb column pronates during opposition through the CMC's conjunct rotation
         (non-orthogonal saddle axes: Hollister et al., J Orthop Res 10:454 (1992): fixed, non-intersecting axes,
         flexion-extension in the trapezium, abduction-adduction in the metacarpal base; Crisco et al., J Hand Surg
         Am 40:289 (2015): 124 +- 19 deg between them, 9.2 mm apart, flexion coupled with ~16 deg of internal
         rotation) plus MCP pronation; with orthogonal flex/abd hinges that rotation must come from the explicit
         opposition hinge, hence its range exceeds [COO]'s 17 deg of independent axial rotation.
  [KUR]  Kuroiwa et al., J Orthop Surg Res 13:288 (2018): in opposition the metacarpal pronates 31 deg (IQR 23-36) and
         the proximal phalanx 21.5 (15-30); palmar abduction metacarpal 25, phalanx 55.
  [TAN]  Tang, Christophel & Li, ISB 2005 (abstract): thumb nail pronation 144 +- 17 deg over the full opposition sweep.
* Thumb CMC: `S_thumb_cmc_flex` (about the palm normal: the metacarpal sweeps across the palm towards the little
  finger), `S_thumb_cmc_abd` (palmar abduction, away from the palm plane), `S_thumb_cmc_opp` (axial rotation about the
  metacarpal: pronation turns the pad to face the finger pads), applied in that order; then `S_thumb_mcp_flex`,
  `S_thumb_ip_flex` (axes fitted to TACO hand motion by an internal PCA: Thumb3 a0 for the IP;
  Thumb2 a0 for the MCP, which flexes with conjunct pronation, ~0.4 rad per rad, without which the thumb cannot
  reach the ring and little pads). At rest SOMA's metacarpal is 15.6 deg radial of the index metacarpal in the palm
  plane and 20.9 deg palmar of the palm plane (thumb_rest_angles) and the pad faces ulnar, so RANGES' thumb entries
  are offset from the clinical ones by that rest; hand v3 (build_hand(hand="v3"), THUMB_V3, thumb_ranges) states the
  CMC windows clinically and places them on each rig's own rest (the generated SMPL-X rig rests flat, 57 deg radial).
* Fingers: `S_f_mcp_abd` then `S_f_mcp_flex` (abduction first: its axis stays fixed in the metacarpal and the
  flexion axis turns with it, so abduction fades at full flexion as in a real MCP); `S_f_pip_flex`, `S_f_dip_flex`
  coupled by the fixed tendon `S_f_curl` = pip + 0.4 dip (the flexor torque at the DIP, FDP only, relative to the
  PIP, FDS + FDP: An et al., J Biomech 16:419 (1983); with 2/3 a fingertip load straightened the PIP while the DIP
  hyperflexed), driven by one position actuator. Passive springs, armature and damping on the DIP are 0.6x the
  PIP's (= 0.4 / (2/3)), so free motion follows DIP = 2/3 PIP; when a phalanx is blocked the tendon force keeps
  rising and the joints distal to the contact keep closing (the finger wraps).
* `S_ring_cmc_flex`, `S_little_cmc_flex`: flexion of the 4th/5th metacarpals (palm arch), axis tilted so that the
  heads also move radially (cupping).

Strength (#6, hand part; at strength 1.0): flexion caps 2.5-4x the extension caps (finger extensors' physiological
cross-section is ~1/3-1/4 of the flexors': Brand & Hollister, Clinical Mechanics of the Hand, 1999; Li et al.,
J Biomech 36:1419 (2003)). Finger shares of grip force index 0.30, middle 0.33, ring 0.22, little 0.15 (Radwin et
al., Ergonomics 35:1101 (1992); Kinoshita et al. 1996). Thumb caps from thumb tip forces (Mathiowetz et al., Arch
Phys Med Rehabil 66:69 (1985), right hand, men 60-64: tip pinch 15.8 lb = 70 N, key pinch 23.2 lb = 103 N; young men
20-24: 80 / 116 N). These are c000's caps; other subjects scale them by grip / pinch norms (hoigenbench.sim.strength:
grip_factor, thumb_factor). Measured (tests/test_hand_grasp.py):
full effort gives ~260 N summed normal force wrapping a 68 mm cylinder and a 50-77 N thumb force in a tripod pinch.
The summed normal force was compared with Jamar readings (300-450 N); a Jamar reads the fingers' pull, about half the
summed normal force. On the grip dynamometer rig (hoigenbench.validation.strength: a free 48 mm cylinder, the
fingers' resultant) c000's hand squeezes 260-300 N, 0.65-0.75 of Mathiowetz's men 60-64 (399 N); SMPL-X neutral
0.75 of its norm (results/body_v3/smplx/strength/). kp = cap_flex / margin
(0.5 rad for flexors): a flexion target >= 0.5-0.6 rad past contact squeezes at the (grip-scaled) cap.

Contact: skin friction 1.2 (dry skin on plastic or glass ~0.5-1.5), condim 4 (torsional friction, the soft-finger
model a pinch needs); body option `contact: v3` takes hoigenbench.sim.contact_model.HAND_SKIN_V3 instead (mu 1.0, torsion
(2/3) mu a = 4.3 mm from the measured fingertip patch) and its 7-point pads. Excludes: parent-child pairs, palm pieces that touch at rest, fingers that interpenetrate at
rest, hand pieces touching the forearm collider at rest, the palm and the thumb's proximal phalanx (the thenar
muscles insert on it; a rigid thenar would jam the thumb sweeping across the palm).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from ..assets import ASSETS_DIR
from ..assets import data_root as _assets_data_root

try:                                   # hoigenbench.sim.pads defines the interface
    from hoigenbench.sim.pads import PadAnchor
except ImportError:                    # pragma: no cover - identical local fallback (CONTRACT.md section 10.4)
    @dataclass
    class PadAnchor:                   # type: ignore[no-redef]
        body: str
        entity: str
        pos: tuple
        normal: tuple
        axis: tuple
        length: float
        width: float
        kind: str
        neighbors: tuple = ()

HAND_DATA = Path(__file__).with_name("hand_data")
RIG_FILE = HAND_DATA / "soma_hand_rig_right.npz"
DEFAULT_DATA_ROOT = ASSETS_DIR         # the vendored subjects (see data_root)
DEFAULT_SUBJECT = {"set": "clinicians", "version": "v2", "id": "c000"}
GEOM_VERSION = 6                       # bump when the geometry code changes (invalidates hand_data caches)

D = np.deg2rad

# ---- rig topology (SOMA-X hand, 25 joints) ----------------------------------------------------------------------
JOINTS = ("Wrist", "Thumb1", "Thumb2", "Thumb3", "ThumbEnd", "Index1", "Index2", "Index3", "Index4", "IndexEnd",
          "Middle1", "Middle2", "Middle3", "Middle4", "MiddleEnd", "Ring1", "Ring2", "Ring3", "Ring4", "RingEnd",
          "Pinky1", "Pinky2", "Pinky3", "Pinky4", "PinkyEnd")
PARENT = (0, 0, 1, 2, 3, 0, 5, 6, 7, 8, 0, 10, 11, 12, 13, 0, 15, 16, 17, 18, 0, 20, 21, 22, 23)
END = (4, 9, 14, 19, 24)
BODY_JOINTS = tuple(j for j in range(25) if j not in END)          # 20 bodies
CHILD = {j: next(c for c in range(1, 25) if PARENT[c] == j) for j in BODY_JOINTS if j}
PALM_PIECES = (0, 1, 5, 10, 15, 20)                                # hull bodies: Hand, Thumb1, X1
CAPSULE_JOINTS = tuple(j for j in BODY_JOINTS if j not in PALM_PIECES)
DISTAL = (3, 8, 13, 18, 23)
SOMA_FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
ANAT = {"Thumb": "thumb", "Index": "index", "Middle": "middle", "Ring": "ring", "Pinky": "little"}
LONG = ("Index", "Middle", "Ring", "Pinky")
SIDES = {"Right": "R", "Left": "L", "right": "R", "left": "L", "R": "R", "L": "L"}

# ---- joint table --------------------------------------------------------------------------------------------------
# Ranges in degrees (lo, hi), positive = flexion / abduction / opposition, relative to the rest pose (qpos = 0).
RANGES = {
    # thumb (rest: metacarpal 22 deg radial + 23 deg palmar abduction): [COO], [BAR], [KAP], [AAOS], [HUME]
    "thumb_cmc_flex": (-30.0, 45.0),     # radial abduction to ~52 deg [BAR] .. sweep across the palm
    "thumb_cmc_abd": (-30.0, 40.0),      # retroposition ~7 deg behind the palm plane .. palmar abduction ~63 [BAR]
    "thumb_cmc_opp": (-15.0, 60.0),      # supination .. pronation of the thumb column [COO] + [KAP] (see docstring)
    "thumb_mcp_flex": (-15.0, 60.0),     # [AAOS] 50, [HUME] 56; hyperextension ~15
    "thumb_ip_flex": (-20.0, 80.0),      # [AAOS] 80, hyperextension 20
    # fingers: [AAOS], [HUME], [LIN]
    "mcp_flex": (-30.0, 90.0),           # active hyperextension ~30 (passive 45) .. 90 [AAOS]
    "mcp_flex_little": (-30.0, 95.0),
    "mcp_abd_index": (-15.0, 20.0),
    "mcp_abd_middle": (-15.0, 15.0),
    "mcp_abd_ring": (-15.0, 15.0),
    "mcp_abd_little": (-10.0, 25.0),
    "pip_flex": (-10.0, 105.0),          # [HUME] 105 ([AAOS] 100, [LIN] 110)
    "dip_flex": (-10.0, 85.0),           # [HUME] 85 ([AAOS]/[LIN] 90)
    "ring_cmc_flex": (-5.0, 15.0),       # [ELS] 20 deg arc
    "little_cmc_flex": (-5.0, 22.0),     # [ELS] 27 deg arc
}
# ---- thumb kinematics v3 (build_hand(hand="v3"); task.yaml body hand: v3, preset v3) -------------------------------
# RANGES' thumb CMC entries are relative to the rig's rest pose and were set on SOMA's rest: first metacarpal 16 deg
# radial of the second in the palm plane and 21 deg palmar of the palm plane (thumb_rest_angles; the docstring's 22 /
# 23 are bind-pose values). A generated SMPL-X rig rests with the thumb flat in the palm plane and 57 deg radial (its
# T-pose), so the same rest-relative numbers put radial abduction at 12..87 deg and palmar abduction at -30..40: the
# thumb can neither adduct to the index finger nor sweep across the palm, and a held glass pushes it onto the
# radial-extension stop (results/body_v3/smplx/cup, 2026-11-13: cmc_flex -25 = 82 deg radial on 92 % of the hold).
# Hand v3 states the CMC windows as angles of the first metacarpal from the second / the palm plane (the clinical
# goniometry: [BAR], [COO], [AAOS]) and converts them per rig from its rest angles, so SOMA c000 gets RANGES back to
# within 0.5 deg and SMPL-X gets the same anatomy. Pronation stays rest-relative (the rest pad faces the fingers on
# both rigs); its upper end goes 60 -> 90: thumb pulp onto the index / middle pulp needs ~85 deg of roll about the
# metacarpal on the SMPL-X rig (Kapandji IK, tests/test_hand_v3_thumb.py) and Kapandji describes ~90 deg of pronation
# of the column between retroposition and full opposition [KAP]. MCP / IP, the fingers and the axes are v2's.
THUMB_V3 = {
    "radial": (-29.0, 60.0),      # deg, in the palm plane, + = away from the index metacarpal: swept across the palm
                                  # (29 deg past the index: SOMA rest 16 + RANGES' 45) .. radial abduction 60 ([BAR]
                                  # 62.9 +- 4.3; RANGES' SOMA-relative -30 was 46 and short of it)
    "palmar": (-31.0, 61.0),      # deg, out of the palm plane, + palmar: retroposition 31 +- 4 [BAR] (only from the
                                  # radially abducted thumb: joint_limits' retro coupling) .. palmar abduction 61 [BAR]
    "pronation": (-15.0, 90.0),   # deg about the metacarpal, rest-relative: supination 15 .. pronation 90 ([KUR]:
                                  # metacarpal 31 + proximal phalanx 21 deg of pronation in opposition; [TAN] 144 deg
                                  # of nail rotation over the whole sweep: 90 at the CMC hinge is a model choice that
                                  # makes pulp-to-pulp opposition reachable on the SMPL-X rig, see the Kapandji IK)
}
THUMB_V3_RELAXED = {"radial": 11.0, "palmar": 26.0}      # RELAXED_DEG's thumb (cmc flex 5, abd 5) on SOMA's rest
THUMB_CMC_KEYS = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp")
HAND_VERSIONS = ("v2", "v3")
# Curl tendon = pip + DIP_COEF * dip: the flexor torque at the DIP (FDP only) relative to the PIP (FDS + FDP); with
# FDP moment arms ~5 mm at the DIP and ~8 mm at the PIP and FDS ~8 mm at the PIP (An et al., J Biomech 16:419 (1983))
# and similar tensions, 0.3-0.6. 0.4 keeps a pad load from straightening the PIP while the DIP hyperflexes.
DIP_COEF = 0.4
FREE_RATIO = 2.0 / 3.0                   # DIP / PIP in free motion, set by the passive springs
PIPDIP_SPRING = 0.05                     # Nm/rad at the PIP; the DIP gets DIP_SCALE x (springs, armature, damping)
PIPDIP_DAMPING = 0.01                    # Nm s/rad at the PIP
DIP_SCALE = DIP_COEF / FREE_RATIO        # k_dip / k_pip = c_dip / (FREE_RATIO c_pip): free motion has dip = 2/3 pip
FREQ_HZ = 20.0                           # armature = kp / (2 pi f)^2: every PD joint <= 20 Hz (omega dt = 0.25)
ZETA = 1.0                               # kv = 2 zeta sqrt(kp * armature)

# Strength at 1.0: (cap_flex, cap_ext) in Nm (tendon: per unit of curl, i.e. the PIP torque; DIP gets DIP_COEF x),
# and the margin (rad) past which the PD force reaches cap_flex (kp = cap_flex / margin).
FINGER_SHARE = {"Index": 1.0, "Middle": 1.08, "Ring": 0.78, "Pinky": 0.55}
STRENGTH = {
    "mcp_flex": (3.0, 1.0, 0.5),
    "curl": (2.0, 0.6, 0.5),
    "mcp_abd": (0.6, 0.6, 0.3),
    "thumb_cmc_flex": (6.0, 2.5, 0.5),
    "thumb_cmc_abd": (5.0, 2.5, 0.5),
    "thumb_cmc_opp": (2.5, 1.2, 0.4),
    "thumb_mcp_flex": (3.5, 1.5, 0.5),
    "thumb_ip_flex": (2.0, 0.8, 0.5),
    "ring_cmc_flex": (1.0, 0.5, 0.3),
    "little_cmc_flex": (1.0, 0.5, 0.3),
}
INDEX_ABD_EXTRA = 1.3                    # first dorsal interosseous: index abduction is the strongest

# Thumb MCP/IP flexion axis: Thumb3 a0 of an internal PCA of TACO thumb IP rotations (joint_axes.json,
# 250 sequences) in the SOMA right-hand wrist frame (bind pose). Copied number.
THUMB_FLEX_AXIS_RIG = np.array([0.199, -0.059, -0.978])
# Thumb MCP: Thumb2 a0 of the same file: flexion with conjunct pronation (the axis is tilted ~24 deg towards the
# phalanx, so 1 rad of flexion pronates the thumb by ~0.4 rad).
THUMB_MCP_AXIS_RIG = np.array([0.786, -0.522, -0.330])
# convergence of the flexed fingers towards the scaphoid tubercle: tilt (deg) of the PIP/DIP (and half at the MCP)
# flexion axes about the palm normal
CONVERGE_DEG = {"Index": 0.0, "Middle": 3.0, "Ring": 6.0, "Pinky": 10.0}
CMC_TILT_DEG = {"Ring": 15.0, "Pinky": 25.0}

# ---- contact / looks ----------------------------------------------------------------------------------------------
SKIN = dict(condim="4", friction="1.2 0.01 0.0002", solref="0.01 1", solimp="0.95 0.99 0.001")
SKIN_RGBA = "0.80 0.66 0.56 1"
PART_TOL_MM = 2.0                        # split a hull while it bulges more than this (p99) out of the skin
MAX_PARTS = 3
MAX_HULL_VERTS = 64
THENAR_SPLIT = (0.45, 0.65)              # thumb-CMC skin: t < hi -> palm, t >= lo -> Thumb1 (t along the metacarpal)
HYPOTHENAR_SPLIT = (0.30, 0.45)          # little-CMC skin: t < hi -> palm, t >= lo -> Pinky1
VOXEL = 0.0015
RECESS_EXTRA = 0.0005                    # cavity behind a pad face = the pad's stop + this (CONTRACT.md 10.4, pads.py)
TIP_CAVITY = 0.005                       # tip pads are placed so that a cavity this deep clears the parent phalanx


# =================================================================================================================
# data
# =================================================================================================================
@lru_cache(maxsize=8)
def rig(key: str | None = None) -> dict:
    """A right-hand rig (wrist-local frames): None = the SOMA-X rig (hand_data/soma_hand_rig_right.npz); otherwise
    the file name of a generated rig in hoigenbench/assets/skin/ (rig_key(); SMPL-X subjects: their own hand,
    hoigenbench.sim.smplx_body). Keys: bind (25,4,4), tpose (25,4,4; wrist-local), V (n,3) bind skin, W (n,25)
    skinning weights, F (m,3) faces (SOMA: 2859 vertices, 5692 faces)."""
    path = RIG_FILE if key is None else ASSETS_DIR / "skin" / key
    r = np.load(path)
    T = r["t_pose_world"]
    return {"bind": r["bind_pose_world"].astype(float), "tpose": np.linalg.inv(T[0]) @ T,
            "V": r["bind_shape"].astype(float), "W": r["skinning_weights"].astype(float),
            "F": r["faces"].astype(np.int64)}


def rig_key(subject: dict | None) -> str | None:
    """The rig a subject's v2 hand is built from: None (SOMA-X's, every SOMA subject) or the SMPL-X subject's own
    (generated on demand)."""
    from . import smplx_body
    s = {**DEFAULT_SUBJECT, **(subject or {})}
    if not smplx_body.is_smplx(s):
        return None
    smplx_body.ensure(s)
    return smplx_body.rig_file(s["id"]).name


def rig_tag(key: str | None) -> str:
    """'' for the SOMA rig, else a cache-name marker naming the generated rig's subject ('smplx_v1_1_neutral_'), so
    caches derived from it are recognisable (gitignored; deleted when that subject is rebuilt)."""
    return "" if key is None else key.removesuffix("_hand_rig_right.npz") + "_"


def data_root() -> Path:
    return _assets_data_root()


def subject_dir(subject: dict | None) -> Path:
    s = {**DEFAULT_SUBJECT, **(subject or {})}
    from . import smplx_body
    if smplx_body.is_smplx(s):
        return smplx_body.ensure(s)
    return data_root() / "people" / s["set"] / s["version"] / s["id"]


M_MIRROR = np.diag([-1.0, 1.0, 1.0])     # native frame: left = right mirrored in x


def subject_dims(subject: dict | None, side: str = "Right") -> dict:
    """The subject's hand from body.xml, expressed in the RIGHT hand's frame (a left hand is mirrored in x):
    joint offsets, fingertip lengths (from the fitted distal capsules), the hand's mass and subject.json sizes."""
    return dims_from_body_xml(subject_dir(subject) / "body.xml", side)


def dims_from_body_xml(path: Path, side: str = "Right") -> dict:
    """subject_dims of the body.xml at `path` (and its subject.json)."""
    S = "Right" if SIDES[side] == "R" else "Left"
    path = Path(path)
    root = ET.parse(path).getroot()
    mir = M_MIRROR if S == "Left" else np.eye(3)

    def body(n):
        b = root.find(f".//body[@name='{S}Hand{n}']")
        if b is None:
            raise KeyError(f"{path}: no body {S}Hand{n}")
        return b

    def vec(s):
        return np.array([float(x) for x in s.split()])

    off = {}
    for n in ("Thumb1", "Thumb2", "Thumb3") + tuple(f"{f}{k}" for f in LONG for k in (2, 3, 4)):
        off[n] = mir @ vec(body(n).get("pos"))
    tips = {}
    for n in ("Thumb3",) + tuple(f"{f}4" for f in LONG):
        g = body(n).find("geom")
        r, hl = (float(x) for x in g.get("size").split())
        q = vec(g.get("quat"))
        z = Rotation.from_quat(q[[1, 2, 3, 0]]).apply([0, 0, 1])
        p = vec(g.get("pos"))
        ends = [mir @ (p + z * (hl + r)), mir @ (p - z * (hl + r))]
        tips[n] = float(max(np.linalg.norm(e) for e in ends))
    hand = root.find(f".//body[@name='{S}Hand']")
    mass = sum(float(b.find("inertial").get("mass")) for b in hand.iter("body") if b.find("inertial") is not None)
    fa_geom = root.find(f".//body[@name='{S}ForeArm']").find("geom")
    r_fa, hl_fa = (float(x) for x in fa_geom.get("size").split())
    q = vec(fa_geom.get("quat"))
    z = Rotation.from_quat(q[[1, 2, 3, 0]]).apply([0, 0, 1])
    c = vec(fa_geom.get("pos")) - vec(hand.get("pos"))            # forearm capsule relative to the wrist
    forearm = {"p0": mir @ (c - hl_fa * z), "p1": mir @ (c + hl_fa * z), "radius": r_fa}
    info = {}
    sj = path.with_name("subject.json")
    if sj.exists():
        js = json.loads(sj.read_text())
        info = {k: js.get("achieved", {}).get(k, js.get("targets", {}).get(k))
                for k in ("hand_length_cm", "hand_breadth_cm")}
    h = hashlib.sha1(path.read_bytes()).hexdigest()[:10]
    return {"offsets": off, "tips": tips, "mass": float(mass), "forearm": forearm, "info": info, "hash": h,
            "path": str(path)}


# =================================================================================================================
# rest skeleton and skin
# =================================================================================================================
def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    if s < 1e-12:
        return np.eye(3)
    return Rotation.from_rotvec(v / s * math.atan2(s, float(a @ b))).as_matrix()


def _unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def rest_skeleton(dims: dict) -> dict:
    """Joint positions P (25,3) and skinning rest rotations R (25,3,3) in the hand frame (right), bone_scale (24,),
    skin thickness scale g, and the thumb alignment rotation (dims["rig"]: the rig, rig_key(); absent = SOMA's)."""
    key = dims.get("rig")
    rg = rig(key)
    B, T = rg["bind"], rg["tpose"]
    off, tips = dims["offsets"], dims["tips"]
    P = np.zeros((25, 3))
    R = np.zeros((25, 3, 3))
    R[0] = np.eye(3)
    # thumb: subject CMC and metacarpal; phalanges straight along it (bind-pose shape), subject lengths
    P[1] = off["Thumb1"]
    P[2] = P[1] + off["Thumb2"]
    Ra = _rot_between(B[2, :3, 3] - B[1, :3, 3], P[2] - P[1])
    P[3] = P[2] + np.linalg.norm(off["Thumb3"]) * (Ra @ _unit(B[3, :3, 3] - B[2, :3, 3]))
    P[4] = P[3] + (tips["Thumb3"] - 0.0002) * (Ra @ _unit(B[4, :3, 3] - B[3, :3, 3]))
    for j in (1, 2, 3, 4):
        R[j] = Ra @ B[j, :3, :3]
    for f in LONG:
        j1 = JOINTS.index(f + "1")
        p2 = off[f + "2"]
        s = np.linalg.norm(p2) / np.linalg.norm(T[j1 + 1, :3, 3])
        P[j1] = T[j1, :3, 3] * s
        P[j1 + 1] = p2
        P[j1 + 2] = p2 + off[f + "3"]
        P[j1 + 3] = P[j1 + 2] + off[f + "4"]
        P[j1 + 4] = P[j1 + 3] + (tips[f + "4"] - 0.0002) * _unit(P[j1 + 3] - P[j1 + 2])
        R[j1] = _rot_between(T[j1 + 1, :3, 3] - T[j1, :3, 3], P[j1 + 1] - P[j1]) @ T[j1, :3, :3]
        for k in range(1, 5):
            R[j1 + k] = _rot_between(T[j1 + min(k + 1, 4), :3, 3] - T[j1 + min(k, 3), :3, 3],
                                     P[j1 + min(k + 1, 4)] - P[j1 + min(k, 3)]) @ T[j1 + k, :3, :3]
    bone_scale = np.array([np.linalg.norm(P[j] - P[PARENT[j]]) / np.linalg.norm(B[j, :3, 3] - B[PARENT[j], :3, 3])
                           for j in range(1, 25)])
    g = float(np.exp(np.log(bone_scale).mean()))
    out = {"P": P, "R": R, "bone_scale": bone_scale, "g": g, "R_thumb": Ra}
    if key is not None:
        # the thumb's flexion axes (THUMB_*_AXIS_RIG) are given in SOMA's bind frame: turn them with the rotation of
        # SOMA's bind thumb metacarpal onto this one (for a SOMA subject that is R_thumb itself)
        Bs = rig()["bind"]
        out["R_thumb_axes"] = _rot_between(Bs[2, :3, 3] - Bs[1, :3, 3], P[2] - P[1])
        out["rig"] = key
    return out


def rest_skin(sk: dict) -> np.ndarray:
    """Linear-blend skin of the rig's bind shape onto the rest skeleton: v = sum_j w_j (R_j g Rb_j^T (v - pb_j) + p_j)."""
    rg = rig(sk.get("rig"))
    Binv = np.linalg.inv(rg["bind"])
    loc = np.einsum("jab,vb->jva", Binv[:, :3, :3], rg["V"]) + Binv[:, None, :3, 3]
    posed = np.einsum("jab,jvb->jva", sk["R"], sk["g"] * loc) + sk["P"][:, None, :]
    return np.einsum("vj,jva->va", rg["W"], posed)


def closed_skin(V: np.ndarray, F: np.ndarray):
    """trimesh of the skin with the wrist opening capped by a fan (watertight). From the earlier hand model."""
    import trimesh
    mesh = trimesh.Trimesh(V, F, process=False)
    edges = mesh.edges_sorted
    bnd = edges[trimesh.grouping.group_rows(edges, require_count=1)]
    nxt: dict[int, list[int]] = {}
    for a, b in bnd:
        nxt.setdefault(int(a), []).append(int(b))
        nxt.setdefault(int(b), []).append(int(a))
    loop = [int(bnd[0][0])]
    prev = None
    while True:
        cur = loop[-1]
        cand = [x for x in nxt[cur] if x != prev]
        if not cand or cand[0] == loop[0]:
            break
        prev = cur
        loop.append(cand[0])
    c = len(V)
    V2 = np.r_[V, V[loop].mean(0, keepdims=True)]
    fan = np.array([[loop[i], loop[(i + 1) % len(loop)], c] for i in range(len(loop))])
    closed = trimesh.Trimesh(V2, np.r_[F, fan], process=False)
    if not closed.is_winding_consistent:
        closed = trimesh.Trimesh(V2, np.r_[F, fan[:, ::-1]], process=False)
    if closed.volume < 0:
        closed.invert()
    return closed


def palm_normal(P: np.ndarray) -> np.ndarray:
    """Unit palmar normal (towards the palm side) of the plane wrist / index MCP / little MCP (right hand: ~ -z)."""
    n = _unit(np.cross(P[6] - P[0], P[21] - P[0]))
    return n if n[2] < 0 else -n


def vertex_groups(V: np.ndarray, P: np.ndarray, key: str | None = None) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """(owner (V,), {body joint: vertex ids for its collider}). `owner` is a partition (mass); the collider groups
    overlap in the thenar/hypothenar split bands so that the hulls leave no gap. key: the rig (rig_key())."""
    W = rig(key)["W"]
    own = W.argmax(1)
    for e in END:
        own[own == e] = e - 1
    groups = {j: np.where(own == j)[0] for j in BODY_JOINTS}

    def t_along(j, c):
        u = P[c] - P[j]
        L = np.linalg.norm(u)
        return ((V - P[j]) @ (u / L)) / L

    t1 = t_along(1, 2)
    t5 = t_along(20, 21)
    th, hy = groups[1], groups[20]
    groups[0] = np.unique(np.r_[groups[0], th[t1[th] < THENAR_SPLIT[1]], hy[t5[hy] < HYPOTHENAR_SPLIT[1]]])
    groups[1] = th[t1[th] >= THENAR_SPLIT[0]]
    groups[20] = hy[t5[hy] >= HYPOTHENAR_SPLIT[0]]
    mid_th, mid_hy = 0.5 * sum(THENAR_SPLIT), 0.5 * sum(HYPOTHENAR_SPLIT)
    own = own.copy()
    own[th[t1[th] < mid_th]] = 0
    own[hy[t5[hy] < mid_hy]] = 0
    return own, groups


# =================================================================================================================
# collider fitting (from the earlier hand model: fit_capsule, decimate_hull, palm part split)
# =================================================================================================================
def _seg_dist(X: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    d = p1 - p0
    t = np.clip(((X - p0) @ d) / max(float(d @ d), 1e-18), 0.0, 1.0)
    return np.linalg.norm(X - (p0 + t[:, None] * d), axis=1)


def _perp_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e1 = np.cross(u, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 0.3:
        e1 = np.cross(u, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def fit_capsule(X: np.ndarray, child: np.ndarray, free_end: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares capsule (p0, p1, r) to surface points X (body frame, joint at the origin). The segment runs along
    the bone (origin -> child joint), both ends may shift sideways; a fingertip's distal end also slides along the
    bone. Robust (soft-L1, 1 mm) residual dist(X, segment) - r. From the earlier hand model's fit_capsule."""
    L = float(np.linalg.norm(child))
    u = child / L
    e1, e2 = _perp_basis(u)
    loc = np.c_[X @ u, X @ e1, X @ e2]
    c = loc[:, 1:].mean(0)
    r0 = float(np.median(np.linalg.norm(loc[:, 1:] - c, axis=1)))
    s0 = (loc[:, 0].max() - r0) if free_end else L

    def unpack(x):
        s = x[5] if free_end else L
        return x[0] * e1 + x[1] * e2, s * u + x[2] * e1 + x[3] * e2, x[4]

    def resid(x):
        p0, p1, r = unpack(x)
        return _seg_dist(X, p0, p1) - r

    x0 = [c[0], c[1], c[0], c[1], r0] + ([s0] if free_end else [])
    lo = [-0.02] * 4 + [0.002] + ([0.3 * L] if free_end else [])
    hi = [0.02] * 4 + [0.03] + ([2.0 * L] if free_end else [])
    sol = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=1e-3)
    p0, p1, r = unpack(sol.x)
    return p0, p1, float(r)


def decimate_hull(X: np.ndarray, max_verts: int = MAX_HULL_VERTS) -> np.ndarray:
    """Indices of <= max_verts hull vertices: greedily drop the vertex whose removal loses the least hull volume."""
    idx = np.asarray(ConvexHull(X).vertices)
    while len(idx) > max_verts:
        remaining = [ConvexHull(X[np.delete(idx, i)]).volume for i in range(len(idx))]
        idx = np.delete(idx, int(np.argmax(remaining)))
    return idx


def _approx_bulge(ids: np.ndarray, V: np.ndarray, N: np.ndarray, tree, per_m2: float = 1e6) -> float:
    """p99 (mm) of how far the convex hull of V[ids] sticks out of the skin."""
    import trimesh
    X = V[ids]
    h = ConvexHull(X)
    m = trimesh.Trimesh(X, h.simplices, process=False)
    S, _ = trimesh.sample.sample_surface(m, max(int(m.area * per_m2), 200), seed=0)
    _, k = tree.query(S)
    return float(np.percentile(np.einsum("ij,ij->i", S - V[k], N[k]), 99) * 1000)


def _best_split(ring: np.ndarray, V, N, F, tree, rng):
    """Plane split of a vertex group minimising the larger of the two parts' hull bulges; faces straddling the plane
    give their vertices to both parts (no gap)."""
    X = V[ring]
    c = X.mean(0)
    _, evecs = np.linalg.eigh(np.cov((X - c).T))
    dirs = list(evecs.T) + list(rng.normal(size=(20, 3)))
    in_group = np.isin(F, ring).all(1)
    best = None
    for dv in dirs:
        dv = dv / np.linalg.norm(dv)
        for off in np.percentile((X - c) @ dv, [30, 40, 50, 60, 70]):
            side = ((V - c) @ dv) > off
            fa = side[F]
            straddle = F[fa.any(1) & ~fa.all(1) & in_group].ravel()
            A = np.union1d(ring[side[ring]], straddle)
            Bp = np.union1d(ring[~side[ring]], straddle)
            if len(A) < 8 or len(Bp) < 8:
                continue
            try:
                s = max(_approx_bulge(A, V, N, tree), _approx_bulge(Bp, V, N, tree))
            except Exception:
                continue
            if best is None or s < best[0]:
                best = (s, A, Bp)
    return best


def hull_template(V: np.ndarray, groups: dict, rig_id: str | None = None) -> dict[str, list[list[int]]]:
    """{joint name: [vertex ids of each convex part]} for the palm pieces (grown by one face ring, split while the
    hull bulges > PART_TOL_MM, decimated to MAX_HULL_VERTS) and the distal phalanges (one part: the colliders under
    the pads are these hulls, recessed). Computed once per rig (SOMA's: the default subject) and cached in
    hand_data/ (a generated rig's with its marker, rig_tag); the vertex ids are reused for every subject."""
    F = rig(rig_id)["F"]
    key = hashlib.sha1(np.ascontiguousarray(rig(rig_id)["V"]).tobytes()
                       + f"{PART_TOL_MM},{MAX_PARTS},{MAX_HULL_VERTS},{THENAR_SPLIT},{HYPOTHENAR_SPLIT},"
                         f"{GEOM_VERSION}".encode()).hexdigest()[:12]
    path = HAND_DATA / f"hull_template_{rig_tag(rig_id)}{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    N = closed_skin(V, F).vertex_normals[: len(V)]
    tree = cKDTree(V)
    rng = np.random.default_rng(0)
    out = {}
    for j in PALM_PIECES + DISTAL:
        ids = groups[j]
        parts = [np.unique(F[np.isin(F, ids).any(1)])]
        bulges = [_approx_bulge(parts[0], V, N, tree)]
        while j in PALM_PIECES and len(parts) < MAX_PARTS and max(bulges) > PART_TOL_MM:
            w = int(np.argmax(bulges))
            sp = _best_split(parts[w], V, N, F, tree, rng)
            if sp is None or sp[0] > bulges[w] - 0.5:
                break
            parts[w:w + 1] = [sp[1], sp[2]]
            bulges[w:w + 1] = [_approx_bulge(sp[1], V, N, tree), _approx_bulge(sp[2], V, N, tree)]
        out[JOINTS[j]] = [[int(i) for i in p[decimate_hull(V[p])]] for p in parts]
    try:
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(out))
        os.replace(tmp, path)
    except OSError:
        pass
    return out


# =================================================================================================================
# per-subject geometry (cached)
# =================================================================================================================
@dataclass
class Geom:
    name: str                  # suffix, e.g. "c0"
    joint: int                 # body joint index
    type: str                  # "capsule" | "mesh"
    p0: np.ndarray | None = None
    p1: np.ndarray | None = None
    radius: float = 0.0
    verts: np.ndarray | None = None     # body frame


def _geoms(V: np.ndarray, P: np.ndarray, groups: dict, tpl: dict) -> list[Geom]:
    out = []
    for j in BODY_JOINTS:
        if j in PALM_PIECES:
            for i, ids in enumerate(tpl[JOINTS[j]]):
                X = V[ids] - P[j]
                X = X[ConvexHull(X).vertices]
                out.append(Geom(f"c{i}", j, "mesh", verts=X))
        else:
            X = V[groups[j]] - P[j]
            p0, p1, r = fit_capsule(X, P[CHILD[j]] - P[j], free_end=j in DISTAL)
            out.append(Geom("c0", j, "capsule", p0=p0, p1=p1, radius=r))
    return out


def _mass_properties(V: np.ndarray, own: np.ndarray, P: np.ndarray, total: float, pads: list[dict] | None = None,
                     spec: dict | None = None, rig_id: str | None = None) -> dict[int, dict]:
    """Per body: mass, com (body frame) and inertia (3,3) about the com, from the voxelised closed skin; each voxel
    belongs to the owner of its nearest skin vertex; voxel mass = total / n_voxels. With pads, each pad's mass is
    taken off its anchor body (first from the voxels of the pulp it replaces, the cavity behind its face; at most
    half the body), the rest from all bodies in proportion, so that hand + pads = `total`."""
    closed = closed_skin(V, rig(rig_id)["F"])
    X = closed.voxelized(pitch=VOXEL).fill().points
    _, k = cKDTree(V).query(X)
    vown = own[k]
    w = np.full(len(X), total / len(X))
    if pads:
        rest = 0.0
        for pg in pads:
            grp = "tip" if pg["kind"] == "tip" else "palm"
            m_pad, depth = spec[grp]["mass"], spec[grp]["depth"]
            j = pg["joint"]
            n, a, wv = _pad_frame(pg)
            Y = X - P[j] - pg["pos"]
            body = vown == j
            pulp = body & (np.abs(Y @ a) <= pg["length"] / 2) & (np.abs(Y @ wv) <= pg["width"] / 2) & \
                (Y @ n >= -depth)
            take = min(m_pad, 0.5 * w[body].sum())
            mp = w[pulp].sum()
            if mp >= take:
                w[pulp] *= 1 - take / mp
            else:
                w[pulp] = 0.0
                others = body & ~pulp
                w[others] *= 1 - (take - mp) / w[others].sum()
            rest += m_pad - take
        w *= (total - sum(spec["tip" if pg["kind"] == "tip" else "palm"]["mass"] for pg in pads)) / w.sum()
    out = {}
    for j in BODY_JOINTS:
        sel = vown == j
        Y = X[sel] - P[j]
        wj = w[sel]
        if sel.sum() < 4 or wj.sum() <= 0:
            raise ValueError(f"body {JOINTS[j]} owns only {sel.sum()} voxels")
        m = float(wj.sum())
        c = (wj[:, None] * Y).sum(0) / m
        r = Y - c
        Ic = np.eye(3) * (wj * (r * r).sum(1)).sum() - (wj[:, None] * r).T @ r + np.eye(3) * m * VOXEL ** 2 / 6
        out[j] = {"mass": m, "com": c, "inertia": Ic}
    return out


def _ray_exit(eqs: list[np.ndarray], s: np.ndarray, n: np.ndarray) -> float | None:
    """Largest t at which the ray s + t n leaves one of the convex polytopes (hull equations A x + b <= 0) it
    crosses; None if it crosses none."""
    best = None
    for eq in eqs:
        an = eq[:, :3] @ n
        ds = -(eq[:, :3] @ s + eq[:, 3])
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ds / an
        t_in = np.max(t[an < -1e-12], initial=-np.inf)
        t_out = np.min(t[an > 1e-12], initial=np.inf)
        if np.all(ds[np.abs(an) <= 1e-12] >= 0) and t_in <= t_out and np.isfinite(t_out):
            best = t_out if best is None else max(best, t_out)
    return best


def _pad_geometry(V: np.ndarray, own: np.ndarray, P: np.ndarray, geoms: list[Geom], frames: dict,
                  tpl: dict, rig_id: str | None = None) -> list[dict]:
    """Pad centre / normal / axis / size (body frame, right hand) on the distal phalanges and the palm eminences,
    from the skin's palmar-facing vertices; the centre lies on the outer skin hull (the distal phalanx's own hull, or
    the outermost palm-piece hull), i.e. where the unrecessed rigid colliders' surface is."""
    import trimesh
    Vn = trimesh.Trimesh(V, rig(rig_id)["F"], process=False).vertex_normals
    out = []
    for j in DISTAL:
        g = next(x for x in geoms if x.joint == j)
        a = _unit(g.p1 - g.p0)
        n = frames[j]["pad_normal"]
        n = _unit(n - (n @ a) * a)
        ids = np.where((own == j) & (Vn @ n > 0.6))[0]
        X = V[ids] - P[j]
        s = (X - g.p0) @ a
        L = float(np.linalg.norm(g.p1 - g.p0))
        sc = float(np.clip(np.median(s), 0.25 * L, L))
        c = g.p0 + sc * a
        t = _ray_exit([ConvexHull(V[tpl[JOINTS[j]][0]] - P[j]).equations], c, n)
        pos = c + (t if t is not None else g.radius) * n
        lat = np.cross(a, n)
        length = float(np.clip(np.percentile(s, 90) - np.percentile(s, 10), 0.008, 0.018))
        width = float(np.clip(np.percentile(X @ lat, 90) - np.percentile(X @ lat, 10), 0.007, 0.016))
        # keep the pad's cavity (footprint x TIP_CAVITY deep) clear of the parent phalanx's capsule: move the pad's
        # proximal edge distally (its distal edge stays) until no cavity point lies inside that capsule
        par = next(x for x in geoms if x.joint == PARENT[j])
        q0, q1 = par.p0 + P[PARENT[j]] - P[j], par.p1 + P[PARENT[j]] - P[j]
        for _ in range(40):
            gu, gv, gd = np.meshgrid(np.linspace(-0.5, 0.5, 9), np.linspace(-0.5, 0.5, 5), np.linspace(0, 1, 5))
            pts = (pos + np.outer(gu.ravel() * length, a) + np.outer(gv.ravel() * width, lat)
                   - np.outer(gd.ravel() * TIP_CAVITY, n))
            if (_seg_dist(pts, q0, q1) > par.radius + 0.0003).all() or length <= 0.008:
                break
            length -= 0.0005
            pos = pos + 0.00025 * a
        out.append({"joint": j, "kind": "tip", "pos": pos, "normal": n, "axis": a, "length": length, "width": width})
    # eminences, in a palm frame (distal = wrist -> middle MCP, radial = little MCP -> index MCP, palmar normal):
    # palm-owned, palmar-facing skin in the radial (thenar) / ulnar (hypothenar) third of the palm between 15 and 60 %
    # of its length; the pad sits at the apex (the 30 % most palmar of that patch)
    dpal = _unit(P[11] - P[0])
    rad = P[6] - P[21]
    rad = _unit(rad - (rad @ dpal) * dpal)
    npal = np.cross(dpal, rad)
    npal = npal if npal @ palm_normal(P) > 0 else -npal
    half = 0.5 * float((P[6] - P[21]) @ rad)
    Lp = float(np.linalg.norm(P[11] - P[0]))
    mid = 0.5 * (P[6] + P[21])
    for kind, cmc, child in (("thenar", 1, 2), ("hypothenar", 20, 21)):
        u = P[child] - P[cmc]
        L = np.linalg.norm(u)
        lc = (V - mid) @ rad / half
        dc = (V - P[0]) @ dpal / Lp
        side_ok = (lc > 0.33) if kind == "thenar" else (lc < -0.33)
        cand = np.where(side_ok & (dc > 0.15) & (dc < 0.6) & (own == 0) & (Vn @ npal > 0.3))[0]
        h = V[cand] @ npal
        ids = cand[h >= np.percentile(h, 70)]
        R_ = V[cand]                                               # the eminence patch (size)
        X = V[ids]
        n = _unit(Vn[ids].mean(0))
        c = X.mean(0)
        # onto the outermost palm-piece hull along n (the hulls overlap; the pad face is the outer skin)
        eqs = [ConvexHull(gg.verts + P[gg.joint] - P[0]).equations for gg in geoms if gg.joint in PALM_PIECES]
        s0 = c - P[0] - 0.015 * n
        t = _ray_exit(eqs, s0, n)
        pos = s0 + t * n if t is not None else c - P[0]
        Y = (R_ - c) - np.outer((R_ - c) @ n, n)
        _, ev = np.linalg.eigh(Y.T @ Y)
        axis = _unit(ev[:, -1])
        if axis @ (u / L) < 0:
            axis = -axis
        lat = np.cross(axis, n)
        length = float(np.clip(np.percentile(Y @ axis, 90) - np.percentile(Y @ axis, 10), 0.015, 0.035))
        width = float(np.clip(np.percentile(Y @ lat, 90) - np.percentile(Y @ lat, 10), 0.012, 0.025))
        out.append({"joint": 0, "kind": kind, "pos": pos, "normal": n, "axis": axis, "length": length,
                    "width": width})
    return out


def clip_hull(X: np.ndarray, n: np.ndarray, off: float) -> np.ndarray:
    """Vertices of conv(X) intersected with the half-space n . x <= off (n unit)."""
    h = ConvexHull(X)
    dist = X @ n - off
    keep = [X[i] for i in h.vertices if dist[i] <= 0]
    edges = set()
    for tri in h.simplices:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edges.add((min(a, b), max(a, b)))
    for a, b in edges:
        if (dist[a] > 0) != (dist[b] > 0):
            t = dist[a] / (dist[a] - dist[b])
            keep.append(X[a] + t * (X[b] - X[a]))
    Y = np.array(keep)
    return Y[ConvexHull(Y).vertices]


def pad_recess_spec(pad_params: dict | None) -> dict:
    """Depth (m) of the cavity behind each pad face (the pad's stop + 0.5 mm) and the pad masses, from
    hoigenbench.sim.pads' parameters."""
    from hoigenbench.sim.pads import resolve_params
    pp = resolve_params(pad_params)
    return {"tip": {"depth": float(pp["tip"]["stop"]) + RECESS_EXTRA, "mass": float(pp["tip"]["mass"])},
            "palm": {"depth": float(pp["palm"]["stop"]) + RECESS_EXTRA, "mass": float(pp["palm"]["mass"])}}


def _pad_frame(pg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = _unit(pg["normal"])
    a = _unit(pg["axis"] - (pg["axis"] @ n) * n)
    return n, a, np.cross(n, a)


def _recess(geoms: list[Geom], pads: list[dict], P: np.ndarray, V: np.ndarray, tpl: dict, spec: dict) -> list[Geom]:
    """Colliders with a cavity behind every pad: each distal phalanx becomes its skin hull clipped by a plane
    `depth` behind its pad face; every palm-piece hull reaching into a palm pad's footprint (+2 mm) is clipped by the
    plane `depth` behind that pad's face. Dorsal and side surfaces are kept."""
    out = []
    tip = {pg["joint"]: pg for pg in pads if pg["kind"] == "tip"}
    palm = [pg for pg in pads if pg["kind"] != "tip"]
    for g in geoms:
        if g.joint in tip:
            pg = tip[g.joint]
            n, _, _ = _pad_frame(pg)
            X = V[tpl[JOINTS[g.joint]][0]] - P[g.joint]
            Y = clip_hull(X, n, float(n @ pg["pos"]) - spec["tip"]["depth"])
            out.append(Geom("c0", g.joint, "mesh", verts=Y))
            continue
        if g.type == "mesh" and g.joint in PALM_PIECES:
            Y = g.verts
            for pg in palm:
                n, a, w = _pad_frame(pg)
                # cavity sample points (footprint + 1 mm, depth 0..depth) in this body's frame
                gu, gv, gd = np.meshgrid(np.linspace(-0.5, 0.5, 11), np.linspace(-0.5, 0.5, 9), np.linspace(0, 1, 7))
                cav = (pg["pos"] + P[0] - P[g.joint] + np.outer(gu.ravel() * (pg["length"] + 0.002), a)
                       + np.outer(gv.ravel() * (pg["width"] + 0.002), w)
                       - np.outer(gd.ravel() * spec["palm"]["depth"], n))
                eq = ConvexHull(Y).equations
                if ((cav @ eq[:, :3].T + eq[:, 3]).max(1) < 0).any():
                    off = float(n @ (pg["pos"] + P[0] - P[g.joint])) - spec["palm"]["depth"]
                    Y = clip_hull(Y, n, off)
            out.append(Geom(g.name, g.joint, "mesh", verts=Y))
            continue
        out.append(g)
    return out


def joint_frames(P: np.ndarray, R_thumb: np.ndarray) -> dict[int, dict]:
    """Anatomical axes per body (right hand, body frame = hand frame at rest)."""
    n_p = palm_normal(P)
    fr: dict[int, dict] = {}
    for f in LONG:
        j1 = JOINTS.index(f + "1")
        d = _unit(P[j1 + 2] - P[j1 + 1])
        n = _unit(n_p - (n_p @ d) * d)
        a = _unit(np.cross(d, n))                                   # flexion: d -> n
        beta = D(CONVERGE_DEG[f])
        # tilt towards the thumb side for convergence: rotate about n so that flexion also moves the tip radially
        a_conv = Rotation.from_rotvec(n * beta * _radial_sign(P)).apply(a)
        a_mcp = Rotation.from_rotvec(n * 0.5 * beta * _radial_sign(P)).apply(a)
        radial = f in ("Index", "Middle")
        abd = -n if radial else n                                   # + = away from the middle finger (middle: radial)
        fr[j1 + 1] = {"abd": abd, "flex": a_mcp, "d": d, "n": n}
        fr[j1 + 2] = {"flex": a_conv, "d": d, "n": n}
        fr[j1 + 3] = {"flex": a_conv, "d": d, "n": n, "pad_normal": n}
        if f in CMC_TILT_DEG:
            u = _unit(P[j1 + 1] - P[j1])
            ac = _unit(np.cross(u, n_p))
            ac = Rotation.from_rotvec(n_p * D(CMC_TILT_DEG[f]) * _radial_sign(P)).apply(ac)
            fr[j1] = {"flex": ac}
    u = _unit(P[2] - P[1])
    a_t = R_thumb @ THUMB_FLEX_AXIS_RIG
    dt = _unit(P[3] - P[2])
    a_t = _unit(a_t - (a_t @ dt) * dt)
    pad = _unit(np.cross(a_t, _unit(P[4] - P[3])))
    fr[1] = {"flex": n_p.copy(), "abd": _unit(np.cross(u, n_p)), "opp": -u, "u": u}
    fr[2] = {"flex": _unit(R_thumb @ THUMB_MCP_AXIS_RIG)}
    fr[3] = {"flex": a_t, "pad_normal": pad}
    return fr


def _radial_sign(P: np.ndarray) -> float:
    """Sign of a rotation about the palm normal that moves a distal-pointing finger radially (towards the thumb)."""
    n_p = palm_normal(P)
    d = _unit(P[12] - P[11])
    radial = _unit(P[6] - P[16])                                   # index MCP - ring MCP
    return 1.0 if np.cross(n_p, d) @ radial > 0 else -1.0


def thumb_rest_angles(P: np.ndarray) -> tuple[float, float]:
    """(radial, palmar) angles in degrees of the first metacarpal (CMC -> MCP) at rest: from the second metacarpal in
    the palm plane (+ = away from the index finger) and from the palm plane (+ = palmar). SOMA's rig: (15.6, 20.9);
    SMPL-X neutral: (57.0, 0.2). The thumb CMC hinges start from this posture (qpos = 0)."""
    n_p = palm_normal(P)
    u = _unit(P[2] - P[1])
    ui = _unit(P[6] - P[5])
    inp = lambda v: _unit(v - (v @ n_p) * n_p)
    radial = math.degrees(math.acos(float(np.clip(inp(u) @ inp(ui), -1.0, 1.0))))
    palmar = math.degrees(math.asin(float(np.clip(u @ n_p, -1.0, 1.0))))
    return radial, palmar


def thumb_ranges(P: np.ndarray, hand: str = "v2") -> tuple[dict[str, tuple[float, float]], dict]:
    """Thumb CMC ranges (deg, rest-relative like RANGES) for this rig and the anchors they were converted with:
    hand "v2": RANGES as they are (anchors {}); "v3": THUMB_V3's anatomical windows placed on the rig's rest angles
    (anchors {"radial_rest", "palmar_rest", "relaxed": {cmc flex / abd deg}}). MCP / IP are RANGES' either way."""
    if hand not in HAND_VERSIONS:
        raise ValueError(f"hand must be one of {HAND_VERSIONS}, not {hand!r}")
    if hand == "v2":
        return {k: RANGES[k] for k in THUMB_CMC_KEYS}, {}
    r, pl = thumb_rest_angles(P)
    rad, pal, pro = THUMB_V3["radial"], THUMB_V3["palmar"], THUMB_V3["pronation"]
    rng = {"thumb_cmc_flex": (round(r - rad[1], 3), round(r - rad[0], 3)),      # flexion sweeps towards the fingers
           "thumb_cmc_abd": (round(pal[0] - pl, 3), round(pal[1] - pl, 3)),
           "thumb_cmc_opp": pro}
    anchors = {"radial_rest": round(r, 3), "palmar_rest": round(pl, 3),
               "relaxed": {"thumb_cmc_flex": round(r - THUMB_V3_RELAXED["radial"], 3),
                           "thumb_cmc_abd": round(THUMB_V3_RELAXED["palmar"] - pl, 3)},
               "windows": dict(THUMB_V3)}
    return rng, anchors


@lru_cache(maxsize=8)
def _geometry_cached(dims_json: str, spec_json: str, colliders: str = "hull") -> dict:
    dims = json.loads(dims_json, object_hook=_np_hook)
    dims["offsets"] = {k: np.asarray(v, float) for k, v in dims["offsets"].items()}
    spec = json.loads(spec_json)
    rid = dims.get("rig")                          # the rig (rig_key()); absent = SOMA's
    sk = rest_skeleton(dims)
    V = rest_skin(sk)
    P = sk["P"]
    own, groups = vertex_groups(V, P, rid)
    tpl = hull_template(V, groups, rid)
    geoms = _geoms(V, P, groups, tpl)
    frames = joint_frames(P, sk.get("R_thumb_axes", sk["R_thumb"]))
    pads = _pad_geometry(V, own, P, geoms, frames, tpl, rid)
    if colliders == "capsule":                     # body v3: capsules fitted to the skin, pads unchanged
        geoms = _capsule_geoms(V, P, groups, pads, spec, capsule_key(dims_json, spec_json), rid)
    elif spec:
        geoms = _recess(geoms, pads, P, V, tpl, spec)
    inert = _mass_properties(V, own, P, dims["mass"], pads if spec else None, spec or None, rid)
    return {"sk": sk, "V": V, "own": own, "groups": groups, "geoms": geoms, "frames": frames, "inertia": inert,
            "pads": pads, "dims": dims, "spec": spec, "colliders": colliders, "rig": rid}


def rig_geometry_key(key: str) -> str:
    """The geometry key a generated rig file carries (smplx_body.model_key: changes whenever its geometry does)."""
    with np.load(ASSETS_DIR / "skin" / key, allow_pickle=False) as z:
        return str(z["key"])


def capsule_key(dims_json: str, spec_json: str) -> str:
    """The hand-capsule cache key: the inputs of the fit. SOMA subjects: dims + pad spec, as always (their keys are
    unchanged). Generated rigs (SMPL-X): without the hand's mass and body.xml's sha1, which change with a mass-only
    rebuild (smplx_body GENERATOR_VERSION) that leaves the fit's inputs alone; the rig file's geometry key stands in
    for the skin (it changes with smplx_body.GEOMETRY_VERSION, the model or the betas), next to the dims' joint offsets,
    tip lengths, forearm and pad spec. Hand kinematics / rest-pose code changes must bump GEOM_VERSION (in the key)."""
    d = json.loads(dims_json)
    if d.get("rig") is None:
        return dims_json + spec_json
    d.pop("mass", None)
    d.pop("hash", None)
    d["rig_geometry_key"] = rig_geometry_key(d["rig"])
    return json.dumps(d, sort_keys=True) + spec_json


def _capsule_geoms(V: np.ndarray, P: np.ndarray, groups: dict, pads: list[dict], spec: dict, key: str,
                   rig_id: str | None = None) -> list[Geom]:
    """`colliders: capsule` (body v3): every hand collider a capsule fitted to the rig skin by
    hoigenbench.sim.colliders.fit_hand_capsules (asymmetric robust least squares, kept inside the skin): one per
    phalanx (distal ones and the thumb's included), two along each finger metacarpal and the thumb metacarpal, three
    or more along the palm (radial / thenar, middle, ulnar / hypothenar). The pads (same anchors as with hulls) keep a
    cavity `stop + 0.5 mm` deep behind their faces: no capsule enters it (keep-out points), and the pulp skin in front
    of it is left out of the fit. Cached in hoigenbench/assets/skin/hand_capsules_<key>.json."""
    from . import colliders as col
    h = hashlib.sha1(f"{key},{col.FIT_VERSION},{col.HAND_DELTA},{col.HAND_IN_FREE},{col.HAND_GUARD_RADIUS},"
                     f"{col.HAND_SELECT_WITHIN},{col.CAVITY_MARGIN},{json.dumps(col.HAND_PLAN)},"
                     f"{GEOM_VERSION}".encode()).hexdigest()[:12]
    path = col.SKIN_DIR / f"hand_capsules_{rig_tag(rig_id)}{h}.json"
    col.USED_CACHES.add(path.name)
    if path.exists():
        caps = {int(j): [col.Capsule(np.array(c[:3]), np.array(c[3:6]), c[6]) for c in cs]
                for j, cs in json.loads(path.read_text())["capsules"].items()}
    else:
        kinds, axes = {}, {}
        for j in BODY_JOINTS:
            if j == 0:
                kinds[j], axes[j] = "palm", P[11] - P[0]
            elif j == 1:
                kinds[j], axes[j] = "thumb_metacarpal", P[2] - P[1]
            elif j in (5, 10, 15, 20):
                kinds[j], axes[j] = "metacarpal", P[j + 1] - P[j]
            else:
                kinds[j], axes[j] = "phalanx", P[CHILD[j]] - P[j]
        closed = closed_skin(V, rig(rig_id)["F"])
        depth = {"tip": spec["tip"]["depth"], "palm": spec["palm"]["depth"]} if spec else None
        caps, info = col.fit_hand_capsules(V, np.asarray(closed.vertices), np.asarray(closed.faces),
                                           {j: groups[j] for j in BODY_JOINTS}, P, kinds, axes,
                                           pads if spec else None, depth)
        try:
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"frame": "right hand frame at rest (hand.py rest_skeleton), metres",
                                       "pads": bool(spec), "info": {JOINTS[j]: i for j, i in info.items()},
                                       "capsules": {str(j): [c.as_list() for c in cs] for j, cs in caps.items()}}))
            os.replace(tmp, path)
        except OSError:
            pass
    return [Geom(f"c{i}", j, "capsule", p0=c.p0 - P[j], p1=c.p1 - P[j], radius=float(c.radius))
            for j in BODY_JOINTS for i, c in enumerate(caps[j])]


def _np_hook(d):
    return {k: (np.array(v) if isinstance(v, list) and k in ("p0", "p1") else v) for k, v in d.items()}


def mean_dims(dr: dict, dl: dict) -> dict:
    """The hand both sides are built from: the mean of the right and the mirrored-left subject_dims (offsets and tips
    rounded to 1e-9 m), the right side's hash."""
    d = {k: v for k, v in dr.items() if k != "path"}
    d["offsets"] = {k: np.round(0.5 * (dr["offsets"][k] + dl["offsets"][k]), 9) for k in dr["offsets"]}
    d["tips"] = {k: round(0.5 * (dr["tips"][k] + dl["tips"][k]), 9) for k in dr["tips"]}
    d["mass"] = round(0.5 * (dr["mass"] + dl["mass"]), 9)
    d["hash"] = dr["hash"]
    return d


def _dims_json(dims: dict) -> str:
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        return o
    return json.dumps(conv(dims), sort_keys=True)


def hand_geometry(subject: dict | None = None, side: str = "Right", pads: bool = True,
                  pad_params: dict | None = None, colliders: str = "hull") -> dict:
    """The fitted hand of this subject in the right-hand frame (shared by both sides; see below). pads: recess
    the colliders behind the pads and take the pads' mass off the hand (see pad_recess_spec). colliders: "hull"
    (body v2) or "capsule" (body v3: _capsule_geoms)."""
    # both sides from the mean of the right and the mirrored left body.xml (they differ by ~1e-5 m), so that the
    # left hand is the exact mirror image of the right one
    d = mean_dims(subject_dims(subject, "Right"), subject_dims(subject, "Left"))
    rk = rig_key(subject)
    if rk is not None:                             # a generated rig (SMPL-X); SOMA subjects' dims stay as they were
        d["rig"] = rk
    spec = pad_recess_spec(pad_params) if pads else {}
    if colliders == "capsule":
        # the forearm next to the hand (used for the hand-forearm excludes) is the body's capsule nearest the wrist
        from . import colliders as col
        d["forearm"] = col.hand_forearm({**DEFAULT_SUBJECT, **(subject or {})})
        return _geometry_cached(_dims_json(d), json.dumps(spec, sort_keys=True), "capsule")
    return _geometry_cached(_dims_json(d), json.dumps(spec, sort_keys=True))


# =================================================================================================================
# the contract object
# =================================================================================================================
@dataclass
class HandParts:
    side: str                          # "Right" | "Left"
    palm_children_xml: str             # inside <body name="{Side}Hand"> after its wrist joints
    palm_inertial_xml: str | None      # replaces the Hand body's <inertial>
    assets_xml: str
    tendon_xml: str
    equality_xml: str
    actuator_xml: str
    contact_xml: str
    joints: list[dict]
    actuators: list[dict]
    grip_channels: list[str]
    entity_map: dict[str, str]
    pad_anchors: list
    relaxed_pose: dict[str, float]
    # extras (not in the contract): sizes and fit numbers, the excluded pairs, fingertip sites
    info: dict = field(default_factory=dict)
    excludes: list[tuple[str, str]] = field(default_factory=list)
    sites: dict[str, str] = field(default_factory=dict)       # finger -> fingertip site name
    default_xml: str = ""                                      # children of <default> (set by insert_pads)

    @property
    def joint_names(self) -> list[str]:
        return [j["name"] for j in self.joints]

    @property
    def actuator_names(self) -> list[str]:
        return [a["name"] for a in self.actuators]

    @property
    def body_names(self) -> list[str]:
        return list(self.entity_map)


def _f(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.ravel(v))


def body_name(S: str, j: int) -> str:
    return f"{S}Hand" if j == 0 else f"{S}Hand{JOINTS[j]}"


RELAXED_DEG = {
    # a relaxed hand resting palm-down on the thigh: light finger cascade, thumb slightly flexed against the index
    "thumb_cmc_flex": 5.0, "thumb_cmc_abd": 5.0, "thumb_cmc_opp": 5.0, "thumb_mcp_flex": 10.0, "thumb_ip_flex": 10.0,
    "index_mcp_flex": 20.0, "middle_mcp_flex": 24.0, "ring_mcp_flex": 28.0, "little_mcp_flex": 32.0,
    "index_mcp_abd": 2.0, "middle_mcp_abd": 0.0, "ring_mcp_abd": 2.0, "little_mcp_abd": 5.0,
    "ring_cmc_flex": 2.0, "little_cmc_flex": 4.0,
    # curl tendon = pip + 0.4 dip (see the curl tendon below), free-motion dip = 2/3 pip: pip 30/35/38/40 deg
}
RELAXED_PIP_DEG = {"index": 30.0, "middle": 35.0, "ring": 38.0, "little": 40.0}


# Joint limits (body option limits: stiff). MuJoCo's default limit (solref 0.02 1, solimp 0.9 0.95) is soft on light
# finger joints: a flexor at its cap pushed fingers 6-23 deg past their range (run fable-v3: L_little_pip 23 deg; idle
# hands 4-6 deg), failing the rubric's joint-limit check (> 2 deg) for any firm grip. 2*dt time constant, impedance
# 0.99-0.999: ~1000x less overshoot (a full-effort fist: 0.1 deg vs 4.3).
# Stiff limits need the noslip pass (task.yaml physics noslip_iterations > 0; drink_water uses 10, and sets
# body.limits: stiff). Without it the pads' contacts stick-slip against the now rigid finger joints: a padded
# full-effort fist chatters (0.03 rad/s rms), a tripod on the threaded cap jams (1200 N), a power grasp on the filled
# bottle blows up. With noslip 10 none of that happens, and the strength calibration is unchanged (whole-hand grip
# 257-268 N vs 260; tripod thumb ~44 N steady either way; the earlier "104-124 N" was a stick-slip sample, see
# tests/test_hand_grasp.py). Softer settings do not avoid the chatter: every impedance tried above the default
# (solref 0.004-0.04, solimp 0.95-0.999, graded widths) chattered without noslip (2026-11-09).
# scene.py warns about stiff limits without noslip.
# MCP abduction gets a 0.015 s time constant (same impedance, so statically as stiff: a full fist stays within
# 0.3 deg). Abduction limits that are also impulsively rigid (0.004-0.01 s) jammed a finger that slipped off the
# bottle at full curl effort: pinned sideways, its tip pad drove 14 mm into the ring metacarpal (4.6 kN) and stayed
# stuck after the hand opened (fable-v3's policy replayed from a snapshot; 0.015 s: 0.2 kN, 3 mm, freed). 0.02 s
# (MuJoCo's default) also frees it but let abduction overshoot 3 deg on impacts and failed the reference controller's
# re-screw on one seed (84 vs 94-96 at 0.004 / 0.015 s, same code).
STIFF_LIMIT_SOLREF = "0.004 1"
STIFF_ABD_LIMIT_SOLREF = "0.015 1"
STIFF_LIMIT_SOLIMP = "0.99 0.999 0.001"


LIMIT_CHOICES = ("soft", "stiff", "v3")   # v3: hoigenbench.sim.joint_limits (stiff hand limits + coupled limits)


def default_limits() -> str:
    """The joint-limit option when none is given: $HGB_BODY_LIMITS (soft | stiff | v3), else soft."""
    import os
    return os.environ.get("HGB_BODY_LIMITS", "soft").lower()


def _contact_patches(G: dict, mp, skin: dict, options: dict, bn) -> dict[int, str]:
    """Body option contact: v3 with hoigenbench.sim.contact_model.PATCHES: rigid sphere patches
    (hoigenbench.sim.pads.build_patches) on the proximal / middle phalanges and the mid-palm, placed on whatever
    colliders G has (hulls or capsules): joint index -> geom XML for that body. {} otherwise."""
    from . import contact_model as cm
    if options.get("contact", "v2") == "v2" or not cm.PATCHES:
        return {}
    from scipy.spatial import ConvexHull as _Hull
    from .pads import PATCH_DEFAULTS, PatchSegment, build_patches
    pp = {**PATCH_DEFAULTS, **(cm.PATCH_PARAMS or {})}
    P, fr, geoms = G["sk"]["P"], G["frames"], G["geoms"]
    r, dz = float(pp["sphere_radius"]), float(pp["protrude"])
    segs = []                                          # (joint, outer points in its body frame, normal, footprint, kind)
    targets = [(2, fr[3]["pad_normal"])] + [(JOINTS.index(f + "1") + k, fr[JOINTS.index(f + "1") + k]["n"])
                                            for f in LONG for k in (1, 2)]
    for j, n in targets:                               # phalanges: a flat face on the capsule's palmar side
        g = next((x for x in geoms if x.joint == j and x.type == "capsule"), None)
        if g is None:
            continue
        a = _unit(g.p1 - g.p0)
        n = _unit(np.asarray(n, float) - (np.asarray(n, float) @ a) * a)
        b = np.cross(n, a)
        L, w, h = float(np.linalg.norm(g.p1 - g.p0)), pp["lateral"] * g.radius, g.radius + dz
        outer = [g.p0 + t * (g.p1 - g.p0) + h * n for t in pp["along"]]
        mid = g.p0 + 0.5 * (g.p1 - g.p0) + h * n
        outer += [mid + w * b, mid - w * b]
        segs.append((j, outer, n, ((pp["along"][-1] - pp["along"][0]) * L + 2 * r, 2 * w + 2 * r), "phalanx"))
    # mid-palm: each point on the outermost palm-region collider along the palm normal (the palm's hollow is kept)
    n_p = palm_normal(P)
    dpal = _unit(P[11] - P[0])
    rad = P[6] - P[21]
    rad = _unit(rad - (rad @ dpal) * dpal)
    cols = []
    for g in geoms:
        if g.joint not in PALM_PIECES:
            continue
        if g.type == "capsule":
            cols.append((g.joint, lambda x, g=g: _seg_dist(x[None] - P[g.joint], g.p0, g.p1)[0] <= g.radius))
        else:
            eq = _Hull(g.verts).equations
            cols.append((g.joint, lambda x, g=g, eq=eq: bool(np.all(eq[:, :3] @ (x - P[g.joint]) + eq[:, 3] <= 1e-9))))
    c0 = P[0] + 0.55 * (P[11] - P[0])
    by_owner: dict[int, list] = {}
    offs = pp["palm_offsets"]
    for u, v in offs:
        s = c0 + u * dpal + v * rad - 0.03 * n_p
        ts = np.arange(0.06, 0.0, -0.00025)
        hit = next(((t, j) for t in ts for j, inside in cols if inside(s + t * n_p)), None)
        if hit is None:
            continue
        t, j = hit
        by_owner.setdefault(j, []).append(s + (t + dz) * n_p - P[j])
    span = 2 * max(abs(u) for u, _ in offs) + 2 * r, 2 * max(abs(v) for _, v in offs) + 2 * r
    for j, outer in by_owner.items():
        segs.append((j, outer, n_p, span, "palm"))
    n_palm = sum(len(o) for o in by_owner.values())
    out: dict[int, str] = {}
    for j, outer, n, foot, kind in segs:
        seg = PatchSegment(body=bn(j), outer=[tuple(mp(q)) for q in outer], normal=tuple(mp(n)), footprint=foot,
                           kind=kind, cells=n_palm if kind == "palm" else 0)
        out[j] = out.get(j, "") + build_patches([seg], skin, pp)[bn(j)]
    return out


def build_hand(side: str, subject: dict | None = None, gravcomp: bool = True, visual_skin: bool = False,
               pads: bool = True, pad_params: dict | None = None, limits: str | None = None,
               options: dict | None = None, hand: str = "v2") -> HandParts:
    """The hand of `subject` for `side` ("Right" | "Left"); see the module docstring and CONTRACT.md section 10.3.

    hand: "v2" (RANGES as they are) or "v3" (the thumb CMC ranges, coupled limits and relaxed pose placed on this
    rig's rest angles: THUMB_V3 / thumb_ranges; geometry, axes, fingers and strength unchanged).

    gravcomp: put gravcomp="1" on the hand's bodies and actuatorgravcomp on its joints (body.py's convention, so the
    hand's weight is carried through the capped joint actuators). visual_skin: add the rigid skin pieces as visual
    geoms (group 2, no contact, no mass). pads (default): the hand is meant to carry hoigenbench.sim.pads pads on
    `pad_anchors` (build_pads(hp.pad_anchors, pad_params); insert_pads() does the XML): the rigid colliders are
    recessed `stop + 0.5 mm` behind every pad face and the pads' mass is taken off the hand, so hand + pads = the
    subject's hand mass. pads=False: unrecessed colliders, full mass (a hand used without pads).
    options: body-v3 options (body.BODY_OPTION_CHOICES: colliders, contact, selfcol); None = body v2."""
    from .body import body_options
    options = body_options(options)
    limits = limits or default_limits()
    S = "Right" if SIDES[side] == "R" else "Left"
    p = SIDES[side]
    subject = {**DEFAULT_SUBJECT, **(subject or {})}
    G = hand_geometry(subject, S, pads, pad_params, colliders=options["colliders"])
    left = S == "Left"
    Mv = M_MIRROR if left else np.eye(3)              # positions / polar vectors
    P = G["sk"]["P"]
    fr = G["frames"]
    thumb_rng, thumb_anchors = thumb_ranges(P, hand)   # hand v3: anatomical CMC windows on this rig's rest

    def mp(v):                                         # mirror a position or polar vector
        return Mv @ np.asarray(v, float)

    def ma(v):                                         # mirror a hinge axis (pseudovector): -M a
        return (-Mv @ np.asarray(v, float)) if left else np.asarray(v, float)

    bn = lambda j: body_name(S, j)

    # ---- joint and actuator specs ------------------------------------------------------------------------------
    joints: list[dict] = []
    acts: list[dict] = []
    jxml: dict[int, list[str]] = {j: [] for j in BODY_JOINTS}

    def add_joint(j, name, axis, rng_deg, kind, kp=0.0, kv=0.0, cap=(0.0, 0.0), armature=0.0, damping=0.0,
                  stiffness=0.0, grip=None, finger=None):
        rng = (D(rng_deg[0]), D(rng_deg[1]))
        joints.append(dict(name=name, link=bn(j), kind=kind, range=rng, kp=kp, kv=kv, cap_flex=cap[0],
                           cap_ext=cap[1], armature=armature, damping=damping, stiffness=stiffness,
                           finger=finger, grip_channel=grip))
        attrs = (f'name="{name}" type="hinge" axis="{_f(ma(axis))}" limited="true" range="{_f(rng)}" '
                 f'armature="{armature:.6g}" damping="{damping:.6g}"')
        if stiffness:
            attrs += f' stiffness="{stiffness:.6g}" springref="0"'
        if limits in ("stiff", "v3"):         # v3 keeps the stiff hand limits (hoigenbench.sim.joint_limits)
            sr = STIFF_ABD_LIMIT_SOLREF if name.endswith("_mcp_abd") else STIFF_LIMIT_SOLREF
            attrs += f' solreflimit="{sr}" solimplimit="{STIFF_LIMIT_SOLIMP}"'
        attrs += f' actuatorfrclimited="true" actuatorfrcrange="{-cap[1]:.6g} {cap[0]:.6g}"'
        if gravcomp:
            attrs += ' actuatorgravcomp="true"'
        jxml[j].append(f"<joint {attrs}/>")

    from .strength import grip_factor, thumb_factor
    # the subject's fingers / thumb vs c000's (grip / pinch norms by sex and age; hoigenbench.sim.strength; 1.0 for
    # c000): the caps only
    gf, tf = grip_factor(subject), thumb_factor(subject)

    from . import joint_dynamics as JD
    dyn_v3 = options.get("dynamics") == "v3"   # joint dynamics v3: human time constants, armature as a numerical aid

    def pd(key, share=1.0):
        cf, ce, margin = STRENGTH[key]
        cf, ce = cf * share, ce * share
        kp = cf / margin                   # gains from c000's caps: per-subject strength scales the caps only
        if dyn_v3:                         # body option dynamics v3 (hoigenbench.sim.joint_dynamics): first-order servo
            kv, c_max = JD.servo(kp, JD.TAU_THUMB.get(key, JD.TAU_FINGER), JD.FINGER_PASSIVE_DAMPING, JD.FINGER_REL_HI)
            arm = JD.armature(c_max)       # the least armature implicitfast needs for that damping at 2 ms
        else:
            arm = kp / (2 * math.pi * FREQ_HZ) ** 2
            kv = 2 * ZETA * math.sqrt(kp * arm)
        f = tf if key.startswith("thumb") else gf
        return cf * f, ce * f, kp, kv, arm

    # dynamics v3: the stiffness channel's relaxed end (rel_lo) and passive damping per actuator (body.load_body
    # writes them into <custom> for body.Actuation and hoigenbench.sim.servo)
    dyn_extra = (lambda: dict(rel_lo=JD.FINGER_REL_LO, rel_hi=JD.FINGER_REL_HI, cpas=JD.FINGER_PASSIVE_DAMPING)) \
        if dyn_v3 else dict

    def actuated(j, name, axis, rng_key, key, share=1.0, grip=None, finger=None, damping=0.01):
        cf, ce, kp, kv, arm = pd(key, share)
        if dyn_v3:
            damping = JD.FINGER_PASSIVE_DAMPING
        rng = thumb_rng.get(rng_key, RANGES[rng_key])
        add_joint(j, name, axis, rng, "actuated", kp, kv, (cf, ce), arm, damping, grip=grip, finger=finger)
        acts.append(dict(name=name, kind="joint", target=name, ctrlrange=(D(rng[0]), D(rng[1])), kp=kp, kv=kv,
                         cap_flex=cf, cap_ext=ce, group=f"{p}_hand", grip_channel=grip, finger=finger, **dyn_extra()))

    # thumb
    gT = f"{p}_thumb"
    actuated(1, f"{p}_thumb_cmc_flex", fr[1]["flex"], "thumb_cmc_flex", "thumb_cmc_flex", grip=gT, finger="thumb",
             damping=0.02)
    actuated(1, f"{p}_thumb_cmc_abd", fr[1]["abd"], "thumb_cmc_abd", "thumb_cmc_abd", grip=gT, finger="thumb",
             damping=0.02)
    actuated(1, f"{p}_thumb_cmc_opp", fr[1]["opp"], "thumb_cmc_opp", "thumb_cmc_opp", grip=gT, finger="thumb",
             damping=0.01)
    actuated(2, f"{p}_thumb_mcp_flex", fr[2]["flex"], "thumb_mcp_flex", "thumb_mcp_flex", grip=gT, finger="thumb")
    actuated(3, f"{p}_thumb_ip_flex", fr[3]["flex"], "thumb_ip_flex", "thumb_ip_flex", grip=gT, finger="thumb")
    tendons = []
    for f in LONG:
        a = ANAT[f]
        j1 = JOINTS.index(f + "1")
        share = FINGER_SHARE[f]
        gc = f"{p}_{a}"
        if f in CMC_TILT_DEG:
            actuated(j1, f"{p}_{a}_cmc_flex", fr[j1]["flex"], f"{a}_cmc_flex", f"{a}_cmc_flex", grip=gc, finger=a)
        abd_share = share * (INDEX_ABD_EXTRA if f == "Index" else 1.0)
        actuated(j1 + 1, f"{p}_{a}_mcp_abd", fr[j1 + 1]["abd"], f"mcp_abd_{a}", "mcp_abd", abd_share, finger=a)
        actuated(j1 + 1, f"{p}_{a}_mcp_flex", fr[j1 + 1]["flex"], "mcp_flex_little" if f == "Pinky" else "mcp_flex",
                 "mcp_flex", share, grip=gc, finger=a)
        cf, ce, kp, kv0, arm = pd("curl", share)
        if dyn_v3:      # tendon-space servo: kv = kp tau; the PIP sees kv (coef 1), the DIP 0.16 kv (< DIP_SCALE arm).
            # PIPDIP_DAMPING stays: it damps the mode the tendon servo cannot see (PIP and DIP moving oppositely at a
            # constant tendon length; with the numerical armature, 6e-4 left it at zeta 0.07 and a resting fingertip
            # limit-cycled at 2 deg/s rms; 0.01 is ~critical for PIPDIP_SPRING and that armature).
            # The armature rule holds in tendon space: the tendon sees 1 / (1 / arm + c^2 / (DIP_SCALE arm)) =
            # arm / (1 + c^2 / DIP_SCALE), so the PIP (and DIP) armature is that factor larger (without it a full-effort
            # fist buzzed at the little DIP, 24 deg/s rms).
            kv, pipdip_damping = kv0, PIPDIP_DAMPING
            arm = arm * (1 + DIP_COEF ** 2 / DIP_SCALE)
        else:
            # tendon-space inertia: 1 / (1 / arm + c^2 / (DIP_SCALE arm)) -> kv for zeta = 1
            kv = 2 * ZETA * math.sqrt(kp * arm / (1 + DIP_COEF ** 2 / DIP_SCALE))
            pipdip_damping = PIPDIP_DAMPING
        for k, (jn, key, c, sc) in enumerate(((f"{p}_{a}_pip_flex", "pip_flex", 1.0, 1.0),
                                              (f"{p}_{a}_dip_flex", "dip_flex", DIP_COEF, DIP_SCALE))):
            add_joint(j1 + 2 + k, jn, fr[j1 + 2 + k]["flex"], RANGES[key], "coupled", 0.0, 0.0, (c * cf, c * ce),
                      sc * arm, sc * pipdip_damping, sc * PIPDIP_SPRING, grip=gc, finger=a)
            joints[-1]["tendon"] = f"{p}_{a}_curl"
            joints[-1]["tendon_coef"] = c
        tn = f"{p}_{a}_curl"
        lo = D(RANGES["pip_flex"][0]) + DIP_COEF * D(RANGES["dip_flex"][0])
        hi = D(RANGES["pip_flex"][1]) + DIP_COEF * D(RANGES["dip_flex"][1])
        tendons.append(f'<fixed name="{tn}"><joint joint="{p}_{a}_pip_flex" coef="1"/>'
                       f'<joint joint="{p}_{a}_dip_flex" coef="{DIP_COEF:.9g}"/></fixed>')
        acts.append(dict(name=tn, kind="tendon", target=tn, ctrlrange=(lo, hi), kp=kp, kv=kv, cap_flex=cf, cap_ext=ce,
                         group=f"{p}_hand", grip_channel=gc, finger=a,
                         free_ratio=FREE_RATIO, coef={"pip": 1.0, "dip": DIP_COEF}, **dyn_extra()))
    if limits == "v3":                   # coupled limits (MCP abduction vs flexion, thumb CMC) as fixed tendons
        from .joint_limits import hand_couplings
        tendons += [c.xml() for c in hand_couplings(p, ranges={j["name"]: j["range"] for j in joints}, thumb=hand)]

    # ---- bodies --------------------------------------------------------------------------------------------------
    geoms = G["geoms"]
    inert = G["inertia"]
    assets = []
    gc_attr = ' gravcomp="1"' if gravcomp else ""

    from .contact_model import hand_skin, pad_params as _contact_pad_params      # body option contact
    skin = hand_skin(options.get("contact"), SKIN)
    patch_xml = _contact_patches(G, mp, skin, options, lambda j: body_name(S, j))        # {} unless enabled

    def geom_xml(g: Geom) -> str:
        name = f"{bn(g.joint)}_{g.name}"
        common = (f'condim="{skin["condim"]}" friction="{skin["friction"]}" solref="{skin["solref"]}" '
                  f'solimp="{skin["solimp"]}" rgba="{SKIN_RGBA}"'
                  + (f' priority="{skin["priority"]}"' if "priority" in skin else ""))     # contact v3
        if g.type == "capsule":
            return (f'<geom name="{name}" type="capsule" fromto="{_f(np.r_[mp(g.p0), mp(g.p1)])}" '
                    f'size="{g.radius:.9g}" {common}/>')
        mesh = f"{bn(g.joint)}_m{g.name[1:]}"
        X = g.verts @ Mv.T
        assets.append(f'<mesh name="{mesh}" vertex="{_f(X)}" inertia="convex"/>')
        return f'<geom name="{name}" type="mesh" mesh="{mesh}" {common}/>'

    def inertial_xml(j) -> str:
        e = inert[j]
        I = Mv @ e["inertia"] @ Mv.T
        return (f'<inertial pos="{_f(mp(e["com"]))}" mass="{e["mass"]:.9g}" '
                f'fullinertia="{_f([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])}"/>')

    skin_xml = _visual_skin(G, S, Mv, assets) if visual_skin else {}
    sites = {}

    def body_xml(j: int, ind: str) -> list[str]:
        lines = []
        rel = P[j] - P[PARENT[j]]
        lines.append(f'{ind}<body name="{bn(j)}" pos="{_f(mp(rel))}"{gc_attr}>')
        lines.append(f"{ind}  {inertial_xml(j)}")
        lines += [f"{ind}  {x}" for x in jxml[j]]
        lines += [f"{ind}  {geom_xml(g)}" for g in geoms if g.joint == j]
        if j in patch_xml:
            lines.append(f"{ind}  {patch_xml[j]}")
        if j in skin_xml:
            lines.append(f"{ind}  {skin_xml[j]}")
        lines += _children(j, ind + "  ")
        lines.append(f"{ind}</body>")
        return lines

    def _children(j: int, ind: str) -> list[str]:
        out = []
        for c in range(1, 25):
            if PARENT[c] != j:
                continue
            if c in END:
                nm = f"{S}Hand{JOINTS[c]}"
                sites[JOINTS[c][:-3]] = nm
                out.append(f'{ind}<site name="{nm}" pos="{_f(mp(P[c] - P[j]))}" size="0.002" group="4" '
                           f'rgba="1 0.1 0.1 1"/>')
            else:
                out += body_xml(c, ind)
        return out

    palm_lines = [geom_xml(g) for g in geoms if g.joint == 0]
    if 0 in patch_xml:
        palm_lines.append(patch_xml[0])
    if 0 in skin_xml:
        palm_lines.append(skin_xml[0])
    for c in (1, 5, 10, 15, 20):
        palm_lines += body_xml(c, "")
    palm_children = "\n".join(palm_lines)

    # ---- contact --------------------------------------------------------------------------------------------------
    excludes = _excludes(G, S, palm_children, inertial_xml(0), "\n".join(assets), tendons, gravcomp, Mv)
    contact_xml = "\n".join(f'<exclude body1="{a}" body2="{b}"/>' for a, b in excludes)

    # ---- actuators ------------------------------------------------------------------------------------------------
    act_xml = []
    for a in acts:
        tgt = f'joint="{a["target"]}"' if a["kind"] == "joint" else f'tendon="{a["target"]}"'
        act_xml.append(f'<position name="{a["name"]}" {tgt} kp="{a["kp"]:.6g}" kv="{a["kv"]:.6g}" '
                       f'ctrlrange="{_f(a["ctrlrange"])}" forcerange="{-a["cap_ext"]:.6g} {a["cap_flex"]:.6g}"/>')

    # ---- pads, entities, relaxed pose ------------------------------------------------------------------------------
    from hoigenbench.sim.pads import soma_neighbors
    all_bodies = [bn(j) for j in BODY_JOINTS]
    pads = []
    for pg in G["pads"]:
        j = pg["joint"]
        neighbors = soma_neighbors(bn(j), all_bodies)
        pads.append(PadAnchor(body=bn(j), entity=bn(j), pos=tuple(mp(pg["pos"])), normal=tuple(mp(pg["normal"])),
                              axis=tuple(mp(pg["axis"])), length=pg["length"], width=pg["width"], kind=pg["kind"],
                              neighbors=neighbors))
    entity = {bn(j): (f"{S}Hand" if j in (5, 10, 15, 20) else bn(j)) for j in BODY_JOINTS}
    relaxed = {f"{p}_{k}": D(v) for k, v in {**RELAXED_DEG, **thumb_anchors.get("relaxed", {})}.items()}
    for a, pip in RELAXED_PIP_DEG.items():
        relaxed[f"{p}_{a}_curl"] = D(pip) * (1 + DIP_COEF * FREE_RATIO)
        relaxed[f"{p}_{a}_pip_flex"] = D(pip)
        relaxed[f"{p}_{a}_dip_flex"] = D(pip) * FREE_RATIO

    sk = G["sk"]
    info = {"bone_scale": sk["bone_scale"].round(4).tolist(), "skin_scale_g": round(sk["g"], 4),
            "mass_kg": round(sum(e["mass"] for e in inert.values()), 7),
            "hand_length_m": round(float(np.linalg.norm(P[14] - P[0])), 4),
            "subject_hand_length_cm": G["dims"]["info"].get("hand_length_cm"),
            "subject_hand_breadth_cm": G["dims"]["info"].get("hand_breadth_cm"),
            "rest_joint_pos": {bn(j): mp(P[j]).round(6).tolist() for j in range(25) if j not in END},
            "body_xml_hash": G["dims"]["hash"], "subject_hand_mass_kg": round(G["dims"]["mass"], 6),
            "pads": bool(G["spec"]), "pad_recess": G["spec"],
            "pad_mass_kg": round(G["dims"]["mass"] - sum(e["mass"] for e in inert.values()), 7),
            "hand": hand, "thumb": {"ranges_deg": {k: list(v) for k, v in thumb_rng.items()},
                                    "rest_angles_deg": dict(zip(("radial", "palmar"), thumb_rest_angles(P))),
                                    **thumb_anchors}}
    if options.get("contact", "v2") != "v2":          # the pads' params for this contact option (None = v2)
        info["pad_params"] = _contact_pad_params(options["contact"])
    return HandParts(side=S, palm_children_xml=palm_children, palm_inertial_xml=inertial_xml(0),
                     assets_xml="\n".join(assets), tendon_xml="\n".join(tendons), equality_xml="",
                     actuator_xml="\n".join(act_xml), contact_xml=contact_xml, joints=joints, actuators=acts,
                     grip_channels=[f"{p}_{a}" for a in ("thumb", "index", "middle", "ring", "little")],
                     entity_map=entity, pad_anchors=pads, relaxed_pose=relaxed, info=info, excludes=excludes,
                     sites=sites)


def _visual_skin(G: dict, S: str, Mv: np.ndarray, assets: list) -> dict[int, str]:
    """Rigid skin pieces per body as visual-only mesh geoms."""
    V, own, P = G["V"], G["own"], G["sk"]["P"]
    F = rig(G.get("rig"))["F"]
    fown = np.array([np.bincount(r, minlength=25).argmax() for r in own[F]])
    out = {}
    for j in BODY_JOINTS:
        Fj = F[fown == j]
        if not len(Fj):
            continue
        ids, inv = np.unique(Fj, return_inverse=True)
        X = (V[ids] - P[j]) @ Mv.T
        Fl = inv.reshape(-1, 3)
        if Mv[0, 0] < 0:
            Fl = Fl[:, ::-1]
        nm = f"{body_name(S, j)}_skin"
        assets.append(f'<mesh name="{nm}" vertex="{_f(X)}" face="{" ".join(map(str, Fl.ravel()))}" inertia="shell"/>')
        out[j] = (f'<geom name="{nm}" type="mesh" mesh="{nm}" contype="0" conaffinity="0" group="2" mass="0" '
                  f'rgba="0.85 0.70 0.60 1"/>')
    return out


EXCLUDE_MARGIN = 0.002


def _excludes(G, S, palm_children, palm_inertial, assets, tendons, gravcomp, Mv) -> list[tuple[str, str]]:
    """Body pairs to exclude: parent-child; any two palm pieces (Hand, Thumb1, X1) within EXCLUDE_MARGIN at rest; any
    pair interpenetrating at rest; hand bodies touching the forearm collider at rest ("{S}ForeArm"); the palm and the
    thumb's proximal phalanx."""
    import mujoco
    fa = G["dims"]["forearm"]
    xml = f"""<mujoco><compiler angle="radian" autolimits="true"/><option gravity="0 0 0"/>
<asset>{assets}</asset><worldbody>
<body name="{S}ForeArm"><geom name="fa" type="capsule" size="{fa['radius']:.9g}"
 fromto="{_f(np.r_[Mv @ np.asarray(fa['p0']), Mv @ np.asarray(fa['p1'])])}"/>
<body name="{S}Hand">{palm_inertial}{palm_children}</body></body></worldbody>
<tendon>{"".join(tendons)}</tendon></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    m.geom_margin[:] = EXCLUDE_MARGIN
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    palm = {body_name(S, j) for j in PALM_PIECES}
    pairs = set()
    name = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
    for c in d.contact[: d.ncon]:
        b1, b2 = name(m.geom_bodyid[c.geom1]), name(m.geom_bodyid[c.geom2])
        if b1 == b2:
            continue
        if f"{S}ForeArm" in (b1, b2) or (b1 in palm and b2 in palm) or c.dist < 0:
            pairs.add(tuple(sorted((b1, b2))))
    for j in BODY_JOINTS:
        if j:
            pairs.add(tuple(sorted((body_name(S, j), body_name(S, PARENT[j])))))
    # the thumb's proximal phalanx and the palm's thenar: the thenar muscles insert on that phalanx's base, so the
    # thenar's distal part moves with it (a rigid thenar hull would jam the thumb sweeping across the palm)
    pairs.add(tuple(sorted((body_name(S, 0), body_name(S, 2)))))
    pairs.discard(tuple(sorted((f"{S}ForeArm", f"{S}Hand"))))      # parent-child in the body, filtered anyway
    return sorted(pairs)


def insert_pads(hp: HandParts, pad_parts) -> HandParts:
    """A copy of `hp` with `pad_parts` (hoigenbench.sim.pads.build_pads(hp.pad_anchors)) inserted: pad bodies inside
    their anchor bodies (after the anchor's joints; palm pads at the top of palm_children_xml), the pads' excludes
    appended to contact_xml, their entities to entity_map, their <default> class in `default_xml` (put it inside the
    model's <default>)."""
    import re
    xml = hp.palm_children_xml
    S = hp.side
    for body, child in pad_parts.children_xml.items():
        if body == f"{S}Hand":
            xml = child + "\n" + xml
            continue
        m = re.search(rf'<body name="{body}"[^>]*>\s*(<inertial[^>]*/>\s*)?((<joint[^>]*/>\s*)*)', xml)
        if m is None:
            raise KeyError(f"anchor body {body} not in the hand")
        xml = xml[:m.end()] + child + "\n" + xml[m.end():]
    out = HandParts(**{k: getattr(hp, k) for k in hp.__dataclass_fields__})
    out.palm_children_xml = xml
    out.contact_xml = hp.contact_xml + "\n" + pad_parts.contact_xml
    out.entity_map = {**hp.entity_map, **pad_parts.entity_map}
    out.default_xml = hp.default_xml + pad_parts.default_xml
    out.info = {**hp.info, "pad_bodies": list(pad_parts.pad_bodies), "pad_joints": list(pad_parts.joint_names)}
    return out


# =================================================================================================================
# standalone hand (tests, QC): a floating hand whose wrist is welded to a mocap body
# =================================================================================================================
SCENE_OPTION = ('timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" '
                'iterations="100"')


def _standalone_contact(contact_xml: str) -> str:
    """A hand's exclude pairs without those naming the body's forearm: a hand piece touching the forearm collider at
    rest (the metacarpal bases near the wrist on a capsule hand) is excluded in the body, but a standalone rig has
    no {Side}ForeArm body and MuJoCo refuses an exclude naming a missing body."""
    return "\n".join(l for l in contact_xml.split("\n") if "ForeArm" not in l)


def standalone_xml(hands: list[HandParts], wrist_pos: dict | None = None, wrist_quat: dict | None = None,
                   extra_worldbody: str = "", extra_assets: str = "", extra_contact: str = "", extra_equality: str = "",
                   option: str = SCENE_OPTION, gravity: bool = True, floor: bool = False,
                   weld_solref: str = "0.004 1") -> str:
    """A complete model: each hand's `{Side}Hand` is a free body welded to a mocap body `{Side}_mocap`."""
    wrist_pos = wrist_pos or {}
    wrist_quat = wrist_quat or {}
    wb, eq = [], []
    for h in hands:
        S = h.side
        pos = wrist_pos.get(S, (0.0, 0.0, 0.3) if S == "Right" else (-0.3, 0.0, 0.3))
        quat = wrist_quat.get(S, (1.0, 0.0, 0.0, 0.0))
        wb.append(f'<body name="{S}_mocap" mocap="true" pos="{_f(pos)}" quat="{_f(quat)}">'
                  f'<site name="{S}_mocap_site" size="0.004" group="4"/></body>')
        wb.append(f'<body name="{S}Hand" pos="{_f(pos)}" quat="{_f(quat)}"><freejoint name="{S}Hand_free"/>'
                  f'{h.palm_inertial_xml}\n{h.palm_children_xml}\n</body>')
        eq.append(f'<weld name="{S}_wrist_weld" body1="{S}_mocap" body2="{S}Hand" solref="{weld_solref}" '
                  f'solimp="0.99 0.999 0.001"/>')
    g = "0 0 -9.81" if gravity else "0 0 0"
    fl = ('<geom name="floor" type="plane" size="1 1 0.01" rgba="0.75 0.75 0.73 1" condim="3"/>' if floor else "")
    return f"""<mujoco model="hand_standalone">
<compiler angle="radian" autolimits="true"/>
<option {option} gravity="{g}"/>
<size memory="200M"/>
<visual><global offwidth="1280" offheight="960"/><map znear="0.005"/></visual>
<default>{"".join(dict.fromkeys(h.default_xml for h in hands))}</default>
<asset>{"".join(h.assets_xml for h in hands)}{extra_assets}</asset>
<worldbody>
<light pos="0.3 -0.5 1.2" dir="-0.2 0.4 -1" diffuse="0.7 0.7 0.7"/>
<light pos="-0.4 0.3 0.8" dir="0.4 -0.3 -1" diffuse="0.3 0.3 0.3"/>
{fl}
{chr(10).join(wb)}
{extra_worldbody}
</worldbody>
<tendon>{"".join(h.tendon_xml for h in hands)}</tendon>
<actuator>{"".join(h.actuator_xml for h in hands)}</actuator>
<contact>{"".join(_standalone_contact(h.contact_xml) for h in hands)}{extra_contact}</contact>
<equality>{"".join(eq)}{"".join(h.equality_xml for h in hands)}{extra_equality}</equality>
</mujoco>"""


class HandSim:
    """A compiled standalone model (see standalone_xml) with name-based helpers for tests and QC.

        sim = HandSim([build_hand("Right")], wrist_pos={"Right": (0, 0, 0.3)})
        sim.set_targets({"R_index_mcp_flex": 0.5, "R_index_curl": 1.0}); sim.step(500)
    """

    def __init__(self, hands: list[HandParts], hooks: list | None = None, pads: bool | dict = False, **kw):
        """pads: True (or a pads params dict) inserts hoigenbench.sim.pads pads on every hand's anchors."""
        import mujoco
        self.mj = mujoco
        self.pad_parts = {}
        if pads:
            from hoigenbench.sim.pads import build_pads
            new = []
            for h in hands:
                pp = build_pads(h.pad_anchors, pads if isinstance(pads, dict) else h.info.get("pad_params"))
                self.pad_parts[h.side] = pp
                new.append(insert_pads(h, pp))
            hands = new
        self.hands = hands
        self.xml = standalone_xml(hands, **kw)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.act = {a["name"]: m.actuator(a["name"]).id for h in hands for a in h.actuators}
        self.spec = {a["name"]: a for h in hands for a in h.actuators}
        self.qadr = {j["name"]: int(m.jnt_qposadr[m.joint(j["name"]).id]) for h in hands for j in h.joints}
        self.hooks = list(hooks or [])
        if self.pad_parts:          # contact v3's dynamic tip pads: load-dependent friction / patch each step (pads.py)
            from hoigenbench.sim.pads import runtime_hook
            ph = runtime_hook(m, list(self.pad_parts.values()))
            if ph is not None:
                self.hooks.insert(0, ph)
        self.reset_pose({})
        for hk in self.hooks:
            hk.bind(m, self.data)
            hk.reset(m, self.data)

    # -- state
    def reset_pose(self, q: dict[str, float], relaxed: bool = True) -> None:
        """Joint angles (relaxed pose + q, by joint name; curl targets imply pip/dip at the free ratio) and matching
        actuator targets; mj_forward."""
        d = self.data
        for a in self.qadr.values():
            d.qpos[a] = 0.0
        tgt = {}
        for h in self.hands:
            if relaxed:
                tgt.update(h.relaxed_pose)
        tgt.update(q)
        for n, v in tgt.items():
            if n in self.qadr:
                d.qpos[self.qadr[n]] = v
            if n in self.spec and self.spec[n]["kind"] == "tendon":
                pip = v / (1 + DIP_COEF * FREE_RATIO)
                base = n[: -len("_curl")]
                d.qpos[self.qadr[base + "_pip_flex"]] = pip
                d.qpos[self.qadr[base + "_dip_flex"]] = FREE_RATIO * pip
        self.set_targets(tgt)
        self.mj.mj_forward(self.model, d)

    def set_targets(self, q: dict[str, float], clip: bool = True) -> None:
        for n, v in q.items():
            if n in self.act:
                lo, hi = self.spec[n]["ctrlrange"]
                self.data.ctrl[self.act[n]] = float(np.clip(v, lo, hi)) if clip else v

    def targets(self) -> dict[str, float]:
        return {n: float(self.data.ctrl[i]) for n, i in self.act.items()}

    def q(self, name: str) -> float:
        return float(self.data.qpos[self.qadr[name]])

    def tendon(self, name: str) -> float:
        return float(self.data.ten_length[self.model.tendon(name).id])

    # -- stepping
    def step(self, n: int = 1) -> None:
        m, d = self.model, self.data
        for _ in range(n):
            for hk in self.hooks:
                hk.before_step(m, d)
            self.mj.mj_step(m, d)

    def ramp(self, T: float, q1: dict[str, float], mocap: dict | None = None, callback=None) -> None:
        """Move targets linearly (smoothstep) to q1 over T seconds; mocap: {side: (pos1, quat1 | None)}."""
        m, d = self.model, self.data
        n = max(1, int(round(T / m.opt.timestep)))
        q0 = self.targets()
        q1 = {k: float(np.clip(v, *self.spec[k]["ctrlrange"])) for k, v in q1.items() if k in self.act}
        mc0 = {}
        for S in (mocap or {}):
            mid = m.body(f"{S}_mocap").mocapid[0]
            mc0[S] = (mid, d.mocap_pos[mid].copy(), d.mocap_quat[mid].copy())
        for i in range(n):
            s = (i + 1) / n
            s = s * s * (3 - 2 * s)
            for k, v in q1.items():
                d.ctrl[self.act[k]] = (1 - s) * q0[k] + s * v
            for S, (pos1, quat1) in (mocap or {}).items():
                mid, p0, qu0 = mc0[S]
                if pos1 is not None:
                    d.mocap_pos[mid] = (1 - s) * p0 + s * np.asarray(pos1)
                if quat1 is not None:
                    d.mocap_quat[mid] = _slerp(qu0, np.asarray(quat1, float), s)
            self.step()
            if callback is not None:
                callback(i)

    # -- contacts
    def contact_forces(self, body: str) -> dict[str, float]:
        """Normal force (N) on `body` summed per other body."""
        m, d = self.model, self.data
        b = m.body(body).id
        out: dict[str, float] = {}
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b not in (b1, b2):
                continue
            o = m.body(b2 if b1 == b else b1).name
            self.mj.mj_contactForce(m, d, i, f6)
            out[o] = out.get(o, 0.0) + float(f6[0])
        return out

    def contacts(self, body: str):
        """[(other body, world point, normal force)] for every contact of `body`."""
        m, d = self.model, self.data
        b = m.body(body).id
        out = []
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b not in (b1, b2):
                continue
            self.mj.mj_contactForce(m, d, i, f6)
            out.append((m.body(b2 if b1 == b else b1).name, c.pos.copy(), float(f6[0])))
        return out

    def pad_compression(self) -> dict[str, float]:
        """Compression (m) of every pad's slide (empty without pads)."""
        from hoigenbench.sim.pads import pad_compression
        out = {}
        for pp in self.pad_parts.values():
            out.update(pad_compression(self.model, self.data, pp))
        return out

    def site(self, name: str) -> np.ndarray:
        return self.data.site_xpos[self.model.site(name).id].copy()

    def pad_world(self, anchor) -> tuple[np.ndarray, np.ndarray]:
        """World position and normal of a PadAnchor."""
        b = self.model.body(anchor.body).id
        R = self.data.xmat[b].reshape(3, 3)
        return self.data.xpos[b] + R @ np.asarray(anchor.pos), R @ np.asarray(anchor.normal)


def _slerp(q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    if q0 @ q1 < 0:
        q1 = -q1
    dot = float(np.clip(q0 @ q1, -1, 1))
    if dot > 0.9995:
        q = q0 + s * (q1 - q0)
    else:
        th = math.acos(dot)
        q = (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)
    return q / np.linalg.norm(q)
