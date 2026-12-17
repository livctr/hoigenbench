"""Self-collision of the subject (body v3): body parts may touch each other, never pass through.

Four tools, all collider-agnostic (they read the compiled model: hulls, capsules, spheres, pads alike):

1. **Audit** (`pair_set`, `audit_rows`, `summary`): every human-human geom pair of a compiled model, whether MuJoCo
   checks it and why not: same body, same weld (a jointless child, e.g. the fixed index/middle metacarpals), MuJoCo's
   parent filter (weld parent-child), an explicit `<exclude>` (and where it came from: body.xml, hand, pads, seated
   pose, selfcol v3), contype/conaffinity; checked pairs are "dynamic" (automatic) or "pair" (an explicit `<pair>`,
   selfcol v3, with its allowance).
2. **Distances** (`signed_distances`, `distance_audit`): signed distance of every pair (`mujoco.mj_geomDistance`,
   negative = penetration depth, convex hulls as MuJoCo's collider sees them) over a pose set, excluded pairs
   included, each pair classified as adjacent-at-a-joint (`is_adjacent`: articulated directly, with jointless bodies
   merged into their weld parent and a pad counted as its anchor: overlap near the joint is expected) or not.
3. **Penetration metric** (`frame_penetration`, `log_penetration`): the deepest penetration among the non-adjacent
   human pairs (checked and excluded) per frame; on a log it replays the logged hinge angles in the run's scene.xml
   (pads at rest are skipped there: their slides are not logged, see `log_penetration`). Report-only:
   `hoigenbench.rubric.hygiene.self_penetration_geometric` wraps it; no rubric's points use it.
4. **selfcol: v3** (`build_v3`, `v3_for_body`, `pose_allowances`): the contact set of body v3.

selfcol v3
----------
Principle: stop interpenetration a human body cannot do, never motion inside the joint ranges that soft tissue
accommodates. Decided per geom pair (MuJoCo's <exclude> is per body pair, so a body pair with any geom pair left out
gets a body <exclude>, which stops only the automatic contacts, and keeps its other geom pairs as explicit <pair>s):
* Not checked: (a) pairs MuJoCo's parent filter drops, (b) a pad and the bodies its anchor is articulated with,
  (c) muscle-coupled pairs (MUSCLE_COUPLED: the thenar collider and pad vs the thumb's proximal phalanx), (d) the
  axial chain against itself (AXIAL: pelvis, spine, chest, neck, head, clavicles: one deformable trunk discretised
  into colliders that overlap at every junction; the joint limits bound it), (e) geom pairs within a hand (or limb-
  limb) overlapping more than MAX_REST_ALLOW at rest, (f) overlaps MuJoCo cannot allow on a mesh (mesh-mesh, or an
  allowance beyond MESH_ALLOW_MAX), (g) a caller's `extra_excludes`. Every one is in `SelfcolSpec.table`.
* Everything else is an explicit `<pair>`: its own contact parameters, while human-object contacts stay automatic with
  the geoms' own (the contact model, a contact-v3 priority). Friction and condim: MuJoCo's max-mix of the two geoms.
* Allowances (a negative pair margin scaled by `margin_factor`; exact for analytic pairs such as capsule-capsule):
  an arm against the axial chain up to its overlap over an arms-at-rest sweep that moves the clavicles through their
  ranges and leans the trunk forward (`limb_sweep_qpos`); a leg against the trunk up to its overlap over a seated
  forward lean (`seated_lean_qpos`), then a compliant contact (SOFT_SOLREF / SOFT_SOLIMP: resistance grows with
  depth); any other rest overlap below MAX_REST_ALLOW; overlaps in the scene's initial pose. An overlap may stay,
  never grow beyond its allowance.
* colliders: hull: the trunk hulls get the subject's skin-fitted capsules as hidden stand-ins for human-human contact
  (TRUNK_PROXY_LINKS; `proxy_geoms_xml`), because MuJoCo ignores deep negative margins on meshes; the hulls still meet
  objects and furniture.
* Known limits: the arm cannot adduct or rotate across the chest much beyond its allowance (a hand reaching the
  opposite side of the chest); in hull mode a hand or thigh hull deep against a trunk stand-in is left out.

Stress tests (`STRESS_POSES`, `run_stress`, `main`): the body seated on the chair (table moved away), driven with the
real actuators at full effort (PD targets past contact: hands into fists, the thumb across the palm, a squeezed
pinch, a hand pressed on the opposite forearm / thigh / chest / face, arms crossed, hands clasped, arms pressed to the
trunk, knees together, legs crossed, random targets inside the ranges); per pose the deepest penetration of checked
pairs (beyond any allowance; transient and while holding) and the growth of excluded non-adjacent pairs, whether the
intended contact was made, stability while holding (joint-angle wobble, speeds) and solver cost.

    .venv/bin/python -m hoigenbench.sim.selfcollision audit    --out results/body_v3/w4           # audit_{v2,v3}.json
    .venv/bin/python -m hoigenbench.sim.selfcollision stress   --out results/body_v3/w4 --render  # stress.json, PNGs
    .venv/bin/python -m hoigenbench.sim.selfcollision variants --out results/body_v3/w4           # contact candidates
    .venv/bin/python -m hoigenbench.sim.selfcollision cost     --out results/body_v3/w4           # ms / step
    (all take --colliders hull|capsule; audit / stress / cost take --selfcol v2 v3; capsule results get a suffix)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

HUMAN_ROOT = "Hips"
PAD_RE = re.compile(r".+_pad(_thenar|_hypothenar)?$")

# ---- selfcol v3 parameters ------------------------------------------------------------------------------------------
# Human-human contact (results/body_v3/w4/stress.json, "contact_variants"): the props' and pads' impedance (pads.py
# DEFAULTS: time constant 2 dt = 4 ms, impedance 0.95 -> 0.99 over the first 1 mm), so a self-contact is as hard as a
# hand-prop contact. Steady penetration under a load that would accelerate the contact at a0 is about
# (1 - d) / d * dmax^2 * tc^2 * a0 = 1.6e-7 s^2 * a0. Measured over the 18 stress poses at full effort: <= 0.87 mm
# hand-hand and <= 0.75 mm elsewhere while holding; impacts of fingers snapping shut overshoot to <= 2.1 mm for a few
# ms (~ v * tc). A 10 ms time constant (impedance 0.99-0.999) held as deep but overshot to 7.6 mm (clasped hands) and
# needed 1.5x the solver iterations; 10 ms with 0.95-0.99 sat at 1.5-2.4 mm.
V3_SOLREF = (0.004, 1.0)
V3_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
REST_TOL = 0.0002          # m: a rest overlap below this is touching, not overlapping
ALLOW_PAD = 0.0005         # m: an allowance = the measured overlap + this
MAX_REST_ALLOW = 0.010     # m: rest overlaps deeper than this within a hand (or limb-limb) are excluded
AXIAL = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "LeftShoulder", "RightShoulder")
LEG = ("RightLeg", "LeftLeg", "RightShin", "LeftShin", "RightFoot", "LeftFoot", "RightToeBase", "LeftToeBase")
# Principle (the lead, 2026-11-12): self-collision stops interpenetration a human body cannot do, never motion inside
# the joint ranges that soft tissue accommodates.
# * The axial chain (pelvis, spine, chest, neck, head) and the clavicles against it are not checked: their colliders
#   discretise one continuous, deformable trunk, so they overlap at every junction and the overlaps change with any
#   spine, neck or clavicle motion; the joint limits bound that motion. (Checked rigidly they stopped drink_water's
#   forward lean: Hips-Chest 2.4 kN, Neck1-clavicle 1.2 kN.)
# * A leg against the trunk (the abdomen on the thighs when leaning forward seated) is soft tissue: allowed up to the
#   overlap of a seated forward-lean sweep (SEATED_LEAN), then a compliant contact (SOFT_SOLREF / SOFT_SOLIMP) whose
#   resistance grows with depth.
# * An arm against the axial chain is checked rigidly beyond the overlap of an arms-at-rest sweep that moves the
#   clavicles through their ranges and leans the trunk forward (limb_sweep_qpos): the arm may hang while the trunk
#   leans and the shoulders shrug or protract, but cannot be pressed into the chest.
SOFT_SOLREF = (0.03, 1.0)                  # time constant 30 ms
SOFT_SOLIMP = (0.3, 0.95, 0.04, 0.5, 2.0)  # impedance 0.3 -> 0.95 over 40 mm: resistance grows with the lean
SEATED_LEAN = {"hip_flex": 7, "spine_frac": (0.0, 0.4, 0.8), "knee_deg": (0.0, 90.0, None)}   # None = the range's top
LIMB_SWEEP_FLEX = (0.0, 0.5, 0.8)          # forward trunk lean of the arms-at-rest sweep (fractions of the ranges)
POSE_TOL = 0.0005          # m: initial-pose overlaps beyond this get an allowance (poses.py's old exclude depth)
# Natural arms-down postures (shoulder abduction, flexion, elbow flexion; deg; both arms): an arm's overlap with an
# axial part here is a collider artifact (colliders fitted to the T-pose skin fill the armpit), so it is allowed, never
# exceeded. Without it the Chest-Arm allowance came only from the scene's start pose, and a natural forearm-forward
# pose with the arm closer to the side (e.g. tests/test_sim_grasp.py's probe: abduction 10, flexion 10, elbow 90)
# started 11 mm beyond it: the stiff pair shoved the arm out and threw a held object out of the hand.
ARM_REST_POSES = tuple((0.0, fl, el) for fl in (-10.0, 0.0, 30.0) for el in (0.0, 90.0))
# MuJoCo's convex (GJK/EPA) collider honours a negative pair margin on a mesh only for shallow overlaps: over 300
# random poses the chest hull vs the upper arm capsule (allowance 68 mm) ignored the allowance in 28 of 200 samples
# (every allowance <= 29 mm, hand hulls included, was exact). Deeper mesh allowances are not used: with colliders:
# hull the trunk hulls get skin-fitted capsule stand-ins for human-human contact (TRUNK_PROXY_LINKS, needs the
# subject's SOMA-X skin), and without them such a geom pair is left out.
MESH_ALLOW_MAX = 0.020
TRUNK_PROXY_LINKS = ("Hips", "Spine1", "Spine2", "Chest")
DMAX = 0.02                # m: distances beyond this are reported as >= DMAX
# Anatomical exclusions (selfcol v3): a palm collider that stands in for intrinsic muscle inserting on a digit's
# proximal phalanx moves with that digit, so it is not a separate body part the digit could touch. hand.py's v2
# excludes the palm-Thumb2 pair for the same reason (a rigid thenar jams the thumb sweeping across the palm; measured:
# with it checked, the thumb cannot reach the little finger's base).
MUSCLE_COUPLED = (
    ("{S}Hand", "{S}HandThumb2", "thenar muscles (abductor / flexor pollicis brevis) insert on the thumb's proximal "
                                 "phalanx: the palm's thenar collider moves with the thumb"),
    ("{S}Hand_pad_thenar", "{S}HandThumb2", "the thenar pad is the same tissue (see {S}Hand-{S}HandThumb2)"),
)


# Neck vs clavicles (2026-11-13): the upper neck and the head against the shoulders (trapezius / clavicle) are checked
# with a soft contact (SOFT_SOLREF / SOFT_SOLIMP, as the trunk on the thighs) beyond the overlap of a sweep that moves
# the neck and head through their ranges with the clavicles neutral, and the clavicles through theirs with the neck
# neutral (neck_shoulder_qpos): either alone stays free, the head tilted into a shrugged shoulder meets soft
# resistance. (Unchecked, Neck1-clavicle grew by up to 47 mm in the stress set's random poses.)
NECK_LINKS = ("Neck1", "Neck2", "Head")
SHOULDER_LINKS = ("LeftShoulder", "RightShoulder")
# Trunk pieces (colliders.TRUNK_PIECES: ellipsoids or convex hulls on the pelvis, spine and chest; their geoms are
# named <link>_e<k> / <link>_h<k>): MuJoCo 3.14's convex collider (meshes, ellipsoids) honours a negative pair margin
# only through the round geom (capsule / sphere), which it shrinks by |margin| / 2, so an allowance must stay below that
# geom's radius (2026-11-13 probe: exact while A < r, a contact from the start beyond it). Above CONVEX_ALLOW_FRAC x r a
# limb geom meets the link's capsule stand-ins (the link's own skin-fitted capsules, contype = conaffinity = 0)
# instead, with capsule-capsule allowances (exact up to r1 + r2).
CONVEX_ALLOW_FRAC = 0.8
PIECE_RE = re.compile(r".+_[he]\d+$")
# Arm vs trunk with trunk pieces (2026-11-13): the arms-at-rest x clavicle x lean sweep granted the arm
# 55-126 mm inside the pelvis, spine and chest capsules in every pose (Hips-ForeArm 125.8, Chest-Arm 97.1 mm on SMPL-X
# neutral): the upper arm ended 21-52 mm inside the chest with no reaction, and the 0.66 mm "arm into trunk" figure was
# measured beyond that allowance. The arm (upper arm, forearm, hand, pads) vs the trunk links now gets a progressive
# soft contact instead (every selfcol v3 body, c000 included; the law below) and an allowance only where the colliders
# already overlap in the scene's initial pose.
# Law (2026-11-13, with the trunk pieces carved for the elbow-forward reach, colliders.REACH_ARM_POSES): impedance 0.02 at
# contact rising to 0.95 over 45 mm (midpoint 0.6, power 3: soft for the first ~20 mm, stiff by ~40), 40 ms. The first
# law (0.1 -> 0.95 over 35 mm, 30 ms) jammed an ordinary cup reach (flexion 30, abduction -8, elbow 62) at 198 + 103 N
# and saturated the shoulder; measured with this one on SMPL-X neutral: that reach 0.0 N at 3.5 mm, the arms pressed to
# the side at full effort 33.6 mm, a hand on the chest touching at 7.6 mm (the elbow-forward grid).
ARM_SOFT_SOLREF = (0.04, 1.0)
ARM_SOFT_SOLIMP = (0.02, 0.95, 0.045, 0.6, 3.0)
# The law used (ARM_TISSUE_LAW): the trunk's measured soft tissue, the relaxed abdomen of Remus et al. 2024 (contact_model
# BODY_SKIN_TISSUE "trunk": F = k0 r_s (exp(r / r_s) - 1), k0 0.255 N/mm, r_s 20 mm, within 4 % of 1.45 / 3.33 / 5.65 /
# 8.40 N at 5 / 10 / 15 / 20 mm), up to the tissue thickness h = 30 mm, then bone (3x over 0.15 h), fitted per arm body
# to MuJoCo's static law at the pair's own A (the arm body's + the trunk link's invweight; arm_tissue_law). The fixed law
# above is the fallback (ARM_TISSUE_LAW False): soft below ~20 mm, so a hand resting on the chest carried < 0.5 N
# ("unresisted" in the functional suite).
ARM_TISSUE_LAW = True
ARM_BONE_RISE = 20.0                   # bone under the tissue: the force rises this many times over 0.15 h beyond h
# Tissue thickness to bone (h) per trunk link: the abdomen's 30 mm (contact_model BODY_SKIN_TISSUE "trunk") for the
# pelvis and spine; the chest's over the ribs taken as 15 mm (derived, no measurement found: pectoral muscle and fat
# over the rib cage; with 30 mm a hand on the opposite shoulder or crossed arms sank 29-31 mm into the chest)
ARM_TISSUE_H_MM = {"Chest": 15.0}
_ARM_LAW_CACHE: dict[float, tuple] = {}


def arm_tissue_law(A: float, h_mm: float | None = None) -> tuple[tuple, tuple]:
    """(solref, solimp) whose MuJoCo static force at inverse effective mass A follows the trunk tissue law above
    (fitted as tools/skin_study.fit_region does: direct K, impedance from dmin <= 0.3 to dmax over 1.15 h; zeta 1)."""
    key = float(f"{A:.2g}")
    ck = (key, ARM_BONE_RISE, h_mm)
    if ck in _ARM_LAW_CACHE:
        return _ARM_LAW_CACHE[ck]
    from scipy.optimize import least_squares
    from .contact_model import BODY_SKIN_TISSUE
    from .pads import _impedance
    k0, r_s, h, _ = BODY_SKIN_TISSUE["trunk"]
    h = h if h_mm is None else h_mm
    k0, r_s, h = k0 * 1000.0, r_s / 1000.0, h / 1000.0             # N/m, m, m
    target = lambda r: k0 * r_s * (np.exp(r / r_s) - 1.0)
    rs = np.linspace(0.08 * h, h, 25)
    rb = np.linspace(1.03 * h, 1.15 * h, 5)
    T = np.r_[target(rs), target(h) * (1 + (ARM_BONE_RISE - 1) * (rb - h) / (0.15 * h))]
    rs = np.r_[rs, rb]
    width = 1.15 * h

    def law(x, r):
        lk, dmin, dmax, mid, power = x
        im = _impedance(r / width, dmin, dmax, mid, power)
        return 10 ** lk * im ** 2 * r / ((1 - im) * key)

    lo, hi = np.array([2.5, 0.01, 0.5, 0.05, 1.0]), np.array([5.0, 0.3, 0.999, 0.95, 6.0])
    rng = np.random.default_rng(0)
    best = None
    for _ in range(16):
        sol = least_squares(lambda x: np.log(np.maximum(law(x, rs), 1e-6) / T), lo + rng.uniform(0.05, 0.95, 5) *
                            (hi - lo), bounds=(lo, hi), x_scale=hi - lo, max_nfev=400)
        if best is None or sol.cost < best.cost:
            best = sol
    lk, dmin, dmax, mid, power = best.x
    K = 10 ** lk
    B = 2.0 * np.sqrt(K * dmax)                                     # zeta 1
    out = ((round(-K * dmax ** 2, 3), round(-B * dmax, 4)),
           (round(float(dmin), 6), round(float(dmax), 6), round(width, 6), round(float(mid), 6), round(float(power), 6)))
    _ARM_LAW_CACHE[ck] = out
    return out
# The upper arm's proximal colliders (surface within ARM_PROXIMAL_SKIP of the shoulder joint and centre within
# ARM_PROXIMAL_CENTRE of it: the humeral head / deltoid capsules, SMPL-X neutral's RightArm_c0, c1; never a capsule
# spanning the humerus, c000 body v2's) sit inside the shoulder. Where they overlap the chest at qpos0 or in the scene's
# initial pose, checking them with no allowance jams the arm (a straight arm lowered in front stalled at 79 deg flexion,
# 501 N on SMPL-X's capsule chest) and an allowance taken there lets them sink into the flank (51 mm at 20 deg
# abduction, 0 N); those pairs are not checked ("shoulder_junction", a documented hole). With SMPL-X's carved trunk
# pieces none overlaps (0 mm at the T-pose, the start, raised and adducted arms), so nothing is excluded there.
ARM_PROXIMAL_SKIP = 0.045
ARM_PROXIMAL_CENTRE = 0.09


def proximal_arm_geoms(model) -> set[int]:
    """Upper-arm capsules / spheres whose surface reaches within ARM_PROXIMAL_SKIP of the shoulder joint (their body's
    origin): the shoulder junction, not checked against the chest."""
    out = set()
    for g in range(model.ngeom):
        if body_name(model, model.geom_bodyid[g]) in ("RightArm", "LeftArm") and int(model.geom_type[g]) in _ROUND:
            h = model.geom_size[g, 1] if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
            ax = np.zeros(3)
            mujoco.mju_rotVecQuat(ax, np.array([0.0, 0.0, 1.0]), model.geom_quat[g])
            near = min(np.linalg.norm(model.geom_pos[g] + h * ax), np.linalg.norm(model.geom_pos[g] - h * ax)) \
                - model.geom_size[g, 0]
            if near < ARM_PROXIMAL_SKIP and np.linalg.norm(model.geom_pos[g]) < ARM_PROXIMAL_CENTRE:
                out.add(g)
    return out


def _junction_raw(model, data) -> dict:
    """Deepest raw overlap (mm) of the shoulder-junction geoms (proximal_arm_geoms, excluded vs the chest) with the
    chest's colliders, per side."""
    out = {}
    prox = proximal_arm_geoms(model)
    chest = [g for g in range(model.ngeom) if body_name(model, model.geom_bodyid[g]) == "Chest"
             and (model.geom_contype[g] or model.geom_conaffinity[g])]
    for S in ("Right", "Left"):
        pa = [g for g in prox if body_name(model, model.geom_bodyid[g]) == f"{S}Arm"]
        if not pa or not chest:
            continue
        g1 = np.array([a for a in pa for _ in chest])
        g2 = np.array([b for _ in pa for b in chest])
        dd = signed_distances(model, data, g1, g2)
        j = int(np.argmin(dd))
        out[S] = {"raw_mm": round(float(max(0.0, -dd[j])) * 1000, 2),
                  "pair": f"{geom_name(model, int(g1[j]))}-{geom_name(model, int(g2[j]))}"}
    return out


def _arm_trunk_key(a: str, b: str) -> bool:
    """An arm (upper arm, forearm, hand and its parts) vs a trunk link (pelvis, spine, chest)."""
    arm = lambda n: n.startswith(("RightArm", "LeftArm", "RightForeArm", "LeftForeArm", "RightHand", "LeftHand"))
    return (a in TRUNK_PROXY_LINKS and arm(b)) or (b in TRUNK_PROXY_LINKS and arm(a))


def _neck_shoulder(a: str, b: str) -> bool:
    return (a in NECK_LINKS and b in SHOULDER_LINKS) or (b in NECK_LINKS and a in SHOULDER_LINKS)


def is_piece(model, g: int) -> bool:
    """A trunk piece (colliders.Ellipsoid / Hull geom, <link>_e<k> / <link>_h<k> on a trunk link)."""
    return (body_name(model, model.geom_bodyid[g]) in TRUNK_PROXY_LINKS and bool(PIECE_RE.fullmatch(geom_name(model, g)))
            and bool(model.geom_contype[g] or model.geom_conaffinity[g]))


def allowance_cap(model, g1: int, g2: int) -> float:
    """The largest overlap allowance MuJoCo 3.14 honours for a geom pair: r1 + r2 for capsules / spheres (deeper they
    cannot overlap: the pair would never make contact), CONVEX_ALLOW_FRAC x the round geom's radius against a mesh or
    an ellipsoid, 0 between two convex geoms."""
    t = (int(model.geom_type[g1]), int(model.geom_type[g2]))
    rnd = [int(x) in _ROUND for x in t]
    if all(rnd):
        return float(model.geom_size[g1, 0] + model.geom_size[g2, 0])
    if any(rnd):
        return CONVEX_ALLOW_FRAC * float(model.geom_size[g1 if rnd[0] else g2, 0])
    return 0.0


# =================================================================================================================
# structure
# =================================================================================================================
def human_body_ids(model, root: str = HUMAN_ROOT) -> np.ndarray:
    """Ids of `root` and every body below it."""
    r = model.body(root).id
    out = []
    for b in range(model.nbody):
        a = b
        while a > 0 and a != r:
            a = model.body_parentid[a]
        if a == r:
            out.append(b)
    return np.array(out, dtype=np.int64)


def body_name(model, b: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(b)) or f"body{int(b)}"


def bn_of(model, g: int) -> str:
    return body_name(model, model.geom_bodyid[g])


def geom_name(model, g: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or f"geom{int(g)}"


def is_pad_name(name: str) -> bool:
    return bool(PAD_RE.fullmatch(name or ""))


def _leg_axial(a: str, b: str) -> bool:
    """A body pair between a leg part (thigh, shin, foot) and the trunk / axial chain."""
    return (a in AXIAL and b in LEG) or (b in AXIAL and a in LEG)


def _arm_axial(a: str, b: str) -> bool:
    """A body pair between an arm (upper arm, forearm, hand and its parts) and an axial part."""
    arm = lambda n: n.startswith(("RightArm", "LeftArm", "RightForeArm", "LeftForeArm", "RightHand", "LeftHand"))
    return (a in AXIAL and arm(b)) or (b in AXIAL and arm(a))


def arm_rest_qpos(model) -> list[np.ndarray]:
    """qpos0 with both arms in each ARM_REST_POSES posture (other arm joints at 0)."""
    out = []
    for abd, fl, el in ARM_REST_POSES:
        q = model.qpos0.copy()
        for p in "RL":
            for jn, v in (("shoulder_abd", abd), ("shoulder_flex", fl), ("shoulder_rot", 0.0), ("elbow_flex", el),
                          ("forearm_pron", 0.0), ("wrist_flex", 0.0), ("wrist_dev", 0.0)):
                j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_{jn}")
                if j >= 0:
                    q[model.jnt_qposadr[j]] = np.deg2rad(v)
        out.append(q)
    return out


def _set(model, q, name: str, value: float) -> None:
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if j >= 0:
        q[model.jnt_qposadr[j]] = value


def _rng_of(model, name: str):
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return tuple(model.jnt_range[j]) if j >= 0 else None


AXIAL_JOINTS = tuple(f"{l}_{a}" for l in ("Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head")
                     for a in ("flex", "lat", "rot"))
CLAV_JOINTS = tuple(f"{p}_clav_{a}" for p in "RL" for a in ("elev", "prot"))


def limb_sweep_qpos(model) -> list[np.ndarray]:
    """The arms at rest (ARM_REST_POSES) x both clavicles' elevation and protraction at {bottom, 0, top} of their
    ranges x forward trunk lean (Spine1, Spine2, Chest flexion at LIMB_SWEEP_FLEX of their ranges). Lateral bending
    and rotation are left out: above the chest they move the arms with it, and bending into a rigidly hanging arm
    (the forearm meets the hip) is a contact the shoulder yields to through its actuator."""
    out = []
    for (abd, fl, el), q0 in zip(ARM_REST_POSES, arm_rest_qpos(model)):
        for ce in (0, None, 1):
            for cp in (0, None, 1):
                for sf in (LIMB_SWEEP_FLEX if el == 0.0 else (0.0,)):   # lean with the arms straight down
                    q = q0.copy()
                    for p in "RL":
                        for jn, k in ((f"{p}_clav_elev", ce), (f"{p}_clav_prot", cp)):
                            r = _rng_of(model, jn)
                            if r is not None:
                                _set(model, q, jn, 0.0 if k is None else r[k])
                    for l in ("Spine1", "Spine2", "Chest"):
                        r = _rng_of(model, f"{l}_flex")
                        if r is not None:
                            _set(model, q, f"{l}_flex", sf * r[1])
                    out.append(q)
    return out


def seated_lean_qpos(model) -> list[np.ndarray]:
    """Hip flexion over its whole range x spine flexion (Spine1, Spine2, Chest at SEATED_LEAN fractions of their
    ranges) x knee flexion: the trunk leaning onto the thighs."""
    out = []
    hr = _rng_of(model, "R_hip_flex") or (0.0, 0.0)
    kr = _rng_of(model, "R_knee_flex") or (0.0, 0.0)
    for hf in np.linspace(hr[0], hr[1], SEATED_LEAN["hip_flex"]):
        for fr in SEATED_LEAN["spine_frac"]:
            for kd in SEATED_LEAN["knee_deg"]:
                q = model.qpos0.copy()
                for p in "RL":
                    _set(model, q, f"{p}_hip_flex", hf)
                    _set(model, q, f"{p}_knee_flex", kr[1] if kd is None else np.deg2rad(kd))
                for l in ("Spine1", "Spine2", "Chest"):
                    r = _rng_of(model, f"{l}_flex")
                    if r is not None:
                        _set(model, q, f"{l}_flex", fr * r[1])
                out.append(q)
    return out


def neck_shoulder_qpos(model) -> list[np.ndarray]:
    """The neck and head (Neck1, Neck2, Head together) at {bottom, 0, top} of their flexion, lateral bending and
    rotation ranges with the clavicles neutral, and both clavicles' elevation x protraction at {bottom, 0, top} with
    the neck neutral."""
    out = []
    for fl in (0, None, 1):
        for lt in (0, None, 1):
            for rt in (0, None, 1):
                q = model.qpos0.copy()
                for l in NECK_LINKS:
                    for ax, kk in (("flex", fl), ("lat", lt), ("rot", rt)):
                        r = _rng_of(model, f"{l}_{ax}")
                        if r is not None:
                            _set(model, q, f"{l}_{ax}", 0.0 if kk is None else r[kk])
                out.append(q)
    for ce in (0, None, 1):
        for cp in (0, None, 1):
            q = model.qpos0.copy()
            for p in "RL":
                for jn, kk in ((f"{p}_clav_elev", ce), (f"{p}_clav_prot", cp)):
                    r = _rng_of(model, jn)
                    if r is not None:
                        _set(model, q, jn, 0.0 if kk is None else r[kk])
            out.append(q)
    return out


def _sweep_overlap(model, d, ps: "PairSet", idx: np.ndarray, poses) -> np.ndarray:
    """Max overlap (m, >= 0) of each pair in idx over the poses (kinematics only)."""
    out = np.zeros(len(idx))
    for q in poses:
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        out = np.maximum(out, -signed_distances(model, d, ps.g1[idx], ps.g2[idx]))
    d.qpos[:] = model.qpos0
    mujoco.mj_kinematics(model, d)
    return out


def is_hand_name(name: str) -> bool:
    """A hand body: the palm link, metacarpals, phalanges and their pads."""
    return "Hand" in (name or "")


PROXY_RE = re.compile(r".+_sc\d+$")


def is_proxy(model, g: int) -> bool:
    """A self-collision proxy (selfcol v3): a geom named <link>_sc<k> that collides with nothing automatically
    (contype = conaffinity = 0); only explicit human-human pairs use it."""
    return (not model.geom_contype[g] and not model.geom_conaffinity[g]
            and bool(PROXY_RE.fullmatch(geom_name(model, g))))


def superseded_geoms(model) -> set[int]:
    """Collidable geoms of bodies that carry self-collision proxies: for human-human contact their proxies stand in
    for them (they still meet objects and furniture)."""
    pb = {int(model.geom_bodyid[g]) for g in range(model.ngeom) if is_proxy(model, g)}
    return {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in pb and not is_proxy(model, g)
            and (model.geom_contype[g] or model.geom_conaffinity[g])}


def anchor_ids(model) -> np.ndarray:
    """body -> the body it counts as for adjacency: a pad body counts as its anchor (its parent), others as themselves."""
    a = np.arange(model.nbody)
    for b in range(1, model.nbody):
        if is_pad_name(body_name(model, b)):
            a[b] = model.body_parentid[b]
    return a


def _filterparent_on(model) -> bool:
    return not (model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)


def mj_filter_reason(model, b1: int, b2: int) -> str | None:
    """Why MuJoCo's body-pair filter drops (b1, b2), or None. Mirrors engine_collision_driver.c: same weld body, or
    (filterparent on, neither welded to the world) one weld body is the weld parent of the other."""
    if b1 == b2:
        return "same_body"
    w, p = model.body_weldid, model.body_parentid
    w1, w2 = int(w[b1]), int(w[b2])
    if w1 == w2:
        return "same_weld"
    if _filterparent_on(model) and w1 and w2 and (w1 == w[p[w2]] or w2 == w[p[w1]]):
        return "parent_filter"
    return None


def is_adjacent(model, b1: int, b2: int, anchors: np.ndarray | None = None) -> bool:
    """Adjacent at a joint: articulated directly once jointless bodies are merged into their weld parent and pads
    count as their anchor (MuJoCo's parent filter applied to anchors). Overlap near the joint is expected."""
    a = anchor_ids(model) if anchors is None else anchors
    a1, a2 = int(a[b1]), int(a[b2])
    if a1 == a2:
        return True
    w, p = model.body_weldid, model.body_parentid
    w1, w2 = int(w[a1]), int(w[a2])
    return w1 == w2 or (bool(w1) and bool(w2) and (w1 == w[p[w2]] or w2 == w[p[w1]]))


def relation(model, b1: int, b2: int, anchors: np.ndarray | None = None) -> str:
    """same_body | same_weld | parent_child (MuJoCo filters it) | pad_adjacent (adjacent only via a pad's anchor) |
    near (two articulations apart: siblings or grandparent, jointless bodies merged) | far."""
    r = mj_filter_reason(model, b1, b2)
    if r == "parent_filter":
        return "parent_child"
    if r is not None:
        return r
    a = anchor_ids(model) if anchors is None else anchors
    if is_adjacent(model, b1, b2, a):
        return "pad_adjacent"
    w, p = model.body_weldid, model.body_parentid
    w1, w2 = int(w[a[b1]]), int(w[a[b2]])
    pw1, pw2 = int(w[p[w1]]), int(w[p[w2]])
    if pw1 == pw2 or int(w[p[pw1]]) == w2 or int(w[p[pw2]]) == w1:
        return "near"
    return "far"


# =================================================================================================================
# 1. audit
# =================================================================================================================
@dataclass
class PairSet:
    """Every human-human geom pair (g1 < g2) of a model with its collision status (arrays, one entry per pair)."""
    g1: np.ndarray
    g2: np.ndarray
    b1: np.ndarray
    b2: np.ndarray
    checked: np.ndarray            # bool: MuJoCo generates contacts for the pair
    mechanism: np.ndarray          # "dynamic" | "pair" | ""
    reason: np.ndarray             # why not checked: same_body | same_weld | parent_filter | exclude | contype | ""
    source: np.ndarray             # exclude source (body.xml | hand | pads | pose | selfcol_v3 | extra | ?) or ""
    adjacent: np.ndarray           # bool: adjacent at a joint (is_adjacent)
    relation: np.ndarray           # see relation()
    margin: np.ndarray             # explicit pair margin (m; < 0 encodes an overlap allowance), 0 otherwise
    allowance: np.ndarray          # the overlap (m) MuJoCo actually allows that pair: -margin * margin_factor
    superseded: np.ndarray         # bool: a geom whose body carries self-collision proxies (selfcol v3) is involved
    hand_hand: np.ndarray          # bool: both bodies are hand bodies
    pad: np.ndarray                # bool: either geom belongs to a pad
    names: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.g1)

    def mask(self, *, checked: bool | None = None, adjacent: bool | None = None, pads: bool = True,
             same_body: bool = False) -> np.ndarray:
        m = np.ones(len(self), bool)
        if not same_body:
            m &= self.b1 != self.b2
        if checked is not None:
            m &= self.checked == checked
        if adjacent is not None:
            m &= self.adjacent == adjacent
        if not pads:
            m &= ~self.pad
        return m

    def body_pair(self, k: int) -> str:
        return f"{self.names['body'][self.b1[k]]}-{self.names['body'][self.b2[k]]}"


def _exclude_set(model) -> set[int]:
    return {int(s) for s in model.exclude_signature[: model.nexclude]}


def _excluded(sig: set[int], b1: int, b2: int) -> bool:
    lo, hi = min(b1, b2), max(b1, b2)
    return ((lo << 16) + hi) in sig


def pair_set(model, exclude_source: dict | None = None, root: str = HUMAN_ROOT, collidable: bool = True) -> PairSet:
    """The audit: every pair of human geoms (different or same body) and whether / why MuJoCo checks it.
    exclude_source: {(body_a, body_b) sorted: source} (body.Body.exclude_source) to say where an exclude came from.
    collidable: skip geoms that can collide with nothing (contype = conaffinity = 0 and in no explicit pair: visual
    geoms)."""
    hb = set(human_body_ids(model, root).tolist())
    in_pair = set(model.pair_geom1[: model.npair].tolist()) | set(model.pair_geom2[: model.npair].tolist())
    hg = [g for g in range(model.ngeom) if model.geom_bodyid[g] in hb
          and (not collidable or model.geom_contype[g] or model.geom_conaffinity[g] or g in in_pair
               or is_proxy(model, g))]
    hg = np.array(hg, dtype=np.int64)
    n = len(hg)
    iu, ju = np.triu_indices(n, 1)
    g1, g2 = hg[iu], hg[ju]
    b1, b2 = model.geom_bodyid[g1].astype(np.int64), model.geom_bodyid[g2].astype(np.int64)
    explicit = {}
    for i in range(model.npair):
        a, b = int(model.pair_geom1[i]), int(model.pair_geom2[i])
        explicit[(min(a, b), max(a, b))] = i
    sig = _exclude_set(model)
    anchors = anchor_ids(model)
    src = {tuple(sorted(k)): v for k, v in (exclude_source or {}).items()}
    bnames = {b: body_name(model, b) for b in hb}
    P = len(g1)
    checked = np.zeros(P, bool)
    mech = np.full(P, "", dtype=object)
    reason = np.full(P, "", dtype=object)
    source = np.full(P, "", dtype=object)
    adjacent = np.zeros(P, bool)
    rel = np.full(P, "", dtype=object)
    margin = np.zeros(P)
    cache: dict[tuple[int, int], tuple] = {}
    for k in range(P):
        x, y = int(b1[k]), int(b2[k])
        key = (min(x, y), max(x, y))
        if key not in cache:
            fr = mj_filter_reason(model, x, y)
            ex = _excluded(sig, x, y)
            cache[key] = (fr, ex, is_adjacent(model, x, y, anchors), relation(model, x, y, anchors))
        fr, ex, adj, rl = cache[key]
        adjacent[k], rel[k] = adj, rl
        e = explicit.get((int(g1[k]), int(g2[k])))
        if fr == "same_body":
            reason[k] = "same_body"
        elif e is not None:
            checked[k], mech[k], margin[k] = True, "pair", float(model.pair_margin[e])
        elif fr is not None:
            reason[k] = fr
        elif ex:
            reason[k] = "exclude"
            source[k] = src.get(tuple(sorted((bnames[x], bnames[y]))), "?")
        elif not ((model.geom_contype[g1[k]] & model.geom_conaffinity[g2[k]])
                  or (model.geom_contype[g2[k]] & model.geom_conaffinity[g1[k]])):
            reason[k] = "contype"
        else:
            checked[k], mech[k] = True, "dynamic"
    sup_g = superseded_geoms(model)
    superseded = np.array([int(a) in sup_g or int(b) in sup_g for a, b in zip(g1, g2)], bool)
    pg = {int(g) for g in hg if is_piece(model, int(g))}
    if pg:                      # trunk pieces: a piece or stand-in pair not checked is superseded by its counterpart
        sg = pg | {int(g) for g in hg if is_proxy(model, int(g)) and bn_of(model, int(g)) in TRUNK_PROXY_LINKS}
        superseded = np.array([(int(a) in sg or int(b) in sg) and not c for a, b, c in zip(g1, g2, checked)], bool)
    allowance = np.zeros(P)
    for k in np.nonzero(margin < 0)[0]:
        allowance[k] = -margin[k] * margin_factor(model.geom_type[g1[k]], model.geom_type[g2[k]])
    hand = np.array([is_hand_name(bnames.get(int(b), "")) for b in range(model.nbody)]) if model.nbody else np.zeros(0)
    pad_b = np.array([is_pad_name(body_name(model, b)) for b in range(model.nbody)])
    return PairSet(g1=g1, g2=g2, b1=b1, b2=b2, checked=checked, mechanism=mech, reason=reason, source=source,
                   adjacent=adjacent, relation=rel, margin=margin, allowance=allowance, superseded=superseded,
                   hand_hand=hand[b1] & hand[b2],
                   pad=pad_b[b1] | pad_b[b2],
                   names={"body": {b: body_name(model, b) for b in range(model.nbody)},
                          "geom": {int(g): geom_name(model, g) for g in hg}})


def summary(ps: PairSet) -> dict:
    """Counts of geom pairs and body pairs by status / reason / source, plus checks that matter."""
    diff = ps.b1 != ps.b2
    out: dict[str, Any] = {"geom_pairs": int(len(ps)), "geom_pairs_different_bodies": int(diff.sum())}
    by = {}
    for k in np.nonzero(diff)[0]:
        if ps.checked[k]:
            key = f"checked:{ps.mechanism[k]}" + (":allowance" if ps.allowance[k] > 0 else "")
        else:
            key = f"excluded:{ps.reason[k]}" + (f":{ps.source[k]}" if ps.source[k] else "")
        by[key] = by.get(key, 0) + 1
    out["geom_pairs_by_status"] = dict(sorted(by.items()))
    # body pairs
    bp: dict[tuple[int, int], list[int]] = {}
    for k in np.nonzero(diff)[0]:
        bp.setdefault((min(ps.b1[k], ps.b2[k]), max(ps.b1[k], ps.b2[k])), []).append(int(k))
    st = {}
    for key, ks in bp.items():
        c = ps.checked[ks]
        if c.all():
            s = "checked"
        elif not c.any():
            r = {f"{ps.reason[k]}" + (f":{ps.source[k]}" if ps.source[k] else "") for k in ks}
            s = "excluded:" + "+".join(sorted(r))
        else:
            s = "mixed"
        st[s] = st.get(s, 0) + 1
    out["body_pairs"] = len(bp)
    out["body_pairs_by_status"] = dict(sorted(st.items()))
    nonadj_ex = diff & ~ps.checked & ~ps.adjacent
    out["non_adjacent_excluded_body_pairs"] = sorted({ps.body_pair(k) for k in np.nonzero(nonadj_ex)[0]})
    out["allowance_body_pairs"] = {}
    for k in np.nonzero(diff & ps.checked & (ps.allowance > 0))[0]:
        n = ps.body_pair(k)
        out["allowance_body_pairs"][n] = round(max(out["allowance_body_pairs"].get(n, 0.0), ps.allowance[k] * 1000), 2)
    out["dynamic_human_human_pairs"] = int((diff & (ps.mechanism == "dynamic")).sum())
    out["explicit_pairs"] = int((diff & (ps.mechanism == "pair")).sum())
    return out


def audit_rows(ps: PairSet, dist: dict | None = None, same_body: bool = False) -> list[dict]:
    """One dict per geom pair (JSON-ready). dist: distance_audit() output to merge (per pair min / rest distances)."""
    rows = []
    for k in range(len(ps)):
        if not same_body and ps.b1[k] == ps.b2[k]:
            continue
        r = {"geom1": ps.names["geom"][int(ps.g1[k])], "geom2": ps.names["geom"][int(ps.g2[k])],
             "body1": ps.names["body"][int(ps.b1[k])], "body2": ps.names["body"][int(ps.b2[k])],
             "checked": bool(ps.checked[k]), "mechanism": ps.mechanism[k] or None, "reason": ps.reason[k] or None,
             "source": ps.source[k] or None, "adjacent": bool(ps.adjacent[k]), "relation": ps.relation[k],
             "allowance_mm": round(ps.allowance[k] * 1000, 3),
             "hand_hand": bool(ps.hand_hand[k]), "pad": bool(ps.pad[k])}
        if dist is not None:
            for key in ("rest_mm", "seated_mm", "min_mm", "min_pose"):
                if key in dist:
                    v = dist[key][k]
                    r[key] = (None if not np.isfinite(v) else round(float(v), 3)) if key != "min_pose" else v
        rows.append(r)
    return rows


# =================================================================================================================
# 2. distances
# =================================================================================================================
def signed_distances(model, data, g1: np.ndarray, g2: np.ndarray, dmax: float = DMAX,
                     fromto: bool = False):
    """Signed distance (m; < 0 = penetration depth) of each geom pair in the current kinematics (data.geom_xpos /
    geom_xmat must be up to date), capped at dmax. A bounding-sphere test skips far pairs. fromto: also return the
    (P, 6) witness points (nan for skipped pairs)."""
    g1 = np.asarray(g1, np.int64)
    g2 = np.asarray(g2, np.int64)
    lb = np.linalg.norm(data.geom_xpos[g1] - data.geom_xpos[g2], axis=1) - model.geom_rbound[g1] - model.geom_rbound[g2]
    out = np.minimum(lb, dmax)
    ft = np.full((len(g1), 6), np.nan) if fromto else None
    near = lb < dmax
    # capsule / sphere pairs in closed form: MuJoCo 3.14's mj_geomDistance returns, for near-parallel overlapping
    # capsules, the shallower of the two contacts its capsule-capsule collider makes (an end cap clamped onto the other
    # segment), up to 23 mm short at 96 mm true depth (2026-11-13 probe); the collider's deepest contact is exact
    ana = near & _is_round(model, g1) & _is_round(model, g2)
    if ana.any():
        k = np.nonzero(ana)[0]
        a0, a1, ra = _round_segment(model, data, g1[k])
        b0, b1, rb = _round_segment(model, data, g2[k])
        pa, pb = _closest_segments(a0, a1, b0, b1)
        v = pb - pa
        dd = np.linalg.norm(v, axis=1)
        out[k] = np.minimum(dd - ra - rb, dmax)
        if fromto:
            n = v / np.maximum(dd, 1e-12)[:, None]
            ft[k] = np.c_[pa + ra[:, None] * n, pb - rb[:, None] * n]
    buf = np.zeros(6)
    for k in np.nonzero(near & ~ana)[0]:
        out[k] = mujoco.mj_geomDistance(model, data, int(g1[k]), int(g2[k]), dmax, buf if fromto else None)
        if fromto:
            ft[k] = buf
    return (out, ft) if fromto else out


_ROUND = (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_SPHERE))


def _is_round(model, g: np.ndarray) -> np.ndarray:
    return np.isin(model.geom_type[g], _ROUND)


def _round_segment(model, data, g: np.ndarray):
    """(end 0, end 1, radius) of capsules / spheres (a sphere: both ends at its centre)."""
    p = data.geom_xpos[g]
    ax = data.geom_xmat[g].reshape(-1, 3, 3)[:, :, 2]
    h = np.where(model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE, model.geom_size[g, 1], 0.0)[:, None]
    return p - h * ax, p + h * ax, model.geom_size[g, 0].copy()


def _closest_segments(p1, q1, p2, q2):
    """Closest points of segment pairs (p1 q1, p2 q2) (N,3 each; Ericson, Real-Time Collision Detection 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)
    den = a * e - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(den > 1e-14, np.clip((b * f - c * e) / den, 0.0, 1.0), 0.0)
        t = np.where(e > 1e-14, (b * s + f) / e, 0.0)
        lo, hi = t < 0.0, t > 1.0
        t = np.clip(t, 0.0, 1.0)
        s = np.where(lo, np.clip(-c / a, 0.0, 1.0), np.where(hi, np.clip((b - c) / a, 0.0, 1.0), s))
        s = np.where(e > 1e-14, s, np.clip(-c / a, 0.0, 1.0))           # the second segment is a point
        s = np.where(a > 1e-14, s, 0.0)
        t = np.where(a > 1e-14, t, np.where(e > 1e-14, np.clip(f / e, 0.0, 1.0), 0.0))
    s = np.nan_to_num(s)
    t = np.nan_to_num(t)
    return p1 + d1 * s[:, None], p2 + d2 * t[:, None]


def random_poses(model, n: int, seed: int = 0, root: str = HUMAN_ROOT, q0: np.ndarray | None = None) -> np.ndarray:
    """n configurations with every limited hinge of the subject uniform in its range (pad joints and the root kept)."""
    rng = np.random.default_rng(seed)
    q0 = model.qpos0.copy() if q0 is None else np.asarray(q0, float).copy()
    hb = set(human_body_ids(model, root).tolist())
    js = [j for j in range(model.njnt) if model.jnt_bodyid[j] in hb and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
          and model.jnt_limited[j] and not is_pad_name(body_name(model, model.jnt_bodyid[j]))]
    Q = np.repeat(q0[None], n, axis=0)
    for j in js:
        lo, hi = model.jnt_range[j]
        Q[:, model.jnt_qposadr[j]] = rng.uniform(lo, hi, n)
    return Q


def distance_audit(model, ps: PairSet, poses: dict[str, np.ndarray], dmax: float = DMAX) -> dict:
    """Signed distances (mm) of every pair over a named pose set: per pair the minimum and the pose giving it, plus
    the distances in the poses named 'rest' and 'seated' if present. Random poses may be given as one (n, nq) array
    under a name; they count as one pose name."""
    d = mujoco.MjData(model)
    P = len(ps)
    mn = np.full(P, np.inf)
    arg = np.full(P, "", dtype=object)
    per = {}
    diff = ps.b1 != ps.b2
    for name, Q in poses.items():
        Q = np.atleast_2d(Q)
        best = np.full(P, np.inf)
        for q in Q:
            d.qpos[:] = q
            mujoco.mj_kinematics(model, d)
            dist = np.full(P, np.inf)
            dist[diff] = signed_distances(model, d, ps.g1[diff], ps.g2[diff], dmax)
            best = np.minimum(best, dist)
        per[name] = best * 1000
        upd = best * 1000 < mn
        mn[upd] = best[upd] * 1000
        arg[upd] = name
    out = {"min_mm": mn, "min_pose": arg}
    if "rest" in per:
        out["rest_mm"] = per["rest"]
    if "seated" in per:
        out["seated_mm"] = per["seated"]
    out["per_pose_mm"] = per
    return out


# =================================================================================================================
# 3. penetration metric
# =================================================================================================================
def metric_mask(ps: PairSet, pads: bool = True) -> np.ndarray:
    """The pairs the self-penetration metric looks at: non-adjacent human pairs, checked or excluded (colliders
    superseded by self-collision proxies are judged through their proxies)."""
    return ps.mask(adjacent=False, pads=pads) & ~ps.superseded


def frame_penetration(model, data, ps: PairSet, mask: np.ndarray | None = None, beyond_allowance: bool = False
                      ) -> tuple[float, int]:
    """(depth m >= 0, pair index or -1) of the deepest penetration among `mask` pairs in the current kinematics.
    beyond_allowance: subtract each explicit pair's allowance first."""
    idx = np.nonzero(metric_mask(ps) if mask is None else mask)[0]
    if not len(idx):
        return 0.0, -1
    dist = signed_distances(model, data, ps.g1[idx], ps.g2[idx])
    if beyond_allowance:
        dist = dist + ps.allowance[idx]
    k = int(np.argmin(dist))
    return (float(max(0.0, -dist[k])), int(idx[k]) if dist[k] < 0 else -1)


def set_log_frame(model, data, log, f: int, qadr: np.ndarray, root_adr: int | None) -> None:
    """Put frame f of a log into data.qpos (hinges by name, the root from root_pos/root_quat) and run kinematics."""
    q = np.asarray(log.arrays["qpos"][f], np.float64)
    ok = qadr >= 0
    data.qpos[qadr[ok]] = q[ok]
    if root_adr is not None:
        data.qpos[root_adr:root_adr + 3] = log.arrays["root_pos"][f]
        data.qpos[root_adr + 3:root_adr + 7] = log.arrays["root_quat"][f]
    mujoco.mj_kinematics(model, data)


def log_penetration(model, log, stride: int = 1, pads: bool = False, frames: slice | None = None,
                    root: str = HUMAN_ROOT) -> dict:
    """Self-penetration over a log: replays the logged hinge angles and root pose in `model` (the run's scene.xml)
    and measures, per frame, the deepest penetration among non-adjacent human geom pairs, checked or excluded (an
    excluded pair still must not pass through). Pads are skipped by default: their slides are not logged, so a
    compressed pad would replay at rest and read as a penetration; the rigid colliders under them are recessed by the
    pad's stop + 0.5 mm, so a rigid-collider penetration is what passing through means.

    Returns {depth_m, pair (bodies), geoms, frame, t, checked, per_frame_m (T,) (nan for skipped frames),
    worst_pairs (the 5 deepest body pairs: depth, frame), beyond_allowance {depth_m, pair, frame} (the same after
    subtracting, per pair, the larger of its allowance (selfcol v3) and its overlap at the rest pose qpos0: what the
    motion added), n_pairs, stride}."""
    ps = pair_set(model, root=root)
    mask = metric_mask(ps, pads=pads)
    names = log.meta["joint_names"]
    qadr = np.array([model.jnt_qposadr[model.joint(n).id] if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0
                     else -1 for n in names], dtype=np.int64)
    rj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, root)
    root_adr = int(model.jnt_qposadr[rj]) if rj >= 0 and model.jnt_type[rj] == mujoco.mjtJoint.mjJNT_FREE else None
    d = mujoco.MjData(model)
    T = int(log.arrays["qpos"].shape[0])
    rng = range(T)[frames] if frames is not None else range(T)
    per = np.full(T, np.nan)
    best = {"depth_m": 0.0, "pair": None, "geoms": None, "frame": None, "t": None}
    by_pair: dict[str, tuple[float, int]] = {}
    idx = np.nonzero(mask)[0]
    d0 = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d0)
    base = np.maximum(ps.allowance[idx], np.maximum(0.0, -signed_distances(model, d0, ps.g1[idx], ps.g2[idx])))
    beyond = {"depth_m": 0.0, "pair": None, "frame": None}
    for f in list(rng)[::max(1, int(stride))]:
        set_log_frame(model, d, log, f, qadr, root_adr)
        dist = signed_distances(model, d, ps.g1[idx], ps.g2[idx])
        k = int(np.argmin(dist)) if len(idx) else -1
        dep = float(max(0.0, -dist[k])) if k >= 0 else 0.0
        per[f] = dep
        bd = dist + base
        kb = int(np.argmin(bd)) if len(idx) else -1
        if kb >= 0 and -bd[kb] > beyond["depth_m"]:
            beyond = {"depth_m": float(-bd[kb]), "pair": ps.body_pair(idx[kb]), "frame": int(f)}
        for j in np.nonzero(dist < 0)[0]:
            n = ps.body_pair(idx[j])
            if -dist[j] > by_pair.get(n, (0.0, -1))[0]:
                by_pair[n] = (float(-dist[j]), int(f))
        if dep > best["depth_m"]:
            kk = idx[k]
            t = float(log.arrays["t"][f]) if "t" in log.arrays else None
            best = {"depth_m": dep, "pair": ps.body_pair(kk),
                    "geoms": f"{ps.names['geom'][int(ps.g1[kk])]}-{ps.names['geom'][int(ps.g2[kk])]}",
                    "frame": int(f), "t": t, "checked": bool(ps.checked[kk])}
    worst = sorted(by_pair.items(), key=lambda kv: -kv[1][0])[:5]
    best.update(per_frame_m=per, beyond_allowance=beyond, worst_pairs=[{"pair": n, "depth_m": v[0], "frame": v[1]} for n, v in worst],
                n_pairs=int(len(idx)), stride=int(stride))
    return best


# =================================================================================================================
# 4. selfcol v3
# =================================================================================================================
@dataclass
class SelfcolSpec:
    excludes: list[tuple[str, str]]          # body pairs never checked
    exclude_source: dict                     # (a, b) sorted -> reason tag ("selfcol_v3:<why>" or "extra")
    pairs: list[dict]                        # geom1, geom2, margin (<= 0), allowance (m), cls
    default_xml: str                         # <default class="hgb_selfcol_k"><pair .../></default>...
    contact_xml: str                         # <exclude .../> + <pair .../>
    table: list[dict]                        # every excluded or allowed body pair: why, rest overlap, allowance
    params: dict


def _fv(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.atleast_1d(v))


def standalone_xml(assets_xml: str, body_xml: str, tendon_xml: str = "", default_xml: str = "") -> str:
    """A body-only MJCF (for measuring the colliders at the rest pose)."""
    return (f'<mujoco><compiler angle="radian" autolimits="true"/><default>{default_xml}</default>'
            f'<asset>{assets_xml}</asset><worldbody>{body_xml}</worldbody><tendon>{tendon_xml}</tendon></mujoco>')


_PROBE_GEOM = {
    int(mujoco.mjtGeom.mjGEOM_SPHERE): 'type="sphere" size="0.05"',
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): 'type="capsule" size="0.03 0.05"',
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): 'type="ellipsoid" size="0.05 0.04 0.035"',
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): 'type="cylinder" size="0.04 0.05"',
    int(mujoco.mjtGeom.mjGEOM_BOX): 'type="box" size="0.05 0.045 0.04"',
    int(mujoco.mjtGeom.mjGEOM_MESH): 'type="mesh" mesh="probe_mesh"',
}
_PROBE_MESH = " ".join(f"{x * 0.05:.4g} {y * 0.045:.4g} {z * 0.04:.4g}" for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)) \
    + " 0 0 0.055 0.06 0 0"
_MARGIN_FACTOR: dict[tuple[int, int], float] = {}


def margin_factor(t1: int, t2: int) -> float:
    """Overlap allowance per metre of negative pair margin that MuJoCo's collider actually gives for geom types
    (t1, t2), measured once on a probe (two shapes 20 mm deep, margins -5 and -10 mm). Analytic colliders honour a
    negative margin exactly (1.0); MuJoCo 3.14's convex (GJK/EPA) collider grows a mesh by |margin| / 2 and does not
    correct the reported depth, so sphere/capsule-mesh pairs get 0.5 and mesh-mesh pairs 0 (no allowance possible:
    such pairs are excluded instead). 0 also when the two margins disagree (an unreliable path). From MuJoCo 3.17 the
    convex collider honours the full margin (capsule-mesh 1.0): the probe picks that up, so the margins written for a
    given allowance halve and the allowances stay the same."""
    key = (min(int(t1), int(t2)), max(int(t1), int(t2)))
    if key in _MARGIN_FACTOR:
        return _MARGIN_FACTOR[key]
    if key[0] not in _PROBE_GEOM or key[1] not in _PROBE_GEOM:
        _MARGIN_FACTOR[key] = 0.0
        return 0.0
    fs = []
    for marg in (-0.005, -0.010):
        xml = (f'<mujoco><asset><mesh name="probe_mesh" vertex="{_PROBE_MESH}"/></asset><worldbody>'
               f'<body name="A"><geom name="a" {_PROBE_GEOM[key[0]]}/></body>'
               f'<body name="B" pos="0.004 0.003 0.2"><geom name="b" {_PROBE_GEOM[key[1]]}/></body></worldbody>'
               f'<contact><pair geom1="a" geom2="b" margin="{marg}"/></contact></mujoco>')
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        lo, hi = -0.1, 0.2                                  # bisect B's height to a true depth of 20 mm
        for _ in range(60):
            z = 0.5 * (lo + hi)
            m.body_pos[2, 2] = z
            mujoco.mj_kinematics(m, d)
            if mujoco.mj_geomDistance(m, d, 0, 1, 1.0, None) < -0.02:
                lo = z
            else:
                hi = z
        mujoco.mj_fwdPosition(m, d)
        dt = mujoco.mj_geomDistance(m, d, 0, 1, 1.0, None)
        if d.ncon == 0:
            fs.append(np.nan)
            continue
        r = min(c.dist - c.includemargin for c in d.contact[: d.ncon])
        fs.append((r - dt) / -marg)
    f = float(np.mean(fs)) if np.all(np.isfinite(fs)) and abs(fs[0] - fs[1]) < 0.02 else 0.0
    _MARGIN_FACTOR[key] = 0.0 if f < 0.05 else round(f, 3)
    return _MARGIN_FACTOR[key]


def build_v3(model, allow: dict | None = None, extra_excludes=(), params: dict | None = None,
             root: str = HUMAN_ROOT) -> SelfcolSpec:
    """The selfcol v3 contact set of a compiled body (any colliders) at its rest pose (qpos0). See the module
    docstring. allow: {(geom_a, geom_b): overlap m} measured in the scene's initial pose (pose_allowances).

    Decisions are per geom pair, except three body-level reasons (pad-adjacent, muscle-coupled, a caller's extra
    exclude). A geom pair is checked (explicit <pair>), checked with an allowance, or left out (rest overlap beyond
    MAX_REST_ALLOW, an overlap MuJoCo cannot allow, or a collider superseded by a self-collision proxy); a body pair
    with any geom pair left out gets a body-level <exclude> (which stops only MuJoCo's automatic contacts; its
    explicit pairs still apply)."""
    prm = {"solref": V3_SOLREF, "solimp": V3_SOLIMP, "rest_tol": REST_TOL, "allow_pad": ALLOW_PAD,
           "max_rest_allow": MAX_REST_ALLOW, **(params or {})}
    allow = {tuple(sorted(k)): float(v) for k, v in (allow or {}).items()}
    ps = pair_set(model, root=root)
    anchors = anchor_ids(model)
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)                                # qpos0: the rest pose
    cand = np.nonzero((ps.b1 != ps.b2) & ~np.isin(ps.reason, ("same_weld", "parent_filter")))[0]
    rest = np.full(len(ps), np.inf)
    rest[cand] = signed_distances(model, d, ps.g1[cand], ps.g2[cand])
    bn, gn = ps.names["body"], ps.names["geom"]
    groups: dict[tuple[str, str], list[int]] = {}
    for k in cand:
        groups.setdefault(tuple(sorted((bn[int(ps.b1[k])], bn[int(ps.b2[k])]))), []).append(int(k))
    # sweeps: an arm against the axial chain with the arms at rest while the clavicles / spine / neck / head move
    # (limb_sweep_qpos); a leg against the trunk over a seated forward lean (seated_lean_qpos)
    ref = np.zeros(len(ps))
    pair_b = [(bn[int(ps.b1[k])], bn[int(ps.b2[k])]) for k in range(len(ps))]
    armax = np.array([k for k in cand if _arm_axial(*pair_b[k])], dtype=np.int64)
    legax = np.array([k for k in cand if _leg_axial(*pair_b[k])], dtype=np.int64)
    if len(armax):
        ref[armax] = _sweep_overlap(model, d, ps, armax, limb_sweep_qpos(model))
    if len(legax):
        ref[legax] = _sweep_overlap(model, d, ps, legax, seated_lean_qpos(model))
    neckax = np.array([k for k in cand if _neck_shoulder(*pair_b[k])], dtype=np.int64)
    if len(neckax):
        ref[neckax] = _sweep_overlap(model, d, ps, neckax, neck_shoulder_qpos(model))
    # trunk pieces (colliders.TRUNK_PIECES: ellipsoids / hulls, with capsule stand-ins): pairs of a trunk piece or of a
    # stand-in are decided per limb geom below
    trunk_b = {b for b in range(model.nbody) if bn.get(b) in TRUNK_PROXY_LINKS}
    piece_g = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in trunk_b
               and (is_piece(model, g) or is_proxy(model, g))}
    has_pieces = any(is_piece(model, g) for g in piece_g)
    piece_mode = np.array([has_pieces and (int(a) in piece_g or int(b) in piece_g) for a, b in zip(ps.g1, ps.g2)],
                          bool)
    stand_in: dict[tuple, set] = {}
    n_stand = [0]
    prox_arm = proximal_arm_geoms(model)          # the shoulder junction (not checked against the chest)
    extra = {tuple(sorted(p)) for p in extra_excludes}
    muscle = {tuple(sorted((a.format(S=S), b.format(S=S)))): why.format(S=S) for S in ("Right", "Left")
              for a, b, why in MUSCLE_COUPLED}
    excludes, ex_src, table, pairs = [], {}, [], []
    cls: dict[tuple, str] = {}
    for key, ks in groups.items():
        k0 = ks[0]
        live = [k for k in ks if not ps.superseded[k] or piece_mode[k]]
        ov = float(max(0.0, -rest[live].min())) if live else 0.0
        b1, b2 = int(ps.b1[k0]), int(ps.b2[k0])
        rel = relation(model, b1, b2, anchors)
        why = None
        if key in extra:
            why = "extra"
        elif is_adjacent(model, b1, b2, anchors):
            why = "selfcol_v3:pad_adjacent"
        elif key in muscle:
            why = "selfcol_v3:muscle_coupled"
        elif key[0] in AXIAL and key[1] in AXIAL and not _neck_shoulder(*key):
            why = "selfcol_v3:axial_chain"
        if why is not None:
            excludes.append(key)
            ex_src[key] = why
            table.append({"body1": key[0], "body2": key[1], "action": "exclude", "why": why.split(":")[-1],
                          "relation": rel, "rest_overlap_mm": round(ov * 1000, 2), "allowance_mm": None,
                          **({"note": muscle[key]} if key in muscle else {})})
            continue
        arm_soft = _arm_trunk_key(*key)
        soft = "arm" if arm_soft else ("soft" if (_leg_axial(*key) or _neck_shoulder(*key)) else "")
        limb_axial = ((key[0] in AXIAL) != (key[1] in AXIAL)) or _neck_shoulder(*key)
        sweep_src = "seated_lean_sweep" if _leg_axial(*key) else "neck_sweep" if _neck_shoulder(*key) \
            else "arm_rest_sweep"
        # each geom pair's allowance: its rest overlap, sweep overlap or initial-pose overlap (+ ALLOW_PAD), and
        # whether MuJoCo can honour it for that pair of geom types (allowance_cap)
        need = {}
        n_super = 0
        pov = 0.0
        for k in ks:
            g1, g2 = int(ps.g1[k]), int(ps.g2[k])
            if ps.superseded[k] and not piece_mode[k]:
                n_super += 1
                continue
            o = max(0.0, -rest[k])
            pa = allow.get(tuple(sorted((gn[g1], gn[g2]))))
            if arm_soft and (g1 in prox_arm or g2 in prox_arm) and "Chest" in key and \
                    max(o, pa or 0.0) > prm["rest_tol"]:   # overlapping inside the shoulder at rest / at the start
                need[k] = (None, None, (gn[g1], gn[g2], round(max(o, pa or 0.0) * 1000, 1), "shoulder_junction"))
                continue
            if arm_soft:
                o = 0.0                          # arm vs trunk: only the initial pose's overlap is allowed
            if o > prm["max_rest_allow"] and not limb_axial:
                need[k] = (None, None, (gn[g1], gn[g2], round(o * 1000, 1), "rest_overlap"))
                continue
            a, src = 0.0, None
            if o > prm["rest_tol"]:
                a, src = o + prm["allow_pad"], "rest"
            if not arm_soft and ref[k] > prm["rest_tol"] and ref[k] + prm["allow_pad"] > a:
                a, src = ref[k] + prm["allow_pad"], sweep_src
            if pa is not None:
                pov = max(pov, pa)
                if pa + prm["allow_pad"] > a:
                    a, src = pa + prm["allow_pad"], "initial_pose"
            f = margin_factor(model.geom_type[g1], model.geom_type[g2]) if a > 0 else 1.0
            bad = None
            if a > 0 and f <= 0:                 # an allowance the collider cannot honour (mesh-mesh)
                bad = (gn[g1], gn[g2], round(max(o, pa or 0.0) * 1000, 1), "overlap_mesh_mesh")
            elif a > 0 and piece_mode[k] and f < 1.0 and a > allowance_cap(model, g1, g2):
                bad = (gn[g1], gn[g2], round(a * 1000, 1), "allowance_beyond_radius")
            elif not piece_mode[k] and a > MESH_ALLOW_MAX and f < 1.0:   # deep allowance on a mesh (body v2 hulls)
                bad = (gn[g1], gn[g2], round(a * 1000, 1), "deep_mesh_overlap")
            elif a > 0 and f >= 1.0 and a >= allowance_cap(model, g1, g2):
                bad = (gn[g1], gn[g2], round(a * 1000, 1), "allowance_ge_radii")   # never contacts: a hole
            need[k] = (a, src, bad, f)
        # trunk pieces (ellipsoids / hulls): per limb geom, its pairs with the link's pieces when every one of them
        # has a working allowance, else its pairs with the link's capsule stand-ins
        skip = set()
        if piece_mode[ks].any():
            per_limb: dict[int, dict[str, list[int]]] = {}
            for k in ks:
                if not piece_mode[k] or k not in need:
                    continue
                g1, g2 = int(ps.g1[k]), int(ps.g2[k])
                tside = g1 if int(model.geom_bodyid[g1]) in trunk_b else g2
                limb = g2 if tside == g1 else g1
                per_limb.setdefault(limb, {"piece": [], "proxy": []})["proxy" if is_proxy(model, tside)
                                                                       else "piece"].append(k)
            for limb, kk in per_limb.items():
                # (a shoulder-junction exclusion is not a reason to fall back to the stand-ins)
                ok_piece = all(need[k][2] is None or need[k][2][3] == "shoulder_junction" for k in kk["piece"])
                use, other = (kk["piece"], kk["proxy"]) if (ok_piece or not kk["proxy"]) else (kk["proxy"], kk["piece"])
                skip.update(other)
                if use is kk["proxy"]:
                    n_stand[0] += 1
                    stand_in.setdefault(key, set()).add(gn[limb])
        amax, srcs, dropped = 0.0, set(), []
        n_used = 0
        for k in ks:
            if k not in need or k in skip:
                continue
            a, src, bad, *rest_ = need[k]
            if bad is not None:
                dropped.append(bad)
                continue
            f = rest_[0]
            g1, g2 = int(ps.g1[k]), int(ps.g2[k])
            if src:
                srcs.add(src)
            fr = np.maximum(model.geom_friction[g1], model.geom_friction[g2])
            cd = int(max(model.geom_condim[g1], model.geom_condim[g2]))
            law = None
            if soft == "arm" and ARM_TISSUE_LAW:                       # the trunk's tissue law at this pair's A
                A = float(model.body_invweight0[model.geom_bodyid[g1], 0] + model.body_invweight0[model.geom_bodyid[g2], 0])
                law = arm_tissue_law(A, ARM_TISSUE_H_MM.get(key[0] if key[0] in TRUNK_PROXY_LINKS else key[1]))
            ck = (cd, tuple(np.round(fr, 6)), soft, law)
            if ck not in cls:
                cls[ck] = f"hgb_selfcol{'_' + soft if soft else ''}{len(cls)}"
            pairs.append({"geom1": gn[g1], "geom2": gn[g2], "margin": -a / f if f > 0 else 0.0, "allowance": a,
                          "cls": cls[ck]})
            amax = max(amax, a)
            n_used += 1
        n_super += len(skip)
        n_checked = n_used
        if dropped or n_super:
            excludes.append(key)
            whys = sorted({x[3] for x in dropped} | ({"superseded_by_proxy"} if n_super else set()))
            ex_src[key] = "selfcol_v3:" + "+".join(whys) + (":partial" if n_checked else "")
        if dropped or amax > 0 or key in stand_in:
            table.append({"body1": key[0], "body2": key[1],
                          "action": ("exclude" if not n_checked else "partial") if dropped else "allow",
                          "why": "+".join(sorted({x[3] for x in dropped} | srcs)), "relation": rel,
                          "rest_overlap_mm": round(ov * 1000, 2), "initial_pose_overlap_mm": round(pov * 1000, 2),
                          "allowance_mm": round(float(amax) * 1000, 2) if amax > 0 else None,
                          "geom_pairs_checked": n_checked, "geom_pairs_excluded": len(dropped),
                          "excluded_geom_pairs": [list(x[:3]) for x in sorted(dropped, key=lambda x: -x[2])[:8]],
                          **({"stand_in_for": sorted(stand_in[key])} if key in stand_in else {})})
    for key in sorted(extra - set(groups)):
        excludes.append(key)
        ex_src[key] = "extra"
    dxml = []
    for (cd, fr, soft, law), name in cls.items():
        f5 = (fr[0], fr[0], fr[1], fr[2], fr[2])
        sr, si = law if law is not None else {"soft": (SOFT_SOLREF, SOFT_SOLIMP), "arm": (ARM_SOFT_SOLREF, ARM_SOFT_SOLIMP)}.get(
            soft, (prm["solref"], prm["solimp"]))
        dxml.append(f'<default class="{name}"><pair condim="{cd}" friction="{_fv(f5)}" solref="{_fv(sr)}" '
                    f'solimp="{_fv(si)}"/></default>')
    cx = [f'<exclude body1="{a}" body2="{b}"/>' for a, b in excludes]
    for p in pairs:
        m = f' margin="{p["margin"]:.6g}"' if p["margin"] < 0 else ""
        cx.append(f'<pair class="{p["cls"]}" geom1="{p["geom1"]}" geom2="{p["geom2"]}"{m}/>')
    order = {"exclude": 0, "partial": 1, "allow": 2}
    table.sort(key=lambda r: (order[r["action"]], -(r["rest_overlap_mm"] or 0), -(r["allowance_mm"] or 0)))
    proxies = sorted({gn[int(g)] for g in np.r_[ps.g1, ps.g2] if is_proxy(model, int(g))})
    return SelfcolSpec(excludes=excludes, exclude_source=ex_src, pairs=pairs, default_xml="".join(dxml),
                       contact_xml="".join(cx), table=table,
                       params={**{k: (list(v) if isinstance(v, tuple) else v) for k, v in prm.items()},
                               "proxies": proxies})


# ---- self-collision proxies: the chest with the arms down ---------------------------------------------------------
# Colliders fitted to the T-pose skin (body.xml's chest hull, the fitted chest capsules) fill the armpit: with the arms
# hanging, the upper arm lies 40-90 mm inside them, so a checked chest-arm pair either pushes the arms out or must be
# excluded (the arm then sinks into the chest when pressed to the side). The proxy is the chest refitted (the capsule fitter,
# hoigenbench.sim.colliders) with the arm, posed down at the side, as keep-out points (the chest skin it lies on is
# dropped: the axillary fold compresses under the arm). It stands in for the chest in human-human contacts only.
ARM_DOWN_POSES = ((3.0, 0.0), (3.0, 25.0), (3.0, -15.0))   # (abduction from the side, flexion) deg of the keep-out arm
ARM_DOWN_SKIP = 0.07           # m: arm points this close to the shoulder joint (the shoulder cap) are not keep-out
ARM_DOWN_MARGIN = 0.002        # m: clearance kept between the chest proxy and the lowered arm
PROXY_LAYOUT = ("tube", 3, 4, "z")
PROXY_VERSION = 1
# Off: measured on c000, every refit that clears the
# lowered arm (keep-out at 3-12 deg abduction) leaves 7-16 % of the front and 14-25 % of the back chest skin more
# than 10 mm outside the proxy (the fitted chest: 0-1.5 %), and a minimal trim of its capsules shrinks the whole barrel.
# selfcol v3 instead checks the chest with its own colliders at geom level, with bounded initial-pose allowances.
USE_CHEST_PROXY = False


def _arm_down_capsules(sk: dict, caps: dict, side: str):
    from scipy.spatial.transform import Rotation
    j = sk["origin"][f"{side}Arm"]
    out = []
    for abd, flx in ARM_DOWN_POSES:
        th = -(90.0 - abd) if side == "Right" else 90.0 - abd     # native frame: right arm along -x at the T-pose
        R = (Rotation.from_euler("x", -flx, degrees=True).as_matrix()
             @ Rotation.from_euler("y", th, degrees=True).as_matrix())
        out += [c.moved(R, j - R @ j) for c in caps[f"{side}Arm"]]
    return j, out


def fit_chest_proxy(subject: dict) -> tuple[list, dict]:
    """The arms-down chest proxy capsules (native frame at the T-pose) and fit info (slow: ~1-3 min)."""
    from . import colliders as C
    sk = C.skin(subject)
    caps = C.body_capsules_world(subject)
    keep_pts, posed = [], []
    for side in ("Right", "Left"):
        j, cs = _arm_down_capsules(sk, caps, side)
        posed += cs
        for c in cs:
            P = C.sample_capsule(c, 0.004)
            keep_pts.append(P[np.linalg.norm(P - j, axis=1) > ARM_DOWN_SKIP])
    K = np.vstack(keep_pts)
    X, guard = C.link_points(sk, "Chest")
    under = C.capsule_sdf(X, posed) <= ARM_DOWN_MARGIN + 0.003
    X = X[~under]
    rng = np.random.default_rng(0)
    Xf = X[rng.choice(len(X), C.MAX_FIT_POINTS, replace=False)] if len(X) > C.MAX_FIT_POINTS else X
    init = C.init_layout(Xf, PROXY_LAYOUT, "Chest", sk)
    new, cost = C.fit_capsules(Xf, init, guard=guard, keepout=K, keepout_margin=ARM_DOWN_MARGIN,
                               surface=C._local_skin(sk, "Chest"))
    sd = C.capsule_sdf(X, new)
    info = {"layout": list(map(str, PROXY_LAYOUT)), "cost": cost, "n_points": int(len(X)),
            "n_dropped_under_arm": int(under.sum()), "n_keepout": int(len(K)),
            "within3": round(float(np.mean(np.abs(sd) <= 0.003)), 3),
            "gap_gt10mm": round(float(np.mean(sd > 0.010)), 3),
            "keepout_min_mm": round(float(C.capsule_sdf(K, new).min()) * 1000, 2),
            "w2_within3": round(float(np.mean(np.abs(C.capsule_sdf(X, caps["Chest"])) <= 0.003)), 3)}
    return new, info


def _proxy_cache_path(subject: dict) -> Path:
    from . import colliders as C
    sk = C.skin(subject)
    key = hashlib.sha1(json.dumps([C.capsule_cache_path(subject).name, PROXY_VERSION, ARM_DOWN_POSES, ARM_DOWN_SKIP,
                                   ARM_DOWN_MARGIN, PROXY_LAYOUT, sk["sha"]]).encode()).hexdigest()[:12]
    return C.SKIN_DIR / f"selfcol_chest_{subject['set']}_{subject['version']}_{subject['id']}_{key}.json"


def chest_proxy(subject: dict | None = None) -> list | None:
    """The subject's arms-down chest proxy capsules in the Chest frame (cached in hoigenbench/assets/skin/), or None
    when the subject has no vendored SOMA-X skin (selfcol v3 then judges the chest with its own colliders)."""
    from . import colliders as C
    from .body import DEFAULT_SUBJECT
    subject = {**DEFAULT_SUBJECT, **(subject or {})}
    try:
        sk = C.skin(subject)
    except FileNotFoundError:
        return None
    path = _proxy_cache_path(subject)
    if path.exists():
        js = json.loads(path.read_text())
        world = [C.Capsule(np.array(c[:3]), np.array(c[3:6]), c[6]) for c in js["capsules"]]
    else:
        world, info = fit_chest_proxy(subject)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"subject": {k: subject[k] for k in ("set", "version", "id")},
                                   "frame": "native frame at the T-pose (world), metres; p0, p1, radius",
                                   "info": info, "capsules": [c.as_list() for c in world]}, indent=0))
        os.replace(tmp, path)
    o = sk["origin"]["Chest"]
    return [C.Capsule(c.p0 - o, c.p1 - o, c.radius) for c in world]


def _proxy_xml(link: str, caps) -> list[str]:
    return [f'<geom name="{link}_sc{k}" type="capsule" fromto="{_fv(np.r_[c.p0, c.p1])}" size="{c.radius:.6g}" '
            f'contype="0" conaffinity="0" group="3" mass="0" friction="1 0.005 0.0001" condim="3" '
            f'rgba="0.35 0.55 0.85 0.5"/>' for k, c in enumerate(caps)]


def proxy_geoms_xml(subject: dict | None = None, colliders: str = "hull") -> dict[str, list[str]]:
    """{link: [<geom> xml]} of the self-collision proxies (selfcol v3): massless, collide with nothing automatically
    (contype = conaffinity = 0), hidden (group 3). colliders: hull: the trunk hulls' stand-ins, the subject's
    skin-fitted capsules (hoigenbench.sim.colliders), so arm-trunk allowances are analytic (exact); none when the
    subject has no vendored skin. USE_CHEST_PROXY: the arms-down chest (off)."""
    out: dict[str, list[str]] = {}
    from . import colliders as C
    if colliders == "hull":
        try:
            caps = C.body_capsules(subject)
        except FileNotFoundError:
            caps = {}
        for link in TRUNK_PROXY_LINKS:
            if caps.get(link):
                out[link] = _proxy_xml(link, caps[link])
    elif colliders == "capsule":       # trunk pieces (colliders.TRUNK_PIECES): the links' capsules as stand-ins
        try:
            pieces = C.body_colliders(subject)
            caps = C.body_capsules(subject)
        except FileNotFoundError:
            pieces = caps = {}
        for link in TRUNK_PROXY_LINKS:
            if any(hasattr(c, "geom_attrs") for c in pieces.get(link, [])) and caps.get(link):
                out[link] = _proxy_xml(link, caps[link])
    if USE_CHEST_PROXY:
        cp = chest_proxy(subject)
        if cp:
            out["Chest"] = _proxy_xml("Chest", cp)
    return out


def v3_for_body(assets_xml: str, body_xml: str, tendon_xml: str, default_xml: str, allow: dict | None = None,
                extra_excludes=()) -> SelfcolSpec:
    """build_v3 on a body's MJCF pieces (body.load_body's hook): compiles the body alone, measures it at rest."""
    for m in re.finditer(r"<geom\b[^>]*>", body_xml):
        if 'name="' not in m.group(0) and 'contype="0"' not in m.group(0):
            raise ValueError("selfcol v3 needs every collidable human geom named (explicit <pair>s refer to names)")
    model = mujoco.MjModel.from_xml_string(standalone_xml(assets_xml, body_xml, tendon_xml, default_xml))
    return build_v3(model, allow=allow, extra_excludes=extra_excludes)


def pose_allowances(model, data, skip: Callable[[tuple[str, str]], bool] | None = None, tol: float = POSE_TOL,
                    root: str = HUMAN_ROOT) -> dict[tuple[str, str], float]:
    """{(geom_a, geom_b) sorted: overlap m} of the non-adjacent, checked human geom pairs that interpenetrate by more
    than tol in `data`'s pose (true depth, mj_geomDistance; the scene's initial pose: poses.py, selfcol v3). Excluded
    pairs are left out (they need no allowance). skip(body pair) drops resting contacts (hand on thigh)."""
    mujoco.mj_kinematics(model, data)
    ps = pair_set(model, root=root)
    idx = np.nonzero(ps.mask(checked=True, adjacent=False))[0]
    dist = signed_distances(model, data, ps.g1[idx], ps.g2[idx])
    out: dict[tuple[str, str], float] = {}
    for j in np.nonzero(dist < -tol)[0]:
        k = idx[j]
        if skip is not None and skip(tuple(sorted((ps.names["body"][int(ps.b1[k])], ps.names["body"][int(ps.b2[k])])))):
            continue
        key = tuple(sorted((ps.names["geom"][int(ps.g1[k])], ps.names["geom"][int(ps.g2[k])])))
        out[key] = max(out.get(key, 0.0), float(-dist[j]))
    return out


# =================================================================================================================
# 5. stress tests
# =================================================================================================================
TABLE_AWAY = [0.0, 4.0, 0.0]
STRESS_SAMPLE = 5                  # physics steps between penetration samples (10 ms)


# The stress scene names its subject and body preset (drink_water's task.yaml changed both on 2026-11-13: SMPL-X neutral
# on preset v3, seat 0.41 m; before, c000 on body v2, seat 0.40 m, which the first self-collision results used). Seat per subject: c000
# keeps its 0.40 m seat (its popliteal height); other subjects take task.yaml's.
STRESS_SUBJECT = {"set": "clinicians", "version": "v2", "id": "c000"}
SUBJECT_SEAT = {("clinicians", "v2", "c000"): 0.40}


def stress_scene(selfcol: str = "v2", colliders: str = "hull", body: dict | None = None, subject: dict | None = None,
                 preset: str = "v2"):
    """The subject (default c000) seated on drink_water's chair (table moved away, no objects): body = the
    preset (default "v2": the base body; "v3" for the full body v3), then selfcol / colliders, then `body` on top."""
    import copy
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    subj = dict(subject or STRESS_SUBJECT)
    furn = copy.deepcopy(task.spec["scene"]["furniture"])
    seat = SUBJECT_SEAT.get((subj.get("set"), subj.get("version"), subj.get("id")))
    for it in furn:
        if it.get("type") == "table":
            it["pos"] = TABLE_AWAY
        if it.get("type") == "chair" and seat is not None:
            it["params"] = {**it.get("params", {}), "seat_height": seat}
    bopt = {"preset": preset, "selfcol": selfcol, "colliders": colliders, **(body or {})}
    return build_scene(task, overrides={"scene": {"objects": [], "furniture": furn}, "body": bopt, "subject": subj})


class _Kin:
    """Damped least-squares IK on a scene's model (kinematics only)."""

    def __init__(self, scene):
        self.s = scene
        self.m = scene.model
        self.d = mujoco.MjData(self.m)

    def fk(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def point(self, body: str, local) -> np.ndarray:
        b = self.m.body(body).id
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ np.asarray(local, float)

    def local(self, body: str, world) -> np.ndarray:
        b = self.m.body(body).id
        return self.d.xmat[b].reshape(3, 3).T @ (np.asarray(world, float) - self.d.xpos[b])

    def site(self, name: str) -> np.ndarray:
        return self.d.site_xpos[self.m.site(name).id].copy()

    def site_local(self, name: str) -> tuple[str, np.ndarray]:
        sid = self.m.site(name).id
        return body_name(self.m, self.m.site_bodyid[sid]), self.m.site_pos[sid].copy()

    def solve(self, q0, joints: list[str], tasks: list[tuple], iters: int = 200, lam: float = 1e-2) -> np.ndarray:
        """tasks: (body, local point, world target, weight) or ("rot", body, local axis, world axis, weight)."""
        m, d = self.m, self.d
        q = np.array(q0, float)
        jid = [m.joint(j).id for j in joints]
        qa = np.array([m.jnt_qposadr[j] for j in jid])
        da = np.array([m.jnt_dofadr[j] for j in jid])
        lo, hi = m.jnt_range[jid, 0], m.jnt_range[jid, 1]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            self.fk(q)
            E, J = [], []
            for t in tasks:
                if t[0] == "rot":
                    _, body, ax_l, ax_w, w = t
                    b = m.body(body).id
                    a = d.xmat[b].reshape(3, 3) @ np.asarray(ax_l, float)
                    e = np.cross(a, np.asarray(ax_w, float) / np.linalg.norm(ax_w))
                    mujoco.mj_jacBody(m, d, None, jr, b)
                    E.append(w * e)
                    J.append(w * jr[:, da])
                else:
                    body, loc, tgt, w = t
                    p = self.point(body, loc)
                    mujoco.mj_jac(m, d, jp, None, p, m.body(body).id)
                    E.append(w * (np.asarray(tgt, float) - p))
                    J.append(w * jp[:, da])
            E, J = np.concatenate(E), np.vstack(J)
            if np.linalg.norm(E) < 1e-5:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(len(E)), E)
            q[qa] = np.clip(q[qa] + np.clip(dq, -0.2, 0.2), lo, hi)
        self.fk(q)
        return q

    def actlen(self, q) -> np.ndarray:
        self.d.qpos[:] = q                       # no collision: IK targets overlap on purpose
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_tendon(self.m, self.d)
        mujoco.mj_transmission(self.m, self.d)
        return self.d.actuator_length.copy()

    def ray(self, p, v, body: str) -> np.ndarray | None:
        """First hit of the ray p + t v on `body`'s geoms (world point) or None."""
        gid = np.zeros(1, np.int32)
        v = np.asarray(v, float) / np.linalg.norm(v)
        b = self.m.body(body).id
        p = np.asarray(p, float)
        for _ in range(8):
            t = mujoco.mj_ray(self.m, self.d, p, v, None, 1, -1, gid)
            if t < 0:
                return None
            hit = p + t * v
            if self.m.geom_bodyid[gid[0]] == b:
                return hit
            p = hit + 1e-4 * v
        return None


def _arm_joints(p: str) -> list[str]:
    return [f"{p}_{j}" for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron",
                                 "wrist_flex", "wrist_dev")]


def _palm(kin: _Kin, S: str) -> tuple[str, np.ndarray, np.ndarray]:
    """(body, local palm-centre point on the palmar skin, local palmar normal) of side S's hand."""
    m = kin.m
    mid = m.body(f"{S}HandMiddle2").id
    kin.fk(m.qpos0)
    c = 0.5 * (kin.d.xpos[m.body(f"{S}Hand").id] + kin.d.xpos[mid])
    n_l = np.array([0.0, 0.0, -1.0])                    # palms face down at qpos0 (SOMA T-pose), frames aligned
    hit = kin.ray(c + 0.05 * n_l, -n_l, f"{S}Hand")
    loc = kin.local(f"{S}Hand", hit if hit is not None else c + 0.012 * n_l)
    return f"{S}Hand", loc, n_l


def _surface(kin: _Kin, q, body: str, frac_child: str | None, frac: float, direction, offset=(0, 0, 0)) -> np.ndarray:
    """Local point (in `body`'s frame) on body's surface: from a point `frac` of the way from body's origin to the
    child's origin (+ offset, world), cast against `direction` (world) from 0.25 m outside."""
    kin.fk(q)
    p0 = kin.d.xpos[kin.m.body(body).id]
    c = p0 if frac_child is None else p0 + frac * (kin.d.xpos[kin.m.body(frac_child).id] - p0)
    c = c + np.asarray(offset, float)
    v = np.asarray(direction, float) / np.linalg.norm(direction)
    hit = kin.ray(c - 0.25 * v, v, body)
    return kin.local(body, hit if hit is not None else c)


def _full_effort(scene, kin: _Kin, q_c, q_p, idx: np.ndarray, gain: float = 1.5) -> np.ndarray:
    """Targets past contact: from the contact configuration q_c along (q_p - q_c) until the involved actuators' PD
    torque reaches `gain` x their cap, clipped to ctrlrange. idx: actuators involved."""
    a_c, a_p = kin.actlen(q_c), kin.actlen(q_p)
    dirv = np.zeros(scene.model.nu)
    dirv[idx] = (a_p - a_c)[idx]
    kp = scene.kp
    cap = np.where(dirv > 0, scene.forcerange[:, 1], -scene.forcerange[:, 0])
    dem = np.abs(kp * dirv) / np.maximum(cap, 1e-9)
    if dem.max() <= 0:
        return np.clip(a_c, scene.ctrlrange[:, 0], scene.ctrlrange[:, 1])
    sig = dem >= 0.2 * dem.max()
    s = gain / dem[sig].min()                            # every significant actuator reaches gain x cap
    return np.clip(a_c + s * dirv, scene.ctrlrange[:, 0], scene.ctrlrange[:, 1])


def _act_idx(scene, prefixes) -> np.ndarray:
    return np.array([i for i, n in enumerate(scene.actuator_names) if any(n.startswith(p) for p in prefixes)], np.int64)


def _hand_close(scene, ctrl, p: str, thumb: bool = True, frac: float = 1.0) -> None:
    for i, n in enumerate(scene.actuator_names):
        if not n.startswith(f"{p}_"):
            continue
        lo, hi = scene.ctrlrange[i]
        if n.endswith(("_mcp_flex", "_curl", "_cmc_flex")) and ("thumb" not in n or thumb):
            ctrl[i] = lo + frac * (hi - lo)
        elif thumb and n.endswith(("thumb_mcp_flex", "thumb_ip_flex")):
            ctrl[i] = lo + frac * (hi - lo)
        elif n.endswith("_mcp_abd"):
            ctrl[i] = 0.0


def _hand_open(scene, ctrl, p: str) -> None:
    for i, n in enumerate(scene.actuator_names):
        if n.startswith(f"{p}_") and n.endswith(("_mcp_flex", "_curl", "_mcp_abd", "_cmc_flex")) and "thumb" not in n:
            ctrl[i] = float(np.clip(0.0, *scene.ctrlrange[i]))


def _q_of(scene, kin, ctrl_base_q, angles: dict) -> np.ndarray:
    q = np.array(ctrl_base_q, float)
    for n, v in angles.items():
        q[scene.model.jnt_qposadr[scene.model.joint(n).id]] = v
    return q


D = np.deg2rad


@dataclass
class StressPlan:
    """A stress pose: PD targets ramped through in order (the last one held), where to look, what should touch."""
    waypoints: list                   # (nu,) ctrl targets
    focus: list                       # bodies to frame in a render
    intent: list                      # [(body-name prefixes A, prefixes B)]: the contact the pose is meant to make
    notes: dict = field(default_factory=dict)      # planning diagnostics (e.g. IK residuals of a body-planned reach)


def _ctrl_with(base: np.ndarray, src: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = np.array(base, float)
    out[idx] = src[idx]
    return out


def _elbow_task(kin: _Kin, q, S: str, off) -> tuple:
    kin.fk(q)
    sh = kin.d.xpos[kin.m.body(f"{S}Arm").id]
    return (f"{S}ForeArm", np.zeros(3), sh + np.asarray(off, float), 0.4)


def _press_plan(scene, kin: _Kin, q_base, S: str, target_local: tuple[str, np.ndarray], push, palm_dir=None,
                elbow=None, approach: float = 0.10, extra_joints=()) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                               np.ndarray]:
    """Side S's palm: an approach configuration `approach` m outside the target point (body, local), then pressed
    `push` (world vector) past it at full effort. Returns (q_approach, ctrl_approach, ctrl_press, actuator idx)."""
    p = "R" if S == "Right" else "L"
    q = np.array(q_base, float)
    kin.fk(q)
    hb, hl, n_l = _palm(kin, S)
    kin.fk(q)
    tgt = kin.point(*target_local)
    push = np.asarray(push, float)
    out_dir = -push / max(np.linalg.norm(push), 1e-9)
    joints = _arm_joints(p) + list(extra_joints)
    extra = [("rot", hb, n_l, palm_dir, 0.15)] if palm_dir is not None else []
    if elbow is not None:
        extra.append(_elbow_task(kin, q, S, elbow))
    q_a = kin.solve(q, joints, [(hb, hl, tgt + approach * out_dir, 1.0)] + extra)
    q_c = kin.solve(q_a, joints, [(hb, hl, tgt, 1.0)] + extra)
    q_p = kin.solve(q_c, joints, [(hb, hl, tgt + push, 1.0)] + extra)
    idx = _act_idx(scene, joints)
    return q_a, kin.actlen(q_a), _full_effort(scene, kin, q_c, q_p, idx), idx


def _p_fist(scene, kin, q0, ctrl):
    for p in "RL":
        _hand_close(scene, ctrl, p)
    return StressPlan([ctrl], ["RightHand"], [(("RightHandIndex4", "RightHandMiddle4"), ("RightHand", "RightHandThumb"))])


def _p_thumb_little(scene, kin, q0, ctrl):
    for p, S in (("R", "Right"), ("L", "Left")):
        _hand_open(scene, ctrl, p)
        tb, tl = kin.site_local(f"{S}HandThumbEnd")
        kin.fk(q0)
        b, loc, n_l = _palm(kin, S)
        R = kin.d.xmat[kin.m.body(b).id].reshape(3, 3)
        base = kin.d.xpos[kin.m.body(f"{S}HandPinky2").id] + R @ (0.012 * n_l)    # palmar side of the little MCP
        tj = [f"{p}_thumb_{j}" for j in ("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex")]
        q_c = kin.solve(q0, tj, [(tb, tl, base, 1.0)])
        q_p = kin.solve(q_c, tj, [(tb, tl, base - R @ (0.03 * n_l), 1.0)])
        idx = _act_idx(scene, [f"{p}_thumb_"])
        ctrl[idx] = _full_effort(scene, kin, q_c, q_p, idx)[idx]
    return StressPlan([ctrl], ["RightHand"], [(("RightHandThumb",), ("RightHand_pad_hypothenar", "RightHandPinky",
                                                                    "RightHandRing"))])


def _p_pinch(scene, kin, q0, ctrl):
    for p, S in (("R", "Right"), ("L", "Left")):
        _hand_open(scene, ctrl, p)
        m = kin.m
        q = _q_of(scene, kin, q0, {f"{p}_index_mcp_flex": D(45), f"{p}_index_pip_flex": D(45),
                                    f"{p}_index_dip_flex": D(25)})
        kin.fk(q)
        tip = kin.site(f"{S}HandIndexEnd")
        pad = kin.d.xpos[m.body(f"{S}HandIndex4").id]
        tgt = 0.5 * (tip + pad)
        tb, tl = kin.site_local(f"{S}HandThumbEnd")
        tj = [f"{p}_thumb_{j}" for j in ("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex")]
        q_c = kin.solve(q, tj, [(tb, tl, tgt, 1.0)])
        th = kin.site(f"{S}HandThumbEnd")
        q_p = kin.solve(q_c, tj, [(tb, tl, tgt + 0.03 * (tgt - th) / max(np.linalg.norm(tgt - th), 1e-6), 1.0)])
        idx = _act_idx(scene, [f"{p}_thumb_"])
        ctrl[idx] = _full_effort(scene, kin, q_c, q_p, idx)[idx]
        a = kin.actlen(q_c)
        for n in (f"{p}_index_mcp_flex", f"{p}_index_curl"):
            i = scene.actuator_names.index(n)
            ctrl[i] = scene.ctrlrange[i, 1]                   # squeeze: past closure at full grip
        ctrl[scene.actuator_names.index(f"{p}_index_mcp_abd")] = a[scene.actuator_names.index(f"{p}_index_mcp_abd")]
    return StressPlan([ctrl], ["RightHand"], [(("RightHandThumb3",), ("RightHandIndex4",))])


def _p_hand_on_forearm(scene, kin, q0, ctrl):
    # left forearm across the belly (shoulder flexed, internally rotated, elbow ~95 deg), right palm pressed on it
    la = {"L_shoulder_flex": D(50), "L_shoulder_abd": D(10), "L_shoulder_rot": D(45), "L_elbow_flex": D(80),
          "L_forearm_pron": D(30), "L_wrist_flex": 0.0, "L_wrist_dev": 0.0}
    q = _q_of(scene, kin, q0, la)
    a = kin.actlen(q)
    li = _act_idx(scene, list(la))
    loc = _surface(kin, q, "LeftForeArm", "LeftHand", 0.35, (0, 0, -1))
    q_a, c_a, c_p, idx = _press_plan(scene, kin, q, "Right", ("LeftForeArm", loc), (0, 0, -0.05), palm_dir=(0, 0, -1),
                                     elbow=(0.16, 0.16, -0.18))
    w1 = _ctrl_with(_ctrl_with(ctrl, a, li), c_a, idx)
    w2 = _ctrl_with(w1, c_p, idx)
    return StressPlan([w1, w2], ["RightHand", "LeftForeArm"], [(("RightHand",), ("LeftForeArm",))])


def _p_hand_on_thigh(scene, kin, q0, ctrl):
    w1, w2 = np.array(ctrl), np.array(ctrl)
    for S in ("Right", "Left"):
        loc = _surface(kin, q0, f"{S}Leg", f"{S}Shin", 0.55, (0, 0, -1))
        q_a, c_a, c_p, idx = _press_plan(scene, kin, q0, S, (f"{S}Leg", loc), (0, 0, -0.06), palm_dir=(0, 0, -1),
                                         approach=0.04)
        w1, w2 = _ctrl_with(w1, c_a, idx), _ctrl_with(w2, c_p, idx)
    return StressPlan([w1, w2], ["RightHand", "RightLeg"], [(("RightHand",), ("RightLeg",)),
                                                          (("LeftHand",), ("LeftLeg",))])


def _p_hand_on_chest(scene, kin, q0, ctrl):
    # right palm on the right upper chest (reaching across to the left side is blocked by a hull chest, see report)
    loc = _surface(kin, q0, "Chest", None, 0.0, (0, -1, 0), offset=(0.06, 0.0, 0.04))
    q_a, c_a, c_p, idx = _press_plan(scene, kin, q0, "Right", ("Chest", loc), (0, -0.06, 0), palm_dir=(0, -1, 0),
                                     elbow=(0.08, 0.14, -0.22), approach=0.12)
    w1 = _ctrl_with(ctrl, c_a, idx)
    return StressPlan([w1, _ctrl_with(w1, c_p, idx)], ["RightHand", "Chest"], [(("RightHand",), ("Chest",))])


def _p_hand_on_face(scene, kin, q0, ctrl):
    kin.fk(q0)
    hp = kin.d.xpos[kin.m.body("Head").id]
    loc = _surface(kin, q0, "Head", None, 0.0, (-0.45, -1.0, 0.0), offset=(0.03, 0.0, 0.06))
    tgt = kin.point("Head", loc)
    v = hp + np.array([0, 0, 0.06]) - tgt
    v = v / np.linalg.norm(v)
    q_a, c_a, c_p, idx = _press_plan(scene, kin, q0, "Right", ("Head", loc), 0.05 * v, palm_dir=v,
                                     elbow=(0.12, 0.18, -0.18), approach=0.12)
    w1 = _ctrl_with(ctrl, c_a, idx)
    return StressPlan([w1, _ctrl_with(w1, c_p, idx)], ["RightHand", "Head"], [(("RightHand",), ("Head",))])


def _p_arms_crossed(scene, kin, q0, ctrl):
    # arms folded: both forearms across the belly (the right one above), each palm pressed on the other forearm
    # near its elbow
    fold = {"shoulder_flex": D(30), "shoulder_abd": D(12), "shoulder_rot": D(60), "elbow_flex": D(100),
            "forearm_pron": D(20), "wrist_flex": 0.0, "wrist_dev": 0.0}
    q = _q_of(scene, kin, q0, {f"L_{k}": v for k, v in fold.items()})
    q = _q_of(scene, kin, q, {f"R_{k}": v + (D(12) if k == "shoulder_flex" else 0.0) for k, v in fold.items()})
    w0 = np.array(ctrl)
    idx_all = _act_idx(scene, _arm_joints("R") + _arm_joints("L"))
    w0 = _ctrl_with(w0, kin.actlen(q), idx_all)
    w1, w2 = np.array(w0), np.array(w0)
    for S, O, el in (("Right", "Left", (0.14, 0.10, -0.22)), ("Left", "Right", (-0.14, 0.10, -0.22))):
        loc = _surface(kin, q, f"{O}ForeArm", f"{O}Hand", 0.3, (0, 0, -1) if S == "Right" else (0, 0, 1))
        push = (0, 0, -0.05) if S == "Right" else (0, 0, 0.05)
        q_a, c_a, c_p, idx = _press_plan(scene, kin, q, S, (f"{O}ForeArm", loc), push,
                                         palm_dir=(0, 0, -1) if S == "Right" else (0, 0, 1), elbow=el, approach=0.05)
        w1, w2 = _ctrl_with(w1, c_a, idx), _ctrl_with(w2, c_p, idx)
    return StressPlan([w0, w1, w2], ["RightForeArm", "LeftForeArm"], [(("RightHand",), ("LeftForeArm",)),
                                                                     (("LeftHand",), ("RightForeArm",)),
                                                                     (("RightForeArm",), ("LeftForeArm",))])


def _p_hands_clasped(scene, kin, q0, ctrl):
    kin.fk(q0)
    c = 0.5 * (kin.d.xpos[kin.m.body("RightArm").id] + kin.d.xpos[kin.m.body("LeftArm").id])
    c = c + np.array([0.0, 0.32, -0.22])
    q = np.array(q0, float)
    w1, w2 = np.array(ctrl), np.array(ctrl)
    sol = {}
    for S, sx, el in (("Right", -1.0, (0.12, 0.14, -0.20)), ("Left", 1.0, (-0.12, 0.14, -0.20))):
        p = "R" if S == "Right" else "L"
        kin.fk(q)
        hb, hl, n_l = _palm(kin, S)
        joints = _arm_joints(p)
        rot = ("rot", hb, n_l, (sx, 0, 0), 0.3)
        et = _elbow_task(kin, q0, S, el)
        q_a = kin.solve(q, joints, [(hb, hl, c - sx * 0.06 * np.array([1, 0, 0]), 1.0), rot, et])
        q_c = kin.solve(q_a, joints, [(hb, hl, c, 1.0), rot, et])
        q_p = kin.solve(q_c, joints, [(hb, hl, c + sx * 0.05 * np.array([1, 0, 0]), 1.0), rot, et])
        idx = _act_idx(scene, joints)
        w1 = _ctrl_with(w1, kin.actlen(q_a), idx)
        w2 = _ctrl_with(w2, _full_effort(scene, kin, q_c, q_p, idx), idx)
        q = q_a
    for p in "RL":
        _hand_close(scene, w2, p, thumb=False)
    return StressPlan([w1, w2], ["RightHand", "LeftHand"], [(("RightHand",), ("LeftHand",))])


def _p_arm_to_side(scene, kin, q0, ctrl):
    for p in "RL":
        for j, v in (("shoulder_abd", None), ("shoulder_flex", 0.0), ("shoulder_rot", 0.0), ("elbow_flex", D(20))):
            i = scene.actuator_names.index(f"{p}_{j}")
            ctrl[i] = scene.ctrlrange[i, 0] if v is None else v
    return StressPlan([ctrl], ["RightArm", "Chest"], [(("RightArm",), ("Chest", "Spine")),
                                                      (("LeftArm",), ("Chest", "Spine"))])


def _p_knees_together(scene, kin, q0, ctrl):
    for p in "RL":
        i = scene.actuator_names.index(f"{p}_hip_abd")
        ctrl[i] = scene.ctrlrange[i, 0]
        i = scene.actuator_names.index(f"{p}_hip_rot")
        ctrl[i] = scene.ctrlrange[i, 1] * 0.5
    return StressPlan([ctrl], ["RightLeg", "LeftLeg"], [(("RightLeg", "RightShin"), ("LeftLeg", "LeftShin"))])


def _p_legs_crossed(scene, kin, q0, ctrl):
    # right knee lifted, carried over the left knee, then pressed down and in at full effort
    kin.fk(q0)
    rk = kin.d.xpos[kin.m.body("RightShin").id].copy()
    lk = kin.d.xpos[kin.m.body("LeftShin").id].copy()
    loc = np.zeros(3)
    joints = ["R_hip_flex", "R_hip_abd", "R_hip_rot", "R_knee_flex"]
    idx = _act_idx(scene, joints)
    q1 = kin.solve(q0, joints, [("RightShin", loc, rk + np.array([0.0, 0.02, 0.17]), 1.0)])
    q2 = kin.solve(q1, joints, [("RightShin", loc, lk + np.array([0.02, -0.02, 0.19]), 1.0)])
    q_c = kin.solve(q2, joints, [("RightShin", loc, lk + np.array([0.0, -0.02, 0.13]), 1.0)])
    q_p = kin.solve(q_c, joints, [("RightShin", loc, lk + np.array([-0.04, -0.02, 0.07]), 1.0)])
    w1 = _ctrl_with(ctrl, kin.actlen(q1), idx)
    w2 = _ctrl_with(ctrl, kin.actlen(q2), idx)
    w3 = _ctrl_with(ctrl, _full_effort(scene, kin, q_c, q_p, idx), idx)
    return StressPlan([w1, w2, w3], ["RightLeg", "LeftLeg"], [(("RightLeg", "RightShin"), ("LeftLeg", "LeftShin"))])


STRESS_POSES: dict[str, Callable] = {
    "fist": _p_fist,
    "thumb_to_little_base": _p_thumb_little,
    "pinch_squeeze": _p_pinch,
    "hand_on_forearm": _p_hand_on_forearm,
    "hand_on_thigh": _p_hand_on_thigh,
    "hand_on_chest": _p_hand_on_chest,
    "hand_on_face": _p_hand_on_face,
    "arms_crossed": _p_arms_crossed,
    "hands_clasped": _p_hands_clasped,
    "arm_to_side": _p_arm_to_side,
    "knees_together": _p_knees_together,
    "legs_crossed": _p_legs_crossed,
}


def _p_hand_on_opposite_chest(scene, kin, q0, ctrl):
    # cross-body reach (2026-11-13): the right palm on the LEFT upper chest, 6 cm left of the chest's origin, 4 cm up;
    # the arm adducts and rotates across the trunk, which selfcol v3's rigid arm-trunk pairs bound beyond their
    # arms-at-rest allowance (module docstring, "Known limits")
    loc = _surface(kin, q0, "Chest", None, 0.0, (0, -1, 0), offset=(-0.06, 0.0, 0.04))
    q_a, c_a, c_p, idx = _press_plan(scene, kin, q0, "Right", ("Chest", loc), (0, -0.06, 0), palm_dir=(0, -1, 0),
                                     elbow=(0.0, 0.18, -0.20), approach=0.12)
    w1 = _ctrl_with(ctrl, c_a, idx)
    return StressPlan([w1, _ctrl_with(w1, c_p, idx)], ["RightHand", "Chest"], [(("RightHand",), ("Chest",))])


# ---- cross-body reaches planned on the body itself (2026-11-13) ----------------------------------------------------------
# The stress set's hand_on_forearm / arms_crossed / hand_on_opposite_chest were scripted on c000 (fixed joint angles,
# offsets from link origins): on SMPL-X neutral the right palm landed on the left thumb, 92 mm short of the forearm.
# These plans take every target from the body in its seated start: the belly's and chest's front surface by ray casts on
# the trunk colliders, the supporting forearm placed by IK (elbow and wrist targets) across the belly a forearm radius +
# REACH_CLEAR in front of it with the hand open and past the midline, the pressing palm's target on that forearm's
# surface REACH_FRAC of the way from the elbow (away from the other hand), palm normal into the surface; each IK stage's
# residual is recorded (StressPlan.notes), so a plan that cannot be reached is visible as such.
REACH_CLEAR = 0.03
REACH_FRAC = 0.35


def _front_point(kin: _Kin, q, bodies, x: float, z: float, y_from: float = 0.6) -> np.ndarray | None:
    """First hit, from the front (world +y: the subject faces +y), of a ray at (x, z) on any of `bodies`' geoms."""
    kin.fk(q)
    best = None
    for b in bodies:
        hit = kin.ray(np.array([x, y_from, z]), np.array([0.0, -1.0, 0.0]), b)
        if hit is not None and (best is None or hit[1] > best[1]):
            best = hit
    return best


def _forearm_radius(kin: _Kin, S: str) -> float:
    m = kin.m
    b = m.body(f"{S}ForeArm").id
    return float(max(m.geom_size[g, 0] for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
                     if m.geom_contype[g] or m.geom_conaffinity[g]))


def _ik_err(kin: _Kin, q, tasks) -> float:
    """Largest position error (m) of IK point tasks at q."""
    kin.fk(q)
    return max([float(np.linalg.norm(kin.point(b, loc) - np.asarray(t))) for b, loc, t, *_ in tasks if b != "rot"]
               + [0.0])


def _forearm_len(kin: _Kin, S: str) -> float:
    kin.fk(kin.m.qpos0)
    return float(np.linalg.norm(kin.d.xpos[kin.m.body(f"{S}Hand").id] - kin.d.xpos[kin.m.body(f"{S}ForeArm").id]))


def _forearm_across(scene, kin: _Kin, q, S: str, z: float, y_front: float, x_elbow: float, notes: dict, tag: str,
                    dz: float = 0.0) -> np.ndarray:
    """Side S's forearm across the belly by IK: its midpoint half a forearm length across from x_elbow, at height z,
    y = the belly's front y_front + forearm radius + REACH_CLEAR, the forearm pointing across the midline (tilted
    dz / forearm length); palm facing down. The elbow goes where the arm puts it."""
    p = "R" if S == "Right" else "L"
    y = y_front + _forearm_radius(kin, S) + REACH_CLEAR
    L = _forearm_len(kin, S)
    sx = 1.0 if x_elbow < 0 else -1.0
    kin.fk(kin.m.qpos0)
    a_l = kin.local(f"{S}ForeArm", kin.d.xpos[kin.m.body(f"{S}Hand").id])
    tasks = [(f"{S}ForeArm", 0.5 * a_l, np.array([x_elbow + sx * 0.5 * L, y, z]), 1.0)]
    d_w = np.array([sx, 0.0, dz / max(L, 1e-6)])
    hb, _, n_l = _palm(kin, S)
    q = kin.solve(q, _arm_joints(p), tasks + [("rot", f"{S}ForeArm", a_l / np.linalg.norm(a_l), d_w, 0.5),
                                              ("rot", hb, n_l, (0, 0, -1), 0.1)], iters=400)
    notes[f"{tag}_ik_err_mm"] = round(_ik_err(kin, q, tasks) * 1000, 1)
    kin.fk(q)
    a = kin.d.xmat[kin.m.body(f"{S}ForeArm").id].reshape(3, 3) @ a_l
    notes[f"{tag}_dir_err_deg"] = round(float(np.degrees(np.arccos(np.clip(a @ d_w / np.linalg.norm(a) /
                                                                            np.linalg.norm(d_w), -1, 1)))), 1)
    return q


def _forearm_surface(kin: _Kin, q, S: str, frac: float, direction) -> tuple[str, np.ndarray]:
    """(body, local point) on side S's forearm surface `frac` of the way from the elbow to the wrist, hit along
    `direction` (world)."""
    return f"{S}ForeArm", _surface(kin, q, f"{S}ForeArm", f"{S}Hand", frac, direction)


def _p_reach_forearm(scene, kin, q0, ctrl):
    """Right palm pressed down on the left forearm, the left forearm across the belly by IK (hand open, past the
    midline to the right), the target REACH_FRAC from the left elbow."""
    notes: dict = {}
    kin.fk(q0)
    zc = float(kin.d.xpos[kin.m.body("Spine2").id][2])
    front = _front_point(kin, q0, ("Spine1", "Spine2", "Hips"), 0.0, zc)
    yf = float(front[1]) if front is not None else float(kin.d.xpos[kin.m.body("Spine2").id][1]) + 0.12
    xs = float(kin.d.xpos[kin.m.body("LeftArm").id][0])
    q = _forearm_across(scene, kin, q0, "Left", zc, yf, 0.9 * xs, notes, "left_forearm")
    li = _act_idx(scene, _arm_joints("L"))
    w = _ctrl_with(ctrl, kin.actlen(q), li)
    _hand_open(scene, w, "L")
    tgt = _forearm_surface(kin, q, "Left", REACH_FRAC, (0, 0, -1))
    q_l, w_l = _lift_hand(scene, kin, q, w, "Right", notes)
    q_a, c_a, c_p, idx = _press_plan(scene, kin, q_l, "Right", tgt, (0, 0, -0.05), palm_dir=(0, 0, -1),
                                     elbow=(0.16, 0.14, -0.20), approach=0.08)
    hb, hl, _ = _palm(kin, "Right")
    kin.fk(q)
    notes["right_palm_ik_err_mm"] = round(_ik_err(kin, q_a, [(hb, hl, kin.point(*tgt) + [0, 0, 0.08], 1.0)]) * 1000, 1)
    w1 = _ctrl_with(w_l, c_a, idx)
    return StressPlan([_apart_waypoint(scene, kin, q0, ctrl, "Left"), w, w_l, w1, _ctrl_with(w1, c_p, idx)],
                      ["RightHand", "LeftForeArm"], [(("RightHand",), ("LeftForeArm",))], notes=notes)


def _p_reach_opposite_chest(scene, kin, q0, ctrl):
    """Right palm pressed on the left upper chest: the target on the chest's front surface (ray cast) 0.4 of the way
    from the midline to the left shoulder joint, 0.12 m below it; palm normal into the chest; the clavicle may
    protract."""
    notes: dict = {}
    kin.fk(q0)
    ls = kin.d.xpos[kin.m.body("LeftArm").id]
    x, z = 0.4 * float(ls[0]), float(ls[2]) - 0.12
    hit = _front_point(kin, q0, ("Chest", "Spine2"), x, z)
    tb = "Chest"
    if hit is None:
        notes["no_surface"] = True
        hit = np.array([x, float(kin.d.xpos[kin.m.body("Chest").id][1]) + 0.12, z])
    loc = kin.local(tb, hit)
    q, w0 = _other_hand_aside(scene, kin, q0, ctrl, "Left", notes)
    q_l, w_l = _lift_hand(scene, kin, q, w0, "Right", notes)
    q_a, c_a, c_p, idx = _press_plan(scene, kin, q_l, "Right", (tb, loc), (0, -0.06, 0), palm_dir=(0, -1, 0),
                                     elbow=(0.02, 0.20, -0.22), approach=0.10, extra_joints=("R_clav_prot",))
    hb, hl, _ = _palm(kin, "Right")
    notes["right_palm_ik_err_mm"] = round(_ik_err(kin, q_a, [(hb, hl, hit + [0, 0.10, 0], 1.0)]) * 1000, 1)
    w1 = _ctrl_with(w_l, c_a, idx)
    wa = notes.pop("_w_apart")
    return StressPlan([wa, w0, w_l, w1, _ctrl_with(w1, c_p, idx)], ["RightHand", "Chest"],
                      [(("RightHand",), ("Chest",))], notes=notes)


def _p_reach_opposite_shoulder(scene, kin, q0, ctrl):
    """Right palm pressed on the front of the left shoulder: the target on the front surface (ray cast on the left
    clavicle, upper arm and chest colliders) 3 cm medial of the left shoulder joint and 2 cm below it; palm into it."""
    notes: dict = {}
    kin.fk(q0)
    ls = kin.d.xpos[kin.m.body("LeftArm").id]
    x, z = float(ls[0]) + 0.03, float(ls[2]) - 0.02
    hit = _front_point(kin, q0, ("LeftShoulder", "LeftArm", "Chest"), x, z)
    if hit is None:
        notes["no_surface"] = True
        hit = np.array([x, float(ls[1]) + 0.08, z])
    kin.fk(q0)
    tb = min(("LeftShoulder", "LeftArm", "Chest"), key=lambda b: float(np.linalg.norm(hit - kin.d.xpos[kin.m.body(b).id])))
    loc = kin.local(tb, hit)
    q, w0 = _other_hand_aside(scene, kin, q0, ctrl, "Left", notes)
    q_l, w_l = _lift_hand(scene, kin, q, w0, "Right", notes, up=0.25)
    q_a, c_a, c_p, idx = _press_plan(scene, kin, q_l, "Right", (tb, loc), (0, -0.05, 0), palm_dir=(0, -1, 0),
                                     elbow=(0.05, 0.22, -0.12), approach=0.10, extra_joints=("R_clav_prot",))
    hb, hl, _ = _palm(kin, "Right")
    notes["right_palm_ik_err_mm"] = round(_ik_err(kin, q_a, [(hb, hl, hit + [0, 0.10, 0], 1.0)]) * 1000, 1)
    notes["target_body"] = tb
    w1 = _ctrl_with(w_l, c_a, idx)
    wa = notes.pop("_w_apart")
    return StressPlan([wa, w0, w_l, w1, _ctrl_with(w1, c_p, idx)], ["RightHand", "LeftShoulder"],
                      [(("RightHand",), ("LeftShoulder", "LeftArm", "Chest"))], notes=notes)


def _hands_apart(kin: _Kin, q, S: str) -> np.ndarray:
    """Unit direction (world) from the other hand's nearest geom to side S's nearest geom (their closest pair at q):
    moving S's hand along it separates two resting hands that touch (the seated start can put the fingertips on each
    other)."""
    m = kin.m
    kin.fk(q)
    O = "Left" if S == "Right" else "Right"
    mine = [g for g in range(m.ngeom) if body_name(m, m.geom_bodyid[g]).startswith(f"{S}Hand")
            and (m.geom_contype[g] or m.geom_conaffinity[g])]
    other = [g for g in range(m.ngeom) if body_name(m, m.geom_bodyid[g]).startswith(f"{O}Hand")
             and (m.geom_contype[g] or m.geom_conaffinity[g])]
    best, ft = (np.inf, None), np.zeros(6)
    for a in mine:
        for b in other:
            dd = mujoco.mj_geomDistance(m, kin.d, a, b, 0.05, ft)
            if dd < best[0]:
                best = (dd, ft.copy())
    if best[1] is None:
        return np.array([1.0 if S == "Right" else -1.0, 0.0, 0.0])
    v = best[1][:3] - best[1][3:]                         # from the other hand's point to mine
    if best[0] < 0:
        v = -v                                            # penetrating: the witness segment points the other way
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([1.0 if S == "Right" else -1.0, 0.0, 0.0])


def _apart_waypoint(scene, kin: _Kin, q, ctrl, S: str = "Left") -> np.ndarray:
    """ctrl with both hands moved 3 cm apart sideways (right +x, left -x: the seated start can rest the fingertips on
    each other at the midline, intertwined) and 1 cm up."""
    out = np.array(ctrl, float)
    for side, sx in (("Right", 1.0), ("Left", -1.0)):
        p = "R" if side == "Right" else "L"
        kin.fk(q)
        wr = kin.d.xpos[kin.m.body(f"{side}Hand").id].copy()
        q1 = kin.solve(q, _arm_joints(p), [(f"{side}Hand", np.zeros(3), wr + np.array([sx * 0.03, 0.0, 0.01]), 1.0)])
        out = _ctrl_with(out, kin.actlen(q1), _act_idx(scene, _arm_joints(p)))
    return out


def _other_hand_aside(scene, kin: _Kin, q, ctrl, S: str, notes: dict):
    """Side S's hand moved out of the way: first 3 cm off the other hand along their contact normal (hands touching at
    the seated start), then its wrist 10 cm further out (away from the midline) and 6 cm up from its resting place,
    palm down. Returns (q, ctrl) of the final step and sets notes; the first step is returned as notes["_w_apart"]."""
    p = "R" if S == "Right" else "L"
    kin.fk(q)
    wr = kin.d.xpos[kin.m.body(f"{S}Hand").id].copy()
    sx = 1.0 if S == "Right" else -1.0
    hb, _, n_l = _palm(kin, S)
    idx = _act_idx(scene, _arm_joints(p))
    notes["_w_apart"] = _apart_waypoint(scene, kin, q, ctrl)
    q1 = q
    tasks = [(f"{S}Hand", np.zeros(3), wr + np.array([sx * 0.10, 0.0, 0.06]), 1.0)]
    q2 = kin.solve(q1, _arm_joints(p), tasks + [("rot", hb, n_l, (0, 0, -1), 0.2)])
    notes[f"{S.lower()}_aside_ik_err_mm"] = round(_ik_err(kin, q2, tasks) * 1000, 1)
    return q2, _ctrl_with(ctrl, kin.actlen(q2), idx)


def _lift_hand(scene, kin: _Kin, q, ctrl, S: str, notes: dict, up: float = 0.15):
    """Side S's hand lifted `up` off its resting place (and 5 cm towards the body), before it crosses over."""
    p = "R" if S == "Right" else "L"
    kin.fk(q)
    wr = kin.d.xpos[kin.m.body(f"{S}Hand").id].copy()
    tasks = [(f"{S}Hand", np.zeros(3), wr + np.array([0.0, -0.05, up]), 1.0)]
    q2 = kin.solve(q, _arm_joints(p), tasks)
    notes[f"{S.lower()}_lift_ik_err_mm"] = round(_ik_err(kin, q2, tasks) * 1000, 1)
    idx = _act_idx(scene, _arm_joints(p))
    return q2, _ctrl_with(ctrl, kin.actlen(q2), idx)


def _p_reach_arms_crossed(scene, kin, q0, ctrl):
    """Arms folded: the left forearm across the belly, the right one in front of and above it (both by IK); the right
    palm pressed down on the left forearm near the left elbow, the left palm up on the right forearm near the right
    elbow."""
    notes: dict = {}
    kin.fk(q0)
    zc = float(kin.d.xpos[kin.m.body("Spine2").id][2])
    front = _front_point(kin, q0, ("Spine1", "Spine2", "Hips"), 0.0, zc)
    yf = float(front[1]) if front is not None else float(kin.d.xpos[kin.m.body("Spine2").id][1]) + 0.12
    xs = abs(float(kin.d.xpos[kin.m.body("LeftArm").id][0]))
    q = _forearm_across(scene, kin, q0, "Left", zc, yf, -0.9 * xs, notes, "left_forearm")
    rl = _forearm_radius(kin, "Left")
    q = _forearm_across(scene, kin, q, "Right", zc + 0.05, yf + 2 * rl + 0.01, 0.9 * xs, notes, "right_forearm")
    idx_all = _act_idx(scene, _arm_joints("R") + _arm_joints("L"))
    w0 = _ctrl_with(ctrl, kin.actlen(q), idx_all)
    w1, w2 = np.array(w0), np.array(w0)
    for S, O, push, pd, el in (("Right", "Left", (0, 0, -0.05), (0, 0, -1), (0.16, 0.12, -0.22)),
                               ("Left", "Right", (0, 0, 0.05), (0, 0, 1), (-0.16, 0.10, -0.24))):
        tgt = _forearm_surface(kin, q, O, 0.25, pd)
        q_a, c_a, c_p, idx = _press_plan(scene, kin, q, S, tgt, push, palm_dir=pd, elbow=el, approach=0.05)
        hb, hl, _ = _palm(kin, S)
        kin.fk(q)
        tw = kin.point(*tgt) - 0.05 * np.asarray(pd, float)
        notes[f"{S.lower()}_palm_ik_err_mm"] = round(_ik_err(kin, q_a, [(hb, hl, tw, 1.0)]) * 1000, 1)
        w1, w2 = _ctrl_with(w1, c_a, idx), _ctrl_with(w2, c_p, idx)
    return StressPlan([_apart_waypoint(scene, kin, q0, ctrl, "Left"), w0, w1, w2], ["RightForeArm", "LeftForeArm"],
                      [(("RightHand",), ("LeftForeArm",)), (("LeftHand",), ("RightForeArm",)),
                       (("RightForeArm",), ("LeftForeArm",))], notes=notes)


# Cross-body reaches (not in the 18-pose stress set): the intended contact's distance at the end of the hold says
# whether the hand gets there. hand_on_opposite_chest (c000-scripted, kept for comparison) and the plans above.
REACH_POSES: dict[str, Callable] = {"hand_on_opposite_chest": _p_hand_on_opposite_chest,
                                    "reach_forearm": _p_reach_forearm, "reach_opposite_chest": _p_reach_opposite_chest,
                                    "reach_opposite_shoulder": _p_reach_opposite_shoulder,
                                    "reach_arms_crossed": _p_reach_arms_crossed}


def stress_targets(scene, name: str, q0: np.ndarray, ctrl0: np.ndarray, seed: int = 0) -> StressPlan:
    """The StressPlan of a named stress pose (or 'random_<k>': random targets inside the ranges, legs half way so the
    body stays seated), from the state q0 / ctrl0."""
    ctrl = np.array(ctrl0, float)
    kin = _Kin(scene)
    if name.startswith("random"):
        k = int(name.split("_")[1]) if "_" in name else 0
        rng = np.random.default_rng(1000 + seed + k)
        m = scene.model
        lo, hi = scene.ctrlrange[:, 0].copy(), scene.ctrlrange[:, 1].copy()
        for i in range(m.nu):                        # joint actuators: inside the joint range
            if scene.actuator_joint[i] >= 0:
                jr = scene.joint_ranges[scene.actuator_joint[i]]
                lo[i], hi[i] = max(lo[i], jr[0]), min(hi[i], jr[1])
        ctrl = rng.uniform(lo, hi)
        legs = _act_idx(scene, [f"{p}_{j}" for p in "RL" for j in ("hip", "knee", "ankle", "toe")])
        ctrl[legs] = ctrl0[legs] + 0.5 * (ctrl[legs] - ctrl0[legs])     # keep the seat
        return StressPlan([ctrl], ["RightHand", "LeftHand"], [])
    return {**STRESS_POSES, **REACH_POSES}[name](scene, kin, np.array(q0, float), ctrl)


TRUNK = ("Hips", "Spine1", "Spine2", "Chest")


def _arm_trunk(pair: str) -> bool:
    """A body pair 'A-B' between an arm (upper arm, forearm, hand and its pads) and the trunk."""
    a, b = pair.split("-")
    arm = lambda n: n.startswith(("RightArm", "LeftArm", "RightForeArm", "LeftForeArm", "RightHand", "LeftHand"))
    return (a in TRUNK and arm(b)) or (b in TRUNK and arm(a))


def _match(name: str, prefixes) -> bool:
    return any(name.startswith(p) for p in prefixes)


def run_stress(scene, name: str, ramp_s: float = 1.0, hold_s: float = 1.0, ps: PairSet | None = None,
               sample: int = STRESS_SAMPLE, keep_state: bool = False, seed: int = 0) -> dict:
    """Drive the settled seated body to a stress pose (minimum-jerk ramp of the PD targets, then hold) and measure the
    deepest penetration of non-adjacent human pairs: checked (beyond any allowance, and raw), excluded, hand-hand;
    the 5 deepest body pairs with their depth at the start; stability while holding (max joint speed over the last
    0.3 s, skeletal hinges and pad joints separately); solver iterations and wall time per step."""
    from hoigenbench.sim.env import physics_step, set_channels
    m = scene.model
    ps = pair_set(m, getattr(scene.body, "exclude_source", None)) if ps is None else ps
    q0, v0, c0 = scene.initial_state()
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, c0
    set_channels(m)
    mujoco.mj_forward(m, d)
    plan = stress_targets(scene, name, q0, c0, seed=seed)
    focus = plan.focus
    idx = np.nonzero(ps.mask(adjacent=False) & ~ps.superseded)[0]
    allow = ps.allowance[idx]
    chk, hh = ps.checked[idx], ps.hand_hand[idx]
    soft_pair = _soft_pairs(m, ps)[idx]          # soft explicit pairs (arm / leg vs trunk, neck vs clavicles)
    pair_of = np.array([ps.body_pair(k) for k in idx], dtype=object)
    dt = m.opt.timestep
    n_seg = int(round(ramp_s / dt))
    n_ramp, n_hold = n_seg * len(plan.waypoints), int(round(hold_s / dt))
    wps = [np.array(c0, float)] + [np.asarray(w, float) for w in plan.waypoints]
    hb = set(human_body_ids(m).tolist())
    hinges = [j for j in range(m.njnt) if m.jnt_bodyid[j] in hb and int(m.jnt_type[j]) in
              (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))]
    pad_j = np.array([m.jnt_dofadr[j] for j in hinges if is_pad_name(body_name(m, m.jnt_bodyid[j]))], np.int64)
    skel_j = np.array([m.jnt_dofadr[j] for j in hinges if not is_pad_name(body_name(m, m.jnt_bodyid[j]))], np.int64)
    dist0 = signed_distances(m, d, ps.g1[idx], ps.g2[idx])
    init = {}
    for j in np.nonzero(dist0 < 0)[0]:
        kk = (pair_of[j], bool(chk[j]))                 # a body pair may mix checked and excluded geom pairs
        init[kk] = max(init.get(kk, 0.0), float(-dist0[j]))
    per: dict[str, dict] = {}
    niter, wall, hold_s_, hold_p, hold_rms, hold_q = [], 0.0, [], [], [], []
    skel_q = np.array([m.jnt_qposadr[j] for j in hinges if not is_pad_name(body_name(m, m.jnt_bodyid[j]))], np.int64)
    worst_state = None
    is_at = np.array([_arm_trunk(pn) for pn in pair_of], bool)
    at_worst = (0.0, None)                      # deepest raw arm-trunk collider overlap and the qpos there
    junction: dict = {}                         # deepest raw overlap of the excluded shoulder-junction geoms, per side
    for i in range(n_ramp + n_hold):
        seg = min(i // n_seg, len(wps) - 2)
        s = min(1.0, (i + 1 - seg * n_seg) / n_seg)
        s = s * s * s * (10 - 15 * s + 6 * s * s)
        d.ctrl[:] = wps[seg] + s * (wps[seg + 1] - wps[seg])
        t0 = time.perf_counter()
        physics_step(m, d, scene.root_dof, scene.hooks)
        wall += time.perf_counter() - t0
        niter.append(int(d.solver_niter[0]))
        if not np.isfinite(d.qpos).all():
            return {"pose": name, "focus": focus, "error": "blew up", "t": (i + 1) * dt}
        if i >= n_ramp + n_hold - int(0.3 / dt):
            hold_s_.append(float(np.abs(d.qvel[skel_j]).max()))
            hold_rms.append(d.qvel[skel_j].copy())
            hold_q.append(d.qpos[skel_q].copy())
            if len(pad_j):
                hold_p.append(float(np.abs(d.qvel[pad_j]).max()))
        if (i + 1) % sample:
            continue
        dist = signed_distances(m, d, ps.g1[idx], ps.g2[idx])
        t = round((i + 1) * dt, 3)
        if is_at.any() and -dist[is_at].min() > at_worst[0]:
            at_worst = (float(-dist[is_at].min()), d.qpos.copy())
        if (i + 1) % (5 * sample) == 0:
            for S_, v_ in _junction_raw(m, d).items():
                if v_["raw_mm"] > junction.get(S_, {"raw_mm": -1.0})["raw_mm"]:
                    junction[S_] = {**v_, "t": t}
        for j in np.nonzero(dist < 0)[0]:
            n = pair_of[j]
            kk = (n, bool(chk[j]))
            raw, bey = float(-dist[j]), float(-dist[j] - allow[j])
            e = per.get(kk)
            if e is None:
                e = per[kk] = {"pair": n, "checked": bool(chk[j]), "soft": bool(soft_pair[j]),
                               "hand_hand": bool(hh[j]), "raw_mm": 0.0,
                               "beyond_mm": 0.0, "hold_mm": 0.0, "allowance_mm": 0.0, "t": None,
                               "initial_mm": round(init.get(kk, 0.0) * 1000, 3)}
            e["allowance_mm"] = max(e["allowance_mm"], round(float(allow[j]) * 1000, 3))
            if raw * 1000 > e["raw_mm"]:
                e["raw_mm"] = round(raw * 1000, 3)
            if bey * 1000 > e["beyond_mm"]:
                e["beyond_mm"], e["t"] = round(bey * 1000, 3), t
            if i >= n_ramp + n_hold - int(0.5 / dt) and bey * 1000 > e["hold_mm"]:
                e["hold_mm"] = round(bey * 1000, 3)     # steady: the last 0.5 s of the hold
            e["severity_mm"] = e["beyond_mm"] if e["checked"] else round(max(0.0, e["raw_mm"] - e["initial_mm"]), 3)
        if keep_state:
            w = max([float(-dist[j] - allow[j]) for j in range(len(idx)) if chk[j]] + [0.0])
            wx = max([float(-dist[j]) - init.get((pair_of[j], False), 0.0) for j in range(len(idx)) if not chk[j]]
                     + [0.0])
            w = max(w, wx)
            if worst_state is None or w > worst_state[0]:
                worst_state = (w, d.qpos.copy(), t)

    # the intended contacts at the end of the hold: min signed distance (raw, and beyond any allowance)
    intent = []
    bn = ps.names["body"]
    for A, B in plan.intent:
        sel = [k for k in range(len(ps)) if ps.b1[k] != ps.b2[k] and ps.checked[k] and not ps.superseded[k] and
               ((_match(bn[int(ps.b1[k])], A) and _match(bn[int(ps.b2[k])], B)) or
                (_match(bn[int(ps.b2[k])], A) and _match(bn[int(ps.b1[k])], B)))]
        if not sel:
            continue
        sel = np.array(sel)
        dd = signed_distances(m, d, ps.g1[sel], ps.g2[sel], dmax=0.5)
        j = int(np.argmin(dd))
        bey = dd + ps.allowance[sel]
        intent.append({"pair": ps.body_pair(sel[j]), "dist_mm": round(float(dd[j]) * 1000, 3),
                       "beyond_allowance_mm": round(float(-bey.min()) * 1000, 3) if bey.min() < 0 else 0.0,
                       "touching": bool(dd[j] < 0.001), "checked": bool(ps.checked[sel[j]])})

    def worst(sel, key):
        c = [e for e in per.values() if sel(e)]
        if not c:
            return {"depth_mm": 0.0, "pair": None, "t": None}
        e = max(c, key=lambda e: e[key])
        return {"depth_mm": e[key], "pair": e["pair"], "t": e["t"], "allowance_mm": e["allowance_mm"],
                "initial_mm": e["initial_mm"]}

    out = {"pose": name, "focus": focus, "error": None, **({"plan": plan.notes} if plan.notes else {}),
           # checked = the rigid explicit pairs (beyond any allowance); soft pairs compress by design: reported as
           # their raw depth ("soft", "soft_hold")
           "checked": worst(lambda e: e["checked"] and not e["soft"], "beyond_mm"),
           "checked_raw": worst(lambda e: e["checked"] and not e["soft"], "raw_mm"),
           "hand_hand": worst(lambda e: e["checked"] and e["hand_hand"], "beyond_mm"),
           "checked_hold": worst(lambda e: e["checked"] and not e["soft"], "hold_mm"),
           "soft": worst(lambda e: e["checked"] and e["soft"], "raw_mm"),
           "soft_hold": worst(lambda e: e["checked"] and e["soft"], "hold_mm"),
           "hand_hand_hold": worst(lambda e: e["checked"] and e["hand_hand"], "hold_mm"),
           "excluded": worst(lambda e: not e["checked"], "raw_mm"),
           "excluded_growth": worst(lambda e: not e["checked"], "severity_mm"),
           "arm_trunk": worst(lambda e: _arm_trunk(e["pair"]), "severity_mm"),
           "arm_trunk_raw": worst(lambda e: _arm_trunk(e["pair"]), "raw_mm"),     # no allowance subtracted
           "top": sorted(per.values(), key=lambda e: -e.get("severity_mm", 0.0))[:6],
           "intent": intent,
           "hold_qvel_max": round(float(max(hold_s_)) if hold_s_ else 0.0, 4),
           "hold_qvel_rms": round(float(np.sqrt(np.mean(np.square(hold_rms), axis=0)).max()) if hold_rms else 0.0, 4),
           "hold_jitter_deg": round(_jitter_deg(hold_q), 4),
           "hold_pad_qvel_max": round(float(max(hold_p)) if hold_p else 0.0, 4),
           "solver_iter_mean": round(float(np.mean(niter)), 2), "solver_iter_max": int(np.max(niter)),
           "ms_per_step": round(1000 * wall / (n_ramp + n_hold), 4)}
    out["arm_trunk_skin"] = _skin_depths(scene, d, at_worst[1])
    out["shoulder_junction_raw"] = junction
    if keep_state and worst_state is not None:
        out["worst_qpos"], out["worst_t"] = worst_state[1], worst_state[2]
    return out


def _skin_depths(scene, d, q_worst) -> dict:
    """Arm skin inside the trunk skin (colliders.posed_skin / skin_overlap: the subject's skin by linear blend skinning
    on the link poses, no tissue deformation), mm, each side, at the end of the hold and at the frame of the deepest
    raw arm-trunk collider overlap. {} when the subject has no skin."""
    from . import colliders as C
    try:
        sk = C.skin(scene.body.subject)
    except (FileNotFoundError, KeyError):
        return {}
    m = scene.model
    out = {}
    dd = mujoco.MjData(m)
    for tag, q in (("end", d.qpos.copy()), ("worst_collider_frame", q_worst)):
        if q is None:
            continue
        dd.qpos[:] = q
        mujoco.mj_kinematics(m, dd)
        V = C.posed_skin(sk, m, dd)
        out[tag] = {S: C.skin_overlap(sk, V, S, shoulder=dd.xpos[m.body(f"{S}Arm").id])["depth_mm"]
                    for S in ("Right", "Left")}
    return out


def arm_rest_force(scene, abd_deg: float, side: str = "Right", flex_deg: float = 0.0, elbow_deg: float = 70.0,
                   ramp_s: float = 1.0, hold_s: float = 1.0, rot_deg: float = 0.0, wrist_flex_deg: float = 0.0,
                   wrist_dev_deg: float = 0.0) -> dict:
    """A relaxed arm hanging at the side (an external review's free pose: shoulder flexion 0, abduction `abd_deg`, rotation
    0, elbow 70 deg, forearm and wrist neutral) driven from the seated start and held: the normal force of the upper arm
    (and forearm) against the trunk links at the end of the hold (N, averaged over the last 0.2 s), and the deepest raw
    overlap of their colliders (mm, no allowance subtracted). A relaxed arm resting on the flank should press a few N."""
    from hoigenbench.sim.env import physics_step, set_channels
    m = scene.model
    q0, v0, c0 = scene.initial_state()
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, c0
    set_channels(m)
    mujoco.mj_forward(m, d)
    p = "R" if side == "Right" else "L"
    tgt = dict(zip(_arm_joints(p), np.deg2rad([flex_deg, abd_deg, rot_deg, elbow_deg, 0.0, wrist_flex_deg,
                                               wrist_dev_deg])))
    c1 = np.array(c0, float)
    for n, v in tgt.items():
        i = scene.actuator_names.index(n)
        c1[i] = np.clip(v, *scene.ctrlrange[i])
    trunk_b = {m.body(b).id for b in TRUNK_PROXY_LINKS}
    arm_b = {m.body(f"{side}{b}").id for b in ("Arm", "ForeArm")}
    g_arm = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm_b and (m.geom_contype[g] or m.geom_conaffinity[g])]
    g_tr = [g for g in range(m.ngeom) if m.geom_bodyid[g] in trunk_b and (m.geom_contype[g] or m.geom_conaffinity[g])]
    ga, gb = np.array([a for a in g_arm for _ in g_tr]), np.array([b for _ in g_arm for b in g_tr])
    n1, n2 = int(ramp_s / m.opt.timestep), int(hold_s / m.opt.timestep)
    f6, forces, per = np.zeros(6), [], {}
    for i in range(n1 + n2):
        s_ = min(1.0, (i + 1) / n1)
        d.ctrl[:] = c0 + s_ * s_ * s_ * (10 - 15 * s_ + 6 * s_ * s_) * (c1 - c0)
        physics_step(m, d, scene.root_dof, scene.hooks)
        if i >= n1 + n2 - int(0.2 / m.opt.timestep):
            f = 0.0
            for k, c in enumerate(d.contact[:d.ncon]):
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if c.efc_address >= 0 and ((b1 in arm_b and b2 in trunk_b) or (b2 in arm_b and b1 in trunk_b)):
                    mujoco.mj_contactForce(m, d, k, f6)
                    f += f6[0]
                    if i == n1 + n2 - 1:
                        key = f"{geom_name(m, c.geom1)}-{geom_name(m, c.geom2)}"
                        per[key] = per.get(key, 0.0) + float(f6[0])
            forces.append(f)
    dist = signed_distances(m, d, ga, gb)
    j = int(np.argmin(dist))
    ang = {n: round(float(np.degrees(d.qpos[m.jnt_qposadr[m.joint(n).id]])), 1) for n in _arm_joints(p)[:4]}
    return {"abd_deg": abd_deg, "junction": _junction_raw(m, d).get(side), "force_N": round(float(np.mean(forces)), 2),
            "forces_N": {k: round(v, 1) for k, v in sorted(per.items(), key=lambda kv: -kv[1])[:4]},
            "raw_overlap_mm": round(float(max(0.0, -dist[j])) * 1000, 2),
            "pair": f"{geom_name(m, int(ga[j]))}-{geom_name(m, int(gb[j]))}", "reached_deg": ang}


def arm_lower_front(scene, side: str = "Right", flex_from: float = 165.0, flex_to: float = 60.0, abd: float = 10.0,
                    ramp_s: float = 2.0, hold_s: float = 1.0) -> dict:
    """A straight arm lowered in front of the body (an external review's palm-on-table protocol): shoulder flexion from
    `flex_from` to `flex_to` deg at abduction `abd`, elbow 0, rotation 0, forearm and wrist neutral; first raised to
    flex_from (1 s), then lowered (ramp_s) and held. Returns the flexion reached, the hand's height, and the arm-trunk
    contact force and raw collider overlap at the end. It should reach flex_to unless the skin really meets the chest."""
    from hoigenbench.sim.env import physics_step, set_channels
    m = scene.model
    q0, v0, c0 = scene.initial_state()
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, c0
    set_channels(m)
    mujoco.mj_forward(m, d)
    p = "R" if side == "Right" else "L"
    names = _arm_joints(p)

    def ctrl_at(flex):
        c = np.array(c0, float)
        for n, v in zip(names, np.deg2rad([flex, abd, 0.0, 0.0, 0.0, 0.0, 0.0])):
            i = scene.actuator_names.index(n)
            c[i] = np.clip(v, *scene.ctrlrange[i])
        return c
    up, down = ctrl_at(flex_from), ctrl_at(flex_to)
    trunk_b = {m.body(b).id for b in TRUNK_PROXY_LINKS}
    arm_b = {m.body(f"{side}{b}").id for b in ("Arm", "ForeArm", "Hand")}
    seq = [(c0, up, 1.0), (up, down, ramp_s), (down, down, hold_s)]
    f6, per = np.zeros(6), {}
    for a, b, T in seq:
        n = int(T / m.opt.timestep)
        for i in range(n):
            s_ = (i + 1) / n
            s_ = s_ * s_ * s_ * (10 - 15 * s_ + 6 * s_ * s_)
            d.ctrl[:] = a + s_ * (b - a)
            physics_step(m, d, scene.root_dof, scene.hooks)
    for k, c in enumerate(d.contact[:d.ncon]):
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if c.efc_address >= 0 and ((b1 in arm_b and b2 in trunk_b) or (b2 in arm_b and b1 in trunk_b)):
            mujoco.mj_contactForce(m, d, k, f6)
            key = f"{geom_name(m, c.geom1)}-{geom_name(m, c.geom2)}"
            per[key] = per.get(key, 0.0) + float(f6[0])
    g_arm = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm_b and (m.geom_contype[g] or m.geom_conaffinity[g])]
    g_tr = [g for g in range(m.ngeom) if m.geom_bodyid[g] in trunk_b and (m.geom_contype[g] or m.geom_conaffinity[g])]
    ga, gb = np.array([x for x in g_arm for _ in g_tr]), np.array([y for _ in g_arm for y in g_tr])
    dist = signed_distances(m, d, ga, gb)
    j = int(np.argmin(dist))
    return {"junction": _junction_raw(m, d).get(side),
            "flex_reached_deg": round(float(np.degrees(d.qpos[m.jnt_qposadr[m.joint(f"{p}_shoulder_flex").id]])), 1),
            "hand_z": round(float(d.xpos[m.body(f"{side}Hand").id][2]), 3),
            "force_N": round(sum(per.values()), 1), "forces_N": {k: round(v, 1) for k, v in sorted(
                per.items(), key=lambda kv: -kv[1])[:4]},
            "raw_overlap_mm": round(float(max(0.0, -dist[j])) * 1000, 2),
            "pair": f"{geom_name(m, int(ga[j]))}-{geom_name(m, int(gb[j]))}"}


def _soft_pairs(model, ps: "PairSet") -> np.ndarray:
    """(len(ps),) bool: checked through a soft explicit pair (SOFT_* / ARM_SOFT_* classes: impedance at contact well
    below V3_SOLIMP's)."""
    out = np.zeros(len(ps), bool)
    if not model.npair:
        return out
    key = {(min(int(a), int(b)), max(int(a), int(b))): i for i, (a, b) in
           enumerate(zip(model.pair_geom1[:model.npair], model.pair_geom2[:model.npair]))}
    for k in np.nonzero(ps.mechanism == "pair")[0]:
        i = key.get((min(int(ps.g1[k]), int(ps.g2[k])), max(int(ps.g1[k]), int(ps.g2[k]))))
        out[k] = i is not None and model.pair_solimp[i, 0] < V3_SOLIMP[0] - 0.05
    return out


def _jitter_deg(Q) -> float:
    """Largest joint-angle wobble (deg): the std of each joint's angle over the window after removing a linear trend
    (a slow settle is not jitter)."""
    if len(Q) < 3:
        return 0.0
    Q = np.asarray(Q)
    t = np.arange(len(Q))[:, None]
    A = np.hstack([t, np.ones_like(t)])
    res = Q - A @ np.linalg.lstsq(A, Q, rcond=None)[0]
    return float(np.degrees(res.std(axis=0)).max())


def render_state(scene, qpos, focus: list[str], path: str | Path, size=(640, 480), azimuth: float = -60.0,
                 elevation: float = -20.0, distance: float = 0.45, highlight: tuple[str, str] | None = None,
                 title: str | None = None) -> None:
    """A PNG of the body in `qpos` (MUJOCO_GL=egl): a free camera in front of the subject (it faces +y; azimuth -90 =
    straight in front, -60 = front-right) looking at the focus bodies; with `highlight`, the two bodies of the worst
    pair are drawn opaque red / blue and the rest of the body translucent."""
    import imageio.v3 as iio
    from hoigenbench.report.render import Renderer
    m = scene.model
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    look = np.mean([d.xpos[m.body(b).id] for b in focus], axis=0)
    rgba = m.geom_rgba.copy()
    if highlight is not None:
        hb = human_body_ids(m)
        hg = np.isin(m.geom_bodyid, hb)
        m.geom_rgba[hg, 3] = 0.35
        for nm, col in zip(highlight, ((0.9, 0.15, 0.15, 1.0), (0.15, 0.35, 0.95, 1.0))):
            m.geom_rgba[m.geom_bodyid == m.body(nm).id] = col
    try:
        r = Renderer(m, *size)
        cam = r.free_camera(azimuth=azimuth, elevation=elevation, distance=distance, lookat=look)
        img = r.render(d, cam)
    finally:
        m.geom_rgba[:] = rgba
    if title:
        from PIL import Image, ImageDraw
        im = Image.fromarray(img)
        ImageDraw.Draw(im).text((8, 6), title, fill=(0, 0, 0))
        img = np.asarray(im)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, img)


# =================================================================================================================
# CLI: audit + stress, written for the validation page
# =================================================================================================================
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def audit_scene(scene, n_random: int = 200, seed: int = 0, extra_poses: dict | None = None) -> dict:
    """The audit of a built scene: summary, the selfcol v3 table (if any), per pair status + distances over rest,
    the seated initial pose, random poses inside the limits and `extra_poses`."""
    m = scene.model
    ps = pair_set(m, getattr(scene.body, "exclude_source", None))
    poses = {"rest": m.qpos0.copy(), "seated": scene.pose_qpos.copy()}
    q_init = scene.initial_state()[0]
    poses["seated_settled"] = q_init
    poses["random"] = random_poses(m, n_random, seed, q0=scene.pose_qpos)
    poses.update(extra_poses or {})
    dist = distance_audit(m, ps, poses)
    rows = audit_rows(ps, dist)
    # body-pair table
    bp: dict[str, dict] = {}
    for r in rows:
        key = f"{r['body1']}-{r['body2']}"
        e = bp.setdefault(key, {"body1": r["body1"], "body2": r["body2"], "status": set(), "adjacent": r["adjacent"],
                                "relation": r["relation"], "allowance_mm": 0.0, "rest_mm": np.inf,
                                "seated_mm": np.inf, "min_mm": np.inf, "min_pose": None, "n_geom_pairs": 0})
        e["n_geom_pairs"] += 1
        e["status"].add("checked" + (f":{r['mechanism']}" if r["mechanism"] else "") if r["checked"]
                        else f"excluded:{r['reason']}" + (f":{r['source']}" if r["source"] else ""))
        e["allowance_mm"] = max(e["allowance_mm"], r["allowance_mm"])
        for k in ("rest_mm", "seated_mm"):
            if r.get(k) is not None:
                e[k] = min(e[k], r[k])
        if r.get("min_mm") is not None and r["min_mm"] < e["min_mm"]:
            e["min_mm"], e["min_pose"] = r["min_mm"], r["min_pose"]
    body_pairs = []
    for e in bp.values():
        e["status"] = "+".join(sorted(e["status"]))
        for k in ("rest_mm", "seated_mm", "min_mm"):
            e[k] = None if not np.isfinite(e[k]) else round(float(e[k]), 2)
        body_pairs.append(e)
    body_pairs.sort(key=lambda e: (e["status"], e["min_mm"] if e["min_mm"] is not None else 1e9))
    spec = getattr(scene.body, "selfcol", None)
    return {"options": scene.spec.get("body"), "summary": summary(ps), "n_human_geoms": int(len(set(ps.g1) | set(ps.g2))),
            "filterparent": _filterparent_on(m),
            "poses": {k: (int(np.atleast_2d(v).shape[0])) for k, v in poses.items()},
            "selfcol_v3_table": spec.table if spec is not None else None,
            "selfcol_v3_params": spec.params if spec is not None else None,
            "body_pairs": body_pairs, "geom_pairs": rows}


def stress_all(scene, names: list[str], n_random: int = 6, ramp_s: float = 1.0, hold_s: float = 1.0,
               keep_state: bool = False) -> list[dict]:
    ps = pair_set(scene.model, getattr(scene.body, "exclude_source", None))
    out = []
    for n in list(names) + [f"random_{k}" for k in range(n_random)]:
        t0 = time.perf_counter()
        r = run_stress(scene, n, ramp_s=ramp_s, hold_s=hold_s, ps=ps, keep_state=keep_state)
        r["wall_s"] = round(time.perf_counter() - t0, 2)
        out.append(r)
    return out


def step_cost(scene, seconds: float = 2.0, ctrl=None) -> dict:
    """Wall time per physics step holding the initial state (ms), and solver iterations."""
    from hoigenbench.sim.env import physics_step, set_channels
    m = scene.model
    q0, v0, c0 = scene.initial_state()
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, (c0 if ctrl is None else ctrl)
    set_channels(m)
    mujoco.mj_forward(m, d)
    n = int(round(seconds / m.opt.timestep))
    it = []
    t0 = time.perf_counter()
    for _ in range(n):
        physics_step(m, d, scene.root_dof, scene.hooks)
        it.append(int(d.solver_niter[0]))
    w = time.perf_counter() - t0
    return {"ms_per_step": round(1000 * w / n, 4), "solver_iter_mean": round(float(np.mean(it)), 2),
            "npair": int(m.npair), "nexclude": int(m.nexclude), "ncon_end": int(d.ncon)}


CONTACT_VARIANTS = {          # human-human contact candidates compared by `variants` (V3_* = A)
    "A_tc4_d95-99": ((0.004, 1.0), (0.95, 0.99, 0.001, 0.5, 2.0)),
    "D_tc10_d95-99": ((0.01, 1.0), (0.95, 0.99, 0.001, 0.5, 2.0)),
    "G_tc10_d99-999": ((0.01, 1.0), (0.99, 0.999, 0.001, 0.5, 2.0)),
    "H_tc6_d99-999": ((0.006, 1.0), (0.99, 0.999, 0.001, 0.5, 2.0)),
    "A2_tc4_d99-999": ((0.004, 1.0), (0.99, 0.999, 0.001, 0.5, 2.0)),
    "N_k1e4_b300_d99-999": ((-10000.0, -300.0), (0.99, 0.999, 0.001, 0.5, 2.0)),   # direct stiffness / damping
}
VARIANT_POSES = ("fist", "pinch_squeeze", "hands_clasped", "arms_crossed", "hand_on_thigh")


def _brief(r: dict) -> dict:
    keys = ("checked", "checked_hold", "hand_hand", "hand_hand_hold", "excluded_growth", "arm_trunk")
    return {"pose": r["pose"], "error": r.get("error"), **{k: r[k]["depth_mm"] for k in keys if k in r},
            "hold_qvel_rms": r.get("hold_qvel_rms"), "hold_jitter_deg": r.get("hold_jitter_deg"),
            "hold_qvel_max": r.get("hold_qvel_max"),
            "solver_iter_mean": r.get("solver_iter_mean"), "ms_per_step": r.get("ms_per_step")}


def full_scene_cost(selfcol: str, seconds: float = 2.0, colliders: str = "hull") -> dict:
    """drink_water (objects and water included) holding its initial state: ms per physics step, solver iterations,
    max joint speed (a null-policy stability check of the whole scene)."""
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    t0 = time.perf_counter()
    scene = build_scene(task, overrides={"body": {**(task.spec.get("body") or {}), "selfcol": selfcol,
                                                  "colliders": colliders}})
    build = time.perf_counter() - t0
    out = step_cost(scene, seconds)
    out.update(build_s=round(build, 2), npair=int(scene.model.npair), nexclude=int(scene.model.nexclude),
               pose_allowances_mm=scene.pose_info.get("selfcol_allow_mm"))
    return out


def _update_json(path: Path, **kw) -> None:
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(_jsonable(kw))
    path.write_text(json.dumps(old, indent=1))


# =================================================================================================================
# wrist sweep (2026-11-13): the hand against its own forearm over the wrist's range
# =================================================================================================================
# A palm never touches its own forearm inside a person's wrist range. The kinematic sweep (wrist_sweep) moves each
# wrist through a grid over its joint ranges (flexion / extension x radial / ulnar deviation) with the fingers in four
# states and lists every geom pair of the hand's subtree (palm, metacarpals, phalanges, pads) against its own
# forearm's geoms that overlaps anywhere, with whether MuJoCo checks it and where contact starts. The force probe
# (wrist_force_probe) drives the wrist with the real actuators, the arm held forward, and measures the force on those
# pairs. colliders.FOREARM_WRIST_CLEAR (env HGB_FOREARM_WRIST_CLEAR) selects the forearm capsules under test.
WRIST_STEP_DEG = 5
FINGER_STATES = ("rest", "flat", "wrap", "fist")


def finger_state_q(model, q: np.ndarray, p: str, state: str) -> None:
    """Side p's ("R" | "L") finger and thumb hinges in q set to a state: rest (qpos0: extended), flat (MCPs
    hyperextended -30 deg and the ring / little CMCs at their extension limit), wrap (a cylinder grasp: MCP 50, PIP 60,
    DIP 35, CMCs 10, the thumb opposed) or fist (MCP 85, PIP 100, DIP 80, CMCs at their flexion limit, the thumb
    across the fingers)."""
    def setj(name, deg):
        j = model.joint(name).id
        lo, hi = model.jnt_range[j]
        q[model.jnt_qposadr[j]] = float(np.clip(np.deg2rad(deg), lo, hi))

    fl = {"rest": (0, 0, 0), "flat": (-30, 0, 0), "wrap": (50, 60, 35), "fist": (85, 100, 80)}[state]
    for f in ("index", "middle", "ring", "little"):
        for j, v in zip(("mcp_flex", "pip_flex", "dip_flex"), fl):
            setj(f"{p}_{f}_{j}", v)
    for f in ("ring", "little"):
        j = model.joint(f"{p}_{f}_cmc_flex").id
        lo, hi = np.rad2deg(model.jnt_range[j])
        setj(f"{p}_{f}_cmc_flex", {"rest": 0.0, "flat": lo, "wrap": 10.0, "fist": hi}[state])
    th = {"rest": {}, "flat": {},
          "wrap": {"cmc_flex": 30, "cmc_abd": 35, "cmc_opp": 40, "mcp_flex": 15, "ip_flex": 15},
          "fist": {"cmc_flex": 60, "cmc_abd": 10, "cmc_opp": 70, "mcp_flex": 50, "ip_flex": 60}}[state]
    for j, v in th.items():
        setj(f"{p}_thumb_{j}", v)


def _subtree(model, b: int) -> list[int]:
    out = [b]
    for c in range(model.nbody):
        if c != b and int(model.body_parentid[c]) == b:
            out += _subtree(model, c)
    return out


def hand_forearm_pairs(model, ps: PairSet, side: str) -> np.ndarray:
    """Indices into ps of the geom pairs of side's hand subtree against side's own forearm."""
    fa = model.body(f"{side}ForeArm").id
    hand = set(_subtree(model, model.body(f"{side}Hand").id))
    return np.array([k for k in range(len(ps)) if (ps.b1[k] == fa and ps.b2[k] in hand)
                     or (ps.b2[k] == fa and ps.b1[k] in hand)], dtype=np.int64)


def _wrist_grid(model, p: str, step: float = WRIST_STEP_DEG) -> tuple[np.ndarray, np.ndarray]:
    out = []
    for j in ("wrist_flex", "wrist_dev"):
        lo, hi = np.rad2deg(model.jnt_range[model.joint(f"{p}_{j}").id])
        g = np.arange(np.ceil(lo / step) * step, np.floor(hi / step) * step + 1e-9, step)
        out.append(np.unique(np.r_[lo, g, hi].round(2)))
    return out[0], out[1]


def wrist_sweep(scene, sides=("Left", "Right"), states=FINGER_STATES, step: float = WRIST_STEP_DEG) -> dict:
    """Kinematic sweep of each wrist over its joint ranges (grid `step` deg, both limits included) with the fingers in
    each state (finger_state_q), the rest of the body at qpos0: every overlapping hand-vs-own-forearm geom pair, whether
    MuJoCo checks it (checked = an explicit pair or automatic; else why not), and for checked pairs the contact onset
    (distance below the pair's -allowance) along the four 1-dof sweeps from neutral (extension, flexion at deviation 0;
    radial, ulnar at flexion 0) and at the four corners, the deepest pose and how many grid poses are in contact."""
    m = scene.model
    d = mujoco.MjData(m)
    ps = pair_set(m, scene.body.exclude_source)
    gn, bnm = ps.names["geom"], ps.names["body"]
    out: dict[str, Any] = {"step_deg": step, "sides": {}}
    for side in sides:
        p = "L" if side == "Left" else "R"
        sel = hand_forearm_pairs(m, ps, side)
        fl, dv = _wrist_grid(m, p, step)
        qf, qd = m.jnt_qposadr[m.joint(f"{p}_wrist_flex").id], m.jnt_qposadr[m.joint(f"{p}_wrist_dev").id]
        thr = -ps.allowance[sel]
        rec = {"n_pairs": int(len(sel)), "n_checked": int(ps.checked[sel].sum()),
               "flex_range_deg": [float(fl[0]), float(fl[-1])], "dev_range_deg": [float(dv[0]), float(dv[-1])],
               "states": {}}
        for state in states:
            q = m.qpos0.copy()
            finger_state_q(m, q, p, state)
            depth = np.zeros((len(fl), len(dv), len(sel)))
            for i, a in enumerate(fl):
                for j, b in enumerate(dv):
                    q[qf], q[qd] = np.deg2rad(a), np.deg2rad(b)
                    d.qpos[:] = q
                    mujoco.mj_kinematics(m, d)
                    depth[i, j] = signed_distances(m, d, ps.g1[sel], ps.g2[sel])
            i0, j0 = int(np.argmin(np.abs(fl))), int(np.argmin(np.abs(dv)))
            rows = []
            for c, k in enumerate(sel):
                s = depth[:, :, c]
                if s.min() >= 0:
                    continue
                chk = bool(ps.checked[k])
                con = (s < thr[c]) if chk else np.zeros_like(s, bool)

                def onset(line, vals, toward_neg):
                    order = np.argsort(vals)[::-1] if toward_neg else np.argsort(vals)
                    hits = [float(vals[o]) for o in order if (vals[o] < 0 if toward_neg else vals[o] > 0) and line[o]]
                    return hits[0] if hits else None

                ii, jj = np.unravel_index(int(np.argmin(s)), s.shape)
                rows.append({
                    "geom1": gn[int(ps.g1[k])], "geom2": gn[int(ps.g2[k])],
                    "bodies": f"{bnm[int(ps.b1[k])]}-{bnm[int(ps.b2[k])]}", "checked": chk,
                    "mechanism": ps.mechanism[k] if chk else ps.reason[k], "relation": ps.relation[k],
                    "allowance_mm": round(float(ps.allowance[k]) * 1000, 2),
                    "deepest_mm": round(float(-s.min()) * 1000, 2), "deepest_at": [float(fl[ii]), float(dv[jj])],
                    "grid_overlap": int((s < 0).sum()), "grid_contact": int(con.sum()), "grid_n": int(s.size),
                    **({"onset_extension": onset(con[:, j0], fl, True), "onset_flexion": onset(con[:, j0], fl, False),
                        "onset_radial": onset(con[i0, :], dv, True), "onset_ulnar": onset(con[i0, :], dv, False),
                        "contact_corners": [[float(fl[a]), float(dv[b])] for a in (0, -1) for b in (0, -1)
                                            if con[a, b]]} if chk else {})})
            rows.sort(key=lambda r: (not r["checked"], -r["deepest_mm"]))
            chk_rows = [r for r in rows if r["checked"] and r["grid_contact"]]
            rec["states"][state] = {"checked_in_contact": len(chk_rows),
                                    "max_checked_depth_mm": max([r["deepest_mm"] for r in chk_rows], default=0.0),
                                    "min_checked_distance_mm": round(float(
                                        (depth[:, :, ps.checked[sel]] - thr[ps.checked[sel]]).min()) * 1000, 2),
                                    "pairs": rows}
        out["sides"][side] = rec
    return out


def _hand_forearm_force(m, d, side_geoms: tuple[set, set]) -> tuple[float, float, list]:
    """(summed normal force N, deepest penetration m, [(geom1, geom2, N)]) of the contacts between the two geom sets."""
    f6 = np.zeros(6)
    tot, deep, per = 0.0, 0.0, {}
    A, B = side_geoms
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if not ((g1 in A and g2 in B) or (g1 in B and g2 in A)):
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        tot += float(f6[0])
        deep = max(deep, float(-c.dist))
        key = (geom_name(m, g1), geom_name(m, g2))
        per[key] = per.get(key, 0.0) + float(f6[0])
    return tot, deep, [(a, b, round(v, 1)) for (a, b), v in sorted(per.items(), key=lambda kv: -kv[1])]


WRIST_PROBE_ARM = {"shoulder_flex": 45.0, "shoulder_abd": 10.0, "shoulder_rot": 0.0, "elbow_flex": 90.0,
                   "forearm_pron": 0.0}


def wrist_force_probe(scene, side: str, targets, state: str = "rest", settle_s: float = 0.3, ramp_s: float = 0.4,
                      hold_s: float = 0.6) -> list[dict]:
    """Drive side's wrist with the real actuators (position servos, their caps) to each (flexion, deviation) target
    (deg), the arm held forward (WRIST_PROBE_ARM), the fingers held in `state`, from the seated start: the summed
    normal force on the hand-vs-own-forearm contacts (mean and max over the last half of the hold) and the wrist angle
    reached."""
    m = scene.model
    p = "L" if side == "Left" else "R"
    kin = _Kin(scene)
    q0, _, _ = scene.initial_state()
    base = np.array(q0, float)
    for j, v in WRIST_PROBE_ARM.items():
        base[m.jnt_qposadr[m.joint(f"{p}_{j}").id]] = np.deg2rad(v)
    finger_state_q(m, base, p, state)
    fa = m.body(f"{side}ForeArm").id
    hand = set(_subtree(m, m.body(f"{side}Hand").id))
    A = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == fa}
    B = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in hand}
    qf, qd = m.jnt_qposadr[m.joint(f"{p}_wrist_flex").id], m.jnt_qposadr[m.joint(f"{p}_wrist_dev").id]
    rows = []
    for fl, dv in targets:
        d = mujoco.MjData(m)
        d.qpos[:] = base
        mujoco.mj_forward(m, d)
        c0 = kin.actlen(base)
        tgt = base.copy()
        tgt[qf], tgt[qd] = np.deg2rad(fl), np.deg2rad(dv)
        c1 = kin.actlen(tgt)
        lo, hi = scene.ctrlrange[:, 0], scene.ctrlrange[:, 1]
        n_set, n_ramp, n_hold = (int(round(x / m.opt.timestep)) for x in (settle_s, ramp_s, hold_s))
        fs, deep, ang = [], 0.0, []
        per = []
        for k in range(n_set + n_ramp + n_hold):
            a = min(max((k - n_set) / max(n_ramp, 1), 0.0), 1.0)
            d.ctrl[:] = np.clip(c0 + a * (c1 - c0), lo, hi)
            mujoco.mj_step(m, d)
            if k >= n_set + n_ramp + n_hold // 2:
                f, dp, pr = _hand_forearm_force(m, d, (A, B))
                fs.append(f)
                deep = max(deep, dp)
                ang.append((d.qpos[qf], d.qpos[qd]))
                if f > 0 and (not per or f >= max(fs)):
                    per = pr
        ang = np.rad2deg(np.mean(ang, axis=0))
        rows.append({"target": [fl, dv], "state": state, "reached": [round(float(ang[0]), 1), round(float(ang[1]), 1)],
                     "force_mean_N": round(float(np.mean(fs)), 1), "force_max_N": round(float(np.max(fs)), 1),
                     "depth_max_mm": round(deep * 1000, 2), "pairs": per[:4]})
    return rows


WRIST_PROBE_TARGETS = ([(f, 0.0) for f in (-30, -40, -45, -50, -55, -60, -65, -70)]
                       + [(f, 0.0) for f in (40, 60, 70, 80)] + [(0.0, v) for v in (-20, 30)]
                       + [(-58.0, -13.0), (-40.0, -13.0), (-30.0, -13.0), (-70.0, -20.0), (-70.0, 30.0),
                          (80.0, -20.0), (80.0, 30.0)])


def wrist_report(out: Path, probe: bool = True, sides=("Left", "Right"), probe_states=("rest", "wrap")) -> dict:
    """The sweep (and the force probe on the left wrist) on SMPL-X neutral, preset v3, with the forearm capsules the
    current setting gives (colliders.wrist_clear()); written to out/wrist_<tag>.json."""
    from . import colliders as C
    tag = "wrist_clear" if C.wrist_clear() else "base"
    scene = stress_scene("v3", "capsule", subject={"set": "smplx", "version": "v1_1", "id": "neutral"}, preset="v3")
    t0 = time.time()
    res = {"forearm_wrist_clear": C.wrist_clear(), "subject": "smplx/v1_1/neutral", "preset": "v3",
           "sweep": wrist_sweep(scene, sides)}
    if probe:
        res["probe"] = {"side": "Left", "arm_deg": WRIST_PROBE_ARM,
                        "rows": [r for st in probe_states for r in wrist_force_probe(scene, "Left", WRIST_PROBE_TARGETS, st)]}
    res["wall_s"] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"wrist_{tag}.json").write_text(json.dumps(_jsonable(res), indent=1))
    return res


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m hoigenbench.sim.selfcollision")
    ap.add_argument("cmd", choices=("audit", "stress", "variants", "cost", "wrist"))
    ap.add_argument("--out", default="results/body_v3/w4")
    ap.add_argument("--selfcol", nargs="+", default=["v2", "v3"])
    ap.add_argument("--colliders", default="hull")
    ap.add_argument("--random", type=int, default=6)
    ap.add_argument("--poses", nargs="*", default=None)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--subject", default=None, help="set/version/id (default clinicians/v2/c000)")
    ap.add_argument("--preset", default="v2", help="base body preset (v2: the base body; v3: the full body v3)")
    a = ap.parse_args(argv)
    subj = dict(zip(("set", "version", "id"), a.subject.split("/"))) if a.subject else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if a.colliders == "hull" else f"_{a.colliders}"
    if a.cmd == "wrist":            # (SMPL-X neutral, preset v3; HGB_FOREARM_WRIST_CLEAR=1 for the wrist-clear forearm)
        res = wrist_report(out, probe=a.random > 0)
        for side, r in res["sweep"]["sides"].items():
            for st, v in r["states"].items():
                print(side, st, {k: v[k] for k in ("checked_in_contact", "max_checked_depth_mm",
                                                    "min_checked_distance_mm")})
        for r in res.get("probe", {}).get("rows", []):
            print(r)
        return
    if a.cmd == "audit":
        for sc in a.selfcol:
            scene = stress_scene(sc, a.colliders, subject=subj, preset=a.preset)
            res = audit_scene(scene)
            (out / f"audit_{sc}{tag}.json").write_text(json.dumps(_jsonable(res), indent=1))
            print(sc, json.dumps(_jsonable(res["summary"]), indent=1))
        return
    sp = out / f"stress{tag}.json"
    if a.cmd == "variants":
        import importlib
        mod = importlib.import_module("hoigenbench.sim.selfcollision")   # body.py's copy (this file may be __main__)
        keep = (mod.V3_SOLREF, mod.V3_SOLIMP)
        rows = {}
        try:
            for name, (sr, si) in CONTACT_VARIANTS.items():
                mod.V3_SOLREF, mod.V3_SOLIMP = sr, si
                scene = stress_scene("v3", a.colliders, subject=subj, preset=a.preset)
                assert np.allclose(scene.model.pair_solref[0], sr), "variant parameters not applied"
                ps = pair_set(scene.model, scene.body.exclude_source)
                rows[name] = {"solref": sr, "solimp": si,
                              "rows": [_brief(run_stress(scene, n, ps=ps)) for n in (a.poses or VARIANT_POSES)]}
                for r in rows[name]["rows"]:
                    print(name, r)
        finally:
            mod.V3_SOLREF, mod.V3_SOLIMP = keep
        _update_json(sp, contact_variants={"chosen": "A_tc4_d95-99", "variants": rows})
        return
    if a.cmd == "cost":
        res = {}
        for sc in a.selfcol:
            res[sc] = {"body_and_chair": step_cost(stress_scene(sc, a.colliders, subject=subj, preset=a.preset)),
                       "drink_water_full": full_scene_cost(sc, colliders=a.colliders)}
            print(sc, res[sc])
        _update_json(sp, cost=res)
        return
    names = a.poses if a.poses is not None else list(STRESS_POSES)
    variants = {}
    for sc in a.selfcol:
        scene = stress_scene(sc, a.colliders, subject=subj, preset=a.preset)
        rows = stress_all(scene, names, n_random=a.random, keep_state=a.render)
        if a.render:
            for r in rows:
                if r.get("worst_qpos") is None or not r.get("top"):
                    continue
                e = r["top"][0]
                hl = tuple(e["pair"].split("-"))
                hand = all("Hand" in b for b in hl)
                pth = out / "renders" / f"{r['pose']}_{sc}{tag}.png"
                kind = (f"{e['beyond_mm']:.1f} mm beyond allowance" if e["checked"]
                        else f"excluded, {e['raw_mm']:.1f} mm (start {e['initial_mm']:.1f})")
                render_state(scene, r["worst_qpos"], list(hl), pth, highlight=hl, distance=0.3 if hand else 0.9,
                             title=f"{r['pose']} {sc}: {e['pair']} {kind}, t={r.get('worst_t')} s")
                r["render"] = str(pth)
        for r in rows:
            r.pop("worst_qpos", None)
            print(sc, _brief(r))
        variants[sc] = {"rows": rows, "npair": int(scene.model.npair), "nexclude": int(scene.model.nexclude),
                        "params": (scene.body.selfcol.params if scene.body.selfcol is not None else
                                   "v2: geom contact parameters, MuJoCo mixing")}
    old = json.loads(sp.read_text()) if sp.exists() else {}
    old.setdefault("variants", {}).update(_jsonable(variants))
    old.update(colliders=a.colliders, subject=subj or STRESS_SUBJECT, preset=a.preset,
               sample_every_steps=STRESS_SAMPLE, ramp_s_per_waypoint=1.0, hold_s=1.0,
               targets_mm={"checked": 2.0, "hand_hand": 1.0})
    sp.write_text(json.dumps(_jsonable(old), indent=1))


if __name__ == "__main__":
    main()
