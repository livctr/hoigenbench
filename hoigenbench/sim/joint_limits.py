"""Joint limits v3 (docs/CONTRACT.md section 10.5; sources below).

Body option ``limits: v3`` (task.yaml ``body.limits``; ``soft`` / ``stiff`` = body v2, unchanged) adds three things on
top of body v2's per-hinge box limits:

1. **Ranges audited and age/sex-adjusted** (``v3_body_ranges``): where normative data by age and sex exist, the box
   limits are the mean of the subject's group (sex and age from the subject's subject.json): [SOU] (passive
   goniometry, 674 healthy subjects, brackets 20-44 / 45-69 y) for hip flexion/extension, knee, ankle
   dorsi/plantarflexion, shoulder flexion, elbow, pronation/supination; [GILL] / [FLE] for shoulder external rotation;
   [YOU92] for the cervical spine. Everything else keeps its body v2 value (and v2's source). Axes and signs are v2's.
   The hand's box limits are v2's (no age-stratified data).
2. **Coupled limits** (``body_couplings``, ``hand_couplings``): MuJoCo fixed tendons with ``limited="true"``, each a
   linear combination of joint angles, so every coupled limit is a half-space and the feasible set is a polytope in
   joint space: shoulder external rotation grows with abduction; hamstrings (hip flexion vs knee extension: the
   straight-leg raise); MCP abduction narrows with MCP flexion (4 fingers); thumb CMC opposition (axial rotation)
   follows flexion, retroposition needs the thumb out of the palm. Hand tendons use the hand's stiff limit impedance
   (``hand.STIFF_LIMIT_*``; the MCP ones its 0.015 s abduction time constant).
3. **Passive end-range torques** (``passive_terms``): sums of exponentials of linear combinations of joint angles, the
   double-exponential form of Riener & Edrich (1999) / [SIL]: each term contributes
   ``tau = -s * c * A * exp(beta * s * (c . q - x0))`` (conservative: it is minus the gradient of
   ``A / beta * exp(...)``), linearised beyond ``zmax`` (bounded stiffness: stable at 2 ms with the explicit
   position terms of implicitfast) or, for bi-articular terms, saturated there. Lower limb: [SIL]'s fitted model (8
   terms incl. the bi-articular rectus femoris, hamstrings and gastrocnemius; see R_SIL_MAX / R_SIL_BI for how their
   extrapolation is bounded). Every other joint end and every coupled limit: a generic term, ``A = R_GENERIC x``
   the cap of the actuator pushing into that end (strength 1.0) at the limit, e-fold width ``W_GENERIC`` (both
   derived from [SIL]; see the constants). They are applied by ``hoigenbench.sim.env.physics_step`` between mj_step1
   and mj_step2, added to ``data.qfrc_passive`` (recomputed by every mj_step1: no state, snapshot-safe,
   deterministic). The parameters live in the model (``<custom>`` ``hgb_plim_*``), so a planning copy loaded from
   scene.xml behaves the same. Standalone rigs stepped with mj_step (hand.HandSim) use ``PassiveLimits.hook()``,
   which writes the same torques into qfrc_applied before each step.

Sources (short keys used in the tables):
  [AAOS]  the "AAOS normal" set of Greene & Heckman, The Clinical Measurement of Joint Motion, AAOS (1994) / Norkin &
          White, as reproduced by secondary sources (books not reachable).
          Not the 1965 handbook (Joint Motion: Method of Measuring and Recording), whose lower-limb averages differ
          (hip 113 / 28 / 48 / 31, knee 134, ankle 18 / 48: Roaas & Andersson 1982, Table 1).
  [SOU]   Soucie et al., Haemophilia 17:500 (2011): passive ROM (universal goniometer), means by sex and age group.
  [GILL]  Gill et al., BMC Musculoskelet Disord 21:676 (2020): shoulder ER (arm at the side, elbow flexed), n = 2404,
          medians by sex and 5-year age group.
  [FLE]   Fleisig et al., JSES Int 7:132 (2023): active shoulder ROM of 6635 subjects; ER ~10 deg lower > 60 y than
          < 30 y (flexion ~15 deg lower > 60 y than < 20 y; not used here).
  [YOU92] Youdas et al., Phys Ther 72:770 (1992): active cervical ROM, 337 subjects 11-97 y, every motion declines
          with age. The per-decade slopes used here (-5 deg extension, -3 deg flexion, rotation and lateral flexion)
          are NOT in the abstract: ~5 deg/decade extension appears in secondary summaries, the -3 deg nowhere
          (unverified).
  [YOU05] Youdas et al., J Orthop Sports Phys Ther 35:246 (2005): hamstring length (straight-leg raise) not
          influenced by age (20-79 y); women 8 deg more than men.
  [KEN]   Kendall et al., Muscles: Testing and Function, 5th ed. (2005): normal hamstring length = 80 deg SLR (book
          not reachable; Youdas 2005 attributes the 80 deg norm to Kendall, a 1983-edition quote says 70: secondary).
  [SIL]   Silder, Whittington, Heiderscheit & Thelen, J Biomech 40:2628 (2007): passive hip/knee/ankle moments, sum of
          exponentials incl. bi-articular terms (20 young adults), Table 4 mean parameters.
  [RE99]  Riener & Edrich, J Biomech 32:539 (1999): double-exponential passive moments, adjacent-joint dependence.
  [LUT]   Lutsky et al., J Hand Surg Am (2014): in vivo MCP collateral-ligament laxity 24 deg (MCP extended) -> 15 deg
          at 90 deg flexion.
  [KAP]   Kapandji, "Biomechanics of the thumb", in Tubiana (ed.), The Hand vol. 1 (1981) 404-422, and The Physiology
          of the Joints vol. 1; Imaeda, An & Cooney, Hand Clin 8:9-15 (1992): MCP lateral motion vanishes in flexion;
          the thumb column pronates as it flexes across the palm (conjunct rotation). (The citation "Kapandji, Hand
          Clin 8:1 (1992)" used here before 2026-11-13 does not exist; the conjunct-rotation wording is unverified.)
  [COO]   Cooney et al., J Bone Joint Surg Am 63:1371 (1981): thumb CMC arcs (flex 53, abd 42, axial rotation 17 deg).
  [BAR]   Barakat, Field & Taylor, Hand 8:179-182 (2013), n = 100: retroposition 31 +- 4 deg from the radially
          abducted thumb (radial abduction 62.9 +- 4.3, palmar 61.2 +- 4.4).
"""
from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

D = np.deg2rad
R2D = np.rad2deg

# ---- generic passive parameters ---------------------------------------------------------------------------------
# e-fold width of a generic end-range term: 1 / 4.9 rad = 11.7 deg, the median gain of [SIL]'s uni-articular terms
# (hip flexors 5.1, hip extensors 2.0, knee flexors 5.8, knee extensors 3.5, plantarflexors 4.9 per rad); narrower
# for joints with a small range (at most 1/6 of the range, so a term has decayed to < 0.25 % at the other end).
W_GENERIC = 1.0 / 4.9
W_RANGE_FRACTION = 1.0 / 6.0
# passive torque at a hard limit, as a fraction of the cap of the actuator pushing into it. [SIL]'s model at [SOU]'s
# men 45-69 y limits: hip extension 19 Nm (11.5 % of the 165 Nm extensor cap), knee flexion 9 Nm with the hip at 90
# (11 % of the 80 Nm flexor cap), dorsiflexion 3.7 Nm with the knee bent (12 % of 30), hip flexion 44 Nm with the knee
# bent (39 % of 115): median 12 %, mean 18 % -> 15 %.
R_GENERIC = 0.15
# [SIL]'s exponentials extrapolate far outside the measured range (the rectus femoris term gives 640 Nm at the
# hip-extended / knee-flexed box corner). A uni-articular term is linearised (bounded stiffness) at the box limit or
# where its moment reaches R_SIL_MAX of the cap it opposes; a bi-articular one (rectus femoris, hamstrings,
# gastrocnemius: box corners far outside the data) saturates where its moment reaches R_SIL_BI of the smallest
# opposing cap per unit coefficient (no stiffness invented beyond the data; the box / coupled limits bound the rest).
R_SIL_MAX = 0.30
R_SIL_BI = R_GENERIC
COUPLING_MARGIN = D(5.0)       # the never-active side of a one-sided coupled limit sits this far outside the box
# limit impedance of the body's (non-hand) hinges and coupled limits under v3. MuJoCo's default (0.02 s, impedance
# 0.9-0.95; body v2) lets a trunk joint at its 150 Nm cap go 3.5 deg past its range (Spine2 extension); 0.01 s /
# 0.95-0.99: 0.19 deg worst over every body joint at full effort, no added jitter (0.006-0.004 s / 0.99-0.999: 0.03 /
# 0.02 deg; kept softer than the hand's stiff limits, which need the noslip pass).
BODY_LIMIT_SOLREF: str | None = "0.01 1"
BODY_LIMIT_SOLIMP: str | None = "0.95 0.99 0.001"

# ---- body: age/sex-adjusted box limits ---------------------------------------------------------------------------
# [SOU] means (deg), passive goniometry. key -> {(sex, bracket): value}. "ext" values are hyperextension past 0
# (negative = an extension deficit).
SOUCIE: dict[str, dict[tuple[str, str], float]] = {
    "hip_flex": {("female", "20-44"): 133.8, ("male", "20-44"): 130.4, ("female", "45-69"): 130.8, ("male", "45-69"): 127.2},
    "hip_ext": {("female", "20-44"): 18.1, ("male", "20-44"): 17.4, ("female", "45-69"): 16.7, ("male", "45-69"): 13.5},
    "knee_flex": {("female", "20-44"): 141.9, ("male", "20-44"): 137.7, ("female", "45-69"): 137.8, ("male", "45-69"): 132.9},
    "knee_ext": {("female", "20-44"): 1.6, ("male", "20-44"): 1.0, ("female", "45-69"): 1.2, ("male", "45-69"): 0.5},
    "ankle_df": {("female", "20-44"): 13.8, ("male", "20-44"): 12.7, ("female", "45-69"): 11.6, ("male", "45-69"): 11.9},
    "ankle_pf": {("female", "20-44"): 62.1, ("male", "20-44"): 54.6, ("female", "45-69"): 56.5, ("male", "45-69"): 49.4},
    "shoulder_flex": {("female", "20-44"): 172.0, ("male", "20-44"): 168.8, ("female", "45-69"): 168.1,
                      ("male", "45-69"): 164.0},
    "elbow_flex": {("female", "20-44"): 150.0, ("male", "20-44"): 144.6, ("female", "45-69"): 148.3, ("male", "45-69"): 143.5},
    "elbow_ext": {("female", "20-44"): 4.7, ("male", "20-44"): 0.8, ("female", "45-69"): 3.6, ("male", "45-69"): -0.7},
    "pronation": {("female", "20-44"): 82.0, ("male", "20-44"): 76.9, ("female", "45-69"): 80.8, ("male", "45-69"): 77.7},
    "supination": {("female", "20-44"): 90.6, ("male", "20-44"): 85.0, ("female", "45-69"): 87.2, ("male", "45-69"): 82.4},
}
# [GILL] shoulder external rotation, arm at the side: medians (deg) by 5-year age group (lower bound of the group)
GILL_ER_SIDE = {
    "male": {20: 65.0, 25: 65.0, 30: 60.0, 35: 55.0, 40: 50.0, 45: 50.0, 50: 56.3, 55: 50.0, 60: 50.0, 65: 50.0,
             70: 50.0, 75: 45.0, 80: 50.0},
    "female": {20: 80.0, 25: 75.0, 30: 70.0, 35: 65.0, 40: 55.0, 45: 50.0, 50: 60.0, 55: 51.2, 60: 55.0, 65: 55.0,
               70: 53.5, 75: 50.0, 80: 50.0},
}
ER90_YOUNG = 90.0              # [AAOS] ER at 90 deg abduction
ER90_AGE_LOSS = 10.0           # [FLE]: ~10 deg less ER > 60 y than < 30 y (linear in between)
# [YOU92] cervical AROM loss per decade (deg); the [AAOS] totals (flex 45, ext 45, lateral 45, rotation 60) are taken
# as the norm at CERVICAL_REF_AGE
CERVICAL_LOSS = {"flex": 3.0, "ext": 5.0, "lat": 3.0, "rot": 3.0}
CERVICAL_AAOS = {"flex": 45.0, "ext": 45.0, "lat": 45.0, "rot": 60.0}
CERVICAL_REF_AGE = 30.0
SLR_ALL = 80.0                 # [KEN] normal straight-leg raise
SLR_SEX_DIFF = 8.0             # [YOU05] women +8 deg; no age effect
# [SIL] hamstrings: length coordinate hip - (beta_knee / beta_hip) knee = hip - (3.9 / 5.1) knee
HAM_KNEE_COEF = 3.9 / 5.1
# [LUT]: MCP collateral laxity at 90 deg flexion / at 0 deg = 15 / 24
MCP_ABD_RATIO_90 = 15.0 / 24.0


@dataclass
class Coupling:
    """A coupled limit: lo <= sum(coef * q) <= hi (rad) as a MuJoCo fixed tendon; `active` says which sides can bind."""
    name: str
    terms: list[tuple[str, float]]
    lo: float
    hi: float
    active: tuple[bool, bool]       # (lo side, hi side)
    solref: str | None = None       # None: MuJoCo's default limit impedance
    solimp: str | None = None
    source: str = ""
    note: str = ""
    region: str = "body"            # "body" | "hand"

    def xml(self) -> str:
        a = f'name="{self.name}" limited="true" range="{self.lo:.9g} {self.hi:.9g}"'
        if self.solref:
            a += f' solreflimit="{self.solref}"'
        if self.solimp:
            a += f' solimplimit="{self.solimp}"'
        js = "".join(f'<joint joint="{j}" coef="{c:.9g}"/>' for j, c in self.terms)
        return f"<fixed {a}>{js}</fixed>"

    def value(self, q: dict[str, float]) -> float:
        return float(sum(c * q[j] for j, c in self.terms))

    def meta(self) -> dict:
        return {"name": self.name, "terms": [[j, c] for j, c in self.terms], "lo_deg": float(R2D(self.lo)),
                "hi_deg": float(R2D(self.hi)), "active": list(self.active), "source": self.source, "note": self.note}


# ---- subject -------------------------------------------------------------------------------------------------------
def subject_profile(subject: dict | None) -> dict:
    """{"sex": "male" | "female" | None, "age": float | None} from the subject dict (keys sex / age override) or its
    subject.json (targets.sex / targets.age)."""
    s = dict(subject or {})
    sex, age = s.get("sex"), s.get("age")
    if sex is None or age is None:
        try:
            from .body import body_dir
            js = json.loads((body_dir(s) / "subject.json").read_text())
            t = js.get("targets", {})
            sex = sex if sex is not None else t.get("sex")
            age = age if age is not None else t.get("age")
        except (OSError, ValueError, KeyError):
            pass
    sex = str(sex).lower() if sex is not None else None
    if sex not in ("male", "female"):
        sex = None
    return {"sex": sex, "age": float(age) if age is not None else None}


def soucie_bracket(age: float | None) -> str:
    """[SOU]'s adult bracket for an age: 20-44 below 45, else 45-69 (also above 69: [SOU] has no older group)."""
    return "20-44" if age is not None and age < 45 else "45-69"


def soucie(key: str, prof: dict) -> float:
    b = soucie_bracket(prof["age"])
    tab = SOUCIE[key]
    if prof["sex"] is None:
        return 0.5 * (tab[("male", b)] + tab[("female", b)])
    return tab[(prof["sex"], b)]


def er_side(prof: dict) -> float:
    """[GILL] median ER with the arm at the side for the subject's sex and 5-year age group."""
    age = 60.0 if prof["age"] is None else prof["age"]
    g = int(min(max(age // 5 * 5, 20), 80))
    tabs = [GILL_ER_SIDE[prof["sex"]]] if prof["sex"] else list(GILL_ER_SIDE.values())
    return float(np.mean([t[g] for t in tabs]))


def er_90(prof: dict) -> float:
    age = 60.0 if prof["age"] is None else prof["age"]
    return ER90_YOUNG - ER90_AGE_LOSS * float(np.clip((age - 30.0) / 30.0, 0.0, 1.0))


def cervical_totals(prof: dict) -> dict[str, float]:
    age = 60.0 if prof["age"] is None else prof["age"]
    dec = max(0.0, (age - CERVICAL_REF_AGE) / 10.0)
    return {k: CERVICAL_AAOS[k] - CERVICAL_LOSS[k] * dec for k in CERVICAL_AAOS}


def slr(prof: dict) -> float:
    """Straight-leg raise limit (deg): [KEN] 80 split by [YOU05]'s sex difference (men 76, women 84)."""
    if prof["sex"] == "male":
        return SLR_ALL - SLR_SEX_DIFF / 2
    if prof["sex"] == "female":
        return SLR_ALL + SLR_SEX_DIFF / 2
    return SLR_ALL


# [BAU] Baumbach, Brumann, Binder, Mutschler, Regauer & Polzer, BMC Musculoskelet Disord 15:246 (2014), Table 2 (CC BY
# 4.0; 20 healthy adults 18-40 y, 50 % female, 40 ankles; goniometer, fibula axis vs the ground, standing lunge with
# the knee braced): weight-bearing ankle dorsiflexion, mean +- SD: knee extended 25 +- 6 deg; knee flexed 20-75 deg
# 39 +- 7 (right) / 38 +- 6..7 (left), pooled 39 +- 7 at 75 deg; free lunge 40 +- 7 / 39 +- 7. Non-weight-bearing in the
# same subjects: 4 +- 7 (knee extended), 20 +- 9 (knee flexed): body weight adds ~19-21 deg, which is why [SOU]'s
# passive goniometric 12.7-13.8 deg does not allow a heels-down squat. The mean is used, as for [SOU] (no age / sex
# split in [BAU]). The knee-extended value is not a box limit: the [SIL] gastrocnemius term carries that coupling.
ANKLE_DF_WB_DEG = 39.0         # [BAU] weight-bearing, knee flexed >= 20 deg (pooled mean)
ANKLE_CHOICES = ("soucie", "wb")   # body option `ankle` (body.V4_OPTION_CHOICES): [SOU] passive | [BAU] weight-bearing


def v3_body_ranges(subject: dict | None, ankle: str = "soucie") -> dict[tuple[str, str], dict]:
    """The body joints whose box limits change in v3: {(link stem, suffix): {"range": (lo, hi) deg, "src": (lo
    source, hi source), "lit": text}}. Joints not listed keep body.BODY_JOINTS' (v2) ranges.
    `ankle`: "wb" = dorsiflexion from [BAU] (weight-bearing, knee flexed) instead of [SOU]; plantarflexion unchanged."""
    from .body import BODY_JOINTS
    prof = subject_profile(subject)
    sb = soucie_bracket(prof["age"])
    tag = f"[SOU] {prof['sex'] or 'both sexes'} {sb} y"
    v2 = {(st, jd.suffix): jd.range for st, jds in BODY_JOINTS.items() for jd in jds}
    out: dict[tuple[str, str], dict] = {}

    def put(key, lo, hi, src_lo, src_hi, lit):
        out[key] = {"range": (round(float(lo), 2), round(float(hi), 2)), "src": (src_lo, src_hi), "lit": lit}

    put(("Leg", "hip_flex"), -soucie("hip_ext", prof), soucie("hip_flex", prof), tag, tag,
        f"hip extension {soucie('hip_ext', prof)}, flexion {soucie('hip_flex', prof)}")
    put(("Shin", "knee_flex"), -max(soucie("knee_ext", prof), 0.0), soucie("knee_flex", prof), tag, tag,
        f"knee hyperextension {soucie('knee_ext', prof)}, flexion {soucie('knee_flex', prof)}")
    put(("Foot", "ankle_plantar"), -soucie("ankle_df", prof), soucie("ankle_pf", prof), tag, tag,
        f"dorsiflexion {soucie('ankle_df', prof)}, plantarflexion {soucie('ankle_pf', prof)}")
    if ankle == "wb":
        put(("Foot", "ankle_plantar"), -ANKLE_DF_WB_DEG, soucie("ankle_pf", prof), "[BAU] weight-bearing, knee flexed",
            tag, f"dorsiflexion {ANKLE_DF_WB_DEG} (weight-bearing lunge), plantarflexion {soucie('ankle_pf', prof)}")
    elif ankle != "soucie":
        raise ValueError(f"ankle must be one of {ANKLE_CHOICES}, not {ankle!r}")
    put(("Arm", "shoulder_flex"), v2[("Arm", "shoulder_flex")][0], soucie("shoulder_flex", prof), "[AAOS] (v2)", tag,
        f"flexion {soucie('shoulder_flex', prof)} (total arm elevation; extension: no age data, [AAOS] 60)")
    e90 = er_90(prof)
    put(("Arm", "shoulder_rot"), -e90, v2[("Arm", "shoulder_rot")][1],
        f"[AAOS] 90 at 90 deg abd - [FLE] age loss", "[AAOS] (v2)",
        f"ER at 90 deg abduction {e90:.1f} (at the side {er_side(prof):.1f} [GILL]: coupled limit), IR 70 [AAOS]")
    # elbow: an extension deficit in the mean (men 45-69: -0.7) is clamped to 0 so the anatomical zero stays in range
    put(("ForeArm", "elbow_flex"), min(-soucie("elbow_ext", prof), 0.0) + 0.0, soucie("elbow_flex", prof), tag, tag,
        f"hyperextension {soucie('elbow_ext', prof)} (clamped >= 0), flexion {soucie('elbow_flex', prof)}")
    put(("ForeArm", "forearm_pron"), -soucie("supination", prof), soucie("pronation", prof), tag, tag,
        f"supination {soucie('supination', prof)}, pronation {soucie('pronation', prof)}")
    # cervical: v2 splits the [AAOS] totals over Neck1 / Neck2 / Head by [PAN]'s proportions; v3 scales each joint's
    # range by the age-adjusted total / the [AAOS] total ([YOU92])
    ct = cervical_totals(prof)
    ctag = f"[YOU92] age {prof['age'] if prof['age'] is not None else 60:.0f}: x total / [AAOS] (v2 split, [PAN])"
    for st in ("Neck1", "Neck2", "Head"):
        for suf, klo, khi in (("flex", "ext", "flex"), ("lat", "lat", "lat"), ("rot", "rot", "rot")):
            lo, hi = v2[(st, suf)]
            f_lo, f_hi = ct[klo] / CERVICAL_AAOS[klo], ct[khi] / CERVICAL_AAOS[khi]
            put((st, suf), lo * f_lo, hi * f_hi, ctag, ctag,
                f"cervical totals {ct[klo]:.1f} / {ct[khi]:.1f} "
                f"(AAOS {CERVICAL_AAOS[klo]:.0f} / {CERVICAL_AAOS[khi]:.0f})")
    return out


# ---- coupled limits --------------------------------------------------------------------------------------------------
def body_couplings(subject: dict | None, ranges: dict[str, tuple[float, float]], prefixes=("R", "L")) -> list[Coupling]:
    """Shoulder ER vs abduction and the hamstrings, per side. `ranges`: joint name -> (lo, hi) rad (the v3 boxes)."""
    prof = subject_profile(subject)
    out = []
    e0, e90 = er_side(prof), er_90(prof)
    k = max(e90 - e0, 0.0) / 90.0
    s = slr(prof)
    for p in prefixes:
        rot, abd = f"{p}_shoulder_rot", f"{p}_shoulder_abd"
        if rot in ranges and abd in ranges:
            hi = ranges[rot][1] + k * ranges[abd][1] + COUPLING_MARGIN
            out.append(Coupling(f"{p}_shoulder_er_abd", [(rot, 1.0), (abd, k)], -D(e0), hi, (True, False),
                                BODY_LIMIT_SOLREF, BODY_LIMIT_SOLIMP,
                                source="[GILL] ER at the side; [AAOS] 90 at 90 deg abduction - [FLE] age loss",
                                note=f"rot + {k:.3f} abd >= -{e0:.1f} deg: ER {e0:.1f} at the side, {e0 + k * 90:.1f} "
                                     f"at 90 deg abduction (the anterior capsule slackens as the arm rises)"))
        hip, knee = f"{p}_hip_flex", f"{p}_knee_flex"
        if hip in ranges and knee in ranges:
            lo = ranges[hip][0] - HAM_KNEE_COEF * ranges[knee][1] - COUPLING_MARGIN
            out.append(Coupling(f"{p}_hamstrings", [(hip, 1.0), (knee, -HAM_KNEE_COEF)], lo, D(s), (False, True),
                                BODY_LIMIT_SOLREF, BODY_LIMIT_SOLIMP,
                                source="[KEN] SLR 80, [YOU05] sex difference / no age effect; coefficient [SIL]",
                                note=f"hip - {HAM_KNEE_COEF:.3f} knee <= {s:.0f} deg: straight-leg raise {s:.0f}; "
                                     f"with the hip at 90 the knee extends to {(90 - s) / HAM_KNEE_COEF:.0f} deg "
                                     f"(popliteal angle)"))
    return out


# Hand v3 thumb windows (hand.THUMB_V3), in anatomical coordinates: a_rad = radial angle of the first metacarpal from
# the second (rest radial - cmc_flex), a_pal = its angle from the palm plane (rest palmar + cmc_abd). Conjunct:
# opp + a_rad / 2 in [CONJ_V3[0], CONJ_V3[1]] (v2's window [-20, 50] on SOMA's rest, rest radial 16, is [-12, 58]:
# the lower end is kept; the upper end goes to 100 because pulp-to-pulp opposition to the index / middle on the
# SMPL-X rig sits at 87-92 (Kapandji IK, tests/test_hand_v3_thumb.py), kept >= 7 deg inside as v2's poses were).
# Retroposition: a_pal + a_rad / RETRO_SLOPE_V3 >= RETRO_V3 (v2's abd - flex / 3 >= -30 on SOMA's rest, i.e. -11/3
# with slope 3): the metacarpal drops behind the palm plane only as it abducts radially; [BAR]'s 31 deg of
# retroposition is measured from full radial abduction (62.9), so with THUMB_V3's palmar floor at -31 the slope is 2:
# at 60 deg radial the box binds (-31), at 0 deg -3.7, across the palm (-29) +10.8. The rest angles are recovered
# from the box: radial rest = flex hi + THUMB_V3 radial lo, palmar rest = THUMB_V3 palmar lo - abd lo
# (hand.thumb_ranges).
CONJ_V3 = (-12.0, 100.0)
RETRO_V3 = -30.0 + 21.0 + 16.0 / 3.0
RETRO_SLOPE_V3 = 2.0


def thumb_version(ranges: dict[str, tuple[float, float]] | None, prefix: str = "R") -> str:
    """"v3" when `ranges` (rad, prefixed names) carry a hand-v3 thumb (pronation range beyond v2's 60 deg), else
    "v2" (for logs / models whose body option is not at hand)."""
    r = (ranges or {}).get(f"{prefix}_thumb_cmc_opp")
    return "v3" if r is not None and r[1] > D(60.0) + 1e-6 else "v2"


def hand_couplings(prefix: str, ranges: dict[str, tuple[float, float]] | None = None,
                   thumb: str = "v2") -> list[Coupling]:
    """MCP abduction vs flexion (4 fingers) and the thumb CMC couplings of one hand ("R" | "L"). ranges: the built
    hand's joint ranges (rad, prefixed names; None = hand.RANGES); thumb: hand.HAND_VERSIONS: "v2" = the windows as
    stated on SOMA's rest (unchanged); "v3" = the same windows in anatomical coordinates (CONJ_V3, RETRO_V3), placed
    on the rig through its thumb box (hand.thumb_ranges)."""
    from .hand import RANGES, STIFF_ABD_LIMIT_SOLREF, STIFF_LIMIT_SOLIMP, STIFF_LIMIT_SOLREF, THUMB_V3
    p = prefix
    out = []
    shrink = 1.0 - MCP_ABD_RATIO_90
    for f in ("index", "middle", "ring", "little"):
        alo, ahi = RANGES[f"mcp_abd_{f}"]
        flo, fhi = RANGES["mcp_flex_little" if f == "little" else "mcp_flex"]
        s_hi, s_lo = shrink * ahi / 90.0, shrink * (-alo) / 90.0
        abd, flex = f"{p}_{f}_mcp_abd", f"{p}_{f}_mcp_flex"
        src = "[LUT] laxity 24 -> 15 deg at 90 deg flexion; [KAP]"
        out.append(Coupling(f"{p}_{f}_mcp_abd_flex_hi", [(abd, 1.0), (flex, s_hi)],
                            D(alo + s_hi * flo) - COUPLING_MARGIN,
                            D(ahi), (False, True), STIFF_ABD_LIMIT_SOLREF, STIFF_LIMIT_SOLIMP, src,
                            f"abd + {s_hi:.4f} flex <= {ahi:.0f} deg: abduction {ahi:.0f} -> "
                            f"{ahi - s_hi * 90:.1f} at 90 deg flexion", "hand"))
        out.append(Coupling(f"{p}_{f}_mcp_abd_flex_lo", [(abd, 1.0), (flex, -s_lo)], D(alo),
                            D(ahi - s_lo * flo) + COUPLING_MARGIN, (True, False), STIFF_ABD_LIMIT_SOLREF,
                            STIFF_LIMIT_SOLIMP, src,
                            f"abd - {s_lo:.4f} flex >= {alo:.0f} deg: adduction {-alo:.0f} -> "
                            f"{-alo - s_lo * 90:.1f} at 90 deg flexion", "hand"))
    # thumb CMC: opposition (axial rotation) follows flexion. u = opp - 0.5 flex in [-20, 50] deg cuts the corners of
    # the box with no anatomical counterpart (full pronation with the thumb radially extended: u up to 75; supination
    # with the thumb across the palm: u down to -37.5) and keeps every validated thumb posture (reference grasp
    # library, the Kapandji opposition poses of tests/test_hand_motion.py: u in [0, 43]) >= 7 deg inside.
    fl, ab, op = f"{p}_thumb_cmc_flex", f"{p}_thumb_cmc_abd", f"{p}_thumb_cmc_opp"
    if thumb == "v2":
        flo, fhi = RANGES["thumb_cmc_flex"]
        alo, ahi = RANGES["thumb_cmc_abd"]
        conj = (-20.0, 50.0)
        retro_lo = alo
        how = "(SOMA's rest)"
    else:
        if thumb != "v3":
            raise ValueError(f"thumb must be v2 or v3, not {thumb!r}")
        if not ranges or fl not in ranges or ab not in ranges:
            raise ValueError("hand_couplings(thumb='v3') needs the built hand's thumb ranges")
        flo, fhi = (float(R2D(x)) for x in ranges[fl])
        alo, ahi = (float(R2D(x)) for x in ranges[ab])
        r_rest = fhi + THUMB_V3["radial"][0]              # rest radial angle of the metacarpal (hand.thumb_ranges)
        p_rest = THUMB_V3["palmar"][0] - alo              # rest palmar angle
        conj = (CONJ_V3[0] - 0.5 * r_rest, CONJ_V3[1] - 0.5 * r_rest)
        retro_lo = RETRO_V3 - p_rest - r_rest / RETRO_SLOPE_V3
        how = f"(hand v3: opp + a_rad / 2 in {CONJ_V3}, a_pal + a_rad / {RETRO_SLOPE_V3:g} >= {RETRO_V3:.1f} deg, " \
              f"rest radial {r_rest:.1f} / palmar {p_rest:.1f})"
    out.append(Coupling(f"{p}_thumb_conjunct", [(op, 1.0), (fl, -0.5)], D(conj[0]), D(conj[1]), (True, True),
                        STIFF_LIMIT_SOLREF, STIFF_LIMIT_SOLIMP,
                        "[KAP] conjunct pronation with flexion, [COO] 17 deg independent axial arc",
                        f"{conj[0]:.1f} <= opp - 0.5 flex <= {conj[1]:.1f} deg: pronation needs flexion across the "
                        f"palm; slope and window: the model's choice {how}", "hand"))
    # retroposition (behind the palm plane) only from the radially abducted thumb; swept across the palm the
    # metacarpal cannot drop behind it: abd - flex / 3 >= -30 deg (abd >= -30 at flex 0, >= -15 at flex 45)
    slope = 3.0 if thumb == "v2" else RETRO_SLOPE_V3
    out.append(Coupling(f"{p}_thumb_retro", [(ab, 1.0), (fl, -1.0 / slope)], D(retro_lo),
                        D(ahi - flo / slope) + COUPLING_MARGIN, (True, False), STIFF_LIMIT_SOLREF, STIFF_LIMIT_SOLIMP,
                        "[BAR] retroposition from radial abduction, [KAP] circumduction cone",
                        f"abd - flex / {slope:g} >= {retro_lo:.1f} deg: no retroposition with the thumb across the palm",
                        "hand"))
    return out


def couplings_xml(cs: list[Coupling]) -> str:
    return "".join(c.xml() for c in cs)


# ---- passive torques -----------------------------------------------------------------------------------------------
@dataclass
class PassiveTerm:
    """m = A exp(z), z = beta * s * (sum(c * q) - x0); beyond zmax m = A exp(zmax) (1 + lin (z - zmax)) (lin 1:
    linear continuation, 0: saturation); torque on joint j: -s * c_j * m."""
    joints: tuple[str, ...]
    coefs: tuple[float, ...]
    A: float
    beta: float
    x0: float
    s: int
    zmax: float
    source: str = ""
    label: str = ""
    lin: float = 1.0

    def moment(self, q: dict[str, float]) -> float:
        x = sum(c * q[j] for j, c in zip(self.joints, self.coefs))
        z = self.beta * self.s * (x - self.x0)
        return self.A * (math.exp(z) if z <= self.zmax else math.exp(self.zmax) * (1.0 + self.lin * (z - self.zmax)))

    def meta(self) -> dict:
        return {"label": self.label, "joints": list(self.joints), "coefs": list(self.coefs), "A": self.A,
                "beta": self.beta, "x0_deg": float(R2D(self.x0)), "s": self.s, "zmax": self.zmax, "lin": self.lin,
                "source": self.source}


# [SIL] Table 4 means: (name, {joint suffix: coef}, beta (1/rad), alpha (deg), s). Silder's angles: hip flexion,
# knee flexion, ankle dorsiflexion (= -ankle_plantar here). The gastrocnemius term is written with s = -1 (it grows
# with knee extension and dorsiflexion), the form consistent with its moments' signs in [SIL]'s eqs. A.6-A.7.
SILDER = (
    ("rectus femoris", {"hip_flex": 1.0, "knee_flex": -1.9 / 3.1}, 3.1, 24.4, -1),
    ("hamstrings", {"hip_flex": 1.0, "knee_flex": -3.9 / 5.1}, 5.1, 30.8, +1),
    ("gastrocnemius", {"knee_flex": 1.0, "ankle_plantar": 4.7 / 4.5}, 4.5, 26.0, -1),
    ("hip flexors", {"hip_flex": 1.0}, 5.1, 19.5, -1),
    ("hip extensors", {"hip_flex": 1.0}, 2.0, 27.3, +1),
    ("knee flexors", {"knee_flex": 1.0}, 5.8, 12.8, -1),
    ("knee extensors", {"knee_flex": 1.0}, 3.5, 101.9, +1),
    ("ankle plantarflexors", {"ankle_plantar": -1.0}, 4.9, -3.4, +1),
)
# joint ends [SIL] covers: (suffix, end) with end -1 = lower limit, +1 = upper limit
SILDER_ENDS = {("hip_flex", -1), ("hip_flex", +1), ("knee_flex", -1), ("knee_flex", +1), ("ankle_plantar", -1)}


@dataclass
class JointInfo:
    name: str
    range: tuple[float, float]       # rad
    cap_pos: float                   # N m at strength 1.0 (the + direction)
    cap_neg: float


def _extreme(term_coefs: dict[str, float], s: int, joints: dict[str, JointInfo], couplings: list[Coupling]) -> float:
    """max over the box (and a coupled limit on the same coordinate, if any) of s * sum(c q)."""
    v = 0.0
    for j, c in term_coefs.items():
        lo, hi = joints[j].range
        v += max(s * c * lo, s * c * hi)
    for cp in couplings:
        cc = dict(cp.terms)
        if set(cc) == set(term_coefs) and all(abs(cc[j] - term_coefs[j]) < 1e-9 for j in cc):
            if s > 0 and cp.active[1]:
                v = min(v, cp.hi)
            if s < 0 and cp.active[0]:
                v = min(v, -cp.lo)
    return v


def _generic(name: str, coefs: dict[str, float], bound: float, s: int, A: float, width: float, source: str,
             label: str) -> PassiveTerm:
    return PassiveTerm(tuple(coefs), tuple(coefs.values()), float(A), 1.0 / width, float(bound), s, 0.0, source,
                       label)


def passive_terms(joints: list[JointInfo], couplings: list[Coupling]) -> list[PassiveTerm]:
    """The v3 passive terms for a set of hinges (body and/or hand) and their coupled limits."""
    J = {j.name: j for j in joints}
    terms: list[PassiveTerm] = []
    covered: set[tuple[str, int]] = set()
    # lower limb: [SIL] per side
    for p in ("R", "L"):
        names = {suf: f"{p}_{suf}" for suf in ("hip_flex", "knee_flex", "ankle_plantar")}
        if not all(n in J for n in names.values()):
            continue
        for label, cf, beta, alpha, s in SILDER:
            coefs = {names[k]: v for k, v in cf.items()}
            A = 1.0
            x0 = D(alpha)
            # torque on each joint: -s c_j m; the opposing actuator cap: cap_neg if the term pushes +, else cap_pos
            caps = [(J[j].cap_neg if -s * c > 0 else J[j].cap_pos) / abs(c) for j, c in coefs.items()]
            z_lim = beta * (_extreme(coefs, s, J, couplings) - s * x0)
            bi = len(coefs) > 1
            z_cap = math.log((R_SIL_BI if bi else R_SIL_MAX) * min(caps) / A)
            terms.append(PassiveTerm(tuple(coefs), tuple(coefs.values()), A, beta, x0, s, min(z_lim, z_cap),
                                     "[SIL] Table 4", f"{p} {label}", 0.0 if bi else 1.0))
        covered |= {(names[suf], e) for suf, e in SILDER_ENDS}
    # every other hinge end: generic
    for j in joints:
        lo, hi = j.range
        w = min(W_GENERIC, W_RANGE_FRACTION * (hi - lo))
        if (j.name, -1) not in covered:
            terms.append(_generic(j.name, {j.name: 1.0}, lo, -1, R_GENERIC * j.cap_neg, w, "generic ([SIL]-derived)",
                                  f"{j.name} lower"))
        if (j.name, +1) not in covered:
            terms.append(_generic(j.name, {j.name: 1.0}, hi, +1, R_GENERIC * j.cap_pos, w, "generic ([SIL]-derived)",
                                  f"{j.name} upper"))
    # coupled limits (the hamstrings are [SIL]'s): generic, cap of the first joint in the pushing direction
    for cp in couplings:
        if cp.name.endswith("_hamstrings"):
            continue
        cc = dict(cp.terms)
        j0, c0 = cp.terms[0]
        if j0 not in J:
            continue
        span = [sum(c * J[j].range[0 if c > 0 else 1] for j, c in cc.items() if j in J),
                sum(c * J[j].range[1 if c > 0 else 0] for j, c in cc.items() if j in J)]
        for side, (act, bound, s) in enumerate(((cp.active[0], cp.lo, -1), (cp.active[1], cp.hi, +1))):
            if not act:
                continue
            width = min(W_GENERIC, W_RANGE_FRACTION * max(span[1] - span[0], 1e-3))
            cap = (J[j0].cap_neg if s < 0 else J[j0].cap_pos) if c0 > 0 else (J[j0].cap_pos if s < 0 else J[j0].cap_neg)
            terms.append(_generic(cp.name, cc, bound, s, R_GENERIC * cap, width, f"generic on {cp.name}",
                                  f"{cp.name} {'lower' if s < 0 else 'upper'}"))
    return terms


# ---- model storage and run time ----------------------------------------------------------------------------------
PLIM_COLS = ("A", "beta", "x0", "s", "zmax", "lin", "c0", "c1", "c2")
MAX_TERM_JOINTS = 3


def passive_custom_xml(terms: list[PassiveTerm]) -> str:
    """<custom> children: text hgb_plim_joints ("j1,j2,j3;..." with "-" for none) and one numeric per column."""
    if not terms:
        return ""
    if len(terms) > 500:
        raise ValueError("more than 500 passive terms: split the hgb_plim_* numerics")
    cols = {k: [] for k in PLIM_COLS}
    names = []
    for t in terms:
        if len(t.joints) > MAX_TERM_JOINTS:
            raise ValueError(f"a passive term has more than {MAX_TERM_JOINTS} joints: {t.label}")
        js = list(t.joints) + ["-"] * (MAX_TERM_JOINTS - len(t.joints))
        cs = list(t.coefs) + [0.0] * (MAX_TERM_JOINTS - len(t.coefs))
        names.append(",".join(js))
        for k, v in (("A", t.A), ("beta", t.beta), ("x0", t.x0), ("s", t.s), ("zmax", t.zmax), ("lin", t.lin),
                     ("c0", cs[0]), ("c1", cs[1]), ("c2", cs[2])):
            cols[k].append(v)
    fmt = lambda v: " ".join(f"{float(x):.12g}" for x in v)
    return (f'<text name="hgb_plim_joints" data="{";".join(names)}"/>'
            + "".join(f'<numeric name="hgb_plim_{k}" data="{fmt(cols[k])}"/>' for k in PLIM_COLS))


class PassiveLimits:
    """Run-time passive end-range torques of a compiled model (``from_model``: the model's hgb_plim_* custom fields;
    ``from_terms``: explicit terms, e.g. a standalone hand rig). ``torque(qpos)`` -> (nv,) generalized forces;
    ``apply(model, data)`` adds them to data.qfrc_passive (call between mj_step1 and mj_step2);
    ``hook()`` -> an object with before_step(m, d) that writes them into qfrc_applied (for rigs stepped by mj_step)."""

    def __init__(self, model, names: list[list[str]] | None, cols: dict[str, np.ndarray] | None):
        self.ok = bool(names)
        if not self.ok:
            return
        import mujoco
        n = len(names)
        self.n = n
        nq = model.nq
        qadr = np.full((n, MAX_TERM_JOINTS), nq, dtype=np.int64)     # nq = a padding slot (q = 0)
        dadr = np.full((n, MAX_TERM_JOINTS), model.nv, dtype=np.int64)
        for i, js in enumerate(names):
            for k, jn in enumerate(js):
                if jn == "-" or not jn:
                    continue
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if jid < 0:
                    raise KeyError(f"passive term joint {jn!r} is not in the model")
                qadr[i, k] = model.jnt_qposadr[jid]
                dadr[i, k] = model.jnt_dofadr[jid]
        self.qadr, self.dadr = qadr, dadr
        self.A, self.beta, self.x0 = cols["A"], cols["beta"], cols["x0"]
        self.s, self.zmax, self.lin = cols["s"], cols["zmax"], cols["lin"]
        self.C = np.stack([cols["c0"], cols["c1"], cols["c2"]], axis=1)
        self.eA = self.A * np.exp(self.zmax)
        self.W = -self.s[:, None] * self.C                      # torque per unit moment, per term joint
        self.nv = model.nv
        self.dofs = np.unique(dadr[dadr < model.nv])
        self._qbuf = np.zeros(nq + 1)

    @classmethod
    def from_model(cls, model) -> "PassiveLimits":
        import mujoco
        tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, "hgb_plim_joints")
        if tid < 0:
            return cls(model, None, None)
        a, sz = model.text_adr[tid], model.text_size[tid]
        raw = bytes(model.text_data[a:a + sz]).decode().rstrip("\x00")
        names = [t.split(",") for t in raw.split(";")] if raw else []
        nid = {model.numeric(i).name: i for i in range(model.nnumeric)}
        cols = {}
        for k in PLIM_COLS:
            i = nid[f"hgb_plim_{k}"]
            ad = model.numeric_adr[i]
            cols[k] = np.array(model.numeric_data[ad:ad + model.numeric_size[i]], float)
            if len(cols[k]) != len(names):
                raise ValueError(f"hgb_plim_{k} has {len(cols[k])} values for {len(names)} terms")
        return cls(model, names, cols)

    @classmethod
    def from_terms(cls, model, terms: list[PassiveTerm]) -> "PassiveLimits":
        names = [list(t.joints) + ["-"] * (MAX_TERM_JOINTS - len(t.joints)) for t in terms]
        cols = {k: np.zeros(len(terms)) for k in PLIM_COLS}
        for i, t in enumerate(terms):
            cs = list(t.coefs) + [0.0] * (MAX_TERM_JOINTS - len(t.coefs))
            for k, v in (("A", t.A), ("beta", t.beta), ("x0", t.x0), ("s", t.s), ("zmax", t.zmax), ("lin", t.lin),
                         ("c0", cs[0]), ("c1", cs[1]), ("c2", cs[2])):
                cols[k][i] = v
        return cls(model, names, cols)

    def moments(self, qpos: np.ndarray) -> np.ndarray:
        qb = self._qbuf
        qb[:-1] = qpos
        x = (self.C * qb[self.qadr]).sum(axis=1)
        z = self.beta * self.s * (x - self.x0)
        lin = z > self.zmax
        m = self.A * np.exp(np.minimum(z, self.zmax))
        if lin.any():
            m[lin] = self.eA[lin] * (1.0 + self.lin[lin] * (z[lin] - self.zmax[lin]))
        return m

    def torque(self, qpos: np.ndarray) -> np.ndarray:
        m = self.moments(qpos)
        t = np.bincount(self.dadr.ravel(), weights=(self.W * m[:, None]).ravel(), minlength=self.nv + 1)
        return t[:self.nv]

    def apply(self, model, data) -> None:
        """After mj_step1, before mj_step2: add the torques to qfrc_passive (recomputed by the next mj_step1)."""
        if self.ok:
            data.qfrc_passive += self.torque(data.qpos)

    def hook(self):
        pl = self

        class _Hook:
            def bind(self, m, d):
                pass

            def reset(self, m, d):
                pass

            def before_step(self, m, d):
                t = pl.torque(d.qpos)
                d.qfrc_applied[pl.dofs] = t[pl.dofs]

            def after_step(self, m, d):
                pass

        return _Hook()


_PASSIVE: "OrderedDict[int, tuple[Any, PassiveLimits]]" = OrderedDict()
PASSIVE_CACHE = 64


def passive(model) -> PassiveLimits:
    """The PassiveLimits of `model` (one per model object, built on first use from its hgb_plim_* fields; ok=False when
    the model has none, e.g. body v2)."""
    k = id(model)
    hit = _PASSIVE.get(k)
    if hit is not None and hit[0] is model:
        _PASSIVE.move_to_end(k)
        return hit[1]
    while len(_PASSIVE) >= PASSIVE_CACHE:
        _PASSIVE.popitem(last=False)
    p = PassiveLimits.from_model(model)
    _PASSIVE[k] = (model, p)
    return p


# ---- standalone hand rigs ------------------------------------------------------------------------------------------
def hand_joint_infos(hp) -> list[JointInfo]:
    """JointInfo of a hand.HandParts' hinges (strength 1.0 caps)."""
    return [JointInfo(j["name"], tuple(j["range"]), float(j.get("cap_flex", 0.0)), float(j.get("cap_ext", 0.0)))
            for j in hp.joints]


def hand_passive_terms(hp) -> list[PassiveTerm]:
    p = "R" if hp.side == "Right" else "L"
    rng = {j["name"]: tuple(j["range"]) for j in hp.joints}
    return passive_terms(hand_joint_infos(hp), hand_couplings(p, ranges=rng, thumb=hp.info.get("hand", "v2")))


def body_v3_parts(subject: dict | None, joints, side_strength: dict, hand: str = "v2") -> tuple[str, str, list[Coupling],
                                                                                              list[PassiveTerm]]:
    """For body.load_body(limits="v3"): (body coupling tendons xml, passive <custom> xml, all couplings, terms).
    `joints`: body.JointSpec list (v3 ranges; caps scaled by the side's strength, unscaled here with
    `side_strength` {"Right": s, "Left": s, None: 1.0}: passive tissue does not weaken with the strength channel).
    The hand's coupled tendons are built by hand.build_hand (`hand`: its version, hand.HAND_VERSIONS); they only
    feed the passive terms here."""
    from .body import side_of
    rng = {j.name: tuple(j.range) for j in joints}
    infos = []
    for j in joints:
        s = side_strength.get(side_of(j.link), 1.0) or 1.0
        infos.append(JointInfo(j.name, tuple(j.range), j.cap_pos / s, j.cap_neg / s))
    bc = body_couplings(subject, rng)
    hc = [c for p in ("R", "L") if f"{p}_index_mcp_abd" in rng
          for c in hand_couplings(p, ranges=rng, thumb="v2" if hand == "v1" else hand)]
    terms = passive_terms(infos, bc + hc)
    return couplings_xml(bc), passive_custom_xml(terms), bc + hc, terms


def summary(terms: list[PassiveTerm], couplings: list[Coupling]) -> dict:
    return {"terms": [t.meta() for t in terms], "couplings": [c.meta() for c in couplings]}


# =================================================================================================================
# validation (tests/test_joint_limits.py; `python -m hoigenbench.sim.joint_limits --out results/body_v3/w5`)
# =================================================================================================================
TASK_OPTION = ('timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" '
               'iterations="300" ls_iterations="50" tolerance="1e-8" noslip_iterations="10"')
# per (joint suffix, end): other joints set so that the box (not a coupled limit) is the binding constraint
TEST_POSE = {
    # hip flexion as [SOU] / [AAOS] measure it: supine, the knee flexed (hamstrings slack). With the knee at 90 deg (the
    # test pose until 2026-11-13) [SIL]'s hamstrings term (hip - 0.765 knee beyond 30.8 deg) adds ~18 N m at 132 deg:
    # with body v2's 0.30 deep-flexion floor the hip stopped 5.3 (c000) / 7.1 (SMPL-X neutral) deg short; with v3's
    # 0.40 (body.V3_ANGLE_FLOOR) 0.0 / 0.8 deg; at knee 130 both reach their limit
    ("hip_flex", +1): {"knee_flex": 130.0},
    ("knee_flex", +1): {"hip_flex": 90.0},          # rectus femoris slack (hip extended: Ely test, active < passive)
    ("knee_flex", -1): {"hip_flex": 0.0},
    ("shoulder_rot", -1): {"shoulder_abd": 85.0},     # ER: the coupled limit binds before the box (by design)
    ("thumb_cmc_flex", +1): {"thumb_cmc_opp": 20.0},
    ("thumb_cmc_flex", -1): {"thumb_cmc_opp": 20.0},
    ("thumb_cmc_opp", +1): {"thumb_cmc_flex": 30.0},
    ("thumb_cmc_abd", -1): {"thumb_cmc_flex": -10.0},
}


class LimitRig:
    """The subject's body alone, root fixed, at drink_water's solver settings, stepped with env.physics_step (so the
    v3 passive torques and the actuation scaling apply). gravity=False: unloaded; contacts off by default (joint
    limits only; self-collision is hoigenbench.sim.selfcollision's)."""

    def __init__(self, limits: str = "v3", subject: dict | None = None, hand: str = "v2", pads: str = "on",
                 gravity: bool = False, contacts: bool = False, option: str = TASK_OPTION,
                 options: dict | None = None):
        import re
        import mujoco
        from .body import load_body
        self.mj = mujoco
        # options: load_body's body-v3 options (e.g. {"dynamics": "v3"}; None = its defaults, as before)
        b = load_body(subject, hand=hand, pads=pads, limits=limits, options=options)
        self.body = b
        self.subject = subject
        bx = re.sub(r'<joint name="Hips" type="free"\s*/>', "", b.body_xml, count=1)
        g = "0 0 -9.81" if gravity else "0 0 0"
        self.xml = (f'<mujoco model="limit_rig"><compiler angle="radian" autolimits="true"/>'
                    f'<option {option} gravity="{g}"/><size memory="300M"/><default>{b.default_xml}</default>'
                    f'<asset>{b.assets_xml}</asset><worldbody>{bx}</worldbody><tendon>{b.tendon_xml}</tendon>'
                    f'<actuator>{b.actuator_xml}</actuator><contact>{b.contact_xml}</contact>'
                    f'<equality>{b.equality_xml}</equality><custom>{b.custom_xml}</custom></mujoco>')
        m = mujoco.MjModel.from_xml_string(self.xml)
        if not contacts:
            m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        m.actuator_ctrllimited[:] = 0            # tests drive targets past the limits (full effort)
        self.model, self.data = m, mujoco.MjData(m)
        self.root_dof = np.zeros(0, dtype=np.int64)
        self.names = b.joint_names
        self.jid = {n: m.joint(n).id for n in self.names}
        self.qadr = {n: int(m.jnt_qposadr[i]) for n, i in self.jid.items()}
        self.range = {n: tuple(m.jnt_range[i]) for n, i in self.jid.items()}
        self.act = {m.actuator(a).name: a for a in range(m.nu)}
        self.spec = {a.name: a for a in b.actuators}
        self.curl_of = {}
        for j in b.joints:
            if not j.actuated and j.name.endswith(("_pip_flex", "_dip_flex")):
                self.curl_of[j.name] = j.name.rsplit("_", 2)[0] + "_curl"
        _, _, self.couplings, self.terms = body_v3_parts(subject, b.joints, {None: 1.0}, hand=hand) \
            if limits == "v3" else ("", "", [], [])
        self.tid = {c.name: m.tendon(c.name).id for c in self.couplings}
        self.neutral = {}
        for n, (lo, hi) in self.range.items():
            mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
            self.neutral[n] = float(np.clip(0.0, mid - 0.5 * half, mid + 0.5 * half))
        self.neutral = self._clip_couplings(self.neutral)

    def _clip_couplings(self, q: dict) -> dict:
        """Move q inside every coupled limit (with a 2 deg margin) by adjusting the first joint of each coupling."""
        q = dict(q)
        for c in self.couplings:
            j0, c0 = c.terms[0]
            v = c.value(q)
            lo, hi = c.lo + D(2) if c.active[0] else -np.inf, c.hi - D(2) if c.active[1] else np.inf
            if v < lo:
                q[j0] += (lo - v) / c0
            elif v > hi:
                q[j0] -= (v - hi) / c0
        return q

    def q(self) -> dict[str, float]:
        return {n: float(self.data.qpos[a]) for n, a in self.qadr.items()}

    def reset(self, q: dict[str, float]) -> None:
        """Set the pose (neutral + q, rad) and hold it: every actuator's target = its joint value; curl tendons at
        pip + 0.4 dip of the pose."""
        m, d = self.model, self.data
        mjd = self.mj
        mjd.mj_resetData(m, d)
        full = {**self.neutral, **q}
        for n, v in full.items():
            d.qpos[self.qadr[n]] = v
        for a_name, a in self.act.items():
            sp = self.spec[a_name]
            if sp.kind == "joint":
                d.ctrl[a] = full[sp.target]
            else:
                tid = m.tendon(sp.target).id
                mjd.mj_forward(m, d)
                d.ctrl[a] = d.ten_length[tid]
        mjd.mj_forward(m, d)

    def set_target(self, name: str, value: float) -> None:
        self.data.ctrl[self.act[name]] = value

    def step(self, seconds: float) -> None:
        from .env import physics_step
        physics_step(self.model, self.data, self.root_dof, n=int(round(seconds / self.model.opt.timestep)))

    def violations(self) -> tuple[tuple[float, str], tuple[float, str]]:
        """((worst box excess deg, joint), (worst coupled-limit excess deg, tendon)) at the current state."""
        d = self.data
        box = (0.0, "")
        for n, a in self.qadr.items():
            lo, hi = self.range[n]
            box = max(box, (float(R2D(max(lo - d.qpos[a], d.qpos[a] - hi, 0.0))), n))
        ten = (0.0, "")
        for c in self.couplings:
            L = d.ten_length[self.tid[c.name]]
            e = max(c.lo - L if c.active[0] else 0.0, L - c.hi if c.active[1] else 0.0, 0.0)
            ten = max(ten, (float(R2D(e)), c.name))
        return box, ten

    def effective_limit(self, name: str, end: int, q: dict | None = None) -> tuple[float, str]:
        """The tightest bound on joint `name` at `end` (+1 / -1) with the other joints at q: (value rad, what)."""
        q = q or self.q()
        lo, hi = self.range[name]
        best = (hi, "box") if end > 0 else (lo, "box")
        for c in self.couplings:
            cc = dict(c.terms)
            if name not in cc:
                continue
            rest = sum(cv * q[j] for j, cv in cc.items() if j != name)
            cj = cc[name]
            for act, bnd, s in ((c.active[0], c.lo, -1), (c.active[1], c.hi, +1)):
                if not act:
                    continue
                # s * (cj qj + rest) <= s * bnd  ->  bound on qj in direction sign(s * cj)
                v = (bnd - rest) / cj
                if np.sign(s * cj) == end and ((end > 0 and v < best[0]) or (end < 0 and v > best[0])):
                    best = (v, c.name)
        return best

    def actuator_of(self, joint: str) -> tuple[str, float]:
        """(actuator name, d actuator length / d joint) for a joint (curl tendon for PIP / DIP)."""
        if joint in self.act:
            return joint, 1.0
        t = self.curl_of[joint]
        return t, (1.0 if joint.endswith("_pip_flex") else DIP_COEF_REF)


DIP_COEF_REF = 0.4      # hand.DIP_COEF (curl = pip + 0.4 dip), duplicated to keep the rig import-light


def drive_end(rig: LimitRig, joint: str, end: int, effort: str = "full", settle: float = 0.8,
              pose: dict | None = None) -> dict:
    """Drive one joint toward one end from the neutral pose (+ TEST_POSE / pose overrides, deg) and settle.
    effort="full": target past the limit by cap / kp + 0.2 rad (the PD saturates at its cap); "limit": target at the
    effective limit (what a policy can command: shows the passive end-range cost)."""
    suffix = joint[2:] if joint[:2] in ("R_", "L_") else joint
    pfx = joint[:2] if joint[:2] in ("R_", "L_") else ""
    ov = {**TEST_POSE.get((suffix, end), {}), **(pose or {})}
    q0 = {(pfx + k if pfx + k in rig.qadr else k): D(v) for k, v in ov.items()}
    rig.reset(q0)
    lim, what = rig.effective_limit(joint, end, {**rig.neutral, **q0})
    a, k = rig.actuator_of(joint)
    sp = rig.spec[a]
    m, d = rig.model, rig.data
    cur = d.ctrl[rig.act[a]]
    if effort == "full":
        cap = sp.cap_pos if end > 0 else sp.cap_neg
        push = end * (cap / max(sp.kp, 1e-9) + 0.2)
        if sp.kind == "tendon":
            # both PIP and DIP to their end: target the tendon length at both limits, past by the margin
            base = rig.curl_of[joint][:-len("_curl")]
            lp, ld = rig.range[base + "_pip_flex"], rig.range[base + "_dip_flex"]
            tgt = (lp[1] + DIP_COEF_REF * ld[1]) if end > 0 else (lp[0] + DIP_COEF_REF * ld[0])
            rig.set_target(a, tgt + push)
        else:
            rig.set_target(a, lim + push)
    else:
        if sp.kind == "tendon":
            base = rig.curl_of[joint][:-len("_curl")]
            lp, ld = rig.range[base + "_pip_flex"], rig.range[base + "_dip_flex"]
            rig.set_target(a, (lp[1] + DIP_COEF_REF * ld[1]) if end > 0 else (lp[0] + DIP_COEF_REF * ld[0]))
        else:
            rig.set_target(a, lim)
    n_meas = 0.25
    rig.step(settle - n_meas)
    box, ten, qs = (0.0, ""), (0.0, ""), []
    for _ in range(int(round(n_meas / m.opt.timestep / 5))):
        rig.step(5 * m.opt.timestep)
        b_, t_ = rig.violations()
        box, ten = max(box, b_), max(ten, t_)
        qs.append(d.qpos[rig.qadr[joint]])
    qf = float(np.mean(qs))
    lim, what = rig.effective_limit(joint, end)
    return {"joint": joint, "end": end, "effort": effort, "limit_deg": float(R2D(lim)), "bound": what,
            "q_deg": float(R2D(qf)), "short_deg": float(R2D(end * (lim - qf))),
            "box_excess_deg": box[0], "box_excess_joint": box[1], "coupled_excess_deg": ten[0],
            "coupled_excess_tendon": ten[1], "finite": bool(np.isfinite(d.qpos).all())}


def drive_coupling(rig: LimitRig, coupling: str, side: int, sweep: dict[str, float], settle: float = 0.8) -> dict:
    """Hold the joints of `sweep` (deg) and push the coupling's first joint toward the `side` (+1 hi / -1 lo) bound
    at full effort; the boundary point reached and the excess."""
    c = next(c for c in rig.couplings if c.name == coupling)
    j0, c0 = c.terms[0]
    end = int(np.sign(side * c0))
    q0 = {k: D(v) for k, v in sweep.items()}
    rig.reset(q0)
    sp = rig.spec[j0]
    cap = sp.cap_pos if end > 0 else sp.cap_neg
    lim, what = rig.effective_limit(j0, end, {**rig.neutral, **q0})
    rig.set_target(j0, lim + end * (cap / sp.kp + 0.2))
    m, d = rig.model, rig.data
    rig.step(settle - 0.25)
    ten, box = (0.0, ""), (0.0, "")
    for _ in range(25):
        rig.step(5 * m.opt.timestep)
        b_, t_ = rig.violations()
        box, ten = max(box, b_), max(ten, t_)
    q = rig.q()
    lim, what = rig.effective_limit(j0, end, q)
    return {"coupling": coupling, "side": side, "sweep": sweep, "point_deg": {j: float(R2D(q[j])) for j, _ in c.terms},
            "value_deg": float(R2D(c.value(q))), "bound_deg": float(R2D(c.hi if side > 0 else c.lo)),
            "binding": what, "coupled_excess_deg": ten[0], "box_excess_deg": box[0],
            "short_deg": float(R2D(end * (lim - q[j0])))}


def polytope_polygon(c: Coupling, ranges: dict[str, tuple[float, float]], couplings: list[Coupling]) -> dict:
    """The feasible region (deg) in the plane of a 2-joint coupling: its box clipped by every coupled limit on the
    same two joints (other couplings' joints at 0)."""
    (ja, _), (jb, _) = c.terms[0], c.terms[1]
    (alo, ahi), (blo, bhi) = (tuple(R2D(np.array(ranges[j]))) for j in (ja, jb))
    poly = [(alo, blo), (ahi, blo), (ahi, bhi), (alo, bhi)]
    for cp in couplings:
        cc = dict(cp.terms)
        if set(cc) != {ja, jb}:
            continue
        for act, bnd, s in ((cp.active[0], R2D(cp.lo), -1), (cp.active[1], R2D(cp.hi), +1)):
            if act:
                poly = _clip_halfplane(poly, s * cc[ja], s * cc[jb], s * bnd)
    return {"x": ja, "y": jb, "polygon_deg": [[round(float(x), 3), round(float(y), 3)] for x, y in poly]}


def _clip_halfplane(poly, a, b, c):
    """Sutherland-Hodgman: keep a x + b y <= c."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        fp, fq = a * p[0] + b * p[1] - c, a * q[0] + b * q[1] - c
        if fp <= 0:
            out.append(p)
        if fp * fq < 0:
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def random_reach(rig: LimitRig, n: int = 20, seed: int = 0, margin_deg: float = 3.0, settle: float = 1.0,
                 compensate: bool = True, prefix: str = "R_") -> dict:
    """Random poses inside the polytope (box shrunk by margin, every coupled limit by margin; one side's actuated
    joints + midline, curl tendons at random targets) commanded as PD targets from the neutral pose, gravity off.
    compensate: add the passive torque / kp at the sampled pose to each target (a planner's feed-forward, clipped to
    the actuator's ctrlrange). Returns tracking errors and violations."""
    rng = np.random.default_rng(seed)
    acts = [a for a in rig.body.actuators if a.kind == "joint" and (a.name.startswith(prefix) or a.name[:2] not in
                                                                    ("R_", "L_"))]
    curls = [a for a in rig.body.actuators if a.kind == "tendon" and a.name.startswith(prefix)]
    mg = D(margin_deg)
    pl = PassiveLimits.from_terms(rig.model, rig.terms) if rig.terms else None
    errs, worst_box, worst_ten, kept = [], (0.0, ""), (0.0, ""), 0
    tries = 0
    while kept < n and tries < 200 * n:
        tries += 1
        q = dict(rig.neutral)
        for a in acts:
            lo, hi = rig.range[a.target]
            q[a.target] = rng.uniform(lo + mg, hi - mg) if hi - lo > 2 * mg else 0.5 * (lo + hi)
        ok = all((not c.active[0] or c.value(q) >= c.lo + mg) and (not c.active[1] or c.value(q) <= c.hi - mg)
                 for c in rig.couplings)
        if not ok:
            continue
        kept += 1
        rig.reset({})
        tq = dict(q)
        if compensate and pl is not None:
            qv = rig.data.qpos.copy()
            for j, v in q.items():
                qv[rig.qadr[j]] = v
            tau = pl.torque(qv)
            for a in acts:
                dof = rig.model.jnt_dofadr[rig.jid[a.target]]
                tq[a.target] = float(np.clip(q[a.target] - tau[dof] / a.kp, *a.ctrlrange))
        for a in acts:
            rig.set_target(a.name, tq[a.target])
        for a in curls:
            lo_, hi_ = a.ctrlrange
            rig.set_target(a.name, rng.uniform(lo_ + 0.1, lo_ + 0.85 * (hi_ - lo_)))
        rig.step(settle)
        qf = rig.q()
        e = [abs(R2D(qf[a.target] - q[a.target])) for a in acts]
        errs.append(e)
        b_, t_ = rig.violations()
        worst_box, worst_ten = max(worst_box, b_), max(worst_ten, t_)
    E = np.array(errs)
    names = [a.target for a in acts]
    jw = int(np.argmax(E.max(axis=0)))
    return {"n": kept, "tries": tries, "margin_deg": margin_deg, "compensate": compensate,
            "err_median_deg": float(np.median(E)), "err_p95_deg": float(np.percentile(E, 95)),
            "err_max_deg": float(E.max()), "err_max_joint": names[jw],
            "box_excess_deg": worst_box[0], "coupled_excess_deg": worst_ten[0]}


def passive_curves(rig: LimitRig, joints: list[str], n: int = 61, extra: dict | None = None) -> dict:
    """tau(q) (N m) of each joint over its range +-3 deg, the other joints at neutral (+ extra, deg)."""
    pl = PassiveLimits.from_terms(rig.model, rig.terms)
    out = {}
    for j in joints:
        lo, hi = rig.range[j]
        qs = np.linspace(lo - D(3), hi + D(3), n)
        base = rig.data.qpos.copy()
        for k, v in {**rig.neutral, **{kk: D(vv) for kk, vv in (extra or {}).items()}}.items():
            base[rig.qadr[k]] = v
        dof = rig.model.jnt_dofadr[rig.jid[j]]
        taus = []
        for qq in qs:
            b = base.copy()
            b[rig.qadr[j]] = qq
            taus.append(float(pl.torque(b)[dof]))
        out[j] = {"q_deg": [round(float(x), 2) for x in R2D(qs)], "tau_Nm": [round(t, 5) for t in taus],
                  "range_deg": [float(R2D(lo)), float(R2D(hi))], "extra": extra or {}}
    return out


# body v2's sources per link stem / hand joint (body.py and hand.py comments), for the range table
V2_SOURCES = {
    "Spine1": "[AAOS] thoracolumbar totals split by [WP]", "Spine2": "[AAOS] thoracolumbar totals split by [WP]",
    "Chest": "[AAOS] thoracolumbar totals split by [WP]", "Neck1": "[AAOS] cervical totals split by [PAN]",
    "Neck2": "[AAOS] cervical totals split by [PAN]", "Head": "[AAOS] cervical totals split by [PAN]",
    "Shoulder": "[AAOS], [LUD]", "Arm": "[AAOS] (abduction capped at 85 by the Cardan singularity)",
    "ForeArm": "[AAOS] ([SOU] young-adult values in the comment)", "Hand": "[AAOS]", "Leg": "[AAOS], [SOU]",
    "Shin": "[AAOS]", "Foot": "[AAOS]", "ToeBase": "[AAOS] 1st MTP",
    "thumb": "[COO], [BAR], [KAP], [AAOS], [HUME] (offset by the rest pose)", "mcp": "[AAOS], [HUME], [LIN]",
    "pip": "[HUME] ([AAOS] 100, [LIN] 110)", "dip": "[HUME] ([AAOS], [LIN] 90)", "cmc": "[ELS]",
}
SWEEPS = {   # coupling -> (swept joint, values deg, side) for the polygons' sim points
    "R_index_mcp_abd_flex_hi": ("R_index_mcp_flex", (-30, 0, 30, 60, 90), +1),
    "R_index_mcp_abd_flex_lo": ("R_index_mcp_flex", (-30, 0, 30, 60, 90), -1),
    "R_middle_mcp_abd_flex_hi": ("R_middle_mcp_flex", (0, 45, 90), +1),
    "R_middle_mcp_abd_flex_lo": ("R_middle_mcp_flex", (0, 45, 90), -1),
    "R_ring_mcp_abd_flex_hi": ("R_ring_mcp_flex", (0, 45, 90), +1),
    "R_ring_mcp_abd_flex_lo": ("R_ring_mcp_flex", (0, 45, 90), -1),
    "R_little_mcp_abd_flex_hi": ("R_little_mcp_flex", (0, 45, 90), +1),
    "R_little_mcp_abd_flex_lo": ("R_little_mcp_flex", (0, 45, 90), -1),
    "R_shoulder_er_abd": ("R_shoulder_abd", (0, 30, 60, 85), -1),
    "R_hamstrings": ("R_knee_flex", (0, 20, 40, 60, 90), +1),
    "R_thumb_conjunct": ("R_thumb_cmc_flex", (-30, -15, 0, 20, 45), +1),
    "R_thumb_retro": ("R_thumb_cmc_flex", (-30, 0, 20, 45), -1),
}
CURVES = (   # (joint, other joints deg) for the passive-torque curves
    ("R_hip_flex", {"R_knee_flex": 0}), ("R_hip_flex", {"R_knee_flex": 45}), ("R_hip_flex", {"R_knee_flex": 90}),
    ("R_knee_flex", {"R_hip_flex": 0, "R_ankle_plantar": 0}), ("R_knee_flex", {"R_hip_flex": 90, "R_ankle_plantar": 0}),
    ("R_ankle_plantar", {"R_knee_flex": 0}), ("R_ankle_plantar", {"R_knee_flex": 90}),
    ("R_hip_abd", {}), ("R_shoulder_flex", {}), ("R_shoulder_abd", {}), ("R_shoulder_rot", {"R_shoulder_abd": 0}),
    ("R_shoulder_rot", {"R_shoulder_abd": 85}), ("R_elbow_flex", {}), ("R_forearm_pron", {}), ("R_wrist_flex", {}),
    ("Spine1_flex", {}), ("Head_rot", {}), ("R_index_mcp_flex", {}), ("R_index_mcp_abd", {"R_index_mcp_flex": 0}),
    ("R_index_mcp_abd", {"R_index_mcp_flex": 90}), ("R_index_pip_flex", {}), ("R_thumb_cmc_flex", {}),
    ("R_thumb_cmc_opp", {"R_thumb_cmc_flex": 0}), ("R_thumb_ip_flex", {}),
)


def range_table(subject: dict | None = None) -> list[dict]:
    """Rows {joint, v2_deg, v3_deg, changed, literature, source_v2, source_v3} for the right side + midline."""
    from .body import BODY_JOINTS, joint_name
    from .hand import RANGES
    v3 = v3_body_ranges(subject)
    rows = []
    for st, jds in BODY_JOINTS.items():
        link = st if st in ("Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head") else "Right" + st
        for jd in jds:
            r3 = v3.get((st, jd.suffix))
            rows.append({"joint": joint_name(link, jd.suffix), "v2_deg": list(jd.range),
                         "v3_deg": list(r3["range"]) if r3 else list(jd.range), "changed": bool(r3),
                         "literature": r3["lit"] if r3 else "", "source_v2": V2_SOURCES[st],
                         "source_v3": (f"lo: {r3['src'][0]}; hi: {r3['src'][1]}" if r3 else "v2")})
    hand_keys = [("thumb_cmc_flex", "thumb"), ("thumb_cmc_abd", "thumb"), ("thumb_cmc_opp", "thumb"),
                 ("thumb_mcp_flex", "thumb"), ("thumb_ip_flex", "thumb")]
    for f in ("index", "middle", "ring", "little"):
        if f in ("ring", "little"):
            hand_keys.append((f"{f}_cmc_flex", "cmc"))
        hand_keys += [(f"{f}_mcp_abd", "mcp"), (f"{f}_mcp_flex", "mcp"), (f"{f}_pip_flex", "pip"),
                      (f"{f}_dip_flex", "dip")]
    for k, src in hand_keys:
        f = k.split("_")[0]
        key = (f"mcp_abd_{f}" if k.endswith("mcp_abd") else "mcp_flex_little" if k == "little_mcp_flex" else
               "mcp_flex" if k.endswith("mcp_flex") and f != "thumb" else k.split("_", 1)[1] if f != "thumb" and
               not k.endswith("cmc_flex") else k)
        r = list(RANGES[key])
        rows.append({"joint": f"R_{k}", "v2_deg": r, "v3_deg": r, "changed": False, "literature": "",
                     "source_v2": V2_SOURCES[src], "source_v3": "v2 (+ coupled limits, passive torques)"})
    return rows


VALIDATE_SUBJECT = {"set": "clinicians", "version": "v2", "id": "c000"}    # the validation subject (results/body_v3/w5)


def validate(out_dir: str | None = None, quick: bool = False, subject: dict | None = None,
             both_sides: bool = False, hand: str = "v2", options: dict | None = None) -> dict:
    """Run the validation and (out_dir) write joint_limits.json for the validation page. subject: default c000;
    e.g. {"set": "smplx", "version": "v1_1", "id": "neutral"} -> results/body_v3/smplx/w5. both_sides: drive the left
    side's joints too (reach, target at limit, hold effort, random reach): a generated body's left side is built
    separately (mirrored hinge axes, its own joint_refs), so it is checked rather than assumed."""
    import time
    t0 = time.time()
    subj = dict(subject or VALIDATE_SUBJECT)
    rig = LimitRig("v3", subj, hand=hand, options=options)
    res: dict[str, Any] = {"subject": {**subj, **subject_profile(subj)},
                           **({"rig_body": {"hand": hand, "pads": "on", "limits": "v3", **(options or {})}}
                              if hand != "v2" or options else {}),
                           "parameters": {"W_GENERIC_deg": float(R2D(W_GENERIC)), "R_GENERIC": R_GENERIC,
                                          "R_SIL_MAX": R_SIL_MAX, "R_SIL_BI": R_SIL_BI,
                                          "BODY_LIMIT_SOLREF": BODY_LIMIT_SOLREF,
                                          "BODY_LIMIT_SOLIMP": BODY_LIMIT_SOLIMP, "MCP_ABD_RATIO_90": MCP_ABD_RATIO_90,
                                          "HAM_KNEE_COEF": HAM_KNEE_COEF}}
    res["ranges"] = range_table(subj)
    res["ranges_by_group"] = {f"{sx} {ag}": {f"{k[0]}.{k[1]}": v["range"] for k, v in
                                             v3_body_ranges({**subj, "sex": sx, "age": ag}).items()}
                              for sx in ("male", "female") for ag in (30, 60)}
    names = [n for n in rig.names if both_sides or not n.startswith("L_")]
    res["sides"] = ["R", "L"] if both_sides else ["R"]
    res["joint_refs_deg"] = _joint_refs_check(rig)
    settle = 1.0 if quick else 1.5
    res["reach_full_effort"] = [drive_end(rig, n, e, "full", settle) for n in names for e in (-1, 1)]
    res["reach_target_at_limit"] = [drive_end(rig, n, e, "limit", settle) for n in names for e in (-1, 1)]
    rng = {n: rig.range[n] for n in rig.names}
    res["couplings"] = []
    for c in rig.couplings:
        if not c.name.startswith("R_"):
            continue
        item = {**c.meta(), "polygon": polytope_polygon(c, rng, rig.couplings) if len(c.terms) == 2 else None,
                "sim": []}
        if c.name in SWEEPS:
            other, vals, side = SWEEPS[c.name]
            item["sim"] = [drive_coupling(rig, c.name, side, {other: v}, settle) for v in vals]
        res["couplings"].append(item)
    for c in res["couplings"]:          # the lower side of the thumb conjunct limit
        if c["name"] == "R_thumb_conjunct":
            c["sim"] += [drive_coupling(rig, c["name"], -1, {"R_thumb_cmc_flex": v}, settle) for v in (0, 20, 45)]
    res["random_reach"] = [random_reach(rig, n=20 if quick else 60, seed=s, compensate=cmp)
                           for s in (1,) for cmp in (False, True)]
    if both_sides:
        res["random_reach_left"] = [random_reach(rig, n=20 if quick else 60, seed=s, compensate=cmp, prefix="L_")
                                    for s in (1,) for cmp in (False, True)]
    res["passive_terms"] = [t.meta() for t in rig.terms if not t.label.startswith("L")]
    res["passive_curves"] = [{"joint": j, **passive_curves(rig, [j], extra=ex)[j]} for j, ex in CURVES]
    # cost of resting at a hard stop: passive torque at each limit / the cap pushing into it
    pl = PassiveLimits.from_terms(rig.model, rig.terms)
    rest = []
    for n in names:
        a, _ = rig.actuator_of(n)
        sp = rig.spec[a]
        dof = rig.model.jnt_dofadr[rig.jid[n]]
        for e in (-1, 1):
            rig.reset({})
            qv = rig.data.qpos.copy()
            lim, what = rig.effective_limit(n, e, rig.neutral)      # the box, or a coupled limit binding first
            qv[rig.qadr[n]] = lim
            tau = float(pl.torque(qv)[dof])
            cap = (sp.cap_pos if e > 0 else sp.cap_neg) * (1.0 if sp.kind == "joint" else
                                                            (1.0 if n.endswith("pip_flex") else DIP_COEF_REF))
            rest.append({"joint": n, "end": e, "limit_deg": float(R2D(lim)), "bound": what, "tau_Nm": tau,
                         "cap_Nm": cap, "effort": abs(tau) / max(cap, 1e-9)})
    res["hold_at_limit_effort"] = rest
    res["wall_s"] = round(time.time() - t0, 1)
    if out_dir:
        from pathlib import Path
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "joint_limits.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def _joint_refs_check(rig: LimitRig) -> dict:
    """Hinges whose qpos0 is not 0 (body.py `ref`: the shoulder's anatomical zero, a generated body's
    rest_pose.joint_refs such as SMPL-X's 4 deg hip abduction / ankle inversion): qpos0, the compiled range and the
    anatomical range body.py was given (v3 box or BODY_JOINTS), all in deg. MuJoCo's hinge `ref` only sets qpos0, so
    the range must come out unshifted (qpos is the anatomical angle)."""
    from .body import BODY_JOINTS, stem
    m = rig.model
    v3 = v3_body_ranges(rig.subject)
    out = {}
    for n in rig.names:
        j = rig.jid[n]
        q0 = float(R2D(m.qpos0[m.jnt_qposadr[j]]))
        if abs(q0) < 1e-6:
            continue
        link = m.body(m.jnt_bodyid[j]).name
        st = stem(link)
        suf = n[2:] if n[:2] in ("R_", "L_") else n.split("_", 1)[1]
        jd = next((x for x in BODY_JOINTS.get(st, ()) if x.suffix == suf), None)
        anat = (v3[(st, suf)]["range"] if (st, suf) in v3 else (jd.range if jd else None))
        rng = [round(float(x), 4) for x in R2D(m.jnt_range[j])]
        out[n] = {"qpos0_deg": round(q0, 4), "range_deg": rng,
                  "anatomical_range_deg": list(anat) if anat else None,
                  "range_unshifted": bool(anat is not None and np.allclose(rng, anat, atol=1e-3))}
    return out


def scene_check(out_dir: str, seconds: float = 4.0) -> dict:
    """drink_water (hand v2, pads) held by NullPolicy for `seconds` with limits stiff (v2) and v3: stability, speed,
    box / coupled-limit excess in the log, the initial pose's slack to every coupled limit, the humanlike metrics."""
    import time
    from pathlib import Path
    from hoigenbench.agents.reference import humanlike as HL
    from hoigenbench.sim.runner import run_policy
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    out: dict[str, Any] = {}
    q0s = {}
    for lim in ("stiff", "v3"):
        run = Path(out_dir) / f"null_{lim}"
        t = time.time()
        run_policy(task, "null", run, max_seconds=seconds,
                   overrides={"body": {"hand": "v2", "pads": "on", "limits": lim}})
        meta = json.loads((run / "log_meta.json").read_text())
        d = dict(np.load(run / "log.npz"))
        q, jr, jn = d["qpos"], np.asarray(meta["joint_ranges"]), meta["joint_names"]
        exc = np.maximum(np.maximum(jr[:, 0] - q, q - jr[:, 1]), 0.0).max(axis=0)
        r = {"wall_s": round(time.time() - t, 1), "realtime_factor": meta.get("realtime_factor"),
             "n_frames": meta["n_frames"], "error": meta.get("error"),
             "max_box_excess_deg": float(R2D(exc.max())), "finite": bool(np.isfinite(q).all())}
        ev = {"E4": 0.5, "E14": seconds - 0.1, "E5": 0.5, "E6": seconds - 0.1, "E7": seconds - 0.1, "E8": 0.5,
              "E12": seconds - 0.1, "E13": 0.5}
        r["humanlike_thumb"] = HL.thumb_phases(d, meta, ev)
        r["humanlike_limit_excess"] = HL.limit_excess(d, meta)
        if lim == "v3":
            rng = {n: tuple(x) for n, x in zip(jn, jr)}
            cs = body_couplings(None, rng) + [c for p in ("R", "L")
                                              for c in hand_couplings(p, ranges=rng, thumb=thumb_version(rng, p))]
            worst, slack = 0.0, {}
            for f in range(q.shape[0]):
                qq = dict(zip(jn, q[f]))
                for c in cs:
                    v = c.value(qq)
                    worst = max(worst, float(R2D(max(c.lo - v if c.active[0] else 0.0, v - c.hi if c.active[1] else 0.0,
                                                     0.0))))
                    if f == 0:
                        slack[c.name] = round(float(R2D(min(v - c.lo if c.active[0] else np.inf,
                                                            c.hi - v if c.active[1] else np.inf))), 2)
            r["max_coupled_excess_deg"] = worst
            r["initial_pose_coupling_slack_deg"] = slack
        q0s[lim] = q[0]
        out[lim] = r
    dq = R2D(np.abs(q0s["v3"] - q0s["stiff"]))
    jn = json.loads((Path(out_dir) / "null_v3" / "log_meta.json").read_text())["joint_names"]
    out["initial_pose_v3_minus_v2_deg"] = {jn[k]: round(float(dq[k]), 2) for k in np.argsort(-dq)[:10]}
    (Path(out_dir) / "scene_check.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="joint limits v3 validation -> <out>/joint_limits.json")
    ap.add_argument("--out", default="results/body_v3/w5")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scene", action="store_true", help="also run drink_water 4 s (stiff vs v3) -> scene_check.json")
    ap.add_argument("--subject", default=None, help="set/version/id (default clinicians/v2/c000), e.g. smplx/v1_1/neutral")
    ap.add_argument("--both-sides", action="store_true", help="also drive the left side's joints")
    ap.add_argument("--preset", default=None, help="body preset (body.BODY_PRESETS) for the rig's hand and body-v3 "
                    "options, e.g. v3 = hand v3 + dynamics v3 (default: hand v2, load_body's default options)")
    a = ap.parse_args(argv)
    subj = dict(zip(("set", "version", "id"), a.subject.split("/"))) if a.subject else None
    if a.scene:
        sc = scene_check(a.out)
        print("scene:", {k: {kk: v[kk] for kk in ("realtime_factor", "max_box_excess_deg", "finite")}
                         for k, v in sc.items() if k in ("stiff", "v3")},
              "v3 coupled excess", sc["v3"]["max_coupled_excess_deg"])
    kw = {}
    if a.preset:
        from .body import BODY_OPTION_CHOICES, BODY_PRESETS
        pre = BODY_PRESETS[a.preset]
        kw = {"hand": pre["hand"], "options": {k: pre[k] for k in BODY_OPTION_CHOICES if k in pre}}
    r = validate(a.out, a.quick, subject=subj, both_sides=a.both_sides, **kw)
    full = r["reach_full_effort"]
    print(f"reach (full effort): max short {max(x['short_deg'] for x in full):.2f} deg, max box excess "
          f"{max(x['box_excess_deg'] for x in full):.2f}, max coupled excess "
          f"{max(x['coupled_excess_deg'] for x in full):.2f}; random reach "
          f"{[(x['compensate'], round(x['err_p95_deg'], 2)) for x in r['random_reach']]}; {r['wall_s']} s")


if __name__ == "__main__":
    main()
