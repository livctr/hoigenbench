"""Per-subject strength: the torque caps of body.py (BODY_JOINTS) and hand.py (finger caps) for the subject's profile
(sex or both sexes, age, stature, body mass).

    from hoigenbench.sim.strength import cap_factor, grip_factor, profile
    cap_factor("Shin", {"set": "smplx", "version": "v1_1", "id": "neutral"})     # x BODY_JOINTS' knee caps

**Body.** BODY_JOINTS' caps are c000's (clinicians/v2/c000: a 60.6-year-old man, 165.7 cm, 62.2 kg), the anchor: a
subject's cap = c000's x T_g(subject) / T_g(c000) (`cap_factor`, exactly 1.0 for c000: its past results reproduce bit
for bit). T_g is the isometric peak torque predicted by [HAR]'s multiple regressions on age, height and body mass
(Harbo, Brincks & Andersen, Eur J Appl Physiol 112:267 (2012): 93 men / 85 women, 15-83 y, Biodex; HARBO), for men
and women separately; both sexes (sex null, e.g. SMPL-X's neutral body) = the mean of the two at the subject's own age,
height and mass. The regressions carry the three effects the model needs: the young-adult level and its sex
difference, the age decline (men: knee extension -1.40 N m / y, -5.3 % per decade of the < 30 y mean; hip flexion
-4.3 %, shoulder abduction -4.0 %, elbow flexion -2.6 %, wrist flexion -2.8 %, ankle dorsiflexion -0.9 %), and body
size (height and mass). Ages below REF_AGE are taken as REF_AGE (peak strength plateaus in the 20s-30s; the linear
age term would keep rising). Every body hinge maps to the nearest of [HAR]'s six isometric groups (GROUP_OF; the
mapping is the model's main approximation: e.g. the shoulder's six directions all follow shoulder abduction, the
trunk follows hip flexion, the neck shoulder abduction).

**Hand.** hand.py's finger caps are c000's too. The long fingers (index-little: flexors, abductors, CMC) scale with
Jamar grip norms by sex and age group (Mathiowetz et al., Arch Phys Med Rehabil 66:69 (1985), right hand, handle
position II = 4.8 cm; MATHIOWETZ_GRIP_LB) relative to c000's group (men 60-64: 89.7 lb = 399 N), the thumb with
Mathiowetz's palmar (three-jaw) pinch norms (PINCH_LB; men 60-64: 21.8 lb): `grip_factor`, `thumb_factor`, exactly
1.0 for c000. Known
gap, not calibrated away: on the grip dynamometer rig (hoigenbench.validation.strength) c000's fingers squeeze 260-300
N, 0.65-0.75 of its norm, SMPL-X neutral 0.75 of its own (hand.py had tuned them to ~260 N of *summed normal force* on
a 68 mm cylinder against Jamar readings, but a dynamometer reads the fingers' pull, about half the summed normal force:
the palm's reaction counts it again). The squeeze grows sublinearly with the caps (x1.6: +31 %); matching the norm
would take about twice c000's finger caps, a hand-mechanics question (load sharing, the DIP straightening under load),
not a strength constant.

Per-subject strength scales the caps only (forcerange / actuatorfrcrange), never the PD gains, as subject.strength
and the strength / grip channels do; the v3 passive end-range terms that are a fraction of a cap
(joint_limits.R_GENERIC) follow the subject's caps (stronger muscles, stiffer tissue), not the side's strength.
Strength and segment masses for the SMPL-X body (2026-11-13): the numbers are compared with young-adult norms ([HOL],
[AND], [ASK], [DEL], [VAS], [MCN]).
"""
from __future__ import annotations

import json
from functools import lru_cache

# ---- the anchor: c000's profile (its subject.json targets / achieved) ------------------------------------------
REFERENCE = {"sex": "male", "age": 60.637, "stature_m": 1.6574, "mass_kg": 62.241}
REF_AGE = 30.0                                      # ages below are taken as this (the regressions are linear in age)

# [HAR] isometric multiple regressions: peak torque (N m) = a + b_age * age (y) + b_h * height (m) + b_m * mass (kg)
HARBO: dict[str, dict[str, tuple[float, float, float, float]]] = {
    "shoulder_abd": {"male": (-30.8, -0.24, 36.0, 0.49), "female": (-28.2, -0.21, 35.0, 0.29)},
    "elbow_flex": {"male": (-23.8, -0.13, 22.0, 0.51), "female": (6.9, -0.13, 9.0, 0.18)},
    "wrist_flex": {"male": (-6.9, -0.07, 10.0, 0.21), "female": (-22.2, -0.04, 23.0, 0.00)},
    "knee_ext": {"male": (-107.9, -1.40, 158.0, 1.75), "female": (-201.0, -0.96, 216.0, 0.88)},
    "ankle_df": {"male": (-88.9, -0.04, 68.0, 0.16), "female": (-37.8, -0.04, 35.0, 0.16)},
    "hip_flex": {"male": (37.6, -0.72, 36.0, 1.12), "female": (-72.4, -0.20, 78.0, 0.89)},
}
# body.py stem (or stem.suffix) -> [HAR] group
GROUP_OF = {"Spine1": "hip_flex", "Spine2": "hip_flex", "Chest": "hip_flex", "Neck1": "shoulder_abd",
            "Neck2": "shoulder_abd", "Head": "shoulder_abd", "Shoulder": "shoulder_abd", "Arm": "shoulder_abd",
            "ForeArm": "elbow_flex", "Hand": "wrist_flex", "Leg": "hip_flex", "Shin": "knee_ext", "Foot": "ankle_df",
            "ToeBase": "ankle_df"}

# [MAT] Jamar grip, right hand, lb (mean), by age group (lower bound; 75 = 75+): position II, seated, elbow 90 deg
MATHIOWETZ_GRIP_LB = {"male": {20: 121.0, 25: 120.8, 30: 121.8, 60: 89.7, 75: 65.7},
                      "female": {20: 70.4, 25: 74.5, 30: 78.7, 60: 55.1, 75: 42.6}}
LB_N = 4.4482216
# thumb: [MAT] palmar (three-jaw chuck: the tripod) pinch, right hand, lb (mean), by age group (B&L pinch gauge; the
# gauge reads the thumb's force). Tip / key pinch give the same picture: pinch hardly declines to 60-64 (men 30-34 vs
# 60-64: tip 17.6 / 15.8, key 26.4 / 23.2, palmar 24.7 / 21.8 lb), unlike grip (121.8 / 89.7).
PINCH_LB: dict | None = {"male": {20: 26.6, 25: 26.0, 30: 24.7, 60: 21.8},
                         "female": {20: 17.2, 25: 17.7, 30: 19.3, 60: 14.8}}


# ---- profile ---------------------------------------------------------------------------------------------------------
def profile(subject: dict | None) -> dict:
    """{"sex": "male" | "female" | None (both sexes), "age": y, "stature_m": m, "mass_kg": kg}: keys sex / age /
    stature_m / mass_kg of the subject dict override its subject.json (targets.sex, targets.age; achieved.stature_cm,
    achieved.model_mass_kg, else targets). Missing values fall back to REFERENCE's (c000)."""
    s = dict(subject or {})
    return dict(_profile(json.dumps({k: s.get(k) for k in ("set", "version", "id", "sex", "age", "stature_m",
                                                           "mass_kg")}, sort_keys=True)))


@lru_cache(maxsize=64)
def _profile(key: str) -> tuple:
    s = {k: v for k, v in json.loads(key).items() if v is not None}
    js: dict = {}
    try:
        from .body import body_dir
        js = json.loads((body_dir(s) / "subject.json").read_text())
    except (OSError, ValueError, KeyError):
        pass
    t, a = js.get("targets", {}) or {}, js.get("achieved", {}) or {}
    sex = s.get("sex", t.get("sex") if js else REFERENCE["sex"])
    sex = str(sex).lower() if sex is not None else None
    if sex not in ("male", "female"):
        sex = None
    age = s.get("age", t.get("age", REFERENCE["age"]))
    h = s.get("stature_m")
    if h is None:
        cm = a.get("stature_cm", t.get("height_cm"))
        h = cm / 100.0 if cm is not None else REFERENCE["stature_m"]
    mass = s.get("mass_kg", a.get("model_mass_kg", t.get("weight_kg", REFERENCE["mass_kg"])))
    return tuple({"sex": sex, "age": float(age), "stature_m": round(float(h), 6), "mass_kg": float(mass)}.items())


def _sexes(sex: str | None) -> tuple[str, ...]:
    return (sex,) if sex in ("male", "female") else ("male", "female")


# ---- body ------------------------------------------------------------------------------------------------------------
def harbo(group: str, prof: dict) -> float:
    """[HAR]'s predicted isometric peak torque (N m) of `group` for a profile (both sexes: the mean)."""
    age = max(prof["age"], REF_AGE)
    v = [a + ba * age + bh * prof["stature_m"] + bm * prof["mass_kg"]
         for a, ba, bh, bm in (HARBO[group][s] for s in _sexes(prof["sex"]))]
    return sum(v) / len(v)


def group_of(stem: str, suffix: str | None = None) -> str:
    return GROUP_OF[stem]


def factor(group: str, prof: dict) -> float:
    """Body caps multiplier of a profile relative to c000 (REFERENCE): exactly 1.0 for c000's profile."""
    if prof == REFERENCE:
        return 1.0
    return harbo(group, prof) / harbo(group, REFERENCE)


def cap_factor(stem: str, subject: dict | None, suffix: str | None = None) -> float:
    """The multiplier of BODY_JOINTS' caps (c000's) of hinge stem.suffix for `subject`."""
    return factor(group_of(stem, suffix), profile(subject))


# ---- hand ------------------------------------------------------------------------------------------------------------
def _by_age(table: dict[int, float], age: float) -> float:
    """A norm by 5-year age group (lower bounds; the last open-ended): the group's value inside a listed group, else
    linear between the neighbouring listed groups' midpoints (clamped at the ends)."""
    keys = sorted(table)
    for i, k in enumerate(keys):
        hi = keys[i + 1] if i + 1 < len(keys) and keys[i + 1] - k == 5 else k + 5
        if k <= age < hi or (i == len(keys) - 1 and age >= k):
            return table[k]
    mids = [(k + 2.5, table[k]) for k in keys]
    if age <= mids[0][0]:
        return mids[0][1]
    for (a0, v0), (a1, v1) in zip(mids, mids[1:]):
        if a0 <= age <= a1:
            return v0 + (v1 - v0) * (age - a0) / (a1 - a0)
    return mids[-1][1]


def grip_norm_n(prof: dict) -> float:
    """[MAT]'s right-hand Jamar grip (N) for the profile's sex (both: mean) and age group."""
    v = [_by_age(MATHIOWETZ_GRIP_LB[s], prof["age"]) for s in _sexes(prof["sex"])]
    return LB_N * sum(v) / len(v)


def grip_factor(subject: dict | None) -> float:
    """The multiplier of hand.py's long-finger caps (c000's) for `subject`: the grip norm ratio (1.0 for c000)."""
    prof = profile(subject)
    if prof == REFERENCE:
        return 1.0
    return grip_norm_n(prof) / grip_norm_n(REFERENCE)


def thumb_factor(subject: dict | None) -> float:
    """The multiplier of hand.py's thumb caps (c000's): the pinch norm ratio (without PINCH_LB, the grip's; 1.0 for
    c000)."""
    prof = profile(subject)
    if prof == REFERENCE:
        return 1.0
    if PINCH_LB:
        f = lambda p: sum(_by_age(PINCH_LB[s], p["age"]) for s in _sexes(p["sex"])) / len(_sexes(p["sex"]))
        return f(prof) / f(REFERENCE)
    return grip_norm_n(prof) / grip_norm_n(REFERENCE)


def reference_table(subject: dict | None = None) -> list[dict]:
    """Per body hinge direction: c000's cap, the [HAR] group, the group's prediction for c000 and for `subject`, and
    `subject`'s cap; N m."""
    from .body import BODY_JOINTS
    prof = profile(subject)
    out = []
    for st, jds in BODY_JOINTS.items():
        for jd in jds:
            g = group_of(st, jd.suffix)
            for k, d in ((0, "+"), (1, "-")):
                out.append({"stem": st, "suffix": jd.suffix, "dir": d, "group": g, "c000_Nm": jd.cap[k],
                            "harbo_c000_Nm": harbo(g, REFERENCE), "harbo_subject_Nm": harbo(g, prof),
                            "subject_Nm": jd.cap[k] * factor(g, prof)})
    return out
