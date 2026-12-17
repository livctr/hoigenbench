"""Functional-realism test suite for the simulated human (body v3): shared rig, human references, verdicts, the
evidence-page rows and the command line. The measurements live in the sibling modules:

* `functional_motion`   free-pose step and minimum-jerk responses per joint; functional strength (seated knee lift,
                        arm held horizontal with 1 kg, seated forward lean)
* `functional_support`  limbs resting on supports (forearm / palm on the table, hands on the thighs) at ctrl = q;
                        a 0.2 kg cup dropped 10 cm onto the palm, the back of the hand, the thigh and the table; a
                        fingertip tap
* `functional_selfpen`  raw self-penetration in natural cross-body reaches (collider overlap with no allowance
                        subtracted; skin-to-skin depth from a rigidly posed skin)
* `functional_seat`     out-of-sample seated load split (0.44 m seat, forward lean) and the seat-tissue scope (pelvis /
                        thigh contacts with anything but the seat pan must use the body defaults and log full depth)
* `functional_contact`  contact regression rig: inclined-plane slip angle (skin on glass / plastic), the 15-25 N per
                        digit friction row, fingertip compliance at 0.5-1 N, torsion vs normal force

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -m hoigenbench.validation.functional \
        [--variants smplx_v3 c000_v3 c000_v2] [--groups motion support selfpen seat contact] [--evidence-only]
        [--test-gaps]
    # -> results/body_v3/smplx/functional/<group>_<variant>.json, evidence_functional.json, summary.md;
    #    --test-gaps rewrites the slow tests' known-gap lists from them (review the diff)

Every check compares a measured value with a human reference from REFS (one place; `verified` False until the
references verifier confirmed the number and its source, and the evidence rows say so). Verdicts: ok inside the
reference range, warn inside the (explicit) warn band, fail outside. Thresholds are never loosened to pass: a gap
is a target for the physics area named in the check.

Physics under change (2026-11-13): joint dynamics (armature, damping, finger speed, start pose), gravity compensation
vs stiffness, strength caps, fingertip pads, trunk colliders / self-collision allowances, the seat-tissue scope. Every
measurement is a fresh build of drink_water's scene (objects removed unless needed), so a re-run picks up whatever has
landed; the JSON records the scene's body options and a hash of the simulator sources.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results" / "body_v3" / "smplx" / "functional"
SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}
C000 = {"set": "clinicians", "version": "v2", "id": "c000"}
VARIANTS = {
    "smplx_v3": {"label": "SMPL-X neutral, body v3", "subject": SMPLX, "body": {"preset": "v3"}},
    "c000_v3": {"label": "SOMA-X c000, body v3", "subject": C000, "body": {"preset": "v3"}},
    "c000_v2": {"label": "SOMA-X c000, body v2 (drink_water v1)", "subject": C000, "body": {"preset": "v2"}},
}
GROUPS = ("motion", "support", "selfpen", "seat", "contact")

# the physics area each check exercises (its "owner")
OWNER = {
    "dynamics": "joint dynamics (armature / damping / finger speed / start pose)",
    "gravcomp": "actuation: gravity compensation vs stiffness",
    "strength": "strength caps",
    "pads": "fingertip pads",
    "selfcol": "trunk colliders / self-collision allowances",
    "tissue": "contact model: seat tissue scope / body-object softness",
    "contact": "contact model",
}


# =================================================================================================================
# human references
# =================================================================================================================
@dataclass(frozen=True)
class Ref:
    """A human reference: ok range [lo, hi] (None = unbounded), an optional warn band around it, the unit, a one-line
    description, the source, and whether the references verifier confirmed it (False: placeholder taken from the red
    team's report or the repo's own research notes, to be replaced)."""
    lo: float | None
    hi: float | None
    unit: str
    text: str
    source: str
    verified: bool = False
    warn: tuple | None = None          # (lo, hi) of the warn band; None = the ok range widened by 25 % of its bounds
    kind: str = "human"                # "human" (a published human range) | "design" (a design target, no human data)

    def band(self) -> tuple[float, float]:
        return (-math.inf if self.lo is None else self.lo, math.inf if self.hi is None else self.hi)

    def warn_band(self) -> tuple[float, float]:
        if self.warn is not None:
            lo, hi = self.warn
            return (-math.inf if lo is None else lo, math.inf if hi is None else hi)
        lo, hi = self.band()
        return (lo - 0.25 * abs(lo) if math.isfinite(lo) else lo, hi + 0.25 * abs(hi) if math.isfinite(hi) else hi)

    def describe(self) -> str:
        lo, hi = self.lo, self.hi
        if lo is not None and hi is not None:
            r = f"{_fmt(lo)}-{_fmt(hi)} {self.unit}"
        elif lo is not None:
            r = f">= {_fmt(lo)} {self.unit}"
        else:
            r = f"<= {_fmt(hi)} {self.unit}"
        return f"{r}: {self.text}"


def _fmt(x: float) -> str:
    if x is None or not math.isfinite(x):
        return str(x)
    if abs(x) >= 100 or float(x).is_integer():
        return f"{x:.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.2g}" if abs(x) < 0.1 else f"{x:.2f}"


_RT = "an external review (not confirmed by the references verifier)"
_V = "references verifier 2026-11-13"
# Verified numbers: the references verifier's report of 2026-11-13 ([P] primary, [S] secondary, [D] derived by the
# verifier from primary data, [U] no source found). `verified=True` only for [P] / [S] / [D] numbers; a band built
# here around a mean without a reported SD says so in its text.
REFS: dict[str, Ref] = {
    # ---- 1. free movement -------------------------------------------------------------------------------------------
    # maximal-effort ceilings (2026-11-13): a servo step must not exceed the human maximum (mean + 1 SD,
    # warn + 2 SD) and must reach a stated fraction of it: >= 50 % of the maximal mean (warn >= 33 %)
    "finger_mcp_peak_speed": Ref(630, 1593, "deg/s", "index MCP flexion: <= the maximal rapid grip-and-release peak "
                                 "1260 (SD 333) deg/s + 1 SD, >= 50 % of its mean",
                                 f"Li et al. 2023, Biomimetics 8:244 (n = 22, glove) [P]; {_V}", True,
                                 warn=(416, 1926)),
    "finger_pip_peak_speed": Ref(697, 1691, "deg/s", "index PIP flexion: <= the maximal peak 1394 (SD 297) deg/s + 1 SD, "
                                 ">= 50 % of its mean", f"Li et al. 2023 [P]; {_V}", True, warn=(460, 1988)),
    "finger_t90": Ref(0.06, 0.15, "s", "finger closure time to 90 % of a 60 deg flexion at the measured peak speeds "
                      "(no direct t90 source: at ~1300 deg/s a 70 deg close takes ~0.1 s plus acceleration)",
                      f"derived from Li et al. 2023 [D]; {_V}", False, warn=(0.04, 0.25)),
    "thumb_peak_speed": Ref(221, 529, "deg/s", "thumb flexion, rapid grip-and-release: thumb MCP 375 (SD 154) deg/s "
                            "(no CMC source: the MCP's band is a proxy for the CMC step)",
                            f"Li et al. 2023 [P] (thumb MCP; CMC [U]); {_V}", False, warn=(67, 738)),
    "thumb_t90": Ref(0.10, 0.20, "s", "thumb CMC closure (90 % of 40 deg)", f"no source [U]; placeholder via {_RT}",
                     warn=(0.07, 0.30)),
    "wrist_peak_speed": Ref(457, 1311, "deg/s", "wrist flexion / extension: <= the maximal ~60 deg peaks 1049 / 914 "
                            "deg/s (+25 %: no SD reported), >= 50 % of the lower mean",
                            f"Schoenmarklin & Marras 1993, Int J Ind Ergon 11:207 (n = 39) [P]; {_V}", True,
                            warn=(305, 1600)),
    "wrist_t90": Ref(0.10, 0.20, "s", "fast wrist movement time for ~60 deg (no t90 source; instructed-fast 15 deg "
                     "steps take 281 ms, Charles & Hogan 2010 [S])", f"[U] for 60 deg; placeholder via {_RT}",
                     warn=(0.08, 0.30)),
    "pron_peak_speed": Ref(760, 2370, "deg/s", "pronation: <= the maximal full-range peak 1898 deg/s (+25 %), >= 40 % "
                           "of it (a 60 deg step of a ~150 deg range at equal movement time)",
                           f"Schoenmarklin & Marras 1993 [P]; the fraction [D] here; {_V}", True,
                           warn=(500, 3000)),
    "pron_t90": Ref(0.05, 0.15, "s", "60 deg of pronation at the maximal speeds above (no source for the time: the "
                    "earlier 0.2 s was an assumption)", f"derived from Schoenmarklin & Marras 1993; [U] for the time; "
                    f"{_V}", False, warn=(0.04, 0.25)),
    "elbow_peak_speed": Ref(500, 700, "deg/s", "fast ~60 deg elbow flexion", f"Adamovich et al. 1997 (n = 6) [P]; {_V}",
                            True, warn=(350, 900)),
    "elbow_t90": Ref(0.10, 0.25, "s", "fast elbow movement time (60 deg; step tracking 16-64 deg takes 250-600 ms "
                     "by instruction, Brown & Cooke 1981 [P])", f"placeholder; {_V}", warn=(0.08, 0.40)),
    "shoulder_t90": Ref(0.12, 0.30, "s", "fast shoulder movement (30 deg)", f"no source [U]; placeholder via {_RT}",
                        warn=(0.10, 0.40)),
    "shoulder_peak_speed": Ref(150, 500, "deg/s", "fast shoulder abduction / flexion (30 deg)",
                               f"no source [U]; placeholder via {_RT}", warn=(100, 700)),
    "neck_peak_speed": Ref(123, None, "deg/s", "fast self-generated head turns 157 (SD 34) deg/s in young adults (not "
                           "maximal: a lower bound for a fast step)", f"Ward et al. 2010 [P]; {_V}", True,
                           warn=(89, None)),
    "neck_t90": Ref(0.12, 0.30, "s", "fast head rotation movement time (30 deg)", "no source [U]; placeholder",
                    warn=(0.10, 0.40)),
    "ankle_peak_speed": Ref(446, 1028, "deg/s", "unloaded plantarflexion: <= the maximal 892 (SD 136) deg/s + 1 SD "
                            "(18-39 y), >= 50 % of its mean", f"Sci Rep 2023 (n = 521) [P]; {_V}", True,
                            warn=(294, 1164)),
    "ankle_dorsi_peak_speed": Ref(None, None, "deg/s", "unloaded fast dorsiflexion: no source (reported only)",
                                  "no source [U]"),
    "ankle_t90": Ref(0.05, 0.20, "s", "fast unloaded ankle movement time (50 deg at the speeds above)",
                     f"derived from the Sci Rep 2023 speeds; time [U]; {_V}", False, warn=(0.04, 0.30)),
    "start_hand_hand_N": Ref(0, 0.5, "N", "hand-hand contact at the seated start (hands resting apart on the thighs)",
                             "design target", kind="design", warn=(0, 5)),
    "start_joint_margin_deg": Ref(10, None, "deg", "every arm joint at least 10 deg inside its range at the seated "
                                  "start", "design target", kind="design", warn=(5, None)),
    "overshoot_pct": Ref(0, 10, "%", "step overshoot (fast human movements end with little overshoot)",
                         "design target (no source [U])", kind="design", warn=(0, 20)),
    "track_lag_pct": Ref(0, 10, "% of amplitude", "lag behind a human-paced minimum-jerk command, through the policy's "
                         "servo feed-forward (servo.FeedForward, as env.step)",
                         "design target: a policy's human-like plan should be realised (no source [U])",
                         kind="design", warn=(0, 20)),
    "servo_only_info": Ref(None, None, "% of amplitude", "the same lag without the feed-forward (the bare servo): "
                           "reported only", "secondary number"),
    "knee_lift_deg": Ref(110, None, "deg", "seated active hip flexion with the knee bent (knee lift); passive hip "
                         "flexion norms are 130-134 deg at 20-44 y (Soucie 2011)",
                         f"no normative source for the active seated value [U]; 110 deg from {_RT}",
                         warn=(100, None)),
    "arm_horizontal_sag_deg": Ref(0, 5, "deg", "shoulder sag holding the straight arm horizontal with 1 kg for 3 s: "
                                  "~16.5 N m, 22-50 % of a young adult's isometric shoulder capacity (35-74 N m)",
                                  f"de Leva 1996 [D], Holzbaur 2007 / Harbo 2012 [P]; sag limit is a design value; "
                                  f"{_V}", warn=(0, 10)),
    "trunk_lean_deg": Ref(36, None, "deg", "chest pitch reached when a 40 deg seated forward lean is commanded (90 %: "
                          "not blocked); the lean costs ~80 N m about L5 against 87-149 N m isometric trunk flexion",
                          f"McNeill 1980 [P], cost [D]; {_V}", warn=(30, None)),
    "drop_info_N": Ref(None, None, "N", "peak impact force (no human reference: reported only)", "no source [U]"),
    "drop_info_restitution": Ref(None, None, "", "vertical coefficient of restitution of the dropped cup (no human "
                                 "reference: reported only)", "no source [U]"),
    "drop_info_tilt": Ref(None, None, "deg", "the dropped cup's largest tilt (reported only)", "no source [U]"),
    "drop_info_mm": Ref(None, None, "mm", "deepest penetration during the impact (no human reference: reported only)",
                        "no source [U]"),
    # ---- 2. support and impact --------------------------------------------------------------------------------------
    "forearm_rest_N": Ref(9, 31, "N", "forearm resting on a support during mousing (pad 2/3 of the way to the wrist, "
                          "elbow unsupported): 20 (SD 11) N; ok +-1 SD, warn +-2 SD",
                          f"Onyebeke et al. 2014, Appl Ergon 45:564 (n = 16) [P]; {_V}", True, warn=(0, 42)),
    "elbow_rest_pct": Ref(30, 100, "% arm weight", "relaxed arm resting its elbow / forearm on a table: up to the "
                          "whole arm (~35 N, 4.9 % BW for a 73 kg man) on the support",
                          f"derived from de Leva 1996 [D]; band lower bound an assumption; {_V}", False,
                          warn=(15, 110)),
    "palm_rest_N": Ref(5.1, 15.3, "N", "palm support alone during mousing: 10.2 (SD 5.1) N; ok +-1 SD, warn +-2 SD",
                       f"Onyebeke et al. 2014 [P]; {_V}", True, warn=(0, 20.4)),
    "hands_on_thighs_N": Ref(9, 16, "N", "a relaxed hand on the thigh, upper arm hanging: ~9 N if the elbow carries "
                             "the forearm's moment, up to 16 N if the thigh takes forearm + hand",
                             f"derived from de Leva 1996 [D]; {_V}", True, warn=(5, 20)),
    "drop_rest_depth_thigh_mm": Ref(0, 3, "mm", "indentation of thigh soft tissue under a 0.2 kg cup base (~2 N)",
                                    f"no indentation source [U] (quadriceps 29-39 mm thick, 8-14 mm fat); "
                                    f"~1 mm via {_RT}", warn=(0, 5)),
    "drop_rest_depth_hand_mm": Ref(0, 3, "mm", "indentation of the palm / back of the hand under a 0.2 kg cup",
                                   "palm 0.2-7.7 N/mm at 1-6 N (Perez-Gonzalez 2013 [P]) spans 0.3-10 mm at 2 N; "
                                   "dorsum [U]: placeholder", warn=(0, 5)),
    "drop_rest_depth_table_mm": Ref(0, 1, "mm", "a cup resting on a rigid table (no tissue)",
                                    "physics: rigid on rigid", kind="design", warn=(0, 2)),
    "tap_speed_m_s": Ref(0.6, 0.8, "m/s", "index tapping: rms angular velocity 463-544 deg/s, ~0.6-0.8 m/s at the tip "
                         "(the run converts with the model's own MCP-to-tip lever: see functional_support.tap_ref)",
                         "Kwon 2022 (via the references verifier)", True, warn=(0.4, 1.2)),
    "tap_bottom_out": Ref(0, 0, "", "pad bottoms out (compression at its stop) in a tap", "design target",
                          kind="design", warn=(0, 0)),
    # ---- 3. self-penetration ------------------------------------------------------------------------------------------
    "selfpen_belly_mm": Ref(0, 20, "mm", "relaxed belly under a resting forearm: 0.24-0.6 N/mm (3.3 N at 10 mm, 8.4 N "
                            "at 20 mm), so a 2-8 N forearm sinks ~6-20 mm", f"Remus 2024 (n = 10) [P], Tran 2016 [P], "
                            f"depth for the load [D]; {_V}", True, warn=(0, 30)),
    "selfpen_chest_mm": Ref(0, 15, "mm", "chest / shoulder soft tissue compressed by a hand or upper arm resting on it",
                            "no source [U]: placeholder", warn=(0, 25)),
    "selfpen_unresisted_mm": Ref(0, 5, "mm", "overlap with no reaction force (a contact that does not push back)",
                                 "design target: tissue that compresses must also push back", kind="design",
                                 warn=(0, 10)),
    # ---- 4. seated ----------------------------------------------------------------------------------------------------
    "seat_buttocks_pct": Ref(36, 46, "% BW", "buttocks (ischial + sacral) share of body weight, balanced upright "
                             "sitting (41 %; +-5 points); no data for other seat heights or a lean [U]",
                             f"Drummond et al. 1982, J Bone Joint Surg Am 64:1034 (n = 15) [P]; {_V}", True,
                             warn=(31, 51)),
    "seat_thighs_pct": Ref(37, 47, "% BW", "thighs' share (42 %; +-5 points)", f"Drummond et al. 1982 [P]; {_V}", True,
                           warn=(32, 52)),
    "seat_feet_pct": Ref(12, 22, "% BW", "feet's share, derived: 100 - 83 % (Drummond assigns 2 x 18 % ischia + 2 x 21 % "
                         "thighs + 5 % sacrum to the seat) = 17 % (+-5 points)",
                         f"Drummond et al. 1982 [P], feet derived [D]; {_V}", True, warn=(7, 27)),
    "sit_pelvis_tilt_deg": Ref(9.2, 27.5, "deg", "posterior pelvic tilt seated vs standing: +18.3 deg (radiographs; SD "
                               "not in the abstract: band +-50 %)", f"Endo et al. 2012, J Orthop Sci 17:682 (n = 50) [P]; "
                               f"{_V}", True, warn=(4.6, 36.6)),
    "tissue_scope_logged_mm": Ref(0, 0.5, "mm", "raw minus logged depth of a pelvis / thigh contact with anything but "
                                  "the seat pan (the backrest, the table): full depth must be logged",
                                  "design target", kind="design", warn=(0, 0.5)),
    "tissue_scope_solref": Ref(0, 0, "", "pelvis / thigh contacts with anything but the seat pan that use the soft "
                               "seat-tissue solref", "design target", kind="design", warn=(0, 0)),
    # ---- 5. contact rig ------------------------------------------------------------------------------------------------
    "mu_skin_glass_light": Ref(0.6, 1.5, "", "fingertip skin on smooth glass at light loads: 0.8-1.0 at ~5 N, 1.1 (dry) "
                               "to 2.3 (moist) at ~0.6 N; 0.6-1.0 expected at 2-10 N",
                               f"Andre 2011 via Adams 2013 [S], Derler & Gerhardt 2012 [P]; {_V}", True,
                               warn=(0.4, 2.3)),
    "mu_skin_plastic_light": Ref(None, None, "", "fingerpad on smooth plastic: >= glass (Pasumarty via Adams 2013); "
                                 "judged at the test's load against the glass law (functional.mu_fingerpad_band)",
                                 f"Andre 2011 via Adams 2013 [S], Buchholz 1988 [P]; {_V}", True),
    "mu_skin_grip": Ref(0.3, 0.7, "", "skin friction at 15-25 N per digit: dry pinch pooled 0.49 (vinyl 0.56, "
                        "aluminium 0.33); 0.4 (SD 0.2) at 20 N; expect ~0.4-0.6 dry",
                        f"Buchholz 1988 [P], Seo & Armstrong 2009 [P]; {_V}", True, warn=(0.25, 0.85)),
    "slip_angle_consistency_deg": Ref(0, 1.0, "deg", "slip angle minus atan(effective mu) on the inclined plane",
                                      "physics regression (Coulomb)", kind="design", warn=(0, 2.0)),
    "pad_compression_0p5N_mm": Ref(1.24, 1.72, "mm", "fingertip pulp compression at 0.5 N (Wu 2003's fits: ~1.3-1.5 "
                                   "mm; band from A 0.17-0.24 N, b 2.1-2.9)",
                                   f"Wu, Dong, Smutz & Rakheja 2003, Med Eng Phys 25:397 [S/D]; {_V}", True,
                                   warn=(0.9, 2.2)),
    "pad_compression_1N_mm": Ref(1.63, 2.33, "mm", "fingertip pulp compression at 1 N (Wu 2003: 1.8-2.0 mm; Serina "
                                 "1997: compliant below 1 N)", f"Wu et al. 2003 [S/D], Serina 1997 [P]; {_V}", True,
                                 warn=(1.2, 2.8)),
    "torsion_1sd": Ref(None, None, "mm", "torsional slip coefficient T / F = 6.74 (+-1.31) F^-0.24 mm (glass, 20 deg/s)",
                       f"du Bois de Dunilac et al. 2023, J R Soc Interface 20:20220809 (n = 7) [P]; {_V}", True),
}


# Fingerpad friction on smooth glass vs load (Andre 2011 via Adams 2013, Table 2: the driest subject 1.1 at 0.6 N and
# 0.8 at 5 N, the wettest 2.3 at 0.58 N and 1.0 at 5 N; power laws through those points). Smooth plastic: fingerpad mu
# on PP >= glass (Pasumarty via Adams 2013); smooth vinyl at 20-40 N matches the glass law (Buchholz 1988). Hydration
# is the uncontrolled variable: the model is "normal" skin, between the two subjects.
_MU_DRY = (1.1, 0.6, 0.8, 5.0)
_MU_MOIST = (2.3, 0.58, 1.0, 5.0)


def _mu_law(p, F: float) -> float:
    m1, f1, m2, f2 = p
    b = math.log(m2 / m1) / math.log(f2 / f1)
    return m1 * (F / f1) ** b


def mu_fingerpad_band(F: float, material: str = "glass") -> Ref:
    """Load-dependent fingerpad mu band at F (N): ok between the dry and the moist subject's law, warn 25 % beyond."""
    lo, hi = _mu_law(_MU_DRY, F), _mu_law(_MU_MOIST, F)
    mat = "smooth glass" if material == "glass" else "smooth plastic (>= glass: judged against the glass law)"
    return Ref(round(lo, 3), round(hi, 3), "", f"fingerpad on {mat} at {F:.2g} N: dry {lo:.2f} - moist {hi:.2f} "
               "(hydration uncontrolled; the model is normal skin)",
               f"Andre 2011 via Adams 2013, Table 2 [S]; Pasumarty via Adams 2013; Buchholz 1988 [P]; {_V}", True,
               warn=(round(0.75 * lo, 3), round(1.25 * hi, 3)))


def ref_band_at(key: str, F: float) -> Ref:
    """Force-dependent references: torsion (du Bois 2023, +-1 SD ok, +-2 SD warn)."""
    if key == "torsion":
        k, sk, e = 6.74, 1.31, -0.24
        f = F ** e
        return Ref((k - sk) * f, (k + sk) * f, "mm", f"T / F at {F:g} N: {k * f:.2f} mm (+-1 SD ok, +-2 SD warn)",
                   REFS["torsion_1sd"].source, REFS["torsion_1sd"].verified, warn=((k - 2 * sk) * f, (k + 2 * sk) * f))
    raise KeyError(key)


def verdict(value, ref: Ref) -> str:
    """ok / warn / fail of `value` against `ref` ("info" when the reference has no bounds or value is None)."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "fail" if ref.lo is not None or ref.hi is not None else "info"
    if ref.lo is None and ref.hi is None:
        return "info"
    lo, hi = ref.band()
    if lo <= value <= hi:
        return "ok"
    wl, wh = ref.warn_band()
    return "warn" if wl <= value <= wh else "fail"


def in_range(value, ref: Ref) -> bool:
    lo, hi = ref.band()
    return value is not None and lo <= value <= hi


def check(cid: str, group: str, claim: str, measure: str, value, unit: str, ref: Ref | str, owner: str,
          detail: dict | None = None, not_measured: str | None = None) -> dict:
    """One check row: the measured value against its reference (a REFS key, or a Ref). not_measured: the reason the
    value does not exist in this run (verdict "info", e.g. the cup slid off the hand before it could rest)."""
    r = REFS[ref] if isinstance(ref, str) else ref
    v = None if value is None else float(value)
    row = {"id": cid, "group": group, "claim": claim, "measure": measure, "value": v, "unit": unit,
           "ref_key": ref if isinstance(ref, str) else None, "reference": r.describe(), "source": r.source,
           "ref_kind": r.kind, "verified": r.verified, "ok_band": [r.lo, r.hi],
           "verdict": "info" if not_measured else verdict(v, r), "owner": OWNER.get(owner, owner),
           "detail": detail or {}}
    if not_measured:
        row["not_measured"] = not_measured
    return row


# =================================================================================================================
# rig
# =================================================================================================================
ARM = {s: [f"{s}Shoulder", f"{s}Arm", f"{s}ForeArm", f"{s}Hand"] for s in ("Right", "Left")}
HAND = {s: [f"{s}Hand"] + [f"{s}HandThumb{k}" for k in (1, 2, 3)]
        + [f"{s}Hand{f}{k}" for f in ("Index", "Middle", "Ring", "Pinky") for k in (2, 3, 4)] for s in ("Right", "Left")}
TRUNK = ["Hips", "Spine1", "Spine2", "Chest"]
STATIC = ["table", "chair", "floor"]


def source_hash() -> str:
    """Hash of hoigenbench/sim/*.py (+ objects/): which physics a result was measured on."""
    h = hashlib.sha1()
    root = REPO / "hoigenbench" / "sim"
    for f in sorted(root.rglob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def variant_spec(variant: str) -> dict:
    """VARIANTS[base] for "base" or "base+key=value+..." (extra body keys on top of the preset, e.g.
    "smplx_v3+dynamics=v3" to preview an option before it joins the preset)."""
    base, *extra = variant.split("+")
    v = copy.deepcopy(VARIANTS[base])
    for kv in extra:
        k, val = kv.split("=", 1)
        v["body"][k] = val
    if extra:
        v["label"] += " (" + ", ".join(extra) + ")"
    return v


def overrides_for(variant: str, objects: tuple[str, ...] = (), seat: float | None = None,
                  extra: dict | None = None, no_water: bool = True) -> dict:
    """drink_water overrides for a variant: subject, body preset, only the named objects (a threaded bottle without
    its particle water unless no_water is False), optional seat height."""
    from hoigenbench.tasks import load_task
    v = variant_spec(variant)
    task = load_task("drink_water")
    objs = [copy.deepcopy(o) for o in task.spec["scene"]["objects"] if o["name"] in objects]
    for o in objs:
        if no_water and o.get("type") == "threaded_bottle":
            o["params"] = {**(o.get("params") or {}), "fill_as_mass": True}
    ov: dict = {"subject": dict(v["subject"]), "body": dict(v["body"]), "scene": {"objects": objs}}
    if seat is not None:
        furn = copy.deepcopy(task.spec["scene"]["furniture"])
        for it in furn:
            if it.get("type") == "chair":
                it["params"] = {**it.get("params", {}), "seat_height": float(seat)}
        ov["scene"]["furniture"] = furn
    if extra:
        ov.update(extra)
    return ov


class Rig:
    """drink_water's scene for one variant (objects removed unless named), settled at its start; helpers to drive
    joints, step the benchmark's way and read contacts."""

    def __init__(self, variant: str = "smplx_v3", objects: tuple[str, ...] = (), seat: float | None = None,
                 extra: dict | None = None, no_water: bool = True):
        import mujoco
        from hoigenbench.sim.body import actuation
        from hoigenbench.sim.scene import build_scene
        from hoigenbench.tasks import load_task
        self.variant = variant
        self.task = load_task("drink_water")
        self.sc = build_scene(self.task, overrides_for(variant, objects, seat, extra, no_water))
        self.m = self.sc.model
        self.d = mujoco.MjData(self.m)
        self.qpos0, self.qvel0, self.ctrl0 = self.sc.initial_state()
        self.act = actuation(self.m)
        self.aidx = {n: i for i, n in enumerate(self.sc.actuator_names)}
        self.jidx = {n: i for i, n in enumerate(self.sc.joint_names)}
        self.ent = {n: i for i, n in enumerate(self.sc.entities)}
        self.dt = float(self.m.opt.timestep)
        self.reset()

    # ---- state ------------------------------------------------------------------------------------------------------
    def reset(self, qpos=None, qvel=None, ctrl=None) -> None:
        import mujoco
        from hoigenbench.sim.contacts import ContactAggregator
        from hoigenbench.sim.env import set_channels
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.qpos0 if qpos is None else qpos
        d.qvel[:] = self.qvel0 if qvel is None else qvel
        d.ctrl[:] = self.ctrl0 if ctrl is None else ctrl
        set_channels(m)
        for h in self.sc.hooks:
            h.bind(m, d)
        mujoco.mj_forward(m, d)
        for h in self.sc.hooks:
            h.reset(m, d)
        self.agg = ContactAggregator(m, self.sc.geom_entity, self.sc.geom_group, self.sc.entities)

    def snapshot(self) -> tuple:
        return self.d.qpos.copy(), self.d.qvel.copy(), self.d.ctrl.copy()

    def stiffness(self, s: float | None) -> None:
        """Every stiffness group at s (None: defaults)."""
        from hoigenbench.sim.env import set_channels
        set_channels(self.m, stiffness=None if s is None else [float(s)] * 6)

    def stiffness_groups(self, values: dict) -> None:
        """Named stiffness groups (body.STIFFNESS_GROUPS) at the given values, the others at 1.0."""
        from hoigenbench.sim.body import STIFFNESS_GROUPS
        from hoigenbench.sim.env import set_channels
        set_channels(self.m, stiffness=[float(values.get(g, 1.0)) for g in STIFFNESS_GROUPS])

    # ---- joints -----------------------------------------------------------------------------------------------------
    def q(self, j: str) -> float:
        """Joint angle (deg)."""
        return math.degrees(float(self.d.qpos[self.sc.joint_qadr[self.jidx[j]]]))

    def qd(self, j: str) -> float:
        """Joint speed (deg/s)."""
        return math.degrees(float(self.d.qvel[self.sc.joint_dadr[self.jidx[j]]]))

    def has(self, a: str) -> bool:
        return a in self.aidx

    def set_target(self, a: str, deg: float) -> float:
        """PD target (deg) of actuator `a`, clipped to its ctrlrange; returns the target set (deg)."""
        i = self.aidx[a]
        lo, hi = self.sc.ctrlrange[i]
        self.d.ctrl[i] = float(np.clip(math.radians(deg), lo, hi))
        return math.degrees(self.d.ctrl[i])

    def set_targets(self, tg: dict) -> None:
        for k, v in tg.items():
            if self.has(k):
                self.set_target(k, v)

    def target(self, a: str) -> float:
        return math.degrees(float(self.d.ctrl[self.aidx[a]]))

    def hold_here(self, prefix: tuple[str, ...] | None = None) -> None:
        """ctrl = current joint angle for every joint actuator (optionally only names starting with `prefix`)."""
        for i, j in enumerate(self.sc.actuator_joint):
            if j >= 0 and (prefix is None or self.sc.actuator_names[i].startswith(prefix)):
                lo, hi = self.sc.ctrlrange[i]
                self.d.ctrl[i] = float(np.clip(self.d.qpos[self.sc.joint_qadr[j]], lo, hi))

    # ---- stepping -----------------------------------------------------------------------------------------------------
    def step(self, n: int = 1) -> None:
        from hoigenbench.sim.env import physics_step
        physics_step(self.m, self.d, self.sc.root_dof, self.sc.hooks, n, None, self.act)

    def run(self, seconds: float) -> None:
        self.step(max(1, int(round(seconds / self.dt))))

    def move(self, targets: dict, T: float, hold: float = 0.0, sample=None) -> list:
        """Minimum-jerk interpolation of the named targets from their current values over T s (then hold); `sample`
        (callable) is called after every physics step and its returns collected."""
        start = {k: self.target(k) for k in targets if self.has(k)}
        out = []
        n = max(1, int(round(T / self.dt)))
        for i in range(n):
            s = minjerk((i + 1) / n)
            for k, v0 in start.items():
                self.set_target(k, v0 + (targets[k] - v0) * s)
            self.step(1)
            if sample is not None:
                out.append(sample())
        for _ in range(int(round(hold / self.dt))):
            self.step(1)
            if sample is not None:
                out.append(sample())
        return out

    # ---- bodies, geoms, contacts --------------------------------------------------------------------------------------------
    def body_pos(self, name: str) -> np.ndarray:
        return self.d.xpos[self.m.body(name).id].copy()

    def body_mat(self, name: str) -> np.ndarray:
        return self.d.xmat[self.m.body(name).id].reshape(3, 3).copy()

    def entity_geoms(self, ents) -> np.ndarray:
        idx = [self.ent[e] for e in ents if e in self.ent]
        return np.nonzero(np.isin(self.sc.geom_entity, idx))[0]

    def body_geoms(self, names, collide_only: bool = True) -> np.ndarray:
        """Geoms of the named MuJoCo bodies (and their pad child bodies), colliding ones only by default."""
        m = self.m
        ids = set()
        for b in range(m.nbody):
            nm = m.body(b).name
            if nm in names or any(nm.startswith(f"{n}_pad") for n in names):
                ids.add(b)
        g = np.nonzero(np.isin(m.geom_bodyid, list(ids)))[0]
        if collide_only:
            g = g[(m.geom_contype[g] != 0) | (m.geom_conaffinity[g] != 0) | self._in_pairs(g)]
        return g

    def _in_pairs(self, g: np.ndarray) -> np.ndarray:
        m = self.m
        s = set(m.pair_geom1.tolist()) | set(m.pair_geom2.tolist())
        return np.array([int(x) in s for x in g], bool)

    def contacts(self, ents_a, ents_b) -> dict:
        """Active contacts between two entity sets now: summed normal force (N), max raw depth (mm), their count, the
        solref of each contact (MuJoCo's combined parameters), the geoms involved."""
        import mujoco
        m, d = self.m, self.d
        A = {self.ent[e] for e in ents_a if e in self.ent}
        B = {self.ent[e] for e in ents_b if e in self.ent}
        ge = self.sc.geom_entity
        F, raw, n, sol, geoms = 0.0, 0.0, 0, [], []
        pz = 0.0
        f6 = np.zeros(6)
        elliptic = m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        for i in range(d.ncon):
            c = d.contact[i]
            ea, eb = ge[c.geom1], ge[c.geom2]
            if not ((ea in A and eb in B) or (ea in B and eb in A)):
                continue
            if c.efc_address >= 0:
                if elliptic:
                    fi = float(d.efc_force[c.efc_address])
                else:
                    mujoco.mj_contactForce(m, d, i, f6)
                    fi = float(f6[0])
                F += fi
                pz += fi * float(c.pos[2])
            raw = max(raw, max(0.0, -float(c.dist)))
            n += 1
            sol.append((float(c.solref[0]), float(c.solref[1])))
            geoms.append((int(c.geom1), int(c.geom2)))
        return {"F": F, "raw_mm": raw * 1e3, "n": n, "solref": sol, "geoms": geoms,
                "z": pz / F if F > 1e-9 else None}

    def logged(self, ents_a, ents_b) -> dict:
        """What the benchmark's contact log records for the pairs between two entity sets this step (one physics step
        aggregated by sim/contacts.ContactAggregator): max logged depth and max raw depth (mm), summed force."""
        self.agg.begin()
        self.agg.add_step(self.m, self.d)
        tc = self.agg.finish()
        A = {self.ent[e] for e in ents_a if e in self.ent}
        B = {self.ent[e] for e in ents_b if e in self.ent}
        dep, raw, F = 0.0, 0.0, 0.0
        for k in range(len(tc)):
            a, b = int(tc.a[k]), int(tc.b[k])
            if (a in A and b in B) or (a in B and b in A):
                dep = max(dep, float(tc.depth[k]))
                raw = max(raw, float(tc.depth_raw[k]))
                F += float(tc.force[k])
        return {"logged_mm": dep * 1e3, "raw_mm": raw * 1e3, "F": F}

    def external_force(self, ents) -> float:
        """Summed normal force between the named entities and everything else (N)."""
        others = [e for e in self.sc.entities if e not in ents]
        return self.contacts(ents, others)["F"]

    def _pairs(self) -> dict:
        """{(g1, g2) sorted: allowance mm} of the explicit <pair>s (cached per rig)."""
        if getattr(self, "_pair_map", None) is None:
            m = self.m
            self._pair_map = {(min(int(a), int(b)), max(int(a), int(b))): -float(mg) * 1e3
                              for a, b, mg in zip(m.pair_geom1, m.pair_geom2, m.pair_margin)}
        return self._pair_map

    def can_collide(self, a: int, b: int) -> bool:
        """False only for a self-collision stand-in (contype = conaffinity = 0: it collides through explicit pairs
        alone) against a geom it has no pair with: it is another region's stand-in (e.g. Spine1_sc* exist for the
        thighs only). Primary colliders always count, collidable or not: an excluded pair's overlap is real and
        unresisted (c000 v2). (The collider agent's diagnosis, 2026-11-13.)"""
        if (min(a, b), max(a, b)) in self._pairs():
            return True
        m = self.m
        standin = lambda g: m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
        return not (standin(a) or standin(b))

    def geom_overlap(self, ga, gb, cutoff: float = 0.2) -> tuple[float, tuple]:
        """Deepest raw overlap (mm, >= 0) between two geom sets by mj_geomDistance (no margin / allowance subtracted),
        over the pairs that can collide (can_collide)."""
        import mujoco
        m, d = self.m, self.d
        fp = np.zeros(6)
        best, pair = 0.0, (-1, -1)
        for a in ga:
            for b in gb:
                if not self.can_collide(int(a), int(b)):
                    continue
                dist = mujoco.mj_geomDistance(m, d, int(a), int(b), cutoff, fp)
                if -dist > best:
                    best, pair = -dist, (int(a), int(b))
        return best * 1e3, pair

    def geom_pair_allowance(self, a: int, b: int) -> float:
        """The explicit pair's allowance (negative margin, mm) of one geom pair (0 if none)."""
        if a < 0 or b < 0:
            return 0.0
        return max(0.0, self._pairs().get((min(a, b), max(a, b)), 0.0))

    def pair_allowance(self, ga, gb) -> float:
        """Largest explicit-pair allowance (negative margin, mm) between two geom sets (0 if none)."""
        m = self.m
        sa, sb = set(int(x) for x in ga), set(int(x) for x in gb)
        best = 0.0
        for p in range(m.npair):
            g1, g2 = int(m.pair_geom1[p]), int(m.pair_geom2[p])
            if (g1 in sa and g2 in sb) or (g1 in sb and g2 in sa):
                best = max(best, -float(m.pair_margin[p]) * 1e3)
        return best

    def meta(self) -> dict:
        b = self.sc.body
        return {"variant": self.variant, "label": variant_spec(self.variant)["label"],
                "subject": {k: self.sc.constants["subject"].get(k) for k in ("set", "version", "id", "mass_kg",
                                                                             "stature_m")},
                "body": {k: getattr(b, k, None) for k in ("hand", "pads", "strength", "limits")}
                | dict(getattr(b, "options", {}) or {}),
                "timestep": self.dt, "sim_source": source_hash()}


def ik(rig: Rig, targets: dict, joints: list[str], iters: int = 300, reg: float = 1e-3, tol: float = 1e-4,
       weights: dict | None = None, avoid: list | None = None, clearance: float = 0.005, w_avoid: float = 3.0,
       q_init: dict | None = None) -> tuple[dict, float]:
    """Joint angles (deg) placing body origins at world points: damped least squares on a kinematics-only copy of the
    current state (no contacts, the root fixed), joint ranges respected. targets {body: (3,)}. avoid: [(moving geoms,
    obstacle geoms), ...]: a non-penetration term keeps each moving geom `clearance` off the obstacles (rows along the
    separation normal at the nearest points, active within the clearance), so the posture does not put a limb inside
    the body; an entry may carry its own clearance as a third element (negative: allowed into the collider, a light
    touch). q_init {joint: deg}: the starting guess. Returns the solution for `joints` and the residual (m, max over
    targets)."""
    import mujoco
    m = rig.m
    d = mujoco.MjData(m)
    d.qpos[:] = rig.d.qpos
    for j, v in (q_init or {}).items():
        d.qpos[rig.sc.joint_qadr[rig.jidx[j]]] = math.radians(v)
    qadr = np.array([rig.sc.joint_qadr[rig.jidx[j]] for j in joints])
    dadr = np.array([rig.sc.joint_dadr[rig.jidx[j]] for j in joints])
    rng = np.array([rig.sc.joint_ranges[rig.jidx[j]] for j in joints])
    bids = {b: m.body(b).id for b in targets}
    jac = np.zeros((3, m.nv))
    w = weights or {}
    pairs = []
    for av in (avoid or []):
        ga, gb = av[0], av[1]
        cl = float(av[2]) if len(av) > 2 else clearance
        pairs += [(int(a), int(b), cl) for a in ga for b in gb if rig.can_collide(int(a), int(b))]
    fp = np.zeros(6)
    res = np.inf
    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        rows, errs = [], []
        for b, p in targets.items():
            mujoco.mj_jacBody(m, d, jac, None, bids[b])
            k = float(w.get(b, 1.0))
            rows.append(k * jac[:, dadr].copy())
            errs.append(k * (np.asarray(p, float) - d.xpos[bids[b]]))
        res = max(float(np.linalg.norm(x)) / max(float(w.get(b, 1.0)), 1e-9) for x, b in zip(errs, targets))
        for a, b, cl in pairs:
            dist = mujoco.mj_geomDistance(m, d, a, b, max(cl, 0.0) + 0.05, fp)
            if dist >= cl:
                continue
            pa, pb = fp[:3].copy(), fp[3:].copy()
            # away from b: (pa - pb) when apart, (pb - pa) when overlapping (mj_geomDistance's witness points)
            n = (pa - pb) if dist > 0 else (pb - pa)
            nn = np.linalg.norm(n)
            if nn < 1e-6:                                 # touching: the line of the geoms' centres
                n = d.geom_xpos[a] - d.geom_xpos[b]
                nn = np.linalg.norm(n)
            n = n / max(nn, 1e-9)
            mujoco.mj_jac(m, d, jac, None, pa, int(m.geom_bodyid[a]))
            rows.append(w_avoid * (n @ jac[:, dadr])[None, :])
            errs.append(np.array([w_avoid * (cl - dist)]))
        J, e = np.vstack(rows), np.concatenate(errs)
        if res < tol and len(rows) == len(targets):
            break
        dq = np.linalg.solve(J.T @ J + reg * np.eye(len(joints)), J.T @ e)
        dq = np.clip(dq, -0.1, 0.1)
        d.qpos[qadr] = np.clip(d.qpos[qadr] + dq, rng[:, 0], rng[:, 1])
    return {j: math.degrees(float(d.qpos[a])) for j, a in zip(joints, qadr)}, res


def minjerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


# =================================================================================================================
# results
# =================================================================================================================
def write(group: str, variant: str, res: dict, out_dir: Path = OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{group}_{variant}.json"
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(res, indent=1, default=_json_default))
    os.replace(tmp, p)
    return p


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def load(group: str, variant: str, out_dir: Path = OUT_DIR) -> dict | None:
    p = out_dir / f"{group}_{variant}.json"
    return json.loads(p.read_text()) if p.exists() else None


def run_group(group: str, variant: str, out_dir: Path = OUT_DIR) -> dict:
    import importlib
    mod = importlib.import_module(f"hoigenbench.validation.functional_{group}")
    t0 = time.time()
    res = mod.run(variant)
    res["group"] = group
    res["wall_s"] = round(time.time() - t0, 1)
    res["generated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write(group, variant, res, out_dir)
    return res


# ---- evidence rows ---------------------------------------------------------------------------------------------------
QUESTION = {"motion": "q1", "support": "q2", "selfpen": "q2", "seat": "q1", "contact": "q2"}
GROUP_TITLE = {"motion": "Free movement and functional strength", "support": "Support and impact",
               "selfpen": "Self-contact, raw overlap", "seat": "Sitting, out of sample", "contact": "Contact rig"}


def _value_text(c: dict | None) -> str:
    if c is None:
        return "not measured"
    v = c.get("value")
    if v is None:
        return "n/a"
    u = c.get("unit") or ""
    return f"{_fmt(v)} {u}".strip()


def rescore(c: dict) -> dict:
    """A stored check re-judged against the current REFS (by its ref_key): references change without re-running the
    physics. Checks with an inline reference, or not measured, keep their stored verdict."""
    key = c.get("ref_key")
    if not key or key not in REFS or c.get("not_measured"):
        return c
    r = REFS[key]
    return {**c, "reference": r.describe(), "source": r.source, "ref_kind": r.kind, "verified": r.verified,
            "ok_band": [r.lo, r.hi], "verdict": verdict(c.get("value"), r)}


def evidence(out_dir: Path = OUT_DIR, variants=("smplx_v3", "c000_v3", "c000_v2")) -> dict:
    """evidence_functional.json: one row per check (the SMPL-X v3 value as `ours`, c000 v3 / v2 beside it), in the
    evidence page's row schema (group, claim, measure, ours, reference, source, verdict, note, c000, replay), plus the
    machine-readable values. For tools/build_viewer_site.py to consume (not wired in yet)."""
    by: dict[str, dict[str, dict]] = {}
    meta = {}
    order: list[str] = []
    for g in GROUPS:
        for v in variants:
            r = load(g, v, out_dir)
            if not r:
                continue
            meta.setdefault(v, r.get("meta"))
            for c in r.get("checks", []):
                c = rescore(c)
                if c["id"] not in by:
                    by[c["id"]] = {}
                    order.append(c["id"])
                by[c["id"]][v] = {**c, "_group": g}
    rows = []
    tally = {"ok": 0, "warn": 0, "fail": 0, "info": 0}
    for cid in order:
        cs = by[cid]
        main = cs.get(variants[0]) or next(iter(cs.values()))
        s = cs.get("smplx_v3")
        verdict_ = s["verdict"] if s else "pending"
        if s:
            tally[verdict_] = tally.get(verdict_, 0) + 1
        note = []
        if s and verdict_ in ("warn", "fail"):
            note.append(f"owner: {s['owner']}")
        if not main["verified"] and main["ref_kind"] == "human":
            note.append("reference not yet confirmed by the references verifier")
        if main["ref_kind"] == "design":
            note.append("design target (no human data)")
        rows.append({
            "question": QUESTION[main["_group"]], "group": main["group"], "claim": main["claim"],
            "measure": main["measure"], "ours": _value_text(s), "reference": main["reference"],
            "source": main["source"], "verdict": verdict_ if verdict_ != "info" else "gap",
            "note": "; ".join(note), "c000": _value_text(cs.get("c000_v3")),
            "c000_v2": _value_text(cs.get("c000_v2")), "replay": [],
            "id": cid, "values": {v: (c["value"], c["verdict"]) for v, c in cs.items()},
            "unit": main["unit"], "ok_band": main["ok_band"], "verified": main["verified"],
            "ref_kind": main["ref_kind"], "owner": main["owner"]})
    ev = {"version": 1, "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
          "subject": "SMPL-X neutral (body v3)", "compare": "SOMA-X c000 (body v3; body v2 where measured)",
          "intro": "Functional realism: how the simulated body moves, rests, takes impacts, touches itself and sits, "
                   "measured in drink_water's scene and compared with human ranges. Generated by "
                   "hoigenbench.validation.functional; thresholds in REFS (one place). Rows whose reference is not yet "
                   "confirmed say so.",
          "tally": tally, "meta": meta, "rows": rows}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evidence_functional.json").write_text(json.dumps(ev, indent=1, default=_json_default))
    (out_dir / "summary.md").write_text(summary_md(ev))
    return ev


def summary_md(ev: dict) -> str:
    lines = [f"# Functional realism ({ev['generated']})", "",
             f"SMPL-X v3 tally: {ev['tally']}", "",
             "| id | claim | SMPL-X v3 | c000 v3 | c000 v2 | reference | verdict | owner |",
             "|---|---|---|---|---|---|---|---|"]
    for r in ev["rows"]:
        lines.append(f"| {r['id']} | {r['claim']} | {r['ours']} | {r['c000']} | {r['c000_v2']} | {r['reference']} | "
                     f"{r['verdict']} | {r['owner'] if r['verdict'] in ('warn', 'fail') else ''} |")
    return "\n".join(lines) + "\n"


def write_test_gaps(groups=GROUPS, variants=("smplx_v3", "c000_v3"), out_dir: Path = OUT_DIR,
                    note: str = "") -> dict:
    """Rewrite the GAPS / CHECK_IDS block of tests/test_functional_<group>.py from the stored results, re-judged
    against REFS: every warn / fail becomes an xfail(strict=False) reason with its value and owner. Run after a
    re-run (`--test-gaps`), then review the diff: a check that left the list has been fixed."""
    out = {}
    for group in groups:
        ids, gaps = [], {}
        for v in variants:
            r = load(group, v, out_dir)
            if not r:
                continue
            gaps[v] = {}
            for c in r.get("checks", []):
                c = rescore(c)
                if c["id"] not in ids:
                    ids.append(c["id"])
                if c["verdict"] in ("warn", "fail"):
                    lo, hi = c["ok_band"]
                    band = f"{lo if lo is not None else '-inf'}..{hi if hi is not None else 'inf'}"
                    val = "n/a" if c["value"] is None else f"{c['value']:.3g} {c['unit']}".strip()
                    gaps[v][c["id"]] = f"{val} ({c['verdict']}; ok {band}); owner: {c['owner']}"
        when = (r or {}).get("generated", "?")
        src = (r or {}).get("meta", {}).get("sim_source", "?")
        lines = [f"# Generated by functional.write_test_gaps from the stored results ({when}, sim {src}{note}),",
                 "# judged against functional.REFS (results/body_v3/smplx/functional/<group>_<variant>.json). Every check",
                 "# not listed must be ok; a listed one is xfail(strict=False) with its value and owner (warn = outside",
                 "# the range, inside the warn band). Regenerate after a re-run: --test-gaps.",
                 "GAPS = {"]
        for v, g in gaps.items():
            lines.append(f'    "{v}": {{')
            for k, txt in g.items():
                lines.append(f'        "{k}":\n            "{txt}",')
            lines.append("    },")
        lines += ["}", "CHECK_IDS = ["] + [f'    "{i}",' for i in ids] + ["]"]
        block = "\n".join(lines) + "\n"
        tp = REPO / "tests" / f"test_functional_{group}.py"
        txt = tp.read_text()
        i0 = txt.index("# Generated ")
        i1 = txt.index('@pytest.fixture(scope="module")\ndef full(')
        tp.write_text(txt[:i0] + block + "\n\n" + txt[i1:])
        out[group] = {v: len(g) for v, g in gaps.items()}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hoigenbench.validation.functional", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="*", default=["smplx_v3", "c000_v3"],
                    help=f"{list(VARIANTS)}, optionally with +key=value body keys (e.g. smplx_v3+dynamics=v3)")
    ap.add_argument("--groups", nargs="*", default=list(GROUPS), choices=list(GROUPS))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--evidence-only", action="store_true", help="only rebuild evidence_functional.json")
    ap.add_argument("--test-gaps", action="store_true",
                    help="also rewrite the slow tests' GAPS / CHECK_IDS from the stored results (review the diff)")
    a = ap.parse_args(argv)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    out = Path(a.out)
    if not a.evidence_only:
        for v in a.variants:
            for g in a.groups:
                t0 = time.time()
                res = run_group(g, v, out)
                bad = [c for c in res.get("checks", []) if c["verdict"] in ("warn", "fail")]
                print(f"[{v} {g}] {len(res.get('checks', []))} checks, {len(bad)} warn/fail, {time.time() - t0:.0f} s",
                      flush=True)
                for c in res.get("checks", []):
                    print(f"   {c['verdict']:5s} {c['id']:44s} {_value_text(c):>16s}   ref {c['reference'][:70]}",
                          flush=True)
    ev = evidence(out)
    print("evidence:", out / "evidence_functional.json", ev["tally"])
    if a.test_gaps:
        print("test gaps:", write_test_gaps(out_dir=out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
