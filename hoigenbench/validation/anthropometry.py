"""Anthropometry of a subject against published human references (the evidence page's "Is the body realistic?").

    .venv/bin/python -m hoigenbench.validation.anthropometry [--subject smplx/v1_1/neutral] [--out FILE]

Measured on the subject's own skin (hoigenbench.sim.colliders.skin: the generated SMPL-X skin at the straightened
T-pose, its seated and arms-down skins) and its subject.json (stature, hand size, popliteal height, segment masses
from the voxelised skin: hoigenbench.sim.smplx_body), then compared with:

* ANSUR II (Gordon C. C. et al. 2014, "2012 Anthropometric Survey of U.S. Army Personnel: Methods and Summary
  Statistics", NATICK/TR-15/007; public data files ANSUR_II_MALE_Public.csv, n = 4082, and ANSUR_II_FEMALE_Public.csv,
  n = 1986, US Army, public domain). The statistics below (mean, SD, 5th / 50th / 95th percentile, mm; weight kg)
  were computed once by us from those two files on 2026-11-13 and are hard-coded here, so nothing reads the files at
  run time. ANSUR II is a military population (age 17-58, mean 29-30 y): fitter and more male-typical than the general
  population.
* de Leva P. 1996, "Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters", J Biomech 29:1223-1230
  (Table 4: segment lengths between joint centres and mass fractions; physical-education students, stature 174.1 cm men /
  173.5 cm women), and Dempster W. T. 1955 (WADC TR 55-159; cadavers) for the mass fractions.

The neutral body has no sex, so each measure is compared with the men's and the women's ranges together: verdict ok
when it lies inside the union of the two 5th-95th percentile ranges (ANSUR) or inside the men-women span +-5 % (de
Leva lengths, scaled to this stature), warn within one more SD (ANSUR) or +-10 % (lengths), fail beyond. Mass
fractions: ok inside the span of de Leva men / women and Dempster, warn within 25 % of it, fail beyond.

Measures and how they differ from ANSUR's landmark definitions (stated per row in the output too):
* stature: highest minus lowest skin vertex at the T-pose (ANSUR: standing erect, head in the Frankfort plane).
* sitting height: top of the head above the lowest pelvis / thigh skin of the skin seated at 90 deg hip flexion
  (colliders.seated_full; the trunk as at the T-pose). ANSUR: sitting erect on a flat surface.
* hip breadth, standing: widest horizontal extent of the pelvis and thigh skin from 10 cm below to 10 cm above the hip
  joints
  (ANSUR: maximum breadth across the hips). The rest pose's legs are abducted 4 deg about the hip joints (generator
  3), which widens the thighs just below the joints by at most a few mm per side.
* hip breadth, sitting: widest horizontal extent of the pelvis and thigh skin seated at 90 deg.
* bideltoid breadth: widest horizontal extent of the clavicle and upper-arm skin from 12 cm below to 5 cm above the
  shoulder joints in the arms-down skin (drink_water's seated arms: shoulder abduction 20 deg, flexion 18 deg), so the
  abducted arms make it an upper bound. ANSUR: arms hanging at the sides.
* hand length / breadth: subject.json (smplx_body: wrist joint to the middle fingertip; knuckle width), as ANSUR.
* foot length: heel to toe tip along the foot (skin of the foot and toes). ANSUR: heel to the longest toe.
* popliteal height: subject.json (smplx_body.popliteal_height), as ANSUR (seated, knee at 90 deg).
* segment lengths: distances between joint centres (shoulder-elbow, elbow-wrist, hip-knee, knee-ankle), as de Leva.
* mass: subject.json (closed skin x regional Dempster segment densities, smplx_body.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SUBJECT = {"set": "smplx", "version": "v1_1", "id": "neutral"}
OUT = REPO / "results" / "body_v3" / "smplx" / "anthropometry.json"

# ---- references ----------------------------------------------------------------------------------------------------
ANSUR2_SOURCE = ("ANSUR II (Gordon et al. 2014, NATICK/TR-15/007), public data files, statistics computed by us "
                 "(men n = 4082, women n = 1986)")
# {measure: {sex: (mean, sd, p5, p50, p95)}} mm (weightkg in kg)
ANSUR2 = {
    "stature": {"male": (1756.2, 68.6, 1648.0, 1755.0, 1870.0), "female": (1628.5, 64.2, 1525.0, 1626.0, 1740.0)},
    "sittingheight": {"male": (918.3, 35.7, 860.0, 918.0, 977.0), "female": (856.6, 33.1, 803.0, 857.0, 912.0)},
    "biacromialbreadth": {"male": (415.7, 19.2, 384.0, 415.0, 447.0), "female": (365.3, 18.3, 335.0, 365.0, 396.0)},
    "bideltoidbreadth": {"male": (510.4, 32.5, 459.0, 509.0, 567.0), "female": (450.3, 28.7, 406.0, 450.0, 499.0)},
    "hipbreadth": {"male": (345.7, 24.2, 308.0, 344.0, 387.0), "female": (353.8, 26.7, 311.0, 353.0, 400.0)},
    "hipbreadthsitting": {"male": (379.3, 30.2, 333.0, 378.0, 431.0), "female": (399.0, 32.7, 348.0, 397.0, 456.0)},
    "handlength": {"male": (193.3, 9.9, 177.0, 193.0, 210.0), "female": (181.1, 10.1, 165.0, 180.0, 199.0)},
    "handbreadth": {"male": (88.3, 4.4, 81.0, 88.0, 96.0), "female": (78.2, 3.8, 72.0, 78.0, 85.0)},
    "footlength": {"male": (271.2, 13.1, 250.0, 271.0, 293.0), "female": (246.3, 12.4, 226.0, 246.0, 267.8)},
    "poplitealheight": {"male": (429.8, 24.8, 390.0, 430.0, 471.0), "female": (388.2, 23.6, 350.0, 387.0, 428.0)},
    "weightkg": {"male": (85.52, 14.22, 64.4, 84.6, 110.69), "female": (67.76, 10.98, 51.3, 66.8, 87.08)},
    # per-subject ratio sitting height / stature (dimensionless), same files
    "sitting_ratio": {"male": (0.5231, 0.0135, 0.4997, 0.5236, 0.5443),
                      "female": (0.5262, 0.0141, 0.5020, 0.5270, 0.5484)},
}
DE_LEVA_SOURCE = "de Leva 1996, J Biomech 29:1223, Table 4 (segment lengths between joint centres)"
DE_LEVA_STATURE_MM = {"male": 1741.0, "female": 1735.0}
# mm, men / women (upper arm SJC-EJC, forearm EJC-WJC, thigh HJC-KJC, shank KJC-LMAL)
DE_LEVA_LENGTH = {"upper_arm": (281.7, 275.1), "forearm": (268.9, 264.3), "thigh": (422.2, 368.5),
                  "shank": (434.0, 432.3)}
# % of body mass: de Leva 1996 Table 4 (men, women) and Dempster 1955
MASS_SOURCE = "de Leva 1996 Table 4 (men / women); Dempster 1955 via Winter Table 4.1 (cadavers; pelvis row Plagenhoef, living)"
MASS_PCT = {
    "head + neck": (6.94, 6.68, 8.1),
    "trunk (pelvis to chest + clavicles)": (43.46, 42.57, 49.7),
    "pelvis alone": (11.17, 12.47, 14.2),
    "upper arm": (2.71, 2.55, 2.8),
    "forearm": (1.62, 1.38, 1.6),
    "hand": (0.61, 0.56, 0.6),
    "thigh": (14.16, 14.78, 10.0),
    "shank": (4.33, 4.81, 4.65),
    "foot": (1.37, 1.29, 1.45),
}
MASS_LINKS = {
    "head + neck": ("Head", "Neck1", "Neck2"),
    "trunk (pelvis to chest + clavicles)": ("Hips", "Spine1", "Spine2", "Chest", "RightShoulder", "LeftShoulder"),
    "pelvis alone": ("Hips",),
    "upper arm": ("RightArm",), "forearm": ("RightForeArm",), "hand": ("RightHand*",), "thigh": ("RightLeg",),
    "shank": ("RightShin",), "foot": ("RightFoot", "RightToeBase"),
}
MASS_NOTES = {
    "pelvis alone": "The generated pelvis link spans the hip joints to SMPL-X's spine1 joint, 20.8 cm, where de Leva's "
                    "lower trunk spans 14.6 / 18.2 cm (men / women, to the omphalion); cut at those lengths this body's "
                    "lower trunk is still 15.3 / 18.6 % (regional densities): it is heavier through the hips and belly "
                    "than de Leva's physical-education students (boundary-free pelvis + thighs 43.75 % vs de Leva 42.0 "
                    "F / 39.5 M, Dumas 43.9 F / 38.8 M).",
    "trunk (pelvis to chest + clavicles)": "Includes the heavy pelvis (row below).",
    "hand": "SMPL-X's hand skin encloses 0.35 L: light against cadaver and student tables.",
    "foot": "Light, like the hand (SMPL-X's thin foot skin).",
}


def _subject(s: str | dict | None) -> dict:
    if s is None:
        return dict(DEFAULT_SUBJECT)
    if isinstance(s, dict):
        return dict(s)
    return dict(zip(("set", "version", "id"), str(s).split("/")))


# ---- measurement ---------------------------------------------------------------------------------------------------
def _extent_x(P: np.ndarray) -> float:
    return float(P[:, 0].max() - P[:, 0].min()) if len(P) else float("nan")


def measure(subject: str | dict | None = None) -> dict:
    """{measure: {"value_mm" | "value": float, "how": text}} on the subject's skin and subject.json."""
    from ..sim import colliders as C
    from ..sim.body import body_dir
    subj = _subject(subject)
    sk = C.skin(subj)
    js = json.loads((body_dir(subj) / "subject.json").read_text())
    ach = js.get("achieved", {})
    own = sk["owner"]
    skin = own != ""
    V = sk["V"]
    o = sk["origin"]
    out: dict[str, dict] = {}
    top = float(V[skin, 2].max())
    out["stature"] = {"value_mm": 1000 * (top - float(V[skin, 2].min())),
                      "how": "highest minus lowest skin vertex at the T-pose"}
    k90 = int(np.argmin(np.abs(sk["seated_deg"] - 90.0)))
    S = C.seated_full(sk, k90)
    seat = np.isin(own, ("Hips", "LeftLeg", "RightLeg"))
    out["sittingheight"] = {"value_mm": 1000 * (top - float(S[seat, 2].min())),
                            "how": f"top of the head above the lowest pelvis / thigh skin seated at "
                                   f"{sk['seated_deg'][k90]:.0f} deg hip flexion (trunk as at the T-pose)"}
    out["sitting_ratio"] = {"value": out["sittingheight"]["value_mm"] / out["stature"]["value_mm"],
                            "how": "sitting height / stature as above. The skin under the buttocks is not loaded (no "
                                   "soft-tissue compression on the seat), which makes it read high"}
    hip_z = 0.5 * (o["LeftLeg"][2] + o["RightLeg"][2])
    band = skin & (np.abs(V[:, 2] - hip_z) <= 0.10) & np.isin(own, ("Hips", "LeftLeg", "RightLeg"))
    out["hipbreadth"] = {"value_mm": 1000 * _extent_x(V[band]),
                         "how": "widest extent of the pelvis and thigh skin from 10 cm below to 10 cm above the hip "
                                "joints, standing (the legs are 4 deg abducted at the rest pose)"}
    out["hipbreadthsitting"] = {"value_mm": 1000 * _extent_x(S[seat]),
                                "how": f"widest extent of the pelvis and thigh skin seated at "
                                       f"{sk['seated_deg'][k90]:.0f} deg"}
    if "armsdown" in sk:
        A = sk["armsdown"]
        zs = 0.5 * (o["LeftArm"][2] + o["RightArm"][2])
        sel = skin & np.isin(own, ("LeftShoulder", "RightShoulder", "LeftArm", "RightArm")) & \
            (A[:, 2] >= zs - 0.12) & (A[:, 2] <= zs + 0.05)
        ad = (js.get("rest_pose") or {}).get("armsdown_deg") or {}
        out["bideltoidbreadth"] = {"value_mm": 1000 * _extent_x(A[sel]),
                                   "how": "widest extent of the clavicle and upper-arm skin from 12 cm below to 5 cm "
                                          "above the shoulder joints, arms-down skin (drink_water's seated arms, "
                                          "about 20 deg abducted: an upper bound; ANSUR's arms hang at the sides)"
                                          + (f"; arms-down angles {ad}" if ad else "")}
    out["handlength"] = {"value_mm": 10 * float(ach["hand_length_cm"]),
                         "how": "subject.json: wrist joint to the middle fingertip (ANSUR's definition)"}
    out["handbreadth"] = {"value_mm": 10 * float(ach["hand_breadth_cm"]),
                          "how": "subject.json: width across the knuckles (ANSUR's definition)"}
    foot = skin & np.isin(own, ("RightFoot", "RightToeBase"))
    out["footlength"] = {"value_mm": 1000 * float(V[foot, 1].max() - V[foot, 1].min()),
                         "how": "heel to toe tip of the right foot's skin, along the foot (flat at the T-pose)"}
    if "popliteal_height_cm" in ach:
        out["poplitealheight"] = {"value_mm": 10 * float(ach["popliteal_height_cm"]),
                                  "how": "subject.json: seated, knee at 90 deg (ANSUR's definition)"}
    out["weightkg"] = {"value": float(ach.get("model_mass_kg", ach.get("shape_mass_kg"))),
                       "how": "closed skin x regional Dempster segment densities (subject.json)"}
    seg = {"upper_arm": ("RightArm", "RightForeArm"), "forearm": ("RightForeArm", "RightHand"),
           "thigh": ("RightLeg", "RightShin"), "shank": ("RightShin", "RightFoot")}
    out["segments"] = {k: {"value_mm": 1000 * float(np.linalg.norm(o[b] - o[a])), "how": f"{a} -> {b} joint centres"}
                       for k, (a, b) in seg.items()}
    masses = (js.get("inertia") or {}).get("segment_mass_kg") or {}
    M = sum(masses.values())
    mp = {}
    for k, links in MASS_LINKS.items():
        m = 0.0
        for L in links:
            m += sum(v for n, v in masses.items() if (n.startswith(L[:-1]) if L.endswith("*") else n == L))
        mp[k] = 100.0 * m / M if M else float("nan")
    out["mass_pct"] = mp
    out["mass_total_kg"] = M
    out["stature_m"] = out["stature"]["value_mm"] / 1000
    return out


# ---- comparison ----------------------------------------------------------------------------------------------------
ANSUR_LABEL = {"stature": "Stature", "sittingheight": "Sitting height", "sitting_ratio": "Sitting height / stature",
               "hipbreadth": "Hip breadth, standing",
               "hipbreadthsitting": "Hip breadth, sitting", "bideltoidbreadth": "Shoulder (bideltoid) breadth",
               "handlength": "Hand length", "handbreadth": "Hand breadth", "footlength": "Foot length",
               "poplitealheight": "Popliteal height (seated)", "weightkg": "Body mass"}


def _verdict_ansur(v: float, ref: dict) -> tuple[str, float, float]:
    lo = min(ref["male"][2], ref["female"][2])
    hi = max(ref["male"][4], ref["female"][4])
    sd = max(ref["male"][1], ref["female"][1])
    if lo <= v <= hi:
        return "ok", lo, hi
    return ("warn" if lo - sd <= v <= hi + sd else "fail"), lo, hi


def compare(meas: dict) -> dict:
    """Rows {measure, label, value, unit, reference, men, women, verdict, how, source} for each comparison."""
    rows = []
    for k, lab in ANSUR_LABEL.items():
        if k not in meas:
            continue
        v = meas[k].get("value_mm", meas[k].get("value"))
        ref = ANSUR2[k]
        st, lo, hi = _verdict_ansur(v, ref)
        unit = {"weightkg": "kg", "sitting_ratio": ""}.get(k, "mm")
        nd = 3 if k == "sitting_ratio" else 1
        rows.append({"measure": k, "label": lab, "value": round(float(v), nd), "unit": unit,
                     "reference": f"{lo:g}-{hi:g}{' ' + unit if unit else ''} (men and women, 5th-95th pct)",
                     "men": {"mean": ref["male"][0], "p5": ref["male"][2], "p95": ref["male"][4]},
                     "women": {"mean": ref["female"][0], "p5": ref["female"][2], "p95": ref["female"][4]},
                     "verdict": st, "how": meas[k]["how"], "source": ANSUR2_SOURCE})
    seg_rows = []
    s_mm = 1000 * meas["stature_m"]
    for k, (m, f) in DE_LEVA_LENGTH.items():
        if k not in meas.get("segments", {}):
            continue
        v = meas["segments"][k]["value_mm"]
        sm, sf = m * s_mm / DE_LEVA_STATURE_MM["male"], f * s_mm / DE_LEVA_STATURE_MM["female"]
        lo, hi = min(sm, sf), max(sm, sf)
        dev = 0.0 if lo <= v <= hi else (v - lo) / lo if v < lo else (v - hi) / hi
        st = "ok" if abs(dev) <= 0.05 else ("warn" if abs(dev) <= 0.10 else "fail")
        seg_rows.append({"segment": k, "value_mm": round(v, 1), "pct_stature": round(100 * v / s_mm, 2),
                         "de_leva_scaled_mm": [round(sm, 1), round(sf, 1)],
                         "de_leva_mm": [m, f], "deviation_pct": round(100 * dev, 1), "verdict": st,
                         "how": meas["segments"][k]["how"] + f"; de Leva scaled to this stature ({s_mm:.0f} mm)",
                         "source": DE_LEVA_SOURCE})
    mass_rows = []
    for k, (m, f, d) in MASS_PCT.items():
        v = meas["mass_pct"].get(k)
        if v is None:
            continue
        lo, hi = min(m, f, d), max(m, f, d)
        dev = 0.0 if lo <= v <= hi else (v - lo) / lo if v < lo else (v - hi) / hi
        st = "ok" if dev == 0.0 else ("warn" if abs(dev) <= 0.25 else "fail")
        mass_rows.append({"segment": k, "pct": round(v, 2), "de_leva_men": m, "de_leva_women": f, "dempster": d,
                          "deviation_pct": round(100 * dev, 1), "verdict": st, "note": MASS_NOTES.get(k, ""),
                          "source": MASS_SOURCE})
    return {"ansur": rows, "segments": seg_rows, "mass": mass_rows}


def run(subject: str | dict | None = None, out: Path | None = OUT) -> dict:
    subj = _subject(subject)
    meas = measure(subj)
    res = {"subject": subj, "note": "the neutral body has no sex: compared with men's and women's ranges together",
           "measures": meas, "comparison": compare(meas),
           "references": {"ansur2": ANSUR2_SOURCE, "de_leva": DE_LEVA_SOURCE, "mass": MASS_SOURCE},
           "verdict_rules": {"ansur": "ok inside the union of men's and women's 5th-95th pct; warn within one more SD; "
                                      "fail beyond",
                             "segments": "ok inside de Leva's men-women span (scaled to this stature) +-5 %; warn "
                                         "+-10 %; fail beyond",
                             "mass": "ok inside the span of de Leva men / women and Dempster; warn within 25 %; fail "
                                     "beyond"}}
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, default=float))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="smplx/v1_1/neutral")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    r = run(a.subject, a.out)
    c = r["comparison"]
    for row in c["ansur"]:
        print(f"{row['label']:30s} {row['value']:8g} {row['unit']:3s} ref {row['reference']:45s} {row['verdict']}")
    for row in c["segments"]:
        print(f"{row['segment']:30s} {row['value_mm']:8.1f} mm  de Leva (scaled) {row['de_leva_scaled_mm']} "
              f"dev {row['deviation_pct']:+.1f} % {row['verdict']}")
    for row in c["mass"]:
        print(f"{row['segment']:36s} {row['pct']:6.2f} %  ref {row['de_leva_men']} / {row['de_leva_women']} / "
              f"{row['dempster']} dev {row['deviation_pct']:+.1f} % {row['verdict']}")
    print("->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
