"""Fingertip pad probe: force-displacement, contact area, sliding friction and torsion vs normal force of the index tip
pad (body v3), against the measurements contact_model.py cites. Written for the evidence page (fingertip contact:
nonlinear pads and force-dependent torsion, 2026-11-13; docs/CONTRACT.md section 10.3).

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python tools/pad_probe.py [--subjects smplx/v1_1/neutral clinicians/v2/c000]
        [--fingers ring9 cross7] [--no-twist] [--out results/body_v3/smplx/contact2/pad_probe.json]
    .venv/bin/python tools/pad_probe.py --fit [A b]      # refit contact_model.TIP_PULP_V3 to F = A (d / 1 mm)^b

Fingers: "ring9" = contact v3's tip pad as built since 2026-11-13 (dynamic: 9-point ring at 0.75 a(F), progressive pulp,
load-dependent mu and torsion; contact_model.PAD_PARAMS_V3["tip"]); "cross7" = contact v3's tip before (static 7-point
long cross, linear 1600 N/m spring, mu 1.0; contact_model.PAD_TIP_STATIC_V3).

Rig: tools/contact_study.py's plate rig (`press_slip_twist`): the subject's right index tip pad (its footprint from
hand.py's pad geometry) over a recessed bone capsule, the finger on a stiff mount (so that the pad slide's MuJoCo
invweight0 is the hand's), palm down; a flat plate pushed up into it with a constant force F, settled 0.4 s (a dynamic
pad's friction and ring follow its load every step, as in the scene); then the pad's slide compression, the contact
points carrying > 1 % of the load and the patch's equivalent radius r_eff = sqrt(2 <r^2>) of the force-weighted points
(area = pi r_eff^2: a uniform disc with the same second moment); with twist: the steady sliding ratio (plate dragged at
5 mm/s) and the torsional slip coefficient T / F (plate turned at 20 deg/s, du Bois de Dunilac 2023's protocol).

References (contact_model.py):
  force-displacement: Wu, Dong, Smutz & Rakheja 2003, Med Eng Phys 25:397 (F = A (d / 1 mm)^b, A = 0.17-0.24 N,
    b = 2.1-2.9; points 1.8-2.0 mm at 1 N, 2.35-2.8 mm at 2 N, 3.0 mm at 4 N); Dzidek et al. 2017, J R Soc Interface
    14:20160935 (~1.6 mm at 2 N).
  contact area: du Bois de Dunilac et al. 2023, J R Soc Interface 20:20220809 (A = 113.59 +- 8.48 F^(0.21 +- 0.05)
    mm^2, index on glass, 0.5-10 N); Dzidek et al. 2017 (ink prints, A = 91.9 F^0.37 at 30 deg, 0.02-2 N).
  torsion: du Bois de Dunilac 2023, mu_rot = T / F = 6.74 (+-1.31) F^-0.24 mm.
  sliding friction: Andre et al. 2011 via Adams et al. 2013, J R Soc Interface 10:20120467 (glass: 1.1-2.3 at ~0.6 N,
    0.8-1.0 at ~5 N).
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
OUT = ROOT / "results" / "body_v3" / "smplx" / "contact2" / "pad_probe.json"
FORCES = (0.1, 0.25, 0.5, 0.6, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0, 20.0)
TWIST_FORCES = (0.6, 1.0, 2.0, 5.0, 10.0, 20.0)
DUBOIS_T = (1.0, 2.0, 5.0, 10.0, 20.0)            # the torsion check's forces
WU2003 = [{"F": 1.0, "lo_mm": 1.8, "hi_mm": 2.0}, {"F": 2.0, "lo_mm": 2.35, "hi_mm": 2.8},
          {"F": 4.0, "lo_mm": 3.0, "hi_mm": 3.0}]
WU_A, WU_B = (0.17, 0.24), (2.1, 2.9)
DZIDEK_D = [{"F": 2.0, "mm": 1.6}]
DUBOIS_A = (113.59, 8.48, 0.21, 0.05)            # a, sd(a), b, sd(b): A = a F^b mm^2, 0.5-10 N
DZIDEK_A = (91.9, 0.37)                          # 30 deg, 0.02-2 N
DUBOIS_MUROT = (6.74, 1.31, -0.24)               # mm at 1 N, SD of the coefficient, exponent
ANDRE_MU = [{"F": 0.6, "lo": 1.1, "hi": 2.3}, {"F": 5.0, "lo": 0.8, "hi": 1.0}]


def wu_band(F: float) -> tuple[float, float]:
    """Compression range (mm) of Wu 2003's fits at F (N): every (A, b) of the reported ranges."""
    ds = [(F / A) ** (1 / b) for A in WU_A for b in WU_B]
    return min(ds), max(ds)


def literature() -> dict:
    a, sa, b, _ = DUBOIS_A
    k, sk, e = DUBOIS_MUROT
    fs = [F for F in FORCES if 0.5 <= F <= 10.0]
    return {
        "force_displacement": {"wu2003_points": WU2003, "wu2003_band": [{"F": F, "lo_mm": round(wu_band(F)[0], 3),
                                                                         "hi_mm": round(wu_band(F)[1], 3)}
                                                                        for F in FORCES],
                               "dzidek2017": DZIDEK_D,
                               "source": "Wu, Dong, Smutz & Rakheja 2003, Med Eng Phys 25:397 (F = A d^b, A 0.17-0.24 N, "
                                         "b 2.1-2.9); Dzidek et al. 2017, J R Soc Interface 14:20160935"},
        "area": {"du_bois_2023": [{"F": F, "area_mm2": round(a * F ** b, 2), "lo_mm2": round((a - sa) * F ** b, 2),
                                   "hi_mm2": round((a + sa) * F ** b, 2)} for F in fs],
                 "dzidek_2017_30deg": [{"F": F, "area_mm2": round(DZIDEK_A[0] * F ** DZIDEK_A[1], 2)}
                                       for F in FORCES if F <= 2.0],
                 "source": "du Bois de Dunilac et al. 2023, J R Soc Interface 20:20220809 (A = 113.59 +- 8.48 "
                           "F^(0.21 +- 0.05) mm^2, 0.5-10 N); Dzidek et al. 2017 (ink prints, A = 91.9 F^0.37, 30 deg)"},
        "torsion": {"du_bois_2023": [{"F": F, "mu_rot_mm": round(k * F ** e, 3), "lo1_mm": round((k - sk) * F ** e, 3),
                                      "hi1_mm": round((k + sk) * F ** e, 3), "lo2_mm": round((k - 2 * sk) * F ** e, 3),
                                      "hi2_mm": round((k + 2 * sk) * F ** e, 3)} for F in DUBOIS_T],
                    "source": "du Bois de Dunilac et al. 2023: mu_rot = 6.74 (+-1.31) F^-0.24 mm (glass, 20 deg/s)"},
        "sliding_mu": {"andre_2011": ANDRE_MU,
                       "source": "Andre et al. 2011 via Adams et al. 2013, J R Soc Interface 10:20120467 (glass)"},
    }


def probe(subject: str | None, finger: str, twist: bool, material: float | None = None) -> dict:
    """Press the subject's v3 index tip pad (finger "ring9" | "cross7") at each of FORCES; slide and twist at
    TWIST_FORCES (subject None: contact_study's c000 default)."""
    if subject:
        os.environ["W3_SUBJECT"] = subject
    else:
        os.environ.pop("W3_SUBJECT", None)
    import contact_study as cs                    # reads W3_SUBJECT at import: the pad footprint
    cs = importlib.reload(cs)
    rows = []
    for F in FORCES:
        tw = twist and F in TWIST_FORCES
        r = cs.press_slip_twist(finger, "v3", None, F, target="plane", obj="neutral", do_slip=tw, do_twist=tw,
                                material=material)
        row = {"F": F, "compression_mm": round(r.get("compression_mm", float("nan")), 3),
               "points": r["points"], "r_eff_mm": round(r["r_eff_mm"], 3),
               "area_mm2": round(math.pi * r["r_eff_mm"] ** 2, 2), "extent_mm": round(r["extent_mm"], 2),
               "max_share": round(r.get("max_share", float("nan")), 4), "force_N": round(r["force"], 3)}
        if "pad_state" in r:
            row["pad_state"] = {k: round(v, 6) for k, v in r["pad_state"].items()}
        if tw:
            row.update({"slip_ratio": round(r["slip_ratio"], 4), "mu_rot_mm": round(r["mu_rot_mm"], 3),
                        "creep_mm_s_at_half": round(r["creep_mm_s_at_half"], 4),
                        "twist_creep_deg_s_at_half": round(r["twist_creep_deg_s_at_half"], 4)})
        rows.append(row)
    from hoigenbench.sim.pads import resolve_params
    tip = resolve_params(cs.pad_params("v3", finger, None))["tip"]
    return {"subject": subject or "clinicians/v2/c000", "finger": finger, "material_factor": material,
            "pad_length_mm": round(cs.PAD_L * 1e3, 2),
            "pad_width_mm": round(cs.PAD_W * 1e3, 2),
            "pad": {k: (v if not isinstance(v, tuple) else list(v)) for k, v in tip.items()
                    if k in ("stiffness", "stop", "ext", "n_spheres", "layout", "max_arm", "ring_radius", "slide_margin",
                             "slide_solref", "slide_solimp", "dynamic", "armature", "mass")},
            "rows": rows}


def compare(rows: list[dict]) -> dict:
    """Model vs literature: compression vs Wu 2003 (points and band), area vs du Bois 2023 (band of a and b),
    torsion vs du Bois (+-1 / +-2 SD), sliding ratio vs Andre's bands."""
    by = {r["F"]: r for r in rows}
    disp = []
    for F in (0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0):
        r = by.get(F)
        if r:
            lo, hi = wu_band(F)
            pt = next((w for w in WU2003 if w["F"] == F), None)
            disp.append({"F": F, "model_mm": r["compression_mm"], "wu_band_mm": [round(lo, 3), round(hi, 3)],
                         "inside_band": bool(lo <= r["compression_mm"] <= hi),
                         **({"wu_points_mm": [pt["lo_mm"], pt["hi_mm"]]} if pt else {})})
    a, sa, b, sb = DUBOIS_A
    area = []
    for F in (0.5, 1.0, 2.0, 5.0, 10.0):
        r = by.get(F)
        if r:
            lo = min((a - sa) * F ** (b - sb), (a - sa) * F ** (b + sb))
            hi = max((a + sa) * F ** (b - sb), (a + sa) * F ** (b + sb))
            area.append({"F": F, "model_mm2": r["area_mm2"], "ref_mm2": round(a * F ** b, 1),
                         "ref_band_mm2": [round(lo, 1), round(hi, 1)], "inside": bool(lo <= r["area_mm2"] <= hi)})
    k, sk, e = DUBOIS_MUROT
    tors = []
    for F in DUBOIS_T:
        r = by.get(F)
        if r and "mu_rot_mm" in r:
            m = r["mu_rot_mm"]
            tors.append({"F": F, "model_mm": m, "ref_mm": round(k * F ** e, 3),
                         "in_1sd": bool((k - sk) * F ** e <= m <= (k + sk) * F ** e),
                         "in_2sd": bool((k - 2 * sk) * F ** e <= m <= (k + 2 * sk) * F ** e)})
    mu = []
    for w in ANDRE_MU:
        r = by.get(w["F"])
        if r and "slip_ratio" in r:
            mu.append({"F": w["F"], "model": r["slip_ratio"], "andre_band": [w["lo"], w["hi"]],
                       "inside": bool(w["lo"] <= r["slip_ratio"] <= w["hi"])})
    return {"displacement": disp, "area": area, "torsion": tors, "sliding_mu": mu,
            "summary": {"torsion_in_1sd": f"{sum(t['in_1sd'] for t in tors)}/{len(tors)}",
                        "torsion_in_2sd": f"{sum(t['in_2sd'] for t in tors)}/{len(tors)}",
                        "area_inside": f"{sum(x['inside'] for x in area)}/{len(area)}",
                        "compression_in_wu_band": f"{sum(x['inside_band'] for x in disp)}/{len(disp)}",
                        "mu_in_andre": f"{sum(x['inside'] for x in mu)}/{len(mu)}"}}


# ---- refit of the pulp law (contact_model.TIP_PULP_V3) ------------------------------------------------------------------
def fit_pulp(A: float, b: float, stop: float = 0.0045, w_mass: float = 1.0 / 31.25, seed: int = 0) -> dict:
    """Least squares of the slide's static law (joint stiffness + MuJoCo's soft lower limit with a margin: F = k c + K
    imp(r)^2 r / ((1 - imp(r)) w), K = 1 / (dmax tc)^2, w = 1 / w_mass, the hand's pad dof_invweight0) to F = A (c / 1 mm)^b
    over 0.05-7 N, with the stop region c(10 N) in 4.3-4.6 mm, c(20 N) <= 4.8 mm, c(40 N) <= 4.95 mm; tc >= 2 dt (refsafe).
    Returns TIP_PULP_V3's keys and the fitted / target compressions."""
    import numpy as np
    from scipy.optimize import least_squares
    from hoigenbench.sim.pads import _impedance

    def law(c, x):
        k, tc, dmin, dmax, width, mid, p, margin = x
        K = 1.0 / (dmax * tc) ** 2
        r = np.maximum(margin - (stop - c), 0.0)
        im = _impedance(r / width, dmin, dmax, mid, p)
        return k * c + np.where(r > 0, w_mass * K * im ** 2 * r / (1 - im), 0.0)

    cs_ = np.linspace(0, 0.0056, 5601)

    def comp(F, x):
        return np.interp(F, np.maximum.accumulate(law(cs_, x)), cs_)

    FT = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 7])
    tgt = (FT / A) ** (1 / b) * 1e-3

    def resid(x):
        r = list(3 * np.log(np.maximum(comp(FT, x), 1e-6) / tgt))
        for F, lo, hi in ((10, 4.3e-3, 4.6e-3), (20, 4.45e-3, 4.8e-3), (40, 4.5e-3, 4.95e-3)):
            c = comp(np.array([F]), x)[0]
            r.append(2000 * (max(0, c - hi) + max(0, lo - c)))
        r.append(100 * float(np.sum(np.minimum(np.diff(law(np.linspace(0, 0.0055, 400), x)), 0))))
        return np.array(r)

    lo = np.array([0.0, 0.004, 0.0001, 0.95, 0.0005, 0.02, 1.0, 0.0005])
    hi = np.array([1800.0, 0.06, 0.9, 0.9995, 0.008, 0.98, 6.0, stop])
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(40):
        x0 = lo + rng.uniform(0.05, 0.95, len(lo)) * (hi - lo)
        x0[1] = 0.004 + rng.uniform(0, 0.01)
        sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=hi - lo, max_nfev=400)
        if best is None or sol.cost < best.cost:
            best = sol
    x = best.x
    return {"TIP_PULP_V3": {"stiffness": round(float(x[0]), 4), "slide_margin": round(float(x[7]), 7),
                            "slide_solref": [round(float(x[1]), 6), 1.0],
                            "slide_solimp": [round(float(v), 6) for v in (x[2], x[3], x[4], x[5], x[6])]},
            "target": [A, b], "cost": float(best.cost),
            "c_mm": {float(F): round(float(c) * 1e3, 3) for F, c in zip(list(FT) + [10, 20, 40],
                                                                       comp(np.r_[FT, 10, 20, 40], x))},
            "target_mm": {float(F): round(float(c) * 1e3, 3) for F, c in zip(FT, tgt)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="*", default=["smplx/v1_1/neutral", "clinicians/v2/c000"])
    ap.add_argument("--fingers", nargs="*", default=["ring9", "cross7"])
    ap.add_argument("--no-twist", action="store_true")
    ap.add_argument("--fit", nargs="*", type=float, default=None, help="refit the pulp law to A b (default WU_FIT)")
    ap.add_argument("--material", default=None,
                    help="skin-material pairs on the plate: a contact_model.SKIN_MATERIAL_FACTOR name or a factor")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    if a.fit is not None:
        from hoigenbench.sim.contact_model import WU_FIT
        A, b = (a.fit[0], a.fit[1]) if len(a.fit) >= 2 else WU_FIT
        print(json.dumps(fit_pulp(A, b), indent=1))
        return 0
    res = {"rig": "tools/contact_study.py plate rig (finger on a stiff mount; pad face pressed by a flat plate, 0.4 s "
                  "settle; slide 5 mm/s, twist 20 deg/s)", "literature": literature(), "subjects": {}}
    mat = None
    if a.material is not None:
        from hoigenbench.sim.contact_model import SKIN_MATERIAL_FACTOR
        mat = float(SKIN_MATERIAL_FACTOR[a.material]) if a.material in SKIN_MATERIAL_FACTOR else float(a.material)
        res["material"] = {"name": a.material, "factor": mat}
    for s in a.subjects:
        res["subjects"][s] = {}
        for f in a.fingers:
            p = probe(None if s == "clinicians/v2/c000" else s, f, not a.no_twist, mat)
            p["compare"] = compare(p["rows"])
            res["subjects"][s][f] = p
            print(s, f, "pad", p["pad_length_mm"], "x", p["pad_width_mm"], "mm", p["compare"]["summary"], flush=True)
            for r in p["rows"]:
                tw = (f", slip {r['slip_ratio']:.3f}, mu_rot {r['mu_rot_mm']:.2f} mm" if "mu_rot_mm" in r else "")
                print(f"  F {r['F']:5.2f} N: compression {r['compression_mm']:.2f} mm, points {r['points']}, "
                      f"r_eff {r['r_eff_mm']:.2f} mm, area {r['area_mm2']:.0f} mm^2{tw}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
