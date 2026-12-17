"""Human-likeness report for a drink_water run (beyond the rubric score: how human the motion looks).

    python -m hoigenbench.agents.reference.humanlike <run_dir> [<run_dir> ...] [--json]

For each run (log.npz, log_meta.json, score.json from the rubric) it reports:
(a) thumb posture per grasp phase and hand: joint medians (deg), % of frames outside the per-grasp natural envelope
    (grasps.thumb_comfort with the phase's grasp type: the bottle hold and the cup = type 1 -> "power" envelope, the
    cap tripod phases = type 14 -> "pad"), and % of frames with any thumb joint within 6 deg of its hard limit;
(b) joint-limit excess: the joints that go furthest past their hard limits (M7's "joint limits" check fails above 2 deg);
(c) the 4 rubric reaches (M6 / M7 segmentation from score.json): path ratio rho, LDLJ, number of wrist-speed peaks,
    duration (rubric-exact, motion.reach_metrics);
(d) coarticulation per reach: the fraction of the finger-aperture change (thumb distal to index distal link distance)
    that happens while the wrist moves faster than 20 % of its peak speed in that reach (1 = the hand shapes during
    the transport; 0 = the arm moves, stops, then the fingers move), with the total aperture change.
Phases come from the rubric's events: L bottle hold [E4, E14]; R unscrew [E5, E6]; R cap carry [E6, E7]; R cup
[E8, E12]; R re-screw [E13, E14] (missing events -> the phase is skipped). Writes <run_dir>/humanlike.json.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from hoigenbench.agents.reference import grasps as G
from hoigenbench.agents.reference import motion as M

THUMB = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
PHASES = (  # name, side, grasp type, start event, end event
    ("L bottle hold", "L", 1, "E4", "E14"),
    ("R unscrew", "R", 14, "E5", "E6"),
    ("R cap carry", "R", 14, "E6", "E7"),
    ("R cup", "R", 1, "E8", "E12"),
    ("R re-screw", "R", 14, "E13", "E14"),
)
END_DEG = 6.0
COART_FRAC = 0.2


def _load(run):
    run = Path(run)
    d = np.load(run / "log.npz")
    meta = json.loads((run / "log_meta.json").read_text())
    score = json.loads((run / "score.json").read_text()) if (run / "score.json").exists() else None
    return d, meta, score


def thumb_phases(d, meta, ev) -> list[dict]:
    t = d["t"]
    jn = meta["joint_names"]
    jr = np.degrees(np.asarray(meta["joint_ranges"], float))
    q = np.degrees(d["qpos"])
    out = []
    for name, side, gtype, e0, e1 in PHASES:
        a, b = ev.get(e0), ev.get(e1)
        if a is None or b is None or b <= a:
            out.append({"phase": name, "skipped": f"{e0} / {e1} missing"})
            continue
        sl = (t >= a) & (t <= b)
        cols = [jn.index(f"{side}_{j}") for j in THUMB]
        Q = q[sl][:, cols]
        lo, hi = jr[cols, 0], jr[cols, 1]
        near = ((Q <= lo + END_DEG) | (Q >= hi - END_DEG)).any(axis=1)
        outside = []
        for row in Q:
            ok, _ = G.thumb_comfort({f"{side}_{j}": math.radians(v) for j, v in zip(THUMB, row)}, gtype=gtype)
            outside.append(not ok)
        out.append({"phase": name, "hand": side, "gtype": gtype, "t": [round(a, 2), round(b, 2)],
                    "median_deg": {j: round(float(np.median(Q[:, i])), 1) for i, j in enumerate(THUMB)},
                    "outside_envelope_pct": round(100 * float(np.mean(outside)), 1),
                    "near_limit_pct": round(100 * float(near.mean()), 1)})
    return out


def limit_excess(d, meta, top: int = 5) -> list[dict]:
    jn = meta["joint_names"]
    jr = np.asarray(meta["joint_ranges"], float)
    q = d["qpos"]
    t = d["t"]
    exc = np.maximum(jr[:, 0] - q, q - jr[:, 1])
    exc = np.maximum(exc, 0.0)
    worst = np.argsort(-exc.max(axis=0))[:top]
    return [{"joint": jn[j], "max_excess_deg": round(float(np.degrees(exc[:, j].max())), 2),
             "t": round(float(t[int(exc[:, j].argmax())]), 2),
             "frames_over_2deg_pct": round(100 * float((exc[:, j] > math.radians(2)).mean()), 2)}
            for j in worst if exc[:, j].max() > 0]


def reaches(d, meta, score) -> list[dict]:
    if score is None:
        return []
    it = {i["id"]: i for i in score["items"]}
    ev = it.get("M6", {}).get("evidence", {})
    if not isinstance(ev, dict):
        return []
    hz = float(meta["control_hz"])
    ln = meta["link_names"]
    out = []
    for r in ev.get("reaches", []):
        side = r["side"]
        S = "Left" if side == "L" else "Right"
        if r.get("start") is None or r.get("end") is None or r["end"] <= r["start"]:
            out.append({"reach": r["name"], "skipped": "not detected"})
            continue
        a, b = int(r["start"]), int(r["end"])
        p = d["link_pos"][:, ln.index(f"{S}Hand")]
        m = M.reach_metrics(p, hz, a, b)
        # coarticulation: aperture (thumb distal - index distal link distance) change vs wrist speed
        ap = np.linalg.norm(d["link_pos"][:, ln.index(f"{S}HandThumb3")] - d["link_pos"][:, ln.index(f"{S}HandIndex4")],
                            axis=1)
        from hoigenbench.rubric import hygiene as HY
        v, _ = HY.filtered_derivatives(p, hz, M.LDLJ_CUTOFF_HZ)
        sp = np.linalg.norm(v, axis=1)[a:b + 1]
        da = np.abs(np.diff(ap[a:b + 1]))
        moving = sp[1:] > COART_FRAC * max(float(sp.max()), 1e-9)
        tot = float(da.sum())
        out.append({"reach": r["name"], "rho": m["path_ratio"], "ldlj": m["ldlj"], "speed_peaks": m["n_speed_peaks"],
                    "duration_s": m["duration_s"], "v_peak": m["v_peak"],
                    "coartic": round(float(da[moving].sum() / tot), 3) if tot > 1e-6 else None,
                    "aperture_change_mm": round(1000 * tot, 1), "M6_full": m["M6_full"], "M7_pass": m["M7_pass"]})
    return out


def report(run) -> dict:
    d, meta, score = _load(run)
    ev = {e["id"]: e["t"] for e in score["events"]} if score else {}
    return {"run": str(run), "total": None if score is None else round(score["total"], 2),
            "thumb": thumb_phases(d, meta, ev), "limits": limit_excess(d, meta), "reaches": reaches(d, meta, score)}


def text(r: dict) -> str:
    L = [f"== {r['run']}  (score {r['total']})", "thumb posture per phase (median cmc flex/abd/opp, mcp, ip deg; "
         "% outside the grasp's envelope; % near a hard limit):"]
    for p in r["thumb"]:
        if "skipped" in p:
            L.append(f"  {p['phase']:14s} skipped ({p['skipped']})")
            continue
        md = p["median_deg"]
        L.append(f"  {p['phase']:14s} {md['thumb_cmc_flex']:6.1f} {md['thumb_cmc_abd']:6.1f} {md['thumb_cmc_opp']:6.1f} "
                 f"{md['thumb_mcp_flex']:6.1f} {md['thumb_ip_flex']:6.1f}   outside {p['outside_envelope_pct']:5.1f}%   "
                 f"near-limit {p['near_limit_pct']:5.1f}%")
    L.append("joint-limit excess (worst): " + ", ".join(f"{x['joint']} {x['max_excess_deg']} deg @ {x['t']} s"
                                                       for x in r["limits"][:4]))
    L.append("reaches (rho, LDLJ, speed peaks, duration s, coarticulation, aperture change mm):")
    for x in r["reaches"]:
        if "skipped" in x:
            L.append(f"  {x['reach']:13s} skipped")
            continue
        L.append(f"  {x['reach']:13s} rho {x['rho']:5.2f}  LDLJ {x['ldlj']:6.2f}  peaks {x['speed_peaks']:2d}  "
                 f"{x['duration_s']:5.2f} s  coart {x['coartic']}  aperture {x['aperture_change_mm']}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    a = ap.parse_args(argv)
    res = []
    for run in a.runs:
        r = report(run)
        (Path(run) / "humanlike.json").write_text(json.dumps(r, indent=1))
        res.append(r)
        if not a.json:
            print(text(r))
    if a.json:
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
