"""Joint-posture report of a logged run.

    python tools/posture_report.py <run_dir> [<run_dir> ...] [--json out.json] [--all] [--edge 0.10] [--top N]
    python tools/posture_report.py --l3            # every L3 reference (tasks/catalog.yaml), its official log
                                                   # ($HGB_RUNS/<task>, default ../hoigenbench-hf/runs)

Reads <run_dir>/log.npz (qpos, t) + log_meta.json (joint_names, joint_ranges, policy_end_frame) as written by
hoigenbench.sim.runner.run_policy and reports, per joint of the posture set (wrist flex/dev, forearm pro/sup, thumb
CMC/MCP/IP, clavicle, shoulder; --all adds every joint):

    near%  fraction of policy time within `edge` (default 10 %) of the range of either range end
    moved% same, counting only frames where the joint is > 5 % of its range away from its start value (so a rest
           pose that itself sits near an end, e.g. the pronated idle forearm, does not dominate)
    peak   peak normalised excursion: max |q - mid| / half-range (1.0 = at the limit, > 1 = past it in physics)
    side   which end the peak is at (lo / hi), with the angle in degrees and the range

The normalisation uses the MODEL range, i.e. the anatomical range the body was built with; "mid-range" is not
"neutral" for asymmetric joints (elbow, shoulder flexion), which is why those are reported but not ranked by default.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POSTURE = re.compile(r"^[RL]_(wrist_(flex|dev)|forearm_pron|thumb_(cmc_(flex|abd|opp)|mcp_flex|ip_flex)|clav_(elev|prot)|"
                     r"shoulder_(flex|abd|rot))$")
DISTAL = re.compile(r"^[RL]_(wrist_(flex|dev)|forearm_pron|thumb_)")
# the official runs (the Hugging Face dataset's runs/<task>/)
RUNS = Path(os.environ.get("HGB_RUNS") or ROOT.parent / "hoigenbench-hf" / "runs")


def analyse(run_dir, edge=0.10, all_joints=False):
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "log_meta.json").read_text())
    d = np.load(run_dir / "log.npz", allow_pickle=True)
    names = meta["joint_names"]
    rng = np.asarray(meta["joint_ranges"], float)
    q = np.asarray(d["qpos"], float)
    n = q.shape[1]
    hq = q[:, -len(names):] if n != len(names) else q            # human joints are the logged qpos columns
    end = int(meta.get("policy_end_frame") or len(hq))
    hq = hq[:max(end, 2)]
    rows = []
    for j, nm in enumerate(names):
        if not (all_joints or POSTURE.match(nm)):
            continue
        lo, hi = rng[j]
        if not hi > lo:
            continue
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        u = (hq[:, j] - mid) / half                                # -1 .. 1 inside the range
        near = float(np.mean(np.abs(u) >= 1.0 - 2.0 * edge))       # within edge*range of an end
        k = int(np.argmax(np.abs(u)))
        rows.append({"joint": nm, "near": near, "peak": float(abs(u[k])), "side": "hi" if u[k] > 0 else "lo",
                     "q_peak_deg": float(np.degrees(hq[k, j])), "t_peak": float(d["t"][k]),
                     "lo_deg": float(np.degrees(lo)), "hi_deg": float(np.degrees(hi)),
                     "mean_abs": float(np.mean(np.abs(u))), "start": float(abs(u[0])),
                     "q_start_deg": float(np.degrees(hq[0, j])),
                     # time near an end while the joint is away (> 5 % of the range) from its start (rest) value
                     "near_moved": float(np.mean((np.abs(u) >= 1.0 - 2.0 * edge) & (np.abs(u - u[0]) > 0.10)))})
    return {"run": str(run_dir), "task": meta.get("task"), "seconds": float(d["t"][min(end, len(d['t'])) - 1]), "rows": rows}


def l3_runs():
    import yaml
    cat = yaml.safe_load((ROOT / "tasks/catalog.yaml").read_text())
    out = []
    for s in cat["scenarios"]:
        if s.get("level") == "L3":
            p = RUNS / s["id"]
            if (p / "log.npz").exists():
                out.append(p)
            else:
                print(f"# {s['id']}: no log at {p}", file=sys.stderr)
    return out


def fmt(rep, top=None, distal_only=False):
    rows = [r for r in rep["rows"] if not distal_only or DISTAL.match(r["joint"])]
    rows = sorted(rows, key=lambda r: (-r["near"], -r["peak"]))
    if top:
        rows = rows[:top]
    out = [f"== {rep['task']}  ({rep['run']}, {rep['seconds']:.1f} s)",
           f"{'joint':<20}{'near%':>7}{'moved%':>7}{'peak':>7}  {'side':<4}{'q_peak':>8}  {'range (deg)':<16}{'t_peak':>7}"]
    for r in rows:
        out.append(f"{r['joint']:<20}{100 * r['near']:7.1f}{100 * r['near_moved']:7.1f}{r['peak']:7.2f}  {r['side']:<4}{r['q_peak_deg']:8.1f}  "
                   f"[{r['lo_deg']:.0f}, {r['hi_deg']:.0f}]".ljust(73) + f"{r['t_peak']:7.2f}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--l3", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--distal", action="store_true", help="wrist / forearm / thumb only")
    ap.add_argument("--edge", type=float, default=0.10)
    ap.add_argument("--top", type=int, default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--moved", action="store_true", help="rank --worst by moved%% (excludes rest poses near an end)")
    ap.add_argument("--worst", type=int, default=0, help="also print the N worst (task, joint) rows over all runs")
    a = ap.parse_args(argv)
    runs = [Path(r) for r in a.runs] + (l3_runs() if a.l3 else [])
    reps = [analyse(r, a.edge, a.all) for r in runs]
    for rep in reps:
        print(fmt(rep, a.top, a.distal))
    if a.worst:
        allr = [dict(r, task=rep["task"]) for rep in reps for r in rep["rows"] if not a.distal or DISTAL.match(r["joint"])]
        key = "near_moved" if a.moved else "near"
        allr.sort(key=lambda r: (-r[key], -r["peak"]))
        print(f"\n== worst {a.worst} (task, joint) by time within {100 * a.edge:.0f} % of a range end")
        print("| task | joint | near % | moved % | peak | side | q_peak deg | start deg | range deg |\n|---|---|---|---|---|---|---|---|---|")
        for r in allr[:a.worst]:
            print(f"| {r['task']} | {r['joint']} | {100 * r['near']:.0f} | {100 * r['near_moved']:.0f} | {r['peak']:.2f} | "
                  f"{r['side']} | {r['q_peak_deg']:.0f} | {r['q_start_deg']:.0f} | [{r['lo_deg']:.0f}, {r['hi_deg']:.0f}] |")
    if a.json:
        Path(a.json).write_text(json.dumps(reps, indent=1))


if __name__ == "__main__":
    sys.exit(main())
