"""Faithfulness check of the ported specs: the ORIGINAL ad-hoc harness and the spec, same seeds, same code tree.

    python -m hoigenbench.harness.repro orig cap_pinch_carry --seeds 0,1,2,10 --jobs 2   # run the original harness
    python -m hoigenbench.harness run cap_pinch_carry --tag repro --jobs 2                # run the port
    python -m hoigenbench.harness.repro compare cap_pinch_carry                           # table: published / original / port

The original harnesses are imported and called as they are (their files are not edited); only
their output folder is chosen here: results/harness/repro/<case>/orig/seed<k>/. "published" = the numbers in the
original harness's own results folder (written by the code of that day). DEVELOPMENT ONLY: this module imports the ADL
development harnesses and is not part of the model-under-test workspace.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "harness" / "repro"
CASES = {
    "cap_pinch_carry": {"published": REPO / "results/adl/pinch/v8_final/seed{s}/metrics.json",
                        "steps": ("reach", "pinch", "lift", "carry", "place", "release")},
    "bottle_wrap_lift": {"published": REPO / "results/adl/grasp/bottle/final/{s}/metrics.json",
                         "steps": ("reach", "grasp", "lift", "place", "release", "home")},
    "cup_stabilise": {"published": REPO / "results/adl/transport/stabilise/r2/{s}/metrics.json",
                      "steps": ("reach", "stabilise", "release", "home")},
}


def _orig_one(args) -> dict:
    case, seed, out = args
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        if case == "cap_pinch_carry":
            from hoigenbench.validation.adl_b2b_harness import run_pinch
            cfg = json.loads((REPO / "results/adl/pinch/v8_final/cfg.json").read_text())
            cfg["stills"] = False
            res = run_pinch(int(seed), out, cfg, log=lambda *a: None)
            (out / "ws" / "scene.xml").unlink(missing_ok=True)     # embeds the subject's body geometry
            return res
        from hoigenbench.agents.adl.harness.b1_harness import run_one
        scen = {"bottle_wrap_lift": "bottle", "cup_stabilise": "stabilise"}[case]
        return run_one(scen, int(seed), out=out, cfg={}, tag="h_repro", log=lambda *a: None)
    except Exception as e:                                  # noqa: BLE001
        (out / "error.txt").write_text(traceback.format_exc())
        return {"seed": seed, "error": f"{type(e).__name__}: {e}"}


def run_orig(case: str, seeds: list[int], jobs: int = 1) -> None:
    args = [(case, s, str(OUT / case / "orig" / f"seed{s}")) for s in seeds]
    if jobs > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(jobs, 2), initializer=os.nice, initargs=(10,)) as pool:
            res = pool.map(_orig_one, args)
    else:
        res = [_orig_one(a) for a in args]
    for r in res:
        print(case, r.get("seed"), "success", r.get("success"), "error", str(r.get("error"))[:200])


# ---- field extraction ---------------------------------------------------------------------------------------------
def _orig_fields(case: str, m: dict) -> dict:
    if not m:
        return {}
    if case == "cap_pinch_carry":
        f = m.get("final") or {}
        ih = m.get("in_hand") or {}
        # b2b records each step's window as (t0, T) on its post-step trace: t0 is the step's start time exactly, except
        # for the first step (its trace starts one tick after the plan does): compared from the second step on
        ends = {k: round(m[k]["t0"], 2) for k in CASES[case]["steps"][1:] if isinstance(m.get(k), dict) and "t0" in m[k]}
        return {"success": m.get("success"), "goal_err_mm": f.get("place_err_mm"), "lift_mm": f.get("lifted_max_mm"),
                "end_tilt_deg": f.get("cap_tilt_deg"), "slip_mm": ih.get("slip_mm_max"), "step_end_s": ends,
                "fail": (m.get("fail") or {}).get("step") if m.get("fail") else None}
    c = m.get("cup") or {}
    ev = m.get("events") or {}
    ends = {k: ev.get(f"{k}.start") for k in CASES[case]["steps"] if ev.get(f"{k}.start") is not None}
    out = {"success": m.get("success"), "lift_mm": c.get("lift_max_mm"), "end_tilt_deg": c.get("end_tilt_deg"),
           "tilt_max_deg": c.get("tilt_max_deg"), "step_end_s": {k: round(v, 2) for k, v in ends.items()},
           "fail": next((k for k, v in (m.get("steps") or {}).items() if v == "failed"), None)}
    if case == "bottle_wrap_lift":
        out.update({"goal_err_mm": c.get("place_err_mm"), "slip_mm": m.get("slip_in_hand_mm")})
    else:
        import numpy as np
        if c.get("end_xy") and m.get("cup_xy"):
            out["moved_mm"] = round(float(np.linalg.norm(np.asarray(c["end_xy"]) - np.asarray(m["cup_xy"]))) * 1e3, 1)
        out["flag_t"] = ev.get("stabilise.hold")
    return out


def _port_fields(case: str, r: dict) -> dict:
    if not r:
        return {}
    m = r.get("metrics") or {}
    o = {"cap_pinch_carry": "cap", "bottle_wrap_lift": "bottle", "cup_stabilise": "cup"}[case]
    ob = (m.get("objects") or {}).get(o) or {}
    g = (m.get("grip") or {}).get(o) or {}
    first = CASES[case]["steps"][0] if case == "cap_pinch_carry" else None
    ends = {k: round(v["t_start"], 2) for k, v in (m.get("steps") or {}).items()
            if k in CASES[case]["steps"] and k != first and v.get("t_start") is not None}
    out = {"success": r.get("success"), "lift_mm": ob.get("lift_max_mm"), "end_tilt_deg": ob.get("end_tilt_deg"),
           "tilt_max_deg": ob.get("tilt_max_deg"), "step_end_s": ends, "fail": (m.get("fail") or {}).get("step")}
    if case in ("cap_pinch_carry", "bottle_wrap_lift"):
        out.update({"goal_err_mm": ob.get("goal_err_mm"), "slip_mm": (g.get("slip_held") or {}).get("pos_mm_max")})
    else:
        out.update({"moved_mm": ob.get("moved_mm"), "flag_t": (m.get("marks") or {}).get("stabilise:hold")})
    return out


def compare(case: str, port_tag: str = "repro") -> dict:
    from .spec import load_spec
    spec = load_spec(case)
    rows = []
    for s, split in spec.all_seeds():
        pub = CASES[case]["published"]
        pub = Path(str(pub).format(s=s))
        o = OUT / case / "orig" / f"seed{s}" / "metrics.json"
        p = REPO / "results" / "harness" / case / port_tag / f"seed{s}" / "metrics.json"
        load = lambda f: json.loads(f.read_text()) if f.exists() else {}
        P, O, Q = _orig_fields(case, load(pub)), _orig_fields(case, load(o)), _port_fields(case, load(p))
        same_steps = bool(O.get("step_end_s")) and O.get("step_end_s") == Q.get("step_end_s")
        rows.append({"seed": s, "split": split, "published": P, "original_today": O, "port": Q,
                     "port_equals_original_step_times": same_steps})
    keys = ["success", "goal_err_mm", "lift_mm", "end_tilt_deg", "slip_mm", "moved_mm", "tilt_max_deg", "flag_t", "fail"]
    keys = [k for k in keys if any(k in (r[c] or {}) for r in rows for c in ("published", "original_today", "port"))]
    lines = [f"# Faithfulness: `{case}` (published / original harness today / harness port today)", "",
             "Each cell: published (the original harness's own results folder, older code) / the original harness "
             "re-run on today's tree / the spec port on today's tree. `same steps` = every step started at the same "
             "time (10 ms) in the port and in the original (the same simulation, event for event).", "",
             "| seed | split | " + " | ".join(keys) + " | same steps |", "|" + "---|" * (len(keys) + 3)]
    fmt = lambda v: "-" if v is None else ("yes" if v is True else "no" if v is False else str(v))
    for r in rows:
        cells = [" / ".join(fmt((r[c] or {}).get(k)) for c in ("published", "original_today", "port")) for k in keys]
        lines.append(f"| {r['seed']} | {r['split']} | " + " | ".join(cells) + f" | {fmt(r['port_equals_original_step_times'])} |")
    n = lambda c, sp=None: sum(1 for r in rows if (r[c] or {}).get("success") and (sp is None or r["split"] == sp))
    tot = lambda c, sp=None: sum(1 for r in rows if (r[c] or {}) and (sp is None or r["split"] == sp))
    lines += ["", "| | published | original today | port today |", "|---|---|---|---|"]
    for sp in ("tuned", "held_out"):
        lines.append(f"| {sp} success | {n('published', sp)} / {tot('published', sp)} | {n('original_today', sp)} / "
                     f"{tot('original_today', sp)} | {n('port', sp)} / {tot('port', sp)} |")
    lines += ["", "slip_mm differs by definition: the original harnesses take the object's drift in the hand frame over "
              "their own window (b2b: lift start to place end; b1: lift start to place touch), the port over the longest "
              "held run (off the table, > 2 mm above the start: metrics.py). Published numbers were made by the "
              "library code of their day; original-today vs port-today isolates the harness."]
    (OUT / case).mkdir(parents=True, exist_ok=True)
    (OUT / case / "compare.md").write_text("\n".join(lines) + "\n")
    (OUT / case / "compare.json").write_text(json.dumps(rows, indent=1, default=str))
    print("\n".join(lines))
    return {"rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("orig", "compare"))
    ap.add_argument("case", choices=tuple(CASES))
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--tag", default="repro")
    a = ap.parse_args(argv)
    if a.cmd == "orig":
        from .spec import load_spec
        seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else [s for s, _ in load_spec(a.case).all_seeds()]
        if a.jobs <= 1:
            try:
                os.nice(10)
            except OSError:
                pass
        run_orig(a.case, seeds, a.jobs)
        return 0
    compare(a.case, a.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
