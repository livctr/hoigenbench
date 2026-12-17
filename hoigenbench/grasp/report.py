"""The coverage matrix: object x family x side pass rates, tuned vs held-out seeds, from a bench run's trial records.

    python -m hoigenbench.grasp report <run>          # results/grasp/bench/<run>/{matrix.json, matrix.md}

Rates (descriptive, from the trials found): `success` = the whole protocol through a clean release with the audit OK
(metrics.py); `held` = the object still in the hand after the shake (lift 10 cm, hold 3 s, 15 cm + 30 deg turn);
`grasped` = the family's grasp step finished. Per cell: k / n and the median stage index (0 none .. 8 home), the
median grip / load over the held window against the chosen human band, median slip in the hand (mm), the time to
grasp. A family declaring `TUNED_ON` (catalog names it was tuned on) gets its rows split into tuned-on objects and
the others. Wilson 95 % intervals on the pooled rates (small n: read them, not the point estimates).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import api
from .metrics import HUMAN_GRIP_LOAD, STAGES  # noqa: F401


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def load_trials(run_dir: Path) -> list[dict]:
    out = []
    for p in sorted(Path(run_dir).rglob("trial.json")):
        if "replays" in p.relative_to(run_dir).parts:          # re-runs for replay bundles: not new trials
            continue
        try:
            out.append(json.loads(p.read_text()))
        except Exception:                                   # noqa: BLE001
            continue
    return out


def _med(xs):
    xs = [float(x) for x in xs if x is not None]
    return round(float(np.median(xs)), 2) if xs else None


def cell_stats(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(1 for r in rows if r.get("success"))
    held = sum(1 for r in rows if r.get("held"))
    grasped = sum(1 for r in rows if ((r.get("metrics") or {}).get("stages") or {}).get("grasped"))
    errs = sum(1 for r in rows if (r.get("run") or {}).get("error"))
    gl = [(((r.get("metrics") or {}).get("grip_load") or {}).get("hold_static")
           if ((r.get("metrics") or {}).get("grip_load") or {}).get("hold_static") is not None
           else ((r.get("metrics") or {}).get("grip_load") or {}).get("median")) for r in rows]
    slip = [((r.get("metrics") or {}).get("bench_window") or {}).get("slip_mm_max") for r in rows if r.get("held")]
    ttg = [(r.get("metrics") or {}).get("time_to_grasp_s") for r in rows]
    stages = [r.get("stage_index", 0) or 0 for r in rows]
    fails = {}
    for r in rows:
        f = (r.get("fail") or {}).get("step") or ("error" if (r.get("run") or {}).get("error") else None)
        if f and not r.get("success"):
            fails[f] = fails.get(f, 0) + 1
    audit_bad = sum(1 for r in rows if (r.get("audit") or {}).get("ok") is False)
    pushed = [((r.get("metrics") or {}).get("pre_grasp") or {}).get("pushed_mm") for r in rows]
    stops = [(r.get("metrics") or {}).get("approach_stops") for r in rows]
    tmarg = [(r.get("metrics") or {}).get("thumb_margin_deg") for r in rows]
    # timing only over trials the bench saw lifted (>= 80 mm, no support, in bench_lift): a failed trial's "lift-off"
    # can be a knocked object's hop (trials before 21:05 had no hand condition on the lift-off event)
    lifted = lambda r: bool(((r.get("metrics") or {}).get("stages") or {}).get("lifted"))
    tm = lambda r, k_: ((r.get("metrics") or {}).get("timing") or {}).get(k_) if lifted(r) else None
    sub = lambda r, k_: (((((r.get("metrics") or {}).get("timing") or {}).get("submovements") or {}).get(k_) or {})
                         .get("ldlj") if lifted(r) else None)
    timing = {"contact_to_lift_s": _med([tm(r, "contact_to_lift_s") for r in rows]),
              "approach_s": _med([tm(r, "approach_s") for r in rows]),
              "wrist_speed_contact_mps": _med([tm(r, "wrist_speed_contact_mps") for r in rows]),
              "approach_peak_mps": _med([tm(r, "approach_peak_mps") for r in rows]),
              "ldlj_reach": _med([sub(r, "reach") for r in rows]), "ldlj_grasp": _med([sub(r, "grasp") for r in rows]),
              "ldlj_lift": _med([sub(r, "lift") for r in rows]),
              "n_timed": sum(1 for r in rows if tm(r, "contact_to_lift_s") is not None)}
    return {"n": n, "success": k, "held": held, "grasped": grasped, "errors": errs, "audit_violations": audit_bad,
            "timing": timing,
            "stage_median": _med(stages), "grip_load_median": _med(gl),
            "grip_load_in_band": sum(1 for r in rows if ((r.get("metrics") or {}).get("grip_load") or {}).get("in_human_band")),
            "grip_crushing": sum(1 for r in rows if (((r.get("metrics") or {}).get("grip_load") or {}).get("hold_static")
                                                      is not None and ((r.get("metrics") or {}).get("grip_load") or {}).get("crushing"))),
            "slip_mm_median_held": _med(slip), "time_to_grasp_s_median": _med(ttg), "fail_steps": fails,
            "success_ci": wilson(k, n), "held_ci": wilson(held, n), "pushed_mm_median": _med(pushed),
            "approach_stops_median": _med(stops), "thumb_margin_deg_median": _med(tmarg)}


SPLITS = ("tuned", "held_out", "fresh")         # seeds 1-8 | 101-120 | 121-140 (api.split_of)


def support_friction_of(r: dict):
    """True / False from the trial record (the compiled scene's switch when recorded); None = a trial from before the
    bench recorded it (the bench then had mu 1.0 everywhere: off)."""
    sfr = r.get("support_friction")
    if not isinstance(sfr, dict):
        return None
    v = sfr.get("scene_on")
    return bool(sfr.get("requested")) if v is None else bool(v)


def _family_key(r: dict) -> tuple:
    fv = r.get("family_version") or {}
    post = (r.get("posture") or {}).get("stance") or "seated"
    return (fv.get("sha"), bool(support_friction_of(r)), post)


def family_labels(trials: list[dict]) -> dict:
    """{label: {family, version, sha, support_friction, posture, current, n}} and r["_label"] on every trial. Rows of
    different family code (sha), support-friction setting or posture are NEVER pooled: a family with one such key keeps
    its plain name; otherwise each key gets a label family@<sha8>[+sf|+mu1][+standing] (only the parts that vary)."""
    by: dict = {}
    for r in trials:
        by.setdefault(r.get("family"), {}).setdefault(_family_key(r), []).append(r)
    out = {}
    for f, keys in by.items():
        cur = None
        try:
            cur = api.family_version(api.load_family(f)).get("sha")
        except Exception:                                   # noqa: BLE001
            pass
        vary = [len({k[i] for k in keys}) > 1 for i in range(3)]
        for k, rows in keys.items():
            sha, sf_on, post = k
            lab = f
            if any(vary):
                lab = f + (f"@{str(sha)[:8]}" if vary[0] else "") + (("+sf" if sf_on else "+mu1") if vary[1] else "") + \
                    (f"+{post}" if vary[2] else "")
            fv = rows[0].get("family_version") or {}
            out[lab] = {"family": f, "version": fv.get("version"), "sha": sha, "support_friction": sf_on,
                        "posture": post, "current": (sha == cur) if cur else None, "n": len(rows)}
            for r in rows:
                r["_label"] = lab
    return out


# go / no-go (the grasp library's exit gate, 2026-11-14): held-out success >= 80 % on tuned-on objects and
# >= 60 % on untuned objects, grip / load v2 (hold_static) inside the derived human band 4.5-6.2 on >= 80 % of the rated
# held-out trials, audit 100 %. Point estimates decide; a Wilson 95 % lower bound under the gate marks it provisional.
GATE = {"tuned_on": 0.80, "untuned": 0.60, "grip_in_band": 0.80, "audit": 1.0}


def _gate_row(k: int, n: int, thr: float, exact: bool = False) -> dict:
    """exact: a count rule (the audit: every trial clean), no interval judgement."""
    if n <= 0:
        return {"k": 0, "n": 0, "rate": None, "ci": None, "gate": thr, "verdict": "n/a"}
    ci = wilson(k, n)
    ok = k / n >= thr - 1e-12
    if exact:
        return {"k": k, "n": n, "rate": round(k / n, 3), "ci": ci, "gate": thr, "verdict": "pass" if ok else "fail"}
    return {"k": k, "n": n, "rate": round(k / n, 3), "ci": ci, "gate": thr,
            "verdict": ("pass" if ci[0] >= thr - 1e-12 else "pass (provisional: CI below the gate)") if ok else "fail"}


def gonogo(trials: list[dict], labels: dict, tuned_on: dict) -> dict:
    """Per family label (one code version x condition): the four GR-gate criteria on the NOMINAL objects' held-out
    seeds (101-120 and the fresh 121-140 block; mass_range ends listed apart), with Wilson 95 % intervals."""
    out = {}
    for lab, info in labels.items():
        rows = [r for r in trials if r.get("_label") == lab]
        # the gate on 101-120 only: every cell measured alike; the fresh block (121-140) is run only for cells that
        # passed (confirm), so pooling it would weight the winners: it is reported apart, against the same cells' 101-120
        ho = [r for r in rows if r.get("split") == "held_out" and not r.get("variant")]
        fr = [r for r in rows if r.get("split") == "fresh" and not r.get("variant")]
        fr_cells = {(r["object"], r.get("side")) for r in fr}
        same = [r for r in ho if (r["object"], r.get("side")) in fr_cells]
        tset = set(tuned_on.get(lab) or [])
        tun = [r for r in ho if r.get("object") in tset]
        unt = [r for r in ho if r.get("object") not in tset]
        g2 = [((r.get("metrics") or {}).get("grip_load") or {}) for r in ho]
        rated = [g for g in g2 if g.get("hold_static") is not None and g.get("rated")]
        inb = sum(1 for g in rated if g.get("in_human_band"))
        # trials from before grip/load v2 (2026-11-14 18:30) carry only the v1 ratio (sum / mg over the lifted window):
        # shown as a proxy, never used for the verdict
        v1 = [g for r, g in zip(ho, g2) if g.get("hold_static") is None and g.get("median") is not None and r.get("held")
              and (r.get("mass_kg") or 0) >= 0.1]
        v1_in = sum(1 for g in v1 if 4.5 <= float(g["median"]) <= 6.2)
        aud_ok = sum(1 for r in rows if (r.get("audit") or {}).get("ok") is True)
        aud_na = sum(1 for r in rows if (r.get("audit") or {}).get("ok") is None)
        crit = {"tuned_on": _gate_row(sum(1 for r in tun if r.get("success")), len(tun), GATE["tuned_on"]) if tset
                else {"verdict": "n/a (no TUNED_ON declared)", "n": 0},
                "untuned": _gate_row(sum(1 for r in unt if r.get("success")), len(unt), GATE["untuned"]),
                "grip_in_band": _gate_row(inb, len(rated), GATE["grip_in_band"]),
                "audit": _gate_row(aud_ok, len(rows) - aud_na, GATE["audit"], exact=True)}
        crit["grip_in_band"]["v1_proxy"] = {"k": v1_in, "n": len(v1), "note": "v1 ratio over the lifted window (trials "
                                            "before 18:30); not used for the verdict"}
        crit["grip_in_band"]["unrated_light"] = sum(1 for g in g2 if g.get("hold_static") is not None and not g.get("rated"))
        verd = [c.get("verdict", "n/a") for c in crit.values()]
        if any(v == "fail" for v in verd):
            overall = "NO-GO"
        elif all(v.startswith("pass") for v in verd if not v.startswith("n/a")) and \
                any(v.startswith("pass") for k_, v in zip(crit, verd) if k_ in ("tuned_on", "untuned")) and \
                not crit["grip_in_band"]["verdict"].startswith("n/a"):
            overall = "GO" if not any("provisional" in v for v in verd) else "GO (provisional)"
        else:
            overall = "UNDECIDED (a criterion has no data)"
        var = [r for r in rows if r.get("variant") and r.get("split") == "held_out"]
        objs: dict = {}
        for r in ho:
            o = objs.setdefault(r["object"], {"k": 0, "n": 0, "tuned_on": r["object"] in tset})
            o["n"] += 1
            o["k"] += bool(r.get("success"))
        out[lab] = {**info, "criteria": crit, "overall": overall,
                    "held_out_all": _gate_row(sum(1 for r in ho if r.get("success")), len(ho), 0.0),
                    "mass_variants": {"k": sum(1 for r in var if r.get("success")), "n": len(var)},
                    "fresh_confirm": {"fresh": _gate_row(sum(1 for r in fr if r.get("success")), len(fr), 0.0),
                                      "same_cells_held_out": _gate_row(sum(1 for r in same if r.get("success")),
                                                                       len(same), 0.0),
                                      "cells": sorted(f"{o} {sd}" for o, sd in fr_cells)},
                    "objects": objs}
    return out


def build_matrix(trials: list[dict]) -> dict:
    """{cells: {obj: {fam: {side: {tuned: stats, held_out: stats}}}}, families: {...}, objects: [...]}. Trials the
    family declined (grasp_steps raised NotImplementedError: `not_applicable`) are listed apart, not counted."""
    for r in trials:                     # records from before the n/a field: a NotImplementedError in the plan build
        e = str((r.get("run") or {}).get("error") or "")
        if not r.get("not_applicable") and "NotImplementedError" in e and "grasp_steps" in e:
            r["not_applicable"] = e[e.index("NotImplementedError"):].splitlines()[0][:200]
    na = [r for r in trials if r.get("not_applicable")]
    trials = [r for r in trials if not r.get("not_applicable")]
    from .bench import outcome           # success / held from the stage chain (records written before the fix too)
    for r in trials:
        if (r.get("metrics") or {}).get("stages"):
            r["held"], r["success"] = outcome(r["metrics"], r.get("mode") or "protocol", r.get("audit"),
                                              (r.get("run") or {}).get("error"))
    labels = family_labels(trials)
    cells: dict = {}
    for r in trials:
        o = r.get("object") + (f"@{r['variant']}" if r.get("variant") else "")      # a mass_range end is its own row
        f, s, sp = r["_label"], r.get("side"), r.get("split") or api.split_of(r.get("seed", 0))
        cells.setdefault(o, {}).setdefault(f, {}).setdefault(s, {}).setdefault(sp, []).append(r)
    mat = {o: {f: {s: {sp: cell_stats(rows) for sp, rows in d3.items()} for s, d3 in d2.items()}
               for f, d2 in d1.items()} for o, d1 in cells.items()}
    fams = sorted(labels)                       # family labels: the family, or family@sha[+condition] when mixed
    tuned_on = {}
    versions = {}
    for f in fams:
        base = labels[f]["family"]
        try:
            mod = api.load_family(base)
            tuned_on[f] = list(getattr(mod, "TUNED_ON", []) or [])
        except Exception:                                   # noqa: BLE001
            tuned_on[f] = []
        vs = sorted({json.dumps(r.get("family_version"), sort_keys=True) for r in trials
                     if r["_label"] == f and r.get("family_version")})
        versions[f] = [json.loads(v) for v in vs]
    fam_tot = {}
    for f in fams:
        tot = {}
        for sp in SPLITS:
            nominal = [r for r in trials if r["_label"] == f and r.get("split") == sp and not r.get("variant")]
            for grp in ("tuned_on", "other_objects", "all"):
                rows = [r for r in nominal if grp == "all" or (grp == "tuned_on") == (r.get("object") in tuned_on[f])]
                tot[f"{sp}.{grp}"] = cell_stats(rows) if rows else None
            var = [r for r in trials if r["_label"] == f and r.get("split") == sp and r.get("variant")]
            tot[f"{sp}.mass_variants"] = cell_stats(var) if var else None
        fam_tot[f] = tot
    libs = sorted({(r.get("library") or {}).get("sha") for r in trials if r.get("library")} - {None})
    na_cells = sorted({(r.get("object"), r.get("family"), r.get("side"), (r.get("not_applicable") or "")[:100]) for r in na})
    sf = {}
    for r in trials:
        k_ = support_friction_of(r)
        k_ = "on" if k_ else "off" if k_ is False else "off (not recorded: before the switch)"
        sf[k_] = sf.get(k_, 0) + 1
    return {"objects": sorted(cells), "families": fams, "cells": mat, "family_totals": fam_tot, "library_shas": libs,
            "family_labels": labels, "support_friction": sf,
            "gonogo": gonogo(trials, labels, tuned_on),
            "not_applicable": [list(x) for x in na_cells],
            "tuned_on": tuned_on, "family_versions": versions, "n_trials": len(trials),
            "stages": list(STAGES), "human_grip_load_band_derived": list(HUMAN_GRIP_LOAD)}


def _fmt(st: dict | None, key: str = "success") -> str:
    if not st:
        return "-"
    return f"{st[key]}/{st['n']}"


def _ci(st: dict | None, key: str = "success") -> str:
    if not st or not st.get("n"):
        return "-"
    lo, hi = wilson(int(st[key]), int(st["n"]))
    return f"{st[key]}/{st['n']} [{lo:.2f}, {hi:.2f}]"


def markdown(M: dict, title: str = "") -> str:
    L = [f"# Grasp bench coverage matrix{(': ' + title) if title else ''}", ""]
    if M.get("note"):
        L += [f"**{M['note']}**", ""]
    L += [
         f"{M['n_trials']} trials. Cell = success k/n (whole protocol through a clean release, audit OK) | held k/n "
         "(in hand after lift 10 cm + hold 3 s + shake) for tuned seeds (1-8) / held-out seeds (101-120), success with its "
         "Wilson 95 % interval [lo, hi]. A grasp near its limit is chaotic in contact numerics: read the intervals, "
         "not the point estimates. "
         f"Grip/load (definition v2) = the summed hand-object normal force / (m g), median over the 3 s hold (older "
         f"trials: over the lifted window); human band for this definition {M['human_grip_load_band_derived'][0]}-"
         f"{M['human_grip_load_band_derived'][1]} DERIVED from two-digit GF/LF 2.25-3.1 (metrics.py "
         "HUMAN_GRIP_LOAD); crushing = over 3 x 6.2 (v2 trials only). Stage thresholds are chosen, not "
         "validated.", ""]
    L += gonogo_markdown(M)
    L += timing_markdown(M)
    L += ["## Family totals", "", "(objects: all = the catalog entries as they are; mass_variants = their mass_range ends, "
          "seed 101; tuned_on / other_objects when the family declares TUNED_ON)", "",
          "| family | split | objects | success | 95 % CI | held | grasped | errors | audit viol. |",
          "|---|---|---|---|---|---|---|---|---|"]
    for f, tot in M["family_totals"].items():
        for key, st in tot.items():
            if not st:
                continue
            sp, grp = key.split(".")
            if grp in ("tuned_on", "other_objects") and not M["tuned_on"].get(f):
                continue
            L.append(f"| {f} | {sp} | {grp} | {st['success']}/{st['n']} | {st['success_ci']} | {st['held']}/{st['n']} | "
                     f"{st['grasped']}/{st['n']} | {st['errors']} | {st['audit_violations']} |")
    L += ["", "## Matrix", ""]
    cols = []
    for f in M["families"]:
        for s in ("R", "L"):
            if any(s in (M["cells"].get(o, {}).get(f) or {}) for o in M["objects"]):
                cols.append((f, s))
    L.append("| object | " + " | ".join(f"{f} {s}: tuned / held-out" for f, s in cols) + " |")
    L.append("|---|" + "---|" * len(cols))
    for o in M["objects"]:
        row = [o]
        for f, s in cols:
            c = (M["cells"].get(o, {}).get(f) or {}).get(s) or {}
            tu, ho, fr = c.get("tuned"), c.get("held_out"), c.get("fresh")
            if not tu and not ho and not fr:
                row.append("")
                continue
            row.append(f"{_ci(tu)} ({_fmt(tu, 'held')}) / {_ci(ho)} ({_fmt(ho, 'held')})"
                       + (f" / fresh {_ci(fr)} ({_fmt(fr, 'held')})" if fr else ""))
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## Per cell details", "", "(success / held with Wilson 95 % intervals)", "",
          "| object | family | side | split | n | success | held | grasped | stage med | "
          "grip/load med (sum N / mg, hold) | in human band | slip mm (held) | pushed mm | stops | t grasp s | failing steps |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for o in M["objects"]:
        for f, d2 in sorted((M["cells"].get(o) or {}).items()):
            for s, d3 in sorted(d2.items()):
                for sp, st in sorted(d3.items()):
                    fs = ", ".join(f"{k} {v}" for k, v in sorted(st["fail_steps"].items(), key=lambda x: -x[1])[:3])
                    L.append(f"| {o} | {f} | {s} | {sp} | {st['n']} | {_ci(st)} | {_ci(st, 'held')} | {st['grasped']} | "
                             f"{st['stage_median']} | {st['grip_load_median']} | {st['grip_load_in_band']} | "
                             f"{st['slip_mm_median_held']} | {st.get('pushed_mm_median')} | "
                             f"{st.get('approach_stops_median')} | {st['time_to_grasp_s_median']} | {fs} |")
    L += ["", "Stages: " + " -> ".join(M["stages"]) + " (stage index 1..8).", ""]
    if M.get("family_labels"):
        L += ["Family labels (one per code version x support friction x posture; never pooled): " + "; ".join(
            f"{k} = {v['family']} v{v['version']} sha {v['sha']}, support friction "
            f"{'on' if v['support_friction'] else 'off (mu 1.0)'}, {v['posture']}"
            f"{'' if v.get('current') is None else (', CURRENT code' if v['current'] else ', SUPERSEDED code')}, "
            f"{v['n']} trials" for k, v in sorted(M["family_labels"].items())) + ".", ""]
    if M.get("support_friction"):
        L += ["Support friction (object-on-table, the per-table switch): " + ", ".join(f"{k} {v}" for k, v in
                                                                          M["support_friction"].items()) + " trials.", ""]
    if M.get("not_applicable"):
        L += ["Declined by the family (grasp_steps raised NotImplementedError; not counted): " +
              "; ".join(f"{o} {f} {s}" for o, f, s, _ in M["not_applicable"]) + ".", ""]
    if any(M["tuned_on"].values()):
        L += ["Tuned-on objects (family TUNED_ON): " + "; ".join(f"{f}: {', '.join(v)}" for f, v in M["tuned_on"].items() if v), ""]
    L += [f"Skill-library fingerprints seen ({len(M.get('library_shas') or [])}): {', '.join(M.get('library_shas') or [])} "
          "(more than one = the library changed during the run; per trial in trial.json `library`).", ""]
    L += ["Family versions: " + "; ".join(f"{f}: " + ", ".join(f"v{v.get('version')} sha {v.get('sha')}" for v in vs)
                                          for f, vs in M["family_versions"].items()), ""]
    return "\n".join(L)


def _gc(c: dict) -> str:
    if not c or not c.get("n"):
        return c.get("verdict", "n/a") if c else "n/a"
    return f"{c['k']}/{c['n']} = {100 * c['rate']:.0f} % [{c['ci'][0]:.2f}, {c['ci'][1]:.2f}] {c['verdict']}"


def _fc(fc: dict | None) -> str:
    if not fc or not (fc.get("fresh") or {}).get("n"):
        return "-"
    a, b = fc["fresh"], fc["same_cells_held_out"]
    return (f"{a['k']}/{a['n']} [{a['ci'][0]:.2f}, {a['ci'][1]:.2f}] ({b['k']}/{b['n']}; "
            f"{len(fc.get('cells') or [])} cells)")


def gonogo_markdown(M: dict) -> list[str]:
    G = M.get("gonogo") or {}
    if not G:
        return []
    L = ["## Go / no-go (GR exit gate)", "",
         "Per family label (one code version (sha) x support friction x posture; superseded versions are separate rows, "
         "never pooled). Nominal objects, held-out seeds 101-120 (the fresh block 121-140, run only for cells that "
         "passed, is the last column: its rate vs the same cells' 101-120 rate); success = the whole protocol "
         f"through a clean release, audit OK. Gates: tuned-on objects >= {100 * GATE['tuned_on']:.0f} %, untuned >= "
         f"{100 * GATE['untuned']:.0f} %, grip / load v2 (hold_static) in the derived band 4.5-6.2 on >= "
         f"{100 * GATE['grip_in_band']:.0f} % of the rated held-out trials (mass >= 0.1 kg, a hold reached), audit "
         "100 %. Point estimates decide; 'provisional' = the Wilson 95 % lower bound is under the gate. The grip v1 "
         "proxy (trials before grip/load v2) is shown but never decides.", "",
         "| family label | code | tuned-on objects | untuned objects | grip/load in band | (v1 proxy) | audit | all held-out | verdict | fresh 121-140 (same cells on 101-120) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for lab, g in sorted(G.items()):
        c = g["criteria"]
        v1 = c["grip_in_band"].get("v1_proxy") or {}
        code = f"v{g.get('version')} {str(g.get('sha'))[:8]}" + ("" if g.get("current") is None else
                                                                ("" if g["current"] else " (superseded)"))
        L.append(f"| {lab} | {code} | {_gc(c['tuned_on'])} | {_gc(c['untuned'])} | {_gc(c['grip_in_band'])} | "
                 f"{v1.get('k', 0)}/{v1.get('n', 0)} | {_gc(c['audit'])} | {_gc(g['held_out_all']).replace(' pass', '')} | "
                 f"**{g['overall']}** | {_fc(g.get('fresh_confirm'))} |")
    L += [""]
    return L


def timing_markdown(M: dict) -> list[str]:
    """Human-likeness timing per family label vs the human bands (metrics.HUMAN_TIMING)."""
    from .metrics import HUMAN_TIMING as H
    rows = []
    for f, tot in sorted((M.get("family_totals") or {}).items()):
        st_all = [st for k, st in tot.items() if st and k.endswith(".all")]
        tms = [st.get("timing") or {} for st in st_all]
        if not any(t_.get("n_timed") for t_ in tms):
            continue
        for k, st in tot.items():
            if st and k.endswith(".all") and (st.get("timing") or {}).get("n_timed"):
                t_ = st["timing"]
                rows.append(f"| {f} | {k.split('.')[0]} | {t_['n_timed']} | {t_['approach_s']} | {t_['approach_peak_mps']} | "
                            f"{t_['wrist_speed_contact_mps']} | {t_['contact_to_lift_s']} | {t_['ldlj_reach']} | "
                            f"{t_['ldlj_grasp']} | {t_['ldlj_lift']} |")
    if not rows:
        return ["## Human-likeness timing", "", "No trial of this report carries the timing metrics (added 2026-11-14 "
                "~20:00; earlier trials have no log to recompute them from).", ""]
    b = lambda k: (f"{H[k]['band'][0]}-{H[k]['band'][1]}" if H[k]["band"] else "-")
    L = ["## Human-likeness timing", "",
         "Medians over the trials the bench saw LIFTED (metrics.py `timing`; events: wrist onset 5 cm/s, first hand "
         "contact >= 0.5 N, lift-off 3 mm with no support contact). Human bands (healthy adults; metrics.py "
         "HUMAN_TIMING): approach " + b("approach_s") + " s, peak " + b("approach_peak_mps") + " m/s, wrist speed at "
         "contact " + b("wrist_speed_contact_mps") + " m/s (datasets), contact -> lift-off " + b("contact_to_lift_s") +
         " s (DexYCB s01 median 0.27 s, TACO 0.23 s), LDLJ reach / lift >= -7.5 (one-sided; minimum jerk ~ -5).", "",
         "| family label | split | n timed | approach s | peak m/s | wrist at contact m/s | contact -> lift s | LDLJ reach | LDLJ grasp | LDLJ lift |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    return L + rows + [""]


def catalog_coverage(M: dict) -> dict:
    """How much of the catalog the run covers: objects by kind, benchable, with a family that applies (catalog at
    report time), with >= 1 success on a held-out seed (any family), per family."""
    try:
        from . import select
        rows = select.coverage(api.catalog_objects())
    except Exception as e:                                  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    ok_ho = set()
    ok_any = set()
    for o, d1 in M["cells"].items():
        base = o.split("@")[0]                       # a mass_range end counts for its catalog object
        for f, d2 in d1.items():
            if f == "legacy":
                continue                             # coverage = what the families achieve (legacy is the baseline)
            for sd, d3 in d2.items():
                if (d3.get("held_out") or {}).get("success"):
                    ok_ho.add(base)
                if any((d3.get(k) or {}).get("success") for k in d3):
                    ok_any.add(base)
    return {"n_objects": len(rows), "kinds": kinds, "benchable": sum(1 for r in rows if r["benchable"]),
            "with_family": sum(1 for r in rows if r["ranking"]),
            "with_non_legacy_family": sum(1 for r in rows if r["chosen"]),
            "benched_in_run": len({o.split("@")[0] for o in M["objects"]}), "success_any": len(ok_any),
            "success_held_out": len(ok_ho),
            "objects_success_held_out": sorted(ok_ho)}


SMOKE_NOTE = ("SMOKE TEST - NOT go/no-go evidence: a fixed 12-trial set on TUNING seeds (hgb grasptest smoke), run by a "
              "family owner before promoting a version; it only shows whether the family still runs end to end.")


def write_report(run_dir: Path, title: str | None = None, merge: list | None = None, note: str | None = None) -> dict:
    """matrix.json / matrix.md for a run; `merge` = other run folders whose trials join this report (e.g. the legacy
    baseline run next to the families' run)."""
    run_dir = Path(run_dir)
    trials = load_trials(run_dir)
    smoke_run = bool(trials) and all(r.get("purpose") == "smoke" for r in trials)
    for m in merge or []:
        extra = load_trials(Path(m))
        if smoke_run != (bool(extra) and all(r.get("purpose") == "smoke" for r in extra)) and extra:
            raise ValueError(f"cannot merge {Path(m).name} into {run_dir.name}: smoke-test trials and evidence runs are "
                             "never reported together")
        trials += extra
    n_smoke_dropped = 0
    if not smoke_run:                       # smoke trials are never go/no-go evidence: kept out of evidence reports
        n_smoke_dropped = sum(1 for r in trials if r.get("purpose") == "smoke")
        trials = [r for r in trials if r.get("purpose") != "smoke"]
    M = build_matrix(trials)
    M["smoke"] = smoke_run
    M["smoke_trials_dropped"] = n_smoke_dropped
    if smoke_run:
        M["gonogo"] = {}                    # never computed for a smoke test
        note = SMOKE_NOTE + (f" {note}" if note and note != SMOKE_NOTE else "")
    M["runs"] = [run_dir.name] + [Path(m).name for m in merge or []]
    if note is None and (run_dir / "note.txt").exists():
        note = (run_dir / "note.txt").read_text().strip()
    if note:
        M["note"] = note
        (run_dir / "note.txt").write_text(note + "\n")
    M["catalog_coverage"] = catalog_coverage(M)
    (run_dir / "matrix.json").write_text(json.dumps(M, indent=1, default=str))
    if not smoke_run:
        (run_dir / "gonogo.json").write_text(json.dumps({"runs": M["runs"], "gate": GATE,
                                                         "families": M.get("gonogo")}, indent=1, default=str))
    md = markdown(M, title or run_dir.name)
    cc = M["catalog_coverage"]
    if "error" not in cc:
        md = md.replace("## Family totals", (
            f"Catalog coverage (catalog at report time): {cc['n_objects']} objects ({', '.join(f'{k} {v}' for k, v in cc['kinds'].items())}); "
            f"{cc['benchable']} benchable; {cc['with_family']} with a family whose applicable() > 0 "
            f"({cc['with_non_legacy_family']} other than legacy); {cc['benched_in_run']} benched here; "
            f"{cc['success_any']} with >= 1 success by a family (legacy excluded); {cc['success_held_out']} with >= 1 such "
            f"success on a held-out seed. "
            f"Runs: {', '.join(M['runs'])}.\n\n## Family totals"), 1)
    (run_dir / "matrix.md").write_text(md)
    return M
