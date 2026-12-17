"""report.md and report.html for a spec run (tables per seed; keyframes in the HTML), and the search report."""
from __future__ import annotations

import html
import json
from pathlib import Path

from .predicates import lookup


def _f(v, n=1):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{n}f}"
    return str(v)


def seed_rows(spec, results: list[dict]) -> tuple[list[str], list[list[str]]]:
    focus = spec.focus or []
    head = ["seed", "split", "success", "failed criteria / fail step"]
    for o in focus:
        head += [f"{o} lift mm", f"{o} end tilt", f"{o} goal err mm", f"{o} grip/load", f"{o} slip held mm / deg",
                 f"{o} segments on (palm thumb idx mid ring lit)"]
    head += ["smoothness (step: LDLJ / peaks / path ratio)", "self-pen mm", "min arm margin deg", "audit", "wall s"]
    rows = []
    for r in sorted(results, key=lambda x: (x.get("split") != "tuned", x.get("seed", 0))):
        m = r.get("metrics") or {}
        failed = [k for k, v in (r.get("criteria") or {}).items() if not v]
        fs = m.get("fail")
        why = ", ".join(failed) or "-"
        if fs:
            why += f" | {fs['step']} failed at {fs['t']} s: {fs['note'][:80]}"
        if (r.get("run") or {}).get("error"):
            why += f" | error: {str(r['run']['error']).splitlines()[0][:100]}"
        row = [str(r.get("seed")), r.get("split", ""), "yes" if r.get("success") else "**no**", why]
        for o in focus:
            g = lookup(r, f"grip.{o}") or {}
            sh = g.get("slip_held") or {}
            segs = (lookup(r, f"contacts.{o}.segments") or {})
            seg = " ".join(_f((segs.get(s) or {}).get("on_frac"), 2) for s in ("palm", "thumb", "index", "middle", "ring", "little"))
            row += [_f(lookup(r, f"objects.{o}.lift_max_mm")), _f(lookup(r, f"objects.{o}.end_tilt_deg")),
                    _f(lookup(r, f"objects.{o}.goal_err_mm")), _f(g.get("grip_load_med")),
                    f"{_f(sh.get('pos_mm_max'))} / {_f(sh.get('rot_deg_max'))}", seg or "-"]
        sm = m.get("smoothness") or {}
        row.append("; ".join(f"{k}: {_f(v.get('ldlj'))} / {v.get('n_peaks')} / {_f(v.get('path_ratio'))}"
                             for k, v in sm.items() if v.get("T", 0) and v["T"] >= 0.3) or "-")
        row.append(_f((m.get("self_penetration") or {}).get("depth_mm")))
        jm = m.get("joint_margins") or {}
        arms = [v for k, v in jm.items() if k.endswith("_arm")]
        row.append(_f(min((a["min_margin_deg"] for a in arms), default=None)))
        a = r.get("audit") or {}
        row.append("ok" if a.get("ok") else ("n/a" if a.get("ok") is None else "**VIOLATION**"))
        row.append(_f((r.get("run") or {}).get("wall_s"), 0))
        rows.append(row)
    return head, rows


def md_table(head, rows) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(c.replace("|", "/") for c in row) + " |" for row in rows]
    return "\n".join(out)


def write_report(spec, summary: dict, results: list[dict], base: Path) -> None:
    head, rows = seed_rows(spec, results)
    t, h = summary["tuned"], summary["held_out"]
    lines = [f"# Skill test `{spec.name}` / {summary.get('tag')}", "",
             spec.description or "", "",
             f"**Tuned seeds {t['n_success']} / {t['n']}; held-out seeds {h['n_success']} / {h['n']}** "
             f"(tuned = seeds used while choosing the parameters; held-out = never used for that).", "",
             f"Parameters: `{json.dumps(summary.get('params'), default=str)}`", "",
             f"Scene: task `{spec.task}`, water {'on' if spec.water else 'off (no-water mode)'}, body overrides "
             f"`{json.dumps(spec.body)}`, assist off. Audit: the classified no-glue audit of each run's compiled model.",
             ""]
    rig = next((r.get("rig") for r in results if r.get("rig")), None)
    if rig:
        lines += [f"RIG initial condition (not part of any demo): {json.dumps(rig, default=str)[:400]}", ""]
    if spec.provenance:
        lines += ["Provenance: " + "; ".join(f"{k}: {v}" for k, v in spec.provenance.items()), ""]
    lines += ["## Seeds", "", md_table(head, rows), ""]
    if summary.get("aggregate"):
        lines += ["## Aggregates over all seeds (median [min, max])", ""]
        for k, v in summary["aggregate"].items():
            lines.append(f"- `{k}`: {v['median']} [{v['min']}, {v['max']}] (n {v['n']})")
        lines.append("")
    lines += ["Metric definitions: hoigenbench/harness/metrics.py (docstring); all numbers measured in these runs "
              "(descriptive). Success items are the spec author's choice, not a validation.", ""]
    (base / "report.md").write_text("\n".join(lines))
    # html with keyframes
    body = [f"<h1>Skill test {html.escape(spec.name)} / {html.escape(str(summary.get('tag')))}</h1>",
            f"<p>{html.escape(spec.description or '')}</p>",
            f"<p><b>Tuned {t['n_success']} / {t['n']}; held-out {h['n_success']} / {h['n']}</b></p>",
            f"<p>Parameters: <code>{html.escape(json.dumps(summary.get('params'), default=str))}</code></p>",
            "<table><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in head) + "</tr>"]
    for row in rows:
        body.append("<tr>" + "".join(f"<td>{html.escape(c.replace('**', ''))}</td>" for c in row) + "</tr>")
    body.append("</table>")
    for r in sorted(results, key=lambda x: (x.get("split") != "tuned", x.get("seed", 0))):
        kfs = r.get("keyframes") or []
        if not kfs:
            continue
        rel = Path(r["out"]).name
        body.append(f"<h2>seed {r.get('seed')} ({r.get('split')}): keyframes</h2><div class='kf'>")
        for k in kfs:
            body.append(f"<figure><img src='{rel}/{html.escape(k)}' width='320'><figcaption>{html.escape(k)}"
                        f"</figcaption></figure>")
        body.append("</div>")
    css = ("body{font-family:sans-serif;margin:16px;max-width:1600px}table{border-collapse:collapse;font-size:12px}"
           "td,th{border:1px solid #ccc;padding:3px 5px;vertical-align:top}.kf{display:flex;flex-wrap:wrap;gap:6px}"
           "figure{margin:0}figcaption{font-size:10px}")
    (base / "report.html").write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(spec.name)}"
                                      f"</title><style>{css}</style></head><body>{''.join(body)}</body></html>")


def write_search_report(spec, rep: dict, base: Path) -> None:
    lines = [f"# Parameter search `{spec.name}` / {rep['tag']}", "",
             f"Method: {rep['method']}; budget {rep['budget']} candidates x {len(rep['tuned_seeds'])} tuned seeds "
             f"({rep['n_runs']} runs, {rep['wall_s']} s wall). Searched: "
             + ", ".join(f"`{p['name']}` [{p.get('low', '')}, {p.get('high', '')}]" + (f" {p['choices']}" if p.get("choices") else "")
                         for p in rep["searched"]), "",
             f"Objective (mean over tuned seeds): `{json.dumps(rep['objective'])}`", "",
             "## Result: tuned vs held-out (search never counts as validation)", "",
             "| parameters | tuned seeds success | tuned score | held-out seeds success | held-out score |",
             "|---|---|---|---|---|"]
    for k in ("default", "best"):
        e = rep.get(k) or {}
        ho = e.get("held_out") or {}
        lines.append(f"| {k}: `{json.dumps(e.get('params'), default=str)}` | {e.get('tuned_success', '-')} | "
                     f"{_f(e.get('tuned_score'))} | {ho.get('success', '-')} | {_f(ho.get('score'))} |")
    lines += ["", "Held-out seeds were run only for the default and the selected best parameters, after the search "
              "ended.", "", "## Every candidate (tuned seeds only)", "",
              "| # | gen | parameters | success | score |", "|---|---|---|---|---|"]
    for i, c in enumerate(rep["candidates"]):
        lines.append(f"| {i} | {c.get('gen')} | `{json.dumps(c['params'], default=str)}` | {c['success']} | {_f(c['score'])} |")
    (base / "search.md").write_text("\n".join(lines) + "\n")
