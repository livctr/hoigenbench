"""A compact one-file report (~30 KB) for publishing where the page must be sent inline (no file attachments):
the scene as one small JPEG grid, the text, every rubric item with its note, the events, a keyframe strip of the
attempt, and the run metadata. The full report is hoigenbench.report.html.build_report."""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CSS = """:root{/* one column, max 980px: summary, scene + text, rubric by category, events, attempt, run */
--bg:#f3f5f7;--surface:#fff;--ink:#151a21;--muted:#5d6573;--line:#e0e4e9;--accent:#2563c9;
--fd:"Instrument Sans","IBM Plex Sans",system-ui,sans-serif;--fb:"IBM Plex Sans",system-ui,sans-serif;
--fm:"IBM Plex Mono",ui-monospace,Menlo,monospace;--good:#0c9a0c;--warn:#d9940a;--bad:#cf3a3a;--off:#8b929c;color-scheme:light}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0e1116;--surface:#161a21;--ink:#e7eaef;
--muted:#98a1b0;--line:#2a313b;--accent:#6f9ff0;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0e1116;--surface:#161a21;--ink:#e7eaef;--muted:#98a1b0;--line:#2a313b;--accent:#6f9ff0;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 var(--fb)}
.w{max-width:980px;margin:0 auto;padding:26px 18px 44px}h1,h2{font-family:var(--fd);text-wrap:balance;margin:0}
h1{font-size:24px;line-height:1.2}h2{font-size:17px;margin:26px 0 10px}.k{font:12px var(--fm);color:var(--muted);
text-transform:uppercase;letter-spacing:.06em}.m{color:var(--muted)}.n{font-variant-numeric:tabular-nums}
.sum{display:grid;grid-template-columns:1.2fr repeat(3,1fr);gap:10px;margin-top:16px}
.t{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.t b{display:block;font:600 24px/1.1 var(--fd)}.t.h b{font-size:44px}.t small{color:var(--muted);font-size:13px}
.two{display:grid;grid-template-columns:1.1fr 1fr;gap:14px;align-items:start}
img{max-width:100%;height:auto;display:block;border-radius:8px;border:1px solid var(--line)}
.c{font:12px var(--fm);color:var(--muted);margin-top:4px}.p{background:var(--surface);border:1px solid var(--line);
border-radius:10px;padding:14px 16px;font-size:14px}.p p{margin:0 0 8px}
.sc{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--surface)}
table{border-collapse:collapse;width:100%;min-width:640px}td,th{text-align:left;vertical-align:top;padding:8px 10px;
border-bottom:1px solid var(--line);font-size:14px}th{font-size:11.5px;color:var(--muted);text-transform:uppercase;
letter-spacing:.05em}td.i{font-family:var(--fm);border-left:4px solid var(--st);white-space:nowrap}
td.pt{white-space:nowrap;width:120px}.note{color:var(--muted);font-size:13px;margin-top:3px}
.pill{font-size:11px;font-weight:600;padding:0 7px;border-radius:999px;border:1px solid var(--st);
background:color-mix(in srgb,var(--st) 14%,transparent)}.g{--st:var(--good)}.a{--st:var(--warn)}.r{--st:var(--bad)}
.o{--st:var(--off)}.ev{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:6px}
.ev div{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:5px 9px;font-size:13px}
.ev .x{color:var(--muted)}dl{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:8px 16px;margin:0}
dt{font-size:12px;color:var(--muted)}dd{margin:0}
@media(max-width:820px){.two{grid-template-columns:1fr}.sum{grid-template-columns:repeat(3,1fr)}.sum .h{grid-column:1/-1}}
@media(max-width:420px){.w{padding:18px 16px}.sum{grid-template-columns:1fr}}"""


def _jpeg(img: Image.Image, q: int) -> str:
    b = io.BytesIO()
    img.convert("RGB").save(b, "JPEG", quality=q, optimize=True, progressive=True)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def _scene_grid(scene_dir: Path, cell=(260, 195), q=40) -> str | None:
    cams = ["cam_front", "cam_side", "cam_top", "cam_hands"]
    ims = [Image.open(scene_dir / f"{c}.png") for c in cams if (scene_dir / f"{c}.png").exists()]
    if not ims:
        return None
    grid = Image.new("RGB", (cell[0] * 2, cell[1] * ((len(ims) + 1) // 2)), "white")
    for k, im in enumerate(ims):
        grid.paste(im.convert("RGB").resize(cell), ((k % 2) * cell[0], (k // 2) * cell[1]))
    return _jpeg(grid, q)


def _strip(video: Path, n=3, cell=(200, 150), q=40) -> tuple[str | None, list[float]]:
    if not video.exists():
        return None, []
    import imageio.v3 as iio
    fr = iio.imread(video)
    idx = np.linspace(0, len(fr) - 1, n).astype(int) if n > 1 else [0]
    idx = [int(len(fr) * f) for f in (0.0, 0.35, 0.6)][: n - 1] + [len(fr) - 1] if n == 3 else idx
    out = Image.new("RGB", (cell[0] * len(idx), cell[1]))
    times = []
    for k, i in enumerate(idx):
        t = Image.fromarray(fr[i]).resize(cell)
        d = ImageDraw.Draw(t)
        d.rectangle((0, 0, 50, 14), fill=(255, 255, 255))
        d.text((3, 2), f"t={i / 30:.1f}s", fill=(20, 20, 20))
        out.paste(t, (k * cell[0], 0))
        times.append(round(i / 30, 1))
    return _jpeg(out, q), times


def _cls(it: dict) -> tuple[str, str]:
    if it.get("gated"):
        return "o", "gated"
    f = it["points"] / it["pts"] if it["pts"] else 0
    return ("g", "met") if f >= 0.8 else ("a", "partial") if f >= 0.2 else ("r", "missed")


def build_compact_report(run_dir: str | Path, out: str | Path | None = None) -> Path:
    run_dir = Path(run_dir)
    s = json.loads((run_dir / "score.json").read_text())
    meta = json.loads((run_dir / "agent_meta.json").read_text()) if (run_dir / "agent_meta.json").exists() else {}
    text = (run_dir / "text.md").read_text() if (run_dir / "text.md").exists() else ""
    e = html.escape
    paras = []
    for block in text.strip().split("\n\n"):
        block = block.strip()
        if block.startswith("## "):
            paras.append(f"<p><b>{e(block[3:])}</b></p>")
        elif block:
            paras.append(f"<p>{e(' '.join(block.split()))}</p>")
    grid = _scene_grid(run_dir / "scene")
    strip, times = _strip(run_dir / "video_cam_hands.mp4")
    cat = s["by_category"]
    tiles = "".join(f'<div class="t"><small>{k.title()}</small><b class="n">{v["points"]:.2f}'
                    f'<small> / {v["max"]:g}</small></b></div>' for k, v in cat.items())
    rows = {k: [] for k in cat}
    for it in s["items"]:
        c, lab = _cls(it)
        mod = (f' · ×{it["multiplier"]:.2f} progress' if it.get("multiplier") not in (None, 1, 1.0) else "")
        gate = f' · gate {e(str(it["gate"]))}' if it.get("gate") else ""
        rows[it["category"]].append(
            f'<tr class="{c}"><td class="i">{e(it["id"])}</td><td class="m">{e(it["part"])}</td>'
            f'<td>{e(it["requirement"])}<div class="note">{e(it["note"])}</div></td>'
            f'<td class="pt n"><b>{it["points"]:.2f}</b> / {it["pts"]:g} <span class="pill">{lab}</span>'
            f'<div class="note">score {it["score"]:.2f}{mod}{gate}</div></td></tr>')
    tables = "".join(
        f'<h2>{k.title()} <span class="m n">{cat[k]["points"]:.2f} / {cat[k]["max"]:g}</span></h2>'
        f'<div class="sc"><table><tr><th>ID</th><th>Part</th><th>Requirement and evaluation</th><th>Points</th></tr>'
        f'{"".join(v)}</table></div>' for k, v in rows.items())
    evs = "".join(f'<div class="{"" if ev.get("t") is not None else "x"}"><b>{e(ev["id"])}</b> {e(ev["name"])}'
                  f'<span class="m n"> · {"%.1f s" % ev["t"] if ev.get("t") is not None else "not detected"}</span></div>'
                  for ev in s["events"])
    lg = s.get("log", {})
    subs = meta.get("subagents") or []
    run_meta = {
        "Model": meta.get("model", "?"), "Cost": f'${meta.get("cost_usd", 0):.2f}',
        "Session": f'{meta.get("wall_time_s", 0) / 60:.0f} min, {meta.get("num_turns", "?")} turns',
        "Budget": f'{meta.get("budget_min", "?")} min, ≤ {meta.get("max_subagents", "?")} subagents',
        "Subagents used": str(len(subs)), "Episode": f'{lg.get("duration_s", 0):.1f} s simulated',
        "Rubric visible to model": "yes" if meta.get("show_rubric") else "no",
    }
    dl = "".join(f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>" for k, v in run_meta.items())
    n_ev = sum(ev.get("t") is not None for ev in s["events"])
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Drink-water HOI eval</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono&family=IBM+Plex+Sans:wght@400;600&family=Instrument+Sans:wght@600&display=swap">
<style>{CSS}</style></head><body><div class="w">
<div class="k">hoigenbench · scenario 1 of 100 · {e(s["task"])}</div><h1>{e(s.get("title", s["task"]))}</h1>
<div class="m">One attempt by {e(str(meta.get("model", "?")))}, re-run in a fresh simulation and scored on the log.</div>
<div class="sum"><div class="t h"><small>Total score</small><b class="n">{s["total"]:.2f}<small> / 100</small></b>
<small>{n_ev} of {len(s["events"])} events detected · progress {s["progress"]:.2f}</small></div>{tiles}</div>
<div class="two"><div><h2>Original scene (t = 0)</h2>{f'<img src="{grid}" alt="The scene at t = 0 from four cameras">' if grid else ''}
<div class="c">front · side / top · hands. Seated SOMA-X body (62 kg), threaded bottle with 900 water particles, cup.</div></div>
<div><h2>Text description</h2><div class="p">{"".join(paras)}</div></div></div>
<h2>Rubric</h2><div class="m" style="font-size:13px">Points = pts × score × multiplier; a gated item scores 0 until its gate holds.
<span class="pill g">met ≥ 80%</span> <span class="pill a">partial</span> <span class="pill r">missed</span> <span class="pill o">gated</span></div>
{tables}
<h2>Events</h2><div class="ev">{evs}</div>
<h2>The attempt</h2>{f'<img src="{strip}" alt="Frames of the attempt from the hands camera">' if strip else ''}
<div class="c">hands camera at {", ".join(f"{t} s" for t in times)}. Full videos: results/{e(run_dir.parent.name)}/{e(run_dir.name)}/video_*.mp4</div>
<h2>Run</h2><dl>{dl}</dl></div></body></html>"""
    out = Path(out) if out else run_dir / "report_compact.html"
    out.write_text(page)
    return out
