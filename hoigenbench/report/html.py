"""HTML reports: one self-contained page per scored run, and a benchmark summary over runs.

    from hoigenbench.report.html import build_report, build_benchmark_report
    build_report("results/<run_id>/drink_water")          # -> results/<run_id>/drink_water/report.html
    build_benchmark_report("results/<run_id>")            # -> results/<run_id>/benchmark.html

A run directory (the harness writes it; `hgb run`/`hgb eval` fill the core of it):

    score.json          the rubric result (CONTRACT.md section 8)              required
    scene/<camera>.png  renders of the initial scene, one per camera           optional (section 1)
    text.md             the task text the model was given                      optional (else tasks/<id>/text.md)
    video_<camera>.mp4  the attempt, rendered during the official run          optional (linked, not inlined)
    keyframes*.png      keyframe strips of the attempt                         optional (inlined)
    log_meta.json       runner metadata (realtime factor, error, ...)          optional
    agent_meta.json     model, cost, tokens, turns, wall time, subagents       optional (footer)
    policy.py           the submission                                         optional (linked)

Images are inlined as data: URIs (re-encoded to JPEG when large) so the page stands alone; videos are referenced
by relative path (they sit next to report.html when published from files). No remote requests except Google Fonts.
"""
from __future__ import annotations

import base64
import html
import io
import json
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

__all__ = ["build_report", "build_benchmark_report", "render_report_html"]

CATEGORIES = [("motion", "Motion"), ("contact", "Contact"), ("manipulation", "Manipulation")]
FONTS_URL = ("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:"
             "ital,wght@0,400;0,500;0,600;1,400&family=Instrument+Sans:wght@500;600;700&display=swap")
MAX_INLINE_IMAGE_BYTES = 180_000      # larger images are re-encoded as JPEG
MAX_IMAGE_WIDTH = 1280
MAX_EVIDENCE_CHARS = 6000

# ---------------------------------------------------------------------------------------------------------------
CSS = """
:root {
  /* layout: one centred column (max 1120px, 20px gutter); summary first, then scene + text, rubric, events,
     attempt, run metadata; grids stack to one column under ~420px */
  --bg: #f4f6f8;
  --surface: #ffffff;
  --ink: #14181f;
  --muted: #5c6472;
  --line: #e1e5ea;
  --accent: #2563c9;
  --font-display: "Instrument Sans", "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --font-body: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0e1116;
    --surface: #161a21;
    --ink: #e7eaef;
    --muted: #98a1b0;
    --line: #29303a;
    --accent: #6f9ff0;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #0e1116;
  --surface: #161a21;
  --ink: #e7eaef;
  --muted: #98a1b0;
  --line: #29303a;
  --accent: #6f9ff0;
  color-scheme: dark;
}
/* semantic item state: fixed across themes, never used for the accent */
:root { --good: #0ca30c; --warn: #e8a10c; --bad: #d03b3b; --off: #8b929c; }

* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font-family: var(--font-body); font-size: 15px; line-height: 1.5;
}
.wrap { max-width: 1120px; margin: 0 auto; padding: 28px 20px 48px; }
h1, h2, h3 { font-family: var(--font-display); text-wrap: balance; margin: 0; letter-spacing: -0.01em; }
h1 { font-size: 26px; font-weight: 700; line-height: 1.2; }
h2 { font-size: 18px; font-weight: 600; margin-bottom: 12px; }
h3 { font-size: 15px; font-weight: 600; }
a { color: var(--accent); }
code, .mono { font-family: var(--font-mono); font-size: 0.92em; }
.num { font-variant-numeric: tabular-nums; }
.muted { color: var(--muted); }
section { margin-top: 28px; }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 18px 20px; }
.kicker { font-family: var(--font-mono); font-size: 12px; color: var(--muted); text-transform: uppercase;
          letter-spacing: 0.06em; }
header.top { display: flex; flex-wrap: wrap; gap: 8px 24px; align-items: flex-end; justify-content: space-between; }
header.top .sub { color: var(--muted); margin-top: 4px; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip { font-size: 12.5px; padding: 3px 9px; border: 1px solid var(--line); border-radius: 999px;
        background: var(--surface); color: var(--muted); white-space: nowrap; }
.chip b { color: var(--ink); font-weight: 600; }

/* summary */
.summary { display: grid; grid-template-columns: minmax(220px, 1.1fr) repeat(3, minmax(150px, 1fr)); gap: 12px; }
.tile { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }
.tile .label { font-size: 13px; color: var(--muted); }
.tile .value { font-family: var(--font-display); font-weight: 600; font-size: 26px; line-height: 1.15; margin-top: 2px; }
.tile .value small { font-size: 15px; color: var(--muted); font-weight: 500; }
.tile.hero .value { font-size: 52px; letter-spacing: -0.02em; }
.tile.hero .value small { font-size: 20px; }
.meter { height: 8px; border-radius: 999px; background: color-mix(in srgb, var(--accent) 16%, transparent);
         overflow: hidden; margin-top: 10px; }
.meter > i { display: block; height: 100%; border-radius: 999px; background: var(--accent); }
.tile .foot { font-size: 12.5px; color: var(--muted); margin-top: 8px; }
.alert { margin-top: 12px; padding: 10px 14px; border-radius: 8px; border: 1px solid var(--bad);
         border-left-width: 4px; background: color-mix(in srgb, var(--bad) 7%, var(--surface)); }

/* scene + text */
.two { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; align-items: start; }
.views { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
figure { margin: 0; }
figure img { display: block; width: 100%; height: auto; border-radius: 8px; border: 1px solid var(--line);
             background: var(--bg); }
figcaption { font-family: var(--font-mono); font-size: 12px; color: var(--muted); margin-top: 4px; }
.prose h2, .prose h3 { font-size: 15px; margin: 14px 0 6px; }
.prose h2:first-child, .prose h3:first-child { margin-top: 0; }
.prose p { margin: 0 0 10px; }
.empty { color: var(--muted); font-style: italic; padding: 14px; border: 1px dashed var(--line); border-radius: 8px; }

/* rubric */
.cat { margin-top: 18px; }
.cat-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 16px; margin-bottom: 8px; }
.cat-head .meter { flex: 1 1 160px; max-width: 280px; margin-top: 0; align-self: center; }
.cat-head .pts { font-family: var(--font-display); font-weight: 600; font-size: 17px; }
.scroll { overflow-x: auto; -webkit-overflow-scrolling: touch; border: 1px solid var(--line); border-radius: 10px;
          background: var(--surface); }
table { border-collapse: collapse; width: 100%; }
table.rubric { min-width: 720px; }
th, td { text-align: left; vertical-align: top; padding: 10px 12px; border-bottom: 1px solid var(--line); }
tr:last-child td { border-bottom: 0; }
th { font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em;
     background: color-mix(in srgb, var(--line) 35%, var(--surface)); }
td.id { width: 64px; white-space: nowrap; position: relative; padding-left: 16px; font-family: var(--font-mono);
        font-weight: 500; }
td.id::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--st); }
td.part { width: 104px; color: var(--muted); font-size: 13.5px; }
td.req .note { margin-top: 5px; font-size: 13.5px; color: var(--muted); }
td.req .note b { color: var(--ink); font-weight: 500; }
td.pts { width: 170px; }
td.mod { width: 130px; font-size: 13px; }
.bar { height: 8px; border-radius: 999px; background: color-mix(in srgb, var(--st) 18%, transparent);
       overflow: hidden; margin-top: 6px; }
.bar > i { display: block; height: 100%; border-radius: 999px; background: var(--st); }
.ptsline { display: flex; justify-content: space-between; gap: 8px; align-items: baseline; }
.ptsline .got { font-weight: 600; }
.pill { display: inline-flex; align-items: center; gap: 4px; font-size: 11.5px; font-weight: 600; padding: 1px 8px;
        border-radius: 999px; border: 1px solid var(--st); color: var(--ink);
        background: color-mix(in srgb, var(--st) 14%, transparent); white-space: nowrap; }
.pill .ic { color: var(--st); font-weight: 700; }
.st-good { --st: var(--good); } .st-warn { --st: var(--warn); } .st-bad { --st: var(--bad); }
.st-off { --st: var(--off); }
.modtag { display: inline-block; margin: 0 4px 4px 0; font-size: 12px; padding: 1px 7px; border-radius: 6px;
          border: 1px solid var(--line); color: var(--muted); white-space: nowrap; }
details { margin-top: 6px; }
summary { cursor: pointer; font-size: 12.5px; color: var(--accent); width: fit-content; }
pre.ev { margin: 6px 0 0; padding: 10px 12px; border-radius: 8px; background: var(--bg); border: 1px solid var(--line);
         font-family: var(--font-mono); font-size: 12px; line-height: 1.45; white-space: pre-wrap;
         word-break: break-word; max-height: 360px; overflow: auto; }
.legend { display: flex; flex-wrap: wrap; gap: 8px 14px; font-size: 12.5px; color: var(--muted); margin-top: 8px; }

/* events */
.track { position: relative; height: 92px; margin: 6px 4px 0; }
.track .axis { position: absolute; left: 0; right: 0; top: 46px; height: 2px; background: var(--line); }
.track .span { position: absolute; top: 45px; height: 4px; border-radius: 2px;
               background: color-mix(in srgb, var(--accent) 35%, transparent); }
.track .ev { position: absolute; top: 0; height: 92px; width: 0; }
.track .ev i { position: absolute; left: -5px; top: 42px; width: 10px; height: 10px; border-radius: 50%;
               background: var(--accent); box-shadow: 0 0 0 2px var(--surface); }
.track .ev span { position: absolute; transform: translateX(-50%); font-family: var(--font-mono); font-size: 11px;
                  color: var(--ink); white-space: nowrap; }
.track .ev.up span { top: 10px; } .track .ev.dn span { top: 62px; }
.track .ev::after { content: ""; position: absolute; left: 0; width: 1px; background: var(--line); }
.track .ev.up::after { top: 26px; height: 16px; } .track .ev.dn::after { top: 52px; height: 10px; }
.track .mark { position: absolute; top: 34px; height: 26px; width: 0; border-left: 1px dashed var(--muted); }
.track .mark span { position: absolute; top: -18px; left: 4px; font-size: 11px; color: var(--muted); white-space: nowrap; }
.track .mark.right span { left: auto; right: 4px; }
.ticks { position: relative; height: 18px; margin: 0 4px; font-size: 11px; color: var(--muted); }
.ticks span { position: absolute; transform: translateX(-50%); }
.evgrid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 6px 10px; margin-top: 14px; }
.evitem { display: flex; gap: 8px; align-items: baseline; font-size: 13.5px; padding: 6px 10px; border-radius: 8px;
          border: 1px solid var(--line); background: var(--surface); }
.evitem .dot { width: 9px; height: 9px; border-radius: 50%; flex: none; transform: translateY(1px);
               background: var(--accent); }
.evitem.miss { color: var(--muted); }
.evitem.miss .dot { background: transparent; border: 1.5px solid var(--muted); }
.evitem .eid { font-family: var(--font-mono); font-weight: 500; }
.evitem .t { margin-left: auto; font-variant-numeric: tabular-nums; color: var(--muted); white-space: nowrap; }

/* attempt */
.videos { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; max-width: 900px; }
.videos .main { grid-column: 1 / -1; }
video { display: block; width: 100%; border-radius: 8px; border: 1px solid var(--line); background: #000; }

/* footer */
footer { margin-top: 32px; }
dl.meta { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 10px 18px; margin: 0; }
dl.meta div { min-width: 0; }
dl.meta dt { font-size: 12px; color: var(--muted); }
dl.meta dd { margin: 0; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.subagents { margin-top: 12px; font-size: 13.5px; }
.subagents li { margin: 2px 0; }

/* benchmark table */
table.bench { min-width: 900px; }
table.bench th, table.bench td { padding: 10px 9px; }
table.bench td.n, table.bench th.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
table.bench td.total { width: 150px; min-width: 130px; }
table.bench td.title { min-width: 200px; }
table.bench td.model { white-space: nowrap; font-size: 13.5px; }

@media (max-width: 900px) {
  .summary { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .summary .hero { grid-column: 1 / -1; }
  .two { grid-template-columns: 1fr; }
}
@media (max-width: 420px) {
  .wrap { padding: 20px 16px 40px; }
  .summary, .views, .videos { grid-template-columns: 1fr; }
  .tile.hero .value { font-size: 44px; }
}
@media print { .scroll { overflow: visible; } details { display: none; } }
"""


# ---------------------------------------------------------------------------------------------------------------
def _e(x: Any) -> str:
    return html.escape("" if x is None else str(x), quote=True)


def _fmt(x: Any, nd: int = 1) -> str:
    if x is None:
        return "—"
    try:
        f = float(x)
    except (TypeError, ValueError):
        return _e(x)
    if math.isnan(f):
        return "—"
    s = f"{f:.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s and nd > 1 else s


def _pts(x: Any) -> str:
    """Points: integers bare, otherwise one decimal (two when < 1)."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return "—"
    if abs(f - round(f)) < 1e-9:
        return str(int(round(f)))
    return f"{f:.2f}" if abs(f) < 1 else f"{f:.1f}"


def _read_json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _state(item: dict) -> tuple[str, str, str]:
    """(css class, label, icon) of an item's state, from its earned fraction of pts."""
    if item.get("gated"):
        return "st-off", "gated", "⊘"
    pts = float(item.get("pts") or 0)
    frac = float(item.get("points") or 0) / pts if pts else float(item.get("score") or 0)
    if frac >= 0.8 - 1e-9:
        return "st-good", "full" if frac >= 0.999 else "most", "✓"
    if frac >= 0.2 - 1e-9:
        return "st-warn", "partial", "◐"
    return "st-bad", "missed", "✕"


def _image_data_uri(path: Path, max_width: int = MAX_IMAGE_WIDTH) -> str:
    raw = path.read_bytes()
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp",
            "gif": "image/gif"}.get(path.suffix.lower().lstrip("."), "application/octet-stream")
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(raw))
        if len(raw) > MAX_INLINE_IMAGE_BYTES or im.width > max_width:
            im = im.convert("RGB")
            if im.width > max_width:
                im = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=86, optimize=True, progressive=True)
            if buf.tell() < len(raw):
                raw, mime = buf.getvalue(), "image/jpeg"
    except Exception:
        pass
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _md_inline(s: str) -> str:
    s = _e(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?![*\w])", r"<em>\1</em>", s)
    return s


def _md_to_html(text: str) -> str:
    """Tiny Markdown subset: #-headings, paragraphs, -/* bullet lists, numbered lists, inline code/bold/italic."""
    out, para, items, ordered = [], [], [], False

    def flush():
        nonlocal para, items
        if para:
            out.append("<p>" + _md_inline(" ".join(para)) + "</p>")
            para = []
        if items:
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{_md_inline(i)}</li>" for i in items) + f"</{tag}>")
            items = []

    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if not s:
            flush()
        elif m:
            flush()
            lvl = min(3, max(2, len(m.group(1)) + 1))
            out.append(f"<h{lvl}>{_md_inline(m.group(2))}</h{lvl}>")
        elif re.match(r"^[-*]\s+", s):
            if para:
                flush()
            ordered = False
            items.append(re.sub(r"^[-*]\s+", "", s))
        elif re.match(r"^\d+[.)]\s+", s):
            if para:
                flush()
            ordered = True
            items.append(re.sub(r"^\d+[.)]\s+", "", s))
        else:
            if items:
                flush()
            para.append(s)
    flush()
    return "\n".join(out)


def _trim(obj: Any, max_list: int = 12, depth: int = 0) -> Any:
    """Shorten long lists / deep nests for display."""
    if depth > 6:
        return "…"
    if isinstance(obj, dict):
        return {str(k): _trim(v, max_list, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        lst = [_trim(v, max_list, depth + 1) for v in obj[:max_list]]
        if len(obj) > max_list:
            lst.append(f"… (+{len(obj) - max_list} more)")
        return lst
    if isinstance(obj, float):
        return round(obj, 4) if math.isfinite(obj) else str(obj)
    return obj


def _evidence_html(ev: Any) -> str:
    if ev in (None, {}, []):
        return ""
    try:
        txt = json.dumps(_trim(ev), indent=1, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        txt = str(ev)
    if len(txt) > MAX_EVIDENCE_CHARS:
        txt = txt[:MAX_EVIDENCE_CHARS] + f"\n… (truncated, {len(txt)} chars)"
    n = len(ev) if isinstance(ev, (dict, list)) else 1
    return (f'<details><summary>evidence ({n} field{"s" if n != 1 else ""})</summary>'
            f'<pre class="ev">{_e(txt)}</pre></details>')


def _page(title: str, body: str) -> str:
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>{_e(title)}</title>\n"
        "<link rel=\"preconnect\" href=\"https://fonts.googleapis.com\">\n"
        "<link rel=\"preconnect\" href=\"https://fonts.gstatic.com\" crossorigin>\n"
        f"<link rel=\"stylesheet\" href=\"{FONTS_URL}\">\n"
        f"<style>{CSS}</style>\n</head>\n<body>\n<div class=\"wrap\">\n{body}\n</div>\n</body>\n</html>\n"
    )


def _short_title(task_id: str) -> str:
    """'drink_water' -> 'Drink-water HOI eval'."""
    words = task_id.replace("_", "-").strip("-")
    return f"{words[:1].upper()}{words[1:]} HOI eval"


# ---------------------------------------------------------------------------------------------------------------
def _summary_html(score: dict, agent: dict | None, log_meta: dict | None) -> str:
    total, mx = float(score.get("total") or 0), float(score.get("max") or 100)
    events = score.get("events") or []
    n_det = sum(1 for e in events if e.get("frame") is not None or e.get("t") is not None)
    prog = score.get("progress")
    hero = (f'<div class="tile hero"><div class="label">Total score</div>'
            f'<div class="value">{_pts(total)}<small> / {_pts(mx)}</small></div>'
            f'<div class="meter" title="{_pts(total)} of {_pts(mx)} points"><i style="width:{100 * total / mx:.1f}%">'
            f'</i></div><div class="foot">Progress p = {_fmt(prog, 2)} · {n_det} of {len(events)} events detected'
            f'</div></div>')
    tiles = [hero]
    by = score.get("by_category") or {}
    for key, label in CATEGORIES:
        c = by.get(key) or {}
        p, m = float(c.get("points") or 0), float(c.get("max") or 0)
        items = [it for it in score.get("items", []) if it.get("category") == key]
        nfull = sum(1 for it in items if _state(it)[0] == "st-good")
        tiles.append(
            f'<div class="tile"><div class="label">{label}</div>'
            f'<div class="value">{_pts(p)}<small> / {_pts(m)}</small></div>'
            f'<div class="meter" title="{label}: {_pts(p)} of {_pts(m)}"><i style="width:{(100 * p / m) if m else 0:.1f}%">'
            f'</i></div><div class="foot">{len(items)} items · {nfull} at ≥ 80%</div></div>')
    out = f'<section aria-label="Summary" style="margin-top:20px"><div class="summary">{"".join(tiles)}</div>'
    err = (score.get("log") or {}).get("error") or (log_meta or {}).get("error")
    if err:
        out += (f'<div class="alert"><b>The policy raised an error</b> and the episode ended early; the log up to '
                f'that point was scored.<pre class="ev">{_e(str(err)[:2000])}</pre></div>')
    if agent and agent.get("error"):
        out += f'<div class="alert"><b>Agent run problem:</b> {_e(str(agent["error"])[:1000])}</div>'
    return out + "</section>"


def _scene_html(run_dir: Path, out_dir: Path, text: str) -> str:
    imgs = sorted((run_dir / "scene").glob("*.png")) + sorted((run_dir / "scene").glob("*.jpg"))
    order = ["cam_front", "cam_side", "cam_top", "cam_hands"]
    imgs.sort(key=lambda p: (order.index(p.stem) if p.stem in order else len(order), p.stem))
    if imgs:
        figs = "".join(f'<figure><img loading="lazy" alt="Initial scene from {_e(p.stem)}" '
                       f'src="{_image_data_uri(p)}"><figcaption>{_e(p.stem)}</figcaption></figure>' for p in imgs)
        views = f'<div class="views">{figs}</div>'
    else:
        views = '<div class="empty">No scene renders found (expected <code>scene/&lt;camera&gt;.png</code>).</div>'
    prose = _md_to_html(text) if text.strip() else '<div class="empty">No task text found.</div>'
    return (f'<section><div class="two"><div><h2>Scene at t = 0</h2>{views}</div>'
            f'<div><h2>Task description</h2><div class="card prose">{prose}</div></div></div></section>')


def _item_row(it: dict) -> str:
    cls, label, icon = _state(it)
    pts, got = float(it.get("pts") or 0), float(it.get("points") or 0)
    frac = max(0.0, min(1.0, got / pts)) if pts else 0.0
    score = it.get("score")
    mods = []
    mult = it.get("multiplier")
    if mult is not None and abs(float(mult) - 1.0) > 1e-9:
        mods.append(f'<span class="modtag" title="points are multiplied by this factor">× {_fmt(mult, 2)}'
                    f'{" progress" if it.get("multiplier_kind", "progress") == "progress" else ""}</span>')
    if it.get("gate"):
        mods.append(f'<span class="modtag" title="item is gated on this condition">gate {_e(it["gate"])}</span>')
    if it.get("gated"):
        mods.append('<span class="modtag" title="gate not met: the item scores 0">gate not met</span>')
    mods_html = "".join(mods) or '<span class="muted">—</span>'
    note = it.get("note") or ""
    return (
        f'<tr class="{cls}"><td class="id">{_e(it.get("id"))}</td>'
        f'<td class="part">{_e(it.get("part"))}</td>'
        f'<td class="req"><div>{_e(it.get("requirement"))}</div>'
        f'<div class="note">{"<b>Note:</b> " + _e(note) if note else "<i>no note</i>"}</div>'
        f'{_evidence_html(it.get("evidence"))}</td>'
        f'<td class="pts"><div class="ptsline"><span class="num"><span class="got">{_pts(got)}</span> / {_pts(pts)}'
        f'</span><span class="pill"><span class="ic" aria-hidden="true">{icon}</span>{label}</span></div>'
        f'<div class="bar" title="score {_fmt(score, 2)}, {_pts(got)} of {_pts(pts)} points">'
        f'<i style="width:{100 * frac:.1f}%"></i></div>'
        f'<div class="muted num" style="font-size:12px;margin-top:4px">score {_fmt(score, 2)}</div></td>'
        f'<td class="mod">{mods_html}</td></tr>')


def _rubric_html(score: dict) -> str:
    items = score.get("items") or []
    by = score.get("by_category") or {}
    blocks = []
    seen = set()
    cats = list(CATEGORIES) + [(c, c.title()) for c in sorted({it.get("category") for it in items} -
                                                                 {k for k, _ in CATEGORIES}) if c]
    for key, label in cats:
        rows = [it for it in items if it.get("category") == key]
        if not rows:
            continue
        seen.update(id(r) for r in rows)
        c = by.get(key) or {"points": sum(float(r.get("points") or 0) for r in rows),
                            "max": sum(float(r.get("pts") or 0) for r in rows)}
        p, m = float(c.get("points") or 0), float(c.get("max") or 0)
        blocks.append(
            f'<div class="cat"><div class="cat-head"><h3>{label}</h3>'
            f'<span class="pts num">{_pts(p)} <span class="muted" style="font-weight:500">/ {_pts(m)}</span></span>'
            f'<div class="meter"><i style="width:{(100 * p / m) if m else 0:.1f}%"></i></div></div>'
            f'<div class="scroll"><table class="rubric"><thead><tr><th>ID</th><th>Part</th>'
            f'<th>Requirement · note · evidence</th><th>Points</th><th>Gate / multiplier</th></tr></thead>'
            f'<tbody>{"".join(_item_row(r) for r in rows)}</tbody></table></div></div>')
    legend = ('<div class="legend"><span class="pill st-good"><span class="ic">✓</span>≥ 80% of points</span>'
              '<span class="pill st-warn"><span class="ic">◐</span>20–80%</span>'
              '<span class="pill st-bad"><span class="ic">✕</span>&lt; 20%</span>'
              '<span class="pill st-off"><span class="ic">⊘</span>gate not met</span>'
              '<span>Points = pts × score × multiplier (0 when gated).</span></div>')
    total, mx = score.get("total"), score.get("max", 100)
    return (f'<section><h2>Rubric <span class="muted num" style="font-weight:500">· {_pts(total)} / {_pts(mx)}'
            f'</span></h2>{legend}{"".join(blocks) or "<div class=empty>No items.</div>"}</section>')


def _events_html(score: dict, log_meta: dict | None) -> str:
    events = score.get("events") or []
    if not events:
        return ""
    lg = score.get("log") or {}
    hz = float((log_meta or {}).get("control_hz") or 60)
    dur = lg.get("duration_s")
    if dur is None and lg.get("n_frames"):
        dur = lg["n_frames"] / hz
    times = [e.get("t") if e.get("t") is not None else (e["frame"] / hz if e.get("frame") is not None else None)
             for e in events]
    det = [t for t in times if t is not None]
    dur = float(dur) if dur else (max(det) * 1.05 if det else 1.0)
    dur = max(dur, 1e-6)
    pend = lg.get("policy_end_frame")

    def x(t):
        return 100.0 * max(0.0, min(1.0, float(t) / dur))

    marks = []
    if det:
        marks.append(f'<div class="span" style="left:{x(min(det)):.2f}%;width:{x(max(det)) - x(min(det)):.2f}%"></div>')
    if pend is not None:
        tp = pend / hz
        side = " right" if x(tp) > 70 else ""
        marks.append(f'<div class="mark{side}" style="left:{x(tp):.2f}%"><span>policy end {tp:.1f} s</span></div>')
    k = 0
    for e, t in sorted(zip(events, times), key=lambda z: (z[1] is None, z[1] or 0)):
        if t is None:
            continue
        side = "up" if k % 2 == 0 else "dn"
        k += 1
        marks.append(f'<div class="ev {side}" style="left:{x(t):.2f}%" title="{_e(e.get("id"))} {_e(e.get("name"))}'
                     f' at {t:.2f} s (frame {_e(e.get("frame"))})"><span>{_e(e.get("id"))}</span><i></i></div>')
    step = next(s for s in (1, 2, 5, 10, 15, 20, 30, 60, 120, 300, 600, 1e9) if dur / s <= 8)
    ticks = "".join(f'<span style="left:{x(s):.2f}%">{int(s)} s</span>'
                    for s in [i * step for i in range(int(dur // step) + 1)])
    grid = []
    for e, t in zip(events, times):
        miss = t is None
        grid.append(f'<div class="evitem{" miss" if miss else ""}"><span class="dot" aria-hidden="true"></span>'
                    f'<span class="eid">{_e(e.get("id"))}</span><span>{_e(e.get("name"))}</span>'
                    f'<span class="t">{"not detected" if miss else f"{t:.2f} s"}</span></div>')
    return (f'<section><h2>Events <span class="muted num" style="font-weight:500">· {len(det)} of {len(events)} '
            f'detected</span></h2><div class="card"><div class="track" role="img" aria-label="Event timeline">'
            f'<div class="axis"></div>{"".join(marks)}</div><div class="ticks">{ticks}</div>'
            f'<div class="evgrid">{"".join(grid)}</div></div></section>')


def _attempt_html(run_dir: Path, out_dir: Path) -> str:
    vids = sorted(run_dir.glob("video_*.mp4"))
    order = ["video_cam_front", "video_cam_side", "video_cam_hands", "video_cam_top"]
    vids.sort(key=lambda p: (order.index(p.stem) if p.stem in order else len(order), p.stem))
    keys = sorted(run_dir.glob("keyframes*.png")) + sorted(run_dir.glob("keyframes*.jpg")) + \
        sorted((run_dir / "keyframes").glob("*.png") if (run_dir / "keyframes").is_dir() else [])
    if not vids and not keys:
        return ('<section><h2>The attempt</h2><div class="empty">No video (<code>video_&lt;camera&gt;.mp4</code>) '
                'or keyframes in this run directory.</div></section>')
    parts = []
    if vids:
        cells = []
        for i, v in enumerate(vids):
            rel = os.path.relpath(v, out_dir).replace(os.sep, "/")
            cam = v.stem.removeprefix("video_")
            cells.append(f'<figure class="{"main" if i == 0 else ""}"><video controls preload="metadata" muted '
                         f'playsinline src="{_e(rel)}"></video><figcaption>{_e(cam)} · '
                         f'<a href="{_e(rel)}">{_e(v.name)}</a></figcaption></figure>')
        parts.append(f'<div class="videos">{"".join(cells)}</div>')
    for k in keys:
        parts.append(f'<figure style="margin-top:12px"><img loading="lazy" alt="Keyframes {_e(k.stem)}" '
                     f'src="{_image_data_uri(k, max_width=2000)}"><figcaption>{_e(k.name)}</figcaption></figure>')
    return f'<section><h2>The attempt</h2>{"".join(parts)}</section>'


def _footer_html(run_dir: Path, out_dir: Path, score: dict, agent: dict | None, log_meta: dict | None) -> str:
    a = agent or {}
    lm = log_meta or {}
    lg = score.get("log") or {}
    tok = a.get("tokens") or {}
    rows: list[tuple[str, str]] = []

    def add(k, v):
        if v not in (None, "", "—"):
            rows.append((k, v))

    add("Model", _e(a.get("model")))
    add("Run", _e(a.get("run_id")))
    if a.get("cost_usd") is not None:
        add("Cost", f"${float(a['cost_usd']):.2f}")
    if tok:
        inp = sum(int(tok.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens",
                                                   "cache_creation_input_tokens"))
        add("Tokens in / out", f"{inp:,} / {int(tok.get('output_tokens') or 0):,}")
        if tok.get("cache_read_input_tokens"):
            add("Cache reads", f"{int(tok['cache_read_input_tokens']):,}")
    add("Turns", _e(a.get("num_turns")))
    if a.get("wall_time_s") is not None:
        w = float(a["wall_time_s"])
        add("Agent wall time", f"{int(w // 60)} min {int(w % 60)} s")
    if a.get("budget_min") is not None:
        add("Time budget", f"{_fmt(a['budget_min'], 1)} min")
    subs = a.get("subagents") or []
    if a:
        n_sub = sum(1 for s in subs if s.get("allowed", True))
        cap = a.get("max_subagents")
        add("Subagents", f"{n_sub} launched" + (f" / {cap} allowed" if cap is not None else ""))
    add("Stop reason", _e(a.get("stop_reason")))
    add("Rubric shown", "yes" if a.get("show_rubric") else ("no" if a else None))
    add("Episode", f"{_fmt(lg.get('duration_s'), 1)} s · {lg.get('n_frames', '—')} frames" if lg else None)
    if lm.get("realtime_factor") is not None:
        add("Sim real-time factor", f"{float(lm['realtime_factor']):.2f}×")
    if lm.get("wall_time_s") is not None:
        add("Sim wall time", f"{float(lm['wall_time_s']):.0f} s")
    sub = lm.get("subject") or (score.get("subject"))
    if isinstance(sub, dict):
        add("Subject", _e("/".join(str(sub.get(k, "")) for k in ("set", "version", "id"))))
    if (run_dir / "policy.py").exists():
        rel = os.path.relpath(run_dir / "policy.py", out_dir).replace(os.sep, "/")
        add("Submission", f'<a href="{_e(rel)}">policy.py</a>')
    audit = (a.get("evaluation") or {}).get("audit")
    if audit is not None:
        add("Submission audit", "no flags" if not audit else
            f'<details><summary>{len(audit)} flag{"s" if len(audit) != 1 else ""} for review</summary>'
            f'<pre class="ev">{_e(chr(10).join(audit))}</pre></details>')
    add("Report built", datetime.now().strftime("%Y-%m-%d %H:%M"))
    dl = "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in rows)
    sub_html = ""
    if subs:
        lis = "".join(
            f'<li><span class="mono">{_e(s.get("subagent_type") or s.get("agent"))}</span> '
            f'({_e(s.get("model") or "?")}){"" if s.get("allowed", True) else " — <b>denied</b>: " + _e(s.get("reason"))}'
            f' — {_e((s.get("description") or "")[:120])}</li>' for s in subs)
        sub_html = f'<ul class="subagents">{lis}</ul>'
    return (f'<footer><h2>Run metadata</h2><div class="card"><dl class="meta">{dl}</dl>{sub_html}</div>'
            f'<p class="muted" style="font-size:12.5px;margin-top:10px">hoigenbench · scored on the simulation log only '
            f'(CONTRACT.md §8). Video files are linked by relative path next to this page.</p></footer>')


def render_report_html(run_dir: str | Path, out_dir: str | Path | None = None) -> str:
    """The report page for `run_dir` as an HTML string (asset links relative to `out_dir`, default run_dir)."""
    run_dir = Path(run_dir).resolve()
    out_dir = Path(out_dir).resolve() if out_dir else run_dir
    score = _read_json(run_dir / "score.json")
    if score is None:
        raise FileNotFoundError(f"{run_dir}/score.json is missing or unreadable")
    agent = _read_json(run_dir / "agent_meta.json")
    log_meta = _read_json(run_dir / "log_meta.json")
    task_id = score.get("task") or run_dir.name
    text = ""
    if (run_dir / "text.md").exists():
        text = (run_dir / "text.md").read_text()
    else:
        try:
            from ..tasks import load_task
            text = load_task(task_id).text
        except Exception:
            text = ""
    title = score.get("title") or task_id
    chips = [f'<span class="chip">task <b class="mono">{_e(task_id)}</b></span>']
    if agent and agent.get("model"):
        chips.append(f'<span class="chip">model <b>{_e(agent["model"])}</b></span>')
    if agent and agent.get("started_at"):
        chips.append(f'<span class="chip">{_e(str(agent["started_at"])[:16].replace("T", " "))}</span>')
    head = (f'<header class="top"><div><div class="kicker">hoigenbench · HOI motion generation</div>'
            f'<h1>{_e(title)}</h1><div class="sub">Rubric evaluation of one attempt, scored on the simulation log.'
            f'</div></div><div class="chips">{"".join(chips)}</div></header>')
    body = (head + _summary_html(score, agent, log_meta) + _scene_html(run_dir, out_dir, text) +
            _rubric_html(score) + _events_html(score, log_meta) + _attempt_html(run_dir, out_dir) +
            _footer_html(run_dir, out_dir, score, agent, log_meta))
    return _page(_short_title(task_id), body)


def build_report(run_dir: str | Path, out: str | Path | None = None) -> Path:
    """Write the self-contained report for a scored run directory; returns its path (default run_dir/report.html)."""
    run_dir = Path(run_dir)
    out = Path(out) if out else run_dir / "report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report_html(run_dir, out.parent), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------------------------------------------
def _collect_runs(results_root: Path) -> dict[str, list[Path]]:
    by_task: dict[str, list[Path]] = {}
    for sp in sorted(results_root.rglob("score.json")):
        if "workspace" in sp.parts:
            continue
        s = _read_json(sp)
        if not s:
            continue
        by_task.setdefault(s.get("task") or sp.parent.name, []).append(sp.parent)
    return by_task


def build_benchmark_report(results_root: str | Path, out: str | Path | None = None) -> Path:
    """Summary over every scored run under `results_root` (latest run per task). The benchmark score is the mean of
    the task totals. Implemented catalog tasks without a result are listed. Returns the page's path
    (default results_root/benchmark.html)."""
    root = Path(results_root).resolve()
    out = Path(out) if out else root / "benchmark.html"
    out_dir = out.parent.resolve()
    by_task = _collect_runs(root)
    rows, totals = [], []
    for task_id in sorted(by_task):
        runs = sorted(by_task[task_id], key=lambda d: (d / "score.json").stat().st_mtime)
        d = runs[-1]
        s = _read_json(d / "score.json") or {}
        a = _read_json(d / "agent_meta.json") or {}
        total, mx = float(s.get("total") or 0), float(s.get("max") or 100)
        totals.append(100.0 * total / mx if mx else 0.0)
        by = s.get("by_category") or {}
        cats = "".join(f'<td class="n">{_pts((by.get(k) or {}).get("points"))}'
                       f'<span class="muted"> / {_pts((by.get(k) or {}).get("max"))}</span></td>' for k, _ in CATEGORIES)
        rep = d / "report.html"
        link = (f'<a href="{_e(os.path.relpath(rep, out_dir).replace(os.sep, "/"))}">report</a>' if rep.exists()
                else '<span class="muted">—</span>')
        frac = total / mx if mx else 0
        cls = "st-good" if frac >= 0.8 else "st-warn" if frac >= 0.2 else "st-bad"
        rows.append(
            f'<tr class="{cls}"><td class="id">{_e(task_id)}{"<div class=muted style=font-size:11.5px>" + str(len(runs)) + " runs, latest shown</div>" if len(runs) > 1 else ""}</td><td class="title">{_e(s.get("title") or "")}</td>'
            f'<td class="total"><div class="ptsline"><span class="num"><span class="got">{_pts(total)}</span>'
            f' / {_pts(mx)}</span></div><div class="bar"><i style="width:{100 * frac:.1f}%"></i></div></td>'
            f'{cats}<td class="n">{_fmt(s.get("progress"), 2)}</td><td class="model">{_e(a.get("model") or "—")}</td>'
            f'<td class="n">{"$%.2f" % a["cost_usd"] if a.get("cost_usd") is not None else "—"}</td>'
            f'<td>{link}</td></tr>')
    missing = []
    n_target = None
    try:
        from ..tasks import catalog
        cat = catalog()
        n_target = cat.get("target_count")
        missing = [sc["id"] for sc in cat.get("scenarios", []) if sc.get("status") == "implemented"
                   and sc["id"] not in by_task]
    except Exception:
        pass
    mean = sum(totals) / len(totals) if totals else 0.0
    models = sorted({(_read_json(d[-1] / "agent_meta.json") or {}).get("model") for d in by_task.values()} - {None})
    hero = (f'<div class="summary" style="grid-template-columns:minmax(220px,1.2fr) repeat(3,minmax(150px,1fr))">'
            f'<div class="tile hero"><div class="label">Benchmark score (mean of task totals)</div>'
            f'<div class="value">{mean:.1f}<small> / 100</small></div><div class="meter"><i style="width:{mean:.1f}%">'
            f'</i></div><div class="foot">{len(totals)} task{"s" if len(totals) != 1 else ""} scored</div></div>'
            f'<div class="tile"><div class="label">Tasks scored</div><div class="value">{len(totals)}'
            f'<small> / {n_target or "—"}</small></div><div class="foot">target scenario count</div></div>'
            f'<div class="tile"><div class="label">Implemented, not scored</div><div class="value">{len(missing)}</div>'
            f'<div class="foot">{_e(", ".join(missing)) or "none"}</div></div>'
            f'<div class="tile"><div class="label">Models</div><div class="value" style="font-size:18px">'
            f'{_e(", ".join(models)) or "—"}</div></div></div>')
    table = ('<section><h2>Tasks</h2><div class="scroll"><table class="bench"><thead><tr><th>Task</th><th>Title</th>'
             '<th>Total</th><th class="n">Motion</th><th class="n">Contact</th><th class="n">Manip.</th>'
             '<th class="n">Progress</th><th>Model</th><th class="n">Cost</th><th>Report</th>'
             f'</tr></thead><tbody>{"".join(rows) or "<tr><td colspan=10 class=muted>No scored runs.</td></tr>"}'
             '</tbody></table></div><p class="muted" style="font-size:12.5px">Latest run per task; totals are out of '
             '100. The benchmark score is the unweighted mean over scored tasks.</p></section>')
    head = (f'<header class="top"><div><div class="kicker">hoigenbench</div><h1>Benchmark summary</h1>'
            f'<div class="sub">{_e(str(root))}</div></div></header>')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_page("HOI benchmark summary", head + f'<section style="margin-top:20px">{hero}</section>' + table),
                   encoding="utf-8")
    return out
