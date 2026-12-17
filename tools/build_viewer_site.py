"""Assemble the publishable replay + evidence site: results/body_v3/site/ (index.html, data/, evidence.json, evidence/).

    .venv/bin/python tools/build_viewer_site.py --cup-variants v3p_ns10_wrap,v3p_ns10_wrap_gskl:0,10 \
        --cup-before-variants v3p_ns10_wrap_shoulder [--budget-mb 45] [--fps 20]
    (a variant may carry ":seed,seed" to publish only those seeds' bundles; every seed is summarised either way)

Two subjects, labelled on the page (variant picker, side-by-side labels, evidence rows):
  * "SMPL-X neutral, body v3" (the body chosen on 2026-11-13; stock SMPL-X v1.1 neutral at betas 0):
      results/body_v3/smplx/viewer2/data/<variant>/     body checks re-recorded on the current tree (python -m
                                                        hoigenbench.viz.replay --subject smplx/v1_1/neutral --preset v3
                                                        --out .../smplx_v3); falls back to viewer/data
      results/body_v3/smplx/grasp3/viewer/<variant>/    cup-of-water runs on the current tree (thumb on the body of the
                                                        glass; seeds 0-5 = the controller's tuning seeds, 10-15 =
                                                        held out), only the variants named by --cup-variants;
                                                        --cup-before-variants come from grasp2 (earlier physics)
  * "SOMA-X c000, body v2" (and "..., body v3" with --c000-v3): the earlier subject, kept as the "before" comparison:
      results/body_v3/viewer/data/{v2,v3}/, results/body_v3/cup/viewer/{v2_ns10,v3p_ns10}/ (seed 0)
Site variant keys: smplx_<variant> / c000_<variant>; index.json gives each a label, its subject, and "compare".

Evidence (evidence.json version 5; page version 4): an argument first, then the detail cards. "questions": Q1 "Is the body
realistic?" and Q2 "Will contacts be modelled accurately?", each a list of claim rows: our number on SMPL-X neutral,
the reference band, the source file(s), a verdict (ok / warn / fail / gap = not validated / info = reported only, no
applicable reference / pending), a kind (calibrated / validated / derived / descriptive: KINDS), the references with
their verified level from results/body_v3/references.json (exact / close / secondary / unverified; a reference not in
that file is shown as unverified), apples-to-oranges flags (FLAGS), the c000 or "before" number where it helps, replay
links. "closing": the known gaps (each with its number and source: the design notes + the evidence corrections), what is not
modelled, and what is not measured yet. "sections": detail cards (functional suite, colliders, limits, dynamics,
strength, fingertip contact, body skin, self-contact, seat, cup, c000 regression). Inputs: results/body_v3/smplx/
{anthropometry.json, seat_load.json, w5/, dynamics/ (incl. imp4*/), strength/, contact2/, contact3/, skin/, impacts/,
colliders2/, wrist_selfcol/, functional/evidence_functional.json, grasp3/summary.json, integration/}. Provenance: every
result file the page reads is listed in the "provenance" card with its write time, the simulator-source hash it
records (if any) and the default-physics changes made after it (SIM_TIMELINE); rows cite their files with the time.

Licence: SMPL-X may not be redistributed, nor meshes derived from it, and this site may be shared. SMPL-X bundles are
primitives only (hoigenbench.viz.replay: human mesh geoms redacted at recording; the convex trunk pieces are drawn as
display-proxy ellipsoids, labelled on the page), no geometry_*.json (skin, hulls) is copied, and the finished site is
scanned with hoigenbench.viz.replay.check_no_mesh: the build fails if any SMPL-X human mesh or skin payload is found.
Rendered images (PNG -> JPEG) are allowed.

Budget: the artifact host takes <= 64 MB per publish and <= 15 MB per file. If the site (as published: .bin blocks as
gzip + base64 text) is over --budget-mb (default 45), the largest bundles are re-written at a lower frame rate (every
k-th frame) until it fits; --fps forces a frame rate for every bundle.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results" / "body_v3"
SMPLX = RES / "smplx"
PAGE = ROOT / "hoigenbench" / "viz" / "viewer" / "index.html"
MAX_FILE = 15e6
SMPLX_NAME, C000_NAME = "SMPL-X neutral", "SOMA-X c000"
C000_CUP_DEFAULT = ("v2_ns10",)          # c000 body v2 (the "before"); its "v3p" runs predate today's preset v3


def _load(p: Path):
    try:
        js = json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None
    _register(Path(p), js)
    return js


# ---- provenance -----------------------------------------------------------------------------------------------------
# Changes to the simulator (hoigenbench/sim/**) on 2026-11-13 after the morning's body, in order: (time, files, what,
# whether it changes the default physics a policy gets). A result file written before an entry that changes the default
# is measured on earlier physics for that change; the provenance card says which.
SIM_TIMELINE = [
    ("2026-11-13T16:49", "sim/hand.py", "hand v3's thumb (GEOMETRY_VERSION 6) in preset v3", True),
    ("2026-11-13T17:29", "sim/joint_dynamics.py", "dynamics v3 final (neck / head armature floor)", True),
    ("2026-11-13T18:55", "sim/contact_model.py", "LIGHT_TIPS option added (off; pad parameters identical with it off)",
     False),
    ("2026-11-13T19:35", "sim/objects/{cup,bottle,_geom}.py", "smooth walls and bottle neck v2 (options; on in "
     "drink_water's task.yaml from 19:40, so drink_water scenes only; the validation glass keeps its box-ring wall)",
     False),
    ("2026-11-13T20:53", "sim/{servo,joint_dynamics,body,env,scene}.py", "impedance v4 and the v4-fix (option, off; "
     "preset v3 bit-identical: 460 step / track numbers re-run, 0 differ)", False),
    ("2026-11-13T21:13", "sim/colliders.py", "FOREARM_WRIST_CLEAR on: the forearm's two distal capsules end at the "
     "wrist plane (default)", True),
]
PROV: dict[str, dict] = {}
_HASH_NOW: list = []


def sim_hash_now() -> str:
    if not _HASH_NOW:
        from hoigenbench.validation.functional import source_hash
        _HASH_NOW.append(source_hash())
    return _HASH_NOW[0]


def _recorded_hash(js) -> str | None:
    """The simulator-source hash a result file records, if any (functional meta, cup / strength / hold provenance)."""
    if not isinstance(js, dict):
        return None
    for path in (("provenance", "sim_source"), ("sim_source",), ("meta", "sim_source")):
        x = js
        for k in path:
            x = x.get(k) if isinstance(x, dict) else None
        if isinstance(x, str):
            return x
    m = js.get("meta")
    if isinstance(m, dict):
        hs = {v.get("sim_source") for v in m.values() if isinstance(v, dict) and v.get("sim_source")}
        if hs:
            return ",".join(sorted(hs))
    return None


def _register(p: Path, js) -> None:
    try:
        r = rel(p)
    except Exception:
        return
    if not r.startswith("results/") or r in PROV:
        return
    try:
        mt = dt.datetime.fromtimestamp(Path(p).stat().st_mtime)
    except OSError:
        return
    PROV[r] = {"file": r, "written": mt.isoformat(timespec="minutes"), "sim_source": _recorded_hash(js)}


PROV_NOTES = {   # files whose status the timeline alone would misstate (prefix match)
    "results/body_v3/references.json": "reference list (no simulation)",
    "results/body_v3/smplx/anthropometry.json": "skin geometry and the mass model only (no simulation step)",
    "results/body_v3/smplx/wrist_selfcol/": "measures the 21:13 change itself, with the flag off (base) and on "
                                            "(wrist_clear)",
    "results/body_v3/smplx/strength/smplx_v1_1_neutral_before_": "the 14:58 record, kept for comparison",
    "results/body_v3/smplx/grasp2/": "the cup runs before the wrist flip, kept for comparison",
    "results/body_v3/smplx/dynamics/imp4": "impedance v4 (an option, off); measured before the wrist flip",
    "results/body_v3/regression/": "c000 history (drink_water v1), not this body",
    "results/body_v3/w2/": "c000 (the comparison column)", "results/body_v3/w5/": "c000 (the comparison column)",
    "results/body_v3/viewer/": "c000 bundles (the comparison replays)", "results/body_v3/cup/": "c000 bundles",
}


def provenance_rows() -> list[list]:
    """[file, written, sim hash recorded, status, default-physics changes made after it] for every result file read."""
    now = sim_hash_now()
    out = []
    for r, e in sorted(PROV.items()):
        later = [f"{t[11:16]} {w}" for t, _, w, dflt in SIM_TIMELINE if dflt and t > e["written"]]
        h = e["sim_source"]
        note = next((v for k, v in PROV_NOTES.items() if r.startswith(k)), None)
        if h and now in h.split(","):
            st = "current simulator sources"
        elif note:
            st = note
        elif later:
            st = "before a default-physics change"
        else:
            st = "after the last default-physics change" + ("" if h else " (no hash recorded)")
        out.append([r, e["written"].replace("T", " "), h or "not recorded", st, "; ".join(later) or "-"])
    return out


def dated(p) -> str:
    """'results/... (written HH:MM)' for a row's source."""
    r = rel(p)
    try:
        t = dt.datetime.fromtimestamp(Path(ROOT / r).stat().st_mtime).strftime("%m-%d %H:%M")
    except OSError:
        return r
    return f"{r} (written {t})"


def body_name(body: dict | None) -> str:
    """"v3" / "v2" when a body dict matches a preset (hoigenbench.sim.body.BODY_PRESETS), else its key=value list."""
    from hoigenbench.sim.body import BODY_PRESETS
    b = {k: v for k, v in (body or {}).items() if k in ("hand", "pads", "colliders", "contact", "selfcol", "limits",
                                                         "dynamics")}
    for name, pre in BODY_PRESETS.items():
        # a key the recorded body does not carry (bundles from before it existed, e.g. dynamics) is not compared
        if b and all(b.get(k) == v for k, v in pre.items() if k in b or k != "dynamics"):
            return name
    return ", ".join(f"{k} {v}" for k, v in b.items()) or "?"


CUP_DIR_LABELS = {
    "v3p_ns10_wrap": "body v3, cup wrap: thumb on the body of the glass, unregulated grip",
    "v3p_ns10_wrap_gskl": "body v3, cup wrap with the grip regulator (hoigenbench/skills/grip.py)",
    "v3p_ns10_wrap_shoulder": "body v3, thumb-near-rim wrap: the earlier pose (before; earlier physics)",
    "v3p_ns10_wrap_gtrk": "body v3, thumb-near-rim wrap with the grip regulator (before)",
}


def cup_label(subject_name: str, d: str) -> str:
    if d in CUP_DIR_LABELS:
        return f"{subject_name}, {CUP_DIR_LABELS[d]}"
    """'<subject>, body v3, noslip 10[, grip regulator]' from a cup run directory name (v2_ns10, v3p_ns0_greg, ...)."""
    m = re.fullmatch(r"(?:smplx_)?(v\d)(p|-pre)?_ns(\d+)(_greg|_geff)?", d)
    if not m:
        return f"{subject_name}, {d}"
    body = {"p": "v3", "-pre": "v3 (pre)"}.get(m.group(2) or "", m.group(1))
    reg = {"_greg": ", grip regulator", "_geff": ", grip regulator (effort)"}.get(m.group(4) or "", "")
    return f"{subject_name}, body {body}, noslip {m.group(3)}" + reg


def pct(x) -> float:
    return round(100.0 * float(x), 1)


# ==================================================================================================================
# bundles
# ==================================================================================================================
def decimate(src: Path, dst: Path, k: int) -> None:
    """Copy a bundle keeping every k-th frame (poses, contacts, pen records, traces, particles)."""
    meta = json.loads((src / "bundle.json").read_text())
    f = np.frombuffer((src / "frames.bin").read_bytes(), "<f4")
    T, blk = meta["n_frames"], meta["frames"]["blocks"]
    sel = np.arange(0, T, k)
    B = blk["poses"]["shape"][1]
    poses = f[: T * B * 7].reshape(T, B, 7)[sel]

    def rows(name, idx_name, stride):
        idx = f[blk[idx_name]["offset"]: blk[idx_name]["offset"] + T + 1].astype(np.int64)
        R = f[blk[name]["offset"]: blk[name]["offset"] + blk[name]["count"] * stride].reshape(-1, stride)
        out, ix = [], [0]
        for i in sel:
            out.append(R[idx[i]: idx[i + 1]])
            ix.append(ix[-1] + idx[i + 1] - idx[i])
        return (np.concatenate(out) if out else np.zeros((0, stride), np.float32)), np.asarray(ix, np.float32)

    C, ci = rows("contacts", "contact_index", blk["contacts"]["stride"])
    P, pi = rows("pen", "pen_index", blk["pen"]["stride"])
    parts, off, nb = [], 0, {}
    for key, arr, extra in (("poses", poses.reshape(-1), {"shape": [len(sel), B, 7], "fields": blk["poses"]["fields"]}),
                            ("contact_index", ci, {"length": len(sel) + 1}),
                            ("contacts", C.reshape(-1), {"count": len(C), "stride": blk["contacts"]["stride"],
                                                         "fields": blk["contacts"]["fields"]}),
                            ("pen_index", pi, {"length": len(sel) + 1}),
                            ("pen", P.reshape(-1), {"count": len(P), "stride": blk["pen"]["stride"],
                                                    "fields": blk["pen"]["fields"]})):
        nb[key] = {"offset": off, **extra}
        parts.append(np.asarray(arr, np.float32))
        off += int(np.asarray(arr).size)
    frames = np.concatenate(parts).astype("<f4")
    tr = meta["traces"]
    for key, v in list(tr.items()):
        if isinstance(v, list) and len(v) == T:
            tr[key] = [v[i] for i in sel]
    tr["extra"] = {k_: [v[i] for i in sel] for k_, v in tr.get("extra", {}).items()}
    for j in tr.get("joints", []):
        j["deg"] = [j["deg"][i] for i in sel]
    meta["fps"] = meta["fps"] / k
    meta["n_frames"] = int(len(sel))
    meta["frames"]["blocks"] = nb
    meta["frames"]["n_floats"] = int(frames.size)
    meta["decimated"] = {"every": k, "from_fps": meta["fps"] * k}
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "frames.bin").write_bytes(frames.tobytes())
    if "particles" in meta:
        p = meta["particles"]
        a = np.frombuffer((src / p["file"]).read_bytes(), "<i2").reshape(p["shape"])[sel]
        p["shape"] = list(a.shape)
        (dst / p["file"]).write_bytes(a.astype("<i2").tobytes())
    (dst / "bundle.json").write_text(json.dumps(meta, separators=(",", ":")))


def dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def _copy_bundle(src: Path, dst: Path, copied: list[Path]) -> bool:
    if not (src / "bundle.json").exists():
        return False
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("geometry_*.json"))
    copied.append(dst)
    return True


def _cup_dirs(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and any((q / "bundle.json").exists() for q in p.iterdir()
                                                                         if q.is_dir()))


def copy_bundles(site: Path, args, log: list[str]) -> tuple[dict, list[Path]]:
    """Copy every source bundle into site/data/<site variant>/<run>/ and build the page's index."""
    data = site / "data"
    variants: dict[str, dict] = {}
    copied: list[Path] = []
    order = None

    def body_checks(root: Path, prefix: str, subject_name: str, want: list[str] | None):
        nonlocal order
        idx = _load(root / "index.json") or {"variants": {}}
        order = order or idx.get("order")
        keys = []
        for v, info in idx["variants"].items():
            if want is not None and v not in want:
                continue
            key = v if v.startswith(prefix) else f"{prefix}{v}"
            entry = {"body": info.get("body", {}), "subject": info.get("subject"),
                     "label": f"{subject_name}, body {body_name(info.get('body'))}", "scenarios": {}}
            for n, e in info["scenarios"].items():
                if _copy_bundle(root / v / n, data / key / n, copied):
                    entry["scenarios"][n] = {**e, "group": e.get("group", "Body checks"), "path": f"{key}/{n}"}
            if entry["scenarios"]:
                variants[key] = entry
                keys.append(key)
        return keys

    def cups(root: Path, prefix: str, subject_name: str, dirs: list[str], all_seeds: bool):
        idx = _load(root / "index.json") or {"variants": {}}
        keys = []
        for dspec in dirs:
            d, _, sel = dspec.partition(":")
            seeds = {f"cup_of_water_s{x.strip()}" for x in sel.split(",") if x.strip()} if sel else None
            vdir = root / d
            info = idx["variants"].get(d) or {}
            scen = info.get("scenarios") or {p.name: {"name": p.name, "title": p.name, "group": "Cup of water"}
                                             for p in vdir.iterdir() if (p / "bundle.json").exists()}
            key = f"{prefix}{d}"
            entry = {"body": info.get("body", {}), "subject": info.get("subject"), "label": cup_label(subject_name, d),
                     "scenarios": {}}
            for n, e in sorted(scen.items(), key=lambda kv: int(re.sub(r"\D", "", kv[0]) or 0)):
                if seeds is not None and n not in seeds:
                    continue
                if seeds is None and not all_seeds and not n.endswith("_s0"):
                    continue
                if _copy_bundle(vdir / n, data / key / n, copied):
                    entry["scenarios"][n] = {**e, "group": "Cup of water", "path": f"{key}/{n}"}
                else:
                    log.append(f"cup of water: {root.relative_to(ROOT)}/{d}/{n} listed but has no bundle, skipped")
            if entry["scenarios"]:
                variants[key] = entry
                keys.append(key)
        return keys

    sx_body = body_checks(body_root(), "smplx_", SMPLX_NAME, None)
    if not sx_body:
        log.append(f"SMPL-X body checks not recorded yet under {rel(body_root())} (python -m hoigenbench.viz.replay "
                   f"--subject smplx/v1_1/neutral --preset v3 --out {rel(body_root())}/smplx_v3)")
    # the SMPL-X cup of water: grasp2 (thumb on the body of the glass), only the variants named by --cup-variants (the
    # final runs); the morning's results/body_v3/smplx/cup runs (thumb on the rim; older physics) are not used
    cup_root = Path(args.cup_root)
    sx_cup_dirs = [v for v in CUP_VARIANTS_RAW if (cup_root / v.split(":")[0]).exists()]
    sx_cup = cups(cup_root, "smplx_", SMPLX_NAME, sx_cup_dirs, not args.smplx_seed0)
    before_root = Path(args.cup_before_root)
    sx_before = [v.strip() for v in (args.cup_before_variants or "").split(",") if v.strip()
                 and (before_root / v.strip()).exists()]
    sx_cup += cups(before_root, "smplx_", SMPLX_NAME, sx_before, False)          # seed 0 only
    if not sx_cup:
        log.append(f"SMPL-X cup-of-water bundles: none selected (--cup-variants {args.cup_variants!r} under {rel(cup_root)})")
    c_body = body_checks(RES / "viewer" / "data", "c000_", C000_NAME, ["v2", "v3"] if args.c000_v3 else ["v2"])
    c_dirs = []
    for d in (v.strip() for v in args.c000_cup_variants.split(",") if v.strip()):
        if (RES / "cup" / "viewer" / d).exists():
            c_dirs.append(d)
        else:
            log.append(f"c000 cup variant {d} missing, skipped")
    c_cup = cups(RES / "cup" / "viewer", "c000_", C000_NAME, c_dirs, args.c000_all_seeds)
    # side by side: SMPL-X beside c000's body v2 (the "before"), c000 beside SMPL-X v3
    ns = lambda k: (re.search(r"_ns(\d+)", k) or [None, None])[1]
    for k in sx_body:
        variants[k]["compare"] = [c for c in c_body if c.endswith("_v2")] + c_body
    for k in sx_cup:
        same = [c for c in c_cup if ns(c) == ns(k)]
        variants[k]["compare"] = [c for c in same if "_v2" in c] + same + c_cup
    for k in c_body:
        variants[k]["compare"] = sx_body
    for k in c_cup:
        variants[k]["compare"] = [s for s in sx_cup if ns(s) == ns(k) and "greg" not in s and "geff" not in s] + sx_cup
    prefer = sx_body + sx_cup + c_body + c_cup
    idx = {"version": 2, "variants": {k: variants[k] for k in prefer}, "order": order, "prefer": prefer,
           "subjects": {"smplx": SMPLX_NAME + " (stock SMPL-X v1.1 neutral, betas 0): the body under validation",
                        "c000": C000_NAME + " (SOMA-X clinicians/v2/c000): the earlier subject, the 'before'"}}
    return idx, copied


def encoded_size(p: Path) -> int:
    """Bytes `p` (a file or a tree) will take once its .bin blocks are published as gzip + base64 text
    (encode_binaries): the budget is about what is uploaded."""
    import base64
    import gzip
    files = [p] if Path(p).is_file() else [f for f in Path(p).rglob("*") if f.is_file()]
    return sum(len(base64.b64encode(gzip.compress(f.read_bytes(), compresslevel=9, mtime=0))) if f.suffix == ".bin"
               else f.stat().st_size for f in files)


def fit_budget(copied: list[Path], budget: float, fps: float | None, log: list[str], site: Path) -> None:
    def resample(p: Path, k: int) -> None:
        tmp = p.with_name(p.name + ".tmp")
        decimate(p, tmp, k)
        shutil.rmtree(p)
        tmp.rename(p)

    if fps:
        for p in copied:
            m = json.loads((p / "bundle.json").read_text())
            k = max(1, int(round(m["fps"] / fps)))
            if k > 1:
                resample(p, k)
        log.append(f"every bundle resampled to ~{fps:g} fps")
    for _ in range(4):
        total = encoded_size(site)
        if total <= budget:
            break
        for p in sorted(copied, key=encoded_size, reverse=True)[:6]:
            resample(p, 2)
            log.append(f"over budget ({total / 1e6:.1f} MB as published): {p.relative_to(site)} halved in frame rate")
    for f in site.rglob("*.bin"):
        if f.stat().st_size > MAX_FILE:
            p = f.parent
            m = json.loads((p / "bundle.json").read_text())
            resample(p, int(np.ceil(f.stat().st_size / MAX_FILE)))
            log.append(f"{f.relative_to(site)} over 15 MB: resampled (was {m['fps']} fps)")


# ==================================================================================================================
# evidence helpers
# ==================================================================================================================
def src(label: str, path: str | None = None) -> dict:
    return {"label": label, **({"file": path} if path else {})}


def rel(p: Path) -> str:
    """A repo-relative path for the page (paths outside the repo, e.g. a test's tmp results tree, from results/ on)."""
    p = Path(p)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        parts = p.parts
        return str(Path(*parts[parts.index("results"):])) if "results" in parts else str(p)


def worst(*levels: str) -> str:
    order = ["ok", "warn", "fail"]
    return max((x for x in levels if x in order), key=order.index, default="")


def to_jpeg(png: Path, out: Path, max_kb: int = 150, width: int = 640) -> Path | None:
    if not png.exists():
        return None
    from PIL import Image
    out.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(png).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)))
    for q in (82, 72, 62, 52):
        im.save(out, "JPEG", quality=q, optimize=True)
        if out.stat().st_size <= max_kb * 1024:
            break
    return out


def _subject_entry(metrics: dict | None, prefix: str) -> dict | None:
    if not metrics:
        return None
    return next((v for k, v in metrics.get("subjects", {}).items() if k.startswith(prefix)), None)


def _fmt(v, nd: int = 1, unit: str = "") -> str:
    return "-" if v is None else f"{v:.{nd}f}{unit}"



# ==================================================================================================================
# references, kinds and the claim row
# ==================================================================================================================
# Every reference on the page comes from results/body_v3/references.json (the references verifier's entries, each
# with its verified level: exact / close / secondary / unverified). A reference that is not in that file is shown as "not in the verified list".
# Every claim row carries a kind:
KINDS = {
    "calibrated": "a model parameter was chosen so that this number matches the reference: agreement here is by "
                  "construction, not evidence",
    "validated": "compared with a human measurement that was not used to set the model",
    "derived": "the reference band is our own arithmetic on published numbers, or a placeholder where no measurement "
               "was found",
    "descriptive": "describes what the model does or how it is built (a design target, a construction fact, a physics "
                   "regression); no human comparison",
}
LEVELS = {
    "exact": "read in the source and equal to the stated value",
    "close": "within rounding or a stated approximation",
    "secondary": "read in a textbook, review or citing paper, not the source itself",
    "unverified": "source not reachable, or not in the verified list",
}
_REF_CACHE: dict = {}
SHORT = {
    "deleva_segment_lengths": "de Leva 1996, Table 4", "deleva_mass_fractions": "de Leva 1996, Table 4",
    "dempster_mass_fractions": "Dempster 1955 via Winter Table 4.1", "dempster_densities": "Dempster 1955 densities",
    "dumas2007_mass_fractions": "Dumas et al. 2007", "living_body_density_at_FRC": "Deurenberg 1991 / Quanjer 1993",
    "soucie2011_passive_rom": "Soucie et al. 2011", "gill2020_shoulder_er_at_side": "Gill et al. 2020",
    "fleisig2023_shoulder_rom_age": "Fleisig et al. 2023", "youdas1992_cervical_arom": "Youdas et al. 1992",
    "youdas2005_hamstring": "Youdas et al. 2005", "lutsky2014_mcp_laxity": "Lutsky et al. 2014",
    "cooney1981_thumb_cmc": "Cooney et al. 1981", "barakat2013_thumb_rom": "Barakat et al. 2013",
    "kapandji1986_opposition_score": "Kapandji 1986", "shimawaki2019_power_grasp_60mm": "Shimawaki et al. 2019",
    "silder2007_passive_moments": "Silder et al. 2007",
    "aaos1965_lower_limb": "AAOS 1965 handbook (via Roaas & Andersson 1982)",
    "harbo2012_isometric_torque": "Harbo et al. 2012 (isometric)", "anderson2007_normalised_torque": "Anderson et al. 2007",
    "holzbaur2007_young_adult_torque": "Holzbaur et al. 2007", "vidt2012_older_adult_torque": "Vidt et al. 2012",
    "askew1987_forearm_torque": "Askew et al. 1987", "vasavada2001_neck_torque": "Vasavada et al. 2001",
    "mcneill1980_trunk_torque": "McNeill et al. 1980", "mathiowetz1985_grip": "Mathiowetz et al. 1985 (grip)",
    "mathiowetz1985_pinch": "Mathiowetz et al. 1985 (pinch)",
    "wu2003_fingertip_force_displacement": "Wu et al. 2003", "dzidek2017_fingertip_compression": "Dzidek et al. 2017",
    "dubois2023_contact_area": "du Bois de Dunilac et al. 2023 (area)",
    "dubois2023_torsion": "du Bois de Dunilac et al. 2023 (torsion)", "seo_armstrong2009_friction": "Seo & Armstrong 2009",
    "buchholz1988_pinch_friction": "Buchholz et al. 1988", "andre2011_glass_friction": "Andre et al. 2011 via Adams 2013",
    "derler2012_skin_friction_review": "Derler & Gerhardt 2012",
    "pasumarty_occlusion_friction": "Pasumarty et al. via Adams 2013",
    "westling_johansson1984_surface_friction": "Westling & Johansson 1984 via Buchholz 1988",
    "grip_safety_margin": "Hiramatsu et al. 2015, citing Westling & Johansson 1984",
    "grip_load_ratio_measured": "Flanagan & Wing 1997; Ebner-Karestinos et al. 2016",
    "goodwin1998_grip_vs_torque": "Goodwin et al. 1998", "drummond1982_seated_load_split": "Drummond et al. 1982",
    "seated_ischial_tissue_healthy": "Al-Dirini et al. 2015 / 2017",
    "sonenblum_ischial_tissue_wheelchair_users": "Sonenblum et al. (wheelchair users)",
    "sitting_pelvis_rotation": "Endo et al. 2012", "remus2024_abdomen_indentation": "Remus et al. 2024",
    "palm_indentation_stiffness": "Perez-Gonzalez et al. 2013", "forearm_soft_tissue": "Onyebeke 2014; Wei 2017",
    "thigh_shin_tissue_thickness": "Agyapong-Badu 2014; Pejovic-Milic 2002", "heel_pad": "Hsu 1998; Wearing 2014",
    "finger_peak_velocity": "Li et al. 2023", "wrist_forearm_peak_velocity": "Schoenmarklin & Marras 1993",
    "other_peak_velocities": "Adamovich 1997; Ward 2010; Sci Rep 2023",
    "passive_joint_stiffness_damping": "Formica 2012; Gomi & Osu 1998; Lee 2014",
    "active_joint_stiffness": "Gomi & Osu 1998; Milner 1995; Franklin 2003; Lee 2014b",
    "krutky2013_endpoint_stiffness": "Krutky et al. 2013", "kwon2022_index_tapping": "Kwon et al. 2022",
    "fingertip_tap_force": "Rempel et al. 1994 (keyboard)",
}
# apples-to-oranges flags (references verifier): population or condition differs from what we compare
FLAGS = {
    "ansur": "ANSUR II is U.S. Army personnel (2010-2012), fitter and more male-typical than civilians; the neutral "
             "body is compared with the men's and women's ranges together",
    "deleva": "de Leva's subjects are physical-education students (Zatsiorsky's 100 men, 24 y, and 15 women, 19 y)",
    "dempster": "Dempster: 8 elderly male cadavers (the pelvis row is Plagenhoef's living subjects); the body's "
                "regional densities are Dempster's, so his fractions are not independent of the input",
    "harbo": "Harbo reports no isometric test angles ('neutral joint positions'); regressions explain 14-41 % of the "
             "variance",
    "andre": "Andre: 2 subjects (the driest and the wettest), model fits",
    "dzidek": "Dzidek: one subject",
    "shimawaki": "Shimawaki: 10 young men, CT; the thumb was not measured",
    "gill": "Gill: active ROM, right shoulder, medians",
    "drummond": "Drummond: 15 'normal patients' of a paediatric-orthopaedic group; seat, posture and age not in the "
                "abstract; the feet's share is the unassigned remainder (derived)",
    "sm93": "Schoenmarklin & Marras: maximal-effort full-range ceilings (39 industrial workers, 42 y), not typical "
            "speeds",
    "soucie": "Soucie: passive ROM by goniometer, single-plane; the model's ranges are Euler hinge boxes",
    "sonenblum": "Sonenblum's figures describe wheelchair users, not healthy adults",
    "remus": "Remus: 10 healthy men, supine / prone, 10 mm hemispherical indenter",
    "onyebeke": "Onyebeke: 16 adults mousing at a desk (forearm support force)",
    "endo": "Endo: change from standing to sitting on radiographs, 50 healthy adults",
    "krutky": "Krutky: 8 adults holding a 10 N force target, stochastic 3 mm perturbations below 5 Hz, wrist cast; a "
              "different condition from a large quasi-static push (the ramp-and-hold band is our arithmetic)",
    "kwon": "Kwon: index-thumb tapping as fast and large as possible, RMS of a gyro signal; the tip speed depends on "
            "the lever (this model's MCP-to-tip lever is 72 mm)",
    "grip": "the grip references are precision grips of small instrumented objects; no instrumented-cup study with "
            "forces was found",
}


def _refs_db() -> dict:
    if "db" not in _REF_CACHE:
        d = _load((RES / "references.json")) or {"entries": []}
        _REF_CACHE["db"] = {e["key"]: e for e in d.get("entries", [])}
    return _REF_CACHE["db"]


def R(key: str, what: str = "") -> dict:
    """A reference from results/body_v3/references.json, with its verified level."""
    e = _refs_db().get(key)
    if e is None:
        return {"cite": SHORT.get(key, key) + (f": {what}" if what else ""), "level": "unverified",
                "note": "not in results/body_v3/references.json"}
    short = SHORT.get(key) or ("ANSUR II (Gordon et al. 2014)" if key.startswith("ansur2") else e["citation"][:70])
    return {"key": key, "cite": short + (f": {what}" if what else ""), "level": e["verified"],
            "population": e.get("population", "")}


def U(cite: str, why: str = "not in the verified reference list") -> dict:
    """A reference that is not in results/body_v3/references.json (shown as unverified, with the reason)."""
    return {"cite": cite, "level": "unverified", "note": why}


PLACEHOLDER = U("placeholder band: no published measurement found", "no source [U]")
DESIGN = {"cite": "design target (no human data)", "level": "n/a"}

PENDING = "not measured yet"
VERDICTS = ("ok", "warn", "fail", "gap", "info", "pending")   # info: reported only (no reference)


def row(group: str, claim: str, measure: str, ours, reference: str, source: str, verdict: str, note: str = "",
        c000=None, replay: list | None = None, kind: str = "validated", refs: list | None = None,
        flags: list | None = None) -> dict:
    """One claim: our number on SMPL-X neutral, the reference band, its source file(s), a verdict, the kind of claim
    (KINDS) and its references with their verified level (R / U); apples-to-oranges flags where the population or the
    condition differs."""
    assert verdict in VERDICTS, verdict
    assert kind in KINDS, kind
    return {"group": group, "claim": claim, "measure": measure, "ours": ours if ours is not None else PENDING,
            "reference": reference, "source": source, "verdict": verdict, "kind": kind, "refs": refs or [],
            "flags": [FLAGS.get(f, f) for f in (flags or [])], "note": note,
            **({"c000": c000} if c000 not in (None, "") else {}), "replay": replay or []}


def replay_links(idx: dict, names: list[str], prefix: str = "smplx_") -> list[dict]:
    """Links to recorded runs (index.html hash routing: <run>--<variant>, '_' -> '-') of the SMPL-X variants."""
    out = []
    for v, info in idx.get("variants", {}).items():
        if not v.startswith(prefix):
            continue
        for n in names:
            if n in info.get("scenarios", {}):
                e = info["scenarios"][n]
                out.append({"label": e.get("title", n), "hash": f"{n}--{v}".replace("_", "-")})
    return out


def _n(x, nd=1, unit=""):
    return PENDING if x is None else f"{x:.{nd}f}{(' ' + unit) if unit else ''}"


# ==================================================================================================================
# the functional realism suite (hoigenbench.validation.functional -> results/body_v3/smplx/functional/
# evidence_functional.json, already in this page's row schema): kind and references per row, merged per measurement
# ==================================================================================================================
# rows held as pending while a question is open (shown with their number and the reason)
PENDING_IDS: dict = {}


def _func() -> dict | None:
    return _load((SMPLX / "functional" / "evidence_functional.json"))


def _func_meta(r: dict) -> tuple[str, list, list]:
    """(kind, refs, flags) of a functional row from its id (the suite's REFS carry the sources as text)."""
    i = r["id"]
    if i.startswith("support.tap.speed"):
        return "validated", [R("kwon2022_index_tapping")], ["kwon"]
    if i.startswith("support.tap"):
        return "descriptive", [DESIGN, JINDRICH, R("fingertip_tap_force", "keyboard taps 1.6-5.3 N at 0.3-0.7 m/s (a "
                                                                          "keyswitch, not a rigid plate)")], []
    design = r.get("ref_kind") == "design"
    if design or i.endswith((".overshoot", ".unresisted", ".consistency")) or ".scope." in i and "rest_depth" not in i \
            or i.startswith(("motion.start", "motion.free_pose", "motion.track")) or i.endswith("blocked") \
            or i.endswith("bottom_out"):
        return "descriptive", [DESIGN], []
    if i.startswith("motion.step."):
        j = i.split(".")[2]
        if i.endswith(".t90"):
            return "derived", [U("movement-time band derived from the peak speeds; no source for the time [U]")], []
        if j.startswith(("wrist", "pronation")):
            return "calibrated", [R("wrist_forearm_peak_velocity")], ["sm93"]
        if j.startswith("elbow"):
            return "calibrated", [R("other_peak_velocities", "Adamovich 1997, fast 60 deg elbow flexion")], []
        if j.startswith("neck"):
            return "calibrated", [R("other_peak_velocities", "Ward 2010, a lower bound, not maximal")], []
        if j.startswith("ankle_plantar"):
            return "calibrated", [R("other_peak_velocities", "Sci Rep 2023, maximal plantarflexion")], []
        if j.startswith(("index", "thumb")):
            return "calibrated", [R("finger_peak_velocity")] + ([PLACEHOLDER] if "thumb" in j else []), []
        return "derived", [PLACEHOLDER], []
    if i.startswith("motion.strength.knee_lift"):
        return "calibrated", [U("seated knee lift 110-120 deg: no normative source [U]")], []
    if i.startswith("motion.strength.arm_horizontal"):
        return "derived", [R("deleva_mass_fractions"), R("holzbaur2007_young_adult_torque"),
                           R("harbo2012_isometric_torque")], []
    if i.startswith("motion.strength.trunk_lean"):
        return "derived", [R("mcneill1980_trunk_torque")], []
    if i.startswith(("support.palm_on_table", "support.forearm_on_table")):
        return "validated", [R("forearm_soft_tissue", "Onyebeke 2014: palm 10.2 +- 5.1 N, forearm 20 +- 11 N")], \
            ["onyebeke"]
    if i.startswith(("support.hands_on_thighs", "support.elbow_on_table")):
        return "derived", [R("deleva_mass_fractions", "hand / forearm weight (our arithmetic)")], []
    if i.startswith("support.tap.speed"):
        return "validated", [R("kwon2022_index_tapping")], ["kwon"]
    if i.startswith("support.tap"):
        return "descriptive", [R("fingertip_tap_force", "keyboard taps 1.6-5.3 N at 0.3-0.7 m/s (Rempel 1994; a "
                                                        "keyswitch, not a rigid plate)")], []
    if i.startswith("support.drop") or i.startswith("seat.scope.cup_on_thigh"):
        if i.endswith("rest_depth") and ("palm" in i or "hand_back" in i):
            return "derived", [R("palm_indentation_stiffness")], []
        if i.endswith("rest_depth"):
            return "derived", [R("thigh_shin_tissue_thickness")], []
        return "descriptive", [U("no measured light-object drop on skin found [U]")], []
    if i.startswith("selfpen."):
        if i.endswith(".force"):
            return "descriptive", [U("no human reference for the force at this depth", "reported only")], []
        if i.endswith(".reach"):
            return "descriptive", [U("distance left to the IK skin target (the IK ignores collisions)")], []
        if ("forearm_across_belly" in i or "press_belly" in i) and i.endswith(("raw_overlap", "skin_depth")):
            # the arm-vs-trunk contact law IS Remus's force-depth curve: comparing the realised belly overlap with the
            # depth Remus predicts is a consistency check of the fitted law
            return "calibrated", [R("remus2024_abdomen_indentation")], ["remus"]
        return "derived", [PLACEHOLDER], []
    if i.startswith("seat.split_040"):
        return "calibrated", [R("drummond1982_seated_load_split")], ["drummond"]
    if i.startswith(("seat.split_044", "seat.split_036")):
        return "validated", [R("drummond1982_seated_load_split")], ["drummond"]
    if i.startswith("seat.lean"):
        return "derived", [U("direction expected from Drummond's posture series (not confirmed)")], []
    if i.startswith("seat.posture"):
        return "validated", [R("sitting_pelvis_rotation")], ["endo"]
    if i.startswith("contact.incline") and i.endswith(".mu"):
        return "calibrated", [R("andre2011_glass_friction"), R("derler2012_skin_friction_review"),
                              R("buchholz1988_pinch_friction")], ["andre"]
    if i.startswith("contact.pad.friction_"):
        F = float(i.split("_")[-1].rstrip("N"))
        if F <= 5:
            return "validated", [R("andre2011_glass_friction"), R("derler2012_skin_friction_review")], ["andre"]
        return "calibrated", [R("seo_armstrong2009_friction"), R("buchholz1988_pinch_friction")], []
    if i.startswith("contact.pad.compliance"):
        return "calibrated", [R("wu2003_fingertip_force_displacement")], []
    if i.startswith("contact.pad.torsion"):
        return "calibrated", [R("dubois2023_torsion")], []
    return ("validated" if r.get("verified") else "derived"), [PLACEHOLDER], []


def _num(txt) -> float | None:
    m = re.match(r"\s*(-?[\d.]+)", str(txt))
    return float(m.group(1)) if m else None


def _fv_ours(rid: str) -> str:
    r = _fget(rid)
    return r["ours"] if r else "-"


def _frow(r: dict, group: str | None = None, claim: str | None = None, ours: str | None = None,
          note_extra: str = "", verdict: str | None = None, idx: dict | None = None) -> dict:
    kind, refs, flags = _func_meta(r)
    v = verdict or r["verdict"]
    if v == "gap" and ("reported only" in r.get("reference", "") or "<= None" in r.get("reference", "")
                       or "secondary number" in r.get("source", "")):
        v = "info"
    if v not in VERDICTS:
        v = "gap"
    if r["id"] in PENDING_IDS:
        v, note_extra = "pending", "; ".join(x for x in (PENDING_IDS[r["id"]], note_extra) if x)
    c = r.get("c000")
    if r.get("c000_v2") not in (None, "", c, "n/a"):
        c = f"{c} (c000 body v2: {r['c000_v2']})" if c else None
    note = r.get("note", "")
    if r.get("ref_kind") == "design" and "design target" in note:
        note = note.replace("design target (no human data)", "").strip(" ;")
    note = "; ".join(x for x in (note, note_extra) if x)
    src_ = r.get("source", "")
    return row(group or r["group"], claim or r["claim"], r.get("measure", ""), ours if ours is not None else r["ours"],
               r.get("reference", ""), f"{src_}; {rel((SMPLX / "functional" / "evidence_functional.json"))} ({r['id']})", v, note=note, c000=c,
               replay=r.get("replay") or [], kind=kind, refs=refs, flags=flags)


def func_rows(prefixes: tuple, group: str | None = None, skip: tuple = ()) -> list[dict]:
    """Functional rows whose id starts with one of `prefixes`, one row each (merging done by the callers)."""
    f = _func()
    if not f:
        return []
    return [_frow(r, group) for r in f["rows"] if r["id"].startswith(prefixes) and not r["id"].startswith(skip)]


def _fget(rid: str) -> dict | None:
    f = _func() or {"rows": []}
    return next((r for r in f["rows"] if r["id"] == rid), None)


def func_step_rows(group: str) -> list[dict]:
    """Fast steps: one row per joint (peak speed against people), its movement time and overshoot folded into the
    note unless they are off, in which case they get their own row."""
    f = _func()
    if not f:
        return []
    out = []
    steps = [r for r in f["rows"] if r["id"].startswith("motion.step.") and r["id"].endswith(".peak_speed")]
    for r in steps:
        base = r["id"][: -len(".peak_speed")]
        t90, ov = _fget(base + ".t90"), _fget(base + ".overshoot")
        extra = []
        if t90:
            extra.append(f"time to 90 %: {t90['ours']} (band {t90['reference'].split(':')[0]}, {t90['verdict']}; "
                         f"band derived, no source for the time)")
        if ov:
            extra.append(f"overshoot {ov['ours']} ({ov['verdict']})")
        out.append(_frow(r, group, note_extra="; ".join(extra)))
        for x in (t90, ov):
            if x and x["verdict"] in ("warn", "fail"):
                out.append(_frow(x, group))
    return out


def func_track_rows(group: str) -> list[dict]:
    f = _func()
    if not f:
        return []
    out = []
    for r in f["rows"]:
        if r["id"].startswith("motion.track.") and not r["id"].endswith(".servo_only"):
            so = _fget(r["id"] + ".servo_only")
            ours = f"{r['ours']} with the feed-forward" + (f" (the bare servo: {so['ours']})" if so else "")
            out.append(_frow(r, group, ours=ours))
    return out


def func_drop_rows(group: str) -> list[dict]:
    """Drops of a 0.2 kg cup from 10 cm: one row per surface (rest depth judged; peak, sink, rebound, tipping
    shown)."""
    f = _func()
    if not f:
        return []
    out = []
    for surf in ("table", "thigh", "hand_back", "palm"):
        rd = _fget(f"support.drop.{surf}.rest_depth")
        if not rd:
            continue
        parts = []
        for k, lab in (("peak_force", "peak"), ("sink", "sink at impact"), ("restitution", "vertical restitution"),
                       ("tilt", "tipping")):
            x = _fget(f"support.drop.{surf}.{k}")
            if x:
                parts.append(f"{lab} {x['ours']}")
        out.append(_frow(rd, group, ours=f"rests {rd['ours']} deep; " + ", ".join(parts)))
    return out


def func_strength_rows(group: str) -> list[dict]:
    """Seated knee lift and forward lean, alone and with the hands resting on the thighs. With the hands resting, the
    default stiffness (s = 1: what every controller in the repo sends) and the relaxed arm (s_min) are separate rows,
    each with its own verdict."""
    out = []
    for base, what in (("motion.strength.knee_lift", "knee lift"), ("motion.strength.trunk_lean_40", "40 deg lean")):
        r0 = _fget(base)
        if r0:
            out.append(_frow(r0, group))
        r1, r2 = _fget(base + "_hands_on_s1"), _fget(base + "_hands_on_s0.2")
        if r1:
            out.append(_frow(r1, group, claim=f"With the hands resting on the thighs at the default stiffness (s = 1), a "
                                              f"seated {what} still gets there",
                             note_extra=("Verdict-bearing: s = 1 is the stiffness every controller in the repo sends "
                                         "(s >= 0.7). A held hand target at s = 1 means 'keep the hand here', so the "
                                         "arm's own command props the thigh / braces the lean; a person's resting arm "
                                         "does not. With impedance v4 (built, not on) this reads 107 deg for the knee "
                                         "lift and 39 deg for the lean.")))
        if r2:
            out.append(_frow(r2, group, claim=f"With the hands resting on the thighs and the arms relaxed (s_min), a "
                                              f"seated {what} still gets there",
                             note_extra=("Opt-in relaxed regime (s < 0.4: the yielding setpoint, LEAK_TAU 0.3 s, a "
                                         "calibration); no controller in the repo uses it."
                                         + (" Was 112.3 deg before the wrist-clearance flip (21:13): the relaxed hand "
                                            "now rests differently on the thigh (107.8 deg; a known regression, kept "
                                            "at its threshold and marked xfail in the tests)." if "knee" in base else ""))))
    r = _fget("motion.strength.arm_horizontal_1kg")
    if r:
        out.append(_frow(r, group))
    return out


# ==================================================================================================================
# Q1 "Is the body realistic?"
# ==================================================================================================================
ANSUR_KEY = {"stature": "ansur2_stature", "sittingheight": "ansur2_sitting_height",
             "sitting_ratio": "ansur2_sitting_height_ratio", "hipbreadth": "ansur2_hip_breadth_standing",
             "hipbreadthsitting": "ansur2_hip_breadth_sitting", "bideltoidbreadth": "ansur2_bideltoid_breadth",
             "handlength": "ansur2_hand_length", "handbreadth": "ansur2_hand_breadth", "footlength": "ansur2_foot_length",
             "poplitealheight": "ansur2_popliteal_height", "weightkg": "ansur2_weight"}


def q1_rows(idx: dict) -> list[dict]:
    rows: list[dict] = []
    # ---- size and proportions (anthropometry.json) ------------------------------------------------------------
    an = _load(SMPLX / "anthropometry.json")
    G = "Size and proportions"
    fa = rel(SMPLX / "anthropometry.json")
    if an:
        c = an["comparison"]
        for r in c["ansur"]:
            u = r["unit"]
            nd = 3 if not u else (1 if u == "kg" else 0)
            f_ = lambda v: f"{v:.{nd}f}"
            m, w = r["men"], r["women"]
            us = f" {u}" if u else ""
            wt = r["measure"] == "weightkg"
            rows.append(row(G, f"{r['label']} is in the adult range", r["how"], f"{f_(r['value'])}{us}",
                            f"men {f_(m['mean'])}{us} ({f_(m['p5'])}-{f_(m['p95'])}), women {f_(w['mean'])}{us} "
                            f"({f_(w['p5'])}-{f_(w['p95'])}): mean (5th-95th percentile)", fa, r["verdict"],
                            kind="derived" if wt else "validated", refs=[R(ANSUR_KEY.get(r["measure"], "ansur2_stature"))],
                            flags=["ansur"],
                            note=("Derived, not measured: the segment densities are scaled so that the whole-body mass "
                                  "equals a Deurenberg body-fat estimate at the body's own BMI; the comparison only says "
                                  "that choice is an adult mass." if wt else "")))
        for r in c["segments"]:
            rows.append(row(G, f"{r['segment'].replace('_', ' ').capitalize()} length (joint centres) matches the "
                               f"literature", r["how"], f"{r['value_mm']:.0f} mm ({r['pct_stature']:.1f} % of stature)",
                            f"{r['de_leva_scaled_mm'][0]:.0f} (men) / {r['de_leva_scaled_mm'][1]:.0f} (women) mm at this "
                            f"stature (de Leva: {r['de_leva_mm'][0]:g} / {r['de_leva_mm'][1]:g} mm)", fa, r["verdict"],
                            note=(f"{r['deviation_pct']:+.1f} % outside the men-women span" if r["deviation_pct"]
                                  else ""), kind="validated", refs=[R("deleva_segment_lengths")], flags=["deleva"]))
        G = "Mass distribution"
        for r in c["mass"]:
            dl = (r["de_leva_men"], r["de_leva_women"])
            lo, hi = min(dl), max(dl)
            dev_dl = 0.0 if lo <= r["pct"] <= hi else 100 * ((r["pct"] - hi) / hi if r["pct"] > hi else (r["pct"] - lo) / lo)
            rows.append(row(G, f"{r['segment'].capitalize()}: share of body mass", "segment mass from the voxelised "
                            "skin x Dempster's regional densities, scaled to a BMI-consistent whole-body mass (75.96 kg) "
                            "/ body mass", f"{r['pct']:.2f} %",
                            f"de Leva men {r['de_leva_men']:g} %, women {r['de_leva_women']:g} %; Dempster "
                            f"{r['dempster']:g} %", fa, r["verdict"],
                            note=("; ".join(x for x in (
                                (f"{r['deviation_pct']:+.0f} % outside the de Leva-Dempster span" if r["deviation_pct"]
                                 else "inside the de Leva-Dempster span"),
                                (f"against de Leva alone {dev_dl:+.0f} %" if dev_dl else ""), r.get("note", "")) if x)),
                            kind="validated", refs=[R("deleva_mass_fractions"), R("dempster_mass_fractions")],
                            flags=["deleva", "dempster"]))
    else:
        rows.append(row(G, "Stature, sitting height, breadths, hand, foot and segment lengths are in the adult range",
                        "hoigenbench.validation.anthropometry", None, "ANSUR II; de Leva 1996", fa, "pending",
                        kind="validated", refs=[R("ansur2_stature"), R("deleva_segment_lengths")]))
    # ---- joint ranges (w5): Euler hinge boxes ----------------------------------------------------------------------
    G = "Joint ranges (Euler hinge boxes, not the anatomical envelope)"
    # the rig on preset v3 (hand v3, dynamics v3: the hand and servos that ship) when it has been run; the rig's
    # defaults (hand v2, dynamics v2) and c000 go in the comparison column
    m3, m2, cm_ = (_load(SMPLX / "w5_preset_v3" / "joint_limits.json"), _load(SMPLX / "w5" / "joint_limits.json"),
                   _load(RES / "w5" / "joint_limits.json"))
    m = m3 or m2
    rom = replay_links(idx, ["rom"])
    fw5 = rel(SMPLX / ("w5_preset_v3" if m3 else "w5") / "joint_limits.json")
    rig_note = (("Limits rig (joint_limits.LimitRig) on preset v3: hand v3, dynamics v3, root fixed, no gravity, contacts "
                 "off. Comparison: the same rig with its defaults (hand v2, dynamics v2) and c000. ") if m3 else
                ("Limits rig (joint_limits.LimitRig): the hand v2 and dynamics v2 defaults, root fixed, no gravity. "))
    rig_note += ("The hand v3 thumb windows are also checked kinematically (Kapandji, tests/test_hand_v3_thumb.py) and "
                 "dynamically in the rom replay below.")
    if m:
        a = _limits_summary(m)
        c = _limits_summary(cm_) if cm_ else None
        a2 = _limits_summary(m2) if (m3 and m2) else None
        cmp_ = lambda key, field, nd=2: "; ".join(x for x in (
            (f"rig defaults (hand v2, dynamics v2): {a2[key][field]:.{nd}f} deg" if a2 else ""),
            (f"c000: {c[key][field]:.{nd}f} deg" if c else "")) if x) or None
        nch = sum(1 for r in m["ranges"] if r["changed"])
        subj = m["subject"]
        rows.append(row(G, "Joint ranges are set from published passive-ROM norms for the subject's group",
                        f"{nch} body ranges set from norms for both sexes at age {subj['age']:.0f} (20-44 y bracket), "
                        f"each as a box on one Euler hinge; the others keep body v2's values", f"{nch} ranges set",
                        "Soucie et al. 2011 passive ROM; Gill et al. 2020 shoulder ER at the side; Youdas 1992 / "
                        "2005; the 1994-era AAOS set for the rest", "hoigenbench/sim/joint_limits.py; " + fw5 + " (ranges)",
                        "ok", kind="calibrated",
                        refs=[R("soucie2011_passive_rom"), R("gill2020_shoulder_er_at_side"),
                              R("youdas1992_cervical_arom"), R("youdas2005_hamstring")],
                        flags=["soucie", "gill"],
                        note="Set equal to the norms by construction. The ranges are boxes on Euler hinges, not the "
                             "anatomical envelope: the shoulder is flexion -> abduction -> rotation, abduction capped at "
                             "85 deg by the Cardan singularity, the T-pose (abduction 90) lies outside its own range, and "
                             "an arm raised forward keeps the at-side rotation limits. Hip / knee / ankle values "
                             "labelled 'AAOS 1965' before are the 1994-era set (the 1965 handbook: hip 113 / 28 / 48 / "
                             "31, knee 134, ankle 18 / 48); the Youdas 1992 per-decade cervical slopes are unverified."))
        rows.append(row(G, "The shoulder's reachable envelope is anatomical", "humerus direction reachable inside the "
                        "flexion / abduction / rotation box", "not measured: Euler box (flexion -60..180, abduction "
                        "-40..85, rotation -90..70 deg); lateral elevation above ~85 deg only through flexion > 90",
                        "anatomical elevation in every plane up to ~170-180 deg", "hoigenbench/sim/body.py BODY_JOINTS "
                        "'Arm'", "gap", kind="descriptive", refs=[],
                        note="Matters for overhead and lateral reaches only (drink_water needs neither). A ball joint "
                             "with a swing cone would fix it; not done."))
        rows.append(row(G, "Pushed at full strength, no joint goes past its box", f"each joint driven past each end at "
                        f"full effort, {a['n']} joint ends, both sides", f"{a['box']['box_excess_deg']:.2f} deg worst "
                        f"({a['box']['joint']})", "<= 1-2 deg (body v3 plan; a constraint check, not a human "
                        "measurement)", fw5 + " (reach_full_effort)", "ok" if a["box"]["box_excess_deg"] <= 1 else
                        ("warn" if a["box"]["box_excess_deg"] <= 3 else "fail"),
                        c000=cmp_("box", "box_excess_deg"), replay=rom, kind="descriptive", refs=[DESIGN],
                        note=rig_note + (" " + _neck_note(m) if m3 else "")))
        rows.append(row(G, "Coupled limits hold (shoulder ER vs abduction, hamstrings, MCP abduction vs flexion, thumb)",
                        f"{len(m['couplings'])} coupled limits as fixed tendons, driven at full effort",
                        f"{a['coupled']['coupled_excess_deg']:.2f} deg worst", "<= 1-2 deg (plan); couplings from "
                        "Lutsky 2014, Youdas 2005, Cooney 1981, Barakat 2013, Silder 2007", fw5,
                        "ok" if a["coupled"]["coupled_excess_deg"] <= 1 else "warn",
                        c000=cmp_("coupled", "coupled_excess_deg"), kind="descriptive",
                        refs=[R("lutsky2014_mcp_laxity"), R("youdas2005_hamstring"), R("cooney1981_thumb_cmc"),
                              R("barakat2013_thumb_rom"), R("silder2007_passive_moments")]))
        sh = a["short"]
        rows.append(row(G, "Each joint reaches its range under full effort", "largest shortfall from the limit at full "
                        "effort", (f"every end reached (largest shortfall {max(sh['short_deg'], 0):.1f} deg)"
                                   if sh["short_deg"] <= 0.05 else f"{sh['short_deg']:.1f} deg short of "
                                   f"{sh['limit_deg']:.1f} deg ({sh['joint']})"), "active ROM is smaller than passive ROM in people; the norms are "
                        "passive", fw5, "ok" if a["short"]["short_deg"] <= 2 else "warn", kind="descriptive",
                        refs=[R("silder2007_passive_moments")],
                        note="With the knee at 130 deg (as Soucie measures hip flexion) every end is reached; with the "
                             "knee at 90 deg SMPL-X reaches 131.3 of 132.1 deg. Strength, not ROM, limits a seated knee "
                             "lift (see Strength).",
                        c000=f"{c['short']['short_deg']:.1f} deg ({c['short']['joint']})" if c else None))
        legs = {k: v for k, v in (m.get("joint_refs_deg") or {}).items() if "hip_abd" in k or "ankle_inv" in k}
        if legs:
            ok = all(v.get("range_unshifted") for v in legs.values())
            r_ = legs.get("R_hip_abd") or next(iter(legs.values()))
            rows.append(row(G, "The rest pose's 4 deg leg abduction keeps the anatomical ranges",
                            "qpos0 and range of hip abduction / ankle inversion in the compiled model",
                            f"hip abduction starts at {r_['qpos0_deg']:g} deg, range {r_['range_deg'][0]:g} to "
                            f"{r_['range_deg'][1]:g} deg", "the ranges as set (a construction check)",
                            fw5 + " (joint_refs_deg)", "ok" if ok else "fail", kind="descriptive", refs=[DESIGN]))
        rr = a["random"]
        rows.append(row(G, "Random reachable poses are reached without breaking a limit",
                        f"{rr.get('n', 60)} random targets inside the ranges", f"error p95 {rr['err_p95_deg']:.2f} deg, "
                        f"excess {max(rr['box_excess_deg'], rr['coupled_excess_deg']):.2f} deg", "<= 1-2 deg (plan)",
                        fw5 + " (random_reach)", "ok" if max(rr["box_excess_deg"], rr["coupled_excess_deg"]) <= 1 else "warn",
                        kind="descriptive", refs=[DESIGN]))
        rom_p = next(iter(sorted(body_root().glob("*/rom/bundle.json"))), None) if body_root().exists() else None
        rom_b = _load(rom_p) if rom_p else None
        if rom_b:
            s = rom_b["summary"]["limit_excess"]
            pc, px = rom_b["summary"].get("pen_checked") or {}, rom_b["summary"].get("pen_excl_raw") or {}
            rows.append(row(G, "In a dynamic seated sweep with 25 deg of overdrive, joints stay at their limits",
                            "rom replay (preset v3, hand v3, dynamics v3): every joint commanded 25 deg past each end in "
                            "turn, seated, with gravity and contacts", f"{s['max']:.2f} deg past ({s.get('where')})",
                            "<= 1-2 deg (plan)", rel(rom_p) + " (summary)",
                            "ok" if s["max"] <= 1 else ("warn" if s["max"] <= 2 else "fail"), kind="descriptive",
                            refs=[DESIGN], replay=rom,
                            note=(f"Judged on the joint limits only. The same sweep drives body parts into each other: "
                                  f"deepest checked raw overlap {pc.get('max', 0):.1f} mm ({pc.get('where')}, at "
                                  f"t = {pc.get('t', 0):.1f} s), and the excluded {px.get('where')} pair "
                                  f"{px.get('max', 0):.1f} mm (known gaps)."
                                  if pc else "")))
    else:
        rows.append(row(G, "Joints respect their ranges at full effort", "joint_limits validate", None, "<= 1-2 deg",
                        "hoigenbench/sim/joint_limits.py", "pending", kind="descriptive", refs=[DESIGN]))
    # ---- joint speeds and the start pose (functional suite + dynamics rig) -------------------------------------------
    G = "Joint speeds against people"
    dv3, fdyn = _dyn_final()
    dv2 = _load((SMPLX / "dynamics") / "neutral_v3_dynv2.json")
    fr = func_step_rows(G)
    if fr:
        rows += [r for r in (func_rows(("motion.start", "motion.free_pose"), G)) if r]
        rows += fr
    if dv3:
        st3, st2 = dv3["steps"], (dv2 or {}).get("steps", {})
        pick = ["index MCP flexion +60", "thumb CMC flexion +40", "wrist flexion +50", "pronation +60",
                "elbow flexion +40", "shoulder abduction +30", "head rotation +30", "ankle plantarflexion +30"]
        txt = "; ".join(f"{k.replace(' flexion', '').replace(' +', ' ')}: {st2[k]['peak_speed']:.0f} -> "
                        f"{st3[k]['peak_speed']:.0f}" for k in pick if k in st3 and k in st2)
        rows.append(row(G, "The servos move at human speeds (joint dynamics v3), not 5x too fast or 4x too slow",
                        "peak speed of a step on the free right arm, dynamics v2 -> v3 (deg/s; a step command is a "
                        "maximal-effort movement)", txt,
                        "finger MCP 1260 (SD 333), PIP 1394 (Li 2023); wrist flexion 1049, pronation 1898 (maximal, "
                        "full range: Schoenmarklin & Marras 1993); elbow 500-700 for 60 deg (Adamovich 1997); "
                        "plantarflexion 892 (SD 136)", fdyn + "; "
                        + rel((SMPLX / "dynamics") / "neutral_v3_dynv2.json"), "ok", kind="calibrated",
                        refs=[R("finger_peak_velocity"), R("wrist_forearm_peak_velocity"), R("other_peak_velocities")],
                        flags=["sm93"],
                        note="Calibrated: each joint group's servo time constant (wrist 0.055 s, fingers 0.07, thumb "
                             "0.10, others 0.065) was chosen so that a step is a human maximal movement; the armature is "
                             "now a numerical aid sized per joint (v2: a uniform 0.02 kg m^2 made the wrist and forearm "
                             "~90 % armature). The fingers, toe and ankle still carry most of their inertia as armature "
                             "(numerical, implicitfast). This rig's file predates the night's v4 code and the wrist "
                             "flip: a re-run of its steps and lag table on the 20:53 tree had 0 of 460 "
                             "numbers different, and the functional suite's step rows above, re-run after the wrist "
                             "flip, are unchanged."))
    # ---- tracking -------------------------------------------------------------------------------------------------
    G = "Tracking a human-paced command"
    tr = func_track_rows(G)
    rows += tr
    if dv3:
        t3, t0 = dv3["track"], dv3["track_no_ff"]
        lag = [t3[k]["max_lag_pct"] for k in t3]
        lag0 = [t0[k]["max_lag_pct"] for k in t0]
        rows.append(row(G, "A minimum-jerk command at 60 Hz is realised with little lag (velocity + acceleration "
                           "feed-forward in env.step)", "max lag in % of the amplitude, 8 movements 0.25-1.0 s (shoulder, "
                        "elbow, pronation, wrist, head, index MCP), dynamics v3", f"{min(lag):.1f}-{max(lag):.1f} % with "
                        f"the feed-forward (the bare servo {min(lag0):.0f}-{max(lag0):.0f} %); overshoot <= 1 %",
                        "design target (no human data): a policy's human-like plan should be realised",
                        fdyn + " (track, track_no_ff)",
                        "ok" if max(lag) <= 10 else "warn", kind="descriptive", refs=[DESIGN],
                        note="The worst is the index MCP 60 deg in 0.25 s (10.4 %). Rigs that write data.ctrl directly "
                             "bypass the feed-forward and see the bare servo. With impedance v4 (built, not on): "
                             "0.9-5.9 % after the v4-fix (the as-built 0.6-6.3 % used an extrapolated acceleration that "
                             "the Fable review rejected)."))
    # ---- joint stiffness ------------------------------------------------------------------------------------------
    G = "Joint stiffness"
    v3i = (_load(SMPLX / "dynamics" / "imp4" / "v3_impedance_suite.json") or {}).get("impedance", {}).get("push", {})
    v4i = (_load(SMPLX / "dynamics" / "imp4_fix" / "neutral_v3_dynpreset_imp4fix.json") or {}).get("impedance", {})
    k3 = (v3i.get("s1.0") or {})
    HUMAN_PUSH = ("33-125 N/m in posture (Franklin & Milner 2003 33, Gomi & Osu 1998 52, Krutky 2013 / 4: 45-125), "
                  "116-193 N/m during movement (Burdet 2000): planar joint stiffness through a two-link arm at 67 deg "
                  "from the major axis (derived)")
    rows.append(row(G, "Joint stiffness at full co-contraction (stiffness channel s = 1) is a person's",
                    "servo kp at s = 1 against people's joint stiffness under strong co-contraction (N m/rad)",
                    "shoulder 250, elbow 150, ankle 300, wrist 40", "shoulder ~95, elbow ~50 (Franklin 2003); ankle ~120 "
                    "at 30 % MVC (Lee 2014b); wrist 20-45 (Milner 1995); relaxed: shoulder 10.8, elbow 8.7 (Gomi & Osu "
                    "1998)", "hoigenbench/sim/joint_dynamics.py; docs/CONTRACT.md section 10.4 (open gap)", "fail",
                    kind="validated", refs=[R("active_joint_stiffness"), R("passive_joint_stiffness_damping")],
                    note="Open gap on the default body: shoulder 2.6x, elbow 3x, ankle 2.5x people's strong "
                         "co-contraction; the wrist is in range. The relaxed end of the channel (s = 0.2) is set to "
                         "people's relaxed stiffness. A body option with people's kp and an internal-model torque "
                         "feed-forward (impedance v4) is built and NOT on: see the last row of this group."))
    push = _load((SMPLX / "dynamics") / "push_kp1_vs_human.json")
    if k3 or push:
        k1 = (push or {}).get("kp1 (s = 1)", {})
        d3 = k3.get("steady_disp_mm") or k1.get("steady_disp_mm", 0)
        s3 = k3.get("endpoint_stiffness_N_per_m") or k1.get("endpoint_stiffness_N_per_m", 0)
        rows.append(row(G, "The hand is no stiffer than a person's at the endpoint (default body, s = 1)",
                        "20 N pushed on the free hand, horizontal towards the body (52 deg from the forearm axis, 67 deg "
                        "from the shoulder-hand line), quasi-static steady displacement at s = 1",
                        f"{d3:.1f} mm = {s3:.0f} N/m (the 16:09 record: {k1.get('steady_disp_mm', 0):.0f} mm = "
                        f"{k1.get('endpoint_stiffness_N_per_m', 0):.0f} N/m)", HUMAN_PUSH,
                        dated(SMPLX / "dynamics" / "imp4" / "v3_impedance_suite.json") + "; "
                        + dated(SMPLX / "dynamics" / "push_kp1_vs_human.json"), "fail", kind="derived",
                        refs=[R("krutky2013_endpoint_stiffness"), R("active_joint_stiffness")], flags=["krutky"],
                        note=f"{s3 / 193:.1f}-{s3 / 33:.0f}x stiffer than the derived human band in this direction at "
                             "s = 1 (a re-measure on the 20:53 tree; the older row compared against "
                             "a 56-168 N/m band from Krutky's stochastic estimates / 4 alone). Derived: the human "
                             "ellipses are planar at elbow 90 deg, this arm is 3-D at elbow 30 deg; no one-to-one "
                             "measurement exists for this posture."))
    if v4i:
        p4 = (v4i.get("push") or {}).get("s1.0", {})
        lag = (_load(SMPLX / "dynamics" / "imp4_fix" / "summary.json") or {}).get("min_jerk_lag_pct", {})
        lv4 = [v["v4_fixed"] for v in lag.values() if v.get("v4_fixed") is not None]
        lv3 = [v["v3"] for v in lag.values() if v.get("v3") is not None]
        fem = (_load(SMPLX / "dynamics" / "imp4" / "fingertip_effective_mass.json") or {})
        tap4 = (_load(SMPLX / "dynamics" / "imp4" / "tap_table_imp4.json") or {})
        t2 = next((r for r in tap4.get("runs", []) if abs(r.get("dt_ms", 0) - 2.0) < 1e-9), {})
        cw = ((_load(SMPLX / "dynamics" / "imp4_fix" / "summary.json") or {}).get("cup_wrap") or {})
        cd = cw.get("controller_default") or []
        cr = cw.get("grip_regulator_skill") or []
        rng_ = lambda xs, nd=1: f"{min(xs):.{nd}f}-{max(xs):.{nd}f}" if xs else "-"
        rows.append(row(G, "Built, NOT on: body option impedance v4 (people's joint stiffness + internal-model feed-forward)",
                        "the same rigs with body {preset: v3, impedance: v4} (off by default; preset v3 is unchanged)",
                        f"endpoint at s = 1: {p4.get('endpoint_stiffness_N_per_m', 0):.0f} N/m steady, "
                        f"{p4.get('stiffness_at_200ms_N_per_m', 0):.0f} N/m at 0.2 s; minimum-jerk lag {rng_(lv4)} % "
                        f"(default {rng_(lv3)} %); a held 0.3 / 0.6 kg load sags 31 / 64 mm at s = 1 until the policy "
                        f"corrects (default 7 / 14 mm); fingertip effective mass "
                        f"{(fem.get('v4_dt2') or {}).get('arm_free_kg', 0):.3f} kg (default "
                        f"{(fem.get('v3') or {}).get('arm_free_kg', 0):.3f}, physical "
                        f"{(fem.get('v3') or {}).get('arm_free_no_finger_armature_kg', 0):.4f}); fingertip tap on the "
                        f"table at 0.75 m/s {t2.get('peak_fir500_N', 0):.1f} N at 2 ms; cup wrap (tuning seeds 0-5) "
                        f"{sum(bool(r['success']) for r in cd)} / {len(cd)} (grip {rng_([r['grip_N'] for r in cd])} N, "
                        f"GF/LF {rng_([r['GF_LF'] for r in cd], 2)}; with the grip regulator "
                        f"{sum(bool(r['success']) for r in cr)} / {len(cr)}, GF/LF {rng_([r['GF_LF'] for r in cr], 2)})",
                        HUMAN_PUSH + "; tap 2.32 +- 1.14 N (Jindrich 2003); GF/LF 2.2-3.1 (Flanagan & Wing 1997)",
                        dated(SMPLX / "dynamics" / "imp4_fix" / "neutral_v3_dynpreset_imp4fix.json") + "; "
                        + dated(SMPLX / "dynamics" / "imp4_fix" / "summary.json") + "; docs/CONTRACT.md section 10.5 "
                        "(impedance v4)",
                        "info", kind="descriptive",
                        refs=[R("active_joint_stiffness"), R("krutky2013_endpoint_stiffness"),
                              U("Jindrich, Zhou, Becker & Dennerlein 2003, J Biomech 36:497-503, Table 1",
                                "read from the paper; not in references.json")],
                        note="Reported, not judged, because it is not the body a policy gets. With it the endpoint "
                             "stiffness sits inside the derived posture band (the default is 3.5-13x above), the arm "
                             "tracks smooth plans at or below the default's lag, and the cup grip falls (GF/LF 4.5-5.0 "
                             "unregulated, 2.0-2.1 with the grip regulator, just under people's 2.2-3.1). Costs, all "
                             "open: held loads sag 3-6 cm at s = 1 until the policy anticipates or corrects; new "
                             "functional warns (shoulder step overshoot 16-17 %, wrist step t90 0.08-0.09 s, curl t90 "
                             "0.18 s, a straight arm with 1 kg sags 8.9 deg); the tap is still ~3x people's at 2 ms (the "
                             "fingertip's effective mass stays ~4x physical); the ADL reach / transport skills, tuned on "
                             "the stiff arm, fail on it (bottle 0 / 3 vs 3 / 3). Not flipped: it changes scores (task "
                             "version bump) and needs the skills and the drink_water controllers retuned (Fable "
                             "review)."))
    # ---- strength --------------------------------------------------------------------------------------------------
    G = "Strength"
    sj = _load(SMPLX / "strength" / "smplx_v1_1_neutral.json")
    fs_ = dated(SMPLX / "strength" / "smplx_v1_1_neutral.json")
    if sj:
        ratios = []
        for r in sj["isometric"]:
            for n_ in r["norms"]:
                if n_.get("sim_over_norm") is not None:
                    ratios.append((r["label"], n_["source"], n_["sim_over_norm"], r["angle_deg"]))
        har = [x for x in ratios if x[1].startswith("HAR")]
        ind = [x for x in ratios if not x[1].startswith("HAR")]
        inside = lambda L: sum(1 for x in L if 0.8 <= x[2] <= 1.2)
        rb = sj.get("rig_body") or {}
        rig_txt = (f"rig on preset {rb.get('preset')} (hand {rb.get('isometric_hand')}, dynamics "
                   f"{(rb.get('options') or {}).get('dynamics')})" if rb else "rig on hand v2, default options")
        rows.append(row(G, "Isometric torques against Harbo 2012: agree by construction",
                        f"isometric rig (root fixed, joint locked at the test angle, full effort), {rig_txt}: active "
                        f"torque / Harbo's regression at this profile (30 y, 172.5 cm, 76 kg, both sexes)",
                        f"{inside(har)} of {len(har)} within 0.8-1.2 ({', '.join(f'{x[2]:.2f}' for x in har)})",
                        "Harbo et al. 2012 regressions (isometric, healthy adults)", fs_, "ok", kind="calibrated",
                        refs=[R("harbo2012_isometric_torque")], flags=["harbo"],
                        note="Calibrated, not evidence: the caps are c000's constants scaled by Harbo's regression ratio "
                             "for this profile, so these six comparisons are inside the band by construction. Shown so "
                             "the count below is read as the independent part."))
        lo_, hi_ = min(ind, key=lambda x: x[2]), max(ind, key=lambda x: x[2])
        out_ = [x for x in ind if not 0.8 <= x[2] <= 1.2]
        rows.append(row(G, "Peak isometric joint torques match independent published norms",
                        f"the same rig, {rig_txt}: active torque / norm at this profile",
                        f"{inside(ind)} of {len(ind)} within 0.8-1.2 ({100 * inside(ind) / len(ind):.0f} %); lowest "
                        f"{lo_[2]:.2f} ({lo_[0]}, {lo_[1]}), highest {hi_[2]:.2f} ({hi_[0]}, {hi_[1]})",
                        "Holzbaur 2007; Anderson 2007; Askew 1987; McNeill 1980; Vasavada 2001 (both-sex means at this "
                        "profile); the row's own bar: >= 75 % within 0.8-1.2", fs_,
                        "ok" if inside(ind) >= 0.75 * len(ind) else "warn", kind="validated",
                        refs=[R("holzbaur2007_young_adult_torque"), R("anderson2007_normalised_torque"),
                              R("askew1987_forearm_torque"), R("mcneill1980_trunk_torque"),
                              R("vasavada2001_neck_torque")],
                        note="Outside the band: " + "; ".join(f"{x[0]} ({x[3]:g} deg, {x[1]}) {x[2]:.2f}" for x in out_)
                             + ". The neck reads 1.27-1.34 of Vasavada and forearm rotation 1.35-1.45 of Askew (too "
                             "strong); shoulder abduction at 60 deg 0.73 of Holzbaur (the torque-angle fall-off, "
                             "unverified, looks too steep). Shoulder flexion / extension / rotation, hip abduction / "
                             "rotation and ankle inversion / eversion caps have no verified source. Re-run on the current "
                             "tree: identical to the 14:58 record (same 16 of 23)."))
        g = sj.get("grip") or {}
        g2 = (_load(SMPLX / "strength" / "smplx_v1_1_neutral_grip_hand_v2.json") or {}).get("grip") or {}
        g0 = (_load(SMPLX / "strength" / "smplx_v1_1_neutral_before_2026-11-13T1458.json") or {}).get("grip") or {}
        if g.get("squeeze_N"):
            tr = g.get("trials") or []
            med = float(np.median([t["squeeze_N"] for t in tr])) if tr else 0.0
            wedge = [t for t in tr if t["squeeze_N"] > 1.3 * med]          # stated rule: > 1.3x the median trial
            ok_t = [t for t in tr if t not in wedge]
            norm = (sj.get("model") or {}).get("grip_norm_N", 446)
            ours = (f"hand v3 (the preset's): trials {', '.join(f'{t['squeeze_N']:.0f}' for t in tr)} N"
                    + (f" (the {', '.join(f'{t['cx_frac']:g}' for t in wedge)} placement wedges: thumb "
                       f"{max(t['by_digit_normal_N'].get('thumb', 0) for t in wedge):.0f} N; the others "
                       f"{', '.join(f'{t['squeeze_N']:.0f}' for t in ok_t)} N = "
                       f"{min(t['squeeze_N'] for t in ok_t) / norm:.2f}-{max(t['squeeze_N'] for t in ok_t) / norm:.2f})"
                       if wedge and ok_t else f" = {g['squeeze_N'] / norm:.2f}")
                    + (f"; hand v2 (the dynamometer's protocol hand, today's tree): {g2['squeeze_N']:.0f} N "
                       f"({g2['squeeze_N'] / norm:.2f})" if g2.get("squeeze_N") else ""))
            rows.append(row(G, "Grip strength on a Jamar-like cylinder matches the norm", "48 mm free cylinder, every "
                            "flexor at full effort, fingers' resultant (what a Jamar handle reads), 3 placements",
                            ours, f"{norm:.0f} N: Jamar position II, right hand, men and women 30-34 (Mathiowetz 1985, SD "
                            "~90 N)", fs_ + "; " + dated(SMPLX / "strength" / "smplx_v1_1_neutral_grip_hand_v2.json"),
                            "warn", kind="validated", refs=[R("mathiowetz1985_grip")],
                            note=(f"The 14:58 record (hand v2, before dynamics v3): {g0['squeeze_N']:.0f} N. " if g0 else "")
                                 + "Below the norm, within ~2 SD (warn). The dynamometer's scripted thumb poses were "
                                 "written for hand v2; on hand v3 a trial reading more than 1.3x the median of the three "
                                 "is counted as a wedge (the cylinder jammed between the thumb and the fingers: a "
                                 "reading no finger flexor pulls) and left out. The profile scaling of the finger caps uses "
                                 "Mathiowetz's age / sex ratio; the absolute level is c000's caps, not tuned to the "
                                 "norm."))
    rows += func_strength_rows(G)
    # ---- colliders follow the skin (colliders2/hull: the final trunk) --------------------------------------------
    rows += collider_rows()
    # ---- sitting ---------------------------------------------------------------------------------------------------
    rows += seat_rows(idx)
    return rows


def _neck_note(m: dict) -> str:
    """The ends driven more than 1 deg past their box at full effort, if any."""
    bad = sorted((r for r in m["reach_full_effort"] if r["box_excess_deg"] > 1.0), key=lambda r: -r["box_excess_deg"])
    if not bad:
        return ""
    return (f"{len(bad)} of {len(m['reach_full_effort'])} ends go more than 1 deg past their box at full effort: "
            + ", ".join(f"{r['joint']} {'+' if r['end'] > 0 else '-'} {r['box_excess_deg']:.1f}" for r in bad[:7])
            + " deg (the rest of the body stays within 1 deg); with dynamics v2 the same rig stays within 0.14 deg.")


def _col_entry():
    m = _load((SMPLX / "colliders2") / "hull" / "metrics.json")
    if not m:
        return None, None
    return m, m["subjects"].get("smplx/v1_1/neutral", {}).get("capsule")


def collider_rows() -> list[dict]:
    """Collider fit with the sign and the tails: collider poke-out (collider surface outside the skin:
    early, false contacts) judged against 3 mm, skin left > 10 mm outside the colliders (late contacts) against 5 %;
    the design target of 95 % within +-3 mm (met nowhere) shown as context."""
    G = "Colliders follow the skin"
    rows: list[dict] = []
    m, e = _col_entry()
    f = rel((SMPLX / "colliders2") / "hull" / "metrics.json")
    if not e:
        return [row(G, "Colliders match the skin", "colliders_report fit metrics", None, "plan targets", f, "pending",
                    kind="descriptive", refs=[DESIGN])]
    cm2 = _load(RES / "w2" / "metrics.json")
    C = (_subject_entry(cm2, "clinicians/v2/c000") or {}).get("capsule", {}) if cm2 else {}

    def verdict(po, gap10):
        a = "ok" if po is None or po <= 3 else ("warn" if po <= 8 else "fail")
        b = "ok" if gap10 is None or gap10 <= 5 else ("warn" if gap10 <= 15 else "fail")
        return worst(a, b)

    reg = e["regions"]
    seat70 = e["seated"].get("70", {})
    ad = e["armsdown"].get("pooled", {})
    items = [("Pelvis and buttocks (fitted seated)", seat70.get("pelvis"), reg.get("pelvis"), "seated 70 deg; poke-out "
              "at the T-pose", "pelvis"),
             ("Thighs (fitted seated)", seat70.get("thighs"), None, "seated 70 deg", None),
             ("Trunk (fitted arms down; carved for the arm)", ad.get("trunk"), reg.get("torso"), "arms down; poke-out at "
              "the T-pose", "torso"),
             ("Upper arm and clavicle", ad.get("arm"), reg.get("arm"), "arms down; poke-out at the T-pose", "arm"),
             ("Head and neck", reg.get("head", {}).get("link_union"), reg.get("head"), "T-pose", "head"),
             ("Legs (T-pose)", reg.get("legs", {}).get("link_union"), reg.get("legs"), "T-pose", "legs"),
             ("Feet", reg.get("feet", {}).get("link_union"), reg.get("feet"), "T-pose", "feet"),
             ("Hand (+-1.5 mm)", reg.get("hand", {}).get("link_union"), reg.get("hand"), "T-pose (rig skin)", "hand")]
    wb, wc = _load(SMPLX / "wrist_selfcol" / "fit_metrics_base.json"), _load(SMPLX / "wrist_selfcol" / "fit_metrics_wrist_clear.json")
    for name, st, rg, pose, ckey in items:
        if not st:
            continue
        po = (rg or {}).get("poke_out", {}).get("p99_mm")
        po_judged = None if ckey == "pelvis" else po      # the pelvis is fitted seated: its T-pose poke-out is shown, not judged
        wnote = ""
        if ckey == "arm" and wb and wc:
            fa = lambda m_, k: (m_["links"].get(k) or {}).get("link_union", {}).get("within", 0)
            wnote = (f" The wrist-clearance flip (21:13, after this file) shortened the forearm's two distal capsules: "
                     f"forearm within +-3 mm L / R {fa(wb, 'LeftForeArm'):.3f} / {fa(wb, 'RightForeArm'):.3f} -> "
                     f"{fa(wc, 'LeftForeArm'):.3f} / {fa(wc, 'RightForeArm'):.3f}, arm region "
                     f"{wb['regions']['arm']['link_union']['within']:.3f} -> {wc['regions']['arm']['link_union']['within']:.3f} "
                     f"(the skin's last ring before the wrist crease is now 9.6 mm outside the forearm's colliders; the "
                     f"hand's carpal capsules cover 80 % of it within 3 mm); poke-out unchanged.")
        gap10 = 100 * st.get("frac_outside_gt10mm", 0)
        cv = C.get("regions", {}).get(ckey, {}).get("poke_out", {}).get("p99_mm") if ckey else None
        rows.append(row(G, f"{name}: the colliders follow the skin, without poking out of it",
                        f"collider surface outside the skin (p99), skin more than 10 mm outside the colliders, share "
                        f"within +-3 mm; skin pose: {pose}",
                        (f"poke-out p99 {po:.1f} mm; " if po is not None else "") + f"{gap10:.1f} % of skin > 10 mm "
                        f"outside (max {st.get('max_outside_mm', 0):.0f} mm); {pct(st['within']):g} % within +-3 mm",
                        "poke-out p99 <= 3 mm (false early contact), skin > 10 mm outside <= 5 % (late contact) "
                        "(the design target of 95 % within +-3 mm is met in no region)", f,
                        "info" if ckey == "pelvis" else verdict(po_judged, gap10), kind="descriptive", refs=[DESIGN],
                        c000=(f"poke-out p99 {cv:.1f} mm" if cv is not None else None),
                        note=("Reported only: the pelvis is fitted to the seated skin, but its "
                              "poke-out is measured at the T-pose, a pose it is not fitted for, and the seated poke-out "
                              "(the pose that matters) is not measured (known gaps). The seated buttocks contact surface: "
                              "0 % early, 17 % late."
                              if ckey == "pelvis" else wnote.strip() if ckey == "arm" else
                              "The chest and spine pieces are carved to keep out of the moving arm (the axillary fold, "
                              "the flank under the arm): rigid pieces cannot represent tissue that moves with the arm."
                              if ckey == "torso" else "")))
    con = e.get("contact", {})
    if con:
        txt = "; ".join(f"{k} {pct(v['within']):g} % (late {100 * v.get('frac_out_gt3mm', 0):.0f} %, early "
                        f"{100 * v.get('frac_in_gt3mm', 0):.0f} %)" for k, v in con.items())
        worst_k = min(con.items(), key=lambda kv: kv[1]["within"])
        rows.append(row(G, "The skin that touches things is where the colliders are, in the pose it touches in",
                        "contact surfaces (front chest and back arms down; forearm undersides; thigh tops / undersides "
                        "and buttocks seated 70 deg; palm and finger pads): share within +-3 mm (hand 1.5), and the "
                        "share > 3 mm late (skin outside) / early (collider outside)", txt,
                        "design target (no human data); late contact lets an object sink before it is felt, early "
                        "contact pushes before the skin is reached", f + " (contact)",
                        "warn" if worst_k[1]["within"] < 0.75 else "ok", kind="descriptive", refs=[DESIGN],
                        note=f"Weakest: {worst_k[0]} ({pct(worst_k[1]['within']):g} %). The thigh capsules were not "
                             f"refitted (thigh tops 0.59): every hand-on-thigh, cup-on-thigh and forearm-on-lap number "
                             f"rests on them; the front chest is carved for the arm (28 % late)."
                             + (f" After the wrist-clearance flip (not in this file): forearm undersides "
                                f"{pct(wb['contact']['forearm under']['within']):g} -> "
                                f"{pct(wc['contact']['forearm under']['within']):g} % (the wrist crease)." if wb and wc
                                and "forearm under" in wb.get("contact", {}) else "")))
    rows.append(row(G, "Colliders carry no mass (inertia comes from the voxelised skin)", "geom masses in the compiled "
                    "body", "massless colliders; explicit inertials", "segment masses as in 'Mass distribution'",
                    "tests/test_colliders.py", "ok", kind="descriptive", refs=[DESIGN]))
    return rows


def seat_rows(idx: dict) -> list[dict]:
    """Sitting, from the functional suite's seat group (re-run on the current tree: 0.40 m calibrated, 0.36 / 0.44 m out
    of sample, split, sink and the settled tilt); seat_load.json (16:40) is the earlier record of the 0.40 m split."""
    G = "Sitting"
    rows: list[dict] = []
    sl0 = _load(SMPLX / "seat_load.json") or {}
    fsj = _load(SMPLX / "functional" / "seat_smplx_v3.json") or {}
    s40, s36, s44 = fsj.get("seat_040"), fsj.get("seat_036"), fsj.get("seat_044")
    ffs = dated(SMPLX / "functional" / "seat_smplx_v3.json")
    srcs = ffs + "; hoigenbench/sim/contact_model.py SEAT_TISSUE_V3, SEAT_TISSUE_BUTTOCKS_V3"
    seat_replay = replay_links(idx, ["seated_settle"])
    cal = {d: (_load(SMPLX / "impacts" / f"calib_dt{d}ms.json") or {}).get("seat") for d in ("2", "1", "0.5")}
    cal_txt = "; ".join(f"dt {d} ms: {c['pct_body_weight']['buttocks']:g} / {c['pct_body_weight']['thighs']:g} / "
                        f"{c['pct_body_weight']['feet']:g} %" for d, c in cal.items()
                        if c and c.get("pct_body_weight"))
    if s40:
        p = s40["pct"]
        rows.append(row(G, "The seated weight splits between buttocks, thighs and feet as in people (drink_water's "
                           "0.40 m seat)", f"contact normal force on the pan / floor after the settle, % of body weight "
                        f"({s40['body_weight_N']:g} N)",
                        f"buttocks {p['buttocks']:g} %, thighs {p['thighs']:g} %, feet {p['feet']:g} % (seat "
                        f"{p['buttocks'] + p['thighs']:.1f} %)", "seat 83 %: ~18 % per ischial tuberosity + 5 % sacrum "
                        "(~41 %), ~21 % per thigh (~42 %); feet ~17 % (the remainder: derived)", srcs + "; "
                        + dated(SMPLX / "seat_load.json") + " (earlier record)",
                        "ok" if max(abs(p["buttocks"] - 41), abs(p["thighs"] - 42)) <= 5 else "warn", kind="calibrated",
                        refs=[R("drummond1982_seated_load_split")], flags=["drummond"], replay=seat_replay,
                        note=(f"The 16:40 record: {sl0['pct_body_weight']['buttocks']:g} / {sl0['pct_body_weight']['thighs']:g}"
                              f" / {sl0['pct_body_weight']['feet']:g} %. " if sl0.get("pct_body_weight") else "")
                             + "Calibrated, not validated: the start sink (10 mm) and the buttocks' tissue ramp (70 mm) "
                             "were chosen on this body and seat so that the split lands on Drummond's numbers (the seat "
                             "is statically indeterminate: started 18 mm in, the same tissue gives 35 / 57 / 8 %). Step "
                             "size: " + (cal_txt + " (2026-11-13 evening; repeated on the final "
                                                   "body)" if cal_txt else
                                         "not repeated on the final body") + ". The regions compared are the pelvis vs "
                             "thigh links, not Drummond's pressure-map regions."))
    if s36:
        q = s36["pct"]
        sv = {k: (_fget(f"seat.split_036.{k}") or {}).get("verdict") for k in ("buttocks", "thighs", "feet")}
        rows.append(row(G, "Out of sample, a 0.36 m seat (below popliteal height)", "the same tissue and pose solver at "
                        f"a 0.36 m seat (hip {s36['pose']['hip_flexion_deg']['Right']:.1f} deg, tilt "
                        f"{s36['pose']['pelvis_tilt_deg']:.0f})",
                        f"buttocks {q['buttocks']:g} %, thighs {q['thighs']:g} %, feet {q['feet']:g} %",
                        "no measurement at this height; Drummond's single condition ~41 / 42 / 17 %", ffs + " (seat_036)",
                        "info", kind="descriptive", refs=[R("drummond1982_seated_load_split")], flags=["drummond"],
                        note=f"Reported only (an earlier page called this 'ok' on a direction "
                             f"argument). Against Drummond's one posture the functional suite judges it "
                             f"{sv['buttocks']} / {sv['thighs']} / {sv['feet']} ({abs(q['buttocks'] - 41):.0f} / "
                             f"{abs(q['thighs'] - 42):.0f} / {abs(q['feet'] - 17):.0f} points from Drummond's means); the "
                             f"direction (knees above the hips move load from the thighs to the buttocks and "
                             f"feet) is as expected, but no reference exists at this height."))
    if s44:
        q = s44["pct"]
        po = s44.get("pose", {})
        rows.append(row(G, "Out of sample, a 0.44 m seat (above this body's 42.5 cm popliteal height)",
                        "the same tissue and pose solver at a 0.44 m seat", f"buttocks {q['buttocks']:g} %, thighs "
                        f"{q['thighs']:g} %, feet {q['feet']:g} % (hip {po.get('hip_flexion_deg', {}).get('Right', 0):.0f} "
                        f"deg: the solver's floor; tilt {po.get('pelvis_tilt_deg', 0):.0f} deg)",
                        "reported only: no reference above popliteal height (Drummond: one balanced posture, ~41 / 42 / 17 %)",
                        ffs + " (seat_044)", "info", kind="descriptive",
                        refs=[R("drummond1982_seated_load_split")], flags=["drummond"],
                        note="The pose solver stops at its 55 deg hip-flexion floor and the pelvis tilts 30 deg back; "
                             "widening the bracket sent the tilt search to no root. A high-seat posture needs a joint "
                             "tilt / knee search: not done."))
    if s40:
        sk_ = s40.get("sink_mm") or {}
        rows.append(row(G, "Seated soft tissue compresses about as much as a healthy adult's",
                        "deepest buttock / thigh collider penetration into the pan's soft contact after the settle",
                        f"buttocks {sk_.get('buttocks', 0):g} mm, thighs {sk_.get('thighs', 0):g} mm",
                        "16.5 mm (non-obese) to 21.4 mm under the ischium (Al-Dirini 2015); muscle 17.7 +- 4.8 + fat "
                        "4.3 mm (Al-Dirini 2017)", srcs,
                        "ok" if 12 <= sk_.get("buttocks", 0) <= 27 else "warn", kind="calibrated",
                        refs=[R("seated_ischial_tissue_healthy")],
                        note="This is a rigid collider penetrating a soft constraint, calibrated together with the load "
                             "split (start sink 10 mm). The 25 mm logged-depth allowance applies only to pelvis / thigh "
                             "pairs with the seat pan (backrest, table, floor and objects log full depth). Sonenblum's "
                             "39 -> 16 mm (cited before) is a wheelchair-user cohort."))
        pt = (s40.get("pose") or {}).get("pelvis_tilt_deg")
        if pt is not None:
            rows.append(row(G, "The seated pelvis tilts back from standing as people's does",
                            "posterior pelvis tilt from the standing (T-pose) pelvis: at the posed start (pose solver) "
                            "and after the settle", f"{pt:.1f} deg posed (hip flexion "
                            f"{s40['pose']['hip_flexion_deg']['Right']:.1f} deg); {s40.get('pelvis_tilt_settled_deg')} "
                            f"deg settled", "+18.3 deg from standing to sitting (Endo 2012, radiographs; the SD is not "
                            "in the abstract)", srcs + " (seat.posture.pelvis_tilt)", "warn", kind="validated",
                            refs=[R("sitting_pelvis_rotation")], flags=["endo"],
                            note="Below the mean either way. The functional suite judges the settled value against a "
                                 "+-50 % band it chose because no SD is published (ok there); against the mean it is "
                                 "8 deg short, a known gap. The hull pelvis tracks the seated skin's lowest point, which "
                                 "lies in front of the hips below ~15 deg of tilt, so the buttocks reach the pan at a "
                                 "smaller tilt (the capsule pelvis sat at 13.4 deg)."))
    else:
        rows.append(row(G, "The seated weight splits between buttocks, thighs and feet as in people", "seat group",
                        None, "~41 / 42 / 17 % (Drummond et al. 1982)", srcs, "pending", kind="calibrated",
                        refs=[R("drummond1982_seated_load_split")]))
    rows += func_rows(("seat.scope", "seat.lean"), G)
    return rows


# ==================================================================================================================
# Q2 "Will contacts be modelled accurately?"
# ==================================================================================================================
# people's grip: a safety margin of ~20-50 % of the employed grip force (Hiramatsu et al. 2015, citing Westling &
# Johansson 1984) = grip / slip limit 1/(1 - 0.2) .. 1/(1 - 0.5) = 1.25-2; measured grip / load on ~0.3 kg objects
# 2.2-3.1 (Flanagan & Wing 1997; Ebner-Karestinos et al. 2016)
GRIP_SLIP_BAND = (1.25, 2.0)
GF_LF_BAND = (2.2, 3.1)


def _pad_rows():
    s = _load((SMPLX / "contact2") / "summary.json") or {}
    pp = (s.get("pad_probe") or {}).get("smplx/v1_1/neutral", {})
    return {r["F"]: r for r in pp.get("ring9", {}).get("rows", [])}, {r["F"]: r for r in pp.get("cross7", {}).get("rows", [])}, s


def q2_rows(idx: dict) -> list[dict]:
    rows: list[dict] = []
    ring, cross, s2 = _pad_rows()
    lit = (_load((SMPLX / "contact2") / "pad_probe.json") or {}).get("literature", {})
    fpp = rel((SMPLX / "contact2") / "summary.json") + " (pad_probe); " + rel((SMPLX / "contact2") / "pad_probe.json")
    # ---- friction: load-dependent mu and the inclined plane (replaces the mu 1.0 read-back) --------------------------
    G = "Friction"
    if ring:
        mu = {F: ring[F]["slip_ratio"] for F in (0.6, 1.0, 2.0, 5.0, 10.0, 20.0) if ring.get(F, {}).get("slip_ratio")}
        rows.append(row(G, "Fingerpad sliding friction falls with load as skin's does (light touch)",
                        "slip ratio (tangential / normal force at slip) of the SMPL-X index pad on a glass-like plate, "
                        "per-step mu(F) = 1.43 F^-0.345 clipped 0.6-1.5",
                        "; ".join(f"{F:g} N: {mu[F]:.2f}" for F in (0.6, 1.0, 2.0, 5.0) if F in mu),
                        "smooth glass 1.1 (dry) - 2.3 (moist) at ~0.6 N, 0.8-1.0 at ~5 N (Andre et al. 2011 via Adams "
                        "2013); dry skin ~0.5, moist > 1 (Derler & Gerhardt 2012)", fpp,
                        "ok" if 1.1 <= mu.get(0.6, 0) <= 2.3 and 0.8 <= mu.get(5.0, 0) <= 1.0 else "warn",
                        kind="derived", refs=[R("andre2011_glass_friction"), R("derler2012_skin_friction_review")],
                        flags=["andre"], replay=replay_links(idx, ["pad_press"]),
                        note="Derived, checked at two loads against a secondary two-subject source: "
                             "the law is du Bois de Dunilac's torsion divided by the patch radius (both "
                             "calibrated below), clipped to 0.6-1.5. At 0.6 N the 1.50 is the clip, inside Andre's "
                             "1.1-2.3 (the driest and wettest of two subjects, read via Adams 2013); the 5 N point is "
                             "the one real check. Static = kinetic (MuJoCo has one coefficient; no fingerpad ratio was "
                             "found). Static rig of 15:04; the functional suite's contact rig, re-run after the wrist "
                             "flip, gives the same numbers (row below)."))
        rows.append(row(G, "At grip forces (10-25 N per digit) friction is skin's, not 1.0",
                        "slip ratio of the index pad at 10 and 20 N", "; ".join(f"{F:g} N: {mu[F]:.2f}" for F in (10.0, 20.0)
                                                                                if F in mu),
                        "aluminium 0.4 +- 0.3 (10 N), 0.4 +- 0.2 (20 N), rubber 0.6-0.8 (Seo & Armstrong 2009); pinch on "
                        "seven materials 0.27-0.66 at 20-39 N (Buchholz 1988)", fpp,
                        "ok" if 0.3 <= mu.get(20.0, 0) <= 0.8 else "warn", kind="calibrated",
                        refs=[R("seo_armstrong2009_friction"), R("buchholz1988_pinch_friction")],
                        note="Calibrated: the law's 0.6 floor (reached at 18.6 N) was set from these data. Before today "
                             "every contact had mu 1.0 at any load (the old row measured that constant back: a "
                             "tautology)."))
    for r in func_rows(("contact.incline",), G):
        if r["kind"] == "calibrated":
            r["note"] = "; ".join(x for x in (r["note"], "The palm and body skin's mu is the set constant 1.0 read back "
                                              "through the solver: a calibrated input, not evidence. Smooth plastic is "
                                              "above dry skin's 0.25-0.9; the spread across plastics is mostly "
                                              "hydration (Derler & Gerhardt 2012).") if x)
        rows.append(r)
    rows.append(row(G, "Friction depends on the object's material", "skin x object friction factors (glass, PP, PET, "
                    "ceramic, wood)", "built, switched off (contact_model.MATERIAL_FRICTION = False): every skin-object "
                    "contact uses the skin's friction", "PP >= glass (Pasumarty via Adams 2013); smooth vinyl 0.49-0.56 at "
                    "20-40 N (Buchholz 1988); the spread across 'plastics' in the literature is mostly hydration",
                    "docs/CONTRACT.md section 10.5 (contact)", "gap", kind="descriptive",
                    refs=[R("pasumarty_occlusion_friction"), R("buchholz1988_pinch_friction")],
                    note="With the evidence-based factors (glass, PP, PET, glazed ceramic, finished wood all 1.0) "
                         "switching it on changes nothing in drink_water; no moisture, sweat, occlusion or contact-time "
                         "dependence (Pasumarty: 0.23 -> 3.1 on glass over ~23 s at 0.2 N)."))
    # ---- fingertip pad: compliance, torsion, patch (calibrated) ----------------------------------------------------
    G = "Fingertip pad: compliance, torsion, contact patch"
    if ring:
        band = {b["F"]: b for b in lit.get("force_displacement", {}).get("wu2003_band", [])}
        Fs = (0.5, 1.0, 2.0, 4.0)
        inside = sum(1 for F in band if F in ring and band[F]["lo_mm"] <= ring[F]["compression_mm"] <= band[F]["hi_mm"])
        rows.append(row(G, "The fingertip pad compresses like a fingertip, soft at first and stiffening",
                        "pad-face compression under a flat plate pressed with F (SMPL-X index pad, progressive pulp)",
                        "; ".join(f"{F:g} N: {ring[F]['compression_mm']:.2f} mm" for F in Fs if F in ring)
                        + f"; inside Wu's band at {inside} of {len(band)} forces 0.1-20 N",
                        "1 N: 1.8-2.0, 2 N: 2.35-2.8, 4 N: 3.0 mm (Wu et al. 2003, F = A d^b); ~1.6 mm at 2 N (Dzidek "
                        "2017)", fpp, "ok" if inside >= len(band) - 1 else "warn", kind="calibrated",
                        refs=[R("wu2003_fingertip_force_displacement"), R("dzidek2017_fingertip_compression")],
                        flags=["dzidek"],
                        c000=("static pad before today: " + "; ".join(f"{F:g} N: {cross[F]['compression_mm']:.2f} mm"
                                                                     for F in (1.0, 2.0, 4.0) if F in cross)) if cross else None,
                        note="Calibrated: the pulp law was fitted to Wu 2003's power law (worst 5 % over 0.05-7 N). Wu's "
                             "constants are confirmed only second-hand (a citing paper)."))
        tor = [(F, ring[F]["mu_rot_mm"]) for F in (1.0, 2.0, 5.0, 10.0, 20.0) if ring.get(F, {}).get("mu_rot_mm")]
        rows.append(row(G, "The fingertip resists twisting like a fingerpad, less per newton as the load grows",
                        "torsional friction (torque / normal force) of the index pad on a plate",
                        "; ".join(f"{F:g} N: {v:.2f} mm" for F, v in tor),
                        "6.74 F^-0.24 mm +- 19 % (1 SD): 6.74 / 5.71 / 4.58 / 3.88 / 3.28 mm at 1 / 2 / 5 / 10 / 20 N "
                        "(du Bois de Dunilac 2023, glass, 7 subjects)", fpp,
                        "ok" if all(abs(v - 6.74 * F ** -0.24) <= 1.31 * F ** -0.24 for F, v in tor) else "warn",
                        kind="calibrated", refs=[R("dubois2023_torsion")],
                        c000=("static pad before today: " + " / ".join(f"{cross[F]['mu_rot_mm']:.1f}" for F in
                                                                       (1.0, 2.0, 5.0, 10.0, 20.0) if cross.get(F, {}).get("mu_rot_mm"))
                              + " mm") if cross else None,
                        note="Calibrated: the patch constant C_PATCH sets the torsion equal to du Bois's mean; the old "
                             "7-point pad's torsion was its outer arm at any load."))
        ar = [(F, ring[F]["area_mm2"]) for F in (0.5, 1.0, 2.0, 5.0, 10.0) if F in ring]
        rows.append(row(G, "The contact patch grows with force like a fingertip's",
                        "equivalent contact area of the pad's 9-point ring (centre + ring at 0.75 a(F))",
                        "; ".join(f"{F:g} N: {a:.0f} mm^2" for F, a in ar),
                        "113.6 F^0.21 mm^2: 98 / 114 / 131 / 159 / 184 at 0.5 / 1 / 2 / 5 / 10 N (du Bois de Dunilac "
                        "2023, gross area on glass)", fpp, "ok", kind="calibrated", refs=[R("dubois2023_contact_area")],
                        c000=f"static pad before today: {cross[1.0]['area_mm2']:.0f} mm^2 at every force" if cross.get(1.0) else None,
                        note="Calibrated: the ring radius follows du Bois's area fit; above 5 N it is held at its 5 N "
                             "value (159 mm^2, inside du Bois's band at 10 N; moving spheres at high load kicked the pad's "
                             "roll hinges). The pad has no sideways bulge beyond its ring."))
        rows.append(row(G, "Each fingertip touches with a patch of points, not one point", "contact points per index pad",
                        "9 on a flat plate, 3 on a 15 mm cylinder along the pad, 3 on a 34 mm cylinder across",
                        "describes the construction (a 9-sphere ring), not a measurement", fpp, "ok", kind="descriptive",
                        refs=[DESIGN], note="Moved from 'validated' to 'descriptive': it counts the spheres "
                                            "the pad is made of."))
    fp = {r["id"]: r for r in ((_func() or {}).get("rows") or []) if r["id"].startswith("contact.pad.")}
    if fp:
        rows.append(row(G, "The functional suite's own contact rig reproduces the pad numbers", "fingertip friction at "
                        "1-25 N, compliance at 0.5 / 1 N and torsion at 1-20 N on the functional suite's rig",
                        "; ".join(f"{k.split('.', 2)[2]} {v['ours']}" for k, v in fp.items()),
                        "as in the rows above (Andre via Adams, Seo & Armstrong, Buchholz, Wu, du Bois de Dunilac)",
                        dated(SMPLX / "functional" / "contact_smplx_v3.json") + " (contact.pad.*)",
                        worst(*[v["verdict"] for v in fp.values()]) or "ok",
                        kind="descriptive", refs=[DESIGN],
                        note="A regression check, not corroboration: the two rigs agree to "
                             "three decimals because they run the same contact code. Its use here is provenance: the "
                             "suite was re-run on the current tree, so the 15:04 pad-probe numbers above still hold."))
    sup = _load(SMPLX / "functional" / "support_smplx_v3.json") or {}
    tap = sup.get("tap") or {}
    for r in func_rows(("support.tap",), G):
        if "speed" in r["source"]:
            lev = tap.get("mcp_to_tip_lever_m", 0.072)
            r["note"] = "; ".join(x for x in (r["note"], (
                f"Lever stated: MCP-to-tip {1e3 * lev:.0f} mm, MCP {tap.get('mcp_speed_at_contact_deg_s', 0):.0f} deg/s at "
                f"contact. At that lever Kwon's RMS 463 deg/s (right hand, all ages) is 0.58 m/s and 543.5 deg/s (20-27 y) "
                f"is 0.68 m/s; the peak (~770 deg/s under a sinusoid, derived) is ~0.97 m/s. So the tap lands at about "
                f"the RMS level, not at people's peak.")) if x)
        elif sid_ := r["source"].rsplit("(", 1)[-1].rstrip(")"):
            ctx = ("People on a rigid surface: 2.32 +- 1.14 N at 0.75 m/s (Jindrich 2003; the row 'A fingertip tap on a "
                   "rigid surface peaks like a person's' below compares at the same speed and filter). Keyboard taps "
                   "(Rempel 1994) are a keyswitch, not a rigid surface.")
            if sid_.endswith("peak_force_impact"):
                r["note"] = "; ".join(x for x in (r["note"], ctx + " At 2 ms a tap on a rigid surface reads 26-53 % "
                                                  "above the converged step; most of the excess over people is the "
                                                  "finger's effective mass (below).") if x)
            elif sid_.endswith("peak_force_held"):
                r["note"] = "; ".join(x for x in (r["note"], "Mostly the rig's command: a +40 deg MCP target held past "
                                                  "contact squeezes at the finger's cap. " + ctx) if x)
            elif "command_to_contact" in sid_ or "placement" in r.get("claim", "").lower():
                r["note"] = "; ".join(x for x in (r["note"], "A placement, commanded to the contact: reported only.") if x)
            elif sid_.endswith("bottom_out"):
                r["note"] = "; ".join(x for x in (r["note"], "With the +40 deg target held past contact the pad does reach "
                                                  f"its stop ({tap.get('max_pad_compression_mm', 0):.2f} of "
                                                  f"{tap.get('pad_stop_mm', 0):g} mm, {tap.get('peak_force_N', 0):.1f} N): "
                                                  "that is the squeeze, not the impact.") if x)
        rows.append(r)
    rows += impact_accuracy_rows(G)
    # ---- holding under load: the rigs' own thresholds -----------------------------------------------------------
    G = "Holding under load (the rigs' own thresholds)"
    c3 = _load(SMPLX / "contact3" / "real_hand.json") or {}
    cf = c3.get("configs") or {}
    fc3 = dated(SMPLX / "contact3" / "real_hand.json")
    rec_h = ((cf.get("record") or {}).get("hold_10s") or {}).get("0.4kg") or {}
    pv2_h = ((cf.get("preset_hand_v2") or {}).get("hold_10s") or {}).get("0.4kg") or {}
    pv3_h = ((cf.get("preset") or {}).get("hold_10s") or {}).get("0.4kg") or {}
    if rec_h or pv2_h:
        h = pv2_h or rec_h
        rows.append(row(G, "A power grasp holds a 0.4 kg, 68 mm cylinder for 10 s", "slip in the hand over a 10 s hold "
                        "(standalone hand, capsule colliders, dynamic pads, noslip 10; tools/contact_study.py's rig)",
                        f"{h['slip_hold_mm']:.2f} mm with the preset's options (dynamics v3) on hand v2 (grip "
                        f"{h['grip_N']:.0f} N); the 15:04 configuration on today's tree {rec_h.get('slip_hold_mm', 0):.2f} mm"
                        + (f"; hand v3: not measured (the scripted grasp does not close: grip "
                           f"{pv3_h.get('grip_N', 0):.0f} N, lift {abs(1e3 * pv3_h.get('lift_m', 0)):.0f} mm)"
                           if pv3_h and pv3_h.get("grip_N", 0) < 1 else ""),
                        "<= 2 mm: the rig's own target (no measurement of people)", fc3,
                        "ok" if h["slip_hold_mm"] <= 2 else "warn", kind="descriptive", refs=[DESIGN],
                        replay=replay_links(idx, ["cylinder_hold"]),
                        note=f"Re-run on the current tree (the 15:04 record predated hand v3 "
                             f"and dynamics v3; its configuration reproduces it exactly). The rig's scripted power grasp "
                             f"(tests/test_hand_grasp.py's thumb poses) was written for hand v2 and does not close on "
                             f"hand v3, the preset's hand: holding on hand v3 is shown by the cup of water below, not "
                             f"here. The grip ({h['grip_N']:.0f} N on a 3.9 N load) is many times the slip limit, so "
                             f"holding is not evidence of accurate friction at human grip forces. At dt 0.5 ms the same "
                             f"hold slips 0.06 mm."))
    tri_p = (cf.get("preset") or {}).get("tripod") or {}
    tri_r = (cf.get("record") or {}).get("tripod") or {}
    if tri_p or tri_r:
        t_ = tri_p or tri_r
        rows.append(row(G, "A three-finger pinch can twist a bottle cap", "torque before 2 deg of slip, tripod placed by "
                        "IK for the hand on a cap-sized cylinder on a torsion spring; a real threaded cap turned",
                        f"hand v3 + preset options: {t_['tau_slip_lt_2deg']:.3f} N m, cap turned "
                        f"{t_['real_cap_turned_deg']:.1f} of 60 deg (pinch {t_['pinch_sum_N']:.0f} N); the 15:04 "
                        f"configuration on today's tree {tri_r.get('tau_slip_lt_2deg', 0):.3f} N m",
                        "> 0.12 N m: the bottle model's breakaway torque (the rig's own target)", fc3,
                        "ok" if t_["tau_slip_lt_2deg"] > 0.12 else "fail", kind="descriptive", refs=[DESIGN],
                        note=f"Re-run on the current tree with the preset's hand. Real 28 mm closures need 0.7-1.2 N m "
                             f"(an unverified secondary source); the bottle model's breakaway is lower. The pinch "
                             f"({t_['pinch_sum_N']:.0f} N summed) is far above what people use at this torque."))
    pb = _load(SMPLX / "integration" / "probe_400g_bisect.json")
    if pb:
        probe = pb["axial_slip_mm"]["baseline"]
        rows.append(row(G, "In the seated scene, a 400 g cylinder stays in the hand while the forearm lifts (legacy probe)",
                        "axial slip of the cylinder (c000, preset v2 + contact v3, hand v1, pads off)", f"{probe:.2f} mm",
                        "<= 5 mm (the test's threshold)", rel(SMPLX / "integration" / "probe_400g_bisect.json"),
                        "ok" if probe < 5 else "warn", kind="descriptive", refs=[DESIGN],
                        note="Was 4.55 mm on 2026-11-12. A cumulative, marginal shift from the seated-scene changes; no "
                             "single component accounts for it (region skin -0.02 mm, table pairs 0.00, buttocks law "
                             "+0.05; 7.83 mm without the seat tissue). Tracked as an xfail with the 5 mm limit kept; "
                             "the primary hold test is the SMPL-X v3 real-hand hold above."))
    # ---- resting on supports ---------------------------------------------------------------------------------------
    G = "Limb weight on supports"
    lp = (_load(SMPLX / "dynamics" / "leak_palm_tau0.3.json") or {}).get("palm_on_table", {})
    for r in func_rows(("support.palm_on_table", "support.forearm_on_table", "support.elbow_on_table",
                        "support.hands_on_thighs"), G):
        sid = r["source"].rsplit("(", 1)[-1].rstrip(")")
        if sid.endswith(".s1"):
            r["note"] = "; ".join(x for x in (r["note"], (
                "The default behaviour, not a residual: at s >= 0.4 gravity compensation is min(s, 1) and the setpoint "
                "does not yield, so limbs rest 0-1 N on a support. Every controller in the repo sends s >= 0.7; the "
                "relaxed regime (s < 0.4) that lets limbs settle is opt-in and no demo on this page uses it. API.md 4.5 "
                "advises s 0.4-0.7 for placing, where the arm instead drops onto the table at s 0.6 (forearm 182 N, ADL "
                "B1): the advice and the body disagree (known gaps).")) if x)
        if sid == "support.palm_on_table.s0.2" and lp.get("stiffness_0.2"):
            F = lp["stiffness_0.2"]["F_N"]
            if "env.step" in r.get("measure", ""):          # the suite's policy-path protocol: its own number stands
                if r["verdict"] == "ok":
                    r["verdict"] = "warn"                   # at the band's lower edge, and it moves by a few N per run
                r["note"] = "; ".join(x for x in (r["note"], (
                    f"Policy path (env.step's relaxed setpoint). Shown as warn, not ok: it sits at the lower edge of "
                    f"Onyebeke's +-1 SD and moves by a few N between runs (the arm sags ~21 deg and the hand slides on "
                    f"the table; 6.3 N on the raw-ctrl protocol). The joint-dynamics protocol reads {F:.1f} N "
                    f"({rel(SMPLX / 'dynamics' / 'leak_palm_tau0.3.json')}).")) if x)
            else:
                raw = r["ours"]
                r["ours"] = f"{F:.1f} N through env.step (the policy path)"
                r["verdict"] = "ok" if 5.1 <= F <= 15.3 else ("warn" if 0 < F <= 20.4 else "fail")
                r["source"] = rel(SMPLX / "dynamics" / "leak_palm_tau0.3.json") + "; " + r["source"]
                r["note"] = "; ".join(x for x in (r["note"], (
                    f"The benchmark number is the policy path: env.step's relaxed setpoint lets the arm settle onto the "
                    f"table ({F:.1f} N). The functional suite's raw-ctrl rig writes data.ctrl with a fixed setpoint and "
                    f"reads {raw}.")) if x)
        rows.append(r)
    skin = _load((SMPLX / "skin") / "summary.json")
    fr = (skin or {}).get("forearm_rest_on_table", {}).get("new", {}).get("rows", [])
    if fr:
        F = [r["forearm_force_N"] for r in fr]
        d = [r["forearm_sink_mm"] for r in fr]
        rows.append(row(G, "A forearm resting on the table compresses like tissue", "arm forward, palm down, shoulder "
                        "target lowered 1-6 deg at arm stiffness 0.3; forearm force and sink (region skin, table pairs)",
                        f"{min(F):.0f}-{max(F):.0f} N, sinks {min(d):.1f}-{max(d):.1f} mm, stable",
                        "no forearm sink measurement found [U]; for scale, forearm + hand weigh ~16 N (de Leva, our "
                        "arithmetic) and mousing presses a support with 20 +- 11 N (Onyebeke 2014)",
                        rel((SMPLX / "skin") / "summary.json") + " (forearm_rest_on_table)", "ok",
                        kind="descriptive", refs=[R("forearm_soft_tissue"), R("deleva_mass_fractions")],
                        flags=["onyebeke"],
                        note="The load is commanded (the shoulder target is lowered 1-6 deg into the table at stiffness "
                             "0.3), so this shows the tissue's response, not a relaxed rest; the relaxed-rest rows above "
                             "are the functional suite's ctrl = q protocol. Before the region skin the same press sank "
                             "0.01-0.03 mm (rigid). The forearm's tissue law is partly derived."))
    # ---- body skin, drops and impacts ------------------------------------------------------------------------------
    G = "Body skin, drops and impacts"
    if skin:
        dr = skin.get("drops", {})
        for k, lab in (("forearm_ball", "forearm"), ("thigh_ball", "thigh"), ("back_of_hand_ball", "back of the hand"),
                       ("table_ball", "table")):
            x = (dr.get(k) or {}).get("new")
            if not x:
                continue
            b = (dr.get(k) or {}).get("baseline") or {}
            rows.append(row(G, f"A 0.2 kg ball dropped 10 cm on the {lab} lands without an artificial bounce",
                            "peak force, max sink, rest sink, restitution (seated SMPL-X v3, ball held laterally)",
                            f"peak {x['peak_N']:.0f} N, sink {x['sink_max_mm']:.1f} mm, rest {x['sink_rest_mm']:.1f} mm, "
                            f"restitution {x['restitution']:.2f}",
                            "no measured light-object drop on skin found; a linear-tissue estimate sqrt(m k) v gives "
                            "15-35 N at k = 0.5-2 N/mm (our arithmetic)", rel((SMPLX / "skin") / "summary.json") + f" (drops.{k})",
                            "ok" if x["restitution"] <= 0.1 else "warn",
                            kind=("descriptive" if lab in ("table", "back of the hand") else "derived"),
                            refs=[U("no measured drop data [U]; tissue laws: Remus 2024 (trunk), Agyapong-Badu / "
                                    "Pejovic-Milic (thigh, shin) [P], forearm / upper arm partly derived")],
                            c000=(f"default skin: peak {b['peak_N']:.0f} N, sink {b['sink_max_mm']:.1f} mm, rest "
                                  f"{b['sink_rest_mm']:.1f} mm, restitution {b['restitution']:.2f}" if b else None),
                            note="; ".join(x for x in ((
                                "The hand keeps its stiff holding skin (palm measures 0.2-7.7 N/mm, Perez-Gonzalez "
                                "2013)." if "hand" in lab else
                                "Peaks at first touch come from MuJoCo's damping term." if lab != "table" else ""),
                                _drop_dt_note(k)) if x)))
        cb = _load((SMPLX / "skin") / "cup_bounce.json")
        if cb:
            x = cb.get("thigh_crown_free", {}).get("region_skin", {})
            rows.append(row(G, "A cup dropped on the thigh's crown settles instead of rebounding",
                            "free 0.2 kg cup (35 mm foot ring) dropped 10 cm on the thigh's crown",
                            f"peak {x.get('peak_N', 0):.0f} N, sink {x.get('max_depth_mm', 0):.1f} mm, rest "
                            f"{x.get('rest_depth_mm', 0):.1f} mm, {x.get('separations', 0)} separations, settles tilted "
                            f"{x.get('tilt_end_deg', 0):.1f} deg", "no measurement [U]; vertical restitution and tipping "
                            "reported separately", rel((SMPLX / "skin") / "cup_bounce.json"),
                            "ok" if not x.get("separations") else "warn", kind="descriptive",
                            refs=[U("no measured drop data [U]")],
                            note="Dropped off the crown, the cup's rim strikes the sloping thigh capsule and it tips over "
                                 "(3 -> 93 deg in 0.23 s): geometry, not a skin rebound."))
    rows += func_drop_rows(G)
    dv3 = _load((SMPLX / "dynamics") / "neutral_v3_dynv3.json")
    imp = ((dv3 or {}).get("stress") or {}).get("impact")
    if imp:
        rows.append(row(G, "A forearm and hand thrown onto the table stay stable", "hand at "
                        f"{imp['hand_peak_speed_m_s']:.1f} m/s onto the table top, dt 2 ms, then held",
                        f"peak {imp['peak_force_N']:.0f} N, {imp['peak_penetration_mm']:.1f} mm, rest "
                        f"{imp['rest_penetration_mm']:.2f} mm, finite, {imp['warnings']} solver warnings",
                        "stability check (no human data)", rel((SMPLX / "dynamics") / "neutral_v3_dynv3.json") + " (stress.impact)",
                        "ok" if imp["finite"] and not imp["warnings"] else "fail", kind="descriptive", refs=[DESIGN]))
    # ---- self-contact: raw overlap, no allowances ---------------------------------------------------------------
    rows += selfcontact_rows(idx)
    # ---- cup of water --------------------------------------------------------------------------------------------
    rows += cup_rows(idx)
    return rows


JINDRICH = U("Jindrich, Zhou, Becker & Dennerlein 2003, J Biomech 36:497-503, Table 1 (8 adults, index taps on a stiff "
             "load cell, 10 kHz, 500 Hz FIR)", "read from the paper (results/body_v3/smplx/impacts/"
             "summary.json 'jindrich'); not in references.json")


def _impact_events() -> dict:
    s = _load(SMPLX / "impacts" / "summary.json") or {}
    return {r["event"]: r for r in s.get("rows", [])}, s


def _drop_dt_note(key: str) -> str:
    """The impacts study's same drop at dt 2 ms and converged (0.2 ms), for the body-skin drop rows."""
    ev, _ = _impact_events()
    name = {"forearm_ball": "forearm", "thigh_ball": "thigh", "back_of_hand_ball": "back_of_hand",
            "table_ball": "table"}.get(key)
    e = ev.get(f"0.2 kg ball dropped 10 cm: {name}") if name else None
    if not e:
        return ""
    a, b = e["by_dt"].get("2.0", {}), e["by_dt"].get("0.2", {})
    return (f"The impacts study's same drop (later tree, results/body_v3/smplx/impacts/summary.json): peak "
            f"{a.get('peak_raw_N', 0):.1f} N at dt 2 ms and {b.get('peak_raw_N', 0):.1f} N converged (500 Hz: "
            f"{b.get('peak_fir500_N', 0):.1f}); sink {a.get('pen_max_mm', 0):.1f} vs {b.get('pen_max_mm', 0):.1f} mm: "
            f"the first-touch peak does not depend on the step, the 2 ms sink is shallower.")


def impact_accuracy_rows(G: str) -> list[dict]:
    """The impacts study's results (results/body_v3/smplx/impacts/; impact forces against the physics step): one
    compiled scene per event, only the step changed; dt 0.2 ms is the converged numerical reference. Two
    rows: the fingertip tap against people (Jindrich 2003) and the step's error against the converged answer."""
    ev, s = _impact_events()
    if not ev:
        return []
    fs = dated(SMPLX / "impacts" / "summary.json")
    pk = lambda e, d, k="peak_fir500_N": ((ev.get(e) or {}).get("by_dt") or {}).get(d, {}).get(k)
    t75 = "fingertip tap, rigid table, 0.75 m/s"
    t50 = "fingertip tap, rigid table, 0.5 m/s"
    j = (s.get("jindrich") or {}).get("relaxed_normal") or {}
    fem = _load(SMPLX / "dynamics" / "imp4" / "fingertip_effective_mass.json") or {}
    rows = []
    if pk(t75, "0.2"):
        rows.append(row(G, "A fingertip tap on a rigid surface peaks like a person's",
                        "index fingertip tap at 0.75 m/s on the table (servo coasting), peak force through the "
                        "reference's 500 Hz filter: at the benchmark's dt 2 ms and converged (dt 0.2 ms)",
                        f"{pk(t75, '2.0'):.1f} N at 2 ms, {pk(t75, '0.2'):.1f} N converged (t_peak 4.8 ms, pulp "
                        f"{pk(t75, '0.2', 'pen_max_mm'):.2f} mm)",
                        f"{j.get('peak_N', [2.32, 1.14])[0]:g} +- {j.get('peak_N', [2.32, 1.14])[1]:g} N at "
                        f"{j.get('v_m_s', [0.75])[0]:g} m/s, t_peak {j.get('t_peak_ms', [3.7])[0]:g} ms, pulp "
                        f"{j.get('ds_mm', [1.74])[0]:g} mm (Jindrich 2003, relaxed taps)", fs, "fail",
                        kind="validated", refs=[JINDRICH],
                        note=f"{pk(t75, '0.2') / 2.32:.0f}x people's peak even converged: the cause is the finger's "
                             f"effective mass, not the step. The index's armature is joint_dynamics' numerical rule for "
                             f"implicitfast at 2 ms, so the fingertip's effective mass is "
                             f"{(fem.get('v3') or {}).get('arm_free_kg', 0.058):.3f} kg against "
                             f"{(fem.get('v3') or {}).get('arm_free_no_finger_armature_kg', 0.0067):.4f} kg physical. "
                             "Sensitivity (converged): finger armature 0: 4.5 N; plus the light tip pads (LIGHT_TIPS, "
                             "off): 4.1 N with Jindrich's time course and pulp compression (1.8x their mean). "
                             "Impedance v4 (built, not on): 7.2 N at 2 ms, 3.0 N at 0.2 ms with the armature rule at "
                             "that step: still ~3x people's at the benchmark's step. Closing the gap needs dt <= 0.25 ms "
                             "(8x the cost): not feasible as the default; an open gap."))
    cup = "fingertip tap, free cup (0.2 kg) side wall, 0.5 m/s, median of 9 contact points"
    cyl = "fingertip tap, smooth free cylinder (the cup's size and mass), 0.5 m/s"
    fo = "0.2 kg ball dropped 10 cm: forearm"
    th = "0.2 kg ball dropped 10 cm: thigh"
    if pk(t50, "0.2") and pk(cyl, "0.2"):
        rows.append(row(G, "Impact forces are right at the benchmark's 2 ms step",
                        "peak (500 Hz) at dt 2 ms against the same event converged (dt 0.2 ms, one compiled scene, only "
                        "the step changed)",
                        f"fingertip on the table 0.5 / 0.75 m/s: {pk(t50, '2.0'):.1f} vs {pk(t50, '0.2'):.1f} N "
                        f"(+{100 * (pk(t50, '2.0') / pk(t50, '0.2') - 1):.0f} %), {pk(t75, '2.0'):.1f} vs "
                        f"{pk(t75, '0.2'):.1f} N (+{100 * (pk(t75, '2.0') / pk(t75, '0.2') - 1):.0f} %); smooth free "
                        f"cylinder (the cup's size) 0.5 m/s: {pk(cyl, '2.0'):.1f} vs {pk(cyl, '0.2'):.1f} N, shoved "
                        f"3.7x too far; drink_water's old box-ring cup wall, median of 9 points: {pk(cup, '2.0'):.0f} vs "
                        f"{pk(cup, '0.2'):.1f} N (worst 1921 vs 159 N); 0.2 kg ball on the forearm / thigh: "
                        f"{pk(fo, '2.0', 'peak_raw_N'):.1f} / {pk(th, '2.0', 'peak_raw_N'):.1f} N at every step, sink "
                        f"{pk(fo, '2.0', 'pen_max_mm'):.1f} / {pk(th, '2.0', 'pen_max_mm'):.1f} mm vs "
                        f"{pk(fo, '0.2', 'pen_max_mm'):.1f} / {pk(th, '0.2', 'pen_max_mm'):.1f} mm converged",
                        "the same events integrated at dt 0.2 ms (a numerical reference, no human data)", fs, "warn",
                        kind="descriptive", refs=[DESIGN],
                        note="Replaces the earlier '~2-3x at dt 2 ms; dt 1 ms halves it' (one geometry, the servo "
                             "pushing past contact). No solref in the compiled model is below 4 ms, so a smaller step "
                             "changes no stiffness and needs no recalibration. At 2 ms: fingertip taps on a rigid "
                             "surface +26-53 %; first-touch spikes (drops, set-downs, landings) are step-independent "
                             "and sinks 10-16 % shallower; at reach-to-grasp speeds (0.1-0.2 m/s) within 0-40 % on "
                             "every object. The big error was the faceted wall (fingertip spheres catching the seams of "
                             "the cup's / bottle's ring of boxes): drink_water's cup and bottle now carry one smooth "
                             "hidden hull for skin contact (task.yaml since 19:40; tap at 2 ms: cup median 6.2 / worst "
                             "6.9 N, bottle 7.5 / 8.4 N vs 5.4 / 6.1 and 5.5 / 6.3 converged; results/objects/bottle_v2/). "
                             "The cup-of-water validation glass below keeps its box-ring wall (its grasp closes at "
                             "< 0.1 m/s). dt 1 ms does not close the gap (cup 1.6x median, 21x worst); `episode: "
                             "{sim_dt: 0.0005}` is within ~10-20 % everywhere but the faceted worst case, at 3.7-3.8x "
                             "the cost (opt-in)."))
    return rows


def selfcontact_rows(idx: dict) -> list[dict]:
    G = "Self-contact (raw overlap, no allowance subtracted)"
    rows: list[dict] = []
    ev = _load((SMPLX / "colliders2") / "eval_hull.json") or {}
    grid = _load((SMPLX / "colliders2") / "arm_trunk_grid.json")
    fe = rel((SMPLX / "colliders2") / "eval_hull.json")
    sc_replay = replay_links(idx, ["hand_on_chest", "arms_crossed", "fist", "thumb_across"])
    st = ev.get("stress") or {}
    rc = ev.get("reach") or {}
    if rc:
        names = (("reach_forearm", "forearm across the belly"), ("reach_opposite_chest", "palm on the opposite chest"),
                 ("reach_opposite_shoulder", "hand to the opposite shoulder"), ("reach_arms_crossed", "arms crossed"))
        txt = "; ".join(f"{lab} {rc[k]['arm_trunk_raw']['depth_mm']:.1f} mm ({rc[k]['arm_trunk_raw']['pair']})"
                        for k, lab in names if k in rc)
        mx = max(rc[k]["arm_trunk_raw"]["depth_mm"] for k, _ in names if k in rc)
        rows.append(row(G, "In natural cross-body reaches the arm presses into the trunk only as far as tissue "
                           "compresses", "IK-planned reaches held at the target; deepest raw arm-trunk collider overlap "
                        "(mj_geomDistance, nothing subtracted)", txt, "abdomen under a resting forearm 0-20 mm (Remus 2024: "
                        "relaxed abdomen 1.45 / 3.33 / 5.65 / 8.40 N at 5 / 10 / 15 / 20 mm); chest over the ribs ~15 mm "
                        "(derived)", dated(SMPLX / "colliders2" / "eval_hull.json") + " (reach)",
                        "ok" if mx <= 20 else ("warn" if mx <= 30 else "fail"),
                        kind="calibrated", refs=[R("remus2024_abdomen_indentation")], flags=["remus"], replay=sc_replay,
                        note="Calibrated: arm vs trunk follows Remus's own force-depth curve "
                             "(impedance rising with depth, bone at the 30 mm tissue thickness), so the belly entry is a "
                             "consistency check of the fitted law. The collider fit's protocol, 16:40: before the "
                             "wrist-clearance flip (the forearm's distal capsules) and not re-run here. The functional "
                             "suite's own reaches (below, re-run tonight) disagree on the same poses: hand to the "
                             "opposite shoulder " + _fv_ours("selfpen.hand_to_opposite_shoulder.raw_overlap") + " there "
                             "vs " + (f"{rc['reach_opposite_shoulder']['arm_trunk_raw']['depth_mm']:.1f} mm"
                                      if "reach_opposite_shoulder" in rc else "-") + " here; arms crossed: the suite's IK "
                             "does not reach the pose (" + _fv_ours("selfpen.arms_crossed.reach") + " from its "
                             "targets). Two protocols, two answers; neither is a policy's reach (known gaps)."))
    if st:
        arm = max(st.items(), key=lambda kv: kv[1]["arm_trunk_raw"]["depth_mm"])
        a2s = st.get("arm_to_side", {}).get("arm_trunk_raw", {})
        rows.append(row(G, "Pushed at full strength into the trunk, the arm stops within the tissue",
                        f"{len(st)} full-effort stress poses (random targets, arm to the side, hands on chest / thighs / "
                        f"face, arms crossed); deepest raw arm-trunk overlap",
                        f"{arm[1]['arm_trunk_raw']['depth_mm']:.1f} mm ({arm[0].replace('_', ' ')}, "
                        f"{arm[1]['arm_trunk_raw']['pair']}); arm to the side {a2s.get('depth_mm', 0):.1f} mm",
                        "<= 30 mm (the modelled tissue thickness; people compress belly tissue 2-4 cm under a forearm, red "
                        "team)", dated(SMPLX / "colliders2" / "eval_hull.json") + " (stress)",
                        "ok" if arm[1]["arm_trunk_raw"]["depth_mm"] <= 30 else "fail",
                        kind="derived", refs=[R("remus2024_abdomen_indentation")], replay=sc_replay,
                        note="Beyond 30 mm MuJoCo's impedance saturates at its width, so the bone end is capped and the "
                             "force there is the servo at full effort with a target inside the body. People do not drive "
                             "a limb through their own trunk at full strength, so this tests the model's limits, not a "
                             "human condition."))
        hold = max(st.items(), key=lambda kv: kv[1]["checked_hold"]["depth_mm"])
        tr = max(st.items(), key=lambda kv: kv[1]["checked"]["depth_mm"])
        rows.append(row(G, "Rigid body parts (hand on hand, limbs) touch but do not pass through each other",
                        "deepest penetration of rigid checked pairs while holding, and transient, over the stress poses",
                        f"holding {hold[1]['checked_hold']['depth_mm']:.2f} mm ({hold[0].replace('_', ' ')}, "
                        f"{hold[1]['checked_hold']['pair']}); transient {tr[1]['checked']['depth_mm']:.2f} mm "
                        f"({tr[0].replace('_', ' ')})", "<= 1 mm holding, <= 2 mm transient (body v3 plan: pads and skin "
                        "compress a few mm)", fe + " (stress)",
                        "ok" if hold[1]["checked_hold"]["depth_mm"] <= 1 and tr[1]["checked"]["depth_mm"] <= 2 else "warn",
                        kind="descriptive", refs=[DESIGN], replay=sc_replay))
        ex = max(st.items(), key=lambda kv: kv[1]["excluded_growth"]["depth_mm"])
        rows.append(row(G, "Pairs left unchecked (the axial chain, the muscle-coupled thumb) do not drift deeper",
                        "growth of excluded non-adjacent pairs over the stress poses",
                        f"{ex[1]['excluded_growth']['depth_mm']:.1f} mm ({ex[0].replace('_', ' ')}, "
                        f"{ex[1]['excluded_growth']['pair']})", "<= 2 mm (plan)", fe + " (stress)",
                        "ok" if ex[1]["excluded_growth"]["depth_mm"] <= 2 else "warn", kind="descriptive", refs=[DESIGN],
                        note="The clavicle-clavicle pair is excluded (axial chain) and the thumb's metacarpal-index pairs "
                             "are muscle-coupled; Neck1-clavicle is now soft-checked (it grew 47 mm unchecked before)."))
    if grid:
        g = grid["grid"]
        n15 = sum(1 for c in g if c["force_N"] > 15)
        mx = max(g, key=lambda c: c["force_N"])
        rows.append(row(G, "With the elbow forward, the arm moves freely past the trunk",
                        f"{len(g)}-pose grid (shoulder flexion 0-45, abduction -10..20, rotation -20..40, elbow 40-100 "
                        f"deg): cells with more than 15 N of arm-trunk force", f"{n15} of {len(g)} (max "
                        f"{mx['force_N']:.0f} N, {mx['raw_mm']:.1f} mm raw at flexion {mx['flex']}, abduction "
                        f"{mx['abd']})", "design target: the arm moves past the trunk at tissue-level force",
                        rel((SMPLX / "colliders2") / "arm_trunk_grid.json"), "warn" if n15 else "ok", kind="descriptive", refs=[DESIGN],
                        note="All of them have the elbow at the side (abduction <= 10, flexion <= 15, or abduction -10): "
                             "the commanded forearm lies 30-55 mm inside the lower belly, so it is the servo pushing at "
                             "above-human stiffness into a target inside the body. The upper arm against chest and waist "
                             "stays at tissue level over the whole grid; the cup reach arrives with 3.0 N."))
    for r in func_rows(("selfpen.",), G):
        sid = r["source"].rsplit("(", 1)[-1].rstrip(")")
        extra = []
        pose = sid.split(".")[1] if sid.count(".") >= 2 else ""
        reach = _fget(f"selfpen.{pose}.reach")
        if any(k in sid for k in ("forearm_across_belly", "press_belly")) and r["verdict"] in ("warn", "fail"):
            extra.append(f"May partly be the servo pushing towards a target it cannot reach: the wrist / elbow end "
                         f"{reach['ours'] if reach else '?'} from their targets, so the arm keeps pressing at its "
                         f"stiffness.")
        if (pose == "arms_crossed" and reach and sid.endswith(("raw_overlap", "skin_depth"))
                and _num(reach["ours"]) is not None and _num(reach["ours"]) > 100):
            r["verdict"] = "gap"
            extra.append(f"Not validated: the suite's IK does not reach the arms-crossed pose (the hands end "
                         f"{reach['ours']} from their targets), so this overlap is not a measurement of the intended "
                         f"contact (the previous page showed it as ok).")
        r["note"] = "; ".join(x for x in (r["note"], " ".join(extra)) if x)
        rows.append(r)
    rows += wrist_rows(G)
    if rows:
        rows[0]["note"] = "; ".join(x for x in (rows[0]["note"], SELFPEN_ARTEFACT) if x)
    return rows


def wrist_rows(G: str) -> list[dict]:
    """Hand vs its own forearm at the wrist, before / after the wrist-clearance fix
    (results/body_v3/smplx/wrist_selfcol/; ON by default, colliders.FOREARM_WRIST_CLEAR)."""
    b, c = _load(SMPLX / "wrist_selfcol" / "wrist_base.json"), _load(SMPLX / "wrist_selfcol" / "wrist_wrist_clear.json")
    if not (b and c):
        return []
    def summ(d):
        st = d["sweep"]["sides"]["Right"]["states"]
        n_in = sum(1 for v in st.values() if v["checked_in_contact"])
        dep = max(v["max_checked_depth_mm"] for v in st.values())
        mind = min(v["min_checked_distance_mm"] for v in st.values())
        pr = (d.get("probe") or {}).get("rows") or []
        fmax = max((r["force_max_N"] for r in pr), default=0.0)
        f45 = [r for r in pr if r["target"] == [-45, 0.0] or r["target"] == [-45, 0]]
        return n_in, dep, mind, fmax, pr
    nb, db, mb, fb, pb = summ(b)
    nc, dc, mc, fc, pc = summ(c)
    worst_b = max(pb, key=lambda r: r["force_max_N"]) if pb else {}
    fs = dated(SMPLX / "wrist_selfcol" / "wrist_base.json") + "; " + dated(SMPLX / "wrist_selfcol" / "wrist_wrist_clear.json")
    return [row(G, "A palm does not touch its own forearm anywhere in the healthy wrist range",
                "kinematic sweep of wrist flexion -70..80 x deviation -20..30 deg (5 deg grid, four finger states, both "
                "hands) for checked hand-vs-forearm contacts; force probe with the wrist driven by its own servo",
                f"after the fix (default): no contact anywhere (closest {mc:.1f} mm), probe {fc:.0f} N at every "
                f"target; before: contact in {nb} of 4 finger states (up to {db:.1f} mm), a false extension stop "
                f"26-65 deg inside the 70 deg range, probe up to {fb:.0f} N (the wrist stopped at "
                f"{worst_b.get('reached', ['?'])[0]} of {worst_b.get('target', ['?'])[0]} deg)",
                "ranges flexion 80 / extension 70 / radial 20 / ulnar 30 (AAOS, the model's limits); everyday use up to "
                "60 extension / 54 flexion / 17 radial / 40 ulnar (Ryu et al. 1991); a hand does not touch its own "
                "forearm inside them", fs, "ok" if nc == 0 and fc < 1 else "fail", kind="validated",
                refs=[U("Ryu, Cooney, Askew, An & Chao 1991, J Hand Surg Am 16(3):409-419",
                        "verified from the abstract; not in references.json")],
                note="Before (preset v3 until 21:13): the ring metacarpal's capsule (a palm body with its own CMC joint, "
                     "so checked against the forearm) met the round end of the forearm's distal capsule, which reached "
                     "23.5 mm into the carpus: a false extension stop 26-65 deg inside the range (an ADL left-hand wrap "
                     "logged 204-223 N there). Fix (geometry, not an exclusion): the forearm's two distal capsules end "
                     "at the wrist plane; every pair stays checked (same pair set, excludes and margins). Cost: the "
                     "skin's last ring before the wrist crease is 9.6 mm outside the forearm's colliders (forearm fit "
                     "0.94-0.96 -> 0.87-0.90 within 3 mm). The relaxed-hand knee lift moved 112 -> 108 deg with it (a "
                     "known regression).")]


SELFPEN_ARTEFACT = ("The functional suite's reach IK now starts from fixed seeds (the commanded via-front posture and two "
                    "generic reach postures), not from the simulated arm state, and in the hand poses rejects solutions "
                    "that put the upper arm's skin more than 5 mm into the trunk's (its colliders are carved under the "
                    "arm). Before this fix the wrist-clearance forearm sent the IK to another posture (shoulder flexion "
                    "-21, abduction -8, wrist flexion 42) and hand-on-chest / press-chest failed at 33 / 37 mm of skin "
                    "depth: a harness posture, not a contact change (driven to the same posture, both forearms give "
                    "identical numbers). With the fix the hand poses give the same verdicts with either forearm.")


def _grasp_summary():
    return _load(cup_results() / "summary.json")


TUNED_SEEDS, HELD_SEEDS = tuple(range(0, 6)), tuple(range(10, 16))
CUP_CONDITIONS = (
    "What this demo is: a scripted controller (hoigenbench/validation/cup_of_water.py) that is closed-loop on the "
    "simulator's exact state: the glass's pose and velocity, the water particles and per-contact normal forces (the "
    "observation every policy under test gets, not a person's senses); the grasp posture comes from an offline kinematic "
    "planner on the hand's own model with hand-set floors (thumb pad azimuth -145 +- 5 deg, height 50-75 mm, CMC flexion "
    ">= 30, rim clearance 12 mm), so the thumb's place is a planner constraint met, not an emergent grasp; the closure "
    "follows a fixed schedule and the release adds a scripted 25 deg radial swing of the thumb (added after seed 4 "
    "pinched the glass); the glass is the 100 mm validation glass (691 particles, 0.39 kg, box-ring wall, backing "
    "cylinder removed), not drink_water's 80 mm cup; seeds differ by +-1 cm of glass position and +-5 % timing; the "
    "controller was tuned on seeds 0-5, seeds 10-15 are held out; contact friction acts with MuJoCo's noslip pass "
    "(10 iterations, required by the contact model).")


def _cup_dirs() -> list[str]:
    return [d.split(":")[0] for d in CUP_VARIANTS_RAW]


def _cup_runs(d: str) -> list[dict]:
    """grasp3 summary rows of a viewer directory name (v3p_ns10_wrap -> variant 'v3+wrap')."""
    name = re.sub(r"^v3p_ns\d+_", "v3+", d)
    s = _grasp_summary() or {}
    return sorted([r for r in s.get("runs", []) if r.get("variant") == name and not r.get("error")],
                  key=lambda r: int(r["seed"]))


def _by_set(runs: list[dict]) -> tuple[list, list]:
    return ([r for r in runs if int(r["seed"]) in TUNED_SEEDS], [r for r in runs if int(r["seed"]) in HELD_SEEDS])


def _rng(xs, nd=1) -> str:
    xs = [x for x in xs if x is not None]
    return f"{min(xs):.{nd}f}-{max(xs):.{nd}f}" if xs else "-"


def _two(runs: list[dict], f, nd=1) -> str:
    """'tuned 0-5: a-b; held-out 10-15: c-d' of a per-run number."""
    t, h = _by_set(runs)
    return "; ".join(x for x in ((f"tuned seeds 0-5: {_rng([f(r) for r in t], nd)}" if t else ""),
                                  (f"held-out seeds 10-15: {_rng([f(r) for r in h], nd)}" if h else "")) if x)


def _succ(rs: list[dict]) -> str:
    return f"{sum(bool(r['success']) for r in rs)} of {len(rs)}"


def cup_rows(idx: dict) -> list[dict]:
    """The cup of water on the current tree (grasp3): the unregulated C-approach wrap (the main replay) and the same
    wrap with the grip regulator (hoigenbench/skills/grip.py), each on the controller's tuning seeds 0-5 and held-out
    seeds 10-15, reported separately."""
    G = "Cup of water: a full glass held by contact friction (thumb on the body of the glass)"
    rows: list[dict] = []
    dirs = _cup_dirs()
    main_d = dirs[0] if dirs else "v3p_ns10_wrap"
    reg_d = next((d for d in dirs if "gskl" in d), None)
    M, Rg = _cup_runs(main_d), (_cup_runs(reg_d) if reg_d else [])
    fg = dated(cup_results() / "summary.json")
    if not M:
        rows.append(row(G, "The seated hand grasps, lifts, tilts and sets down a full glass by contact friction",
                        "cup_of_water --grasp wrap on SMPL-X v3", None, "every run, no spill", fg, "pending",
                        kind="descriptive", refs=[DESIGN]))
        return rows
    links = replay_links(idx, [f"cup_of_water_s{i}" for i in TUNED_SEEDS + HELD_SEEDS])
    lk_main = [l for l in links if main_d.replace("_", "-") in l["hash"] and "gskl" not in l["hash"]]
    lk_reg = [l for l in links if reg_d and reg_d.replace("_", "-") in l["hash"]]
    g2 = _load(SMPLX / "grasp2" / "summary.json") or {}
    old_of = lambda name: [r for r in g2.get("runs", []) if r.get("variant") == name and not r.get("error")]
    o_main, o_reg = old_of("v3+wrap"), old_of("v3+wrap_gskl")
    before = lambda rs, f: f"before the wrist flip (grasp2, 17:29-18:32): {f(rs)}" if rs else None
    rows.append(row(G, "What the cup demo is, and what it is not", "the conditions of every cup row below",
                    f"{len(M)} runs of the unregulated wrap and {len(Rg)} with the grip regulator, on the current tree",
                    "-", "hoigenbench/validation/cup_of_water.py; hoigenbench/validation/grasp_wrap.py; " + fg, "info",
                    kind="descriptive", refs=[DESIGN], note=CUP_CONDITIONS + " (Known gaps: Cup demo.)"))
    aud = _cup_audits(M + Rg)
    rows.append(row(G, "Nothing glues the glass to the hand", "no-glue audit of every compiled model before the run "
                    "(welds, equalities, mocap, hidden colliders, explicit pairs, gravity compensation, assist) and a "
                    "runtime guard (no applied force on the glass or its water on any tick; the parameters that could "
                    "hold it unchanged from the audit to the end)",
                    (f"static audit passed in {sum(a[0] for a in aud)} of {len(aud)} runs, runtime guard in "
                     f"{sum(a[1] for a in aud)} of {len(aud)}") if aud else PENDING, "none allowed",
                    "hoigenbench/validation/cup_of_water.py audit(), model_fingerprint(); " + fg,
                    "ok" if aud and all(a[0] and a[1] for a in aud) else ("pending" if not aud else "fail"),
                    kind="descriptive", refs=[DESIGN], replay=lk_main[:1],
                    note="The runtime guard is new (the audit was a promise about the model, not about "
                         "the run). The fingertip pads' friction follows its load law every step by design; the hand-"
                         "glass contacts are the skin's (fingertip mu 0.6-1.5 by load, palm and body skin 1.0)."))
    sp_ = lambda rs: max((r.get("spilled_end") or 0) for r in rs) if rs else 0
    for d, rs, lk, lab, olds in ((main_d, M, lk_main, "unregulated grip (the main replay)", o_main),
                                 (reg_d, Rg, lk_reg, "with the grip regulator", o_reg)):
        if not rs:
            continue
        t, h = _by_set(rs)
        okv = all(r["success"] for r in rs) and sp_(rs) == 0
        rows.append(row(G, f"The seated hand grasps, lifts, carries, tilts and sets down a full glass ({lab})",
                        "success (lifted ~245 mm, held 3 s, carried through a 25 deg tilt, set down upright, released) "
                        "and water spilled; slip of the glass in the palm over hold + carry",
                        "; ".join(x for x in ((f"tuned seeds 0-5: {_succ(t)}" if t else ""),
                                               (f"held-out seeds 10-15: {_succ(h)}" if h else "held-out seeds: not run"))
                                  if x) + f"; max {sp_(rs)} particles out; slip {_two(rs, lambda r: r['slip_mm'], 2)} mm",
                        "every run, no spill (the task's own criterion)", fg,
                        "ok" if okv else ("warn" if sum(not r["success"] for r in rs) <= 1 else "fail"),
                        kind="descriptive", refs=[DESIGN], replay=lk[:2],
                        note=((before(olds, lambda o: f"{_succ(o)} (seeds {', '.join(str(r['seed']) for r in sorted(o, key=lambda r: int(r['seed'])))}), "
                                                      f"slip {_rng([r['slip_mm'] for r in o], 2)} mm") + ". ")
                              if olds else "") + ("6 of 6 on the tuning seeds was reached after one release fix on those seeds; the held-out "
                              "seeds were not used for any choice. " if "main" in lab else
                              "The regulator was tuned on seed 0, then run on seeds 0-5 and held-out 10-15. It runs at "
                              "its floor: every channel at the 5 % effort floor and its target depth at the -0.5 bound, "
                              "so the glass creeps (slip above) and slip reflexes fire (4-6 per run). ")
                             + "See 'What the cup demo is' for the conditions."))
    tz = [r["thumb_z"] for r in M if r.get("thumb_z")]
    if tz:
        rows.append(row(G, "The thumb is on the body of the glass, not the rim", "thumb contact height above the glass "
                        "base and azimuth from the palm contact through hold + carry; share of the thumb's force within "
                        "8 mm of the rim (unregulated wrap)",
                        f"{_rng([t['distal_mean'] for t in tz])} mm up on the 100 mm glass (lowest "
                        f"{_rng([t['lowest_min'] for t in tz])} mm), at {min(t['distal_az_from_palm_deg'] for t in tz):.0f} "
                        f"to {max(t['distal_az_from_palm_deg'] for t in tz):.0f} deg from the palm; on the body "
                        f"{100 * min(t['on_body_frac'] for t in tz):.0f} % of the time, rim-force share "
                        f"{max(t['rim_force_share'] for t in tz):.0f}",
                        "the planner's constraint: thumb pad on the body, 50-75 mm up, ~-145 deg "
                        "from the palm; not a human measurement", fg,
                        "ok" if max(t["rim_force_share"] for t in tz) < 0.05 else "fail", kind="descriptive",
                        refs=[DESIGN],
                        note="A planner constraint being met, not an emergent grasp. The thumb's "
                             "proximal phalanx carries most of its share; the pad itself 1-2 N. With the grip regulator "
                             "the thumb's distal phalanx leaves the glass (the proximal phalanx and thenar keep the "
                             "thumb's force, still on the body)."))
    for rs, lab in ((M, "unregulated"), (Rg, "with the grip regulator")):
        palm = [r["palm_carry"] for r in rs if r.get("palm_carry") is not None]
        if not palm:
            continue
        rows.append(row(G, f"The palm carries part of the load, as in a wrap grasp ({lab})", "palm normal force during "
                        "the carry", _two(rs, lambda r: r.get("palm_carry")) + " N",
                        "palm in contact in a natural cup grasp (a description; no force measurement)", fg,
                        "ok" if min(palm) > 1.0 else "fail", kind="descriptive", refs=[DESIGN],
                        note=("" if lab == "unregulated" else "The regulated grip loses the palm in the carry (with and "
                              "without the wrist fix): the glass is carried by the thumb's proximal phalanx and the "
                              "fingers.")))
    tm = [r.get("thumb_margins", {}) for r in M]
    if tm and tm[0]:
        rows.append(row(G, "The thumb works inside its range, not on a joint stop", "smallest distance of each thumb joint "
                        "from its limit in the hold (unregulated wrap)", "palmar abduction "
                        f"{_rng([t['cmc_abd'] for t in tm])} deg from its limit (the planner's 6 deg wall) on "
                        f"{100 * max(r.get('thumb_near_limit', 0) for r in M):.0f} % of the hold; CMC radial "
                        f"{min(t['cmc_flex'] for t in tm):.0f}, pronation {min(t['cmc_opp'] for t in tm):.0f}, MCP "
                        f"{min(t['mcp_flex'] for t in tm):.0f}, IP {min(t['ip_flex'] for t in tm):.0f} deg of margin",
                        "people are near the end of palmar abduction on a glass this size (55 of 61.2 +- 4.4 deg palmar abduction, Barakat "
                        "2013), not on a stop that carries the squeeze", fg, "ok", kind="descriptive",
                        refs=[R("barakat2013_thumb_rom")],
                        note="Palmar abduction sits on the planner's wall by design; the stop is 5 deg further."))
    for rs, lab, kind_ in ((M, "unregulated", "validated"), (Rg, "with the grip regulator", "calibrated")):
        g = [r.get("grip_over_slip_mu") for r in rs if r.get("grip_over_slip_mu")]
        if not g:
            continue
        rows.append(row(G, f"The grip is as light as a person's: safety margin ({lab})", "total hand normal force / the "
                        "force that would just prevent slip (sum of mu_i F_i with the pads' load-dependent mu), mean over "
                        "the hold", _two(rs, lambda r: r.get("grip_over_slip_mu")) + "x",
                        f"{GRIP_SLIP_BAND[0]:g}-{GRIP_SLIP_BAND[1]:g}x: a safety margin of ~20-50 % of the employed grip "
                        "force", fg, "fail" if min(g) > GRIP_SLIP_BAND[1] else ("ok" if max(g) <= GRIP_SLIP_BAND[1] else "warn"),
                        kind=kind_, refs=[R("grip_safety_margin")], flags=["grip"],
                        note=(f"{min(g) / GRIP_SLIP_BAND[1]:.1f}-{max(g) / GRIP_SLIP_BAND[0]:.1f}x people's margin: the "
                              "lowest this open-loop controller allows (the thumb settles at 10-13 N whatever its "
                              "effort, reacting the fingers' squeeze)." if lab == "unregulated" else
                              "Calibrated: the regulator aims at 1.35x (inside the band); the result is set by the grip "
                              "floor (body.GRIP_MIN 0.05 of the flexion caps, 8 N on the glass with the targets past "
                              "contact), not by the goal: still ~2x people's margin.")))
    for rs, lab in ((M, "unregulated"), (Rg, "with the grip regulator")):
        gl = [r["grip_over_load"] for r in rs if r.get("grip_over_load") is not None]
        if not gl:
            continue
        v = "ok" if GF_LF_BAND[0] <= min(gl) and max(gl) <= GF_LF_BAND[1] else (
            "fail" if min(gl) > GF_LF_BAND[1] or max(gl) < GF_LF_BAND[0] else "warn")
        rows.append(row(G, f"Grip force over load force matches people lifting a light object ({lab})",
                        "grip force / load force (weight + inertia), mean over the hold",
                        _two(rs, lambda r: r.get("grip_over_load"), 2),
                        f"{GF_LF_BAND[0]:g}-{GF_LF_BAND[1]:g} on ~0.3 kg objects (Flanagan & Wing 1997 medians; "
                        "Ebner-Karestinos 2016, 290 g)", fg, v, kind="validated",
                        refs=[R("grip_load_ratio_measured")], flags=["grip"],
                        note=(f"{min(gl) / GF_LF_BAND[1]:.1f}-{max(gl) / GF_LF_BAND[0]:.1f}x people's GF/LF." if lab == "unregulated" else
                              "Near the top of people's band, partly above it; the regulator does not aim at GF/LF (its "
                              "goal is the safety margin), so this is a check. With impedance v4 (built, not on) the "
                              "same regulator reaches 2.0-2.1, just under the band.")))
    cp = [r["closure_peak"] for r in M if r.get("closure_peak")]
    if cp:
        gN = [r["grip_N"] for r in M]
        rows.append(row(G, "Closing on the glass is a squeeze, not an impact", "peak normal forces between the close and "
                        "lift events (60 Hz samples of the 2 ms contacts) against the steady grip (unregulated wrap)",
                        f"closure peak total {_rng([c['total'] for c in cp])} N (thumb {_rng([c['thumb'] for c in cp])}, "
                        f"palm {_rng([c['palm'] for c in cp])} N) vs a steady grip of {_rng(gN)} N",
                        "no impact-dominated event", fg,
                        "ok" if max(c["total"] for c in cp) <= 1.3 * max(gN) else "warn", kind="descriptive",
                        refs=[DESIGN],
                        note="The hand arrives at < 0.1 m/s and the targets sit 0.08 rad past contact. At these speeds "
                             "the 2 ms step reads within 0-40 % of the converged peak, even on a faceted wall (impacts "
                             "study); the earlier '~3x its ground truth' was a fast tap, not this closure."))
    return rows


CUP_VARIANTS: tuple = ()        # set by --cup-variants: summary.json variant names ("v3+wrap", ...) and viewer dirs
CUP_VARIANTS_RAW: list = []     # --cup-variants as given ("v3p_ns10_wrap", "v3p_ns10_wrap_gskl:0,10", ...)
CUP_RESULTS_SET: Path | None = None   # --cup-results (the cup runs' root: summary.json, <dir>/<seed>/metrics.json)
BODY_ROOT_SET: Path | None = None     # --body-root (the body-check bundles)


def cup_results() -> Path:
    """The cup runs' root: --cup-results, else grasp3 (the current tree's runs), else grasp2."""
    if CUP_RESULTS_SET is not None:
        return CUP_RESULTS_SET
    return SMPLX / "grasp3" if (SMPLX / "grasp3" / "summary.json").exists() else SMPLX / "grasp2"


def body_root() -> Path:
    """The body-check bundles: --body-root, else viewer2/data (re-recorded on the current tree), else viewer/data."""
    if BODY_ROOT_SET is not None:
        return BODY_ROOT_SET
    v2 = SMPLX / "viewer2" / "data"
    return v2 if (v2 / "index.json").exists() else SMPLX / "viewer" / "data"


# ==================================================================================================================
# closing: known gaps (each with its number and where it comes from), what is not modelled, what is not measured
# ==================================================================================================================
def known_gaps() -> list[dict]:
    """Every open gap stated in the design notes and the evidence corrections, with its number.
    Numbers that the page measures are read from the same files as the rows."""
    f = {r["id"]: r for r in ((_func() or {}).get("rows") or [])}
    fv = lambda i, d="?": (f.get(i) or {}).get("ours", d)
    fsj = _load(SMPLX / "functional" / "seat_smplx_v3.json") or {}
    s40, s36, s44 = (fsj.get(k) or {} for k in ("seat_040", "seat_036", "seat_044"))
    ev = _load((SMPLX / "colliders2") / "eval_hull.json") or {}
    grid = _load((SMPLX / "colliders2") / "arm_trunk_grid.json") or {}
    n15 = sum(1 for c in grid.get("grid", []) if c["force_N"] > 15)
    st = ev.get("stress") or {}
    arm = max(st.items(), key=lambda kv: kv[1]["arm_trunk_raw"]["depth_mm"]) if st else None
    tilt = (s40.get("pose") or {}).get("pelvis_tilt_deg")
    k3 = ((_load(SMPLX / "dynamics" / "imp4" / "v3_impedance_suite.json") or {}).get("impedance", {}).get("push", {})
          .get("s1.0") or {})
    sj = _load(SMPLX / "strength" / "smplx_v1_1_neutral.json") or {}
    ratios = [(n_["source"], n_["sim_over_norm"]) for r in sj.get("isometric", []) for n_ in r["norms"]
              if n_.get("sim_over_norm") is not None]
    har = [x for x in ratios if x[0].startswith("HAR")]
    ind = [x for x in ratios if not x[0].startswith("HAR")]
    inside = lambda L: sum(1 for x in L if 0.8 <= x[1] <= 1.2)
    rom_p = next(iter(sorted(body_root().glob("*/rom/bundle.json"))), None) if body_root().exists() else None
    rom = (_load(rom_p) or {}).get("summary", {}) if rom_p else {}
    G = []

    def gap(area, text, source):
        G.append({"area": area, "gap": text, "source": source})

    gap("Joint stiffness", "On the default body, servo kp at full co-contraction (s = 1) is above people's: shoulder 250 vs "
        "~95, elbow 150 vs ~50, ankle 300 vs ~120 N m/rad (wrist 40 inside 20-45). At the endpoint a horizontal 20 N push "
        f"towards the body moves the hand {k3.get('steady_disp_mm', 45.5):.1f} mm "
        f"({k3.get('endpoint_stiffness_N_per_m', 440):.0f} N/m) against a derived 33-125 N/m in posture and 116-193 during "
        "movement: 2.3-13x stiffer. Impedance v4 (people's kp + an internal-model feed-forward) fixes this and is built "
        "but NOT on: held loads then sag 3-6 cm at s = 1 until the policy corrects, the ADL skills tuned on the stiff arm "
        "fail on it, and it changes scores.", "docs/CONTRACT.md sections 10.4 and 10.5 (impedance v4)")
    gap("Resting on supports", "Limbs are weightless at the default stiffness. With s >= 0.4 gravity compensation is "
        "min(s, 1) and the setpoint does not yield, so at s = 1 a forearm rests on the table with "
        f"{fv('support.forearm_on_table.s1')}, a palm with {fv('support.palm_on_table.s1')} and a hand on the thigh with "
        f"{fv('support.hands_on_thighs.s1')}. Every controller in the repo sends s >= 0.7; the relaxed regime (s < 0.4, "
        f"palm {fv('support.palm_on_table.s0.2')}, forearm {fv('support.forearm_on_table.s0.2')}) is opt-in and no demo "
        "on this page uses it.", "functional support rows")
    gap("Resting on supports", "The Policy API's stiffness advice conflicts with the body: API.md 4.5 advises s 0.4-0.7 "
        "for placing, but at s 0.6 (gravity compensation 0.6) the arm drops onto the table (forearm 182 N, 20-30 mm "
        "sag). This misleads the model under test. Either the body changes (v4 decouples gravity from s) or the "
        "advice does: open.", "evidence corrections (ADL grasp, transport and reach "
        "harness notes)")
    gap("Resting on supports", f"Relaxed hands resting on the thighs at the start carry {fv('support.hands_on_thighs.start')} "
        f"each against a derived 9-16 N; left at ctrl = q at s = 0.2: {fv('support.hands_on_thighs.s0.2')}. The relaxed "
        "yield (LEAK_TAU 0.3 s, LEAK_S_MAX 0.4) and gravity compensation min(s, 1) are calibrations; the physiological "
        "mechanism is open.", "docs/CONTRACT.md section 10.4; functional support rows")
    gap("Strength", f"With the hands resting on the thighs and the arms relaxed, the seated knee lift reaches "
        f"{fv('motion.strength.knee_lift_hands_on_s0.2')} (112 before the wrist-clearance flip; >= 110 wanted, warn band "
        f"100-110; kept at its threshold and marked xfail in the tests); at the default s = 1 it is "
        f"{fv('motion.strength.knee_lift_hands_on_s1')} (the arm's command props the thigh). The deep-flexion floor of the "
        "hip flexors (0.40) is a functional calibration with no verified torque source.",
        "docs/CONTRACT.md section 10.4; strength rows")
    gap("Strength", f"The isometric comparison is partly circular: {len(har)} of {len(ratios)} comparisons are against "
        f"Harbo 2012, the regression the caps were scaled with (inside the band by construction). Against the "
        f"{len(ind)} independent norms {inside(ind)} are within 0.8-1.2 ({100 * inside(ind) / max(len(ind), 1):.0f} %, "
        "below the row's 75 %): neck 1.27-1.34 and forearm rotation 1.35-1.45 too strong, shoulder abduction at 60 deg "
        "0.73. Several caps have no verified source.", "strength rows")
    gap("Strength", "Grip squeezes 0.66-0.75 of the 446 N Jamar norm. The dynamometer's scripted thumb poses were "
        "written for hand v2; on hand v3 one placement wedges (486 N, left out), so the preset hand's grip rests on two "
        "placements.", "strength rows; results/body_v3/smplx/strength/")
    gap("Sitting", (f"Seated pelvis tilt {tilt:.1f} deg posed, {s40.get('pelvis_tilt_settled_deg')} deg settled, against "
                    "people's +18.3 deg from standing (Endo 2012); the hull pelvis lets the buttocks reach the pan at a "
                    "smaller tilt.") if tilt is not None else "Seated pelvis tilt below Endo 2012's +18.3 deg.",
        "functional seat rows")
    gap("Sitting", "The seated load split is calibrated at drink_water's 0.40 m seat only. At 0.36 m it is "
        f"{(s36.get('pct') or {}).get('buttocks', '?')} / {(s36.get('pct') or {}).get('thighs', '?')} / "
        f"{(s36.get('pct') or {}).get('feet', '?')} %, 10-17 points off Drummond's single posture (no reference at that "
        f"height); at 0.44 m the pose solver stops at its 55 deg hip floor ({(s44.get('pct') or {}).get('buttocks', '?')} / "
        f"{(s44.get('pct') or {}).get('thighs', '?')} / {(s44.get('pct') or {}).get('feet', '?')} %, pelvis tilted 30 deg). "
        "The pelvis poke-out at the seated pose (the pose that matters) is not measured.",
        "functional seat rows")
    gap("Self-contact", f"With the elbow at the side, {n15} of {len(grid.get('grid', []))} elbow-forward grid poses "
        "press the forearm on the lower belly with more than 15 N (up to 207 N, 29 mm raw): the commanded forearm lies "
        "30-55 mm inside the body and the servo pushes at above-human stiffness (16:40, before the wrist flip).",
        "colliders2/arm_trunk_grid.json")
    over = [r for i, r in f.items() if i.startswith("selfpen.") and i.endswith((".raw_overlap", ".skin_depth"))
            and r["verdict"] in ("warn", "fail") and "arms_crossed" not in i]
    if over:
        gap("Self-contact", "Raw arm-trunk overlaps above the 15-20 mm tissue references in the functional reaches: "
            + "; ".join(f"{r['id'].split('.')[1].replace('_', ' ')} {r['id'].split('.')[2].replace('_', ' ')} {r['ours']}"
                        for r in over) + ". The forearm laid across the belly may partly be the servo pushing towards a "
            f"target it cannot reach (the wrist ends {fv('selfpen.forearm_across_belly.reach')} from it).",
            "functional selfpen rows")
    if arm:
        gap("Self-contact", f"Driven at full effort into the trunk (stress set), the arm reaches "
            f"{arm[1]['arm_trunk_raw']['depth_mm']:.1f} mm raw ({arm[0].replace('_', ' ')}), past the 30 mm tissue "
            "thickness: MuJoCo's impedance saturates beyond its width, so the bone end is capped and the force there is "
            "the servo's.", "colliders2/eval_hull.json")
    rc = ev.get("reach") or {}
    sh, ac = ((rc.get(k) or {}).get("arm_trunk_raw", {}).get("depth_mm") for k in ("reach_opposite_shoulder",
                                                                                  "reach_arms_crossed"))
    gap("Self-contact", f"Two self-contact protocols disagree on the same poses: hand to the opposite shoulder "
        f"{_fmt(sh)} mm (the collider fit's IK reach, 16:40) vs "
        f"{fv('selfpen.hand_to_opposite_shoulder.raw_overlap')} (the functional suite, tonight); arms crossed "
        f"{_fmt(ac)} mm vs not reached at all (the suite's IK ends "
        f"{fv('selfpen.arms_crossed.reach')} from the pose). Neither is the reach a policy will make; the page cannot "
        "say which a policy will see.", "functional self-penetration rows")
    if rom.get("pen_checked"):
        gap("Self-contact", f"The rom replay (every joint 25 deg past each end, seated) drives the "
            f"{rom['pen_checked']['where']} pair {rom['pen_checked']['max']:.1f} mm raw into each other and the excluded "
            f"{(rom.get('pen_excl_raw') or {}).get('where')} pair {(rom.get('pen_excl_raw') or {}).get('max', 0):.1f} mm; "
            "its row reports only the joint-limit excess.", "range-of-motion bundle; " + rel(rom_p))
    gap("Self-contact", "The arm-vs-trunk tissue law and its checks share one source (Remus 2024): no independent belly "
        "compression datum. Fingers interlock at rest (Ring1-Pinky1, Index1-Thumb2: holes in the self-collision set); "
        "the clavicle-clavicle pair stays excluded (grows up to 18 mm).",
        "evidence corrections (collider fit, final)")
    gap("Colliders", "No region reaches the design target of 95 % of skin within +-3 mm. The chest and spine are carved to keep "
        "out of the moving arm (front chest contact surface 0.714, 28 % late); torso poke-out p99 4.6 mm, pelvis 15.9 mm "
        "at the T-pose. The thighs were not refitted: thigh-top contact surface 59 % within 3 mm, 40 % of it more than "
        "3 mm outside the colliders (late contact), and every hand-on-thigh, cup-on-thigh and forearm-on-lap number "
        "rests on them. Since the wrist-clearance flip the skin's last ring before the wrist crease is 9.6 mm outside "
        "the forearm's colliders.", "docs/CONTRACT.md section 10.5 (colliders); collider fit rows")
    m3 = _load(SMPLX / "w5_preset_v3" / "joint_limits.json")
    nn = _neck_note(m3) if m3 else ""
    gap("Joint ranges", "Joint ranges are boxes on Euler hinges: the shoulder's abduction is capped at 85 deg by the "
        "Cardan singularity, the T-pose (abduction 90) is outside its own range, and the ER limit and torque-angle terms "
        "are written in those Euler angles. The clavicle has two hinges and no scapula." + (" " + nn if nn else ""),
        "results/body_v3/smplx/w5_preset_v3/joint_limits.json")
    gap("Joint speeds", f"The thumb CMC step's time to 90 % is {fv('motion.step.thumb_cmc+40.t90')}; elbow extension "
        f"peaks at {fv('motion.step.elbow_ext-60.peak_speed')} against 500-700 deg/s; the index MCP 60 deg in 0.25 s lags "
        "10.4 % with the feed-forward; the fingers, toe and ankle keep most of their inertia as armature (numerical).",
        "docs/CONTRACT.md section 10.4; functional motion rows")
    gap("Fingertip", "A fingertip tap on a rigid surface peaks at 23.9 N at the benchmark's step and 18.9 N converged "
        "against people's 2.32 +- 1.14 N (Jindrich 2003): 8x. The cause is the finger's effective mass (0.058 kg vs "
        "0.0067 physical: the armature is a numerical aid sized for the 2 ms step). Impedance v4 brings it to 7.2 N at "
        "2 ms: still ~3x. Closing it needs dt <= 0.25 ms (8x the cost).", "results/body_v3/smplx/impacts/; "
        "results/body_v3/smplx/dynamics/imp4/")
    gap("Contact accuracy", "At the 2 ms step a fingertip tap on a rigid surface reads 26-53 % above the converged "
        "answer, a smooth light object is shoved 3.7x too far, and sinks into skin read 10-16 % shallower. The faceted "
        "box-ring walls that wedged the fingertip (cup median 74 N, worst 1921 N) are replaced by smooth hulls in "
        "drink_water's cup and bottle, but the cup-of-water validation glass keeps its box ring. dt 0.5 ms (opt-in) is "
        "within ~10-20 % at 3.7-3.8x the cost.", "impact rows; results/objects/bottle_v2/README.md")
    gap("Fingertip", "The pad has no sideways bulge beyond its 9-point ring; its area is held at the 5 N value above 5 N "
        "(159 vs 184 mm^2 at 10 N); the palm pads keep mu 1.0 (no fingerpad data applies to them).",
        "docs/CONTRACT.md sections 10.3 and 10.5 (contact)")
    gap("Friction", "Static = kinetic; no moisture, sweat, occlusion or contact-time dependence (on glass at 0.2 N mu "
        "rises 0.23 -> 3.1 over ~23 s: Pasumarty via Adams). Body and palm skin keep mu 1.0, above dry skin's 0.25-0.9 "
        "on smooth plastic. Material-dependent friction is built but switched off (no effect on today's objects).",
        "docs/CONTRACT.md sections 10.3 and 10.5 (contact)")
    gap("Body skin", "Forearm and upper-arm tissue laws are partly derived (no load-depth curve found); no measured drop "
        "of a light object on the forearm or hand exists (a linear estimate gives 15-35 N); indenter size changes "
        "apparent stiffness up to 5x (Wei 2017). Feet, head, neck, clavicles and the back of the hand keep their "
        "contact; the backrest is stiffer than lumbar tissue.", "docs/CONTRACT.md section 10.5 (contact)")
    gap("Holding", "The 10 s power-hold rig's scripted grasp (written for hand v2) does not close on hand v3, the "
        "preset's hand: the hold is measured on hand v2 with the preset's options, and holding on hand v3 is shown only "
        "by the cup of water. The legacy 400 g seated probe (c000, hand v1) reads 5.24 mm against its 5 mm limit "
        "(xfail).", "results/body_v3/smplx/contact3/real_hand.json")
    gap("Cup demo", "The cup of water is a scripted, closed-loop controller on the simulator's exact state (glass pose "
        "and velocity, particles, per-contact forces: the observation every policy gets, not a person's senses), with an "
        "offline kinematic planner whose hand-set floors place the thumb, a scripted release (added after a tuning-seed "
        "failure), a fixed closure schedule, on the 100 mm validation glass (box-ring wall, no backing cylinder), not "
        "drink_water's 80 mm cup. Seeds 0-5 were used to tune it; seeds 10-15 are held out and reported separately; the "
        "seeds differ by +-1 cm and +-5 % timing only.", "cup-of-water rows")
    M = _cup_runs(_cup_dirs()[0]) if _cup_dirs() else []
    Rg = next((_cup_runs(d) for d in _cup_dirs() if "gskl" in d), [])
    if M:
        gap("Cup grasp", f"Unregulated, the cup grip is {_rng([r['grip_over_load'] for r in M])}x the load (GF/LF) "
            f"against people's 2.2-3.1, and {_rng([r['grip_over_slip_mu'] for r in M])}x the slip limit against "
            "1.25-2x." + (f" With the grip regulator GF/LF is {_rng([r['grip_over_load'] for r in Rg], 2)} (near the "
                          f"top of people's band) but the safety margin is still "
                          f"{_rng([r['grip_over_slip_mu'] for r in Rg])}x: the 5 % grip floor, not the goal, sets it; "
                          f"the glass creeps {_rng([r['slip_mm'] for r in Rg])} mm in the hand and the palm carries "
                          f"{_rng([r['palm_carry'] for r in Rg])} N in the carry." if Rg else ""),
            "hoigenbench/validation/grasp_wrap.py, hoigenbench/skills/grip.py; grasp3/summary.json")
        gap("Cup grasp", "Still not human-like in the wrap: the free glass wobbles 4-7 deg while the fingers close "
            "(people's glasses do not move before lift-off); the closure is a 0.7 s stop at the glass; palmar abduction "
            "sits on the planner's 6 deg wall; the index finger is a passenger (1.7-1.9 N); the thumb's proximal "
            "phalanx, not its pad, carries the thumb's share. The planner is multi-modal (the cache key pins the "
            "solution in use).", "hoigenbench/validation/grasp_wrap.py")
    gap("Object physics", "On bottle neck v2 (drink_water's bottle since 19:40) a free cap SET DOWN on the mouth 2-3.5 mm "
        "off or cocked 0-4 deg catches the thread by itself within 0.6-1.3 s with no hand (the self-centring motion "
        "meets the 8 deg clockwise catch rule; the thread-start proxy is frictionless). A real cap does not "
        "self-engage: re-cap results should not be relied on until the catch needs a deliberate clockwise twist or the "
        "proxy gets friction. Also: at 3-4 N per tip the hand slips 10-50 % of a twist "
        "stroke vs 2 % in the object rig.", "evidence corrections (ADL seat harness notes)")
    gap("Provenance", "Some files on this page predate the latest default-physics change (the wrist-clearance flip at "
        "21:13) and were not re-run: the collider fit metrics, stress set, reaches and arm-trunk grid (16:40), "
        "the body-skin drops (16:09), the 0.40 m seat record (16:40), the static pad probe (15:04; the functional contact "
        "rig re-run tonight reproduces it), the dynamics rigs (16:03-17:29; the step / lag table re-verified after "
        "the v4 fix). Each row cites its file with the time; the provenance card lists every file with its "
        "simulator-source hash where one was recorded.", "provenance card")
    gap("Body build", "SMPL-X's neck is split into two links at the neck-head midpoint; the CMC joints and weights are "
        "synthesized and the little finger was straightened 36 deg; the subject is both-sex means at age 30.",
        "hoigenbench/sim/smplx_body.py")
    gap("drink_water", "No SMPL-X drink_water score is shown here; the ADL controllers are being retuned for the wrist "
        "fix and the smooth-walled objects.", "tasks/drink_water/task.yaml")
    for i, g in enumerate(G, 1):
        g["n"] = i
    return G


NOT_MODELLED = [
    "Bones are rigid links. Soft tissue is contact compliance only: spring-mounted fingertip and palm pads, region tissue "
    "laws on the forearm, upper arm, thigh, shin and trunk, and the seat tissue under the pelvis and thighs. Nothing "
    "deforms visibly; colliders are capsules and (trunk) convex pieces fitted to the rest, seated and arms-down skins.",
    "No muscles: each joint is a PD servo with a torque cap scaled to this body's profile (Harbo 2012 regressions on "
    "c000's constants). No lines of action, force-length / force-velocity beyond the caps' factors, co-contraction or "
    "fatigue.",
    "Passive joint resistance is a fitted exponential at the ends of the range (Silder 2007 for the legs, a generic term "
    "elsewhere); ligaments, joint translation and the scapula's gliding are not modelled (the clavicle has two hinges).",
    "Friction: one coefficient per contact at a time (static = kinetic). The fingertip's follows its load; everything "
    "else is 1.0. No moisture, sweat or contact-time dependence; liquids are frictionless particles.",
    "One body: the stock SMPL-X neutral model at betas 0 (both sexes averaged, age 30). No population spread.",
    "The page shows colliders only: SMPL-X's licence forbids redistributing its meshes, so no skin is drawn for the "
    "SMPL-X runs, and the convex trunk pieces (derived from the SMPL-X skin) are drawn as display proxies: ellipsoids "
    "with each piece's volume, centre and second moments. The physics used the pieces themselves.",
    "The body checks are open-loop motions and scripted grasps in simulation; nothing here is compared with motion "
    "capture of people doing the same task, and none of it is a clinical validation.",
]


def _tally(rows: list[dict]) -> dict:
    return {v: sum(1 for r in rows if r["verdict"] == v) for v in VERDICTS}


def _kinds(rows: list[dict]) -> dict:
    return {k: sum(1 for r in rows if r.get("kind") == k) for k in KINDS}


_SRC_RE = re.compile(r"(results/[\w./+=-]+\.(?:json|md))(?! \(written)")


def _date_sources(rows: list[dict]) -> None:
    """Every results/... file a row cites gets its write time."""
    for r in rows:
        r["source"] = _SRC_RE.sub(lambda m: dated(ROOT / m.group(1)), r.get("source", ""))


def argument(idx: dict) -> dict:
    q1, q2 = q1_rows(idx), q2_rows(idx)
    _date_sources(q1 + q2)
    pend = [r["claim"] for r in q1 + q2 if r["verdict"] == "pending"]
    return {
        "intro": "Two claims, each argued from measurements on the simulated body (the stock SMPL-X neutral model at "
                 "betas 0, body v3) against published measurements of people. The body is preset v3 as a policy gets it "
                 f"on 2026-11-13 night (simulator sources {sim_hash_now()}): the wrist-clearance forearm is on; "
                 "impedance v4 (people's joint stiffness) is built and off, and is shown in its own row, not as the "
                 "body. Most rows were re-run on these sources; rows whose files predate the last default-physics change "
                 "carry the file's time, and the provenance card lists every file with its time and recorded hash. Every "
                 "row gives our number, the reference band, the references with their verification level, a verdict and "
                 "the kind of claim: calibrated rows agree by construction and are not evidence; validated rows "
                 "compare with human data that was not used to set the model; derived rows rest on our own arithmetic "
                 "or a placeholder band; descriptive rows say what the model does, with no human comparison. Where the "
                 "model falls short, the shortfall is in the same row and in the known gaps at the end. Tuned and "
                 "held-out seeds are reported separately. The earlier SOMA-X subject c000 (or the model before a change) "
                 "is shown beside it where that helps.",
        "kinds": KINDS, "levels": LEVELS,
        "questions": [
            {"id": "q1", "title": "Is the body realistic?", "tally": _tally(q1), "kinds": _kinds(q1),
             "framing": "Size, proportions and mass distribution against ANSUR II and de Leva 1996; joint ranges (as "
                        "Euler boxes) and how hard the body can push into them; joint speeds, tracking, stiffness and "
                        "strength against people (the stiffness option that would match people is built and shown, not "
                        "on); colliders that follow the skin, with their tails; and sitting, calibrated at one seat and "
                        "reported out of sample.",
             "rows": q1},
            {"id": "q2", "title": "Will contacts be modelled accurately?", "tally": _tally(q2), "kinds": _kinds(q2),
             "framing": "Fingertip friction that falls with load, compliance, torsion and contact patch against skin "
                        "tribology; fingertip taps against people and the 2 ms step against its converged answer; holding "
                        "under load; limbs resting their weight on supports (and why they do not at the default "
                        "stiffness); tissue-like body skin under drops and impacts; raw self-contact with nothing "
                        "subtracted, including the wrist fix; and a glass of water held by contact friction, unregulated "
                        "and with a grip regulator, on tuning and held-out seeds.",
             "rows": q2, "charts": q2_charts()},
        ],
        "closing": {"id": "known-gaps", "title": "Known gaps, what is not modelled, what is not measured",
                    "gaps": known_gaps(), "items": NOT_MODELLED, "pending": pend},
    }


def q2_charts() -> list[dict]:
    """Curves for Q2 from the fingertip pad rig: torsion, compression and contact area vs normal force, the SMPL-X pad
    now (dynamic) and before today (static), against the literature bands."""
    ring, cross, _ = _pad_rows()
    lit = (_load((SMPLX / "contact2") / "pad_probe.json") or {}).get("literature", {})
    charts = []
    if not ring:
        return charts
    tor = lit.get("torsion", {}).get("du_bois_2023", [])
    if tor:
        Fs = [F for F in sorted(ring) if ring[F].get("mu_rot_mm")]
        charts.append({"caption": "Fingertip torsion (torque / normal force, mm) against normal force: calibrated to du "
                                  "Bois de Dunilac 2023", "x_label": "normal force (N)", "y_label": "mm", "x_log": True,
                       "series": [{"label": "people, du Bois de Dunilac 2023 (glass, +-1 SD)", "x": [c["F"] for c in tor],
                                   "y": [c["mu_rot_mm"] for c in tor], "lo": [c["lo1_mm"] for c in tor],
                                   "hi": [c["hi1_mm"] for c in tor], "kind": "ref"},
                                  {"label": "SMPL-X v3 pad (final)", "x": Fs, "y": [ring[F]["mu_rot_mm"] for F in Fs],
                                   "kind": "v3"},
                                  {"label": "static pad before today", "x": [F for F in sorted(cross) if cross[F].get("mu_rot_mm")],
                                   "y": [cross[F]["mu_rot_mm"] for F in sorted(cross) if cross[F].get("mu_rot_mm")],
                                   "kind": "v2"}]})
    wu = lit.get("force_displacement", {}).get("wu2003_band", [])
    if wu:
        Fs = [F for F in sorted(ring) if F <= 10]
        charts.append({"caption": "Fingertip pad compression against normal force: calibrated to Wu et al. 2003",
                       "x_label": "normal force (N)", "y_label": "mm", "x_log": True,
                       "series": [{"label": "people, Wu et al. 2003 (band of the fits)", "x": [w["F"] for w in wu if w["F"] <= 10],
                                   "y": [0.5 * (w["lo_mm"] + w["hi_mm"]) for w in wu if w["F"] <= 10],
                                   "lo": [w["lo_mm"] for w in wu if w["F"] <= 10], "hi": [w["hi_mm"] for w in wu if w["F"] <= 10],
                                   "kind": "ref"},
                                  {"label": "SMPL-X v3 pad (final)", "x": Fs, "y": [ring[F]["compression_mm"] for F in Fs],
                                   "kind": "v3"},
                                  {"label": "static pad before today", "x": Fs, "y": [cross[F]["compression_mm"] for F in Fs if F in cross],
                                   "kind": "v2"}]})
    db = lit.get("area", {}).get("du_bois_2023", [])
    if db:
        Fs = [F for F in sorted(ring) if 0.5 <= F <= 10]
        charts.append({"caption": "Contact area against normal force: calibrated to du Bois de Dunilac 2023 (gross area "
                                  "on glass)", "x_label": "normal force (N)", "y_label": "mm^2", "x_log": True,
                       "series": [{"label": "people, du Bois de Dunilac 2023", "x": [c["F"] for c in db],
                                   "y": [c["area_mm2"] for c in db], "lo": [c["lo_mm2"] for c in db],
                                   "hi": [c["hi_mm2"] for c in db], "kind": "ref"},
                                  {"label": "SMPL-X v3 pad (final)", "x": Fs, "y": [ring[F]["area_mm2"] for F in Fs],
                                   "kind": "v3"},
                                  {"label": "static pad before today", "x": Fs, "y": [cross[F]["area_mm2"] for F in Fs if F in cross],
                                   "kind": "v2"}]})
    return charts


# ==================================================================================================================
# detail cards (one per workstream; the claim rows above cite the same files)
# ==================================================================================================================
def ev_colliders() -> dict | None:
    m, e = _col_entry()
    if not e:
        return None
    reg, seat, ad, con = e["regions"], e["seated"], e["armsdown"], e.get("contact", {})
    rows = []
    for key, lab in (("pelvis", "pelvis (T-pose; fitted seated)"), ("torso", "torso (T-pose)"), ("head", "head, neck"),
                     ("arm", "arm"), ("legs", "legs"), ("feet", "feet"), ("hand", "hand (+-1.5 mm)")):
        r = reg.get(key)
        if not r:
            continue
        lu = r["link_union"]
        rows.append([lab, pct(lu["within"]), lu["rms_mm"], lu["p95_abs_mm"], round(100 * lu["frac_outside_gt10mm"], 1),
                     lu["max_outside_mm"], r["poke_out"]["p99_mm"], r["poke_out"]["max_mm"]])
    for k in ("70", "80"):
        for part in ("pelvis", "thighs"):
            r = seat.get(k, {}).get(part)
            if r:
                rows.append([f"{part}, seated {k} deg", pct(r["within"]), r["rms_mm"], r["p95_abs_mm"],
                             round(100 * r["frac_outside_gt10mm"], 1), r["max_outside_mm"], "-", "-"])
    for part in ("trunk", "arm"):
        r = ad.get("pooled", {}).get(part)
        if r:
            rows.append([f"{part}, arms down", pct(r["within"]), r["rms_mm"], r["p95_abs_mm"],
                         round(100 * r["frac_outside_gt10mm"], 1), r["max_outside_mm"], "-", "-"])
    crow = [[k, pct(v["within"]), round(100 * v.get("frac_out_gt3mm", 0), 1), round(100 * v.get("frac_in_gt3mm", 0), 1),
             v["rms_mm"], v["max_outside_mm"]] for k, v in con.items()]
    fs = (m.get("fit_summary") or {}).get("subjects", {}).get("smplx/v1_1/neutral", [])
    brow = [[x["row"], round(100 * x["before"], 1), round(100 * x["after"], 1)] for x in fs if x["before"] != x["after"]]
    return {
        "id": "colliders", "title": "Colliders fitted to the skin (convex trunk, capsules elsewhere)", "status": "warn",
        "claim": "SMPL-X neutral: the trunk is 46 convex pieces split from the skin until each stands at most 2 mm out "
                 "of it (HULL_VERSION 5), carved to keep out of the moving arm; every other link is capsules fitted to "
                 "the skin. The seated pelvis now follows the skin (95.6 % within +-3 mm), the back 92.6 %; the chest "
                 "lost fit to the arm carving, and no region reaches the design target of 95 % everywhere. The tails and the sign "
                 "are in the table: collider poke-out (false early contact) and skin left outside (late contact).",
        "metrics": [{"label": "Plan target", "value": "95 % of skin within +-3 mm of its own link's colliders (hand +-1.5 "
                     "mm); poke-out p99 <= 3 mm", "status": ""},
                    {"label": "Display", "value": "the trunk pieces are drawn as display proxies (ellipsoids with each "
                     "piece's volume, centre and second moments): their vertices derive from the SMPL-X skin and may not "
                     "be published", "status": ""}],
        "tables": [{"caption": "Fit per region, SMPL-X neutral (final colliders): % within the tolerance, RMS and p95 of "
                               "|skin - collider| (mm), % of skin more than 10 mm outside the colliders and the largest gap "
                               "(late contact), collider surface outside the skin p99 / max (mm; early, false contact)",
                    "columns": ["region (skin pose)", "within %", "RMS mm", "p95 |err| mm", "> 10 mm out %",
                                "max out mm", "poke-out p99 mm", "poke-out max mm"], "rows": rows,
                    "target_col": 1, "target": 95},
                   {"caption": "Contact surfaces in the pose they touch in: % within +-3 mm (hand 1.5), % > 3 mm late (skin "
                               "outside the colliders) and early (collider outside the skin)",
                    "columns": ["surface", "within %", "late %", "early %", "RMS mm", "max out mm"], "rows": crow}]
        + ([{"caption": "Capsule trunk (this morning) -> convex trunk (final), % within tolerance",
             "columns": ["row", "capsules %", "convex pieces %"], "rows": brow}] if brow else []),
        "sources": [src("Fit metrics (final)", rel((SMPLX / "colliders2") / "hull" / "metrics.json")),
                    src("Capsule trunk for comparison", rel((SMPLX / "colliders2") / "capsule" / "metrics.json")),
                    src("Write-up", "docs/CONTRACT.md section 10.5 (colliders)"),
                    src("Fitter", "hoigenbench/sim/colliders.py (tools/colliders_report.py)")],
    }


def _dyn_final() -> tuple[dict | None, str]:
    """The dynamics rig on the final preset v3 (with the neck armature floor) when present; its stress tests live in
    the earlier v3 file (the floor touches only the neck and head hinges)."""
    d = SMPLX / "dynamics"
    f = d / "neutral_v3_dynpreset_neckfloor.json"
    if not f.exists():
        f = d / "neutral_v3_dynv3.json"
    m = _load(f)
    if m is not None and "stress" not in m:
        m = {**m, "stress": (_load(d / "neutral_v3_dynv3.json") or {}).get("stress", {})}
    return m, rel(f)


def ev_dynamics() -> dict | None:
    (d3, fdyn), d2 = _dyn_final(), _load((SMPLX / "dynamics") / "neutral_v3_dynv2.json")
    if not d3:
        return None
    st2 = (d2 or {}).get("steps", {})
    refs = d3.get("refs", {})
    f = lambda x, nd=0: "-" if x is None else round(x, nd) if nd else round(x)
    rows = []
    for k, s in d3["steps"].items():
        b = st2.get(k, {})
        rf = refs.get(s.get("ref"), {})
        band = rf.get("peak_deg_s")
        rows.append([k, f(b.get("peak_speed")), f(b.get("t90_realised_s"), 3), f(s.get("peak_speed")),
                     f(s.get("t90_realised_s"), 3), f"{band[0]:g}-{band[1]:g}" if band else "-", rf.get("status", "")])
    trk = [[k, round(d3["track"][k]["max_lag_pct"], 1), round(d3["track_no_ff"][k]["max_lag_pct"], 1),
            round((d2 or {}).get("track", {}).get(k, {}).get("max_lag_pct", float("nan")), 1),
            round(d3["track"][k]["overshoot_pct"], 1)] for k in d3["track"]]
    sx = d3.get("stress", {})
    return {
        "id": "dynamics", "title": "Joint dynamics: speed, lag, stability", "status": "warn",
        "claim": "Dynamics v3 (in preset v3) makes each servo a first-order loop with a human time constant, sizes the "
                 "armature as a numerical aid per joint instead of a uniform 0.02 kg m^2, adds velocity and acceleration "
                 "feed-forward in env.step, and relaxes the setpoint below stiffness 0.4 so limbs settle onto supports. "
                 "Fingers went from 5x too fast to human speeds; wrist and forearm from 4x too slow. The open gap: kp at "
                 "full co-contraction stays above people's, and the hand's endpoint is 2.5-7.5x stiffer than a person's in "
                 "the tested direction.",
        "metrics": [{"label": "Stability at dt 2 ms (swings, 4.5 m/s impact, full-effort fist, quiet hold)",
                     "value": ", ".join(f"{k}: {'finite' if v.get('finite') else 'NOT FINITE'}, {v.get('warnings', 0)} "
                                        f"warnings" for k, v in sx.items()), "status": "ok"
                     if all(v.get("finite") and not v.get("warnings") for v in sx.values()) else "fail"},
                    {"label": "Endpoint stiffness at s = 1 (20 N horizontal push on the hand)", "value": "440 N/m vs a "
                     "derived 33-125 N/m (posture) / 116-193 N/m (movement) in the push's direction: 2.3-13x stiffer",
                     "status": "fail"},
                    {"label": "Impedance v4 (built, NOT on)", "value": "endpoint 92 N/m steady, 107 N/m at 0.2 s; lag "
                     "0.9-5.9 %; held 0.3 / 0.6 kg sag 31 / 64 mm until corrected; tap 7.2 N at 2 ms; ADL bottle 0 / 3 "
                     "(skills tuned on v3)", "status": ""}],
        "tables": [{"caption": "Steps on the free right arm: peak speed (deg/s) and time to 90 % of the realised change "
                               "(s), dynamics v2 -> v3, against the human band used by the rig (maximal efforts)",
                    "columns": ["step", "v2 deg/s", "v2 t90 s", "v3 deg/s", "v3 t90 s", "human deg/s", "reference status"],
                    "rows": rows},
                   {"caption": "Minimum-jerk tracking at 60 Hz: max lag in % of the amplitude, dynamics v3 with the "
                               "feed-forward, v3 servo alone, v2; overshoot %",
                    "columns": ["movement", "v3 + feed-forward", "v3 servo alone", "v2", "overshoot %"], "rows": trk}],
        "sources": [src("Rig results", fdyn + ", " + rel((SMPLX / "dynamics") / "neutral_v3_dynv2.json")
                        + " (v2); stability: " + rel((SMPLX / "dynamics") / "neutral_v3_dynv3.json")),
                    src("Push test", rel((SMPLX / "dynamics") / "push_kp1_vs_human.json")),
                    src("Write-up and references", "docs/CONTRACT.md section 10.4; "
                                                   "hoigenbench/sim/joint_dynamics.py")],
    }


def ev_strength() -> dict | None:
    sj = _load(SMPLX / "strength" / "smplx_v1_1_neutral.json")
    if not sj:
        return None
    rows = []
    for r in sj["isometric"]:
        norms = "; ".join(f"{n['source'].split(' ')[0]} {n['Nm']:.1f} ({n['sim_over_norm']:.2f})" for n in r["norms"]
                          if n.get("sim_over_norm") is not None) or "no verified norm"
        rows.append([f"{r['label']} ({r['angle_deg']:g})", round(r["actuator_Nm"], 1), norms])
    g = sj.get("grip", {})
    g2 = (_load(SMPLX / "strength" / "smplx_v1_1_neutral_grip_hand_v2.json") or {}).get("grip") or {}
    rb = sj.get("rig_body") or {}
    return {
        "id": "strength", "title": "Strength for this body's profile", "status": "warn",
        "claim": "Caps = c000's constants x Harbo 2012's regression ratio for this body's age, height and mass (30 y, "
                 "172.5 cm, 76 kg, both sexes); fingers by Mathiowetz 1985's grip norms. Re-run on the current tree "
                 f"(rig on preset {rb.get('preset', '?')}: hand {rb.get('isometric_hand', '?')}, dynamics "
                 f"{(rb.get('options') or {}).get('dynamics', '?')}): the Harbo comparisons agree by construction; 16 of "
                 "23 independent norms fall within 0.8-1.2 (warn); grip 0.66-0.75 of the Jamar norm.",
        "metrics": [{"label": "Grip, hand v3 (three placements)", "value": ", ".join(
                        f"{t['squeeze_N']:.0f}" for t in g.get("trials", [])) + " N vs 446 N (both sexes 30-34); a trial "
                     "above 1.3x the median is a wedge", "status": "warn"},
                    {"label": "Grip, hand v2 (the protocol's hand)", "value": f"{g2.get('squeeze_N', 0):.0f} N",
                     "status": "warn"}],
        "tables": [{"caption": "Isometric rig: active torque (N m) and the norms at this profile (sim / norm)",
                    "columns": ["test (angle, deg)", "SMPL-X N m", "norms (sim / norm)"], "rows": rows}],
        "sources": [src("Isometric and grip rigs", dated(SMPLX / "strength" / "smplx_v1_1_neutral.json")),
                    src("Grip on hand v2", dated(SMPLX / "strength" / "smplx_v1_1_neutral_grip_hand_v2.json")),
                    src("The 14:58 record", rel(SMPLX / "strength" / "smplx_v1_1_neutral_before_2026-11-13T1458.json")),
                    src("Write-up", "docs/CONTRACT.md section 10.4")],
    }


def ev_contact() -> dict | None:
    ring, cross, s2 = _pad_rows()
    if not ring:
        return None
    pp = (s2.get("pad_probe") or {}).get("smplx/v1_1/neutral", {})
    sm = pp.get("ring9", {}).get("summary", {})
    smc = pp.get("cross7", {}).get("summary", {})
    rows = [[F, ring[F]["compression_mm"], cross.get(F, {}).get("compression_mm", "-"), round(ring[F]["area_mm2"]),
             round(cross.get(F, {}).get("area_mm2", 0)) or "-", ring[F].get("slip_ratio") or "-",
             ring[F].get("mu_rot_mm") or "-", cross.get(F, {}).get("mu_rot_mm") or "-"] for F in sorted(ring)]
    cf = (_load(SMPLX / "contact3" / "real_hand.json") or {}).get("configs") or {}
    return {
        "id": "contact", "title": "Fingertip contact: progressive pulp, load-dependent friction, growing patch",
        "status": "ok",
        "claim": "The v3 fingertip pad is now a 9-point ring whose radius follows du Bois de Dunilac's area law, on a "
                 "progressive pulp fitted to Wu 2003, with sliding friction mu(F) = 1.43 F^-0.345 (0.6-1.5) derived from "
                 "du Bois's torsion and area. Torsion, compression and area are calibrated; the friction at light load "
                 "agrees with an independent source (Andre 2011 via Adams 2013) at both loads it has.",
        "metrics": [{"label": "Inside the reference bands (final / static pad before today)",
                     "value": "; ".join(f"{k}: {sm.get(k)} / {smc.get(k)}" for k in sm), "status": "ok"},
                    {"label": "Real hand, 10 s hold of a 68 mm cylinder (re-run tonight)", "value": "; ".join(
                        f"{name}: " + ", ".join(f"{k} {v['slip_hold_mm']:.2f} mm (grip {v['grip_N']:.0f} N)"
                                                 for k, v in (c.get("hold_10s") or {}).items())
                        for name, c in cf.items()), "status": "warn"}],
        "tables": [{"caption": "SMPL-X index pad on a plate: compression (mm), area (mm^2), slip ratio, torsion (mm); final "
                               "dynamic pad vs the static 7-point pad of this morning",
                    "columns": ["F (N)", "compression", "before", "area", "before", "slip ratio", "torsion mm",
                                "torsion before"], "rows": rows}],
        "sources": [src("Rigs", dated((SMPLX / "contact2") / "summary.json") + ", " + dated((SMPLX / "contact2") / "pad_probe.json")),
                    src("Real-hand hold and tripod, re-run", dated(SMPLX / "contact3" / "real_hand.json")),
                    src("Write-up", "docs/CONTRACT.md sections 10.3 and 10.5 (contact)"),
                    src("Model", "hoigenbench/sim/contact_model.py, hoigenbench/sim/pads.py")],
    }


def ev_skin() -> dict | None:
    s = _load((SMPLX / "skin") / "summary.json")
    if not s:
        return None
    rows = []
    for k, v in s.get("drops", {}).items():
        b, n = v.get("baseline", {}), v.get("new", {})
        rows.append([k.replace("_", " "), f"{b.get('peak_N', 0):.0f} -> {n.get('peak_N', 0):.0f}",
                     f"{b.get('sink_max_mm', 0):.1f} -> {n.get('sink_max_mm', 0):.1f}",
                     f"{b.get('sink_rest_mm', 0):.2f} -> {n.get('sink_rest_mm', 0):.2f}",
                     f"{b.get('restitution', 0):.2f} -> {n.get('restitution', 0):.2f}"])
    laws = [[k, v["k0_N_per_mm"], v["r_s_mm"], v["h_mm"], v.get("sink_at_1.96N_mm")] for k, v in s.get("tissue_laws", {}).items()]
    return {
        "id": "skin", "title": "Body skin by region: tissue laws, drops, a forearm on the table", "status": "ok",
        "claim": "Forearm, upper arm, thigh, shin and trunk have soft tissue laws F = k0 r_s (exp(r / r_s) - 1) up to the "
                 "tissue thickness (trunk, thigh, shin from measurements; forearm and upper arm partly derived), heavily "
                 "damped, compensated for MuJoCo's effective-mass scaling (one law for light objects, explicit pairs where "
                 "furniture loads the tissue). A dropped 0.2 kg ball no longer rebounds from the thigh; a resting forearm "
                 "compresses millimetres instead of 0.02 mm.",
        "metrics": [{"label": "Status", "value": s.get("status", ""), "status": ""},
                    {"label": "No-glue audit of the cup scene with the new pairs", "value": "passes" if (s.get("cup_audit")
                     or {}).get("ok") else "fails", "status": "ok" if (s.get("cup_audit") or {}).get("ok") else "fail"}],
        "tables": [{"caption": "Drops from 10 cm, default skin -> region skin: peak force (N), max sink (mm), rest sink "
                               "(mm), restitution", "columns": ["drop", "peak N", "sink mm", "rest mm", "restitution"],
                    "rows": rows},
                   {"caption": "Tissue laws (k0 N/mm, r_s mm, thickness h mm; sink under 1.96 N at the object law)",
                    "columns": ["region", "k0", "r_s", "h", "sink at 1.96 N mm"], "rows": laws}],
        "sources": [src("Results", rel((SMPLX / "skin") / "summary.json") + ", " + rel((SMPLX / "skin") / "cup_bounce.json")),
                    src("Write-up", "docs/CONTRACT.md section 10.5 (contact)")],
    }


def ev_selfcol() -> dict | None:
    ev = _load((SMPLX / "colliders2") / "eval_hull.json") or {}
    st, rc = ev.get("stress") or {}, ev.get("reach") or {}
    if not st:
        return None
    rows = [[p.replace("_", " "), r["checked_hold"]["depth_mm"], r["checked"]["depth_mm"], r["arm_trunk_raw"]["depth_mm"],
             r["arm_trunk_raw"]["pair"], r["excluded_growth"]["depth_mm"]] for p, r in st.items()]
    rr = []
    for p, r in rc.items():
        it = "; ".join(f"{x['pair']} {x['dist_mm']:.1f} mm" for x in r.get("intent", []))
        rr.append([p.replace("_", " "), r["arm_trunk_raw"]["depth_mm"], r["arm_trunk_raw"]["pair"], it])
    return {
        "id": "selfcol", "title": "Self-contact: raw overlaps, stress set, reaches", "status": "warn",
        "claim": "Arm vs trunk follows the measured abdominal tissue law (Remus 2024) with bone at 30 mm, instead of flat "
                 "55-126 mm allowances; only the resting forearm's start overlap with the pelvis (6.3 mm) and Spine1 (5.4 "
                 "mm) is allowed. All numbers here are raw collider overlaps (mj_geomDistance), nothing subtracted. "
                 + SELFPEN_ARTEFACT + " The remaining forearm-across-belly / press-belly overlaps may partly be the "
                 "servo pushing towards an unreachable target (IK residual ~60 mm).",
        "tables": [{"caption": "Full-effort stress poses: rigid checked pairs while holding / transient (mm), raw arm-trunk "
                               "overlap (mm) and pair, growth of excluded pairs (mm)",
                    "columns": ["pose", "rigid hold", "rigid transient", "arm-trunk raw", "pair", "excluded growth"],
                    "rows": rows},
                   {"caption": "IK-planned and scripted reaches: raw arm-trunk overlap and the intended contacts' distance "
                               "(negative = pressing in)", "columns": ["reach", "arm-trunk raw mm", "pair", "intended contacts"],
                    "rows": rr}],
        "sources": [src("Stress set and reaches", rel((SMPLX / "colliders2") / "eval_hull.json")),
                    src("Elbow-forward grid", rel((SMPLX / "colliders2") / "arm_trunk_grid.json")),
                    src("Functional reaches", rel(SMPLX / "functional" / "summary.md")),
                    src("Write-up", "docs/CONTRACT.md section 10.5 (colliders, self-collision)")],
    }


def ev_seat() -> dict | None:
    ev = _load((SMPLX / "colliders2") / "eval_hull.json") or {}
    sl = _load(SMPLX / "seat_load.json")
    if not sl:
        return None
    rows = []
    for k, lab in (("seat36", "0.36 m (out of sample)"), ("seat", "0.40 m (calibrated)"), ("seat44", "0.44 m (out of sample)")):
        x = ev.get(k)
        if x:
            p, po = x["pct_body_weight"], x["pose"]
            rows.append([lab, p["buttocks"], p["thighs"], p["feet"], round(po["hip_flexion_deg"]["Right"], 1),
                         round(po["pelvis_tilt_deg"], 1), x["sink_mm"]["buttocks"], x["sink_mm"]["thighs"]])
    rows.append(["Drummond 1982 (one posture)", 41, 42, "17 (derived)", "-", "+18.3 from standing (Endo 2012)",
                 "16.5-21.4 (Al-Dirini)", "-"])
    return {
        "id": "seat", "title": "Sitting: load split, sink, posture", "status": "warn",
        "claim": "The pelvis / thigh tissue acts only through explicit pairs with the seat pan. The split at drink_water's "
                 "0.40 m seat is calibrated (start sink 10 mm, buttocks ramp 70 mm); 0.36 and 0.44 m are out of sample "
                 "and have no reference at those heights; the pelvis tilt is short of Endo's.",
        "tables": [{"caption": "% of body weight on buttocks / thighs / feet, hip flexion and pelvis tilt (deg), sink (mm)",
                    "columns": ["seat", "buttocks %", "thighs %", "feet %", "hip deg", "tilt deg", "buttocks sink",
                                "thigh sink"], "rows": rows}],
        "sources": [src("0.40 m", rel(SMPLX / "seat_load.json")), src("0.36 / 0.44 m", rel((SMPLX / "colliders2") / "eval_hull.json")),
                    src("Write-up", "docs/CONTRACT.md section 10.5 (contact: seated soft tissue)")],
    }


def ev_functional() -> dict | None:
    f = _func()
    if not f:
        return None
    from collections import Counter
    by = Counter((r["group"], r["verdict"]) for r in f["rows"])
    groups = sorted({r["group"] for r in f["rows"]})
    rows = [[g] + [by.get((g, v), 0) for v in ("ok", "warn", "fail", "gap", "pending")] for g in groups]
    t = f.get("tally", {})
    return {
        "id": "functional", "title": "Functional realism suite (how the body moves, rests, takes impacts, sits)",
        "status": "warn",
        "claim": f"A permanent suite of {len(f['rows'])} measurements in drink_water's scene against human ranges, SMPL-X v3 "
                 f"with c000 beside it: {t.get('ok', 0)} ok, {t.get('warn', 0)} warn, {t.get('fail', 0)} fail, "
                 f"{t.get('info', 0)} reported only (no reference). Its rows are folded into the two questions above, "
                 "where they carry this page's kinds and references.",
        "tables": [{"caption": "Verdicts per group (the suite's own verdicts; 'gap' = reported only)",
                    "columns": ["group", "ok", "warn", "fail", "reported", "pending"], "rows": rows}],
        "sources": [src("Rows", rel((SMPLX / "functional" / "evidence_functional.json"))), src("Every row", rel(SMPLX / "functional" / "summary.md")),
                    src("Suite", "hoigenbench/validation/functional*.py")],
    }


def ev_provenance() -> dict:
    """Every result file the page read: write time, recorded simulator-source hash, and the default-physics changes made
    after it (SIM_TIMELINE)."""
    rows = provenance_rows()
    n_cur = sum(1 for r in rows if r[3].startswith("current"))
    n_old = sum(1 for r in rows if r[3].startswith("before a default"))
    return {
        "id": "provenance", "title": "Provenance: which physics each file was measured on", "status": "",
        "claim": f"{len(rows)} result files are read for this page. {n_cur} record the current simulator-source hash "
                 f"({sim_hash_now()}); {n_old} SMPL-X results were written before a later change to the default physics "
                 "(listed per file) and were not re-run; the rest are comparisons (c000, before / after studies, the "
                 "v4 option), non-simulation inputs, or files written after the last default change that record no "
                 "hash. "
                 "The re-runs for this version: the functional suite (all groups, three bodies), strength, the real-hand "
                 "hold and tripod, the cup of water (both variants, 24 runs), the body-check replays.",
        "tables": [{"caption": "Changes to the simulator on 2026-11-13 after the morning's body (time, files, what, "
                               "whether it changes the default physics)",
                    "columns": ["time", "files", "what", "default physics"],
                    "rows": [[t.replace("T", " "), f_, w, "yes" if d_ else "no"] for t, f_, w, d_ in SIM_TIMELINE]},
                   {"caption": "Result files read by the page",
                    "columns": ["file", "written", "simulator-source hash recorded", "status",
                                "default-physics changes after it"], "rows": rows}],
        "sources": [src("Hash", "hoigenbench/validation/functional.py source_hash() (hoigenbench/sim/**/*.py)"),
                    src("Builder", "tools/build_viewer_site.py SIM_TIMELINE, provenance_rows()")],
    }


def ev_impacts() -> dict | None:
    ev, s = _impact_events()
    if not ev:
        return None
    rows = []
    for name, e in ev.items():
        b = e.get("by_dt") or {}
        cell = lambda d: (f"{b[d]['peak_fir500_N']:.1f} N, {b[d]['pen_max_mm']:.2f} mm" if d in b else "-")
        rows.append([name, cell("2.0"), cell("1.0"), cell("0.5"), cell("0.2"), e.get("reference", "")])
    return {
        "id": "impacts", "title": "Impact forces against the physics step (and people's taps)", "status": "warn",
        "claim": "Each event runs on one compiled drink_water scene (SMPL-X neutral, preset v3, no water) with only the "
                 "step changed; dt 0.2 ms is the converged numerical reference. No solref in the model is below 4 ms, so "
                 "no stiffness changes with the step. Against people (Jindrich 2003) a converged fingertip tap is 8x too "
                 "hard: the finger's numerical armature, not the step. The faceted cup / bottle walls that caused the "
                 "worst errors are smooth hulls in drink_water now; the cup-of-water glass keeps its box ring. Measured "
                 "on the evening's tree (before the wrist flip and the smooth walls).",
        "tables": [{"caption": "Peak force (500 Hz filtered) and deepest penetration per event at dt 2 / 1 / 0.5 / 0.2 ms",
                    "columns": ["event", "dt 2 ms", "dt 1 ms", "dt 0.5 ms", "dt 0.2 ms (converged)", "reference"],
                    "rows": rows}],
        "sources": [src("Results", dated(SMPLX / "impacts" / "summary.json")),
                    src("Write-up", "docs/CONTRACT.md section 6 (sim_dt)"),
                    src("Rigs", "hoigenbench/validation/impacts.py"),
                    src("Smooth walls", "results/objects/bottle_v2/README.md")],
    }


def _cup_audits(runs) -> list[tuple[bool, bool]]:
    """(static audit ok, runtime guard ok) per run from its metrics.json (a run without the runtime guard: False)."""
    out = []
    for r in runs:
        p_ = Path(r["path"]) if r.get("path") else None
        mm = _load((p_ if p_ and p_.is_absolute() else ROOT / str(p_)) / "metrics.json") if p_ else None
        if mm and "audit" in mm:
            out.append((bool(mm["audit"].get("ok")), bool((mm.get("audit_runtime") or {}).get("ok"))))
    return out


def _plan_images(site: Path) -> list[dict]:
    """The kinematic plan's stills (renders of the capsule hand: allowed on the page)."""
    d = (SMPLX / "grasp2") / "plan_body_t30_z60"
    out = []
    for n, cap in (("plan_front", "front"), ("plan_top", "top"), ("plan_thumb", "thumb side")):
        j = to_jpeg(d / f"{n}.png", site / "evidence" / f"grasp2_{n}.jpg")
        if j:
            out.append({"src": f"evidence/{j.name}", "caption": f"Kinematic plan, {cap}: thumb pad on the body "
                        f"of the glass, 60 mm up (a plan, not a simulation)"})
    return out


def ev_cup(idx: dict, site: Path) -> dict | None:
    dirs = _cup_dirs()
    allr = [(d, r) for d in dirs for r in _cup_runs(d)]
    imgs = _plan_images(site)
    if not allr:
        return None
    rows = [[d.replace("v3p_ns10_", ""), r["seed"], "tuned" if int(r["seed"]) in TUNED_SEEDS else "held out",
             "yes" if r["success"] else "no", r.get("lift_mm"), f"{r['slip_mm']:.2f} / {r['slip_deg']:.2f}",
             r.get("spilled_end"), r.get("grip_N"), r.get("grip_over_load"), r.get("grip_over_slip_mu"),
             r.get("palm_carry"), (r.get("thumb_z") or {}).get("distal_mean", "-"),
             "ok" if (r.get("audit_ok") and r.get("audit_runtime_ok")) else "NO"] for d, r in allr]
    kf = to_jpeg(cup_results() / (dirs[0] if dirs else "v3p_ns10_wrap") / "0" / "keyframes.png",
                 site / "evidence" / "cup_keyframes.jpg", max_kb=220, width=1100)
    if kf:
        imgs = [{"src": f"evidence/{kf.name}", "caption": "Seed 0 of the unregulated wrap, simulated on the current tree "
                 "(unassisted): close, lift, hold, tilted, release, end (collision primitives rendered: capsules and convex hulls; no SMPL-X mesh data)"}] + imgs
    links = []
    for v, info in idx["variants"].items():
        if v.startswith("smplx_"):
            for n, e in info["scenarios"].items():
                if e.get("group") == "Cup of water":
                    links.append({"label": f"{info.get('label', v)}: {e.get('title', n)}", "hash": f"{n}--{v}".replace("_", "-")})
    M = _cup_runs(dirs[0]) if dirs else []
    Rg = next((_cup_runs(d) for d in dirs if "gskl" in d), [])
    tM, hM = _by_set(M)
    tR, hR = _by_set(Rg)
    return {
        "id": "cup", "title": "Cup of water, no glue (thumb on the body of the glass)",
        "claim": f"The seated SMPL-X hand grasps a free 100 mm validation glass of particle water with the C-approach "
                 f"wrap, lifts, carries through a 25 deg tilt and sets it down upright by contact "
                 f"friction (with noslip 10): unregulated grip {_succ(tM)} on the controller's tuning seeds and "
                 f"{_succ(hM)} on held-out seeds; with the grip regulator {_succ(tR)} and {_succ(hR)}. The static audit "
                 f"and the runtime guard find nothing holding the glass. Unregulated, GF/LF is "
                 f"{_rng([r['grip_over_load'] for r in M])} against people's 2.2-3.1; regulated "
                 f"{_rng([r['grip_over_load'] for r in Rg], 2)} (near the top of the band), with the safety margin "
                 f"still ~2x people's. " + CUP_CONDITIONS,
        "status": "warn",
        "tables": [{"caption": "Every run on the current tree: variant (wrap = unregulated, wrap_gskl = grip regulator), "
                               "seed and set, success, lift (mm), slip in the palm (mm / deg), particles out at the end, "
                               "grip force (N), GF/LF, grip over the mu-weighted slip limit (hold), palm force in the "
                               "carry (N), thumb contact height (mm above the base of the 100 mm glass), audit (static "
                               "+ runtime)",
                    "columns": ["variant", "seed", "set", "success", "lift mm", "slip mm / deg", "spilled", "grip N",
                                "GF/LF", "grip / slip (mu)", "palm N", "thumb z mm", "audit"], "rows": rows}],
        "links": links, "images": imgs,
        "sources": [src("Runs", dated(cup_results() / "summary.json")),
                    src("Scenario, audit and runtime guard", "hoigenbench/validation/cup_of_water.py"),
                    src("Planner", "hoigenbench/validation/grasp_wrap.py"),
                    src("Grip regulator", "hoigenbench/skills/grip.py"),
                    src("Before the wrist flip", rel(SMPLX / "grasp2" / "summary.json"))],
    }


def _limits_summary(m: dict) -> dict:
    fe = m["reach_full_effort"]
    wb = max(fe, key=lambda r: r["box_excess_deg"])
    wc = max(fe, key=lambda r: r["coupled_excess_deg"])
    sh = max(fe, key=lambda r: r["short_deg"])
    rr = m["random_reach"][0]
    return {"box": wb, "coupled": wc, "short": sh, "random": rr, "n": len(fe)}


def ev_limits() -> dict | None:
    sm = _load(SMPLX / "w5_preset_v3" / "joint_limits.json") or _load(SMPLX / "w5" / "joint_limits.json")
    cm_ = _load(RES / "w5" / "joint_limits.json")
    m = sm or cm_
    if not m:
        return None
    fallback = sm is None
    a = _limits_summary(m)
    c = _limits_summary(cm_) if (cm_ and not fallback) else None
    ranges = [[r["joint"], f"{r['v2_deg'][0]:g} to {r['v2_deg'][1]:g}", f"{r['v3_deg'][0]:g} to {r['v3_deg'][1]:g}",
               r["literature"], r["source_v3"]] for r in m["ranges"] if r["changed"]]
    coup = [[x["name"], x["note"].split(":")[0], x["note"].split(":", 1)[1].strip() if ":" in x["note"] else "",
             x["source"]] for x in m["couplings"]]
    st = "ok" if max(a["box"]["box_excess_deg"], a["coupled"]["coupled_excess_deg"]) <= 1.0 else "warn"
    vs = lambda key, field: f" (c000 {c[key][field]:.2f})" if c else ""
    metrics = [{"label": f"Full effort into every limit ({a['n']} joint ends"
                         + (", both sides)" if len(m.get("sides", ["R"])) > 1 else ")"),
                "value": f"box {a['box']['box_excess_deg']:.2f} deg ({a['box']['joint']}){vs('box', 'box_excess_deg')}, "
                         f"coupled {a['coupled']['coupled_excess_deg']:.2f} deg{vs('coupled', 'coupled_excess_deg')}",
                "status": st},
               {"label": "Random reachable poses", "value": f"error p95 {a['random']['err_p95_deg']:.2f} deg"
                + (f" (c000 {c['random']['err_p95_deg']:.2f})" if c else "") + ", limits exceeded by "
                f"{max(a['random']['box_excess_deg'], a['random']['coupled_excess_deg']):.2f} deg",
                "status": "ok" if max(a['random']['box_excess_deg'], a['random']['coupled_excess_deg']) <= 1 else "warn"},
               {"label": "Largest shortfall at full effort", "value":
                f"{a['short']['short_deg']:.1f} deg short of {a['short']['limit_deg']:.1f} ({a['short']['joint']}; "
                f"the actuator's cap meets the passive end-range torque: active < passive ROM)"
                + (f"; c000 {c['short']['short_deg']:.1f} deg ({c['short']['joint']})" if c else ""),
                "status": "ok" if a["short"]["short_deg"] <= 2 else "warn"}]
    refs = m.get("joint_refs_deg") or {}
    legs = {k: v for k, v in refs.items() if "hip_abd" in k or "ankle_inv" in k}
    if legs:
        ok = all(v.get("range_unshifted") for v in legs.values())
        metrics.append({"label": "Rest-pose offsets (legs 4 deg abducted at qpos0)", "value":
                        ", ".join(f"{k} starts at {v['qpos0_deg']:g} deg, range {v['range_deg'][0]:g} to "
                                  f"{v['range_deg'][1]:g}" for k, v in sorted(legs.items()) if k.startswith("R_"))
                        + (": anatomical, unshifted" if ok else ": SHIFTED"), "status": "ok" if ok else "fail"})
    rom_p = next(iter(sorted(body_root().glob("*/rom/bundle.json"))), None) if body_root().exists() else None
    rom = _load(rom_p) if rom_p else None
    if rom and not fallback:
        s = rom["summary"]["limit_excess"]
        metrics.append({"label": "Replay rom (25 deg overdrive, dynamic, seated)", "value":
                        f"{s['max']:.2f} deg past ({s.get('where')})",
                        "status": "ok" if s["max"] <= 1 else ("warn" if s["max"] <= 2 else "fail")})
    subj = m["subject"]
    who = (f"{SMPLX_NAME} (sex not set: both-sex means; age {subj['age']:.0f})" if not fallback else
           f"{C000_NAME} (c000: a {subj['age']:.0f}-year-old {subj['sex']})")
    return {
        "id": "limits", "title": "Joint limits" + (" (c000)" if fallback else ""), "status": st,
        "claim": f"{who}: {len(ranges)} ranges follow published norms for the subject's group and {len(coup)} coupled "
                 f"limits act as linear constraints. Pushed at full strength into every limit, no joint goes more "
                 f"than {a['box']['box_excess_deg']:.2f} deg past its range and no coupled limit more than "
                 f"{a['coupled']['coupled_excess_deg']:.2f} deg"
                 + (f" (c000: {c['box']['box_excess_deg']:.2f} / {c['coupled']['coupled_excess_deg']:.2f} deg)." if c
                    else "."),
        "metrics": metrics,
        "tables": [{"caption": "Ranges changed from v2 to v3 for this subject's profile (degrees; right side, the left "
                               "mirrors it)", "columns": ["joint", "v2", "v3", "literature", "source (v3)"],
                    "rows": ranges},
                   {"caption": "Coupled limits (linear in joint angles, MuJoCo fixed tendons)",
                    "columns": ["limit", "rule", "meaning", "source"], "rows": coup}],
        "sources": [src("Joint-limit validation" + (" (c000)" if fallback else " (SMPL-X; c000 for comparison)"),
                        rel(SMPLX / ("w5_preset_v3" if (SMPLX / "w5_preset_v3").exists() else "w5") / "joint_limits.json")
                        if not fallback else rel(RES / "w5" / "joint_limits.json")),
                    src("Survey and citations", "hoigenbench/sim/joint_limits.py")],
    }




def _pick(rows, **kw):
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return {}


def ev_regression() -> dict | None:
    """drink_water with the assisted reference controller on c000 (tuned on body v2): kept as history. drink_water
    itself moved to SMPL-X v3 (task.yaml version 2) and its controller is being retuned separately."""
    d = RES / "regression"
    if not d.exists():
        return None
    notes = (d / "NOTES.md").read_text() if (d / "NOTES.md").exists() else ""
    phase = {}
    for line in notes.splitlines():
        m = re.match(r"\|\s*([\w.]+)\s*\|\s*([^|]+)\|\s*\**([\d.]+)\**\s*\|\s*([^|]+)\|\s*([^|]+)\|", line)
        if m:
            phase[m.group(1)] = (m.group(2).strip(), m.group(4).strip(), m.group(5).strip())
    rows = []
    for sc in sorted(d.glob("*/score.json")):
        s = _load(sc)
        if not s:
            continue
        name = sc.parent.name
        ph = phase.get(name) or phase.get(name.split("_")[0]) or ("", "", "")
        body = ph[0] or ("preset v3" if name.startswith(("v3", "final_v3")) else "")
        first = re.sub(r"\*\*", "", ph[2]).split(":")[0].strip() if ph[2] else ""
        rows.append([name, body, round(float(s.get("total", 0)), 2), first])
    if not rows:
        return None
    v2 = [r for r in rows if r[0].startswith("v2")]
    final3 = sorted([r for r in rows if r[0].startswith("final_v3")], key=lambda r: -r[2])
    seeds = ", ".join(f"{r[2]:g} ({r[0].replace('final_v3_', 'seed ')})" for r in final3)
    return {
        "id": "regression", "title": "drink_water regression (c000, history)", "status": "",
        "claim": f"Earlier subject {C000_NAME}: the assisted drink_water controller, tuned on body v2, scored "
                 f"{v2[0][2] if v2 else '-'} / 100 on v2 and {seeds or '-'} unchanged on preset v3. drink_water now "
                 f"runs on the SMPL-X neutral body with preset v3 (task version 2); its controller is being retuned "
                 f"separately, so no SMPL-X score is shown here.",
        "metrics": [{"label": "c000 body v2 (reference)", "value": f"{v2[0][2]:g}" if v2 else "-", "status": ""},
                    {"label": "c000 preset v3, untuned", "value": seeds or "-", "status": ""}],
        "tables": [{"caption": "Scores of every c000 run in results/body_v3/regression; first failing phase from "
                               "NOTES.md where written", "columns": ["run", "body", "score", "first failing phase"],
                    "rows": rows}],
        "sources": [src("Integration notes", "results/body_v3/regression/NOTES.md"),
                    src("Scores", "results/body_v3/regression/*/score.json")],
    }



# ==================================================================================================================
def encode_binaries(site: Path) -> int:
    """The artifact host serves no raw binary type, so each bundle's .bin blocks (frames, particles) are published as
    gzip + base64 text (`<name>.gz.b64.txt`); bundle.json points at the new name and the page decodes it
    (index.html fetchBinary). Returns the number of files converted."""
    import base64
    import gzip

    n = 0
    for bj in sorted((site / "data").rglob("bundle.json")):
        meta = json.loads(bj.read_text())
        for key in ("frames", "particles"):
            blk = meta.get(key)
            if not blk or not str(blk.get("file", "")).endswith(".bin"):
                continue
            src_ = bj.parent / blk["file"]
            out = bj.parent / (blk["file"] + ".gz.b64.txt")
            out.write_text(base64.b64encode(gzip.compress(src_.read_bytes(), compresslevel=9, mtime=0)).decode())
            src_.unlink()
            blk["file"] = out.name
            n += 1
        bj.write_text(json.dumps(meta, separators=(",", ":")))
    return n


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(RES / "site"))
    p.add_argument("--cup-results", default=None,
                   help="the cup runs summarised on the page (summary.json, <dir>/<seed>/metrics.json; default grasp3, "
                        "else grasp2)")
    p.add_argument("--cup-root", default=None, help="SMPL-X cup-of-water bundles (default: <cup-results>/viewer)")
    p.add_argument("--cup-before-root", default=str(SMPLX / "grasp2" / "viewer"),
                   help="bundles of the 'before' variants (default: grasp2, earlier physics)")
    p.add_argument("--cup-before-variants", default="",
                   help="comma-separated variants shown as the 'before' (seed 0 only), e.g. v3p_ns10_wrap_shoulder")
    p.add_argument("--cup-variants", default="",
                   help="comma-separated cup variants to publish and summarise; the first is the main replay; "
                        "'dir:0,10' publishes only those seeds' bundles (every seed is summarised)")
    p.add_argument("--body-root", default=None, help="SMPL-X body-check bundles (default: viewer2/data, else viewer/data)")
    p.add_argument("--smplx-seed0", action="store_true", help="only seed 0 of the SMPL-X cup runs (default: every seed)")
    p.add_argument("--c000-v3", action="store_true", help="also c000's body-v3 body checks (default: its body v2 only)")
    p.add_argument("--c000-cup-variants", default=",".join(C000_CUP_DEFAULT))
    p.add_argument("--c000-all-seeds", action="store_true", help="every c000 cup seed (default: seed 0)")
    p.add_argument("--budget-mb", type=float, default=45.0)
    p.add_argument("--fps", type=float, help="resample every bundle to about this frame rate")
    a = p.parse_args(argv)
    global CUP_RESULTS_SET, BODY_ROOT_SET, CUP_VARIANTS_RAW
    CUP_RESULTS_SET = Path(a.cup_results) if a.cup_results else None
    BODY_ROOT_SET = Path(a.body_root) if a.body_root else None
    if a.cup_root is None:      # the cup-results root's bundles, else grasp2's (an older root that has the variants)
        cands = [cup_results() / "viewer", SMPLX / "grasp2" / "viewer"]
        names = [v.strip().split(":")[0] for v in (a.cup_variants or "").split(",") if v.strip() and not v.strip().isdigit()]
        a.cup_root = str(next((c for c in cands if names and all((c / n).exists() for n in names)), cands[0]))
    CUP_VARIANTS_RAW = [v.strip() for v in (a.cup_variants or "").split(",") if v.strip()]
    # "dir:0,10" splits on the comma too: re-join seed lists onto their directory
    merged: list[str] = []
    for v in CUP_VARIANTS_RAW:
        if merged and re.fullmatch(r"\d+", v) and ":" in merged[-1]:
            merged[-1] += "," + v
        else:
            merged.append(v)
    CUP_VARIANTS_RAW = merged
    from hoigenbench.viz.replay import check_no_mesh
    site = Path(a.out)
    keep = {f.name: f.read_bytes() for f in site.glob("CHANGELOG*.md")} if site.exists() else {}
    if site.exists():
        shutil.rmtree(site)
    (site / "data").mkdir(parents=True)
    for n_, b_ in keep.items():                    # the per-version changelogs live beside the site (not published)
        (site / n_).write_bytes(b_)
    shutil.copy(PAGE, site / "index.html")
    log: list[str] = []
    idx, copied = copy_bundles(site, a, log)
    # the run the page opens on when its URL has no #hash: an SMPL-X cup of water, else SMPL-X's ROM sweep, else c000's
    starts = [(v, "cup_of_water_s0") for v in idx["variants"] if v.startswith("smplx_") and "_ns10" in v
              and "greg" not in v] + [(v, "rom") for v in idx["variants"] if v.startswith("smplx_")] + \
        [(v, "rom") for v in idx["variants"]]
    for v, n in starts:
        if n in idx["variants"][v]["scenarios"]:
            idx["start"] = {"name": n, "variant": v}
            break
    idx["updated"] = dt.datetime.now().isoformat(timespec="seconds")
    global CUP_VARIANTS
    # a viewer directory v3p_ns10_<x> is summary.json's variant "v3+<x>" (cup_of_water's naming); accept either
    CUP_VARIANTS = tuple(n for v in CUP_VARIANTS_RAW for d in [v.split(":")[0]]
                         for n in (d, re.sub(r"^v3p_ns\d+_", "v3+", d)))
    sections = []
    for fn in (ev_functional, ev_colliders, ev_limits, ev_dynamics, ev_strength, ev_contact, ev_impacts, ev_skin,
               ev_selfcol, ev_seat, lambda: ev_cup(idx, site), ev_regression):
        try:
            s = fn()
        except Exception as e:                     # one missing or changed source must not sink the site
            s = None
            log.append(f"evidence section skipped: {type(e).__name__}: {e}")
        if s:
            sections.append(s)
    try:
        arg = argument(idx)
    except Exception as e:                         # the argument must not sink the site either; say so loudly
        import traceback
        traceback.print_exc()
        arg = {"intro": f"The argument could not be built: {type(e).__name__}: {e}", "questions": [],
               "closing": {"id": "known-gaps", "title": "What is not modelled", "items": NOT_MODELLED, "gaps": [],
                           "pending": []}}
        log.append(f"ARGUMENT FAILED: {type(e).__name__}: {e}")
    sections.append(ev_provenance())
    ev = {"version": 5, "page_version": 4, "generated": dt.datetime.now().isoformat(timespec="seconds"),
          "sim_source": sim_hash_now(), "subject": SMPLX_NAME, "compare": C000_NAME, **arg, "sections": sections}
    (site / "evidence.json").write_text(json.dumps(ev, indent=1))
    fit_budget(copied, a.budget_mb * 1e6, a.fps, log, site)
    log.append(f"binary blocks published as gzip+base64 text: {encode_binaries(site)} files")
    (site / "data" / "index.json").write_text(json.dumps(idx, indent=1))
    problems = check_no_mesh(site)
    total = dir_size(site)
    big = max((f for f in site.rglob("*") if f.is_file()), key=lambda f: f.stat().st_size)
    print(f"site: {site}")
    for v, info in idx["variants"].items():
        sz = dir_size(site / "data" / v)
        print(f"  data/{v:22s} {len(info['scenarios'])} runs, {sz / 1e6:6.2f} MB  {info['label']}")
    print(f"  evidence.json {(site / 'evidence.json').stat().st_size / 1e3:.0f} KB, "
          f"{len(list((site / 'evidence').glob('*.jpg'))) if (site / 'evidence').exists() else 0} images, "
          f"sections: {', '.join(s['id'] + (' [' + s['status'] + ']' if s.get('status') else '') for s in sections)}")
    for q in ev.get("questions", []):
        print(f"  {q['title']}: {len(q['rows'])} claims, " + ", ".join(f"{k} {v}" for k, v in q["tally"].items() if v))
    for line in log:
        print("  note:", line)
    print(f"total {total / 1e6:.2f} MB ({sum(1 for f in site.rglob('*') if f.is_file())} files; largest "
          f"{big.relative_to(site)} {big.stat().st_size / 1e6:.2f} MB); budget {a.budget_mb:g} MB, host limits 64 MB "
          f"total / 15 MB per file")
    if problems:
        for q in problems:
            print("  LICENCE CHECK FAILED:", q, file=sys.stderr)
        print(f"licence check: {len(problems)} problems (SMPL-X mesh or skin data in the site); do not publish",
              file=sys.stderr)
        return 1
    print("licence check: no SMPL-X mesh or skin payload in the site (hoigenbench.viz.replay.check_no_mesh)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
