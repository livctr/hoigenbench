"""`hgb taskcheck <slug>`: one command that says whether a task folder is ready for QA.

    hgb taskcheck my_task                 # all checks (builds the scene, runs a 2 s null episode: pool "author")
    hgb taskcheck my_task --no-sim        # the static checks only (files, text, thresholds, catalog, fakes, tests)
    hgb taskcheck my_task --write-rest    # (re)write tasks/my_task/source/rest_log from the null run (the fakes use it)
    hgb taskcheck my_task --starts        # also build and rest-check the 16 perturbed starts (slow)
    hgb taskcheck my_task --core          # also verify drink_water's / tv_remote's scene XML sha256 (builder side effects)

Checks (docs/AUTHORING.md section 11): files, text.md headings, threshold labels, catalog references, builders,
scene builds, the audit after reset, objects rest still for 2 s (drift < 2 mm, tilt < 2 deg), do-nothing <= 2 (the
automatic null fake log over the episode and the real null run), synthetic success >= 95 and the EXPLOITS table
(tasks/<slug>/fakes.py), the rubric tests, the perturbation file (8 + 8, valid overrides; with --starts each builds and
rests), the reach of source/reach.yaml (seated tasks: validation/seated_reach.py classes). The report goes to stdout and
results/authoring/taskcheck/<slug>.json.
"""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results" / "authoring" / "taskcheck"
TEXT_HEADINGS = ("## Scene", "## Motion and interaction", "## Adaptations from the ADL", "## Ambiguities and readings")
LABELS = ("calibrated", "derived", "chosen", "placeholder", "estimate", "descriptive")
UNIT_NAMES = {"DEG", "RAD", "G", "MM", "CM"}
# Refreshed 2026-11-15 (the MuJoCo 4.0.1 flip; drink_water v4, tv_remote v3). The old
# values (drink 4794fac6..., tv 7600454d...) are the 3.14 XML before the support-friction flip: on 3.14 today's XML minus
# support_friction reproduces them exactly, and on 4.0.1 the XML also differs by engine (selfcollision's margin-factor
# probe writes other margins). These are the 4.0.1 hashes of the current task versions.
# body v4 pins (2026-11-21; the pre-v4 body {shoulder: v3, legs: v3} still gives the old pins 30bdea50... / de9f8e31...)
CORE_SHA = {"drink_water": "fe83708eb5e2541b04e976f475da5702d6c41ac6e91fdbfd2b8f19047277b927",
            "tv_remote": "1603ce8601faee1c7b1accf8b4e084f339fc337c25e9e66c376a2aa764c67bd6"}
DRIFT_M, TILT_DEG = 0.002, 2.0       # chosen: "rests still" = < 2 mm drift and < 2 deg tilt over the 2 s null run
NULL_MAX, SUCCESS_MIN = 2.0, 95.0    # docs/AUTHORING.md: do-nothing <= 2, synthetic success >= 95
REST_SECONDS = 2.0


@dataclass
class Check:
    name: str
    ok: bool | None                  # None = skipped / not applicable
    detail: str = ""
    data: dict = field(default_factory=dict)


def task_dir(slug: str) -> Path:
    return REPO / "tasks" / slug


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# =====================================================================================================================
# static checks
# =====================================================================================================================
def check_files(slug: str) -> Check:
    d = task_dir(slug)
    need = ["task.yaml", "text.md", "rubric.py", "source/rubric.md", "source/perturbation.yaml", "source/feasibility.md"]
    miss = [f for f in need if not (d / f).exists()]
    test = test_path(slug)
    if not test.exists():
        miss.append(str(test.relative_to(REPO)))
    probs = []
    try:
        spec = yaml.safe_load((d / "task.yaml").read_text())
        if spec.get("id") != slug:
            probs.append(f"task.yaml id {spec.get('id')!r} != folder {slug!r}")
        for k in ("adl_id", "title", "status", "posture", "body", "scene"):
            if k not in spec:
                probs.append(f"task.yaml has no `{k}`")
        if spec.get("status") not in ("draft", "pending_physics", "implemented"):
            probs.append(f"status {spec.get('status')!r} not in draft | pending_physics | implemented")
        b = spec.get("body") or {}
        if b.get("preset") != "v3":
            probs.append("body preset is not v3")
        if (spec.get("subject") or {}).get("set") != "smplx":
            probs.append("subject is not the SMPL-X neutral")
    except Exception as e:                       # noqa: BLE001
        probs.append(f"task.yaml: {type(e).__name__}: {e}")
    ok = not miss and not probs
    return Check("files", ok, "; ".join(([f"missing {', '.join(miss)}"] if miss else []) + probs) or "all present",
                 {"missing": miss, "problems": probs})


def check_text(slug: str) -> Check:
    p = task_dir(slug) / "text.md"
    if not p.exists():
        return Check("text.md", False, "missing")
    txt = p.read_text()
    heads = [l.strip() for l in txt.splitlines() if l.startswith("## ")]
    miss = [h for h in TEXT_HEADINGS if h not in heads]
    order_ok = [h for h in heads if h in TEXT_HEADINGS] == [h for h in TEXT_HEADINGS if h in heads]
    sec = {}
    cur = None
    for line in txt.splitlines():
        if line.startswith("## "):
            cur = line.strip()
            sec[cur] = []
        elif cur:
            sec[cur].append(line)
    empty = [h for h in TEXT_HEADINGS if h in sec and not "".join(sec[h]).strip()]
    numbered = {h: sum(bool(re.match(r"\s*\d+\.\s", l)) for l in sec.get(h, [])) for h in TEXT_HEADINGS[2:]}
    probs = ([f"missing {', '.join(miss)}"] if miss else []) + ([] if order_ok else ["headings out of order"]) + \
        ([f"empty {', '.join(empty)}"] if empty else []) + \
        [f"{h}: no numbered items" for h, n in numbered.items() if h in sec and n == 0]
    return Check("text.md", not probs, "; ".join(probs) or "4 headings, adaptations and readings numbered",
                 {"numbered": numbered})


_CONST = re.compile(r"^([A-Z][A-Z0-9_]*(?:\s*,\s*[A-Z][A-Z0-9_]*)*)\s*=\s*([^#\n]+?)\s*(#.*)?$")


def lint_thresholds(path: Path) -> list[dict]:
    """UPPER_CASE module-level constants with a numeric value and their label comment (continuation comment lines
    directly below count). Returns [{line, names, value, label | None}]."""
    lines = path.read_text().splitlines()
    out = []
    for i, line in enumerate(lines):
        m = _CONST.match(line)
        if not m:
            continue
        val = m.group(2)
        bare = re.sub(r"(['\"]).*?\1", "", val)      # numbers inside strings ("E2") are not thresholds
        if not re.search(r"\d", bare) or re.search(r"[\[{(]\s*$", val) or "lambda" in val:
            continue
        if re.fullmatch(r"[A-Za-z_\.]+(\([^)]*\))?", val.strip()):      # an alias / call without numbers
            continue
        com = (m.group(3) or "")
        if m.group(1) in UNIT_NAMES or re.fullmatch(r"(np|math)\.pi\s*/\s*180(\.0)?", val.strip()):
            continue                                   # a unit conversion, not a threshold
        j = i + 1
        while j < len(lines) and re.match(r"^\s{8,}#", lines[j]):
            com += " " + lines[j].strip()
            j += 1
        lab = next((l for l in LABELS if re.search(rf"\b{l}\b", com, re.I)), None)
        if lab is None and re.search(r"\bas (drink_water|tv_remote)\b|CHOICE", com):
            lab = "inherited"
        if lab is None and re.match(r"#\s*\.\.\.", com) and out and out[-1]["label"] and out[-1]["line"] >= i - 1:
            lab = out[-1]["label"]                     # "...": continues the constant above (tv_remote STEADY_*)
        out.append({"line": i + 1, "names": m.group(1), "value": val.strip(), "label": lab})
    return out


def check_thresholds(slug: str) -> Check:
    p = task_dir(slug) / "rubric.py"
    if not p.exists():
        return Check("thresholds", False, "rubric.py missing")
    rows = lint_thresholds(p)
    bad = [r for r in rows if r["label"] is None]
    return Check("thresholds", not bad, (f"{len(bad)} of {len(rows)} numeric constants without a label: " +
                                         ", ".join(f"{r['names']} (line {r['line']})" for r in bad[:8])) if bad
                 else f"{len(rows)} numeric constants, all labelled", {"rows": rows})


def check_catalog(slug: str) -> Check:
    try:
        spec = yaml.safe_load((task_dir(slug) / "task.yaml").read_text())
    except Exception as e:                       # noqa: BLE001
        return Check("catalog", False, f"task.yaml: {e}")
    refs = [(o.get("name"), (o.get("params") or {}).get("catalog")) for o in (spec.get("scene") or {}).get("objects") or []
            if o.get("type") == "grasp_object" and (o.get("params") or {}).get("catalog")]
    if not refs:
        return Check("catalog", None, "no catalog references")
    from hoigenbench.grasp import api
    cat = api.load_catalog()
    names = {o["name"] for o in cat["objects"]}
    miss = [f"{n} -> {c}" for n, c in refs if c not in names]
    probs = []
    for n, c in refs:
        if c in names:
            e = next(o for o in cat["objects"] if o["name"] == c)
            for pr in api.validate_entry(e):
                probs.append(f"{c}: {pr}")
    return Check("catalog", not miss, (f"unresolved: {', '.join(miss)}" if miss else f"{len(refs)} references resolve") +
                 (f"; entry problems: {'; '.join(probs[:4])}" if probs else ""), {"refs": refs, "entry_problems": probs})


def check_builders(slug: str) -> Check:
    from hoigenbench.sim import scene as SC
    from hoigenbench.sim.objects import base
    SC._import_builders()
    spec = yaml.safe_load((task_dir(slug) / "task.yaml").read_text())
    sc = spec.get("scene") or {}
    types = sorted({it.get("type") for it in (sc.get("furniture") or []) + (sc.get("objects") or [])})
    miss = [t for t in types if t not in base.REGISTRY]
    errs = dict(SC.IMPORT_ERRORS)
    conf = dict(getattr(SC, "REGISTRY_CONFLICTS", {}))
    det = f"types {types} registered" if not miss else f"unregistered types {miss}"
    if errs:
        det += f"; import errors: {errs}"
    if conf:
        det += f"; refused re-registrations: {conf}"
    return Check("builders", not miss, det, {"types": types, "import_errors": errs, "conflicts": conf})


def check_rubric_loads(slug: str):
    from hoigenbench.tasks import load_task
    try:
        rub = load_task(slug).load_rubric()
    except Exception as e:                       # noqa: BLE001
        return Check("rubric", False, f"build_rubric failed: {type(e).__name__}: {e}"), None
    cats = rub.max_by_category()
    gated = [i.id for i in rub.items if i.gate]
    prog = [i.id for i in rub.items if i.multiplier == "progress"]
    return Check("rubric", True, f"{len(rub.events)} events, {len(rub.items)} items, split {cats}; gated {gated}; "
                                 f"x progress {prog}", {"split": cats, "gated": gated, "progress": prog}), rub


def check_fakes(slug: str, rub, rest=None) -> list[Check]:
    """Do-nothing from the rest log (automatic), success and EXPLOITS from tasks/<slug>/fakes.py."""
    from hoigenbench.rubric import evaluate
    from hoigenbench.taskkit import fakes as F
    from hoigenbench.tasks import load_task
    out = []
    if rub is None:
        return [Check("do-nothing", None, "no rubric")]
    try:
        rest = rest if rest is not None else F.rest_log(slug)
    except FileNotFoundError as e:
        out.append(Check("do-nothing", None, str(e)))
        rest = None
    if rest is not None:
        dur = float(load_task(slug).episode["duration_s"])
        res = evaluate(rub, F.null_log(rest, dur))
        paid = {i["id"]: round(i["points"], 2) for i in res["items"] if i["points"] > 1e-9}
        out.append(Check("do-nothing", res["total"] <= NULL_MAX, f"null fake log over {dur:.0f} s scores "
                         f"{res['total']:.2f} (max {NULL_MAX})" + (f"; paid: {paid}" if paid else ""),
                         {"total": res["total"], "paid": paid}))
    fp = task_dir(slug) / "fakes.py"
    if not fp.exists():
        out.append(Check("success", None, "no tasks/<slug>/fakes.py"))
        return out
    try:
        mod = load_module(fp, f"hgb_task_{slug}_fakes")
    except Exception as e:                       # noqa: BLE001
        out.append(Check("success", False, f"fakes.py failed to import: {type(e).__name__}: {e}"))
        return out
    if hasattr(mod, "success_log"):
        try:
            res = evaluate(rub, mod.success_log())
            low = {i["id"]: round(i["score"], 2) for i in res["items"] if i["score"] < 1}
            out.append(Check("success", res["total"] >= SUCCESS_MIN, f"synthetic success scores {res['total']:.2f} "
                             f"(min {SUCCESS_MIN}), progress {res['progress']:.2f}" + (f"; below 1: {low}" if low else ""),
                             {"total": res["total"], "below_1": low}))
        except Exception as e:                   # noqa: BLE001
            out.append(Check("success", False, f"success_log failed: {type(e).__name__}: {e}"))
    from hoigenbench.taskkit.testing import run_exploits
    ex = getattr(mod, "EXPLOITS", None)
    if ex:
        rows = run_exploits(rub, mod, ex)
        bad = [r for r in rows if not r["ok"]]
        out.append(Check("exploits", not bad, f"{len(rows) - len(bad)}/{len(rows)} exploit fakes meet their "
                         "expectations" + ("; failing: " + "; ".join(f"{r['name']}: {r['why']}" for r in bad[:4])
                                           if bad else ""), {"rows": rows}))
    else:
        out.append(Check("exploits", False, "fakes.py has no EXPLOITS table"))
    return out


def test_path(slug: str) -> Path:
    """tests/test_rubric_<slug>.py, or task.yaml's `tests:` (the template's own test file)."""
    try:
        t = (yaml.safe_load((task_dir(slug) / "task.yaml").read_text()) or {}).get("tests")
    except Exception:                            # noqa: BLE001
        t = None
    return REPO / t if t else REPO / "tests" / f"test_rubric_{slug}.py"


def check_tests(slug: str) -> Check:
    t = test_path(slug)
    if not t.exists():
        return Check("rubric tests", False, f"{t.relative_to(REPO)} missing")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", str(t)], cwd=REPO, capture_output=True, text=True,
                       timeout=900)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    return Check("rubric tests", r.returncode == 0, f"{tail} ({time.time() - t0:.0f} s)", {"returncode": r.returncode})


def check_perturbation(slug: str) -> Check:
    from hoigenbench.taskkit import perturb
    probs = perturb.validate(slug)
    return Check("perturbation", not probs, "; ".join(probs) or "8 scoring + 8 held-out starts, overrides valid")


# =====================================================================================================================
# simulator checks
# =====================================================================================================================
def rest_run(task, out_dir: Path, overrides: dict | None = None, seconds: float = REST_SECONDS):
    """Build the env, audit after reset, run the null policy `seconds` (+ settle): (log, audit report, env)."""
    from hoigenbench.sim.env import Env
    from hoigenbench.sim.runner import run_policy
    from hoigenbench.skills.audit import audit_run
    out_dir.mkdir(parents=True, exist_ok=True)
    env = Env(task, overrides=overrides, workdir=out_dir)
    env.reset()
    rep = audit_run(env.model, env, env.info)
    log = run_policy(task, "null", out_dir, max_seconds=seconds, env=env)
    return log, rep, env


def rest_stats(log) -> dict:
    """Per logged object: drift (m) and tilt change (deg) between the first and the last frame of a null run."""
    from hoigenbench.rubric import signals as S
    out = {}
    for i, n in enumerate(log.meta.get("object_names") or []):
        p = np.asarray(log.arrays["obj_pos"][:, i], float)
        q = np.asarray(log.arrays["obj_quat"][:, i], float)
        d = float(np.linalg.norm(p - p[0], axis=-1).max())
        a = float(np.degrees(S.qdist(np.broadcast_to(q[0], q.shape), q).max()))
        out[n] = {"drift_mm": round(d * 1e3, 2), "turn_deg": round(a, 2)}
    return out


def check_sim(slug: str, write_rest: bool, scratch: Path, readonly: bool = False) -> tuple[list[Check], Any]:
    from hoigenbench.skills.audit import format_audit
    from hoigenbench.taskkit import fakes as F
    from hoigenbench.tasks import load_task
    out = []
    task = load_task(slug)
    t0 = time.time()
    try:
        log, rep, env = rest_run(task, scratch / slug / "null")
    except Exception as e:                       # noqa: BLE001
        tb = traceback.format_exc(limit=3)
        return [Check("scene builds", False, f"{type(e).__name__}: {e}", {"traceback": tb})], None
    out.append(Check("scene builds", log.meta.get("error") is None,
                     f"built and ran {log.T} null frames in {time.time() - t0:.0f} s" +
                     (f"; error: {str(log.meta['error']).splitlines()[-1]}" if log.meta.get("error") else ""),
                     {"objects": log.meta.get("object_names"), "entities": log.meta.get("entity_names")}))
    out.append(Check("audit", bool(rep["ok"]), format_audit(rep).splitlines()[0],
                     {"violations": rep["violations"], "counts": rep["counts"]}))
    st = rest_stats(log)
    bad = {k: v for k, v in st.items() if v["drift_mm"] >= DRIFT_M * 1e3 or v["turn_deg"] >= TILT_DEG}
    out.append(Check("objects rest", not bad, (f"moving at rest: {bad}" if bad else
                                               f"{len(st)} objects still over {log.T / log.hz:.1f} s (drift < 2 mm, "
                                               "turn < 2 deg)"), {"objects": st}))
    from hoigenbench.rubric import evaluate
    try:
        rub = task.load_rubric()
        res = evaluate(rub, log)
        out.append(Check("real null run", res["total"] <= NULL_MAX, f"the {log.T / log.hz:.1f} s real null run scores "
                         f"{res['total']:.2f}", {"total": res["total"]}))
    except Exception as e:                       # noqa: BLE001
        out.append(Check("real null run", False, f"{type(e).__name__}: {e}"))
    rest = F.reduce_log(log)
    rd = F.rest_log_dir(slug)
    if readonly:
        out.append(Check("rest log", None, "read-only (--qa): the task folder is not written; the fakes use the fresh "
                                           "null run in memory"))
    elif write_rest or not (rd / "log.npz").exists():
        rest.save(rd)
        out.append(Check("rest log", True, f"wrote {rd.relative_to(REPO)} (frames 0 and {log.T - 1} of the null run)"))
    else:
        out.append(Check("rest log", True, f"kept {rd.relative_to(REPO)} (--write-rest refreshes it)"))
    return out, rest


def check_starts(slug: str, scratch: Path) -> Check:
    from hoigenbench.taskkit import perturb
    from hoigenbench.tasks import load_task
    task = load_task(slug)
    rows, bad = {}, []
    for which in ("scoring", "held_out"):
        for sid in perturb.start_ids(slug, which):
            try:
                log, rep, _ = rest_run(task, scratch / slug / f"start_{sid}", perturb.overrides(slug, sid))
                st = rest_stats(log)
                moving = {k: v for k, v in st.items() if v["drift_mm"] >= DRIFT_M * 1e3 or v["turn_deg"] >= TILT_DEG}
                rows[sid] = {"audit_ok": rep["ok"], "moving": moving}
                if moving or not rep["ok"] or log.meta.get("error"):
                    bad.append(sid)
            except Exception as e:               # noqa: BLE001
                rows[sid] = {"error": f"{type(e).__name__}: {e}"}
                bad.append(sid)
    return Check("starts rest", not bad, f"{len(rows) - len(bad)}/{len(rows)} starts build, audit clean and rest still" +
                 (f"; failing {bad}" if bad else ""), {"starts": rows})


def check_reach(slug: str) -> Check:
    p = task_dir(slug) / "source" / "reach.yaml"
    if not p.exists():
        return Check("reach", None, "no source/reach.yaml")
    spec = yaml.safe_load((task_dir(slug) / "task.yaml").read_text())
    if spec.get("posture") != "seated":
        return Check("reach", None, f"posture {spec.get('posture')!r}: seated_reach classifies seated contacts only; use "
                                    "SB's validation/standing_tasks.py reach maps and say so in feasibility.md")
    from hoigenbench.taskkit.reach import classify
    try:
        res = classify(slug)
    except Exception as e:                       # noqa: BLE001
        return Check("reach", False, f"{type(e).__name__}: {e}", {"traceback": traceback.format_exc(limit=4)})
    req = [r for r in res["contacts"] if r["required"]]
    bad = [r for r in req if r["class"] not in ("A", "B") and not r.get("decided")]
    return Check("reach", not bad, ", ".join(f"{r['cid']} {r['class']}" for r in res["contacts"]) +
                 (f"; class C/D without a decision: {[r['cid'] for r in bad]}" if bad else ""), res)


def check_core_sha() -> Check:
    import hashlib

    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    got = {t: hashlib.sha256(build_scene(load_task(t)).xml.encode()).hexdigest() for t in CORE_SHA}
    bad = [t for t in CORE_SHA if got[t] != CORE_SHA[t]]
    return Check("core scenes", not bad, "drink_water and tv_remote scene XML unchanged" if not bad else
                 f"CHANGED: {bad} (a builder module has side effects?)", {"sha256": got})


# =====================================================================================================================
def run(slug: str, sim: bool = True, write_rest: bool = False, starts: bool = False, core: bool = False,
        tests: bool = True, scratch: Path | None = None, readonly: bool = False) -> list[Check]:
    if not (task_dir(slug) / "task.yaml").exists():
        return [Check("files", False, f"tasks/{slug}/task.yaml not found")]
    scratch = scratch or (OUT_DIR / "_runs")
    checks = [check_files(slug), check_text(slug), check_thresholds(slug), check_catalog(slug), check_builders(slug)]
    rc, rub = check_rubric_loads(slug)
    checks.append(rc)
    rest = None
    if sim:
        sc, rest = check_sim(slug, write_rest, scratch, readonly)
        checks += sc
    checks += check_fakes(slug, rub, rest)
    checks.append(check_perturbation(slug))
    if sim and starts:
        checks.append(check_starts(slug, scratch))
    if sim:
        checks.append(check_reach(slug))
    if tests:
        checks.append(check_tests(slug))
    if core:
        checks.append(check_core_sha())
    return checks


def report(slug: str, checks: list[Check], write: bool = True) -> str:
    mark = {True: "PASS", False: "FAIL", None: "skip"}
    lines = [f"taskcheck {slug}  ({time.strftime('%Y-%m-%d %H:%M')})"]
    for c in checks:
        lines.append(f"  {mark[c.ok]:4s}  {c.name:15s} {c.detail}")
    n_fail = sum(c.ok is False for c in checks)
    lines.append(f"  -> {'READY' if n_fail == 0 else f'{n_fail} failing'}")
    txt = "\n".join(lines)
    if write:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        def js(o):
            if isinstance(o, (np.floating, np.integer)):
                return o.item()
            if isinstance(o, np.ndarray):
                return o.tolist()
            return str(o)
        (OUT_DIR / f"{slug}.json").write_text(json.dumps({"slug": slug, "date": time.strftime("%Y-%m-%d %H:%M"),
                                                          "ready": n_fail == 0, "checks": [asdict(c) for c in checks]},
                                                         indent=1, default=js))
    return txt


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="hgb taskcheck")
    ap.add_argument("slug")
    ap.add_argument("--no-sim", action="store_true", help="static checks only (no scene build)")
    ap.add_argument("--write-rest", action="store_true", help="rewrite tasks/<slug>/source/rest_log from the null run")
    ap.add_argument("--starts", action="store_true", help="build and rest-check the 16 perturbed starts")
    ap.add_argument("--core", action="store_true", help="verify drink_water / tv_remote scene XML sha256")
    ap.add_argument("--no-tests", action="store_true", help="skip pytest tests/test_rubric_<slug>.py")
    ap.add_argument("--qa", action="store_true", help="read-only: never write into the task folder (QA of another "
                                                      "author's task)")
    a = ap.parse_args(argv)
    checks = run(a.slug, sim=not a.no_sim, write_rest=a.write_rest and not a.qa, starts=a.starts, core=a.core,
                 tests=not a.no_tests, readonly=a.qa)
    print(report(a.slug, checks))
    return 0 if not any(c.ok is False for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
