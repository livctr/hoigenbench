"""Run a reference plan on a task (official start or a perturbed start), score it, audit it.

    python reference/run_ref.py <slug> <plan.py> [<out_dir>] [--start h1] [--max-seconds S] [--video]
        [--snapshot-at T [T ...] [--snapshot-dir D]] [--resume-from D/ckpt_<T>.json]

Works from any working directory (relative paths are relative to it); <out_dir> defaults to runs/<slug> under the repo
root. Same path as `hgb run <slug> --policy <plan.py> --out <out_dir>` + `hgb eval <out_dir>` (hoigenbench.sim.runner.run_policy,
hoigenbench.rubric.engine.evaluate_run), with two additions: the start's overrides from the task's perturbation file
(hoigenbench.taskkit.perturb.overrides) when --start is given, and the classified no-glue audit
(hoigenbench.skills.audit.audit_run) of the compiled scene after env.reset(), written to <out_dir>/audit.json.
Prints one summary line: total, events reached, items below full, audit verdict.

DEV ONLY: --snapshot-at writes exact checkpoints (default dir: <out_dir>/ckpt); --resume-from continues such a
run bit for bit from its time T (the plan is re-fed the recorded obs of 0..T, then the Env is restored; see
hoigenbench/exact_resume.py). Give the resume the same --start / --max-seconds as the original run. The
resume's log covers the whole episode, so its score is comparable; summary.json gets "resume" (replay_exact = no action
before T changed, live_check = T's action reproduced). Reported results are still runs from t = 0. Mechanism and files:
hoigenbench/exact_resume.py; compare two runs with tools/resume_check.py.

DEV ONLY: --stop-after NAME.. ends the run once those executor steps / stageplan stages are decided (done or
exit check passed / failed), --stop-pad S later (default 0.5 s); --stop-on-fail also stops after the first failed step or
stage anywhere. The runner's settle follows, the score is the shortened run's, <out>/stop.json says why and when
(hoigenbench/early_stop.py). Used by tools/search.py for stage-level trials from an exact checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")

# A few plans iterate over Python sets, whose order follows the string-hash seed, so the same plan could make a
# different run each time. Pin the seed (the interpreter reads it only at start-up, hence the re-exec): every run of a
# plan is then the same run. Under this seed spread_jam reproduces its published log byte for byte; the other plans
# do not depend on it. Set HGB_KEEP_HASH_SEED=1 to keep whatever seed the interpreter started with.
HASH_SEED = "4000000000"
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != HASH_SEED and not os.environ.get("HGB_KEEP_HASH_SEED"):
    os.environ["PYTHONHASHSEED"] = HASH_SEED
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])

REF = Path(__file__).resolve().parent     # reference/: the plans' shared library (_lib)
ROOT = REF.parent                         # the repo root: the hoigenbench package, tasks/, runs/
for _p in (ROOT, REF):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("plan")
    ap.add_argument("out", nargs="?", default=None)
    ap.add_argument("--start", default=None)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--snapshot-at", type=float, nargs="+", default=None)
    ap.add_argument("--snapshot-dir", default=None)
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--stop-after", nargs="+", default=None)
    ap.add_argument("--stop-pad", type=float, default=0.5)
    ap.add_argument("--stop-on-fail", action="store_true")
    a = ap.parse_args(argv)
    from hoigenbench.rubric.engine import evaluate_run
    from hoigenbench.sim.env import Env
    from hoigenbench.sim.runner import load_policy, run_policy
    from hoigenbench.skills.audit import audit_run, format_audit
    from hoigenbench.taskkit import perturb
    from hoigenbench.tasks import load_task
    out = Path(a.out) if a.out else ROOT / "runs" / a.slug
    out.mkdir(parents=True, exist_ok=True)
    os.environ["HGB_ADL_LOG_DIR"] = str(out.resolve())
    task = load_task(a.slug)
    ov = perturb.overrides(a.slug, a.start) if a.start else None
    env = Env(task, overrides=ov, workdir=out)
    env.reset()
    rep = audit_run(env.model, env, env.info)
    (out / "audit.json").write_text(json.dumps({"ok": bool(rep["ok"]), "counts": rep.get("counts"),
                                                "violations": rep.get("violations"), "start": a.start,
                                                "text": format_audit(rep)}, default=str, indent=1))
    policy, dev, rs, rec = load_policy(a.plan), {}, None, None
    if a.snapshot_at or a.resume_from:          # DEV ONLY: exact checkpoints / resume (hoigenbench/exact_resume.py)
        from hoigenbench import exact_resume as xr
        base = policy
        if a.snapshot_at:
            rec = xr.Recording(base, env, a.snapshot_dir or out / "ckpt", a.snapshot_at, xr.plan_meta(a.plan, a.start))
            policy = rec
        if a.resume_from:
            rs = xr.Resuming(base, env, a.resume_from, record=rec)
            policy = rs
            dev["start"] = rs.env_snapshot
            if a.max_seconds is not None:
                dev["max_seconds"] = a.max_seconds - rs.k / env.control_hz
    es = None
    if a.stop_after or a.stop_on_fail:          # DEV ONLY: early stop once the stage under test is decided
        from hoigenbench.early_stop import EarlyStop
        es = policy = EarlyStop(policy, a.stop_after or (), a.stop_pad, a.stop_on_fail, out)
    log = run_policy(task, policy, out, env=env, video=a.video, **{"max_seconds": a.max_seconds, **dev})
    if rec is not None:
        rec.close()
    if rs is not None:
        log = rs.stitch(log, out)
    err = log.meta.get("error")
    res = evaluate_run(out, task_id=a.slug)
    ev = [e["id"] for e in res.get("events", []) if e.get("t") is not None]
    weak = {it["id"]: f"{it['points']:.2f}/{it['pts']:g}" for it in res["items"] if it["points"] < it["pts"] - 1e-6}
    summ = {"slug": a.slug, "start": a.start or "official", "total": round(float(res["total"]), 2), "events": ev,
            "weak": weak, "audit_ok": bool(rep["ok"]), "error": (str(err).splitlines()[-1] if err else None)}
    if rs is not None:
        summ["resume"] = {k: rs.info.get(k) for k in ("t", "replay_exact", "first_mismatch", "live_check",
                                                      "env_obs_mismatch", "replay_wall_s", "source_guard") if k in rs.info}
    if rec is not None:
        summ["checkpoints"] = rec.written
    if es is not None:
        si = es.finish()
        summ["stop"] = {k: si.get(k) for k in ("reason", "t_decided", "t_stop", "targets", "first_fail")}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print("SUMMARY", json.dumps(summ))


if __name__ == "__main__":
    sys.exit(main())
