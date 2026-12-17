"""Run a spec: one seed through the official runner, many seeds in parallel, results on disk.

    res = run_seed(spec, seed=0, split="tuned", params=spec.resolve(), out=Path("..."))
    summary = run_spec(spec, tag="base", jobs=2)                 # every seed of the spec, report + summary.json

One run = hoigenbench.sim.runner.run_policy (the code path of `hgb run` and tools/simulate.py) on an Env built for
the seed (build.make_env, assist off), with the spec's plan as the policy (policy.HarnessPolicy over the skills'
PlanExecutor). Afterwards: the standard metrics (metrics.compute) from the run's own log, the success predicate, the
classified no-glue audit of the compiled model (hoigenbench.skills.audit, at the constructed initial state before the
runner's reset; recorded as unavailable where that module cannot run, e.g. in a model-under-test workspace), and
keyframes (primitive renders at step starts / ends) for the
seeds asked for. Files per run: metrics.json, plan_log.json, log.npz + log_meta.json + constants.json (unless
runner.keep_log is false), kf_*.png. The compiled scene.xml is deleted (it embeds the subject's body geometry).
"""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from . import metrics as M
from . import predicates as P

REPO = Path(__file__).resolve().parents[2]
MAX_JOBS_DEFAULT = 2


def results_root() -> Path:
    """results/harness in the repo; <workspace>/skill_runs inside a model-under-test workspace."""
    ws = os.environ.get("HGB_WORKSPACE")
    if ws:
        return Path(ws) / "skill_runs"
    return REPO / "results" / "harness"


def max_jobs() -> int:
    try:
        return max(1, int(os.environ.get("HGB_HARNESS_MAX_JOBS", MAX_JOBS_DEFAULT)))
    except ValueError:
        return MAX_JOBS_DEFAULT


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return repr(o)


def _audit_pose(env):
    """MjData at the scene's settled initial (reset) state with every free object other than the body turned to its
    own frame (identity orientation, same position), in a SEPARATE MjData (env.data is not touched, so the run is
    unchanged). 2026-11-14: skills/audit.py's hidden-collider envelope check
    compares world AABBs; before env.reset() the data has no kinematics (every geom at the origin) and the check passed
    trivially; after reset a yawed object fails it by an AABB artefact (drink_water's cup hull turned 27.6 deg reads
    6.8 mm outside its visible ring). In each object's own frame it is exact (= hoigenbench/grasp/bench.audit_pose)."""
    import mujoco
    m = env.model
    d = mujoco.MjData(m)
    qpos, _, _ = env.scene.initial_state()
    d.qpos[:] = qpos
    root = int(env.scene.root_qadr)
    for j in range(m.njnt):
        if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            a = int(m.jnt_qposadr[j])
            if a != root:
                d.qpos[a + 3:a + 7] = (1.0, 0.0, 0.0, 0.0)
    mujoco.mj_forward(m, d)
    return d


def _audit(env) -> dict:
    try:
        from hoigenbench.skills.audit import audit_run
    except Exception as e:                                  # noqa: BLE001  (e.g. the workspace: no validation package)
        return {"ok": None, "available": False, "note": f"audit not available here: {type(e).__name__}"}
    try:
        from types import SimpleNamespace
        proxy = SimpleNamespace(data=_audit_pose(env), info=env.info, hooks=env.hooks, assist=env.assist,
                                model=env.model)
        rep = audit_run(env.model, proxy, env.info)
        return {"ok": bool(rep.get("ok")), "available": True, "counts": rep.get("counts"),
                "n_violations": len(rep.get("violations") or []),
                "violations": [str(v)[:300] for v in (rep.get("violations") or [])][:8]}
    except Exception as e:                                  # noqa: BLE001
        return {"ok": False, "available": True, "error": f"{type(e).__name__}: {e}"}


class _Keyframes:
    """Renders env.data at step starts / ends (and on demand) into PNGs: primitives / colliders only."""

    def __init__(self, env, out: Path, cams: list[str], max_frames: int = 24, size=(480, 360)):
        self.env, self.out, self.cams, self.max = env, out, cams, max_frames
        self.files: list[str] = []
        self.prev: dict = {}
        self.ren = None
        try:
            os.environ.setdefault("MUJOCO_GL", "egl")
            from hoigenbench.report.render import Renderer
            self.ren = Renderer(env.model, size[0], size[1])
        except Exception as e:                              # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"

    def shoot(self, label: str, t: float) -> None:
        if self.ren is None or len(self.files) >= self.max * max(1, len(self.cams)):
            return
        from hoigenbench.report.render import annotate, save_png
        for cam in self.cams:
            try:
                img = annotate(self.ren.render(self.env.data, cam), f"t {t:5.2f}  {label}")
                name = f"kf_{t:06.2f}_{label}_{cam}.png".replace(" ", "_").replace("/", "-")
                save_png(img, self.out / name)
                self.files.append(name)
            except Exception:                               # noqa: BLE001  (a missing camera never breaks a run)
                pass

    def on_tick(self, pol, obs, action) -> None:
        ex = pol.ex
        if ex is None:
            return
        for name, st in ex.state.items():
            s = st.status
            if s != self.prev.get(name) and s in ("active", "done", "failed"):
                self.shoot(f"{name}.{'start' if s == 'active' else s}", float(obs["t"]))
            self.prev[name] = s

    def close(self):
        if self.ren is not None:
            try:
                self.ren.close()
            except Exception:                               # noqa: BLE001
                pass


def run_seed(spec, seed: int, split: str = "tuned", params: dict | None = None, out: Path | None = None,
             keyframes: bool = False, video: bool = False, log=print) -> dict:
    from hoigenbench.sim.runner import run_policy
    from .build import make_env
    from .policy import HarnessPolicy
    opts = spec.run_opts()
    params = spec.resolve(params)
    out = Path(out) if out is not None else results_root() / spec.name / "adhoc" / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    wall0 = time.perf_counter()
    res: dict = {"spec": spec.name, "seed": int(seed), "split": split, "params": params, "out": str(out)}
    kf = None
    try:
        task, env, ov, pl = make_env(spec, seed, out)
    except Exception as e:                                  # noqa: BLE001
        res.update({"run": {"error": f"scene: {type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=8)},
                    "metrics": {}, "audit": {"ok": None}, "success": False, "criteria": {}})
        (out / "metrics.json").write_text(json.dumps(res, indent=1, default=_js))
        return res
    res["placements"] = pl
    res["rig"] = {k: v for k, v in pl.items() if v["via"] == "free_joint"} or None
    # the audit reads the compiled model at the constructed (initial) state, before the runner's reset, as the
    # earlier harnesses did: after the episode a toppled object's world-frame boxes would fail the envelope check
    audit = _audit(env) if opts.get("audit", True) else {"ok": None, "available": False, "note": "off"}
    if keyframes:
        kf = _Keyframes(env, out, list(opts.get("keyframe_cams") or ["cam_hands"]))
    pol = HarnessPolicy(env.info, spec, params, placements=pl, on_tick=kf.on_tick if kf else None,
                        kin_sync=opts["kin_sync"])
    err = None
    log_obj = None
    try:
        log_obj = run_policy(task, pol, out, env=env, max_seconds=opts.get("max_seconds"), video=video,
                             video_cams=list(opts.get("keyframe_cams") or ["cam_hands"]) if video else None)
        err = log_obj.meta.get("error")
    except Exception as e:                                  # noqa: BLE001
        err = f"runner: {type(e).__name__}: {e}\n{traceback.format_exc(limit=8)}"
    if kf is not None:
        kf.shoot("end", float(env.data.time))
        kf.close()
    ex = pol.ex
    summ = ex.summary() if ex is not None else {}
    ctx_log = list(ex.ctx.log) if ex is not None else []
    sides = {}
    if ex is not None:
        for s in ex.plan.steps:
            sd = getattr(s.skill, "side", None)
            sides[s.name] = sd if sd in ("L", "R") else None
    record = pol.builder.record if pol.builder is not None else {}
    goals = (pol.builder.goals if pol.builder is not None else {}) or {}
    run = {"error": err, "wall_s": round(time.perf_counter() - wall0, 1), "policy_s": round(pol.policy_s, 2),
           "sim_s": None, "kin_sync": opts["kin_sync"]}
    try:
        metrics = M.compute(log_obj, summ, sides, focus=spec.focus,
                            goals={k: v for k, v in goals.items()}, events=ctx_log) if log_obj is not None else {}
        if log_obj is not None:
            run["sim_s"] = round(float(log_obj.t[-1] - log_obj.t[0]), 2)
            run["realtime_factor"] = log_obj.meta.get("realtime_factor")
    except Exception as e:                                  # noqa: BLE001
        metrics = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=8)}
    thumb = ex.ctx.blackboard.get("thumb_stats") if ex is not None else None
    if thumb:
        metrics["thumb_stats"] = thumb
    res.update({"run": run, "metrics": metrics, "build": record})
    res["audit"] = audit
    res["success"], res["criteria"] = P.evaluate(spec.success, res)
    res["score"] = P.score(spec.objective, res)
    if kf is not None:
        res["keyframes"] = kf.files
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=_js))
    (out / "plan_log.json").write_text(json.dumps({"steps": summ, "build": record, "log": ctx_log,
                                                   "arm_trace": ex.ctx.blackboard.get("arm_trace") if ex else None},
                                                  default=_js))
    for f in ("scene.xml",) + (() if opts.get("keep_log", True) else ("log.npz", "log_meta.json", "constants.json")):
        try:
            (out / f).unlink()
        except OSError:
            pass
    log(f"[skilltest] {spec.name} seed {seed} ({split}): success {res['success']} "
        f"steps {[k + ':' + (v or {}).get('status', '?') for k, v in (metrics.get('steps') or {}).items()]} "
        f"err {str(err)[:160] if err else None} wall {run['wall_s']} s")
    return res


# ---- many runs ----------------------------------------------------------------------------------------------------
def _init_worker(nice: int) -> None:
    try:
        if nice:
            os.nice(nice)
    except OSError:
        pass


def _job(args) -> dict:
    raw, path, seed, split, params, out, keyframes, video = args
    from .spec import load_spec
    spec = load_spec(raw)
    spec.path = Path(path) if path else None
    try:
        return run_seed(spec, seed, split, params, Path(out), keyframes=keyframes, video=video, log=lambda *a: None)
    except Exception as e:                                  # noqa: BLE001
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "error.txt").write_text(traceback.format_exc())
        return {"spec": spec.name, "seed": seed, "split": split, "params": params, "success": False,
                "run": {"error": f"{type(e).__name__}: {e}"}, "metrics": {}, "audit": {}, "score": 0.0, "out": str(out)}


def run_many(spec, jobs: list[tuple], n_jobs: int = 1, nice: int = 0, log=print) -> list[dict]:
    """jobs: (seed, split, params, out, keyframes[, video]). Runs n_jobs at a time (capped by max_jobs()), each in its
    own process (spawn) with single-threaded BLAS; n_jobs 1 runs in this process."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    n = max(1, min(int(n_jobs), max_jobs(), len(jobs)))
    args = [(spec.raw, str(spec.path) if spec.path else None, j[0], j[1], j[2], str(j[3]), bool(j[4]),
             bool(j[5]) if len(j) > 5 else False) for j in jobs]
    if n == 1:
        out = []
        for a in args:
            r = _job(a)
            log(_line(r))
            out.append(r)
        return out
    import multiprocessing as mp
    res = []
    with mp.get_context("spawn").Pool(n, initializer=_init_worker, initargs=(nice,)) as pool:
        for r in pool.imap(_job, args):
            log(_line(r))
            res.append(r)
    return res


def _line(r: dict) -> str:
    m = r.get("metrics") or {}
    failed = [k for k, v in (r.get("criteria") or {}).items() if not v]
    return (f"[skilltest] {r.get('spec')} seed {r.get('seed')} ({r.get('split')}): "
            f"{'SUCCESS' if r.get('success') else 'fail'} score {r.get('score', 0):.1f}"
            + (f" failed: {', '.join(failed)[:200]}" if failed else "")
            + (f" | fail step {m['fail']['step']}: {m['fail']['note'][:100]}" if m.get("fail") else "")
            + (f" | error {str((r.get('run') or {}).get('error'))[:160]}" if (r.get('run') or {}).get('error') else "")
            + f" | wall {(r.get('run') or {}).get('wall_s')} s")


def run_spec(spec, tag: str = "base", params: dict | None = None, seeds: list[tuple[int, str]] | None = None,
             jobs: int = 1, root: Path | None = None, keyframes: str | None = None, nice: int = 0,
             log=print) -> dict:
    """Run every (seed, split) of the spec (or `seeds`) with `params` over the defaults; write
    <root>/<spec.name>/<tag>/{seed<k>/..., summary.json, report.md, report.html}. keyframes: "first" (the first seed
    of each split; the default from the spec's runner), "all", or "none"."""
    from .report import write_report
    root = Path(root) if root is not None else results_root()
    base = root / spec.name / tag
    base.mkdir(parents=True, exist_ok=True)
    seeds = seeds or spec.all_seeds()
    kmode = keyframes or spec.run_opts().get("keyframes", "first")
    firsts = {}
    for s, sp in seeds:
        firsts.setdefault(sp, s)
    vid = bool(spec.run_opts().get("video"))
    jl = [(s, sp, params or {}, base / f"seed{s}", kmode == "all" or (kmode == "first" and firsts.get(sp) == s),
           vid and firsts.get(sp) == s) for s, sp in seeds]
    t0 = time.perf_counter()
    results = run_many(spec, jl, n_jobs=jobs, nice=nice, log=log)
    summary = summarize(spec, results, tag=tag, params=spec.resolve(params), wall_s=time.perf_counter() - t0)
    (base / "summary.json").write_text(json.dumps(summary, indent=1, default=_js))
    write_report(spec, summary, results, base)
    log(f"[skilltest] {spec.name}/{tag}: tuned {summary['tuned']['n_success']}/{summary['tuned']['n']}, "
        f"held-out {summary['held_out']['n_success']}/{summary['held_out']['n']} -> {base}")
    return summary


# ---- aggregation ----------------------------------------------------------------------------------------------------
KEY_METRICS = ["objects.{o}.lift_max_mm", "objects.{o}.end_tilt_deg", "objects.{o}.goal_err_mm",
               "objects.{o}.moved_mm", "grip.{o}.grip_load_med", "grip.{o}.slip_held.pos_mm_max",
               "grip.{o}.slip_held.rot_deg_max", "grip.{o}.slip_contact.pos_mm_max", "contacts.{o}.contact_frac",
               "self_penetration.depth_mm"]


def summarize(spec, results: list[dict], tag: str = "", params: dict | None = None, wall_s: float | None = None) -> dict:
    def split(name):
        rows = [r for r in results if r.get("split") == name]
        return {"n": len(rows), "n_success": sum(1 for r in rows if r.get("success")),
                "success_rate": (sum(1 for r in rows if r.get("success")) / len(rows)) if rows else None,
                "score_mean": float(np.mean([r.get("score", 0.0) for r in rows])) if rows else None,
                "seeds": [r.get("seed") for r in rows]}
    focus = spec.focus or []
    agg = {}
    for o in focus:
        for k in KEY_METRICS:
            path = k.format(o=o)
            vals = [P.lookup(r, path) for r in results]
            vals = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if vals:
                agg[path] = {"median": round(float(np.median(vals)), 2), "min": round(min(vals), 2),
                             "max": round(max(vals), 2), "n": len(vals)}
    rows = []
    for r in results:
        m = r.get("metrics") or {}
        rows.append({"seed": r.get("seed"), "split": r.get("split"), "success": r.get("success"),
                     "score": round(float(r.get("score", 0.0)), 2),
                     "failed": [k for k, v in (r.get("criteria") or {}).items() if not v],
                     "fail": m.get("fail"), "error": (r.get("run") or {}).get("error"),
                     "audit_ok": (r.get("audit") or {}).get("ok"), "wall_s": (r.get("run") or {}).get("wall_s"),
                     "out": r.get("out")})
    return {"spec": spec.name, "tag": tag, "params": params, "spec_summary": spec.summary(),
            "tuned": split("tuned"), "held_out": split("held_out"), "aggregate": agg, "rows": rows,
            "wall_s": round(wall_s, 1) if wall_s is not None else None,
            "note": "tuned = seeds the parameters were chosen on; held_out = seeds never used for choosing them"}
