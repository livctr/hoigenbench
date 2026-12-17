"""Development runs of an ADL plan policy on a task, with snapshots, no-water mode and keyframes (no workspace needed).

    python -m hoigenbench.agents.adl.devrun --name lift --seconds 14 --no-water --save-at 9.5 --keyframes 3,6,9
    python -m hoigenbench.agents.adl.devrun --name cap --from results/adl/runs/lift/state_9.50.npz --seconds 10 --no-water
    python -m hoigenbench.agents.adl.devrun --name full --video                   # the whole episode with water
    python -m hoigenbench.agents.adl.devrun --name full --eval                    # ... and score it with the rubric
    python -m hoigenbench.agents.adl.devrun --audit                               # the classified no-glue audit only
(The object options, bottle neck_version 2 + smooth walls, are on in task.yaml since 2026-11-13; --objects-v2 is a no-op.)

Defaults: task drink_water, policy hoigenbench/agents/adl/drink_water_policy.py, output results/adl/runs/<name>/.
`--set key=value` -> info["dev_args"]. The same runner as `hgb run` (hoigenbench.sim.runner.run_policy); the
official gate is still `hgb run` + `hgb eval` from the initial state with water. The classified audit
(hoigenbench.skills.audit) is written to audit.json in the run folder on every run.
Compute: one process per invocation; prefix with `nice -n 10` and OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TOOLS = REPO / "hoigenbench" / "agents" / "workspace" / "tools"
DEFAULT_POLICY = Path(__file__).resolve().parent / "drink_water_policy.py"


def parse_sets(items: list[str]) -> dict:
    out = {}
    for s in items:
        k, _, v = s.partition("=")
        try:
            out[k] = json.loads(v)
        except Exception:
            out[k] = v
    return out


OBJECT_V2 = {"threaded_bottle": {"neck_version": 2, "smooth_walls": True}, "cup": {"smooth_walls": True}}


def object_overrides(task, overrides: dict | None = None, params_by_type: dict | None = None) -> dict:
    """`overrides` plus object params merged per object type (the object-physics option: bottle
    {neck_version: 2, smooth_walls: true}, cup {smooth_walls: true}). Scene object lists replace as a whole, so the
    merged list is rebuilt from the task spec (the no_water_overrides pattern)."""
    import copy
    from hoigenbench.sim.scene import merged_spec
    params_by_type = OBJECT_V2 if params_by_type is None else params_by_type
    spec = merged_spec(task, overrides)
    objs = copy.deepcopy((spec.get("scene") or {}).get("objects") or [])
    for o in objs:
        extra = params_by_type.get(o.get("type"))
        if extra:
            o["params"] = {**(o.get("params") or {}), **extra}
    out = copy.deepcopy(overrides or {})
    out.setdefault("scene", {})
    out["scene"] = {**out["scene"], "objects": objs}
    return out


def perturbed_overrides(task, overrides: dict | None, seed: int, d: float = 0.01) -> dict:
    """`overrides` with every object placed `on_table` moved uniformly within +-d (x and y) by rng 7000 + seed: a perturbed
    start for generalisation runs of a plan tuned on the official start (scene object lists replace as a whole, so the
    list is rebuilt from the merged spec, as in object_overrides)."""
    import copy
    import numpy as np
    from hoigenbench.sim.scene import merged_spec
    spec = merged_spec(task, overrides)
    objs = copy.deepcopy((spec.get("scene") or {}).get("objects") or [])
    rng = np.random.default_rng(7000 + int(seed))
    for o in objs:
        if "on_table" in o:
            dx, dy = rng.uniform(-d, d, 2)
            o["on_table"] = [float(o["on_table"][0] + dx), float(o["on_table"][1] + dy)]
    out = copy.deepcopy(overrides or {})
    out["scene"] = {**(out.get("scene") or {}), "objects": objs}
    return out


PERTURB_FILE = REPO / "results" / "adl" / "perturbation_draft.yaml"


def perturbation_protocol(path=None) -> dict:
    import yaml
    return yaml.safe_load(Path(path or PERTURB_FILE).read_text())


def start_offsets(start_id: str, path=None) -> dict:
    p = perturbation_protocol(path)
    s = next((x for x in (p.get("tuning") or []) + (p.get("held_out") or []) if x["id"] == start_id), None)
    if s is None:
        raise KeyError(f"unknown start {start_id!r} in {path or PERTURB_FILE}")
    return s


def start_overrides(task, overrides: dict | None, start_id: str, scale: float = 1.0, path=None) -> dict:
    """`overrides` with the bottle and the cup moved by the fixed offsets of start `start_id` (x scale) on the table."""
    import copy
    from hoigenbench.sim.scene import merged_spec
    s = start_offsets(start_id, path)
    spec = merged_spec(task, overrides)
    objs = copy.deepcopy((spec.get("scene") or {}).get("objects") or [])
    for o in objs:
        d = s.get(o.get("name"))
        if d is not None and "on_table" in o:
            o["on_table"] = [round(float(o["on_table"][0]) + scale * float(d[0]), 5),
                             round(float(o["on_table"][1]) + scale * float(d[1]), 5)]
    out = copy.deepcopy(overrides or {})
    out["scene"] = {**(out.get("scene") or {}), "objects": objs}
    return out


def run_audit(task, overrides=None) -> dict:
    from hoigenbench.sim.env import Env
    from hoigenbench.skills.audit import audit_run, format_audit
    env = Env(task, overrides=overrides)
    env.reset()
    rep = audit_run(env.model, env, env.info)
    print(format_audit(rep))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="drink_water")
    ap.add_argument("--policy", default=str(DEFAULT_POLICY))
    ap.add_argument("--name", default=None)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--no-water", action="store_true")
    ap.add_argument("--save-at", default="")
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--keyframes", default="")
    ap.add_argument("--cams", default="cam_hands,cam_front")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--body", action="append", default=[], metavar="KEY=VALUE",
                    help="task.yaml body overrides, e.g. --body impedance=v4 --body grip_floor=0.02 (the stiffness option)")
    ap.add_argument("--eval", action="store_true", help="score the run with the task's rubric afterwards")
    ap.add_argument("--audit", action="store_true", help="only run the classified audit on the task's scene")
    ap.add_argument("--perturb", type=int, default=None, metavar="SEED",
                    help="perturbed start (generalisation evidence, not the official start): the bottle and the cup each moved "
                         "uniformly within +-d on the table (rng 7000 + SEED); d from --perturb-d (m, default 0.01)")
    ap.add_argument("--perturb-d", type=float, default=0.01)
    ap.add_argument("--start-id", default=None, metavar="ID",
                    help="a fixed perturbed start from results/adl/perturbation_draft.yaml (t1-t8 tuning, h101-h110 held out)")
    ap.add_argument("--start-scale", type=float, default=1.0, help="scale of that start's offsets (0.5 = the +-1 cm set)")
    ap.add_argument("--start-file", default=str(PERTURB_FILE))
    ap.add_argument("--objects-v2", action="store_true",
                    help="(no-op since task.yaml turned the object options on, 2026-11-13 late) bottle {neck_version: 2, "
                         "smooth_walls: true}, cup {smooth_walls: true}; kept for older command lines")
    a = ap.parse_args(argv)

    from hoigenbench.tasks import load_task
    from hoigenbench.sim.env import no_water_overrides
    task = load_task(a.task)
    overrides = no_water_overrides(task) if a.no_water else None
    if a.body:
        from hoigenbench.viz import parse_body_args
        overrides = {**(overrides or {}), "body": parse_body_args(a.body)}
    if a.objects_v2:
        overrides = object_overrides(task, overrides)
    if a.perturb is not None:
        overrides = perturbed_overrides(task, overrides, a.perturb, a.perturb_d)
    if a.start_id:
        overrides = start_overrides(task, overrides, a.start_id, a.start_scale, a.start_file)
    if a.audit:
        rep = run_audit(task, overrides)
        return 0 if rep["ok"] else 1

    from hoigenbench.log import Log
    from hoigenbench.sim.runner import load_policy, run_policy
    sys.path.insert(0, str(TOOLS))
    from hgb_summary import format_summary, summarize

    name = a.name or time.strftime("%H%M%S")
    out = REPO / "results" / "adl" / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    times = sorted(float(x) for x in a.keyframes.split(",") if x.strip())
    save_at = sorted(float(x) for x in a.save_at.split(",") if x.strip())
    cams = [c for c in a.cams.split(",") if c]
    t0 = time.time()
    policy = load_policy(a.policy)
    log = run_policy(task, policy, out, video=a.video, video_cams=cams if a.video else None, keyframes=times or None,
                     keyframe_cams=cams, max_seconds=a.seconds, overrides=overrides, start=a.start,
                     save_at=save_at or None, dev_args={"log_dir": str(out), **parse_sets(a.set)})
    print(f"run {name}: {time.time() - t0:.0f} s wall -> {out}")
    constants = log.meta.get("constants") or json.loads((out / "constants.json").read_text()) if (out / "constants.json").exists() else {}
    try:
        S = summarize(log, constants, every=a.every)
        print(format_summary(S))
    except Exception as e:
        print(f"(summary failed: {e!r})")
    if log.meta.get("error"):
        print("POLICY ERROR:", log.meta["error"])
    try:
        from hoigenbench.sim.env import Env
        from hoigenbench.skills.audit import audit_run, format_audit
        env = Env(task, overrides=overrides)
        env.reset()
        rep = audit_run(env.model, env, env.info)
        (out / "audit.json").write_text(json.dumps({k: v for k, v in rep.items() if k != "base"}, indent=1, default=str))
        print(format_audit(rep))
    except Exception as e:
        print(f"(audit failed: {e!r})")
    if a.eval:
        from hoigenbench.cli import main as hgb
        hgb(["eval", str(out)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
