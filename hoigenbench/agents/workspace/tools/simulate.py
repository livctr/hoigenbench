#!/usr/bin/env python
"""Run policy.py in the real environment (the same runner as the official evaluation) and print a summary.

    python tools/simulate.py                         # full episode, summary every 1 s
    python tools/simulate.py --seconds 15 --every 0.25
    python tools/simulate.py --keyframes 2,6,10      # + PNG strips of those instants (cheap: no video)
    python tools/simulate.py --video --name try3     # + mp4s (cam_hands, cam_front at 30 fps) in sim_runs/try3/
    python tools/simulate.py --keyframes 4 --cams cam_side,cam_top    # other cameras (--cams all = every camera)
    python tools/simulate.py --json                  # machine-readable summary

Faster iteration:
    python tools/simulate.py --seconds 12 --save-at 9.5 --name lift      # + sim_runs/lift/state_9.50.npz
    python tools/simulate.py --from sim_runs/lift/state_9.50.npz --seconds 6 --set phase=cap
                                                     # continue from t = 9.5 s (info["start"], info["dev_args"])
    python tools/simulate.py --no-water --seconds 12 # no particles (their mass rides in the bottle): ~6x faster
    python tools/simulate.py --policy work/a.py,work/b.py --seconds 8    # variants in parallel processes
    python tools/simulate.py --sweep grip=0.5,0.7,0.9 --from sim_runs/lift/state_9.50.npz --seconds 5

Each run writes sim_runs/<name>/ (log.npz, log_meta.json, constants.json, summary.txt, keyframes, videos, snapshots).
Keyframes are rendered during the run, only at the requested instants, so they cost almost nothing; a video renders
30 frames per second of every camera it records. The summary is measured by this tool from the log; the benchmark's
scoring rubric is not used here. Times (--keyframes, --save-at) are episode times; --seconds counts from the start
(t = 0, or the snapshot's time with --from). A resumed run continues the original bit for bit if the policy acts the
same from that frame on (the policy object is new: it must pick up from obs, see API.md "Snapshots").
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS / "lib"))
sys.path.insert(0, str(WS / "tools"))
os.environ.setdefault("MUJOCO_GL", "egl")

DEFAULT_CAMS = ["cam_hands", "cam_front"]
HAND_CAMS = ("hand_left", "hand_right")     # close-ups that follow each hand (report.render.VIRTUAL_CAMS)
DEFAULT_JOBS = max(1, min(6, (os.cpu_count() or 3) // 3))


def time_left() -> str:
    dl = os.environ.get("HGB_DEADLINE")
    if not dl:
        return ""
    left = float(dl) - time.time()
    return f"[time budget: {max(0.0, left) / 60:.1f} min left]"


def parse_value(v: str):
    """--set values: JSON when it parses (numbers, true/false/null, lists, quoted strings), else the plain string."""
    try:
        return json.loads(v)
    except (ValueError, TypeError):
        return v


def parse_sets(items: list[str], flag: str = "--set") -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"{flag} expects key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = parse_value(v.strip())
    return out


def keyframe_strips(out: Path, times: list[float], cams: list[str], end_t: float) -> list[Path]:
    """One labelled strip per camera from the runner's keyframe_<cam>_<t>.png files."""
    import numpy as np
    from PIL import Image
    from hoigenbench.report.render import keyframe_strip
    written = []
    for cam in cams:
        imgs, labels = [], []
        for t in times:
            p = out / f"keyframe_{cam}_{t:.2f}.png"
            if p.exists():
                imgs.append(np.asarray(Image.open(p).convert("RGB")))
                labels.append(f"t = {t:g} s" + (f" (end, {end_t:.2f} s)" if t > end_t + 1e-6 else ""))
        if imgs:
            strip = keyframe_strip(imgs, labels, ncols=min(4, len(imgs)))
            # JPEG keeps each strip ~100-200 KB: a large PNG read back as an image overflowed the session's message
            # buffer in a Fable run (and costs more tokens)
            jp = out / f"keyframes_{cam}.jpg"
            Image.fromarray(strip).convert("RGB").save(jp, "JPEG", quality=85)
            written.append(jp)
    return written


# ---- parallel variants -------------------------------------------------------------------------------------------
def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._=+-]+", "-", s).strip("-")[:60]


def variants(a, base_name: str) -> list[dict]:
    """[{name, policy, sets}] from --policy a,b,... and --sweep k=v1,v2 (several --sweep: every combination)."""
    pols = [p.strip() for p in a.policy.split(",") if p.strip()]
    sweeps = []
    for it in a.sweep or []:
        if "=" not in it:
            raise SystemExit(f"--sweep expects key=v1,v2,..., got {it!r}")
        k, vs = it.split("=", 1)
        sweeps.append([(k.strip(), v.strip()) for v in vs.split(",") if v.strip()])
    out = []
    for i, pol in enumerate(pols):
        for combo in itertools.product(*sweeps) if sweeps else [()]:
            parts = [str(i)] if len(pols) > 1 else []
            parts += [f"{k}={v}" for k, v in combo]
            out.append({"name": _safe(f"{base_name}_{'_'.join(parts)}"), "policy": pol,
                        "sets": [f"{k}={v}" for k, v in combo], "label": ", ".join(
                            ([f"policy={pol}"] if len(pols) > 1 else []) + [f"{k}={v}" for k, v in combo])})
    return out


def child_argv(a, v: dict) -> list[str]:
    args = [sys.executable, str(Path(__file__).resolve()), "--policy", v["policy"], "--name", v["name"],
            "--every", str(a.every), "--fps", str(a.fps)]
    for flag, val in (("--seconds", a.seconds), ("--keyframes", a.keyframes), ("--cams", a.cams),
                      ("--from", a.start), ("--save-at", a.save_at)):
        if val not in (None, ""):
            args += [flag, str(val)]
    if a.video:
        args.append("--video")
    if a.no_water:
        args.append("--no-water")
    for s in list(a.set or []) + v["sets"]:
        args += ["--set", s]
    return args


def footer_row(name: str, label: str, rc: int) -> str:
    p = WS / "sim_runs" / name / "summary.json"
    if not p.exists():
        return f"{name:28s} {label:30s} FAILED (exit {rc}): see its output above"
    S = json.loads(p.read_text())
    r = S.get("run", {})
    bits = [f"t_end {float(r.get('sim_s') or 0):6.2f} s", f"wall {float(r.get('tool_wall_s') or 0):5.0f} s"]
    for n, o in (S.get("objects") or {}).items():
        try:
            rise, tilt = 100 * (float(o["max_z"]) - float(o["pos"][0][2])), float(o["max_tilt"])
            if abs(rise) >= 0.1 or tilt >= 1.0 or float(o.get("moved_m") or 0) >= 0.001:
                bits.append(f"{n} max rise {rise:4.1f} cm, max tilt {tilt:3.0f} deg")
        except (KeyError, IndexError, TypeError, ValueError):
            pass
    for k, v in (S.get("extra_final") or {}).items():
        if k.endswith("_angle") and isinstance(v, (int, float)):
            bits.append(f"{k} {57.29578 * v:5.1f} deg")
    P = S.get("particles") or {}
    if P.get("cup_fill_fraction_final") is not None:
        bits.append(f"cup fill {100 * P['cup_fill_fraction_final']:4.0f}%")
    err = r.get("error")
    if err:
        bits.append("ERROR: " + str(err).strip().splitlines()[-1][:80])
    return f"{name:28s} {label:30s} " + " | ".join(bits)


def run_parallel(a, base_name: str) -> int:
    vs = variants(a, base_name)
    jobs = max(1, int(a.jobs or DEFAULT_JOBS))
    print(f"running {len(vs)} variants, {min(jobs, len(vs))} at a time "
          f"({os.cpu_count()} cores; each simulation uses one)", flush=True)
    results = {}

    def go(v):
        t0 = time.time()
        r = subprocess.run(child_argv(a, v), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(WS))
        return v, r.returncode, r.stdout, time.time() - t0

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(go, v) for v in vs]
        for f in as_completed(futs):
            v, rc, out, wall = f.result()
            results[v["name"]] = (v, rc)
            print(f"\n===== variant {v['name']}  ({v['label'] or v['policy']}; {wall:.0f} s wall, exit {rc}) =====")
            print(out.rstrip(), flush=True)
    print("\n===== comparison =====")
    for v in vs:
        print(footer_row(v["name"], v["label"], results[v["name"]][1]))
    print(time_left())
    return 0 if all(rc == 0 for _, rc in results.values()) else 1


# ---- one run -------------------------------------------------------------------------------------------------------
def plan_steps_text(policy) -> str:
    """For a skills plan policy (it has `ex`, a PlanExecutor): each step's status, start / end time and the note of
    its end (why it failed or was skipped), from the executor's own record."""
    ex = getattr(policy, "ex", None)
    state = getattr(ex, "state", None)
    if not state:
        return ""
    notes = {}
    for e in getattr(getattr(ex, "ctx", None), "log", None) or []:
        if e.get("step") and e.get("event") in ("failed", "skipped", "done") and e.get("note"):
            notes[e["step"]] = f"{e['event']}: {e['note']}"
    rows = ["PLAN STEPS (the executor's record; times in s)", f"  {'step':24s} {'status':8s} {'start':>7s} {'end':>7s}  note"]
    for name, st in state.items():
        ts = "-" if st.t_start is None else f"{st.t_start:7.2f}"
        te = "-" if st.t_end is None else f"{st.t_end:7.2f}"
        rows.append(f"  {name:24s} {st.status:8s} {ts:>7s} {te:>7s}  {str(notes.get(name, ''))[:90]}")
    return "\n".join(rows) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default=str(WS / "policy.py"),
                    help="policy.py (or motion.npz) to run; several comma-separated = run them in parallel")
    ap.add_argument("--seconds", type=float, default=None,
                    help="stop the policy after this many seconds (counted from the start, or from the snapshot)")
    ap.add_argument("--every", type=float, default=1.0, help="table resolution in seconds")
    ap.add_argument("--keyframes", default="", help="comma-separated episode times (s) for keyframe strips")
    ap.add_argument("--video", action="store_true", help="also record mp4 videos (slower)")
    ap.add_argument("--fps", type=float, default=30.0, help="video frame rate (default 30)")
    ap.add_argument("--cams", default="", help="comma-separated cameras for keyframes and video "
                                               f"(default {','.join(DEFAULT_CAMS)}; 'all' = every scene camera)")
    ap.add_argument("--name", default=None, help="run name under sim_runs/ (default: a timestamp)")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    ap.add_argument("--save-at", default="", help="comma-separated episode times (s): write a snapshot "
                                                  "sim_runs/<name>/state_<t>.npz at each")
    ap.add_argument("--from", dest="start", default=None,
                    help="start from a snapshot (sim_runs/<run>/state_<t>.npz) instead of t = 0")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="repeatable: passed to the policy in info['dev_args'] (values parsed as JSON when possible)")
    ap.add_argument("--no-water", action="store_true",
                    help="no particles: their mass is added to the bottle (grasp/lift/cap work; nothing pours)")
    ap.add_argument("--sweep", action="append", default=[], metavar="KEY=V1,V2,...",
                    help="repeatable: one run per value (every combination), each with --set KEY=V, in parallel")
    ap.add_argument("--jobs", type=int, default=None,
                    help=f"parallel runs at most (default {DEFAULT_JOBS}); the machine has {os.cpu_count()} cores")
    a = ap.parse_args(argv)

    name = a.name or time.strftime("%H%M%S")
    if "," in a.policy or a.sweep:
        return run_parallel(a, name)

    from hoigenbench.log import Log
    from hoigenbench.sim.env import SnapshotError, no_water_overrides
    from hoigenbench.sim.runner import load_policy, run_policy
    from hoigenbench.tasks import load_task
    from hgb_summary import format_summary, summarize

    constants = json.loads((WS / "scene" / "constants.json").read_text())
    task = load_task(constants["task"])
    out = WS / "sim_runs" / name
    out.mkdir(parents=True, exist_ok=True)
    times = sorted(float(x) for x in a.keyframes.split(",") if x.strip())
    save_at = sorted(float(x) for x in a.save_at.split(",") if x.strip())
    dev_args = parse_sets(a.set)
    scene_cams = list(constants.get("cameras") or DEFAULT_CAMS)
    cams = [c.strip() for c in a.cams.split(",") if c.strip()] or list(DEFAULT_CAMS)
    if cams == ["all"]:
        cams = scene_cams
    bad = [c for c in cams if c not in scene_cams and c not in HAND_CAMS]
    if bad:
        print(f"unknown camera(s) {bad}; the scene's cameras are {scene_cams} (plus {', '.join(HAND_CAMS)})")
        return 2
    start = None
    if a.start:
        start = Path(a.start)
        if not start.is_absolute():
            start = (Path.cwd() / start) if (Path.cwd() / start).exists() else WS / start
        if not start.exists():
            print(f"no snapshot {a.start}")
            return 2
    overrides = no_water_overrides(task) if a.no_water else None

    t0 = time.time()
    try:
        policy_cls = load_policy(a.policy)
    except Exception:
        print(f"could not load {a.policy}:\n{traceback.format_exc()}")
        return 2
    held = {}

    def policy(info):                     # keep the instance: a plan policy's step record is printed below
        inst = hasattr(policy_cls, "act") and not isinstance(policy_cls, type)      # as sim.runner._make
        held["p"] = policy_cls if inst else policy_cls(info)
        return held["p"]
    try:
        run_policy(task, policy, out, video=a.video, video_cams=cams if a.video else None, video_fps=a.fps,
                   keyframes=times or None, keyframe_cams=cams, max_seconds=a.seconds, overrides=overrides,
                   start=start, save_at=save_at or None, dev_args=dev_args)
    except SnapshotError as e:
        print(f"cannot start from {a.start}: {e}")
        return 2
    except Exception:
        # the runner records policy exceptions in the log; reaching here means the run itself failed
        print(f"the run failed:\n{traceback.format_exc()}")
        if not (out / "log.npz").exists():
            return 3
    log = Log.load(out)
    S = summarize(log, constants, every=a.every)
    S["run"]["tool_wall_s"] = time.time() - t0
    S["run"]["max_seconds"] = a.seconds
    S["run"]["start"] = log.meta.get("start")
    S["run"]["no_water"] = bool(log.meta.get("no_water"))
    S["run"]["dev_args"] = dev_args
    text = format_summary(S)
    head = []
    if log.meta.get("start"):
        sp = Path(log.meta["start"]["snapshot"])
        sp = sp.relative_to(WS) if sp.is_relative_to(WS) else sp
        head.append(f"started from {sp} (t = {log.meta['start']['t']:.2f} s; times below are episode times)")
    if a.no_water:
        head.append("no-water mode: no particles (their mass is in the bottle)")
    if dev_args:
        head.append(f"dev_args: {json.dumps(dev_args)}")
    if head:
        text = "\n".join(head) + "\n" + text
    steps = plan_steps_text(held.get("p"))
    if steps:
        text += "\n" + steps
        S["plan_steps"] = steps
    (out / "summary.txt").write_text(text)
    (out / "summary.json").write_text(json.dumps(S, default=str))
    print(json.dumps(S, default=str) if a.json else text)
    if times and not a.json:
        from contacts import snapshot_text
        snap = snapshot_text(log, [t for t in times if log.T and log.t[0] <= t <= log.t[-1] + 1e-6])
        (out / "contacts_at_keyframes.txt").write_text(snap)
        print(snap)
    for note in log.meta.get("notes") or []:
        print(f"note: {note}")
    if times:
        for p in keyframe_strips(out, times, cams, float(log.t[-1]) if log.T else 0.0):
            print(f"keyframes: {p.relative_to(WS)}  (open with Read)")
    for v in sorted(out.glob("video_*.mp4")):
        print(f"video: {v.relative_to(WS)}")
    for s in log.meta.get("snapshots") or []:
        print(f"snapshot: {(out / s).relative_to(WS)}  (continue with --from)")
    print(f"log: {out.relative_to(WS)}/log.npz  {time_left()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
