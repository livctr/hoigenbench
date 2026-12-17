"""hgb: the benchmark's command line. Each subcommand is a thin wrapper over a module function."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cmd_list(a):
    from .tasks import catalog, list_tasks
    tasks = list_tasks()
    print(f"{len(tasks)} of {catalog()['target_count']} scenarios defined")
    for t in tasks:
        print(f"  {t.status:12s} {t.id:18s} {t.title}")


def _csv(s: str | None, conv=str) -> list | None:
    """'a,b' -> [a, b]; None/'' -> None."""
    vals = [conv(x.strip()) for x in (s or "").split(",") if x.strip()]
    return vals or None


def _body_overrides(a) -> dict | None:
    """--body-preset / --body / --body-hand / --pads -> a task.yaml override {"body": {...}} (None if none is given).
    A preset replaces task.yaml's whole body block (sim.body.merge_body); --body, then --body-hand / --pads set single
    keys on top of it."""
    b = {}
    if getattr(a, "body_preset", None):
        b["preset"] = a.body_preset
    if getattr(a, "body", None):
        from .viz import parse_body_args
        b.update(parse_body_args(a.body))
    if getattr(a, "body_hand", None):
        b["hand"] = a.body_hand
    if getattr(a, "pads", None):
        b["pads"] = a.pads
    return {"body": b} if b else None


def _add_body_args(s) -> None:
    from .sim.body import BODY_KEYS, BODY_PRESETS
    s.add_argument("--body-preset", choices=sorted(BODY_PRESETS),
                   help="run with a named body (hoigenbench.sim.body.BODY_PRESETS; v3 = docs/CONTRACT.md section 10.5) "
                        "instead of task.yaml's body block; the flags below override single keys")
    s.add_argument("--body", action="append", metavar="KEY=VALUE",
                   help=f"override one task.yaml body key (repeatable or comma-separated): {', '.join(BODY_KEYS)}")
    s.add_argument("--body-hand", choices=["v1", "v2"], help="override task.yaml body.hand")
    s.add_argument("--pads", choices=["on", "off"], help="override task.yaml body.pads (on needs hand v2)")


def cmd_scene(a):
    from .sim.scene import build_scene
    from .tasks import load_task
    scene = build_scene(load_task(a.task), overrides=_body_overrides(a))
    print(json.dumps(scene.summary(), indent=1))
    if a.xml:
        Path(a.xml).write_text(scene.xml)
    if a.render:
        from .report.render import render_scene_views
        render_scene_views(scene, a.render)


def cmd_run(a):
    from .sim.runner import load_policy, run_policy
    from .tasks import load_task
    task = load_task(a.task)
    log = run_policy(task, load_policy(a.policy), a.out, video=a.video, max_seconds=a.max_seconds,
                     overrides=_body_overrides(a), keyframes=_csv(a.keyframes, float),
                     keyframe_cams=_csv(a.keyframe_cams), video_cams=_csv(a.video_cams), video_fps=a.video_fps)
    m = log.meta
    print(f"wrote {a.out} ({log.T} frames, {m.get('wall_time_s')} s wall, RTF {m.get('realtime_factor')}"
          f"{', error: ' + str(m['error']).splitlines()[-1] if m.get('error') else ''})")


def cmd_eval(a):
    from .rubric.engine import evaluate_run
    res = evaluate_run(a.run_dir, task_id=a.task)
    print(f"{res['task']}: {res['total']:.1f} / 100")
    for it in res["items"]:
        print(f"  {it['id']:4s} {it['points']:5.2f}/{it['pts']:<3g} {it['requirement'][:70]}")


def cmd_report(a):
    from .report.html import build_report
    out = build_report(a.run_dir, a.out)
    print(f"wrote {out}")


def cmd_agent(a):
    from .agents.claude_code import run_agent
    body = (_body_overrides(a) or {}).get("body")
    run_agent(task_id=a.task, model=a.model, out_root=a.out, budget_min=a.budget_min, max_subagents=a.subagents,
              show_rubric=a.show_rubric, dry_run=a.dry_run, body=body, grasp_library=a.grasp_library,
              skills=a.skills)


def cmd_skilltest(a):
    from .harness.__main__ import main
    raise SystemExit(main(a.args))


def cmd_smplx(a):
    """SMPL-X subjects (hoigenbench.sim.smplx_body): install the user's model files, (re)generate subjects."""
    from .sim import smplx_body as S
    if a.smplx_cmd == "install":
        for p in S.install(a.src):
            print(f"installed {p}")
        print("next: hgb smplx build --id neutral   (or any use of subject {set: smplx, version: v1_1, id: neutral})")
    elif a.smplx_cmd == "build":
        ids = list(S.GENDERS) if a.all else [a.id]
        for sid in ids:
            r = S.build(sid)
            print(f"{sid}: {S.subject_dir(sid)} ({r['seconds']} s): mass {r['mass_kg']:.2f} kg, stature "
                  f"{100 * r['stature_m']:.1f} cm, link origins vs SMPL-X joints {r['checks']['check_smplx_joint_max_err_m']:.1e} m")
            if a.fit:
                from .sim import colliders as C
                from .sim import hand as H
                subj = {"set": S.SET, "version": S.VERSION, "id": sid}
                print(f"  capsules: {C.write_capsule_cache(subj, processes=a.processes).name}")
                for pads in (True, False):
                    for col in ("hull", "capsule"):
                        H.hand_geometry(subj, "Right", pads=pads, colliders=col)
                print("  hand geometry cached (hull template, hand capsules)")
    else:
        print(json.dumps(S.status(), indent=1))


def cmd_view(a):
    from .viz.live import main_from_args
    rc = main_from_args(a)
    if rc:
        raise SystemExit(rc)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["skilltest"]:                  # pass everything (incl. --help) through to the harness's own parser
        from .harness.__main__ import main as harness_main
        raise SystemExit(harness_main(argv[1:]))
    if argv[:1] == ["grasptest"]:                  # the grasp bench (hoigenbench/grasp; docs/PRIMITIVES.md section F): its own parser
        from .grasp.__main__ import main as grasp_main
        raise SystemExit(grasp_main(argv[1:]))
    if argv[:1] == ["taskcheck"]:                  # the task kit's readiness check (hoigenbench/taskkit; docs/AUTHORING.md s.11)
        from .taskkit.check import main as taskcheck_main
        raise SystemExit(taskcheck_main(argv[1:]))
    p = argparse.ArgumentParser(prog="hgb")
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("list").set_defaults(fn=cmd_list)

    s = sp.add_parser("scene", help="build a task's scene; print a summary, optionally write MJCF / renders")
    s.add_argument("task"); s.add_argument("--xml"); s.add_argument("--render", help="output dir for images")
    _add_body_args(s)
    s.set_defaults(fn=cmd_scene)

    s = sp.add_parser("run", help="run a policy (policy.py or motion.npz) in a task and write the log")
    s.add_argument("task"); s.add_argument("--policy", required=True); s.add_argument("--out", required=True)
    s.add_argument("--video", action="store_true"); s.add_argument("--max-seconds", type=float)
    s.add_argument("--video-cams", help="comma-separated cameras for --video (default: every scene camera)")
    s.add_argument("--video-fps", type=float, default=30.0)
    s.add_argument("--keyframes", help="comma-separated times (s): PNG keyframes rendered during the run (no video)")
    s.add_argument("--keyframe-cams", help="comma-separated cameras for --keyframes (default: cam_hands,cam_front)")
    _add_body_args(s)
    s.set_defaults(fn=cmd_run)

    s = sp.add_parser("eval", help="score a run directory with its task's rubric -> score.json")
    s.add_argument("run_dir"); s.add_argument("--task")
    s.set_defaults(fn=cmd_eval)

    s = sp.add_parser("report", help="HTML report for a scored run directory")
    s.add_argument("run_dir"); s.add_argument("--out")
    s.set_defaults(fn=cmd_report)

    s = sp.add_parser("agent", help="let a model (Claude Code headless) attempt a task, then score it")
    s.add_argument("task"); s.add_argument("--model", default="claude-fable-5-1")
    s.add_argument("--out", default="results"); s.add_argument("--budget-min", type=float, default=90)
    s.add_argument("--subagents", type=int, default=2); s.add_argument("--show-rubric", action="store_true")
    s.add_argument("--dry-run", action="store_true", help="build the workspace only")
    s.add_argument("--grasp-library", action="store_true",
                   help="give the model the grasp primitives (hoigenbench.grasping, API.md section 9)")
    s.add_argument("--skills", default="off", choices=("off", "v1"),
                   help="skill library + skill harness exposure (API.md section 10); off = as earlier runs")
    _add_body_args(s)
    s.set_defaults(fn=cmd_agent)

    s = sp.add_parser("skilltest", help="skill acceptance harness (python -m hoigenbench.harness; "
                                        "docs/PRIMITIVES.md section F)", add_help=False)
    s.add_argument("args", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_skilltest)

    s = sp.add_parser("grasptest", help="grasp bench: catalog objects x grasp families (python -m hoigenbench.grasp; "
                                        "docs/PRIMITIVES.md section F)", add_help=False)
    s.add_argument("args", nargs=argparse.REMAINDER)
    s.set_defaults(fn=lambda a: None)

    s = sp.add_parser("taskcheck", help="is a task folder ready for QA? (hoigenbench/taskkit/check.py; docs/AUTHORING.md "
                                        "section 11)", add_help=False)
    s.add_argument("args", nargs=argparse.REMAINDER)
    s.set_defaults(fn=lambda a: None)

    s = sp.add_parser("smplx", help="SMPL-X subjects: install the model files (not redistributable), build subjects")
    ss = s.add_subparsers(dest="smplx_cmd", required=True)
    t = ss.add_parser("install", help="copy SMPLX_{NEUTRAL,MALE,FEMALE}.npz from the SMPL-X v1.1 download "
                                      "(https://smpl-x.is.tue.mpg.de) into hoigenbench/assets/smplx/")
    t.add_argument("src", help="the downloaded zip (models_smplx_v1_1.zip) or a folder holding the npz files")
    t = ss.add_parser("build", help="(re)generate a subject's body.xml, subject.json, skin and hand rig")
    t.add_argument("--id", default="neutral", choices=["neutral", "male", "female"])
    t.add_argument("--all", action="store_true", help="every id")
    t.add_argument("--fit", action="store_true", help="also fit and cache the capsule colliders and hand geometry")
    t.add_argument("--processes", type=int, default=2, help="capsule fit worker processes (with --fit)")
    ss.add_parser("status", help="which model files and subjects are present")
    s.set_defaults(fn=cmd_smplx)

    from .viz import VIEW_HELP, add_view_args          # light module: no mujoco import
    s = sp.add_parser("view", help="live MuJoCo viewer of the simulated body (scenarios, contacts, limits)",
                      description=VIEW_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_view_args(s)
    s.set_defaults(fn=cmd_view)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
