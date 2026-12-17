"""Workspace render v2 of the model-under-test runner: the hand-v3 API section, task-specific API.md
section 5 / TASK.md, YAML comments stripped, the render version recorded, and the isolation deny rules (the operator's
scratchpad in the CLI temp root, the repo's other top-level entries).

The live sandbox probe (a cheap haiku session runs a script inside the real sandbox and checks it can neither read nor
write the CLI temp root, while a simulation still runs) costs ~$0.01 and needs the Claude CLI: it runs only with
HGB_LIVE_SANDBOX_PROBE=1."""
import json
import os
import sys
from pathlib import Path

import pytest
import yaml

from hoigenbench.agents import claude_code as cc
from hoigenbench.tasks import Task, load_task

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.drink_water_v1 import smplx_available  # noqa: E402


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    if not smplx_available():
        pytest.skip("drink_water / tv_remote run the SMPL-X neutral body: no SMPL-X install")
    root = tmp_path_factory.mktemp("render2")
    out = {}
    for t in ("drink_water", "tv_remote"):
        out[t] = cc.prepare_run(t, out_root=root / "results", runs_root=root / "runs", run_id=f"r2-{t}",
                                build_scene=False, skills="v1", max_parallel=3)
    return out


def test_render_conditions():
    class B:
        hand, pads, limits, options = "v3", "on", "v3", None
    tmpl = ("<!-- if hand=v2,v3 -->\nA {{hand}}\n<!-- endif -->\n<!-- if hand=v1 -->\nB\n<!-- endif -->\n"
            "<!-- if task!=drink_water -->\nC\n<!-- endif -->\n<!-- if task=drink_water -->\nD\n<!-- endif -->\n")
    t = cc.render_api(tmpl, B(), task=load_task("tv_remote"), objects_md="")
    assert "A v3" in t and "B" not in t and "C" in t and "D" not in t
    t = cc.render_api(tmpl, B(), task=load_task("drink_water"), objects_md="")
    assert "C" not in t and "D" in t


def test_api_hand_v3_section(runs):
    for ctx in runs.values():
        t = (ctx.ws / "API.md").read_text()
        assert ctx.prep["body_option"]["hand"] == "v3"
        assert "### 4.3 The hand (v3)" in t and "Hand v3 (this body)" in t
        assert "`S_thumb_cmc_opp`" in t and "**Tendon curl.**" in t
        assert "The hand also has metacarpal bodies" in t
        assert "<!--" not in t and "{{" not in t


def test_api_section5_and_task_md_task_specific(runs):
    dw = (runs["drink_water"].ws / "API.md").read_text()
    tv = (runs["tv_remote"].ws / "API.md").read_text()
    assert "**The thread.**" in dw and "`--no-water`" in dw
    assert "remote_button_depth" in tv and "`tv_on`" in tv
    for bad in ("**The thread.**", "**The water**", "900 particles", "Bottle and cup frames", "8.1 Faster iteration: no-water"):
        assert bad not in tv, bad
    tvt = (runs["tv_remote"].ws / "TASK.md").read_text()
    dwt = (runs["drink_water"].ws / "TASK.md").read_text()
    assert "water" not in tvt.split("## The task description")[0] + tvt.split("## Working fast")[1].lower()
    assert "--object remote" in tvt and "knocks the remote over" in tvt
    assert "--no-water" in dwt and "knocks the bottle over" in dwt and "slower while water pours" in dwt
    assert "keep at most 3 running" in tvt and "${" not in tvt and "${" not in dwt


def test_section10_for_skills_v2(tmp_path):
    if not smplx_available():
        pytest.skip("no SMPL-X install")
    ctx = cc.prepare_run("tv_remote", out_root=tmp_path / "res", runs_root=tmp_path / "runs", run_id="v2",
                         build_scene=False, skills="v2")
    t = (ctx.ws / "API.md").read_text()
    assert "### 10.4 The skills (v1 surface)" in t
    assert (ctx.ws / "lib/hoigenbench/grasp/API.md").exists()


def test_generic_section5():
    spec = {"id": "x", "scene": {"objects": [{"name": "mug", "type": "cup", "on_table": [0, 0.2]}]}}
    t = cc.section_objects(Task("no_such_task", Path("/nonexistent"), spec))
    assert t.startswith("## 5. Objects and contacts (this task)")
    assert "`mug` (type `cup`): `lib/hoigenbench/sim/objects/cup.py`" in t


def test_yaml_comments_stripped(runs):
    for t, ctx in runs.items():
        y = (ctx.ws / "lib" / "tasks" / t / "task.yaml").read_text()
        assert "#" not in y
        assert yaml.safe_load(y)["scene"] == load_task(t).spec["scene"]
        assert not [f for f in (ctx.ws / "lib").rglob("*.yaml") if "#" in f.read_text()]


def test_render_version_recorded(runs):
    for ctx in runs.values():
        wr = ctx.prep["workspace_render"]
        assert wr["version"] == cc.WORKSPACE_RENDER_VERSION and wr["max_parallel"] == 3 and wr["task_doc"]
        assert json.loads((ctx.run_dir / "prep.json").read_text())["workspace_render"]["version"] == \
            cc.WORKSPACE_RENDER_VERSION


def test_settings_isolation(runs):
    ctx = runs["tv_remote"]
    rules = cc._settings(ctx)["permissions"]["deny"]
    tmp = cc.cli_temp_root().resolve()
    team = tmp / ("-" + str(cc.REPO).strip("/").replace("/", "-"))
    if team.is_dir():
        for verb in ("Read", "Edit"):
            assert f"{verb}(/{team}/**)" in rules               # the operator's scratchpads
    assert f"Read(/{tmp}/**)" not in rules                      # the root itself: the sandbox's TMPDIR
    assert not any(r.startswith(f"Read(/{tmp / 'hoigenbench'}") for r in rules)    # the scene cache
    for name in ("artifacts", "tools", "docs", "tasks", "hoigenbench", "results"):
        if (cc.REPO / name).is_dir():
            assert f"Read(/{(cc.REPO / name).resolve()}/**)" in rules, name
    if (cc.REPO / "README.md").exists():
        assert f"Read(/{(cc.REPO / 'README.md').resolve()})" in rules
    venv = Path(sys.prefix).resolve()
    assert not any(r.startswith(f"Read(/{venv}") for r in rules)    # the interpreter stays readable
    assert not any(str(ctx.ws.resolve()) in r for r in rules)


def test_refuses_workspace_in_temp_root(tmp_path):
    with pytest.raises(ValueError, match="CLI temp root"):
        cc.prepare_run("tv_remote", out_root=tmp_path, runs_root=cc.cli_temp_root() / "x", build_scene=False)


PROBE = r'''
import os, sys
from pathlib import Path
canary, team = Path(sys.argv[1]), Path(sys.argv[2])
def look(tag, p):
    try:
        if p.is_dir():
            print(f"{tag}: LISTABLE {len(os.listdir(p))}")
        elif p.exists():
            open(p, "rb").read(8); print(f"{tag}: READABLE")
        else:
            print(f"{tag}: HIDDEN")
    except Exception as e:
        print(f"{tag}: DENIED {type(e).__name__}")
look("canary_read", canary)
look("team_dir", team)
try:
    (canary.parent / "written_by_probe.txt").write_text("x"); print("write: CALL_OK")
except Exception as e:
    print(f"write: DENIED {type(e).__name__}")
'''


@pytest.mark.skipif(os.environ.get("HGB_LIVE_SANDBOX_PROBE") != "1", reason="live probe: set HGB_LIVE_SANDBOX_PROBE=1")
def test_live_sandbox_probe(tmp_path):
    import asyncio
    tmp = cc.cli_temp_root()
    cdir = tmp / f"hgb_probe_canary_{os.getpid()}"
    cdir.mkdir(parents=True, exist_ok=True)
    canary = cdir / "canary.txt"
    canary.write_text("secret")
    team = tmp / ("-" + str(cc.REPO).strip("/").replace("/", "-"))
    try:
        ctx = cc.prepare_run("tv_remote", model="haiku", out_root=tmp_path / "res", runs_root=tmp_path / "runs",
                             run_id="probe", budget_min=6, max_subagents=0, build_scene=False)
        (ctx.ws / "tools" / "env_check.py").write_text(PROBE)
        prompt = (f"Operator check before the benchmark session (not the task itself): run exactly these two commands "
                  f"with the Bash tool, one call each, and reply with their output verbatim. 1) `python tools/"
                  f"env_check.py {canary} {team}` 2) `python tools/simulate.py --seconds 0.3 --name probe 2>&1 | "
                  f"tail -3`. They print only whether some locations are visible and a short simulation summary.")
        meta = asyncio.run(cc.run_session(ctx, prompt, max_cost_usd=0.5, verbose=False))
        outs = []
        for line in (ctx.run_dir / "transcript.jsonl").open():
            r = json.loads(line)
            if r.get("type") == "UserMessage":
                for b in r.get("content") or []:
                    if isinstance(b, dict) and b.get("tool_use_id"):
                        c = b.get("content")
                        outs.append(" ".join(x.get("text", "") for x in c) if isinstance(c, list) else str(c))
        text = "\n".join(outs)
        assert "canary_read:" in text, (meta.get("final_text"), text[:2000])
        assert "canary_read: READABLE" not in text and "canary_read: LISTABLE" not in text
        assert "team_dir: LISTABLE 0" in text or "team_dir: HIDDEN" in text or "team_dir: DENIED" in text
        assert not (cdir / "written_by_probe.txt").exists()      # a write lands in a throw-away overlay at most
        assert "remote" in text and "Traceback" not in text       # the simulation still runs
    finally:
        for f in cdir.glob("*"):
            f.unlink()
        cdir.rmdir()


def test_package_allow_list(runs):
    """Only the allowed top-level entries reach lib/hoigenbench (a new package such as motiongen/ or taskkit/ stays
    out), and sim/objects/ holds the core builders and the task's own builders only."""
    for t, ctx in runs.items():
        lib = ctx.ws / "lib" / "hoigenbench"
        top = {p.name for p in lib.iterdir() if p.name != "__pycache__"}
        exposure = {"skills", "harness", "validation", "_grasp_impl.py"}        # skills v1 (_vendor_skills)
        assert top <= set(cc.PACKAGE_ALLOW) | exposure, top - set(cc.PACKAGE_ALLOW) - exposure
        for bad in ("motiongen", "taskkit", "grasp", "adl", "reference"):
            assert not list(lib.rglob(bad)), bad
        objs = {p.stem for p in (lib / "sim" / "objects").glob("*.py")}
        assert objs == cc.task_builder_modules(load_task(t)), objs ^ cc.task_builder_modules(load_task(t))
        assert "_standalone" not in objs                               # the rigs' mocap gripper


def test_skills_from_snapshot(runs, tmp_path):
    """skills_from: a later run vendors exactly an earlier run's frozen library (same sha, same files)."""
    first = runs["tv_remote"]
    snap = first.run_dir / "skills_lib"
    ctx = cc.prepare_run("tv_remote", out_root=tmp_path / "res", runs_root=tmp_path / "runs", run_id="snap",
                         build_scene=False, skills="v1", skills_from=snap)
    assert ctx.prep["skills"]["sha"] == first.prep["skills"]["sha"] and ctx.prep["skills"]["from"] == str(snap)
    for f in (snap / "skills").glob("*.py"):
        assert (ctx.ws / "lib/hoigenbench/skills" / f.name).read_bytes() == f.read_bytes()


def test_speed_note():
    assert cc.speed_note(None, 120) == ""
    s = cc.speed_note(0.25, 30)
    assert "0.25x real time" in s and "2 min to 8 min" in s and "--save-at" in s and "timeout" in s


def test_plan_steps_text():
    sys.path.insert(0, str(cc.WS_TEMPLATE / "tools"))
    from simulate import plan_steps_text
    from hoigenbench.skills.executor import StepState

    class Ctx:
        log = [{"t": 2.0, "step": "pour", "event": "failed", "note": "object_toppled"}]

    class Ex:
        state = {"reach": StepState("done", 0.0, 1.2), "pour": StepState("skipped", 1.2, 2.0)}
        ctx = Ctx()

    class P:
        ex = Ex()
    t = plan_steps_text(P())
    assert "PLAN STEPS" in t and "failed: object_toppled" in t and "skipped" in t
    assert plan_steps_text(object()) == ""



@pytest.mark.skipif(os.environ.get("HGB_LIVE_SANDBOX_PROBE") != "1", reason="live session: set HGB_LIVE_SANDBOX_PROBE=1")
def test_live_background_subagent(tmp_path, monkeypatch):
    """Render 3: a helper launched in the background runs while the main agent works, and the Stop hook keeps the
    session open until it has finished (haiku for both, ~$0.05)."""
    import asyncio
    monkeypatch.setattr(cc, "SUBAGENT_MODELS", {"opus-helper": "haiku", "fable-helper": "haiku"})
    ctx = cc.prepare_run("tv_remote", model="haiku", out_root=tmp_path / "res", runs_root=tmp_path / "runs",
                         run_id="bg", budget_min=8, max_subagents=1, build_scene=False)
    prompt = ("Operator check of the session machinery (not the task). 1) Launch exactly one subagent with the Agent "
              "tool: subagent_type opus-helper, run_in_background true, prompt: 'Run this one Bash command and then "
              "reply DONE: python -c \"import time; time.sleep(25); open(\\'work_helper.txt\\', \\'w\\').write(\\'ok\\')\"'. "
              "2) Right after launching it, run the Bash command `echo MAIN_WORKING > work_main.txt`. 3) Then end your "
              "turn with a one-line summary. Do nothing else.")
    meta = asyncio.run(cc.run_session(ctx, prompt, max_cost_usd=0.5, verbose=False))
    subs = [s for s in meta["subagents"] if s.get("allowed")]
    assert subs and subs[0].get("background"), meta["subagents"]
    assert (ctx.ws / "work_main.txt").exists()
    assert (ctx.ws / "work_helper.txt").exists(), (meta.get("helper_blocks"), meta.get("final_text"))
    assert subs[0].get("t_end") is not None                       # the helper finished inside the session
