"""Let a model under test attempt a hoigenbench task through the Claude Agent SDK, then evaluate it officially.

    from hoigenbench.agents.claude_code import run_agent
    run_agent("drink_water", model="claude-fable-5-1", budget_min=90, max_subagents=2)
    run_agent("drink_water", dry_run=True)          # build the workspace only
    run_agent("drink_water", body={"hand": "v2", "pads": "on"})   # body override (task.yaml `body:`), also used
                                                                   # by the official run (hgb run --body-hand/--pads)

Layout of one attempt (run_id = "<model>-<YYYYmmdd-HHMMSS>"):

    runs/<run_id>/<task>/workspace/      the model's sandbox (cwd of the session)
        TASK.md  API.md  policy.py       task text + rules, policy API (rendered for this body), starter policy
        scene/   constants.json, scene.xml, body.md (measured actuator table), <camera>.png (initial renders)
        tools/   simulate.py, scene_info.py, hgb_summary.py
        lib/     vendored copy of hoigenbench (without rubric/; assets/people/ = only this task's subject),
                 tasks/<task>/{task.yaml,text.md}
        .venv/   thin venv: the repo venv's site-packages + lib/ (the repo's editable install is NOT visible)
        sim_runs/                        outputs of tools/simulate.py
    <out_root>/<run_id>/<task>/          the official run directory (report input, see report/html.py)
        transcript.jsonl  agent_meta.json  cli_transcript.jsonl  subagents/   the session
        policy.py  policy_data/          the submission, copied from the workspace at the end
        text.md  scene/<camera>.png      what the model was shown
        log.npz  log_meta.json  constants.json  video_<cam>.mp4  official_run.log   fresh run_policy(video=True)
        score.json  report.html          evaluate_run + build_report

Isolation (best effort, see `Guard` and `_settings`): a PreToolUse hook confines file tools to the workspace and
screens Bash commands for paths outside it; Bash runs inside Claude Code's bubblewrap sandbox with read access to
the repo's tasks/, hoigenbench/, docs/, tests/, results/, other runs, sibling repos and ~/.claude denied and no
network; the workspace's interpreter does not see the repo's editable install. The subagent cap is enforced by the
same hook on the Agent/Task tool: only `opus-helper` / `fable-helper` (AgentDefinitions pinned to Opus / Fable),
at most `max_subagents` launches, every attempt logged.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import re
import shlex
import shutil
import string
import subprocess
import sys
import sysconfig
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..tasks import REPO, TASKS_DIR, load_task

WS_TEMPLATE = Path(__file__).resolve().parent / "workspace"
RUNS_ROOT = REPO / "runs"
SUBAGENT_MODELS = {"opus-helper": "claude-opus-5-5", "fable-helper": "claude-fable-5-1"}
SUBAGENT_TOOLS = ["Read", "Write", "Edit", "Bash", "Glob", "Grep"]
MAIN_TOOLS = ["Read", "Write", "Edit", "Bash", "Glob", "Grep", "Agent", "TodoWrite"]
FILE_TOOLS = {"Read": ["file_path"], "Write": ["file_path"], "Edit": ["file_path"], "MultiEdit": ["file_path"],
              "NotebookEdit": ["notebook_path"], "NotebookRead": ["notebook_path"], "Glob": ["path", "pattern"],
              "Grep": ["path", "glob"], "LS": ["path"]}
WRITE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
SECRET_WORDS = ("hoigenbench/rubric", "rubric.py", "hmg_rubric", "hmg.txt", "/source/", "rubric/engine")
POLICY_DATA_MAX_BYTES = 200 * 1024 * 1024
CLI_ENV_DROP = ("CLAUDE_CODE_", "CLAUDE_PID", "CLAUDE_EFFORT", "CLAUDE_AGENT_SDK", "AI_AGENT", "CLAUDECODE",
                "VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")

SYSTEM_APPEND = """
# Benchmark session
You are the model under test in hoigenbench, a physics benchmark of human-object interaction motion generation.
There is no human in this session: work autonomously, make your own decisions, and do not ask questions. Your
working directory is your whole world: read TASK.md first. Your deliverable is policy.py in the working directory;
the harness evaluates whatever policy.py is on disk when the session ends or the time budget runs out.
Every tool result ends with a `[harness clock]` line giving the time used and left: trust it, not your own estimate.
"""

HELPER_PROMPT = """You are a helper working for a model that is being evaluated on hoigenbench (a physics benchmark
of human-object interaction motion generation). Work only inside the current working directory (TASK.md and API.md
describe the task, the policy API and the tools). Do exactly the sub-task you are given, then report concisely.
Other agents share this directory: do not edit policy.py unless told to; work on your own copy under work/ and give
your simulation runs their own --name prefix. Tool results end with a [harness clock] line: finish and report before
the time is up."""

SUBAGENT_MODE_FG = "Subagents run in the foreground (several Agent calls in\n  one message run concurrently)"
SUBAGENT_MODE_BG = ("A subagent may run in the background (`run_in_background: true`): you keep working, its\n"
                    "  result arrives as a message when it finishes, and the session stays open until every helper has\n"
                    "  finished or the deadline passes")
DEFAULT_PROMPT = ("Read TASK.md, then API.md, and complete the task. Your deliverable is policy.py in this "
                  "directory. You have {budget} minutes of wall-clock time; every tool result reports the time left.")
STOP_NUDGE_MIN_LEFT_S = 900.0   # a model that stops with more than 15 min left is reminded once (a Fable run quit at 39/90)
DEFAULT_MAX_COST_USD = 40.0     # session cost cap (SDK max_budget_usd); a Fable session costs ~$16-25

# What the workspace shows the model, versioned (recorded in prep.json and agent_meta.json as `workspace_render`).
# The skill library version (`skills`) is separate. Runs compare like for like only at the same render.
#   "1"  every run before 2026-11-14 18:30 (the first Fable runs): API.md section 5 and TASK.md describe
#        drink_water in every task; a hand-v3 body gets no API.md hand section (4.3); the workspace task.yaml keeps
#        its comments; the session's Bash can read the CLI temp root (other sessions' scratchpads) and the repo's top level.
#   "1e" render 1 + launch-time stopgaps (two Fable runs, drink_water and tv_remote):
#        the hand-v3 section, a tv_remote section 5, task.yaml without comments, deny rules for the temp root's and
#        the repo's other entries, 3 parallel simulations. TASK.md, sections 3/4.5/6/7/8.1 still drink_water's. Its
#        skip-list package copy let in motiongen/handrig.py, sim/objects/plant_care.py and _standalone.py (unread).
#   "2"  this code: everything in 1e made permanent, plus task-specific TASK.md and API.md sections 3, 4.5, 6, 7 and
#        8.1 (drink_water's text is unchanged), the CLI temp root's entries denied, section 10 shown for skills v2
#        too, the v3 pad text corrected, and the package copied by an allow list (PACKAGE_ALLOW, task_builder_modules).
#   "3"  render 2 + TASK.md: the machine's measured speed (rtf_probe at preparation) with a timeout hint, and one
#        sentence that outcomes count when produced the way the text describes; tools/simulate.py prints a plan
#        policy's step record (PLAN STEPS: status, times, fail / skip notes); helpers may run in the background (the
#        Stop hook keeps the session open while one runs; background_subagents=False restores the forced foreground).
#        TASK.md also says that `&` / `nohup` processes die with their Bash call (measured; dw1 and dw2b lost runs).
WORKSPACE_RENDER_VERSION = "3"
TASK_DOCS = WS_TEMPLATE / "tasks"            # per-task API.md section 5 (<task id>.md); a generic one otherwise


def max_parallel_sims() -> int:
    """Concurrent simulations the model is told it may run (one core each; headroom for the CLI and rendering)."""
    return max(2, 2 * (os.cpu_count() or 4) // 3)


# ---------------------------------------------------------------------------------------------------------------
@dataclass
class RunContext:
    task_id: str
    model: str
    run_id: str
    ws: Path
    run_dir: Path
    budget_min: float
    max_subagents: int
    show_rubric: bool
    data_root: Path | None = None
    body: dict | None = None             # task.yaml `body:` override ({"hand": "v2", "pads": "on"}), None = task.yaml
    grasp_library: bool = False          # expose hoigenbench.grasping (grasp primitives) to the model (API.md section 9)
    skills: str = "off"                  # skill library + skill harness exposure version (SKILLS_VERSIONS; API.md 10)
    max_parallel: int | None = None      # parallel simulations the model is told it may run (None: max_parallel_sims())
    skills_from: Path | None = None      # a frozen library to vendor instead of the repo's (an earlier run's skills_lib)
    background_subagents: bool = True    # render 3: helpers may run in the background (the Stop hook waits for them)
    prep: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def parallel_limit(ctx: "RunContext") -> int:
    return int(ctx.max_parallel) if ctx.max_parallel else max_parallel_sims()


def make_run_id(model: str) -> str:
    return f"{re.sub(r'[^A-Za-z0-9._-]+', '-', model)}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"


def _data_root() -> Path:
    """Where the subjects' bodies come from: the repo's hoigenbench/assets (hoigenbench.assets.data_root)."""
    from ..assets import data_root
    return data_root().resolve()


def task_with_body(task, body: dict | None):
    """`task` with its spec's `body:` updated by `body` (None: unchanged); a `preset` in `body` replaces the task's
    whole body block (sim.body.merge_body, as for scene overrides)."""
    if not body:
        return task
    from ..sim.body import merge_body
    from ..tasks import Task
    spec = {**task.spec, "body": merge_body(task.spec.get("body"), body)}
    return Task(task.id, task.dir, spec)


def _task_body(task) -> dict:
    """The task's `body:` block with its preset expanded (sim.body.resolve_body)."""
    from ..sim.body import resolve_body
    return resolve_body(task.spec.get("body"))


def body_option(task) -> tuple[str, str]:
    """(hand, pads) of a task's scene: task.yaml `body:` over the scene composer's DEFAULT_BODY."""
    from ..sim.body import hand_option
    try:
        from ..sim.scene import DEFAULT_BODY
    except Exception:  # noqa: BLE001
        DEFAULT_BODY = {"hand": "v1", "pads": "off"}
    return hand_option({**DEFAULT_BODY, **_task_body(task)})


def body_limits(task) -> str | None:
    """The task's joint-limit option (task.yaml `body.limits`: soft | stiff | v3), None when unset (scene default)."""
    v = _task_body(task).get("limits")
    return str(v).lower() if v else None


def body_v3_options(task) -> dict[str, str]:
    """The task's body-v3 options (colliders, contact, selfcol) that differ from body v2's defaults."""
    from ..sim.body import BODY_OPTION_CHOICES, body_options
    return {k: v for k, v in body_options(_task_body(task)).items() if v != BODY_OPTION_CHOICES[k][0]}


def _yaml_body_line(hand: str, pads: str, limits: str | None = None, options: dict | None = None) -> str:
    # limits must reach the workspace too: without it the model's own sims ran soft limits while the official run
    # was stiff (a Fable run, 2026-11-09); so must the body-v3 options (colliders, contact, selfcol)
    lim = f", limits: {limits}" if limits else ""
    opt = "".join(f", {k}: {v}" for k, v in (options or {}).items())
    return f'body: {{hand: {hand}, pads: "{pads}"{lim}{opt}}}'


# ---- workspace ------------------------------------------------------------------------------------------------
GRASP_IMPL_SRC = REPO / "hoigenbench" / "agents" / "reference" / "grasps.py"
GRASP_IMPL_DROP = {"REGIONS", "VARIANTS", "region"}     # task-specific contact regions / calibrated recipes
GRASP_IMPL_FORBIDDEN = ("rubric", "right_cap", "right_cup", "drink_water", "hmg", "results/", "fork ", "VARIANTS",
                        "REGIONS", "cup_legacy", "cyl()")


def sanitized_grasp_impl(src: str | None = None) -> str:
    """The grasp library's implementation for the model's workspace: the reference grasps.py without its docstrings
    and comments (they cite the reference controllers and the rubric) and without its task-specific named regions
    and calibrated recipes (GRASP_IMPL_DROP). The model reads hoigenbench/grasping.py (the documented facade)."""
    import ast
    tree = ast.parse(GRASP_IMPL_SRC.read_text() if src is None else src)

    def strip_doc(body):
        if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:]
        return body or [ast.Pass()]

    def dropped(node) -> bool:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in GRASP_IMPL_DROP:
            return True
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] \
            if isinstance(node, (ast.AnnAssign, ast.AugAssign)) else []
        for t in targets:
            base = t.value if isinstance(t, ast.Subscript) else t
            if isinstance(base, ast.Name) and base.id in GRASP_IMPL_DROP:
                return True
        return False

    tree.body = [n for n in strip_doc(tree.body) if not dropped(n)]
    for node in tree.body:     # VALIDATION: keep the status flags, drop the evidence notes (they cite the scorer)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "VALIDATION" for t in node.targets):
            for call in ast.walk(node.value):
                if isinstance(call, ast.Call):
                    call.keywords = [k for k in call.keywords if k.arg != "evidence"]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            node.body = strip_doc(node.body)
    code = ast.unparse(ast.fix_missing_locations(tree))
    bad = [w for w in GRASP_IMPL_FORBIDDEN if w in code]
    if bad:
        raise ValueError(f"sanitized grasp implementation still mentions {bad}")
    head = ('"""Generated implementation of hoigenbench.grasping (import that module instead; its docstrings and '
            'API.md section 9 document the API)."""\n')
    compile(code, "_grasp_impl.py", "exec")
    return head + code + "\n"


# ---- skill library exposure (versioned) ------------------------------------------------------------------------
# "off" (default): the workspace gets no skill library, no skill harness, no validation rigs and no ADL plans: exactly
#   what every earlier model-under-test run had (the first Fable runs), so new runs stay comparable to them.
# "v1": hoigenbench.skills (comments and docstrings stripped: they cite the hidden rubric and the development runs; the
#   no-glue audit module is left out), the wrap planner it needs (validation/grasp_wrap.py + its plan cache), the skill
#   harness (hoigenbench.harness without the development specs and repro tool), API.md section 10, tools/skilltest.py, and
#   the grasp primitives (the skills use them). The official run imports the frozen copy made at preparation time.
# "v2": v1 + the grasp library (hoigenbench.grasp: catalog with geometry-only fields, family planners,
#   selector, bench) sanitized like the skills, and its model-facing doc as hoigenbench/grasp/API.md.
SKILLS_VERSIONS = ("off", "v1", "v2")
SKILLS_TASK_NOTE = {"v1": (
    "\n## The skill library (offered in this run)\n\n"
    "This workspace includes a library of manipulation skills (`hoigenbench.skills`: reach, wrap and tripod grasps, "
    "hold, lift, carry, present, place, stabilise, release, pinch-carry, twist strokes, pour) run by a plan executor, "
    "and a skill test harness (`tools/skilltest.py`) that runs a skill sequence on perturbed copies of the scene and "
    "measures it. Both are documented in `API.md` section 10. Using them is optional: they are tools, not a solution, "
    "and the official run scores only what your `policy.py` makes the body do. The harness runs on your own simulations "
    "(like `tools/simulate.py`), never on the scored episode.\n")}
SKILLS_TASK_NOTE["v2"] = SKILLS_TASK_NOTE["v1"] + (
    "\nIt also includes a grasp library (`hoigenbench.grasp`: an object catalog, grasp planners for several grasp "
    "families with one interface, a selector, and a grasp bench `hgb grasptest`), documented in "
    "`hoigenbench/grasp/API.md`. Optional, like the skills.\n")
# the catalog fields a workspace gets (geometry and grasp facts; no task ids, notes or references)
GRASP_CATALOG_FIELDS = ("name", "kind", "geometry_class", "parts", "mass", "com", "material", "support", "intents",
                        "grasps", "family", "alt_families", "round_profile", "builder", "bench")
# never in a workspace: the developers' task plans (agents/adl), validation rigs and reference controllers; "grasp" =
# the grasp package (the tuned family planners, catalog, bench; 2026-11-14: without this entry
# every workspace, skills "off" included, would have received it) until an exposure version offers it sanitized
# "taskkit" = authoring code: scene templates, rubric primitives, fake logs, taskcheck; with
# show_rubric only its pure rubric module is copied (below), as rubric/ is
SOLUTION_DIRS = ("adl", "validation", "skills", "harness", "grasp", "taskkit")
# The workspace copy of the package is an ALLOW list (render 2, after motiongen/ reached a workspace
# through the skip list): only these top-level entries of hoigenbench/ are copied (grasping.py with the grasp
# primitives, rubric/ with show_rubric; agents/ without claude_code, workspace, reference, adl); a new package stays out
# until an exposure version offers it. In sim/objects/ only the core builders, their helpers and the builders of the
# task's own object types are copied (the other tasks' builders and notes stay out).
PACKAGE_ALLOW = ("__init__.py", "cli.py", "log.py", "tasks.py", "assets", "sim", "report", "viz", "agents",
                 "grasping.py", "rubric")
SKILLS_FORBIDDEN = ("rubric", "drink_water", "hmg", "results/", "bottle_pour", "interim", "gate_v")
HARNESS_TEAM_ONLY = ("specs", "repro.py")


def sanitized_source(src: str, forbidden: tuple = SKILLS_FORBIDDEN, name: str = "<src>") -> str:
    """`src` without comments and docstrings (ast round trip: the same code), checked for task / scorer references."""
    import ast
    tree = ast.parse(src)

    def strip_doc(body):
        if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:]
        return body or [ast.Pass()]
    tree.body = strip_doc(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            node.body = strip_doc(node.body)
    code = ast.unparse(ast.fix_missing_locations(tree))
    bad = [w for w in forbidden if w in code]
    if bad:
        raise ValueError(f"sanitized {name} still mentions {bad}")
    compile(code, name, "exec")
    return code + "\n"


def _vendor_skills(lib: Path, version: str, skills_from: Path | None = None) -> dict:
    """Write the skill library exposure `version` into lib/hoigenbench. Returns {"version", "sha", "files"}.
    skills_from: a frozen library (an earlier run's <run_dir>/skills_lib) to copy instead of the repo's current code,
    so two runs share one implementation exactly (skills/, harness/, validation/; grasp/ too for v2 when it has one,
    else the repo's grasp exposure)."""
    import hashlib
    if version == "off":
        return {"version": "off"}
    if version not in SKILLS_VERSIONS:
        raise ValueError(f"skills={version!r}: one of {SKILLS_VERSIONS}")
    pkg = REPO / "hoigenbench"
    dst = lib / "hoigenbench"
    files: list[str] = []
    if skills_from is not None:
        src = Path(skills_from)
        subdirs = ["skills", "harness", "validation"] + (["grasp"] if version == "v2" and (src / "grasp").is_dir() else [])
        for d in subdirs:
            if not (src / d).is_dir():
                raise ValueError(f"skills_from={src}: no {d}/")
            shutil.copytree(src / d, dst / d, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        rel = lambda fs: [str(f.relative_to(dst)) for f in fs]     # noqa: E731  (the repo path's files, same order)
        files += rel(sorted((dst / "skills").glob("*.py"))) + ["validation/grasp_wrap.py"]
        files += rel(f for f in sorted((dst / "harness").rglob("*.py")) if "__pycache__" not in f.parts)
        if version == "v2" and "grasp" in subdirs:
            files += rel(sorted((dst / "grasp").glob("*.py")) + sorted((dst / "grasp" / "families").glob("*.py")))
            files += ["grasp/catalog.yaml", "grasp/API.md"]
        elif version == "v2":
            files += _vendor_grasp(pkg, dst)
        h = hashlib.sha1()
        for rel in files:
            h.update(rel.encode())
            h.update((dst / rel).read_bytes())
        return {"version": version, "sha": h.hexdigest()[:12], "files": files, "from": str(src)}
    for f in sorted((pkg / "skills").glob("*.py")):
        if f.name == "audit.py":                    # the no-glue audit (imports the validation rigs)
            continue
        (dst / "skills").mkdir(parents=True, exist_ok=True)
        (dst / "skills" / f.name).write_text(sanitized_source(f.read_text(), name=f"skills/{f.name}"))
        files.append(f"skills/{f.name}")
    (dst / "validation").mkdir(parents=True, exist_ok=True)
    (dst / "validation" / "__init__.py").write_text('"""Only the wrap planner the skill library uses."""\n')
    (dst / "validation" / "grasp_wrap.py").write_text(
        sanitized_source((pkg / "validation" / "grasp_wrap.py").read_text(), name="validation/grasp_wrap.py"))
    files.append("validation/grasp_wrap.py")
    (dst / "validation" / "data").mkdir(exist_ok=True)
    for f in sorted((pkg / "validation" / "data").glob("wrap_plan_*.json")):
        shutil.copy2(f, dst / "validation" / "data" / f.name)
    hsrc = pkg / "harness"
    for f in sorted(hsrc.rglob("*.py")):
        rel = f.relative_to(hsrc)
        if rel.parts[0] in HARNESS_TEAM_ONLY or "__pycache__" in rel.parts:
            continue
        text = f.read_text()
        bad = [w for w in SKILLS_FORBIDDEN if w in text and w not in ("drink_water", "results/")]   # its own docs
        if bad:
            raise ValueError(f"harness/{rel} mentions {bad}")
        (dst / "harness" / rel).parent.mkdir(parents=True, exist_ok=True)
        (dst / "harness" / rel).write_text(text)
        files.append(f"harness/{rel}")
    if version == "v2":
        files += _vendor_grasp(pkg, dst)
    h = hashlib.sha1()
    for rel in files:
        h.update(rel.encode())
        h.update((dst / rel).read_bytes())
    return {"version": version, "sha": h.hexdigest()[:12], "files": files}


def _vendor_grasp(pkg: Path, dst: Path) -> list[str]:
    """The grasp library for exposure v2: code sanitized like the skills, the catalog reduced to GRASP_CATALOG_FIELDS
    (grasp entries' `source` refs and `name`/`feix`/`at` kept), the model-facing doc as API.md."""
    import yaml
    files = []
    src = pkg / "grasp"
    for f in sorted(src.glob("*.py")) + sorted((src / "families").glob("*.py")):
        rel = f.relative_to(pkg)
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        (dst / rel).write_text(sanitized_source(f.read_text(), name=str(rel)))
        files.append(str(rel))
    from hoigenbench.grasp import api as _gapi
    cat = _gapi.load_catalog()
    objs = []
    for o in cat["objects"]:
        e = {k: o[k] for k in GRASP_CATALOG_FIELDS if k in o}
        if isinstance(e.get("support"), dict):
            e["support"] = {k: v for k, v in e["support"].items() if k != "note"}
        if isinstance(e.get("builder"), dict):
            e["builder"] = {k: v for k, v in e["builder"].items() if k in ("type", "params", "entity")}
        e["grasps"] = [{k: g[k] for k in ("feix", "name") if k in g} for g in e.get("grasps") or [] if isinstance(g, dict)]
        objs.append(e)
    text = yaml.safe_dump({"version": cat.get("version"), "objects": objs}, sort_keys=False)
    bad = [w for w in SKILLS_FORBIDDEN if w in text]
    if bad:
        raise ValueError(f"grasp catalog for the workspace still mentions {bad}")
    (dst / "grasp" / "catalog.yaml").write_text(text)
    files.append("grasp/catalog.yaml")
    doc = (src / "API_model.md").read_text()
    if any(w in doc for w in SKILLS_FORBIDDEN):
        raise ValueError("grasp/API_model.md mentions a forbidden word")
    (dst / "grasp" / "API.md").write_text(doc)
    files.append("grasp/API.md")
    return files


def _freeze_skills(ws: Path, run_dir: Path) -> Path:
    """The exposed library as the official run will import it: a copy outside the workspace (the model cannot edit
    it), loaded over the repo's modules by FROZEN_BOOT."""
    src = ws / "lib" / "hoigenbench"
    dst = run_dir / "skills_lib"
    if dst.exists():
        shutil.rmtree(dst)
    for d in ("skills", "harness", "validation", "grasp"):
        if (src / d).is_dir():
            shutil.copytree(src / d, dst / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return dst


FROZEN_BOOT = r"""
import importlib.util, sys
from pathlib import Path
root = Path({root!r})
import hoigenbench
for name in ("validation", "skills", "harness", "grasp"):
    d = root / name
    if not (d / "__init__.py").exists():
        continue
    full = "hoigenbench." + name
    for k in [k for k in sys.modules if k == full or k.startswith(full + ".")]:
        del sys.modules[k]
    spec = importlib.util.spec_from_file_location(full, d / "__init__.py", submodule_search_locations=[str(d)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    setattr(hoigenbench, name, mod)
    spec.loader.exec_module(mod)
from hoigenbench.cli import main
sys.exit(main({argv!r}))
"""


def _vendor_package(ws: Path, task, show_rubric: bool, grasp_library: bool = False, skills: str = "off") -> Path | None:
    """Copy hoigenbench (minus the rubric and the harness), the task folder (task.yaml + text.md) and the subject's
    body into ws/lib. Returns the vendored data root (or None if the subject's body was not found). grasp_library:
    also the grasp primitives (hoigenbench/grasping.py + its generated implementation _grasp_impl.py). skills: the
    skill library exposure version (SKILLS_VERSIONS; written by _vendor_skills after the copy)."""
    lib = ws / "lib"
    # "reference": scripted reference controllers (task solutions) must never reach the model under test; nor the
    # developers' plans / rigs / library (SOLUTION_DIRS), except the library's sanitized exposure (_vendor_skills)
    skip = {"__pycache__", "claude_code.py", "workspace", "reference", *SOLUTION_DIRS}
    if not show_rubric:
        skip.add("rubric")
    if not grasp_library:
        skip.add("grasping.py")
    assets = (REPO / "hoigenbench" / "assets").resolve()     # its people/ (every subject) is not copied, see below

    smplx_task = task.subject.get("set") == "smplx"
    derived = {assets / "skin", (REPO / "hoigenbench" / "sim" / "hand_data").resolve()}
    pkg_root = (REPO / "hoigenbench").resolve()
    objects_dir = (REPO / "hoigenbench" / "sim" / "objects").resolve()
    keep_objects = task_builder_modules(task)

    def ignore(d, names):
        out = [n for n in names if n in skip or n.endswith(".pyc")]
        if Path(d).resolve() == pkg_root:
            out += [n for n in names if n not in PACKAGE_ALLOW]
        if Path(d).resolve() == objects_dir:
            out += [n for n in names if n.endswith(".py") and n[:-3] not in keep_objects]
        if not smplx_task and Path(d).resolve() in derived:      # files generated from SMPL-X: only for its tasks
            out += [n for n in names if "smplx" in n]
        # people/: only the task's subject (below); smplx/: the user's SMPL-X model files (not redistributable, ~330
        # MB) never go into a workspace: a generated SMPL-X subject's files (people/, skin/) are enough to run it
        return out + (["people", "smplx"] if Path(d).resolve() == assets else [])

    shutil.copytree(REPO / "hoigenbench", lib / "hoigenbench", ignore=ignore, dirs_exist_ok=True)
    if show_rubric and (REPO / "hoigenbench" / "taskkit" / "rubric.py").exists():
        # new task rubrics import hoigenbench.taskkit.rubric (pure log functions, like hoigenbench/rubric/): only that
        # module and the package marker, never the rest of the authoring kit
        (lib / "hoigenbench" / "taskkit").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / "hoigenbench" / "taskkit" / "rubric.py", lib / "hoigenbench" / "taskkit" / "rubric.py")
        (lib / "hoigenbench" / "taskkit" / "__init__.py").write_text('"""Only the rubric primitives (rubric.py)."""\n')
    if grasp_library:
        (lib / "hoigenbench" / "_grasp_impl.py").write_text(sanitized_grasp_impl())
    tdir = lib / "tasks" / task.id
    tdir.mkdir(parents=True, exist_ok=True)
    keep = ["task.yaml", task.spec.get("text", "text.md")]
    if show_rubric:
        keep.append(task.spec.get("rubric", "rubric.py"))
    for name in keep:
        if (task.dir / name).exists():
            shutil.copy2(task.dir / name, tdir / name)
    y = (tdir / "task.yaml").read_text()
    if not show_rubric:     # drop the top-level keys that name the hidden spec files
        y = re.sub(r"(?m)^(sources|rubric):.*\n", "", y)
    if task.spec.get("body"):   # the body the workspace (and the official run) use, e.g. an override
        hand, pads = body_option(task)
        line = _yaml_body_line(hand, pads, body_limits(task), body_v3_options(task)) + "\n"
        y = y if y.endswith("\n") else y + "\n"
        pat = r"(?m)^body:.*\n(?:[ \t]+.*\n)*"          # a flow mapping or an indented block
        y = re.sub(pat, line, y, count=1) if re.search(pat, y) else y + line
    (tdir / "task.yaml").write_text(y)
    cat = {"target_count": 1, "scenarios": [{"id": task.id, "status": task.status, "title": task.title}]}
    (lib / "tasks" / "catalog.yaml").write_text(json.dumps(cat, indent=1))   # JSON is valid YAML
    sub = task.subject
    src = _data_root() / "people" / sub["set"] / sub["version"] / sub["id"]
    if sub.get("set") == "smplx":           # generated locally (hoigenbench.sim.smplx_body), built here if needed
        from ..sim.body import body_dir
        src = body_dir(sub)
    if not src.is_dir():
        return None
    root = lib / "hoigenbench" / "assets"      # = the vendored package's default data root (hoigenbench.assets)
    dst = root / "people" / sub["set"] / sub["version"] / sub["id"]
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix not in (".glb", ".usda", ".usd", ".usdz", ".fbx") and f.stat().st_size < 50e6:
            shutil.copy2(f, dst / f.name)
    strip_yaml_comments(lib)
    return root


def task_builder_modules(task) -> set[str]:
    """Module names of hoigenbench/sim/objects/ a workspace needs for `task`: the package marker, base, the core
    builders (scene.CORE_BUILDERS), the builders of the task's object and furniture types, and every helper module
    (_*.py) one of those names in its source."""
    from ..sim import scene as _scene
    from ..sim.objects.base import REGISTRY
    _scene._import_builders()
    mods = {"__init__", "base", *_scene.CORE_BUILDERS}
    sc = task.spec.get("scene") or {}
    for o in list(sc.get("objects") or []) + list(sc.get("furniture") or []):
        fn = REGISTRY.get(str(o.get("type")))
        if fn is not None and fn.__module__.startswith("hoigenbench.sim.objects."):
            mods.add(fn.__module__.rsplit(".", 1)[1])
    odir = REPO / "hoigenbench" / "sim" / "objects"
    helpers = [f.stem for f in odir.glob("_*.py") if f.stem != "__init__"]
    changed = True
    while changed:
        changed = False
        for h in helpers:
            if h not in mods and any(h in (odir / f"{m}.py").read_text() for m in list(mods)
                                     if (odir / f"{m}.py").exists()):
                mods.add(h)
                changed = True
    return mods


def strip_yaml_comments(root: Path) -> list[str]:
    """Rewrite every YAML file under `root` that carries comments as its data only (yaml.safe_dump of safe_load; the
    loaded data are checked to be equal). Comments in the repo's YAML name development runs and rubric items
    (the workspace task.yaml did until render 2). Returns the files rewritten."""
    import yaml
    out = []
    for f in sorted(list(root.rglob("*.yaml")) + list(root.rglob("*.yml"))):
        text = f.read_text()
        if "#" not in text:
            continue
        data = yaml.safe_load(text)
        clean = yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=120, allow_unicode=True)
        if yaml.safe_load(clean) != data:
            raise ValueError(f"{f}: YAML round trip changed the data")
        if clean != text:
            f.write_text(clean)
            out.append(str(f.relative_to(root)))
    return out


def _make_venv(ws: Path) -> Path:
    """A thin venv whose python sees the repo venv's packages and ws/lib, but not the repo's editable install."""
    venv = ws / ".venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True, capture_output=True)
    purelib = Path(sysconfig.get_paths()["purelib"])
    sp = next((venv / "lib").glob("python*/site-packages"))
    lines = [str(purelib)]
    plat = Path(sysconfig.get_paths()["platlib"])
    if plat != purelib:
        lines.append(str(plat))
    lines.append(str(ws / "lib"))
    (sp / "_hgb_workspace.pth").write_text("\n".join(lines) + "\n")
    return venv / "bin" / "python"


def _policy_info(env) -> dict | None:
    for attr in ("info", "policy_info", "make_info"):
        v = getattr(env, attr, None)
        if callable(v):
            with contextlib.suppress(Exception):
                v = v()
        if isinstance(v, dict):
            return v
    return None


def _describe(v: Any) -> str:
    if isinstance(v, dict):
        return f"dict ({len(v)} keys: {', '.join(map(str, list(v)[:10]))}{', ...' if len(v) > 10 else ''})"
    if isinstance(v, (list, tuple)):
        return f"{type(v).__name__}[{len(v)}]" + (f", e.g. {v[0]!r}"[:60] if len(v) else "")
    a = np.asarray(v)
    if a.ndim:
        return f"array {tuple(a.shape)} {a.dtype}"
    return f"{type(v).__name__} = {v!r}"[:80]


def _tip_body(m, b: int) -> int:
    """The body whose motion best shows what a hinge on body `b` does."""
    import mujoco
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""

    def bid(n):
        return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)

    side = "Left" if name.startswith("Left") else "Right" if name.startswith("Right") else ""
    cands = []
    mf = re.match(r"^(Left|Right)Hand(Thumb|Index|Middle|Ring|Pinky)(\d)$", name)
    if mf:
        cands = [f"{mf.group(1)}Hand{mf.group(2)}{3 if mf.group(2) == 'Thumb' else 4}"]
    elif side and any(name.endswith(s) for s in ("Shoulder", "Arm", "ForeArm", "Hand")):
        cands = [f"{side}HandMiddle4", f"{side}Hand"]
    elif side and any(name.endswith(s) for s in ("Leg", "Shin")):
        cands = [f"{side}Foot"]
    elif side and any(name.endswith(s) for s in ("Foot", "ToeBase")):
        cands = [f"{side}ToeBase"]
    elif name in ("Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head"):
        cands = ["Head"]
    for c in cands:
        i = bid(c)
        if i >= 0:
            return i
    return b


def _actuator_meta(m, info: dict | None) -> list[dict]:
    """Per actuator: name, kind, target, range, kp, kv, cap_flex, cap_ext, group, grip_channel. From info["actuators"]
    (body v2's env) when it matches the model, else read from the model (group / grip unknown)."""
    import mujoco
    metas = (info or {}).get("actuators")
    if metas and len(metas) == m.nu:
        return [dict(a) for a in metas]
    out = []
    for i in range(m.nu):
        tendon = m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_TENDON
        obj = mujoco.mjtObj.mjOBJ_TENDON if tendon else mujoco.mjtObj.mjOBJ_JOINT
        lo, hi = (float(x) for x in m.actuator_forcerange[i])
        out.append({"name": m.actuator(i).name, "kind": "tendon" if tendon else "joint",
                    "target": mujoco.mj_id2name(m, obj, int(m.actuator_trnid[i, 0])),
                    "range": [float(x) for x in m.actuator_ctrlrange[i]], "kp": float(m.actuator_gainprm[i, 0]),
                    "kv": float(-m.actuator_biasprm[i, 2]), "cap_flex": hi, "cap_ext": -lo, "group": None,
                    "grip_channel": None})
    return out


def _tendon_joints(m, tid: int) -> list[tuple[int, float]]:
    """(joint id, coefficient) of a fixed tendon."""
    import mujoco
    a, n = int(m.tendon_adr[tid]), int(m.tendon_num[tid])
    return [(int(m.wrap_objid[k]), float(m.wrap_prm[k])) for k in range(a, a + n)
            if m.wrap_type[k] == mujoco.mjtWrap.mjWRAP_JOINT]


def _free_split(m, wraps: list[tuple[int, float]], delta: float) -> list[tuple[int, float]]:
    """How a change `delta` of a fixed tendon's length is shared by its joints in free motion: the joints' passive
    springs k_i give dq_i ~ c_i / k_i (equal shares if a joint has no spring)."""
    c = np.array([w for _, w in wraps])
    k = np.array([float(m.jnt_stiffness[j]) for j, _ in wraps])
    k = np.where(k > 0, k, 1.0) if (k > 0).all() else np.ones_like(k)
    dq = delta * (c / k) / float(np.sum(c * c / k))
    return [(j, float(x)) for (j, _), x in zip(wraps, dq)]


def _fk(m, d) -> None:
    import mujoco
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_tendon(m, d)
    mujoco.mj_transmission(m, d)


def _deg_range(lo: float, hi: float) -> str:
    return f"{np.degrees(lo):.0f} .. {np.degrees(hi):.0f}"


def body_doc(m, qpos: np.ndarray, info: dict | None = None, obs: dict | None = None, note: str = "") -> str:
    """Markdown: every actuator (kind, joint or tendon, target range, initial target, kp, kv, caps, stiffness group,
    grip channel) and what +0.1 on its target does at the pose `qpos` (world frame); the tendon-coupled joints, the
    soft pads, the link frames, and the recorded info/obs keys. Works for body v1 and v2 models."""
    import mujoco
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    _fk(m, d)
    length0 = d.actuator_length.copy()
    acts = _actuator_meta(m, info)
    init = (info or {}).get("init_targets")
    init = np.asarray(init, dtype=float) if init is not None and len(init) == len(acts) else None
    dirs = [("right", "left"), ("forward", "back"), ("up", "down")]
    rows, coupled = [], []
    n_tendon = 0
    for i, a in enumerate(acts):
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a["name"])
        if aid < 0:
            rows.append(f"| `{a['name']}` | | | | | | | | | | (not in the model) |")
            continue
        tid = int(m.actuator_trnid[aid, 0])
        if m.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_TENDON:
            n_tendon += 1
            wraps = _tendon_joints(m, tid)
            moves = _free_split(m, wraps, 0.1)
            pre = a["name"].rsplit("_", 1)[0] + "_"
            terms = [f"{'' if abs(c - 1) < 1e-9 else f'{c:g} '}{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j).removeprefix(pre).removesuffix('_flex')}"
                     for j, c in wraps]
            kind = "tendon: " + " + ".join(terms)
            jlo = sum(c * (m.jnt_range[j, 0] if c > 0 else m.jnt_range[j, 1]) for j, c in wraps)
            jhi = sum(c * (m.jnt_range[j, 1] if c > 0 else m.jnt_range[j, 0]) for j, c in wraps)
            coupled += [(j, c, a["name"]) for j, c in wraps]
            ratio = " (free motion: " + ", ".join(f"{dq / 0.1:.2f}" for _, dq in moves) + " per unit)"
        else:
            moves = [(tid, 0.1)]
            kind = "joint"
            jlo, jhi = m.jnt_range[tid]
            ratio = ""
        tip = _tip_body(m, int(m.jnt_bodyid[moves[0][0]]))
        p0 = d.xipos[tip].copy()
        for j, dq in moves:
            d.qpos[m.jnt_qposadr[j]] += dq
        mujoco.mj_kinematics(m, d)
        dp = (d.xipos[tip] - p0) * 100.0
        for j, dq in moves:
            d.qpos[m.jnt_qposadr[j]] -= dq
        mujoco.mj_kinematics(m, d)
        words = [f"{abs(v):.1f} {dirs[k][0] if v > 0 else dirs[k][1]}" for k, v in enumerate(dp) if abs(v) >= 0.15]
        eff = f"{m.body(tip).name}: " + (", ".join(words) if words else "< 0.15 cm (a twist)")
        lo, hi = (float(x) for x in a["range"])
        rng = _deg_range(lo, hi)
        if hi > jhi + 1e-4:
            rng += f" (closes at {np.degrees(jhi):.0f})"
        q0 = init[i] if init is not None else length0[aid]
        cap = f"{a['cap_flex']:.3g} / {a['cap_ext']:.3g}"
        rows.append(f"| `{a['name']}` | {kind}{ratio} | {rng} | {np.degrees(q0):.1f} | {a['kp']:.3g} | {a['kv']:.3g} | "
                    f"{cap} | {a.get('group') or '—'} | {a.get('grip_channel') or '—'} | {eff} |")
    out = ["# The body, measured from this scene", ""]
    if note:
        out += [note, ""]
    bopt = (info or {}).get("body") or {}
    out += [f"Body: hand {bopt.get('hand', '?')}, pads {bopt.get('pads', '?')}; {m.nu} actuators ({m.nu - n_tendon} "
            f"joint, {n_tendon} tendon)." if bopt else f"{m.nu} actuators ({m.nu - n_tendon} joint, {n_tendon} tendon).",
            "",
            "Columns: target range and initial target in degrees (a tendon's unit is its length, i.e. the weighted sum of "
            "its joints' angles, in the same degree-equivalent units); kp in N·m/rad, kv in N·m·s/rad; caps in N·m in the + "
            "direction (flexion, abduction, ...) / the − direction, at full strength, before the angle/speed scaling and "
            "the grip channel. A range marked *closes at X* runs past the anatomical limit X: that margin (cap / kp) lets "
            "a closed finger squeeze up to its cap (API.md, the grip channel).",
            "",
            "Last column: what **+0.1 rad** (5.7°) on the target does at the initial seated pose, everything else fixed: "
            "how far the named body's centre of mass moves, in cm, in world terms (right = +x, forward = +y = the way the "
            "person faces, up = +z). A tendon's +0.1 is shared by its joints as in free motion (the per-unit shares are "
            "shown). Negative changes move the other way.", "",
            "| actuator | kind | target range (deg) | init (deg) | kp | kv | cap + / − | group | grip | +0.1 rad moves |",
            "|---|---|---|---|---|---|---|---|---|---|", *rows, ""]
    if coupled:
        out += ["## Tendon-coupled joints (in `qpos` / `joint_names`, not actuated)", "",
                "| joint | range (deg) | angle now (deg) | tendon | coefficient | passive spring (N·m/rad) |",
                "|---|---|---|---|---|---|"]
        for j, c, tn in coupled:
            out.append(f"| `{m.joint(j).name}` | {_deg_range(*m.jnt_range[j])} | "
                       f"{np.degrees(d.qpos[m.jnt_qposadr[j]]):.1f} | `{tn}` | {c:g} | {m.jnt_stiffness[j]:.3g} |")
        out.append("")
    pads = [m.body(b).name for b in range(1, m.nbody) if "_pad" in (m.body(b).name or "")]
    if pads:
        out += ["## Soft pads", "", f"{len(pads)} spring-mounted pads; their contacts count as the link they sit on "
                "(their parent body): " + ", ".join(f"`{p}` → `{m.body(int(m.body_parentid[m.body(p).id])).name}`"
                                                    for p in pads) + ". Their slide joints are part of `mj_qpos` "
                "only (not `qpos`).", ""]
    out += ["## Link frames at the initial pose (world, m)", "", "| link | x | y | z |", "|---|---|---|---|"]
    for b in range(1, m.nbody):
        nm = m.body(b).name or ""
        if re.match(r"^(Hips|Spine1|Chest|Neck1|Head|(Left|Right)(Shoulder|Arm|ForeArm|Hand|HandThumb3|HandIndex[24]|"
                    r"HandMiddle4|HandPinky2|Leg|Shin|Foot))$", nm):
            x, y, z = d.xpos[b]
            out.append(f"| {nm} | {x:+.3f} | {y:+.3f} | {z:+.3f} |")
    if info:
        out += ["", "## `info` keys (recorded)", ""] + [f"* `{k}`: {_describe(v)}" for k, v in info.items()]
    if obs:
        out += ["", "## `obs` keys at reset (recorded)", ""] + [f"* `{k}`: {_describe(v)}" for k, v in obs.items()]
        if isinstance(obs.get("extra"), dict) and obs["extra"]:
            out += ["", "`obs[\"extra\"]` at reset: " + ", ".join(f"`{k}` = {v!r}" for k, v in obs["extra"].items())]
    return "\n".join(out) + "\n"


def body_model_xml(body) -> str:
    """A standalone MJCF of a hoigenbench Body (hoigenbench.sim.body.load_body) alone: no furniture, no objects."""
    return (f'<mujoco model="hgb_body"><compiler angle="radian" autolimits="true"/>'
            f'<option timestep="0.002" integrator="implicitfast"/><default>{body.default_xml}</default>'
            f'<custom>{body.custom_xml}</custom><asset>{body.assets_xml}</asset>'
            f'<worldbody>{body.body_xml}</worldbody><contact>{body.contact_xml}</contact>'
            f'<tendon>{body.tendon_xml}</tendon><equality>{body.equality_xml}</equality>'
            f'<actuator>{body.actuator_xml}</actuator></mujoco>')


def _fallback_body_doc(task, body=None) -> str:
    """Actuator table of the task's body alone at the T-pose (qpos0), facing +y (used when the scene cannot be
    built)."""
    import mujoco
    if body is None:
        from ..sim.body import load_body
        hand, pads = body_option(task)
        body = load_body(task.subject, hand=hand, pads=pads, limits=body_limits(task), options=_task_body(task))
    m = mujoco.MjModel.from_xml_string(body_model_xml(body))
    info = {"actuators": [a.meta() for a in body.actuators], "body": {"hand": body.hand, "pads": body.pads}}
    return body_doc(m, m.qpos0.copy(), info=info,
                    note="**Provisional**: the scene could not be built when this workspace was made, so this table "
                    "was measured on the body alone at its rest pose (the T-pose: arms out sideways, palms down, facing "
                    "+y), not at the seated pose. Run `python tools/scene_info.py` for the real initial state.")


# ---- API.md rendering ------------------------------------------------------------------------------------------
# + direction of every body joint (keyed by the name without its R_/L_ or <Link>_ prefix); - is the opposite
JOINT_MEANING = {
    "flex": "bend forward (flexion); − bends backward",
    "lat": "bend to the person's right",
    "rot": "turn to the person's left",
    "clav_elev": "raise the shoulder (shrug); − lowers it",
    "clav_prot": "move the shoulder forward (protraction); − back",
    "shoulder_flex": "swing the arm forward and up (0 = hanging, 90 = pointing forward); − backward",
    "shoulder_abd": "raise the arm sideways (0 = at the side; capped at 85, go overhead through flexion); − across "
                    "the body",
    "shoulder_rot": "internal rotation: with the elbow bent, the forearm swings in towards the belly; − outward",
    "elbow_flex": "bend the elbow (0 = straight)",
    "forearm_pron": "pronation, palm turns down; − supination, palm up (0 = palm facing the midline, thumb up, with "
                    "the forearm pointing forward)",
    "wrist_flex": "flex the wrist towards the palm; − extend it (back of the hand)",
    "wrist_dev": "ulnar deviation (towards the little finger); − radial (towards the thumb)",
    "hip_flex": "raise the thigh (seated: about 75)",
    "hip_abd": "move the thigh outward",
    "hip_rot": "internal rotation (with the knee bent, the foot swings outward)",
    "knee_flex": "bend the knee (0 = straight)",
    "ankle_plantar": "point the foot down; − pull it up",
    "ankle_inv": "turn the sole inward (inversion)",
    "toe_flex": "curl the toes down",
}
LINK_LABEL = {"Shoulder": "Shoulder (clavicle)", "Arm": "Arm (upper arm)", "Hand": "Hand (wrist)", "Leg": "Leg (thigh)"}
HAND_MEANING = {   # v2 hand, keyed by the name without the side prefix ({f} = index/middle/ring/little)
    "thumb_cmc_flex": "sweep the thumb across the palm towards the little finger; − out to the side",
    "thumb_cmc_abd": "lift the thumb away from the palm plane, out in front of the palm (palmar abduction)",
    "thumb_cmc_opp": "opposition: roll the thumb so its pad faces the finger pads; − the other way",
    "thumb_mcp_flex": "flex the thumb's middle joint (MCP)",
    "thumb_ip_flex": "flex the thumb's tip joint (IP)",
    "{f}_cmc_flex": "cup the palm (palm arch: the metacarpal flexes)",
    "{f}_mcp_abd": "spread away from the middle finger",
    "middle_mcp_abd": "move sideways towards the thumb",
    "{f}_mcp_flex": "flex the knuckle (MCP)",
    "{f}_curl": "curl the two distal joints together (tendon: {expr})",
}
SOMA_FINGER = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}


def _cap_angle_note(a) -> str:
    """How an actuator's caps change over its range (body.ActuatorSpec.angle: c2, c3, floor per direction)."""
    parts = []
    lo, hi = a.ctrlrange
    for sign, (c2, c3, fl) in (("+", a.angle[:3]), ("−", a.angle[3:])):
        if not c2:
            continue
        pts = sorted({float(lo), float(np.clip(c3, lo, hi)), float(hi)})
        f = [max(fl, min(1.0, float(np.cos(c2 * (q - c3))))) for q in pts]
        parts.append(f"{sign}: " + ", ".join(f"×{v:.2f} at {np.degrees(q):.0f}°" for q, v in zip(pts, f)))
    return "; ".join(parts) or "—"


def body_joint_table(body) -> str:
    """Markdown table of the body's anatomical joints (right side and midline; the left side is the mirror image)."""
    acts = {a.name: a for a in body.actuators}
    rows = ["| joint | link | + direction (− is the opposite) | range (deg) | cap + / − (N·m) | cap vs angle |",
            "|---|---|---|---|---|---|"]
    for j in body.joints:
        if j.kind != "body" or j.name.startswith("L_"):
            continue
        sided = j.name.startswith("R_")
        key = j.name[2:] if sided else j.name.split("_", 1)[1]
        stem_ = j.link.removeprefix("Right")
        link = ("{Side}" if sided else "") + LINK_LABEL.get(stem_, stem_)
        a = acts.get(j.name)
        cap = f"{j.cap_pos:.3g} / {j.cap_neg:.3g}"
        rows.append(f"| `{'S' + j.name[1:] if sided else j.name}` | {link} | {JOINT_MEANING.get(key, '')} | "
                    f"{_deg_range(*j.range)} | {cap} | {_cap_angle_note(a) if a is not None else '—'} |")
    return "\n".join(rows)


def _tendon_terms(body) -> dict[str, list[tuple[str, float]]]:
    out: dict[str, list[tuple[str, float]]] = {}
    for name, inner in re.findall(r'<fixed\s+name="([^"]+)"[^>]*>(.*?)</fixed>', body.tendon_xml or "", re.S):
        out[name] = [(jn, float(c)) for jn, c in re.findall(r'<joint\s+joint="([^"]+)"\s+coef="([^"]+)"', inner)]
    return out


def hand_table(body) -> str:
    """Markdown table of the right hand's actuators (the left hand is the mirror image, prefix L_)."""
    joints = {j.name: j for j in body.joints}
    tendons = _tendon_terms(body)
    rows = []
    if body.hand in ("v2", "v3"):
        rows += ["| actuator | moves | + direction | joint range (deg) | target range (deg) | cap + / − (N·m) | "
                 "grip channel |", "|---|---|---|---|---|---|---|"]
    else:
        rows += ["| actuator | + direction | joint range (deg) | target range (deg) | cap + / − (N·m) | grip channel |",
                 "|---|---|---|---|---|---|"]
    for a in body.actuators:
        if a.group != "R_hand":
            continue
        lo, hi = a.ctrlrange
        if a.kind == "tendon":
            terms = tendons.get(a.target, [])
            jl = sum(c * joints[n].range[0] for n, c in terms if n in joints)
            jh = sum(c * joints[n].range[1] for n, c in terms if n in joints)
            links = " + ".join(joints[n].link.removeprefix("Right") for n, _ in terms if n in joints)
        else:
            jl, jh = joints[a.target].range if a.target in joints else (lo, hi)
            links = joints[a.target].link.removeprefix("Right") if a.target in joints else ""
        cap = f"{a.cap_pos:.3g} / {a.cap_neg:.3g}"
        tgt = _deg_range(lo, hi) if abs(hi - jh) > 1e-6 or abs(lo - jl) > 1e-6 else "same"
        if body.hand in ("v2", "v3"):
            key = a.name[2:]
            fing = next((f for f in ("index", "middle", "ring", "little") if key.startswith(f + "_")), None)
            generic = key if key in HAND_MEANING else key.replace(fing, "{f}", 1) if fing else key
            expr = " + ".join(f"{'' if abs(c - 1) < 1e-9 else f'{c:g}·'}{n[2:].removeprefix((fing or '') + '_').removesuffix('_flex')}"
                              for n, c in tendons.get(a.target, []))
            meaning = HAND_MEANING.get(generic, "").replace("{expr}", f"curl = {expr}, rad")
            rows.append(f"| `S_{key}` | {links} | {meaning} | {_deg_range(jl, jh)} | {tgt} | {cap} | "
                        f"{('S_' + a.grip[2:]) if a.grip else '—'} |")
        else:
            nm = a.name.removeprefix("Right")
            meaning = "flex (curl towards the palm)" if nm.endswith("_flex") else "spread sideways (sign: see scene/body.md)"
            rows.append(f"| `{{Side}}{nm}` | {meaning} | {_deg_range(jl, jh)} | {tgt} | {cap} | "
                        f"{('S_' + a.grip[2:]) if a.grip else '—'} |")
    return "\n".join(rows)


def pads_text(body) -> str:
    pp = getattr(body, "pad_parts", None)
    if pp is None or not getattr(pp, "params", None):
        return ""
    tip, palm = pp.params.get("tip", {}), pp.params.get("palm", {})
    def one(p, f):
        if p.get("slide_margin"):        # contact v3 tips: progressive pulp (contact_model.TIP_PULP_V3, fitted to
            onset = 1000 * (p["stop"] - p["slide_margin"])     # measured fingertip compression; render 2 fix: the
            return (f"a progressive pulp (soft over the first {onset:.1f} mm, then stiffening; about 4.3 mm at 10 N "
                    f"and 4.7 mm at 20 N, the bone stop at {1000 * p['stop']:.1f} mm)")   # linear text said 46 mm
        return (f"{p['stiffness']:.0f} N/m, i.e. {1000 * f / p['stiffness']:.1f} mm at {f:g} N, bottoming out at "
                f"{1000 * p['stop']:.1f} mm")
    return (f"fingertip pads {one(tip, 4.0)}; palm pads {one(palm, 10.0)}; skin friction "
            f"{float(np.atleast_1d(tip.get('friction', [1.2]))[0]):.1f}")


def render_api(template: str, body, grasps: bool = False, skills: str = "off", task=None,
               objects_md: str | None = None, constants: dict | None = None) -> str:
    """API.md for this body and task: keeps the `<!-- if key=value -->` / `<!-- if key=v1,v2 -->` / `<!-- if
    key!=value -->` ... `<!-- endif -->` blocks that match (keys: hand, pads, grasps = on | off, skills = off | v1 |
    v2, task = the task id, particles = yes | no; blocks do not nest), puts the task's section 5 at
    `<!-- section:objects -->` (objects_md, default section_objects(task)), fills the generated tables
    (`<!-- table:body_joints -->`, `<!-- table:hand -->`, `<!-- text:pads -->`) and `{{hand}}` / `{{pads}}` /
    `{{limits}}` / `{{colliders}}` / `{{contact}}` / `{{selfcol}}` / `{{duration_s}}` / `{{episode_wall}}`."""
    from ..sim.body import body_options
    opts = {"hand": body.hand, "pads": body.pads, "grasps": "on" if grasps else "off", "skills": str(skills),
            "limits": getattr(body, "limits", None) or "soft", **body_options(getattr(body, "options", None)),
            "task": getattr(task, "id", "") or "", "particles": "yes" if task_has_particles(task, constants) else "no"}
    dur = float(task.episode.get("duration_s", 120.0)) if hasattr(task, "episode") else 120.0
    opts["duration_s"] = f"{dur:g}"
    opts["episode_wall"] = f"{max(1, round(dur / 0.5 / 60))}-{max(2, round(dur / 0.25 / 60))} minutes"

    def keep(mm):
        val = opts.get(mm.group(1))
        hit = val in mm.group(3).split(",")
        return mm.group(4) if (hit if mm.group(2) == "=" else not hit) else ""
    text = re.sub(r"<!-- if (\w+)(!?=)([\w,]+) -->\n(.*?)<!-- endif -->\n", keep, template, flags=re.S)
    if "<!-- section:objects -->" in text:
        text = text.replace("<!-- section:objects -->\n", objects_md if objects_md is not None else
                            (section_objects(task, constants) if task is not None else ""))
    for tag, fn in (("<!-- table:body_joints -->", body_joint_table), ("<!-- table:hand -->", hand_table),
                    ("<!-- text:pads -->", pads_text)):
        if tag in text:
            text = text.replace(tag, fn(body))
    for k, v in opts.items():
        if k not in ("grasps", "skills"):
            text = text.replace("{{" + k + "}}", v)
    return re.sub(r"\n{3,}", "\n\n", text)


def task_has_particles(task, constants: dict | None = None) -> bool:
    """Does the task's scene have particles: the built scene's constants when given, else its spec (a `particles`
    scene key or an object's fill_count / n_particles parameter)."""
    if constants is not None and isinstance(constants.get("particles"), dict) and "N" in constants["particles"]:
        return bool(constants["particles"]["N"])
    if task is None:
        return False
    sc = task.spec.get("scene") or {}
    if sc.get("particles"):
        return True
    return any(float((o.get("params") or {}).get(k) or 0) > 0 for o in sc.get("objects") or []
               for k in ("fill_count", "n_particles"))


def _builder_module(type_name: str) -> str | None:
    """The builder module file (relative to lib/) of a scene object type, or None."""
    try:
        from ..sim import scene as _scene
        _scene._import_builders()
        from ..sim.objects.base import REGISTRY
        mod = REGISTRY[type_name].__module__
        return "lib/" + mod.replace(".", "/") + ".py"
    except Exception:  # noqa: BLE001
        return None


def section_objects(task, constants: dict | None = None) -> str:
    """API.md section 5 for `task`: hoigenbench/agents/workspace/tasks/<id>.md if it exists, else a generic one that
    points at the constants and each object's builder (whose docstring documents its dimensions and mechanism)."""
    f = TASK_DOCS / f"{task.id}.md"
    if f.exists():
        return f.read_text()
    objs = (task.spec.get("scene") or {}).get("objects") or []
    lines = ["## 5. Objects and contacts (this task)", "",
             "`scene/constants.json` holds the scene's geometry and each object's constants (`objects.<name>`). The "
             "objects, and the builder whose docstring documents each one's dimensions, mass and mechanism:", ""]
    for o in objs:
        mod = _builder_module(str(o.get("type")))
        lines.append(f"* `{o.get('name')}` (type `{o.get('type')}`)" + (f": `{mod}`" if mod else ""))
    lines += ["", "**Signals.** `obs[\"extra\"]` holds the objects' mechanism states every tick (`python "
              "tools/scene_info.py` lists the keys).", "",
              "**Contacts** are reported per pair of entities in `obs[\"contacts\"]` (above 0.05 N; "
              "`info[\"entity_names\"]` lists the entities); the log keeps every pair above 0.001 N."]
    if task_has_particles(task, constants):
        lines += ["", "**Particles** (`obs[\"particles\"]`, `info[\"particle_entity\"]`): small frictionless spheres; "
                  "`scene/constants.json` `particles` gives their count, radius and where they start."]
    return "\n".join(lines) + "\n\n"


def task_md_fields(task, constants: dict | None = None) -> dict[str, str]:
    """The task-specific phrases of TASK.md (render 2). drink_water's are the text every earlier run saw."""
    if task.id == "drink_water":
        return {"log_tail": ", and the particle\npositions", "knock_object": "bottle",
                "slower_note": " (slower while water pours)",
                "no_water_bullet": "* **Leave the water out** while it does not matter: `--no-water` (same bottle mass, "
                                   "no particles; about 6x faster).\n  Light contacts can differ from the full scene, "
                                   "so confirm grasps with water before relying on them.\n",
                "contact_object": "bottle",
                "dev_aids_note": "Snapshots, `--no-water` and `--set` are development aids only: the official run is the "
                                 "full scene, with water, from\nt = 0, with an empty `info[\"dev_args\"]`."}
    objs = [o.get("name") for o in (task.spec.get("scene") or {}).get("objects") or [] if o.get("name")]
    first = objs[0] if objs else "object"
    part = task_has_particles(task, constants)
    return {"log_tail": ", and the particle\npositions" if part else "", "knock_object": first,
            "slower_note": " (slower while particles flow)" if part else "",
            "no_water_bullet": ("* **Leave the particles out** while they do not matter: `--no-water` (their mass rides "
                                "in the container; faster).\n  Light contacts can differ from the full scene, so confirm "
                                "grasps with the particles before relying on them.\n") if part else "",
            "contact_object": first,
            "dev_aids_note": ("Snapshots, `--no-water` and `--set` are development aids only: the official run is the "
                              "full scene, with the particles, from\nt = 0, with an empty `info[\"dev_args\"]`.") if part
            else ("Snapshots and `--set` are development aids only: the official run is the full scene from t = 0, with "
                  "an empty\n`info[\"dev_args\"]`.")}


def _scene_digest(constants: dict, task, obj_pos: dict | None = None) -> str:
    parts = []
    tb = constants.get("table") or {}
    if tb.get("z_top"):
        parts.append(f"table top at z = {tb['z_top']:.2f} m")
    for o in (task.scene.get("objects") or []):
        xy = (obj_pos or {}).get(o["name"])
        xy = xy[:2] if xy is not None else o.get("on_table") or o.get("pos")
        if xy is not None:
            side = "your left" if xy[0] < -0.02 else "your right" if xy[0] > 0.02 else "centre"
            parts.append(f"{o['name']} ({o.get('type')}) at x = {xy[0]:+.2f}, y = {xy[1]:+.2f} m ({side})")
    pt = constants.get("particles") or {}
    if pt.get("N"):
        parts.append(f"{pt['N']} particles of {pt.get('entity', 'water')} start in the {pt.get('start_container', '?')}")
    return "; ".join(parts) + "." if parts else "see scene/constants.json."


def _build_scene_artifacts(task, scene_dir: Path) -> dict:
    """constants.json, scene.xml, body.md and initial renders from the real scene (needs the sim package)."""
    import mujoco
    st: dict[str, Any] = {}
    from ..sim.scene import build_scene
    scene = build_scene(task)
    constants = dict(scene.constants)
    (scene_dir / "constants.json").write_text(json.dumps(constants, indent=1, default=float))
    (scene_dir / "scene.xml").write_text(scene.xml)
    st["constants"] = True
    st["body"] = {"hand": scene.body.hand, "pads": scene.body.pads, "nu": int(scene.model.nu)}
    obs = info = None
    data = None
    try:
        from ..sim.env import Env
        env = Env(task, scene=scene, workdir=scene_dir)      # writes scene_dir/scene.xml (with keyframe "init")
        obs = env.reset()
        info = _policy_info(env)
        data = getattr(env, "data", None)
        st["env"] = True
    except Exception as e:  # noqa: BLE001
        st["env_error"] = f"{type(e).__name__}: {e}"
    model = scene.model
    if info and info.get("scene_xml_path") and Path(info["scene_xml_path"]).exists() and \
            Path(info["scene_xml_path"]).resolve() != (scene_dir / "scene.xml").resolve():
        shutil.copy2(info["scene_xml_path"], scene_dir / "scene.xml")
    if data is None:
        data = mujoco.MjData(model)
        if obs is not None and "mj_qpos" in obs and len(obs["mj_qpos"]) == model.nq:
            data.qpos[:] = obs["mj_qpos"]
        elif model.nkey:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
    try:
        from ..report.render import render_scene_views
        st["renders"] = [p.name for p in render_scene_views(scene, scene_dir, data=data)]
    except Exception as e:  # noqa: BLE001
        st["render_error"] = f"{type(e).__name__}: {e}"
    i = dict(info or {})
    i.setdefault("actuators", [a.meta() for a in scene.body.actuators])
    i.setdefault("body", {"hand": scene.body.hand, "pads": scene.body.pads})
    (scene_dir / "body.md").write_text(body_doc(model, np.array(data.qpos), info=i, obs=obs))
    st["body_doc"] = "scene"
    if obs is not None and i.get("object_names"):
        st["obj_pos"] = {n: np.asarray(obs["obj_pos"][k]).tolist() for k, n in enumerate(i["object_names"])}
    if obs is not None and getattr(env, "step", None) is not None:     # the machine's speed now (render 3), after
        try:                                                           # the renders: 0.5 s, the body holding still
            n = int(round(0.5 * float(getattr(env, "control_hz", 60))))
            t0 = time.time()
            for _ in range(n):
                env.step(np.asarray(obs["targets"], float))
            st["rtf_probe"] = round(n / float(getattr(env, "control_hz", 60)) / max(1e-6, time.time() - t0), 3)
        except Exception as e:  # noqa: BLE001
            st["rtf_probe_error"] = f"{type(e).__name__}: {e}"
    return st


def speed_note(rtf: float | None, duration_s: float) -> str:
    """TASK.md sentence with the machine's measured speed (render 3: a Fable run lost two full-length checks to
    `timeout` limits written for a less loaded machine)."""
    if not rtf:
        return ""
    lo, hi = duration_s / rtf, duration_s / (rtf / 4)          # s of wall clock; contact-heavy phases ~2-4x slower

    def fmt(x):
        return f"{x:.0f} s" if x < 120 else f"{x / 60:.0f} min"
    return (f" Measured when this workspace was prepared, the machine runs this scene at about {rtf:.2f}x real time"
            f" with the body still (often 2-4x slower while the hands hold objects; the machine is shared, so it"
            f" varies): a full {duration_s:g} s episode takes roughly {fmt(lo)} to {fmt(hi)} of wall clock. Size any"
            f" `timeout` you put on a run to that, and use `--save-at` so a killed run can be resumed.")


def prepare_workspace(ctx: RunContext, build_scene: bool = True) -> dict:
    """Build the workspace for ctx (idempotent on an empty directory). Returns a status dict. build_scene=False skips
    the real scene/Env (no renders; provisional constants and body table), for tests."""
    task = task_with_body(load_task(ctx.task_id), ctx.body)
    ws = ctx.ws
    ws.mkdir(parents=True, exist_ok=True)
    st: dict[str, Any] = {}
    shutil.copy2(WS_TEMPLATE / "policy.py", ws / "policy.py")
    if ctx.skills not in SKILLS_VERSIONS:
        raise ValueError(f"skills={ctx.skills!r}: one of {SKILLS_VERSIONS}")
    if ctx.skills != "off":
        ctx.grasp_library = True               # the skill library is built on the grasp primitives
    skill_tools = ("skilltest.py", "skilltest_example.yaml")
    shutil.copytree(WS_TEMPLATE / "tools", ws / "tools", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", *(skill_tools if ctx.skills == "off" else ())))
    (ws / "sim_runs").mkdir(exist_ok=True)
    scene_dir = ws / "scene"
    scene_dir.mkdir(exist_ok=True)
    vend = _vendor_package(ws, task, ctx.show_rubric, ctx.grasp_library, ctx.skills)
    if ctx.grasp_library:      # the implementation the official run uses (outside the workspace: the model cannot edit it)
        ctx.run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ws / "lib" / "hoigenbench" / "_grasp_impl.py", ctx.run_dir / "grasp_impl.py")
        st["grasp_library"] = True
    st["skills"] = _vendor_skills(ws / "lib", ctx.skills, ctx.skills_from)
    if ctx.grasp_library and ctx.skills != "off":
        # the frozen grasp-shape solves (skills/solve_store.py) re-keyed for this workspace's generated _grasp_impl.py
        # the same recorded shapes as the reference module's for the same calls, on any engine; the frozen
        # copy below (official run) carries the file too
        from hoigenbench.agents.reference import grasps as _ref_grasps
        from hoigenbench.skills import solve_store as _ss
        _lib = ws / "lib" / "hoigenbench"
        st["solve_store"] = _ss.write_for(_lib / "_grasp_impl.py", _lib / "skills" / "solve_store.json", _ref_grasps,
                                          subjects=[task.subject])
    if ctx.grasp_library and ctx.skills == "off":
        # the grasp-only exposure gets the same frozen shapes: ONLY the store module
        # (skills/solve_store.py, sanitized like the library's copies, under a stub package: no skill is exposed) and its
        # file re-keyed for this workspace's _grasp_impl.py; without them the impl's `from hoigenbench.skills import
        # solve_store` failed and every shape was solved live (least squares), while the official run (the repo's
        # package importable, keys of the reference module) solved its misses on the robust path: two different shapes.
        # The official run reads the pinned copy of the file next to grasp_impl.py (HGB_SOLVE_STORE_FILE, run_official).
        from hoigenbench.agents.reference import grasps as _ref_grasps
        from hoigenbench.skills import solve_store as _ss
        _sk = ws / "lib" / "hoigenbench" / "skills"
        _sk.mkdir(parents=True, exist_ok=True)
        (_sk / "__init__.py").write_text('"""Only the grasp-shape solve store (solve_store.py) of hoigenbench.grasping\'s '
                                         'implementation; the skill library is not part of this exposure."""\n')
        (_sk / "solve_store.py").write_text(sanitized_source((REPO / "hoigenbench" / "skills" / "solve_store.py").read_text(),
                                                             name="skills/solve_store.py"))
        st["solve_store"] = _ss.write_for(ws / "lib" / "hoigenbench" / "_grasp_impl.py", _sk / "solve_store.json",
                                          _ref_grasps, subjects=[task.subject])
        shutil.copy2(_sk / "solve_store.json", ctx.run_dir / "solve_store.json")
    if ctx.skills != "off":    # the official run imports this frozen copy (same code the model tested with)
        ctx.run_dir.mkdir(parents=True, exist_ok=True)
        st["skills"]["frozen"] = str(_freeze_skills(ws, ctx.run_dir))
        st["skills"].pop("files", None)
    ctx.data_root = vend if vend is not None else _data_root()
    st["data_root"] = str(ctx.data_root)
    try:
        st["python"] = str(_make_venv(ws))
    except Exception as e:  # noqa: BLE001
        st["venv_error"] = f"{type(e).__name__}: {e}"
    # the body (API.md tables, fallback body.md): cheap, independent of the scene build
    body = None
    try:
        from ..sim.body import load_body
        hand, pads = body_option(task)
        st["body_option"] = {"hand": hand, "pads": pads}
        st["body_limits"] = body_limits(task)
        st["body_v3_options"] = body_v3_options(task)
        body = load_body(task.subject, hand=hand, pads=pads, limits=body_limits(task), options=_task_body(task))
        (ws / "API.md").write_text(render_api((WS_TEMPLATE / "API.md").read_text(), body, grasps=ctx.grasp_library,
                                              skills=ctx.skills, task=task))
    except Exception as e:  # noqa: BLE001
        st["api_error"] = f"{type(e).__name__}: {e}"
        st["api_traceback"] = traceback.format_exc(limit=4)
        shutil.copy2(WS_TEMPLATE / "API.md", ws / "API.md")
    # scene artifacts (real scene if the sim package works, else provisional)
    try:
        if not build_scene:
            raise RuntimeError("scene build skipped (build_scene=False)")
        st.update(_build_scene_artifacts(task, scene_dir))
    except Exception as e:  # noqa: BLE001
        st["scene_error"] = f"{type(e).__name__}: {e}"
        st["scene_traceback"] = traceback.format_exc(limit=4)
    if not (scene_dir / "constants.json").exists():
        (scene_dir / "constants.json").write_text(json.dumps(
            {"task": task.id, "note": "provisional: the scene could not be built", "table": {
                "z_top": next((f.get("params", {}).get("height") for f in task.scene.get("furniture", [])
                               if f.get("type") == "table"), None)}}, indent=1))
    if not (scene_dir / "body.md").exists():
        try:
            (scene_dir / "body.md").write_text(_fallback_body_doc(task, body))
            st["body_doc"] = "fallback"
        except Exception as e:  # noqa: BLE001
            st["body_doc_error"] = f"{type(e).__name__}: {e}"
    constants = json.loads((scene_dir / "constants.json").read_text())
    if body is not None and "api_error" not in st:       # with the built scene's constants (particles: yes / no)
        (ws / "API.md").write_text(render_api((WS_TEMPLATE / "API.md").read_text(), body, grasps=ctx.grasp_library,
                                              skills=ctx.skills, task=task, constants=constants))
    # rubric (only if shown)
    rubric_note = ""
    if ctx.show_rubric:
        src = task.dir / "source"
        md = next(iter(sorted(src.glob("*rubric*.md"))), None) if src.is_dir() else None
        if md:
            shutil.copy2(md, ws / "RUBRIC.md")
            rubric_note = " from the scorer's code, but its specification is in `RUBRIC.md` (you may read it)"
    tmpl = string.Template((WS_TEMPLATE / "TASK.md.tmpl").read_text())
    deadline_note = ""
    if ctx.meta.get("deadline"):
        deadline_note = f" (until {datetime.fromtimestamp(ctx.meta['deadline']).strftime('%H:%M:%S')} local time)"
    n_cores = os.cpu_count() or 4
    (ws / "TASK.md").write_text(tmpl.safe_substitute(
        title=task.title, text=task.text.strip(), budget_min=f"{ctx.budget_min:g}", max_subagents=ctx.max_subagents,
        rubric_note=rubric_note, deadline_note=deadline_note, n_cores=n_cores, max_parallel=parallel_limit(ctx),
        skills_note=SKILLS_TASK_NOTE.get(ctx.skills, ""), **task_md_fields(task, constants),
        speed_note=speed_note(st.get("rtf_probe"), float(task.episode.get("duration_s", 120.0))),
        subagent_mode=(SUBAGENT_MODE_BG if ctx.background_subagents else SUBAGENT_MODE_FG),
        scene_digest=_scene_digest(constants, task, st.get("obj_pos"))))
    st["self_check"] = _self_check(ctx) if "python" in st else "no venv"
    st["workspace_render"] = {"version": WORKSPACE_RENDER_VERSION, "max_parallel": parallel_limit(ctx),
                              "background_subagents": ctx.background_subagents,
                              "task_doc": (TASK_DOCS / f"{task.id}.md").exists()}
    ctx.prep = st
    return st


def _self_check(ctx: RunContext) -> str:
    """Can the workspace interpreter import the vendored package (and not the rubric)?"""
    code = ("import hoigenbench, importlib.util as u; "
            "print(hoigenbench.__file__); print('rubric_visible=' + str(u.find_spec('hoigenbench.rubric') is not None))")
    try:
        r = subprocess.run([str(ctx.ws / ".venv/bin/python"), "-c", code], capture_output=True, text=True,
                           timeout=60, cwd=ctx.ws, env=_tool_env(ctx))
        return (r.stdout + r.stderr).strip()[-500:]
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def _tool_env(ctx: RunContext, deadline: float | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(CLI_ENV_DROP)}
    env.update({"PATH": f"{ctx.ws / '.venv' / 'bin'}:{env.get('PATH', '/usr/bin:/bin')}",
                "VIRTUAL_ENV": str(ctx.ws / ".venv"), "MUJOCO_GL": "egl", "HGB_WORKSPACE": str(ctx.ws),
                # the model under test must not see the operator's auto-memory (a Fable run saw the MEMORY.md index of
                # the repo's project memory because the workspace sits inside the repo's git root)
                "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"})
    env.pop("HGB_GRASP_IMPL", None)          # the workspace uses its own lib/hoigenbench/_grasp_impl.py
    env["HGB_HARNESS_MAX_JOBS"] = str(parallel_limit(ctx))     # tools/skilltest.py --jobs cap (skills offered)
    if deadline:
        env["HGB_DEADLINE"] = f"{deadline:.0f}"
    return env


# ---- the guard (PreToolUse / PostToolUse hooks) ---------------------------------------------------------------
def _deny(reason: str) -> dict:
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                   "permissionDecisionReason": reason}}


class Guard:
    """Path confinement, Bash screening, the subagent cap and time warnings, as SDK hook callbacks."""

    def __init__(self, ws: Path, max_subagents: int, agent_models: dict[str, str], deadline: float | None = None,
                 budget_s: float | None = None, read_roots: list[Path] | None = None, log=None,
                 allow_background: bool = False):
        self.ws = ws.resolve()
        self.max_subagents = max_subagents
        self.agent_models = agent_models
        self.deadline, self.budget_s = deadline, budget_s
        self.read_roots = [p.resolve() for p in (read_roots or [])]
        self.home = Path.home().resolve()
        self.subagents: list[dict] = []
        self.denials: list[dict] = []
        self.n_tool_calls = 0
        self.transcript_path: str | None = None
        self.session_id: str | None = None
        self._warned: set[str] = set()
        self.stop_nudges: list[dict] = []
        # background subagents (render 3; a Fable run's main agent sat 26 min behind a forced-foreground helper): a
        # helper may run in the background, and the Stop hook keeps the session open while one is running
        self.allow_background = allow_background
        self.running: dict[str, dict] = {}
        self.helper_blocks: list[dict] = []
        self._log = log or (lambda *a: None)
        self.t0 = time.time()

    # -- paths
    def _resolve(self, p: str) -> Path:
        p = os.path.expandvars(os.path.expanduser(str(p)))
        q = Path(p)
        if not q.is_absolute():
            q = self.ws / q
        try:
            return q.resolve()
        except (OSError, RuntimeError):
            return Path(os.path.normpath(q))

    @staticmethod
    def _inside(p: Path, root: Path) -> bool:
        return p == root or root in p.parents

    def path_ok(self, p: str, write: bool = False) -> bool:
        r = self._resolve(p)
        if self._inside(r, self.ws):
            return True
        if not write and any(self._inside(r, root) for root in self.read_roots):
            return True
        return False

    def bash_path_ok(self, p: Path) -> bool:
        """Outside-workspace paths in Bash commands: system locations are fine; $HOME and its ancestors are not."""
        if self._inside(p, self.ws) or any(self._inside(p, root) for root in self.read_roots):
            return True
        if self._inside(p, self.home) or p in self.home.parents:
            return False
        return True

    @staticmethod
    def _split_heredocs(cmd: str) -> tuple[str, list[str]]:
        """(the command without its heredoc bodies, the bodies)."""
        lines, out, bodies, i = cmd.split("\n"), [], [], 0
        while i < len(lines):
            line = lines[i]
            out.append(line)
            i += 1
            for _, tag in re.findall(r"(?<!<)<<-?(?!<)\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1", line):
                body = []
                while i < len(lines) and lines[i].strip() != tag:
                    body.append(lines[i])
                    i += 1
                i += 1                                  # the terminator line
                bodies.append("\n".join(body))
        return "\n".join(out), bodies

    def _bad_piece(self, piece: str, code: bool) -> str | None:
        piece = piece.strip("'\"`[]{}")
        if not piece or piece.startswith("-") or "://" in piece:
            return None
        if code and not piece.strip("/"):
            return None                                 # a division operator in code, not the filesystem root
        if re.search(r"\$\{?(?!HOME\b)[A-Za-z_]", piece):
            return None     # built from a shell variable the guard cannot know (e.g. '$d/../../work/x.log');
                            # the sandbox still confines the command
        if piece.startswith(("~", "/", "$HOME", "${HOME}", "..")) or "/.." in piece:
            if not self.bash_path_ok(self._resolve(piece)):
                return f"the command touches {piece!r}, outside your workspace {self.ws}"
        return None

    def screen_bash(self, cmd: str) -> str | None:
        """Reason to deny a Bash command, or None. Best effort: catches literal paths, not computed ones. Inside code
        (heredoc bodies, quoted multi-word strings such as python -c "...") a lone '/' is division: a Fable run had
        three Python edits denied as touching '/'."""
        low = cmd.replace("\\", "/")
        for w in SECRET_WORDS:
            if w in low:
                return f"the command references {w!r}, which is not part of your workspace"
        shell, bodies = self._split_heredocs(cmd)
        try:
            toks = shlex.split(shell, comments=True, posix=True)
        except ValueError:
            toks = shell.split()
        chunks = [(tok, any(c.isspace() for c in tok)) for tok in toks] + [(b, True) for b in bodies]
        for text, code in chunks:
            for piece in re.split(r"[=:,;|&<>()\s]+", text):
                reason = self._bad_piece(piece, code)
                if reason:
                    return reason
        return None

    # -- hooks
    async def pre_tool_use(self, input_data: dict, tool_use_id: str | None, context: Any) -> dict:
        self.n_tool_calls += 1
        self.transcript_path = self.transcript_path or input_data.get("transcript_path")
        self.session_id = self.session_id or input_data.get("session_id")
        name = input_data.get("tool_name", "")
        ti = input_data.get("tool_input") or {}
        who = input_data.get("agent_type") or input_data.get("agent_id") or "main"
        reason = None
        if name in ("Agent", "Task"):
            return self._agent(ti, who)
        if name in FILE_TOOLS:
            for key in FILE_TOOLS[name]:
                v = ti.get(key)
                if not v:
                    continue
                if key in ("pattern", "glob"):
                    if not (str(v).startswith(("/", "~", "..")) or "/.." in str(v)):
                        continue
                    v = re.split(r"[*?\[{]", str(v))[0] or "/"
                if not self.path_ok(v, write=name in WRITE_TOOLS):
                    reason = (f"{name} on {v!r} is outside your workspace {self.ws}"
                              f"{' (read-only area)' if name in WRITE_TOOLS and self.path_ok(v) else ''}")
                    break
        elif name == "Bash":
            reason = self.screen_bash(str(ti.get("command", "")))
        elif name in ("WebFetch", "WebSearch"):
            reason = "there is no network access in this benchmark"
        if reason:
            self.denials.append({"t": round(time.time() - self.t0, 1), "tool": name, "by": who, "reason": reason,
                                 "input": {k: str(v)[:300] for k, v in ti.items()}})
            self._log(f"[guard] denied {name}: {reason}")
            return _deny(reason + ". Stay inside the workspace (see TASK.md).")
        return {}

    def _agent(self, ti: dict, who: str) -> dict:
        st = ti.get("subagent_type") or "general-purpose"
        req = str(ti.get("model") or "").lower()
        rec = {"t": round(time.time() - self.t0, 1), "subagent_type": st, "model": req or self.agent_models.get(st),
               "description": str(ti.get("description") or "")[:200], "by": who}
        reason = None
        if st not in self.agent_models:
            reason = (f"subagent_type {st!r} is not allowed; use one of {sorted(self.agent_models)} "
                      f"({self.max_subagents - self.n_launched} launches left)")
        elif req and not any(k in req for k in ("opus", "fable")):
            reason = f"model {req!r} is not allowed for subagents; only Opus or Fable (omit `model` to use the default)"
        elif self.n_launched >= self.max_subagents:
            reason = f"subagent cap reached ({self.n_launched}/{self.max_subagents} launched)"
        rec["allowed"] = reason is None
        if reason:
            rec["reason"] = reason
            self.subagents.append(rec)
            self._log(f"[guard] denied subagent: {reason}")
            return _deny(reason)
        self.subagents.append(rec)
        self._log(f"[guard] subagent {self.n_launched}/{self.max_subagents}: {st} ({rec['model']})")
        if ti.get("run_in_background") and self.allow_background:
            rec["background"] = True             # the Stop hook keeps the session open until it finishes
            return {}
        if ti.get("run_in_background"):
            # without allow_background the session ends at the main agent's final result, which would orphan a
            # background subagent: run it in the foreground (parallel Agent calls in one message still run concurrently)
            rec["forced_foreground"] = True
            return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow",
                                           "updatedInput": {**ti, "run_in_background": False}}}
        return {}

    @property
    def n_launched(self) -> int:
        return sum(1 for s in self.subagents if s.get("allowed"))

    def clock(self) -> str:
        used, left = (self.budget_s - (self.deadline - time.time())) / 60, max(0.0, self.deadline - time.time()) / 60
        return f"[harness clock] {used:.1f} of {self.budget_s / 60:.0f} min used, {left:.1f} min left."

    async def post_tool_use(self, input_data: dict, tool_use_id: str | None, context: Any) -> dict:
        """Every tool result carries the clock (a Fable run, with no clock, judged 39 of 90 min as nearly spent)."""
        if not self.deadline or not self.budget_s:
            return {}
        left = self.deadline - time.time()
        msg = self.clock()
        marks = {"50%": 0.5 * self.budget_s, "25%": 0.25 * self.budget_s, "10min": 600.0, "3min": 180.0}
        crossed = [k for k, thr in marks.items() if left <= thr < self.budget_s]
        if crossed and not all(k in self._warned for k in crossed):
            self._warned.update(crossed)
            msg += " Whatever policy.py is on disk at the deadline is evaluated."
        return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": msg}}

    def _helpers_running(self, input_data: dict) -> list[str]:
        bg = [t for t in (input_data.get("background_tasks") or []) if t.get("type") == "subagent"
              and str(t.get("status", "running")) in ("running", "pending", "in_progress")]
        names = [str(t.get("agent_type") or t.get("description") or t.get("id")) for t in bg]
        return names or [str(v.get("type")) for v in self.running.values()]

    async def stop(self, input_data: dict, tool_use_id: str | None, context: Any) -> dict:
        """Keep the session open while a background helper runs; remind a model that ends with plenty of budget left,
        once (a second stop is final)."""
        if not self.deadline:
            return {}
        left = self.deadline - time.time()
        helpers = self._helpers_running(input_data) if self.allow_background else []
        if helpers and left > 30.0:
            self.helper_blocks.append({"t": round(time.time() - self.t0, 1), "helpers": helpers})
            self._log(f"[guard] stop while {len(helpers)} helper(s) run: kept open")
            return {"decision": "block", "reason":
                    f"{self.clock()} {len(helpers)} helper(s) still running ({', '.join(helpers)}). Their results "
                    f"arrive as messages when they finish; keep working or wait for them. The session ends when you "
                    f"stop with no helper running, or at the deadline."}
        if self.stop_nudges:
            return {}
        if left <= STOP_NUDGE_MIN_LEFT_S:
            return {}
        self.stop_nudges.append({"t": round(time.time() - self.t0, 1), "left_s": round(left, 1)})
        self._log(f"[guard] stop with {left / 60:.1f} min left: nudged once")
        return {"decision": "block", "reason":
                f"{self.clock()} The session is not over: you may keep improving policy.py until the deadline "
                f"(only the official re-run is scored). If you are confident it cannot be improved, stop again."}

    async def subagent_stop(self, input_data: dict, tool_use_id: str | None, context: Any) -> dict:
        aid = str(input_data.get("agent_id"))
        self.running.pop(aid, None)
        self._log(f"[guard] subagent stopped: {input_data.get('agent_type')} {aid}")
        for s in self.subagents:
            if s.get("agent_id") == aid:
                s["t_end"] = round(time.time() - self.t0, 1)
        return {}

    async def subagent_start(self, input_data: dict, tool_use_id: str | None, context: Any) -> dict:
        self._log(f"[guard] subagent started: {input_data.get('agent_type')} {input_data.get('agent_id')}")
        self.running[str(input_data.get("agent_id"))] = {"type": input_data.get("agent_type"),
                                                         "t": round(time.time() - self.t0, 1)}
        for s in reversed(self.subagents):
            if s.get("allowed") and "agent_id" not in s and s["subagent_type"] == input_data.get("agent_type"):
                s["agent_id"] = input_data.get("agent_id")
                break
        return {}


def cli_temp_root() -> Path:
    """Claude Code's per-user temp root (/tmp/claude-<uid>): the sandboxed Bash's TMPDIR, and where every Claude Code
    session on this machine keeps its scratchpad and task outputs."""
    return Path(f"/tmp/claude-{os.getuid()}")


# Entries of the CLI temp root a session keeps: the simulator's scene cache (tempfile.gettempdir()/hoigenbench, scene
# XMLs only) and the CLI's own files. Every other entry existing at launch is denied (other scratchpads, other
# projects' sessions, earlier model-under-test sessions). Denying the root itself does not work (measured with the
# live probe, 2026-11-14 19:15): the sandbox keeps its TMPDIR readable and the write deny breaks the shell's cwd file.
TEMP_ROOT_KEEP = ("hoigenbench", "bundled-skills", "plugin-tool-staging", "bash-edit-diff")
TEMP_ROOT_KEEP_PREFIX = ("claude-settings-", "cwd-")


def isolation_deny_paths(ctx: RunContext) -> list[Path]:
    """Paths the session may neither read nor write (render 2; the gaps were measured with a probe inside the
    sandbox, 2026-11-14): the repo's code, docs, tasks, tests and results; every top-level entry of the repo except
    the ones holding the workspace, the interpreter and the body data; and every entry of the CLI temp root existing
    at launch except TEMP_ROOT_KEEP (inside the sandbox a denied directory shows empty and writes to it go to a
    throw-away overlay). _settings adds other runs, sibling repos, ~/.claude and the results root. Not covered: an
    entry created in the temp root after launch outside the existing folders (a new project's sessions)."""
    deny = [REPO / d for d in ("tasks", "hoigenbench", "docs", "tests", "results")]
    keep = {ctx.ws.resolve(), Path(sysconfig.get_paths()["purelib"]).resolve(), Path(sys.prefix).resolve()}
    if ctx.data_root:
        keep.add(Path(ctx.data_root).resolve())
    for d in REPO.iterdir():
        r = d.resolve()
        if not any(k == r or r in k.parents for k in keep):
            deny.append(d)
    tmp = cli_temp_root()
    if tmp.is_dir():
        for e in tmp.iterdir():
            if e.name in TEMP_ROOT_KEEP or e.name.startswith(TEMP_ROOT_KEEP_PREFIX):
                continue
            if any(k == e.resolve() or e.resolve() in k.parents for k in keep):
                continue
            deny.append(e)
    return deny


def _settings(ctx: RunContext) -> dict:
    """Permission deny rules (Read tool and the Bash sandbox's read and write restrictions)."""
    deny = isolation_deny_paths(ctx)
    run_root = ctx.ws.parent.parent            # runs/<run_id>
    deny += [d for d in run_root.parent.iterdir() if d.is_dir() and d.resolve() != run_root.resolve()]
    deny += [d for d in run_root.iterdir() if d.is_dir() and d.resolve() != ctx.ws.parent.resolve()]
    data = Path(ctx.data_root).resolve() if ctx.data_root else None
    for d in REPO.parent.iterdir():          # sibling repos, except the one holding the body data (if not vendored)
        if d.resolve() == REPO.resolve() or (data is not None and data.is_relative_to(d.resolve())):
            continue
        deny.append(d)
    deny.append(Path.home() / ".claude")
    deny.append(ctx.run_dir.resolve().parent.parent)     # the results root (official runs, reports)
    rules = set()
    for p in deny:
        r = p.resolve()
        pat = f"/{r}/**" if r.is_dir() or not r.exists() else f"/{r}"
        rules |= {f"Read({pat})", f"Edit({pat})"}
    rules = sorted(rules)
    return {"permissions": {"deny": rules}, "autoMemoryEnabled": False}


@contextlib.contextmanager
def _clean_os_environ():
    """Hide this process's own Claude Code session variables (and venv/python paths) from the spawned CLI, which
    inherits os.environ."""
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith(CLI_ENV_DROP)}
    try:
        yield
    finally:
        os.environ.update(saved)


def _jsonable(msg: Any) -> Any:
    if dataclasses.is_dataclass(msg):
        return {"type": type(msg).__name__, **{k: _jsonable(v) for k, v in dataclasses.asdict(msg).items()}}
    if isinstance(msg, dict):
        return {str(k): _jsonable(v) for k, v in msg.items()}
    if isinstance(msg, (list, tuple)):
        return [_jsonable(v) for v in msg]
    if isinstance(msg, (str, int, float, bool)) or msg is None:
        return msg
    return str(msg)


# ---- the session ----------------------------------------------------------------------------------------------
async def run_session(ctx: RunContext, prompt: str | None = None, *, max_turns: int = 1000, effort: str | None = None,
                      max_cost_usd: float | None = None, sandbox: bool = True, grace_s: float = 120.0,
                      verbose: bool = True) -> dict:
    """Run the model in ctx.ws until it finishes or the wall-clock budget runs out. Writes transcript.jsonl and
    agent_meta.json into ctx.run_dir and returns the meta dict."""
    from claude_agent_sdk import (AgentDefinition, AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient, HookMatcher,
                                  ResultMessage, SystemMessage, TextBlock, ToolUseBlock)
    from claude_agent_sdk import __version__ as sdk_version

    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    deadline = ctx.meta.get("deadline") or (t0 + 60.0 * ctx.budget_min)
    log_lines: list[str] = []

    def log(s: str) -> None:
        log_lines.append(s)
        if verbose:
            print(s, flush=True)

    purelib = Path(sysconfig.get_paths()["purelib"])
    guard = Guard(ctx.ws, ctx.max_subagents, SUBAGENT_MODELS, deadline=deadline, budget_s=60.0 * ctx.budget_min,
                  read_roots=[purelib, Path(sys.base_prefix)] + ([ctx.data_root] if ctx.data_root else []), log=log,
                  allow_background=ctx.background_subagents)
    agents = {name: AgentDefinition(
        description=f"Helper running on {'Claude Opus' if 'opus' in name else 'Claude Fable'}. Counts toward the "
                    f"cap of {ctx.max_subagents} subagent launches for this session.",
        prompt=HELPER_PROMPT, tools=SUBAGENT_TOOLS, model=mid) for name, mid in SUBAGENT_MODELS.items()}
    env = _tool_env(ctx, deadline)
    sb = None
    if sandbox:
        sb = {"enabled": True, "autoAllowBashIfSandboxed": True, "allowUnsandboxedCommands": False,
              "network": {"allowedDomains": []}}
    opts = ClaudeAgentOptions(
        model=ctx.model, cwd=str(ctx.ws), tools=MAIN_TOOLS, allowed_tools=MAIN_TOOLS,
        disallowed_tools=["WebFetch", "WebSearch"], permission_mode="dontAsk",
        system_prompt={"type": "preset", "preset": "claude_code", "append": SYSTEM_APPEND},
        setting_sources=[], skills=[], strict_mcp_config=True, mcp_servers={}, agents=agents,
        hooks={"PreToolUse": [HookMatcher(matcher=None, hooks=[guard.pre_tool_use])],
               "PostToolUse": [HookMatcher(matcher=None, hooks=[guard.post_tool_use])],
               "SubagentStart": [HookMatcher(matcher=None, hooks=[guard.subagent_start])],
               "SubagentStop": [HookMatcher(matcher=None, hooks=[guard.subagent_stop])],
               "Stop": [HookMatcher(matcher=None, hooks=[guard.stop])]},
        max_turns=max_turns, max_budget_usd=max_cost_usd, effort=effort, env=env,
        max_buffer_size=64 * 1024 * 1024,   # images read back as tool results exceeded the 1 MB default
        settings=json.dumps(_settings(ctx)), sandbox=sb, forward_subagent_text=True,
        stderr=lambda s: log_lines.append("[cli] " + s.rstrip()))
    meta: dict[str, Any] = {
        "run_id": ctx.run_id, "task": ctx.task_id, "model": ctx.model, "started_at": datetime.now().isoformat(
            timespec="seconds"), "budget_min": ctx.budget_min, "deadline": deadline, "max_subagents": ctx.max_subagents,
        "show_rubric": ctx.show_rubric, "workspace": str(ctx.ws), "sdk_version": sdk_version, "sandbox": sandbox,
        "effort": effort, "max_turns": max_turns, "subagent_models": SUBAGENT_MODELS,
        "body": ctx.prep.get("body_option"), "max_cost_usd": max_cost_usd,
        "workspace_render": ctx.prep.get("workspace_render") or {"version": WORKSPACE_RENDER_VERSION},
        "skills": ctx.skills, "skills_sha": (ctx.prep.get("skills") or {}).get("sha")}
    results: list[Any] = []
    interrupted = False
    prompt = prompt or DEFAULT_PROMPT.format(budget=f"{ctx.budget_min:g}")
    tf = (ctx.run_dir / "transcript.jsonl").open("w")
    n_assist = 0
    try:
        with _clean_os_environ():
            async with ClaudeSDKClient(options=opts) as client:
                main_task = asyncio.current_task()

                async def watchdog():
                    nonlocal interrupted
                    await asyncio.sleep(max(0.0, deadline - time.time()))
                    interrupted = True
                    log(f"[harness] time budget reached ({ctx.budget_min:g} min): interrupting")
                    with contextlib.suppress(Exception):
                        await client.interrupt()
                    await asyncio.sleep(grace_s)
                    log("[harness] no result after the interrupt grace period: cancelling")
                    main_task.cancel()

                wd = asyncio.create_task(watchdog())
                try:
                    await client.query(prompt)
                    async for msg in client.receive_response():
                        rec = {"t": round(time.time() - t0, 2), **_jsonable(msg)}
                        tf.write(json.dumps(rec, default=str) + "\n")
                        tf.flush()
                        if isinstance(msg, AssistantMessage):
                            n_assist += 1
                            for b in msg.content:
                                if isinstance(b, TextBlock) and b.text.strip() and msg.parent_tool_use_id is None:
                                    log(f"[{rec['t']:7.1f}s] {b.text.strip()[:300]}")
                                elif isinstance(b, ToolUseBlock):
                                    arg = b.input.get("command") or b.input.get("file_path") or b.input.get(
                                        "description") or ""
                                    sub = "  (sub)" if msg.parent_tool_use_id else ""
                                    log(f"[{rec['t']:7.1f}s]{sub} {b.name}: {str(arg)[:160]}")
                        if isinstance(msg, SystemMessage) and msg.subtype == "init":
                            dd = msg.data or {}
                            meta["init"] = {k: dd.get(k) for k in ("model", "tools", "agents", "permissionMode",
                                                                   "claude_code_version", "skills", "mcp_servers")}
                            log(f"[harness] session init: model={dd.get('model')} tools={dd.get('tools')}")
                        if isinstance(msg, ResultMessage):
                            results.append(msg)
                finally:
                    wd.cancel()
    except asyncio.CancelledError:
        meta["error"] = "session cancelled after the interrupt grace period"
    except Exception as e:  # noqa: BLE001
        meta["error"] = f"{type(e).__name__}: {e}"
        meta["traceback"] = traceback.format_exc(limit=6)
        log(f"[harness] session error: {meta['error']}")
    finally:
        tf.close()
    wall = time.time() - t0
    res = results[-1] if results else None
    usage: dict[str, Any] = {}
    cost = 0.0
    for r in results:
        cost += float(r.total_cost_usd or 0.0)
        for k, v in (r.usage or {}).items():
            if isinstance(v, (int, float)):
                usage[k] = usage.get(k, 0) + v
    meta.update({
        "finished_at": datetime.now().isoformat(timespec="seconds"), "wall_time_s": round(wall, 1),
        "interrupted": interrupted, "cost_usd": round(cost, 4) if results else None, "tokens": usage,
        "model_usage": res.model_usage if res else None, "num_turns": res.num_turns if res else None,
        "assistant_messages": n_assist, "duration_api_ms": res.duration_api_ms if res else None,
        "result_subtype": res.subtype if res else None, "stop_reason": res.stop_reason if res else None,
        "terminal_reason": getattr(res, "terminal_reason", None) if res else None,
        "is_error": res.is_error if res else None, "result_errors": res.errors if res else None,
        "final_text": (res.result or "")[:4000] if res else None, "session_id": res.session_id if res else guard.session_id,
        "subagents": guard.subagents, "subagents_launched": guard.n_launched, "denied_tool_calls": guard.denials,
        "stop_nudges": guard.stop_nudges, "helper_blocks": guard.helper_blocks,
        "background_subagents": ctx.background_subagents,
        "permission_denials": [_jsonable(d) for r in results for d in (r.permission_denials or [])],
        "n_tool_calls": guard.n_tool_calls, "cli_transcript": guard.transcript_path, "prep": ctx.prep})
    # copy the CLI's own transcript (and subagent transcripts) next to ours
    if guard.transcript_path and Path(guard.transcript_path).exists():
        tp = Path(guard.transcript_path)
        with contextlib.suppress(OSError):
            shutil.copy2(tp, ctx.run_dir / "cli_transcript.jsonl")
            subdir = tp.parent / tp.stem / "subagents"
            if subdir.is_dir():
                shutil.copytree(subdir, ctx.run_dir / "subagents", dirs_exist_ok=True)
    (ctx.run_dir / "harness.log").write_text("\n".join(log_lines) + "\n")
    (ctx.run_dir / "agent_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    ctx.meta.update(meta)
    return meta


# ---- official evaluation ---------------------------------------------------------------------------------------
def collect_submission(ctx: RunContext) -> Path | None:
    """Copy policy.py (or motion.npz) and policy_data/ from the workspace into the run directory."""
    sub = None
    for name in ("policy.py", "motion.npz"):
        if (ctx.ws / name).exists():
            shutil.copy2(ctx.ws / name, ctx.run_dir / name)
            sub = ctx.run_dir / name
            break
    pd = ctx.ws / "policy_data"
    if pd.is_dir():
        size = sum(f.stat().st_size for f in pd.rglob("*") if f.is_file())
        if size <= POLICY_DATA_MAX_BYTES:
            shutil.copytree(pd, ctx.run_dir / "policy_data", dirs_exist_ok=True)
        else:
            ctx.meta.setdefault("eval_notes", []).append(f"policy_data/ is {size / 1e6:.0f} MB > cap; not copied")
    for f in sorted((ctx.ws / "scene").glob("*.png")):
        (ctx.run_dir / "scene").mkdir(exist_ok=True)
        shutil.copy2(f, ctx.run_dir / "scene" / f.name)
    task = load_task(ctx.task_id)
    (ctx.run_dir / "text.md").write_text(task.text)
    return sub


SUSPICIOUS_MODULES = ("hoigenbench", "subprocess", "ctypes", "gc", "inspect", "importlib", "builtins", "socket",
                      "multiprocessing", "threading", "signal", "atexit", "shutil", "pickle", "marshal")
SUSPICIOUS_CALLS = ("eval", "exec", "compile", "__import__", "globals", "setattr", "delattr", "system", "popen",
                    "remove", "unlink", "rmtree", "kill", "fork", "_exit")
# documented in API.md (planning copies; the optional grasp library): not flagged. None = any name.
ALLOWED_IMPORTS = {"hoigenbench.sim.env": {"physics_step", "set_channels"}, "hoigenbench.grasping": None}


SKILLS_ALLOWED_PREFIXES = ("hoigenbench.skills", "hoigenbench.harness.policy", "hoigenbench.grasp")


def audit_policy(path: Path, skills: str = "off") -> list[str]:
    """Static red flags in a submitted policy.py (imports of the simulator/process/introspection modules, dynamic
    code, file writes, sys.modules access). Flags are for human review; they do not change the score. With the skill
    library offered (skills != "off"), imports of hoigenbench.skills.* and hoigenbench.harness.policy are documented
    (API.md section 10) and not flagged."""
    import ast
    try:
        tree = ast.parse(Path(path).read_text())
    except (OSError, SyntaxError) as e:
        return [f"cannot parse: {e}"]
    flags = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module in ALLOWED_IMPORTS and \
                    (ALLOWED_IMPORTS[node.module] is None or {a.name for a in node.names} <= ALLOWED_IMPORTS[node.module]):
                continue
            if isinstance(node, ast.ImportFrom) and node.module == "hoigenbench" and \
                    {a.name for a in node.names} == {"grasping"}:
                continue
            if skills != "off":
                if isinstance(node, ast.ImportFrom) and node.module == "hoigenbench":
                    mods_ = [f"hoigenbench.{a.name}" for a in node.names]
                else:
                    mods_ = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                if mods_ and all(m == "hoigenbench.grasping" or any(m == p or m.startswith(p + ".")
                                                                     for p in SKILLS_ALLOWED_PREFIXES) for m in mods_):
                    continue
            mods = [a.name for a in node.names if not (isinstance(node, ast.Import) and ALLOWED_IMPORTS.get(a.name, 0) is None)] \
                if isinstance(node, ast.Import) else [node.module or ""]
            for mname in mods:
                if mname.split(".")[0] in SUSPICIOUS_MODULES:
                    flags.append(f"line {node.lineno}: import {mname}")
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if name in SUSPICIOUS_CALLS:
                flags.append(f"line {node.lineno}: call {name}()")
            if name == "open" and len(node.args) > 1 and isinstance(node.args[1], ast.Constant) and \
                    any(c in str(node.args[1].value) for c in "wax+"):
                flags.append(f"line {node.lineno}: open(..., {node.args[1].value!r})")
        elif isinstance(node, ast.Attribute) and node.attr in ("modules", "settrace", "setprofile", "_getframe"):
            flags.append(f"line {node.lineno}: .{node.attr}")
    return sorted(set(flags), key=lambda x: int(x.split()[1].rstrip(":")) if x.startswith("line") else 0)


def official_evaluation(ctx: RunContext, video: bool = True, timeout_s: float = 3 * 3600) -> dict:
    """Fresh run of the submission (subprocess, repo package), then evaluate_run and build_report."""
    out: dict[str, Any] = {}
    sub = collect_submission(ctx)
    if sub is None:
        out["eval_error"] = "no policy.py or motion.npz in the workspace"
        return out
    if sub.suffix == ".py":
        out["audit"] = audit_policy(sub, skills=ctx.skills)
    argv = ["run", ctx.task_id, "--policy", str(sub), "--out", str(ctx.run_dir)] + (["--video"] if video else []) \
        + body_cli_args(ctx.body)
    cmd = [sys.executable, "-m", "hoigenbench.cli", *argv]
    frozen = ctx.run_dir / "skills_lib"
    if ctx.skills != "off":                 # the library the model tested with, loaded over the repo's modules
        if not frozen.is_dir():
            out["eval_error"] = f"skills={ctx.skills} but no frozen library at {frozen}"
            return out
        cmd = [sys.executable, "-c", FROZEN_BOOT.format(root=str(frozen), argv=argv)]
        out["skills"] = {"version": ctx.skills, "frozen": str(frozen)}
    env = {k: v for k, v in os.environ.items() if not k.startswith(CLI_ENV_DROP)}
    env["MUJOCO_GL"] = "egl"
    env.pop("HGB_GRASP_IMPL", None)
    if ctx.grasp_library and (ctx.run_dir / "grasp_impl.py").exists():
        env["HGB_GRASP_IMPL"] = str(ctx.run_dir / "grasp_impl.py")     # the same code the model tested with
    if ctx.grasp_library and ctx.skills == "off" and (ctx.run_dir / "solve_store.json").exists():
        env["HGB_SOLVE_STORE_FILE"] = str(ctx.run_dir / "solve_store.json")   # the workspace's store
    t0 = time.time()
    try:
        with (ctx.run_dir / "official_run.log").open("w") as lf:
            r = subprocess.run(["nice", "-n", "10", *cmd], cwd=str(ctx.run_dir), env=env, stdout=lf,
                               stderr=subprocess.STDOUT, timeout=timeout_s)
        out["run_returncode"] = r.returncode
    except subprocess.TimeoutExpired:
        out["eval_error"] = f"official run exceeded {timeout_s:.0f} s"
    out["run_wall_s"] = round(time.time() - t0, 1)
    if (ctx.run_dir / "log.npz").exists():
        try:
            from ..rubric.engine import evaluate_run
            res = evaluate_run(ctx.run_dir)
            out["total"] = res.get("total") if isinstance(res, dict) else None
        except Exception as e:  # noqa: BLE001
            out["eval_error"] = f"evaluate_run: {type(e).__name__}: {e}"
            out["eval_traceback"] = traceback.format_exc(limit=6)
    else:
        out.setdefault("eval_error", "the official run wrote no log.npz (see official_run.log)")
    if (ctx.run_dir / "score.json").exists():
        try:
            from ..report.html import build_report
            out["report"] = str(build_report(ctx.run_dir))
        except Exception as e:  # noqa: BLE001
            out["report_error"] = f"{type(e).__name__}: {e}"
    return out


def body_cli_args(body: dict | None) -> list[str]:
    """`hgb run` flags for a body override."""
    out = []
    if body and body.get("preset") is not None:
        out += ["--body-preset", str(body["preset"])]
    for k in ("limits", "colliders", "contact", "selfcol"):
        if body and body.get(k) is not None:
            out += ["--body", f"{k}={body[k]}"]
    if body and body.get("hand"):
        out += ["--body-hand", str(body["hand"])]
    if body and body.get("pads") is not None:
        out += ["--pads", "on" if body["pads"] in (True, "on", "On", "true", "yes", 1) else "off"]
    return out


# ---- entry point -----------------------------------------------------------------------------------------------
def prepare_run(task_id: str, model: str = "claude-fable-5-1", out_root: str | Path = "results",
                budget_min: float = 90, max_subagents: int = 2, show_rubric: bool = False,
                run_id: str | None = None, runs_root: str | Path | None = None,
                build_scene: bool = True, body: dict | None = None, grasp_library: bool = False,
                skills: str = "off", max_parallel: int | None = None,
                skills_from: str | Path | None = None, background_subagents: bool = True) -> RunContext:
    """Make the run directories and the workspace. `body`: override task.yaml's `body:` (e.g. {"hand": "v2",
    "pads": "on"}) for the workspace and the official run. grasp_library: give the model the grasp primitives
    (hoigenbench.grasping, API.md section 9); off by default so runs stay comparable. skills: the skill library +
    skill harness exposure ("off" default, "v1": API.md section 10; implies the grasp primitives)."""
    if skills not in SKILLS_VERSIONS:
        raise ValueError(f"skills={skills!r}: one of {SKILLS_VERSIONS}")
    load_task(task_id)
    run_id = run_id or make_run_id(model)
    out_root = Path(out_root)
    if not out_root.is_absolute():
        out_root = REPO / out_root
    runs_root = Path(runs_root) if runs_root else RUNS_ROOT
    tmp_root = cli_temp_root().resolve()
    if runs_root.resolve() == tmp_root or tmp_root in runs_root.resolve().parents:
        raise ValueError(f"runs_root {runs_root} is inside the CLI temp root {tmp_root}, which every session is denied "
                         f"(it holds other sessions' scratchpads): put the workspaces elsewhere")
    ctx = RunContext(task_id=task_id, model=model, run_id=run_id, ws=runs_root / run_id / task_id / "workspace",
                     run_dir=out_root / run_id / task_id, budget_min=float(budget_min), max_subagents=int(max_subagents),
                     show_rubric=bool(show_rubric), body=dict(body) if body else None,
                     grasp_library=bool(grasp_library) or skills != "off", skills=str(skills),
                     max_parallel=int(max_parallel) if max_parallel else None,
                     skills_from=Path(skills_from).resolve() if skills_from else None,
                     background_subagents=bool(background_subagents))
    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    prepare_workspace(ctx, build_scene=build_scene)
    (ctx.run_dir / "prep.json").write_text(json.dumps(ctx.prep, indent=1, default=str))
    return ctx


def run_agent(task_id: str, model: str = "claude-fable-5-1", out_root: str | Path = "results", budget_min: float = 90,
              max_subagents: int = 2, show_rubric: bool = False, dry_run: bool = False, *, prompt: str | None = None,
              evaluate: bool = True, video: bool = True, max_turns: int = 1000, effort: str | None = None,
              max_cost_usd: float | None = DEFAULT_MAX_COST_USD, sandbox: bool = True, run_id: str | None = None,
              runs_root: str | Path | None = None, build_scene: bool = True, verbose: bool = True,
              body: dict | None = None, grasp_library: bool = False, skills: str = "off",
              max_parallel: int | None = None, skills_from: str | Path | None = None,
              background_subagents: bool = True) -> dict:
    """Prepare a workspace, let `model` attempt `task_id` through the Claude Agent SDK within `budget_min` minutes
    (at most `max_subagents` Opus/Fable subagents), then run the official evaluation and build the report.
    dry_run=True stops after building the workspace. `body` overrides task.yaml's `body:` (hand, pads) for the
    workspace and the official run. grasp_library=True gives the model the grasp primitives (hoigenbench.grasping,
    API.md section 9). skills="v1" offers the skill library and the skill harness (API.md section 10; default "off"
    keeps runs comparable with the earlier ones). Returns a summary dict (paths, cost, score)."""
    ctx = prepare_run(task_id, model, out_root, budget_min, max_subagents, show_rubric, run_id, runs_root,
                      build_scene, body, grasp_library, skills, max_parallel, skills_from, background_subagents)
    summary: dict[str, Any] = {"run_id": ctx.run_id, "workspace": str(ctx.ws), "run_dir": str(ctx.run_dir),
                               "prep": ctx.prep}
    if verbose:
        print(f"[harness] workspace {ctx.ws}\n[harness] run dir   {ctx.run_dir}")
        for k in ("body_option", "scene_error", "api_error", "venv_error", "body_doc", "body_doc_error", "self_check"):
            if k in ctx.prep:
                print(f"[harness] {k}: {str(ctx.prep[k])[:300]}")
    if dry_run:
        return summary
    meta = asyncio.run(run_session(ctx, prompt, max_turns=max_turns, effort=effort, max_cost_usd=max_cost_usd,
                                   sandbox=sandbox, verbose=verbose))
    summary.update({k: meta.get(k) for k in ("cost_usd", "wall_time_s", "num_turns", "subagents_launched",
                                             "interrupted", "error")})
    if evaluate:
        ev = official_evaluation(ctx, video=video)
        meta["evaluation"] = ev
        (ctx.run_dir / "agent_meta.json").write_text(json.dumps(meta, indent=1, default=str))
        summary.update(ev)
        if (ctx.run_dir / "score.json").exists() and "report_error" not in ev:
            # rebuild so the footer includes the evaluation metadata
            with contextlib.suppress(Exception):
                from ..report.html import build_report
                build_report(ctx.run_dir)
    if verbose:
        print(f"[harness] done: {json.dumps({k: summary.get(k) for k in ('cost_usd', 'wall_time_s', 'total', 'report', 'eval_error')}, default=str)}")
    return summary
