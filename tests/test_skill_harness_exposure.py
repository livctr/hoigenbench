"""The skill library offered to the model under test, versioned (claude_code skills="off" | "v1"):
with "off" nothing of the library, the harness, the validation rigs or the ADL plans reaches the workspace (as in
every earlier run); with "v1" the workspace gets the sanitized library, the harness (without its bundled specs), API.md
section 10, tools/skilltest.py, and the official run is pinned to a frozen copy of exactly that code."""
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import pytest

from hoigenbench.agents.claude_code import (FROZEN_BOOT, SKILLS_FORBIDDEN, WS_TEMPLATE, audit_policy, prepare_run,
                                            sanitized_source)

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.drink_water_v1 import smplx_available  # noqa: E402

API = (WS_TEMPLATE / "API.md").read_text()


def _need_smplx():
    if not smplx_available():
        pytest.skip("drink_water runs the SMPL-X neutral body: no SMPL-X install")


@pytest.fixture(scope="module")
def ctx_off(tmp_path_factory):
    _need_smplx()
    root = tmp_path_factory.mktemp("skills_off")
    return prepare_run("drink_water", out_root=root / "results", runs_root=root / "runs", run_id="s0", build_scene=False)


@pytest.fixture(scope="module")
def ctx_v1(tmp_path_factory):
    _need_smplx()
    root = tmp_path_factory.mktemp("skills_v1")
    return prepare_run("drink_water", out_root=root / "results", runs_root=root / "runs", run_id="s1", build_scene=False,
                       skills="v1")


def _ws_python(ctx, code: str, timeout: int = 300):
    env = {k: v for k, v in os.environ.items() if k not in ("HGB_GRASP_IMPL", "PYTHONPATH")}
    env["HGB_WORKSPACE"] = str(ctx.ws)
    return subprocess.run([str(ctx.ws / ".venv/bin/python"), "-c", code], capture_output=True, text=True,
                          timeout=timeout, cwd=ctx.ws, env=env)


def test_off_is_what_earlier_runs_had(ctx_off):
    lib = ctx_off.ws / "lib" / "hoigenbench"
    for d in ("skills", "harness", "validation", "agents/adl", "agents/reference", "rubric"):
        assert not (lib / d).exists(), d
    assert not (ctx_off.ws / "tools" / "skilltest.py").exists()
    assert not (ctx_off.ws / "tools" / "skilltest_example.yaml").exists()
    api, task = (ctx_off.ws / "API.md").read_text(), (ctx_off.ws / "TASK.md").read_text()
    assert "## 10." not in api and "hoigenbench.skills" not in api and "<!-- if" not in api
    assert "skill library" not in task.lower() and "${" not in task
    assert ctx_off.prep["skills"] == {"version": "off"} and not (ctx_off.run_dir / "skills_lib").exists()
    assert not ctx_off.grasp_library


def test_v1_workspace(ctx_v1):
    ws, lib = ctx_v1.ws, ctx_v1.ws / "lib" / "hoigenbench"
    assert ctx_v1.grasp_library and (lib / "grasping.py").exists()           # the skills use the grasp primitives
    names = {p.name for p in (lib / "skills").glob("*.py")}
    assert {"reach.py", "grasp.py", "transport.py", "pinch.py", "twist.py", "pour.py", "executor.py", "events.py",
            "hand.py", "kin.py", "scene.py", "motion.py", "grip.py", "context.py", "__init__.py"} <= names
    assert "audit.py" not in names
    assert (lib / "validation" / "grasp_wrap.py").exists() and list((lib / "validation" / "data").glob("wrap_plan_*.json"))
    assert {p.name for p in (lib / "validation").glob("*.py")} == {"__init__.py", "grasp_wrap.py"}
    assert (lib / "harness" / "policy.py").exists() and (lib / "harness" / "__main__.py").exists()
    assert not (lib / "harness" / "specs").exists() and not (lib / "harness" / "repro.py").exists()
    assert not (lib / "agents" / "adl").exists() and not (lib / "agents" / "reference").exists()
    for f in list((lib / "skills").glob("*.py")) + [lib / "validation" / "grasp_wrap.py"]:
        t = f.read_text()
        assert not [w for w in SKILLS_FORBIDDEN if w in t], f
        assert not [ln for ln in t.splitlines() if ln.lstrip().startswith("#")], f          # comments stripped
    assert (ws / "tools" / "skilltest.py").exists() and (ws / "tools" / "skilltest_example.yaml").exists()
    api = (ws / "API.md").read_text()
    assert "## 10. Skill library and skill test harness" in api and "<!-- if" not in api and "<!-- endif" not in api
    assert "## 9. Grasp primitives" in api
    assert "skill library" in (ws / "TASK.md").read_text().lower()
    sk = ctx_v1.prep["skills"]
    assert sk["version"] == "v1" and len(sk["sha"]) == 12
    frozen = Path(sk["frozen"])
    assert frozen == ctx_v1.run_dir / "skills_lib"
    for d in ("skills", "harness", "validation"):
        for f in (lib / d).rglob("*.py"):
            assert (frozen / d / f.relative_to(lib / d)).read_text() == f.read_text(), f


def test_v1_imports_resolve_inside_the_workspace(ctx_v1):
    code = ("import hoigenbench.skills.reach as r, hoigenbench.skills.executor as e, hoigenbench.harness.policy as p, "
            "hoigenbench.validation.grasp_wrap as g, importlib.util as u\n"
            "print(r.__file__); print(p.__file__); print(g.__file__)\n"
            "print('audit', u.find_spec('hoigenbench.skills.audit') is not None)\n"
            "print('rubric', u.find_spec('hoigenbench.rubric') is not None)\n"
            "print('adl', u.find_spec('hoigenbench.agents.adl') is not None)\n"
            "from hoigenbench.harness.spec import load_spec\n"
            "s = load_spec('tools/skilltest_example.yaml'); print('spec', s.name, s.task)\n")
    r = _ws_python(ctx_v1, code)
    assert r.returncode == 0, r.stderr[-3000:]
    out = r.stdout.splitlines()
    assert all(line.startswith(str(ctx_v1.ws)) for line in out[:3]), out
    assert "audit False" in out and "rubric False" in out and "adl False" in out
    assert "spec example_wrap_lift drink_water" in out


def test_sanitizer_keeps_the_code():
    src = '"""doc rubric"""\n# drink_water\nimport math\n\n\ndef f(x):\n    """the rubric"""\n    return math.sqrt(x)  # hmg\n'
    out = sanitized_source(src)
    assert "rubric" not in out and "drink_water" not in out and "hmg" not in out
    ns = {}
    exec(out, ns)
    assert ns["f"](9.0) == 3.0
    with pytest.raises(ValueError):
        sanitized_source("x = 'see results/adl'\n")


def test_audit_policy_skills_imports(tmp_path):
    p = tmp_path / "policy.py"
    p.write_text("from hoigenbench.harness.policy import PlanPolicy\nfrom hoigenbench.skills.reach import Reach\n"
                 "import hoigenbench.skills.executor as E\nfrom hoigenbench import grasping\n"
                 "from hoigenbench.sim import env\n")
    off = audit_policy(p)
    assert any("hoigenbench.skills" in f for f in off) and any("hoigenbench.harness" in f for f in off)
    v1 = audit_policy(p, skills="v1")
    assert not any("skills" in f or "harness" in f for f in v1) and any("hoigenbench.sim" in f for f in v1)


def test_frozen_boot_loads_the_frozen_copy(ctx_v1, tmp_path):
    """The official run's bootstrap puts the frozen library over the repo's hoigenbench.skills / harness / validation."""
    frozen = ctx_v1.run_dir / "skills_lib"
    marker = frozen / "skills" / "_frozen_marker.py"
    marker.write_text("FROZEN = True\n")
    try:
        pre = FROZEN_BOOT.format(root=str(frozen), argv=["list"]).split("from hoigenbench.cli import main")[0]
        code = pre + ("import hoigenbench.skills.reach as r, hoigenbench.skills._frozen_marker as m, "
                      "hoigenbench.harness.policy as p\nprint(r.__file__); print(p.__file__); print(m.FROZEN)\n")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr[-3000:]
        lines = r.stdout.splitlines()
        assert lines[0].startswith(str(frozen)) and lines[1].startswith(str(frozen)) and lines[2] == "True"
        full = subprocess.run([sys.executable, "-c", FROZEN_BOOT.format(root=str(frozen), argv=["list"])],
                              capture_output=True, text=True, timeout=300)
        assert full.returncode == 0 and "drink_water" in full.stdout, full.stderr[-2000:]
    finally:
        marker.unlink()


def test_api_skills_example_builds_and_acts(ctx_v1):
    """API.md section 10's example policy, verbatim, in the workspace interpreter on the real scene (no water): the
    plan builds on the first act() and returns valid actions for 30 ticks."""
    block = re.search(r"```python skills-policy-example\n(.*?)```", API, re.S).group(1)
    (ctx_v1.ws / "work").mkdir(exist_ok=True)
    (ctx_v1.ws / "work" / "skills_example.py").write_text(block)
    code = ("import sys, numpy as np; sys.path.insert(0, 'work')\n"
            "from hoigenbench.sim.env import Env, no_water_overrides\n"
            "from hoigenbench.tasks import load_task\n"
            "import skills_example as X\n"
            "task = load_task('drink_water'); env = Env(task, overrides=no_water_overrides(task), workdir='work/env')\n"
            "obs = env.reset(); pol = X.Policy(env.info)\n"
            "for _ in range(30):\n"
            "    a = pol.act(obs); assert a is not None and np.isfinite(a['targets']).all(); obs = env.step(a)\n"
            "print('steps', [s.name for s in pol.ex.plan.steps]); print('reach', pol.ex.state['reach'].status)\n")
    r = _ws_python(ctx_v1, code, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "steps ['reach', 'grasp', 'hold', 'lift', 'place', 'release', 'home']" in r.stdout
    assert "reach active" in r.stdout
