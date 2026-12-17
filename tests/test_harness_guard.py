"""The harness's PreToolUse/PostToolUse guard: path confinement, Bash screening, the subagent cap, time warnings."""
import asyncio
import time
from pathlib import Path

import pytest

from hoigenbench.agents.claude_code import REPO, SUBAGENT_MODELS, Guard


@pytest.fixture
def guard(tmp_path):
    ws = tmp_path / "runs" / "r1" / "drink_water" / "workspace"
    (ws / "scene").mkdir(parents=True)
    (ws / "policy.py").write_text("")
    ro = tmp_path / "site-packages"
    ro.mkdir()
    return Guard(ws, max_subagents=2, agent_models=SUBAGENT_MODELS, read_roots=[ro])


def call(g, tool, **ti):
    return asyncio.run(g.pre_tool_use({"tool_name": tool, "tool_input": ti, "session_id": "s",
                                       "transcript_path": "/x.jsonl"}, "id", None))


def denied(out) -> bool:
    return out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny"


def test_file_tools_confined(guard, tmp_path):
    ws = guard.ws
    assert not denied(call(guard, "Read", file_path=str(ws / "API.md")))
    assert not denied(call(guard, "Read", file_path="scene/cam_front.png"))
    assert not denied(call(guard, "Write", file_path="policy.py", content="x"))
    assert denied(call(guard, "Read", file_path=str(REPO / "tasks/drink_water/rubric.py")))
    assert denied(call(guard, "Read", file_path="../../../../../tasks/drink_water/task.yaml"))
    assert denied(call(guard, "Read", file_path="~/.claude/settings.json"))
    assert denied(call(guard, "Glob", pattern="/home/**/rubric.py"))
    assert denied(call(guard, "Glob", pattern="**/*.py", path=str(REPO)))
    assert not denied(call(guard, "Glob", pattern="**/*.py"))
    assert denied(call(guard, "Grep", pattern="rubric", path="/"))
    # read-only roots: read yes, write no
    ro = tmp_path / "site-packages" / "mujoco.py"
    assert not denied(call(guard, "Read", file_path=str(ro)))
    assert denied(call(guard, "Write", file_path=str(ro), content=""))
    assert denied(call(guard, "WebFetch", url="https://example.com"))
    assert len(guard.denials) == 8


def test_symlink_escape(guard):
    link = guard.ws / "escape"
    link.symlink_to(REPO / "tasks")
    assert denied(call(guard, "Read", file_path="escape/drink_water/task.yaml"))


@pytest.mark.parametrize("cmd,bad", [
    ("python tools/simulate.py --seconds 5", False),
    ("ls -la scene && cat API.md | head", False),
    ("python -c 'import numpy; print(1)' > /dev/null 2>&1", False),
    ("cat /usr/include/stdio.h", False),
    ("cat ../../../../../tasks/drink_water/rubric.py", True),
    ("ls ~", True),
    ("find / -name '*.py'", True),
    (f"cat {REPO}/docs/CONTRACT.md", True),
    ("grep -r threshold $HOME/Projects", True),
    ("cd .. && ls", False),                      # still inside runs/<id>/<task>: not $HOME? (see below)
    ("python -c \"open('x')\" # hoigenbench/rubric", True),
    (f"PYTHONPATH={Path.home()}/Projects python x.py", True),
    # code: a lone '/' is division (a Fable run had three such edits denied)
    ("python - <<'EOF'\nx = a / b\ny /= 2\nEOF", False),
    ("python - <<EOF\nr = (p - q) / np.linalg.norm(v)\nEOF\necho done", False),
    ("python -c \"print(1 / 3)\"", False),
    (f"python - <<'EOF'\nopen('{REPO}/tasks/drink_water/rubric.py')\nEOF", True),
    ("python - <<'EOF'\nx = 1 / 2\nEOF\nls ~", True),
    ("cat <<'EOF' > notes.txt\nsee ~/secret\nEOF", True),
    # a path built from a shell variable cannot be resolved by the guard; $HOME still is
    ("for d in sim_runs/sw4_*; do tail -3 $d/../../work/sw4.log; done", False),
    ("cat ${HOME}/notes", True),
])
def test_bash_screen(guard, cmd, bad):
    g = guard
    # in the test, the workspace lives under tmp (not $HOME), so '..' stays outside $HOME; in real runs it is under
    # $HOME and gets denied. Only check the HOME-independent expectations here.
    if cmd.startswith("cd .."):
        r = g.screen_bash(cmd)
        expect = g._resolve("..").is_relative_to(Path.home())
        assert (r is not None) == expect
        return
    assert (g.screen_bash(cmd) is not None) == bad, cmd


def test_subagent_cap_and_models(guard):
    g = guard
    assert denied(call(g, "Agent", subagent_type="general-purpose", prompt="hi", description="d"))
    assert denied(call(g, "Agent", subagent_type="opus-helper", model="haiku", prompt="hi"))
    assert denied(call(g, "Task", subagent_type="Explore", prompt="hi"))
    assert not denied(call(g, "Agent", subagent_type="opus-helper", prompt="hi", description="one"))
    assert not denied(call(g, "Agent", subagent_type="fable-helper", model="fable", prompt="hi"))
    out = call(g, "Agent", subagent_type="opus-helper", prompt="hi")
    assert denied(out) and "cap reached" in out["hookSpecificOutput"]["permissionDecisionReason"]
    assert g.n_launched == 2
    assert [s["allowed"] for s in g.subagents] == [False, False, False, True, True, False]


def test_parallel_launches_respect_cap(guard):
    async def many():
        return await asyncio.gather(*[guard.pre_tool_use(
            {"tool_name": "Agent", "tool_input": {"subagent_type": "opus-helper", "prompt": "x"}}, str(i), None)
            for i in range(5)])
    outs = asyncio.run(many())
    assert sum(not denied(o) for o in outs) == 2


def test_time_warnings(tmp_path):
    def ctx(g):
        return asyncio.run(g.post_tool_use({}, None, None))["hookSpecificOutput"]["additionalContext"]
    WARN = "is evaluated"
    g = Guard(tmp_path, 2, SUBAGENT_MODELS, deadline=time.time() + 100, budget_s=1000)
    out = ctx(g)
    assert "[harness clock]" in out and "15.0 of 17 min used" in out and "1.7 min left" in out and WARN in out
    out = ctx(g)
    assert "[harness clock]" in out and WARN not in out                # clock always, warning once per threshold
    g.deadline = time.time() + 90                                       # nothing new crossed
    assert WARN not in ctx(g)
    g2 = Guard(tmp_path, 2, SUBAGENT_MODELS, deadline=time.time() + 400, budget_s=1000)
    assert WARN in ctx(g2)                                              # 50% crossed
    g2.deadline = time.time() + 200                                     # then 25% and 10 min
    assert WARN in ctx(g2)
    assert WARN not in ctx(g2)
    g3 = Guard(tmp_path, 2, SUBAGENT_MODELS, deadline=time.time() + 900, budget_s=1000)
    assert WARN not in ctx(g3)                                          # early: clock only
    assert asyncio.run(Guard(tmp_path, 2, SUBAGENT_MODELS).post_tool_use({}, None, None)) == {}   # no deadline


def test_stop_nudged_once_with_time_left(tmp_path):
    g = Guard(tmp_path, 2, SUBAGENT_MODELS, deadline=time.time() + 3000, budget_s=5400)
    out = asyncio.run(g.stop({"stop_hook_active": False}, None, None))
    assert out["decision"] == "block" and "[harness clock]" in out["reason"]
    assert asyncio.run(g.stop({"stop_hook_active": True}, None, None)) == {}     # a second stop is final
    assert len(g.stop_nudges) == 1
    late = Guard(tmp_path, 2, SUBAGENT_MODELS, deadline=time.time() + 600, budget_s=5400)
    assert asyncio.run(late.stop({}, None, None)) == {}                          # under 15 min left: no nudge


def test_background_subagent_forced_foreground(guard):
    out = call(guard, "Agent", subagent_type="opus-helper", prompt="x", run_in_background=True)
    hs = out["hookSpecificOutput"]
    assert hs["permissionDecision"] == "allow" and hs["updatedInput"]["run_in_background"] is False
    assert guard.subagents[-1]["forced_foreground"]


def test_audit_policy(tmp_path):
    from hoigenbench.agents.claude_code import audit_policy
    ok = tmp_path / "ok.py"
    ok.write_text("import numpy as np\nimport mujoco\nfrom pathlib import Path\nclass Policy:\n    pass\n")
    assert audit_policy(ok) == []
    plan = tmp_path / "plan.py"      # the planning imports documented in API.md are not flagged
    plan.write_text("from hoigenbench.sim.env import physics_step, set_channels\nclass Policy:\n    pass\n")
    assert audit_policy(plan) == []
    plan.write_text("from hoigenbench.sim.env import Env, physics_step\n")
    assert audit_policy(plan) == ["line 1: import hoigenbench.sim.env"]
    bad = tmp_path / "bad.py"
    bad.write_text("import sys\nfrom hoigenbench.sim import runner\nimport subprocess\n"
                   "x = sys.modules['hoigenbench.log']\nopen('log.npz', 'wb')\nexec('1')\n")
    flags = audit_policy(bad)
    assert any("hoigenbench.sim" in f for f in flags) and any("subprocess" in f for f in flags)
    assert any(".modules" in f for f in flags) and any("open" in f for f in flags) and any("exec" in f for f in flags)
