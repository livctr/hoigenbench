"""Workspace preparation (dry run): files, vendored package without the rubric, thin venv, settings, the rendered
API.md (body v1 and v2) and its code examples, run verbatim on real scenes."""
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pytest

from hoigenbench.agents.claude_code import (REPO, WS_TEMPLATE, _settings, _data_root, body_cli_args, prepare_run,
                                            render_api, run_agent)
from hoigenbench.sim.body import BODY_JOINTS, load_body
from hoigenbench.tasks import load_task

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.drink_water_v1 import smplx_available, task_v1  # noqa: E402  (drink_water task version 1: c000, body v2)

V2 = {"hand": "v2", "pads": "on"}
API = (WS_TEMPLATE / "API.md").read_text()


def api_block(tag: str, text: str = API) -> str:
    return re.search(rf"```python {tag}\n(.*?)```", text, re.S).group(1)


SMPLX_DIR = "lib/hoigenbench/assets/people/smplx/v1_1/neutral"       # drink_water task version 2's generated subject


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    if not smplx_available():
        pytest.skip("drink_water (task version 2) runs the SMPL-X neutral body: no SMPL-X install")
    root = tmp_path_factory.mktemp("harness")
    return prepare_run("drink_water", out_root=root / "results", runs_root=root / "runs", run_id="t1",
                       budget_min=42, max_subagents=2, build_scene=False, body=V2)


def test_layout(ctx):
    ws = ctx.ws
    for f in ("TASK.md", "API.md", "policy.py", "tools/simulate.py", "tools/scene_info.py", "tools/hgb_summary.py",
              "scene/constants.json", "scene/body.md", "lib/hoigenbench/log.py", "lib/hoigenbench/tasks.py",
              "lib/hoigenbench/sim/hand.py", "lib/hoigenbench/sim/pads.py",
              f"{SMPLX_DIR}/body.xml", f"{SMPLX_DIR}/subject.json",
              "lib/hoigenbench/assets/skin/smplx_v1_1_neutral.npz",
              "lib/hoigenbench/assets/skin/smplx_v1_1_neutral_topology.npz",
              "lib/hoigenbench/assets/skin/smplx_v1_1_neutral_hand_rig_right.npz",
              "lib/tasks/drink_water/task.yaml", "lib/tasks/drink_water/text.md", ".venv/bin/python"):
        assert (ws / f).exists(), f
    # the task's subject only; never the user's SMPL-X model files (not redistributable)
    assert [p.relative_to(ws / "lib/hoigenbench/assets/people")
            for p in (ws / "lib/hoigenbench/assets/people").glob("*/*/*")] == [Path("smplx/v1_1/neutral")]
    assert not (ws / "lib/hoigenbench/assets/smplx").exists()
    assert not [p for p in ws.rglob("SMPLX_*.npz")]
    assert (ctx.run_dir / "prep.json").exists()
    assert ctx.prep["body_option"] == V2 and "api_error" not in ctx.prep


def test_workspace_runs_the_generated_subject(ctx):
    """drink_water (task version 2) in the workspace: the generated SMPL-X body loads from the vendored files alone
    (no model files: smplx_body uses existing outputs of its generator version) with body v3's capsule colliders."""
    code = ("from hoigenbench.sim.body import load_body, resolve_body\n"
            "import yaml\n"
            "y = yaml.safe_load(open('lib/tasks/drink_water/task.yaml'))\n"
            "b = resolve_body(y['body'])\n"
            "opts = {k: b[k] for k in ('colliders', 'contact', 'selfcol')}\n"
            "body = load_body(y['subject'], hand=b['hand'], pads=b['pads'], limits=b['limits'], options=opts)\n"
            "print(round(body.mass_kg, 1), body.options['colliders'], len(body.actuator_names))")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "HGB_SMPLX_DIR": str(ctx.ws / "no_models")}
    r = subprocess.run([str(ctx.ws / ".venv/bin/python"), "-c", code], capture_output=True, text=True, cwd=ctx.ws,
                       timeout=300, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    mass, coll, nu = r.stdout.split()
    import yaml
    y = yaml.safe_load((ctx.ws / "lib/tasks/drink_water/task.yaml").read_text())
    from hoigenbench.sim.body import resolve_body
    b = resolve_body(y["body"])
    here = load_body(y["subject"], hand=b["hand"], pads=b["pads"], limits=b["limits"],
                     options={k: b[k] for k in ("colliders", "contact", "selfcol")})
    assert float(mass) == round(here.mass_kg, 1) and coll == "capsule" and int(nu) == len(here.actuator_names)


def test_no_rubric_in_workspace(ctx):
    ws = ctx.ws
    assert not (ws / "lib/hoigenbench/rubric").exists()
    assert not (ws / "lib/tasks/drink_water/rubric.py").exists()
    assert not (ws / "lib/tasks/drink_water/source").exists()
    assert not (ws / "lib/hoigenbench/agents/claude_code.py").exists()
    assert not (ws / "RUBRIC.md").exists()
    hits = [p for p in ws.rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".yaml", ".json")
            and "hmg_rubric" in p.read_text(errors="ignore")]
    assert not hits, hits
    assert "rubric_visible=False" in ctx.prep["self_check"]
    assert str(ws / "lib/hoigenbench") in ctx.prep["self_check"]


def test_body_override_reaches_workspace_and_official_run(ctx):
    import yaml
    y = yaml.safe_load((ctx.ws / "lib/tasks/drink_water/task.yaml").read_text())
    # the task's body (preset v3, resolved key by key: the model's own sims run the official run's physics)
    assert y["body"] == {"hand": "v2", "pads": "on", "limits": "v3", "colliders": "capsule", "contact": "v3",
                         "selfcol": "v3", "dynamics": "v3"}
    assert y["subject"] == {"set": "smplx", "version": "v1_1", "id": "neutral"}
    assert ctx.prep.get("body_limits") == "v3"
    assert "rubric" not in y and "sources" not in y
    assert body_cli_args(ctx.body) == ["--body-hand", "v2", "--pads", "on"]
    assert body_cli_args(None) == []


def test_workspace_python_isolated(ctx):
    py = ctx.ws / ".venv/bin/python"
    code = "import hoigenbench, mujoco, numpy, scipy; import importlib.util as u; print(hoigenbench.__file__)"
    r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, cwd=ctx.ws, timeout=60,
                       env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home())})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().startswith(str(ctx.ws))
    r = subprocess.run([str(py), "-c", "import hoigenbench.rubric"], capture_output=True, text=True, cwd=ctx.ws,
                       timeout=60, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode != 0


def test_task_md(ctx):
    t = (ctx.ws / "TASK.md").read_text()
    task = load_task("drink_water")
    assert task.text.strip()[:200] in t
    assert "42 minutes" in t and "at most 2 subagents" in t
    assert "opus-helper" in t and "fable-helper" in t
    assert "stiffness" in t and "grip effort" in t and "API.md" in t
    assert "${" not in t


def test_body_md_fallback_v2(ctx):
    """build_scene=False: the provisional table from the body alone, with the v2 tendon actuators."""
    b = (ctx.ws / "scene/body.md").read_text()
    assert ctx.prep["body_doc"] == "fallback"
    assert b.count("\n| `") >= 88 + 16                       # actuators + tendon-coupled joints
    for s in ("R_elbow_flex", "L_wrist_dev", "R_index_curl", "tendon: pip + 0.4 dip", "closes at", "R_hand",
              "R_index |", "Tendon-coupled joints", "R_index_dip_flex", "Soft pads", "RightHandIndex4_pad",
              "Provisional"):
        assert s in b, s
    assert "RightForeArm_z" not in b
    row = next(ln for ln in b.splitlines() if ln.startswith("| `R_index_curl`"))
    assert "HandIndex4:" in row and "(not in the model)" not in row


@pytest.mark.parametrize("hand,pads", [("v1", "off"), ("v2", "on")])
def test_api_rendered(hand, pads):
    """The workspace's API.md: only this hand's sections, generated tables naming every actuator, no stale names."""
    body = load_body(None, hand=hand, pads=pads)
    t = render_api(API, body)
    assert "<!--" not in t and "{{" not in t
    assert f"hand **{hand}**, soft pads **{pads}**" in t
    assert "RightForeArm_z" not in t and "gimbal" not in t.lower()
    for a in body.actuators:                                 # right side and midline, written S_ for sided names
        if a.name.startswith(("L_", "Left")):
            continue
        n = "S" + a.name[1:] if a.name.startswith("R_") else a.name.replace("Right", "{Side}", 1)
        assert f"`{n}`" in t, n
    for stem_, jds in BODY_JOINTS.items():                   # body joint ranges come from the code
        for jd in jds:
            n = f"S_{jd.suffix}" if stem_ not in ("Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head") \
                else f"{stem_}_{jd.suffix}"
            row = next(ln for ln in t.splitlines() if ln.startswith(f"| `{n}` |"))
            assert f"| {jd.range[0]:.0f} .. {jd.range[1]:.0f} |" in row, row
    assert ("### 4.3 The hand (v2)" in t) == (hand == "v2")
    assert ("### 4.3 The hand (v1)" in t) == (hand == "v1")
    assert ("**Soft pads.**" in t) == (pads == "on")
    assert "fk-ik-example" in t and "planning-example" in t


def test_settings_deny(ctx):
    rules = _settings(ctx)["permissions"]["deny"]
    joined = "\n".join(rules)
    assert f"Read(/{REPO / 'tasks'}/**)" in rules
    assert f"Read(/{REPO / 'hoigenbench'}/**)" in rules
    assert f"Read(/{Path.home() / '.claude'}/**)" in rules
    assert f"Read(/{REPO}/**)" not in rules
    assert str(ctx.ws) not in joined
    if str(ctx.data_root).startswith(str(ctx.ws)):     # body data vendored -> its source denied too
        denied = [Path(r[len("Read(/"):-len("/**)")]) for r in rules if r.startswith("Read(")]
        assert any(_data_root().is_relative_to(d) for d in denied)


def test_show_rubric(tmp_path):
    c = run_agent("drink_water", dry_run=True, show_rubric=True, out_root=tmp_path / "res",
                  runs_root=tmp_path / "runs", run_id="t2", build_scene=False, verbose=False)
    ws = Path(c["workspace"])
    assert (ws / "lib/hoigenbench/rubric").exists() and (ws / "RUBRIC.md").exists()
    assert "RUBRIC.md" in (ws / "TASK.md").read_text()


@pytest.fixture(scope="module", params=[("v1", "off"), ("v2", "on")], ids=["v1", "v2"])
def body_scene(request, tmp_path_factory):
    """A real scene (no objects, for speed) of each body, saved with its keyframe like info["scene_xml_path"]."""
    from hoigenbench.sim.env import with_keyframe
    from hoigenbench.sim.scene import build_scene
    hand, pads = request.param
    sc = build_scene(task_v1(), overrides={"body": {"hand": hand, "pads": pads},      # c000 (v1 hand: no capsules)
                                           "scene": {"objects": []}})
    q, v, c = sc.initial_state()
    xml = tmp_path_factory.mktemp(f"api_{hand}") / "scene.xml"
    xml.write_text(with_keyframe(sc.xml, q, v, c))
    info = {"scene_xml_path": str(xml), "actuator_names": list(sc.actuator_names),
            "actuator_ranges": sc.ctrlrange.copy(), "init_targets": c.copy()}
    obs = {"mj_qpos": q.copy(), "mj_qvel": v.copy(), "extra": {}}
    return sc, info, obs


def test_api_ik_example(body_scene):
    """The Kinematics class and its usage snippet in API.md run as written and solve a reach with the R_ arm."""
    sc, info, obs = body_scene
    ns = {"info": info, "obs": obs, "np": np}
    exec(compile(api_block("fk-ik-example"), "API.md", "exec"), ns)
    exec(compile(api_block("fk-ik-usage"), "API.md", "exec"), ns)
    assert ns["err"] < 2e-3
    assert ns["q_goal"].shape == (sc.model.nu,)
    kin = ns["Kinematics"](info["scene_xml_path"], info["actuator_names"])
    kin.sync(obs["mj_qpos"])
    d = mujoco.MjData(sc.model)
    d.qpos[:] = obs["mj_qpos"]
    mujoco.mj_fwdPosition(sc.model, d)
    assert np.allclose(kin.targets(), d.actuator_length, atol=1e-9)       # joint angles and tendon lengths
    p, _ = kin.body_pose("RightHand")                                         # orientation: three points on the hand
    offs = np.array([[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0]])
    R = kin.d.xmat[kin.m.body("RightHand").id].reshape(3, 3)
    assert kin.solve_ik("RightHand", p + [0.0, 0.12, 0.12] + offs @ R.T, ns["right_arm"], offset=offs) < 2e-3


def test_api_planning_example(body_scene):
    """The Rollout class in API.md holds an action dict with physics_step + set_channels; the body stays seated."""
    sc, info, obs = body_scene
    ns = {}
    exec(compile(api_block("planning-example"), "API.md", "exec"), ns)
    ro = ns["Rollout"](info["scene_xml_path"])
    d = ro.run(obs, {"targets": info["init_targets"], "stiffness": np.full(6, 1.2), "grip": np.full(10, 0.4)}, 0.2)
    r = sc.root_qadr
    assert abs(d.qpos[r + 2] - obs["mj_qpos"][r + 2]) < 0.005
    assert np.isfinite(d.qpos).all()
    i = info["actuator_names"].index("R_elbow_flex")
    assert np.isclose(ro.m.actuator_gainprm[i, 0], 1.2 * sc.kp[i])            # stiffness reached the copy
