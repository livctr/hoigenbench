"""hoigenbench.viz: every scenario steps headless on drink_water's body without error, a replay bundle round-trips, the
`hgb view` CLI parses and runs headless, and the replay page follows the artifact page contract. drink_water's subject
is the SMPL-X neutral body (task version 2), whose files the user installs: without them these tests run on the
vendored SOMA-X subject clinicians/v2/c000 instead (`SUBJECT`), as `hgb view` itself falls back."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from hoigenbench.viz import SCENARIO_NAMES, parse_body_args
from hoigenbench.viz.scenarios import SCENARIOS, build_setup
from hoigenbench.viz.world import World, run_headless

VIEWER = Path(__file__).resolve().parents[1] / "hoigenbench" / "viz" / "viewer" / "index.html"


def _subject() -> dict:
    """SMPL-X neutral if it can be built here (model files, or generated outputs), else clinicians/v2/c000."""
    from hoigenbench.sim import smplx_body
    from hoigenbench.viz import FALLBACK_SUBJECT, VIEW_SUBJECT
    try:
        smplx_body.ensure(dict(VIEW_SUBJECT))
        return dict(VIEW_SUBJECT)
    except FileNotFoundError:
        return dict(FALLBACK_SUBJECT)


SUBJECT = _subject()
SUBJECT_ARG = "/".join(SUBJECT[k] for k in ("set", "version", "id"))
ALLOWED_SCRIPT_HOSTS = ("https://cdn.jsdelivr.net/npm/", "https://cdnjs.cloudflare.com/", "https://unpkg.com/")


@pytest.fixture(scope="module")
def world():
    return World(subject=SUBJECT)      # drink_water's body (task.yaml: preset v3)


def test_registry_matches_cli_names():
    assert tuple(SCENARIOS) == SCENARIO_NAMES
    for s in SCENARIOS.values():
        assert s.accurate and s.title and s.demonstrates
        assert {"pen_hand", "pen_body", "limit_excess"} <= set(s.thresholds)


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_scenario_runs_headless(world, name):
    setup = build_setup(world, name)
    assert setup.duration > 1.0 and not setup.plan.missing, setup.plan.missing
    lines = []
    worst = run_headless(world, setup, seconds=1.5, name=name, hud=lines.append)
    assert np.isfinite(world.data.qpos).all()
    assert len(lines) >= 1 and name in lines[0]
    m = world.metrics()
    for k in ("pen_checked", "pen_excl_growth", "limit_excess", "ncon", "ncon_self"):
        assert k in m and np.isfinite(m[k])
    assert worst["t"] == pytest.approx(1.5, abs=0.02)
    assert worst["limit_excess"] < 10.0 and worst["pen_checked"] < 20.0     # nothing blew up


def test_props_placed_and_parked(world):
    world.start(build_setup(world, "cylinder_hold"))
    assert world.active_props == {"cyl", "shelf"}
    assert world.model.geom_contype[world.g_cyl] == 1 and world.data.xpos[world.b_cyl][2] > 0.5
    world.start(build_setup(world, "fist"))
    assert world.active_props == set()
    assert world.model.geom_contype[world.g_cyl] == 0 and world.data.qpos[world.cyl_qadr + 2] < 0


def test_replay_bundle_roundtrip(world, tmp_path):
    from hoigenbench.viz.replay import load_bundle, record, update_index, write_bundle
    meta, frames = record(world, "fist", seconds=1.0, log=None)
    size = write_bundle(tmp_path / "v2" / "fist", meta, frames)
    assert size < 10e6
    m, f = load_bundle(tmp_path / "v2" / "fist")
    T, B = m["n_frames"], len(m["bodies"])
    assert T == 31 and m["fps"] == 30.0                                 # frame 0 + 1 s at 30 fps
    assert f.dtype == np.float32 and f.size == m["frames"]["n_floats"]
    blk = m["frames"]["blocks"]
    assert blk["poses"]["shape"] == [T, B, 7] and blk["poses"]["offset"] == 0
    poses = f[: T * B * 7].reshape(T, B, 7)
    assert np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1.0, atol=1e-4)
    ci = f[blk["contact_index"]["offset"]: blk["contact_index"]["offset"] + T + 1]
    assert ci[0] == 0 and np.all(np.diff(ci) >= 0) and ci[-1] == blk["contacts"]["count"]
    pi = f[blk["pen_index"]["offset"]: blk["pen_index"]["offset"] + T + 1]
    assert pi[-1] == blk["pen"]["count"]
    end = blk["pen"]["offset"] + blk["pen"]["count"] * blk["pen"]["stride"]
    assert end == f.size
    C = f[blk["contacts"]["offset"]: blk["contacts"]["offset"] + blk["contacts"]["count"] * 10].reshape(-1, 10)
    G = len(m["geoms"])
    assert len(C) and np.all(C[:, 8:10] < G) and np.all(C[:, 8:10] >= -1)
    for g in m["geoms"]:
        assert -1 <= g["b"] < B and len(g["q"]) == 4
        if g["t"] == "mesh":
            mesh = m["meshes"][g["m"]]
            assert len(mesh["v"]) % 3 == 0 and max(mesh["f"]) < len(mesh["v"]) // 3
    tr = m["traces"]
    assert len(tr["t"]) == T and len(tr["pen_checked"]) == T and all(len(j["deg"]) == T for j in tr["joints"])
    assert set(m["summary"]) >= {"pen_checked", "pen_hand", "pen_body", "limit_excess"}
    assert set(m["status"]) >= {"pen_hand", "pen_body"}
    json.dumps(m)
    idx = update_index(tmp_path, "v2", [{"name": "fist", "path": "v2/fist"}], m["body"])
    assert json.loads(idx.read_text())["variants"]["v2"]["scenarios"]["fist"]["path"] == "v2/fist"


def test_body_args():
    assert parse_body_args(["colliders=capsule,contact=v3", "limits=v3"]) == \
        {"colliders": "capsule", "contact": "v3", "limits": "v3"}
    assert parse_body_args(None, "v3")["selfcol"] == "v3"
    with pytest.raises(ValueError):
        parse_body_args(["bogus=1"])


def test_cli_view(capsys):
    from hoigenbench.cli import main
    with pytest.raises(SystemExit) as e:
        main(["view", "--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "ctrl + right-drag" in out and "cylinder_hold" in out and "--headless" in out
    main(["view", "--headless", "--scenario", "seated_settle", "--seconds", "0.5"])     # default: SMPL-X, preset v3
    out = capsys.readouterr().out
    assert "seated_settle" in out and "worst per scenario" in out
    assert "colliders=capsule" in out and ("subject: smplx/v1_1/neutral" in out or "falls back" in out
                                           or "subject: clinicians/v2/c000" in out)


def test_live_viewer_api_available():
    import mujoco
    import mujoco.viewer
    assert callable(mujoco.viewer.launch_passive)
    assert hasattr(mujoco.viewer.Handle, "set_texts") and hasattr(mujoco.viewer.Handle, "lock")
    assert hasattr(mujoco.mjtVisFlag, "mjVIS_CONTACTFORCE") and hasattr(mujoco.mjtGridPos, "mjGRID_TOPLEFT")


def test_viewer_page_contract():
    html = VIEWER.read_text(encoding="utf-8")
    low = html.lower()
    assert "<!doctype" not in low
    for tag in ("html", "head", "body"):
        assert not re.search(rf"</?{tag}[\s>]", low), tag
    head = html[:8192]
    assert re.search(r"<title>[^<]{3,40}</title>", head)
    assert html.lstrip().startswith("<title>")
    assert '<meta name="claude:viewport-fit-sides" content="cover">' in head
    assert "max(16px, env(safe-area-inset-left, 0px))" in html and "max(16px, env(safe-area-inset-right, 0px))" in html
    srcs = re.findall(r"<script[^>]*\bsrc=\"([^\"]+)\"", html)
    imap = re.search(r'<script type="importmap">(.*?)</script>', html, re.S)
    urls = srcs + (list(json.loads(imap.group(1))["imports"].values()) if imap else [])
    urls += re.findall(r"""from\s+["'](https?://[^"']+)["']""", html)
    assert urls, "the page loads three.js"
    for u in urls:
        assert u.startswith(ALLOWED_SCRIPT_HOSTS), u
        assert re.search(r"@\d+\.\d+\.\d+/|/\d+\.\d+\.\d+/", u), f"not version-pinned: {u}"
    for href in re.findall(r"<link[^>]*rel=\"stylesheet\"[^>]*href=\"([^\"]+)\"", html):
        assert href.startswith("https://fonts.googleapis.com/"), href
    assert not re.search(r"\b(alert|confirm|prompt)\s*\(", html)
    assert '@media (prefers-color-scheme: dark)' in html and ':root[data-theme="dark"]' in html
    assert ':root:not([data-theme="light"])' in html and "prefers-reduced-motion" in html
    assert re.search(r"body\s*\{[^}]*background:\s*var\(--", html)
    assert "data/index.json" in html and all(ord(c) < 128 for c in html)    # ASCII: no charset surprises


def test_live_loop_with_a_stand_in_viewer(monkeypatch, capsys):
    """The live loop (pacing, key queue, scenario switching, HUD, overlay) against a stand-in for
    mujoco.viewer.launch_passive that presses keys and closes after 1.5 s; no window is opened."""
    import argparse
    import contextlib

    import mujoco
    import mujoco.viewer

    from hoigenbench.viz import live
    keys = {5: live.KEY_RIGHT, 12: live.KEY_SPACE, 16: live.KEY_SPACE, 20: ord("6"), 26: live.KEY_UP, 30: ord("V"),
            34: live.KEY_BACKSPACE, 40: live.KEY_LEFT}
    seen = {"texts": 0, "syncs": 0, "lookat": []}

    class Stand:
        def __init__(self, m, d, key_callback):
            self.opt, self.cam, self.cb, self.k = mujoco.MjvOption(), mujoco.MjvCamera(), key_callback, 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def is_running(self):
            self.k += 1
            if self.k in keys:
                self.cb(keys[self.k])
            seen["lookat"].append(self.cam.lookat.copy())
            return self.k < 90

        def lock(self):
            return contextlib.nullcontext()

        def sync(self, state_only=False):
            seen["syncs"] += 1

        def set_texts(self, texts):
            seen["texts"] += 1

    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda m, d, key_callback=None, **kw: Stand(m, d, key_callback))
    a = argparse.Namespace(scenario="fist", body=None, preset=None, table=False, speed=3.0, loop=False, headless=False,
                           seconds=None, all=False, subject=SUBJECT_ARG)
    assert live.live(a) == 0
    out = capsys.readouterr().out
    assert "=== 2. fist" in out and "=== 3. thumb_across" in out and "=== 6. cylinder_hold" in out
    assert out.count("=== 6. cylinder_hold") == 2 and "=== 5. arms_crossed" in out   # backspace, then left arrow
    assert "t=" in out and "contacts" in out
    assert seen["syncs"] >= 85 and seen["texts"] > 5


PARTICLE_XML = """<mujoco><option timestep="0.002"/><worldbody>
  <geom name="floor" type="plane" size="2 2 0.1"/>
  <body name="cup" pos="0 0 0.3" euler="0 0 0.7"><freejoint/><geom type="box" size="0.04 0.04 0.005" mass="0.1"/></body>
  {parts}
</worldbody></mujoco>"""


def _particle_traj(n=12, steps=60):
    import mujoco
    parts = "".join(f'<body name="water_p{i:03d}" pos="{0.01 * (i % 4) - 0.015} {0.01 * (i // 4) - 0.01} 0.32">'
                    f'<freejoint/><geom type="sphere" size="0.0035" mass="0.0001"/></body>' for i in range(n))
    xml = PARTICLE_XML.format(parts=parts)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    traj = {"time": [], "qpos": [], "qvel": [], "ctrl": []}
    for _ in range(steps):
        mujoco.mj_step(m, d)
        for k, v in (("time", d.time), ("qpos", d.qpos.copy()), ("qvel", d.qvel.copy()), ("ctrl", d.ctrl.copy())):
            traj[k].append(v)
    return xml, m, {k: np.array(v) for k, v in traj.items()}


def test_record_trajectory_particles(tmp_path):
    """Record-from-trajectory: forward dynamics per frame, particles stored as int16 in the cup frame (0.1 mm)."""
    import mujoco
    from hoigenbench.viz.replay import load_particles, record_trajectory, save_run
    xml, m, traj = _particle_traj()
    spilled = np.linspace(0, 3, len(traj["time"]))
    b = record_trajectory(m, traj, "cup_test", "Cup test", frame_body="cup", group="Cup of water",
                          metrics={"spilled": spilled}, thresholds={"spilled": (0, 2, "final")},
                          labels={"spilled": ["Particles out of the cup", ""]},
                          table=[{"label": "contacts per segment", "value": "thumb 2", "unit": ""}], log=None)
    meta = b["meta"]
    assert meta["group"] == "Cup of water" and meta["status"]["spilled"] == "fail"
    assert meta["particles"]["count"] == 12 and meta["particles"]["frame_body"] == "cup"
    assert "cup" in meta["bodies"] and not any(n.startswith("water_p") for n in meta["bodies"])
    d = save_run(b, tmp_path / "v2_noslip_on")
    P = load_particles(d, meta)
    T = meta["n_frames"]
    assert P.shape == (T, 12, 3) and len(meta["traces"]["extra"]["spilled"]) == T
    # decode the last frame and compare with the true particle centres in the cup frame
    dd = mujoco.MjData(m)
    i = int(np.searchsorted(traj["time"] - traj["time"][0], meta["traces"]["t"][-1] - 1e-9))
    dd.qpos[:] = traj["qpos"][i]
    mujoco.mj_kinematics(m, dd)
    cup = m.body("cup").id
    true = (dd.xpos[[m.body(f"water_p{k:03d}").id for k in range(12)]] - dd.xpos[cup]) @ dd.xmat[cup].reshape(3, 3)
    assert np.abs(P[-1] - true).max() <= 0.5e-4 + 1e-7
    idx = json.loads((tmp_path / "index.json").read_text())
    assert idx["variants"]["v2_noslip_on"]["scenarios"]["cup_test"]["group"] == "Cup of water"


def test_replay_cli_from_traj_npz(tmp_path):
    from hoigenbench.viz.replay import main
    xml, m, traj = _particle_traj(n=6, steps=40)
    meta = {"title": "Cup from file", "group": "Cup of water", "frame_body": "cup"}
    np.savez(tmp_path / "traj.npz", **traj, metric_cup_slip_mm=np.zeros(len(traj["time"])), scene_xml=np.array(xml),
             meta_json=np.array(json.dumps(meta)))
    assert main(["--traj", str(tmp_path / "traj.npz"), "--name", "cup_file", "--out", str(tmp_path / "data" / "v3")]) == 0
    b = json.loads((tmp_path / "data" / "v3" / "cup_file" / "bundle.json").read_text())
    assert b["title"] == "Cup from file" and b["particles"]["count"] == 6 and "cup_slip_mm" in b["traces"]["extra"]
    assert (tmp_path / "data" / "v3" / "cup_file" / "particles.bin").exists()


def test_record_env_closed_loop(tmp_path):
    """A closed-loop policy through the benchmark's Env (bare seated scene); metrics become traces."""
    from hoigenbench.sim.env import Env
    from hoigenbench.tasks import load_task
    from hoigenbench.viz.replay import record_env, save_run
    env = Env(load_task("drink_water"), overrides={"scene": {"objects": []}, "subject": SUBJECT})
    calls = []

    def policy(t, model, data, obs):
        calls.append(t)
        return {"targets": obs["targets"], "grip": np.ones(10)}

    b = record_env(env, policy, 0.5, "null_hold", "Null hold", group="Runs",
                   metrics=lambda t, m, d, o: {"pelvis_z_mm": float(o["root_pos"][2] * 1000)}, contact_object=["chair"],
                   log=None)
    meta = b["meta"]
    assert meta["error"] is None and meta["n_frames"] == 16 and len(calls) == 30
    assert "pelvis_z_mm" in meta["traces"]["extra"] and "particles" not in meta
    assert any(k.startswith("seg_") for k in meta["traces"]["extra"])          # body parts on the chair
    save_run(b, tmp_path / "v2")


@pytest.mark.skipif(SUBJECT.get("set") != "smplx", reason="SMPL-X model files / generated subject not available")
def test_smplx_bundles_are_primitives_only(world, tmp_path):
    """SMPL-X's licence: no mesh derived from it in a bundle. Body v3 (capsules) has no human mesh to begin with; on
    body v2 (convex hulls of the skin) the recorder redacts every human mesh (hoigenbench.viz.replay)."""
    from hoigenbench.viz.replay import check_no_mesh, record, write_bundle
    meta, frames = record(world, "fist", seconds=0.2, log=None)
    assert meta["subject"]["set"] == "smplx" and meta["primitives_only"] and meta["licence"]
    assert not any(g["t"] == "mesh" for g in meta["geoms"] if g["g"] in ("body", "hand", "pad"))
    w2 = World(body=parse_body_args(None, "v2"), subject=SUBJECT)
    meta2, frames2 = record(w2, "fist", seconds=0.1, log=None)
    assert meta2["dropped_human_meshes"] > 20 and all(g["t"] != "mesh" for g in meta2["geoms"]
                                                      if g["g"] in ("body", "hand", "pad"))
    write_bundle(tmp_path / "smplx_v2" / "fist", meta2, frames2)
    assert check_no_mesh(tmp_path) == []
