"""Run a policy in a fresh Env and write the episode log (CONTRACT.md sections 6-7).

    log = run_policy(task, load_policy("path/to/policy.py" | "motion.npz" | "null"), out_dir, video=False)
    log = run_policy(task, policy, out_dir, keyframes=[2.0, 5.5], keyframe_cams=["cam_hands"])   # PNGs only
    log = run_policy(task, policy, out_dir, video=True, video_cams=["cam_front"], video_fps=15)

The loop: obs = env.reset() (frame 0); while the policy has time: a = policy.act(obs); None ends it; else
obs = env.step(a) (frame k+1, contacts averaged over that tick). `a` is an (nu,) target array or a dict
{"targets", "stiffness"?, "grip"?} (body v2 channels). Then the last action (targets and channels) is held for
settle_s. A policy exception (in __init__ or act) or an invalid action ends the policy phase and is recorded in meta
`error`; an unstable simulation ends the episode. The log is always written: log.npz, log_meta.json, constants.json
(+ video_<cam>.mp4, keyframe_<cam>_<t:.2f>.png).

Dev tools: `start=<snapshot.npz>` continues a run from a snapshot (Env.restore) instead of the initial state (the log
starts at that frame; frame numbers and t continue; `max_seconds` counts from there; the policy's info["start"] says
where); `save_at=[t, ...]` writes out_dir/state_<t:.2f>.npz at those times (Env.save_snapshot); `dev_args` becomes
info["dev_args"] (simulate.py --set). The official run uses none of them.

Rendering: `video=True` renders `video_cams` (default: every scene camera) at `video_fps` (default 30) during the run;
`keyframes` (times in s) renders only the frames nearest those times for `keyframe_cams` (default cam_hands and
cam_front), without any video; a time past the episode's end is rendered at the last frame.
"""
from __future__ import annotations

import importlib.util
import json
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..log import Log
from .env import ActionError, Env, SimulationError

VIDEO_FPS = 30
KEYFRAME_CAMS = ("cam_hands", "cam_front")
HAND_CAMS = ("hand_left", "hand_right")     # report.render.VIRTUAL_CAMS: close-ups that follow each hand


def load_policy(path_or_name: str | Path) -> Callable[[dict], Any]:
    """A policy factory `f(info) -> policy` from 'null', a policy.py (defines class Policy) or a motion.npz."""
    from ..agents.baselines import MotionPolicy, NullPolicy

    s = str(path_or_name)
    if s.lower() in ("null", "none", "nullpolicy"):
        return NullPolicy
    p = Path(s)
    if p.suffix == ".npz":
        return MotionPolicy.from_npz(p)
    if p.suffix == ".py":
        if not p.exists():
            raise FileNotFoundError(p)
        name = f"hgb_policy_{abs(hash(str(p.resolve())))}"
        spec = importlib.util.spec_from_file_location(name, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "Policy"):
            raise AttributeError(f"{p} defines no class Policy")
        return mod.Policy
    raise ValueError(f"unknown policy {s!r}: expected 'null', a .py file or a .npz file")


def _make(policy, info):
    if isinstance(policy, (str, Path)):
        return load_policy(policy)(info)
    if hasattr(policy, "act") and not isinstance(policy, type):
        return policy
    return policy(info)


class Recorder:
    """Collects frames into the arrays of hoigenbench.log."""

    def __init__(self, env: Env):
        self.env = env
        self.rows: dict[str, list] = {k: [] for k in ("t", "qpos", "root_pos", "root_quat", "link_pos", "link_quat",
                                                      "obj_pos", "obj_quat", "particles", "stiffness", "grip")}
        self.c: dict[str, list] = {k: [] for k in ("frame", "a", "b", "force", "point", "normal", "depth",
                                                   "depth_raw")}
        self.extra: dict[str, list] = {}

    def add(self, obs: dict) -> None:
        k = len(self.rows["t"])
        for key in self.rows:
            self.rows[key].append(obs[key])
        tc = self.env.last_contacts
        if len(tc):
            self.c["frame"].append(np.full(len(tc), k, np.int32))
            self.c["a"].append(tc.a)
            self.c["b"].append(tc.b)
            self.c["force"].append(tc.force)
            self.c["point"].append(tc.point)
            self.c["normal"].append(tc.normal)
            self.c["depth"].append(tc.depth)
            self.c["depth_raw"].append(tc.depth_raw)
        for key, v in (obs.get("extra") or {}).items():
            lst = self.extra.setdefault(key, [])
            while len(lst) < k:
                lst.append(None)
            lst.append(v)

    @property
    def n(self) -> int:
        return len(self.rows["t"])

    def arrays(self) -> dict[str, np.ndarray]:
        f32 = np.float32
        out: dict[str, np.ndarray] = {"t": np.asarray(self.rows["t"], np.float64)}
        for key in ("qpos", "root_pos", "root_quat", "link_pos", "link_quat", "obj_pos", "obj_quat", "stiffness",
                    "grip"):
            out[key] = np.asarray(np.stack(self.rows[key]), f32)
        if self.env.scene.particle_body.size:
            out["particles"] = np.asarray(np.stack(self.rows["particles"]), f32)
        cat = lambda k, dt, shape: (np.concatenate(self.c[k]).astype(dt) if self.c[k] else np.zeros(shape, dt))
        out["contact_frame"] = cat("frame", np.int32, (0,))
        out["contact_a"] = cat("a", np.int16, (0,))
        out["contact_b"] = cat("b", np.int16, (0,))
        out["contact_force"] = cat("force", f32, (0,))
        out["contact_point"] = cat("point", f32, (0, 3))
        out["contact_normal"] = cat("normal", f32, (0, 3))
        out["contact_depth"] = cat("depth", f32, (0,))
        raw = cat("depth_raw", f32, (0,))
        if not np.array_equal(raw, out["contact_depth"]):      # beyond an allowance somewhere (sim/contacts.py)
            out["contact_depth_raw"] = raw
        T = self.n
        for key, lst in self.extra.items():
            lst = lst + [None] * (T - len(lst))
            ref = next((v for v in lst if v is not None), None)
            if ref is None:
                continue
            ref = np.asarray(ref)
            fill = np.full(ref.shape, np.nan if np.issubdtype(ref.dtype, np.floating) else 0, dtype=ref.dtype)
            out[f"extra/{key}"] = np.stack([np.asarray(v, ref.dtype) if v is not None else fill for v in lst])
        return out


def _renderer(env: Env, size):
    try:
        from ..report.render import Renderer
    except Exception as e:  # the renderer may be unavailable
        return None, f"rendering skipped: {type(e).__name__}: {e}"
    try:
        return Renderer(env.model, size[0], size[1]), None
    except Exception as e:
        return None, f"rendering skipped: {type(e).__name__}: {e}"


def run_policy(task, policy, out_dir: str | Path, video: bool = False, max_seconds: float | None = None,
               overrides: dict | None = None, cameras=None, video_size=(640, 480), env: Env | None = None,
               keyframes: list[float] | None = None, keyframe_cams: list[str] | None = None,
               video_cams: list[str] | None = None, video_fps: float = VIDEO_FPS,
               start: str | Path | None = None, save_at: list[float] | None = None,
               dev_args: dict | None = None) -> Log:
    """Run `policy` (factory, class, instance, path or 'null') in a fresh Env for `task`; write and return the Log.

    video / video_cams / video_fps: mp4 per camera (`cameras` is the old name of `video_cams`). keyframes /
    keyframe_cams: PNGs of the frames nearest those times (s), out_dir/keyframe_<cam>_<t:.2f>.png."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wall0 = time.perf_counter()
    env = env or Env(task, overrides=overrides, workdir=out_dir)
    notes: list[str] = []
    env.info["dev_args"] = dict(dev_args or {})
    if start is not None:
        obs = env.restore(start)
        notes += list(getattr(env, "restore_notes", []))
        env.info["start"] = {"t": float(obs["t"]), "frame": int(obs["frame"]), "snapshot": str(start)}
    else:
        obs = env.reset()
        env.info["start"] = None
    start_frame = int(env.frame)
    start_t = float(env.data.time)
    rec = Recorder(env)
    rec.add(obs)
    error: str | None = None
    scene_cams = list(env.scene.constants.get("cameras", []))
    vcams = list(video_cams or cameras or scene_cams) if video else []
    kf_times = sorted(float(t) for t in (keyframes or []))
    kcams = [c for c in (keyframe_cams or KEYFRAME_CAMS) if c in scene_cams or c in HAND_CAMS] if kf_times else []
    renderer = None
    if vcams or kcams:
        renderer, msg = _renderer(env, video_size)
        if msg:
            notes.append(msg)
    writers = {}
    if renderer is not None and vcams:
        import imageio.v2 as imageio

        writers = {c: imageio.get_writer(out_dir / f"video_{c}.mp4", fps=float(video_fps), codec="libx264",
                                         quality=7, macro_block_size=8) for c in vcams}
    every = max(1, int(round(env.control_hz / float(video_fps))))
    kf_frames: dict[int, list[float]] = {}
    for t in kf_times:
        kf_frames.setdefault(max(start_frame, int(round(t * env.control_hz))), []).append(t)
    early = [t for t in kf_times if int(round(t * env.control_hz)) < start_frame]
    if early:
        notes.append(f"keyframes {early} are before the run's start (t = {obs['t']:.2f} s): rendered there")
    keyframe_files: list[str] = []
    snap_frames: dict[int, list[float]] = {}
    for t in sorted(float(x) for x in (save_at or [])):
        snap_frames.setdefault(max(start_frame, int(round(t * env.control_hz))), []).append(t)
    snapshot_files: list[str] = []

    def snapshot(frame: int):
        for t in snap_frames.pop(frame, []):
            p = env.save_snapshot(out_dir / f"state_{t:.2f}.npz", obs)
            snapshot_files.append(p.name)

    def keyframe_png(ts: list[float]):
        from ..report.render import save_png

        for cam in kcams:
            img = renderer.render(env.data, cam)
            for t in ts:
                p = out_dir / f"keyframe_{cam}_{t:.2f}.png"
                save_png(img, p)
                keyframe_files.append(p.name)

    def render(frame: int):
        if renderer is None:
            return
        if writers and frame % every == 0:
            for cam, w in writers.items():
                w.append_data(renderer.render(env.data, cam))
        if kcams and frame in kf_frames:
            keyframe_png(kf_frames.pop(frame))

    render(start_frame)
    snapshot(start_frame)
    n_policy = int(round(env.duration_s * env.control_hz)) - start_frame
    if max_seconds is not None:
        n_policy = min(n_policy, int(round(float(max_seconds) * env.control_hz)))
    n_policy = max(0, n_policy)
    n_settle = int(round(env.settle_s * env.control_hz))
    sim_wall = 0.0
    broken = False
    pol = None
    try:
        pol = _make(policy, env.info)
    except Exception:
        error = "policy init: " + traceback.format_exc(limit=6)
    policy_end = 0
    for _ in range(n_policy if pol is not None else 0):
        try:
            a = pol.act(obs)
        except Exception:
            error = f"policy act at frame {env.frame}: " + traceback.format_exc(limit=6)
            break
        if a is None:
            break
        try:
            t = time.perf_counter()
            obs = env.step(a)
            sim_wall += time.perf_counter() - t
        except ActionError as e:
            error = f"invalid action at frame {env.frame}: {e}"
            break
        except SimulationError as e:
            error = str(e)
            broken = True
            break
        rec.add(obs)
        render(env.frame)
        snapshot(env.frame)
    policy_end = env.frame
    if not broken:
        hold = {"targets": env.targets.copy(), "stiffness": env.stiffness.copy(), "grip": env.grip.copy()}
        for _ in range(n_settle):
            try:
                t = time.perf_counter()
                obs = env.step(hold)
                sim_wall += time.perf_counter() - t
            except SimulationError as e:
                error = (error + "\n" if error else "") + str(e)
                break
            rec.add(obs)
            render(env.frame)
            snapshot(env.frame)
    if snap_frames:
        notes.append(f"snapshots {sorted(t for ts in snap_frames.values() for t in ts)} not written: past the "
                     f"episode's end (t = {env.data.time:.2f} s)")
    if renderer is not None and kcams and kf_frames:          # times past the end: the last frame
        late = sorted(t for ts in kf_frames.values() for t in ts)
        notes.append(f"keyframes {late} are past the episode's end (t = {env.data.time:.2f} s): rendered there")
        keyframe_png(late)
    for w in writers.values():
        w.close()
    if renderer is not None:
        try:
            renderer.close()
        except Exception:
            pass
    wall = time.perf_counter() - wall0
    sim_t = float(env.data.time) - start_t                  # simulated in this call (a resumed run starts at start_t)
    sc = env.scene
    meta = {
        "task": sc.task_id,
        "control_hz": env.control_hz,
        "sim_dt": env.dt,
        "joint_names": list(sc.joint_names),
        "joint_ranges": sc.joint_ranges.tolist(),
        "link_names": list(sc.link_names),
        "link_parents": list(sc.link_parents),
        "object_names": list(sc.object_names),
        "entity_names": list(sc.entities),
        "particle_entity": sc.particle_entity,
        "policy_end_frame": int(policy_end),
        "n_frames": rec.n,
        "wall_time_s": round(wall, 3),
        "realtime_factor": round(sim_t / wall, 3) if wall > 0 else None,
        "physics_realtime_factor": round(sim_t / sim_wall, 3) if sim_wall > 0 else None,
        "subject": sc.constants["subject"],
        "error": error,
        "policy": str(policy) if isinstance(policy, (str, Path)) else getattr(policy, "__name__", type(policy).__name__),
        "notes": notes,
        # body v2
        "stiffness_groups": list(env.info["stiffness_groups"]["names"]),
        "grip_channels": list(env.info["grip_channels"]["names"]),
        "actuator_names": list(sc.actuator_names),
        "actuators": [dict(a) for a in sc.actuator_meta],
        "body": dict(env.info["body"]),
        "keyframes": keyframe_files,
        # dev tools (frames above are the episode's: log row i is frame start_frame + i)
        "start_frame": start_frame,
        "start": env.info.get("start"),
        "dev_args": env.info.get("dev_args") or {},
        "snapshots": snapshot_files,
        "no_water": any(bool((o.get("params") or {}).get("fill_as_mass"))
                        for o in (sc.spec.get("scene") or {}).get("objects") or []),
        "assist": env.info.get("assist"),          # assisted manipulation (None = the real physics)
    }
    log = Log(rec.arrays(), meta, sc.constants)
    log.save(out_dir)
    return log
