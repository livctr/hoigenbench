"""Exact checkpoints and resumes for any policy. DEV ONLY, opt-in; official evidence = a run from t = 0.

    python reference/run_ref.py <slug> <plan.py> <out> --snapshot-at 30 45              # continuous run + checkpoints
    python reference/run_ref.py <slug> <plan.py> <out2> --resume-from <out>/ckpt/ckpt_45.00.json
    python tools/resume_check.py <out> <out2>                                            # log.npz / score.json, bitwise

Why the plain Env snapshot (`run_policy(start=...)`) was not exact: the policy restarted at the snapshot with a fresh
state (plan-time IK on the private model, armplan, lanes, servo integrators, warm starts all rebuilt from the snapshot's
obs instead of t = 0's), so near-tie choices flipped (IK 0.1-0.4 mm apart). Here nothing of the policy is
serialized; it is REPLAYED: a checkpointing run records, for every frame up to the last checkpoint time, the obs the
policy saw (pickled before act), the tick's contacts and the action; a resume builds the policy exactly as the original
run did (info["start"] stays None), feeds it the recorded obs of frames 0..k-1 without any physics (its actions are
compared with the recorded ones), then continues live from the Env snapshot of frame k (Env.restore). The policy's
whole state (private mjData, caches, RNG streams, logs) is therefore the original run's, for any deterministic
policy. Cost: the policy's own compute for 0..k (typically 30-45 % of a run's wall time), no physics.

Plan edits: the replay is checked frame by frame. An edit that changes no action before t gives the same chain as a
full run with that edit (replay_exact true, the dev case: tune a late stage, resume). An edit that changes an earlier
action is reported (first_mismatch: frame, t, max |diff|) and the resume is then only approximate.

Files in the checkpoint directory: ckpt_stream.pkl (pickle stream: header, then one (obs bytes, TickContacts,
(targets, stiffness, grip)) per frame), ckpt_<t:.2f>.npz (Env.save_snapshot of frame k, before its step) and
ckpt_<t:.2f>.json (frame, t, plan md5, dev args). The resumed run's log is stitched to cover the whole episode (frames
0..k-1 from the stream, k.. live), so its log.npz and score.json equal the original run's when nothing changed.

Sim-source guard: Env.scene_hash includes the hash of ALL hoigenbench/sim sources, so after any sim/ edit Env.restore
would take its mapped, approximate path (also with HGB_SNAPSHOT_ALLOW_SOURCE_CHANGE=1: measured env_obs_mismatch, changed
scores). A checkpoint records the per-file sim source hashes and the md5 of the reset model (MJB). On a source change the
resume is allowed only if every changed file is under sim/objects/, none of them defines one of this scene's hooks, and
the compiled model is byte-identical; then the Env's scene / base hashes are aligned with the snapshot's so that
Env.restore takes its exact path (info["source_guard"]). Otherwise the resume is refused with the reason.

Env-side fix applied on resume (sim/ is not edited, so the simulator's source hash, snapshots and init caches stay
valid): stance.Balance.set_state recomputes the functional base of support (`box`) from the restored feet instead of
keeping the one computed at reset; the original run keeps reset's box for the whole episode. Resuming() puts reset's
box back (stance_fbos / stance_margin / the lost-stance check then match bit for bit).
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

CKPT_VERSION = 1
CKPT_STREAM = "ckpt_stream.pkl"


def _make(policy, info):
    from .sim.runner import _make as make
    return make(policy, info)


def _name(policy) -> str:
    return str(policy) if isinstance(policy, (str, Path)) else getattr(policy, "__name__", type(policy).__name__)


def norm_action(a):
    """(targets, stiffness, grip) as float64 copies (None: absent), for a bitwise comparison of two actions."""
    f = lambda v: None if v is None else np.array(v, np.float64).reshape(-1)
    if isinstance(a, dict):
        return f(a.get("targets")), f(a.get("stiffness")), f(a.get("grip"))
    return f(a), None, None


def action_diff(a, b) -> float | None:
    """None if two normalized actions are bit-identical, else the max |difference| (inf: shape or presence differs)."""
    worst, same = 0.0, True
    for x, y in zip(a, b):
        if x is None or y is None:
            if (x is None) != (y is None):
                same, worst = False, float("inf")
        elif x.shape != y.shape:
            same, worst = False, float("inf")
        elif x.tobytes() != y.tobytes():
            same, worst = False, max(worst, float(np.max(np.abs(x - y))) if x.size else 0.0)
    return None if same else worst


def obs_diff(a: dict, b: dict) -> list[str]:
    """obs keys whose values differ (arrays bitwise; extra per entry; contacts not compared)."""
    bad = []
    for k in sorted(set(a) | set(b)):
        if k == "contacts":
            continue
        x, y = a.get(k), b.get(k)
        if k == "extra":
            bad += [f"extra/{e}" for e in obs_diff(dict(x or {}), dict(y or {}))]
            continue
        try:
            x, y = np.asarray(x), np.asarray(y)
            if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
                bad.append(k)
        except Exception:
            bad.append(k)
    return bad


SIM_DIR = Path(__file__).resolve().parent / "sim"


def sim_files() -> dict:
    """{path relative to hoigenbench/sim: sha1} of every simulator source file (what Env's source hash covers)."""
    return {str(f.relative_to(SIM_DIR)): hashlib.sha1(f.read_bytes()).hexdigest()[:16] for f in sorted(SIM_DIR.rglob("*.py"))}


def model_md5(model) -> str:
    """md5 of the compiled model (MuJoCo binary MJB) as it is after env.reset()."""
    import mujoco
    buf = np.zeros(mujoco.mj_sizeModel(model), np.uint8)
    mujoco.mj_saveModel(model, None, buf)
    return hashlib.md5(buf.tobytes()).hexdigest()


# Arrays the body's actuation rewrites every physics step (dynamic torque caps). A cold init cache settles ON
# scene.model and leaves them at the last settle step; a warm cache leaves the compile-time values: the same scene
# then hashes two ways (found 2026-12-10). They carry no compiled-model content, so the guard masks them.
_DYNAMIC_ARRAYS = ("actuator_forcerange", "jnt_actfrcrange")


def model_md5_nocap(model) -> str:
    """model_md5 with the per-step dynamic cap arrays zeroed (restored afterwards): equal for cold- and warm-cache Envs."""
    saved = {}
    for name in _DYNAMIC_ARRAYS:
        a = getattr(model, name, None)
        if a is not None:
            saved[name] = np.array(a, copy=True)
            a[...] = 0.0
    try:
        return model_md5(model)
    finally:
        for name, v in saved.items():
            getattr(model, name)[...] = v


def snapshot_meta(npz) -> dict:
    z = np.load(npz, allow_pickle=False)
    return json.loads(str(z["meta"]))


def source_guard(ck: dict, env, snap_meta: dict) -> tuple[bool, str, dict]:
    """(ok, reason, detail) for resuming checkpoint `ck` (taken under other sim sources) in `env` (after reset)."""
    from .sim.env import _source_hash
    detail = {"ckpt_source": str(snap_meta.get("source_hash"))[:10], "now_source": _source_hash()[:10]}
    old = ck.get("sim_files")
    if not old or not ck.get("model_md5"):
        return False, "the checkpoint predates the sim-source guard (no per-file record): re-make it", detail
    now = sim_files()
    changed = sorted(k for k in set(old) | set(now) if old.get(k) != now.get(k))
    detail["changed"] = changed
    core = [k for k in changed if not k.startswith("objects/")]
    if core:
        return False, f"simulator files outside sim/objects changed: {core}", detail
    hook_files = set()
    for h in getattr(env, "hooks", []) or []:
        mod = sys.modules.get(type(h).__module__)
        f = getattr(mod, "__file__", None)
        if f and Path(f).resolve().is_relative_to(SIM_DIR):
            hook_files.add(str(Path(f).resolve().relative_to(SIM_DIR)))
    bad = sorted(hook_files & set(changed))
    if bad:
        return False, f"changed sim/objects files define this scene's hooks: {bad}", detail
    md = model_md5(env.model)
    if md != ck["model_md5"]:
        # 2026-12-10: a cold vs warm init cache differs only in the dynamic cap arrays: compare without them when the
        # checkpoint recorded that hash (checkpoints made before 12-10 21:00 did not, and keep the strict check).
        nc = ck.get("model_md5_nocap")
        if not nc or model_md5_nocap(env.model) != nc:
            return False, f"the compiled model differs (MJB md5 {ck['model_md5'][:10]} -> {md[:10]}): the edit reaches this scene", detail
    return True, "only sim/objects files outside this scene changed; compiled model identical", detail


def read_ckpt(path: str | Path) -> dict:
    p = Path(path)
    if p.suffix == ".npz":
        p = p.with_suffix(".json")
    meta = json.loads(p.read_text())
    if meta.get("version") != CKPT_VERSION:
        raise ValueError(f"{p}: checkpoint format {meta.get('version')}, expected {CKPT_VERSION}")
    meta["_dir"], meta["_path"] = str(p.parent), str(p)
    return meta


def stream_records(ck: dict, n: int | None = None):
    """Yield the recorded (obs bytes, TickContacts, normalized action) of frames 0, 1, ... (n records, default: up to and
    including the checkpoint's frame)."""
    n = int(ck["n_records"]) if n is None else n
    with open(Path(ck["_dir"]) / ck["stream"], "rb") as f:
        head = pickle.load(f)
        if head.get("task") != ck["task"]:
            raise ValueError(f"checkpoint stream is from task {head.get('task')!r}, expected {ck['task']!r}")
        for _ in range(n):
            yield pickle.load(f)


class Recording:
    """Policy factory for run_policy that records the checkpoint stream and writes checkpoints at `times` (s).

    rec = Recording(load_policy(plan), env, ckpt_dir, [30, 45], meta={"plan": ...}); run_policy(task, rec, out, env=env)
    """

    def __init__(self, inner, env, ckpt_dir: str | Path, times, meta: dict | None = None):
        self.inner, self.env, self.dir = inner, env, Path(ckpt_dir)
        self.__name__ = _name(inner)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.frames: dict[int, list[float]] = {}
        for t in sorted(float(x) for x in times):
            self.frames.setdefault(int(round(t * env.control_hz)), []).append(t)
        self.last = max(self.frames) if self.frames else -1
        self.meta = dict(meta or {})
        self.f = open(self.dir / CKPT_STREAM, "wb")
        pickle.dump({"version": CKPT_VERSION, "task": env.scene.task_id}, self.f, 5)
        self.n = 0
        self.written: list[str] = []
        self.min_frame = 0                       # a resumed run: no Env snapshot before its start
        self.guard = {"sim_files": sim_files(), "model_md5": model_md5(env.model),   # the reset model (the sim-source guard)
                      "model_md5_nocap": model_md5_nocap(env.model)}               # cold / warm cache agnostic

    def __call__(self, info):
        return _Wrapped(self, _make(self.inner, info))

    def want(self, frame: int) -> bool:
        return self.f is not None and frame <= self.last

    def add(self, frame: int, ob: bytes, tc, a, obs: dict | None) -> None:
        """Record frame `frame`; at a checkpoint frame (obs given: the live Env is at this frame) write the Env snapshot
        and the checkpoint's json."""
        if self.f is None:
            return
        if frame != self.n:
            raise RuntimeError(f"checkpoint stream: frame {frame} recorded after {self.n} frames")
        pickle.dump((ob, tc, norm_action(a)), self.f, 5)
        self.n += 1
        for t in self.frames.pop(frame, []):
            if frame < self.min_frame or obs is None:
                continue
            self.f.flush()
            name = f"ckpt_{t:.2f}"
            self.env.save_snapshot(self.dir / f"{name}.npz", obs)
            meta = {"version": CKPT_VERSION, "task": self.env.scene.task_id, "t": float(obs["t"]), "frame": int(frame),
                    "t_asked": t, "env_snapshot": f"{name}.npz", "stream": CKPT_STREAM, "n_records": frame + 1,
                    "policy": self.__name__, "dev_args": dict(self.env.info.get("dev_args") or {}), **self.guard,
                    **self.meta}
            (self.dir / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str))
            self.written.append(name)
        if frame >= self.last:
            self.close()

    def close(self) -> None:
        if self.f is not None:
            self.f.close()
            self.f = None


class _Wrapped:
    """The policy run_policy steps: records each frame, then calls the real policy."""

    def __init__(self, rec: Recording, pol):
        self.rec, self.pol = rec, pol

    def act(self, obs):
        fr = int(obs["frame"])
        ob = pickle.dumps(obs, 5) if self.rec.want(fr) else None
        a = self.pol.act(obs)
        if ob is not None and a is not None:
            self.rec.add(fr, ob, self.rec.env.last_contacts, a, obs)
        return a


class Resuming:
    """Policy factory for run_policy(start=<the checkpoint's Env snapshot>): replays the policy to frame k, then live.

    rs = Resuming(load_policy(plan), env, "D/ckpt_45.00.json")       # env: reset already (run_ref's path)
    log = run_policy(task, rs, out, env=env, start=rs.env_snapshot, max_seconds=...)
    log = rs.stitch(log, out)                                       # whole-episode log.npz; then evaluate_run(out)
    rs.info: replay_exact (no action before t changed), first_mismatch, live_check (frame k's action = recorded),
    env_obs_mismatch (restored obs vs recorded, should be []), replay_wall_s.
    """

    def __init__(self, inner, env, ckpt: str | Path, record: Recording | None = None):
        self.inner, self.env = inner, env
        self.__name__ = _name(inner)
        self.ck = read_ckpt(ckpt)
        if self.ck["task"] != env.scene.task_id:
            raise ValueError(f"{ckpt} is from task {self.ck['task']!r}, this run is {env.scene.task_id!r}")
        self.k = int(self.ck["frame"])
        self.env_snapshot = str(Path(self.ck["_dir"]) / self.ck["env_snapshot"])
        bal = getattr(env, "balance", None)       # reset's functional base (see the module docstring)
        self._box = None if bal is None or getattr(bal, "box", None) is None else np.array(bal.box, float)
        self.record = record
        if record is not None:
            record.min_frame = self.k
        self.info: dict = {"from": str(ckpt), "frame": self.k, "t": float(self.ck["t"])}
        self._hashes = None
        from .sim.env import _source_hash
        sm = snapshot_meta(self.env_snapshot)
        if sm.get("source_hash") != _source_hash():
            ok, why, det = source_guard(self.ck, env, sm)
            self.info["source_guard"] = {"ok": ok, "why": why, **det}
            if not ok:
                raise RuntimeError(f"exact resume refused: {ckpt} was taken under other simulator sources and {why}. "
                                   f"Re-make the checkpoint (HGB_SNAPSHOT_ALLOW_SOURCE_CHANGE=1 only gives Env's approximate "
                                   f"mapped restore).")
            self._hashes = (env.scene_hash, env.base_hash)          # Env.restore then takes its exact path
            env.scene_hash, env.base_hash = sm["scene_hash"], sm["base_hash"]

    def __call__(self, info):
        env = self.env
        if self._hashes is not None:              # the snapshot is restored: the Env's own hashes back
            env.scene_hash, env.base_hash = self._hashes
            self._hashes = None
        info["start"] = None                      # the original run's info (run_policy set it for the snapshot start)
        if self._box is not None and getattr(env, "balance", None) is not None:
            env.balance.box = self._box.copy()
        pol = _make(self.inner, info)
        w0 = time.perf_counter()
        first, n_diff, worst = None, 0, 0.0
        obs_k = tc_k = a_k = None
        for i, (ob, tc, a_rec) in enumerate(stream_records(self.ck)):
            o = pickle.loads(ob)
            if i == self.k:
                obs_k, tc_k, a_k = o, tc, a_rec
                break
            a = pol.act(o)
            if a is None:
                raise RuntimeError(f"exact resume: the policy ended at frame {i} (t = {o['t']:.3f} s), before the "
                                   f"checkpoint's frame {self.k}: the plan changed before t")
            if self.record is not None and self.record.want(i):
                self.record.add(i, ob, tc, a, None)
            d = action_diff(norm_action(a), a_rec)
            if d is not None:
                n_diff, worst = n_diff + 1, max(worst, d)
                if first is None:
                    first = {"frame": i, "t": float(o["t"]), "max_diff": d}
        if obs_k is None:
            raise RuntimeError(f"exact resume: {self.ck['_path']}: the stream ends before frame {self.k}")
        self.info.update({"replay_wall_s": round(time.perf_counter() - w0, 2), "replay_exact": first is None,
                          "first_mismatch": first, "n_mismatch_frames": n_diff, "max_action_diff": worst,
                          "live_check": None})
        return _Live(self, pol, obs_k, tc_k, a_k)

    def stitch(self, log, out_dir: str | Path | None = None):
        """The whole episode's Log: frames 0..k from the stream (as the original run recorded them), k+1.. from `log`
        (the resumed run's, which starts at frame k). Saved to out_dir when given."""
        from .log import Log
        from .sim.contacts import TickContacts
        from .sim.runner import Recorder

        A, meta = log.arrays, dict(log.meta)
        shim = _Shim(self.env.scene)
        rec = Recorder(shim)
        for ob, tc, _ in stream_records(self.ck):
            shim.last_contacts = tc
            rec.add(pickle.loads(ob))
        n = len(A["t"])
        cf = A["contact_frame"]
        raw = A.get("contact_depth_raw", A["contact_depth"])
        extra = {k[6:]: A[k] for k in A if k.startswith("extra/")}
        keys = [k for k in rec.rows if k != "particles"]
        part = A.get("particles")
        for j in range(1, n):
            o = {k: A[k][j] for k in keys}
            o["particles"] = part[j] if part is not None else np.zeros((0, 3))
            o["extra"] = {k: v[j] for k, v in extra.items()}
            s = cf == j
            shim.last_contacts = TickContacts(A["contact_a"][s], A["contact_b"][s], A["contact_force"][s],
                                              A["contact_point"][s], A["contact_normal"][s], A["contact_depth"][s],
                                              raw[s])
            rec.add(o)
        meta.update({"n_frames": rec.n, "start_frame": 0, "resume": dict(self.info),
                     "notes": list(meta.get("notes") or []) + [
                         f"exact resume from {self.ck['_path']} (frame {self.k}): frames 0..{self.k} from its stream"]})
        out = Log(rec.arrays(), meta, log.constants)
        if out_dir is not None:
            out.save(out_dir)
        return out


class _Shim:
    def __init__(self, scene):
        self.scene, self.last_contacts = scene, None


class _Live:
    """After the replay: frame k gets the recorded obs (the original run's), then the policy runs live."""

    def __init__(self, rs: Resuming, pol, obs_k, tc_k, a_k):
        self.rs, self.pol = rs, pol
        self.obs_k, self.tc_k, self.a_k = obs_k, tc_k, a_k

    def act(self, obs):
        rs, fr = self.rs, int(obs["frame"])
        tc = rs.env.last_contacts
        if fr == rs.k and self.obs_k is not None:
            rs.info["env_obs_mismatch"] = obs_diff(obs, self.obs_k)
            obs, tc, self.obs_k = self.obs_k, self.tc_k, None
        rec = rs.record
        ob = pickle.dumps(obs, 5) if rec is not None and rec.want(fr) else None
        a = self.pol.act(obs)
        if fr == rs.k and a is not None:
            d = action_diff(norm_action(a), self.a_k)
            rs.info["live_check"] = d is None
            if d is not None:
                rs.info["live_check_diff"] = d
        if ob is not None and a is not None:
            rec.add(fr, ob, tc, a, obs)
        return a


def plan_meta(plan: str | Path, start=None) -> dict:
    p = Path(plan)
    return {"plan": str(p.resolve()), "plan_md5": hashlib.md5(p.read_bytes()).hexdigest()[:8], "start": start}
