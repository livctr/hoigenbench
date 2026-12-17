"""The simulation environment a policy drives (CONTRACT.md section 6).

    env = Env(task)            # builds the scene (or Env(task, scene=scene)); env.info is the policy's info dict
    obs = env.reset()          # the settled initial state, frame 0
    obs = env.step(targets)    # (nu,) PD targets, held for one control tick (1/control_hz s)
    obs = env.step({"targets": (nu,), "stiffness": (6,), "grip": (10,)})   # body v2 channels (both optional)

Physics: MuJoCo CPU, implicitfast, elliptic cones, sim_dt from task.yaml. One control tick = round-robin 8 or 9 steps
of 2 ms at 60 Hz, so frame k is at t = k / control_hz to within one step. Each physics step is `physics_step`:
hooks' before_step, the dynamic fingertip pads' friction / torsion / patch from qpos (contact v3, pads.PadRuntime),
mj_step1, cancel the links' gravity compensation on the free root (see body.py), the torque caps' angle and velocity
scaling (body.Actuation.apply), limits v3's passive torques, mj_step2, hooks' after_step, contact accumulation.

Planning copies. A model loaded from `info["scene_xml_path"]` carries everything (actuation metadata in
<custom>, keyframe "init"). Step it with `physics_step(model, data)` (never a bare mj_step: gravcomp would lift the
body off the chair and the caps would not depend on angle and speed), and set the channels on it with
`set_channels(model, stiffness, grip)` (the same values the policy returns; defaults 1.0).

Snapshots (dev tools): `env.save_snapshot(path, obs)` after a step writes everything needed to continue that run
bit for bit (MuJoCo's integration state incl. the solver warm start, the hooks' state and the model fields they change,
the Env's own state, the frame's obs and contacts); `obs = env.restore(path)` instead of `env.reset()` continues from
it. A snapshot from the same scene with/without water (no_water_overrides) is restored approximately (particles
dropped, or re-inserted into a sealed bottle); one from another scene or simulator version is refused.

Channels (CONTRACT.md section 10.5): stiffness per group (body.STIFFNESS_GROUPS, s in [0.2, 1.5]: kp * s,
kv * sqrt(s)); grip effort per finger (body.GRIP_CHANNELS, e in [0, 1]: the finger's flexion caps * max(e, 0.05)).
An ndarray action, or a dict without "stiffness"/"grip", sets them to their defaults (1.0).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .body import (GRIP_CHANNELS, GRIP_MIN, GRIP_RANGE, STIFFNESS_GROUPS, STIFFNESS_RANGE, actuation,
                   cancel_root_gravcomp, root_dofs)
from .contacts import ContactAggregator, TickContacts
from .joint_limits import passive as passive_limits
from .pads import pad_runtime
from .scene import Scene, build_scene, merged_spec
from .servo import feedforward

EPISODE_DEFAULTS = {"duration_s": 120.0, "settle_s": 1.0, "control_hz": 60, "sim_dt": 0.002}


class SimulationError(RuntimeError):
    """The simulation became unstable (NaN / bad acceleration)."""


class StanceLost(SimulationError):
    """Standing body (body option stance: standing): the person would have stepped or fell (hoigenbench.sim.stance:
    the extrapolated centre of mass left the functional base of support, a foot left the floor, or the body fell). It
    ends the episode like a simulation error; obs["extra"]["stance_lost"] and the message say which and when."""


class ActionError(ValueError):
    """The policy returned an invalid action."""


class SnapshotError(ValueError):
    """A snapshot that cannot be restored into this Env (another task, scene or simulator version)."""


SNAPSHOT_VERSION = 1
_STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION       # qpos, qvel, act, history, warm start, ctrl, applied forces,
                                                         # eq_active, mocap, userdata, plugin state, time
# derived quantities hooks read in before_step (before mj_step1 recomputes them): restored as saved, so a resumed run
# sees exactly what the original run saw (after mj_step2 they describe the pre-integration positions)
_DERIVED = ("xpos", "xquat", "xmat", "xipos", "ximat", "cvel", "subtree_com", "cinert", "cdof")
_OBS_ARRAYS = ("qpos", "qvel", "root_pos", "root_quat", "link_pos", "link_quat", "obj_pos", "obj_quat", "obj_vel",
               "particles", "mj_qpos", "mj_qvel", "stiffness", "grip", "tendon_length", "targets")


def _json_np(v):
    """json.dumps default= for numpy values nested in a snapshot's meta (only reached where plain json would fail)."""
    if isinstance(v, (np.ndarray, np.generic)):
        return v.tolist()
    raise TypeError(f"Object of type {type(v).__name__} is not JSON serializable")


def physics_state(model, data, hooks=()) -> tuple[dict[str, np.ndarray], list[dict]]:
    """(arrays, hook states) to continue a simulation bit for bit: MuJoCo's integration state, the derived quantities
    hooks read before mj_step1, and each hook's get_state()."""
    state = np.zeros(mujoco.mj_stateSize(model, _STATE_SPEC))
    mujoco.mj_getState(model, data, state, _STATE_SPEC)
    arrays = {"mj_state": state}
    for k in _DERIVED:
        arrays[f"derived_{k}"] = getattr(data, k).copy()
    return arrays, [{"type": type(h).__name__, "state": h.get_state(model, data)} for h in hooks]


def set_physics_state(model, data, arrays, hook_states, hooks=()) -> None:
    """Inverse of physics_state, on the same model (after its hooks are bound and reset)."""
    mujoco.mj_setState(model, data, np.asarray(arrays["mj_state"], float), _STATE_SPEC)
    for h, hs in zip(hooks, hook_states):
        h.set_state(model, data, hs["state"])
    prt = pad_runtime(model)                    # dynamic pads' model fields from the restored qpos (as physics_step)
    if prt.ok:
        prt.apply(model, data)
    mujoco.mj_kinematics(model, data)          # geom poses etc. for rendering; the hooks' inputs as saved below
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)
    for k in _DERIVED:
        getattr(data, k)[:] = arrays[f"derived_{k}"]


def no_water_overrides(task, overrides: dict | None = None) -> dict:
    """`overrides` plus the no-water dev mode: every threaded bottle built with fill_as_mass (no particles; their
    mass added to the shell at the fill's centre of mass). Scene keys are replaced as whole lists (merged_spec)."""
    spec = merged_spec(task, overrides)
    objs = copy.deepcopy((spec.get("scene") or {}).get("objects") or [])
    for o in objs:
        if o.get("type") == "threaded_bottle":
            o["params"] = {**(o.get("params") or {}), "fill_as_mass": True}
    out = copy.deepcopy(overrides or {})
    out.setdefault("scene", {})
    out["scene"] = {**out["scene"], "objects": objs}
    out.pop("objects", None)
    return out


def _base_spec(spec: dict) -> dict:
    """The spec without the no-water flag: a snapshot moves between the water and no-water variants of a scene."""
    s = copy.deepcopy(spec)
    for o in (s.get("scene") or {}).get("objects") or []:
        (o.get("params") or {}).pop("fill_as_mass", None)
    return s


def _joint_keys(model) -> list[tuple[str, int, int, int, int]]:
    """(key, qpos adr, nq, dof adr, nv) per joint; key = the joint's name (or body name + index if unnamed)."""
    nq_of = {0: 7, 1: 4, 2: 1, 3: 1}
    nv_of = {0: 6, 1: 3, 2: 1, 3: 1}
    out = []
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        if not name:
            b = int(model.jnt_bodyid[j])
            name = f"{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)}#{j - int(model.body_jntadr[b])}"
        t = int(model.jnt_type[j])
        out.append((name, int(model.jnt_qposadr[j]), nq_of[t], int(model.jnt_dofadr[j]), nv_of[t]))
    return out


def _eq_names(model) -> list[str]:
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, i) or f"#{i}" for i in range(model.neq)]


def physics_step(model, data, root_dof=None, hooks=(), n: int = 1, contacts: ContactAggregator | None = None,
                 act=None) -> None:
    """Advance `n` physics steps the benchmark's way (root gravcomp cancelled, torque caps scaled with joint angle and
    speed, hooks run, contacts accumulated). `act`: the model's body.Actuation (default: looked up per model)."""
    if root_dof is None:
        root_dof = root_dofs(model)
    if act is None:
        act = actuation(model)
    apply = act.apply if act.ok else None
    plim = passive_limits(model)                 # limits: v3 passive end-range torques (none in body v2)
    papply = plim.apply if plim.ok else None
    prt = pad_runtime(model)                     # contact v3: dynamic fingertip pads (none in body v2)
    pads_apply = prt.apply if prt.ok else None
    for _ in range(n):
        for h in hooks:
            h.before_step(model, data)
        if pads_apply is not None:               # their friction / torsion / patch from qpos, before the collision
            pads_apply(model, data)
        mujoco.mj_step1(model, data)
        cancel_root_gravcomp(model, data, root_dof)
        if apply is not None:
            apply(model, data)
        if papply is not None:
            papply(model, data)
        mujoco.mj_step2(model, data)
        for h in hooks:
            h.after_step(model, data)
        if contacts is not None:
            contacts.add_step(model, data)


def set_channels(model, stiffness=None, grip=None) -> None:
    """Set the stiffness (6,) and grip (10,) channels of a compiled hoigenbench model (e.g. a planning copy loaded from
    scene.xml): kp/kv per stiffness group, flexion caps per finger. None = defaults (1.0)."""
    actuation(model).set_channels(model, stiffness, grip)


def settle(scene: Scene, seconds: float, qpos: np.ndarray | None = None, qvel: np.ndarray | None = None
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The scene (posed, or from qpos/qvel) settled under gravity for `seconds` with the PD holding the pose."""
    m = scene.model
    d = mujoco.MjData(m)
    d.qpos[:] = scene.pose_qpos if qpos is None else qpos
    if qvel is not None:
        d.qvel[:] = qvel
    d.ctrl[:] = scene.ctrl_full(scene.init_ctrl)        # + object actuators' constants (none = unchanged)
    set_channels(m)
    for h in scene.hooks:
        h.bind(m, d)
    mujoco.mj_forward(m, d)
    for h in scene.hooks:
        h.reset(m, d)
    n = int(round(seconds / m.opt.timestep))
    physics_step(m, d, scene.root_dof, scene.hooks, n)
    if not np.isfinite(d.qpos).all():
        raise SimulationError("the initial pose blew up while settling")
    return d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()


CACHE_DIR = Path(__file__).resolve().parents[2] / "results" / ".cache"
BODY_SETTLE_S = 1.0     # the body on the furniture alone
STANDING_SETTLE_S = 3.0  # ... a standing body (body option stance: standing)
FULL_SETTLE_S = 0.2     # then the whole scene (objects arrive at rest from their builders)
_SRC_HASH: str | None = None


def _source_hash() -> str:
    """Hash of the simulator's sources (sim/ and sim/objects/) and of the MuJoCo version: a cached state or a
    snapshot is stale when any of them changes (a state settled on another engine version is not this one's)."""
    global _SRC_HASH
    if _SRC_HASH is None:
        h = hashlib.sha1()
        h.update(f"mujoco {mujoco.__version__}".encode())
        root = Path(__file__).resolve().parent
        for f in sorted(root.rglob("*.py")):
            h.update(f.name.encode())
            h.update(f.read_bytes())
        _SRC_HASH = h.hexdigest()
    return _SRC_HASH


def _has_objects(scene: Scene) -> bool:
    return bool(scene.spec.get("scene", {}).get("objects"))


def _settle_times(scene: Scene) -> tuple[float, float]:
    ep = scene.spec.get("episode", {})
    standing = (getattr(scene.body, "options", None) or {}).get("stance") == "standing"
    # standing: 3 s, until the balance controller's integral has trimmed the pose's settling (1 s left the
    # centre of mass ~13 mm ahead of its target, still moving)
    body_s = float(ep.get("init_settle_body_s", STANDING_SETTLE_S if standing else BODY_SETTLE_S))
    full_s = float(ep.get("init_settle_s", FULL_SETTLE_S if _has_objects(scene) else 0.0))
    return body_s, full_s


def _data_hash(files) -> str:
    """Hash of data files' names and contents (a missing file hashes as missing)."""
    h = hashlib.sha1()
    for f in sorted(set(map(str, files))):
        h.update(Path(f).name.encode())
        try:
            h.update(hashlib.sha1(Path(f).read_bytes()).digest())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()


def init_cache_key(scene: Scene) -> str:
    """The key of the cached initial state (results/.cache/init_<key>.npz): the scene XML, the task spec, the settle
    times, the sim sources and (2026-11-27) the contents of the data files the builders read (Scene.data_files,
    e.g. a settled cloth heap; a scene with none keeps its earlier key)."""
    body_s, full_s = _settle_times(scene)
    files = list(getattr(scene, "data_files", None) or [])
    items = [scene.xml, json.dumps(scene.spec, sort_keys=True, default=str), str(body_s), str(full_s), _source_hash()]
    if files:
        items.append(f"data {_data_hash(files)}")
    return hashlib.sha1("\n".join(items).encode()).hexdigest()[:16]


def initial_state(scene: Scene, use_cache: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The settled initial state (qpos, qvel, ctrl): the body settled on the furniture alone (BODY_SETTLE_S), the
    objects added at rest (their builders' init_qpos), the whole scene settled FULL_SETTLE_S. Cached on disk under
    results/.cache/init_<key>.npz (init_cache_key: the scene XML, the task spec, the settle times, the sim sources
    and the builders' data files)."""
    body_s, full_s = _settle_times(scene)
    path = CACHE_DIR / f"init_{init_cache_key(scene)}.npz"
    if use_cache and path.exists():
        try:
            with np.load(path) as z:
                if z["qpos"].shape == (scene.model.nq,) and z["ctrl"].shape == (scene.model.nu,):
                    return z["qpos"].copy(), z["qvel"].copy(), z["ctrl"].copy()
        except Exception:
            pass
    if _has_objects(scene):
        from types import SimpleNamespace

        spec = {**scene.spec, "scene": {**scene.spec.get("scene", {}), "objects": []}}
        bare = build_scene(SimpleNamespace(id=scene.task_id, spec=spec))
        bq, bv, _ = settle(bare, body_s)
        qpos, qvel = scene.pose_qpos.copy(), np.zeros(scene.model.nv)
        for name in ["Hips"] + list(scene.joint_names):     # the body's joints, by name
            jb, jf = bare.model.joint(name).id, scene.model.joint(name).id
            nq = 7 if name == "Hips" else 1
            nv = 6 if name == "Hips" else 1
            qpos[scene.model.jnt_qposadr[jf]:scene.model.jnt_qposadr[jf] + nq] = \
                bq[bare.model.jnt_qposadr[jb]:bare.model.jnt_qposadr[jb] + nq]
            qvel[scene.model.jnt_dofadr[jf]:scene.model.jnt_dofadr[jf] + nv] = \
                bv[bare.model.jnt_dofadr[jb]:bare.model.jnt_dofadr[jb] + nv]
        out = settle(scene, full_s, qpos, qvel)
    else:
        out = settle(scene, body_s + full_s)
    if use_cache:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
            np.savez(tmp, qpos=out[0], qvel=out[1], ctrl=out[2])
            os.replace(tmp, path)
        except OSError:
            pass
    return out


def with_keyframe(xml: str, qpos: np.ndarray, qvel: np.ndarray, ctrl: np.ndarray) -> str:
    f = lambda v: " ".join(f"{x:.9g}" for x in v)
    key = f'  <keyframe>\n    <key name="init" qpos="{f(qpos)}" qvel="{f(qvel)}" ctrl="{f(ctrl)}"/>\n  </keyframe>\n'
    note = ("<!-- hoigenbench scene. Keyframe 'init' = the settled initial state. Step it with "
            "hoigenbench.sim.env.physics_step (cancels the links' gravity compensation on the free root and scales the "
            "torque caps with joint angle and speed); a bare mj_step lets gravcomp lift the body off the chair. Set "
            "the stiffness/grip channels with hoigenbench.sim.env.set_channels(model, stiffness, grip); the "
            "actuation metadata is in <custom> (hgb_act_*). -->\n")
    i = xml.rindex("</mujoco>")
    return note + xml[:i] + key + xml[i:]


class Env:
    def __init__(self, task, overrides: dict | None = None, scene: Scene | None = None,
                 workdir: str | Path | None = None):
        self.task = task
        self.scene = scene if scene is not None else build_scene(task, overrides)
        # assisted manipulation (development / analysis only; hoigenbench.sim.assist): holders in the scene + a hook
        self.assist = None
        acfg = self.scene.spec.get("assist")
        if acfg:
            from .assist import Assist, add_holders
            self.scene = add_holders(self.scene)
            self.assist = Assist(self.scene, acfg)
        sc = self.scene
        self.model = sc.model
        self.data = mujoco.MjData(self.model)
        self.hooks = list(sc.hooks) + ([self.assist] if self.assist is not None else [])
        for h in self.hooks:
            h.bind(self.model, self.data)
        ep = {**EPISODE_DEFAULTS, **sc.spec.get("episode", {})}
        self.control_hz = float(ep["control_hz"])
        self.duration_s = float(ep["duration_s"])
        self.settle_s = float(ep["settle_s"])
        self.dt = float(self.model.opt.timestep)
        self.contacts = ContactAggregator(self.model, sc.geom_entity, sc.geom_group, sc.entities)
        self.frame = 0
        self.nb = sc.n_body_u if sc.n_body_u >= 0 else self.model.nu   # the body's actuators = the action vector
        self.targets = sc.init_ctrl.copy()
        self.act = actuation(self.model)
        # body option dynamics v3: the targets' velocity feed-forward (hoigenbench.sim.servo); v2: targets unchanged;
        # impedance v4: servo.FeedForwardV4 (the tick's reference for the internal-model feed-forward)
        self.ff = feedforward(self.model, self.control_hz, self.act)
        # standing body (hoigenbench.sim.stance): the postural controller lives in the model's Actuation;
        # stance_end: a lost stance ends the episode (StanceLost); validation rigs may set it False to keep stepping
        self.balance = getattr(self.act, "balance", None)
        self.stance_end = True
        self.stiffness = np.ones(len(STIFFNESS_GROUPS))
        self.grip = np.ones(len(GRIP_CHANNELS))
        self.last_contacts = TickContacts.empty()
        self._step_at = 0                           # physics steps taken since reset
        self._t_last = -1.0                         # sim time after the last tick (auto-reset detection)
        self._lo, self._hi = sc.ctrlrange[:, 0], sc.ctrlrange[:, 1]
        qpos0, qvel0, ctrl0 = sc.initial_state()
        self.scene_xml_path = self._save_xml(workdir, qpos0, qvel0, ctrl0)
        src = _source_hash()
        self.scene_hash = hashlib.sha1((sc.xml + src).encode()).hexdigest()[:16]
        self.base_hash = hashlib.sha1((json.dumps(_base_spec(sc.spec), sort_keys=True, default=str) + src)
                                      .encode()).hexdigest()[:16]
        self.info = self._make_info()

    # ------------------------------------------------------------------------------------------------------------
    def _save_xml(self, workdir, qpos, qvel, ctrl) -> str:
        xml = with_keyframe(self.scene.xml, qpos, qvel, ctrl)
        if workdir is None:
            h = hashlib.sha1(xml.encode()).hexdigest()[:10]
            p = Path(tempfile.gettempdir()) / "hoigenbench" / f"scene_{self.scene.task_id}_{h}.xml"
        else:
            p = Path(workdir) / "scene.xml"
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists() or p.read_text() != xml:
            p.write_text(xml)
        return str(p)

    def _make_info(self) -> dict[str, Any]:
        sc = self.scene
        groups = [[a["name"] for a in sc.actuator_meta if a["group"] == g] for g in STIFFNESS_GROUPS]
        chans = [[a["name"] for a in sc.actuator_meta if a["grip_channel"] == c] for c in GRIP_CHANNELS]
        return {
            "task_id": sc.task_id,
            "text": getattr(self.task, "text", ""),
            "control_hz": self.control_hz,
            "duration_s": self.duration_s,
            "settle_s": self.settle_s,
            "sim_dt": self.dt,
            "actuator_names": list(sc.actuator_names),
            "actuator_ranges": sc.ctrlrange.copy(),
            "kp": sc.kp.copy(),
            "kv": sc.kv.copy(),
            "forcerange": sc.forcerange.copy(),
            # the stiffness channel's gain map (v4-fix, 2026-11-13): kp(s) = kp g(s), kv(s) = kv sqrt(g(s)), g piecewise
            # linear through (0.2, rel_lo), (1, 1), (1.5, rel_hi) per actuator; servo.effective_gains(info, s) applies it
            "kp_map": self._kp_map(),
            "joint_names": list(sc.joint_names),
            "joint_ranges": sc.joint_ranges.copy(),
            "link_names": list(sc.link_names),
            "link_parents": list(sc.link_parents),
            "object_names": list(sc.object_names),
            "entity_names": list(sc.entities),
            "particle_entity": sc.particle_entity,
            "n_particles": int(len(sc.particle_body)),
            "constants": sc.constants,
            "scene_xml_path": self.scene_xml_path,
            "init_targets": sc.init_ctrl.copy(),
            # body v2
            "actuators": [dict(a) for a in sc.actuator_meta],
            "actuator_kinds": [a["kind"] for a in sc.actuator_meta],
            "tendon_actuators": [sc.actuator_names[a] for a in sc.tendon_act],
            "stiffness_groups": {"names": list(STIFFNESS_GROUPS), "members": groups,
                                 "range": list(STIFFNESS_RANGE), "default": 1.0},
            "grip_channels": {"names": list(GRIP_CHANNELS), "actuators": chans, "range": list(GRIP_RANGE),
                              "min_effective": float(getattr(self.act, "grip_min", GRIP_MIN)), "default": 1.0},
            "body": {"hand": sc.body.hand, "pads": sc.body.pads, "strength": dict(sc.body.strength),
                     "limits": sc.body.limits, **sc.body.options},     # + body v3 options (colliders, contact, selfcol)
            # dev tools: where a resumed run started ({"t", "frame", "snapshot"}; None from the initial state) and
            # the values given with simulate.py --set / --sweep ({} in the official run)
            "start": None,
            "dev_args": {},
            # assisted manipulation (hoigenbench.sim.assist): None in the official run
            "assist": None if self.assist is None else dict(self.assist.cfg),
        }

    def _kp_map(self) -> dict[str, Any]:
        """{"s": the anchors, "rel_lo", "rel_hi": (nu,) g(0.2), g(1.5)}: dynamics v3 / impedance v4 from the model's map
        (hgb_act_rlo / rhi); dynamics v2: g(s) = s (0.2, 1.5); no stiffness channel: g = 1."""
        nu = self.nb
        a = self.act
        if getattr(a, "ok", False) and getattr(a, "gmap", False):
            lo, hi = np.array(a.rlo, float), np.array(a.rhi, float)
        elif getattr(a, "ok", False):
            lo, hi = np.full(nu, STIFFNESS_RANGE[0]), np.full(nu, STIFFNESS_RANGE[1])
        else:
            lo, hi = np.ones(nu), np.ones(nu)
        return {"s": [STIFFNESS_RANGE[0], 1.0, STIFFNESS_RANGE[1]], "rel_lo": lo, "rel_hi": hi}

    def _steps_for_tick(self, k: int) -> int:
        per = 1.0 / (self.control_hz * self.dt)
        return int(round((k + 1) * per) - round(k * per))

    # ------------------------------------------------------------------------------------------------------------
    def reset(self) -> dict[str, Any]:
        m, d = self.model, self.data
        qpos, qvel, ctrl = self.scene.initial_state()
        mujoco.mj_resetData(m, d)
        d.qpos[:] = qpos
        d.qvel[:] = qvel
        d.ctrl[:] = ctrl
        prt = pad_runtime(m)                    # dynamic pads' model fields from qpos (not the last episode's)
        if prt.ok:
            prt.apply(m, d)
        mujoco.mj_forward(m, d)
        for h in self.hooks:
            h.reset(m, d)
        mujoco.mj_forward(m, d)
        if self.balance is not None:               # standing: the controller's reference = this initial state
            self.balance.reset(m, d)
        self.frame = 0
        self._step_at = 0
        self._t_last = -1.0
        self.targets = ctrl[:self.nb].copy()            # the body's (object actuators keep their constants in d.ctrl)
        self.ff.reset(ctrl[:self.nb])
        self.stiffness = np.ones(len(STIFFNESS_GROUPS))
        self.grip = np.ones(len(GRIP_CHANNELS))
        self.act.set_channels(m, self.stiffness, self.grip)
        self.contacts.begin()
        self.contacts.add_step(m, d)               # frame 0: the contacts of the initial state
        self.last_contacts = self.contacts.finish(self._constraint_contacts())
        return self._obs()

    @staticmethod
    def _vec(v, n: int, what: str) -> np.ndarray:
        try:
            a = np.asarray(v, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as e:
            raise ActionError(f"{what} is not numeric: {e}") from None
        if a.shape != (n,):
            raise ActionError(f"{what} has shape {np.shape(v)}, expected ({n},)")
        if not np.isfinite(a).all():
            raise ActionError(f"{what} contains NaN or inf")
        return a

    def parse_action(self, action) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(targets, stiffness, grip) from an ndarray (targets; channels at their defaults) or a dict
        {"targets", "stiffness"?, "grip"?}; clipped to their ranges. Raises ActionError."""
        stiff = np.ones(len(STIFFNESS_GROUPS))
        grip = np.ones(len(GRIP_CHANNELS))
        if isinstance(action, dict):
            unknown = set(action) - {"targets", "stiffness", "grip"}
            if unknown:
                raise ActionError(f"action dict has unknown keys {sorted(unknown)}; expected targets, stiffness, grip")
            if "targets" not in action:
                raise ActionError("action dict needs 'targets'")
            if action.get("stiffness") is not None:
                stiff = np.clip(self._vec(action["stiffness"], len(STIFFNESS_GROUPS), "stiffness"), *STIFFNESS_RANGE)
            if action.get("grip") is not None:
                grip = np.clip(self._vec(action["grip"], len(GRIP_CHANNELS), "grip"), *GRIP_RANGE)
            action = action["targets"]
        a = np.clip(self._vec(action, self.nb, "action targets"), self._lo, self._hi)
        return a, stiff, grip

    def step(self, action) -> dict[str, Any]:
        a, stiff, grip = self.parse_action(action)
        self.targets = a
        m, d = self.model, self.data
        if not (np.array_equal(stiff, self.stiffness) and np.array_equal(grip, self.grip)):
            self.act.set_channels(m, stiff, grip)
        self.stiffness, self.grip = stiff, grip
        d.ctrl[:self.nb] = self.ff.command(a, d) if self.ff.ok else a   # dynamics v3: + the targets' velocity / accel.
        n = self._steps_for_tick(self.frame)
        self.contacts.begin()
        physics_step(m, d, self.scene.root_dof, self.hooks, n, self.contacts, self.act)
        self._step_at += n
        W = mujoco.mjtWarning
        # MuJoCo resets the data itself on a bad qpos/qvel/qacc (the body reappears at qpos0, time restarts at 0):
        # any of those warnings, or time not advancing, means the episode is over (validation run, 2026-11-06)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or \
                any(d.warning[w].number > 0 for w in (W.mjWARN_BADQACC, W.mjWARN_BADQPOS, W.mjWARN_BADQVEL)) or \
                d.time < self._t_last:
            raise SimulationError(f"simulation unstable at t={d.time:.3f}s (frame {self.frame + 1})")
        ob = self.scene.object_body
        if len(ob):
            # runaway guard (run fable-v2: a constraint fed energy into the bottle until it flew to 31 m before MuJoCo
            # flagged anything): no object leaves the room or moves faster than anything held by a hand could
            p = d.xpos[ob]
            v = np.linalg.norm(d.cvel[ob][:, 3:], axis=1)       # linear speed (com-based spatial velocity)
            if (np.abs(p[:, :2]) > 5.0).any() or (p[:, 2] > 3.0).any() or (p[:, 2] < -0.5).any() or (v > 10.0).any():
                i = int(np.argmax(np.maximum(v / 10.0, np.abs(p[:, 2]) / 3.0)))
                raise SimulationError(f"simulation unstable at t={d.time:.3f}s (frame {self.frame + 1}): object "
                                      f"{self.scene.object_names[i]!r} ran away (pos {np.round(p[i], 2).tolist()}, "
                                      f"speed {v[i]:.1f} m/s)")
        bal = self.balance
        if bal is not None and bal.lost and self.stance_end:     # standing: the person stepped or fell
            li = bal.lost_info
            raise StanceLost(f"stance lost at t={li.get('t', d.time):.3f}s (frame {self.frame + 1}): {li.get('kind')} "
                             f"(extrapolated centre of mass {li.get('xcom_ap_mm', float('nan')):.0f} mm forward / "
                             f"{li.get('xcom_ml_mm', float('nan')):.0f} mm right of the ankles; functional base of "
                             f"support A/P {li.get('fbos_mm', [0, 0])[0]}..{li.get('fbos_mm', [0, 0])[1]} mm)")
        self._t_last = float(d.time)
        self.last_contacts = self.contacts.finish(self._constraint_contacts())
        if self.assist is not None:
            self.assist.update(self.last_contacts)
        self.frame += 1
        return self._obs()

    # ------------------------------------------------------------------------------------------------------------
    def save_snapshot(self, path: str | Path, obs: dict[str, Any]) -> Path:
        """Write the current state (call right after reset/step, with the obs it returned) to `path` (.npz)."""
        m, d, sc = self.model, self.data, self.scene
        arrays, hook_states = physics_state(m, d, self.hooks)
        tc = self.last_contacts
        arrays.update({"qpos": d.qpos.copy(), "qvel": d.qvel.copy(),
                  "qacc_warmstart": d.qacc_warmstart.copy(), "ctrl": d.ctrl.copy(), "act": d.act.copy(),
                  "eq_active": d.eq_active.copy(),
                  "env_targets": self.targets.copy(), "env_stiffness": self.stiffness.copy(),
                  "env_grip": self.grip.copy(),
                  **({"env_ff_u1": self.ff.u1, "env_ff_u2": self.ff.u2, "env_ff_v1": self.ff.v1,
                      "env_ff_dsp": self.ff.dsp}
                     if self.ff.ok and self.ff.u1 is not None
                     else {}),
                  **({"env_ff_a1": self.ff.a1} if self.ff.ok and getattr(self.ff, "a1", None) is not None else {}),
                  **({"env_balance": self.balance.get_state()} if self.balance is not None else {}),
                  "c_a": tc.a, "c_b": tc.b, "c_force": tc.force, "c_point": tc.point, "c_normal": tc.normal,
                  "c_depth": tc.depth})
        for k in _OBS_ARRAYS:
            if k in obs:
                arrays[f"obs_{k}"] = np.asarray(obs[k])
        bottle = None
        for h in self.hooks:
            if hasattr(h, "b_bottle"):
                bottle = h.name
        # obs extra arrays (a cloth's vertices, 2026-11-27): JSON lists, with dtype and shape so restore() gives back
        # the arrays; the key is written only when there are any (other snapshots stay byte-identical)
        extra = dict(obs.get("extra") or {})
        extra_arrays = {k: [v.dtype.str, list(v.shape)] for k, v in extra.items() if isinstance(v, np.ndarray)}
        for k in extra_arrays:
            extra[k] = extra[k].tolist()
        meta = {
            "version": SNAPSHOT_VERSION, "task": sc.task_id, "t": float(d.time), "frame": int(self.frame),
            "step_at": int(self._step_at), "t_last": float(self._t_last),
            "water": bool(len(sc.particle_body)), "n_particles": int(len(sc.particle_body)),
            "scene_hash": self.scene_hash, "base_hash": self.base_hash, "source_hash": _source_hash(),
            "hooks": hook_states,
            "joints": _joint_keys(m), "eqs": _eq_names(m), "nu": int(m.nu), "na": int(m.na),
            "obs_t": float(obs["t"]), "obs_frame": int(obs["frame"]), "obs_extra": extra,
            **({"obs_extra_arrays": extra_arrays} if extra_arrays else {}),
            "particle_container": (sc.constants.get("particles") or {}).get("start_container") or bottle,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, meta=np.array(json.dumps(meta, default=_json_np)), **arrays)
        os.replace(tmp, path)
        return path

    def restore(self, path: str | Path) -> dict[str, Any]:
        """Continue from a snapshot (instead of reset()); returns the obs of the snapshot's frame. Raises
        SnapshotError if it was taken in another task, scene or simulator version. `self.restore_notes` lists
        what was approximated (water <-> no-water)."""
        path = Path(path)
        try:
            z = np.load(path, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
        except Exception as e:
            raise SnapshotError(f"{path}: not a snapshot ({type(e).__name__}: {e})") from None
        sc = self.scene
        if meta.get("version") != SNAPSHOT_VERSION:
            raise SnapshotError(f"{path}: snapshot format {meta.get('version')}, expected {SNAPSHOT_VERSION}")
        if meta["task"] != sc.task_id:
            raise SnapshotError(f"{path} is from task {meta['task']!r}, this run is {sc.task_id!r}")
        source_changed_ok = False
        if meta["base_hash"] != self.base_hash:
            # Dev-only opt-in (2026-11-14): HGB_SNAPSHOT_ALLOW_SOURCE_CHANGE=1 accepts a snapshot
            # whose scene spec is the same and only the simulator's source files changed (e.g. a default-OFF option
            # added to a sim/ module). The spec is checked by recomputing the snapshot's base_hash from this scene's
            # spec + the snapshot's own source_hash. Official runs never restore snapshots.
            src_old = meta.get("source_hash")
            spec_same = bool(src_old) and hashlib.sha1(
                (json.dumps(_base_spec(sc.spec), sort_keys=True, default=str) + src_old).encode()
            ).hexdigest()[:16] == meta["base_hash"]
            if os.environ.get("HGB_SNAPSHOT_ALLOW_SOURCE_CHANGE") == "1" and spec_same:
                source_changed_ok = True
            else:
                why = ("the simulator's sources changed since it was taken" if src_old != _source_hash()
                       else "it was taken in a different scene (task.yaml or overrides differ)")
                hint = (" (same scene spec: a dev resume may set HGB_SNAPSHOT_ALLOW_SOURCE_CHANGE=1)"
                        if spec_same else "")
                raise SnapshotError(f"{path} cannot be restored here: {why}{hint}. Take a new snapshot with --save-at.")
        hooks = meta["hooks"]
        if [h["type"] for h in hooks] != [type(h).__name__ for h in self.hooks]:
            raise SnapshotError(f"{path}: the scene's hooks differ from the snapshot's")
        self.restore_notes = []
        if source_changed_ok:
            self.restore_notes.append(f"simulator sources changed since the snapshot (source hash {meta.get('source_hash')}"
                                      f" -> {_source_hash()}); accepted by HGB_SNAPSHOT_ALLOW_SOURCE_CHANGE=1 (dev only)")
        self.reset()                                    # binds hooks, resets channels and caches
        m, d = self.model, self.data
        same = meta["scene_hash"] == self.scene_hash
        self.frame = int(meta["frame"])
        self._step_at = int(meta["step_at"])
        self._t_last = float(meta["t_last"])
        self.targets = np.array(z["env_targets"], float)
        self.stiffness = np.array(z["env_stiffness"], float)
        self.grip = np.array(z["env_grip"], float)
        if "env_ff_u1" in z:                            # the feed-forward's last two targets and v_ref (dynamics v3)
            self.ff.set_state(z["env_ff_u1"], z["env_ff_u2"], z["env_ff_v1"] if "env_ff_v1" in z else None,
                              z["env_ff_dsp"] if "env_ff_dsp" in z else None,
                              **({"a1": z["env_ff_a1"], "data": d} if "env_ff_a1" in z else {}))
        else:
            self.ff.reset(self.targets)
        self.act.set_channels(m, self.stiffness, self.grip)
        self.contacts.begin()
        if same:
            set_physics_state(m, d, z, hooks, self.hooks)
            if self.balance is not None and "env_balance" in z:      # standing: the controller's own state
                self.balance.set_state(z["env_balance"], m, d)
            self.last_contacts = TickContacts(np.array(z["c_a"]), np.array(z["c_b"]), np.array(z["c_force"]),
                                              np.array(z["c_point"]), np.array(z["c_normal"]), np.array(z["c_depth"]))
            obs = self._obs()                           # structure; the saved frame's values below
            for k in _OBS_ARRAYS:
                if f"obs_{k}" in z:
                    obs[k] = np.array(z[f"obs_{k}"])
            obs["t"], obs["frame"] = float(meta["obs_t"]), int(meta["obs_frame"])
            obs["extra"] = dict(meta.get("obs_extra") or {})
            for k, (dt, shape) in (meta.get("obs_extra_arrays") or {}).items():
                if k in obs["extra"]:
                    obs["extra"][k] = np.asarray(obs["extra"][k], dtype=np.dtype(dt)).reshape(shape)
            obs["contacts"] = self.last_contacts.as_dicts(sc.entities)
            return obs
        self._restore_mapped(z, meta)
        for h, hs in zip(self.hooks, hooks):
            h.set_state(m, d, hs["state"])
        mujoco.mj_forward(m, d)
        if self.balance is not None and "env_balance" in z:
            self.balance.set_state(z["env_balance"], m, d)
        self.contacts.add_step(m, d)
        self.last_contacts = self.contacts.finish(self._constraint_contacts())
        return self._obs()

    def _restore_mapped(self, z, meta: dict) -> None:
        """Water <-> no-water: the snapshot's joints copied by name; particles dropped, or placed in a sealed bottle
        as in the initial state (moving with it)."""
        m, d, sc = self.model, self.data, self.scene
        src = {k: (qa, nq, da, nv) for k, qa, nq, da, nv in meta["joints"]}
        qpos, qvel, wst = np.asarray(z["qpos"]), np.asarray(z["qvel"]), np.asarray(z["qacc_warmstart"])
        part_joints = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) for b in sc.particle_body}
        init_qpos = d.qpos.copy()                       # the initial state (reset), for re-inserted particles
        missing = []
        for k, qa, nq, da, nv in _joint_keys(m):
            if k in src:
                sqa, snq, sda, snv = src[k]
                d.qpos[qa:qa + nq] = qpos[sqa:sqa + snq]
                d.qvel[da:da + nv] = qvel[sda:sda + snv]
                d.qacc_warmstart[da:da + nv] = wst[sda:sda + snv]
            elif k in part_joints:
                missing.append((k, qa, da))
            else:
                raise SnapshotError(f"joint {k!r} is not in the snapshot")
        if meta["n_particles"] and not len(sc.particle_body):
            self.restore_notes.append(f"no-water mode: the snapshot's {meta['n_particles']} particles were dropped")
        if missing:
            cont = meta.get("particle_container")
            eng = [h["state"].get("engaged") for h in meta["hooks"] if h["type"] == "ThreadHook"]
            if not cont or not eng or not all(eng):
                raise SnapshotError("this snapshot was taken without water and the cap is off the bottle, so the "
                                    "water cannot be put back: take the snapshot from a run with water (no --no-water)")
            j = m.body(cont).jntadr[0]
            qa, da = m.jnt_qposadr[j], m.jnt_dofadr[j]
            from .objects._geom import quat_to_mat
            p0, R0 = init_qpos[qa:qa + 3], quat_to_mat(init_qpos[qa + 3:qa + 7])
            p1, R1 = d.qpos[qa:qa + 3].copy(), quat_to_mat(d.qpos[qa + 3:qa + 7])
            v1, w_loc = d.qvel[da:da + 3].copy(), d.qvel[da + 3:da + 6].copy()
            w1 = R1 @ w_loc                              # free joint: angular velocity in the body frame
            for k, pqa, pda in missing:
                x = p1 + R1 @ (R0.T @ (init_qpos[pqa:pqa + 3] - p0))
                d.qpos[pqa:pqa + 3] = x
                d.qpos[pqa + 3:pqa + 7] = [1.0, 0.0, 0.0, 0.0]
                d.qvel[pda:pda + 3] = v1 + np.cross(w1, x - p1)
                d.qvel[pda + 3:pda + 6] = 0.0
                d.qacc_warmstart[pda:pda + 6] = 0.0
            self.restore_notes.append(f"water mode from a no-water snapshot: {len(missing)} particles placed in the "
                                      f"sealed {cont} as in its initial fill (they settle in the first ~0.2 s)")
        if int(meta["nu"]) == m.nu:
            d.ctrl[:] = np.asarray(z["ctrl"])
        if int(meta["na"]) == m.na and m.na:
            d.act[:] = np.asarray(z["act"])
        names = _eq_names(m)
        src_eq = dict(zip(meta["eqs"], np.asarray(z["eq_active"]).tolist()))
        for i, n in enumerate(names):
            if n in src_eq:
                d.eq_active[i] = src_eq[n]
        d.time = float(meta["t"])

    def _constraint_contacts(self) -> list:
        out = []
        for h in self.hooks:
            out += list(h.constraint_contacts(self.model, self.data) or [])
        return out

    def _obs(self) -> dict[str, Any]:
        m, d, sc = self.model, self.data, self.scene
        r = sc.root_qadr
        O = len(sc.object_body)
        obj_vel = np.zeros((O, 6))
        v6 = np.zeros(6)
        for i, b in enumerate(sc.object_body):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, int(b), v6, 0)
            obj_vel[i, :3], obj_vel[i, 3:] = v6[3:], v6[:3]        # (linear, angular), world frame
        extra = {}
        for h in self.hooks:
            extra.update(h.extra(m, d) or {})
        if self.balance is not None:                  # standing: stance_com, _xcom, _cop, _margin, _loads, _lost ...
            from .stance import extra as stance_extra
            extra.update(stance_extra(m, d, self.balance))
        return {
            "t": float(d.time),
            "frame": self.frame,
            "qpos": d.qpos[sc.joint_qadr].copy(),
            "qvel": d.qvel[sc.joint_dadr].copy(),
            "root_pos": d.qpos[r:r + 3].copy(),
            "root_quat": d.qpos[r + 3:r + 7].copy(),
            "link_pos": d.xpos[sc.link_body].copy(),
            "link_quat": d.xquat[sc.link_body].copy(),
            "obj_pos": d.xpos[sc.object_body].copy() if O else np.zeros((0, 3)),
            "obj_quat": d.xquat[sc.object_body].copy() if O else np.zeros((0, 4)),
            "obj_vel": obj_vel,
            "contacts": self.last_contacts.as_dicts(sc.entities),
            "particles": d.xpos[sc.particle_body].copy() if len(sc.particle_body) else np.zeros((0, 3)),
            "mj_qpos": d.qpos.copy(),
            "mj_qvel": d.qvel.copy(),
            "extra": extra,
            "stiffness": self.stiffness.copy(),
            "grip": self.grip.copy(),
            "tendon_length": d.ten_length[sc.tendon_id].copy(),
            "targets": self.targets.copy(),
        }
