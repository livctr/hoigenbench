"""The grasp bench: one catalog object, one family, one hand, one seed -> a trial record (API.md section 3).

    from hoigenbench.grasp import bench
    rec = bench.run_trial("water_glass", "legacy", "R", seed=1, out=Path("results/grasp/bench/dev/..."))
    recs = bench.run_trials([("water_glass", "legacy", "R", 1), ...], run="matrix_v1", jobs=3)
    hgb grasptest --object water_glass --family legacy --side R --seeds 1-8          # the CLI (hoigenbench/cli.py)

Scene: drink_water's furniture (table 0.74 m, chair, seat 0.40 m), subject (SMPL-X neutral, betas 0) and body
(`preset: v3`), seated (`seated_hands_under_table`), with ONLY the catalog object, at its support pose on the table in
front of the chosen hand plus the seed's perturbation (api.placement). Physics: contact v3's noslip pass (10) with
the default 100 CG iterations (no particles; drink_water's 300 are for its water). The object is built by
hoigenbench/sim/objects/grasp_object.py from the entry's parts, or by the entry's own builder (`builder: {type,
params}`, e.g. the task's remote) when registered (`build="auto"`); a threaded bottle gets the no-water mode
(fill_as_mass: its fill as mass, no particles).

Run: the official runner (hoigenbench.sim.runner.run_policy) with BenchPolicy = the skills' PlanExecutor over the
family's GraspSteps + the bench protocol (protocol.py). Assist forced off; the classified no-glue audit of the compiled
model (hoigenbench.skills.audit.audit_run; its hidden-collider envelope check at the settled initial state with each
free object in its own frame: bench.audit_pose). Metrics afterwards from the
run's log (metrics.py, harness/metrics.py). The policy side (family planners, protocol skills) sees only info / obs;
the evaluator side (audit, metrics, the replay recorder hook) reads the simulator.

Files per trial (<out>/): trial.json (the record), plan_log.json (executor steps + skill events), keyframes on request
(kf_*.png, primitives), replay bundle on request (primitives only; check_no_mesh), log.npz only with keep_log (the
compiled scene.xml is always deleted: it embeds the SMPL-X body).
Compute: run_trials spawns at most MAX_JOBS (3) processes, niced +10, single-threaded BLAS.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import api

REPO = Path(__file__).resolve().parents[2]
# results: the repo's results/grasp/bench, or <workspace>/grasp_runs inside a model-under-test workspace
RESULTS = (Path(os.environ["HGB_WORKSPACE"]) / "grasp_runs") if os.environ.get("HGB_WORKSPACE") else \
    REPO / "results" / "grasp" / "bench"
MAX_JOBS = int(os.environ.get("HGB_GRASP_MAX_JOBS", "3"))   # default cap on parallel trial processes
EPISODE_S = 22.0          # policy-time cap per trial (most trials end earlier: a failed step aborts the plan)
PHYSICS = {"noslip_iterations": 10, "iterations": 100}
# Object-on-support friction (the per-table switch; ON for the grasp
# bench since 2026-11-14). True = the bench's table / counter item
# gets `support_friction: true` in its params: explicit object x table pairs with the sourced sliding friction
# (contact_model.SUPPORT_MU: 0.2-0.45 for hard materials) instead of MuJoCo's max rule (1.0); skin contacts untouched;
# the audit allows the recorded pairs iff support_pairs_audit passes. `--physics support_friction=0` (or
# run_trial(support_friction=False)) = the bench before 2026-11-14 19:40 (mu 1.0 everywhere). It is a scene option, not
# a MuJoCo <option> attribute: bench_task pops it from the physics dict. Recorded per trial (trial.json support_friction).
SUPPORT_FRICTION = True
SUPPORT_TYPES = ("table", "counter", "sink_counter")      # furniture types whose params carry the switch
# the seated table scene (the same furniture, subject, body and pose as the earlier seated tasks; values written out so
# that the bench needs no task folder: identical scene XML to building it from that task, checked when introduced)
BENCH_SCENE = {
    "subject": {"set": "smplx", "version": "v1_1", "id": "neutral"},
    "initial_pose": "seated_hands_under_table",
    "body": {"preset": "v3"},
    "episode": {"duration_s": EPISODE_S, "settle_s": 0.5, "control_hz": 60, "sim_dt": 0.002},
    "scene": {"furniture": [
        {"name": "table", "type": "table", "params": {"width": 1.2, "depth": 0.8, "height": 0.74, "top_thickness": 0.03}},
        {"name": "chair", "type": "chair", "params": {"seat_height": 0.40, "seat_depth": 0.45, "seat_width": 0.46,
                                                      "back": True}, "pos": [0.0, -0.32, 0.0]}]},
}


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return repr(o)


# ---- scene ---------------------------------------------------------------------------------------------------------
def object_item(entry: dict, side: str, seed: int, build: str = "auto", name: str | None = None) -> tuple[dict, dict, str]:
    """(scene object item, placement, build used) for the bench."""
    from hoigenbench.sim.objects import base as objbase
    from hoigenbench.sim.scene import _import_builders
    _import_builders()
    import hoigenbench.sim.objects.grasp_object  # noqa: F401  (registers `grasp_object` even before scene.py lists it)
    pl = api.placement(entry, side, seed)
    nm = name or entry["name"]
    b = entry.get("builder") or {}
    btype = b.get("type") if isinstance(b, dict) else None
    if isinstance(b, dict) and b.get("entity") not in (None, entry["name"]):
        btype = None                    # the entry is a PART of that builder's object (a cap of a bottle): primitives
    use_native = build == "native" or (build == "auto" and btype and btype in objbase.REGISTRY)
    if build == "native" and not (btype and btype in objbase.REGISTRY):
        raise ValueError(f"{nm}: --build native but builder {btype!r} is not registered")
    if use_native and entry.get("kind") == "fixture_part":
        # a fixture (the fixture builders): {name, type, on_table: the point under the middle of the mount's front face,
        # yaw_deg, params}; the seed moves the spot (x / y) and the handle height (params.handle_dz); the left hand
        # gets the mirror spot and builder.params_left on top (e.g. a cabinet door's hinge side, a lever's direction)
        params = copy.deepcopy(b.get("params") or {})
        if side == "L":
            params.update(copy.deepcopy(b.get("params_left") or {}))
        if pl.get("dz"):
            params["handle_dz"] = float(params.get("handle_dz", 0.0)) + float(pl["dz"])
        item = {"name": nm, "type": btype, "on_table": pl["xy"], "yaw_deg": pl["yaw_deg"], "params": params}
        used = "native"
    elif use_native:
        params = copy.deepcopy(b.get("params") or {})
        if btype == "threaded_bottle":
            params["fill_as_mass"] = True
        item = {"name": nm, "type": btype, "on_table": pl["xy"], "yaw_deg": pl["yaw_deg"], "params": params}
        used = "native"
    else:
        item = {"name": nm, "type": "grasp_object", "on_table": pl["xy"], "yaw_deg": pl["yaw_deg"],
                "params": {"entry": copy.deepcopy(entry)}}
        used = "catalog"
    return item, pl, used


def split_support_friction(physics: dict | None, support_friction: bool | None = None) -> tuple[dict, bool, str]:
    """(physics without the `support_friction` key, the setting, where it came from: 'argument' | 'physics' |
    'default'). The key is a scene option (the table's params), never a MuJoCo <option> attribute."""
    phys = dict(physics or {})
    v = phys.pop("support_friction", None)
    if support_friction is not None:
        return phys, bool(support_friction), "argument"
    if v is not None:
        if isinstance(v, str):
            v = v.strip().lower() not in ("0", "false", "off", "no", "")
        return phys, bool(v), "physics"
    return phys, bool(SUPPORT_FRICTION), "default"


def set_support_friction(spec: dict, on: bool) -> list[str]:
    """Write `support_friction: true` into the params of every table-type support of the spec (the per-table switch);
    off = the key absent (the scene XML of the bench before the switch). Returns the items switched on."""
    names = []
    for it in (spec.get("scene") or {}).get("furniture") or []:
        if it.get("type") in SUPPORT_TYPES:
            params = it.setdefault("params", {})
            if on:
                params["support_friction"] = True
                names.append(it.get("name"))
            else:
                params.pop("support_friction", None)
    return names


def bench_task(entry: dict, side: str, seed: int, *, build: str = "auto", name: str | None = None,
               duration_s: float = EPISODE_S, stance: str = "seated", physics: dict | None = None,
               counter_h: float | None = None, support_friction: bool | None = None):
    """(Task, placement, build used): the seated table scene (BENCH_SCENE) with only the object, the bench physics,
    assist off. support_friction None = the physics dict's `support_friction` key, else SUPPORT_FRICTION (default)."""
    from hoigenbench.tasks import Task
    spec = copy.deepcopy(BENCH_SCENE)
    item, pl, used = object_item(entry, side, seed, build, name)
    spec["id"] = "grasp_bench"
    spec["title"] = f"grasp bench: {entry['name']} ({side} hand)"
    spec["status"] = "bench"
    spec["scene"]["objects"] = [item]
    phys, sf, sf_src = split_support_friction(physics, support_friction)
    spec["physics"] = {**PHYSICS, **phys}     # `physics`: a declared option (e.g. ccd_tolerance), recorded
    spec["episode"] = {**spec.get("episode", {}), "duration_s": float(duration_s), "settle_s": 0.5}
    spec["assist"] = False
    if stance == "standing":
        spec = standing_spec(spec, counter_h=counter_h)
        h = float(counter_h if counter_h is not None else COUNTER_H)
        try:                       # the standing study (validation/standing_tasks.py): counter, feet, standing spot
            from hoigenbench.validation.standing_tasks import standing_bench_spec
        except ImportError:        # a model's workspace (validation/ not shipped): the provisional scene above
            standing_bench_spec = None
        if standing_bench_spec is not None:
            standing_bench_spec(spec, side, pl, h)
            spec["posture"].update({"feet_xy": spec["initial_pose_args"]["feet_xy"], "spot": spec["bench"]["spot"],
                                    "provisional": False, "source": "validation/standing_tasks.py"})
    elif stance != "seated":
        raise ValueError(f"stance {stance!r}: seated | standing")
    switched = set_support_friction(spec, sf)       # after the stance: the counter replaces the table
    spec["bench_support_friction"] = {"on": sf, "source": sf_src, "items": switched}
    return Task("grasp_bench", REPO / "hoigenbench" / "grasp", spec), pl, used


# the standing option: the standing body (the static stance, body.stance standing) in front of a counter instead of
# the seated table. The standing study's numbers (validation/standing_tasks.py standing_bench_spec, 2026-11-14):
# counter 0.90 m high (kitchen counters 0.86-0.92 m; chosen inside the study's range), depth 0.60,
# top 0.04; heels' midpoint (0, -0.30) = toe tips 7.5 cm behind the edge (base-cabinet toe kick + overhang); object at
# the STANDING spot R (0.13, 0.15) / L (-0.13, 0.15) + the seed's own dx, dy (the seated y 0.22 is outside the standing
# body's arm-only reach at a 0.90 counter: the study's reach map). The plan (the family's Reach and the protocol's Home) is
# adapted by skills.standing.adapt_plan. standing_spec below is the provisional fallback (no standing_tasks module).
COUNTER_H = 0.90


def standing_feet_xy() -> list:
    """The standing body's own default heel midpoint (hoigenbench.sim.stance.FEET_XY: toes ~0.1 m from the edge)."""
    from hoigenbench.sim.stance import FEET_XY
    return [float(v) for v in FEET_XY]


def standing_spec(spec: dict, counter_h: float | None = None) -> dict:
    s = copy.deepcopy(spec)
    h = float(counter_h if counter_h is not None else COUNTER_H)
    s["body"] = {"preset": "v3", "stance": "standing"}
    s.pop("initial_pose", None)                      # the standing body's own default pose ("standing")
    s["initial_pose_args"] = {"feet_xy": standing_feet_xy()}
    s["scene"]["furniture"] = [{"name": "table", "type": "table",
                                "params": {"width": 1.2, "depth": 0.8, "height": h, "top_thickness": 0.03}}]
    s["posture"] = {"stance": "standing", "counter_h": h, "feet_xy": standing_feet_xy(), "provisional": True}
    return s


def make_env(entry: dict, side: str, seed: int, workdir: Path, build: str = "auto", name: str | None = None,
             physics: dict | None = None, stance: str = "seated", counter_h: float | None = None,
             support_friction: bool | None = None):
    import warnings
    from hoigenbench.sim.env import Env
    from hoigenbench.sim.scene import build_scene
    task, pl, used = bench_task(entry, side, seed, build=build, name=name, physics=physics, stance=stance,
                                counter_h=counter_h, support_friction=support_friction)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="body.limits")
        scene = build_scene(task)
    assert not scene.spec.get("assist"), "assist must be off on the bench"
    env = Env(task, scene=scene, workdir=Path(workdir))
    return task, env, pl, used


# ---- policy --------------------------------------------------------------------------------------------------------
def _policy_class():
    from .policy import GraspPlanPolicy as PlanPolicy

    class BenchPolicy(PlanPolicy):
        """The family's grasp + the bench protocol, on the skills' executor. Sees only info / obs (PlanPolicy)."""

        def __init__(self, info, entry, name, side, family, tune, start, mode="protocol", on_tick=None):
            super().__init__(info)
            self.entry, self.name, self.side, self.family, self.tune = entry, name, side, family, tune
            self.start, self.mode, self.on_tick = start, mode, on_tick
            self.gs = None
            self.standing = False
            self.standing_kw: dict = {}          # skills.standing.adapt_plan's reach_kw / home_kw
            self.not_applicable = None
            self.contract = []
            self.policy_s = 0.0
            self.build_s = None

        def build(self, info, ctx):
            from . import protocol
            from hoigenbench.skills.executor import Plan
            t0 = time.perf_counter()
            try:
                gs = self.family.grasp_steps(self.entry, self.name, self.side, ctx, self.tune)
            except NotImplementedError as e:            # the family declines (e.g. one hand only): n/a, not a fail
                self.not_applicable = f"NotImplementedError: {e}"
                return Plan()
            self.contract = gs.check(self.side)
            if self.contract:
                raise ValueError(f"GraspSteps contract: {self.contract}")
            self.gs = gs
            if self.mode == "actuate":
                from hoigenbench.skills.executor import Plan
                plan = Plan(*gs.all_steps(), *protocol.actuate_steps(gs, self.entry, self.name, self.side, ctx))
            elif self.mode == "protocol":
                plan = protocol.bench_plan(gs, self.name, self.side, ctx, self.start)
            else:
                plan = protocol.grasp_only_plan(gs, self.name, self.side, ctx)
            if (self.info.get("body") or {}).get("stance") == "standing" or self.standing:
                # the standing adapter for the WHOLE plan (the family's Reach and the protocol's Home: oblique
                # wrap goal, via above the counter edge, bounded trunk, lean coupling; skills/standing.py)
                from hoigenbench.skills.standing import adapt_plan
                plan = adapt_plan(plan, ctx, reach_kw=self.standing_kw.get("reach"), home_kw=self.standing_kw.get("home"))
            self.build_s = time.perf_counter() - t0
            return plan

        def act(self, obs):
            t0 = time.perf_counter()
            a = super().act(obs)
            self.policy_s += time.perf_counter() - t0
            if self.on_tick is not None:
                self.on_tick(self, obs, a)
            return a

    return BenchPolicy


def audit_pose(env):
    """MjData at the scene's settled initial state with every free object turned to its own frame (identity
    orientation, same position): the audit's hidden-collider envelope check compares world AABBs, which a yaw inflates
    (a 35 mm cup hull's local box turned 27.6 deg reads 6.8 mm outside the visible ring: an artefact), while before
    reset the data has no kinematics at all and the check passes trivially. In the object's own frame it is exact."""
    import mujoco
    m = env.model
    d = mujoco.MjData(m)
    qpos, qvel, _ = env.scene.initial_state()
    d.qpos[:] = qpos
    root = int(env.scene.root_qadr)
    for j in range(m.njnt):
        if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            a = int(m.jnt_qposadr[j])
            if a != root:
                d.qpos[a + 3:a + 7] = (1.0, 0.0, 0.0, 0.0)
    mujoco.mj_forward(m, d)
    return d


def _audit(env) -> dict:
    """The classified no-glue audit (skills/audit.py) of the compiled model, its envelope check at audit_pose."""
    try:
        from hoigenbench.skills.audit import audit_run
    except Exception as e:                                  # noqa: BLE001  (a model's workspace: not shipped)
        return {"ok": None, "available": False, "note": f"audit not available here: {type(e).__name__}"}
    try:
        from types import SimpleNamespace
        proxy = SimpleNamespace(data=audit_pose(env), info=env.info, hooks=env.hooks, assist=env.assist, model=env.model)
        rep = audit_run(env.model, proxy, env.info)
        return {"ok": bool(rep.get("ok")), "counts": rep.get("counts"),
                "n_violations": len(rep.get("violations") or []),
                "violations": [str(v)[:300] for v in (rep.get("violations") or [])][:8]}
    except Exception as e:                                  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def support_friction_record(env) -> dict:
    """What the compiled scene really has (the evaluator reads the model): the table's switch, the number of explicit
    object x support pairs, their materials / mu, and contact_model.support_pairs_audit's verdict."""
    out: dict = {}
    try:
        tab = (env.scene.constants.get("table") or {}) if hasattr(env.scene, "constants") else {}
        out["scene_on"] = bool(tab.get("support_friction"))
    except Exception as e:                                  # noqa: BLE001
        out["scene_on"] = None
        out["scene_error"] = f"{type(e).__name__}: {e}"
    try:
        import mujoco
        from hoigenbench.sim.contact_model import support_pairs_audit
        a = support_pairs_audit(env.model)
        m = env.model
        mats = {}
        tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXT, "hgb_support")
        if tid >= 0:
            a0, sz = m.text_adr[tid], m.text_size[tid]
            for row in bytes(m.text_data[a0:a0 + sz]).decode().rstrip("\x00").split(";"):
                if row:
                    _, _, mat, mu, mu0 = row.split("|")
                    mats[mat] = {"mu": float(mu), "mu_before": float(mu0)}
        out.update({"n_pairs": len(a["pairs"]), "pairs_audit_ok": bool(a["ok"]), "materials": mats})
    except Exception as e:                                  # noqa: BLE001
        out["pairs_error"] = f"{type(e).__name__}: {e}"
    return out


class _ReplayHook:
    """Evaluator-side recorder (primitives only) attached to the policy's tick: hoigenbench/viz/replay.Recorder."""

    def __init__(self, env, name: str, fps: float = 30.0):
        from hoigenbench.viz.replay import Recorder
        self.env, self.name = env, name
        self.rec = Recorder(env.model, env.data, frame_body=None, contact_object=[name], primitives_only=True)
        self.rec.reset_baseline()
        self.every = max(1, int(round(env.control_hz / fps)))
        self.fps = env.control_hz / self.every
        self.k = 0
        self.t = 0.0

    def __call__(self, pol, obs, action):
        if self.k % self.every == 0:
            active = None
            if pol.ex is not None:
                act = [n for n, s in pol.ex.state.items() if s.status == "active"]
                active = ",".join(act[:3]) if act else None
            self.rec.snap(float(obs["t"]), {}, active=active)
        self.k += 1
        self.t = float(obs["t"])

    def save(self, out_dir: Path, scenario: str, title: str, meta: dict) -> dict:
        from hoigenbench.viz.replay import check_no_mesh, save_run
        sc = self.env.scene
        bundle = self.rec.finish(name=scenario, title=title, fps=self.fps, duration=self.t, group="Grasp bench",
                                 demonstrates=meta.get("demonstrates", ""), table=meta.get("table"),
                                 camera={"focus": self.name, "distance": 0.7, "azimuth": -60, "elevation": -25},
                                 body=dict(self.env.info.get("body", {})),
                                 subject={k: sc.constants["subject"].get(k) for k in ("set", "version", "id")}, log=None)
        d = save_run(bundle, out_dir)
        problems = check_no_mesh(d)
        return {"dir": str(d), "check_no_mesh": problems, "ok": not problems}


# ---- what code ran ---------------------------------------------------------------------------------------------------
LIBRARY_FILES = ("hoigenbench/skills/*.py", "hoigenbench/validation/grasp_wrap.py", "hoigenbench/grasp/protocol.py",
                 "hoigenbench/grasp/api.py", "hoigenbench/sim/objects/grasp_object.py", "hoigenbench/sim/contact_model.py",
                 # the grasp-shape solvers and their frozen solutions: the precision tripod / pad shapes
                 # come from here (hand.shape -> grasping -> grasps._tri_core / pad_solve); the store's robust miss path
                 # took the screw cap from 3/20 to 18/20 under an unchanged library sha
                 "hoigenbench/grasping.py", "hoigenbench/agents/reference/grasps.py", "hoigenbench/skills/solve_store.json")


_LIB_FP: dict | None = None


def library_fingerprint() -> dict:
    """{sha: combined 12 hex, files: {path: 12 hex}} of the skill library and the bench's own policy-side code: the
    library may change between trials (a trial's outcome can change with it), so every trial records
    what ran (the family module's own sha is in family_version). Computed once per process, at its first trial, i.e.
    when the modules are imported (a worker keeps the code it imported even if the files change later)."""
    global _LIB_FP
    if _LIB_FP is not None:
        return _LIB_FP
    import hashlib
    files = {}
    for pat in LIBRARY_FILES:
        for f in sorted(REPO.glob(pat)):
            files[str(f.relative_to(REPO))] = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
    comb = hashlib.sha256("".join(f"{k}:{v};" for k, v in sorted(files.items())).encode()).hexdigest()[:12]
    _LIB_FP = {"sha": comb, "files": files}
    return _LIB_FP


# ---- one trial -----------------------------------------------------------------------------------------------------
def resolve_entry(obj, catalog: str | Path | None = None) -> dict:
    return api.normalize_entry(obj) if isinstance(obj, dict) else api.catalog_object(str(obj), catalog)


VARIANTS = ("mass_lo", "mass_hi")


def variant_entry(entry: dict, variant: str | None) -> dict:
    """A declared variant of the object's class (the catalog's own mass_range ends: a heavier plate is a different
    real plate, not a parameter change of the trial). Built from the primitives (a native builder has its own mass)."""
    if not variant:
        return entry
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r}: one of {VARIANTS}")
    mr = entry.get("mass_range")
    if not (isinstance(mr, (list, tuple)) and len(mr) == 2):
        raise ValueError(f"{entry['name']}: no mass_range in the catalog for {variant}")
    e = copy.deepcopy(entry)
    e["mass"] = float(mr[0] if variant == "mass_lo" else mr[1])
    for p in e.get("parts") or []:
        if p.get("mass") is not None:
            p["mass"] = float(p["mass"]) * e["mass"] / float(entry["mass"])
    e.pop("builder", None)
    e["variant"] = variant
    return e


def trial_dir(run: str, obj_name: str, family: str, side: str, seed: int) -> Path:
    return RESULTS / run / obj_name / family / side / f"seed{seed}"


def run_trial(obj, family: str, side: str, seed: int, out: Path | None = None, *, tune: dict | None = None,
              build: str = "auto", keyframes: bool = False, replay: bool = False, keep_log: bool = False,
              mode: str = "protocol", max_seconds: float | None = None, intent: str = "lift-hold-place",
              variant: str | None = None, replay_dir: Path | None = None, physics: dict | None = None,
              posture: str = "seated", counter_h: float | None = None, support_friction: bool | None = None,
              purpose: str | None = None, standing_kw: dict | None = None, log=print) -> dict:
    """One bench trial -> its record (trial.json). support_friction: None = `physics['support_friction']` if given,
    else SUPPORT_FRICTION (on). purpose: 'smoke' marks a smoke-test trial (never go/no-go evidence; report.py keeps
    smoke trials out of every non-smoke report). standing_kw: skills.standing.adapt_plan's {reach, home} keywords."""
    from hoigenbench.harness import metrics as HM
    from hoigenbench.sim.runner import run_policy
    from . import metrics as BM
    entry = variant_entry(resolve_entry(obj), variant)
    name = entry["name"]
    if mode == "protocol" and entry.get("kind") == "fixture_part":
        mode = "actuate"                        # fixtures: grasp the handle, actuate, return, release
    if mode == "actuate" and intent == "lift-hold-place":
        intent = "actuate"                      # a fixture's intent (the families' applicable() for a handle)
    out = Path(out) if out is not None else trial_dir("adhoc", name, family, side, seed)
    out.mkdir(parents=True, exist_ok=True)
    wall0 = time.perf_counter()
    library_fingerprint()                       # before the skills are imported in this process
    fam = api.load_family(family)
    tune_used = api.family_tune(fam, tune)
    rec: dict = {"object": name, "family": family, "side": side, "seed": int(seed), "split": api.split_of(seed),
                 "intent": intent, "family_version": api.family_version(fam), "tune": tune_used,
                 "applicable": None, "api_version": api.API_VERSION, "mode": mode, "out": str(out),
                 "variant": variant, "mass_kg": entry.get("mass"), "library": library_fingerprint(),
                 "physics_overrides": None, "purpose": purpose,
                 "date": time.strftime("%Y-%m-%d %H:%M")}
    try:
        rec["applicable"] = float(fam.applicable(entry, intent))
    except Exception as e:                                  # noqa: BLE001
        rec["applicable_error"] = f"{type(e).__name__}: {e}"
    # physics: the bench rule (api.bench_physics: thin rods get the accurate CCD) + any declared extra (--physics);
    # `support_friction` is a scene option (the table's params), taken out of the <option> overrides here
    physics, sf, sf_src = split_support_friction(physics, support_friction)
    phys = {**api.bench_physics(entry), **(physics or {})}
    rec["physics_overrides"] = ({"values": phys, "rule": "thin_rod" if api.thin_rod(entry) else None,
                                 "extra": dict(physics or {}) or None} if phys else None)
    rec["support_friction"] = {"requested": sf, "source": sf_src}
    try:
        task, env, pl, used = make_env(entry, side, seed, out, build=build, physics=phys or None, stance=posture,
                                       counter_h=counter_h, support_friction=sf)
        rec["posture"] = task.spec.get("posture") or {"stance": "seated"}
        rec["support_friction"].update(support_friction_record(env))
    except Exception as e:                                  # noqa: BLE001
        rec.update({"run": {"error": f"scene: {type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=8)},
                    "success": False, "stage_reached": None, "stage_index": 0})
        (out / "trial.json").write_text(json.dumps(rec, indent=1, default=_js))
        return rec
    rec["placement"], rec["build"] = pl, used
    rec["audit"] = _audit(env)
    hooks = []
    kf = None
    if keyframes:
        from hoigenbench.harness.runner import _Keyframes
        kf = _Keyframes(env, out, ["cam_hands", "hand_right" if side == "R" else "hand_left"])
        hooks.append(kf.on_tick)
    rp = _ReplayHook(env, name) if replay else None
    if rp is not None:
        hooks.append(rp)
    on_tick = (lambda pol, obs, a: [h(pol, obs, a) for h in hooks]) if hooks else None
    Pol = _policy_class()
    pol = Pol(env.info, entry, name, side, fam, tune_used, {"xy": pl["xy"], "yaw_deg": pl["yaw_deg"]}, mode=mode,
              on_tick=on_tick)
    pol.standing = posture == "standing"
    pol.standing_kw = dict(standing_kw or {})
    if posture == "standing":
        rec["posture"] = {**dict(rec.get("posture") or {}), "adapter": dict(standing_kw or {})}
    err, log_obj = None, None
    try:
        log_obj = run_policy(task, pol, out, env=env, max_seconds=max_seconds or EPISODE_S)
        err = log_obj.meta.get("error")
    except Exception as e:                                  # noqa: BLE001
        err = f"runner: {type(e).__name__}: {e}\n{traceback.format_exc(limit=8)}"
    if kf is not None:
        kf.shoot("end", float(env.data.time))
        kf.close()
    ex = pol.ex
    summ = ex.summary() if ex is not None else {}
    ctx_log = list(ex.ctx.log) if ex is not None else []
    gs = pol.gs
    rec["grasp"] = ({"grasp_type": gs.grasp_type, "meta": gs.meta, "hold_step": gs.hold_step,
                     "grasped_step": gs.grasped(side)} if gs is not None else None)
    rec["contract"] = pol.contract
    rec["not_applicable"] = pol.not_applicable
    sides = {}
    if ex is not None:
        for s in ex.plan.steps:
            sd = getattr(s.skill, "side", None)
            sides[s.name] = sd if sd in ("L", "R") else None
    run = {"error": err, "wall_s": None, "policy_s": round(pol.policy_s, 2), "plan_build_s": _round(pol.build_s, 2)}
    harness, bench_m = {}, {}
    if log_obj is not None:
        run["sim_s"] = round(float(log_obj.t[-1] - log_obj.t[0]), 2)
        run["realtime_factor"] = log_obj.meta.get("realtime_factor")
        try:
            harness = HM.compute(log_obj, summ, sides, focus=[name], goals={name: pl["xy"]}, events=ctx_log)
        except Exception as e:                              # noqa: BLE001
            harness = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=6)}
        try:
            bmeta = (gs.meta.get("bench") or {}) if gs is not None else {}
            if mode == "actuate":
                bench_m = BM.compute_actuate(log_obj, summ, name, side, gs.grasped(side) if gs else "",
                                             list(bmeta.get("release_steps") or []), float(bmeta.get("q_open") or 0.0),
                                             float(bmeta.get("q_closed") or 0.0), list(bmeta.get("open_steps") or []),
                                             list(bmeta.get("close_steps") or []), harness=harness)
            else:
                bench_m = BM.compute(log_obj, summ, ctx_log, name, side, gs.grasped(side) if gs else "",
                                 list(bmeta.get("place_steps") or []), list(bmeta.get("release_steps") or []),
                                 harness=harness,
                                 mass_kg=(harness.get("objects", {}).get(name, {}) or {}).get("mass_kg"),
                                 rod_axis=api.lying_rod_axis(entry) if used == "catalog" else None)
        except Exception as e:                              # noqa: BLE001
            bench_m = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=6)}
    thumb = ex.ctx.blackboard.get("thumb_stats") if ex is not None else None
    rec["run"] = run
    rec["steps"] = (harness or {}).get("steps") or {k: {"status": v.get("status")} for k, v in summ.items()}
    rec["fail"] = (harness or {}).get("fail")
    rec["metrics"] = bench_m
    rec["harness"] = {k: harness.get(k) for k in ("objects", "contacts", "grip", "non_object_contacts",
                                                  "self_penetration", "joint_margins", "smoothness",
                                                  "hand_speed_max_mps", "marks") if k in harness}
    rec["thumb_stats"] = thumb
    rec["stage_reached"] = bench_m.get("stage_reached")
    rec["stage_index"] = bench_m.get("stage_index", 0)
    rec["held"], rec["success"] = outcome(bench_m, mode, rec["audit"], err)
    if err and str(err).lower().startswith("stance lost"):          # the standing body lost its balance
        import re
        m_ = re.search(r"stance lost[:\s]*([a-z_]+)?.*?t\s*=?\s*([0-9.]+)", str(err).lower())
        rec["stance_lost"] = {"kind": (m_.group(1) if m_ else None),
                              "t": (float(m_.group(2)) if m_ and m_.group(2) else None), "error": str(err)[:200]}
    if pol.not_applicable:
        rec["stage_reached"], rec["stage_index"] = "n/a", 0
    if rp is not None:
        try:
            rec["replay"] = rp.save(Path(replay_dir) if replay_dir else out / "replay", f"{name}_{family}_{side}_s{seed}",
                                    f"{name}: {family} ({side}), seed {seed}",
                                    {"demonstrates": f"grasp bench trial, stage reached {rec['stage_reached']}"})
        except Exception as e:                              # noqa: BLE001
            rec["replay"] = {"error": f"{type(e).__name__}: {e}"}
    run["wall_s"] = round(time.perf_counter() - wall0, 1)
    (out / "trial.json").write_text(json.dumps(rec, indent=1, default=_js))
    (out / "plan_log.json").write_text(json.dumps({"steps": summ, "log": ctx_log[:3000]}, default=_js))
    for f in ("scene.xml",) + (() if keep_log else ("log.npz", "log_meta.json", "constants.json")):
        try:
            (out / f).unlink()
        except OSError:
            pass
    log(line(rec))
    return rec


def outcome(bench_m: dict, mode: str, audit: dict | None, err) -> tuple[bool, bool]:
    """(held, success) from the stage CHAIN: success = every stage up to and including `released` passed (a dropped
    object that happens to land at its start is not a success: 2026-11-14), the audit OK and no runner
    error; held = the chain reached `shaken` (fixtures: `closed`)."""
    from .metrics import ACTUATE_STAGES, STAGES
    stg = (bench_m or {}).get("stages") or {}
    order = ACTUATE_STAGES if mode == "actuate" else STAGES
    upto = lambda last: all(stg.get(s) for s in order[:order.index(last) + 1])
    held = upto("closed" if mode == "actuate" else "shaken")
    a = audit or {}
    audit_pass = bool(a.get("ok")) or (a.get("available") is False and a.get("ok") is None)   # unavailable: recorded
    return bool(held), bool(upto("released") and audit_pass and not err)


def _round(x, n):
    return None if x is None else round(float(x), n)


def line(rec: dict) -> str:
    m = rec.get("metrics") or {}
    if rec.get("not_applicable"):
        return (f"[grasp] {rec['object']} {rec['family']} {rec['side']} s{rec['seed']}: n/a ({rec['not_applicable'][:120]})")
    gl = (m.get("grip_load") or {}).get("median")
    bw = m.get("bench_window") or {}
    err = (rec.get("run") or {}).get("error")
    return (f"[grasp] {rec['object']}{'@' + rec['variant'] if rec.get('variant') else ''} {rec['family']} "
            f"{rec['side']} s{rec['seed']} ({rec.get('split')}): "
            f"{'SUCCESS' if rec.get('success') else 'fail'} stage {rec.get('stage_reached')} "
            f"lift {m.get('lift_max_mm')} mm slip {bw.get('slip_mm_max')} mm grip/load {gl} audit "
            f"{(rec.get('audit') or {}).get('ok')}"
            + (f" | fail {rec['fail']['step']}: {str(rec['fail'].get('note'))[:90]}" if rec.get("fail") else "")
            + (f" | error {str(err)[:200]}" if err else "")
            + f" | wall {(rec.get('run') or {}).get('wall_s')} s")


# ---- many trials ---------------------------------------------------------------------------------------------------
def _init_worker():
    try:
        os.nice(10)
    except OSError:
        pass


def _job(args) -> dict:
    obj, family, side, seed, out, kw = args
    try:
        rec = run_trial(obj, family, side, seed, Path(out), log=lambda *a: None, **kw)
        return json.loads(json.dumps(rec, default=_js))      # plain data across the process boundary (a family's meta
                                                              # may hold callables, which do not pickle)
    except Exception as e:                                  # noqa: BLE001
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "error.txt").write_text(traceback.format_exc())
        name = obj["name"] if isinstance(obj, dict) else obj
        return {"object": name, "family": family, "side": side, "seed": seed, "split": api.split_of(seed),
                "success": False, "stage_index": 0, "run": {"error": f"{type(e).__name__}: {e}"}, "out": str(out)}


def run_trials(jobs: list[tuple], run: str, n_jobs: int = MAX_JOBS, root: Path | None = None, log=print,
               skip_done: bool = False, **kw) -> list[dict]:
    """jobs: (object, family, side, seed[, tune[, variant]]); results under <root or RESULTS>/<run>/<object>[@variant]/...
    Spawned processes (at most
    MAX_JOBS), niced +10, single-threaded BLAS. skip_done: reuse an existing trial.json (resume a matrix)."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    root = Path(root) if root is not None else RESULTS
    args, done = [], []
    for j in jobs:
        obj, family, side, seed = j[:4]
        tune = j[4] if len(j) > 4 else None
        variant = j[5] if len(j) > 5 else kw.get("variant")
        name = obj["name"] if isinstance(obj, dict) else obj
        folder = (f"{name}@{variant}" if variant else name) + ("+standing" if kw.get("posture") == "standing" else "")
        out = root / run / folder / family / side / f"seed{seed}"      # standing rows never collide with seated ones
        if skip_done and (out / "trial.json").exists():
            try:
                done.append(json.loads((out / "trial.json").read_text()))
                continue
            except Exception:                               # noqa: BLE001
                pass
        args.append((obj, family, side, seed, str(out), {**kw, "tune": tune, "variant": variant}))
    n = max(1, min(int(n_jobs), MAX_JOBS, len(args) or 1))
    res = list(done)
    if not args:
        return res
    if n == 1:
        for a in args:
            r = _job(a)
            log(line(r) if "metrics" in r else str(r))
            res.append(r)
        return res
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(n, initializer=_init_worker) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, args)):
            log(f"[{i + 1}/{len(args)}] " + (line(r) if "metrics" in r else f"[grasp] {r.get('object')} "
                f"{r.get('family')} {r.get('side')} s{r.get('seed')}: error {(r.get('run') or {}).get('error')}"))
            sys.stdout.flush()
            res.append(r)
    return res


def parse_seeds(s: str | None) -> list[int]:
    """'1-8' / '1,3,5' / 'tuned' / 'held_out' / 'all' -> seeds."""
    if not s:
        return list(api.TUNED_SEEDS)
    s = str(s).strip()
    if s.lower() in ("none", "-"):
        return []
    if s == "tuned":
        return list(api.TUNED_SEEDS)
    if s in ("held_out", "heldout", "held-out"):
        return list(api.HELD_OUT_SEEDS)
    if s == "all":
        return list(api.TUNED_SEEDS) + list(api.HELD_OUT_SEEDS)
    out = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out
