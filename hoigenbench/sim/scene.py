"""Scene composer: a task.yaml -> one MJCF (body + furniture + objects), compiled, posed, with the entity map and
constants.json (CONTRACT.md sections 4-6).

    scene = build_scene(load_task("drink_water"))                         # full scene
    scene = build_scene(task, overrides={"scene": {"objects": []}})        # variant (deep-merged into task.yaml)
    scene.model, scene.xml, scene.constants, scene.entities, scene.hooks, scene.summary()
    qpos, qvel, ctrl = scene.initial_state()                              # posed + settled (cached)

Composition order: furniture (table first, so objects know the table top), then the body, then objects. The body's
initial pose comes from hoigenbench.sim.poses (task.yaml `initial_pose`); link pairs that overlap in that pose are
excluded from collision (the rigid hulls of e.g. the upper arm and chest interpenetrate when the arms hang down).

Body options (task.yaml, all optional):
    subject: {set: clinicians, version: v2, id: c000, strength: {right: 1.0, left: 1.0}}   # per-side cap scale
    body: {hand: v1 | v2, pads: off | on}       # v2 = hoigenbench.sim.hand, pads = hoigenbench.sim.pads (v2 only)
    body: {limits: soft | stiff | v3, colliders: hull | capsule, contact: v2 | v3, selfcol: v2 | v3}   # body v3
    body: {preset: v2 | v3, ...}                # body.BODY_PRESETS, explicit keys on top (body.resolve_body)
    body: {stance: standing, sway: on}          # standing body (hoigenbench.sim.stance; initial pose "standing",
                                                # task.yaml initial_pose_args: {feet_xy: [x, y]})
The defaults are DEFAULT_BODY. An override whose `body:` names a preset replaces task.yaml's block (body.merge_body).
"""
from __future__ import annotations

import copy
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from . import body as body_mod
from .objects import base as objbase
from .objects.base import BuildContext, ObjectParts

IMPORT_ERRORS: dict[str, str] = {}
DEFAULT_BODY = {"hand": "v1", "pads": "off"}


def refuse_body_extra() -> None:
    """HGB_BODY_EXTRA is gone (2026-11-13).
    It was a development hook that put body keys on top of every scene built in the process, so a run's own labels
    (cup_of_water's variant, its metrics.json `body`) did not say what body ran, and it would have changed an official
    `hgb run` / `hgb agent` scene silently. Pass body options through the task overrides instead (build_scene(task,
    {"body": {...}}); the rigs' own options: dynamics --body KEY=VALUE, functional --variants smplx_v3+KEY=VALUE, the ADL
    harnesses' --body JSON). Set, it is now an error rather than ignored, so a script that relied on it cannot run on
    the wrong body without noticing."""
    import os
    if os.environ.get("HGB_BODY_EXTRA", "").strip():
        raise RuntimeError("HGB_BODY_EXTRA was removed (it changed every scene without recording it): pass the body "
                           "options through the task overrides, e.g. build_scene(task, {'body': {'preset': 'v3', "
                           "'impedance': 'v4'}}), and unset HGB_BODY_EXTRA")


# The original builder modules, in their old order. Their registrations come first and win: a module
# found later may ADD object types but never replace one of these (drink_water's / tv_remote's scene XML stays the same).
# shoe: the shoe-rack probe's builder (ADL-071); remote, tv: ADL-096; grasp_object: the grasp bench's catalog
# builder, fixtures: test fixtures
CORE_BUILDERS = ("furniture", "bottle", "cup", "particles", "shoe", "remote", "tv", "grasp_object", "fixtures")
NOT_BUILDERS = frozenset({"base"})          # + every module whose name starts with "_" (helpers: _geom, _standalone)
DISCOVERED_BUILDERS: list[str] = []         # modules found in hoigenbench/sim/objects/ and imported
REGISTRY_CONFLICTS: dict[str, str] = {}     # type name -> "module: kept <first module>" for a refused re-registration


def _import_builder(mod: str) -> None:
    import importlib
    name = f"hoigenbench.sim.objects.{mod}"
    try:
        importlib.import_module(name)
        IMPORT_ERRORS.pop(mod, None)
    except ModuleNotFoundError as e:
        if e.name != name:
            IMPORT_ERRORS[mod] = f"{type(e).__name__}: {e}"
    except Exception as e:  # a broken module (e.g. mid-edit) must not break scenes that do not use it
        IMPORT_ERRORS[mod] = f"{type(e).__name__}: {e}"


def _import_builders() -> None:
    """Import every builder module so its @register types exist: CORE_BUILDERS first (in order), then every other
    module of hoigenbench/sim/objects/ in name order (authors add builders as new files, never editing this
    file). A module that fails to import is recorded in IMPORT_ERRORS and skipped. The first registration of a type
    name wins: a later module that registers an existing name is undone and recorded in REGISTRY_CONFLICTS."""
    import pkgutil

    from . import objects as objects_pkg
    for mod in CORE_BUILDERS:
        _import_builder(mod)
    found = sorted(m.name for m in pkgutil.iter_modules(objects_pkg.__path__)
                   if not m.ispkg and not m.name.startswith("_") and m.name not in NOT_BUILDERS
                   and m.name not in CORE_BUILDERS)
    for mod in found:
        before = dict(objbase.REGISTRY)
        _import_builder(mod)
        for k, fn in before.items():
            if objbase.REGISTRY.get(k) is not fn:
                REGISTRY_CONFLICTS[k] = f"{mod}: refused, kept {getattr(fn, '__module__', '?')}"
                objbase.REGISTRY[k] = fn
        if mod not in DISCOVERED_BUILDERS and mod not in IMPORT_ERRORS:
            DISCOVERED_BUILDERS.append(mod)


# MuJoCo <option> attributes every scene gets; task.yaml may override them under `physics:`. CG, not Newton: Newton
# factorises an nv x nv Hessian, > 100 ms/step with 600 free particles (nv ~ 3700). Grasp: see tests/test_sim_grasp.py.
PHYSICS_DEFAULTS = {"integrator": "implicitfast", "solver": "CG", "iterations": 100, "ls_iterations": 50,
                    "tolerance": 1e-8, "cone": "elliptic", "impratio": 10, "noslip_iterations": 0}

CAMERAS = {
    # name: (pos, target, fovy)  world frame: subject at y ~ -0.3 facing +y, table top z 0.74 over y in [0, 0.8]
    "cam_front": ((0.0, 1.75, 1.40), (0.0, -0.15, 0.85), 45),
    "cam_side": ((1.75, -0.05, 1.15), (0.0, -0.05, 0.80), 45),
    "cam_top": ((0.0, -0.02, 2.70), (0.0, -0.02, 0.0), 45),
    "cam_hands": ((0.22, 0.88, 1.24), (-0.02, 0.10, 0.80), 40),
}


def look_at(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """MuJoCo camera xyaxes for a camera at `pos` looking at `target`."""
    pos, target, up = (np.asarray(v, float) for v in (pos, target, up))
    f = target - pos
    f /= np.linalg.norm(f)
    if abs(f @ up) > 0.999:  # looking straight down/up: image up = world +y
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return np.concatenate([x, y])


def _f(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.atleast_1d(v))


def _deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def merged_spec(task, overrides: dict | None) -> dict:
    """task.yaml with `overrides` deep-merged (lists replace). Scene keys (furniture, objects) may be given at the
    top level of `overrides` as a shortcut."""
    spec = copy.deepcopy(task.spec)
    ov = copy.deepcopy(overrides or {})
    for k in ("furniture", "objects"):
        if k in ov:
            ov.setdefault("scene", {})[k] = ov.pop(k)
    out = _deep_merge(spec, ov)
    if isinstance(ov.get("body"), dict):          # a body preset in the override replaces task.yaml's body block
        out["body"] = body_mod.merge_body(spec.get("body"), ov["body"])
    return out


@dataclass
class Scene:
    task_id: str
    spec: dict
    xml: str
    model: mujoco.MjModel
    body: body_mod.Body
    parts: list[ObjectParts]
    constants: dict
    entities: list[str]
    geom_entity: np.ndarray          # (ngeom,) entity index, -1 = not logged
    geom_group: np.ndarray           # (ngeom,) unlogged-self-contact group (particles), -1 = none
    hooks: list
    link_names: list[str]
    link_body: np.ndarray            # (L,) MuJoCo body ids
    link_parents: list[int]
    joint_names: list[str]
    joint_qadr: np.ndarray           # (J,) qpos addresses of the hinges
    joint_dadr: np.ndarray           # (J,) dof addresses
    joint_ranges: np.ndarray         # (J, 2)
    actuator_names: list[str]
    kp: np.ndarray
    kv: np.ndarray
    forcerange: np.ndarray           # (nu, 2)
    ctrlrange: np.ndarray            # (nu, 2)
    actuator_joint: np.ndarray       # (nu,) index into joint_names (-1 for a tendon actuator)
    actuator_meta: list[dict]        # per actuator: name, kind, target, range, kp, kv, caps, group, grip channel
    tendon_act: np.ndarray           # (n_tendon_act,) actuator indices of the tendon actuators
    tendon_id: np.ndarray            # (n_tendon_act,) their tendon ids
    object_names: list[str]
    object_body: np.ndarray          # (O,) body ids of the logged frames
    particle_body: np.ndarray        # (N,) body ids
    particle_entity: str | None
    root_qadr: int
    root_dof: np.ndarray
    pose_qpos: np.ndarray            # (nq,) the posed state before settling
    init_ctrl: np.ndarray            # (nu,) PD targets that hold the pose
    pose_info: dict = field(default_factory=dict)
    build_time_s: float = 0.0
    _settled: tuple | None = None
    # object-owned actuators (e.g. adhesive patches): appended after the body's actuators, set once at
    # reset from the builder's declared constant ctrl, never part of the policy's action vector. actuator_names, kp,
    # kv, forcerange, ctrlrange, actuator_joint and init_ctrl above cover the body's actuators only (n_body_u).
    n_body_u: int = -1                         # -1: no object actuators (= model.nu)
    object_actuator_names: list = field(default_factory=list)
    object_ctrl: np.ndarray | None = None      # (model.nu - n_body_u,) their constant ctrl

    def ctrl_full(self, body_ctrl: np.ndarray) -> np.ndarray:
        """The model's ctrl vector for a body ctrl vector: the body's values + the object actuators' constants (with no
        object actuators: body_ctrl itself)."""
        if not self.object_actuator_names:
            return body_ctrl
        return np.concatenate([np.asarray(body_ctrl, float), self.object_ctrl])

    @property
    def data_files(self) -> list[str]:
        """The data files the object builders read (ObjectParts.data_files, sorted): env.init_cache_key hashes their
        contents (2026-11-27)."""
        return sorted({str(f) for p in self.parts for f in getattr(p, "data_files", ())})

    # ------------------------------------------------------------------------------------------------------------
    def entity_index(self, name: str) -> int:
        return self.entities.index(name)

    def initial_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(qpos, qvel, ctrl): the pose settled under gravity with the PD holding it (hoigenbench.sim.env
        .initial_state; cached in memory and on disk)."""
        if self._settled is None:
            from .env import initial_state

            self._settled = initial_state(self)
        return self._settled

    def summary(self) -> dict[str, Any]:
        m = self.model
        return {
            "task": self.task_id,
            "subject": self.constants["subject"],
            "initial_pose": self.spec.get("initial_pose"),
            "timestep": m.opt.timestep,
            "nbody": m.nbody, "ngeom": m.ngeom, "njnt": m.njnt, "nq": m.nq, "nv": m.nv, "nu": m.nu,
            "n_links": len(self.link_names), "n_joints": len(self.joint_names),
            "hand": self.body.hand, "pads": self.body.pads, "strength": self.body.strength,
            "n_tendon_actuators": int(len(self.tendon_act)), "n_pads": len(self.body.pad_bodies),
            "entities": self.entities,
            "objects": self.object_names,
            "n_particles": int(len(self.particle_body)),
            "particle_entity": self.particle_entity,
            "cameras": list(CAMERAS),
            "excluded_pairs": len(self.body.excludes),
            "pose": {k: v for k, v in self.pose_info.items() if not isinstance(v, np.ndarray)},
            "import_errors": dict(IMPORT_ERRORS),
            "build_time_s": round(self.build_time_s, 3),
        }


# ---------------------------------------------------------------------------------------------------------------
def _seat_tissue_pairs(body: body_mod.Body, parts: list[ObjectParts]) -> str:
    """Contact v3's seated soft tissue: pelvis / thigh colliders x every chair's seat pan (geoms named <chair>_seat,
    objects.furniture), as explicit pairs (contact_model.seat_tissue_pairs_xml); "" under contact v2."""
    import re
    from . import contact_model
    seats = [n for p in parts for n in re.findall(r'<geom name="([^"]+_seat)"', p.worldbody)]
    return contact_model.seat_tissue_pairs_xml((body.options or {}).get("contact"), body.body_xml, seats)


def _skin_table_pairs(body: body_mod.Body, parts: list[ObjectParts]) -> str:
    """Contact v3's forearm / upper-arm skin x every table top (geom <table>_top of a part declaring a table in its
    constants), as explicit pairs calibrated for a static support (contact_model.skin_table_pairs_xml); "" under v2."""
    from . import contact_model
    tops = []
    for p in parts:
        ent = (((p.constants or {}).get("_top") or {}).get("table") or {}).get("entity")
        if ent and f'<geom name="{ent}_top"' in p.worldbody:
            tops.append(f"{ent}_top")
    return contact_model.skin_table_pairs_xml((body.options or {}).get("contact"), body.body_xml, tops)


def _skin_material_pairs(body: body_mod.Body, parts: list[ObjectParts]) -> str:
    """Contact v3 with contact_model.MATERIAL_FRICTION (off by default): skin x object pairs with the object material's
    friction factor (contact_model.skin_material_pairs_xml); "" when off."""
    from . import contact_model
    return contact_model.skin_material_pairs_xml((body.options or {}).get("contact"), body.body_xml,
                                                 getattr(body, "pad_parts", None), parts)


def _skin_material_custom(body: body_mod.Body, parts: list[ObjectParts]) -> str:
    from . import contact_model
    return contact_model.skin_material_custom_xml((body.options or {}).get("contact"), parts)


def _object_actuator_xml(parts: list[ObjectParts]) -> str:
    """Object-owned actuators: a builder declares them as attributes of its ObjectParts, `actuator` (MJCF
    children of <actuator>) and `actuator_ctrl` ({actuator name: constant ctrl}); "" when no part has any, so the XML of
    every scene without them is unchanged. They come after the body's actuators."""
    return "".join(getattr(p, "actuator", "") or "" for p in parts)


def _object_actuator_custom(body: body_mod.Body, parts: list[ObjectParts]) -> str:
    """<numeric hgb_body_nu> (how many actuators are the body's: body.body_nu) when object actuators exist, else ""."""
    if not _object_actuator_xml(parts):
        return ""
    return f'<numeric name="hgb_body_nu" data="{len(body.actuator_names)}"/>'


def _deformable_xml(parts: list[ObjectParts]) -> str:
    """<deformable> with the parts' raw flexes, or "" (no section at all: scenes without one keep their XML bytes)."""
    d = "".join(getattr(p, "deformable", "") or "" for p in parts)
    return f"\n  <deformable>{d}</deformable>" if d else ""


def _compose(task_id: str, spec: dict, body: body_mod.Body, parts: list[ObjectParts], memory: str | None) -> str:
    ep = {"sim_dt": 0.002, **spec.get("episode", {})}
    phys = {**PHYSICS_DEFAULTS, **spec.get("physics", {})}
    opt = " ".join(f'{k}="{v}"' for k, v in phys.items())
    cams = []
    for name, (pos, target, fovy) in CAMERAS.items():
        cams.append(f'<camera name="{name}" pos="{_f(pos)}" xyaxes="{_f(look_at(pos, target))}" fovy="{fovy}"/>')
    size = f'<size memory="{memory}"/>' if memory else ""
    try:
        from ..report.render import visual_xml
        vis = visual_xml(floor=False)
    except Exception:
        vis = {"visual": '<global offwidth="1920" offheight="1080"/><quality shadowsize="4096"/>'
                         '<headlight ambient="0.35 0.35 0.35" diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1"/>'
                         '<map znear="0.01" zfar="50"/>',
               "asset": '<texture name="hgb_floor" type="2d" builtin="checker" rgb1="0.82 0.82 0.80" '
                        'rgb2="0.72 0.72 0.70" width="512" height="512"/><texture name="hgb_sky" type="skybox" '
                        'builtin="gradient" rgb1="0.93 0.95 0.98" rgb2="0.75 0.80 0.88" width="256" height="256"/>'
                        '<material name="hgb_floor" texture="hgb_floor" texrepeat="2 2" texuniform="true" '
                        'reflectance="0.05"/>',
               "worldbody": '<light name="hgb_key" pos="1.2 -1.6 3.2" dir="-0.35 0.5 -1" diffuse="0.6 0.6 0.6" '
                            'castshadow="true"/><light name="hgb_fill" pos="-1.5 1.5 2.6" dir="0.45 -0.45 -1" '
                            'diffuse="0.3 0.3 0.3" castshadow="false"/>'}
    return f"""<mujoco model="hgb_{task_id}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{float(ep['sim_dt']):.6g}" {opt}/>
  {size}
  <default>
    {body.default_xml}
  </default>
  <custom>
    {body.custom_xml}{body.pad_parts.custom_xml if getattr(body, "pad_parts", None) is not None else ""}{_skin_material_custom(body, parts)}{_object_actuator_custom(body, parts)}
  </custom>
  <visual>
    {vis["visual"]}
  </visual>
  <asset>
    {vis["asset"]}
    {body.assets_xml}
    {"".join(p.assets for p in parts)}
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.05" material="hgb_floor" condim="3" friction="1.0 0.005 0.0001"/>
    {vis["worldbody"]}
    {"".join(cams)}
    {body.body_xml}
    {"".join(p.worldbody for p in parts)}
  </worldbody>{_deformable_xml(parts)}
  <contact>
    {body.contact_xml}
    {_seat_tissue_pairs(body, parts)}{_skin_table_pairs(body, parts)}{_skin_material_pairs(body, parts)}
    {"".join(p.contact for p in parts)}
  </contact>
  <tendon>
    {body.tendon_xml}
  </tendon>
  <equality>
    {body.equality_xml}
    {"".join(p.equality for p in parts)}
  </equality>
  <actuator>
    {body.actuator_xml}{_object_actuator_xml(parts)}
  </actuator>
  <sensor>
    {"".join(p.sensor for p in parts)}
  </sensor>
</mujoco>
"""


def _entity_map(model: mujoco.MjModel, link_names: list[str], parts: list[ObjectParts],
                body_entities: dict[str, str] | None = None):
    """Entities = links + objects' entities + floor; geoms map to the entity of their body or nearest mapped ancestor.
    `body_entities`: non-link bodies of the subject mapped to a link entity (v2 metacarpals -> {Side}Hand, pads ->
    their anchor's entity)."""
    entities = list(link_names)
    body_ent: dict[str, int] = {n: i for i, n in enumerate(link_names)}
    for b, ent in (body_entities or {}).items():
        if ent in body_ent:
            body_ent[b] = body_ent[ent]
    for p in parts:
        for ent, bodies in p.entities.items():
            if ent in entities:
                raise ValueError(f"entity {ent!r} defined twice")
            entities.append(ent)
            for b in bodies:
                body_ent[b] = len(entities) - 1
    entities.append("floor")
    floor = len(entities) - 1
    # body id -> entity (nearest mapped ancestor)
    b_ent = np.full(model.nbody, -1, dtype=np.int64)
    for b in range(1, model.nbody):
        a = b
        while a > 0:
            e = body_ent.get(model.body(a).name)
            if e is not None:
                b_ent[b] = e
                break
            a = model.body_parentid[a]
    geom_entity = b_ent[model.geom_bodyid].copy()
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == 0:
            geom_entity[g] = floor if model.geom(g).name == "floor" else -1
    geom_group = np.full(model.ngeom, -1, dtype=np.int64)
    for k, p in enumerate(parts):
        if p.unlogged_self_contacts:
            ids = [model.body(n).id for n in p.unlogged_self_contacts]
            geom_group[np.isin(model.geom_bodyid, ids)] = k
    return entities, geom_entity, geom_group


def _resolve_pos(item: dict, ctx_table: tuple) -> tuple[np.ndarray | None, np.ndarray | None]:
    z_top = ctx_table[0]
    pos = None
    if "on_table" in item:
        if z_top is None:
            raise ValueError(f"object {item['name']!r} uses on_table but the scene has no table")
        xy = item["on_table"]
        pos = np.array([float(xy[0]), float(xy[1]), float(z_top)])
    elif "pos" in item:
        pos = np.asarray(item["pos"], float)
    quat = None
    if "quat" in item:
        quat = np.asarray(item["quat"], float)
    elif "yaw_deg" in item:
        a = np.deg2rad(float(item["yaw_deg"])) / 2
        quat = np.array([np.cos(a), 0, 0, np.sin(a)])
    return pos, quat


def _build_part(item: dict, ctx: BuildContext, task_id: str) -> ObjectParts:
    kind = item.get("type")
    if kind not in objbase.REGISTRY:
        hint = f" (import errors: {IMPORT_ERRORS})" if IMPORT_ERRORS else ""
        raise ValueError(f"task {task_id}: scene item {item.get('name')!r} has unknown type {kind!r}; registered "
                         f"types: {sorted(objbase.REGISTRY)}{hint}")
    return objbase.build(kind, item["name"], dict(item.get("params", {})), ctx)


def build_scene(task, overrides: dict | None = None, pose: str | None = None) -> Scene:
    """Compose, compile and pose a task's scene. `overrides` is deep-merged into task.yaml."""
    t0 = time.perf_counter()
    _import_builders()
    from . import poses

    spec = merged_spec(task, overrides)
    task_id = spec.get("id", getattr(task, "id", "task"))
    scene_spec = spec.get("scene", {})
    seed = int(spec.get("episode", {}).get("seed", 0))
    rng = np.random.default_rng(seed)

    furniture = list(scene_spec.get("furniture", []))
    furniture.sort(key=lambda it: 0 if it.get("type") == "table" else 1)
    parts: list[ObjectParts] = []
    table_z, table_poly = None, None
    for it in furniture:
        pos, quat = _resolve_pos(it, (table_z, table_poly))
        ctx = BuildContext(table_top_z=table_z, table_polygon=table_poly, pos=pos, quat=quat, rng=rng)
        p = _build_part(it, ctx, task_id)
        parts.append(p)
        tc = p.constants.get("_top", {}).get("table")
        if tc is not None:
            table_z, table_poly = tc["z_top"], tc["polygon"]
    for it in scene_spec.get("objects", []) or []:
        pos, quat = _resolve_pos(it, (table_z, table_poly))
        ctx = BuildContext(table_top_z=table_z, table_polygon=table_poly, pos=pos, quat=quat, rng=rng)
        parts.append(_build_part(it, ctx, task_id))

    top: dict[str, Any] = {}
    objects_const: dict[str, Any] = {}
    for p in parts:
        for k, v in p.constants.items():
            if k == "_top":
                top.update(v)
            else:
                objects_const[k] = v

    subject = {**body_mod.DEFAULT_SUBJECT, **spec.get("subject", {})}
    spec_body = body_mod.resolve_body(spec.get("body"))     # preset expanded, explicit keys on top
    refuse_body_extra()                                     # the removed dev hook HGB_BODY_EXTRA: an error if set
    hand, pads = body_mod.hand_option({**DEFAULT_BODY, **spec_body})
    from .hand import default_limits
    from .hand import LIMIT_CHOICES
    limits = str(spec_body.get("limits") or default_limits()).lower()
    if limits not in LIMIT_CHOICES:
        raise ValueError(f"body.limits must be one of {LIMIT_CHOICES}, not {limits!r}")
    options = body_mod.body_options(spec_body)
    noslip = int({**PHYSICS_DEFAULTS, **spec.get("physics", {})}.get("noslip_iterations") or 0)
    if options["contact"] == "v3" and not noslip:
        raise ValueError(f"task {task_id!r}: body.contact: v3 needs physics.noslip_iterations > 0 (drink_water uses 10): "
                         "without the noslip pass torsional friction creeps and a power grasp is dropped")
    if limits in ("stiff", "v3") and not noslip:          # v3 keeps the stiff hand limits
        import warnings
        warnings.warn(f"body.limits: {limits} without physics.noslip_iterations: the hand pads' contacts may chatter or "
                      "jam (hoigenbench/sim/hand.py, STIFF_LIMIT_SOLREF)", stacklevel=2)
    bopt = dict(hand=hand, pads=pads, strength=subject.get("strength"), limits=limits, options=options)
    if options.get("impedance") == "v4":        # impedance v4 sizes the numerical armature for the scene's step
        bopt["dt"] = float({"sim_dt": 0.002, **spec.get("episode", {})}["sim_dt"])
    pose_name = pose or spec.get("initial_pose", "seated_hands_under_table")
    pose_kw: dict = {}
    if options.get("stance") == "standing":       # standing body (hoigenbench.sim.stance): its pose
        from . import stance as _stance
        _stance.register()
        if pose is None and "initial_pose" not in spec:
            pose_name = "standing"
        pose_kw = dict(spec.get("initial_pose_args") or {})     # e.g. {feet_xy: [x, y]} (stance.standing)
    n_particles = sum(len(p.particles) for p in parts)
    memory = f"{64 + int(0.25 * n_particles)}M" if n_particles else None
    # opt-in (2026-11-22): an object may declare the arena it needs as constants[<name>]["arena_mb"] (a
    # cloth with cloth-cloth contact overflows the default arena next to the body, e.g. take_out_sweater).
    # Only scenes with such an object change; the largest declared value (or the particle rule, if larger) wins.
    arena = [float(c.get("arena_mb") or 0) for p in parts for c in p.constants.values() if isinstance(c, dict)]
    if arena and max(arena) > 0:
        memory = f"{int(max(max(arena), 64 + 0.25 * n_particles if n_particles else 0))}M"

    # pass 1: compile with the body at a placeholder root, solve the pose and find overlapping link pairs
    body = body_mod.load_body(subject, **bopt)
    xml = _compose(task_id, spec, body, parts, memory)
    model = mujoco.MjModel.from_xml_string(xml)
    pose_res = poses.solve(pose_name, model, body, top, **pose_kw)
    body = body_mod.load_body(subject, root_pos=pose_res.root_pos, root_quat=pose_res.root_quat,
                              extra_excludes=pose_res.excludes or (), selfcol_allow=pose_res.allow or None, **bopt)
    xml = _compose(task_id, spec, body, parts, memory)
    model = mujoco.MjModel.from_xml_string(xml)

    link_names = body.link_names
    link_body = np.array([model.body(n).id for n in link_names])
    joint_names = body.joint_names
    jids = np.array([model.joint(n).id for n in joint_names])
    joint_qadr = model.jnt_qposadr[jids].copy()
    joint_dadr = model.jnt_dofadr[jids].copy()
    joint_ranges = model.jnt_range[jids].copy()
    nb = len(body.actuator_names)              # the body's actuators come first; object actuators after
    all_act = [model.actuator(a).name for a in range(model.nu)]
    actuator_names = all_act[:nb]
    assert actuator_names == body.actuator_names, "actuator order differs from the body's specs"
    obj_act = all_act[nb:]
    declared = {}
    for p in parts:
        declared.update(getattr(p, "actuator_ctrl", None) or {})
    undeclared = [a for a in obj_act if a not in declared]
    if undeclared:
        raise ValueError(f"task {task_id}: object actuators {undeclared} have no declared constant ctrl (ObjectParts."
                         "actuator_ctrl): object actuators are never driven by the policy")
    jtrn = model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT
    actuator_joint = np.array([joint_names.index(model.joint(model.actuator_trnid[a, 0]).name) if jtrn[a] else -1
                               for a in range(nb)], dtype=np.int64)
    tendon_act = np.nonzero(model.actuator_trntype[:nb] == mujoco.mjtTrn.mjTRN_TENDON)[0]
    tendon_id = model.actuator_trnid[tendon_act, 0].copy()
    kp = model.actuator_gainprm[:nb, 0].copy()
    kv = -model.actuator_biasprm[:nb, 2].copy()
    entities, geom_entity, geom_group = _entity_map(model, link_names, parts, body.entity_map)

    object_names, object_body = [], []
    for p in parts:
        for oname, bname in p.object_frames.items():
            object_names.append(oname)
            object_body.append(model.body(bname).id)
    particle_body, particle_entity = [], None
    for p in parts:
        if p.particles:
            particle_body += [model.body(n).id for n in p.particles]
            pb = set(p.particles)
            for ent, bodies in p.entities.items():
                if pb & set(bodies):
                    particle_entity = ent
    # posed state
    qpos = model.qpos0.copy()
    root_qadr = int(model.jnt_qposadr[model.joint("Hips").id])
    qpos[root_qadr:root_qadr + 3] = pose_res.root_pos
    qpos[root_qadr + 3:root_qadr + 7] = pose_res.root_quat
    for n, v in pose_res.angles.items():
        qpos[joint_qadr[joint_names.index(n)]] = v
    for p in parts:
        for jn, vals in p.init_qpos.items():
            j = model.joint(jn).id
            a = model.jnt_qposadr[j]
            qpos[a:a + len(vals)] = vals
    d0 = mujoco.MjData(model)
    d0.qpos[:] = qpos
    mujoco.mj_fwdPosition(model, d0)                   # actuator_length: joint angles and tendon lengths
    init_ctrl = d0.actuator_length[:nb].copy()
    init_ctrl = np.clip(init_ctrl, model.actuator_ctrlrange[:nb, 0], model.actuator_ctrlrange[:nb, 1])

    hooks = [h for p in parts for h in p.hooks]
    constants = {
        "task": task_id,
        "world": {"up": [0, 0, 1], "subject_facing": [0, 1, 0], "gravity": float(model.opt.gravity[2])},
        **top,
        "subject": {**subject, "mass_kg": round(body.mass_kg, 3), "stature_m": round(body.stature_m, 4),
                    "strength": body.strength, "hand": body.hand, "pads": body.pads},
        "objects": objects_const,
        "cameras": list(CAMERAS),
        "initial_pose": pose_name,
        "sim": {"dt": float(model.opt.timestep), "control_hz": float(spec.get("episode", {}).get("control_hz", 60))},
    }
    if "particles" not in constants:
        constants["particles"] = None
    scene = Scene(
        task_id=task_id, spec=spec, xml=xml, model=model, body=body, parts=parts, constants=constants,
        entities=entities, geom_entity=geom_entity, geom_group=geom_group, hooks=hooks,
        link_names=link_names, link_body=link_body, link_parents=body.link_parents,
        joint_names=joint_names, joint_qadr=joint_qadr, joint_dadr=joint_dadr, joint_ranges=joint_ranges,
        actuator_names=actuator_names, kp=kp, kv=kv, forcerange=model.actuator_forcerange[:nb].copy(),
        ctrlrange=model.actuator_ctrlrange[:nb].copy(), actuator_joint=actuator_joint,
        actuator_meta=[a.meta() for a in body.actuators], tendon_act=tendon_act, tendon_id=tendon_id,
        object_names=object_names, object_body=np.array(object_body, dtype=np.int64),
        particle_body=np.array(particle_body, dtype=np.int64), particle_entity=particle_entity,
        root_qadr=root_qadr, root_dof=body_mod.root_dofs(model), pose_qpos=qpos, init_ctrl=init_ctrl,
        pose_info=pose_res.info,
        n_body_u=nb if obj_act else -1, object_actuator_names=obj_act,
        object_ctrl=np.array([float(declared[a]) for a in obj_act]) if obj_act else None,
    )
    scene.build_time_s = time.perf_counter() - t0
    return scene


def describe_error() -> str:
    return traceback.format_exc(limit=3)
