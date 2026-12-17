"""Object library interface. Every scene element (furniture, props, fills) is built by a registered builder that
returns ObjectParts: MJCF fragments plus the names, constants and runtime hooks the scene composer needs.

    @register("cup")
    def build_cup(name: str, params: dict, ctx: BuildContext) -> ObjectParts: ...

The composer (hoigenbench.sim.scene) concatenates fragments into one MJCF with the subject's body, compiles it,
binds hooks, and merges `constants` into constants.json under constants["objects"][<logged object name>].
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

REGISTRY: dict[str, Callable[..., "ObjectParts"]] = {}


def register(type_name: str):
    def deco(fn):
        REGISTRY[type_name] = fn
        return fn
    return deco


@dataclass
class BuildContext:
    """What a builder may know about the scene when it is built."""
    table_top_z: float | None = None                 # world z of the table top (None while building the table)
    table_polygon: list[list[float]] | None = None   # table top outline, [[x, y], ...] counter-clockwise
    pos: np.ndarray | None = None                    # world position of the object's base frame (resolved from
                                                     # `pos` or `on_table` in task.yaml)
    quat: np.ndarray | None = None                   # wxyz, default identity
    rng: np.random.Generator | None = None


class Hook:
    """Runtime behaviour MJCF cannot express (e.g. a thread that engages and disengages). All methods optional."""

    def bind(self, model, data) -> None:             # after compile: resolve ids
        pass

    def reset(self, model, data) -> None:            # after the initial state is set, before the first step
        pass

    def before_step(self, model, data) -> None:      # before every physics step (mj_step)
        pass

    def after_step(self, model, data) -> None:       # after every physics step
        pass

    def extra(self, model, data) -> dict[str, Any]:  # once per logged frame -> log arrays extra/<key>
        return {}

    def constraint_contacts(self, model, data) -> list[tuple[str, str, float, np.ndarray, np.ndarray]]:
        """Constraint 'contacts' to log as contacts: (entity_a, entity_b, force_N, point_xyz, normal_a_to_b)."""
        return []

    # snapshots (hoigenbench.sim.env.Env.save_snapshot / restore): everything the hook keeps between physics steps
    # that is not in MuJoCo's integration state, including model fields it changes at runtime. JSON-serialisable
    # (lists, floats, bools, None): floats round-trip exactly, so a restored run continues bit for bit.
    def get_state(self, model, data) -> dict[str, Any]:
        return {}

    def set_state(self, model, data, state: dict[str, Any]) -> None:   # after bind + reset and MuJoCo's state
        pass


@dataclass
class ObjectParts:
    name: str
    assets: str = ""        # children of <asset>
    worldbody: str = ""     # children of <worldbody> (bodies placed in world coordinates)
    contact: str = ""       # children of <contact> (exclude / pair)
    equality: str = ""      # children of <equality>
    deformable: str = ""    # children of <deformable> (raw <flex> / <skin>: a flex with per-vertex bodies built by the
                            # builder itself, e.g. cloth_graded); emitted only when some part has one
    sensor: str = ""        # children of <sensor>
    # entity name -> MuJoCo body names forming that entity in the contact log, e.g.
    # {"bottle": ["bottle"], "cap": ["cap"], "water": ["water_p000", ...]}
    entities: dict[str, list[str]] = field(default_factory=dict)
    # logged object name -> MuJoCo body whose frame is logged in obj_pos/obj_quat (z = the object's up axis)
    object_frames: dict[str, str] = field(default_factory=dict)
    # MuJoCo body names of particles, logged (in this order) in log["particles"]
    particles: list[str] = field(default_factory=list)
    # bodies whose contacts with each other are not logged (particle-particle)
    unlogged_self_contacts: list[str] = field(default_factory=list)
    # logged object name -> constants dict (CONTRACT.md section 4); top-level keys (e.g. "table", "particles")
    # may be given under the reserved key "_top"
    constants: dict[str, Any] = field(default_factory=dict)
    hooks: list[Hook] = field(default_factory=list)
    # initial qpos for free joints etc., applied by the composer after compile: joint name -> qpos values
    init_qpos: dict[str, list[float]] = field(default_factory=dict)
    # data files read at build time (absolute paths; 2026-11-27). The init-state cache key (env.init_cache_key)
    # hashes their contents, so a re-made file under an unchanged task.yaml gets a fresh start. build() fills it from
    # note_data_file() calls; a builder may also list paths here itself.
    data_files: list[str] = field(default_factory=list)


_DATA_READS: list[str] | None = None        # the files noted during the current build() (None outside a build)


def note_data_file(path) -> None:
    """Declare a data file read while building an object (from a builder or a helper it calls): its contents shape the
    start state, so the init-state cache key hashes it (ObjectParts.data_files)."""
    from pathlib import Path
    if _DATA_READS is not None:
        _DATA_READS.append(str(Path(path).resolve()))


def build(type_name: str, name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    global _DATA_READS
    if type_name not in REGISTRY:
        raise KeyError(f"unknown object type {type_name!r}; known: {sorted(REGISTRY)}")
    prev, _DATA_READS = _DATA_READS, []
    try:
        parts = REGISTRY[type_name](name, params, ctx)
    finally:
        reads, _DATA_READS = _DATA_READS, prev
    if reads:
        parts.data_files = list(dict.fromkeys([*parts.data_files, *reads]))
        if prev is not None:                    # a builder that builds another type: the outer object read it too
            prev.extend(reads)
    return parts
