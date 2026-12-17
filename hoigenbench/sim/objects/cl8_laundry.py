"""`cl8_heap_cloth`: an a32_cloth (base cloth_graded) that starts as a settled heap read from a data file
(2026-11-21; load_washer). NEW builder: cloth_graded.py and a32_cloth.py are not edited.

Why: a laundry item starts bunched in a basket. cloth_graded supports `initial: vertices` (explicit world positions,
"e.g. a settled crumpled state computed offline with the same mesh params"), but a 400-700 vertex state does not belong
inline in task.yaml. This builder loads it from hoigenbench/sim/objects/data/<heap>.npz and refuses a file whose mesh
parameters differ from the task's (the vertex order is the mesh's, so a changed mesh would scramble the heap).

How the heap files are made (offline, NOT part of any episode): the flat item is
compiled with the same params, its centre vertex is held by a kinematic pin that lowers it in a small circle from
~0.75 m above the basket floor to ~4 cm above it (a person dropping an item into a basket), the pin is removed, and the
item settles 2.5 s under gravity, gamma and the scene's air. The final vertex positions are saved with the params.
The pin exists only in that offline script; an episode starts from the saved positions with no constraint but the
item's own edges.

Params: every a32_cloth / cloth_graded key, plus
  heap       file name in hoigenbench/sim/objects/data/ (npz with `verts` (V, 3) world m, `params` json and `ref_pos`,
             the object pos the heap was settled for); required. The heap is moved rigidly by pos - ref_pos (starts).
Constants: a32_cloth's, plus cl8 = {heap, heap_sha1, made_by}.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .a32_cloth import build_a32_cloth
from .base import BuildContext, ObjectParts, note_data_file, register

DATA = Path(__file__).resolve().parent / "data"
MESH_KEYS = ("size", "coarse", "fine", "refine", "radius", "grade")


def mesh_params(p: dict) -> dict:
    """The params that fix the vertex order (json-normalised)."""
    from .cloth_graded import DEFAULTS
    return json.loads(json.dumps({k: p.get(k, DEFAULTS[k]) for k in MESH_KEYS}))


@register("cl8_heap_cloth")
def build_cl8_heap_cloth(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = dict(params or {})
    heap = p.pop("heap", None)
    if not heap:
        raise ValueError("cl8_heap_cloth needs `heap` (an npz in hoigenbench/sim/objects/data/)")
    f = DATA / str(heap)
    raw = f.read_bytes()
    note_data_file(f)                                      # init cache key
    z = np.load(f, allow_pickle=False)
    saved = json.loads(str(z["params"]))
    want = mesh_params(p)
    if {k: saved.get(k) for k in MESH_KEYS} != want:
        raise ValueError(f"cl8_heap_cloth {name!r}: heap {heap} was made with mesh params {saved}, the task asks {want}")
    p["initial"] = "vertices"
    shift = np.zeros(3)
    if ctx.pos is not None and "ref_pos" in z.files:      # a start perturbation moves the whole heap rigidly
        shift = np.asarray(ctx.pos, float) - np.asarray(z["ref_pos"], float)
    p["vertices"] = np.asarray(z["verts"], float) + shift
    arena = p.pop("arena_mb", None)                       # 2026-12-08: opt-in MuJoCo arena (MB) for this scene (scene.py reads constants arena_mb)
    parts = build_a32_cloth(name, p, ctx)
    c = parts.constants[name]
    c["builder"] = "cl8_heap_cloth"
    if arena:
        c["arena_mb"] = float(arena)
    c["cl8"] = {"heap": str(heap), "heap_sha1": hashlib.sha1(raw).hexdigest(),
                "shift": [float(x) for x in shift],
                "made_by": "offline heap settle (pinned drop + 2.5 s settle; no pin in episodes)"}
    return parts
