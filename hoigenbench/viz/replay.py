"""Record runs headless into compact bundles for the replay page (hoigenbench/viz/viewer/index.html).

Three ways in
-------------
1. The built-in body checks (hoigenbench.viz.scenarios, open-loop plans on viz.world.World):

    .venv/bin/python -m hoigenbench.viz.replay --out results/body_v3/viewer/data/v2 [--scenarios fist,rom]
    .venv/bin/python -m hoigenbench.viz.replay --preset v3 --out results/body_v3/viewer/data/v3
    .venv/bin/python -m hoigenbench.viz.replay --subject smplx/v1_1/neutral --preset v3 \
        --out results/body_v3/smplx/viewer/data/smplx_v3            # SMPL-X: primitives only (see Licence)
    .venv/bin/python -m hoigenbench.viz.replay --body colliders=capsule --out results/body_v3/viewer/data/capsule

2. A closed-loop controller in any scene, stepped by the benchmark's own Env (hooks, particles, channels):

    from hoigenbench.sim.env import Env
    from hoigenbench.viz.replay import record_env, save_run

    env = Env(task, overrides={...})                    # e.g. the seated table scene with a cup full of water
    def policy(t, model, data, obs):                    # called once per control tick (60 Hz), t = obs["t"]
        return {"targets": ..., "grip": ..., "stiffness": ...}     # or just the (nu,) PD targets
    def metrics(t, model, data, obs):                   # optional: per-frame numbers shown as traces
        return {"cup_slip_mm": ..., "spilled": ..., "grip_N": ..., "load_N": ...}
    bundle = record_env(env, policy, seconds=12.0, name="cup_of_water_s0", title="Cup of water, seed 0",
                        group="Cup of water", metrics=metrics, frame_body="cup", contact_object=["cup"],
                        accurate="The cup rises without slipping and no water leaves it.",
                        thresholds={"cup_slip_mm": (2, 5), "spilled": (0, 5, "final")},
                        labels={"cup_slip_mm": ["Cup slip in the hand", "mm"]},
                        table=[{"label": "contacts per segment (mean, hold)", "value": "thumb 3, index 4", "unit": ""}])
    save_run(bundle, "results/body_v3/viewer/data/v2_noslip_on")   # writes <out>/<name>/ and merges index.json

3. A saved trajectory, rebuilt frame by frame with MuJoCo's forward dynamics (contacts and forces recomputed the way
   physics_step computes them: root gravcomp cancelled, angle/speed-scaled torque caps, limits-v3 passive torques):

    bundle = record_trajectory(model_or_xml_path, {"time": (T,), "qpos": (T, nq), "qvel": (T, nv), "ctrl": (T, nu),
                               "stiffness": (T, 6) opt., "grip": (T, 10) opt.}, name=..., metrics={"spilled": (T,)}, ...)
    # or from a file (a traj.npz: the arrays above, any "metric_<name>" (T,) arrays, optional "scene_xml" (str)
    # and "meta_json" (str: title / group / accurate / thresholds / labels / table / frame_body / contact_object)):
    .venv/bin/python -m hoigenbench.viz.replay --traj results/body_v3/cup/v2/0/traj.npz [--xml scene.xml] \
        --name cup_of_water_s0 --out results/body_v3/viewer/data/v2

   The trajectory is resampled to --fps (nearest sample at or after each frame time). Per-frame metrics are copied.

Bundle format
-------------
One directory per run: `bundle.json` (meta, geom table, meshes, traces, summary), `frames.bin` (little-endian float32;
`frames.blocks` in bundle.json gives each block's offset in floats) and, with particles, `particles.bin`:

    poses         T x B x 7    x y z qw qx qy qz of the B moving bodies (bundle["bodies"]) per frame, world frame
    contact_index T + 1        frame f's contacts are rows [contact_index[f], contact_index[f+1])
    contacts      Nc x 10      px py pz nx ny nz fn depth g1 g2   (point, normal (MuJoCo's contact frame x axis, from
                               g1 to g2), normal force N, penetration depth m = -dist, bundle geom indices; -1 = none).
                               Contacts that involve a particle are not stored (traces["particle_contacts"] counts them).
    pen_index     T + 1        as contact_index, for the self-penetration records
    pen           Np x 5       g1 g2 depth_mm excess_mm kind   (human geom pairs: kind 0 = a pair MuJoCo checks,
                               deeper than its selfcol-v3 allowance by > 0.3 mm (excess = beyond the allowance), 1 = an
                               excluded pair > 0.3 mm deeper than at the start (excess = growth), 2 = an excluded pair
                               overlapping > 1 mm as at the start)
    particles.bin T x N x 3    int16, little-endian: particle centres in the frame of meta.particles.frame_body (its
                               pose is in `poses`, index meta.particles.frame_index; -1 = world) in units of
                               meta.particles.scale_m (0.1 mm), clipped to +-3.27 m

Geoms: every human geom (descendants of Hips), every other body that can move (props, the cup, mocap bodies),
static bodies (furniture) and the floor. Moving geoms ("b" >= 0) are given in their body's frame, static ones
("b" = -1) in the world frame. Primitives keep MuJoCo's size convention (sphere r; capsule r, half-length; cylinder r,
half-height; box half-extents; ellipsoid radii; all along local z); convex-hull meshes (what MuJoCo collides with) are
vertex + triangle arrays, one per mesh asset. Particles are not geoms: they are drawn as instanced spheres.
`index.json` in the parent of --out lists every variant and run recorded there (merged across runs), with its group.

Licence (SMPL-X subjects)
-------------------------
SMPL-X (MPI) may not be redistributed, nor meshes derived from it, and these bundles end up on a shareable page. So a
bundle of a locally generated subject (hoigenbench.assets.GENERATED_SETS: smplx/...) is **primitives only**: every
human mesh geom (convex hulls of skin segments, a visual skin) becomes type "redacted" (no vertices; index-preserving,
so contact and penetration records keep their geom indices; the page skips it) and its mesh payload is dropped
(`redact_human_meshes`); meta "primitives_only" / "dropped_human_meshes" say so. Capsules, spheres, boxes and their
poses stay (body v3 = capsules: nothing is dropped). A bundle whose subject is unknown (record_trajectory without
`subject=`) is treated the same way if it has human meshes. SOMA-X subjects (Apache-2.0) keep their hulls.
`check_no_mesh(path)` scans bundles / a built site for any human mesh of such a subject and any skin payload
(tools/build_viewer_site.py refuses to finish a site that fails it):

    .venv/bin/python -m hoigenbench.viz.replay --check results/body_v3/site
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import mujoco
import numpy as np

from . import SCENARIO_NAMES, add_body_args, parse_body_args, parse_subject
from .world import CONTROL_HZ, Metrics, World

FPS = 30.0
CONTACT_FIELDS = ["px", "py", "pz", "nx", "ny", "nz", "fn", "depth", "g1", "g2"]
PEN_FIELDS = ["g1", "g2", "depth_mm", "excess_mm", "kind"]
TYPE_NAMES = {0: "plane", 2: "sphere", 3: "capsule", 4: "ellipsoid", 5: "cylinder", 6: "box", 7: "mesh"}
PAD_RE = re.compile(r".+_pad(_thenar|_hypothenar)?$")
PARTICLE_RE = re.compile(r".+_p\d{3,}$")             # hoigenbench.sim.objects.particles: water_p000, ...
PARTICLE_SCALE = 1e-4                                 # m per int16 unit
MAX_VISUAL_MESH_VERTS = 60000
BODY_GROUP = "Body checks"
HUMAN_GROUPS = ("body", "hand", "pad")               # _GeomTable groups of the subject's geoms
SKIN_KEYS = ("skin", "hand_skin", "skin_vertices", "vertices", "faces", "hull_colliders_v2", "capsule_colliders")
LICENCE_NOTE = ("SMPL-X subject (MPI licence: no redistribution of the model or meshes derived from it): primitive "
                "geoms and their poses only; human mesh geoms are redacted")


def _r(a, nd: int = 5) -> list:
    return [round(float(x), nd) for x in np.ravel(a)]


def _hull(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convex hull of a vertex set: (vertices, outward-wound triangles)."""
    from scipy.spatial import ConvexHull
    h = ConvexHull(v)
    idx = np.unique(h.simplices)
    remap = -np.ones(len(v), np.int64)
    remap[idx] = np.arange(len(idx))
    verts = v[idx]
    tris = remap[h.simplices]
    c = verts.mean(axis=0)
    a, b, d = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    flip = np.einsum("ij,ij->i", np.cross(b - a, d - a), a - c) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return verts, tris


def restricted_subject(subject: dict | None) -> bool | None:
    """True for a locally generated body model whose derived meshes may not be redistributed
    (hoigenbench.assets.GENERATED_SETS: SMPL-X), False for a vendored one (SOMA-X: Apache-2.0), None if unknown."""
    if not subject or not subject.get("set"):
        return None
    from ..assets import GENERATED_SETS
    return str(subject["set"]) in GENERATED_SETS


DISPLAY_PROXY_NOTE = ("display approximation: the subject's convex trunk pieces (derived from the SMPL-X skin, not "
                      "redistributable) are drawn as ellipsoids with each piece's volume, centre and second moments; "
                      "the physics used the pieces themselves, and contacts are drawn where they happened")


def hull_ellipsoid(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(centre, quat wxyz, semi-axes) of the solid ellipsoid with a closed convex mesh's centroid and second moments
    (a solid ellipsoid's covariance is diag(a^2, b^2, c^2) / 5), in the mesh's frame."""
    v = np.asarray(v, float).reshape(-1, 3)
    f = np.asarray(f, np.int64).reshape(-1, 3)
    o = v.mean(axis=0)
    a, b, c = v[f[:, 0]] - o, v[f[:, 1]] - o, v[f[:, 2]] - o
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0               # signed tetrahedra from o
    V = float(vol.sum())
    cen = (vol[:, None] * (a + b + c) / 4.0).sum(0) / V
    S = np.zeros((3, 3))                                               # second moment about o (tetrahedron formula)
    for x, y, z, w in zip(a, b, c, vol):
        s_ = x + y + z
        S += w / 20.0 * (np.outer(x, x) + np.outer(y, y) + np.outer(z, z) + np.outer(s_, s_))
    cov = S / V - np.outer(cen, cen)
    ev, R = np.linalg.eigh(cov)
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return o + cen, q, np.sqrt(np.maximum(5.0 * ev, 1e-10))


def _proxy_of(g: dict, mesh: dict) -> dict:
    """A redacted human hull geom drawn as its display ellipsoid (hull_ellipsoid, composed with the geom's pose)."""
    c, q, r = hull_ellipsoid(np.asarray(mesh["v"]), np.asarray(mesh["f"]))
    gq = np.asarray(g["q"], float)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, gq)
    pos = np.asarray(g["p"], float) + R.reshape(3, 3) @ c
    qq = np.zeros(4)
    mujoco.mju_mulQuat(qq, gq, q)
    return {**{k: v for k, v in g.items() if k not in ("m",)}, "t": "ellipsoid", "s": _r(r), "p": _r(pos),
            "q": _r(qq, 6), "display_proxy": True}


def redact_human_meshes(geoms: list[dict], meshes: list[dict]) -> tuple[list[dict], list[dict], int]:
    """(geoms, meshes, n redacted): every human mesh geom (HUMAN_GROUPS) turned into type "redacted" without its mesh
    reference, meshes no remaining geom uses dropped, the rest renumbered. Geom indices do not change. A trunk piece
    (body v3's convex trunk colliders, colliders.Hull: <link>_h<k> on the pelvis, spine or chest) becomes its display
    ellipsoid instead ("display_proxy": true; DISPLAY_PROXY_NOTE), so the trunk stays visible without its vertices."""
    out, n = [], 0
    for g in geoms:
        g = dict(g)
        if g.get("g") in HUMAN_GROUPS and (g.get("t") == "mesh" or "m" in g):
            if re.fullmatch(r"(Hips|Spine1|Spine2|Chest)_h\d+", str(g.get("n", ""))) and "m" in g \
                    and g["m"] < len(meshes):
                g = _proxy_of(g, meshes[g["m"]])
            else:
                g.pop("m", None)
                g["t"] = "redacted"
            n += 1
        out.append(g)
    used = sorted({g["m"] for g in out if "m" in g})
    remap = {old: i for i, old in enumerate(used)}
    for g in out:
        if "m" in g:
            g["m"] = remap[g["m"]]
    return out, [meshes[i] for i in used], n


def _find_keys(js, keys, path: str = "") -> list[str]:
    out = []
    if isinstance(js, dict):
        for k, v in js.items():
            if k in keys and isinstance(v, (list, dict)) and len(v):
                out.append(f"{path}/{k}")
            out += _find_keys(v, keys, f"{path}/{k}")
    elif isinstance(js, list):
        for i, v in enumerate(js[:50]):                 # payload lists are long; their items need no deep scan
            if isinstance(v, (dict, list)):
                out += _find_keys(v, keys, f"{path}[{i}]")
    return out


def check_no_mesh(root) -> list[str]:
    """Problems (empty = clean) of a bundle directory, a data tree or a built site, for sharing SMPL-X-based results:
    a bundle of a generated or unknown subject with a human mesh geom, a mesh reference or a mesh no geom uses; any
    JSON with a skin / collider-geometry payload (SKIN_KEYS, e.g. tools/colliders_report.py's geometry_*.json);
    any geometry_*.json file at all."""
    root = Path(root)
    files = [root] if root.is_file() else sorted(root.rglob("*.json"))
    problems = []
    for f in files:
        if f.name.startswith("geometry_"):
            problems.append(f"{f}: collider / skin geometry file")
            continue
        try:
            js = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if f.name == "bundle.json":
            human = [g for g in js.get("geoms", []) if g.get("g") in HUMAN_GROUPS]
            r = restricted_subject(js.get("subject"))
            if r is None or r:
                bad = [g.get("n") for g in human if g.get("t") == "mesh" or "m" in g]
                if bad:
                    problems.append(f"{f}: subject {js.get('subject')} has {len(bad)} human mesh geoms "
                                    f"({', '.join(map(str, bad[:5]))})")
                used = {g["m"] for g in js.get("geoms", []) if "m" in g}
                orphan = [i for i in range(len(js.get("meshes", []))) if i not in used]
                if orphan:
                    problems.append(f"{f}: {len(orphan)} mesh payloads no geom uses")
            hits = [k for k in _find_keys({kk: v for kk, v in js.items() if kk not in ("geoms", "meshes", "traces")},
                                          SKIN_KEYS)]
        else:
            hits = _find_keys(js, SKIN_KEYS)
        problems += [f"{f}: skin / geometry payload at {h}" for h in hits]
    return problems


def _bname(m, b: int) -> str:
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or f"body{int(b)}"


def _body_ids(m, items) -> np.ndarray:
    out = []
    for it in (() if items is None else items):
        out.append(int(it) if isinstance(it, (int, np.integer)) else int(m.body(str(it)).id))
    return np.array(out, np.int64)


def particle_bodies_of(model) -> np.ndarray:
    """Particle bodies by name (hoigenbench.sim.objects.particles names them <entity>_pNNN)."""
    return np.array([b for b in range(model.nbody) if PARTICLE_RE.fullmatch(_bname(model, b))], np.int64)


class _GeomTable:
    """Moving bodies (not welded to the world, or mocap) and static bodies with geoms, minus `skip` and particles."""

    def __init__(self, m, d, human: np.ndarray, skip: set[int], particle: np.ndarray):
        has_geom = np.bincount(m.geom_bodyid, minlength=m.nbody) > 0
        part = set(particle.tolist())
        moving = [b for b in range(1, m.nbody) if has_geom[b] and b not in skip and b not in part
                  and (m.body_weldid[b] != 0 or m.body_mocapid[b] >= 0)]
        hum = [b for b in moving if human[b]]
        self.bodies: list[int] = hum + [b for b in moving if not human[b]]      # the subject first
        bidx = {b: i for i, b in enumerate(self.bodies)}
        self.geoms: list[dict] = []
        self.meshes: list[dict] = []
        self.map = -np.ones(m.ngeom, np.int64)
        mesh_idx: dict[tuple[int, bool], int] = {}
        visual_verts = 0
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            t = int(m.geom_type[g])
            if b in skip or b in part or t not in TYPE_NAMES:
                continue
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
            moving_g = b in bidx
            col = bool(m.geom_contype[g] or m.geom_conaffinity[g])
            if not col and m.geom_rgba[g][3] == 0:
                continue
            bname = _bname(m, b)
            if t == mujoco.mjtGeom.mjGEOM_PLANE or name == "floor":
                grp = "floor"
            elif human[b]:
                grp = "pad" if PAD_RE.fullmatch(bname) else ("hand" if "Hand" in bname else "body")
            elif moving_g:
                grp = "prop"
            else:
                grp = "furniture"
            if moving_g:
                pos, quat = m.geom_pos[g], m.geom_quat[g]
            else:
                pos = d.geom_xpos[g]
                quat = np.zeros(4)
                mujoco.mju_mat2Quat(quat, d.geom_xmat[g])
            e = {"n": name, "b": bidx.get(b, -1), "body": bname, "t": TYPE_NAMES[t], "s": _r(m.geom_size[g]),
                 "p": _r(pos), "q": _r(quat, 6), "c": _r(m.geom_rgba[g], 3), "g": grp, "col": col}
            if t == mujoco.mjtGeom.mjGEOM_MESH:
                mid = int(m.geom_dataid[g])
                key = (mid, col)
                if key not in mesh_idx:
                    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                    v = m.mesh_vert[a:a + n].astype(np.float64)
                    if col:
                        v, f = _hull(v)
                    else:
                        if visual_verts + n > MAX_VISUAL_MESH_VERTS:
                            continue
                        visual_verts += n
                        fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
                        f = m.mesh_face[fa:fa + fn]
                    mesh_idx[key] = len(self.meshes)
                    self.meshes.append({"name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid) or f"mesh{mid}",
                                        "v": _r(v, 5), "f": [int(x) for x in np.ravel(f)]})
                e["m"] = mesh_idx[key]
            self.map[g] = len(self.geoms)
            self.geoms.append(e)


class Recorder:
    """Frame-by-frame recorder on any compiled hoigenbench model: call snap(t, extra) on each frame you want (data
    up to date: after a step, or after forward dynamics), then finish(**meta) -> (meta, frames, files)."""

    def __init__(self, model, data, *, joints=(), skip_bodies=(), particle_bodies=None, frame_body=None,
                 contact_object=None, primitives_only: bool | None = None):
        """primitives_only: redact human meshes (True), keep them (False), or decide from finish()'s subject (None:
        SMPL-X and unknown subjects are redacted, see the module docstring)."""
        m = model
        self.m, self.d = model, data
        self.primitives_only = primitives_only
        self.metrics = Metrics(SimpleNamespace(model=model, data=data))
        human = self.metrics.human_body
        part = particle_bodies_of(m) if particle_bodies is None else _body_ids(m, particle_bodies)
        self.particle_ids = part
        self.particle_geom = np.isin(m.geom_bodyid, part) if len(part) else np.zeros(m.ngeom, bool)
        self.gt = _GeomTable(m, data, human, {int(b) for b in _body_ids(m, skip_bodies)}, part)
        self.body_ids = np.array(self.gt.bodies, np.int64)
        self.human_geom = human[m.geom_bodyid]
        self.frame_body = None
        if len(part):
            fb = int(m.body(frame_body).id) if frame_body else 0
            self.frame_body = fb
        self.obj = np.zeros(m.nbody, bool)
        if contact_object:
            for b in _body_ids(m, contact_object):
                self.obj[b] = True
        self.seg: dict[int, list] = {}
        self.jnames = [j for j in joints if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) >= 0]
        self.jq = np.array([m.jnt_qposadr[m.joint(j).id] for j in self.jnames], np.int64)
        self.jr = np.array([m.jnt_range[m.joint(j).id] for j in self.jnames]).reshape(-1, 2)
        self.poses, self.contacts, self.c_index, self.pens, self.p_index, self.parts = [], [], [0], [], [0], []
        self.tr: dict[str, list] = {k: [] for k in (
            "t", "pen_checked", "pen_checked_pair", "pen_hand", "pen_hand_pair", "pen_body", "pen_body_pair",
            "pen_excl_growth", "pen_excl_growth_pair", "pen_excl_raw",
            "pen_excl_raw_pair", "limit_excess", "limit_joint", "coupled_excess", "ncon", "ncon_self", "ncon_ext",
            "particle_contacts", "active_joint")}
        self.extra: dict[str, list] = {}
        self.jang: list[np.ndarray] = []
        self.pair_names: list[str] = []
        self.lim_names: list[str] = []
        self._f6 = np.zeros(6)

    def reset_baseline(self) -> None:
        """Excluded self-collision pairs: depths now are the 'start' their growth is measured from."""
        self.metrics.reset_baseline()

    @staticmethod
    def _idx(table: list, v) -> int:
        if v is None:
            return -1
        if v not in table:
            table.append(v)
        return table.index(v)

    def snap(self, t: float, extra: dict | None = None, active: str | None = None) -> None:
        m, d = self.m, self.d
        self.poses.append(np.concatenate([d.xpos[self.body_ids], d.xquat[self.body_ids]], axis=1).astype(np.float32))
        n = int(d.ncon)
        nself = next_ = npart = 0
        frame_seg: dict[int, float] = {}
        if n:
            g1 = np.asarray(d.contact.geom1[:n])
            g2 = np.asarray(d.contact.geom2[:n])
            pc = self.particle_geom[g1] | self.particle_geom[g2]
            npart = int(pc.sum())
            h1, h2 = self.human_geom[g1], self.human_geom[g2]
            nself = int((h1 & h2 & ~pc).sum())
            next_ = int(((h1 ^ h2) & ~pc).sum())
            keep = np.nonzero(~pc & ((self.gt.map[g1] >= 0) | (self.gt.map[g2] >= 0)))[0]
            f6 = self._f6
            for i in keep:
                c = d.contact[int(i)]
                mujoco.mj_contactForce(m, d, int(i), f6)
                if f6[0] <= 1e-4 and c.dist >= 0:
                    continue
                self.contacts.append([*c.pos, *c.frame[:3], f6[0], -c.dist, self.gt.map[c.geom1], self.gt.map[c.geom2]])
                if self.obj.any():
                    b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                    for hb, ob in ((b1, b2), (b2, b1)):
                        if self.obj[ob] and self.metrics.human_body[hb]:
                            frame_seg[hb] = frame_seg.get(hb, 0.0) + float(f6[0])
        self.c_index.append(len(self.contacts))
        T = len(self.poses) - 1
        for hb in set(self.seg) | set(frame_seg):
            self.seg.setdefault(hb, [0.0] * T).append(round(frame_seg.get(hb, 0.0), 3))
        mt = {**self.metrics.penetration(records=True), **self.metrics.limits()}
        for a, b, dep, exc, kind in mt.pop("records", []):
            ga, gb = int(self.gt.map[a]), int(self.gt.map[b])
            if ga >= 0 and gb >= 0:
                self.pens.append([ga, gb, dep, exc, kind])
        self.p_index.append(len(self.pens))
        tr = self.tr
        tr["t"].append(round(float(t), 4))
        for k in ("pen_checked", "pen_hand", "pen_body", "pen_excl_growth", "pen_excl_raw", "limit_excess"):
            tr[k].append(round(mt[k], 3))
        tr["coupled_excess"].append(round(mt["coupled_excess"], 5))
        for k in ("pen_checked_pair", "pen_hand_pair", "pen_body_pair", "pen_excl_growth_pair", "pen_excl_raw_pair"):
            tr[k].append(self._idx(self.pair_names, mt.get(k)))
        tr["limit_joint"].append(self._idx(self.lim_names, mt.get("limit_joint")))
        tr["ncon"].append(n - npart)                       # contacts not involving a particle
        tr["ncon_self"].append(nself)
        tr["ncon_ext"].append(next_)
        tr["particle_contacts"].append(npart)
        tr["active_joint"].append(self.jnames.index(active) if active in self.jnames else -1)
        for k, v in (extra or {}).items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            self.extra.setdefault(k, [None] * T).append(round(fv, 4) if np.isfinite(fv) else None)
        for k, arr in self.extra.items():
            if len(arr) < T + 1:
                arr.append(None)
        self.jang.append(np.degrees(d.qpos[self.jq]) if len(self.jq) else np.zeros(0))
        if self.frame_body is not None:
            p = d.xpos[self.particle_ids]
            R = d.xmat[self.frame_body].reshape(3, 3)
            loc = (p - d.xpos[self.frame_body]) @ R
            self.parts.append(np.clip(np.round(loc / PARTICLE_SCALE), -32767, 32767).astype("<i2"))

    def finish(self, *, name: str, title: str, fps: float, duration: float, demonstrates: str = "",
               accurate: str = "", thresholds: dict | None = None, labels: dict | None = None,
               table: list | None = None, group: str = BODY_GROUP, phases: list | None = None,
               camera: dict | None = None, force_scale: float = 0.004, info: dict | None = None,
               body: dict | None = None, subject: dict | None = None, error: str | None = None,
               log: Callable | None = print) -> dict:
        m = self.m
        T, B = len(self.poses), len(self.body_ids)
        P = np.stack(self.poses).reshape(-1)
        Cn = np.asarray(self.contacts, np.float32).reshape(-1, len(CONTACT_FIELDS))
        Pn = np.asarray(self.pens, np.float32).reshape(-1, len(PEN_FIELDS))
        blocks, parts, off = {}, [], 0
        for key, arr, extra in (("poses", P, {"shape": [T, B, 7], "fields": ["x", "y", "z", "qw", "qx", "qy", "qz"]}),
                                ("contact_index", np.asarray(self.c_index, np.float32), {"length": T + 1}),
                                ("contacts", Cn.reshape(-1), {"count": int(len(Cn)), "stride": len(CONTACT_FIELDS),
                                                              "fields": CONTACT_FIELDS}),
                                ("pen_index", np.asarray(self.p_index, np.float32), {"length": T + 1}),
                                ("pen", Pn.reshape(-1), {"count": int(len(Pn)), "stride": len(PEN_FIELDS),
                                                         "fields": PEN_FIELDS})):
            blocks[key] = {"offset": off, **extra}
            parts.append(np.asarray(arr, np.float32))
            off += int(np.asarray(arr).size)
        frames = np.concatenate(parts).astype("<f4")
        files = {"frames.bin": frames.tobytes()}
        J = np.stack(self.jang) if self.jang and len(self.jq) else np.zeros((T, 0))
        joints = [{"name": n, "lo": round(float(np.degrees(self.jr[i, 0])), 2),
                   "hi": round(float(np.degrees(self.jr[i, 1])), 2), "deg": _r(J[:, i], 3)}
                  for i, n in enumerate(self.jnames)]
        labels = dict(labels or {})
        extra = dict(self.extra)
        for hb, arr in self.seg.items():
            arr = arr + [0.0] * (T - len(arr))
            if max(arr) > 0.01:
                k = f"seg_{_bname(m, hb)}"
                extra[k] = arr
                labels.setdefault(k, [f"Contact force on {self.obj_name()}: {_bname(m, hb)}", "N"])
        tr = self.tr

        def worst(key, pair_key=None, pairs=None):
            arr = np.asarray(tr[key], float)
            i = int(np.argmax(arr)) if len(arr) else 0
            out = {"max": round(float(arr[i]), 3) if len(arr) else 0.0, "t": tr["t"][i] if len(arr) else 0.0}
            if pair_key is not None:
                j = tr[pair_key][i] if len(arr) else -1
                out["where"] = pairs[j] if j >= 0 else None
            return out

        summary = {"pen_checked": worst("pen_checked", "pen_checked_pair", self.pair_names),
                   "pen_hand": worst("pen_hand", "pen_hand_pair", self.pair_names),
                   "pen_body": worst("pen_body", "pen_body_pair", self.pair_names),
                   "pen_excl_growth": worst("pen_excl_growth", "pen_excl_growth_pair", self.pair_names),
                   "pen_excl_raw": worst("pen_excl_raw", "pen_excl_raw_pair", self.pair_names),
                   "limit_excess": worst("limit_excess", "limit_joint", self.lim_names),
                   "ncon_max": int(max(tr["ncon"])) if tr["ncon"] else 0}
        for k, v in extra.items():
            a = np.array([np.nan if x is None else x for x in v], float)
            if np.isfinite(a).any():
                i = int(np.nanargmax(a))
                last = a[np.isfinite(a)][-1]
                summary[k] = {"max": round(float(a[i]), 4), "min": round(float(np.nanmin(a)), 4),
                              "final": round(float(last), 4), "t": tr["t"][i]}
        status = {}
        for k, th in (thresholds or {}).items():
            ok, warn = th[0], th[1]
            stat = th[2] if len(th) > 2 else "max"
            if k in summary:
                v = summary[k][stat]
                status[k] = "ok" if abs(v) <= ok else ("warn" if abs(v) <= warn else "fail")
        geoms, meshes = self.gt.geoms, self.gt.meshes
        restricted = self.primitives_only if self.primitives_only is not None else restricted_subject(subject)
        if restricted is None:                        # unknown subject: redact if there is anything to redact
            restricted = any(g.get("g") in HUMAN_GROUPS and g["t"] == "mesh" for g in geoms)
        n_red = 0
        if restricted:
            geoms, meshes, n_red = redact_human_meshes(geoms, meshes)
        meta = {
            "version": 2, "scenario": name, "title": title, "group": group, "demonstrates": demonstrates,
            "accurate": accurate, "thresholds": {k: list(v) for k, v in (thresholds or {}).items()},
            "status": status, "labels": labels, "table": table or [], "body": body or {},
            "subject": subject or {}, "fps": fps, "n_frames": T, "duration_s": round(float(duration), 3),
            "dt": float(m.opt.timestep), "control_hz": CONTROL_HZ, "phases": phases or [], "camera": camera or {},
            "force_scale": force_scale, "info": info or {}, "error": error,
            "selfpen_source": self.metrics.pairs.source, "selfpen_pairs": int(len(self.metrics.pairs.g1)),
            "bodies": [_bname(m, b) for b in self.body_ids], "geoms": geoms, "meshes": meshes,
            "primitives_only": bool(restricted), "dropped_human_meshes": int(n_red),
            **({"display_proxies": int(sum(1 for g in geoms if g.get("display_proxy"))),
                "display_proxy_note": DISPLAY_PROXY_NOTE} if any(g.get("display_proxy") for g in geoms) else {}),
            **({"licence": LICENCE_NOTE} if restricted_subject(subject) else {}),
            "frames": {"file": "frames.bin", "dtype": "float32", "endian": "little", "n_floats": int(frames.size),
                       "blocks": blocks},
            "traces": {**tr, "extra": extra, "joints": joints, "pairs": self.pair_names,
                       "limit_joints": self.lim_names},
            "summary": summary, "generated": _dt.datetime.now().isoformat(timespec="seconds"),
            "mujoco": mujoco.__version__,
        }
        if self.frame_body is not None:
            Pt = np.stack(self.parts) if self.parts else np.zeros((T, len(self.particle_ids), 3), "<i2")
            files["particles.bin"] = Pt.astype("<i2").tobytes()
            g = int(np.nonzero(self.particle_geom)[0][0])
            fb = self.frame_body
            meta["particles"] = {"file": "particles.bin", "dtype": "int16", "endian": "little", "shape": list(Pt.shape),
                                 "scale_m": PARTICLE_SCALE, "frame_body": _bname(m, fb) if fb else "world",
                                 "frame_index": self.gt.bodies.index(fb) if fb in self.gt.bodies else -1,
                                 "radius": round(float(m.geom_size[g][0]), 5),
                                 "rgba": _r(m.geom_rgba[g], 3), "count": int(len(self.particle_ids))}
        if camera:
            f = camera.get("focus")
            meta["camera"]["focus_index"] = meta["bodies"].index(f) if f in meta["bodies"] else -1
        if log:
            st = ", ".join(f"{k} {v}" for k, v in status.items())
            log(f"  {name}: {T} frames, {B} bodies, {len(geoms)} geoms, {len(meshes)} meshes"
                + (f" ({n_red} human meshes redacted)" if n_red else "") + ", "
                f"{len(Cn)} contacts, {len(Pn)} pen records" + (f", {len(self.particle_ids)} particles" if
                                                                 self.frame_body is not None else "")
                + (f" | {st}" if st else "") + (f" | error: {error}" if error else ""))
        return {"meta": meta, "files": files}

    def obj_name(self) -> str:
        ids = np.nonzero(self.obj)[0]
        return _bname(self.m, ids[0]) if len(ids) else "object"


# =================================================================================================================
# 1. the built-in body checks
# =================================================================================================================
def record(w: World, name: str, fps: float = FPS, seconds: float | None = None, log=print) -> tuple[dict, np.ndarray]:
    """Run scenario `name` headless and return (bundle meta, frames float32 array)."""
    from .scenarios import SCENARIOS, build_setup
    sc = SCENARIOS[name]
    s = build_setup(w, name)
    w.start(s)
    parked = [w.prop_body[p] for p in ("cyl", "shelf", "block") if p not in s.props]
    rec = Recorder(w.model, w.data, joints=s.joints, skip_bodies=parked, particle_bodies=[])
    rec.reset_baseline()
    T_end = s.duration if seconds is None else float(seconds)
    tpf = max(1, int(round(CONTROL_HZ / fps)))
    fps = CONTROL_HZ / tpf
    t_wall = time.perf_counter()
    rec.snap(w.t, w.extra(), s.plan.active_joint(w.t))
    for k in range(int(round(T_end * CONTROL_HZ))):
        w.tick()
        if (k + 1) % tpf == 0:
            rec.snap(w.t, w.extra(), s.plan.active_joint(w.t))
    out = rec.finish(name=name, title=sc.title, fps=fps, duration=T_end, demonstrates=sc.demonstrates,
                     accurate=sc.accurate, thresholds=sc.thresholds, group=BODY_GROUP,
                     phases=[{"t": round(t, 3), "label": l} for t, l in s.plan.marks], camera=dict(s.camera),
                     force_scale=s.force_scale, info=s.info, body=w.body_options,
                     subject={k: w.scene.constants["subject"].get(k) for k in ("set", "version", "id", "mass_kg",
                                                                               "stature_m")}, log=log)
    meta = out["meta"]
    meta["body_overrides"] = w.body_overrides
    meta["subject_override"] = getattr(w, "subject_override", None)
    meta["props"] = sorted(s.props)
    meta["record_wall_s"] = round(time.perf_counter() - t_wall, 2)
    return meta, np.frombuffer(out["files"]["frames.bin"], "<f4")


# =================================================================================================================
# 2. a closed-loop controller in the benchmark's Env
# =================================================================================================================
def record_env(env, policy: Callable, seconds: float, name: str, title: str | None = None, *, fps: float = FPS,
               metrics: Callable | None = None, frame_body: str | None = None, contact_object=None,
               joints=(), group: str = "Runs", accurate: str = "", demonstrates: str = "",
               thresholds: dict | None = None, labels: dict | None = None, table: list | Callable | None = None,
               camera: dict | None = None, force_scale: float = 0.004, info: dict | None = None,
               log: Callable | None = print) -> dict:
    """Run `policy(t, model, data, obs)` -> targets (nu,) or {"targets", "stiffness", "grip"} in `env` (a
    hoigenbench.sim.env.Env: its reset, step, hooks and particles) for `seconds`, recording at `fps`.
    metrics(t, model, data, obs) -> {name: float} adds per-frame traces; table may be a callable(env) -> rows,
    evaluated at the end. A SimulationError ends the run early and is reported in meta["error"]."""
    from ..sim.env import SimulationError
    obs = env.reset()
    sc = env.scene
    m, d = env.model, env.data
    parts = sc.particle_body if len(sc.particle_body) else []          # frame_body None: particles in world frame
    rec = Recorder(m, d, joints=joints, particle_bodies=parts, frame_body=frame_body, contact_object=contact_object)
    rec.reset_baseline()
    tpf = max(1, int(round(env.control_hz / fps)))
    fps = env.control_hz / tpf
    ex = (lambda o: metrics(o["t"], m, d, o) if metrics else {})
    rec.snap(obs["t"], ex(obs))
    err = None
    k = 0
    t_wall = time.perf_counter()
    try:
        while obs["t"] < seconds - 1e-9:
            obs = env.step(policy(obs["t"], m, d, obs))
            k += 1
            if k % tpf == 0:
                rec.snap(obs["t"], ex(obs))
    except SimulationError as e:
        err = str(e)
    rows = table(env) if callable(table) else table
    body = dict(env.info.get("body", {}))
    body.update({k: v for k, v in (sc.spec.get("body") or {}).items() if k not in body})
    body["noslip"] = int(m.opt.noslip_iterations)
    out = rec.finish(name=name, title=title or name, fps=fps, duration=obs["t"], demonstrates=demonstrates,
                     accurate=accurate, thresholds=thresholds, labels=labels, table=rows, group=group,
                     camera=camera or {"focus": frame_body or "RightHand", "distance": 0.6, "azimuth": -60,
                                       "elevation": -25},
                     force_scale=force_scale, info=info, body=body,
                     subject={k: sc.constants["subject"].get(k) for k in ("set", "version", "id", "mass_kg",
                                                                          "stature_m")}, error=err, log=log)
    out["meta"]["record_wall_s"] = round(time.perf_counter() - t_wall, 2)
    return out


# =================================================================================================================
# 3. a saved trajectory
# =================================================================================================================
def forward_like_step(model, data) -> None:
    """Forward dynamics of the current state the way hoigenbench.sim.env.physics_step evaluates it (no integration):
    positions and velocities, root gravcomp cancelled, angle/speed-scaled torque caps, passive limit torques, then
    actuation, acceleration and constraint forces (contact forces in data.efc_force)."""
    from ..sim.body import actuation, cancel_root_gravcomp, root_dofs
    from ..sim.joint_limits import passive as passive_limits
    mujoco.mj_fwdPosition(model, data)
    mujoco.mj_fwdVelocity(model, data)
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Hips") >= 0:
        cancel_root_gravcomp(model, data, root_dofs(model))
    act = actuation(model)
    if act.ok:
        act.apply(model, data)
    plim = passive_limits(model)
    if plim.ok:
        plim.apply(model, data)
    mujoco.mj_fwdActuation(model, data)
    mujoco.mj_fwdAcceleration(model, data)
    mujoco.mj_fwdConstraint(model, data)


def record_trajectory(model, traj: dict, name: str, title: str | None = None, *, fps: float = FPS,
                      metrics: dict | None = None, particle_bodies=None, frame_body: str | None = None,
                      contact_object=None, joints=(), group: str = "Runs", accurate: str = "",
                      demonstrates: str = "", thresholds: dict | None = None, labels: dict | None = None,
                      table: list | None = None, camera: dict | None = None, force_scale: float = 0.004,
                      info: dict | None = None, body: dict | None = None, subject: dict | None = None,
                      log: Callable | None = print) -> dict:
    """Rebuild a bundle from per-sample arrays: time (T,), qpos (T, nq), qvel (T, nv), ctrl (T, nu) and optionally
    stiffness (T, 6), grip (T, 10), act (T, na); `metrics` = {name: (T,)} copied per frame. `model` is an MjModel
    or a path to its MJCF (e.g. the run's scene.xml). subject: set / version / id (decides the mesh redaction; None =
    unknown: human meshes are redacted)."""
    from ..sim.env import set_channels
    if not isinstance(model, mujoco.MjModel):
        model = mujoco.MjModel.from_xml_path(str(model))
    m = model
    d = mujoco.MjData(m)
    t = np.asarray(traj["time"], float)
    qpos, qvel, ctrl = (np.asarray(traj[k], float) for k in ("qpos", "qvel", "ctrl"))
    if qpos.shape[1] != m.nq or qvel.shape[1] != m.nv or ctrl.shape[1] != m.nu:
        raise ValueError(f"trajectory shapes qpos {qpos.shape} qvel {qvel.shape} ctrl {ctrl.shape} do not match the "
                         f"model (nq {m.nq}, nv {m.nv}, nu {m.nu})")
    t0 = t[0]
    sel, nxt = [], 0.0
    for i, ti in enumerate(t - t0):
        if ti + 1e-9 >= nxt:
            sel.append(i)
            nxt = len(sel) / fps
    rec = None
    stiff, grip, act = traj.get("stiffness"), traj.get("grip"), traj.get("act")
    last_ch = None
    t_wall = time.perf_counter()
    for n, i in enumerate(sel):
        d.qpos[:], d.qvel[:], d.ctrl[:] = qpos[i], qvel[i], ctrl[i]
        if act is not None and m.na:
            d.act[:] = act[i]
        if stiff is not None or grip is not None:
            ch = (None if stiff is None else tuple(np.asarray(stiff[i], float)),
                  None if grip is None else tuple(np.asarray(grip[i], float)))
            if ch != last_ch:
                set_channels(m, None if stiff is None else stiff[i], None if grip is None else grip[i])
                last_ch = ch
        forward_like_step(m, d)
        if rec is None:
            rec = Recorder(m, d, joints=joints, particle_bodies=particle_bodies, frame_body=frame_body,
                           contact_object=contact_object)
            rec.reset_baseline()
        rec.snap(t[i] - t0, {k: np.asarray(v)[i] for k, v in (metrics or {}).items()})
    out = rec.finish(name=name, title=title or name, fps=fps, duration=float(t[sel[-1]] - t0),
                     demonstrates=demonstrates, accurate=accurate, thresholds=thresholds, labels=labels, table=table,
                     group=group, camera=camera or {"focus": frame_body or "RightHand", "distance": 0.6,
                                                    "azimuth": -60, "elevation": -25},
                     force_scale=force_scale, info=info, body=body, subject=subject, log=log)
    out["meta"]["record_wall_s"] = round(time.perf_counter() - t_wall, 2)
    out["meta"]["source"] = "trajectory"
    return out


def load_traj_npz(path) -> tuple[dict, dict, dict, str | None]:
    """(traj arrays, metrics {name: (T,)}, meta overrides, scene xml or None) from a traj.npz (see module doc)."""
    z = np.load(path, allow_pickle=False)
    traj = {k: z[k] for k in ("time", "qpos", "qvel", "ctrl", "stiffness", "grip", "act") if k in z}
    mets = {k[len("metric_"):]: z[k] for k in z.files if k.startswith("metric_")}
    meta = json.loads(str(z["meta_json"])) if "meta_json" in z.files else {}
    xml = str(z["scene_xml"]) if "scene_xml" in z.files else None
    return traj, mets, meta, xml


# =================================================================================================================
# writing
# =================================================================================================================
def write_bundle(out_dir: Path, meta: dict, frames: np.ndarray | None = None, files: dict | None = None) -> int:
    """Write bundle.json plus frames.bin (and any other files, e.g. particles.bin); returns the total bytes."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = dict(files or {})
    if frames is not None:
        files["frames.bin"] = np.asarray(frames, "<f4").tobytes()
    total = 0
    for fn, data in files.items():
        (out_dir / fn).write_bytes(data)
        total += len(data)
    if "particles.bin" not in files and (out_dir / "particles.bin").exists():
        (out_dir / "particles.bin").unlink()
    (out_dir / "bundle.json").write_text(json.dumps(meta, separators=(",", ":")))
    return total + (out_dir / "bundle.json").stat().st_size


def load_bundle(d: Path) -> tuple[dict, np.ndarray]:
    meta = json.loads((Path(d) / "bundle.json").read_text())
    frames = np.frombuffer((Path(d) / "frames.bin").read_bytes(), "<f4")
    return meta, frames


def load_particles(d: Path, meta: dict) -> np.ndarray:
    """(T, N, 3) particle centres in metres, in meta['particles']['frame_body']'s frame."""
    p = meta["particles"]
    a = np.frombuffer((Path(d) / p["file"]).read_bytes(), "<i2").reshape(p["shape"])
    return a.astype(np.float64) * p["scale_m"]


def update_index(root: Path, variant: str, entries: list[dict], body: dict, subject: dict | None = None) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    p = root / "index.json"
    try:
        idx = json.loads(p.read_text())
    except (OSError, ValueError):
        idx = {"version": 1, "variants": {}}
    v = idx["variants"].setdefault(variant, {"body": body, "scenarios": {}})
    v["body"] = body
    if subject:
        v["subject"] = {k: subject.get(k) for k in ("set", "version", "id") if subject.get(k) is not None}
    for e in entries:
        v["scenarios"][e["name"]] = e
    order = list(SCENARIO_NAMES)
    v["scenarios"] = dict(sorted(v["scenarios"].items(),
                                 key=lambda kv: (order.index(kv[0]) if kv[0] in order else 99, kv[0])))
    idx["order"] = order
    idx["updated"] = _dt.datetime.now().isoformat(timespec="seconds")
    p.write_text(json.dumps(idx, indent=1))
    return p


def save_run(bundle: dict, out: str | Path, variant: str | None = None) -> Path:
    """Write a record_env / record_trajectory result to <out>/<name>/ and merge it into <out>/../index.json (variant
    = the name of `out` unless given)."""
    out = Path(out)
    meta = bundle["meta"]
    variant = variant or out.name
    meta["variant"] = variant
    d = out / meta["scenario"]
    size = write_bundle(d, meta, files=bundle["files"])
    update_index(out.parent, variant, [{"name": meta["scenario"], "title": meta["title"], "group": meta["group"],
                                        "path": f"{variant}/{meta['scenario']}", "bytes": size,
                                        "duration_s": meta["duration_s"], "status": meta["status"]}], meta["body"],
                 meta.get("subject"))
    return d


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m hoigenbench.viz.replay", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", help="variant directory, e.g. results/body_v3/smplx/viewer/data/smplx_v3")
    p.add_argument("--scenarios", help=f"comma-separated subset of {', '.join(SCENARIO_NAMES)}")
    p.add_argument("--variant", help="variant name in index.json (default: the --out directory's name)")
    p.add_argument("--fps", type=float, default=FPS)
    p.add_argument("--seconds", type=float, help="record only this long per scenario (tests)")
    p.add_argument("--traj", help="record a saved trajectory (traj.npz) instead of the body checks")
    p.add_argument("--xml", help="--traj: the run's MJCF (default: scene_xml inside traj.npz)")
    p.add_argument("--name", help="--traj: run name (default: from meta_json or the file's parent directories)")
    p.add_argument("--check", metavar="PATH", help="only scan PATH (a bundle, data tree or built site) for SMPL-X mesh "
                                                    "or skin payloads (check_no_mesh); exit 1 if any")
    add_body_args(p)
    p.set_defaults(out=None)
    a = p.parse_args(argv)
    if a.check:
        probs = check_no_mesh(a.check)
        for q in probs:
            print(f"[replay] {q}", file=sys.stderr)
        print(f"[replay] {a.check}: {'clean' if not probs else f'{len(probs)} problems'}")
        return 1 if probs else 0
    if not a.out:
        p.error("--out is required (unless --check)")
    out = Path(a.out)
    variant = a.variant or out.name
    if a.traj:
        traj, mets, mo, xml = load_traj_npz(a.traj)
        if a.xml:
            model = mujoco.MjModel.from_xml_path(a.xml)
        elif xml:
            model = mujoco.MjModel.from_xml_string(xml)
        else:
            print("[replay] --traj needs --xml or scene_xml in the npz", file=sys.stderr)
            return 2
        name = a.name or mo.get("name") or "_".join(Path(a.traj).resolve().parts[-3:-1])
        keys = ("title", "group", "accurate", "demonstrates", "thresholds", "labels", "table", "frame_body",
                "contact_object", "joints", "camera", "force_scale", "info", "body", "particle_bodies", "subject")
        if a.subject and "subject" not in mo:
            mo["subject"] = parse_subject(a.subject)
        b = record_trajectory(model, traj, name, fps=a.fps, metrics=mets, **{k: mo[k] for k in keys if k in mo})
        d = save_run(b, out, variant)
        print(f"[replay] {d}")
        return 0
    names = [n.strip() for n in (a.scenarios or ",".join(SCENARIO_NAMES)).split(",") if n.strip()]
    bad = [n for n in names if n not in SCENARIO_NAMES]
    if bad:
        print(f"unknown scenario(s) {bad}; choose from {', '.join(SCENARIO_NAMES)}", file=sys.stderr)
        return 2
    try:
        w = World(body=parse_body_args(a.body, a.preset), table=a.table, subject=parse_subject(a.subject))
    except ValueError as e:
        print(f"[replay] {e}", file=sys.stderr)
        return 2
    print(f"[replay] variant {variant}: subject {w.subject} body {w.body_options} -> {out}")
    entries = []
    for n in names:
        meta, frames = record(w, n, fps=a.fps, seconds=a.seconds)
        meta["variant"] = variant
        size = write_bundle(out / n, meta, frames)
        entries.append({"name": n, "title": meta["title"], "group": BODY_GROUP, "path": f"{variant}/{n}",
                        "bytes": size, "duration_s": meta["duration_s"], "status": meta["status"]})
        print(f"    -> {out / n} ({size / 1e6:.2f} MB)")
    idx = update_index(out.parent, variant, entries, w.body_options, w.subject)
    print(f"[replay] index: {idx}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
