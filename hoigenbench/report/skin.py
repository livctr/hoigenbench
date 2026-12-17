"""Draw the SMPL-X skin, posed on the simulated body, in local stills (render only: the physics never sees it).

    from hoigenbench.report.skin import SkinView
    sv = SkinView(scene_xml_path_or_string, sid="neutral")     # a render-only copy of the scene + one skin mesh geom
    img = sv.render(qpos, camera)                              # camera: as report.render.Renderer.render
    sv.free_camera(...), sv.data, sv.model                     # for camera placement (hand_camera etc.)

The skin is the generator's rest mesh (smplx_body.skin_file: the straightened T-pose = body.xml's qpos0, native frame)
posed by linear blend skinning from the MuJoCo links: v = sum_j w_vj (x_j + R_j R0_j^T (v_rest - x0_j)), x_j / R_j the
world pose of the body carrying topology joint j now and x0_j / R0_j at qpos0. The weights are SMPL-X's (topology file,
top 8 per vertex; Jaw / eyes / end points -> their links, smplx_body.link_of), with each hand's wrist weight split onto
the metacarpal bodies (Index1 .. Pinky1, which carry the ring / little CMC flexion) by the hand rig's own rule
(smplx_body._synth_cmc, mirrored for the left hand). The body's collision geoms (and pads) are moved to a hidden geom
group of the render copy; the objects, table and chair render as before.

Licence: SMPL-X's mesh may not be redistributed. Use this for local PNGs next to a run only; never in a viewer bundle,
the published site, or any file of vertex data under results/ (see hoigenbench.viz.replay.check_no_mesh).
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

__all__ = ["SkinView", "SkinPoser", "SKIN_RGBA", "HIDDEN_GROUP", "SKIN_GROUP", "forbidden_out"]

SKIN_RGBA = (0.86, 0.68, 0.58, 1.0)        # a soft, light skin tone, a little warmer than the colliders' 0.8 0.66 0.56
SKIN_MATERIAL = dict(specular=0.18, shininess=0.25, reflectance=0.0)
EYE_RGBA = (0.20, 0.17, 0.15, 1.0)
SKIN_GROUP = 2                              # the render copy's skin geom (shown by MjvOption's default geom groups)
HIDDEN_GROUP = 5                            # the body's collision geoms in the render copy (hidden by default)
ROOT = "Hips"
SHADOW_SIZE = 16384                         # shadow map texels in the render copy (the scenes use 4096; see below)
_FORBIDDEN = ("site", "viewer")     # path parts (results/.../site, .../viewer bundles) skin renders never go under


def forbidden_out(path: str | Path) -> bool:
    """True if `path` lies in a published site or viewer-bundle tree (skin renders are local stills only)."""
    parts = {p.lower() for p in Path(path).resolve().parts}
    return any(p in parts for p in _FORBIDDEN)


def _hand_cmc(W: np.ndarray, V: np.ndarray, col: dict[str, int], P59: np.ndarray, names: list[str], sid: str) -> None:
    """Split each hand's wrist weight onto its metacarpal bodies (in place), as the hand rig does (_synth_cmc)."""
    from hoigenbench.sim import smplx_body as S
    from hoigenbench.sim import hand as H
    rig = np.load(S.rig_file(sid))
    P = np.asarray(rig["bind_pose_world"], float)[:, :3, 3]
    delta = np.asarray(rig["delta_m"], float)
    wR = P59[names.index("RightHand")]
    for side in ("Right", "Left"):
        wcol = col[f"{side}Hand"]
        mcs = [f"{side}Hand{f}1" for f in ("Index", "Middle", "Ring", "Pinky")]
        if any(c not in col for c in mcs):
            continue
        rows = np.where(W[:, wcol] > 0)[0]
        X = V[rows].copy()
        if side == "Left":                     # the mirror x -> -x maps the left hand onto the right (joints symmetric)
            X[:, 0] = -X[:, 0]
        X = X - (wR + delta)
        W25 = np.zeros((len(rows), 25))
        W25[:, 0] = W[rows, wcol]
        out = S._synth_cmc(W25, X, P)
        W[rows, wcol] = out[:, 0]
        for f, c in zip(("Index", "Middle", "Ring", "Pinky"), mcs):
            W[rows, col[c]] = out[:, H.JOINTS.index(f + "1")]


class SkinPoser:
    """Linear blend skinning of the SMPL-X rest skin from a MuJoCo model's link poses."""

    def __init__(self, model: mujoco.MjModel, sid: str = "neutral"):
        from hoigenbench.sim import smplx_body as S
        for f in (S.skin_file(sid), S.topology_file(sid), S.rig_file(sid)):
            if not Path(f).exists():
                raise FileNotFoundError(f"SMPL-X skin file {f} missing: generate the subject first "
                                        f"(hoigenbench.sim.smplx_body.build({sid!r}))")
        sk, tp = np.load(S.skin_file(sid)), np.load(S.topology_file(sid))
        V = np.asarray(sk["verts"], float)
        P59 = np.asarray(sk["joints"], float)
        names = [str(n) for n in tp["joint_names"]]
        w_idx, w_val = np.asarray(tp["w_idx"], int), np.asarray(tp["w_val"], float)
        inner = np.asarray(tp["inner"], bool)
        F = np.asarray(tp["faces"], np.int64)
        # links that carry skin: the topology joints' links, plus the metacarpals (the wrist weight's share)
        links: list[str] = []
        for n in names:
            l = S.link_of(n)
            if l not in links:
                links.append(l)
        for side in ("Right", "Left"):
            links += [f"{side}Hand{f}1" for f in ("Index", "Middle", "Ring", "Pinky")]
        links = [l for l in links if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, l) >= 0]
        col = {l: i for i, l in enumerate(links)}
        missing = sorted({S.link_of(names[j]) for j in np.unique(w_idx[w_val > 0])} - set(col))
        if missing:
            raise KeyError(f"skin weights on links the model lacks: {missing}")
        W = np.zeros((len(V), len(links)))
        for k in range(w_idx.shape[1]):
            c = np.array([col.get(S.link_of(names[j]), 0) for j in w_idx[:, k]])
            np.add.at(W, (np.arange(len(V)), c), w_val[:, k])
        W /= W.sum(1, keepdims=True)
        _hand_cmc(W, V, col, P59, names, sid)
        self.body = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, l) for l in links])
        # rest: qpos0 (body.xml's frames, world-aligned with the root at qpos0); the native skin -> world
        d0 = mujoco.MjData(model)
        d0.qpos[:] = model.qpos0
        mujoco.mj_kinematics(model, d0)
        r = model.body(ROOT).id
        R0, p0 = d0.xmat[r].reshape(3, 3), d0.xpos[r].copy()
        Xr = p0 + (V - P59[names.index(ROOT)]) @ R0.T
        pred = p0 + (P59 - P59[names.index(ROOT)]) @ R0.T
        self.rest_joint_err_m = max(float(np.linalg.norm(d0.xpos[model.body(n).id] - pred[i]))
                                    for i, n in enumerate(names) if n in col)
        keep = W.max(0) > 0                                         # drop links with no weight anywhere
        W, self.body = W[:, keep], self.body[keep]
        self.links = [l for l, k in zip(links, keep) if k]
        x0 = d0.xpos[self.body]
        Rb0 = d0.xmat[self.body].reshape(-1, 3, 3)
        self.local = np.einsum("bji,bvj->bvi", Rb0, Xr[None] - x0[:, None])      # (B, nv, 3): R0^T (v - x0)
        self.W = W.T.copy()                                         # (B, nv)
        self.rest = Xr
        self.faces_skin = F[~inner[F].all(1)]                       # the closed skin (mouth capped)
        self.faces_eyes = F[inner[F].all(1)]                        # the eyeballs
        self.inner = inner

    def pose(self, data: mujoco.MjData) -> np.ndarray:
        """World vertices (nv, 3) for `data`'s link poses (kinematics must be current)."""
        x = data.xpos[self.body]
        R = data.xmat[self.body].reshape(-1, 3, 3)
        P = np.einsum("bij,bvj->bvi", R, self.local) + x[:, None]
        return np.einsum("bv,bvi->vi", self.W, P)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])     # area-weighted face normals
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def _sub_mesh(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(vertex ids used, faces re-indexed into them)."""
    ids = np.unique(F)
    remap = -np.ones(int(F.max()) + 1, np.int64)
    remap[ids] = np.arange(len(ids))
    return ids, remap[F]


class SkinView:
    """A render-only copy of a scene with the SMPL-X skin as a visual mesh geom, posed per frame from qpos."""

    def __init__(self, scene_xml: str | Path, sid: str = "neutral", width: int = 640, height: int = 480,
                 eyes: bool = True):
        from hoigenbench.report.render import Renderer
        text = str(scene_xml)
        spec = (mujoco.MjSpec.from_string(text) if text.lstrip().startswith("<")
                else mujoco.MjSpec.from_file(str(scene_xml)))
        base = spec.compile()
        self.poser = SkinPoser(base, sid)
        root = base.body(ROOT).id                                   # the body's subtree (bodies keep their ids)
        sub = {root}
        for b in range(base.nbody):
            if int(base.body_parentid[b]) in sub:
                sub.add(b)
        self.parts = []                                             # (geom name, vertex ids, faces)
        meshes = [("hgb_skin", self.poser.faces_skin, SKIN_RGBA, SKIN_MATERIAL)]
        if eyes and len(self.poser.faces_eyes):
            meshes.append(("hgb_skin_eyes", self.poser.faces_eyes, EYE_RGBA, dict(specular=0.5, shininess=0.8)))
        for name, F, rgba, mat in meshes:
            ids, Fl = _sub_mesh(F)
            Vr = self.poser.rest[ids]
            ms = spec.add_mesh()
            ms.name = name
            ms.uservert = Vr.ravel().tolist()
            ms.userface = Fl.ravel().astype(np.int32).tolist()
            ms.usernormal = vertex_normals(Vr, Fl).ravel().tolist()
            mt = spec.add_material()
            mt.name = name + "_mat"
            mt.rgba = rgba
            mt.specular, mt.shininess, mt.reflectance = mat["specular"], mat["shininess"], mat.get("reflectance", 0.0)
            g = spec.worldbody.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_MESH
            g.meshname = name
            g.material = name + "_mat"
            # contype 1 (conaffinity 0) only so that MuJoCo builds the mesh's convex hull: for a hull-less mesh
            # mjr_makeContext frees the hull's display list and the builtin sphere list takes it, so mjr_uploadMesh
            # (which rewrites the hull list) overwrote the water particles' spheres (MuJoCo 3.14). This copy of the
            # model is never stepped (mj_kinematics only), so the flag has no physical meaning here.
            g.contype, g.conaffinity, g.group = 1, 0, SKIN_GROUP
            g.mass = 0.0
            self.parts.append((name, ids, Fl))
        m = spec.compile()
        if m.nq != base.nq:
            raise RuntimeError("the skin geom changed the model's qpos layout")
        for g in range(m.ngeom):                                    # the body's collision geoms (and pads) hidden
            if int(m.geom_bodyid[g]) in sub:
                m.geom_group[g] = HIDDEN_GROUP
        self._mesh = []
        for name, ids, Fl in self.parts:
            gid, mid = m.geom(name).id, m.mesh(name).id
            if int(m.mesh_vertnum[mid]) != len(ids) or int(m.mesh_normalnum[mid]) != len(ids):
                raise RuntimeError(f"{name}: MuJoCo changed the mesh's vertices ({m.mesh_vertnum[mid]} / "
                                   f"{m.mesh_normalnum[mid]} vs {len(ids)}); per-vertex updates would not line up")
            fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
            if not np.array_equal(m.mesh_face[fa:fa + fn], m.mesh_facenormal[fa:fa + fn]):
                raise RuntimeError(f"{name}: face normals are not per vertex")
            m.geom_pos[gid] = 0.0                                   # vertices are written in world coordinates
            m.geom_quat[gid] = (1.0, 0.0, 0.0, 0.0)
            m.geom_rbound[gid] = 0.0                                # no culling / bounding sphere (static geom)
            self._mesh.append((mid, ids, Fl, int(m.mesh_vertadr[mid]), int(m.mesh_normaladr[mid])))
        # a finer shadow map: the scene's directional-light box (shadowclip 3 x extent, ~12-16 m across) over 4096
        # texels speckles the smooth skin with shadow acne. A smaller box moved the acne onto the floor (2.5-4 m
        # half-widths tried); the scene's box over 16384 texels (~1 GB of GPU memory) is clean on skin and floor
        m.vis.quality.shadowsize = max(int(m.vis.quality.shadowsize), SHADOW_SIZE)
        self.model, self.data = m, mujoco.MjData(m)
        self.ren = Renderer(m, width, height)
        con = self.ren._r._mjr_context
        if con.baseBuiltin < con.baseMesh + con.rangeMesh:          # see the contype note above
            raise RuntimeError("MuJoCo's mesh and builtin display lists overlap; mjr_uploadMesh would corrupt spheres")

    def free_camera(self, **kw) -> mujoco.MjvCamera:
        return self.ren.free_camera(**kw)

    def set_qpos(self, qpos) -> None:
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        V = self.poser.pose(self.data)
        m = self.model
        r = self.ren._r
        r._gl_context.make_current()
        for mid, ids, Fl, va, na in self._mesh:
            Vp = V[ids]
            n = len(ids)
            m.mesh_vert[va:va + n] = Vp
            m.mesh_normal[na:na + n] = vertex_normals(Vp, Fl)
            mujoco.mjr_uploadMesh(m, r._mjr_context, mid)

    def render(self, qpos, camera=None) -> np.ndarray:
        self.set_qpos(qpos)
        return self.ren.render(self.data, camera)

    def close(self) -> None:
        self.ren.close()
