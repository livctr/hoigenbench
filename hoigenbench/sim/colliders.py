"""Capsule colliders fitted to the SOMA-X skin (body v3, `colliders: capsule`; docs/CONTRACT.md section 10.5).

    from hoigenbench.sim import colliders
    caps = colliders.body_capsules({"set": "clinicians", "version": "v2", "id": "c000"})
    # {link: [Capsule(p0, p1, radius), ...]} in each link's frame (body.xml's: world-aligned at the T-pose)

With task.yaml `body: {colliders: capsule}` every human collider is a capsule: body.py replaces body.xml's geoms of
the non-hand links with ``body_capsules`` (this module), hand.py fits the hand's (``fit_capsules`` on the hand rig's
skin). Capsule-capsule and capsule-box/plane contacts are analytic in MuJoCo (smooth normals, two points for parallel
capsules), where body v2's convex hulls give one point per pair.

Skin. SOMA-X's skin for a subject's identity was exported with an internal tool (py-soma-x 0.1.0 + anny 0.6.1, the
versions body.xml was built with): the T-pose (= body.xml's qpos0; the exporter checks every link origin
and every standing hull vertex of body.xml against it, to ~1e-6 m), SOMA-X's skinning weights, and the pelvis/thigh
skin seated (both hips flexed 60-90 deg, SOMA-X's pose correctives on). Vendored for a few subjects in
``hoigenbench/assets/skin/`` (topology + weights once, vertices per subject). A subject without a vendored skin
cannot use `colliders: capsule`.

SMPL-X subjects (`{"set": "smplx", "version": "v1_1", "id": "neutral"}`): hoigenbench.sim.smplx_body generates their
skin in the same format (assets/skin/smplx_v1_1_<id>.npz, with its own topology smplx_v1_1_<id>_topology.npz:
topology(topology_name(subject))), SMPL-X's pose blend shapes standing in for SOMA's correctives, and the arms-down
skin in SMPL-X's own drink_water seated arm posture (smplx_body.SMPLX_ARMS_DOWN_DEG). Their caches are local
(gitignored, "smplx" in the name) and left alone by prune_caches.

Ownership. Each skin vertex belongs to its dominant joint (largest skinning weight), mapped to the MuJoCo link that
carries it (the body builder's rule: jaw, eyes and head end -> Head, toe end -> ToeBase); SOMA's inner facial geometry
(eye and mouth bags) is not skin. The hand's vertices are left to hand.py (the v2 hand is the SOMA hand rig sized to
the subject).

Fit (``fit_capsules``). A link's k capsules (free end points and radii) minimise, by least squares over the union's
signed distance s(v) = min_i (|v - segment_i| - r_i):
  * own skin vertices: s (a vertex outside the union: the collider falls short) with a Huber tail beyond ``delta``,
    and, past a free band ``in_free`` (1 mm body, 0.3 mm hand), IN_WEIGHT * s for a vertex inside the union (the
    collider stands out of the skin there): asymmetric, so the colliders stay inside the skin where they cannot match
    it;
  * guard vertices (other links' skin near the link: the neighbours' skin at the joints, the other thigh):
    IN_WEIGHT * min(s + in_free, 0) only;
  * samples of every capsule's surface: IN_WEIGHT * (distance outside the skin - in_free)+ (``LocalSkin``: tangent
    plane of the nearest skin vertex, signed by a voxel ``Occupancy`` far from the skin, which stays right where the
    skin passes through itself, e.g. a heavy subject's inner thighs);
  * optional keep-out points (the cavities behind the hand's pads): CAVITY_WEIGHT * min(s - margin, 0);
  * optional support points (a seated link's lowest skin), both signs.
Initial capsules come from slicing the link's skin (``init_tube``: segments along the bone with 1-4 parallel capsules
spread along the section's major axis, an elliptical limb section being two overlapping circles; ``init_stack``:
capsules stacked across the link). ``PLAN`` lists layouts per link. FIT_VERSION 4 (2026-11-13; FIT_VERSION 3 took
the first layout reaching SELECT_WITHIN): every layout is fit from N_STARTS starts (the slice-based one and jittered
copies: the fit stops in local minima that move by up to +-0.1 within3 with the start), the best by within3 minus
CAPSULE_COST per capsule is kept and grown greedily by capsules under the largest clusters of skin outside the union
(ears, nose, chin, flanks). Left / right pairs take one side mirrored where that scores higher (MIRROR_PAIRS); a
mirror-symmetric subject (SMPL-X, symmetric_subject) gets exactly mirrored pairs and mirror-symmetric midline links
(SYMMETRIC_FIT).

Seated. A sitter rests on the buttocks and the thighs' undersides, so (as the body builder does for body.xml's seated hulls)
the pelvis and the thighs are fitted to the seated skin, SOMA-X's correctives on, at 70 and 80 deg of hip flexion
(drink_water sits at ~75-78 deg): a thigh to its seated skin turned back with the thigh about the hip joint, the
pelvis to the pelvis-owned seated skin plus a thigh's gluteal skin (above body.xml's seated thigh hull, behind
the hips: ``fit_owner``), with support points (the lowest seated skin with the thighs level) so that the buttocks'
capsules reach what a sitter rests on. Their fit to the standing (T-pose) skin is correspondingly looser.

Arms down. drink_water's subject sits with the arms hanging (ARMS_DOWN_DEG: shoulder abduction 16 deg, internal
rotation 35, elbow 71): colliders fitted to the T-pose skin fill the armpit, and the hanging upper arm started up to
87 mm inside the chest (self-collision v3 then lets that overlap stay but never grow, which blocks cross-body reaches).
So the chest, neck, clavicle and upper-arm capsules (ARMSDOWN_LINKS) are fitted to the skin
in that pose (exported with SOMA-X's correctives on the clavicle / arm chain's skin), each link's skin turned back
into its T-pose frame, with the other links' skin (vertices and face samples) as guards; then (stage 2) the chest is
refitted keeping out of the hanging upper arms' capsules beyond 3 cm from the shoulder joint. Their fit to the
T-pose skin is correspondingly looser (the armpit is open there).

Trunk pieces (2026-11-13; TRUNK_PIECES, subjects of TRUNK_PIECE_SETS = SMPL-X): capsules cannot follow the trunk's
concave skin (spinal groove, lumbar lordosis, armpit wings, gluteal fold: SMPL-X neutral's chest fitted 0.61 arms down,
its seated pelvis 0.46), so the pelvis, spine and chest get convex hulls (Hull; fit_link_hulls: the link's skin patch
clipped by planes until each hull stands <= HULL_TOL out of the skin) instead; the capsules stay fitted and serve as
self-collision stand-ins (selfcollision.py). body_colliders gives body.py the mix; Ellipsoid and a capsule +
ellipsoid fitter (fit_ellipsoids, fit_mixed) were compared and lost. The chest and spine pieces keep out of the upper
arm in natural hanging and lowered-in-front poses
(HANGING_ARM_POSES). Hull vertices are SMPL-X-derived: never published (viz.replay draws display ellipsoids).

Fit metrics: fit_metrics (whole skin per link / region, arms down, seated) and contact_metrics, the skin that
touches things (contact_surfaces: front chest, back, forearm undersides, thigh tops / undersides, buttocks; the hand's
palmar skin), with the sign of the misfit (collider short of / standing out of the skin).

Inertia: unchanged. body.xml gives every link an explicit <inertial> and hand.py writes explicit inertials from the
voxelised skin, so the colliders carry no mass (checked by tests/test_colliders.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

SKIN_DIR = Path(__file__).resolve().parents[1] / "assets" / "skin"
FIT_VERSION = 4                       # bump when the fitting code or PLAN changes (invalidates the capsule caches)
# 4 (2026-11-13): multi-start per layout, greedy capsules on the largest clusters of skin outside the union, larger
#   layouts (chest, head, pelvis, limbs), stage 2 started from stage 1 (see fit_link)
IN_WEIGHT = 3.0                       # weight of a skin vertex inside the union (collider out of the skin)
CAVITY_WEIGHT = 20.0                  # weight of a keep-out point inside the union
BODY_DELTA = 0.005                    # Huber tail of the "collider short of the skin" residual (body), m
BODY_IN_FREE = 0.001                  # a collider may stand this far out of the skin before IN_WEIGHT applies, m
GUARD_RADIUS = 0.04                   # skin of other links within this of a link's skin guards its capsules, m
MAX_FIT_POINTS = 2500                 # own skin vertices per link used in the fit (random subset beyond)
SUPPORT_SHARE = 0.5                   # weight of a seated link's support points (its lowest skin) relative to X
SUPPORT_BAND = 0.006                  # support points: seated skin within this of the link's lowest point, m


# =================================================================================================================
# skin
# =================================================================================================================
def skin_file(subject: dict) -> Path:
    """The subject's skin npz: SOMA-X subjects' vendored export, SMPL-X subjects' generated one (built on demand)."""
    from . import smplx_body
    if smplx_body.is_smplx(subject):
        smplx_body.ensure(subject)
        return smplx_body.skin_file(subject["id"])
    return SKIN_DIR / f"{subject['set']}_{subject['version']}_{subject['id']}.npz"


def topology_name(subject: dict | None = None) -> str:
    """The mesh topology a subject's skin uses: "soma" (every SOMA-X subject: soma_topology.npz) or an SMPL-X
    subject's own (smplx_v1_1_<id>: its weights depend on the gendered model)."""
    from . import smplx_body
    if subject and smplx_body.is_smplx(subject):
        return smplx_body.stem(subject["id"])
    return "soma"


@lru_cache(maxsize=4)
def topology(name: str = "soma") -> dict:
    """Faces, LOD map, joint names / parents, skinning weights (top 8), dominant joint, inner (not skin) vertices and
    the seated vertex ids of a body model's mesh (`<name>_topology.npz` in SKIN_DIR)."""
    t = np.load(SKIN_DIR / f"{name}_topology.npz", allow_pickle=False)
    return {k: t[k] for k in t.files}


@lru_cache(maxsize=8)
def _skin(key: tuple) -> dict:
    subject = dict(key)
    path = skin_file(subject)
    if not path.exists():
        have = sorted(f"{s['set']}/{s['version']}/{s['id']}" for s in vendored_subjects())
        raise FileNotFoundError(f"no SOMA-X skin for subject {subject} ({path}); vendored: {have}")
    s = np.load(path, allow_pickle=False)
    t = topology(topology_name(subject))
    names = [str(n) for n in t["joint_names"]]
    owner = np.array([link_of(n) for n in names])[t["dominant"]]
    owner[t["inner"]] = ""
    joints = s["joints"].astype(float)
    V = s["verts"].astype(float)
    out = {"V": V, "F": t["faces"].astype(np.int64), "joints": joints, "names": names,
           "origin": {n: joints[i] for i, n in enumerate(names)}, "owner": owner,
           "seated": s["seated"].astype(float), "seated_ids": t["seated_ids"].astype(np.int64),
           "seated_deg": t["seated_deg"].astype(float), "meta": json.loads(str(s["meta"])),
           "sha": hashlib.sha1(path.read_bytes()).hexdigest()[:12]}
    if "armsdown_delta" in s.files:            # the arms-down skin (exported in ARMS_DOWN_DEG's pose)
        out["armsdown"] = V + s["armsdown_delta"].astype(float)
        out["armsdown_joints"] = s["armsdown_joints"].astype(float)
        out["armsdown_R"] = s["armsdown_R"].astype(float)
    return out


def skin(subject: dict | None = None) -> dict:
    """The subject's SOMA-X skin (body.xml's native frame, T-pose): V (V,3), F (F,3), joints (77,3), names,
    origin {joint: (3,)}, owner (V,) MuJoCo link per vertex ("" = not skin), seated (K,S,3) of seated_ids at
    seated_deg."""
    from .body import DEFAULT_SUBJECT
    s = {**DEFAULT_SUBJECT, **(subject or {})}
    return _skin(tuple(sorted((k, s[k]) for k in ("set", "version", "id"))))


def link_of(joint: str) -> str:
    """The MuJoCo link that carries a SOMA joint's skin (the body builder's rule; hand joints keep their own
    names: the v2 hand handles them)."""
    if joint in ("HeadEnd", "Jaw", "LeftEye", "RightEye"):
        return "Head"
    if joint.endswith("ToeEnd"):
        return joint.replace("ToeEnd", "ToeBase")
    return joint


# The arms-down pose the trunk, clavicle, neck and upper-arm colliders are fitted to: drink_water's seated start
# (poses.py seated_hands_under_table on c000, capsule body: shoulder abduction 16 deg, internal rotation 35, elbow 71,
# both sides), anatomical hinge angles of body.py (deg). With colliders fitted to the T-pose skin the trunk fills the
# armpit and the hanging upper arm starts up to 87 mm inside the chest.
ARMS_DOWN_DEG = {"clav_elev": 0.0, "clav_prot": 0.0, "shoulder_flex": 1.0, "shoulder_abd": 16.0, "shoulder_rot": 35.0,
                 "elbow_flex": 71.0, "forearm_pron": 33.0, "wrist_flex": -36.0, "wrist_dev": 4.0}
ARMS_DOWN_POSE_FILE = SKIN_DIR / "arms_down_pose.json"


def arms_down_local() -> dict[str, np.ndarray]:
    """{SOMA joint: 3x3 local rotation relative to the T-pose, native frame} of the arms-down pose: each link's
    anatomical hinges (body.BODY_JOINTS, applied in order, angles relative to their T-pose ref; the left side
    mirrored), the frames being world-aligned at the T-pose as SOMA-X takes a joint's rotation."""
    from scipy.spatial.transform import Rotation
    from .body import BODY_JOINTS, mirror_axis
    out = {}
    for side in ("Right", "Left"):
        for st in ("Shoulder", "Arm", "ForeArm", "Hand"):
            R = np.eye(3)
            for jd in BODY_JOINTS[st]:
                q = np.deg2rad(ARMS_DOWN_DEG.get(jd.suffix, jd.ref) - jd.ref)
                a = np.asarray(mirror_axis(jd.axis, side == "Left"), float)
                R = R @ Rotation.from_rotvec(q * a).as_matrix()
            out[f"{side}{st}"] = R
    return out


def write_arms_down_pose(path: Path = ARMS_DOWN_POSE_FILE) -> Path:
    """The arms-down pose for the skin export (JSON: degrees, local rotations)."""
    path.write_text(json.dumps({"degrees": ARMS_DOWN_DEG, "frame": "native (z up, faces -y, left +x), local rotation "
                                "relative to the T-pose in T-pose-aligned frames",
                                "local": {k: v.tolist() for k, v in arms_down_local().items()}}, indent=1))
    return path


# =================================================================================================================
# geometry
# =================================================================================================================
@dataclass
class Capsule:
    p0: np.ndarray
    p1: np.ndarray
    radius: float

    def moved(self, R: np.ndarray, t: np.ndarray) -> "Capsule":
        return Capsule(R @ self.p0 + t, R @ self.p1 + t, self.radius)

    def as_list(self) -> list:
        return [*map(float, self.p0), *map(float, self.p1), float(self.radius)]


def seg_dist(X: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    d = p1 - p0
    t = np.clip(((X - p0) @ d) / max(float(d @ d), 1e-18), 0.0, 1.0)
    return np.linalg.norm(X - (p0 + t[:, None] * d), axis=1)


def capsule_sdf(X: np.ndarray, caps) -> np.ndarray:
    """Signed distance (N,) of points to the union of capsules (Capsule or (p0, p1, r)); +inf if none."""
    out = np.full(len(X), np.inf)
    for c in caps:
        p0, p1, r = (c.p0, c.p1, c.radius) if isinstance(c, Capsule) else c
        out = np.minimum(out, seg_dist(X, np.asarray(p0, float), np.asarray(p1, float)) - r)
    return out


def sample_capsule(c: Capsule, spacing: float = 0.002) -> np.ndarray:
    """Points on a capsule's surface, about `spacing` apart."""
    p0, p1, r = c.p0, c.p1, c.radius
    L = float(np.linalg.norm(p1 - p0))
    u = (p1 - p0) / L if L > 1e-9 else np.array([0.0, 0.0, 1.0])
    e1 = np.cross(u, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 0.3:
        e1 = np.cross(u, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    na = max(8, int(np.ceil(2 * np.pi * r / spacing)))
    ang = np.linspace(0, 2 * np.pi, na, endpoint=False)
    ring = np.outer(np.cos(ang), e1) + np.outer(np.sin(ang), e2)
    nl = max(1, int(np.ceil(L / spacing)) + 1)
    pts = [p0 + t * (p1 - p0) + r * ring for t in np.linspace(0, 1, nl)]
    nh = max(2, int(np.ceil(0.5 * np.pi * r / spacing)))
    for end, sgn in ((p0, -1.0), (p1, 1.0)):
        for th in np.linspace(0, 0.5 * np.pi, nh)[1:]:
            k = max(1, int(np.ceil(na * np.cos(th))))
            a = np.linspace(0, 2 * np.pi, k, endpoint=False)
            rr = np.outer(np.cos(a), e1) + np.outer(np.sin(a), e2)
            pts.append(end + r * (np.cos(th) * rr + np.sin(th) * sgn * u))
    return np.vstack(pts)


def _closest_on_triangles(P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray):
    """Closest points on triangles (A, B, C) (N,3 each) to points P (N,3), and their barycentric coordinates
    (Ericson, Real-Time Collision Detection, 5.1.5; vectorised)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = P - B
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = P - C
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    n = len(P)
    bary = np.zeros((n, 3))
    done = np.zeros(n, bool)

    def put(mask, w):
        nonlocal done
        m = mask & ~done
        bary[m] = w[m]
        done |= m

    one = np.ones(n)
    z = np.zeros(n)
    put((d1 <= 0) & (d2 <= 0), np.c_[one, z, z])
    put((d3 >= 0) & (d4 <= d3), np.c_[z, one, z])
    put((d6 >= 0) & (d5 <= d6), np.c_[z, z, one])
    with np.errstate(divide="ignore", invalid="ignore"):
        v = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.c_[1 - v, v, z])
        w = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.c_[1 - w, z, w])
        w2 = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), np.c_[z, 1 - w2, w2])
        den = 1.0 / (va + vb + vc)
        vv, ww = vb * den, vc * den
        put(np.ones(n, bool), np.c_[1 - vv - ww, vv, ww])
    Q = bary[:, :1] * A + bary[:, 1:2] * B + bary[:, 2:] * C
    return Q, bary


class SkinSDF:
    """Signed distance to a closed triangle mesh (positive outside): closest point among the triangles around the
    nearest vertices, signed by the barycentric blend of the vertex normals there."""

    def __init__(self, V: np.ndarray, F: np.ndarray, k: int = 12, occupancy: "Occupancy | None" = None):
        import trimesh
        self.occ = occupancy
        F = np.asarray(F, np.int64)
        used, F = np.unique(F, return_inverse=True)            # drop vertices no face uses
        self.V, self.F = np.asarray(V, float)[used], F.reshape(-1, 3)
        mesh = trimesh.Trimesh(self.V, self.F, process=False)
        self.N = np.asarray(mesh.vertex_normals, float)
        self.tree = cKDTree(self.V)
        self.k = k
        vf = [[] for _ in range(len(self.V))]
        for fi, f in enumerate(self.F):
            for v in f:
                vf[v].append(fi)
        width = max(len(x) for x in vf)
        self.vf = np.full((len(self.V), width), -1, np.int64)
        for v, fs in enumerate(vf):
            self.vf[v, :len(fs)] = fs

    def __call__(self, P: np.ndarray, chunk: int = 20000) -> np.ndarray:
        P = np.asarray(P, float)
        out = np.empty(len(P))
        for i in range(0, len(P), chunk):
            out[i:i + chunk] = self._sdf(P[i:i + chunk])
        if self.occ is not None:                   # far from the skin: the occupancy decides the sign
            far = np.abs(out) > 2 * self.occ.pitch
            if far.any():
                out[far] = np.where(self.occ.inside(P[far]), -1.0, 1.0) * np.abs(out[far])
        return out

    def _sdf(self, P):
        _, nv = self.tree.query(P, k=self.k)
        cand = self.vf[nv].reshape(len(P), -1)                      # candidate faces (with -1 and repeats)
        best = np.full(len(P), np.inf)
        sign = np.ones(len(P))
        for j in range(cand.shape[1]):
            f = cand[:, j]
            ok = f >= 0
            if not ok.any():
                continue
            idx = np.where(ok)[0]
            tri = self.F[f[idx]]
            Q, w = _closest_on_triangles(P[idx], self.V[tri[:, 0]], self.V[tri[:, 1]], self.V[tri[:, 2]])
            d = np.linalg.norm(P[idx] - Q, axis=1)
            better = d < best[idx]
            if better.any():
                ii = idx[better]
                n = np.einsum("ij,ijk->ik", w[better], self.N[tri[better]])
                best[ii] = d[better]
                sign[ii] = np.where(np.einsum("ij,ij->i", P[ii] - Q[better], n) >= 0, 1.0, -1.0)
        return best * sign


# =================================================================================================================
# fitting
# =================================================================================================================
def _perp(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e1 = np.cross(u, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 0.3:
        e1 = np.cross(u, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def init_stack(X: np.ndarray, k: int, s: np.ndarray, a: np.ndarray) -> list[Capsule]:
    """k capsules along direction a, stacked along direction s (quantile slices of X along s); each spans its
    slice's extent along a, radius half its extent along s x a."""
    s = s / np.linalg.norm(s)
    a = a - (a @ s) * s
    a /= np.linalg.norm(a)
    b = np.cross(s, a)
    t = X @ s
    edges = np.quantile(t, np.linspace(0, 1, k + 1))
    out = []
    for i in range(k):
        Y = X[(t >= edges[i]) & (t <= edges[i + 1])]
        c = Y.mean(0)
        lo_b, hi_b = np.percentile((Y - c) @ b, [3, 97])
        lo_s, hi_s = np.percentile((Y - c) @ s, [3, 97])
        r = 0.5 * min(hi_b - lo_b, max(hi_s - lo_s, 0.5 * (hi_b - lo_b)))
        r = max(r, 0.003)
        c = c + 0.5 * (lo_b + hi_b) * b
        lo_a, hi_a = np.percentile((Y - c) @ a, [3, 97])
        p0, p1 = c + (lo_a + r) * a, c + (hi_a - r) * a
        if (hi_a - lo_a) < 2 * r:
            p0 = p1 = c + 0.5 * (lo_a + hi_a) * a
        out.append(Capsule(p0, p1, r))
    return out


LOCAL_FAR = 0.025                      # LocalSkin trusts the tangent plane's sign within this of a skin vertex


class Occupancy:
    """Inside / outside of a closed (possibly self-intersecting) triangle mesh from its filled voxelisation: robust
    where a normal-based sign is not (a heavy subject's inner thighs, or a seated thigh, pass through each other's
    skin; points deep inside a link)."""

    def __init__(self, V: np.ndarray, F: np.ndarray, pitch: float = 0.004):
        import trimesh
        vox = trimesh.Trimesh(V, F, process=False).voxelized(pitch).fill()
        self.matrix = np.asarray(vox.matrix, bool)
        self.T = np.asarray(vox.transform, float)
        self.pitch = pitch

    def inside(self, P: np.ndarray) -> np.ndarray:
        idx = np.round((np.asarray(P, float) - self.T[:3, 3]) / np.diag(self.T)[:3]).astype(np.int64)
        ok = ((idx >= 0) & (idx < self.matrix.shape)).all(1)
        out = np.zeros(len(P), bool)
        out[ok] = self.matrix[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        return out


class LocalSkin:
    """A fast approximation of the skin's signed distance near the surface, for the fit: the distance of a point
    from the tangent plane of its nearest skin vertex, (q - v) . n_v (positive outside); farther than LOCAL_FAR from
    every skin vertex, signed by the occupancy (if given)."""

    def __init__(self, V: np.ndarray, F: np.ndarray, mask: np.ndarray | None = None,
                 occupancy: "Occupancy | None" = None):
        import trimesh
        N = np.asarray(trimesh.Trimesh(V, F, process=False).vertex_normals, float)
        keep = np.ones(len(V), bool) if mask is None else mask
        self.V, self.N = V[keep], N[keep]
        self.tree = cKDTree(self.V)
        self.occ = occupancy

    def __call__(self, Q: np.ndarray) -> np.ndarray:
        dn, i = self.tree.query(Q)
        out = np.einsum("ij,ij->i", Q - self.V[i], self.N[i])
        if self.occ is not None:                   # deep inside / far outside: the occupancy decides the sign
            far = dn > LOCAL_FAR
            if far.any():
                out[far] = np.where(self.occ.inside(Q[far]), -1.0, 1.0) * np.abs(out[far])
        return out


def _surface_template(n_ring: int = 12):
    """Unit samples of a capsule surface: (t along the axis in [0, 1], cos, sin, axial cap offset in [-1, 1])."""
    ang = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
    rows = []
    for t in np.linspace(0, 1, 7):
        rows += [(t, np.cos(a), np.sin(a), 0.0) for a in ang]
    for end, sgn in ((0.0, -1.0), (1.0, 1.0)):
        for th in (np.pi / 6, np.pi / 3):
            rows += [(end, np.cos(th) * np.cos(a), np.cos(th) * np.sin(a), sgn * np.sin(th)) for a in ang[::2]]
        rows.append((end, 0.0, 0.0, sgn))
    return np.array(rows)


SURF = _surface_template()


def _surface_points(p0, p1, r) -> np.ndarray:
    d = p1 - p0
    L = float(np.linalg.norm(d))
    u = d / L if L > 1e-9 else np.array([0.0, 0.0, 1.0])
    e1, e2 = _perp(u)
    T = SURF
    return (p0 + np.outer(T[:, 0], d) + r * (np.outer(T[:, 1], e1) + np.outer(T[:, 2], e2) + np.outer(T[:, 3], u)))


def fit_capsules(X: np.ndarray, init: list[Capsule], guard: np.ndarray | None = None,
                 keepout: np.ndarray | None = None, keepout_margin: float = 0.0, delta: float = BODY_DELTA,
                 in_weight: float = IN_WEIGHT, weights: np.ndarray | None = None, box_margin: float = 0.02,
                 r_bounds: tuple[float, float] = (0.002, 0.25), fixed: dict | None = None,
                 surface=None, in_free: float = BODY_IN_FREE, support: np.ndarray | None = None,
                 max_nfev: int = 400, sym_x0: float | None = None) -> tuple[list[Capsule], float]:
    """Least-squares capsules to skin points X (see the module docstring): returns (capsules, cost).
    weights: per-point weights of X. fixed: {capsule index: {"p0": bool, "p1": bool, "r": bool}} keeps those end
    points (and radius).
    surface: a signed distance to the skin (LocalSkin): samples of every capsule's surface outside the skin are
    penalised like an own vertex inside a capsule. in_free: how far a collider may stand out of the skin (an own
    vertex inside it, a surface sample outside the skin) before the IN_WEIGHT penalty starts. support: skin points the
    union's surface must pass through (both signs penalised; together they weigh SUPPORT_SHARE of X).
    sym_x0: fit a set that is exactly mirror-symmetric about the plane x = sym_x0 (`sym_parameters`; `fixed` is
    ignored)."""
    k = len(init)
    guard = np.zeros((0, 3)) if guard is None else guard
    keepout = np.zeros((0, 3)) if keepout is None else keepout
    w = np.ones(len(X)) if weights is None else np.asarray(weights, float)
    sw = np.sqrt(w / w.mean())
    lo_box = X.min(0) - box_margin
    hi_box = X.max(0) + box_margin
    x0 = np.concatenate([np.r_[c.p0, c.p1, c.radius] for c in init])
    lo = np.concatenate([np.r_[lo_box, lo_box, r_bounds[0]] for _ in range(k)])
    hi = np.concatenate([np.r_[hi_box, hi_box, r_bounds[1]] for _ in range(k)])
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
    free = np.ones(len(x0), bool)
    for i, f in (fixed or {}).items():
        if f.get("p0"):
            free[7 * i:7 * i + 3] = False
        if f.get("p1"):
            free[7 * i + 3:7 * i + 6] = False
        if f.get("r"):
            free[7 * i + 6] = False
    base = x0.copy()
    x_scale = np.where(np.tile(np.r_[np.zeros(6, bool), True], k)[free], 0.003, 0.01)
    expand = None
    if sym_x0 is not None:
        xr, lo_r, hi_r, x_scale, expand = sym_parameters(init, sym_x0, lo_box, hi_box, r_bounds)
    # the surface penalty counts like ~ as many points as X has (each capsule's samples share it)
    sws = np.sqrt(len(X) / (k * len(SURF))) if surface is not None else 0.0
    support = np.zeros((0, 3)) if support is None else support
    ssup = np.sqrt(SUPPORT_SHARE * len(X) / max(len(support), 1))

    def caps(xf):
        if expand is not None:
            return expand(xf)
        x = base.copy()
        x[free] = xf
        return [(x[7 * i:7 * i + 3], x[7 * i + 3:7 * i + 6], x[7 * i + 6]) for i in range(k)]

    def resid(xf):
        c = caps(xf)
        s = capsule_sdf(X, c)
        big = s > delta
        r = np.where(s < -in_free, in_weight * (s + in_free) - in_free, s)
        r[big] = np.sqrt(2 * delta * s[big] - delta * delta)
        parts = [r * sw]
        if len(guard):
            parts.append(in_weight * np.minimum(capsule_sdf(guard, c) + in_free, 0.0))
        if len(keepout):
            parts.append(CAVITY_WEIGHT * np.minimum(capsule_sdf(keepout, c) - keepout_margin, 0.0))
        if len(support):
            parts.append(ssup * capsule_sdf(support, c))
        if surface is not None:
            Q = np.vstack([_surface_points(*ci) for ci in c])
            parts.append(sws * in_weight * np.maximum(surface(Q) - in_free, 0.0))
        return np.concatenate(parts)

    if expand is not None:
        sol = least_squares(resid, xr, bounds=(lo_r, hi_r), x_scale=x_scale, max_nfev=max_nfev, method="trf")
    else:
        sol = least_squares(resid, x0[free], bounds=(lo[free], hi[free]), x_scale=x_scale, max_nfev=max_nfev,
                            method="trf")
    out = [Capsule(np.array(p0, float), np.array(p1, float), float(r)) for p0, p1, r in caps(sol.x)]
    return out, float(sol.cost)


# ---- mirror symmetry (symmetric subjects: SMPL-X's generated bodies have mirror-averaged joints) ----------------------
def _mirror_point(p: np.ndarray, x0: float) -> np.ndarray:
    return np.array([2.0 * x0 - p[0], p[1], p[2]])


def _cap_mismatch(a: Capsule, b: Capsule) -> tuple[float, bool]:
    """(max end-point distance + radius difference, ends swapped?) of the better end order."""
    d0 = max(np.linalg.norm(a.p0 - b.p0), np.linalg.norm(a.p1 - b.p1))
    d1 = max(np.linalg.norm(a.p0 - b.p1), np.linalg.norm(a.p1 - b.p0))
    return (min(d0, d1) + abs(a.radius - b.radius), bool(d1 < d0))


def sym_structure(caps: list[Capsule], x0: float) -> list[tuple]:
    """How a capsule set maps onto its mirror image about x = x0: ("plane", i) a capsule in the midsagittal plane
    (each end its own mirror), ("cross", i) one lying across it (its ends swap), ("pair", i, j) two mirror images.
    Greedy by cost (a capsule's distance to its own mirror, or to its partner's mirror), so a slightly asymmetric fit
    of a symmetric body keeps its structure."""
    M = lambda c: Capsule(_mirror_point(c.p0, x0), _mirror_point(c.p1, x0), c.radius)
    cand = []
    for i, c in enumerate(caps):
        d, sw = _cap_mismatch(c, M(c))
        cand.append((d, ("cross", i) if sw else ("plane", i)))
        for j in range(i + 1, len(caps)):
            cand.append((_cap_mismatch(c, M(caps[j]))[0], ("pair", i, j)))
    used, out = set(), []
    for _, k in sorted(cand, key=lambda t: t[0]):
        idx = k[1:]
        if used.isdisjoint(idx):
            out.append(k)
            used.update(idx)
    return out


def sym_parameters(init: list[Capsule], x0: float, lo_box, hi_box, r_bounds):
    """A mirror-symmetric parameterisation of a capsule set about x = x0 (sym_structure): (x, lo, hi, x_scale,
    expand), expand(x) -> [(p0, p1, r)] in init's order. plane: (y0, z0, y1, z1, r) with both ends at x = x0; cross:
    (p0, r), p1 = mirror(p0); pair (i, j): capsule i's (p0, p1, r), j = its mirror. Starting values: each capsule
    averaged with its partner's mirror image."""
    kinds = sym_structure(init, x0)
    x, lo, hi, sc = [], [], [], []
    for k in kinds:
        if k[0] == "plane":
            c = init[k[1]]
            x += [c.p0[1], c.p0[2], c.p1[1], c.p1[2], c.radius]
            lo += [lo_box[1], lo_box[2], lo_box[1], lo_box[2], r_bounds[0]]
            hi += [hi_box[1], hi_box[2], hi_box[1], hi_box[2], r_bounds[1]]
            sc += [0.01] * 4 + [0.003]
        elif k[0] == "cross":
            c = init[k[1]]
            p0 = 0.5 * (c.p0 + _mirror_point(c.p1, x0))
            x += [*p0, c.radius]
            lo += [*lo_box, r_bounds[0]]
            hi += [*hi_box, r_bounds[1]]
            sc += [0.01] * 3 + [0.003]
        else:
            a, b = init[k[1]], init[k[2]]
            Mb = Capsule(_mirror_point(b.p0, x0), _mirror_point(b.p1, x0), b.radius)
            if _cap_mismatch(a, Mb)[1]:
                Mb = Capsule(Mb.p1, Mb.p0, Mb.radius)
            x += [*(0.5 * (a.p0 + Mb.p0)), *(0.5 * (a.p1 + Mb.p1)), 0.5 * (a.radius + b.radius)]
            lo += [*lo_box, *lo_box, r_bounds[0]]
            hi += [*hi_box, *hi_box, r_bounds[1]]
            sc += [0.01] * 6 + [0.003]
    x, lo, hi = np.array(x, float), np.array(lo, float), np.array(hi, float)
    x = np.clip(x, lo + 1e-9, hi - 1e-9)
    n = len(init)

    def expand(v):
        out: list = [None] * n
        o = 0
        for k in kinds:
            if k[0] == "plane":
                y0, z0, y1, z1, r = v[o:o + 5]
                out[k[1]] = (np.array([x0, y0, z0]), np.array([x0, y1, z1]), r)
                o += 5
            elif k[0] == "cross":
                p0 = np.asarray(v[o:o + 3], float)
                out[k[1]] = (p0, _mirror_point(p0, x0), v[o + 3])
                o += 4
            else:
                p0, p1, r = np.asarray(v[o:o + 3], float), np.asarray(v[o + 3:o + 6], float), v[o + 6]
                out[k[1]] = (p0, p1, r)
                out[k[2]] = (_mirror_point(p0, x0), _mirror_point(p1, x0), r)
                o += 7
        return out
    return x, lo, hi, np.array(sc, float), expand


def init_tube(X: np.ndarray, n_seg: int, n_par: int, u: np.ndarray) -> list[Capsule]:
    """n_seg x n_par capsules along direction u: n_seg slices along u, each with n_par parallel capsules spread along
    the slice's major cross-section axis (an elliptical limb section is two overlapping circles)."""
    u = u / np.linalg.norm(u)
    t = X @ u
    edges = np.quantile(t, np.linspace(0, 1, n_seg + 1))
    out = []
    for i in range(n_seg):
        Y = X[(t >= edges[i]) & (t <= edges[i + 1])]
        c = Y.mean(0)
        P = (Y - c) - np.outer((Y - c) @ u, u)
        ev, evec = np.linalg.eigh(P.T @ P)
        maj, mnr = evec[:, 2], evec[:, 1]
        a = 0.5 * float(np.ptp(np.percentile(P @ maj, [3, 97])))
        b = 0.5 * float(np.ptp(np.percentile(P @ mnr, [3, 97])))
        c = c + 0.5 * float(np.sum(np.percentile(P @ maj, [3, 97]))) * maj + \
            0.5 * float(np.sum(np.percentile(P @ mnr, [3, 97]))) * mnr
        c = c - u * (c @ u)
        r = b if n_par > 1 else 0.5 * (a + b)
        lo_t, hi_t = edges[i] + (r if i == 0 else 0.0), edges[i + 1] - (r if i == n_seg - 1 else 0.0)
        if lo_t > hi_t:
            lo_t = hi_t = 0.5 * (edges[i] + edges[i + 1])
        offs = np.linspace(-(a - r), a - r, n_par) if n_par > 1 else [0.0]
        for o in offs:
            out.append(Capsule(c + o * maj + lo_t * u, c + o * maj + hi_t * u, max(r, 0.003)))
    return out


# =================================================================================================================
# the body plan
# =================================================================================================================
# Per link stem: candidate layouts, smallest first; the first whose fit puts >= SELECT_WITHIN of the link's skin
# within +-3 mm wins, else the best one. ("tube", n_seg, n_par, axis): n_seg slices along the axis with n_par
# parallel capsules each (spread along the slice's major cross-section axis); ("stack", k, s, a): k capsules along a
# stacked along s. Axes: "bone" (link origin -> child origin) or x / y / z of the native frame (x: the subject's
# left, y: back, z: up).
BONE_CHILD = {"Hips": "Spine1", "Spine1": "Spine2", "Spine2": "Chest", "Chest": "Neck1", "Neck1": "Neck2",
              "Neck2": "Head", "Head": "HeadEnd", "Shoulder": "Arm", "Arm": "ForeArm", "ForeArm": "Hand",
              "Leg": "Shin", "Shin": "Foot", "Foot": "ToeBase", "ToeBase": "ToeEnd"}
PLAN: dict[str, list[tuple]] = {
    "Hips": [("tube", 2, 3, "z"), ("tube", 2, 4, "z"), ("tube", 3, 3, "z"), ("tube", 3, 4, "z")],
    "Spine1": [("stack", 2, "z", "x"), ("stack", 3, "z", "x"), ("stack", 4, "z", "x"), ("tube", 2, 2, "z"),
               ("tube", 2, 3, "z")],
    "Spine2": [("stack", 2, "z", "x"), ("stack", 3, "z", "x"), ("stack", 4, "z", "x"), ("tube", 2, 2, "z"),
               ("tube", 2, 3, "z")],
    "Chest": [("tube", 2, 3, "z"), ("tube", 2, 4, "z"), ("tube", 3, 4, "z"), ("tube", 4, 3, "z"), ("stack", 8, "z", "x"),
              ("tube", 5, 3, "z"), ("tube", 4, 4, "z")],
    "Neck1": [("tube", 1, 1, "bone"), ("tube", 1, 2, "bone")],
    "Neck2": [("tube", 1, 1, "bone"), ("tube", 1, 2, "bone")],
    "Head": [("tube", 2, 2, "z"), ("tube", 3, 2, "z"), ("tube", 3, 3, "z")],
    "Shoulder": [("tube", 1, 2, "bone"), ("tube", 2, 2, "bone"), ("tube", 2, 3, "bone")],
    "Arm": [("tube", 2, 2, "bone"), ("tube", 3, 2, "bone"), ("tube", 4, 2, "bone")],
    "ForeArm": [("tube", 2, 2, "bone"), ("tube", 3, 2, "bone")],
    "Leg": [("tube", 2, 2, "bone"), ("tube", 3, 2, "bone"), ("tube", 4, 2, "bone")],
    "Shin": [("tube", 2, 2, "bone"), ("tube", 3, 2, "bone"), ("tube", 4, 2, "bone")],
    "Foot": [("stack", 2, "x", "y"), ("stack", 3, "x", "y")],
    "ToeBase": [("stack", 2, "y", "x"), ("stack", 3, "y", "x")],
}
SELECT_WITHIN = 0.85                   # (FIT_VERSION <= 3: the first layout reaching this won; now every layout is fit)
# Fitting strategy (FIT_VERSION 4; measured 2026-11-13 on SMPL-X neutral and c000, within +-3 mm of the link's fit skin):
# the least-squares fit stops in a local minimum after 30-60 evaluations (the union's min() is non-smooth), and the
# result moves by up to +-0.1 with the initialisation (SMPL-X chest, tube 4x3: 0.51-0.68 over five starts), so each
# layout is fit from N_STARTS initialisations (the slice-based one, then jittered copies) and the best kept. Capsules
# along a smooth trunk cannot follow small features (ears, nose, chin, the flank under the armpit), so the chosen fit
# is then grown greedily: a capsule is placed under the largest connected cluster of skin outside the union (> 3 mm)
# and everything refit, kept if it adds ADD_MIN_GAIN (SMPL-X head 0.53 -> 0.71 with 6 added, c000 0.65 -> 0.84).
# Smoothing the min (log-sum-exp, 0.5-1 mm) and reweighting toward the +-3 mm band (IRLS) gained nothing consistent.
# The chest layouts go up to 15-16 capsules: SMPL-X's chest-owned skin is wide and short with lateral wings under the
# armpits, and after the arm keep-out (stage 2) it reached 0.57 with 12 capsules, 0.67 with tube 5x3 / 4x4. SMPL-X's
# Spine1 fits stacked capsules across the body badly (stack 4: 0.65) and two pairs along z well (tube 2x2: 0.99).
N_STARTS = 5
JITTER_M = 0.006                       # extra starts: end points moved by N(0, 6 mm), radius x (1 + N(0, 0.1))
CAPSULE_COST = 0.004                   # layout choice: maximise within3 - CAPSULE_COST x capsules
MAX_ADD = {"Head": 6, "Chest": 4, "Hips": 4}       # greedy capsules per link stem (others MAX_ADD_DEFAULT)
MAX_ADD_DEFAULT = 2
ADD_MIN_GAIN = 0.005                   # an added capsule must raise within3 by this much
ADD_CLUSTER_RADIUS = 0.008             # skin outside the union by > 3 mm, linked within this radius, is one cluster, m
ADD_MIN_POINTS = 12                    # smallest cluster a capsule is added for (vertices)
# Left / right: each side is fit on its own, then (symmetrize) a pair takes one side's fit mirrored about the
# midsagittal plane (x of the Hips origin) when that scores higher on both sides together than the two separate fits.
# Both bodies are close to symmetric (mirrored nearest-vertex distance, T-pose: SMPL-X neutral median 0.37 mm, max
# 3.0 mm, joints exactly symmetric since its generator 3; c000 median 0.23 mm, joints within 0.3 mm, the clavicle
# 0.9 mm), and the fit's chaotic dependence on the start otherwise gives the two sides different layouts and quality.
MIRROR_PAIRS = True
# Exact symmetry (2026-11-13, drink_water): on the mirror-symmetric SMPL-X body the separate fits differed by up to
# 76 mm (shin), 50 (foot), 37 (thigh) and 23-51 mm in 6 of the 12 pelvis capsules, and the seated start loaded the
# left foot 64 N, the right 50 N. A symmetric subject (symmetric_subject) gets exactly mirrored left / right links
# (the better side of the two fits, mirrored in link frames) and midline links (pelvis, spine, chest, neck, head)
# fitted with a mirror-symmetric parameterisation (fit_capsules sym_x0: capsules in the midsagittal plane, across it,
# or in mirrored pairs), through every stage (seated, arms down, the chest's arm keep-out, the greedy capsules).
SYMMETRIC_FIT = True
BODY_LINKS = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head") + tuple(
    f"{s}{l}" for s in ("Right", "Left") for l in ("Shoulder", "Arm", "ForeArm", "Leg", "Shin", "Foot", "ToeBase"))
REGIONS = {"pelvis": ("Hips",), "torso": ("Spine1", "Spine2", "Chest"), "head": ("Neck1", "Neck2", "Head"),
           "arm": ("Shoulder", "Arm", "ForeArm"), "legs": ("Leg", "Shin"), "feet": ("Foot", "ToeBase")}


def region_of(link: str) -> str:
    st = _stem(link)
    if st.startswith("Hand"):
        return "hand"
    return next(r for r, stems in REGIONS.items() if st in stems)


def _stem(link: str) -> str:
    return link.removeprefix("Left").removeprefix("Right")


def _axis(name, link, sk):
    if name == "bone":
        child = BONE_CHILD[_stem(link)]
        side = "Left" if link.startswith("Left") else "Right" if link.startswith("Right") else ""
        cn = child if child.startswith(("Spine", "Chest", "Neck", "Head")) else side + child
        return sk["origin"][cn] - sk["origin"][link]
    return {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}[name]


def flex(deg: float) -> np.ndarray:
    """A hip flexed by deg (knee forward and up, the native frame: about -x; as the body builder flexes it)."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(-np.deg2rad(deg) * np.array([1.0, 0, 0])).as_matrix()


def _tw_capsule_top(points: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """The upper end-cap centre of the body builder's bone-line capsule of a thigh (its capsule fit,
    copied in part: radius = median distance to the bone line, the axis spans the 2nd-98th percentile along the bone
    shortened by the radius): where its seated hull begins (segments.thigh)."""
    d = direction / np.linalg.norm(direction)
    rel = points - origin
    t = rel @ d
    radius = float(np.median(np.linalg.norm(rel - np.outer(t, d), axis=1)))
    lo, hi = np.percentile(t, [2, 98])
    a, b = lo + radius, hi - radius
    if a > b:
        a = 0.5 * (lo + hi)
    return origin + a * d


@lru_cache(maxsize=8)
def _fit_owner_cached(key: tuple) -> np.ndarray:
    sk = _skin(key)
    own = sk["owner"].copy()
    hip_y = 0.5 * (sk["origin"]["LeftLeg"][1] + sk["origin"]["RightLeg"][1])
    for t in ("LeftLeg", "RightLeg"):
        m = own == t
        u = sk["origin"][t.replace("Leg", "Shin")] - sk["origin"][t]
        top = _tw_capsule_top(sk["V"][m], sk["origin"][t], u)
        above = m & ((sk["V"] - top) @ u < 0) & (sk["V"][:, 1] > hip_y)
        own[above] = "Hips"
    return own


def fit_owner(sk: dict) -> np.ndarray:
    """The collider each skin vertex is fitted to (and measured against): the dominant joint's link, except the skin
    of a thigh above where body.xml's seated thigh hull begins and behind the hip joints (the gluteal mass: a
    sitter's support), which goes to the pelvis, as body.xml's buttocks hull."""
    return _fit_owner_cached(tuple(sorted((k, sk["meta"]["subject"][k]) for k in ("set", "version", "id"))))


SEATED_LINKS = ("Hips", "LeftLeg", "RightLeg")
SEATED_FIT_DEG = (70.0, 80.0)          # the seated skins fitted to (drink_water sits at ~75 deg hip flexion)


def seated_fit_index(sk: dict) -> list[int]:
    return [int(np.argmin(np.abs(sk["seated_deg"] - d))) for d in SEATED_FIT_DEG]


def is_seated_link(link: str) -> bool:
    """Links fitted to the seated skin (a sitter's support: the pelvis with the buttocks, and the thighs)."""
    return link in SEATED_LINKS


def seated_skin(sk: dict, k: int, link: str | None = None) -> np.ndarray:
    """(S, 3) the stored seated vertices (seated_ids) at flexion index k; for a thigh, turned back with that thigh
    about its hip joint into the T-pose frame (both thighs turn about one axis, x, through hip centres at one y, z)."""
    Y = sk["seated"][k]
    if link is not None and link != "Hips":
        hip = sk["origin"][link]
        Y = (Y - hip) @ flex(sk["seated_deg"][k]) + hip
    return Y


def seated_full(sk: dict, k: int, link: str | None = None) -> np.ndarray:
    """The whole skin (V, 3) seated at flexion index k: the stored seated vertices, the feet turned with their thigh
    (the knee stays straight), everything else as at the T-pose; for a thigh, the whole body turned back with that
    thigh (seated_skin)."""
    V = sk["V"].copy()
    V[sk["seated_ids"]] = sk["seated"][k]
    R = flex(sk["seated_deg"][k])
    for side in ("Left", "Right"):
        hip = sk["origin"][f"{side}Leg"]
        sel = np.isin(sk["owner"], (f"{side}Foot", f"{side}ToeBase"))
        sel[sk["seated_ids"]] = False
        V[sel] = (V[sel] - hip) @ R.T + hip
    if link is not None and link != "Hips":
        hip = sk["origin"][link]
        V = (V - hip) @ R + hip
    return V


class SeatedSkin:
    """LocalSkin of each stored seated body (the faces among seated_ids), combined by max: a point counts as inside
    only if it is inside every seated skin."""

    def __init__(self, sk: dict, link: str):
        mask = sk["owner"] != ""
        self.parts = []
        for k in seated_fit_index(sk):
            V = seated_full(sk, k, link)
            self.parts.append(LocalSkin(V, sk["F"], mask, Occupancy(V, sk["F"])))

    def __call__(self, Q: np.ndarray) -> np.ndarray:
        return np.max([p(Q) for p in self.parts], axis=0)


# (Spine1 / Spine2 stay on the T-pose skin: theirs does not change with the arms, and for a heavy subject the hanging
# arm's skin passes into the flank, whose guards then crushed their capsules: Spine2 0.05 within +-3 mm)
ARMSDOWN_LINKS = ("Chest", "Neck1", "Neck2", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm")
ARMSDOWN_BOTH: tuple = ()             # arms-down links also fitted to (and kept inside) the T-pose skin
GUARD_SPACING = 0.005                  # arms-down fit: other links' skin also sampled on its faces this densely, m


def is_armsdown_link(sk: dict, link: str) -> bool:
    """Links fitted to the arms-down skin (the trunk, clavicles, neck and upper arms), when the subject has one."""
    return "armsdown" in sk and link in ARMSDOWN_LINKS


def armsdown_skin(sk: dict, link: str) -> np.ndarray:
    """The whole arms-down skin (V, 3) turned back into `link`'s T-pose frame (x -> R^T (x - p) + o with the link's
    arms-down world rotation R and origin p, T-pose origin o): the trunk does not move, an arm does."""
    i = sk["names"].index(link)
    R, p, o = sk["armsdown_R"][i], sk["armsdown_joints"][i], sk["origin"][link]
    return (sk["armsdown"] - p) @ R + o


def _face_samples(V: np.ndarray, F: np.ndarray, spacing: float, seed: int = 0) -> np.ndarray:
    """Points on triangles (about one per spacing^2 of area, at least the centroid of each)."""
    A, B, Cc = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(B - A, Cc - A), axis=1)
    n = np.maximum(1, np.round(area / spacing ** 2).astype(int))
    idx = np.repeat(np.arange(len(F)), n)
    rng = np.random.default_rng(seed)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return A[idx] + u[:, None] * (B - A)[idx] + v[:, None] * (Cc - A)[idx]


def link_points(sk: dict, link: str) -> tuple[np.ndarray, np.ndarray]:
    """(own points, guard points) of a body link in the T-pose frame (native, world): its skin and the other links'
    skin within GUARD_RADIUS; for the seated links (is_seated_link) the stored seated skins (all flexions; a thigh's
    turned back with the thigh) instead of the standing one; for the arms-down links (is_armsdown_link) the arms-down
    skin turned back into the link's frame, the guard also sampled on the other links' faces (GUARD_SPACING: the
    hanging arm's skin against the chest's)."""
    own = fit_owner(sk)
    if is_armsdown_link(sk, link):
        Y = armsdown_skin(sk, link)
        X = Y[own == link]
        other = (own != link) & (own != "")
        F = sk["F"][other[sk["F"]].all(1)]
        G = np.vstack([Y[other], _face_samples(Y, F, GUARD_SPACING)])
        d, _ = cKDTree(X).query(G, distance_upper_bound=GUARD_RADIUS)
        G = G[np.isfinite(d)]
        if link in ARMSDOWN_BOTH:                 # also the T-pose skin (inside both)
            Xt = sk["V"][own == link]
            Gt = sk["V"][other]
            d, _ = cKDTree(Xt).query(Gt, distance_upper_bound=GUARD_RADIUS)
            X, G = np.vstack([X, Xt]), np.vstack([G, Gt[np.isfinite(d)]])
        return X, G
    if is_seated_link(link):
        ids = sk["seated_ids"]
        oi = own[ids]
        Xs, Gs = [], []
        for k in seated_fit_index(sk):
            Y = seated_skin(sk, k, link)
            Xs.append(Y[oi == link])
            Gs.append(Y[(oi != link) & (oi != "")])
        X = np.vstack(Xs)
        G = np.vstack(Gs)
    else:
        X = sk["V"][own == link]
        G = sk["V"][(own != link) & (own != "")]
    d, _ = cKDTree(X).query(G, distance_upper_bound=GUARD_RADIUS)
    return X, G[np.isfinite(d)]


def support_points(sk: dict, link: str) -> np.ndarray:
    """A seated link's lowest skin (T-pose frame): at each fitted flexion, with the thighs level (the pelvis reclined
    by 90 deg - flexion, as body.xml's seated buttocks hull), its seated vertices within SUPPORT_BAND of its lowest
    one. What a sitter rests on: the colliders must reach it."""
    own = fit_owner(sk)[sk["seated_ids"]]
    out = []
    for k in seated_fit_index(sk):
        a = np.deg2rad(90.0 - sk["seated_deg"][k])
        up = np.array([0.0, -np.sin(a), np.cos(a)])
        Y = sk["seated"][k][own == link]
        h = Y @ up
        sel = h <= h.min() + SUPPORT_BAND
        Z = seated_skin(sk, k, link)[own == link][sel]
        out.append(Z)
    return np.vstack(out)


def _local_skin(sk: dict, link: str | None = None):
    if link is not None and is_seated_link(link):
        key = (id(sk), "seated", link)
    elif link is not None and is_armsdown_link(sk, link) and link in ARMSDOWN_BOTH:
        key = (id(sk), "both", link if link.endswith(("Shoulder", "Arm")) else "trunk")
    elif link is not None and is_armsdown_link(sk, link):
        key = (id(sk), "armsdown", link if link.endswith(("Shoulder", "Arm")) else "trunk")
    else:
        key = (id(sk), "tpose")
    if key not in _LOCAL:
        if len(_LOCAL) > 8:
            _LOCAL.clear()
        if key[1] == "seated":
            _LOCAL[key] = SeatedSkin(sk, link)
        elif key[1] == "armsdown":
            Y = armsdown_skin(sk, link)
            _LOCAL[key] = LocalSkin(Y, sk["F"], sk["owner"] != "", Occupancy(Y, sk["F"]))
        elif key[1] == "both":
            _LOCAL[key] = MaxSkin([_local_skin(sk, None), _armsdown_only_skin(sk, link)])
        else:
            _LOCAL[key] = LocalSkin(sk["V"], sk["F"], sk["owner"] != "", Occupancy(sk["V"], sk["F"]))
    return _LOCAL[key]


_LOCAL: dict = {}


class MaxSkin:
    """Inside several skins at once: the max of their signed distances."""

    def __init__(self, parts):
        self.parts = parts

    def __call__(self, Q: np.ndarray) -> np.ndarray:
        return np.max([p(Q) for p in self.parts], axis=0)


def _armsdown_only_skin(sk: dict, link: str) -> LocalSkin:
    key = (id(sk), "armsdown", link if link.endswith(("Shoulder", "Arm")) else "trunk")
    if key not in _LOCAL:
        Y = armsdown_skin(sk, link)
        _LOCAL[key] = LocalSkin(Y, sk["F"], sk["owner"] != "", Occupancy(Y, sk["F"]))
    return _LOCAL[key]


def init_layout(X: np.ndarray, layout: tuple, link: str, sk: dict) -> list[Capsule]:
    if layout[0] == "tube":
        return init_tube(X, layout[1], layout[2], _axis(layout[3], link, sk))
    if layout[0] == "stack":
        return init_stack(X, layout[1], _axis(layout[2], link, sk), _axis(layout[3], link, sk))
    raise ValueError(layout)


def _within3(caps, X: np.ndarray) -> float:
    return float(np.mean(np.abs(capsule_sdf(X, caps)) <= 0.003))


def _jittered(caps: list[Capsule], rng) -> list[Capsule]:
    return [Capsule(c.p0 + rng.normal(0.0, JITTER_M, 3), c.p1 + rng.normal(0.0, JITTER_M, 3),
                    max(0.003, c.radius * (1.0 + rng.normal(0.0, 0.1)))) for c in caps]


def _multistart(X: np.ndarray, X_eval: np.ndarray, init: list[Capsule], rng, n: int = N_STARTS, **kw):
    """fit_capsules from `init` and n - 1 jittered copies of it: (best capsules, its within3 on X_eval, cost,
    [within3 per start])."""
    best, scores = None, []
    for k in range(n):
        caps, cost = fit_capsules(X, init if k == 0 else _jittered(init, rng), **kw)
        w = _within3(caps, X_eval)
        scores.append(round(w, 4))
        if best is None or w > best[1]:
            best = (caps, w, cost)
    return best[0], best[1], best[2], scores


def _cluster_capsule(P: np.ndarray, caps: list[Capsule]) -> Capsule:
    """A capsule under a cluster P of skin outside the union: its axis the cluster's principal direction across the
    outward direction (from the nearest capsule axis to the cluster's centroid), radius half the cluster's spread
    across, set one radius inside the skin."""
    c = P.mean(0)
    q = min((cc.p0 + np.clip((c - cc.p0) @ (cc.p1 - cc.p0) / max(float((cc.p1 - cc.p0) @ (cc.p1 - cc.p0)), 1e-18),
                             0.0, 1.0) * (cc.p1 - cc.p0) for cc in caps), key=lambda p: float(np.linalg.norm(c - p)))
    n = c - q
    n = n / max(float(np.linalg.norm(n)), 1e-9)
    Q = P - c
    Q = Q - np.outer(Q @ n, n)
    _, evec = np.linalg.eigh(Q.T @ Q)
    a, b = evec[:, 2], evec[:, 1]
    r = float(np.clip(0.5 * np.ptp(np.percentile(Q @ b, [5, 95])), 0.004, 0.03))
    lo, hi = np.percentile(Q @ a, [5, 95])
    ctr = c - r * n
    if hi - lo <= r:
        return Capsule(ctr.copy(), ctr.copy(), r)
    return Capsule(ctr + (lo + 0.5 * r) * a, ctr + (hi - 0.5 * r) * a, r)


def _outside_clusters(X: np.ndarray, s: np.ndarray) -> list[np.ndarray]:
    """Connected clusters (ADD_CLUSTER_RADIUS) of the points more than 3 mm outside the union, largest first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    out = np.nonzero(s > 0.003)[0]
    if len(out) < ADD_MIN_POINTS:
        return []
    pr = cKDTree(X[out]).query_pairs(ADD_CLUSTER_RADIUS, output_type="ndarray")
    n = len(out)
    _, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)), directed=False)
    cl = [out[lab == i] for i in np.unique(lab)]
    return sorted((c for c in cl if len(c) >= ADD_MIN_POINTS), key=len, reverse=True)


def _augment(X: np.ndarray, X_eval: np.ndarray, caps: list[Capsule], max_add: int, **kw):
    """Greedy capsules on the largest clusters of X_eval outside the union (the two largest tried per round), each
    kept if it adds ADD_MIN_GAIN within3 after refitting every capsule: (capsules, within3, [(cluster size, within3)]).
    With kw["sym_x0"] (a symmetric fit) a cluster off the midsagittal plane gets its capsule and that capsule's mirror
    image."""
    w = _within3(caps, X_eval)
    hist = []
    x0 = kw.get("sym_x0")
    for _ in range(max_add):
        added = False
        for cl in _outside_clusters(X_eval, capsule_sdf(X_eval, caps))[:2]:
            c = _cluster_capsule(X_eval[cl], caps)
            add = [c]
            if x0 is not None and min(abs(c.p0[0] - x0), abs(c.p1[0] - x0)) > c.radius:
                add.append(Capsule(_mirror_point(c.p0, x0), _mirror_point(c.p1, x0), c.radius))
            new, _ = fit_capsules(X, caps + add, **kw)
            w2 = _within3(new, X_eval)
            if w2 >= w + ADD_MIN_GAIN:
                caps, w, added = new, w2, True
                hist.append((int(len(cl)), round(w2, 4)))
                break
        if not added:
            break
    return caps, w, hist


def symmetric_subject(sk: dict) -> bool:
    """A subject built mirror-symmetric (subject.json rest_pose.symmetrized: SMPL-X's generated bodies, whose joints
    are mirror-averaged and whose template mesh is symmetric to 0.004 mm, smplx_body.symmetrize_joints): its colliders
    are made exactly mirror-symmetric (SYMMETRIC_FIT). SOMA-X subjects are not (c000's joints differ by up to 1.1 mm)."""
    subj = (sk.get("meta") or {}).get("subject") or {}
    if subj.get("set") != "smplx":
        return False
    try:
        from . import smplx_body
        js = json.loads((smplx_body.subject_dir(subj["id"]) / "subject.json").read_text())
    except (OSError, ValueError, KeyError):
        return False
    return bool((js.get("rest_pose") or {}).get("symmetrized"))


def _sym_kw(sk: dict, link: str) -> dict:
    """fit_capsules' sym_x0 for a midline link of a symmetric subject (its own origin's x: exact in its link frame)."""
    if SYMMETRIC_FIT and not link.startswith(("Left", "Right")) and symmetric_subject(sk):
        return {"sym_x0": float(sk["origin"][link][0])}
    return {}


def _link_rng(link: str, tag: str = ""):
    import zlib
    return np.random.default_rng(zlib.crc32(f"{link}|{tag}".encode()))


def fit_link(sk: dict, link: str, rng=None) -> tuple[list[Capsule], dict]:
    """The capsules of one body link (world frame at the T-pose) and fit info: every PLAN layout fit from N_STARTS
    initialisations, the best (within3 on the link's fit skin - CAPSULE_COST per capsule) grown by _augment."""
    rng = rng or np.random.default_rng(0)
    X_all, guard = link_points(sk, link)
    X = X_all[rng.choice(len(X_all), MAX_FIT_POINTS, replace=False)] if len(X_all) > MAX_FIT_POINTS else X_all
    kw = {"guard": guard, "surface": _local_skin(sk, link),
          "support": support_points(sk, link) if is_seated_link(link) else None, **_sym_kw(sk, link)}
    tried = []
    for layout in PLAN[_stem(link)]:
        caps, w, cost, scores = _multistart(X, X_all, init_layout(X, layout, link, sk),
                                            _link_rng(link, str(layout)), **kw)
        tried.append({"layout": list(map(str, layout)), "n": len(caps), "cost": cost, "within3": round(w, 4),
                      "starts": scores, "caps": caps})
    best = max(tried, key=lambda t: t["within3"] - CAPSULE_COST * t["n"])
    caps, w, hist = _augment(X, X_all, best["caps"], MAX_ADD.get(_stem(link), MAX_ADD_DEFAULT), **kw)
    info = {"layout": best["layout"], "n_points": int(len(X)), "n_guard": int(len(guard)),
            "within3_layout": best["within3"], "added": hist, "within3": round(w, 4), "n_capsules": len(caps),
            "tried": [{k: v for k, v in t.items() if k != "caps"} for t in tried]}
    return caps, info


# Second stage (subjects with an arms-down skin): the chest is refitted keeping out of the upper arms' capsules as
# they hang in the arms-down pose (beyond ARM_KEEPOUT_SKIP from the shoulder joint, by ARM_KEEPOUT_MARGIN): with
# guards from the arm's skin alone the chest and the arm still overlapped 26-50 mm near the shoulder.
ARM_KEEPOUT_LINKS = ("Chest",)
ARM_KEEPOUT_SKIP = 0.03
ARM_KEEPOUT_MARGIN = 0.001


def arm_keepout(sk: dict, caps: dict) -> np.ndarray:
    """Keep-out points (T-pose frame; the trunk does not move in the arms-down pose): both upper arms' capsules,
    posed down, surface samples farther than ARM_KEEPOUT_SKIP from their shoulder joint."""
    K = []
    for side in ("Right", "Left"):
        i = sk["names"].index(f"{side}Arm")
        R, p, o = sk["armsdown_R"][i], sk["armsdown_joints"][i], sk["origin"][f"{side}Arm"]
        for c in caps[f"{side}Arm"]:
            P = sample_capsule(Capsule(R @ (c.p0 - o) + p, R @ (c.p1 - o) + p, c.radius), 0.004)
            K.append(P[np.linalg.norm(P - p, axis=1) > ARM_KEEPOUT_SKIP])
    return np.vstack(K)


def refit_with_arm_keepout(sk: dict, link: str, caps: dict, layout: list | None = None) -> tuple[list[Capsule], dict]:
    """Stage 2: `link`'s capsules refitted keeping out of the hanging upper arms: started from its stage-1 capsules (and
    N_STARTS - 2 jittered copies of them) and re-initialised from the stage-1 `layout` (FIT_VERSION 3's only start),
    the best kept, then grown by _augment under the same keep-out."""
    rng = np.random.default_rng(0)
    X_all, guard = link_points(sk, link)
    X = X_all[rng.choice(len(X_all), MAX_FIT_POINTS, replace=False)] if len(X_all) > MAX_FIT_POINTS else X_all
    K = arm_keepout(sk, caps)
    kw = {"guard": guard, "surface": _local_skin(sk, link), "keepout": K, "keepout_margin": ARM_KEEPOUT_MARGIN,
          **_sym_kw(sk, link)}
    new, w, cost, scores = _multistart(X, X_all, caps[link], _link_rng(link, "stage2"), n=N_STARTS - 1, **kw)
    if layout is not None:
        # also re-initialised from the stage-1 layout (FIT_VERSION 3's only start): with FIT_VERSION 4's fuller arm
        # capsules the stage-1 start alone can be the worse one (c000 chest, arms down: 0.81 vs 0.84)
        lay = tuple(int(v) if str(v).isdigit() else v for v in layout)
        alt, _ = fit_capsules(X, init_layout(X, lay, link, sk), **kw)
        w2 = _within3(alt, X_all)
        scores.append(round(w2, 4))
        if w2 > w:
            new, w = alt, w2
    new, w, hist = _augment(X, X_all, new, MAX_ADD.get(_stem(link), MAX_ADD_DEFAULT), **kw)
    return new, {"stage2_arm_keepout": {"cost": cost, "n_keepout": int(len(K)), "starts": scores, "added": hist,
                                        "within3": round(w, 4), "n_capsules": len(new),
                                        "keepout_min_mm": round(float(capsule_sdf(K, new).min()) * 1000, 2)}}


def _fit_one(args):
    key, link = args
    return link, fit_link(_skin(key), link)


def fit_body(subject: dict | None = None, processes: int = 1) -> tuple[dict, dict]:
    """Fit every body link of a subject ({link: capsules} world frame, {link: info}); processes > 1 uses a pool (set
    OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1 before importing numpy, or each worker spreads over several cores)."""
    from .body import DEFAULT_SUBJECT
    s = {**DEFAULT_SUBJECT, **(subject or {})}
    key = tuple(sorted((k, s[k]) for k in ("set", "version", "id")))
    jobs = [(key, l) for l in BODY_LINKS]
    if processes > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(processes) as pool:
            res = pool.map(_fit_one, jobs)
    else:
        res = [_fit_one(j) for j in jobs]
    caps, info = {l: r[0] for l, r in res}, {l: r[1] for l, r in res}
    sk = _skin(key)
    if MIRROR_PAIRS:
        symmetrize(sk, caps, info)
    if "armsdown" in sk:
        for link in ARM_KEEPOUT_LINKS:
            caps[link], extra = refit_with_arm_keepout(sk, link, caps, info[link]["layout"])
            info[link].update(extra)
    return caps, info


def mirror_capsules(caps: list[Capsule], x0: float) -> list[Capsule]:
    """Capsules mirrored about the plane x = x0 (native frame: the subject's left is +x)."""
    f = lambda p: np.array([2.0 * x0 - p[0], p[1], p[2]])
    return [Capsule(f(c.p0), f(c.p1), c.radius) for c in caps]


def mirror_link_capsules(caps: list[Capsule], o_from: np.ndarray, o_to: np.ndarray) -> list[Capsule]:
    """Capsules (world, T-pose) of one side's link mirrored onto the other side's link in link frames (x flipped about
    the link origin, then placed at the other link's origin): exact in the link frames, whatever the origins' own
    asymmetry (SMPL-X neutral: <= 0.26 mm)."""
    f = lambda p: np.array([-(p[0] - o_from[0]), p[1] - o_from[1], p[2] - o_from[2]]) + o_to
    return [Capsule(f(c.p0), f(c.p1), c.radius) for c in caps]


def symmetrize(sk: dict, caps: dict, info: dict) -> None:
    """For each left / right link pair (in place): the two separate fits, or one side mirrored onto the other, the
    option with the highest mean within3 over both sides' fit skins (see MIRROR_PAIRS). A symmetric subject
    (symmetric_subject, SYMMETRIC_FIT) always takes a mirrored option, mirrored in the link frames (exact)."""
    x0 = float(sk["origin"]["Hips"][0])
    sym = SYMMETRIC_FIT and symmetric_subject(sk)
    for link in BODY_LINKS:
        if not link.startswith("Right"):
            continue
        other = "Left" + link[len("Right"):]
        XR, _ = link_points(sk, link)
        XL, _ = link_points(sk, other)
        R, L = caps[link], caps[other]
        if sym:
            oR, oL = sk["origin"][link], sk["origin"][other]
            mR, mL = mirror_link_capsules(R, oR, oL), mirror_link_capsules(L, oL, oR)
            opts = {"right_mirrored": (R, mR), "left_mirrored": (mL, L)}
        else:
            mR, mL = mirror_capsules(R, x0), mirror_capsules(L, x0)
            opts = {"separate": (R, L), "right_mirrored": (R, mR), "left_mirrored": (mL, L)}
        score = {k: 0.5 * (_within3(a, XR) + _within3(b, XL)) for k, (a, b) in opts.items()}
        best = max(score, key=lambda k: score[k] + (1e-6 if k == "separate" else 0.0))
        caps[link], caps[other] = opts[best]
        rec = {"chosen": best, **{k: round(v, 4) for k, v in score.items()}}
        info[link]["mirror"] = info[other]["mirror"] = rec


def _cache_key(sk: dict) -> str:
    plan = json.dumps({k: [list(map(str, x)) for x in v] for k, v in PLAN.items()}, sort_keys=True)
    strategy = (N_STARTS, JITTER_M, CAPSULE_COST, sorted(MAX_ADD.items()), MAX_ADD_DEFAULT, ADD_MIN_GAIN,
                ADD_CLUSTER_RADIUS, ADD_MIN_POINTS, MIRROR_PAIRS) + \
        ((("symmetric", 1),) if SYMMETRIC_FIT and symmetric_subject(sk) else ())
    return hashlib.sha1(f"{sk['sha']},{FIT_VERSION},{IN_WEIGHT},{BODY_DELTA},{GUARD_RADIUS},{MAX_FIT_POINTS},"
                        f"{SELECT_WITHIN},{SEATED_FIT_DEG},{SUPPORT_SHARE},{SUPPORT_BAND},{BODY_IN_FREE},{plan},"
                        f"{ARMSDOWN_LINKS if 'armsdown' in sk else ''},{ARMSDOWN_BOTH},{GUARD_SPACING},"
                        f"{ARM_KEEPOUT_LINKS},{ARM_KEEPOUT_SKIP},{ARM_KEEPOUT_MARGIN},{strategy}".encode()
                        ).hexdigest()[:12]


def capsule_cache_path(subject: dict) -> Path:
    sk = skin(subject)
    return SKIN_DIR / f"capsules_{subject['set']}_{subject['version']}_{subject['id']}_{_cache_key(sk)}.json"


def write_capsule_cache(subject: dict, processes: int = 1) -> Path:
    """Fit the subject's body capsules and store them (hoigenbench/assets/skin/capsules_*.json)."""
    from .body import DEFAULT_SUBJECT
    subject = {**DEFAULT_SUBJECT, **(subject or {})}
    caps, info = fit_body(subject, processes)
    path = capsule_cache_path(subject)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"subject": {k: subject[k] for k in ("set", "version", "id")},
                               "frame": "body.xml native frame at the T-pose (world), metres; p0, p1, radius",
                               "fit_version": FIT_VERSION, "info": info,
                               "capsules": {l: [c.as_list() for c in cs] for l, cs in caps.items()}}, indent=0))
    os.replace(tmp, path)
    return path


USED_CACHES: set[str] = set()          # cache file names this process read or wrote (prune_caches)


@lru_cache(maxsize=8)
def _body_capsules_world(key: tuple) -> dict:
    subject = dict(key)
    path = capsule_cache_path(subject)
    USED_CACHES.add(path.name)
    if not path.exists():
        try:
            write_capsule_cache(subject)
        except OSError:
            caps, _ = fit_body(subject)
            return caps
    js = json.loads(path.read_text())
    return {l: [Capsule(np.array(c[:3]), np.array(c[3:6]), c[6]) for c in cs] for l, cs in js["capsules"].items()}


def body_capsules_world(subject: dict | None = None) -> dict[str, list[Capsule]]:
    """{link: capsules} in the native frame at the T-pose (the skin's frame). With the wrist clearance on
    (wrist_clear()), the forearms' capsules are the wrist-clear refit (forearm_wrist_capsules)."""
    from .body import DEFAULT_SUBJECT
    s = {**DEFAULT_SUBJECT, **(subject or {})}
    key = tuple(sorted((k, s[k]) for k in ("set", "version", "id")))
    caps = _body_capsules_world(key)
    if wrist_clear():
        caps = {**caps, **_forearm_wrist_cached(key, capsule_cache_path(s).name)}
    return caps


def body_capsules(subject: dict | None = None) -> dict[str, list[Capsule]]:
    """{link: capsules} in each link's own frame (body.xml frames are world-aligned at the T-pose)."""
    sk = skin(subject)
    return {l: [Capsule(c.p0 - sk["origin"][l], c.p1 - sk["origin"][l], c.radius) for c in cs]
            for l, cs in body_capsules_world(subject).items()}


def body_colliders(subject: dict | None = None, chest: str = "v4") -> dict[str, list]:
    """{link: colliders} in each link's own frame, what body.py builds under `colliders: capsule`: the skin-fitted
    capsules, and for a subject with trunk pieces (trunk_pieces) the trunk links' pieces instead of their capsules.
    chest: body option `chest` (body.V4_OPTION_CHOICES): "v4" = as fitted; "overhead" = the chest hulls trimmed
    clear of the raised arm (chest_overhead_pieces; opt-in, 2026-11-21)."""
    caps = body_capsules(subject)
    sk = skin(subject)
    kind = trunk_pieces(sk)
    if kind is None:
        return caps
    o = sk["origin"]
    pieces = body_trunk_pieces_world(subject, kind)
    if chest == "overhead" and kind == "hull":
        pieces = {**pieces, "Chest": chest_overhead_pieces(subject)}
    for l, ps in pieces.items():
        caps[l] = [p.moved(np.eye(3), -o[l]) for p in ps]
    return caps


# ---- chest: overhead (2026-11-21; body option `chest: overhead`, OFF by default) --------------------------------------
# On overhead / cross-midline reaches (shoulder flexion 90-170 deg, the
# clavicle elevated or retracted about the v4 SC pivot) the proximal upper-arm capsules (humeral head / deltoid,
# RightArm_c0..c2) ran 30-53 mm into the chest's shoulder-top hulls (Chest_h6..h11: the pieces above the GH centre,
# fitted to the arms-down skin). The SMPL-X skin posed by the same link transforms (LBS + SMPL-X pose blend shapes)
# shows that as a collider artefact: at the close_curtains reach (flexion 146, abduction -15, retraction 18 deg)
# Chest_h8 stands 20-41 mm out of the posed skin, 45-60 % of the arm / h8 overlap lies outside the skin and the rest
# next to arm- or clavicle-owned skin (shoulder-top tissue moves with the shoulder girdle and arm); a real cross-body
# contact (flexion 90, adduction 45) shows 84-94 % of the overlap inside the skin, next to chest skin, colliders within
# 3 mm of it. The fix trims (never refits or grows) the cached chest hulls: in each piece, the part ABOVE a side's GH
# height that lies deeper than RAISED_TOL inside that arm's capsules (radius - RAISED_SHRINK, as REACH_ARM_POSES:
# tissue compression) in any RAISED_ARM_POSES pose is cut off by one plane per side (the plane keeping the most
# volume, of 400 seeded directions + the keep-out centroid's). Pieces below the GH height (the flank, front chest and
# back that a hanging, pressed or cross-body arm meets) are unchanged. Cost: 45 of ~2500 chest fit points (shoulder
# top) end 5-35 mm outside the trimmed hulls (<= 15 mm counting the clavicle / neck / arm capsules there).
RAISED_ARM_POSES = tuple((e, p, f, a, r) for e in (0.0, 10.0, 20.0) for p in (-20.0, -10.0, 0.0)
                         for f in (90.0, 120.0, 150.0, 170.0) for a in (-20.0, -10.0, 0.0, 15.0, 30.0)
                         for r in (-30.0, 0.0, 30.0))   # (clav_elev, clav_prot, shoulder flex, abd, rot) deg
RAISED_SHRINK = 0.012          # m: = ARM_REACH_SHRINK (defined further down)
RAISED_TOL = 0.003            # m: a trimmed piece may still reach this deep into a shrunk raised-arm capsule
RAISED_GRID = 0.002           # m: the volume test's grid
RAISED_VERSION = 1


def raised_arm_capsules(sk: dict, caps: dict, side: str, q: tuple, shrink: float = 0.0) -> list[Capsule]:
    """side's upper-arm capsules (T-pose world frame, trunk fixed) at q = (clav_elev, clav_prot, shoulder flex, abd,
    rot) deg: body.py's hinges, the clavicle about the v4 SC pivot (body.sc_pivot, v4 elevation axis), then the arm
    (arm_rotation) about the GH centre. Matches MuJoCo's FK of the built body (checked: 0.00 mm)."""
    from scipy.spatial.transform import Rotation
    from .body import BODY_JOINTS, mirror_axis, sc_pivot

    class _El:
        def __init__(self, v):
            self.v = v

        def get(self, k, default=None):
            return " ".join(f"{x:.12g}" for x in self.v) if k == "pos" else default
    o = sk["origin"]
    gh = o[f"{side}Arm"]
    pos, ax_e, _ = sc_pivot(_El(o[f"{side}Shoulder"] - o["Chest"]), _El(gh - o[f"{side}Shoulder"]))
    P = o[f"{side}Shoulder"] + np.asarray(pos)
    ae = np.asarray(mirror_axis(ax_e, side == "Left"), float)
    ap = np.asarray(mirror_axis({j.suffix: j.axis for j in BODY_JOINTS["Shoulder"]}["clav_prot"], side == "Left"), float)
    Rc = Rotation.from_rotvec(np.deg2rad(q[0]) * ae).as_matrix() @ Rotation.from_rotvec(np.deg2rad(q[1]) * ap).as_matrix()
    Ra = arm_rotation(q[2], q[3], q[4], side)
    T = lambda x: Rc @ (Ra @ (x - gh) + gh - P) + P
    return [Capsule(T(c.p0), T(c.p1), max(c.radius - shrink, 0.003)) for c in caps[f"{side}Arm"]]


def trim_chest_overhead(sk: dict, caps: dict, hulls: list) -> tuple[list, list]:
    """The chest hulls trimmed clear of the raised arms (see the section comment) and a per-piece report."""
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    posed = {s: [c for q in RAISED_ARM_POSES for c in raised_arm_capsules(sk, caps, s, q, RAISED_SHRINK)]
             for s in ("Right", "Left")}
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(400, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    def cut(V, planes):
        H = np.vstack([ConvexHull(V).equations] + [np.r_[n, -b][None] for n, b in planes])
        c = V.mean(0)
        for n, b in planes:
            if n @ c - b > -1e-4:
                c = c - (n @ c - b + 2e-3) * n
        if (H[:, :3] @ c + H[:, 3]).max() > -1e-5:
            return None
        try:
            P = HalfspaceIntersection(H, c).intersections
            return P[ConvexHull(P).vertices]
        except Exception:
            return None
    vol = lambda P: 0.0 if P is None else ConvexHull(P).volume
    out, rep = [], []
    for k, h in enumerate(hulls):
        V = np.asarray(h.verts, float)
        E = ConvexHull(V).equations
        lo, hi = V.min(0), V.max(0)
        g = np.stack(np.meshgrid(*[np.arange(lo[i], hi[i] + RAISED_GRID, RAISED_GRID) for i in range(3)],
                                 indexing="ij"), -1).reshape(-1, 3)
        g = g[(g @ E[:, :3].T + E[:, 3]).max(1) <= 0]
        planes, deep = [], {}
        for side in ("Right", "Left"):
            gs = g[g[:, 2] >= sk["origin"][f"{side}Arm"][2]]
            if not len(gs):
                continue
            dep = np.full(len(gs), -1.0)
            for c in posed[side]:
                if np.any(np.minimum(c.p0, c.p1) - c.radius > hi) or np.any(np.maximum(c.p0, c.p1) + c.radius < lo):
                    continue
                dep = np.maximum(dep, c.radius - seg_dist(gs, c.p0, c.p1))
            K = gs[dep > RAISED_TOL]
            deep[side] = round(float(dep.max()) * 1000, 1)
            if not len(K):
                continue
            best = (-1.0, None)
            for n in list(dirs) + [(K.mean(0) - V.mean(0)) / np.linalg.norm(K.mean(0) - V.mean(0))]:
                b = float((K @ n).min()) - 0.0005
                v = vol(cut(V, planes + [(n, b)]))
                if v > best[0]:
                    best = (v, (n, b))
            planes.append(best[1])
        P = cut(V, planes) if planes else V
        if planes:
            rep.append({"piece": f"Chest_h{k}", "deepest_in_capsule_mm": deep, "vol_kept": round(vol(P) / vol(V), 3)})
        out.append(Hull(P))
    return out, rep


def chest_overhead_path(subject: dict) -> Path:
    sk = skin(subject)
    base = trunk_cache_path(subject, "hull").name
    key = hashlib.sha1(json.dumps([base, RAISED_VERSION, RAISED_ARM_POSES, RAISED_SHRINK, RAISED_TOL, RAISED_GRID,
                                   capsule_cache_path(subject).name, sk["sha"]]).encode()).hexdigest()[:12]
    return SKIN_DIR / f"chest_overhead_{subject['set']}_{subject['version']}_{subject['id']}_{key}.json"


@lru_cache(maxsize=4)
def _chest_overhead_cached(key: tuple) -> list:
    subject = dict(key)
    path = chest_overhead_path(subject)
    USED_CACHES.add(path.name)
    if not path.exists():
        sk = skin(subject)
        hulls, rep = trim_chest_overhead(sk, body_capsules_world(subject), body_trunk_pieces_world(subject, "hull")["Chest"])
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"subject": {k: subject[k] for k in ("set", "version", "id")}, "kind": "hull",
                                   "frame": "body.xml native frame at the T-pose (world), metres", "report": rep,
                                   "pieces": [h.as_list() for h in hulls]}, default=float))
        os.replace(tmp, path)
    js = json.loads(path.read_text())
    return [piece_from_list("hull", v) for v in js["pieces"]]


def chest_overhead_pieces(subject: dict | None = None) -> list:
    """The Chest's hull pieces trimmed for overhead reaches (T-pose world frame; cached in SKIN_DIR, chest_overhead_
    <subject>_<key>.json; SMPL-X-derived vertices: local, never published)."""
    from .body import DEFAULT_SUBJECT
    s = {**DEFAULT_SUBJECT, **(subject or {})}
    return _chest_overhead_cached(tuple(sorted((k, s[k]) for k in ("set", "version", "id"))))


# =================================================================================================================
# wrist clearance (2026-11-13; ON since 2026-11-14, after the cup and collision regressions: FOREARM_WRIST_CLEAR / env HGB_FOREARM_WRIST_CLEAR)
# =================================================================================================================
# The fit lets a forearm capsule's round end reach past the wrist joint: nothing penalises collider volume inside the
# hand's skin, only hand *skin* inside it (the guard points), so on SMPL-X neutral the distal pair's segments end at
# the plane through the wrist joint (t = +0.2 / -9.4 mm) and their caps reach 23.5 / 14.1 mm into the carpus. The
# carpus moves with the hand; that volume is the hand's. When the wrist extends past 44 deg (rest fingers; 16-27 deg
# at 10-20 deg radial deviation) the ring metacarpal's capsule (HandRing1_c1, a palm body with its own CMC joint, so
# not parent-filtered against the forearm) runs into it: 0.3 mm deep, 200-225 N through the bottle hold of ADL run
# interim14 (results/body_v3/smplx/wrist_selfcol/). A palm never touches its own forearm in a person's wrist range.
# Fix: the forearm capsules that pass the plane through the wrist joint, perpendicular to the forearm (elbow ->
# wrist), WRIST_PLANE_T0 distal of it, are refitted with keep-out points on it (the others held fixed), then clipped
# exactly to it (forearm_wrist_fit): the forearm's colliders end where its skin does (forearm-owned skin ends 1.6 mm
# short of that plane on SMPL-X neutral); the hand's own colliders cover the wrist from 8 mm proximal of the joint
# (the hand rig's cut, hand.py). Nothing is excluded: the compiled pair set is the same with the flag on and off.
# Cost: the last ring of forearm skin at the crease (4 mm proximal of the joint) is 9.6 mm outside the forearm's
# colliders, within 3.9 mm of the hand's.
FOREARM_WRIST_CLEAR = True
WRIST_PLANE_T0 = 0.0                    # m: forearm colliders end this far distal of the wrist joint's plane
WRIST_KEEP_RADIUS = 0.045               # m: keep-out disc on that plane (the forearm skin reaches 31 mm off the axis)
WRIST_KEEP_SPACING = 0.002              # m: keep-out point spacing
WRIST_KEEP_LAYERS = (0.0005, 0.0025)    # m: keep-out layers beyond the plane
WRIST_FIT_VERSION = 2                   # 2: only the capsules crossing the plane are refitted


def wrist_clear() -> bool:
    """Whether the forearms' capsules end at the wrist joint's plane (FOREARM_WRIST_CLEAR; the environment variable
    HGB_FOREARM_WRIST_CLEAR=1 / 0 overrides it, for measuring both ways in one checkout)."""
    env = os.environ.get("HGB_FOREARM_WRIST_CLEAR")
    if env is not None and env.strip() != "":
        return env.strip().lower() in ("1", "true", "on", "yes")
    return bool(FOREARM_WRIST_CLEAR)


def wrist_plane(sk: dict, side: str) -> tuple[np.ndarray, np.ndarray]:
    """(wrist joint, unit forearm axis elbow -> wrist), T-pose native frame."""
    o = np.asarray(sk["origin"][f"{side}Hand"], float)
    u = o - np.asarray(sk["origin"][f"{side}ForeArm"], float)
    return o, u / np.linalg.norm(u)


def wrist_keepout(sk: dict, side: str, t0: float = WRIST_PLANE_T0) -> np.ndarray:
    """Keep-out points: discs of radius WRIST_KEEP_RADIUS on the wrist joint's plane, WRIST_KEEP_LAYERS beyond t0."""
    o, u = wrist_plane(sk, side)
    e1 = np.cross(u, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 0.3:
        e1 = np.cross(u, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    g = np.arange(-WRIST_KEEP_RADIUS, WRIST_KEEP_RADIUS + 1e-9, WRIST_KEEP_SPACING)
    a, b = np.meshgrid(g, g)
    disc = (a * a + b * b) <= WRIST_KEEP_RADIUS ** 2
    D = a[disc][:, None] * e1 + b[disc][:, None] * e2
    return np.vstack([o + (t0 + s) * u + D for s in WRIST_KEEP_LAYERS])


def clip_to_plane(caps: list[Capsule], o: np.ndarray, u: np.ndarray, t0: float = WRIST_PLANE_T0) -> list[Capsule]:
    """Capsules whose far end passes the plane (point o + t0 u, normal u) shortened along their own axis until their
    tip touches it (a capsule wholly beyond is shrunk to a sphere at its proximal end)."""
    out = []
    for c in caps:
        a, b, r = np.asarray(c.p0, float), np.asarray(c.p1, float), float(c.radius)
        ta, tb = float((a - o) @ u), float((b - o) @ u)
        if ta > tb:
            a, b, ta, tb = b, a, tb, ta
        lim = t0 - r                                    # the far end's segment point may go this far
        if tb <= lim + 1e-12:
            out.append(Capsule(a, b, r))
            continue
        if ta >= lim:                                   # the whole segment beyond: a sphere at a, as large as fits
            out.append(Capsule(a, a.copy(), max(min(r, t0 - ta), 0.002)))
            continue
        out.append(Capsule(a, a + (b - a) * (lim - ta) / (tb - ta), r))
    return out


def _tip(caps, o, u) -> float:
    return max(float(max((c.p0 - o) @ u, (c.p1 - o) @ u)) + c.radius for c in caps)


def forearm_wrist_fit(sk: dict, base: dict, side: str) -> tuple[list[Capsule], dict]:
    """One forearm's wrist-clear capsules (T-pose native frame) and fit info. Only the base fit's capsules that pass
    the wrist plane change (the others are held fixed, end points and radius): those are refitted under wrist_keepout
    from the base fit clipped to the plane (clip_to_plane), from the unclipped base fit and from jittered copies
    (_multistart), the best by within3 on the forearm's skin, then clipped exactly."""
    link = f"{side}ForeArm"
    rng = np.random.default_rng(0)
    X_all, guard = link_points(sk, link)
    X = X_all[rng.choice(len(X_all), MAX_FIT_POINTS, replace=False)] if len(X_all) > MAX_FIT_POINTS else X_all
    o, u = wrist_plane(sk, side)
    K = wrist_keepout(sk, side)
    cross = [i for i, c in enumerate(base[link]) if _tip([c], o, u) > WRIST_PLANE_T0 + 1e-9]
    fixed = {i: {"p0": True, "p1": True, "r": True} for i in range(len(base[link])) if i not in cross}
    kw = {"guard": guard, "surface": _local_skin(sk, link), "keepout": K, "keepout_margin": 0.0, "fixed": fixed}
    clipped = clip_to_plane(base[link], o, u)
    tried, best = [], (clipped, _within3(clipped, X_all))
    for name, init in (("base_clipped", clipped), ("base", base[link])):
        jr = _link_rng(link, "wrist" + name)
        scores = []
        for k in range(N_STARTS):                       # the start, then copies with the refitted capsules jittered
            start = init if k == 0 else [c if i in fixed else _jittered([c], jr)[0] for i, c in enumerate(init)]
            caps, _ = fit_capsules(X, start, **kw)
            caps = clip_to_plane(caps, o, u)
            w = _within3(caps, X_all)
            scores.append(round(w, 4))
            if w > best[1]:
                best = (caps, w)
        tried.append({"start": name, "within3": max(scores), "starts": scores})
    caps, w = best
    moved = [i for i, (a, b) in enumerate(zip(base[link], caps))
             if not (np.allclose(a.p0, b.p0) and np.allclose(a.p1, b.p1) and a.radius == b.radius)]
    return caps, {"within3": round(w, 4), "within3_base": round(_within3(base[link], X_all), 4),
                  "within3_base_clipped": round(_within3(clipped, X_all), 4), "n_capsules": len(caps),
                  "refitted": cross, "changed": moved,
                  "tip_beyond_wrist_mm": round(_tip(caps, o, u) * 1000, 2),
                  "tip_beyond_wrist_mm_base": round(_tip(base[link], o, u) * 1000, 2),
                  "tips_beyond_wrist_mm_base": [round(_tip([c], o, u) * 1000, 2) for c in base[link]],
                  "n_keepout": int(len(K)), "tried": tried}


def fit_forearms_wrist(subject: dict) -> tuple[dict, dict]:
    """Both forearms' wrist-clear capsules ({link: capsules} T-pose native frame) and info. A mirror-symmetric
    subject (symmetric_subject) gets the right forearm's fit and its exact mirror image (as symmetrize does)."""
    sk = skin(subject)
    base = _body_capsules_world(tuple(sorted((k, subject[k]) for k in ("set", "version", "id"))))
    caps, info = {}, {}
    sym = SYMMETRIC_FIT and symmetric_subject(sk)
    for side in (("Right",) if sym else ("Right", "Left")):
        caps[f"{side}ForeArm"], info[f"{side}ForeArm"] = forearm_wrist_fit(sk, base, side)
    if sym:
        oR, oL = sk["origin"]["RightForeArm"], sk["origin"]["LeftForeArm"]
        caps["LeftForeArm"] = mirror_link_capsules(caps["RightForeArm"], oR, oL)
        XL, _ = link_points(sk, "LeftForeArm")
        info["LeftForeArm"] = {"mirrored_from": "RightForeArm", "within3": round(_within3(caps["LeftForeArm"], XL), 4),
                               "within3_base": round(_within3(base["LeftForeArm"], XL), 4)}
    return caps, info


def forearm_wrist_cache_path(subject: dict) -> Path:
    key = hashlib.sha1(json.dumps([capsule_cache_path(subject).name, WRIST_FIT_VERSION, WRIST_PLANE_T0,
                                   WRIST_KEEP_RADIUS, WRIST_KEEP_SPACING, list(WRIST_KEEP_LAYERS)]).encode()
                       ).hexdigest()[:12]
    return SKIN_DIR / f"forearm_wrist_{subject['set']}_{subject['version']}_{subject['id']}_{key}.json"


@lru_cache(maxsize=8)
def _forearm_wrist_cached(key: tuple, base_name: str) -> dict:
    """The wrist-clear forearm capsules (cached in SKIN_DIR, forearm_wrist_<subject>_<key>.json; keyed by the base
    capsule cache, so a refit of the body refits them)."""
    subject = dict(key)
    path = forearm_wrist_cache_path(subject)
    USED_CACHES.add(path.name)
    if not path.exists():
        caps, info = fit_forearms_wrist(subject)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"subject": {k: subject[k] for k in ("set", "version", "id")},
                                   "base_cache": base_name,
                                   "frame": "body.xml native frame at the T-pose (world), metres; p0, p1, radius",
                                   "wrist_fit_version": WRIST_FIT_VERSION, "info": info,
                                   "capsules": {l: [c.as_list() for c in cs] for l, cs in caps.items()}},
                                  indent=0, default=float))
        os.replace(tmp, path)
    js = json.loads(path.read_text())
    return {l: [Capsule(np.array(c[:3]), np.array(c[3:6]), c[6]) for c in cs] for l, cs in js["capsules"].items()}


# =================================================================================================================
# trunk pieces (2026-11-13): ellipsoids or convex hulls on the pelvis, spine and chest instead of capsules
# =================================================================================================================
TRUNK_PIECES: str | None = "hull"      # None (capsules) | "ellipsoid" | "hull" (2026-11-13: hulls)
TRUNK_PIECE_SETS = ("smplx",)          # subject sets that get them (SOMA-X subjects keep their capsules)
TRUNK_LINKS = ("Hips", "Spine1", "Spine2", "Chest")


def trunk_pieces(sk: dict) -> str | None:
    """Which trunk pieces a subject's colliders use (TRUNK_PIECES for TRUNK_PIECE_SETS, else None: capsules)."""
    subj = (sk.get("meta") or {}).get("subject") or {}
    return TRUNK_PIECES if subj.get("set") in TRUNK_PIECE_SETS else None


def _trunk_cache_key(sk: dict, kind: str, subject: dict) -> str:
    params = ({"v": HULL_VERSION, "tol": HULL_TOL, "max": sorted(HULL_MAX.items()), "gain": HULL_MIN_GAIN,
               "spacing": HULL_SPACING, "hang": HANGING_ARM_POSES, "hang_sp": HANGING_KEEP_SPACING,
               "carve": ARM_CARVE_LINKS, "reach": REACH_ARM_POSES, "reach_shrink": ARM_REACH_SHRINK}
              if kind == "hull" else
              {"plan": {k: [list(v) for v in vs] for k, vs in ELL_PLAN.items()}, "starts": ELL_N_STARTS,
               "add": sorted(ELL_MAX_ADD.items()), "cost": ELL_COST, "rb": ELL_R_BOUNDS})
    return hashlib.sha1(json.dumps([sk["sha"], kind, params, list(TRUNK_LINKS), capsule_cache_path(subject).name,
                                    SEATED_FIT_DEG, ARM_KEEPOUT_SKIP, ARM_KEEPOUT_MARGIN], default=str).encode()
                        ).hexdigest()[:12]


def trunk_cache_path(subject: dict, kind: str) -> Path:
    sk = skin(subject)
    return SKIN_DIR / f"trunk_{kind}_{subject['set']}_{subject['version']}_{subject['id']}_" \
                      f"{_trunk_cache_key(sk, kind, subject)}.json"


def fit_trunk_pieces(subject: dict, kind: str) -> tuple[dict, dict]:
    """Every trunk link's pieces ({link: [Ellipsoid | Hull]}, world frame at the T-pose) and fit info."""
    sk = skin(subject)
    fit = fit_link_hulls if kind == "hull" else fit_link_ellipsoids
    pieces, info = {}, {}
    for link in TRUNK_LINKS:
        pieces[link], info[link] = fit(sk, link, subject)
    return pieces, info


@lru_cache(maxsize=8)
def _trunk_pieces_cached(key: tuple, kind: str) -> dict:
    subject = dict(key)
    path = trunk_cache_path(subject, kind)
    USED_CACHES.add(path.name)
    if not path.exists():
        pieces, info = fit_trunk_pieces(subject, kind)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"subject": {k: subject[k] for k in ("set", "version", "id")}, "kind": kind,
                                   "frame": "body.xml native frame at the T-pose (world), metres", "info": info,
                                   "pieces": {l: [p.as_list() for p in ps] for l, ps in pieces.items()}},
                                  default=float))
        os.replace(tmp, path)
    js = json.loads(path.read_text())
    return {l: [piece_from_list(kind, v) for v in vs] for l, vs in js["pieces"].items()}


def body_trunk_pieces_world(subject: dict, kind: str) -> dict[str, list]:
    """{trunk link: pieces} in the native frame at the T-pose (cached in SKIN_DIR, trunk_<kind>_<subject>_<key>.json;
    generated SMPL-X caches are local)."""
    from .body import DEFAULT_SUBJECT
    s = {**DEFAULT_SUBJECT, **(subject or {})}
    return _trunk_pieces_cached(tuple(sorted((k, s[k]) for k in ("set", "version", "id"))), kind)


def _fmt9(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.ravel(v))


def _wxyz(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()          # x y z w
    q = np.r_[q[3], q[:3]]
    return q if q[0] >= 0 else -q


@dataclass
class Ellipsoid:
    """An ellipsoid: centre, principal axes (columns of R, a proper rotation) and semi-axes."""
    center: np.ndarray
    R: np.ndarray
    radii: np.ndarray

    def moved(self, R: np.ndarray, t: np.ndarray) -> "Ellipsoid":
        return Ellipsoid(R @ self.center + t, R @ self.R, np.array(self.radii, float))

    def as_list(self) -> list:
        return [*map(float, self.center), *map(float, np.ravel(self.R)), *map(float, self.radii)]

    @staticmethod
    def from_list(v) -> "Ellipsoid":
        v = np.asarray(v, float)
        return Ellipsoid(v[:3], v[3:12].reshape(3, 3), v[12:15])

    def geom_attrs(self, link: str, k: int) -> tuple[dict, None]:
        return {"name": f"{link}_e{k}", "type": "ellipsoid", "size": _fmt9(self.radii), "pos": _fmt9(self.center),
                "quat": _fmt9(_wxyz(self.R))}, None


@dataclass
class Hull:
    """A convex piece: the convex hull of `verts`."""
    verts: np.ndarray

    def moved(self, R: np.ndarray, t: np.ndarray) -> "Hull":
        return Hull(np.asarray(self.verts, float) @ R.T + t)

    def as_list(self) -> list:
        return np.asarray(self.verts, float).ravel().tolist()

    @staticmethod
    def from_list(v) -> "Hull":
        return Hull(np.asarray(v, float).reshape(-1, 3))

    def geom_attrs(self, link: str, k: int) -> tuple[dict, str]:
        mesh = f"hgb_{link}_h{k}"
        return ({"name": f"{link}_h{k}", "type": "mesh", "mesh": mesh},
                f'<mesh name="{mesh}" vertex="{_fmt9(self.verts)}" inertia="convex"/>')


def piece_from_list(kind: str, v) -> "Ellipsoid | Hull | Capsule":
    if kind == "ellipsoid":
        return Ellipsoid.from_list(v)
    if kind == "hull":
        return Hull.from_list(v)
    return Capsule(np.array(v[:3]), np.array(v[3:6]), v[6])


# ---- ellipsoid distance -----------------------------------------------------------------------------------------------
def ellipsoid_sdf_approx(X: np.ndarray, c, R, r) -> np.ndarray:
    """Approximate signed distance to an ellipsoid (|p/r| (|p/r| - 1) / |p/r^2|, Quilez): exact on the axes and at the
    surface's first order; used in the fit."""
    p = (np.asarray(X, float) - c) @ R
    r = np.asarray(r, float)
    k0 = np.linalg.norm(p / r, axis=1)
    k1 = np.linalg.norm(p / (r * r), axis=1)
    out = np.where(k1 > 1e-12, k0 * (k0 - 1.0) / np.maximum(k1, 1e-12), -float(np.min(r)))
    return out


def ellipsoid_sdf(X: np.ndarray, c, R, r, iters: int = 64) -> np.ndarray:
    """Signed distance to an ellipsoid (positive outside), the closest point by bisection on the Lagrange parameter
    (Eberly, 'Distance from a point to an ellipse, an ellipsoid, or a hyperellipsoid', 2013)."""
    p = np.abs((np.asarray(X, float) - c) @ R)
    e = np.asarray(r, float)
    e2 = e * e
    inside = np.sum((p / e) ** 2, axis=1) <= 1.0
    # closest point x_i = e_i^2 p_i / (t + e_i^2), with sum (e_i p_i / (t + e_i^2))^2 = 1, t in (-min e^2, inf)
    lo = np.full(len(p), -float(e2.min())) + 1e-15
    hi = np.maximum(np.linalg.norm(p, axis=1) * float(e.max()), 1e-12)
    for _ in range(iters):
        t = 0.5 * (lo + hi)
        f = np.sum((e * p / (t[:, None] + e2)) ** 2, axis=1) - 1.0
        big = f > 0
        lo = np.where(big, t, lo)
        hi = np.where(big, hi, t)
    t = 0.5 * (lo + hi)
    q = e2 * p / (t[:, None] + e2)
    d = np.linalg.norm(p - q, axis=1)
    return np.where(inside, -d, d)


def _fib_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


ELL_SURF = _fib_sphere(96)


def sample_ellipsoid(e: Ellipsoid, spacing: float = 0.003) -> np.ndarray:
    """Points on an ellipsoid's surface, about `spacing` apart (an area-free Fibonacci lattice, stretched)."""
    r = np.asarray(e.radii, float)
    area = 4 * np.pi * ((r[0] * r[1]) ** 1.6 + (r[0] * r[2]) ** 1.6 + (r[1] * r[2]) ** 1.6) ** (1 / 1.6) / 3 ** (1 / 1.6)
    U = _fib_sphere(max(64, int(area / spacing ** 2)))
    return (U * r) @ e.R.T + e.center


# ---- the ellipsoid fit --------------------------------------------------------------------------------------------------
# A link's trunk ellipsoids minimise the capsule fit's residuals (fit_capsules) with the union's signed distance
# min_i ellipsoid_sdf_approx: own skin (Huber beyond BODY_DELTA, IN_WEIGHT inside past BODY_IN_FREE), guard points,
# surface samples outside the skin, keep-out points (the chest: the hanging arms' capsules), support points (seated
# pelvis). A mirror-symmetric subject's ellipsoids are "mid" (centre in the midsagittal plane, one axis along x, turned
# about x: 6 parameters) or mirrored pairs (centre, rotation vector, semi-axes: 9).
ELL_R_BOUNDS = (0.006, 0.30)
ELL_N_STARTS = 4
ELL_PLAN: dict[str, list[tuple]] = {          # (n mid ellipsoids stacked along z, n mirrored pairs)
    "Spine1": [(1, 0), (2, 0), (1, 1), (2, 1)],
    "Spine2": [(1, 0), (2, 0), (1, 1), (2, 1)],
    "Chest": [(2, 1), (3, 1), (2, 2), (3, 2)],
    "Hips": [(2, 1), (2, 2), (3, 2), (3, 3)],
}
ELL_MAX_ADD = {"Chest": 3, "Hips": 3}          # greedy pieces under the largest clusters outside the union (else 1)
ELL_COST = 0.004                               # layout choice: within3 - ELL_COST x ellipsoids


def _rotx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _mirror_ellipsoid(e: Ellipsoid, x0: float) -> Ellipsoid:
    M = np.diag([-1.0, 1.0, 1.0])
    return Ellipsoid(_mirror_point(e.center, x0), M @ e.R @ M, np.array(e.radii, float))


class _EllParams:
    """Parameterisation of an ellipsoid set: kinds "mid" (x0 fixed: cy, cz, angle about x, a, b, c), "pair" / "free"
    (centre, rotation vector, a, b, c; a pair adds its mirror image)."""

    def __init__(self, init: list[tuple[str, Ellipsoid]], x0: float | None, lo_box, hi_box):
        from scipy.spatial.transform import Rotation
        self.kinds = [k for k, _ in init]
        self.x0 = x0
        x, lo, hi, sc = [], [], [], []
        for k, e in init:
            r = np.clip(e.radii, ELL_R_BOUNDS[0] + 1e-6, ELL_R_BOUNDS[1] - 1e-6)
            if k == "mid":
                a = float(np.arctan2(e.R[2, 1], e.R[1, 1]))
                x += [e.center[1], e.center[2], a, *r]
                lo += [lo_box[1], lo_box[2], -np.pi, *[ELL_R_BOUNDS[0]] * 3]
                hi += [hi_box[1], hi_box[2], np.pi, *[ELL_R_BOUNDS[1]] * 3]
                sc += [0.01, 0.01, 0.1, 0.005, 0.005, 0.005]
            else:
                rv = Rotation.from_matrix(e.R).as_rotvec()
                x += [*e.center, *rv, *r]
                lo += [*lo_box, -4.0, -4.0, -4.0, *[ELL_R_BOUNDS[0]] * 3]
                hi += [*hi_box, 4.0, 4.0, 4.0, *[ELL_R_BOUNDS[1]] * 3]
                sc += [0.01] * 3 + [0.1] * 3 + [0.005] * 3
        self.x, self.lo, self.hi, self.sc = (np.array(v, float) for v in (x, lo, hi, sc))
        self.x = np.clip(self.x, self.lo + 1e-9, self.hi - 1e-9)

    def expand(self, v) -> list[Ellipsoid]:
        from scipy.spatial.transform import Rotation
        out, o = [], 0
        for k in self.kinds:
            if k == "mid":
                cy, cz, a, *r = v[o:o + 6]
                out.append(Ellipsoid(np.array([self.x0, cy, cz]), _rotx(a), np.array(r)))
                o += 6
            else:
                c, rv, r = np.asarray(v[o:o + 3]), np.asarray(v[o + 3:o + 6]), np.asarray(v[o + 6:o + 9])
                e = Ellipsoid(c, Rotation.from_rotvec(rv).as_matrix(), r)
                out.append(e)
                if k == "pair":
                    out.append(_mirror_ellipsoid(e, self.x0))
                o += 9
        return out


def ell_union_sdf(X: np.ndarray, ells: list[Ellipsoid], exact: bool = False) -> np.ndarray:
    f = ellipsoid_sdf if exact else ellipsoid_sdf_approx
    out = np.full(len(X), np.inf)
    for e in ells:
        out = np.minimum(out, f(X, e.center, e.R, e.radii))
    return out


def fit_ellipsoids(X: np.ndarray, init: list[tuple[str, Ellipsoid]], x0: float | None, guard=None, keepout=None,
                   keepout_margin: float = 0.0, surface=None, support=None, delta: float = BODY_DELTA,
                   in_free: float = BODY_IN_FREE, max_nfev: int = 300, box_margin: float = 0.03):
    """Least-squares ellipsoids (see the section comment): (ellipsoids, kinds of the expanded list, cost)."""
    guard = np.zeros((0, 3)) if guard is None else guard
    keepout = np.zeros((0, 3)) if keepout is None else keepout
    support = np.zeros((0, 3)) if support is None else support
    P = _EllParams(init, x0, X.min(0) - box_margin, X.max(0) + box_margin)
    n_e = len(P.expand(P.x))
    sws = np.sqrt(len(X) / (n_e * len(ELL_SURF))) if surface is not None else 0.0
    ssup = np.sqrt(SUPPORT_SHARE * len(X) / max(len(support), 1))

    def resid(v):
        E = P.expand(v)
        s = ell_union_sdf(X, E)
        big = s > delta
        r = np.where(s < -in_free, IN_WEIGHT * (s + in_free) - in_free, s)
        r[big] = np.sqrt(2 * delta * s[big] - delta * delta)
        parts = [r]
        if len(guard):
            parts.append(IN_WEIGHT * np.minimum(ell_union_sdf(guard, E) + in_free, 0.0))
        if len(keepout):
            parts.append(CAVITY_WEIGHT * np.minimum(ell_union_sdf(keepout, E) - keepout_margin, 0.0))
        if len(support):
            parts.append(ssup * ell_union_sdf(support, E))
        if surface is not None:
            Q = np.vstack([(ELL_SURF * e.radii) @ e.R.T + e.center for e in E])
            parts.append(sws * IN_WEIGHT * np.maximum(surface(Q) - in_free, 0.0))
        return np.concatenate(parts)

    sol = least_squares(resid, P.x, bounds=(P.lo, P.hi), x_scale=P.sc, max_nfev=max_nfev, method="trf")
    E = P.expand(sol.x)
    init_out, o = [], 0
    for k in P.kinds:                                   # the fitted set in fit_ellipsoids' input form (refits)
        init_out.append((k, E[o]))
        o += 2 if k == "pair" else 1
    return E, init_out, float(sol.cost)


def mixed_sdf(X: np.ndarray, caps: list, ells: list[Ellipsoid], exact: bool = True) -> np.ndarray:
    out = capsule_sdf(X, caps) if caps else np.full(len(X), np.inf)
    return np.minimum(out, ell_union_sdf(X, ells, exact=exact)) if ells else out


def fit_mixed(X: np.ndarray, caps: list[Capsule], ells: list[tuple[str, Ellipsoid]], x0: float | None, guard=None,
              keepout=None, keepout_margin: float = 0.0, surface=None, support=None, delta: float = BODY_DELTA,
              in_free: float = BODY_IN_FREE, max_nfev: int = 300, box_margin: float = 0.03):
    """Capsules and ellipsoids refitted together (the residuals of fit_capsules / fit_ellipsoids on their union):
    (capsules, ellipsoids, ellipsoids in input form, cost). x0: mirror-symmetric (sym_parameters for the capsules,
    _EllParams kinds for the ellipsoids)."""
    guard = np.zeros((0, 3)) if guard is None else guard
    keepout = np.zeros((0, 3)) if keepout is None else keepout
    support = np.zeros((0, 3)) if support is None else support
    lo_box, hi_box = X.min(0) - box_margin, X.max(0) + box_margin
    nc = len(caps)
    if nc:
        if x0 is not None:
            xc, loc, hic, scc, expc = sym_parameters(caps, x0, lo_box, hi_box, (0.002, 0.25))
        else:
            xc = np.concatenate([np.r_[c.p0, c.p1, c.radius] for c in caps])
            loc = np.concatenate([np.r_[lo_box, lo_box, 0.002] for _ in caps])
            hic = np.concatenate([np.r_[hi_box, hi_box, 0.25] for _ in caps])
            xc = np.clip(xc, loc + 1e-9, hic - 1e-9)
            scc = np.tile(np.r_[[0.01] * 6, 0.003], nc)
            expc = lambda v: [(v[7 * i:7 * i + 3], v[7 * i + 3:7 * i + 6], v[7 * i + 6]) for i in range(nc)]
    else:
        xc = loc = hic = scc = np.zeros(0)
        expc = lambda v: []
    P = _EllParams(ells, x0, lo_box, hi_box) if ells else None
    xe = P.x if P else np.zeros(0)
    n_c = len(xc)
    n_e = len(P.expand(P.x)) if P else 0
    sws = np.sqrt(len(X) / ((n_e + nc) * len(ELL_SURF))) if surface is not None else 0.0
    ssup = np.sqrt(SUPPORT_SHARE * len(X) / max(len(support), 1))

    def split(v):
        C_ = expc(v[:n_c])
        E_ = P.expand(v[n_c:]) if P else []
        return C_, E_

    def union(Q, C_, E_):
        out = capsule_sdf(Q, C_) if C_ else np.full(len(Q), np.inf)
        return np.minimum(out, ell_union_sdf(Q, E_)) if E_ else out

    def resid(v):
        C_, E_ = split(v)
        s = union(X, C_, E_)
        big = s > delta
        r = np.where(s < -in_free, IN_WEIGHT * (s + in_free) - in_free, s)
        r[big] = np.sqrt(2 * delta * s[big] - delta * delta)
        parts = [r]
        if len(guard):
            parts.append(IN_WEIGHT * np.minimum(union(guard, C_, E_) + in_free, 0.0))
        if len(keepout):
            parts.append(CAVITY_WEIGHT * np.minimum(union(keepout, C_, E_) - keepout_margin, 0.0))
        if len(support):
            parts.append(ssup * union(support, C_, E_))
        if surface is not None:
            Q = [(ELL_SURF * e.radii) @ e.R.T + e.center for e in E_] + [_surface_points(*c)[::2] for c in C_]
            parts.append(sws * IN_WEIGHT * np.maximum(surface(np.vstack(Q)) - in_free, 0.0))
        return np.concatenate(parts)

    x = np.r_[xc, xe]
    lo = np.r_[loc, P.lo if P else np.zeros(0)]
    hi = np.r_[hic, P.hi if P else np.zeros(0)]
    sc = np.r_[scc, P.sc if P else np.zeros(0)]
    sol = least_squares(resid, x, bounds=(lo, hi), x_scale=sc, max_nfev=max_nfev, method="trf")
    C_, E_ = split(sol.x)
    caps_out = [Capsule(np.array(p0, float), np.array(p1, float), float(r)) for p0, p1, r in C_]
    form, o = [], 0
    for k in (P.kinds if P else []):
        form.append((k, E_[o]))
        o += 2 if k == "pair" else 1
    return caps_out, E_, form, float(sol.cost)


# ---- convex hulls: the link's skin patch split by planes until each piece's hull hugs the skin ---------------------------
# A link's skin patch (the faces around its own vertices, one face ring into its axial neighbours, so neighbouring
# links' pieces meet without a crease) in its fit pose (chest: arms down; pelvis: seated, the mean of the SEATED_FIT_DEG
# skins; spine: T-pose) is split by planes, each split clipping the patch's triangles (so the pieces share the cut
# polygon: no gap, and no vertex column pulled across the plane, which re-bridged the spinal groove when whole faces
# went to both sides), until every piece's hull stands at most HULL_TOL out of the skin (p99 of its surface samples) or
# the link has HULL_MAX pieces. The split chosen is the one with the least remaining bulge volume (beyond 1 mm) over the
# two children (the largest bulge alone gets stuck where two concavities cross, e.g. the lumbar lordosis and the spinal
# groove). Candidate planes: the piece's principal axes, x / y / z and 24 random directions at 7 percentile offsets, and
# through its three worst bulge points. A mirror-symmetric subject is split symmetrically: midline pieces by planes
# with no x component or by the midsagittal plane (giving a mirrored pair), pairs on one side with the mirrored plane on
# the other; a midline piece's points are symmetrised (each point and its mirror image) so its hull is exactly
# symmetric. The chest keeps out of the hanging arms' capsules (arm_keepout: points inside a piece count as bulge).
HULL_TOL = 0.002
HULL_MAX = {"Hips": 16, "Spine1": 6, "Spine2": 8, "Chest": 16}
HULL_MIN_GAIN = 0.05                   # a split must cut the piece's bulge volume by this fraction
HULL_SPACING = 0.003                   # surface samples of a piece's hull, m
HULL_VERSION = 5
# 2 (2026-11-13): the chest pieces also keep out of the upper arm hanging at the side in natural poses, not only in the
# seated arms-down pose the skin was exported in (flexion 18, rotation 70 deg): with that one alone a relaxed arm at
# 20-25 deg abduction, flexion 0, lay 25 mm inside the chest and pressed it with 150-220 N. The chest skin under those
# arms is left out of the pieces (it compresses under a hanging arm, as the old chest proxy assumed).
# 3: also the straight arm lowered in front (flexion 45-90 deg at abduction 0-20: a palm put on the table; the anterior
# axillary fold moves with the arm), and Spine1 / Spine2 carved too (the elbow region of a hanging arm on the waist):
# with version 2 the arm lowered in front stopped at 66 deg flexion with 217 N on the pectoral piece and the arm at
# 15 deg abduction pressed the waist piece with 13-68 N. The price: the forward arms take the lateral pectoral / anterior
# axillary fold (512 chest faces; tissue that moves with the arm, which a rigid chest piece cannot represent), so the
# chest fits 0.66 within 3 mm arms down (uncarved hulls 0.95, capsules 0.61) and Spine2 0.87 (1.00). A lighter carving
# (forward arms at abduction 10 / 20 only, the arm 4 mm thinner) kept the chest at 0.72 but left the arm 4-11 mm into
# the chest at rest (451 N at 15 deg abduction through the stand-ins): rejected.
HANGING_ARM_POSES = tuple((fl, ab, rt) for ab in (15.0, 22.5, 30.0) for fl in (-10.0, 0.0, 15.0, 30.0)
                          for rt in (0.0, 35.0, 70.0)) + \
    tuple((fl, ab, rt) for ab in (0.0, 10.0, 20.0) for fl in (45.0, 60.0, 75.0, 90.0) for rt in (0.0, 35.0))
# 5: the elbow-forward reach (flexion 0-45, abduction -10..20, rotation -20..40 deg: a cup in front with the elbow near
# the body) with the arm ARM_REACH_SHRINK thinner, so the upper arm still meets the chest wall and waist there through
# ~that much tissue compression (people: ~10-20 mm at small force) instead of 30-50 mm of collider overlap (the cup
# reach jammed at 198 + 103 N on Chest / Spine2 with version 3).
REACH_ARM_POSES = tuple((fl, ab, rt) for fl in (0.0, 15.0, 30.0, 45.0) for ab in (-10.0, 0.0, 10.0, 20.0)
                        for rt in (-20.0, 10.0, 40.0))
ARM_REACH_SHRINK = 0.012
# (shoulder flexion, abduction, rotation) deg of the arms the trunk pieces keep out of
ARM_CARVE_LINKS = ("Chest", "Spine2", "Spine1")
HANGING_KEEP_SPACING = 0.006            # keep-out sample spacing (voxel-thinned), m


def hull_fit_skin(sk: dict, link: str) -> np.ndarray:
    """The whole skin (V, 3) in the pose a trunk link's hulls are fitted to, in its T-pose frame."""
    if is_armsdown_link(sk, link):
        return armsdown_skin(sk, link)
    if is_seated_link(link):
        return np.mean([seated_full(sk, k, link if link != "Hips" else None) for k in seated_fit_index(sk)], axis=0)
    return sk["V"].copy()


def _clip_soup(T: np.ndarray, n: np.ndarray, off: float) -> tuple[np.ndarray, np.ndarray]:
    """A triangle soup (k, 3, 3) split by the plane n . x = off into the parts above and below (triangles crossing it
    clipped: a triangle and a quad, as two triangles, orientation kept)."""
    s = T @ n - off
    pos = s > 1e-12
    npos = pos.sum(1)
    A, B = [T[npos == 3]], [T[npos == 0]]
    for lone_pos in (True, False):
        sel = (npos == 1) if lone_pos else (npos == 2)
        if not sel.any():
            continue
        Tm, sm, pm = T[sel], s[sel], pos[sel]
        lone = np.argmax(pm if lone_pos else ~pm, axis=1)
        idx = (lone[:, None] + np.arange(3)[None, :]) % 3
        Tr = np.take_along_axis(Tm, idx[:, :, None], axis=1)
        sr = np.take_along_axis(sm, idx, axis=1)
        v0, v1, v2 = Tr[:, 0], Tr[:, 1], Tr[:, 2]
        p1 = v0 + (sr[:, 0] / (sr[:, 0] - sr[:, 1]))[:, None] * (v1 - v0)
        p2 = v0 + (sr[:, 0] / (sr[:, 0] - sr[:, 2]))[:, None] * (v2 - v0)
        (A if lone_pos else B).append(np.stack([v0, p1, p2], 1))
        (B if lone_pos else A).append(np.concatenate([np.stack([p1, v1, v2], 1), np.stack([p1, v2, p2], 1)]))
    return np.concatenate(A), np.concatenate(B)


def _soup_points(T: np.ndarray) -> np.ndarray:
    return np.unique(T.reshape(-1, 3).round(12), axis=0)


class _HullBulge:
    """How far a point set's hull stands out of the skin: p99 / max of its surface samples' signed distance (mm), the
    bulge volume beyond 1 mm (mm^3) plus keep-out points inside it, and its three worst points (3 cm apart)."""

    def __init__(self, surface, keep: np.ndarray | None = None, spacing: float = HULL_SPACING):
        self.surface, self.keep, self.spacing = surface, keep, spacing

    def __call__(self, T: np.ndarray) -> dict:
        import trimesh
        from scipy.spatial import ConvexHull
        P = _soup_points(T)
        h = ConvexHull(P)
        m = trimesh.Trimesh(P, h.simplices, process=False)
        S, _ = trimesh.sample.sample_surface(m, max(200, int(m.area / self.spacing ** 2)), seed=0)
        S = np.asarray(S)
        o = self.surface(S)
        p99 = float(np.percentile(o, 99)) * 1000
        exc = m.area * float(np.mean(np.maximum(0.0, o - 0.001))) * 1e6
        kd = 0.0
        if self.keep is not None and len(self.keep):
            ins = (self.keep @ h.equations[:, :3].T + h.equations[:, 3]).max(1)
            kd = float(max(0.0, -ins.min())) * 1000
            exc += 1e3 * float(np.sum(np.maximum(0.0, -ins - 0.001)))
        order = np.argsort(o)[::-1]
        worst = [S[order[0]]]
        for j in order[1:300]:
            if all(np.linalg.norm(S[j] - w) > 0.03 for w in worst):
                worst.append(S[j])
            if len(worst) >= 3:
                break
        return {"b": max(p99, kd), "p99": p99, "max": float(o.max()) * 1000, "keep": kd, "exc": exc, "worst": worst}


def arm_rotation(flex: float, abd: float, rot: float, side: str) -> np.ndarray:
    """The upper arm's rotation relative to the T-pose (native frame) at shoulder flexion / abduction / rotation (deg,
    body.py's anatomical hinges in their order, the left side mirrored), clavicle neutral."""
    from scipy.spatial.transform import Rotation
    from .body import BODY_JOINTS, mirror_axis
    vals = {"shoulder_flex": flex, "shoulder_abd": abd, "shoulder_rot": rot}
    R = np.eye(3)
    for jd in BODY_JOINTS["Arm"]:
        a = np.asarray(mirror_axis(jd.axis, side == "Left"), float)
        R = R @ Rotation.from_rotvec(np.deg2rad(vals[jd.suffix] - jd.ref) * a).as_matrix()
    return R


def hanging_arm_capsules(sk: dict, caps: dict) -> list[tuple[np.ndarray, list[Capsule]]]:
    """[(shoulder joint, the upper arm's capsules posed)] for both arms in every HANGING_ARM_POSES pose (T-pose
    frame; the trunk does not move)."""
    out = []
    for side in ("Right", "Left"):
        o = sk["origin"][f"{side}Arm"]
        for poses, shrink in ((HANGING_ARM_POSES, 0.0), (REACH_ARM_POSES, ARM_REACH_SHRINK)):
            for fl, ab, rt in poses:
                R = arm_rotation(fl, ab, rt, side)
                out.append((o, [Capsule(R @ (c.p0 - o) + o, R @ (c.p1 - o) + o, max(c.radius - shrink, 0.003))
                                for c in caps[f"{side}Arm"]]))
    return out


def hanging_keepout(sk: dict, caps: dict, near: np.ndarray, reach: float = 0.05) -> np.ndarray:
    """Keep-out points of the hanging arms (hanging_arm_capsules' surfaces beyond ARM_KEEPOUT_SKIP from the shoulder
    joint), voxel-thinned to HANGING_KEEP_SPACING, within `reach` of the points `near`."""
    P = []
    for o, cs in hanging_arm_capsules(sk, caps):
        for c in cs:
            Q = sample_capsule(c, HANGING_KEEP_SPACING)
            P.append(Q[np.linalg.norm(Q - o, axis=1) > ARM_KEEPOUT_SKIP])
    P = np.vstack(P)
    _, keep = np.unique(np.round(P / HANGING_KEEP_SPACING).astype(np.int64), axis=0, return_index=True)
    P = P[keep]
    d, _ = cKDTree(near).query(P, distance_upper_bound=reach)
    return P[np.isfinite(d)]


def fit_link_hulls(sk: dict, link: str, subject: dict, rng=None) -> tuple[list[Hull], dict]:
    """A trunk link's convex pieces (world frame at the T-pose; see the section comment) and fit info."""
    from scipy.spatial import ConvexHull
    rng = rng or _link_rng(link, "hull")
    Y = hull_fit_skin(sk, link)
    F = sk["F"]
    own = fit_owner(sk)
    sym = _sym_kw(sk, link)
    x0 = sym.get("sym_x0")
    if x0 is not None:                                     # symmetrised skin (each vertex and its mirror's image)
        M = np.c_[2 * x0 - Y[:, 0], Y[:, 1:]]
        _, mir = cKDTree(Y).query(M)
        Y = 0.5 * (Y + np.c_[2 * x0 - Y[mir, 0], Y[mir, 1:]])
    surface = LocalSkin(Y, F, sk["owner"] != "", Occupancy(Y, F))
    axial = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "LeftShoulder", "RightShoulder")
    ok = np.isin(own, axial + (link,))
    fsel = np.isin(F, np.nonzero(own == link)[0]).any(1) & ok[F].all(1)
    if x0 is not None:                                     # the face set closed under the mirror
        key = {tuple(sorted(f)): i for i, f in enumerate(F)}
        mf = np.array([key.get(tuple(sorted(mir[f])), -1) for f in F])
        fsel = fsel | np.where(mf >= 0, fsel[np.maximum(mf, 0)], False)
    keep = None
    n_dropped = 0
    if "armsdown" in sk and link in ARM_CARVE_LINKS:
        caps = body_capsules_world(subject)
        hang = hanging_arm_capsules(sk, caps)
        # the chest skin under a hanging upper arm (beyond ARM_KEEPOUT_SKIP from its shoulder) is left out
        under = np.zeros(len(Y), bool)
        for o, cs in hang:
            far = np.linalg.norm(Y - o, axis=1) > ARM_KEEPOUT_SKIP
            under |= far & (capsule_sdf(Y, cs) < 0.0)
        drop = fsel & under[F].any(1)
        if x0 is not None:
            drop = drop | np.where(mf >= 0, drop[np.maximum(mf, 0)], False)
        n_dropped = int(drop.sum())
        fsel = fsel & ~drop
        keep = hanging_keepout(sk, caps, Y[np.unique(F[fsel])])
        if link in ARM_KEEPOUT_LINKS:                       # the seated arms-down pose too (the chest's own skin pose)
            keep = np.vstack([arm_keepout(sk, caps), keep])
    bulge = _HullBulge(surface, keep)
    T0 = Y[F[fsel]]
    parts = [{"kind": "mid" if x0 is not None else "free", "T": T0, **bulge(T0)}]
    n_hulls = lambda: sum(2 if p["kind"] == "pair" else 1 for p in parts)
    stuck = set()
    while n_hulls() < HULL_MAX[link]:
        todo = [i for i, p in enumerate(parts) if p["b"] > HULL_TOL * 1000 and id(p) not in stuck]
        if not todo:
            break
        w = max(todo, key=lambda i: parts[i]["exc"])
        p = parts[w]
        P = _soup_points(p["T"])
        c = P.mean(0)
        _, ev = np.linalg.eigh(np.cov((P - c).T))
        cands = [(np.array([1.0, 0.0, 0.0]), x0)] if p["kind"] == "mid" else []
        for dv in list(ev.T) + [np.eye(3)[i] for i in range(3)] + list(rng.normal(size=(24, 3))):
            dv = np.array(dv, float)
            if p["kind"] == "mid":
                dv[0] = 0.0
            if np.linalg.norm(dv) < 1e-6:
                continue
            dv /= np.linalg.norm(dv)
            cands += [(dv, o) for o in list(np.percentile(P @ dv, [20, 30, 40, 50, 60, 70, 80]))
                      + [float(q @ dv) for q in p["worst"]]]
        best = None
        for dv, off in cands:
            A, B = _clip_soup(p["T"], dv, off)
            if len(A) < 4 or len(B) < 4:
                continue
            try:
                if p["kind"] == "mid" and dv[0] > 0.5:   # the midsagittal plane: the right half (x < x0) as a pair
                    ib = bulge(B)
                    sc, new = 2 * ib["exc"], [{"kind": "pair", "T": B, **ib}]
                else:
                    ia, ib = bulge(A), bulge(B)
                    sc, new = ia["exc"] + ib["exc"], [{"kind": p["kind"], "T": A, **ia}, {"kind": p["kind"], "T": B, **ib}]
            except Exception:                            # a degenerate (flat) part: qhull fails
                continue
            if best is None or sc < best[0]:
                best = (sc, new)
        mult = 2 if p["kind"] == "pair" else 1
        if best is None or best[0] > mult * p["exc"] * (1 - HULL_MIN_GAIN):
            stuck.add(id(p))
            continue
        parts[w:w + 1] = best[1]
    hulls, pinfo = [], []
    for q in parts:
        P = _soup_points(q["T"])
        hv = P[ConvexHull(P).vertices]
        if q["kind"] == "pair":
            hulls += [Hull(hv), Hull(np.c_[2 * x0 - hv[:, 0], hv[:, 1:]])]
        elif q["kind"] == "mid":                        # exactly symmetric: the hull of the points and their images
            hv = np.unique(np.vstack([hv, np.c_[2 * x0 - hv[:, 0], hv[:, 1:]]]).round(12), axis=0)
            hulls.append(Hull(hv[ConvexHull(hv).vertices]))
        else:
            hulls.append(Hull(hv))
        pinfo.append({"kind": q["kind"], "p99_mm": round(q["p99"], 2), "max_mm": round(q["max"], 2),
                      "keepout_mm": round(q["keep"], 2)})
    X_all, _ = link_points(sk, link)
    info = {"n_pieces": len(hulls), "pieces": pinfo, "n_verts": [len(h.verts) for h in hulls],
            "faces_dropped_under_hanging_arm": n_dropped, "n_keepout": 0 if keep is None else int(len(keep)),
            "within3_fit_points": round(float(np.mean(np.abs(hulls_sdf(X_all, hulls)) <= 0.003)), 4),
            "bulge_p99_mm_max": round(max(q["p99"] for q in parts), 2)}
    return hulls, info


def hulls_sdf(X: np.ndarray, hulls: list[Hull]) -> np.ndarray:
    """Signed distance (N,) of points to a union of convex hulls (exact)."""
    from scipy.spatial import ConvexHull
    out = np.full(len(X), np.inf)
    for h in hulls:
        out = np.minimum(out, _hull_sdf(X, h.verts, ConvexHull(h.verts).simplices))
    return out


def _within3_ell(E: list[Ellipsoid], X: np.ndarray) -> float:
    return float(np.mean(np.abs(ell_union_sdf(X, E, exact=True)) <= 0.003))


def _ell_from_patch(P: np.ndarray, inward: np.ndarray, depth: float, kind: str) -> tuple[str, Ellipsoid]:
    """An ellipsoid under a patch of skin points: in-plane semi-axes from the patch's spread, `depth` along the inward
    direction, its centre one depth inside the patch's centroid."""
    c = P.mean(0)
    n = inward / max(float(np.linalg.norm(inward)), 1e-9)
    Q = (P - c) - np.outer((P - c) @ n, n)
    _, ev = np.linalg.eigh(Q.T @ Q)
    a1, a2 = ev[:, 2], ev[:, 1]
    r1 = max(0.5 * float(np.ptp(np.percentile(Q @ a1, [5, 95]))), 0.01)
    r2 = max(0.5 * float(np.ptp(np.percentile(Q @ a2, [5, 95]))), 0.01)
    R = np.c_[a1, a2, np.cross(a1, a2)]
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    return kind, Ellipsoid(c + depth * n, R, np.array([r1, r2, depth]))


def init_ellipsoids(X: np.ndarray, n_mid: int, n_pair: int, x0: float | None, rng=None) -> list[tuple[str, Ellipsoid]]:
    """n_mid ellipsoids stacked along z (quantile slabs: semi-axes from each slab's x / y extent, its half height x 1.4,
    one axis along x) and n_pair mirrored pairs (k-means patches of the lateral skin, x < x0 - 2 cm, one each).
    Without a mirror plane (x0 None) the pairs become free ellipsoids on both sides."""
    out = []
    z = X[:, 2]
    edges = np.quantile(z, np.linspace(0, 1, n_mid + 1))
    xc = float(np.median(X[:, 0])) if x0 is None else x0
    for i in range(n_mid):
        Y = X[(z >= edges[i]) & (z <= edges[i + 1])]
        lo, hi = np.percentile(Y, [3, 97], axis=0)
        c = np.array([xc, 0.5 * (lo[1] + hi[1]), 0.5 * (edges[i] + edges[i + 1])])
        r = np.array([0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1]), 0.7 * (edges[i + 1] - edges[i]) + 0.01])
        out.append(("mid" if x0 is not None else "free", Ellipsoid(c, np.eye(3), np.clip(r, 0.01, 0.25))))
    if n_pair:
        from scipy.cluster.vq import kmeans2
        rng = rng or np.random.default_rng(0)
        L = X[X[:, 0] < xc - 0.02]
        _, lab = kmeans2(L, n_pair, seed=rng, minit="++")
        axis = np.array([xc, float(np.median(X[:, 1])), 0.0])
        for k in range(n_pair):
            P = L[lab == k]
            if len(P) < 6:
                continue
            inward = axis - P.mean(0)
            inward[2] = 0.0
            out.append(_ell_from_patch(P, inward, 0.03, "pair" if x0 is not None else "free"))
            if x0 is None:
                M = P * [-1, 1, 1] + [2 * xc, 0, 0]
                out.append(_ell_from_patch(M, axis - M.mean(0) * [1, 1, 0], 0.03, "free"))
    return out


def _jitter_ell(init, rng) -> list[tuple[str, Ellipsoid]]:
    from scipy.spatial.transform import Rotation
    out = []
    for k, e in init:
        R = e.R if k == "mid" else Rotation.from_rotvec(rng.normal(0, 0.15, 3)).as_matrix() @ e.R
        if k == "mid":
            R = _rotx(rng.normal(0, 0.15)) @ e.R
        c = e.center + rng.normal(0, JITTER_M, 3) * ([0, 1, 1] if k == "mid" else 1)
        out.append((k, Ellipsoid(c, R, np.clip(e.radii * (1 + rng.normal(0, 0.1, 3)), 0.007, 0.29))))
    return out


def trunk_fit_inputs(sk: dict, link: str, subject: dict) -> dict:
    """The fit inputs a trunk link's pieces share with its capsules: own skin X (all of it, and a random subset for the
    fit), guard, skin surface, support (seated), keep-out (the chest: the hanging arms' capsules), mirror plane."""
    X_all, guard = link_points(sk, link)
    rng = np.random.default_rng(0)
    X = X_all[rng.choice(len(X_all), MAX_FIT_POINTS, replace=False)] if len(X_all) > MAX_FIT_POINTS else X_all
    keep = arm_keepout(sk, body_capsules_world(subject)) if ("armsdown" in sk and link in ARM_KEEPOUT_LINKS) else None
    sym = _sym_kw(sk, link)
    return {"X_all": X_all, "X": X, "guard": guard, "surface": _local_skin(sk, link),
            "support": support_points(sk, link) if is_seated_link(link) else None, "keepout": keep,
            "x0": sym.get("sym_x0")}


def fit_link_ellipsoids(sk: dict, link: str, subject: dict) -> tuple[list[Ellipsoid], dict]:
    """A trunk link's ellipsoids: every ELL_PLAN layout from ELL_N_STARTS starts, the best (within3 - ELL_COST per
    ellipsoid) grown by greedy pieces under the largest clusters of skin outside the union."""
    inp = trunk_fit_inputs(sk, link, subject)
    X, X_all, x0 = inp["X"], inp["X_all"], inp["x0"]
    kw = {"guard": inp["guard"], "keepout": inp["keepout"], "keepout_margin": ARM_KEEPOUT_MARGIN,
          "surface": inp["surface"], "support": inp["support"]}
    tried = []
    for n_mid, n_pair in ELL_PLAN[_stem(link)]:
        rng = _link_rng(link, f"ell{n_mid}{n_pair}")
        init = init_ellipsoids(X, n_mid, n_pair, x0, rng)
        best = None
        scores = []
        for s in range(ELL_N_STARTS):
            E, form, cost = fit_ellipsoids(X, init if s == 0 else _jitter_ell(init, rng), x0, **kw)
            w = _within3_ell(E, X_all)
            scores.append(round(w, 4))
            if best is None or w > best[1]:
                best = (E, w, form)
        tried.append({"layout": [n_mid, n_pair], "n": len(best[0]), "within3": round(best[1], 4), "starts": scores,
                      "E": best[0], "form": best[2]})
    best = max(tried, key=lambda t: t["within3"] - ELL_COST * t["n"])
    E, form, w = best["E"], best["form"], best["within3"]
    hist = []
    for _ in range(ELL_MAX_ADD.get(_stem(link), 1)):
        s = ell_union_sdf(X_all, E, exact=True)
        added = False
        for cl in _outside_clusters(X_all, s)[:2]:
            P = X_all[cl]
            cen = np.array([x0 if x0 is not None else float(np.median(X_all[:, 0])), float(np.median(X_all[:, 1])),
                            P[:, 2].mean()])
            mid = x0 is not None and abs(P[:, 0].mean() - x0) < 0.03
            if not mid and x0 is not None and P[:, 0].mean() > x0:
                P = P * [-1, 1, 1] + [2 * x0, 0, 0]          # pairs are parameterised on the right (x < x0)
            kind, e = _ell_from_patch(P, cen - P.mean(0), 0.02, "mid" if mid else ("pair" if x0 is not None else "free"))
            if kind == "mid":                                 # one axis along x, the others in the y-z plane
                lo, hi = np.percentile(P, [5, 95], axis=0)
                inw = np.r_[0.0, (cen - P.mean(0))[1:]]
                inw /= max(float(np.linalg.norm(inw)), 1e-9)
                a = float(np.arctan2(inw[2], inw[1]))          # the second axis along the inward direction
                e = Ellipsoid(np.r_[x0, (P.mean(0) + 0.02 * inw)[1:]], _rotx(a),
                              np.array([max(0.5 * (hi[0] - lo[0]), 0.01), 0.02,
                                        max(0.5 * float(np.ptp(np.percentile(P @ (_rotx(a) @ [0, 0, 1.0]), [5, 95]))),
                                            0.01)]))
            E2, form2, _ = fit_ellipsoids(X, form + [(kind, e)], x0, **kw)
            w2 = _within3_ell(E2, X_all)
            if w2 >= w + ADD_MIN_GAIN:
                E, form, w, added = E2, form2, w2, True
                hist.append((int(len(cl)), round(w2, 4)))
                break
        if not added:
            break
    info = {"layout": best["layout"], "within3_layout": best["within3"], "added": hist, "within3": round(w, 4),
            "n_pieces": len(E), "tried": [{k: v for k, v in t.items() if k not in ("E", "form")} for t in tried]}
    if inp["keepout"] is not None:
        info["keepout_min_mm"] = round(float(ell_union_sdf(inp["keepout"], E, exact=True).min()) * 1000, 2)
    return E, info


# =================================================================================================================
# the hand (hand.py calls fit_hand_capsules with the hand rig's skin, in the right hand's frame)
# =================================================================================================================
HAND_DELTA = 0.0015                    # Huber tail (hand), m
HAND_IN_FREE = 0.0003                  # free band before the out-of-skin penalty (hand), m
HAND_GUARD_RADIUS = 0.012
HAND_SELECT_WITHIN = 0.95              # +-1.5 mm
CAVITY_MARGIN = 0.0002                 # keep-out points of a pad's cavity stay this far outside every capsule
# layouts per kind of hand body (smallest first; the first reaching HAND_SELECT_WITHIN wins, else the best)
HAND_PLAN = {
    "phalanx": [("tube", 1, 1, "bone")],
    "metacarpal": [("tube", 1, 1, "bone"), ("tube", 1, 2, "bone"), ("tube", 2, 2, "bone")],
    "thumb_metacarpal": [("tube", 1, 1, "bone"), ("tube", 1, 2, "bone"), ("tube", 2, 2, "bone")],
    "palm": [("tube", 1, 3, "bone"), ("tube", 2, 3, "bone"), ("tube", 2, 4, "bone")],
}


def pad_cavity(pad: dict, depth: float, origin: np.ndarray, margin: float = 0.001) -> np.ndarray:
    """Keep-out points of a pad's cavity (hand frame): its footprint (+ margin each side) from the pad face down to
    `depth` behind it. pad: hand.py's pad dict (pos, normal, axis, length, width in its body's frame)."""
    n = np.asarray(pad["normal"], float)
    n /= np.linalg.norm(n)
    a = np.asarray(pad["axis"], float)
    a = a - (a @ n) * n
    a /= np.linalg.norm(a)
    w = np.cross(n, a)
    gu, gv, gd = np.meshgrid(np.linspace(-0.5, 0.5, 9), np.linspace(-0.5, 0.5, 7), np.linspace(0, 1, 5))
    return (origin + np.asarray(pad["pos"], float) + np.outer(gu.ravel() * (pad["length"] + 2 * margin), a)
            + np.outer(gv.ravel() * (pad["width"] + 2 * margin), w) - np.outer(gd.ravel() * depth, n))


def under_pad(X: np.ndarray, pad: dict, depth: float, origin: np.ndarray, margin: float = 0.001) -> np.ndarray:
    """Which skin points (hand frame) lie in a pad's footprint prism in front of its cavity floor (the pulp the pad
    replaces: left out of the fit)."""
    n = np.asarray(pad["normal"], float)
    n /= np.linalg.norm(n)
    a = np.asarray(pad["axis"], float)
    a = a - (a @ n) * n
    a /= np.linalg.norm(a)
    w = np.cross(n, a)
    Y = X - origin - np.asarray(pad["pos"], float)
    return ((np.abs(Y @ a) <= 0.5 * pad["length"] + margin) & (np.abs(Y @ w) <= 0.5 * pad["width"] + margin)
            & (Y @ n >= -depth - margin))


def fit_hand_capsules(V: np.ndarray, closed_V: np.ndarray, closed_F: np.ndarray, groups: dict[int, np.ndarray],
                      P: np.ndarray, kinds: dict[int, str], axes: dict[int, np.ndarray], pads: list[dict] | None = None,
                      depth: dict | None = None) -> tuple[dict[int, list[Capsule]], dict]:
    """Capsules per hand body (hand frame, right hand at rest): {body joint index: [Capsule]}, info.
    V: rest skin (V,3); closed_V / closed_F: the skin closed at the wrist (hand.closed_skin), for the out-of-skin
    penalty; groups: {body: vertex ids of its collider}; kinds: {body: HAND_PLAN key}; axes: {body: capsule axis (its
    bone)}; pads / depth: pad dicts (hand.py _pad_geometry, positions in their body's frame) and cavity depths
    {"tip": m, "palm": m} (None: no pads, no cavities)."""
    surf = LocalSkin(closed_V, closed_F)
    all_ids = np.unique(np.concatenate(list(groups.values())))
    keep = np.concatenate([pad_cavity(pg, depth["tip" if pg["kind"] == "tip" else "palm"], P[pg["joint"]])
                           for pg in pads]) if pads and depth else np.zeros((0, 3))
    out, info = {}, {}
    for j, ids in groups.items():
        X = V[ids]
        fit_mask = np.ones(len(X), bool)
        if pads and depth:
            for pg in pads:
                fit_mask &= ~under_pad(X, pg, depth["tip" if pg["kind"] == "tip" else "palm"], P[pg["joint"]])
        others = np.setdiff1d(all_ids, ids)
        d, _ = cKDTree(X).query(V[others], distance_upper_bound=HAND_GUARD_RADIUS)
        guard = V[others[np.isfinite(d)]]
        tried = []
        for layout in HAND_PLAN[kinds[j]]:
            init = init_tube(X[fit_mask], layout[1], layout[2], axes[j])
            caps, cost = fit_capsules(X[fit_mask], init, guard=guard, keepout=keep, keepout_margin=CAVITY_MARGIN,
                                      delta=HAND_DELTA, in_free=HAND_IN_FREE, surface=surf, box_margin=0.005,
                                      r_bounds=(0.0015, 0.03))
            s = capsule_sdf(X[fit_mask], caps)
            within = float(np.mean(np.abs(s) <= 0.0015))
            tried.append({"layout": list(map(str, layout)), "n": len(caps), "cost": cost, "within1.5": within,
                          "caps": caps})
            if within >= HAND_SELECT_WITHIN:
                break
        best = next((t for t in tried if t["within1.5"] >= HAND_SELECT_WITHIN), None) or \
            max(tried, key=lambda t: t["within1.5"])
        out[j] = best["caps"]
        info[j] = {"layout": best["layout"], "tried": [{k: v for k, v in t.items() if k != "caps"} for t in tried],
                   "n_fit": int(fit_mask.sum()), "n_under_pads": int((~fit_mask).sum())}
    return out, info


def hand_forearm(subject: dict) -> dict:
    """The right forearm's capsule nearest the wrist, relative to the wrist (the right hand's frame): {p0, p1,
    radius} (hand.py's subject_dims["forearm"] format). Always the base fit's (not the wrist-clear refit's): it only
    feeds the hand's at-rest forearm excludes, which selfcol v3 recomputes on the final colliders, and it is part of the
    hand cache's key (the vendored hand caches stay valid whatever wrist_clear() says)."""
    sk = skin(subject)
    wrist = sk["origin"]["RightHand"]
    from .body import DEFAULT_SUBJECT
    s = {**DEFAULT_SUBJECT, **(subject or {})}
    caps = _body_capsules_world(tuple(sorted((k, s[k]) for k in ("set", "version", "id"))))["RightForeArm"]
    c = min(caps, key=lambda c: float(seg_dist(wrist[None], c.p0, c.p1)[0] - c.radius))
    return {"p0": (c.p0 - wrist).tolist(), "p1": (c.p1 - wrist).tolist(), "radius": float(c.radius)}


# =================================================================================================================
# metrics (validation page, tests): skin -> collider signed distances and collider poke-out, hulls or capsules
# =================================================================================================================
def tpose_model(subject: dict | None = None, colliders: str = "capsule", pads: bool = False):
    """(model, data, body) of the subject alone at the T-pose in body.xml's native frame (qpos0, root at the skin's
    Hips origin, no rotation), hand v2; pads False = unrecessed hand colliders (the fit as such)."""
    import mujoco
    from .body import load_body
    from .body import DEFAULT_SUBJECT
    s = {**DEFAULT_SUBJECT, **(subject or {})}
    sk = skin(s)
    b = load_body(s, root_pos=tuple(sk["origin"]["Hips"]), root_quat=(1.0, 0.0, 0.0, 0.0), hand="v2",
                  pads="on" if pads else "off", options={"colliders": colliders})
    xml = (f'<mujoco><compiler angle="radian" autolimits="true"/><size memory="64M"/>'
           f'<default>{b.default_xml}</default><asset>{b.assets_xml}</asset><worldbody>{b.body_xml}</worldbody>'
           f'<tendon>{b.tendon_xml}</tendon><equality>{b.equality_xml}</equality><contact>{b.contact_xml}</contact>'
           f'</mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    return m, d, b


def model_geoms(m, d, bodies=None) -> list[dict]:
    """Colliding geoms (contype or conaffinity set) of the given bodies (names; None = all) at the data's pose:
    {name, link, type: capsule | sphere | mesh | other, p0, p1, radius | verts, faces}."""
    import mujoco
    out = []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        link = m.body(m.geom_bodyid[g]).name
        if bodies is not None and link not in bodies:
            continue
        R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g].copy()
        t = m.geom_type[g]
        e = {"name": m.geom(g).name, "link": link}
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            h = m.geom_size[g, 1]
            e.update(type="capsule", p0=p - h * R[:, 2], p1=p + h * R[:, 2], radius=float(m.geom_size[g, 0]))
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            e.update(type="sphere", p0=p, p1=p.copy(), radius=float(m.geom_size[g, 0]))
        elif t == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            from scipy.spatial import ConvexHull
            X = p + v @ R.T
            e.update(type="mesh", verts=X, faces=ConvexHull(X).simplices)
        elif t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            e.update(type="ellipsoid", center=p.copy(), R=R.copy(), radii=m.geom_size[g].copy())
        else:
            e.update(type="other")
        out.append(e)
    return out


def moved_geom(e: dict, R: np.ndarray, c: np.ndarray) -> dict:
    """A model_geoms entry turned by R about the point c."""
    f = dict(e)
    for k in ("p0", "p1", "verts", "center"):
        if k in e:
            f[k] = (e[k] - c) @ R.T + c
    if "R" in e:
        f["R"] = R @ e["R"]
    return f


def _hull_sdf(X: np.ndarray, verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull
    eq = ConvexHull(verts).equations
    inside = (X @ eq[:, :3].T + eq[:, 3]).max(1)
    best = np.full(len(X), np.inf)
    for f in faces:
        A, B, C = (np.broadcast_to(verts[i], X.shape) for i in f)
        Q, _ = _closest_on_triangles(X, A, B, C)
        best = np.minimum(best, np.linalg.norm(X - Q, axis=1))
    return np.where(inside <= 0, inside, best)


def _aabb(e: dict) -> tuple[np.ndarray, np.ndarray]:
    if e["type"] == "mesh":
        return e["verts"].min(0), e["verts"].max(0)
    if e["type"] == "ellipsoid":
        h = np.sqrt(((e["R"] * e["radii"]) ** 2).sum(1))          # half extents of the ellipsoid's AABB
        return e["center"] - h, e["center"] + h
    r = e.get("radius", 0.0)
    return np.minimum(e["p0"], e["p1"]) - r, np.maximum(e["p0"], e["p1"]) + r


def geoms_sdf(X: np.ndarray, geoms: list[dict], reach: float = 0.08) -> np.ndarray:
    """Signed distance (N,) of points to the union of model_geoms entries (capsules, spheres, convex meshes); geoms
    farther than `reach` from the points' bounding box are skipped unless no geom is nearer."""
    if not len(X):
        return np.zeros(0)
    lo, hi = X.min(0) - reach, X.max(0) + reach
    near = [e for e in geoms if e["type"] != "other" and np.all(_aabb(e)[0] <= hi) and np.all(_aabb(e)[1] >= lo)]
    out = _geoms_sdf(X, near)
    far = ~np.isfinite(out) | (out > reach)
    if far.any() and len(near) < len(geoms):
        out[far] = np.minimum(out[far], _geoms_sdf(X[far], [e for e in geoms if e not in near]))
    return out


def _geoms_sdf(X: np.ndarray, geoms: list[dict]) -> np.ndarray:
    out = np.full(len(X), np.inf)
    for e in geoms:
        if e["type"] in ("capsule", "sphere"):
            out = np.minimum(out, seg_dist(X, e["p0"], e["p1"]) - e["radius"])
        elif e["type"] == "mesh":
            out = np.minimum(out, _hull_sdf(X, e["verts"], e["faces"]))
        elif e["type"] == "ellipsoid":
            out = np.minimum(out, ellipsoid_sdf(X, e["center"], e["R"], e["radii"]))
    return out


def sample_geoms(geoms: list[dict], spacing: float) -> list[np.ndarray]:
    """Surface samples of each geom (about `spacing` apart)."""
    import trimesh
    out = []
    for e in geoms:
        if e["type"] in ("capsule", "sphere"):
            out.append(sample_capsule(Capsule(e["p0"], e["p1"], e["radius"]), spacing))
        elif e["type"] == "mesh":
            tm = trimesh.Trimesh(e["verts"], e["faces"], process=False)
            n = max(64, int(tm.area / spacing ** 2))
            out.append(np.asarray(trimesh.sample.sample_surface(tm, n, seed=0)[0]))
        elif e["type"] == "ellipsoid":
            out.append(sample_ellipsoid(Ellipsoid(e["center"], e["R"], e["radii"]), spacing))
        else:
            out.append(np.zeros((0, 3)))
    return out


def _stats(s: np.ndarray, tol: float) -> dict:
    if not len(s):
        return {}
    return {"n": int(len(s)), "within": round(float(np.mean(np.abs(s) <= tol)), 4),
            "rms_mm": round(float(np.sqrt(np.mean(s ** 2))) * 1000, 2),
            "p95_abs_mm": round(float(np.percentile(np.abs(s), 95)) * 1000, 2),
            "frac_outside_gt10mm": round(float(np.mean(s > 0.010)), 4),
            "max_outside_mm": round(float(s.max()) * 1000, 2),          # skin vertex outside the colliders (gap)
            "max_inside_mm": round(float(-s.min()) * 1000, 2)}          # skin vertex inside a collider


def _poke(P: np.ndarray, sdf, tol: float) -> dict:
    if not len(P):
        return {}
    po = sdf(P)
    return {"n_samples": int(len(P)), "max_mm": round(float(po.max()) * 1000, 2),
            "p99_mm": round(float(np.percentile(po, 99)) * 1000, 2),
            "frac_over_tol": round(float(np.mean(po > tol)), 4)}


BODY_TOL, HAND_TOL = 0.003, 0.0015


def fit_metrics(subject: dict | None = None, colliders: str = "capsule", spacing: float = 0.003,
                hand_spacing: float = 0.001) -> dict:
    """Per link and per region: skin vertex -> collider signed distances (own link's union and every collider of the
    body / hand) and collider surface -> skin (poke-out), at the T-pose with unrecessed hand colliders; and the
    seated pelvis + thighs (seated skin vs colliders turned with the thighs). Body skin: SOMA-X (fit_owner
    ownership); hand: the v2 hand's rig skin (hand.py own partition), both hands."""
    from . import hand as hand_mod
    from .body import DEFAULT_SUBJECT
    s = {**DEFAULT_SUBJECT, **(subject or {})}
    sk = skin(s)
    m, d, _ = tpose_model(s, colliders, pads=False)
    G = model_geoms(m, d)
    by_link: dict[str, list] = {}
    for e in G:
        by_link.setdefault(e["link"], []).append(e)
    own = fit_owner(sk)
    keep_f = ~np.isin(sk["F"], np.where(sk["owner"] == "")[0]).any(1)
    body_sdf = SkinSDF(sk["V"], sk["F"][keep_f], occupancy=Occupancy(sk["V"], sk["F"]))
    links, regions = {}, {}
    body_geoms = [e for e in G if e["link"] in BODY_LINKS]
    pool: dict[str, dict[str, list]] = {}
    for link in BODY_LINKS:
        X = sk["V"][own == link]
        sl = geoms_sdf(X, by_link.get(link, []))
        sa = geoms_sdf(X, body_geoms)
        P = np.vstack(sample_geoms(by_link.get(link, []), spacing) or [np.zeros((0, 3))])
        links[link] = {"region": region_of(link), "n_geoms": len(by_link.get(link, [])),
                       "geom_types": sorted({e["type"] for e in by_link.get(link, [])}),
                       "link_union": _stats(sl, BODY_TOL), "all_colliders": _stats(sa, BODY_TOL),
                       "poke_out": _poke(P, body_sdf, BODY_TOL)}
        pr = pool.setdefault(region_of(link), {"sl": [], "sa": [], "po": []})
        pr["sl"].append(sl)
        pr["sa"].append(sa)
        pr["po"].append(P)
    # hands: the rig skin of the v2 hand (unrecessed), mirrored for the left
    Gh = hand_mod.hand_geometry(s, "Right", pads=False, colliders=colliders)
    V, hown = Gh["V"], Gh["own"]
    closed = hand_mod.closed_skin(V, hand_mod.rig(Gh.get("rig"))["F"])
    # palmar skin (contact-relevant fit): the flat T-pose hand's rig skin facing -z (palms down)
    palmar = np.asarray(closed.vertex_normals, float)[:len(V), 2] < -CONTACT_COS
    palm_bodies = {j for j in hand_mod.BODY_JOINTS                 # the palm, metacarpals and thenar
                   if j == 0 or hand_mod.JOINTS[j] in ("Thumb1", "Index1", "Middle1", "Ring1", "Pinky1")}
    hc: dict[str, list] = {"palm": [], "finger pads": []}
    for side, Mv in (("Right", np.eye(3)), ("Left", hand_mod.M_MIRROR)):
        o = d.xpos[m.body(f"{side}Hand").id]
        Vw = V @ Mv.T + o
        Cv = np.asarray(closed.vertices) @ Mv.T + o
        Cf = np.asarray(closed.faces)[:, ::-1] if side == "Left" else np.asarray(closed.faces)
        hsdf = SkinSDF(Cv, Cf)
        hbodies = [hand_mod.body_name(side, j) for j in hand_mod.BODY_JOINTS]
        hgeoms = [e for e in G if e["link"] in hbodies]
        for j in hand_mod.BODY_JOINTS:
            bn = hand_mod.body_name(side, j)
            X = Vw[hown == j]
            sl = geoms_sdf(X, by_link.get(bn, []))
            sa = geoms_sdf(X, hgeoms)
            P = np.vstack(sample_geoms(by_link.get(bn, []), hand_spacing) or [np.zeros((0, 3))])
            pk = _poke(P, hsdf, HAND_TOL)
            links[bn] = {"region": "hand", "n_geoms": len(by_link.get(bn, [])),
                         "geom_types": sorted({e["type"] for e in by_link.get(bn, [])}),
                         "link_union": _stats(sl, HAND_TOL), "all_colliders": _stats(sa, HAND_TOL), "poke_out": pk}
            pr = pool.setdefault("hand", {"sl": [], "sa": [], "po": [], "po_vals": []})
            hc["palm" if j in palm_bodies else "finger pads"].append(sl[palmar[hown == j]])
            pr["sl"].append(sl)
            pr["sa"].append(sa)
            pr["po_vals"].append(hsdf(P) if len(P) else np.zeros(0))
    hand_contact = {}
    for name, v in hc.items():
        sv = np.concatenate(v) if v else np.zeros(0)
        if len(sv):
            hand_contact[name] = {**_stats(sv, HAND_TOL), "tol_mm": HAND_TOL * 1000,
                                  "frac_in_gt_tol": round(float(np.mean(sv < -HAND_TOL)), 4),
                                  "frac_out_gt_tol": round(float(np.mean(sv > HAND_TOL)), 4)}
    for r, pr in pool.items():
        tol = HAND_TOL if r == "hand" else BODY_TOL
        po = np.concatenate(pr["po_vals"]) if r == "hand" else body_sdf(np.vstack(pr["po"]))
        regions[r] = {"link_union": _stats(np.concatenate(pr["sl"]), tol),
                      "all_colliders": _stats(np.concatenate(pr["sa"]), tol),
                      "poke_out": {"max_mm": round(float(po.max()) * 1000, 2),
                                   "p99_mm": round(float(np.percentile(po, 99)) * 1000, 2),
                                   "frac_over_tol": round(float(np.mean(po > tol)), 4)},
                      "n_geoms": sum(links[l]["n_geoms"] for l in links if links[l]["region"] == r),
                      "tol_mm": tol * 1000}
    contact = contact_metrics(sk, by_link)
    contact.update(hand_contact)
    return {"subject": s, "colliders": colliders, "links": links, "regions": regions,
            "seated": seated_metrics(sk, by_link), "armsdown": armsdown_metrics(sk, by_link), "contact": contact}


# The skin that touches things (contact-relevant fit, 2026-11-13): each surface in the pose it makes contact in, against
# its own link's colliders (the skin turned back into the link's T-pose frame), vertices whose skin normal points the
# way the contact pushes:
#   front chest     Chest skin facing forward (n . -y > CONTACT_COS), arms-down skin (a hand, a cup, a table edge);
#   back            Spine1 / Spine2 / Chest skin facing back (n . +y), T-pose / arms-down skin (the backrest);
#   forearm under   forearm skin facing down at the T-pose, palms down (n . -z: resting on a table or the thighs);
#   thigh top       thigh skin facing up with the thigh level, seated 70 deg (a resting hand, the table's underside);
#   thigh under     thigh skin facing down, seated 70 deg (the seat pan);
#   buttocks        pelvis skin (with the gluteal skin) facing down with the thighs level and within BUTTOCKS_BAND of
#                   its lowest point, seated 70 deg (the seat pan);
#   palm / finger pads  the v2 hand's rig skin facing palmar (n . -z at the flat T-pose hand), palm and fingers apart.
CONTACT_COS = 0.5
BUTTOCKS_BAND = 0.06


def _vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    import trimesh
    return np.asarray(trimesh.Trimesh(V, F, process=False).vertex_normals, float)


def contact_surfaces(sk: dict) -> dict[str, dict]:
    """{surface: {"links": [...], "pose": ..., "X": {link: skin points in the link's T-pose frame}}} (see above)."""
    own = fit_owner(sk)
    F = sk["F"]
    out: dict[str, dict] = {}

    def add(name, link, Y, sel):
        if sel.any():
            out.setdefault(name, {})[link] = Y[sel]

    # front chest / back: the chest in the arms-down skin (when there is one), the spine at the T-pose
    for link in ("Spine1", "Spine2", "Chest"):
        Y = armsdown_skin(sk, link) if is_armsdown_link(sk, link) else sk["V"]
        N = _vertex_normals(Y, F)
        if link == "Chest":
            add("front chest", link, Y, (own == link) & (N[:, 1] < -CONTACT_COS))
        add("back", link, Y, (own == link) & (N[:, 1] > CONTACT_COS))
    NV = _vertex_normals(sk["V"], F)
    for side in ("Right", "Left"):
        link = f"{side}ForeArm"
        add("forearm under", link, sk["V"], (own == link) & (NV[:, 2] < -CONTACT_COS))
    k70 = int(np.argmin(np.abs(sk["seated_deg"] - 70.0)))
    ids = sk["seated_ids"]
    for side in ("Right", "Left"):                     # thigh level: its T-pose frame turned back (seated_full)
        link = f"{side}Leg"
        Y = seated_full(sk, k70, link)
        R = flex(sk["seated_deg"][k70])
        N = _vertex_normals(seated_full(sk, k70), F) @ R    # normals in the turned-back frame
        sel = np.zeros(len(own), bool)
        sel[ids] = True
        add("thigh top", link, Y, sel & (own == link) & (N[:, 1] < -CONTACT_COS))       # thigh level: up = -y here
        add("thigh under", link, Y, sel & (own == link) & (N[:, 1] > CONTACT_COS))
    Ys = seated_full(sk, k70)
    a = np.deg2rad(90.0 - sk["seated_deg"][k70])
    up = np.array([0.0, -np.sin(a), np.cos(a)])      # the pelvis reclined by 90 deg - flexion: thighs level
    N = _vertex_normals(Ys, F)
    h = Ys @ up
    hips = np.zeros(len(own), bool)
    hips[ids] = True
    hips &= own == "Hips"
    add("buttocks", "Hips", Ys, hips & (N @ up < -CONTACT_COS) & (h <= h[hips].min() + BUTTOCKS_BAND))
    return out


def contact_metrics(sk: dict, by_link: dict) -> dict:
    """Fit on the skin that touches things (contact_surfaces): within +-3 mm of the own link's colliders, rms, p95, and
    the share of the surface more than 3 mm inside a collider (collider standing out: early contact) or outside all of
    them (collider short: late contact)."""
    out = {}
    for name, per_link in contact_surfaces(sk).items():
        s = np.concatenate([geoms_sdf(X, by_link.get(link, [])) for link, X in per_link.items()])
        st = _stats(s, BODY_TOL)
        st.update(links=sorted(per_link), frac_in_gt3mm=round(float(np.mean(s < -BODY_TOL)), 4),
                  frac_out_gt3mm=round(float(np.mean(s > BODY_TOL)), 4))
        out[name] = st
    return out


def posed_skin(sk: dict, model, data) -> np.ndarray:
    """The subject's skin (V, 3) skinned to a compiled model's current link poses (world frame): linear blend skinning,
    v = sum_j w_j (R_b (v - o_b) + x_b) with each skin joint's MuJoCo body b (link_of; hand joints: their hand body,
    an end joint its last phalanx) and o_b its T-pose origin (link frames are world-aligned at the T-pose). No pose
    correctives or soft-tissue deformation."""
    t = topology(topology_name(sk["meta"].get("subject")))
    names = [str(n) for n in t["joint_names"]]
    bodies = {model.body(i).name: i for i in range(model.nbody)}

    def body_of(n):
        if n.endswith("End") and "Hand" in n:
            base = n[:-3]
            n = base + ("3" if "Thumb" in base else "4")
        n = link_of(n)
        return n if n in bodies else None

    V = sk["V"]
    out = np.zeros_like(V)
    wsum = np.zeros(len(V))
    for k in range(t["w_idx"].shape[1]):
        idx, w = t["w_idx"][:, k], t["w_val"][:, k].astype(float)
        for j in np.unique(idx[w > 0]):
            bn = body_of(names[j])
            if bn is None or bn not in sk["origin"] and names[j] not in sk["origin"]:
                continue
            o = sk["origin"].get(bn, sk["origin"].get(names[j]))
            sel = (idx == j) & (w > 0)
            b = bodies[bn]
            R, x = data.xmat[b].reshape(3, 3), data.xpos[b]
            out[sel] += w[sel, None] * ((V[sel] - o) @ R.T + x)
            wsum[sel] += w[sel]
    return out / np.maximum(wsum, 1e-9)[:, None]


SKIN_OVERLAP_SKIP = 0.10                # skin_overlap leaves out upper-arm skin this close to the shoulder joint, m
SKIN_BOUNDARY_BAND = 0.04               # ... and arm skin nearest to the trunk patch within this of its open boundary, m


def skin_overlap(sk: dict, V: np.ndarray, side: str, trunk=("Hips", "Spine1", "Spine2", "Chest"),
                 reach: float = 0.05, shoulder: np.ndarray | None = None) -> dict:
    """How deep side's arm skin (upper arm, forearm, hand) lies inside the trunk's skin in a posed skin V: signed
    distance of the arm vertices to the trunk-owned faces (an open surface, signed by its normals: valid near it),
    among vertices within `reach` of it and, for the upper arm, farther than SKIN_OVERLAP_SKIP from the shoulder joint
    (`shoulder`, world; the armpit, where the arm and trunk skins meet and linear blend skinning folds them).
    {"depth_mm": deepest arm vertex inside the trunk skin, "n_inside": count}."""
    own = sk["owner"]
    tri = sk["F"][np.isin(own[sk["F"]], trunk).all(1)]
    arm = np.array([i for i, o in enumerate(own) if str(o).startswith((f"{side}Arm", f"{side}ForeArm", f"{side}Hand"))],
                   np.int64)
    if shoulder is not None:
        upper = own[arm] == f"{side}Arm"
        arm = arm[~upper | (np.linalg.norm(V[arm] - shoulder, axis=1) > SKIN_OVERLAP_SKIP)]
    # the trunk patch is an open surface: near its boundary (neck, arm holes, hip creases) the sign is unreliable, so
    # arm vertices whose nearest trunk vertex lies within SKIN_BOUNDARY_BAND of the boundary are left out
    e = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    bnd = np.unique(ue[cnt == 1])
    tv = np.unique(tri)
    if len(bnd):
        db, _ = cKDTree(V[bnd]).query(V[tv])
        interior = tv[db > SKIN_BOUNDARY_BAND]
        _, near = cKDTree(V[tv]).query(V[arm])
        arm = arm[np.isin(tv[near], interior)]
    sdf = SkinSDF(V, tri)
    d = sdf(V[arm])
    d = d[np.abs(d) < reach]
    return {"depth_mm": round(float(max(0.0, -d.min())) * 1000, 2) if len(d) else 0.0,
            "n_inside": int(np.sum(d < 0))}


def armsdown_metrics(sk: dict, by_link: dict) -> dict:
    """The trunk, clavicle, neck and upper-arm colliders against the arms-down skin (drink_water's seated arms),
    each link's skin turned back into its T-pose frame, per link and pooled (trunk = Spine1, Spine2, Chest)."""
    if "armsdown" not in sk:
        return {}
    own = fit_owner(sk)
    out, pool = {}, {}
    for link in ("Spine1", "Spine2") + ARMSDOWN_LINKS:
        sv = geoms_sdf(armsdown_skin(sk, link)[own == link], by_link.get(link, []))
        out[link] = _stats(sv, BODY_TOL)
        grp = "trunk" if link in ("Spine1", "Spine2", "Chest") else region_of(link)
        pool.setdefault(grp, []).append(sv)
    out["pooled"] = {g: _stats(np.concatenate(v), BODY_TOL) for g, v in pool.items()}
    return out


def seated_metrics(sk: dict, by_link: dict) -> dict:
    """The pelvis and thighs at each stored seated hip flexion: seated skin (pelvis- and thigh-owned) vs the pelvis
    colliders and the thigh colliders turned with the thighs; the support: lowest skin vs lowest collider point with
    the thighs level (pelvis reclined by 90 deg - flexion), for the buttocks (pelvis) and the thighs."""
    own = fit_owner(sk)[sk["seated_ids"]]
    out = {}
    for k, deg in enumerate(sk["seated_deg"]):
        R = flex(deg)
        geoms = {"Hips": by_link.get("Hips", [])}
        for t in ("LeftLeg", "RightLeg"):
            geoms[t] = [moved_geom(e, R, sk["origin"][t]) for e in by_link.get(t, [])]
        allg = sum(geoms.values(), [])
        Y = sk["seated"][k]
        a = np.deg2rad(90.0 - deg)
        up = np.array([0.0, -np.sin(a), np.cos(a)])
        res = {}
        for grp, links in (("pelvis", ("Hips",)), ("thighs", ("LeftLeg", "RightLeg"))):
            sel = np.isin(own, links)
            sv = geoms_sdf(Y[sel], allg)
            skin_low = float((Y[sel] @ up).min())
            lows = []
            for l in links:
                for e in geoms[l]:
                    if e["type"] in ("capsule", "sphere"):
                        lows.append(min(e["p0"] @ up, e["p1"] @ up) - e["radius"])
                    elif e["type"] == "mesh":
                        lows.append(float((e["verts"] @ up).min()))
                    elif e["type"] == "ellipsoid":            # support function along -up
                        lows.append(float(e["center"] @ up - np.linalg.norm((e["R"] * e["radii"]).T @ up)))
            res[grp] = {**_stats(sv, BODY_TOL),
                        "support_offset_mm": round((min(lows) - skin_low) * 1000, 2)}   # > 0: collider above skin
        out[str(int(deg))] = res
    return out


# =================================================================================================================
# caches
# =================================================================================================================
_SKIN_STEM = re.compile(r"^(?P<set>[a-z]+)_(?P<version>v\d+(?:_\d+)*)_(?P<id>[A-Za-z0-9]+)$")


def vendored_subjects() -> list[dict]:
    """Subjects with a skin in SKIN_DIR (<set>_<version>_<id>.npz: the vendored SOMA-X exports and any generated
    SMPL-X skins, e.g. smplx_v1_1_neutral)."""
    out = []
    for p in sorted(SKIN_DIR.glob("*_*_*.npz")):
        m = _SKIN_STEM.match(p.stem)
        if m:
            out.append(m.groupdict())
    return out


def current_cache_files() -> set[str]:
    """The capsule cache files (body capsules_*.json, hand hand_capsules_*.json) the current code reads for every
    vendored subject (hand with and without pads). Their names hash the skin, FIT_VERSION and every fit parameter
    (hand: the subject's hand dims, the pad recess, GEOM_VERSION too), so a file left from older code is never read;
    it is only dead weight (prune_caches)."""
    from . import hand as hand_mod
    hand_mod._geometry_cached.cache_clear()            # so that every hand geometry reports its cache file
    USED_CACHES.clear()
    for s in vendored_subjects():
        if _generated(s["set"]):                       # SMPL-X: local, managed by smplx_body (rebuilds drop them)
            continue
        USED_CACHES.add(capsule_cache_path(s).name)
        for pads in (True, False):
            hand_mod.hand_geometry(s, "Right", pads=pads, colliders="capsule")
    return {n for n in USED_CACHES if n.startswith(("capsules_", "hand_capsules_"))}


def _generated(name: str) -> bool:
    """A set name, or a cache file name, of a locally generated body model (assets.GENERATED_SETS: SMPL-X)."""
    from ..assets import GENERATED_SETS
    return any(name == g or f"_{g}_" in name for g in GENERATED_SETS)


def prune_caches(dry_run: bool = False) -> list[str]:
    """Delete the vendored subjects' capsule cache files the current code does not read (builds the missing ones
    first). Caches of generated SMPL-X subjects are left alone (smplx_body drops them when it rebuilds a subject)."""
    keep = current_cache_files()
    stale = sorted(p.name for p in SKIN_DIR.glob("*capsules_*.json") if p.name not in keep and not _generated(p.name))
    if not dry_run:
        for n in stale:
            (SKIN_DIR / n).unlink()
    return stale
