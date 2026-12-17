"""Thin deformables: `a4_cloth` (a cloth panel: towel, blanket, coat) and `a4_bag`
(a film bag: chip bag, bread bag, trash bag, waste bag, cereal liner), as MuJoCo 2D flexes. PENDING PHYSICS: they need
MuJoCo >= 4.0.1 (chosen, not yet flipped); on 3.14 a 2D flex falls through the table
(flex-geom contacts capped at 50 per pair before 3.16), so the builders refuse to build there. The pure functions
(`cloth_points`, `loop_points`, `fold`, `bag_points`, `*_regions`) run anywhere: the pending tasks' fake logs use them for the rest shape and
the vertex index sets their rubrics read.

Model (the only thin-sheet model that runs next to body v3's solver, implicitfast + CG + noslip, on 4.0.1; the towel
prototype, towel.py): a `flexcomp type="direct" dim="2"` triangle mesh whose edges are
inextensible (`<edge equality="true">`), with NO bending stiffness and no stretch: a sheet that drapes and folds but
does not spring back. Shell bending, stretch and plastic creases (a chip bag that stays rolled by its own stiffness, a
trash bag that stretches over a rim) need integrator="discrete" without noslip, which the body cannot use: each task
states which of its behaviours this model misses. Contact and edge impedance stiff (solref 0.004 1, solimp 0.99 0.999
0.001: light vertices); priority 1 (the skin's: skin-cloth friction = the skin's; the
sheet's own friction applies against furniture); contype 16 / conaffinity 1; selfcollide per task (folding needs
"auto"; cost +2-12 % at rest for 21 x 21).

The mesh is given by explicit points (the rest shape, generated isometrically so that the edge rest lengths are the
flat sheet's) and triangles: `cloth_points(p)` lays a grid (nx x ny, vertex k = ix * ny + iy, x along the width,
y along the length) flat, or folded over a horizontal bar ("hang_over": half each side), or draped over a box edge
("drape_over"), or folded along given lines ("folds"); a hanging loop is an open tape strip (`loop_points`); `bag_points(p)` builds an envelope (two panels sharing the side and bottom seams, open at the top:
a pillow pack) or an open box (a liner / trash bag). Logging: the hook writes extra/<name>_verts (V x 3, world) every
frame. Constants: kind, flex (= entity name: how a flex contact maps to its entity, contacts.py), shape, count, size,
mass, regions {name: [vertex indices]}, rest_points (object frame), edge_length.

Every material number is the task's (tasks/<slug>/source/feasibility.md).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register

MIN_MUJOCO = (3, 16)                 # 2D flex-geom contacts work from 3.16; the plan is 4.0.1
EDGE = 'equality="true" solref="0.004 1" solimp="0.99 0.999 0.001"'
CONTACT = 'condim="3" solref="0.004 1" solimp="0.99 0.999 0.001" priority="1" contype="16" conaffinity="1"'


def _f(*v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _check_version(kind: str) -> None:
    import mujoco
    v = tuple(int(x) for x in mujoco.__version__.split(".")[:2])
    if v < MIN_MUJOCO:
        raise RuntimeError(f"{kind}: pending_physics: a 2D flex needs MuJoCo >= 4.0.1 (this is {mujoco.__version__})")


def _yawq(yaw_deg: float) -> np.ndarray:
    a = np.radians(float(yaw_deg)) / 2
    return np.array([np.cos(a), 0, 0, np.sin(a)])


def _rot(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return np.asarray(v, float) @ R.T


def grid_tris(nx: int, ny: int, base: int = 0) -> np.ndarray:
    t = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = base + i * ny + j, base + (i + 1) * ny + j, base + (i + 1) * ny + j + 1, base + i * ny + j + 1
            t += [(a, b, c), (a, c, d)]
    return np.array(t, int)


# ---- cloth ---------------------------------------------------------------------------------------------------------
CLOTH_DEFAULTS = {"size": [0.40, 0.60], "count": [11, 16], "mass": 0.06, "radius": 0.0015, "friction": 0.3,
                  "shape": "flat", "selfcollide": "none", "bar": {"axis": "x", "radius": 0.012, "at": 0.5},
                  "drape": {"at": 0.5, "edge_radius": 0.01, "drop": 0.25}, "loop": None,
                  "rgba": [0.85, 0.88, 0.95, 1.0]}


def cloth_params(params: dict | None) -> dict:
    p = {**CLOTH_DEFAULTS, **(params or {})}
    p["size"] = [float(v) for v in p["size"]]
    p["count"] = [int(v) for v in p["count"]]
    return p


def _yz(p: dict, s: np.ndarray) -> np.ndarray:
    """The rest shape's cross-section: arc length s along y (0..L; beyond L continues the last direction) -> (y, z)."""
    Ly = p["size"][1]
    shape = p.get("shape", "flat")
    s = np.asarray(s, float)
    if shape in ("flat", "folds"):
        return np.stack([s - Ly / 2, np.zeros_like(s)], axis=-1)
    if shape == "hang_over":
        r = float(p["bar"]["radius"]) + float(p["radius"])
        u = s - float(p["bar"]["at"]) * Ly                   # signed arc length from the top of the bar
        half = np.pi * r / 2
        y = np.where(np.abs(u) <= half, r * np.sin(u / r), np.sign(u) * r)
        z = np.where(np.abs(u) <= half, r * np.cos(u / r), -(np.abs(u) - half))
        return np.stack([y, z], axis=-1)
    if shape == "drape_over":
        r = float(p["drape"]["edge_radius"]) + float(p["radius"])
        u = s - float(p["drape"]["at"]) * Ly
        quarter = np.pi * r / 2
        y = np.where(u <= 0, u, np.where(u <= quarter, r * np.sin(u / r), r))
        z = np.where(u <= 0, 0.0, np.where(u <= quarter, r * np.cos(u / r) - r, -r - (u - quarter)))
        return np.stack([y, z], axis=-1)
    raise ValueError(f"a4_cloth: unknown shape {shape!r}")


def _map(p: dict, x: np.ndarray, s: np.ndarray) -> np.ndarray:
    yz = _yz(p, s)
    return np.stack([np.asarray(x, float), yz[..., 0], yz[..., 1]], axis=-1)


def fold(V: np.ndarray, p0, d, angle_deg: float, lift: float = 0.004) -> np.ndarray:
    """Isometric fold of a flat-lying sheet: the vertices left of the line through p0 along d (left = z x d) rotate
    about the line by angle_deg, rising first; the axis sits lift / 2 above the highest vertex near the line, so a
    180 deg fold lands one layer higher. Exact for creases on grid lines (edge strain only from the layer offset).
    (the recipe of tasks/fold_blanket/fakes.py.)"""
    V = np.array(V, float)
    d = np.array([d[0], d[1], 0.0])
    d /= np.linalg.norm(d)
    n = np.cross([0, 0, 1.0], d)
    o = np.array([p0[0], p0[1], 0.0])
    sd = (V - o) @ n
    mv = sd > 1e-9
    near = np.abs(sd) < 0.04
    o[2] = (V[near, 2].max() if near.any() else V[:, 2].max()) + lift / 2
    r = V[mv] - o
    a = np.radians(angle_deg)
    V[mv] = o + r * np.cos(a) + np.cross(d, r) * np.sin(a) + np.outer(r @ d, d) * (1 - np.cos(a))
    return V


def cloth_points(p: dict) -> np.ndarray:
    """Rest points (object frame) of the nx x ny grid, k = ix * ny + iy. flat: centred on the origin, z = 0.
    hang_over: folded over a horizontal bar along x through the origin (radius r), the fold at fraction `at` of the
    length, both sides hanging down (-z) at y = +-r. drape_over: flat on a support top (z = 0) for y < the drape line,
    then round a box edge (radius) and hanging down. folds: the flat grid folded along the listed lines
    (p["folds"] = [{p: [x, y], d: [dx, dy], angle_deg}], applied in order; p["fold_lift"] the layer gap, default 4 mm),
    then lowered to z >= 0 (a loosely folded start; a true crumple is not generated)."""
    (Wx, Ly), (nx, ny) = p["size"], p["count"]
    X, Sg = np.meshgrid(np.linspace(-Wx / 2, Wx / 2, nx), np.linspace(0.0, Ly, ny), indexing="ij")
    V = _map(p, X.ravel(), Sg.ravel())
    if p.get("shape") == "folds":
        for f in p.get("folds") or []:
            V = fold(V, f["p"], f["d"], float(f["angle_deg"]), float(p.get("fold_lift", 0.004)))
        V[:, 2] -= V[:, 2].min()
    return V


def cloth_regions(p: dict) -> dict[str, list[int]]:
    (nx, ny) = p["count"]
    k = lambda i, j: i * ny + j
    reg = {"corners": [k(0, 0), k(nx - 1, 0), k(0, ny - 1), k(nx - 1, ny - 1)],
           "edge_y0": [k(i, 0) for i in range(nx)], "edge_y1": [k(i, ny - 1) for i in range(nx)],
           "edge_x0": [k(0, j) for j in range(ny)], "edge_x1": [k(nx - 1, j) for j in range(ny)],
           "centre": [k(nx // 2, ny // 2)]}
    if p.get("loop"):
        n = int(p["loop"].get("n", 5))
        reg["loop"] = list(range(nx * ny, nx * ny + n))             # the inner arch: the edge of the hook's hole
        reg["loop_outer"] = list(range(nx * ny + n, nx * ny + 2 * n))
        reg["collar"] = [k(i, ny - 1) for i in range(nx // 2 - 1, nx // 2 + 2)]
    return reg


def loop_points(p: dict) -> tuple[np.ndarray, np.ndarray]:
    """A hanging loop (a fabric tape) as an OPEN strip: an inner and an outer arch of n vertices each, in the cloth's
    plane beyond its y1 edge (the collar), both ending on the collar vertices ix = nx//2 - 1 and nx//2 + 1, the strip
    triangulated between them and the hole between the inner arch and the collar edge left open (a hook passes
    through it). Inner arch height h above the edge, tape width w. The arch is laid out in the flat sheet's (x, arc
    length) coordinates and mapped through the rest shape like the grid. Returns (extra points, extra triangles);
    extra point order: inner arch (n), outer arch (n)."""
    (Wx, Ly), (nx, ny) = p["size"], p["count"]
    lp = p["loop"]
    n, w, h = int(lp.get("n", 5)), float(lp.get("width", 0.012)), float(lp.get("height", 0.03))
    dx = Wx / (nx - 1)
    i0, i1 = nx // 2 - 1, nx // 2 + 1
    x_mid, half = -Wx / 2 + (nx // 2) * dx, dx
    t = np.linspace(0, np.pi, n + 2)[1:-1]
    xin, sin_ = x_mid - half * np.cos(t), Ly + h * np.sin(t)
    xout, sout = x_mid - (half + 0.5 * w) * np.cos(t), Ly + (h + w) * np.sin(t)
    pts = np.vstack([_map(p, xin, sin_), _map(p, xout, sout)])
    N = nx * ny
    inner = list(range(N, N + n))
    outer = list(range(N + n, N + 2 * n))
    c0, c1 = i0 * ny + ny - 1, i1 * ny + ny - 1
    tris = [(c0, outer[0], inner[0])]
    for j in range(n - 1):
        tris += [(inner[j], outer[j], outer[j + 1]), (inner[j], outer[j + 1], inner[j + 1])]
    tris.append((inner[-1], outer[-1], c1))
    return pts, np.array(tris, int)


class VertsHook(Hook):
    def __init__(self, name: str):
        self.name = name

    def bind(self, model, data) -> None:
        import mujoco
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, self.name)
        self.va, self.vn = int(model.flex_vertadr[fid]), int(model.flex_vertnum[fid])

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_verts": np.array(data.flexvert_xpos[self.va:self.va + self.vn], np.float32)}


def _flex_xml(name, pts_w, tris, p, dim=2) -> str:
    return (f'<flexcomp name="{name}" type="direct" dim="{dim}" point="{_f(*pts_w.ravel())}" '
            f'element="{" ".join(str(int(v)) for v in tris.ravel())}" radius="{_f(p["radius"])}" mass="{_f(p["mass"])}" '
            f'rgba="{_f(*p["rgba"])}"><edge {EDGE}/>'
            f'<contact {CONTACT} friction="{_f(p["friction"], 0.005, 0.0001)}" selfcollide="{p["selfcollide"]}"/>'
            f'</flexcomp>')


def _pose(ctx: BuildContext, params: dict):
    o = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q = np.asarray(ctx.quat, float) if ctx.quat is not None else _yawq(params.get("yaw_deg", 0.0))
    return o, q


@register("a4_cloth")
def build_a4_cloth(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    _check_version("a4_cloth")
    p = cloth_params(params)
    pts, tris = cloth_points(p), grid_tris(*p["count"])
    if p.get("loop"):
        lp, lt = loop_points(p)
        pts, tris = np.vstack([pts, lp]), np.vstack([tris, lt])
    o, q = _pose(ctx, params)
    pw = o + _rot(q, pts)
    const = {"entity": name, "kind": params.get("kind", "cloth"), "flex": name, "shape": p["shape"],
             "size": p["size"], "count": p["count"], "mass": float(p["mass"]), "regions": cloth_regions(p),
             "rest_points": pts.tolist(), "edge_length": [p["size"][0] / (p["count"][0] - 1),
                                                          p["size"][1] / (p["count"][1] - 1)],
             "vertex_order": "k = ix * ny + iy (x across, y along); loop vertices after the grid", "parts": []}
    return ObjectParts(name=name, worldbody=_flex_xml(name, pw, tris, p), entities={name: []},
                       constants={name: const}, hooks=[VertsHook(name)])


# ---- bag -----------------------------------------------------------------------------------------------------------
BAG_DEFAULTS = {"style": "envelope", "size": [0.25, 0.35], "gusset": 0.0, "count": [9, 13], "mass": 0.008,
                "radius": 0.001, "friction": 0.5, "selfcollide": "auto", "rgba": [0.85, 0.85, 0.9, 0.7]}


def bag_params(params: dict | None) -> dict:
    p = {**BAG_DEFAULTS, **(params or {})}
    p["size"] = [float(v) for v in p["size"]]
    p["count"] = [int(v) for v in p["count"]]
    return p


def bag_points(p: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """envelope (a pillow pack lying flat): front panel at z = +g, back panel at z = 0 (g = the flat bag's tiny
    opening, 2 mm), nx across (x), ny from the bottom seam (y = 0) to the open top (y = L); the side seams (ix = 0,
    nx - 1) and the bottom seam (iy = 0) are shared vertices. open_box (a liner / trash bag standing open): a W x D
    bottom and four walls of height L, the top open. Returns (points, triangles, regions)."""
    (W, L), (nx, ny) = p["size"], p["count"]
    if p["style"] == "envelope":
        g = 0.002
        xs, ys = np.linspace(-W / 2, W / 2, nx), np.linspace(0, L, ny)
        back = np.array([[x, y, 0.0] for x in xs for y in ys])
        idx_front = {}
        pts = list(back)
        for i in range(nx):
            for j in range(ny):
                if i in (0, nx - 1) or j == 0:
                    idx_front[(i, j)] = i * ny + j            # seam: shared with the back panel
                else:
                    idx_front[(i, j)] = len(pts)
                    pts.append([xs[i], ys[j], g])
        tb = grid_tris(nx, ny)
        tf = []
        for i in range(nx - 1):
            for j in range(ny - 1):
                a, b = idx_front[(i, j)], idx_front[(i + 1, j)]
                c, d = idx_front[(i + 1, j + 1)], idx_front[(i, j + 1)]
                tf += [(a, c, b), (a, d, c)]
        tris = np.vstack([tb, np.array(tf, int)])
        rim_back = [i * ny + ny - 1 for i in range(nx)]
        rim_front = [idx_front[(i, ny - 1)] for i in range(nx)]
        regions = {"rim_back": rim_back, "rim_front": rim_front, "rim": sorted(set(rim_back + rim_front)),
                   "bottom": [i * ny for i in range(nx)], "back": list(range(nx * ny)),
                   "front": sorted({v for v in idx_front.values()}),
                   "top_band": sorted({i * ny + j for i in range(nx) for j in range(int(0.75 * ny), ny)} |
                                      {idx_front[(i, j)] for i in range(nx) for j in range(int(0.75 * ny), ny)})}
        return np.array(pts, float), tris, regions
    if p["style"] == "open_box":
        D = float(p.get("depth", W))
        n_w, n_d, n_h = nx, max(3, int(round(nx * D / W))), ny
        pts, tris, rim, bottom = [], [], [], []
        # walls: a ring of perimeter points x n_h rows (closed loop), z from 0 to L
        per = []
        for t in np.linspace(0, 1, n_w)[:-1]:
            per.append((-W / 2 + W * t, -D / 2))
        for t in np.linspace(0, 1, n_d)[:-1]:
            per.append((W / 2, -D / 2 + D * t))
        for t in np.linspace(0, 1, n_w)[:-1]:
            per.append((W / 2 - W * t, D / 2))
        for t in np.linspace(0, 1, n_d)[:-1]:
            per.append((-W / 2, D / 2 - D * t))
        m = len(per)
        for r_, z in enumerate(np.linspace(0, L, n_h)):
            for (x, y) in per:
                pts.append([x, y, z])
        for r_ in range(n_h - 1):
            for c in range(m):
                a, b = r_ * m + c, r_ * m + (c + 1) % m
                cc, d = (r_ + 1) * m + (c + 1) % m, (r_ + 1) * m + c
                tris += [(a, b, cc), (a, cc, d)]
        rim = list(range((n_h - 1) * m, n_h * m))
        bottom_ring = list(range(m))
        ctr = len(pts)
        pts.append([0.0, 0.0, 0.0])                         # bottom: a fan to its centre
        for c in range(m):
            tris.append((bottom_ring[c], ctr, bottom_ring[(c + 1) % m]))
        regions = {"rim": rim, "bottom": bottom_ring + [ctr], "walls": list(range(n_h * m))}
        return np.array(pts, float), np.array(tris, int), regions
    raise ValueError(f"a4_bag: unknown style {p['style']!r}")


@register("a4_bag")
def build_a4_bag(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    _check_version("a4_bag")
    p = bag_params(params)
    pts, tris, regions = bag_points(p)
    o, q = _pose(ctx, params)
    pw = o + _rot(q, pts) + np.array([0, 0, float(p["radius"])])
    const = {"entity": name, "kind": params.get("kind", "bag"), "flex": name, "style": p["style"],
             "size": p["size"], "count": p["count"], "mass": float(p["mass"]), "regions": regions,
             "rest_points": pts.tolist(), "parts": []}
    # opt-in (B7-3, 2026-11-21): object_frame: true registers the bag as a scene object, its frame = the back panel's
    # centre vertex body (as a32_cloth does for a4_cloth), so the audit attributes every vertex body `<name>_<k>` (and
    # the flex's own edge equality) to this one object. Default off: the XML and the object list are unchanged.
    frames = {}
    if params.get("object_frame"):
        nx, ny = p["count"]
        frames = {name: f"{name}_{(nx // 2) * ny + ny // 2}"}
    return ObjectParts(name=name, worldbody=_flex_xml(name, pw, tris, p), entities={name: []},
                       constants={name: const}, hooks=[VertsHook(name)], object_frames=frames)
