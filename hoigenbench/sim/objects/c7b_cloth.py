"""`c7b_cloth`: the `a4_cloth` panel (grid + optional hanging loop, the SAME vertex order) with an opt-in graded
refine zone where a hand pinches it. 2026-11-21. a4_flex.py, cloth_graded.py and a32_cloth.py are
not edited: this module calls their pure functions and hooks.

Why (a cloth-pinch rig): two facing pad faces (r 8 mm) hold a cloth
when the grip zone's cells are ~1.5 cm (about one pad face): the faces then clamp triangle interiors. On a5 cm grid
(the hang_coat coat) the face sinks into one large triangle, the contact normals turn into the cloth plane and the two
pads fight through it (240-1240 N "wedge", tasks/hang_coat/source/feasibility.md). a4_cloth is a
uniform grid, so this builder grades it: fine only near `refine`, the coarse grid elsewhere.

**Mesh.** cloth_graded.graded_mesh (DF's 2:1-balanced quadtree, transition cells fanned from their centre) over the
panel in the material frame (x across, s along: a4_cloth's), with root cells = the a4 grid cells, so every a4 grid node
is a mesh vertex. Vertex order (the rubric reads a4's indices): the nx x ny grid nodes first, k = ix * ny + iy (as
a4_cloth), then the loop's inner and outer arches (a4_flex.loop_points, unchanged), then the refine zone's extra
vertices. regions / count / edge_length / rest_points are a4_cloth's (regions name grid and loop vertices only).
`interp_matrix(params)` gives each extra vertex's bilinear weights on its coarse cell's four grid nodes, so that a
scripted grid shape (fakes) can be completed: V_extra = W @ V_grid.

**Physics.** A raw `<flex>` with one body per vertex (3 slide joints), as cloth_graded (a flexcomp gives every vertex
the same mass, which would make a refined zone several times denser than the rest). Vertex mass = areal density x its
lumped area (1/3 of the incident triangles), the panel's density = (mass - loop mass) / panel area; the loop's vertices
each get `loop_vertex_mass` (default: a4_cloth's uniform value mass / (nx ny + 2n), the loop that the hook rigs
validated; light vertices make a contact soft in proportion). Inertia box of side sqrt(lumped area) (cloth_graded's
fluid-drag convention). Edges inextensible (`<equality><flex>`), contact and edge impedance, bits, priority and
friction exactly a4_cloth's (a4_flex.EDGE / CONTACT). Vertex damping gamma (1/s, default 1.0) through a32_cloth's
VertexDampingHook. Logged frame `<name>` = the vertex body at the grid centre (a32_cloth's
convention: the audit groups the vertex bodies as one object). The bodies are compiled at the rest shape (a4_cloth's
convention: edge rest lengths from the isometric rest shape).

Params: every a4_cloth key (size, count, mass, radius, friction, shape, bar, drape, folds, loop, selfcollide, rgba,
yaw_deg, kind), plus
  refine            [] (default: the plain a4 grid) ; items {"point": [x, s]} (material frame: x from the centre
                    across, s from the y0 edge along, m) | {"corner": c00|c10|c01|c11} | {"hem": y0|y1|x0|x1}
  fine              0.0125 (the finest cell: root / 2^L, L = round(log2(root / fine)); a 5 cm grid gives 1.25 cm)
  refine_radius     0.03 (fine within this distance of a refine item; chosen: one pad face plus a cell)
  refine_grade      0.03 (the size grows back to the root cell over this distance; chosen)
  loop_vertex_mass  None (= mass / (nx ny + 2n), a4_cloth's)
  gamma             1.0 (1/s)
  require_air       True (the scene must declare standard air: cloth_graded's ClothHook)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import a4_flex as AF
from .a32_cloth import GAMMA_DEFAULT, VertexDampingHook
from .base import BuildContext, ObjectParts, register
from .cloth_graded import ClothHook, graded_mesh

EXTRA = {"refine": [], "fine": 0.0125, "refine_radius": 0.03, "refine_grade": 0.03, "loop_vertex_mass": None,
         "gamma": GAMMA_DEFAULT, "require_air": True}


def split_params(params: dict | None) -> tuple[dict, dict]:
    """(a4_cloth params with defaults, this builder's extra params with defaults)."""
    p = dict(params or {})
    ex = {k: p.pop(k, v) for k, v in EXTRA.items()}
    return AF.cloth_params(p), ex


def _refine_items(refine, Ly: float) -> list[dict]:
    """Material (x, s) refine items -> graded_mesh's centred (u, v) frame (v = s - Ly / 2)."""
    out = []
    for it in refine or []:
        it = dict(it)
        if "point" in it:
            x, s = (float(v) for v in it["point"][:2])
            it["point"] = [x, s - Ly / 2]
        out.append(it)
    return out


def mesh(p: dict, ex: dict) -> dict:
    """The graded panel in a4 order. Returns X (N, 2) material coords of grid + extra vertices (loop rows excluded:
    NaN), F (M, 3) triangles in the final vertex order (panel then loop strip), n_grid, n_loop, n_extra, loop_pts
    (2n, 3) object-frame loop points, cell (n_extra,) coarse cell index (ix, iy) of each extra vertex."""
    (Lx, Ly), (nx, ny) = p["size"], p["count"]
    hx, hy = Lx / (nx - 1), Ly / (ny - 1)
    G = graded_mesh(Lx, Ly, hx, float(ex["fine"]) if ex["refine"] else hx, _refine_items(ex["refine"], Ly),
                    float(ex["refine_radius"]), float(ex["refine_grade"]))
    if (G["nx0"], G["ny0"]) != (nx - 1, ny - 1):
        raise ValueError(f"c7b_cloth: the grid cells must be square-ish ({Lx / (nx - 1):.4g} x {Ly / (ny - 1):.4g} m): "
                         f"graded_mesh made {G['nx0']} x {G['ny0']} root cells for count {nx} x {ny}")
    P = G["P"]
    x, s = P[:, 0], P[:, 1] + Ly / 2
    fi, fj = (x + Lx / 2) / hx, s / hy
    ix, iy = np.rint(fi).astype(int), np.rint(fj).astype(int)
    is_grid = (np.abs(fi - ix) < 1e-6) & (np.abs(fj - iy) < 1e-6)
    n_grid = nx * ny
    if int(is_grid.sum()) != n_grid:
        raise RuntimeError(f"c7b_cloth: {int(is_grid.sum())} grid nodes in the graded mesh, expected {n_grid} (bug)")
    n_loop = 2 * int(p["loop"].get("n", 5)) if p.get("loop") else 0
    new = np.empty(len(P), int)
    new[is_grid] = ix[is_grid] * ny + iy[is_grid]
    extra = np.flatnonzero(~is_grid)
    new[extra] = n_grid + n_loop + np.arange(len(extra))
    F = new[G["F"]]
    N = n_grid + n_loop + len(extra)
    X = np.full((N, 2), np.nan)
    X[new] = np.c_[x, s]
    loop_pts = np.zeros((0, 3))
    if n_loop:
        loop_pts, lt = AF.loop_points(p)                 # its triangles index grid nodes and nx*ny + j: unchanged
        F = np.vstack([F, lt])
    ce = np.c_[np.clip(np.floor(fi[extra] + 1e-9), 0, nx - 2), np.clip(np.floor(fj[extra] + 1e-9), 0, ny - 2)]
    return {"X": X, "F": F.astype(int), "n_grid": n_grid, "n_loop": n_loop, "n_extra": len(extra), "N": N,
            "loop_pts": loop_pts, "cell": ce.astype(int), "levels": int(G["levels"])}


def rest_points(p: dict, M: dict) -> np.ndarray:
    """(N, 3) rest shape in the object frame (a4_cloth's mapping for the panel, its loop points for the loop)."""
    X = M["X"]
    V = np.zeros((M["N"], 3))
    pan = np.r_[np.arange(M["n_grid"]), M["n_grid"] + M["n_loop"] + np.arange(M["n_extra"])]
    V[pan] = AF._map(p, X[pan, 0], X[pan, 1])
    if M["n_loop"]:
        V[M["n_grid"]:M["n_grid"] + M["n_loop"]] = M["loop_pts"]
    if p.get("shape") == "folds":
        for f in p.get("folds") or []:
            V = AF.fold(V, f["p"], f["d"], float(f["angle_deg"]), float(p.get("fold_lift", 0.004)))
        V[:, 2] -= V[:, 2].min()
    return V


def interp_matrix(params: dict | None) -> np.ndarray:
    """(n_extra, nx * ny) bilinear weights of each extra (refine) vertex on its coarse cell's four grid nodes, in
    material coordinates: a scripted shape of the grid V_grid (nx * ny, 3) completes as W @ V_grid (geometry only)."""
    p, ex = split_params(params)
    M = mesh(p, ex)
    (Lx, Ly), (nx, ny) = p["size"], p["count"]
    hx, hy = Lx / (nx - 1), Ly / (ny - 1)
    W = np.zeros((M["n_extra"], nx * ny))
    X = M["X"][M["n_grid"] + M["n_loop"]:]
    for r, ((i, j), (x, s)) in enumerate(zip(M["cell"], X)):
        a, b = (x + Lx / 2) / hx - i, s / hy - j
        for di, dj, w in ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)):
            W[r, (i + di) * ny + (j + dj)] += w
    return W


def vertex_masses(p: dict, ex: dict, M: dict) -> tuple[np.ndarray, np.ndarray, float]:
    (Lx, Ly), (nx, ny) = p["size"], p["count"]
    X = M["X"]
    Fp = M["F"][:len(M["F"]) - M["n_loop"]]          # the panel's triangles (loop_points adds 2n = n_loop strip ones)
    area = np.zeros(M["N"])
    e1, e2 = X[Fp[:, 1]] - X[Fp[:, 0]], X[Fp[:, 2]] - X[Fp[:, 0]]
    ta = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    for c in range(3):
        np.add.at(area, Fp[:, c], ta / 3.0)
    n_loop = M["n_loop"]
    mass = float(p["mass"])
    m_loop = (mass / (nx * ny + n_loop) if ex["loop_vertex_mass"] is None else float(ex["loop_vertex_mass"])) \
        if n_loop else 0.0
    sigma = (mass - n_loop * m_loop) / (Lx * Ly)
    m = sigma * area
    if n_loop:
        m[M["n_grid"]:M["n_grid"] + n_loop] = m_loop
    if (m <= 0).any():
        raise RuntimeError("c7b_cloth: a vertex without area (bug)")
    return m, area, sigma


@register("c7b_cloth")
def build_c7b_cloth(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    AF._check_version("c7b_cloth")
    p, ex = split_params(params)
    M = mesh(p, ex)
    pts = rest_points(p, M)
    o, q = AF._pose(ctx, params or {})
    pw = o + AF._rot(q, pts)
    vm, area, sigma = vertex_masses(p, ex, M)
    side = np.sqrt(np.maximum(area, 1e-6))
    if M["n_loop"]:                                    # loop vertices: the tape's own lumped area for the drag box
        side[M["n_grid"]:M["n_grid"] + M["n_loop"]] = 0.01
    f = AF._f
    bodies = []
    for k in range(M["N"]):
        I = float(vm[k]) * float(side[k]) ** 2 / 6.0
        bodies.append(f'<body name="{name}_{k}" pos="{f(*pw[k])}"><inertial pos="0 0 0" mass="{vm[k]:.7g}" '
                      f'diaginertia="{I:.7g} {I:.7g} {I:.7g}"/>'
                      f'<joint name="{name}_{k}_x" type="slide" axis="1 0 0"/>'
                      f'<joint name="{name}_{k}_y" type="slide" axis="0 1 0"/>'
                      f'<joint name="{name}_{k}_z" type="slide" axis="0 0 1"/></body>')
    flex = (f'<flex name="{name}" dim="2" radius="{f(p["radius"])}" rgba="{f(*p["rgba"])}" '
            f'body="{" ".join(f"{name}_{k}" for k in range(M["N"]))}" '
            f'element="{" ".join(str(int(v)) for v in M["F"].ravel())}">'
            f'<contact {AF.CONTACT} friction="{f(p["friction"], 0.005, 0.0001)}" selfcollide="{p["selfcollide"]}"/>'
            f'</flex>')
    edge = AF.EDGE.replace('equality="true" ', "")
    equality = f'<flex name="{name}_edges" flex="{name}" {edge}/>'
    regions = AF.cloth_regions(p)
    nx, ny = p["count"]
    const: dict[str, Any] = {
        "entity": name, "kind": params.get("kind", "cloth"), "flex": name, "shape": p["shape"], "size": p["size"],
        "count": p["count"], "mass": float(vm.sum()), "regions": regions, "rest_points": pts.tolist(),
        "edge_length": [p["size"][0] / (nx - 1), p["size"][1] / (ny - 1)],
        "vertex_order": "k = ix * ny + iy (x across, y along); loop vertices after the grid; refine vertices last",
        "parts": [], "builder": "c7b_cloth", "base_builder": "a4_cloth (graded)", "n_vert": int(M["N"]),
        "faces": M["F"].tolist(), "n_grid": M["n_grid"], "n_loop": M["n_loop"], "n_extra": M["n_extra"],
        "refine": [dict(r) for r in ex["refine"]], "fine_spacing": p["size"][0] / (nx - 1) / 2 ** M["levels"],
        "refine_radius": float(ex["refine_radius"]), "refine_grade": float(ex["refine_grade"]),
        "areal_density": sigma, "vertex_mass": [round(float(v), 9) for v in vm],
        "material_xy": [[None, None] if not np.isfinite(r[0]) else [round(float(r[0]), 6), round(float(r[1]), 6)]
                        for r in M["X"]],
        "a32": {"gamma": float(ex["gamma"]), "cloth_contact": False, "contype": 16, "conaffinity": 1,
                "damping_rule": "dof_damping = gamma * vertex body mass on the cloth's own slide dofs (set at bind)",
                "source": "cloth parameter screen (gamma: chosen)"}}
    centre = int(regions["centre"][0])
    hooks = [ClothHook(name, bool(ex["require_air"]), True)]
    if float(ex["gamma"]) > 0:
        hooks.append(VertexDampingHook(name, float(ex["gamma"])))
    return ObjectParts(name=name, worldbody="".join(bodies), equality=equality, deformable=flex,
                       entities={name: [f"{name}_{k}" for k in range(M["N"])]},
                       object_frames={name: f"{name}_{centre}"}, constants={name: const}, hooks=hooks)
