"""Cloth (flex) measures for rubrics: pure numpy functions of logged flex vertices.

    from hoigenbench.taskkit import cloth as CL

Imports only numpy and hoigenbench.rubric (show_rubric copies it next to taskkit/rubric.py). No simulator, no skills: a
log from any engine that fills the convention below can be scored; tests/test_taskkit_cloth.py feeds synthetic vertex
arrays. Per-frame signals take ctx and are memoised (ctx.memo); single-frame measures take arrays.

Log convention:
  extra/<name>_verts   (T, V, 3) float32   world positions of every vertex of the flex <name>, at control rate
  constants["objects"][<name>] = {
      "kind": "cloth", "entity": <contact entity of the flex>, "flex": <name>,
      "topology": "grid" | "mesh",
      "grid": [nx, ny]              (grid: vertex k = ix * ny + iy, MuJoCo's flexcomp grid order, towel.py),
      "faces": [[i, j, k], ...]     (mesh: triangles; for a grid they are generated),
      "rest_size": [Lx, Ly] (m), "spacing": m, "mass": kg, "thickness": m,
      "landmarks": {"<name>": index | [indices]}   (corners, hem, cuff ring, collar, ...)}

Measures (all on one frame's vertex array V (V, 3) unless the name says "track"):
  faces_of(const)                         triangles of the flex
  raster_layers(V, F, ...)                per-cell count of cloth layers over a plane (fold layers, coverage)
  footprint(V, F)                         projected area on the table plane and the layer histogram
  rectangularity(cells)                   occupied area / area of its minimum bounding rectangle
  flat_spread(V, F, rest_area, z_top)     a single layer lying flat (laid out on the table)
  winding(points, V, F)                   generalized winding number of points w.r.t. an (open) surface
  coverage(V, F, region, plane)           fraction of a region (e.g. a window, a tub opening) covered by the cloth
  hang_over_bar(V, F, a, b, r)            draped over a bar / rung / hanger: sides, balance, clearance
  through_ring(V, F, c, n, r)             threaded through a ring: the sheet crosses the ring disc, both ends hang
  frac_inside_box / frac_inside_cyl       vertices inside an oriented box / cylinder (drum, drawer, bag)
  polyline_winding(P, a, d)               turns of a polyline (cord, strap) around an axis
  shape_rmsd(A, B)                        RMS vertex distance after the best rigid alignment (kept folded / unchanged)
  pinch(ctx, side, ent)                   thumb + index / middle on the cloth, opposed (cloth pinch predicate)
  gather(ctx, side, ent)                  thumb or palm + >= 2 long fingers, opposed (a handful); holds = either
  resting_frac(ctx, name, z, poly)        fraction of the cloth lying on a support (over its polygon, near its plane)
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

DEG = math.pi / 180

# ---- defaults (labelled; a task that keeps one lists it in its rubric.md threshold table) ---------------------------
CELL_M = 0.01                # chosen: raster cell for layer counts / coverage (finer than the 1.5-2 cm flex grid)
PINCH_GAP_M = 0.04           # chosen: thumb and finger contact points on the cloth within 4 cm (a pinch through 1-2
                             # layers of 3-6 mm terry, plus the 1.5-2 cm vertex spacing of the flex)
PINCH_OPPOSE_DEG = 90.0      # chosen (as taskkit OPPOSE_DEG): thumb and finger normals >= 90 deg apart
FLAT_DZ_M = 0.02             # chosen: "lying flat" = every vertex within 2 cm of the support plane (a few layers of
                             # 3.6-6.8 mm terry, Krasteva & Kandzhikova 2015 JTATM 9(3) Table 3, V, plus ripples)


# =====================================================================================================================
# access
# =====================================================================================================================
def cloth_const(ctx, name: str) -> dict:
    return ctx.C["objects"][name]


def verts(ctx, name: str) -> np.ndarray:
    """(T, V, 3) float64 world vertex positions of cloth `name` (log extra/<name>_verts)."""
    def build():
        a = ctx.log.arrays.get(f"extra/{name}_verts")
        if a is None:
            raise KeyError(f"log has no extra/{name}_verts (cloth vertex log)")
        return np.asarray(a, np.float64).reshape(ctx.T, -1, 3)
    return ctx.memo(("CL.verts", name), build)


def faces_of(const: dict) -> np.ndarray:
    """(F, 3) int triangles: explicit "faces", or generated for a grid (two per quad, k = ix * ny + iy)."""
    if const.get("faces") is not None:
        return np.asarray(const["faces"], np.int64).reshape(-1, 3)
    nx, ny = (int(v) for v in const["grid"])
    ix, iy = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    k00 = (ix * ny + iy).ravel()
    k10, k01, k11 = k00 + ny, k00 + 1, k00 + ny + 1
    return np.concatenate([np.stack([k00, k10, k11], 1), np.stack([k00, k11, k01], 1)])


def faces(ctx, name: str) -> np.ndarray:
    return ctx.memo(("CL.faces", name), lambda: faces_of(cloth_const(ctx, name)))


def landmark_idx(const: dict, key: str) -> np.ndarray:
    v = const["landmarks"][key]
    return np.atleast_1d(np.asarray(v, np.int64))


def landmark(ctx, name: str, key: str) -> np.ndarray:
    """(T, 3) mean position of a landmark's vertices (a corner, the hem, a cuff ring)."""
    return ctx.memo(("CL.lm", name, key),
                    lambda: verts(ctx, name)[:, landmark_idx(cloth_const(ctx, name), key)].mean(axis=1))


def rest_area(const: dict) -> float:
    lx, ly = const["rest_size"]
    return float(lx) * float(ly)


def sample_frames(ctx, step_s: float = 0.25, lo: int = 0, hi: int | None = None) -> np.ndarray:
    """Frames every step_s seconds in [lo, hi] (plus hi): expensive per-frame measures run on these only."""
    hi = ctx.T - 1 if hi is None else min(hi, ctx.T - 1)
    st = max(1, int(round(step_s * ctx.hz)))
    fr = np.arange(lo, hi + 1, st)
    return np.unique(np.append(fr, hi)) if len(fr) else np.array([hi])


# =====================================================================================================================
# rasterisation: layers over a plane
# =====================================================================================================================
def project(V: np.ndarray, plane) -> np.ndarray:
    """(N, 2) coordinates in a plane: plane = (u, w) two orthonormal 3-vectors (e.g. world x and y for the table,
    x and z for a window in the x-z plane); the origin is the world origin."""
    u, w = (np.asarray(a, np.float64) for a in plane)
    return np.stack([V @ u, V @ w], -1)


XY = (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
XZ = (np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))


def raster_layers(V: np.ndarray, F: np.ndarray, plane=XY, cell: float = CELL_M, extent=None):
    """Count, per raster cell of `plane`, the triangles whose projection contains the cell centre = the number of cloth
    layers stacked over that cell (a sheet covers each centre with exactly one of its triangles, so a towel folded in
    half reads 2 and in half then thirds 6). Vectorised over faces with a fixed stencil.

    Returns (layers (nu, nw) int, origin (2,), cell). extent = (umin, umax, wmin, wmax) or None (the cloth's bounds)."""
    P = project(V, plane)
    tri = P[F]                                                    # (F, 3, 2)
    if extent is None:
        lo = P.min(0) - cell
        hi = P.max(0) + cell
    else:
        lo = np.array([extent[0], extent[2]], np.float64)
        hi = np.array([extent[1], extent[3]], np.float64)
    nu = max(1, int(math.ceil((hi[0] - lo[0]) / cell)))
    nw = max(1, int(math.ceil((hi[1] - lo[1]) / cell)))
    tmin = tri.min(1)
    tmax = tri.max(1)
    i0 = np.floor((tmin - lo) / cell - 0.5).astype(np.int64)      # first cell whose centre may be inside
    span = np.ceil((tmax - tmin) / cell).astype(np.int64) + 2
    K = int(min(max(span.max(initial=1), 1), 64))
    off = np.arange(K)
    cu = i0[:, 0, None, None] + off[None, :, None]                # (F, K, 1)
    cw = i0[:, 1, None, None] + off[None, None, :]                # (F, 1, K)
    cu, cw = np.broadcast_arrays(cu, cw)                          # (F, K, K)
    px = lo[0] + (cu + 0.5) * cell
    py = lo[1] + (cw + 0.5) * cell
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    v0 = (b - a)[:, None, None, :]
    v1 = (c - a)[:, None, None, :]
    v2 = np.stack([px - a[:, 0, None, None], py - a[:, 1, None, None]], -1)
    d00 = (v0 * v0).sum(-1)
    d01 = (v0 * v1).sum(-1)
    d11 = (v1 * v1).sum(-1)
    d20 = (v2 * v0).sum(-1)
    d21 = (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01
    good = np.abs(den) > 1e-18
    den = np.where(good, den, 1.0)
    bv = (d11 * d20 - d01 * d21) / den
    bw = (d00 * d21 - d01 * d20) / den
    eps = 1e-9
    inside = good & (bv >= -eps) & (bw >= -eps) & (bv + bw <= 1 + eps)
    inside &= (cu >= 0) & (cu < nu) & (cw >= 0) & (cw < nw)
    lay = np.zeros((nu, nw), np.int64)
    np.add.at(lay, (cu[inside], cw[inside]), 1)
    return lay, lo, cell


def footprint(V: np.ndarray, F: np.ndarray, plane=XY, cell: float = CELL_M) -> dict:
    """Projected area of the cloth on a plane and its layer histogram: area (m^2), cells (N, 2) occupied cell centres,
    layers (N,) per occupied cell, median_layers, frac_layers {k: fraction of the footprint with exactly k}."""
    lay, lo, cell = raster_layers(V, F, plane, cell)
    occ = np.argwhere(lay > 0)
    n = lay[lay > 0]
    area = float(len(occ) * cell * cell)
    cells = lo + (occ + 0.5) * cell
    hist = {int(k): float((n == k).mean()) for k in np.unique(n)} if len(n) else {}
    return {"area": area, "cells": cells, "layers": n, "median_layers": float(np.median(n)) if len(n) else 0.0,
            "frac_layers": hist, "cell": cell}


def min_rect(cells: np.ndarray, cell: float = CELL_M, step_deg: float = 1.0) -> dict:
    """Minimum-area bounding rectangle of occupied cell centres (each cell padded by half a cell): area, sides,
    angle (deg, of the long side from the plane's u axis)."""
    if len(cells) == 0:
        return {"area": 0.0, "sides": (0.0, 0.0), "angle_deg": 0.0}
    best = None
    for a in np.arange(0.0, 90.0, step_deg):
        r = a * DEG
        u = np.array([math.cos(r), math.sin(r)])
        w = np.array([-math.sin(r), math.cos(r)])
        pu, pw = cells @ u, cells @ w
        su = pu.max() - pu.min() + cell
        sw = pw.max() - pw.min() + cell
        if best is None or su * sw < best[0]:
            best = (su * sw, su, sw, a)
    area, su, sw, a = best
    long_, short = (su, sw) if su >= sw else (sw, su)
    ang = a if su >= sw else a + 90.0
    return {"area": float(area), "sides": (float(long_), float(short)), "angle_deg": float(ang)}


def rectangularity(cells: np.ndarray, cell: float = CELL_M) -> float:
    """Occupied area / area of the minimum bounding rectangle (1 = a perfect rectangle; a crumpled heap ~0.6-0.8)."""
    r = min_rect(cells, cell)
    return float(len(cells) * cell * cell / r["area"]) if r["area"] > 0 else 0.0


def flat_spread(V: np.ndarray, F: np.ndarray, area0: float, z_top: float, dz: float = FLAT_DZ_M) -> dict:
    """Laid out flat on a support at height z_top: single-layer fraction of the footprint, footprint / rest area, and
    the height band of the vertices above the support."""
    fp = footprint(V, F)
    single = fp["frac_layers"].get(1, 0.0)
    zr = float(V[:, 2].max() - z_top)
    return {"area_ratio": fp["area"] / area0, "single_layer_frac": single, "z_above_m": zr,
            "flat": zr <= dz, "footprint": fp}


# =====================================================================================================================
# containment: generalized winding number (Jacobson, Kavan, Sorkine-Hornung 2013, ACM TOG 32(4):33)
# =====================================================================================================================
def winding(points: np.ndarray, V: np.ndarray, F: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Generalized winding number of each point w.r.t. the triangle surface (V, F): sum of the signed solid angles /
    4 pi (Van Oosterom & Strackee 1983, IEEE TBME 30:125). ~1 inside a closed surface, 0 outside, and graded for an
    open one (a pillowcase: ~1 deep inside, ~0.5 at the open end). The sign follows the face orientation, so
    callers use abs()."""
    points = np.atleast_2d(np.asarray(points, np.float64))
    A, Bv, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    out = np.zeros(len(points))
    for s in range(0, len(points), chunk):
        p = points[s:s + chunk, None, :]
        a, b, c = A[None] - p, Bv[None] - p, C[None] - p
        la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
        det = np.einsum("pfi,pfi->pf", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("pfi,pfi->pf", a, b) * lc + np.einsum("pfi,pfi->pf", b, c) * la \
            + np.einsum("pfi,pfi->pf", c, a) * lb
        out[s:s + chunk] = (2.0 * np.arctan2(det, den)).sum(-1) / (4 * math.pi)
    return out


# =====================================================================================================================
# coverage of a region
# =====================================================================================================================
def poly_mask(lo, shape, cell, poly) -> np.ndarray:
    """(nu, nw) bool: raster cell centres inside the polygon poly (N, 2) (even-odd rule)."""
    nu, nw = shape
    u = lo[0] + (np.arange(nu) + 0.5) * cell
    w = lo[1] + (np.arange(nw) + 0.5) * cell
    U, W = np.meshgrid(u, w, indexing="ij")
    poly = np.asarray(poly, np.float64)
    inside = np.zeros(U.shape, bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > W) != (yj > W)) & (U < (xj - xi) * (W - yi) / (yj - yi + 1e-300) + xi)
        inside ^= cond
        j = i
    return inside


def coverage(V: np.ndarray, F: np.ndarray, region, plane=XY, cell: float = CELL_M, depth=None) -> dict:
    """Fraction of a polygonal region (in plane coordinates) covered by >= 1 cloth layer. depth = (n, lo, hi): only
    triangles whose centroid lies lo <= centroid . n <= hi count (e.g. the curtain hanging in front of the window, not
    a panel bunched elsewhere)."""
    region = np.asarray(region, np.float64)
    if depth is not None:
        n, dlo, dhi = depth
        cen = V[F].mean(1) @ np.asarray(n, np.float64)
        F = F[(cen >= dlo) & (cen <= dhi)]
    ext = (region[:, 0].min(), region[:, 0].max(), region[:, 1].min(), region[:, 1].max())
    if len(F) == 0:
        return {"frac": 0.0, "covered_m2": 0.0, "region_m2": float(_poly_area(region))}
    lay, lo, cell = raster_layers(V, F, plane, cell, extent=ext)
    m = poly_mask(lo, lay.shape, cell, region)
    cov = (lay > 0) & m
    n_reg = int(m.sum())
    return {"frac": float(cov.sum() / n_reg) if n_reg else 0.0, "covered_m2": float(cov.sum() * cell * cell),
            "region_m2": float(n_reg * cell * cell)}


def points_in_poly(P2: np.ndarray, poly) -> np.ndarray:
    """(N,) bool: 2D points inside the polygon (even-odd rule)."""
    P2 = np.atleast_2d(np.asarray(P2, np.float64))
    poly = np.asarray(poly, np.float64)
    x, y = P2[:, 0], P2[:, 1]
    inside = np.zeros(len(P2), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        inside ^= ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-300) + xi)
        j = i
    return inside


def _poly_area(p) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


# =====================================================================================================================
# hanging: over a bar, through a ring
# =====================================================================================================================
def hang_over_bar(V: np.ndarray, a, b, r: float, mass_w: np.ndarray | None = None, top_band: float = 0.03) -> dict:
    """Cloth draped over a horizontal bar (rung, rod, hanger bar) from a to b with radius r.
    - on_bar: some vertices lie on top of the bar (within top_band above its axis, horizontally within r + 2 cm of
      it, and between its ends);
    - sides: vertices below the bar axis on each side of the vertical plane through the bar (mass fractions);
    - balance = min(side) / max(side) (1 = even; a towel with one end 2x longer reads 0.5);
    - drop: how far each side hangs below the bar (m), drop_ratio = min / max;
    - draped = on_bar and both sides hold >= 20 % of the mass (chosen) and nothing stands above the bar top band."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = b - a
    L = float(np.linalg.norm(d))
    d = d / L
    up = np.array([0.0, 0.0, 1.0])
    side_n = np.cross(d, up)
    side_n /= np.linalg.norm(side_n)
    rel = V - a
    s_along = rel @ d
    h = rel @ side_n
    z = rel @ up
    w = np.ones(len(V)) / len(V) if mass_w is None else mass_w / mass_w.sum()
    within = (s_along >= -0.01) & (s_along <= L + 0.01)
    on_bar = within & (np.abs(h) <= r + 0.02) & (z >= -r) & (z <= r + top_band)
    below = z < -r
    left = float(w[below & (h < 0)].sum())
    right = float(w[below & (h >= 0)].sum())
    above = float(w[z > r + top_band].sum())
    drop_l = float(-z[below & (h < 0)].min()) if (below & (h < 0)).any() else 0.0
    drop_r = float(-z[below & (h >= 0)].min()) if (below & (h >= 0)).any() else 0.0
    bal = min(left, right) / max(left, right) if max(left, right) > 0 else 0.0
    dr = min(drop_l, drop_r) / max(drop_l, drop_r) if max(drop_l, drop_r) > 0 else 0.0
    return {"on_bar": bool(on_bar.any()), "n_on_bar": int(on_bar.sum()), "side_mass": (left, right),
            "balance": float(bal), "drop": (drop_l, drop_r), "drop_ratio": float(dr), "above_frac": above,
            "draped": bool(on_bar.any() and min(left, right) >= 0.2 and above <= 0.02)}


def through_ring(V: np.ndarray, F: np.ndarray, c, n, r: float, out_margin: float = 0.02) -> dict:
    """Cloth threaded through a ring (centre c, axis n, inner radius r): the sheet crosses the ring's disc (an edge of
    the mesh crosses the ring plane inside r), with vertices hanging on both sides of the plane; balance of the two
    hanging ends by their lowest points (drop below the ring centre). A crossing counts as outside the ring only beyond
    r + out_margin (chosen 2 cm: the ring's rod and the cloth's thickness; a towel draped OVER the ring's top arc
    crosses the plane there, outside r, and is not threaded)."""
    c, n = np.asarray(c, np.float64), np.asarray(n, np.float64)
    n = n / np.linalg.norm(n)
    sd = (V - c) @ n
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.unique(np.sort(E, 1), axis=0)
    s0, s1 = sd[E[:, 0]], sd[E[:, 1]]
    cross = (s0 >= 0) != (s1 >= 0)
    t = s0[cross] / (s0[cross] - s1[cross])
    p = V[E[cross, 0]] + t[:, None] * (V[E[cross, 1]] - V[E[cross, 0]])
    rad = np.linalg.norm((p - c) - ((p - c) @ n)[:, None] * n, axis=-1)
    n_in = int((rad <= r).sum())
    n_out = int((rad > r + out_margin).sum())
    front, back = sd > 0, sd < 0
    z = V[:, 2] - c[2]
    drop_f = float(-z[front].min()) if front.any() else 0.0
    drop_b = float(-z[back].min()) if back.any() else 0.0
    return {"crosses_inside": n_in, "crosses_outside": n_out, "threaded": n_in > 0 and n_out == 0,
            "frac_front": float(front.mean()), "frac_back": float(back.mean()),
            "drop": (drop_f, drop_b), "drop_diff_m": abs(drop_f - drop_b)}


# =====================================================================================================================
# volumes, cords
# =====================================================================================================================
def frac_inside_box(V: np.ndarray, centre, R, half) -> float:
    """Fraction of vertices inside an oriented box (centre, rotation R (3, 3) with the box axes as columns, half sizes)."""
    loc = (V - np.asarray(centre, np.float64)) @ np.asarray(R, np.float64)
    return float((np.abs(loc) <= np.asarray(half, np.float64)).all(-1).mean())


def frac_inside_cyl(V: np.ndarray, base, axis, radius: float, length: float) -> float:
    """Fraction of vertices inside a cylinder from base along the unit axis for length, of radius."""
    axis = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    rel = V - np.asarray(base, np.float64)
    s = rel @ axis
    rad = np.linalg.norm(rel - s[:, None] * axis, axis=-1)
    return float(((s >= 0) & (s <= length) & (rad <= radius)).mean())


def polyline_winding(P: np.ndarray, a, d) -> float:
    """Signed turns of the polyline P (N, 3) around the axis through a along d (sum of the angle increments of the
    points' projections on the plane normal to d, / 2 pi). A cord wrapped 3 times around a handle reads ~3."""
    d = np.asarray(d, np.float64) / np.linalg.norm(d)
    rel = P - np.asarray(a, np.float64)
    q = rel - (rel @ d)[:, None] * d
    e1 = np.cross(d, [1.0, 0, 0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(d, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    ang = np.unwrap(np.arctan2(q @ e2, q @ e1))
    return float((ang[-1] - ang[0]) / (2 * math.pi))


def shape_rmsd(A: np.ndarray, B: np.ndarray) -> float:
    """RMS distance between two states of the same cloth (same vertex order) after the best rigid alignment (Kabsch;
    rotation + translation, no scaling): ~0 when the cloth was moved as a whole (a folded sweater carried still
    folded), large when it was unfolded or crumpled."""
    A = np.asarray(A, np.float64)
    B = np.asarray(B, np.float64)
    a, b = A - A.mean(0), B - B.mean(0)
    U, _, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    return float(np.sqrt(((a @ R - b) ** 2).sum(1).mean()))


# =====================================================================================================================
# hand-cloth predicates (contacts)
# =====================================================================================================================
def pinch(ctx, side: str, ent: str, fingers: Sequence[str] = ("index", "middle"), gap: float = PINCH_GAP_M,
          oppose_deg: float = PINCH_OPPOSE_DEG) -> np.ndarray:
    """(T,) cloth pinch by hand `side`: a thumb link and a link of one of `fingers` touch the cloth entity at > 0.5 N,
    their contact points within `gap`, and their contact normals (into the cloth) >= oppose_deg apart where both are
    logged. A palm press or a single finger dragging the cloth fails."""
    from hoigenbench.rubric.anatomy import SOMA
    H = SOMA.hand(side)

    def build():
        ct = ctx.ct
        th = H.phalanges("thumb")
        fl = [l for f in fingers for l in H.phalanges(f)]
        m_t = ct.c(th, ent)
        m_f = ct.c(fl, ent)
        both = m_t & m_f
        if not both.any():
            return both
        p_t = _mean_point(ctx, th, ent)
        p_f = _mean_point(ctx, fl, ent)
        close = np.linalg.norm(p_t - p_f, axis=-1) <= gap
        n_t = _mean_n(ctx, th, ent)
        n_f = _mean_n(ctx, fl, ent)
        cosang = (n_t * n_f).sum(-1)
        opp = np.where(np.isfinite(cosang), cosang <= math.cos(oppose_deg * DEG), True)
        return both & np.where(np.isfinite(close), close, False) & opp
    return ctx.memo(("CL.pinch", side, ent, tuple(fingers), gap, oppose_deg), build)


def gather(ctx, side: str, ent: str, oppose_deg: float = PINCH_OPPOSE_DEG) -> np.ndarray:
    """(T,) cloth held in a fist / gathered: the thumb or the palm and >= 2 long fingers touch the cloth AND the
    opposer's mean contact normal is >= oppose_deg from the fingers' mean normal where both are logged (forces from
    opposite sides: a handful). A flat open hand (palm and finger pads all pressing the same way) is not a gather."""
    from hoigenbench.rubric.anatomy import LONG_FINGERS, SOMA
    H = SOMA.hand(side)

    def build():
        ct = ctx.ct
        th = H.phalanges("thumb")
        t_on = ct.c(th, ent)
        p_on = ct.c(H.palm, ent)
        fl = [l for f in LONG_FINGERS for l in H.phalanges(f)]
        n = sum(ct.c(H.phalanges(f), ent).astype(int) for f in LONG_FINGERS)
        base = (t_on | p_on) & (n >= 2)
        if not base.any():
            return base
        n_f = _mean_n(ctx, fl, ent)
        n_t = _mean_n(ctx, th, ent)
        n_p = _mean_n(ctx, [H.palm], ent)
        n_o = np.where(t_on[:, None] & np.isfinite(n_t), n_t, n_p)
        cosang = (n_o * n_f).sum(-1)
        opp = np.where(np.isfinite(cosang), cosang <= math.cos(oppose_deg * DEG), False)
        return base & opp
    return ctx.memo(("CL.gather", side, ent, oppose_deg), build)


def holds(ctx, side: str, ent: str) -> np.ndarray:
    """(T,) the hand holds the cloth: a pinch or a gather."""
    return ctx.memo(("CL.holds", side, ent), lambda: pinch(ctx, side, ent) | gather(ctx, side, ent))


def _mean_point(ctx, links, ent) -> np.ndarray:
    pts = []
    for l in links:
        p = ctx.ct.point(l, ent) if l in ctx.ct.index else np.full((ctx.T, 3), np.nan)
        pts.append(p)
    P = np.stack(pts, 0)
    ok = np.isfinite(P[..., 0])                                   # (L, T)
    n = ok.sum(0)
    S = np.where(ok[..., None], P, 0.0).sum(0)
    out = np.full((ctx.T, 3), np.nan)
    out[n > 0] = S[n > 0] / n[n > 0, None]
    return out


def _mean_n(ctx, links, ent) -> np.ndarray:
    """(T, 3) force-weighted mean contact normal from the links into the cloth entity (NaN where none)."""
    ct = ctx.ct
    acc = np.zeros((ctx.T, 3))
    for l in links:
        if l not in ct.index:
            continue
        idx = ct.records(l, ent)
        if len(idx) == 0:
            continue
        n = ct.outward_normal(idx, l)
        w = np.maximum(ct.force_[idx], 1e-9)
        f = ct.frame[idx]
        for k in range(3):
            acc[:, k] += np.bincount(f, weights=w * n[:, k], minlength=ctx.T)[:ctx.T]
    nrm = np.linalg.norm(acc, axis=-1)
    out = np.full((ctx.T, 3), np.nan)
    g = nrm > 1e-9
    out[g] = acc[g] / nrm[g, None]
    return out


def lifted_frac(ctx, name: str, z_support: float, dz: float = 0.03) -> np.ndarray:
    """(T,) fraction of the cloth's vertices more than dz above the support plane."""
    return ctx.memo(("CL.lifted", name, z_support, dz), lambda: (verts(ctx, name)[:, :, 2] > z_support + dz).mean(1))


def resting_frac(ctx, name: str, z_support: float, poly, dz: float = 0.03) -> np.ndarray:
    """(T,) fraction of the cloth's vertices lying on a support: within dz above its plane AND over its polygon. Cloth
    hanging below the support's height beyond its edge (a towel held in front of the table) is not resting on it."""
    def build():
        Vt = verts(ctx, name)
        T_, N_ = Vt.shape[:2]
        near = (Vt[:, :, 2] < z_support + dz) & (Vt[:, :, 2] > z_support - 0.01)
        inside = points_in_poly(Vt[:, :, :2].reshape(-1, 2), poly).reshape(T_, N_)
        return (near & inside).mean(1)
    key = tuple(np.round(np.asarray(poly, np.float64), 4).ravel().tolist())
    return ctx.memo(("CL.resting", name, float(z_support), dz, key), build)


def speed_max(ctx, name: str) -> np.ndarray:
    """(T,) maximum vertex speed (m/s): the cloth has settled when it is low."""
    def build():
        V = verts(ctx, name)
        v = np.zeros(ctx.T)
        if ctx.T > 1:
            v[1:] = np.linalg.norm(np.diff(V, axis=0), axis=-1).max(1) * ctx.hz
            v[0] = v[1]
        return v
    return ctx.memo(("CL.vmax", name), build)


def settled(ctx, name: str, v_max: float = 0.02, hold_s: float = 0.5) -> np.ndarray:
    """(T,) the cloth has been still (every vertex < v_max, chosen 2 cm/s) for the last hold_s seconds."""
    def build():
        m = speed_max(ctx, name) < v_max
        n = max(1, int(round(hold_s * ctx.hz)))
        c = np.convolve(m.astype(int), np.ones(n, int))[:ctx.T]
        return c >= n
    return ctx.memo(("CL.settled", name, v_max, hold_s), build)
