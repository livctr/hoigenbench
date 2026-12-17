"""hoigenbench/taskkit/cloth.py: one test per measure, on synthetic vertex arrays and tiny synthetic logs.
Geometry helpers (flat grid, fold about a crease) and the log builder come from
hoigenbench/taskkit/cloth_fakes.py."""
from __future__ import annotations

import math

import numpy as np
import pytest

from hoigenbench.rubric.engine import Context
from hoigenbench.taskkit import cloth as CL



from hoigenbench.taskkit import cloth_fakes as CF
LX, LY = 0.46, 0.28


def _grid(nx=31, ny=19, lx=LX, ly=LY):
    return CF.grid_flat(nx, ny, lx, ly, [0, 0.17], 0.742), CL.faces_of({"grid": [nx, ny]})


def _tube(n_t=24, n_z=21, length=4.0, r=1.0):
    th = np.linspace(0, 2 * np.pi, n_t + 1)[:-1]
    zz = np.linspace(0, length, n_z)
    V = np.array([[r * math.cos(a), r * math.sin(a), z] for a in th for z in zz])
    F = []
    for i in range(n_t):
        for j in range(n_z - 1):
            a, b = i * n_z + j, ((i + 1) % n_t) * n_z + j
            F += [[a, b, b + 1], [a, b + 1, a + 1]]
    return V, np.array(F)


def _draped():
    Vh = CF.grid_flat(21, 41, 0.3, 0.8, [0, 0, 0], 0)
    y = Vh[:, 1]
    V = np.stack([Vh[:, 0], np.where(np.abs(y) < 0.01, y, np.sign(y) * 0.012),
                  np.where(np.abs(y) < 0.012, 1.012, 1.0 - (np.abs(y) - 0.012))], -1)
    return V, CL.faces_of({"grid": [21, 41]})


# ---- topology and rasterisation --------------------------------------------------------------------------------------
def test_faces_of_grid_and_mesh():
    F = CL.faces_of({"grid": [3, 4]})
    assert F.shape == (2 * 2 * 3, 3) and F.max() == 11 and F.min() == 0
    assert CL.faces_of({"faces": [[0, 1, 2]], "grid": [9, 9]}).tolist() == [[0, 1, 2]]


def test_raster_layers_counts_sheets():
    V, F = _grid()
    lay, lo, cell = CL.raster_layers(V, F)
    assert set(np.unique(lay)) == {0, 1} and (lay == 1).sum() * cell * cell == pytest.approx(LX * LY, rel=0.02)
    V2 = np.concatenate([V, V + [0, 0, 0.004]])                     # two stacked sheets
    F2 = np.concatenate([F, F + len(V)])
    lay2, _, _ = CL.raster_layers(V2, F2)
    assert lay2.max() == 2


def test_footprint_flat_half_sixth():
    V, F = _grid()
    fp = CL.footprint(V, F)
    assert fp["area"] == pytest.approx(LX * LY, rel=0.02) and fp["frac_layers"] == {1: 1.0}
    V1 = CF.fold(V, [0, 0.17, 0], [1, 0, 0], math.pi, +1)
    fp1 = CL.footprint(V1, F)
    assert fp1["area"] / (LX * LY) == pytest.approx(0.5, abs=0.02) and fp1["median_layers"] == 2
    V3 = CF.fold(CF.fold(V1, [LX / 6, 0.17, 0], [0, 1, 0], math.pi, -1), [-LX / 6, 0.17, 0], [0, 1, 0], math.pi, +1)
    fp3 = CL.footprint(V3, F)
    assert fp3["area"] / (LX * LY) == pytest.approx(1 / 6, abs=0.01) and fp3["median_layers"] == 6


def test_min_rect_and_rectangularity():
    V, F = _grid()
    fp = CL.footprint(V, F)
    r = CL.min_rect(fp["cells"])
    assert r["sides"][0] == pytest.approx(LX, abs=0.015) and r["sides"][1] == pytest.approx(LY, abs=0.015)
    assert CL.rectangularity(fp["cells"]) > 0.95
    Vr = CF.grid_flat(31, 19, LX, LY, [0, 0.17], 0.742, yaw_deg=30)        # rotated: same sides
    rr = CL.min_rect(CL.footprint(Vr, F)["cells"])
    assert rr["sides"][0] == pytest.approx(LX, abs=0.02)
    rng = np.random.default_rng(0)
    heap = V * [0.4, 0.4, 1] + rng.normal(0, 0.03, V.shape) * [1, 1, 0.3]
    assert CL.rectangularity(CL.footprint(heap, F)["cells"]) < 0.8


def test_flat_spread():
    V, F = _grid()
    f = CL.flat_spread(V, F, LX * LY, 0.74)
    assert f["flat"] and f["single_layer_frac"] == 1.0 and f["area_ratio"] == pytest.approx(1.0, abs=0.03)
    Vb = V.copy()
    Vb[:, 2] += 0.05 * np.sin(Vb[:, 0] * 20) ** 2                    # big wrinkles
    assert not CL.flat_spread(Vb, F, LX * LY, 0.74)["flat"]


# ---- containment, coverage ---------------------------------------------------------------------------------------
def test_winding_open_tube():
    V, F = _tube()
    w = np.abs(CL.winding([[0, 0, 2.0], [0, 0, 0.0], [3, 0, 2.0]], V, F))
    assert w[0] > 0.85 and 0.3 < w[1] < 0.6 and w[2] < 0.05


def test_points_in_poly_and_poly_mask():
    sq = [[0, 0], [1, 0], [1, 1], [0, 1]]
    assert CL.points_in_poly([[0.5, 0.5], [1.5, 0.5]], sq).tolist() == [True, False]
    m = CL.poly_mask(np.array([0.0, 0.0]), (10, 10), 0.1, [[0, 0], [0.5, 0], [0.5, 1], [0, 1]])
    assert m.sum() == 50


def test_coverage_region_and_depth():
    V, F = _draped()
    cov = CL.coverage(V, F, [[-0.1, 0.5], [0.1, 0.5], [0.1, 0.9], [-0.1, 0.9]], plane=CL.XZ)
    assert 0.6 < cov["frac"] < 0.8                                     # the cloth hangs down to z = 0.6
    none = CL.coverage(V, F, [[-0.1, 0.5], [0.1, 0.5], [0.1, 0.9], [-0.1, 0.9]], plane=CL.XZ,
                       depth=(np.array([0, 1.0, 0]), 0.5, 1.0))        # only triangles far in front: none
    assert none["frac"] == 0.0


# ---- hanging -----------------------------------------------------------------------------------------------------
def test_hang_over_bar():
    V, _ = _draped()
    h = CL.hang_over_bar(V, [-0.4, 0, 1.0], [0.4, 0, 1.0], 0.006)
    assert h["draped"] and h["balance"] == pytest.approx(1.0) and h["drop_ratio"] == pytest.approx(1.0)
    one_side = V.copy()
    one_side[:, 1] = np.abs(one_side[:, 1])                            # everything on one side: not draped
    assert not CL.hang_over_bar(one_side, [-0.4, 0, 1.0], [0.4, 0, 1.0], 0.006)["draped"]


def test_through_ring():
    V, F = _draped()
    assert not CL.through_ring(V, F, [0, 0, 1.0], [0, 1, 0], 0.07)["threaded"]       # 30 cm wide: beside the ring
    Vb = V.copy()
    Vb[:, 0] *= np.where(np.abs(V[:, 2] - 1.0) < 0.1, 0.25, 1.0)                     # bunched through it
    r = CL.through_ring(Vb, F, [0, 0, 1.0], [0, 1, 0], 0.07)
    assert r["threaded"] and r["drop_diff_m"] == pytest.approx(0.0, abs=1e-6)
    over = Vb.copy()
    over[:, 2] += 0.07 + 0.015                                         # hung over the ring's top arc
    assert not CL.through_ring(over, F, [0, 0, 1.0], [0, 1, 0], 0.07)["threaded"]


# ---- volumes, cords ----------------------------------------------------------------------------------------------
def test_frac_inside_box_and_cyl():
    P = np.array([[0, 0, 0], [0.05, 0, 0], [0.2, 0, 0], [0, 0, 0.3]])
    assert CL.frac_inside_box(P, [0, 0, 0], np.eye(3), [0.1, 0.1, 0.1]) == 0.5
    assert CL.frac_inside_cyl(P, [0, 0, -0.1], [0, 0, 1], 0.1, 0.2) == 0.5


def test_polyline_winding():
    P = np.array([[math.cos(a), math.sin(a), a * 0.01] for a in np.linspace(0, 6 * np.pi, 200)])
    assert CL.polyline_winding(P, [0, 0, 0], [0, 0, 1]) == pytest.approx(3.0, abs=0.01)
    assert CL.polyline_winding(P, [5, 0, 0], [0, 0, 1]) == pytest.approx(0.0, abs=0.05)


# ---- log-based signals (tiny synthetic logs) -------------------------------------------------------------------------
def _log(pinch=True, gather=False, palm=False, flat_hand=False):
    C = {"table": {"entity": "table", "z_top": 0.74, "polygon": [[-0.6, 0], [0.6, 0], [0.6, 0.8], [-0.6, 0.8]]},
         "objects": {"c": {"kind": "cloth", "entity": "c", "grid": [11, 6], "rest_size": [0.2, 0.1], "mass": 0.02,
                           "landmarks": {"corner": 0, "edge": [0, 1, 2]}}}}
    fl = CF.ClothLog(4.0, C, "seated", entities=["c", "table"], supports={"table": 0.74})
    V0 = CF.grid_flat(11, 6, 0.2, 0.1, [0, 0.2], 0.742)
    V1 = V0 + [0, 0, 0.2]
    fl.cloth_keys("c", [(0, V0), (1.0, V0), (2.0, V1), (4.0, V1)])
    if pinch:
        fl.pinch("R", "c", 1.0, 3.0, vertex=0)
    if gather:
        fl.gather("L", "c", 1.0, 3.0, vertex=10)
    if palm:
        fl.contact("RightHand", "c", fl.fr(1.0, 3.0), fl.vertex("c", 0)[fl.fr(1.0, 3.0)], [0, 0, -1.0], 3.0)
    if flat_hand:                                   # palm + three finger pads all pressing down: not a handful
        fr = fl.fr(1.0, 3.0)
        for link in ("LeftHand", "LeftHandIndex3", "LeftHandMiddle3", "LeftHandRing3"):
            fl.contact(link, "c", fr, fl.vertex("c", 10)[fr], [0, 0, -1.0], 2.0)
    return Context(fl.build())


def test_verts_landmark_sample_frames():
    ctx = _log()
    assert CL.verts(ctx, "c").shape == (ctx.T, 66, 3)
    assert CL.landmark(ctx, "c", "edge").shape == (ctx.T, 3)
    fr = CL.sample_frames(ctx, 0.5)
    assert fr[0] == 0 and fr[-1] == ctx.T - 1 and np.all(np.diff(fr) > 0)


def test_pinch_gather_holds():
    ctx = _log(pinch=True, gather=True)
    p = CL.pinch(ctx, "R", "c")
    assert p[int(1.5 * ctx.hz)] and not p[int(3.5 * ctx.hz)]
    assert CL.gather(ctx, "L", "c")[int(2 * ctx.hz)] and CL.holds(ctx, "L", "c")[int(2 * ctx.hz)]
    palm = _log(pinch=False, palm=True)
    assert not CL.holds(palm, "R", "c").any()                          # a palm press is not a hold
    flat = _log(pinch=False, flat_hand=True)
    assert not CL.gather(flat, "L", "c").any()                         # a flat open hand is not a handful


def test_lifted_frac_settled_speed():
    ctx = _log()
    lf = CL.lifted_frac(ctx, "c", 0.74)
    assert lf[0] == 0.0 and lf[-1] == 1.0
    st = CL.settled(ctx, "c")
    assert st[int(0.9 * ctx.hz)] and not st[int(1.5 * ctx.hz)] and st[-1]
    assert CL.speed_max(ctx, "c")[int(1.5 * ctx.hz)] > 0.05


def test_shape_rmsd():
    V, F = _grid()
    V1 = CF.fold(V, [0, 0.17, 0], [1, 0, 0], math.pi, +1)
    a = np.radians(40)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    moved = V1 @ R.T + [0.3, -0.1, 0.2]
    assert CL.shape_rmsd(V1, moved) < 1e-9                       # carried as a whole: unchanged
    assert CL.shape_rmsd(V1, V) > 0.05                           # unfolded: changed


def test_resting_frac():
    ctx = _log()
    poly = [[-0.6, 0], [0.6, 0], [0.6, 0.8], [-0.6, 0.8]]
    r = CL.resting_frac(ctx, "c", 0.74, poly)
    assert r[0] == 1.0 and r[-1] == 0.0                        # flat on the table, then lifted 20 cm
    off = CL.resting_frac(ctx, "c", 0.74, [[2, 2], [3, 2], [3, 3], [2, 3]])
    assert off[0] == 0.0                                       # not over that support's polygon
