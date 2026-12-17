"""cloth_graded builder: the graded mesh (pure numpy, any MuJoCo), the version guard (MuJoCo 3.14
refuses to build it), and on MuJoCo >= 4.0 a standalone scene (table + air + the cloth, no body): rest, masses, the
audit classification, the air check, the hang_over start keeping flat rest lengths, and the elastic variant's solver
requirement. Fast (< ~20 s)."""
import math

import mujoco
import numpy as np
import pytest

from hoigenbench.sim.objects import cloth_graded as CG
from hoigenbench.sim.objects.base import BuildContext

MJ = tuple(int(x) for x in mujoco.__version__.split(".")[:2])
needs_4 = pytest.mark.skipif(MJ < (4, 0), reason="cloth needs MuJoCo >= 4.0 (falls through the table before 3.16)")
AIR = ' density="1.204" viscosity="1.81e-5"'


def _edges(F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def test_graded_mesh_geometry():
    M = CG.graded_mesh(0.30, 0.30, 0.03, 0.0075, [{"corner": "c10"}], 0.08, 0.05)
    P, F = M["P"], M["F"]
    assert M["levels"] == 2
    assert np.all(M["tri_area"] > 0) and M["tri_area"].sum() == pytest.approx(0.09, rel=1e-9)
    assert M["area"].sum() == pytest.approx(0.09, rel=1e-9)
    E = _edges(F)
    L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    assert L.min() == pytest.approx(0.0075, rel=1e-6) and L.max() <= 0.03 * math.sqrt(2) + 1e-9
    # fine near the corner (+x, -y), coarse far from it
    near = np.linalg.norm(P[E[:, 0]] - [0.15, -0.15], axis=1) < 0.05
    far = np.linalg.norm(P[E[:, 0]] - [0.15, -0.15], axis=1) > 0.25
    assert L[near].max() <= 0.0075 * math.sqrt(2) + 1e-9 and L[far].min() >= 0.03 - 1e-9
    # every boundary edge lies on the rectangle's outline (a closed, hole-free sheet)
    cnt = {}
    for t in F:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            k = (min(a, b), max(a, b))
            cnt[k] = cnt.get(k, 0) + 1
    bnd = np.array([k for k, c in cnt.items() if c == 1])
    on = (np.isclose(np.abs(P[bnd][:, :, 0]), 0.15) | np.isclose(np.abs(P[bnd][:, :, 1]), 0.15)).all()
    assert on and max(cnt.values()) == 2
    # far fewer vertices than a uniform grid at the fine spacing (41 x 41 = 1681)
    assert len(P) < 400
    M2 = CG.graded_mesh(0.30, 0.30, 0.03, 0.0075, [{"corner": "c10"}], 0.08, 0.05)
    assert np.array_equal(M2["P"], P) and np.array_equal(M2["F"], F)          # deterministic


def test_uniform_and_other_regions():
    U = CG.graded_mesh(0.30, 0.30, 0.015, 0.015, [])
    assert len(U["P"]) == 21 * 21 and U["levels"] == 0
    H = CG.graded_mesh(0.40, 0.66, 0.03, 0.0075, [{"hem": "y0"}], 0.03, 0.03)
    P = H["P"]
    E = _edges(H["F"])
    L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    hem = np.abs(P[E[:, 0], 1] + 0.33) < 1e-9
    assert L[hem & (np.abs(P[E[:, 1], 1] + 0.33) < 1e-9)].max() <= 0.0075 * 1.05     # hc / 4 = 0.40 / 13 / 4
    with pytest.raises(ValueError):
        CG.graded_mesh(0.3, 0.3, 0.03, 0.0075, [{"edge": 1}])


@pytest.mark.skipif(MJ >= (4, 0), reason="checks the guard on MuJoCo < 4.0")
def test_refuses_old_mujoco():
    with pytest.raises(RuntimeError, match="MuJoCo >= 4.0"):
        CG.build_cloth_graded("towel", {}, BuildContext(table_top_z=0.74, pos=np.zeros(3)))


def _sim(params, option_extra=AIR, integrator=None):
    from hoigenbench.sim.objects._standalone import OPTION, TABLE_Z, Standalone, build_parts
    (p,) = build_parts([("cloth_graded", "towel", params, [0.0, 0.2, TABLE_Z], None)])
    opt = OPTION + ' tolerance="1e-8" noslip_iterations="10"' + option_extra
    if integrator == "discrete":
        opt = (opt.replace('integrator="implicitfast"', 'integrator="discrete"').replace('impratio="10"', 'impratio="1000"')
               .replace('noslip_iterations="10"', 'noslip_iterations="0"'))
    return p, Standalone([p], option=opt), TABLE_Z


@needs_4
def test_rests_on_the_table_with_sourced_mass_and_audit():
    from hoigenbench.skills.audit import audit_run
    p, sim, top = _sim({"size": [0.30, 0.30]})
    m, d = sim.model, sim.data
    c = p.constants["towel"]
    fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "towel")
    vb = m.flex_vertbodyid[m.flex_vertadr[fid]:m.flex_vertadr[fid] + m.flex_vertnum[fid]]
    assert m.body_mass[vb].sum() == pytest.approx(0.45 * 0.09, rel=1e-6) == pytest.approx(c["mass"], rel=1e-6)
    assert m.opt.noslip_iterations == 10 and m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    sim.step(250)
    z = d.flexvert_xpos[:, 2]
    r = float(m.flex_radius[fid])
    assert np.isfinite(z).all() and (top + r - z).max() < 5e-4 and (z - top - r).max() < 2e-3
    assert sim.hooks[0].extra(m, d)["towel_verts"].shape == (c["n_vert"], 3)
    rep = audit_run(m, info={"object_names": ["towel"]})
    kinds = {(i["kind"], i["verdict"]) for i in rep["items"]}
    assert rep["ok"] and ("equality", "allowed") in kinds and ("flex", "allowed") in kinds, rep["items"]


@needs_4
def test_hook_refuses_a_scene_without_standard_air():
    with pytest.raises(ValueError, match="standard air"):
        _sim({"size": [0.2, 0.2]}, option_extra="")


@needs_4
def test_hang_over_keeps_flat_rest_lengths():
    bar = {"pos": [0.0, 0.2, 1.0], "radius": 0.01, "axis": "x"}
    p, sim, top = _sim({"size": [0.30, 0.40], "initial": "hang_over", "bar": bar, "refine": [{"hem": "y0"}],
                        "radius": 0.03, "grade": 0.03})
    m, d = sim.model, sim.data
    fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "towel")
    P = CG.graded_mesh(0.30, 0.40, 0.03, 0.0075, [{"hem": "y0"}], 0.03, 0.03)["P"]
    E = m.flex_edge[m.flex_edgeadr[fid]:m.flex_edgeadr[fid] + m.flex_edgenum[fid]]
    L0 = m.flexedge_length0[m.flex_edgeadr[fid]:m.flex_edgeadr[fid] + m.flex_edgenum[fid]]
    assert np.allclose(L0, np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1), atol=1e-9)     # rest = flat sheet
    V = d.flexvert_xpos
    R = 0.01 + 0.002 + 0.0005                                     # bar radius + cloth radius + 0.5 mm
    top = V[:, 2] >= 1.0
    assert np.allclose(np.hypot(V[top, 1] - 0.2, V[top, 2] - 1.0), R, atol=1e-6)            # wrapped on the bar
    assert np.allclose(np.abs(V[~top, 1] - 0.2), R, atol=1e-6)                                # flaps hang vertically
    assert V[:, 2].min() < 1.0 - 0.15 and (V[:, 1] > 0.2).any() and (V[:, 1] < 0.2).any()     # both halves hang down


@needs_4
def test_elastic_variant_needs_the_discrete_mode():
    with pytest.raises(Exception):                                   # implicitfast + noslip: MuJoCo refuses elasticity
        p, sim, top = _sim({"size": [0.2, 0.2], "variant": "elastic"})
        sim.step(1)
    p, sim, top = _sim({"size": [0.2, 0.2], "variant": "elastic"}, integrator="discrete")
    sim.step(100)
    assert np.isfinite(sim.data.flexvert_xpos).all()
