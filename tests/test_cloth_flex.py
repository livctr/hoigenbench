"""Cloth (2D flex) integration for MuJoCo >= 3.16: the `towel` builder, flex contacts
in the contact log, and the classified audit. Objects-only scenes (no body): fast."""
import mujoco
import numpy as np
import pytest

from hoigenbench.sim.contacts import ContactAggregator
from hoigenbench.sim.objects import towel as _towel  # noqa: F401  (registers the builder)
from hoigenbench.sim.objects._standalone import OPTION, TABLE_Z, Standalone, build_parts
from hoigenbench.skills.audit import audit_run

MJ = tuple(int(x) for x in mujoco.__version__.split(".")[:2])
needs_316 = pytest.mark.skipif(MJ < (3, 16), reason="flex-geom contacts were capped at 50 per pair before MuJoCo 3.16: "
                                                     "a towel falls through the table")


def _towel_sim(**params):
    (p,) = build_parts([("towel", "towel", {"count": 11, **params}, [0.0, 0.2, TABLE_Z], None)])
    return p, Standalone([p], option=OPTION + ' tolerance="1e-8" noslip_iterations="10"')


@needs_316
def test_towel_rests_on_the_table_under_noslip():
    """Body v3's solver (implicitfast, CG, elliptic, noslip 10) with an edge-equality towel: it compiles, steps and rests
    on the table top within 0.5 mm (MuJoCo 3.14: 30x30 vertices fell through a 3 cm top)."""
    p, sim = _towel_sim()
    m, d = sim.model, sim.data
    assert m.nflex == 1 and m.opt.noslip_iterations > 0 and m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    sim.step(500)
    z = d.flexvert_xpos[:, 2]
    r = float(m.flex_radius[0])
    assert np.isfinite(z).all()
    assert (TABLE_Z + r - z).max() < 5e-4, (TABLE_Z + r - z).max()


@needs_316
def test_flex_contacts_map_to_the_towel_entity():
    """A flex contact has geom -1 on the flex side: the aggregator maps it to the entity named like the flex (it used to
    read geom_entity[-1], the last geom's entity)."""
    p, sim = _towel_sim()
    m, d = sim.model, sim.data
    sim.step(200)
    entities = ["table", "towel"]
    ge = np.full(m.ngeom, -1)
    for g in range(m.ngeom):
        if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("table"):
            ge[g] = 0
    agg = ContactAggregator(m, ge, np.full(m.ngeom, -1), entities)
    agg.begin()
    agg.add_step(m, d)
    tc = agg.finish()
    assert len(tc) == 1 and (tc.a[0], tc.b[0]) == (0, 1)
    weight = float(m.body_mass[m.flex_vertbodyid].sum()) * 9.81
    assert tc.force[0] == pytest.approx(weight, rel=0.05)


def test_audit_classifies_the_towel():
    """The towel's edge equality couples only its own vertices (object-internal); its contact friction is <= 1 with no
    margin / gap. A friction above the skin's, or a vertex pinned to the world, is a violation."""
    p, sim = _towel_sim()
    rep = audit_run(sim.model, info={"object_names": ["towel"]})
    kinds = {(i["kind"], i["verdict"]) for i in rep["items"]}
    assert rep["ok"] and ("equality", "allowed") in kinds and ("flex", "allowed") in kinds, rep["items"]
    p2, sim2 = _towel_sim(friction=1.5)
    assert not audit_run(sim2.model, info={"object_names": ["towel"]})["ok"]
