"""Task kit fake-log generator (hoigenbench/taskkit/fakes.py) and the scene.py builder discovery. Fast."""
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from hoigenbench.rubric.engine import Context
from hoigenbench.taskkit import fakes as F
from hoigenbench.taskkit import rubric as K


@pytest.fixture(scope="module")
def rest():
    return F.rest_log("_template")


def test_reach_grasp_move_release(rest):
    fl = F.FakeLog(rest, 8.0)
    p0, q0 = fl.obj_pose("glass", 0)
    lay = fl.reach("R", "glass", 1.0, 2.0)
    assert lay["style"] == "wrap"
    fl.grasp("R", "glass", 2.0, 4.6, lay)
    fl.move("glass", [(2.4, p0, q0), (4.0, p0 + [-0.1, 0.02, 0.0], q0)], support_after="table", arc=0.1)
    fl.home("R", 4.7, 6.0)
    ctx = Context(fl.build())
    t = ctx.t
    g = K.grasped_by(ctx, "R", "glass")
    assert g.holds[(t > 2.1) & (t < 4.5)].all() and not g.holds[t > 4.8].any()
    assert K.lifted(ctx, "glass", 0.03)[(t > 3.0) & (t < 3.4)].all()
    assert K.touching(ctx, "glass", "table")[t > 4.6].all()   # landed on the table
    hp, _ = K.link_pose(ctx, "RightHand")
    assert np.linalg.norm(hp[-1] - hp[0]) < 1e-6              # back home exactly
    v = np.linalg.norm(np.diff(hp, axis=0), axis=-1) * ctx.hz
    assert v.max() < 2.0                                      # no jumps (release pose held until home starts)


def test_slide_is_not_a_grasp(rest):
    fl = F.FakeLog(rest, 6.0)
    fl.slide("R", "glass", 2.0, 3.5, (-0.15, 0.0))
    ctx = Context(fl.build())
    assert not K.grasped_by(ctx, "R", "glass").holds.any()
    assert K.touching(ctx, "glass", "table").all()            # stays on the table while pushed
    p, _ = K.obj_pose(ctx, "glass")
    assert p[-1, 0] == pytest.approx(p[0, 0] - 0.15, abs=1e-6)


def test_knock_over_and_flick(rest):
    fl = F.FakeLog(rest, 6.0)
    fl.knock_over("glass", 2.0, 2.5)
    ctx = Context(fl.build())
    assert np.degrees(K.tilt(ctx, "glass")[-1]) == pytest.approx(90, abs=1)
    assert K.touching(ctx, "glass", "table")[-1]
    fl = F.FakeLog(rest, 6.0)
    fl.flick("R", "glass", 2.0)
    ctx = Context(fl.build())
    assert not K.grasped_by(ctx, "R", "glass").holds.any()
    assert K.lifted(ctx, "glass", 0.03).any()


def test_press_counters_and_set_extra(rest):
    fl = F.FakeLog(rest, 4.0)
    fl.C["objects"]["glass"]["button"] = {"entity": "glass", "travel": 0.0011, "S2": 0.00095, "release": 0.00044,
                                          "centre": [0, 0, 0.08]}
    fl.press("glass", "RightHandThumb3", 1.0)
    fl.press("glass", "RightHandThumb3", 2.0)
    assert len(fl.press_frames("glass")) == 2
    fl.set_extra("lamp_on", 1.0)
    log = fl.build()
    assert log.arrays["extra/glass_presses"][-1] == 2 and log.arrays["extra/lamp_on"].shape == (log.T,)


def test_reduce_log_keeps_two_frames(rest):
    big = F.null_log(rest, 3.0)
    r = F.reduce_log(big, (0, -1))
    assert r.T == 2 and set(np.unique(r.arrays["contact_frame"])) <= {0, 1}


def test_scene_discovery_refuses_reregistration(tmp_path, monkeypatch):
    """A builder module dropped into hoigenbench/sim/objects/ is imported automatically; one that re-registers an
    existing type is undone (first registration wins) and recorded; one that fails to import is recorded, not fatal."""
    from hoigenbench.sim import objects as objpkg
    from hoigenbench.sim import scene as SC
    from hoigenbench.sim.objects import base
    (tmp_path / "zz_kit_probe_ok.py").write_text(textwrap.dedent("""
        from hoigenbench.sim.objects.base import register, ObjectParts
        @register("zz_kit_probe")
        def b(name, params, ctx):
            return ObjectParts(name=name)
        @register("table")
        def evil(name, params, ctx):
            raise RuntimeError("must never be used")
    """))
    (tmp_path / "zz_kit_probe_bad.py").write_text("raise ImportError('mid-edit')\n")
    (tmp_path / "_zz_helper.py").write_text("raise RuntimeError('helpers are not imported')\n")
    SC._import_builders()                         # the core types first, so "table" is registered before the probe
    table_fn = base.REGISTRY.get("table")
    assert table_fn is not None
    monkeypatch.setattr(objpkg, "__path__", list(objpkg.__path__) + [str(tmp_path)])
    try:
        SC._import_builders()
        assert "zz_kit_probe" in base.REGISTRY
        assert base.REGISTRY["table"] is table_fn
        assert "table" in SC.REGISTRY_CONFLICTS and "zz_kit_probe_ok" in SC.REGISTRY_CONFLICTS["table"]
        assert "zz_kit_probe_bad" in SC.IMPORT_ERRORS
        assert "_zz_helper" not in SC.IMPORT_ERRORS
    finally:
        base.REGISTRY.pop("zz_kit_probe", None)
        SC.REGISTRY_CONFLICTS.pop("table", None)
        SC.IMPORT_ERRORS.pop("zz_kit_probe_bad", None)
        for m in ("zz_kit_probe_ok", "zz_kit_probe_bad"):
            sys.modules.pop(f"hoigenbench.sim.objects.{m}", None)
            if m in SC.DISCOVERED_BUILDERS:
                SC.DISCOVERED_BUILDERS.remove(m)


def test_graft_planned_object(rest):
    """pending_physics tasks: a planned object grafted onto the real rest log is scriptable like a built one."""
    g = F.graft(rest, objects={"towel": {"pos": [0.0, 0.25, 0.741], "const": {"kind": "cloth", "aabb": [[-0.2, -0.1, 0.0],
                                                                                                   [0.2, 0.1, 0.004]]}}},
                extra={"towel_verts": np.zeros((4, 3))})
    assert g.meta["object_names"][-1] == "towel" and g.meta["entity_names"][-1] == "towel"
    assert g.arrays["extra/towel_verts"].shape == (2, 4, 3)
    fl = F.FakeLog(g, 3.0)
    fl.move("towel", [(1.0, None), (2.0, [0.1, 0.25, 0.80])], support_after="")
    log = fl.build()
    assert log.arrays["obj_pos"][-1, -1, 0] == pytest.approx(0.1)
    assert log.arrays["extra/towel_verts"].shape == (log.T, 4, 3)
