"""Cup-of-water grasp test (hoigenbench.validation.cup_of_water): the scene has no glue (no assist, weld, equality,
mocap or invisible collider on the cup, its water or a hand), the audit catches a hidden collider when there is one,
and a short pure-physics grasp (reach, close, lift 3 cm, hold 1 s, a little water) succeeds on body v2."""
import sys
import warnings
from pathlib import Path

import pytest

from hoigenbench.validation import cup_of_water as C

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.drink_water_v1 import task_v1  # noqa: E402  (drink_water task version 1: c000, body v2)


def _pin_v1(mp):
    """cup_of_water builds on tasks/drink_water/task.yaml; its "v2" body variant was calibrated on task version 1
    (c000, body v2): pin that (task version 2 is SMPL-X on body v3, whose preset an un-preset variant merges into)."""
    import hoigenbench.tasks as T
    load = T.load_task
    mp.setattr(T, "load_task", lambda tid: task_v1() if tid == "drink_water" else load(tid))


@pytest.fixture(scope="module")
def v2_env():
    from hoigenbench.sim.env import Env
    with warnings.catch_warnings(), pytest.MonkeyPatch.context() as mp:
        warnings.simplefilter("ignore")
        _pin_v1(mp)
        task, ov, sc = C.build("v2", 10, n_water=30)
        env = Env(task, scene=sc)
    return env


def test_no_glue_audit_v2(v2_env):
    a = C.assert_no_glue(v2_env.model, v2_env)
    assert a["counts"]["equalities"] == 0 and a["counts"]["mocap_bodies"] == 0
    assert a["counts"]["invisible_colliders"] == 0
    assert a["assist"] is None and a["hooks"] == []
    assert a["guarded"]["water"] == 30
    # the fingers meet the glass wall itself (friction = max of the two geoms: skin 1.2 vs glass 1.0 in body v2)
    assert a["hand_cup_contact"]["mu_sliding"] == 1.2


def test_audit_flags_hidden_backing_cylinder():
    """drink_water's own cup carries an invisible (group 3) solid cylinder inside its wall; the audit must see it."""
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    ov = C.scene_overrides("v2", 10, n_water=0)
    ov["scene"]["objects"][0]["params"]["keep_backing"] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc = build_scene(load_task("drink_water"), ov)
    a = C.audit(sc.model)
    assert not a["ok"]
    assert any("cup_back" in v for v in a["violations"])


def test_short_grasp_lift_hold_v2(tmp_path, monkeypatch):
    """Reach, close the power grasp, lift 3 cm, hold 1 s: lifted, upright, held by palm + thumb + fingers, no slip."""
    _pin_v1(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = C.run_one("v2", 10, seed=0, out=tmp_path, short=True, n_water=30, record=False, traj=False, log=None)
    assert m["error"] is None and m["success"], m["criteria"]
    assert m["criteria"]["lift_mm"] >= 25.0, m["criteria"]
    assert m["cup_tilt_deg"]["max_hold"] < 8.0
    seg = m["grip"]["per_segment_N_mean"]
    assert seg["palm"] > 0.5 and seg["thumb"] > 0.5 and sum(seg[f] > 0.5 for f in ("index", "middle", "ring", "little")) >= 3, seg
    assert m["slip"]["hold"]["max_mm"] < 3.0 and m["slip"]["hold"]["max_deg"] < 3.0, m["slip"]
    assert m["audit"]["ok"]


def test_no_glue_audit_preset_v3():
    """Body preset v3: selfcol v3's explicit human-human <pair>s are self-collision, not glue; the skin's priority sets
    the hand-glass friction (1.0 sliding, 4.33 mm torsion on the rigid colliders)."""
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc = build_scene(load_task("drink_water"), C.scene_overrides("v3", 10, n_water=0))
    a = C.audit(sc.model)
    assert a["ok"], a["violations"][:5]
    assert a["counts"]["selfcol_pairs_human_human"] > 0 and a["counts"]["contact_pairs"] == 0
    hc = a["hand_cup_contact"]
    assert hc["mu_sliding"] == 1.0 and abs(hc["torsion_m"]["rigid"][0] - 0.00433) < 1e-4
    assert all("skin (priority)" in k for k in hc["by_geom"])
    # drink_water v3+ (support_friction: true): the cup x table pairs are the sourced support friction, allowed by the
    # same rule as the classified audit (support_pairs_audit) and counted apart (2026-11-15)
    assert a["counts"]["support_pairs_object_table"] > 0


def test_audit_flags_tampered_support_pair():
    """A recorded cup x table support pair whose friction is not the sourced SUPPORT_MU is still glue-suspect: flagged."""
    import numpy as np
    from hoigenbench.sim.contact_model import support_pairs_audit
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc = build_scene(load_task("drink_water"), C.scene_overrides("v3", 10, n_water=0))
    m = sc.model
    ids = [i for i, (ok, _) in support_pairs_audit(m)["pairs"].items() if ok]
    assert ids, "drink_water has support pairs (support_friction: true)"
    m.pair_friction[ids[0], :2] = 3.0 * np.asarray(m.pair_friction[ids[0], :2])
    a = C.audit(m)
    assert not a["ok"] and any(v.startswith("contact pair") and "cup" in v for v in a["violations"])
