"""Task kit (hoigenbench/taskkit): rubric primitives, lint, perturbation and scene-template helpers. Fast, no simulator
(fake logs from tests/fixtures/synth_tv_remote.py and tasks/_template/source/rest_log)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.synth_tv_remote import tv_null_log, tv_remote_log  # noqa: E402

from hoigenbench.rubric.engine import Context  # noqa: E402
from hoigenbench.taskkit import check as C  # noqa: E402
from hoigenbench.taskkit import fakes as F  # noqa: E402
from hoigenbench.taskkit import perturb, scenes  # noqa: E402
from hoigenbench.taskkit import rubric as K  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ideal():
    return Context(tv_remote_log())


def test_grasped_by_needs_opposition(ideal):
    g = K.grasped_by(ideal, "R", "remote")
    assert g.holds.any()
    t = ideal.t
    assert g.holds[(t > 2.5) & (t < 3.5)].all()              # held through the lift (thumb on top, fingers below)
    assert not g.holds[t < 2.0].any()                         # not before the grasp
    assert not K.grasped_by(ideal, "L", "remote").holds.any()


def test_grasped_by_one_sided_push_fails():
    """tv fixture's knock: palm + index on the SAME side face push the remote: no opposer (thumb) -> no grasp; with the
    palm as the opposer, the normals are parallel -> no opposition."""
    ctx = Context(tv_remote_log(knock=True))
    assert not K.grasped_by(ctx, "R", "remote").holds.any()
    p = K.grasped_by(ctx, "R", "remote", min_fingers=1, opposer="palm")
    assert not p.holds.any()
    assert p.parts["opposer"].any() and p.parts["fingers"].any()


def test_lifted_and_held_lifted(ideal):
    lf = K.lifted(ideal, "remote", 0.03)
    t = ideal.t
    assert lf[(t > 3.6) & (t < 4.5)].all() and not lf[t < 2.5].any()
    hl = K.held_lifted(ideal, "R", "remote", 0.03)
    assert hl.holds[(t > 3.6) & (t < 4.5)].all()
    assert not K.lifted(Context(tv_remote_log(never_lifted=True)), "remote", 0.03).any()


def test_placed_region_and_hands_off(ideal):
    reg = K.Region(kind="polygon", polygon=[[0.05, 0.10], [0.20, 0.10], [0.20, 0.25], [0.05, 0.25]], z=(0.7, 0.8))
    m = K.placed(ideal, "remote", reg, upright_deg=15, support="table", hands_off=True)
    t = ideal.t
    assert m[t > 7.0].any() and not m[(t > 3) & (t < 5)].any()
    far = K.Region(kind="box", lo=[0.5, 0.5, 0.0], hi=[0.6, 0.6, 1.0])
    assert not K.placed(ideal, "remote", far).any()


def test_presses_rechecked(ideal):
    ps = K.presses(ideal, "remote", "R", require=lambda c: K.lifted(c, "remote", 0.02))
    assert len(ps) == 1 and ps[0]["valid"] and ps[0]["presser"] == "RightHandThumb3"
    bad = K.presses(Context(tv_remote_log(presser="left_thumb")), "remote", "R")
    assert len(bad) == 1 and not bad[0]["valid"] and "LeftHandThumb3" in bad[0]["others"]
    tab = K.presses(Context(tv_remote_log(presser="table", force_tv_on=True)), "remote", "R")
    assert tab and not any(p["valid"] for p in tab)


def test_released_home_onset(ideal):
    f = K.released(ideal, "R", "remote", int(7.0 * ideal.hz))
    assert f is not None and 7.0 < ideal.t[f] < 8.0
    assert K.onset(ideal, "R") is not None
    t = ideal.t
    assert K.home_mask(ideal, "R")[(t > 9.0) & (t < 11.0)].all()     # stationary is forward-looking (0.5 s)


def test_allowed_contacts():
    ctx = Context(tv_remote_log(presser="left_thumb"))
    allowed = {**K.ALLOWED_SEATED, "R_hand": ["remote", "remote_button", "table:top"]}
    viol, per = K.allowed_contact_violations(ctx, allowed)
    assert viol.any() and any("LeftHandThumb3" in k for k in per)
    ok, per2 = K.allowed_contact_violations(Context(tv_remote_log()), allowed)
    assert not any("Thumb" in k for k in per2)


def test_check_factories_on_null_and_ideal(ideal):
    null = Context(tv_null_log())
    assert K.check_idle_hand("L")(null).score == 1.0
    assert K.check_seated()(null).score == 1.0
    assert K.check_force_cap("remote", "table", 10, 1.0, 5.0)(null).score == 1.0
    r = K.check_plausibility(["remote"], reach=("R", ("onset", None), None))(null)
    assert 0.0 <= r.score <= 1.0 and r.note
    assert K.band(5.0, 2, 4.5, 6.2, 12) == 1.0 and K.band(13, 2, 4.5, 6.2, 12) == 0.0
    assert K.band(3.25, 2, 4.5, 6.2, 12) == pytest.approx(0.5)
    jm = K.joint_margin(ideal)
    assert np.isfinite(jm["min_margin_rad"])


def test_ev_and_gates(ideal):
    det = K.ev(lambda c: K.lifted(c, "remote", 0.03), hold_s=0.2)
    f = det(ideal)
    assert f is not None and 2.6 < ideal.t[f] < 3.2


def test_threshold_lint_on_tv_remote_and_template():
    rows = C.lint_thresholds(REPO / "tasks" / "tv_remote" / "rubric.py")
    assert all(r["label"] for r in rows), [r for r in rows if not r["label"]]
    rows = C.lint_thresholds(REPO / "tasks" / "_template" / "rubric.py")
    assert rows and all(r["label"] for r in rows)


def test_threshold_lint_flags_unlabelled(tmp_path):
    p = tmp_path / "rubric.py"
    p.write_text("A = 0.3          # chosen: fine\nB = 7\nC, D = 1.0, 2.0   # derived (x 2004)\nE = foo(3)\n")
    rows = {r["names"]: r["label"] for r in C.lint_thresholds(p)}
    assert rows["A"] == "chosen" and rows["B"] is None and rows["C, D"] == "derived"


def test_text_headings_template():
    c = C.check_text("_template")
    assert c.ok, c.detail


def test_perturbation_template():
    assert perturb.validate("_template") == []
    assert len(perturb.start_ids("_template", "scoring")) == 8
    ov = perturb.overrides("_template", "s1")
    g = next(o for o in ov["objects"] if o["name"] == "glass")
    assert g["on_table"] == [round(0.13 + 0.008, 4), round(0.22 - 0.014, 4)]


def test_perturbation_drink_water_aliases():
    """The drink_water draft: `tuning:` for `scoring:` and per-object [dx, dy] lists (read as the files are)."""
    assert perturb.start_ids("drink_water", "scoring")[:2] == ["t1", "t2"]
    ov = perturb.overrides("drink_water", "t1")
    by = {o["name"]: o for o in ov["objects"]}
    assert by["bottle"]["on_table"] == [round(-0.17 + 0.0005, 4), round(0.20 + 0.0180, 4)]
    assert by["cup"]["on_table"] == [round(0.13 - 0.0142, 4), round(0.22 + 0.0179, 4)]
    assert perturb.validate("drink_water") == []


def test_perturbation_tv_remote_uses_its_own_module():
    ov = perturb.overrides("tv_remote", "s3")
    rem = next(o for o in ov["objects"] if o["type"] == "remote")
    assert rem["on_table"] == [round(0.12 - 0.024, 4), round(0.17 + 0.028, 4)]


def test_scene_templates():
    for name, fn in scenes.TEMPLATES.items():
        b = fn()
        assert {"posture", "initial_pose", "body", "physics", "scene"} <= set(b)
        assert b["body"]["preset"] == "v3" and b["physics"]["noslip_iterations"] > 0
    assert scenes.counter()["scene"]["furniture"][0]["name"] == "table"
    ru = scenes.sink("roll_under")
    assert ru["posture"] == "seated" and ru["scene"]["furniture"][0]["params"]["cabinet"] is False
    txt = scenes.task_yaml("x", "ADL-000", "X", scenes.bed())
    assert "stance: standing" in txt and "adl_id: ADL-000" in txt


def test_taskkit_furniture_builders():
    from hoigenbench.sim.objects import taskkit_furniture as TF
    from hoigenbench.sim.objects.base import BuildContext
    c = TF.build_counter("table", {}, BuildContext(pos=np.zeros(3)))
    assert c.constants["_top"]["table"]["z_top"] == pytest.approx(0.91)
    s = TF.build_sink_counter("table", {"cabinet": False}, BuildContext(pos=np.zeros(3)))
    lo, hi = s.constants["_top"]["sink"]["basin"]["box_world"]
    assert hi[2] == pytest.approx(0.91) and lo[2] == pytest.approx(0.71)
    b = TF.build_bed("bed", {}, BuildContext(pos=np.zeros(3)))
    assert b.constants["_top"]["bed"]["z_top"] == pytest.approx(0.55)
    with pytest.raises(ValueError):
        TF.build_sink_counter("table", {"basin": [-0.9, 0.9, 0.1, 0.2]}, BuildContext(pos=np.zeros(3)))


def test_rest_log_and_null_log_template():
    rest = F.rest_log("_template")
    assert rest.T == 2
    log = F.null_log(rest, 5.0)
    assert log.T == 300
    assert log.meta["entity_names"] == rest.meta["entity_names"]
    ctx = Context(log)
    assert K.touching(ctx, "glass", "table").all()            # the glass rests on the table the whole time
    assert K.touching(ctx, "Hips", "chair").all()
