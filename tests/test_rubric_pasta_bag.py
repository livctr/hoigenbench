"""pasta_bag rubric (ADL-009; pending_physics) on synthetic logs (tasks/pasta_bag/fakes.py): do-nothing ~0,
scripted success >= 95, the EXPLOITS table, and speed. No simulator."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("pasta_bag")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=7,
                gated={"M6", "M7", "C1", "C2", "C3", "C5", "X5"}, progress={"M2", "M4", "C4"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()


# ---- 2026-11-22: the cut is read from the built bag's audited fracture state ----------------------
import numpy as np  # noqa: E402

from hoigenbench.rubric.engine import evaluate  # noqa: E402


def _items(res):
    return {i["id"]: i for i in res["items"]}


def _ev(res):
    return {e["id"]: e["frame"] for e in res["events"]}


def test_pb_r7_1_rest_is_the_built_bag():
    rest = T.fakes.rest()
    assert not rest.meta.get("grafted")                       # nothing planned is grafted any more
    c = rest.constants["objects"]["bag"]
    assert c["builder"] == "b9_pasta_bag" and len(c["column_interfaces"]) == 9
    assert all(f"extra/bag_cut_if{k}" in rest.arrays for k in range(len(c["regions"]["top_ring"])))


def test_pb_r7_1_one_ply_left_whole_is_not_a_cut_column():
    """Column 4's front-wall ring vertex never freed: the column is not parted, 8 of 9 columns are cut."""
    log = T.fakes.success_log()
    k = log.constants["objects"]["bag"]["column_interfaces"]["4"][1]
    log.arrays[f"extra/bag_cut_if{k}"] = np.ones_like(log.arrays[f"extra/bag_cut_if{k}"])
    res = evaluate(T.rubric, log)
    x2 = _items(res)["X2"]
    assert x2["evidence"]["cut_columns"] == 8 and x2["evidence"]["parted_without_stroke"] == 0
    assert _ev(res)["E4"] is not None                          # 8 of 9 is still 'across'


def test_pb_r7_1_vertex_freed_outside_its_stroke_does_not_count():
    """Column 4's front vertex freed during column 6's stroke (its jaws elsewhere): column 4 parts without a valid
    stroke for that vertex."""
    log = T.fakes.success_log()
    ci = log.constants["objects"]["bag"]["column_interfaces"]
    k4, k6 = ci["4"][1], ci["6"][1]
    log.arrays[f"extra/bag_cut_if{k4}"] = np.array(log.arrays[f"extra/bag_cut_if{k6}"], copy=True)
    res = evaluate(T.rubric, log)
    x2 = _items(res)["X2"]
    assert x2["evidence"]["cut_columns"] == 8 and x2["evidence"]["parted_without_stroke"] == 1


def test_pb_r7_1_cut_depth_read_from_the_log():
    """C5 reads the logged distance from the ring (row 10) to the top edge of the seal (row 12): 6.3 cm on b9."""
    c5 = _items(T.ideal)["C5"]
    assert abs(c5["evidence"]["cut_below_top_m"] - 0.063) < 0.002


def test_pb_r7_1_in_bag_is_the_film_box():
    """in_bag = the film vertices' box + 1 cm: at rest the pieces the lattice put in the sealed top are outside it; at
    the end the unpoured half is inside the bag set back down."""
    from hoigenbench.rubric.engine import Context
    from hoigenbench.taskkit.check import load_module, task_dir
    R = load_module(task_dir("pasta_bag") / "rubric.py", "hgb_task_pasta_bag_rubric_t")
    log = T.fakes.success_log()
    m = R.in_bag(Context(log, T.rubric))
    n = m.shape[1]
    assert n == 227                                   # task v3 (v2 had 300)
    assert 5 * n / 6 <= m[0].sum() < n                # same band as v2's 250 <= . < 300 (v3 rest frame: 214)
    assert m[-1].sum() == n - int(round(0.5 * n))     # the unpoured half, all inside the bag (v3: 113; v2: 150)
    assert R.in_pot(Context(log, T.rubric))[-1].sum() == int(round(0.5 * n))
