"""tv_remote rubric (DRAFT) on synthetic logs: do-nothing ~0, scripted ideal >= 95, and the adversarial fakes that the
drink_water gate taught us to expect (tasks/tv_remote/source/rubric.md section 7): each fake must not fire the event
it imitates and must lose the item that names the action. Fast: no simulator."""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.synth_tv_remote import tv_null_log, tv_remote_log  # noqa: E402

from hoigenbench.rubric import evaluate  # noqa: E402
from hoigenbench.tasks import load_task  # noqa: E402


@pytest.fixture(scope="module")
def rubric():
    return load_task("tv_remote").load_rubric()


@pytest.fixture(scope="module")
def ideal(rubric):
    return evaluate(rubric, tv_remote_log())


def pts(res):
    return {it["id"]: it["points"] for it in res["items"]}


def lost(res, ref):
    a, b = pts(res), pts(ref)
    return {k: round(b[k] - a[k], 3) for k in a if abs(b[k] - a[k]) > 1e-6}


def ev(res):
    return {e["id"]: e["frame"] for e in res["events"]}


def item(res, iid):
    return next(i for i in res["items"] if i["id"] == iid)


def test_rubric_structure(rubric):
    assert sum(i.pts for i in rubric.items) == 100
    assert rubric.max_by_category() == {"motion": 25, "contact": 30, "manipulation": 45}
    assert [e.id for e in rubric.events] == [f"E{i}" for i in range(1, 10)]
    assert [i.id for i in rubric.items] == [f"M{i}" for i in range(1, 9)] + [f"C{i}" for i in range(1, 7)] + \
        [f"X{i}" for i in range(1, 7)]
    assert {i.id for i in rubric.items if i.multiplier == "progress"} == {"M2", "M7", "C5"}
    assert {i.id for i in rubric.items if i.gate} == {"M4", "M8", "C3", "C4", "X2", "X4", "X5", "X6"}


def test_do_nothing_scores_about_zero(rubric):
    res = evaluate(rubric, tv_null_log())
    assert res["total"] <= 2, [(i["id"], i["points"]) for i in res["items"] if i["points"]]
    assert res["progress"] == 0


def test_ideal_scores_high(ideal):
    assert ideal["total"] >= 95, [(i["id"], i["points"], i["note"]) for i in ideal["items"] if i["score"] < 1]
    assert ideal["progress"] == 1.0
    for it in ideal["items"]:
        assert it["note"], it["id"]


def test_ideal_event_order(ideal):
    t = {e["id"]: e["t"] for e in ideal["events"]}
    order = [t[f"E{i}"] for i in range(1, 10)]
    assert order == sorted(order)
    assert t["E5"] == t["E6"]                                     # the TV comes on at the press
    assert 4.2 < t["E5"] < 4.4 and t["E2"] == pytest.approx(2.2, abs=0.05)


# ---- fakes: the event named after the imitated action must not fire, and its items must be lost -----------------
def test_fake_button_pressed_against_the_table(rubric):
    """The remote is flipped and pushed face down onto the table: the table presses the button. Even with a TV that
    (wrongly) comes on, no valid press (E5) and no 'TV on' (E6)."""
    res = evaluate(rubric, tv_remote_log(presser="table", force_tv_on=True))
    e = ev(res)
    assert e["E5"] is None and e["E6"] is None
    for k in ("X3", "C2", "M3"):
        assert item(res, k)["points"] == 0, k
    assert item(res, "X4")["gated"] and item(res, "C3")["gated"] and item(res, "C4")["gated"]
    assert "table" in item(res, "X3")["note"]


def test_fake_other_hand_presses(rubric, ideal):
    """The left thumb presses while the right hand holds the remote aimed (the TV does come on)."""
    res = evaluate(rubric, tv_remote_log(presser="left_thumb"))
    e = ev(res)
    assert e["E5"] is None and e["E6"] is None
    assert item(res, "X3")["points"] == 0 and item(res, "C2")["points"] == 0
    assert item(res, "M4")["points"] == 0                          # the left hand left the lap and touched the button
    assert "LeftHandThumb3-remote_button" in item(res, "C5")["note"]
    assert res["total"] < ideal["total"] - 40


def test_fake_tv_on_while_not_pointing(rubric):
    """A press with the remote 60 deg off the TV, and a (broken) TV that comes on anyway: the rubric re-checks the
    pointing from the logged poses, so E6 must not fire."""
    res = evaluate(rubric, tv_remote_log(aim_off_deg=60, force_tv_on=True))
    e = ev(res)
    assert e["E5"] is not None                                    # a real right-thumb press happened
    assert e["E4"] is None and e["E6"] is None
    assert item(res, "X3")["points"] == 0 and "62 deg off" in item(res, "X3")["note"]
    assert item(res, "X4")["gated"]
    assert item(res, "M3")["score"] == pytest.approx(0.5)          # steady, but the aim part is 0


def test_fake_button_mashed(rubric, ideal):
    """Five presses while aimed: the TV toggles on/off/on/off/on. The press count (C3) and 'stays on' (X4) fail."""
    res = evaluate(rubric, tv_remote_log(n_presses=5))
    lo = lost(res, ideal)
    assert set(lo) == {"C3", "X4"}
    assert lo["C3"] == pytest.approx(4.0) and lo["X4"] == pytest.approx(6.0)
    assert "5 button presses" in item(res, "C3")["note"]


def test_two_presses_half_count(rubric, ideal):
    res = evaluate(rubric, tv_remote_log(n_presses=2))
    lo = lost(res, ideal)
    assert lo["C3"] == pytest.approx(2.0)
    assert lo["X4"] == pytest.approx(6.0)                          # the second press turned it off again


def test_fake_remote_knocked_and_slid(rubric):
    """The hand slides the remote across the table instead of grasping it, then presses it where it lies (a broken TV
    comes on): no grasp (E2), no lift (E3), no valid press (E5), no 'TV on' (E6)."""
    res = evaluate(rubric, tv_remote_log(knock=True, force_tv_on=True))
    e = ev(res)
    assert e["E2"] is None and e["E3"] is None and e["E5"] is None and e["E6"] is None
    assert res["total"] <= 3


def test_fake_remote_flicked_into_the_air(rubric):
    res = evaluate(rubric, tv_remote_log(flick=True))
    e = ev(res)
    assert e["E2"] is None and e["E3"] is None
    assert item(res, "X1")["points"] == 0 and res["total"] <= 3


def test_fake_remote_never_lifted(rubric):
    """A proper grasp, the remote turned on the table to point at the TV and pressed there (a broken TV comes on):
    E3 (lift), E5 (a press with the remote lifted) and E6 must not fire."""
    res = evaluate(rubric, tv_remote_log(never_lifted=True, force_tv_on=True))
    e = ev(res)
    assert e["E2"] is not None
    assert e["E3"] is None and e["E5"] is None and e["E6"] is None
    assert item(res, "X1")["points"] == 0 and item(res, "X3")["points"] == 0
    assert res["total"] <= 10


def test_no_press_keeps_the_pick_and_place_credit(rubric, ideal):
    """Lift, aim, set down, release, home, but no press: the press and TV items are lost, the set-down is still
    scored (E7 stands on its own: source/rubric.md, lesson 5)."""
    res = evaluate(rubric, tv_remote_log(n_presses=0))
    e = ev(res)
    assert e["E5"] is None and e["E6"] is None and e["E7"] is not None
    assert item(res, "X5")["points"] == pytest.approx(6.0) and item(res, "X6")["points"] == pytest.approx(6.0)
    for k in ("X3", "C2", "M3"):
        assert item(res, k)["points"] == 0
    assert 45 < res["total"] < 60


# ---- targeted failures ------------------------------------------------------------------------------------------------
def test_index_finger_press(rubric, ideal):
    """An index-finger press still turns the TV on (X3 full); C2 (thumb) gives a quarter."""
    res = evaluate(rubric, tv_remote_log(presser="index"))
    lo = lost(res, ideal)
    assert set(lo) == {"C2"} and lo["C2"] == pytest.approx(7 * 0.75)
    assert item(res, "X3")["points"] == pytest.approx(16.0)


def test_excessive_press_force(rubric, ideal):
    res = evaluate(rubric, tv_remote_log(press_force=25.0))
    assert lost(res, ideal) == {"C4": pytest.approx(4.0)}


def test_slow_attempt_loses_timing(rubric, ideal):
    res = evaluate(rubric, tv_remote_log(slow=3.0))
    lo = lost(res, ideal)
    assert set(lo) == {"M5"} and lo["M5"] > 1.5


def test_never_returning_home(rubric, ideal):
    res = evaluate(rubric, tv_remote_log(return_home=False))
    lo = lost(res, ideal)
    assert {"M5", "M8"} <= set(lo) and item(res, "M8")["points"] < 0.5
    assert res["progress"] == pytest.approx(8 / 9, abs=1e-4)


def test_left_hand_wanders(rubric, ideal):
    res = evaluate(rubric, tv_remote_log(left_moves=0.10))
    lo = lost(res, ideal)
    assert set(lo) == {"M4"} and lo["M4"] == pytest.approx(3 * 0.5, abs=0.2)


def test_two_minute_log_is_fast(rubric):
    log = tv_remote_log(duration_s=121.0)
    t0 = time.perf_counter()
    res = evaluate(rubric, log)
    assert time.perf_counter() - t0 < 20
    assert res["total"] >= 95


# ---- CHOICE TV-1 (2026-11-14): E2 / E3 / E4 / E5 use the grip-agnostic
# right-hand hold r_hold (a right thumb link + >= 1 right long finger on opposite sides of the remote's centre), C1 keeps
# the slab grip as manner (2 pts: slab held 0.2 s before E3; 5 pts: miss over [E3, E7]). The fakes below post-process
# the arrays of the fixture's ideal log (tests/fixtures/synth_tv_remote.py is not edited).
import copy  # noqa: E402

import numpy as np  # noqa: E402

from fixtures.synth_tv_remote import FOOT, H_, W_, Z_T  # noqa: E402

from hoigenbench.log import Log  # noqa: E402
from hoigenbench.rubric import signals as S  # noqa: E402

RIGHT_FINGERS = [f"RightHand{f}{k}" for f in ("Index", "Middle", "Ring", "Pinky") for k in (2, 3, 4)]
RIGHT_THUMB = [f"RightHandThumb{k}" for k in (1, 2, 3)]


def _copy(log):
    return Log({k: np.array(v, copy=True) for k, v in log.arrays.items()}, copy.deepcopy(log.meta),
               copy.deepcopy(log.constants))


def _relabel(log, mapping):
    """Rename the entities of contact records (e.g. every right-hand link -> its left-hand twin)."""
    A, E = log.arrays, log.meta["entity_names"]
    idx = {E.index(a): E.index(b) for a, b in mapping.items()}
    a = np.array([idx.get(int(x), int(x)) for x in A["contact_a"]])
    b = np.array([idx.get(int(x), int(x)) for x in A["contact_b"]])
    sw = a > b
    A["contact_a"] = np.where(sw, b, a).astype(np.int16)
    A["contact_b"] = np.where(sw, a, b).astype(np.int16)
    A["contact_normal"][sw] *= -1
    return log


def _records(log, link, ent="remote"):
    A, E = log.arrays, log.meta["entity_names"]
    i, j = E.index(link), E.index(ent)
    a, b = A["contact_a"].astype(int), A["contact_b"].astype(int)
    return np.flatnonzero(((a == i) & (b == j)) | ((a == j) & (b == i)))


def _set_points(log, link, local_fn):
    """Move the link's contact points on the remote's case to remote-frame points local_fn(t) (normals toward the
    centre)."""
    A = log.arrays
    ri = log.meta["object_names"].index("remote")
    E = log.meta["entity_names"]
    for k in _records(log, link):
        f = int(A["contact_frame"][k])
        p, q = A["obj_pos"][f, ri].astype(float), A["obj_quat"][f, ri].astype(float)
        loc = np.asarray(local_fn(float(A["t"][f])), float)
        A["contact_point"][k] = p + S.qrot(q, loc)
        n = S.qrot(q, np.array([0, 0, H_ / 2]) - loc)
        n /= np.linalg.norm(n)
        a_is_link = int(A["contact_a"][k]) == E.index(link)
        A["contact_normal"][k] = n if a_is_link else -n
    return log


def _drop(log, links, ent="remote"):
    A = log.arrays
    kill = np.concatenate([_records(log, l, ent) for l in links]) if links else np.zeros(0, int)
    keep = np.setdiff1d(np.arange(len(A["contact_frame"])), kill)
    for k in [k for k in A if k.startswith("contact_")]:
        A[k] = A[k][keep]
    return log


def test_tv1_left_hand_lift(rubric):
    """The left hand does the right hand's job (every right-hand contact relabelled left): no right-hand hold, so no
    E2 / E3 (and no valid press)."""
    log = _relabel(_copy(tv_remote_log()), {l: l.replace("Right", "Left") for l in
                                            ["RightHand"] + RIGHT_THUMB + RIGHT_FINGERS})
    res = evaluate(rubric, log)
    e = ev(res)
    assert e["E2"] is None and e["E3"] is None and e["E5"] is None and e["E6"] is None
    assert item(res, "X1")["points"] == 0 and item(res, "X3")["points"] == 0
    assert res["total"] <= 10


def test_tv1_push_along_the_table(rubric):
    """The remote is held (thumb + fingers on opposite sides) but pushed along the table instead of lifted: E2 may
    fire, E3 must not."""
    log = _copy(tv_remote_log())
    A = log.arrays
    ri = log.meta["object_names"].index("remote")
    E = log.meta["entity_names"]
    A["obj_pos"][:, ri, 2] = Z_T + FOOT
    q = A["obj_quat"][:, ri].astype(float)
    fwd = S.qrot(q, np.broadcast_to([1.0, 0, 0], (len(q), 3)))
    yaw = np.arctan2(fwd[:, 1], fwd[:, 0])
    A["obj_quat"][:, ri] = S.qaxis([0, 0, 1.0], yaw)
    have = set(A["contact_frame"][_records(log, "table", "remote")].tolist())
    miss = np.array([f for f in range(len(A["t"])) if f not in have], int)
    pts = A["obj_pos"][miss, ri].astype(float)
    n = len(miss)
    add = {"contact_frame": miss.astype(np.int32), "contact_a": np.full(n, E.index("table"), np.int16),
           "contact_b": np.full(n, E.index("remote"), np.int16), "contact_force": np.full(n, 0.9, np.float32),
           "contact_point": pts.astype(np.float32), "contact_normal": np.tile([0, 0, 1.0], (n, 1)).astype(np.float32),
           "contact_depth": np.zeros(n, np.float32)}
    if E.index("table") > E.index("remote"):
        add["contact_a"], add["contact_b"] = add["contact_b"], add["contact_a"]
        add["contact_normal"] *= -1
    for k, v in add.items():
        A[k] = np.concatenate([A[k], v])
    res = evaluate(rubric, log)
    e = ev(res)
    assert e["E2"] is not None
    assert e["E3"] is None and e["E5"] is None and e["E6"] is None
    assert item(res, "X1")["points"] == 0 and res["total"] <= 15


def test_tv1_one_sided_push(rubric):
    """Thumb, fingers and palm all on the remote's near side face (the same side of its centre): no opposition, so
    no r_hold: no E2 / E3 / valid press, even though the (scripted) remote rises."""
    log = _copy(tv_remote_log())
    y = -W_ / 2
    for l in RIGHT_THUMB:
        _set_points(log, l, lambda t: [0.02, y, 0.011])
    for k, l in enumerate(RIGHT_FINGERS):
        _set_points(log, l, lambda t, k=k: [0.01 + 0.002 * k, y, 0.008])
    _set_points(log, "RightHand", lambda t: [0.015, y, 0.011])
    res = evaluate(rubric, log)
    e = ev(res)
    assert e["E2"] is None and e["E3"] is None and e["E5"] is None and e["E6"] is None
    assert res["total"] <= 10


def test_tv1_same_face_opposite_ends_is_not_a_hold(rubric):
    """CHOICE TV-1a (was a strict xfail under TV-1): two contacts on the SAME side face at opposite ends of the remote
    have opposite centre offsets but parallel surface normals: not a hold."""
    log = _copy(tv_remote_log())
    y = -W_ / 2
    for l in RIGHT_THUMB:
        _set_points(log, l, lambda t: [0.07, y, 0.011])
    for l in RIGHT_FINGERS:
        _set_points(log, l, lambda t: [-0.07, y, 0.011])
    _set_points(log, "RightHand", lambda t: [0.0, y, 0.011])
    res = evaluate(rubric, log)
    assert ev(res)["E2"] is None


def test_tv1_lateral_grip_lift(rubric):
    """The flat family's lateral pinch: the thumb on the near top edge, the fingers on the far side face, low at the grasp (the slab
    grip holds before the lift) and creeping up during the carry: E3 fires (r_hold); C1 keeps only its 2 points.
    TV-1a: when the thumb leaves the edge for the button (top face, normal up) the remaining pair no longer opposes
    the fingers on the side face (normals 90 deg apart), so the press is not a held press: no E5 (the lateral grip has
    no free digit for the button, results/tv_remote/README.md)."""
    log = _copy(tv_remote_log())
    t_lift = 2.6
    for l in RIGHT_THUMB:
        _set_points(log, l, lambda t: [0.03, -W_ / 2 + 0.004, 0.018])
    for k, l in enumerate(RIGHT_FINGERS):
        _set_points(log, l, lambda t, k=k: [-0.005 - 0.003 * k, W_ / 2, 0.009 if t < t_lift else 0.015])
    log = _drop(log, ["RightHand"])
    res = evaluate(rubric, log)
    e = ev(res)
    assert e["E2"] is not None and e["E3"] is not None
    assert e["E5"] is None and e["E6"] is None                    # TV-1a: thumb on the button + fingers on a side face
    c1 = item(res, "C1")
    assert c1["score"] == pytest.approx(2 / 7, abs=0.02), c1["note"]
    assert "before the lift" in c1["note"]


def test_tv1_lateral_grip_never_slab_loses_all_c1(rubric):
    """The same lateral grip with the fingers high from the start: E3 still fires, C1 = 0 (no slab grip at all)."""
    log = _copy(tv_remote_log())
    for l in RIGHT_THUMB:
        _set_points(log, l, lambda t: [0.03, -W_ / 2 + 0.004, 0.018])
    for k, l in enumerate(RIGHT_FINGERS):
        _set_points(log, l, lambda t, k=k: [-0.005 - 0.003 * k, W_ / 2, 0.015])
    log = _drop(log, ["RightHand"])
    res = evaluate(rubric, log)
    assert ev(res)["E3"] is not None
    assert item(res, "C1")["points"] == 0


def test_tv1_cradle_lift(rubric, ideal):
    """The cradle / slab grip without the palm (thumb on the top face, fingers on the lower sides): E3 and full C1."""
    log = _drop(_copy(tv_remote_log()), ["RightHand"])
    res = evaluate(rubric, log)
    e = ev(res)
    assert e["E3"] is not None and e["E6"] is not None
    assert item(res, "C1")["score"] == pytest.approx(1.0)
    assert res["total"] >= 95


# ---- CHOICE TV-1a / TV-2 (2026-11-14) ----
def test_tv1a_end_to_end_pinch_is_a_hold(rubric):
    """Thumb on one end face, a finger on the other (normals antiparallel): a legitimate pinch, E2 / E3 fire."""
    log = _copy(tv_remote_log())
    from fixtures.synth_tv_remote import L_
    for l in RIGHT_THUMB:
        _set_points(log, l, lambda t: [L_ / 2, 0.0, H_ / 2])
    for l in RIGHT_FINGERS:
        _set_points(log, l, lambda t: [-L_ / 2, 0.0, H_ / 2])
    log = _drop(log, ["RightHand"])
    res = evaluate(rubric, log)
    assert ev(res)["E2"] is not None and ev(res)["E3"] is not None


def test_tv1a_thumb_on_top_finger_mid_side_is_not_a_hold(rubric):
    """Thumb on the top face, the fingers mid-height on the far side face: normals 90 deg apart (< 100): no hold."""
    log = _copy(tv_remote_log())
    for l in RIGHT_THUMB:
        _set_points(log, l, lambda t: [0.03, 0.0, H_])
    for l in RIGHT_FINGERS:
        _set_points(log, l, lambda t: [-0.01, W_ / 2, H_ / 2])
    log = _drop(log, ["RightHand"])
    assert ev(evaluate(rubric, log))["E2"] is None


def _set_down_wobble(log, t0, dur, amp_rad):
    """The remote rocks about its own vertical axis for `dur` after touching down at t0 (still on the table, not yet
    stationary): the set-down's settling, which delays E7."""
    A = log.arrays
    ri = log.meta["object_names"].index("remote")
    t = A["t"]
    m = (t >= t0) & (t < t0 + dur)
    ang = np.where(m, amp_rad * np.sin(2 * np.pi * (t - t0) / dur * 2) * (1 - (t - t0) / dur), 0.0)
    rot = np.array([S.qaxis([0, 0, 1.0], a) for a in ang])
    A["obj_quat"][:, ri] = S.qmul(A["obj_quat"][:, ri].astype(float), rot).astype(np.float32)
    return log


def test_tv2_set_down_settling_is_not_a_table_touch(rubric, ideal):
    """A 0.25 s settling rock after the touchdown delays E7: the trailing touchdown run is excluded (TV-2), so X2
    keeps both halves (the old rule counted ~15 frames of table contact: > 1 %)."""
    log = _set_down_wobble(_copy(tv_remote_log()), 5.95, 0.25, 0.08)
    res = evaluate(rubric, log)
    e7_ideal, e7 = ev(ideal)["E7"], ev(res)["E7"]
    assert e7 is not None and e7 > e7_ideal + 8
    assert item(res, "X2")["points"] == pytest.approx(5.0), item(res, "X2")["note"]


def test_tv2_dragged_along_the_table_still_loses_x2(rubric):
    """Held, lowered onto the table and dragged 5 cm along it before stopping: the drag frames are > 1 cm from the
    set-down spot, so they still count as table touches while held: X2 loses its table half."""
    log = _copy(tv_remote_log())
    A = log.arrays
    ri = log.meta["object_names"].index("remote")
    t = A["t"]
    m = (t >= 5.95) & (t < 6.20)
    u = np.clip((t - 5.95) / 0.25, 0, 1)
    A["obj_pos"][:, ri, 0] += np.where(t >= 5.95, 0.05 * u, 0.0).astype(np.float32)
    res = evaluate(rubric, log)
    x2 = item(res, "X2")
    assert ev(res)["E7"] is not None
    assert x2["points"] == pytest.approx(2.5), x2["note"]
    assert m.any()

