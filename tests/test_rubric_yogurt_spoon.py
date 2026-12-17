"""open_envelope rubric (ADL-022; pending_physics) on synthetic logs (tasks/yogurt_spoon/fakes.py): do-nothing ~0,
scripted success >= 95, the EXPLOITS table (the recurring holes, targeted manner failures), and speed. No simulator."""
import pytest

from hoigenbench.taskkit.testing import TaskTests

T = TaskTests("yogurt_spoon")


def test_structure():
    T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=7,
                gated={"M6", "C1", "C2", "C3", "C5"}, progress={"M2", "M5", "C4"})


def test_do_nothing():
    T.do_nothing()


def test_success():
    T.success()


@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name):
    T.exploit(name)


def test_fast():
    T.fast()


# 2026-12-10: E4 ignores the hinged root strip (attached at the far rim by design); every other strip must be off.
def _e4_with_strips(over_idx):
    """The scripted success with, from E3 on, the given strips' centres moved flat over the opening (cup frame -x side)."""
    import importlib.util
    import sys
    import numpy as np
    from hoigenbench.rubric.engine import Context
    from hoigenbench.taskkit import rubric as K
    sys.path.insert(0, "tasks/yogurt_spoon")
    import fakes as FK
    sp = importlib.util.spec_from_file_location("ys_rubric_t", "tasks/yogurt_spoon/rubric.py")
    R = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(R)
    log = FK.success_log()
    c0 = Context(log, R.build_rubric())
    f3 = c0.event("E3")
    a = log.arrays["extra/lid_strips"]
    P = np.asarray(a, float).reshape(len(a), -1, 3).copy()
    pc, _ = K.obj_pose(c0, "cup")
    w = float(FK.constants()["objects"]["lid"]["strip_w"])
    for k in over_idx:                       # strip k lying flat on the far rim, inside the mouth (r < 35.5 mm)
        n = P.shape[1]
        P[f3:, k] = pc[f3:] + np.array([-0.0395 + (n - 1 - k + 0.5) * w, 0.0, FK.RIM + 0.001])
    log.arrays["extra/lid_strips"] = P.reshape(np.shape(a))
    return Context(log, R.build_rubric()).event("E4")


def test_e4_root_strip_over_rim_passes():
    assert _e4_with_strips([]) is not None          # the lid laid back
    assert _e4_with_strips([5]) is not None         # only the hinged root strip lies flat on the far rim


def test_e4_lid_back_over_opening_fails():
    assert _e4_with_strips([5, 4]) is None          # root + the next strip lying back over the opening
