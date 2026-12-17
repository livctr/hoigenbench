"""Reference-plan gaps G1-G3 and the planners' self-collision opt-ins. No simulation."""
import inspect
from types import SimpleNamespace

import numpy as np

from hoigenbench.skills import button as B
from hoigenbench.skills import kin as K
from hoigenbench.skills import reach as RC
from hoigenbench.skills import standing as SS


def test_reach_new_options_defaults():
    sig = inspect.signature(RC.Reach.__init__).parameters
    assert sig["tilt_ref"].default == "auto"            # G1: mounted targets judged by their tilt change (default)
    assert sig["choose_restarts"].default is False      # G3 opt-in
    r = RC.Reach("R", lambda c: None)
    assert r.tilt_ref == "auto" and r.choose_restarts is False


def test_keep_outs_mounted_default_capsule():
    sig = inspect.signature(K.KinModel.default_keep_outs if hasattr(K, "KinModel") else
                            [v for v in vars(K).values() if inspect.isclass(v) and hasattr(v, "default_keep_outs")][0].default_keep_outs)
    assert sig.parameters["mounted"].default == "capsule"   # G2 opt-in ("geom")


def test_mounted_without_model_is_false():
    ctx = SimpleNamespace(kin=None, info={})
    assert RC.mounted(ctx, "outlet") is False
    assert RC.mounted(SimpleNamespace(kin=SimpleNamespace(m=None), info={}), "x") is False


def test_button_module_surface():
    q = B.point_q("R")
    assert q["R_index_curl"] == 0.10 and all(k.startswith("R_") for k in q)
    assert B.tip_site("L") == "LeftHandIndexEnd"
    ctx = SimpleNamespace(obs={"contacts": [{"a": "RightHandIndex3", "b": "outlet_reset", "force": 4.0},
                                            {"a": "outlet", "b": "RightHandIndex3", "force": 2.5},
                                            {"a": "LeftHand", "b": "outlet_reset", "force": 9.0}]})
    assert B.part_force(ctx, "R", "outlet_reset") == 4.0
    assert B.part_force(ctx, "R", ("outlet_reset", "outlet")) == 6.5
    jr = inspect.signature(B.JointReach.__init__).parameters
    assert jr["selfcol"].default is None and jr["mounted"].default == "geom"
    bp = B.ButtonPress("R", np.zeros(3), [-1.0, 0, 0], "outlet_reset")
    assert np.allclose(bp.nrm, [-1, 0, 0]) and bp.parts == ("outlet_reset",) and bp.claims == ("R_arm", "R_hand")


def test_low_planner_opt_ins_are_off_by_default():
    assert inspect.signature(SS.LowPosturePlanner.__init__).parameters["clear"].default is None
    src = inspect.getsource(SS.LowPosturePlanner.__init__)
    assert "names_more" in src and "i_more = 12 + len(self.names_x)" in src
