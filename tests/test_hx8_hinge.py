"""hoigenbench.skills.hinge: the coast model, the contact guard and the let-go regulator (no simulation)."""
import math
from types import SimpleNamespace

import numpy as np

from hoigenbench.skills import hinge

# open_lever_door's leaf: 13 kg, 0.813 x 0.035 m slab about its edge; hinge friction 0.4 N m, damping 0.2 N m s/rad
I_DOOR = 13.0 * (0.813 ** 2 + 0.035 ** 2) / 3.0
TF, B = 0.4, 0.2


def test_coast_travel_closed_form_and_inverse():
    # d(w0) = (I/b) [w0 - (tf/b) ln(1 + b w0 / tf)]
    w0 = 0.57
    d = hinge.coast_travel(w0, I_DOOR, TF, B)
    assert abs(d - (I_DOOR / B) * (w0 - (TF / B) * math.log1p(B * w0 / TF))) < 1e-12
    assert 0.9 < d < 1.1                                      # ~56 deg (RP2's h4: 16 -> 72 deg predicted)
    assert abs(hinge.coast_speed(d, I_DOOR, TF, B) - w0) < 1e-6
    # no damping: I w0^2 / (2 tf)
    assert abs(hinge.coast_travel(0.5, 2.0, 0.4, 0.0) - 2.0 * 0.25 / 0.8) < 1e-12
    assert hinge.coast_travel(0.0, I_DOOR, TF, B) == 0.0 and hinge.coast_speed(-1.0, I_DOOR, TF, B) == 0.0


def _ctx(t=0.0, contacts=(), margin=None, door_q=0.0):
    extra = {"door_q": door_q}
    if margin is not None:
        extra["stance_margin"] = margin
    c = {"objects": {"door": {"joint": {"type": "hinge", "axis_world": [0, 0, 1], "pivot_world": [-0.4, 0.0, 0.0],
                                         "range": [0.0, 1.658], "frictionloss": TF, "damping": B},
                               "leaf_mass": 13.0, "width": 0.813, "thickness": 0.035, "stop_deg": 95.0}}}
    return SimpleNamespace(t=t, dt=1 / 60, info={"constants": c, "object_names": ["door"]},
                           obs={"extra": extra, "contacts": list(contacts), "obj_quat": np.array([[1.0, 0, 0, 0]])})


def test_leaf_constants_and_speed():
    ctx = _ctx()
    lf = hinge.HingeLeaf(ctx, "door")
    assert abs(lf.inertia - I_DOOR) < 1e-12 and abs(lf.th_stop - math.radians(95.0)) < 1e-12
    for k in range(1, 40):                                    # the leaf turns at 0.5 rad/s
        lf.update(_ctx(t=k / 60, door_q=0.5 * k / 60))
    assert abs(lf.w - 0.5) < 0.01
    w = lf.letgo_speed(math.radians(88.0))
    assert abs(hinge.coast_travel(w, I_DOOR, TF, B) - (math.radians(88.0) - lf.th)) < 1e-6


def test_contact_guard_scale():
    g = hinge.ContactGuard("R", ("door",))
    hand = lambda f: [{"a": "RightHandIndex2", "b": "door", "force": f}]
    assert g.update(_ctx(contacts=hand(10.0), margin=0.05)) == 1.0
    assert g.update(_ctx(contacts=hand(50.0), margin=0.05)) == 0.0          # above the cap: hold
    assert g.update(_ctx(contacts=hand(105.0), margin=0.05)) < 0.0          # above the hard limit: back off
    assert 0.0 < g.update(_ctx(contacts=hand(5.0), margin=0.018)) < 1.0     # margin between hard and soft
    assert g.update(_ctx(contacts=hand(5.0), margin=0.005)) < 0.0
    assert g.update(_ctx(contacts=hand(5.0))) == 1.0                         # seated: no stance channel
    assert g.peak == 105.0 and abs(g.min_margin - 0.005) < 1e-12


def test_regulator_lets_go_at_the_needed_speed():
    lf = hinge.HingeLeaf(_ctx(), "door")
    reg = hinge.LetGoRegulator(lf, th_target=math.radians(88.0))
    th, w = 0.0, 0.0
    for k in range(1, 200):                                   # a leaf that accelerates at 2 rad/s^2
        w += 2.0 / 60
        th += w / 60
        reg.step(_ctx(t=k / 60, door_q=th), 1 / 60, 1.0)
        assert reg.th_cmd - lf.th <= reg.lead_max + 1e-9
        if reg.letgo:
            break
    assert reg.letgo and not reg.short
    assert lf.w >= reg.w_need and lf.th >= reg.th_min
    assert reg.w_need <= hinge.W_MAX


def test_guarded_progress_holds_and_backs_off():
    gp = hinge.GuardedProgress(T=1.0)
    for _ in range(30):
        gp.step(1 / 60, 1.0)
    u = gp.u
    assert abs(u - 0.5) < 1e-9
    gp.step(1 / 60, 0.0)
    assert gp.u == u                                            # hold
    gp.step(1 / 60, -1.0)
    assert gp.u < u and gp.n_back == 1                          # back off along the path
    for _ in range(200):
        gp.step(1 / 60, 1.0)
    assert gp.u == 1.0
