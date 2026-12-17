"""hoigenbench.skills.hinge.HingePushLetGo opt-ins (G7): `relieve` and `stall_s` default to off, so
the old behaviour is unchanged (no simulation)."""
import inspect

from hoigenbench.skills import hinge


def test_push_letgo_optins_default_off():
    sig = inspect.signature(hinge.HingePushLetGo.__init__)
    assert sig.parameters["relieve"].default is None
    assert sig.parameters["stall_s"].default is None
    sk = hinge.HingePushLetGo("R", "door", parts=("door",))
    assert sk.relieve is None and sk.stall_s is None
    assert sk.relieve_v > 0 and sk.stall_deg > 0


def test_push_letgo_optins_stored():
    sk = hinge.HingePushLetGo("R", "door", relieve=0.03, relieve_v=0.2, stall_s=1.0, stall_deg=0.8,
                              lead_max=0.14)
    assert (sk.relieve, sk.relieve_v, sk.stall_s, sk.stall_deg) == (0.03, 0.2, 1.0, 0.8)
    assert sk.reg_kw == {"lead_max": 0.14}          # the regulator's keywords still pass through
