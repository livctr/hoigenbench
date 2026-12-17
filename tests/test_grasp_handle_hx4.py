"""The lever-tip force drive's target ramp (handle_tip lt_fd_ramp) is opt-in and bounded by the derived
pinch band; LowReach's iterative correction (corr_iters) is opt-in (no simulation)."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

from hoigenbench.grasp.families import handle_tip as HT
from hoigenbench.skills import standing as SS


def test_ramp_is_opt_in_and_off_returns_the_fixed_target():
    assert HT.LT_TUNE["lt_fd_ramp"] is False
    a = HT.LeverTipForceActuate.__new__(HT.LeverTipForceActuate)
    a.T = HT.tune_lt({"lt_force_drive": True})
    assert a._target(SimpleNamespace(dt=1 / 60), 0.0, 6.0) == a.T["lt_fd_F_N"]


def _ramp_actuator(r=0.079, sg=1.0):
    a = HT.LeverTipForceActuate.__new__(HT.LeverTipForceActuate)
    a.T = HT.tune_lt({"lt_force_drive": True, "lt_fd_ramp": True})
    a.name, a.side, a.obj, a.fd_sg, a.fd_r = "act", "R", "lever", sg, r
    a.fd_Ft, a.fd_vq, a.fd_still, a.fd_qp, a.fd_ramped = a.T["lt_fd_F_N"], 0.0, 0.0, None, 0.0
    a.fd_Freq = a.T["lt_fd_tau_lift_Nm"] / r
    a.fd_Fcap = max(a.fd_Ft, a.T["lt_fd_band_hi"] * a.fd_Freq - a.T["lt_fd_free_N"])
    return a


def test_ramp_rises_while_still_to_the_band_cap_and_falls_back_when_moving():
    a = _ramp_actuator()
    marks = []
    ctx = SimpleNamespace(dt=1 / 60, mark=lambda **kw: marks.append(kw))
    for _ in range(600):                                   # 10 s still at the target: rises, capped
        Ft = a._target(ctx, 0.01, a.fd_Ft)
    assert abs(Ft - a.fd_Fcap) < 1e-9 and Ft > a.T["lt_fd_F_N"]
    assert Ft <= a.T["lt_fd_band_hi"] * a.T["lt_fd_tau_lift_Nm"] / 0.079       # summed <= 3 x F_req
    assert any(m.get("event") == "fd_ramp" for m in marks)
    q = 0.01
    for _ in range(600):                                   # the lever moves on at 0.1 rad/s: back to the base
        q += 0.1 / 60
        Ft = a._target(ctx, q, Ft)
    assert abs(Ft - a.T["lt_fd_F_N"]) < 1e-9


def test_lowreach_iterative_correction_is_opt_in():
    sig = inspect.signature(SS.LowReach.__init__)
    assert sig.parameters["corr_iters"].default == 1 and sig.parameters["corr_clip"].default == 0.15
    lr = SS.LowReach("R", [0.0, 0.0, 0.5])
    assert lr.corr_iters == 1                              # the single capped step (step() unchanged)
    assert SS.Rise("R").corr_iters == 1
