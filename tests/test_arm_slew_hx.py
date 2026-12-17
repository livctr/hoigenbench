"""ArmDriver command slew limit (opt-in). No simulation."""
from types import SimpleNamespace

import numpy as np

from hoigenbench.skills.reach import ArmDriver
from hoigenbench.skills import transport as TR


def test_defaults_off():
    assert ArmDriver.cmd_slew is None and ArmDriver.cmd_slew_deg is None
    c = TR.Carry("R", "obj", goal=lambda ctx: None)
    assert c.cmd_slew is None and c.cmd_slew_deg is None and c._slew_prev is None


def test_slew_factor():
    f = ArmDriver._slew_factor
    cap = 0.1 / 60.0
    # within the cap: untouched
    assert f(np.array([0, 0, 0.004]), np.array([0, 0, 0.0039]), cap) == 1.0
    # the measured case: a 13.8 mm step while the goal moved 2.5 mm -> scaled to goal + cap along the step
    a = f(np.array([0, 0, 0.0138]), np.array([0, 0, 0.0025]), cap)
    assert abs(a * 0.0138 - (0.0025 + cap)) < 1e-9
    # a step against the goal: frozen
    assert f(np.array([0, 0, -0.004]), np.array([0, 0, 0.004]), cap) == 0.0
    # no step: nothing to limit
    assert f(np.zeros(3), np.array([0, 0, 0.01]), cap) == 1.0
    # the result always keeps |a step - goal| <= cap when that is possible
    rng = np.random.default_rng(0)
    for _ in range(200):
        s, g = rng.normal(size=3) * 0.01, rng.normal(size=3) * 0.003
        a = f(s, g, cap)
        assert 0.0 <= a <= 1.0
        best = min(np.linalg.norm(x * s - g) for x in np.linspace(0, 1, 2001))
        if best <= cap * 0.999:
            assert np.linalg.norm(a * s - g) <= cap + 1e-9


def test_carry_restores_driver_option():
    drv = ArmDriver("R")
    ctx = SimpleNamespace(blackboard={"arm_R": drv})
    c = TR.Carry("R", "obj", goal=lambda ctx: None, cmd_slew=0.1)
    c._slew_prev = (TR._UNSET, TR._UNSET)                   # what start() records for a driver without the option
    drv.cmd_slew, drv.cmd_slew_deg = 0.1, None
    c.stop(ctx)
    assert "cmd_slew" not in drv.__dict__ and drv.cmd_slew is None and c._slew_prev is None
    drv.cmd_slew = 0.3                                     # a value set before the carry is put back
    c._slew_prev = (0.3, TR._UNSET)
    drv.cmd_slew = 0.1
    c.stop(ctx)
    assert drv.cmd_slew == 0.3
