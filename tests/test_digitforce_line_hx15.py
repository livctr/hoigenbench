"""DigitForce's thumb-line depth under a binding rate cap. Paired: the legacy sum (line_cap_fix False)
against the default fix. Cheap: no simulation (a stub context with a measured posture)."""
from types import SimpleNamespace

import numpy as np

from hoigenbench.skills.slab import DigitForce

NAMES = ["R_thumb_cmc_abd", "R_thumb_cmc_flex", "R_thumb_mcp_flex", "R_thumb_ip_flex"]


def _df(max_rate, fix=True):
    df = DigitForce.__new__(DigitForce)
    DigitForce.__init__(df, None, "R", thumb_vec=(("thumb_cmc_flex", 0.5),), k_i=0.6)
    depths = np.array([-0.004, -0.002, 0.0, 0.002, 0.004, 0.006])
    sols = np.outer(depths, np.ones(len(NAMES)))            # joint value = depth: easy to read back
    df.line = (depths, sols, list(NAMES))
    df.max_rate = max_rate
    df.line_cap_fix = fix
    df.set_goal("thumb", 5.0)
    return df


def _ctx():
    qm = {n: 0.0 for n in NAMES}
    hand = SimpleNamespace(measured=lambda obs: qm)
    return SimpleNamespace(dt=1.0 / 60.0, hands={"R": hand}, obs={})


def _depth_after(df, F_thumb, ticks=30):
    ctx = _ctx()
    for _ in range(ticks):
        df.targets(ctx, {"thumb": F_thumb}, {n: 0.0 for n in NAMES})
    return df.off["thumb"]


def test_capped_line_moves_with_the_error():
    # error +5 N (thumb under its goal): the depth must go INTO the face (+); the legacy sum went out (-)
    legacy = _depth_after(_df(0.8, fix=False), 0.0)
    fixed = _depth_after(_df(0.8, fix=True), 0.0)
    assert legacy < 0.0
    assert fixed > 0.0
    dt = 1.0 / 60.0
    assert abs(fixed - 30 * 0.8 * dt * (0.0015 / 0.6)) < 1e-12     # capped step x k_i_line / k_i
    # error -5 N (pressing too hard): the depth must back out (-)
    assert _depth_after(_df(0.8, fix=True), 10.0) < 0.0
    assert _depth_after(_df(0.8, fix=False), 10.0) > 0.0


def test_uncapped_line_is_bit_identical_to_legacy():
    for mr in (None, 0.8):                         # e = 1 N: under the cap (0.6 x 1 < 0.8)
        a, b = _df(mr, fix=False), _df(mr, fix=True)
        for F in (4.0, 4.2, 3.9, 4.5):
            ctx = _ctx()
            qa = a.targets(ctx, {"thumb": F}, {n: 0.0 for n in NAMES})
            qb = b.targets(ctx, {"thumb": F}, {n: 0.0 for n in NAMES})
            assert a.off["thumb"] == b.off["thumb"]
            assert qa == qb
    big = _df(None, fix=True)                      # no cap at all: a large error takes the legacy path too
    ref = _df(None, fix=False)
    assert _depth_after(big, 0.0, 5) == _depth_after(ref, 0.0, 5)
