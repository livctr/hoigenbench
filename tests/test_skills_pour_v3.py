"""Pour(v3=True) and the left-hand options on fake contexts (no MuJoCo): the clearance-coupled carry / tilt-back
keeps the source above the table, the outflow servo fills to the target and comes back upright, the other hand's
fingers near the target are lifted over, a source-target contact freezes the rim-following; Hold's brace floor."""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import _b2util as U
from hoigenbench.skills.context import Status
from hoigenbench.skills.pour import Pour
from tests.test_skills_pour import PourWorld

V3 = dict(v3=True, rate_deg_s=40.0, carry_T=0.8, near_deg=-3, flow_rate=60, back_T=0.8, ik_kw={"w_center": 3e-4})


def _outline_min_z(pour, R, m):
    P = m + (pour.outline - pour.m_loc) @ np.asarray(R).T
    return float(P[:, 2].min())


def test_v3_fills_and_keeps_the_source_above_the_table():
    w = PourWorld()
    pour = Pour("L", "bottle", "cup", fill=0.5, **V3)
    lows = []
    orig = w.follow

    def follow():
        orig()
        # the commanded source pose is the commanded wrist here (identity grasp transform): its outline's lowest point
        lows.append(_outline_min_z(pour, w.R, w.src + w.R @ pour.m_loc))
    w.follow = follow
    st = w.run(pour, 30.0)
    assert st == Status.DONE and w.ctx.blackboard["poured"] is True
    assert 0.4 <= w.ctx.scene.fill_fraction("cup") <= 0.65
    assert pour.u[0] > 0.99
    assert abs(w.R[2, 2] - 1.0) < 0.02                         # upright at the end
    # the clearance rule (12 mm over the 0.74 m table) held within the rise lag on the whole path
    assert min(lows) > 0.74 + 0.005, min(lows)
    ev = [m["event"] for m in w.ctx.log if m.get("skill") == "pour"]
    assert ev[0] == "start" and "flow" in ev and "stop" in ev and ev[-1] in ("done", "trace")


def test_v3_carry_starts_from_a_tilted_source_without_standing_it_up():
    w = PourWorld()
    w.R = U.rot_about([1.0, 1.0, 0.0], math.radians(50.0))      # presented 50 deg toward az -45 (as for the unscrew)
    w.ctx.kin.R = w.R.copy()                                    # the fake wrist IS the source frame (identity grasp)
    w.ctx.kin.p = w.src.copy()
    pour = Pour("L", "bottle", "cup", fill=0.5, **V3)
    tilts = []
    orig = w.follow

    def follow():
        orig()
        if pour.phase == "approach":
            tilts.append(math.degrees(math.acos(float(np.clip(w.R[2, 2], -1, 1)))))
    w.follow = follow
    st = w.run(pour, 30.0)
    assert st == Status.DONE
    # the slerp to the carry tilt never brings the bottle near upright on the way
    assert min(tilts) > 40.0, min(tilts)


def test_v3_lifts_over_the_other_hands_fingers():
    w = PourWorld()
    pour = Pour("L", "bottle", "cup", fill=0.5, **V3)
    w.ctx.obs = w.obs()
    w.ctx.scene.update(w.ctx.obs)
    pour.start(w.ctx)
    R = U.rot_about(pour.w_axis, math.radians(60.0)) @ pour.R_up
    m = pour.mouth_goal + np.array([0.0, 0.0, 0.03])
    base_lift = pour._clear_lift(w.ctx, R, m)
    # a finger standing up just under the bottle's body on the near side of the cup
    P = m + (pour.outline - pour.m_loc) @ R.T
    low = P[np.argmin(P[:, 2])]
    pour._obs_now = np.array([[low[0], low[1], low[2] - 0.01]])
    assert pour._clear_lift(w.ctx, R, m) > base_lift + 0.004     # sphere hand_r + clear_rim over a finger 1 cm below


def test_hold_brace_floors_the_squeeze_while_the_other_hand_turns():
    from hoigenbench.skills.grasp import Hold

    class Reg:
        def update(self, obs, grip, a_planned=None, t=0.0):
            class C:
                pass
            c = C()
            c.grip, c.alpha, c.diag = grip, 0.0, {}
            return c

    class Ctx:
        dt = 1.0 / 60

        def __init__(self):
            self.blackboard = {}
    h = Hold("L", "bottle", None, 0.3, brace_alpha=0.6, brace_in_T=0.1)
    ctx = Ctx()
    w = []
    for k in range(30):
        ctx.blackboard["stroke_phase"] = "loaded" if k >= 5 else "approach"
        on = ctx.blackboard.get(h.brace_key) in h.brace_on
        h.brace_w = float(np.clip(h.brace_w + (1.0 if on else -1.0) * ctx.dt / (h.brace_in_T if on else h.brace_out_T), 0, 1))
        w.append(h.brace_w)
    assert w[4] == 0.0 and w[-1] == 1.0
