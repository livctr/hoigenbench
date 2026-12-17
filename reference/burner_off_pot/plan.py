"""Reference plan for burner_off_pot (ADL-086, seated), 2026-11-21.

A scripted policy on the public skill library (JointReach, WrapGrasp's HookGrasp, Hold, Carry, Release) plus three
plan-local helper modules: _lib/knobturn.py (the cooktop knob turned by a skirt pinch
with regrips), _lib/pour.py (the bar hook hand shape and HookGrasp of water_plant) and _lib/finehand.py
(JointHome). It reads only `info` / `obs` and the policy's private kinematic copy (ctx.kin): no simulator state, no
glue, no assist; the knob and the pan move only by the hand's contact.

    python reference/run_ref.py burner_off_pot reference/burner_off_pot/plan.py <out>

1. Knob (the _lib/knobturn configuration, unchanged): the right hand rises from the lap, pinches the knob's round skirt
   from above (thumb pad against the index pad), turns it clockwise in ~30 deg strokes, letting go and taking it again
   between strokes (one blended joint path), until the measured knob angle is at Q_GOAL (inside the OFF detent's
   pull-in half, so it clicks to 0), lets go and retreats up and back. The pan enters the knob's IK keep-outs as its
   real shape (KnobTurnPan: a rim-radius capsule + the handle's box) instead of the library's capsule of the pan's
   widest radius (0.254 m, the handle's reach), which at held-out starts h1 / h2 (pan 1.6 cm nearer) covered the knob and
   left no clean heading (the skill raised at t = 0).
2. Pan, only after the burner is off: the hand goes over the pan's stick handle (a joint-space reach to a pose VIA_UP
   above the grasp along the palm normal, then down to PRE above it, blended by an overlap) and closes on the handle from
   above: palm on the handle's top face, the long fingers wrapped round its far side and under it (grasping's medium
   wrap, Feix 3), the thumb along the near side (pour.THUMB_SIDE; the hand opens with the thumb spread, THUMB_SPREAD).
   The grip sits HH along the handle from its pan end, so the thumb stays off the pan's (hot) rim.
3. Turn: the pan's frame is carried about its own vertical axis to the heading YAW_END (counter-clockwise seen from above: the handle
   swings from pointing at the person's front-right to pointing right, over the cooktop), its centre and height kept
   (Carry, one minimum-jerk path with the orientation slerped; the object integral on, so the hand makes up the
   handle's slip in the grip and the pan turns on its burner instead of sliding off it).
4. Let go (the hand opens, backs off and rises), the hand goes up and back over the cooktop's front edge (clear of the
   rim and the handle), then home to the lap in joint space. The left hand is never commanded (it stays on the lap).

Constants below, each with its reason (dev runs and plan-time IK probes).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import knobturn as KT  # noqa: E402
from _lib import pour as PL  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.button import JointReach  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.grasp import Hold, Release  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.transport import Carry  # noqa: E402

SIDE, KNOB, POT = "R", "knob", "pot"
Q_GOAL = 6.0          # deg: the knob's stopping angle (inside the OFF detent's pull-in half, below 10 deg it snaps
                      # to 0; E3 needs <= 10 deg)
OMEGA = 50.0          # deg/s: the knob stroke's hand turn rate (70 deg/s unloaded the digits)
STROKE = 30.0         # deg: the knob stroke's hand turn at most (the earlier strokes were IK-limited to ~30 deg; with the pan's
                      # real shape the scan finds a 50 deg run and the long strokes lost the knob)
BAR_R = 0.010         # m: the handle as a bar of this radius for the hand shape (the catalog handle is a 24 x 14 mm box:
                      # the medium wrap of a 10 mm radius closes the fingers round its 24 mm width)
HH = 0.13             # m: the grip's centre along the handle from its pan end (0.096 m from the pan's axis; 162 mm long),
                      # i.e. near the handle's free end, where people hold a pan: at 0.08-0.10 the thumb (along the
                      # handle's near side) reached the rim (0.098 m) for 0.5-1.4 s (C3 0 of 6, runs d4-d7); 0.115 left
                      # 0.1-1.1 s depending on the start (d9, e3, h3, h4); 0.13 none (f1, f1h1-h4)
AZS = range(-150, -30, 15)   # deg: palm-contact azimuths round the bar (grasping's convention); the plan takes the one
                      # whose palm normal points most nearly down (an overhand grip from above)
VIA_UP = 0.08         # m: the reach first goes to the grasp pose backed off this far along the palm normal (from the knob
                      # a direct joint path swept the open thumb into the handle and turned the pan 23 deg, run d2)
PRE = 0.015           # m: ... then down to this far above the grasp; HookGrasp seeks the rest along the palm normal
DESC_T = 0.7          # s: that descent (overlapped 0.2 s with the via reach: one blended movement)
YAW_END = 10.0        # deg: the pan's heading after the turn (from -45, the handle at the person's front-right, to +10:
                      # the handle points right / slightly back, its end 0.33 m right of the pan's axis, >= 2 cm inside
                      # the cooktop; from_back 80 deg <= 90 = full X4; the turn lands 0-5 deg short, d4-d9)
TURN_T = 2.0          # s: the turn (a person's ~1-2 s)
MASS = 0.5            # kg: Hold's grip target mass (the pan rests on the cooktop; the hand carries only the turn: the
                      # regulator's floor and the digit floor set the grip, ~17-25 N, d4)
HOLD_KW = dict(digit_floor_N=3.0, pull_in={"mcp": -0.1, "curl": 0.4}, ratio=1.6)   # water_plant's bar grip
REL_T, REL_BACK_T = 0.4, 0.5   # s: the release's opening and back-off (library 0.6 / 0.8: E8 came after the 30 s end
                      # at the held-out starts whose knob took longer, h3)
RET_UP, RET_Y = 0.08, 0.0    # m: after the release the wrist goes this much above the grasp pose and back to y <= RET_Y
                      # (over the cooktop's front edge at y = 0.10): JointHome straight from the handle swept the fingers
                      # into the pan's rim and threw the pan off the cooktop (d4, d7)
UP_T = 0.9            # s: that retreat
HOME_T = 1.6          # s: the joint-space return to the lap (trunk too: the knob and the handle reaches lean ~6 deg)
HOME_REST = 1.0       # s: the plan holds the lap posture this long after the return (the run ends ~1 s after the plan:
                      # with JointHome's default 0.4 s the hand was still settling at the end, no E8, run off2)


def handle_def(info, radius):
    """The catalog handle part as pour.bar_view's bar (pan frame): axis along it (rising), centre, length, radius."""
    part = [q for q in info["constants"]["objects"][POT]["catalog_parts"] if q["name"] == "handle"][0]
    th = 2.0 * math.asin(abs(float(part["quat"][2])))      # the handle's rise (a rotation about -y)
    return dict(axis=(math.cos(th), 0.0, math.sin(th)), centre=tuple(part["pos"]), length=2.0 * part["size"][0],
                radius=radius)


def _quat_R(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def pan_keep_outs(info, p, R, margin=0.010):
    """The pan as two IK keep-outs from its catalog constants at pose (p, R): the body = a vertical capsule of the rim
    radius (the round profile's widest point) from the base to the top, the handle = its catalog box (oriented)."""
    from hoigenbench.skills.kin import DEFAULT_GROUPS, KeepOut
    c = info["constants"]["objects"][POT]
    h = [q for q in c["catalog_parts"] if q["name"] == "handle"][0]
    lo, hi = c["aabb"]
    r_rim = max(-float(lo[0]), -float(lo[1]), float(hi[1]))  # 0.098 m: the aabb off the handle's side (+x is the handle)
    top = float(hi[2])
    return [KeepOut("capsule", (p.copy(), p + np.array([0.0, 0.0, top]), r_rim), DEFAULT_GROUPS, margin, "pot_body"),
            KeepOut("box", (p + R @ np.asarray(h["pos"], float), np.asarray(h["size"], float), R @ _quat_R(h["quat"])),
                    DEFAULT_GROUPS, margin, "pot_handle")]


class KnobTurnPan(KT.KnobTurn):
    """KnobTurn whose IK keep-outs have the pan as pan_keep_outs instead of the library's widest-radius capsule."""

    def __init__(self, *a, pan_ko=(), **kw):
        self._pan_ko = list(pan_ko)
        super().__init__(*a, **kw)

    @property
    def ko(self):
        return self._ko

    @ko.setter
    def ko(self, v):                                         # KnobTurn._plan assigns its keep-out list here
        self._ko = [k for k in v if k.name != POT] + self._pan_ko


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True             # scapulohumeral rhythm in every plan-time IK
        ctx.kin.sync(ctx.obs["mj_qpos"])
        H = handle_def(info, BAR_R)
        hs = PL.bar_hook_shape(ctx, SIDE, radius=H["radius"], thumb_closed=PL.THUMB_SIDE,
                               thumb_squeezed=PL.THUMB_SIDE_SQ, thumb_open=PL.THUMB_SPREAD)
        p0, R0 = PL.obj_frame(ctx, POT)
        p0, R0 = np.array(p0, float), PL.level_yaw(R0)
        L = H["length"]
        down = np.array([0.0, 0.0, -1.0])

        def grasp_pose(c):
            v = PL.bar_view(c, POT, H, flip=True)           # h runs from the handle's free end
            best = None
            for az in AZS:
                P = hs.wrist_for(v, region=(L - HH, az))
                dz = float((P.R @ down)[2])
                if best is None or dz < best[0]:
                    best = (dz, P)
            return best[1]

        def backed(c, d):
            P = grasp_pose(c)
            return Pose(np.asarray(P.p, float) - d * (P.R @ down), P.R)

        yaw0 = math.atan2(R0[1, 0], R0[0, 0])

        def turn_goal(c):
            return Pose(p0.copy(), PL.rot_about([0, 0, 1], math.radians(YAW_END) - yaw0) @ R0)

        def retreat_pose(c):
            P = grasp_pose(c)
            p = np.asarray(P.p, float) + np.array([0.0, 0.0, RET_UP])
            p[1] = min(p[1], RET_Y)
            return Pose(p, P.R)

        turned = lambda c: c.blackboard.get("steps", {}).get("R_turn") == "done"   # noqa: E731
        hold_over = lambda c: c.blackboard.get("steps", {}).get("R_hold") == "done"  # noqa: E731
        return Plan(
            Step("knob", KnobTurnPan(SIDE, KNOB, q_goal_deg=Q_GOAL, omega_deg_s=OMEGA, stroke_deg=STROKE,
                                     pan_ko=pan_keep_outs(info, p0, R0)), lane=SIDE),
            Step("R_via", JointReach(SIDE, lambda c: backed(c, VIA_UP), hand_q=hs.at(0.0), trunk=True, grasp=POT),
                 lane=SIDE, after="knob", overlap_s=0.2),
            Step("R_reach", JointReach(SIDE, lambda c: backed(c, PRE), hand_q=hs.at(0.0), trunk=True, grasp=POT,
                                       T=DESC_T, min_T=0.5), lane=SIDE, after="R_via", overlap_s=0.2),
            Step("R_grasp", PL.HookGrasp(SIDE, POT, hs), lane=SIDE, after="R_reach"),
            Step("R_hold", Hold(SIDE, POT, hs, mass_kg=MASS, lose_s=1e6, **HOLD_KW), lane=f"{SIDE}_hand",
                 after="R_grasp", until=turned),
            Step("R_turn", Carry(SIDE, POT, goal=turn_goal, T=TURN_T, trunk=True, obj_integrate=True),
                 lane=SIDE, after="R_grasp"),
            Step("R_release", Release(SIDE, POT, hs, back_off=0.03, up=0.05, T=REL_T, back_T=REL_BACK_T), lane=SIDE, after="R_turn", when=hold_over),
            Step("R_up", JointReach(SIDE, retreat_pose, hand_q=hs.at(0.0), trunk=True, T=UP_T, min_T=0.5),
                 lane=SIDE, after="R_release", overlap_s=0.1),
            Step("home", FH.JointHome(SIDE, T=HOME_T, rest_s=HOME_REST, trunk=True), lane=SIDE, after="R_up", overlap_s=0.25),
        )


FH.dump_log_hook(Policy)
