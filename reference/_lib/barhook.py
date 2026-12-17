"""barhook: overhand hook of a horizontal bar handle with a narrow finger gap, pull along a bottom-hinged door's arc, let go
(2026-11-25). Opt-in, plan-local. Defaults = the dishwasher door of unload_glasses v3 /
load_plate_dishwasher v4 (bar axis y -0.086 z 0.785, 27 mm gap); knobs are UG_* environment variables.

`door_steps()` -> Steps (lanes R_hand / body / R / w): hand shaped with a steep palm (70 deg) and per-finger MCP offsets (DMCP) that
put the four fingertips in ONE row (the knuckle arc otherwise spreads them 8-18 mm across the gap); standbend.Bend; a wbsweep pre-pose;
TipServo of the MEASURED middle fingertip to above the gap (<= 1 mm), descent that stops on first contact force; curl (wrap); pull with
the wrist carried and turned with the bar; fingers straightened BEFORE the hand leaves radially along the leaf; Unbend.
Measured (dev runs, not official): insertion contact <= 2 N; latch released with 48 N peak on one finger
link; door 16.5 deg hand-on, then it FALLS to 90 deg in ~0.9 s (not a controlled lowering: the bar leaves the arm's reach past ~17 deg
from the task stance); stance margin >= 27 mm. Do not push the knuckles below the bar top (15 mm palm capsules wedged in the gap:
63 N, and 1100 N when the hand did not turn with the door).
"""
from __future__ import annotations

import math
import os

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Step

from . import standbend as SB
from . import wbsweep as WS
from .drawer_door import hand_force_on
from .tipservo import TipServo

E = lambda k, d: os.environ.get(k, d)
F = lambda k, d: float(E(k, d))
V = lambda k, d: np.array([float(x) for x in E(k, d).split(",")])
STAGE = E("UG_STAGE", "door")
STAGES = ["ins", "pull", "lower", "door"]
upto = lambda s: STAGES.index(STAGE) >= STAGES.index(s)

DOOR_X = F("UG_DX", "0.26")              # middle fingertip's station along the bar (bar x 0.20..0.60, posts at the ends)
BAR0 = np.array([0.0, -0.086, 0.785])    # bar axis, door closed (v3: door_bar_offset 0.036); face y -0.05
GAP_Y = F("UG_GY", "-0.0635")            # middle of the 27 mm gap between the bar and the door face
TILT = math.radians(F("UG_TILT", "70"))  # palm tilt below horizontal (fingers' base direction)
INS_Q = {"mcp": F("UG_IMCP", "0.35"), "curl": F("UG_ICURL", "0.05")}
DMCP = dict(zip(("index", "middle", "ring", "little"), V("UG_DMCP", "-0.145,0,-0.145,-0.4")))   # knuckle arc: tips into one row (in y)
WRAP_Q = {"mcp": F("UG_WMCP", "0.35"), "curl": F("UG_WCURL", "1.2"), "row": F("UG_WROW", "1.0")}
THUMB = {"thumb_cmc_flex": 0.0, "thumb_cmc_abd": -0.3, "thumb_cmc_opp": 0.0, "thumb_mcp_flex": 0.2, "thumb_ip_flex": 0.2}
Z_OVER, Z_IN = F("UG_ZOV", "0.045"), F("UG_ZIN", "-0.018")      # middle tip above / below the bar axis
PARTS = ("dw_door", "dw_door_leaf", "dw")


def hq(q, side="R"):
    o = {}
    for f in ("index", "middle", "ring", "little"):
        o[f"{side}_{f}_mcp_flex"] = q["mcp"] + DMCP[f] * q.get("row", 1.0)
        o[f"{side}_{f}_curl"] = q["curl"]
    for k, v in {**THUMB, **{k: v for k, v in q.items() if k.startswith("thumb")}}.items():
        o[f"{side}_{k}"] = v
    return o


def piv(ctx):
    return np.asarray(ctx.info["constants"]["objects"]["dw_door"]["joint"]["pivot_world"], float)


def rot(q):
    c, s = math.cos(q), math.sin(q)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def on_door(ctx, p_closed, q):
    """A point given in the door-closed world frame, carried with the door to angle q (rad)."""
    pv = piv(ctx)
    pv = np.array([0.0, pv[1], pv[2]])
    return pv + rot(q) @ (np.asarray(p_closed, float) - pv)


def door_q(ctx):
    return float(ctx.obs["extra"]["dw_door_q"])


def wrist_R(tilt=TILT):
    f = np.array([0.0, math.cos(tilt), -math.sin(tilt)])
    n = np.array([0.0, -math.sin(tilt), -math.cos(tilt)])
    return np.column_stack([-f, np.cross(n, f), -n])


def meas(ctx, body):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
    return k.body_pose(body)


def tip_loc(ctx):
    W, T = meas(ctx, "RightHand"), meas(ctx, "RightHandMiddle4")
    return W.R.T @ (T.p - W.p)


def force(ctx):
    return hand_force_on(ctx, "R", PARTS)


class HandQ(WS.HandTo):
    """HandTo with explicit actuator targets."""

    def start(self, ctx):
        self.goal = dict(self.q)
        self.q0 = {k: float(ctx.cmd.targets[ctx.cmd.index[k]]) for k in self.goal}
        self.t0 = float(ctx.t)


class Wait(Skill):
    claims, name = (), "wait"

    def __init__(self, T):
        self.T, self.timeout_s = float(T), float(T) + 1.0

    def start(self, ctx):
        self.t0 = float(ctx.t)

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


class Say(Skill):
    claims, timeout_s = (), 1.0

    def __init__(self, tag, key=None):
        self.tag, self.key, self.name = tag, key, f"say_{tag}"

    def start(self, ctx):
        pass

    def step(self, ctx):
        if self.key:
            ctx.blackboard[self.key] = True
        W = meas(ctx, "RightHand")
        tips = " ".join(f"{n[0]}{np.round(meas(ctx, 'RightHand' + n).p * 1e3).astype(int).tolist()}" for n in ("Index4", "Middle4", "Ring4", "Pinky4"))
        print(f"SAY {self.tag} t {ctx.t:.2f} dq {math.degrees(door_q(ctx)):.1f} F {force(ctx):.1f} wrist {np.round(W.p * 1e3).astype(int).tolist()} "
              f"fing {np.round(-W.R[:, 0], 2).tolist()} {tips}", flush=True)
        return Status.DONE


def pre_knots(ctx):
    """WB pre-pose: palm point so the fingertips hang ~6 cm above and 3 cm in front of the gap."""
    p = np.array([DOOR_X, GAP_Y, BAR0[2]]) + V("UG_PRE", "0,-0.05,0.13")
    t = TILT
    return p, {"fingers": [0.0, math.cos(t), -math.sin(t)], "normal": [0.0, -math.sin(t), -math.cos(t)]}


def door_steps():
    S = []
    S.append(Step("dh_pre", HandQ("R", hq(INS_Q), T=1.0, name="dh_pre"), lane="R_hand", until=WS.flag("pre_done")))
    S.append(Step("d_bend", SB.Bend(F("UG_SP", "10"), F("UG_KN", "28"), T=F("UG_TB", "2.2")), lane="body"))
    S.append(Step("d_down", WS.WB("R", lambda c: ([], *pre_knots(c)), F("UG_TD", "2.2"), "d_down", arm_only=True, corr=2, settle=0.2),
                  lane="body", after="d_bend"))
    S.append(Step("s_pre", Say("pre", "pre_done"), lane="w", after="d_down"))
    tgt = lambda dz: np.array([DOOR_X, GAP_Y, BAR0[2] + dz])
    S.append(Step("t_over", TipServo("R", lambda c: [{"p": tgt(Z_OVER), "R": wrist_R(), "T": 1.2, "servo": 3, "Tf": 0.35}], tip_loc, hq(INS_Q),
                                     tol_mm=2.0, name="t_over"), lane="R", after="s_pre"))
    S.append(Step("s_over", Say("over"), lane="w", after="t_over"))
    S.append(Step("t_ins", TipServo("R", lambda c: [{"p": tgt(Z_IN), "R": wrist_R(), "T": F("UG_TINS", "1.2"), "servo": 0}], tip_loc, hq(INS_Q),
                                    until=lambda c: force(c) > F("UG_FSTOP", "6"), name="t_ins"), lane="R", after="s_over"))
    S.append(Step("s_ins", Say("ins"), lane="w", after="t_ins"))
    if not upto("pull"):
        return S
    # wrap the fingers under the bar (wrist held), then pull along the door's arc
    hold = lambda c: [{"p": meas(c, "RightHandMiddle4").p, "R": meas(c, "RightHand").R, "T": F("UG_TW", "0.7"), "servo": 0}]
    S.append(Step("t_wrap", TipServo("R", hold, tip_loc, hq(WRAP_Q), name="t_wrap"), lane="R", after="s_ins"))
    S.append(Step("s_wrap", Say("wrap"), lane="w", after="t_wrap"))

    def arc(q1d, n, T, k=F("UG_ROTK", "1")):
        """Wrist carried with the bar axis (the wrapped bar is an axle); hand turned by k x the door's turn."""
        def fn(c):
            q0 = door_q(c)
            W = meas(c, "RightHand")
            bar = lambda q: on_door(c, np.array([DOOR_X, BAR0[1], BAR0[2]]), q)
            qs = np.linspace(q0, math.radians(q1d), n + 1)[1:]
            return [{"p": bar(q) + rot(k * (q - q0)) @ (W.p - bar(q0)), "R": rot(k * (q - q0)) @ W.R, "T": T / n, "servo": 0} for q in qs]
        return fn
    S.append(Step("t_pull", TipServo("R", arc(F("UG_DPULL", "14"), 4, F("UG_TP", "3.0")), np.zeros(3), hq(WRAP_Q), name="t_pull"),
                  lane="R", after="s_wrap"))
    S.append(Step("s_pull", Say("pull"), lane="w", after="t_pull"))
    if STAGE == "pull":
        return S
    if STAGE == "door":      # let go: fingers straight, hand out of the gap along the leaf (radially), the door falls open
        def out(c):
            q, W = door_q(c), meas(c, "RightHand")
            return [{"p": W.p + F("UG_OUT", "0.17") * np.array([0.0, -math.sin(q), math.cos(q)]), "R": W.R, "T": F("UG_TREL", "0.8"), "servo": 0}]
        S.append(Step("t_open", TipServo("R", lambda c: [{"p": meas(c, "RightHand").p, "R": meas(c, "RightHand").R, "T": F("UG_TOPEN", "0.5"), "servo": 0}],
                                         np.zeros(3), hq(INS_Q), name="t_open"), lane="R", after="s_pull"))
        S.append(Step("t_rel", TipServo("R", out, np.zeros(3), hq(INS_Q), name="t_rel"), lane="R", after="t_open"))
        S.append(Step("s_rel", Say("rel"), lane="w", after="t_rel"))
        S.append(Step("w_fall", Wait(F("UG_TFALL", "2.5")), lane="w", after="s_rel"))
        S.append(Step("s_fall", Say("fall"), lane="w", after="w_fall"))
        S.append(Step("d_unbend", SB.Unbend(T=2.2), lane="body", after="s_rel"))
        return S
    S.append(Step("t_low", TipServo("R", arc(F("UG_QLOW", "50"), int(F("UG_NLOW", "12")), F("UG_TLOW", "6.0")), np.zeros(3), hq(WRAP_Q), name="t_low"),
                  lane="R", after="s_pull"))
    S.append(Step("s_low", Say("low"), lane="w", after="t_low"))
    return S
