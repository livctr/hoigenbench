"""crack_egg reference plan (2026-11-24).
Roles: L opens the lid (index tip under the tab, up its arc) and later helps the split; R takes the egg by its top cap
(level 3-point pinch), lays it on the table (top toward +x: the crack fragment down), re-grasps it from above across
its belly on half B, taps the fragment on the bowl's left rim, holds it over the bowl; L's index lifts half A's tip up
about the membrane hinge. Dev knobs: env CE (JSON).
11-25: stage "all" = lid + direct_steps (no lay-down: lift, turn, carry, rim tap; 13.31, no crack);
stage "lay" = the lay-down, stage "tap" = lay + table re-grasp (unfinished)."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import drawer_door as dd  # noqa: E402
from _lib import drvsync as DS  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import inhand as IH  # noqa: E402
from _lib import jointtakeoff as JT  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import posescore as PS  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home  # noqa: E402

D = {"probe": 0, "fin2": 3, "stage": "all", "lid_deg": 82.0, "lid_el": -10.0, "pick_u": [0.0, 1.0, 0.0], "pick_h": 0.015, "pick_w": 0.037,
     "lay_xy": [0.02, 0.14], "lay_tilt": 80.0, "lay_h": 0.012, "xs": 0.010, "rg_dz": -0.003, "rim_ang": 180.0, "tap_v": 0.5, "tap_gap": 0.035, "tap_dn": 0.025, "rim_r": 0.078, "tap_x": -0.004, "tight": -0.02,
     "tap_under": 0.02, "split_h": 0.07, "eff": 0.35, "grip": -0.004, "lid_n": [1.0, 0.0, 0.0]}
# 11-25: stage "all" = lid + pick + crack_steps (controlled tap, open over the bowl); the earlier direct tap = stage "tapd"
D.update({"rim_angs": [-20, -40, -60, -90, 0], "tap_v": 0.8, "tap_tilt": 88.0, "tap_x": -0.0025, "hit2_N": 3.0, "dn2": 0.008,
          "open_deg": 150.0, "open_T": 1.2, "open_n": 5, "ov_h": 0.06, "mon": 0, "ov_r": 0.0, "pour_deg": 60.0})
D.update({"split": 1})   # the shell is pulled apart by two hands (split_steps); 0 = the earlier turn-over opening
SP = {**D, **json.loads(os.environ.get("CE", "{}"))}
EA, EB = 0.0285, 0.0215
Y = np.array([0.0, 1.0, 0.0])
DOWN = np.array([0.0, 0.0, -1.0])
LIDF_Q = {"index_mcp_flex": 0.1, "index_curl": 0.15, "middle_mcp_flex": 0.7, "middle_curl": 0.9, "ring_mcp_flex": 0.9,
          "ring_curl": 1.2, "little_mcp_flex": 0.9, "little_curl": 1.2, "index_mcp_abd": 0.0, "thumb_cmc_flex": 0.15,
          "thumb_cmc_abd": 0.3, "thumb_cmc_opp": 0.2, "thumb_mcp_flex": 0.2, "thumb_ip_flex": 0.2}   # pack_lunch_bag's lid flip


def hq(side, q):
    return {f"{side}_{k}": float(v) for k, v in q.items()}


def er(x):
    return 2 * EB * math.sqrt(max(1.0 - (x / EA) ** 2, 0.05))


def obj(c, n):
    o = c.scene.obj(n)
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def knots(side, poses_fn, hand, tag, st=None, key=None, trunk=False, table=False, tq=None, comp=False, seeds=None):
    """knots_fn for FH.JointPath: a warm-started IK chain through wrist poses; prints the errors.
    tq(ctx) -> {trunk joint: rad}: the arm is solved on that trunk posture and the posture is part of every knot
    (the path then ramps the trunk with the arm)."""
    def f(c):
        poses = list(poses_fn(c))
        h = hand(c) if callable(hand) else hand
        hs = h if isinstance(h, list) else [h] * len(poses)
        ko = FH.keep_outs(c, side, table=table, other_arm=False)
        if tq is not None:
            t = tq(c)   # one posture for all poses, or a list: one per pose
            ts = [dict(x) for x in t] if isinstance(t, list) else [dict(t)] * len(poses)
            t, out = ts[0], []
            sd = dict(t)
            sds = list(seeds(c)) if seeds is not None else [None] * len(poses)   # per-pose arm seed (IK branch)
            for P, hh, tt, s0 in zip(poses, hs, ts, sds):
                if s0:
                    sd = {**sd, **s0}
                sol = FH.solve(c, side, P, hh, ko, seed={**sd, **tt}, iters=150, trunk=False, restarts=False)
                sd = {**FH.arm_q(sol, side, hh), **tt}
                out.append((sd, sol))
            if comp:   # the trunk settles short of its command (a3: 1.4 deg in total at a 22 deg lean = the hand 15 mm high):
                # the arm is solved on the wanted posture t, the trunk is commanded t + (commanded - measured) now
                cq, mq = FH.commanded(c, list(t)), meas_q(c, list(t))
                e = {n: float(np.clip(cq[n] - mq[n], -0.035, 0.035)) for n in t}
                print("DBG trunk comp deg", tag, {n: round(math.degrees(v), 2) for n, v in e.items() if abs(v) > 2e-3}, flush=True)
                out = [({**q_, **{n: tt[n] + e[n] for n in tt}}, s_) for (q_, s_), tt in zip(out, ts)]
        else:
            out = FH.chain(c, side, poses, hs, ko, iters=150, trunk=trunk)
        print("KNOT", tag, "err mm", [round(float(s.summary()["pos_err_final_mm"]), 1) for _, s in out], flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        return [q for q, _ in out]
    return f


def lean_q(c, key, flex):
    """A trunk lean (deg of flexion over the three spine joints) from the trunk commanded NOW, computed once per key."""
    from _lib import leanreach as LR
    if key not in ST:
        ST[key] = LR.posture(c, flex=flex)
        print("DBG lean", key, {k: round(math.degrees(v), 1) for k, v in ST[key].items() if "flex" in k}, flush=True)
    return ST[key]


# ---------------------------------------------------------------- lid (L)
def lid_pts(c, ths):
    k = c.info["constants"]["objects"]["carton"]
    p, R = obj(c, "carton")
    h, t = np.asarray(k["lid_hinge_local"], float), np.asarray(k["lid_tab_local"], float)
    o0, o1 = np.asarray(SP.get("tab_off", [0.0, -0.004, -0.016 if int(SP.get("lid_mode", 0)) >= 3 else -0.009])), np.asarray(SP.get("tab_in", [0.0, 0.012, -0.010]))
    out = []
    for th in ths:      # under the tab at first; once the lid is up ~15-30 deg the tip goes in under the lid's front edge
        w = min(max((math.degrees(th) - 12.0) / 18.0, 0.0), 1.0)
        out.append(p + R @ (h + FH.rot_about(np.array([-1.0, 0, 0]), th) @ (t + (1 - w) * o0 + w * o1 - h)))
    return out, R


def lid_poses(c, side="L", degs=None):
    el = math.radians(SP["lid_el"])
    ths = [math.radians(a) for a in (degs or (0.0, 12.0, 30.0, 55.0, 75.0, SP["lid_deg"]))]
    pts, R = lid_pts(c, ths)
    pf = dd.pad_frame(c, side, hq(side, LIDF_Q), fingers=("Index",), point="tips")
    f = math.cos(el) * R[:, 1] + math.sin(el) * R[:, 2]
    n = FH.unit(np.asarray(SP["lid_n"], float))
    poses = [dd.pad_pose(pf, x, R[:, 2], f, 0.0, n_w=n) for x in pts]
    pre = Pose(poses[0].p - 0.03 * R[:, 1] + SP.get("pre_dz", 0.0) * R[:, 2], poses[0].R)
    return [pre] + poses


def lap_via(c, P):
    """Out from under the table first (the start has the hands on the lap, the table edge at y 0): a knot before the
    edge, above the top (run a1: a straight joint path stayed under the table)."""
    zt = float(c.info["constants"]["table"]["z_top"])
    return [Pose(np.array([P.p[0], min(P.p[1], SP.get("via_y", -0.24)), zt + SP.get("via_z", 0.13)]), P.R)]


LID_MODE = int(SP.get("lid_mode", 0))   # 0 = the baked motion; 3 = lid hold + close (opt-in, unfinished)
LRF = tuple(SP.get("lr_flex", (-2.0, 2.0) if LID_MODE >= 3 else (20.0, 24.0)))
LHOLD_Q = {**LIDF_Q, "index_mcp_flex": SP.get("hold_mcp", 0.9), "index_curl": 0.15, "middle_mcp_flex": 1.3, "middle_curl": 1.4, "ring_mcp_flex": 1.3, "ring_curl": 1.5, "little_mcp_flex": 1.3, "little_curl": 1.5}   # palm down, the index pointing forward and down


def _sag(c, side="L", tag=""):
    """commanded minus measured wrist position now (the arm rides a few mm off its command): added to the next knots'
    wrist targets (a1: 6 mm of it put the tip over the 4 mm tab instead of under it)."""
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
    pm = np.asarray(k.wrist(side).p, float).copy()
    k.set_commanded(c.cmd.targets); k._fk()
    pc = np.asarray(k.wrist(side).p, float).copy()
    k.sync(c.obs["mj_qpos"])
    b = np.clip(SP.get("sag_k", 0.0) * (pc - pm), -0.02, 0.02)
    print("DBG sag", tag, "mm", np.round(b * 1e3, 1), flush=True)
    return b


def lid_steps3():
    """The lid cannot be closed from 150 deg (every pushable face is behind the hinge, out of reach) and at 77 deg the
    picking hand's fingertips knock it there. So: the trunk leans lid_flex deg ONCE, inside the first reach (the pick
    then adds no lean: LRF), the index opens the lid from under the tab to ~92 deg, goes over its top edge and waits
    BEHIND it (palm down): the lid, which creeps open past the vertical, rests against the fingertip at ~100 deg, clear
    of the picking fingers. Once the egg has left the carton the same fingertip brings the lid forward and down along
    its arc, presses it shut and the hand goes home."""
    from _lib import jointhome as JH
    q, qh = hq("L", LIDF_Q), hq("L", LHOLD_Q)
    tq = lambda c: lean_q(c, "lid_tq", SP.get("lid_flex", 20.5))
    degs = (0.0, 12.0, 30.0, 55.0, 75.0, SP.get("lid_deg2", 100.0))
    G = {}

    def geo(c):
        if "pt" not in G:
            pf = dd.pad_frame(c, "L", qh, fingers=("Index",), point="tips")
            P = dd.pad_pose(pf, np.zeros(3), DOWN, FH.unit(np.asarray(SP.get("l_f", [0.25, 1.0, 0.0]), float)), 0.0, n_w=DOWN)
            G["pt"], G["R"] = np.asarray(pf[0], float), np.asarray(P.R, float)
        k = c.info["constants"]["objects"]["carton"]
        p, R = obj(c, "carton")
        H = p + R @ (np.asarray(k["lid_hinge_local"], float) + [SP.get("lid_x", 0.0), 0, 0])
        u = lambda th: R @ np.array([0.0, -math.cos(math.radians(th)), math.sin(math.radians(th))])
        n = lambda th: R @ np.array([0.0, math.sin(math.radians(th)), math.cos(math.radians(th))])
        G["tip"] = lambda th, r, o: H + r * u(th) + o * n(th)
        return lambda th, r, o, b=0.0: Pose(H + r * u(th) + o * n(th) + b - G["R"] @ G["pt"], G["R"])

    def arc(c):
        b = _sag(c, tag="lid_open")
        return [Pose(P.p + b, P.R) for P in lid_poses(c, degs=degs)[1:]]

    def hook(c):      # TipServo waypoints: over the top edge, behind it, down behind the lid (the last one measured and fixed)
        geo(c)
        G["ko"] = FH.keep_outs(c, "L", table=True, other_arm=False)
        T, th, R = G["tip"], SP.get("hold_deg", 106.0), G["R"]
        return [{"p": T(degs[-1], 0.155, -0.030), "R": R, "T": 0.5}, {"p": T(th, 0.135, 0.045), "R": R, "T": 0.4},
                {"p": T(th, SP.get("hold_r", 0.075), 0.040), "R": R, "T": 0.35, "servo": 2, "Tf": 0.2}]

    def close(c):
        W = geo(c)
        b = np.asarray(hook_sk.bias, float)
        print("DBG lid_close bias mm", np.round(b * 1e3, 1), "lid deg", round(math.degrees(float(c.obs["extra"].get("carton_lid_q", 0.0))), 1), flush=True)
        o = 0.038 - SP.get("lid_press", 0.008)
        return [W(th, 0.090, o, b) for th in (85.0, 70.0, 55.0, 40.0, 25.0, 10.0)] + [W(0.0, 0.090, o - 0.004, b)]

    def off(c):
        W = geo(c)
        P = W(0.0, 0.090, 0.038)
        return [Pose(P.p + [0.0, -0.03, 0.06], P.R)]

    def egg_away(c):
        if SP["stage"] == "lid":
            return c.t - G.setdefault("t0", c.t) > 1.5
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        return _done("egg_pp")(c) and float(k.wrist("R").p[0]) > SP.get("away_x", 0.05)

    from _lib.tipservo import TipServo
    hook_sk = TipServo("L", hook, lambda c: G["pt"], qh, ko=lambda c: G["ko"], name="lid_hook")
    return [Step("lid_reach", FH.JointPath("L", knots("L", lambda c: lap_via(c, lid_poses(c, degs=degs)[0]) + lid_poses(c, degs=degs)[:1], q, "lid_reach", table=True, tq=tq),
                                           SP.get("reach_T", 2.6), name="lid_reach", hold_s=0.25), lane="L"),
            Step("lid_open", FH.JointPath("L", knots("L", arc, q, "lid_open", table=True, tq=tq, comp=True), SP.get("lid_T", 3.0), name="lid_open", hold_s=0.0), lane="L", after="lid_reach"),
            Step("lid_hook", hook_sk, lane="L", after="lid_open"),
            Step("lid_wait", FH.HandTo("L", qh, T=0.1, hold_until=egg_away, name="lid_wait", timeout_s=40.0), lane="L", after="lid_hook"),
            Step("lid_close", FH.JointPath("L", knots("L", close, qh, "lid_close"), SP.get("close_T", 2.0), name="lid_close", hold_s=0.2), lane="L", after="lid_wait"),
            Step("lid_off", FH.JointPath("L", knots("L", off, qh, "lid_off"), 0.6, name="lid_off", hold_s=0.0), lane="L", after="lid_close"),
            Step("lid_home", JH.JointHome("L", retreat=None, scene=("carton", "carton_lid")), lane="L", after="lid_off")]


# with the trunk already leaned the reach came in low (fingertips at z 0.77 through the carton's front and the
# egg, which it pushed 11 mm): a via for the wrist above the table in front of the carton, as high as the pre pose
VIA_KW = {"via": (lambda c: obj(c, "egg_a")[0] + np.asarray(SP.get("r_via", [0.018, -0.154, 0.205])))} if LID_MODE >= 3 and SP.get("r_via", 0) else {}
# trunk_hold's default {"idle": "relax"} MOVES the idle arm (the L hand left the lid by 6 cm): off
IDLE_KW = {"trunk": {"chair": True}} if LID_MODE >= 3 else {}
NPK = 4 if LID_MODE >= 3 and SP.get("r_up", 1) else 3
NPK += 6 if SP.get("seat", 0) else 0   # the seat steps sit between tap_tight and tap_carry
PICK_AFTER = "lid_hook" if LID_MODE >= 3 else "lid_home"


def _T0(sk, key="t_lid_back"):
    """records the time the skill starts in ST[key]"""
    st0 = sk.start
    def start(ctx):
        ST[key] = float(ctx.t)
        return st0(ctx)
    sk.start = start
    return sk


def _REC(sk, path):
    """Opt-in `rec`: records the full command (targets, stiffness, grip) of every tick of the skill to an npz"""
    if not path:
        return sk
    st0, sp0, B = sk.start, sk.step, {"t": [], "q": [], "s": [], "g": []}
    def rec(ctx):
        B["t"].append(float(ctx.t)); B["q"].append(np.array(ctx.cmd.targets, float)); B["s"].append(np.array(ctx.cmd.stiffness, float)); B["g"].append(np.array(ctx.cmd.grip, float))
    def start(ctx):
        rec(ctx)
        return st0(ctx)
    def step(ctx):
        r = sp0(ctx)
        rec(ctx)
        if str(r).lower().endswith("done"):
            np.savez(path, t=B["t"], q=B["q"], s=B["s"], g=B["g"], names=np.array(sorted(ctx.cmd.index, key=ctx.cmd.index.get)))
            print("REC saved", path, len(B["t"]), flush=True)
        return r
    sk.start, sk.step = start, step
    return sk


# the library Home after the lid (`lid_home`) ran its per-tick IK at the joint rate limit (229 deg/s) twice: at its
# first ticks (Chest-LeftArm 90.8 N at 10.10 s) and at 11.0-11.3 s, where the hand swung 3 cm into the belly (arm-trunk
# sum 100.4 N). `lid_sm` 1 (OPT-IN, off: see below): the SAME route as ONE smooth joint path: three postures of that Home's own command
# (0.5, 0.75 and 1.0 s into it, before the swing), a hover with the elbow `lid_hov` deg more flexed (the hand ~3.5 cm
# above its rest) and the Home's own final command, ending on the same tick (2.0 s), so the egg pick starts from the same
# left arm. Recorded with `rec`. MEASURED: both contacts gone (largest
# arm-trunk 21.5 N), but the pelvis then sits 0.8-1.3 mm elsewhere at 12.016 s and the egg pick fails, so it is NOT the default.
LH_ARM = ('L_clav_elev', 'L_clav_prot', 'L_shoulder_flex', 'L_shoulder_abd', 'L_shoulder_rot', 'L_elbow_flex', 'L_forearm_pron', 'L_wrist_flex', 'L_wrist_dev')
LH_VIA = ((0.3802, 0.0565, -0.2868, 0.0179, 0.1899, 2.0506, -0.3056, -0.1975, 0.4041), (0.4127, 0.0456, -0.1927, -0.0544, 0.3347, 1.7768, 0.1666, -0.1998, 0.1648), (0.3071, 0.0565, -0.1539, -0.0313, 0.4084, 1.5336, 0.7156, -0.3172, 0.0997))
LH_END = {'L_clav_elev': 0.0, 'L_clav_prot': 0.0, 'L_shoulder_flex': -0.088066, 'L_shoulder_abd': 0.225093, 'L_shoulder_rot': 0.580059, 'L_elbow_flex': 1.316878, 'L_forearm_pron': 1.212131, 'L_wrist_flex': -0.412149, 'L_wrist_dev': 0.197009, 'L_thumb_cmc_flex': 0.802991, 'L_thumb_cmc_abd': 0.451045, 'L_thumb_cmc_opp': 0.087266, 'L_thumb_mcp_flex': 0.174533, 'L_thumb_ip_flex': 0.174533, 'L_index_mcp_abd': 0.034907, 'L_index_mcp_flex': 0.349066, 'L_index_curl': 0.663225, 'L_middle_mcp_abd': 0.0, 'L_middle_mcp_flex': 0.418879, 'L_middle_curl': 0.773763, 'L_ring_cmc_flex': 0.034907, 'L_ring_mcp_abd': 0.034907, 'L_ring_mcp_flex': 0.488692, 'L_ring_curl': 0.840085, 'L_little_cmc_flex': 0.069813, 'L_little_mcp_abd': 0.087266, 'L_little_mcp_flex': 0.558505, 'L_little_curl': 0.8843}


class SmoothHome(FH.JointPath):
    """FH.JointPath that ends DONE exactly `total` s after its start, then leaves the arm driver in sync with the command"""
    def __init__(self, *a, total=2.0, **k):
        super().__init__(*a, **k)
        self.total = float(total)

    def start(self, ctx):
        self._t00 = float(ctx.t)
        return super().start(ctx)

    def step(self, ctx):
        from hoigenbench.skills.context import Status
        if not getattr(self, "_fin", False):
            self._fin = super().step(ctx) == Status.DONE
        else:
            FH.write(ctx, dict(zip(self.names, self.Q[-1])))
            for ch, e in self.efforts.items():
                ctx.cmd.effort(ch, e)
        if float(ctx.t) - self._t00 >= self.total - 1e-6:
            DS.sync(ctx, self.side, mark=False)
            return Status.DONE
        return Status.RUNNING


def lid_home_knots(c):
    names = list(LH_END)
    q0, qe = FH.commanded(c, names), LH_END
    fr, K = SP.get("lid_sm_fr", [0.3, 0.45, 0.6]), []
    for v, f in zip(LH_VIA, fr):
        k = {n: q0[n] + f * (qe[n] - q0[n]) for n in names}
        k.update(dict(zip(LH_ARM, v)))
        K.append(k)
    hov = dict(qe)
    hov["L_elbow_flex"] = qe["L_elbow_flex"] + math.radians(SP.get("lid_hov", 8.0))
    return K + [hov, dict(qe)]


def lid_steps():
    from _lib import jointhome as JH
    from _lib import press_turn as PT
    q = hq("L", LIDF_Q)
    def rest(c):
        """After the lid stands open the fingertip comes down onto the tray's front rim and stays: the left hand steadies
        the carton while the right takes the egg (the rubric's E2 reads a hand on the TRAY entity with the lid open)."""
        k = c.info["constants"]["objects"]["carton"]
        p, R = obj(c, "carton")
        t = np.asarray(k["lid_tab_local"], float)
        P = lid_poses(c)[-1]
        pf = dd.pad_frame(c, "L", q, fingers=("Index",), point="tips")
        tip = lambda z: p + R @ np.array([t[0] + SP.get("rest_x", 0.0), t[1] + 0.006 + 0.001, 0.040 + 0.007 + z])
        return [Pose(P.p + [0.0, -0.05, -0.03], P.R)] + [Pose(tip(z) - P.R @ pf[0], P.R) for z in (0.03, SP.get("rest_dz", -0.008))]
    if LID_MODE >= 3:
        return lid_steps3()
    def ltq(fr):
        """`lid_lean` deg: a small forward lean over the last part of the lid's arc, so the fingertip can carry the lid
        past vertical (step lid_over, to `lid_over` 102 deg: it then falls fully open by itself; left standing at 77 deg it overhung the egg and the
        right hand's fingers knocked it over during the pick). Fractions of the lean per knot; back upright in lid_rest."""
        if not SP.get("lid_lean", 0):
            return None
        from _lib import leanreach as LR
        return lambda c: [LR.posture(c, flex=f * SP["lid_lean"], base=ST["trunk0"]) for f in fr]
    return [Step("lid_reach", FH.JointPath("L", knots("L", lambda c: lap_via(c, lid_poses(c)[0]) + lid_poses(c)[:2], q, "lid_reach", table=True), 2.8, name="lid_reach"), lane="L"),
            Step("lid_open", FH.JointPath("L", knots("L", lambda c: lid_poses(c)[2:], q, "lid_open", table=True), SP.get("lid_T", 2.6), name="lid_open", hold_s=0.3),
                 lane="L", after="lid_reach")] + ([] if not SP.get("lid_lean", 0) else [
            Step("lid_over", FH.JointPath("L", knots("L", lambda c: lid_poses(c, degs=(0.0, 0.5 * (SP["lid_deg"] + SP.get("lid_over", 102.0)), SP.get("lid_over", 102.0)))[2:], q, "lid_over", table=True, tq=ltq((0.5, 1.0))),
                                          SP.get("lid_over_T", 1.2), name="lid_over", hold_s=0.2), lane="L", after="lid_open")]) + [
            Step("lid_rest", FH.JointPath("L", knots("L", rest, q, "lid_rest", table=True, tq=ltq((0.7, 0.3, 0.0))), 2.0, name="lid_rest", hold_s=0.4), lane="L", after="lid_over" if SP.get("lid_lean", 0) else "lid_open"),
            ] + ([Step("lid_back", FH.JointPath("L", knots("L", lambda c: [rest(c)[1]] + lap_via(c, rest(c)[1]), q, "lid_back", table=True), 1.8, name="lid_back"), lane="L", after="lid_rest"),
                  Step("lid_home", _REC(DS.synced(Home("L", T=1.6)), SP.get("rec")) if not SP.get("lid_sm", 0) else
                       _REC(SmoothHome("L", lid_home_knots, SP.get("lid_sm_T", 1.8), efforts={f"L_{f}": 0.1 for f in ("thumb", "index", "middle", "ring", "little")},
                                       stiff={"L_arm": 1.0}, name="lid_home", hold_s=0.0), SP.get("rec2")), lane="L", after="lid_back")] if not SP.get("lid_jh", 0) else
                 # one joint-space home (the two steps above pressed the arm on the chest: 90.8 / 100.4 N), then a wait that
                 # ends when they used to (3.832 s after lid_rest), so the egg pick starts on the same tick as in the tuned run
                 # g1 (home first, then a wait): the trunk had settled 0.3 deg differently when the pick began and the pick's
                 # plan flipped. So the hand stays on the tray rim a little longer and the home ENDS when the old one did.
                 [Step("lid_back", PT.HoldArm("L", T=SP.get("lid_hold", 1.116), stiff=SP.get("lid_hold_stiff", 1.0)), lane="L", after="lid_rest"),
                  Step("lid_home", JH.JointHome("L", scene=("carton", "carton_lid"), **SP.get("lid_jh_kw", {})), lane="L", after="lid_back")])


# ---------------------------------------------------------------- egg (R)
def shape(c):
    return PP.PinchShape.of(c, "R", level=True)


def CLQ(c):
    """the closed egg pinch: the over-closed shape (position target), or (knob sq) the hand command the force
    squeeze ended with"""
    if ST.get("sq_q"):
        return dict(ST["sq_q"])
    return shape(c).q(er(SP["pick_h"]) + SP.get("tight", -0.012), fingers=3)


def pick_pose(c, w):
    p, R = obj(c, "egg_a")
    return PP._wrist_pose(shape(c), w, p + SP["pick_h"] * R[:, 0], FH.unit(np.asarray(SP["pick_u"], float)), -R[:, 0])


def pick_steps(after):
    """R: top-cap pinch across y (probe p0: the only family whose lay pose solves), carried to the lay spot turned
    lay_tilt about +y (top toward +x: the fragment, egg -z, turns down), set down, released."""
    def grasp(c):
        p, R = obj(c, "egg_a")
        return [{"c": p + SP["pick_h"] * R[:, 0], "u": FH.unit(np.asarray(SP["pick_u"], float)), "a": -R[:, 0], "w": er(SP["pick_h"]), "fingers": 3}]

    def goal(c):
        zt = float(c.info["constants"]["table"]["z_top"])
        _, R = obj(c, "egg_a")
        if "R0" not in ST:
            ST["R0"] = R.copy()
        return Pose(np.array([SP["lay_xy"][0], SP["lay_xy"][1], zt + EB + SP["lay_h"]]), FH.rot_about(Y, math.radians(SP["lay_tilt"])) @ ST["R0"])

    sk = PP.PinchPickPlace("R", "egg_a", grasp, goal, shape=shape, trunk=True, apex=0.08, effort=SP["eff"], grip_load=SP.get("grip_load", 3.0),
                           keep_out_kw={"containers": "free", "exclude": ("carton", "carton_lid")}, sync=True,
                           **{"trunk_hold": {"at": "both"}, **SP.get("pp_kw", {})})
    from _lib import leanreach as LR
    LR.attach(sk, flex=LRF, lat=(0.0,), rot=tuple(SP.get("lr_rot", (0.0,))), verbose=True)
    return [Step("egg_pp", sk, lane="R", after=after)]


ST = {}

class KeepPinch(PP.PinchPickPlace):
    """The pick-place ends at the end of its carry (the hover over the goal) with the object still held."""
    def step(self, ctx):
        s = super().step(ctx)
        if self.phase in ("servo", "down"):
            return self._done(ctx)
        return s


def tap_R(c):
    return FH.rot_about(Y, math.radians(SP.get("tap_tilt", 80.0))) @ ST["R0"]


def direct_steps(after):
    """The rubric (E3 -> E4) does not ask for the egg to be laid down: the picking hand keeps its cap pinch, turns
    the egg (top toward +x, the fragment down) on the way to the bowl's left rim and taps it there."""
    def grasp(c):
        p, R = obj(c, "egg_a")
        # `pk_dz`: the hand's height over the pinch plane (see the note at D.update below)
        return [{"c": p + (SP["pick_h"] + SP.get("pk_dz", 0.0)) * R[:, 0] + np.asarray(list(SP.get("pk_xy", (0.0, 0.0))) + [0.0]), "u": FH.unit(np.asarray(SP["pick_u"], float)), "a": -R[:, 0], "w": er(SP["pick_h"]), "fingers": 3}]

    def goal(c):
        _, R = obj(c, "egg_a")
        if "R0" not in ST:
            ST["R0"] = R.copy()
        p, _ = obj(c, "egg_a")
        ST.setdefault("p0", p.copy())
        return Pose(ST["p0"] + [0, 0, SP.get("lift", 0.05)], ST["R0"])

    sk = KeepPinch("R", "egg_a", grasp, goal, shape=shape, trunk=True, apex=0.0, effort=SP["eff"], grip_load=SP.get("grip_load", 3.0),
                   keep_out_kw={"containers": "free", "exclude": ("carton", "carton_lid", "bowl") + tuple(SP.get("pk_excl", ())), **IDLE_KW}, sync=True,
                   **{"trunk_hold": {"at": "both"}, **VIA_KW, **SP.get("pp_kw", {})})
    from _lib import leanreach as LR
    orig_plan = sk._hold_plan
    LR.attach(sk, flex=LRF, lat=(0.0,), rot=tuple(SP.get("lr_rot", (0.0,))), verbose=True)
    pin = SP.get("lr_pin", None)
    if pin:
        # the search's choice between a 20 and a 24 deg lean for the pick is a near tie (badness 28.6 vs 28.5 in the
        # baked run) that flips with 0.3 deg of trunk state at the start of the step (g1: 20 chosen, the egg was dropped at
        # the tap). The baked choice (pick 24, place 20) is pinned for the first grasp candidate; the search still runs and prints.
        lr_plan, N = sk._hold_plan, {"n": 0}
        def pinned(ctx, poses, hqs):
            res = lr_plan(ctx, poses, hqs)
            N["n"] += 1
            if N["n"] > 1:
                return res
            th = sk._th
            given = {w: th.get(w) for w in ("pick", "place")}
            home = ctx.blackboard.get("pp_trunk_home")
            home = dict(home) if home is not None else LR.trunk_q(ctx)
            th["pick"], th["place"] = LR.posture(ctx, pin[0], 0.0, 0.0, base=home), LR.posture(ctx, pin[1], 0.0, 0.0, base=home)
            res = orig_plan(ctx, poses, hqs)
            ctx.kin.sync(ctx.obs["mj_qpos"])
            print("LR pinned", pin, "knots", sk._errs, flush=True)
            th["pick"], th["place"] = given["pick"], given["place"]
            return res
        sk._hold_plan = pinned

    # the pick is at the arm's reach limit (elbow 4.5 deg, knot errors 10-30 mm), so its IK is ill-conditioned: 0.3 deg
    # of left-arm / thigh state at the step's start moved the solution 1-2 deg in the redundant joints and the egg 6 mm /
    # 6 deg in the hand (dropped or not cracked in dev runs). `pp_pin` (OPT-IN, off; with it and `lid_sm`
    # the commands equal the baked run's, yet the egg was not lifted: x5, x7, so the grasp itself is mm-sensitive): when the egg
    # starts within 1 mm of where it was when PICK_KNOTS were solved (the official start), the pick uses that stored IK
    # solution (the plan's own, recorded with `pp_rec` in run x0); elsewhere (held-out starts) it solves live as before.
    start0 = sk.start
    def start(ctx):
        r = start0(ctx)
        ser = lambda q: None if q is None else {k: float(v) for k, v in q.items()}
        if SP.get("pp_rec"):
            json.dump({"p0": [float(x) for x in sk.p0], "qs": [ser(q) for q in sk.qs], "q_st": ser(getattr(sk, "q_st", None)),
                       "q_up": ser(getattr(sk, "q_up", None)), "pick": ser(sk._hold["pick"]), "place": ser(sk._hold["place"])},
                      open(SP["pp_rec"], "w"))
            print("PP rec saved", flush=True)
        K = ST.get("PK")
        if K:
            print("PP pin: q_st live vs stored max deg", round(math.degrees(max(abs(float(sk.q_st[n]) - K["q_st"][n]) for n in sk.q_st)), 2) if K.get("q_st") and getattr(sk, "q_st", None) else None,
                  "knot 1 in use vs stored", round(math.degrees(max(abs(float(sk.qs[1][n]) - K["qs"][1][n]) for n in sk.qs[1])), 3), flush=True)
        return r
    sk.start = start
    hp0, f = sk._hold_plan, Path(__file__).with_name("pick_knots.json")
    def hold_plan(ctx, poses, hqs):
        out, bad, err, hold = hp0(ctx, poses, hqs)
        if SP.get("pp_pin", 0) and f.exists() and not SP.get("pp_rec"):
            K = json.loads(f.read_text())
            p_ = obj(ctx, "egg_a")[0]
            d = float(np.linalg.norm(np.asarray(p_) - np.asarray(K["p0"])))
            dq = max(abs(float(out[i][n]) - K["qs"][i][n]) for i in range(len(out)) for n in out[i])
            use = d < SP.get("pp_pin_tol", 0.001) and "PK" not in ST
            print("PP pin: egg", round(d * 1e3, 2), "mm from the stored start; live vs stored knots max deg", round(math.degrees(dq), 2), "used" if use else "NOT used", flush=True)
            if use:
                ST["PK"] = K
                out = [{n: K["qs"][i][n] for n in out[i]} for i in range(len(out))]
                hold = {**hold, "pick": {n: K["pick"][n] for n in hold["pick"]}, "place": {n: K["place"][n] for n in hold["place"]}}
                bad, err = 0, min(err, 0.0)
        return out, bad, err, hold
    sk._hold_plan = hold_plan
    # the two mid-motion re-solves of the pick / hover knots (trunk_hold "fix": the same ill-conditioned IK, 2-6 deg) too
    hf0 = sk._hold_fix
    def hold_fix(ctx, key, tau, T, y, k, hand_q):
        fx, K = sk._fix, ST.get("PK")
        if fx is not None and K and K.get("fix", {}).get(key) and key not in fx and tau >= T - fx["T"] and not (key == "r" and sk.seek is not None):
            fx[key] = (tau, np.array([K["fix"][key][n] for n in sk.names]))
            ctx.mark(skill=sk.name, side="R", event="hold_fix_stored", at=key)
        had = fx is not None and key in fx
        y = hf0(ctx, key, tau, T, y, k, hand_q)
        if SP.get("pp_rec") and fx is not None and key in fx and not had:
            D = json.load(open(SP["pp_rec"]))
            D.setdefault("fix", {})[key] = dict(zip(sk.names, [float(v) for v in fx[key][1]]))
            json.dump(D, open(SP["pp_rec"], "w"))
        return y
    sk._hold_fix = hold_fix

    cl = CLQ
    e = EFF(SP.get("tap_eff", 0.6))

    def meas(c):
        if "X" not in ST:
            X = IH.measure(c, "R", "egg_a")
            ST["X"], ST["pm"], ST["Rm"] = (X[0], X[1]), X[2].copy(), X[3].copy()
            # `frag_dn`: the pick can turn the egg about its long axis in the pinch (17 deg with the turned pinch); the
            # measured yaw of the egg's z axis (the fragment is on -z) is taken out before the tilt, so the fragment faces
            # straight down at the tap whatever the in-hand yaw
            Rh = X[3]
            if SP.get("frag_dn", 0):
                yw = (math.atan2(float(Rh[1, 2]), float(Rh[0, 2])) - math.pi + math.pi) % (2 * math.pi) - math.pi
                Rh = FH.rot_about(np.array([0.0, 0.0, 1.0]), -yw) @ Rh
                print("DBG frag_dn: in-hand yaw deg", round(math.degrees(yw), 1), flush=True)
            ST["Rl"] = FH.rot_about(Y, math.radians(SP.get("tap_tilt", 80.0))) @ Rh
            if SP.get("rim_angs"):   # the first rim azimuth (egg axis radial, hand outside the bowl) whose tap pose solves
                Z, h, ko, best = np.array([0.0, 0.0, 1.0]), cl(c), FH.keep_outs(c, "R", table=False, other_arm=False), None
                for a in SP["rim_angs"]:
                    SP["rim_ang"] = float(a)
                    Rl = FH.rot_about(Z, math.radians(a)) @ FH.rot_about(Y, math.radians(SP.get("tap_tilt", 80.0))) @ Rh
                    pt = rim_pt(c) - Rl @ np.array([SP.get("tap_x", -0.0025), 0, -EB])
                    if SP.get("rim_sel", 0) == 2:
                        # the azimuth is judged on the SAME warm-started chain the motion uses (carry mid, top, rim,
                        # below the rim): every knot solved and the smallest arm-joint swing over the descent (y1: the old
                        # test passed -20 on a restarted solve; the real tap knot was 8 mm short and swung 45 deg)
                        top = pt + [0, 0, SP.get("tap_gap", 0.035)]
                        mid = 0.5 * (X[2] + top) + [0, 0, 0.02]
                        ps = [IH.wrist_for(ST["X"], mid, IH.slerp(X[3], Rl, 0.5)), IH.wrist_for(ST["X"], top, Rl), IH.wrist_for(ST["X"], pt, Rl),
                              IH.wrist_for(ST["X"], pt - [0, 0, SP.get("tap_dn", 0.025)], Rl)]
                        ch = FH.chain(c, "R", ps, [h] * 4, ko, iters=150)
                        es = [float(s_.summary()["pos_err_final_mm"]) for _, s_ in ch]
                        sw = max(abs(float(ch[3][0][n]) - float(ch[1][0][n])) for n in ch[1][0] if n not in h)
                        er_ = max(es) + (0.0 if max(es) < 1.0 else 100.0) + math.degrees(sw) * 0.01
                        print("DBG rim_sel", a, "errs mm", np.round(es, 1), "descent swing deg", round(math.degrees(sw), 1), flush=True)
                        if best is None or er_ < best[0]:
                            best = (er_, float(a), Rl)
                        continue
                    s1 = FH.solve(c, "R", IH.wrist_for(ST["X"], pt, Rl), h, ko, restarts=True, trunk=False, iters=200)
                    s0 = FH.solve(c, "R", IH.wrist_for(ST["X"], pt + [0, 0, 0.05], Rl), h, ko, seed=FH.arm_q(s1, "R", h), restarts=False, trunk=False, iters=200)
                    er_ = max(float(s0.summary()["pos_err_final_mm"]), float(s1.summary()["pos_err_final_mm"]))
                    print("DBG rim_ang", a, "err mm", round(er_, 1), flush=True)
                    if best is None or er_ < best[0]:
                        best = (er_, float(a), Rl)
                    if er_ < 1.0:
                        break
                SP["rim_ang"], ST["Rl"] = best[1], best[2]
                c.kin.sync(c.obs["mj_qpos"])
            # the egg in the hand against the baked run's (world pose after the same lift)
            print("DBG held egg vs baked: d mm", np.round((X[2] - np.array([-0.046, 0.284, 0.852])) * 1e3, 1), "axis deg",
                  round(math.degrees(math.acos(float(np.clip(X[3][:, 0] @ FH.unit(np.array([0.12, -0.16, 0.98])), -1, 1)))), 1), flush=True)
            print("DBG held egg p", np.round(X[2], 3), "x", np.round(X[3][:, 0], 2), "z", np.round(X[3][:, 2], 2), "rim", np.round(rim_pt(c), 3), flush=True)

    def tap_pt(c, dz):
        return rim_pt(c) - ST["Rl"] @ np.array([SP.get("tap_x", -0.0025), 0, -EB]) + [0, 0, dz]

    def carry(c):
        meas(c)
        top = tap_pt(c, SP.get("tap_gap", 0.05))
        mid = 0.5 * (ST["pm"] + top) + [0, 0, 0.02]
        return [IH.wrist_for(ST["X"], mid, IH.slerp(ST["Rm"], ST["Rl"], 0.5)), IH.wrist_for(ST["X"], top, ST["Rl"])]

    def at(dz):
        return lambda c: [IH.wrist_for(ST["X"], tap_pt(c, dz), ST["Rl"])]

    hit = lambda c: FH.touching(c, "egg_", "bowl", 0.5)
    d = SP.get("tap_gap", 0.05) + SP.get("tap_dn", 0.05)
    hc = FH.HandTo("R", {}, T=0.4, efforts=e, name="tap_tight")
    hc.q1 = cl
    if SP.get("sq", 0):
        # the pinch closed to a MEASURED pad force (the over-close to a fixed width gave 12-18 N on the thumb in the
        # baked run and 7-8 N, no crack, when the pick came out 6 mm differently). y1: _lib/squeeze's per-digit press
        # directions pushed the egg's cap out of the three-tip pinch (dropped), so the hand closes along the pinch's OWN
        # closing shape (up to sq_w past the width) and stops when the thumb's measured force reaches sq N; every later
        # knot carries the hand command it stopped at (CLQ).
        F = {"f": 0.0}
        def tight_to(c):
            return shape(c).q(er(SP["pick_h"]) - SP.get("sq_w", 0.024), fingers=3)
        def enough(c):
            f = FH.link_force(c, "R", "egg_b", finger="thumb")
            F["f"] += 0.2 * (f - F["f"])
            ST["sq_q"] = {n: float(v) for n, v in FH.commanded(c, list(tight_to(c))).items()}
            if F["f"] >= float(SP["sq"]):
                print("DBG squeeze thumb N", round(F["f"], 1), "t", round(c.t, 2), flush=True)
                return True
            return False
        hc = FH.HandTo("R", {}, T=SP.get("sq_T", 0.8), efforts=e, until=enough, name="tap_tight")
        hc.q1 = tight_to
    def r_up(c):
        G_ = pick_pose(c, er(SP["pick_h"]) + 0.035)
        P = Pose(G_.p + np.asarray(SP.get("r_up", [0.012, -0.078, 0.075])), G_.R)
        return lap_via(c, P) + [P]

    pre = []
    if LID_MODE >= 3 and SP.get("r_up", 1):
        # with the trunk already leaned the pick's reach came in low (fingertips at z 0.77 through the carton's
        # front; the egg pushed 11 mm, then turned in the pinch): a joint-space take-off to a hover in front of the carton
        pre = [Step("R_up", FH.JointPath("R", knots("R", r_up, lambda c: shape(c).q(er(SP["pick_h"]) + 0.035, fingers=3), "R_up", table=True), SP.get("rup_T", 1.6), name="R_up", hold_s=0.0),
                    lane="R", after=after)]
        after = "R_up"
    SEAT, carry_after = [], "tap_tight"
    if SP.get("seat", 0):
        # `seat`: the carton only lets the fingers reach the egg's cap (pads ~20 mm up the axis, 30-45 deg up the dome:
        # a friction-held pinch that creeps and that the tap strips). As a person does, the egg is stood on the table in
        # front of the carton, the fingers open a little, slide seat_d down the shell and close again to a measured
        # thumb force near the equator; every later knot carries the hand command the close ended with (CLQ / sq_q)
        sd_, eS = float(SP.get("seat_d", 0.012)), EFF(SP.get("seat_eff", 1.0))
        SH = {}
        def shape_():
            return SH["s"]
        def s_now(c):
            SH["s"] = shape(c)
            X = IH.measure(c, "R", "egg_a")
            return X, IH.wrist_for((X[0], X[1]), X[2], X[3])
        def s_carry(c):
            X, W = s_now(c)
            zt = float(c.info["constants"]["table"]["z_top"])
            o = SP.get("seat_off", [0.0, -0.09])
            ST["seat_p"] = np.array([X[2][0] + o[0], X[2][1] + o[1], zt + EA + 0.012])
            ST["seat_X"], ST["seat_R"] = (X[0], X[1]), X[3].copy()
            return [IH.wrist_for(ST["seat_X"], 0.5 * (X[2] + ST["seat_p"]) + [0, 0, 0.01], X[3]), IH.wrist_for(ST["seat_X"], ST["seat_p"], X[3])]
        def s_down(c):
            return [IH.wrist_for(ST["seat_X"], ST["seat_p"] - [0, 0, 0.022], ST["seat_R"])]
        s_land = lambda c: FH.touching(c, "egg_a", "table", SP.get("seat_land_N", 0.4)) or FH.touching(c, "egg_b", "table", SP.get("seat_land_N", 0.4))
        def s_open_q(c):
            if "seat_qo" not in ST:
                # d1: an opened cage let the standing egg topple at once; the pinch is only relaxed to a light hold and
                # the pads then slide down the shell (the aperture follows the egg's width at the pads' station)
                s_now(c)
                qo, qc = s_q(0.0), cl(c)
                ST["seat_qo"] = {n: qo.get(n, v) for n, v in qc.items()}
                print("DBG seat: landed t", round(c.t, 2), "egg z over table mm", round((obj(c, "egg_a")[0][2] - float(c.info["constants"]["table"]["z_top"])) * 1e3, 1), flush=True)
            return ST["seat_qo"]
        NS = int(SP.get("seat_n", 4))
        s_q = lambda k: shape_().q(er(SP.get("seat_s0", 0.020) - sd_ * k) + SP.get("seat_sq", -0.004), fingers=3)
        def s_slide(c):
            X, W = s_now(c)
            return [Pose(np.asarray(W.p, float) - [0, 0, sd_ * i / NS], W.R) for i in range(0, NS + 1)]
        def s_slide_q(c):
            qc = cl(c)
            return [{n: s_q(i / NS).get(n, v) for n, v in qc.items()} for i in range(0, NS + 1)]
        def s_slide_k(c):
            # d2: the arm hangs a few mm under its command, so a 12 mm step solved on the MEASURED pose equalled the
            # command already there and the hand did not move: the joint step (IK target - measured) is added to the command
            ks = knots("R", s_slide, s_slide_q, "seat_slide")(c)
            hn = set(cl(c))
            an = [n for n in ks[0] if n not in hn]
            cq, mq = FH.commanded(c, an), meas_q(c, an)
            print("DBG seat slide: command - measured deg", {n[-12:]: round(math.degrees(cq[n] - mq[n]), 1) for n in an if abs(cq[n] - mq[n]) > 0.005}, flush=True)
            # d5: it is the COMMAND that leads (13 mm under the measured hand when the landing ends seat_down: tracking
            # lag): the path first returns the command to the measured arm pose (the hand stops there), then steps down
            # d6: the arm-only IK stands on the COMMANDED trunk (11 mm lower than the measured one), so its knots were 11 mm
            # high: only the IK's joint STEPS from the present pose are used, added to the measured arm pose
            out = [{**k, **{n: mq[n] + k[n] - ks[0][n] for n in an}} for k in ks]
            kin, zs = c.kin, []
            for q in [FH.commanded(c, list(out[0]))] + out:
                kin.sync(c.obs["mj_qpos"]); kin.set_commanded(c.cmd.targets); kin.set_commanded(q); kin._fk()
                zs.append(round(float(kin.wrist("R").p[2]), 4))
            kin.sync(c.obs["mj_qpos"]); kin.mj.mj_kinematics(kin.m, kin.d)
            print("DBG seat slide: wrist z measured", round(float(kin.wrist("R").p[2]), 4), "command / knots", zs, flush=True)
            kin.sync(c.obs["mj_qpos"])
            return out
        SF = {"f": 0.0}
        def s_close_q(c):
            return shape(c).q(er(SP.get("seat_s0", 0.020) - sd_) - SP.get("seat_w", 0.024), fingers=3)
        def s_enough(c):
            f = min(FH.link_force(c, "R", "egg_b", finger="thumb"), 1.5 * FH.link_force(c, "R", "egg_b", finger="middle"))
            SF["f"] += 0.3 * (f - SF["f"])
            ST["sq_q"] = {n: float(v) for n, v in FH.commanded(c, list(s_close_q(c))).items()}
            if SF["f"] >= float(SP.get("seat_N", 12.0)):
                print("DBG seat close: pads thumb / index / middle", [round(FH.link_force(c, "R", "egg_b", finger=x), 1) for x in ("thumb", "index", "middle")], "t", round(c.t, 2), flush=True)
                return True
            return False
        def s_up(c):
            X, W = s_now(c)
            return [Pose(np.asarray(W.p, float) + [0, 0, 0.04], W.R)]
        ho_ = FH.HandTo("R", {}, T=SP.get("seat_To", 0.3), efforts=eS, name="seat_open")
        ho_.q1 = s_open_q
        hs_ = FH.HandTo("R", {}, T=SP.get("seat_Tc", 1.2), efforts=eS, until=s_enough, name="seat_close")
        hs_.q1 = s_close_q
        SEAT = [Step("seat_carry", FH.JointPath("R", knots("R", s_carry, cl, "seat_carry"), SP.get("seat_T", 1.4), efforts=e, name="seat_carry", hold_s=0.1), lane="R", after="tap_tight"),
                Step("seat_down", FH.JointPath("R", knots("R", s_down, cl, "seat_down"), 0.9, efforts=e, until=s_land, name="seat_down", hold_s=0.0), lane="R", after="seat_carry"),
                Step("seat_open", ho_, lane="R", after="seat_down"),
                Step("seat_slide", FH.JointPath("R", s_slide_k, SP.get("seat_Ts", 0.5), efforts=eS, name="seat_slide", hold_s=0.1), lane="R", after="seat_open"),
                Step("seat_close", hs_, lane="R", after="seat_slide"),
                Step("seat_up", FH.JointPath("R", knots("R", s_up, cl, "seat_up"), 0.7, efforts=eS, name="seat_up", hold_s=0.2), lane="R", after="seat_close")]
        carry_after = "seat_up"
    return pre + [Step("egg_pp", sk, lane="R", after=after),
            Step("tap_tight", hc, lane="R", after="egg_pp")] + SEAT + [
            Step("tap_carry", FH.JointPath("R", knots("R", carry, cl, "tap_carry"), SP.get("carry_T", 2.0), efforts=e, name="tap_carry", hold_s=0.2), lane="R", after=carry_after),
            Step("tap", FH.JointPath("R", knots("R", at(-SP.get("tap_dn", 0.05)), cl, "tap"), 1.875 * d / SP["tap_v"], efforts=e, until=hit, name="tap", hold_s=0.0), lane="R", after="tap_carry"),
            Step("tap_back", FH.JointPath("R", knots("R", at(SP.get("back_dz", 0.05)), cl, "tap_back"), 0.8, efforts=e, name="tap_back", hold_s=0.5), lane="R", after="tap")]



# ---------------------------------------------------------------- two-handed tap (L backs half A from above)
def lshape(c):
    return PP.PinchShape.of(c, "L", level=True)


LOPEN = SP.get("l_open", 0.04)   # 25 mm let the thumb tip land on the egg in the descent
EFFL = lambda e: {f"L_{f}": e for f in ("thumb", "index", "middle")}


def xfer_steps(after_r):
    """With the egg held fragment-down over the rim by R's cap pinch (half B), L comes from above and pinches half A
    across the egg's y with its pads ABOVE the long axis (thumb one side, index + middle the other): the pads back the
    fragment's tap point. Both hands then tap together; the rim load goes into A through L's pads, not through the hinge."""
    xs = SP.get("lx", -0.014)

    def qh(c, dw):
        return lshape(c).q(er(xs) + dw, fingers=SP.get("l_nf", 1))

    def lreach(c):
        p, R = obj(c, "egg_a")
        S, w = lshape(c), er(xs) + LOPEN
        h = qh(c, LOPEN)
        ko = FH.keep_outs(c, "L", table=True, other_arm=False)
        ctr = p + R @ np.array([xs, 0.0, 0.0]) + [0, 0, SP.get("l_dz", 0.005)]
        best = None
        for sg in SP.get("l_sg", (1.0, -1.0)):
            u = sg * (R[:, 1] if R[1, 1] > 0 else -R[:, 1])
            for ang in SP.get("l_tilt", (-40.0, -20.0, 0.0)):
                a_ = FH.rot_about(u, math.radians(ang)) @ DOWN
                G = PP._wrist_pose(S, w, ctr, u, a_)
                s1 = FH.solve(c, "L", G, h, ko, restarts=True, trunk=False, iters=200)
                q1 = FH.arm_q(s1, "L", h)
                s0 = FH.solve(c, "L", Pose(G.p - 0.07 * a_, G.R), h, ko, seed=q1, restarts=False, trunk=False, iters=200)
                e = (float(s0.summary()["pos_err_final_mm"]), float(s1.summary()["pos_err_final_mm"]))
                print("DBG lx", sg, ang, "err", round(e[0], 1), round(e[1], 1), flush=True)
                if best is None or max(e) < best[0]:
                    best = (max(e), [FH.arm_q(s0, "L", h), q1], (sg, ang), G)
                if max(e) < 2.0:
                    break
            if best[0] < 2.0:
                break
        print("KNOT l_reach chosen", best[2], "err mm", round(best[0], 1), flush=True)
        G = best[3]
        zt = float(c.info["constants"]["table"]["z_top"])
        via = Pose(np.array([G.p[0] - 0.10, SP.get("lvia_y", -0.20), max(zt + 0.30, G.p[2] + 0.07)]), G.R)   # fingers hang ~0.16 m under the wrist (else table 57 N)
        sv = FH.solve(c, "L", via, h, ko, seed=best[1][0], restarts=False, trunk=False, iters=200)
        c.kin.sync(c.obs["mj_qpos"])
        ST["l_best"] = (best[2], best[1][1])
        return [FH.arm_q(sv, "L", h)] + best[1][:1]

    def ldown(c):   # the descent is solved on the egg's pose NOW (the egg had moved 25 mm during the reach)
        p, R = obj(c, "egg_a")
        (sg, ang), seed = ST["l_best"]
        h = qh(c, LOPEN)
        u = sg * (R[:, 1] if R[1, 1] > 0 else -R[:, 1])
        a_ = FH.rot_about(u, math.radians(ang)) @ DOWN
        G = PP._wrist_pose(lshape(c), er(xs) + LOPEN, p + R @ np.array([xs, 0.0, 0.0]) + [0, 0, SP.get("l_dz", 0.005)], u, a_)
        ko = FH.keep_outs(c, "L", table=True, other_arm=False)
        s1 = FH.solve(c, "L", G, h, ko, seed=seed, restarts=False, trunk=False, iters=200)
        s0 = FH.solve(c, "L", Pose(G.p - 0.03 * a_, G.R), h, ko, seed=FH.arm_q(s1, "L", h), restarts=False, trunk=False, iters=200)
        print("KNOT l_down err mm", round(float(s0.summary()["pos_err_final_mm"]), 1), round(float(s1.summary()["pos_err_final_mm"]), 1), "egg", np.round(p, 3), flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        return [FH.arm_q(s0, "L", h), FH.arm_q(s1, "L", h)]

    def goal(c, dz):
        if "pe" not in ST:
            p, R = obj(c, "egg_a")
            ST["pe"], ST["Re"] = p.copy(), R.copy()
            ST["XR"] = IH.measure(c, "R", "egg_a")[:2]
            ST["XL"] = IH.measure(c, "L", "egg_a")[:2]
            frag = p + R @ np.array([SP.get("tap_x", -0.004), 0, -EB])
            ST["sh"] = rim_pt(c) - frag
            print("DBG tap2 egg p", np.round(p, 3), "x", np.round(R[:, 0], 2), "z", np.round(R[:, 2], 2), "frag->rim", np.round(ST["sh"], 3), flush=True)
        sh = ST["sh"].copy()
        return ST["pe"] + [sh[0], sh[1], sh[2] + dz], ST["Re"]

    def at(side, dzs):
        def f(c):
            out = []
            for dz in dzs:
                p, R = goal(c, dz)
                out.append(IH.wrist_for(ST["X" + side], p, R))
            return out
        return f

    hit = lambda c: FH.touching(c, "egg_", "bowl", SP.get("hit_N", 0.5))
    eL, eR = EFFL(SP.get("l_eff", 0.6)), EFF(SP.get("tap_eff", 0.6))
    cr = lambda c: shape(c).q(er(SP["pick_h"]) + SP.get("tight", -0.012), fingers=3)
    cL = lambda c: qh(c, SP.get("l_close", -0.012))
    hc = FH.HandTo("L", {}, T=0.5, efforts=eL, name="l_close")
    hc.q1 = cL
    gap, dn = SP.get("tap_gap", 0.035), SP.get("tap_dn", 0.025)
    Tt = 1.875 * (gap + dn) / SP["tap_v"]

    def l_on(c):    # R keeps its pinch (an idle lane lets go) until L has held the egg for 0.4 s
        if FH.touching(c, "LeftHand", ("egg_a", "egg_b"), 0.3):
            ST.setdefault("t_l", c.t)
            return c.t - ST["t_l"] > 0.4 and ST.get("l_done", False)
        ST.pop("t_l", None)
        return False
    hw = FH.HandTo("R", {}, T=0.1, efforts=eR, hold_until=l_on, name="r_wait", timeout_s=12.0)
    hw.q1 = cr
    hc.hold_until = lambda c: ST.__setitem__("l_done", True) or True
    st = [Step("r_wait", hw, lane="R", after=after_r),
          # no JointTakeoff here (it moved the R hand 30 mm for 1 s and R's index lost the egg)
          Step("l_reach", FH.JointPath("L", lreach, SP.get("l_T", 2.6), name="l_reach", hold_s=0.1), lane="L", after=after_r),
          Step("l_down", FH.JointPath("L", ldown, SP.get("ld_T", 1.2), name="l_down", hold_s=0.1), lane="L", after="l_reach"),
          Step("l_close", hc, lane="L", after="l_down"),
          Step("preR", FH.JointPath("R", knots("R", at("R", (gap,)), cr, "preR"), 0.8, efforts=eR, name="preR", hold_s=0.2), lane="R", after="l_close"),
          Step("preL", FH.JointPath("L", knots("L", at("L", (gap,)), cL, "preL"), 0.8, efforts=eL, name="preL", hold_s=0.2), lane="L", after="l_close")]
    for sd, cl_, e_ in (("R", cr, eR), ("L", cL, eL)):
        st += [Step(f"tap{sd}", FH.JointPath(sd, knots(sd, at(sd, (-dn,)), cl_, f"tap{sd}"), Tt, efforts=e_, until=hit, name=f"tap{sd}", hold_s=SP.get("tap_hold", 0.0)), lane=sd, after="preR"),
               Step(f"back{sd}", FH.JointPath(sd, knots(sd, at(sd, (SP.get("back_dz", 0.03),)), cl_, f"back{sd}"), 0.8, efforts=e_, name=f"back{sd}", hold_s=0.5), lane=sd, after="tapL")]
    return st

# ---------------------------------------------------------------- controlled one-hand crack, open over the bowl
def meas_q(c, names):
    """Measured joint angles of position actuators `names` (the command of an over-closed finger leads the joint)."""
    jn = {n: i for i, n in enumerate(c.info["joint_names"])}
    q = dict(FH.commanded(c, list(names)))
    for a in c.info["actuators"]:
        if a["name"] in q and a.get("kind") != "tendon" and a.get("target") in jn:
            q[a["name"]] = float(c.obs["qpos"][jn[a["target"]]])
    return q


def crack_steps(after):
    """R keeps the cap pinch on half B. A short tap of the fragment on the rim that ends at the first shell-rim
    contact and backs off at once (no follow-through); at the hit the over-closed pinch is relaxed to the measured
    finger pose (+ rel_k of the over-close) at a low effort, so the unlocked half is not squeezed open. The egg then
    goes over the bowl's centre and the wrist turns it about y so half A swings down on the membrane hinge."""
    cl = CLQ
    e, e2 = EFF(SP.get("tap_eff", 0.6)), EFF(SP.get("rel_eff", 0.3))
    gap, dn = SP.get("tap_gap", 0.035), SP.get("tap_dn", 0.025)

    def tap_pt(c, dz):
        return rim_pt(c) - ST["Rl"] @ np.array([SP.get("tap_x", -0.0025), 0, -EB]) + [0, 0, dz]

    def at(dz):
        def f(c):
            ST["qm_pre"] = meas_q(c, list(cl(c)))
            n, sh = int(SP.get("tap_n", 1)), np.zeros(3)
            if SP.get("tap_fix", 0):
                # the descent starts from where the egg IS (the hold above the rim was 4 mm off the plan in a dev run) and
                # runs straight down through tap_n knots (one knot swung the egg 4 mm sideways on the way down)
                pe = obj(c, "egg_b")[0]
                sh = tap_pt(c, gap) - pe
                sh[2] = 0.0
                print("DBG tap_fix: egg off the planned hold mm", np.round(-sh * 1e3, 1), flush=True)
                sh = np.clip(sh, -0.008, 0.008) * float(SP.get("tap_fix", 0))
            return [IH.wrist_for(ST["X"], tap_pt(c, gap + (dz - gap) * i / n) + sh, ST["Rl"]) for i in range(1, n + 1)]
        return f

    def hit(c):
        h = FH.touching(c, "egg_", "bowl", SP.get("hit_N", 0.5))
        if h:
            ST["t_hit"] = c.t
        return h

    def brk(c):   # `tap2_skip`: the shell is already cracked through by the first tap: no second tap (a second tap knocked the egg out)
        return bool(SP.get("tap2_skip", 0)) and int(c.obs["extra"].get("egg_crack_broken", 0)) == 1

    def tap2_k(c):
        if brk(c):
            return back(c)
        return [IH.wrist_for(ST["Xb"], ST["pb"] - [0, 0, SP.get("dn2", 0.006)], ST["Rb"])]

    def hit2(c):
        if brk(c):
            return True
        return FH.touching(c, "egg_a", "bowl", SP.get("hit2_N", 1.0)) or FH.touching(c, "egg_b", "bowl", SP.get("hit2_N", 1.0))

    def rel(c):
        if "qrel" not in ST:
            qc = cl(c)
            qm = meas_q(c, list(qc))
            if SP.get("rel_pre", 0) and "qm_pre" in ST:
                # the finger pose measured in the static hold before the tap (at the hit the impact has pushed the
                # fingers open: y2, the relaxed hand then no longer held the egg and left it on the rim)
                print("DBG rel: hit vs pre finger pose max deg", round(math.degrees(max(abs(qm[n] - ST["qm_pre"][n]) for n in qm)), 1), flush=True)
                qm = ST["qm_pre"]
            k = SP.get("rel_k", 0.15)
            ST["qrel"] = {n: qm[n] + k * (qc[n] - qm[n]) for n in qc}
            X = IH.measure(c, "R", "egg_b")
            ST["Xb"], ST["pb"], ST["Rb"] = (X[0], X[1]), X[2].copy(), X[3].copy()
            ST["pa"] = obj(c, "egg_a")[0].copy()
            print("DBG hit t", round(c.t, 3), "egg_b p", np.round(X[2], 3), "x", np.round(X[3][:, 0], 2), "z", np.round(X[3][:, 2], 2),
                  "crk", round(float(c.obs["extra"].get("egg_crack_x", 0)), 3), flush=True)
        return ST["qrel"]

    def back(c):
        rel(c)
        return [IH.wrist_for(ST["Xb"], ST["pb"] + [0, 0, SP.get("back_dz", 0.012)], ST["Rb"])]

    def over_p(c):
        p, k = bowl(c)
        a, r = math.radians(SP["rim_ang"]), SP.get("ov_r", 0.0)   # ov_r < 0: toward the side away from the tapped rim
        return np.array([p[0] + r * math.cos(a), p[1] + r * math.sin(a), p[2] + float(k["dims"]["height"]) + SP.get("ov_h", 0.05)])

    def over(c):
        return [IH.wrist_for(ST["Xb"], over_p(c), ST["Rb"])]

    def opened(c, d0=0.0, d1=None):
        n = int(SP.get("open_n", 3))
        d1 = SP.get("open_deg", 80.0) if d1 is None else d1
        hinge = ST["Rb"] @ np.array([0.0, 0.0, EB])
        ax = Y   # world y (b1: the egg's own y axis, yawed with rim_ang, left the last knots 34-80 mm short and the egg fell)
        out = []
        for i in range(1, n + 1):
            Rr = FH.rot_about(ax, -math.radians(d0 + (d1 - d0) * i / n))
            out.append(IH.wrist_for(ST["Xb"], over_p(c) + hinge - Rr @ hinge, Rr @ ST["Rb"]))
        return out

    # `regrip`: after the back-off the pinch closes again to its tight command (the hit turned the egg 4 deg
    # in the relaxed pinch and the middle pad lost it; the two-finger hold dropped the egg in the opening turn)
    rg = SP.get("regrip", 0)
    e3 = EFF(SP["rg_eff"]) if rg and SP.get("rg_eff") else e if rg else e2
    RF = {"f": 0.0}
    def regrip_q(c):   # closes along the pinch's own shape (up to rg_w past the width) until the MIDDLE pad carries rg_N again
        if "rg_q1" not in ST:
            ST["rg_q1"] = dict(cl(c)) if not SP.get("rg_w") else shape(c).q(er(SP["pick_h"]) - SP["rg_w"], fingers=3)
            ST["qrel"] = dict(ST["rg_q1"])
        return ST["rg_q1"]
    def rg_until(c):
        if not SP.get("rg_w"):
            return False
        f = FH.link_force(c, "R", "egg_b", finger="middle")
        RF["f"] += 0.3 * (f - RF["f"])
        ST["qrel"] = {n: float(v) for n, v in FH.commanded(c, list(regrip_q(c))).items()}
        if RF["f"] >= float(SP.get("rg_N", 4.0)):
            print("DBG regrip: middle N", round(RF["f"], 1), "thumb N", round(FH.link_force(c, "R", "egg_b", finger="thumb"), 1), "t", round(c.t, 2), flush=True)
            return True
        return False
    hr = FH.HandTo("R", {}, T=SP.get("rg_T", 0.4), efforts=e, until=rg_until, name="regrip")
    hr.q1 = regrip_q
    RG = [Step("regrip", hr, lane="R", after="tap2_stop")] if rg else []
    if rg and (SP.get("rg_seq") or SP.get("pre_seq")):
        # `rg_seq`: the hit slides a pad up over the cap's dome; the finger's distal joints then curl past the top of
        # the egg and closing further never touches (z3, a2). Re-seat as a person does after cracking: one finger at a time
        # opens and straightens (rg_open past the width, curl rg_curl), then closes slowly as a straighter finger that reaches
        # further down the dome (curl rg_curl2, mcp up to rg_mcp past the tight command) until its pad carries rg_N; the other
        # pads keep their hold meanwhile (closing the whole shape squeezed the egg out: y8)
        er3 = EFF(SP.get("rg_eff", 0.3))
        def mk(fg, rel=rel, key="qrel", N=None):
            F = {"f": 0.0}
            only = fg.endswith("+")   # "index+": no opening, the finger only closes a little further (mcp) to rg_N
            fg = fg.rstrip("+")
            def op(c):
                qo = shape(c).q(er(SP["pick_h"]) + float(SP.get("rg_open", 0.02)), fingers=3)
                q = {n: (qo[n] if fg in n else v) for n, v in rel(c).items()}
                for n in q:
                    if fg + "_curl" in n:
                        q[n] = float(SP.get("rg_curl", 0.5))
                return q
            def clo(c):
                if "rg_q1_" + fg + key not in ST:
                    qt = rel(c) if only else cl(c)
                    q = {n: (qt[n] if fg in n else v) for n, v in rel(c).items()}
                    for n in q:
                        if fg + "_curl" in n and not only:
                            q[n] = float(SP.get("rg_curl2", 0.6))
                        if fg + "_mcp_flex" in n:
                            q[n] += float(SP.get("rg_mcp", 0.35))
                    ST["rg_q1_" + fg + key] = q
                return ST["rg_q1_" + fg + key]
            def until(c):
                f = FH.link_force(c, "R", "egg_b", finger=fg)
                F["f"] += 0.5 * (f - F["f"])
                ST[key] = {n: float(v) for n, v in FH.commanded(c, list(clo(c))).items()}
                if F["f"] >= float(SP.get("rg_N", 4.0) if N is None else N):
                    print("DBG reseat", fg, "N", round(F["f"], 1), "pads thumb / index / middle", [round(FH.link_force(c, "R", "egg_b", finger=x), 1) for x in ("thumb", "index", "middle")], "t", round(c.t, 2), flush=True)
                    return True
                return False
            ee = er3 if key == "qrel" else e
            ho = FH.HandTo("R", {}, T=SP.get("rg_To", 0.35), efforts=ee, name="rg_o_" + fg + key)
            ho.q1 = op
            hc_ = FH.HandTo("R", {}, T=SP.get("rg_T", 1.6), efforts=ee, until=until, name="rg_c_" + fg + key)
            hc_.q1 = clo
            return (None if only else ho), hc_
        RG0, RG, prev = RG, [], "tap2_stop"
        for fg in SP.get("rg_seq") or []:
            ho, hc_ = mk(fg)
            fg = fg.rstrip("+")
            if ho is not None:
                RG += [Step("rg_o_" + fg, ho, lane="R", after=prev)]
                prev = "rg_o_" + fg
            RG += [Step("rg_c_" + fg, hc_, lane="R", after=prev)]
            prev = "rg_c_" + fg
        if RG:
            RG[-1] = Step("regrip", RG[-1].skill, lane="R", after=RG[-1].after) if hasattr(RG[-1], "skill") else RG[-1]
        else:
            RG = RG0
    PRE = []
    if rg and SP.get("pre_seq"):
        # `pre_seq`: the same one-finger re-seat BEFORE the tap, in the static hold over the rim (the pick leaves the
        # middle pad high on the dome, 32-39 deg up, at 7 N; the baked pick has it 17-25 deg up at 13-17 N); every later
        # knot carries the hand command it ended with (CLQ reads ST["sq_q"])
        tight0 = lambda c: dict(ST["pre_q0"]) if "pre_q0" in ST else ST.setdefault("pre_q0", dict(cl(c)))
        for fg in SP["pre_seq"]:
            ho, hc_ = mk(fg, rel=tight0, key="sq_q", N=SP.get("pre_N", 8.0))
            fg = fg.rstrip("+")
            if ho is not None:
                PRE += [Step("pre_o_" + fg, ho, lane="R", after=after)]
                after = "pre_o_" + fg
            PRE += [Step("pre_c_" + fg, hc_, lane="R", after=after)]
            after = "pre_c_" + fg
    if PRE and SP.get("pre_meas", 0):
        # `pre_meas`: the re-seat yaws the egg in the hand (8 deg in a dev run): the in-hand pose is measured again and
        # the egg brought back to its planned pose over the rim, so the tap is aimed with the egg's true pose
        def reaim(c):
            X = IH.measure(c, "R", "egg_a")
            R0_, p0_ = ST["X"][0], ST["X"][1]
            print("DBG pre_meas: in-hand shift mm", np.round((np.asarray(X[1]) - np.asarray(p0_)) * 1e3, 1), "rot deg",
                  round(math.degrees(math.acos(float(np.clip((np.trace(np.asarray(R0_).T @ np.asarray(X[0])) - 1) / 2, -1, 1)))), 1), flush=True)
            ST["X"] = (X[0], X[1])
            return [IH.wrist_for(ST["X"], tap_pt(c, gap), ST["Rl"])]
        PRE += [Step("re_aim", FH.JointPath("R", knots("R", reaim, cl, "re_aim"), SP.get("reaim_T", 0.8), efforts=e, name="re_aim", hold_s=0.3), lane="R", after=after)]
        after = "re_aim"
    steps = PRE + [Step("tap", FH.JointPath("R", knots("R", at(-dn), cl, "tap"), 1.875 * (gap + dn) / SP["tap_v"], efforts=e, until=hit, name="tap", hold_s=0.0), lane="R", after=after),
            Step("tap_stop", FH.JointPath("R", knots("R", back, rel, "tap_stop"), SP.get("stop_T", 0.3), efforts=e2, name="tap_stop", hold_s=0.3), lane="R", after="tap"),
            # second, slower tap on the same spot: the first breaks the fragment's hinge (crack_x ~0.09), the lock's tooth
            # lifts only past ~0.15 rad; ends when the rim meets the shell beside the fragment
            Step("tap2", FH.JointPath("R", knots("R", tap2_k, rel, "tap2"),
                                      1.875 * (SP.get("back_dz", 0.012) + SP.get("dn2", 0.006)) / SP.get("tap2_v", 0.3), efforts=e2, until=hit2, name="tap2", hold_s=0.0), lane="R", after="tap_stop"),
            Step("tap2_stop", FH.JointPath("R", knots("R", back, rel, "tap2_stop"), SP.get("stop_T", 0.3), efforts=e2, name="tap2_stop", hold_s=0.3), lane="R", after="tap2"),
            ] + RG + [
            Step("over", FH.JointPath("R", knots("R", over, rel, "over"), SP.get("over_T", 1.2), efforts=e3, name="over", hold_s=0.2), lane="R", after="regrip" if rg else "tap2_stop"),
            Step("open", FH.JointPath("R", knots("R", opened, rel, "open"), SP.get("open_T", 1.6), efforts=e3, name="open", hold_s=SP.get("open_hold", 1.0)), lane="R", after="over")] + (
        # turn part of the way back: half A (hanging open, a cup facing up-outward) tips its rest into the bowl
        [Step("pour", FH.JointPath("R", knots("R", lambda c: opened(c, SP["open_deg"], SP["pour_deg"]), rel, "pour"), SP.get("pour_T", 1.6), efforts=e3, name="pour",
                                   hold_s=SP.get("pour_hold", 0.3 if SP.get("fin", 0) >= 1 or SP.get("fin2", 0) >= 1 else 1.2)), lane="R", after="open")] if SP.get("pour_deg") is not None else [])
    return steps


# ---------------------------------------------------------------- finish: shell aside, lid shut, homes
def _done(name):
    return lambda c: c.blackboard.get("steps", {}).get(name) in ("done", "failed", "skipped")


class HandToFn(FH.HandTo):
    """HandTo whose goal is a callable of ctx (read at start)."""
    def __init__(self, side, fn, **kw):
        super().__init__(side, {}, **kw)
        self.q1 = fn


LHOOK_Q = {**LIDF_Q, "index_mcp_flex": 1.25, "index_curl": 0.15}   # palm down, the index pointing down from its knuckle


def finish_steps(after):
    """R sets the (re-closed) shell down on the table in front of the bowl while the L index comes down on half A and
    steadies it; R lets go and backs off; L closes the carton lid (fingertip on the lid's front wall along its arc,
    then on its top), both hands go home and the trunk comes back upright."""
    from _lib import jointhome as JH
    from _lib.tipservo import TipServo
    q = hq("L", LHOOK_Q)
    e2 = EFF(SP.get("rel_eff", 0.3))
    L = {}

    def zt(c):
        return float(c.info["constants"]["table"]["z_top"])

    def a_land(c):     # the egg's centre (egg_a frame) once it lies on the table
        xy = SP.get("aside_xy", [0.06, 0.10])
        return np.array([xy[0], xy[1], zt(c) + EB + SP.get("aside_dz", 0.002)])

    def b_at(c, dz):   # half B's frame for the closed egg at a_land + dz, attitude as at the tap
        return a_land(c) + [0, 0, dz] - (ST["pa"] - ST["pb"])

    def aside(c):
        p0, k = bowl(c)
        hinge = ST["Rb"] @ np.array([0.0, 0.0, EB])
        z0 = p0[2] + float(k["dims"]["height"]) + SP.get("ov_h", 0.05)
        out = []
        for f, d in ((0.45, 0.6 * SP["pour_deg"]), (0.8, 0.2 * SP["pour_deg"]), (1.0, 0.0)):
            Rr = FH.rot_about(Y, -math.radians(d))
            b1 = b_at(c, SP.get("aside_hov", 0.03))
            pb = np.array([p0[0] + f * (b1[0] - p0[0]), p0[1] + f * (b1[1] - p0[1]), z0 + (b1[2] - z0) * max(0.0, (f - 0.45) / 0.55)])
            out.append(IH.wrist_for(ST["Xb"], pb + hinge - Rr @ hinge, Rr @ ST["Rb"]))
        return out

    def lpose(c):
        if "pf" not in L:
            pf = dd.pad_frame(c, "L", q, fingers=("Index",), point="tips")
            P = dd.pad_pose(pf, np.zeros(3), DOWN, FH.unit(np.asarray(SP.get("l_f", [0.25, 1.0, 0.0]), float)), 0.0, n_w=DOWN)
            L["pf"], L["pt"], L["R"] = pf, np.asarray(pf[0], float), np.asarray(P.R, float)
            L["ko"] = FH.keep_outs(c, "L", table=True, other_arm=False)
        return L

    def a_top(c, meas=False):
        if meas:
            p, R = obj(c, "egg_a")
            return p - 0.012 * R[:, 0] + [0, 0, 0.0195]
        ax = ST["Rb"][:, 0] * (1.0 if float((ST["pb"] - ST["pa"]) @ ST["Rb"][:, 0]) > 0 else -1.0)   # A -> B along the egg
        return a_land(c) - 0.012 * ax + [0, 0, 0.0195]

    def l_reach(c):
        lpose(c)
        P = Pose(a_top(c) + [0, 0, SP.get("l_hov", 0.035)] - L["R"] @ L["pt"], L["R"])
        return lap_via(c, P) + [P]

    def l_touch(c):
        lpose(c)
        return [{"p": a_top(c) + [0, 0, -0.002], "R": L["R"], "T": SP.get("touch_T", 0.6)},
                {"p": lambda cc: a_top(cc, True) + [0, 0, -0.002], "R": L["R"], "T": 0.25, "servo": 1, "Tf": 0.2}]

    def landed(c):
        return FH.touching(c, "egg_", "table", 0.3)

    def r_open(c):
        return shape(c).q(er(SP["pick_h"]) + SP.get("rel_w", 0.03), fingers=3)

    def r_back(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist("R")
        return [Pose(np.asarray(W.p, float) + np.asarray(SP.get("back_d", [0.03, -0.02, 0.06])), np.asarray(W.R, float))]

    def lid_wps(c):
        lpose(c)
        k = c.info["constants"]["objects"]["carton"]
        p, R = obj(c, "carton")
        H = p + R @ np.asarray(k["lid_hinge_local"], float)
        u = lambda th: R @ np.array([0.0, -math.cos(math.radians(th)), math.sin(math.radians(th))])
        n = lambda th: R @ np.array([0.0, math.sin(math.radians(th)), math.cos(math.radians(th))])
        th0 = math.degrees(float(c.obs["extra"].get("carton_lid_q", math.radians(150.0))))
        up = np.array([0.0, 0.0, 1.0])
        W = lambda th, r, o: H + r * u(th) + o * n(th) + SP.get("lid_x", 0.0) * R[:, 0]
        w = [{"p": W(0, 0.06, 0.0) + 0.16 * up, "R": L["R"], "T": SP.get("lid_T0", 1.3)},
             {"p": W(th0, 0.104, 0.010) + 0.03 * R[:, 1] + 0.06 * up, "R": L["R"], "T": 0.7},
             {"p": W(th0, 0.114, 0.010), "R": L["R"], "T": 0.5, "servo": 1, "Tf": 0.25}]
        for th in (135, 120, 105, 90):
            if th < th0 - 5:
                w.append({"p": W(th, 0.100, 0.010), "R": L["R"], "T": SP.get("arc_T", 0.3)})
        w += [{"p": W(75, 0.102, 0.016), "R": L["R"], "T": SP.get("arc_T", 0.3)},
              {"p": W(60, 0.103, 0.027), "R": L["R"], "T": SP.get("arc_T", 0.3)}]
        for th in (40, 20):
            w.append({"p": W(th, 0.085, 0.028), "R": L["R"], "T": SP.get("arc_T", 0.3)})
        w.append({"p": W(0, 0.080, 0.030 - SP.get("lid_press", 0.004)), "R": L["R"], "T": 0.35, "servo": 1, "Tf": 0.2})
        w.append({"p": W(0, 0.080, 0.03) + 0.07 * up - 0.03 * R[:, 1], "R": L["R"], "T": 0.6})
        return w

    rel = lambda c: ST["qrel"]
    st = [Step("aside", FH.JointPath("R", knots("R", aside, rel, "aside"), SP.get("aside_T", 2.2), efforts=e2, name="aside", hold_s=0.0), lane="R", after=after),
          Step("L_reach", FH.JointPath("L", knots("L", l_reach, q, "L_reach", table=True), SP.get("lreach_T", 2.1), name="L_reach", hold_s=0.0), lane="L", after=after),
          Step("set", FH.JointPath("R", knots("R", lambda c: [IH.wrist_for(ST["Xb"], b_at(c, -0.006), ST["Rb"])], rel, "set"), SP.get("set_T", 0.6), efforts=e2,
                                   until=landed, name="set", hold_s=0.1), lane="R", after="aside", when=_done("L_reach")),
          Step("L_touch", TipServo("L", l_touch, lambda c: L["pt"], q, ko=lambda c: L["ko"], name="L_touch"), lane="L", after="L_reach", when=_done("aside")),
          Step("R_rel", HandToFn("R", r_open, T=0.4, efforts=e2, name="R_rel"), lane="R", after="set", when=_done("L_touch")),
          Step("R_back", FH.JointPath("R", knots("R", r_back, r_open, "R_back"), 0.7, name="R_back", hold_s=0.0), lane="R", after="R_rel"),
          Step("L_hold", FH.HandTo("L", q, T=0.1, hold_until=_done("R_rel"), name="L_hold", timeout_s=20.0), lane="L", after="L_touch")]
    if SP.get("fin", 0) >= 2:
        st.append(Step("L_lid", TipServo("L", lid_wps, lambda c: L["pt"], q, ko=lambda c: L["ko"], name="L_lid", timeout_s=30.0), lane="L", after="L_hold"))
    if SP.get("fin", 0) >= 3:
        st += [Step("R_home", JH.JointHome("R", trunk=True, gate="L_lid", gate_timeout_s=40.0, retreat=None, scene=("bowl", "egg_a", "egg_b")), lane="R", after="R_back"),
               Step("L_home", JH.JointHome("L", scene=("carton", "carton_lid", "bowl", "egg_a", "egg_b")), lane="L", after="L_lid")]
    return st


# ---------------------------------------------------------------- close the lid from 150 deg (L), after the egg work
def close2_steps(after, test=False, when=None):
    """The lid lies open at 150 deg (the picking hand knocks it there), its pushable faces behind the hinge. Probe 5
    (plan-time): a palm-down left hand with a nearly straight index reaches over the lid's free edge with
    the trunk leaned c2_flex and turned c2_rot (every waypoint < 0.5 mm). The fingertip comes down behind the lid's front
    wall (the lip that now stands up at the back), presses on it and brings it up and forward along its arc by friction
    (lid 0.8); near the vertical, where the hinge holds the lid, the finger goes over the lip's rear corner and pushes the
    lid down by that corner, then by its top face, to shut. Then off and up while the trunk comes back upright."""
    from _lib import leanreach as LR
    q = hq("L", {**LIDF_Q, "index_mcp_flex": SP.get("c2_mcp", 0.25)})
    PAT = int(SP.get("c2_pat", 1))   # 1 = pat with the index pad alone (other fingers extended, above it)
    qp = hq("L", {**LIDF_Q, "index_mcp_flex": SP.get("c2_pat_mcp", 0.55), "index_curl": 0.15, **{f"{f}_{j}": v for f in ("middle", "ring", "little")
                  for j, v in (("mcp_flex", SP.get("c2_pat_ext", -0.1)), ("curl", 0.05))},
                  # a1: the abducted thumb hung below the tilted palm and landed on the lid (10 N, carried it up): thumb in the palm's plane
                  "thumb_cmc_flex": 0.0, "thumb_cmc_abd": SP.get("c2_pat_tab", 0.0), "thumb_cmc_opp": 0.0, "thumb_mcp_flex": 0.1, "thumb_ip_flex": 0.1}) if PAT else q
    G = {}
    V2 = int(SP.get("c2_v", 2)) >= 2

    def tq(c):
        if "tq" not in G:
            G["tq"] = LR.posture(c, flex=SP.get("c2_flex", 24.0), rot=SP.get("c2_rot", -16.0), base=ST["trunk0"])
            print("DBG c2 trunk deg", {k: round(math.degrees(v), 1) for k, v in G["tq"].items() if abs(v) > 0.01}, flush=True)
        return G["tq"]

    def tq2(c):   # the trunk comes part of the way back up while the lid comes over (the hand then works nearer the body)
        if "tq2" not in G:
            G["tq2"] = LR.posture(c, flex=SP.get("c2_flex2", 14.0), rot=SP.get("c2_rot2", -8.0), base=ST["trunk0"])
        return G["tq2"]

    def geo(c):
        if "pt" not in G:
            pf = dd.pad_frame(c, "L", q, fingers=("Index",), point="tips")
            P = dd.pad_pose(pf, np.zeros(3), DOWN, Y, 0.0, n_w=DOWN)
            G["pt"], G["R"] = np.asarray(pf[0], float), np.asarray(P.R, float)
            ph = dd.pad_frame(c, "L", q, fingers=("Index",), point="hook")
            G["f"], G["up"] = G["R"] @ np.asarray(ph[1], float), -(G["R"] @ np.asarray(ph[2], float))
            print("DBG c2 finger dir", np.round(G["f"], 2), "up", np.round(G["up"], 2), flush=True)
            # the pat hand (index pad flat and lowest, the other fingers straight and above it)
            pf2 = dd.pad_frame(c, "L", qp, fingers=("Index",), point="pads")
            P2 = dd.pad_pose(pf2, np.zeros(3), DOWN, Y, 0.0, n_w=DOWN)
            G["pt2"], G["R2"] = np.asarray(pf2[0], float), np.asarray(P2.R, float)
        k = c.info["constants"]["objects"]["carton"]
        p, R = obj(c, "carton")
        G["H"] = p + R @ (np.asarray(k["lid_hinge_local"], float) + [SP.get("c2_x", -0.07), 0, 0])
        G["u"] = lambda th: R @ np.array([0.0, -math.cos(math.radians(th)), math.sin(math.radians(th))])
        G["n"] = lambda th: R @ np.array([0.0, math.sin(math.radians(th)), math.cos(math.radians(th))])
        return lambda th, r, o: G["H"] + r * G["u"](th) + o * G["n"](th)

    def pose(x):
        return Pose(np.asarray(x, float) + G.get("b", 0.0) - G["R"] @ G["pt"], G["R"])

    def tips(c):   # measured and commanded fingertip
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist("L")
        pm = np.asarray(W.p, float) + np.asarray(W.R, float) @ G["pt"]
        k.set_commanded(c.cmd.targets); k._fk()
        W = k.wrist("L")
        pc = np.asarray(W.p, float) + np.asarray(W.R, float) @ G["pt"]
        k.sync(c.obs["mj_qpos"])
        return pm, pc

    def lid_deg(c):
        return math.degrees(float(c.obs["extra"].get("carton_lid_q", 0.0)))

    def th_now(c):   # the lid's MEASURED angle once it lies open (the cut test reaches while it still falls: 150)
        a = lid_deg(c)
        return a if a > 120.0 and not test else 150.0

    def reach(c):
        T = geo(c)
        P = pose(T(th_now(c), 0.135, -0.03))
        if test:   # clear of the lid's sweep while it falls open
            return [Pose(P.p + [0.0, -0.03, 0.08], P.R)]
        # take-off from the lap with the trunk as the egg work left it (leaned): a via beside the body, elbow out
        # (probe 7: wrist x -0.30, y -0.16, 13 cm above the table solves to 0.1 mm; lap_via's y -0.24 is 15-50 mm out)
        zt = float(c.info["constants"]["table"]["z_top"])
        # f2: a straight joint path to the pre point came in low and dragged the fingertip over the lid, and the arm was
        # still 3-4 cm off when the bias was read: arrive ABOVE the lid (as the cut test does) and wait 0.5 s
        return [Pose(np.array(SP.get("c2_via", [-0.30, -0.16, zt + 0.13])), P.R), Pose(P.p + [0.0, -0.03, SP.get("c2_pre_dz", 0.11)], P.R)]

    # the cut test's arm posture at the pre pose (measured at 7.7 s: elbow under the hand, shoulder turned out).
    # f4 came from the lap via in the elbow-out branch (shoulder rot -16, pronation +37) and hung 49 mm low there.
    C2_SEED = {f"L_{k}": math.radians(v) for k, v in (("clav_elev", 34.2), ("clav_prot", -15.2), ("shoulder_flex", 90.5), ("shoulder_abd", 28.6),
               ("shoulder_rot", 57.4), ("elbow_flex", 33.5), ("forearm_pron", -21.6), ("wrist_flex", -12.0), ("wrist_dev", 24.1))}
    seeds_reach = None if test or not SP.get("c2_seed", 1) else (lambda c: [None, C2_SEED])

    def servo_wps(c):
        """Closed-loop landing. Hover 3 cm above and behind the free edge (edge from the measured lid angle), servo
        the measured tip error out in free air, come down behind the lip, then in toward it until the finger touches."""
        T = geo(c)
        th = lid_deg(c)
        G["ko"] = FH.keep_outs(c, "L", table=True, other_arm=False)
        G["tqs"] = FH.commanded(c, list(tq(c)))
        o = SP.get("c2_o", 0.018)
        print("DBG c2 servo lid deg", round(th, 1), flush=True)
        return [{"p": T(th, SP.get("c2_rh", 0.135), -0.03), "R": G["R"], "T": 0.6, "servo": 3, "Tf": 0.3},
                {"p": T(th, SP.get("c2_rd", 0.132), o), "R": G["R"], "T": 0.7, "servo": 1, "Tf": 0.25},
                {"p": T(th, 0.100, o), "R": G["R"], "T": 1.0}]

    def tq_reach(c):
        return tq(c) if test else [LR.trunk_q(c), tq(c)]

    def touch(c):
        T = geo(c)
        pm, pc = tips(c)
        G["b"] = np.clip(pc - pm, -SP.get("c2_bmax", 0.06), SP.get("c2_bmax", 0.06))
        print("DBG c2 bias mm", np.round(G["b"] * 1e3, 1), "lid deg", round(lid_deg(c), 1), flush=True)
        return [pose(T(150.0, 0.135, -0.03))] + [pose(T(150.0, 0.118, SP.get("c2_o", 0.014))), pose(T(150.0, 0.096, SP.get("c2_o", 0.014)))]

    def hit(c):
        return dd.hand_force_on(c, "L", ("carton_lid",)) > SP.get("c2_N", 0.3)

    def arc(c):
        T = geo(c)
        if SP.get("c2_servo", 1):
            G["b"] = np.asarray(servo_sk.bias, float).copy()
        pm, pc = tips(c)   # the bias stays the free-air one read before the touch (in contact pc - pm is the press, not the sag)
        th0, d = lid_deg(c), pm - G["H"]
        r, o = float(d @ G["u"](th0)), float(d @ G["n"](th0))
        G["ro"] = (r - SP.get("c2_press", 0.012), o)
        print("DBG c2 arc from lid deg", round(th0, 1), "tip r o mm", round(r * 1e3, 1), round(o * 1e3, 1), "bias mm", np.round(G["b"] * 1e3, 1), flush=True)
        ths = [a for a in (135.0, 120.0, 105.0) if a < th0 - 5] + [SP.get("c2_sw", 90.0)]
        if V2:   # one continuous drag over the top and down the near side; the lid falls shut from ~45 deg (until=fell)
            ths = [a for a in (135.0, 120.0, 105.0, 90.0, 75.0, 60.0, 45.0, SP.get("c2_sw2", 35.0)) if a < th0 - 5]
        G["ths"] = ths
        return [pose(T(th, G["ro"][0], o)) for th in ths]

    def tq_arc(c):   # the trunk comes part of the way back up along the arc (the hand then works nearer the body)
        a, b = tq(c), tq2(c)
        return [{n: a[n] + min(max((150.0 - th) / 105.0, 0.0), 1.0) * (b[n] - a[n]) for n in a} for th in G["ths"]]

    def arc_tq(c):   # (knots calls tq before the poses: the angles are set there, so solve the poses first)
        if "ths_for" not in G or G["ths_for"] != c.t:
            arc(c); G["ths_for"] = c.t
        return tq_arc(c)

    def fell(c):
        return lid_deg(c) < SP.get("c2_fall", 25.0)

    def pat_wps(c):
        """The lid has come down. The tip goes over the top plate (2.5 cm above it, error servoed out in free
        air), then slowly down until it touches: a light pat that leaves the lid shut (no stale far-reach bias here:
        t1 pressed 3 cm 'into' the 2 mm plate with it and the fingertip went through)."""
        T = geo(c)
        G["ko"] = FH.keep_outs(c, "L", table=True, other_arm=False)
        G["tqs2"] = FH.commanded(c, list(tq(c)))
        # t2: a pat at r 0.080 laid the finger across the lid's front top corner (a 2 mm wall: the contact normal came out
        # horizontal and the lid followed the finger up on leaving). So: off the lip, over the corner with 3 cm to spare, onto
        # the MIDDLE of the top plate at the lid's measured angle, and down with it along its arc.
        th, rp, R = lid_deg(c), SP.get("c2_pat_r", 0.060), G["R"]
        print("DBG c2 pat from lid deg", round(th, 1), flush=True)
        if PAT:   # off the lip and UP first (the hand re-shapes and tilts there, clear of the lid), over the plate's
            # middle (error servoed out in free air), down onto it along the plate's normal, then down with the lid to shut
            R, po = G["R2"], SP.get("c2_pat_o", 0.027)
            # a1: the lid followed the leaving finger 46 -> 68 deg: leave the lip along ITS normal (outward) first, and take
            # the plate's place from the lid's angle measured at each waypoint
            A = lambda r, o, f=1.0: (lambda c2: T(f * lid_deg(c2), r, o))
            return [{"p": T(th, 0.150, 0.012), "R": R, "T": 0.7}, {"p": A(0.150, 0.075), "R": R, "T": 0.6}, {"p": A(rp, 0.075), "R": R, "T": 0.7, "servo": 2, "Tf": 0.45},
                    {"p": A(rp, 0.040), "R": R, "T": 0.5}, {"p": A(rp, 0.034, 0.5), "R": R, "T": 0.6},
                    {"p": T(0.0, rp, po), "R": R, "T": 0.6}, {"p": T(0.0, rp, po), "R": R, "T": 0.4}]
        return [{"p": T(th, 0.145, 0.012), "R": R, "T": 0.4}, {"p": T(th, 0.140, 0.062), "R": R, "T": 0.5},
                {"p": T(th, rp, 0.062), "R": R, "T": 0.7, "servo": 2, "Tf": 0.3}, {"p": T(th, rp, 0.036), "R": R, "T": 0.4},
                {"p": T(0.5 * th, rp, 0.034), "R": R, "T": 0.5}, {"p": T(0.0, rp, 0.030), "R": R, "T": 0.5}]

    def pat_hit(c):
        if PAT:   # shut and pressed for 0.3 s
            if not (lid_deg(c) < 3.0 and dd.hand_force_on(c, "L", ("carton_lid",)) > SP.get("c2_pat_N", 0.8)):
                G["t_shut"] = None
                return False
            G["t_shut"] = c.t if G.get("t_shut") is None else G["t_shut"]
            return c.t - G["t_shut"] >= 0.3
        return lid_deg(c) < 3.0 and dd.hand_force_on(c, "L", ("carton_lid",)) > SP.get("c2_pat_N", 0.8)

    def close(c):
        T = geo(c)
        th0 = lid_deg(c)
        print("DBG c2 close from lid deg", round(th0, 1), "bias mm", np.round(G["b"] * 1e3, 1), flush=True)
        C = lambda th, d: T(th, 0.104, 0.030) + d * G["f"] + SP.get("c2_up", 0.0) * G["up"]
        # off the lip (straight up), back over its rear corner, down onto it: the finger's underside then rides that corner
        zu = np.array([0.0, 0.0, 0.015])
        out = [pose(T(th0, G["ro"][0], G["ro"][1]) + zu), pose(C(th0, 0.02) + zu), pose(C(th0, 0.02))]
        out += [pose(C(th, 0.02)) for th in (55.0,) if th < th0 - 3] + [pose(C(40.0, 0.012)),
                pose(T(25.0, 0.094, 0.034)), pose(T(10.0, 0.090, 0.033)), pose(T(0.0, 0.090, 0.030 - SP.get("c2_shut", 0.004)))]
        return out

    def off(c):
        T = geo(c)
        G["b"] = 0.0
        if V2 and PAT:   # straight UP 3 cm from where the pad IS (the plate's normal), then back and up
            k = c.kin
            k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
            W = k.wrist("L")
            x = np.asarray(W.p, float) + np.asarray(W.R, float) @ G["pt2"]
            P2 = lambda y: Pose(np.asarray(y, float) - G["R2"] @ G["pt2"], G["R2"])
            return [P2(x + np.array([0.0, 0.0, 0.03])), P2(x + np.array([0.0, -0.05, 0.09]))]
        if V2:   # straight up off the plate first
            x = T(0.0, SP.get("c2_pat_r", 0.060), 0.036)
            return [pose(x + np.array([0.0, 0.0, 0.03])), pose(x + np.array([0.0, -0.05, 0.09]))]
        return [pose(T(0.0, 0.090, 0.030) + np.array([0.0, -0.06, 0.08]))]

    from _lib.tipservo import TipServo as _TS

    class TipServo(_TS):   # the arm's stiffness back at 1.0 (an arm that has idled stays at 0.5 until a step writes it)
        def step(self, ctx):
            ctx.cmd.stiff("L_arm", 1.0)
            return _TS.step(self, ctx)

    class ReachUp(FH.JointPath):   # ... ramped up over the first 0.6 s of the reach
        def start(self, ctx):
            self._t0s = ctx.t
            return FH.JointPath.start(self, ctx)

        def step(self, ctx):
            r = FH.JointPath.step(self, ctx)
            ctx.cmd.stiff("L_arm", 0.5 + 0.5 * min((ctx.t - self._t0s) / 0.6, 1.0))
            return r
    S1 = {"L_arm": 1.0}
    servo_sk = TipServo("L", servo_wps, lambda c: G["pt"], q, ko=lambda c: G["ko"], until=lambda c: servo_sk.i >= 2 and hit(c), tol_mm=SP.get("c2_tol", 4.0), name="c2_touch", trunk=lambda c: G["tqs"])
    pat_sk = TipServo("L", pat_wps, lambda c: G["pt2" if PAT else "pt"], qp, ko=lambda c: G["ko"], until=pat_hit, tol_mm=SP.get("c2_tol", 4.0), name="c2_close", trunk=lambda c: G["tqs2"])
    lid_open = lambda c: lid_deg(c) > 147.0 or c.t - G.setdefault("t0", c.t) > 5.0
    tq0 = lambda c: ST["trunk0"]
    return [Step("c2_reach", (FH.JointPath if test else ReachUp)("L", knots("L", reach, q, "c2_reach", table=True, tq=tq_reach, comp=test or bool(SP.get("c2_comp", 0)), seeds=seeds_reach), SP.get("c2_reach_T", 1.6 if test else 3.0), name="c2_reach", hold_s=0.5),
                 lane="L", after=after, when=when)] + (
        [Step("c2_wait", FH.HandTo("L", q, T=0.1, hold_until=lid_open, name="c2_wait", timeout_s=8.0), lane="L", after="c2_reach")] if test else []) + [
            Step("c2_touch", servo_sk if SP.get("c2_servo", 1) else FH.JointPath("L", knots("L", touch, q, "c2_touch", table=True, tq=tq, comp=True), SP.get("c2_touch_T", 1.0), until=hit, name="c2_touch", hold_s=0.0),
                 lane="L", after="c2_wait" if test else "c2_reach"),
            Step("c2_arc", FH.JointPath("L", knots("L", arc, q, "c2_arc", table=True, tq=tq_arc if V2 else tq, comp=True), SP.get("c2_arc_T", 4.2 if V2 else 2.4), until=fell if V2 else None, name="c2_arc", hold_s=0.0, stiff=S1), lane="L", after="c2_touch"),
            Step("c2_close", pat_sk if V2 else FH.JointPath("L", knots("L", close, q, "c2_close", table=True, tq=tq2, comp=True), SP.get("c2_close_T", 3.6), name="c2_close", hold_s=0.2), lane="L", after="c2_arc"),
            Step("c2_off", FH.JointPath("L", knots("L", off, qp, "c2_off", table=True, tq=tq0), SP.get("c2_off_T", 2.6), name="c2_off", hold_s=0.0, stiff=S1), lane="L", after="c2_close")]


def finish2_steps(after):
    """Finish. R keeps the pour attitude (at it the open shell's two halves reach equally low: measured on the baked
    run, A 16.7 mm / B 15.9 mm below B's centre), carries the shell clear of the bowl to its right, lowers it until it
    touches the table, lets go and backs off. L then closes the lid from 150 deg (close2_steps); both hands go home."""
    from _lib import jointhome as JH
    e2 = EFF(SP.get("rel_eff", 0.3))
    rel = lambda c: ST["qrel"]
    Rr = FH.rot_about(Y, -math.radians(SP["pour_deg"]))

    def at(c, d):
        p0, k = bowl(c)
        a, r = math.radians(SP["rim_ang"]), SP.get("ov_r", 0.0)
        ov = np.array([p0[0] + r * math.cos(a), p0[1] + r * math.sin(a), p0[2] + float(k["dims"]["height"]) + SP.get("ov_h", 0.05)])
        hinge = ST["Rb"] @ np.array([0.0, 0.0, EB])
        return IH.wrist_for(ST["Xb"], ov + hinge - Rr @ hinge + np.asarray(d, float), Rr @ ST["Rb"])

    sx, sy = SP.get("sd_xy", [0.17, -0.04])
    zh, zl = SP.get("sd_zh", -0.085), SP.get("sd_zl", -0.130)

    def landed(c):
        return FH.touching(c, "egg_", "table", 0.3)

    def r_open(c):
        return shape(c).q(er(SP["pick_h"]) + SP.get("rel_w", 0.03), fingers=3)

    def r_back(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist("R")
        return [Pose(np.asarray(W.p, float) + np.asarray(SP.get("back_d", [0.03, -0.04, 0.07])), np.asarray(W.R, float))]

    st = [Step("sd_carry", FH.JointPath("R", knots("R", lambda c: [at(c, [0.5 * sx, 0.3 * sy, 0.0]), at(c, [0.95 * sx, sy, 0.6 * zh]), at(c, [sx, sy, zh])], rel, "sd_carry"),
                                        SP.get("sd_T", 2.4), efforts=e2, name="sd_carry", hold_s=0.0), lane="R", after=after),
          Step("sd_lower", FH.JointPath("R", knots("R", lambda c: [at(c, [sx, sy, zl])], rel, "sd_lower"), SP.get("sd_lower_T", 1.2), efforts=e2, until=landed,
                                        name="sd_lower", hold_s=0.15), lane="R", after="sd_carry"),
          Step("sd_rel", HandToFn("R", r_open, T=0.5, efforts=e2, name="sd_rel"), lane="R", after="sd_lower"),
          Step("sd_back", FH.JointPath("R", knots("R", r_back, r_open, "sd_back"), 0.9, name="sd_back", hold_s=0.0), lane="R", after="sd_rel")]
    if SP.get("fin2", 0) >= 2:
        st += close2_steps("sd_rel")
    if SP.get("fin2", 0) >= 3:
        st += [Step("R_home", JH.JointHome("R", retreat=None, scene=("bowl", "egg_a", "egg_b")), lane="R", after="c2_off"),
               Step("L_home", JH.JointHome("L", retreat=None, scene=("carton", "carton_lid", "bowl")), lane="L", after="c2_off")]
    return st


# ---------------------------------------------------------------- the shell is pulled apart by two hands
def split_steps(after):
    """The opening is a two-hand pull, not a turn-over. After `over` R holds the cracked egg level
    over the bowl by half B's cap (crack down, membrane hinge up). L comes in and takes half A between thumb and
    index + middle across the egg's y (the hinge axis' direction); both hands then turn their half about the hinge line
    (A by sp_a, B by sp_b: the bottom edges part, the contents drop), carry the open shell (still held by both) to the
    table in front of the bowl, lower it until it touches, let go; L closes the lid (close2_steps), both go home."""
    from _lib import jointhome as JH
    xs, nf = SP.get("sp_lx", -0.016), int(SP.get("sp_nf", 1))
    eL, eR = EFFL(SP.get("l_eff", 0.5)), EFF(SP.get("rel_eff", 0.3))
    S1, SR = {"L_arm": 1.0}, {"R_arm": 1.0}
    rel = lambda c: ST["qrel"]
    lop = SP.get("sp_open", 0.05)
    qo = lambda c: lshape(c).q(er(xs) + lop, fingers=nf)
    qcl = lambda c: lshape(c).q(er(xs) + SP.get("l_close", -0.012), fingers=nf)
    ql = lambda c: ST["lq"]
    hz = np.array([0.0, 0.0, EB])

    def ens(c):   # the dev stage "sp" starts from a snapshot: the hold's state is measured
        if "Xb" not in ST:
            X = IH.measure(c, "R", "egg_b")
            ST["Xb"], ST["pb"], ST["Rb"] = (X[0], X[1]), X[2].copy(), X[3].copy()
        if "qrel" not in ST:
            ST["qrel"] = {n: float(v) for n, v in FH.commanded(c, list(CLQ(c))).items()}

    def yaw(c):   # the turn about the vertical that brings the egg's long axis to the azimuth sp_az (half B's end toward +x)
        if "sp_yaw" not in ST:
            R = obj(c, "egg_b")[1]
            a = math.radians(SP.get("sp_az", -15.0)) - math.atan2(R[1, 0], R[0, 0])
            ST["sp_yaw"] = float(np.clip((a + math.pi) % (2 * math.pi) - math.pi, -1.2, 1.2))
            print("DBG sp yaw deg", round(math.degrees(ST["sp_yaw"]), 1), flush=True)
        return ST["sp_yaw"]

    def yaw_k(c):
        ens(c)
        X = IH.measure(c, "R", "egg_b")
        n = int(SP.get("sp_yn", 3))
        d = np.asarray(SP.get("sp_yd", [0.0, -0.03, 0.0]), float)
        return [IH.wrist_for((X[0], X[1]), X[2] + d * i / n, FH.rot_about(-DOWN, yaw(c) * i / n) @ X[3]) for i in range(1, n + 1)]

    def gpose(c, w, pred=False):
        p, R = obj(c, "egg_a")
        if pred:   # the egg as it will be after R's yaw (L's reach runs meanwhile)
            R = FH.rot_about(-DOWN, yaw(c)) @ R
            p = p + np.asarray(SP.get("sp_yd", [0.0, -0.03, 0.0]), float)
        sg, ang = ST["sp_best"]
        u = sg * (R[:, 1] if R[1, 1] > 0 else -R[:, 1])
        a_ = FH.rot_about(u, math.radians(ang)) @ DOWN
        return PP._wrist_pose(lshape(c), w, p + R @ np.array([xs, 0.0, SP.get("l_dz", 0.0)]), u, a_), a_

    def lreach(c):
        ens(c)
        h, w = qo(c), er(xs) + lop
        ko = FH.keep_outs(c, "L", table=True, other_arm=False)
        best = None
        for sg in SP.get("l_sg", (1.0, -1.0)):
            for ang in SP.get("l_tilt", (-90.0, -75.0, -60.0)):
                ST["sp_best"] = (sg, ang)
                G, a_ = gpose(c, w, pred=True)
                s1 = FH.solve(c, "L", G, h, ko, restarts=True, trunk=False, iters=200)
                q1 = FH.arm_q(s1, "L", h)
                s0 = FH.solve(c, "L", Pose(G.p - SP.get("sp_pre", 0.06) * a_, G.R), h, ko, seed=q1, restarts=False, trunk=False, iters=200)
                e = (float(s0.summary()["pos_err_final_mm"]), float(s1.summary()["pos_err_final_mm"]))
                print("DBG sp cand", sg, ang, "err", round(e[0], 1), round(e[1], 1), "wrist", np.round(G.p, 3), flush=True)
                if best is None or max(e) < best[0]:
                    best = (max(e), FH.arm_q(s0, "L", h), (sg, ang), G, a_)
                if max(e) < 2.0:
                    break
            if best[0] < 2.0:
                break
        ST["sp_best"] = best[2]
        G, a_ = best[3], best[4]
        zt = float(c.info["constants"]["table"]["z_top"])
        via = Pose(np.array(SP.get("sp_via", [-0.22, -0.16, zt + 0.17])), G.R)
        sv = FH.solve(c, "L", via, h, ko, seed=best[1], restarts=False, trunk=False, iters=200)
        print("KNOT sp_reach chosen", best[2], "err mm", round(best[0], 1), "via", round(float(sv.summary()["pos_err_final_mm"]), 1), flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        ST["sp_seed"] = best[1]
        return [FH.arm_q(sv, "L", h), best[1]]

    def ldown(c):   # solved on the egg's pose now
        h = qo(c)
        G, a_ = gpose(c, er(xs) + lop)
        ko = FH.keep_outs(c, "L", table=True, other_arm=False)
        s1 = FH.solve(c, "L", G, h, ko, seed=ST["sp_seed"], restarts=False, trunk=False, iters=200)
        print("KNOT sp_down err mm", round(float(s1.summary()["pos_err_final_mm"]), 1), flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        return [FH.arm_q(s1, "L", h)]

    LF = {"t": 0.0, "f": 0.0}

    def l_held(c):   # thumb and a finger both carry l_N on half A
        ft = FH.link_force(c, "L", "egg_a", finger="thumb")
        ff = FH.link_force(c, "L", "egg_a", finger="index") + FH.link_force(c, "L", "egg_a", finger="middle")
        LF["t"] += 0.5 * (ft - LF["t"]); LF["f"] += 0.5 * (ff - LF["f"])
        ST["lq"] = {n: float(v) for n, v in FH.commanded(c, list(qcl(c))).items()}
        if min(LF["t"], LF["f"]) >= float(SP.get("l_N", 2.0)):
            print("DBG sp l_close: thumb / fingers N", round(LF["t"], 1), round(LF["f"], 1), "t", round(c.t, 2), flush=True)
            ST["l_closed"] = True
            return True
        return False

    def l_end(c):
        if not ST.get("l_closed"):
            print("DBG sp l_close: no force reached; thumb / fingers N", round(LF["t"], 1), round(LF["f"], 1), flush=True)
        ST["l_closed"] = True
        return True

    def r_keep(c):
        return [{**{n: float(v) for n, v in FH.commanded(c, FH.arm_names(c.info, "R")).items()}, **rel(c)}]

    RS = {"f": 0.0}

    def rseat_k(c):   # R's index (lifted off the cap by the hit) comes down on it again while L holds half A
        q, qt, k = dict(rel(c)), CLQ(c), float(SP.get("sp_rk", 0.0))   # sp_rk: the fraction of the way back to the tight pinch command
        RS["t0"] = c.t
        for n in q:
            q[n] += k * (qt[n] - q[n])
            if "index_mcp_flex" in n:
                q[n] += float(SP.get("sp_rmcp", 0.0))
        return [{**{n: float(v) for n, v in FH.commanded(c, FH.arm_names(c.info, "R")).items()}, **q}]

    def rseat_u(c):
        f = FH.link_force(c, "R", "egg_b", finger="index")
        RS["f"] += 0.5 * (f - RS["f"])
        ST["qrel"] = {n: float(v) for n, v in FH.commanded(c, list(ST["qrel"])).items()}
        if c.t - RS["t0"] >= SP.get("sp_rseat_T", 0.8) - 0.03:
            ST["r_seated"] = True
        if RS["f"] >= float(SP.get("sp_rN", 99.0)):
            ST["r_seated"] = True
            print("DBG sp rseat: R pads thumb / index / middle N", [round(FH.link_force(c, "R", "egg_b", finger=x), 1) for x in ("thumb", "index", "middle")], "t", round(c.t, 2), flush=True)
            return True
        return False

    def geo(c):
        if "sp_h" not in ST:
            pa, Ra = obj(c, "egg_a")
            pb, Rb = obj(c, "egg_b")
            XL, XR = IH.measure(c, "L", "egg_a"), IH.measure(c, "R", "egg_b")
            ST.update({"sp_h": pa + Ra @ hz, "sp_Ra": Ra.copy(), "sp_Rb": Rb.copy(), "sp_XL": (XL[0], XL[1]), "sp_XR": (XR[0], XR[1])})
            print("DBG sp geo: hinge", np.round(ST["sp_h"], 3), "egg x", np.round(Ra[:, 0], 2), "z", np.round(Ra[:, 2], 2), flush=True)
        return ST["sp_h"], ST["sp_Ra"], ST["sp_Rb"]

    def half(side, f, d=(0.0, 0.0, 0.0)):
        """wrist pose of `side` with its half turned the fraction f of its opening angle about the hinge line, moved d"""
        h, Ra, Rb = geo(c_[0])
        if side == "L":
            Rr = FH.rot_about(Ra[:, 1], math.radians(f * SP.get("sp_a", 52.0)))
            return IH.wrist_for(ST["sp_XL"], h - Rr @ Ra @ hz + np.asarray(d, float), Rr @ Ra)
        Rr = FH.rot_about(Ra[:, 1], -math.radians(f * SP.get("sp_b", 52.0)))
        return IH.wrist_for(ST["sp_XR"], h - Rr @ Rb @ hz + np.asarray(d, float), Rr @ Rb)
    c_ = [None]

    def pull(side):
        def f(c):
            c_[0] = c
            n = int(SP.get("sp_n", 4))
            return [half(side, i / n) for i in range(1, n + 1)]
        return f

    sx, sy = SP.get("sd3_xy", [0.02, -0.15])

    def carry(side, ds):
        def f(c):
            c_[0] = c
            zt = float(c.info["constants"]["table"]["z_top"])
            dz = zt + SP.get("sd3_h", 0.075) - geo(c)[0][2]   # the hinge's height over the table before the slow lowering
            return [half(side, 1.0, [sx * k, sy * k, dz * kz + up]) for k, kz, up in ds]
        return f

    def landed(c):
        return FH.touching(c, "egg_", "table", 0.3)

    def op(side):
        return (lambda c: qo(c)) if side == "L" else (lambda c: shape(c).q(er(SP["pick_h"]) + SP.get("rel_w", 0.03), fingers=3))

    def back(side):
        def f(c):
            k = c.kin
            k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
            W = k.wrist(side)
            d = SP.get("back_dL", [-0.04, -0.03, 0.08]) if side == "L" else SP.get("back_d", [0.04, -0.03, 0.08])
            return [Pose(np.asarray(W.p, float) + np.asarray(d), np.asarray(W.R, float))]
        return f

    class RampUp(FH.JointPath):   # the idle arm's stiffness (0.5) comes up over 0.6 s (a step to 1.0 pressed the resting hand
        def start(self, ctx):     # into the thigh: 54.8 N in f1)
            self._t0s = ctx.t
            return FH.JointPath.start(self, ctx)

        def step(self, ctx):
            r = FH.JointPath.step(self, ctx)
            ctx.cmd.stiff("L_arm", 0.5 + 0.5 * min((ctx.t - self._t0s) / 0.6, 1.0))
            return r

    hc = FH.HandTo("L", {}, T=SP.get("l_close_T", 0.9), efforts=eL, until=l_held, hold_until=l_end, name="sp_close")
    hc.q1 = qcl
    Tp, Tc = SP.get("sp_T", 1.6), SP.get("sd3_T", 2.2)
    st = [Step("sp_yaw", FH.JointPath("R", knots("R", yaw_k, rel, "sp_yaw"), SP.get("sp_yaw_T", 1.4), efforts=eR, stiff=SR, name="sp_yaw", hold_s=0.0), lane="R", after=after),
          Step("sp_rhold", FH.JointPath("R", r_keep, 0.2, efforts=eR, stiff=SR, gate=lambda c: 1.0 if ST.get("l_closed") else 0.0, name="sp_rhold", hold_s=0.0, timeout_s=20.0), lane="R", after="sp_yaw"),
          Step("sp_reach", RampUp("L", lreach, SP.get("sp_reach_T", 2.6), name="sp_reach", hold_s=0.0), lane="L", after=after),
          Step("sp_down", FH.JointPath("L", ldown, SP.get("sp_down_T", 1.0), stiff=S1, name="sp_down", hold_s=0.1), lane="L", after="sp_reach"),
          Step("sp_close", hc, lane="L", after="sp_down")]
    keepq = lambda sd, hq_: (lambda c: [{**{n: float(v) for n, v in FH.commanded(c, FH.arm_names(c.info, sd)).items()}, **hq_(c)}])
    pre = "sp_close"
    if SP.get("sp_rk", 0.0) or SP.get("sp_rmcp", 0.0):   # opt-in: R re-closes while L holds (b5 / b8: no gain, off)
        st += [Step("sp_rseat", FH.JointPath("R", rseat_k, SP.get("sp_rseat_T", 0.8), efforts=eR, stiff=SR, until=rseat_u, name="sp_rseat", hold_s=0.0), lane="R", after="sp_close"),
               Step("sp_lwait", FH.JointPath("L", keepq("L", ql), 0.1, efforts=eL, stiff=S1, gate=lambda c: 1.0 if ST.get("r_seated") else 0.0, name="sp_lwait", hold_s=0.0, timeout_s=10.0), lane="L", after="sp_close")]
        pre = "sp_rseat"
    # the pull runs on L's LIGHT hold (l_N; with a firm L hold the two position-driven hands fight over the hinge and R's
    # two-pad pinch loses half B: b5 / b7 / b8); once open and emptied, L closes to l_N2 and is the carrying hand, R follows
    F2 = {"t": 0.0, "f": 0.0}

    def firm_q(c):
        return [{**{n: float(v) for n, v in FH.commanded(c, FH.arm_names(c.info, "L")).items()}, **lshape(c).q(er(xs) + SP.get("l_close2", -0.025), fingers=nf)}]

    def firm_u(c):
        ft = FH.link_force(c, "L", "egg_a", finger="thumb")
        ff = FH.link_force(c, "L", "egg_a", finger="index") + FH.link_force(c, "L", "egg_a", finger="middle")
        F2["t"] += 0.5 * (ft - F2["t"]); F2["f"] += 0.5 * (ff - F2["f"])
        ST["lq"] = {n: float(v) for n, v in FH.commanded(c, list(ST["lq"])).items()}
        if min(F2["t"], F2["f"]) >= float(SP.get("l_N2", 4.0)):
            print("DBG sp firm: L thumb / fingers N", round(F2["t"], 1), round(F2["f"], 1), "t", round(c.t, 2), flush=True)
            return True
        return False

    class Flag(FH.JointPath):   # sets ST[key] when it ends
        def step(self, ctx):
            r = FH.JointPath.step(self, ctx)
            if r == _DONE:
                ST[self.key] = True
            return r
    from hoigenbench.skills.executor import Status as _S
    _DONE = _S.DONE
    fm = Flag("L", firm_q, SP.get("sp_firm_T", 0.6), efforts=eL, stiff=S1, until=firm_u, name="sp_firm", hold_s=0.0)
    fm.key = "firm"
    st += [Step("sp_pullL", FH.JointPath("L", knots("L", pull("L"), ql, "sp_pullL"), Tp, efforts=eL, stiff=S1, name="sp_pullL", hold_s=SP.get("sp_hold", 0.6)), lane="L", after=pre),
           Step("sp_firm", fm, lane="L", after="sp_pullL"),
           Step("sp_pullR", FH.JointPath("R", knots("R", pull("R"), rel, "sp_pullR"), Tp, efforts=eR, stiff=SR, name="sp_pullR", hold_s=0.0), lane="R", after=pre),
           Step("sp_rwait", FH.JointPath("R", keepq("R", rel), 0.03, efforts=eR, stiff=SR, gate=lambda c: 1.0 if ST.get("firm") else 0.0, name="sp_rwait", hold_s=0.0, timeout_s=10.0), lane="R", after="sp_pullR")]
    for sd, hq_, e_, s_, af in (("L", ql, eL, S1, "sp_firm"), ("R", rel, eR, SR, "sp_rwait")):
        st += [Step(f"sd_carry{sd}", FH.JointPath(sd, knots(sd, carry(sd, ((0.35, 0.0, 0.02), (0.8, 0.6, 0.01), (1.0, 1.0, 0.0))), hq_, f"sd_carry{sd}"), Tc, efforts=e_, stiff=s_, name=f"sd_carry{sd}", hold_s=0.0), lane=sd, after=af),
               Step(f"sd_lower{sd}", FH.JointPath(sd, knots(sd, carry(sd, ((1.0, 1.0, -0.05),)), hq_, f"sd_lower{sd}"), SP.get("sd_lower_T", 1.2), efforts=e_, stiff=s_, until=landed, name=f"sd_lower{sd}", hold_s=0.15), lane=sd, after=f"sd_carry{sd}"),
               Step("sd_rel" + ("" if sd == "R" else "L"), HandToFn(sd, op(sd), T=0.5, efforts=e_, name=f"sd_rel{sd}"), lane=sd, after=f"sd_lower{sd}"),
               Step(f"sd_back{sd}", FH.JointPath(sd, knots(sd, back(sd), op(sd), f"sd_back{sd}"), 0.9, stiff=s_, name=f"sd_back{sd}", hold_s=0.0), lane=sd, after="sd_rel" + ("" if sd == "R" else "L"))]
    if SP.get("fin2", 0) >= 2:
        st += close2_steps("sd_backL")
    if SP.get("fin2", 0) >= 3:
        st += [Step("R_home", JH.JointHome("R", retreat=None, scene=("bowl", "egg_a", "egg_b")), lane="R", after="c2_off"),
               Step("L_home", JH.JointHome("L", retreat=None, scene=("carton", "carton_lid", "bowl")), lane="L", after="c2_off")]
    return st


def rg_pose(c, w, p=None, R=None):
    """Re-grasp from above on half B: pads across the egg's y at station xs, just under the axis."""
    if p is None:
        p, R = obj(c, "egg_a")
    u = R[:, 1] if R[1, 1] > 0 else -R[:, 1]
    return PP._wrist_pose(shape(c), w, p + R @ np.array([SP["xs"], 0.0, 0.0]) + [0, 0, SP["rg_dz"]], u, DOWN)


def bowl(c):
    k = c.info["constants"]["objects"]["bowl"]
    p, _ = obj(c, "bowl")
    return p, k


def rim_pt(c):
    p, k = bowl(c)
    a = math.radians(SP["rim_ang"])
    r = float(SP.get("rim_r", 0.066))
    return np.array([p[0] + r * math.cos(a), p[1] + r * math.sin(a), p[2] + float(k["dims"]["height"])])


EFF = lambda e: {f"R_{f}": e for f in ("thumb", "index", "middle")}


def tap_steps(after):
    """R: re-grasp the lying egg from above across its belly (3-point pinch, over-closed), lift, carry over the
    bowl's rim, tap the fragment (egg -z, down) on the rim; the tap path ends at the first shell-rim contact."""
    def qh(c, dw):
        return shape(c).q(er(SP["xs"]) + dw, fingers=3)

    def rg(c):
        """Search the re-grasp family at run time (pinch side, approach tilt about the pinch axis, trunk straightening):
        the first variant whose hover + grasp knots both solve arm-only (err final) on ONE trunk posture."""
        from _lib import leanreach as LR
        p, R = obj(c, "egg_a")
        S, w = shape(c), er(SP["xs"]) + 0.02
        hq_ = qh(c, 0.02)
        ko = FH.keep_outs(c, "R", table=True, other_arm=False)
        ctr = p + R @ np.array([SP["xs"], 0.0, 0.0]) + [0, 0, SP["rg_dz"]]
        best = None
        for df in SP.get("rg_flex", (0.0, -10.0, -20.0)):
            tq = LR.posture(c, flex=df)
            for sg in (1.0, -1.0):
                u = sg * (R[:, 1] if R[1, 1] > 0 else -R[:, 1])
                for ang in SP.get("rg_tilt", (0.0, 25.0, -25.0, 45.0, -45.0)):
                    a_ = FH.rot_about(u, math.radians(ang)) @ DOWN
                    G = PP._wrist_pose(S, w, ctr, u, a_)
                    s1 = FH.solve(c, "R", G, hq_, ko, seed=tq, restarts=True, trunk=False, iters=200)
                    q1 = {**tq, **FH.arm_q(s1, "R", hq_)}
                    s0 = FH.solve(c, "R", Pose(G.p - 0.06 * a_, G.R), hq_, ko, seed=q1, restarts=False, trunk=False, iters=200)
                    e = (float(s0.summary()["pos_err_final_mm"]), float(s1.summary()["pos_err_final_mm"]))
                    print("DBG rg", df, sg, ang, "err", round(e[0], 1), round(e[1], 1), flush=True)
                    if best is None or max(e) < best[0]:
                        best = (max(e), [{**tq, **FH.arm_q(s0, "R", hq_)}, q1], (df, sg, ang))
                    if max(e) < 2.0:
                        break
                if best[0] < 2.0:
                    break
            if best[0] < 2.0:
                break
        print("KNOT rg_reach chosen", best[2], "err mm", round(best[0], 1), flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        return best[1]

    def tap_knots(c):
        X = IH.measure(c, "R", "egg_a")
        ST["X"] = (X[0], X[1])
        p, R = X[2], X[3]
        ST["Rl"] = R.copy()
        rp = rim_pt(c)
        pt = rp - R @ np.array([SP.get("tap_x", -0.0025), 0, -EB])
        print("DBG tap egg p", np.round(p, 3), "x", np.round(R[:, 0], 2), "z", np.round(R[:, 2], 2), "rim", np.round(rp, 3), flush=True)
        return [IH.wrist_for(ST["X"], p + [0, 0, 0.07], R), IH.wrist_for(ST["X"], pt + [0, 0, SP.get("tap_up", 0.07)], R)]

    def tap_down(c):
        rp = rim_pt(c)
        R = ST["Rl"]
        pt = rp - R @ np.array([SP.get("tap_x", -0.0025), 0, -EB])
        return [IH.wrist_for(ST["X"], pt - [0, 0, SP.get("tap_dn", 0.05)], R)]

    def tap_back(c):
        rp = rim_pt(c)
        R = ST["Rl"]
        pt = rp - R @ np.array([SP.get("tap_x", -0.0025), 0, -EB])
        return [IH.wrist_for(ST["X"], pt + [0, 0, 0.05], R)]

    def hit(c):
        return FH.touching(c, "egg_", "bowl", 0.5)

    cl = lambda c: qh(c, SP.get("rg_close", -0.012))
    e = EFF(SP.get("rg_eff", 0.6))
    d = SP.get("tap_up", 0.07) + SP.get("tap_dn", 0.05)
    Tt = 1.875 * d / SP["tap_v"]
    hc = FH.HandTo("R", {}, T=0.5, efforts=e, name="rg_close")
    hc.q1 = cl
    return [Step("rg_reach", FH.JointPath("R", rg, 2.0, name="rg_reach"), lane="R", after=after),
            Step("rg_close", hc, lane="R", after="rg_reach"),
            Step("tap_reach", FH.JointPath("R", knots("R", tap_knots, cl, "tap_reach"), 2.2, efforts=e, name="tap_reach", hold_s=0.2), lane="R", after="rg_close"),
            Step("tap", FH.JointPath("R", knots("R", tap_down, cl, "tap"), Tt, efforts=e, until=hit, name="tap", hold_s=0.0), lane="R", after="tap_reach"),
            Step("tap_back", FH.JointPath("R", knots("R", tap_back, cl, "tap_back"), 0.8, efforts=e, name="tap_back", hold_s=0.5), lane="R", after="tap")]


def probe2(c, info):
    zt = float(info["constants"]["table"]["z_top"])
    kl = FH.keep_outs(c, "L", table=True)
    ql = hq("L", LIDF_Q)
    for tag, n in (("thumb_up", [1, 0, 0]), ("palm_up", [0, 0, 1.0]), ("p45", [1, 0, 1.0]), ("palm_dn", [0, 0, -1.0])):
        for el in (-30.0, -10.0, 15.0):
            SP["lid_n"], SP["lid_el"] = n, el
            seed, rows = None, []
            for i, P in enumerate(lid_poses(c, degs=(0.0, 40.0, 82.0, 100.0))):
                sol = FH.solve(c, "L", P, ql, kl, seed=seed, restarts=seed is None, trunk=False)
                r = PS.score(c, "L", sol, plane=(np.array([0, 0, 1.0]), zt))
                seed = FH.arm_q(sol, "L", ql)
                rows.append(f"{r['err_mm']:.1f}/{r['wall_mm']:.0f}/{r['margin_deg']:.0f}/fa{r['fa_mm']:.0f}")
            print("PROBE lid", tag, el, "err/table/margin:", " ".join(rows), flush=True)
    c.kin.sync(c.obs["mj_qpos"])
    return Plan(Step("idle", Home("R", T=0.2), lane="R"))


def probe3(c, info):
    """The pick grasp knot arm-only on fixed trunk leans, per keep-out set."""
    from _lib import leanreach as LR
    zt = float(info["constants"]["table"]["z_top"])
    S = shape(c)
    w = SP["pick_w"]
    q3 = S.q(w + 0.02, fingers=3)
    p, R = obj(c, "egg_a")
    print("PROBE egg", np.round(p, 4), "zt", zt, "carton", np.round(obj(c, "carton")[0], 3), flush=True)
    sets = {"none": dict(table=False, other_arm=False, body=False, cross_body=False), "table": dict(table=True, other_arm=False, body=False, cross_body=False),
            "body": dict(table=False, other_arm=False, body=True, cross_body=True), "all": dict(table=True, other_arm=True, body=True, cross_body=True)}
    for tag, u, a in SP.get("p3", [["y", [0, 1, 0], [0, 0, -1]], ["x", [1, 0, 0], [0, 0, -1]], ["d", [1, 1, 0], [0, 0, -1]], ["d2", [-1, 1, 0], [0, 0, -1]]]):
        G = PP._wrist_pose(S, w + 0.02, p + SP["pick_h"] * R[:, 0], FH.unit(np.asarray(u, float)), FH.unit(np.asarray(a, float)))
        for fl in (0.0, 8.0, 16.0, 24.0):
            tq = LR.posture(c, flex=fl)
            row = []
            for kn, kw in sets.items():
                sol = FH.solve(c, "R", G, q3, FH.keep_outs(c, "R", **kw), seed=tq, restarts=True, trunk=False, iters=200)
                r = PS.score(c, "R", sol, plane=(np.array([0, 0, 1.0]), zt))
                row.append(f"{kn} {r['err_mm']:.1f}/{r['wall_mm']:.0f}/{r['margin_deg']:.0f}")
            print("PROBE3", tag, "flex", fl, "err/table/margin:", " | ".join(row), flush=True)
    c.kin.sync(c.obs["mj_qpos"])
    return Plan(Step("idle", Home("R", T=0.2), lane="R"))


def probe4(c, info):
    """L index reach for a wider lid open (arc from the inside) and for the close (tip behind the lid, on its outer
    face along the arc), per trunk lean."""
    from _lib import leanreach as LR
    k = c.info["constants"]["objects"]["carton"]
    p, R = obj(c, "carton")
    H = p + R @ np.asarray(k["lid_hinge_local"], float)
    u = lambda th: R @ np.array([0.0, -math.cos(math.radians(th)), math.sin(math.radians(th))])
    n = lambda th: R @ np.array([0.0, math.sin(math.radians(th)), math.cos(math.radians(th))])
    W = lambda th, r, o: H + r * u(th) + o * n(th)
    ko = FH.keep_outs(c, "L", table=True, other_arm=False)
    ql = hq("L", LIDF_Q)

    def ch(poses, q, tq):
        out, sd = [], dict(tq)
        for P in poses:
            sol = FH.solve(c, "L", P, q, ko, seed=sd, iters=150, trunk=False, restarts=not out)
            sd = {**FH.arm_q(sol, "L", q), **tq}
            out.append(round(float(sol.summary()["pos_err_final_mm"]), 1))
        return out
    for fl in SP.get("p4f", (0.0, 10.0, 15.0, 20.0)):
        tq = LR.posture(c, flex=fl)
        print("PROBE4 open flex", fl, ch(lid_poses(c, degs=(0.0, 30.0, 60.0, 82.0, 90.0, 95.0, 100.0, 105.0, 110.0)), ql, tq), flush=True)
        for tag, hqq, f_w, n_w in SP.get("p4", [["hook60", {"index_mcp_flex": 0.6}, [0.25, 1, 0], [0, 0, -1]], ["hook90", {"index_mcp_flex": 0.9}, [0.25, 1, 0], [0, 0, -1]],
                                               ["hook40", {"index_mcp_flex": 0.4}, [0.25, 1, 0], [0, 0, -1]]]):
            q = hq("L", {**LIDF_Q, **hqq})
            pf = dd.pad_frame(c, "L", q, fingers=("Index",), point="tips")
            Pz = dd.pad_pose(pf, np.zeros(3), DOWN, FH.unit(np.asarray(f_w, float)), 0.0, n_w=FH.unit(np.asarray(n_w, float)))
            Rw, pt = np.asarray(Pz.R, float), np.asarray(pf[0], float)
            for th0 in (95, 105, 115):
                pts = [W(th0, 0.13, 0.06), W(th0, 0.09, 0.038)] + [W(th, 0.09, 0.038) for th in (90, 75, 60, 40, 20, 0) if th < th0]
                print("PROBE4 close", tag, "flex", fl, "th0", th0, ch([Pose(x - Rw @ pt, Rw) for x in pts], q, tq), "tip", np.round(Rw @ pt, 3), flush=True)
    c.kin.sync(c.obs["mj_qpos"])
    return Plan(Step("idle", Home("R", T=0.2), lane="R"))


def probe5(c, info):
    """Can anything reach the lid lying open at 150 deg and close it? Per candidate (side, hand shape, attitude,
    x along the lid, trunk posture): the index tip on the front wall's outer face under the tab (route "top": over the
    free edge from above, along the arc, round the corner at ~98 deg onto the top plate, down to shut) or on the top
    plate's outer face from the side / below (route "side"). Errors by FK (pos_err_final_mm), keep-outs on."""
    from _lib import leanreach as LR
    k = c.info["constants"]["objects"]["carton"]
    p, R = obj(c, "carton")
    p = p + R @ np.asarray(SP.get("p5_shift", [0.0, 0.0, 0.0]), float)
    H = p + R @ np.asarray(k["lid_hinge_local"], float)
    print("PROBE5 H", np.round(H, 3), "carton", np.round(p, 3), "zt", float(info["constants"]["table"]["z_top"]), flush=True)
    u = lambda th: R @ np.array([0.0, -math.cos(math.radians(th)), math.sin(math.radians(th))])
    n = lambda th: R @ np.array([0.0, math.sin(math.radians(th)), math.cos(math.radians(th))])
    W = lambda th, r, o, x: H + r * u(th) + o * n(th) + x * R[:, 0]
    routes = {"top": [(150, 0.135, -0.03), (150, 0.113, 0.012), (135, 0.113, 0.012), (120, 0.113, 0.012), (105, 0.113, 0.012), (98, 0.116, 0.036),
                      (88, 0.09, 0.042), (75, 0.09, 0.040), (60, 0.09, 0.040), (40, 0.09, 0.040), (20, 0.09, 0.040), (0, 0.09, 0.036)],
              "side": [(150, 0.05, 0.10), (150, 0.05, 0.040), (135, 0.06, 0.040), (120, 0.07, 0.040), (105, 0.08, 0.040), (90, 0.09, 0.040),
                       (75, 0.09, 0.040), (60, 0.09, 0.040), (40, 0.09, 0.040), (20, 0.09, 0.040), (0, 0.09, 0.036)]}
    for tag, side, hqq, f_w, n_w, x, tr, route in SP["p5"]:
        ko = FH.keep_outs(c, side, table=True, other_arm=False)
        q = hq(side, {**LIDF_Q, **hqq})
        pf = dd.pad_frame(c, side, q, fingers=("Index",), point="tips")
        Pz = dd.pad_pose(pf, np.zeros(3), DOWN, FH.unit(np.asarray(f_w, float)), 0.0, n_w=FH.unit(np.asarray(n_w, float)))
        Rw, pt = np.asarray(Pz.R, float), np.asarray(pf[0], float)
        tq = LR.posture(c, flex=tr[0], lat=tr[1], rot=tr[2])
        out, sd, wr = [], dict(tq), None
        for th, r, o in routes[route]:
            P = Pose(W(th, r, o, x) - Rw @ pt, Rw)
            sol = FH.solve(c, side, P, q, ko, seed=sd, iters=150, trunk=False, restarts=not out)
            sd = {**FH.arm_q(sol, side, q), **tq}
            out.append(round(float(sol.summary()["pos_err_final_mm"]), 1))
            if wr is None:
                wr = np.round(P.p, 3)
        print("PROBE5", tag, side, route, "x", x, "trunk", tr, "err", out, "max", max(out), "tip-wrist", np.round(Rw @ pt, 3), "wrist0", wr, flush=True)
    c.kin.sync(c.obs["mj_qpos"])
    return Plan(Step("idle", Home("R", T=0.2), lane="R"))


def under_pts(xa, o=0.030, r0=0.05):
    """(lid deg, r from the hinge, o off the hinge plane, x) of the index pad on the top plate's OUTER face (o = 0.03),
    which at 150 deg faces down and back: in from the lid's end, up and forward along the arc, down to shut."""
    return [(150, r0, o + 0.008, None), (150, r0, o + 0.004, xa), (150, r0, o, xa), (135, 0.06, o, xa), (120, 0.07, o, xa), (105, 0.08, o, xa), (90, 0.09, o, xa),
            (75, 0.09, o, xa), (60, 0.09, o, xa), (40, 0.09, o, xa), (20, 0.09, o, xa), (0, 0.09, o - 0.003, xa)]


def under_poses(c, side, q, xa, ang, pts=None, shift=(0.0, 0.0, 0.0), x_out=0.03, nmax=180.0):
    """Wrist poses for under_pts: the palm faces the plate (palmar normal = -n(th): palm up-forward under the open lid,
    toward the body at 90 deg, down on the shut lid), the finger along the lid's long axis turned `ang` deg forward."""
    k = c.info["constants"]["objects"]["carton"]
    p, R = obj(c, "carton")
    p = p + R @ np.asarray(shift, float)
    H = p + R @ np.asarray(k["lid_hinge_local"], float)
    sg = 1.0 if side == "L" else -1.0
    hw = 0.15   # half the lid's length
    pf = dd.pad_frame(c, side, q, fingers=("Index",), point="pads")
    out = []
    for th, r, o, x in (pts or under_pts(xa)):
        a = math.radians(th)
        u, n = R @ np.array([0.0, -math.cos(a), math.sin(a)]), R @ np.array([0.0, math.sin(a), math.cos(a)])
        xw = (-sg * (hw + x_out) if x is None else x)
        an = math.radians(min(th, nmax))
        nn = -(R @ np.array([0.0, math.sin(an), math.cos(an)]))
        f = sg * math.cos(math.radians(ang)) * R[:, 0] + math.sin(math.radians(ang)) * R[:, 1]
        out.append(dd.pad_pose(pf, H + r * u + o * n + xw * R[:, 0], nn, f, 0.0, n_w=nn))
    return out


def probe6(c, info):
    """The index pad UNDER the open lid's top plate, reached round the lid's end (see under_poses)."""
    from _lib import leanreach as LR
    for tag, side, hqq, xa, ang, tr, kw in SP["p6"]:
        ko = FH.keep_outs(c, side, table=True, other_arm=False)
        q = hq(side, {**LIDF_Q, **hqq})
        tq = LR.posture(c, flex=tr[0], lat=tr[1], rot=tr[2])
        out, sd, P0 = [], dict(tq), None
        for P in under_poses(c, side, q, xa, ang, shift=SP.get("p5_shift", [0, 0, 0]), **kw):
            sol = FH.solve(c, side, P, q, ko, seed=sd, iters=150, trunk=False, restarts=not out)
            sd = {**FH.arm_q(sol, side, q), **tq}
            out.append(round(float(sol.summary()["pos_err_final_mm"]), 1))
            P0 = P0 if P0 is not None else P
        print("PROBE6", tag, side, "x", xa, "ang", ang, "trunk", tr, kw, "err", out, "max", max(out), "wrist0", np.round(P0.p, 3), flush=True)
    c.kin.sync(c.obs["mj_qpos"])
    return Plan(Step("idle", Home("R", T=0.2), lane="R"))


def probe7(c, info):
    """A reachable via for the L hand's take-off from the lap when the trunk is already leaned (the egg work's lean)."""
    from _lib import leanreach as LR
    print("PROBE7 table", {k: v for k, v in info["constants"]["table"].items()}, flush=True)
    zt = float(info["constants"]["table"]["z_top"])
    q = hq("L", {**LIDF_Q, "index_mcp_flex": 0.25})
    pf = dd.pad_frame(c, "L", q, fingers=("Index",), point="tips")
    Rw = np.asarray(dd.pad_pose(pf, np.zeros(3), DOWN, Y, 0.0, n_w=DOWN).R, float)
    ko = FH.keep_outs(c, "L", table=True, other_arm=False)
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
    print("PROBE7 L wrist at rest", np.round(k.wrist("L").p, 3), flush=True)
    for fl in (20.0,):
        tq = LR.posture(c, flex=fl)
        for x in (-0.15, -0.25, -0.35):
            for y in (-0.24, -0.16, -0.08, 0.0):
                row = []
                for dz in (0.10, 0.16, 0.22):
                    sol = FH.solve(c, "L", Pose(np.array([x, y, zt + dz]), Rw), q, ko, seed=dict(tq), iters=150, trunk=False, restarts=True)
                    row.append(round(float(sol.summary()["pos_err_final_mm"]), 1))
                print("PROBE7 flex", fl, "via x", x, "y", y, "err at dz 0.10/0.16/0.22", row, flush=True)
    c.kin.sync(c.obs["mj_qpos"])
    return Plan(Step("idle", Home("R", T=0.2), lane="R"))


def probe8(c, info):
    """The egg pick's grasp knot, arm-only on fixed trunk postures (flex x rot) x pinch azimuth: err (final), R elbow
    from straight, wrist margins, arm-trunk gap. Run from a snapshot at the end of lid_home."""
    from _lib import leanreach as LR
    k = c.kin
    rng, idx = c.info.get("actuator_ranges"), c.cmd.index
    p, R = obj(c, "egg_a")
    sh = shape(c)
    hq_ = sh.q(er(SP["pick_h"]) + 0.02, fingers=3)
    k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
    print("PROBE8 egg", np.round(p, 3), "axis", np.round(R[:, 0], 2), "R shoulder", np.round(k.body_pose("RightShoulder").p, 3), "R wrist", np.round(k.wrist("R").p, 3), flush=True)
    wn = [n for n in k.actuator_names if n.startswith("R_wrist") or n.startswith("R_forearm")]
    print("PROBE8 ranges deg", {n: [round(math.degrees(float(x))) for x in rng[idx[n]]] for n in wn + ["R_elbow_flex"]}, flush=True)
    kos = {"none": [], "std": FH.keep_outs(c, "R", table=True, other_arm=False), "guard": LR.guard(c, "R", 0.010) + FH.keep_outs(c, "R", table=True, other_arm=False)}
    if SP.get("p8_sk"):
        ko = k.default_keep_outs(c.scene, "R", grasp="egg_a", containers="free", exclude=("carton", "carton_lid", "bowl"))
        tq = LR.posture(c, flex=22.0, rot=10.0)
        u = FH.unit(np.asarray(SP["pick_u"], float))
        P = PP._wrist_pose(sh, er(SP["pick_h"]), p + SP["pick_h"] * R[:, 0], u, -R[:, 0])
        print("PROBE8 skill kos", [(x.name, x.kind, x.margin) for x in ko], flush=True)
        for hn_, h_ in (("open+35", sh.q(er(SP["pick_h"]) + 0.035, fingers=3)), ("open+20", hq_), ("w", sh.q(er(SP["pick_h"]), fingers=3))):
            for i in [None] + list(range(len(ko))):
                kk = [x for j, x in enumerate(ko) if j != i]
                s1 = FH.solve(c, "R", P, h_, kk, seed=dict(tq), iters=200, trunk=False, restarts=True)
                print("PROBE8 sk", hn_, "without", None if i is None else ko[i].name, "err", round(float(s1.summary()["pos_err_final_mm"]), 1), flush=True)
    def mar(q):
        return {n.replace("R_", ""): round(min(math.degrees(q[n] - float(rng[idx[n]][0])), math.degrees(float(rng[idx[n]][1]) - q[n]))) for n in wn}
    for fl in SP.get("p8_flex", [20.0, 24.0, 28.0]):
        for rot in SP.get("p8_rot", [0.0, -10.0, 10.0]):
            tq = LR.posture(c, flex=fl, rot=rot)
            for az in SP.get("p8_az", [0.0, 30.0, -30.0, 60.0, 90.0]):
                for tilt in SP.get("p8_tilt", [0.0]):
                    u = FH.rot_about(np.array([0.0, 0.0, 1.0]), math.radians(az)) @ FH.unit(np.asarray(SP["pick_u"], float))
                    a = FH.rot_about(u, math.radians(tilt)) @ (-R[:, 0])
                    P = PP._wrist_pose(sh, er(SP["pick_h"]), p + SP["pick_h"] * R[:, 0], u, a)
                    Pu = Pose(P.p + [0, 0, SP.get("lift", 0.05)], P.R)
                    for kn in SP.get("p8_ko", ["guard"]):
                        s1 = FH.solve(c, "R", P, hq_, kos[kn], seed=dict(tq), iters=200, trunk=False, restarts=True)
                        q1 = FH.arm_q(s1, "R", hq_)
                        s2 = FH.solve(c, "R", Pu, hq_, kos[kn], seed={**q1, **tq}, iters=200, trunk=False, restarts=False)
                        g = LR.gap_mm(c, "R", {**tq, **{n: v for n, v in q1.items() if n in idx}})
                        print("PROBE8 flex", fl, "rot", rot, "az", az, "tilt", tilt, kn, "err", round(float(s1.summary()["pos_err_final_mm"]), 1), round(float(s2.summary()["pos_err_final_mm"]), 1),
                              "elbow", round(math.degrees(q1["R_elbow_flex"]), 1), "wrist margins", mar(q1), "gap", round(g, 1), "dev", round(math.degrees(q1["R_wrist_dev"])), "wp", np.round(P.p, 2), flush=True)
    c.kin.sync(c.obs["mj_qpos"])
    return Plan(Step("idle", Home("R", T=0.2), lane="R"))


def probe(c, info):
    zt = float(info["constants"]["table"]["z_top"])
    print("PROBE consts bowl", {k: v for k, v in c.info["constants"]["objects"]["bowl"].items() if k in ("dims", "rim_z", "aabb")}, flush=True)
    p, R = obj(c, "egg_a")
    print("PROBE egg p", np.round(p, 4), "x", np.round(R[:, 0], 2), "z", np.round(R[:, 2], 2), "zt", zt, "bowl", np.round(bowl(c)[0], 3), flush=True)
    S = shape(c)
    w = SP["pick_w"]
    q3 = S.q(w + 0.02, fingers=3)
    ko = FH.keep_outs(c, "R", table=False)
    for tag, u in (("diag", [-1, 1, 0]), ("y", [0, 1, 0]), ("x", [-1, 0, 0]), ("diag2", [1, 1, 0])):
        SP["pick_u"] = u
        G = pick_pose(c, w + 0.02)
        for tr in (False, True):
            sol = FH.solve(c, "R", G, q3, ko, restarts=True, trunk=tr)
            print("PROBE pick", tag, "trunk", int(tr), PS.row("", PS.score(c, "R", sol))[:210], flush=True)
        X = (G.R.T @ R, G.R.T @ (p - G.p))
        for tilt in (60.0, 80.0, 90.0):
            Rg = FH.rot_about(Y, math.radians(tilt)) @ R
            P = IH.wrist_for(X, np.array([SP["lay_xy"][0], SP["lay_xy"][1], zt + EB + SP["lay_h"]]), Rg)
            sol = FH.solve(c, "R", P, q3, ko, restarts=True, trunk=False)
            print("PROBE lay", tag, "tilt", tilt, PS.row("", PS.score(c, "R", sol))[:210], flush=True)
    SP["pick_u"] = D["pick_u"]
    # lying egg: re-grasp, tap, split, tilt
    Rl = FH.rot_about(Y, math.pi / 2) @ R
    pl = np.array([SP["lay_xy"][0], SP["lay_xy"][1], zt + EB])
    wr = er(SP["xs"])
    qr = S.q(wr, fingers=3)
    G = rg_pose(c, wr, pl, Rl)
    sol = FH.solve(c, "R", G, qr, ko, restarts=True, trunk=False)
    r = PS.score(c, "R", sol)
    k = c.kin
    Rw, pw = np.asarray(G.R), np.asarray(G.p)
    print("PROBE regrasp", PS.row("", r)[:210], flush=True)
    # hand links' lowest points relative to the egg axis: what backs the egg from above
    for b in range(k.m.nbody):
        nm = k.m.body(b).name
        if nm.startswith("RightHand") or nm == "RightHand":
            d = k.d.xpos[b] - pl
            if abs(d[0]) < 0.06 and abs(d[1]) < 0.06:
                print("   link", nm, "rel egg mm", np.round(d * 1e3).astype(int).tolist(), flush=True)
    X = (Rw.T @ Rl, Rw.T @ (pl - pw))
    rp = rim_pt(c)
    pt = rp - Rl @ np.array([-0.0025, 0, -EB])
    for tag, pp, RR in (("tap", pt, Rl), ("tap_up", pt + [0, 0, 0.08], Rl), ("split", bowl(c)[0] + [0, 0, 0.0547 + SP["split_h"]], Rl),
                        ("tilt60", bowl(c)[0] + [0, 0, 0.0547 + SP["split_h"]], FH.rot_about(Y, -math.radians(60)) @ Rl),
                        ("aside", np.array([0.30, 0.20, zt + EB + 0.01]), Rl)):
        for tr in (False, True):
            sol = FH.solve(c, "R", IH.wrist_for(X, pp, RR), qr, ko, restarts=True, trunk=tr)
            print("PROBE", tag, "trunk", int(tr), PS.row("", PS.score(c, "R", sol))[:210], flush=True)
    # L: lid arc; index under A's tip over the bowl
    kl = FH.keep_outs(c, "L", table=False)
    ql = hq("L", LIDF_Q)
    for i, P in enumerate(lid_poses(c)):
        sol = FH.solve(c, "L", P, ql, kl, restarts=True, trunk=False)
        print("PROBE lid", i, PS.row("", PS.score(c, "L", sol))[:210], flush=True)
    ps = bowl(c)[0] + [0, 0, 0.0547 + SP["split_h"]]
    hinge = ps + [0, 0, EB]
    pf = dd.pad_frame(c, "L", ql, fingers=("Index",), point="tips")
    for tag, n in (("palm_up", [0, 0, 1.0]), ("thumb_up", [1.0, 0, 0]), ("palm_down", [0, 0, -1.0])):
        for th in (0.0, 50.0, 100.0):
            v = FH.rot_about(Y, math.radians(th)) @ np.array([-EA + 0.004, 0, -EB - 0.012])
            f = np.array([1.0, 0.3, 0.0]) if tag != "thumb_up" else np.array([0.3, 1.0, 0.0])
            P = dd.pad_pose(pf, hinge + v, [0, 0, 1.0], f, 0.0, n_w=np.asarray(n, float))
            for tr in (False, True):
                sol = FH.solve(c, "L", P, ql, kl, restarts=True, trunk=tr)
                print("PROBE Lsplit", tag, "th", th, "trunk", int(tr), PS.row("", PS.score(c, "L", sol))[:200], flush=True)
    c.kin.sync(c.obs["mj_qpos"])
    return Plan(Step("idle", Home("R", T=0.2), lane="R"))


class Policy(PlanPolicy):
    def build(self, info, ctx):
        if SP["probe"]:
            return {2: probe2, 3: probe3, 4: probe4, 5: probe5, 6: probe6, 7: probe7, 8: probe8}.get(SP["probe"], probe)(ctx, info)
        st = []
        from _lib import leanreach as LR
        ST["trunk0"] = dict(LR.trunk_q(ctx))
        if SP["stage"] == "lidc":   # cut test: L opens the lid to ~100 deg (the lid lean + arc), lets it fall open, closes it from 150
            from _lib import jointhome as JH
            st += lid_steps3()[:2] + close2_steps("lid_open", test=True)
            st += [Step("L_home", JH.JointHome("L", retreat=None, scene=("carton", "carton_lid", "bowl")), lane="L", after="c2_off")]
        if SP["stage"] in ("all", "lid", "lidpick", "tap", "tapd", "lay", "xf", "xg"):
            st += lid_steps()
        if SP["stage"] in ("tapd",):
            st += direct_steps(PICK_AFTER)
        if SP["stage"] in ("xg", "all"):
            st += direct_steps(PICK_AFTER)[:NPK] + crack_steps("tap_carry")
            if SP["stage"] == "all" and SP.get("split", 0):   # two-hand opening in place of open + pour
                st = [x for x in st if x.name not in ("open", "pour")] + split_steps("over")
            elif SP["stage"] == "all" and SP.get("fin", 0) >= 1:
                st += finish_steps("pour")
            elif SP["stage"] == "all" and SP.get("fin2", 0) >= 1:
                st += finish2_steps("pour")
        if SP["stage"] in ("xf",):
            st += direct_steps(PICK_AFTER)[:NPK] + xfer_steps("tap_carry")
        if SP["stage"] == "sp":   # DEV ONLY (snapshot resume at the end of `over`): the two-hand split onward
            st += split_steps(None)
        if SP["stage"] == "pk":   # DEV ONLY (snapshot resume at the end of lid_home): the pick + crack steps alone
            st += direct_steps(None)[:NPK] + crack_steps("tap_carry")
        if SP["stage"] in ("lay", "pick", "lidpick", "tap"):
            st += pick_steps("lid_home" if st else None)
        if SP["stage"] in ("tap",):   # re-grasp does not lift yet; kept out of "all"
            st += tap_steps("egg_pp")
        return Plan(*st)


def _mon(Policy):
    """Full-rate (plan tick) monitor of the crack: prints crack_x / split and every egg-bowl, hand-bowl force
    on ticks where the egg or the R hand touches the bowl, or the crack / split state moved (diagnostics only)."""
    _act = Policy.act
    M = {"n": 0, "cx": 0.0, "sq": 0.0}

    def act(self, obs):
        a = _act(self, obs)
        try:
            ex = obs.get("extra", {})
            cx, sq = float(ex.get("egg_crack_x", 0.0)), float(ex.get("egg_split_q", 0.0))
            f = {}
            for c in obs["contacts"]:
                A, B = c["a"], c["b"]
                if "bowl" in (A, B) and (A.startswith(("egg_", "RightHand", "LeftHand")) or B.startswith(("egg_", "RightHand", "LeftHand"))):
                    k = (A if B == "bowl" else B).replace("RightHand", "R").replace("LeftHand", "L")
                    f[k] = round(f.get(k, 0.0) + float(c["force"]), 1)
            ef = {k: v for k, v in f.items() if k.startswith("egg_") and "content" not in k}
            if SP.get("mon", 1) and M["n"] < SP.get("mon_n", 150) and (ef or abs(cx - M["cx"]) > 0.004 or abs(sq - M["sq"]) > 0.05):
                M["n"] += 1
                M["cx"], M["sq"] = cx, sq
                print(f"MON {float(obs['t']):.3f} crk {cx:.3f}/{int(ex.get('egg_crack_broken', 0))} split {math.degrees(sq):.1f}", f, flush=True)
        except Exception as e:  # noqa: BLE001
            if M["n"] == 0:
                M["n"] = 1
                print("MON err", repr(e), list(obs.get("extra", {}).keys())[:12], flush=True)
        return a
    Policy.act = act


_mon(Policy)
FH.dump_log_hook(Policy)
