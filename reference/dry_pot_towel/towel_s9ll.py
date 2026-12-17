"""dry_pot_towel reference DRAFT (2026-11-26): stage-by-stage body-driven cloth study.
Stage knob DP={"stage": ...}. Right hand: thumb-behind edge pinch of the towel's near layer at its left (medial) edge
("door-push" hand: palm forward, fingers up, the thumb palmar-abducted round the edge), lift off the bar.
Reads only info / obs / ctx.kin (no simulator state, no glue). Dev knobs (env DP, JSON) for stage tuning only."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import posescore as PS  # noqa: E402
from _lib import flatpinch as FP  # noqa: E402
from _lib import pickplace as PP  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home  # noqa: E402

FING = ("index", "middle", "ring", "little")
# open edge hand: fingers nearly straight, thumb palmar-abducted (in front of the palm) to pass behind the cloth layer
Q_OPEN = {**{f"R_{f}_mcp_flex": 0.15 for f in FING}, **{f"R_{f}_curl": 0.15 for f in FING},
          **{f"R_{f}_mcp_abd": 0.0 for f in FING}, "R_ring_cmc_flex": 0.0, "R_little_cmc_flex": 0.0,
          "R_thumb_cmc_flex": 0.0, "R_thumb_cmc_abd": 0.60, "R_thumb_cmc_opp": 0.30, "R_thumb_mcp_flex": 0.10,
          "R_thumb_ip_flex": 0.10}
Q_SHUT = {**Q_OPEN, "R_thumb_cmc_flex": 0.35, "R_thumb_cmc_abd": 0.15, "R_thumb_cmc_opp": 0.70,
          "R_thumb_mcp_flex": 0.45, "R_thumb_ip_flex": 0.35,
          **{f"R_{f}_mcp_flex": 0.35 for f in FING}, **{f"R_{f}_curl": 0.45 for f in FING}}
Q_GATHER = {**{f"R_{f}_mcp_flex": 1.2 for f in FING}, **{f"R_{f}_curl": 1.5 for f in FING},
            **{f"R_{f}_mcp_abd": 0.0 for f in FING}, "R_ring_cmc_flex": 0.1, "R_little_cmc_flex": 0.15,
            "R_thumb_cmc_flex": 0.5, "R_thumb_cmc_abd": 0.3, "R_thumb_cmc_opp": 0.8, "R_thumb_mcp_flex": 0.4,
            "R_thumb_ip_flex": 0.4}
D = {"stage": "towel", "probe": 0, "tilt": 20.0, "pin": 0.025, "z": 0.62, "T": [1.8, 0.8, 0.5, 2.0],
     "cand": ["palm", 1.0, 60, 20], "w_open": 0.03, "w_min": -0.01, "F": 4.0, "pre": [-0.05, 0.0, 0.0], "via": [-0.07, -0.08, 0.04],
     "lift": [[0.0, -0.03, 0.06], [-0.02, -0.12, 0.40], [-0.05, -0.28, 0.45]], "close": "gather", "lift_wrot": 0.05, "dthumb": {"cmc_abd": -0.6, "mcp_flex": 0.2, "ip_flex": 0.2}, "eff": 1.0, "thumb_eff": 1.0, "dur": 0}
D.update({"cand": ["palm", -1.0, -70, 0], "cy": 0.018, "w_open": 0.058, "z": 0.6, "close": "w", "pre": [-0.06, 0, 0], "via": [-0.07, -0.06, 0.08], "lift_wrot": 0.02, "pin": 0.04, "w_min": 0.0, "T": [1.8, 0.8, 0.5, 7.0], "lift": [[-0.03, -0.06, -0.02], [-0.07, -0.14, 0.08], [-0.1, -0.22, 0.22], [-0.16, -0.2, 0.32], [-0.24, -0.18, 0.34], [-0.3, -0.16, 0.34], [-0.37, -0.14, 0.36], [-0.36, -0.16, 0.45]], "hang": [[0.0, -0.1, 1.0], [0.05, 0.03, 0.86], [0.18, 0.032, 0.84], [0.32, 0.032, 0.84], [0.46, 0.032, 0.84], [0.44, -0.06, 0.77], [0.43, -0.12, 0.71], [0.42, -0.17, 0.66]], "T_hang": 8.5, "hang_hold": 1.0, "exit": [[0.42, -0.19, 0.6], [0.4, -0.24, 0.66]], "T_exit": 1.5})  # official defaults
SP = {**D, **json.loads(os.environ.get("DP", "{}"))}
EFF = {f"R_{f}": float(SP["eff"]) for f in FH.FINGERS}
EFF["R_thumb"] = float(SP["thumb_eff"])


def hand_axes(ctx, q):
    """(HandGeo, fingers dir, palmar normal) in the wrist frame for posture q (right hand)."""
    hg = FH.HandGeo(ctx, "R", q)
    f = FH.unit(hg.knuckle)
    across = FH.unit(hg.little_knuckle - hg.knuckle)
    n = FH.unit(np.cross(f, across))
    return hg, f, n


def towel_grid(obs):
    V = np.asarray(obs["extra"]["towel_verts"], float).reshape(15, 23, 3)
    return V


class Log(Skill):
    """Dev monitor: per-digit force on the towel, towel vertices on the bar, every `every` s."""
    name = "log"

    claims = ()

    def __init__(self, every=0.25):
        self.every, self.next = every, 0.0

    def start(self, ctx):
        pass

    def step(self, ctx):
        t = float(ctx.obs["t"])
        if t >= self.next:
            self.next = t + self.every
            V = np.asarray(ctx.obs["extra"]["towel_verts"], float).reshape(-1, 3)
            from hoigenbench.taskkit import cloth as CL
            _r = CL.hang_over_bar(V, [0.16, -0.04, 0.69], [0.61, -0.04, 0.69], 0.014)
            onbar = _r["n_on_bar"]
            _rel = V - np.array([0.16, -0.04, 0.69])
            _m = (_rel[:, 0] >= -0.01) & (_rel[:, 0] <= 0.46) & (np.abs(_rel[:, 1]) <= 0.034) & (_rel[:, 2] >= -0.014) & (_rel[:, 2] <= 0.044)
            if _m.any():
                print("ONBAR verts", np.round(V[_m][:6], 3).tolist(), flush=True)
            fd = {f[:2]: round(FH.link_force(ctx, "R", "towel", finger=f), 1) for f in FH.FINGERS}
            fp = round(FH.link_force(ctx, "R", "towel", palm=True), 1)
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"]); k._fk()
            W = k.wrist("R")
            pads = {}
            for nm_, b in (("th", "RightHandThumb3_pad"), ("in", "RightHandIndex4_pad"), ("mi", "RightHandMiddle4_pad")):
                pp = k.body_pose(b).p
                dd = np.linalg.norm(V - pp, axis=1)
                j = int(np.argmin(dd))
                pads[nm_] = (np.round(pp, 3).tolist(), round(float(pp[1] - V[j, 1]) * 1e3), round(float(dd[j]) * 1e3))
            print("PADS", pads, "DRAPE", _r["draped"], np.round(_r["side_mass"], 2).tolist(), flush=True)
            print(f"LOG t {t:.2f} digits {fd} palm {fp} onbar {onbar} zmin {V[:, 2].min():.3f} vmean {np.round(V.mean(0), 3).tolist()} "
                  f"wrist {np.round(W.p, 3).tolist()}", flush=True)
        return Status.RUNNING


class Policy(PlanPolicy):
    def build(self, info, ctx):
        V = towel_grid(ctx.obs)
        st = {}
        hgo, f_o, n_o = hand_axes(ctx, Q_OPEN)
        hgs, f_s, n_s = hand_axes(ctx, Q_SHUT)
        tilt = math.radians(float(SP["tilt"]))
        f_w = np.array([math.sin(tilt), 0.0, math.cos(tilt)])          # fingers up, leaning right by `tilt`
        n_w = np.array([0.0, 1.0, 0.0])                                 # palm toward the towel (+y)
        R = FH.frame(f_o, f_w, n_o, n_w)
        edge_x = float(V[0, 7, 0])
        y_layer = float(np.mean(V[:, 3:9, 1]))
        if SP["probe"]:
            for nm, hg, f, n in (("open", hgo, f_o, n_o), ("shut", hgs, f_s, n_s)):
                rel = {d: np.round(R @ hg.pad[d], 3).tolist() for d in ("thumb", "index", "middle")}
                print("PROBE", nm, "pads world-rotated (wrist origin)", rel, "thumb-index", np.round(R @ (hg.pad["thumb"] - hg.pad["index"]), 3).tolist(), flush=True)
            print("PROBE edge_x", round(edge_x, 3), "y_layer", round(y_layer, 3), flush=True)
        # candidate grasp: (shape, thumb side along y, heading, tilt) from the probe-2 scan (0 mm IK)
        shname, nside, hd, tl = SP["cand"]
        shp = FP.PalmPinchShape.of(ctx, "R") if shname == "palm" else PP.PinchShape.of(ctx, "R")
        grip = FP.Grip(shp, fingers=2)
        w_open = float(SP["w_open"])
        q_open = grip.q(w_open)
        c = np.array([edge_x + float(SP["pin"]), y_layer + float(SP.get("cy", 0.0)), float(SP["z"])])
        n = np.array([0.0, float(nside), 0.0])
        d = np.array([1.0, 0.0, 0.0])
        out = FP.scan(ctx, "R", shp, c, n, d, 0.004, headings=(hd,), tilts=(tl,), w_hand=w_open, trunk=False)
        P_g = out[0]["pose"]
        print("KNOT grasp err mm", round(out[0]["err"] * 1e3, 1), "wrist", np.round(P_g.p, 3).tolist(), flush=True)
        ko = FH.keep_outs(ctx, "R")
        pre, via = np.asarray(SP["pre"], float), np.asarray(SP["via"], float)
        P_pre, P_via = Pose(P_g.p + pre, P_g.R), Pose(P_g.p + via, P_g.R)
        s0 = FH.solve(ctx, "R", P_g, q_open, ko, restarts=True)
        seed = FH.arm_q(s0, "R", q_open)
        hn = set(FH.hand_names(ctx.info, "R"))
        arm = lambda q: {k: v for k, v in q.items() if k not in hn}
        sols = FH.chain(ctx, "R", [P_g, P_pre, P_via], [q_open] * 3, ko, seed=seed, iters=120)[::-1]
        for nm, (q, so) in zip(("via", "pre", "grasp"), sols):
            print("KNOT", nm, PS.row(nm, PS.score(ctx, "R", so))[:200], flush=True)
        lifts = [P_g.p + np.asarray(dd, float) for dd in SP["lift"]]
        q_close = Q_GATHER if SP["close"] == "gather" else grip.q(float(SP["w_min"]))
        if SP["close"] == "thumb":                      # fingers stay at the open posture; the thumb alone closes
            q_close = dict(q_open)
            for j, dv in SP["dthumb"].items():
                q_close[f"R_thumb_{j}"] = q_open[f"R_thumb_{j}"] + float(dv)
            print("QCLOSE", {k: round(v, 2) for k, v in q_close.items() if "thumb" in k}, "open", {k: round(v, 2) for k, v in q_open.items() if "thumb" in k}, flush=True)
        q_close = {**q_close, **{k: v for k, v in SP.get("qc", {}).items()}}
        q_lift = {**q_close, **{k: v for k, v in SP.get("qc2", {}).items()}}
        lsols = FH.chain(ctx, "R", [Pose(p, P_g.R) for p in lifts], [q_lift] * len(lifts), ko, seed=sols[-1][0],
                         iters=150, w_rot=float(SP["lift_wrot"]))
        for i, (q, so) in enumerate(lsols):
            print("KNOT lift", i, PS.row("l", PS.score(ctx, "R", so))[:200], flush=True)
        hsols = []
        if SP.get("hang"):
            hsols = FH.chain(ctx, "R", [Pose(np.asarray(p, float), P_g.R) for p in SP["hang"]], [q_lift] * len(SP["hang"]), ko,
                             seed=lsols[-1][0], iters=150, w_rot=float(SP["lift_wrot"]))
            for i, (q, so) in enumerate(hsols):
                print("KNOT hang", i, PS.row("h", PS.score(ctx, "R", so))[:120], flush=True)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        T = SP["T"]
        from _lib import edgepinch as EP  # noqa: F401
        steps = [
            Step("log", Log(), lane="mon"),
            Step("t_reach", FH.JointPath("R", [q for q, _ in sols], T[0], efforts=EFF, name="t_reach"), lane="R"),
            Step("t_close", FH.HandTo("R", q_close, T=T[1], efforts=EFF, name="t_close"), lane="R", after="t_reach")
            if SP["close"] != "flat" else
            Step("t_close", FP.FlatHold("R", grip, "towel", "tw", w_open=w_open, w_min=float(SP["w_min"]), F_goal=float(SP["F"]),
                                        v_close=0.03, timeout_s=1e4, effort=float(SP["eff"])), lane="R_hand", after="t_reach"),
            Step("t_lift", FH.JointPath("R", [q for q, _ in lsols], T[3], efforts=EFF, name="t_lift", hold_s=2.0),
                 lane="R", after="t_close") if SP["close"] != "flat" else
            Step("t_lift", FH.JointPath("R", [arm(q) for q, _ in lsols], T[3], name="t_lift", hold_s=2.0, claims=("R_arm",)),
                 lane="R", after="t_reach", when=lambda c: bool(c.blackboard.get("tw_held")) or float(c.obs["t"]) > 4.0),
        ]
        if hsols:
            steps[-1] = Step("t_lift", FH.JointPath("R", [q for q, _ in lsols], T[3], efforts=EFF, name="t_lift", hold_s=float(SP.get("lift_hold", 0.3))),
                             lane="R", after="t_close")
            steps.append(Step("t_hang", FH.JointPath("R", [q for q, _ in hsols], float(SP.get("T_hang", 3.0)), efforts=EFF, name="t_hang", hold_s=float(SP.get("hang_hold", 0.3))),
                              lane="R", after="t_lift"))
            steps.append(Step("t_open", FH.HandTo("R", q_open, T=0.5, efforts=EFF, name="t_open"), lane="R", after="t_hang"))
            ext = [np.asarray(p, float) for p in SP.get("exit", [])]
            if ext:
                esols = FH.chain(ctx, "R", [Pose(p, P_g.R) for p in ext], [q_open] * len(ext), ko, seed=hsols[-1][0], iters=150, w_rot=0.02)
                steps.append(Step("t_exit", FH.JointPath("R", [q for q, _ in esols], float(SP.get("T_exit", 1.2)), name="t_exit", hold_s=0.2),
                                  lane="R", after="t_open"))
            if SP.get("home", 1):
                from _lib.jointhome import JointHome
                steps.append(Step("t_home", JointHome("R", T=2.0, scene=("towel_bar", "table")), lane="R",
                                  after=("t_exit" if ext else "t_open")))
        return Plan(*steps)
