"""v6 copy (yf 0.20 -> 0.17, yp 0.25 -> 0.22: the bag moved 3 cm toward the person). Press steps extracted from the v5 plan (verbatim build body). chip_bag_clip body plan DRAFT (2026-11-30): real SMPL-X v3 hand, no stand-in pads, no glue.
Stage knob CB={"stage": ...} (env, JSON; dev only). Stages:
  sq   : R take-off from the lap -> over the bag's far half -> ROCKING press (fingertips -> flat -> heel, each phase a
         pivot about the loaded part: no slip on the film) with a force-trimmed depth (ForcePath, ~4 N) -> lift.
  clip : R index/middle pads press the clip's upper lever down on the table (E4, C2 half) -> release.
  home : JointHome both arms.
Reads only info / obs / ctx.kin (no simulator state, no hooks, no welds)."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import forcepath as FPa  # noqa: E402
from _lib import palmpress as PPr  # noqa: E402
from _lib import posescore as PS  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import press_turn as PT  # noqa: E402
from hoigenbench.skills import button as BT  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

D = {"stage": "all", "x0": 0.03, "yf": 0.17, "phi0": 35.0, "phi1": -28.0, "n1": 5, "n2": 5, "zs": 0.741,
     "mode": "rock", "fsrc": "both", "dtrunk": "up", "yp": 0.22, "thumb": {"cmc_flex": 0.0, "cmc_abd": 0.25, "cmc_opp": 0.0, "mcp_flex": 0.0, "ip_flex": 0.0},
     "frolls": [0.0, 4.0], "ftilts": [0.0, 3.0],
     "shallow": 0.004, "deep": -0.03, "F": 3.0, "kf": 0.3, "b0": 0.25, "T": [2.8, 3.0, 0.9],
     "via": [0.16, -0.04, 0.95], "hover": 0.05, "mcp": 0.08, "curl": 0.12, "trunk": 1, "log": 0.2,
     "clip_T": [1.6, 1.4, 1.0], "lever_y": -0.0218, "lever_F": 26.0, "home": 1,
     "draw": 0, "droll": 20.0, "dy0": 0.19, "dy1": 0.05, "dphi": 30.0, "dF": 0.4, "dkf": 0.4, "ddeep": -0.010, "dT": 3.5}
SP = {**D, **json.loads(os.environ.get("CB", "{}"))}
EFF = {f"R_{f}": 1.0 for f in FH.FINGERS}


def rx(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def bag_V(obs):
    return np.asarray(obs["extra"]["chip_bag_verts"], float).reshape(-1, 3)


class Log(Skill):
    name = "log"
    claims = ()

    def __init__(self, every=0.2):
        self.every, self.next, self.v0 = every, 0.0, None

    def start(self, ctx):
        pass

    def step(self, ctx):
        t = float(ctx.obs["t"])
        if t >= self.next:
            self.next = t + self.every
            V = bag_V(ctx.obs)
            if self.v0 is None:
                self.v0 = V.copy()
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"]); k._fk()
            W = k.wrist("R")
            fb = FH.link_force(ctx, "R", "chip_bag")
            fl = FH.link_force(ctx, "L", "chip_bag")
            ft = FH.link_force(ctx, "R", "table")
            fc = FH.link_force(ctx, "R", ("clip", "clip_part"))
            num, den = np.zeros(3), 0.0
            for c in ctx.obs["contacts"]:
                if (c["a"].startswith("RightHand") and c["b"] == "chip_bag") or (c["b"].startswith("RightHand") and c["a"] == "chip_bag"):
                    if "point" in c:
                        num += float(c["force"]) * np.asarray(c["point"], float); den += float(c["force"])
            pp = np.round(num / den, 3).tolist() if den > 0 else None
            dv = np.linalg.norm(V - self.v0, axis=1)
            top = V[[i * 23 + 22 for i in range(9)]]
            print(f"TOP t {t:.2f} edge y mean {top[:, 1].mean():.3f} min {top[:, 1].min():.3f} z max {V[:, 2].max():.3f} bag y extent {V[:, 1].min():.3f}..{V[:, 1].max():.3f}", flush=True)
            q = ctx.obs.get("extra", {}).get("clip_q")
            per = {}
            for c in ctx.obs["contacts"]:
                for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                    if a.startswith("RightHand") and b in ("chip_bag", "table"):
                        kk = (a.replace("RightHand", "")[:9], b[:3])
                        per[kk] = per.get(kk, 0.0) + float(c["force"])
            if per:
                print("PER", {f"{a}/{b}": round(v, 2) for (a, b), v in sorted(per.items(), key=lambda x: -x[1])[:8]}, flush=True)
            print(f"LOG t {t:.2f} Rbag {fb:.2f} Lbag {fl:.2f} Rtab {ft:.1f} Rclip {fc:.1f} pp {pp} wrist {np.round(W.p, 3).tolist()} "
                  f"bag dv max {dv.max()*1e3:.0f} mean {dv.mean()*1e3:.1f} mm zmin {V[:, 2].min():.4f} clip_q {q}", flush=True)
        return Status.RUNNING


def press_steps(info, ctx):
    """The v5 plan's build body (press E2 + old clip press steps), verbatim; returns (steps, extra)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W0 = {s: k.wrist(s) for s in ("R", "L")}
    print("INIT wrists", {s: np.round(W0[s].p, 3).tolist() for s in W0}, flush=True)
    c0 = ctx.obs["contacts"][:1]
    print("CONTACT keys", list(c0[0].keys()) if c0 else None, flush=True)
    st = {}
    hq = PPr.flat_q("R", mcp=float(SP["mcp"]), curl=float(SP["curl"]))
    hq.update({f"R_thumb_{kk}": float(v) for kk, v in SP.get("thumb", {}).items()})
    heel, n_loc, f_loc = PPr.heel_local(ctx, "R", hq)
    hg = FH.HandGeo(ctx, "R", hq)
    tip = 0.5 * (hg.pad["middle"] + hg.pad["index"])
    R0 = FH.frame(f_loc, np.array([0.0, 1.0, 0.0]), n_loc, np.array([0.0, 0.0, -1.0]))   # fingers +y, palm down
    ps_ = math.radians(float(SP.get("roll", 16.0)))      # radial (thumb) side up: the thumb tip clears the film
    R0 = np.array([[math.cos(ps_), 0.0, math.sin(ps_)], [0.0, 1.0, 0.0], [-math.sin(ps_), 0.0, math.cos(ps_)]]) @ R0

    def Rp(phi):                                    # phi > 0: fingertips down
        return rx(-phi) @ R0
    d_loc = tip - heel
    phis = np.linspace(-40, 40, 801)
    dz = [float((Rp(p) @ d_loc)[2]) for p in phis]
    phi_flat = float(phis[int(np.argmin(np.abs(dz)))])
    Lw = float(np.linalg.norm((Rp(phi_flat) @ d_loc)[:2]))
    print("HAND tip", np.round(tip, 3).tolist(), "heel", np.round(heel, 3).tolist(), "phi_flat", phi_flat, "L", round(Lw, 3), flush=True)
    x0, yf, zs = float(SP["x0"]), float(SP["yf"]), float(SP["zs"])
    P_tip = np.array([x0, yf, zs])
    P_heel = np.array([x0, yf - Lw, zs])
    # pad contact surface ~ below the pad body: the force loop finds the real depth
    knots = []                                      # (pivot world, pivot local, phi)
    R0_draw = R0.copy()                              # fingers +y, rolled thumb-up (kept for the draw stage)
    if SP.get("droll") is not None:
        pd_ = math.radians(float(SP["droll"]) - float(SP.get("roll", 16.0)))
        R0_draw = np.array([[math.cos(pd_), 0.0, math.sin(pd_)], [0.0, 1.0, 0.0], [-math.sin(pd_), 0.0, math.cos(pd_)]]) @ R0_draw
    if SP.get("mode", "rock") == "draw":            # E3 stage 1 probe: fingertip pads on the top band, draw toward the person
        for yy in np.linspace(float(SP.get("dy0", 0.19)), float(SP.get("dy1", 0.03)), int(SP.get("dn", 9))):
            knots.append((np.array([x0, yy, zs]), tip, float(SP.get("dphi", 30.0))))
    elif SP.get("mode", "rock") == "flat":            # press test: rock +-3 deg about the palm patch centre
        pc_w = np.array([x0, float(SP.get("yp", 0.30)), zs])
        pcb = PPr.plan_contact(ctx, "R", pc_w, hand_q=hq, heading=(0.0, 1.0, 0.0), yaws=(0.0,),
                               tilts=tuple(SP.get("ftilts", [0.0, 4.0, 8.0])), rolls=tuple(SP.get("frolls", [0.0, 8.0, 16.0])),
                               band=float(SP.get("band", 0.004)), gap=0.0, ko=FH.keep_outs(ctx, "R", table=False))
        print("FLAT patch", {kk: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else v) for kk, v in pcb.items() if kk not in ("q", "P", "hand_q")}, flush=True)
        Rf = np.asarray(pcb["P"].R, float)
        pc_l = np.asarray(pcb["heel"], float)
        R0 = Rf
        phi_flat = 0.0
        for p in (3.0, 1.5, 0.0, -1.5, -3.0, -1.5, 0.0, 1.5, 3.0):
            knots.append((pc_w, pc_l, p))
    else:
        for p in np.linspace(float(SP["phi0"]), phi_flat, int(SP["n1"])):
            knots.append((P_tip, tip, p))
        for p in np.linspace(phi_flat, float(SP["phi1"]), int(SP["n2"]))[1:]:
            knots.append((P_heel, heel, p))

    def wpose(piv_w, piv_l, phi, dzz):
        R = Rp(phi)
        return Pose(np.asarray(piv_w, float) + np.array([0, 0, dzz]) - R @ piv_l, R)
    ko = FH.keep_outs(ctx, "R", table=False)
    P_far = wpose(*knots[0], float(SP["shallow"]))
    TR = {}
    if SP["trunk"]:
        s0 = FH.solve(ctx, "R", P_far, hq, ko, restarts=True, trunk=True)
        TR = {n: v for n, v in s0.targets.items() if n[:2] not in ("R_", "L_")}
        print("TRUNK", {n: round(math.degrees(v), 1) for n, v in TR.items() if abs(v) > 0.01}, "err", round(float(s0.pos_err_m) * 1e3, 1), flush=True)
        seed0 = {**FH.arm_q(s0, "R", hq), **TR}
    else:
        s0 = FH.solve(ctx, "R", P_far, hq, ko, restarts=True, trunk=False)
        seed0 = FH.arm_q(s0, "R", hq)
    print("KNOT far", PS.row("far", PS.score(ctx, "R", s0))[:220], flush=True)

    k.sync(ctx.obs["mj_qpos"]); k._fk()
    TR0 = {n: float(v) for n, v in k.get(list(TR.keys())).items()} if TR else {}
    print("TR0", {n: round(math.degrees(v), 1) for n, v in TR0.items()}, flush=True)
    TRd = TR0 if SP.get("dtrunk") == "up" else TR

    def chainq(poses, seed, tr=None):
        tr = TR if tr is None else tr
        out, q = [], {**seed, **tr}
        errs = []
        for P in poses:
            so = FH.solve(ctx, "R", P, hq, ko, seed=q, iters=120, trunk=False, restarts=False)
            q = {**FH.arm_q(so, "R", hq), **tr}
            out.append(q)
            errs.append(PS.score(ctx, "R", so).get("err_mm", 0.0))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        return out, errs

    def k_reach(c):
        hov = wpose(*knots[0], float(SP["shallow"]) + float(SP["hover"]))
        v1 = Pose(np.asarray(SP.get("lv1", [0.16, -0.24, 0.86]), float), Rp(40.0))
        via = Pose(np.asarray(SP["via"], float), Rp(float(SP.get("via_phi", 15.0))))
        if SP.get("tramp", 1) and TR:
            mix = lambda a: {n: (1 - a) * TR0[n] + a * TR[n] for n in TR}
            q1, e1 = chainq([v1], seed0, tr=TR0)
            q2, e2 = chainq([via], q1[-1], tr=mix(0.5))
            q3, e3 = chainq([hov], q2[-1], tr=TR)
            qs, errs = q1 + q2 + q3, e1 + e2 + e3
        else:
            qs, errs = chainq([v1, via, hov], seed0)
        print("KNOT reach errs", [round(e, 1) for e in errs], flush=True)
        st["hov"] = qs[-1]
        return qs

    def k_rock(c):
        A, ea = chainq([wpose(pw, pl, ph, float(SP["shallow"])) for pw, pl, ph in knots], st["hov"])
        B, eb = chainq([wpose(pw, pl, ph, float(SP["deep"])) for pw, pl, ph in knots], A[0])
        print("KNOT rock errs A", [round(e, 1) for e in ea], "B", [round(e, 1) for e in eb], flush=True)
        st["act"] = (1, len(A))
        st["last"] = knots[-1]
        return A, B

    def k_lift(c):
        pw, pl, ph = st["last"]
        P = wpose(pw + np.array([0.0, -0.03, 0.0]), pl, ph * 0.5, 0.07)
        qs, errs = chainq([P], st["hov"])
        print("KNOT lift errs", [round(e, 1) for e in errs], flush=True)
        return qs

    # ---- draw (E3 stage 1, B8-2's draw to the edge with real fingertip pads): measured d1 ----
    def Rd(phi):
        return rx(-phi) @ R0_draw
    dphi, x0d = float(SP.get("dphi", 30.0)), float(SP.get("x0d", x0))
    dys = np.linspace(float(SP.get("dy0", 0.19)), float(SP.get("dy1", 0.01)), int(SP.get("dn", 9)))
    dpose = lambda yy, dzz: Pose(np.array([x0d, yy, zs + dzz]) - Rd(dphi) @ tip, Rd(dphi))

    def k_dreach(c):
        qs, errs = chainq([dpose(dys[0] + 0.02, 0.07), dpose(dys[0], 0.04)], st.get("hov", seed0), tr=TRd)
        print("KNOT dreach errs", [round(e, 1) for e in errs], flush=True)
        st["dhov"] = qs[-1]
        return qs

    def k_draw(c):
        A, ea = chainq([dpose(yy, float(SP["shallow"])) for yy in dys], st["dhov"], tr=TRd)
        B, eb = chainq([dpose(yy, float(SP["deep"]) if SP.get("ddeep") is None else float(SP["ddeep"])) for yy in dys], A[0], tr=TRd)
        print("KNOT draw errs A", [round(e, 1) for e in ea], "B", [round(e, 1) for e in eb], flush=True)
        st["dact"] = (1, len(A))
        return A, B

    def k_dlift(c):
        qs, errs = chainq([dpose(dys[-1] - 0.02, 0.07)], st["dhov"], tr=TRd)
        print("KNOT dlift errs", [round(e, 1) for e in errs], flush=True)
        return qs
    draw_steps = [
        Step("d_reach", FH.JointPath("R", k_dreach, float(SP.get("dTr", 2.2)), efforts=EFF, name="d_reach", hold_s=0.05), lane="R", after="r_lift"),
        Step("d_draw", FPa.ForcePath("R", k_draw, float(SP.get("dT", 4.0)), force=lambda c: FH.link_force(c, "R", "chip_bag"),
                                     target=float(SP.get("dF", 0.4)), k=float(SP.get("dkf", 0.4)), b0=float(SP["b0"]),
                                     active=lambda: st["dact"], efforts=EFF, name="d_draw"), lane="R", after="d_reach"),
        Step("d_lift", FH.JointPath("R", k_dlift, 0.9, efforts=EFF, name="d_lift", hold_s=0.05), lane="R", after="d_draw"),
    ]
    T = SP["T"]
    steps = [Step("log", Log(float(SP["log"])), lane="mon")]
    # ---- clip: the pointing index presses the upper lever down on the table (E4; C2 half) ----
    o = ctx.scene.obj("clip")
    Rc, pc = np.asarray(o.R, float), np.asarray(o.pos, float)
    lever_pt = pc + Rc @ np.array([float(SP["lever_y"]), 0.0, 0.0183 + float(SP.get("lever_dz", 0.0))])
    print("CLIP base", np.round(pc, 4).tolist(), "x axis", np.round(Rc[:, 0], 3).tolist(), "lever_pt", np.round(lever_pt, 4).tolist(), flush=True)
    frame = BT.finger_frame(ctx, "R")
    ytr = tuple(tuple(x) for x in SP.get("ytr", [[0.0, -20.0, 0.0], [0.0, -30.0, 0.0], [0.0, -10.0, 0.0], [20.0, -20.0, 0.0], [-20.0, -20.0, 0.0]]))
    goals = lambda c: PT.down_press_poses(c, "R", lever_pt, np.array([0.0, -1.0, 0.0]), gap=0.03, frame=frame, ytr=ytr)
    q_open_done = PT.q_extra("clip_q", lo=float(SP.get("q_done", 0.27)))
    def k_lapvia(c):
        v1 = Pose(np.asarray(SP.get("lv1", [0.16, -0.24, 0.86]), float), Rp(40.0))
        v2 = Pose(np.asarray(SP.get("lv2", [0.18, -0.06, 0.95]), float), Rp(15.0))
        qs, errs = chainq([v1, v2], seed0)
        print("KNOT lapvia errs", [round(e, 1) for e in errs], flush=True)
        return qs
    FING4 = ("index", "middle", "ring", "little")
    q_fist = {**{f"R_{f}_mcp_flex": float(SP.get("fmcp", 1.35)) for f in FING4}, **{f"R_{f}_curl": float(SP.get("fcurl", 1.8)) for f in FING4},
              **{f"R_{f}_mcp_abd": 0.0 for f in FING4}, "R_ring_cmc_flex": 0.1, "R_little_cmc_flex": 0.15,
              "R_thumb_cmc_flex": 0.5, "R_thumb_cmc_abd": 0.3, "R_thumb_cmc_opp": 0.8, "R_thumb_mcp_flex": 0.4, "R_thumb_ip_flex": 0.4}
    jaw_y = float(pc[1])

    def accept(c, P0, sph):                         # nothing but the patch low over the jaw side of the pivot
        for cw, rr in sph:
            if cw[1] > jaw_y - 0.004 and cw[2] - rr < lever_pt[2] + 0.010:
                return False
        return True
    st["fist"] = PPr.plan_contact(ctx, "R", lever_pt, hand_q=q_fist, heading=tuple(SP.get("fhead", [0.0, 1.0, 0.0])), yaws=(0.0, -15.0, 15.0),
                                  tilts=tuple(SP.get("ftilt", [0.0, 15.0, 30.0, -15.0])), rolls=(0.0,), gap=0.03, band=0.004,
                                  accept=accept, ko=FH.keep_outs(ctx, "R", table=False))
    fb_ = st["fist"]
    print("FIST plan", None if fb_ is None else {kk: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else v) for kk, v in fb_.items() if kk not in ("q", "P", "hand_q")}, flush=True)

    def k_clippre(c):
        fb = st["fist"]
        so = FH.solve(c, "R", fb["P"], q_fist, FH.keep_outs(c, "R", table=False), seed=None, trunk=False, restarts=True)
        print("KNOT clippre", PS.row("cp", PS.score(c, "R", so))[:200], flush=True)
        q = FH.arm_q(so, "R", q_fist)
        up = Pose(np.asarray(fb["P"].p, float) + np.array([0.0, -0.03, 0.05]), fb["P"].R)
        so2 = FH.solve(c, "R", up, q_fist, FH.keep_outs(c, "R", table=False), seed=q, trunk=False, restarts=False)
        c.kin.sync(c.obs["mj_qpos"])
        return [FH.arm_q(so2, "R", q_fist), q]
    clip_steps = [
        Step("c_reach", FH.JointPath("R", k_clippre, float(SP["clip_T"][0]), efforts=EFF, name="c_reach", hold_s=0.05), lane="R"),
        Step("c_press", PPr.PalmPress("R", lever_pt, ("clip_part",), q_open_done, hand_q=q_fist, heel=st["fist"]["heel"] if st["fist"] else None,
                                      F_touch=0.5, F_set=float(SP["lever_F"]), F_max=float(SP["lever_F"]) + 14.0, v_free=0.03, v_press=float(SP.get("vp", 0.03)),
                                      seek_max=float(SP.get("seek", 0.10)), hold_s=0.3, retract=0.05, retract_T=0.7, fk="commanded"), lane="R", after="c_reach"),
    ]
    if SP["stage"] == "clip":
        clip_steps[0].after = "c_via"
        steps += [Step("c_via", FH.JointPath("R", k_lapvia, 1.6, efforts=EFF, name="c_via", hold_s=0.0), lane="R")] + clip_steps
        if SP["home"]:
            steps.append(Step("r_home", JH.JointHome("R", trunk=True, retreat="up", scene=("chip_bag", "clip")), lane="R", after="c_press"))
        return steps
    steps += [
        Step("r_reach", FH.JointPath("R", k_reach, T[0], efforts=EFF, name="r_reach", hold_s=0.05), lane="R"),
        Step("r_rock", FPa.ForcePath("R", k_rock, T[1], force=(lambda c: FH.link_force(c, "R", "chip_bag") + FH.link_force(c, "R", "table"))
                                     if SP.get("fsrc") == "both" else (lambda c: FH.link_force(c, "R", "chip_bag")),
                                     target=float(SP["F"]), k=float(SP["kf"]), b0=float(SP["b0"]),
                                     active=lambda: st["act"], efforts=EFF, name="r_rock"), lane="R", after="r_reach"),
        Step("r_lift", FH.JointPath("R", k_lift, T[2], efforts=EFF, name="r_lift", hold_s=0.05), lane="R", after="r_rock"),
    ]
    last = "r_lift"
    if SP["stage"] == "all" and SP.get("draw", 0):
        steps += draw_steps
        last = "d_lift"
    if SP["stage"] == "all":
        clip_steps[0].after = last
        steps += clip_steps
        last = "c_press"
    if SP["home"]:
        steps.append(Step("r_home", JH.JointHome("R", trunk=bool(SP["trunk"]), retreat="up", scene=("chip_bag", "clip")),
                          lane="R", after=last))
    return steps



