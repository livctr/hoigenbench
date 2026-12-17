"""fridge_note body plan (2026-11-30). Tail: L rakes the pad toward the body by its far face, presses its exposed far strip (right part, away from the off-pad strip sphere), R index hooks the note near edge and lifts it along its arc (real peel), then R out and home. Stages (env FN_STAGE): pick, click, write, close, all.
Right hand: flatpick side TIP pinch of the pen near its tip end -> squeeze -> lift. Left hand: index tip pushes the
plunger along the pen axis (click open). Right hand carries the pen tip-down over the note; left hand steadies the pad;
the tip traces strokes on the note; left index clicks the pen closed.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np

# 2026-12-03: the pinned options of the best dev run (hand-over / door recipe v2 + armplan rests, R supination fixes).
# setdefault: the official run (no env) uses exactly these; an env still overrides them for dev. Discrete plan-time choices
# found in dev are pinned too (L park goal + RRT seed, R rest seed, R_away / pull-out forearm turns, door lean / turn).
PINNED = {
    # hand-over re-aim, door table keep-out, note spot
    "FN_WV1": "0.07", "FN_LFNAT": "1", "FN_LFKEY": "0,-30", "FT_RSJB": "2", "FT_RFIX": "1", "FT_RPTR": "1", "FT_LLT": "3.6",
    "FT_DNAT": "1", "FT_DKEY": "30,-45", "FT_DTKO": "1", "FT_DX": "-0.02", "FT_DZ": "1.02",
    # fixes (pull-out unwind, thumb IP clamp; FT_RTR2 is unused once FT_AREST replaces the rest)
    "FT_RTR2": "0.5", "FT_POPR": "40", "FT_IPMIN": "-12",
    # armplan rests (L park over the thigh, R rest with the trunk return, L lands with it), R_away forearm unwind,
    # door knots by natural IK (stick by the chain), L park planned under the door trunk, R door 0.4 s after the L pull-out starts
    "FT_AREST": "1", "FT_RAWU": "40", "FT_ALCON": "1", "FT_AVIA": "0", "FT_DAP": "2", "FT_ALQB": "1", "FT_RW2": "0.4",
    # pinned plan-time choices
    "FT_APIN": "0.06,0.04,10,0", "FT_ARSEED": "0", "FT_RAWUD": "-30", "FT_POPRD": "0,30",
}
for _k, _v in PINNED.items():
    os.environ.setdefault(_k, _v)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import flatpick as FK  # noqa: E402
from _lib import inhand as IH  # noqa: E402
from _lib import squeeze as SQ  # noqa: E402
from _lib import palmpress as PM  # noqa: E402
from _lib import jointtakeoff as JT  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib.tipservo import TipServo  # noqa: E402
from _lib import posture as PO  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fntail as TT  # noqa: E402  (hand-over + door tail, reference/fridge_note/fntail.py)

E = os.environ.get
g = lambda k, d: float(E(k, str(d)))
STAGE = E("FN_STAGE", "close")
UP = np.array([0.0, 0.0, 1.0])
ALONG = g("FN_ALONG", 0.03)
TN = g("FN_N", 12.0)
LIFT = g("FN_LIFT", 0.08)
EFF_R = {f"R_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
EFF_L = {f"L_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}


class Mon(Skill):
    name = "fn_mon"

    def __init__(self, T=60.0, every=0.25):
        self.T, self.every = T, every
        self.claims = ()

    def start(self, ctx):
        self.t0, self.tn = ctx.t, ctx.t
        self.z0 = float(ctx.scene.obj("pen").pos[2])
        self.n0 = np.asarray(ctx.scene.obj("note").pos, float).copy()

    def step(self, ctx):
        if ctx.t >= self.tn:
            self.tn += self.every
            agg = {}
            for c in ctx.obs["contacts"]:
                for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                    if "Hand" in a and (b.startswith("pen") or b.startswith("note") or b.startswith("pad") or b == "table"):
                        key = (a.replace("RightHand", "R").replace("LeftHand", "L"), b)
                        agg[key] = agg.get(key, 0.0) + float(c["force"])
            o = ctx.scene.obj("pen")
            R = np.asarray(o.R, float)
            ex = ctx.obs.get("extra", {})
            nd = 1e3 * float(np.linalg.norm(np.asarray(ctx.scene.obj("note").pos, float) - self.n0))
            s = (f"FNMON t={ctx.t:.2f} pen z+{1e3 * (float(o.pos[2]) - self.z0):.0f}mm ax=({R[0, 0]:.2f},{R[1, 0]:.2f},{R[2, 0]:.2f})"
                 f" tip={1e3 * float(ex.get('pen_tip', 0)):.2f} plg={1e3 * float(ex.get('pen_plunger', 0)):.2f}"
                 f" open={ex.get('pen_open')} clicks={ex.get('pen_clicks')} note_d={nd:.1f}mm")
            s += " | " + " ".join(f"{k[0]}:{k[1]}={v:.1f}" for k, v in sorted(agg.items()) if v >= 0.2)
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
            s += f" Ltip={np.round(k.fingertips('L')[1], 3).tolist()} btn={np.round(pen_pt(ctx, -0.078), 3).tolist()}"
            stp = ctx.blackboard.get("steps", {})
            s += " ST " + ",".join(f"{a}:{b[:2]}" for a, b in stp.items() if b not in ("done", "pending", "waiting"))
            print(s, flush=True)
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


POINT = lambda s: {**{f"{s}_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", 1.35), ("curl", 1.3), ("mcp_abd", 0.0))},
                   f"{s}_index_mcp_flex": 0.12, f"{s}_index_curl": 0.08, f"{s}_index_mcp_abd": 0.0,
                   f"{s}_thumb_cmc_flex": 0.5, f"{s}_thumb_cmc_abd": 0.2, f"{s}_thumb_cmc_opp": 0.9, f"{s}_thumb_mcp_flex": 0.5, f"{s}_thumb_ip_flex": 0.5}
S = {}


def idx_geo(c, side):
    """index pad point (tip minus htr along the distal phalanx), distal direction, palm normal: wrist frame, POINT shape."""
    hq = POINT(side)
    _, n_loc, _ = PM.heel_local(c, side, hq)
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
    W = k.wrist(side)
    SN = FH.SIDE_NAME[side]
    tip = np.asarray(W.R, float).T @ (k.fingertips(side)[1] - np.asarray(W.p, float))
    f_loc = FH.unit(np.asarray(W.R, float).T @ (np.asarray(k.fingertips(side)[1], float) - np.asarray(k.body_pose(f"{SN}HandIndex3").p, float)))
    k.sync(c.obs["mj_qpos"])
    return tip - g("FN_HTR", 0.004) * f_loc, f_loc, n_loc


def PPc(c, side):
    from _lib import pickplace as PPm
    return PPm.commanded(c, FH.arm_names(c.info, side))


def PPc_hand(c):
    from _lib import pickplace as PPm
    return PPm.commanded(c, FH.hand_names(c.info, "R"))


def pen_pt(c, x_loc):
    o = c.scene.obj("pen")
    return np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([x_loc, 0.0, 0.0])


class STS(TipServo):
    """TipServo that writes its arm's stiffness every tick (an idled arm sits at 0.5)."""
    def __init__(self, *a, stiff=None, **k):
        super().__init__(*a, **k)
        self.stf = stiff

    def step(self, ctx):
        if self.stf:
            ctx.cmd.stiff(f"{self.side}_arm", self.stf)
        return super().step(ctx)


def _unit(v):
    v = np.asarray(v, float)
    return v / max(1e-12, float(np.linalg.norm(v)))


def obj_pt(c, nm, x, y, z):
    o = c.scene.obj(nm)
    return np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([x, y, z])


def hook_hand(side, idx=(0.10, 0.10), th=(0.2, 0.7, 0.3, 0.1, 0.1), others=(1.35, 1.3)):
    """Hook posture: index straight-ish, middle / ring / little curled, thumb parked."""
    q = {f"{side}_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", others[0]), ("curl", others[1]), ("mcp_abd", 0.0))}
    q.update({f"{side}_index_mcp_flex": idx[0], f"{side}_index_curl": idx[1], f"{side}_index_mcp_abd": 0.0})
    q.update({f"{side}_thumb_{j}": v for j, v in zip(("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex"), th)})
    return q


def hook_geo(c, side, q):
    """wrist-frame index tip end and distal axis of posture q."""
    k, Sd = c.kin, FH.SIDE_NAME[side]
    k.sync(c.obs["mj_qpos"]); k.set_commanded(q); k._fk()
    W = k.wrist(side)
    Wp, WR = np.asarray(W.p, float), np.asarray(W.R, float)
    B = k.body_pose(f"{Sd}HandIndex4")
    BR = np.asarray(B.R, float)
    tipend = WR.T @ (np.asarray(B.p) + BR @ np.array([-0.0259, 0.0, 0.0025]) - Wp)
    ax = WR.T @ (BR @ np.array([-1.0, 0, 0]))
    k.sync(c.obs["mj_qpos"])
    return tipend, ax


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        roff = g("FN_ROFF", 1.0) > 0      # joint take-off of R from the lap first (the table edge is above the hands)
        steps, key = FK.side_pinch_steps("R", "pen", target_N=TN, lift=LIFT, hold_s=0.3, carry=(-0.02, 0.0, 0.01),
                                         along=ALONG, end_hold_s=float(E("FN_HOLD", "0.1")), after="R_off" if roff else None,
                                         via_back=g("FN_VIAB", 0.08),
                                         squeeze_kw={"drift_mm": g("FN_SQD", 15.0), "drift_deg": g("FN_SQDD", 25.0)})
        extra = [Step("mon", Mon(T=g("FN_MON", 60.0)), lane="mon")]
        if roff:
            extra.append(Step("R_off", JT.JointTakeoff("R", T=g("FN_ROFT", 0.5), abd=g("FN_ROFA", 0.3),
                                                       nom={"shoulder_rot": -0.1, "elbow_flex": g("FN_ROFEL", 0.45), "shoulder_flex": g("FN_ROFSF", -0.4)}), lane="R"))
        bb = ctx.blackboard
        o0 = ctx.scene.obj("pen")
        S["pen0"] = (np.asarray(o0.pos, float).copy(), np.asarray(o0.R, float).copy())
        BX = -0.078                                # button face, pen frame (button_local)
        def rz(a):
            a = math.radians(a); return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])

        def ry(a):
            a = math.radians(a); return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])

        def l_frame(c, ax):
            pt, f_loc, n_loc = idx_geo(c, "L")
            S["l_pt"] = pt
            if abs(float(ax[2])) < 0.7:
                return FH.frame(f_loc, ax, n_loc, np.array([0.0, 0.0, -1.0])), pt
            o = c.scene.obj("pen")
            P = np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([-0.078 - 0.008, 0, 0])
            koL = FH.keep_outs(c, "L", other_arm=False)
            best = None
            for pw in ([0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0.7, -0.7, 0], [-0.7, -0.7, 0]):
                R0 = FH.frame(f_loc, ax, n_loc, np.array(pw, float))
                sol = FH.solve(c, "L", Pose(P - R0 @ pt, R0), POINT("L"), koL, restarts=True)
                e = 1e3 * sol.pos_err_m
                print(f"FNLF pw {pw} err {e:.1f}", flush=True)
                if best is None or e < best[0]:
                    best = (e, R0)
            c.kin.sync(c.obs["mj_qpos"])
            if g("FN_LFNAT", 0.0) > 0:   # L wrist flex 54-68 for 3.7 s at click2 without it: roll about the pen axis + pitch about the index tip
                Rb = best[1]
                tip = P                    # the index pad point (pt) sits at P
                cands = {}
                for rl in [float(v) for v in E("FN_LFROLLS", "-45,-30,-15,0,15,30,45").split(",")]:
                    for pi in [float(v) for v in E("FN_LFPITCHS", "-30,-15,0,15").split(",")]:
                        R1 = FH.rot_about(np.asarray(ax, float), math.radians(rl)) @ Rb
                        R1 = FH.rot_about(R1 @ np.cross(f_loc, n_loc), math.radians(pi)) @ R1
                        cands[(rl, pi)] = R1
                key = E("FN_LFKEY", "")
                if key:                    # pinned choice
                    kk = tuple(float(v) for v in key.split(","))
                    cands = {kk: cands.get(kk) if kk in cands else FH.rot_about(Rb @ np.cross(f_loc, n_loc), math.radians(kk[1])) @ FH.rot_about(np.asarray(ax, float), math.radians(kk[0])) @ Rb}
                rows = []
                for kk, R1 in cands.items():
                    sol = FH.solve(c, "L", Pose(tip - R1 @ pt, R1), POINT("L"), koL, seed=None, restarts=True)
                    e = 1e3 * sol.pos_err_m
                    q = FH.arm_q(sol, "L", POINT("L"))
                    pc = PO.posture_cost(q, c, "L")
                    rows.append((pc + 2.0 * max(0.0, e - 1.5), kk, e, pc, PO.flags_of(PO.posture_terms(q, c, "L"))[:3], R1))
                    c.kin.sync(c.obs["mj_qpos"])
                rows.sort(key=lambda r: r[0])
                for r in rows[:6]:
                    print(f"FNLF nat {r[1]} score {r[0]:.2f} err {r[2]:.1f} cost {r[3]:.2f} {r[4]}", flush=True)
                return rows[0][5], pt
            return best[1], pt

        def turn_knots(c):
            X = IH.measure(c, "R", "pen")
            S["X"] = X
            hq = bb[key]["q_hold"]
            koR, koL = FH.keep_outs(c, "R", finger_table_m=0.0), FH.keep_outs(c, "L", other_arm=False)
            cg = np.array([g("FN_CX", 0.06), g("FN_CY", 0.12), g("FN_CZ", 0.86)])
            best = None
            for yaw in [float(v) for v in E("FN_YAWS", "20,40,60").split(",")]:
                for pit in [float(v) for v in E("FN_PITS", "0,20").split(",")]:
                    Rg = rz(yaw) @ ry(pit) @ X[3]
                    G = IH.wrist_for(X, cg, Rg)
                    solR = FH.solve(c, "R", G, hq, koR, restarts=True)
                    ax = FH.unit(Rg[:, 0])
                    R0, pt = l_frame(c, ax)
                    P = cg + Rg @ np.array([-0.078 - 0.008, 0, 0])
                    solL = FH.solve(c, "L", Pose(P - R0 @ pt, R0), POINT("L"), koL, restarts=True)
                    eR, eL = 1e3 * solR.pos_err_m, 1e3 * solL.pos_err_m
                    print(f"FNTURN yaw {yaw} pit {pit} errR {eR:.1f} rotR {np.degrees(getattr(solR, 'rot_err_rad', 0)):.1f} errL {eL:.1f} rotL {np.degrees(getattr(solL, 'rot_err_rad', 0)):.1f}", flush=True)
                    cost = eR + eL
                    if best is None or cost < best[0]:
                        best = (cost, yaw, pit, Rg, solR)
            c.kin.sync(c.obs["mj_qpos"])
            _, yaw, pit, Rg, solR = best
            print(f"FNTURN best yaw {yaw} pit {pit}", flush=True)
            S["Rg"], S["cg"] = Rg, cg
            q1 = FH.arm_q(solR, "R", hq)
            S["turn_q"] = dict(q1)
            mid = IH.wrist_for(X, 0.5 * (X[2] + cg), IH.slerp(X[3], Rg, 0.5))
            ch = FH.chain(c, "R", [mid], [hq], koR, seed=q1)
            return [ch[0][0], q1]

        steps.append(Step("R_turn", FH.JointPath("R", turn_knots, T=1.4, efforts=EFF_R, hold_s=0.1, name="R_turn"),
                          lane="R", after=f"{key}_carry"))
        steps.append(Step("R_hold", FK.LazyHandTo("R", lambda c: bb[key]["q_hold"], T=0.2, efforts=EFF_R,
                                                  hold_until=lambda c: S.get("click_done", False) and STAGE != "click" and c.t > S["t_click"] + g("FN_CWAIT", 1.4)),
                          lane="R", after="R_turn"))

        def click_wps(n):
            def f(c):
                o = c.scene.obj("pen")
                ax = FH.unit(np.asarray(o.R, float)[:, 0])
                R0, pt = l_frame(c, ax)
                S["click_R0"] = R0
                at = lambda d: (lambda cc: pen_pt(cc, BX - d))
                ko = FH.keep_outs(c, "L", other_arm=False)
                for d in (0.04, 0.008, -0.009):
                    P = at(d)(c)
                    sol = FH.solve(c, "L", Pose(P - R0 @ pt, R0), POINT("L"), ko, restarts=True)
                    print(f"FNCLICK d={d} tgt={np.round(P, 3).tolist()} err_mm={1e3 * sol.pos_err_m:.1f} rot={np.degrees(getattr(sol, 'rot_err_rad', 0)):.1f}", flush=True)
                c.kin.sync(c.obs["mj_qpos"])
                ye = min(float(p[1]) for p in c.info["constants"]["table"]["polygon"])
                zt = float(c.info["constants"]["table"]["z_top"])
                via = np.array([g("FN_LVX", -0.10), ye - g("FN_LVB", 0.0), zt + g("FN_LVZ", 0.14)])
                return [{"p": via, "R": R0, "T": 0.9, "servo": 0},
                        {"p": at(0.04), "R": R0, "T": 0.9, "servo": 1},
                        {"p": at(0.008), "R": R0, "T": 0.5, "servo": 2},
                        {"p": at(-g("FN_PUSH", 0.018)), "R": R0, "T": 0.7, "servo": 0},
                        {"p": (lambda cc: pen_pt(cc, BX - 0.03) + np.array([0, 0, g("FN_CUP", 0.0)])), "R": R0, "T": 0.6, "servo": 0}][n:]
            return f

        def clicked(c):
            ex = c.obs.get("extra", {})
            if float(ex.get("pen_open", 0)) >= 0.5 and not S.get("click_done"):
                S["click_done"] = True
                S["t_click"] = c.t
                c.mark(skill="fn", event="clicked", t=c.t)
            return False

        S["click_wps"] = click_wps
        steps.append(Step("L_off", JT.JointTakeoff("L", T=g("FN_OFFT", 0.5), abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": g("FN_OFFEL", 0.45), "shoulder_flex": g("FN_OFFSF", -0.4)}), lane="L", after=f"{key}_lift"))   # FN_OFFSF < 0 pulls the elbow back under the closer table edge
        steps.append(Step("L_click", TipServo("L", click_wps(0), lambda c: S["l_pt"], POINT("L"),
                                              ko=lambda c: FH.keep_outs(c, "L", other_arm=False), until=clicked, name="L_click"),
                          lane="L", after="R_turn"))
        if STAGE in ("write", "close", "all"):
            steps += self.write_steps(ctx, key)
        return Plan(*extra, *steps)

    def write_steps(self, ctx, key):
        bb = ctx.blackboard
        out = []
        UPv = np.array([0.0, 0.0, 1.0])

        def face_pt(c, x, y, dz):
            o = c.scene.obj("note")
            Rn = np.asarray(o.R, float)
            return np.asarray(o.pos, float) + Rn @ np.array([x + g("FN_WXC", 0.025), y, 0.0005]) + dz * Rn[:, 2]

        def write_plan(c):
            X = IH.measure(c, "R", "pen")
            hq = bb[key]["q_hold"]
            pt_loc = X[1] + X[0] @ np.array([0.07, 0.0, 0.0])
            S["w_pt"] = pt_loc
            koR = FH.keep_outs(c, "R", table=False)
            a = FH.unit(X[3][:, 0])
            best = None
            xs0 = g("FN_WX0", -0.012)
            p0 = face_pt(c, xs0, g("FN_WY0", -0.002), 0.0)
            for dyaw in [float(v) for v in E("FN_WYAWS", "0").split(",")]:
                for th in [float(v) for v in E("FN_WTHS", "75").split(",")]:
                    Rp = FH.rot_about(UPv, math.radians(dyaw)) @ X[3]
                    a2 = FH.unit(Rp[:, 0])
                    Rp = FH.rot_about(np.cross(UPv, a2), math.radians(th)) @ Rp
                    Rw = Rp @ X[0].T
                    sol = FH.solve(c, "R", Pose(p0 - Rw @ pt_loc, Rw), hq, koR, restarts=True)
                    e = 1e3 * sol.pos_err_m
                    print(f"FNWRITE dyaw {dyaw} th {th} err {e:.1f} rot {np.degrees(getattr(sol, 'rot_err_rad', 0)):.1f}", flush=True)
                    if best is None or e < best[0] - 0.5:
                        best = (e, dyaw, th, Rw)
            c.kin.sync(c.obs["mj_qpos"])
            print(f"FNWRITE best {best[:3]}", flush=True)
            Rw = best[3]
            S["w_R"] = Rw
            for dz in (0.025, 0.0):
                sol = FH.solve(c, "R", Pose(face_pt(c, xs0, g("FN_WY0", -0.002), dz) - Rw @ pt_loc, Rw), hq, koR, seed=S.get("turn_q"), restarts=False)
                print(f"FNWRITE seeded dz {dz} err {1e3 * sol.pos_err_m:.1f}", flush=True)
            c.kin.sync(c.obs["mj_qpos"])
            D = g("FN_WDEPTH", 0.0006)
            xs = (g("FN_WX0", -0.012), -0.006, 0.006, -g("FN_WX0", -0.012))
            lines = [g("FN_WY0", -0.002) - 0.0065 * i for i in range(int(g("FN_WLINES", 4)))]
            tip_now = X[2] + X[3] @ np.array([0.07, 0.0, 0.0])
            # the first knot turned the pen upright at the hold place: R elbow 9-30 + wrist flex 54-64 for 1.8 s (joint_ranges);
            # FN_WV1 > 0: turn it on the way, at a via FN_WV1 m above the first writing spot (the hover knot's posture, higher)
            p_v1 = ((lambda cc, x=xs[0], y=lines[0]: face_pt(cc, x, y, g("FN_WV1", 0.0))) if g("FN_WV1", 0.0) > 0
                    else tip_now + np.array([-0.03, 0.0, -0.02]))
            wps = [{"p": p_v1, "R": Rw, "T": g("FN_WROT", 1.8), "servo": 0, "restart": False, "seed": S.get("turn_q")},
                   {"p": (lambda cc, x=xs[0], y=lines[0]: face_pt(cc, x, y, 0.025)), "R": Rw, "T": g("FN_WHT", 1.8), "servo": 1},
                   {"p": (lambda cc, x=xs[0], y=lines[0]: face_pt(cc, x, y, 0.004)), "R": Rw, "T": 0.6, "servo": 2},
                   {"p": (lambda cc, x=xs[0], y=lines[0]: face_pt(cc, x, y, -D)), "R": Rw, "T": 0.4, "servo": 0}]
            for i, y in enumerate(lines):
                seq = xs if i % 2 == 0 else xs[::-1]
                for j, x in enumerate(seq):
                    if i == 0 and j == 0:
                        continue
                    wps.append({"p": (lambda cc, x=x, y=y: face_pt(cc, x, y, -D)), "R": Rw, "T": g("FN_WT", 0.5), "servo": 0})
            if g("FN_REST", 1.0) > 0 and STAGE != "write":
                wps.append({"p": (lambda cc, y=lines[-1]: face_pt(cc, 0.0, y, -D)), "R": Rw, "T": 0.6, "servo": 0})
            else:
                wps.append({"p": (lambda cc, x=xs[-1], y=lines[-1]: face_pt(cc, x, y, 0.03)), "R": Rw, "T": 0.7, "servo": 0})
            return wps

        def wrote(c):
            if not S.get("written") and c.t > S.get("w_end", 1e9):
                S["written"] = True
            return False

        def done_w(sk, c):
            S["written"] = True

        rw = TipServo("R", write_plan, lambda c: S["w_pt"], lambda c: bb[key]["q_hold"],
                      ko=lambda c: FH.keep_outs(c, "R", table=False), effort=1.0, name="R_write", timeout_s=40.0)
        def sq2_done(sk, c):
            bb[key]["q_hold"] = dict(sk.q)
            print("FNSQ2", sk.reg.summary(), flush=True)

        if E("FN_SQ2"): out.append(Step("R_sq2", SQ.Squeeze("R", "pen", ("thumb", "index", "middle"), target_N=g("FN_N2", 9.0), on_done=sq2_done,
                                            drift_mm=15.0, drift_deg=40.0, name="R_sq2"), lane="R", after="R_hold"))
        out.append(Step("R_write", rw, lane="R", after="R_sq2" if E("FN_SQ2") else "R_hold"))
        if STAGE == "write":
            out.append(Step("R_hold2", FK.LazyHandTo("R", lambda c: bb[key]["q_hold"], T=0.2, efforts=EFF_R,
                                                     hold_until=lambda c: False), lane="R", after="R_write"))
        else:
            out.append(Step("R_back", FH.JointPath("R", lambda c: S.update(w_done=True) or ([dict(PPc(c, "R"), **bb[key]["q_hold"])] if g("FN_REST", 1.0) > 0 else [dict(S["turn_q"], **bb[key]["q_hold"])]), T=0.3 if g("FN_REST", 1.0) > 0 else 1.3, efforts=EFF_R, hold_s=0.1, name="R_back"),
                            lane="R", after="R_write"))

            def closed(c):
                ex = c.obs.get("extra", {})
                if float(ex.get("pen_open", 1)) < 0.5 and not S.get("close_done"):
                    S["close_done"] = True
                    S["t_close"] = c.t
                    c.mark(skill="fn", event="closed", t=c.t)
                return False

            def tight(c):
                q = dict(bb[key]["q_hold"])
                dq = g("FN_TIGHT", 0.0)
                for n in q:
                    if any(d in n for d in ("thumb", "index", "middle")) and ("flex" in n or "curl" in n) and "abd" not in n and "cmc_abd" not in n:
                        q[n] = q[n] + dq
                print("FNTIGHT", {k: round(v, 2) for k, v in q.items()}, flush=True)
                bb[key]["q_hold"] = q
                return q

            out.append(Step("R_tight", FK.LazyHandTo("R", tight, T=0.4, efforts=EFF_R, name="R_tight"), lane="R", after="R_back"))
            out.append(Step("R_hold3", FK.LazyHandTo("R", lambda c: bb[key]["q_hold"], T=0.2, efforts=EFF_R,
                                                     hold_until=lambda c: (S.get("close_done", False) and c.t > S["t_close"] + g("FN_CWAIT", 1.4)) or c.t > S.setdefault("t_h3", c.t) + g("FN_H3MAX", 7.0)),
                            lane="R", after="R_tight"))
            out.append(Step("L_click2", TipServo("L", lambda c: S["click_wps"](0)(c)[1:], lambda c: S["l_pt"], POINT("L"),
                                                 ko=lambda c: FH.keep_outs(c, "L", other_arm=False), until=closed, name="L_click2"),
                            lane="L", after="R_tight"))
            if g("FN_PEEL", 1.0) > 0:
                RAKE = g("FN_RAKE", 0.036)

                def l_rake(c):
                    pt, f_loc, n_loc = idx_geo(c, "L")
                    S["l_pt"] = pt
                    R0 = FH.frame(f_loc, _unit(np.array([0.7, 0.0, -1.0])), n_loc, np.array([0.0, -1.0, 0.0]))
                    S["lR0"] = R0
                    ff = obj_pt(c, "pad", -0.015, 0.038, 0.006)
                    return [{"p": ff + np.array([0.02, 0.02, 0.07]), "R": R0, "T": 1.0, "servo": 0, "restart": False},
                            {"p": ff + np.array([0, 0.012, 0.03]), "R": R0, "T": 0.6, "servo": 0},
                            {"p": ff + np.array([0, 0.007, 0.0]), "R": R0, "T": 0.5, "servo": 1},
                            {"p": ff + np.array([0, 0.007 - RAKE - 0.004, 0.0]), "R": R0, "T": 1.0, "servo": 0},
                            {"p": ff + np.array([0, 0.007 - RAKE - 0.004, 0.02]), "R": R0, "T": 0.4, "servo": 0}]

                def l_press(c):
                    R0 = S["lR0"]
                    dep, py, px = g("FN_LDEP", 0.010), g("FN_LPY", 0.032), g("FN_LPX", 0.020)
                    S["t_lpress"] = c.t
                    if g("FN_LPFIX", 1.0) > 0:   # world-fixed press targets (a pad-relative target chased the pad it pushed: 5 cm slide)
                        P0 = {z: obj_pt(c, "pad", px, py, z) for z in (0.024, 0.014) + tuple(0.012 - dep * k / 3 for k in range(1, 4))}
                        op = lambda z: (lambda cc: P0[z])
                    else:
                        op = lambda z: (lambda cc: obj_pt(cc, "pad", px, py, z))
                    w = [{"p": op(0.024), "R": R0, "T": 0.5, "servo": 2, "Tf": 0.25, "restart": False},
                         {"p": op(0.014), "R": R0, "T": 0.4, "servo": 1, "Tf": 0.25}]
                    for k in range(1, 4):
                        w.append({"p": op(0.012 - dep * k / 3), "R": R0, "T": 0.5, "servo": 0})
                    w.append(dict(w[-1], T=40.0))
                    return w

                lstf = g("FN_LSTF", 1.5)
                out.append(Step("L_rake", STS("L", l_rake, lambda c: S["l_pt"], POINT("L"), ko=lambda c: FH.keep_outs(c, "L", other_arm=False),
                                              name="L_rake", timeout_s=40.0, effort=1.0, stiff=lstf), lane="L", after="L_click2"))
                out.append(Step("L_press", STS("L", l_press, lambda c: S["l_pt"], POINT("L"),
                                               ko=lambda c: FH.keep_outs(c, "L", other_arm=False, finger_table_m=g("FN_LFT", -0.03)),
                                               until=lambda c: S.get("peel_end", False), name="L_press", timeout_s=40.0, effort=1.0, stiff=lstf),
                                lane="L", after="L_rake"))
                if g("FN_TAIL", 1.0) <= 0:
                    out.append(Step("L_home", JH.JointHome("L", T=1.6, retreat="up", scene=("pen", "pad", "note")), lane="L", after="L_press"))
            else:
                out.append(Step("L_home", JH.JointHome("L", T=1.6, retreat="up", scene=("pen", "pad")), lane="L", after="L_click2"))

            def down_knots(c):
                X = IH.measure(c, "R", "pen")
                hq = bb[key]["q_hold"]
                p0, R0 = S["pen0"]
                koR = FH.keep_outs(c, "R", finger_table_m=0.0)
                up = IH.wrist_for(X, X[2] + np.array([0, 0, g("FN_DUP", 0.06)]), X[3])
                mid = IH.wrist_for(X, 0.5 * (X[2] + p0) + np.array([0, 0, 0.08]), IH.slerp(X[3], R0, 0.5))
                ch = FH.chain(c, "R", [up, mid, IH.wrist_for(X, p0 + np.array([0, 0, 0.04]), R0), IH.wrist_for(X, p0 + np.array([0, 0, 0.002]), R0)], [hq] * 4, koR)
                print("FNDOWN errs", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
                return [x[0] for x in ch]

            def on_table(c):
                return any((("table" in x["a"] and x["b"].startswith("pen")) or ("table" in x["b"] and x["a"].startswith("pen"))) and float(x["force"]) > 0.05
                           for x in c.obs["contacts"])

            out.append(Step("R_down", FH.JointPath("R", down_knots, T=2.6, efforts=EFF_R, until=on_table, hold_s=0.1, name="R_down"), lane="R", after="R_hold3"))
            out.append(Step("R_open", FK.LazyHandTo("R", lambda c: {n: 0.0 for n in FH.hand_names(c.info, "R")}, T=0.5, name="R_open"), lane="R", after="R_down"))

            def up_knots(c):
                k = c.kin
                k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
                W = k.wrist("R"); W = Pose(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())
                k.sync(c.obs["mj_qpos"])
                ch = FH.chain(c, "R", [Pose(W.p + np.array([0, 0, 0.07]), W.R)], [PPc_hand(c)], FH.keep_outs(c, "R", finger_table_m=0.0))
                return [ch[0][0]]

            out.append(Step("R_up", FH.JointPath("R", up_knots, T=0.5, name="R_up"), lane="R", after="R_open"))
            if g("FN_PEEL", 1.0) > 0:
                hq = hook_hand("R")

                def r_hook(c):
                    tipend, ax = hook_geo(c, "R", hq)
                    rad = np.array([0.0, -1.0, 0.0])
                    hp = tipend - 0.006 * ax + 0.004 * rad
                    S["r_pt"] = hp
                    o = c.scene.obj("note")
                    pn, Rn = np.asarray(o.pos, float), np.asarray(o.R, float)
                    xl = g("FN_HX", 0.02)
                    tgt = pn + Rn @ np.array([xl, -0.038 + g("FN_HIN", 0.005), -0.0005 - g("FN_HDZ", 0.0012)])
                    a, b, r = (math.radians(g(k, d)) for k, d in (("FN_HYAW", 80), ("FN_HPIT", -20), ("FN_HROLL", 0)))
                    fw = _unit([-math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)])
                    sd = _unit(np.cross(fw, UP))
                    R0 = FH.frame(ax, fw, rad, _unit(math.cos(r) * UP + math.sin(r) * sd))
                    hinge = pn + Rn @ np.array([xl, 0.038, -0.0005])
                    S.update(hinge=hinge, rR0=R0, tgt=tgt, fw=fw)
                    w = [{"p": tgt + np.array([0.05, -0.10, 0.10]), "R": R0, "T": 1.3, "servo": 0},
                         ({"p": tgt - 0.030 * _unit([fw[0], fw[1], 0.0]) + np.array([0, 0, -g("FN_HSZ", 0.002)]), "R": R0, "T": 0.8, "servo": 1}
                          if g("FN_HSL", 1.0) > 0 else   # slide in level (just under the flap), not along a pitched-down fw (came down onto the note)
                          {"p": tgt - 0.030 * fw + np.array([0, 0, 0.004]), "R": R0, "T": 0.8, "servo": 1}),
                         {"p": tgt, "R": R0, "T": 0.5, "servo": 1}]
                    for deg in [float(v) for v in E("FN_HARC", "6,12,18,25,32,39,45").split(",")]:
                        th = math.radians(deg)
                        Rx = np.array([[1, 0, 0], [0, math.cos(th), math.sin(th)], [0, -math.sin(th), math.cos(th)]])
                        w.append({"p": hinge + Rx @ (tgt - hinge), "R": R0, "T": g("FN_HT", 0.5), "servo": 0})
                    w.append(dict(w[-1], T=g("FN_HHOLD", 1.0)))
                    return w

                def r_out(c):
                    k = c.kin
                    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
                    W = k.wrist("R"); p0 = np.asarray(W.p, float).copy(); R0 = np.asarray(W.R, float).copy()
                    k.sync(c.obs["mj_qpos"])
                    fw = S["fw"]
                    ch = FH.chain(c, "R", [Pose(p0 - 0.03 * fw + np.array([0, 0, -0.01]), R0), Pose(p0 - 0.08 * fw + np.array([0, -0.03, 0.0]), R0)],
                                  [hq] * 2, FH.keep_outs(c, "R", finger_table_m=0.0))
                    return [x[0] for x in ch]

                rko = lambda c: FH.keep_outs(c, "R", finger_table_m=0.0)
                out.append(Step("R_wait", FK.LazyHandTo("R", lambda c: hq, T=0.6, name="R_wait",
                                                        hold_until=lambda c: "t_lpress" in S and c.t > S["t_lpress"] + g("FN_RLAG", 0.3)), lane="R", after="R_up"))
                out.append(Step("R_hook", STS("R", r_hook, lambda c: S["r_pt"], hq, ko=rko, name="R_hook", timeout_s=20.0, stiff=g("FN_RSTF", 1.0)),
                                lane="R", after="R_wait"))
                if g("FN_TAIL", 1.0) > 0:      # hand-over + door tail (fntail.py)
                    out.append(Step("R_pflag", FK.LazyHandTo("R", lambda c: S.update(peel_end=True) or hq, T=0.2, name="R_pflag"), lane="R", after="R_hook"))
                    out.extend(TT.build_tail(ctx, S, after_L="L_press", after_R="R_pflag"))
                else:
                    out.append(Step("R_out", FH.JointPath("R", r_out, T=0.9, name="R_out"), lane="R", after="R_hook"))
                    out.append(Step("R_pflag", FK.LazyHandTo("R", lambda c: S.update(peel_end=True) or hq, T=0.2, name="R_pflag"), lane="R", after="R_out"))
                    out.append(Step("R_home", JH.JointHome("R", T=1.6, retreat=None, scene=("pen", "note", "pad")), lane="R", after="R_pflag"))
            else:
                out.append(Step("R_home", JH.JointHome("R", T=1.6, retreat=None, scene=("pen",)), lane="R", after="R_up"))

        def pad_wps(c):
            pt, f_loc, n_loc = idx_geo(c, "L")
            S["l_pt"] = pt
            R0 = FH.frame(f_loc, FH.unit(np.array([g("FN_PFX", 0.7), g("FN_PFY", 0.0), -1.0])), n_loc, np.array([0.0, -1.0, 0.0]))
            pad = c.scene.obj("pad")
            top = np.asarray(pad.pos, float) + np.asarray(pad.R, float) @ np.array([g("FN_PX", -0.030), g("FN_PY", 0.043), 0.012])
            koL = FH.keep_outs(c, "L", other_arm=False)
            for dz in (0.06, 0.03, -0.004):
                sol = FH.solve(c, "L", Pose(top + np.array([0, 0, dz]) - R0 @ pt, R0), POINT("L"), koL, restarts=True)
                print(f"FNPAD dz={dz} tgt={np.round(top, 3).tolist()} err_mm={1e3 * sol.pos_err_m:.1f}", flush=True)
            c.kin.sync(c.obs["mj_qpos"])
            return [{"p": top + np.array([0.03, -0.02, g("FN_PV", 0.11)]), "R": S.get("click_R0", R0), "T": 0.8, "servo": 0, "restart": False},
                    {"p": top + np.array([0, 0, 0.06]), "R": R0, "T": 0.7, "servo": 0},
                    {"p": top + np.array([0, 0, 0.03]), "R": R0, "T": 0.6, "servo": 1},
                    {"p": top + np.array([0, 0, 0.002]), "R": R0, "T": 0.5, "servo": 1},
                    {"p": top + np.array([0, 0, -g("FN_PDEP", 0.002)]), "R": R0, "T": 0.5, "servo": 0},
                    {"p": top + np.array([0, 0, -g("FN_PDEP", 0.002)]), "R": R0, "T": g("FN_PHOLD", 20.0), "servo": 0}]

        S["pad_wps"] = pad_wps
        out.append(Step("L_pad", TipServo("L", pad_wps, lambda c: S["l_pt"], POINT("L"),
                                          ko=lambda c: FH.keep_outs(c, "L", other_arm=False), name="L_pad",
                                          until=lambda c: S.get("w_done", False), timeout_s=40.0),
                        lane="L", after="L_click"))
        return out
