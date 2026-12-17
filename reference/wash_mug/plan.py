"""wash_mug DEV plan (stage template): v14 (wait poses low on the right with head keep-outs; wand set back on the caddy axis with a sensed re-insert; lever-down way point over the basin; scout exits sideways) / v13 (bent-elbow wait poses) / v12 (rinse ON, WM_RINSE spot past the outlet) / v11 (rim-first set-down M_INV 160 + palm-normal clear, early L hover) / v10 (counter scrub, rinse, turn over the basin) / v9 (mug on the counter, no basin pick; R skips the scrub if an L step fails). Wraps the plan_v7 chain; the wand pick (reach / in / lift)
is re-planned with armplan from the MEASURED tilted handle, so tools/gate.py checks its whole motion.

    python reference/run_ref.py wash_mug reference/wash_mug/plan.py <out>
    python tools/gate.py reference/wash_mug/plan.py --task wash_mug

Diagnosis that drove it (measured in a dev run): the old reach knots missed by 10-18 mm, the ring fingertip met the handle
during the reach (6.7 s, 9.5 N), tipped the wand 30 -> 37 deg and the foam head jammed in the slanted cup (caddy-on-head
42-155 N); the lift then pulled against a wedged wand (tip z +6 mm).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

for _k, _v in {   # pinned defaults (from the dev runs); env still overrides for dev
        "WM_STAGES": "on,wand,wet,scrub,cap,off,home,mug2", "WM_EARLY": "1", "WM_STAND": "1",
        "WM_SQ_CSS": "((0.12, 0.13), (0.07, 0.08), (0.03, 0.03), (0.0, 0.0))", "WM_SQ_RET": "(0.03, 0.08)",
        "WM_SQ_NXY": "(0.025, 0.0)", "WM_SQ_NZ": "0.01", "WM_SQ_INV": "130",
        "WM_WD": "{'hold': 3.0, 'lean': 22.0, 'paz': (-45.0,), 'lev_azs': (60.0, 30.0, 0.0, -30.0, -60.0, -90.0, -120.0), 'lev_pits': (45.0, 55.0, 62.0), 'lev_p': (0.085, 0.265, 0.80), 'lev_el': 35.0}",   # wet pose with elbow >= 35 deg (was az 60 / pitch 65: elbow < 10 at the stream); right / front azimuths only (az 150-180 put the forearm under the spout), pitch <= 62 (pitch 80 put the fist over the head: no water on it); head 15 mm nearer, inside the 40 mm stream radius
        "WM_M_LHOV": "{'p': (-0.22, -0.039, 0.88), 't0': 43.5, 'T': 1.8}",   # t0 999 -> 43.5 (the L hand left the lap only after the wand re-pick: L hand-thigh 61.8 N, 0.26 s > 50 N while the trunk leaned; now 41 N peak, 0 s)   # v11: same offset from the mug as before (-0.15, -0.085) at the new spot (-0.07, 0.046)
        "WM_UP_TRAMP": "{'T': 3.0, 'q': {'Spine1_flex': 28.0, 'Spine1_lat': -0.6, 'Spine1_rot': 0.6, 'Spine2_flex': 8.2, 'Spine2_lat': -0.5, 'Spine2_rot': 3.2, 'Chest_flex': 2.5, 'Chest_lat': 0.0, 'Chest_rot': 9.1}}",
        "WM_UP_RKW": "{'T': 2.8}",
        "WM_SQ_PHIS": "(-120,)",   # pinned (a dev run flipped to -90 on a near tie: nozzle 63 mm off the head, E4 lost; -120: E4)
        "WM_M_DPHIS": "(90,)",     # probe over 12 azimuths: 90 = turn knots 14.9 / 9.4 / 15.5 mm (115: 95 / 49 / 1.5; others >= 51)   # lever-reach trunk 86.8 -> 42.5 deg/s (T 1.75 -> 3.0, reach T 2.8), E2 3.47 -> 4.38 s
        "WM_SCC": "{'dz': 0.003, 'tr': (0.0, 0.0, 0.0), 'rinse': True}",   # v12 (X5 gated on E6): the rinse leg ON (L_rinse: carry under the stream, hold, turn over the basin)   # v11: the mug in front of the basin: no extra scrub lean (wand reach 2-4 mm on the wand chain's trunk); one trunk kept
        "WM_SD": "{'tilts': ((15.0, -45.0),), 'rolls': (120,), 'out_up': 0.02, 'out_dx': (0.0, 0.0, 0.0), 'out_roll': True, 'tip': 0.012, 'zs': (0.0, 0.010)}",   # tip 8 -> 12 mm over the mug base (the 8 mm target = the mug's floor: 44 N into a supported mug); heights 12 / 22 mm put the head's vertex rings within 3 mm of every patch row
        "WM_M_INV": "160",   # WM_SD tilts / rolls pinned to a dev run's scrub choice (15, -45, 120): M6 full there; the ready pose start flipped the near-tie ((10, -45, 90): 1 stroke; (15, -90, 120): 6)
          # was 170 (forearm pronation 73 and shoulder rotation 64 at their stops: drop knot 32 mm off, refused, mug released ~4 cm up); 160: drop knot 9-10 mm, rim-first touch 6 N, released on the tray, tips flat (peak 6 N; 155 also works)
        "WM_M_CLEAR": "{'d': 0.07, 'up': 0.01, 'T': 0.7}",   # open hand backs 7 cm along the palm normal before L_home (JointHome's retreat re-gripped the mug)
        "WM_CAP_BACK": "(0.03, -0.25, 0.10)",   # the lever-down reach's way point over the basin (was (0.03, -0.365, 0.09): from there R_dn_reach's joint spline swept the R hand past the face, 10-12 mm, in every earlier run; now: hand >= 70 mm from the head)
        "WM_RINSE": "{'p': (0.083, 0.298, 0.80), 'T': 2.4, 'hold': 2.4}", "WM_M_TURN": "(60, 135)"}.items():   # 20-deg entry tilts dropped (20: 4 % inside vs 44 % at 15); rinse spot 18 mm off the outlet axis (was 38 of the 40 mm E6 radius); the turn's 2/3 knot at 135 deg over the basin (E6 > 120)   # tilts <= 20 deg only (25: the 45 x 70 mm head no longer fits the 70 mm bore, it rode on the rim / the L hand)   # WM_RINSE target ~18 / 23 mm past the outlet: the held mug lags it by (-18, -23) mm (47 mm off the axis: 0 s in the 40 mm stream; (0.075, 0.29): 1.87 s; now 3.58 s, E6)
    os.environ.setdefault(_k, _v)

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import plan_v7 as PV  # noqa: E402
import wand as WN  # noqa: E402
from _lib import armplan as AP  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import stageplan as SP  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

TASK = "wash_mug"
R = "R"
WAND = ("sponge", "sponge_head")
PK = dict(eval(os.environ.get("S11_PK", "{}")) or {})
PK = {"pre": 0.06, "short": 0.004, "T_reach": None, "T_in": 1.0, "lift": 0.10, "T_lift": 1.5, "margin": 0.008, "trunk": {"Spine1_flex": 14.5, "Spine1_rot": 2.0, "Spine2_flex": 5.5, "Spine2_rot": 2.1, "Chest_flex": 3.8,
                 "Chest_rot": 2.3}, "via": (0.22, 0.02, 0.95), "via_s": 1.0, "mup": 0.003, **PK}   # trunk: armplan's search for the grasp from the official start, pinned
STW: dict = {}
DIG = ("thumb", "index", "middle", "ring", "little")


def _wand(ctx):
    o = ctx.scene.obj("sponge")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def _grasp(ctx):
    """Wrist pose of the ToolFist grasp on the wand as it is NOW (measured pose), + the approach-out direction."""
    p, Rw = _wand(ctx)
    tf, X = STW["tf"], STW["X"]
    Gn = tf.wrist_for(X, p, Rw)
    along = FH.unit(WN.WD["app"][0] * tf.F + WN.WD["app"][1] * tf.P)
    out = -(np.asarray(Gn.R) @ along)
    return Gn, out


def reach_goals(ctx):
    Gn, out = _grasp(ctx)
    return [Pose(np.asarray(Gn.p) + out * PK["pre"], Gn.R)]


def reach_plan(ctx):
    """Reach to the pre-pose on the trunk lean the GRASP needs (armplan trunk search on the grasp goal, natural IK)."""
    Gn, out = _grasp(ctx)
    mg = {"fing": PK.get("mfing", 0.005), "hand": PK["margin"], "up": PK["mup"]}
    tr = PK["trunk"]
    if isinstance(tr, dict):
        tr = {k: math.radians(v) for k, v in tr.items()}
    elif tr == "search":
        r0 = AP.plan_path(ctx, R, [Pose(np.asarray(Gn.p) + out * PK["short"], Gn.R)], hand_q=STW["q_pre"], allow=WAND,
                          trunk="search", posture="adl", goals_only=True, trunk_limit=PK.get("tlim"))
        q = r0.goals_q[-1] if r0.goals_q else r0.knots[-1]
        tr = {k: float(v) for k, v in q.items() if not k.startswith(("R_", "L_"))}
        print("S11 REACH trunk for the grasp", {k: round(math.degrees(v), 1) for k, v in tr.items()}, "grasp err",
              [round(g.get("err_mm", -1), 1) for g in r0.report.get("goals", [])], flush=True)
    goals = reach_goals(ctx)
    if PK.get("via") is not None:
        k = ctx.kin; k.sync(ctx.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(R)
        print("S11 REACH from wrist", np.round(np.asarray(W.p), 3), "pre", np.round(np.asarray(goals[0].p), 3), flush=True)
        goals = [Pose(np.asarray(PK["via"], float), WN.IH.slerp(np.asarray(W.R), np.asarray(Gn.R), PK.get("via_s", 0.6)))] + goals
    res = AP.plan_path(ctx, R, goals, hand_q=STW["q_pre"], margin=mg, trunk=tr, posture="adl", T=PK["T_reach"])
    print(AP.table(res.report), flush=True)
    return res


def in_goals(ctx):
    Gn, out = _grasp(ctx)
    WN.ST.update(Gn=Gn, e=np.zeros(3))
    return [Pose(np.asarray(Gn.p) + out * PK["short"], Gn.R)]


def hand_now(ctx):
    t, ix = ctx.cmd.targets, ctx.cmd.index
    return {k: float(t[i]) for k, i in ix.items() if k.startswith("R_") and any(f"_{d}_" in k for d in DIG)}


def lift_plan(ctx):
    """Lift the held wand along its MEASURED axis from the measured wrist (not the start axis)."""
    p, Rw = _wand(ctx)
    a = Rw[:, 2]
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(R)
    Wp, WR = np.asarray(W.p, float), np.asarray(W.R, float)
    hq = hand_now(ctx)
    goals = [Pose(Wp + a * 0.5 * PK["lift"], WR), Pose(Wp + a * PK["lift"], WR)]
    res = AP.plan_path(ctx, R, goals, hand_q=hq, allow=WAND, trunk="fixed", posture="adl", T=PK["T_lift"], margin={"up": 0.002, "fing": 0.002}, rrt=False, arc=False)
    print("S11 LIFT axis", np.round(a, 3), "tilt", round(math.degrees(math.acos(min(1.0, a[2]))), 1), "ok", res.ok, flush=True)
    print(AP.table(res.report), flush=True)
    WN.ST.update(Gn=Pose(Wp - a * 0.0, WR), e=np.zeros(3), q_lift={**res.knots[-1], **hq}, q_sq=hq)
    WN.ST["R0"] = Rw   # _AX() = this measured axis for the level / set-back
    return res


def wand_ok(ctx):
    p, Rw = _wand(ctx)
    tilt = math.degrees(math.acos(min(1.0, Rw[2, 2])))
    return (tilt < 33.0 and p[2] < 0.765, f"wand tilt {tilt:.1f} tip z {p[2]:.3f}")


def lifted(ctx):
    p, Rw = _wand(ctx)
    return (p[2] > 0.80, f"tip z {p[2]:.3f}")


# ---- bent-elbow READY poses for the wand holds (avoid R_schold straight arm, R_h3 supination) ----
RDY = {"dx": (0.06, 0.11, 0.16), "dy": (-0.03, 0.03), "z": (0.95,), "tilts": ((0.0, 0.0), (15.0, -90.0), (15.0, 0.0), (15.0, 90.0), (15.0, 180.0)),
       "rolls": tuple(range(0, 360, 45)), "T": 2.0, "Tj": 1.0, "emax": 12.0, "we": 0.3, "el": (55.0, 115.0), "pron": (-35.0, 55.0), "wf": 35.0, "wd": (-15.0, 25.0), "on": True,
       # (the z 0.95 wait held the wet wand at the eye, 14-18 mm from the face, thumb strike 12 N): an absolute box low on
       # the right, the tip over the counter / basin front edge (x right of the body midline, clear of the L rinse path), and a head keep-out:
       # hand / wand >= hgap from the Head + Neck geoms at the goal (hard), soft cost below hsoft, and >= pgap along the transport
       "box": {"x": (0.14, 0.19, 0.24), "y": (0.03, 0.10), "z": (0.80, 0.85)}, "hgap": 0.12, "hsoft": 0.20, "wh": 0.5, "pgap": 0.10,
       "jp": ("R_ready2",)}   # R_ready2 = joint-blend knots on the straight tool line (ready_jknots), not the slerp ToolServo (supination -80.7 for 2.6 s)
RDY.update(eval(os.environ.get("S11_RDY", "{}")))


def _jdeg(q, n):
    return math.degrees(float(q.get(n, 0.0)))


def ready_cost(q):
    """Comfort cost of an R arm posture (deg hinges): elbow inside RDY el, forearm inside pron, wrist flex / dev small."""
    el, pr, wf, wd = (_jdeg(q, "R_elbow_flex"), _jdeg(q, "R_forearm_pron"), _jdeg(q, "R_wrist_flex"), _jdeg(q, "R_wrist_dev"))
    h = lambda x: max(0.0, x)   # noqa: E731
    return (h(RDY["el"][0] - el) + h(el - RDY["el"][1]) + h(RDY["pron"][0] - pr) + h(pr - RDY["pron"][1])
            + h(abs(wf) - RDY["wf"]) + h(RDY["wd"][0] - wd) + h(wd - RDY["wd"][1]) + 0.05 * (abs(wf) + abs(wd)), (el, pr, wf, wd))


def ready_poses(tag, base="mug"):
    """Tool-frame target for a bent-elbow wait: the wand tip beside / above the mug's start spot (right of it), wand axis
    near vertical; the (position, tilt, roll) with the lowest comfort cost among IK solutions within 3 mm."""
    def f(c):
        from _lib import inhand as IH
        o = c.scene.obj("mug")
        pm = np.asarray(o.pos, float)
        Xm = IH.measure(c, R, "sponge")[:2]
        pt, Rt = WN._frame(c)
        best = None
        bx = RDY.get("box")
        tips = ([np.array([x, y, z]) for x in bx["x"] for y in bx["y"] for z in bx["z"]] if bx else
                [np.array([pm[0] + dx, pm[1] + dy, z]) for dx in RDY["dx"] for dy in RDY["dy"] for z in RDY["z"]])
        cands = []
        for tip in tips:
                if True:
                    for tilt, az in RDY["tilts"]:
                        t_, a_ = math.radians(tilt), math.radians(az)
                        ax = FH.unit(np.array([0.0, 0.0, math.cos(t_)]) + math.sin(t_) * np.array([math.cos(a_), math.sin(a_), 0.0]))
                        for roll in RDY["rolls"]:
                            Rw = WN.axis_R(ax, roll)
                            e, q = WN.ST["mg"](c, R, WN.IH.wrist_for(Xm, tip, Rw), WN.ST["q_sq"], WN.ST["tq"], seed=None)
                            if e > RDY["emax"]:
                                continue
                            cost, j = ready_cost(q)
                            cost += RDY["we"] * e
                            g = head_gap(c, q, tip, Rw) if RDY.get("hgap") else (9.0, 9.0)
                            if min(g) < RDY.get("hgap", 0.0):
                                continue
                            cost += RDY.get("wh", 0.0) * 100.0 * max(0.0, RDY.get("hsoft", 0.0) - min(g))
                            cands.append((cost, j, tip, Rw, (round(float(tip[0]), 3), round(float(tip[1]), 3), round(float(tip[2]), 3), tilt, az, roll), e, q, g))
        cands.sort(key=lambda x: x[0])
        best = None
        g0 = min(head_gap(c, {n: float(c.cmd.targets[i]) for n, i in c.cmd.index.items() if n.startswith("R_")}, pt, Rt)) if RDY.get("pgap") else 9.0
        for cd in cands[:12]:                                                  # the transport (straight tool path) must also keep off the head: never nearer
            pg = path_gap(c, pt, Rt, cd[2], cd[3]) if RDY.get("pgap") else 9.0  # than pgap, or than where it starts (the scrub exit) less 5 mm, and >= 40 mm
            if pg >= max(0.04, min(RDY.get("pgap", 0.0), g0 - 0.005)):
                best = cd
                break
            print("S11el READY", tag, "transport too near the head", round(pg * 1e3), "mm (start", round(g0 * 1e3), "mm): next", cd[4], flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        if best is None:
            print("S11eb READY", tag, "no candidate (IK within", RDY["emax"], "mm, head keep-outs):", len(cands), "IK ok: stay", flush=True)
            return [(pt, Rt, False)]
        print("S11eb READY", tag, "cost", round(best[0], 1), "el/pron/wf/wd", [round(x, 1) for x in best[1]], "pick", best[4], "err", round(best[5], 1),
              "head gap hand / wand mm", [round(x * 1e3) for x in best[7]], "of", len(cands), flush=True)
        c.mark(skill="ready", event="pick", tag=tag, cost=round(best[0], 2), joints=[round(x, 1) for x in best[1]], head_gap_mm=[round(x * 1e3) for x in best[7]])
        RQ[tag] = {**{n: v for n, v in best[6].items() if n.startswith("R_")}, **WN.ST["q_sq"]}   # the planned (comfortable) posture: R_<tag>j settles into it
        return [(best[2] + np.array([0.0, 0.0, 0.03]), best[3], False), (best[2], best[3], False)]   # Cartesian transport (straight tool path: a joint-space sweep knocked the mug 3.5 cm)
    return f


RQ: dict = {}

_HG: dict = {}


def head_gap(c, q, tip, Rw):
    """Min surface gap (m) from the R hand geoms and from the held wand (placed at tip / Rw) to the Head + Neck geoms, for the
    arm / trunk posture q (fingers as commanded), on the private model (mj_geomDistance)."""
    import mujoco
    k = c.kin; m, d = k.m, k.d
    if not _HG:
        bn = lambda g: m.body(m.geom_bodyid[g]).name   # noqa: E731
        _HG.update(head=[g for g in range(m.ngeom) if bn(g) in ("Head", "Neck1", "Neck2", "Neck")],
                   hand=[g for g in range(m.ngeom) if bn(g).startswith("RightHand")],
                   wand=[g for g in range(m.ngeom) if bn(g).startswith("sponge")],
                   ja=int(m.jnt_qposadr[m.joint("sponge_free").id]), ft=np.zeros(6))
    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(q)
    qq = np.zeros(4); mujoco.mju_mat2Quat(qq, np.asarray(Rw, float).reshape(-1))
    ja = _HG["ja"]; d.qpos[ja:ja + 3] = tip; d.qpos[ja + 3:ja + 7] = qq
    k._fk()
    out = []
    for grp in ("hand", "wand"):
        out.append(min(mujoco.mj_geomDistance(m, d, g1, g2, 0.4, _HG["ft"]) for g1 in _HG[grp] for g2 in _HG["head"]))
    k.sync(c.obs["mj_qpos"])
    return tuple(out)


def path_gap(c, p0, R0, tip, Rw, n=4):
    """Min head gap along the ready transport (straight tool path p0 -> tip + 3 cm up -> tip), IK per sample."""
    g, seed = 9.0, None
    Xm = WN.IH.measure(c, R, "sponge")[:2]
    up = tip + np.array([0.0, 0.0, 0.03])
    for i in range(1, n + 1):
        s_ = i / n
        P = p0 + (up - p0) * s_
        Rs = WN.IH.slerp(np.asarray(R0, float), np.asarray(Rw, float), s_)
        e, q = WN.ST["mg"](c, R, WN.IH.wrist_for(Xm, P, Rs), WN.ST["q_sq"], WN.ST["tq"], seed=seed)
        seed = q
        g = min(g, min(head_gap(c, q, P, Rs)))
    return g



def ready_knot(tag):
    def f(c):
        if tag not in RQ:
            from hoigenbench.skills.reach import commanded
            return [commanded(c, [n for n in c.kin.actuator_names if n.startswith("R_")])]
        return [RQ[tag]]
    return f


def ready_settle(name, after):
    from hoigenbench.skills.executor import Step
    return Step(name + "j", FH.JointPath(R, ready_knot(name), RDY["Tj"], efforts={f"R_{f}": 1.0 for f in FH.FINGERS}, stiff={"R_arm": 1.0},
                                         claims=("R_arm", "R_hand"), name="wreadyj", hold_s=0.1), lane=R, after=name, overlap_s=0.0)


def ready_jknots(tag):
    """(The Cartesian ToolServo transport slerps the tool orientation along a straight tool line; its per-step IK ran the
    forearm to -80.7 deg supination for 2.6 s, -62.8 in another run): knots on the straight tool line whose ORIENTATION is the one the joint-space
    interpolation start -> goal posture gives (FK at the blend), IK seeded with that blend, then the goal posture: the joints progress
    monotonically (natural), the tool still travels roughly straight (clear of the mug L carries)."""
    def f(c):
        from hoigenbench.skills.reach import commanded
        names = [n for n in c.kin.actuator_names if n.startswith("R_")]
        q0 = commanded(c, names)
        poses = ready_poses(tag)(c)
        if tag not in RQ:
            return [q0]
        qg = RQ[tag]
        Xm = WN.IH.measure(c, R, "sponge")[:2]
        pt, _ = WN._frame(c)
        up = np.asarray(poses[0][0], float)                                        # goal tip + 3 cm
        k = c.kin
        arm = [n for n in qg if n in q0 and not any(f_ in n for f_ in ("thumb", "index", "middle", "ring", "pinky", "little"))]
        Q, sd = [], None
        for s_ in RDY.get("jp_s", (0.35, 0.7)):
            ql = {n: q0[n] + s_ * (qg[n] - q0[n]) for n in arm}
            k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(ql); k._fk()
            W = k.wrist(R); Rt = np.asarray(W.R, float) @ Xm[0]                    # the tool orientation at the joint blend
            k.sync(c.obs["mj_qpos"])
            P = pt + (up - pt) * s_
            e, q = WN.ST["mg"](c, R, WN.IH.wrist_for(Xm, P, Rt), WN.ST["q_sq"], WN.ST["tq"], seed=ql)
            g = head_gap(c, q, P, Rt)
            print("S11er READYJ", tag, "s", s_, "err", round(e, 1), "pron", round(_jdeg(q, "R_forearm_pron"), 1), "blend pron", round(_jdeg(ql, "R_forearm_pron"), 1),
                  "elbow", round(_jdeg(q, "R_elbow_flex"), 1), "head gap mm", [round(x * 1e3) for x in g], flush=True)
            Q.append({**{n: v for n, v in q.items() if n.startswith("R_")}, **WN.ST["q_sq"]})
        print("S11er READYJ", tag, "start pron", round(_jdeg(q0, "R_forearm_pron"), 1), "goal pron", round(_jdeg(qg, "R_forearm_pron"), 1), flush=True)
        return Q + [qg]
    return f


def ready_step(name, after):
    from _lib import toolservo as TS
    from hoigenbench.skills.executor import Step
    if name in RDY.get("jp", ()):
        return Step(name, FH.JointPath(R, ready_jknots(name), RDY["T"], efforts={f"R_{f}": 1.0 for f in FH.FINGERS}, stiff={"R_arm": 1.0},
                                       claims=("R_arm", "R_hand"), name="wreadyjp", hold_s=0.1), lane=R, after=after, overlap_s=0.0)
    return Step(name, TS.ToolServo(R, ready_poses(name), RDY["T"], WN._frame, WN._solve(), dt=0.2, alpha=0.3, stiff={"R_arm": 1.0}, name="wready",
                                   claims=("R_arm", "R_hand"), log=WN._slog(name), max_corr=(0.03, 0.2)), lane=R, after=after, overlap_s=0.0)


def insert_ready(rest):
    """R_ready after V_lift (R_schold then holds it), R_ready2 after R_scout (R_h3 holds it)."""
    if not RDY["on"]:
        return rest
    names = [s_.name for s_ in rest]
    out = []
    for s_ in rest:
        if s_.name == "R_schold" and "V_lift" in names:
            out += [ready_step("R_ready", s_.after), ready_settle("R_ready", None)]; s_.after = "R_readyj"
        if s_.name == "R_h3" and "R_scout" in names:
            st2, st3 = ready_step("R_ready2", s_.after), ready_settle("R_ready2", None)
            st2.skill = PV.SkipIf(st2.skill, PV.l_failed, "L chain failed"); st3.skill = PV.SkipIf(st3.skill, PV.l_failed, "L chain failed")
            out += [st2, st3]; s_.after = "R_ready2j"
        out.append(s_)
    print("S11eb chain R:", [s_.name for s_ in out if s_.lane == R][-14:], flush=True)
    return out


def stages(info, ctx):
    ctx.kin.solve_defaults["rhythm"] = True
    ctx.kin.sync(ctx.obs["mj_qpos"])
    ws, _ = WN.steps(ctx, None, vars(PV), pre="W")   # the W pick's ToolFist geometry (grasp X, open / fist shapes) + its close / squeeze / level steps
    by = {s_.name: s_ for s_ in ws}
    STW.update({k: WN.ST[k] for k in ("tf", "X", "q_pre", "q_sq", "Gp_R", "p0", "R0")})
    try:
        full = PV.Policy.build(None, info, ctx)
    except AttributeError as ex:                    # tools/gate.py --from-run: LoggedCtx has no hands; gate the pick only
        print("S11 rest of the chain not built:", ex, flush=True)
        full = Plan()
    names = [s_.name for s_ in full.steps]
    full_by = {s_.name: s_ for s_ in full.steps}
    pre = [full_by[n] for n in names[:names.index("W_reach")] if n.startswith("R_")] if "W_reach" in names else []
    rest = [full_by[n] for n in names if n not in {s_.name for s_ in pre} and not n.startswith("W_")]
    rest = insert_ready(rest)
    q_pre = STW["q_pre"]
    eff = {f"R_{f}": 1.0 for f in FH.FINGERS}
    cl = ("R_arm", "R_hand", "trunk")
    pick = [SP.Move("W_reach", R, plan=reach_plan, hand_q=q_pre, T=PK["T_reach"],
                    step_kw={"efforts": eff, "claims": cl}, after="R_lift" if pre else SP.FIRST),
            SP.Move("W_in", R, goals=in_goals, hand_q=q_pre, allow=WAND, T=PK["T_in"], step_kw={"efforts": eff, "claims": cl}),
            SP.Raw(by["W_close"]), SP.Raw(by["W_sq"]),
            SP.Move("W_lift", R, plan=lift_plan, T=PK["T_lift"], margins={"sponge_handle": -0.01, "sponge_neck": -0.01}, step_kw={"efforts": eff, "claims": cl, "hold_s": 0.3}, after="W_sq")]
    return [st for st in [SP.Stage("on", [SP.Raw(s) for s in pre], events=("E1", "E2")),
            SP.Stage("pick", pick, entry=wand_ok, exit=lifted, choices={"paz": WN.WD["paz"], "pre": PK["pre"]}),
            SP.Stage("rest", [SP.Raw(by["W_level"])] + [SP.Raw(s) for s in rest], physics=True)] if st.items]


class Policy(PV.Policy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))
