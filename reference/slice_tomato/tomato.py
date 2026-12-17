"""(12-07: imported by plan.py for its tomato_steps; cut_xy default [-0.08, 0.26].) slice_tomato reference DRAFT (2026-11-24).
Dev knobs: env ST (JSON)."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import claw as CL  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import posescore as PS  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home  # noqa: E402

D = {"probe": 0, "cut_xy": [-0.08, 0.26], "bx": 0.08, "theta": 100.0, "stage": "all", "k_st": -0.07, "k_T": [2.2, 0.6, 1.2],
     "t_kw": {}}
SP = {**D, **json.loads(os.environ.get("ST", "{}"))}
HR, HX = 0.011, -0.07                     # knife handle: capsule radius, centre x (knife frame; axis at y 0, z 0.011)


def knife_R(theta_deg, pitch_deg=0.0):
    """Knife frame in the cutting pose: +x (tip) at azimuth theta, the edge (-y) down, pitched tip-down by pitch."""
    t = math.radians(theta_deg)
    x = np.array([math.cos(t), math.sin(t), 0.0])
    R = np.stack([x, np.array([0.0, 0.0, 1.0]), np.cross(x, [0.0, 0.0, 1.0])], 1)
    return FH.rot_about(R[:, 2], -math.radians(pitch_deg)) @ R


def handle_claw(ctx, side):
    return CL.ClawShape.of(ctx, side, (HR, 0.09, HR), dz=-0.004, palm_gap=0.003, h_c=HR, psi_lim=(15.0, 35.0), palm_max=0.008)


def pick_pose(ctx, shp, w, station, sign):
    """Wrist pose of the claw on the handle as the knife lies: u (thumb -> fingers) = sign * the knife's +y (spine side)."""
    o = ctx.scene.obj("knife")
    R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    c = p + R @ np.array([station, 0.0, HR])
    u = sign * R[:, 1]
    u[2] = 0.0
    return PP._wrist_pose(shp, w, c, u / np.linalg.norm(u), np.array([0.0, 0.0, -1.0]))


def probe(ctx, info):
    zt = float(info["constants"]["table"]["z_top"])
    shp = handle_claw(ctx, "R")
    w = float(shp.w_real[-1])
    hq = shp.q(w)
    ko = FH.keep_outs(ctx, "R", table=False)
    o = ctx.scene.obj("knife")
    Rk, pk = np.asarray(o.R, float), np.asarray(o.pos, float)
    print("PROBE knife pos", np.round(pk, 3), "x", np.round(Rk[:, 0], 2), "y", np.round(Rk[:, 1], 2), flush=True)
    for sign, tag in ((1.0, "fingers on the spine side"), (-1.0, "fingers on the edge side (cutting grip)")):
        for st in (-0.06, -0.08):
            G = pick_pose(ctx, shp, w, st, sign)
            for tr in (False, True):
                sol = FH.solve(ctx, "R", G, hq, ko, restarts=True, trunk=tr)
                print("PROBE pick", tag, "station", st, "trunk", int(tr), PS.row("", PS.score(ctx, "R", sol))[:200], flush=True)
            Rw, pw = np.asarray(G.R, float), np.asarray(G.p, float)
            Xr, Xp = Rw.T @ Rk, Rw.T @ (pk - pw)
            if st != -0.06:
                continue
            for th in SP.get("thetas", (30, 60, 90, 120, 150)):
                for pit in SP.get("pitches", (0, 15)):
                    R = knife_R(th, pit)
                    row = []
                    for dz in (0.056, 0.0):                  # edge at the tomato's top / on the board
                        cxy = np.asarray(SP["cut_xy"], float)
                        pe = np.array([cxy[0], cxy[1], zt + 0.015 + dz])           # edge point over the tomato's centre
                        po = pe - R @ np.array([float(SP["bx"]), -0.0325, HR])
                        Rw2 = R @ Xr.T
                        P = Pose(po - Rw2 @ Xp, Rw2)
                        sol = FH.solve(ctx, "R", P, hq, ko, restarts=True, trunk=True)
                        r = PS.score(ctx, "R", sol)
                        row.append(f"{r.get('err_mm', -1):.0f}")
                    print("PROBE cut", tag[:22], "theta", th, "pitch", pit, "err top/board mm", row, "|", PS.row("", r)[:170], flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return Plan(Step("idle", Home("R", T=0.2), lane="R"))


def tomato_steps(ctx, info):
    """L: claw from above, carry to the board turned so the lattice axis (tomato x) is the blade's normal."""
    zt = float(info["constants"]["table"]["z_top"])
    yaw = float(SP["theta"]) - 90.0
    goal = lambda c: Pose(np.array([SP["cut_xy"][0], SP["cut_xy"][1], zt + 0.015]), PP.rz(yaw))
    kw = {"trunk": True, "apex": 0.07, "effort": 1.0, "grip_load": 8.0, "keep_out_kw": {"containers": "free", "exclude": ("board",)}, **SP["t_kw"]}
    if SP.get("t_mode", "pinch") == "pinch":
        pk = SP.get("t_pinch", {"depth": 0.034, "across": ["y"]})
        def _grasps(c):
            gs = PP.top_pinches(c, "tomato", depth=pk["depth"], across=tuple(pk["across"]), tilts=tuple(pk.get("tilts", (0.0, 20.0, -20.0))))
            if pk.get("u_az") is not None:      # pinch axis fixed in the WORLD (round fruit, any start yaw): the L pick stays as tuned
                u = np.array([math.cos(math.radians(pk["u_az"])), math.sin(math.radians(pk["u_az"])), 0.0])
                for g_, t_ in zip(gs, [t for _ in pk["across"] for t in pk.get("tilts", (0.0, 20.0, -20.0))]):
                    g_["u"] = u.copy()
                    g_["a"] = FH.rot_about(u, math.radians(t_)) @ np.array([0.0, 0.0, -1.0])
            return gs
        sk = PP.PinchPickPlace("L", "tomato", _grasps, goal,
                               shape=(lambda c: PP.PinchShape.of(c, "L", level=True)) if pk.get("level", 1) else None, **kw)
    else:
        sk = CL.ClawPickPlace("L", "tomato", lambda c: CL.top_claw(c, "tomato", "L"), goal, **kw)
    if SP.get("hold", 0):          # DRAFT: the thumb lands on the tomato top
        return [Step("tom_pp", sk, lane="L")] + hold_steps(ctx, info)
    return [Step("tom_pp", sk, lane="L"), Step("tom_home", Home("L", T=1.8), lane="L", after="tom_pp")]


def hold_steps(ctx, info):
    """L: steady the tomato on the board: a light 3-point fingertip pinch (thumb near side, index + middle far side) on
    the part LEFT of every cut plane (`along` m on the lattice axis), so the finger links stay >= 15 mm from the blade."""
    hp = {"along": -0.022, "depth": 0.028, "open": 0.03, "shut": -0.006, "eff": 0.25, "T": [1.8, 0.6], **SP.get("h", {})}
    eff = {f"L_{f}": float(hp["eff"]) for f in FH.FINGERS}
    w = 2 * 0.033 * math.sqrt(max(1.0 - (hp["along"] / 0.033) ** 2, 0.1))        # the ellipsoid's width at that station
    w *= float(hp.get("wfac", 1.0))          # width at the pinch height (depth below the top), not the equator
    S = PP.PinchShape.of(ctx, "L", level=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    sh = lambda c: S

    def h_reach(c):
        q0 = sh(c).q(w + hp["open"], fingers=3)
        ko = FH.keep_outs(c, "L", table=False)
        g = PP.top_pinch(c, "tomato", across="y", depth=hp["depth"], along=hp["along"])
        G = PP._wrist_pose(sh(c), w + hp["open"], g["c"], g["u"], g["a"])
        s0 = FH.solve(c, "L", G, q0, ko, restarts=True, trunk=not hp.get("notrunk", 0))
        TR = {k: v for k, v in s0.targets.items() if k[:2] not in ("R_", "L_")} if not hp.get("notrunk", 0) else {}
        s1 = FH.solve(c, "L", Pose(G.p + [0.0, 0.0, 0.06], G.R), q0, ko, seed={**FH.arm_q(s0, "L", q0), **TR}, iters=150, restarts=False)
        print("KNOT h_reach err mm", [round(PS.score(c, "L", x).get("err_mm", 0.0), 1) for x in (s1, s0)], "w mm", round(w * 1e3, 1), flush=True)
        out = [{**FH.arm_q(s1, "L", q0), **TR}, {**FH.arm_q(s0, "L", q0), **TR}]
        if hp.get("via"):              # rise clear of the table edge first (the hand starts on the lap)
            sv = FH.solve(c, "L", Pose(G.p + np.asarray(hp["via"], float), G.R), q0, ko, seed=out[0], iters=150, restarts=False)
            print("KNOT h_via err mm", round(PS.score(c, "L", sv).get("err_mm", 0.0), 1), flush=True)
            out = [{**FH.arm_q(sv, "L", q0), **TR}] + out
        c.kin.sync(c.obs["mj_qpos"])
        return out

    T = hp["T"]
    if hp.get("press") is not None:            # 12-08: FINGERTIP-FORWARD PRESS behind the cut planes, stepped back per slice
        return press_steps(ctx, hp, eff)
    if hp.get("claw"):             # CLAW = curled fingertips (closed 3-finger pinch shape, thumb behind) pressing DOWN on the top
        from _lib import forcepath as FPm
        Sq = S.q(0.0, fingers=3)
        al, dA, dB = float(hp["along"]), float(hp.get("dA", 0.0)), float(hp.get("dB", 0.012))
        store = {}

        def c_reach(c):
            ko = FH.keep_outs(c, "L", table=False)
            out = []
            for k, d in (("A", dA), ("B", dB)):
                g = PP.top_pinch(c, "tomato", across="y", depth=d, along=al, tilt_deg=float(hp.get("tilt", 0.0)))
                if hp.get("u_az") is not None:   # claw hand attitude fixed in the world (the contact point still follows the lattice axis)
                    g["u"] = np.array([math.cos(math.radians(hp["u_az"])), math.sin(math.radians(hp["u_az"])), 0.0])
                G = PP._wrist_pose(S, 0.0, g["c"], g["u"], g["a"])
                s0 = FH.solve(c, "L", G, Sq, ko, restarts=True, seed=store.get("A"))
                store[k] = FH.arm_q(s0, "L", Sq)
                print("KNOT claw", k, "err mm", round(PS.score(c, "L", s0).get("err_mm", 0.0), 1), flush=True)
            s1 = FH.solve(c, "L", Pose(G.p + [0.0, 0.0, 0.06 + dB], G.R), Sq, ko, seed=store["A"], iters=150, restarts=False)
            out = [FH.arm_q(s1, "L", Sq), store["A"]]
            if hp.get("via"):
                sv = FH.solve(c, "L", Pose(G.p + np.asarray(hp["via"], float), G.R), Sq, ko, seed=out[0], iters=150, restarts=False)
                out = [FH.arm_q(sv, "L", Sq)] + out
            c.kin.sync(c.obs["mj_qpos"])
            return out

        cells = lambda c: tuple(n for n in {x for cc in c.obs["contacts"] for x in (cc["a"], cc["b"])} if n.startswith("tomato"))
        def fz(c):
            return FH.link_force(c, "L", cells(c) or ("tomato",))
        hs = float(hp.get("hold_s", 60.0))
        tend = float(hp.get("t_end", 1e9))
        return [Step("h_reach", FH.JointPath("L", c_reach, T[0], efforts=eff, name="h_reach"), lane="L", after="tom_pp"),
                Step("h_close", FPm.ForcePath("L", lambda c: ([store["A"]], [store["B"]]), float(hp.get("Tp", 1.0)), fz,
                                              target=float(hp.get("F", 3.0)), k=float(hp.get("k", 0.15)), b0=0.0, b_lim=(0.0, 1.2),
                                              active=(1, 1), efforts=eff, hold_s=hs, timeout_s=hs + 10.0, name="h_claw",
                                              until=lambda c: c.t > tend), lane="L", after="h_reach")]
    return [Step("h_reach", FH.JointPath("L", h_reach, T[0], efforts=eff, name="h_reach"), lane="L", after="tom_pp"),
            Step("h_close", FH.HandTo("L", S.q(w + hp["shut"], fingers=3), T=T[1], efforts=eff, name="h_close"),
                 lane="L", after="h_reach")]


RX, RY, RZ, ZC = 0.033, 0.0325, 0.0276, 0.028      # tomato half axes (lattice axis, across, up) and centre height above its origin (its bottom)
UPZ = np.array([0.0, 0.0, 1.0])
PRESS = {}                                          # shared state: {"i": hold index established, "A{i}", "B{i}", "U{i}"}


def press_steps(ctx, hp, eff):
    """L steadying hold with the WHOLE hand behind the cut plane: index + middle fingertips press DOWN on the tomato's top, fingers pointing
    along the lattice axis toward the blade (fingernails lead, knuckles behind and above), the hand's most forward point `clear` m behind
    each cut plane; before every cut the hand lifts, steps back and presses again (force-trimmed, like the claw)."""
    import mujoco
    from _lib import forcepath as FPm
    pk = {"el": 35.0, "daz": 3.0, "roll": 6.0, "clear": 0.010, "index": [0.3, 0.5], "middle": [0.2, 1.0], "tuck": [1.3, 1.4],
          "thumb": [0.3, 0.0, 0.6, 0.3, 0.3], "dB": 0.012, "up": 0.02, "lat": 0.0, "gapA": 0.002, "Ts": 1.2, **(hp["press"] or {})}
    offs = [float(x) for x in hp["offs"]]
    hq = {}
    for f in ("index", "middle", "ring", "little"):
        m_, c_ = pk[f] if f in ("index", "middle") else pk["tuck"]
        hq[f"L_{f}_mcp_flex"], hq[f"L_{f}_curl"], hq[f"L_{f}_mcp_abd"] = float(m_), float(c_), 0.0
    for j, v in zip(("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex"), pk["thumb"]):
        hq[f"L_thumb_{j}"] = float(v)
    geo = {}

    def _geo(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
        W, m, d = k.wrist("L"), k.m, k.d
        P, Rr = [], []
        for g in PS._geoms(k, lambda b: b.startswith("LeftHand")):
            cg, Rg, sz, ty = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], int(m.geom_type[g])
            if ty == mujoco.mjtGeom.mjGEOM_CAPSULE:
                for a in np.linspace(-1, 1, 7):
                    P.append(W.R.T @ (cg + Rg[:, 2] * sz[1] * a - W.p)); Rr.append(float(sz[0]))
            else:
                P.append(W.R.T @ (cg - W.p)); Rr.append(float(sz[0]) if ty == mujoco.mjtGeom.mjGEOM_SPHERE else float(m.geom_rbound[g]))
        k.sync(c.obs["mj_qpos"])
        hg = FH.HandGeo(c, "L", hq)
        p_tip = 0.5 * (hg.pad["index"] + hg.pad["middle"])
        e1 = FH.unit(p_tip - 0.5 * hg.knuckle)
        la = hg.pad["index"] - hg.pad["middle"]
        e2 = FH.unit(la - (la @ e1) * e1)
        geo.update(P=np.array(P), r=np.array(Rr), tip=p_tip, A=np.stack([e1, e2, np.cross(e1, e2)], 1))
        return geo

    def poses(c, off):
        g = geo or _geo(c)
        o = c.scene.obj("tomato")
        tp, Rt = np.asarray(o.pos, float), np.asarray(o.R, float)
        n = Rt[:, 0].copy(); n[2] = 0.0; n /= np.linalg.norm(n)
        lt = np.cross(UPZ, n)
        az, el, roll = math.atan2(n[1], n[0]) + math.radians(pk["daz"]), math.radians(pk["el"]), math.radians(pk["roll"])
        f1 = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), -math.sin(el)])
        f2 = FH.rot_about(f1, roll) @ FH.unit(np.cross(f1, UPZ))
        R = np.stack([f1, f2, np.cross(f1, f2)], 1) @ g["A"].T
        W_ = g["P"] @ R.T
        front = float((W_ @ n + g["r"]).max())
        wn, wl = off - float(pk["clear"]) - front, float(pk["lat"]) - float((R @ g["tip"]) @ lt)
        X, Y = wn + W_ @ n, wl + W_ @ lt
        ins = 1.0 - (X / (RX + g["r"])) ** 2 - (Y / (RY + g["r"])) ** 2
        need = np.where(ins > 0, ZC + (RZ + g["r"]) * np.sqrt(np.maximum(ins, 0.0)), g["r"]) - W_[:, 2]
        wz = float(need.max())
        pA = tp + n * wn + lt * wl + UPZ * (wz + float(pk["gapA"]))
        return Pose(pA, R), float(X[int(np.argmax(need))])

    groups = [list(g_) for g_ in pk.get("groups", [list(range(len(offs)))])]     # cuts served by one hold (every release lets the cut tomato tip back)

    def knots(i):
        def fn(c):
            ko = FH.keep_outs(c, "L", table=False)
            GA, s_c = poses(c, min(offs[j] for j in groups[i]))
            o = c.scene.obj("tomato")
            tp, Rt = np.asarray(o.pos, float), np.asarray(o.R, float)
            n = Rt[:, 0].copy(); n[2] = 0.0; n /= np.linalg.norm(n)
            # press along the line from the contact to the tomato's BASE (its central slab, +-4 mm): a vertical press off the base tips the lattice
            d = (float(pk.get("s_base", 0.001)) - s_c) * n - UPZ * (ZC + RZ * math.sqrt(max(1.0 - (s_c / RX) ** 2, 0.0)))
            d = d / np.linalg.norm(d) if pk.get("aim", 1) else -UPZ
            if pk.get("back") is not None:     # stroke tilted BACK along the lattice axis (tan = back): the fingertips sit in the
                d = -float(pk["back"]) * n - UPZ    # slab grooves and push the tomato forward (contact normals 37-54 deg toward +s, tip 15 deg)
                d = d / np.linalg.norm(d)
            sA = FH.solve(c, "L", GA, hq, ko, restarts=True, seed=PRESS.get(f"A{i - 1}"))
            qA = FH.arm_q(sA, "L", hq)
            sB = FH.solve(c, "L", Pose(GA.p + d * float(pk["dB"]), GA.R), hq, ko, seed=qA, iters=150, restarts=False)
            sU = FH.solve(c, "L", Pose(GA.p + UPZ * float(pk["up"]) - n * float(pk.get("up_back", 0.0)), GA.R), hq, ko, seed=qA, iters=150, restarts=False)
            PRESS[f"A{i}"], PRESS[f"B{i}"], PRESS[f"U{i}"] = qA, FH.arm_q(sB, "L", hq), FH.arm_q(sU, "L", hq)
            rA = PS.score(c, "L", sA)
            print(f"KNOT press {i} cuts {groups[i]} contact s {s_c * 1e3:+.1f} press dir {np.round(d, 2).tolist()} err mm A/B/U", [round(PS.score(c, 'L', x).get('err_mm', 0.0), 1) for x in (sA, sB, sU)],
                  "q", list(rA.get("q", {}).values()), "clav", round(math.degrees(sA.targets.get("L_clav_elev", 0.0))), flush=True)
            out = [PRESS[f"U{i}"], qA]
            if i == 0 and hp.get("via"):
                sv = FH.solve(c, "L", Pose(GA.p + np.asarray(hp["via"], float), GA.R), hq, ko, seed=out[0], iters=150, restarts=False)
                out = [FH.arm_q(sv, "L", hq)] + out
            elif i > 0:
                out = [PRESS[f"U{i - 1}"]] + out           # lift out of the last hold, step back, come down
            c.kin.sync(c.obs["mj_qpos"])
            PRESS["i"] = i
            return out
        return fn

    cells = lambda c: tuple(n for n in {x for cc in c.obs["contacts"] for x in (cc["a"], cc["b"])} if n.startswith("tomato"))
    fz = lambda c: FH.link_force(c, "L", cells(c) or ("tomato",))
    hs = float(hp.get("hold_s", 60.0))
    effp = dict(eff)
    for f in ("index", "middle"):
        effp[f"L_{f}"] = float(pk.get("eff", 0.4))
    steps = []
    for i in range(len(groups)):
        nm_r, nm_c = ("h_reach", "h_close") if i == 0 else (f"h_step{i}", f"h_press{i}")
        steps += [Step(nm_r, FH.JointPath("L", knots(i), hp["T"][0] if i == 0 else float(pk["Ts"]), efforts=effp, name=nm_r), lane="L",
                       after="tom_pp" if i == 0 else steps[-1].name),
                  Step(nm_c, FPm.ForcePath("L", (lambda i_: lambda c: ([PRESS[f"A{i_}"]], [PRESS[f"B{i_}"]]))(i), float(hp.get("Tp", 1.0)), fz,
                                           target=float(hp.get("F", 3.0)), k=float(hp.get("k", 0.15)), b0=0.0, b_lim=(0.0, 1.2), active=(1, 1),
                                           efforts=effp, hold_s=hs, timeout_s=hs + 10.0, name=nm_c), lane="L", after=nm_r)]
    PRESS["groups"] = groups
    return steps


def knife_steps(ctx, info):
    """R: claw on the handle from above (thumb on the edge side, fingers over the spine side), lift."""
    shp = handle_claw(ctx, "R")
    w0, w1 = float(shp.w_real[0]), float(shp.w_real[-1])
    q_open, q_shut = shp.q(w0), shp.q(w1)
    eff = {f"R_{f}": 1.0 for f in FH.FINGERS}
    st = {}

    def k_reach(c):
        ko = FH.keep_outs(c, "R", table=False)
        G = pick_pose(c, shp, w0, float(SP["k_st"]), 1.0)
        s0 = FH.solve(c, "R", G, q_open, ko, restarts=True, trunk=True)
        TR = {k: v for k, v in s0.targets.items() if k[:2] not in ("R_", "L_")}
        u = np.asarray(c.scene.obj("knife").R, float)[:, 1]
        Ps = [Pose(G.p + [0.0, -0.10, 0.12], G.R), Pose(G.p - 0.02 * u + [0, 0, 0.05], G.R), Pose(G.p - 0.02 * u, G.R), G]
        qs, errs, q = [], [], {**FH.arm_q(s0, "R", q_open), **TR}
        for P in Ps[::-1]:
            so = FH.solve(c, "R", P, q_open, ko, seed=q, iters=150, restarts=False, trunk=False)
            q = {**FH.arm_q(so, "R", q_open), **TR}
            qs.append(q); errs.append(round(PS.score(c, "R", so).get("err_mm", 0.0), 1))
        print("KNOT k_reach err mm (goal first)", errs, "trunk", {k: round(math.degrees(v), 1) for k, v in TR.items() if abs(v) > 0.01}, flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        st["G"], st["TR"], st["q"] = G, TR, qs[0]
        return qs[::-1]

    def k_lift(c):
        ko = FH.keep_outs(c, "R", table=False)
        G = st["G"]
        so = FH.solve(c, "R", Pose(G.p + [-0.05, 0.0, 0.10], G.R), q_shut, ko, seed={**st["q"], **q_shut}, iters=150, restarts=False)
        print("KNOT k_lift err mm", round(PS.score(c, "R", so).get("err_mm", 0.0), 1), flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        return [{**FH.arm_q(so, "R", q_shut), **st["TR"]}]

    T = SP["k_T"]
    return [Step("k_reach", FH.JointPath("R", k_reach, T[0], efforts=eff, name="k_reach"), lane="R"),
            Step("k_close", FH.HandTo("R", q_shut, T=T[1], efforts=eff, name="k_close"), lane="R", after="k_reach"),
            Step("k_lift", FH.JointPath("R", k_lift, T[2], efforts=eff, name="k_lift", hold_s=1.0), lane="R", after="k_close")]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        if SP["probe"]:
            return probe(ctx, info)
        st = []
        if SP["stage"] in ("all", "tomato"):
            st += tomato_steps(ctx, info)
        if SP["stage"] in ("all", "knife"):
            st += knife_steps(ctx, info)
        return Plan(*st)


FH.dump_log_hook(Policy)
