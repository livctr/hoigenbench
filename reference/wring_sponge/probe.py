"""Plan-time probe (wring_sponge, dev only): pinch families vs the basin's front wall. Called from plan.py under S9P_PROBE."""
import math, os
import numpy as np
from _lib import pickplace as PP, posescore as PS


def run(ctx, sponge_frame, SP="sponge"):
    k = ctx.kin
    c, R = sponge_frame(ctx)
    sh = PP.PinchShape.of(ctx, "R")
    hand = PS._geoms(k, lambda b: b.startswith("RightHand"))
    fa = PS._geoms(k, lambda b: b == "RightForeArm")
    tb = PS._geoms(k, lambda b: b == "table")
    tn = [n for n in k.actuator_names if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
    w = 0.072
    rows = eval(os.environ.get("S9P_ROWS", "[]"))
    # row = (tag, flip, dy, dz, tilt_deg, table_keepout, nf, solve_kw)
    for tag, sg, dy, dz, tilt, tko, nf, skw in rows:
        u = sg * R[:, 1]
        a = PP._M._exp(math.radians(tilt) * R[:, 0]) @ np.array([0.0, 0.0, -1.0])
        cc = c + np.array([0.0, dy, 0.005 + dz])
        W = PP._wrist_pose(sh, w, cc, u, a)
        ko = k.default_keep_outs(ctx.scene, "R", grasp=SP, containers="exact", table=tko)
        skw = dict(skw)
        if "lean" in skw:
            from _lib import seatlean as SL
            ld = skw.pop("lean")
            home = PP.commanded(ctx, tn)
            lt = SL.lean_targets(ctx, ld, base=home)
            tol = {"flex": 2.0, "rot": 8.0, "lat": 1.5}
            skw["trunk_bounds"] = {n: (lt.get(n, home[n]) - math.radians(tol[n.split("_")[-1]]), lt.get(n, home[n]) + math.radians(tol[n.split("_")[-1]])) for n in tn}
            tag = f"{tag} lean{ld}"
        for hq_tag, hq in (("grip", sh.q(w + 0.004, nf)),):
            sol = k.solve("R", W, trunk=True, keep_out=ko, hand_q=hq, iters=300, restarts=True, w_center=3e-3, **skw)
            r = PS.score(ctx, "R", sol, plane=(np.array([0, 1.0, 0]), 0.09))
            g = [PS.gap(k, A, tb) for A in (hand, fa)]
            tq = k.get(tn)
            print(f"PROBE {tag} flip {sg:+.0f} dy {dy} tilt {tilt} tko {int(tko)} W {np.round(W.p, 3).tolist()} | " + PS.row("", r)
                  + f" | hand~table {1e3 * g[0][0]:.0f}({g[0][1][0] if g[0][1] else ''}) fa~table {1e3 * g[1][0]:.0f} | trunk "
                  + " ".join(f"{n.split('_')[0][0]}{n.split('_')[1][:2]}{math.degrees(v):.0f}" for n, v in tq.items() if abs(v) > 0.02), flush=True)
    raise SystemExit


def tips_local(ctx, side, hq, fingers=("Index", "Middle", "Ring")):
    k, s = ctx.kin, "RightHand" if side == "R" else "LeftHand"
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
    W = k.wrist(side)
    P = [W.R.T @ (k.body_pose(f"{s}{f}4_pad").p - W.p) for f in fingers]
    P3 = [W.R.T @ (k.body_pose(f"{s}{f}4").p - W.p) for f in fingers]
    k.sync(ctx.obs["mj_qpos"])
    return np.mean(P, 0), np.mean(P3, 0)


def nudge_pose(ctx, side, hq, tip_w, beta_deg, yaw_deg=0.0):
    """Wrist pose: flat hand, fingers pointing down (tips leaned beta toward the body), palm toward the body."""
    from _lib import palmpress as PM, finehand as FH
    from hoigenbench.skills.kin import Pose
    heel, n_loc, f_loc = PM.heel_local(ctx, side, hq)
    tip, _ = tips_local(ctx, side, hq)
    b, y = math.radians(beta_deg), math.radians(yaw_deg)
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    fw, nw = Rz @ np.array([0.0, -math.sin(b), -math.cos(b)]), Rz @ np.array([0.0, -math.cos(b), math.sin(b)])
    R = FH.frame(f_loc, fw, n_loc, nw)
    return Pose(np.asarray(tip_w, float) - R @ tip, R)


def run_n(ctx, sponge_frame, SP="sponge"):
    from _lib import palmpress as PM
    k = ctx.kin
    c, R = sponge_frame(ctx)
    hand = PS._geoms(k, lambda b: b.startswith("RightHand"))
    fa = PS._geoms(k, lambda b: b == "RightForeArm")
    tb = PS._geoms(k, lambda b: b == "table")
    tn = [n for n in k.actuator_names if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
    from _lib import seatlean as SL
    for tag, beta, yt, zt, lean, yaw, mcp, curl in eval(os.environ.get("S9P_ROWS", "[]")):
        hq = PM.flat_q("R", mcp, curl)
        W = nudge_pose(ctx, "R", hq, [c[0], yt, zt], beta, yaw)
        home = PP.commanded(ctx, tn)
        lt = SL.lean_targets(ctx, lean, base=home)
        tol = {"flex": 2.0, "rot": 8.0, "lat": 1.5}
        tbd = {n: (lt.get(n, home[n]) - math.radians(tol[n.split("_")[-1]]), lt.get(n, home[n]) + math.radians(tol[n.split("_")[-1]])) for n in tn}
        ko = k.default_keep_outs(ctx.scene, "R", grasp=SP, containers="exact", table=True)
        sol = k.solve("R", W, trunk=True, keep_out=ko, hand_q=hq, iters=300, restarts=True, w_center=3e-3, trunk_bounds=tbd)
        r = PS.score(ctx, "R", sol, plane=(np.array([0, -1.0, 0]), -0.114))
        g = [PS.gap(k, A, tb) for A in (hand, fa)]
        print(f"PROBEN {tag} beta {beta} yt {yt} zt {zt} lean {lean} yaw {yaw} W {np.round(W.p, 3).tolist()} | " + PS.row("", r)
              + f" | hand~table {1e3 * g[0][0]:.0f}({g[0][1][0][9:] if g[0][1] else ''}) fa~table {1e3 * g[1][0]:.0f}", flush=True)
    raise SystemExit
