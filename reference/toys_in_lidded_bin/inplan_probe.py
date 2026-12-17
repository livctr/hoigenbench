"""inplan_probe.probe(sk, ctx, out): called from plan.py when env S23_PROBE=<file> (dev only). After a PinchPickPlace
start(): the reach's last second (pre -> grasp, open hand) and then the closing sweep at the grasp knot, on the kin copy:
pads in the toy frame (mm) and each digit's min geom distance (mm) to the toy and to the table."""
import numpy as np, mujoco


def probe(sk, ctx, out):
    k = ctx.kin; m, d = k.m, k.d
    SN = {"L": "LeftHand", "R": "RightHand"}[sk.side]
    toy = sk.obj
    bn = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
    col = lambda g: bool(m.geom_contype[g] | m.geom_conaffinity[g])
    og = [g for g in range(m.ngeom) if bn(g) == toy and col(g)]
    tg = [g for g in range(m.ngeom) if bn(g).startswith("table") and col(g)]
    dig = {n: [g for g in range(m.ngeom) if bn(g).startswith(SN + n) and col(g)] for n in ("Thumb", "Index", "Middle", "Ring", "Little")}
    o = ctx.scene.obj(toy); po, Ro = np.asarray(o.pos, float), np.asarray(o.R, float)
    loc = lambda p: np.round((Ro.T @ (p - po)) * 1e3).astype(int).tolist()
    fr = np.zeros(6)
    dist = lambda A, B: round(min(mujoco.mj_geomDistance(m, d, a, b, 0.2, fr) for a in A for b in B) * 1e3, 1) if A and B else None
    lines = [f"plan cand {[e for e in ctx.log if e.get('event') == 'plan'][-1].get('cand')} w {sk.w} nf {sk.nf} tables {len(tg)}"]
    q0 = np.asarray(ctx.obs["mj_qpos"], float)

    def row(tag, armq, hq):
        k.sync(q0); k.set_commanded({**armq, **hq}); mujoco.mj_kinematics(m, d)
        W = k.wrist(sk.side)
        s = (f"{tag} wrist {loc(W.p)} T {loc(k.body_pose(SN + 'Thumb3_pad').p)} I {loc(k.body_pose(SN + 'Index4_pad').p)}"
             f" M {loc(k.body_pose(SN + 'Middle4_pad').p)} toy {[ (n[0], dist(g, og)) for n, g in dig.items()]}"
             f" table {[(n[0], dist(g, tg)) for n, g in dig.items()]}")
        lines.append(s)
    armg = dict(sk.qs[1])
    row("grasp-open", armg, sk.q_open)
    for ap in np.linspace(sk.w + sk.open_margin, sk.w - 0.01, 10):
        row(f"close {ap * 1e3:4.0f}", armg, sk.shape.q(ap, sk.nf))
    k.sync(q0)
    with open(out, "a") as fh:
        fh.write("\n".join(lines) + "\n")
