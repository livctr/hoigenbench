"""Plan-time clearance of a joint-space knot path (arm + hand) from the table slab and the trunk-side y plane."""
import mujoco
import numpy as np
import geo


def table_gap(k, prefixes=("RightHand", "RightForeArm"), top=0.74, thick=0.03, y0=0.0):
    c = np.array([0.0, y0 + 0.4, top - thick / 2]); h = np.array([0.6, 0.4, thick / 2])
    m, d = k.m, k.d
    best = (9.0, None)
    for g in range(m.ngeom):
        bn = m.body(int(m.geom_bodyid[g])).name
        if not bn.startswith(prefixes) or not (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])):
            continue
        cc, R, sz = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_CAPSULE:
            pts, r = [cc + R[:, 2] * sz[1] * s for s in np.linspace(-1, 1, 5)], sz[0]
        else:
            pts, r = [cc], sz[0]
        v = min(geo.sdf(p, c, np.eye(3), h) for p in pts) - r
        if v < best[0]:
            best = (v, bn)
    return best


def check(ctx, side, q0, knots, n=12):
    """Per segment: (min table gap mm, link, u). Linear joint interpolation between knots (JointPath blends them)."""
    k = ctx.kin
    out = []
    qs = [q0] + list(knots)
    for i in range(len(qs) - 1):
        a, b = qs[i], qs[i + 1]
        worst = (9.0, None, 0.0)
        for u in np.linspace(0, 1, n):
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded({j: a.get(j, b[j]) + u * (b[j] - a.get(j, b[j])) for j in b})
            k._fk()
            g = table_gap(k, prefixes=("RightHand", "RightForeArm") if side == "R" else ("LeftHand", "LeftForeArm"))
            if g[0] < worst[0]:
                worst = (g[0], g[1], float(u))
        out.append((round(worst[0] * 1e3, 1), worst[1], round(worst[2], 2)))
    k.sync(ctx.obs["mj_qpos"])
    return out
