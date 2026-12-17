"""set_place_setting reference (2026-11-22), copied with imports renamed to the sps_* copies; defaults: LIFT 0.10 (the plate clears the knife), FG 8 (the plate pivoted in a 5.5 N hold), GX -0.03 / GY 0.145 (centred within 3 cm). Carry the held plate to the placemat and set it down by contact, then release (closed loop, from the MEASURED
plate and wrist at each step start; the g_now idea). Env: GX GY GYAW THG LIFT TC TDN REL_* .

carry_knots: the measured wrist in the plate's grasp frame G_now, carried with the plate (UR.g_world): L1 half-level,
  L2 level + LIFT, M (half way, half the yaw), G2 above the goal, G1 tilted THG far side down 25 mm up; down_knots: GD
  6 mm below the touch (the step ends on support contact).
release_knots: the far foot is on the mat; the thumb is open. The hand un-rolls (ROLL -> REL_ROLL) and slides out along
  the underside (rho -> REL_RHO) while the near side comes down onto the mat; then it withdraws outward and down."""
import os, math, json, numpy as np
from _lib import underrim as UR, finehand as FH
from hoigenbench.skills.kin import Pose
import sps_cfg as cfg, sps_roll as roll
E = os.environ.get
SIDE, OBJ = "R", "plate"
PIV = 0.192


def plate_pose(ctx):
    o = ctx.scene.obj(OBJ)
    return Pose(np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy())


def g_now(ctx, p):
    G = p["G"]
    X = UR.compose(plate_pose(ctx), UR.inverse(UR.compose(G.rest, G.body_in_G)))
    return UR.compose(X, G.rest)


def T_tilt(th_deg):
    Rt = UR.roty(math.radians(th_deg))
    piv = np.array([PIV, 0.0, 0.0])
    return Pose(piv - Rt @ piv, Rt)


def ikw(ctx):
    return {"margin_deg": 3.0, "trunk_bounds": cfg.trunk_box(ctx)}


def goal_shift(p):
    c = p["G"].c0
    return (float(E("GX", "-0.03")) - c[0], float(E("GY", "0.145")) - c[1])


def carry_knots(ctx, p, down=False):
    G, k = p["G"], ctx.kin
    ko = FH.keep_outs(ctx, SIDE, finger_table_m=0.001)
    Gn = g_now(ctx, p)
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
    H = UR.compose(UR.inverse(Gn), k.wrist(SIDE))        # commanded wrist in the plate's grasp frame now
    k.sync(ctx.obs["mj_qpos"])
    th0 = math.degrees(math.atan2(-(Gn.R[:, 0])[2], math.hypot(*(Gn.R[:2, 0]))))   # near side up = +
    names_h = [n for n in ctx.cmd.index if n.startswith(f"{SIDE}_") and n.split("_")[1] in FH.FINGERS]
    hq = FH.commanded(ctx, names_h)
    gs, gy = goal_shift(p), float(E("GYAW", "45"))
    lift, thg = float(E("LIFT", "0.10")), float(E("THG", "22"))
    # G_now relative to the plan's rest G: the measured offsets are kept by composing with H at each knot
    if down:
        kn = [("GD", thg, -0.006, gs, gy)]
    else:
        kn = [("L1", 0.5 * th0, 0.4 * lift, (0, 0), 0.0), ("L2", 0.0, lift, (0, 0), 0.0),
              ("M", 0.0, lift, (0.5 * gs[0], 0.5 * gs[1]), 0.5 * gy), ("G2", 0.5 * thg, lift * 0.6, gs, gy),
              ("G1", thg, 0.025, gs, gy), ("GD", thg, -0.006, gs, gy)]
    out, err, seed = [], {}, None
    for n, t, li, sft, yw in kn:
        Wg = UR.compose(UR.g_world(G, t, PIV, li, sft, yw), H)
        s = FH.solve(ctx, SIDE, Wg, hq, ko, seed=seed, iters=200, trunk=True, restarts=(None if n in ("M", "GD") else False), **ikw(ctx))
        q = FH.arm_q(s, SIDE, hq)
        seed = q; err[n] = round(s.pos_err_m * 1e3, 1)
        out.append(UR._arm_only(q))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    ctx.mark(skill="hm6a", event="carry_plan" if not down else "down_plan", th0=round(th0, 1), err=err)
    return out


def release_knots(ctx, p):
    """Knots from the measured plate (far foot on the mat, tilted th): un-roll + slide out + near side down, withdraw."""
    k = ctx.kin
    sh = p["shape"]
    ko = FH.keep_outs(ctx, SIDE, finger_table_m=0.0)
    Gn = g_now(ctx, p)
    th = math.degrees(math.atan2(-(Gn.R[:, 0])[2], math.hypot(*(Gn.R[:2, 0]))))
    Gf = UR.compose(Gn, UR.inverse(T_tilt(th)))           # the grasp frame with the plate flat where it lies
    hq = sh.q(sh.thumb0)
    r0 = roll.ROLL[0]
    rr = json.loads(E("REL", '[[0.5, -35, 0.030, 0.003, 0], [0.0, -20, 0.012, 0.004, -10]]'))   # [th frac, roll, rho, delta, phi]
    out, err, seed = [], {}, None
    G = p["G"]
    for i, (fr, rl, rho, dl, phi) in enumerate(rr):
        roll.ROLL[0] = float(rl)
        rp = UR.RelPose(ctx, sh, G)
        Wr = rp.support(rho, phi, dl)[0]
        Wg = UR.compose(UR.compose(Gf, T_tilt(fr * th)), Wr)
        s = FH.solve(ctx, SIDE, Wg, hq, ko, seed=seed, iters=200, trunk=True, restarts=(None if i == 0 else False), **ikw(ctx))
        q = FH.arm_q(s, SIDE, hq); seed = q; err[f"R{i}"] = round(s.pos_err_m * 1e3, 1)
        out.append(q)
        last = Wr
    out_d = json.loads(E("REL_OUT", "[-0.05, 0.02]"))
    Wo = UR.compose(Gf, Pose(last.p + np.array([out_d[0], 0.0, out_d[1]]), last.R))
    s = FH.solve(ctx, SIDE, Wo, hq, ko, seed=seed, iters=200, trunk=True, restarts=False, **ikw(ctx))
    err["Ro"] = round(s.pos_err_m * 1e3, 1)
    out.append(FH.arm_q(s, SIDE, hq))
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(out[-1]); k._fk()       # then up and back over the table edge
    Wl = k.wrist(SIDE)
    Wb = Pose(np.array([Wl.p[0], min(Wl.p[1], -0.06), max(Wl.p[2], float(p["G"].c0[2])) + 0.07]), Wl.R)
    s = FH.solve(ctx, SIDE, Wb, hq, ko, seed=out[-1], iters=200, trunk=True, restarts=False, **ikw(ctx))
    err["Rb"] = round(s.pos_err_m * 1e3, 1)
    ctx.blackboard["hm6a_via"] = FH.arm_q(s, SIDE, hq)      # the home path's via (up and back over the table edge)
    roll.ROLL[0] = r0
    k.sync(ctx.obs["mj_qpos"])
    ctx.mark(skill="hm6a", event="release_plan", th=round(th, 1), err=err)
    return out


class Touch:
    """until for the carry: support contact once the path is past `after` of its progress."""
    def __init__(self, step_ref, after=0.75):
        self.ref, self.after = step_ref, after
    def __call__(self, ctx):
        sk = self.ref.get("skill")
        return sk is not None and sk.tau >= self.after and supported(ctx)


def supported(ctx, min_N=0.3):
    return sum(float(c["force"]) for c in ctx.obs["contacts"] if OBJ in (c["a"], c["b"]) and
               ({c["a"], c["b"]} & {"table", "placemat"})) > min_N
