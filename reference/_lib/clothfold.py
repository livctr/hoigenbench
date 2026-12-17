"""clothfold: two-hand cloth work on a table: a mirrored corner pick and a fold (2026-12-08). Opt-in: a new
module; it reuses clothpick (ClothPick, ArmTrim, Release) and clothpinch helpers and changes nothing else.

What a person does to fold a towel on a table: lean forward a little, pinch the two corners of one edge (thumb planted
towards the body, the index 1 cm inside the hem draws the hem to the thumb), carry the edge over the towel on a low
arc (never higher than it has travelled, so the lower layer is not dragged), lower it onto the opposite edge to about
1 cm, wait, open, lift the hands off.

  ClothGeom(const, V0)                   landmarks from the builder's constants: frame(V), hem_pts, align, measures.
  plan_pinch(ctx, side, p, n, u, base=)  clothpinch.plan_pinch with the IK solved on a trunk posture `base` (the
                                         seated lean's targets, seatlean.lean_targets); knots hold arm + hand only.
  wrist_knots(ctx, side, plan, offsets, base=, pitch=)   arm-only IK knots for wrist offsets from the grasp pose.
  arc_offsets(travel, k, z_end)          the fold path: a circle about the crease (fold_offsets: a low arc; drags).
  pair_pick_steps(cloth, plans, ...)     both hands: reach -> ClothPick || ArmTrim (keys cpL / cpR). `both_held(ctx)`.
  fold_steps(...)                        when both hold: carry (both arms, same T) -> settle -> Release both -> lift off.
  one_fold_steps(...)                    the same for one hand (a third).
Blackboard: cpL_* / cpR_* (clothpick), cf_<name>_done.
"""
import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose

from _lib import finehand as FH
from _lib import clothpinch as CP
from _lib import clothpick as CK
from _lib.clothpinch import unit

KEY = {"L": "cpL", "R": "cpR"}


class ClothGeom:
    """A rectangular cloth's landmarks from the builder's constants (cloth_graded / a32_cloth: landmarks c00 c10 c01
    c11, hem_y0 hem_y1 hem_x0 hem_x1, faces; a4 / c7b grids: count, k = ix * ny + iy) and its vertices V0 at plan time
    (used only to order each hem's vertices along the hem and pair the two long hems point by point)."""

    def __init__(self, const, V0):
        V0 = np.asarray(V0, float)
        lm = const.get("landmarks")
        if lm is None:                                   # a plain grid
            nx, ny = (int(v) for v in const["count"])
            k = lambda i, j: i * ny + j
            lm = {"c00": k(0, 0), "c10": k(nx - 1, 0), "c01": k(0, ny - 1), "c11": k(nx - 1, ny - 1),
                  "hem_y0": [k(i, 0) for i in range(nx)], "hem_y1": [k(i, ny - 1) for i in range(nx)],
                  "hem_x0": [k(0, j) for j in range(ny)], "hem_x1": [k(nx - 1, j) for j in range(ny)]}
            from hoigenbench.taskkit import cloth as CL
            self.F = CL.faces_of({"grid": [nx, ny]})
            self.size = tuple(float(v) for v in const["size"])
            self.n = nx * ny
        else:
            self.F = np.asarray(const["faces"], np.int64).reshape(-1, 3)
            self.size = tuple(float(v) for v in const["rest_size"])
            self.n = int(const.get("n_vert", len(V0)))
        self.c = {k: int(np.atleast_1d(lm[k])[0]) for k in ("c00", "c10", "c01", "c11")}
        self.hem = {}
        for k, (a, b) in {"y0": ("c00", "c10"), "y1": ("c01", "c11"), "x0": ("c00", "c01"), "x1": ("c10", "c11")}.items():
            idx = np.asarray(lm["hem_" + k], int)
            d = V0[self.c[b]] - V0[self.c[a]]
            t = (V0[idx] - V0[self.c[a]]) @ d / max(float(d @ d), 1e-12)
            o = np.argsort(t)
            self.hem[k] = (idx[o], np.clip(t[o], 0.0, 1.0))

    def frame(self, V):
        """Live frame: corner points, the hems' unit axes ex (c00 -> c10) and ey (c00 -> c01) in the table plane."""
        V = np.asarray(V, float)
        c = {k: V[i] for k, i in self.c.items()}
        ex = unit(((c["c10"] - c["c00"]) + (c["c11"] - c["c01"])) * np.array([1, 1, 0.0]))
        ey = unit(((c["c01"] - c["c00"]) + (c["c11"] - c["c10"])) * np.array([1, 1, 0.0]))
        return {"ex": ex, "ey": ey, **c}

    def hem_pts(self, V, k, t):
        """Points of hem k (y0 y1 x0 x1) at the fractions t along it (linear between its vertices)."""
        idx, tt = self.hem[k]
        P = np.asarray(V, float)[idx]
        return np.stack([np.interp(t, tt, P[:, a]) for a in range(3)], -1)

    def align(self, V, a="y0", b="y1", n=24):
        """Distances between matching points of two opposite hems (the rubric's long-edge alignment): (mean, max)."""
        t = np.linspace(0.0, 1.0, n)
        d = np.linalg.norm(self.hem_pts(V, a, t)[:, :2] - self.hem_pts(V, b, t)[:, :2], axis=1)
        return float(d.mean()), float(d.max())

    def measures(self, V, z_top):
        """Fold state as the fold_towel rubric reads it (taskkit.cloth): footprint ratio, rectangularity, sides, layer
        fractions, zmax, align (long hems y0 / y1) and align_x (short hems x0 / x1)."""
        from hoigenbench.taskkit import cloth as CL
        V = np.asarray(V, float)[:self.n]
        fp = CL.footprint(V, self.F)
        mr = CL.min_rect(fp["cells"])
        al, alx = self.align(V), self.align(V, "x0", "x1")
        return {"ratio": round(fp["area"] / (self.size[0] * self.size[1]), 3),
                "rect": round(fp["area"] / mr["area"], 3) if mr["area"] > 0 else 0.0,
                "sides": [round(float(x), 3) for x in mr["sides"]],
                "single": round(float(fp["frac_layers"].get(1, 0.0)), 3), "double": round(float(fp["frac_layers"].get(2, 0.0)), 3),
                "thick4": round(float((fp["layers"] >= 4).mean()) if len(fp["layers"]) else 0.0, 3),
                "zmax": round(float(V[:, 2].max() - z_top), 4),
                "align": round(al[0], 4), "align_max": round(al[1], 4), "align_x": round(alx[0], 4)}


def _own(ctx, side, q, hand=True):
    names = set(FH.arm_names(ctx.info, side, False))
    return {k: v for k, v in q.items() if k in names or (hand and k.startswith(side + "_") and k not in names
                                                          and k.split("_")[1] in FH.FINGERS)}


def _chain(ctx, side, poses, hq, ko, seed, base, iters=150, **kw):
    out, q = [], dict(seed or {})
    for P in poses:
        sol = FH.solve(ctx, side, P, hq, ko, seed=dict(q, **(base or {})), iters=iters, trunk=False, restarts=False, **kw)
        q = FH.arm_q(sol, side, hq)
        out.append((q, sol))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return out


def plan_pinch(ctx, side, p, n, u, *, base=None, w0=0.05, a=None, h=0.012, pre=0.06, via=(0.0, -0.12, 0.06), fingers=1,
               in_range="natural", verbose=True, via_abs=None):
    """clothpinch.plan_pinch on an assumed trunk posture `base` ({spine actuator: rad}; None = the current one).
    Returns the same dict; knots = [(via,) pre, grasp] with this side's arm + hand entries only."""
    p, n, u = np.asarray(p, float), unit(n), unit(u)
    a_w = unit(a) if a is not None else -n
    q_open, c_loc, u_loc, a_loc = CP.open_shape(ctx, side, w0, fingers, in_range)
    R = FH.frame(u_loc, u, a_loc, a_w)
    P_g = Pose(p + n * h - R @ c_loc, R)
    P_pre = Pose(P_g.p - a_w * pre, R)
    ko = FH.keep_outs(ctx, side)
    s0 = FH.solve(ctx, side, P_g, q_open, ko, seed=dict(base or {}), restarts=True, trunk=False)
    if via_abs is not None:            # the via wrist at world (y, z), x as the pre pose (clears the table's near edge)
        via = (0.0, float(via_abs[0]) - float(P_pre.p[1]), float(via_abs[1]) - float(P_pre.p[2]))
    poses = [P_g, P_pre] + ([Pose(P_pre.p + np.asarray(via, float), R)] if via is not None else [])
    sols = _chain(ctx, side, poses, q_open, ko, FH.arm_q(s0, side, q_open), base, iters=120)[::-1]
    err = [float(so.pos_err_true_m) * 1e3 for _, so in sols]
    if verbose:
        print("CF plan", side, "(via) pre grasp err mm", [round(e, 1) for e in err], "wrist", np.round(P_g.p, 3).tolist(), flush=True)
    return {"q_open": q_open, "P_grasp": P_g, "P_pre": P_pre, "knots": [_own(ctx, side, q) for q, _ in sols], "err_mm": err,
            "sols": sols, "n": n, "u": u, "a": a_w, "p": p, "base": dict(base or {}), "seed": sols[-1][0]}


def wrist_knots(ctx, side, plan, offsets, *, base=None, pitch=None, w_rot=0.3, table=False):
    """Arm-only IK knots for wrist offsets (world m) from the grasp pose, warm-started from the grasp. pitch: per-knot
    angle (rad) about the pinch axis u (hand pitched up about its pads), or None. Returns (knots, err mm)."""
    base = plan.get("base") if base is None else base
    ko = FH.keep_outs(ctx, side, table=table)
    P_g, poses = plan["P_grasp"], []
    for i, o in enumerate(offsets):
        R, pw = P_g.R, P_g.p + np.asarray(o, float)
        if pitch is not None and abs(float(pitch[i])) > 1e-6:
            from scipy.spatial.transform import Rotation as Rot
            Rq = Rot.from_rotvec(unit(plan["u"]) * float(pitch[i])).as_matrix()
            c = plan["p"] + np.asarray(o, float)                 # rotate about the pinch point
            pw, R = c + Rq @ (pw - c), Rq @ P_g.R
        poses.append(Pose(pw, R))
    sols = _chain(ctx, side, poses, plan["q_open"], ko, plan["seed"], base, w_rot=w_rot)
    return [_own(ctx, side, q, hand=False) for q, _ in sols], [round(float(so.pos_err_true_m) * 1e3, 1) for _, so in sols]


def fold_offsets(travel, h=0.08, z_end=0.012, lift=0.0, s=(0.3, 0.6, 0.85, 1.0), zs=None, clamp=True):
    """Pinch offsets (from the grasp) of a fold whose held edge travels `travel` (world xy vector): a low arc that is
    never higher than the distance travelled (an inextensible sheet lifted faster drags the layer under it), top `h`,
    ending z_end above the grasp height. zs: heights at the fractions s (default 0.75 h, h, 0.6 h, z_end)."""
    T = np.array([travel[0], travel[1], 0.0], float)
    L = float(np.linalg.norm(T))
    zs = zs if zs is not None else (0.75 * h, h, 0.6 * h, z_end)
    out = [tuple(T * f + np.array([0, 0, (min(z, max(L * f, 0.01)) if clamp else z) + lift])) for f, z in zip(s, zs)]
    return out


def arc_offsets(travel, k=1.0, z_end=0.012, th=(40.0, 80.0, 120.0, 155.0, 180.0)):
    """Pinch offsets of a fold along a circle about the crease (the held edge stays one flap length from the crease,
    as a flap held by its two corners turns over; radius |travel| / 2, height scaled by k), ending z_end above the
    grasp height."""
    T = np.array([travel[0], travel[1], 0.0], float)
    r = float(np.linalg.norm(T)) / 2
    return [tuple(T * (1 - np.cos(np.radians(a))) / 2 + np.array([0, 0, k * r * np.sin(np.radians(a)) + z_end * a / 180.0])) for a in th]


def both_held(ctx, sides=("L", "R")):
    return all(bool(ctx.blackboard.get(KEY[s] + "_held")) for s in sides)


def any_failed(ctx, sides=("L", "R")):
    return any(bool(ctx.blackboard.get(KEY[s] + "_failed")) for s in sides)


class Wait(Skill):
    """Hold still for T s (the settle before a release). No claims."""
    name = "cf_wait"
    claims = ()

    def __init__(self, T, flag=None):
        self.T, self.flag, self.timeout_s = float(T), flag, float(T) + 5.0

    def start(self, ctx):
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + self.T

    def step(self, ctx):
        if ctx.t - self.t0 >= self.T:
            if self.flag:
                ctx.blackboard[self.flag] = True
            return Status.DONE
        return Status.RUNNING


def pick_steps(side, cloth, plan, *, after=None, when=None, T_reach=2.0, depth=0.03, pinch_kw=None, trim_kw=None, tag=""):
    """One hand of the pair: reach (blended joint path, hand open) -> ClothPick (hand lane) || ArmTrim (arm lane).
    No lift: the fold's carry starts when every hand holds. Returns (steps, pinch, last step name)."""
    from hoigenbench.skills.executor import Step
    key = KEY[side]
    st = {}

    def trim(ctx):
        if "A" not in st:
            pl = plan(ctx) if callable(plan) else plan
            kn, err = wrist_knots(ctx, side, pl, [(0.0, 0.0, 0.0), tuple(-np.asarray(pl["n"], float) * depth)], table=False)
            st["A"], st["B"], st["pl"] = kn[0], kn[1], pl
        return st["A"], st["B"]

    def pl_(ctx):
        trim(ctx)
        return st["pl"]

    class _Pick(CK.ClothPick):
        def start(self, ctx):
            pl = pl_(ctx)
            self.n0, self.q_open = pl["n"], dict(pl["q_open"])
            return CK.ClothPick.start(self, ctx)

    kw = dict(F_hold=4.0, F_max=10.0, effort=0.7)
    kw.update(pinch_kw or {})
    pinch = _Pick(side, cloth, key, (0, 0, 1), {}, mode="gather", arm=True, **kw)
    n = f"{key}{tag}"
    steps = [Step(f"{n}_reach", FH.JointPath(side, lambda c: pl_(c)["knots"], T_reach, name=f"{n}_reach"), lane=side, after=after, when=when),
             Step(f"{n}_pinch", pinch, lane=f"{side}_hand", after=f"{n}_reach"),
             Step(f"{n}_trim", CK.ArmTrim(side, pinch, trim, depth=depth, **(trim_kw or {})), lane=side, after=f"{n}_reach")]
    return steps, pinch, f"{n}_trim"


def carry_steps(name, sides, knots, *, after, T=3.0, settle=1.5, T_off=1.0, off_knots=None, when=None, land_knots=None, T_land=1.2, dF=2.0):
    """When every hand in `sides` holds: carry along knots[side] (arm-only, same T so the hands stay level) ->
    [land: the last stretch down along land_knots[side], ended early when that hand's thumb reads dF N more cloth force
    than at its start = the pinch has met the layer under it] -> settle s -> Release every hand -> lift off along
    off_knots[side]. after: {side: step name}. Sets cf_<name>_done.
    Returns (steps, {side: last step name})."""
    from hoigenbench.skills.executor import Step
    steps, last = [], {}
    ok = when or (lambda c: both_held(c, sides))
    for s in sides:
        arm = (f"{s}_arm",)
        steps.append(Step(f"{name}_carry{s}", FH.JointPath(s, (lambda c, s=s: knots[s](c) if callable(knots[s]) else knots[s]), T,
                                                           name=f"{name}_carry{s}", hold_s=0.1, claims=arm),
                          lane=s, after=after[s], when=ok))
    endc = {s: f"{name}_carry{s}" for s in sides}
    if land_knots is not None:
        for s in sides:
            ref = {}

            class _Land(FH.JointPath):
                def start(self_, ctx, s=s, ref=ref):
                    ref["F0"] = float(ctx.blackboard.get(KEY[s] + "_F", (0.0, 0.0))[0])
                    return FH.JointPath.start(self_, ctx)

                def stop(self_, ctx, s=s):
                    ctx.blackboard[f"cf_{name}_at{s}"] = True
            steps.append(Step(f"{name}_land{s}", _Land(s, (lambda c, s=s: land_knots[s](c) if callable(land_knots[s]) else land_knots[s]), T_land,
                                                       name=f"{name}_land{s}", hold_s=0.05, claims=(f"{s}_arm",),
                                                       until=lambda c, s=s, ref=ref: float(c.blackboard.get(KEY[s] + "_F", (0.0, 0.0))[0]) - ref.get("F0", 0.0) > dF),
                              lane=s, after=f"{name}_carry{s}"))
            endc[s] = f"{name}_land{s}"
    steps.append(Step(f"{name}_settle", Wait(settle), lane="cf", after=endc[sides[0]],
                      when=(lambda c: all(c.blackboard.get(f"cf_{name}_at{s}") for s in sides)) if land_knots is not None else None))
    for s in sides:
        steps.append(Step(f"{name}_rel{s}", CK.Release(KEY[s]), lane=f"cf{s}", after=f"{name}_settle"))
    for s in sides:
        if off_knots is not None:
            arm = (f"{s}_arm",)
            steps.append(Step(f"{name}_off{s}", FH.JointPath(s, (lambda c, s=s: off_knots[s](c) if callable(off_knots[s]) else off_knots[s]), T_off,
                                                             name=f"{name}_off{s}", hold_s=0.1, claims=arm),
                              lane=s, after=endc[s], when=lambda c, s=s: bool(c.blackboard.get(KEY[s] + "_released"))))
            last[s] = f"{name}_off{s}"
        else:
            last[s] = f"{name}_rel{s}"
    steps.append(Step(f"{name}_done", Wait(0.05, flag=f"cf_{name}_done"), lane="cf", after=last[sides[-1]],
                      when=lambda c: all(c.blackboard.get(KEY[s] + "_released") for s in sides)))
    return steps, last
