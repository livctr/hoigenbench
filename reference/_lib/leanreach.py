"""leanreach: wedge-free reaches by a small trunk adjustment searched at plan time. OPT-IN, plan-local.

Why: near-body and cross-body goals solved on a fixed (or freely solved) trunk put the
upper arm / forearm 20-33 mm inside the chest or a thigh (100-250 N in sim). The keep-out alone (_lib/armguard.py) makes
those goals unreachable. A person leans, side-bends or turns the trunk a little and lets the elbow swing out. This
helper searches a small grid of such trunk postures (forward lean x side lean x axial rotation, spread over Spine1 /
Spine2 / Chest), solves the arm ARM-ONLY on each with the trunk + thigh keep-out on (several elbow-swivel seeds,
err="final"), and returns the SMALLEST adjustment whose knots all reach (<= tol) and stay `margin` clear.

Two ways in:
  A. PinchPickPlace / HoldPP (trunk_hold):      pp = HoldPP(..., trunk_hold={"at": "both"}); LR.attach(pp)
     The search runs inside the skill's own start(), through the skill's own knot solves (same keep-outs, same seeds),
     once for the pick knots and once for the place knots; the two postures go in as trunk_hold "pick" / "place", so
     the trunk moves on trunk_hold's min-jerk ramps TOGETHER with the arm (reach: ramp to the pick posture; carry:
     pick -> place inside the knot spline). The guard stays on for that step only (start / step / stop).
     Mark: skill "leanreach", event "plan" (chosen flex / lat / rot deg, knot errors, gaps, n tried, feasible).
  B. Own joint paths (FH.JointPath / HandTo):   r = LR.search(ctx, "R", [pose, ...], hand_q, ko=FH.keep_outs(ctx, "R"))
     r["knots"] = one {joint: rad} per pose holding the arm AND the nine trunk joints (one trunk posture for all
     poses); r["ok"], r["deg"], r["err_mm"], r["gap_mm"]. FH.JointPath("R", [via..., *r["knots"]], T) blends trunk and
     arm in one spline; go home with _lib/retrace.py or a knot at LR.trunk_q(ctx) (the posture to return to).

Ranges (defaults; seated, modest): flex 0..24 deg forward (and 4 back), side lean +-8, rotation +-18; candidates are
tried in order of size (deg moved from the present command), so "no trunk motion" wins whenever it is clean.
"""
from __future__ import annotations

import math

import numpy as np

from . import armguard as AG
from . import posescore as PS

TRUNK = ("Spine1", "Spine2", "Chest")
SPLIT = {"flex": (0.45, 0.35, 0.20), "lat": (0.40, 0.35, 0.25), "rot": (0.10, 0.30, 0.60)}   # lumbar leans, thorax turns (rot ranges 5 / 14 / 27 deg)
RANGE_MARGIN_DEG = 6.0
FLEX = (0.0, 6.0, 12.0, 18.0, 24.0, -4.0)
LAT = (0.0, -8.0, 8.0, -4.0, 4.0)
ROT = (0.0, -12.0, 12.0, -6.0, 6.0, -18.0, 18.0)
GUARD_BODIES = ("Hips", "Spine1", "Spine2", "Chest", "RightUpLeg", "LeftUpLeg")
_HAND = ("Thumb", "Index", "Middle", "Ring", "Little", "Pinky")


def trunk_names(ctx) -> list:
    return [n for n in ctx.kin.actuator_names if n.split("_")[0] in TRUNK]


def trunk_q(ctx) -> dict:
    """The trunk's commanded posture now ({joint: rad})."""
    i = ctx.cmd.index
    return {n: float(ctx.cmd.targets[i[n]]) for n in trunk_names(ctx)}


def posture(ctx, flex: float = 0.0, lat: float = 0.0, rot: float = 0.0, base: dict | None = None) -> dict:
    """{trunk joint: rad}: `base` (default the commanded trunk) moved by flex / lat / rot deg in total, split over the
    three spine joints, each kept RANGE_MARGIN_DEG inside its actuator range."""
    b = dict(base) if base is not None else trunk_q(ctx)
    rng, idx = ctx.info.get("actuator_ranges"), ctx.cmd.index
    out = dict(b)
    for ax, deg in (("flex", flex), ("lat", lat), ("rot", rot)):
        for body, f in zip(TRUNK, SPLIT[ax]):
            n = f"{body}_{ax}"
            if n not in b:
                continue
            v = float(b[n]) + math.radians(float(deg)) * f
            if rng is not None:
                lo, hi = (float(x) for x in rng[idx[n]])
                m = min(math.radians(RANGE_MARGIN_DEG), 0.2 * (hi - lo))
                v = min(max(v, min(lo + m, b[n])), max(hi - m, b[n]))
            out[n] = v
    return out


def candidates(ctx, flex=FLEX, lat=LAT, rot=ROT, home: dict | None = None) -> list:
    """[(cost deg, (flex, lat, rot), {joint: rad})], smallest motion first. The first is the PRESENT command (no trunk
    motion); the rest are `home` (default the present command) + the grid. cost = deg moved from the present command
    (side lean x 1.5: least natural) + 0.3 x the posture's size about home."""
    now = trunk_q(ctx)
    home = dict(home) if home is not None else now
    out = [(0.0, None, now)]
    for f in flex:
        for la in lat:
            for r in rot:
                q = posture(ctx, f, la, r, base=home)
                w = lambda n: 1.5 if n.endswith("_lat") else 1.0
                move = sum(w(n) * abs(math.degrees(q[n] - now[n])) for n in q)
                size = abs(f) + 1.5 * abs(la) + abs(r)
                if move > 0.05:
                    out.append((move + 0.3 * size, (f, la, r), q))
    out.sort(key=lambda c: c[0])
    return out


def guard(ctx, side: str, margin: float = 0.010, bodies=GUARD_BODIES) -> list:
    """armguard's KeepOut widened to the thighs (a guard-on run moved the wedge to forearm-on-thigh, 248 N)."""
    return AG.trunk_guard(ctx, side, margin, bodies=bodies)


def gap_mm(ctx, side: str, q: dict | None = None) -> float:
    """min(upper arm, forearm) exact distance to trunk + thighs, mm, at the private model's pose (or at knot q over the
    commanded posture)."""
    k = ctx.kin
    if q is not None:
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.set_commanded(q)
        k._fk()
    r = PS.score(ctx, side)
    return float(min(r["up_mm"], r["fa_mm"]))


def _swivel_seeds(ctx, side: str, n: int) -> list:
    """Elbow-swivel seeds: shoulder abduction at fractions of its range (None = the warm start as it is)."""
    name = f"{side}_shoulder_abd"
    rng = ctx.info.get("actuator_ranges")
    if n <= 0 or rng is None or name not in ctx.cmd.index:
        return [None]
    lo, hi = (float(x) for x in rng[ctx.cmd.index[name]])
    return [None] + [{name: lo + f * (hi - lo)} for f in np.linspace(0.25, 0.75, n)]


def search(ctx, side: str, poses, hand_q=None, *, ko=None, margin: float = 0.010, tol: float = 0.002, flex=FLEX, lat=LAT,
           rot=ROT, home: dict | None = None, swivel: int = 2, key: int = -1, solve_kw: dict | None = None,
           verbose: bool = False) -> dict:
    """One trunk posture + arm-only knots for `poses` (a phase's wrist poses), wedge-free. key = index of the pose solved
    first (default the last = the goal; the others are seeded from it). Returns {"ok", "deg" (flex, lat, rot) | None,
    "trunk" {joint: rad}, "knots" [{arm + trunk joint: rad}], "err_mm" [..], "gap_mm" [..], "tried"}; ok False = the
    least-bad candidate (change the pose family)."""
    k = ctx.kin
    poses = list(poses)
    hqs = hand_q if isinstance(hand_q, (list, tuple)) else [hand_q] * len(poses)
    kos = guard(ctx, side, margin) + [x for x in (ko or []) if getattr(x, "name", "") != AG.NAME]
    arm = [n for n in k.actuator_names if n.startswith(side + "_") and not any(h in n for h in _HAND)]
    order = [key % len(poses)] + [i for i in range(len(poses)) if i != key % len(poses)]
    skw = dict(iters=200, w_center=3e-3, err="final", **(solve_kw or {}))
    best, tried = None, 0
    for cost, deg, tq in candidates(ctx, flex, lat, rot, home):
        tried += 1
        res = None
        for seed in _swivel_seeds(ctx, side, swivel):
            knots, errs, gaps, q0 = [None] * len(poses), [0.0] * len(poses), [0.0] * len(poses), None
            for j, i in enumerate(order):
                k.sync(ctx.obs["mj_qpos"])
                k.set_commanded(ctx.cmd.targets)
                k.set_commanded(tq)
                if j == 0 and seed:
                    k.set_commanded(seed)
                elif j > 0:
                    k.set_commanded(q0)
                sol = k.solve(side, poses[i], trunk=False, keep_out=kos, hand_q=hqs[i], restarts=(j == 0 and seed is None), **skw)
                errs[i] = 1e3 * float(sol.pos_err_m)
                gaps[i] = gap_mm(ctx, side)
                knots[i] = {**tq, **{n: float(sol.targets[n]) for n in arm if n in sol.targets}}
                if j == 0:
                    q0 = {n: knots[i][n] for n in arm if n in knots[i]}
            bad = max(max(errs) - 1e3 * tol, 0.0) + 2.0 * max(1e3 * margin - 1.0 - min(gaps), 0.0)
            r = {"ok": bad == 0.0, "deg": deg, "trunk": tq, "knots": knots, "err_mm": [round(e, 1) for e in errs],
                 "gap_mm": [round(g, 1) for g in gaps], "bad": bad, "cost": cost}
            if res is None or (r["bad"], -min(gaps)) < (res["bad"], -min(res["gap_mm"])):
                res = r
            if r["ok"]:
                break
        if verbose:
            print("LR", side, deg, "err", res["err_mm"], "gap", res["gap_mm"], "ok", res["ok"], flush=True)
        if best is None or res["bad"] < best["bad"]:
            best = res
        if res["ok"]:
            break
    k.sync(ctx.obs["mj_qpos"])
    best["tried"] = tried
    return best


def attach(pp, *, margin: float = 0.010, tol: float = 0.002, flex=FLEX, lat=LAT, rot=ROT, pick=(0, 1), place=(3, 4),
           home: dict | None = None, guard_step: bool = True, max_tries: int = 40, give_up=(4, 40.0), verbose: bool = False):
    """Make a trunk_hold PinchPickPlace / HoldPP choose its two held trunk postures by the wedge-free search (form A in
    the module docstring). pick / place = the knot indices (pre, grasp, mid, hover, down, retreat) each posture must
    serve. give_up (n, mm): stop after n postures when the best is still > mm out (a hopeless grasp candidate). guard_step: keep the trunk + thigh guard on every plan-time solve of this step. Returns pp."""
    if getattr(pp, "_th", None) is None:
        raise ValueError("leanreach.attach needs a skill built with trunk_hold={...}")
    orig_plan, side = pp._hold_plan, pp.side

    def plan(ctx, poses, hqs):
        th = pp._th
        given = {w: th.get(w) for w in ("pick", "place")}
        found, fall, n = {"pick": None, "place": None}, {"pick": None, "place": None}, 0
        cands = candidates(ctx, flex, lat, rot, home if home is not None else ctx.blackboard.get("pp_trunk_home"))
        for cost, deg, tq in cands[:max_tries]:
            n += 1
            th["pick"], th["place"] = dict(tq), dict(tq)
            out, bad, err, hold = orig_plan(ctx, poses, hqs)
            errs = [float(e[1]) for e in pp._errs]
            gaps = [gap_mm(ctx, side, q) for q in out]
            for w, idx in (("pick", pick), ("place", place)):
                if found[w] is not None:
                    continue
                e, g = max(errs[i] for i in idx), min(gaps[i] for i in idx)
                b = max(e - 1e3 * tol, 0.0) + 2.0 * max(1e3 * margin - 1.0 - g, 0.0)
                rec = {"deg": deg, "q": dict(tq), "err_mm": round(e, 1), "gap_mm": round(g, 1), "bad": b}
                if verbose:
                    print("LR", side, w, deg, "err", rec["err_mm"], "gap", rec["gap_mm"], flush=True)
                if b == 0.0:
                    found[w] = rec
                elif fall[w] is None or b < fall[w]["bad"]:
                    fall[w] = rec
            if all(found.values()):
                break
            if n >= give_up[0] and min((fall[w] or {"bad": 0.0})["bad"] for w in fall if found[w] is None) > give_up[1]:
                break                                   # this grasp candidate (flip / side) is far out on every posture
        sel = {w: found[w] or fall[w] for w in ("pick", "place")}
        th["pick"], th["place"] = dict(sel["pick"]["q"]), dict(sel["place"]["q"])
        res = orig_plan(ctx, poses, hqs)
        gaps = [round(gap_mm(ctx, side, q), 1) for q in res[0]]
        ctx.kin.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="leanreach", event="plan", side=side, tried=n, ok={w: found[w] is not None for w in sel},
                 pick_deg=sel["pick"]["deg"], place_deg=sel["place"]["deg"], knots=pp._errs, gap_mm=gaps)
        if verbose:
            print("LR plan", side, {w: (sel[w]["deg"], found[w] is not None) for w in sel}, "knots", pp._errs, "gaps", gaps, flush=True)
        th["pick"], th["place"] = given["pick"], given["place"]        # a later start() searches again
        pp.lean = {"pick": sel["pick"], "place": sel["place"], "tried": n}
        return res

    pp._hold_plan = plan
    if guard_step:
        def wrap(fn):
            def run(ctx):
                if getattr(ctx.kin, "_armguard_off", None):
                    return fn(ctx)
                off = AG.install(ctx, margin=margin, bodies=GUARD_BODIES)
                try:
                    return fn(ctx)
                finally:
                    off()
            return run
        pp.start, pp.step, pp.stop = wrap(pp.start), wrap(pp.step), wrap(pp.stop)
    return pp
