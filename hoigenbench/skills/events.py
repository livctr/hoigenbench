"""Predicates on the context, for step triggers, `until` conditions and failure detection.

All are functions `(ctx) -> bool` or builders returning one. They read `ctx.scene` (updated from obs) and
`ctx.obs["extra"]`. `held_for(pred, s)` makes a predicate that is true once `pred` has been true for `s` seconds in
a row (the rubric's "held >= 0.2 s" events use the same idea; keep the thresholds here at the rubric's: hand-link
force 0.5 N).

    grasp_cyl("L", "bottle", max_gap_deg=180)     palm + thumb + >= 2 long fingers on the object, gap rule
    grasp_tripod("R", "cap")                       thumb, index and middle tips on the object, nothing else
    touching("RightHand", "cup", 0.5)              any link with that prefix presses the object
    lifted("bottle", dz=0.03)                      base above its support by dz and no support contact
    stationary("cap", v=0.01, w=0.1)
    thread_engaged() / thread_free() / thread_angle_deg() / cap_seated(tol_m=0.0015)
    fill_at("cup", 0.75)                           fill fraction reached (scene.fill_fraction)
    pour_stalled(window_s=1.0)                     particle count in the target not changing
    timeout(s) / after(t_abs)
"""
from __future__ import annotations

from typing import Callable

from .context import SkillContext, Predicate

LONG = ("Index", "Middle", "Ring", "Pinky")
SIDE_LINK = {"L": "Left", "R": "Right"}


def touching(prefix: str, obj: str, min_N: float = 0.5) -> Predicate:
    return lambda ctx: bool(ctx.scene.touching(prefix, obj, min_N))


def _azimuths(ctx: SkillContext, prefix: str, obj: str, min_N: float = 0.5):
    """Azimuths (deg) of the hand's contact points on `obj` around its axis (0 = world +x projected off the axis)."""
    import numpy as np
    o = ctx.scene.obj(obj)
    ax = o.axis
    ex = np.array([1.0, 0.0, 0.0]) - ax * ax[0]
    if np.linalg.norm(ex) < 1e-6:
        ex = np.array([0.0, 1.0, 0.0]) - ax * ax[1]
    ex /= np.linalg.norm(ex)
    ey = np.cross(ax, ex)
    out = []
    for c in ctx.scene.contacts:
        a, b = c["a"], c["b"]
        link = a if b == obj else b if a == obj else None
        if link is None or not link.startswith(prefix) or c["force"] < min_N:
            continue
        r = np.asarray(c["point"], float) - o.base
        r = r - ax * (r @ ax)
        out.append(float(np.degrees(np.arctan2(r @ ey, r @ ex))) % 360.0)
    return out


def max_gap_deg(azimuths) -> float:
    if not azimuths:
        return 360.0
    a = sorted(azimuths)
    gaps = [b - x for x, b in zip(a, a[1:])] + [a[0] + 360.0 - a[-1]]
    return max(gaps)


def grasp_cyl(side: str, obj: str, max_gap_deg_: float = 200.0, min_long: int = 2) -> Predicate:
    """Cylindrical grasp as the rubric's cyl predicate counts it (hoigenbench/rubric/grasp.py): palm + thumb + >=
    min_long long fingers on the object, and the contact azimuths round the object's axis leave no gap larger than
    max_gap_deg_ (the rubric's calibrated 200 deg)."""
    S = SIDE_LINK[side]

    def pred(ctx: SkillContext) -> bool:
        links = ctx.scene.touching(f"{S}Hand", obj)
        palm = f"{S}Hand" in links
        thumb = any(l.startswith(f"{S}HandThumb") for l in links)
        longs = {f for f in LONG if any(l.startswith(f"{S}Hand{f}") for l in links)}
        if not (palm and thumb and len(longs) >= min_long):
            return False
        return max_gap_deg(_azimuths(ctx, f"{S}Hand", obj)) <= max_gap_deg_
    return pred


def grasp_tripod(side: str, obj: str) -> Predicate:
    S = SIDE_LINK[side]
    tips = {f"{S}HandThumb3", f"{S}HandIndex4", f"{S}HandMiddle4"}

    def pred(ctx: SkillContext) -> bool:
        links = set(ctx.scene.touching(f"{S}Hand", obj))
        return tips <= links and not (links - tips)
    return pred


def lifted(obj: str, dz: float = 0.03) -> Predicate:
    def pred(ctx: SkillContext) -> bool:
        o = ctx.scene.obj(obj)
        return o.pos[2] - ctx.scene.support_z(o.pos[:2]) >= dz and ctx.scene.contact_force(obj, "table") == 0.0
    return pred


def stationary(obj: str, v: float = 0.01, w: float = 0.1) -> Predicate:
    import numpy as np

    def pred(ctx: SkillContext) -> bool:
        o = ctx.scene.obj(obj)
        return float(np.linalg.norm(o.vel[:3])) < v and float(np.linalg.norm(o.vel[3:])) < w
    return pred


def thread_engaged() -> Predicate:
    return lambda ctx: bool(ctx.obs["extra"].get("cap_thread_engaged", False))


def thread_free() -> Predicate:
    return lambda ctx: not ctx.obs["extra"].get("cap_thread_engaged", True)


def thread_angle_deg(ctx: SkillContext) -> float:
    import math
    return math.degrees(float(ctx.obs["extra"].get("cap_thread_angle", 0.0)))


def cap_seated(tol_m: float | None = None) -> Predicate:
    """The threaded cap is engaged and within tol_m of its seated height. tol_m None: min(1.5 mm, 10 % of the thread
    travel h_free - h_seat), the rubric's E14 tolerance (0.35 mm with this scene's 3.2 mm pitch; 1.5 mm
    fires ~170 deg before the seat). h_seat / h_free are read from whichever object carries them (constants.objects.cap
    in drink_water; an earlier version read objects.bottle, which has none, so this was always False). NOTE: true at
    the START of an episode (the cap begins seated): gate it on the re-screw having happened."""
    def pred(ctx: SkillContext) -> bool:
        e = ctx.obs["extra"]
        objs = ctx.scene.constants.get("objects") or {}
        c = next((v for v in objs.values() if isinstance(v, dict) and "h_seat" in v), None)
        if c is None or "cap_thread_h" not in e:
            return False
        h_seat = float(c["h_seat"])
        tol = tol_m if tol_m is not None else min(0.0015, 0.1 * (float(c.get("h_free", h_seat + 0.015)) - h_seat))
        h = float(e["cap_thread_h"])
        h = h * 1e-3 if h > 1.0 else h                     # obs extra reports mm (184.0), the constants m (0.184)
        return bool(e.get("cap_thread_engaged")) and abs(h - h_seat) <= tol
    return pred


def fill_at(container: str, fraction: float) -> Predicate:
    return lambda ctx: ctx.scene.fill_fraction(container) >= fraction


def held_for(pred: Predicate, seconds: float) -> Predicate:
    state = {"since": None}

    def wrapped(ctx: SkillContext) -> bool:
        if pred(ctx):
            if state["since"] is None:
                state["since"] = ctx.t
            return ctx.t - state["since"] >= seconds
        state["since"] = None
        return False
    return wrapped


def timeout(seconds: float) -> Predicate:
    state = {"t0": None}

    def pred(ctx: SkillContext) -> bool:
        if state["t0"] is None:
            state["t0"] = ctx.t
        return ctx.t - state["t0"] >= seconds
    return pred


def all_of(*preds: Predicate) -> Predicate:
    return lambda ctx: all(p(ctx) for p in preds)


def any_of(*preds: Predicate) -> Predicate:
    return lambda ctx: any(p(ctx) for p in preds)


def negate(pred: Predicate) -> Predicate:
    return lambda ctx: not pred(ctx)


# ---- outcome predicates for Step(expect=...): read obs only ---------------------------------------------------------
def near(obj: str, goal, tol_m: float = 0.02, z: bool = False) -> Predicate:
    """`obj`'s position within tol_m of `goal` (a point, or callable(ctx) -> point, evaluated when checked); xy only
    unless z. For "it was set down where it was meant to be"."""
    import numpy as np

    def pred(ctx: SkillContext) -> bool:
        g = np.asarray(goal(ctx) if callable(goal) else goal, float)
        p = np.asarray(ctx.scene.obj(obj).pos, float)
        n = 3 if (z and len(g) >= 3) else 2
        return float(np.linalg.norm(p[:n] - g[:n])) <= tol_m
    return pred


def in_hand(side: str, obj: str, min_N: float = 0.2, dz: float = 0.01) -> Predicate:
    """`obj` is carried: the side's hand presses on it (>= min_N) and it is >= dz above its support with no table
    contact. For "the grasp took" right after a lift."""
    hand = "RightHand" if side == "R" else "LeftHand"
    t, lf = touching(hand, obj, min_N), lifted(obj, dz)
    return lambda ctx: bool(t(ctx)) and bool(lf(ctx))
