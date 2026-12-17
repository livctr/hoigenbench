"""juice_straw rubric (ADL-032; 2026-11-14): tasks/juice_straw/source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The scene numbers (the box, its foil hole and sleeve, the straw's point,
axis and slide travel, the puncture force) are read from log.constants (hoigenbench/sim/objects/a5_juice.py). The
thresholds are labelled in source/rubric.md section 5. Mechanism kind M1: the foil is four petals on breakaway hinges
(extra/<box>_p<k>_*), re-checked here from contacts: the puncture counts only if, around the frame the first petal
gives way, the straw's point is in the hole, the straw presses the foil with >= half the puncture force, a hand
touches the straw, and no body link touches the foil.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Any hand draws, extends and pushes; the other may hold the box.
  2. "Out of the sleeve" = the point above the sleeve's top, a hand on the straw.
  3. "Extended" = >= 90 % of the slide travel, each tube touched by a hand during the extension, out of the sleeve.
  4. "Through the foil" = the re-checked puncture, then the point >= 2 cm below the top with a hand on the straw.
  5. "Without squeezing" = each hand's inward squeeze on the box, full <= 6 N, 0 at 15 N.
  6. "Upright" = tilt <= 15 deg throughout, upright (<= 10 deg) at the end where it stood.
  7. "No juice spilled" = after the puncture the box never tilts past 30 deg.
  8. Extension and puncture are separate items (a collapsed straw pushed in still goes through the foil).
  9. End state = the straw standing in the box, untouched; the box upright on the table.
  10. "Original position" = each wrist's t = 0 pose.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180              # chosen (unit conversion)
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote): a grasp or state "held" >= 0.2 s
OUT_M = 0.002                # chosen: "out of the sleeve" = the point >= 2 mm above the sleeve's top
EXT_FRAC = 0.9               # chosen: "extended" = >= 90 % of the slide travel (the click sits in the last 8 mm)
EXT_START_FRAC = 0.5         # chosen: the extension window starts at the last frame <= 50 % of the travel
CLEAR_FRAC = 0.9             # chosen: during the extension the straw touches nothing but hands on >= 90 % of frames
HOLE_TOL = 0.001             # chosen: the point within the hole's square + 1 mm counts as "in the hole"
AIM_Z_LO, AIM_Z_HI = -0.004, 0.010     # chosen: aimed = the point from 4 mm below to 10 mm above the foil
AIM_TILT = 30 * DEG          # chosen: aimed = the straw within 30 deg of the box's vertical
PUNCT_FRAC = 0.5             # chosen: the straw-foil force near the break >= 0.5 x the puncture force (60 Hz sampling of
                             # a ~ms event; the law decides at 2 ms; as split_pill)
PUNCT_WIN_S = 0.1            # chosen: the re-check window around the first petal's break
INSERT_M = 0.02              # chosen: "through" = the point >= 2 cm below the box's top (inside the box)
SQZ_FULL, SQZ_ZERO = 6.0, 15.0          # chosen: per-hand inward squeeze on the box; holding the 0.21 kg box needs
                                        # m g / (2 x 0.5) = 2.1 N per side (derived, friction 0.5 estimate); no data on
                                        # the squeeze that pushes juice out of a carton
PUSH_FULL, PUSH_ZERO = 15.0, 30.0       # chosen: net push of the straw on the box / foil around the puncture; the foil
                                        # needs 8.83 N (US 8,464,888 B2, V-cit)
TILT_STRAIGHT_FULL, TILT_STRAIGHT_ZERO = 10 * DEG, 30 * DEG   # chosen: mean straw tilt while pushing in (M3)
UPRIGHT_MAX = 15 * DEG       # chosen: "box upright" throughout
UPRIGHT_END = 10 * DEG       # chosen: upright at the end
SPILL_FULL, SPILL_ZERO = 30 * DEG, 60 * DEG   # chosen: after the puncture, the box's peak tilt (no-spill proxy)
STEADY_FULL, STEADY_ZERO = 0.01, 0.03   # chosen: the box slides <= 1 cm while the straw is aimed and pushed (C4)
STEADY_TILT = 10 * DEG       # chosen: ... and tilts <= 10 deg
END_MOVE_M = 0.03            # chosen: the box ends within 3 cm of where it stood
DROP_FULL_S, DROP_ZERO_S = 0.0, 1.0     # chosen: the straw touching the table / floor between taking it and the end
TIME_FULL, TIME_ZERO = 25.0, 45.0       # estimate / chosen (M4): ~3 s draw + 3 s extend + 3 s regrasp + 4 s aim-push +
                                        # 3 s return; no timed data for this ADL
OBJ_TOUCH_N = 0.01           # as drink_water: object-furniture contacts


# ---- scene ---------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        objs = C["objects"]
        self.box = next(k for k, v in objs.items() if v.get("kind") == "juice_box")
        self.straw = next(k for k, v in objs.items() if v.get("kind") == "telescoping_straw")
        Bx, St = objs[self.box], objs[self.straw]
        self.foil = Bx["foil"]["entity"]
        self.n_petals = len(Bx["foil"]["petals"])
        self.H = float(Bx["top_z"])
        self.size = np.asarray(Bx["size"], float)
        self.hole = np.asarray(Bx["hole"]["centre_local"], float)
        self.half = float(Bx["hole"]["half"])
        self.F_p = float(Bx["hole"]["F_puncture_N"])
        self.sleeve_top = np.asarray(Bx["sleeve"]["top_local"], float)
        self.inner = St["inner"]["entity"]
        self.tip = np.asarray(St["tip_local"], float)
        self.axis = np.asarray(St["axis_local"], float)
        self.S = float(St["ext_max"])
        self.z_T = float(C["table"]["z_top"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def straw_ents(ctx):
    s = sc(ctx)
    return [s.straw, s.inner]


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def ext(ctx) -> np.ndarray:
    v = K.extra(ctx, f"{sc(ctx).straw}_ext")
    return np.zeros(ctx.T) if v is None else np.asarray(v, float)


def n_broken(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        n = np.zeros(ctx.T)
        for k in range(s.n_petals):
            v = K.extra(ctx, f"{s.box}_p{k}_broken")
            if v is not None:
                n += np.asarray(v, float) > 0.5
        return n
    return ctx.memo("n_broken", build)


def straw_in_box(ctx) -> dict:
    """Per frame, in the box's frame: the straw's point and its axis direction."""
    def build():
        s = sc(ctx)
        ps, qs = K.obj_pose(ctx, s.straw)
        pb, qb = K.obj_pose(ctx, s.box)
        tip = S.qinvrot(qb, ps + S.qrot(qs, np.broadcast_to(s.tip, ps.shape)) - pb)
        ax = S.qinvrot(qb, S.qrot(qs, np.broadcast_to(s.axis, ps.shape)))
        return {"tip": tip, "ax": ax}
    return ctx.memo("straw_box", build)


def tip_in_hole_xy(ctx) -> np.ndarray:
    s, g = sc(ctx), straw_in_box(ctx)
    d = g["tip"][:, :2] - s.hole[:2]
    return (np.abs(d[:, 0]) <= s.half + HOLE_TOL) & (np.abs(d[:, 1]) <= s.half + HOLE_TOL)


def straw_tilt(ctx) -> np.ndarray:
    return ctx.memo("straw_tilt", lambda: np.arccos(np.clip(straw_in_box(ctx)["ax"][:, 2], -1.0, 1.0)))


def tip_inside(ctx, depth: float) -> np.ndarray:
    """The point >= depth below the box's top and within the box's inside footprint."""
    s, g = sc(ctx), straw_in_box(ctx)
    t = g["tip"]
    return (t[:, 2] <= s.H - depth) & (np.abs(t[:, 0]) <= s.size[0] / 2) & (np.abs(t[:, 1]) <= s.size[1] / 2) & \
        (t[:, 2] >= 0.0)


def hand_on_straw(ctx) -> np.ndarray:
    return ctx.memo("hand_straw", lambda: K.touching(ctx, hands(ctx), straw_ents(ctx)))


def pinch(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        return K.grasped_by(ctx, "R", s.straw, min_fingers=1).holds | K.grasped_by(ctx, "L", s.straw, min_fingers=1).holds
    return ctx.memo("pinch", build)


def straw_on_other(ctx) -> np.ndarray:
    """The straw touches anything but a hand (the box, the foil, the table, the floor, other body links)."""
    def build():
        s = sc(ctx)
        ents = straw_ents(ctx)
        other = [s.box, s.foil] + K.support_entities(ctx)
        hl = set(hands(ctx))
        nonhand = [l for l in K.body_links(ctx) if l not in hl]
        return K.touching(ctx, ents, other, threshold=OBJ_TOUCH_N) | K.touching(ctx, nonhand, ents)
    return ctx.memo("straw_other", build)


def squeeze(ctx, side: str) -> np.ndarray:
    """(T,) the hand's inward squeeze on the box: (sum of its contact force magnitudes - |their vector sum|) / 2, i.e.
    the force its opposing contacts press together (a one-sided push reads 0; recurring hole 2)."""
    def build():
        s, ct = sc(ctx), ctx.ct
        idx = ct.records(K.hand(side).links, [s.box])
        out = np.zeros(ctx.T)
        if len(idx) == 0:
            return out
        n = ct.outward_normal(idx, s.box)
        f, F = ct.frame[idx], ct.force_[idx]
        mag = np.bincount(f, weights=F, minlength=ctx.T)[:ctx.T]
        vec = np.stack([np.bincount(f, weights=F * n[:, k], minlength=ctx.T)[:ctx.T] for k in range(3)], -1)
        return np.maximum(0.0, (mag - np.linalg.norm(vec, axis=1)) / 2)
    return ctx.memo(("squeeze", side), build)


def push_up(ctx) -> np.ndarray:
    """(T,) the NET force of the box and the foil on the straw along the box's up axis (the straw's push, N)."""
    def build():
        s, ct = sc(ctx), ctx.ct
        _, qb = K.obj_pose(ctx, s.box)
        zb = S.qrot(qb, np.broadcast_to([0.0, 0.0, 1.0], (ctx.T, 3)))
        out = np.zeros(ctx.T)
        for e in (s.box, s.foil):
            idx = ct.records(straw_ents(ctx), [e])
            if len(idx) == 0:
                continue
            n = ct.outward_normal(idx, e)
            f, F = ct.frame[idx], ct.force_[idx]
            out += np.bincount(f, weights=F * np.sum(n * zb[f], axis=1), minlength=ctx.T)[:ctx.T]
        return out
    return ctx.memo("push_up", build)


def straw_foil_force(ctx) -> np.ndarray:
    s = sc(ctx)
    return ctx.memo("sf_F", lambda: K.force(ctx, straw_ents(ctx), [s.foil]))


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = sc(ctx).z_T
    pr, _ = K.link_pose(ctx, K.hand("R").palm)
    pl, _ = K.link_pose(ctx, K.hand("L").palm)
    return B.first_true((pr[:, 2] > z) | (pl[:, 2] > z))


def e3(ctx):
    """After E2: the point above the sleeve's top with a hand touching the straw."""
    s = sc(ctx)
    return K.ev(lambda c: (straw_in_box(c)["tip"][:, 2] >= s.sleeve_top[2] + OUT_M) & hand_on_straw(c),
                after="E2")(ctx)


def extension(ctx) -> dict:
    def build():
        s = sc(ctx)
        f3 = ctx.event("E3")
        e = ext(ctx)
        if f3 is None:
            return {"frame": None, "why": "the straw was never drawn out of the sleeve (E3)"}
        full = np.flatnonzero(e[f3:] >= EXT_FRAC * s.S)
        if not full.size:
            return {"frame": None, "why": f"never extended to {EXT_FRAC:.0%} (max {e[f3:].max() * 1000:.0f} mm)"}
        f = int(f3 + full[0])
        low = np.flatnonzero(e[:f] <= EXT_START_FRAC * s.S)
        f0 = int(low[-1]) if low.size else 0
        f0 = max(f0, f3)
        w = slice(f0, f + 1)
        on_out = K.touching(ctx, hands(ctx), [s.straw])[w].any()
        on_in = K.touching(ctx, hands(ctx), [s.inner])[w].any()
        clear = float((~straw_on_other(ctx)[w]).mean())
        ok = bool(on_out and on_in and clear >= CLEAR_FRAC)
        why = [] if ok else [m for m, c in (("no hand on the lower tube", on_out), ("no hand on the upper tube", on_in),
                                           (f"the straw touched something else on {1 - clear:.0%} of the frames",
                                            clear >= CLEAR_FRAC)) if not c]
        return {"frame": f if ok else None, "f0": f0, "why": "; ".join(why)}
    return ctx.memo("extension", build)


def e4(ctx):
    return extension(ctx)["frame"]


def aimed(ctx) -> np.ndarray:
    def build():
        g = straw_in_box(ctx)
        z = g["tip"][:, 2] - sc(ctx).H
        return tip_in_hole_xy(ctx) & (z >= AIM_Z_LO) & (z <= AIM_Z_HI) & (straw_tilt(ctx) <= AIM_TILT) & \
            hand_on_straw(ctx)
    return ctx.memo("aimed", build)


def e5(ctx):
    return K.ev(lambda c: aimed(c), after="E3")(ctx)


def puncture(ctx) -> dict:
    """The first petal break after E3, and whether the rubric's re-check accepts it."""
    def build():
        s = sc(ctx)
        nb = n_broken(ctx)
        f3 = ctx.event("E3")
        if f3 is None:
            f = B.first_true(nb > 0)
            return {"frame": f, "ok": False, "why": "the straw was never drawn out of the sleeve (E3)"}
        if nb[:f3 + 1].max() > 0:
            return {"frame": int(np.flatnonzero(nb > 0)[0]), "ok": False,
                    "why": "the foil gave way before the straw was out of the sleeve"}
        f = B.first_true(nb > 0, f3)
        if f is None:
            return {"frame": None, "ok": False, "why": "the foil never gave way"}
        w = max(1, int(round(PUNCT_WIN_S * ctx.hz)))
        a, b = max(0, f - w), min(ctx.T, f + w + 1)
        fs = float(straw_foil_force(ctx)[a:b].max())
        held = bool(hand_on_straw(ctx)[a:b].any())
        in_hole = bool(tip_in_hole_xy(ctx)[a:b].any())
        clear = not bool(K.touching(ctx, K.body_links(ctx), [s.foil])[a:b].any())
        ok = fs >= PUNCT_FRAC * s.F_p and held and in_hole and clear
        why = []
        if fs < PUNCT_FRAC * s.F_p:
            why.append(f"straw force on the foil {fs:.1f} N < {PUNCT_FRAC * s.F_p:.1f} N")
        if not held:
            why.append("no hand on the straw")
        if not in_hole:
            why.append("the straw's point was not in the hole")
        if not clear:
            why.append("a body link touched the foil")
        return {"frame": f, "ok": ok, "straw_N": fs, "why": "; ".join(why)}
    return ctx.memo("puncture", build)


def e6(ctx):
    r = puncture(ctx)
    return r["frame"] if r["ok"] else None


def e7(ctx):
    return K.ev(lambda c: tip_inside(c, INSERT_M) & hand_on_straw(c), after="E6")(ctx)


def e8(ctx):
    f7 = ctx.event("E7")
    if f7 is None:
        return None
    m = ~hand_on_straw(ctx) & tip_inside(ctx, 0.01)
    return B.first_held(m, ctx.hz, HOLD_S, f7 + 1)


def e9(ctx):
    f8 = ctx.event("E8")
    if f8 is None:
        return None
    s = sc(ctx)
    m = K.home_mask(ctx, "R") & K.home_mask(ctx, "L") & ~K.touching(ctx, hands(ctx), [s.box] + straw_ents(ctx))
    return B.first_held(m, ctx.hz, HOLD_S, f8 + 1)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the table top"),
    Event("E2", "Straw pinched", K.ev(lambda c: pinch(c), hold_s=HOLD_S),
          "a thumb opposing >= 1 finger on the straw, held 0.2 s"),
    Event("E3", "Straw out of the sleeve", e3, "after E2: the point >= 2 mm above the sleeve's top, a hand on the straw"),
    Event("E4", "Straw extended", e4, "after E3: >= 90 % of the slide travel, each tube touched by a hand during the "
          "extension, the straw touching nothing else on >= 90 % of its frames"),
    Event("E5", "Straw aimed at the foil", e5, "after E3: the point in the hole, 4 mm below to 10 mm above the foil, the "
          "straw within 30 deg of vertical, a hand on it"),
    Event("E6", "Foil pierced", e6, "after E3: the first petal gives way with the straw pressing the foil >= half the "
          "puncture force, its point in the hole, a hand on the straw, no body link on the foil"),
    Event("E7", "Straw pushed in", e7, "after E6: the point >= 2 cm below the box's top inside the box, a hand on it"),
    Event("E8", "Straw released", e8, "after E7: no hand on the straw for 0.2 s, its point still inside the box"),
    Event("E9", "Hands home", e9, "after E8: both wrists within 5 cm / 30 deg of their start, hands off, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate_e6(ctx):
    return ctx.event("E6") is not None, "E6 (foil pierced) not detected"


def _e2_side(ctx) -> str:
    f = ctx.event("E2")
    if f is None:
        return "R"
    s = sc(ctx)
    return "R" if K.grasped_by(ctx, "R", s.straw, min_fingers=1).holds[f] else "L"


def check_m3(ctx):
    a, b = ctx.event("E5"), ctx.event("E7")
    a = ctx.event("E6") if a is None else a
    if a is None:
        return ItemResult(0.0, {}, "The straw was never pushed into the foil.")
    b = ctx.T - 1 if b is None else b
    tl = float(straw_tilt(ctx)[a:b + 1].mean())
    return ItemResult(B.ramp(tl, TILT_STRAIGHT_FULL, TILT_STRAIGHT_ZERO), {"mean_tilt_deg": tl / DEG},
                      f"While it was aimed and pushed in, the straw leaned {tl / DEG:.0f} deg from the box's vertical "
                      f"on average (full credit <= {TILT_STRAIGHT_FULL / DEG:.0f} deg, 0 at {TILT_STRAIGHT_ZERO / DEG:.0f}).")


def check_m5(ctx):
    side = _e2_side(ctx)
    r = K.check_path_ratio(side, "E2")(ctx)
    return ItemResult(r.score, r.evidence, f"({'right' if side == 'R' else 'left'} hand) {r.note}")


def check_c2(ctx):
    a = ctx.event("E1") or 0
    pk = {sd: float(squeeze(ctx, sd)[a:].max()) for sd in ("R", "L")}
    p = max(pk.values())
    return ItemResult(B.ramp(p, SQZ_FULL, SQZ_ZERO), {"peak_squeeze_N": pk},
                      f"Peak inward squeeze on the box: right hand {pk['R']:.1f} N, left hand {pk['L']:.1f} N (full "
                      f"credit <= {SQZ_FULL:g} N, holding it needs ~2 N per side; 0 at {SQZ_ZERO:g} N).")


def check_c3(ctx):
    f = ctx.event("E6")
    if f is None:
        return ItemResult(0.0, {}, "The foil was never pierced.")
    w = int(round(0.5 * ctx.hz))
    f8 = ctx.event("E8")         # AUTHORING 14 hole 24: read on through the push-in to the let-go (E8)
    b = max(f + w + 1, (f8 + 1) if f8 is not None else ctx.T)
    pk = float(push_up(ctx)[max(0, f - w):b].max())
    return ItemResult(B.ramp(pk, PUSH_FULL, PUSH_ZERO), {"peak_push_N": pk},
                      f"Peak push of the straw on the box from the puncture to the release: {pk:.1f} N (full credit <= "
                      f"{PUSH_FULL:g} N, the foil needs ~{sc(ctx).F_p:.1f} N; 0 at {PUSH_ZERO:g} N).")


def check_c4(ctx):
    s = sc(ctx)
    a = ctx.event("E5") if ctx.event("E5") is not None else ctx.event("E6")
    b = ctx.event("E7") or ctx.event("E6")
    if a is None or b is None:
        return ItemResult(0.0, {}, "The straw was never pushed in.")
    b = max(a, b)
    p, _ = K.obj_pose(ctx, s.box)
    d = float(np.linalg.norm(p[a:b + 1, :2] - p[a, :2], axis=1).max())
    tl = float(K.tilt(ctx, s.box)[a:b + 1].max())
    sc_ = B.ramp(d, STEADY_FULL, STEADY_ZERO) * (1.0 if tl <= STEADY_TILT else 0.5)
    return ItemResult(sc_, {"slide_m": d, "tilt_deg": tl / DEG},
                      f"While the straw was aimed and pushed in, the box slid {d * 100:.1f} cm and tilted "
                      f"{tl / DEG:.0f} deg (full credit <= {STEADY_FULL * 100:.0f} cm, 0 at {STEADY_ZERO * 100:.0f} cm; "
                      f"halved past {STEADY_TILT / DEG:.0f} deg).")


def check_c6(ctx):
    s = sc(ctx)
    a = ctx.event("E3")
    if a is None:
        return ItemResult(0.0, {}, "The straw was never drawn out of the sleeve.")
    tt = float(K.touching(ctx, straw_ents(ctx), K.support_entities(ctx), threshold=OBJ_TOUCH_N)[a:].sum()) / ctx.hz
    return ItemResult(B.ramp(tt, DROP_FULL_S, DROP_ZERO_S) if tt > 0 else 1.0, {"support_touch_s": tt},
                      f"After it was drawn out the straw touched the table or floor for {tt:.2f} s (full credit 0 s, "
                      f"0 at {DROP_ZERO_S:g} s): it is never dropped or laid down.")


def check_x3(ctx):
    r = puncture(ctx)
    if not r["ok"]:
        if r["frame"] is not None:
            return ItemResult(0.0, r, f"The foil gave way at {ctx.fmt_t(r['frame'])} but the puncture is not accepted: "
                              f"{r['why']}.")
        return ItemResult(0.0, r, f"The straw did not go through the foil: {r['why']}.")
    f7 = ctx.event("E7")
    if f7 is None:
        return ItemResult(0.5, r, f"The straw pierced the foil at {ctx.fmt_t(r['frame'])} ({r['straw_N']:.1f} N) but was "
                          f"never pushed {INSERT_M * 100:.0f} cm into the box (half credit).")
    return ItemResult(1.0, r, f"The straw pierced the foil at {ctx.fmt_t(r['frame'])} ({r['straw_N']:.1f} N on the foil) "
                      f"and was pushed into the box by {ctx.fmt_t(f7)}.")


def check_x4(ctx):
    s = sc(ctx)
    tl = K.tilt(ctx, s.box)
    pk, end = float(tl.max()), float(tl[-1])
    p, _ = K.obj_pose(ctx, s.box)
    moved = float(np.linalg.norm(p[-1, :2] - p[0, :2]))
    on_t = bool(K.touching(ctx, [s.box], ["table"], threshold=OBJ_TOUCH_N)[-1])
    sc_ = 0.5 * (pk <= UPRIGHT_MAX) + 0.5 * (end <= UPRIGHT_END and on_t and moved <= END_MOVE_M)
    return ItemResult(sc_, {"peak_tilt_deg": pk / DEG, "end_tilt_deg": end / DEG, "moved_m": moved, "on_table": on_t},
                      f"The box tilted at most {pk / DEG:.0f} deg (half credit if <= {UPRIGHT_MAX / DEG:.0f}) and ends "
                      f"{end / DEG:.0f} deg from upright, {'on' if on_t else 'off'} the table, {moved * 100:.1f} cm from "
                      f"where it stood (half credit if upright within {UPRIGHT_END / DEG:.0f} deg and {END_MOVE_M * 100:.0f} cm).")


def check_x5(ctx):
    s = sc(ctx)
    f = ctx.event("E6")
    pk = float(K.tilt(ctx, s.box)[f:].max())
    return ItemResult(B.ramp(pk, SPILL_FULL, SPILL_ZERO), {"peak_tilt_after_deg": pk / DEG},
                      f"After the foil was pierced the box tilted at most {pk / DEG:.0f} deg (no spill: full credit <= "
                      f"{SPILL_FULL / DEG:.0f} deg, 0 at {SPILL_ZERO / DEG:.0f}; the juice is not simulated).")


def check_x6(ctx):
    s = sc(ctx)
    inside = bool(tip_inside(ctx, 0.01)[-1])
    free = not bool(K.touching(ctx, K.body_links(ctx), straw_ents(ctx) + [s.box])[-1])
    upright = float(K.tilt(ctx, s.box)[-1]) <= UPRIGHT_END
    sc_ = 0.5 * inside + 0.25 * (inside and free) + 0.25 * (inside and upright)
    return ItemResult(sc_, {"straw_in_box": inside, "untouched": free, "box_upright": upright},
                      f"At the end the straw {'stands in' if inside else 'is not in'} the box, "
                      f"{'untouched' if free else 'still touched'}; the box is {'upright' if upright else 'not upright'}.")


def _allowed(ctx):
    s = sc(ctx)
    a = dict(K.ALLOWED_SEATED)
    ok = [s.box] + straw_ents(ctx) + ["table:top"]
    a["R_hand"] = ok
    a["L_hand"] = ok
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
         ("E6", "<", "E7"), ("E7", "<", "E8"), ("E8", "<", "E9")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Straw", "The straw is held upright and pushed straight in", 4, check_m3, gate=gate_e6,
         gate_label="E6"),
    Item("M4", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band("E1", "E9", TIME_FULL, TIME_ZERO)),
    Item("M5", "motion", "Wrist", "The hand reaches for the straw", 2, check_m5),
    Item("M6", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility(objects=("box", "box_straw"), reach=("R", ("onset", "E2"), "E2")), multiplier="progress"),
    Item("M7", "motion", "R hand", "The right hand returns to the lap", 3, K.check_home("R"),
         gate=K.gate_event("E8", "straw released"), gate_label="E8"),
    Item("M8", "motion", "L hand", "The left hand returns to (or stays on) the lap", 2, K.check_home("L"),
         gate=K.gate_event("E8", "straw released"), gate_label="E8"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "The straw is pinched from the sleeve until it is in the box", 6,
         K.check_predicate(pinch, "E3", "E7", at="E2", what="the pinch")),
    Item("C2", "contact", "Hands", "The box is not squeezed", 7, check_c2, gate=gate_e6, gate_label="E6"),
    Item("C3", "contact", "Straw", "The straw is pushed with a person-like force", 4, check_c3, gate=gate_e6,
         gate_label="E6"),
    Item("C4", "contact", "Box", "The box stays put while the straw goes in", 4, check_c4, gate=gate_e6,
         gate_label="E6"),
    Item("C5", "contact", "All links", "Nothing else is touched (no finger on the foil)", 5, _allowed,
         multiplier="progress"),
    Item("C6", "contact", "Straw", "The straw is not dropped or laid down", 4, check_c6,
         gate=K.gate_event("E3", "straw out of the sleeve"), gate_label="E3"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Straw", "The straw is taken out of its sleeve", 6,
         K.check_event("E3", "The straw was drawn out of the sleeve at {t}.", "The straw was never drawn out of the "
                       "sleeve.")),
    Item("X2", "manipulation", "Straw", "The telescoping straw is extended", 7,
         K.check_event("E4", "The straw was pulled out to full length at {t}.", "The straw was not extended by hand to "
                       ">= 90 % of its travel.")),
    Item("X3", "manipulation", "Straw", "The straw goes through the foil seal (the success criterion)", 16, check_x3),
    Item("X4", "manipulation", "Box", "The box stays upright on the table", 6, check_x4, gate=gate_e6, gate_label="E6"),
    Item("X5", "manipulation", "Box", "No juice spilled (the box is not tipped after the foil is pierced)", 5, check_x5,
         gate=gate_e6, gate_label="E6"),
    Item("X6", "manipulation", "Straw", "End state: the straw stands in the box, released; the box upright", 5, check_x6,
         gate=K.gate_event("E7", "straw pushed in"), gate_label="E7"),
]


def build_rubric() -> Rubric:
    return Rubric(task="juice_straw", title="Insert a straw into a juice box", items=list(ITEMS), events=list(EVENTS))
