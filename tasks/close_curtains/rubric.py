"""close_curtains rubric (status draft since 2026-11-16, was pending_physics): source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Each panel's state from extra/<panel>_verts
(landmark "lead" = the leading-edge column); the window opening from constants["window"]. Cloth measures:
hoigenbench/taskkit/cloth.py. Judgment calls: source/rubric.md section 6.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.taskkit import cloth as CL
from hoigenbench.taskkit import rubric as K

PANELS = {"L": "curtain_l", "R": "curtain_r"}

HOLD_S = 0.2                 # chosen (as tv_remote)
LEAD_NEAR_M = 0.10           # chosen: a hold "at the leading edge" = its contact point within 10 cm of the lead column
MEET_M = 0.05                # chosen: a closed panel's leading edge (mean of the column) within 5 cm of the centre line
GAP_M = 0.03                 # chosen: the two leading edges at most 3 cm apart (overlap allowed)
COVER_MIN = 0.95             # chosen: >= 95 % of the window opening covered
COVER_ZERO = 0.80            # chosen: X4's graded coverage: 0 at 80 %
DEPTH_M = 0.15               # chosen: fabric counts as covering when its triangle lies <= 15 cm in front of the wall
RELEASE_S = 0.5              # chosen
SETTLE_V, SETTLE_S = 0.02, 0.5         # chosen
PULL_FULL, PULL_ZERO = 20.0, 40.0      # chosen: a curtain on rings slides with a few N (ring drag 0.5 N per ring, estimate)
TIME_FULL, TIME_ZERO = 10.0, 25.0      # chosen: a person closes both panels in ~3-5 s (estimate, no timed data)
SAMPLE_S = 0.25              # chosen
HELD_TRAVEL = 0.70           # chosen: >= 70 % of the leading edge's travel while a hand holds that panel
SMOOTH_FULL, SMOOTH_ZERO = -6.0, -12.0  # placeholder (taskkit check_smoothness defaults)


class Scene:
    def __init__(self, C):
        w = C["window"]
        self.win = np.asarray(w["polygon_xz"], float)
        self.cx = float(w.get("centre_x", self.win[:, 0].mean()))
        self.wall_y = float(w["wall_y"])
        self.ent = {s: C["objects"][p].get("entity", p) for s, p in PANELS.items()}
        self.lead = {s: CL.landmark_idx(C["objects"][p], "lead") for s, p in PANELS.items()}
        self.rings = {s: list(C["objects"][p].get("ring_entities", [])) for s, p in PANELS.items()}
        self.rod = C.get("rod", {}).get("entity", "rod")


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def lead_x(ctx, side) -> np.ndarray:
    """(T,) mean x of the panel's leading-edge column."""
    s = sc(ctx)
    return ctx.memo(("lead_x", side), lambda: CL.verts(ctx, PANELS[side])[:, s.lead[side], 0].mean(1))


def holds_panel(ctx, side_panel, hand=None) -> np.ndarray:
    s = sc(ctx)
    hands = [hand] if hand else ["R", "L"]
    m = np.zeros(ctx.T, bool)
    for h in hands:
        m |= CL.holds(ctx, h, s.ent[side_panel])
    return m


def holds_at_lead(ctx, side_panel, hand) -> np.ndarray:
    """(T,) hand `hand` holds panel `side_panel` within 10 cm of its leading edge."""
    def build():
        s = sc(ctx)
        H = K.hand(hand)
        h = CL.holds(ctx, hand, s.ent[side_panel])
        p = CL._mean_point(ctx, H.phalanges("thumb") + H.phalanges("index") + H.phalanges("middle"), s.ent[side_panel])
        V = CL.verts(ctx, PANELS[side_panel])[:, s.lead[side_panel]]
        d = np.linalg.norm(V - p[:, None, :], axis=-1).min(1)
        return h & np.where(np.isfinite(d), d <= LEAD_NEAR_M, False)
    return ctx.memo(("hold_lead", side_panel, hand), build)


def closed_mask(ctx, side) -> np.ndarray:
    s = sc(ctx)
    return ctx.memo(("closed", side), lambda: np.abs(lead_x(ctx, side) - s.cx) <= MEET_M)


def coverage_rows(ctx):
    def build():
        s = sc(ctx)
        VL, VR = CL.verts(ctx, PANELS["L"]), CL.verts(ctx, PANELS["R"])
        FL, FR = CL.faces(ctx, PANELS["L"]), CL.faces(ctx, PANELS["R"])
        F = np.concatenate([FL, FR + VL.shape[1]])
        fr = CL.sample_frames(ctx, SAMPLE_S)
        cov = np.zeros(len(fr))
        for j, f in enumerate(fr):
            V = np.concatenate([VL[f], VR[f]])
            cov[j] = CL.coverage(V, F, s.win, plane=CL.XZ,
                                 depth=(np.array([0, 1.0, 0]), s.wall_y - DEPTH_M, s.wall_y))["frac"]
        return fr, cov
    return ctx.memo("coverage", build)


def covered_mask(ctx) -> np.ndarray:
    fr, cov = coverage_rows(ctx)
    m = np.zeros(ctx.T, bool)
    m[fr[cov >= COVER_MIN]] = True
    return m


def hands_off(ctx) -> np.ndarray:
    s = sc(ctx)
    ents = [s.ent["L"], s.ent["R"]]
    return ctx.memo("off", lambda: ~ctx.ct.c(K.hand("R").links + K.hand("L").links, ents))


def held_travel_frac(ctx, side) -> np.ndarray:
    """(T,) fraction of the leading edge's travel so far that happened while a hand held that panel (a review fix: a
    brief grasp followed by an open-hand push must not count as closing it by the hands)."""
    def build():
        dx = np.abs(np.diff(lead_x(ctx, side), prepend=lead_x(ctx, side)[0]))
        h = holds_panel(ctx, side)
        tot = np.cumsum(dx)
        held = np.cumsum(dx * h)
        return np.where(tot > 1e-6, held / np.maximum(tot, 1e-12), 0.0)
    return ctx.memo(("held_travel", side), build)


def _after_hold(ctx, side, mask):
    """First frame of mask after the panel was held, with >= 70 % of the lead's travel done while held."""
    h = holds_panel(ctx, side)
    if not h.any():
        return None
    return B.first_true(mask & (np.cumsum(h) > 0) & (held_travel_frac(ctx, side) >= HELD_TRAVEL),
                        int(np.argmax(h)))


# ---- events --------------------------------------------------------------------------------------------------------
def e1(ctx):
    v = K.onset(ctx, "R", 0)
    w = K.onset(ctx, "L", 0)
    c = [x for x in (v, w) if x is not None]
    return min(c) if c else None


def e2(ctx):
    return B.first_held(holds_panel(ctx, "L"), ctx.hz, HOLD_S, 0)


def e3(ctx):
    return B.first_held(holds_panel(ctx, "R"), ctx.hz, HOLD_S, 0)


def e4(ctx):
    return _after_hold(ctx, "L", closed_mask(ctx, "L"))


def e5(ctx):
    return _after_hold(ctx, "R", closed_mask(ctx, "R"))


def e6(ctx):
    """Panels meet and cover the window: after E4 and E5, both closed, gap <= 3 cm, coverage >= 95 %."""
    f4, f5 = ctx.event("E4"), ctx.event("E5")
    if f4 is None or f5 is None:
        return None
    s = sc(ctx)
    gap = np.abs(lead_x(ctx, "R") - lead_x(ctx, "L"))
    # an overlap reads as a small or negative gap: left lead past the right lead is fine
    ok = closed_mask(ctx, "L") & closed_mask(ctx, "R") & ((gap <= GAP_M) | (lead_x(ctx, "L") >= lead_x(ctx, "R")))
    del s
    return B.first_true(ok & covered_mask(ctx), max(f4, f5))


def e7(ctx):
    return B.first_held(hands_off(ctx), ctx.hz, RELEASE_S, B.after(ctx.event("E6")))


def e8(ctx):
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), B.after(ctx.event("E7")))


# ---- items ---------------------------------------------------------------------------------------------------------
def check_lead_grasp(ctx) -> ItemResult:
    out = {}
    for side in ("L", "R"):
        m = holds_at_lead(ctx, side, "R") | holds_at_lead(ctx, side, "L")
        out[side] = bool(B.first_held(m, ctx.hz, HOLD_S, 0) is not None)
    return ItemResult(0.5 * out["L"] + 0.5 * out["R"], out,
                      f"Held at the leading edge (within {LEAD_NEAR_M * 100:.0f} cm): left panel "
                      f"{'yes' if out['L'] else 'no'}, right panel {'yes' if out['R'] else 'no'}.")


def check_two_hands(ctx) -> ItemResult:
    a = B.first_held(holds_panel(ctx, "L", "L"), ctx.hz, HOLD_S, 0) is not None
    b = B.first_held(holds_panel(ctx, "R", "R"), ctx.hz, HOLD_S, 0) is not None
    return ItemResult(float(a and b), {"left_hand_left_panel": a, "right_hand_right_panel": b},
                      f"Left hand on the left panel: {'yes' if a else 'no'}; right hand on the right panel: "
                      f"{'yes' if b else 'no'}.")


def check_pull(ctx) -> ItemResult:
    s = sc(ctx)
    ents = [s.ent["L"], s.ent["R"]] + s.rings["L"] + s.rings["R"]
    f = ctx.ct.force(K.hand("R").links + K.hand("L").links, ents)
    pk = float(f.max()) if len(f) else 0.0
    return ItemResult(B.ramp(pk, PULL_FULL, PULL_ZERO), {"peak_N": pk},
                      f"Peak hand force on the curtains: {pk:.1f} N (full credit <= {PULL_FULL:.0f} N, 0 at "
                      f"{PULL_ZERO:.0f} N).")


def check_closed(side):
    eid = "E4" if side == "L" else "E5"
    name = "left" if side == "L" else "right"

    def check(ctx):
        f = ctx.event(eid)
        if f is not None:
            return ItemResult(1.0, {eid: f}, f"The {name} panel's leading edge reached the middle at {ctx.fmt_t(f)}.")
        d = float(np.abs(lead_x(ctx, side) - sc(ctx).cx).min())
        return ItemResult(0.0, {"closest_m": d}, f"The {name} panel was never drawn to the middle by a hand (closest "
                                                 f"{d * 100:.0f} cm from the centre line; needs {MEET_M * 100:.0f}).")
    return check


def check_meet(ctx) -> ItemResult:
    f = ctx.event("E6")
    if f is not None and ctx.event("E7") is None:      # AUTHORING 14 hole 9: the success needs the let-go
        return ItemResult(0.0, {"E6": f, "E7": None}, f"The panels met at {ctx.fmt_t(f)}, but the hands never let go of "
                          f"them (E7), so the closed window was never left on its own (text reading 6: 'released').")
    if f is not None:
        return ItemResult(1.0, {"E6": f}, f"The panels met in the middle and covered the window at {ctx.fmt_t(f)} and "
                          f"were let go (E7).")
    fr, cov = coverage_rows(ctx)
    return ItemResult(0.0, {"max_cover": float(cov.max())},
                      f"The panels never met covering the window (best coverage {cov.max():.0%}, needs "
                      f"{COVER_MIN:.0%}).")


def check_end(ctx) -> ItemResult:
    s = sc(ctx)
    fr, cov = coverage_rows(ctx)
    c = float(cov[-1])
    parts = {"coverage": B.ramp(1 - c, 1 - COVER_MIN, 1 - COVER_ZERO),
             "both closed": float(closed_mask(ctx, "L")[-1] and closed_mask(ctx, "R")[-1]),
             "released": float(hands_off(ctx)[-1]),
             "still": float(CL.settled(ctx, PANELS["L"], SETTLE_V, SETTLE_S)[-1]
                            and CL.settled(ctx, PANELS["R"], SETTLE_V, SETTLE_S)[-1])}
    del s
    return ItemResult(float(np.mean(list(parts.values()))), {**parts, "cover": c},
                      f"At the end: window {c:.0%} covered, both panels closed "
                      f"{'yes' if parts['both closed'] else 'no'}, released {'yes' if parts['released'] else 'no'}, "
                      f"hanging still {'yes' if parts['still'] else 'no'}.")


def check_reach_smooth(ctx) -> ItemResult:
    """M5: LDLJ of the first hand's reach, from its movement onset to its first hold of a panel (placeholder band)."""
    best = None
    for h in ("R", "L"):
        m = holds_panel(ctx, "L", h) | holds_panel(ctx, "R", h)
        f = B.first_true(m, 0)
        if f is not None and (best is None or f < best[1]):
            best = (h, f)
    if best is None:
        return ItemResult(0.0, {}, "No hand reached and held a curtain.")
    h, f = best
    fa = K.onset(ctx, h, 0, f)
    ld = K.ldlj(ctx, h, fa, f)
    if ld is None or not np.isfinite(ld):
        return ItemResult(0.0, {}, "The reach to the curtain could not be judged for smoothness.")
    sc_ = float(np.clip((ld - SMOOTH_ZERO) / (SMOOTH_FULL - SMOOTH_ZERO), 0, 1))
    return ItemResult(sc_, {"hand": h, "ldlj": ld}, f"Reach of the {'right' if h == 'R' else 'left'} hand to the curtain: "
                                                    f"LDLJ {ld:.1f} (full >= {SMOOTH_FULL}, 0 at {SMOOTH_ZERO}).")


def _home_both(ctx) -> ItemResult:
    r = K.check_home("R")(ctx)
    l = K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.evidence, "L": l.evidence}, f"{r.note} {l.note}")


ALLOWED = {**K.ALLOWED_STANDING, "R_hand": ["curtain_l", "curtain_r", "rod"], "L_hand": ["curtain_l", "curtain_r", "rod"],
           # AUTHORING 14 hole 11: every body link may touch the limp panels (an arm raised beside
           # a hanging curtain brushes it; the head or chest may touch it when the person stands at it); feet stay
           # floor-only, the rod hands-only
           "R_arm": ["curtain_l", "curtain_r"], "L_arm": ["curtain_l", "curtain_r"], "torso": ["curtain_l", "curtain_r"],
           "head": ["curtain_l", "curtain_r"], "pelvis": ["curtain_l", "curtain_r"], "legs": ["curtain_l", "curtain_r"]}


def build_rubric() -> Rubric:
    g = K.gate_event
    events = [
        Event("E1", "Movement onset", e1, "a wrist moves > 5 cm/s for 0.1 s"),
        Event("E2", "Left panel held", e2, "a hand holds the left panel (pinch / gather) >= 0.2 s"),
        Event("E3", "Right panel held", e3, "a hand holds the right panel >= 0.2 s"),
        Event("E4", "Left panel closed", e4, "held for >= 70 % of the lead travel: its leading edge within 5 cm of the centre"),
        Event("E5", "Right panel closed", e5, "held for >= 70 % of the lead travel: its leading edge within 5 cm of the centre"),
        Event("E6", "Panels meet, window covered", e6, "after E4, E5: both closed, gap <= 3 cm, >= 95 % covered"),
        Event("E7", "Released", e7, "after E6: no hand on the curtains for 0.5 s"),
        Event("E8", "Hands home", e8, "after E7: both wrists within 5 cm and 30 deg of their start"),
    ]
    order = [("E1", "<=", "E2"), ("E1", "<=", "E3"), ("E2", "<", "E4"), ("E3", "<", "E5"), ("E4", "<=", "E6"),
             ("E5", "<=", "E6"), ("E6", "<", "E7"), ("E7", "<", "E8")]
    items = [
        Item("M1", "motion", "Body", "Phases happen in the stated order", 5, K.check_order(order)),
        Item("M2", "motion", "Body", "The person stays standing in place", 4, K.check_standing(),
             multiplier="progress"),
        Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
             K.check_time_band("E1", "E7", TIME_FULL, TIME_ZERO), gate=g("E7"), gate_label="E7"),
        Item("M4", "motion", "Body", "Physically plausible human motion", 5,
             K.check_plausibility(objects=tuple(PANELS.values()), furniture=()), multiplier="progress"),
        Item("M5", "motion", "Hands", "A smooth reach to the curtain", 2, check_reach_smooth,
             gate=K.gate_all(lambda c: (c.event("E2") is not None or c.event("E3") is not None, "no panel held")),
             gate_label="E2|E3"),
        Item("M6", "motion", "Hands", "Both hands go \"back to their sides\"", 5, _home_both, gate=g("E7"),
             gate_label="E7"),
        Item("C1", "contact", "Hands", "Each panel is grasped at its leading edge", 10, check_lead_grasp,
             gate=K.gate_all(lambda c: (c.event("E2") is not None or c.event("E3") is not None, "no panel held")),
             gate_label="E2|E3"),
        Item("C2", "contact", "Hands", "Light pull: the rings slide easily", 6, check_pull,
             gate=K.gate_all(lambda c: (c.event("E4") is not None or c.event("E5") is not None, "no panel closed")),
             gate_label="E4|E5"),
        Item("C3", "contact", "All links", "Only the hands touch the curtains and rod; nothing else is touched", 6,
             K.check_allowed_contacts(ALLOWED), multiplier="progress"),
        Item("C4", "contact", "Hands", "The hands let go of the curtains", 4,
             K.check_event("E7", "Released at {t}.", "The closed curtains were not released (or never closed)."),
             gate=g("E6"), gate_label="E6"),
        Item("C5", "contact", "Hands", "One hand per panel (both hands)", 4, check_two_hands,
             gate=K.gate_all(lambda c: (c.event("E2") is not None or c.event("E3") is not None, "no panel held")),
             gate_label="E2|E3"),
        Item("X1", "manipulation", "Left panel", "The left panel is slid across to the middle", 10, check_closed("L")),
        Item("X2", "manipulation", "Right panel", "The right panel is slid across to the middle", 10,
             check_closed("R")),
        Item("X3", "manipulation", "Curtains", "Panels meet in the middle and cover the window (success)", 15,
             check_meet),
        Item("X4", "manipulation", "Curtains", "End state: covered, closed, released, still", 10, check_end,
             gate=K.gate_all(lambda c: (c.event("E4") is not None or c.event("E5") is not None, "no panel closed")),
             gate_label="E4|E5"),
    ]
    return Rubric(task="close_curtains", title="Close the bedroom curtains", items=items, events=events)
