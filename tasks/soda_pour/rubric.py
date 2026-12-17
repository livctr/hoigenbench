"""soda_pour (ADL-035): open a can of soda by its pull tab and pour it into a glass. Rubric v1
(2026-11-15). Spec: source/rubric.md; feasibility: source/feasibility.md; fakes: fakes.py; tests:
tests/test_rubric_soda_pour.py. Pattern: tasks/liquid_medicine (pour, particles) with the authoring rules (either hand,
AUTHORING 14 holes 1-20). Every threshold is labelled (source/rubric.md section 5).
2026-12-12: M1 E2 "<=" E3 (the pop is a snap: tab 20 deg and panel 45 deg are crossed in the same 60 Hz
frame); M4's smoothness segment is the first reach of the hand that touches the can at E1 (was fixed to "R")."""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.containers import Profile
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
SIDES = ("R", "L")
CAN, GLASS, FILL = "can", "glass", "soda"
TAB, PANEL = f"{CAN}_tab", f"{CAN}_panel"

HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp or a release held >= 0.2 s
TAB_LIFT = 20 * DEG           # chosen: the panel pops at 8-9 deg of tab (rig); 20 deg
                              # is past the pop with margin
TAB_HAND_S = 0.5              # chosen: a body link on the tab in the 0.5 s before the tab passes 20 deg
PANEL_OPEN = 45 * DEG         # chosen: the panel turned 45 deg into the can clears the mouth for pouring (a full lift
                              # turns it 96-100 deg in the rig)
PANEL_XCHECK = 3 * DEG        # chosen (as refill_soap's door): pose-derived and logged panel angles agree within 3 deg
OPEN_HAND_S = 1.0             # chosen (as refill_soap): a body link on the tab or the panel in the 1 s before E3
POUR_TILT = 45 * DEG          # chosen (as refill_soap / liquid_medicine): a pour = the can tilted >= 45 deg by a hand
POUR_START = 3                # chosen (as liquid_medicine): >= 3 particles (~0.8 mL) in the glass start the pour
POUR_END_S, POUR_END_N = 1.0, 1   # as drink_water E10 / chosen: the glass count steady (< 1 particle change) over 1 s
UPRIGHT_DEG = 15.0            # chosen (as refill_soap): "upright" = within 15 deg of vertical
GLASS_UPRIGHT_DEG = 30.0      # chosen: the glass counts as standing / held upright at the end within 30 deg
SET_S = 0.5                   # chosen: the can stands on its own (no body link) for 0.5 s
HALF = 0.5                    # derived: the ADL's success criterion ("glass at least half full"), of the rim volume
FILL_ZERO = 0.25              # chosen: no credit at a quarter full (a ramp, not a cliff: AUTHORING 14 "a cliff")
OVERFLOW_FULL, OVERFLOW_ZERO = 0, 6   # chosen: particles that entered the glass and left it again (1 particle =
                                      # 0.28 mL; 6 = 1.7 mL, a visible overflow)
SPILL_FULL, SPILL_ZERO = 0.05, 0.25   # chosen (as refill_soap / liquid_medicine): share of what left the can that never
                                      # reached the glass
TIME_FULL, TIME_ZERO = 30.0, 60.0     # estimate: a person ~15-20 s (no timed source; source/rubric.md M3) / chosen 2x
TILT_RATE_FULL, TILT_RATE_ZERO = 120.0, 360.0   # chosen (as refill_soap / liquid_medicine): "pour slowly"
TILT_LEAD_S = 0.3             # chosen: M5's window opens this long before the flow onset (CHOICE SP-3)
GLASS_TILT_MIN = 15 * DEG     # chosen: "tilt the glass" = held >= 15 deg off vertical (bartenders tilt ~45 deg, V-cit;
                              # any visible tilt counts)
GLASS_TILT_FRAC = 0.5         # chosen: on >= 50 % of the frames on which particles enter the glass
STEADY_FRAC = 0.5             # chosen: a hand link on the can's body on >= 50 % of the tab-lift frames
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)   # derived full band 4.5-6.2 (H's grip-load v2, AUTHORING 7.4) / chosen 0-points
LIFT_N_FULL, LIFT_N_ZERO = 30.0, 60.0   # chosen: peak hand force on the tab; full <= 2x the ~15 N opening estimate,
                                        # 0 at the ~50-60 N index-finger maximum (V-cit, as liquid_medicine C3)
SETDOWN_FULL, SETDOWN_ZERO = 10.0, 30.0   # chosen (as refill_soap / liquid_medicine): peak can-table force at set-down
SETDOWN_WIN_S = 0.3           # chosen (the kit's check_force_cap window): before the landing / after the let-go (CHOICE SP-2)

ALLOWED = {**K.ALLOWED_SEATED,
           "hands": [CAN, TAB, PANEL, GLASS, FILL, "table:top"],
           "forearms": ["table:top"]}


# ---- scene ------------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        o = C["objects"]
        c = o[CAN]
        part = C.get("particles") or {}
        self.v_p = float(part.get("v_p", 2.8e-7))
        self.N = int(part.get("N", 0))
        self.mass_full = float(c.get("mass_full", 0.38))
        g = o[GLASS]
        self.V_glass = float(g.get("V_cup", 2.05e-4))
        self.n_half = HALF * self.V_glass / self.v_p
        self.n_zero = FILL_ZERO * self.V_glass / self.v_p


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hands(sides=SIDES):
    return [l for s in sides for l in K.hand(s).links]


def recent(mask, n):
    c = np.concatenate([[0], np.cumsum(mask)])
    idx = np.arange(len(mask))
    return (c[idx + 1] - c[np.maximum(0, idx - n)]) > 0


def hinge_angle(ctx, child):
    """Angle of a child part about the can's local +y (its hinge axis), from the logged poses (T,)."""
    def build():
        _, qc = K.obj_pose(ctx, CAN)
        _, qp = K.obj_pose(ctx, child)
        qr = S.qmul(S.qconj(qc), qp)
        sgn = np.where(qr[:, 0] < 0, -1.0, 1.0)
        return 2.0 * np.arctan2(qr[:, 2] * sgn, qr[:, 0] * sgn)
    return ctx.memo(("hinge", child), build)


def tab_angle(ctx):
    return hinge_angle(ctx, TAB)


def panel_angle(ctx):
    return hinge_angle(ctx, PANEL)


def panel_xcheck(ctx):
    x = K.extra(ctx, f"{CAN}_panel_x")
    if x is None:
        return np.ones(ctx.T, bool)
    return np.abs(x - panel_angle(ctx)) <= PANEL_XCHECK


def body_on(ctx, ents):
    return ctx.memo(("body_on", tuple(ents)), lambda: K.touching(ctx, K.body_links(ctx), list(ents)))


# ---- events -----------------------------------------------------------------------------------------------------------
def e1(ctx):
    return B.first_true(K.touching(ctx, hands(), [CAN, TAB, PANEL]))


def e2(ctx):
    on = recent(body_on(ctx, [TAB]), B.n_frames(TAB_HAND_S, ctx.hz))
    return B.first_true((tab_angle(ctx) >= TAB_LIFT) & on)


def e3(ctx):
    """The can opened: the panel turned >= 45 deg into the can (pose-derived, matching the mechanism's logged angle),
    a body link on the tab or the panel in the 1 s before (the tab pushes the panel: hole 15)."""
    on = recent(body_on(ctx, [TAB, PANEL]), B.n_frames(OPEN_HAND_S, ctx.hz))
    return B.first_true((panel_angle(ctx) >= PANEL_OPEN) & panel_xcheck(ctx) & on)


def counts(ctx):
    def build():
        P = ctx.log.arrays.get("particles")
        if P is None or np.size(P) == 0:
            raise KeyError("no particles in the log")
        P = np.asarray(P, np.float64)
        out = {}
        for k, name in (("can", CAN), ("glass", GLASS)):
            prof = Profile(K.obj_const(ctx, name)["interior_profile"])
            p, q = K.obj_pose(ctx, name)
            out[k] = prof.inside(P, p, q, 0.003)
        start = out["can"][0]
        out["N0"] = int(start.sum())
        # CHOICE SP-1: a particle still inside the can is never 'in the glass' (with the mouth near the rim the
        # can's interior overlaps the glass's +3 mm region: 44-67 in-can particles at 60-88 deg tilt in a rig probe)
        g = out["glass"] & ~out["can"] & start[None]
        out["in_glass"] = g.sum(axis=1)
        out["in_can"] = (out["can"] & start[None]).sum(axis=1)
        ever = np.cumsum(g, axis=0) > 0                                    # entered the glass at some frame
        out["ever_glass"] = ever
        outside = start[None] & ~out["glass"] & ~out["can"]
        out["overflow"] = (outside & ever).sum(axis=1)                     # left the glass after entering it
        out["missed"] = (outside & ~ever).sum(axis=1)                      # left the can, never reached the glass
        return out
    return ctx.memo("counts", build)


def held(ctx, obj):
    return ctx.memo(("held", obj), lambda: K.grasped_by(ctx, "R", obj).holds | K.grasped_by(ctx, "L", obj).holds)


def e4(ctx):
    """After E3: >= 3 particles in the glass, a hand holding the can tilted >= 45 deg in the 0.5 s before (hole 7)."""
    c = counts(ctx)
    f3 = ctx.event("E3")
    if c["N0"] == 0 or f3 is None:
        return None
    act = recent(held(ctx, CAN) & (K.tilt(ctx, CAN) >= POUR_TILT), B.n_frames(0.5, ctx.hz))
    return B.first_true((c["in_glass"] >= POUR_START) & act, f3)


def e5(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    c = counts(ctx)["in_glass"].astype(float)
    n = B.n_frames(POUR_END_S, ctx.hz)
    if len(c) <= n:
        return None
    w = np.lib.stride_tricks.sliding_window_view(c, n + 1)
    ok = np.zeros(len(c), bool)
    ok[:len(w)] = np.abs(w - w[:, :1]).max(axis=1) < POUR_END_N
    return B.first_true(ok & (K.tilt(ctx, CAN) <= 30 * DEG), f4 + 1)


def can_set(ctx):
    ents = K.obj_entities(ctx, CAN)
    return ((K.tilt(ctx, CAN) <= UPRIGHT_DEG * DEG) & K.still(ctx, CAN)
            & K.touching(ctx, ents, "table", threshold=K.OBJ_TOUCH_N) & ~body_on(ctx, ents))


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    return B.first_held(can_set(ctx), ctx.hz, SET_S, f5 + 1)


def e7(ctx):
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), B.after(ctx.event("E6")))


EVENTS = [
    Event("E1", "Hand on the can", e1, "a hand link touches the can, its tab or its panel"),
    Event("E2", "Tab lifted", e2, "the tab turned >= 20 deg on its rivet (pose-derived), a body link on the tab in the "
                                  "0.5 s before"),
    Event("E3", "Can opened", e3, "the scored panel turned >= 45 deg into the can (pose-derived, matching the logged "
                                  "angle), a body link on the tab or the panel in the 1 s before"),
    Event("E4", "Pour start", e4, "after E3: >= 3 particles in the glass, a hand holding the can tilted >= 45 deg in "
                                  "the 0.5 s before"),
    Event("E5", "Pour end", e5, "after E4: the glass count steady (< 1 particle) over 1 s, the can within 30 deg of "
                                "upright"),
    Event("E6", "Can set down", e6, "after E5: the can upright on the table, still, no body link, for 0.5 s"),
    Event("E7", "Hands home", e7, "after E6: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def glass_upright_end(ctx):
    return bool(K.tilt(ctx, GLASS)[-1] <= GLASS_UPRIGHT_DEG * DEG)


def check_fill(ctx):
    s = sc(ctx)
    n = int(counts(ctx)["in_glass"][-1])
    frac = n * s.v_p / s.V_glass
    ok = ctx.event("E4") is not None
    up = glass_upright_end(ctx)
    score = float(B.ramp(-n, -s.n_half, -s.n_zero)) if (ok and up) else 0.0
    why = "" if ok else " No valid pour was detected (E4)."
    why += "" if up else " The glass is not upright at the end."
    return ItemResult(score, {"particles": n, "fill_frac": frac, "n_half": s.n_half},
                      f"At the end the glass holds {n} particles = {n * s.v_p * 1e6:.0f} mL, {frac:.0%} of its rim "
                      f"volume (full credit at >= {HALF:.0%}, none at {FILL_ZERO:.0%})." + why)


def fill_share(ctx):
    s = sc(ctx)
    return min(1.0, float(counts(ctx)["in_glass"][-1]) / max(s.n_half, 1.0))


def check_overflow(ctx):
    c = counts(ctx)
    n = int(c["overflow"][-1])
    sh = fill_share(ctx)
    score = float(B.ramp(n, OVERFLOW_FULL, OVERFLOW_ZERO)) * sh
    return ItemResult(score, {"overflow": n, "fill_share": sh},
                      f"{n} particles entered the glass and ended outside it (overflow; full credit at "
                      f"{OVERFLOW_FULL}, none at {OVERFLOW_ZERO}), scaled by the fill reached ({sh:.0%} of half full: "
                      f"hole 20).")


def check_spill(ctx):
    c = counts(ctx)
    left = c["N0"] - int(c["in_can"][-1])
    out = int(c["missed"][-1])
    frac = out / left if left else 0.0
    sh = fill_share(ctx)
    return ItemResult(float(B.ramp(frac, SPILL_FULL, SPILL_ZERO)) * sh, {"missed": out, "left_can": left},
                      f"{out} of the {left} particles that left the can never reached the glass ({frac:.0%}; full "
                      f"credit <= {SPILL_FULL:.0%}, none at {SPILL_ZERO:.0%}), scaled by the fill reached ({sh:.0%}).")


def check_setdown(ctx):
    """CHOICE SP-2: the peak can-table force from 0.3 s before the landing (the first frame of the can-table
    contact run that ends at E6, not before E5) to 0.3 s after E6. E6 is the start of the 0.5 s hands-off window, so a
    window around E6 alone misses a slam followed by the usual hold before letting go."""
    f5, f6 = ctx.event("E5"), ctx.event("E6")
    on = K.touching(ctx, K.obj_entities(ctx, CAN), "table", threshold=K.OBJ_TOUCH_N)
    a = f6
    while a > f5 + 1 and on[a - 1]:
        a -= 1
    nw = B.n_frames(SETDOWN_WIN_S, ctx.hz)
    F = K.force(ctx, CAN, "table")[max(0, a - nw):f6 + nw + 1]
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, SETDOWN_FULL, SETDOWN_ZERO), {"peak_N": pk, "landing_frame": int(a)},
                      f"Peak can-table force from the landing ({ctx.fmt_t(a)}) to {SETDOWN_WIN_S:.1f} s after the "
                      f"let-go ({ctx.fmt_t(f6)}): {pk:.1f} N (full credit <= {SETDOWN_FULL:g} N, 0 at "
                      f"{SETDOWN_ZERO:g} N).")


def flow_onset(ctx):
    """The first frame from E3 on at which >= POUR_START of the can's particles are outside its interior (+3 mm)."""
    c = counts(ctx)
    f3 = ctx.event("E3")
    return B.first_true((c["N0"] - c["in_can"]) >= POUR_START, f3 if f3 is not None else 0)


def check_tilt_rate(ctx):
    """CHOICE SP-3: the window opens TILT_LEAD_S before the flow onset (not before E4 - 3 s), so the tilt-up that
    brings the can to its lip before any soda flows is not judged as the pour."""
    f4 = ctx.event("E4")
    fo = flow_onset(ctx)
    fo = f4 if fo is None or fo > f4 else fo
    lo = max(0, f4 - B.n_frames(3.0, ctx.hz), fo - B.n_frames(TILT_LEAD_S, ctx.hz))
    hi = min(ctx.T, f4 + B.n_frames(1.0, ctx.hz) + 1)
    til = K.tilt(ctx, CAN)[lo:hi]
    if len(til) < 3:
        return ItemResult(0.0, {}, "Too short a pour window.")
    k = max(1, B.n_frames(0.1, ctx.hz))
    pk = float(np.degrees((np.abs(til[k:] - til[:-k]) * ctx.hz / k).max()))
    return ItemResult(B.ramp(pk, TILT_RATE_FULL, TILT_RATE_ZERO), {"peak_tilt_rate_deg_s": pk, "window_start": int(lo)},
                      f"Peak tilt rate of the can into the pour (from {ctx.fmt_t(lo)}, {TILT_LEAD_S:.1f} s before the "
                      f"flow onset, to 1 s after E4) {pk:.0f} deg/s (full credit <= {TILT_RATE_FULL:.0f}, "
                      f"0 at {TILT_RATE_ZERO:.0f}: poured slowly; foam itself is not simulated).")


def inflow_frames(ctx):
    c = counts(ctx)["in_glass"]
    d = np.diff(c, prepend=c[0])
    return d > 0


def check_glass_tilt(ctx):
    infl = inflow_frames(ctx)
    n = int(infl.sum())
    if n == 0:
        return ItemResult(0.0, {}, "No particle entered the glass.")
    tl = held(ctx, GLASS) & (K.tilt(ctx, GLASS) >= GLASS_TILT_MIN)
    frac = float((tl & infl).sum()) / n
    return ItemResult(float(min(1.0, frac / GLASS_TILT_FRAC)), {"tilted_frac": frac},
                      f"The glass was held tilted >= {np.degrees(GLASS_TILT_MIN):.0f} deg on {frac:.0%} of the frames "
                      f"on which soda entered it (full credit at >= {GLASS_TILT_FRAC:.0%}).")


def lift_frames(ctx, parts=(TAB,)):
    """Frames of the opening: the last contiguous run of body contact on `parts` (the tab; for C1 also the panel)
    up to E3 (else E2)."""
    end = ctx.event("E3") if ctx.event("E3") is not None else ctx.event("E2")
    if end is None:
        return None
    m = body_on(ctx, list(parts))
    on = np.flatnonzero(m[:end + 1])
    if on.size == 0:
        return None
    a = int(on[-1])
    while a > 0 and m[a - 1]:
        a -= 1
    return a, end


def check_steady(ctx):
    fr = lift_frames(ctx, (TAB, PANEL))
    if fr is None:
        return ItemResult(0.0, {}, "No tab lift by the body was found.")
    a, b = fr
    st = K.touching(ctx, hands(), [CAN])[a:b + 1]
    frac = float(st.mean()) if b >= a else 0.0
    return ItemResult(float(min(1.0, frac / STEADY_FRAC)), {"steady_frac": frac},
                      f"A hand held the can's body on {frac:.0%} of the {b - a + 1} tab-lift frames (full credit at "
                      f">= {STEADY_FRAC:.0%}; an unsteadied can tips over at ~2-3 N of lift).")


def check_lift_force(ctx):
    fr = lift_frames(ctx)
    if fr is None:
        return ItemResult(0.0, {}, "The tab was never touched (hole 20: no credit for an action that did not happen).")
    a, b = fr
    F = K.force(ctx, hands(), [TAB])[a:b + 1]
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, LIFT_N_FULL, LIFT_N_ZERO), {"peak_N": pk},
                      f"Peak hand force on the tab {pk:.1f} N (full credit <= {LIFT_N_FULL:.0f}, 0 at "
                      f"{LIFT_N_ZERO:.0f}; the can opens at ~15 N).")


def pour_holder(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return "R"
    return "R" if K.grasped_by(ctx, "R", CAN).holds[f4] or not K.grasped_by(ctx, "L", CAN).holds[f4] else "L"


def check_grip(ctx):
    return K.check_grip_band(pour_holder(ctx), CAN, GRIP_BAND, mass=sc(ctx).mass_full)(ctx)


def can_grasp(ctx):
    return held(ctx, CAN)


def first_onset(ctx):
    fs = [K.onset(ctx, sd, 0, ctx.event("E1")) for sd in SIDES]
    fs = [f for f in fs if f is not None]
    return min(fs) if fs else None


def check_home_both(ctx):
    r = K.check_home("R")(ctx)
    l = K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.score, "L": l.score},
                      f"Right hand: {r.note} Left hand: {l.note}")


def check_plausible(ctx):
    """2026-12-12: the smoothness segment is the first reach of the hand that touches the can at E1 (either hand may do each
    step; the fixed "R" found "no reach detected" for a plan whose left hand steadies first)."""
    f1 = ctx.event("E1")
    side = "R"
    if f1 is not None:
        ents = [CAN, TAB, PANEL]
        if K.touching(ctx, K.hand("L").links, ents)[f1] and not K.touching(ctx, K.hand("R").links, ents)[f1]:
            side = "L"
    return K.check_plausibility([CAN, GLASS], furniture=["table", "chair"], reach=(side, ("onset", "E1"), "E1"))(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4,
         K.check_order([("E2", "<=", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"), ("E6", "<", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "A person-like time", 4, K.check_time_band(first_onset, "E7", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         check_plausible, multiplier="progress"),
    Item("M5", "motion", "Wrist", "The can is tilted slowly to pour (\"pour slowly\")", 3, check_tilt_rate,
         gate=K.gate_event("E4", "pour"), gate_label="E4"),
    Item("M6", "motion", "Other hand", "The glass is tilted while the soda goes in (\"tilt the glass\")", 4,
         check_glass_tilt, gate=K.gate_event("E4", "pour"), gate_label="E4"),
    Item("M7", "motion", "Both hands", "Both hands return to the lap", 3, check_home_both,
         gate=K.gate_event("E6", "can set down"), gate_label="E6"),
    # ---- Contact (30)
    Item("C1", "contact", "Either hand", "A hand steadies the can while the tab is lifted", 4, check_steady),
    Item("C2", "contact", "Either hand", "A hand holds the can in a grasp through the pour", 6,
         K.check_predicate(can_grasp, "E4", "E5", at="E4", what="the can grasp"),
         gate=K.gate_event("E4", "pour"), gate_label="E4"),
    Item("C3", "contact", "Pouring hand", "A person-like grip on the can while pouring", 5, check_grip,
         gate=K.gate_event("E4", "pour"), gate_label="E4"),
    Item("C4", "contact", "All links", "Only the hands touch the can, tab, glass and soda; nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C5", "contact", "Tab finger", "A person-like force on the tab", 5, check_lift_force),
    Item("C6", "contact", "Can", "The can is set down gently", 4, check_setdown,
         gate=K.gate_event("E6", "can set down"), gate_label="E6"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Tab", "The pull tab is lifted", 4,
         K.check_event("E2", "Lifted at {t}.", "The tab was not lifted 20 deg by the body (E2 not detected).")),
    Item("X2", "manipulation", "Can", "**The can is open** (success criterion 1)", 12,
         K.check_event("E3", "Opened at {t}.", "The panel was not pushed open by the body (E3 not detected).")),
    Item("X3", "manipulation", "Can", "Soda is poured into the glass from the held, tilted can", 5,
         K.check_event("E4", "Pour started at {t}.", "No pour from the held can into the glass (E4 not detected).")),
    Item("X4", "manipulation", "Glass", "**The glass is at least half full** (success criterion 2)", 14, check_fill),
    Item("X5", "manipulation", "Glass", "**No overflow** (success criterion 3)", 5, check_overflow,
         gate=K.gate_event("E4", "pour"), gate_label="E4"),
    Item("X6", "manipulation", "Soda", "Little soda misses the glass", 3, check_spill,
         gate=K.gate_event("E4", "pour"), gate_label="E4"),
    Item("X7", "manipulation", "Can", "The can is set down upright", 2,
         K.check_event("E6", "Set down at {t}.", "The can was not set down upright and let go (E6 not detected).")),
]


def build_rubric() -> Rubric:
    return Rubric(task="soda_pour", title="Open a can of soda and pour it into a glass", items=list(ITEMS),
                  events=list(EVENTS))
