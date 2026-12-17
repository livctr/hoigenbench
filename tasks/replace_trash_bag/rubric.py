"""replace_trash_bag rubric (ADL-016, PENDING_PHYSICS): source/rubric.md implemented on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The two bags are planned 2D flexes (a4_bag open_box, MuJoCo 4.0.1): their
state is read from their logged vertices (extra/full_bag_verts, extra/new_bag_verts, (T, V, 3) world) and regions (rim =
the top row, bottom = the bottom ring + centre). The can is a4_hinged with a free base (built on 3.14): base frame
`trash_can`, lid entity `trash_can_part`, lid angle extra/trash_can_q (rad, 0 = closed); its interior / footprint boxes
are in its own frame (constants regions box_local), so the tests follow the can if it moves. Every outcome is re-checked
against contacts (a hand did it) and geometry (vertices against the can's boxes). Judgment calls: CHOICE, listed in
source/rubric.md section 6. Chain policy: X2, X6 and X7 carry the success criterion ("new bag lines the can with its
rim over the edge; full bag tied and set aside; lid closed"); X3 / X4 need the full bag out (E3); manner items score
whenever their action happened. Physics gap (text.md adaptations 1, 3): no stretch, no knot, no film self-friction.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
CAN, LID, FULL, NEW = "trash_can", "trash_can_part", "full_bag", "new_bag"

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
MOVE_M = 0.10                 # chosen: E1, a wrist moves 10 cm from its start (standing: the hands hang at the sides)
LID_OPEN = 70 * DEG           # chosen: open enough to lift a 0.48 m bag out past the lid's front edge
LID_HOLD_S = 0.5              # chosen
LID_TOUCH_S = 1.0             # chosen: a hand on the lid within 1 s before the opening run starts
LID_FRONT_M = 0.06            # chosen: C1, "by its front edge" = a hand contact within 6 cm of the lid's front edge
LID_CLOSED = 5 * DEG          # chosen: closed (the rig's resting lid is 0.05 deg)
CLOSE_HOLD_S = 1.0            # chosen
HAND_BACK_S = 0.5             # chosen (as open_book CHOICE 3): a hand on the bag within the last 0.5 s
NEAR_M = 0.05                 # chosen: a hand contact "at the rim" = within 5 cm of a rim vertex (vertices ~6 cm apart)
GATHER_R = 0.05               # chosen: tied = the rim's vertices within 5 cm (mean) of their centroid (a gathered neck)
TIE_HOLD_S = 2.0              # chosen (the brief): stays gathered >= 2 s with no hand
FLOOR_Z = 0.02                # chosen: on the floor = its lowest vertex within 2 cm of the floor (flex radius 1 mm)
ASIDE_MARGIN_M = 0.02         # chosen: set aside = every vertex >= 2 cm outside the can's footprint
STILL_V = 0.02                # chosen: still = mean vertex speed <= 2 cm/s
STILL_HOLD_S = 0.5            # chosen (as the kit's STILL_S)
OPEN_R = 0.15                 # chosen: opened = the rim's mean radius >= 0.15 m (folded packet ~0.06 m, open mouth
                              # of the 1.70 m perimeter ~0.25 m)
RIM_OVER_FRAC = 0.9           # chosen: >= 90 % of the rim vertices outside the can's footprint and below its top edge
RIM_DROP_M = 0.20             # chosen: ... and within 20 cm below the top edge (hanging over the edge, not on the floor)
BOTTOM_IN_FRAC = 0.8          # chosen: >= 80 % of the bag's bottom vertices in the can's interior, in its lower half
LINE_HOLD_S = 1.0             # chosen
TIME_FULL, TIME_ZERO = 60.0, 120.0     # estimate (replacing a kitchen bag ~30-60 s; no timed study found: estimate,
                                       # none) / chosen 120 s
CLOSE_FULL, CLOSE_ZERO = 90.0, 360.0   # chosen: lid speed (deg/s) as it closes ("close the lid", not slam it)
DROP_FULL, DROP_ZERO = 0.5, 2.0        # chosen: the full bag's lowest vertex speed (m/s) as it reaches the floor
LEAN_FULL, LEAN_ZERO = 30.0, 80.0      # chosen: peak body force on the can's body (N): no leaning on the can
CAN_FULL, CAN_ZERO = 0.03, 0.10        # chosen: the can's displacement (m) ("the can stays where it stands")
PATH_FULL, PATH_ZERO = 1.6, 2.5        # chosen (as the kit / tv_remote M6)


# ---- scene ---------------------------------------------------------------------------------------------------------
def cc(ctx) -> dict:
    return K.obj_const(ctx, CAN)


def box(ctx, name: str):
    lo, hi = (np.asarray(v, float) for v in cc(ctx)["regions"][name]["box_local"])
    return lo, hi


def verts(ctx, bag: str) -> np.ndarray:
    def build():
        a = ctx.log.arrays.get(f"extra/{bag}_verts")
        if a is None:
            raise KeyError(f"log has no extra/{bag}_verts (the planned bag's vertices)")
        return np.asarray(a, np.float64).reshape(ctx.T, -1, 3)
    return ctx.memo(("A4.tb.verts", bag), build)


def region(ctx, bag: str, name: str) -> list[int]:
    return list(K.obj_const(ctx, bag)["regions"][name])


def can_local(ctx, P: np.ndarray) -> np.ndarray:
    p, q = K.obj_pose(ctx, CAN)
    return S.qinvrot(q[:, None], P - p[:, None])


def local_verts(ctx, bag: str) -> np.ndarray:
    return ctx.memo(("A4.tb.local", bag), lambda: can_local(ctx, verts(ctx, bag)))


def lid_q(ctx) -> np.ndarray:
    return K.joint_q(ctx, CAN)


def rim_radius(ctx, bag: str) -> np.ndarray:
    def build():
        R = verts(ctx, bag)[:, region(ctx, bag, "rim")]
        return np.linalg.norm(R - R.mean(axis=1, keepdims=True), axis=-1).mean(axis=1)
    return ctx.memo(("A4.tb.rimr", bag), build)


def hand_links(sides=("R", "L")) -> list[str]:
    return [l for s in sides for l in K.hand(s).links]


def recent(mask: np.ndarray, n: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(mask.astype(int))])
    idx = np.arange(len(mask))
    return (c[idx + 1] - c[np.maximum(0, idx + 1 - n)]) > 0


def since(mask: np.ndarray, start: int) -> np.ndarray:
    out = np.zeros(len(mask), bool)
    out[start:] = np.cumsum(mask[start:]) > 0
    return out


def near_rim(ctx, bag: str, sides=("R", "L"), near: float = NEAR_M) -> np.ndarray:
    """(T,) a hand link of `sides` touches the bag (> 0.5 N) within `near` of one of its rim vertices."""
    def build():
        V = verts(ctx, bag)[:, region(ctx, bag, "rim")]
        out = np.zeros(ctx.T, bool)
        for l in hand_links(sides):
            on = K.touching(ctx, l, bag)
            if not on.any():
                continue
            p = ctx.ct.point(l, bag)
            f = np.flatnonzero(on & np.isfinite(p[:, 0]))
            d = np.linalg.norm(V[f] - p[f, None], axis=-1).min(axis=1)
            out[f[d <= near]] = True
        return out
    return ctx.memo(("A4.tb.nearrim", bag, tuple(sides), near), build)


def hand_on(ctx, ents) -> np.ndarray:
    return K.touching(ctx, hand_links(), ents)


def body_off(ctx, ents) -> np.ndarray:
    return ~K.touching(ctx, K.body_links(ctx), ents)


def n_inside(ctx, bag: str, name: str = "interior", margin: float = 0.0, idx=None) -> np.ndarray:
    lo, hi = box(ctx, name)
    L = local_verts(ctx, bag) if idx is None else local_verts(ctx, bag)[:, idx]
    return np.all((L >= lo - margin) & (L <= hi + margin), axis=-1).sum(axis=1)


def vert_speed(ctx, bag: str) -> np.ndarray:
    def build():
        V = verts(ctx, bag)
        v = np.zeros(ctx.T)
        v[1:] = np.linalg.norm(np.diff(V, axis=0), axis=-1).mean(axis=1) * ctx.hz
        return v
    return ctx.memo(("A4.tb.speed", bag), build)


def rim_over(ctx, bag: str) -> np.ndarray:
    """(T,) fraction of the rim vertices outside the can's footprint (xy, can frame), below its top edge and within
    RIM_DROP_M of it: hanging over the edge."""
    def build():
        lo, hi = box(ctx, "footprint")
        zt = float(cc(ctx)["rim_z"])
        L = local_verts(ctx, bag)[:, region(ctx, bag, "rim")]
        out_xy = (L[..., 0] < lo[0]) | (L[..., 0] > hi[0]) | (L[..., 1] < lo[1]) | (L[..., 1] > hi[1])
        ok = out_xy & (L[..., 2] < zt) & (L[..., 2] > zt - RIM_DROP_M)
        return ok.mean(axis=1)
    return ctx.memo(("A4.tb.rimover", bag), build)


def bottom_in(ctx, bag: str) -> np.ndarray:
    lo, hi = box(ctx, "interior")
    L = local_verts(ctx, bag)[:, region(ctx, bag, "bottom")]
    ins = np.all((L[..., :2] >= lo[:2]) & (L[..., :2] <= hi[:2]), axis=-1) & (L[..., 2] < 0.5 * float(cc(ctx)["rim_z"]))
    return ins.mean(axis=1)


def lid_front_dist(ctx, link: str) -> np.ndarray:
    """(T,) distance of `link`'s lid contact point from the lid's front edge (at the logged lid angle; NaN if none)."""
    p = ctx.ct.point(link, LID)
    loc = can_local(ctx, p[:, None])[:, 0]
    hz = float(cc(ctx)["hinge_pos_local"][2])
    hy = float(cc(ctx)["hinge_pos_local"][1])
    D = float(cc(ctx)["lid"]["depth"])
    q = lid_q(ctx)
    front = np.stack([np.zeros(ctx.T), hy - D * np.cos(q), hz + D * np.sin(q)], -1)
    return np.linalg.norm(loc - front, axis=-1)


# ---- events --------------------------------------------------------------------------------------------------------
def e1_mask(ctx):
    m = np.zeros(ctx.T, bool)
    for s in ("R", "L"):
        p = K.link_pose(ctx, K.hand(s).palm)[0]
        m |= np.linalg.norm(p - p[0], axis=-1) > MOVE_M
    return m


def e2_detect(ctx):
    """CHOICE 1: the lid opened BY HAND (the pedal is not modelled): >= 70 deg for 0.5 s, a hand on the lid within the
    1 s before the run starts (a lid that opens with no hand on it is a faked mechanism)."""
    m = lid_q(ctx) >= LID_OPEN
    touched = recent(hand_on(ctx, LID), B.n_frames(LID_TOUCH_S, ctx.hz))
    starts, ends = B.runs(m)
    n = B.n_frames(LID_HOLD_S, ctx.hz)
    for a, b in zip(starts, ends):
        if b - a >= n and touched[a]:
            return int(a)
    return None


def e3_mask(ctx):
    return (n_inside(ctx, FULL) == 0) & recent(hand_on(ctx, FULL), B.n_frames(HAND_BACK_S, ctx.hz))


def e4_detect(ctx):
    """CHOICE 2: 'tied' = the rim gathered (mean radius <= 5 cm) and staying so with no hand on the bag for 2 s, after a
    hand held the rim since E3. A knot is not testable (no film self-friction model): this is the gathered-neck proxy."""
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    m = (rim_radius(ctx, FULL) <= GATHER_R) & body_off(ctx, FULL) & since(near_rim(ctx, FULL), f3)
    return B.first_held(m, ctx.hz, TIE_HOLD_S, f3 + 1)


def e5_detect(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    V = verts(ctx, FULL)
    on_floor = V[..., 2].min(axis=1) <= FLOOR_Z
    off_can = n_inside(ctx, FULL, "footprint", margin=ASIDE_MARGIN_M) == 0
    m = on_floor & off_can & body_off(ctx, FULL) & (vert_speed(ctx, FULL) <= STILL_V)
    return B.first_held(m, ctx.hz, STILL_HOLD_S, f3 + 1)


def e6_mask(ctx):
    return (rim_radius(ctx, NEW) >= OPEN_R) & recent(hand_on(ctx, NEW), B.n_frames(HAND_BACK_S, ctx.hz))


def lined(ctx) -> np.ndarray:
    return (rim_over(ctx, NEW) >= RIM_OVER_FRAC) & (bottom_in(ctx, NEW) >= BOTTOM_IN_FRAC)


def e7_detect(ctx):
    a, b = ctx.event("E3"), ctx.event("E6")
    if a is None or b is None:
        return None
    return B.first_held(lined(ctx) & body_off(ctx, NEW), ctx.hz, LINE_HOLD_S, max(a, b) + 1)


def e8_detect(ctx):
    f7 = ctx.event("E7")
    if f7 is None:
        return None
    m = (lid_q(ctx) <= LID_CLOSED) & since(hand_on(ctx, LID), f7)
    return B.first_held(m, ctx.hz, CLOSE_HOLD_S, f7 + 1)


def both_home(ctx) -> np.ndarray:
    return K.home_mask(ctx, "R") & K.home_mask(ctx, "L")


EVENTS = [
    Event("E1", "A hand moves", K.ev(e1_mask), "a wrist >= 10 cm from its start"),
    Event("E2", "Lid opened by hand", e2_detect,
          "lid >= 70 deg for 0.5 s, a hand on the lid within the 1 s before the run starts"),
    Event("E3", "Full bag out of the can", K.ev(e3_mask, after="E2"),
          "after E2: no full-bag vertex inside the can's interior box, a hand on the bag within 0.5 s"),
    Event("E4", "Full bag tied (gathered)", e4_detect,
          "after E3: rim mean radius <= 5 cm with no hand on the bag for 2 s, a hand at the rim since E3"),
    Event("E5", "Full bag set aside", e5_detect,
          "after E3: lowest vertex <= 2 cm, every vertex >= 2 cm outside the can's footprint, no hand, still 0.5 s"),
    Event("E6", "New bag opened", K.ev(e6_mask),
          "the new bag's rim mean radius >= 0.15 m with a hand on it within 0.5 s"),
    Event("E7", "New bag lines the can", e7_detect,
          "after E3 and E6: >= 90 % of its rim vertices over the edge (outside the footprint, < 20 cm below the top "
          "edge), >= 80 % of its bottom vertices in the interior's lower half, no hand on it, 1 s"),
    Event("E8", "Lid closed", e8_detect, "after E7: lid <= 5 deg for 1 s, a hand on the lid since E7"),
    Event("E9", "Hands home", K.ev(both_home, after="E8"),
          "after E8: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks --------------------------------------------------------------------------------------------------------
def check_c1(ctx):
    """CHOICE 3: one hand lifts the lid by its front edge (the lip): full; anywhere else on the lid: half."""
    f2 = ctx.event("E2")
    if f2 is None:
        return ItemResult(0.0, {}, "The lid was never opened by hand (E2 not detected).")
    lo = max(0, f2 - B.n_frames(LID_TOUCH_S, ctx.hz))
    best = np.inf
    for l in hand_links():
        on = K.touching(ctx, l, LID)[lo:f2 + 1]
        if on.any():
            d = lid_front_dist(ctx, l)[lo:f2 + 1][on]
            if np.isfinite(d).any():
                best = min(best, float(np.nanmin(d)))
    if best <= LID_FRONT_M:
        return ItemResult(1.0, {"front_dist_m": best}, f"A hand lifted the lid at its front edge ({best * 100:.1f} cm "
                          f"from it; full credit within {LID_FRONT_M * 100:.0f} cm).")
    return ItemResult(0.5, {"front_dist_m": best}, f"The lid was lifted by a hand {best * 100:.1f} cm from its front "
                      "edge (not by the lip): half credit.")


def check_two_hands_rim(bag: str, a, b, what: str):
    def check(ctx):
        fb = ctx.event(b)
        if fb is None:
            return ItemResult(0.0, {}, f"{what.capitalize()} never happened ({b} not detected).")
        fa = ctx.event(a) if isinstance(a, str) else a
        lo = 0 if fa is None else fa
        sides = [s for s in ("R", "L") if near_rim(ctx, bag, (s,))[lo:fb + 1].any()]
        sc = {2: 1.0, 1: 0.5}.get(len(sides), 0.0)
        return ItemResult(sc, {"hands": sides}, f"Hands at the rim for {what}: {', '.join(sides) or 'none'} "
                          f"({'both' if sc == 1 else 'one hand: half credit' if sc else 'no hand at the rim'}).")
    return check


def check_c4(ctx):
    f7 = ctx.event("E7")
    if f7 is None:
        return ItemResult(0.0, {}, "The new bag never lined the can (E7 not detected).")
    lo = max(0, f7 - B.n_frames(3.0, ctx.hz))
    return check_two_hands_rim(NEW, lo, "E7", "pulling the new bag's rim over the edge")(ctx)


def check_c5(ctx):
    f8 = ctx.event("E8")
    if f8 is None:
        return ItemResult(0.0, {}, "The lid was never closed after the new bag was in (E8 not detected).")
    q = np.degrees(lid_q(ctx))
    lo = max(1, f8 - 3)                                       # the frames where it reaches closed
    v = float(np.abs(np.diff(q[lo - 1:f8 + 2])).max() * ctx.hz)
    return ItemResult(B.ramp(v, CLOSE_FULL, CLOSE_ZERO), {"deg_per_s": v},
                      f"The lid reached closed at {v:.0f} deg/s (full credit <= {CLOSE_FULL:.0f}, 0 at {CLOSE_ZERO:.0f}).")


def check_c6(ctx):
    f3, f5 = ctx.event("E3"), ctx.event("E5")
    if f3 is None or f5 is None:
        return ItemResult(0.0, {}, "The full bag was never set down on the floor (E5 not detected).")
    z = verts(ctx, FULL)[..., 2].min(axis=1)
    k = B.first_true(z <= FLOOR_Z, f3 + 1)
    if k is None:
        return ItemResult(0.0, {}, "The full bag never reached the floor.")
    lo = max(f3 + 1, k - 3)
    v = float(max(0.0, -np.diff(z[lo:k + 1]).min() * ctx.hz)) if k > lo else 0.0
    return ItemResult(B.ramp(v, DROP_FULL, DROP_ZERO), {"m_per_s": v},
                      f"The full bag reached the floor at {v:.2f} m/s (full credit <= {DROP_FULL}, 0 at {DROP_ZERO}: "
                      "set down, not dropped).")


def check_c7(ctx):
    F = K.force(ctx, K.body_links(ctx), CAN)
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, LEAN_FULL, LEAN_ZERO), {"peak_N": pk},
                      f"Peak body force on the can's body {pk:.1f} N (full credit <= {LEAN_FULL:.0f} N, 0 at "
                      f"{LEAN_ZERO:.0f} N: no leaning on the can).")


def check_m6(ctx):
    """The right hand reaches to the lid: wrist path / straight line from its onset to the first hand-lid contact."""
    f = B.first_true(hand_on(ctx, LID))
    fs = K.onset(ctx, "R", 0, f) if f is not None else None
    if f is None or fs is None or f <= fs:
        return ItemResult(0.0, {}, "No reach to the lid detected.")
    p = K.link_pose(ctx, K.hand("R").palm)[0][fs:f + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho},
                      f"The reach to the lid: path / straight line = {rho:.2f} (full credit <= {PATH_FULL}, 0 at "
                      f"{PATH_ZERO}).")


def check_m8(ctx):
    p, _ = K.obj_pose(ctx, CAN)
    d = float(np.linalg.norm(p[:, :2] - p[0, :2], axis=-1).max())
    return ItemResult(B.ramp(d, CAN_FULL, CAN_ZERO), {"max_disp_m": d},
                      f"The can moved at most {d * 100:.1f} cm (full credit <= {CAN_FULL * 100:.0f} cm, 0 at "
                      f"{CAN_ZERO * 100:.0f} cm).")


def check_m7(ctx):
    r, l = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.evidence, "L": l.evidence}, f"Right: {r.note} Left: {l.note}")


def check_m5(ctx):
    return K.check_plausibility([CAN, FULL, NEW], reach=("R", ("onset", "E2"), "E2"))(ctx)


ALLOWED = {**K.ALLOWED_STANDING, "R_hand": [FULL, NEW, CAN, LID, "table:top"], "L_hand": [FULL, NEW, CAN, LID, "table:top"]}


def end_lined(ctx, f):
    return bool(lined(ctx)[f])


def end_lid(ctx, f):
    return bool(lid_q(ctx)[f] <= LID_CLOSED)


def end_full_aside(ctx, f):
    V = verts(ctx, FULL)[f]
    return bool(rim_radius(ctx, FULL)[f] <= GATHER_R and V[:, 2].min() <= FLOOR_Z
                and n_inside(ctx, FULL, "footprint", margin=ASIDE_MARGIN_M)[f] == 0)


def end_hands_off(ctx, f):
    return bool(body_off(ctx, [FULL, NEW, CAN, LID])[f])


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E5"), ("E3", "<", "E7"), ("E6", "<", "E7"),
                        ("E7", "<", "E8"), ("E8", "<", "E9")])),
    Item("M2", "motion", "Feet", "The person stays standing in place", 2, K.check_standing(), multiplier="progress"),
    Item("M3", "motion", "Body", "The person keeps a stable stance", 2, K.check_stance(), multiplier="progress"),
    Item("M4", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E2"), "E8", TIME_FULL, TIME_ZERO)),
    Item("M5", "motion", "Body", "Physically plausible human motion", 5, check_m5, multiplier="progress"),
    Item("M6", "motion", "R wrist", "The right hand reaches to the lid", 3, check_m6),
    Item("M7", "motion", "Both hands", "The hands return to the sides", 3, check_m7,
         gate=K.gate_event("E8", "lid closed"), gate_label="E8"),
    Item("M8", "motion", "Can", "The can stays where it stands", 2, check_m8,
         gate=K.gate_event("E2", "lid opened"), gate_label="E2"),
    # ---- Contact (30)
    Item("C1", "contact", "Hand", "One hand lifts the lid by its front edge", 4, check_c1),
    Item("C2", "contact", "Both hands", "Both hands lift the full bag out by its rim", 5,
         check_two_hands_rim(FULL, "E2", "E3", "lifting the full bag out")),
    Item("C3", "contact", "All links", "Only the hands touch the bags and the can, and nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Both hands", "Both hands pull the new bag's rim over the edge", 5, check_c4),
    Item("C5", "contact", "Lid", "The lid is closed, not slammed", 4, check_c5),
    Item("C6", "contact", "Full bag", "The full bag is set down, not dropped", 3, check_c6),
    Item("C7", "contact", "Body", "No leaning on the can", 3, check_c7, multiplier="progress"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Lid", "The lid is opened", 4,
         K.check_event("E2", "Opened by hand at {t}.", "The lid was never opened by hand (E2).")),
    Item("X2", "manipulation", "Full bag", "The full bag is pulled out of the can", 8,
         K.check_event("E3", "Out of the can at {t}.", "The full bag never came out of the can by hand (E3).")),
    Item("X3", "manipulation", "Full bag", "The full bag is tied closed (gathered-neck proxy)", 7,
         K.check_event("E4", "Gathered shut and staying so from {t}.", "The full bag's top was never gathered shut (E4).")),
    Item("X4", "manipulation", "Full bag", "The full bag is set aside on the floor", 5,
         K.check_event("E5", "Set aside at {t}.", "The full bag was never set down off the can's footprint (E5).")),
    Item("X5", "manipulation", "New bag", "The new bag is unfolded and opened", 4,
         K.check_event("E6", "Opened at {t}.", "The new bag was never opened by hand (E6).")),
    Item("X6", "manipulation", "New bag", "The new bag lines the can with its rim over the edge", 10,
         K.check_event("E7", "Lining the can, rim over the edge, from {t}.", "The new bag never lined the can (E7).")),
    Item("X7", "manipulation", "Lid", "The lid is closed", 4,
         K.check_event("E8", "Closed at {t}.", "The lid was never closed over the new bag (E8).")),
    Item("X8", "manipulation", "Scene", "End state: new bag lining the can, lid closed, full bag tied and aside", 3,
         K.check_end_state({"new bag lining": end_lined, "lid closed": end_lid, "full bag tied, aside": end_full_aside,
                            "hands off": end_hands_off}),
         gate=K.gate_event("E7", "new bag lining"), gate_label="E7"),
]


def build_rubric() -> Rubric:
    return Rubric(task="replace_trash_bag", title="Replace the kitchen trash bag", items=list(ITEMS),
                  events=list(EVENTS))
