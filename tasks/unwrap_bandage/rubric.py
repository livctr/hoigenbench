"""unwrap_bandage rubric (ADL-060; 2026-11-15): tasks/unwrap_bandage/source/rubric.md.

STATUS pending_physics: written against the PLANNED physics (a box flap on a fold hinge; a paper wrapper that opens; a
flexible adhesive strip with two 0.05 g release-liner tabs that peel off; adhesion on a flexible film and light free
parts are not available on MuJoCo 4.0.1: light parts stay pending_physics). Today only the closed
box exists, so no event after E1 fires. [History: since task v2 (2026-11-22) the planned objects are built
(s8_bandage_kit, sourced constant adhesion, sim_dt 0.25 ms) and every event can fire; L1 on 2026-11-22.] The rubric reads the box's frame, extra/box_flap_q (rad, 0 = closed), the
objects wrapper / bandage (the pad's frame) / tab_1 (covers the -x adhesive end) / tab_2 (the +x end), the strip's six
centre-line landmarks extra/bandage_verts (0 = -x end ... 5 = +x end; 2 / 3 = the pad's edges) and contacts.

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand opens the box and takes the bandage; both hands open the wrapper and peel the tabs.
  2. "Open the box flap" = the flap at >= 60 deg with a hand on the box; "take out one bandage" = the wrapper lifted
     >= 3 cm out of its start, a hand on it, 0.2 s.
  3. "Tear open the wrapper" = the bandage out of it: its pad >= 86 mm from the wrapper's frame (CHOICE UB-1), a
     hand on the bandage, and the wrapper opened (its front sheet >= 5 deg about the fold by then: CHOICE UB-3, v4).
  4. "Peel off a backing tab" = the tab >= 3 cm from the pad, not touching the strip, for 0.2 s, a hand on the tab
     in the second before it came off.
  5. "Not stuck to itself" = after the tabs are off, no two landmarks two or more apart along the strip ever come
     within 3 mm (a fold onto itself), and at the end the strip spans >= 85 % of its length.
  6. Where the bandage goes afterwards is not stated (it would be applied next): anywhere at rest, released; the hands
     end on the lap. "Original position" = each wrist's t = 0 pose.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180              # chosen (unit conversion)
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote)
REST_S = 0.5                 # chosen: released = no hand for 0.5 s
CARRY_S = 1.0                # chosen: a hand on the part within 1 s before it came off / to rest (recurring hole 7)
FLAP_OPEN = 60 * DEG         # chosen: open enough to reach in
OUT_D = 0.086                # derived (CHOICE UB-1; was 4 cm): the strip is clear of a ~60 x 95 mm wrapper [E] once
                             # its pad is the wrapper's half-length 47.5 mm + the strip's half-length 38 mm from the
                             # wrapper's frame; at 4 cm a strip drawn out lengthwise was still 60 % inside
FOLD_OPEN = 5 * DEG          # chosen (CHOICE UB-3, 2026-11-30): "opened" = the front sheet turned >= 5 deg about its fold at
                             # some time up to E4 (its top then stands ~8 mm off the back sheet, the seal is peeled: it
                             # holds only within 0.5 mm); a floor far below any opening that lets a hand draw the strip out
                             # (rig: 44 deg). Closes the v3 hole of a strip slid out of a closed wrapper
TAB_D = 0.03                 # chosen: a tab >= 3 cm from the pad = peeled off (a tab is ~38 mm long on a 76 mm strip)
STUCK_D = 0.003              # chosen: two landmarks within 3 mm = the strip folded onto itself
SPAN_MIN = 0.85              # chosen: "not stuck" at the end = end-to-end >= 85 % of the strip's length
STRIP_L = 0.076              # derived: Band-Aid regular 3/4 x 3 in strip = 19 x 76 mm (pack label, U)
TIPS_FULL, TIPS_ZERO = 0.8, 0.4        # chosen: share of the hand force on the tabs from thumb / index / middle tips
BOX_FULL, BOX_ZERO = 0.01, 0.05        # chosen: box displacement with no hand on it
GRIP_ABS = (0.5, 1.0, 5.0, 15.0)       # chosen (the light-object rule): the wrapper (~1.5 g) is far below the
                                       # ~25 g limit, so the grip item takes the SUMMED hand normal force in N, not
                                       # grip / load; a person keeps a minimum grip of order 1 N on very light objects
                                       # (estimate) and does not crush a paper wrapper (15 N: chosen)
ADH_FULL, ADH_ZERO = 0.1, 0.5          # chosen: share of hand-strip contact on an exposed adhesive end
TIME_FULL, TIME_ZERO = 40.0, 75.0      # estimate / chosen: ~3 s box + 2 s take + 4 s wrapper + 2 x 4 s tabs + 3 s
                                       # return ~ 20 s; no timed data
OBJ_TOUCH_N = 0.01           # as drink_water CHOICE 10: object-object / object-furniture contacts
PLANNED = ("wrapper", "bandage", "tab_1", "tab_2")
WRAP_GRID = (5, 3)           # chosen (CHOICE UB-2): the wrapper sheet is sampled at 5 x 3 points (ends, quarters, centre
                             # along its length; edges and centre line across); spacing 22 x 20 mm < the box's 45 mm depth
ENDS = {"tab_1": (0, 1), "tab_2": (4, 5)}   # derived: the landmarks each tab covers (task.yaml pending_objects)


class Scene:
    def __init__(self, ctx):
        objs = ctx.C["objects"]
        self.box = next(k for k, v in objs.items() if v.get("catalog") == "bandage_box" or k == "box")
        names = set(ctx.log.meta.get("object_names") or [])
        self.has = all(n in names for n in PLANNED) and "extra/bandage_verts" in ctx.log.arrays
        self.z_T = float(ctx.C["table"]["z_top"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx))


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def hand_on(ctx, ent) -> np.ndarray:
    return ctx.memo(("hand_on", ent), lambda: K.touching(ctx, hands(ctx), [ent]))


def _rot(q) -> np.ndarray:
    """(T, 4) wxyz quaternions -> (T, 3, 3) rotation matrices."""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)


def wrapper_out(ctx) -> np.ndarray:
    """(T,) no sampled point of the wrapper sheet is inside the box (CHOICE UB-2). The box's frame is its bottom
    centre and its constants give size [X, Y, H]; the wrapper's frame is its centre, x = its length, y = its width
    (size [L, W]). Read in the box's own frame, so a box that is tipped or carried is judged the same way."""
    def build():
        o = ctx.C["objects"]
        X, Y, H = (float(v) for v in o[sc(ctx).box]["size"])
        L, W = (float(v) for v in o["wrapper"]["size"][:2])
        pb, qb = K.obj_pose(ctx, sc(ctx).box)
        pw, qw = K.obj_pose(ctx, "wrapper")
        Rb, Rw = _rot(qb), _rot(qw)
        inside = np.zeros(ctx.T, bool)
        for u in np.linspace(-L / 2, L / 2, WRAP_GRID[0]):
            for v in np.linspace(-W / 2, W / 2, WRAP_GRID[1]):
                pt = pw + Rw[:, :, 0] * u + Rw[:, :, 1] * v
                loc = np.einsum("tji,tj->ti", Rb, pt - pb)
                inside |= (np.abs(loc[:, 0]) < X / 2) & (np.abs(loc[:, 1]) < Y / 2) & (loc[:, 2] > 0) & (loc[:, 2] < H)
        return ~inside
    return ctx.memo("wrapper_out", build)


def flap_q(ctx):
    v = ctx.log.arrays.get("extra/box_flap_q")
    return None if v is None else np.asarray(v, np.float64).reshape(-1)


def fold_q(ctx):
    v = ctx.log.arrays.get("extra/wrapper_fold_q")         # logged since task v4 (s8_bandage BandageLog)
    return None if v is None else np.asarray(v, np.float64).reshape(-1)


def verts(ctx) -> np.ndarray:
    return ctx.memo("bv", lambda: np.asarray(ctx.log.arrays["extra/bandage_verts"], np.float64).reshape(ctx.T, -1, 3))


def dist(ctx, a, b) -> np.ndarray:
    return ctx.memo(("d", a, b), lambda: np.linalg.norm(K.obj_pose(ctx, a)[0] - K.obj_pose(ctx, b)[0], axis=1))


def tab_off_frame(ctx, tab, after) -> int | None:
    m = (dist(ctx, tab, "bandage") >= TAB_D) & ~K.touching(ctx, [tab], ["bandage"], threshold=OBJ_TOUCH_N)
    f = B.first_held(m, ctx.hz, HOLD_S, after + 1)
    if f is None:
        return None
    w = int(round(CARRY_S * ctx.hz))
    return f if bool(hand_on(ctx, tab)[max(0, f - w):f + 1].any()) else None


def stuck(ctx) -> np.ndarray:
    def build():
        V = verts(ctx)
        n = V.shape[1]
        out = np.zeros(ctx.T, bool)
        for i in range(n):
            for j in range(i + 2, n):
                out |= np.linalg.norm(V[:, i] - V[:, j], axis=1) < STUCK_D
        return out
    return ctx.memo("stuck", build)


def span(ctx) -> np.ndarray:
    V = verts(ctx)
    return np.linalg.norm(V[:, -1] - V[:, 0], axis=1)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = sc(ctx).z_T
    pr, _ = K.link_pose(ctx, K.hand("R").palm)
    pl, _ = K.link_pose(ctx, K.hand("L").palm)
    return B.first_true((pr[:, 2] > z) | (pl[:, 2] > z))


def e2(ctx):
    q, f1 = flap_q(ctx), ctx.event("E1")
    if q is None or f1 is None:
        return None
    m = (q >= FLAP_OPEN) & hand_on(ctx, sc(ctx).box)
    m[:f1] = False
    return B.first_true(m)


def e3(ctx):
    if not sc(ctx).has or ctx.event("E2") is None:
        return None
    return K.ev(lambda c: K.lifted(c, "wrapper") & wrapper_out(c) & hand_on(c, "wrapper"), hold_s=HOLD_S, after="E2")(ctx)


def e4(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    q = fold_q(ctx)
    if q is None:              # a pre-v4 log has no fold angle: the opening cannot be shown
        return None
    opened = np.maximum.accumulate(q >= FOLD_OPEN)          # CHOICE UB-3: the wrapper was opened before (or as) it left
    m = (dist(ctx, "bandage", "wrapper") >= OUT_D) & hand_on(ctx, "bandage") & opened
    m[:f3 + 1] = False
    return B.first_true(m)


def _tabs(ctx) -> dict:
    def build():
        f4 = ctx.event("E4")
        return {t: (None if f4 is None else tab_off_frame(ctx, t, f4)) for t in ENDS}
    return ctx.memo("tabs", build)


def e5(ctx):
    fs = [f for f in _tabs(ctx).values() if f is not None]
    return min(fs) if fs else None


def e6(ctx):
    fs = list(_tabs(ctx).values())
    return None if any(f is None for f in fs) else max(fs)


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    s = sc(ctx)
    m = K.home_mask(ctx, "R") & K.home_mask(ctx, "L") & ~K.touching(ctx, hands(ctx), [s.box] + list(PLANNED))
    return B.first_held(m, ctx.hz, HOLD_S, f6 + 1)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the table top"),
    Event("E2", "Box opened", e2, "after E1: the flap at >= 60 deg, a hand on the box"),
    Event("E3", "Bandage taken out", e3, "after E2: the wrapper lifted >= 3 cm and wholly outside the box, a hand on it, 0.2 s"),
    Event("E4", "Wrapper opened", e4, "after E3: the bandage's pad >= 86 mm from the wrapper (clear of it), a hand on the bandage, "
          "the wrapper's front sheet opened >= 5 deg about its fold by then"),
    Event("E5", "First tab off", e5, "after E4: a tab >= 3 cm from the pad, not touching the strip, 0.2 s; a hand on "
          "it in the second before"),
    Event("E6", "Both tabs off", e6, "the second tab off (as E5)"),
    Event("E7", "Hands home", e7, "after E6: both wrists home, hands off, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate(eid, what):
    return K.gate_event(eid, what)


def opener_side(ctx) -> str:
    b = sc(ctx).box
    r = K.touching(ctx, K.hand("R").links, [b]).sum()
    l = K.touching(ctx, K.hand("L").links, [b]).sum()
    return "R" if r >= l else "L"


def check_m4(ctx):
    side = opener_side(ctx)
    r = K.check_path_ratio(side, "E2")(ctx)
    return ItemResult(r.score, r.evidence, f"({'right' if side == 'R' else 'left'} hand, the box flap) {r.note}")


def check_m5(ctx):
    s = sc(ctx)
    objs = (s.box,) + (PLANNED if s.has else ())
    return K.check_plausibility(objects=objs, reach=(opener_side(ctx), ("onset", "E2"), "E2"))(ctx)


def _tips(side):
    H = K.hand(side)
    return [H.fingers[f][-1] for f in ("thumb", "index", "middle")]


def check_c1(ctx):
    """The tabs are peeled with a fingertip pinch: share of the hand force on the tabs from thumb / index / middle
    tips, over the frames before each tab came off."""
    tabs = _tabs(ctx)
    tip_f = tot = 0.0
    for t, f in tabs.items():
        if f is None:
            continue
        for side in ("R", "L"):
            Ft = K.force(ctx, _tips(side), [t])[:f + 1].sum()
            Fa = K.force(ctx, K.hand(side).links, [t])[:f + 1].sum()
            tip_f, tot = tip_f + Ft, tot + Fa
    v = tip_f / tot if tot > 0 else 0.0
    return ItemResult(B.ramp(-v, -TIPS_FULL, -TIPS_ZERO), {"tip_frac": v},
                      f"{v:.0%} of the hand force on the tabs came from the thumb, index and middle tips (full credit >= "
                      f"{TIPS_FULL:.0%}, 0 at {TIPS_ZERO:.0%}).")


def check_c2(ctx):
    s = sc(ctx)
    f3 = ctx.event("E3")
    p, _ = K.obj_pose(ctx, s.box)
    free = ~hand_on(ctx, s.box)
    dp = np.linalg.norm(np.diff(p, axis=0), axis=1)
    m = free[1:] & free[:-1]
    m[:f3] = False
    d = float(dp[m].sum())
    return ItemResult(B.ramp(d, BOX_FULL, BOX_ZERO), {"box_slid_m": d},
                      f"The box moved {d * 100:.1f} cm with no hand on it after the bandage was taken (full credit <= "
                      f"{BOX_FULL * 100:.0f} cm, 0 at {BOX_ZERO * 100:.0f} cm).")


def check_c3(ctx):
    """Grip on the light wrapper (the light-object rule): the summed hand normal force on it while one hand alone
    holds it up, median, in an absolute band (N)."""
    best = None
    for side in ("R", "L"):
        sel = K.held_lifted(ctx, side, "wrapper").holds
        if sel.any():
            F = float(np.median(K.force(ctx, K.hand(side).links, ["wrapper"])[sel]))
            if best is None or sel.sum() > best[1]:
                best = (F, int(sel.sum()))
    if best is None:
        return ItemResult(0.0, {}, "No hand held the wrapper up alone: grip not measured.")
    F, n = best
    return ItemResult(K.band(F, *GRIP_ABS), {"grip_N": F, "n_frames": n},
                      f"Grip on the wrapper {F:.1f} N (summed hand normal force, median over {n} held frames; full "
                      f"credit {GRIP_ABS[1]:g}-{GRIP_ABS[2]:g} N, 0 below {GRIP_ABS[0]:g} or above {GRIP_ABS[3]:g} N: an "
                      f"absolute band for an object under ~25 g).")


def check_c5(ctx):
    """After a tab is off, the fingers keep off that exposed adhesive end (contact point nearest to its landmarks)."""
    ct = ctx.ct
    idx = ct.records(hands(ctx), ["bandage"])
    tabs = _tabs(ctx)
    if len(idx) == 0:
        return ItemResult(1.0, {}, "No hand touched the strip after a tab came off.")
    V = verts(ctx)
    f = ct.frame[idx]
    near = np.argmin(np.linalg.norm(V[f] - ct.point_[idx][:, None, :], axis=2), axis=1)
    bad = np.zeros(len(idx), bool)
    live = np.zeros(len(idx), bool)
    for t, ft in tabs.items():
        if ft is None:
            continue
        after = f >= ft
        live |= after
        bad |= after & np.isin(near, ENDS[t])
    if not live.any():
        return ItemResult(1.0, {}, "No hand touched the strip after a tab came off.")
    fr_bad = np.unique(f[bad]).size / max(1, np.unique(f[live]).size)
    return ItemResult(B.ramp(fr_bad, ADH_FULL, ADH_ZERO), {"adhesive_touch_frac": fr_bad},
                      f"On {fr_bad:.0%} of the frames with a hand on the strip after a tab came off, a finger was on the "
                      f"exposed adhesive (full credit <= {ADH_FULL:.0%}, 0 at {ADH_ZERO:.0%}).")


def check_x4(ctx):
    n = sum(f is not None for f in _tabs(ctx).values())
    return ItemResult(n / 2, {"tabs_off": n}, f"{n} of the 2 backing tabs peeled off.")


def check_x5(ctx):
    f6 = ctx.event("E6")
    st = bool(stuck(ctx)[f6:].any())
    sp = float(span(ctx)[-1])
    ok = (not st) and sp >= SPAN_MIN * STRIP_L
    return ItemResult(1.0 if ok else 0.0, {"folded_onto_itself": st, "end_span_m": sp},
                      f"After the tabs were off the strip {'folded onto itself' if st else 'never folded onto itself'}; "
                      f"it spans {sp * 1000:.0f} mm at the end (needs >= {SPAN_MIN * STRIP_L * 1000:.0f} mm).")


def check_x6(ctx):
    s = sc(ctx)
    tabs_away = all(dist(ctx, t, "bandage")[-1] >= TAB_D for t in ENDS)
    free = not bool(K.touching(ctx, hands(ctx), ["bandage"])[-1])
    p, _ = K.obj_pose(ctx, "bandage")
    w = int(round(REST_S * ctx.hz))
    still = bool(np.linalg.norm(p[-1] - p[-w]) < REST_S * K.STILL_V)      # moved < 5 mm over the last 0.5 s
    ok = tabs_away and free and still
    return ItemResult(1.0 if ok else 0.0, {"tabs_away": tabs_away, "hands_off": free, "still": still},
                      f"At the end the tabs are {'away from' if tabs_away else 'on'} the strip and the strip is "
                      f"{'released and at rest' if free and still else 'held or moving'}.")


def _allowed(ctx):
    s = sc(ctx)
    a = dict(K.ALLOWED_SEATED)
    a["R_hand"] = a["L_hand"] = [s.box, "table:top"] + list(PLANNED)
    a["forearms"] = ["table:top"] + list(PLANNED)            # recurring hole 11: the light film may touch the arms
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<=", "E6"),
         ("E6", "<", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band("E1", "E7", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Wrist", "The hand reaches for the box", 3, check_m4),
    Item("M5", "motion", "Body", "Physically plausible human motion", 6, check_m5, multiplier="progress"),
    Item("M6", "motion", "R hand", "The right hand returns to the lap", 3, K.check_home("R"),
         gate=gate("E6", "both tabs off"), gate_label="E6"),
    Item("M7", "motion", "L hand", "The left hand returns to the lap", 3, K.check_home("L"),
         gate=gate("E6", "both tabs off"), gate_label="E6"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "The tabs are peeled with a fingertip pinch", 6, check_c1,
         gate=gate("E5", "first tab off"), gate_label="E5"),
    Item("C2", "contact", "Box", "The box is not knocked", 5, check_c2, gate=gate("E3", "bandage taken out"),
         gate_label="E3"),
    Item("C3", "contact", "Hands", "Grip on the light wrapper in the human range", 7, check_c3,
         gate=gate("E4", "wrapper opened"), gate_label="E4"),
    Item("C4", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C5", "contact", "Hands", "The fingers keep off the exposed adhesive", 7, check_c5,
         gate=gate("E6", "both tabs off"), gate_label="E6"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Box", "The box flap is opened", 4,
         K.check_event("E2", "The box was opened at {t}.", "The box was never opened.")),
    Item("X2", "manipulation", "Wrapper", "One bandage is taken out", 5,
         K.check_event("E3", "A bandage was taken out at {t}.", "No bandage was taken out.")),
    Item("X3", "manipulation", "Wrapper", "The wrapper is opened and the bandage taken out of it", 8,
         K.check_event("E4", "The bandage was out of its wrapper at {t}.", "The wrapper was not opened.")),
    Item("X4", "manipulation", "Tabs", "Both backing tabs are peeled off (success criterion, part 1)", 14, check_x4),
    Item("X5", "manipulation", "Bandage", "The bandage is not stuck to itself (success criterion, part 2)", 10,
         check_x5, gate=gate("E6", "both tabs off"), gate_label="E6"),
    Item("X6", "manipulation", "Bandage", "End state: unwrapped strip released at rest, tabs off", 4, check_x6,
         gate=gate("E6", "both tabs off"), gate_label="E6"),
]


def build_rubric() -> Rubric:
    return Rubric(task="unwrap_bandage", title="Unwrap an adhesive bandage", items=list(ITEMS), events=list(EVENTS))
