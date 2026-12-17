"""scrape_scraps rubric (ADL-055): tasks/scrape_scraps/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K) and toys_in_lidded_bin's lid signals.

100 = Motion 25 + Contact 30 + Manipulation 45. Judgment calls (numbering = source/rubric.md section 6 = text.md
"Ambiguities and readings"):
- The lid angle is recomputed from the lid's logged pose (extra/bin_q only cross-checks it); opening and closing need a
  body link on the lid in the second before (any link: hole 5).
- A scrap "goes into the trash" when its centre comes to rest inside the bin's interior; it must have been moved there
  by the body: the fork, the plate or a hand touched it in the 0.5 s before it entered (hole 7). Scraping it with the
  FORK (not the fingers) is a manner item (C1) that never gates the outcome (hole 5).
- Either hand may hold the plate or the fork, and they may change hands (AUTHORING 14.1, hole 13).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
PLATE, FORK, BIN, SCR, ZONE = "plate", "fork", "bin", "scraps", "sink_mat"
SIDES = ("R", "L")

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp or a release held >= 0.2 s
LID_OPEN = 60 * DEG           # chosen: the lid lifted >= 60 deg leaves the opening clear for a plate's edge (max 95)
LID_SHUT = 5 * DEG            # chosen (as toys_in_lidded_bin CLOSED_MAX): the lid down on the walls
LID_XCHECK = 3 * DEG          # chosen (as liquid_medicine): pose-derived and logged angles agree within 3 deg
HAND_BEFORE_S = 1.0           # chosen (as liquid_medicine): a lid crossing counts with a body link on it in the 1 s before
LIFT_FORK = 0.02              # chosen (as wipe_spill): the fork >= 2 cm up, off the counter
FORK_MIN_FINGERS = 1          # chosen (task v3, as utensils_in_drawer MIN_FINGERS): a dinner fork's handle is held by the thumb opposing >= 1 long finger (a tip pinch)
LIFT_PLATE = 0.03             # chosen: the plate >= 3 cm up, off the counter
OVER_DZ = 0.01                # chosen: the plate's lowest rim point no lower than 1 cm below the bin's rim
MOVED_BY_S = 0.5              # chosen: a scrap entering the bin was touched by the fork, the plate or a hand <= 0.5 s
                              # before (a scrap pushed off the plate's edge crosses the bin's rim ~0.1 s later)
CARRY_IN_S = 0.3              # chosen (as liquid_medicine, hole 7): a body link on the plate <= 0.3 s before it lands
TIME_FULL, TIME_ZERO = 40.0, 75.0   # estimate: a person ~20-25 s (no timed source; rubric.md M3) / chosen
PLATE_TILT_FULL, PLATE_TILT_ZERO = 60.0, 90.0   # chosen: tilted to let scraps go, not turned over (M5)
CARRY_TILT_FULL, CARRY_TILT_ZERO = 20.0, 45.0   # chosen (as liquid_medicine): the plate carried level (M7)
FORK_N_FULL, FORK_N_ZERO = 5.0, 15.0            # chosen: median fork-plate force while scraping (C4), no data
SETDOWN_FULL, SETDOWN_ZERO = 10.0, 30.0         # chosen (as liquid_medicine): peak plate-counter force at the set-down
SETDOWN_WIN_S = 0.3           # chosen (the kit's check_force_cap window): before the landing / after the let-go (CHOICE SS-2)
SPILL_ZERO = 2                # chosen: X7 0 when 2 or more scraps end on the counter or the floor
UPRIGHT_DEG = 15.0            # chosen (as liquid_medicine): the plate set down flat (within 15 deg)

ALLOWED = {**K.ALLOWED_SEATED,
           # task v2: the scraps are logged per piece (`scraps_<k>`; no group entity), so the pieces are listed
           "hands": [PLATE, FORK, BIN, f"{BIN}_box", SCR, *(f"{SCR}_{k}" for k in range(12)), "table:top"],
           # hole 18: forearms / upper arms may rest on the bin and the counter
           "R_arm": [BIN, f"{BIN}_box", "table:top"], "L_arm": [BIN, f"{BIN}_box", "table:top"]}


# ---- scene ------------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        o = C["objects"]
        b = o[BIN]
        self.lid_ent, self.box_ent = b["entity"], b["box_entity"]
        self.box_q = np.asarray(b["box"]["quat"], float)
        it = b["interior"]
        self.int_c, self.int_h = np.asarray(it["centre_world"], float), np.asarray(it["half"], float)
        self.int_q = np.asarray(it["quat"], float)
        self.rim_z = float(b["rim_z_world"])
        self.pieces = list(o[SCR]["pieces"])
        self.r_plate = float(o[PLATE]["radius"])
        self.h_plate = float(o[PLATE]["height"])
        z = o[ZONE]
        self.zone_c, self.zone_h = np.asarray(z["centre"], float), 0.5 * np.asarray(z["size"], float)


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hands(sides=SIDES):
    return [l for s in sides for l in K.hand(s).links]


def recent(mask, n):
    c = np.concatenate([[0], np.cumsum(mask)])
    idx = np.arange(len(mask))
    return (c[idx + 1] - c[np.maximum(0, idx - n)]) > 0


def body_on(ctx, obj):
    return ctx.memo(("body_on", obj), lambda: K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, obj)))


def held(ctx, obj, min_fingers=2):
    return ctx.memo(("held", obj, min_fingers), lambda: K.grasped_by(ctx, "R", obj, min_fingers=min_fingers).holds
                    | K.grasped_by(ctx, "L", obj, min_fingers=min_fingers).holds)


# ---- the lid (as toys_in_lidded_bin) ----------------------------------------------------------------------------------
def lid_q(ctx):
    def build():
        s = sc(ctx)
        _, q = K.obj_pose(ctx, BIN)
        zl = S.qrot(q, np.broadcast_to(np.array([0.0, 0.0, 1.0]), (ctx.T, 3)))
        zb = S.qrot(s.box_q, np.array([0.0, 0.0, 1.0]))
        return np.arccos(np.clip(zl @ zb, -1, 1))
    return ctx.memo("lid_q", build)


def lid_xcheck(ctx):
    q = K.extra(ctx, f"{BIN}_q")
    if q is None:
        return np.ones(ctx.T, bool)
    return np.abs(np.abs(q) - lid_q(ctx)) <= LID_XCHECK


def body_on_lid(ctx):
    s = sc(ctx)
    return ctx.memo("body_on_lid", lambda: recent(K.touching(ctx, K.body_links(ctx), [s.lid_ent]),
                                                   B.n_frames(HAND_BEFORE_S, ctx.hz)))


def e1(ctx):
    return B.first_true((lid_q(ctx) >= LID_OPEN) & lid_xcheck(ctx) & body_on_lid(ctx))


# ---- fork and plate -----------------------------------------------------------------------------------------------------
def e2(ctx):
    return K.ev(lambda c: held(c, FORK, FORK_MIN_FINGERS) & K.lifted(c, FORK, LIFT_FORK), hold_s=HOLD_S)(ctx)


def plate_up(ctx):
    return ctx.memo("plate_up", lambda: held(ctx, PLATE, 1) & K.lifted(ctx, PLATE, LIFT_PLATE))


def e3(ctx):
    return K.ev(lambda c: plate_up(c), hold_s=HOLD_S)(ctx)


def near_bin(ctx):
    """The held, lifted plate's disc reaches over the bin's opening in plan (xy), at any height (M5's window)."""
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, PLATE)
        loc = S.qinvrot(np.broadcast_to(s.int_q, (ctx.T, 4)), p - s.int_c)
        dx = np.maximum(np.abs(loc[:, 0]) - s.int_h[0], 0.0)
        dy = np.maximum(np.abs(loc[:, 1]) - s.int_h[1], 0.0)
        return plate_up(ctx) & (np.hypot(dx, dy) < s.r_plate)
    return ctx.memo("near_bin", build)


def over_bin(ctx):
    """The held, lifted plate reaches over the bin's opening: its disc comes within the opening's footprint (xy) and its
    lowest rim point is no lower than OVER_DZ below the rim."""
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, PLATE)
        loc = S.qinvrot(np.broadcast_to(s.int_q, (ctx.T, 4)), p + S.qrot(q, np.broadcast_to(
            [0.0, 0.0, s.h_plate], (ctx.T, 3))) - s.int_c)
        dx = np.maximum(np.abs(loc[:, 0]) - s.int_h[0], 0.0)
        dy = np.maximum(np.abs(loc[:, 1]) - s.int_h[1], 0.0)
        reach = np.hypot(dx, dy) < s.r_plate
        tilt = K.tilt(ctx, PLATE)
        low = p[:, 2] + s.h_plate - s.r_plate * np.sin(np.minimum(tilt, np.pi / 2))
        return plate_up(ctx) & reach & (low >= s.rim_z - OVER_DZ)
    return ctx.memo("over_bin", build)


def e4(ctx):
    f3 = ctx.event("E3")
    return None if f3 is None else B.first_held(over_bin(ctx), ctx.hz, HOLD_S, f3)


# ---- scraps -------------------------------------------------------------------------------------------------------------
def in_bin(ctx, piece):
    def build():
        s = sc(ctx)
        p, _ = K.obj_pose(ctx, piece)
        loc = S.qinvrot(np.broadcast_to(s.int_q, (ctx.T, 4)), p - s.int_c)
        return np.all(np.abs(loc) <= s.int_h + 1e-3, axis=-1)
    return ctx.memo(("in_bin", piece), build)


def on_plate(ctx, piece):
    return ctx.memo(("on_plate", piece), lambda: K.touching(ctx, [piece], K.obj_entities(ctx, PLATE),
                                                           threshold=K.OBJ_TOUCH_N))


def entries(ctx):
    """Per scrap: the frame it last entered the bin (resting inside at the end), whether the body moved it in (fork /
    plate / hand on it within MOVED_BY_S before), whether the fork (held) did, and whether a hand touched it before."""
    def build():
        s = sc(ctx)
        n = B.n_frames(MOVED_BY_S, ctx.hz)
        fork_held = held(ctx, FORK, FORK_MIN_FINGERS)
        plate_h = held(ctx, PLATE, 1)
        out = {}
        for pc in s.pieces:
            ib = in_bin(ctx, pc)
            if not ib[-1]:
                out[pc] = None
                continue
            outs = np.flatnonzero(~ib)
            if not outs.size:
                out[pc] = None              # never left the bin: it started there (impossible here)
                continue
            f = int(outs[-1]) + 1
            w = slice(max(0, f - n), f + 1)
            by_fork = K.touching(ctx, [pc], [FORK])[w] & fork_held[w]
            by_plate = K.touching(ctx, [pc], K.obj_entities(ctx, PLATE))[w] & plate_h[w]
            by_hand = K.touching(ctx, hands(), [pc])
            moved = bool(by_fork.any() or by_plate.any() or by_hand[w].any())
            out[pc] = {"f": f, "moved": moved, "fork": bool(by_fork.any()), "hand": bool(by_hand[:f + 1].any())}
        return out
    return ctx.memo("entries", build)


def binned(ctx):
    return [pc for pc, e in entries(ctx).items() if e is not None and e["moved"]]


def e5(ctx):
    f1 = ctx.event("E1")
    fs = [entries(ctx)[pc]["f"] for pc in binned(ctx)]
    fs = [f for f in fs if f1 is not None and f > f1]
    return min(fs) if fs else None


def e6(ctx):
    s = sc(ctx)
    if ctx.event("E5") is None or len(binned(ctx)) < len(s.pieces):
        return None
    return max(entries(ctx)[pc]["f"] for pc in s.pieces)


# ---- plate by the sink, lid closed, home -------------------------------------------------------------------------------
def in_zone(ctx):
    def build():
        s = sc(ctx)
        p, _ = K.obj_pose(ctx, PLATE)
        return np.all(np.abs(p[:, :2] - s.zone_c[:2]) <= s.zone_h, axis=-1)
    return ctx.memo("in_zone", build)


def e7(ctx):
    """The plate at rest in the zone (flat on the counter, still, no body link for 0.2 s: hole 9) after E3, carried in:
    a body link on it within 0.3 s before it landed (hole 7)."""
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    on_tab = K.touching(ctx, K.obj_entities(ctx, PLATE), "table", threshold=K.OBJ_TOUCH_N)
    m = in_zone(ctx) & on_tab & K.still(ctx, PLATE) & ~body_on(ctx, PLATE) & (K.tilt(ctx, PLATE) <= UPRIGHT_DEG * DEG)
    f = B.first_held(m, ctx.hz, HOLD_S, f3 + 1)
    if f is None:
        return None
    off = np.flatnonzero(~on_tab[:f + 1])
    land = int(off[-1]) + 1 if off.size else f
    n = B.n_frames(CARRY_IN_S, ctx.hz)
    return f if body_on(ctx, PLATE)[max(0, land - n):land + 1].any() else None


def e8(ctx):
    starts = [e for e in (ctx.event("E6"), ctx.event("E5"), ctx.event("E1")) if e is not None]
    if not starts:
        return None
    shut = (lid_q(ctx) <= LID_SHUT) & lid_xcheck(ctx) & body_on_lid(ctx)
    return B.first_true(shut, max(starts) + 1)


def e9(ctx):
    a = [ctx.event("E7"), ctx.event("E8")]
    if any(f is None for f in a):
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), max(a) + 1)


EVENTS = [
    Event("E1", "Bin lid opened", e1, "lid angle (from the lid's pose) >= 60 deg, matching the logged angle, a body link "
                                      "on the lid in the 1 s before"),
    Event("E2", "Fork picked up", e2, "a hand's thumb opposing >= 1 long finger on the fork (a tip pinch or a tripod), the fork >= 2 cm up, 0.2 s"),
    Event("E3", "Plate lifted", e3, "a hand grasps the plate (thumb opposing a finger) with it >= 3 cm up, 0.2 s"),
    Event("E4", "Plate held over the bin", e4, "after E3: the held plate reaches over the bin's opening, its lowest rim "
                                               "point no lower than 1 cm below the bin's rim, 0.2 s"),
    Event("E5", "First scrap into the bin", e5, "after E1: a scrap enters the bin and rests inside at the end, the fork, "
                                                "the plate or a hand on it in the 0.5 s before"),
    Event("E6", "All scraps in the bin", e6, "every scrap rests inside the bin at the end, each moved in by the body"),
    Event("E7", "Plate set by the sink", e7, "after E3: flat on the counter inside the mat, still, no body link for "
                                             "0.2 s; a body link on it in the 0.3 s before it landed"),
    Event("E8", "Bin lid closed", e8, "after the scraping (E6, else E5, else E1): lid angle <= 5 deg with a body link "
                                      "on the lid in the 1 s before"),
    Event("E9", "Hands home", e9, "after E7 and E8: both wrists within 5 cm and 30 deg of t = 0"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def first_onset(ctx):
    f = B.first_true(K.touching(ctx, hands(), [PLATE, FORK, BIN]))
    fs = [K.onset(ctx, sd, 0, f) for sd in SIDES] if f is not None else []
    fs = [x for x in fs if x is not None]
    return min(fs) if fs else None


def check_reach(ctx):
    """tv_remote M6's path ratio for the first reach: the first hand to touch a task object, onset -> that touch."""
    best = None
    for sd in SIDES:
        f = B.first_true(K.touching(ctx, hands((sd,)), [PLATE, FORK, BIN]))
        if f is not None and (best is None or f < best[1]):
            best = (sd, f)
    if best is None:
        return ItemResult(0.0, {}, "No hand reached a task object.")
    sd, fe = best
    fs = K.onset(ctx, sd, 0, fe)
    if fs is None or fe <= fs:
        return ItemResult(0.0, {}, "No movement onset before the first touch.")
    rho = S.straightness(K.link_pose(ctx, K.hand(sd).palm)[0][fs:fe + 1])
    return ItemResult(B.ramp(rho, K.PATH_FULL, K.PATH_ZERO), {"rho": rho, "side": sd},
                      f"The first reach: path / straight line = {rho:.2f} (full credit <= {K.PATH_FULL}, 0 at "
                      f"{K.PATH_ZERO}).")


def check_plate_tilt(ctx):
    ob = near_bin(ctx)
    t = float(np.degrees(K.tilt(ctx, PLATE)[ob].max())) if ob.any() else 0.0
    return ItemResult(B.ramp(t, PLATE_TILT_FULL, PLATE_TILT_ZERO), {"max_tilt_deg": t},
                      f"Over the bin the plate tilted at most {t:.0f} deg (full credit <= {PLATE_TILT_FULL:.0f}, 0 at "
                      f"{PLATE_TILT_ZERO:.0f}: tipped, not turned over).")


def check_home_both(ctx):
    r = [K.check_home(sd)(ctx) for sd in SIDES]
    return ItemResult(0.5 * (r[0].score + r[1].score), {"R": r[0].evidence, "L": r[1].evidence},
                      f"{r[0].note} {r[1].note}")


def check_carry_tilt(ctx):
    f7 = ctx.event("E7")
    ob = np.flatnonzero(over_bin(ctx)[:f7])
    a = int(ob[-1]) + 1 if ob.size else (ctx.event("E3") or 0)
    on_tab = K.touching(ctx, K.obj_entities(ctx, PLATE), "table", threshold=K.OBJ_TOUCH_N)
    land = np.flatnonzero(on_tab[a:f7 + 1])
    b = a + int(land[0]) if land.size else f7
    if b <= a:
        return ItemResult(1.0, {}, "No carry between the bin and the mat.")
    t = float(np.degrees(K.tilt(ctx, PLATE)[a:b].max()))
    return ItemResult(B.ramp(t, CARRY_TILT_FULL, CARRY_TILT_ZERO), {"max_tilt_deg": t, "segment": [a, b]},
                      f"Carried to the mat, the plate tilted at most {t:.0f} deg (full credit <= {CARRY_TILT_FULL:.0f}, "
                      f"0 at {CARRY_TILT_ZERO:.0f}).")


def check_fork_scraping(ctx):
    b = binned(ctx)
    if not b:
        return ItemResult(0.0, {}, "No scrap went into the bin.")
    e = entries(ctx)
    good = [pc for pc in b if e[pc]["fork"] and not e[pc]["hand"]]
    return ItemResult(len(good) / len(b), {"by_fork": good, "binned": b},
                      f"{len(good)} of the {len(b)} scraps in the bin were scraped in with the fork and never touched "
                      f"by the hand.")


def plate_held(ctx):
    return held(ctx, PLATE, 1)


def fork_held_pred(ctx):
    return held(ctx, FORK, FORK_MIN_FINGERS)


def last_entry(ctx):
    b = binned(ctx)
    return max(entries(ctx)[pc]["f"] for pc in b) if b else None


def check_plate_grasp(ctx):
    f4 = ctx.event("E4")
    fe = last_entry(ctx)
    if fe is None or fe <= f4:
        fe = min(ctx.T - 1, f4 + B.n_frames(1.0, ctx.hz))
    m = plate_held(ctx)[f4:fe + 1]
    fr = float(m.mean())
    return ItemResult(B.ramp(1 - fr, 0.05, 0.5), {"held_frac": fr},
                      f"The plate was held in a grasp on {fr:.0%} of the frames from over the bin to the last scrap "
                      f"(full credit >= 95 %, 0 at 50 %).")


def check_fork_grasp(ctx):
    on = np.zeros(ctx.T, bool)
    for pc in sc(ctx).pieces:
        on |= K.touching(ctx, [pc], [FORK])
    if not on.any():
        return ItemResult(0.0, {}, "The fork never touched a scrap.")
    fr = float(held(ctx, FORK, FORK_MIN_FINGERS)[on].mean())
    return ItemResult(B.ramp(1 - fr, 0.05, 0.5), {"held_frac": fr},
                      f"The fork was held in a grasp on {fr:.0%} of its scrap contacts (full credit >= 95 %, 0 at 50 %).")


def check_fork_force(ctx):
    on = np.zeros(ctx.T, bool)
    for pc in sc(ctx).pieces:
        on |= K.touching(ctx, [pc], [FORK])
    if not on.any():                     # CHOICE SS-1: no fork-scrap contact = no scraping force to credit
        return ItemResult(0.0, {}, "The fork never touched a scrap.")
    F = K.force(ctx, [FORK], K.obj_entities(ctx, PLATE))
    sel = on & (F > K.OBJ_TOUCH_N)
    if not sel.any():
        return ItemResult(1.0, {"median_N": 0.0}, "The fork never pressed on the plate while scraping.")
    med = float(np.median(F[sel]))
    return ItemResult(B.ramp(med, FORK_N_FULL, FORK_N_ZERO), {"median_N": med},
                      f"Median fork-plate force while scraping {med:.1f} N (full credit <= {FORK_N_FULL:g} N, 0 at "
                      f"{FORK_N_ZERO:g} N).")


def check_scraps_in(ctx):
    s = sc(ctx)
    n = len(binned(ctx))
    return ItemResult(n / len(s.pieces), {"in_bin": n, "of": len(s.pieces)},
                      f"{n} of {len(s.pieces)} scraps are in the bin at the end (each moved in by the body).")


def check_plate_clean(ctx):
    s = sc(ctx)
    left = [pc for pc in s.pieces if on_plate(ctx, pc)[-1]]
    return ItemResult(0.0 if left else 1.0, {"left_on_plate": left},
                      "The plate is free of scraps at the end." if not left else f"{len(left)} scrap(s) still on the plate.")


def check_spill(ctx):
    s = sc(ctx)
    bad = [pc for pc in s.pieces if not in_bin(ctx, pc)[-1] and not on_plate(ctx, pc)[-1]
           and not body_on(ctx, pc)[-1]]
    return ItemResult(B.ramp(len(bad), 0, SPILL_ZERO), {"spilled": bad},
                      "No scrap ended on the counter or the floor." if not bad else
                      f"{len(bad)} scrap(s) ended outside the plate and the bin (0 at {SPILL_ZERO}).")


def check_setdown(ctx):
    """CHOICE SS-2 (AUTHORING 14 hole 21): the peak plate-counter force from 0.3 s before the landing (the first
    frame of the plate-counter contact run that ends at E7, not before E3 / E4) to 0.3 s after E7. E7 is the first
    frame of the 0.2 s hands-off window, so a window around E7 alone misses a slam at the landing followed by a hold of
    > 0.3 s before letting go. A run reaching back to that bound (no landing after it) keeps the old window."""
    f7 = ctx.event("E7")
    lo = max(e for e in (ctx.event("E3"), ctx.event("E4"), 0) if e is not None and e < f7)
    on = K.touching(ctx, K.obj_entities(ctx, PLATE), "table", threshold=K.OBJ_TOUCH_N)
    a = f7
    while a > lo + 1 and on[a - 1]:
        a -= 1
    if a <= lo + 1:
        a = f7
    nw = B.n_frames(SETDOWN_WIN_S, ctx.hz)
    F = K.force(ctx, PLATE, "table")[max(0, a - nw):f7 + nw + 1]
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, SETDOWN_FULL, SETDOWN_ZERO), {"peak_N": pk, "landing_frame": int(a)},
                      f"Peak plate-counter force from the landing ({ctx.fmt_t(a)}) to {SETDOWN_WIN_S:.1f} s after the "
                      f"let-go ({ctx.fmt_t(f7)}): {pk:.1f} N (full credit <= {SETDOWN_FULL:g} N, 0 at "
                      f"{SETDOWN_ZERO:g} N).")


def check_fork_down(ctx):
    s = sc(ctx)
    p, _ = K.obj_pose(ctx, FORK)
    loc = S.qinvrot(s.int_q, p[-1] - s.int_c)
    in_trash = bool(np.all(np.abs(loc) <= s.int_h + 0.01))
    free = not bool(body_on(ctx, FORK)[-1])
    sc_ = 0.0 if in_trash else (1.0 if free else 0.5)
    return ItemResult(sc_, {"fork_in_bin": in_trash, "released": free},
                      "The fork ended in the trash." if in_trash else
                      ("The fork was put down." if free else "The fork is still in the hand at the end."))


def end_lid_shut(ctx, f):
    return bool(lid_q(ctx)[f] <= LID_SHUT)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E4"), ("E2", "<", "E5"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
         ("E6", "<", "E7"), ("E6", "<", "E8"), ("E7", "<", "E9"), ("E8", "<", "E9")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "A person-like time", 3, K.check_time_band(first_onset, "E9", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility([PLATE, FORK], furniture=["table", "chair", f"{BIN}_box"]), multiplier="progress"),
    Item("M5", "motion", "Plate hand", "The plate is tipped over the bin, not turned over", 3, check_plate_tilt,
         gate=K.gate_event("E4", "plate over the bin"), gate_label="E4"),
    Item("M6", "motion", "Both hands", "Both hands return to the lap", 3, check_home_both,
         gate=K.gate_event("E8", "lid closed"), gate_label="E8"),
    Item("M7", "motion", "Plate hand", "The plate is carried level to the sink", 3, check_carry_tilt,
         gate=K.gate_event("E7", "plate by the sink"), gate_label="E7"),
    Item("M8", "motion", "First hand", "A straight first reach", 2, check_reach),
    # ---- Contact (30)
    Item("C1", "contact", "Fork hand", "The scraps are scraped in with the fork, not the fingers", 6,
         check_fork_scraping, gate=K.gate_event("E5", "a scrap in the bin"), gate_label="E5"),
    Item("C2", "contact", "Plate hand", "The plate is held in a grasp over the bin while scraping", 5,
         check_plate_grasp, gate=K.gate_event("E4", "plate over the bin"), gate_label="E4"),
    Item("C3", "contact", "Fork hand", "The fork is held in a grasp while scraping", 5, check_fork_grasp,
         gate=K.gate_event("E5", "a scrap in the bin"), gate_label="E5"),
    Item("C4", "contact", "Fork hand", "Scraping uses a person-like force on the plate", 5, check_fork_force,
         gate=K.gate_event("E5", "a scrap in the bin"), gate_label="E5"),
    Item("C5", "contact", "All links", "Only the hands (and arms on the bin) touch the scene's objects; nothing else "
                                       "is touched", 6, K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C6", "contact", "Plate", "The plate is set down gently", 3,
         check_setdown, gate=K.gate_event("E7", "plate by the sink"), gate_label="E7"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Bin", "The bin lid is opened", 3,
         K.check_event("E1", "Opened at {t}.", "The lid was not lifted to 60 deg by the body (E1 not detected).")),
    Item("X2", "manipulation", "Plate", "The plate is held over the bin", 4,
         K.check_event("E4", "Over the bin at {t}.", "The plate was never held over the bin (E4 not detected).")),
    Item("X3", "manipulation", "Scraps", "**The scraps are in the trash** (the success criterion)", 16, check_scraps_in),
    Item("X4", "manipulation", "Plate", "The plate is free of scraps", 5, check_plate_clean,
         gate=K.gate_event("E3", "plate lifted"), gate_label="E3"),
    Item("X5", "manipulation", "Plate", "The plate is set by the sink", 6,
         K.check_event("E7", "Set by the sink at {t}.", "The plate was not set down on the mat (E7 not detected).")),
    Item("X6", "manipulation", "Bin", "The lid ends closed", 4, K.check_end_state({"lid shut": end_lid_shut}),
         gate=K.gate_event("E8", "lid closed"), gate_label="E8"),
    Item("X7", "manipulation", "Scraps", "No scraps are spilled on the counter or the floor", 4, check_spill,
         gate=K.gate_event("E3", "plate lifted"), gate_label="E3"),
    Item("X8", "manipulation", "Fork", "The fork is put down, not thrown away", 3, check_fork_down,
         gate=K.gate_event("E2", "fork picked up"), gate_label="E2"),
]


def build_rubric() -> Rubric:
    return Rubric(task="scrape_scraps", title="Scrape leftovers into the trash", items=list(ITEMS), events=list(EVENTS))
