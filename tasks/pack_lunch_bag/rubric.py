"""pack_lunch_bag rubric (from the scene's event plan): tasks/pack_lunch_bag/source/rubric.md on simulation
logs, built on hoigenbench.taskkit.rubric (K). The bag is hoigenbench/sim/objects/a33_latch_bag.py (a rigid box bag,
the lid on a passive hinge, the zipper a slider on a passive slide whose tooth lies over the lid's tab at the closed end).

100 = Motion 25 + Contact 30 + Manipulation 45. Judgment calls (numbering = source/rubric.md section 6):
  1. "Unzipped" / "zipped" = the slider's logged position crossing a threshold (NET position, not a path sum: hole 3)
     with a hand or forearm on the slider at the crossing or over >= 50 % of the sweep (kettle_fill's crossing rule).
  2. "In the bag" = the item's centre inside the bag's interior box (the bag's own frame; the bag is free), still, no
     body link on it for >= 0.5 s; "lowered in" = a body link touched it after its centre entered the interior, and it
     came to rest <= 3 cm below the item's lowest point on that last touch (not dropped or thrown in: hole 7).
  3. "Flat on the bottom" = base within 1 cm of the bag's floor, <= 10 deg from the bag's z axis; "on top" = the item's
     lowest point >= the container's top - 5 mm (an apple on the container's edge against the wall: -2.0 mm), read at
     the end in X4 / X5 (0.6 in the bag + 0.4 on top); the events E4 / E5 need the item in the bag only.
  4. Either hand may play each role (AUTHORING 14.1); the steadying hand is whichever hand is not on the slider.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
BAG, CONT, JUICE, APPLE = "bag", "container", "juice", "apple"
ITEMS3 = (CONT, JUICE, APPLE)
LID, SLIDER = "bag_lid", "bag_slider"
BAG_ENTS = [BAG, LID, SLIDER]

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp held >= 0.2 s
OPEN_FRAC = 0.8               # chosen (event plan): unzipped = the slider >= 80 % of its travel toward the open end
CLOSED_TOL_M = 0.015          # derived (packed_rig.json latched_15: 15 mm short the tooth still holds the lid at 0.54 deg
                              # under 10 N; latch_rig.json: the slider rebounds <= 10 mm off its end stop; tooth over the
                              # tab while the offset < (25 + 16) / 2 = 20.5 mm)
LID_OPEN = 60 * DEG           # chosen: the lid lifted >= 60 deg (the opening clear for the container)
LID_SHUT = 3 * DEG            # chosen (event plan): shut = <= 3 deg (rig: shut over the packed items at -0.08 deg)
CROSS_S = 0.3                 # chosen (as kettle_fill): a hand on the part within 0.3 s of the crossing
SWEEP_FRAC = 0.5              # chosen (as kettle_fill): ... or on >= 50 % of the frames of the sweep
LID_TOUCH_N = 0.1             # derived (task v3): a hand lifting the 50 g lid by its front edge carries the
                              # lid's own edge load, 0.25-0.37 N (m g / 2 x cos q + hinge friction / 0.166 m), under the
                              # kit's chosen 0.5 N body touch; 0.1 N = 0.4 x the static load, 10 x the 0.01 N object level
FLOOR_TOL = 0.010             # chosen (as bottle_backpack POCKET_Z): the container's base within 1 cm of the floor
FLAT_TILT = 10 * DEG          # chosen: "flat" = <= 10 deg from the bag's z axis (drop_tilt rig: a 15 deg release lands 0.01)
ON_TOP_TOL = 0.005            # derived: an apple on the container's edge against the wall (25 mm gap) sits 2.0 mm
                              # under the top (v2 apple_oblate 38 x 33 mm semi-axes; v1 sphere r 38 mm: 2.3); + margin (chosen)
DROP_MAX = 0.03               # chosen: released <= 3 cm above where it comes to rest (digits in the 25-37 mm gaps; v4)
TAP_S = 0.3                   # chosen: a touch run <= 0.3 s on an item already free >= RELEASE_S is a tap, not the release (PL-Q1)
RELEASE_S = 0.5               # chosen (hole 9, as bottle_backpack): no body link on the item for >= 0.5 s, the item still
BAG_UPRIGHT = 15 * DEG        # chosen: the bag ends standing on its floor
STEADY_FRAC = 0.5             # chosen: the other hand on the bag on >= 50 % of the frames the slider moves
SLIDE_V = 0.01                # chosen: "the slider moves" = |dq/dt| > 1 cm/s
PULL_DIGIT_FRAC = 0.8         # chosen (as refill_soap's cap digits): a thumb and a finger on the slider on >= 80 % of
                              # the frames a hand moves it
TIME_FULL, TIME_ZERO = 45.0, 85.0      # estimate: a person ~20-25 s (unzip 2, lid 1.5, container 3, juice 2.5, apple 2.5,
                                       # lid 1.5, zip 2, steadying and regrips; no timed source) x 2 / chosen (episode 90 s)
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)      # derived 4.5-6.2 (the grip-load v2, AUTHORING 7.4) / chosen 0-points
SET_FULL = {CONT: 12.0, JUICE: 10.0, APPLE: 10.0}     # chosen: peak net support force at the landing ~5x the item's
                                                      # weight (2.5 / 2.1 / 1.8 N) full credit (the template's ratio)
SET_ZERO = {CONT: 35.0, JUICE: 30.0, APPLE: 30.0}     # chosen: ~15x the weight, 0 points (the template's ratio)
SETDOWN_WIN_S = 0.3           # chosen (the kit's check_force_cap window; hole 21)
DROP_FULL, DROP_ZERO = 0.1, 0.5        # chosen (as kettle_fill / bottle_backpack): longest time an item is neither held,
                                       # touched nor resting (s)
TILT_FULL, TILT_ZERO = 20.0, 45.0      # chosen (the template's): the container carried level (the sandwich stays put)
HOME_FULL, HOME_ZERO = 0.05, 0.20      # as drink_water / tv_remote M8

ALLOWED = {**K.ALLOWED_SEATED,
           "hands": [BAG, LID, SLIDER, CONT, JUICE, APPLE, "table:top"],
           "forearms": ["table:top", BAG, LID, SLIDER, CONT, JUICE, APPLE]}     # hole 18: the arm on the bag's rim


# ---- scene + signals -------------------------------------------------------------------------------------------------
def bag_const(ctx) -> dict:
    return ctx.C["objects"][BAG]


def slider_q(ctx) -> np.ndarray:
    return K.joint_q(ctx, SLIDER, key="bag_slider_q")


def lid_q(ctx) -> np.ndarray:
    return K.joint_q(ctx, LID, key="bag_lid_q")


def travel(ctx) -> float:
    return float(bag_const(ctx)["joints"]["slider"]["travel"])


def hand_links(ctx) -> list[str]:
    return list(K.hand("R").links) + list(K.hand("L").links)


def actors(ctx) -> list[str]:
    return hand_links(ctx) + K.body_group("forearms")


def _corners(c: dict) -> np.ndarray:
    lo, hi = (np.asarray(v, float) for v in c["aabb"])
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def local(ctx, obj) -> dict:
    """In the bag's frame: the item's centre (T, 3), its lowest and highest points (T,), its tilt from the bag's z (T,)."""
    def build():
        pb, qb = K.obj_pose(ctx, BAG)
        p, q = K.obj_pose(ctx, obj)
        c = ctx.C["objects"][obj]
        qrel = S.qmul(S.qconj(qb), q)
        if obj == APPLE:                            # an ellipsoid (v2 apple_oblate; v1 a sphere): origin at its lowest point
            part = (c.get("catalog_parts") or [{}])[0]
            if part.get("primitive") in ("sphere", "ellipsoid"):
                sz = np.asarray(part["size"], float)
                ax = np.broadcast_to(sz, (3,)) if sz.size == 1 else sz
                off = np.asarray(part["pos"], float)
            else:
                r = float(c.get("radius") or 0.5 * (c["aabb"][1][2] - c["aabb"][0][2]))
                ax, off = np.array([r, r, r]), np.array([0.0, 0.0, r])
            ctr = S.qinvrot(qb, p - pb) + S.qrot(qrel, np.broadcast_to(off, p.shape))
            u = S.qinvrot(qrel, np.broadcast_to([0.0, 0.0, 1.0], p.shape))    # the bag's z in the apple's frame
            h = np.sqrt(np.sum((u * ax) ** 2, axis=1))                          # exact half-extent along it
            lo, hi = ctr[:, 2] - h, ctr[:, 2] + h
        else:
            cn = _corners(c)
            pts = np.stack([S.qinvrot(qb, p - pb) + S.qrot(qrel, np.broadcast_to(v, p.shape)) for v in cn], axis=1)
            ctr = pts.mean(axis=1)
            lo, hi = pts[:, :, 2].min(axis=1), pts[:, :, 2].max(axis=1)
        tl = S.tilt(qrel, np.array([0.0, 0.0, 1.0]))
        return {"ctr": ctr, "lo": lo, "hi": hi, "tilt": tl}
    return ctx.memo(("local", obj), build)


def inside(ctx, obj) -> np.ndarray:
    def build():
        box = bag_const(ctx)["interior_box_local"]
        lo, hi = np.asarray(box["lo"], float), np.asarray(box["hi"], float)
        c = local(ctx, obj)["ctr"]
        return np.all((c >= lo) & (c <= hi), axis=1)
    return ctx.memo(("inside", obj), build)


def bag_upright(ctx) -> np.ndarray:
    return K.tilt(ctx, BAG) <= BAG_UPRIGHT


def hands_off(ctx, obj) -> np.ndarray:
    return ~K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, obj))


def body_on(ctx, obj) -> np.ndarray:
    return K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, obj))


def flat_on_floor(ctx) -> np.ndarray:
    t = float(bag_const(ctx)["wall"])
    L = local(ctx, CONT)
    return inside(ctx, CONT) & (L["lo"] <= t + FLOOR_TOL) & (L["tilt"] <= FLAT_TILT)


def on_top(ctx, obj) -> np.ndarray:
    return inside(ctx, obj) & (local(ctx, obj)["lo"] >= local(ctx, CONT)["hi"] - ON_TOP_TOL)


def release_frame(ctx, obj, f: int, tf: np.ndarray) -> int:
    """CHOICE PL-Q1 (AUTHORING 14 hole 4): the release = the end of the last body-touch run before f that is not a
    TAP, a tap being a run of <= TAP_S that starts after the item was free of the body for >= RELEASE_S (a fingertip tap
    on an item that has already landed). The last touch otherwise (as before)."""
    on = np.zeros(f + 1, bool)
    on[tf] = True
    s0, s1 = B.runs(on)                                    # runs [s0, s1) of body touch
    n_tap, n_free = B.n_frames(TAP_S, ctx.hz), B.n_frames(RELEASE_S, ctx.hz)
    for k in range(len(s0) - 1, -1, -1):
        gap = s0[k] - (s1[k - 1] if k > 0 else 0)
        if k > 0 and s1[k] - s0[k] <= n_tap and gap >= n_free:
            continue
        return int(s1[k]) - 1
    return int(tf[-1])


def lowered_in(ctx, obj, f) -> dict:
    """The last body touch before frame f came after the item's centre entered the interior (the last entry before f),
    and the item's lowest point then was <= DROP_MAX above its lowest point at f (hole 7)."""
    ins = inside(ctx, obj)[:f + 1]
    outs = np.flatnonzero(~ins)
    entry = int(outs[-1]) + 1 if outs.size else 0
    tf = np.flatnonzero(body_on(ctx, obj)[:f + 1])
    if not tf.size:
        return {"ok": False, "entry": entry, "last_touch": None, "drop_m": None}
    lt = release_frame(ctx, obj, f, tf)                    # CHOICE PL-Q1: the end of the grasp, not a later tap
    lo = local(ctx, obj)["lo"]
    drop = float(lo[lt] - lo[f])
    return {"ok": bool(lt >= entry and drop <= DROP_MAX), "entry": entry, "last_touch": lt, "drop_m": drop}


def first_put(ctx, obj, cond: np.ndarray, start, lowered: bool = True) -> int | None:
    """First frame >= start from which cond & still & no body link on obj & bag upright hold for RELEASE_S, and (lowered)
    the item was lowered in (each candidate window checked in turn)."""
    if start is None:
        return None
    ok = cond & K.still(ctx, obj) & hands_off(ctx, obj) & bag_upright(ctx)
    n = B.n_frames(RELEASE_S, ctx.hz)
    s0, s1 = B.runs(ok)
    for a, b in zip(s0, s1):
        a = max(int(a), int(start))
        if b - a >= n and (not lowered or lowered_in(ctx, obj, a)["ok"]):
            return a
    return None


def container_in(ctx) -> int | None:
    """The container lies flat on the bottom, let go (however it got there): the start of the small items and the lid.
    E3 (and X3) also need it lowered in; a dropped container costs X3 / C6, not the rest of the chain (no cliff)."""
    return ctx.memo("container_in", lambda: first_put(ctx, CONT, flat_on_floor(ctx), K._start(ctx, "E2"),
                                                       lowered=False))


def crossings(ctx, q, thr, up, ents, start, touch_n=None) -> list[int]:
    """kettle_fill's rule: frames >= start where q crosses thr with a hand / forearm on `ents` within CROSS_S of the
    crossing or on >= SWEEP_FRAC of the sweep. touch_n: the touch level (default the kit's 0.5 N body touch)."""
    if start is None:
        return []
    touch = K.touching(ctx, actors(ctx), list(ents), threshold=touch_n)
    w = B.n_frames(CROSS_S, ctx.hz)
    side = q >= thr if up else q <= thr
    out = []
    for f in np.nonzero(side[1:] & ~side[:-1])[0] + 1:
        if f < start:
            continue
        s0 = f
        while s0 > 0 and (q[s0 - 1] < q[s0] if up else q[s0 - 1] > q[s0]):
            s0 -= 1
        near = bool(touch[max(0, f - w):f + w + 1].any())
        sweep = B.frac(touch[s0:f + 1]) >= SWEEP_FRAC if f > s0 else False
        if near or sweep:
            out.append(int(f))
    return out


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    cr = crossings(ctx, slider_q(ctx), (1 - OPEN_FRAC) * travel(ctx), False, [SLIDER], 0)
    return cr[0] if cr else None


def e2(ctx):
    cr = crossings(ctx, lid_q(ctx), LID_OPEN, True, [LID], 0, touch_n=LID_TOUCH_N)   # task v3
    return cr[0] if cr else None


def e3(ctx):
    return first_put(ctx, CONT, flat_on_floor(ctx), K._start(ctx, "E2"))


def _after(f):
    return None if f is None else f + 1


def e4(ctx):
    return first_put(ctx, JUICE, inside(ctx, JUICE), _after(container_in(ctx)))


def e5(ctx):
    return first_put(ctx, APPLE, inside(ctx, APPLE), _after(container_in(ctx)))


def e6(ctx):
    """After the container is in (flat on the bottom, let go) and after the small items that went in (E4 / E5 when detected): a missed small item
    costs its own items, not the lid and the zip (no cliff: AUTHORING section 14 "a cliff after an event")."""
    fs = [container_in(ctx), ctx.event("E4"), ctx.event("E5")]
    if fs[0] is None:
        return None
    cr = crossings(ctx, lid_q(ctx), LID_SHUT, False, [LID], max(f for f in fs if f is not None) + 1)
    return cr[0] if cr else None


def e7(ctx):
    cr = crossings(ctx, slider_q(ctx), travel(ctx) - CLOSED_TOL_M, True, [SLIDER], K._start(ctx, "E6"))
    return cr[0] if cr else None


def e8(ctx):
    ok = K.home_mask(ctx, "R") & K.home_mask(ctx, "L")
    return B.first_true(ok, B.after(ctx.event("E7")))


EVENTS = [
    Event("E1", "Bag unzipped", e1, "slider <= 20 % of its travel from the open end, a hand / forearm on the slider within "
                                    "0.3 s of the crossing or over >= 50 % of the sweep"),
    Event("E2", "Lid opened", e2, "lid >= 60 deg, a hand / forearm on the lid (> 0.1 N, task v3) at the crossing or over the sweep"),
    Event("E3", "Container flat on the bottom", e3, "after E2: inside the bag, base <= 1 cm over the floor, <= 10 deg from "
                                                    "the bag's axis, still, no body on it for 0.5 s, bag upright; lowered "
                                                    "in (touched inside the bag, released <= 3 cm above its rest)"),
    Event("E4", "Juice box in the bag", e4, "after the container lies flat on the bottom: centre inside the bag, still, no body on it for 0.5 s, bag upright; "
                                            "lowered in (on top is scored in X4)"),
    Event("E5", "Apple in the bag", e5, "as E4 for the apple (on top is scored in X5)"),
    Event("E6", "Lid closed", e6, "after the container lies flat on the bottom (and after E4 / E5 when detected): lid <= 3 deg, a hand / forearm on the lid "
                                  "at the crossing or over the sweep"),
    Event("E7", "Bag zipped", e7, "after E6: slider within 15 mm of its closed end (tooth over the tab), a hand / forearm on "
                                  "the slider at the crossing or over the sweep"),
    Event("E8", "Hands home", e8, "after E7: both wrists within 5 cm / 30 deg of their start, stationary"),
]


# ---- checks ----------------------------------------------------------------------------------------------------------
def check_time(ctx):
    on = [f for f in (K.onset(ctx, s) for s in ("R", "L")) if f is not None]
    f7 = ctx.event("E7")
    if not on or f7 is None:
        return ItemResult(0.0, {}, "The bag was never zipped closed again (E7): the whole task was not done, no time to "
                                   "judge.")
    dt = (f7 - min(on)) / ctx.hz
    return ItemResult(B.ramp(dt, TIME_FULL, TIME_ZERO), {"seconds": dt},
                      f"From the first hand movement to the bag zipped closed: {dt:.1f} s (full credit <= "
                      f"{TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def holder(ctx, obj) -> str:
    n = {s: int(K.grasped_by(ctx, s, obj).holds.sum()) for s in ("R", "L")}
    return "L" if n["L"] > n["R"] else "R"


def check_plaus(ctx):
    return K.check_plausibility([BAG, CONT, JUICE, APPLE], reach=(holder(ctx, CONT), ("onset", "E1"), "E1"))(ctx)


def check_home(ctx):
    rs = [K.check_home(s, HOME_FULL, HOME_ZERO)(ctx) for s in ("R", "L")]
    return ItemResult(float(np.mean([r.score for r in rs])), {"R": rs[0].evidence, "L": rs[1].evidence},
                      "Both hands return to where they started: right: " + rs[0].note + " Left: " + rs[1].note)


def check_carry_level(ctx):
    """The container carried level: its peak tilt over the frames it is held up (lifted, a hand grasping it) before E3."""
    f3 = ctx.event("E3")
    hi = f3 if f3 is not None else ctx.T
    held = (K.grasped_by(ctx, "R", CONT).holds | K.grasped_by(ctx, "L", CONT).holds) & K.lifted(ctx, CONT)
    m = held.copy()
    m[hi:] = False
    if not m.any():
        return ItemResult(0.0, {}, "The container was never carried in a grasp.")
    t = float(np.degrees(K.tilt(ctx, CONT)[m].max()))
    return ItemResult(B.ramp(t, TILT_FULL, TILT_ZERO), {"max_tilt_deg": t},
                      f"While carried, the container tilted at most {t:.0f} deg (full credit <= {TILT_FULL:.0f}, 0 at "
                      f"{TILT_ZERO:.0f}).")


def slide_frames(ctx) -> np.ndarray:
    """Frames on which the slider moves (|dq/dt| > SLIDE_V) with a hand on it."""
    def build():
        v = np.abs(np.gradient(slider_q(ctx))) * ctx.hz
        return (v > SLIDE_V) & K.touching(ctx, hand_links(ctx), SLIDER)
    return ctx.memo("slide_frames", build)


def check_steady(ctx):
    m = slide_frames(ctx)
    if not m.any():
        return ItemResult(0.0, {}, "No hand ever moved the slider.")
    on = {s: int((K.touching(ctx, K.hand(s).links, SLIDER) & m).sum()) for s in ("R", "L")}
    other = "L" if on["R"] >= on["L"] else "R"
    st = K.touching(ctx, K.hand(other).links, [BAG, LID])
    v = float((m & st).sum() / m.sum())
    return ItemResult(float(min(1.0, v / STEADY_FRAC)), {"steady_frac": v, "steadying_hand": other},
                      f"While a hand moved the slider, the other hand ({other}) was on the bag {v:.0%} of the time "
                      f"(full credit >= {STEADY_FRAC:.0%}).")


def check_pull_digits(ctx):
    m = slide_frames(ctx)
    if not m.any():
        return ItemResult(0.0, {}, "No hand ever moved the slider.")
    ok = np.zeros(ctx.T, bool)
    for s in ("R", "L"):
        H = K.hand(s)
        th = K.touching(ctx, [l for l in H.links if "thumb" in l.lower()], SLIDER)
        fi = K.touching(ctx, [l for l in H.links if any(d in l.lower() for d in ("index", "middle", "ring", "pinky"))],
                        SLIDER)
        ok |= th & fi
    v = float((m & ok).sum() / m.sum())
    return ItemResult(float(min(1.0, v / PULL_DIGIT_FRAC)), {"pinch_frac": v},
                      f"While a hand moved the slider, a thumb and a finger pinched it {v:.0%} of the time (full credit "
                      f">= {PULL_DIGIT_FRAC:.0%}).")


def check_grip(ctx):
    rs = []
    for o in ITEMS3:
        g = K.grip_load(ctx, holder(ctx, o), o)
        if g["ratio"] is not None:
            rs.append((o, g["ratio"], K.band(g["ratio"], *GRIP_BAND)))
    if not rs:
        return ItemResult(0.0, {}, "No item was ever held up by one hand: grip / load not measured.")
    s = float(np.mean([r[2] for r in rs]))
    return ItemResult(s, {o: round(r, 2) for o, r, _ in rs},
                      "Grip / load (sum of the holding hand's normal forces / m|a - g|, median over held frames): " +
                      ", ".join(f"{o} {r:.1f}" for o, r, _ in rs) + f" (full credit {GRIP_BAND[1]}-{GRIP_BAND[2]}, 0 "
                      f"below {GRIP_BAND[0]} or above {GRIP_BAND[3]}; the mean over the items held).")


def check_drop(ctx):
    """Hole 19: an item may be parked; a miss is a frame on which it is neither grasped, nor touched by the body, nor
    resting on the table, the bag or another item, from its first lift to its placement event (else the end)."""
    worst, ev = 0.0, {}
    any_lift = False
    for o, e in ((CONT, "E3"), (JUICE, "E4"), (APPLE, "E5")):
        lift = B.first_true(K.lifted(ctx, o), 0)
        if lift is None:
            continue
        any_lift = True
        f = ctx.event(e)
        hi = f if f is not None else ctx.T
        others = [x for x in ITEMS3 if x != o]
        rest = K.touching(ctx, K.obj_entities(ctx, o), K.support_entities(ctx) + BAG_ENTS + others,
                          threshold=K.OBJ_TOUCH_N)
        free = ~(rest | body_on(ctx, o))
        longest, run = 0, 0
        for v in free[lift:hi]:
            run = run + 1 if v else 0
            longest = max(longest, run)
        ev[o] = longest / ctx.hz
        worst = max(worst, longest / ctx.hz)
    if not any_lift:
        return ItemResult(0.0, {}, "No item was ever lifted.")
    return ItemResult(B.ramp(worst, DROP_FULL, DROP_ZERO), {"longest_free_s": ev},
                      f"From each item's lift to its placement it is held, touched or resting except for at most "
                      f"{worst:.2f} s in a row (full credit <= {DROP_FULL} s, 0 at {DROP_ZERO} s).")


def net_force(ctx, ents, links) -> np.ndarray:
    """(T, 3) NET force the entities `links` exert on `ents` (sum of force x normal into ents; hole 2; kettle_fill's)."""
    ct = ctx.ct
    idx = ct.records(list(links), list(ents))
    out = np.zeros((ctx.T, 3))
    if len(idx) == 0:
        return out
    lo, hi = ct.per_record_lo_hi()
    E = ct.ids(list(ents))
    sgn = np.where(np.isin(hi[idx], E), 1.0, -1.0)
    w = ct.force_[idx] * sgn
    for k in range(3):
        out[:, k] = np.bincount(ct.frame[idx], weights=w * ct.normal_[idx, k], minlength=ctx.T)[:ctx.T]
    return out


def setdown_peak(ctx, obj, eid) -> tuple[float, int] | None:
    """Hole 21: the peak net force of the bag and the other items on obj from SETDOWN_WIN_S before the landing (the first
    frame of the support-contact run that ends at the event) to SETDOWN_WIN_S after the event."""
    f = ctx.event(eid)
    if f is None:
        return None
    sup = BAG_ENTS + [x for x in ITEMS3 if x != obj]
    on = K.touching(ctx, K.obj_entities(ctx, obj), sup, threshold=K.OBJ_TOUCH_N)
    a = f
    while a > 0 and on[a - 1]:
        a -= 1
    nw = B.n_frames(SETDOWN_WIN_S, ctx.hz)
    F = net_force(ctx, K.obj_entities(ctx, obj), sup)[max(0, a - nw):f + nw + 1]
    return (float(np.linalg.norm(F, axis=1).max()) if len(F) else 0.0), int(a)


def check_setdown(objs_events):
    def check(ctx):
        sc, ev, notes = [], {}, []
        for o, e in objs_events:
            r = setdown_peak(ctx, o, e)
            if r is None:
                sc.append(0.0)
                notes.append(f"{o}: not placed ({e})")
                continue
            pk, a = r
            sc.append(B.ramp(pk, SET_FULL[o], SET_ZERO[o]))
            ev[o] = {"peak_net_N": pk, "landing_frame": a}
            notes.append(f"{o} {pk:.1f} N (full <= {SET_FULL[o]:g}, 0 at {SET_ZERO[o]:g})")
        return ItemResult(float(np.mean(sc)), ev, "Peak net support force from the landing to 0.3 s after the let-go: " +
                          "; ".join(notes) + ".")
    return check


def check_container(ctx):
    f3 = ctx.event("E3")
    parts = {"placed flat on the bottom (E3)": f3 is not None, "still flat on the bottom at the end": bool(flat_on_floor(ctx)[-1]),
             "no body on it at the end": bool(hands_off(ctx, CONT)[-1])}
    ok = all(parts.values())
    return ItemResult(float(ok), parts, "The container lies flat on the bag's bottom at the end." if ok else
                      "Not flat on the bottom on its own at the end: " + ", ".join(k for k, v in parts.items() if not v) +
                      " failed.")


def check_item(obj, eid, what):
    def check(ctx):
        f = ctx.event(eid)
        if f is None:
            return ItemResult(0.0, {}, f"The {what} was never lowered into the bag and let go ({eid}).")
        ins, top, off = bool(inside(ctx, obj)[-1]), bool(on_top(ctx, obj)[-1]), bool(hands_off(ctx, obj)[-1])
        s = (0.6 * ins + 0.4 * (ins and top)) * off
        return ItemResult(float(s), {"inside_end": ins, "on_top_end": top, "hands_off_end": off},
                          f"The {what} was put in at {ctx.fmt_t(f)}; at the end it is "
                          f"{'inside' if ins else 'NOT inside'} the bag, {'on top of' if top else 'not on'} the container, "
                          f"{'with no hand on it' if off else 'still touched'} (0.6 inside + 0.4 on top, hands off).")
    return check


def check_lid_closed(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return ItemResult(0.0, {}, "The lid was never closed by a hand over the packed items (E6).")
    end = float(lid_q(ctx)[-1])
    ok = end <= LID_SHUT
    return ItemResult(float(ok), {"lid_end_deg": float(np.degrees(end))},
                      f"Lid closed at {ctx.fmt_t(f6)}; at the end it is at {np.degrees(end):.1f} deg "
                      f"({'shut' if ok else 'open'}: shut <= {np.degrees(LID_SHUT):.0f} deg).")


def check_zipped(ctx):
    f7 = ctx.event("E7")
    sq, lq = float(slider_q(ctx)[-1]), float(lid_q(ctx)[-1])
    parts = {"zipped by a hand (E7)": f7 is not None,
             "slider at the closed end at the end": sq >= travel(ctx) - CLOSED_TOL_M,
             "lid shut at the end": lq <= LID_SHUT, "bag upright at the end": bool(bag_upright(ctx)[-1])}
    ok = all(parts.values())
    return ItemResult(float(ok), {**parts, "slider_end_mm": 1000 * sq},
                      "The bag ends zipped closed (slider at its closed end, lid shut, upright)." if ok else
                      "Not zipped closed at the end: " + ", ".join(k for k, v in parts.items() if not v) + " failed.")


def check_bag_upright(ctx):
    ok = bool(bag_upright(ctx)[-1])
    t = float(np.degrees(K.tilt(ctx, BAG)[-1]))
    on = bool(K.touching(ctx, [BAG], "table", threshold=K.OBJ_TOUCH_N)[-1])
    return ItemResult(float(ok and on), {"tilt_deg": t, "on_table": on},
                      f"At the end the bag stands {'upright' if ok else 'tipped'} ({t:.0f} deg; limit "
                      f"{np.degrees(BAG_UPRIGHT):.0f}) {'on' if on else 'off'} the table.")


G2, G3, G7 = (K.gate_event("E2", "lid opened"), K.gate_event("E3", "container in"), K.gate_event("E7", "bag zipped"))

ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "The steps happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E3", "<", "E5"), ("E4", "<", "E6"),
                        ("E5", "<", "E6"), ("E6", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole task takes a person-like time", 4, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, check_plaus, multiplier="progress"),
    Item("M5", "motion", "Container", "The sandwich container is carried level", 4, check_carry_level),
    Item("M6", "motion", "Hands", "\"Both hands then return to the lap\"", 4, check_home, gate=G7, gate_label="E7"),
    # ---- Contact (30)
    Item("C1", "contact", "Other hand", "The other hand steadies the bag while the slider moves", 5, check_steady),
    Item("C2", "contact", "Fingertips", "The pull tab is pinched between a thumb and a finger", 4, check_pull_digits),
    Item("C3", "contact", "All links", "Only the hands (and forearms on the table / bag) touch things", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Hand", "The grip force on the items is person-like", 4, check_grip),
    Item("C5", "contact", "Hands", "No item is dropped between its lift and its placement", 4, check_drop),
    Item("C6", "contact", "Container", "The container is set down gently on the bag's bottom", 4,
         check_setdown([(CONT, "E3")]), gate=G3, gate_label="E3"),
    Item("C7", "contact", "Items", "The juice box and the apple are set down gently", 3,
         check_setdown([(JUICE, "E4"), (APPLE, "E5")])),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Slider", "The bag is unzipped fully by a hand", 8,
         K.check_event("E1", "Unzipped at {t}.", "The slider was never moved to the open end by a hand (E1).")),
    Item("X2", "manipulation", "Lid", "The lid is opened by a hand", 2,
         K.check_event("E2", "Opened at {t}.", "The lid was never opened by a hand (E2).")),
    Item("X3", "manipulation", "Container", "**The container lies flat on the bottom** (the success criterion)", 8,
         check_container),
    Item("X4", "manipulation", "Juice box", "**The juice box is in the bag on top of the container** (the success "
         "criterion)", 5, check_item(JUICE, "E4", "juice box")),
    Item("X5", "manipulation", "Apple", "**The apple is in the bag on top of the container** (the success criterion)", 5,
         check_item(APPLE, "E5", "apple")),
    Item("X6", "manipulation", "Lid", "The lid is closed by a hand over the packed items", 4, check_lid_closed),
    Item("X7", "manipulation", "Slider", "**The bag is fully zipped** (the success criterion)", 10, check_zipped),
    Item("X8", "manipulation", "Bag", "The bag ends standing upright on the table", 3, check_bag_upright,
         gate=G2, gate_label="E2"),
]


def build_rubric() -> Rubric:
    return Rubric(task="pack_lunch_bag", title="Pack a child's lunch bag", items=list(ITEMS), events=list(EVENTS))
