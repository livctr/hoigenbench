"""pack_handbag rubric: tasks/pack_handbag/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K); the bag signals are tasks/pack_lunch_bag's (the same builder, a33_latch_bag, at handbag
size), the keys hang on a36_key_stand's peg (hoigenbench/sim/objects/a36_keys.py).

100 = Motion 25 + Contact 30 + Manipulation 45. Judgment calls (numbering = source/rubric.md section 6):
  1. "Unzipped" / "zipped" = the slider's logged position crossing a threshold (NET position: hole 3) with a hand or
     forearm on the slider at the crossing or over >= 50 % of the sweep (kettle_fill's crossing rule).
  2. "Keys off the hook" = the ring's centre > 2 cm from the peg's axis segment (the peg no longer through the hole), the
     ring touching nothing of the stand, a body link on the keys, held 0.2 s.
  3. "Inside" = the item's centre inside the bag's interior box (the bag's own frame), still, no body link on it for
     0.5 s; "put in" = released over the opening: on the last body touch the item's centre was over the interior's
     footprint and its lowest point <= 5 cm over the rim (dropping keys or a wallet into an open bag from just above it
     is normal; a toss from farther is not: hole 7).
  4. Either hand may play each role (AUTHORING 14.1); the items go in in any order.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
BAG, WALLET, PHONE, KEYS, HOOK = "bag", "wallet", "phone", "keys", "hook"
ITEMS3 = (WALLET, PHONE, KEYS)
LID, SLIDER = "bag_lid", "bag_slider"
BAG_ENTS = [BAG, LID, SLIDER]
APPLE = None                  # (shared helpers: no sphere in this task)

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp held >= 0.2 s
OPEN_FRAC = 0.8               # chosen (as pack_lunch_bag): unzipped = the slider >= 80 % of its travel toward the open end
CLOSED_TOL_M = 0.015          # derived (pack_lunch_bag's packed_rig: 15 mm short the tooth still holds the lid; the same
                              # 25 mm tab and 16 mm tooth here; keys_rig.json latched: 0.61 deg under 5 N)
LID_OPEN = 60 * DEG           # chosen (as pack_lunch_bag)
LID_SHUT = 3 * DEG            # chosen (as pack_lunch_bag)
CROSS_S = 0.3                 # chosen (as kettle_fill): a hand on the part within 0.3 s of the crossing
SWEEP_FRAC = 0.5              # chosen (as kettle_fill): ... or on >= 50 % of the frames of the sweep
OFF_PEG_M = 0.02              # derived: the peg is through the hole while the ring's centre is within ring r 13 mm + wire
                              # 1.2 + peg r 3 = 17.2 mm of its axis; + chosen margin
OVER_RIM_M = 0.05             # chosen: released with its lowest point <= 5 cm over the rim, over the opening
TAP_S = 0.3                   # chosen: a touch run <= 0.3 s on an item already free >= RELEASE_S is a tap, not the release (PH-Q1)
RELEASE_S = 0.5               # chosen (hole 9, as pack_lunch_bag)
BAG_UPRIGHT = 15 * DEG        # chosen (as pack_lunch_bag)
STEADY_FRAC = 0.5             # chosen (as pack_lunch_bag)
SLIDE_V = 0.01                # chosen (as pack_lunch_bag)
PULL_DIGIT_FRAC = 0.8         # chosen (as pack_lunch_bag)
TIME_FULL, TIME_ZERO = 45.0, 85.0      # estimate: a person ~20-25 s (unzip 2, keys 3, wallet 3, phone 3, lid 1.5, zip 2,
                                       # regrips; no timed source) x 2 / chosen (episode 90 s)
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)      # derived 4.5-6.2 (H's grip-load v2, AUTHORING 7.4) / chosen 0-points
DROP_FULL, DROP_ZERO = 0.1, 0.5        # chosen (as pack_lunch_bag): longest time an item is neither held, touched nor
                                       # resting (s), from its lift to its release over the bag
PUSH_FULL, PUSH_ZERO = 0.03, 0.10      # chosen: wallet / phone slid <= 3 cm on the table before they are lifted (full),
                                       # 0 at 10 cm (a thin phone may be slid a little to get the fingertips under it)
STAND_F_FULL, STAND_F_ZERO = 0.5, 2.0  # chosen: peak NET stand-on-keys force while the hand takes them off (~2x / 8x the
                                       # ring's 0.25 N weight; lifted off it reads 0, keys_rig lift_off)
HOME_FULL, HOME_ZERO = 0.05, 0.20      # as drink_water / tv_remote M8

ALLOWED = {**K.ALLOWED_SEATED,
           "hands": [BAG, LID, SLIDER, WALLET, PHONE, KEYS, HOOK, "table:top"],
           "forearms": ["table:top", BAG, LID, SLIDER, WALLET, PHONE, KEYS, HOOK]}     # hole 18: the arm on the rim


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
        if obj == APPLE:                            # a sphere: origin at its lowest point (catalog frame)
            r = float(c.get("radius") or 0.5 * (c["aabb"][1][2] - c["aabb"][0][2]))
            ctr = S.qinvrot(qb, p - pb) + S.qrot(qrel, np.broadcast_to([0.0, 0.0, r], p.shape))
            lo, hi = ctr[:, 2] - r, ctr[:, 2] + r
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
        if b - a >= n and (not lowered or released_over(ctx, obj, a)["ok"]):
            return a
    return None


def crossings(ctx, q, thr, up, ents, start) -> list[int]:
    """kettle_fill's rule: frames >= start where q crosses thr with a hand / forearm on `ents` within CROSS_S of the
    crossing or on >= SWEEP_FRAC of the sweep."""
    if start is None:
        return []
    touch = K.touching(ctx, actors(ctx), list(ents))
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
def holder(ctx, obj) -> str:
    n = {s: int(K.grasped_by(ctx, s, obj).holds.sum()) for s in ("R", "L")}
    return "L" if n["L"] > n["R"] else "R"


def check_plaus(ctx):
    return K.check_plausibility([BAG, WALLET, PHONE, KEYS], reach=(holder(ctx, WALLET), ("onset", "E1"), "E1"))(ctx)


def check_home(ctx):
    rs = [K.check_home(s, HOME_FULL, HOME_ZERO)(ctx) for s in ("R", "L")]
    return ItemResult(float(np.mean([r.score for r in rs])), {"R": rs[0].evidence, "L": rs[1].evidence},
                      "Both hands return to where they started: right: " + rs[0].note + " Left: " + rs[1].note)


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


def check_zipped(ctx):
    f7 = ctx.event("E8")
    sq, lq = float(slider_q(ctx)[-1]), float(lid_q(ctx)[-1])
    parts = {"zipped by a hand (E8)": f7 is not None,
             "slider at the closed end at the end": sq >= travel(ctx) - CLOSED_TOL_M,
             "lid shut at the end": lq <= LID_SHUT, "bag upright at the end": bool(bag_upright(ctx)[-1])}
    ok = all(parts.values())
    return ItemResult(float(ok), {**parts, "slider_end_mm": 1000 * sq},
                      "The bag ends zipped closed (slider at its closed end, lid shut, upright)." if ok else
                      "Not zipped closed at the end: " + ", ".join(k for k, v in parts.items() if not v) + " failed.")


def release_frame(ctx, obj, f: int, tf: np.ndarray) -> int:
    """CHOICE PH-Q1 (AUTHORING 14 hole 4): the release = the end of the last body-touch run before f that is not a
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


def released_over(ctx, obj, f) -> dict:
    """On the last body touch before f the item's centre was over the interior's footprint (bag frame) and its lowest
    point <= OVER_RIM_M over the rim (hole 7: put in by the hand, not tossed from afar)."""
    tf = np.flatnonzero(body_on(ctx, obj)[:f + 1])
    if not tf.size:
        return {"ok": False, "last_touch": None}
    lt = release_frame(ctx, obj, f, tf)                    # CHOICE PH-Q1: the end of the grasp, not a later tap
    box = bag_const(ctx)["interior_box_local"]
    lo, hi = np.asarray(box["lo"], float), np.asarray(box["hi"], float)
    L = local(ctx, obj)
    c = L["ctr"][lt]
    over = bool(np.all((c[:2] >= lo[:2]) & (c[:2] <= hi[:2])))
    h = float(L["lo"][lt] - hi[2])
    return {"ok": bool(over and h <= OVER_RIM_M), "last_touch": lt, "over_opening": over, "above_rim_m": h}


def peg_dist(ctx) -> np.ndarray:
    def build():
        pg = ctx.C["objects"][HOOK]["peg"]
        a, b = np.asarray(pg["base_world"], float), np.asarray(pg["tip_world"], float)
        p, _ = K.obj_pose(ctx, KEYS)
        ab = b - a
        t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
        return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)
    return ctx.memo("peg_dist", build)


def keys_on_stand(ctx) -> np.ndarray:
    return K.touching(ctx, K.obj_entities(ctx, KEYS), [HOOK], threshold=K.OBJ_TOUCH_N)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    cr = crossings(ctx, slider_q(ctx), (1 - OPEN_FRAC) * travel(ctx), False, [SLIDER], 0)
    return cr[0] if cr else None


def e2(ctx):
    cr = crossings(ctx, lid_q(ctx), LID_OPEN, True, [LID], 0)
    return cr[0] if cr else None


def e3(ctx):
    ok = (peg_dist(ctx) > OFF_PEG_M) & ~keys_on_stand(ctx) & body_on(ctx, KEYS)
    return B.first_held(ok, ctx.hz, HOLD_S, 0)


def _after(f):
    return None if f is None else f + 1


def e4(ctx):
    return first_put(ctx, WALLET, inside(ctx, WALLET), _after(ctx.event("E2")))


def e5(ctx):
    return first_put(ctx, PHONE, inside(ctx, PHONE), _after(ctx.event("E2")))


def e6(ctx):
    st = [ctx.event(e) for e in ("E2", "E3")]
    return first_put(ctx, KEYS, inside(ctx, KEYS), None if None in st else max(st) + 1)


def e7(ctx):
    """After the lid was opened and at least one item went in, and after every item event detected (a missed item costs
    its own items, not the lid and the zip)."""
    fs = [ctx.event(e) for e in ("E4", "E5", "E6")]
    fs = [f for f in fs if f is not None]
    if ctx.event("E2") is None or not fs:
        return None
    cr = crossings(ctx, lid_q(ctx), LID_SHUT, False, [LID], max(fs) + 1)
    return cr[0] if cr else None


def e8(ctx):
    cr = crossings(ctx, slider_q(ctx), travel(ctx) - CLOSED_TOL_M, True, [SLIDER], K._start(ctx, "E7"))
    return cr[0] if cr else None


def e9(ctx):
    ok = K.home_mask(ctx, "R") & K.home_mask(ctx, "L")
    return B.first_true(ok, B.after(ctx.event("E8")))


EVENTS = [
    Event("E1", "Bag unzipped", e1, "slider <= 20 % of its travel from the open end, a hand / forearm on the slider within "
                                    "0.3 s of the crossing or over >= 50 % of the sweep"),
    Event("E2", "Lid opened", e2, "lid >= 60 deg, a hand / forearm on the lid at the crossing or over the sweep"),
    Event("E3", "Keys off the hook", e3, "the ring's centre > 2 cm from the peg's axis, not touching the stand, a body link "
                                         "on the keys, held 0.2 s"),
    Event("E4", "Wallet in the bag", e4, "after E2: centre inside the bag, still, no body on it for 0.5 s, bag upright; "
                                         "let go over the opening <= 5 cm above the rim"),
    Event("E5", "Phone in the bag", e5, "as E4 for the phone"),
    Event("E6", "Keys in the bag", e6, "after E2 and E3: as E4 for the keys"),
    Event("E7", "Lid closed", e7, "after E2, at least one item in and every item event detected: lid <= 3 deg, a hand / "
                                  "forearm on the lid at the crossing or over the sweep"),
    Event("E8", "Bag zipped", e8, "after E7: slider within 15 mm of its closed end, a hand / forearm on the slider at the "
                                  "crossing or over the sweep"),
    Event("E9", "Hands home", e9, "after E8: both wrists within 5 cm / 30 deg of their start, stationary"),
]


# ---- checks ----------------------------------------------------------------------------------------------------------
def check_time(ctx):
    on = [f for f in (K.onset(ctx, s) for s in ("R", "L")) if f is not None]
    f8 = ctx.event("E8")
    if not on or f8 is None:
        return ItemResult(0.0, {}, "The bag was never zipped closed again (E8): the whole task was not done, no time to "
                                   "judge.")
    dt = (f8 - min(on)) / ctx.hz
    return ItemResult(B.ramp(dt, TIME_FULL, TIME_ZERO), {"seconds": dt},
                      f"From the first hand movement to the bag zipped closed: {dt:.1f} s (full credit <= "
                      f"{TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_no_push(ctx):
    """Human-likeness (lesson 6): the wallet and the phone are not pushed around on the table before they are lifted
    (the mean over the two; an item never lifted scores 0 for its half)."""
    sc, ev = [], {}
    for o in (WALLET, PHONE):
        lift = B.first_true(K.lifted(ctx, o, 0.01), 0)
        if lift is None:
            sc.append(0.0)
            ev[o] = None
            continue
        p, _ = K.obj_pose(ctx, o)
        d = float(np.linalg.norm(p[:lift + 1, :2] - p[0, :2], axis=-1).max())
        sc.append(B.ramp(d, PUSH_FULL, PUSH_ZERO))
        ev[o] = d
    return ItemResult(float(np.mean(sc)), {"slid_m": ev},
                      "Before it was lifted: " + ", ".join(f"{o} slid {'never lifted' if v is None else f'{v * 100:.1f} cm'}"
                                                           for o, v in ev.items()) +
                      f" (full credit <= {PUSH_FULL * 100:.0f} cm, 0 at {PUSH_ZERO * 100:.0f} cm).")


def check_grip(ctx):
    rs = []
    for o in (WALLET, PHONE):
        g = K.grip_load(ctx, holder(ctx, o), o)
        if g["ratio"] is not None:
            rs.append((o, g["ratio"], K.band(g["ratio"], *GRIP_BAND)))
    if not rs:
        return ItemResult(0.0, {}, "Neither the wallet nor the phone was ever held up by one hand: grip / load not "
                                   "measured.")
    s = float(np.mean([r[2] for r in rs]))
    return ItemResult(s, {o: round(r, 2) for o, r, _ in rs},
                      "Grip / load (sum of the holding hand's normal forces / m|a - g|, median over held frames): " +
                      ", ".join(f"{o} {r:.1f}" for o, r, _ in rs) + f" (full credit {GRIP_BAND[1]}-{GRIP_BAND[2]}, 0 "
                      f"below {GRIP_BAND[0]} or above {GRIP_BAND[3]}; the mean over the items held).")


def check_drop(ctx):
    """Hole 19: an item may be parked; a miss is a frame on which it is neither touched by the body nor resting on the
    table, the bag, the stand or another item, from its lift (the keys: E3) to its last body touch before its in-bag
    event (the fall into the open bag after the let-go is allowed: reading 3)."""
    worst, ev, any_lift = 0.0, {}, False
    for o, e in ((WALLET, "E4"), (PHONE, "E5"), (KEYS, "E6")):
        lift = ctx.event("E3") if o == KEYS else B.first_true(K.lifted(ctx, o), 0)
        if lift is None:
            continue
        any_lift = True
        f = ctx.event(e)
        hi = ctx.T
        if f is not None:
            r = released_over(ctx, o, f)
            hi = r["last_touch"] + 1 if r["last_touch"] is not None else f
        others = [x for x in ITEMS3 if x != o]
        rest = K.touching(ctx, K.obj_entities(ctx, o), K.support_entities(ctx) + BAG_ENTS + others + [HOOK],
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
                      f"From each item's lift to its let-go over the bag it is held, touched or resting except for at "
                      f"most {worst:.2f} s in a row (full credit <= {DROP_FULL} s, 0 at {DROP_ZERO} s).")


def check_unhook_force(ctx):
    """The keys are lifted up off the peg, not dragged over its lip: the peak NET stand-on-keys force from the first body
    touch on the keys to E3 (0 if the keys were never taken off)."""
    f3 = ctx.event("E3")
    if f3 is None:
        return ItemResult(0.0, {}, "The keys were never taken off the hook (E3).")
    tb = np.flatnonzero(body_on(ctx, KEYS)[:f3 + 1])
    a = int(tb[0]) if tb.size else f3
    F = net_force(ctx, K.obj_entities(ctx, KEYS), [HOOK])[a:f3 + 1]
    pk = float(np.linalg.norm(F, axis=1).max()) if len(F) else 0.0
    return ItemResult(B.ramp(pk, STAND_F_FULL, STAND_F_ZERO), {"peak_net_N": pk},
                      f"While the hand took the keys off, the stand pushed on them with at most {pk:.2f} N (full credit "
                      f"<= {STAND_F_FULL} N, 0 at {STAND_F_ZERO} N; lifted clear it reads ~0).")


def check_item(obj, eid, what):
    def check(ctx):
        f = ctx.event(eid)
        if f is None:
            return ItemResult(0.0, {}, f"The {what} was never put into the bag and let go ({eid}).")
        ins, off = bool(inside(ctx, obj)[-1]), bool(hands_off(ctx, obj)[-1])
        ok = ins and off
        return ItemResult(float(ok), {"inside_end": ins, "hands_off_end": off},
                          f"The {what} went in at {ctx.fmt_t(f)}; at the end it is {'inside' if ins else 'NOT inside'} "
                          f"the bag {'with no hand on it' if off else 'and still touched'}.")
    return check


def check_lid_closed(ctx):
    f7 = ctx.event("E7")
    if f7 is None:
        return ItemResult(0.0, {}, "The lid was never closed by a hand over the packed items (E7).")
    end = float(lid_q(ctx)[-1])
    ok = end <= LID_SHUT
    return ItemResult(float(ok), {"lid_end_deg": float(np.degrees(end))},
                      f"Lid closed at {ctx.fmt_t(f7)}; at the end it is at {np.degrees(end):.1f} deg "
                      f"({'shut' if ok else 'open'}: shut <= {np.degrees(LID_SHUT):.0f} deg).")


G2, G8 = K.gate_event("E2", "lid opened"), K.gate_event("E8", "bag zipped")

ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "The steps happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E1", "<", "E3"), ("E2", "<", "E4"), ("E2", "<", "E5"), ("E3", "<", "E6"),
                        ("E4", "<", "E7"), ("E5", "<", "E7"), ("E6", "<", "E7"), ("E7", "<", "E8"), ("E8", "<", "E9")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole task takes a person-like time", 4, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, check_plaus, multiplier="progress"),
    Item("M5", "motion", "Hands", "The wallet and the phone are picked up without pushing them around", 4, check_no_push),
    Item("M6", "motion", "Hands", "\"Both hands then return to the lap\"", 4, check_home, gate=G8, gate_label="E8"),
    # ---- Contact (30)
    Item("C1", "contact", "Other hand", "The other hand steadies the bag while the slider moves", 5, check_steady),
    Item("C2", "contact", "Fingertips", "The pull tab is pinched between a thumb and a finger", 4, check_pull_digits),
    Item("C3", "contact", "All links", "Only the hands (and forearms on the table / bag / stand) touch things", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Hand", "The grip force on the wallet and the phone is person-like", 5, check_grip),
    Item("C5", "contact", "Hands", "No item is dropped before it is over the bag", 5, check_drop),
    Item("C6", "contact", "Hand", "The keys are lifted off the peg, not dragged over it", 5, check_unhook_force),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Slider", "The bag is unzipped fully by a hand", 8,
         K.check_event("E1", "Unzipped at {t}.", "The slider was never moved to the open end by a hand (E1).")),
    Item("X2", "manipulation", "Lid", "The bag is opened by a hand", 2,
         K.check_event("E2", "Opened at {t}.", "The lid was never opened by a hand (E2).")),
    Item("X3", "manipulation", "Keys", "The keys are taken off the hook", 5,
         K.check_event("E3", "Taken off the hook at {t}.", "The keys were never taken off the hook (E3).")),
    Item("X4", "manipulation", "Wallet", "**The wallet is inside the bag** (the success criterion)", 6,
         check_item(WALLET, "E4", "wallet")),
    Item("X5", "manipulation", "Phone", "**The phone is inside the bag** (the success criterion)", 6,
         check_item(PHONE, "E5", "phone")),
    Item("X6", "manipulation", "Keys", "**The keys are inside the bag** (the success criterion)", 6,
         check_item(KEYS, "E6", "keys")),
    Item("X7", "manipulation", "Lid", "The lid is closed by a hand over the items", 3, check_lid_closed),
    Item("X8", "manipulation", "Slider", "**The bag is fully zipped** (the success criterion)", 9, check_zipped),
]


def build_rubric() -> Rubric:
    return Rubric(task="pack_handbag", title="Pack wallet, keys, and phone into a bag", items=list(ITEMS),
                  events=list(EVENTS))
