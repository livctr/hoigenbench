"""lamp_bulb rubric (task status draft since the thread landed): tasks/lamp_bulb/source/rubric.md on simulation
logs, built on hoigenbench.taskkit.rubric (K).

100 = Motion 25 + Contact 30 + Manipulation 45. The socket thread is the generic thread (2026-11-14):
the events read extra/lamp_socket_thread_{engaged, angle, part} (per bulb: engaged and holding that part); before it
existed they read PLANNED per-bulb signals extra/<bulb>_thread_{engaged, angle} (the bottle's ThreadHook signals, one thread per
bulb; source/feasibility.md section 3) and re-check them from the logged poses; in today's scene they are absent, so
those events stay undetected. Judgment calls (numbering = source/rubric.md section 6):
  1. "Unscrewed" (E5) = the old bulb's thread signal falls from engaged to free while the right hand grips the globe,
     AND the logged poses show the bulb turned >= 80 % of the thread's turns counter-clockwise about the socket axis
     since it was first gripped, AND it is then lifted >= 1 cm clear of the socket's rim in the grip. A bulb pulled out
     or a tampered thread signal earns nothing.
  2. "Snug" (E9) = the NEW bulb's thread engaged and run down into its seat (thread angle <= 15 deg since v6, was 3), its pose coaxial
     with the socket (<= 3 mm, <= 10 deg) at the seat height (+-1.5 mm), after >= 80 % of the thread's turns clockwise
     in the right hand's grip.
  3. The bulb grip asks for the right thumb and >= 1 long finger on the glass globe (contact points above the neck),
     with opposition; the base is not a grip surface.
  4. The shade's grip: the right thumb (or palm) opposing >= 1 long finger on the shade (a rim pinch).
  5. The left hand may steady the lamp (allowed contact lamp); anything else it touches is a violation.
v2 (2026-12-03): the lamp is harp-free and the shade is a clip-on shade. The code is unchanged:
lamp constants harp.top_local is now the clip's rest point on a seated bulb's globe and the shade's hub.centre_local is
its clip ring's underside, so E2 / E10 read the same signals; only labels changed ("on the stud" -> "on the bulb").
v3 (2026-12-03): a bare-bulb lamp, no shade. Events E2 / E3 (shade off) and E10 (shade back on)
and items X1 / X5 are retired (the other event ids are kept); their points moved to the bulb items (X2 10 -> 14, X3 4 ->
6, X4 15 -> 21); gates E2 -> E4 (M3, C5), E3 -> E4 (X6), E10 -> E9 (M7, E11); M4 / M5 / M6 read the reach to the old
bulb (onset -> E4); C4 / C5 / X6 lose their shade parts. Judgment call 4 (the shade's grip) is retired.
v6 (2026-12-04): "snug" (E9, X6) = thread angle <= 15 deg (was 3): the far half of the thread's 30 deg seat
window, turning against >= half the seat torque; every other E9 condition (seat height 1.5 mm, coaxial, >= 80 % of the turns
clockwise in the right grip) is unchanged.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
LAMP, OLD, NEW, BOX = "lamp", "old_bulb", "new_bulb", "box"

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp held >= 0.2 s
BULB_OUT_M = 0.01             # chosen (judgment call 1): the old bulb's base >= 1 cm above the socket's rim after unscrewing
BULB_ASIDE_M = 0.12           # chosen: the old bulb set aside >= 12 cm from the socket's axis
NEW_OUT_M = 0.02              # chosen: the new bulb's base >= 2 cm above the carton's walls, off the carton
GLOBE_Z = 0.045               # estimate: glass contacts lie above 45 mm in the bulb frame (v4 catalog.d light_bulb_t10:
                              # base 0-25 mm, neck 25-33 mm, glass tube r 15.9 mm full width from 44 mm to 106 mm, top
                              # 122 mm; v1-v3 light_bulb_a19: neck 25-50 mm, globe centre 80 mm, radius 30 mm)
TURN_FRAC = 0.8               # chosen (judgment calls 1-2): the logged turn covers >= 80 % of the thread's turns
SEAT_DEG = 15.0               # chosen (judgment call 2; v6, was 3): "snug" = the thread run into the far half of its seat window
                              # (thread.py E26 seat_deg 30: the friction rises from running 0.02 to seat 0.30 N m over the last 30 deg),
                              # where the hand turns against >= half the seat torque (>= 8x running); the base is then <= 0.15 mm
                              # (15/360 of the 3.63 mm pitch) from the seat, 98.5 % of the 990 deg thread run. The text's "until it is
                              # snug and stops turning, without forcing it" = a finger-tight stop at the felt resistance, not a torque.
AXIS_OFF_M, AXIS_TILT = 0.003, 10.0    # chosen: coaxial with the socket within 3 mm and 10 deg (deg)
SEAT_TOL_M = 0.0015           # chosen: the bulb's base contact within 1.5 mm of the socket's seat
PHI_ENG_PLANNED = 2.5 * 2 * np.pi      # estimate: 2.5 turns of E26 thread from free to seated (the planned thread;
                                       # overridden by constants objects.lamp.thread.phi_eng once it exists)
GENTLE_FULL, GENTLE_ZERO = 30.0, 60.0  # derived (source/rubric.md section 9, re-derived v4): seating needs the E26 seat torque
                                       # 0.30 N m (the thread preset, estimate; under IEC 60238's 0.4 N m E27 gauge insertion
                                       # torque) at the T10's 15.9 mm glass radius with skin-glass mu 0.8 (the low end of
                                       # 0.8-1.0 for fingerpads on glass at ~5 N, Andre et al. 2011 via Adams et al. 2013,
                                       # as sim/contact_model.py): 23.6 N summed normal force; full = that + 25 % (chosen,
                                       # 29.5 -> 30 N), 0 at 2x full (chosen). v1-v3: 25 / 50 N (A19 r 30 mm, mu 0.5)
LAMP_MOVE_M, LAMP_TILT = 0.01, 3.0     # chosen: the lamp's base moves <= 1 cm and tilts <= 3 deg (full credit; deg)
LAMP_MOVE_ZERO = 0.05                  # chosen: 0 credit at 5 cm
TIME_FULL, TIME_ZERO = 45.0, 90.0      # estimate (source/rubric.md section 9): a person ~30-45 s (four pick-and-place moves of ~4-7 s,
                                       # Alt Murphy 2006's 6.84 s glass sequence as the unit, plus two 2.75-turn runs of
                                       # ~5-8 strokes); was 30 / 60 s (too tight) / chosen 2x
TURN_RATE = 10.0              # chosen (source/rubric.md section 9): the bulb "turns" on frames whose twist rate exceeds 10 deg/s ...
TURN_HAND_FRAC = 0.5          # ... and the right hand turned it if a right-hand link touches it on >= 50 % of them
PUSH_FULL, PUSH_ZERO = 0.01, 0.04      # chosen: an object moves <= 1 cm before its grasp closes

ALLOWED = {**K.ALLOWED_SEATED, "R_hand": [LAMP, OLD, NEW, BOX, "table:top"], "L_hand": [LAMP]}


# ---- scene ------------------------------------------------------------------------------------------------------------
def lamp_c(ctx):
    return K.obj_const(ctx, LAMP)


def phi_eng(ctx) -> float:
    th = lamp_c(ctx).get("thread") or {}
    return float(th.get("phi_eng", PHI_ENG_PLANNED))


def socket_world(ctx):
    """Per frame: the socket's rim point, seat point and axis (world)."""
    def build():
        c = lamp_c(ctx)["socket"]
        p, q = K.obj_pose(ctx, LAMP)
        rim = p + S.qrot(q, np.broadcast_to(np.asarray(c["rim_local"], float), p.shape))
        seat = p + S.qrot(q, np.broadcast_to(np.asarray(c["seat_local"], float), p.shape))
        ax = S.qrot(q, np.broadcast_to(np.asarray(c["axis_local"], float), p.shape))
        return rim, seat, ax
    return ctx.memo("socket", build)


def bulb_axis_state(ctx, bulb):
    """Per frame: the bulb base contact's height above the seat along the socket axis, its offset from the axis, the
    bulb's tilt from the axis, its unwrapped twist about the axis (rad, + = counter-clockwise from above)."""
    def build():
        rim, seat, ax = socket_world(ctx)
        p, q = K.obj_pose(ctx, bulb)
        rel = p - seat
        h = np.sum(rel * ax, axis=-1)
        off = np.linalg.norm(rel - h[:, None] * ax, axis=-1)
        bz = S.qrot(q, np.broadcast_to([0.0, 0.0, 1.0], p.shape))
        tilt = np.arccos(np.clip(np.sum(bz * ax, axis=-1), -1, 1))
        _, ql = K.obj_pose(ctx, LAMP)
        tw = np.unwrap(np.array([S.twist_angle(S.qmul(S.qconj(a), b), [0.0, 0.0, 1.0]) for a, b in zip(ql, q)]))
        return {"h": h, "off": off, "tilt": tilt, "twist": tw}
    return ctx.memo(("bulb_axis", bulb), build)


def thread(ctx, bulb):
    """The socket thread's state for one bulb: (engaged mask, unscrew angle phi). The lamp's mechanism (thread.py)
    logs extra/<mech>_thread_{engaged, angle, part}; the bulb is engaged when the mechanism is and holds it (part index
    into constants lamp.thread.parts). Falls back to the planned per-bulb keys extra/<bulb>_thread_* (pre-thread fakes)."""
    th = lamp_c(ctx).get("thread") or {}
    mech = th.get("mechanism")
    if mech is not None and K.extra(ctx, f"{mech}_thread_engaged") is not None:
        e = K.extra(ctx, f"{mech}_thread_engaged") > 0.5
        part = K.extra(ctx, f"{mech}_thread_part")
        idx = list(th.get("parts") or []).index(bulb) if bulb in (th.get("parts") or []) else -2
        eng = e & (np.round(part) == idx) if part is not None else e
        a = K.extra(ctx, f"{mech}_thread_angle")
        return eng, np.where(eng, a, phi_eng(ctx))
    e = K.extra(ctx, f"{bulb}_thread_engaged")
    a = K.extra(ctx, f"{bulb}_thread_angle")
    return (None if e is None else e > 0.5), a


# ---- predicates -------------------------------------------------------------------------------------------------------
def bulb_grip(ctx, bulb):
    """Judgment call 3: K.grasped_by(R, bulb, >= 1 finger) with the thumb and a finger on the globe (contact height in the
    bulb frame >= GLOBE_Z)."""
    def build():
        g = K.grasped_by(ctx, "R", bulb, min_fingers=1)
        H = K.hand("R")
        p, q = K.obj_pose(ctx, bulb)
        ents = K.obj_entities(ctx, bulb)

        def on_globe(links):
            m = np.zeros(ctx.T, bool)
            for l in links:
                tm = K.touching(ctx, l, ents)
                if not tm.any():
                    continue
                pw = ctx.ct.point(l, ents[0])
                ok = ~np.isnan(pw[:, 0])
                z = np.full(ctx.T, -1.0)
                if ok.any():
                    z[ok] = S.to_local(pw[ok][:, None, :], p[ok], q[ok])[:, 0, 2]
                m |= tm & (z >= GLOBE_Z)
            return m
        th = on_globe(H.fingers["thumb"])
        fi = on_globe([l for f in ("index", "middle", "ring", "little") for l in H.fingers[f]])
        return g.holds & th & fi
    return ctx.memo(("bulb_grip", bulb), build)


# ---- events -----------------------------------------------------------------------------------------------------------
def e4(ctx):
    return B.first_held(bulb_grip(ctx, OLD), ctx.hz, HOLD_S, B.after(ctx.event("E1")) or 0)


def right_turned(ctx, bulb, a, b) -> bool:
    """The hand enforced in the turns (source/rubric.md section 9): over [a, b] the bulb's turning frames (twist rate
    > 10 deg/s) have a right-hand link on the bulb on >= 50 % of them."""
    tw = bulb_axis_state(ctx, bulb)["twist"]
    k = max(1, B.n_frames(0.1, ctx.hz))
    rate = np.r_[np.zeros(k), np.abs(tw[k:] - tw[:-k]) * ctx.hz / k]
    turn = (rate > TURN_RATE * DEG)[a:b + 1]
    if not turn.any():
        return False
    rt = K.touching(ctx, K.hand("R").links, K.obj_entities(ctx, bulb))[a:b + 1]
    return float(rt[turn].mean()) >= TURN_HAND_FRAC


def e5(ctx):
    """Judgment call 1: the thread runs out (engaged -> free) in the grip, the poses show the turn, then the bulb is lifted."""
    f4 = ctx.event("E4")
    eng, _ = thread(ctx, OLD)
    if f4 is None or eng is None:
        return None
    falls = np.flatnonzero(eng[:-1] & ~eng[1:]) + 1
    falls = falls[falls > f4]
    if falls.size == 0:
        return None
    fd = int(falls[0])
    st = bulb_axis_state(ctx, OLD)
    g = bulb_grip(ctx, OLD)
    if not g[max(0, fd - 3):fd + 4].any():
        return None
    if st["twist"][fd] - st["twist"][f4] < TURN_FRAC * phi_eng(ctx):
        return None
    if not right_turned(ctx, OLD, f4, fd):
        return None
    depth = lamp_c(ctx)["socket"]["depth"]
    rim_h = float(lamp_c(ctx)["socket"]["rim_local"][2] - lamp_c(ctx)["socket"]["seat_local"][2])
    out = (st["h"] >= rim_h + BULB_OUT_M) & g
    return B.first_true(out, fd)


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    rim, seat, ax = socket_world(ctx)
    p, _ = K.obj_pose(ctx, OLD)
    far = np.linalg.norm(p[:, :2] - seat[:, :2], axis=-1) >= BULB_ASIDE_M
    ok = K.placed(ctx, OLD, support=["table", BOX]) & far
    f = B.first_true(ok, f5 + 1)
    return K.released(ctx, "R", OLD, f) if f is not None else None


def e7(ctx):
    bc = K.obj_const(ctx, BOX)
    pb, qb = K.obj_pose(ctx, BOX)
    p, _ = K.obj_pose(ctx, NEW)
    top = pb[:, 2] + float(bc["wall_height"])
    ok = bulb_grip(ctx, NEW) & (p[:, 2] >= top + NEW_OUT_M) & ~K.touching(ctx, K.obj_entities(ctx, NEW), [BOX], 0.01)
    return B.first_true(ok, B.after(ctx.event("E4")) or 0)


def e8(ctx):
    f7 = ctx.event("E7")
    eng, _ = thread(ctx, NEW)
    if f7 is None or eng is None:
        return None
    st = bulb_axis_state(ctx, NEW)
    ok = eng & (st["off"] <= AXIS_OFF_M) & (st["tilt"] <= AXIS_TILT * DEG) & bulb_grip(ctx, NEW)
    rises = np.flatnonzero(~eng[:-1] & eng[1:]) + 1
    for f in rises[rises > f7]:
        if ok[max(0, f - 3):f + 4].any():
            return int(f)
    return None


def e9(ctx):
    """Judgment call 2: run down to the seat in the grip, coaxial, after >= 80 % of the turns clockwise."""
    f8 = ctx.event("E8")
    eng, ang = thread(ctx, NEW)
    if f8 is None or eng is None or ang is None:
        return None
    st = bulb_axis_state(ctx, NEW)
    seat = eng & (ang <= SEAT_DEG * DEG) & (np.abs(st["h"]) <= SEAT_TOL_M) & (st["off"] <= AXIS_OFF_M) & \
        (st["tilt"] <= AXIS_TILT * DEG)
    turned = (st["twist"][f8] - st["twist"]) >= TURN_FRAC * phi_eng(ctx) - 8 * DEG    # clockwise = twist decreases
    f = B.first_true(seat & turned, f8 + 1)
    return f if f is not None and right_turned(ctx, NEW, f8, f) else None


EVENTS = [
    Event("E1", "R hand up", K.ev(lambda c: K.link_pose(c, K.hand("R").palm)[0][:, 2] > K.table_top(c)),
          "R wrist z > table top"),
    Event("E4", "Old bulb gripped", e4, "after E1: right thumb + finger on the old bulb's globe, held >= 0.2 s"),
    Event("E5", "Old bulb unscrewed", e5, "after E4: its thread runs out in the grip after >= 80 % of the turns "
                                          "counter-clockwise, then lifted >= 1 cm clear of the rim"),
    Event("E6", "Old bulb set aside", e6, "after E5: still on the table or in the carton >= 12 cm from the socket, released"),
    Event("E7", "New bulb out of the carton", e7, "right globe grip, its base >= 2 cm above the carton's walls, off it"),
    Event("E8", "New bulb engaged", e8, "after E7: its thread catches with the bulb coaxial in the right grip"),
    Event("E9", "New bulb snug", e9, "after E8: run down into the seat (<= 15 deg), coaxial, after >= 80 % of the turns "
                                     "clockwise"),
    Event("E11", "R hand home", K.ev(lambda c: K.home_mask(c, "R"), after="E9"),
          "after E9: R wrist within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def check_lamp_steady(ctx):
    p, q = K.obj_pose(ctx, LAMP)
    d = float(np.linalg.norm(p[:, :2] - p[0, :2], axis=-1).max())
    t = float(np.degrees(S.tilt(q).max()))
    s = B.ramp(d, LAMP_MOVE_M, LAMP_MOVE_ZERO) * (1.0 if t <= LAMP_TILT else 0.5 if t <= 3 * LAMP_TILT else 0.0)
    return ItemResult(s, {"moved_m": d, "max_tilt_deg": t},
                      f"The lamp's base slid at most {d * 100:.1f} cm (full credit <= {LAMP_MOVE_M * 100:.0f} cm, 0 at "
                      f"{LAMP_MOVE_ZERO * 100:.0f}) and tilted at most {t:.1f} deg (limit {LAMP_TILT:.0f}).")


def check_bulb_grip(ctx):
    """Share of the turning windows ([E4, E5] and [E8, E9]) in which the globe grip holds or the hand is off the bulb
    (letting go between strokes is part of turning a bulb); the base must not be the grip."""
    parts, score_n, desc = [], 0, []
    for a, b, bulb in (("E4", "E5", OLD), ("E8", "E9", NEW)):
        sl = ctx.window(a, b)
        if sl is None:
            desc.append(f"{bulb}: not turned ({a}/{b} missing)")
            parts.append(0.0)
            continue
        g = bulb_grip(ctx, bulb)[sl]
        touch = K.touching(ctx, K.hand("R").links, K.obj_entities(ctx, bulb))[sl]
        ok = g | ~touch
        v = float(ok.mean())
        parts.append(B.ramp(1 - v, 0.05, 0.5))
        desc.append(f"{bulb}: globe grip or hand off on {v:.0%} of [{a}, {b}]")
    return ItemResult(float(np.mean(parts)), {"parts": parts}, "; ".join(desc) + " (full credit >= 95 %).")


def check_gentle(ctx):
    pk = 0.0
    for bulb in (OLD, NEW):
        F = K.force(ctx, K.hand("R").links, K.obj_entities(ctx, bulb))
        if F.size:
            pk = max(pk, float(F.max()))
    return ItemResult(B.ramp(pk, GENTLE_FULL, GENTLE_ZERO), {"peak_N": pk},
                      f"Peak summed right-hand force on a bulb {pk:.1f} N (full credit <= {GENTLE_FULL:.0f} N, 0 at "
                      f"{GENTLE_ZERO:.0f} N).")


def check_releases(ctx):
    rel = {"old bulb (E6)": ctx.event("E6")}
    f9 = ctx.event("E9")
    rel["new bulb after snug"] = K.released(ctx, "R", NEW, f9) if f9 is not None else None
    n = sum(v is not None for v in rel.values())
    miss = [k for k, v in rel.items() if v is None]
    return ItemResult(n / 2, {"released": {k: v for k, v in rel.items()}},
                      f"{n}/2 bulbs let go of where they belong" + (f"; not released: {', '.join(miss)}" if miss else "")
                      + ".")


def check_no_push(ctx):
    out, notes = [], []
    for obj, ev_ in ((OLD, "E4"), (NEW, "E7")):
        f = ctx.event(ev_)
        if f is None:
            continue
        first = B.first_true(K.touching(ctx, K.hand("R").links, K.obj_entities(ctx, obj)))
        p, _ = K.obj_pose(ctx, obj)
        a = first if first is not None and first <= f else f
        d = float(np.linalg.norm(p[a:f + 1, :2] - p[a, :2], axis=-1).max())
        out.append(B.ramp(d, PUSH_FULL, PUSH_ZERO))
        notes.append(f"{obj} {d * 100:.1f} cm")
    if not out:
        return ItemResult(0.0, {}, "No grasp to judge (E4 not detected).")
    return ItemResult(float(np.mean(out)), {"moved": notes},
                      "Slide before each grasp closed: " + ", ".join(notes) + f" (full credit <= {PUSH_FULL * 100:.0f} cm, "
                      f"0 at {PUSH_ZERO * 100:.0f} cm).")


def check_end(ctx):
    f = ctx.T - 1
    eng, ang = thread(ctx, NEW)
    st = bulb_axis_state(ctx, NEW)
    a = eng is not None and ang is not None and bool(eng[f]) and ang[f] <= SEAT_DEG * DEG and abs(st["h"][f]) <= SEAT_TOL_M
    so = bulb_axis_state(ctx, OLD)
    rim_h = float(lamp_c(ctx)["socket"]["rim_local"][2] - lamp_c(ctx)["socket"]["seat_local"][2])
    c = bool(so["h"][f] > rim_h + BULB_OUT_M or so["off"][f] > 0.05) and \
        bool(K.touching(ctx, K.obj_entities(ctx, OLD), ["table", BOX], 0.01)[f])
    d = not bool(K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, LAMP) +
                            K.obj_entities(ctx, NEW) + K.obj_entities(ctx, OLD))[f])
    checks = {"new bulb seated": a, "old bulb out and resting": c, "hands off": d}
    fails = [k for k, v in checks.items() if not v]
    return ItemResult(sum(checks.values()) / 3, {"checks": checks},
                      f"{sum(checks.values())}/3 end-state checks pass" + (f"; failing: {', '.join(fails)}" if fails else "")
                      + ".")


def ev_check(eid, done, missing):
    return K.check_event(eid, done, missing)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"), ("E6", "<", "E8"), ("E7", "<", "E8"),
                        ("E8", "<", "E9"), ("E9", "<", "E11")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Lamp", "The lamp stays put while the bulbs are changed", 6, check_lamp_steady,
         gate=K.gate_event("E4", "old bulb gripped"), gate_label="E4"),
    Item("M4", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E4"), "E11", TIME_FULL, TIME_ZERO)),
    Item("M5", "motion", "R wrist", "The hand reaches to the old bulb's globe", 2, K.check_path_ratio("R", "E4")),
    Item("M6", "motion", "Body", "Physically plausible human motion", 4,
         K.check_plausibility([LAMP, OLD, NEW, BOX], reach=("R", ("onset", "E4"), "E4")), multiplier="progress"),
    Item("M7", "motion", "R hand", "The right hand \"returns to its original position on the lap\"", 3, K.check_home("R"),
         gate=K.gate_event("E9", "new bulb snug"), gate_label="E9"),
    # ---- Contact (30)
    Item("C1", "contact", "R fingers", "Each bulb is turned by its glass globe, thumb against the fingers", 9,
         check_bulb_grip),
    Item("C2", "contact", "R hand", "\"The glass bulbs are handled gently\"", 7, check_gentle,
         gate=K.gate_event("E4", "old bulb gripped"), gate_label="E4"),
    Item("C3", "contact", "All links", "Only the right hand handles the parts; the left at most steadies the lamp", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "R hand", "Each part is let go of where it belongs", 4, check_releases),
    Item("C5", "contact", "R hand", "Parts are grasped, not pushed around first", 4, check_no_push,
         gate=K.gate_event("E4", "old bulb gripped"), gate_label="E4"),
    # ---- Manipulation (45)
    Item("X2", "manipulation", "Old bulb", "\"Unscrew the old bulb\"", 14,
         ev_check("E5", "Old bulb unscrewed and lifted out at {t}.", "The old bulb was not unscrewed out of its thread "
                  "and lifted out (E5).")),
    Item("X3", "manipulation", "Old bulb", "\"Old bulb set aside\"", 6,
         ev_check("E6", "Old bulb set aside at {t}.", "The old bulb was not set aside after unscrewing it (E6).")),
    Item("X4", "manipulation", "New bulb", "\"Screw in the new bulb until snug\" (the success criterion)", 21,
         ev_check("E9", "New bulb screwed in snug at {t}.", "The new bulb was not screwed in to its seat (E9).")),
    Item("X6", "manipulation", "Scene", "End state: new bulb seated, old bulb resting aside, hands off", 4,
         check_end, gate=K.gate_event("E4", "old bulb gripped"), gate_label="E4"),
]


def build_rubric() -> Rubric:
    return Rubric(task="lamp_bulb", title="Change the bulb in a table lamp", items=list(ITEMS), events=list(EVENTS))
