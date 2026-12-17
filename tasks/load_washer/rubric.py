"""load_washer rubric (ADL-018; 2026-11-15): tasks/load_washer/source/rubric.md on logs.

STATUS pending_physics: written against the PLANNED physics (two cloth_graded items, not built until a rig shows them
starting bunched in the basket and carried into the drum on MuJoCo 4.0.1). The rubric reads what the built scene logs
today (the washer door's handle frame, the drum box and porthole in constants laundry.units.washer, contacts, the
standing body) plus the planned items' vertices (extra/towel_verts, extra/shirt_verts).

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand for every role (door, basket, porthole); a handover between the hands is allowed.
  2. "Open the washer door" = the door at >= 80 deg (wide enough to load), moved by the body (any link).
  3. "Clothes in the drum" = >= 90 % of an item's vertices inside the drum box (v7; was 98 %),
     settled 0.5 s, a hand on that item in the 3 s before it entered (a toss through the porthole
     counts; an item nobody touched does not). The rest may hang over the porthole's rim only until the door is shut:
     END STATE (X3) = every item still >= 90 % inside AND no item vertex in the seal band at the end; a tail in the seal
     loses X5, a door that does not latch on it loses E4 / X4.
  4. "Close the door until it latches" = within 1 deg of closed for 0.5 s with no body link on the door (it stays
     latched by itself), after at least one item went in and after the last item entered; any link may push it.
  5. "Nothing caught in the door seal" = no item vertex in the seal band (the porthole square + 4 cm, from the door's
     outer face to the drum's front plane) while latched, and none at the end.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.taskkit import rubric as K

DOOR, HAMPER = "laundry_washer_door", "hamper"
ITEMS = ("towel", "shirt")
DEG = np.pi / 180.0
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote)
REST_S = 0.5                 # chosen: settled / latched held 0.5 s
CARRY_S = 3.0                # chosen: a hand on the item within 3 s before it is in (a toss from the mouth counts)
DOOR_OPEN = 55 * DEG         # chosen: wide enough to reach through the 0.36 m porthole from the hinge's far side
                             # (2026-11-21: was washer_to_dryer's 80 deg, which the static stance cannot
                             # push to and from which no closing contact is reachable; 55 deg: opened by the handle +
                             # palm push and closed by the fingertips round the free edge, door rig d2)
DOOR_MOVED = 3 * DEG         # chosen: first movement
LATCHED = 1 * DEG            # chosen (washer_to_dryer): the latch pulls the last mm
PUSH_S = 1.5                 # chosen: a body link on the door in the 1.5 s before it latched
IN_FRAC = 0.90               # chosen (v7; was 0.98, the first design): >= 90 % of an item's
                             # vertices inside the drum; the tail is policed by E4 (latch), X5 (seal band), X3's end state
V_SETTLED = 0.05             # chosen: every vertex slower than 5 cm/s = settled
SEAL_MARGIN = 0.04           # estimate: a front-loader's bellows gasket ~4 cm wide around the porthole
SEAL_OUT = 0.07              # derived: the door's outer face is 5 cm in front of the panel (laundry_pair door_t) + 2 cm
FLOOR_Z = 0.10               # chosen: an item vertex below 10 cm = on the floor
HANDLE_FULL = 0.25           # chosen (source/rubric.md 7b): a hand on the handle for >= 25 % of the opening travel
UNLATCH_S = 0.1              # chosen: a hand on the handle within 0.1 s of the first 3 deg (the unlatching pull)
F_FULL, F_ZERO = 50.0, 120.0  # derived / chosen (washer_to_dryer C2): the latch takes ~25 N at the handle
NET_SMOOTH_S = 0.1           # chosen: running mean of the net door force
TIME_FULL, TIME_ZERO = 30.0, 60.0      # estimate / chosen: a person ~15-20 s for two items (no timed data found)


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def fingers(ctx):
    return [l for s in ("R", "L") for l in K.hand(s).links if l != K.hand(s).palm]


def washer(ctx) -> dict:
    return ctx.C["laundry"]["units"]["washer"]


def door_ents(ctx):
    return [DOOR, f"{DOOR}_leaf"]


def door_q(ctx) -> np.ndarray:
    """(T,) door angle (rad, + = open) from the logged handle position (joint_q_from_pose); the extra is not read."""
    def build():
        c = K.obj_const(ctx, DOOR)
        j = c["joint"]
        p, _ = K.obj_pose(ctx, DOOR)
        ax = np.asarray(j["axis_world"], float)
        cc = np.asarray(j["pivot_world"], float)
        a = np.asarray(c["handle_pose0"]["pos"], float) - cc
        a = a - ax * (a @ ax)
        b = p - cc
        b = b - np.outer(b @ ax, ax)
        return np.arctan2(np.cross(np.broadcast_to(a, b.shape), b) @ ax, b @ a)
    return ctx.memo("door_q", build)


def verts(ctx, name) -> np.ndarray:
    return ctx.memo(("V", name), lambda: np.asarray(ctx.log.arrays[f"extra/{name}_verts"], np.float64)
                    .reshape(ctx.T, -1, 3))


def frac_in(ctx, name) -> np.ndarray:
    def build():
        d = washer(ctx)["drum_world"]
        lo, hi = np.asarray(d["lo"], float), np.asarray(d["hi"], float)
        V = verts(ctx, name)
        return ((V >= lo) & (V <= hi)).all(-1).mean(1)
    return ctx.memo(("fin", name), build)


def settled(ctx, name) -> np.ndarray:
    def build():
        V = verts(ctx, name)
        v = np.zeros(ctx.T)
        v[1:] = np.linalg.norm(np.diff(V, axis=0), axis=-1).max(1) * ctx.hz
        v[0] = v[1] if ctx.T > 1 else 0.0
        return v <= V_SETTLED
    return ctx.memo(("set", name), build)


def touch_recent(ctx, links, ents, win_s) -> np.ndarray:
    m = K.touching(ctx, links, ents)
    n = B.n_frames(win_s, ctx.hz)
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(ctx.T)
    return (c[i + 1] - c[np.maximum(0, i - n)]) > 0


def item_in_frame(ctx, name) -> int | None:
    """First frame the item is in the drum and settled for 0.5 s with a hand on it in the 3 s before it entered."""
    def build():
        m = (frac_in(ctx, name) >= IN_FRAC) & settled(ctx, name)
        f = B.first_held(m, ctx.hz, REST_S, 0)
        while f is not None:
            g = f
            while g > 0 and frac_in(ctx, name)[g - 1] >= IN_FRAC:       # the frame it entered
                g -= 1
            w = B.n_frames(CARRY_S, ctx.hz)
            if K.touching(ctx, hands(ctx), [name])[max(0, g - w):f + 1].any():
                return f
            f = B.first_held(m, ctx.hz, REST_S, f + 1)
        return None
    return ctx.memo(("inf", name), build)


def seal_hits(ctx) -> np.ndarray:
    """(T,) number of item vertices in the door-seal band."""
    def build():
        w = washer(ctx)
        c = np.asarray(w["porthole_centre_world"], float)
        h = 0.5 * float(w["porthole_size"]) + SEAL_MARGIN
        y_in = float(w["drum_world"]["lo"][1])
        n = np.zeros(ctx.T, int)
        for it in ITEMS:
            V = verts(ctx, it)
            n += ((np.abs(V[..., 0] - c[0]) <= h) & (np.abs(V[..., 2] - c[2]) <= h) &
                  (V[..., 1] >= c[1] - SEAL_OUT) & (V[..., 1] < y_in)).sum(1)
        return n
    return ctx.memo("seal", build)


def door_touch(ctx) -> int | None:
    """First frame a hand touches the door (the end of the reach to it)."""
    return B.first_true(K.touching(ctx, hands(ctx), door_ents(ctx)))


def door_side(ctx) -> str:
    def build():
        a = K.touching(ctx, K.hand("R").links, door_ents(ctx)).sum()
        b = K.touching(ctx, K.hand("L").links, door_ents(ctx)).sum()
        return "R" if a > b else "L"
    return ctx.memo("dside", build)


def net_door_force(ctx) -> np.ndarray:
    """(T,) magnitude of the NET body force on the door (sum of force x normal; hole 2), 0.1 s running mean."""
    def build():
        ct = ctx.ct
        links = list(HY.body_entities(ctx.log))
        ents = door_ents(ctx)
        idx = ct.records(links, ents)
        Fv = np.zeros((ctx.T, 3))
        if len(idx):
            lo, hi = ct.per_record_lo_hi()
            sgn = np.where(np.isin(hi[idx], ct.ids(ents)), 1.0, -1.0)
            w = ct.force_[idx] * sgn
            for k in range(3):
                Fv[:, k] = np.bincount(ct.frame[idx], weights=w * ct.normal_[idx, k], minlength=ctx.T)[:ctx.T]
        n = max(1, int(round(NET_SMOOTH_S * ctx.hz)))
        return np.convolve(np.linalg.norm(Fv, axis=1), np.ones(n) / n, mode="same")
    return ctx.memo("netF", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    q = door_q(ctx)
    f = B.first_true(q >= DOOR_MOVED)
    if f is None:
        return None
    body = list(HY.body_entities(ctx.log))
    if not ctx.ct.c(body, door_ents(ctx))[max(0, f - 6):f + 1].any():         # moved by the body (any link: hole 5)
        return None
    return B.first_true(q >= DOOR_OPEN, f)


def e2(ctx):
    f1 = ctx.event("E1")
    fs = [item_in_frame(ctx, n) for n in ITEMS]
    fs = [f for f in fs if f is not None and f1 is not None and f > f1]
    return min(fs) if fs else None


def e3(ctx):
    f1 = ctx.event("E1")
    fs = [item_in_frame(ctx, n) for n in ITEMS]
    if f1 is None or any(f is None or f <= f1 for f in fs):
        return None
    return max(fs)


def entered_last(ctx) -> int | None:
    fs = [item_in_frame(ctx, n) for n in ITEMS]
    fs = [f for f in fs if f is not None]
    return max(fs) if fs else None


def e4(ctx):
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    start = max(f2, entered_last(ctx) or f2) + 1
    free = ~K.touching(ctx, list(HY.body_entities(ctx.log)), door_ents(ctx))
    m = (door_q(ctx) <= LATCHED) & free
    f = B.first_held(m, ctx.hz, REST_S, start)
    while f is not None:
        g = f
        while g > 0 and door_q(ctx)[g - 1] <= LATCHED:
            g -= 1
        w = B.n_frames(PUSH_S, ctx.hz)
        if K.touching(ctx, list(HY.body_entities(ctx.log)), door_ents(ctx))[max(0, g - w):g + 1].any():
            return f
        f = B.first_held(m, ctx.hz, REST_S, f + 1)
    return None


EVENTS = [
    Event("E1", "Door opened", e1, "the door >= 80 deg open, a body link on it when it first moved 3 deg"),
    Event("E2", "First item in the drum", e2, "after E1: an item >= 90 % inside the drum, settled 0.5 s, a hand on it "
          "in the 3 s before it entered"),
    Event("E3", "All items in the drum", e3, "after E1: both items in (as E2)"),
    Event("E4", "Door latched", e4, "after E2 and after the last item entered: the door within 1 deg of closed for "
          "0.5 s with no body link on it, a body link on it in the 1.5 s before"),
    Event("E5", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E4", hold_s=HOLD_S),
          "after E4: both wrists home, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate(eid, what):
    return K.gate_event(eid, what)


def check_c1(ctx):
    """source/rubric.md 7b: half for a hand on the handle at the unlatching (within 0.1 s of the first 3 deg),
    half for a hand on it over >= 25 % of [3 deg, E1] (the handle is out of reach past ~45 deg: the edge is pushed)."""
    q = door_q(ctx)
    f0, f1 = B.first_true(q >= DOOR_MOVED), ctx.event("E1")
    on = K.touching(ctx, hands(ctx), [DOOR])
    n = B.n_frames(UNLATCH_S, ctx.hz)
    first = bool(on[max(0, f0 - n):f0 + n + 1].any())
    m = on[f0:f1 + 1]
    v = float(m.mean()) if m.size else 0.0
    s = 0.5 * float(first) + 0.5 * min(1.0, v / HANDLE_FULL)
    return ItemResult(s, {"handle_at_unlatch": first, "handle_frac": v},
                      f"Hand on the handle at the unlatching: {'yes' if first else 'no'}; on it for {v:.0%} of the "
                      f"opening (full credit >= {HANDLE_FULL:.0%}).")


def check_c2(ctx):
    ok = {}
    for n in ITEMS:
        ok[n] = bool(K.touching(ctx, fingers(ctx), [n]).any())
    k = sum(ok.values())
    return ItemResult(k / len(ITEMS), {"by_fingers": ok}, f"{k}/{len(ITEMS)} items were handled with the fingers "
                      "(not only the palm or forearm).")


def check_c3(ctx):
    low = {n: float(verts(ctx, n)[..., 2].min()) for n in ITEMS}
    bad = [n for n, z in low.items() if z < FLOOR_Z]
    return ItemResult(0.0 if bad else 1.0, {"lowest_m": low},
                      ("Dropped on the floor: " + ", ".join(bad) + ".") if bad else "No item touched the floor.")


def check_c6(ctx):
    f4 = ctx.event("E4")
    f0 = max(0, (ctx.event("E2") or 0))
    x = net_door_force(ctx)[f0:f4 + 1]
    pk = float(x.max()) if x.size else 0.0
    return ItemResult(B.ramp(pk, F_FULL, F_ZERO), {"peak_N": pk},
                      f"Peak net body force on the door while closing {pk:.0f} N (the latch takes ~25 N; full credit "
                      f"<= {F_FULL:.0f} N, 0 at {F_ZERO:.0f} N; squeezing the handle does not count).")


def _allowed(ctx):
    a = dict(K.ALLOWED_STANDING)
    a["hands"] = list(door_ents(ctx)) + ["laundry", HAMPER] + list(ITEMS)
    a["forearms"] = list(a.get("forearms", [])) + [f"{DOOR}_leaf", "laundry"] + list(ITEMS)
    for g in ("R_arm", "L_arm"):                               # source/rubric.md 7b: arms may rest on the porthole rim
        a[g] = list(a.get(g, [])) + ["laundry"]
    for g in ("R_arm", "L_arm", "torso", "legs"):              # hole 11: the cloth may touch any link
        a[g] = list(a.get(g, [])) + list(ITEMS)
    return K.check_allowed_contacts(a)(ctx)


def check_x2(ctx):
    k = sum(item_in_frame(ctx, n) is not None for n in ITEMS)
    return ItemResult(k / len(ITEMS), {"items_in": k}, f"{k}/{len(ITEMS)} items ended up in the drum.")


def check_x3(ctx):
    # v7 end-state clause: 90 % is not a free exit: at the end every item still >= 90 % inside AND no item
    # vertex in the seal band (E4 after the last item is the gate of X4 / X5)
    end = {n: float(frac_in(ctx, n)[-1]) for n in ITEMS}
    seal_end = int(seal_hits(ctx)[-1])
    ok = all(v >= IN_FRAC for v in end.values()) and seal_end == 0
    return ItemResult(1.0 if ok else 0.5, {"frac_in_end": end, "seal_verts_end": seal_end},
                      "Both items are in the drum" + (" and stay there, nothing left in the seal." if ok else
                                                      ", but not all at the end (or a tail is left in the seal)."))


def check_x4(ctx):
    f4 = ctx.event("E4")
    end = float(door_q(ctx)[-1]) <= LATCHED
    return ItemResult(1.0 if end else 0.5, {"latched_end": end},
                      f"Latched at {f4 / ctx.hz:.2f} s" + (" and still latched at the end." if end else
                                                           ", but open again at the end."))


def check_x5(ctx):
    f4 = ctx.event("E4")
    n = seal_hits(ctx)
    lat = (door_q(ctx) <= LATCHED)
    lat[:f4] = False
    worst = int(n[lat].max()) if lat.any() else 0
    end = int(n[-1])
    ok = worst == 0 and end == 0
    return ItemResult(1.0 if ok else 0.0, {"seal_verts_latched": worst, "seal_verts_end": end},
                      "Nothing caught in the door seal." if ok else
                      f"{max(worst, end)} cloth vertices caught in the door seal while latched.")


ITEMS_ = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<=", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5")])),
    Item("M2", "motion", "Body", "The person stays standing in place", 2, K.check_standing(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band("E1", "E5", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6,
         lambda c: K.check_plausibility(objects=(DOOR,), reach=(door_side(c), ("onset", "E1"), "E1"))(c),
         multiplier="progress"),
    Item("M5", "motion", "Door hand", "The reach to the door handle is one smooth movement", 3,
         lambda c: K.check_smoothness(door_side(c), (("onset", None), door_touch(c)), what="the reach to the door")(c)),
    Item("M6", "motion", "R hand", "The right hand returns", 3, K.check_home("R"),
         gate=gate("E4", "door latched"), gate_label="E4"),
    Item("M7", "motion", "L hand", "The left hand returns", 3, K.check_home("L"),
         gate=gate("E4", "door latched"), gate_label="E4"),
    # ---- Contact (30)
    Item("C1", "contact", "Door hand", "The door is opened by its handle", 5, check_c1,
         gate=gate("E1", "door opened"), gate_label="E1"),
    Item("C2", "contact", "Fingers", "The clothes are taken with the fingers", 5, check_c2,
         gate=gate("E2", "an item in the drum"), gate_label="E2"),
    Item("C3", "contact", "Clothes", "Nothing is dropped on the floor", 6, check_c3,
         gate=gate("E2", "an item in the drum"), gate_label="E2"),
    Item("C4", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C5", "contact", "Body", "Balance is kept throughout", 6, K.check_stance(), multiplier="progress"),
    Item("C6", "contact", "Door", "The door is closed with person-like force", 3, check_c6,
         gate=gate("E4", "door latched"), gate_label="E4"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Door", "The washer door is opened", 6,
         K.check_event("E1", "The door was opened at {t}.", "The door was not opened wide.")),
    Item("X2", "manipulation", "Clothes", "Clothes go into the drum", 8, check_x2,
         gate=gate("E2", "an item in the drum"), gate_label="E2"),
    Item("X3", "manipulation", "Clothes", "All the clothes are in the drum (success criterion 1)", 12, check_x3,
         gate=gate("E3", "all items in"), gate_label="E3"),
    Item("X4", "manipulation", "Door", "The door is closed until it latches (success criterion 2)", 10, check_x4,
         gate=gate("E4", "door latched"), gate_label="E4"),
    Item("X5", "manipulation", "Seal", "Nothing is caught in the door seal (success criterion 3)", 9, check_x5,
         gate=gate("E4", "door latched"), gate_label="E4"),
]


def build_rubric() -> Rubric:
    return Rubric(task="load_washer", title="Load a front-loading washer", items=list(ITEMS_), events=list(EVENTS))
