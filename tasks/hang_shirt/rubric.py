"""hang_shirt rubric (ADL-005; 2026-11-15): tasks/hang_shirt/source/rubric.md on logs.

STATUS pending_physics: written against the PLANNED physics (a cloth button-up shirt with a button and buttonhole; no
garment or button model exists on MuJoCo 4.0.1). The rubric reads what the built scene logs today (the hanger's frame,
the rod's constants, contacts, the standing body) plus the planned shirt (extra/shirt_verts; landmarks shoulder_L/R,
collar, top_button, top_buttonhole; panels front_L, front_R, back).

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand takes the hanger; the other handles the shirt.
  2. "Slide it into a shoulder" = a hanger arm's tip lies between the shirt's front and back panels (nearest front and
     back vertices within 5 cm, the tip between them) within 7 cm of that shoulder's landmark.
  3. "Fasten the top button" = the button landmark within 6 mm of the buttonhole landmark, and still at the end.
  4. "Hang the shirt back on the rod" = the hanger's hook on the rod (its arc centre <= 1.5 cm from the rod's axis,
     within the rod's length), both arms still inside the shoulders, the shirt clear of the counter, no hand on the
     hanger or shirt for 0.5 s, a hand on the hanger in the second before.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

ROD, HANG, SHIRT = "rod", "hanger", "shirt"
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote)
REST_S = 0.5                 # chosen: released = no hand for 0.5 s
CARRY_S = 1.0                # chosen: a hand on the hanger within 1 s before it rests (recurring hole 7)
TOUCH_S = 0.5                # chosen
OFF_ROD_M = 0.03             # chosen: off the rod = the hook's arc centre > 3 cm from the rod's axis
ON_ROD_M = 0.015             # chosen: on the rod = <= 1.5 cm (hook centreline radius 21 mm, rod radius 16 mm)
PANEL_M = 0.05               # chosen: the nearest front / back vertex within 5 cm of the tip (mesh 3 cm planned)
SHOULDER_M = 0.07            # chosen: the tip within 7 cm of the shoulder landmark (a shoulder seam ~15 cm long)
BUTTON_M = 0.006             # chosen: button within 6 mm of the hole (a ~11 mm shirt button; estimate)
CLEAR_M = 0.03               # chosen: no shirt vertex over the counter lower than 3 cm above its top
COLLAR_M = 0.12              # chosen: a "collar / shoulder" hand contact within 12 cm of the collar or a shoulder
COLLAR_FULL = 0.7            # chosen: >= 70 % of the shirt-hand contact frames there
STEADY_FULL = 0.6            # chosen: the other hand on the shirt on >= 60 % of the insertion
TIME_FULL, TIME_ZERO = 45.0, 90.0      # estimate / chosen: a person ~20-30 s (no timed data found)
TIPS_LOCAL = np.array([[-0.205, 0.0, -0.125], [0.205, 0.0, -0.125]])   # derived: the hanger's arm ends (catalog.d)


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def touch_recent(ctx, links, ents, win_s=TOUCH_S) -> np.ndarray:
    m = K.touching(ctx, links, ents)
    n = B.n_frames(win_s, ctx.hz)
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(ctx.T)
    return (c[i + 1] - c[np.maximum(0, i - n)]) > 0


def sc(ctx):
    return K.obj_const(ctx, SHIRT)


def verts(ctx):
    return ctx.memo("V", lambda: np.asarray(ctx.log.arrays["extra/shirt_verts"], np.float64).reshape(ctx.T, -1, 3))


def lm(ctx, key):
    return np.asarray(sc(ctx)["landmarks"][key], int)


def tips(ctx) -> np.ndarray:
    def build():
        p, q = K.obj_pose(ctx, HANG)
        return np.stack([p + S.qrot(q, np.broadcast_to(TIPS_LOCAL[k], (ctx.T, 3))) for k in range(2)], 1)
    return ctx.memo("tips", build)


def rod_dist(ctx) -> np.ndarray:
    def build():
        rc = K.obj_const(ctx, ROD)
        c, a, hl = np.asarray(rc["centre"], float), np.asarray(rc["axis_world"], float), float(rc["half_length"])
        p, _ = K.obj_pose(ctx, HANG)
        rel = p - c
        s = rel @ a
        d = np.linalg.norm(rel - s[:, None] * a, axis=1)
        return np.where(np.abs(s) <= hl, d, np.inf)
    return ctx.memo("rodd", build)


def inside(ctx) -> np.ndarray:
    """(T, 2 shoulders L/R) is some hanger tip inside that shoulder (judgment call 2)."""
    def build():
        V = verts(ctx)
        P = tips(ctx)
        pan = sc(ctx)["panels"]
        fr_i = np.asarray(pan["front_L"] + pan["front_R"], int)
        bk_i = np.asarray(pan["back"], int)
        out = np.zeros((ctx.T, 2), bool)
        for si, key in enumerate(("shoulder_L", "shoulder_R")):
            sh = V[:, lm(ctx, key)].mean(1)
            for k in range(2):
                p = P[:, k]
                df = np.linalg.norm(V[:, fr_i] - p[:, None], axis=2)
                db = np.linalg.norm(V[:, bk_i] - p[:, None], axis=2)
                f = V[np.arange(ctx.T), fr_i[df.argmin(1)]]
                b = V[np.arange(ctx.T), bk_i[db.argmin(1)]]
                between = (np.sum((p - f) * (b - f), 1) > 0) & (np.sum((p - b) * (f - b), 1) > 0)
                ok = (df.min(1) <= PANEL_M) & (db.min(1) <= PANEL_M) & between & \
                     (np.linalg.norm(p - sh, axis=1) <= SHOULDER_M)
                out[:, si] |= ok
        return out
    return ctx.memo("inside", build)


def buttoned(ctx) -> np.ndarray:
    V = verts(ctx)
    return np.linalg.norm(V[:, lm(ctx, "top_button")].mean(1) - V[:, lm(ctx, "top_buttonhole")].mean(1), axis=1) <= \
        BUTTON_M


def hanger_side(ctx) -> str:
    def build():
        a = K.touching(ctx, K.hand("R").links, [HANG]).sum()
        b = K.touching(ctx, K.hand("L").links, [HANG]).sum()
        return "R" if a >= b else "L"
    return ctx.memo("hside", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = float(ctx.C["table"]["z_top"])
    pr, _ = K.link_pose(ctx, K.hand("R").palm)
    pl, _ = K.link_pose(ctx, K.hand("L").palm)
    return B.first_true((pr[:, 2] > z) | (pl[:, 2] > z))


def body_on_shirt(ctx):
    return touch_recent(ctx, hands(ctx), [SHIRT, HANG])


def e6(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    zT = float(ctx.C["table"]["z_top"])
    V = verts(ctx)
    over = S.point_in_polygon(V[:, :, :2].reshape(-1, 2), ctx.C["table"]["polygon"]).reshape(ctx.T, -1)
    clear = ~(over & (V[:, :, 2] <= zT + CLEAR_M)).any(1)            # nothing of the shirt resting on the counter
    free = ~K.touching(ctx, hands(ctx), [SHIRT, HANG])
    m = (rod_dist(ctx) <= ON_ROD_M) & inside(ctx).all(1) & clear & free & K.still(ctx, HANG)
    f = B.first_held(m, ctx.hz, REST_S, f4 + 1)
    if f is None:
        return None
    w = int(round(CARRY_S * ctx.hz))
    return f if bool(K.touching(ctx, hands(ctx), [HANG])[max(0, f - w):f + 1].any()) else None


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the counter top"),
    Event("E2", "Hanger off the rod", K.ev(lambda c: (rod_dist(c) > OFF_ROD_M) & K.touching(c, hands(c), [HANG]),
                                           after="E1", hold_s=HOLD_S),
          "after E1: the hook's arc centre > 3 cm from the rod's axis, a hand on the hanger, 0.2 s"),
    Event("E3", "First shoulder on", K.ev(lambda c: inside(c).any(1) & body_on_shirt(c), after="E2"),
          "after E2: a hanger arm inside one shoulder, a hand on the shirt or hanger within 0.5 s"),
    Event("E4", "Both shoulders on", K.ev(lambda c: inside(c).all(1) & body_on_shirt(c), after="E3"),
          "after E3: the two arms inside the two shoulders, a hand on the shirt or hanger within 0.5 s"),
    Event("E5", "Top button fastened", K.ev(lambda c: buttoned(c) & touch_recent(c, hands(c), [SHIRT], 1.0),
                                            after="E1", hold_s=HOLD_S),
          "after E1: the button within 6 mm of its hole for 0.2 s, a hand on the shirt within 1 s"),
    Event("E6", "Hung on the rod", e6, "after E4: hook on the rod, both arms inside, the shirt clear of the counter, no "
          "hand on hanger or shirt 0.5 s, still; a hand on the hanger in the second before"),
    Event("E7", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E6", hold_s=HOLD_S),
          "after E6: both wrists home, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate(eid, what):
    return K.gate_event(eid, what)


def check_c1(ctx):
    f2, f4 = ctx.event("E2"), ctx.event("E4")
    other = K.other(hanger_side(ctx))
    m = K.touching(ctx, K.hand(other).links, [SHIRT])[f2:f4 + 1]
    v = float(m.mean()) if m.size else 0.0
    return ItemResult(min(1.0, v / STEADY_FULL), {"shirt_held_frac": v},
                      f"The {'right' if other == 'R' else 'left'} hand held the shirt on {v:.0%} of the insertion "
                      f"(full credit >= {STEADY_FULL:.0%}).")


def check_c2(ctx):
    f2, f4 = ctx.event("E2"), ctx.event("E4")
    ct = ctx.ct
    V = verts(ctx)
    keys = np.concatenate([lm(ctx, "collar"), lm(ctx, "shoulder_L"), lm(ctx, "shoulder_R")])
    idx = ct.records(hands(ctx), [SHIRT])
    good, tot = 0, 0
    for r in idx:
        f = int(ct.frame[r])
        if f < f2 or f > f4:
            continue
        tot += 1
        good += int(np.linalg.norm(V[f, keys] - ct.point_[r], axis=1).min() <= COLLAR_M)
    v = good / tot if tot else 0.0
    return ItemResult(min(1.0, v / COLLAR_FULL), {"collar_frac": v},
                      f"{v:.0%} of the hand-shirt contacts during the insertion were at the collar or shoulders "
                      f"(full credit >= {COLLAR_FULL:.0%}).")


def check_c3(ctx):
    f5 = ctx.event("E5")
    V = verts(ctx)
    b = V[:, lm(ctx, "top_button")].mean(1)
    tipl = [K.hand(s).fingers[f][-1] for s in ("R", "L") for f in ("thumb", "index", "middle")]
    w = slice(max(0, f5 - B.n_frames(1.0, ctx.hz)), f5 + 1)
    best = min(float(np.linalg.norm(K.link_pose(ctx, l)[0][w] - b[w], axis=1).min()) for l in tipl)
    ok = best <= 0.06
    return ItemResult(1.0 if ok else 0.3, {"tip_to_button_m": best},
                      f"Fingertips came within {best * 100:.1f} cm of the button while it was fastened" +
                      ("." if ok else " (not by the fingertips)."))


def check_x4(ctx):
    f5 = ctx.event("E5")
    end = bool(buttoned(ctx)[-1])
    return ItemResult(1.0 if end else 0.0, {"buttoned_at_end": end},
                      f"The top button was fastened at {f5 / ctx.hz:.2f} s" + (" and stays fastened." if end else
                                                                               ", but is open at the end."))


def check_x5(ctx):
    f6 = ctx.event("E6")
    ok = bool(inside(ctx)[-1].all() and rod_dist(ctx)[-1] <= ON_ROD_M)
    return ItemResult(1.0 if ok else 0.5, {"hung_at_end": ok},
                      f"Hung on the rod at {f6 / ctx.hz:.2f} s" + (", still there at the end." if ok else
                                                                    ", but not hanging so at the end."))


def _allowed(ctx):
    a = dict(K.ALLOWED_STANDING)
    a["hands"] = [HANG, SHIRT, ROD, "table:top"]
    for g in ("forearms", "R_arm", "L_arm", "torso", "legs"):          # hole 11: the shirt may touch any link
        a[g] = list(a.get(g, [])) + [SHIRT]
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<=", "E5"), ("E5", "<", "E6"),
         ("E6", "<", "E7")])),
    Item("M2", "motion", "Body", "The person stays standing in place", 2, K.check_standing(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band("E1", "E7", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6,
         lambda c: K.check_plausibility(objects=(HANG,), reach=(hanger_side(c), ("onset", "E2"), "E2"))(c),
         multiplier="progress"),
    Item("M5", "motion", "Hanger hand", "The reach up to the hanger is one smooth movement", 3,
         lambda c: K.check_smoothness(hanger_side(c), (("onset", "E2"), "E2"), what="the reach to the hanger")(c)),
    Item("M6", "motion", "R hand", "The right hand returns", 3, K.check_home("R"),
         gate=gate("E6", "hung on the rod"), gate_label="E6"),
    Item("M7", "motion", "L hand", "The left hand returns", 3, K.check_home("L"),
         gate=gate("E6", "hung on the rod"), gate_label="E6"),
    # ---- Contact (30)
    Item("C1", "contact", "Other hand", "The other hand holds the shirt while the hanger goes in", 6, check_c1,
         gate=gate("E4", "both shoulders on"), gate_label="E4"),
    Item("C2", "contact", "Shirt hand", "The shirt is handled by its collar and shoulders", 6, check_c2,
         gate=gate("E4", "both shoulders on"), gate_label="E4"),
    Item("C3", "contact", "Fingers", "The button is fastened with the fingertips", 5, check_c3,
         gate=gate("E5", "button fastened"), gate_label="E5"),
    Item("C4", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C5", "contact", "Body", "Balance is kept throughout", 8, K.check_stance(), multiplier="progress"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Hanger", "The hanger is taken off the rod", 5,
         K.check_event("E2", "The hanger came off the rod at {t}.", "The hanger was not taken off the rod.")),
    Item("X2", "manipulation", "Shirt", "The hanger goes into one shoulder", 8,
         K.check_event("E3", "One shoulder on at {t}.", "No hanger arm went into a shoulder.")),
    Item("X3", "manipulation", "Shirt", "...and then the other (both shoulders on the hanger)", 10,
         K.check_event("E4", "Both shoulders on at {t}.", "The hanger never had both shoulders on.")),
    Item("X4", "manipulation", "Shirt", "The top button is fastened", 8, check_x4, gate=gate("E5", "button fastened"),
         gate_label="E5"),
    Item("X5", "manipulation", "Shirt", "The shirt hangs on the rod (the success criterion)", 14, check_x5,
         gate=gate("E6", "hung on the rod"), gate_label="E6"),
]


def build_rubric() -> Rubric:
    return Rubric(task="hang_shirt", title="Hang a button-up shirt on a hanger", items=list(ITEMS), events=list(EVENTS))
