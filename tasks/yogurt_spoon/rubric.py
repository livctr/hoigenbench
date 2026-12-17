"""yogurt_spoon rubric (ADL-034; 2026-11-15): tasks/yogurt_spoon/source/rubric.md on logs.

v2 (2026-11-21: the lid rule and the spoonful rule, source/rubric.md section 9) on the built scene (task.yaml cup
k8_yogurt_cup, hoigenbench/sim/objects/k8_paste.py): e6_yogurt's PP cup and 6-strip foil lid on its R1 adhesive seal,
hinged on its last crease at the far rim (a free 0.4 g lid is a pending light part: the lid is peeled fully BACK, v2 lid rule);
the 150 g of yogurt is a computed volume (SpoonfulHook, read-only) whose spoonful is logged as
extra/cup_yog_load_g (v2 spoonful rule). The rubric reads the cup's frame (rim at its dims height, mouth radius and wall taper from
its constants), the spoon's frame and bowl (catalog dinner_spoon: bowl ellipsoid at local +x), the object `lid` (frame =
the tab strip's crease centre, +x toward the tab, z normal to the foil), the lid's LidLog extras (extra/lid_sealed per
strip, extra/lid_strips the strip centres, world), the yogurt ledger extra/cup_yog_load_g and contacts.

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand peels and scoops; the other may hold the cup (manner, C1).
  2. "Peel the foil lid by its tab" = the lid tilted >= 45 deg from the cup's top (peeled back) with a hand on it;
     the tab pinch is manner (C2).
  3. (v2 lid rule) "Lid fully removed" = the lid peeled fully back, still hinged at the far rim: every seal strip released,
     the lid frame >= 6 cm from the rim's centre, a hand on it, 0.2 s; "set aside" = then no strip centre over (or in) the
     opening, released 0.5 s and still, a hand on it in the second before.
  4. (v2 spoonful rule) "A spoonful" = >= 7.5 g (5 % of the 150 g) in the spoon's bowl (the computed load, extra/cup_yog_load_g),
     the bowl >= 1 cm above the rim (never inside the cup: recurring hole 22), a hand on the spoon.
  5. "Held level" = the spoon's bowl normal within 20 deg of vertical with the spoonful in it, held, for 1 s.
  6. The episode ends with the spoon held (the ADL's end state); there is no return to the lap.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180              # chosen (unit conversion)
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote)
REST_S = 0.5                 # chosen: released = no hand for 0.5 s
CARRY_S = 1.0                # chosen: a hand on the lid within 1 s before it came to rest (recurring hole 7)
LEVEL_S = 1.0                # chosen: the spoonful held level for 1 s
PEEL_DEG = 45.0              # chosen: the lid peeled back = tilted >= 45 deg from the cup's top
AWAY_D = 0.06                # chosen: peeled back / aside = the lid frame >= 6 cm from the rim's centre (lid r ~37 mm)
SCOOP_SHARE = 0.05           # chosen: a spoonful = >= 5 % of the cup's yogurt (7.5 g of 150 g; a dinner spoon holds
                             # ~5-10 g); v2 spoonful rule: grams = SCOOP_SHARE x constants objects.cup.yogurt.mass_g
ABOVE_RIM = 0.01             # chosen: the bowl >= 1 cm above the rim = out of the cup
LEVEL_DEG = 20.0             # chosen: held level = the bowl normal within 20 deg of vertical
STEADY_FULL, STEADY_ZERO = 0.7, 0.2    # chosen: share of the peel frames with the other hand on the cup
TIPS_FULL, TIPS_ZERO = 0.8, 0.4        # chosen: share of the hand force on the lid from thumb / index / middle tips
CUP_FULL, CUP_ZERO = 0.01, 0.05        # chosen: cup displacement with no hand on it
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)      # derived full band 4.5-6.2 (the grip-load v2, AUTHORING 7.4; the 30 g spoon is
                                       # above the ~25 g light-object limit) / chosen 0-points
TIME_FULL, TIME_ZERO = 30.0, 60.0      # estimate / chosen: ~3 s reach + 4 s peel + 2 s aside + 2 s spoon + 3 s scoop +
                                       # 1 s hold ~ 15 s; no timed data
LID = "lid"                  # the planned lid's entity / object name


class Scene:
    def __init__(self, ctx):
        objs = ctx.C["objects"]
        self.cup = next(k for k, v in objs.items() if str(v.get("catalog", "")).startswith("yogurt_cup") or k == "cup")
        self.spoon = next(k for k, v in objs.items() if v.get("catalog") == "dinner_spoon")
        self.rim = float(objs[self.cup]["dims"]["height"])
        bl = next(p for p in objs[self.spoon]["catalog_parts"] if p["name"] == "bowl")
        self.bowl_c, self.bowl_s = np.asarray(bl["pos"], float), np.asarray(bl["size"], float)
        self.has_lid = LID in set(ctx.log.meta.get("object_names") or [])
        c = objs[self.cup]
        y = c.get("yogurt") or {}
        self.yog_key = f"extra/{self.cup}_yog_load_g"                    # k8_paste.SpoonfulHook's load in the dish
        self.has_yog = self.yog_key in ctx.log.arrays and "mass_g" in y
        self.scoop_g = SCOOP_SHARE * float(y.get("mass_g", 150.0))       # 7.5 g (v2 spoonful rule)
        # the opening (v2 lid rule): the mouth radius and the tapered wall, all from the cup's constants
        d = c["dims"]
        self.mouth_r = float(c.get("mouth_radius", 0.5 * float(d.get("top_diameter", 0.075))))
        wall = 0.5 * float(d.get("top_diameter", 2 * self.mouth_r)) - self.mouth_r
        self.base_r_in = 0.5 * float(d.get("base_diameter", 2 * (self.mouth_r + wall))) - wall
        self.z_T = float(ctx.C["table"]["z_top"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx))


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def hand_on(ctx, ent) -> np.ndarray:
    return ctx.memo(("hand_on", ent), lambda: K.touching(ctx, hands(ctx), [ent]))


def rim_centre(ctx) -> np.ndarray:
    s = sc(ctx)
    p, q = K.obj_pose(ctx, s.cup)
    return p + S.qrot(q, np.broadcast_to([0.0, 0.0, s.rim], (ctx.T, 3)))


def lid_tilt(ctx) -> np.ndarray:
    """Angle (deg) between the lid's normal and the cup's axis."""
    def build():
        _, ql = K.obj_pose(ctx, LID)
        _, qc = K.obj_pose(ctx, sc(ctx).cup)
        z = np.broadcast_to([0.0, 0.0, 1.0], (ctx.T, 3))
        c = np.sum(S.qrot(ql, z) * S.qrot(qc, z), axis=1)
        return np.degrees(np.arccos(np.clip(c, -1, 1)))
    return ctx.memo("lid_tilt", build)


def lid_away(ctx) -> np.ndarray:
    """The lid frame (the tab strip's crease) >= AWAY_D from the rim's centre. v2 lid rule: no "not touching the cup" (the
    lid stays hinged on the far rim)."""
    def build():
        pl, _ = K.obj_pose(ctx, LID)
        return np.linalg.norm(pl - rim_centre(ctx), axis=1) >= AWAY_D
    return ctx.memo("lid_away", build)


def lid_unsealed(ctx) -> np.ndarray:
    """(T,) every seal strip released (extra/lid_sealed all 0: e6_yogurt.LidLog, read-only; False if not logged)."""
    def build():
        a = ctx.log.arrays.get("extra/lid_sealed")
        if a is None:
            return np.zeros(ctx.T, bool)
        return ~(np.asarray(a, np.float64).reshape(ctx.T, -1) > 0.5).any(axis=1)
    return ctx.memo("lid_unsealed", build)


def strip_over_opening(ctx, skip_root: bool = False) -> np.ndarray:
    """(T,) a lid strip's centre (extra/lid_strips, world) over the opening (above the rim within the mouth radius) or in
    it (below the rim inside the tapered inner wall), in the cup's frame. True if not logged."""
    def build():
        a = ctx.log.arrays.get("extra/lid_strips")
        if a is None:
            return np.ones(ctx.T, bool)
        s = sc(ctx)
        P = np.asarray(a, np.float64).reshape(ctx.T, -1, 3)
        p, q = K.obj_pose(ctx, s.cup)
        n = P.shape[1]
        L = S.qinvrot(np.repeat(q, n, axis=0), (P - p[:, None, :]).reshape(-1, 3)).reshape(ctx.T, n, 3)
        r, z = np.hypot(L[..., 0], L[..., 1]), L[..., 2]
        r_in = s.base_r_in + (s.mouth_r - s.base_r_in) * np.clip(z / s.rim, 0.0, 1.0)
        over = ((z >= s.rim) & (r < s.mouth_r)) | ((z > 0.0) & (z < s.rim) & (r < r_in))
        if skip_root:                    # v7: the root strip (last) is hinged on the far rim by design
            over = over[:, :-1]
        return over.any(axis=1)
    return ctx.memo("strip_over_noroot" if skip_root else "strip_over", build)


def lid_open(ctx) -> np.ndarray:
    """v2 lid rule: the lid peeled fully back = every seal released and the lid frame >= AWAY_D from the rim's centre."""
    return ctx.memo("lid_open", lambda: lid_unsealed(ctx) & lid_away(ctx))


def spoon_held(ctx) -> np.ndarray:
    s = sc(ctx)
    return ctx.memo("sh", lambda: K.grasped_by(ctx, "R", s.spoon, min_fingers=1).holds
                    | K.grasped_by(ctx, "L", s.spoon, min_fingers=1).holds)


def spoonful(ctx) -> np.ndarray:
    """Per frame: grams of yogurt in the spoon's dish (v2 spoonful rule: extra/cup_yog_load_g, k8_paste.SpoonfulHook: loaded only
    when the dish leaves the yogurt, capped by the yield-stress heap, lost by a tilt; 0 if not logged)."""
    def build():
        s = sc(ctx)
        if not s.has_yog:
            return np.zeros(ctx.T)
        return np.asarray(ctx.log.arrays[s.yog_key], np.float64).reshape(ctx.T, -1)[:, 0]
    return ctx.memo("spoonful", build)


def bowl_world(ctx) -> np.ndarray:
    s = sc(ctx)
    p, q = K.obj_pose(ctx, s.spoon)
    return p + S.qrot(q, np.broadcast_to(s.bowl_c, (ctx.T, 3)))


def spoon_tilt(ctx) -> np.ndarray:
    _, q = K.obj_pose(ctx, sc(ctx).spoon)
    z = S.qrot(q, np.broadcast_to([0.0, 0.0, 1.0], (ctx.T, 3)))
    return np.degrees(np.arccos(np.clip(z[:, 2], -1, 1)))


def scooped(ctx) -> np.ndarray:
    def build():
        out = (spoonful(ctx) >= sc(ctx).scoop_g) & spoon_held(ctx)
        out &= bowl_world(ctx)[:, 2] >= rim_centre(ctx)[:, 2] + ABOVE_RIM
        return out
    return ctx.memo("scooped", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = sc(ctx).z_T
    pr, _ = K.link_pose(ctx, K.hand("R").palm)
    pl, _ = K.link_pose(ctx, K.hand("L").palm)
    return B.first_true((pr[:, 2] > z) | (pl[:, 2] > z))


def e2(ctx):
    f1 = ctx.event("E1")
    if f1 is None or not sc(ctx).has_lid:
        return None
    m = (lid_tilt(ctx) >= PEEL_DEG) & hand_on(ctx, LID)
    m[:f1] = False
    return B.first_true(m)


def e3(ctx):
    if ctx.event("E2") is None:
        return None
    return K.ev(lambda c: lid_open(c) & hand_on(c, LID), hold_s=HOLD_S, after="E2")(ctx)


def e4(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    m = lid_open(ctx) & ~strip_over_opening(ctx, skip_root=True) & ~hand_on(ctx, LID) & K.still(ctx, LID)   # v7
    f = B.first_held(m, ctx.hz, REST_S, f3 + 1)
    if f is None:
        return None
    w = int(round(CARRY_S * ctx.hz))
    return f if bool(hand_on(ctx, LID)[max(0, f - w):f + 1].any()) else None


def e5(ctx):
    sp = sc(ctx).spoon
    return K.ev(lambda c: K.lifted(c, sp) & hand_on(c, sp), hold_s=HOLD_S, after="E1")(ctx)


def e6(ctx):
    f2, f5 = ctx.event("E2"), ctx.event("E5")
    if f2 is None or f5 is None:
        return None
    m = scooped(ctx).copy()
    m[:max(f2, f5) + 1] = False
    return B.first_true(m)


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    m = scooped(ctx) & (spoon_tilt(ctx) <= LEVEL_DEG)
    return B.first_held(m, ctx.hz, LEVEL_S, f6)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the table top"),
    Event("E2", "Lid peeled back", e2, "after E1: the lid tilted >= 45 deg from the cup's top, a hand on it"),
    Event("E3", "Lid peeled fully back", e3, "after E2: every seal strip released, the lid frame >= 6 cm from the rim's "
          "centre, a hand on it, 0.2 s (v2 lid rule)"),
    Event("E4", "Lid set aside", e4, "after E3: the lid still peeled fully back with no strip except the hinged root strip "
          "over the opening, no hand 0.5 s, still; a hand on it in the second before (v2 lid rule, v7)"),
    Event("E5", "Spoon taken", e5, "after E1: the spoon lifted >= 3 cm, a hand on it, 0.2 s"),
    Event("E6", "Spoonful scooped", e6, "after E2 and E5: >= 7.5 g (5 % of the yogurt) in the spoon's bowl, the bowl >= 1 cm "
          "above the rim, the spoon held (v2 spoonful rule)"),
    Event("E7", "Held level", e7, "after E6: the spoonful held with the bowl within 20 deg of level for 1 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate(eid, what):
    return K.gate_event(eid, what)


def lid_side(ctx) -> str:
    if not sc(ctx).has_lid:
        return "R"
    r = K.touching(ctx, K.hand("R").links, [LID]).sum()
    l = K.touching(ctx, K.hand("L").links, [LID]).sum()
    return "R" if r >= l else "L"


def spoon_side(ctx) -> str:
    s = sc(ctx)
    r = K.touching(ctx, K.hand("R").links, [s.spoon]).sum()
    l = K.touching(ctx, K.hand("L").links, [s.spoon]).sum()
    return "R" if r >= l else "L"


def check_m4(ctx):
    side = lid_side(ctx)
    r = K.check_path_ratio(side, "E2")(ctx)
    return ItemResult(r.score, r.evidence, f"({'right' if side == 'R' else 'left'} hand, the lid's tab) {r.note}")


def check_m5(ctx):
    s = sc(ctx)
    objs = (s.cup, s.spoon) + ((LID,) if s.has_lid else ())
    return K.check_plausibility(objects=objs, reach=(lid_side(ctx), ("onset", "E2"), "E2"))(ctx)


def check_m6(ctx):
    side = spoon_side(ctx)
    f6, f7 = ctx.event("E6"), ctx.event("E7")
    inside = bowl_world(ctx)[:, 2] < rim_centre(ctx)[:, 2] + ABOVE_RIM
    lo = int(np.flatnonzero(inside[:f6 + 1])[-1]) if inside[:f6 + 1].any() else f6
    hi = min(ctx.T - 1, f7 + int(round(LEVEL_S * ctx.hz)))
    return K.check_smoothness(side, (lo, hi), what="the lift of the spoonful out of the cup")(ctx)


def _peel_window(ctx) -> np.ndarray:
    m = np.zeros(ctx.T, bool)
    f2, f3 = ctx.event("E2"), ctx.event("E3")
    if f2 is not None and f3 is not None:
        lo = f2
        h = hand_on(ctx, LID)
        while lo > 0 and h[lo - 1]:
            lo -= 1                                         # from the start of the grasp run that peeled it
        m[lo:f3 + 1] = True
    return m


def check_c1(ctx):
    s = sc(ctx)
    m = _peel_window(ctx)
    other = K.touching(ctx, K.hand(K.other(lid_side(ctx))).links, [s.cup])
    v = float(other[m].mean()) if m.any() else 0.0
    return ItemResult(B.ramp(-v, -STEADY_FULL, -STEADY_ZERO), {"steady_frac": v},
                      f"The other hand holds the cup on {v:.0%} of the peeling frames (full credit >= {STEADY_FULL:.0%}, "
                      f"0 at {STEADY_ZERO:.0%}).")


def check_c2(ctx):
    m = _peel_window(ctx)
    side = lid_side(ctx)
    H = K.hand(side)
    tips = [H.fingers[f][-1] for f in ("thumb", "index", "middle")]
    Ft = float(K.force(ctx, tips, [LID])[m].sum())
    Fa = float(K.force(ctx, H.links, [LID])[m].sum())
    v = Ft / Fa if Fa > 0 else 0.0
    return ItemResult(B.ramp(-v, -TIPS_FULL, -TIPS_ZERO), {"tip_frac": v},
                      f"{v:.0%} of the hand force on the lid came from the thumb, index and middle tips while peeling "
                      f"(full credit >= {TIPS_FULL:.0%}, 0 at {TIPS_ZERO:.0%}).")


def check_c3(ctx):
    s = sc(ctx)
    f2 = ctx.event("E2")
    p, _ = K.obj_pose(ctx, s.cup)
    free = ~hand_on(ctx, s.cup)
    dp = np.linalg.norm(np.diff(p, axis=0), axis=1)
    m = free[1:] & free[:-1]
    m[:f2] = False
    d = float(dp[m].sum())
    return ItemResult(B.ramp(d, CUP_FULL, CUP_ZERO), {"cup_slid_m": d},
                      f"The cup moved {d * 100:.1f} cm with no hand on it (full credit <= {CUP_FULL * 100:.0f} cm, 0 at "
                      f"{CUP_ZERO * 100:.0f} cm).")


def check_c5(ctx):
    return K.check_grip_band(spoon_side(ctx), sc(ctx).spoon, GRIP_BAND)(ctx)


def _allowed(ctx):
    s = sc(ctx)
    a = dict(K.ALLOWED_SEATED)
    a["R_hand"] = a["L_hand"] = [s.cup, s.spoon, LID, "table:top"]
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E6"), ("E5", "<", "E6"),
         ("E6", "<=", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band("E1", "E7", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Wrist", "The hand reaches for the lid's tab", 3, check_m4),
    Item("M5", "motion", "Body", "Physically plausible human motion", 6, check_m5, multiplier="progress"),
    Item("M6", "motion", "Spoon hand", "The spoonful is lifted out smoothly", 6, check_m6,
         gate=gate("E7", "held level"), gate_label="E7"),
    # ---- Contact (30)
    Item("C1", "contact", "Other hand", "The other hand holds the cup while peeling", 6, check_c1,
         gate=gate("E3", "lid peeled fully back"), gate_label="E3"),
    Item("C2", "contact", "Peeling hand", "The tab is pinched with the fingertips", 6, check_c2,
         gate=gate("E3", "lid peeled fully back"), gate_label="E3"),
    Item("C3", "contact", "Cup", "The cup is not knocked", 5, check_c3, gate=gate("E2", "lid peeled back"),
         gate_label="E2"),
    Item("C4", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C5", "contact", "Spoon hand", "Grip on the spoon in the human range", 8, check_c5,
         gate=gate("E6", "spoonful scooped"), gate_label="E6"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Lid", "The lid is peeled back by hand", 6,
         K.check_event("E2", "The lid was peeled back at {t}.", "The lid was never peeled back.")),
    Item("X2", "manipulation", "Lid", "The lid is peeled fully back (success criterion, part 1)", 10,
         K.check_event("E3", "The lid was peeled fully back at {t}.", "The lid was not peeled fully back.")),
    Item("X3", "manipulation", "Lid", "The lid is set aside", 5,
         K.check_event("E4", "The lid was set aside at {t}.", "The lid was not set aside.")),
    Item("X4", "manipulation", "Spoon", "The spoon is taken", 4,
         K.check_event("E5", "The spoon was taken at {t}.", "The spoon was never taken.")),
    Item("X5", "manipulation", "Spoon", "A spoonful is scooped", 8,
         K.check_event("E6", "A spoonful was scooped at {t}.", "No spoonful was scooped.")),
    Item("X6", "manipulation", "Spoon", "The spoonful is held level (success criterion, part 2)", 12,
         K.check_event("E7", "The spoonful was held level from {t}.", "The spoonful was not held level for 1 s.")),
]


def build_rubric() -> Rubric:
    return Rubric(task="yogurt_spoon", title="Open a yogurt cup and take a spoonful", items=list(ITEMS),
                  events=list(EVENTS))
