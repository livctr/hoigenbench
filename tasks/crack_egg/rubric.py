"""crack_egg rubric (ADL-048; 2026-11-15): tasks/crack_egg/source/rubric.md on logs.

STATUS pending_physics: written against the PLANNED physics (an eggshell that fractures on an impact into halves the
hands pull apart, liquid contents as particles, the carton lid on a fold hinge; there is no fracture in MuJoCo 4.0.1
and emulated breaking is not allowed). Today the carton is a closed rigid body with the eggs inside and
there is no egg object, so no egg event fires. The rubric reads: the carton's and the bowl's frames and dims, the shell
pieces (every logged object named egg_*: egg_a, egg_b and any fragments; their frames coincide until the split), the
lid angle extra/carton_lid_q (rad, 0 = closed), the contents (log particles) and contacts.

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand takes and taps the egg; either or both pull the shell apart.
  2. "Open the carton" = the lid at >= 60 deg with a hand on the carton (the tray or the lid); "close the carton" = the lid back at <= 10 deg,
     released 0.5 s, a hand on it in the second before; it may be closed any time after the egg is out.
  3. "Tap it on the rim of the bowl" = a shell-bowl contact at the rim (within 15 mm of its top, r 50-85 mm) reached at
     >= 0.15 m/s, the egg in a hand.
  4. "Pull the shell apart over the bowl" = after the tap, the halves move >= 3 cm apart (beyond their start offset)
     with a hand on the shell, the split point over the bowl's opening, above its rim and <= 25 cm over it.
  5. "Egg contents in the bowl" = >= 80 % of the content particles inside the bowl (never counting particles inside a
     shell half: recurring hole 22); "no shell pieces" = no shell piece inside the bowl at the end.
  6. "Set the shell halves aside" = each of the two halves at rest outside the bowl, no hand 0.5 s, a hand on it in the
     second before (small fragments that fall outside the bowl by themselves need no hand; any shell
     piece inside the bowl fails "no shell pieces"). "Original position" = each wrist's t = 0 pose.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180              # chosen (unit conversion)
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote)
REST_S = 0.5                 # chosen: released / resting = no hand for 0.5 s
CARRY_S = 1.0                # chosen: a hand on the object within 1 s before it came to rest (recurring hole 7)
LID_OPEN = 60 * DEG          # chosen: open enough to take an egg out of a cell
LID_SHUT = 10 * DEG          # chosen: closed (the lid down on the tray)
RIM_Z = 0.015                # chosen: a rim contact lies within 15 mm of the bowl's top
RIM_IN, RIM_OUT = 0.050, 0.085         # RIM_OUT derived: the built bowl's rim top spans r 77.1 mm
                                       # (inner top corner, the highest point, z = bowl height) to 79.5 mm (outer corner),
                                       # 81.2 mm at the 16-gon's outer vertices; + 4 mm for the contact point's spread
                                       # (MuJoCo puts it mid-penetration). Was 0.075, inside the rim top: a tap on the
                                       # rim top could not count. RIM_IN chosen (the inner face below the top)
TAP_V = 0.15                 # chosen: a tap reaches the rim at >= 0.15 m/s (a press does not)
TAP_LOOK_S = 0.1             # chosen: the approach speed is measured over the 0.1 s before the contact
SPLIT_D = 0.03               # chosen: the halves >= 3 cm apart beyond their start offset = pulled apart
SPLIT_Z = 0.25               # chosen: the split point at most 25 cm above the rim counts as "over the bowl"
BOWL_R_IN = 0.060            # derived: catalog bowl wall boxes at r 0.0615, half thickness 0.0015
IN_BOWL = 0.80               # chosen: "contents in the bowl" = >= 80 % of the particles (some white stays in the shell)
X5_ZERO = 0.30               # chosen: 0 points at 30 % in the bowl
SPEED_FULL, SPEED_ZERO = 0.8, 1.5      # chosen: tap speed full credit <= 0.8 m/s, 0 at 1.5 m/s (a smash); no sourced
                                       # tap speed was found (estimate: a wrist flick of a few dm/s)
SPLITH_FULL, SPLITH_ZERO = 0.10, 0.25  # chosen: the split point <= 10 cm above the rim full, 0 at 25 cm (splashing)
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)      # derived full band 4.5-6.2 (grip-load v2, AUTHORING 7.4; 57 g is above the
                                       # ~25 g light-object limit) / chosen 0-points
EGG_MASS = 0.057             # derived: catalog egg_large (USDA large egg 57 g)
BOWL_FULL, BOWL_ZERO = 0.01, 0.05      # chosen: bowl displacement with no hand on it, full <= 1 cm, 0 at 5 cm
TIME_FULL, TIME_ZERO = 45.0, 90.0      # estimate / chosen: ~4 s carton + 3 s take + 3 s tap + 4 s split and pour +
                                       # 4 s aside + 4 s close + 3 s return ~ 25-30 s; no timed data
OBJ_TOUCH_N = 0.01           # as drink_water: object-object / object-furniture contacts
G = 9.81                     # derived (standard gravity)


class Scene:
    def __init__(self, ctx):
        objs = ctx.C["objects"]
        self.carton = next(k for k, v in objs.items() if v.get("catalog") == "egg_carton" or k == "carton")
        # "a hand on the carton" = any part of it. The builder logs the lid as its own entity
        # (constants parts: [carton_lid]); the tray entity alone missed a hand on the lid.
        ents = set(ctx.log.meta.get("entity_names") or [])
        self.carton_all = [self.carton] + [p for p in objs[self.carton].get("parts") or [] if p in ents]
        self.bowl = next(k for k, v in objs.items() if v.get("catalog") == "bowl")
        self.bowl_h = float(objs[self.bowl]["dims"]["height"])
        names = list(ctx.log.meta.get("object_names") or [])
        self.shells = [n for n in names if n.startswith("egg_")]
        self.halves = [n for n in ("egg_a", "egg_b") if n in self.shells]
        self.has_egg = len(self.halves) == 2
        self.z_T = float(ctx.C["table"]["z_top"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx))


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def hand_on(ctx, ents) -> np.ndarray:
    ents = [ents] if isinstance(ents, str) else list(ents)
    return ctx.memo(("hand_on", tuple(ents)), lambda: K.touching(ctx, hands(ctx), ents))


def lid_q(ctx) -> np.ndarray | None:
    v = ctx.log.arrays.get("extra/carton_lid_q")
    return None if v is None else np.asarray(v, np.float64).reshape(-1)


def to_bowl(ctx, P) -> np.ndarray:
    """World points (T, n, 3) into the bowl's frame."""
    pb, qb = K.obj_pose(ctx, sc(ctx).bowl)
    T, n = P.shape[:2]
    return S.qinvrot(np.repeat(qb, n, axis=0), (P - pb[:, None, :]).reshape(-1, 3)).reshape(T, n, 3)


def in_bowl_pts(ctx, P, margin=0.005) -> np.ndarray:
    L = to_bowl(ctx, P)
    r = np.linalg.norm(L[..., :2], axis=-1)
    return (r <= BOWL_R_IN) & (L[..., 2] >= 0.0) & (L[..., 2] <= sc(ctx).bowl_h + margin)


def shell_pos(ctx) -> np.ndarray:
    """(T, 2, 3) the two halves' frames (fragments egg_f* no longer move the egg's position)."""
    s = sc(ctx)
    return ctx.memo("shell_pos", lambda: np.stack([K.obj_pose(ctx, n)[0] for n in s.halves], 1))


def pieces_pos(ctx) -> np.ndarray:
    """(T, n, 3) every shell piece's frame: the halves and any fragments egg_f* ("no shell pieces in the bowl")."""
    s = sc(ctx)
    return ctx.memo("pieces_pos", lambda: np.stack([K.obj_pose(ctx, n)[0] for n in s.shells], 1))


def egg_pos(ctx) -> np.ndarray:
    return shell_pos(ctx).mean(1)


def separation(ctx) -> np.ndarray:
    def build():
        a, b = K.obj_pose(ctx, "egg_a")[0], K.obj_pose(ctx, "egg_b")[0]
        d = np.linalg.norm(a - b, axis=1)
        return d - d[0]
    return ctx.memo("sep", build)


def contents_in_bowl(ctx) -> np.ndarray:
    """Per frame: the share of content particles inside the bowl and not inside a shell half (hole 22)."""
    def build():
        P = ctx.log.arrays.get("particles")
        if P is None or np.asarray(P).size == 0 or not sc(ctx).has_egg:
            return np.zeros(ctx.T)
        P = np.asarray(P, np.float64)
        inb = in_bowl_pts(ctx, P)
        for n in sc(ctx).halves:
            p, _ = K.obj_pose(ctx, n)
            inb &= np.linalg.norm(P - p[:, None, :], axis=-1) > 0.03       # within 3 cm of a half's frame = in it
        return inb.mean(axis=1)
    return ctx.memo("cib", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = sc(ctx).z_T
    pr, _ = K.link_pose(ctx, K.hand("R").palm)
    pl, _ = K.link_pose(ctx, K.hand("L").palm)
    return B.first_true((pr[:, 2] > z) | (pl[:, 2] > z))


def e2(ctx):
    q = lid_q(ctx)
    if q is None:
        return None
    m = (q >= LID_OPEN) & hand_on(ctx, sc(ctx).carton_all)
    f1 = ctx.event("E1")
    if f1 is None:
        return None
    m[:f1] = False
    return B.first_true(m)


def e3(ctx):
    s = sc(ctx)
    if not s.has_egg or ctx.event("E2") is None:
        return None
    return K.ev(lambda c: K.lifted(c, "egg_a") & hand_on(c, s.halves), hold_s=HOLD_S, after="E2")(ctx)


def taps(ctx) -> list[dict]:
    """Onsets of shell-bowl contact at the rim after E3, with the approach speed and whether a hand held the egg."""
    def build():
        s, ct = sc(ctx), ctx.ct
        f3 = ctx.event("E3")
        if f3 is None:
            return []
        idx = ct.records(s.shells, [s.bowl])
        idx = idx[ct.frame[idx] > f3] if len(idx) else idx
        if len(idx) == 0:
            return []
        pb, qb = K.obj_pose(ctx, s.bowl)
        f = ct.frame[idx]
        loc = S.qinvrot(qb[f], ct.point_[idx] - pb[f])
        r = np.linalg.norm(loc[:, :2], axis=1)
        rim = (loc[:, 2] >= s.bowl_h - RIM_Z) & (r >= RIM_IN) & (r <= RIM_OUT)
        rim_f = np.zeros(ctx.T, bool)
        rim_f[f[rim]] = True
        on = K.touching(ctx, s.shells, [s.bowl], threshold=OBJ_TOUCH_N)
        p = egg_pos(ctx)
        held = hand_on(ctx, s.halves)
        w = max(1, int(round(TAP_LOOK_S * ctx.hz)))
        out = []
        for g in np.flatnonzero(rim_f):
            if g > 0 and on[g - 1]:
                continue                                    # not an onset
            a = max(0, g - w)
            v = float(np.linalg.norm(p[g] - p[a]) * ctx.hz / max(1, g - a))
            out.append({"f": int(g), "v": v, "held": bool(held[max(0, g - w):g + 1].any())})
        return out
    return ctx.memo("taps", build)


def e4(ctx):
    for t in taps(ctx):
        if t["v"] >= TAP_V and t["held"]:
            return t["f"]
    return None


def split_frames(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        f4 = ctx.event("E4")
        m = np.zeros(ctx.T, bool)
        if f4 is None:
            return m
        mid = egg_pos(ctx)
        L = to_bowl(ctx, mid[:, None, :])[:, 0]
        over = (np.linalg.norm(L[:, :2], axis=1) <= BOWL_R_IN) & (L[:, 2] >= s.bowl_h) & \
               (L[:, 2] <= s.bowl_h + SPLIT_Z)
        m = (separation(ctx) >= SPLIT_D) & over & hand_on(ctx, s.halves)
        m[:f4 + 1] = False
        return m
    return ctx.memo("split", build)


def e5(ctx):
    return B.first_true(split_frames(ctx))


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    m = contents_in_bowl(ctx) >= IN_BOWL
    m[:f5] = False
    return B.first_true(m)


def aside_frame(ctx, n, after) -> int | None:
    s = sc(ctx)
    p, _ = K.obj_pose(ctx, n)
    out = ~in_bowl_pts(ctx, p[:, None, :], margin=0.02)[:, 0]
    m = out & ~hand_on(ctx, n) & K.still(ctx, n)
    f = B.first_held(m, ctx.hz, REST_S, after + 1)
    if f is None:
        return None
    w = int(round(CARRY_S * ctx.hz))
    if not bool(hand_on(ctx, n)[max(0, f - w):f + 1].any()):
        return None
    # it must stay out of the bowl and not be picked up again to the end
    return f if bool(out[f:].all()) else None


def e7(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    fs = [aside_frame(ctx, n, f5) for n in sc(ctx).halves]       # the halves, not every fragment
    return None if any(f is None for f in fs) else max(fs)


def e8(ctx):
    q = lid_q(ctx)
    f3 = ctx.event("E3")
    if q is None or f3 is None:
        return None
    s = sc(ctx)
    m = (q <= LID_SHUT) & ~hand_on(ctx, s.carton_all)
    f = B.first_held(m, ctx.hz, REST_S, f3 + 1)
    if f is None:
        return None
    w = int(round(CARRY_S * ctx.hz))
    return f if bool(hand_on(ctx, s.carton_all)[max(0, f - w):f + 1].any()) else None


def e9(ctx):
    fs = [ctx.event(e) for e in ("E6", "E7", "E8")]
    if any(f is None for f in fs):
        return None
    s = sc(ctx)
    m = K.home_mask(ctx, "R") & K.home_mask(ctx, "L") & ~K.touching(ctx, hands(ctx), s.carton_all + [s.bowl] + s.shells)
    return B.first_held(m, ctx.hz, HOLD_S, max(fs) + 1)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the table top"),
    Event("E2", "Carton opened", e2, "after E1: the lid at >= 60 deg, a hand on the carton"),
    Event("E3", "Egg taken", e3, "after E2: the egg lifted >= 3 cm, a hand on it, 0.2 s"),
    Event("E4", "Tapped on the rim", e4, "after E3: a shell-bowl contact at the rim reached at >= 0.15 m/s, the egg in "
          "a hand"),
    Event("E5", "Shell pulled apart over the bowl", e5, "after E4: the halves >= 3 cm apart beyond their start offset, a "
          "hand on the shell, the split point over the bowl's opening, <= 25 cm above the rim"),
    Event("E6", "Contents in the bowl", e6, "after E5: >= 80 % of the content particles in the bowl (not in a half)"),
    Event("E7", "Shell set aside", e7, "after E5: each shell half at rest outside the bowl, no hand 0.5 s, a hand on "
          "it in the second before, and it stays out (fragments: X6 only)"),
    Event("E8", "Carton closed", e8, "after E3: the lid at <= 10 deg, no hand on the carton 0.5 s; a hand on it in the "
          "second before"),
    Event("E9", "Hands home", e9, "after E6, E7 and E8: both wrists home, hands off, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate(eid, what):
    return K.gate_event(eid, what)


def egg_side(ctx) -> str:
    s = sc(ctx)
    if not s.has_egg:
        return "R"
    r = K.touching(ctx, K.hand("R").links, s.halves).sum()
    l = K.touching(ctx, K.hand("L").links, s.halves).sum()
    return "R" if r >= l else "L"


def check_m4(ctx):
    side = egg_side(ctx)
    r = K.check_path_ratio(side, "E3")(ctx)
    return ItemResult(r.score, r.evidence, f"({'right' if side == 'R' else 'left'} hand, the egg) {r.note}")


def check_m5(ctx):
    s = sc(ctx)
    return K.check_plausibility(objects=tuple([s.carton, s.bowl] + s.shells),
                                reach=(egg_side(ctx), ("onset", "E3"), "E3"))(ctx)


def _tap(ctx) -> dict | None:
    f4 = ctx.event("E4")
    return next((t for t in taps(ctx) if t["f"] == f4), None)


def check_c1(ctx):
    t = _tap(ctx)
    v = t["v"] if t else 0.0
    return ItemResult(B.ramp(v, SPEED_FULL, SPEED_ZERO), {"tap_speed_m_s": v},
                      f"The egg reached the rim at {v:.2f} m/s (full credit <= {SPEED_FULL:g} m/s, 0 at "
                      f"{SPEED_ZERO:g} m/s: a smash).")


def check_c2(ctx):
    s = sc(ctx)
    f5 = ctx.event("E5")
    L = to_bowl(ctx, egg_pos(ctx)[:, None, :])[f5, 0]
    h = float(L[2] - s.bowl_h)
    return ItemResult(B.ramp(h, SPLITH_FULL, SPLITH_ZERO), {"split_height_m": h},
                      f"The shell was pulled apart {h * 100:.0f} cm above the rim (full credit <= "
                      f"{SPLITH_FULL * 100:.0f} cm, 0 at {SPLITH_ZERO * 100:.0f} cm).")


def check_c3(ctx):
    """Grip / load on the whole egg while a hand alone holds it up, before the tap (K.grip_load's definition on the
    shell pieces together, mass = the whole egg)."""
    s = sc(ctx)
    f3, f4 = ctx.event("E3"), ctx.event("E4")
    side = egg_side(ctx)
    p = egg_pos(ctx)
    sel = np.zeros(ctx.T, bool)
    sel[f3:f4] = True
    other = K.touching(ctx, s.shells, [s.bowl, "table"] + s.carton_all + K.hand(K.other(side)).links,
                       threshold=OBJ_TOUCH_N)
    sel &= K.touching(ctx, K.hand(side).links, s.shells) & ~other & K.lifted(ctx, "egg_a")
    if not sel.any():
        return ItemResult(0.0, {}, "The hand never held the egg up alone: grip / load not measured.")
    acc = np.gradient(np.gradient(p, axis=0), axis=0) * ctx.hz ** 2
    load = EGG_MASS * np.linalg.norm(acc - np.array([0.0, 0.0, -G]), axis=-1)
    F = K.force(ctx, K.hand(side).links, s.shells)
    r = float(np.median(F[sel] / np.maximum(load[sel], 1e-6)))
    return ItemResult(K.band(r, *GRIP_BAND), {"ratio": r, "n_frames": int(sel.sum())},
                      f"Grip / load on the egg {r:.1f} (median over {int(sel.sum())} held frames; full credit "
                      f"{GRIP_BAND[1]:g}-{GRIP_BAND[2]:g}, 0 below {GRIP_BAND[0]:g} or above {GRIP_BAND[3]:g}).")


def check_c5(ctx):
    """The bowl is not knocked: its displacement on frames with no hand on it (recurring hole 10), from E3 on."""
    s = sc(ctx)
    f3 = ctx.event("E3")
    p, _ = K.obj_pose(ctx, s.bowl)
    free = ~hand_on(ctx, s.bowl)
    dp = np.linalg.norm(np.diff(p, axis=0), axis=1)
    m = free[1:] & free[:-1]
    m[:f3] = False
    d = float(dp[m].sum())
    return ItemResult(B.ramp(d, BOWL_FULL, BOWL_ZERO), {"bowl_slid_m": d},
                      f"The bowl moved {d * 100:.1f} cm with no hand on it (full credit <= {BOWL_FULL * 100:.0f} cm, 0 "
                      f"at {BOWL_ZERO * 100:.0f} cm).")


def check_x5(ctx):
    v = float(contents_in_bowl(ctx)[-1])
    return ItemResult(B.ramp(-v, -IN_BOWL, -X5_ZERO), {"in_bowl_frac": v},
                      f"{v:.0%} of the egg's contents are in the bowl at the end (full credit >= {IN_BOWL:.0%}, 0 at "
                      f"{X5_ZERO:.0%}).")


def check_x6(ctx):
    s = sc(ctx)
    n_in = int(in_bowl_pts(ctx, pieces_pos(ctx))[-1].sum())
    return ItemResult(1.0 if n_in == 0 else 0.0, {"shell_pieces_in_bowl": n_in},
                      f"{n_in} shell piece(s) in the bowl at the end.")


def check_x8(ctx):
    q = lid_q(ctx)
    shut = bool(q is not None and q[-1] <= LID_SHUT)
    return ItemResult(1.0 if shut else 0.0, {"lid_closed_at_end": shut},
                      f"The carton was closed at {ctx.fmt_t(ctx.event('E8'))} and is "
                      f"{'still closed' if shut else 'open'} at the end.")


def _allowed(ctx):
    s = sc(ctx)
    a = dict(K.ALLOWED_SEATED)
    a["R_hand"] = a["L_hand"] = s.carton_all + [s.bowl, "table:top"] + s.shells
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<=", "E6"),
         ("E5", "<", "E7"), ("E3", "<", "E8"), ("E6", "<", "E9"), ("E7", "<", "E9"), ("E8", "<", "E9")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band("E1", "E9", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Wrist", "The hand reaches for the egg", 3, check_m4),
    Item("M5", "motion", "Body", "Physically plausible human motion", 6, check_m5, multiplier="progress"),
    Item("M6", "motion", "R hand", "The right hand returns to the lap", 3, K.check_home("R"),
         gate=gate("E6", "contents in the bowl"), gate_label="E6"),
    Item("M7", "motion", "L hand", "The left hand returns to the lap", 3, K.check_home("L"),
         gate=gate("E6", "contents in the bowl"), gate_label="E6"),
    # ---- Contact (30)
    Item("C1", "contact", "Egg", "A tap, not a smash", 5, check_c1, gate=gate("E4", "tapped on the rim"),
         gate_label="E4"),
    Item("C2", "contact", "Egg", "The shell is opened close over the bowl", 6, check_c2,
         gate=gate("E5", "shell pulled apart over the bowl"), gate_label="E5"),
    Item("C3", "contact", "Egg hand", "Grip on the egg in the human range", 7, check_c3,
         gate=gate("E4", "tapped on the rim"), gate_label="E4"),
    Item("C4", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C5", "contact", "Bowl", "The bowl is not knocked", 7, check_c5, gate=gate("E4", "tapped on the rim"),
         gate_label="E4"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Carton", "The carton is opened", 4,
         K.check_event("E2", "The carton was opened at {t}.", "The carton was never opened.")),
    Item("X2", "manipulation", "Egg", "An egg is taken out", 4,
         K.check_event("E3", "The egg was taken at {t}.", "No egg was taken.")),
    Item("X3", "manipulation", "Egg", "The egg is tapped on the bowl's rim", 6,
         K.check_event("E4", "The egg was tapped on the rim at {t}.", "The egg was never tapped on the rim.")),
    Item("X4", "manipulation", "Egg", "The shell is pulled apart over the bowl", 8,
         K.check_event("E5", "The shell came apart over the bowl at {t}.", "The shell was not pulled apart over the "
                       "bowl.")),
    Item("X5", "manipulation", "Contents", "The contents are in the bowl (success criterion, part 1)", 10, check_x5,
         gate=gate("E5", "shell pulled apart over the bowl"), gate_label="E5"),
    Item("X6", "manipulation", "Shell", "No shell in the bowl (success criterion, part 2)", 5, check_x6,
         gate=gate("E6", "contents in the bowl"), gate_label="E6"),
    Item("X7", "manipulation", "Shell", "The shell halves are set aside", 4,
         K.check_event("E7", "The shell was set aside at {t}.", "The shell halves were not set aside.")),
    Item("X8", "manipulation", "Carton", "The carton is closed (success criterion, part 3)", 4, check_x8,
         gate=gate("E8", "carton closed"), gate_label="E8"),
]


def build_rubric() -> Rubric:
    return Rubric(task="crack_egg", title="Crack an egg into a bowl", items=list(ITEMS), events=list(EVENTS))
