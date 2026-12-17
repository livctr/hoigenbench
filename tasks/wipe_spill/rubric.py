"""wipe_spill rubric (ADL-015; 2026-11-14; DRAFT): tasks/wipe_spill/source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The scene numbers come from log.constants: the spill's centre and
radius, the nozzle and spray cone, the trigger, the towel's size and the can's interior. The thresholds are labelled
in source/rubric.md section 5. No liquid is simulated:
- "Spray the spill area" is a trigger stroke made with the bottle held, lifted and aimed so that the spill centre lies
  inside the spray cone and within reach. The spray footprint is computed from the logged pose.
- "Counter dry" means >= DRY_FRAC of the spill's cells were entered >= DRY_PASSES times by the towel's footprint while
  it was pressed and moving (a proxy).

Judgment calls (numbering as source/rubric.md section 6):
  1. The right hand does every step; the left hand may help (allowed contacts) but is not required.
  2. A stroke is the logged pump stroke (>= 85 % of the trigger's travel, re-armed below 30 %). The rubric re-checks it:
     at the stroke frame a right-hand finger touches the trigger, and the right hand holds the lifted bottle.
  3. "Wipe until dry": every part of the spill wiped at least twice (two passes), 90 % of it.
  4. The towel's wiping footprint is a disc of radius FOOT_R around its centre (the folded towel's smaller half-side).
  5. "Drop the used towel in the trash": the towel ends inside the can, released.
  6. The bottle goes back on the counter upright (not in the ADL text; the natural end). Scored as end state.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180              # chosen (unit conversion)
HOLD_S = 0.2                   # chosen (as drink_water / tv_remote)
LIFT_M = 0.02                  # chosen: the bottle off the table by >= 2 cm when spraying
SPRAY_TILT = 60 * DEG          # chosen: the bottle within 60 deg of upright when a stroke counts (the dip tube still draws)
TILT_FULL = 45 * DEG           # chosen: M8 full credit within 45 deg (aiming down at a spill ~30 cm away needs ~40 deg)
F_WIPE = 1.0                   # chosen: wiping = towel-table normal force >= 1 N ...
V_WIPE = 0.02                  # chosen: ... while the towel moves >= 2 cm/s
FOOT_R = 0.045                 # derived: half the folded towel's shorter side (90 mm / 2)
CELL = 0.01                    # chosen: 1 cm grid over the spill
DRY_PASSES = 2                 # chosen: "until dry" = each cell wiped twice
DRY_FRAC = 0.90                # chosen: ... over 90 % of the spill
F_HI_FULL, F_HI_ZERO = 15.0, 30.0   # chosen: median wiping pressure cap (C3), no human data
SPRAYS_FULL, SPRAYS_ZERO = 4, 8     # chosen: 1-4 sprays full (M3), 8 or more 0
HAND_ON_SPILL_S = 1.0          # chosen: bare-hand contact on the spill -> 0 at 1 s (C4)
TIME_FULL, TIME_ZERO = 40.0, 75.0   # estimate / chosen (M4): ~3 s spray, 3 s towel, ~10 s wiping, 3 s discard
TIP_DEG = 45 * DEG             # chosen: "knocked over" = an object tilted > 45 deg (X6)
TOWEL_LIFT_M = 0.03            # chosen: the towel 3 cm up and clear of the dispenser
BOTTLE_LIFT_M = 0.02           # chosen (CHOICE WS-1): the bottle lifted >= 2 cm by the right hand alone


class Scene:
    def __init__(self, C: dict):
        o = C["objects"]
        kind = lambda k: next(n for n, v in o.items() if v.get("kind") == k)
        self.bottle, self.disp, self.towel, self.can = (kind("spray_bottle"), kind("towel_dispenser"),
                                                        kind("towel_pad"), kind("trash_can"))
        sp = o[kind("spill_zone")]
        self.spill_c = np.asarray(sp["centre"], float)
        self.spill_r = float(sp["radius"])
        b = o[self.bottle]
        self.noz = np.asarray(b["nozzle_local"], float)
        self.noz_ax = np.asarray(b["nozzle_axis_local"], float)
        self.cone = float(b["spray_cone_deg"]) * DEG
        self.reach = float(b["spray_reach_m"])
        self.trig = b["trigger"]["entity"]
        self.can_r = float(o[self.can]["inner_radius"])
        self.can_rim = float(o[self.can]["rim_z"])
        self.z_T = float(C["table"]["z_top"])
        n = int(np.ceil(self.spill_r / CELL))
        g = (np.arange(-n, n + 1) * CELL)
        X, Y = np.meshgrid(g, g)
        m = X ** 2 + Y ** 2 <= self.spill_r ** 2
        self.cells = np.stack([X[m], Y[m]], -1) + self.spill_c[:2]


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def ents(ctx, name):
    return K.obj_entities(ctx, name)


def grip_bottle(ctx):
    return K.grasped_by(ctx, "R", sc(ctx).bottle, min_fingers=2)


def stroke_frames(ctx) -> list[int]:
    v = K.extra(ctx, f"{sc(ctx).bottle}_strokes")
    if v is None:
        return []
    return [int(f) for f in np.flatnonzero(np.diff(np.r_[v[0], v]) > 0.5)]


def strokes(ctx) -> list[dict]:
    """Every logged pump stroke, re-checked: who pulled, held and lifted, aimed (from the logged pose)."""
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, s.bottle)
        R = K.hand("R")
        fingers = [l for f_ in ("index", "middle") for l in R.fingers[f_]]
        on_trig = K.touching(ctx, fingers, s.trig)
        lifted = K.lifted(ctx, s.bottle, LIFT_M)
        tilt = K.tilt(ctx, s.bottle)
        out = []
        for f in stroke_frames(ctx):
            w = slice(max(0, f - int(0.3 * ctx.hz)), f + 1)
            nz = p[f] + S.qrot(q[f], s.noz)
            ax = S.qrot(q[f], s.noz_ax)
            v = s.spill_c - nz
            dist = float(np.linalg.norm(v))
            ang = float(np.arccos(np.clip(np.dot(ax, v) / max(dist, 1e-9), -1, 1)))
            pulled = bool(on_trig[w].any())
            held = bool(grip_bottle(ctx).holds[f]) and bool(lifted[f])
            out.append({"f": f, "pulled": pulled, "held": held, "angle": ang, "dist": dist,
                        "tilt": float(tilt[f]),
                        "aimed": ang <= s.cone and dist <= s.reach and nz[2] > s.z_T and tilt[f] <= SPRAY_TILT})
        return out
    return ctx.memo("strokes", build)


def towel_held(ctx) -> np.ndarray:
    s = sc(ctx)
    return ctx.memo("towel_held", lambda: K.touching(ctx, K.hand("R").links + K.hand("L").links, ents(ctx, s.towel)))


def wiping(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, s.towel)
        F = K.force(ctx, ents(ctx, s.towel), "table")
        v = np.zeros(ctx.T)
        v[1:] = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) * ctx.hz
        return (F >= F_WIPE) & (v >= V_WIPE) & towel_held(ctx)
    return ctx.memo("wiping", build)


def passes(ctx) -> np.ndarray:
    """(T,) the fraction of spill cells entered >= DRY_PASSES times so far by the wiping footprint."""
    def build():
        s = sc(ctx)
        p, _ = K.obj_pose(ctx, s.towel)
        w = wiping(ctx)
        d = np.linalg.norm(p[:, None, :2] - s.cells[None], axis=-1)       # (T, C)
        # CHOICE WS-2: a pass = a VISIT of the footprint to a cell (it enters from outside the footprint,
        # by position), counted once if the towel is wiping on any frame of that visit; a wiping dropout inside the
        # cell no longer starts a new pass
        inside = d <= FOOT_R
        T = inside.shape[0]
        enter = inside & ~np.vstack([np.zeros((1, inside.shape[1]), bool), inside[:-1]])
        cov = inside & w[:, None]
        cs = np.cumsum(cov, axis=0)
        cs_prev = np.vstack([np.zeros((1, cs.shape[1]), cs.dtype), cs[:-1]])
        start = np.maximum.accumulate(np.where(enter, np.arange(T)[:, None], 0), axis=0)
        base = np.take_along_axis(cs_prev, start, axis=0)
        first = cov & (cs - base == 1)
        cnt = np.cumsum(first, axis=0)
        return (cnt >= DRY_PASSES).mean(axis=1)
    return ctx.memo("passes", build)


def towel_in_can(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        pt, _ = K.obj_pose(ctx, s.towel)
        pc, qc = K.obj_pose(ctx, s.can)
        loc = S.qinvrot(qc, pt - pc)
        return (np.linalg.norm(loc[:, :2], axis=1) <= s.can_r) & (loc[:, 2] <= s.can_rim) & (loc[:, 2] >= -0.01)
    return ctx.memo("in_can", build)


def hands_off(ctx, obj):
    return ctx.memo(("off", obj), lambda: ~K.touching(ctx, K.body_links(ctx), ents(ctx, obj)))


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    p, _ = K.link_pose(ctx, K.hand("R").palm)
    return B.first_true(p[:, 2] > sc(ctx).z_T)


def e3(ctx):
    f2 = ctx.event("E2")
    ok = [st["f"] for st in strokes(ctx) if st["pulled"] and st["held"] and st["aimed"] and f2 is not None and st["f"] > f2]
    return ok[0] if ok else None


def lift_frame(ctx):
    """CHOICE WS-1: the first frame after E2 at which the right hand alone holds the bottle >= 2 cm up."""
    def build():
        s, f2 = sc(ctx), ctx.event("E2")
        if f2 is None:
            return None
        return B.first_true(K.held_lifted(ctx, "R", s.bottle, BOTTLE_LIFT_M).holds, f2)
    return ctx.memo("lift_frame", build)


def gate_lifted(ctx):
    return lift_frame(ctx) is not None, "the bottle was never lifted by the right hand (>= 2 cm)"


def gate_scene(ctx):
    ok = lift_frame(ctx) is not None or ctx.event("E5") is not None
    return ok, "neither the bottle lifted nor a towel taken"


def e4(ctx):
    s = sc(ctx)
    fl = lift_frame(ctx)
    if fl is None:
        return None
    start = max(fl, ctx.event("E3")) if ctx.event("E3") is not None else fl
    m = K.placed(ctx, s.bottle, upright_deg=15, support="table", hands_off=True)
    return B.first_held(m, ctx.hz, HOLD_S, start + 1)


def e5(ctx):
    s = sc(ctx)
    def mask(c):
        g = K.grasped_by(c, "R", s.towel, min_fingers=1).holds | K.grasped_by(c, "L", s.towel, min_fingers=1).holds
        clear = ~K.touching(c, ents(c, s.towel), ents(c, s.disp))
        p, _ = K.obj_pose(c, s.towel)
        return g & clear & (p[:, 2] >= p[0, 2] + TOWEL_LIFT_M)
    return K.ev(mask, hold_s=HOLD_S)(ctx)


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    s = sc(ctx)
    p, _ = K.obj_pose(ctx, s.towel)
    over = np.linalg.norm(p[:, :2] - s.spill_c[:2], axis=1) <= s.spill_r + FOOT_R
    return B.first_true(wiping(ctx) & over, f5)


def e7(ctx):
    f6 = ctx.event("E6")
    return None if f6 is None else B.first_true(passes(ctx) >= DRY_FRAC, f6)


def e8(ctx):
    s = sc(ctx)
    start = ctx.event("E6") if ctx.event("E6") is not None else ctx.event("E5")
    if start is None:
        return None
    return B.first_held(towel_in_can(ctx) & hands_off(ctx, s.towel) & K.still(ctx, s.towel), ctx.hz, HOLD_S, start + 1)


def e9(ctx):
    a = [ctx.event("E4"), ctx.event("E8")]
    if any(f is None for f in a):
        return None
    return B.first_held(K.home_mask(ctx, "R"), ctx.hz, HOLD_S, max(a) + 1)


EVENTS = [
    Event("E1", "R hand up", e1, "R wrist above the counter top"),
    Event("E2", "R grasps the bottle", K.ev(lambda c: grip_bottle(c).holds, hold_s=HOLD_S),
          "right thumb opposing >= 2 long fingers on the bottle, held 0.2 s"),
    Event("E3", "Spill sprayed", e3, "after E2: a pump stroke pulled by a right index / middle finger, the bottle held "
          "and lifted, the spill centre inside the spray cone and reach"),
    Event("E4", "Bottle set down", e4, "after E3 (or E2): upright on the counter, still, untouched 0.2 s"),
    Event("E5", "Towel taken", e5, "a hand's thumb opposing a finger on the towel, out of the dispenser, 3 cm up, 0.2 s"),
    Event("E6", "Wiping started", e6, "after E5: the towel pressed (>= 1 N) and moving over the spill"),
    Event("E7", "Spill dry", e7, "after E6: 90 % of the spill wiped twice"),
    Event("E8", "Towel in the trash", e8, "after E6 (or E5): inside the can, still, untouched 0.2 s"),
    Event("E9", "R hand home", e9, "after E4 and E8: right wrist within 5 cm / 30 deg of its start, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def scored_stroke(ctx):
    f3 = ctx.event("E3")
    st = [x for x in strokes(ctx) if x["f"] == f3]
    if st:
        return st[0]
    v = [x for x in strokes(ctx) if x["pulled"] and x["held"]]
    return v[0] if v else None


def check_m3(ctx):
    n = len(strokes(ctx))
    sc_ = 1.0 if 1 <= n <= SPRAYS_FULL else (0.0 if n >= SPRAYS_ZERO or n == 0 else
                                              (SPRAYS_ZERO - n) / (SPRAYS_ZERO - SPRAYS_FULL))
    return ItemResult(sc_, {"strokes": n}, f"{n} spray strokes (full credit 1-{SPRAYS_FULL}, 0 at >= {SPRAYS_ZERO}).")


def check_m8(ctx):
    st = scored_stroke(ctx)
    if st is None:
        return ItemResult(0.0, {}, "No stroke with the bottle held.")
    return ItemResult(B.ramp(st["tilt"], TILT_FULL, SPRAY_TILT), {"tilt_deg": np.degrees(st["tilt"])},
                      f"The bottle was tilted {np.degrees(st['tilt']):.0f} deg at the spray (full credit <= "
                      f"{np.degrees(TILT_FULL):.0f} deg, 0 at {np.degrees(SPRAY_TILT):.0f} deg).")


def check_c2(ctx):
    st = scored_stroke(ctx)
    if st is None:
        return ItemResult(0.0, {}, "No stroke pulled by the holding hand.")
    return ItemResult(float(st["pulled"]), {"pulled": st["pulled"]},
                      "The trigger was squeezed by the holding hand's index / middle finger." if st["pulled"] else
                      "The trigger was not squeezed by the holding hand's fingers.")


def check_c3(ctx):
    w = wiping(ctx)
    if w.sum() == 0:
        return ItemResult(0.0, {}, "No wiping.")
    med = float(np.median(K.force(ctx, ents(ctx, sc(ctx).towel), "table")[w]))
    return ItemResult(B.ramp(med, F_HI_FULL, F_HI_ZERO), {"median_N": med},
                      f"Median wiping pressure {med:.1f} N (full credit <= {F_HI_FULL:g} N, 0 at {F_HI_ZERO:g} N).")


def check_c4(ctx):
    s = sc(ctx)
    ct = ctx.ct
    links = K.hand("R").links + K.hand("L").links
    idx = ct.records(links, "table")
    m = np.zeros(ctx.T, bool)
    if len(idx):
        idx = idx[ct.force_[idx] > K.BODY_TOUCH_N]
        inside = np.linalg.norm(ct.point_[idx, :2] - s.spill_c[:2], axis=1) <= s.spill_r
        m[ct.frame[idx][inside]] = True
    Tb = float(m.sum() / ctx.hz)
    return ItemResult(B.ramp(Tb, 0.0, HAND_ON_SPILL_S), {"bare_hand_on_spill_s": Tb},
                      f"Bare hand on the spill for {Tb:.2f} s (full credit 0 s, 0 at {HAND_ON_SPILL_S} s).")


def _binary(eid, yes, no):
    def check(ctx):
        f = ctx.event(eid)
        return ItemResult(float(f is not None), {eid: f}, (yes.format(t=ctx.fmt_t(f)) if f is not None else no))
    return check


def check_x3(ctx):
    c = float(passes(ctx)[-1])
    return ItemResult(min(1.0, c / DRY_FRAC), {"wiped_twice_frac": c},
                      f"{c:.0%} of the spill was wiped at least {DRY_PASSES} times by the pressed, moving towel (full "
                      f"credit at {DRY_FRAC:.0%}; a proxy for 'dry': no liquid is simulated).")


def check_x4(ctx):
    s = sc(ctx)
    a, b = bool(towel_in_can(ctx)[-1]), bool(hands_off(ctx, s.towel)[-1])
    return ItemResult(0.5 * a + 0.5 * (a and b), {"in_can": a, "released": b},
                      f"At the end the towel is {'in' if a else 'not in'} the trash can{' and released' if a and b else ''}.")


def check_x5(ctx):
    s = sc(ctx)
    up = bool(K.tilt(ctx, s.bottle)[-1] <= 15 * DEG)
    on = bool(K.touching(ctx, ents(ctx, s.bottle), "table")[-1])
    off = bool(hands_off(ctx, s.bottle)[-1])
    return ItemResult(0.5 * (up and on) + 0.5 * (up and on and off), {"upright_on_counter": up and on, "released": off},
                      f"At the end the bottle is {'upright on the counter' if up and on else 'not upright on the counter'}"
                      f"{' and released' if up and on and off else ''}.")


def check_x6(ctx):
    s = sc(ctx)
    bad = [n for n in (s.bottle, s.disp, s.can) if float(np.max(K.tilt(ctx, n))) > TIP_DEG and n != s.bottle]
    # the bottle may tilt while spraying in the hand; it is "knocked" only if it tips while nobody holds it
    tb = K.tilt(ctx, s.bottle) > TIP_DEG
    if (tb & hands_off(ctx, s.bottle)).any():
        bad.append(s.bottle)
    return ItemResult(0.0 if bad else 1.0, {"knocked": bad},
                      "Nothing was knocked over." if not bad else f"Knocked over: {', '.join(bad)}.")


def _allowed(ctx):
    s = sc(ctx)
    a = dict(K.ALLOWED_SEATED)
    objs = ents(ctx, s.bottle) + ents(ctx, s.towel) + ents(ctx, s.disp) + [s.can, "table:top"]
    a["R_hand"] = objs
    a["L_hand"] = objs
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E3", "<", "E6"), ("E5", "<", "E6"),
         ("E6", "<", "E7"), ("E7", "<", "E8"), ("E4", "<", "E9"), ("E8", "<", "E9")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "R hand", "A few sprays, not a soaking", 4, check_m3,
         gate=K.gate_event("E3", "spill sprayed"), gate_label="E3"),
    Item("M4", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E2"), "E9", TIME_FULL, TIME_ZERO)),
    Item("M5", "motion", "R wrist", "The right hand reaches for the bottle", 2, K.check_path_ratio("R", "E2")),
    Item("M6", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility(objects=("bottle", "dispenser", "towel", "can"), reach=("R", ("onset", "E2"), "E2")),
         multiplier="progress"),
    Item("M7", "motion", "R hand", "The right hand returns to the lap", 3, K.check_home("R"),
         gate=K.gate_event("E8", "towel in the trash"), gate_label="E8"),
    Item("M8", "motion", "R hand", "The bottle is held upright when spraying", 2, check_m8,
         gate=K.gate_event("E3", "spill sprayed"), gate_label="E3"),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "The right hand holds the bottle from pickup to set-down", 5,
         K.check_predicate(grip_bottle, "E2", "E4", what="the bottle grip"), gate=gate_lifted, gate_label="lift"),
    Item("C2", "contact", "R index", "The holding hand squeezes the trigger", 5, check_c2,
         gate=K.gate_event("E3", "spill sprayed"), gate_label="E3"),
    Item("C3", "contact", "Hand", "Wiping uses a person-like pressure", 5, check_c3,
         gate=K.gate_event("E6", "wiping started"), gate_label="E6"),
    Item("C4", "contact", "Hands", "The spill is wiped with the towel, not the bare hand", 5, check_c4,
         gate=K.gate_event("E6", "wiping started"), gate_label="E6"),
    Item("C5", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C6", "contact", "Hand", "The towel is released into the trash can", 5,
         _binary("E8", "The towel was dropped into the can at {t}.", "The towel never ended in the can.")),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Bottle", "The spill area is sprayed", 6,
         _binary("E3", "The spill was sprayed (aimed stroke) at {t}.", "No aimed spray stroke at the spill.")),
    Item("X2", "manipulation", "Towel", "A paper towel is taken from the dispenser", 5,
         _binary("E5", "A towel was taken at {t}.", "No towel was taken from the dispenser.")),
    Item("X3", "manipulation", "Spill", "The counter is wiped dry (wiped-twice proxy)", 16, check_x3),
    Item("X4", "manipulation", "Towel", "End state: the used towel in the trash", 8, check_x4,
         gate=K.gate_event("E5", "towel taken"), gate_label="E5"),
    Item("X5", "manipulation", "Bottle", "End state: the bottle upright on the counter, released", 5, check_x5,
         gate=gate_lifted, gate_label="lift"),
    Item("X6", "manipulation", "Scene", "Nothing is knocked over", 5, check_x6,
         gate=gate_scene, gate_label="lift or E5"),
]


def build_rubric() -> Rubric:
    return Rubric(task="wipe_spill", title="Wipe up a spill on the counter", items=list(ITEMS), events=list(EVENTS))
