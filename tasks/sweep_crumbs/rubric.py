"""sweep_crumbs rubric (ADL-062): tasks/sweep_crumbs/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K). The crumbs are the shared frictional debris particles (log["particles"], entity "crumbs").

100 = Motion 25 + Contact 30 + Manipulation 45. Judgment calls (numbering = source/rubric.md section 6 = text.md
"Ambiguities and readings"):
- A crumb is "on the table" when it rests on the table top (within 2 cm above it, inside the top's outline) and not
  inside the dustpan; "in the pan" / "in the trash" = inside their interior boxes.
- "Sweep the crumbs into the pan": crumbs enter the HELD pan with the brush (or a hand) on the crumbs in the 0.5 s
  before; brushing them with the brush is the manner item C1 (hole 5). "Empty the dustpan into the trash": a crumb
  enters the trash having been in the pan in the second before, the pan held (hole 7).
- Either hand may hold the pan or the brush (AUTHORING 14.1).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
BRUSH, PAN, CRUMBS, TRASH = "brush", "pan", "crumbs", "trash"
SIDES = ("R", "L")

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp or a release held >= 0.2 s
LIFT_M = 0.02                 # chosen (as wipe_spill): the brush >= 2 cm up, off the table
ON_TOP_DZ = 0.02              # chosen: a crumb within 2 cm above the table top (inside its outline) rests on it
PAN_MARGIN = 0.005            # chosen: the pan's interior box grown by 5 mm (a crumb on the lip counts in)
SWEPT_BY_S = 0.5              # chosen: the brush (or a hand) on the crumbs within 0.5 s before a crumb enters the pan
CRUMB_TOUCH_N = 1e-3          # chosen: any recorded contact (the logger's floor, sim/contacts.py MIN_RECORD_FORCE): a
                              # 0.25 g crumb pushed along the table loads the brush with ~1-3 mN (mu m g = 1.2 mN)
EMPTIED_BY_S = 1.0            # chosen: a crumb entering the trash was in the pan within 1 s before (it fell from it)
LIP_DZ_LO, LIP_DZ_HI = -0.03, 0.01    # chosen (C6): the pan's lip from 3 cm below to 1 cm above the table top
TIME_FULL, TIME_ZERO = 40.0, 75.0     # estimate: a person ~20-25 s (no timed source; rubric.md M3) / chosen
CARRY_TILT_FULL, CARRY_TILT_ZERO = 20.0, 45.0   # chosen (as liquid_medicine): the pan carried level
TIP_FULL, TIP_ZERO = 45.0, 20.0                 # chosen: the pan tipped >= 45 deg to empty it (M8), 0 below 20
BRUSH_N_FULL, BRUSH_N_ZERO = 10.0, 25.0         # chosen: median brush-table force while sweeping (C4), no data
SPILL_FULL, SPILL_ZERO = 0.0, 0.20              # chosen: share of crumbs ending on the floor / chair / elsewhere (X6)
STILL_TOOL_DEG = 45.0         # chosen: a tool put down lies within 45 deg of its rest attitude (not balanced on end)

ALLOWED = {**K.ALLOWED_SEATED, "hands": [BRUSH, PAN, CRUMBS, "table:top", TRASH],
           "R_arm": ["table:top", TRASH], "L_arm": ["table:top", TRASH]}


# ---- scene ------------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        o = C["objects"]
        pan = o[PAN]
        self.pan_lo = np.asarray(pan["interior"]["lo"], float) - PAN_MARGIN
        self.pan_hi = np.asarray(pan["interior"]["hi"], float) + PAN_MARGIN
        self.lip = np.asarray(pan["lip_local"], float)
        tr = C[TRASH]["interior_world"]
        self.tr_lo, self.tr_hi = np.asarray(tr["lo"], float), np.asarray(tr["hi"], float)
        t = C["table"]
        self.z_top = float(t["z_top"])
        poly = np.asarray(t.get("polygon") or [[-0.6, 0.0], [0.6, 0.0], [0.6, 0.8], [-0.6, 0.8]], float)
        self.t_lo, self.t_hi = poly.min(axis=0), poly.max(axis=0)


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hands(sides=SIDES):
    return [l for s in sides for l in K.hand(s).links]


def P(ctx):
    return ctx.memo("P", lambda: np.asarray(ctx.log.arrays["particles"], np.float64))


def held(ctx, obj):
    return ctx.memo(("held", obj), lambda: K.grasped_by(ctx, "R", obj).holds | K.grasped_by(ctx, "L", obj).holds)


def body_on(ctx, obj):
    return ctx.memo(("body_on", obj), lambda: K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, obj)))


def recent(mask, n):
    c = np.concatenate([[0], np.cumsum(mask)])
    idx = np.arange(len(mask))
    return (c[idx + 1] - c[np.maximum(0, idx - n)]) > 0


def in_pan(ctx):
    """(T, N) crumb inside the pan's interior box (pan frame)."""
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, PAN)
        X = P(ctx)
        loc = S.qinvrot(np.repeat(q[:, None], X.shape[1], 1), X - p[:, None])
        return np.all((loc >= s.pan_lo) & (loc <= s.pan_hi), axis=-1)
    return ctx.memo("in_pan", build)


def in_trash(ctx):
    """(T, N) crumb inside the trash bin's interior and NOT still in the pan (CHOICE SW-1, AUTHORING 14 hole 22: a
    pan lowered into the bin would otherwise count its crumbs as in the trash)."""
    s = sc(ctx)
    return ctx.memo("in_trash", lambda: np.all((P(ctx) >= s.tr_lo) & (P(ctx) <= s.tr_hi), axis=-1) & ~in_pan(ctx))


def on_table(ctx):
    def build():
        s = sc(ctx)
        X = P(ctx)
        xy = np.all((X[..., :2] >= s.t_lo) & (X[..., :2] <= s.t_hi), axis=-1)
        return xy & (X[..., 2] >= s.z_top - 0.002) & (X[..., 2] <= s.z_top + ON_TOP_DZ) & ~in_pan(ctx)
    return ctx.memo("on_table", build)


def entries(mask):
    """(T, N) -> frames where each crumb enters (False -> True)."""
    return mask & ~np.vstack([np.zeros((1, mask.shape[1]), bool), mask[:-1]])


def sweepers(ctx):
    """(T,) the brush (held) or a hand touched the crumbs in the last SWEPT_BY_S."""
    def build():
        n = B.n_frames(SWEPT_BY_S, ctx.hz)
        br = K.touching(ctx, [BRUSH], [CRUMBS], threshold=CRUMB_TOUCH_N) & held(ctx, BRUSH)
        hd = K.touching(ctx, hands(), [CRUMBS], threshold=CRUMB_TOUCH_N)
        return recent(br, n), recent(hd, n)
    return ctx.memo("sweepers", build)


def pan_entries(ctx):
    """[(frame, crumb, by_brush)] crumbs entering the held pan swept by the brush or a hand."""
    def build():
        en = entries(in_pan(ctx))
        br, hd = sweepers(ctx)
        ph = held(ctx, PAN)
        out = []
        for f, k in zip(*np.nonzero(en)):
            if ph[f] and (br[f] or hd[f]):
                out.append((int(f), int(k), bool(br[f])))
        return out
    return ctx.memo("pan_entries", build)


def trash_entries(ctx):
    def build():
        en = entries(in_trash(ctx))
        ip = in_pan(ctx)
        n = B.n_frames(EMPTIED_BY_S, ctx.hz)
        ph = recent(held(ctx, PAN), n)
        out = []
        for f, k in zip(*np.nonzero(en)):
            if ph[f] and ip[max(0, f - n):f + 1, k].any():
                out.append((int(f), int(k)))
        return out
    return ctx.memo("trash_entries", build)


def trashed(ctx):
    """Crumbs inside the trash at the end that came in from the pan."""
    end = in_trash(ctx)[-1]
    return sorted({k for _, k in trash_entries(ctx) if end[k]})


# ---- events -----------------------------------------------------------------------------------------------------------
def e1(ctx):
    return K.ev(lambda c: held(c, BRUSH) & K.lifted(c, BRUSH, LIFT_M), hold_s=HOLD_S)(ctx)


def e2(ctx):
    return K.ev(lambda c: held(c, PAN), hold_s=HOLD_S)(ctx)


def e3(ctx):
    fs = [f for f, _, _ in pan_entries(ctx)]
    return min(fs) if fs else None


def e4(ctx):
    f3 = ctx.event("E3")
    return None if f3 is None else B.first_true(~on_table(ctx).any(axis=1), f3)


def e5(ctx):
    f3 = ctx.event("E3")
    fs = [f for f, _ in trash_entries(ctx) if f3 is not None and f > f3]
    return min(fs) if fs else None


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    return B.first_true(~in_pan(ctx).any(axis=1), f5 + 1)


def tool_down(ctx, obj):
    s = sc(ctx)
    p, _ = K.obj_pose(ctx, obj)
    in_tr = np.all((p >= s.tr_lo) & (p <= s.tr_hi), axis=-1)
    return (K.still(ctx, obj) & ~body_on(ctx, obj) & ~in_tr & (K.tilt(ctx, obj) <= STILL_TOOL_DEG * DEG)
            & K.touching(ctx, K.obj_entities(ctx, obj), K.support_entities(ctx), threshold=K.OBJ_TOUCH_N))


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    return B.first_held(tool_down(ctx, BRUSH) & tool_down(ctx, PAN), ctx.hz, HOLD_S, f6)


def e8(ctx):
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), B.after(ctx.event("E7")))


EVENTS = [
    Event("E1", "Brush picked up", e1, "a hand's thumb opposing >= 2 fingers on the brush, >= 2 cm up, 0.2 s"),
    Event("E2", "Dustpan held", e2, "a hand's thumb opposing >= 2 fingers on the pan, 0.2 s"),
    Event("E3", "First crumb swept in", e3, "a crumb enters the held pan with the brush (held) or a hand on the crumbs in "
                                            "the 0.5 s before"),
    Event("E4", "Table clear", e4, "after E3: no crumb rests on the table top"),
    Event("E5", "First crumb in the trash", e5, "after E3: a crumb enters the trash from the pan (in it <= 1 s before, "
                                                "the pan held)"),
    Event("E6", "Pan emptied", e6, "after E5: no crumb left in the pan"),
    Event("E7", "Tools put down", e7, "after E6: brush and pan still on a support, no hand, not in the trash, 0.2 s"),
    Event("E8", "Hands home", e8, "after E7: both wrists within 5 cm and 30 deg of t = 0"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def n_crumbs(ctx):
    return P(ctx).shape[1]


def first_onset(ctx):
    f = B.first_true(K.touching(ctx, hands(), [BRUSH, PAN]))
    fs = [K.onset(ctx, sd, 0, f) for sd in SIDES] if f is not None else []
    fs = [x for x in fs if x is not None]
    return min(fs) if fs else None


def check_reach(ctx):
    best = None
    for sd in SIDES:
        f = B.first_true(K.touching(ctx, hands((sd,)), [BRUSH, PAN]))
        if f is not None and (best is None or f < best[1]):
            best = (sd, f)
    if best is None:
        return ItemResult(0.0, {}, "No hand reached the brush or the pan.")
    sd, fe = best
    fs = K.onset(ctx, sd, 0, fe)
    if fs is None or fe <= fs:
        return ItemResult(0.0, {}, "No movement onset before the first touch.")
    rho = S.straightness(K.link_pose(ctx, K.hand(sd).palm)[0][fs:fe + 1])
    return ItemResult(B.ramp(rho, K.PATH_FULL, K.PATH_ZERO), {"rho": rho, "side": sd},
                      f"The first reach: path / straight line = {rho:.2f} (full credit <= {K.PATH_FULL}, 0 at "
                      f"{K.PATH_ZERO}).")


def check_home_both(ctx):
    r = [K.check_home(sd)(ctx) for sd in SIDES]
    return ItemResult(0.5 * (r[0].score + r[1].score), {"R": r[0].evidence, "L": r[1].evidence},
                      f"{r[0].note} {r[1].note}")


def check_carry(ctx):
    """The pan carried level from its last crumb-in to the first crumb into the trash (minus the last 0.5 s: the tip)."""
    f5 = ctx.event("E5")
    pe = [f for f, _, _ in pan_entries(ctx)]
    a = max(pe) if pe else ctx.event("E3")
    b = f5 - B.n_frames(0.5, ctx.hz)
    if a is None or b <= a:
        return ItemResult(1.0, {}, "No carry window.")
    t = float(np.degrees(K.tilt(ctx, PAN)[a:b].max()))
    return ItemResult(B.ramp(t, CARRY_TILT_FULL, CARRY_TILT_ZERO), {"max_tilt_deg": t},
                      f"Carried to the trash, the pan tilted at most {t:.0f} deg (full credit <= {CARRY_TILT_FULL:.0f}, "
                      f"0 at {CARRY_TILT_ZERO:.0f}).")


def check_tip(ctx):
    f5 = ctx.event("E5")
    w = slice(f5, min(ctx.T, f5 + B.n_frames(1.0, ctx.hz)))
    t = float(np.degrees(K.tilt(ctx, PAN)[w].max()))
    return ItemResult(B.ramp(-t, -TIP_FULL, -TIP_ZERO), {"tip_deg": t},
                      f"The pan was tipped {t:.0f} deg over the trash (full credit >= {TIP_FULL:.0f}, 0 below "
                      f"{TIP_ZERO:.0f}).")


def check_brush_sweeps(ctx):
    pe = pan_entries(ctx)
    if not pe:
        return ItemResult(0.0, {}, "No crumb was swept into the pan.")
    hd = K.touching(ctx, hands(), [CRUMBS], threshold=CRUMB_TOUCH_N)
    nb = sum(1 for _, _, b in pe if b)
    frac = nb / len(pe)
    hand_s = float(hd.sum() / ctx.hz)
    s = frac * B.ramp(hand_s, 0.5, 2.0)
    return ItemResult(s, {"by_brush": nb, "entries": len(pe), "hand_on_crumbs_s": hand_s},
                      f"{nb} of {len(pe)} crumb entries into the pan came with the brush on the crumbs; a hand touched "
                      f"crumbs for {hand_s:.1f} s (full <= 0.5 s, 0 at 2 s).")


def check_brush_held(ctx):
    on = K.touching(ctx, [BRUSH], [CRUMBS], threshold=CRUMB_TOUCH_N)
    if not on.any():
        return ItemResult(0.0, {}, "The brush never touched the crumbs.")
    fr = float(held(ctx, BRUSH)[on].mean())
    return ItemResult(B.ramp(1 - fr, 0.05, 0.5), {"held_frac": fr},
                      f"The brush was held in a grasp on {fr:.0%} of its crumb contacts (full >= 95 %, 0 at 50 %).")


def check_pan_held(ctx):
    ent = entries(in_pan(ctx))
    fr_ = np.flatnonzero(ent.any(axis=1))
    if not fr_.size:
        return ItemResult(0.0, {}, "No crumb entered the pan.")
    fr = float(held(ctx, PAN)[fr_].mean())
    return ItemResult(B.ramp(1 - fr, 0.05, 0.5), {"held_frac": fr},
                      f"The pan was held on {fr:.0%} of the frames on which crumbs entered it (full >= 95 %, 0 at 50 %).")


def check_brush_force(ctx):
    on = K.touching(ctx, [BRUSH], [CRUMBS], threshold=CRUMB_TOUCH_N)
    F = K.force(ctx, [BRUSH], "table")
    sel = on & (F > K.OBJ_TOUCH_N)
    if not on.any():                     # CHOICE SW-3 (hole 20): no brush sweeping, no credit
        return ItemResult(0.0, {"median_N": 0.0}, "The brush never touched the crumbs: no sweeping force to judge.")
    if not sel.any():
        return ItemResult(1.0, {"median_N": 0.0}, "The brush swept without pressing on the table.")
    med = float(np.median(F[sel]))
    return ItemResult(B.ramp(med, BRUSH_N_FULL, BRUSH_N_ZERO), {"median_N": med},
                      f"Median brush-table force while sweeping {med:.1f} N (full credit <= {BRUSH_N_FULL:g} N, 0 at "
                      f"{BRUSH_N_ZERO:g} N).")


def check_lip(ctx):
    s = sc(ctx)
    pe = pan_entries(ctx)
    if not pe:
        return ItemResult(0.0, {}, "No crumb was swept into the pan.")
    p, q = K.obj_pose(ctx, PAN)
    fr = np.array(sorted({f for f, _, _ in pe}))
    lz = (p[fr] + S.qrot(q[fr], np.broadcast_to(s.lip, (len(fr), 3))))[:, 2] - s.z_top
    ok = float(((lz >= LIP_DZ_LO) & (lz <= LIP_DZ_HI)).mean())
    return ItemResult(ok, {"lip_ok_frac": ok},
                      f"The pan's lip was at the table top's level (3 cm below to 1 cm above) on {ok:.0%} of the entries.")


def check_off_table(ctx):
    """CHOICE SW-2: a crumb counts as cleared off the table only if it was swept into the held pan (a pan entry)
    and is not back on the table at the end; a crumb pushed off the table's edge onto the floor is not cleared (X6
    judges the spill)."""
    n = n_crumbs(ctx)
    left = int(on_table(ctx)[-1].sum())
    swept = {k for _, k, _ in pan_entries(ctx)}
    ot = on_table(ctx)[-1]
    cleared = sum(1 for k in swept if not ot[k])
    return ItemResult(cleared / n, {"left_on_table": left, "cleared_into_pan": cleared, "of": n},
                      f"{cleared} of {n} crumbs were swept off the table into the pan ({left} left on the table at the "
                      f"end; crumbs pushed to the floor do not count as cleared).")


def check_in_trash(ctx):
    n = n_crumbs(ctx)
    k = len(trashed(ctx))
    return ItemResult(k / n, {"in_trash": k, "of": n},
                      f"{k} of {n} crumbs are in the trash at the end (each emptied from the pan).")


def check_pan_empty(ctx):
    k = int(in_pan(ctx)[-1].sum())
    return ItemResult(0.0 if k else 1.0, {"left_in_pan": k},
                      "The pan is empty at the end." if not k else f"{k} crumb(s) still in the pan.")


def check_spill(ctx):
    n = n_crumbs(ctx)
    end = ~(on_table(ctx)[-1] | in_pan(ctx)[-1] | in_trash(ctx)[-1])
    sh = float(end.sum() / n)
    return ItemResult(B.ramp(sh, SPILL_FULL, SPILL_ZERO), {"spilled": int(end.sum())},
                      f"{int(end.sum())} of {n} crumbs ended elsewhere (floor, chair, lap) (0 at {SPILL_ZERO:.0%}).")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E3"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
         ("E6", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "A person-like time", 3, K.check_time_band(first_onset, "E8", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility([BRUSH, PAN], furniture=["table", "chair", TRASH]), multiplier="progress"),
    Item("M5", "motion", "Pan hand", "The pan is carried level to the trash", 3, check_carry,
         gate=K.gate_event("E5", "crumbs in the trash"), gate_label="E5"),
    Item("M6", "motion", "Both hands", "Both hands return to the lap", 3, check_home_both,
         gate=K.gate_event("E7", "tools put down"), gate_label="E7"),
    Item("M7", "motion", "First hand", "A straight first reach", 2, check_reach),
    Item("M8", "motion", "Pan hand", "The pan is tipped over the trash to empty it", 3, check_tip,
         gate=K.gate_event("E5", "crumbs in the trash"), gate_label="E5"),
    # ---- Contact (30)
    Item("C1", "contact", "Brush hand", "The crumbs are swept with the brush, not the hand", 6, check_brush_sweeps,
         gate=K.gate_event("E3", "crumbs in the pan"), gate_label="E3"),
    Item("C2", "contact", "Brush hand", "The brush is held in a grasp while sweeping", 5, check_brush_held,
         gate=K.gate_event("E3", "crumbs in the pan"), gate_label="E3"),
    Item("C3", "contact", "Pan hand", "The pan is held while the crumbs go in", 5, check_pan_held,
         gate=K.gate_event("E3", "crumbs in the pan"), gate_label="E3"),
    Item("C4", "contact", "Brush hand", "Sweeping uses a person-like force", 4, check_brush_force,
         gate=K.gate_event("E3", "crumbs in the pan"), gate_label="E3"),
    Item("C5", "contact", "All links", "Only the hands touch the tools and crumbs; nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C6", "contact", "Pan hand", "The pan's lip is held at the table top's level", 4, check_lip,
         gate=K.gate_event("E3", "crumbs in the pan"), gate_label="E3"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Brush", "The brush is picked up", 2,
         K.check_event("E1", "Picked up at {t}.", "The brush was not picked up (E1 not detected).")),
    Item("X2", "manipulation", "Pan", "The dustpan is taken in hand", 2,
         K.check_event("E2", "Held from {t}.", "The pan was never held (E2 not detected).")),
    Item("X3", "manipulation", "Table", "**No crumbs left on the table**", 12, check_off_table,
         gate=K.gate_event("E3", "crumbs in the pan"), gate_label="E3"),
    Item("X4", "manipulation", "Trash", "**The crumbs are in the trash**", 16, check_in_trash),
    Item("X5", "manipulation", "Pan", "The dustpan is emptied", 4, check_pan_empty,
         gate=K.gate_event("E5", "crumbs in the trash"), gate_label="E5"),
    Item("X6", "manipulation", "Crumbs", "No crumbs are spilled on the floor", 5, check_spill,
         gate=K.gate_event("E3", "crumbs in the pan"), gate_label="E3"),
    Item("X7", "manipulation", "Tools", "The brush and the pan are put down", 4,
         K.check_event("E7", "Put down at {t}.", "The tools were not put down (E7 not detected).")),
]


def build_rubric() -> Rubric:
    return Rubric(task="sweep_crumbs", title="Sweep crumbs off the table", items=list(ITEMS), events=list(EVENTS))
