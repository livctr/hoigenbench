"""peel_banana rubric (ADL-002; 2026-11-14): tasks/peel_banana/source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Scene numbers (the peel's flaps and laws, the flesh, the plate) come
from log.constants (hoigenbench/sim/objects/a10_banana.py, grasp_object dinner_plate). Thresholds are labelled in
source/rubric.md section 5. Mechanism kinds M2 + M3: each flap is two strips on peel-law hinges
(extra/<banana>_<k><L|U>_{x, xp, broken}); the rubric re-checks every opening from contacts (a hand on that flap while
it opens) and never trusts the flags alone.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand takes, holds and peels; the roles may switch.
  2. "Snap the stem to split the peel" = flap a (the stem's strip) yields past its onset with a hand on flap a.
  3. "A strip pulled down" = its lower hinge opened >= 90 deg, a hand on that strip's END (its upper link, where the
     stem / tab is) on >= 50 % of its opening frames (the holding hand on the lower links does not count).
  4. "Fully peeled" = all three strips down.
  5. "Intact" = the hands never press the flesh harder than a crush bound (peak of the summed hand force).
  6. "On the plate" = the flesh rests on the plate, released, carried there by a hand.
  7. "The peel beside it" = the peel released and resting on the table or plate within 12 cm of the plate's rim, not
     on the flesh.
  8. Peeling in the hand (not on the table) is manner (C3), never gating.
  9. "Original position" = each wrist's t = 0 pose.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180              # chosen (unit conversion)
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote): a state "held" >= 0.2 s
SPLIT_XP = 0.05              # chosen: flap a "split" once a hinge's damage passed 0.05 rad (past the 0.02 rad elastic
                             # travel to the onset peak: the joint has yielded)
SPLIT_WIN_S = 0.15           # chosen: the re-check window around the split
DOWN = 90 * DEG              # chosen: a strip "pulled down" = its lower hinge >= 90 deg (pulled off the flesh, past
                             # square; a hanging strip rests at 100-160 deg against the holding hand)
CLOSED = 25 * DEG            # chosen: the opening window starts at the last frame <= 25 deg (v3, 2026-12-02:
                             # was 10; a strip whose neighbours are peeled flops 11-18 deg open under its own weight, which is
                             # not "shaken open")
HAND_FRAC = 0.5              # chosen: a hand on the flap on >= 50 % of its opening frames (not shaken open)
OUT_HOLD_S = 0.2             # chosen: "out of the peel" = no flesh-peel contact for 0.2 s with a hand on the flesh
REST_S = 0.5                 # chosen: "released / resting" = no hand on it for 0.5 s
CARRY_S = 0.5                # chosen: a hand touched the flesh within 0.5 s before it came onto the plate (hole 7)
LAND_V = 0.5                 # chosen: m/s, the flesh's speed when it first touches the plate (set down, not tossed)
BESIDE_M = 0.12              # chosen: the peel (its cup, or any point where it rests on the table / plate: CHOICE 1)
                             # within the plate's radius + 12 cm of the plate's centre
PEEL_CARRY_S = 1.0           # chosen: a hand touched the peel within 1 s before it came to rest
CRUSH_FULL, CRUSH_ZERO = 8.0, 20.0     # chosen: peak summed hand force on the flesh (N, 50 ms peak hold); below the
                                       # pulp puncture hardness 15-30 N (CIRAD protocol, revues.cirad.fr Fruits
                                       # 35991: a probe, so an upper bound for a pad's press) and well above holding
                                       # the 118 g flesh (m g / mu = 2.9 N, derived, mu 0.4 estimate)
PEAK_HOLD_S = 0.05           # chosen (as earbuds / wallet): a force peak must last >= 50 ms
IN_HAND_FULL, IN_HAND_ZERO = 0.8, 0.4  # chosen: fraction of the peeling window (E3 -> E5) the banana is off the table
DROP_ZERO_S = 1.0            # chosen: the flesh touching the table / floor, 0 at 1 s
TIME_FULL, TIME_ZERO = 35.0, 60.0      # estimate / chosen (M3): ~3 s take + 2 s snap + 3 x 3 s strips + 4 s place +
                                       # 3 s peel aside + 3 s return ~ 24 s; no timed data for this ADL
OBJ_TOUCH_N = 0.01           # as drink_water CHOICE 10: object-object / object-furniture contacts


class Scene:
    def __init__(self, C: dict):
        objs = C["objects"]
        self.ban = next(k for k, v in objs.items() if v.get("kind") == "banana_peel")
        Bn = objs[self.ban]
        self.flesh = Bn["flesh"]
        self.flaps = {k: v["upper"] for k, v in Bn["flaps"].items()}        # the strip's end a hand pulls
        self.lower = {k: v["lower"] for k, v in Bn["flaps"].items()}
        self.peel_ents = [Bn["entity"]] + list(self.lower.values()) + list(self.flaps.values())
        self.plate = next(k for k, v in objs.items() if v.get("catalog") == "dinner_plate" or k == "plate")
        self.plate_r = float(objs[self.plate].get("radius", 0.129))
        self.z_T = float(C["table"]["z_top"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def ang(ctx, k: str, seg: str = "L") -> np.ndarray:
    v = K.extra(ctx, f"{sc(ctx).ban}_{k}{seg}_x")
    return np.zeros(ctx.T) if v is None else np.asarray(v, float)


def dmg(ctx, k: str, seg: str) -> np.ndarray:
    v = K.extra(ctx, f"{sc(ctx).ban}_{k}{seg}_xp")
    return np.zeros(ctx.T) if v is None else np.asarray(v, float)


def hand_on(ctx, ents) -> np.ndarray:
    return ctx.memo(("hand_on", tuple(ents)), lambda: K.touching(ctx, hands(ctx), list(ents)))


def hand_on_peel(ctx) -> np.ndarray:
    return hand_on(ctx, sc(ctx).peel_ents)


def hand_on_flesh(ctx) -> np.ndarray:
    return hand_on(ctx, [sc(ctx).flesh])


def flesh_in_peel(ctx) -> np.ndarray:
    s = sc(ctx)
    return ctx.memo("fip", lambda: K.touching(ctx, [s.flesh], s.peel_ents, threshold=OBJ_TOUCH_N))


def side_of(ctx, ents, f) -> str:
    """The hand touching ents at frame f (R first)."""
    for sd in ("R", "L"):
        if f is not None and K.touching(ctx, K.hand(sd).links, list(ents))[f]:
            return sd
    return "R"


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = sc(ctx).z_T
    pr, _ = K.link_pose(ctx, K.hand("R").palm)
    pl, _ = K.link_pose(ctx, K.hand("L").palm)
    return B.first_true((pr[:, 2] > z) | (pl[:, 2] > z))


def e2(ctx):
    s = sc(ctx)
    return K.ev(lambda c: K.lifted(c, s.ban) & hand_on_peel(c), hold_s=HOLD_S, after="E1")(ctx)


def split(ctx) -> dict:
    def build():
        s = sc(ctx)
        d = np.maximum(dmg(ctx, "a", "L"), dmg(ctx, "a", "U"))
        f = B.first_true(d >= SPLIT_XP)
        if f is None:
            return {"frame": None, "ok": False, "why": "the stem's strip never yielded"}
        w = max(1, int(round(SPLIT_WIN_S * ctx.hz)))
        a, b = max(0, f - w), min(ctx.T, f + w + 1)
        on_a = bool(hand_on(ctx, [s.flaps["a"]])[a:b].any())
        ok = on_a
        return {"frame": f, "ok": ok, "why": "" if ok else "no hand on the stem's strip when it gave way"}
    return ctx.memo("split", build)


def e3(ctx):
    r = split(ctx)
    return r["frame"] if r["ok"] else None


def strip(ctx, k: str) -> dict:
    """When flap k was pulled down (lower hinge >= 90 deg) with a hand on it for >= 50 % of its opening window."""
    def build():
        s = sc(ctx)
        x = ang(ctx, k)
        f = B.first_true(x >= DOWN)
        if f is None:
            return {"frame": None, "why": f"strip {k} never pulled down (max {np.degrees(x.max()):.0f} deg)"}
        lo = np.flatnonzero(x[:f] <= CLOSED)
        f0 = int(lo[-1]) if lo.size else 0
        frac = float(hand_on(ctx, [s.flaps[k]])[f0:f + 1].mean())
        ok = frac >= HAND_FRAC
        return {"frame": f if ok else None, "f0": f0, "hand_frac": frac,
                "why": "" if ok else f"strip {k} opened with a hand on it only {frac:.0%} of the time (shaken open?)"}
    return ctx.memo(("strip", k), build)


def strips_done(ctx) -> list[int]:
    return [strip(ctx, k)["frame"] for k in sc(ctx).flaps if strip(ctx, k)["frame"] is not None]


def e4(ctx):
    fs = strips_done(ctx)
    return min(fs) if fs else None


def e5(ctx):
    fs = strips_done(ctx)
    return max(fs) if len(fs) == len(sc(ctx).flaps) else None


def e6(ctx):
    return K.ev(lambda c: ~flesh_in_peel(c) & hand_on_flesh(c), hold_s=OUT_HOLD_S, after="E5")(ctx)


def landing(ctx) -> dict:
    def build():
        s = sc(ctx)
        f6 = ctx.event("E6")
        if f6 is None:
            return {"frame": None, "why": "the flesh was never taken out of the peel (E6)"}
        on = K.touching(ctx, [s.flesh], [s.plate], threshold=OBJ_TOUCH_N)
        rest = on & ~hand_on_flesh(ctx) & ~flesh_in_peel(ctx)
        f = B.first_held(rest, ctx.hz, REST_S, f6 + 1)
        if f is None:
            return {"frame": None, "why": "the flesh never rested on the plate released for 0.5 s"}
        before = np.flatnonzero(~on[:f + 1])
        fl = int(before[-1] + 1) if before.size else 0          # first plate frame of this stay
        w = int(round(CARRY_S * ctx.hz))
        carried = bool(hand_on_flesh(ctx)[max(0, fl - w):fl + 1].any())
        p, _ = K.obj_pose(ctx, s.flesh)
        v = float(np.linalg.norm(p[fl] - p[max(0, fl - 2)]) * ctx.hz / max(1, fl - max(0, fl - 2)))
        ok = carried and v <= LAND_V
        why = [m for m, c in (("no hand on the flesh in the 0.5 s before it reached the plate", carried),
                              (f"it hit the plate at {v:.2f} m/s", v <= LAND_V)) if not c]
        return {"frame": f if ok else None, "land": fl, "v": v, "why": "; ".join(why)}
    return ctx.memo("landing", build)


def e7(ctx):
    return landing(ctx)["frame"]


def peel_set(ctx) -> dict:
    def build():
        s = sc(ctx)
        f5 = ctx.event("E5")
        if f5 is None:
            return {"frame": None, "why": "the banana was not fully peeled (E5)"}
        pp, _ = K.obj_pose(ctx, s.ban)
        pl, _ = K.obj_pose(ctx, s.plate)
        lim = s.plate_r + BESIDE_M
        near = np.linalg.norm(pp[:, :2] - pl[:, :2], axis=1) <= lim
        # CHOICE 1: or any point where the peel rests on the table / plate (the strips are ~16 cm long, so a peel
        # laid with its strips toward the plate has its cup ~0.17 m from the rim)
        ct = ctx.ct
        idx = ct.records(list(s.peel_ents), K.support_entities(ctx) + [s.plate])
        idx = idx[ct.force_[idx] > OBJ_TOUCH_N]
        if len(idx):
            fr = ct.frame[idx]
            dd = np.linalg.norm(ct.point_[idx, :2] - pl[fr, :2], axis=1)
            near_pt = np.zeros(ctx.T, bool)
            np.logical_or.at(near_pt, fr[dd <= lim], True)
            near = near | near_pt
        sup = K.touching(ctx, s.peel_ents, K.support_entities(ctx) + [s.plate], threshold=OBJ_TOUCH_N)
        on_flesh = K.touching(ctx, s.peel_ents, [s.flesh], threshold=OBJ_TOUCH_N)
        m = ~hand_on_peel(ctx) & near & sup & ~on_flesh
        f = B.first_held(m, ctx.hz, REST_S, f5 + 1)
        if f is None:
            return {"frame": None, "why": "the peel never rested beside the plate, released, off the flesh"}
        w = int(round(PEEL_CARRY_S * ctx.hz))
        carried = bool(hand_on_peel(ctx)[max(0, f - w):f + 1].any())
        return {"frame": f if carried else None,
                "why": "" if carried else "no hand on the peel in the second before it came to rest there"}
    return ctx.memo("peel_set", build)


def e8(ctx):
    return peel_set(ctx)["frame"]


def e9(ctx):
    f7, f8 = ctx.event("E7"), ctx.event("E8")
    if f7 is None or f8 is None:
        return None
    s = sc(ctx)
    m = K.home_mask(ctx, "R") & K.home_mask(ctx, "L") & ~hand_on(ctx, s.peel_ents + [s.flesh, s.plate])
    return B.first_held(m, ctx.hz, HOLD_S, max(f7, f8) + 1)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the table top"),
    Event("E2", "Banana taken", e2, "after E1: the banana lifted >= 3 cm off the table, a hand on the peel, 0.2 s"),
    Event("E3", "Stem snapped (peel split)", e3, "the stem's strip yields past its onset with a hand on that strip"),
    Event("E4", "First strip pulled down", e4, "a strip's lower hinge >= 90 deg, a hand on it >= 50 % of its opening"),
    Event("E5", "All three strips down", e5, "the last of the three strips pulled down (each by a hand)"),
    Event("E6", "Flesh out of the peel", e6, "after E5: the flesh off the peel for 0.2 s with a hand on it"),
    Event("E7", "Banana on the plate", e7, "after E6: the flesh resting on the plate, released 0.5 s, carried there "
          "by a hand, set down <= 0.5 m/s"),
    Event("E8", "Peel beside the plate", e8, "after E5: the peel released 0.5 s, resting on the table or plate within "
          "12 cm of the plate's rim, off the flesh, a hand on it in the second before"),
    Event("E9", "Hands home", e9, "after E7 and E8: both wrists within 5 cm / 30 deg of their start, hands off, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def _e2_side(ctx) -> str:
    return side_of(ctx, sc(ctx).peel_ents, ctx.event("E2"))


def check_m4(ctx):
    side = _e2_side(ctx)
    r = K.check_path_ratio(side, "E2")(ctx)
    return ItemResult(r.score, r.evidence, f"({'right' if side == 'R' else 'left'} hand) {r.note}")


def check_m5(ctx):
    side = _e2_side(ctx)
    return K.check_plausibility(objects=(sc(ctx).ban, sc(ctx).flesh), reach=(side, ("onset", "E2"), "E2"))(ctx)


def check_c1(ctx):
    """Each strip pulled with a pinch (a thumb opposing a finger on the strip) during its opening window."""
    s = sc(ctx)
    per = {}
    for k, ent in s.flaps.items():
        r = strip(ctx, k)
        if r["frame"] is None:
            per[k] = 0.0
            continue
        w = slice(r["f0"], r["frame"] + 1)
        g = np.zeros(ctx.T, bool)
        for sd in ("R", "L"):
            g |= K.grasped_by(ctx, sd, s.ban, min_fingers=1, ents=[ent]).holds
        per[k] = float(g[w].mean())
    sc_ = float(np.mean([min(1.0, v / 0.5) for v in per.values()]))
    return ItemResult(sc_, {"pinch_frac": per}, "Pinch on each strip while it was pulled down: " +
                      ", ".join(f"{k} {v:.0%}" for k, v in per.items()) + " (full credit >= 50 % of its opening).")


def crush(ctx) -> float:
    def build():
        s = sc(ctx)
        F = K.force(ctx, hands(ctx), [s.flesh])
        n = max(1, int(round(PEAK_HOLD_S * ctx.hz)))
        if len(F) < n:
            return float(F.max()) if len(F) else 0.0
        return float(np.lib.stride_tricks.sliding_window_view(F, n).min(axis=1).max())
    return ctx.memo("crush", build)


def check_c2(ctx):
    pk = crush(ctx)
    return ItemResult(B.ramp(pk, CRUSH_FULL, CRUSH_ZERO), {"peak_flesh_N": pk},
                      f"Peak hand force on the flesh (held >= 50 ms): {pk:.1f} N (full credit <= {CRUSH_FULL:g} N; 0 at "
                      f"{CRUSH_ZERO:g} N; the pulp's puncture hardness is 15-30 N).")


def check_c3(ctx):
    s = sc(ctx)
    a, b = ctx.event("E3") or ctx.event("E4"), ctx.event("E5") or ctx.event("E4")
    if a is None or b is None:
        return ItemResult(0.0, {}, "The banana was never peeled.")
    a, b = min(a, b), max(a, b)
    off = ~K.touching(ctx, s.peel_ents + [s.flesh], K.support_entities(ctx), threshold=OBJ_TOUCH_N)
    fr = float(off[a:b + 1].mean())
    return ItemResult(B.ramp(-fr, -IN_HAND_FULL, -IN_HAND_ZERO), {"in_hand_frac": fr},
                      f"The banana was off the table for {fr:.0%} of the peeling (full credit >= {IN_HAND_FULL:.0%}, 0 at "
                      f"{IN_HAND_ZERO:.0%}).")


def check_c5(ctx):
    s = sc(ctx)
    a = ctx.event("E6")
    tt = float(K.touching(ctx, [s.flesh], K.support_entities(ctx), threshold=OBJ_TOUCH_N)[a:].sum()) / ctx.hz
    return ItemResult(B.ramp(tt, 0.0, DROP_ZERO_S) if tt > 0 else 1.0, {"support_touch_s": tt},
                      f"After it was out of the peel the flesh touched the table or floor for {tt:.2f} s (full credit "
                      f"0 s, 0 at {DROP_ZERO_S:g} s).")


def check_x3(ctx):
    s = sc(ctx)
    done = {k: strip(ctx, k) for k in s.flaps}
    n = sum(r["frame"] is not None for r in done.values())
    why = "; ".join(r["why"] for r in done.values() if r["frame"] is None)
    return ItemResult(n / len(done), {"strips_down": n}, f"{n} of {len(done)} strips pulled down by hand." +
                      (f" {why}." if why else ""))


def check_x4(ctx):
    f7, f6 = ctx.event("E7"), ctx.event("E6")
    if f7 is not None:
        return ItemResult(1.0, {}, f"The peeled banana was set on the plate at {ctx.fmt_t(f7)}.")
    if f6 is not None:
        return ItemResult(0.25, landing(ctx), f"The flesh was taken out of the peel but not set on the plate: "
                          f"{landing(ctx)['why']} (quarter credit).")
    return ItemResult(0.0, {}, "The flesh was never taken out of the peel.")


def check_x6(ctx):
    s = sc(ctx)
    on = bool(K.touching(ctx, [s.flesh], [s.plate], threshold=OBJ_TOUCH_N)[-1])
    free = not bool(hand_on_flesh(ctx)[-1]) and not bool(flesh_in_peel(ctx)[-1])
    peeled = all(float(ang(ctx, k)[-1]) >= DOWN or strip(ctx, k)["frame"] is not None for k in s.flaps)
    intact = crush(ctx) <= CRUSH_ZERO
    sc_ = 0.5 * (on and free) + 0.25 * (on and free and peeled) + 0.25 * (on and free and intact)
    return ItemResult(sc_, {"on_plate": on, "released_off_peel": free, "peeled": peeled, "intact": intact},
                      f"At the end the flesh is {'on' if on else 'not on'} the plate, "
                      f"{'released and off the peel' if free else 'still held or touching the peel'}; "
                      f"{'fully peeled' if peeled else 'not fully peeled'}; {'intact' if intact else 'crushed'}.")


def _allowed(ctx):
    s = sc(ctx)
    a = dict(K.ALLOWED_SEATED)
    ok = s.peel_ents + [s.flesh, s.plate, "table:top"]
    a["R_hand"] = ok
    a["L_hand"] = ok
    # CHOICE 2: the pulled-down strips hang over the holding hand onto its wrist / forearm (any body link may
    # touch the peel); the seated defaults keep the forearms' table-top allowance
    for g in ("R_arm", "L_arm", "torso", "legs", "pelvis", "head"):
        a[g] = list(a.get(g, [])) + list(s.peel_ents)
    a["forearms"] = list(a.get("forearms", [])) + list(s.peel_ents)
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<=", "E4"), ("E4", "<=", "E5"), ("E5", "<", "E6"),
         ("E6", "<", "E7"), ("E5", "<", "E8"), ("E7", "<", "E9"), ("E8", "<", "E9")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band("E1", "E9", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Wrist", "The hand reaches for the banana", 3, check_m4),
    Item("M5", "motion", "Body", "Physically plausible human motion", 6, check_m5, multiplier="progress"),
    Item("M6", "motion", "R hand", "The right hand returns to the lap", 3, K.check_home("R"),
         gate=K.gate_event("E7", "banana on the plate"), gate_label="E7"),
    Item("M7", "motion", "L hand", "The left hand returns to the lap", 3, K.check_home("L"),
         gate=K.gate_event("E7", "banana on the plate"), gate_label="E7"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "Each strip is pinched while it is pulled down", 7, check_c1,
         gate=K.gate_event("E4", "a strip pulled down"), gate_label="E4"),
    Item("C2", "contact", "Flesh", "The banana is not squeezed (stays intact)", 8, check_c2,
         gate=K.gate_event("E6", "flesh out of the peel"), gate_label="E6"),
    Item("C3", "contact", "Banana", "The banana is held in the hand while it is peeled", 5, check_c3,
         gate=K.gate_event("E4", "a strip pulled down"), gate_label="E4"),
    Item("C4", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C5", "contact", "Flesh", "The peeled banana is not dropped", 5, check_c5,
         gate=K.gate_event("E6", "flesh out of the peel"), gate_label="E6"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Banana", "The banana is taken", 5,
         K.check_event("E2", "The banana was picked up at {t}.", "The banana was never picked up.")),
    Item("X2", "manipulation", "Stem", "The stem is snapped to split the peel", 8,
         K.check_event("E3", "The stem's strip gave way under the hand at {t}.", "The stem was never snapped by hand.")),
    Item("X3", "manipulation", "Peel", "The peel is pulled down in strips (each of the three)", 12, check_x3),
    Item("X4", "manipulation", "Flesh", "The peeled banana is placed on the plate", 8, check_x4,
         gate=K.gate_event("E5", "all strips down"), gate_label="E5"),
    Item("X5", "manipulation", "Peel", "The peel is put beside it", 6,
         K.check_event("E8", "The peel was set down beside the plate at {t}.", "The peel was not set down beside the "
                       "plate.")),
    Item("X6", "manipulation", "Banana", "End state: fully peeled, intact, on the plate (the success criterion)", 6,
         check_x6, gate=K.gate_event("E7", "banana on the plate"), gate_label="E7"),
]


def build_rubric() -> Rubric:
    return Rubric(task="peel_banana", title="Peel a banana", items=list(ITEMS), events=list(EVENTS))
