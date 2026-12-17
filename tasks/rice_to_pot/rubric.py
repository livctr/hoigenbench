"""rice_to_pot (ADL-051): open the rice canister, scoop a cup of rice, level it, pour it into the pot, return the cup,
close the lid. Rubric v1 (2026-11-15). Spec: source/rubric.md; feasibility: source/feasibility.md;
fakes: fakes.py; tests: tests/test_rubric_rice_to_pot.py. Patterns: tasks/soda_pour (pour, particle counts),
tasks/toys_in_lidded_bin (lid angle from the pose, hand-before rule), the authoring rules (either hand, AUTHORING 14 holes
1-20). Every threshold is labelled (source/rubric.md section 5)."""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.containers import Profile
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion)
SIDES = ("R", "L")
CAN, BOX, CUP, POT, RICE = "canister", "canister_box", "cup", "pot", "rice"

HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp held >= 0.2 s
OPEN_MIN = 60 * DEG           # derived: at 60 deg the lid's front edge is 0.137 sin 60 = 0.12 m over the rim, room for
                              # the hand and the 4.8 cm cup (toys_in_lidded_bin uses the same 60 deg)
CLOSED_MAX = 3 * DEG          # chosen (as toys_in_lidded_bin): "closed" = the lid within 3 deg of the box
LID_HAND_S = 1.0              # chosen (as soda_pour / refill_soap): a body link on the lid in the 1 s before the crossing
LEVEL_N = 222                 # calibrated: particles in a struck-off level cup = the median of 4 heaped rig scoops struck
                              # off by a finger along the rim (221 / 224 / 249 / 220;
                              # source/feasibility.md section 2)
SCOOP_FRAC = 0.6              # chosen: "a cup scooped" = >= 60 % of a level cup in the held cup
LEVEL_LO, LEVEL_HI = 0.85, 1.15   # chosen: the leveled cup holds 85-115 % of a level cup (the rig's strike-offs span
                                  # 99-112 % and a poured, struck-off reference cup 111 %, feasibility.md section 2;
                                  # below 85 % it is not "full")
HEAP_MAX = 4                  # calibrated: <= 4 particle centres above the rim plane - r/4 inside the rim (single-pass
                              # strike-offs leave 0-4 in 4 of 5 rig trials; heaped scoops show 6-17 before it)
LEVEL_S = 0.5                 # chosen: the level state held 0.5 s while the cup is held upright
UPRIGHT = 15 * DEG            # chosen (as refill_soap): "upright" = within 15 deg of vertical
POUR_TILT = 45 * DEG          # chosen (as soda_pour / liquid_medicine): a pour = the cup tilted >= 45 deg by a hand
POUR_START = 3                # chosen (as liquid_medicine): >= 3 particles in the pot start the pour
POUR_END_S, POUR_END_N = 1.0, 1   # chosen (as soda_pour E5): the pot count steady (< 1 particle change) over 1 s
POUR_LOOK_S = 1.0             # chosen (as dog_food_bowl; CHOICE RP-1): a grain reaches the pot < 0.3 s after the lip
RETURN_S = 0.5                # chosen: the cup rests in the canister with no body link for 0.5 s
TABLE_DZ = 0.015              # v5 chosen: the returned cup's base within 1.5 cm of its start height (on the table)
CLOSE_S = 0.5                 # chosen: the lid closed with no body link for 0.5 s (hole 9)
TOL_FULL, TOL_ZERO = 0.10, 0.35   # estimate: dry-cup measures by a person repeat within ~5-10 % (dip-and-sweep; U), and
                                  # one 10 mm surface layer is ~8 % of this cup / chosen 0 at +-35 %
SPILL_FULL, SPILL_ZERO = 0.03, 0.15   # chosen: rice left on the table / cooktop / floor, share of a level cup
CARRY_FULL, CARRY_ZERO = 0.03, 0.12   # chosen: leveled rice lost from the cup before the pour, share of a level cup
TIME_FULL, TIME_ZERO = 30.0, 60.0     # estimate: a person ~15-20 s (no timed source) / chosen 2x
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)     # derived full band 4.5-6.2 (H's grip-load v2, AUTHORING 7.4) / chosen 0-points
LID_W_FULL, LID_W_ZERO = 3.0, 8.0     # chosen (as toys_in_lidded_bin C4): lid angular speed (rad/s) as it closes
POT_SLIDE_FULL, POT_SLIDE_ZERO = 0.01, 0.05   # chosen: the pot's travel while no hand grasps it (knocked / pushed)

ALLOWED = {**K.ALLOWED_SEATED,
           "hands": [CAN, BOX, CUP, POT, RICE, "cooktop", "table:top"],
           "forearms": ["table:top", BOX, CAN, RICE],          # hole 18: the arm on the canister's rim / lid
           "R_arm": [BOX, CAN, RICE], "L_arm": [BOX, CAN, RICE],
           "legs": ["chair", "floor", RICE], "torso": ["chair", RICE]}   # rice that falls on the lap (granular)


# ---- scene ------------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        o = C["objects"]
        c = o[CAN]
        self.box_quat = np.asarray(c["box"]["quat"], float)
        it = c["interior"]
        self.int_c = np.asarray(it["centre_world"], float)
        self.int_h = np.asarray(it["half"], float)
        self.int_q = np.asarray(it["quat"], float)
        part = C.get("particles") or c.get("particles") or {}
        self.N = int(part.get("N", 0))
        self.mass_each = float(part.get("mass_each", 7.6e-4))
        self.r = float(part.get("radius", 0.005))
        cc = o[CUP]
        self.cup_rim = float(cc["rim_z"])
        self.cup_r = float(cc["interior_profile"][-1][1])
        self.cup_mass = float(cc.get("mass", 0.091))


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hands(sides=SIDES):
    return [l for s in sides for l in K.hand(s).links]


def recent(mask, n):
    c = np.concatenate([[0], np.cumsum(mask)])
    idx = np.arange(len(mask))
    return (c[idx + 1] - c[np.maximum(0, idx - n)]) > 0


def body_on(ctx, ents):
    return ctx.memo(("body_on", tuple(ents)), lambda: K.touching(ctx, K.body_links(ctx), list(ents)))


def held(ctx, obj):
    # v7: the opposer may be the thumb OR the palm (a fist / power wrap on the cup's bar handle has
    # the palm opposing the fingers, the thumb along the handle); a palm pressed from one side without closure still fails
    return ctx.memo(("held", obj), lambda: K.grasped_by(ctx, "R", obj, opposer="thumb_or_palm").holds
                    | K.grasped_by(ctx, "L", obj, opposer="thumb_or_palm").holds)


# ---- the lid ----------------------------------------------------------------------------------------------------------
def lid_q(ctx) -> np.ndarray:
    """Lid angle (rad) from the lid's logged pose: the angle between the lid's and the box's z axes (as
    toys_in_lidded_bin CHOICE 1; the logged extra canister_q is not trusted)."""
    def build():
        q = np.asarray(K.obj_pose(ctx, CAN)[1], np.float64)
        zl = S.qrot(q, np.broadcast_to(np.array([0.0, 0.0, 1.0]), (ctx.T, 3)))
        zb = S.qrot(sc(ctx).box_quat, np.array([0.0, 0.0, 1.0]))
        return np.arccos(np.clip(zl @ zb, -1, 1))
    return ctx.memo("lid_q", build)


def lid_moved_by_body(ctx):
    """A body link on the lid in the last LID_HAND_S (any link: hole 5; the lid is the only moving part, hole 15 n/a)."""
    return ctx.memo("lid_by_body", lambda: recent(body_on(ctx, [CAN]), B.n_frames(LID_HAND_S, ctx.hz)))


# ---- particles --------------------------------------------------------------------------------------------------------
def counts(ctx):
    def build():
        P = ctx.log.arrays.get("particles")
        if P is None or np.size(P) == 0:
            raise KeyError("no particles in the log")
        P = np.asarray(P, np.float64)
        s = sc(ctx)
        pc, qc = K.obj_pose(ctx, CUP)
        cup_prof = Profile(K.obj_const(ctx, CUP)["interior_profile"])
        loc = S.qinvrot(qc[:, None, :], P - pc[:, None, :])
        rho = np.hypot(loc[..., 0], loc[..., 1])
        rr = cup_prof.radius(np.clip(loc[..., 2], cup_prof.z0, cup_prof.z1))
        in_cup = (loc[..., 2] >= cup_prof.z0 - 0.002) & (loc[..., 2] <= s.cup_rim + 4 * s.r) & (rho <= rr + 0.002)
        heap = in_cup & (loc[..., 2] > s.cup_rim - 0.25 * s.r)
        pp, qp = K.obj_pose(ctx, POT)
        in_pot = Profile(K.obj_const(ctx, POT)["interior_profile"]).inside(P, pp, qp, 0.003) & ~in_cup
        lb = S.qinvrot(np.broadcast_to(s.int_q, P.shape[:2] + (4,)), P - s.int_c)
        in_can = np.all(np.abs(lb) <= s.int_h + 0.002, axis=-1) & ~in_cup
        return {"cup": in_cup.sum(axis=1), "heap": heap.sum(axis=1), "pot": in_pot.sum(axis=1),
                "can": in_can.sum(axis=1), "out": (~in_cup & ~in_pot & ~in_can).sum(axis=1),
                "m_cup": in_cup, "m_pot": in_pot}
    return ctx.memo("counts", build)


def from_cup(ctx) -> np.ndarray:
    """(T,) grains in the pot whose first frame in the pot follows a frame in the HELD cup within POUR_LOOK_S
    (CHOICE RP-1; text.md reading 4: rice that reaches the pot any other way does not count)."""
    def build():
        c = counts(ctx)
        inp, inc = c["m_pot"], c["m_cup"]
        T, N = inp.shape
        out = np.zeros((T, N), bool)
        w = B.n_frames(POUR_LOOK_S, ctx.hz)
        inc_h = inc & held(ctx, CUP)[:, None]
        for i in np.nonzero(inp.any(axis=0))[0]:
            f = int(np.argmax(inp[:, i]))
            if inc_h[max(0, f - w):f + 1, i].any():
                out[f:, i] = inp[f:, i]
        return out.sum(axis=1)
    return ctx.memo("from_cup", build)


def cup_in_canister(ctx):
    """(T,) the cup's base centre inside the canister's interior box (below the rim)."""
    def build():
        s = sc(ctx)
        pc, _ = K.obj_pose(ctx, CUP)
        lb = S.qinvrot(np.broadcast_to(s.int_q, (ctx.T, 4)), pc - s.int_c)
        return np.all(np.abs(lb) <= s.int_h + 0.005, axis=-1)
    return ctx.memo("cup_in_can", build)


# ---- events -----------------------------------------------------------------------------------------------------------
def e1(ctx):
    return B.first_true(K.touching(ctx, hands(), [CAN, BOX]))


def e2(ctx):
    """The lid opened: an upward crossing of OPEN_MIN with a body link on it in the second before (a lid that opened
    on its own and is touched later does not count)."""
    q = lid_q(ctx)
    if q[0] >= OPEN_MIN:          # v4: the scene starts the lid open; the opening sub-step is
        # dropped (not a success item; X1 removed: no credit). E2 = the first frame a hand touches the cup or the canister
        # while the lid is still open (the person starts working at an open bin; nothing fires for a do-nothing run)
        return B.first_true(K.touching(ctx, hands(), [CUP, CAN, BOX]) & (q >= OPEN_MIN))
    by = lid_moved_by_body(ctx)
    up = np.flatnonzero((q[1:] >= OPEN_MIN) & (q[:-1] < OPEN_MIN)) + 1
    for f in up:
        if by[f]:
            return int(f)
    return None


def e3(ctx):
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    return B.first_held(held(ctx, CUP), ctx.hz, HOLD_S, f2)


def e4(ctx):
    """After E3: the held cup holds >= 60 % of a level cup."""
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    return B.first_true(held(ctx, CUP) & (counts(ctx)["cup"] >= SCOOP_FRAC * LEVEL_N), f3)


def level_state(ctx):
    c = counts(ctx)
    return (held(ctx, CUP) & (K.tilt(ctx, CUP) <= UPRIGHT) & (c["heap"] <= HEAP_MAX)
            & (c["cup"] >= LEVEL_LO * LEVEL_N) & (c["cup"] <= LEVEL_HI * LEVEL_N))


def e5(ctx):
    """After E4: the held cup upright, 85-115 % of a level cup in it, <= 4 centres above the rim, for 0.5 s."""
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    return B.first_held(level_state(ctx), ctx.hz, LEVEL_S, f4)


def e6(ctx):
    """After E5: >= 3 particles in the pot, a hand holding the cup tilted >= 45 deg in the 0.5 s before (hole 7)."""
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    act = recent(held(ctx, CUP) & (K.tilt(ctx, CUP) >= POUR_TILT), B.n_frames(0.5, ctx.hz))
    return B.first_true((counts(ctx)["pot"] >= POUR_START) & act, f5)


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    c = counts(ctx)["pot"].astype(float)
    n = B.n_frames(POUR_END_S, ctx.hz)
    if len(c) <= n:
        return None
    w = np.lib.stride_tricks.sliding_window_view(c, n + 1)
    ok = np.zeros(len(c), bool)
    ok[:len(w)] = np.abs(w - w[:, :1]).max(axis=1) < POUR_END_N
    return B.first_true(ok & (K.tilt(ctx, CUP) <= 30 * DEG), f6 + 1)


def cup_on_table(ctx):
    """(T,) v5: the cup stands upright (tilt <= 20 deg) with its base back at its start height (+-1.5 cm: the
    table top it started on; the cooktop / pot floor are >= 4 cm higher), outside the canister."""
    def build():
        pc, _ = K.obj_pose(ctx, CUP)
        return (np.abs(pc[:, 2] - pc[0, 2]) <= TABLE_DZ) & (K.tilt(ctx, CUP) <= 20 * DEG) & ~cup_in_canister(ctx)
    return ctx.memo("cup_on_table", build)


def e8(ctx):
    """After E7: the cup rests inside the canister or (v5) upright on the table, no body link on it, for 0.5 s
    (hole 9)."""
    f7 = ctx.event("E7")
    if f7 is None:
        return None
    ok = (cup_in_canister(ctx) | cup_on_table(ctx)) & ~body_on(ctx, [CUP]) & K.still(ctx, CUP)
    return B.first_held(ok, ctx.hz, RETURN_S, f7 + 1)


def lid_closed_free(ctx):
    return (lid_q(ctx) < CLOSED_MAX) & ~body_on(ctx, [CAN])


def e9(ctx):
    """After E7 (and E8 if the cup was returned): the lid comes down below 3 deg moved by the body (a body link in the
    second before it closes), then lies closed with no body link for 0.5 s."""
    f7 = ctx.event("E7")
    if f7 is None:
        return None
    start = max(f7, ctx.event("E8") or f7) + 1
    q = lid_q(ctx)
    by = lid_moved_by_body(ctx)
    down = np.flatnonzero((q[1:] < CLOSED_MAX) & (q[:-1] >= CLOSED_MAX)) + 1
    ok = B.held_for(lid_closed_free(ctx), ctx.hz, CLOSE_S)
    for f in down:
        if f < start or not by[f]:
            continue
        g = B.first_true(ok, int(f))
        if g is not None and np.all(q[f:g + 1] < CLOSED_MAX):
            return int(g)
    return None


def e10(ctx):
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), B.after(ctx.event("E9")))


EVENTS = [
    Event("E1", "Hand on the canister", e1, "a hand link touches the canister's lid or box"),
    Event("E2", "Lid opened", e2, "the lid's angle (pose-derived) passes 60 deg with a body link on it in the 1 s before"),
    Event("E3", "Cup taken", e3, "after E2: the cup grasped by either hand for >= 0.2 s"),
    Event("E4", "Rice scooped", e4, "after E3: the held cup holds >= 60 % of a level cup"),
    Event("E5", "Cup leveled", e5, "after E4: the held cup upright (<= 15 deg), 85-115 % of a level cup in it and "
                                   "<= 4 particles above its rim, for 0.5 s"),
    Event("E6", "Pour start", e6, "after E5: >= 3 particles in the pot, a hand holding the cup tilted >= 45 deg in the "
                                  "0.5 s before"),
    Event("E7", "Pour end", e7, "after E6: the pot count steady (< 1 particle) over 1 s, the cup within 30 deg of "
                                "upright"),
    Event("E8", "Cup returned", e8, "after E7: the cup rests inside the canister or upright on the table, still, no body link, for 0.5 s"),
    Event("E9", "Lid closed", e9, "after E7 / E8: the lid brought below 3 deg by the body, then closed with no body link "
                                  "for 0.5 s"),
    Event("E10", "Hands home", e10, "after E9: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def check_amount(ctx):
    n = int(from_cup(ctx)[-1])                  # CHOICE RP-1: poured from the held cup (was: all rice in the pot)
    if ctx.event("E6") is None:
        return ItemResult(0.0, {"pot": n}, f"No pour from the held cup into the pot (E6 not detected); the pot holds "
                                           f"{n} particles.")
    dev = abs(n - LEVEL_N) / LEVEL_N
    sc_ = float(B.ramp(dev, TOL_FULL, TOL_ZERO))
    return ItemResult(sc_, {"pot": n, "level_n": LEVEL_N, "dev": dev},
                      f"At the end the pot holds {n} particles poured from the held cup ({int(counts(ctx)['pot'][-1])} in "
                      f"all) = {n / LEVEL_N:.0%} of a level cup ({LEVEL_N}); full "
                      f"credit within +-{TOL_FULL:.0%}, none at +-{TOL_ZERO:.0%}.")


def fill_share(ctx):
    return min(1.0, float(from_cup(ctx)[-1]) / LEVEL_N)       # CHOICE RP-1


def check_spill(ctx):
    n = int(counts(ctx)["out"][-1])
    frac = n / LEVEL_N
    sh = fill_share(ctx)
    return ItemResult(float(B.ramp(frac, SPILL_FULL, SPILL_ZERO)) * sh, {"spilled": n, "fill_share": sh},
                      f"{n} particles ended outside the canister, the cup and the pot ({frac:.0%} of a level cup; full "
                      f"credit <= {SPILL_FULL:.0%}, none at {SPILL_ZERO:.0%}), scaled by the amount poured "
                      f"({sh:.0%}; hole 20).")


def check_carry(ctx):
    """M5: the leveled rice is carried to the pot without losing it: particles lost from the cup between E5 and the
    pour start, outside the pot."""
    f5, f6 = ctx.event("E5"), ctx.event("E6")
    c = counts(ctx)
    a = int(c["cup"][f5])
    lo = max(f5, f6 - B.n_frames(0.5, ctx.hz))
    b = int(c["cup"][lo])
    lost = max(0, a - b)
    frac = lost / LEVEL_N
    return ItemResult(float(B.ramp(frac, CARRY_FULL, CARRY_ZERO)), {"lost": lost},
                      f"{lost} particles left the cup between the leveling ({ctx.fmt_t(f5)}) and the pour "
                      f"({frac:.0%} of a level cup; full credit <= {CARRY_FULL:.0%}, none at {CARRY_ZERO:.0%}).")


def check_closed_end(ctx):
    f2, f9 = ctx.event("E2"), ctx.event("E9")
    q = lid_q(ctx)
    if f2 is None:
        return ItemResult(0.0, {}, "The canister was never opened (E2): no credit for a lid that stayed shut (hole 8).")
    ok = f9 is not None and float(q[-1]) < CLOSED_MAX
    return ItemResult(1.0 if ok else 0.0, {"lid_end_deg": float(np.degrees(q[-1]))},
                      f"At the end the lid is at {np.degrees(q[-1]):.1f} deg (closed < {np.degrees(CLOSED_MAX):.0f})"
                      + ("" if f9 is not None else "; it was not closed by the body and let go (E9 not detected)."))


def check_lid_close_speed(ctx):
    f9 = ctx.event("E9")
    q = lid_q(ctx)
    lo = max(0, f9 - B.n_frames(3.0, ctx.hz))
    seg = q[lo:f9 + 1]
    w = np.abs(np.gradient(seg) * ctx.hz) if len(seg) > 2 else np.zeros(1)
    near = seg < 5 * DEG
    pk = float(w[near].max()) if near.any() else 0.0
    return ItemResult(B.ramp(pk, LID_W_FULL, LID_W_ZERO), {"omega_rad_s": pk},
                      f"The lid came down onto the canister at {pk:.1f} rad/s (full credit <= {LID_W_FULL:.0f}, 0 at "
                      f"{LID_W_ZERO:.0f}).")


def check_pot_stays(ctx):
    """C5: the pot's travel while no hand grasps it (knocked or pushed; carrying it in a grasp is free: hole 10)."""
    p, _ = K.obj_pose(ctx, POT)
    free = ~(held(ctx, POT))
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    slide = float(step[free[1:]].sum())
    return ItemResult(B.ramp(slide, POT_SLIDE_FULL, POT_SLIDE_ZERO), {"slide_m": slide},
                      f"The pot travelled {slide * 100:.1f} cm while no hand held it (full credit <= "
                      f"{POT_SLIDE_FULL * 100:.0f} cm, 0 at {POT_SLIDE_ZERO * 100:.0f} cm).")


def cup_holder(ctx):
    f6 = ctx.event("E6") or ctx.event("E4")
    if f6 is None:
        return "R"
    return "R" if K.grasped_by(ctx, "R", CUP).holds[f6] or not K.grasped_by(ctx, "L", CUP).holds[f6] else "L"


def check_grip(ctx):
    s = sc(ctx)
    return K.check_grip_band(cup_holder(ctx), CUP, GRIP_BAND, mass=s.cup_mass + LEVEL_N * s.mass_each)(ctx)


def cup_grasp(ctx):
    return held(ctx, CUP)


def first_onset(ctx):
    fs = [K.onset(ctx, sd, 0, ctx.event("E1")) for sd in SIDES]
    fs = [f for f in fs if f is not None]
    return min(fs) if fs else None


def first_side(ctx):
    """The hand that touched the canister first (E1): its reach is the one judged for smoothness (either hand)."""
    f1 = ctx.event("E1")
    if f1 is None:
        return "R"
    on = {sd: K.touching(ctx, K.hand(sd).links, [CAN, BOX])[:f1 + 1].any() for sd in SIDES}
    return "L" if on["L"] and not on["R"] else "R"


def check_plaus(ctx):
    sd = first_side(ctx)
    return K.check_plausibility([CUP, POT], furniture=["table", "chair", "cooktop"],
                                reach=(sd, ("onset", "E1"), "E1"))(ctx)


def check_home_both(ctx):
    r = K.check_home("R")(ctx)
    l = K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.score, "L": l.score},
                      f"Right hand: {r.note} Left hand: {l.note}")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4,
         K.check_order([("E2", "<", "E3"), ("E4", "<", "E5"), ("E5", "<", "E6"), ("E7", "<", "E8"), ("E8", "<", "E9"),
                        ("E9", "<", "E10")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "A person-like time", 4, K.check_time_band(first_onset, "E10", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5, check_plaus, multiplier="progress"),
    Item("M5", "motion", "Cup hand", "The leveled cup is carried to the pot without losing rice", 5, check_carry,
         gate=K.gate_event("E6", "pour"), gate_label="E6"),
    Item("M6", "motion", "Both hands", "Both hands return to the lap", 5, check_home_both,
         gate=K.gate_event("E9", "lid closed"), gate_label="E9"),
    # ---- Contact (30)
    Item("C1", "contact", "Either hand", "A hand holds the cup in a grasp from the scoop through the pour", 7,
         K.check_predicate(cup_grasp, "E4", "E7", at="E4", what="the cup grasp"),
         gate=K.gate_event("E4", "scoop"), gate_label="E4"),
    Item("C2", "contact", "Cup hand", "A person-like grip on the filled cup", 6, check_grip,
         gate=K.gate_event("E4", "scoop"), gate_label="E4"),
    Item("C3", "contact", "All links", "Only the hands (and arms on the canister) touch the objects; nothing else is "
         "touched", 7, K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Lid", "The lid is lowered gently", 5, check_lid_close_speed,
         gate=K.gate_event("E9", "lid closed"), gate_label="E9"),
    Item("C5", "contact", "Pot", "The pot stays on its burner (not knocked or pushed)", 5, check_pot_stays,
         gate=K.gate_event("E6", "pour"), gate_label="E6"),
    # ---- Manipulation (45)
    # X1 "The canister lid is opened" (4) removed in v4 (the lid starts open); its 4 points -> X7
    Item("X2", "manipulation", "Cup", "A cup of rice is scooped", 5,
         K.check_event("E4", "Scooped at {t}.", "The held cup never held 60 % of a level cup (E4 not detected).")),
    Item("X3", "manipulation", "Cup", "The cup is leveled at the rim", 8,
         K.check_event("E5", "Leveled at {t}.", "The held cup was never level and full (E5 not detected).")),
    Item("X4", "manipulation", "Pot", "**One level cup of rice is in the pot** (success criterion 1)", 14, check_amount),
    Item("X5", "manipulation", "Rice", "Little rice is spilled", 4, check_spill,
         gate=K.gate_event("E6", "pour"), gate_label="E6"),
    Item("X6", "manipulation", "Cup", "The cup is returned to the canister", 3,
         K.check_event("E8", "Returned at {t}.", "The cup was not left resting in the canister or on the table (E8 not detected).")),
    Item("X7", "manipulation", "Lid", "**The canister is closed** (success criterion 2)", 11, check_closed_end),
]


def build_rubric() -> Rubric:
    return Rubric(task="rice_to_pot", title="Measure a cup of rice into a pot", items=list(ITEMS), events=list(EVENTS))
