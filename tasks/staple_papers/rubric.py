"""staple_papers rubric (DRAFT): tasks/staple_papers/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K).

100 = Motion 25 + Contact 30 + Manipulation 45. X3 (stapled in the top-left corner, the success criterion) is the
biggest item. Judgment calls (numbering = source/rubric.md section 6 = text.md "Ambiguities and readings"):
  2. Either hand may hold the stack and either may press (the chain names no hand).
  3. "In the throat" = the stapler's driver point (computed from the logged stapler pose) lies over the stack inside
     the 25 mm square at its top-left corner, the stack's underside at the anvil, while a hand grasps the stack.
  4. A staple = the head-on-stack contact force >= 33 N on >= 2 consecutive frames while the stack touches the anvil;
     it is VALID (E4) when the driver point is in the corner square and a body link touches the arm in the 0.15 s
     before (the hand is manner: C2). The stapler's own spring and weight give ~4 N at most (rig).
  5. Staples are counted as runs of the head-on-stack force >= 33 N separated by a drop below 10 N.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
PAPERS, STAPLER, TOP = "papers", "stapler", "stapler_top"
SIDES = ("R", "L")

# ---- thresholds (source/rubric.md section 5) ---------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp held >= 0.2 s
LIFT_M = 0.01                 # chosen: lifted = 1 cm over its start, off the desk (the anvil is 18 mm up; a7_desk)
F_DRIVE = 33.0                # derived: conventional desk staplers peak 67-133 N by sheet count (15-30 lbf, US 7,503,472
                              # background, V-cit); reduced-effort models 'half the force' (Swingline Optima 25, V-cit);
                              # 5 sheets is the light end: 67 x 0.5 = 33 N
DRIVE_FRAMES = 2              # chosen: the force held on >= 2 logged frames (~33 ms), so a one-frame contact spike is not
                              # a staple
F_RESET = 10.0                # chosen: between two staples the head force drops below 10 N (the arm springs up)
CORNER_M = 0.025              # chosen: the top-left corner square, 25 mm (people staple ~6-13 mm in from the edges)
EDGE_MIN = 0.002              # chosen: the driver at least 2 mm inside both edges (a staple on the edge misses)
THROAT_Z = (-0.003, 0.006)    # chosen: the driver point 3 mm under to 6 mm over the stack's underside (stack on the anvil)
OUT_M = 0.005                 # chosen: removed = the driver point 5 mm outside the stack's outline
PRESS_WIN_S = 0.15            # chosen (as tv_remote): who touches the arm in the 0.15 s before a staple
PRESS_FULL, PRESS_ZERO = 133.0, 200.0  # CHOICE 1: full up to the conventional staplers' 133 N peak (30 lbf,
                                       # US 7,503,472 background, V-cit: people press any stapler alike) / chosen 200 N
TIME_FULL, TIME_ZERO = 15.0, 30.0      # chosen: no timed human data for stapling found; a person takes ~5-8 s
                                       # (estimate), full credit at ~2x, 0 at ~4x
MOVE_FULL, MOVE_ZERO = 0.02, 0.06      # chosen: the stapler moves <= 2 cm over the episode (it is never carried)
DROP_M = 0.01                 # chosen: laid down = the grasp ends with the stack's underside <= 1 cm over the desk
FLAT_DEG = 10.0               # chosen: "flat" = tilted <= 10 deg
ARM_OPEN_DEG = 1.0            # chosen: the arm has sprung back open (rig: it returns to 0.0 deg within 0.1 s)

ALLOWED = {**K.ALLOWED_SEATED, "hands": [PAPERS, STAPLER, TOP, "table:top"]}


# ---- scene and geometry -------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        o = C["objects"]
        st = o[STAPLER]
        self.driver_local = np.asarray(st["driver_local"], float)
        self.q_close = float(st["joint"]["q_close"])
        lo, hi = (np.asarray(v, float) for v in o[PAPERS]["aabb"])
        self.lo, self.hi = lo, hi
        self.z_T = float(C["table"]["z_top"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def driver_in_stack(ctx) -> np.ndarray:
    """(T, 3) the stapler's driver point in the stack's frame (from the logged poses)."""
    def build():
        s = sc(ctx)
        ps, qs = K.obj_pose(ctx, STAPLER)
        pp, qp = K.obj_pose(ctx, PAPERS)
        dw = ps + S.qrot(qs, np.broadcast_to(s.driver_local, ps.shape))
        return S.qinvrot(qp, dw - pp)
    return ctx.memo("driver_in_stack", build)


def corner_mask(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        d = driver_in_stack(ctx)
        dl, dt = d[:, 0] - s.lo[0], s.hi[1] - d[:, 1]
        return ((dl >= EDGE_MIN) & (dl <= CORNER_M) & (dt >= EDGE_MIN) & (dt <= CORNER_M)
                & (d[:, 2] >= THROAT_Z[0]) & (d[:, 2] <= THROAT_Z[1]))
    return ctx.memo("corner_mask", build)


def out_mask(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        d = driver_in_stack(ctx)
        dx = np.maximum(s.lo[0] - d[:, 0], d[:, 0] - s.hi[0])
        dy = np.maximum(s.lo[1] - d[:, 1], d[:, 1] - s.hi[1])
        return np.maximum(dx, dy) >= OUT_M
    return ctx.memo("out_mask", build)


def grasp(ctx, side):
    return K.grasped_by(ctx, side, PAPERS)


def held_any(ctx) -> np.ndarray:
    return ctx.memo("held_any", lambda: grasp(ctx, "R").holds | grasp(ctx, "L").holds)


def holder(ctx) -> str:
    """The hand that first grasps the stack (R if none)."""
    def build():
        f = ctx.event("E1")
        if f is None:
            return "R"
        return "R" if bool(grasp(ctx, "R").holds[f]) else "L"
    return ctx.memo("holder", build)


def all_hand_links():
    return list(K.hand("R").links) + list(K.hand("L").links)


def head_force(ctx) -> np.ndarray:
    return ctx.memo("head_force", lambda: K.force(ctx, TOP, PAPERS))


def on_anvil(ctx) -> np.ndarray:
    return ctx.memo("on_anvil", lambda: K.touching(ctx, PAPERS, STAPLER, threshold=K.OBJ_TOUCH_N))


def drives(ctx) -> list[dict]:
    """Every staple drive into the stack: a run of head-on-stack force >= F_DRIVE (>= DRIVE_FRAMES frames) with the
    stack on the anvil, separated from the previous one by a drop below F_RESET; each re-checked (reading 4)."""
    def build():
        F = head_force(ctx)
        an = on_anvil(ctx)
        hi = (F >= F_DRIVE) & an
        corner = corner_mask(ctx)
        hands = set(all_hand_links())
        body = list(HY.body_entities(ctx.log))
        nw = max(1, B.n_frames(PRESS_WIN_S, ctx.hz))
        out, armed, f, T = [], True, 0, ctx.T
        while f < T:
            if armed and hi[f] and f + DRIVE_FRAMES <= T and hi[f:f + DRIVE_FRAMES].all():
                lo = max(0, f - nw)
                on = {e: float(ctx.ct.force(e, TOP)[lo:f + 1].sum()) for e in body
                      if bool((ctx.ct.force(e, TOP)[lo:f + 1] > K.BODY_TOUCH_N).any())}
                presser = max(on, key=on.get) if on else None
                ok_c = bool(corner[f])
                why = ([] if on else ["nobody presses the arm"]) + \
                      ([] if ok_c else ["the driver point is not in the stack's top-left corner square"])
                out.append({"frame": int(f), "t": float(ctx.t[f]), "peak_N": float(F[f:f + DRIVE_FRAMES].max()),
                            "presser": presser, "by_hand": presser in hands, "valid": bool(on) and ok_c,
                            "why": why})
                armed = False
            elif not armed and F[f] < F_RESET:
                armed = True
            f += 1
        return out
    return ctx.memo("drives", build)


def first_valid(ctx):
    v = [d for d in drives(ctx) if d["valid"]]
    return v[0] if v else None


# ---- events -------------------------------------------------------------------------------------------------------
def e4(ctx):
    f1 = ctx.event("E1")
    d = next((d for d in drives(ctx) if d["valid"] and f1 is not None and d["frame"] > f1), None)
    return None if d is None else d["frame"]


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    m = ~K.touching(ctx, all_hand_links(), K.obj_entities(ctx, PAPERS))
    return B.first_held(m, ctx.hz, HOLD_S, f6 + 1)


EVENTS = [
    Event("E1", "Stack grasped", K.ev(held_any, hold_s=HOLD_S),
          "a thumb opposing >= 2 fingers across the stack (either hand), held >= 0.2 s"),
    Event("E2", "Stack lifted", K.ev(lambda c: held_any(c) & K.lifted(c, PAPERS, LIFT_M), after="E1"),
          "after E1: grasped, >= 1 cm over its start and touching neither desk nor floor"),
    Event("E3", "Corner in the throat", K.ev(lambda c: held_any(c) & corner_mask(c), after="E2"),
          "after E2: the driver point over the 25 mm top-left corner square, the stack's underside at the anvil, "
          "the stack grasped"),
    Event("E4", "Stapled", e4, "after E1: the first valid drive (head on the stack >= 33 N for 2 frames, stack on the "
                               "anvil, driver in the corner square, a body link on the arm)"),
    Event("E5", "Stack pulled out", K.ev(lambda c: held_any(c) & out_mask(c), after="E4"),
          "after E4: the driver point >= 5 mm outside the stack's outline, the stack grasped"),
    Event("E6", "Stack laid down", K.ev(lambda c: K.placed(c, PAPERS, upright_deg=FLAT_DEG, support="table"),
                                        after="E5"),
          "after E5: flat (<= 10 deg) on the desk, still"),
    Event("E7", "Stack let go", e7, "after E6: no hand link on the stack for >= 0.2 s"),
    Event("E8", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E7"),
          "after E7: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -------------------------------------------------------------------------------------------------------
def check_press(ctx):
    """C2: the peak body force on the arm around the staple (ramp 133 -> 200 N, CHOICE 1), halved when the presser (the link
    with the most force in the 0.15 s before) is not a hand link (reading 4: the outcome counts, the manner does not)."""
    d = first_valid(ctx)
    r = K.check_force_cap(K.body_links(ctx), TOP, "E4", PRESS_FULL, PRESS_ZERO, what="body force on the stapler arm")(ctx)
    hand = bool(d and d["by_hand"])
    return ItemResult(r.score * (1.0 if hand else 0.5), {**r.evidence, "presser": d and d["presser"]},
                      r.note + (f" Pressed with {d['presser']}." if hand else
                                f" Pressed with {d and d['presser']}, not a hand: half credit."))


def check_time(ctx):
    """M3 (CHOICE 2): from the earlier movement onset of the two wrists before E1 to E8."""
    f1, fe = ctx.event("E1"), ctx.event("E8")
    ons = [o for o in (K.onset(ctx, s_, 0, f1) for s_ in SIDES) if o is not None]
    if fe is None or not ons:
        return ItemResult(0.0, {"end": fe}, "Not timed: " + ("E8 was not detected." if fe is None else "no onset."))
    fs = min(ons)
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole action took {dur:.1f} s (from the first wrist onset at {ctx.t[fs]:.2f} s to E8; full "
                      f"credit <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_smooth_carry(ctx):
    return K.check_smoothness(holder(ctx), ("E2", "E3"), what="the carry to the stapler")(ctx)


def check_path(ctx):
    return K.check_path_ratio(holder(ctx), "E1")(ctx)


def check_homes(ctx):
    r, l_ = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult((r.score + l_.score) / 2, {"R": r.evidence, "L": l_.evidence}, f"{r.note} {l_.note}")


def check_stapler_still(ctx):
    p, _ = K.obj_pose(ctx, STAPLER)
    d = float(np.linalg.norm(p[:, :2] - p[0, :2], axis=-1).max())
    return ItemResult(B.ramp(d, MOVE_FULL, MOVE_ZERO), {"moved_m": d},
                      f"The stapler moved at most {d * 100:.1f} cm over the episode (full credit <= "
                      f"{MOVE_FULL * 100:.0f} cm, 0 at {MOVE_ZERO * 100:.0f} cm).")


def check_hold(ctx):
    return K.check_predicate(lambda c: grasp(c, holder(c)), "E2", "E6", at="E1",
                             what="the holding hand's grasp on the stack")(ctx)


def check_held_at_staple(ctx):
    f = ctx.event("E4")
    ok = bool(held_any(ctx)[f])
    return ItemResult(float(ok), {"held": ok}, "A hand grasps the stack while it is stapled." if ok else
                      "No hand grasps the stack at the staple (it rested in the mouth on its own).")


def check_laid_down(ctx):
    f6 = ctx.event("E6")
    s = sc(ctx)
    h = grasp(ctx, holder(ctx)).holds
    idx = np.flatnonzero(h[:f6 + 1])
    if idx.size == 0:
        return ItemResult(0.0, {}, "The stack was not held before it came to rest on the desk.")
    f = int(idx[-1])
    p, _ = K.obj_pose(ctx, PAPERS)
    z = float(p[f, 2] - s.z_T)
    return ItemResult(float(z <= DROP_M), {"height_m": z, "frame": f},
                      f"The grasp ended at {ctx.fmt_t(f)} with the stack {z * 1000:.0f} mm over the desk (laid down if "
                      f"<= {DROP_M * 1000:.0f} mm).")


def check_once(ctx):
    n = len(drives(ctx))
    s = 1.0 if n == 1 else (0.5 if n == 2 else 0.0)
    return ItemResult(s, {"staples": n}, f"{n} staple drive(s) into the stack (full credit for exactly 1, half for 2).")


def end_flat_on_desk(ctx, f):
    return bool(K.tilt(ctx, PAPERS)[f] <= FLAT_DEG * DEG) and bool(K.touching(ctx, PAPERS, "table")[f])


def end_out(ctx, f):
    return bool(out_mask(ctx)[f])


def end_hands_off(ctx, f):
    return not bool(K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, PAPERS))[f])


def end_stapler(ctx, f):
    q = K.extra(ctx, f"{STAPLER}_q")
    open_ = q is None or float(q[f]) <= ARM_OPEN_DEG * DEG
    return open_ and bool(K.tilt(ctx, STAPLER)[f] <= FLAT_DEG * DEG)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"),
                        ("E5", "<", "E6"), ("E6", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3,
         check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility([PAPERS, STAPLER], reach=("R", ("onset", "E1"), "E1")), multiplier="progress"),
    Item("M5", "motion", "Holding wrist", "The stack is carried to the stapler in one smooth movement", 3,
         check_smooth_carry),
    Item("M6", "motion", "Both hands", "\"Both hands return to rest on your lap\"", 3, check_homes,
         gate=K.gate_event("E7", "stack let go"), gate_label="E7"),
    Item("M7", "motion", "Holding wrist", "The hand reaches toward the stack directly", 2, check_path),
    Item("M8", "motion", "Stapler", "\"The stapler stays where it stood\"", 2, check_stapler_still,
         gate=K.gate_event("E4", "stapled"), gate_label="E4"),
    # ---- Contact (30)
    Item("C1", "contact", "Holding hand", "The stack stays in the hand's grasp from lift to laying it down", 8,
         check_hold),
    Item("C2", "contact", "Pressing hand", "\"With the other hand, press down on the top of the stapler arm\": a firm "
                                             "press by a hand, not a blow", 5, check_press,
         gate=K.gate_event("E4", "stapled"), gate_label="E4"),
    Item("C3", "contact", "All links", "Only the hands touch the stack and the stapler; nothing else is touched", 7,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Holding hand", "\"Keep holding the stack\" while it is stapled", 5, check_held_at_staple,
         gate=K.gate_event("E4", "stapled"), gate_label="E4"),
    Item("C5", "contact", "Holding hand", "The stack is laid down on the desk, not dropped", 5, check_laid_down,
         gate=K.gate_event("E6", "stack laid down"), gate_label="E6"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Stack", "The stack is picked up by its edge", 6,
         K.check_event("E2", "Lifted in a grasp at {t}.", "Never lifted in a grasp (E2).")),
    Item("X2", "manipulation", "Stack", "Its top-left corner is slid into the stapler's mouth", 7,
         K.check_event("E3", "Corner in the throat at {t}.", "The corner never reached the throat while held (E3).")),
    Item("X3", "manipulation", "Stack", "The stack is stapled in its top-left corner", 15,
         K.check_event("E4", "Stapled in the top-left corner at {t}.", "No valid staple in the top-left corner (E4).")),
    Item("X4", "manipulation", "Stack", "\"Stapled once\"", 5, check_once,
         gate=K.gate_event("E4", "stapled"), gate_label="E4"),
    Item("X5", "manipulation", "Stack", "The stack is pulled out and laid flat on the desk", 6,
         K.check_event("E6", "Pulled out and laid down at {t}.", "Never pulled out and laid flat on the desk (E6).")),
    Item("X6", "manipulation", "Scene", "End state: stack flat on the desk, out of the stapler, hands off; stapler "
                                         "upright with its arm open", 6,
         K.check_end_state({"flat on the desk": end_flat_on_desk, "out of the stapler": end_out,
                            "hands off": end_hands_off, "stapler upright, arm open": end_stapler}),
         gate=K.gate_event("E7", "stack let go"), gate_label="E7"),
]


def build_rubric() -> Rubric:
    return Rubric(task="staple_papers", title="Staple a stack of papers", items=list(ITEMS), events=list(EVENTS))
