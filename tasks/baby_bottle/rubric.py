"""Rubric for ADL-027 "Assemble a baby bottle" (tasks/baby_bottle; source/rubric.md is the spec). Seated: one hand
holds the bottle, the other turns the collar ring (nipple pre-seated, started finger-loose) one turn clockwise until it
is tight, then picks up the snap cap and presses it onto the ring until it snaps. Built on hoigenbench.taskkit (K).

100 = Motion 25 + Contact 30 + Manipulation 45. Success criterion (ADL): ring tight (X2) and cap on (X4). The thread
state is the logged extra/bottle_ring_phi re-checked every frame against the ring's pose relative to the bottle
(height on the helix and twist about the axis); the snap is judged from the cap's pose on the ring (height, alignment)
and the logged finger spread. Which hand does what is manner (C1 / C2); the chain accepts either hand. Hygiene items
take the progress multiplier; the return and the end state are gated, so doing nothing scores 0.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
BOTTLE, RING, CAP = "bottle", "bottle_ring", "bottle_cap"

# ---- thresholds (source/rubric.md section 5) -----------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp "held" for >= 0.2 s
PHI_TOL = 15 * DEG            # chosen: logged thread angle vs the angle from the ring's pose (helix compliance 0.17 mm
                              # per 10 N = 15 deg of pitch: rig measurement, source/feasibility.md 2.1)
XY_TOL_M = 0.002              # chosen: the ring's axis within 2 mm of the bottle's (it rides on the bottle's joints)
TURN_START = 30 * DEG         # chosen: "turning began" = the ring 30 deg nearer tight than at the start
TIGHT = 2 * DEG               # chosen: "tight" = within 2 deg of the seat (the seat is a hard stop; text reading 2)
NEAR_TURN_S, NEAR_TIGHT_S = 1.0, 0.5   # chosen: a hand touched the ring within this before the turn / tight frame
LIFT_CAP_M = 0.02             # chosen: the cap lifted 2 cm off the table in a grasp (its rim sits on the table)
SNAP_DZ_M = 0.001             # chosen: cap within 1 mm of its snapped height on the ring (unsnapped rests >= 1.5 mm up)
SNAP_TILT = 6 * DEG           # chosen: cap axis within 6 deg of the ring's
SNAP_XY_M = 0.0015            # chosen: cap centred on the ring within 1.5 mm
FINGERS_BACK = 5 * DEG        # chosen: the cap's skirt fingers spread <= 5 deg (rig: 1.5-2.4 deg preload when snapped)
SNAP_HOLD_S = 0.5             # chosen: the snapped pose held 0.5 s
RELEASE_S = 0.2               # chosen (the kit's HOLD_S): the hands have let go of the cap after 0.2 s off it
PRESS_NEAR_S = 0.3            # chosen: a hand on the cap within 0.3 s before the snap
UPRIGHT = 15 * DEG            # chosen (as the template): bottle upright = axis within 15 deg of vertical
TIME_FULL, TIME_ZERO = 30.0, 60.0      # chosen (estimate: a person assembles a bottle in ~10-20 s; no timed study found)
PRESS_FULL, PRESS_ZERO = 25.0, 50.0    # chosen: peak hand force on the cap at the snap (rig: the snap needs 7-14 N)
BACKTURN_FULL, BACKTURN_ZERO = 10 * DEG, 45 * DEG   # chosen: the ring unscrewed back while being tightened
PUSH_FULL, PUSH_ZERO = 0.02, 0.06      # chosen: the bottle slid or knocked <= 2 cm while no hand grasps it
TURN_GRIP_FULL, TURN_GRIP_ZERO = 0.9, 0.5   # chosen: share of turning frames with a thumb-opposed fingertip grip on the ring
HOLD_FULL, HOLD_ZERO = 0.9, 0.5        # chosen: share of the turning phase with the bottle held
CARRY_FULL, CARRY_ZERO = 0.7, 0.3      # chosen: share of [E5, E6] with the cap in a grasp (the press may be one digit)

HANDS = ("R", "L")
ALLOWED = {**K.ALLOWED_SEATED, "hands": [BOTTLE, RING, CAP, "table:top"]}


# ---- scene ---------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        ob = C["objects"]
        th = ob[BOTTLE]["thread"]
        self.pitch = float(th["pitch"])
        self.rim_z = float(th["rim_z"])
        self.phi_total = float(th["phi_total_deg"]) * DEG
        sn = ob[CAP]["snap"]
        self.cap_z = float(sn["cap_z_in_ring"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hand_links() -> list[str]:
    return list(K.hand("R").links) + list(K.hand("L").links)


def near_before(mask: np.ndarray, n: int) -> np.ndarray:
    """(T,) mask true at some frame in [i - n, i]."""
    c = np.concatenate([[0], np.cumsum(mask.astype(int))])
    i = np.arange(len(mask))
    return (c[i + 1] - c[np.maximum(i - n, 0)]) > 0


def holds_forward(mask: np.ndarray, n: int) -> np.ndarray:
    """(T,) mask true on every frame of [i, i + n] (frames past the end count as false)."""
    c = np.concatenate([[0], np.cumsum(mask.astype(int))])
    i = np.arange(len(mask))
    j = i + n + 1
    ok = j <= len(mask)
    out = np.zeros(len(mask), bool)
    out[ok] = (c[j[ok]] - c[i[ok]]) == n + 1
    return out


def thread(ctx) -> dict:
    """phi (logged, rad), phi_pose (from the ring's height on the helix), valid (both agree, ring coaxial, twist
    consistent), tight, hand_on (any hand touches the ring)."""
    def build():
        s = sc(ctx)
        T = ctx.T
        phi = K.extra(ctx, f"{BOTTLE}_ring_phi")
        phi = np.full(T, np.nan) if phi is None else np.asarray(phi, float).reshape(T)
        pb, qb = K.obj_pose(ctx, BOTTLE)
        pr, qr = K.obj_pose(ctx, RING)
        rel = _qinvrot(qb, pr - pb)
        phi_pose = (rel[:, 2] - s.rim_z) * 2 * np.pi / s.pitch
        qrel = _qmul(_qconj(qb), qr)
        yaw = np.unwrap(2 * np.arctan2(qrel[:, 3], qrel[:, 0]))
        twist_ok = np.abs((yaw - yaw[0]) - (phi - phi[0])) <= PHI_TOL      # the hinge turns the ring by +phi about z
        valid = (np.abs(phi_pose - phi) <= PHI_TOL) & (np.hypot(rel[:, 0], rel[:, 1]) <= XY_TOL_M) & twist_ok
        valid &= np.isfinite(phi)
        hand_on = K.touching(ctx, hand_links(), K.obj_entities(ctx, RING))
        tight = valid & (phi <= TIGHT)
        return {"phi": phi, "phi_pose": phi_pose, "valid": valid, "tight": tight, "hand_on": hand_on}
    return ctx.memo("thread", build)


def _qconj(q):
    q = np.asarray(q, float)
    return q * np.array([1, -1, -1, -1.0])


def _qmul(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def _qinvrot(q, v):
    v = np.asarray(v, float)
    vq = np.concatenate([np.zeros(v.shape[:-1] + (1,)), v], axis=-1)
    return _qmul(_qmul(_qconj(q), vq), q)[..., 1:]


def cap_snapped(ctx) -> np.ndarray:
    """(T,) the cap at its snapped pose on the ring: height within 1 mm, centred within 1.5 mm, axis within 6 deg, and
    the skirt fingers back (logged spread <= 5 deg)."""
    def build():
        s = sc(ctx)
        pr, qr = K.obj_pose(ctx, RING)
        pc, qc = K.obj_pose(ctx, CAP)
        rel = _qinvrot(qr, pc - pr)
        zr = _qinvrot(qr, _qinvrot(_qconj(qc), np.broadcast_to([0, 0, 1.0], pc.shape)))   # cap axis in the ring frame
        tilt = np.arccos(np.clip(zr[:, 2], -1, 1))
        ok = (np.abs(rel[:, 2] - s.cap_z) <= SNAP_DZ_M) & (np.hypot(rel[:, 0], rel[:, 1]) <= SNAP_XY_M) & (tilt <= SNAP_TILT)
        fq = ctx.log.arrays.get(f"extra/{CAP}_finger_q")
        if fq is None:
            return np.zeros(ctx.T, bool)
        fq = np.asarray(fq, float).reshape(ctx.T, -1)
        return ok & (fq.max(axis=1) <= FINGERS_BACK)
    return ctx.memo("cap_snapped", build)


def held_by_any(ctx, obj: str) -> np.ndarray:
    return ctx.memo(("held_any", obj), lambda: K.grasped_by(ctx, "R", obj).holds | K.grasped_by(ctx, "L", obj).holds)


def cap_lifted(ctx) -> np.ndarray:
    return ctx.memo("cap_lifted", lambda: K.held_lifted(ctx, "R", CAP, LIFT_CAP_M).holds
                    | K.held_lifted(ctx, "L", CAP, LIFT_CAP_M).holds)


def touch_any(ctx) -> np.ndarray:
    ents = [e for o in (BOTTLE, RING, CAP) for e in K.obj_entities(ctx, o)]
    return ctx.memo("touch_any", lambda: K.touching(ctx, hand_links(), ents))


# ---- events --------------------------------------------------------------------------------------------------------
def e3(ctx):
    th = thread(ctx)
    phi0 = th["phi"][0]
    if not np.isfinite(phi0):
        return None
    m = th["valid"] & (th["phi"] <= phi0 - TURN_START) & near_before(th["hand_on"], B.n_frames(NEAR_TURN_S, ctx.hz))
    return B.first_true(m, 0)


def e4(ctx):
    th = thread(ctx)
    m = th["tight"] & near_before(th["hand_on"], B.n_frames(NEAR_TIGHT_S, ctx.hz))
    return B.first_true(m, B.after(ctx.event("E3")))


def e6(ctx):
    # searched from the start, not after E5: the outcome never hangs on how the cap was carried (AUTHORING 14 #5)
    s = 0
    cap_ents = K.obj_entities(ctx, CAP)
    hand_cap = K.touching(ctx, hand_links(), cap_ents)
    m = holds_forward(cap_snapped(ctx), B.n_frames(SNAP_HOLD_S, ctx.hz)) & \
        near_before(hand_cap, B.n_frames(PRESS_NEAR_S, ctx.hz))
    return B.first_true(m, s)


def e7(ctx):
    f = ctx.event("E6")
    return None if f is None else B.first_held(~touch_any(ctx), ctx.hz, HOLD_S, f + 1)


EVENTS = [
    Event("E1", "A hand up", K.ev(lambda c: np.maximum(K.link_pose(c, K.hand("R").palm)[0][:, 2],
                                                       K.link_pose(c, K.hand("L").palm)[0][:, 2]) > K.table_top(c)),
          "either palm above the table top"),
    Event("E2", "Bottle held", K.ev(lambda c: held_by_any(c, BOTTLE), hold_s=HOLD_S),
          "a hand grasps the bottle (thumb opposing >= 2 long fingers) for >= 0.2 s"),
    Event("E3", "Ring turning", e3, "the ring 30 deg nearer tight than at the start (thread angle re-checked from its "
          "pose), a hand on the ring within 1 s before"),
    Event("E4", "Ring tight", e4, "after E3: the ring within 2 deg of its seat (re-checked), a hand on it within 0.5 s"),
    Event("E5", "Cap lifted", K.ev(cap_lifted, hold_s=0.1), "a hand alone holds the cap >= 2 cm up, off the table, 0.1 s"),
    Event("E6", "Cap snapped on", e6, "the cap at its snapped pose on the ring with its fingers back, held "
          "0.5 s, a hand on the cap within 0.3 s before"),
    Event("E7", "Hands off", e7, "after E6: no hand touches the bottle, ring or cap for >= 0.2 s"),
    Event("E8", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E7"),
          "after E7: both wrists within 5 cm and 30 deg of their start pose, stationary"),
]


# ---- task-specific checks ------------------------------------------------------------------------------------------
def check_turned(ctx):
    th = thread(ctx)
    s = sc(ctx)
    phi0 = th["phi"][0]
    v = th["valid"] & near_before(th["hand_on"], B.n_frames(NEAR_TURN_S, ctx.hz))
    if not np.isfinite(phi0) or not v.any():
        return ItemResult(0.0, {}, "The ring was never turned by hand (no valid thread angle with a hand on the ring).")
    pp = th["phi_pose"]                   # the turn is measured from the ring's pose (a logged angle alone earns nothing)
    turned = float(max(0.0, pp[0] - np.nanmin(pp[v])))
    frac = min(1.0, turned / max(s.phi_total, 1e-9))
    return ItemResult(frac, {"turned_deg": turned / DEG},
                      f"The ring was turned {turned / DEG:.0f} deg toward tight of the {s.phi_total / DEG:.0f} deg "
                      f"from finger-loose (score = the fraction).")


def check_hold_bottle(ctx):
    sl = ctx.window("E3", "E4")
    if sl is None:
        return ItemResult(0.0, {}, "No turning phase to judge (E3 or E4 not detected).")
    fr = B.frac(K.grasped_by(ctx, "L", BOTTLE).holds[sl])
    return ItemResult(B.ramp(-fr, -HOLD_FULL, -HOLD_ZERO), {"held_frac": fr},
                      f"The left hand holds the bottle on {fr:.0%} of the turning phase (full credit >= "
                      f"{HOLD_FULL:.0%}, 0 at {HOLD_ZERO:.0%}).")


def check_turn_grip(ctx):
    th = thread(ctx)
    sl = ctx.window("E3", "E4")
    if sl is None:
        return ItemResult(0.0, {}, "No turning phase to judge (E3 or E4 not detected).")
    phi = th["phi"]
    dphi = np.diff(phi, prepend=phi[0])
    turning = th["valid"] & (dphi < -0.2 * DEG)
    turning[: sl.start] = False
    turning[sl.stop:] = False
    if not turning.any():
        return ItemResult(0.0, {}, "No frames with the ring turning toward tight.")
    g = K.grasped_by(ctx, "R", RING, min_fingers=1).holds
    fr = float(g[turning].mean())
    return ItemResult(B.ramp(-fr, -TURN_GRIP_FULL, -TURN_GRIP_ZERO), {"grip_frac": fr},
                      f"While the ring turns, the right thumb opposes a long finger on it on {fr:.0%} of frames "
                      f"(full credit >= {TURN_GRIP_FULL:.0%}, 0 at {TURN_GRIP_ZERO:.0%}).")


def check_backturn(ctx):
    th = thread(ctx)
    sl = ctx.window("E3", "E4")
    if sl is None:
        return ItemResult(0.0, {}, "No turning phase to judge (E3 or E4 not detected).")
    phi = th["phi"][sl]
    phi = phi[th["valid"][sl]]
    if phi.size == 0:
        return ItemResult(0.0, {}, "No valid thread angle in the turning phase.")
    back = float(np.max(phi - np.minimum.accumulate(phi)))
    return ItemResult(B.ramp(back, BACKTURN_FULL, BACKTURN_ZERO), {"backturn_deg": back / DEG},
                      f"Largest unscrewing back-turn while tightening: {back / DEG:.0f} deg (full credit <= "
                      f"{BACKTURN_FULL / DEG:.0f}, 0 at {BACKTURN_ZERO / DEG:.0f}: a regrip should not turn the ring back).")


def check_carry(ctx):
    sl = ctx.window("E5", "E6")
    if sl is None:
        return ItemResult(0.0, {}, "No cap carry to judge (E5 or E6 not detected).")
    fr = B.frac(held_by_any(ctx, CAP)[sl])
    return ItemResult(B.ramp(-fr, -CARRY_FULL, -CARRY_ZERO), {"held_frac": fr},
                      f"The cap is held in a grasp on {fr:.0%} of frames from lift to snap (full credit >= "
                      f"{CARRY_FULL:.0%}, 0 at {CARRY_ZERO:.0%}).")


def check_no_push(ctx):
    """AUTHORING s.14 hole 10 (source/rubric.md, changes): the bottle's base displacement on
    the table is accumulated only on frames when no hand grasps it (knocked or slid), as a running VECTOR sum (a
    there-and-back slide still counts its farthest point; logging noise does not add up, s.14 hole 3), so lifting or
    carrying it in the holding hand while the ring is turned is not 'pushed around'."""
    p, _ = K.obj_pose(ctx, BOTTLE)
    f = ctx.event("E7")
    end = ctx.T if f is None else f + 1
    held = held_by_any(ctx, BOTTLE)[:end]
    held = held | np.r_[False, held[:-1]]            # the frame a grasp ends still belongs to the carry
    d = np.diff(p[:end, :2], axis=0, prepend=p[:1, :2])
    run = np.cumsum(d * (~held)[:, None], axis=0)
    dist = float(np.linalg.norm(run, axis=1).max()) if end else 0.0
    return ItemResult(B.ramp(dist, PUSH_FULL, PUSH_ZERO), {"pushed_m": dist},
                      f"The bottle was pushed or knocked {dist * 100:.1f} cm across the table while no hand held it "
                      f"(full credit <= {PUSH_FULL * 100:.0f} cm, 0 at {PUSH_ZERO * 100:.0f} cm; carrying it in the hand "
                      f"does not count).")


def net_press(ctx) -> np.ndarray:
    """(T,) the NET downward force of the hands on the cap (N): sum over contact records of force x the record's normal
    pointing out of the cap, z component (a squeeze on the cap's sides nets ~0; AUTHORING 14 #2)."""
    def build():
        ct = ctx.ct
        cap_ent = K.obj_entities(ctx, CAP)[0]
        idx = ct.records(hand_links(), K.obj_entities(ctx, CAP))
        if len(idx) == 0:
            return np.zeros(ctx.T)
        n_out = ct.outward_normal(idx, cap_ent)
        return np.bincount(ct.frame[idx], weights=ct.force_[idx] * n_out[:, 2], minlength=ctx.T)[:ctx.T]
    return ctx.memo("net_press", build)


def check_press(ctx):
    f = ctx.event("E6")
    if f is None:
        return ItemResult(0.0, {}, "No snap to judge (E6 not detected).")
    nw = B.n_frames(PRESS_NEAR_S, ctx.hz)
    # AUTHORING 14 hole 21 (at the window's END): a fast push snaps the cap early in its force ramp, so
    # its overshoot comes AFTER the snap; the window runs on to the hands' let-go of the cap (no hand for RELEASE_S),
    # capped at E7.
    free = ~K.touching(ctx, hand_links(), K.obj_entities(ctx, CAP))
    g = B.first_held(free, ctx.hz, RELEASE_S, f)
    g = ctx.T - 1 if g is None else int(g)
    f7 = ctx.event("E7")
    g = min(g, f7) if f7 is not None else g
    pk = float(max(0.0, net_press(ctx)[max(0, f - nw):g + 1].max()))
    return ItemResult(B.ramp(pk, PRESS_FULL, PRESS_ZERO), {"peak_N": pk},
                      f"Peak net downward hand force on the cap from {PRESS_NEAR_S:.1f} s before the snap to the let-go: {pk:.1f} N "
                      f"(full credit <= {PRESS_FULL:g} N, 0 at {PRESS_ZERO:g} N; the snap needs ~7-14 N).")


def end_tight(ctx, f):
    return bool(thread(ctx)["tight"][f])


def end_cap(ctx, f):
    return bool(cap_snapped(ctx)[f])


def end_upright(ctx, f):
    return bool(K.tilt(ctx, BOTTLE)[f] <= UPRIGHT) and bool(K.touching(ctx, K.obj_entities(ctx, BOTTLE), "table")[f])


def end_hands_off(ctx, f):
    return not bool(touch_any(ctx)[f])


GATE_E3 = K.gate_event("E3", "ring turning")
GATE_E6 = K.gate_event("E6", "cap snapped on")
GATE_E7 = K.gate_event("E7", "hands off")

ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order (ring tightened, then the cap)", 6,
         K.check_order([("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
                        ("E6", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole assembly takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E3"), "E8", TIME_FULL, TIME_ZERO, what="the assembly")),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6,
         K.check_plausibility([BOTTLE, RING, CAP], reach=("R", ("onset", "E3"), "E3")), multiplier="progress"),
    Item("M5", "motion", "R wrist", "The cap is carried over the bottle in one smooth movement", 2,
         K.check_smoothness("R", ("E5", "E6"), what="the cap carry")),
    Item("M6", "motion", "R hand", "The right hand \"returns to the thighs\"", 2, K.check_home("R"),
         gate=GATE_E7, gate_label="E7"),
    Item("M7", "motion", "L hand", "The left hand \"returns to the thighs\"", 2, K.check_home("L"),
         gate=GATE_E7, gate_label="E7"),
    Item("M8", "motion", "R hand", "The regrips do not turn the ring back (\"turn, loosen, turn back, grip again\")", 2,
         check_backturn, gate=GATE_E3, gate_label="E3"),
    # ---- Contact (30)
    Item("C1", "contact", "L hand", "The left hand holds the bottle while the ring is turned", 6, check_hold_bottle),
    Item("C2", "contact", "R hand", "The right hand turns the ring with the fingertips (thumb opposing a finger)", 5,
         check_turn_grip),
    Item("C3", "contact", "All links", "Only the hands touch the bottle, ring and cap, and nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Hand", "The cap is pressed on with a person-like force", 5, check_press),
    Item("C5", "contact", "Hand", "The cap is carried in the fingertips", 4, check_carry),
    Item("C6", "contact", "Bottle", "The bottle is not pushed around the table", 4, check_no_push,
         gate=GATE_E3, gate_label="E3"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Ring", "The ring is turned down its thread", 6, check_turned),
    Item("X2", "manipulation", "Ring", "The ring is tight (screwed home)", 14,
         K.check_event("E4", "Ring tight at {t}.", "The ring never reached its seat by hand (E4).")),
    Item("X3", "manipulation", "Cap", "The cap is picked up", 5,
         K.check_event("E5", "Cap lifted at {t}.", "The cap was never lifted in a grasp (E5).")),
    Item("X4", "manipulation", "Cap", "The cap is snapped onto the ring", 12,
         K.check_event("E6", "Cap snapped on at {t}.", "The cap never snapped onto the ring by a press (E6).")),
    Item("X5", "manipulation", "Scene", "End state: ring tight, cap on, bottle upright on the table, hands off", 8,
         K.check_end_state({"ring tight": end_tight, "cap on": end_cap, "bottle upright on the table": end_upright,
                            "hands off": end_hands_off}),
         gate=GATE_E6, gate_label="E6"),
]


def build_rubric() -> Rubric:
    return Rubric(task="baby_bottle", title="Assemble a baby bottle", items=list(ITEMS), events=list(EVENTS))
