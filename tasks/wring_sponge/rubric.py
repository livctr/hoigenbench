"""wring_sponge rubric (ADL-064, DRAFT): source/rubric.md implemented on simulation logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The sponge is a 3D flex: its shape is read from the logged vertices
(extra/sponge_verts, 7 x 5 x 3, vertex k = (ix * ny + iy) * nz + iz): centre = vertex mean, volume = the hexahedron of
its 8 corner vertices, thickness axis = (+z face mean - -z face mean). Contacts with the flex are logged under the
entity "sponge". Water is not modelled: "wrung out" is the hand's squeeze over the basin (a stated proxy). Judgment
calls are marked # CHOICE and listed in source/rubric.md section 6. Chain policy: X3 (upright in the caddy at the end)
is the success criterion; X2 (wrung over the sink) stands alone; manner items score whenever their action happened.
CHOICE 2 (AUTHORING 14.1): either hand may do the job (the acting hand = the first to grasp the sponge); the right
hand the text names is the manner item C7. CHOICE 3 (AUTHORING 14 hole 7): E5 / X3 need the sponge carried into the
caddy (a hand on it within 0.3 s before its centre enters the basket).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
SP, CADDY, SINK = "sponge", "caddy", "table"

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as tv_remote / the kit): a grasp held >= 0.2 s
LIFT_M = 0.03                 # chosen (as drink_water E4): the centre >= 3 cm over its start, off the sink
WRING_RATIO = 0.65            # chosen: "squeezed" = volume <= 65 % of rest (a firm squeeze; ~42 N on this sponge)
WRING_HOLD_S = 0.3            # chosen: held >= 0.3 s
DEPTH_FULL, DEPTH_ZERO = 0.50, 0.65    # chosen: X4 full credit at <= 50 % volume (half the thickness), 0 at 65 %
SPRUNG_RATIO = 0.85           # chosen: "relaxes the grip so it springs back" (E5 needs >= 85 %)
END_RATIO = 0.90              # chosen: X6, sprung back to >= 90 % at the end
UPRIGHT_DEG = 30.0            # chosen: large faces within 30 deg of vertical (thickness axis within 30 deg of horizontal)
STILL_V, STILL_S = 0.01, 0.5  # chosen (the kit's STILL_V / STILL_S): centre speed <= 1 cm/s for 0.5 s
CYCLE_LO, CYCLE_HI = 0.75, 0.85        # chosen: a squeeze cycle = volume below 75 % then back above 85 %
TIME_FULL, TIME_ZERO = 12.0, 24.0      # estimate (one towel-wringing trial is limited to 10 s, Ishida et al. 2006
                                       # J Phys Ther Sci 18:43-47, V; pick up + place adds ~3-5 s, estimate) / chosen
FORCE_FULL, FORCE_ZERO = 200.0, 400.0  # estimate: summed hand normal force during the squeeze; 200 N ~ 40 % of a
                                       # healthy adult's ~470 N power grip (Massy-Westropp 2011, 47 kg, V-cit) / chosen
PLACE_FULL, PLACE_ZERO = 5.0, 15.0     # chosen: peak sponge-caddy force at the placement ("gently")
PUSH_FULL, PUSH_ZERO = 0.01, 0.05      # chosen (as the template): the sponge moves <= 1 cm before the grasp closes
OVER_MARGIN_M = 0.03          # chosen: "over the basin" = centre within 3 cm outside the basin outline counts as over
CARRY_FULL, CARRY_ZERO = 1.0, 0.8      # chosen: X5, fraction of lift -> caddy frames over the basin
GRIP_FRAC_FULL, GRIP_FRAC_ZERO = 0.95, 0.5   # chosen: C1, fraction of [E3, E5] in the grasp
CARRY_IN_S = 0.3              # chosen (CHOICE 3): carried in = a hand touches the sponge within
                              # 0.3 s before its centre enters the caddy's basket (a release <= ~0.44 m above it)
OBJ_TOUCH_N = K.OBJ_TOUCH_N   # chosen (kit default, drink_water CHOICE 10)


# ---- sponge geometry from the log ------------------------------------------------------------------------------------
def sc(ctx) -> dict:
    return K.obj_const(ctx, SP)


def verts(ctx) -> np.ndarray:
    def build():
        a = ctx.log.arrays.get(f"extra/{SP}_verts")
        if a is None:
            raise KeyError(f"log has no extra/{SP}_verts (the sponge's vertices)")
        return np.asarray(a, np.float64).reshape(ctx.T, -1, 3)
    return ctx.memo("A4.verts", build)


def hex_volume(c: np.ndarray) -> np.ndarray:
    """Volume of the hexahedron through 8 corners c[..., 8, 3] (order 4 ix + 2 iy + iz): 6 tetrahedra round the 0-7
    diagonal (exact for a parallelepiped)."""
    p0, p7 = c[..., 0, :], c[..., 7, :]
    ring = [1, 3, 2, 6, 4, 5]
    vol = 0.0
    for a, b in zip(ring, ring[1:] + ring[:1]):
        vol = vol + np.einsum("...i,...i->...", np.cross(c[..., a, :] - p0, c[..., b, :] - p0), p7 - p0) / 6.0
    return np.abs(vol)


def ratio(ctx) -> np.ndarray:
    return ctx.memo("A4.ratio", lambda: hex_volume(verts(ctx)[:, sc(ctx)["corners"]]) / float(sc(ctx)["rest_volume"]))


def centre(ctx) -> np.ndarray:
    return ctx.memo("A4.centre", lambda: verts(ctx).mean(axis=1))


def upright(ctx) -> np.ndarray:
    def build():
        V, f = verts(ctx), sc(ctx)["faces"]
        n = V[:, f["+z"]].mean(axis=1) - V[:, f["-z"]].mean(axis=1)
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        return np.abs(n[:, 2]) <= np.sin(UPRIGHT_DEG * DEG)
    return ctx.memo("A4.upright", build)


def still(ctx) -> np.ndarray:
    def build():
        v = np.zeros(ctx.T)
        c = centre(ctx)
        v[1:] = np.linalg.norm(np.diff(c, axis=0), axis=-1) * ctx.hz
        return B.held_for(v <= STILL_V, ctx.hz, STILL_S)
    return ctx.memo("A4.still", build)


def box_in(p: np.ndarray, box) -> np.ndarray:
    lo, hi = (np.asarray(v, float) for v in box)
    return np.all((p >= lo) & (p <= hi), axis=-1)


def in_caddy(ctx) -> np.ndarray:
    box = K.obj_const(ctx, CADDY)["regions"]["interior"]["box_world"]
    return box_in(centre(ctx), box)


def over_basin(ctx) -> np.ndarray:
    def build():
        poly = np.asarray(ctx.C["sink"]["basin"]["rim_polygon"], float)
        lo, hi = poly.min(axis=0) - OVER_MARGIN_M, poly.max(axis=0) + OVER_MARGIN_M
        c = centre(ctx)[:, :2]
        return np.all((c >= lo) & (c <= hi), axis=-1)
    return ctx.memo("A4.over", build)


def acting_side(ctx) -> str:
    """CHOICE 2 (AUTHORING 14.1): the acting hand = the hand whose grasp on the sponge first holds HOLD_S (R if
    neither ever does, or on a tie)."""
    def build():
        first = {}
        for side in ("R", "L"):
            f = B.first_held(K.grasped_by(ctx, side, SP).holds, ctx.hz, HOLD_S, 0)
            first[side] = np.inf if f is None else f
        return "L" if first["L"] < first["R"] else "R"
    return ctx.memo("Q5.acting", build)


def other_side(ctx) -> str:
    return "L" if acting_side(ctx) == "R" else "R"


def hand_links() -> list[str]:
    return K.hand("R").links + K.hand("L").links


def grasp(ctx):
    return K.grasped_by(ctx, acting_side(ctx), SP)


def touching_other(ctx) -> np.ndarray:
    """The sponge touches something other than hand links (the sink, the caddy, the body). CHOICE 2: either hand, or
    both (a two-handed squeeze), may squeeze it."""
    def build():
        hl = set(hand_links())
        others = [e for e in ctx.log.meta["entity_names"] if e != SP and e not in hl]
        return K.touching(ctx, SP, others, threshold=OBJ_TOUCH_N)
    return ctx.memo("A4.other", build)


def on_sink(ctx) -> np.ndarray:
    return K.touching(ctx, SP, SINK, threshold=OBJ_TOUCH_N)


def r_touch(ctx) -> np.ndarray:
    """A hand touches the sponge (CHOICE 2: either hand; the name is kept from the right-hand draft)."""
    return ctx.memo("Q5.hand_touch", lambda: K.touching(ctx, hand_links(), SP))


def carried_in(ctx) -> np.ndarray:
    """CHOICE 3 (hole 7): (T,) True over each stay of the centre in the caddy's basket that began with a hand on
    the sponge within CARRY_IN_S before (or at) the entry: set in, not tossed in."""
    def build():
        m, h = in_caddy(ctx), r_touch(ctx)
        out = np.zeros(ctx.T, bool)
        n = B.n_frames(CARRY_IN_S, ctx.hz)
        s0, e0 = B.runs(m)
        for a, b in zip(s0, e0):
            if h[max(0, a - n):a + 1].any():
                out[a:b] = True
        return out
    return ctx.memo("Q5.carried_in", build)


# ---- events --------------------------------------------------------------------------------------------------------
def lifted_held(ctx):
    z0 = centre(ctx)[0, 2]
    return (centre(ctx)[:, 2] >= z0 + LIFT_M) & ~on_sink(ctx) & grasp(ctx).holds


def wrung(ctx):
    """CHOICE 1: the squeeze proxy: volume <= 65 % while only right-hand links touch the sponge, over the basin, and
    lifted (pressing the sponge against the sink, or squeezing it over the counter / lap, is not wringing it out)."""
    z0 = centre(ctx)[0, 2]
    return (ratio(ctx) <= WRING_RATIO) & ~touching_other(ctx) & r_touch(ctx) & over_basin(ctx) & \
        (centre(ctx)[:, 2] >= z0 + LIFT_M)


def placed(ctx):
    return in_caddy(ctx) & upright(ctx) & K.touching(ctx, SP, CADDY, threshold=OBJ_TOUCH_N) & \
        (ratio(ctx) >= SPRUNG_RATIO) & still(ctx) & carried_in(ctx)


def e6(ctx):
    f = ctx.event("E5")
    if f is None:
        return None
    m = ~r_touch(ctx) & in_caddy(ctx) & upright(ctx)
    return B.first_held(m, ctx.hz, HOLD_S, f + 1)


EVENTS = [
    Event("E1", "Hand up", K.ev(lambda c: K.link_pose(c, K.hand(acting_side(c)).palm)[0][:, 2] > K.table_top(c)),
          "the acting hand's wrist z > counter top (CHOICE 2: the acting hand = the first to grasp the sponge)"),
    Event("E2", "A hand grasps the sponge", K.ev(lambda c: grasp(c).holds, hold_s=HOLD_S),
          "the acting hand's thumb (or palm) opposing >= 2 long fingers across the sponge, held >= 0.2 s (CHOICE 2)"),
    Event("E3", "Sponge lifted", K.ev(lifted_held, after="E2"),
          "after E2: centre >= 3 cm over its start, off the sink, in the grasp"),
    Event("E4", "Sponge wrung over the sink", K.ev(wrung, after="E3", hold_s=WRING_HOLD_S),
          "after E3: volume <= 65 % with only hand links on it (either or both hands: CHOICE 2), centre over the basin, "
          "lifted, held 0.3 s"),
    Event("E5", "Sponge upright in the caddy", K.ev(placed, after="E4"),
          "after E4: centre in the caddy's basket, carried in (a hand on it within 0.3 s before it entered: CHOICE 3), "
          "large faces within 30 deg of vertical, on the caddy, volume >= 85 %, still 0.5 s"),
    Event("E6", "Sponge released", e6, "after E5: no hand contact for >= 0.2 s, still upright in the caddy"),
    Event("E7", "Hand home", K.ev(lambda c: K.home_mask(c, acting_side(c)), after="E6"),
          "after E6: the acting hand's wrist within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks --------------------------------------------------------------------------------------------------------
def check_m8(ctx):
    f = ctx.event("E2")
    if f is None:
        return ItemResult(0.0, {}, "No grasp (E2 not detected).")
    c = centre(ctx)
    d = float(np.linalg.norm(c[:f + 1, :2] - c[0, :2], axis=-1).max())
    return ItemResult(B.ramp(d, PUSH_FULL, PUSH_ZERO), {"moved_m": d},
                      f"Before the grasp closed the sponge moved {d * 100:.1f} cm (full credit <= {PUSH_FULL * 100:.0f} "
                      f"cm, 0 at {PUSH_ZERO * 100:.0f} cm).")


def check_c1(ctx):
    sl = ctx.window("E3", "E5")
    if sl is None:
        return ItemResult(0.0, {}, "Never carried from the lift to the caddy (E3 or E5 missing).")
    fr = float((K.grasped_by(ctx, "R", SP).holds | K.grasped_by(ctx, "L", SP).holds)[sl].mean())
    return ItemResult(B.ramp(-fr, -GRIP_FRAC_FULL, -GRIP_FRAC_ZERO), {"grasp_frac": fr},
                      f"From the lift to the caddy a hand's grasp holds on {fr:.0%} of frames (full credit >= "
                      f"{GRIP_FRAC_FULL:.0%}, 0 at {GRIP_FRAC_ZERO:.0%}).")


def squeeze_window(ctx):
    f = ctx.event("E4")
    if f is None:
        return None
    m = ratio(ctx) <= CYCLE_LO
    s0, e0 = B.runs(m)
    for a, b in zip(s0, e0):
        if a <= f < b:
            return slice(int(a), int(b))
    return slice(f, f + 1)


def check_c2(ctx):
    sl = squeeze_window(ctx)
    if sl is None:
        return ItemResult(0.0, {}, "No squeeze over the sink (E4 not detected).")
    F = K.force(ctx, hand_links(), SP)[sl]
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, FORCE_FULL, FORCE_ZERO), {"peak_N": pk},
                      f"Peak summed hand force on the sponge during the squeeze: {pk:.0f} N (full credit <= "
                      f"{FORCE_FULL:.0f} N, ~40 % of an adult's power grip; 0 at {FORCE_ZERO:.0f} N).")


def check_c5(ctx):
    return K.check_force_cap(SP, CADDY, "E5", PLACE_FULL, PLACE_ZERO, window_s=0.5,
                             what="sponge-caddy force at the placement")(ctx)


def n_cycles(ctx) -> int:
    r = ratio(ctx)
    n, low = 0, False
    for x in r:
        if not low and x <= CYCLE_LO:
            low = True
        elif low and x >= CYCLE_HI:
            low, n = False, n + 1
    return n + (1 if low else 0)


def check_c6(ctx):
    n = n_cycles(ctx)
    sc_ = 1.0 if 1 <= n <= 3 else (0.5 if n <= 5 else 0.0)
    return ItemResult(sc_, {"cycles": n}, f"{n} squeeze cycle(s) (volume below {CYCLE_LO:.0%} and back above "
                      f"{CYCLE_HI:.0%}); 1-3 is normal, 4-5 half, more 0.")


def check_x4(ctx):
    sl = squeeze_window(ctx)
    if sl is None:
        return ItemResult(0.0, {}, "No squeeze over the sink (E4 not detected).")
    mn = float(ratio(ctx)[sl].min())
    return ItemResult(B.ramp(mn, DEPTH_FULL, DEPTH_ZERO), {"min_volume_ratio": mn},
                      f"Deepest squeeze over the sink: {mn:.0%} of the sponge's volume (full credit <= "
                      f"{DEPTH_FULL:.0%}, 0 at {DEPTH_ZERO:.0%}; the water a real sponge loses grows with the squeeze).")


def check_x5(ctx):
    sl = ctx.window("E3", "E5")
    if sl is None:
        return ItemResult(0.0, {}, "Never carried from the lift to the caddy.")
    fr = float(over_basin(ctx)[sl].mean())
    return ItemResult(B.ramp(-fr, -CARRY_FULL, -CARRY_ZERO), {"over_frac": fr},
                      f"While wet in the hand the sponge stayed over the basin on {fr:.0%} of frames (full credit 100 %, "
                      f"0 at {CARRY_ZERO:.0%}).")


def check_x3(ctx):
    f = ctx.T - 1
    ok = {"in the caddy": bool(in_caddy(ctx)[f]), "upright": bool(upright(ctx)[f]),
          "on the caddy": bool(K.touching(ctx, SP, CADDY, threshold=OBJ_TOUCH_N)[f]),
          "hands off": not bool(K.touching(ctx, K.body_links(ctx), SP)[f]),
          "carried in": bool(carried_in(ctx)[f])}                     # CHOICE 3
    good = all(ok.values())
    return ItemResult(float(good), ok, "At the end the sponge stands upright in the caddy, released." if good else
                      "At the end the sponge is not upright in the caddy and released: failing " +
                      ", ".join(k for k, v in ok.items() if not v) + ".")


def end_sprung(ctx, f):
    return bool(ratio(ctx)[f] >= END_RATIO)


def end_in_caddy(ctx, f):
    return bool(in_caddy(ctx)[f])


def end_hands_off(ctx, f):
    return not bool(K.touching(ctx, K.body_links(ctx), SP)[f])


ALLOWED = {**K.ALLOWED_SEATED, "hands": [SP, CADDY, SINK]}        # CHOICE 2 (was R_hand only)


def check_m5(ctx):
    return K.check_plausibility([SP, CADDY], reach=(acting_side(ctx), ("onset", "E2"), "E2"))(ctx)


# CHOICE 2: the side-specific kit checks follow the acting hand (M3 judges the other hand)
def check_m3(ctx):
    return K.check_idle_hand(other_side(ctx))(ctx)


def check_m4(ctx):
    return K.check_time_band(("onset", acting_side(ctx), "E2"), "E7", TIME_FULL, TIME_ZERO)(ctx)


def check_m6(ctx):
    return K.check_path_ratio(acting_side(ctx), "E2")(ctx)


def check_m7(ctx):
    return K.check_home(acting_side(ctx))(ctx)


def check_c7(ctx):
    """CHOICE 2 (AUTHORING 14.1): the hand the text names (right) does the job: manner, never gates."""
    side = acting_side(ctx)
    return ItemResult(1.0 if side == "R" else 0.0, {"acting_side": side},
                      "The right hand (the one the text names) picks up, wrings and places the sponge." if side == "R"
                      else "The left hand does the job; the text names the right hand (manner only: CHOICE 2).")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
                        ("E6", "<", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Other hand", "\"The left hand stays resting on the lap\" (the hand that does not act: "
         "CHOICE 2)", 3, check_m3, gate=K.gate_event("E3", "sponge lifted"), gate_label="E3"),
    Item("M4", "motion", "Body", "The whole action takes a person-like time", 3, check_m4),
    Item("M5", "motion", "Body", "Physically plausible human motion", 5, check_m5, multiplier="progress"),
    Item("M6", "motion", "Acting wrist", "The hand \"reaches down into the basin\" to the sponge", 2, check_m6),
    Item("M7", "motion", "Acting hand", "The hand \"returns to the lap\"", 3, check_m7,
         gate=K.gate_event("E6", "sponge released"), gate_label="E6"),
    Item("M8", "motion", "Sponge", "The sponge is picked up without pushing it around first", 2, check_m8,
         gate=K.gate_event("E2", "sponge grasped"), gate_label="E2"),
    # ---- Contact (30)
    Item("C1", "contact", "Hand", "The sponge is held in a hand from the lift to the caddy", 6, check_c1),
    Item("C7", "contact", "R hand", "The right hand (the hand the text names) does the job (CHOICE 2)", 2, check_c7,
         gate=K.gate_event("E2", "sponge grasped"), gate_label="E2"),
    Item("C2", "contact", "R hand", "The squeeze uses a person-like force", 6, check_c2),
    Item("C3", "contact", "All links", "Only the hands touch the sponge, and nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Hand", "The hand \"lets go\" of the sponge in the caddy", 4,
         K.check_event("E6", "Released upright in the caddy at {t}.", "Never released in the caddy (E6 not detected).")),
    Item("C5", "contact", "Sponge", "The sponge is set in the caddy \"gently\"", 3, check_c5),
    Item("C6", "contact", "Hand", "The sponge is squeezed \"once or a few times\"", 3, check_c6,
         gate=K.gate_event("E4", "sponge wrung"), gate_label="E4"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Sponge", "A hand picks the sponge up", 7,
         K.check_event("E3", "Lifted in a hand's grasp at {t}.", "Never lifted in a grasp (E3 not detected).")),
    Item("X2", "manipulation", "Sponge", "The sponge is wrung out over the sink (squeeze proxy)", 12,
         K.check_event("E4", "Squeezed to <= 65 % of its volume by the hand(s) over the basin at {t}.",
                       "Never squeezed over the basin by the hand alone (E4 not detected).")),
    Item("X3", "manipulation", "Sponge", "End state: the sponge stands upright in the caddy", 14, check_x3),
    Item("X4", "manipulation", "Sponge", "The squeeze is deep enough to wring the sponge", 6, check_x4,
         gate=K.gate_event("E4", "sponge wrung"), gate_label="E4"),
    Item("X5", "manipulation", "Sponge", "The wet sponge is kept over the sink until it is in the caddy", 3, check_x5,
         gate=K.gate_item("X1", what="lifted by a hand"), gate_label="X1"),
    Item("X6", "manipulation", "Scene", "End state: sprung back, in the caddy, hands off", 3,
         K.check_end_state({"sprung back": end_sprung, "in the caddy": end_in_caddy, "hands off": end_hands_off}),
         gate=K.gate_item("X1", what="lifted by a hand"), gate_label="X1"),
]


def build_rubric() -> Rubric:
    return Rubric(task="wring_sponge", title="Wring out a sponge and put it in the caddy", items=list(ITEMS),
                  events=list(EVENTS))
