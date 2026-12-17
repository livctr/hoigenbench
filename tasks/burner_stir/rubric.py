"""burner_stir rubric (ADL-054 "Turn down the burner and stir a pot"; DRAFT): tasks/burner_stir/
source/rubric.md on simulation logs, built on hoigenbench.taskkit.rubric (K).

100 = Motion 25 + Contact 30 + Manipulation 45. Chain policy: the two success-criterion cores stand alone: X1 "burner on
low" (the knob's angle, turned there by a hand) and X3 "soup stirred" (net circuits of the spoon's bowl in the pot below
the soup level, the spoon in a grasp). The spoon's return (E8 / E9) is searched after the last stirring frame, or after
the lift when there was no stirring. Manner items (knob grip, pace, gentle stirring, hot pot, named hand) never gate an
event. Either hand may do each phase (AUTHORING 14.1); C6 scores the hand the text names.
Judgment calls (numbering = text.md "Ambiguities and readings"): see source/rubric.md section 6.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
KNOB, POT, SPOON, REST, TOP = "knob", "pot", "spoon", "rest", "cooktop"
CUBES = [f"ball_{k}" for k in range(1, 7)]                 # chosen: the six meatballs (task.yaml)
SIDES = ("R", "L")

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp held >= 0.2 s
LOW_DEG = 195.0               # derived: low = the knob >= 195 deg (sabaf46's minimum flow at 210 deg [V], - 15 deg chosen)
LOW_HOLD_S = 0.3              # chosen (as burner_off_pot): held 0.3 s
TURN_TOUCH_S = 0.5            # chosen (as burner_off_pot): a hand link on the knob within 0.5 s before reaching low ...
TURN_RATE = 5.0               # chosen (as burner_off_pot): the knob "turns" on frames faster than 5 deg/s ...
TURN_HAND_FRAC = 0.5          # ... and a hand link touches it on >= 50 % of them (moved by the hand, any hand shape)
GRIP_KNOB_FINGERS = 1         # chosen (as burner_off_pot): a knob pinch = the thumb against >= 1 finger
GRIP_SPOON_FINGERS = 1        # chosen (source/rubric.md section 9, as the knob): a spoon grasp = the thumb against >= 1 long finger
LIFT_M = 0.03                 # chosen (as drink_water E4): the spoon lifted 3 cm over its start
BOWL_LOCAL = (0.1125, 0.0, 0.005)      # derived: the bowl's centre in the spoon frame (catalog.d/A8.yaml wooden_spoon)
SOUP_LEVEL = 0.054            # chosen: the stated soup level, 5 cm over the pot's 4 mm floor (text.md adaptation 3)
R_IN, R_MIN = 0.075, 0.015    # chosen: the bowl centre inside the pot's walls (floor radius 0.0795 m, catalog) and >=
                              # 1.5 cm off the axis (the circling angle is ill-defined near the axis)
N_STIR = 3                    # chosen: "several times" = >= 3 full circuits (text.md reading 4)
STIR_GATE = 1.0               # chosen: the stirring-gated items (C3, C7, X4, X5, X7 parts) need >= 1 full circuit
SMOOTH_S = 0.083              # chosen: a 5-frame moving average of the bowl's path before the angle is taken
PERIOD_FULL, PERIOD_ZERO = 0.5, 0.2    # chosen: "an easy pace": >= 0.5 s per circuit full, 0 at 0.2 s (5 / s)
CUBE_MOVE_M = 0.02            # chosen: a meatball "moved" = >= 2 cm of path in the pot frame while stirring ...
CUBES_FULL = 3                # chosen: ... and X4 full when >= 3 of the 6 were moved by the spoon
CUBE_IN_R, CUBE_IN_Z = 0.09, 0.08      # chosen: a piece is in the pot = its base within 9 cm of the axis, < 8 cm up
POT_MOVE_M = 0.02             # chosen: the pot "stays on its burner" = moved < 2 cm
RIM_R = 0.10                  # estimate (as burner_off_pot): the 2 qt pan's rim radius (catalog round_profile top 98 mm)
HOT_FULL_S, HOT_ZERO_S = 0.1, 1.0      # chosen (as burner_off_pot): hand-on-the-pot's-body time
STIR_F_FULL, STIR_F_ZERO = 10.0, 30.0  # chosen: peak spoon-pot force (held >= 50 ms) while stirring: the spoon weighs
                                       # 0.34 N; scraping the bottom firmly is ~5-10 N (estimate)
PEAK_HOLD_S = 0.05            # chosen (as earbuds / wallet): a force peak counts when held >= 50 ms
PUSH_FULL, PUSH_ZERO = 0.01, 0.04      # chosen (as burner_off_pot): the spoon slides <= 1 cm before the grasp closes
REST_DZ = 0.03                # chosen: "on the rest" = the bowl centre within 3 cm above the rest's top, over its dish
SET_WIN_S = 0.2               # chosen: a hand touches the spoon within 0.2 s of its touchdown on the rest (no toss)
TIME_FULL, TIME_ZERO = 20.0, 40.0      # chosen (estimate of a person's ~12-15 s: knob ~3 s, pick-up ~2 s, 3 circuits
                                       # ~3-4 s, return ~2 s, home ~2 s; cf. Alt Murphy 2006's 6.84 s, as tv_remote)
ALLOWED = {**K.ALLOWED_SEATED, "hands": [KNOB, f"{KNOB}_mount", SPOON, POT, REST, "table:top", "cooktop:top"]}


# ---- signals ----------------------------------------------------------------------------------------------------------
def hand_links(ctx) -> list[str]:
    return K.hand("R").links + K.hand("L").links


def knob_angle(ctx):
    """The knob's twist about its axis from its frame at q = 0 (rad), from the logged knob frame (as burner_off_pot)."""
    def build():
        c = K.obj_const(ctx, KNOB)
        q0 = np.asarray(c["handle_pose0"]["quat"], float)
        _, q = K.obj_pose(ctx, KNOB)
        rel = S.qmul(S.qconj(np.broadcast_to(q0, q.shape)), q)
        return np.abs(np.unwrap(S.twist_angle(rel, [0.0, 0.0, 1.0])))
    return ctx.memo("knob_angle", build)


def knob_turning(ctx):
    def build():
        a = knob_angle(ctx)
        k = max(1, B.n_frames(0.1, ctx.hz))
        rate = np.r_[np.zeros(k), np.abs(a[k:] - a[:-k]) * ctx.hz / k]
        return rate > TURN_RATE * DEG
    return ctx.memo("knob_turning", build)


def knob_touch(ctx, side=None):
    links = hand_links(ctx) if side is None else K.hand(side).links
    return K.touching(ctx, links, K.obj_entities(ctx, KNOB))


def knob_grip(ctx, side):
    return K.grasped_by(ctx, side, KNOB, min_fingers=GRIP_KNOB_FINGERS).holds


def knob_side(ctx) -> str | None:
    """The hand that turned the knob: most touching frames among the turning frames up to E3 (else the gripping hand)."""
    def build():
        f3 = ctx.event("E3")
        end = (f3 + 1) if f3 is not None else ctx.T
        turn = knob_turning(ctx)[:end]
        n = {s_: int((knob_touch(ctx, s_)[:end] & turn).sum()) for s_ in SIDES}
        if max(n.values()) > 0:
            return max(n, key=n.get)
        g = {s_: int(knob_grip(ctx, s_).sum()) for s_ in SIDES}
        return max(g, key=g.get) if max(g.values()) > 0 else None
    return ctx.memo("knob_side", build)


def spoon_grasp(ctx, side):
    return K.grasped_by(ctx, side, SPOON, min_fingers=GRIP_SPOON_FINGERS).holds


def spoon_grasp_any(ctx):
    return ctx.memo("spoon_grasp_any", lambda: spoon_grasp(ctx, "R") | spoon_grasp(ctx, "L"))


def spoon_side(ctx) -> str | None:
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    return "R" if spoon_grasp(ctx, "R")[f5] else "L"


def bowl_world(ctx):
    def build():
        p, q = K.obj_pose(ctx, SPOON)
        return p + S.qrot(q, np.broadcast_to(np.asarray(BOWL_LOCAL, float), p.shape))
    return ctx.memo("bowl_world", build)


def bowl_in_pot(ctx):
    """(T, 3) the bowl's centre in the pot frame, smoothed (SMOOTH_S moving average)."""
    def build():
        p, q = K.obj_pose(ctx, POT)
        loc = S.to_local(bowl_world(ctx)[:, None, :], p, q)[:, 0, :]
        k = max(1, B.n_frames(SMOOTH_S, ctx.hz))
        if k > 1:
            ker = np.ones(k) / k
            pad = np.pad(loc, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
            loc = np.stack([np.convolve(pad[:, j], ker, mode="valid") for j in range(3)], axis=1)
        return loc
    return ctx.memo("bowl_in_pot", build)


def stir_valid(ctx):
    """(T,) frames that count as stirring: the spoon in a hand's grasp, its bowl inside the pot below the soup level and
    R_MIN-R_IN from the pot's axis."""
    def build():
        loc = bowl_in_pot(ctx)
        r = np.hypot(loc[:, 0], loc[:, 1])
        return spoon_grasp_any(ctx) & (r >= R_MIN) & (r <= R_IN) & (loc[:, 2] <= SOUP_LEVEL) & (loc[:, 2] >= -0.01)
    return ctx.memo("stir_valid", build)


def circuits(ctx) -> dict:
    """Net circuits of the bowl round the pot axis (AUTHORING 14 hole 3): the angle's increments on consecutive valid
    frames are summed (signed), and the count is the largest one-way excursion of that sum / 2 pi; wiggles cancel.
    Returns n (float), the per-frame running count (T,), the frame each whole circuit k was reached and the base frame."""
    def build():
        loc = bowl_in_pot(ctx)
        v = stir_valid(ctx)
        th = np.arctan2(loc[:, 1], loc[:, 0])
        d = np.zeros(ctx.T)
        ok = v[1:] & v[:-1]
        d[1:] = np.where(ok, (th[1:] - th[:-1] + np.pi) % (2 * np.pi) - np.pi, 0.0)
        c = np.cumsum(d)
        up = c - np.minimum.accumulate(c)
        dn = np.maximum.accumulate(c) - c
        run = np.maximum(up, dn) / (2 * np.pi)
        n = float(run.max()) if run.size else 0.0
        reach = {k: B.first_true(run >= k) for k in range(1, N_STIR + 1)}
        tbest = int(np.argmax(run)) if n > 0 else None
        if tbest is not None:
            seg = c[:tbest + 1]
            base = int(np.argmin(seg)) if up[tbest] >= dn[tbest] else int(np.argmax(seg))
        else:
            base = None
        return {"n": n, "run": run, "reach": reach, "best": tbest, "base": base}
    return ctx.memo("circuits", build)


def stir_any(ctx) -> bool:
    """Real stirring happened: at least STIR_GATE net circuits (AUTHORING 14 hole 1: a brief dip earns nothing)."""
    return circuits(ctx)["n"] >= STIR_GATE


def stir_end(ctx) -> int | None:
    v = stir_valid(ctx)
    return int(np.flatnonzero(v)[-1]) if v.any() else None


def rest_frame(ctx):
    c = K.obj_const(ctx, REST)
    return np.asarray(c["pos"], float), np.asarray(c["quat"], float), c


def on_rest(ctx):
    """(T,) the spoon lies on the rest (on_rest_geom) and is still (forward-looking 0.5 s)."""
    return ctx.memo("on_rest", lambda: on_rest_geom(ctx) & K.still(ctx, SPOON))


def on_rest_geom(ctx):
    """(T,) the bowl centre over the rest's dish (rest frame) within REST_DZ above its top, the spoon touching the rest
    and no other support (cooktop, table, pot, pieces, floor)."""
    def build():
        rp, rq, c = rest_frame(ctx)
        b = bowl_world(ctx)
        loc = S.qinvrot(np.broadcast_to(rq, (ctx.T, 4)), b - rp)
        d = c["dish"]
        top = float(c["height"])
        inside = ((loc[:, 0] >= d["x_lo"]) & (loc[:, 0] <= d["x_hi"]) & (loc[:, 1] >= d["y_lo"]) &
                  (loc[:, 1] <= d["y_hi"]) & (loc[:, 2] >= top - 0.005) & (loc[:, 2] <= top + REST_DZ))
        ents = K.obj_entities(ctx, SPOON)
        on = K.touching(ctx, ents, [REST], K.OBJ_TOUCH_N)
        others = [TOP, "table", "floor"] + K.obj_entities(ctx, POT) + [e for u in CUBES for e in K.obj_entities(ctx, u)]
        off = ~K.touching(ctx, ents, others, K.OBJ_TOUCH_N)
        return inside & on & off
    return ctx.memo("on_rest_geom", build)


def hand_on_spoon(ctx):
    return ctx.memo("hand_on_spoon", lambda: K.touching(ctx, hand_links(ctx), K.obj_entities(ctx, SPOON)))


def hand_on_body(ctx, side):
    """Frames a hand link touches the pot inside its rim radius (the body, not the handle) (as burner_off_pot)."""
    def build():
        p, q = K.obj_pose(ctx, POT)
        ent = K.obj_entities(ctx, POT)[0]
        m = np.zeros(ctx.T, bool)
        for l in K.hand(side).links:
            t = K.touching(ctx, l, ent)
            if not t.any():
                continue
            pw = ctx.ct.point(l, ent)
            ok = ~np.isnan(pw[:, 0])
            loc = np.full((ctx.T, 3), np.nan)
            loc[ok] = S.to_local(pw[ok][:, None, :], p[ok], q[ok])[:, 0, :]
            m |= t & np.nan_to_num(np.hypot(loc[:, 0], loc[:, 1]) < RIM_R, nan=False)
        return m
    return ctx.memo(("hand_on_body", side), build)


def ball_in_pot(ctx, u):
    p, q = K.obj_pose(ctx, POT)
    pc, _ = K.obj_pose(ctx, u)
    loc = S.to_local(pc[:, None, :], p, q)[:, 0, :]
    return (np.hypot(loc[:, 0], loc[:, 1]) <= CUBE_IN_R) & (loc[:, 2] >= -0.01) & (loc[:, 2] <= CUBE_IN_Z)


def cubes_moved(ctx) -> list[str]:
    """Pieces with >= CUBE_MOVE_M of path in the pot frame while the spoon was in the pot, touched by the spoon."""
    def build():
        v = stir_valid(ctx)
        if not v.any():
            return []
        a, b = int(np.flatnonzero(v)[0]), int(np.flatnonzero(v)[-1])
        p, q = K.obj_pose(ctx, POT)
        out = []
        for u in CUBES:
            pc, _ = K.obj_pose(ctx, u)
            loc = S.to_local(pc[a:b + 1, None, :], p[a:b + 1], q[a:b + 1])[:, 0, :]
            path = float(np.linalg.norm(np.diff(loc, axis=0), axis=1).sum()) if len(loc) > 1 else 0.0
            hit = K.touching(ctx, K.obj_entities(ctx, SPOON), K.obj_entities(ctx, u), K.OBJ_TOUCH_N)[a:b + 1].any()
            if path >= CUBE_MOVE_M and hit:
                out.append(u)
        return out
    return ctx.memo("cubes_moved", build)


# ---- events -----------------------------------------------------------------------------------------------------------
def e_hand_up(ctx):
    zt = K.table_top(ctx)
    m = np.zeros(ctx.T, bool)
    for s_ in SIDES:
        m |= K.link_pose(ctx, K.hand(s_).palm)[0][:, 2] > zt
    return B.first_true(m)


def e_knob_gripped(ctx):
    f1 = ctx.event("E1")
    m = knob_grip(ctx, "R") | knob_grip(ctx, "L")
    return B.first_held(m, ctx.hz, HOLD_S, f1)


def e_low(ctx):
    """Burner on low (AUTHORING 14 hole 5: no grip required, C1 scores it): after E1, the knob >= LOW_DEG for 0.3 s, a
    hand link on it within 0.5 s before and on >= 50 % of the frames it turned on the way."""
    f1 = ctx.event("E1")
    if f1 is None:
        return None
    f = B.first_held(knob_angle(ctx) >= LOW_DEG * DEG, ctx.hz, LOW_HOLD_S, f1)
    if f is None:
        return None
    nw = B.n_frames(TURN_TOUCH_S, ctx.hz)
    touch = knob_touch(ctx)
    if not touch[max(0, f - nw):f + 1].any():
        return None
    turn = knob_turning(ctx)[:f + 1]
    if not turn.any():
        return None
    return f if float(touch[:f + 1][turn].mean()) >= TURN_HAND_FRAC else None


def e_knob_released(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    return B.first_held(~knob_touch(ctx), ctx.hz, HOLD_S, f3 + 1)


def e_spoon_grasped(ctx):
    return B.first_held(spoon_grasp_any(ctx), ctx.hz, HOLD_S, ctx.event("E1"))


def e_spoon_lifted(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    m = np.zeros(ctx.T, bool)
    for s_ in SIDES:
        m |= K.held_lifted(ctx, s_, SPOON, LIFT_M, min_fingers=GRIP_SPOON_FINGERS).holds
    return B.first_held(m, ctx.hz, HOLD_S, f5)


def e_stirred(ctx):
    if ctx.event("E6") is None:
        return None
    return circuits(ctx)["reach"][N_STIR]


def e_on_rest(ctx):
    """After the lift and the last stirring frame: the spoon on the rest (on_rest), after a touchdown on the rest made
    with a hand on the spoon within SET_WIN_S of it (set down, not tossed: AUTHORING 14 hole 7)."""
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    se = stir_end(ctx)
    start = max(f6, se if se is not None else f6) + 1
    m = on_rest(ctx)
    tr = K.touching(ctx, K.obj_entities(ctx, SPOON), [REST], K.OBJ_TOUCH_N)
    touch = hand_on_spoon(ctx)
    nw = B.n_frames(SET_WIN_S, ctx.hz)
    f = start
    while f is not None and f < ctx.T:
        a = B.first_true(tr, f)                       # a touchdown on the rest
        if a is None:
            return None
        if touch[max(0, a - nw):a + nw + 1].any():
            g = B.first_true(m, a)
            if g is not None and bool(tr[a:g + 1].all()):          # still on the rest since that touchdown
                return g
        f = B.first_true(~tr, a)                      # the next touchdown after it lifts off again
    return None


def e_released(ctx):
    f8 = ctx.event("E8")
    if f8 is None:
        return None
    return B.first_held(~hand_on_spoon(ctx), ctx.hz, HOLD_S, f8)


def e_home(ctx):
    f9 = ctx.event("E9")
    if f9 is None:
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), f9)


EVENTS = [
    Event("E1", "A hand up", e_hand_up, "a wrist above the table top"),
    Event("E2", "Knob gripped", e_knob_gripped, "after E1: a thumb against a finger on the knob, 0.2 s (either hand)"),
    Event("E3", "Burner on low", e_low, "after E1: the knob >= 195 deg (from its frame) for 0.3 s; a hand link on it in the "
                                        "0.5 s before and on >= 50 % of its turning frames"),
    Event("E4", "Knob released", e_knob_released, "after E3: no hand on the knob for >= 0.2 s"),
    Event("E5", "Spoon grasped", e_spoon_grasped, "after E1: a hand's grasp on the spoon, 0.2 s"),
    Event("E6", "Spoon lifted", e_spoon_lifted, "after E5: the spoon held by one hand alone, 3 cm up, off every support"),
    Event("E7", "Stirred 3 times", e_stirred, "after E6: the bowl's net circuits round the pot (held, in the soup) reach 3"),
    Event("E8", "Spoon on the rest", e_on_rest, "after E6 and the last stirring frame: the spoon on the rest alone, bowl "
                                                "over its dish, still, after a touchdown with a hand on the spoon (+-0.2 s)"),
    Event("E9", "Spoon released", e_released, "after E8: no hand on the spoon for >= 0.2 s"),
    Event("E10", "Hands home", e_home, "after E9: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def first_onset(ctx):
    fe = ctx.event("E2") or ctx.event("E3") or ctx.event("E5")
    fs = [K.onset(ctx, s_, 0, fe) for s_ in SIDES]
    fs = [f for f in fs if f is not None]
    return min(fs) if fs else None


def check_m3(ctx):
    fe, fs = ctx.event("E10"), first_onset(ctx)
    if fe is None or fs is None:
        return ItemResult(0.0, {}, "Not timed: " + ("the hands never returned home (E10)." if fe is None
                                                     else "no movement onset."))
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole action took {dur:.1f} s (first hand movement at {ctx.t[fs]:.2f} s to hands home; "
                      f"full credit <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_m4(ctx):
    c = circuits(ctx)
    if c["n"] < 1.0 or c["best"] is None:
        return ItemResult(0.0, {"circuits": c["n"]}, f"Fewer than one circuit stirred ({c['n']:.2f}): pace not judged.")
    v = stir_valid(ctx)[c["base"]:c["best"] + 1]
    per = float(v.sum() / ctx.hz / c["n"])
    return ItemResult(B.ramp(per, PERIOD_FULL, PERIOD_ZERO), {"s_per_circuit": per, "circuits": c["n"]},
                      f"Stirring pace: {per:.2f} s per circuit over {c['n']:.1f} circuits (full credit >= "
                      f"{PERIOD_FULL} s, 0 at {PERIOD_ZERO} s).")


def check_m6(ctx):
    s_ = knob_side(ctx)
    if s_ is None or ctx.event("E2") is None:
        return ItemResult(0.0, {}, "No reach to the knob detected (E2 missing).")
    return K.check_path_ratio(s_, "E2", what="the reach to the knob")(ctx)


def check_m7(ctx):
    res = [K.check_home(s_)(ctx) for s_ in SIDES]
    sc = float(np.mean([r.score for r in res]))
    return ItemResult(sc, {"R": res[0].evidence, "L": res[1].evidence}, " ".join(r.note for r in res))


def check_c1(ctx):
    f3 = ctx.event("E3")
    s_ = knob_side(ctx)
    if f3 is None or s_ is None:
        return ItemResult(0.0, {}, "The knob was not turned to low (E3 missing).")
    turn = knob_turning(ctx)[:f3 + 1]
    touch = knob_touch(ctx, s_)[:f3 + 1]
    m = turn & touch
    if not m.any():
        return ItemResult(0.0, {}, "No frame with the hand on the turning knob.")
    v = float(knob_grip(ctx, s_)[:f3 + 1][m].mean())
    return ItemResult(B.ramp(1 - v, 0.05, 0.5), {"share": v},
                      f"While the knob turned, the thumb-against-finger grip held on {v:.0%} of the hand-on-knob frames "
                      f"(full credit >= 95 %; a push of the fin with one finger scores 0).")


def check_c2(ctx):
    sl = ctx.window("E6", "E8") or (slice(ctx.event("E6"), stir_end(ctx) + 1) if ctx.event("E6") is not None and
                                    stir_end(ctx) is not None else None)
    if sl is None or sl.stop <= sl.start:
        return ItemResult(0.0, {}, "The spoon was not lifted and used (E6 missing).")
    touch = hand_on_spoon(ctx)[sl]
    v = float(spoon_grasp_any(ctx)[sl].mean())
    return ItemResult(B.ramp(1 - v, 0.05, 0.5), {"share": v, "touched": float(touch.mean())},
                      f"From the lift to the return the spoon was held in a grasp (thumb or palm opposing the fingers) on "
                      f"{v:.0%} of frames (full credit >= 95 %).")


def gate_stir(ctx):
    return stir_any(ctx), "the spoon never went once round the pot"


def check_c3(ctx):
    m = hand_on_body(ctx, "R") | hand_on_body(ctx, "L")
    Tv = float(B.clean_episodes(m, ctx.hz).sum() / ctx.hz)
    return ItemResult(B.ramp(Tv, HOT_FULL_S, HOT_ZERO_S), {"T_body_s": Tv},
                      f"A hand touched the pot's body (not its handle) for {Tv:.2f} s (full credit <= {HOT_FULL_S} s, "
                      f"0 at {HOT_ZERO_S} s).")


def check_c5(ctx):
    f5 = ctx.event("E5")
    first = B.first_true(hand_on_spoon(ctx))
    p, _ = K.obj_pose(ctx, SPOON)
    a = first if first is not None and first <= f5 else f5
    d = float(np.linalg.norm(p[a:f5 + 1, :2] - p[a, :2], axis=-1).max())
    return ItemResult(B.ramp(d, PUSH_FULL, PUSH_ZERO), {"moved_m": d},
                      f"Before the grasp closed the spoon slid {d * 100:.1f} cm (full credit <= {PUSH_FULL * 100:.0f} cm, "
                      f"0 at {PUSH_ZERO * 100:.0f}).")


def check_c6(ctx):
    ks, ss = knob_side(ctx) if ctx.event("E3") is not None else None, spoon_side(ctx)
    a, b = ks == "R", ss == "R" and ctx.event("E6") is not None
    return ItemResult((a + b) / 2, {"knob_hand": ks, "spoon_hand": ss},
                      f"The text's right hand turned the knob: {'yes' if a else 'no'}; stirred: {'yes' if b else 'no'} "
                      f"(either hand completes the task; this item is manner only).")


def check_c7(ctx):
    v = stir_valid(ctx)
    a, b = int(np.flatnonzero(v)[0]), int(np.flatnonzero(v)[-1])
    F = K.force(ctx, K.obj_entities(ctx, SPOON), K.obj_entities(ctx, POT))[a:b + 1]
    k = max(1, B.n_frames(PEAK_HOLD_S, ctx.hz))
    held = np.array([F[i:i + k].min() for i in range(max(1, len(F) - k + 1))]) if len(F) >= k else F
    fm = float(held.max()) if held.size else 0.0
    return ItemResult(B.ramp(fm, STIR_F_FULL, STIR_F_ZERO), {"peak_N": fm},
                      f"Peak spoon-pot force while stirring (held >= {PEAK_HOLD_S * 1000:.0f} ms): {fm:.1f} N (full "
                      f"credit <= {STIR_F_FULL:.0f} N, 0 at {STIR_F_ZERO:.0f} N).")


def check_x2(ctx):
    f3 = ctx.event("E3")
    a = knob_angle(ctx)[f3:]
    ok = bool((a >= LOW_DEG * DEG).all())
    return ItemResult(float(ok), {"min_after_deg": float(np.degrees(a.min()))},
                      "The burner stays on low to the end." if ok else
                      f"The knob left low again (down to {np.degrees(a.min()):.0f} deg).")


def check_x3(ctx):
    c = circuits(ctx)
    n = c["n"] if ctx.event("E6") is not None else 0.0
    return ItemResult(min(1.0, n / N_STIR), {"circuits": n},
                      f"The spoon's bowl went {n:.2f} times round the pot, held, in the soup (full credit at {N_STIR}).")


def check_x4(ctx):
    mv = cubes_moved(ctx)
    return ItemResult(min(1.0, len(mv) / CUBES_FULL), {"moved": mv},
                      f"{len(mv)} of {len(CUBES)} meatballs were moved >= {CUBE_MOVE_M * 100:.0f} cm by the spoon "
                      f"while stirring (full credit at {CUBES_FULL}).")


def check_x5(ctx):
    f = ctx.T - 1
    n_in = sum(bool(ball_in_pot(ctx, u)[f]) for u in CUBES)
    return ItemResult(n_in / len(CUBES), {"in_pot": n_in},
                      f"{n_in} of {len(CUBES)} meatballs are still in the pot at the end.")


def end_low(ctx, f):
    return bool(knob_angle(ctx)[f] >= LOW_DEG * DEG)


def end_spoon(ctx, f):
    return ctx.event("E9") is not None and bool(on_rest_geom(ctx)[f]) and not bool(hand_on_spoon(ctx)[f])


def end_pot(ctx, f):
    if not stir_any(ctx):
        return False
    p, _ = K.obj_pose(ctx, POT)
    return bool(np.linalg.norm(p[f, :2] - p[0, :2]) < POT_MOVE_M)


def end_soup(ctx, f):
    if not stir_any(ctx):
        return False
    return all(bool(ball_in_pot(ctx, u)[f]) for u in CUBES)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E3", "<", "E5"), ("E5", "<", "E6"),
                        ("E6", "<", "E7"), ("E7", "<", "E8"), ("E8", "<", "E9"), ("E9", "<", "E10")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "A person-like time", 3, check_m3),
    Item("M4", "motion", "Spoon", "Stirring \"at an easy pace that would not splash\"", 3, check_m4),
    Item("M5", "motion", "Body", "Physically plausible human motion", 6,
         K.check_plausibility([KNOB, POT, SPOON] + CUBES), multiplier="progress"),
    Item("M6", "motion", "Wrist", "The hand \"reaches to the burner's knob\"", 2, check_m6),
    Item("M7", "motion", "Hands", "The hand \"returns to its original position\" (both hands home)", 4, check_m7,
         gate=K.gate_event("E9", "spoon released"), gate_label="E9"),
    # ---- Contact (30)
    Item("C1", "contact", "Fingers", "The knob is gripped \"between the thumb and fingers\"", 5, check_c1),
    Item("C2", "contact", "Hand", "The spoon is held in the hand from the lift to the return", 6, check_c2),
    Item("C3", "contact", "Hands", "\"The hand touches the pot only by its handle\" (the body is hot)", 5, check_c3,
         gate=gate_stir, gate_label="stirring"),
    Item("C4", "contact", "All links", "Only the hands touch the knob, spoon, rest and pot; nothing else touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C5", "contact", "Hand", "The spoon is picked up, not slid around first", 3, check_c5,
         gate=K.gate_event("E5", "spoon grasped"), gate_label="E5"),
    Item("C6", "contact", "R hand", "The right hand turns the knob and stirs (as the text describes)", 2, check_c6),
    Item("C7", "contact", "Spoon", "Stirred gently (no hard scraping of the pot)", 3, check_c7,
         gate=gate_stir, gate_label="stirring"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Knob", "**\"Burner on low\"**", 13,
         K.check_event("E3", "Burner turned down to low at {t}.", "The burner was not turned to low by a hand (E3).")),
    Item("X2", "manipulation", "Knob", "The burner stays on low", 3, check_x2,
         gate=K.gate_event("E3", "burner on low"), gate_label="E3"),
    Item("X3", "manipulation", "Spoon", "**\"Soup stirred\"** (several times round the pot)", 12, check_x3),
    Item("X4", "manipulation", "Soup", "The stirring moves the meatballs", 4, check_x4,
         gate=gate_stir, gate_label="stirring"),
    Item("X5", "manipulation", "Soup", "Nothing is stirred out of the pot", 3, check_x5,
         gate=gate_stir, gate_label="stirring"),
    Item("X6", "manipulation", "Spoon", "**\"Spoon back on the rest\"** (and let go)", 6,
         K.check_event("E9", "The spoon was laid back on the rest and let go at {t}.",
                       "The spoon was not laid back on the rest and let go (E8 / E9).")),
    Item("X7", "manipulation", "Scene", "End state: burner low, spoon on the rest, pot on its burner, soup in the pot", 4,
         K.check_end_state({"burner low": end_low, "spoon on the rest": end_spoon, "pot on its burner": end_pot,
                            "soup in the pot": end_soup}),
         gate=K.gate_event("E3", "burner on low"), gate_label="E3"),
]


def build_rubric() -> Rubric:
    return Rubric(task="burner_stir", title="Turn down the burner and stir a pot", items=list(ITEMS),
                  events=list(EVENTS))
