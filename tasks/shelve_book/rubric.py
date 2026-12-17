"""shelve_book rubric (ADL-072 "Shelve a book on the bookshelf"; text.md, source/rubric.md). Built on the task kit
(hoigenbench.taskkit.rubric as K). Seated: pick up the hardcover lying on the table, turn it upright with the spine
toward the person, slide it into the 35 mm gap of the row on the tabletop bookcase, push the spine in line, let go,
hands home.

100 = Motion 25 + Contact 30 + Manipulation 45. Chain policy: X2 (upright in the gap, the success criterion's core) is
the biggest item; X3 (spine out and flush) counts only for a book in the gap; X4 (neighbours upright) and X5 (carried,
not dragged) are gated on the lift (doing nothing leaves the neighbours upright); X6 is the row's whole success
criterion at the end. Manner items (grip band, carry smoothness, insertion force, neighbours nudged, no sliding before
the grasp) score whenever their action happened and never gate an event. Hygiene items take the progress multiplier;
the return home is gated, so doing nothing scores 0.

Scene numbers (the hutch's board and front, the row's books, the book's size and spine axis) come from the constants;
thresholds are labelled (source/rubric.md section 5).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
BOOK = "book"
SIDES = ("R", "L")

# ---- thresholds (source/rubric.md section 5) ------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a predicate "held" for >= 0.2 s
LIFT_M = 0.03                 # chosen (as drink_water E4): lifted = 3 cm over its start, off every support
UPRIGHT_DEG = 15.0            # chosen: "upright" = the head-tail axis within 15 deg of vertical (head up or down)
SPINE_DEG = 30.0              # chosen: "spine facing out" = the spine's outward normal within 30 deg of the front
FLUSH_M = 0.03                # chosen: the spine within 3 cm of the neighbours' spine line (in line, not sticking out)
BOARD_DZ = (-0.005, 0.010)    # chosen: the book's lowest corner within -5 / +10 mm of the board top (standing on it)
NB_TILT_DEG = 10.0            # chosen: a neighbour "still upright" = within 10 deg of its start tilt ...
NB_MOVE_M = 0.05              # chosen: ... and moved < 5 cm (still in the row, not pulled out)
NUDGE_FULL, NUDGE_ZERO = 0.015, 0.05   # chosen: the neighbours' largest displacement over the episode (nudged is fine)
INSERT_F_FULL, INSERT_F_ZERO = 20.0, 50.0   # chosen: peak book-row / book-shelf contact force during the insertion
                                            # (~3x / 8x the book's 6.4 N weight: sliding into a 7 mm clearance needs
                                            # little more than its weight; the grip itself is C2's)
PUSH_FULL, PUSH_ZERO = 0.02, 0.05      # chosen: the book's centre moves <= 2 cm before the grasp closes (tilting it up by
                                       # an edge moves the centre < 1 cm; sliding it across the table does not count)
TIME_FULL, TIME_ZERO = 15.0, 30.0      # chosen (estimate of a person's ~6-8 s: reach-grasp-transport ~3-4 s, as Alt
                                       # Murphy 2006's 6.84 s drinking sequence, plus the insertion; 2x / 4x)
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)      # derived full band 4.5-6.2 (grip-load v2, Flanagan & Wing 1997 two-digit GF/LF) /
                                       # chosen 0-points 2.0 and 12.0 (as the template)
LDLJ_FULL, LDLJ_ZERO = -6.0, -12.0     # placeholder (as the kit's check_smoothness; drink_water CHOICE 7 placeholder)
HELD_FRAC = 0.95              # chosen (as the template): the grasp holds on >= 95 % of the carry ...
SUPPORT_FRAC = 0.01           # chosen: ... and the book touches the table on <= 1 % of it
PATH_FULL, PATH_ZERO = 1.6, 2.5        # chosen (as tv_remote M6 / the kit)


# ---- scene ----------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict, objects: list[str]):
        obj = C["objects"]
        self.hutch = next(k for k, v in obj.items() if v.get("kind") == "book_hutch")
        h = obj[self.hutch]
        self.board_top = float(h["boards"][0]["z_top_world"])
        self.front = np.asarray(h["front_normal_world"], float)
        self.nbs = sorted(k for k in obj if k.startswith("nb_") and k in objects)
        bk = obj[BOOK]
        part = next(p for p in bk["catalog_parts"] if p.get("role") == "body")
        self.half = np.asarray(part["size"], float)                 # box half sizes (x along the spine, y, z thickness)
        self.c_local = np.asarray(part["pos"], float)                # box centre in the book frame
        self.spine_local = np.array([0.0, -1.0, 0.0])                # the spine on the -y side (catalog frame)
        self.nb_l = max((k for k in self.nbs if k.startswith("nb_l")), default=None)   # the books bounding the gap
        self.nb_r = min((k for k in self.nbs if k.startswith("nb_r")), default=None)


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C, list(ctx.log.meta.get("object_names") or [])))


def nb_ents(ctx) -> list[str]:
    return [e for n in sc(ctx).nbs for e in K.obj_entities(ctx, n)]


def row_ents(ctx) -> list[str]:
    return nb_ents(ctx) + [sc(ctx).hutch]


def hands(ctx) -> list[str]:
    return K.hand("R").links + K.hand("L").links


# ---- book geometry --------------------------------------------------------------------------------------------------
def geom(ctx, name=BOOK) -> dict:
    """Per frame: box centre, the head-tail axis, the spine normal, the lowest corner z, the spine point."""
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, name)
        R = S.qmat(q)                                                 # (T, 3, 3)
        c = p + np.einsum("tij,j->ti", R, s.c_local)
        ax = R[:, :, 0]
        sp = np.einsum("tij,j->ti", R, s.spine_local)
        low = c[:, 2] - np.abs(R[:, 2, :]) @ s.half
        spine_pt = c + sp * s.half[1]
        return {"c": c, "ax": ax, "spine": sp, "low": low, "spine_pt": spine_pt}
    return ctx.memo(("geom", name), build)


def upright(ctx, name=BOOK) -> np.ndarray:
    return np.abs(geom(ctx, name)["ax"][:, 2]) >= np.cos(UPRIGHT_DEG * DEG)


def on_board(ctx) -> np.ndarray:
    lo = geom(ctx)["low"] - sc(ctx).board_top
    return (lo >= BOARD_DZ[0]) & (lo <= BOARD_DZ[1])


def in_gap(ctx) -> np.ndarray:
    """(T,) the book's centre between the centres of the two books bounding the gap, along the row (the hutch's x),
    and inside the row's depth (its centre within the neighbours' depth span)."""
    def build():
        s = sc(ctx)
        if s.nb_l is None or s.nb_r is None:
            return np.zeros(ctx.T, bool)
        c = geom(ctx)["c"]
        cl, cr = geom(ctx, s.nb_l)["c"], geom(ctx, s.nb_r)["c"]
        row = np.cross([0.0, 0.0, 1.0], s.front)                     # along the row (x for an unturned hutch)
        a, b, x = cl @ row, cr @ row, c @ row
        dep = (c - 0.5 * (cl + cr)) @ (-s.front)
        return (x > np.minimum(a, b)) & (x < np.maximum(a, b)) & (np.abs(dep) <= s.half[1])
    return ctx.memo("in_gap", build)


def spine_out(ctx) -> np.ndarray:
    s = sc(ctx)
    return geom(ctx)["spine"] @ s.front >= np.cos(SPINE_DEG * DEG)


def flush_d(ctx) -> np.ndarray:
    """(T,) how far (m) the book's spine stands out (+) or in (-) from the line of the two bounding neighbours' spines."""
    s = sc(ctx)
    if s.nb_l is None:
        return np.full(ctx.T, np.inf)
    ref = 0.5 * (geom(ctx, s.nb_l)["spine_pt"] + geom(ctx, s.nb_r)["spine_pt"])
    return (geom(ctx)["spine_pt"] - ref) @ s.front


def hands_off(ctx) -> np.ndarray:
    return ctx.memo("hands_off", lambda: ~K.touching(ctx, hands(ctx), K.obj_entities(ctx, BOOK)))


def supports(ctx) -> list[str]:
    return ["table"] + row_ents(ctx)


def held_by(ctx) -> np.ndarray:
    """(T,) 1 / 2 = the right / left hand alone holds the book up (grasp: thumb opposing >= 2 fingers; >= 3 cm up, off
    the table, the row and the hutch); 0 = neither."""
    def build():
        out = np.zeros(ctx.T, int)
        lf = K.lifted(ctx, BOOK, LIFT_M, supports=supports(ctx))
        for k, side in ((1, "R"), (2, "L")):
            m = K.grasped_by(ctx, side, BOOK).holds & K.only_hand_touches(ctx, side, BOOK) & lf
            out[(out == 0) & m] = k
        return out
    return ctx.memo("held_by", build)


def grasped_any(ctx) -> np.ndarray:
    return ctx.memo("grasped_any", lambda: K.grasped_by(ctx, "R", BOOK).holds | K.grasped_by(ctx, "L", BOOK).holds)


def lift_side(ctx) -> str | None:
    f = ctx.event("E3")
    return None if f is None else ("R" if held_by(ctx)[f] == 1 else "L")


def e_upright_held(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    side = lift_side(ctx)
    return B.first_true(upright(ctx) & K.grasped_by(ctx, side, BOOK).holds, f3)


def shelved(ctx) -> np.ndarray:
    return in_gap(ctx) & upright(ctx) & on_board(ctx)


def e_shelved(ctx):
    return K.ev(lambda c: shelved(c) & K.still(c, BOOK) & hands_off(c), after="E3", hold_s=HOLD_S)(ctx)


def e_hand_up(ctx):
    z = ctx.memo("z_up", lambda: np.maximum(K.link_pose(ctx, K.hand("R").palm)[0][:, 2],
                                            K.link_pose(ctx, K.hand("L").palm)[0][:, 2]))
    return B.first_true(z > K.table_top(ctx))


def e_home(ctx):
    f = ctx.event("E5")
    if f is None:
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), f)


EVENTS = [
    Event("E1", "A hand up", e_hand_up, "a wrist above the table top"),
    Event("E2", "Book grasped", K.ev(lambda c: grasped_any(c), hold_s=HOLD_S),
          "a hand's thumb opposing >= 2 long fingers on the book, >= 0.2 s"),
    Event("E3", "Book lifted", K.ev(lambda c: held_by(c) > 0, after="E2", hold_s=HOLD_S),
          "after E2: one hand alone holds it >= 3 cm up, off the table and the row, >= 0.2 s"),
    Event("E4", "Turned upright in the hand", e_upright_held, "after E3: head-tail axis within 15 deg of vertical while "
                                                              "the lifting hand grasps it"),
    Event("E5", "Book in the gap", e_shelved, "after E3: centre between the gap's two books, upright, standing on the "
                                             "board, still, no hand on it, >= 0.2 s"),
    Event("E6", "Hands home", e_home, "after E5: both wrists within 5 cm and 30 deg of t = 0"),
]


# ---- helpers --------------------------------------------------------------------------------------------------------
def carry_window(ctx):
    """(lift start, insertion start): from the held run before E3 to the first touch of the row / hutch after E3 (the
    insertion starts there), or to E5."""
    def build():
        f3 = ctx.event("E3")
        if f3 is None:
            return None
        hb = held_by(ctx)
        st = f3
        while st > 0 and hb[st - 1] > 0:
            st -= 1
        touch = K.touching(ctx, K.obj_entities(ctx, BOOK), row_ents(ctx), threshold=K.OBJ_TOUCH_N)
        fi = B.first_true(touch, f3)
        f5 = ctx.event("E5")
        end = fi if fi is not None else (f5 if f5 is not None else None)
        return st, end, fi
    return ctx.memo("carry_window", build)


def release_frame(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    k = np.flatnonzero(~hands_off(ctx)[:f5 + 1])
    return int(k[-1]) if k.size else None


# ---- motion ---------------------------------------------------------------------------------------------------------
def first_onset(ctx):
    fe = ctx.event("E6")
    fs = [K.onset(ctx, s_, 0, fe) for s_ in SIDES]
    fs = [f for f in fs if f is not None]
    return min(fs) if fs else None


def check_m3(ctx):
    fe, fs = ctx.event("E6"), first_onset(ctx)
    if fe is None or fs is None:
        return ItemResult(0.0, {}, "Not timed: " + ("the hands never returned home (E6)." if fe is None
                                                     else "no movement onset."))
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole action took {dur:.1f} s (first hand movement at {ctx.t[fs]:.2f} s to hands home; "
                      f"full credit <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_m4(ctx):
    cw, side = carry_window(ctx), lift_side(ctx)
    if cw is None or cw[1] is None:
        return ItemResult(0.0, {}, "No carry to the bookcase to judge.")
    ld = K.ldlj(ctx, side, cw[0], cw[1])
    if ld is None or not np.isfinite(ld):
        return ItemResult(0.0, {}, "The carry is too short to judge.")
    s_ = float(np.clip((ld - LDLJ_ZERO) / (LDLJ_FULL - LDLJ_ZERO), 0, 1))
    return ItemResult(s_, {"ldlj": ld}, f"Carry to the bookcase ({side} wrist): LDLJ {ld:.1f} (full credit >= "
                                        f"{LDLJ_FULL}, 0 at {LDLJ_ZERO}).")


def check_m6(ctx):
    f2 = ctx.event("E2")
    if f2 is None:
        return ItemResult(0.0, {}, "No grasp (E2): no reach to judge.")
    side = "R" if K.grasped_by(ctx, "R", BOOK).holds[f2] else "L"
    fs = K.onset(ctx, side, 0, f2)
    if fs is None or f2 <= fs:
        return ItemResult(0.0, {}, "No reach onset before the grasp.")
    p = K.link_pose(ctx, K.hand(side).palm)[0][fs:f2 + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho},
                      f"Reach to the book ({side} hand): path / straight line = {rho:.2f} (full credit <= {PATH_FULL}, "
                      f"0 at {PATH_ZERO}).")


def check_m7(ctx):
    f = ctx.event("E6")
    if f is not None:
        return ItemResult(1.0, {}, f"Both hands back at their start pose at {ctx.fmt_t(f)}.")
    res = [K.check_home(s_)(ctx) for s_ in SIDES]
    return ItemResult(float(np.mean([r.score for r in res])), {}, "Hands home: " + " ".join(r.note for r in res))


# ---- contact --------------------------------------------------------------------------------------------------------
def check_c1(ctx):
    cw, side = carry_window(ctx), lift_side(ctx)
    if cw is None:
        return ItemResult(0.0, {}, "Never lifted in a grasp (E3).")
    st, end, _ = cw
    if end is None:
        return ItemResult(0.0, {}, "Lifted but never brought to the row.")
    if end <= ctx.event("E3") + 1:
        return ItemResult(1.0, {}, "Lifted and at the row at once.")
    f3 = ctx.event("E3")
    held = B.frac(K.grasped_by(ctx, side, BOOK).holds[f3:end])
    tab = B.frac(K.touching(ctx, K.obj_entities(ctx, BOOK), "table", threshold=K.OBJ_TOUCH_N)[f3:end])
    return ItemResult(((held >= HELD_FRAC) + (tab <= SUPPORT_FRAC)) / 2, {"held": held, "table": tab},
                      f"From the lift to the row the grasp holds on {held:.0%} of frames (needs {HELD_FRAC:.0%}) and "
                      f"the book touches the table on {tab:.1%} (limit {SUPPORT_FRAC:.0%}).")


def check_c2(ctx):
    cw, side = carry_window(ctx), lift_side(ctx)
    if cw is None or cw[1] is None:
        return ItemResult(0.0, {}, "Never carried to the row: grip not measured.")
    st, end, _ = cw
    sel = np.zeros(ctx.T, bool)
    sel[st:end] = True
    sel &= held_by(ctx) > 0
    if not sel.any():
        return ItemResult(0.0, {}, "No held frames in the carry.")
    m = float(K.obj_const(ctx, BOOK)["mass"])
    p, _ = K.obj_pose(ctx, BOOK)
    acc = np.gradient(np.gradient(p, axis=0), axis=0) * ctx.hz ** 2
    load = m * np.linalg.norm(acc - np.array([0.0, 0.0, -K.G]), axis=-1)
    F = K.force(ctx, K.hand(side).links, K.obj_entities(ctx, BOOK))
    r = float(np.median(F[sel] / np.maximum(load[sel], 1e-6)))
    return ItemResult(K.band(r, *GRIP_BAND), {"ratio": r},
                      f"Grip / load {r:.1f} over the carry (sum of hand normal forces / m|a - g|; full credit "
                      f"{GRIP_BAND[1]}-{GRIP_BAND[2]}, 0 below {GRIP_BAND[0]} or above {GRIP_BAND[3]}).")


def allowed(ctx) -> dict:
    s = sc(ctx)
    ok = K.obj_entities(ctx, BOOK) + nb_ents(ctx) + [s.hutch, "table:top"]
    return {**K.ALLOWED_SEATED, "R_hand": ok, "L_hand": ok, "forearms": ["table:top", f"{s.hutch}:top"]}


def check_c3(ctx):
    return K.check_allowed_contacts(allowed(ctx))(ctx)


def check_c4(ctx):
    cw = carry_window(ctx)
    if cw is None or cw[2] is None:
        return ItemResult(0.0, {}, "The book never reached the row: no insertion to judge.")
    fi = cw[2]
    fr = release_frame(ctx)
    end = fr if fr is not None and fr > fi else min(ctx.T - 1, fi + B.n_frames(3.0, ctx.hz))
    F = K.force(ctx, K.obj_entities(ctx, BOOK), row_ents(ctx))[fi:end + 1]
    fm = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(fm, INSERT_F_FULL, INSERT_F_ZERO), {"peak_N": fm},
                      f"Peak force between the book and the row / shelf during the insertion: {fm:.1f} N (full credit "
                      f"<= {INSERT_F_FULL:.0f} N, 0 at {INSERT_F_ZERO:.0f} N; the book weighs 6.4 N).")


def nb_disp(ctx) -> tuple[float, str]:
    s = sc(ctx)
    best, who = 0.0, ""
    for n in s.nbs:
        p, _ = K.obj_pose(ctx, n)
        d = float(np.linalg.norm(p - p[0], axis=-1).max())
        if d > best:
            best, who = d, n
    return best, who


def check_c5(ctx):
    if ctx.event("E3") is None:
        return ItemResult(0.0, {}, "The book was never lifted (E3): no insertion to judge.")
    d, who = nb_disp(ctx)
    return ItemResult(B.ramp(d, NUDGE_FULL, NUDGE_ZERO), {"max_disp_m": d, "book": who},
                      f"The row's books moved at most {d * 100:.1f} cm ({who or 'none'}; full credit <= "
                      f"{NUDGE_FULL * 100:.1f} cm, 0 at {NUDGE_ZERO * 100:.0f} cm).")


def check_c6(ctx):
    f2 = ctx.event("E2")
    if f2 is None:
        return ItemResult(0.0, {}, "Never grasped (E2).")
    g = grasped_any(ctx)
    f = f2
    while f > 0 and g[f - 1]:
        f -= 1
    c = geom(ctx)["c"]
    d = float(np.linalg.norm(c[:f + 1, :2] - c[0, :2], axis=-1).max())
    return ItemResult(B.ramp(d, PUSH_FULL, PUSH_ZERO), {"moved_m": d},
                      f"Before the grasp closed the book's centre moved {d * 100:.1f} cm (full credit <= "
                      f"{PUSH_FULL * 100:.0f} cm, 0 at {PUSH_ZERO * 100:.0f} cm).")


# ---- manipulation ---------------------------------------------------------------------------------------------------
def gate_lift(ctx):
    return ctx.event("E3") is not None, "the book was never lifted in a grasp (E3)"


def check_x1(ctx):
    f = ctx.event("E3")
    if f is None:
        return ItemResult(0.0, {}, "Never lifted off the table in one hand's grasp (E3).")
    return ItemResult(1.0, {}, f"Lifted by the {lift_side(ctx)} hand alone at {ctx.fmt_t(f)}.")


def end_shelved(ctx) -> bool:
    return ctx.event("E5") is not None and bool(shelved(ctx)[-1] and hands_off(ctx)[-1])


def check_x2(ctx):
    f = ctx.event("E5")
    if f is None:
        return ItemResult(0.0, {}, "The book never stood upright in the gap, let go (E5).")
    if not end_shelved(ctx):
        return ItemResult(0.0, {}, f"In the gap at {ctx.fmt_t(f)} but not there (upright, on the board, hands off) at "
                                   f"the end.")
    return ItemResult(1.0, {}, f"Upright in the gap, standing on the shelf, since {ctx.fmt_t(f)}.")


def check_x3(ctx):
    if not end_shelved(ctx):
        return ItemResult(0.0, {}, "Not in the gap at the end: spine not judged.")
    a = bool(spine_out(ctx)[-1])
    d = float(flush_d(ctx)[-1])
    b = abs(d) <= FLUSH_M
    ang = float(np.degrees(np.arccos(np.clip(geom(ctx)["spine"][-1] @ sc(ctx).front, -1, 1))))
    return ItemResult((a + b) / 2, {"spine_deg": ang, "flush_m": d},
                      f"Spine {ang:.0f} deg from the front (full <= {SPINE_DEG:.0f}); spine {d * 100:+.1f} cm from the "
                      f"neighbours' spines (within {FLUSH_M * 100:.0f} cm).")


def nb_upright_end(ctx) -> tuple[bool, list[str]]:
    s = sc(ctx)
    bad = []
    for n in s.nbs:
        p, q = K.obj_pose(ctx, n)
        dq = float(np.degrees(S.qdist(q[0], q[-1])))
        ax0, ax1 = geom(ctx, n)["ax"][0], geom(ctx, n)["ax"][-1]
        tilt = float(np.degrees(np.arccos(np.clip(ax0 @ ax1, -1, 1))))
        if tilt > NB_TILT_DEG or np.linalg.norm(p[-1] - p[0]) >= NB_MOVE_M:
            bad.append(f"{n} (tilted {tilt:.0f} deg, moved {np.linalg.norm(p[-1] - p[0]) * 100:.0f} cm)")
        del dq
    return not bad, bad


def check_x4(ctx):
    ok, bad = nb_upright_end(ctx)
    return ItemResult(1.0 if ok else 0.0, {"bad": bad},
                      "All neighbouring books still upright in the row." if ok else "Disturbed: " + "; ".join(bad) + ".")


def check_x5(ctx):
    cw = carry_window(ctx)
    if cw is None or cw[1] is None:
        return ItemResult(0.0, {}, "Never carried to the row.")
    f3, end = ctx.event("E3"), cw[1]
    tab = B.frac(K.touching(ctx, K.obj_entities(ctx, BOOK), "table", threshold=K.OBJ_TOUCH_N)[f3:end]) \
        if end > f3 else 0.0
    return ItemResult(1.0 if tab <= SUPPORT_FRAC else 0.0, {"table": tab},
                      f"The book touches the table on {tab:.1%} of the carry (limit {SUPPORT_FRAC:.0%}): carried, not "
                      f"dragged." if tab <= SUPPORT_FRAC else f"Dragged: the book touches the table on {tab:.1%} of the "
                                                               f"carry.")


def check_x6(ctx):
    a = end_shelved(ctx)
    b = a and bool(spine_out(ctx)[-1]) and abs(float(flush_d(ctx)[-1])) <= FLUSH_M
    c, _ = nb_upright_end(ctx)
    ok = a and b and c
    miss = [m for m, v in (("book not upright in the gap", a), ("spine not out and in line", b),
                           ("a neighbour disturbed", c)) if not v]
    return ItemResult(1.0 if ok else 0.0, {}, "Book upright in the gap, spine out and in line, neighbours upright." if ok
                      else "Not achieved: " + "; ".join(miss) + ".")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Reach, grasp, lift, turn upright, shelve, return, in order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"),
                        ("E5", "<", "E6")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_m3),
    Item("M4", "motion", "Wrist", "The book is carried to the bookcase in one smooth movement", 5, check_m4),
    Item("M5", "motion", "Body", "Physically plausible human motion", 5,
         lambda ctx: K.check_plausibility([BOOK, sc(ctx).hutch] + sc(ctx).nbs)(ctx), multiplier="progress"),
    Item("M6", "motion", "Wrist", "The hand reaches directly for the book", 2, check_m6),
    Item("M7", "motion", "Hands", "\"Both hands return to their original position\"", 3, check_m7,
         gate=K.gate_event("E5", "book shelved"), gate_label="E5"),
    # ---- Contact (30)
    Item("C1", "contact", "Hand", "The book is held in the hand from the lift to the row", 7, check_c1),
    Item("C2", "contact", "Hand", "The grip force is person-like", 5, check_c2),
    Item("C3", "contact", "All links", "Only the hands touch the book, the row and the bookcase; nothing else touched", 6,
         check_c3, multiplier="progress"),
    Item("C4", "contact", "Hand", "The book is slid in, not forced", 4, check_c4),
    Item("C5", "contact", "Row", "The neighbouring books are at most nudged", 4, check_c5),
    Item("C6", "contact", "Hand", "The book is grasped without being slid around first", 4, check_c6),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Book", "\"Pick up the book\" (one hand's grasp, off the table)", 7, check_x1),
    Item("X2", "manipulation", "Book", "\"Book upright in the gap\"", 15, check_x2),
    Item("X3", "manipulation", "Book", "\"Spine facing out\" (and in line with the row)", 6, check_x3),
    Item("X4", "manipulation", "Row", "\"Neighbors still upright\"", 7, check_x4, gate=gate_lift, gate_label="E3"),
    Item("X5", "manipulation", "Book", "The book is carried, not dragged across the table", 5, check_x5,
         gate=gate_lift, gate_label="E3"),
    Item("X6", "manipulation", "Scene", "\"Book upright in the gap with the spine facing out; neighbors still upright\"",
         5, check_x6, gate=gate_lift, gate_label="E3"),
]


def build_rubric() -> Rubric:
    return Rubric(task="shelve_book", title="Shelve a book on the bookshelf", items=list(ITEMS), events=list(EVENTS))
