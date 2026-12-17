"""scrub_toilet rubric: tasks/scrub_toilet/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K). Standing (balance v2).

100 = Motion 25 + Contact 30 + Manipulation 45. Success ("Bowl scrubbed; brush back in its holder; lid down") is X2 +
X3 + X4 (+ X5 end state). Judgment calls (numbering = text.md "Ambiguities and readings"):
  1. Either hand, for every step; a handover counts.
  2. "Lift the lid and seat" = each within 10 deg of its raised stop (past vertical, so it stays up) for 0.3 s, raised by
     the body (a body link on it, or on the other part while the two touch: lifting both together counts).
  3. "Scrub the bowl" = the brush head, held in a hand, pressing the bowl's inside (>= 1 N) while moving (>= 2 cm/s);
     the bowl is scrubbed when >= 85 % of its 48 wall cells had a scrubbing pass (a visit of the head's footprint).
  4. "Return the brush to its holder" = after scrubbing, the brush rests upright in the holder (head inside it), no body
     link on it for 0.5 s, carried in (a body link on it within 0.3 s before it entered).
  5. "Lower the lid" = after scrubbing, the lid within 3 deg of down for 0.2 s, brought down by the body (on the lid or
     on the seat while the two touch); the seat comes down under it.
  6. The cleaner: adapted out (already in the bowl), so no squeeze is scored.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
TOILET, BOWL, SEAT, LID, LEVER = "toilet", "toilet_bowl", "toilet_seat", "toilet_lid", "toilet_lever"
BRUSH, HEAD, HOLDER = "brush", "brush_head", "brush_holder"
SIDES = ("R", "L")

# ---- thresholds (source/rubric.md section 5) ---------------------------------------------------------------------
RAISED_DEG = 10.0             # chosen: raised = within 10 deg of the raised stop (past vertical: it stays up; the rig's
                              # seat rested 1.4 deg short of its stop)
DOWN_DEG = 3.0                # chosen (as toilet_flush): "down" = within 3 deg of resting
LEFT_DEG = 5.0                # chosen (as toilet_flush): a part has left its stop when 5 deg away from it
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a state held for >= 0.2 s
UP_HOLD_S = 0.3               # chosen: a raised part rests up for >= 0.3 s
F_SCRUB = 1.0                 # chosen (as wipe_spill / clean_mirror F_WIPE): scrubbing = head-bowl force >= 1 N ...
V_SCRUB = 0.02                # chosen (as clean_mirror V_WIPE): ... while the head moves >= 2 cm/s
FOOT_TOL = 0.01               # chosen: a wall cell is under the head when within head radius + 1 cm of its centre
SCRUB_FRAC = 0.85             # chosen: "scrubbed" = >= 85 % of the cells had a pass (rig 97.9-100 %)
COV1_ZERO = 0.40              # chosen: X2's coverage part is 0 at 40 % of the cells
PASS2_FULL, PASS2_ZERO = 0.60, 0.20   # chosen: share of cells with >= 2 passes ("scrubbed", not one wipe; rig 85-96 %)
IN_MARGIN = 0.02              # chosen: the head counts inside the holder up to 2 cm above its rim
OUT_M = 0.03                  # chosen: taken out = the head >= 3 cm above the holder's rim or off its axis by > rim r
UPRIGHT_DEG = 15.0            # chosen (as liquid_medicine): "upright" = within 15 deg of vertical
OFF_S = 0.5                   # chosen (as toilet_flush E5): hands off for 0.5 s
CARRY_IN_S = 0.3              # chosen (as liquid_medicine, hole 7): a body link on the brush within 0.3 s before entry
TIME_FULL, TIME_ZERO = 60.0, 120.0     # chosen: no timed data found; ~30-40 s estimated (lid and seat 4 s, brush out
                                       # 3 s, scrubbing 15-25 s, back 3 s, lid 3 s): full at ~1.5-2x, 0 at ~3-4x
LAND_FULL, LAND_ZERO = 120.0, 300.0    # chosen (as toilet_flush CHOICE 3): peak lid angular speed (deg/s) before it lands
SCRUB_F_FULL, SCRUB_F_ZERO = 25.0, 50.0   # chosen: 95th percentile of the head-bowl force while scrubbing (the rig
                                          # scrubbed at a 2.5-4.2 N median, p95 5-6 N; ceramic and bristles are not at
                                          # risk, the cap is against hammering / jabbing)
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)      # derived full band 4.5-6.2 (the grip-load v2, AUTHORING 7.4) / chosen 0-points
STRAY_FULL, STRAY_ZERO = 0.2, 2.0      # chosen: seconds the brush touches anything but the bowl, its holder or a hand
PATH_FULL, PATH_ZERO = K.PATH_FULL, K.PATH_ZERO   # chosen (as tv_remote M6 / the kit)
OBJ_TOUCH_N = K.OBJ_TOUCH_N                       # chosen (as drink_water CHOICE 10): 0.01 N object-object contacts


# ---- scene ----------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        o = C["objects"]
        t = o[TOILET]
        self.seat_up, self.lid_up = float(t["seat"]["up_rad"]), float(t["lid"]["up_rad"])
        bw = t["bowl"]
        self.cells = np.asarray(bw["cells_world"], float)
        self.n_cells = len(self.cells)
        b, h = o[BRUSH], o[HOLDER]
        self.head_r = float(b["head"]["r"])
        self.head_local = np.asarray(b["head"]["local"], float)
        self.h_rin, self.h_rim, self.h_base = float(h["inner_r"]), float(h["rim_z"]), float(h["base_top"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hands(sides=SIDES):
    out = []
    for s_ in sides:
        out += K.hand(s_).links
    return out


def brush_ents(ctx):
    return K.obj_entities(ctx, BRUSH)


def body_on(ctx, ents) -> np.ndarray:
    ents = tuple(ents)
    return ctx.memo(("body_on", ents), lambda: K.touching(ctx, K.body_links(ctx), list(ents)))


def held(ctx) -> np.ndarray:
    """(T,) the brush grasped by either hand (reading 1)."""
    return ctx.memo("held", lambda: K.grasped_by(ctx, "R", BRUSH).holds | K.grasped_by(ctx, "L", BRUSH).holds)


# ---- lid and seat (angles from the logged poses, as toilet_flush) ------------------------------------------------
def hinge_angle(ctx, part) -> np.ndarray:
    def build():
        _, q = K.obj_pose(ctx, part)
        z = S.qrot(q, np.broadcast_to([0.0, 0.0, 1.0], (len(q), 3)))
        return np.arccos(np.clip(z[:, 2], -1.0, 1.0))
    return ctx.memo(("hinge_angle", part), build)


def parts_touch(ctx) -> np.ndarray:
    return ctx.memo("parts_touch", lambda: K.touching(ctx, [LID], [SEAT], threshold=OBJ_TOUCH_N))


def moved_by(ctx, part, links) -> np.ndarray:
    """(T,) `links` on the part, or on the other part while lid and seat touch (hole 15: lifting the seat lifts the lid
    lying on it; pushing the raised lid brings the seat down under it)."""
    other = LID if part == SEAT else SEAT
    def build():
        return K.touching(ctx, list(links), [part]) | (K.touching(ctx, list(links), [other]) & parts_touch(ctx))
    return ctx.memo(("moved_by", part, tuple(links)), build)


def up_rad(ctx, part):
    s = sc(ctx)
    return s.seat_up if part == SEAT else s.lid_up


def e_raised(part):
    def ev(ctx):
        a = hinge_angle(ctx, part)
        up = up_rad(ctx, part)
        held_ = B.held_for(a >= up - RAISED_DEG * DEG, ctx.hz, UP_HOLD_S)
        mv = moved_by(ctx, part, K.body_links(ctx))
        hi = a >= up - RAISED_DEG * DEG
        for f in np.flatnonzero(held_):
            f = int(f)
            low = np.flatnonzero(a[:f + 1] <= LEFT_DEG * DEG)
            start = int(low[-1]) if low.size else 0
            f_up = start + int(np.flatnonzero(hi[start:f + 1])[0])
            if mv[start:f_up + 1].any():             # the body moved it on the way UP (not a later push)
                return f
        return None
    return ev


def e_lid_down(ctx):
    """After the lid was raised (E1) and scrubbing began (E4): within 3 deg of down for 0.2 s, brought down by the body
    since it last left its raised stop (reading 5)."""
    f1, f4 = ctx.event("E1"), ctx.event("E4")
    if f1 is None or f4 is None:
        return None
    s0 = max(f1, f4)
    a = hinge_angle(ctx, LID)
    held_ = B.held_for(a <= DOWN_DEG * DEG, ctx.hz, HOLD_S)
    mv = moved_by(ctx, LID, K.body_links(ctx))
    up = up_rad(ctx, LID)
    for f in np.flatnonzero(held_[s0:]) + s0:
        f = int(f)
        hi = np.flatnonzero(a[:f + 1] >= up - LEFT_DEG * DEG)
        start = int(hi[-1]) if hi.size else 0
        if mv[start:f + 1].any():
            return f
    return None


# ---- brush: head position, holder frame, scrubbing -----------------------------------------------------------------
def head_pos(ctx) -> np.ndarray:
    def build():
        p, q = K.obj_pose(ctx, BRUSH)
        hl = sc(ctx).head_local
        return p + S.qrot(q, np.broadcast_to(hl, (len(q), 3)))
    return ctx.memo("head_pos", build)


def head_in_holder_frame(ctx) -> np.ndarray:
    def build():
        hp, hq = K.obj_pose(ctx, HOLDER)
        return S.qinvrot(hq, head_pos(ctx) - hp)
    return ctx.memo("head_hold", build)


def in_holder(ctx) -> np.ndarray:
    """(T,) the head inside the holder's cup (radially within its inner radius, between its base and 2 cm over the rim)."""
    def build():
        s = sc(ctx)
        loc = head_in_holder_frame(ctx)
        return ((np.linalg.norm(loc[:, :2], axis=1) <= s.h_rin) & (loc[:, 2] >= s.h_base)
                & (loc[:, 2] <= s.h_rim + IN_MARGIN))
    return ctx.memo("in_holder", build)


def out_of_holder(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        loc = head_in_holder_frame(ctx)
        return (loc[:, 2] - s.head_r >= s.h_rim + OUT_M) | (np.linalg.norm(loc[:, :2], axis=1) > s.h_rin + 0.01)
    return ctx.memo("out_of_holder", build)


def e3(ctx):
    """The brush taken out: grasped by a hand with its head out of the holder."""
    return B.first_true(held(ctx) & out_of_holder(ctx), 0)


def head_bowl_force(ctx) -> np.ndarray:
    return ctx.memo("head_bowl_force", lambda: K.force(ctx, [HEAD], [BOWL]))


def head_speed(ctx) -> np.ndarray:
    def build():
        p = head_pos(ctx)
        v = np.zeros(ctx.T)
        v[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) * ctx.hz
        return v
    return ctx.memo("head_speed", build)


def scrubbing(ctx) -> np.ndarray:
    """(T,) reading 3: the head presses the bowl >= 1 N, moves >= 2 cm/s, the brush held in a hand, after E3."""
    def build():
        m = (head_bowl_force(ctx) >= F_SCRUB) & (head_speed(ctx) >= V_SCRUB) & held(ctx)
        f3 = ctx.event("E3")
        if f3 is None:
            return np.zeros(ctx.T, bool)
        m[:f3] = False
        return m
    return ctx.memo("scrubbing", build)


def under_head(ctx) -> np.ndarray:
    """(T, cells) bool: the wall cell within the head's radius + 1 cm of its centre (computed on contact frames)."""
    def build():
        s = sc(ctx)
        out = np.zeros((ctx.T, s.n_cells), bool)
        cand = np.flatnonzero(head_bowl_force(ctx) > OBJ_TOUCH_N)
        if cand.size:
            hp = head_pos(ctx)[cand]
            d = np.linalg.norm(hp[:, None, :] - s.cells[None, :, :], axis=2)
            out[cand] = d <= s.head_r + FOOT_TOL
        return out
    return ctx.memo("under_head", build)


def passes(ctx) -> np.ndarray:
    """(T, cells) int: cumulative scrubbing passes per cell (clean_mirror's visit rule, hole 3: a pass = a VISIT of the
    head's footprint to a cell, counted once if the head scrubs on any frame of the visit; wiggling in place adds no
    new cells)."""
    def build():
        inside = under_head(ctx)
        T = inside.shape[0]
        w = scrubbing(ctx)
        enter = inside & ~np.vstack([np.zeros((1, inside.shape[1]), bool), inside[:-1]])
        cov = inside & w[:, None]
        cs = np.cumsum(cov, axis=0, dtype=np.int32)
        cs_prev = np.vstack([np.zeros((1, cs.shape[1]), np.int32), cs[:-1]])
        start = np.maximum.accumulate(np.where(enter, np.arange(T, dtype=np.int32)[:, None], 0), axis=0)
        base = np.take_along_axis(cs_prev, start, axis=0)
        first = cov & (cs - base == 1)
        return np.cumsum(first, axis=0, dtype=np.int32)
    return ctx.memo("passes", build)


def cov(ctx, n: int) -> np.ndarray:
    return ctx.memo(("cov", n), lambda: (passes(ctx) >= n).mean(axis=1))


def e4(ctx):
    return B.first_true(scrubbing(ctx) & under_head(ctx).any(axis=1), ctx.event("E3"))


def e5(ctx):
    f4 = ctx.event("E4")
    return None if f4 is None else B.first_true(cov(ctx, 1) >= SCRUB_FRAC, f4)


def brush_tilt(ctx) -> np.ndarray:
    return ctx.memo("brush_tilt", lambda: K.tilt(ctx, BRUSH))


def at_rest_in_holder(ctx) -> np.ndarray:
    def build():
        return (in_holder(ctx) & (brush_tilt(ctx) <= UPRIGHT_DEG * DEG) & K.still(ctx, BRUSH)
                & ~body_on(ctx, brush_ents(ctx)))
    return ctx.memo("at_rest_in_holder", build)


def e6(ctx):
    """Reading 4: after scrubbing began (E4), the brush at rest upright in the holder, no body link for 0.5 s, carried
    in (a body link on it within 0.3 s before its last entry: hole 7)."""
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    f = B.first_held(at_rest_in_holder(ctx), ctx.hz, OFF_S, f4 + 1)
    if f is None:
        return None
    outs = np.flatnonzero(~in_holder(ctx)[:f + 1])
    if not outs.size:
        return None
    entry = int(outs[-1]) + 1
    n = B.n_frames(CARRY_IN_S, ctx.hz)
    return f if body_on(ctx, brush_ents(ctx))[max(0, entry - n):entry + 1].any() else None


def e8(ctx):
    f7 = ctx.event("E7")
    if f7 is None:
        return None
    off = B.first_held(~body_on(ctx, [LID, SEAT, LEVER, HOLDER] + list(brush_ents(ctx))), ctx.hz, OFF_S, f7 + 1)
    if off is None:
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), off)


EVENTS = [
    Event("E1", "Lid raised", e_raised(LID), "the lid within 10 deg of its raised stop for 0.3 s, a body link on it (or on "
                                             "the seat while they touch) since it left down"),
    Event("E2", "Seat raised", e_raised(SEAT), "the seat within 10 deg of its raised stop for 0.3 s, a body link on it (or "
                                               "on the lid while they touch) since it left down"),
    Event("E3", "Brush taken out", e3, "the brush grasped by a hand, its head >= 3 cm above the holder's rim or off its axis"),
    Event("E4", "Scrubbing starts", e4, "after E3: the held brush's head presses the bowl >= 1 N while moving >= 2 cm/s"),
    Event("E5", "Bowl scrubbed", e5, "after E4: >= 85 % of the 48 bowl wall cells had a scrubbing pass"),
    Event("E6", "Brush back in its holder", e6, "after E4: the head inside the holder, brush upright (<= 15 deg) and "
                                                "still, no body link for 0.5 s, carried in (a body link within 0.3 s "
                                                "before entry)"),
    Event("E7", "Lid down", e_lid_down, "after E1 and E4: the lid within 3 deg of down for 0.2 s, brought down by the "
                                        "body (on the lid, or on the seat while they touch)"),
    Event("E8", "Hands home", e8, "after E7: no body link on the lid, seat, brush or holder for 0.5 s, then both wrists "
                                  "within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -------------------------------------------------------------------------------------------------------
def first_touch(ctx):
    def build():
        out = []
        for side in SIDES:
            idx = np.flatnonzero(K.touching(ctx, K.hand(side).links, [LID, SEAT] + list(brush_ents(ctx))))
            if idx.size:
                out.append((int(idx[0]), side))
        return min(out) if out else (None, "R")
    return ctx.memo("first_touch", build)


def check_time(ctx):
    f1, fe = first_touch(ctx)[0], ctx.event("E8")
    ons = [o for o in (K.onset(ctx, s_, 0, f1) for s_ in SIDES) if o is not None] if f1 is not None else []
    if fe is None or not ons:
        return ItemResult(0.0, {"end": fe}, "Not timed: " + ("E8 was not detected." if fe is None else "no onset."))
    fs = min(ons)
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole action took {dur:.1f} s (from the first wrist onset at {ctx.t[fs]:.2f} s to E8; full "
                      f"credit <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_plausible(ctx):
    f, side = first_touch(ctx)
    return K.check_plausibility([BRUSH], reach=(side, ("onset", lambda c: f), lambda c: f))(ctx)


def check_reach(ctx):
    f, side = first_touch(ctx)
    fs = K.onset(ctx, side, 0, f) if f is not None else None
    if f is None or fs is None or f <= fs:
        return ItemResult(0.0, {}, "No reach to the lid, seat or brush detected.")
    p = K.link_pose(ctx, K.hand(side).palm)[0][fs:f + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho},
                      f"The first reach: path / straight line = {rho:.2f} (full credit <= {PATH_FULL}, 0 at {PATH_ZERO}).")


def check_homes(ctx):
    r, l_ = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult((r.score + l_.score) / 2, {"R": r.evidence, "L": l_.evidence}, f"{r.note} {l_.note}")


def check_scrub_force(ctx):
    w = scrubbing(ctx)
    if not w.any():
        return ItemResult(0.0, {}, "The brush never scrubbed the bowl, so no scrubbing force to judge (hole 20).")
    f4 = ctx.event("E4")
    lo = f4 if f4 is not None else int(np.flatnonzero(w)[0])
    last = int(np.flatnonzero(w)[-1])
    F = head_bowl_force(ctx)[lo:last + 1]
    F = F[F > OBJ_TOUCH_N]
    p95 = float(np.percentile(F, 95)) if F.size else 0.0
    med = float(np.median(F)) if F.size else 0.0
    return ItemResult(B.ramp(p95, SCRUB_F_FULL, SCRUB_F_ZERO), {"p95_N": p95, "median_N": med},
                      f"Head-bowl force while scrubbing: median {med:.1f} N, 95th percentile {p95:.1f} N (full credit "
                      f"<= {SCRUB_F_FULL:.0f} N, 0 at {SCRUB_F_ZERO:.0f} N).")


def carry_frames(ctx) -> np.ndarray:
    """(T,) the brush held up by a hand and touching nothing but the body (in the air: no bowl, holder or floor)."""
    def build():
        s_ents = brush_ents(ctx)
        other = K.touching(ctx, list(s_ents), [BOWL, HOLDER, TOILET, SEAT, LID, "floor"], threshold=OBJ_TOUCH_N)
        return held(ctx) & ~other & out_of_holder(ctx)
    return ctx.memo("carry_frames", build)


def check_grip(ctx):
    """C2: the grip / load v2 (AUTHORING 7.4) on the carry frames only (the bowl's push dominates while scrubbing)."""
    sel = carry_frames(ctx)
    m = float(K.obj_const(ctx, BRUSH)["mass"])
    best = None
    for side in SIDES:
        ss = sel & K.grasped_by(ctx, side, BRUSH).holds
        if ss.sum() < 3:
            continue
        p, _ = K.obj_pose(ctx, BRUSH)
        acc = np.gradient(np.gradient(p, axis=0), axis=0) * ctx.hz ** 2
        load = m * np.linalg.norm(acc - np.array([0.0, 0.0, -9.81]), axis=-1)
        F = K.force(ctx, K.hand(side).links, list(brush_ents(ctx)))
        r = float(np.median(F[ss] / np.maximum(load[ss], 1e-6)))
        if best is None or ss.sum() > best[2]:
            best = (side, r, int(ss.sum()))
    if best is None:
        return ItemResult(0.0, {}, "The brush was never carried in the air by a hand: grip / load not measured.")
    sc_ = K.band(best[1], *GRIP_BAND)
    return ItemResult(sc_, {"side": best[0], "ratio": best[1], "n": best[2]},
                      f"Grip / load on the brush while carried: {best[1]:.1f} ({best[0]} hand, median over {best[2]} "
                      f"frames; full credit {GRIP_BAND[1]:g}-{GRIP_BAND[2]:g}, 0 below {GRIP_BAND[0]:g} or above "
                      f"{GRIP_BAND[3]:g}).")


def check_stray(ctx):
    """C4: from the take-out to the return, the brush touches only the bowl, its holder and the body (hygiene: not the
    floor, the seat, the lid or the rim's outside)."""
    f3 = ctx.event("E3")
    f6 = ctx.event("E6")
    end = f6 if f6 is not None else ctx.T - 1
    bad = K.touching(ctx, list(brush_ents(ctx)), [TOILET, SEAT, LID, LEVER, "floor"], threshold=OBJ_TOUCH_N)
    t_bad = float(bad[f3:end + 1].sum()) / ctx.hz
    return ItemResult(B.ramp(t_bad, STRAY_FULL, STRAY_ZERO), {"seconds": t_bad},
                      f"The brush touched something other than the bowl, its holder or a hand for {t_bad:.2f} s between "
                      f"the take-out and the return (full credit <= {STRAY_FULL} s, 0 at {STRAY_ZERO} s).")


REBOUND_FAR = 15 * DEG          # CHOICE ST-Q1 (chosen): "far from closed" = 15 deg (5 x the closed band); a part
                                # that rebounds less than this off its stop is still in the same closing


def slam_lo(q, f: int, band: float, far: float, pre_n: int) -> int:
    """CHOICE ST-Q1 (rebound note): the closing-speed window opens `pre_n` frames before the FIRST entry into
    the closed band since the part was last >= `far` from closed, not before the final entry. A slam that rebounds out
    of the band and is then closed gently is still read."""
    k = np.flatnonzero(q[:f + 1] >= far)
    if not k.size:                                # never far from closed: the final entry, as before
        return max(0, f - pre_n)
    s0 = int(k[-1])
    e = np.flatnonzero(q[s0:f + 1] < band)
    return max(0, (s0 + int(e[0]) if e.size else f) - pre_n)


def check_land(ctx):
    f = ctx.event("E7")
    if f is None:
        return ItemResult(0.0, {}, "The lid was not brought down after scrubbing (E7).")
    a = hinge_angle(ctx, LID)
    lo = slam_lo(a, f, DOWN_DEG * DEG, REBOUND_FAR, B.n_frames(HOLD_S + 0.3, ctx.hz))   # CHOICE ST-Q1
    w = np.abs(np.gradient(a) * ctx.hz)[lo:f + 1] / DEG
    vm = float(w.max()) if w.size else 0.0
    return ItemResult(B.ramp(vm, LAND_FULL, LAND_ZERO), {"peak_deg_s": vm},
                      f"The lid landed at up to {vm:.0f} deg/s (full credit <= {LAND_FULL:.0f}, 0 at {LAND_ZERO:.0f}).")


def check_by_hand(ctx):
    """C6: the lid and the seat were raised with a hand (manner; the events accept any body link)."""
    hl = hands()
    sc_, notes = 0.0, []
    for part, eid in ((LID, "E1"), (SEAT, "E2")):
        f = ctx.event(eid)
        nm = part.split("_")[1]
        if f is None:
            notes.append(f"{nm} not raised")
            continue
        ok = bool(moved_by(ctx, part, hl)[:f + 1].any())
        sc_ += 0.5 * ok
        notes.append(f"{nm} raised {'by hand' if ok else 'without a hand'}")
    return ItemResult(sc_, {}, "; ".join(notes).capitalize() + " (half the item each).")


def check_raised(ctx):
    a, b = ctx.event("E1"), ctx.event("E2")
    sc_ = 0.5 * (a is not None) + 0.5 * (b is not None)
    return ItemResult(sc_, {"E1": a, "E2": b},
                      f"Lid {'raised at ' + ctx.fmt_t(a) if a is not None else 'not raised'}; seat "
                      f"{'raised at ' + ctx.fmt_t(b) if b is not None else 'not raised'} (half the item each).")


def check_scrubbed(ctx):
    c1 = float(cov(ctx, 1)[-1])
    c2 = float(cov(ctx, 2)[-1])
    a = B.ramp(c1, SCRUB_FRAC, COV1_ZERO)
    b = B.ramp(c2, PASS2_FULL, PASS2_ZERO)
    return ItemResult(0.7 * a + 0.3 * b, {"cov1": c1, "cov2": c2},
                      f"Bowl wall cells scrubbed at least once: {100 * c1:.0f} % (full >= {100 * SCRUB_FRAC:.0f} %, 0 at "
                      f"{100 * COV1_ZERO:.0f} %; 70 % of the item); at least twice: {100 * c2:.0f} % (full >= "
                      f"{100 * PASS2_FULL:.0f} %, 0 at {100 * PASS2_ZERO:.0f} %; 30 %).")


def end_lid(ctx, f):
    return bool(hinge_angle(ctx, LID)[f] <= DOWN_DEG * DEG)


def end_seat(ctx, f):
    return bool(hinge_angle(ctx, SEAT)[f] <= DOWN_DEG * DEG)


def end_brush(ctx, f):
    """CHOICE ST-1: the brush-in-holder share needs the return itself (E6: carried in and let go), so a brush that
    reached the holder uncarried earns no end-state share either."""
    return bool(ctx.event("E6") is not None and in_holder(ctx)[f] and brush_tilt(ctx)[f] <= UPRIGHT_DEG * DEG)


def end_holder(ctx, f):
    return bool(K.tilt(ctx, HOLDER)[f] <= UPRIGHT_DEG * DEG)


def end_hands_off(ctx, f):
    return not bool(body_on(ctx, [LID, SEAT, LEVER, HOLDER] + list(brush_ents(ctx)))[f])


def allowed(ctx) -> dict:
    tparts = [TOILET, BOWL, SEAT, LID, LEVER]
    # hole 18: forearms / upper arms may rest on the toilet being worked (the rim, the raised seat)
    return {**K.ALLOWED_STANDING, "hands": tparts + list(brush_ents(ctx)) + [HOLDER],
            "forearms": tparts, "R_arm": tparts, "L_arm": tparts}


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order (lid and seat up, scrub, brush back, lid down)", 4,
         K.check_order([("E1", "<", "E4"), ("E2", "<", "E4"), ("E3", "<", "E4"), ("E4", "<", "E5"),
                        ("E5", "<", "E6"), ("E6", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Whole body", "The person stays standing and balanced (no step, no fall)", 8,
         K.check_stance(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, check_plausible, multiplier="progress"),
    Item("M5", "motion", "Both hands", "The arms hang again at the end", 2, check_homes,
         gate=K.gate_event("E7", "lid down after scrubbing"), gate_label="E7"),
    Item("M6", "motion", "First hand", "The hand reaches toward the toilet or the brush directly", 2, check_reach),
    # ---- Contact (30)
    Item("C1", "contact", "Brush", "The bowl is scrubbed with person-like force (not hammered)", 6, check_scrub_force),
    Item("C2", "contact", "Hand", "Person-like grip on the brush while carrying it", 5, check_grip),
    Item("C3", "contact", "All links", "Only the hands touch the toilet, brush and holder; the feet stay on the floor", 6,
         lambda c: K.check_allowed_contacts(allowed(c))(c), multiplier="progress"),
    Item("C4", "contact", "Brush", "The brush goes only into the bowl and back into its holder", 5, check_stray,
         gate=K.gate_event("E4", "scrubbing"), gate_label="E4"),
    Item("C5", "contact", "Lid", "The lid is lowered, not dropped or slammed", 4, check_land),
    Item("C6", "contact", "Hands", "The lid and the seat are raised with a hand", 4, check_by_hand),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Lid and seat", "\"Lift the lid and seat\"", 6, check_raised),
    Item("X2", "manipulation", "Bowl", "\"Scrub the bowl with the brush\" (success: bowl scrubbed)", 15, check_scrubbed),
    Item("X3", "manipulation", "Brush", "\"Return the brush to its holder\" (success)", 10,
         K.check_event("E6", "Brush back in its holder at {t}.", "The brush was not returned to its holder after "
                                                                 "scrubbing (E6).")),
    Item("X4", "manipulation", "Lid", "\"Lower the lid\" (success: lid down)", 8,
         K.check_event("E7", "Lid down at {t}.", "The lid was not lowered after scrubbing (E7).")),
    Item("X5", "manipulation", "Scene", "End state: lid and seat down, brush upright in its upright holder, hands off", 6,
         K.check_end_state({"lid down": end_lid, "seat down": end_seat, "brush in its holder": end_brush,
                            "holder upright": end_holder, "hands off": end_hands_off}),
         gate=K.gate_event("E7", "lid down after scrubbing"), gate_label="E7"),
]


def build_rubric() -> Rubric:
    return Rubric(task="scrub_toilet", title="Scrub the toilet bowl", items=list(ITEMS), events=list(EVENTS))
