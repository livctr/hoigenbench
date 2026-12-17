"""clean_mirror rubric (ADL-063): tasks/clean_mirror/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K), liquid_medicine's cabinet signals and wipe_spill's spray / wiping-pass signals.

100 = Motion 25 + Contact 30 + Manipulation 45. No liquid is simulated:
- "Spray the mirror" = a logged trigger stroke re-checked from the log: pulled by an index / middle finger of the hand
  that holds the lifted bottle, the nozzle's centre line hitting the glass within the spray's reach.
- "Wipe it in overlapping strokes until streak-free" = a measured proxy: >= DRY_FRAC of the glass's cells covered
  >= DRY_PASSES times by the pad's face while it is held, pressed flat on the mirror and moving, counted from the
  first valid spray (half credit for a dry wipe with no valid spray).
Judgment calls (numbering = source/rubric.md section 6 = text.md "Ambiguities and readings"); either hand for every
step (AUTHORING 14.1: the ADL names no hand).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
CAB, BOT, PAD, MIR = "cabinet", "bottle", "cloth", "mirror"
SIDES = ("R", "L")

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp or a release held >= 0.2 s
DOOR_OPEN = 45 * DEG          # chosen (as refill_soap / liquid_medicine): wide enough to take the items out
DOOR_SHUT = 1.5 * DEG         # derived (as liquid_medicine: the catch's rated gap 0.4 deg + a chosen margin)
DOOR_XCHECK = 3 * DEG         # chosen (as liquid_medicine): pose-derived and logged door angles agree within 3 deg
HAND_BEFORE_S = 1.0           # chosen (as liquid_medicine): a door crossing counts with a body link on the door in the 1 s before
CARRY_IN_S = 0.3              # chosen (as liquid_medicine, hole 7): a body link on the item within 0.3 s before it enters
LIFT_M = 0.02                 # chosen (as wipe_spill): the bottle >= 2 cm above its start and off every support when spraying
SPRAY_TILT = 60 * DEG         # chosen (as wipe_spill): a stroke counts with the bottle within 60 deg of upright (dip tube)
TILT_FULL = 45 * DEG          # chosen (as wipe_spill): M6 full credit within 45 deg
SPRAYS_FULL, SPRAYS_ZERO = 4, 8     # chosen (as wipe_spill): 1-4 sprays full credit, 8 or more none (soaking)
F_WIPE = 1.0                  # chosen (as wipe_spill): wiping = pad-mirror normal force >= 1 N ...
V_WIPE = 0.02                 # chosen (as wipe_spill): ... while the pad moves >= 2 cm/s ...
FLAT_DEG = 30.0               # chosen: ... with its face within 30 deg of the glass (not wiping with an edge)
FOOT_TOL = 0.01               # chosen: a glass cell is under the pad when within the face's outline and <= 1 cm off its plane
CELL = 0.015                  # chosen: 1.5 cm grid over the glass (24 x 19 cells; the pad is 15 cm)
DRY_PASSES = 2                # chosen (as wipe_spill): "overlapping strokes" = every cell wiped at least twice ...
DRY_FRAC = 0.90               # chosen (as wipe_spill): ... over 90 % of the glass ("streak-free" proxy)
DRY_WIPE_CREDIT = 0.5         # chosen: a wipe with no valid spray before it (a dry cloth) earns half of X5
F_HI_FULL, F_HI_ZERO = 15.0, 30.0   # chosen (as wipe_spill): median wiping pressure cap (C3), no human data
HAND_GLASS_FULL, HAND_GLASS_ZERO = 0.05, 0.20   # chosen (source/rubric.md section 9): bare-hand time on the glass as a share of the
                                                 # wiping window (C4): fingertips at the 15 cm pad's edge may brush it
MOVE_V = 0.01                 # chosen (source/rubric.md section 9): the bottle 'moves' at > 1 cm/s (C1 judges only moving frames)
TIME_FULL, TIME_ZERO = 60.0, 120.0  # estimate: a person ~40 s for this small mirror (no timed source; rubric.md M3) / chosen 2x
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)   # derived full band 4.5-6.2 (grip-load v2, AUTHORING 7.4) / chosen 0-points
UPRIGHT_DEG = 15.0            # chosen (as liquid_medicine): "upright" = within 15 deg of vertical
TIP_DEG = 45.0                # chosen (as wipe_spill): knocked over = tilted > 45 deg while no body link holds it

ALLOWED_BASE = [CAB, f"{CAB}_door", f"{CAB}_mount", BOT, f"{BOT}_trig", PAD, MIR, "table:top"]
ALLOWED = {**K.ALLOWED_SEATED, "hands": ALLOWED_BASE,
           # hole 18: forearms and upper arms may rest on the cabinet being worked and on the mirror's frame
           "R_arm": [CAB, f"{CAB}_door", f"{CAB}_mount", MIR, "table:top"],
           "L_arm": [CAB, f"{CAB}_door", f"{CAB}_mount", MIR, "table:top"]}


# ---- scene ------------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        o = C["objects"]
        cab = o[CAB]
        self.mount = cab["mount"]["entity"]
        self.door = cab["moving"]["entity"]
        bw = cab["mount"]["box_world"]
        self.box_c, self.box_h = np.asarray(bw["centre"], float), np.asarray(bw["half"], float)
        self.box_q = np.asarray(bw["quat"], float)
        b = o[BOT]
        self.noz = np.asarray(b["nozzle_local"], float)
        self.noz_ax = np.asarray(b["nozzle_axis_local"], float)
        self.reach = float(b["spray_reach_m"])
        self.trig = b["trigger"]["entity"]
        m = o[MIR]
        self.face_y = float(m["face_y"])
        self.gx, self.gz = (np.asarray(m["glass"]["x"], float), np.asarray(m["glass"]["z"], float))
        p = o[PAD]
        self.pad_half = 0.5 * np.asarray(p["size"], float)
        xs = np.arange(self.gx[0] + CELL / 2, self.gx[1], CELL)
        zs = np.arange(self.gz[0] + CELL / 2, self.gz[1], CELL)
        X, Z = np.meshgrid(xs, zs)
        self.cells = np.stack([X.ravel(), np.full(X.size, self.face_y), Z.ravel()], -1)


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hands(sides=SIDES):
    return [l for s in sides for l in K.hand(s).links]


def body_on(ctx, obj):
    return ctx.memo(("body_on", obj), lambda: K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, obj)))


def held(ctx, obj):
    """Grasped by EITHER hand (hole 13: a handover keeps it held)."""
    return ctx.memo(("held", obj), lambda: K.grasped_by(ctx, "R", obj).holds | K.grasped_by(ctx, "L", obj).holds)


def recent(mask, n):
    c = np.concatenate([[0], np.cumsum(mask)])
    idx = np.arange(len(mask))
    return (c[idx + 1] - c[np.maximum(0, idx - n)]) > 0


# ---- door (as liquid_medicine) ----------------------------------------------------------------------------------------
def door_angle(ctx):
    def build():
        _, q = K.obj_pose(ctx, CAB)
        return np.abs(S.relative_yaw(np.broadcast_to(q[0], q.shape), q))
    return ctx.memo("door_angle", build)


def door_xcheck(ctx):
    q = K.extra(ctx, f"{CAB}_q")
    if q is None:
        return np.ones(ctx.T, bool)
    return np.abs(np.abs(q) - door_angle(ctx)) <= DOOR_XCHECK


def body_on_door(ctx):
    s = sc(ctx)
    return ctx.memo("body_on_door", lambda: recent(K.touching(ctx, K.body_links(ctx), [CAB, s.door]),
                                                    B.n_frames(HAND_BEFORE_S, ctx.hz)))


def e1(ctx):
    return B.first_true((door_angle(ctx) >= DOOR_OPEN) & door_xcheck(ctx) & body_on_door(ctx))


# ---- items in / out of the cabinet -------------------------------------------------------------------------------------
def in_cabinet(ctx, obj):
    def build():
        s = sc(ctx)
        p, _ = K.obj_pose(ctx, obj)
        loc = S.qinvrot(np.broadcast_to(s.box_q, (len(p), 4)), p - s.box_c)
        return np.all(np.abs(loc) <= s.box_h + 1e-3, axis=-1)
    return ctx.memo(("in_cab", obj), build)


def taken_out(ctx, obj):
    """The first exit from the carcass after E1, with a body link on the item within 0.2 s (any hand shape: hole 5)."""
    f1 = ctx.event("E1")
    if f1 is None:
        return None
    ex = B.first_true(~in_cabinet(ctx, obj), f1)
    if ex is None:
        return None
    n = B.n_frames(HOLD_S, ctx.hz)
    return ex if body_on(ctx, obj)[max(0, ex - n):min(ctx.T, ex + n + 1)].any() else None


def e2(ctx):
    return taken_out(ctx, BOT)


def e3(ctx):
    return taken_out(ctx, PAD)


# ---- the spray (wipe_spill's re-check, aimed at the glass) -----------------------------------------------------------
def stroke_frames(ctx) -> list[int]:
    v = K.extra(ctx, f"{BOT}_strokes")
    if v is None:
        return []
    return [int(f) for f in np.flatnonzero(np.diff(np.r_[v[0], v]) > 0.5)]


def strokes(ctx) -> list[dict]:
    """Every logged pump stroke, re-checked: which hand holds the lifted bottle, did its index / middle finger pull the
    trigger in the 0.3 s before, where does the nozzle's centre line meet the mirror plane (from the logged pose)."""
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, BOT)
        lifted = K.lifted(ctx, BOT, LIFT_M)
        tilt = K.tilt(ctx, BOT)
        grips = {sd: K.grasped_by(ctx, sd, BOT).holds for sd in SIDES}
        trig = {sd: K.touching(ctx, [l for f_ in ("index", "middle") for l in K.hand(sd).fingers[f_]], s.trig)
                for sd in SIDES}
        out = []
        for f in stroke_frames(ctx):
            w = slice(max(0, f - int(0.3 * ctx.hz)), f + 1)
            holder = next((sd for sd in SIDES if grips[sd][f]), None)
            pulled = holder is not None and bool(trig[holder][w].any())
            nz = p[f] + S.qrot(q[f], s.noz)
            ax = S.qrot(q[f], s.noz_ax)
            hit, dist = None, np.inf
            if ax[1] > 1e-6 and nz[1] < s.face_y:
                lam = (s.face_y - nz[1]) / ax[1]
                hit = nz + lam * ax
                dist = float(lam)
            on_glass = hit is not None and s.gx[0] <= hit[0] <= s.gx[1] and s.gz[0] <= hit[2] <= s.gz[1]
            out.append({"f": f, "holder": holder, "pulled": pulled, "held": holder is not None and bool(lifted[f]),
                        "tilt": float(tilt[f]), "dist": dist, "hit": None if hit is None else hit.tolist(),
                        "aimed": bool(on_glass and dist <= s.reach and tilt[f] <= SPRAY_TILT)})
        return out
    return ctx.memo("strokes", build)


def e4(ctx):
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    ok = [st["f"] for st in strokes(ctx) if st["pulled"] and st["held"] and st["aimed"] and st["f"] > f2]
    return ok[0] if ok else None


# ---- wiping (wipe_spill's passes, on the vertical glass) --------------------------------------------------------------
def pad_on_mirror(ctx):
    return ctx.memo("pad_on_mirror", lambda: K.force(ctx, K.obj_entities(ctx, PAD), MIR))


def flat(ctx):
    def build():
        _, q = K.obj_pose(ctx, PAD)
        n = S.qrot(q, np.broadcast_to([0.0, 0.0, 1.0], (len(q), 3)))
        return np.abs(n[:, 1]) >= np.cos(FLAT_DEG * DEG)
    return ctx.memo("flat", build)


def wiping(ctx) -> np.ndarray:
    def build():
        p, _ = K.obj_pose(ctx, PAD)
        v = np.zeros(ctx.T)
        v[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) * ctx.hz
        return (pad_on_mirror(ctx) >= F_WIPE) & (v >= V_WIPE) & body_on(ctx, PAD) & flat(ctx)
    return ctx.memo("wiping", build)


def under_pad(ctx) -> np.ndarray:
    """(T, cells) bool: the cell lies inside the pad face's outline and <= FOOT_TOL off its plane, the pad flat and
    touching the mirror (by position; computed only on those frames)."""
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, PAD)
        cand = np.flatnonzero(flat(ctx) & (pad_on_mirror(ctx) > K.OBJ_TOUCH_N))
        out = np.zeros((ctx.T, len(s.cells)), bool)
        for f in cand:
            loc = S.qinvrot(np.broadcast_to(q[f], (len(s.cells), 4)), s.cells - p[f])
            out[f] = ((np.abs(loc[:, 0]) <= s.pad_half[0]) & (np.abs(loc[:, 1]) <= s.pad_half[1])
                      & (np.abs(loc[:, 2]) <= s.pad_half[2] + FOOT_TOL))
        return out
    return ctx.memo("under_pad", build)


def pass_start(ctx):
    """Passes count from the first valid spray (E4); with no valid spray, from the cloth's take-out (a dry wipe)."""
    f4 = ctx.event("E4")
    return f4 if f4 is not None else ctx.event("E3")


def passes(ctx) -> np.ndarray:
    """(T,) the share of glass cells visited >= DRY_PASSES times so far by the wiping pad (as wipe_spill: a
    pass = a VISIT of the pad's face to a cell, counted once if the pad is wiping on any frame of the visit)."""
    def build():
        f0 = pass_start(ctx)
        if f0 is None:
            return np.zeros(ctx.T)
        inside = under_pad(ctx).copy()
        inside[:f0] = False
        T = inside.shape[0]
        w = wiping(ctx)
        enter = inside & ~np.vstack([np.zeros((1, inside.shape[1]), bool), inside[:-1]])
        cov = inside & w[:, None]
        cs = np.cumsum(cov, axis=0, dtype=np.int32)
        cs_prev = np.vstack([np.zeros((1, cs.shape[1]), np.int32), cs[:-1]])
        start = np.maximum.accumulate(np.where(enter, np.arange(T, dtype=np.int32)[:, None], 0), axis=0)
        base = np.take_along_axis(cs_prev, start, axis=0)
        first = cov & (cs - base == 1)
        cnt = np.cumsum(first, axis=0, dtype=np.int32)
        return (cnt >= DRY_PASSES).mean(axis=1)
    return ctx.memo("passes", build)


def e5(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    return B.first_true(wiping(ctx) & under_pad(ctx).any(axis=1), f3)


def e6(ctx):
    f5 = ctx.event("E5")
    return None if f5 is None else B.first_true(passes(ctx) >= DRY_FRAC, f5)


# ---- returns ----------------------------------------------------------------------------------------------------------
def at_rest_in(ctx, obj, upright: bool):
    s = sc(ctx)
    m = (in_cabinet(ctx, obj) & K.still(ctx, obj)
         & K.touching(ctx, K.obj_entities(ctx, obj), s.mount, threshold=K.OBJ_TOUCH_N) & ~body_on(ctx, obj))
    if upright:
        m &= K.tilt(ctx, obj) <= UPRIGHT_DEG * DEG
    return m


def returned(ctx, obj, after, upright):
    """Back in the carcass at rest, no body link for 0.2 s (hole 9), carried in: a body link on it in the 0.3 s before
    its last entry (hole 7)."""
    starts = [e for e in after if e is not None]
    if not starts:
        return None
    f = B.first_held(at_rest_in(ctx, obj, upright), ctx.hz, HOLD_S, max(starts) + 1)
    if f is None:
        return None
    outs = np.flatnonzero(~in_cabinet(ctx, obj)[:f + 1])
    if not outs.size:
        return None
    entry = int(outs[-1]) + 1
    n = B.n_frames(CARRY_IN_S, ctx.hz)
    return f if body_on(ctx, obj)[max(0, entry - n):entry + 1].any() else None


def e7(ctx):
    if ctx.event("E2") is None:
        return None
    return returned(ctx, BOT, (ctx.event("E2"), ctx.event("E4")), True)


def e8(ctx):
    if ctx.event("E3") is None:
        return None
    return returned(ctx, PAD, (ctx.event("E3"), ctx.event("E5")), False)


def e9(ctx):
    back = [e for e in (ctx.event("E7"), ctx.event("E8")) if e is not None]
    start = max(back) if back else ctx.event("E1")
    if start is None:
        return None
    shut = (door_angle(ctx) <= DOOR_SHUT) & door_xcheck(ctx) & body_on_door(ctx)
    return B.first_true(shut, start + 1)


def e10(ctx):
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), B.after(ctx.event("E9")))


EVENTS = [
    Event("E1", "Cabinet door opened", e1, "door angle (from the handle pose) >= 45 deg, matching the fixture's angle, "
                                           "a body link on the door in the 1 s before"),
    Event("E2", "Spray bottle taken out", e2, "after E1: the bottle leaves the carcass with a body link on it (0.2 s)"),
    Event("E3", "Cloth taken out", e3, "after E1: the cloth leaves the carcass with a body link on it (0.2 s)"),
    Event("E4", "Mirror sprayed", e4, "after E2: a pump stroke pulled by an index / middle finger of the hand holding "
                                      "the lifted bottle (0.3 s), the nozzle's centre line meeting the glass within "
                                      "0.6 m, the bottle within 60 deg of upright"),
    Event("E5", "Wiping started", e5, "after E3: the cloth held, pressed (>= 1 N) flat on the mirror and moving, its "
                                      "face over the glass"),
    Event("E6", "Mirror clean (proxy)", e6, "after E5: 90 % of the glass wiped twice (passes from the first spray)"),
    Event("E7", "Spray bottle back in", e7, "after E2 (and E4): inside the carcass on its panels, upright, still, no "
                                            "body link for 0.2 s; carried in (a body link in the 0.3 s before it "
                                            "entered)"),
    Event("E8", "Cloth back in", e8, "after E3 (and E5): inside the carcass on its panels, still, no body link for "
                                     "0.2 s; carried in"),
    Event("E9", "Door closed", e9, "after E7 and E8 (whichever happened; else E1): door angle <= 1.5 deg with a body "
                                   "link on the door in the 1 s before"),
    Event("E10", "Hands home", e10, "after E9: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def scored_stroke(ctx):
    f4 = ctx.event("E4")
    st = [x for x in strokes(ctx) if x["f"] == f4]
    return st[0] if st else None


def check_sprays(ctx):
    n = len(strokes(ctx))
    s = 1.0 if 1 <= n <= SPRAYS_FULL else (0.0 if n >= SPRAYS_ZERO or n == 0 else
                                            (SPRAYS_ZERO - n) / (SPRAYS_ZERO - SPRAYS_FULL))
    return ItemResult(s, {"strokes": n}, f"{n} spray strokes (full credit 1-{SPRAYS_FULL}, 0 at >= {SPRAYS_ZERO}).")


def check_spray_tilt(ctx):
    st = scored_stroke(ctx)
    if st is None:
        return ItemResult(0.0, {}, "No valid spray.")
    return ItemResult(B.ramp(st["tilt"], TILT_FULL, SPRAY_TILT), {"tilt_deg": np.degrees(st["tilt"])},
                      f"The bottle was tilted {np.degrees(st['tilt']):.0f} deg at the spray (full credit <= "
                      f"{np.degrees(TILT_FULL):.0f} deg, 0 at {np.degrees(SPRAY_TILT):.0f} deg).")


def check_home_both(ctx):
    r = [K.check_home(sd)(ctx) for sd in SIDES]
    return ItemResult(0.5 * (r[0].score + r[1].score), {"R": r[0].evidence, "L": r[1].evidence},
                      f"{r[0].note} {r[1].note}")


def door_hand(ctx):
    f = B.first_true(K.touching(ctx, hands(("L",)), [CAB, sc(ctx).door]))
    g = B.first_true(K.touching(ctx, hands(("R",)), [CAB, sc(ctx).door]))
    return "L" if f is not None and (g is None or f < g) else "R"


def check_reach(ctx):
    """tv_remote M6's path ratio for the first reach: from the door hand's movement onset to its first door touch."""
    side = door_hand(ctx)
    fe = B.first_true(K.touching(ctx, hands((side,)), [CAB, sc(ctx).door]))
    fs = K.onset(ctx, side, 0, fe) if fe is not None else None
    if fe is None or fs is None or fe <= fs:
        return ItemResult(0.0, {}, "No reach to the cabinet door detected (movement onset or the touch missing).")
    p = K.link_pose(ctx, K.hand(side).palm)[0][fs:fe + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, K.PATH_FULL, K.PATH_ZERO), {"rho": rho, "side": side},
                      f"The reach to the door: path / straight line = {rho:.2f} (full credit <= {K.PATH_FULL}, 0 at "
                      f"{K.PATH_ZERO}).")


def first_onset(ctx):
    """The earlier wrist movement onset (either hand) before E1."""
    fs = [K.onset(ctx, sd, 0, ctx.event("E1")) for sd in SIDES]
    fs = [f for f in fs if f is not None]
    return min(fs) if fs else None


def bottle_held(ctx):
    return held(ctx, BOT)


def check_carried(ctx):
    """Hole 10 pattern (source/rubric.md section 9): over [E2, E4] only the frames on which the bottle MOVES (> 1 cm/s) are
    judged; a miss = moving with no hand grasping it (dragged, slid, knocked). A bottle parked on the counter is free."""
    f2, f4 = ctx.event("E2"), ctx.event("E4")
    p, _ = K.obj_pose(ctx, BOT)
    v = np.zeros(ctx.T)
    v[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) * ctx.hz
    w = slice(f2, f4 + 1)
    mov = v[w] > MOVE_V
    if not mov.any():
        return ItemResult(1.0, {"moving_frames": 0}, "The bottle did not move between the take-out and the spray.")
    miss = float((mov & ~held(ctx, BOT)[w]).sum() / mov.sum())
    return ItemResult(B.ramp(miss, 0.05, 0.5), {"moving_frames": int(mov.sum()), "miss_frac": miss},
                      f"From the take-out to the spray the bottle moved without a hand grasping it on {miss:.0%} of its "
                      f"moving frames (full credit <= 5 %, 0 at 50 %).")


def check_pulled(ctx):
    st = scored_stroke(ctx)
    if st is None:
        return ItemResult(0.0, {}, "No valid spray.")
    return ItemResult(1.0, {"holder": st["holder"]}, f"The trigger was squeezed by the holding ({st['holder']}) hand's "
                                                     "index / middle finger.")


def check_pressure(ctx):
    w = wiping(ctx)
    if w.sum() == 0:
        return ItemResult(0.0, {}, "No wiping.")
    med = float(np.median(pad_on_mirror(ctx)[w]))
    return ItemResult(B.ramp(med, F_HI_FULL, F_HI_ZERO), {"median_N": med},
                      f"Median wiping pressure {med:.1f} N (full credit <= {F_HI_FULL:g} N, 0 at {F_HI_ZERO:g} N).")


def check_bare_hand(ctx):
    s = sc(ctx)
    ct = ctx.ct
    idx = ct.records(hands(), MIR)
    m = np.zeros(ctx.T, bool)
    if len(idx):
        idx = idx[ct.force_[idx] > K.BODY_TOUCH_N]
        pt = ct.point_[idx]
        inside = (pt[:, 0] >= s.gx[0]) & (pt[:, 0] <= s.gx[1]) & (pt[:, 2] >= s.gz[0]) & (pt[:, 2] <= s.gz[1])
        m[ct.frame[idx][inside]] = True
    Tb = float(m.sum() / ctx.hz)
    f5 = ctx.event("E5")
    wf = np.flatnonzero(wiping(ctx))
    Tw = max(float((wf[-1] - f5 + 1) / ctx.hz) if wf.size and wf[-1] > f5 else 0.0, 1.0)
    sh = Tb / Tw
    return ItemResult(B.ramp(sh, HAND_GLASS_FULL, HAND_GLASS_ZERO), {"bare_hand_on_glass_s": Tb, "wiping_window_s": Tw,
                                                                      "share": sh},
                      f"Bare hand on the glass for {Tb:.2f} s = {sh:.0%} of the {Tw:.1f} s wiping window ("
                      f"full credit <= {HAND_GLASS_FULL:.0%}, 0 at {HAND_GLASS_ZERO:.0%}).")


def check_grip(ctx):
    st = scored_stroke(ctx)
    side = st["holder"] if st and st["holder"] else "R"
    return K.check_grip_band(side, BOT, GRIP_BAND)(ctx)


def check_clean(ctx):
    c = float(passes(ctx)[-1])
    sprayed = ctx.event("E4") is not None
    k = 1.0 if sprayed else DRY_WIPE_CREDIT
    return ItemResult(k * min(1.0, c / DRY_FRAC), {"wiped_twice_frac": c, "sprayed": sprayed},
                      f"{c:.0%} of the glass was wiped at least {DRY_PASSES} times by the held, pressed, moving cloth "
                      f"{'after the spray' if sprayed else '(no valid spray: a dry wipe, half credit)'} (full credit at "
                      f"{DRY_FRAC:.0%}; a proxy for 'streak-free': no liquid is simulated).")


def _back(eid, obj, upright, what):
    def check(ctx):
        f = ctx.event(eid)
        if f is None:
            return ItemResult(0.0, {eid: None}, f"The {what} was not put back in the cabinet ({eid} not detected).")
        end = bool(at_rest_in(ctx, obj, upright)[-1] | (in_cabinet(ctx, obj)[-1] & ~body_on(ctx, obj)[-1]))
        return ItemResult(0.5 + 0.5 * end, {eid: f, "in_at_end": end},
                          f"The {what} was put back at {ctx.fmt_t(f)}{' and is still in at the end' if end else ', but is not in the cabinet at the end'}.")
    return check


def end_door_shut(ctx, f):
    return bool(door_angle(ctx)[f] <= DOOR_SHUT)


def gate_any_out(ctx):
    ok = ctx.event("E2") is not None or ctx.event("E3") is not None
    return ok, "neither item taken out"


def check_knocked(ctx):
    til = K.tilt(ctx, BOT) > TIP_DEG * DEG
    bad = bool((til & ~body_on(ctx, BOT)).any())
    return ItemResult(0.0 if bad else 1.0, {"bottle_tipped_unheld": bad},
                      "The bottle was knocked over (tilted > 45 deg with no hand on it)." if bad else
                      "Nothing was knocked over.")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E1", "<", "E3"), ("E2", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
         ("E6", "<", "E7"), ("E6", "<", "E8"), ("E7", "<", "E9"), ("E8", "<", "E9"), ("E9", "<", "E10")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "A person-like time", 3, K.check_time_band(first_onset, "E10", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility([BOT, PAD], furniture=["table", "chair", f"{CAB}_mount", MIR]), multiplier="progress"),
    Item("M5", "motion", "Spray hand", "A few sprays, not a soaking", 3, check_sprays,
         gate=K.gate_event("E4", "mirror sprayed"), gate_label="E4"),
    Item("M6", "motion", "Spray hand", "The bottle is held upright enough when spraying", 2, check_spray_tilt,
         gate=K.gate_event("E4", "mirror sprayed"), gate_label="E4"),
    Item("M7", "motion", "Both hands", "Both hands return to the lap", 3, check_home_both,
         gate=K.gate_event("E9", "door closed"), gate_label="E9"),
    Item("M8", "motion", "Door hand", "The hand reaches straight for the cabinet door", 3, check_reach),
    # ---- Contact (30)
    Item("C1", "contact", "Either hand", "The bottle moves only in a hand's grasp from the cabinet to the spray", 5,
         check_carried,
         gate=K.gate_event("E4", "mirror sprayed"), gate_label="E4"),
    Item("C2", "contact", "Index", "The holding hand squeezes the trigger", 5, check_pulled,
         gate=K.gate_event("E4", "mirror sprayed"), gate_label="E4"),
    Item("C3", "contact", "Wiping hand", "Wiping uses a person-like pressure", 5, check_pressure,
         gate=K.gate_event("E5", "wiping started"), gate_label="E5"),
    Item("C4", "contact", "Hands", "The glass is wiped with the cloth, not the bare hand", 4, check_bare_hand,
         gate=K.gate_event("E5", "wiping started"), gate_label="E5"),
    Item("C5", "contact", "All links", "Only the hands (and arms on the cabinet or mirror frame) touch the scene's "
                                       "objects; nothing else is touched", 6, K.check_allowed_contacts(ALLOWED),
         multiplier="progress"),
    Item("C6", "contact", "Spray hand", "A person-like grip on the bottle", 5, check_grip,
         gate=K.gate_event("E4", "mirror sprayed"), gate_label="E4"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Door", "The cabinet door is opened", 3,
         K.check_event("E1", "Opened at {t}.", "The door was not opened to 45 deg by the body (E1 not detected).")),
    Item("X2", "manipulation", "Bottle", "The spray bottle is taken out", 3,
         K.check_event("E2", "Taken out at {t}.", "The bottle was not taken out by the body (E2 not detected).")),
    Item("X3", "manipulation", "Cloth", "The cloth is taken out", 3,
         K.check_event("E3", "Taken out at {t}.", "The cloth was not taken out by the body (E3 not detected).")),
    Item("X4", "manipulation", "Mirror", "The mirror is sprayed", 6,
         K.check_event("E4", "Sprayed at {t}.", "No valid spray at the glass (E4 not detected).")),
    Item("X5", "manipulation", "Mirror", "**The mirror is wiped clean in overlapping strokes** (the proxy)", 16,
         check_clean),
    Item("X6", "manipulation", "Bottle", "The spray bottle is back in the cabinet, upright", 5,
         _back("E7", BOT, True, "spray bottle")),
    Item("X7", "manipulation", "Cloth", "The cloth is back in the cabinet", 4, _back("E8", PAD, False, "cloth")),
    Item("X8", "manipulation", "Door", "The door ends closed", 3,
         K.check_end_state({"door shut": end_door_shut}), gate=K.gate_event("E9", "door closed"), gate_label="E9"),
    Item("X9", "manipulation", "Bottle", "Nothing is knocked over", 2, check_knocked, gate=gate_any_out,
         gate_label="E2 or E3"),
]


def build_rubric() -> Rubric:
    return Rubric(task="clean_mirror", title="Clean the bathroom mirror", items=list(ITEMS), events=list(EVENTS))
