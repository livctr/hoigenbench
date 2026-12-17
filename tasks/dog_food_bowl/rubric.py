"""dog_food_bowl (ADL-026) rubric: open the kibble bin's lid, scoop kibble with the scoop, pour it into the dog's bowl,
put the scoop back in the bin, close the lid (source/rubric.md; text.md).

100 = Motion 25 + Contact 30 + Manipulation 45. Either hand for every step, handovers allowed (AUTHORING 14.1; the ADL
names no hand). The kibble is counted from the particles (log["particles"], entity "kibble"): in the scoop (the cup scoop's round
interior profile in its frame, a heap up to one piece above the rim; LEVEL_N from a strike-off rig), in the bowl (its interior profile), in the bin (its
interior box, below the rim), elsewhere = spilled. Kibble counts in the bowl only if it came out of the scoop: each
piece's first frame in the bowl must follow a frame in the scoop within POUR_LOOK_S, with a hand on the scoop then.
Lid crossings need a body link on the lid within CROSS_S or over >= SWEEP_FRAC of the sweep (kettle_fill's crossing rule). Chain
policy: the pour (E5) needs a scoopful out (E4), which needs the scoop grasped (E3: the ADL names the tool); the lid
events stand alone (E2 open, E7 closed after the open, and after the scoop is back when it is); manner items never
gate an event.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.containers import Profile
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
BIN, BOX, SCOOP, KIB, BOWL, MAT = "bin", "bin_box", "scoop", "kibble", "bowl", "mat"

# ---- thresholds (source/rubric.md section 5) -----------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): held / let go for >= 0.2 s
CROSS_S = 0.1                 # chosen (kettle_fill's crossing rule)
SWEEP_FRAC = 0.5              # chosen (kettle_fill's crossing rule)
Q_OPEN = 60 * DEG             # chosen: room for the scoop and the hand under the lid (text reading 2)
Q_CLOSED = 3 * DEG            # chosen: resting closed (the lid's own stop at 0; text reading 8)
LEVEL_N = 64                  # calibrated: kibble left in this cup scoop after a strike-off = the median
                              # of 3 rig scoops struck off on 3 pile seeds (63 / 64 / 64; an earlier 20 N run 63), with this
                              # task's kibble, bin interior and catalog cup (authoring rigs); poured reference 57;
                              # geometric 62 (V / v_p)
LOAD_FRAC = 0.25              # chosen: E4 'a scoopful' = >= 25 % of a level scoop in the held scoop out of the bin
POUR_FRAC = 0.25              # chosen: E5 = >= 25 % of a level scoop poured from the held scoop into the bowl
POUR_LOOK_S = 1.0             # chosen: a piece entering the bowl was in the scoop within the second before (hole 7)
OUT_DZ = 0.01                 # chosen: 'out of the bin' = the scoop's frame >= 1 cm above the rim, or outside the bin's
                              # footprint
REST_S = 0.5                  # chosen (AUTHORING 14 hole 9): the scoop / lid left alone for >= 0.5 s
LOWER_DZ = 0.05               # chosen: 'put back, not dropped': the hand lets go with the scoop's frame inside the bin's
                              # footprint and <= 5 cm above the rim (text reading 7)
HEAP_PIECES = 1.0             # chosen: a heap up to one piece diameter above the scoop's side walls still counts as in it
AMOUNT_BAND = (0.3, 0.6, 1.4, 2.0)   # chosen: kibble from the scoop in the bowl / a level scoop (text reading 5)
LOAD_RAMP = (0.25, 0.6)       # chosen: X2 peak load out of the bin / a level scoop (0 at 25 %, full at 60 %)
SPILL_FULL, SPILL_ZERO = 0.05, 0.25   # chosen: spilled / (poured from the scoop + spilled) (text reading 6)
TIME_FULL, TIME_ZERO = 25.0, 50.0     # estimate: ~15 s for a person (reach + open 2, grasp 1.5, scoop 2.5, carry 1.5,
                                      # pour 1.5, back 2, release 0.5, close 1.5, + home) + margin / chosen 0 at 2x
LID_FULL, LID_ZERO = 10.0, 30.0       # derived: the lid needs ~1.5 N at its tab (lidded_box: (gravity moment 0.13 N m +
                                      # frictionloss 0.17 N m) / 0.2 m) -> full <= ~7x / chosen 0 at 20x
CRUSH_FULL, CRUSH_ZERO = 12.0, 36.0   # derived: a handle held as a cantilever (COM ~0.11 m ahead of the grip centre, grip
                                      # span ~0.07 m): couple 2 x 1.6 mg + friction mg/mu ~1.25 mg = ~4.4 mg, x 1.5-2.5
                                      # safety (Flanagan 1997 band 4.5-6.2 / 2 digits) -> ~7-11; 0 at 3x (crushing)
HANDLE_RAMP = (0.5, 0.9)      # chosen: C1 share of the holding hands' contact force on the handle
HANDLE_TOL = 0.006            # chosen: a contact within 6 mm of the handle capsule's surface is on the handle
DROP_FULL, DROP_ZERO = 0.1, 0.5       # chosen (kettle_fill C1): longest time the scoop is neither held nor resting (s)
BOWL_FULL, BOWL_ZERO = 0.02, 0.06     # chosen: the bowl's / mat's displacement at the end (m)
BOWL_TILT = 10 * DEG          # chosen: the bowl upright on its mat at the end
HOME_FULL, HOME_ZERO = 0.05, 0.20     # chosen (as drink_water / tv_remote M8)

ALLOWED = {"pelvis": ["chair", KIB], "legs": ["chair", "floor", KIB], "torso": ["chair", KIB], "head": [KIB],
           "hands": [BIN, BOX, SCOOP, KIB, BOWL, MAT, "table"],
           "forearms": ["table:top", BIN, BOX, KIB, BOWL, MAT],          # hole 18: forearms on the bin's rim
           "R_arm": [BOX, BIN, KIB, "table:top"], "L_arm": [BOX, BIN, KIB, "table:top"]}


# ---- scene + signals -------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        b = C["objects"][BIN]
        bx = b["box"]
        W, D, H = (float(v) for v in bx["outer"])
        t = float(bx["wall"])
        self.box_p = np.asarray(bx["pos"], float)
        self.box_q = np.asarray(bx["quat"], float)
        self.ilo, self.ihi = np.array([-W / 2 + t, t, t]), np.array([W / 2 - t, D - t, H])
        self.flo, self.fhi = np.array([-W / 2, 0.0]), np.array([W / 2, D])
        self.rim_z = float(b["rim_z_world"])
        pt = b["particles"]
        self.r, self.m_p, self.N = float(pt["radius"]), float(pt["mass_each"]), int(pt["N"])
        s = C["objects"][SCOOP]
        self.slo, self.shi = np.asarray(s["interior"]["lo"], float), np.asarray(s["interior"]["hi"], float)
        self.ha, self.hb, self.hr = (np.asarray(s["handle"]["a"], float), np.asarray(s["handle"]["b"], float),
                                     float(s["handle"]["r"]))
        self.level = LEVEL_N
        self.cup = Profile(s["interior_profile"]) if "interior_profile" in s else None   # the round cup scoop
        self.m_scoop = float(s["mass"])
        w = C["objects"][BOWL]
        self.prof = Profile(w["interior_profile"])
        self.mat_half = np.asarray(C["objects"][MAT]["half_extents"], float)
        self.foot_r = float(w["inner_radius_bottom"]) + 0.003


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hand_links(ctx) -> list[str]:
    return list(K.hand("R").links) + list(K.hand("L").links)


def actors(ctx) -> list[str]:
    return [l for l in K.body_links(ctx)]


def particles(ctx):
    P = ctx.log.arrays.get("particles")
    return None if P is None or np.size(P) == 0 else np.asarray(P, np.float64)


def lid_q(ctx) -> np.ndarray:
    return K.joint_q(ctx, BIN, key=f"{BIN}_q")


def _in_bin_pts(s: Scene, P: np.ndarray) -> np.ndarray:
    L = S.qinvrot(np.broadcast_to(s.box_q, P.shape[:-1] + (4,)), P - s.box_p)
    return np.all((L >= s.ilo - 1e-3) & (L <= s.ihi + 1e-3), axis=-1)


def masks(ctx) -> dict:
    """(T, N) masks: in the scoop, in the bowl, in the bin (not the scoop), spilled (none of them)."""
    def build():
        P = particles(ctx)
        if P is None:
            z = np.zeros((ctx.T, 0), bool)
            return {"scoop": z, "bowl": z, "bin": z, "spill": z}
        s = sc(ctx)
        ps, qs = K.obj_pose(ctx, SCOOP)
        L = S.to_local(P, ps, qs)
        if s.cup is not None:                 # round interior: radius r(z) + 1 mm, floor - 1 mm .. rim + the heap
            rho = np.hypot(L[..., 0], L[..., 1])
            rr = s.cup.radius(np.clip(L[..., 2], s.cup.z0, s.cup.z1))
            ins = (L[..., 2] >= s.cup.z0 - 0.001) & (L[..., 2] <= s.cup.z1 + HEAP_PIECES * 2 * s.r) & (rho <= rr + 0.001)
        else:
            hi = s.shi + np.array([0.001, 0.002, HEAP_PIECES * 2 * s.r])
            ins = np.all((L >= s.slo - 0.001) & (L <= hi), axis=-1)
        pb, qb = K.obj_pose(ctx, BOWL)
        inb = s.prof.inside(P, pb, qb) & ~ins
        inbin = _in_bin_pts(s, P) & ~ins & ~inb
        return {"scoop": ins, "bowl": inb, "bin": inbin, "spill": ~(ins | inb | inbin)}
    return ctx.memo("kmasks", build)


def hand_on(ctx, obj) -> np.ndarray:
    return ctx.memo(("hand_on", obj), lambda: K.touching(ctx, hand_links(ctx), K.obj_entities(ctx, obj)))


def scoop_held(ctx) -> np.ndarray:
    """(T,) the scoop grasped by either hand (thumb or palm opposing >= 2 fingers), or touched by both hands."""
    def build():
        g = np.zeros(ctx.T, bool)
        for sd in ("R", "L"):
            g |= K.grasped_by(ctx, sd, SCOOP, opposer="thumb_or_palm").holds
        both = (K.touching(ctx, list(K.hand("R").links), [SCOOP]) & K.touching(ctx, list(K.hand("L").links), [SCOOP]))
        return g | both
    return ctx.memo("scoop_held", build)


def scoop_out(ctx) -> np.ndarray:
    """(T,) the scoop's frame out of the bin: >= OUT_DZ above the rim, or outside the bin's footprint."""
    def build():
        s = sc(ctx)
        p, _ = K.obj_pose(ctx, SCOOP)
        L = S.qinvrot(np.broadcast_to(s.box_q, p.shape[:-1] + (4,)), p - s.box_p)
        inside_fp = np.all((L[:, :2] >= s.flo) & (L[:, :2] <= s.fhi), axis=1)
        return (p[:, 2] >= s.rim_z + OUT_DZ) | ~inside_fp
    return ctx.memo("scoop_out", build)


def scoop_in_bin(ctx) -> np.ndarray:
    """(T,) the scoop's frame inside the bin's interior box (below the rim)."""
    def build():
        p, _ = K.obj_pose(ctx, SCOOP)
        return _in_bin_pts(sc(ctx), p)
    return ctx.memo("scoop_in_bin", build)


def n_scoop(ctx) -> np.ndarray:
    return ctx.memo("n_scoop", lambda: masks(ctx)["scoop"].sum(axis=1).astype(float))


def loaded_out(ctx) -> np.ndarray:
    """(T,) held out of the bin with >= LOAD_FRAC of a level scoop in it."""
    return ctx.memo("loaded_out", lambda: scoop_held(ctx) & scoop_out(ctx)
                    & (n_scoop(ctx) >= LOAD_FRAC * sc(ctx).level))


def from_scoop(ctx) -> np.ndarray:
    """(T, N) piece in the bowl at frame t AND its first entry into the bowl followed a frame in the held scoop within
    POUR_LOOK_S (kibble that reached the bowl out of the scoop; hand-carried or knocked pieces never count)."""
    def build():
        M = masks(ctx)
        inb, ins = M["bowl"], M["scoop"]
        T, N = inb.shape
        out = np.zeros((T, N), bool)
        if N == 0:
            return out
        held = scoop_held(ctx)
        w = B.n_frames(POUR_LOOK_S, ctx.hz)
        ins_h = ins & held[:, None]
        for i in np.nonzero(inb.any(axis=0))[0]:
            f = int(np.argmax(inb[:, i]))
            if ins_h[max(0, f - w):f + 1, i].any():
                out[f:, i] = inb[f:, i]
        return out
    return ctx.memo("from_scoop", build)


def n_from_scoop(ctx) -> np.ndarray:
    return ctx.memo("n_from_scoop", lambda: from_scoop(ctx).sum(axis=1).astype(float))


def crossings(ctx, q: np.ndarray, thr: float, up: bool, start: int | None) -> list[int]:
    """Frames >= start where q crosses thr (upward if up) with a body link on the lid within CROSS_S of the crossing or
    on >= SWEEP_FRAC of the sweep (kettle_fill's rule; any body link: AUTHORING 14 hole 5)."""
    if start is None:
        return []
    touch = K.touching(ctx, actors(ctx), [BIN])
    w = B.n_frames(CROSS_S, ctx.hz)
    side = q >= thr if up else q <= thr
    out = []
    for f in np.nonzero(side[1:] & ~side[:-1])[0] + 1:
        if f < start:
            continue
        s0 = f
        while s0 > 0 and (q[s0 - 1] < q[s0] if up else q[s0 - 1] > q[s0]):
            s0 -= 1
        near = bool(touch[max(0, f - w):f + w + 1].any())
        sweep = B.frac(touch[s0:f + 1]) >= SWEEP_FRAC if f > s0 else False
        if near or sweep:
            out.append(int(f))
    return out


def trips(ctx) -> list[tuple[int, int]]:
    """Runs of the scoop out of the bin that carry a scoopful (loaded_out on some frame of the run)."""
    def build():
        out = []
        st, en = B.runs(scoop_out(ctx))
        lo = loaded_out(ctx)
        for a, b in zip(st, en):
            if lo[a:b].any():
                out.append((int(a), int(b)))
        return out
    return ctx.memo("trips", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = K.table_top(ctx)
    m = np.zeros(ctx.T, bool)
    for s in ("R", "L"):
        m |= K.link_pose(ctx, K.hand(s).palm)[0][:, 2] > z
    return B.first_true(m, 0)


def e2(ctx):
    q = lid_q(ctx)
    if q[0] >= Q_OPEN:            # v2: the scene starts with the lid resting fully back; the opening
        # sub-step is dropped (not in the success line; X1 removed, its 5 points -> X6). E2 = the first frame a hand touches
        # the scoop, the bin or the lid while the lid is still open (nothing fires for a do-nothing run). As rice_to_pot v4.
        return B.first_true(K.touching(ctx, hand_links(ctx), [SCOOP, BIN, BOX]) & (q >= Q_OPEN))
    cr = crossings(ctx, q, Q_OPEN, True, 0)
    return cr[0] if cr else None


def e3(ctx):
    return B.first_held(scoop_held(ctx), ctx.hz, HOLD_S, 0)


def e4(ctx):
    st = B.after(ctx.event("E3"))
    return None if st is None else B.first_held(loaded_out(ctx), ctx.hz, HOLD_S, st)


def e5(ctx):
    st = B.after(ctx.event("E4"))
    if st is None:
        return None
    return B.first_true(n_from_scoop(ctx) >= POUR_FRAC * sc(ctx).level, st)


def e6(ctx):
    """After E5: the scoop rests inside the bin (frame in the interior box, still, no hand for >= REST_S), and the hand
    let go of it inside the bin's footprint, <= LOWER_DZ above the rim (put back, not dropped or tossed: hole 7)."""
    st = B.after(ctx.event("E5"))
    if st is None:
        return None
    s = sc(ctx)
    hon = hand_on(ctx, SCOOP)
    free = B.held_for(~hon, ctx.hz, REST_S)
    ok = scoop_in_bin(ctx) & K.still(ctx, SCOOP) & free
    p, _ = K.obj_pose(ctx, SCOOP)
    L = S.qinvrot(np.broadcast_to(s.box_q, p.shape[:-1] + (4,)), p - s.box_p)
    fp = np.all((L[:, :2] >= s.flo) & (L[:, :2] <= s.fhi), axis=1)
    f = B.first_true(ok, st)
    while f is not None:
        prev = np.nonzero(hon[st:f + 1])[0]
        if len(prev):
            r = st + int(prev[-1])
            if fp[r] and p[r, 2] <= s.rim_z + LOWER_DZ:
                return f
        nxt = B.first_true(~ok, f)
        f = None if nxt is None else B.first_true(ok, nxt)
    return None


def e7(ctx):
    a = [ctx.event("E2"), ctx.event("E6")]
    st = max(f for f in a if f is not None) if a[0] is not None else None
    cr = crossings(ctx, lid_q(ctx), Q_CLOSED, False, B.after(st))
    return cr[0] if cr else None


def e8(ctx):
    f = ctx.event("E7")
    if f is None:
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), f + 1)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the table top"),
    Event("E2", "Lid opened", e2, "lid >= 60 deg, a body link on the lid at the crossing or over the sweep"),
    Event("E3", "Scoop grasped", e3, "a hand: thumb or palm opposing >= 2 fingers on the scoop (or both hands on it), "
          ">= 0.2 s"),
    Event("E4", "A scoopful out of the bin", e4, "after E3: the scoop held, out of the bin (1 cm over the rim or outside "
          "its footprint), with >= 25 % of a level scoop of kibble in it, >= 0.2 s"),
    Event("E5", "Kibble poured into the bowl", e5, "after E4: >= 25 % of a level scoop in the bowl, each piece out of the "
          "held scoop within the second before it entered"),
    Event("E6", "Scoop back in the bin", e6, "after E5: the scoop inside the bin, still, no hand for >= 0.5 s, let go "
          "inside the bin's footprint <= 5 cm over the rim"),
    Event("E7", "Lid closed", e7, "after E2 (and E6 when it fired): lid <= 3 deg, a body link on the lid at the crossing "
          "or over the sweep"),
    Event("E8", "Hands home", e8, "after E7: both wrists within 5 cm / 30 deg of their start, stationary"),
]


# ---- checks ----------------------------------------------------------------------------------------------------------
def holder_side(ctx) -> str:
    def build():
        fr = {s: B.first_true(K.touching(ctx, list(K.hand(s).links), [SCOOP]), 0) for s in ("R", "L")}
        got = {s: f for s, f in fr.items() if f is not None}
        return min(got, key=got.get) if got else "R"
    return ctx.memo("holder", build)


def check_time(ctx):
    on = [f for f in (K.onset(ctx, s) for s in ("R", "L")) if f is not None]
    f1 = ctx.event("E7")
    if not on or f1 is None:
        return ItemResult(0.0, {}, "The lid was never closed again (E7): no time to judge.")
    dt = (f1 - min(on)) / ctx.hz
    return ItemResult(B.ramp(dt, TIME_FULL, TIME_ZERO), {"seconds": dt},
                      f"From the first hand movement to closing the lid: {dt:.1f} s (full credit <= {TIME_FULL:.0f} s, "
                      f"0 at {TIME_ZERO:.0f} s).")


def check_plaus(ctx):
    return K.check_plausibility([SCOOP, BOWL], reach=(holder_side(ctx), ("onset", "E3"), "E3"))(ctx)


def check_path(ctx):
    return K.check_path_ratio(holder_side(ctx), "E3")(ctx)


def check_home(ctx):
    rs = [K.check_home(s, HOME_FULL, HOME_ZERO)(ctx) for s in ("R", "L")]
    return ItemResult(float(np.mean([r.score for r in rs])), {"R": rs[0].evidence, "L": rs[1].evidence},
                      "Both hands return to where they started: right: " + rs[0].note + " Left: " + rs[1].note)


def check_handle(ctx):
    """Share of the hands' contact force on the scoop that lands on its handle while the scoop is held."""
    held = scoop_held(ctx)
    if not held.any():
        return ItemResult(0.0, {}, "The scoop was never held (E3): no grip to judge.")
    s = sc(ctx)
    ct = ctx.ct
    idx = ct.records(hand_links(ctx), K.obj_entities(ctx, SCOOP))
    idx = idx[held[ct.frame[idx]]] if len(idx) else idx
    if len(idx) == 0:
        return ItemResult(0.0, {}, "No hand contact on the scoop while held.")
    ps, qs = K.obj_pose(ctx, SCOOP)
    fr = ct.frame[idx]
    L = S.qinvrot(qs[fr], ct.point_[idx] - ps[fr])
    ab = s.hb - s.ha
    u = np.clip(((L - s.ha) @ ab) / float(ab @ ab), 0.0, 1.0)
    dist = np.linalg.norm(L - (s.ha + u[:, None] * ab), axis=1)
    on = dist <= s.hr + HANDLE_TOL
    F = ct.force_[idx]
    share = float(F[on].sum() / max(F.sum(), 1e-9))
    return ItemResult(B.ramp(share, HANDLE_RAMP[1], HANDLE_RAMP[0]), {"handle_share": share},
                      f"{share:.0%} of the hands' contact force on the held scoop is on its handle (full credit >= "
                      f"{HANDLE_RAMP[1]:.0%}, 0 at {HANDLE_RAMP[0]:.0%}).")


def scoop_supported(ctx) -> np.ndarray:
    sup = K.support_entities(ctx) + [BOX, BIN, KIB, BOWL, MAT]
    return ctx.memo("scoop_sup", lambda: K.touching(ctx, K.obj_entities(ctx, SCOOP), sup, threshold=K.OBJ_TOUCH_N))


def check_drop(ctx):
    a, b = ctx.event("E3"), ctx.event("E6")
    if a is None:
        return ItemResult(0.0, {}, "The scoop was never grasped (E3).")
    sl = slice(a, b if b is not None else ctx.T)
    free = ~(hand_on(ctx, SCOOP) | scoop_supported(ctx))
    longest, run = 0, 0
    for v in free[sl]:
        run = run + 1 if v else 0
        longest = max(longest, run)
    t = longest / ctx.hz
    return ItemResult(B.ramp(t, DROP_FULL, DROP_ZERO), {"longest_free_s": t},
                      f"From the grasp to putting it back the scoop is in a hand or resting on something except for at "
                      f"most {t:.2f} s in a row (full credit <= {DROP_FULL} s, 0 at {DROP_ZERO} s).")


def net_force(ctx, ents, links) -> np.ndarray:
    """(T, 3) NET force the links exert on `ents` (sum of force x normal into ents; AUTHORING 14 hole 2)."""
    ct = ctx.ct
    idx = ct.records(list(links), list(ents))
    out = np.zeros((ctx.T, 3))
    if len(idx) == 0:
        return out
    lo, hi = ct.per_record_lo_hi()
    E = ct.ids(list(ents))
    sgn = np.where(np.isin(hi[idx], E), 1.0, -1.0)
    w = ct.force_[idx] * sgn
    for k in range(3):
        out[:, k] = np.bincount(ct.frame[idx], weights=w * ct.normal_[idx, k], minlength=ctx.T)[:ctx.T]
    return out


def check_lid_force(ctx):
    fs = [f for f in (ctx.event("E2"), ctx.event("E7")) if f is not None]
    if not fs:
        return ItemResult(0.0, {}, "The lid was never opened or closed by the body (E2 / E7): no force to judge.")
    F = net_force(ctx, [BIN], actors(ctx))
    w = B.n_frames(0.5, ctx.hz)
    pk = max(float(np.linalg.norm(F[max(0, f - w):f + w + 1], axis=1).max()) for f in fs)
    return ItemResult(B.ramp(pk, LID_FULL, LID_ZERO), {"peak_net_N": pk},
                      f"Peak net body force on the lid around opening / closing it: {pk:.1f} N (full credit <= "
                      f"{LID_FULL:.0f} N, 0 at {LID_ZERO:.0f} N; it needs ~1.5 N).")


def check_crush(ctx):
    s = sc(ctx)
    sel = scoop_held(ctx) & scoop_out(ctx) & ~scoop_supported(ctx)
    if not sel.any():
        return ItemResult(0.0, {}, "The scoop was never held up out of the bin: no grip to judge.")
    p, _ = K.obj_pose(ctx, SCOOP)
    acc = np.gradient(np.gradient(p, axis=0), axis=0) * ctx.hz ** 2
    m = s.m_scoop + n_scoop(ctx) * s.m_p
    load = m * np.linalg.norm(acc - np.array([0.0, 0.0, -K.G]), axis=-1)
    F = K.force(ctx, hand_links(ctx), K.obj_entities(ctx, SCOOP))
    r = float(np.median(F[sel] / np.maximum(load[sel], 1e-6)))
    return ItemResult(B.ramp(r, CRUSH_FULL, CRUSH_ZERO), {"ratio": r, "n_frames": int(sel.sum())},
                      f"Grip / load {r:.1f} while the scoop is held up (sum of the hands' normal forces / (scoop + "
                      f"kibble) x |a - g|, median); full credit <= {CRUSH_FULL:.0f} (a handle held as a cantilever needs "
                      f"~7-11), 0 at {CRUSH_ZERO:.0f} (crushing).")


def on_mat(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        pb, _ = K.obj_pose(ctx, BOWL)
        pm, qm = K.obj_pose(ctx, MAT)
        loc = S.qinvrot(qm, pb - pm)
        inside = (np.abs(loc[:, 0]) <= s.mat_half[0] - s.foot_r) & (np.abs(loc[:, 1]) <= s.mat_half[1] - s.foot_r)
        return inside & (K.tilt(ctx, BOWL) <= BOWL_TILT)
    return ctx.memo("on_mat", build)


def check_bowl_stays(ctx):
    pb, _ = K.obj_pose(ctx, BOWL)
    pm, _ = K.obj_pose(ctx, MAT)
    db = float(np.linalg.norm(pb[-1, :2] - pb[0, :2]))
    dm = float(np.linalg.norm(pm[-1, :2] - pm[0, :2]))
    up = bool(on_mat(ctx)[-1])
    sc_ = min(B.ramp(db, BOWL_FULL, BOWL_ZERO), B.ramp(dm, BOWL_FULL, BOWL_ZERO)) * float(up)
    return ItemResult(sc_, {"bowl_moved_m": db, "mat_moved_m": dm, "bowl_upright_on_mat": up},
                      f"The bowl ends {db * 100:.1f} cm and the mat {dm * 100:.1f} cm from where they were, the bowl "
                      f"{'upright on' if up else 'NOT upright on'} its mat (full credit <= {BOWL_FULL * 100:.0f} cm, 0 at "
                      f"{BOWL_ZERO * 100:.0f} cm).")


def check_load(ctx):
    s = sc(ctx)
    sel = scoop_held(ctx) & scoop_out(ctx)
    pk = float(n_scoop(ctx)[sel].max()) if sel.any() else 0.0
    fr = pk / s.level
    return ItemResult(B.ramp(fr, LOAD_RAMP[1], LOAD_RAMP[0]), {"peak_load": pk, "level_count": s.level},
                      f"The held scoop carries up to {pk:.0f} pieces out of the bin = {fr:.0%} of a level scoop "
                      f"({s.level} pieces); full credit >= {LOAD_RAMP[1]:.0%}, 0 at {LOAD_RAMP[0]:.0%}.")


def check_amount(ctx):
    s = sc(ctx)
    n = float(n_from_scoop(ctx)[-1])
    r = n / s.level
    tot = float(masks(ctx)["bowl"][-1].sum())
    return ItemResult(K.band(r, *AMOUNT_BAND), {"from_scoop": n, "in_bowl": tot, "level_count": s.level, "ratio": r},
                      f"At the end the bowl holds {n:.0f} pieces poured from the scoop ({tot:.0f} in all) = {r:.0%} of a "
                      f"level scoop; full credit {AMOUNT_BAND[1]:.0%}-{AMOUNT_BAND[2]:.0%}, 0 below "
                      f"{AMOUNT_BAND[0]:.0%} or above {AMOUNT_BAND[3]:.0%}.")


def check_spill(ctx):
    M = masks(ctx)
    out = float(M["spill"][-1].sum())
    tot = float(n_from_scoop(ctx)[-1]) + out    # poured from the held scoop + spilled (was: all bowl kibble)
    if tot <= 0:
        return ItemResult(0.0, {}, "No kibble left the bin.")
    fr = out / tot
    return ItemResult(B.ramp(fr, SPILL_FULL, SPILL_ZERO), {"spilled": out, "left_bin": tot, "frac": fr},
                      f"{out:.0f} of the {tot:.0f} pieces that left the bin (poured from the scoop into the bowl + spilled) end "
                      f"outside the bowl and the bin = {fr:.0%} (full credit <= {SPILL_FULL:.0%}, 0 at {SPILL_ZERO:.0%}).")


def check_scoop_back(ctx):
    f6 = ctx.event("E6")
    parts = {"put back in the bin (E6)": f6 is not None, "in the bin at the end": bool(scoop_in_bin(ctx)[-1]),
             "hands off at the end": not bool(hand_on(ctx, SCOOP)[-1])}
    ok = all(parts.values())
    return ItemResult(float(ok), parts, "Scoop put back in the bin and left there." if ok else
                      "Scoop not back in the bin on its own at the end: " +
                      ", ".join(k for k, v in parts.items() if not v) + " failed.")


def check_lid_closed(ctx):
    f7 = ctx.event("E7")
    q = lid_q(ctx)
    w = B.n_frames(REST_S, ctx.hz)
    touch = K.touching(ctx, actors(ctx), [BIN])
    parts = {"closed by the body (E7)": f7 is not None, "closed at the end": bool(q[-1] <= Q_CLOSED),
             "nobody on the lid in the last 0.5 s": not bool(touch[-w:].any())}
    ok = all(parts.values())
    return ItemResult(float(ok), {**parts, "q_end_deg": float(q[-1] / DEG)},
                      f"Lid closed at {ctx.fmt_t(f7)} and resting closed at the end ({q[-1] / DEG:.1f} deg)." if ok else
                      "Lid not closed on its own at the end: " + ", ".join(k for k, v in parts.items() if not v) +
                      f" failed (lid at {q[-1] / DEG:.1f} deg).")


def check_trips(ctx):
    n = len(trips(ctx))
    s = {0: 0.0, 1: 1.0, 2: 0.5}.get(n, 0.0)
    return ItemResult(s, {"trips": n}, f"{n} scoopful trip(s) out of the bin (one is the ADL's 'a scoop': full; two: "
                                       f"half; more: 0).")


G2, G3, G4, G5, G7 = (K.gate_event("E2", "lid opened"), K.gate_event("E3", "scoop grasped"),
                      K.gate_event("E4", "a scoopful out of the bin"), K.gate_event("E5", "kibble poured"),
                      K.gate_event("E7", "lid closed"))

ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "The steps happen in the stated order", 6,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E4"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
                        ("E6", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole task takes a person-like time", 4, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, check_plaus, multiplier="progress"),
    Item("M5", "motion", "Hand", "The hand reaches toward the scoop", 2, check_path),
    Item("M6", "motion", "Hands", "Both hands return to where they started", 5, check_home, gate=G7, gate_label="E7"),
    # ---- Contact (30)
    Item("C1", "contact", "Hand", "The scoop is held by its handle", 5, check_handle),
    Item("C2", "contact", "Hands", "The scoop is never dropped between grasp and putting it back", 6, check_drop,
         gate=G4, gate_label="E4"),
    Item("C3", "contact", "All links", "Only the hands and arms touch the bin, scoop, bowl and table; nothing else is "
         "touched", 7, K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Body", "The lid is opened and closed with a person-like force", 4, check_lid_force),
    Item("C5", "contact", "Hand", "The scoop is not squeezed hard", 4, check_crush),
    Item("C6", "contact", "Bowl", "The bowl stays upright on its mat", 4, check_bowl_stays, gate=G5, gate_label="E5"),
    # ---- Manipulation (45)
    # X1 (the lid opened, 5) removed in v2 (the lid starts fully back); its 5 points -> X6
    Item("X2", "manipulation", "Scoop", "A scoopful of kibble is taken out of the bin", 7, check_load, gate=G3,
         gate_label="E3"),
    Item("X3", "manipulation", "Kibble", "The bowl holds one scoop of kibble", 14, check_amount, gate=G4,
         gate_label="E4"),
    Item("X4", "manipulation", "Kibble", "Little kibble is spilled", 6, check_spill, gate=G5, gate_label="E5"),
    Item("X5", "manipulation", "Scoop", "The scoop is put back in the bin", 5, check_scoop_back, gate=G4,
         gate_label="E4"),
    Item("X6", "manipulation", "Lid", "The lid is closed at the end", 11, check_lid_closed, gate=G2, gate_label="E2"),
    Item("X7", "manipulation", "Scoop", "One scoop is taken", 2, check_trips, gate=G4, gate_label="E4"),
]


def build_rubric() -> Rubric:
    return Rubric(task="dog_food_bowl", title="Fill the dog's food bowl", items=list(ITEMS), events=list(EVENTS))
