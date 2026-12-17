"""hair_dryer rubric (ADL-039 "Put away a hair dryer"; text.md, source/rubric.md). Built on the task kit
(hoigenbench.taskkit.rubric as K); the drawer helpers follow utensils_in_drawer (its drawer-event, pull-force and closing-speed rules). Seated:
pull the plug out of the receptacle by its body, wind the cord round the dryer's grip (>= 2 turns), open the drawer,
lay the dryer in with its cord and plug, close the drawer, hands home.

Chains (rubric.md section 4): E2 (unplugged by the plug body) never fires from a pull by the cord or the dryer;
E4 (wrapped) needs a hand on the cord or the dryer while it winds; E5 / E7
need an arm link on the drawer; E6 needs the dryer let go inside the open drawer box after it was carried there;
E7 needs E6 and the dryer, plug and every cord vertex still inside when the drawer shuts. Manner items (pinch force,
drawer force, closing speed, laid not dropped, carry smoothness) score whenever their action happened. Every
threshold is labelled (source/rubric.md section 5); scene numbers come from the constants.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
SIDES = ("R", "L")

# ---- thresholds (source/rubric.md section 5) ------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a predicate "held" for >= 0.2 s
LIFT_M = 0.03                 # chosen (as drink_water E4): lifted = 3 cm over its start, off every support
BREAK_M = 0.002               # chosen (as the plug rig): the plug has started out once it moved 2 mm along the axis
PULL_WIN_S = 0.1              # chosen: a hand on the plug body within 0.1 s of the blades clearing the face ...
PLUG_FRAC = 0.5               # chosen: ... and on >= 50 % of the frames of the extraction (2 mm -> exit)
CORD_NEAR_EDGES = 10         # chosen (cord-stretch rule, source/rubric.md section 9): "the cord near the plug" = its last 10 edges (0.10 m)
CORD_STRETCH_MAX = 0.010     # derived from rigs (cord-stretch rule): the near-plug cord may lengthen <= 10 mm over
                             # its frame-0 length from the last frame below 2 mm to the frame before the blades clear.
                             # Rig (task scene): a pull on the plug body
                             # 0.2-2.4 mm (5-40 N/s), with 0.5-3 N steady cord tension added <= 2.5 mm; a pull on the
                             # cord 0.15 m behind the plug >= 342 mm; the dryer yanked away >= 587 mm
WRAP_TURNS = 2.0              # chosen (the ">= 2 turns" reading of "wrap round the handle"; rig: a 4-turn winding
                              # reads 2.8 held, scene_rig.json)
WRAP_END = 1.0                # chosen: the cord still makes >= 1 turn round the grip after the drawer shuts (rig: 1.3 /
                              # 2.2 turns after carrying, tucking the plug in and closing, scene_rig.json stow)
WRAP_R = 0.045                # chosen: a loose turn = within 45 mm of the grip axis (2.8 x the 16 mm grip radius)
WRAP_END_MARGIN = 0.005       # chosen: turns counted within the grip's length +- 5 mm
WRAP_ROOT_MARGIN = 0.021      # chosen (v5, 2026-12-14): at the grip's ROOT end the turns count down to the tip
                              # of the grip capsule's end cap (grip radius 16 mm) + 5 mm. The grip is a capsule: its rounded
                              # root cap and the barrel form a groove 16-18 mm deep, and a turn wound at the root settles in
                              # it (measured: a body run holds 1.07 turns on the cylinder + 1.06 in the groove for 35 s;
                              # a rig run 2.8 turns of which 1.1 in the groove). Those are turns round the grip. The butt end
                              # (where the cord leaves) keeps +- 5 mm. Was 5 mm at both ends (v4).
WRAP_FROM = 0.5               # chosen: the winding run starts where the turns were last < 0.5
WRAP_HAND_FRAC = 0.5          # chosen: a hand on the cord or the dryer on >= 50 % of the winding run's frames
OPEN_MIN = 0.24               # derived: the dryer's footprint is 0.206 m deep (catalog grip end 0.166 + barrel r 0.04)
                              # + 3 cm to lower it past the drawer front (rubric.md section 5)
CLOSED_MAX = 0.01             # chosen (as utensils_in_drawer): "shut" = within 1 cm of closed
CROSS_WIN_S = 0.1             # chosen (as utensils_in_drawer): an arm link on the drawer within 0.1 s ...
PUSH_FRAC = 0.5               # chosen (as utensils_in_drawer): ... or on >= 50 % of the sweep to the crossing
SWEEP_STILL = 0.02            # chosen (as utensils_in_drawer): the sweep starts where the drawer last < 2 cm/s
Q_AGREE = 0.005               # chosen (as utensils_in_drawer): logged slide position and pose-derived agree within 5 mm
IN_TOL = 0.01                 # chosen: "inside the box" = within its interior grown by 1 cm (the cord's 3.5 mm radius,
                              # a corner of the dryer's capsule bounding box)
REST_DZ = 0.03                # chosen: the dryer's frame (its underside) <= 3 cm above the drawer floor (on the floor
                              # or on its own cord), not perched on a wall
DROP_M = 0.03                 # chosen (as utensils_in_drawer / toys_in_lidded_bin): let go > 3 cm above rest
CARRY_WIN_S = 0.3             # chosen: the dryer was grasped by a hand within 0.3 s before it entered the box (hole 7)
THROW_M = 0.10                # chosen: let go <= 10 cm above where it comes to rest = put in (dropped a little, C6
                              # grades it); higher = thrown in, not "placed" (hole 7)
TIME_FULL, TIME_ZERO = 30.0, 60.0      # chosen (estimate of a person's ~15-20 s: unplug 2 s, wrap ~6 s, open 2 s,
                                       # place + tuck 4 s, close 1.5 s; full at ~2x, 0 at ~4x; rubric.md M3)
LDLJ_FULL, LDLJ_ZERO = -6.0, -12.0     # placeholder (as the kit's check_smoothness; as drink_water)
PINCH_FULL, PINCH_ZERO = 45.0, 90.0    # derived full (withdrawal 15.3-16.4 N, scene_rig.json, over skin mu ~1.0
                                       # contact v3 = 15 N summed normal at the minimum; x 3 = the top of the per-digit
                                       # 1.2-3x margin, AUTHORING 7.4) / chosen 0 (lateral pinch strength ~80-100 N [U])
PULL_FULL, PULL_ZERO = 25.0, 60.0      # chosen (as utensils_in_drawer): peak NET hand force along the slide
CLOSE_V_FULL, CLOSE_V_ZERO = 0.65, 1.2  # derived / chosen (as utensils_in_drawer: Jain et al. 2010 mean + 3 SD
                                        # x 1.875 peak / mean of a minimum-jerk stroke)
DRAWER_PT, DRAWER_PB = 0.012, 0.006    # derived (fixtures.build_drawer: 12 mm box side panels, 6 mm bottom)


# ---- scene ----------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        obj = C["objects"]
        self.z_T = float(C["table"]["z_top"])
        self.dryer = next(k for k, v in obj.items() if v.get("kind") == "hair_dryer")
        dc = obj[self.dryer]
        self.cord = dc["cord"]["entity"]
        self.vkey = dc["cord"]["extra_key"]
        self.ga = np.asarray(dc["grip"]["a_local"], float)
        self.gb = np.asarray(dc["grip"]["b_local"], float)
        self.aabb = np.asarray(dc["aabb"], float)
        self.plug = next(k for k, v in obj.items() if v.get("kind") == "nema_1_15_plug")
        pc = obj[self.plug]
        self.seat = np.asarray(pc["seated_pos"], float)
        self.pull_axis = np.asarray(pc["pull_axis_world"], float)
        self.exit_d = float(pc["exit_d"])
        self.outlet = pc["outlet"]
        self.drawer = next(k for k, v in obj.items() if v.get("fixture") == "drawer")
        wc = obj[self.drawer]
        self.e_box = wc["moving"]["entity"]
        self.e_mount = wc["mount"]["entity"]
        self.drawer_ents = [self.e_box, wc["entity"]]
        self.axis = np.asarray(wc["joint"]["axis_world"], float)
        self.h0 = np.asarray(wc["handle_pose0"]["pos"], float)
        self.q_key = f"{self.drawer}_q"
        self.m_pos = np.asarray(wc["mount"]["pos"], float)
        self.m_quat = np.asarray(wc["mount"]["quat"], float)
        pr = wc["params"]
        W, D, H, t, sc_ = (float(pr[k]) for k in ("width", "depth", "height", "panel", "slide_clear"))
        bh = (H - 2 * t - 0.01) / 2
        bd = (D - t - 0.02) / 2
        # interior of the drawer box at q = 0, in the mount frame (x across, y in, z up from the carcass base)
        self.box_lo0 = np.array([-(W / 2 - t - sc_ - DRAWER_PT), 0.0, H / 2 - bh + DRAWER_PB])
        self.box_hi0 = np.array([W / 2 - t - sc_ - DRAWER_PT, 2 * bd - DRAWER_PT, H / 2 + bh])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hands(ctx) -> list[str]:
    return K.hand("R").links + K.hand("L").links


def arms(ctx) -> list[str]:
    return hands(ctx) + K.body_group("forearms")


def supports(ctx) -> list[str]:
    s = sc(ctx)
    return ["table", s.outlet, s.e_box, s.e_mount, "floor"]


def on(ctx, ent, links=None) -> np.ndarray:
    lk = hands(ctx) if links is None else links
    return ctx.memo(("on", ent, tuple(lk)), lambda: K.touching(ctx, lk, [ent]))


# ---- the plug -------------------------------------------------------------------------------------------------------
def withdrawal(ctx) -> np.ndarray:
    """(T,) the plug's displacement out of the receptacle along its axis (m), from the logged pose."""
    def build():
        s = sc(ctx)
        p, _ = K.obj_pose(ctx, s.plug)
        return (p - s.seat) @ s.pull_axis
    return ctx.memo("withdrawal", build)


def plug_exit(ctx):
    """(exit frame, start of the extraction) or (None, None): the first frame the blades clear the face plate."""
    def build():
        w = withdrawal(ctx)
        f = B.first_true(w >= sc(ctx).exit_d)
        if f is None:
            return (None, None)
        k = np.flatnonzero(w[:f + 1] < BREAK_M)
        return (f, int(k[-1]) if k.size else 0)
    return ctx.memo("plug_exit", build)


def plug_held(ctx) -> np.ndarray:
    """(T,) the plug's body GRASPED by either hand (thumb or palm opposing >= 1 finger; grasp rule: a touch is not
    a pull, so a cord pull with a fingertip resting on the plug no longer completes the unplug)."""
    def build():
        s = sc(ctx)
        g = np.zeros(ctx.T, bool)
        for side in ("R", "L"):
            g |= K.grasped_by(ctx, side, s.plug, min_fingers=1, opposer="thumb_or_palm", ents=[s.plug]).holds
        return g
    return ctx.memo("plug_held", build)


def cord_stretch_near_plug(ctx) -> np.ndarray | None:
    """(T,) how much the cord's last CORD_NEAR_EDGES edges (next to the plug) are longer than on frame 0 (m), from the
    logged vertices (extra/<dryer>_cord_verts; vertex N-1 is the plug's), or None if the cord was not logged."""
    def build():
        V = cord_verts(ctx)
        if V is None:
            return None
        L = np.linalg.norm(np.diff(V[:, -(CORD_NEAR_EDGES + 1):], axis=1), axis=2).sum(axis=1)
        return L - L[0]
    return ctx.memo("cord_stretch_near_plug", build)


def cord_slack(ctx) -> bool:
    """Cord-stretch rule: the cord near the plug stays within CORD_STRETCH_MAX of its rest length from the last
    frame below 2 mm to the frame before the blades clear (the exit frame itself is excluded: the release snaps the
    cord, <= 2.4 mm in the rigs). A pull carried by the cord (the cord pulled, or the dryer moved away) stretches it
    by >= 342 mm in the rigs, so a grasp on the plug while the cord does the pulling no longer completes the unplug.
    Fails closed when the cord was not logged."""
    f, st = plug_exit(ctx)
    d = cord_stretch_near_plug(ctx)
    if f is None or d is None:
        return False
    return bool(np.max(d[st:max(f, st + 1)]) <= CORD_STRETCH_MAX)


def pulled_by_body(ctx) -> bool:
    f, st = plug_exit(ctx)
    if f is None:
        return False
    m = plug_held(ctx)
    w = B.n_frames(PULL_WIN_S, ctx.hz)
    return (bool(m[max(0, f - w):f + w + 1].any()) and B.frac(m[st:f + 1]) >= PLUG_FRAC
            and cord_slack(ctx))


def e_unplugged(ctx):
    f, _ = plug_exit(ctx)
    return f if (f is not None and pulled_by_body(ctx)) else None


# ---- the cord round the grip ----------------------------------------------------------------------------------------
def cord_verts(ctx):
    """(T, N, 3) the cord's vertices (extra/<dryer>_cord_verts; K.extra keeps only a first column), or None."""
    a = ctx.log.arrays.get(f"extra/{sc(ctx).vkey}")
    return None if a is None else np.asarray(a, np.float64).reshape(ctx.T, -1, 3)


def turns(ctx) -> np.ndarray:
    """(T,) turns of the cord round the grip axis: the signed angle swept between consecutive vertices that both lie
    within the grip's length (+ 5 mm at the butt, + the root cap 21 mm at the root, v5) and within WRAP_R of its axis,
    summed, |.| / 2 pi (rubric.md section 0)."""
    def build():
        s = sc(ctx)
        V = cord_verts(ctx)
        if V is None:
            return np.zeros(ctx.T)
        p, q = K.obj_pose(ctx, s.dryer)
        L = S.to_local(np.asarray(V, float), p, q) - s.ga             # (T, N, 3) grip frame origin at end a
        d = (s.gb - s.ga) / np.linalg.norm(s.gb - s.ga)
        e1 = np.cross(d, [0.0, 0.0, 1.0])
        e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 1e-6 else np.array([1.0, 0, 0])
        e2 = np.cross(d, e1)
        sa = L @ d
        ang = np.arctan2(L @ e2, L @ e1)
        r = np.linalg.norm(L - sa[..., None] * d, axis=-1)
        ok = (sa > -WRAP_ROOT_MARGIN) & (sa < np.linalg.norm(s.gb - s.ga) + WRAP_END_MARGIN) & (r < WRAP_R)
        da = (np.diff(ang, axis=1) + np.pi) % (2 * np.pi) - np.pi
        both = ok[:, 1:] & ok[:, :-1]
        return np.abs((da * both).sum(axis=1)) / (2 * np.pi)
    return ctx.memo("turns", build)


def e_wrapped(ctx):
    n = turns(ctx)
    held = B.held_for(n >= WRAP_TURNS, ctx.hz, HOLD_S)
    m = on(ctx, sc(ctx).cord) | on(ctx, sc(ctx).dryer)
    for f in np.flatnonzero(held[1:] & ~held[:-1]) + 1 if not held[0] else [0]:
        k = np.flatnonzero(n[:f + 1] < WRAP_FROM)
        st = int(k[-1]) if k.size else 0
        if f > st and B.frac(m[st:f + 1]) >= WRAP_HAND_FRAC:
            return int(f)
    return None


# ---- the drawer (as utensils_in_drawer) -----------------------------------------------------------------------------
def drawer_q(ctx) -> np.ndarray:
    """Slide position (m, + = out) from the handle's logged pose (a tampered joint signal earns nothing)."""
    def build():
        s = sc(ctx)
        p, _ = K.obj_pose(ctx, s.drawer)
        return (p - s.h0) @ s.axis
    return ctx.memo("drawer_q", build)


def q_ok(ctx) -> np.ndarray:
    ql = K.extra(ctx, sc(ctx).q_key)
    return np.ones(ctx.T, bool) if ql is None else np.abs(ql - drawer_q(ctx)) <= Q_AGREE + 0.002


def hand_on_drawer(ctx) -> np.ndarray:
    return ctx.memo("hand_on_drawer", lambda: K.touching(ctx, arms(ctx), sc(ctx).drawer_ents))


def hand_before(ctx, f) -> bool:
    """An arm link on the drawer at the crossing (+-0.1 s) or on >= 50 % of the sweep that led to it (as
    utensils_in_drawer)."""
    m = hand_on_drawer(ctx)
    w = B.n_frames(CROSS_WIN_S, ctx.hz)
    if m[max(0, f - w):f + w + 1].any():
        return True
    v = np.abs(np.gradient(drawer_q(ctx)) * ctx.hz)
    lo = max(0, f - B.n_frames(3.0, ctx.hz))
    k = np.flatnonzero(v[lo:f + 1] < SWEEP_STILL)
    st = lo + int(k[-1]) if k.size else lo
    return B.frac(m[st:f + 1]) >= PUSH_FRAC if f > st else False


def e_open(ctx):
    q, ok = drawer_q(ctx), q_ok(ctx)
    for f in np.flatnonzero((q[1:] >= OPEN_MIN) & (q[:-1] < OPEN_MIN)) + 1:
        if ok[f] and hand_before(ctx, int(f)):
            return int(f)
    return None


def inside(ctx, pts: np.ndarray) -> np.ndarray:
    """(T, ...) points (T, ..., 3) inside the drawer box interior (+ IN_TOL) at the current slide position."""
    s = sc(ctx)
    q = drawer_q(ctx)
    T = len(q)
    P = np.asarray(pts, float)
    mp = np.broadcast_to(s.m_pos, (T, 3))
    mq = np.broadcast_to(s.m_quat, (T, 4))
    Lc = S.to_local(P, mp, mq)
    extra = P.ndim - 2
    shift = (-q).reshape((T,) + (1,) * extra)
    lo = s.box_lo0 - IN_TOL
    hi = s.box_hi0 + IN_TOL
    y = Lc[..., 1] - shift
    return ((Lc[..., 0] > lo[0]) & (Lc[..., 0] < hi[0]) & (y > lo[1]) & (y < hi[1]) & (Lc[..., 2] > lo[2])
            & (Lc[..., 2] < hi[2]))


def dryer_corners(ctx) -> np.ndarray:
    s = sc(ctx)
    lo, hi = s.aabb
    C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    p, q = K.obj_pose(ctx, s.dryer)
    return S.to_world(np.broadcast_to(C, (len(p),) + C.shape), p, q)


def stowed(ctx) -> dict:
    """(T,) masks: dryer (all 8 bounding-box corners), plug (its frame), cord (every vertex) inside the box."""
    def build():
        s = sc(ctx)
        d = inside(ctx, dryer_corners(ctx)).all(axis=1)
        pp, _ = K.obj_pose(ctx, s.plug)
        pl = inside(ctx, pp[:, None, :])[:, 0]
        V = cord_verts(ctx)
        cd = inside(ctx, V).all(axis=1) if V is not None else np.zeros(ctx.T, bool)
        return {"dryer": d, "plug": pl, "cord": cd}
    return ctx.memo("stowed", build)


def dryer_grasped(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        g = np.zeros(ctx.T, bool)
        for side in SIDES:
            g |= K.grasped_by(ctx, side, s.dryer, min_fingers=1, opposer="thumb_or_palm", ents=[s.dryer]).holds
        return g
    return ctx.memo("dryer_grasped", build)


def dryer_lifted(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        p, _ = K.obj_pose(ctx, s.dryer)
        sup = K.touching(ctx, [s.dryer], supports(ctx), threshold=K.OBJ_TOUCH_N)
        return ~sup & (p[:, 2] >= p[0, 2] + LIFT_M) & dryer_grasped(ctx)
    return ctx.memo("dryer_lifted", build)


def e_lifted(ctx):
    return B.first_held(dryer_lifted(ctx), ctx.hz, HOLD_S)


def e_placed(ctx):
    """After E3 and E5: the dryer inside the box, resting low (<= REST_DZ above the floor), still for 0.5 s, no hand on
    it for HOLD_S, carried there (grasped within CARRY_WIN_S before it entered the box, let go <= THROW_M above its
    rest)."""
    e3, e5 = ctx.event("E3"), ctx.event("E5")
    if e3 is None or e5 is None:
        return None
    s = sc(ctx)
    p, q = K.obj_pose(ctx, s.dryer)
    floor_z = s.m_pos[2] + s.box_lo0[2]
    ins = stowed(ctx)["dryer"]
    low = p[:, 2] <= floor_z + REST_DZ
    st = B.stationary(p, q, ctx.hz)
    off = B.held_for(~on(ctx, s.dryer), ctx.hz, HOLD_S)
    ok = ins & low & st & off
    g = dryer_grasped(ctx)
    w = B.n_frames(CARRY_WIN_S, ctx.hz)
    for f in np.flatnonzero(ok):
        if f <= max(e3, e5):
            continue
        k = np.flatnonzero(~ins[:f + 1])
        entry = int(k[-1]) + 1 if k.size else 0
        kg = np.flatnonzero(g[:f + 1])
        if kg.size and kg[-1] >= entry - w and p[kg[-1], 2] - p[f, 2] <= THROW_M:
            return int(f)
    return None


def e_closed(ctx):
    e6 = ctx.event("E6")
    if e6 is None:
        return None
    q = drawer_q(ctx)
    held = B.held_for(q < CLOSED_MAX, ctx.hz, HOLD_S)
    stw = stowed(ctx)
    allin = stw["dryer"] & stw["plug"] & stw["cord"]
    for f in np.flatnonzero((q[1:] < CLOSED_MAX) & (q[:-1] >= CLOSED_MAX)) + 1:
        if f > e6 and held[f] and q_ok(ctx)[f] and allin[f] and hand_before(ctx, int(f)):
            return int(f)
    return None


def e_hand_up(ctx):
    z = ctx.memo("z_up", lambda: np.maximum(K.link_pose(ctx, K.hand("R").palm)[0][:, 2],
                                            K.link_pose(ctx, K.hand("L").palm)[0][:, 2]))
    return B.first_true(z > sc(ctx).z_T)


def e_home(ctx):
    fs = [ctx.event(e) for e in ("E6", "E7")]
    fs = [f for f in fs if f is not None]
    if not fs:
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), max(fs))


EVENTS = [
    Event("E1", "A hand up", e_hand_up, "a palm above the table top"),
    Event("E2", "Unplugged by the plug body", e_unplugged, "the plug's blades clear the face plate (withdrawal from the "
          "logged pose >= exit_d) with a hand on the plug within 0.1 s and on >= 50 % of the extraction; a pull by the "
          "cord or the dryer never fires it"),
    Event("E3", "Dryer lifted", e_lifted, "grasped (thumb or palm opposing >= 1 finger) and >= 3 cm up, off every "
          "support, for 0.2 s"),
    Event("E4", "Cord wrapped", e_wrapped, ">= 2 turns round the grip for 0.2 s, a hand on the cord or the dryer on "
          ">= 50 % of the winding run"),
    Event("E5", "Drawer opened", e_open, "slide position (from the handle's pose) crosses 0.24 m with an arm link on "
          "the drawer"),
    Event("E6", "Dryer in the drawer", e_placed, "after E3 and E5: inside the box, resting low, still, let go, carried "
          "in"),
    Event("E7", "Drawer closed with everything in", e_closed, "after E6: within 1 cm of shut for 0.2 s, pushed by an "
          "arm link, the dryer, the plug and every cord vertex inside the box"),
    Event("E8", "Hands home", e_home, "after E6 / E7: both wrists within 5 cm and 30 deg of their start pose"),
]


# ---- motion ---------------------------------------------------------------------------------------------------------
def first_onset(ctx):
    fe = ctx.event("E8")
    fs = [K.onset(ctx, s_, 0, fe) for s_ in SIDES]
    fs = [f for f in fs if f is not None]
    return min(fs) if fs else None


def check_m3(ctx):
    fe, fs = ctx.event("E8"), first_onset(ctx)
    if fe is None or fs is None:
        return ItemResult(0.0, {}, "Not timed: " + ("the hands never returned home (E8)." if fe is None
                                                     else "no movement onset."))
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole task took {dur:.1f} s (full <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def carry_side_window(ctx):
    """The hand that carried the dryer into the drawer and its carry window [lift run start, E6]."""
    e3, e6 = ctx.event("E3"), ctx.event("E6")
    if e3 is None or e6 is None:
        return None
    best = None
    for side in SIDES:
        g = K.grasped_by(ctx, side, sc(ctx).dryer, min_fingers=1, opposer="thumb_or_palm", ents=[sc(ctx).dryer]).holds
        k = np.flatnonzero(g[:e6 + 1])
        if k.size and (best is None or k[-1] > best[1]):
            best = (side, int(k[-1]))
    if best is None:
        return None
    side, last = best
    g = K.grasped_by(ctx, side, sc(ctx).dryer, min_fingers=1, opposer="thumb_or_palm", ents=[sc(ctx).dryer]).holds
    k = np.flatnonzero(~g[:last + 1])
    a = int(k[-1]) + 1 if k.size else 0
    # the carry itself: from the last frame the held dryer was still (< 2 cm/s) before it entered the box
    p, _ = K.obj_pose(ctx, sc(ctx).dryer)
    v = B.lin_speed(p, ctx.hz)
    ins = stowed(ctx)["dryer"]
    k = np.flatnonzero(~ins[:e6 + 1])
    entry = int(k[-1]) + 1 if k.size else e6
    k = np.flatnonzero(v[a:entry + 1] < SWEEP_STILL)
    if k.size:
        a = a + int(k[-1])
    return side, a, last


def check_m4(ctx):
    cw = carry_side_window(ctx)
    if cw is None:
        return ItemResult(0.0, {}, "No carry of the dryer into the drawer (E3 / E6).")
    side, a, b = cw
    if b - a < B.n_frames(0.3, ctx.hz):
        return ItemResult(0.0, {}, "The carry into the drawer was shorter than 0.3 s.")
    v = K.ldlj(ctx, side, a, b)
    if v is None:
        return ItemResult(0.0, {}, "No LDLJ for the carry.")
    return ItemResult(B.ramp(-v, -LDLJ_FULL, -LDLJ_ZERO), {"ldlj": v, "side": side},
                      f"The {side} hand carried the dryer in with LDLJ {v:.1f} (full >= {LDLJ_FULL}, 0 at {LDLJ_ZERO}).")


def check_m6(ctx):
    f = ctx.event("E8")
    if f is not None:
        return ItemResult(1.0, {}, f"Both hands back at their start pose at {ctx.fmt_t(f)}.")
    res = [K.check_home(s_)(ctx) for s_ in SIDES]
    return ItemResult(float(np.mean([r.score for r in res])), {}, "Hands home: " + " ".join(r.note for r in res))


def gate_e6(ctx):
    return ctx.event("E6") is not None, "the dryer was never put in the drawer (E6)"


# ---- contact --------------------------------------------------------------------------------------------------------
def check_c1(ctx):
    """The plug pulled out by its body: the share of the extraction frames with a hand on the plug; 0 when the plug came
    out with no hand on it (a pull by the cord or the dryer: a fault)."""
    f, st = plug_exit(ctx)
    if f is None:
        return ItemResult(0.0, {}, "The plug never came out of the receptacle.")
    if not pulled_by_body(ctx):
        return ItemResult(0.0, {"cord_pull": True}, f"FAULT: the plug came out at {ctx.fmt_t(f)} without a hand grasping "
                                                     "its body (pulled by the cord or the dryer).")
    fr = B.frac(plug_held(ctx)[st:f + 1])
    return ItemResult(B.ramp(-fr, -0.9, -PLUG_FRAC), {"plug_grasped_frac": fr},
                      f"The plug was pulled out by its body (grasped on {fr:.0%} of the extraction).")


def check_c2(ctx):
    f, st = plug_exit(ctx)
    if f is None or not pulled_by_body(ctx):
        return ItemResult(0.0, {}, "No pull on the plug body (E2).")
    Fs = K.force(ctx, hands(ctx), [sc(ctx).plug])[max(0, st - B.n_frames(0.5, ctx.hz)):f + 1]
    fm = float(np.max(Fs)) if Fs.size else 0.0
    if fm <= 0.0:
        return ItemResult(0.0, {}, "No hand force on the plug was logged.")
    return ItemResult(B.ramp(fm, PINCH_FULL, PINCH_ZERO), {"peak_pinch_N": fm},
                      f"Peak summed hand force on the plug {fm:.0f} N (full <= {PINCH_FULL:.0f}, 0 at {PINCH_ZERO:.0f}).")


def allowed(ctx) -> dict:
    s = sc(ctx)
    ok = [s.dryer, s.plug, s.cord, s.outlet, s.e_mount, "table:top"] + s.drawer_ents
    limp = [s.cord]                                  # hole 11: a hanging cord may touch any body link
    return {**K.ALLOWED_SEATED, "R_hand": ok, "L_hand": ok,
            "forearms": ["table:top", f"{s.e_mount}:top", s.e_box, s.dryer, s.cord] + s.drawer_ents,
            "R_arm": limp, "L_arm": limp, "torso": ["chair"] + limp, "legs": ["chair", "floor"] + limp,
            "pelvis": ["chair"] + limp}


def check_c3(ctx):
    return K.check_allowed_contacts(allowed(ctx))(ctx)


def net_force(ctx, ents, links) -> np.ndarray:
    """(T, 3) NET normal force the links exert on `ents` (as utensils_in_drawer / AUTHORING s.14 hole 2)."""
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


def check_c4(ctx):
    if ctx.event("E5") is None and ctx.event("E7") is None:
        return ItemResult(0.0, {}, "The drawer was never worked by a hand (E5 / E7).")
    s = sc(ctx)
    Fa = np.abs(net_force(ctx, s.drawer_ents, arms(ctx)) @ s.axis)
    fm = float(Fa.max()) if Fa.size else 0.0
    return ItemResult(B.ramp(fm, PULL_FULL, PULL_ZERO), {"peak_net_axial_N": fm},
                      f"Peak net hand force along the slide {fm:.0f} N (full <= {PULL_FULL:.0f}, 0 at {PULL_ZERO:.0f}).")


REBOUND_FAR = 0.05              # rebound window (chosen): "far from closed" = 5 cm (5 x the closed band); a part
                                # that rebounds less than this off its stop is still in the same closing


def slam_lo(q, f: int, band: float, far: float, pre_n: int) -> int:
    """Rebound window (source/rubric.md section 9): the closing-speed window opens `pre_n` frames before the FIRST entry into
    the closed band since the part was last >= `far` from closed, not before the final entry. A slam that rebounds out
    of the band and is then closed gently is still read."""
    k = np.flatnonzero(q[:f + 1] >= far)
    if not k.size:                                # never far from closed: the final entry, as before
        return max(0, f - pre_n)
    s0 = int(k[-1])
    e = np.flatnonzero(q[s0:f + 1] < band)
    return max(0, (s0 + int(e[0]) if e.size else f) - pre_n)


def check_c5(ctx):
    f = ctx.event("E7")
    if f is None:
        return ItemResult(0.0, {}, "The drawer was not pushed shut (E7).")
    q = drawer_q(ctx)
    lo = slam_lo(q, f, CLOSED_MAX, REBOUND_FAR, B.n_frames(0.3, ctx.hz))   # rebound window
    v = np.abs(np.gradient(q) * ctx.hz)[lo:f + 1]
    vm = float(v.max()) if v.size else 0.0
    return ItemResult(B.ramp(vm, CLOSE_V_FULL, CLOSE_V_ZERO), {"v_max": vm},
                      f"Closing speed {vm:.2f} m/s (full <= {CLOSE_V_FULL}, 0 at {CLOSE_V_ZERO}).")


def check_c6(ctx):
    """Laid in, not dropped: the dryer's height at the end of the carrying grasp (hole 4) <= DROP_M above its rest."""
    cw = carry_side_window(ctx)
    f6 = ctx.event("E6")
    if cw is None or f6 is None:
        return ItemResult(0.0, {}, "The dryer was not put in the drawer (E6).")
    p, _ = K.obj_pose(ctx, sc(ctx).dryer)
    dz = float(p[cw[2], 2] - p[f6, 2])
    return ItemResult(1.0 if dz <= DROP_M else 0.0, {"release_dz_m": dz},
                      f"Let go {dz * 100:.1f} cm above where it rests (full <= {DROP_M * 100:.0f} cm).")


# ---- manipulation ---------------------------------------------------------------------------------------------------
def check_x6(ctx):
    """End state (the row's success criterion): unplugged by the body (E2), the drawer shut at the last frame with the
    dryer, the plug and the cord inside, the cord still >= WRAP_END turns round the grip, no hand on the drawer's
    contents (hole 9), after E7."""
    if ctx.event("E7") is None or ctx.event("E2") is None:
        return ItemResult(0.0, {}, "Not done: " + ("never unplugged by the plug body (E2)." if ctx.event("E2") is None
                                                   else "the drawer was never closed with everything in (E7)."))
    s = sc(ctx)
    stw = stowed(ctx)
    q = drawer_q(ctx)
    n = turns(ctx)
    ok = {"shut": bool(q[-1] < CLOSED_MAX), "dryer_in": bool(stw["dryer"][-1]), "plug_in": bool(stw["plug"][-1]),
          "cord_in": bool(stw["cord"][-1]), "wrapped": bool(n[-1] >= WRAP_END),
          "hands_off": not bool((on(ctx, s.dryer) | on(ctx, s.cord) | on(ctx, s.plug))[-1])}
    bad = [k for k, v in ok.items() if not v]
    return ItemResult(0.0 if bad else 1.0, {**ok, "turns_end": float(n[-1])},
                      "Dryer unplugged, wrapped and shut in the drawer." if not bad else f"End state fails: {bad}.")


ITEMS = [
    Item("M1", "motion", "Body", "Unplug, wrap, put in, close in a sensible order", 5,
         K.check_order([("E2", "<", "E4"), ("E4", "<", "E6"), ("E5", "<", "E6"), ("E6", "<", "E7"),
                        ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole task takes a person-like time", 3, check_m3),
    Item("M4", "motion", "Hand", "The dryer is carried into the drawer in one smooth movement", 5, check_m4),
    Item("M5", "motion", "Body", "Physically plausible human motion", 6,
         K.check_plausibility(["dryer", "plug"], reach=None), multiplier="progress"),
    Item("M6", "motion", "Hands", "Both hands return to their rest position", 4, check_m6, gate=gate_e6,
         gate_label="E6"),
    Item("C1", "contact", "Hand", "\"Unplug\": the plug pulled by its body, never by the cord", 8, check_c1),
    Item("C2", "contact", "Hand", "The plug is pinched with person-like force", 5, check_c2),
    Item("C3", "contact", "All links", "Only the hands (and arms on the drawer) touch the objects", 5, check_c3,
         multiplier="progress"),
    Item("C4", "contact", "Hands", "The drawer is pulled and pushed with person-like force", 4, check_c4),
    Item("C5", "contact", "Drawer", "The drawer is closed without slamming", 4, check_c5),
    Item("C6", "contact", "Dryer", "The dryer is laid in, not dropped", 4, check_c6),
    Item("X1", "manipulation", "Plug", "\"Unplug the cord\"", 10, K.check_event("E2", "Unplugged by the plug body at "
         "{t}.", "Never unplugged by the plug body (E2).")),
    Item("X2", "manipulation", "Cord", "\"Wrap it loosely around the handle\" (>= 2 turns)", 9,
         K.check_event("E4", "Cord wound >= 2 turns round the grip at {t}.", "The cord was never wrapped (E4).")),
    Item("X3", "manipulation", "Drawer", "\"Open the drawer\" (>= 0.24 m, by the person)", 6,
         K.check_event("E5", "Drawer opened at {t}.", "The drawer was never opened far enough by a hand (E5).")),
    Item("X4", "manipulation", "Dryer", "\"Place the dryer inside\"", 9,
         K.check_event("E6", "Dryer let go in the drawer at {t}.", "The dryer was never put in the drawer (E6).")),
    Item("X5", "manipulation", "Drawer", "\"Close the drawer\" with the dryer, cord and plug inside", 6,
         K.check_event("E7", "Drawer shut with everything in at {t}.", "Never shut with everything in (E7)."),
         gate=gate_e6, gate_label="E6"),
    Item("X6", "manipulation", "Scene", "\"Dryer unplugged and in the drawer with cord wrapped; drawer closed\"", 5,
         check_x6),
]


def build_rubric() -> Rubric:
    return Rubric(task="hair_dryer", title="Put away a hair dryer", items=list(ITEMS), events=list(EVENTS))
