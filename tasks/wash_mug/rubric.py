"""wash_mug rubric (ADL-012, PENDING PHYSICS): source/rubric.md implemented on simulation logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Written against the planned water and soap emitters (not built): "wet",
"soaped" and "rinsed" are judged from the stream's geometry (an object under the faucet's outlet while the water runs:
extra/faucet_q, constants faucet.emitter.outlet; v2: the emitter is built, so "running" also needs
extra/faucet_flow_mlps > 0 and extra/faucet_dry 0, and E3 / E6 need the water entity touching the sponge / the mug) and the soap bottle's pose, cap angle (extra/soap_q)
and the hand's squeeze; "clean" is scrub coverage (sponge vertices pressed over sampled patches of the mug's inside
and outside). Since v7 the sponge is a sponge dish wand
(m9_dish_wand: entity sponge = handle, sponge_head = foam head, extra/sponge_verts = points on the head; before: a 3D flex). Judgment calls are marked # CHOICE (source/rubric.md
section 6). Chain policy: the end states X4 (faucet off), X5 (mug upside down in the rack) and X6 (cap closed) are the
ADL's success criteria and are read at the last frame; manner items never gate an event. v12: X5 is
gated on E6 (rinsed), as E8 is: the success line reads "Mug rinsed and upside down in the dish rack"; E6 counts after the
inside scrub (E4 + inside >= 60 %) instead of after E5. v14 (tightening): new end-state
item X8 "the sponge wand stands back in its caddy" (text: "The right hand stands the sponge back in its caddy"), 2 points
taken from X2 (12 -> 10); a wand dropped into the basin or left perched on the rim loses it.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
MUG, SP, SOAP, FAUCET, RACK, SINK = "mug", "sponge", "soap", "faucet", "rack", "table"
# Task v7: the scrub tool is a sponge dish wand (m9_dish_wand). Entity "sponge" = its handle (what
# the hand holds), HEAD = its foam head (what scrubs, gets wet and takes the soap); extra/sponge_verts = points on the
# head. Derived references re-pointed (items, points and thresholds unchanged): "a hand on the sponge" = a hand on TOOL;
# "the sponge touches the mug" / "the water touches the sponge" = HEAD; C5's press force = the head's force on the mug.
HEAD = "sponge_head"
TOOL = [SP, HEAD]
WATER = "water"               # v2: the emitter's particle entity (log meta particle_entity)
WATER_TOUCH_N = 1e-6          # chosen: any logged water record counts as touching (a 0.28 g particle weighs 2.7 mN)
LEVER_ENTS = ["faucet", "faucet_lever"]      # the faucet fixture's grip and hub (fixtures.py lever entities)

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
ON_DEG, OPEN_DEG, OFF_DEG = 15.0, 10.0, 3.0   # chosen: lever lifted >= 15 deg (on), water runs >= 10 deg, off <= 3
LEVER_TOUCH_S = 0.5           # chosen: a hand on the lever within 0.5 s of the change
STREAM_R = 0.04               # chosen: "under the stream" = within 4 cm of the outlet's vertical axis ...
STREAM_DZ = (0.03, 0.25)      # chosen: ... 3-25 cm below the outlet
WET_S = 1.0                   # chosen: the sponge under the running stream >= 1 s
CAP_OPEN_DEG = 60.0           # chosen: the flip cap open
INVERT_DEG = 120.0            # chosen: the bottle (or the mug, to empty it) turned over: axis > 120 deg from up
NOZZLE_XY, NOZZLE_DZ = 0.05, 0.06       # chosen: the nozzle within 5 cm (xy) and 0-6 cm above the sponge's top
SQUEEZE_N, SQUEEZE_S = 8.0, 0.3         # chosen: a squeeze = the summed hand force on the bottle >= 8 N above the
                                        # holding force (its median 0.5-1.5 s earlier) for 0.3 s (the planned emitter's
                                        # trigger; holding a 0.44 kg bottle already takes ~20 N summed)
PATCH_M = 0.010               # chosen: a patch is scrubbed when a sponge vertex ON ITS SIDE of the wall (inside the
                              # cavity / outside the wall) comes within 10 mm (half the sponge's vertex spacing: 18-19 mm
                              # on the v1-v6 block, 17-18 mm on the v7 wand head) while a hand touches the tool and the
                              # head touches the mug (v7)
COVER_FULL, COVER_ZERO = 0.60, 0.30     # chosen: 60 % of the inside and of the outside patches = scrubbed
RINSE_S = 2.0                 # chosen: the mug under the running stream >= 2 s in total after scrubbing
RACK_DEG = 150.0              # chosen: upside down = axis > 150 deg from up
STILL_V, STILL_S = 0.01, 0.5  # chosen (kit STILL_V / STILL_S)
HOLD_S = 0.2                  # chosen (kit HOLD_S)
TIME_FULL, TIME_ZERO = 40.0, 80.0       # estimate (wash and rinse one mug 20-40 s;
                                        # ~15 s per dish U, a full load 60 min V-cit) / chosen 80 s
STROKES_FULL, STROKES_ZERO = 10, 2      # chosen: >= 10 one-way strokes (5 back-and-forth) of >= 1 cm
STROKE_MIN_M = 0.01           # chosen
LEVER_V_FULL, LEVER_V_ZERO = 3.0, 10.0  # chosen: lever speed rad/s (no slamming the faucet)
ROLE_FULL, ROLE_ZERO = 0.8, 0.4         # chosen: fraction of scrub frames with the mug held by the other hand
PRESS_BAND = (1.0, 3.0, 15.0, 30.0)     # chosen: median press force while scrubbing (N). v1-v6: the summed hand force on
                                        # the sponge block; v7: the head's force on the mug (on a handle the hand's
                                        # force is its grip, not the press). Band unchanged.
OBJ_TOUCH_N = K.OBJ_TOUCH_N   # chosen (kit default)
# v4: "a hand on" the 8 g flip cap is read at the cap's own force, not the kit's 0.5 N body-touch
# default (its 0.004 N m hinge resists 0.12 N at the tab's edge, so a finger that opens it never carries 0.5 N).
CAP_FRICTION_NM = 0.004       # derived: task.yaml soap hinge frictionloss
CAP_LEVER_M = 0.034           # derived: task.yaml tab's outer edge (0.030 + 0.004 m from the hinge)
LIGHT_FACTOR = 0.5            # chosen (no source; as cereal_milk): half the quasi-static turning force
CAP_TOUCH_N = max(OBJ_TOUCH_N, LIGHT_FACTOR * CAP_FRICTION_NM / CAP_LEVER_M)     # 0.059 N
CADDY = "caddy"
# v14: "stands the sponge back in its caddy" = at the end the wand's tip (the foam head's lower end, the
# sponge frame origin) is down in the caddy cup, in the caddy's own (slanted) frame: within its inner half-width and no
# higher than SEAT_Z above the cup floor, with no hand on the wand, still.
SEAT_XY = 0.025               # derived: task.yaml caddy walls at +-0.0265 m, 1.5 mm half-thick -> inner half-width 25 mm
SEAT_Z = 0.025                # chosen: tip <= 25 mm up the cup axis (seated it rests at ~5 mm; perched on the rim it is at
                              # ~49 mm): at least 24 of the 45 mm walls around the 70 mm head
MUG_R, MUG_WALL, MUG_H, MUG_FLOOR = 0.040, 0.005, 0.096, 0.008   # derived from the catalog entry mug_ceramic_11oz
                                                                 # (round_profile r 0.04, wall 0.005, height 0.096)


# ---- helpers -------------------------------------------------------------------------------------------------------
def xarr(ctx, key):
    a = ctx.log.arrays.get(f"extra/{key}")
    return None if a is None else np.asarray(a, np.float64).reshape(ctx.T, -1)


def lever_deg(ctx) -> np.ndarray:
    return ctx.memo("A4.lever", lambda: np.degrees(K.joint_q(ctx, FAUCET)))


def cap_deg(ctx) -> np.ndarray:
    return ctx.memo("A4.cap", lambda: np.degrees(K.joint_q(ctx, SOAP)))


def outlet(ctx) -> np.ndarray:
    """v2: the built emitter's outlet (world; was the planned spout's outlet region)."""
    return np.asarray(K.obj_const(ctx, FAUCET)["emitter"]["outlet"], float)


def under_stream(ctx, p: np.ndarray) -> np.ndarray:
    o = outlet(ctx)
    d = np.linalg.norm(p[:, :2] - o[:2], axis=-1)
    dz = o[2] - p[:, 2]
    return (d <= STREAM_R) & (dz >= STREAM_DZ[0]) & (dz <= STREAM_DZ[1])


def running(ctx) -> np.ndarray:
    """The lever open AND (v2) the emitter flowing (extra/faucet_flow_mlps > 0, extra/faucet_dry 0)."""
    def build():
        fl, dry = K.extra(ctx, "faucet_flow_mlps"), K.extra(ctx, "faucet_dry")
        if fl is None or dry is None:
            raise KeyError("no extra/faucet_flow_mlps / faucet_dry in the log (the e6_faucet_drain emitter)")
        return (lever_deg(ctx) >= OPEN_DEG) & (np.asarray(fl) > 0) & (np.asarray(dry) == 0)
    return ctx.memo("WM.running", build)


def water_on(ctx, ent) -> np.ndarray:
    """v2: (T,) the water particles touch `ent` (any logged record)."""
    return ctx.memo(("WM.wet", ent), lambda: K.touching(ctx, WATER, ent, threshold=WATER_TOUCH_N))


def verts(ctx) -> np.ndarray:
    def build():
        a = xarr(ctx, f"{SP}_verts")
        if a is None:
            raise KeyError(f"log has no extra/{SP}_verts")
        return a.reshape(ctx.T, -1, 3)
    return ctx.memo("A4.verts", build)


def sp_centre(ctx) -> np.ndarray:
    return ctx.memo("A4.spc", lambda: verts(ctx).mean(axis=1))


def axis_deg(ctx, obj) -> np.ndarray:
    return ctx.memo(("A4.axis", obj), lambda: np.degrees(K.tilt(ctx, obj)))


def hand_links(sides=("R", "L")):
    return [l for s in sides for l in K.hand(s).links]


def hand_touch(ctx, ents, sides=("R", "L")) -> np.ndarray:
    return K.touching(ctx, hand_links(sides), ents)


def recent(mask, n):
    c = np.concatenate([[0], np.cumsum(mask.astype(int))])
    i = np.arange(len(mask))
    return (c[i + 1] - c[np.maximum(0, i + 1 - n)]) > 0


def patches() -> tuple[np.ndarray, np.ndarray]:
    """Mug-frame sample points: inside (inner wall r - wall at 4 heights x 8 azimuths + a floor ring at r 0.025) and
    outside (outer wall at 4 heights x 8 azimuths + a bottom ring), CHOICE 2."""
    az = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    hz = np.linspace(0.020, 0.085, 4)
    ri = MUG_R - MUG_WALL
    inside = [[ri * np.cos(a), ri * np.sin(a), h] for h in hz for a in az]
    inside += [[0.025 * np.cos(a), 0.025 * np.sin(a), MUG_FLOOR + 0.002] for a in az[::2]]
    outside = [[MUG_R * np.cos(a), MUG_R * np.sin(a), h] for h in hz for a in az]
    outside += [[0.025 * np.cos(a), 0.025 * np.sin(a), 0.0] for a in az[::2]]
    return np.array(inside), np.array(outside)


def scrub_frames(ctx) -> np.ndarray:
    """A hand touches the tool (handle or head) and its head touches the mug (v7)."""
    def build():
        return hand_touch(ctx, TOOL) & K.touching(ctx, HEAD, MUG, threshold=OBJ_TOUCH_N)
    return ctx.memo("A4.scrubf", build)


def coverage(ctx) -> dict:
    """Cumulative fraction of inside / outside patches scrubbed, per frame (CHOICE 2)."""
    def build():
        P_in, P_out = patches()
        pm, qm = K.obj_pose(ctx, MUG)
        fr = np.flatnonzero(scrub_frames(ctx))
        hit_in = np.zeros(len(P_in), bool)
        hit_out = np.zeros(len(P_out), bool)
        cin, cout = np.zeros(ctx.T), np.zeros(ctx.T)
        first_in = np.full(len(P_in), ctx.T)
        first_out = np.full(len(P_out), ctx.T)
        V = verts(ctx)
        for f in fr:
            loc = K.S.qinvrot(np.broadcast_to(qm[f], (V.shape[1], 4)), V[f] - pm[f])
            rv = np.hypot(loc[:, 0], loc[:, 1])
            vin = (rv < MUG_R - MUG_WALL) & (loc[:, 2] > MUG_FLOOR)          # vertices inside the mug's cavity
            vout = (rv > MUG_R) | (loc[:, 2] < 0.0)                           # vertices outside its wall / below it
            d_in = np.linalg.norm(P_in[:, None] - loc[None], axis=-1)
            d_out = np.linalg.norm(P_out[:, None] - loc[None], axis=-1)
            di = (np.where(vin[None], d_in, np.inf).min(axis=1) <= PATCH_M) if vin.any() else np.zeros(len(P_in), bool)
            do = (np.where(vout[None], d_out, np.inf).min(axis=1) <= PATCH_M) if vout.any() else np.zeros(len(P_out), bool)
            first_in = np.where(di & (first_in == ctx.T), f, first_in)
            first_out = np.where(do & (first_out == ctx.T), f, first_out)
            hit_in |= di
            hit_out |= do
        for f_ in first_in[first_in < ctx.T]:
            cin[f_:] += 1
        for f_ in first_out[first_out < ctx.T]:
            cout[f_:] += 1
        return {"in": cin / len(P_in), "out": cout / len(P_out), "n_frames": int(len(fr))}
    return ctx.memo("A4.cover", build)


# ---- events --------------------------------------------------------------------------------------------------------
def lever_by_hand(ctx, cond: np.ndarray, after=None):
    """First frame `cond` begins (a run start) with a hand on the faucet within 0.5 s before (CHOICE 1)."""
    s0 = 0 if after is None else after
    touch = recent(hand_touch(ctx, LEVER_ENTS), B.n_frames(LEVER_TOUCH_S, ctx.hz))
    starts, _ = B.runs(cond)
    for s in starts:
        if s >= s0 and touch[s]:
            return int(s)
    return None


def e2(ctx):
    return lever_by_hand(ctx, lever_deg(ctx) >= ON_DEG)


def e3_mask(ctx):
    return under_stream(ctx, sp_centre(ctx)) & running(ctx)


def e3(ctx):
    """After E2: the first frame from which the sponge stays under the running stream for WET_S, with the water
    touching it on >= 1 frame of that window (v2)."""
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    m = e3_mask(ctx)
    n = max(1, B.n_frames(WET_S, ctx.hz))
    cm = np.concatenate([[0], np.cumsum(m.astype(int))])
    cw = np.concatenate([[0], np.cumsum(water_on(ctx, HEAD).astype(int))])   # v7: the water reaches the HEAD
    for f in range(f2 + 1, ctx.T - n + 1):
        if cm[f + n] - cm[f] == n and cw[f + n] - cw[f] > 0:
            return int(f)
    return None


def nozzle(ctx) -> np.ndarray:
    p, q = K.obj_pose(ctx, SOAP)
    nl = np.asarray(K.obj_const(ctx, SOAP).get("nozzle_local", [0, 0, 0.188]), float)
    return p + K.S.qrot(q, np.broadcast_to(nl, p.shape))


def e4_mask(ctx):
    """CHOICE 3: soap onto the sponge = cap open, bottle turned over with the nozzle just above the sponge, and a hand
    squeezing the bottle (the planned squeeze emitter's trigger)."""
    nz = nozzle(ctx)
    V = verts(ctx)
    top = V[:, :, 2].max(axis=1)
    c = sp_centre(ctx)
    near = (np.linalg.norm(nz[:, :2] - c[:, :2], axis=-1) <= NOZZLE_XY) & (nz[:, 2] >= top) & \
        (nz[:, 2] <= top + NOZZLE_DZ)
    F = K.force(ctx, hand_links(), [SOAP])
    a, b = B.n_frames(1.5, ctx.hz), B.n_frames(0.5, ctx.hz)
    base = np.array([np.median(F[max(0, i - a):max(1, i - b)]) for i in range(ctx.T)])
    squeeze = (F - base) >= SQUEEZE_N
    return (cap_deg(ctx) >= CAP_OPEN_DEG) & (axis_deg(ctx, SOAP) >= INVERT_DEG) & near & squeeze


def e5(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    cv = coverage(ctx)
    m = (cv["in"] >= COVER_FULL) & (cv["out"] >= COVER_FULL)
    return B.first_true(m, f4 + 1)


def e6_start(ctx):
    """v12: the rinse counts after the soaped mug's INSIDE scrub (E4, then inside coverage >= 60 %),
    no longer after E5 (inside AND outside). The outside half stays in E5 / X2 / M1. Was: after E5."""
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    return B.first_true(coverage(ctx)["in"] >= COVER_FULL, f4 + 1)


def e6(ctx):
    """CHOICE 4: rinsed = after the scrub (v12: E4 + the inside scrub), the mug under the running stream for 2 s in
    total, then tipped over (> 120 deg) over the basin to empty it."""
    f5 = e6_start(ctx)
    if f5 is None:
        return None
    pm, _ = K.obj_pose(ctx, MUG)
    u = under_stream(ctx, pm + [0, 0, 0.05]) & running(ctx)
    u[:f5 + 1] = False
    cum = np.cumsum(u) / ctx.hz
    wet = np.cumsum(u & water_on(ctx, MUG))                      # v2: the water reached the mug
    fr = B.first_true((cum >= RINSE_S) & (wet > 0))
    if fr is None:
        return None
    basin = np.asarray(ctx.C["sink"]["basin"]["rim_polygon"], float)
    over = np.all((pm[:, :2] >= basin.min(0)) & (pm[:, :2] <= basin.max(0)), axis=-1)
    return B.first_true((axis_deg(ctx, MUG) >= INVERT_DEG) & over, fr)


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    off = B.held_for(lever_deg(ctx) <= OFF_DEG, ctx.hz, 0.5)
    return lever_by_hand(ctx, lever_deg(ctx) <= OFF_DEG, f6 + 1) if off[f6 + 1:].any() else None


def in_rack(ctx) -> np.ndarray:
    def build():
        pm, _ = K.obj_pose(ctx, MUG)
        lo, hi = (np.asarray(v, float) for v in K.obj_const(ctx, RACK)["regions"]["tray"]["box_world"])
        inside = np.all((pm >= lo) & (pm <= hi), axis=-1)
        return inside & (axis_deg(ctx, MUG) >= RACK_DEG) & K.touching(ctx, MUG, RACK, threshold=OBJ_TOUCH_N)
    return ctx.memo("A4.inrack", build)


def e8_mask(ctx):
    free = ~K.touching(ctx, K.body_links(ctx), MUG)
    return in_rack(ctx) & free & K.still(ctx, MUG, STILL_V, hold_s=STILL_S)


def e9_mask(ctx):
    return K.home_mask(ctx, "R") & K.home_mask(ctx, "L")


def e9(ctx):
    a, b = ctx.event("E7"), ctx.event("E8")
    if a is None or b is None:
        return None
    return B.first_true(e9_mask(ctx), max(a, b) + 1)


EVENTS = [
    Event("E1", "A hand up", K.ev(lambda c: (K.link_pose(c, K.hand("R").palm)[0][:, 2] > K.table_top(c)) |
                                       (K.link_pose(c, K.hand("L").palm)[0][:, 2] > K.table_top(c))),
          "a wrist above the counter top"),
    Event("E2", "Faucet on", e2, "the lever reaches >= 15 deg with a hand on it within 0.5 s"),
    Event("E3", "Sponge wetted", e3,
          "after E2: the sponge's centre under the outlet while the water runs, 1 s, the water touching it"),
    Event("E4", "Soap squeezed onto the sponge", K.ev(e4_mask, after="E3", hold_s=SQUEEZE_S),
          "after E3: cap >= 60 deg, bottle turned over, nozzle within 5 cm / 0-6 cm above the sponge, squeezed >= 10 N, "
          "0.3 s"),
    Event("E5", "Mug scrubbed inside and out", e5,
          "after E4: >= 60 % of the inside and of the outside patches scrubbed (sponge vertex within 10 mm, hand on it)"),
    Event("E6", "Mug rinsed", e6, "after E4 and the inside scrub (inside >= 60 %; was after E5): under the "
          "running stream 2 s in total with the water touching it, then tipped > 120 deg over the basin"),
    Event("E7", "Faucet off", e7, "after E6: the lever back to <= 3 deg with a hand on it, staying there 0.5 s"),
    Event("E8", "Mug upside down in the rack", K.ev(e8_mask, after="E6"),
          "after E6: on the rack's tray, axis > 150 deg from up, no hand on it, still 0.5 s"),
    Event("E9", "Hands home", e9, "after E7 and E8: both wrists within 5 cm / 30 deg of t = 0, stationary"),
]


# ---- checks --------------------------------------------------------------------------------------------------------
def check_m6(ctx):
    fr = np.flatnonzero(scrub_frames(ctx))
    if fr.size < 3:
        return ItemResult(0.0, {}, "No scrubbing (the sponge never pressed on the mug by a hand).")
    pm, qm = K.obj_pose(ctx, MUG)
    r = K.S.qinvrot(qm[fr], sp_centre(ctx)[fr] - pm[fr])
    best = 0
    for x in r.T:                                    # each mug-frame axis; the stroke count is the best axis's
        n, ext, d = 0, x[0], 0
        for v in x[1:]:
            if d >= 0 and v > ext:
                ext, d = v, 1
            elif d <= 0 and v < ext:
                ext, d = v, -1
            if d == 1 and ext - v >= STROKE_MIN_M:
                n, ext, d = n + 1, v, -1
            elif d == -1 and v - ext >= STROKE_MIN_M:
                n, ext, d = n + 1, v, 1
        best = max(best, n)
    n = best
    sc_ = B.ramp(-n, -STROKES_FULL, -STROKES_ZERO)
    return ItemResult(sc_, {"strokes": n}, f"{n} scrubbing stroke(s) of >= 1 cm (reversals along the best mug-frame axis) "
                      f"(full credit >= {STROKES_FULL}, 0 at {STROKES_ZERO}).")


def gate_scrub(ctx):
    return bool(scrub_frames(ctx).any()), "no scrubbing"


def check_m8(ctx):
    q = K.joint_q(ctx, FAUCET)
    v = float(np.abs(np.diff(q)).max() * ctx.hz) if len(q) > 1 else 0.0
    return ItemResult(B.ramp(v, LEVER_V_FULL, LEVER_V_ZERO), {"max_rad_s": v},
                      f"Fastest lever movement {v:.1f} rad/s (full credit <= {LEVER_V_FULL:g}, 0 at {LEVER_V_ZERO:g}: "
                      f"no slamming).")


def check_c1(ctx):
    fr = scrub_frames(ctx)
    if not fr.any():
        return ItemResult(0.0, {}, "No scrubbing.")
    ok = np.zeros(ctx.T, bool)
    for s, o in (("R", "L"), ("L", "R")):
        sponge_hand = K.touching(ctx, K.hand(s).links, TOOL)
        mug_hand = K.touching(ctx, K.hand(o).links, MUG)
        ok |= sponge_hand & mug_hand & ~K.touching(ctx, K.hand(o).links, TOOL)
    f = float(ok[fr].mean())
    return ItemResult(B.ramp(-f, -ROLE_FULL, -ROLE_ZERO), {"two_hand_frac": f},
                      f"While scrubbing, one hand holds the mug and the other the sponge on {f:.0%} of frames (full "
                      f"credit >= {ROLE_FULL:.0%}, 0 at {ROLE_ZERO:.0%}; the other hand holds the mug or steadies it on the counter).")


def check_c2(ctx):
    fr = scrub_frames(ctx)
    if not fr.any():
        return ItemResult(0.0, {}, "No scrubbing.")
    # Task v10: a fist on the wand's straight handle is a power grip (fingers vs the palm, the
    # thumb wrapped over the fingers), so the palm counts as the opposer as well as the thumb (kit "thumb_or_palm").
    g = (K.grasped_by(ctx, "R", SP, min_fingers=1, opposer="thumb_or_palm").holds
         | K.grasped_by(ctx, "L", SP, min_fingers=1, opposer="thumb_or_palm").holds)
    f = float(g[fr].mean())
    return ItemResult(B.ramp(-f, -0.8, -0.4), {"grasp_frac": f},
                      f"The sponge is held in a grasp on {f:.0%} of the scrubbing frames (full credit >= 80 %).")


def check_c4(ctx):
    pts = 0.0
    notes = []
    for eid, what in (("E2", "on"), ("E7", "off")):
        f = ctx.event(eid)
        if f is None:
            notes.append(f"faucet never turned {what}")
            continue
        lo = max(0, f - B.n_frames(LEVER_TOUCH_S, ctx.hz))
        r = K.touching(ctx, K.hand("R").links, LEVER_ENTS)[lo:f + 1].any()
        pts += 0.5 * r
        notes.append(f"turned {what} by the {'right' if r else 'left'} hand")
    return ItemResult(pts, {}, "Faucet: " + "; ".join(notes) + " (the text: the right hand).")


def check_c5(ctx):
    fr = scrub_frames(ctx)
    if not fr.any():
        return ItemResult(0.0, {}, "No scrubbing.")
    F = float(np.median(K.force(ctx, [HEAD], [MUG])[fr]))                 # v7: the head's force on the mug
    return ItemResult(K.band(F, *PRESS_BAND), {"median_N": F},
                      f"Median force of the sponge head on the mug while scrubbing {F:.1f} N (full credit {PRESS_BAND[1]:g}-"
                      f"{PRESS_BAND[2]:g} N, 0 below {PRESS_BAND[0]:g} or above {PRESS_BAND[3]:g}).")


def check_c6(ctx):
    q = cap_deg(ctx)
    cap_ent = K.obj_const(ctx, SOAP)["parts"]
    touch = recent(K.touching(ctx, hand_links(), cap_ent, threshold=CAP_TOUCH_N), B.n_frames(0.5, ctx.hz))
    opened = B.first_true(q >= 30.0)
    closed = None if opened is None else B.first_true(q <= 10.0, opened)
    a = opened is not None and bool(touch[opened])
    b = closed is not None and bool(touch[closed])
    return ItemResult(0.5 * a + 0.5 * b, {"opened_by_hand": a, "closed_by_hand": b},
                      f"Flip cap {'opened by a hand' if a else 'not opened by a hand'}, "
                      f"{'closed by a hand' if b else 'not closed by a hand'}.")


def check_x2(ctx):
    cv = coverage(ctx)
    ci, co = float(cv["in"][-1]), float(cv["out"][-1])
    sc_ = 0.5 * B.ramp(-ci, -COVER_FULL, -COVER_ZERO) + 0.5 * B.ramp(-co, -COVER_FULL, -COVER_ZERO)
    return ItemResult(sc_, {"inside": ci, "outside": co},
                      f"Scrubbed {ci:.0%} of the mug's inside and {co:.0%} of its outside patches (full credit >= "
                      f"{COVER_FULL:.0%} each, 0 at {COVER_ZERO:.0%}; 'clean' is not simulated, coverage is the proxy).")


def check_x4(ctx):
    q = float(lever_deg(ctx)[-1])
    ok = q <= OFF_DEG
    return ItemResult(float(ok), {"lever_deg": q}, f"At the end the faucet lever is at {q:.1f} deg: "
                      + ("off." if ok else "the water is still running."))


def check_x5(ctx):
    f = ctx.T - 1
    ok = bool(in_rack(ctx)[f]) and not bool(K.touching(ctx, K.body_links(ctx), MUG)[f])
    return ItemResult(float(ok), {"axis_deg": float(axis_deg(ctx, MUG)[f])},
                      f"At the end the mug is {'upside down on the rack, released' if ok else 'not upside down on the rack'}"
                      f" (axis {axis_deg(ctx, MUG)[f]:.0f} deg from up).")


def check_x6(ctx):
    q = float(cap_deg(ctx)[-1])
    ok = q <= 5.0
    return ItemResult(float(ok), {"cap_deg": q}, f"At the end the soap cap is at {q:.0f} deg: "
                      + ("closed." if ok else "open."))


def wand_in_caddy(ctx) -> np.ndarray:
    """v14: per frame, the wand's tip down in the caddy cup (caddy frame: |x|, |y| <= SEAT_XY, -10 mm <= z <= SEAT_Z)."""
    def build():
        p, _ = K.obj_pose(ctx, SP)
        cd = K.obj_const(ctx, CADDY)
        loc = (p - np.asarray(cd["origin"], float)) @ S.qmat(np.asarray(cd["quat"], float))
        return ((np.abs(loc[:, 0]) <= SEAT_XY) & (np.abs(loc[:, 1]) <= SEAT_XY) & (loc[:, 2] <= SEAT_Z)
                & (loc[:, 2] >= -0.010))
    return ctx.memo("A4.wandcaddy", build)


def check_x8(ctx):
    f = ctx.T - 1
    inside = bool(wand_in_caddy(ctx)[f])
    free = not bool(hand_touch(ctx, TOOL)[f])
    still = bool(K.still(ctx, SP, STILL_V, hold_s=STILL_S)[max(0, f - B.n_frames(STILL_S, ctx.hz) - 1)])   # still over the last STILL_S (forward-looking mask)
    p, _ = K.obj_pose(ctx, SP)
    ok = inside and free and still
    return ItemResult(float(ok), {"in_caddy": inside, "released": free, "still": still, "tip": [round(float(x), 3) for x in p[f]]},
                      "At the end the sponge wand " + ("stands in its caddy, released." if ok else
                      ("is not down in its caddy cup" if not inside else "is still held or moving") + f" (tip at {np.round(p[f], 3).tolist()})."))


def gate_cap_opened(ctx):
    return bool((cap_deg(ctx) >= CAP_OPEN_DEG).any()), "the soap cap was never opened"


def check_m4(ctx):
    return K.check_plausibility([MUG, SP, SOAP, FAUCET, RACK, "faucet_spout"], reach=("R", ("onset", "E2"), "E2"))(ctx)


ALLOWED = {**K.ALLOWED_SEATED, "hands": [MUG, SP, SOAP, f"{SOAP}_part", FAUCET, "faucet_lever", "faucet_mount",
                                          RACK, SINK, "faucet_spout", WATER, HEAD]}   # v2: hands under the stream touch it; v10: the wand's foam head (v7 re-pointed the tool but not this list)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
                        ("E6", "<", "E7"), ("E6", "<", "E8"), ("E7", "<", "E9"), ("E8", "<", "E9")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E2"), "E9", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5, check_m4, multiplier="progress"),
    Item("M5", "motion", "R wrist", "The right hand \"reaches to the faucet\"", 2, K.check_path_ratio("R", "E2")),
    Item("M6", "motion", "Hands", "The mug is scrubbed \"with short back-and-forth strokes\"", 3, check_m6,
         gate=gate_scrub, gate_label="scrubbing"),
    Item("M7", "motion", "Hands", "Both hands \"return to the lap\"", 3,
         K.check_event("E9", "Both hands home at {t}.", "The hands never got home after the mug was racked (E9)."),
         gate=K.gate_event("E8", "mug racked"), gate_label="E8"),
    Item("M8", "motion", "Faucet", "The faucet lever is worked smoothly (not slammed)", 2, check_m8,
         gate=K.gate_event("E2", "faucet on"), gate_label="E2"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "One hand holds the mug while the other scrubs with the sponge", 6, check_c1),
    Item("C2", "contact", "Hands", "The sponge is held in a grasp while scrubbing", 5, check_c2),
    Item("C3", "contact", "All links", "Only the hands touch the things on the sink, and nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "R hand", "The right hand lifts and pushes down the faucet lever", 4, check_c4),
    Item("C5", "contact", "Hands", "The sponge is pressed on the mug with a person-like force", 4, check_c5),
    Item("C6", "contact", "Hands", "The flip cap is opened and closed by a hand", 5, check_c6),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Faucet", "The water is run (the lever lifted)", 4,
         K.check_event("E2", "Faucet turned on at {t}.", "The faucet was never turned on by a hand (E2).")),
    Item("X2", "manipulation", "Mug", "The mug is scrubbed inside and out (coverage proxy)", 10, check_x2),   # v14: 12 -> 10 (X8 takes 2)
    Item("X3", "manipulation", "Mug", "The mug is rinsed (planned stream) and emptied", 6,
         K.check_event("E6", "Rinsed under the stream and emptied at {t}.", "The mug was never rinsed and emptied (E6).")),
    Item("X4", "manipulation", "Faucet", "End state: the faucet is off", 6, check_x4,
         gate=K.gate_event("E2", "faucet on"), gate_label="E2"),
    Item("X5", "manipulation", "Mug", "End state: the mug (rinsed) upside down in the dish rack", 10, check_x5,
         gate=K.gate_event("E6", "mug rinsed"), gate_label="E6"),   # v12: the ADL success line is "Mug rinsed and upside down in the dish rack": X5 gated on E6 as E8 already is
    Item("X6", "manipulation", "Soap", "End state: the soap cap is closed", 4, check_x6,
         gate=gate_cap_opened, gate_label="cap opened"),
    Item("X7", "manipulation", "Soap", "Soap is squeezed onto the sponge", 3,
         K.check_event("E4", "Soap squeezed onto the sponge at {t}.", "Soap was never squeezed onto the sponge (E4).")),
    Item("X8", "manipulation", "Sponge", "End state: the sponge wand stands back in its caddy", 2, check_x8,
         gate=K.gate_event("E3", "sponge taken and wetted"), gate_label="E3"),   # v14 (a wand dropped into the basin passed every item)
]


def build_rubric() -> Rubric:
    return Rubric(task="wash_mug", title="Hand-wash a mug", items=list(ITEMS), events=list(EVENTS))
