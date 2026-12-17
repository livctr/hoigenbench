"""scoop_litter rubric (ADL-091; task v2 = v2 changes 2-6, 2026-11-22): source/rubric.md
implemented on simulation logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The litter is the e6_litter_bed's loose grains (log `particles`, entity
"litter"); the waste bag is the k9_rack_bag lip bag lining the bag-holder rack (extra/waste_bag_verts, k8_lip_bag mesh,
regions rim / back / front / lip; v2 changes 1 / 4); the bag clip is the chip_bag_clip spring clip with lipped jaws
(extra/clip_q). Inside the bag = the clump centre's generalized winding number about the bag surface + mouth cap
(v2 change 3); the bag is "tied" = its gathered neck clipped closed (v2 changes 2 / 6); C2 = the bag open while the clumps
are tipped in (v2 change 5). Judgment calls are marked # CHOICE (source/rubric.md section 6). Chain policy: the end states
X3-X6 are the ADL's success criteria; manner items never gate an event.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.sim.objects.k8_bag import lip_bag_points
from hoigenbench.taskkit import rubric as K

BOX, SCOOP, MAT, BAG = "litter_box", "scoop", "scoop_mat", "waste_bag"
CLIP, CLIP_PART, RACK = "clip", "clip_part", "bag_rack"
CLUMPS = ("clump1", "clump2", "clump3")

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
FLAP_DEG = 45.0               # chosen: the flap lifted >= 45 deg (either way)
TOUCH_S = 0.5                 # chosen: a hand on the part within 0.5 s of its change
BOWL_BOX = ((-0.052, -0.048, -0.004), (0.052, 0.048, 0.035))   # derived: the scoop's bowl (its catalog parts, scoop frame)
LIFT_M = 0.03                 # chosen: the scoop >= 3 cm above the box floor's litter layer when a clump is "scooped"
DRAIN_FRAC, DRAIN_S = 0.8, 2.0          # chosen: a sift = >= 80 % of the grains in the bowl leave within 2 s
SHAKE_FULL, SHAKE_ZERO = 3, 0           # chosen: >= 3 shakes (reversals >= 1 cm of the scoop) while sifting
TIE_HOLD_S = 1.0              # chosen: tied (clipped closed) for 1 s with no hand on the bag or the clip (v2 change 2)
N_IN = 4                      # chosen (chip_bag_clip's clamp rule): >= 4 film vertices between the jaws
F_GRIP = 1.0                  # derived (chip_bag_clip's clamp rule): jaw-film normal force of a clamp that holds the empty bag twice over
Q_PASS = 0.23                 # derived (chip_bag_clip): jaws "held open" at >= 0.23 rad (8 mm gap 35 mm from the pivot); above
                              # the lipped clip's closed stop 3.925 deg = 0.069 rad (v2 change 6)
JAW_TOL_M = 0.002             # chosen (chip_bag_clip's clamp rule): 2 mm round the jaw faces
PANEL_MIN = 1                 # chosen (v2 change 6): >= 1 front-panel and >= 1 back-panel vertex between the jaws; the seams'
                              # shared vertices count for neither panel
FILM_TOUCH_N = K.OBJ_TOUCH_N  # derived (chip_bag_clip): a hand on the 4 g film reads 0.01-0.07 N
CLUMP_OFF = 0.012             # derived: the clump's ellipsoid centre 12 mm above its body origin (task.yaml)
WN_IN = 0.5                   # derived (v2 change 3): inside the closed bag surface = |winding number| > 0.5
OPEN_FRAC, OPEN_MIN = 0.5, 20.0         # chosen / derived (v2 change 5): open = drop-column area >= max(50 % of the start's,
                                        # 20 cm2 ~ two cross-sections of a clump)
OPEN_DEPTHS = (0.03, 0.06)    # chosen (v2 change 5): columns inside the bag 3 and 6 cm under the front rim's median height
                              # (the rack pocket is ~8 cm deep: 8 / 13 cm lie at or under the rack base, start area 0)
OPEN_STEP = 0.01              # chosen (v2 change 5): 1 cm grid columns
C2_SHARE = 0.7                # chosen: the bag open on >= 70 % of the tip-in frames (0 at 30 %)
C2_SAMPLE_S = 0.1             # chosen (v2 change 5): the open test sampled every 0.1 s inside the tip-in mask
SPILL_FULL, SPILL_ZERO = 0.05, 0.20     # chosen: share of the litter outside the box at the end
CRUSH_FULL, CRUSH_ZERO = 10.0, 25.0     # chosen: peak scoop-clump force (clumps break; drop tests 0.3-1.2 m, US 9,185,878 V)
BOX_MOVE_FULL, BOX_MOVE_ZERO = 0.02, 0.06   # chosen (the box is static in this scene: kept for real-box variants)
HANDLE_FRAC = 0.9             # chosen
TIME_FULL, TIME_ZERO = 60.0, 120.0      # estimate (no timed study found; 3 clumps x ~10 s + bag ~15 s) / chosen
HOLD_S = 0.2                  # chosen (kit)
OBJ_TOUCH_N = K.OBJ_TOUCH_N   # chosen (kit)


# ---- helpers -------------------------------------------------------------------------------------------------------
def hands(sides=("R", "L")):
    return [l for s in sides for l in K.hand(s).links]


def recent(mask, n):
    c = np.concatenate([[0], np.cumsum(mask.astype(int))])
    i = np.arange(len(mask))
    return (c[i + 1] - c[np.maximum(0, i + 1 - n)]) > 0


def tray(ctx):
    lo, hi = (np.asarray(v, float) for v in K.obj_const(ctx, BOX)["regions"]["tray"]["box_world"])
    return lo, hi


def to_scoop(ctx, P):
    p, q = K.obj_pose(ctx, SCOOP)
    if P.ndim == 2:
        return K.S.qinvrot(q, P - p)
    n = P.shape[1]
    return K.S.qinvrot(np.repeat(q[:, None], n, 1).reshape(-1, 4), (P - p[:, None]).reshape(-1, 3)).reshape(P.shape)


def in_bowl(L):
    lo, hi = (np.asarray(v) for v in BOWL_BOX)
    return np.all((L >= lo) & (L <= hi), axis=-1)


def clump_pos(ctx, c):
    return K.obj_pose(ctx, c)[0]


def clump_in_scoop(ctx, c) -> np.ndarray:
    return ctx.memo(("A4.cs", c), lambda: in_bowl(to_scoop(ctx, clump_pos(ctx, c) + [0, 0, 0.0])))


def in_box(ctx, c) -> np.ndarray:
    lo, hi = tray(ctx)
    p = clump_pos(ctx, c)
    return np.all((p >= lo - [0, 0, 0.02]) & (p <= hi + [0, 0, 0.20]), axis=-1)


def litter(ctx):
    def build():
        a = ctx.log.arrays.get("particles")
        if a is None or np.size(a) == 0:
            raise KeyError("log has no particles (the planned litter)")
        return np.asarray(a, np.float64).reshape(ctx.T, -1, 3)
    return ctx.memo("A4.lit", build)


def grains_in_scoop(ctx) -> np.ndarray:
    return ctx.memo("A4.gis", lambda: in_bowl(to_scoop(ctx, litter(ctx))).sum(axis=1))


def bag(ctx):
    def build():
        a = ctx.log.arrays.get(f"extra/{BAG}_verts")
        if a is None:
            raise KeyError("log has no extra/waste_bag_verts (the bag's vertices)")
        return np.asarray(a, np.float64).reshape(ctx.T, -1, 3)
    return ctx.memo("A4.bag", build)


def bag_mesh(ctx) -> dict:
    """v2 change 3 (inbag_wn.BagWN, task-local): the closed bag surface = both panels below the front rim's row jf (the
    lip left out), every triangle oriented outward, closed by a fan cap over the mouth loop (front rim + back row jf)."""
    def build():
        c = K.obj_const(ctx, BAG)
        (nx, ny) = (int(v) for v in c["count"])
        pts, tris, reg, n_lip = lip_bag_points({"size": c["size"], "count": c["count"], "lip": float(c["lip"])})
        tris = np.asarray(tris, int)
        jf = ny - 1 - n_lip
        nb = 2 * (nx - 1) * (ny - 1)
        isb = np.arange(len(tris)) < nb
        keep = ~isb | (pts[tris].max(axis=1)[:, 1] <= pts[jf, 1] + 1e-6)
        nrest = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
        out = np.where(isb, -np.sign(nrest[:, 2]), np.sign(nrest[:, 2]))
        T, o = tris[keep].copy(), out[keep]
        T[o < 0] = T[o < 0][:, [0, 2, 1]]
        loop = list(reg["rim_front"]) + [i * ny + jf for i in range(nx)][::-1]
        E = {(int(a), int(b)) for t in T for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
        fw = sum((loop[k], loop[(k + 1) % len(loop)]) in E for k in range(len(loop)))
        bw = sum((loop[(k + 1) % len(loop)], loop[k]) in E for k in range(len(loop)))
        front, back = set(reg["front"]), set(reg["back"])
        return dict(T=T, loop=np.array(loop), cap=1.0 if fw >= bw else -1.0, nx=nx, rest=np.asarray(pts, float),
                    front_only=np.array(sorted(front - back)), back_only=np.array(sorted(back - front)))
    return ctx.memo("SL7.mesh", build)


def _solid(P, A, B, C):
    """Signed solid angles (Van Oosterom & Strackee 1983) of triangles (A, B, C) seen from P (broadcast, last axis xyz)."""
    a, b, c = A - P, B - P, C - P
    la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
    num = np.einsum("...k,...k->...", a, np.cross(b, c))
    den = la * lb * lc + np.einsum("...k,...k->...", a, b) * lc + np.einsum("...k,...k->...", a, c) * lb + \
        np.einsum("...k,...k->...", b, c) * la
    return 2 * np.arctan2(num, den)


def winding(M: dict, V: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Winding numbers of points P (n, 3) about one frame's closed bag surface (vertices V)."""
    T = M["T"]
    om = _solid(P[:, None], V[T[:, 0]][None], V[T[:, 1]][None], V[T[:, 2]][None]).sum(axis=1)
    L = V[M["loop"]]
    c = L.mean(axis=0)
    A, Bv = (np.roll(L, -1, axis=0), L) if M["cap"] > 0 else (L, np.roll(L, -1, axis=0))
    om += _solid(P[:, None], c[None, None], A[None], Bv[None]).sum(axis=1)
    return om / (4 * np.pi)


def clump_centres(ctx) -> np.ndarray:
    """(T, 3 clumps, 3) the clumps' ellipsoid centres."""
    def build():
        out = []
        for c in CLUMPS:
            p, q = K.obj_pose(ctx, c)
            out.append(p + K.S.qrot(q, np.broadcast_to([0.0, 0.0, CLUMP_OFF], p.shape)))
        return np.stack(out, axis=1)
    return ctx.memo("SL7.cc", build)


def clump_wn(ctx) -> np.ndarray:
    """(T, 3) the clumps' winding numbers about the bag (v2 change 3)."""
    def build():
        M, V, P = bag_mesh(ctx), bag(ctx), clump_centres(ctx)
        return np.stack([winding(M, V[f], P[f]) for f in range(ctx.T)])
    return ctx.memo("SL7.wn", build)


def in_bag(ctx, c) -> np.ndarray:
    """v2 change 3 (replaces CHOICE 3's bounding box): inside the bag = the clump centre's generalized winding number
    about the closed bag surface (both panels below the front rim, mouth capped) is > 0.5 in magnitude. A clump lying ON
    the film (a collapsed bag, the folded rim outside, the rack base beside it) reads ~0."""
    def build():
        w = clump_wn(ctx)[:, CLUMPS.index(c)]
        # CHOICE SL-Q1 (AUTHORING 14 hole 22): a clump still in the scoop's bowl is never in the bag
        return (np.abs(w) > WN_IN) & ~clump_in_scoop(ctx, c)
    return ctx.memo(("A4.inbag", c), build)


def open_area(ctx, f: int) -> float:
    """v2 change 5: the bag's vertical drop-column area (cm2) at frame f: 1 cm grid columns over the bag vertices' xy bounding
    box whose vertical line is inside the bag surface (|w| > 0.5) at every depth of OPEN_DEPTHS under the front rim's
    median height (inbag_wn.drop_target)."""
    def build():
        M, V = bag_mesh(ctx), bag(ctx)[f]
        zF = float(np.median(V[M["loop"][:M["nx"]], 2]))
        lo, hi = V.min(axis=0), V.max(axis=0)
        xs = np.arange(lo[0], hi[0] + 1e-9, OPEN_STEP)
        ys = np.arange(lo[1], hi[1] + 1e-9, OPEN_STEP)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        ok = np.ones(X.size, bool)
        for dz in OPEN_DEPTHS:
            P = np.c_[X.ravel(), Y.ravel(), np.full(X.size, zF - dz)]
            ok &= np.abs(winding(M, V, P)) > WN_IN
        return float(ok.sum() * OPEN_STEP * OPEN_STEP * 1e4)
    return ctx.memo(("SL7.open", int(f)), build)


def by_scoop(ctx, c) -> np.ndarray:
    """CHOICE SL-1 (AUTHORING 14 hole 23): (T,) True from the first frame clump c sat in the bowl of the held scoop
    lifted >= 3 cm above the litter (the `scooped` rule of E4, per clump) onward. A clump moved by the fingers alone
    never gets it, so it counts neither as removed (X3) nor as bagged (E6, X4)."""
    def build():
        lo, _ = tray(ctx)
        p = K.obj_pose(ctx, SCOOP)[0]
        up = p[:, 2] >= lo[2] + 0.015 + LIFT_M
        return np.maximum.accumulate(clump_in_scoop(ctx, c) & up & scoop_held(ctx))
    return ctx.memo(("Q12.bs", c), build)


# ---- the closure: the bag clip on the gathered neck (v2 changes 2 / 6) ---------------------------------------------
def clip_q(ctx) -> np.ndarray:
    return K.joint_q(ctx, CLIP)


def between_jaws(ctx) -> np.ndarray:
    """(T, n vertices) a bag vertex lies between the clip's jaws (chip_bag_clip's clamp test: clip frame, jaw x range,
    |y| <= half width, z between the lower jaw's top and the upper jaw's underside at that x, +- JAW_TOL_M)."""
    def build():
        jaw = K.obj_const(ctx, CLIP)["jaw"]
        x0, x1 = jaw["x"]
        hw, zl, hz = float(jaw["half_width"]), float(jaw["z_lower_top"]), float(jaw["hinge"][2])
        p, q = K.obj_pose(ctx, CLIP)
        L = np.einsum("tnk,tkj->tnj", bag(ctx) - p[:, None], K.S.qmat(q))      # the clip frame
        qa = np.maximum(clip_q(ctx), 0.0)[:, None]
        zu = hz + L[..., 0] * np.sin(qa) - (hz - zl) * np.cos(qa)
        return (L[..., 0] >= x0) & (L[..., 0] <= x1) & (np.abs(L[..., 1]) <= hw) & \
            (L[..., 2] >= zl - JAW_TOL_M) & (L[..., 2] <= zu + JAW_TOL_M)
    return ctx.memo("SL7.bj", build)


def jaw_film_force(ctx) -> np.ndarray:
    """(T,) summed normal force (N) between the clip (base + moving part) and the bag's film (chip_bag_clip's clamp rule)."""
    return ctx.memo("SL7.jawF", lambda: K.force(ctx, [CLIP, CLIP_PART], BAG))


def clamped(ctx) -> np.ndarray:
    """v2 changes 2 / 6: chip_bag_clip's clamp (>= N_IN film vertices between the jaws, jaw-film >= F_GRIP, jaws not held
    open) with BOTH panels in the jaw (>= PANEL_MIN front-only and back-only vertices: the mouth pinched shut there, not
    one wall clipped)."""
    def build():
        bj, M = between_jaws(ctx), bag_mesh(ctx)
        nF, nB = bj[:, M["front_only"]].sum(axis=1), bj[:, M["back_only"]].sum(axis=1)
        return (bj.sum(axis=1) >= N_IN) & (nF >= PANEL_MIN) & (nB >= PANEL_MIN) & \
            (jaw_film_force(ctx) >= F_GRIP) & (clip_q(ctx) < Q_PASS)
    return ctx.memo("SL7.clamped", build)


def clumps_below_jaw(ctx) -> np.ndarray:
    """(T,) every clump on the bag-bottom side of the jaw line: the clump's nearest bag vertex has a rest-shape y (along
    the bag from its bottom seam) below the lowest rest y of the vertices between the jaws (v2 change 2)."""
    def build():
        bj, V, P = between_jaws(ctx), bag(ctx), clump_centres(ctx)
        ry = bag_mesh(ctx)["rest"][:, 1]
        jl = np.where(bj.any(axis=1), np.where(bj, ry[None], np.inf).min(axis=1), -np.inf)
        ok = np.ones(ctx.T, bool)
        for k in range(len(CLUMPS)):
            near = np.linalg.norm(V - P[:, k][:, None], axis=-1).argmin(axis=1)
            ok &= ry[near] < jl
        return ok
    return ctx.memo("SL7.below", build)


def hands_off(ctx) -> np.ndarray:
    """No body link on the clip or the bag (> 0.5 N) and no hand link on the film at all (> FILM_TOUCH_N, as chip_bag_clip)."""
    on = K.touching(ctx, K.body_links(ctx), [CLIP, CLIP_PART, BAG])
    return ~(on | K.touching(ctx, hands(), BAG, threshold=FILM_TOUCH_N))


def flap_deg(ctx):
    return ctx.memo("A4.flap", lambda: np.degrees(K.joint_q(ctx, BOX)))


def scoop_held(ctx):
    return K.grasped_by(ctx, "R", SCOOP, min_fingers=1).holds | K.grasped_by(ctx, "L", SCOOP, min_fingers=1).holds


def on_mat(ctx):
    lo, hi = (np.asarray(v, float) for v in K.obj_const(ctx, MAT)["regions"]["place"]["box_world"])
    p = K.obj_pose(ctx, SCOOP)[0]
    return np.all((p >= lo) & (p <= hi), axis=-1) & ~K.touching(ctx, hands(), SCOOP)


# ---- events --------------------------------------------------------------------------------------------------------
def e2(ctx):
    touch = recent(K.touching(ctx, hands(), [f"{BOX}_part"]), B.n_frames(TOUCH_S, ctx.hz))
    s0, _ = B.runs(np.abs(flap_deg(ctx)) >= FLAP_DEG)
    for s in s0:
        if touch[s]:
            return int(s)
    return None


def e3_mask(ctx):
    return scoop_held(ctx) & ~on_mat(ctx) & ~K.touching(ctx, SCOOP, MAT, threshold=OBJ_TOUCH_N)


def scooped_any(ctx) -> np.ndarray:
    """A clump in the scoop's bowl, the scoop held, and the scoop lifted >= 3 cm above the box floor."""
    lo, _ = tray(ctx)
    p = K.obj_pose(ctx, SCOOP)[0]
    up = p[:, 2] >= lo[2] + 0.015 + LIFT_M
    m = np.zeros(ctx.T, bool)
    for c in CLUMPS:
        m |= clump_in_scoop(ctx, c)
    return m & up & scoop_held(ctx)


def e5(ctx):
    """CHOICE 2: sifted = while a clump is in the scoop, the grains in its bowl fall by >= 80 % within 2 s."""
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    g = grains_in_scoop(ctx).astype(float)
    w = B.n_frames(DRAIN_S, ctx.hz)
    held = scooped_any(ctx)
    for f in range(f4, ctx.T):
        if not held[f] or g[f] > 0:
            continue
        lo = max(0, f - w)
        pk = g[lo:f + 1].max()
        if pk >= 3 and (pk - g[f]) / pk >= DRAIN_FRAC:
            return f
    return None


def e6(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    m = np.ones(ctx.T, bool)
    for c in CLUMPS:
        m &= in_bag(ctx, c) & by_scoop(ctx, c)          # CHOICE SL-1: carried there in the scoop
    return B.first_true(m, f4 + 1)


def e7_mask(ctx):
    """v2 changes 2 / 6: the gathered neck clipped closed (clamped, both panels), every clump below the jaw line, no
    hand on the bag or the clip."""
    return clamped(ctx) & clumps_below_jaw(ctx) & hands_off(ctx)


def e9(ctx):
    a, b = ctx.event("E7"), ctx.event("E8")
    if a is None or b is None:
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), max(a, b) + 1)


EVENTS = [
    Event("E1", "A hand up", K.ev(lambda c: (K.link_pose(c, K.hand("R").palm)[0][:, 2] > K.table_top(c)) |
                                       (K.link_pose(c, K.hand("L").palm)[0][:, 2] > K.table_top(c))),
          "a wrist above the table top"),
    Event("E2", "Flap lifted", e2, "the flap reaches >= 45 deg with a hand on it within 0.5 s"),
    Event("E3", "Scoop taken", K.ev(e3_mask, after="E1"), "the scoop held by a hand, off its mat"),
    Event("E4", "Clump scooped", K.ev(scooped_any, after="E3"),
          "after E3: a clump in the scoop's bowl, the scoop held and lifted >= 3 cm over the floor"),
    Event("E5", "Litter sifted out", e5, "after E4: a clump in the held scoop and >= 80 % of its grains drained in 2 s"),
    Event("E6", "Clumps in the bag", e6, "after E4: all three clumps inside the bag"),
    Event("E7", "Bag tied", K.ev(e7_mask, after="E6", hold_s=TIE_HOLD_S),
          "after E6: the bag's gathered neck clipped closed (>= 4 film vertices of both panels between the jaws, >= 1 N, "
          "jaws closed), every clump below the jaw line, no hand on the bag or the clip, 1 s"),
    Event("E8", "Scoop back on its mat", K.ev(on_mat, after="E4", hold_s=HOLD_S), "after E4: on its mat, released"),
    Event("E9", "Hands home", e9, "after E7 and E8: both wrists home"),
]


# ---- checks --------------------------------------------------------------------------------------------------------
def check_m6(ctx):
    held = scooped_any(ctx)
    lo, hi = tray(ctx)
    pall = K.obj_pose(ctx, SCOOP)[0]
    inside = np.all((pall[:, :2] >= lo[:2]) & (pall[:, :2] <= hi[:2]), axis=-1)   # shaking happens over the litter
    fr = np.flatnonzero(held & inside)
    if fr.size < 3:
        return ItemResult(0.0, {}, "No clump was ever lifted in the scoop over the litter.")
    p = pall[fr]
    best = 0
    for x in p[:, :1].T:                              # side-to-side (along the box's width; in / out moves are along y, z)
        n, ext, d = 0, x[0], 0
        for v in x[1:]:
            if d >= 0 and v > ext:
                ext, d = v, 1
            elif d <= 0 and v < ext:
                ext, d = v, -1
            if d == 1 and ext - v >= 0.01:
                n, ext, d = n + 1, v, -1
            elif d == -1 and v - ext >= 0.01:
                n, ext, d = n + 1, v, 1
        best = max(best, n)
    return ItemResult(B.ramp(-best, -SHAKE_FULL, -SHAKE_ZERO), {"shakes": best},
                      f"{best} gentle side-to-side shake(s) of >= 1 cm with a clump in the scoop over the litter (full credit >= "
                      f"{SHAKE_FULL}).")


def check_c1(ctx):
    held = scoop_held(ctx)
    if not held.any():
        return ItemResult(0.0, {}, "The scoop was never held.")
    ps, qs = K.obj_pose(ctx, SCOOP)
    ct = ctx.ct
    idx = ct.records(hands(), [SCOOP])
    idx = idx[ct.force_[idx] > 0.5]
    if idx.size == 0:
        return ItemResult(0.0, {}, "No hand contact on the scoop.")
    f = ct.frame[idx]
    loc = K.S.qinvrot(qs[f], ct.point_[idx] - ps[f])
    share = float((loc[:, 0] >= 0.05).mean())
    return ItemResult(B.ramp(-share, -HANDLE_FRAC, -0.5), {"handle_share": share},
                      f"{share:.0%} of the hand's contacts on the scoop are on its handle (full credit >= 90 %).")


def check_c2(ctx):
    """v2 change 5: the bag OPEN (drop-column area >= max(OPEN_FRAC x the start's, OPEN_MIN)) on the tip-in frames
    (a clump in the scoop that is in the bag within the next 1 s); who holds it open is not scored (the rack, v2 change 4)."""
    fr = np.zeros(ctx.T, bool)
    for c in CLUMPS:
        s = clump_in_scoop(ctx, c)
        b = in_bag(ctx, c)
        soon = recent(b[::-1], B.n_frames(1.0, ctx.hz))[::-1]       # in the bag within the next 1 s
        fr |= s & soon                                                # in the scoop, about to be tipped in
    if not fr.any():
        return ItemResult(0.0, {}, "No clump was dropped into the bag from the scoop.")
    a0 = open_area(ctx, 0)
    thr = max(OPEN_FRAC * a0, OPEN_MIN)
    idx = np.flatnonzero(fr)[::max(1, B.n_frames(C2_SAMPLE_S, ctx.hz))]
    f = float(np.mean([open_area(ctx, int(i)) >= thr for i in idx]))
    return ItemResult(B.ramp(-f, -C2_SHARE, -0.3), {"open_frac": f, "area0_cm2": a0, "thr_cm2": thr},
                      f"The bag was open on {f:.0%} of the tip-in frames (drop area >= {thr:.0f} cm2; full credit >= 70 %).")


def check_c4(ctx):
    f = ctx.event("E2")
    return ItemResult(float(f is not None), {}, "The flap was lifted by a hand." if f is not None else
                      "The flap was never lifted by a hand.")


def check_c5(ctx):
    F = np.zeros(ctx.T)
    for c in CLUMPS:
        F = np.maximum(F, K.force(ctx, SCOOP, c))
    pk = float(F.max())
    return ItemResult(B.ramp(pk, CRUSH_FULL, CRUSH_ZERO), {"peak_N": pk},
                      f"Peak scoop-on-clump force {pk:.1f} N (full credit <= {CRUSH_FULL:g} N, 0 at {CRUSH_ZERO:g} N: "
                      f"clumps break).")


def check_c6(ctx):
    P = litter(ctx)[-1]
    lo, hi = tray(ctx)
    out = ~np.all((P >= lo - 0.01) & (P <= hi + [0.01, 0.01, 0.25]), axis=-1)
    fr = float(out.mean())
    return ItemResult(B.ramp(fr, SPILL_FULL, SPILL_ZERO), {"spilled_frac": fr},
                      f"{fr:.0%} of the litter ends outside the box (full credit <= 5 %, 0 at 20 %).")


def check_x3(ctx):
    f = ctx.T - 1
    left = [c for c in CLUMPS if in_box(ctx, c)[f] or not by_scoop(ctx, c)[f]]     # CHOICE SL-1: removed by the scoop
    sc_ = 1.0 - len(left) / len(CLUMPS)
    return ItemResult(sc_, {"left_in_box": left}, f"At the end {len(CLUMPS) - len(left)} of {len(CLUMPS)} clumps are out "
                      f"of the box" + (f" ({', '.join(left)} still in it)." if left else "."))


def check_x4(ctx):
    f = ctx.T - 1
    if ctx.event("E4") is None:
        return ItemResult(0.0, {}, "No clump was ever scooped (E4).")
    n = sum(bool(in_bag(ctx, c)[f] and by_scoop(ctx, c)[f]) for c in CLUMPS)       # CHOICE SL-1: bagged by the scoop
    return ItemResult(n / len(CLUMPS), {"in_bag": n}, f"At the end {n} of {len(CLUMPS)} clumps are in the bag.")


def check_x5(ctx):
    ok = bool(e7_mask(ctx)[-1]) and ctx.event("E6") is not None
    return ItemResult(float(ok), {}, "At the end the bag's neck is clipped closed (both panels, no hand)." if ok else
                      "At the end the bag is not clipped closed (or holds no clumps).")


def check_x6(ctx):
    ok = bool(on_mat(ctx)[-1])
    return ItemResult(float(ok), {}, "At the end the scoop is back on its mat." if ok else
                      "At the end the scoop is not back on its mat.")


ALLOWED = {**K.ALLOWED_SEATED, "hands": [BOX, f"{BOX}_part", SCOOP, MAT, BAG, CLIP, CLIP_PART, RACK, "litter", *CLUMPS,
                                         "table:top"]}


def check_m4(ctx):
    return K.check_plausibility([SCOOP, *CLUMPS], reach=("R", ("onset", "E3"), "E3"))(ctx)


def check_m8(ctx):
    held = scoop_held(ctx)
    p = K.obj_pose(ctx, SCOOP)[0]
    sl = np.flatnonzero(held)
    if sl.size < 2:
        return ItemResult(0.0, {}, "The scoop was never used.")
    v = float((np.linalg.norm(np.diff(p[sl], axis=0), axis=-1) * ctx.hz).max())
    return ItemResult(B.ramp(v, 1.0, 2.5), {"peak_m_s": v},
                      f"Peak scoop speed while held {v:.2f} m/s (full credit <= 1.0, 0 at 2.5: no flinging).")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E3"), ("E2", "<", "E4"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E4", "<", "E6"),
                        ("E6", "<", "E7"), ("E4", "<", "E8"), ("E7", "<", "E9"), ("E8", "<", "E9")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E3"), "E9", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5, check_m4, multiplier="progress"),
    Item("M5", "motion", "R wrist", "The right hand reaches to the scoop", 2, K.check_path_ratio("R", "E3")),
    Item("M6", "motion", "Scoop", "The scoop is \"shaken gently\" to sift", 3, check_m6,
         gate=K.gate_event("E4", "clump scooped"), gate_label="E4"),
    Item("M7", "motion", "Hands", "Both hands \"return to the lap\"", 3,
         K.check_event("E9", "Both hands home at {t}.", "The hands never got home (E9)."),
         gate=K.gate_event("E8", "scoop put back"), gate_label="E8"),
    Item("M8", "motion", "Scoop", "The scoop is moved without flinging", 2, check_m8,
         gate=K.gate_event("E3", "scoop taken"), gate_label="E3"),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "The scoop is held by its handle", 6, check_c1),
    Item("C2", "contact", "Bag", "The bag is open while the clumps are tipped in", 5, check_c2),
    Item("C3", "contact", "All links", "Only the hands touch the things on the table, nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "L hand", "The flap is lifted by a hand", 4, check_c4),
    Item("C5", "contact", "Scoop", "The clumps are not crushed", 4, check_c5,
         gate=K.gate_event("E4", "clump scooped"), gate_label="E4"),
    Item("C6", "contact", "Litter", "Little litter is spilled", 5, check_c6,
         gate=K.gate_event("E4", "clump scooped"), gate_label="E4"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Box", "The flap is lifted", 3,
         K.check_event("E2", "Flap lifted at {t}.", "The flap was never lifted by a hand (E2).")),
    Item("X2", "manipulation", "Scoop", "The scoop is taken up", 3,
         K.check_event("E3", "Scoop taken at {t}.", "The scoop was never taken (E3).")),
    Item("X3", "manipulation", "Box", "End state: the clumps are removed from the box", 10, check_x3,
         gate=K.gate_event("E4", "clump scooped"), gate_label="E4"),
    Item("X4", "manipulation", "Bag", "End state: the clumps are in the bag", 10, check_x4),
    Item("X5", "manipulation", "Bag", "End state: the bag is closed (gathered neck clipped shut)", 8, check_x5),
    Item("X6", "manipulation", "Scoop", "End state: the scoop is back in its place", 6, check_x6,
         gate=K.gate_event("E3", "scoop taken"), gate_label="E3"),
    Item("X7", "manipulation", "Scoop", "The litter is sifted out of the scoop", 5,
         K.check_event("E5", "Sifted at {t}.", "No sift: the loose litter never drained from a scooped clump (E5).")),
]


def build_rubric() -> Rubric:
    return Rubric(task="scoop_litter", title="Scoop the litter box", items=list(ITEMS), events=list(EVENTS))
