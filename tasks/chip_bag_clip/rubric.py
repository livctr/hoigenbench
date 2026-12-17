"""chip_bag_clip rubric (ADL-077, PENDING_PHYSICS): source/rubric.md implemented on simulation logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The bag is a planned 2D flex (a4_bag envelope, MuJoCo 4.0.1): its state
is read from its logged vertices (extra/chip_bag_verts, (T, V, 3) world), its region index sets (constants regions:
bottom, rim, top_band, ...) and its grid (count nx x ny: back panel k = i * ny + j; the front panel shares the side and
bottom seams). The clip is a4_hinged (built on 3.14): base frame `clip`, moving part `clip_part`, jaw angle
extra/clip_q (rad, 0 = closed). Every outcome is re-checked against the contacts (a hand did it) and the geometry (the
roll's vertices between the jaws). Judgment calls are listed in source/rubric.md section 6.
Chain policy: X2 (rolled twice) and X4 (clamped over the roll) are the success criterion, X5 / X6 ("holding firmly")
mean something only after X4; manner items (both hands, lever pinch, force, time, smoothness) score whenever their
action happened. Physics gap (text.md adaptation 1): no air, no bending stiffness, no crease memory.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
BAG, CLIP, CLIP_PART = "chip_bag", "clip", "clip_part"

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
PRESS_N = 2.0                 # chosen: a squeeze = >= 2 N summed hand-bag normal force; v4: read as the
                              # hand's force on the film PLUS on the table under the film (press_force), the film touched
LIE_M = 0.01                  # derived (v4): a back-panel cell lies on the table (film between hand and table) when
                              # its 4 corners are within 1 cm of the table top (the 6-layer roll ~6 mm; a lifted end is not)
SWEEP_FRAC = 0.25             # chosen: the pressing hand moves >= 25 % of the bag's length toward the open top
FLAT_SEP_M = 0.005            # chosen: panels flat = mean front-back gap of paired interior vertices <= 5 mm
TURN_DEG = 150.0              # chosen (v5; was 300 = twice): rolled = the top band folded over onto the bag at
                              # least once: net turning >= 150 deg (one half-turn fold = 180, 30 deg
                              # tolerance); a crumple / pleat nets ~0, a flap draped over the table edge 90; a flap
                              # tucked under the table top (180) fails RIM_V_M
LAYERS_MIN = 4                # derived (v5; was 6): two panels x 2 passes (the bag + 1 fold) along a probe through the roll
SHORTEN_M = 0.03              # chosen: the bag 3 cm shorter (a fold of >= 1.5 cm, the planned mesh's row spacing),
                              # v5: measured against the FLAT length (constants size[1]), not frame 0: the open
                              # top starts draped over the table edge (already ~6 cm shorter in plan, but turn -90)
RIM_V_M = 0.005               # chosen (v5): the folded-over open top lies no more than 5 mm below the bag's
                              # seam plane (the table top + the vertex radius): over onto the bag, not over the edge
TOUCH_BACK_S = 0.5            # chosen (as open_book): a hand on the top band within 0.5 s of the roll forming
NEAR_M = 0.03                 # chosen: a hand contact "on the top band" = within 3 cm of a top-band vertex
ROLL_HOLD_S = 0.5             # chosen: rolled for >= 0.5 s
RIM_V_MAX_M = 0.02            # chosen (v8): ... and no more than 2 cm above it (lies on the bag / the roll, a
                              # 6-layer roll ~6 mm; a dev run: a gathered wad held up 2-5 cm in the pinch is not rolled down)
ON_TABLE_M = 0.02             # chosen (v8): "rolled" needs the bag on the table: the bottom seam's median vertex
                              # within 2 cm of the table top (a lying bag ~0.5 mm; a seam lifted or dragged off fails)
Q_PASS = 0.23                 # derived: a jaw gap of 8 mm at the roll line 35 mm from the pivot (a 6 mm roll + 2 mm)
F_GRIP = 1.0                  # derived (v2): summed jaw-film normal force of a clamp that holds the empty
                              # bag hanging from the clip twice over: chip_stop_rig pull capacity 0.77 N per 8.4 N
                              # clamp (0.092 N/N, runs s1 / p_cap3) x the film's weight 0.044 N (4.5 g) x 2 = 0.96 N.
                              # Replaces Q_ON_ROLL (1.5 deg, calibrated on a rigid roll): with the jaw stop at the film's
                              # thickness (task v2) the angle cannot tell clamped (0.373 deg) from closed on nothing.
LEVER_TOL_M = 0.005           # chosen: a lever contact = clip-frame x <= the lever's front end + 5 mm
N_IN = 4                      # chosen: >= 4 top-band vertices between the jaws
JAW_TOL_M = 0.002             # chosen: 4 x the planned vertex radius (0.5 mm), plus the rig's ~1 mm jaw-roll penetration
CLAMP_HOLD_S = 0.5            # chosen
FIRM_HOLD_S = 2.0             # chosen: "holding firmly" = rolled + clamped with no hand on bag or clip for >= 2 s
OPEN_BACK_S = 0.3             # chosen: C2 looks at the lever contacts in the 0.3 s up to E4
TIME_FULL, TIME_ZERO = 20.0, 40.0      # estimate (close a chip bag 5-10 s: no
                                       # measurement found; x2 for the seated layout) / chosen 40 s
FORCE_FULL, FORCE_ZERO = 30.0, 60.0    # chosen: peak hand force on the bag (chips crush; a flat-hand squeeze ~5-15 N)
OBJ_TOUCH_N = K.OBJ_TOUCH_N   # chosen (kit default, as drink_water)
FILM_TOUCH_N = K.OBJ_TOUCH_N  # derived (v3): a hand on the 4.5 g film (12.5 mg vertices) carries 0.01-0.07 N
                              # per pad without engulfing vertices (edge-pinch rig e1-e5), so a hand-film touch is read at 0.01 N


# ---- the bag's vertices --------------------------------------------------------------------------------------------
def bc(ctx) -> dict:
    return K.obj_const(ctx, BAG)


def verts(ctx) -> np.ndarray:
    def build():
        a = ctx.log.arrays.get(f"extra/{BAG}_verts")
        if a is None:
            raise KeyError(f"log has no extra/{BAG}_verts (the planned bag's vertices)")
        return np.asarray(a, np.float64).reshape(ctx.T, -1, 3)
    return ctx.memo("A4.cb.verts", build)


def grid(ctx):
    """(back_cols, front_cols): per column i, the vertex indices from the bottom seam (j = 0) to the rim (j = ny - 1),
    as a4_flex.bag_points numbers them (front interior vertices appended in i, j order after the back panel)."""
    def build():
        nx, ny = (int(v) for v in bc(ctx)["count"])
        back = np.array([[i * ny + j for j in range(ny)] for i in range(nx)])
        front = back.copy()
        n = nx * ny
        for i in range(nx):
            for j in range(ny):
                if i not in (0, nx - 1) and j != 0:
                    front[i, j] = n
                    n += 1
        return back, front
    return ctx.memo("A4.cb.grid", build)


def mid_cols(ctx) -> np.ndarray:
    nx = int(bc(ctx)["count"][0])
    return np.arange(nx // 4, nx - nx // 4) if nx >= 4 else np.arange(nx)


def bag_axes(ctx):
    """Per frame: e_x along the bottom seam, e_v the bag's normal (world up made orthogonal to e_x), e_u = e_v x e_x
    (along the bag); and the bottom seam's midpoint."""
    def build():
        V = verts(ctx)
        bot = list(bc(ctx)["regions"]["bottom"])
        ex = V[:, bot[-1]] - V[:, bot[0]]
        ex /= np.maximum(np.linalg.norm(ex, axis=-1, keepdims=True), 1e-9)
        z = np.array([0.0, 0.0, 1.0])
        ev = z - ex * (ex @ z)[:, None]
        ev /= np.maximum(np.linalg.norm(ev, axis=-1, keepdims=True), 1e-9)
        eu = np.cross(ev, ex)
        mid = V[:, bot].mean(axis=1)
        top = V[0, list(bc(ctx)["regions"]["rim"])].mean(axis=0) - mid[0]
        if top @ eu[0] < 0:                                   # e_u points from the bottom toward the open top
            eu = -eu
        return ex, ev, eu, mid
    return ctx.memo("A4.cb.axes", build)


def plane_uv(ctx, idx: np.ndarray):
    """(u, v) of vertices idx (any shape) in the plane normal to the seam: u along the bag, v along its normal."""
    V = verts(ctx)
    ex, ev, eu, mid = bag_axes(ctx)
    P = V[:, idx.ravel()] - mid[:, None]
    u = np.einsum("tvk,tk->tv", P, eu).reshape((ctx.T,) + idx.shape)
    v = np.einsum("tvk,tk->tv", P, ev).reshape((ctx.T,) + idx.shape)
    return u, v


def roll_measures(ctx) -> dict:
    """Per frame: net turning (deg) of the top half of the middle columns (median), layer count (v8: the median over the
    middle columns of each column's max over probes across the top band of front + back crossings), and shortening (m)."""
    def build():
        back, front = grid(ctx)
        cols = mid_cols(ctx)
        ny = back.shape[1]
        j0 = ny // 2
        out = {}
        tb, fb = back[cols], front[cols]                      # (C, ny)
        both = np.concatenate([tb, fb], axis=0)               # (2C, ny)
        u, v = plane_uv(ctx, both)                            # (T, 2C, ny)
        du, dv = np.diff(u[:, :, j0:], axis=-1), np.diff(v[:, :, j0:], axis=-1)
        ang = np.unwrap(np.arctan2(dv, du), axis=-1)
        turn = np.degrees(np.abs(ang[..., -1] - ang[..., 0]))
        out["turn_deg"] = np.median(turn, axis=1)
        # layers: probes across the top band's u range; crossings of each column polyline (whole column)
        ub = u[:, :, j0:]
        lo, hi = ub.min(axis=(1, 2)), ub.max(axis=(1, 2))
        probes = lo[:, None] + (hi - lo)[:, None] * np.linspace(0.05, 0.95, 15)[None]      # (T, P)
        a = u[:, :, :-1, None] - probes[:, None, None, :]
        b = u[:, :, 1:, None] - probes[:, None, None, :]
        cross = ((a * b) < 0).sum(axis=2)                     # (T, 2C, P)
        C = len(cols)
        lay = cross[:, :C] + cross[:, C:]                     # front + back of the same column
        # v8: each column's own probe (max over probes per column), then the median over the middle columns. Was
        # the median over columns at ONE shared probe: a fold whose crease runs skewed across the bag (a dev run: the rim
        # y +0.076..+0.014 over columns 2..6, every column 6 layers through its own fold) counted 2 layers.
        out["layers"] = np.median(lay.max(axis=2), axis=1)
        uall, _ = plane_uv(ctx, np.arange(verts(ctx).shape[1]))
        ext = uall.max(axis=1) - uall.min(axis=1)
        out["shorten_m"] = float(bc(ctx)["size"][1]) - ext    # v5: vs the flat length (was ext[0] - ext)
        # v5: the fold's sense: the open top (rim, front + back) must lie at or above the bag's own plane
        # (folded over onto the top face), not hanging over the table edge (v ~ -0.06) or tucked under the top (~ -0.03)
        _, vr = plane_uv(ctx, np.asarray(bc(ctx)["regions"]["rim"]))
        out["rim_v_m"] = np.median(vr, axis=1)
        return out
    return ctx.memo("A4.cb.roll", build)


def bag_on_table(ctx) -> np.ndarray:
    """(T,) v8: the bag still lies on the table: the median bottom-seam vertex within ON_TABLE_M of the
    table top (a dev run: `rolled` passed in the bag's own tilted frame on a bag dragged off the table, seam z 0.585)."""
    def build():
        top = K.table_top(ctx)
        if top is None:
            return np.ones(ctx.T, bool)
        z = np.median(verts(ctx)[:, np.asarray(bc(ctx)["regions"]["bottom"]), 2], axis=1)
        return (z >= top - ON_TABLE_M) & (z <= top + ON_TABLE_M)
    return ctx.memo("A4.cb.ontable", build)


def rolled(ctx) -> np.ndarray:
    m = roll_measures(ctx)
    return ((m["turn_deg"] >= TURN_DEG) & (m["layers"] >= LAYERS_MIN) & (m["shorten_m"] >= SHORTEN_M)
            & (m["rim_v_m"] >= -RIM_V_M) & (m["rim_v_m"] <= RIM_V_MAX_M) & bag_on_table(ctx))


def panel_gap(ctx) -> np.ndarray:
    def build():
        back, front = grid(ctx)
        inner = front != back
        V = verts(ctx)
        return np.linalg.norm(V[:, front[inner]] - V[:, back[inner]], axis=-1).mean(axis=1)
    return ctx.memo("A4.cb.gap", build)


# ---- hands on the bag ------------------------------------------------------------------------------------------------
def hand_links(sides=("R", "L")) -> list[str]:
    return [l for s in sides for l in K.hand(s).links]


def near_region(ctx, region: str, sides=("R", "L"), near: float = NEAR_M) -> np.ndarray:
    """(T,) a hand link of `sides` touches the bag (> FILM_TOUCH_N, v3) at a point within `near` of a vertex of `region`."""
    def build():
        V = verts(ctx)[:, list(bc(ctx)["regions"][region])]
        out = np.zeros(ctx.T, bool)
        for l in hand_links(sides):
            on = K.touching(ctx, l, BAG, threshold=FILM_TOUCH_N)
            if not on.any():
                continue
            p = ctx.ct.point(l, BAG)
            f = np.flatnonzero(on & np.isfinite(p[:, 0]))
            d = np.linalg.norm(V[f] - p[f, None], axis=-1).min(axis=1)
            out[f[d <= near]] = True
        return out
    return ctx.memo(("A4.cb.near", region, tuple(sides), near), build)


def recent(mask: np.ndarray, n: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(mask.astype(int))])
    idx = np.arange(len(mask))
    return (c[idx + 1] - c[np.maximum(0, idx + 1 - n)]) > 0


def press_point(ctx):
    """(T,) hand-bag force and the force-weighted hand contact point's position along the bag (u, m from the seam)."""
    def build():
        ex, ev, eu, mid = bag_axes(ctx)
        W = np.zeros(ctx.T)
        num = np.zeros((ctx.T, 3))
        for l in hand_links():
            F = K.force(ctx, l, BAG)
            p = ctx.ct.point(l, BAG)
            ok = (F > 0) & np.isfinite(p[:, 0])
            W[ok] += F[ok]
            num[ok] += F[ok, None] * p[ok]
        pt = np.where(W[:, None] > 0, num / np.maximum(W, 1e-9)[:, None], np.nan)
        return W, np.einsum("tk,tk->t", pt - mid, eu)
    return ctx.memo("A4.cb.press", build)


def table_under_film(ctx) -> np.ndarray:
    """(T,) v4: summed hand-TABLE normal force at contact points under the film: inside a back-panel grid
    cell whose four corners lie within LIE_M of the table top, the contact within 5 mm of the table top. In the a4_flex
    film (12.5 mg vertices, 2.5 x 1.5 cm cells) a pressing hand's links pass between the vertices and meet the table;
    a real bag lies between the hand and the table there and carries that force."""
    def build():
        out = np.zeros(ctx.T)
        top = K.table_top(ctx)
        ct = ctx.ct
        idx = ct.records(hand_links(), "table")
        if top is None or len(idx) == 0:
            return out
        fr, F, P = ct.frame[idx], ct.force_[idx], ct.point_[idx]
        keep = np.abs(P[:, 2] - top) <= 0.005
        fr, F, P = fr[keep], F[keep], P[keep]
        if len(fr) == 0:
            return out
        back, _ = grid(ctx)
        q = np.stack([back[:-1, :-1], back[1:, :-1], back[1:, 1:], back[:-1, 1:]], -1).reshape(-1, 4)   # (Q, 4) cells
        V = verts(ctx)
        for f in np.unique(fr):
            m = fr == f
            C = V[f][q]                                          # (Q, 4, 3)
            C = C[(C[..., 2] <= top + LIE_M).all(axis=1)]
            if len(C) == 0:
                continue
            xy = C[..., :2]
            e = np.roll(xy, -1, axis=1) - xy                     # cell edges (Q, 4, 2)
            d = P[m, None, None, :2] - xy[None]                  # (n, Q, 4, 2)
            cr = e[None, ..., 0] * d[..., 1] - e[None, ..., 1] * d[..., 0]
            inside = ((cr >= 0).all(-1) | (cr <= 0).all(-1)).any(-1)
            out[f] = float(F[m][inside].sum())
        return out
    return ctx.memo("A4.cb.table_under", build)


def press_force(ctx) -> np.ndarray:
    """(T,) v4: the hands' press on the bag = hand-film force + hand-table force under the film, counted
    only in frames where a hand touches the film (> FILM_TOUCH_N)."""
    def build():
        W, _ = press_point(ctx)
        return np.where(W > FILM_TOUCH_N, W + table_under_film(ctx), 0.0)
    return ctx.memo("A4.cb.press_force", build)


# ---- the clip ------------------------------------------------------------------------------------------------------
def cc(ctx) -> dict:
    return K.obj_const(ctx, CLIP)


def clip_q(ctx) -> np.ndarray:
    return K.joint_q(ctx, CLIP)


def clip_local(ctx, P: np.ndarray) -> np.ndarray:
    """World points P (T, n, 3) in the clip's base frame."""
    p, q = K.obj_pose(ctx, CLIP)
    return S.qinvrot(q[:, None], P - p[:, None])


def between_jaws(ctx) -> np.ndarray:
    """(T,) number of top-band vertices between the jaws (clip frame: jaw x range, |y| <= half width, z between the
    lower jaw's top and the upper jaw's underside at that x, +- JAW_TOL)."""
    def build():
        jaw = cc(ctx)["jaw"]
        x0, x1 = jaw["x"]
        hw, zl = float(jaw["half_width"]), float(jaw["z_lower_top"])
        hz = float(jaw["hinge"][2])
        L = clip_local(ctx, verts(ctx)[:, list(bc(ctx)["regions"]["top_band"])])
        q = np.maximum(clip_q(ctx), 0.0)[:, None]
        zu = hz + L[..., 0] * np.sin(q) - (hz - zl) * np.cos(q)
        ins = (L[..., 0] >= x0) & (L[..., 0] <= x1) & (np.abs(L[..., 1]) <= hw) & \
            (L[..., 2] >= zl - JAW_TOL_M) & (L[..., 2] <= zu + JAW_TOL_M)
        return ins.sum(axis=1)
    return ctx.memo("A4.cb.between", build)


def lever_contacts(ctx, side: str):
    """{body entity: (T,) a `side` thumb / long-finger link touches it on the lever side} and the opposition test."""
    def build():
        H = K.hand(side)
        xmax = float(cc(ctx)["lever"]["x"][1]) + LEVER_TOL_M
        thumb = list(H.fingers["thumb"])
        fing = [l for f in ("index", "middle", "ring", "little") for l in H.fingers[f]]
        res = {}
        for grp, links in (("thumb", thumb), ("finger", fing)):
            for ent in (CLIP, CLIP_PART):
                m = np.zeros(ctx.T, bool)
                nsum = np.zeros((ctx.T, 3))
                for l in links:
                    on = K.touching(ctx, l, ent)
                    if not on.any():
                        continue
                    p = ctx.ct.point(l, ent)
                    loc = clip_local(ctx, p[:, None])[:, 0]
                    ok = on & np.isfinite(loc[:, 0]) & (loc[:, 0] <= xmax)
                    m |= ok
                    n = K.contact_normals(ctx, l, ent)
                    nsum[ok] += np.nan_to_num(n[ok])
                res[(grp, ent)] = (m, nsum)
        return res
    return ctx.memo(("A4.cb.lever", side), build)


def lever_pinch(ctx, side: str) -> np.ndarray:
    """(T,) the thumb on one lever and a long finger on the other, contact normals opposed (>= 90 deg apart)."""
    r = lever_contacts(ctx, side)
    out = np.zeros(ctx.T, bool)
    for a, b in ((CLIP, CLIP_PART), (CLIP_PART, CLIP)):
        mt, nt = r[("thumb", a)]
        mf, nf = r[("finger", b)]
        out |= mt & mf & (np.einsum("tk,tk->t", nt, nf) <= 0)
    return out


def hand_on_lever(ctx) -> np.ndarray:
    m = np.zeros(ctx.T, bool)
    for s in ("R", "L"):
        r = lever_contacts(ctx, s)
        m |= r[("thumb", CLIP_PART)][0] | r[("finger", CLIP_PART)][0]
    return m


def hands_off(ctx, ents) -> np.ndarray:
    """No body link on ents (> 0.5 N), and no hand link on the bag's film at all (> FILM_TOUCH_N, v3: a hand
    holding the roll shut reads well under 0.5 N on the film)."""
    on = K.touching(ctx, K.body_links(ctx), ents)
    if BAG in ents:
        on = on | K.touching(ctx, hand_links(("R", "L")), BAG, threshold=FILM_TOUCH_N)
    return ~on


# ---- events --------------------------------------------------------------------------------------------------------
def e2_detect(ctx):
    """Reading 1: "squeeze the air out" = a pressing sweep: while the hands press the bag (>= 2 N on the film and on the
    table under it, v4), their film contact point moves >= 25 % of the bag's length toward the open top,
    measured in the bag's own frame (a bag pushed across the table does not count), and the panels are flat (gap
    <= 5 mm) at that frame. No air is modelled: the flatness is automatic in this model, the sweep is the action
    scored."""
    _, s = press_point(ctx)                                 # the press point stays the hand-FILM contact point
    L = float(bc(ctx)["size"][1])
    press = B.clean_episodes(press_force(ctx) >= PRESS_N, ctx.hz)   # v4: film + table under the film
    starts, ends = B.runs(press)
    gap = panel_gap(ctx)
    for a, b in zip(starts, ends):
        seg = s[a:b]
        ok = np.isfinite(seg)
        if not ok.any():
            continue
        run_min = np.minimum.accumulate(np.where(ok, seg, np.inf))
        gain = np.where(ok, seg - run_min, 0.0)               # s(k) - min_{j <= k} s(j): progress toward the top
        k = np.flatnonzero(gain >= SWEEP_FRAC * L)
        if k.size and gap[a + k[0]] <= FLAT_SEP_M:
            return int(a + k[0])
    return None


def e3_detect(ctx):
    """Reading 2: rolled twice (turning >= 300 deg, >= 6 layers, >= 3 cm shorter) held 0.5 s, with a hand on the top band
    within the 0.5 s before the run starts (a roll that forms with no hand on the band never counts)."""
    m = rolled(ctx)
    touched = recent(near_region(ctx, "top_band"), B.n_frames(TOUCH_BACK_S, ctx.hz))
    starts, ends = B.runs(m)
    n = B.n_frames(ROLL_HOLD_S, ctx.hz)
    for a, b in zip(starts, ends):
        if b - a >= n and touched[a]:
            return int(a)
    return None


def e4_mask(ctx):
    return (clip_q(ctx) >= Q_PASS) & recent(hand_on_lever(ctx), B.n_frames(0.2, ctx.hz))


def jaw_film_force(ctx) -> np.ndarray:
    """(T,) summed normal force (N) between the clip (base + moving part) and the bag's film."""
    return ctx.memo("A4.cb.jawF", lambda: K.force(ctx, [CLIP, CLIP_PART], BAG))


def clamped(ctx) -> np.ndarray:
    """v2: >= N_IN top-band vertices between the jaws, the jaws pressing the film (>= F_GRIP), not held open."""
    return (between_jaws(ctx) >= N_IN) & (jaw_film_force(ctx) >= F_GRIP) & (clip_q(ctx) < Q_PASS)


def e5_detect(ctx):
    a, b = ctx.event("E3"), ctx.event("E4")
    if a is None or b is None:
        return None
    m = clamped(ctx) & rolled(ctx) & hands_off(ctx, [CLIP, CLIP_PART])
    return B.first_held(m, ctx.hz, CLAMP_HOLD_S, max(a, b) + 1)


def e6_detect(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    m = clamped(ctx) & rolled(ctx) & hands_off(ctx, [CLIP, CLIP_PART, BAG])
    f = B.first_held(m, ctx.hz, FIRM_HOLD_S, f5)
    return None if f is None else int(min(f + B.n_frames(FIRM_HOLD_S, ctx.hz), ctx.T - 1))   # confirmed after 2 s


def both_home(ctx) -> np.ndarray:
    return K.home_mask(ctx, "R") & K.home_mask(ctx, "L")


EVENTS = [
    Event("E1", "A hand up", K.ev(lambda c: np.maximum(K.link_pose(c, K.hand("R").palm)[0][:, 2],
                                                       K.link_pose(c, K.hand("L").palm)[0][:, 2]) > K.table_top(c)),
          "R or L wrist z > table top"),
    Event("E2", "Air squeezed out", e2_detect,
          "a pressing sweep (>= 2 N on the film + the table under it) whose film contact point moves >= 25 % of the bag's length toward the open top in the "
          "bag's frame; panels flat (<= 5 mm) at that frame"),
    Event("E3", "Top rolled down twice", e3_detect,
          "rolled (turning >= 150 deg, >= 4 layers per column, >= 3 cm shorter, rim 0.5 cm below .. 2 cm above the bag, v8: bag on the table) "
          "held 0.5 s, a hand on the top band within 0.5 s before"),
    Event("E4", "Clip squeezed open", K.ev(e4_mask),
          "jaw angle >= 0.23 rad with a hand on the moving lever within the last 0.2 s"),
    Event("E5", "Clip clamped on the roll", e5_detect,
          "after E3 and E4: jaws press the film (>= 1 N) with >= 4 band vertices between them, jaw angle < 0.23 rad, "
          "still rolled, no hand on the clip, held 0.5 s"),
    Event("E6", "Clip holds firmly", e6_detect,
          "from E5: rolled + clamped with no hand on the bag or the clip for 2 s (the frame the 2 s are complete)"),
    Event("E7", "Hands home", K.ev(both_home, after="E6"),
          "after E6: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks --------------------------------------------------------------------------------------------------------
def check_c1(ctx):
    """Reading 3: the roll is made by both hands (the text's way); one hand alone half."""
    f3 = ctx.event("E3")
    if f3 is None:
        return ItemResult(0.0, {}, "The top was never rolled down twice (E3 not detected).")
    f2 = ctx.event("E2")
    lo = 0 if f2 is None else f2
    sides = [s for s in ("R", "L") if near_region(ctx, "top_band", (s,))[lo:f3 + 1].any()]
    sc = {2: 1.0, 1: 0.5}.get(len(sides), 0.0)
    return ItemResult(sc, {"hands": sides}, f"Hands on the top band while it was rolled: {', '.join(sides) or 'none'} "
                      f"({'both hands roll it' if sc == 1 else 'one hand: half credit' if sc else 'no hand'}).")


def check_c2(ctx):
    """Reading 4: the clip is squeezed open between the thumb and a finger on its two levers (full); opened by pressing
    the upper lever while the clip lies on the table (half)."""
    f4 = ctx.event("E4")
    if f4 is None:
        return ItemResult(0.0, {}, "The clip was never squeezed open (E4 not detected).")
    lo = max(0, f4 - B.n_frames(OPEN_BACK_S, ctx.hz))
    for s in ("R", "L"):
        if lever_pinch(ctx, s)[lo:f4 + 1].any():
            return ItemResult(1.0, {"grip": f"{s} lever pinch"}, f"The {'right' if s == 'R' else 'left'} thumb and a "
                              f"finger squeezed the two levers together to open the clip ({ctx.fmt_t(f4)}).")
    on_table = K.touching(ctx, [CLIP, CLIP_PART], "table", threshold=OBJ_TOUCH_N)[lo:f4 + 1].any()
    if on_table:
        return ItemResult(0.5, {"grip": "pressed on the table"}, "The clip was opened by pressing its upper lever while "
                          "it lay on the table (not squeezed between thumb and finger): half credit.")
    return ItemResult(0.0, {"grip": "other"}, "No thumb-finger squeeze on the levers when the clip opened.")


def check_c4(ctx):
    return K.check_force_cap(hand_links(), BAG, ("window", "E1", "E6"), FORCE_FULL, FORCE_ZERO,
                             what="hand force on the bag")(ctx)


ALLOWED = {**K.ALLOWED_SEATED, "R_hand": [BAG, CLIP, CLIP_PART, "table:top"],
           "L_hand": [BAG, CLIP, CLIP_PART, "table:top"]}


def check_m4(ctx):
    return K.check_plausibility([CLIP, BAG], reach=("R", ("onset", "E2"), "E2"))(ctx)


def check_m7(ctx):
    r, l = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.evidence, "L": l.evidence}, f"Right: {r.note} Left: {l.note}")


def end_rolled(ctx, f):
    return bool(rolled(ctx)[f])


def end_clamped(ctx, f):
    return bool(clamped(ctx)[f])


def end_hands_off(ctx, f):
    return bool(hands_off(ctx, [CLIP, CLIP_PART, BAG])[f])


def end_on_table(ctx, f):
    V = verts(ctx)[f]
    return bool(V[:, 2].min() <= K.table_top(ctx) + 0.01)


def check_x1(ctx):
    f = ctx.event("E2")
    if f is None:
        return ItemResult(0.0, {}, "No pressing sweep toward the opening (E2 not detected).")
    return ItemResult(1.0, {"frame": f, "panel_gap_mm": float(panel_gap(ctx)[f] * 1e3),
                            "press_N": float(press_force(ctx)[f]), "film_N": float(press_point(ctx)[0][f])},
                      f"The hand pressed the bag flat toward the open top at {ctx.fmt_t(f)} (panel gap "
                      f"{panel_gap(ctx)[f] * 1e3:.1f} mm; trapped air is not modelled, so the sweep is what is scored).")


def check_x2(ctx):
    f = ctx.event("E3")
    m = roll_measures(ctx)
    k = f if f is not None else int(np.argmax(m["turn_deg"]))
    note = (f"turning {m['turn_deg'][k]:.0f} deg (>= {TURN_DEG:.0f}), rim {m['rim_v_m'][k] * 1000:+.0f} mm, {m['layers'][k]:.0f} layers (>= {LAYERS_MIN}), "
            f"{m['shorten_m'][k] * 100:.1f} cm shorter (>= {SHORTEN_M * 100:.0f})")
    if f is None:
        return ItemResult(0.0, {"best": note}, f"Never rolled down twice by the hands (best frame: {note}).")
    return ItemResult(1.0, {"frame": f}, f"Rolled down twice at {ctx.fmt_t(f)}: {note}.")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E5"), ("E4", "<", "E5"),
                        ("E5", "<", "E6"), ("E6", "<", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band(("onset", "R", "E2"), "E5", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5, check_m4, multiplier="progress"),
    Item("M5", "motion", "R wrist", "The right hand reaches to the bag", 2, K.check_path_ratio("R", "E2")),
    Item("M6", "motion", "R wrist", "The clip is carried to the roll in one smooth movement", 3,
         K.check_smoothness("R", ("E4", "E5"), what="the clip transport")),
    Item("M7", "motion", "Both hands", "Both hands \"return to the lap\"", 4, check_m7,
         gate=K.gate_event("E6", "clip holds"), gate_label="E6"),
    # ---- Contact (30)
    Item("C1", "contact", "Both hands", "Both hands roll the top down", 6, check_c1),
    Item("C2", "contact", "R hand", "The thumb and a finger squeeze the clip's levers to open it", 8, check_c2),
    Item("C3", "contact", "All links", "Only the hands touch the bag and the clip, and nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Hands", "The bag is pressed with person-like force", 4, check_c4),
    Item("C5", "contact", "Hands", "The hands \"let go\" and the clip holds the roll", 6,
         K.check_event("E6", "Rolled and clamped with no hand on bag or clip for 2 s (confirmed {t}).",
                       "The clip never held the roll on its own for 2 s (E6).")),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Bag", "The air is squeezed out of the bag", 6, check_x1),
    Item("X2", "manipulation", "Bag", "The top is rolled down twice", 12, check_x2),
    Item("X3", "manipulation", "Clip", "The clip is squeezed open", 5,
         K.check_event("E4", "Squeezed open at {t}.", "The clip was never squeezed open by a hand (E4).")),
    Item("X4", "manipulation", "Clip", "The clip is clamped over the rolled top", 12,
         K.check_event("E5", "Clamped on the roll at {t}.", "The clip never closed on the rolled top (E5).")),
    Item("X5", "manipulation", "Clip", "The clip holds firmly (>= 2 s, hands off)", 6,
         K.check_event("E6", "Held firmly for 2 s (confirmed {t}).", "The clip never held the roll for 2 s on its own (E6)."),
         gate=K.gate_event("E5", "clamped"), gate_label="E5"),
    Item("X6", "manipulation", "Scene", "End state: rolled and clamped shut on the table, hands off", 4,
         K.check_end_state({"rolled": end_rolled, "clamped": end_clamped, "hands off": end_hands_off,
                            "on the table": end_on_table}),
         gate=K.gate_event("E5", "clamped"), gate_label="E5"),
]


def build_rubric() -> Rubric:
    return Rubric(task="chip_bag_clip", title="Close a chip bag with a bag clip", items=list(ITEMS), events=list(EVENTS))
