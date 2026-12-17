"""dry_pot_towel rubric (ADL-057; draft since 2026-11-15): source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The towel's state is read from its logged vertices (extra/towel_verts,
the a4_cloth hook via a32_cloth: (T, V, 3) world), the pot's from its object frame, the hands' from links and contacts.
Wetness is not modelled: "dry" is a PROXY, the towel-contact coverage of the pot's inside and outside surfaces (the
surfaces are sampled into patches in the pot's frame; a patch counts when towel vertices lie on it while a hand presses
the towel there). Judgment calls are listed in source/rubric.md section 6. Chain policy: the
outcomes (towel taken, pot lifted, inside / outside coverage, pot upright on the table, towel hung back) are scored
separately; coverage needs the pot lifted (E3); manner items score whenever their action happened.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import cloth as CL
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
POT, TOWEL, RACK, BAR = "pot", "towel", "dish_rack", "towel_bar"

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): an event state held >= 0.2 s
LIFT_M = 0.03                 # chosen (as drink_water / tv_remote): lifted >= 3 cm, off every support
UPRIGHT_DEG = 15.0            # chosen (as the kit template's placed upright): the pot's axis within 15 deg of up
D_TOUCH_M = 0.02              # chosen: a towel vertex within 2 cm of a patch centre covers it (half the 3 cm vertex
                              # spacing + the 1.5 mm cloth radius + the patch's own 2.5-5 cm size)
SIDE_MIN_M = -0.001           # chosen: ... and on the patch's side of the 3 mm wall (offset along the patch normal
                              # >= -1 mm: a vertex on the other face of the wall reads <= -4.5 mm)
R_PRESS_M = 0.06              # chosen: a hand-towel contact within 6 cm of the patch centre presses the towel there
                              # (a palm or two fingertips through the towel cover ~6-8 cm)
PRESS_SIDE_M = 0.001          # chosen (v6): ... and that press point lies on the patch's
                              # side of the pot wall, by the pot's own surface (NOT the patch's tangent plane): outside
                              # patches need it outside the pot (radius >= outer wall radius at its height - 1 mm, or
                              # below the base), inside patches inside the cavity (radius <= inner wall radius + 1 mm
                              # and above the floor - 1 mm). A hand inside pressing through the 3 mm wall no longer
                              # dries the outside (and vice versa).
SET_HOLD_S = 1.0              # chosen (v6): E6 = the pot left alone (upright, on the table,
                              # no hand on it) for >= 1 s; a hands-off blip during a re-grip is not a set-down
COVER_FULL, COVER_ZERO = 0.60, 0.30    # chosen (v5; was 0.80): X3 / X4 full credit at >= 60 % of the patches covered,
                                       # 0 at <= 30 %: a quick real wipe (a floating rig 60-73 % inside / 47-59 % outside after
                                       # 10-15 s per face; M3 gives the whole task 30 s)
N_THETA, N_LEVELS, N_RING = 12, 3, 6   # chosen: patches = 12 around x 3 levels on each wall face + a 7-patch disc
                                       # (centre + 6 at 0.6 r) on the base underside and the floor (43 + 43)
SAMPLE_EVERY = 2              # chosen: coverage evaluated every 2nd frame (30 Hz; a wipe moves < 2 cm per sample)
SETTLE_V, SETTLE_S = 0.02, 0.5         # chosen (taskkit.cloth.settled): the towel still = every vertex < 2 cm/s, 0.5 s
RELEASE_S = 0.5               # chosen: hung back = draped, no hand on the towel, still, for >= 0.5 s
TIME_FULL, TIME_ZERO = 30.0, 60.0      # estimate (no timed source for drying a pot: ~15-25 s for towel off, dry inside
                                       # and out, set down, towel back; washing one dish ~15 s,
                                       # U) / chosen 60 s
CARRY_FULL, CARRY_ZERO = 0.10, 0.50    # chosen: M5, the pot touches the table / drainer <= 10 % of the drying window
BARE_FULL, BARE_ZERO = 0.5, 3.0        # chosen: C3, s of bare drying-hand skin on the pot during the drying window
COVER_R = 0.03                # derived: a point under the towel lies <= 20.9 mm from a vertex
                              # in-plane (half the 2.9 x 3.0 cm cell's diagonal); rig poke-throughs 21.3-23.8 mm
SET_FULL, SET_ZERO = 15.0, 40.0        # chosen: C5, peak pot-table force at the set-down (the pot weighs 8.4 N)
SET_WIN_S = 0.3               # chosen (the kit's check_force_cap window): before the landing / after the let-go (AUTHORING 14 hole 21)
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)      # derived full band 4.5-6.2 (grip-load v2: SUMMED hand normal force / weight,
                                       # docs/AUTHORING.md 7.4) / chosen 0-points 2.0 and 12.0 (as the
                                       # template); a stick handle's moment may need more: not derived, kept at 12
HANDLE_MARGIN_M = 0.015       # chosen: a contact counts "on the handle" within 1.5 cm of the handle's box (pot frame)
TOWEL_HELD_FULL, TOWEL_HELD_ZERO = 0.05, 0.50    # chosen (kit check_predicate defaults): C1 miss fraction


# ---- scene ---------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        self.z_T = float(C["table"]["z_top"])
        objs = C["objects"]
        bar = objs[BAR]["bar"]
        self.bar_a, self.bar_b, self.bar_r = np.asarray(bar["a"], float), np.asarray(bar["b"], float), float(bar["radius"])
        tw = objs[TOWEL]
        self.towel = tw.get("entity", TOWEL)
        self.mass_towel = float(tw["mass"])
        self.rack = objs[RACK].get("entity", RACK)
        pc = objs[POT]
        self.pot = pc.get("entity", POT)
        self.pot_mass = float(pc["mass"])
        self.pot_geom = pot_geometry(pc)


def sc(ctx) -> Scene:
    return ctx.memo("A4.scene", lambda: Scene(ctx.C))


def _corners(p: dict) -> np.ndarray:
    s = np.asarray(p["size"], float)
    t = p.get("primitive", p.get("type"))
    if t == "box":
        hx, hy, hz = s[:3]
    else:
        hx = hy = s[0]
        hz = s[1] if len(s) > 1 else s[0]
    c = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)])
    q = np.asarray(p.get("quat", [1, 0, 0, 0]), float)
    return np.asarray(p.get("pos", [0, 0, 0]), float) + S.qrot(np.broadcast_to(q, (8, 4)), c)


def pot_geometry(pc: dict) -> dict:
    """The pot's surfaces from its catalog parts (constants catalog_parts): the floor disc (radius, thickness), the
    wall boxes (outer radius at the bottom and the top, wall thickness, depth); the handle box (for the handle grip)."""
    parts = pc["catalog_parts"]
    floor = next(p for p in parts if p.get("role") == "base")
    walls = [p for p in parts if p.get("role") == "body"]
    handle = next(p for p in parts if p.get("role") == "handle")
    P = np.vstack([_corners(w) for w in walls])
    r = np.hypot(P[:, 0], P[:, 1])
    H = float(P[:, 2].max())
    top = P[:, 2] > 0.8 * H
    bot = P[:, 2] < 0.2 * H
    return {"r_top": float(r[top].max()), "r_bot": float(r[bot].max()), "H": H,
            "wall": 2.0 * float(walls[0]["size"][0]), "floor_t": 2.0 * float(floor["size"][1]),
            "r_floor": float(floor["size"][0]), "handle": handle}


def pot_patches(g: dict) -> dict:
    """Patch centres and outward normals (the side a drying towel lies on) in the pot frame: outside = outer wall +
    base underside; inside = inner wall + floor top."""
    th = np.arange(N_THETA) * 2 * np.pi / N_THETA
    lev = (np.arange(N_LEVELS) + 0.5) / N_LEVELS
    slope = (g["r_top"] - g["r_bot"]) / g["H"]
    out_c, out_n, in_c, in_n = [], [], [], []
    for u in lev:
        z = u * g["H"]
        ro = g["r_bot"] + slope * z
        ri = ro - g["wall"]
        for a in th:
            radial = np.array([np.cos(a), np.sin(a), 0.0])
            n = radial + np.array([0, 0, -slope])
            n = n / np.linalg.norm(n)
            out_c.append(radial * ro + [0, 0, z])
            out_n.append(n)
            in_c.append(radial * ri + [0, 0, z])
            in_n.append(-n)
    ring = [np.zeros(2)] + [0.6 * g["r_floor"] * np.array([np.cos(a), np.sin(a)]) for a in
                            np.arange(N_RING) * 2 * np.pi / N_RING]
    for xy in ring:
        out_c.append([xy[0], xy[1], 0.0])
        out_n.append([0, 0, -1.0])
        in_c.append([xy[0], xy[1], g["floor_t"]])
        in_n.append([0, 0, 1.0])
    return {"out": (np.asarray(out_c), np.asarray(out_n)), "in": (np.asarray(in_c), np.asarray(in_n))}


def verts(ctx) -> np.ndarray:
    return CL.verts(ctx, TOWEL)


def body_hands(side=None) -> list[str]:
    return K.hand("R").links + K.hand("L").links if side is None else K.hand(side).links


def hand_on_towel(ctx, side=None) -> np.ndarray:
    return K.touching(ctx, body_hands(side), sc(ctx).towel)


def towel_held(ctx, side=None) -> np.ndarray:
    def build():
        s = sc(ctx)
        if side is None:
            return CL.holds(ctx, "R", s.towel) | CL.holds(ctx, "L", s.towel)
        return CL.holds(ctx, side, s.towel)
    return ctx.memo(("A4.towel_held", side), build)


def bar_state(ctx) -> dict:
    """Per frame: CL.hang_over_bar of the towel on the bar (on_bar, draped, side masses)."""
    def build():
        s = sc(ctx)
        V = verts(ctx)
        on, dr, n_on = np.zeros(ctx.T, bool), np.zeros(ctx.T, bool), np.zeros(ctx.T, int)
        sides = np.zeros((ctx.T, 2))
        for f in range(ctx.T):
            r = CL.hang_over_bar(V[f], s.bar_a, s.bar_b, s.bar_r + 0.0015)
            on[f], dr[f], n_on[f], sides[f] = r["on_bar"], r["draped"], r["n_on_bar"], r["side_mass"]
        return {"on_bar": on, "draped": dr, "n_on": n_on, "sides": sides}
    return ctx.memo("A4.bar", build)


def supports(ctx) -> list[str]:
    s = sc(ctx)
    names = set(ctx.log.meta["entity_names"])
    return [e for e in ("table", s.rack, "chair", "floor") if e in names]


def pot_lifted(ctx) -> np.ndarray:
    return K.lifted(ctx, POT, LIFT_M, supports=supports(ctx))


def pot_grasp(ctx, side: str) -> np.ndarray:
    """(T,) the hand grasps the pot (kit grasped_by: >= 2 long fingers opposed by an opposer). v4: the opposer is the thumb anywhere on the pot, OR the palm when every contact of that hand lies on the handle
    (an overhand stick-handle grip: palm on top, fingers wrapped round and under the handle, the thumb free). The
    opposition rule (opposed normals) is unchanged, so a palm pushing from one side with the fingers beside it fails."""
    def build():
        g = K.grasped_by(ctx, side, POT).holds
        gp = K.grasped_by(ctx, side, POT, opposer="palm").holds
        return g | (gp & handle_contacts(ctx, side))
    return ctx.memo(("A4.pot_grasp", side), build)


def pot_held_lifted(ctx, side: str) -> np.ndarray:
    def build():
        g = pot_grasp(ctx, side)
        return g & pot_lifted(ctx) & K.only_hand_touches(ctx, side, POT)
    return ctx.memo(("A4.pot_hl", side), build)


def holder_side(ctx) -> str | None:
    f = ctx.event("E3")
    if f is None:
        return None
    return "L" if pot_held_lifted(ctx, "L")[f] else "R"


# ---- coverage (the "dry" proxy) -------------------------------------------------------------------------------------
def coverage(ctx) -> dict:
    """Per surface ("in", "out"): the first frame each patch was covered (towel vertex on it, on its side, while a hand
    presses the towel within R_PRESS from that surface's side of the wall: press_side, v6), over the drying
    window [E3, E6] (E6 missing: to the end); -1 = never."""
    def build():
        s = sc(ctx)
        P = pot_patches(s.pot_geom)
        res = {k: np.full(len(P[k][0]), -1, int) for k in P}
        f3 = ctx.event("E3")
        if f3 is None:
            return res
        f6 = ctx.event("E6")
        hi = ctx.T - 1 if f6 is None else f6
        V = verts(ctx)
        pp, pq = K.obj_pose(ctx, POT)
        links = [l for l in body_hands() if l in ctx.ct.index]
        press = np.stack([ctx.ct.point(l, s.towel) for l in links], 1) if links else np.full((ctx.T, 1, 3), np.nan)
        on = hand_on_towel(ctx)
        for f in range(f3, hi + 1, SAMPLE_EVERY):
            if not on[f]:
                continue
            pts = press[f][np.isfinite(press[f][:, 0])]
            if not len(pts):
                continue
            pts_pot = S.qinvrot(np.broadcast_to(pq[f], (len(pts), 4)), pts - pp[f])
            for k, (c, n) in P.items():
                cw = pp[f] + S.qrot(np.broadcast_to(pq[f], (len(c), 4)), c)
                nw = S.qrot(np.broadcast_to(pq[f], (len(n), 4)), n)
                ps = pts[press_side(s.pot_geom, pts_pot, k)]            # v6: press points on this surface's side
                if not len(ps):
                    continue
                pressed = (np.linalg.norm(cw[:, None, :] - ps[None], axis=-1) <= R_PRESS_M).any(1)
                todo = pressed & (res[k] < 0)
                if not todo.any():
                    continue
                d = V[f][None, :, :] - cw[todo][:, None, :]                  # (p, V, 3)
                near = np.linalg.norm(d, axis=-1) <= D_TOUCH_M
                side_ok = np.einsum("pvi,pi->pv", d, nw[todo]) >= SIDE_MIN_M
                hit = (near & side_ok).any(1)
                idx = np.flatnonzero(todo)[hit]
                res[k][idx] = f
        return res
    return ctx.memo("A4.coverage", build)


def press_side(g: dict, pts_pot: np.ndarray, k: str) -> np.ndarray:
    """(n,) the press points (pot frame) lie on surface k's side of the pot wall (v6): "out" = outside the
    pot (radial distance >= the outer wall's radius at that height - PRESS_SIDE_M, or at / below the base underside);
    "in" = inside the cavity (radial distance <= the inner wall's radius + PRESS_SIDE_M and above the floor)."""
    rho = np.hypot(pts_pot[:, 0], pts_pot[:, 1])
    z = pts_pot[:, 2]
    slope = (g["r_top"] - g["r_bot"]) / g["H"]
    ro = g["r_bot"] + slope * z
    if k == "out":
        return (rho >= ro - PRESS_SIDE_M) | (z <= PRESS_SIDE_M)
    return (rho <= ro - g["wall"] + PRESS_SIDE_M) & (z >= g["floor_t"] - PRESS_SIDE_M)


def cov_frac(ctx, k: str) -> float:
    c = coverage(ctx)[k]
    return float((c >= 0).mean())


def cov_event(ctx, k: str):
    c = coverage(ctx)[k]
    need = int(np.ceil(COVER_FULL * len(c)))
    got = np.sort(c[c >= 0])
    return int(got[need - 1]) if len(got) >= need else None


# ---- events --------------------------------------------------------------------------------------------------------
def e2_mask(ctx):
    """Judgment call 1: taken off the bar = a hand holds the towel (pinch or handful) and no towel vertex lies on the bar."""
    return towel_held(ctx) & ~bar_state(ctx)["on_bar"]


def e3_mask(ctx):
    return pot_held_lifted(ctx, "L") | pot_held_lifted(ctx, "R")


def on_rack(ctx):
    return K.touching(ctx, K.obj_entities(ctx, POT), sc(ctx).rack, threshold=K.OBJ_TOUCH_N)


def e6_mask(ctx):
    return K.placed(ctx, POT, upright_deg=UPRIGHT_DEG, support="table", hands_off=True) & ~on_rack(ctx)


def e7_mask(ctx):
    st = bar_state(ctx)
    free = ~hand_on_towel(ctx)
    n = B.n_frames(RELEASE_S, ctx.hz)
    ok = st["draped"] & free & CL.settled(ctx, TOWEL, SETTLE_V, SETTLE_S)
    c = np.convolve(ok.astype(int), np.ones(n, int))[:ctx.T]
    return c >= n


def e8_mask(ctx):
    return K.home_mask(ctx, "R") & K.home_mask(ctx, "L")


def e8_detect(ctx):
    a, b = ctx.event("E6"), ctx.event("E7")
    if a is None or b is None:
        return None
    return B.first_true(e8_mask(ctx), max(a, b) + 1)


EVENTS = [
    Event("E1", "R hand up", K.ev(lambda c: K.link_pose(c, K.hand("R").palm)[0][:, 2] > K.table_top(c)),
          "R wrist z > table top"),
    Event("E2", "Towel taken off the bar", K.ev(e2_mask, hold_s=HOLD_S),
          "a hand holds the towel (pinch or handful) and no towel vertex is on the bar, held 0.2 s"),
    Event("E3", "Pot lifted from the drainer", K.ev(e3_mask, hold_s=HOLD_S),
          "a hand alone grasps the pot (opposition, >= 2 fingers), >= 3 cm up, touching no table / drainer / chair / "
          "floor, held 0.2 s"),
    Event("E4", "Inside dried", lambda c: cov_event(c, "in"),
          "the frame >= 80 % of the inside patches (inner wall + floor) have been covered by towel vertices under a "
          "pressing hand since E3"),
    Event("E5", "Outside dried", lambda c: cov_event(c, "out"),
          "the same for the outside patches (outer wall + base underside)"),
    Event("E6", "Pot upright on the table", K.ev(e6_mask, after="E3", hold_s=SET_HOLD_S),
          "after E3: tilt <= 15 deg, on the table (not the drainer), still, no hand on it for 1.0 s (the start of that "
          "second; v6)"),
    Event("E7", "Towel hung back over the bar", K.ev(e7_mask, after="E2"),
          "after E2: draped over the bar (vertices on top, >= 20 % of the mass on each side), no hand on it, still, "
          "for 0.5 s"),
    Event("E8", "Both hands home", lambda c: e8_detect(c),
          "after E6 and E7: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks --------------------------------------------------------------------------------------------------------
def towel_hand(ctx) -> str | None:
    f = ctx.event("E2")
    if f is None:
        return None
    return "R" if towel_held(ctx, "R")[f] else "L"


def check_m5(ctx):
    fr = K.carry_touch_frac(ctx, POT, "E3", "E6", supports=supports(ctx)) if ctx.event("E3") is not None else None
    if fr is None:
        return ItemResult(0.0, {}, "The pot was never lifted (E3): no drying window.")
    return ItemResult(B.ramp(fr, CARRY_FULL, CARRY_ZERO), {"touch_frac": fr},
                      f"While being dried the pot rested on the table / drainer {fr:.0%} of the time (full credit <= "
                      f"{CARRY_FULL:.0%}, 0 at {CARRY_ZERO:.0%}: \"holds the pot up\").")


def grab_frame(ctx) -> int | None:
    """The first frame of the towel-holding run that leads into E2 (the moment the hand closed on the towel)."""
    f = ctx.event("E2")
    side = towel_hand(ctx)
    if f is None or side is None:
        return None
    h = towel_held(ctx, side)
    s0 = f
    while s0 > 0 and h[s0 - 1]:
        s0 -= 1
    return s0


def check_m6(ctx):
    side = towel_hand(ctx) or "R"
    g = grab_frame(ctx)
    if g is None:
        return ItemResult(0.0, {}, "The towel was never taken (E2): no reach to judge.")
    return K.check_smoothness(side, (("onset", g), g), what="the reach to the towel")(ctx)


def check_m8(ctx):
    side = towel_hand(ctx) or "R"
    g = grab_frame(ctx)
    if g is None:
        return ItemResult(0.0, {}, "The towel was never taken (E2): no reach to judge.")
    fs = K.onset(ctx, side, 0, g)
    if fs is None or g <= fs:
        return ItemResult(0.0, {}, "No reach to the towel detected (no movement onset before the grab).")
    pth = K.link_pose(ctx, K.hand(side).palm)[0][fs:g + 1]
    rho = S.straightness(pth)
    return ItemResult(B.ramp(rho, K.PATH_FULL, K.PATH_ZERO), {"rho": rho},
                      f"The reach to the towel: path / straight line = {rho:.2f} (full credit <= {K.PATH_FULL}, 0 at "
                      f"{K.PATH_ZERO}).")


def check_m7(ctx):
    r, l = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.evidence, "L": l.evidence}, f"Right: {r.note} Left: {l.note}")


def handle_grip(ctx, side: str) -> np.ndarray:
    """(T,) the hand's contacts on the pot all lie on the handle (within HANDLE_MARGIN of its box, pot frame) and the
    hand grasps the pot (pot_grasp: thumb or, on the handle, palm opposer; v4)."""
    return ctx.memo(("A4.handle", side), lambda: handle_contacts(ctx, side) & pot_grasp(ctx, side))


def handle_contacts(ctx, side: str) -> np.ndarray:
    """(T,) the hand touches the pot and every contact of it lies on the handle (within HANDLE_MARGIN of its box)."""
    def build():
        g = sc(ctx).pot_geom["handle"]
        pp, pq = K.obj_pose(ctx, POT)
        q = np.asarray(g.get("quat", [1, 0, 0, 0]), float)
        c = np.asarray(g["pos"], float)
        half = np.asarray(g["size"], float)[:3] + HANDLE_MARGIN_M
        ok = np.ones(ctx.T, bool)
        any_c = np.zeros(ctx.T, bool)
        for l in body_hands(side):
            if l not in ctx.ct.index:
                continue
            p = ctx.ct.point(l, sc(ctx).pot)
            m = np.isfinite(p[:, 0])
            if not m.any():
                continue
            loc = S.qinvrot(pq[m], p[m] - pp[m])
            loc = S.qinvrot(np.broadcast_to(q, (len(loc), 4)), loc - c)
            inside = (np.abs(loc) <= half).all(-1)
            ok[np.flatnonzero(m)[~inside]] = False
            any_c[m] = True
        return ok & any_c
    return ctx.memo(("A4.handle_c", side), build)


def check_c2(ctx):
    """Judgment call 4: the text's grip is the LEFT hand on the stick handle over [E3, E6]; the right hand on the handle (a
    mirrored sequence) scores half; a grip on the pot's body (not the handle) loses the handle part."""
    f3 = ctx.event("E3")
    if f3 is None:
        return ItemResult(0.0, {}, "The pot was never lifted (E3).")
    side = holder_side(ctx)
    sl = ctx.window("E3", "E6") or slice(f3, ctx.T)
    hold = handle_grip(ctx, side)[sl]
    frac = float(hold.mean()) if hold.size else 0.0
    s = B.ramp(1 - frac, 0.05, 0.5) * (1.0 if side == "L" else 0.5)
    return ItemResult(s, {"side": side, "handle_frac": frac},
                      f"The {'left' if side == 'L' else 'right'} hand held the pot by its handle on {frac:.0%} of the "
                      f"lift-to-set-down window (full credit >= 95 %, 0 at 50 %)" +
                      ("." if side == "L" else "; the text gives the pot to the left hand: half credit."))


def check_c1(ctx):
    sl = ctx.window("E3", "E6")
    if sl is None:
        return ItemResult(0.0, {}, "No drying window (E3 not detected).")
    side = holder_side(ctx)
    dry = K.other(side) if side else "R"
    m = towel_held(ctx, dry)[sl]
    miss = 1.0 - float(m.mean()) if m.size else 1.0
    return ItemResult(B.ramp(miss, TOWEL_HELD_FULL, TOWEL_HELD_ZERO), {"miss": miss, "drying_hand": dry},
                      f"The drying hand ({'right' if dry == 'R' else 'left'}) held the towel on {1 - miss:.0%} of the "
                      f"drying window (full credit >= {1 - TOWEL_HELD_FULL:.0%}, 0 at {1 - TOWEL_HELD_ZERO:.0%}).")


def check_c3(ctx):
    sl = ctx.window("E3", "E6")
    if sl is None:
        return ItemResult(0.0, {}, "No drying window (E3 not detected).")
    side = holder_side(ctx)
    dry = K.other(side) if side else "R"
    ents = K.obj_entities(ctx, POT)
    V = verts(ctx)
    bare = np.zeros(ctx.T, bool)
    t_all = 0.0
    for l in body_hands(dry):                           # a contact under the towel is not bare skin
        tl = K.touching(ctx, [l], ents)
        fr = np.arange(ctx.T)[sl][tl[sl]]
        if not len(fr):
            continue
        pt = ctx.ct.point(l, ents)[fr]
        near = np.linalg.norm(V[fr] - pt[:, None, :], axis=2).min(1) <= COVER_R      # NaN point -> False -> bare
        bare[fr[~near]] = True
    t_all = float(K.touching(ctx, body_hands(dry), ents)[sl].sum() / ctx.hz)
    t = float(bare[sl].sum() / ctx.hz)
    return ItemResult(B.ramp(t, BARE_FULL, BARE_ZERO), {"bare_s": t, "hand_on_pot_s": t_all},
                      f"The drying hand's bare skin touched the pot for {t:.1f} s while drying (full credit <= "
                      f"{BARE_FULL} s, 0 at {BARE_ZERO} s: the towel, not the fingers, wipes the pot).")


def check_c5(ctx):
    """AUTHORING 14 hole 21: the peak pot-table force from 0.3 s before the landing (the first frame
    of the pot-table contact run that ends at E6, not before E3 / E4 / E5) to 0.3 s after E6. E6 needs no hand on the
    pot, so a window around E6 alone misses a slam at the landing followed by a hold of > 0.3 s before letting go. A
    run reaching back to that bound (the pot already resting before the last drying event) keeps the old window."""
    f6 = ctx.event("E6")
    lo = max(e for e in (ctx.event("E3"), ctx.event("E4"), ctx.event("E5"), 0) if e is not None and e < f6)
    on = K.touching(ctx, K.obj_entities(ctx, POT), "table", threshold=K.OBJ_TOUCH_N)
    a = f6
    while a > lo + 1 and on[a - 1]:
        a -= 1
    if a <= lo + 1:
        a = f6
    nw = B.n_frames(SET_WIN_S, ctx.hz)
    F = K.force(ctx, K.obj_entities(ctx, POT), "table")[max(0, a - nw):f6 + nw + 1]
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, SET_FULL, SET_ZERO), {"peak_N": pk, "landing_frame": int(a)},
                      f"Peak pot-table force at the set-down, from the landing ({ctx.fmt_t(a)}) to {SET_WIN_S:.1f} s "
                      f"after the let-go ({ctx.fmt_t(f6)}): {pk:.1f} N (full credit <= {SET_FULL:g} N, 0 at "
                      f"{SET_ZERO:g} N).")


def check_c6(ctx):
    """Grip / load (kit grip_load's definition: summed hand normal force / m |a - g|, median) over the frames the hand
    alone holds the pot up by this task's grasp (pot_held_lifted; v4: the kit's own held_lifted needs a
    thumb, so an overhand palm grip would read "never held")."""
    side = holder_side(ctx)
    if side is None:
        return ItemResult(0.0, {}, "The pot was never lifted (E3): grip not measured.")
    sel = pot_held_lifted(ctx, side)
    m = float(K.obj_const(ctx, POT)["mass"])
    p, _ = K.obj_pose(ctx, POT)
    acc = np.gradient(np.gradient(p, axis=0), axis=0) * ctx.hz ** 2
    load = m * np.linalg.norm(acc - np.array([0.0, 0.0, -K.G]), axis=-1)
    F = K.force(ctx, K.hand(side).links, K.obj_entities(ctx, POT))
    r = float(np.median(F[sel] / np.maximum(load[sel], 1e-6)))
    s = K.band(r, *GRIP_BAND)
    return ItemResult(s, {"ratio": r, "n_frames": int(sel.sum()), "mass_kg": m},
                      f"Grip / load {r:.1f} (sum of hand normal forces / m|a - g|, median over {int(sel.sum())} held "
                      f"frames; full credit {GRIP_BAND[1]:g}-{GRIP_BAND[2]:g}, 0 below {GRIP_BAND[0]:g} or above "
                      f"{GRIP_BAND[3]:g}).")


def coverage_item(k: str, what: str):
    def check(ctx):
        c = coverage(ctx)[k]
        fr = float((c >= 0).mean())
        return ItemResult(B.ramp(-fr, -COVER_FULL, -COVER_ZERO), {"covered": int((c >= 0).sum()), "patches": len(c),
                                                                   "frac": fr},
                          f"{what.capitalize()}: {int((c >= 0).sum())} of {len(c)} patches ({fr:.0%}) were covered by "
                          f"the towel under a pressing hand (full credit >= {COVER_FULL:.0%}, 0 at <= {COVER_ZERO:.0%}; "
                          "a proxy for 'dry': wetness is not modelled).")
    return check


def end_pot(ctx, f):
    return bool(e6_mask(ctx)[f]) or bool((K.tilt(ctx, POT) <= UPRIGHT_DEG * DEG)[f] and
                                         K.touching(ctx, K.obj_entities(ctx, POT), "table", threshold=K.OBJ_TOUCH_N)[f]
                                         and not on_rack(ctx)[f]
                                         and not K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, POT))[f])


def check_x5(ctx):
    f = ctx.T - 1
    tilt = float(np.degrees(K.tilt(ctx, POT)[f]))
    ok = end_pot(ctx, f)
    return ItemResult(float(ok), {"tilt_deg": tilt},
                      f"At the end the pot is tilted {tilt:.0f} deg from upright (needs <= {UPRIGHT_DEG:.0f}), "
                      + ("upright on the table with no hand on it." if ok else
                         "not standing upright on the table on its own."))


def check_x6(ctx):
    f = ctx.T - 1
    st = bar_state(ctx)
    free = not bool(hand_on_towel(ctx)[f])
    ok = bool(st["draped"][f]) and free
    l, r = st["sides"][f]
    return ItemResult(float(ok), {"draped": bool(st["draped"][f]), "hands_off": free, "side_mass": [l, r]},
                      f"At the end the towel {'hangs over' if st['draped'][f] else 'does not hang over'} the bar "
                      f"({l:.0%} / {r:.0%} of it below the bar on the two sides; needs >= 20 % each)"
                      + (", with no hand on it." if free else ", but a hand is still on it."))


ALLOWED = {**K.ALLOWED_SEATED, "hands": [POT, TOWEL, RACK, BAR, "table:top"],
           # AUTHORING 14 hole 11: every body link may touch the limp towel
           "forearms": ["table:top", TOWEL], "R_arm": [TOWEL], "L_arm": [TOWEL], "torso": ["chair", TOWEL],
           "pelvis": ["chair", TOWEL], "legs": ["chair", "floor", TOWEL]}


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E4"), ("E3", "<", "E4"), ("E2", "<", "E5"), ("E3", "<", "E5"),
                        ("E4", "<", "E6"), ("E5", "<", "E6"), ("E4", "<", "E7"), ("E5", "<", "E7"), ("E6", "<", "E8"),
                        ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E2"), "E8", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility([POT], reach=("R", ("onset", "E2"), "E2")), multiplier="progress"),
    Item("M5", "motion", "L hand", "The pot is \"held up\" while it is dried", 3, check_m5,
         gate=K.gate_event("E3", "pot lifted"), gate_label="E3"),
    Item("M6", "motion", "R wrist", "The reach to the towel is one smooth movement", 2, check_m6),
    Item("M7", "motion", "Hands", "Both hands \"return to the lap\"", 3, check_m7,
         gate=K.gate_event("E7", "towel hung back"), gate_label="E7"),
    Item("M8", "motion", "R wrist", "The hand \"reaches to the towel\" directly", 2, check_m8),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "The towel is held in the drying hand while drying", 6, check_c1,
         gate=K.gate_event("E3", "pot lifted"), gate_label="E3"),
    Item("C2", "contact", "L hand", "The left hand holds the pot \"by its handle\"", 6, check_c2,
         gate=K.gate_event("E3", "pot lifted"), gate_label="E3"),
    Item("C3", "contact", "R hand", "The towel, not the bare hand, wipes the pot", 5, check_c3,
         gate=K.gate_event("E3", "pot lifted"), gate_label="E3"),
    Item("C4", "contact", "All links", "Only the hands touch the pot, towel, drainer and bar; nothing else is touched",
         6, K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C5", "contact", "Pot", "The pot is \"set down\" gently", 4,
         check_c5,
         gate=K.gate_event("E6", "pot set down"), gate_label="E6"),
    Item("C6", "contact", "L hand", "The pot is held with person-like grip force", 3, check_c6,
         gate=K.gate_event("E3", "pot lifted"), gate_label="E3"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Towel", "The towel is taken off the bar", 5,
         K.check_event("E2", "Towel taken off the bar at {t}.", "The towel was never taken off the bar by a hand (E2).")),
    Item("X2", "manipulation", "Pot", "The pot is lifted out of the drainer", 5,
         K.check_event("E3", "Pot lifted from the drainer at {t}.", "The pot was never lifted in a grasp (E3).")),
    Item("X3", "manipulation", "Pot", "The pot is dried inside (towel coverage of the inner wall and floor)", 12,
         coverage_item("in", "inside"), gate=K.gate_event("E3", "pot lifted"), gate_label="E3"),
    Item("X4", "manipulation", "Pot", "The pot is dried outside (towel coverage of the outer wall and base)", 12,
         coverage_item("out", "outside"), gate=K.gate_event("E3", "pot lifted"), gate_label="E3"),
    Item("X5", "manipulation", "Pot", "End state: the pot stands upright on the table", 6, check_x5,
         gate=K.gate_event("E3", "pot lifted"), gate_label="E3"),
    Item("X6", "manipulation", "Towel", "End state: the towel hangs over the bar again", 5, check_x6,
         gate=K.gate_event("E2", "towel taken"), gate_label="E2"),
]


def build_rubric() -> Rubric:
    return Rubric(task="dry_pot_towel", title="Dry a pot with a dish towel", items=list(ITEMS), events=list(EVENTS))
