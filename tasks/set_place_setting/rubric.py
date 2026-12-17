"""set_place_setting rubric (DRAFT): tasks/set_place_setting/source/rubric.md implemented on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Scene numbers (table, the placemat's, plate's, napkin's, fork's and
knife's sizes) are read from log.constants (the grasp_object builder's `catalog` name and `aabb`); every threshold is
labelled calibrated / derived / chosen in source/rubric.md section 5. Judgment calls (# CHOICE) match rubric.md:
  1. Either hand may move any piece (the ADL names none). A piece is "lifted" when one hand holds it (>= 2 of that
     hand's links touch it) and it touches nothing else, for >= 0.2 s; "set down" when, after that, no body link
     touches it for >= 0.2 s while it rests still on a support.
  2. The goals are judged in the placemat's frame at the end, relative to where the plate ended (left / right of its
     rim, alongside it), so a slightly shifted plate does not fail the utensils twice.
  3. A piece counts as placed only if it was carried: after its last carry it moved <= 3 cm along its support (a push
     or slide into place earns nothing for that piece).
  4. Order: only what the text and physics require (napkin before the fork lies on it; every piece off the plate before
     the plate is lifted); fork / knife / plate are otherwise free.
  5. Manner items (the pickup grasp, gentle set-down, grip force, blended transport) are scored per piece carried and
     never gate an outcome.
  6. A piece let go more than 3 cm above where it lands (dropped or tossed into place) earns half of its placement
     item: the ADL's verb is "place".
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import LONG_FINGERS, SOMA

DEG = np.pi / 180
LH, RH = SOMA.hand("L"), SOMA.hand("R")
HANDS = (RH, LH)
PIECES = ("napkin", "fork", "knife", "plate")          # roles, in the text's order

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote): a predicate "held" for >= 0.2 s
OBJ_TOUCH_N = 0.01           # chosen (drink_water CHOICE 10): object-object / object-furniture contacts
FLAT_TILT = 15 * DEG         # chosen: the napkin "laid flat" (its z axis within 15 deg of vertical)
UTENSIL_TILT = 20 * DEG      # chosen: a utensil lying flat (the fork's handle bend is ~5 deg)
PLATE_TILT = 10 * DEG        # chosen: the plate flat on the placemat
CENTRE_FULL, CENTRE_ZERO = 0.03, 0.06   # chosen: plate centre to placemat centre, full <= 3 cm, 0 at 6 cm
ALONG_M = 0.08               # chosen: napkin / knife centre within 8 cm of the plate centre front-to-back
RIM_TUCK_M = 0.01            # chosen: a side piece's footprint may reach 1 cm inside the plate's rim line
SIDE_FAR_M = 0.15            # chosen: a side piece's centre within 15 cm outside the rim (a setting is ~39 cm wide:
                             # Dimensions.com basic setting 387 mm, V)
POINT_TOL = 25 * DEG         # chosen: tines / tip away from the person within 25 deg
EDGE_TOL = 45 * DEG          # chosen: the knife's edge within 45 deg of the direction to the plate (i.e. not reversed)
NAPKIN_PAD_M = 0.01          # chosen: the fork's centre within the napkin's footprint + 1 cm
PUSH_M = 0.03                # chosen: a piece moved > 3 cm along its support after its last carry was pushed (CHOICE 3)
PULL_M = 0.12                # chosen (task v3): the plate may be drawn <= 12 cm along the table before its lift
                             # (its rim then overhangs the table edge up to 79 mm; its centre stays >= 5 cm on the table)
DROP_M = 0.03                # chosen: a piece let go > 3 cm above where it lands was dropped / tossed, not set down
DROP_FACTOR = 0.5            # chosen: a dropped or tossed piece earns half of its placement item (CHOICE 6)
MAT_FULL, MAT_ZERO = 0.02, 0.06         # chosen: the placemat moved from its start, full <= 2 cm, 0 at 6 cm
MAT_YAW = 10 * DEG           # chosen: ... and turned <= 10 deg
STOP_V, STOP_S = 0.02, 0.2   # chosen: a stop = the carrying wrist slower than 2 cm/s for >= 0.2 s ...
APPROACH_M = 0.03            # chosen: ... while the piece is > 3 cm from where it is set down (the final approach and
                             # the set-down itself are slow by nature)
IMPACT_FULL, IMPACT_ZERO = 0.25, 0.60   # chosen: piece speed (m/s) at touchdown, full <= 0.25, 0 at 0.6
CRUSH_FULL, CRUSH_ZERO = 10.0, 25.0     # chosen: peak hand force (N) on a light piece (napkin, utensil) while carried
PLATE_FINGER_A = 0.04        # chosen: a rim pinch has the fingers ~4 cm under the plate, the thumb on the rim
GRIP_FULL_X, GRIP_ZERO_X = 3.0, 6.0     # derived / chosen: the plate's band = 3x / 6x its static rim-pinch need
                             # m g (2 R / a - 1) (moments about the thumb); 3x = the top of the chosen
                             # 1.2-3x human grip / load band (an authoring lesson); never below the light-piece band
CARRY_TABLE_FRAC = 0.01      # chosen: a carried piece touches a support on <= 1 % of its carry frames ...
CARRY_HELD_FRAC = 0.98       # chosen: ... and a hand touches it on >= 98 %
TIME_FULL, TIME_ZERO = 30.0, 60.0       # derived / chosen: 4 reach-grasp-carry-place cycles at <= 7.5 s each (the
                             # closest timed sequence, reach-grasp-transport-use-return of a glass, 6.84 +- 1.00 s:
                             # Alt Murphy et al. 2006, J NeuroEng Rehabil 3:18, Table 2, V); 0 at twice that (chosen)
HOME_M, HOME_ANG = 0.05, 30 * DEG       # chosen (as drink_water)
ONSET_V, ONSET_SUSTAIN_S = 0.05, 0.1    # chosen (as drink_water M6)
PATH_FULL, PATH_ZERO = 1.6, 2.5         # chosen (as drink_water / tv_remote M6)
LDLJ_MIN, LDLJ_CUTOFF_HZ = -9.0, 8.0    # placeholder (as drink_water CHOICE 7)
TABLE_TOP_NZ = np.cos(45 * DEG)         # chosen (as tv_remote): a contact normal within 45 deg of up = the table top


# ---- scene constants -----------------------------------------------------------------------------------------------
CATALOG_ROLE = {"placemat_rect": "mat", "dinner_plate": "plate", "dinner_plate_shell": "plate", "folded_napkin": "napkin", "dinner_fork": "fork",
                "table_knife_edged": "knife"}


class Scene:
    def __init__(self, C: dict):
        tab = C["table"]
        self.z_T = float(tab["z_top"])
        self.poly = np.asarray(tab["polygon"], dtype=np.float64)
        self.table = tab.get("entity", "table")
        self.chair = C.get("chair", {}).get("entity", "chair")
        self.floor = "floor"
        self.name, self.ent, self.lo, self.hi = {}, {}, {}, {}
        for k, v in C["objects"].items():
            role = CATALOG_ROLE.get(v.get("catalog"))
            if role is None:
                continue
            self.name[role] = k
            self.ent[role] = v.get("entity", k)
            lo, hi = v["aabb"]
            self.lo[role], self.hi[role] = np.asarray(lo, float), np.asarray(hi, float)
        missing = {"mat", *PIECES} - set(self.name)
        if missing:
            raise KeyError(f"set_place_setting: objects missing from the constants: {sorted(missing)}")
        self.R_plate = float(self.hi["plate"][0])
        self.supports = [self.table, self.chair, self.floor] + [self.ent[r] for r in ("mat", *PIECES)]


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def pose(ctx, role):
    s = sc(ctx)
    return ctx.memo(("pose", role), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.obj_pose(s.name[role])))


def lpose(ctx, link):
    return ctx.memo(("lpose", link), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.link_pose(link)))


def oc(ctx, a, b):
    return ctx.ct.c(a, b, threshold=OBJ_TOUCH_N)


def body(ctx) -> list[str]:
    return ctx.memo("body", lambda: HY.body_entities(ctx.log))


def others(ctx, role) -> list[str]:
    s = sc(ctx)
    return [e for e in s.supports if e != s.ent[role]]


def supported(ctx, role):
    """The piece touches a non-body entity (table, chair, floor, the placemat or another piece)."""
    s = sc(ctx)
    return ctx.memo(("supported", role), lambda: oc(ctx, s.ent[role], others(ctx, role)))


def body_touch(ctx, role):
    s = sc(ctx)
    return ctx.memo(("body_touch", role), lambda: ctx.ct.c(body(ctx), s.ent[role]))


def n_links(ctx, hand, role):
    s = sc(ctx)
    return ctx.memo(("nlinks", hand.side, role), lambda: ctx.ct.c_each(hand.links, s.ent[role]).sum(axis=1))


def held_by(ctx, role):
    """(T,) int: 0 none, 1 right hand, 2 left hand (the hand with more links on the piece, >= 2 links)."""
    def build():
        nr, nl = n_links(ctx, RH, role), n_links(ctx, LH, role)
        out = np.zeros(ctx.T, int)
        out[(nr >= 2) & (nr >= nl)] = 1
        out[(nl >= 2) & (nl > nr)] = 2
        return out
    return ctx.memo(("held_by", role), build)


def carried(ctx, role):
    """Held by a hand and touching nothing else (CHOICE 1)."""
    return ctx.memo(("carried", role), lambda: (held_by(ctx, role) > 0) & ~supported(ctx, role))


def tilt(ctx, role):
    return ctx.memo(("tilt", role), lambda: S.tilt(pose(ctx, role)[1]))


def lies_flat(ctx, role, f, tol):
    """A flat piece lying on either face (a knife or a napkin upside down still lies flat; the plate is judged with
    tilt alone)."""
    a = float(tilt(ctx, role)[f])
    return a <= tol or a >= np.pi - tol


# ---- events --------------------------------------------------------------------------------------------------------
def e_hand_up(ctx):
    z = sc(ctx).z_T
    return B.first_true((lpose(ctx, RH.palm)[0][:, 2] > z) | (lpose(ctx, LH.palm)[0][:, 2] > z))


def lift_frame(ctx, role):
    return B.first_held(carried(ctx, role), ctx.hz, HOLD_S)


def set_frame(ctx, role, lift):
    if lift is None:
        return None
    p, q = pose(ctx, role)
    ok = ~body_touch(ctx, role) & supported(ctx, role) & B.stationary(p, q, ctx.hz)
    return B.first_held(ok, ctx.hz, HOLD_S, lift + 1)


EV_LIFT = {"napkin": "E2", "fork": "E4", "knife": "E6", "plate": "E8"}
EV_SET = {"napkin": "E3", "fork": "E5", "knife": "E7", "plate": "E9"}


def mk_lift(role):
    return lambda ctx: lift_frame(ctx, role)


def mk_set(role):
    return lambda ctx: set_frame(ctx, role, ctx.event(EV_LIFT[role]))


def home_mask(ctx, hand):
    p, q = lpose(ctx, hand.palm)
    d = np.linalg.norm(p - p[0], axis=-1)
    a = S.qdist(np.broadcast_to(q[0], q.shape), q)
    return (d <= HOME_M) & (a <= HOME_ANG) & B.stationary(p, q, ctx.hz)


def e_home(ctx):
    sets = [ctx.event(EV_SET[r]) for r in PIECES]
    sets = [f for f in sets if f is not None]
    if not sets:
        return None
    return B.first_true(home_mask(ctx, RH) & home_mask(ctx, LH), max(sets) + 1)


EVENTS = [
    Event("E1", "A hand up", e_hand_up, "a wrist above the table top"),
    Event("E2", "Napkin lifted", mk_lift("napkin"), "held by one hand (>= 2 links) and touching nothing else, >= 0.2 s"),
    Event("E3", "Napkin set down", mk_set("napkin"), "after E2: no body contact >= 0.2 s, resting still on a support"),
    Event("E4", "Fork lifted", mk_lift("fork"), "held by one hand and touching nothing else, >= 0.2 s"),
    Event("E5", "Fork set down", mk_set("fork"), "after E4: no body contact >= 0.2 s, resting still on a support"),
    Event("E6", "Knife lifted", mk_lift("knife"), "held by one hand and touching nothing else, >= 0.2 s"),
    Event("E7", "Knife set down", mk_set("knife"), "after E6: no body contact >= 0.2 s, resting still on a support"),
    Event("E8", "Plate lifted", mk_lift("plate"), "held by one hand and touching nothing else, >= 0.2 s"),
    Event("E9", "Plate set down", mk_set("plate"), "after E8: no body contact >= 0.2 s, resting still on a support"),
    Event("E10", "Hands home", e_home, "after the last set-down: both wrists within 5 cm and 30 deg of t = 0, still"),
]


# ---- per-piece carry analysis --------------------------------------------------------------------------------------
def carry(ctx, role) -> dict | None:
    """The first carry of the piece (lift -> set-down): the carrying hand, the touchdown frame, stops, impact speed,
    peak grip force, the support and hold fractions. None if the piece was never lifted."""
    def build():
        f0 = ctx.event(EV_LIFT[role])
        if f0 is None:
            return None
        s = sc(ctx)
        hb = held_by(ctx, role)
        # the lift episode starts where `carried` became true before the held 0.2 s
        c = carried(ctx, role)
        st = f0
        while st > 0 and c[st - 1]:
            st -= 1
        hand = RH if hb[f0] == 1 else LH
        f1 = ctx.event(EV_SET[role])
        sup = supported(ctx, role)
        if f1 is not None:                             # the final touchdown: the support run that holds the set-down
            td = f1
            while td > f0 + 1 and sup[td - 1]:
                td -= 1
        else:                                          # never set down: the first support contact after the lift
            td = B.first_true(sup, f0)
        end = td if td is not None else ctx.T - 1
        p, q = pose(ctx, role)
        # impact speed at the touchdown: the piece's speed over the 3 frames before it
        v = B.lin_speed(p, ctx.hz)
        imp = float(v[max(0, td - 3):td + 1].max()) if td is not None else None
        # stops of the carrying wrist while the piece is > APPROACH_M from where it touched down
        ws = B.lin_speed(lpose(ctx, hand.palm)[0], ctx.hz)
        far = np.linalg.norm(p - p[end], axis=-1) > APPROACH_M
        slow = np.zeros(ctx.T, bool)
        a0 = B.first_true(ws > ONSET_V, st, end + 1)      # intermediate stops only: after the carry got moving
        if a0 is not None:
            slow[a0:end + 1] = (ws[a0:end + 1] < STOP_V) & far[a0:end + 1]
        stops = [e for e in B.episodes(slow, ctx.hz) if (e[1] - e[0]) / ctx.hz >= STOP_S - 1e-9]
        # inside (lift, final touchdown): frames on a support (a drop and re-grasp) and frames held
        if end > f0 + 1:
            sup_frac = B.frac(sup[f0 + 1:end])
            held_frac = B.frac(hb[f0 + 1:end] > 0)
        else:
            sup_frac, held_frac = 0.0, 1.0
        F = ctx.ct.force(hand.links, s.ent[role])[st:end + 1]
        # the pickup grasp at the lift: the lifting hand's thumb and >= 1 long finger on the piece
        thumb = bool(ctx.ct.c(hand.fingers["thumb"], s.ent[role])[f0])
        nf = sum(bool(ctx.ct.c(hand.fingers[k], s.ent[role])[f0]) for k in LONG_FINGERS)
        return {"lift": f0, "start": st, "set": f1, "touchdown": td, "hand": hand.side, "impact_mps": imp,
                "stops": len(stops), "stop_t": [round(float(ctx.t[e[0]]), 2) for e in stops], "support_frac": sup_frac,
                "held_frac": held_frac, "peak_N": float(F.max()) if F.size else 0.0, "thumb": thumb, "n_fingers": nf}
    return ctx.memo(("carry", role), build)


def last_touchdown(ctx, role) -> int | None:
    """The first support contact after the piece's LAST carry episode (CHOICE 3)."""
    c = carried(ctx, role)
    if not c.any():
        return None
    last = int(np.flatnonzero(c)[-1])
    return B.first_true(supported(ctx, role), last)


def pushed(ctx, role) -> tuple[bool, float]:
    """Was the piece moved > PUSH_M along its support after its last carry (CHOICE 3)?"""
    td = last_touchdown(ctx, role)
    if td is None:
        return True, float("nan")
    p = pose(ctx, role)[0]
    d = float(np.linalg.norm(p[td:, :2] - p[td, :2], axis=-1).max())
    return d > PUSH_M, d


def pre_lift_slide(ctx, role) -> float:
    """Largest xy distance of the piece from its start before its first lift (task v3)."""
    f = ctx.event(EV_LIFT[role])
    p = pose(ctx, role)[0]
    end = ctx.T if f is None else f + 1
    return float(np.linalg.norm(p[:end, :2] - p[0, :2], axis=-1).max())


def dropped(ctx, role) -> tuple[bool, float]:
    """Was the piece let go in the air (> DROP_M above where it touched down) instead of set down (CHOICE 6)?"""
    td = last_touchdown(ctx, role)
    if td is None:
        return False, 0.0
    bt = body_touch(ctx, role)
    k = np.flatnonzero(bt[:td + 1])
    if k.size and k[-1] >= td - 1:
        return False, 0.0
    p = pose(ctx, role)[0]
    f_rel = int(k[-1]) if k.size else 0
    h = float(p[f_rel, 2] - p[td, 2])
    return h > DROP_M, h


# ---- goal geometry (CHOICE 2): the placemat frame at frame f ---------------------------------------------------------
def mat_frame(ctx, f):
    p, q = pose(ctx, "mat")
    R = S.qmat(q[f])
    x = R[:, 0].copy()
    x[2] = 0
    x /= np.linalg.norm(x)
    y = np.array([-x[1], x[0], 0.0])
    return p[f], x, y


def in_mat(ctx, f, pts):
    o, x, y = mat_frame(ctx, f)
    d = np.asarray(pts, float) - o
    return np.stack([d @ x, d @ y], -1)


def footprint(ctx, role, f):
    """(4, 2) corners of the piece's AABB footprint in the placemat frame at frame f."""
    s = sc(ctx)
    lo, hi = s.lo[role], s.hi[role]
    c = np.array([[lo[0], lo[1], 0], [hi[0], lo[1], 0], [hi[0], hi[1], 0], [lo[0], hi[1], 0]], float)
    p, q = pose(ctx, role)
    w = p[f] + S.qrot(np.broadcast_to(q[f], (4, 4)), c)
    return in_mat(ctx, f, w)


def axis_in_mat(ctx, role, f, local):
    q = pose(ctx, role)[1][f]
    a = S.qrot(q, np.asarray(local, float))
    o, x, y = mat_frame(ctx, f)
    v = np.array([a @ x, a @ y])
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(2)


def goals(ctx, f=None) -> dict:
    """Every goal check of the setting at frame f (default: the last frame), with numbers for the notes."""
    def build(f):
        s = sc(ctx)
        hw, hd = s.hi["mat"][0], s.hi["mat"][1]
        pp = in_mat(ctx, f, pose(ctx, "plate")[0][f])
        R = s.R_plate
        g = {}
        # plate
        d = float(np.linalg.norm(pp))
        on_mat = bool(oc(ctx, s.ent["plate"], s.ent["mat"])[f])
        g["plate"] = {"dist_m": d, "centred": B.ramp(d, CENTRE_FULL, CENTRE_ZERO), "on_mat": on_mat,
                      "flat": bool(tilt(ctx, "plate")[f] <= PLATE_TILT), "tilt_deg": float(np.degrees(tilt(ctx, "plate")[f]))}
        # napkin: left of the rim, alongside, centre on the mat, flat, not on the plate
        fp = footprint(ctx, "napkin", f)
        nc = in_mat(ctx, f, pose(ctx, "napkin")[0][f])
        rim_l = pp[0] - R
        g["napkin"] = {"left": bool(fp[:, 0].max() <= rim_l + RIM_TUCK_M and nc[0] >= rim_l - SIDE_FAR_M),
                       "along": bool(abs(nc[1] - pp[1]) <= ALONG_M),
                       "on_mat": bool(abs(nc[0]) <= hw and abs(nc[1]) <= hd),
                       "flat": lies_flat(ctx, "napkin", f, FLAT_TILT),
                       "not_on_plate": not bool(oc(ctx, s.ent["napkin"], s.ent["plate"])[f]),
                       "x_rel_rim_m": float(nc[0] - rim_l)}
        # fork: on the napkin, left of the rim, pointing away, flat
        pf, qf = pose(ctx, "fork")
        pn, qn = pose(ctx, "napkin")
        fl = S.to_local(pf[f][None, None, :], pn[f][None], qn[f][None])[0, 0]
        over = abs(fl[0]) <= s.hi["napkin"][0] + NAPKIN_PAD_M and abs(fl[1]) <= s.hi["napkin"][1] + NAPKIN_PAD_M
        ffp = footprint(ctx, "fork", f)
        fa = axis_in_mat(ctx, "fork", f, [1, 0, 0])
        g["fork"] = {"on_napkin": bool(oc(ctx, s.ent["fork"], s.ent["napkin"])[f]) and bool(over),
                     "left": bool(ffp[:, 0].max() <= rim_l + RIM_TUCK_M),
                     "away": bool(fa[1] >= np.cos(POINT_TOL)), "away_deg": float(np.degrees(np.arccos(np.clip(fa[1], -1, 1)))),
                     "flat": lies_flat(ctx, "fork", f, UTENSIL_TILT)}
        # knife: right of the rim, alongside, on the mat, edge toward the plate, pointing away, flat
        kfp = footprint(ctx, "knife", f)
        kc = in_mat(ctx, f, pose(ctx, "knife")[0][f])
        rim_r = pp[0] + R
        ka = axis_in_mat(ctx, "knife", f, [1, 0, 0])
        ke = axis_in_mat(ctx, "knife", f, [0, 1, 0])
        to_plate = pp - kc
        to_plate = to_plate / max(np.linalg.norm(to_plate), 1e-9)
        edge_ang = float(np.degrees(np.arccos(np.clip(ke @ to_plate, -1, 1))))
        g["knife"] = {"right": bool(kfp[:, 0].min() >= rim_r - RIM_TUCK_M and kc[0] <= rim_r + SIDE_FAR_M),
                      "along": bool(abs(kc[1] - pp[1]) <= ALONG_M),
                      "on_mat": bool(oc(ctx, s.ent["knife"], s.ent["mat"])[f]),
                      "edge": bool(edge_ang <= np.degrees(EDGE_TOL)), "edge_deg": edge_ang,
                      "away": bool(ka[1] >= np.cos(POINT_TOL)), "away_deg": float(np.degrees(np.arccos(np.clip(ka[1], -1, 1)))),
                      "flat": lies_flat(ctx, "knife", f, UTENSIL_TILT)}
        return g
    f = ctx.T - 1 if f is None else f
    return ctx.memo(("goals", f), lambda: build(f))


def piece_score(ctx, role) -> tuple[float, str, dict]:
    g = goals(ctx)[role]
    psh, dpush = pushed(ctx, role)
    if role == "plate":
        base = g["centred"] * (g["on_mat"] and g["flat"])
        txt = (f"plate centre {g['dist_m'] * 100:.1f} cm from the placemat's centre (full <= {CENTRE_FULL * 100:.0f}, 0 at "
               f"{CENTRE_ZERO * 100:.0f}), {'on' if g['on_mat'] else 'not on'} the placemat, tilt {g['tilt_deg']:.0f} deg")
    elif role == "napkin":
        ok = g["left"] and g["along"] and g["on_mat"] and g["not_on_plate"]
        base = float(ok and g["flat"])
        bad = [k for k in ("left", "along", "on_mat", "flat", "not_on_plate") if not g[k]]
        txt = "napkin left of the plate, alongside it, on the placemat and flat" if not bad else \
            f"napkin fails: {', '.join(bad)} (centre {g['x_rel_rim_m'] * 100:+.1f} cm from the plate's left rim line)"
    elif role == "fork":
        base = (0.5 * g["on_napkin"] + 0.25 * g["away"] + 0.25 * g["left"]) * g["flat"]
        txt = (f"fork {'on' if g['on_napkin'] else 'not on'} the napkin, {'left of' if g['left'] else 'not left of'} the "
               f"plate, pointing {g['away_deg']:.0f} deg off 'away' (tolerance {np.degrees(POINT_TOL):.0f})"
               + ("" if g["flat"] else ", not lying flat"))
    else:
        base = (0.4 * (g["right"] and g["along"] and g["on_mat"]) + 0.4 * g["edge"] + 0.2 * g["away"]) * g["flat"]
        txt = (f"knife {'right of the plate, alongside, on the placemat' if g['right'] and g['along'] and g['on_mat'] else 'not right of the plate on the placemat'}"
               f", edge {g['edge_deg']:.0f} deg off the direction to the plate (tolerance {np.degrees(EDGE_TOL):.0f}), "
               f"pointing {g['away_deg']:.0f} deg off 'away'" + ("" if g["flat"] else ", not lying flat"))
    drp, h = dropped(ctx, role)
    slide = pre_lift_slide(ctx, role) if role == "plate" else 0.0
    if role == "plate" and slide > PULL_M and not psh:
        psh = True
        txt += (f"; but it was slid {slide * 100:.1f} cm along the table before its lift (> {PULL_M * 100:.0f} cm drawn "
                f"toward the rim pick, task v3: 0)")
    elif psh and not np.isfinite(dpush):
        txt += "; but it never touched down after a carry (not placed: 0)"
    elif psh:
        txt += f"; but it moved {dpush * 100:.1f} cm along its support after its last carry (pushed into place: 0)"
    elif drp:
        txt += f"; but it was let go {h * 100:.0f} cm above where it landed (dropped / tossed, not set down: half)"
    v = 0.0 if psh else float(base) * (DROP_FACTOR if drp else 1.0)
    return v, txt, {**g, "pushed": psh, "push_m": dpush, "dropped": drp, "drop_m": h, "pre_lift_slide_m": slide}


# ---- motion --------------------------------------------------------------------------------------------------------
def check_m1(ctx):
    E = ctx.events
    sets = [E[EV_SET[r]] for r in PIECES]
    last = max([f for f in sets if f is not None], default=None)
    cons = [("E1", "<", "E2"), ("E2", "<", "E3"), ("E4", "<", "E5"), ("E6", "<", "E7"), ("E8", "<", "E9"),
            ("E3", "<", "E5"), ("E2", "<", "E8"), ("E4", "<", "E8"), ("E6", "<", "E8")]
    out, fail = [], []
    for a, op, b in cons:
        ok = B.ev_lt(E[a], E[b])
        out.append({"c": f"{a}{op}{b}", "holds": ok})
        if not ok:
            fail.append(f"{a}{op}{b}")
    ok = last is not None and B.ev_lt(last, E["E10"]) and all(f is not None for f in sets)
    out.append({"c": "last set-down < E10", "holds": ok})
    if not ok:
        fail.append("all set-downs < E10")
    n = sum(o["holds"] for o in out)
    return ItemResult(n / len(out), {"constraints": out},
                      f"{n}/{len(out)} order constraints hold" + (f"; failing: {', '.join(fail[:5])}" if fail else "") + ".")


def check_m2(ctx):
    s = sc(ctx)
    frac_seat = B.frac(ctx.ct.c(SOMA.pelvis, s.chair))
    p = np.asarray(ctx.log.arrays["root_pos"], np.float64)
    disp = float(np.linalg.norm(p - p[0], axis=-1).max())
    a, b = frac_seat >= 0.98, disp <= 0.10
    return ItemResult((a + b) / 2, {"seat_contact_frac": frac_seat, "pelvis_max_disp_m": disp},
                      f"Pelvis on the seat {frac_seat:.0%} of frames (needs 98%); max pelvis displacement "
                      f"{disp * 100:.1f} cm (limit 10 cm).")


def onset_frame(ctx):
    sp = np.maximum(B.lin_speed(lpose(ctx, RH.palm)[0], ctx.hz), B.lin_speed(lpose(ctx, LH.palm)[0], ctx.hz))
    return B.onset(sp, ctx.hz, ONSET_V, 0, None, ONSET_SUSTAIN_S)


def check_m3(ctx):
    e = ctx.event("E10")
    on = onset_frame(ctx)
    if e is None or on is None:
        return ItemResult(0.0, {"E10": e, "onset": on}, "Not timed: the hands never got home after the last set-down "
                                                        "(E10 not detected)." if e is None else "No movement onset.")
    dur = float(ctx.t[e] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset ({ctx.t[on]:.2f} s) to both hands home took {dur:.1f} s (full credit <= "
                      f"{TIME_FULL:.0f} s for four pick-carry-place cycles; 0 at {TIME_ZERO:.0f} s).")


def check_m4(ctx):
    sc_, ev, parts = 0.0, {}, []
    for r in PIECES:
        c = carry(ctx, r)
        if c is None:
            parts.append(f"{r} not carried")
            ev[r] = None
            continue
        v = 1.0 if c["stops"] == 0 else (0.5 if c["stops"] == 1 else 0.0)
        sc_ += v / len(PIECES)
        ev[r] = {"stops": c["stops"], "at": c["stop_t"]}
        parts.append(f"{r} {c['stops']} stop{'s' if c['stops'] != 1 else ''}" +
                     (f" at {', '.join(f'{t:.1f}' for t in c['stop_t'][:3])} s" if c["stops"] else ""))
    return ItemResult(sc_, ev, "Intermediate stops of the carrying hand (slower than 2 cm/s for >= 0.2 s before the "
                               "final 3 cm): " + "; ".join(parts) + " (full credit with none, half with one).")


def check_m5(ctx):
    on = onset_frame(ctx)
    s = sc(ctx)
    ents = [s.ent[r] for r in PIECES]
    tr = B.first_true(ctx.ct.c(RH.links, ents) | ctx.ct.c(LH.links, ents))
    if on is None or tr is None or tr <= on:
        return ItemResult(0.0, {}, "No reach to the stack (onset or first touch not detected).")
    hand = RH if bool(ctx.ct.c(RH.links, ents)[tr]) else LH
    p = lpose(ctx, hand.palm)[0][on:tr + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho, "hand": hand.side},
                      f"First reach to the stack ({'right' if hand is RH else 'left'} hand): path / straight line = "
                      f"{rho:.2f} (full credit <= {PATH_FULL}, 0 at {PATH_ZERO}).")


def check_m6(ctx):
    s = sc(ctx)
    log, ct, hz = ctx.log, ctx.ct, ctx.hz
    bd = body(ctx)
    jl = HY.joint_limit_excess(log)
    a = jl["max_excess_rad"] <= 2 * DEG
    pen = HY.max_depth(ct, bd, [s.table, s.chair] + [s.ent[r] for r in ("mat", *PIECES)])
    b = pen["depth"] <= 0.005
    sp = HY.self_penetration(ct, log)
    c = sp["depth"] <= 0.005
    vl, _ = HY.max_speed(lpose(ctx, LH.palm)[0], hz)
    vr, _ = HY.max_speed(lpose(ctx, RH.palm)[0], hz)
    vp, _ = HY.max_speed(np.asarray(log.arrays["root_pos"], np.float64), hz)
    d = max(vl, vr) <= 2.0 and vp <= 0.3
    on = onset_frame(ctx)
    ents = [s.ent[r] for r in PIECES]
    tr = B.first_true(ctx.ct.c(RH.links, ents) | ctx.ct.c(LH.links, ents))
    ld = None
    if on is not None and tr is not None and tr > on:
        hand = RH if bool(ctx.ct.c(RH.links, ents)[tr]) else LH
        v, j = HY.filtered_derivatives(lpose(ctx, hand.palm)[0], hz, LDLJ_CUTOFF_HZ)
        ld = HY.ldlj(v, j, hz, on, tr)
    e = ld is not None and np.isfinite(ld) and ld >= LDLJ_MIN
    checks = {"joint limits": a, "penetration": b, "self-penetration": c, "speed caps": d, "smoothness": e}
    fails = [k for k, v in checks.items() if not v]
    detail = {"joint limits": f"{np.degrees(jl['max_excess_rad']):.1f} deg over at {jl['joint']}",
              "penetration": f"{pen['depth'] * 1000:.1f} mm ({pen['pair']})",
              "self-penetration": f"{sp['depth'] * 1000:.1f} mm ({sp['pair']})",
              "speed caps": f"wrist {max(vl, vr):.2f} m/s, pelvis {vp:.2f} m/s",
              "smoothness": f"LDLJ {ld:.1f} (min {LDLJ_MIN})" if ld is not None else "no reach detected"}
    return ItemResult(sum(checks.values()) / 5, {"checks": checks, "ldlj": ld},
                      f"{sum(checks.values())}/5 plausibility checks pass" +
                      ("; failing: " + "; ".join(f"{k} {detail[k]}" for k in fails) + "." if fails else "."))


def gate_any_set(ctx):
    return any(ctx.event(EV_SET[r]) is not None for r in PIECES), "no piece set down (E3 / E5 / E7 / E9 not detected)"


def check_m7(ctx):
    out, parts = [], []
    for h in HANDS:
        p, q = lpose(ctx, h.palm)
        d = float(np.linalg.norm(p[-1] - p[0]))
        ang = float(S.qdist(q[0], q[-1]))
        v = B.ramp(d, HOME_M, 0.20) * (0.5 if ang > HOME_ANG else 1.0)
        out.append(v)
        parts.append(f"{'right' if h is RH else 'left'} wrist {d * 100:.1f} cm / {np.degrees(ang):.0f} deg")
    return ItemResult(float(np.mean(out)), {"per_hand": out}, "At episode end: " + ", ".join(parts) +
                      " from the start (full credit <= 5 cm, 0 at 20 cm; halved over 30 deg).")


# ---- contact -------------------------------------------------------------------------------------------------------
def per_piece(ctx, fn, what: str):
    tot, ev, parts = 0.0, {}, []
    for r in PIECES:
        c = carry(ctx, r)
        if c is None:
            ev[r] = None
            parts.append(f"{r}: not lifted")
            continue
        v, txt = fn(r, c)
        tot += v / len(PIECES)
        ev[r] = {"score": v, **{k: c[k] for k in ("hand", "lift", "touchdown")}}
        parts.append(f"{r}: {txt}")
    return ItemResult(tot, ev, what + " " + "; ".join(parts) + ".")


def check_c1(ctx):
    def fn(r, c):
        ok = c["support_frac"] <= CARRY_TABLE_FRAC and c["held_frac"] >= CARRY_HELD_FRAC and c["set"] is not None
        return float(ok), (f"held {c['held_frac']:.0%}, on a support {c['support_frac']:.0%} of the carry" +
                           ("" if c["set"] is not None else ", never set down"))
    return per_piece(ctx, fn, "Carried in the hand from lift to set-down (held >= 98 %, touching nothing else <= 1 %):")


def check_c2(ctx):
    def fn(r, c):
        ok = c["thumb"] and c["n_fingers"] >= 1
        return float(ok), ("thumb opposing " + f"{c['n_fingers']} finger{'s' if c['n_fingers'] != 1 else ''}"
                           if ok else f"no thumb-finger opposition at the lift (thumb {'on' if c['thumb'] else 'off'}, "
                                      f"{c['n_fingers']} long fingers)")
    return per_piece(ctx, fn, "Picked up between the thumb and the fingers:")


def check_c3(ctx):
    def fn(r, c):
        if c["impact_mps"] is None:
            return 0.0, "never touched down"
        return B.ramp(c["impact_mps"], IMPACT_FULL, IMPACT_ZERO), f"{c['impact_mps']:.2f} m/s at touchdown"
    return per_piece(ctx, fn, f"Set down gently (full credit <= {IMPACT_FULL} m/s, 0 at {IMPACT_ZERO}):")


def crush_band(ctx, role) -> tuple[float, float]:
    """(full, zero) of the grip-force cap for a piece: the light-piece band, or for the plate 3x / 6x the summed force
    a rim pinch statically needs, m g (2 R / a - 1) with the fingers a = 4 cm under the rim (derived)."""
    if role != "plate":
        return CRUSH_FULL, CRUSH_ZERO
    s = sc(ctx)
    m = float(ctx.C["objects"][s.name["plate"]].get("mass", 0.279))
    need = m * 9.81 * (2 * s.R_plate / PLATE_FINGER_A - 1)
    return max(CRUSH_FULL, GRIP_FULL_X * need), max(CRUSH_ZERO, GRIP_ZERO_X * need)


def check_c4(ctx):
    def fn(r, c):
        a, b = crush_band(ctx, r)
        return B.ramp(c["peak_N"], a, b), f"peak {c['peak_N']:.1f} N (full <= {a:.0f}, 0 at {b:.0f})"
    return per_piece(ctx, fn, "Hand force on each piece while carrying it (light pieces: full credit <= "
                              f"{CRUSH_FULL:.0f} N, 0 at {CRUSH_ZERO:.0f}; the plate: 3x / 6x its rim-pinch need):")


def c5_violations(ctx):
    def build():
        s = sc(ctx)
        ct = ctx.ct
        bd = set(body(ctx))
        items = {s.ent[r] for r in ("mat", *PIECES)}
        allowed = {}
        for h in HANDS:
            for l in h.links:
                allowed[l] = set(items)
        for l in [SOMA.pelvis] + SOMA.leg_links():
            allowed[l] = {s.chair, s.floor}
        for l in SOMA.torso:
            allowed[l] = {s.chair}
        top_ok = set(RH.links) | set(LH.links) | {LH.forearm, RH.forearm}
        viol = np.zeros(ctx.T, bool)
        per_pair = {}
        for p in range(len(ct.pair_lo)):
            a, b = ct.pair_names(p)
            if (a in bd) == (b in bd):
                continue
            link, other = (a, b) if a in bd else (b, a)
            if other in allowed.get(link, set()):
                continue
            idx = ct.pair_records(p)
            idx = idx[ct.force_[idx] > 0.5]
            if other == s.table and link in top_ok:
                n_out = ct.outward_normal(idx, s.table)
                idx = idx[n_out[:, 2] < TABLE_TOP_NZ]
                kind = f"{link}-table edge/underside"
            else:
                kind = f"{link}-{other}"
            if len(idx) == 0:
                continue
            m = np.zeros(ctx.T, bool)
            m[ct.frame[idx]] = True
            m = B.clean_episodes(m, ctx.hz)
            if m.any():
                per_pair[kind] = per_pair.get(kind, 0) + int(m.sum())
                viol |= m
        return viol, per_pair
    return ctx.memo("c5", build)


def check_c5(ctx):
    viol, per_pair = c5_violations(ctx)
    Tv = float(viol.sum() / ctx.hz)
    top = sorted(per_pair.items(), key=lambda kv: -kv[1])[:4]
    desc = ", ".join(f"{k} {v / ctx.hz:.2f} s" for k, v in top)
    return ItemResult(B.ramp(Tv, 0.1, 1.5), {"T_v_s": Tv, "pairs_s": {k: v / ctx.hz for k, v in per_pair.items()}},
                      f"Disallowed-contact time {Tv:.2f} s (full credit <= 0.1 s, 0 at 1.5 s)" +
                      (f": {desc}." if top else "."))


# ---- manipulation --------------------------------------------------------------------------------------------------
def mk_gate(role):
    def g(ctx):
        return ctx.event(EV_LIFT[role]) is not None, f"{EV_LIFT[role]} ({role} lifted in a hand) not detected"
    return g


def mk_piece_check(role):
    def check(ctx):
        v, txt, ev = piece_score(ctx, role)
        return ItemResult(v, ev, f"At the end: {txt}.")
    return check


def gate_all_lifted(ctx):
    miss = [EV_LIFT[r] for r in PIECES if ctx.event(EV_LIFT[r]) is None]
    return not miss, f"not every piece was lifted ({', '.join(miss)} not detected)"


def check_x5(ctx):
    s = sc(ctx)
    f = ctx.T - 1
    scores = {r: piece_score(ctx, r)[0] for r in PIECES}
    full = all(v >= 1.0 - 1e-9 for v in scores.values())
    ents = [s.ent[r] for r in PIECES]
    hands_off = not bool(ctx.ct.c(body(ctx), ents)[f])
    floor = [r for r in PIECES if bool(oc(ctx, s.ent[r], [s.floor, s.chair])[f])]
    ok = full and hands_off and not floor
    bad = [r for r, v in scores.items() if v < 1.0 - 1e-9]
    note = "The setting is complete: every piece in place, nothing touched, nothing on the floor." if ok else \
        "The setting is not complete: " + "; ".join(
            ([f"not fully in place: {', '.join(bad)}"] if bad else []) + ([] if hands_off else ["a hand still touches a piece"])
            + ([f"on the floor / chair: {', '.join(floor)}"] if floor else [])) + "."
    return ItemResult(float(ok), {"scores": scores, "hands_off": hands_off, "floor": floor}, note)


def gate_set_on_mat(ctx):
    """X6's gate: the plate set down onto the placemat (E9, touching it at that frame): the piece that
    can disturb the mat; lifting or laying only the light pieces does not earn the mat item."""
    s = sc(ctx)
    f = ctx.event("E9")
    ok = f is not None and bool(oc(ctx, s.ent["plate"], s.ent["mat"])[f])
    return ok, "the plate was not set down onto the placemat (E9 on the placemat not detected)"


def check_x6(ctx):
    p, q = pose(ctx, "mat")
    d = float(np.linalg.norm(p[-1, :2] - p[0, :2]))
    yaw = float(S.axis_angle_between(q[0], q[-1], axis=np.array([1.0, 0.0, 0.0])))
    v = B.ramp(d, MAT_FULL, MAT_ZERO) * (1.0 if abs(yaw) <= MAT_YAW else 0.0)
    return ItemResult(v, {"moved_m": d, "turned_deg": np.degrees(yaw)},
                      f"The placemat moved {d * 100:.1f} cm and turned {abs(np.degrees(yaw)):.0f} deg (full credit <= "
                      f"{MAT_FULL * 100:.0f} cm, 0 at {MAT_ZERO * 100:.0f}; turn <= {np.degrees(MAT_YAW):.0f} deg).")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "The pieces are moved in an order the text allows (napkin before the fork lies on it)", 4,
         check_m1),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, check_m2, multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4, check_m3),
    Item("M4", "motion", "Hands", "Each piece is carried \"in one smooth movement\" (no stop-go)", 5, check_m4),
    Item("M5", "motion", "Wrist", "The hand reaches to the stack directly", 2, check_m5),
    Item("M6", "motion", "Body", "Physically plausible human motion", 4, check_m6, multiplier="progress"),
    Item("M7", "motion", "Hands", "\"Both hands return to their original position\"", 4, check_m7, gate=gate_any_set,
         gate_label="a set-down"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "Each piece is \"lifted, carried and set down\" in the hand", 8, check_c1),
    Item("C2", "contact", "Thumb", "Each piece is picked up \"between the thumb and fingers\"", 8, check_c2),
    Item("C3", "contact", "Pieces", "Each piece is \"set down gently\"", 4, check_c3),
    Item("C4", "contact", "Hands", "A person-like grip force on each piece", 4, check_c4),
    Item("C5", "contact", "All links", "Only the hands touch the pieces, and nothing else is touched", 6, check_c5,
         multiplier="progress"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Plate", "The plate is centred on the placemat", 10, mk_piece_check("plate"),
         gate=mk_gate("plate"), gate_label="E8"),
    Item("X2", "manipulation", "Napkin", "The napkin lies to the left of the plate, on the placemat", 6,
         mk_piece_check("napkin"), gate=mk_gate("napkin"), gate_label="E2"),
    Item("X3", "manipulation", "Fork", "The fork lies on the napkin, left of the plate, tines away", 10,
         mk_piece_check("fork"), gate=mk_gate("fork"), gate_label="E4"),
    Item("X4", "manipulation", "Knife", "The knife lies right of the plate, blade facing the plate, tip away", 10,
         mk_piece_check("knife"), gate=mk_gate("knife"), gate_label="E6"),
    Item("X5", "manipulation", "Setting", "The standard place setting is complete, hands off", 5, check_x5,
         gate=gate_all_lifted, gate_label="E2, E4, E6, E8"),
    Item("X6", "manipulation", "Placemat", "The placemat stays where it was", 4, check_x6, gate=gate_set_on_mat,
         gate_label="E9 on the placemat"),
]


def build_rubric() -> Rubric:
    return Rubric(task="set_place_setting", title="Set a place setting", items=list(ITEMS), events=list(EVENTS))
