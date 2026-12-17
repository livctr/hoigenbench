"""tv_remote rubric (2026-11-14): tasks/tv_remote/source/rubric.md implemented on simulation logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Scene numbers (table, remote dimensions, button contact point, IR
window, TV receiver, pointing cone) are read from log.constants; the thresholds below are labelled
calibrated / derived / chosen in source/rubric.md (table "Thresholds"). Judgment calls are marked  # CHOICE:  and
summarised here (the numbering matches source/rubric.md section 6):
  1. The rubric does not trust the TV's own state alone: "TV on" (E6) needs the logged power state to rise at a press
     that the rubric re-checks from the log: pressed by a right-hand link with nothing else on the button, the remote
     held by the right hand's fingers and lifted off the table, and the remote's front axis within the pointing cone
     of the receiver (recomputed from the logged poses and the constants). A TV that came on any other way scores 0.
  2. A "press" is a new contact closure of the button (log extra <remote>_presses increments; fallbacks: the
     closed flag's rising edges, then the depression crossing the contact point). One press per closure, however
     long it is held; an impact rebound inside the remote's 30 ms debounce is not a second press.
  3. Who pressed: the body links and the other entities touching the button in the 0.15 s before the closure. The
     presser is the right-hand link with the largest summed force there.
  4. The thumb is scored by C2, not required by E5 / E6: an index-finger press still turns the TV on (X3), so the
     success criterion does not hinge on the grasp detail (lesson 5: cliff edges are chosen, not inherited).
  5. E7 (set-down) is searched after the last valid press (or 0.5 s after the lift if there is none), so putting the
     remote back is scored even when the TV never came on.
  6. Allowed contacts (C5): right-hand links on the remote, its button and the table TOP; forearms on the table top;
     pelvis / legs on the chair and floor; torso on the chair. The left hand touches nothing but the body.
  TV-1 (2026-11-14; source/rubric.md "CHOICE TV-1"): the
     events E2 / E3 / E4 / E5 use a grip-agnostic right-hand hold r_hold (a right thumb link and >= 1 right long finger
     touching the remote, their contact points on opposite sides of its centre (0, 0, H/2): the offsets from the centre
     have a negative dot product; no height rule) instead of the slab grip. C1 keeps judging the slab grip as manner:
     2 points for the slab grip held >= 0.2 s before E3, 5 for the miss fraction over [E3, E7].
  TV-1a (2026-11-14): r_hold's "opposite
     sides" also needs OPPOSING surface normals: the remote's outward surface normals at the thumb's and the finger's
     contact points (rounded-box geometry from the constants) must satisfy n_t . n_f <= HOLD_NORMAL_DOT (cos 100 deg).
     Two contacts on the same face never count; an end-to-end pinch does.
  TV-2 (same decision): X2's "the remote touches the table <= 1 % of (E3, E7)" excludes the remote's own final
     touchdown before E7 (the trailing run of table contact, on frames within 1 cm of where it is set down); a remote
     dragged along the table while held still loses it.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import LONG_FINGERS, SOMA
from hoigenbench.rubric.contacts import ffill_points

DEG = np.pi / 180
LH, RH = SOMA.hand("L"), SOMA.hand("R")

# ---- thresholds (source/rubric.md, "Thresholds") ------------------------------------------------------------------
HOLD_S = 0.2                 # chosen (as drink_water): a predicate "held" for >= 0.2 s
LIFT_M = 0.03                # chosen (as drink_water E4): the remote's base >= z_T + 3 cm
PRESS_LIFT_M = 0.02          # chosen: at a press the remote's base is >= 2 cm over the table, no table contact
AIM_HOLD_S = 0.3             # chosen: E4 "aimed" held >= 0.3 s
AIM_FULL = 20 * DEG          # chosen: M3 full credit for the front axis within 20 deg of the receiver line
AIM_TOL = 2 * DEG            # CHOICE 1: E6's re-check allows 2 deg over the cone (the TV decides at the 2 ms physics
                             # step of the closure, the log samples at 60 Hz: up to 17 ms later)
STEADY_S = 0.25              # chosen: the 0.25 s before the press ...
STEADY_ANG = 10 * DEG        # ... the front axis moves <= 10 deg
STEADY_POS = 0.03            # ... and the remote <= 3 cm
PRESS_WIN_S = 0.15           # chosen: who touches the button in the 0.15 s before the closure (a key tap ~0.22 s)
FORCE_WIN_S = 0.3            # chosen: peak press force over +-0.3 s around the closure
FORCE_FULL, FORCE_ZERO = 8.0, 20.0     # derived (full: 1.8 N x 2.5-3.9 Armstrong 1994, <= 4.4x Jindrich 2004) / chosen
TIME_FULL, TIME_ZERO = 10.0, 20.0      # derived (Alt Murphy 2006 drinking task 6.84 +- 1.00 s: mean + 3 SD) / chosen
HOME_M, HOME_ANG = 0.05, 30 * DEG      # chosen (as drink_water)
LEFT_FULL, LEFT_ZERO = 0.05, 0.15      # chosen: left palm displacement from its start
SET_TILT = 15 * DEG          # chosen: "buttons facing up" = the remote's z axis within 15 deg of vertical
EDGE_M = 0.03                # chosen (as drink_water X4)
END_NEAR_M = 0.15            # chosen: the remote ends within 15 cm of its start (back where it was, within reach)
ONSET_V, ONSET_SUSTAIN_S = 0.05, 0.1   # chosen (as drink_water M6)
LDLJ_MIN, LDLJ_CUTOFF_HZ = -9.0, 8.0   # placeholder (as drink_water CHOICE 7)
TABLE_TOP_NZ = np.cos(45 * DEG)
OBJ_TOUCH_N = 0.01           # object-object / object-furniture contacts (drink_water CHOICE 10)
GRIP_THUMB_Z = 0.75          # chosen (rubric.md s.5): slab grip, the thumb touches at >= 75 % of the remote's height
HOLD_NORMAL_DOT = np.cos(100 * DEG)   # chosen (CHOICE TV-1a): opposing normals, >= 100 deg apart: 10 deg of margin over
                                     # orthogonal (a thumb on top with a finger mid-side cannot squeeze) against contact-
                                     # point noise; the lateral pinch (~130 deg) and the slab / end pinches (~135-180) pass
SETTLE_XY_M = 0.01           # chosen (CHOICE TV-2): touchdown frames within 1 cm of the set-down spot are its settling
GRIP_FINGER_Z = 0.50         # chosen (rubric.md s.5): ... and >= 2 long fingers touch at <= 50 % (lower sides / underside)


# ---- scene constants ----------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        tab = C["table"]
        self.z_T = float(tab["z_top"])
        self.poly = np.asarray(tab["polygon"], dtype=np.float64)
        self.table = tab.get("entity", "table")
        self.chair = C.get("chair", {}).get("entity", "chair")
        self.floor = "floor"
        obj = C["objects"]
        rname = next(k for k, v in obj.items() if v.get("kind") == "remote")
        tname = next(k for k, v in obj.items() if v.get("kind") == "tv")
        self.rc, self.tc = obj[rname], obj[tname]
        self.remote, self.tv = rname, tname                      # logged object names
        self.e_remote = self.rc.get("entity", rname)
        self.e_button = self.rc["button"]["entity"]
        self.e_tv = self.tc.get("entity", tname)
        self.H = float(self.rc["height"])
        self.L = float(self.rc.get("length", 0.170))
        self.W = float(self.rc.get("width", 0.047))
        self.R_edge = float(self.rc.get("edge_radius", 0.0))
        self.S2 = float(self.rc["button"]["S2"])
        self.S_rel = float(self.rc["button"]["release"])
        self.ir_o = np.asarray(self.rc["ir"]["origin"], float)
        self.ir_a = np.asarray(self.rc["ir"]["axis"], float)
        self.rx_p = np.asarray(self.tc["receiver"]["point"], float)
        self.rx_n = np.asarray(self.tc["receiver"]["normal"], float)
        self.cone = float(self.tc["cone_deg"]) * DEG
        self.rx_cone = float(self.tc["rx_cone_deg"]) * DEG
        self.range = float(self.tc["range_m"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def pose(ctx, name):
    return ctx.memo(("pose", name), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.obj_pose(name)))


def lpose(ctx, link):
    return ctx.memo(("lpose", link), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.link_pose(link)))


def oc(ctx, a, b):
    return ctx.ct.c(a, b, threshold=OBJ_TOUCH_N)


def extra(ctx, key):
    a = ctx.log.arrays.get(f"extra/{key}")
    return None if a is None else np.asarray(a, np.float64).reshape(ctx.T, -1)[:, 0]


def rem_parts(ctx):
    s = sc(ctx)
    return [s.e_remote, s.e_button]


def on_table(ctx):
    s = sc(ctx)
    return ctx.memo("on_table", lambda: oc(ctx, s.e_remote, s.table) | oc(ctx, s.e_button, s.table))


def lifted(ctx, margin=PRESS_LIFT_M):
    s = sc(ctx)
    return ctx.memo(("lifted", margin), lambda: ~on_table(ctx) & (pose(ctx, s.remote)[0][:, 2] >= s.z_T + margin))


def aim(ctx) -> dict:
    """Per frame: angle between the remote's front axis and the line IR window -> receiver, the receiver-side angle,
    the distance (all from the logged poses and the constants)."""
    def build():
        s = sc(ctx)
        pr, qr = pose(ctx, s.remote)
        pt, qt = pose(ctx, s.tv)
        e = pr + S.qrot(qr, np.broadcast_to(s.ir_o, pr.shape))
        a = S.qrot(qr, np.broadcast_to(s.ir_a, pr.shape))
        r = pt + S.qrot(qt, np.broadcast_to(s.rx_p, pt.shape))
        n = S.qrot(qt, np.broadcast_to(s.rx_n, pt.shape))
        v = r - e
        dist = np.linalg.norm(v, axis=-1)
        u = v / np.maximum(dist, 1e-9)[:, None]
        tx = np.arccos(np.clip(np.sum(a * u, -1), -1, 1))
        rx = np.arccos(np.clip(np.sum(n * -u, -1), -1, 1))
        ok = (tx <= s.cone) & (rx <= s.rx_cone) & (dist <= s.range)
        ok_tol = (tx <= s.cone + AIM_TOL) & (rx <= s.rx_cone + AIM_TOL) & (dist <= s.range)
        return {"tx": tx, "rx": rx, "dist": dist, "ok": ok, "ok_tol": ok_tol, "axis": a, "pos": pr}
    return ctx.memo("aim", build)


def rem_local(ctx, link):
    """Cleaned contact mask of a right-hand link with the remote (case or button) and the contact point in the remote
    frame (the case point where both are touched; merged gaps carry the last point forward; NaN off contact)."""
    def build():
        s = sc(ctx)
        ct = ctx.ct
        pr, qr = pose(ctx, s.remote)
        m = ct.c(link, rem_parts(ctx))
        pc, pb = ct.point(link, s.e_remote), ct.point(link, s.e_button)
        pw = ffill_points(np.where(np.isnan(pc), pb, pc), m)
        loc = S.to_local(pw[:, None, :], pr, qr)[:, 0, :]
        return m, np.where(m[:, None], loc, np.nan)
    return ctx.memo(("rem_local", link), build)


def surface_normal(ctx, p_local: np.ndarray) -> np.ndarray:
    """(..., 3) outward unit normals of the remote's rounded box (L x W x H, edge radius from the constants, centre
    (0, 0, H/2)) at remote-frame points (CHOICE TV-1a): the direction from the inner box (half sizes - edge radius)
    to the point; a point inside the inner box takes the face of its largest relative coordinate. NaN stays NaN."""
    s = sc(ctx)
    half = np.array([s.L / 2, s.W / 2, s.H / 2])
    r = min(s.R_edge, float(half.min()) - 1e-4) if s.R_edge > 0 else 0.0
    q = np.asarray(p_local, float) - np.array([0.0, 0.0, s.H / 2])
    inner = half - r
    d = q - np.clip(q, -inner, inner)
    nd = np.linalg.norm(d, axis=-1, keepdims=True)
    rel = np.abs(q) / half
    k = np.nan_to_num(rel, nan=-1.0).argmax(axis=-1)
    face = np.zeros_like(q)
    np.put_along_axis(face, k[..., None], np.sign(np.take_along_axis(q, k[..., None], axis=-1)), axis=-1)
    n = np.where(nd > 1e-6, d / np.maximum(nd, 1e-12), face)
    return np.where(np.isnan(q).any(axis=-1, keepdims=True), np.nan, n)


def r_hold(ctx) -> np.ndarray:
    """CHOICE TV-1: the right hand holds the remote, grip-agnostic: a right thumb link and >= 1 right long finger touch
    it (case or button) with contact points on opposite sides of its centre (0, 0, H/2): offset_thumb . offset_finger
    < 0 for some thumb link and some long-finger link. No height rule (the lateral pinch, the slab grip and the cradle
    all pass; a one-sided push does not)."""
    def build():
        s = sc(ctx)
        c = np.array([0.0, 0.0, s.H / 2])
        thumbs = [rem_local(ctx, l) for l in RH.fingers["thumb"]]
        fingers = [rem_local(ctx, l) for f in LONG_FINGERS for l in RH.fingers[f]]
        out = np.zeros(ctx.T, bool)
        for mt, pt in thumbs:
            if not mt.any():
                continue
            ot = pt - c
            nt = surface_normal(ctx, pt)                                       # CHOICE TV-1a
            for mf, pf in fingers:
                both = mt & mf
                if not both.any():
                    continue
                d = np.sum(ot * (pf - c), axis=-1)
                nn = np.sum(nt * surface_normal(ctx, pf), axis=-1)
                out |= both & np.nan_to_num(d < 0.0, nan=False) & np.nan_to_num(nn <= HOLD_NORMAL_DOT, nan=False)
        return out
    return ctx.memo("r_hold", build)


def slab_grip(ctx) -> dict:
    """slab grip (R, remote): the thumb on the top face (contact at >= 75 % of the height, case or button) and >= 2
    long fingers touching the lower half (<= 50 %): an opposition across the thickness. The palm is not required."""
    def build():
        s = sc(ctx)
        ct = ctx.ct
        pr, qr = pose(ctx, s.remote)
        T = ctx.T

        def zloc(link):
            """Cleaned contact mask of the link with the remote (case or button) and the contact height in the
            remote frame (the case point where both are touched; merged gaps carry the last point forward)."""
            m = ct.c(link, rem_parts(ctx))
            pc, pb = ct.point(link, s.e_remote), ct.point(link, s.e_button)
            pw = ffill_points(np.where(np.isnan(pc), pb, pc), m)
            z = S.to_local(pw[:, None, :], pr, qr)[:, 0, 2]
            return m, np.where(m, z, np.nan)

        thumb = np.zeros(T, bool)
        for l in RH.fingers["thumb"]:
            m, z = zloc(l)
            thumb |= m & (np.nan_to_num(z, nan=-1.0) >= GRIP_THUMB_Z * s.H)
        nf = np.zeros(T, int)
        for f in LONG_FINGERS:
            hit = np.zeros(T, bool)
            for l in RH.fingers[f]:
                m, z = zloc(l)
                hit |= m & (np.nan_to_num(z, nan=1e9) <= GRIP_FINGER_Z * s.H)
            nf += hit
        fingers = nf >= 2
        return {"holds": thumb & fingers, "thumb": thumb, "fingers": fingers, "n_fingers": nf}
    return ctx.memo("slab_grip", build)


# ---- presses -------------------------------------------------------------------------------------------------------
def press_frames(ctx) -> tuple[list[int], str]:
    s = sc(ctx)
    pc = extra(ctx, f"{s.remote}_presses")
    if pc is not None:
        return [int(f) for f in np.flatnonzero(np.diff(pc) > 0.5) + 1], "presses counter"
    cl = extra(ctx, f"{s.remote}_button_closed")
    if cl is not None:
        b = cl > 0.5
        return [int(f) for f in np.flatnonzero(b[1:] & ~b[:-1]) + 1], "closed flag"
    dp = extra(ctx, f"{s.remote}_button_depth")
    if dp is None:
        return [], "no button signal in the log"
    out, closed = [], False
    for f, q in enumerate(dp):
        if not closed and q >= s.S2:
            closed = True
            out.append(f)
        elif closed and q < s.S_rel:
            closed = False
    return out, "depression"


def presses(ctx) -> list[dict]:
    """Every button press with who pressed, the remote's state and the pointing geometry at the closure."""
    def build():
        s = sc(ctx)
        ct = ctx.ct
        frames, _ = press_frames(ctx)
        body = HY.body_entities(ctx.log)
        nw = max(1, B.n_frames(PRESS_WIN_S, ctx.hz))
        ents = [e for e in ctx.log.meta["entity_names"] if e not in (s.e_button, s.e_remote)]
        hold = r_hold(ctx)                                       # CHOICE TV-1 (was: >= 2 slab fingers below)
        lift = lifted(ctx)
        am = aim(ctx)
        out = []
        for f in frames:
            lo = max(0, f - nw)
            who = {}
            for e in ents:
                F = ct.force(e, s.e_button)[lo:f + 1]
                thr = 0.5 if e in body else OBJ_TOUCH_N
                if (F > thr).any():
                    who[e] = float(F.sum())
            r_links = {k: v for k, v in who.items() if k in RH.links}
            others = [k for k in who if k not in RH.links]
            presser = max(r_links, key=r_links.get) if r_links else None
            valid = bool(presser) and not others and bool(lift[f]) and bool(hold[f])
            why = []
            if not presser:
                why.append("no right-hand link on the button")
            if others:
                why.append("also on the button: " + ", ".join(others))
            if not lift[f]:
                why.append("remote not lifted off the table")
            if not hold[f]:
                why.append("remote not held by the right hand (thumb and a finger on opposite sides)")
            out.append({"frame": f, "t": float(ctx.t[f]), "presser": presser, "others": others, "valid": valid,
                        "why": why, "aim_deg": float(np.degrees(am["tx"][f])), "rx_deg": float(np.degrees(am["rx"][f])),
                        "dist_m": float(am["dist"][f]), "aimed": bool(am["ok_tol"][f])})
        return out
    return ctx.memo("presses", build)


def valid_presses(ctx):
    return [p for p in presses(ctx) if p["valid"]]


def tv_rise(ctx) -> list[int]:
    s = sc(ctx)
    on = extra(ctx, f"{s.tv}_on")
    if on is None:
        return []
    b = on > 0.5
    return [int(f) for f in np.flatnonzero(b[1:] & ~b[:-1]) + 1]


def on_press(ctx):
    """The valid, aimed press at which the TV came on (CHOICE 1), or None."""
    def build():
        vp = [p for p in valid_presses(ctx) if p["aimed"]]
        for f in tv_rise(ctx):
            for p in vp:
                if 0 <= f - p["frame"] <= 3:
                    return p
        return None
    return ctx.memo("on_press", build)


def scored_press(ctx):
    """The press the manner items look at: the one that turned the TV on, else the first valid press."""
    p = on_press(ctx)
    if p is None:
        vp = valid_presses(ctx)
        p = vp[0] if vp else None
    return p


# ---- events -------------------------------------------------------------------------------------------------------
def e1(ctx):
    return B.first_true(lpose(ctx, RH.palm)[0][:, 2] > sc(ctx).z_T)


def e2(ctx):
    return B.first_held(r_hold(ctx), ctx.hz, HOLD_S)                              # CHOICE TV-1


def e3(ctx):
    s = sc(ctx)
    ok = ~on_table(ctx) & (pose(ctx, s.remote)[0][:, 2] >= s.z_T + LIFT_M) & r_hold(ctx)       # CHOICE TV-1
    return B.first_true(ok, ctx.event("E2"))


def e4(ctx):
    ok = aim(ctx)["ok"] & lifted(ctx) & r_hold(ctx)                               # CHOICE TV-1
    return B.first_held(ok, ctx.hz, AIM_HOLD_S, ctx.event("E3"))


def e5(ctx):
    vp = valid_presses(ctx)
    return vp[0]["frame"] if vp else None


def e6(ctx):
    p = on_press(ctx)
    if p is None:
        return None
    f = next(f for f in tv_rise(ctx) if 0 <= f - p["frame"] <= 3)
    return f


def set_mask(ctx):
    s = sc(ctx)
    pr, qr = pose(ctx, s.remote)
    return on_table(ctx) & (S.tilt(qr) <= SET_TILT) & B.stationary(pr, qr, ctx.hz)


def e7(ctx):
    e3_ = ctx.event("E3")
    if e3_ is None:
        return None
    start = e3_ + B.n_frames(0.5, ctx.hz)
    vp = valid_presses(ctx)
    if vp:
        start = max(start, vp[-1]["frame"] + 1)
    return B.first_true(set_mask(ctx), start)


def e8(ctx):
    return B.first_held(~ctx.ct.c(RH.links, rem_parts(ctx)), ctx.hz, HOLD_S, B.after(ctx.event("E7")))


def home_mask(ctx, hand):
    p, q = lpose(ctx, hand.palm)
    d = np.linalg.norm(p - p[0], axis=-1)
    a = S.qdist(np.broadcast_to(q[0], q.shape), q)
    return (d <= HOME_M) & (a <= HOME_ANG) & B.stationary(p, q, ctx.hz)


def e9(ctx):
    return B.first_true(home_mask(ctx, RH), B.after(ctx.event("E8")))


EVENTS = [
    Event("E1", "R hand up", e1, "R wrist z > z_T"),
    Event("E2", "R grasps remote", e2, "right hand holds it (thumb + a long finger on opposite sides of its centre) "
                                       ">= 0.2 s (CHOICE TV-1)"),
    Event("E3", "Remote lifted", e3, "after E2: no remote-table contact, base >= z_T + 3 cm, the right hand holding"),
    Event("E4", "Remote aimed", e4, "after E3: front axis within the cone of the TV receiver, lifted, held in the right "
                                    "hand, >= 0.3 s"),
    Event("E5", "Power button pressed", e5, "first press by a right-hand link alone, remote lifted and held"),
    Event("E6", "TV on", e6, "the TV's power state rises at a valid press with the remote aimed (re-checked)"),
    Event("E7", "Remote set down", e7, "after the last valid press: on the table, buttons up (tilt <= 15 deg), still"),
    Event("E8", "Remote released", e8, "after E7: no right-hand contact with the remote for >= 0.2 s"),
    Event("E9", "R hand home", e9, "after E8: R wrist within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- motion -------------------------------------------------------------------------------------------------------
def check_m1(ctx):
    E = ctx.events
    cons = [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<=", "E5"), ("E5", "<=", "E6"),
            ("E6", "<", "E7"), ("E7", "<", "E8"), ("E8", "<", "E9")]
    out, fail = [], []
    for a, op, b in cons:
        ok = B.ev_le(E[a], E[b]) if op == "<=" else B.ev_lt(E[a], E[b])
        out.append({"c": f"{a}{op}{b}", "holds": ok})
        if not ok:
            miss = [x for x in (a, b) if E[x] is None]
            fail.append(f"{a}{op}{b}" + (f" ({'/'.join(miss)} undetected)" if miss else ""))
    n = sum(o["holds"] for o in out)
    note = f"{n}/{len(cons)} precedence constraints hold" + (f"; failing: {', '.join(fail[:4])}" +
                                                            (" ..." if len(fail) > 4 else "") if fail else "") + "."
    return ItemResult(n / len(cons), {"constraints": out}, note)


def check_m2(ctx):
    s = sc(ctx)
    frac_seat = B.frac(ctx.ct.c(SOMA.pelvis, s.chair))
    p = np.asarray(ctx.log.arrays["root_pos"], np.float64)
    disp = float(np.linalg.norm(p - p[0], axis=-1).max())
    a, b = frac_seat >= 0.98, disp <= 0.10
    return ItemResult((a + b) / 2, {"seat_contact_frac": frac_seat, "pelvis_max_disp_m": disp},
                      f"Pelvis on the seat {frac_seat:.0%} of frames (needs 98%); max pelvis displacement "
                      f"{disp * 100:.1f} cm (limit 10 cm).")


def check_m3(ctx):
    p = scored_press(ctx)
    if p is None:
        return ItemResult(0.0, {}, "No valid press of the power button (E5 not detected).")
    f = p["frame"]
    am = aim(ctx)
    a = B.ramp(am["tx"][f], AIM_FULL, sc(ctx).cone)
    lo = max(0, f - B.n_frames(STEADY_S, ctx.hz))
    ax, pos = am["axis"][lo:f + 1], am["pos"][lo:f + 1]
    dang = float(np.arccos(np.clip(ax @ ax[-1], -1, 1)).max())
    dpos = float(np.linalg.norm(pos - pos[-1], axis=-1).max())
    steady = dang <= STEADY_ANG and dpos <= STEADY_POS
    note = (f"At the press ({p['t']:.2f} s) the front axis is {p['aim_deg']:.0f} deg off the line to the TV receiver "
            f"(full credit <= {np.degrees(AIM_FULL):.0f}, 0 at {np.degrees(sc(ctx).cone):.0f}); over the "
            f"{STEADY_S:.2f} s before it the remote turned {np.degrees(dang):.0f} deg (limit "
            f"{np.degrees(STEADY_ANG):.0f}) and moved {dpos * 100:.1f} cm (limit {STEADY_POS * 100:.0f}).")
    return ItemResult(0.5 * a + 0.5 * steady, {"aim_deg": p["aim_deg"], "turn_deg": np.degrees(dang),
                                               "move_m": dpos, "press_t": p["t"]}, note)


def gate_e3(ctx):
    return ctx.event("E3") is not None, "E3 (remote lifted) not detected"


def check_m4(ctx):
    s = sc(ctx)
    p, _ = lpose(ctx, LH.palm)
    d = float(np.linalg.norm(p - p[0], axis=-1).max())
    body = set(HY.body_entities(ctx.log))
    touched = []
    for pr in ctx.ct.pairs(LH.links):
        a, b = ctx.ct.pair_names(pr)
        other = b if a in LH.links else a
        if other in body:
            continue
        idx = ctx.ct.pair_records(pr)
        if (ctx.ct.force_[idx] > 0.5).any():
            touched.append(other)
    sc_ = B.ramp(d, LEFT_FULL, LEFT_ZERO) * (0.0 if touched else 1.0)
    note = f"Left wrist moved at most {d * 100:.1f} cm from its start (full credit <= {LEFT_FULL * 100:.0f} cm, 0 at " \
           f"{LEFT_ZERO * 100:.0f})" + (f"; the left hand touched {', '.join(sorted(set(touched)))}." if touched
                                        else "; it touched nothing but the body.")
    return ItemResult(sc_, {"left_max_disp_m": d, "left_touched": sorted(set(touched))}, note)


def onset_frame(ctx):
    pr = lpose(ctx, RH.palm)[0]
    return B.onset(B.lin_speed(pr, ctx.hz), ctx.hz, ONSET_V, 0, ctx.event("E2"), ONSET_SUSTAIN_S)


def check_m5(ctx):
    e9_ = ctx.event("E9")
    on = onset_frame(ctx)
    if e9_ is None or on is None:
        return ItemResult(0.0, {"E9": e9_, "onset": on},
                          "Not timed: the right hand never got home after releasing the remote (E9 not detected)."
                          if e9_ is None else "No movement onset of the right hand detected.")
    dur = float(ctx.t[e9_] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur, "onset_t": float(ctx.t[on])},
                      f"From movement onset ({ctx.t[on]:.2f} s) to the hand home (E9) took {dur:.1f} s (full credit "
                      f"<= {TIME_FULL:.0f} s, a healthy adult's reach-use-return sequence takes ~7 s; 0 at "
                      f"{TIME_ZERO:.0f} s).")


def check_m6(ctx):
    e2_ = ctx.event("E2")
    on = onset_frame(ctx)
    if e2_ is None or on is None or e2_ <= on:
        return ItemResult(0.0, {}, "No reach to the remote (onset or E2 not detected).")
    p = lpose(ctx, RH.palm)[0][on:e2_ + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, 1.6, 2.5), {"rho": rho, "path_m": S.path_length(p)},
                      f"Reach to the remote: path / straight line = {rho:.2f} (full credit <= 1.6, 0 at 2.5).")


def check_m7(ctx):
    s = sc(ctx)
    log, ct, hz = ctx.log, ctx.ct, ctx.hz
    body = HY.body_entities(log)
    jl = HY.joint_limit_excess(log)
    a = jl["max_excess_rad"] <= 2 * DEG
    pen = HY.max_depth(ct, body, [s.e_remote, s.e_button, s.table, s.chair, s.e_tv])
    b = pen["depth"] <= 0.005
    sp = HY.self_penetration(ct, log)
    c = sp["depth"] <= 0.005
    vl, _ = HY.max_speed(lpose(ctx, LH.palm)[0], hz)
    vr, _ = HY.max_speed(lpose(ctx, RH.palm)[0], hz)
    vp, _ = HY.max_speed(np.asarray(log.arrays["root_pos"], np.float64), hz)
    d = max(vl, vr) <= 2.0 and vp <= 0.3
    on, e2_ = onset_frame(ctx), ctx.event("E2")
    ld = None
    if on is not None and e2_ is not None and e2_ > on:
        v, j = HY.filtered_derivatives(lpose(ctx, RH.palm)[0], hz, LDLJ_CUTOFF_HZ)
        ld = HY.ldlj(v, j, hz, on, e2_)
    e = ld is not None and np.isfinite(ld) and ld >= LDLJ_MIN
    checks = {"joint limits": a, "penetration": b, "self-penetration": c, "speed caps": d, "smoothness": e}
    fails = [k for k, v in checks.items() if not v]
    detail = {"joint limits": f"{np.degrees(jl['max_excess_rad']):.1f} deg over at {jl['joint']}",
              "penetration": f"{pen['depth'] * 1000:.1f} mm ({pen['pair']})",
              "self-penetration": f"{sp['depth'] * 1000:.1f} mm ({sp['pair']})",
              "speed caps": f"wrist {max(vl, vr):.2f} m/s, pelvis {vp:.2f} m/s",
              "smoothness": f"LDLJ {ld:.1f} (min {LDLJ_MIN})" if ld is not None else "no reach detected"}
    note = f"{sum(checks.values())}/5 plausibility checks pass" + \
           ("; failing: " + "; ".join(f"{k} {detail[k]}" for k in fails) + "." if fails else ".")
    return ItemResult(sum(checks.values()) / 5, {"checks": checks, "joint_limit": jl, "penetration": pen,
                                                 "self_penetration": sp, "ldlj": ld}, note)


def gate_e8(ctx):
    return ctx.event("E8") is not None, "E8 (remote released) not detected"


def check_m8(ctx):
    p, q = lpose(ctx, RH.palm)
    d = float(np.linalg.norm(p[-1] - p[0]))
    ang = float(S.qdist(q[0], q[-1]))
    sc_ = B.ramp(d, 0.05, 0.20) * (0.5 if ang > HOME_ANG else 1.0)
    return ItemResult(sc_, {"dist_m": d, "angle_deg": np.degrees(ang)},
                      f"At episode end the right wrist is {d * 100:.1f} cm / {np.degrees(ang):.0f} deg from its start.")


# ---- contact ------------------------------------------------------------------------------------------------------
def check_c1(ctx):
    g = slab_grip(ctx)
    e3_ = ctx.event("E3")
    n = B.n_frames(HOLD_S, ctx.hz)
    # CHOICE TV-1: 2 points for the slab grip held >= 0.2 s before E3 (the whole 0.2 s before the lift; E3 undetected:
    # anywhere), 5 for the miss fraction over [E3, E7] (unchanged)
    f_slab = B.first_true(B.held_for(g["holds"], ctx.hz, HOLD_S), 0, None if e3_ is None else max(0, e3_ - n + 1))
    a = f_slab is not None
    sl = ctx.window("E3", "E7")
    if sl is None:
        miss, b, tail = None, 0.0, "the remote was never lifted (E3 not detected)"
    else:
        miss = 1.0 - float(g["holds"][sl].mean())
        b = B.ramp(miss, 0.05, 0.50)
        th = float((~g["thumb"][sl]).mean())
        tail = f"the grip fails on {miss:.0%} of frames in [E3, E7]" + \
               (f" (thumb off the top face {th:.0%})" if miss > 0 else "")
    note = (f"Slab grip (thumb on top, fingers below) held 0.2 s from {ctx.fmt_t(f_slab)}, before the lift; " if a
            else "Slab grip not held for 0.2 s before the lift; ") + tail + "."
    return ItemResult((2 * a + 5 * b) / 7, {"slab_before_E3": a, "slab_from": f_slab, "miss_frac": miss}, note)


def check_c2(ctx):
    p = scored_press(ctx)
    if p is None:
        return ItemResult(0.0, {}, "No valid press by the right hand (E5 not detected).")
    who = p["presser"]
    if who == RH.distal("thumb"):
        s_, what = 1.0, "the right thumb's tip"
    elif who in RH.fingers["thumb"]:
        s_, what = 0.75, f"the right thumb ({who}), not its tip"
    else:
        s_, what = 0.25, f"{who}, not the thumb"
    return ItemResult(s_, {"presser": who, "press_t": p["t"]}, f"The press at {p['t']:.2f} s was made with {what}.")


def gate_e5(ctx):
    return ctx.event("E5") is not None, "E5 (power button pressed by the right hand) not detected"


def check_c3(ctx):
    ps = presses(ctx)
    n = len(ps)
    s_ = 1.0 if n == 1 else (0.5 if n == 2 else 0.0)
    return ItemResult(s_, {"n_presses": n, "presses": ps},
                      f"{n} button press{'es' if n != 1 else ''} in the episode (full credit 1, half 2: the text says "
                      f"once)" + (": " + ", ".join(f"{p['t']:.2f} s" for p in ps[:6]) if n else "") + ".")


def check_c4(ctx):
    s = sc(ctx)
    p = scored_press(ctx)
    f = p["frame"]
    nw = B.n_frames(FORCE_WIN_S, ctx.hz)
    F = ctx.ct.force(RH.links, s.e_button)[max(0, f - nw):f + nw + 1]
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, FORCE_FULL, FORCE_ZERO), {"peak_N": pk},
                      f"Peak right-hand force on the button around the press: {pk:.1f} N (full credit <= "
                      f"{FORCE_FULL:.0f} N, people press keys with 2.5-4x the 1.8 N actuation force; 0 at "
                      f"{FORCE_ZERO:.0f} N).")


def c5_violations(ctx):
    def build():
        s = sc(ctx)
        ct, log = ctx.ct, ctx.log
        body = set(HY.body_entities(log))
        allowed = {}
        for l in RH.links:
            allowed[l] = {s.e_remote, s.e_button}
        for l in [SOMA.pelvis] + SOMA.leg_links():
            allowed[l] = {s.chair, s.floor}
        for l in SOMA.torso:
            allowed[l] = {s.chair}
        top_ok = set(RH.links) | {LH.forearm, RH.forearm}
        viol = np.zeros(ctx.T, bool)
        per_pair = {}
        for p in range(len(ct.pair_lo)):
            a, b = ct.pair_names(p)
            if (a in body) == (b in body):
                continue
            link, other = (a, b) if a in body else (b, a)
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


def check_c6(ctx):
    f = ctx.event("E8")
    return ItemResult(float(f is not None), {"E8": f},
                      f"The right hand let go of the remote on the table at {ctx.fmt_t(f)}." if f is not None
                      else "The right hand never let go of the remote after setting it down (E8 not detected).")


# ---- manipulation ---------------------------------------------------------------------------------------------------
def body_touching(ctx, ents, f) -> list[str]:
    return [l for l in HY.body_entities(ctx.log) if ctx.ct.c(l, ents)[f]]


def check_x1(ctx):
    f = ctx.event("E3")
    if f is None:
        return ItemResult(0.0, {}, "The remote was never lifted >= 3 cm in the right hand's grip (E3 not detected).")
    who = body_touching(ctx, rem_parts(ctx), f)
    bad = [l for l in who if l not in RH.links]
    return ItemResult(float(not bad), {"E3": f, "touching": who},
                      f"Lift-off at {ctx.fmt_t(f)}; " + ("only right-hand links touch the remote." if not bad else
                                                         f"also touched by {', '.join(bad)}."))


def gate_x1(ctx):
    return ctx.item("X1").score >= 1.0, "X1 (the right hand alone lifts the remote) not passed"


def check_x2(ctx):
    s = sc(ctx)
    sl = ctx.window("E3", "E7", a_open=True, b_open=True)
    if sl is None:
        return ItemResult(1.0, {}, "Lifted and set down at once (no frames between E3 and E7).")
    other = (on_table(ctx) | oc(ctx, s.e_remote, s.floor) | oc(ctx, s.e_button, s.floor))[sl].copy()
    e7_ = ctx.event("E7")
    if e7_ is not None and other.size and other[-1]:
        # CHOICE TV-2: the remote's own final touchdown (the trailing table-contact run before E7, on frames within
        # SETTLE_XY_M of where it is set down) is the set-down settling, not a touch while held; drag frames still count
        st, _ = B.runs(other)
        pr = pose(ctx, s.remote)[0]
        idx = np.arange(sl.start, sl.stop)
        near = np.linalg.norm(pr[idx, :2] - pr[e7_, :2], axis=-1) <= SETTLE_XY_M
        tail = np.arange(other.size) >= st[-1]
        other &= ~(tail & near)
    tf = B.frac(other)
    held = B.frac(ctx.ct.c(RH.links, rem_parts(ctx))[sl])
    a, b = tf <= 0.01, held >= 0.99
    note = f"Between lift-off and set-down the remote touches the table / floor on {tf:.1%} of frames (limit 1%) and " \
           f"the right hand holds it on {held:.0%} (needs 99%)" + \
           ("" if ctx.event("E7") is not None else "; E7 not detected, measured to the end") + "."
    return ItemResult((a + b) / 2, {"table_frac": tf, "held_frac": held}, note)


def check_x3(ctx):
    f = ctx.event("E6")
    vp = valid_presses(ctx)
    rise = tv_rise(ctx)
    if f is not None:
        p = on_press(ctx)
        return ItemResult(1.0, {"E6": f, "press": p},
                          f"The TV came on at {ctx.fmt_t(f)} from a right-hand press with the remote lifted and "
                          f"pointed {p['aim_deg']:.0f} deg off the receiver line.")
    if rise:
        why = "the TV's power state rose at " + ", ".join(f"{ctx.t[r]:.2f} s" for r in rise[:3]) + \
              " but not at a valid, aimed right-hand press"
        bad = [p for p in presses(ctx) if any(0 <= r - p["frame"] <= 3 for r in rise)]
        if bad:
            b = bad[0]
            why += f" (that press: {'; '.join(b['why']) or 'pointed %.0f deg off' % b['aim_deg']})"
    elif vp:
        why = f"{len(vp)} valid press{'es' if len(vp) > 1 else ''} but the TV never came on (pointed " + \
              ", ".join(f"{p['aim_deg']:.0f}" for p in vp[:3]) + " deg off the receiver line)"
    else:
        why = "no valid press of the power button"
    return ItemResult(0.0, {"tv_rise": rise, "valid_presses": vp}, f"TV not turned on with the remote: {why}.")


def gate_x3(ctx):
    return ctx.event("E6") is not None, "X3 (TV turned on with the remote) not passed"


def check_x4(ctx):
    s = sc(ctx)
    on = extra(ctx, f"{s.tv}_on")
    f = ctx.event("E6")
    stays = bool((on[f:] > 0.5).all())
    tg = extra(ctx, f"{s.tv}_toggles")
    n = int(round(tg[-1])) if tg is not None else None
    return ItemResult(float(stays), {"on_to_end": stays, "toggles": n},
                      "The TV stays on from E6 to the end of the episode." if stays else
                      f"The TV went off again after E6 ({n} power toggles in all).")


def check_x5(ctx):
    s = sc(ctx)
    f = ctx.event("E7")
    if f is None:
        return ItemResult(0.0, {}, "The remote was never set down still with its buttons up (E7 not detected).")
    ct = ctx.ct
    idx = ct.records(rem_parts(ctx), s.table)
    idx = idx[ct.frame[idx] == f]
    top = bool(len(idx)) and bool((ct.outward_normal(idx, s.table)[:, 2] >= TABLE_TOP_NZ).all())
    xy = pose(ctx, s.remote)[0][f, :2]
    inside = bool(S.point_in_polygon(xy, s.poly))
    edge = float(S.polygon_edge_distance(xy, s.poly))
    who = body_touching(ctx, rem_parts(ctx), f)
    bad = [l for l in who if l not in RH.links]
    tl = float(S.tilt(pose(ctx, s.remote)[1][f]))
    ok = top and inside and edge >= EDGE_M and not bad
    note = f"Set down at {ctx.fmt_t(f)}: " + ("on the table top" if top else "not on the table top") + \
           f", tilt {np.degrees(tl):.0f} deg, {edge * 100:.1f} cm from the edge" + \
           (f"; also touched by {', '.join(bad)}" if bad else "") + "."
    return ItemResult(float(ok), {"top": top, "inside": inside, "edge_m": edge, "tilt_deg": np.degrees(tl),
                                  "other": bad}, note)


def check_x6(ctx):
    s = sc(ctx)
    f = ctx.T - 1
    pr, qr = pose(ctx, s.remote)
    tl = float(S.tilt(qr[f]))
    a = bool(on_table(ctx)[f]) and tl <= SET_TILT and bool(S.point_in_polygon(pr[f, :2], s.poly))
    near = float(np.linalg.norm(pr[f, :2] - pr[0, :2]))
    b = near <= END_NEAR_M
    dp = extra(ctx, f"{s.remote}_button_depth")
    c = dp is None or dp[f] < s.S_rel
    d = not bool(ctx.ct.c(HY.body_entities(ctx.log), rem_parts(ctx))[f])
    checks = {"on the table, buttons up": a, "back near its start": b, "button not held down": c, "hands off": d}
    fails = [k for k, v in checks.items() if not v]
    note = f"{sum(checks.values())}/4 end-state checks pass (tilt {np.degrees(tl):.0f} deg, {near * 100:.0f} cm from " \
           f"its start, limit {END_NEAR_M * 100:.0f})" + (f"; failing: {', '.join(fails)}" if fails else "") + "."
    return ItemResult(sum(checks.values()) / 4, {"checks": checks, "tilt_deg": np.degrees(tl), "dist_from_start_m": near},
                      note)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5, check_m1),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, check_m2, multiplier="progress"),
    Item("M3", "motion", "R hand", "\"Holding the remote still and pointed at the television\" when pressing", 4,
         check_m3),
    Item("M4", "motion", "L hand", "\"The left hand stays resting on the lap\"", 3, check_m4, gate=gate_e3,
         gate_label="E3"),
    Item("M5", "motion", "Body", "The whole action takes a person-like time", 3, check_m5),
    Item("M6", "motion", "R wrist", "The hand \"reaches towards the remote\"", 2, check_m6),
    Item("M7", "motion", "Body", "Physically plausible human motion", 4, check_m7, multiplier="progress"),
    Item("M8", "motion", "R hand", "The right hand \"returns to its original position\"", 2, check_m8, gate=gate_e8,
         gate_label="E8"),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "Power grasp: thumb on the top face, fingers around the sides and underside", 7,
         check_c1),
    Item("C2", "contact", "R thumb tip", "\"The right thumb presses the power button\"", 7, check_c2),
    Item("C3", "contact", "R thumb", "The button is pressed \"once\"", 4, check_c3, gate=gate_e5, gate_label="E5"),
    Item("C4", "contact", "R thumb", "The press uses a person-like force", 4, check_c4, gate=gate_e5,
         gate_label="E5"),
    Item("C5", "contact", "All links", "Only the right hand touches the remote, and nothing else is touched", 5,
         check_c5, multiplier="progress"),
    Item("C6", "contact", "R hand", "The right hand \"releases\" the remote on the table", 3, check_c6),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Remote", "The right hand alone picks the remote up", 6, check_x1),
    Item("X2", "manipulation", "Remote", "The remote stays in the hand from lift to set-down", 5, check_x2,
         gate=gate_x1, gate_label="X1"),
    Item("X3", "manipulation", "TV", "The TV is turned on with the remote, pointed at it", 16, check_x3),
    Item("X4", "manipulation", "TV", "The TV stays on (one power command)", 6, check_x4, gate=gate_x3,
         gate_label="X3"),
    Item("X5", "manipulation", "Remote", "The remote is \"set down on the table with its buttons facing up\"", 6,
         check_x5, gate=gate_x1, gate_label="X1"),
    Item("X6", "manipulation", "Scene", "End state: remote back on the table, button up, hands off", 6, check_x6,
         gate=gate_x1, gate_label="X1"),
]


def build_rubric() -> Rubric:
    return Rubric(task="tv_remote", title="Turn on the TV with the remote", items=list(ITEMS), events=list(EVENTS))
