"""sharpen_pencil rubric (ADL-097; 2026-11-14; DRAFT): tasks/sharpen_pencil/source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The scene numbers (bore opening, axis, depths, the pencil's length and
point, the cup's interior) are read from log.constants. The thresholds are labelled in source/rubric.md section 5.
Mechanism: the sharpener has no moving parts and nothing is cut. "The pencil has a sharp point" is scored as
a measured proxy: revolutions of the pencil in the bore, in the blade's cutting sense, while it is pushed in and both
hands hold.

Judgment calls (numbering as source/rubric.md section 6):
  1. The right hand turns the pencil and the left holds the sharpener, which suits the scene layout.
  2. "Sharpened" = >= N_FULL cutting-sense revolutions while engaged. Engaged means:
     - the point is in the cone;
     - the axes are aligned;
     - pencil-sharpener contact is >= F_LOAD;
     - the right hand holds the pencil and the left the sharpener.
     Only NET forward rotation counts (CHOICE SP-1): the growth of the running maximum of the relative spin angle,
     because a blade cuts only forward and only wood it has not shaved yet. Partial credit is linear below N_FULL.
  3. The relative rotation is counted, so turning the sharpener also cuts (X3). "Holding the sharpener steady" is
     scored separately (M3).
  4. "Return the pencil to the cup": its lower end rests inside the cup, released. Point up or down are both accepted.
  5. The sharpener ends on the desk (not in the ADL text; the natural end). Scored as an end-state item, not chained.
CHOICE SP-2: C2 and C3 qualify the sharpening twist, so they are gated on >= 1 net revolution, as M3.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180              # chosen (unit conversion)
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote): a grasp or state "held" >= 0.2 s
F_LOAD = 1.0                 # chosen: "pushed in" = pencil-sharpener contact force >= 1 N (rig: seated, turns at 1-10 N)
ALIGN = 20 * DEG             # chosen: the pencil axis within 20 deg of the bore axis while inserted
RADIAL_TOL = 0.001           # chosen: the point within the bore radius + 1 mm of the bore axis
N_FULL = 4.0                 # derived estimate: ~0.8 mm of point per turn (U) -> 4-8 turns restore a worn point; v5: the low end, 4, for the scene's DULL (not worn-down) point (was 6)
STEADY_FULL, STEADY_ZERO = 0.25, 0.75   # chosen: sharpener's own turn / relative turn (M3)
LOAD_HI_FULL, LOAD_HI_ZERO = 15.0, 30.0  # chosen: median push force cap (C3), no human data
OUT_M = 0.02                 # chosen: "out of the cup" = the pencil's lower end >= 2 cm above the rim
TIME_FULL, TIME_ZERO = 25.0, 50.0       # estimate / chosen (M4): ~2 s take + 1 s insert + 6-10 s turning + 2 s return
SET_TILT = 20 * DEG          # chosen: the sharpener rests on its base (its constants up_axis within 20 deg of vertical; v4: the stood sharpener's base is its back end)
END_NEAR_M = 0.15            # chosen (as tv_remote X6)
MIN_FINGERS = 1              # chosen: a pinch / tripod / prismatic grip counts (thumb opposing >= 1 long finger)
TURNED_REV = 1.0             # chosen (CHOICE SP-2): >= 1 net revolution = "the pencil was twisted" (gates M3, C2, C3)


# ---- scene ---------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        objs = C["objects"]
        self.pencil = next(k for k, v in objs.items() if v.get("kind") == "pencil")
        self.sharp = next(k for k, v in objs.items() if v.get("kind") == "pencil_sharpener")
        self.cup = next(k for k, v in objs.items() if v.get("kind") == "pen_cup")
        P, Sh, Cu = objs[self.pencil], objs[self.sharp], objs[self.cup]
        self.L = float(P["length"])
        self.tip = np.asarray(P["tip_local"], float)
        self.end = np.asarray(P["end_local"], float)
        self.p_axis = np.asarray(P["axis_local"], float)
        b = Sh["bore"]
        self.b_open = np.asarray(b["opening_local"], float)
        self.b_axis = np.asarray(b["axis_local"], float)
        self.b_r = float(b["radius"])
        self.insert_depth = float(b["guide_end_depth"])     # the point past the guide = in the cone
        self.sense = int(Sh.get("cutting_sense", 1))
        self.sharp_up = tuple(float(v) for v in Sh.get("up_axis", (0, 0, 1)))   # v4: the resting face's normal
        self.cup_r = float(Cu["inner_radius"])
        self.cup_floor = float(Cu["floor_z"])
        self.cup_rim = float(Cu["rim_z"])
        self.z_T = float(C["table"]["z_top"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def ents(ctx, name):
    return K.obj_entities(ctx, name)


def world_pt(ctx, obj, local):
    p, q = K.obj_pose(ctx, obj)
    return p + S.qrot(q, np.broadcast_to(np.asarray(local, float), p.shape))


def world_dir(ctx, obj, local):
    _, q = K.obj_pose(ctx, obj)
    return S.qrot(q, np.broadcast_to(np.asarray(local, float), (len(q), 3)))


def bore_geom(ctx) -> dict:
    """Per frame: the point's depth along the bore axis, its radial offset, the back end's depth, the axis angle."""
    def build():
        s = sc(ctx)
        o = world_pt(ctx, s.sharp, s.b_open)
        b = world_dir(ctx, s.sharp, s.b_axis)
        tip = world_pt(ctx, s.pencil, s.tip)
        end = world_pt(ctx, s.pencil, s.end)
        a = world_dir(ctx, s.pencil, s.p_axis)
        v = tip - o
        depth = np.sum(v * b, axis=1)
        radial = np.linalg.norm(v - depth[:, None] * b, axis=1)
        end_depth = np.sum((end - o) * b, axis=1)
        ang = np.arccos(np.clip(np.sum(a * b, axis=1), -1, 1))
        return {"depth": depth, "radial": radial, "end_depth": end_depth, "angle": ang, "b": b}
    return ctx.memo("bore_geom", build)


def grip_pencil(ctx):
    return K.grasped_by(ctx, "R", sc(ctx).pencil, min_fingers=MIN_FINGERS)


def grip_sharp(ctx):
    return K.grasped_by(ctx, "L", sc(ctx).sharp, min_fingers=MIN_FINGERS)


def inserted(ctx) -> np.ndarray:
    def build():
        s, g = sc(ctx), bore_geom(ctx)
        return ((g["depth"] >= s.insert_depth) & (g["radial"] <= s.b_r + RADIAL_TOL) & (g["angle"] <= ALIGN)
                & (g["end_depth"] < 0))
    return ctx.memo("inserted", build)


def push_force(ctx) -> np.ndarray:
    s = sc(ctx)
    return ctx.memo("push", lambda: K.force(ctx, ents(ctx, s.pencil), ents(ctx, s.sharp)))


def engaged(ctx) -> np.ndarray:
    return ctx.memo("engaged", lambda: inserted(ctx) & (push_force(ctx) >= F_LOAD) & grip_pencil(ctx).holds
                    & grip_sharp(ctx).holds)


def _rotinc(q: np.ndarray) -> np.ndarray:
    """(T, 3) world rotation-vector increments between frames (0 at frame 0)."""
    out = np.zeros((len(q), 3))
    if len(q) < 2:
        return out
    dq = S.qmul(S.qconj(q[:-1]), q[1:])                   # body-frame increment
    dq = dq * np.sign(dq[:, :1] + 1e-12)
    ang = 2 * np.arctan2(np.linalg.norm(dq[:, 1:], axis=1), dq[:, 0])
    ax = dq[:, 1:] / np.maximum(np.linalg.norm(dq[:, 1:], axis=1, keepdims=True), 1e-12)
    out[1:] = S.qrot(q[:-1], ax * ang[:, None])
    return out


def twist(ctx) -> dict:
    """Per-frame turn increments (rad) about the bore axis: of the pencil relative to the sharpener (in the cutting
    sense), and of the sharpener alone."""
    def build():
        s = sc(ctx)
        b = bore_geom(ctx)["b"]
        rp = _rotinc(K.obj_pose(ctx, s.pencil)[1])
        rs = _rotinc(K.obj_pose(ctx, s.sharp)[1])
        rel = s.sense * np.sum((rp - rs) * b, axis=1)
        own = np.sum(rs * b, axis=1)
        return {"rel": rel, "own": own}
    return ctx.memo("twist", build)


def spin_angle(ctx) -> np.ndarray:
    """(T,) the pencil's turn about its own axis relative to the sharpener (rad, cutting sense), read from the CURRENT
    relative orientation (path-independent): the angle, in the pencil's frame and about its axis, of a fixed
    sharpener direction perpendicular to the bore axis, negated (a pencil turning +d relative to the sharpener sees
    the sharpener's direction turn -d). Wrapped to (-pi, pi]; revolutions() unwraps it over inserted frames."""
    def build():
        s = sc(ctx)
        b = s.b_axis / np.linalg.norm(s.b_axis)
        ref = np.array([0.0, 0.0, 1.0]) if abs(b[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(b, ref)
        e1 /= np.linalg.norm(e1)                                   # sharpener-frame direction normal to the bore
        a = s.p_axis / np.linalg.norm(s.p_axis)
        ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(a, ref)
        u /= np.linalg.norm(u)
        w = np.cross(a, u)
        _, qp = K.obj_pose(ctx, s.pencil)
        _, qs = K.obj_pose(ctx, s.sharp)
        v = S.qinvrot(qp, S.qrot(qs, np.broadcast_to(e1, (len(qs), 3))))
        return -s.sense * np.arctan2(v @ w, v @ u)
    return ctx.memo("spin", build)


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def revolutions(ctx) -> np.ndarray:
    """(T,) cumulative NET cutting-sense revolutions while engaged (CHOICE SP-1).

    theta = the relative spin angle unwrapped over the frames the point is in the bore (inserted, load or not); a
    gap (the pencil drawn out and put back) joins the two runs by the wrapped difference of the angle, so a turn
    made outside the bore counts too. The credit is the growth of theta's running maximum, on consecutive engaged
    frames only: the blade cuts wood only where it has not already shaved at this depth, so turning back and then
    forward over the same sector (a wiggle, a ratchet with the back-stroke unloaded or outside the bore) earns
    nothing until the pencil passes the furthest angle it reached. A forward turn without load advances the maximum
    without credit."""
    def build():
        T = ctx.T
        out = np.zeros(T)
        idx = np.flatnonzero(inserted(ctx))
        if idx.size < 2:
            return out
        psi = spin_angle(ctx)[idx]
        theta = psi[0] + np.r_[0.0, np.cumsum(_wrap(np.diff(psi)))]
        top = np.maximum.accumulate(theta)
        e = engaged(ctx)
        ok = (np.diff(idx) == 1) & e[idx[1:]] & e[idx[:-1]]
        credit = np.diff(top) * ok
        out[idx[1:]] = credit
        return np.cumsum(out) / (2 * np.pi)
    return ctx.memo("revs", build)


def pencil_low_end(ctx) -> np.ndarray:
    s = sc(ctx)
    return ctx.memo("low_end", lambda: np.where((world_pt(ctx, s.pencil, s.tip)[:, 2] <
                                                 world_pt(ctx, s.pencil, s.end)[:, 2])[:, None],
                                                world_pt(ctx, s.pencil, s.tip), world_pt(ctx, s.pencil, s.end)))


def in_cup(ctx) -> np.ndarray:
    """The pencil's lower end inside the cup's interior (below the rim, within the radius)."""
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, s.cup)
        loc = S.qinvrot(q, pencil_low_end(ctx) - p)
        return (np.linalg.norm(loc[:, :2], axis=1) <= s.cup_r + 0.002) & (loc[:, 2] <= s.cup_rim) & \
            (loc[:, 2] >= s.cup_floor - 0.005)
    return ctx.memo("in_cup", build)


def out_of_cup(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, s.cup)
        z_low = pencil_low_end(ctx)[:, 2]
        rim_w = p[:, 2] + s.cup_rim
        return (z_low >= rim_w + OUT_M) & ~K.touching(ctx, ents(ctx, s.pencil), ents(ctx, s.cup))
    return ctx.memo("out_cup", build)


def hands_off(ctx, obj) -> np.ndarray:
    return ctx.memo(("off", obj), lambda: ~K.touching(ctx, K.body_links(ctx), ents(ctx, obj)))


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    p, _ = K.link_pose(ctx, K.hand("R").palm)
    return B.first_true(p[:, 2] > sc(ctx).z_T)


def e3(ctx):
    return K.ev(lambda c: out_of_cup(c) & grip_pencil(c).holds & K.only_hand_touches(c, "R", sc(c).pencil),
                after="E2")(ctx)


def e5(ctx):
    a = max([f for f in (ctx.event("E3"), ctx.event("E4")) if f is not None], default=None)
    if ctx.event("E3") is None or ctx.event("E4") is None:
        return None
    return B.first_held(inserted(ctx) & grip_pencil(ctx).holds & grip_sharp(ctx).holds, ctx.hz, HOLD_S, a + 1)


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    return B.first_true(revolutions(ctx) >= N_FULL, f5)


def e7(ctx):
    s = sc(ctx)
    start = ctx.event("E5") if ctx.event("E5") is not None else ctx.event("E3")
    if start is None:
        return None
    m = in_cup(ctx) & K.still(ctx, s.pencil) & hands_off(ctx, s.pencil)
    return B.first_held(m, ctx.hz, HOLD_S, start + 1)


def e8(ctx):
    s = sc(ctx)
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    start = ctx.event("E5") if ctx.event("E5") is not None else f4
    m = K.placed(ctx, s.sharp, upright_deg=SET_TILT / DEG, up_local=s.sharp_up, support="table", hands_off=True)
    return B.first_held(m, ctx.hz, HOLD_S, start + 1)


def e9(ctx):
    a = [ctx.event("E7"), ctx.event("E8")]
    if any(f is None for f in a):
        return None
    m = K.home_mask(ctx, "R") & K.home_mask(ctx, "L")
    return B.first_held(m, ctx.hz, HOLD_S, max(a) + 1)


EVENTS = [
    Event("E1", "R hand up", e1, "R wrist above the desk top"),
    Event("E2", "R grasps pencil", K.ev(lambda c: grip_pencil(c).holds, hold_s=HOLD_S),
          "right thumb opposing >= 1 long finger on the pencil, held 0.2 s"),
    Event("E3", "Pencil out of the cup", e3, "after E2: the pencil's lower end >= 2 cm above the rim, no cup contact, "
          "held by the right hand alone"),
    Event("E4", "L holds sharpener", K.ev(lambda c: grip_sharp(c).holds, hold_s=HOLD_S),
          "left thumb opposing >= 1 long finger on the sharpener, held 0.2 s"),
    Event("E5", "Pencil inserted", e5, "after E3 and E4: the point in the bore's cone, axes within 20 deg, the back "
          "end outside, right hand on the pencil and left on the sharpener, held 0.2 s"),
    Event("E6", "Pencil sharpened", e6, f"after E5: {N_FULL:g} cutting-sense revolutions while engaged"),
    Event("E7", "Pencil back in the cup", e7, "after E5 (or E3): its lower end inside the cup, still, untouched 0.2 s"),
    Event("E8", "Sharpener on the desk", e8, "after E5 (or E4): resting on its base on the desk, still, untouched"),
    Event("E9", "Hands home", e9, "after E7 and E8: both wrists within 5 cm / 30 deg of their start, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate_turned(ctx):
    n = float(revolutions(ctx)[-1])
    if ctx.event("E5") is None:
        return False, "E5 (pencil inserted) not detected"
    return n >= TURNED_REV, f"fewer than {TURNED_REV:g} net cutting-sense revolution under load ({n:.2f})"


def check_m3(ctx):
    tw, e = twist(ctx), engaged(ctx)
    rel = float(np.sum(np.abs(tw["rel"][e])))
    own = float(np.sum(np.abs(tw["own"][e])))
    n = float(revolutions(ctx)[-1])
    if n < TURNED_REV or rel <= 0:
        return ItemResult(0.0, {"net_rev": n}, f"Less than one net engaged revolution ({n:.2f}): steadiness not "
                          "judged.")
    r = own / rel
    return ItemResult(B.ramp(r, STEADY_FULL, STEADY_ZERO), {"own_over_rel": r},
                      f"The sharpener itself turned {own / 2 / np.pi:.2f} rev while the pencil turned "
                      f"{rel / 2 / np.pi:.2f} rev relative to it (ratio {r:.2f}; full credit <= {STEADY_FULL}, "
                      f"0 at {STEADY_ZERO}).")


def check_c2(ctx):
    e = inserted(ctx) & (push_force(ctx) >= F_LOAD)
    if e.sum() == 0:
        return ItemResult(0.0, {}, "The pencil was never pushed into the sharpener.")
    frac = float(grip_sharp(ctx).holds[e].mean())
    return ItemResult(B.ramp(1 - frac, 0.10, 0.50), {"held_frac": frac},
                      f"The left hand held the sharpener (opposing grip) on {frac:.0%} of the frames the pencil was "
                      "pushed in (full credit >= 90 %, 0 at <= 50 %).")


def check_c3(ctx):
    e = engaged(ctx)
    if e.sum() == 0:
        return ItemResult(0.0, {}, "Never engaged: no push force to judge.")
    med = float(np.median(push_force(ctx)[e]))
    return ItemResult(B.ramp(med, LOAD_HI_FULL, LOAD_HI_ZERO), {"median_N": med},
                      f"Median push force while turning {med:.1f} N (full credit <= {LOAD_HI_FULL:g} N, "
                      f"0 at {LOAD_HI_ZERO:g} N).")


def check_c4(ctx):
    s = sc(ctx)
    sl = ctx.window("E3", "E7")
    if sl is None:
        return ItemResult(0.0, {}, "The pencil was never taken out of the cup.")
    others_p = ~K.only_hand_touches(ctx, "R", s.pencil)[sl]
    others_s = ~K.only_hand_touches(ctx, "L", s.sharp)[sl]
    bad = float((others_p | others_s).mean())
    return ItemResult(B.ramp(bad, 0.02, 0.20), {"bad_frac": bad},
                      f"Another body part touched the pencil or the sharpener on {bad:.0%} of frames between E3 and E7 "
                      "(full credit <= 2 %, 0 at 20 %).")


def check_c6(ctx):
    f = ctx.event("E7")
    return ItemResult(float(f is not None), {"E7": f},
                      f"The pencil was released in the cup at {ctx.fmt_t(f)}." if f is not None else
                      "The pencil was not left in the cup.")


def check_x1(ctx):
    f = ctx.event("E3")
    return ItemResult(float(f is not None), {"E3": f},
                      f"The right hand took the pencil out of the cup at {ctx.fmt_t(f)}." if f is not None else
                      "The pencil was not taken out of the cup by the right hand.")


def check_x2(ctx):
    f = ctx.event("E5")
    return ItemResult(float(f is not None), {"E5": f},
                      f"Point inserted into the sharpener held by the left hand at {ctx.fmt_t(f)}." if f is not None
                      else "The pencil's point never went into the sharpener's cone with both hands holding.")


def check_x3(ctx):
    n = float(revolutions(ctx)[-1])
    return ItemResult(min(1.0, n / N_FULL), {"revolutions": n},
                      f"{n:.2f} cutting-sense revolutions in the sharpener under load (full credit at {N_FULL:g}; "
                      "proxy for a sharp point: nothing is cut in the simulation).")


def check_x4(ctx):
    s = sc(ctx)
    ok_in = bool(in_cup(ctx)[-1])
    ok_off = bool(hands_off(ctx, s.pencil)[-1])
    sc_ = 0.5 * ok_in + 0.5 * (ok_in and ok_off)
    return ItemResult(sc_, {"in_cup": ok_in, "untouched": ok_off},
                      f"At the end the pencil is {'in' if ok_in else 'not in'} the cup and "
                      f"{'untouched' if ok_off else 'still touched'}.")


def check_x5(ctx):
    s = sc(ctx)
    p, _ = K.obj_pose(ctx, s.sharp)
    up = bool(K.tilt(ctx, s.sharp, s.sharp_up)[-1] <= SET_TILT)
    on = bool(K.touching(ctx, ents(ctx, s.sharp), "table")[-1])
    near = bool(np.linalg.norm(p[-1, :2] - p[0, :2]) <= END_NEAR_M)
    off = bool(hands_off(ctx, s.sharp)[-1])
    score = (up and on) * 0.5 + near * 0.25 + off * 0.25
    return ItemResult(score, {"upright_on_desk": up and on, "near_start": near, "untouched": off},
                      f"At the end the sharpener is {'upright on the desk' if up and on else 'not resting upright on the desk'}"
                      f", {'within' if near else 'more than'} {END_NEAR_M * 100:.0f} cm of its start, "
                      f"{'untouched' if off else 'still held'}.")


def check_x6(ctx):
    s = sc(ctx)
    sl = ctx.window("E3", "E7")
    if sl is None:
        return ItemResult(0.0, {}, "No transport phase.")
    sup = [e for e in K.support_entities(ctx)]
    dropped = K.touching(ctx, ents(ctx, s.pencil), sup)[sl] | K.touching(ctx, ents(ctx, s.sharp), ["floor"])[sl]
    frac = float(dropped.mean())
    return ItemResult(B.ramp(frac, 0.01, 0.10), {"dropped_frac": frac},
                      f"The pencil touched the desk / floor (or the sharpener the floor) on {frac:.1%} of frames between "
                      "E3 and E7 (full credit <= 1 %, 0 at 10 %).")


def _allowed(ctx):
    """C5: the seated defaults plus the right hand on the pencil, the cup and the desk top, the left on the sharpener
    and the desk top."""
    s = sc(ctx)
    a = dict(K.ALLOWED_SEATED)
    a["R_hand"] = ents(ctx, s.pencil) + ["table:top", s.cup]
    a["L_hand"] = ents(ctx, s.sharp) + ["table:top"]
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E5"), ("E4", "<", "E5"), ("E5", "<", "E6"),
         ("E6", "<", "E7"), ("E5", "<", "E8"), ("E7", "<", "E9"), ("E8", "<", "E9")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "L hand", "\"Holding the sharpener steady\" while the pencil turns", 5, check_m3,
         gate=gate_turned, gate_label="E5 + 1 rev"),
    Item("M4", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E2"), "E9", TIME_FULL, TIME_ZERO)),
    Item("M5", "motion", "R wrist", "The right hand reaches for the pencil", 2, K.check_path_ratio("R", "E2")),
    Item("M6", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility(objects=("pencil", "sharpener", "pen_cup"), reach=("R", ("onset", "E2"), "E2")),
         multiplier="progress"),
    Item("M7", "motion", "R hand", "The right hand returns to the lap", 2, K.check_home("R"),
         gate=K.gate_event("E7", "pencil back in the cup"), gate_label="E7"),
    Item("M8", "motion", "L hand", "The left hand returns to the lap", 2, K.check_home("L"),
         gate=K.gate_event("E8", "sharpener on the desk"), gate_label="E8"),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "The right hand holds the pencil in a pinch / tripod from pickup to return", 6,
         K.check_predicate(grip_pencil, "E3", "E7", at="E2", what="the pencil grip")),
    Item("C2", "contact", "L hand", "The left hand holds the sharpener while the pencil is pushed in", 6, check_c2,
         gate=gate_turned, gate_label="E5 + 1 rev"),
    Item("C3", "contact", "R hand", "The pencil is pushed in with a person-like force", 5, check_c3,
         gate=gate_turned, gate_label="E5 + 1 rev"),
    Item("C4", "contact", "Hands", "Only the right hand touches the pencil and only the left the sharpener", 4,
         check_c4, gate=K.gate_event("E3", "pencil out of the cup"), gate_label="E3"),
    Item("C5", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C6", "contact", "R hand", "The pencil is released in the cup", 4, check_c6),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Pencil", "The right hand takes the pencil out of the cup", 6, check_x1),
    Item("X2", "manipulation", "Pencil", "The pencil goes point first into the sharpener held by the left hand", 5,
         check_x2),
    Item("X3", "manipulation", "Pencil", "The pencil is sharpened (revolutions in the sharpener under load)", 18,
         check_x3),
    Item("X4", "manipulation", "Pencil", "End state: the pencil back in the cup, released", 6, check_x4,
         gate=K.gate_event("E3", "pencil out of the cup"), gate_label="E3"),
    Item("X5", "manipulation", "Sharpener", "End state: the sharpener back on the desk, upright, released", 5, check_x5,
         gate=K.gate_event("E4", "sharpener held"), gate_label="E4"),
    Item("X6", "manipulation", "Pencil", "Nothing is dropped between pickup and return", 5, check_x6,
         gate=K.gate_event("E3", "pencil out of the cup"), gate_label="E3"),
]


def build_rubric() -> Rubric:
    return Rubric(task="sharpen_pencil", title="Sharpen a pencil", items=list(ITEMS), events=list(EVENTS))
