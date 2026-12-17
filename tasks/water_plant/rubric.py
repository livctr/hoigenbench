"""water_plant rubric (DRAFT): tasks/water_plant/source/rubric.md implemented on simulation logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Scene numbers (table, the can's interior, spout and handle, the pot's
basin above the soil, the particles' volume) are read from log.constants; the thresholds below carry their labels
(calibrated / derived / chosen / placeholder / estimate) and are tabulated in source/rubric.md section 5. Judgment
calls are marked  # CHOICE:  (numbering = source/rubric.md section 6):
  1. "Poured" is re-checked particle by particle from the logged positions: a particle counts as poured when it first
     leaves the can (its interior or the spout duct) within 5 cm of the spout's outlet, at a frame when the right hand
     holds the handle and the can is off the table. Water that leaves any other way (the can tipped, knocked, held by
     another hand) or that appears in the pot without leaving through the spout (a tampered log) is never "poured".
  2. "The soil is wet" = poured water lying in the pot's basin above the soil at the end of the episode, >= 100 mL for
     full credit (chosen: 40 % of the 252 mL in the can; see the threshold table).
  3. Spill = every particle that left the can (by any route) and is not in the basin at the end: on the table, the
     floor, the pot's outside, the body.
  4. The handle grip asks for the contacts a lift by a top handle needs: >= 2 right long fingers touching the handle
     bar on its lower half (under / around the bar). The palm and thumb are free (a hook or a wrap both pass).
  5. Resting the spout on the pot's rim while pouring is allowed (X2 counts only table / floor support).
  6. X2 does not count the set-down's own touchdown before E7 (the can touches the table before it is still and E7
     waits for stillness): K.carry_touch_frac drops the trailing touch run near the set-down spot (CHOICE 6).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import LONG_FINGERS, SOMA
from hoigenbench.rubric.containers import Profile
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                          # derived (unit conversion, rad per degree)
LH, RH = SOMA.hand("L"), SOMA.hand("R")

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote): a predicate "held" for >= 0.2 s
LIFT_M = 0.03                # chosen (as drink_water E4 / tv_remote E3): the can's base >= z_T + 3 cm
GRIP_TOL_M = 0.006           # chosen: a finger contact counts on the handle bar within its radius + 6 mm (pad depth)
GRIP_BELOW = 0.25            # chosen: ... on its lower half: contact height <= bar axis + 0.25 r (under / around it)
EXIT_NEAR_M = 0.05           # chosen: a particle leaving the can within 5 cm of the outlet left through the spout
                             # (60 Hz sampling: a 1 m/s stream moves 1.7 cm per frame)
CAN_MARGIN_M = 0.003         # chosen: margin of the can's interior / duct tests (a particle radius is 3.5 mm)
POT_MARGIN_M = 0.004         # chosen: margin of the pot's basin test
POUR_MIN_N = 5               # chosen: E4 = the 5th poured particle (1.4 mL), not a single stray
WET_FULL_ML, WET_ZERO_ML = 100.0, 25.0     # chosen (CHOICE 2): soil wet = >= 100 mL in the basin (0 credit <= 25 mL)
SPILL_FULL_ML, SPILL_ZERO_ML = 5.0, 30.0   # chosen: "little or no water outside the pot": <= 5 mL (a teaspoon) full
AIM_FULL, AIM_ZERO = 0.95, 0.70            # chosen: share of the poured water released with the outlet over the basin
TILT_BACK = 20 * DEG         # chosen: "tilts it back": the can's axis within 20 deg of vertical ...
STOP_S = 0.5                 # chosen: ... and no water leaving for 0.5 s
BOUT_GAP_S = 1.0             # chosen: two pours are separate bouts when >= 1 s without outflow lies between them
SET_TILT = 10 * DEG          # chosen: set down upright = the can's axis within 10 deg of vertical
EDGE_M = 0.03                # chosen (as drink_water X4 / tv_remote X5)
END_NEAR_M = 0.15            # chosen (as tv_remote X6): the can ends within 15 cm of its start
POT_MOVE_M, POT_TILT = 0.02, 5 * DEG       # chosen: the pot stays where it was (not pushed or knocked)
PUSH_FULL_M, PUSH_ZERO_M = 0.01, 0.04      # chosen: the can moves <= 1 cm before the grasp closes (no pushing it around)
GRIP_RATIO_FULL, GRIP_RATIO_ZERO = 3.0, 6.0  # chosen: summed hand force / loaded weight (shared authoring lesson: 1.2-3x)
TIME_FULL, TIME_ZERO = 15.0, 30.0          # derived / chosen: Alt Murphy 2006 reach-transport-use-return 6.84 +- 1.00 s
                                           # (+3 SD ~ 10 s) + ~4 s of pouring 100 mL at the rig's 40 mL/s (estimate)
HOME_M, HOME_ANG = 0.05, 30 * DEG          # chosen (as drink_water / tv_remote)
LEFT_FULL, LEFT_ZERO = 0.05, 0.15          # chosen (as tv_remote M4)
ONSET_V, ONSET_SUSTAIN_S = 0.05, 0.1       # chosen (as drink_water M6)
PATH_FULL, PATH_ZERO = 1.6, 2.5            # chosen (as tv_remote M6)
LDLJ_MIN, LDLJ_CUTOFF_HZ = -9.0, 8.0       # placeholder (as drink_water CHOICE 7)
TABLE_TOP_NZ = np.cos(45 * DEG)            # chosen (as tv_remote): a table contact with its normal within 45 deg of up
OBJ_TOUCH_N = 0.01                         # chosen (drink_water CHOICE 10): object-object / object-furniture contacts
G = 9.81                                   # derived (standard gravity, m/s^2)


# ---- scene constants ---------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        tab = C["table"]
        self.z_T = float(tab["z_top"])
        self.poly = np.asarray(tab["polygon"], dtype=np.float64)
        self.table = tab.get("entity", "table")
        self.chair = C.get("chair", {}).get("entity", "chair")
        self.floor = "floor"
        obj = C["objects"]
        self.can = next(k for k, v in obj.items() if v.get("kind") == "watering_can")
        self.pot = next(k for k, v in obj.items() if v.get("kind") == "plant_pot")
        cc, pc = obj[self.can], obj[self.pot]
        self.cc, self.pc = cc, pc
        self.e_can, self.e_pot = cc.get("entity", self.can), pc.get("entity", self.pot)
        self.can_prof = Profile(cc["interior_profile"])
        self.r_in = float(cc["inner_radius"])
        sp = cc["spout"]
        self.sp_o = np.asarray(sp["origin"], float)
        self.sp_u = np.asarray(sp["axis"], float)
        self.sp_v = np.asarray(sp["normal"], float)
        self.sp_w, self.sp_L, self.sp_e = float(sp["bore_w"]), float(sp["length"]), float(sp["inward"])
        self.outlet = np.asarray(sp["outlet"], float)
        h = cc["handle"]
        self.h_c = np.asarray(h["centre"], float)
        self.h_axis = np.asarray(h["axis"], float)
        self.h_r, self.h_len = float(h["radius"]), float(h["length"])
        self.can_mass = float(cc["mass"])
        self.basin = Profile(pc["interior_profile"])
        self.basin_r = float(pc["inner_radius_top"])
        pa = C["particles"]
        self.water = pa.get("entity", "water")
        self.v_p = float(pa["v_p"])
        self.m_p = float(pa.get("mass_each", 1000.0 * self.v_p))


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def pose(ctx, name):
    return ctx.memo(("pose", name), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.obj_pose(name)))


def lpose(ctx, link):
    return ctx.memo(("lpose", link), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.link_pose(link)))


def oc(ctx, a, b):
    return ctx.ct.c(a, b, threshold=OBJ_TOUCH_N)


def can_on_table(ctx):
    s = sc(ctx)
    return ctx.memo("can_on_table", lambda: oc(ctx, s.e_can, s.table))


def can_tilt(ctx):
    return ctx.memo("can_tilt", lambda: S.tilt(pose(ctx, sc(ctx).can)[1]))


def lifted(ctx, margin=LIFT_M):
    s = sc(ctx)
    return ctx.memo(("lifted", margin), lambda: ~can_on_table(ctx) & (pose(ctx, s.can)[0][:, 2] >= s.z_T + margin))


# ---- grip ----------------------------------------------------------------------------------------------------------------
def handle_grip(ctx) -> dict:
    """CHOICE 4: >= 2 right long fingers touch the handle bar (within r + 6 mm of its axis segment) on its lower half
    (contact height <= axis + 0.25 r, can frame). Contact points come from the log (merged gaps carry the last point)."""
    def build():
        s = sc(ctx)
        ct = ctx.ct
        pc, qc = pose(ctx, s.can)
        T = ctx.T
        half = s.h_len / 2 + s.h_r
        nf = np.zeros(T, int)
        for fng in LONG_FINGERS:
            hit = np.zeros(T, bool)
            for l in RH.fingers[fng]:
                m = ct.c(l, s.e_can)
                if not m.any():
                    continue
                pw = ct.point(l, s.e_can)
                ok = ~np.isnan(pw[:, 0])
                loc = np.full((T, 3), np.nan)
                if ok.any():
                    loc[ok] = S.to_local(pw[ok][:, None, :], pc[ok], qc[ok])[:, 0, :]
                rel = loc - s.h_c
                ax = rel @ s.h_axis
                radial = rel - ax[:, None] * s.h_axis
                dist = np.linalg.norm(radial, axis=1)
                on_bar = (np.abs(ax) <= half) & (dist <= s.h_r + GRIP_TOL_M) & (rel[:, 2] <= GRIP_BELOW * s.h_r)
                hit |= m & np.nan_to_num(on_bar, nan=0).astype(bool)
            nf += hit
        holds = nf >= 2
        return {"holds": holds, "n_fingers": nf}
    return ctx.memo("handle_grip", build)


def held(ctx):
    """The right hand holds the can by its handle and the can is off the table (the condition of a valid pour)."""
    return ctx.memo("held", lambda: handle_grip(ctx)["holds"] & lifted(ctx, 0.0))


# ---- water ---------------------------------------------------------------------------------------------------------------
def water(ctx) -> dict:
    """Per particle and frame: inside the can (interior or spout duct), inside the pot's basin; per particle: the first
    frame outside the can, where it left (distance from the outlet, can frame), whether it was poured (CHOICE 1), the
    first frame in the basin."""
    def build():
        s = sc(ctx)
        P = ctx.log.arrays.get("particles")
        T = ctx.T
        if P is None or np.asarray(P).size == 0:
            z = np.zeros((T, 0), bool)
            return {"N": 0, "in_can": z, "in_pot": z, "exit": np.zeros(0, int), "exit_d": np.zeros(0),
                    "poured": np.zeros(0, bool), "enter_pot": np.zeros(0, int)}
        P = np.asarray(P, np.float64).reshape(T, -1, 3)
        N = P.shape[1]
        pc, qc = pose(ctx, s.can)
        pp, qp = pose(ctx, s.pot)
        in_can = np.zeros((T, N), bool)
        in_pot = np.zeros((T, N), bool)
        d_out = np.zeros((T, N))
        for a in range(0, T, 256):
            b = min(T, a + 256)
            lc = S.to_local(P[a:b], pc[a:b], qc[a:b])
            rho = np.hypot(lc[..., 0], lc[..., 1])
            z = lc[..., 2]
            body = (rho <= s.r_in + CAN_MARGIN_M) & (z >= s.can_prof.z0 - CAN_MARGIN_M - 0.002) & \
                   (z <= s.can_prof.z1 + CAN_MARGIN_M)
            rel = lc - s.sp_o
            su, sv = rel @ s.sp_u, rel @ s.sp_v
            duct = (su >= -s.sp_e - CAN_MARGIN_M) & (su <= s.sp_L + CAN_MARGIN_M) & (sv >= -CAN_MARGIN_M) & \
                   (sv <= s.sp_w + CAN_MARGIN_M) & (np.abs(rel[..., 1]) <= s.sp_w / 2 + CAN_MARGIN_M)
            in_can[a:b] = body | duct
            d_out[a:b] = np.linalg.norm(lc - s.outlet, axis=-1)
            lp = S.to_local(P[a:b], pp[a:b], qp[a:b])
            in_pot[a:b] = s.basin.inside_local(lp, POT_MARGIN_M)
        in_pot &= ~in_can
        out = ~in_can
        anyout = out.any(axis=0)
        ex = np.where(anyout, out.argmax(axis=0), T)
        idx = np.minimum(ex, T - 1)
        exit_d = np.where(anyout, d_out[idx, np.arange(N)], np.inf)
        hd = held(ctx)
        poured = anyout & (exit_d <= EXIT_NEAR_M) & hd[idx]
        # first frame in the basin at or after leaving
        after = in_pot & (np.arange(T)[:, None] >= ex[None, :])
        ent = np.where(after.any(axis=0), after.argmax(axis=0), T)
        return {"N": N, "in_can": in_can, "in_pot": in_pot, "exit": ex, "exit_d": exit_d, "poured": poured,
                "enter_pot": ent, "P": P}
    return ctx.memo("water", build)


def poured_frames(ctx) -> np.ndarray:
    """Sorted exit frames of the poured particles."""
    w = water(ctx)
    return np.sort(w["exit"][w["poured"]])


def soil_ml(ctx, f=None) -> float:
    s = sc(ctx)
    w = water(ctx)
    if w["N"] == 0:
        return 0.0
    f = ctx.T - 1 if f is None else f
    return float((w["in_pot"][f] & w["poured"]).sum() * s.v_p * 1e6)


def spill_ml(ctx) -> float:
    s = sc(ctx)
    w = water(ctx)
    if w["N"] == 0:
        return 0.0
    left = ~w["in_can"][-1]
    return float((left & ~w["in_pot"][-1]).sum() * s.v_p * 1e6)


def bouts(ctx) -> list[tuple[int, int]]:
    fr = poured_frames(ctx)
    if fr.size == 0:
        return []
    gap = B.n_frames(BOUT_GAP_S, ctx.hz)
    out, a, b = [], int(fr[0]), int(fr[0])
    for f in fr[1:]:
        if f - b >= gap:
            out.append((a, b))
            a = int(f)
        b = int(f)
    out.append((a, b))
    return out


# ---- events -----------------------------------------------------------------------------------------------------------
def e1(ctx):
    return B.first_true(lpose(ctx, RH.palm)[0][:, 2] > sc(ctx).z_T)


def e2(ctx):
    return B.first_held(handle_grip(ctx)["holds"], ctx.hz, HOLD_S)


def e3(ctx):
    ok = lifted(ctx) & handle_grip(ctx)["holds"]
    return B.first_true(ok, ctx.event("E2"))


def e4(ctx):
    e3_ = ctx.event("E3")
    if e3_ is None:
        return None
    fr = poured_frames(ctx)
    fr = fr[fr >= e3_]
    return int(fr[POUR_MIN_N - 1]) if fr.size >= POUR_MIN_N else None


def e5(ctx):
    e4_ = ctx.event("E4")
    if e4_ is None:
        return None
    s = sc(ctx)
    w = water(ctx)
    need = int(np.ceil(WET_FULL_ML * 1e-6 / s.v_p))
    ent = np.where(w["poured"], w["enter_pot"], ctx.T)
    ent = np.sort(ent[ent < ctx.T])
    if ent.size < need:
        return None
    return max(e4_, int(ent[need - 1]))


def outflow_mask(ctx):
    """Frames at which a poured particle left the spout."""
    def build():
        m = np.zeros(ctx.T, bool)
        fr = poured_frames(ctx)
        m[fr[fr < ctx.T]] = True
        return m
    return ctx.memo("outflow", build)


def e6(ctx):
    start = ctx.event("E5") or ctx.event("E4")
    if start is None:
        return None
    n = B.n_frames(STOP_S, ctx.hz)
    flow = outflow_mask(ctx)
    recent = np.convolve(flow.astype(int), np.ones(n, int))[:ctx.T] > 0      # outflow within the last STOP_S
    ok = (can_tilt(ctx) <= TILT_BACK) & ~recent & held(ctx)
    return B.first_true(ok, start + 1)


def set_mask(ctx):
    s = sc(ctx)
    pc, qc = pose(ctx, s.can)
    return can_on_table(ctx) & (can_tilt(ctx) <= SET_TILT) & B.stationary(pc, qc, ctx.hz)


def e7(ctx):
    e3_ = ctx.event("E3")
    if e3_ is None:
        return None
    start = e3_ + B.n_frames(0.5, ctx.hz)
    e6_ = ctx.event("E6")
    e4_ = ctx.event("E4")
    if e6_ is not None:
        start = max(start, e6_ + 1)
    elif e4_ is not None:
        fr = poured_frames(ctx)
        start = max(start, int(fr[-1]) + 1)
    return B.first_true(set_mask(ctx), start)


def e8(ctx):
    return B.first_held(~ctx.ct.c(RH.links, sc(ctx).e_can), ctx.hz, HOLD_S, B.after(ctx.event("E7")))


def home_mask(ctx, hand):
    p, q = lpose(ctx, hand.palm)
    d = np.linalg.norm(p - p[0], axis=-1)
    a = S.qdist(np.broadcast_to(q[0], q.shape), q)
    return (d <= HOME_M) & (a <= HOME_ANG) & B.stationary(p, q, ctx.hz)


def e9(ctx):
    return B.first_true(home_mask(ctx, RH), B.after(ctx.event("E8")))


EVENTS = [
    Event("E1", "R hand up", e1, "R wrist z > z_T"),
    Event("E2", "R grasps the handle", e2, ">= 2 right long fingers on the handle bar's lower half, held >= 0.2 s"),
    Event("E3", "Can lifted", e3, "after E2: no can-table contact, base >= z_T + 3 cm, in the handle grip"),
    Event("E4", "Pour starts", e4, "after E3: the 5th particle leaves through the spout while the hand holds the "
                                   "lifted can"),
    Event("E5", "Soil watered", e5, "after E4: >= 100 mL of poured water has reached the pot's basin"),
    Event("E6", "Can tilted back", e6, "after E5 (else E4): can axis <= 20 deg from vertical, no outflow for 0.5 s, "
                                       "still held and lifted"),
    Event("E7", "Can set down", e7, "after E6 (else the last outflow, else E3 + 0.5 s): on the table, upright "
                                    "(<= 10 deg), still"),
    Event("E8", "Can released", e8, "after E7: no right-hand contact with the can for >= 0.2 s"),
    Event("E9", "R hand home", e9, "after E8: R wrist within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- motion -------------------------------------------------------------------------------------------------------------
def check_m1(ctx):
    E = ctx.events
    cons = [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<=", "E5"), ("E5", "<", "E6"),
            ("E6", "<", "E7"), ("E7", "<", "E8"), ("E8", "<", "E9")]
    out, fail = [], []
    for a, op, b in cons:
        ok = B.ev_le(E[a], E[b]) if op == "<=" else B.ev_lt(E[a], E[b])
        out.append({"c": f"{a}{op}{b}", "holds": ok})
        if not ok:
            miss = [x for x in (a, b) if E[x] is None]
            fail.append(f"{a}{op}{b}" + (f" ({'/'.join(miss)} undetected)" if miss else ""))
    n = sum(o["holds"] for o in out)
    note = f"{n}/{len(cons)} precedence constraints hold" + (
        f"; failing: {', '.join(fail[:4])}" + (" ..." if len(fail) > 4 else "") if fail else "") + "."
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
    s = sc(ctx)
    fr = poured_frames(ctx)
    if fr.size == 0:
        return ItemResult(0.0, {}, "No water was poured from the spout (no poured particle).")
    pc, qc = pose(ctx, s.can)
    pp, qp = pose(ctx, s.pot)
    ow = pc + S.qrot(qc, np.broadcast_to(s.outlet, pc.shape))
    ol = S.to_local(ow[:, None, :], pp, qp)[:, 0, :]
    over = np.hypot(ol[:, 0], ol[:, 1]) <= s.basin_r
    share = float(over[fr].mean())
    return ItemResult(B.ramp(1.0 - share, 1.0 - AIM_FULL, 1.0 - AIM_ZERO), {"share_over_basin": share},
                      f"{share:.0%} of the poured water left the spout with the outlet over the pot's basin (full "
                      f"credit >= {AIM_FULL:.0%}, 0 at {AIM_ZERO:.0%}).")


def gate_e3(ctx):
    return ctx.event("E3") is not None, "E3 (can lifted) not detected"


def check_m4(ctx):
    p, _ = lpose(ctx, LH.palm)
    d = float(np.linalg.norm(p - p[0], axis=-1).max())
    body = set(HY.body_entities(ctx.log))
    s = sc(ctx)
    touched = []
    for pr in ctx.ct.pairs(LH.links):
        a, b = ctx.ct.pair_names(pr)
        other = b if a in LH.links else a
        if other in body or other == s.water:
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
                          "Not timed: the right hand never got home after releasing the can (E9 not detected)."
                          if e9_ is None else "No movement onset of the right hand detected.")
    dur = float(ctx.t[e9_] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur, "onset_t": float(ctx.t[on])},
                      f"From movement onset ({ctx.t[on]:.2f} s) to the hand home (E9) took {dur:.1f} s (full credit "
                      f"<= {TIME_FULL:.0f} s: a ~7 s reach-use-return sequence plus ~4 s of pouring; 0 at "
                      f"{TIME_ZERO:.0f} s).")


def check_m6(ctx):
    e2_ = ctx.event("E2")
    on = onset_frame(ctx)
    if e2_ is None or on is None or e2_ <= on:
        return ItemResult(0.0, {}, "No reach to the handle (onset or E2 not detected).")
    p = lpose(ctx, RH.palm)[0][on:e2_ + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho, "path_m": S.path_length(p)},
                      f"Reach to the handle: path / straight line = {rho:.2f} (full credit <= {PATH_FULL}, 0 at "
                      f"{PATH_ZERO}).")


def check_m7(ctx):
    s = sc(ctx)
    log, ct, hz = ctx.log, ctx.ct, ctx.hz
    body = HY.body_entities(log)
    jl = HY.joint_limit_excess(log)
    a = jl["max_excess_rad"] <= 2 * DEG
    pen = HY.max_depth(ct, body, [s.e_can, s.e_pot, s.table, s.chair])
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
    return ctx.event("E8") is not None, "E8 (can released) not detected"


def check_m8(ctx):
    p, q = lpose(ctx, RH.palm)
    d = float(np.linalg.norm(p[-1] - p[0]))
    ang = float(S.qdist(q[0], q[-1]))
    sc_ = B.ramp(d, 0.05, 0.20) * (0.5 if ang > HOME_ANG else 1.0)
    return ItemResult(sc_, {"dist_m": d, "angle_deg": np.degrees(ang)},
                      f"At episode end the right wrist is {d * 100:.1f} cm / {np.degrees(ang):.0f} deg from its start.")


# ---- contact ------------------------------------------------------------------------------------------------------------
def check_c1(ctx):
    g = handle_grip(ctx)
    a = ctx.event("E2") is not None
    sl = ctx.window("E3", "E7")
    if sl is None:
        miss, b, tail = None, 0.0, "the can was never lifted in the handle grip (E3 not detected)"
    else:
        miss = 1.0 - float(g["holds"][sl].mean())
        b = B.ramp(miss, 0.05, 0.50)
        tail = f"the handle grip fails on {miss:.0%} of frames in [E3, E7]"
    note = ("Handle grip (>= 2 fingers under / around the bar) held at E2; " if a else
            "No handle grip held (E2 not detected); ") + tail + "."
    return ItemResult((2 * a + 6 * b) / 8, {"grip_at_E2": a, "miss_frac": miss}, note)


def loaded_mass(ctx) -> np.ndarray:
    """Per frame: the can's mass plus the water still inside it (kg)."""
    s = sc(ctx)
    w = water(ctx)
    n_in = w["in_can"].sum(axis=1) if w["N"] else np.zeros(ctx.T)
    return s.can_mass + n_in * s.m_p


def check_c2(ctx):
    s = sc(ctx)
    sl = ctx.window("E3", "E7")
    if sl is None:
        return ItemResult(0.0, {}, "No lifted hold to measure (E3 not detected).")
    F = ctx.ct.force(RH.links, s.e_can)
    hd = held(ctx)
    idx = np.arange(ctx.T)[sl]
    idx = idx[hd[sl]]
    if idx.size == 0:
        return ItemResult(0.0, {}, "The can was never held off the table in the handle grip.")
    ratio = F[idx] / (loaded_mass(ctx)[idx] * G)
    med = float(np.median(ratio))
    return ItemResult(B.ramp(med, GRIP_RATIO_FULL, GRIP_RATIO_ZERO), {"median_ratio": med,
                                                                       "p95_ratio": float(np.percentile(ratio, 95))},
                      f"Summed right-hand force on the can while holding it lifted: median {med:.1f}x its loaded "
                      f"weight (full credit <= {GRIP_RATIO_FULL:.0f}x, people hold with ~1.2-3x; 0 at "
                      f"{GRIP_RATIO_ZERO:.0f}x).")


def gate_e4(ctx):
    return ctx.event("E4") is not None, "E4 (pour started) not detected"


def check_c3(ctx):
    bt = bouts(ctx)
    n = len(bt)
    s_ = 1.0 if n == 1 else (0.5 if n == 2 else 0.0)
    return ItemResult(s_, {"n_bouts": n, "bouts_s": [(float(ctx.t[a]), float(ctx.t[b])) for a, b in bt]},
                      f"{n} pouring bout{'s' if n != 1 else ''} (separated by >= {BOUT_GAP_S:.0f} s without outflow; "
                      f"the text has one tilt and one tilt back: 1 = full, 2 = half).")


def c4_violations(ctx):
    def build():
        s = sc(ctx)
        ct, log = ctx.ct, ctx.log
        body = set(HY.body_entities(log))
        allowed = {}
        for l in RH.links:
            allowed[l] = {s.e_can}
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
            if other == s.water or other in allowed.get(link, set()):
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
    return ctx.memo("c4", build)


def check_c4(ctx):
    viol, per_pair = c4_violations(ctx)
    Tv = float(viol.sum() / ctx.hz)
    top = sorted(per_pair.items(), key=lambda kv: -kv[1])[:4]
    desc = ", ".join(f"{k} {v / ctx.hz:.2f} s" for k, v in top)
    return ItemResult(B.ramp(Tv, 0.1, 1.5), {"T_v_s": Tv, "pairs_s": {k: v / ctx.hz for k, v in per_pair.items()}},
                      f"Disallowed-contact time {Tv:.2f} s (full credit <= 0.1 s, 0 at 1.5 s)" +
                      (f": {desc}." if top else "."))


def gate_e2(ctx):
    return ctx.event("E2") is not None, "E2 (handle grasped) not detected"


def check_c5(ctx):
    s = sc(ctx)
    e2_ = ctx.event("E2")
    first = B.first_true(ctx.ct.c(RH.links, s.e_can))
    pc = pose(ctx, s.can)[0]
    a = first if first is not None else e2_
    d = float(np.linalg.norm(pc[a:e2_ + 1, :2] - pc[a, :2], axis=-1).max()) if e2_ >= a else 0.0
    return ItemResult(B.ramp(d, PUSH_FULL_M, PUSH_ZERO_M), {"moved_before_grasp_m": d},
                      f"Between the first touch and the closed grip the can slid {d * 100:.1f} cm on the table (full "
                      f"credit <= {PUSH_FULL_M * 100:.0f} cm, 0 at {PUSH_ZERO_M * 100:.0f} cm).")


def check_c6(ctx):
    f = ctx.event("E8")
    return ItemResult(float(f is not None), {"E8": f},
                      f"The right hand let go of the can on the table at {ctx.fmt_t(f)}." if f is not None
                      else "The right hand never let go of the can after setting it down (E8 not detected).")


# ---- manipulation ---------------------------------------------------------------------------------------------------------
def body_touching(ctx, ents, f) -> list[str]:
    return [l for l in HY.body_entities(ctx.log) if ctx.ct.c(l, ents)[f]]


def check_x1(ctx):
    s = sc(ctx)
    f = ctx.event("E3")
    if f is None:
        return ItemResult(0.0, {}, "The can was never lifted >= 3 cm in the right hand's handle grip (E3 not detected).")
    who = body_touching(ctx, s.e_can, f)
    bad = [l for l in who if l not in RH.links]
    return ItemResult(float(not bad), {"E3": f, "touching": who},
                      f"Lift-off at {ctx.fmt_t(f)}; " + ("only right-hand links touch the can." if not bad else
                                                         f"also touched by {', '.join(bad)}."))


def gate_x1(ctx):
    return ctx.item("X1").score >= 1.0, "X1 (the right hand alone lifts the can) not passed"


def check_x2(ctx):
    s = sc(ctx)
    sl = ctx.window("E3", "E7", a_open=True, b_open=True)
    if sl is None:
        return ItemResult(1.0, {}, "Lifted and set down at once (no frames between E3 and E7).")
    # CHOICE 6: the set-down's own touchdown (the trailing touch run that
    # reaches E7, within the settle radius of the can's E7 position) is not a "rest on the table" (K.carry_touch_frac)
    tf = K.carry_touch_frac(ctx, s.can, "E3", "E7", supports=[s.table, s.floor])
    tf = 0.0 if tf is None else tf
    hold = B.frac(ctx.ct.c(RH.links, s.e_can)[sl])
    a, b = tf <= 0.01, hold >= 0.99
    note = f"Between lift-off and set-down the can rests on the table / floor on {tf:.1%} of frames (limit 1%) and " \
           f"the right hand holds it on {hold:.0%} (needs 99%)" + \
           ("" if ctx.event("E7") is not None else "; E7 not detected, measured to the end") + "."
    return ItemResult((a + b) / 2, {"table_frac": tf, "held_frac": hold}, note)


def check_x3(ctx):
    w = water(ctx)
    v = soil_ml(ctx)
    n_p = int(w["poured"].sum()) if w["N"] else 0
    s = sc(ctx)
    other = 0
    if w["N"]:
        other = int((w["in_pot"][-1] & ~w["poured"]).sum())
    note = f"Poured water on the soil at the end: {v:.0f} mL (full credit >= {WET_FULL_ML:.0f} mL, 0 at " \
           f"{WET_ZERO_ML:.0f} mL); {n_p * s.v_p * 1e6:.0f} mL left through the spout from the held can"
    if other:
        note += f"; {other * s.v_p * 1e6:.0f} mL in the pot did not come from a held pour and is not counted"
    return ItemResult(B.ramp(-v, -WET_FULL_ML, -WET_ZERO_ML), {"soil_ml": v, "poured_ml": n_p * s.v_p * 1e6,
                                                               "unpoured_in_pot_ml": other * s.v_p * 1e6}, note + ".")


def check_x4(ctx):
    v = spill_ml(ctx)
    return ItemResult(B.ramp(v, SPILL_FULL_ML, SPILL_ZERO_ML), {"spill_ml": v},
                      f"Water outside the pot at the end (table, floor, the pot's outside, the body): {v:.0f} mL (full "
                      f"credit <= {SPILL_FULL_ML:.0f} mL, 0 at {SPILL_ZERO_ML:.0f} mL).")


def check_x5(ctx):
    s = sc(ctx)
    f = ctx.event("E7")
    if f is None:
        return ItemResult(0.0, {}, "The can was never set down still and upright (E7 not detected).")
    ct = ctx.ct
    idx = ct.records(s.e_can, s.table)
    idx = idx[ct.frame[idx] == f]
    top = bool(len(idx)) and bool((ct.outward_normal(idx, s.table)[:, 2] >= TABLE_TOP_NZ).all())
    xy = pose(ctx, s.can)[0][f, :2]
    inside = bool(S.point_in_polygon(xy, s.poly))
    edge = float(S.polygon_edge_distance(xy, s.poly))
    who = body_touching(ctx, s.e_can, f)
    bad = [l for l in who if l not in RH.links]
    tl = float(can_tilt(ctx)[f])
    ok = top and inside and edge >= EDGE_M and not bad
    note = f"Set down at {ctx.fmt_t(f)}: " + ("on the table top" if top else "not on the table top") + \
           f", tilt {np.degrees(tl):.0f} deg, {edge * 100:.1f} cm from the edge" + \
           (f"; also touched by {', '.join(bad)}" if bad else "") + "."
    return ItemResult(float(ok), {"top": top, "inside": inside, "edge_m": edge, "tilt_deg": np.degrees(tl),
                                  "other": bad}, note)


def check_x6(ctx):
    s = sc(ctx)
    f = ctx.T - 1
    pc, qc = pose(ctx, s.can)
    pp, qp = pose(ctx, s.pot)
    tl = float(can_tilt(ctx)[f])
    near = float(np.linalg.norm(pc[f, :2] - pc[0, :2]))
    a = bool(can_on_table(ctx)[f]) and tl <= SET_TILT and near <= END_NEAR_M
    pm = float(np.linalg.norm(pp[f] - pp[0]))
    pt = float(S.tilt(qp[f]))
    b = pm <= POT_MOVE_M and pt <= POT_TILT
    body = HY.body_entities(ctx.log)
    c = not bool(ctx.ct.c(body, s.e_can)[f])
    d = not bool(ctx.ct.c(body, s.e_pot)[f])
    checks = {"can upright on the table near its start": a, "pot in place": b, "hands off the can": c,
              "hands off the pot": d}
    fails = [k for k, v in checks.items() if not v]
    note = f"{sum(checks.values())}/4 end-state checks pass (can tilt {np.degrees(tl):.0f} deg, {near * 100:.0f} cm " \
           f"from its start; pot moved {pm * 100:.1f} cm, tilted {np.degrees(pt):.0f} deg)" + \
           (f"; failing: {', '.join(fails)}" if fails else "") + "."
    return ItemResult(sum(checks.values()) / 4, {"checks": checks, "can_tilt_deg": np.degrees(tl), "can_from_start_m":
                                                 near, "pot_moved_m": pm, "pot_tilt_deg": np.degrees(pt)}, note)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5, check_m1),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, check_m2, multiplier="progress"),
    Item("M3", "motion", "R hand", "Water runs \"from the spout onto the soil\": the outlet over the pot while pouring",
         4, check_m3),
    Item("M4", "motion", "L hand", "\"The left hand stays resting on the lap\"", 3, check_m4, gate=gate_e3,
         gate_label="E3"),
    Item("M5", "motion", "Body", "The whole action takes a person-like time", 3, check_m5),
    Item("M6", "motion", "R wrist", "The hand \"reaches to the watering can\"", 2, check_m6),
    Item("M7", "motion", "Body", "Physically plausible human motion", 4, check_m7, multiplier="progress"),
    Item("M8", "motion", "R hand", "The right hand \"returns to the lap\" (its original position)", 2, check_m8,
         gate=gate_e8, gate_label="E8"),
    # ---- Contact (30)
    Item("C1", "contact", "R fingers", "\"Grasps its handle\": the fingers under / around the top handle", 8, check_c1),
    Item("C2", "contact", "R hand", "The can is held with a person-like grip force", 6, check_c2, gate=gate_e3,
         gate_label="E3"),
    Item("C3", "contact", "R hand", "One pour: \"tilts the can ... until the soil is wet, tilts it back\"", 3, check_c3,
         gate=gate_e4, gate_label="E4"),
    Item("C4", "contact", "All links", "Only the right hand touches the can, and nothing else is touched", 6, check_c4,
         multiplier="progress"),
    Item("C5", "contact", "R hand", "The can is grasped, not pushed around before the grip closes", 4, check_c5,
         gate=gate_e2, gate_label="E2"),
    Item("C6", "contact", "R hand", "The right hand releases the can on the table", 3, check_c6),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Can", "The right hand alone lifts the can", 6, check_x1),
    Item("X2", "manipulation", "Can", "The can stays in the hand from lift to set-down", 4, check_x2, gate=gate_x1,
         gate_label="X1"),
    Item("X3", "manipulation", "Soil", "The soil is wet: water poured from the spout lies on the soil", 16, check_x3),
    Item("X4", "manipulation", "Scene", "\"Little or no water outside the pot\"", 8, check_x4, gate=gate_e4,
         gate_label="E4"),
    Item("X5", "manipulation", "Can", "The can is \"set down\" upright on the table", 6, check_x5, gate=gate_x1,
         gate_label="X1"),
    Item("X6", "manipulation", "Scene", "End state: can upright near its start, pot in place, hands off", 5, check_x6,
         gate=gate_x1, gate_label="X1"),
]


def build_rubric() -> Rubric:
    return Rubric(task="water_plant", title="Water a houseplant", items=list(ITEMS), events=list(EVENTS))
