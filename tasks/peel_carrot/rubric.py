"""peel_carrot rubric (ADL-050; 2026-11-14; DRAFT): tasks/peel_carrot/source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The scene numbers come from log.constants (the carrot's length and
radii, the peeler's blade entity). The thresholds are labelled in source/rubric.md section 5.
Mechanism kind M0: the carrot is rigid and nothing is removed. "Most of the carrot's skin removed" is scored as a
measured proxy, the share of the peelable surface swept by the blade in peeling strokes:
- the blade presses on the carrot with >= F_CUT;
- it slides along the carrot at >= V_MIN;
- the left hand holds the carrot;
- the right hand holds the peeler.

Judgment calls (numbering as source/rubric.md section 6):
  1. The right hand peels and the left hand holds the carrot by one end. The scene puts the crown on the left.
  2. A stroke sweeps a strip STRIP_W wide on the carrot's surface. The blade bites across about that width on a
     round carrot (estimate).
  3. Strokes in either direction peel (X3). "Away from your hand" is manner (M3), so it never gates the outcome.
  4. The peelable surface is the lateral surface from HELD_M past the held end to the other end. "Most" = 75 %.
  5. "Rotating as you go": the carrot turns >= 270 deg in total about its axis during the peeling (C6).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180              # chosen (unit conversion)
HOLD_S = 0.2                   # chosen (as drink_water / tv_remote)
F_CUT = 1.0                    # chosen: a stroke peels only with >= 1 N of blade-carrot normal force
V_MIN = 0.02                   # chosen: ... while the contact slides along the carrot at >= 2 cm/s
STRIP_W = 0.015                # estimate: the width a swivel blade peels on a ~2.5 cm carrot (one strip)
S_BIN = 0.01                   # chosen: coverage grid, 1 cm along the axis ...
PHI_BINS = 24                  # chosen: ... x 15 deg around it
HELD_M = 0.03                  # chosen: the 3 cm next to the held end are not counted (the hand is there)
END_M = 0.06                   # chosen: "by one end" = the left hand's contacts within 6 cm of an end
COV_FULL = 0.75                # chosen: "most of the skin" = 75 % of the peelable surface
FIRST_STROKE_M = 0.03          # chosen: E5 = 3 cm of peeling stroke
TOWARD_FULL, TOWARD_ZERO = 0.10, 0.40   # chosen: the share of stroke length moving towards the holding hand (M3)
F_HI_FULL, F_HI_ZERO = 15.0, 30.0       # chosen: the median stroke force cap (C3), no human data
ROT_LO, ROT_FULL = 90 * DEG, 270 * DEG  # chosen: the carrot's total turn about its axis while peeling (C6)
BLADE_HAND_S = 0.5             # chosen: blade on the holding hand's links -> 0 credit at 0.5 s (C4)
TIME_FULL, TIME_ZERO = 45.0, 90.0       # estimate / chosen (M4): ~10-15 strokes of ~1.5 s, turns, pickup, put-down
LIFT_M = 0.03                  # chosen (kit default)


class Scene:
    def __init__(self, C: dict):
        objs = C["objects"]
        self.carrot = next(k for k, v in objs.items() if v.get("kind") == "carrot")
        self.peeler = next(k for k, v in objs.items() if v.get("kind") == "swivel_peeler")
        self.board = next((k for k, v in objs.items() if v.get("catalog") == "cutting_board" or k == "board"), None)
        c = objs[self.carrot]
        self.L, self.R, self.r = float(c["length"]), float(c["r_crown"]), float(c["r_tip"])
        self.blade = objs[self.peeler]["blade"]["entity"]
        self.z_T = float(C["table"]["z_top"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def ents(ctx, name):
    return K.obj_entities(ctx, name)


def grip_peeler(ctx):
    return K.grasped_by(ctx, "R", sc(ctx).peeler, min_fingers=2)


def left_on_carrot(ctx) -> dict:
    """Per frame: does a left-hand link touch the carrot, and the mean axial position s of those contacts."""
    def build():
        s = sc(ctx)
        ct = ctx.ct
        links = K.hand("L").links
        idx = ct.records(links, ents(ctx, s.carrot))
        idx = idx[ct.force_[idx] > K.BODY_TOUCH_N] if len(idx) else idx
        touch = np.zeros(ctx.T, bool)
        smean = np.full(ctx.T, np.nan)
        if len(idx):
            p, q = K.obj_pose(ctx, s.carrot)
            f = ct.frame[idx]
            loc = S.qinvrot(q[f], ct.point_[idx] - p[f])
            num = np.bincount(f, weights=loc[:, 0], minlength=ctx.T)[:ctx.T]
            cnt = np.bincount(f, minlength=ctx.T)[:ctx.T]
            touch = cnt > 0
            smean[touch] = num[touch] / cnt[touch]
            touch = touch & K.touching(ctx, links, ents(ctx, s.carrot))
        return {"touch": touch, "s": smean}
    return ctx.memo("left_on_carrot", build)


def held_end(ctx) -> float:
    """0 (the crown) or L (the tip): the end the left hand holds (nearest the mean of its contacts)."""
    def build():
        lo = left_on_carrot(ctx)
        sv = lo["s"][lo["touch"]]
        return 0.0 if len(sv) == 0 or float(np.nanmean(sv)) <= sc(ctx).L / 2 else sc(ctx).L
    return ctx.memo("held_end", build)


def holds_by_end(ctx) -> np.ndarray:
    def build():
        lo = left_on_carrot(ctx)
        L = sc(ctx).L
        near = np.nan_to_num(np.minimum(np.abs(lo["s"]), np.abs(L - lo["s"])), nan=9.0) <= END_M
        return lo["touch"] & near
    return ctx.memo("by_end", build)


def blade_track(ctx) -> dict:
    """Per frame: blade-carrot normal force, the contact's axial position s and azimuth phi (carrot frame), and the
    axial sliding speed v (m/s, 0 where the previous frame had no contact)."""
    def build():
        s = sc(ctx)
        ct = ctx.ct
        F = K.force(ctx, s.blade, ents(ctx, s.carrot))
        sp = np.full(ctx.T, np.nan)
        ph = np.full(ctx.T, np.nan)
        idx = ct.records(s.blade, ents(ctx, s.carrot))
        if len(idx):
            p, q = K.obj_pose(ctx, s.carrot)
            f = ct.frame[idx]
            w = np.maximum(ct.force_[idx], 1e-9)
            loc = S.qinvrot(q[f], ct.point_[idx] - p[f])
            W = np.bincount(f, weights=w, minlength=ctx.T)[:ctx.T]
            m = W > 0
            xs = np.bincount(f, weights=w * loc[:, 0], minlength=ctx.T)[:ctx.T]
            ys = np.bincount(f, weights=w * loc[:, 1], minlength=ctx.T)[:ctx.T]
            zs = np.bincount(f, weights=w * loc[:, 2], minlength=ctx.T)[:ctx.T]
            sp[m] = xs[m] / W[m]
            ph[m] = np.arctan2(zs[m], ys[m])
        v = np.zeros(ctx.T)
        ok = np.isfinite(sp[1:]) & np.isfinite(sp[:-1])
        v[1:][ok] = (sp[1:][ok] - sp[:-1][ok]) * ctx.hz
        return {"F": F, "s": sp, "phi": ph, "v": v}
    return ctx.memo("blade_track", build)


def cutting(ctx) -> np.ndarray:
    """Frames in which the blade peels: force >= F_CUT, sliding >= V_MIN, the right hand on the peeler, the left
    hand on the carrot."""
    def build():
        b = blade_track(ctx)
        return (b["F"] >= F_CUT) & (np.abs(b["v"]) >= V_MIN) & np.isfinite(b["s"]) & grip_peeler(ctx).holds & \
            left_on_carrot(ctx)["touch"]
    return ctx.memo("cutting", build)


def stroke_runs(ctx) -> np.ndarray:
    """CHOICE PC-3: cutting frames that belong to a STROKE, i.e. a run of consecutive cutting
    frames whose blade contact gets >= FIRST_STROKE_M along the carrot from where the run began (E5's rule). A contact
    point flickering in place (no net travel) sweeps nothing."""
    def build():
        b, cut = blade_track(ctx), cutting(ctx)
        out = np.zeros(ctx.T, bool)
        sp = np.where(cut, b["s"], np.nan)
        for f0 in np.flatnonzero(cut & ~np.r_[False, cut[:-1]]):
            f1 = f0
            while f1 + 1 < ctx.T and cut[f1 + 1]:
                f1 += 1
            if np.nanmax(np.abs(sp[f0:f1 + 1] - sp[f0])) >= FIRST_STROKE_M:
                out[f0:f1 + 1] = True
        return out
    return ctx.memo("stroke_runs", build)


def coverage(ctx) -> np.ndarray:
    """(T,) cumulative share of the peelable surface swept so far (by frames of real strokes: CHOICE PC-3)."""
    def build():
        s = sc(ctx)
        b, cut = blade_track(ctx), stroke_runs(ctx)
        he = held_end(ctx)
        lo, hi = (HELD_M, s.L) if he == 0.0 else (0.0, s.L - HELD_M)
        nb = max(1, int(round((hi - lo) / S_BIN)))
        grid = np.zeros((nb, PHI_BINS), bool)
        centres = (np.arange(PHI_BINS) + 0.5) * 2 * np.pi / PHI_BINS - np.pi
        out = np.zeros(ctx.T)
        tot = grid.size
        n = 0
        for f in np.flatnonzero(cut):
            sf = b["s"][f]
            if not (lo <= sf <= hi):
                out[f] = n / tot
                continue
            i = min(nb - 1, int((sf - lo) / S_BIN))
            r = s.R + (s.r - s.R) * sf / s.L
            half = (STRIP_W / 2) / max(r, 1e-3)
            d = np.abs((centres - b["phi"][f] + np.pi) % (2 * np.pi) - np.pi)
            new = (d <= half) & ~grid[i]
            n += int(new.sum())
            grid[i] |= new
            out[f] = n / tot
        return np.maximum.accumulate(out)
    return ctx.memo("coverage", build)


def stroke_len(ctx) -> np.ndarray:
    def build():
        b, cut = blade_track(ctx), cutting(ctx)
        return np.cumsum(np.where(cut, np.abs(b["v"]) / ctx.hz, 0.0))
    return ctx.memo("stroke_len", build)


def hands_off(ctx, obj):
    return ctx.memo(("off", obj), lambda: ~K.touching(ctx, K.body_links(ctx), ents(ctx, obj)))


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    p, _ = K.link_pose(ctx, K.hand("R").palm)
    return B.first_true(p[:, 2] > sc(ctx).z_T)


def e3(ctx):
    s = sc(ctx)
    return K.ev(lambda c: K.lifted(c, s.peeler, LIFT_M) & grip_peeler(c).holds & K.only_hand_touches(c, "R", s.peeler),
                after="E2")(ctx)


def e4(ctx):
    return K.ev(lambda c: holds_by_end(c) & K.grasped_by(c, "L", sc(c).carrot, min_fingers=1).holds,
                hold_s=HOLD_S)(ctx)


def e5(ctx):
    """CHOICE PC-2: the first frame at which ONE run of consecutive cutting frames has moved the blade's
    contact >= FIRST_STROKE_M along the carrot from where the run began (net travel, not summed |v|)."""
    if ctx.event("E3") is None or ctx.event("E4") is None:
        return None
    a = max(ctx.event("E3"), ctx.event("E4"))
    b, cut = blade_track(ctx), cutting(ctx).copy()
    cut[:a] = False
    sp = np.where(cut, b["s"], np.nan)
    start = np.flatnonzero(cut & ~np.r_[False, cut[:-1]])
    for f0 in start:
        f1 = f0
        while f1 + 1 < ctx.T and cut[f1 + 1]:
            f1 += 1
        hit = np.flatnonzero(np.abs(sp[f0:f1 + 1] - sp[f0]) >= FIRST_STROKE_M)
        if hit.size:
            return int(f0 + hit[0])
    return None


def e6(ctx):
    f5 = ctx.event("E5")
    return None if f5 is None else B.first_true(coverage(ctx) >= COV_FULL, f5)


def e7(ctx):
    s = sc(ctx)
    start = ctx.event("E5") if ctx.event("E5") is not None else ctx.event("E3")
    if start is None:
        return None
    sup = ["table"] + ([s.board] if s.board else [])
    m = K.placed(ctx, s.peeler, support=sup, hands_off=True)
    return B.first_held(m, ctx.hz, HOLD_S, start + 1)


def e8(ctx):
    s = sc(ctx)
    start = ctx.event("E5") if ctx.event("E5") is not None else ctx.event("E4")
    if start is None or not s.board:
        return None
    m = K.placed(ctx, s.carrot, support=[s.board], hands_off=True)
    return B.first_held(m, ctx.hz, HOLD_S, start + 1)


def e9(ctx):
    a = [ctx.event("E7"), ctx.event("E8")]
    if any(f is None for f in a):
        return None
    return B.first_held(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), ctx.hz, HOLD_S, max(a) + 1)


EVENTS = [
    Event("E1", "R hand up", e1, "R wrist above the table top"),
    Event("E2", "R grasps peeler", K.ev(lambda c: grip_peeler(c).holds, hold_s=HOLD_S),
          "right thumb opposing >= 2 long fingers on the peeler, held 0.2 s"),
    Event("E3", "Peeler lifted", e3, "after E2: the peeler 3 cm up, off its support, the right hand alone on it"),
    Event("E4", "L holds the carrot by one end", e4, "left thumb opposing >= 1 finger on the carrot, contacts within "
          "6 cm of an end, held 0.2 s"),
    Event("E5", "First peeling stroke", e5, "after E3 and E4: 3 cm of blade stroke on the carrot (force >= 1 N, "
          "sliding >= 2 cm/s, both hands holding)"),
    Event("E6", "Carrot peeled", e6, "after E5: 75 % of the peelable surface swept"),
    Event("E7", "Peeler put down", e7, "after E5 (or E3): resting on the table or board, still, untouched 0.2 s"),
    Event("E8", "Carrot left on the board", e8, "after E5 (or E4): on the board, still, untouched 0.2 s"),
    Event("E9", "Hands home", e9, "after E7 and E8: both wrists within 5 cm / 30 deg of their start, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def check_m3(ctx):
    b, cut = blade_track(ctx), cutting(ctx)
    away = 1.0 if held_end(ctx) == 0.0 else -1.0
    v = b["v"][cut] * away
    tot = float(np.abs(v).sum())
    if tot <= 0:
        return ItemResult(0.0, {}, "No peeling stroke to judge.")
    toward = max(0.0, float(-v[v < 0].sum()) / tot)
    return ItemResult(B.ramp(toward, TOWARD_FULL, TOWARD_ZERO), {"toward_frac": toward},
                      f"{toward:.0%} of the peeling stroke length moved towards the holding hand (full credit <= "
                      f"{TOWARD_FULL:.0%}, 0 at {TOWARD_ZERO:.0%}).")


def check_c2(ctx):
    cut = cutting(ctx)
    if cut.sum() == 0:
        return ItemResult(0.0, {}, "No peeling stroke.")
    frac = float(holds_by_end(ctx)[cut].mean())
    return ItemResult(B.ramp(1 - frac, 0.10, 0.50), {"by_end_frac": frac},
                      f"The left hand held the carrot by one end (contacts within {END_M * 100:.0f} cm of it) on "
                      f"{frac:.0%} of the peeling frames (full credit >= 90 %, 0 at <= 50 %).")


def check_c3(ctx):
    b, cut = blade_track(ctx), cutting(ctx)
    if cut.sum() == 0:
        return ItemResult(0.0, {}, "No peeling stroke.")
    med = float(np.median(b["F"][cut]))
    return ItemResult(B.ramp(med, F_HI_FULL, F_HI_ZERO), {"median_N": med},
                      f"Median blade force while peeling {med:.1f} N (full credit <= {F_HI_FULL:g} N, 0 at "
                      f"{F_HI_ZERO:g} N).")


def check_c4(ctx):
    s = sc(ctx)
    m = K.touching(ctx, K.hand("L").links, s.blade)
    Tb = float(m.sum() / ctx.hz)
    return ItemResult(B.ramp(Tb, 0.0, BLADE_HAND_S), {"blade_on_left_hand_s": Tb},
                      f"The blade touched the holding hand for {Tb:.2f} s (full credit 0 s, 0 at {BLADE_HAND_S} s).")


def check_c6(ctx):
    s = sc(ctx)
    a, b_ = ctx.event("E5"), ctx.event("E7")
    if a is None:
        return ItemResult(0.0, {}, "No peeling: rotation not judged.")
    hi = b_ if b_ is not None else ctx.T - 1
    _, q = K.obj_pose(ctx, s.carrot)
    qq = q[a:hi + 1]
    if len(qq) < 2:
        return ItemResult(0.0, {}, "Too short.")
    # CHOICE PC-1: the RANGE of the carrot's signed roll about its own axis (body x) over [E5, E7], read
    # from the orientation relative to E5 (swing-twist, path-independent) and unwrapped; rocking back and forth or
    # sensor noise no longer adds up
    rel = S.qmul(np.broadcast_to(S.qconj(qq[0]), qq.shape), qq)
    tw = np.unwrap(2 * np.arctan2(rel[:, 1], rel[:, 0]))
    roll = float(tw.max() - tw.min())
    return ItemResult(B.ramp(-roll, -ROT_FULL, -ROT_LO), {"roll_deg": np.degrees(roll)},
                      f"The carrot turned {np.degrees(roll):.0f} deg about its axis while peeling (full credit >= "
                      f"{np.degrees(ROT_FULL):.0f} deg, 0 at <= {np.degrees(ROT_LO):.0f} deg).")


def _binary(eid, yes, no):
    def check(ctx):
        f = ctx.event(eid)
        return ItemResult(float(f is not None), {eid: f}, (yes.format(t=ctx.fmt_t(f)) if f is not None else no))
    return check


def check_x3(ctx):
    c = float(coverage(ctx)[-1])
    return ItemResult(min(1.0, c / COV_FULL), {"coverage": c},
                      f"{c:.0%} of the peelable surface swept by the blade in peeling strokes (full credit at "
                      f"{COV_FULL:.0%}; a proxy: nothing is removed in the simulation).")


def check_x4(ctx):
    s = sc(ctx)
    sl = ctx.window("E4", None)
    off = K.touching(ctx, ents(ctx, s.carrot), ["table", "floor"])[sl]
    frac = float(off.mean()) if len(off) else 0.0
    return ItemResult(B.ramp(frac, 0.01, 0.10), {"off_board_frac": frac},
                      f"The carrot touched the table or floor (off the board) on {frac:.1%} of frames after E4 "
                      "(full credit <= 1 %, 0 at 10 %).")


def check_x5(ctx):
    s = sc(ctx)
    sup = ["table"] + ([s.board] if s.board else [])
    on = bool(K.touching(ctx, ents(ctx, s.peeler), sup)[-1])
    off = bool(hands_off(ctx, s.peeler)[-1])
    return ItemResult(0.5 * on + 0.5 * (on and off), {"down": on, "untouched": off},
                      f"At the end the peeler is {'down on the table / board' if on else 'not put down'}"
                      f"{' and released' if on and off else ''}.")


def check_x6(ctx):
    s = sc(ctx)
    on = bool(s.board and K.touching(ctx, ents(ctx, s.carrot), [s.board])[-1])
    off = bool(hands_off(ctx, s.carrot)[-1])
    return ItemResult(0.5 * on + 0.5 * (on and off), {"on_board": on, "untouched": off},
                      f"At the end the carrot is {'on the board' if on else 'not on the board'}"
                      f"{' and released' if on and off else ''}.")


def _allowed(ctx):
    s = sc(ctx)
    a = dict(K.ALLOWED_SEATED)
    sup = ["table:top"] + ([f"{s.board}:top"] if s.board else [])
    a["R_hand"] = ents(ctx, s.peeler) + sup
    a["L_hand"] = ents(ctx, s.carrot) + sup
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E5"), ("E4", "<", "E5"), ("E5", "<", "E6"),
         ("E6", "<", "E7"), ("E5", "<", "E8"), ("E7", "<", "E9"), ("E8", "<", "E9")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "R hand", "\"Peel strokes away from your hand\"", 5, check_m3,
         gate=K.gate_event("E5", "first stroke"), gate_label="E5"),
    Item("M4", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E2"), "E9", TIME_FULL, TIME_ZERO)),
    Item("M5", "motion", "R wrist", "The right hand reaches for the peeler", 2, K.check_path_ratio("R", "E2")),
    Item("M6", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility(objects=("carrot", "peeler", "board"), reach=("R", ("onset", "E2"), "E2")),
         multiplier="progress"),
    Item("M7", "motion", "R hand", "The right hand returns to the lap", 2, K.check_home("R"),
         gate=K.gate_event("E7", "peeler put down"), gate_label="E7"),
    Item("M8", "motion", "L hand", "The left hand returns to the lap", 2, K.check_home("L"),
         gate=K.gate_event("E8", "carrot left on the board"), gate_label="E8"),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "The right hand holds the peeler from pickup to put-down", 6,
         K.check_predicate(grip_peeler, "E3", "E7", at="E2", what="the peeler grip")),
    Item("C2", "contact", "L hand", "\"Hold the carrot by one end\" while peeling", 6, check_c2,
         gate=K.gate_event("E5", "first stroke"), gate_label="E5"),
    Item("C3", "contact", "R hand", "Peeling strokes use a person-like force", 5, check_c3,
         gate=K.gate_event("E5", "first stroke"), gate_label="E5"),
    Item("C4", "contact", "L hand", "The blade never touches the holding hand", 4, check_c4,
         gate=K.gate_event("E5", "first stroke"), gate_label="E5"),
    Item("C5", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C6", "contact", "L hand", "\"Rotating as you go\": the carrot is turned between strokes", 4, check_c6,
         gate=K.gate_event("E5", "first stroke"), gate_label="E5"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Peeler", "The right hand picks up the peeler", 6,
         _binary("E3", "The right hand picked up the peeler at {t}.", "The peeler was not picked up by the right hand.")),
    Item("X2", "manipulation", "Carrot", "The left hand holds the carrot by one end", 5,
         _binary("E4", "The left hand took the carrot by one end at {t}.", "The left hand never held the carrot by an end.")),
    Item("X3", "manipulation", "Carrot", "Most of the skin is removed (swept-surface proxy)", 18, check_x3),
    Item("X4", "manipulation", "Carrot", "The carrot stays on the board", 6, check_x4,
         gate=K.gate_event("E4", "carrot held"), gate_label="E4"),
    Item("X5", "manipulation", "Peeler", "End state: the peeler put down, released", 5, check_x5,
         gate=K.gate_event("E3", "peeler lifted"), gate_label="E3"),
    Item("X6", "manipulation", "Carrot", "End state: the carrot on the board, released", 5, check_x6,
         gate=K.gate_event("E4", "carrot held"), gate_label="E4"),
]


def build_rubric() -> Rubric:
    return Rubric(task="peel_carrot", title="Peel a carrot", items=list(ITEMS), events=list(EVENTS))
