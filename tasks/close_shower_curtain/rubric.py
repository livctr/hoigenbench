"""close_shower_curtain rubric (draft; status pending_physics): source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Curtain state from extra/curtain_verts (landmarks "lead", "hem"); the
tub from constants["tub"] (far wall x, inner face y, rim z, length span). Cloth measures: hoigenbench/taskkit/cloth.py.
v3 (2026-12-03): the liner hangs INSIDE the tub from the start (rod inside the
front wall, as a liner is installed), so E4 / X2 read the end state the tuck aimed at: after E3 the hem is inside the tub
along its length (it was kept inside while drawn, or pushed in: any manner), and X2 also needs it inside at the end. The
v2 precondition "hem outside at E3" and the hand-on-the-lower-curtain term are dropped.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.taskkit import cloth as CL
from hoigenbench.taskkit import rubric as K

CUR = "curtain"
HOLD_S = 0.2                 # chosen (as tv_remote)
LEAD_NEAR_M = 0.10           # chosen: a hold at the leading edge = contact point within 10 cm of the lead column
FAR_M = 0.10                 # chosen: "to the far wall" = the lead column's mean x within 10 cm of the far wall
HEM_IN = 0.80                # chosen: tucked = >= 80 % of the hem vertices inside the tub (behind the front wall's
                             # inner face, below the rim, between the end walls)
COVER_MIN = 0.90             # chosen: >= 90 % of the tub's long side (rim -> 1.9 m) covered
COVER_ZERO = 0.70            # chosen: X4's graded coverage: 0 at 70 %
RELEASE_S = 0.5              # chosen
SETTLE_V, SETTLE_S = 0.02, 0.5         # chosen
PULL_FULL, PULL_ZERO = 20.0, 40.0      # chosen: 12 rings x ~0.5 N drag (estimate) + the hem's friction on the tub
TIME_FULL, TIME_ZERO = 15.0, 35.0      # chosen: a person needs ~5-10 s (estimate, no timed data)
SAMPLE_S = 0.25              # chosen
HELD_TRAVEL = 0.70           # chosen: >= 70 % of the lead's travel while held
SMOOTH_FULL, SMOOTH_ZERO = -6.0, -12.0  # placeholder (taskkit check_smoothness defaults)


class Scene:
    def __init__(self, C):
        t = C["tub"]
        self.far_x = float(t["far_wall_x"])
        self.x0, self.x1 = (float(v) for v in t["inner_x"])
        self.inner_y = float(t["inner_y"])
        self.back_y = float(t["back_y"])
        self.rim_z = float(t["rim_z"])
        self.cover = np.asarray(t["cover_polygon_xz"], float)
        self.cover_y = (float(t["cover_y"][0]), float(t["cover_y"][1]))
        c = C["objects"][CUR]
        self.ent = c.get("entity", CUR)
        self.lead = CL.landmark_idx(c, "lead")
        self.hem = CL.landmark_idx(c, "hem")
        self.rings = list(c.get("ring_entities", []))
        self.tub = t.get("entity", "tub")


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def V(ctx):
    return CL.verts(ctx, CUR)


def holds_any(ctx):
    s = sc(ctx)
    return ctx.memo("holds", lambda: CL.holds(ctx, "R", s.ent) | CL.holds(ctx, "L", s.ent))


def lead_x(ctx):
    s = sc(ctx)
    return ctx.memo("lead_x", lambda: V(ctx)[:, s.lead, 0].mean(1))


def hem_in(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        H = V(ctx)[:, s.hem]
        inside = (H[..., 1] > s.inner_y) & (H[..., 1] < s.back_y) & (H[..., 2] < s.rim_z) & \
                 (H[..., 0] > s.x0) & (H[..., 0] < s.x1)
        return inside.mean(1)
    return ctx.memo("hem_in", build)


def coverage_rows(ctx):
    def build():
        s = sc(ctx)
        Vt, F = V(ctx), CL.faces(ctx, CUR)
        fr = CL.sample_frames(ctx, SAMPLE_S)
        cov = np.array([CL.coverage(Vt[f], F, s.cover, plane=CL.XZ,
                                    depth=(np.array([0, 1.0, 0]), s.cover_y[0], s.cover_y[1]))["frac"] for f in fr])
        return fr, cov
    return ctx.memo("cov", build)


def _samples_mask(ctx, fr, ok):
    m = np.zeros(ctx.T, bool)
    m[fr[ok]] = True
    return m


def spans_mask(ctx):
    s = sc(ctx)
    fr, cov = coverage_rows(ctx)
    return ctx.memo("spans", lambda: (lead_x(ctx) >= s.far_x - FAR_M) & _samples_mask(ctx, fr, cov >= COVER_MIN))


def hands_off(ctx):
    s = sc(ctx)
    return ctx.memo("off", lambda: ~ctx.ct.c(K.hand("R").links + K.hand("L").links, s.ent))


def hold_at_lead(ctx, hand):
    def build():
        s = sc(ctx)
        H = K.hand(hand)
        h = CL.holds(ctx, hand, s.ent)
        p = CL._mean_point(ctx, H.phalanges("thumb") + H.phalanges("index") + H.phalanges("middle"), s.ent)
        d = np.linalg.norm(V(ctx)[:, s.lead] - p[:, None, :], axis=-1).min(1)
        return h & np.where(np.isfinite(d), d <= LEAD_NEAR_M, False)
    return ctx.memo(("lead_hold", hand), build)


# ---- events --------------------------------------------------------------------------------------------------------
def e1(ctx):
    c = [x for x in (K.onset(ctx, "R", 0), K.onset(ctx, "L", 0)) if x is not None]
    return min(c) if c else None


def e2(ctx):
    return B.first_held(holds_any(ctx), ctx.hz, HOLD_S, 0)


def held_travel_frac(ctx) -> np.ndarray:
    """(T,) fraction of the leading edge's travel so far done while a hand held the curtain."""
    def build():
        lx = lead_x(ctx)
        dx = np.abs(np.diff(lx, prepend=lx[0]))
        tot, held = np.cumsum(dx), np.cumsum(dx * holds_any(ctx))
        return np.where(tot > 1e-6, held / np.maximum(tot, 1e-12), 0.0)
    return ctx.memo("held_travel", build)


def e3(ctx):
    """Drawn to the far wall: after a hold, with >= 70 % of the lead's travel done while held, the lead within 10 cm of
    the far wall and the side >= 90 % covered."""
    f2 = ctx.event("E2")
    return None if f2 is None else B.first_true(spans_mask(ctx) & (held_travel_frac(ctx) >= HELD_TRAVEL), f2 + 1)


def e4(ctx):
    """Hem inside the tub (v3): from E3 on, >= 80 % of the hem inside the tub (behind the front wall's
    inner face, below the rim, between the end walls). Kept inside while drawn or pushed in: the manner is free."""
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    return B.first_true(hem_in(ctx) >= HEM_IN, f3)


def e5(ctx):
    """Released, spanning: after E3 (and after E4 if the hem was inside), the curtain spans the tub, no hand for 0.5 s,
    still. Not chained on the hem (release, return and time stand on their own)."""
    m = spans_mask(ctx) & CL.settled(ctx, CUR, SETTLE_V, SETTLE_S)
    n = int(round(RELEASE_S * ctx.hz))
    off = np.convolve(hands_off(ctx).astype(int), np.ones(n, int))[:ctx.T] >= n
    f3, f4 = ctx.event("E3"), ctx.event("E4")
    if f3 is None:
        return None
    return B.first_true(m & off, B.after(max(f3, f4) if f4 is not None else f3))


def e6(ctx):
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), B.after(ctx.event("E5")))


# ---- items ---------------------------------------------------------------------------------------------------------
def check_lead(ctx) -> ItemResult:
    m = hold_at_lead(ctx, "R") | hold_at_lead(ctx, "L")
    ok = B.first_held(m, ctx.hz, HOLD_S, 0) is not None
    return ItemResult(float(ok), {}, f"The curtain was held at its leading edge (within {LEAD_NEAR_M * 100:.0f} cm): "
                                     f"{'yes' if ok else 'no'}.")


def check_pull(ctx) -> ItemResult:
    s = sc(ctx)
    f = ctx.ct.force(K.hand("R").links + K.hand("L").links, [s.ent] + s.rings)
    pk = float(f.max()) if len(f) else 0.0
    return ItemResult(B.ramp(pk, PULL_FULL, PULL_ZERO), {"peak_N": pk},
                      f"Peak hand force on the curtain: {pk:.1f} N (full credit <= {PULL_FULL:.0f} N, 0 at "
                      f"{PULL_ZERO:.0f} N).")


def check_reach_smooth(ctx) -> ItemResult:
    best = None
    for h in ("L", "R"):
        f = B.first_true(CL.holds(ctx, h, sc(ctx).ent), 0)
        if f is not None and (best is None or f < best[1]):
            best = (h, f)
    if best is None:
        return ItemResult(0.0, {}, "No hand reached and held the curtain.")
    h, f = best
    ld = K.ldlj(ctx, h, K.onset(ctx, h, 0, f), f)
    if ld is None or not np.isfinite(ld):
        return ItemResult(0.0, {}, "The reach could not be judged for smoothness.")
    return ItemResult(float(np.clip((ld - SMOOTH_ZERO) / (SMOOTH_FULL - SMOOTH_ZERO), 0, 1)), {"ldlj": ld},
                      f"Reach to the curtain: LDLJ {ld:.1f} (full >= {SMOOTH_FULL}, 0 at {SMOOTH_ZERO}).")


def check_spans(ctx) -> ItemResult:
    f = ctx.event("E3")
    if f is not None:
        return ItemResult(1.0, {"E3": f}, f"The curtain spanned the tub (leading edge at the far wall) at {ctx.fmt_t(f)}.")
    s = sc(ctx)
    return ItemResult(0.0, {"max_lead_x": float(lead_x(ctx).max())},
                      f"The leading edge never reached the far wall after a hold (furthest {lead_x(ctx).max():.2f} m, "
                      f"wall at {s.far_x:.2f} m).")


def check_tuck(ctx) -> ItemResult:
    """v3: the hem inside the tub along its length after the draw (E4) AND at the end (it hangs inside, not left over
    the rim)."""
    f = ctx.event("E4")
    end = float(hem_in(ctx)[-1])
    if f is not None and end >= HEM_IN:
        return ItemResult(1.0, {"E4": f, "end_hem_in": end},
                          f"The hem hung inside the tub from {ctx.fmt_t(f)} and at the end ({end:.0%} of it inside).")
    return ItemResult(0.0, {"E4": f, "end_hem_in": end, "max_hem_in": float(hem_in(ctx).max())},
                      f"The hem was not inside the tub along its length after the draw and at the end ({end:.0%} inside "
                      f"at the end; needs {HEM_IN:.0%}).")


def check_end(ctx) -> ItemResult:
    s = sc(ctx)
    fr, cov = coverage_rows(ctx)
    parts = {"coverage": B.ramp(1 - float(cov[-1]), 1 - COVER_MIN, 1 - COVER_ZERO),
             "at the far wall": float(lead_x(ctx)[-1] >= s.far_x - FAR_M),
             "hem inside": float(hem_in(ctx)[-1] >= HEM_IN),
             "released": float(hands_off(ctx)[-1])}
    return ItemResult(float(np.mean(list(parts.values()))), parts,
                      f"At the end: side {cov[-1]:.0%} covered, leading edge at the far wall "
                      f"{'yes' if parts['at the far wall'] else 'no'}, hem {hem_in(ctx)[-1]:.0%} inside, released "
                      f"{'yes' if parts['released'] else 'no'}.")


def _home_both(ctx) -> ItemResult:
    r = K.check_home("R")(ctx)
    l = K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.evidence, "L": l.evidence}, f"{r.note} {l.note}")


ALLOWED = {**K.ALLOWED_STANDING, "R_hand": [CUR, "rod", "tub:top"], "L_hand": [CUR, "rod", "tub:top"]}


def build_rubric() -> Rubric:
    g = K.gate_event
    events = [
        Event("E1", "Movement onset", e1, "a wrist moves > 5 cm/s for 0.1 s"),
        Event("E2", "Curtain held", e2, "a hand holds the curtain (pinch / gather) >= 0.2 s"),
        Event("E3", "Drawn across the tub", e3, "after E2: lead within 10 cm of the far wall, side >= 90 % covered"),
        Event("E4", "Hem inside the tub", e4, "from E3 on: >= 80 % of the hem inside the tub (kept in or pushed in)"),
        Event("E5", "Released, spanning", e5, "after E3 (and E4 if any): spans, no hand 0.5 s, still"),
        Event("E6", "Hands home", e6, "after E5: both wrists within 5 cm and 30 deg of their start"),
    ]
    order = [("E1", "<=", "E2"), ("E2", "<", "E3"), ("E3", "<=", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6")]
    items = [
        Item("M1", "motion", "Body", "Phases happen in the stated order", 5, K.check_order(order)),
        Item("M2", "motion", "Body", "The person stays standing in place", 4, K.check_standing(),
             multiplier="progress"),
        Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
             K.check_time_band("E1", "E5", TIME_FULL, TIME_ZERO), gate=g("E5"), gate_label="E5"),
        Item("M4", "motion", "Body", "Physically plausible human motion", 5,
             K.check_plausibility(objects=(CUR,), furniture=()), multiplier="progress"),
        Item("M5", "motion", "Hands", "A smooth reach to the curtain", 2, check_reach_smooth, gate=g("E2"),
             gate_label="E2"),
        Item("M6", "motion", "Hands", "Both hands return", 5, _home_both, gate=g("E5"), gate_label="E5"),
        Item("C1", "contact", "Hands", "The leading edge is grasped", 10, check_lead, gate=g("E2"), gate_label="E2"),
        Item("C2", "contact", "Hands", "Light pull: the rings slide easily", 6, check_pull, gate=g("E2"),
             gate_label="E2"),
        Item("C3", "contact", "All links", "Only the hands touch the curtain, rod and rim", 6,
             K.check_allowed_contacts(ALLOWED), multiplier="progress"),
        Item("C4", "contact", "Hands", "The hands let go of the closed curtain", 8,
             K.check_event("E5", "Released at {t}.", "The drawn curtain was not released (or never drawn across)."),
             gate=g("E3"), gate_label="E3"),
        Item("X1", "manipulation", "Curtain", "The curtain is slid across to the far wall", 15, check_spans),
        Item("X2", "manipulation", "Curtain", "The bottom hem hangs inside the tub along its length", 15, check_tuck),
        Item("X3", "manipulation", "Curtain", "End state: spans the tub with its hem inside (success)", 15, check_end,
             gate=g("E3"), gate_label="E3"),
    ]
    return Rubric(task="close_shower_curtain", title="Close the shower curtain", items=items, events=events)
