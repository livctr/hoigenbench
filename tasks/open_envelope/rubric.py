"""open_envelope rubric (ADL-022; 2026-11-15): tasks/open_envelope/source/rubric.md on logs.

Physics (task.yaml v2): the envelope is builder f9_slit_envelope, paper plates whose top fold the opener's
blade separates by the stress-driven fracture law (rule 3f), with a tri-folded letter inside that logs
extra/letter_verts. (Written against this planned physics; on the old rigid stand-in no slit event could fire.)
The rubric reads the opener's frame and blade (catalog letter_opener: blade box, tip at local +x), the envelope's frame
and dims (+y = the top edge), contacts, and extra/letter_verts. No logic change in v2.

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand slits; the other may steady the envelope (manner, C1).
  2. "Slide it under the flap and slit the top edge" = the blade inside the envelope (between its faces) within 15 mm of
     the top edge, touching the envelope, while a hand holds the opener; "slit" = such blade positions cover >= 85 % of
     the edge's length (1 cm bins; repeats do not count).
  3. "Pull out the letter" = no letter landmark left inside the envelope (its footprint and within 2 cm of its plane),
     a hand on the letter.
  4. "Unfold it flat on the desk" = after the letter is out (E5), the landmarks span >= 95 % of the sheet's length, all
     within 8 mm of the desk top (lying partly over the envelope is allowed), released 0.5 s and still, a hand on it in
     the second before.
  5. The opener may end anywhere at rest (the ADL does not say where it goes); the hands end on the lap.
  6. "Original position" = each wrist's t = 0 pose.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

HOLD_S = 0.2                 # chosen (as drink_water / tv_remote)
REST_S = 0.5                 # chosen: released / resting = no hand for 0.5 s
CARRY_S = 1.0                # chosen: a hand on the letter within 1 s before it came to rest (recurring hole 7)
EDGE_BAND = 0.015            # chosen: "at the top edge" = the blade point within 15 mm inside the top edge
BIN_M = 0.01                 # chosen: the slit is tallied in 1 cm bins along the edge
SLIT_FULL = 0.85             # derived / chosen: the 215.9 mm-wide letter (folded 93 mm tall) leaves a 241 mm No. 10
                             # envelope through a slit of ~0.9 of the edge; 0.85 allows the paper to bend (chosen)
OUT_Z = 0.02                 # chosen: a letter landmark more than 2 cm off the envelope's plane is not inside it
FLAT_SPAN = 0.95             # chosen: unfolded = the landmarks span >= 95 % of the 279.4 mm length (folded: 33 %)
FLAT_Z = 0.008               # chosen: flat on the desk = every landmark within 8 mm of the desk top
LETTER_L = 0.2794            # derived: US letter 8.5 x 11 in (ANSI/ASME Y14.1; catalog.d/A31.yaml ansi_letter)
LETTER_STILL = 0.01          # chosen: the landmarks' mean speed < 1 cm/s = still
STEADY_FULL, STEADY_ZERO = 0.7, 0.2    # chosen: share of the slitting frames with the other hand on the envelope
HANDLE_X = -0.02             # derived: catalog letter_opener handle capsule spans local x -0.108..-0.022 (blade > 0)
HANDLE_FULL, HANDLE_ZERO = 0.9, 0.5    # chosen: share of the hand-opener force on the handle while slitting
PUSH_FULL, PUSH_ZERO = 10.0, 25.0      # chosen: peak NET opener force on the envelope while slitting; no sourced
                                       # paper-slitting force for a letter opener was found (estimate: a few N)
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)      # derived full band 4.5-6.2 (the grip-load v2, AUTHORING 7.4; the 40 g opener is
                                       # above the ~25 g light-object limit) / chosen 0-points
TIME_FULL, TIME_ZERO = 40.0, 75.0      # estimate / chosen: ~3 s take + 2 s insert + 5 s slit + 4 s pull + 6 s unfold
                                       # + 3 s return ~ 25-30 s; no timed data
OBJ_TOUCH_N = 0.01           # as drink_water CHOICE 10: object-object / object-furniture contacts
LETTER = "letter"            # the planned letter's entity name (absent today: K.touching then returns all False)


class Scene:
    def __init__(self, ctx):
        C = ctx.C
        objs = C["objects"]
        self.env = next(k for k, v in objs.items() if str(v.get("catalog", "")).startswith("envelope")
                        or k == "envelope")
        self.opener = next(k for k, v in objs.items() if v.get("catalog") == "letter_opener")
        sz = objs[self.env]["dims"]["size"]
        self.hx, self.hy, self.th = float(sz[0]) / 2, float(sz[1]) / 2, float(sz[2])
        bl = next(p for p in objs[self.opener]["catalog_parts"] if p["name"] == "blade")
        c, s = np.asarray(bl["pos"], float), np.asarray(bl["size"], float)
        xs = c[0] + s[0] - np.array([0.0, 0.01, 0.02, 0.03, 0.04])      # the tip and the 4 cm behind it
        self.blade = np.stack([xs, np.zeros(5), np.full(5, c[2])], 1)
        self.z_T = float(C["table"]["z_top"])
        self.has_letter = "extra/letter_verts" in ctx.log.arrays
        self.has_cut = "extra/envelope_cut_intact" in ctx.log.arrays    # v3: the fold's fracture readout
        L = objs.get(LETTER, {}).get("dims", {}).get("size")
        self.letter_l = float(max(L)) if L else LETTER_L


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx))


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def hand_on(ctx, ent) -> np.ndarray:
    return ctx.memo(("hand_on", ent), lambda: K.touching(ctx, hands(ctx), [ent]))


def opener_grasp(ctx) -> dict:
    s = sc(ctx)
    return ctx.memo("og", lambda: {sd: K.grasped_by(ctx, sd, s.opener, min_fingers=2).holds for sd in ("R", "L")})


def opener_side(ctx, f=None) -> str:
    g = opener_grasp(ctx)
    if f is not None:
        return "R" if g["R"][f] or not g["L"][f] else "L"
    return "R" if g["R"].sum() >= g["L"].sum() else "L"


def to_env(ctx, P) -> np.ndarray:
    """World points (T, n, 3) into the envelope's frame."""
    pe, qe = K.obj_pose(ctx, sc(ctx).env)
    T, n = P.shape[:2]
    d = (P - pe[:, None, :]).reshape(-1, 3)
    return S.qinvrot(np.repeat(qe, n, axis=0), d).reshape(T, n, 3)


def blade_env(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, s.opener)
        T, n = len(p), len(s.blade)
        w = np.repeat(p, n, axis=0) + S.qrot(np.repeat(q, n, axis=0), np.tile(s.blade, (T, 1)))
        return to_env(ctx, w.reshape(T, n, 3))
    return ctx.memo("blade_env", build)


def in_band(ctx) -> np.ndarray:
    """(T, 5): the blade point is between the envelope's faces within EDGE_BAND of the top edge (judgment call 2)."""
    def build():
        s = sc(ctx)
        L = blade_env(ctx)
        return ((np.abs(L[..., 0]) <= s.hx) & (L[..., 1] <= s.hy) & (L[..., 1] >= s.hy - EDGE_BAND)
                & (np.abs(L[..., 2] - s.th / 2) < s.th / 2))
    return ctx.memo("in_band", build)


def slit_frames(ctx) -> np.ndarray:
    """Frames on which the blade is under the flap at the top edge, touching the envelope, the opener held."""
    def build():
        s = sc(ctx)
        g = opener_grasp(ctx)
        held = g["R"] | g["L"]
        t = K.touching(ctx, [s.opener], [s.env], threshold=OBJ_TOUCH_N)
        f2 = ctx.event("E2")
        m = in_band(ctx).any(axis=1) & t & held
        if f2 is None:
            return np.zeros(ctx.T, bool)
        m[:f2] = False
        return m
    return ctx.memo("slit_frames", build)


def slit_cover(ctx) -> np.ndarray:
    """Running fraction of the top edge's 1 cm bins the blade has passed through (net: a bin counts once).
    v3 (2026-12-03), when the log carries the fold's fracture readout (extra/envelope_cut_intact):
    after E3, a bin counts on a frame with the blade point in the band and the opener held (no per-frame contact: a
    clean blade glides between the faces and touches only the fold's fibers, briefly), AND the cover is capped by the
    share of the fold's ligaments actually cut (read on frames with the opener held). Both must reach SLIT_FULL."""
    def build():
        s = sc(ctx)
        nb = max(1, int(round(2 * s.hx / BIN_M)))
        seen = np.zeros(nb, bool)
        out = np.zeros(ctx.T)
        ib, L = in_band(ctx), blade_env(ctx)
        if s.has_cut:
            f3 = ctx.event("E3")
            if f3 is None:
                return out
            g = opener_grasp(ctx)
            held = g["R"] | g["L"]
            m = ib.any(axis=1) & held
            m[:f3] = False
        else:
            m = slit_frames(ctx)
        for f in np.flatnonzero(m):
            x = L[f, ib[f], 0]
            seen[np.clip(((x + s.hx) / BIN_M).astype(int), 0, nb - 1)] = True
            out[f] = seen.mean()
        out = np.maximum.accumulate(out)
        if s.has_cut:
            cut = 1.0 - np.asarray(ctx.log.arrays["extra/envelope_cut_intact"], float)
            cut = np.where(held, cut, 0.0)
            cut[:f3] = 0.0
            out = np.minimum(out, np.maximum.accumulate(cut))
        return out
    return ctx.memo("slit_cover", build)


def letter_v(ctx) -> np.ndarray | None:
    if not sc(ctx).has_letter:
        return None
    return ctx.memo("lv", lambda: np.asarray(ctx.log.arrays["extra/letter_verts"], np.float64).reshape(ctx.T, -1, 3))


def letter_out(ctx) -> np.ndarray:
    """No landmark inside the envelope: within its footprint and within OUT_Z of its plane (judgment call 3)."""
    def build():
        V = letter_v(ctx)
        if V is None:
            return np.zeros(ctx.T, bool)
        s = sc(ctx)
        L = to_env(ctx, V)
        inside = (np.abs(L[..., 0]) <= s.hx) & (np.abs(L[..., 1]) <= s.hy) & (np.abs(L[..., 2]) <= OUT_Z)
        return ~inside.any(axis=1)
    return ctx.memo("letter_out", build)


def letter_flat(ctx) -> np.ndarray:
    def build():
        V = letter_v(ctx)
        if V is None:
            return np.zeros(ctx.T, bool)
        s = sc(ctx)
        span = np.linalg.norm(V[:, 9:12].mean(1) - V[:, 0:3].mean(1), axis=1)
        low = (V[..., 2] - s.z_T).max(axis=1) <= FLAT_Z
        return (span >= FLAT_SPAN * s.letter_l) & low
    return ctx.memo("letter_flat", build)


def letter_still(ctx) -> np.ndarray:
    V = letter_v(ctx)
    if V is None:
        return np.zeros(ctx.T, bool)
    v = np.linalg.norm(np.gradient(V.mean(1), axis=0), axis=1) * ctx.hz
    return v < LETTER_STILL


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = sc(ctx).z_T
    pr, _ = K.link_pose(ctx, K.hand("R").palm)
    pl, _ = K.link_pose(ctx, K.hand("L").palm)
    return B.first_true((pr[:, 2] > z) | (pl[:, 2] > z))


def e2(ctx):
    o = sc(ctx).opener
    return K.ev(lambda c: K.lifted(c, o) & hand_on(c, o), hold_s=HOLD_S, after="E1")(ctx)


def e3(ctx):
    return B.first_true(slit_frames(ctx))


def e4(ctx):
    if ctx.event("E3") is None:
        return None
    return B.first_true(slit_cover(ctx) >= SLIT_FULL)


def e5(ctx):
    f4 = ctx.event("E4")
    if f4 is None or not sc(ctx).has_letter:
        return None
    m = letter_out(ctx) & hand_on(ctx, LETTER)
    m[:f4 + 1] = False
    return B.first_true(m)


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    m = letter_flat(ctx) & ~hand_on(ctx, LETTER) & letter_still(ctx)
    f = B.first_held(m, ctx.hz, REST_S, f5 + 1)
    if f is None:
        return None
    w = int(round(CARRY_S * ctx.hz))
    return f if bool(hand_on(ctx, LETTER)[max(0, f - w):f + 1].any()) else None


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    s = sc(ctx)
    m = K.home_mask(ctx, "R") & K.home_mask(ctx, "L") & ~K.touching(ctx, hands(ctx), [s.env, s.opener, LETTER])
    return B.first_held(m, ctx.hz, HOLD_S, f6 + 1)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the desk top"),
    Event("E2", "Opener taken", e2, "after E1: the letter opener lifted >= 3 cm, a hand on it, 0.2 s"),
    Event("E3", "Blade under the flap", e3, "after E2: a blade point between the envelope's faces within 15 mm of the "
          "top edge, touching the envelope, the opener grasped"),
    Event("E4", "Envelope slit", e4, "after E3: the blade has passed through >= 85 % of the top edge (1 cm bins)"),
    Event("E5", "Letter out", e5, "after E4: no letter landmark inside the envelope, a hand on the letter"),
    Event("E6", "Letter unfolded flat", e6, "after E5: the letter spans >= 95 % of its length, within 8 mm of the desk, "
          "no hand 0.5 s, still; a hand on it in the second before"),
    Event("E7", "Hands home", e7, "after E6: both wrists home, hands off, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate(eid, what):
    return K.gate_event(eid, what)


def check_m4(ctx):
    side = opener_side(ctx)
    r = K.check_path_ratio(side, "E2")(ctx)
    return ItemResult(r.score, r.evidence, f"({'right' if side == 'R' else 'left'} hand, the opener) {r.note}")


def check_m5(ctx):
    s = sc(ctx)
    return K.check_plausibility(objects=(s.env, s.opener), reach=(opener_side(ctx), ("onset", "E2"), "E2"))(ctx)


def _slit_window(ctx) -> np.ndarray:
    m = slit_frames(ctx).copy()
    # CHOICE OE-Q1 (AUTHORING 14 hole 24): the slit goes on past E4 (85 % cover) to the end of the edge, so the
    # window runs to the letter out (E5), not to E4
    f5 = ctx.event("E5")
    if f5 is not None:
        m[f5 + 1:] = False
    return m


def check_c1(ctx):
    s = sc(ctx)
    m = _slit_window(ctx)
    g = opener_grasp(ctx)
    tR = K.touching(ctx, K.hand("R").links, [s.env])
    tL = K.touching(ctx, K.hand("L").links, [s.env])
    other = np.where(g["R"] | ~g["L"], tL, tR)          # the hand that does not hold the opener
    v = float(other[m].mean()) if m.any() else 0.0
    return ItemResult(B.ramp(-v, -STEADY_FULL, -STEADY_ZERO), {"steady_frac": v},
                      f"The other hand steadies the envelope on {v:.0%} of the slitting frames (full credit >= "
                      f"{STEADY_FULL:.0%}, 0 at {STEADY_ZERO:.0%}).")


def check_c2(ctx):
    """The opener is held by its handle, not the blade, while slitting (contact points in the opener's frame)."""
    s, ct = sc(ctx), ctx.ct
    m = _slit_window(ctx)
    idx = ct.records(hands(ctx), [s.opener])
    if len(idx) == 0 or not m.any():
        return ItemResult(0.0, {}, "No hand-opener contact while slitting.")
    idx = idx[m[ct.frame[idx]]]
    if len(idx) == 0:
        return ItemResult(0.0, {}, "No hand-opener contact while slitting.")
    p, q = K.obj_pose(ctx, s.opener)
    f = ct.frame[idx]
    loc = S.qinvrot(q[f], ct.point_[idx] - p[f])
    F = ct.force_[idx]
    v = float(F[loc[:, 0] <= HANDLE_X].sum() / max(F.sum(), 1e-9))
    return ItemResult(B.ramp(-v, -HANDLE_FULL, -HANDLE_ZERO), {"handle_frac": v},
                      f"{v:.0%} of the hand force on the opener is on its handle while slitting (full credit >= "
                      f"{HANDLE_FULL:.0%}, 0 at {HANDLE_ZERO:.0%}).")


def push_net(ctx) -> np.ndarray:
    """Per frame: the magnitude of the NET opener force on the envelope (recurring hole 2)."""
    def build():
        s, ct = sc(ctx), ctx.ct
        idx = ct.records([s.opener], [s.env])
        out = np.zeros(ctx.T)
        if len(idx) == 0:
            return out
        n = ct.outward_normal(idx, s.env)
        f, F = ct.frame[idx], ct.force_[idx]
        v = np.stack([np.bincount(f, weights=F * n[:, k], minlength=ctx.T)[:ctx.T] for k in range(3)], 1)
        return np.linalg.norm(v, axis=1)
    return ctx.memo("push", build)


def check_c3(ctx):
    m = _slit_window(ctx)
    pk = float(push_net(ctx)[m].max()) if m.any() else 0.0
    return ItemResult(B.ramp(pk, PUSH_FULL, PUSH_ZERO), {"peak_net_N": pk},
                      f"Peak net opener force on the envelope while slitting: {pk:.1f} N (full credit <= "
                      f"{PUSH_FULL:g} N, 0 at {PUSH_ZERO:g} N).")


def check_c5(ctx):
    return K.check_grip_band(opener_side(ctx), sc(ctx).opener, GRIP_BAND)(ctx)


def check_x3(ctx):
    c = float(slit_cover(ctx)[-1]) if ctx.event("E3") is not None else 0.0
    return ItemResult(min(1.0, c / SLIT_FULL), {"slit_frac": c},
                      f"The blade passed through {c:.0%} of the top edge (full credit >= {SLIT_FULL:.0%}).")


def check_x6(ctx):
    s = sc(ctx)
    flat = bool(letter_flat(ctx)[-1])
    free = not bool(K.touching(ctx, hands(ctx), [s.env, s.opener, LETTER])[-1])
    return ItemResult(1.0 if flat and free else 0.0, {"letter_flat": flat, "hands_off": free},
                      f"At the end the letter is {'flat on the desk' if flat else 'not flat on the desk'}, hands "
                      f"{'off' if free else 'on'}.")


def _allowed(ctx):
    s = sc(ctx)
    a = dict(K.ALLOWED_SEATED)
    a["R_hand"] = a["L_hand"] = [s.env, s.opener, LETTER, "table:top"]
    a["forearms"] = ["table:top", LETTER, s.env]          # recurring hole 11: the limp sheet may touch the forearms
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<=", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
         ("E6", "<", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band("E1", "E7", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Wrist", "The hand reaches for the opener", 3, check_m4),
    Item("M5", "motion", "Body", "Physically plausible human motion", 6, check_m5, multiplier="progress"),
    Item("M6", "motion", "R hand", "The right hand returns to the lap", 3, K.check_home("R"),
         gate=gate("E6", "letter unfolded flat"), gate_label="E6"),
    Item("M7", "motion", "L hand", "The left hand returns to the lap", 3, K.check_home("L"),
         gate=gate("E6", "letter unfolded flat"), gate_label="E6"),
    # ---- Contact (30)
    Item("C1", "contact", "Other hand", "The other hand steadies the envelope while slitting", 6, check_c1,
         gate=gate("E4", "envelope slit"), gate_label="E4"),
    Item("C2", "contact", "Opener hand", "The opener is held by its handle", 7, check_c2,
         gate=gate("E3", "blade under the flap"), gate_label="E3"),
    Item("C3", "contact", "Opener", "The opener is not forced", 5, check_c3,
         gate=gate("E4", "envelope slit"), gate_label="E4"),
    Item("C4", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C5", "contact", "Opener hand", "Grip on the opener in the human range", 7, check_c5,
         gate=gate("E3", "blade under the flap"), gate_label="E3"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Opener", "The letter opener is taken", 4,
         K.check_event("E2", "The opener was taken at {t}.", "The opener was never taken.")),
    Item("X2", "manipulation", "Opener", "The blade goes under the flap at the top edge", 5,
         K.check_event("E3", "The blade went under the flap at {t}.", "The blade never got under the flap.")),
    Item("X3", "manipulation", "Envelope", "The top edge is slit (success criterion, part 1)", 14, check_x3),
    Item("X4", "manipulation", "Letter", "The letter is pulled out", 8,
         K.check_event("E5", "The letter was out of the envelope at {t}.", "The letter was not pulled out.")),
    Item("X5", "manipulation", "Letter", "The letter is unfolded flat on the desk (success criterion, part 2)", 10,
         K.check_event("E6", "The letter lay unfolded flat at {t}.", "The letter was not unfolded flat on the desk.")),
    Item("X6", "manipulation", "All", "End state: the letter flat on the desk, released", 4, check_x6,
         gate=gate("E6", "letter unfolded flat"), gate_label="E6"),
]


def build_rubric() -> Rubric:
    return Rubric(task="open_envelope", title="Open an envelope and remove the letter", items=list(ITEMS),
                  events=list(EVENTS))
