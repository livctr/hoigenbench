"""pair_socks rubric (ADL-068; 2026-11-15): tasks/pair_socks/source/rubric.md on logs.

STATUS pending_physics: written against the PLANNED physics (four knitted socks as stretchable flattened tubes,
`a16_sock`; no tube builder and no stretchable cloth under the body's solver on MuJoCo 4.0.1). The rubric reads the
built scene's log (table, chair, basket, contacts, the seated body) and the planned socks' vertices
(extra/<sock>_verts) with their material constants (v from the toe, u across, layer, cuff band, fold row).

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand for every role (holding the pair, turning the cuff).
  2. "Matched" = the two socks of a pair (same pair id) lie together: centroids <= 5 cm apart, long axes within 30 deg.
  3. "Bundled" = one sock's cuff band turned back (everted: its centroid >= 1.5 cm on the toe side of its fold row)
     and the other sock passing through it: >= 4 of its vertices within the band's length and >= 70 % of those inside
     the band's cross-section (between its two layers).
  4. A bundle of socks from different pairs is a mismatch: it voids the matched state of both pairs.
  5. "On the bed" -> on the table: both bundles resting on the table top on their own (no hand 0.5 s).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

SOCKS = ("sock_a1", "sock_b1", "sock_a2", "sock_b2")
PAIRS = {"a": ("sock_a1", "sock_a2"), "b": ("sock_b1", "sock_b2")}
DEG = np.pi / 180.0
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote)
REST_S = 0.5                 # chosen: a state held 0.5 s
TOUCH_S = 2.0                # chosen: a hand on the pair within 2 s before a match / bundle starts
MOVED_M = 0.03               # chosen: a sock moved 3 cm
MATCH_D = 0.05               # chosen (design): centroids within 5 cm
MATCH_ANG = 30 * DEG         # chosen (design): long axes within 30 deg
EVERT_M = 0.015              # chosen: the band's centroid >= 1.5 cm on the toe side of the fold row (turned back)
AX_MARGIN = 0.01             # chosen: the band's axial range +- 1 cm
XS_MARGIN = 0.002            # chosen: cross-section margin 2 mm (the planned flex radius ~1 mm, estimate)
MIN_AX = 4                   # chosen: the other sock passes through the band (>= 4 of its vertices in its length)
IN_FRAC = 0.70               # chosen: >= 70 % of those inside the band
V_SETTLED = 0.05             # chosen: resting cloth
FLOOR_DZ = 0.15              # chosen: a sock vertex 15 cm below the table top = fallen off
SPEED_FULL, SPEED_ZERO = 2.0, 4.0      # chosen: no flinging (a brisk hand moves ~1-1.5 m/s, estimate)
BOTH_FULL = 1.0              # chosen: both hands on the pair in the 2 s before each bundle
TIME_FULL, TIME_ZERO = 40.0, 60.0      # estimate / chosen: a person ~20-30 s for two pairs (no timed data found)


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def fingers(ctx):
    return [l for s in ("R", "L") for l in K.hand(s).links if l != K.hand(s).palm]


def sc(ctx, n):
    return K.obj_const(ctx, n)


def V(ctx, n) -> np.ndarray:
    return ctx.memo(("V", n), lambda: np.asarray(ctx.log.arrays[f"extra/{n}_verts"], np.float64).reshape(ctx.T, -1, 3))


def idx(ctx, n, key) -> np.ndarray:
    return np.asarray(sc(ctx, n)[key], int)


def centroid(ctx, n) -> np.ndarray:
    return ctx.memo(("c", n), lambda: V(ctx, n).mean(1))


def axis(ctx, n) -> np.ndarray:
    """(T, 3) toe -> fold-row unit vector."""
    def build():
        X = V(ctx, n)
        a = X[:, idx(ctx, n, "fold_row")].mean(1) - X[:, idx(ctx, n, "toe")].mean(1)
        return a / np.maximum(np.linalg.norm(a, axis=1), 1e-9)[:, None]
    return ctx.memo(("ax", n), build)


def everted(ctx, n) -> np.ndarray:
    def build():
        X = V(ctx, n)
        d = X[:, idx(ctx, n, "band")].mean(1) - X[:, idx(ctx, n, "fold_row")].mean(1)
        return np.sum(d * axis(ctx, n), 1) <= -EVERT_M
    return ctx.memo(("ev", n), build)


def encloses(ctx, a, b) -> np.ndarray:
    """(T,) sock a's turned-back cuff band holds sock b (judgment call 3)."""
    def build():
        X = V(ctx, a)
        Bd = X[:, idx(ctx, a, "band")]
        ax = axis(ctx, a)
        c0 = Bd.mean(1)
        fr = X[:, idx(ctx, a, "fold_row")]
        u = np.asarray(sc(ctx, a)["u"], float)[idx(ctx, a, "fold_row")]
        bw = fr[:, int(np.argmax(u))] - fr[:, int(np.argmin(u))]                 # across the sock
        bw = bw - np.sum(bw * ax, 1)[:, None] * ax
        bw = bw / np.maximum(np.linalg.norm(bw, axis=1), 1e-9)[:, None]
        cz = np.cross(ax, bw)
        rel = Bd - c0[:, None]
        pa, pb, pc = (np.sum(rel * e[:, None], 2) for e in (ax, bw, cz))
        Y = V(ctx, b) - c0[:, None]
        qa, qb, qc = (np.sum(Y * e[:, None], 2) for e in (ax, bw, cz))
        inax = (qa >= pa.min(1)[:, None] - AX_MARGIN) & (qa <= pa.max(1)[:, None] + AX_MARGIN)
        inxs = inax & (np.abs(qb) <= np.abs(pb).max(1)[:, None] + XS_MARGIN) & \
            (np.abs(qc) <= np.abs(pc).max(1)[:, None] + XS_MARGIN)
        n_ax = inax.sum(1)
        frac = inxs.sum(1) / np.maximum(n_ax, 1)
        return everted(ctx, a) & (n_ax >= MIN_AX) & (frac >= IN_FRAC)
    return ctx.memo(("enc", a, b), build)


def cross_bundle(ctx) -> np.ndarray:
    def build():
        m = np.zeros(ctx.T, bool)
        for a in SOCKS:
            for b in SOCKS:
                if a != b and sc(ctx, a)["pair"] != sc(ctx, b)["pair"]:
                    m |= encloses(ctx, a, b)
        return m
    return ctx.memo("cross", build)


def matched(ctx, p) -> np.ndarray:
    def build():
        a, b = PAIRS[p]
        d = np.linalg.norm(centroid(ctx, a) - centroid(ctx, b), axis=1)
        ang = np.arccos(np.clip(np.sum(axis(ctx, a) * axis(ctx, b), 1), -1, 1))
        return (d <= MATCH_D) & (ang <= MATCH_ANG) & ~cross_bundle(ctx)
    return ctx.memo(("m", p), build)


def bundled(ctx, p) -> np.ndarray:
    a, b = PAIRS[p]
    return matched(ctx, p) & (encloses(ctx, a, b) | encloses(ctx, b, a))


def touch_recent(ctx, links, ents, win_s) -> np.ndarray:
    m = K.touching(ctx, links, ents)
    n = B.n_frames(win_s, ctx.hz)
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(ctx.T)
    return (c[i + 1] - c[np.maximum(0, i - n)]) > 0


def pair_event(ctx, mask_fn, after, need_both=False) -> int | None:
    """First frame (after `after`) at which mask_fn(p) holds 0.5 s for one pair (or both), a hand on that pair within
    2 s before the run started."""
    f0 = ctx.event(after) if isinstance(after, str) else after
    if f0 is None:
        return None
    best = []
    for p in PAIRS:
        m = mask_fn(p)
        f = B.first_held(m, ctx.hz, REST_S, f0 + 1)
        while f is not None:
            g = f
            while g > 0 and m[g - 1]:
                g -= 1
            if touch_recent(ctx, hands(ctx), list(PAIRS[p]), TOUCH_S)[g]:
                break
            f = B.first_held(m, ctx.hz, REST_S, f + 1)
        best.append(f)
    if need_both:
        return None if any(f is None for f in best) else max(best)
    best = [f for f in best if f is not None]
    return min(best) if best else None


def settled_all(ctx) -> np.ndarray:
    def build():
        m = np.ones(ctx.T, bool)
        for n in SOCKS:
            X = V(ctx, n)
            v = np.zeros(ctx.T)
            v[1:] = np.linalg.norm(np.diff(X, axis=0), axis=-1).max(1) * ctx.hz
            m &= v <= V_SETTLED
        return m
    return ctx.memo("settled", build)


def on_table(ctx) -> np.ndarray:
    def build():
        zT = float(ctx.C["table"]["z_top"])
        m = np.ones(ctx.T, bool)
        for n in SOCKS:
            X = V(ctx, n)
            ins = S.point_in_polygon(X[..., :2].reshape(-1, 2), ctx.C["table"]["polygon"]).reshape(ctx.T, -1)
            m &= (X[..., 2] >= zT - 0.01).all(1) & ins.all(1)
        return m
    return ctx.memo("ontable", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    m = np.zeros(ctx.T, bool)
    for n in SOCKS:
        c = centroid(ctx, n)
        m |= (np.linalg.norm(c - c[0], axis=1) > MOVED_M) & touch_recent(ctx, hands(ctx), [n], 0.5)
    return B.first_true(m)


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    free = ~K.touching(ctx, hands(ctx), list(SOCKS))
    m = bundled(ctx, "a") & bundled(ctx, "b") & free & settled_all(ctx) & on_table(ctx)
    return B.first_held(m, ctx.hz, REST_S, f5 + 1)


EVENTS = [
    Event("E1", "A sock moved", e1, "a sock's centroid > 3 cm from its start with a hand on it within 0.5 s"),
    Event("E2", "First pair matched", lambda c: pair_event(c, lambda p: matched(c, p), "E1"),
          "after E1: a pair's centroids <= 5 cm and axes <= 30 deg for 0.5 s, a hand on it within 2 s before"),
    Event("E3", "First pair bundled", lambda c: pair_event(c, lambda p: bundled(c, p), "E2"),
          "after E2: a matched pair with one cuff turned back around the other sock, 0.5 s, a hand within 2 s before"),
    Event("E4", "Both pairs matched", lambda c: pair_event(c, lambda p: matched(c, p), "E2", need_both=True),
          "after E2: both pairs matched (as E2)"),
    Event("E5", "Both pairs bundled", lambda c: pair_event(c, lambda p: bundled(c, p), "E3", need_both=True),
          "after E3: both pairs bundled (as E3)"),
    Event("E6", "Bundles left on the table", e6, "after E5: both bundled, no hand on any sock 0.5 s, settled, on the "
          "table"),
    Event("E7", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E6", hold_s=HOLD_S),
          "after E6: both wrists home, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate(eid, what):
    return K.gate_event(eid, what)


def bundle_frames(ctx):
    out = []
    for p in PAIRS:
        f = pair_event(ctx, lambda q, p=p: bundled(ctx, p) if q == p else np.zeros(ctx.T, bool), "E2")
        out.append((p, f))
    return out


def check_c1(ctx):
    res, w = {}, B.n_frames(TOUCH_S, ctx.hz)
    for p, f in bundle_frames(ctx):
        if f is None:
            continue
        ents = list(PAIRS[p])
        r = K.touching(ctx, K.hand("R").links, ents)[max(0, f - w):f + 1].any()
        l = K.touching(ctx, K.hand("L").links, ents)[max(0, f - w):f + 1].any()
        res[p] = bool(r and l)
    v = sum(res.values()) / max(len(res), 1)
    return ItemResult(min(1.0, v / BOTH_FULL), {"both_hands": res},
                      f"Both hands worked {sum(res.values())}/{len(res)} bundles (one holds, the other turns the cuff).")


def check_c2(ctx):
    ok = {n: bool(K.touching(ctx, fingers(ctx), [n]).any()) for n in SOCKS}
    k = sum(ok.values())
    return ItemResult(k / len(SOCKS), {"by_fingers": ok}, f"{k}/{len(SOCKS)} socks were handled with the fingers.")


def check_c3(ctx):
    """CHOICE PS-1: a sock counts as fallen only on frames with no hand on it or on its mate (a pair
    bundled in the air may hang toward the lap)."""
    zT = float(ctx.C["table"]["z_top"])
    low = {}
    for n in SOCKS:
        mates = list(PAIRS[sc(ctx, n)["pair"]])
        free = ~K.touching(ctx, hands(ctx), mates)
        z = V(ctx, n)[..., 2].min(1)
        low[n] = float(z[free].min()) if free.any() else float("inf")
    bad = [n for n, z in low.items() if z < zT - FLOOR_DZ]
    return ItemResult(0.0 if bad else 1.0, {"lowest_m": low},
                      ("Fell off the table: " + ", ".join(bad) + ".") if bad else "No sock fell off the table.")


def check_c5(ctx):
    pk = 0.0
    for n in SOCKS:
        X = V(ctx, n)
        if ctx.T > 1:
            pk = max(pk, float(np.median(np.linalg.norm(np.diff(X, axis=0), axis=-1), axis=1).max() * ctx.hz))
    return ItemResult(B.ramp(pk, SPEED_FULL, SPEED_ZERO), {"peak_speed": pk},
                      f"Peak sock speed {pk:.2f} m/s (full credit <= {SPEED_FULL} m/s, 0 at {SPEED_ZERO}; no flinging).")


def _allowed(ctx):
    a = dict(K.ALLOWED_SEATED)
    a["hands"] = list(a.get("hands", [])) + list(SOCKS) + ["table:top", "basket"]
    for g in ("forearms", "R_arm", "L_arm", "torso", "legs"):            # hole 11: the socks may touch any link
        a[g] = list(a.get(g, [])) + list(SOCKS)
    return K.check_allowed_contacts(a)(ctx)


def check_x5(ctx):
    f6 = ctx.event("E6")
    ok = bool(bundled(ctx, "a")[-1] and bundled(ctx, "b")[-1])
    return ItemResult(1.0 if ok else 0.5, {"bundled_at_end": ok},
                      f"Both bundles rest on the table from {f6 / ctx.hz:.2f} s" + (", intact at the end." if ok else
                                                                                   ", but one came apart by the end."))


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<=", "E3"), ("E2", "<=", "E4"), ("E3", "<=", "E5"), ("E4", "<=", "E5"),
         ("E5", "<", "E6"), ("E6", "<", "E7")])),
    Item("M2", "motion", "Body", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band("E1", "E7", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, K.check_plausibility(), multiplier="progress"),
    Item("M5", "motion", "Hands", "The first reach to a sock is one smooth movement", 3,
         lambda c: K.check_smoothness(first_side(c), (("onset", None), first_touch(c)), what="the first reach")(c)),
    Item("M6", "motion", "R hand", "The right hand returns", 3, K.check_home("R"),
         gate=gate("E6", "bundles left"), gate_label="E6"),
    Item("M7", "motion", "L hand", "The left hand returns", 3, K.check_home("L"),
         gate=gate("E6", "bundles left"), gate_label="E6"),
    # ---- Contact (30)
    Item("C1", "contact", "Both hands", "One hand holds the pair while the other turns the cuff", 7, check_c1,
         gate=gate("E3", "a pair bundled"), gate_label="E3"),
    Item("C2", "contact", "Fingers", "The socks are handled with the fingers", 7, check_c2,
         gate=gate("E2", "a pair matched"), gate_label="E2"),
    Item("C3", "contact", "Socks", "No sock falls off the table", 5, check_c3,
         gate=gate("E2", "a pair matched"), gate_label="E2"),
    Item("C4", "contact", "All links", "Nothing else is touched", 6, _allowed, multiplier="progress"),
    Item("C5", "contact", "Socks", "The socks are not flung about", 5, check_c5,
         gate=gate("E2", "a pair matched"), gate_label="E2"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Socks", "A matching pair is found and lined up", 8,
         K.check_event("E2", "First pair matched at {t}.", "No pair was matched.")),
    Item("X2", "manipulation", "Socks", "That pair is bundled (a cuff folded over both)", 10,
         K.check_event("E3", "First pair bundled at {t}.", "No pair was bundled.")),
    Item("X3", "manipulation", "Socks", "The second pair is matched", 8,
         K.check_event("E4", "Both pairs matched at {t}.", "The second pair was not matched.")),
    Item("X4", "manipulation", "Socks", "The second pair is bundled", 10,
         K.check_event("E5", "Both pairs bundled at {t}.", "The second pair was not bundled.")),
    Item("X5", "manipulation", "Socks", "Both bundles rest on the table (the success criterion)", 9, check_x5,
         gate=gate("E6", "bundles left"), gate_label="E6"),
]


def first_touch(ctx) -> int | None:
    return B.first_true(K.touching(ctx, hands(ctx), list(SOCKS)))


def first_side(ctx) -> str:
    f = first_touch(ctx)
    if f is None:
        return "R"
    return "R" if K.touching(ctx, K.hand("R").links, list(SOCKS))[f] else "L"


def build_rubric() -> Rubric:
    return Rubric(task="pair_socks", title="Pair and fold socks", items=list(ITEMS), events=list(EVENTS))
