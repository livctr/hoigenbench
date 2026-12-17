"""trim_leaves rubric (ADL-094; 2026-11-15): tasks/trim_leaves/source/rubric.md on logs.

STATUS pending_physics: written against the PLANNED physics (leaf stalks that closing scissor blades cut through, so the
leaf comes off; none in MuJoCo 4.0.1, and the benchmark's rules forbid emulated cutting). The rubric reads only what the
built scene logs today (the plant's frame, the scissors' frame, extra/scissors_q = the pivot angle, contacts) plus the
planned leaves' frames (logged objects leaf_<k>; constants node_local / dir_local / petiole_len / dead from the planned
builder). Separation is never read from a flag: a leaf is "off" when its frame is > 15 mm from its node on the stem.
On 4.0.1 today the blades stop on the uncut stalk (fake `rigid_stop_4_0_1`), so no snip event fires.

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand cuts; the other holds the leaf.
  2. "Snip" = one closing stroke of the blades (from >= 20 deg open to <= 3 deg) with the leaf's stalk between the
     blades while they close through it (q <= its blocking angle; CHOICE TL-1), the other hand on that leaf for >= half the stroke, a hand on the scissors, and the leaf off
     the stem within 1 s after the stroke (it was on at the start).
  3. "At the base of its stem" = the cut point on the stalk within 10 mm of the stem (full credit), 0 at 30 mm.
  4. "Each dead leaf" = the three dead leaves, each counted once.
  5. "Healthy leaves untouched" = none cut or removed (an outcome, X4); handling them is a manner cost (C5).
  6. "Set the clippings aside" = each clipping laid on the table top >= 5 cm outside the pot's rim, released, still,
     with a hand on it in the second before it came to rest.
  7. The scissors end laid on the table, released; "original position" of the hands = each wrist's t = 0 pose.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180              # chosen (unit conversion)
PLANT, SCI = "plant", "scissors"
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote)
REST_S = 0.5                 # chosen: released / resting = no hand for 0.5 s
CARRY_S = 1.0                # chosen: a hand on the object within 1 s before it came to rest (recurring hole 7)
LIFT_M = 0.03                # chosen (as the kit's LIFT_M): "taken" = lifted >= 3 cm
Q_OPEN = 20 * DEG            # chosen: a stroke starts with the blades >= 20 deg open (small scissors open ~40-60 deg)
Q_SHUT = 3 * DEG             # derived: a 3 mm stalk at the jaws' middle (r ~28 mm) holds the blades >= 6 deg apart,
                             # so <= 3 deg means nothing was left between them (the stalk was cut through)
PHI_TOL = 2 * DEG            # chosen: angular tolerance of the jaw test (60 Hz sampling of a fast close)
Z_TOL = 0.006                # chosen: a stalk point within 6 mm of the blade plane counts as "in the jaws"
DETACH_M = 0.015             # chosen: a leaf is off when the stalk's leaf end is > L + 15 mm from its node (CHOICE
                             # task v4: attached, bent or not, that end stays within L of the node; was the frame
                             # > 15 mm from the node, which a bent attached stalk passes: rig run kn_pullx2, 23 mm)
SEP_S = 1.0                  # chosen: the leaf comes away within 1 s after the stroke
STEADY_FRAC = 0.5            # chosen (as slice_tomato): the other hand on the leaf for >= half the stroke
BASE_FULL, BASE_ZERO = 0.010, 0.030    # chosen: cut point <= 10 mm from the stem = full, 0 at 30 mm (petiole 40 mm)
GAP_FULL, GAP_ZERO = 0.020, 0.008      # chosen: holding fingers' link frames to the blade during strokes (safety;
                                       # link frames are joint centres, ~8 mm inside the skin surface: estimate)
TOUCH_FULL, TOUCH_ZERO = 2.0, 8.0      # chosen: seconds of contact with healthy leaves
GRIP_FULL = 0.8              # chosen: the distal-type grip (thumb in one loop, a finger in the other) on >= 80 % of
                             # the stroke frames
PINCH_FULL = 0.8             # chosen: the leaf pinched (thumb + a finger) on >= 80 % of the stroke frames
ASIDE_Z = 0.03               # chosen: a clipping "on the table" = its frame within 3 cm of the table top
ASIDE_OUT = 0.05             # chosen: >= 5 cm outside the pot's rim
TIME_FULL, TIME_ZERO = 30.0, 60.0      # estimate / chosen: ~3 s take + 3 x 6 s per leaf + 3 s lay + 3 s return ~ 27 s;
                                       # no timed data (searched: houseplant pruning time; none)
OBJ_TOUCH_N = 0.01           # as drink_water CHOICE 10: object-object / object-furniture contacts


class Scene:
    def __init__(self, C: dict):
        objs = C["objects"]
        self.leaves = sorted(k for k, v in objs.items() if v.get("kind") == "leaf")
        self.dead = [k for k in self.leaves if objs[k]["dead"]]
        self.healthy = [k for k in self.leaves if not objs[k]["dead"]]
        self.L = {k: float(objs[k]["petiole_len"]) for k in self.leaves}
        self.r_p = {k: float(objs[k]["petiole_r"]) for k in self.leaves}
        self.node = {k: np.asarray(objs[k]["node_local"], float) for k in self.leaves}
        sc = objs[SCI]
        self.blade = sc["blade"]
        self.part = sc["parts"][0]
        self.pot_r = float(objs[PLANT]["outer_radius"])
        self.z_T = float(C["table"]["z_top"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def sci_ents(ctx):
    s = sc(ctx)
    return [SCI, s.part]


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def hand_on(ctx, ents) -> np.ndarray:
    ents = [ents] if isinstance(ents, str) else list(ents)
    return ctx.memo(("hand_on", tuple(ents)), lambda: K.touching(ctx, hands(ctx), ents))


def side_on(ctx, side, ents) -> np.ndarray:
    ents = [ents] if isinstance(ents, str) else list(ents)
    return ctx.memo(("side_on", side, tuple(ents)), lambda: K.touching(ctx, K.hand(side).links, ents))


def cutter(ctx) -> str:
    def build():
        e = sci_ents(ctx)
        return "R" if side_on(ctx, "R", e).sum() >= side_on(ctx, "L", e).sum() else "L"
    return ctx.memo("cutter", build)


def q_sci(ctx) -> np.ndarray:
    def build():
        q = K.extra(ctx, "scissors_q")
        return np.zeros(ctx.T) if q is None else q
    return ctx.memo("q", build)


def node_world(ctx, leaf) -> np.ndarray:
    def build():
        pp, pq = K.obj_pose(ctx, PLANT)
        return pp + S.qrot(pq, np.broadcast_to(sc(ctx).node[leaf], (ctx.T, 3)))
    return ctx.memo(("node", leaf), build)


def detached(ctx, leaf) -> np.ndarray:
    """Task v4: the stalk's leaf end (leaf frame + L along its x) further from the node than L + DETACH_M (a chord of an
    attached stalk is never longer than the stalk)."""
    def build():
        p, q = K.obj_pose(ctx, leaf)
        L = sc(ctx).L[leaf]
        end = p + L * S.qrot(q, np.broadcast_to([1.0, 0.0, 0.0], (ctx.T, 3)))
        return np.linalg.norm(end - node_world(ctx, leaf), axis=1) > L + DETACH_M
    return ctx.memo(("off", leaf), build)


def stalk_points(ctx, leaf, n=9) -> np.ndarray:
    """(T, n, 3) points along the petiole (s = 0 .. L), from the leaf frame (x along the petiole)."""
    def build():
        p, q = K.obj_pose(ctx, leaf)
        x = S.qrot(q, np.broadcast_to([1.0, 0.0, 0.0], (ctx.T, 3)))
        s = np.linspace(0.0, sc(ctx).L[leaf], n)
        return p[:, None, :] + s[None, :, None] * x[:, None, :]
    return ctx.memo(("stalk", leaf), build)


def in_jaws(ctx, leaf) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: is any stalk point between the blades while they are nearly shut (q <= the stalk's blocking angle
    2 atan(r_stalk / r) at that point's radius r: the blades are closing THROUGH the stalk, CHOICE TL-1); and the mean
    s (m from the node) of those points."""
    def build():
        s = sc(ctx)
        P = stalk_points(ctx, leaf)
        ps, qs_ = K.obj_pose(ctx, SCI)
        T, n, _ = P.shape
        loc = S.qinvrot(np.repeat(qs_, n, axis=0), (P - ps[:, None, :]).reshape(-1, 3)).reshape(T, n, 3)
        r = np.linalg.norm(loc[:, :, :2], axis=2)
        phi = np.arctan2(loc[:, :, 1], loc[:, :, 0])
        q = q_sci(ctx)[:, None]
        block = 2 * np.arctan(s.r_p[leaf] / np.maximum(r, 1e-6))
        m = ((phi >= -PHI_TOL) & (phi <= q + PHI_TOL) & (q <= block + PHI_TOL) & (r >= s.blade["r_min"])
             & (r <= s.blade["r_max"]) & (np.abs(loc[:, :, 2] - s.blade["z_mid"]) <= Z_TOL))
        sv = np.linspace(0.0, s.L[leaf], n)
        sm = np.where(m.any(1), (m * sv[None]).sum(1) / np.maximum(m.sum(1), 1), np.nan)
        return m.any(1), sm
    return ctx.memo(("jaws", leaf), build)


def strokes(ctx) -> list[tuple[int, int]]:
    """Closing strokes: [last frame >= Q_OPEN, first frame <= Q_SHUT after it]."""
    def build():
        q = q_sci(ctx)
        out, f = [], 0
        while f < ctx.T:
            op = np.flatnonzero(q[f:] >= Q_OPEN)
            if not op.size:
                break
            a = f + int(op[0])
            sh = np.flatnonzero(q[a:] <= Q_SHUT)
            if not sh.size:
                break
            b = a + int(sh[0])
            a = a + int(np.flatnonzero(q[a:b + 1] >= Q_OPEN)[-1])
            out.append((a, b))
            f = b + 1
        return out
    return ctx.memo("strokes", build)


def snips(ctx) -> list[dict]:
    """Every (stroke, leaf) pair that meets judgment call 2 (a leaf counted at its first valid snip)."""
    def build():
        s = sc(ctx)
        f2 = ctx.event("E2")
        if f2 is None:
            return []
        out, seen = [], set()
        for a, b in strokes(ctx):
            if b <= f2:
                continue
            held = bool(hand_on(ctx, sci_ents(ctx))[a:b + 1].any())
            for lf in s.leaves:
                if lf in seen:
                    continue
                m, sm = in_jaws(ctx, lf)
                if not m[a:b + 1].any() or detached(ctx, lf)[a]:
                    continue
                w = int(round(SEP_S * ctx.hz))
                off = bool(detached(ctx, lf)[b:b + w + 1].any())
                hold = K.other(cutter(ctx))
                steady = float(side_on(ctx, hold, lf)[a:b + 1].mean())
                ok = held and off and steady >= STEADY_FRAC
                rec = {"leaf": lf, "a": a, "b": b, "s": float(np.nanmean(sm[a:b + 1])), "off": off,
                       "steady": steady, "held": held, "ok": ok, "dead": lf in s.dead}
                out.append(rec)
                if ok:
                    seen.add(lf)
        return out
    return ctx.memo("snips", build)


def dead_snips(ctx) -> list[dict]:
    return [r for r in snips(ctx) if r["ok"] and r["dead"]]


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = sc(ctx).z_T
    pr, _ = K.link_pose(ctx, K.hand("R").palm)
    pl, _ = K.link_pose(ctx, K.hand("L").palm)
    return B.first_true((pr[:, 2] > z) | (pl[:, 2] > z))


def e2(ctx):
    sup = list(K.support_entities(ctx))
    return K.ev(lambda c: K.lifted(c, SCI, LIFT_M, supports=sup) & hand_on(c, sci_ents(c)), hold_s=HOLD_S,
                after="E1")(ctx)


def e3(ctx):
    d = dead_snips(ctx)
    return d[0]["b"] if d else None


def e4(ctx):
    d = dead_snips(ctx)
    n = len(sc(ctx).dead)
    return d[n - 1]["b"] if len(d) >= n else None


def e5(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    e = sci_ents(ctx)
    on = K.touching(ctx, e, ["table", "tray"], threshold=OBJ_TOUCH_N)    # v5: laid on the table or back across the tray
    m = on & ~hand_on(ctx, e) & K.still(ctx, SCI)
    f = B.first_held(m, ctx.hz, REST_S, f3 + 1)
    if f is None:
        return None
    w = int(round(CARRY_S * ctx.hz))
    return f if bool(hand_on(ctx, e)[max(0, f - w):f + 1].any()) else None


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    m = K.home_mask(ctx, "R") & K.home_mask(ctx, "L") & ~hand_on(ctx, sci_ents(ctx))
    return B.first_held(m, ctx.hz, HOLD_S, f5 + 1)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the table top"),
    Event("E2", "Scissors taken", e2, "after E1: the scissors lifted >= 3 cm, a hand on them, 0.2 s"),
    Event("E3", "First dead leaf snipped", e3, "a closing stroke (>= 20 -> <= 3 deg) with a dead leaf's stalk in the "
          "jaws, the other hand on that leaf >= half the stroke, a hand on the scissors, the leaf off the stem within 1 s"),
    Event("E4", "All dead leaves snipped", e4, "the 3rd distinct dead leaf snipped"),
    Event("E5", "Scissors laid down", e5, "after E3: the scissors resting on the table or back across the tray, no hand 0.5 s, still; a hand on "
          "them in the second before"),
    Event("E6", "Hands home", e6, "after E5: both wrists home, hands off the scissors, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate_e3(ctx):
    return ctx.event("E3") is not None, "E3 (first dead leaf snipped) not detected"


def _windows(ctx):
    return [slice(r["a"], r["b"] + 1) for r in dead_snips(ctx)]


def check_m5(ctx):
    return K.check_smoothness(cutter(ctx), (("onset", "E2"), "E2"), what="the reach to the scissors")(ctx)


def check_m4(ctx):
    return K.check_plausibility(objects=(PLANT, SCI), reach=(cutter(ctx), ("onset", "E2"), "E2"))(ctx)


def check_c1(ctx):
    """Distal-type grip: during the snips the cutting hand's thumb touches one half and a long finger the other."""
    side = cutter(ctx)
    H = K.hand(side)
    th = list(H.fingers["thumb"])
    fg = [l for f in ("index", "middle", "ring", "little") for l in H.fingers[f]]
    s = sc(ctx)
    a1 = K.touching(ctx, th, [SCI]) & K.touching(ctx, fg, [s.part])
    a2 = K.touching(ctx, th, [s.part]) & K.touching(ctx, fg, [SCI])
    ok = a1 | a2
    fr = [float(ok[w].mean()) for w in _windows(ctx)]
    v = float(np.mean(fr)) if fr else 0.0
    return ItemResult(min(1.0, v / GRIP_FULL), {"distal_frac": v},
                      f"Thumb in one loop and a finger in the other on {v:.0%} of the snip frames (full credit >= "
                      f"{GRIP_FULL:.0%}).")


def check_c2(ctx):
    side = K.other(cutter(ctx))
    fr = []
    for r in dead_snips(ctx):
        w = slice(r["a"], r["b"] + 1)
        g = K.grasped_by(ctx, side, r["leaf"], min_fingers=1).holds[w]
        fr.append(float(g.mean()))
    v = float(np.mean(fr)) if fr else 0.0
    return ItemResult(min(1.0, v / PINCH_FULL), {"pinch_frac": v},
                      f"The leaf pinched (thumb against a finger) by the {'right' if side == 'R' else 'left'} hand on "
                      f"{v:.0%} of the snip frames (full credit >= {PINCH_FULL:.0%}).")


def blade_points(ctx) -> np.ndarray:
    """(T, 22, 3): both blades' edge lines (base along +x at z 1 mm; the hinged half turned by q at z 3 mm)."""
    def build():
        s = sc(ctx)
        ps, qs_ = K.obj_pose(ctx, SCI)
        q = q_sci(ctx)
        r = np.linspace(s.blade["r_min"], s.blade["r_max"], 11)
        T = ctx.T
        A = np.broadcast_to(np.stack([r, np.zeros(11), np.full(11, 0.001)], 1), (T, 11, 3))
        Bp = np.stack([np.cos(q)[:, None] * r, np.sin(q)[:, None] * r, np.full((T, 11), 0.003)], 2)
        loc = np.concatenate([A, Bp], 1)
        w = S.qrot(np.repeat(qs_, 22, axis=0), loc.reshape(-1, 3)).reshape(T, 22, 3)
        return w + ps[:, None, :]
    return ctx.memo("blades", build)


def check_c3(ctx):
    side = K.other(cutter(ctx))
    H = K.hand(side)
    links = [l for f in H.fingers.values() for l in f]
    E = blade_points(ctx)
    touch = K.touching(ctx, H.links, sci_ents(ctx))
    gmin, hit = np.inf, False
    for w in _windows(ctx):
        hit |= bool(touch[w].any())
        for l in links:
            p, _ = K.link_pose(ctx, l)
            gmin = min(gmin, float(np.linalg.norm(E[w] - p[w][:, None, :], axis=2).min()))
    sc_ = 0.0 if hit else B.ramp(-gmin, -GAP_FULL, -GAP_ZERO)
    return ItemResult(sc_, {"min_gap_m": gmin, "holding_hand_on_scissors": hit},
                      f"Closest approach of the blades to the holding fingers during the snips: {gmin * 1000:.0f} mm "
                      f"(full credit >= {GAP_FULL * 1000:.0f} mm, 0 at {GAP_ZERO * 1000:.0f} mm)" +
                      ("; the holding hand touched the scissors while they closed (0)." if hit else "."))


def check_c5(ctx):
    s = sc(ctx)
    a = ctx.event("E1") or 0
    m = K.touching(ctx, hands(ctx) + sci_ents(ctx), s.healthy)[a:]
    tt = float(m.sum()) / ctx.hz
    return ItemResult(B.ramp(tt, TOUCH_FULL, TOUCH_ZERO), {"healthy_touch_s": tt},
                      f"Hands or scissors touched healthy leaves for {tt:.1f} s (full credit <= {TOUCH_FULL:g} s, 0 at "
                      f"{TOUCH_ZERO:g} s).")


def check_x2(ctx):
    n, N = len(dead_snips(ctx)), len(sc(ctx).dead)
    bad = [r for r in snips(ctx) if r["dead"] and not r["ok"]]
    return ItemResult(n / N, {"dead_snipped": n, "rejected": len(bad)},
                      f"{n} of {N} dead leaves snipped off" + (f"; {len(bad)} strokes not counted (the leaf did not "
                      f"come off, was not held, or the scissors were not in hand)" if bad else "") + ".")


def check_x3(ctx):
    d = dead_snips(ctx)
    sv = [r["s"] for r in d]
    v = float(np.mean([B.ramp(x, BASE_FULL, BASE_ZERO) for x in sv])) if sv else 0.0
    return ItemResult(v, {"cut_from_stem_mm": [round(x * 1000, 1) for x in sv]},
                      f"Cuts {', '.join(f'{x * 1000:.0f}' for x in sv)} mm from the stem (full credit <= "
                      f"{BASE_FULL * 1000:.0f} mm, 0 at {BASE_ZERO * 1000:.0f} mm).")


def check_x4(ctx):
    s = sc(ctx)
    cut = {r["leaf"] for r in snips(ctx) if not r["dead"]}
    on_end = [lf for lf in s.healthy if not detached(ctx, lf)[-1]]
    ok = [lf for lf in s.healthy if lf in on_end and lf not in cut]
    v = len(ok) / len(s.healthy)
    return ItemResult(v, {"healthy_intact": len(ok), "healthy": len(s.healthy), "healthy_cut": sorted(cut)},
                      f"{len(ok)} of {len(s.healthy)} healthy leaves intact" +
                      (f"; cut: {', '.join(sorted(cut))}" if cut else "") + ".")


def check_x5(ctx):
    s = sc(ctx)
    pp, _ = K.obj_pose(ctx, PLANT)
    w = int(round(CARRY_S * ctx.hz))
    d = dead_snips(ctx)
    good = []
    for r in d:
        lf = r["leaf"]
        p, _ = K.obj_pose(ctx, lf)
        out = np.linalg.norm(p[:, :2] - pp[:, :2], axis=1) >= s.pot_r + ASIDE_OUT
        there = (p[:, 2] <= s.z_T + ASIDE_Z) & out & ~hand_on(ctx, lf)
        f = B.first_held(there & K.still(ctx, lf), ctx.hz, REST_S, r["b"] + 1)
        ok = f is not None and bool(hand_on(ctx, lf)[max(0, f - w):f + 1].any()) and bool(there[-1])
        good.append(ok)
    v = float(np.mean(good)) if good else 0.0
    return ItemResult(v, {"aside": int(sum(good)), "snipped": len(d)},
                      f"{int(sum(good))} of {len(d)} clippings laid aside on the table and left there.")


def check_x6(ctx):
    return K.check_event("E5", "The scissors were laid down at {t}.", "The scissors were not laid down.")(ctx)


def _allowed(ctx):
    s = sc(ctx)
    a = dict(K.ALLOWED_SEATED)
    a["hands"] = [PLANT, *sci_ents(ctx), *s.leaves, "table:top", "tray"]     # v5: the scissors' tray
    for g in ("forearms", "R_arm", "L_arm", "torso", "legs"):             # hole 11: limp leaves may touch any link
        a[g] = list(a.get(g, [])) + list(s.leaves)
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<=", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band("E1", "E6", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, check_m4, multiplier="progress"),
    Item("M5", "motion", "Cutting hand", "The reach to the scissors is one smooth movement", 3, check_m5),
    Item("M6", "motion", "R hand", "The right hand returns to the lap", 3, K.check_home("R"),
         gate=K.gate_event("E5", "scissors laid down"), gate_label="E5"),
    Item("M7", "motion", "L hand", "The left hand returns to the lap", 3, K.check_home("L"),
         gate=K.gate_event("E5", "scissors laid down"), gate_label="E5"),
    # ---- Contact (30)
    Item("C1", "contact", "Cutting hand", "The scissors are worked with the thumb in one loop and a finger in the "
         "other", 7, check_c1, gate=gate_e3, gate_label="E3"),
    Item("C2", "contact", "Holding hand", "Each dead leaf is held in a pinch while it is snipped", 5, check_c2,
         gate=gate_e3, gate_label="E3"),
    Item("C3", "contact", "Holding hand", "The holding fingers stay clear of the blades", 6, check_c3, gate=gate_e3,
         gate_label="E3"),
    Item("C4", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C5", "contact", "Healthy leaves", "Healthy leaves are left alone", 7, check_c5, gate=gate_e3,
         gate_label="E3"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Scissors", "The scissors are taken", 5,
         K.check_event("E2", "The scissors were taken at {t}.", "The scissors were never taken.")),
    Item("X2", "manipulation", "Dead leaves", "The dead leaves are snipped off (the success criterion)", 20, check_x2),
    Item("X3", "manipulation", "Dead leaves", "Each is snipped at the base of its stalk", 6, check_x3, gate=gate_e3,
         gate_label="E3"),
    Item("X4", "manipulation", "Healthy leaves", "Healthy leaves stay on the plant", 6, check_x4, gate=gate_e3,
         gate_label="E3"),
    Item("X5", "manipulation", "Clippings", "The clippings are set aside", 5, check_x5, gate=gate_e3, gate_label="E3"),
    Item("X6", "manipulation", "Scissors", "The scissors are laid down", 3, check_x6),
]


def build_rubric() -> Rubric:
    return Rubric(task="trim_leaves", title="Trim dead leaves off a houseplant", items=list(ITEMS), events=list(EVENTS))
