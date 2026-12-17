"""slice_tomato rubric (ADL-049; 2026-11-15): tasks/slice_tomato/source/rubric.md on logs.

Physics (task v2): the tomato is a bonded lattice the knife edge can cut (builder f7_cuttable, stress-driven fracture:
the stress-driven fracture model); the slices separate. The rubric logic predates it
reads poses and contacts plus (v5) the lattice's separated-interface count extra/tomato_cut_sep: the tomato's frame (the lattice's root cell), the knife's frame and
blade edge (catalog chefs_knife_8in: edge on local -y), the board.

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand cuts; the other steadies the tomato.
  2. "A cut" = one pass of the blade edge through the tomato: inside its footprint, from above its top to within
     3 mm of the board (v7: "top" and "board" = the fruit's own top / lowest surface on the cut
     plane, the board where the plane crosses its resting patch: a round fruit's end slice has no flesh up to its crown or down to the board), touching it, with the other hand on the tomato, and (v5) a lattice interface separates.
  3. "About 5 slices" = 4 distinct cuts (cut planes >= 6 mm apart).
  4. "Hold steady" = the other hand touches the tomato during every cut; fingertips only (a claw) is manner (C1).
  5. "Lay the knife on the board" = the knife resting on the board, released 0.5 s.
  6. "Original position" = each wrist's t = 0 pose.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180              # chosen (unit conversion)
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote)
REST_S = 0.5                 # chosen: released / resting = no hand for 0.5 s
CARRY_S = 1.0                # chosen: a hand on the object within 1 s before it came to rest (recurring hole 7)
CARRY_TOM_S = 3.0            # v4: the f7 lattice tomato's soft bonds ring for ~2 s after a gentle release
                             # (measured in a run: angular speed up to 1.35 rad/s until 1.97 s after the last hand contact; STILL_W 0.1)
FOOT_FRAC = 0.85             # chosen: an edge point is "in the tomato" within 85 % of its radius of the tomato's axis
TOP_MARGIN = 0.005           # chosen: a pass starts with the edge within 5 mm of the tomato's top or above it
                             # (v7: of the fruit's own top on the cut plane, not a cylinder's)
BOARD_MARGIN = 0.003         # chosen: a pass ends with the edge within 3 mm of the board
                             # v7: ... or within 3 mm of the tomato's OWN lowest surface on
                             # the cut plane (a round fruit: at the end-slice plane its bottom is ~8 mm above the board)
SEP_GRACE_S = 0.5            # v5: a pass is a cut only if a lattice interface separates
                             # during it or within 0.5 s after its end (the lattice rings / the last ligaments let go)
CUT_SEP = 0.006              # chosen: distinct cuts >= 6 mm apart (a 66 mm tomato in 5 slices: ~13 mm each)
N_CUTS = 4                   # derived from the ADL text: "about 5 slices" = 4 cuts
SLICE_LO, SLICE_HI = 0.008, 0.020      # chosen: even slices, spacing of adjacent cuts 8-20 mm
GAP_FULL, GAP_ZERO = 0.015, 0.005      # chosen: blade edge to the steadying fingers during the cuts (safety)
PUSH_FULL, PUSH_ZERO = 20.0, 40.0      # chosen: net downward knife force on the tomato; no sourced slicing force for a
                                       # sharp chef's knife was found (searched: tomato cutting force; skin puncture
                                       # forces of 3-8 N are reported for probes, U)
TIME_FULL, TIME_ZERO = 40.0, 75.0      # estimate / chosen: ~3 s take + 3 s knife + 4 x 4 s cuts + 3 s lay + 3 s return
                                       # ~ 30 s; no timed data
OBJ_TOUCH_N = 0.01           # as drink_water CHOICE 10: object-object / object-furniture contacts


class Scene:
    def __init__(self, C: dict):
        objs = C["objects"]
        self.tom = next(k for k, v in objs.items() if v.get("catalog") == "tomato_rigid")
        self.knife = next(k for k, v in objs.items() if v.get("catalog") == "chefs_knife_8in")
        self.board = next(k for k, v in objs.items() if v.get("catalog") == "cutting_board")
        T = objs[self.tom]
        self.r = float(T["dims"]["size"][0]) / 2
        self.h = float(T["dims"]["height"])
        # v7: the fruit's lower surface (catalog ellipsoid; f7 flat_d moves its centre down onto the patch)
        part = next((p for p in T.get("catalog_parts", []) if p.get("primitive") == "ellipsoid"), None)
        self.ell = None if part is None else (float(part["size"][0]), float(part["size"][2]),
                                              float((T.get("fracture") or {}).get("centre", part["pos"])[2]))
        bl = next(p for p in objs[self.knife]["catalog_parts"] if p["name"] == "blade")
        c, s = np.asarray(bl["pos"], float), np.asarray(bl["size"], float)
        xs = np.linspace(c[0] - s[0], c[0] + s[0], 11)
        self.edge = np.stack([xs, np.full(11, c[1] - s[1]), np.full(11, c[2])], 1)      # the edge (local -y side)
        self.board_h = float(objs[self.board]["dims"]["height"])
        self.z_T = float(C["table"]["z_top"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def hand_on(ctx, ent) -> np.ndarray:
    return ctx.memo(("hand_on", ent), lambda: K.touching(ctx, hands(ctx), [ent]))


def knife_side(ctx, f=None) -> str:
    s = sc(ctx)
    g = {sd: K.grasped_by(ctx, sd, s.knife, min_fingers=2).holds for sd in ("R", "L")}
    if f is not None:
        return "R" if g["R"][f] or not g["L"][f] else "L"
    return "R" if g["R"].sum() >= g["L"].sum() else "L"


def edge_world(ctx) -> np.ndarray:
    """(T, 11, 3) blade edge points."""
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, s.knife)
        T = len(p)
        e = np.broadcast_to(s.edge, (T, 11, 3)).reshape(-1, 3)
        qq = np.repeat(q, 11, axis=0)
        return (np.repeat(p, 11, axis=0) + S.qrot(qq, e)).reshape(T, 11, 3)
    return ctx.memo("edge", build)


def edge_in_tomato(ctx) -> dict:
    """Per frame: the lowest in-footprint edge point's height over the tomato's base, and its mean position."""
    def build():
        s = sc(ctx)
        E = edge_world(ctx)
        pt, _ = K.obj_pose(ctx, s.tom)
        d = np.linalg.norm(E[:, :, :2] - pt[:, None, :2], axis=2)
        inside = d <= FOOT_FRAC * s.r
        z = np.where(inside, E[:, :, 2] - pt[:, None, 2], np.inf)
        zmin = z.min(axis=1)
        mean = np.where(inside[:, :, None], E, 0.0).sum(1) / np.maximum(inside.sum(1), 1)[:, None]
        # v7: the fruit's own top and lowest surface ON THE CUT PLANE (the blade plane through the in-footprint
        # edge points, offset p from the tomato's axis): ellipsoid section, clipped at the resting patch (bottom 0 where the
        # plane crosses the patch, so central cuts still go to the board); the cylinder (0, s.h) without the shape
        zb, zt = np.zeros(len(zmin)), np.full(len(zmin), s.h)
        if s.ell is not None:
            a, c, zc = s.ell
            _, qk = K.obj_pose(ctx, s.knife)
            nb = S.qrot(qk, np.broadcast_to([0.0, 0.0, 1.0], (len(zmin), 3)))
            p = np.abs(((mean - pt)[:, :2] * nb[:, :2]).sum(1)) / np.maximum(np.linalg.norm(nb[:, :2], axis=1), 1e-9)
            w = c * np.sqrt(np.clip(1.0 - (p / a) ** 2, 0.0, 1.0))
            zb, zt = np.maximum(0.0, zc - w), np.minimum(s.h, zc + w)
        clear, over = zmin - zb, zmin - zt
        return {"z": zmin, "clear": clear, "over": over, "mean": mean, "any": inside.any(axis=1)}
    return ctx.memo("eit", build)


def cuts(ctx) -> list[dict]:
    """Through-passes of the blade edge (judgment call 2), after the tomato is on the board (E3) and the knife taken."""
    def build():
        s = sc(ctx)
        f3, f4 = ctx.event("E3"), ctx.event("E4")
        if f3 is None or f4 is None:
            return []
        g = edge_in_tomato(ctx)
        z, a = g["z"], max(f3, f4)
        knife_t = K.touching(ctx, [s.knife], [s.tom], threshold=OBJ_TOUCH_N)
        _, qk = K.obj_pose(ctx, s.knife)
        nb = S.qrot(qk, np.broadcast_to([0.0, 0.0, 1.0], (ctx.T, 3)))     # the blade's normal (slicing axis)
        pt, _ = K.obj_pose(ctx, s.tom)
        a_sep = ctx.log.arrays.get("extra/tomato_cut_sep")
        sep = None if a_sep is None else np.rint(np.asarray(a_sep, np.float64).reshape(ctx.T)).astype(int)
        G, used = B.n_frames(SEP_GRACE_S, ctx.hz), 0
        out, f = [], a
        while f < ctx.T:
            hi = np.flatnonzero(g["over"][f:] >= -TOP_MARGIN)       # v7: above the fruit's own top on the plane
            if not hi.size:
                break
            f0 = f + int(hi[0])
            lo = np.flatnonzero(g["clear"][f0:] <= BOARD_MARGIN)      # v7: board OR the fruit's own bottom
            if not lo.size:
                break
            f1 = f0 + int(lo[0])
            seg = slice(f0, f1 + 1)
            if np.isinf(z[seg]).any():                     # left the footprint: not one pass
                f = f0 + 1 + int(np.flatnonzero(np.isinf(z[f0:f1 + 1]))[-1])
                continue
            side = knife_side(ctx, f1)
            steady = K.touching(ctx, K.hand(K.other(side)).links, [s.tom])[seg].mean()
            touched = bool(knife_t[seg].any())
            n = nb[f0] * (1.0 if nb[f0][np.argmax(np.abs(nb[f0]))] >= 0 else -1.0)
            pos = float(np.dot(g["mean"][f1] - pt[f1], n))
            # v5 (stricter): real cutting = a lattice interface separates in [f0, f1 + 0.5 s]; each
            # separation is credited to one pass only (a geometric pass that breaks nothing is not a cut)
            if sep is None:
                real = False
            else:
                end = min(ctx.T - 1, f1 + G)
                lvl = max(used, int(sep[max(0, f0 - 1)]))
                real = int(sep[end]) > lvl
                if real:
                    used = int(sep[end])
            out.append({"f0": f0, "f1": f1, "pos": pos, "steady": float(steady), "touched": touched, "real": real,
                        "ok": touched and steady >= 0.5 and real, "side": side})
            f = f1 + 1
        return out
    return ctx.memo("cuts", build)


def distinct_cuts(ctx) -> list[dict]:
    keep = []
    for c in cuts(ctx):
        if c["ok"] and all(abs(c["pos"] - k["pos"]) >= CUT_SEP for k in keep):
            keep.append(c)
    return keep


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = sc(ctx).z_T
    pr, _ = K.link_pose(ctx, K.hand("R").palm)
    pl, _ = K.link_pose(ctx, K.hand("L").palm)
    return B.first_true((pr[:, 2] > z) | (pl[:, 2] > z))


def resting_on(ctx, obj, sup, after, carry_s=CARRY_S) -> int | None:
    if after is None:
        return None
    on = K.touching(ctx, [obj], [sup], threshold=OBJ_TOUCH_N)
    m = on & ~hand_on(ctx, obj) & K.still(ctx, obj)
    f = B.first_held(m, ctx.hz, REST_S, after + 1)
    if f is None:
        return None
    w = int(round(carry_s * ctx.hz))
    return f if bool(hand_on(ctx, obj)[max(0, f - w):f + 1].any()) else None


def e3(ctx):
    s = sc(ctx)
    return resting_on(ctx, s.tom, s.board, ctx.event("E2"), carry_s=CARRY_TOM_S)


def e5(ctx):
    d = distinct_cuts(ctx)
    return d[0]["f1"] if d else None


def e6(ctx):
    d = distinct_cuts(ctx)
    return d[N_CUTS - 1]["f1"] if len(d) >= N_CUTS else None


def e7(ctx):
    s = sc(ctx)
    return resting_on(ctx, s.knife, s.board, ctx.event("E5"))


def e8(ctx):
    f7 = ctx.event("E7")
    if f7 is None:
        return None
    s = sc(ctx)
    m = K.home_mask(ctx, "R") & K.home_mask(ctx, "L") & ~K.touching(ctx, hands(ctx), [s.tom, s.knife, s.board])
    return B.first_held(m, ctx.hz, HOLD_S, f7 + 1)


def _lift(name_fn):
    def ev(ctx):
        o = name_fn(sc(ctx))
        return K.ev(lambda c: K.lifted(c, o) & hand_on(c, o), hold_s=HOLD_S, after="E1")(ctx)
    return ev


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the table top"),
    Event("E2", "Tomato taken", _lift(lambda s: s.tom), "after E1: the tomato lifted >= 3 cm, a hand on it, 0.2 s"),
    Event("E3", "Tomato on the board", e3, "after E2: resting on the board, no hand 0.5 s, still; a hand on it in "
          "the 3 s before (v4: the lattice rings ~2 s)"),
    Event("E4", "Knife taken", _lift(lambda s: s.knife), "after E1: the knife lifted >= 3 cm, a hand on it, 0.2 s"),
    Event("E5", "First cut", e5, "after E3 and E4: the blade edge passes through the tomato (in its footprint, from its "
          "top to <= 3 mm over the board; v7: the fruit's own top / bottom on the cut plane), touching it, "
          "the other hand on the tomato for >= half the pass, and (v5) a "
          "lattice interface separates during the pass or <= 0.5 s after it (real cutting)"),
    Event("E6", "About 5 slices", e6, "the 4th distinct cut (cut planes >= 6 mm apart)"),
    Event("E7", "Knife on the board", e7, "after E5: the knife resting on the board, no hand 0.5 s, still; a hand on it "
          "in the second before"),
    Event("E8", "Hands home", e8, "after E7: both wrists home, hands off, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate_e5(ctx):
    return ctx.event("E5") is not None, "E5 (first cut) not detected"


def check_m4(ctx):
    side = K.other(knife_side(ctx))
    r = K.check_path_ratio(side, "E2")(ctx)
    return ItemResult(r.score, r.evidence, f"({'right' if side == 'R' else 'left'} hand, the tomato) {r.note}")


def check_m5(ctx):
    s = sc(ctx)
    return K.check_plausibility(objects=(s.tom, s.knife, s.board), reach=(K.other(knife_side(ctx)), ("onset", "E2"),
                                                                          "E2"))(ctx)


def _cut_windows(ctx):
    return [slice(c["f0"], c["f1"] + 1) for c in distinct_cuts(ctx)]


def check_c1(ctx):
    """Claw: during the cuts the steadying hand touches the tomato with fingertips, not the palm."""
    s = sc(ctx)
    ws = _cut_windows(ctx)
    side = K.other(knife_side(ctx))
    H = K.hand(side)
    tips = [H.fingers[f][-1] for f in H.fingers]
    fr = []
    for w in ws:
        t = K.touching(ctx, tips, [s.tom])[w]
        p = K.touching(ctx, [H.palm], [s.tom])[w]
        fr.append(float((t & ~p).mean()))
    v = float(np.mean(fr)) if fr else 0.0
    return ItemResult(B.ramp(-v, -0.8, -0.3), {"claw_frac": v}, f"Fingertips (no palm) steady the tomato on {v:.0%} of "
                      f"the cutting frames (full credit >= 80 %, 0 at 30 %).")


def check_c2(ctx):
    ws = _cut_windows(ctx)
    side = K.other(knife_side(ctx))
    H = K.hand(side)
    links = [l for f in H.fingers.values() for l in f]
    E = edge_world(ctx)
    gmin = np.inf
    for w in ws:
        for l in links:
            p, _ = K.link_pose(ctx, l)
            gmin = min(gmin, float(np.linalg.norm(E[w] - p[w][:, None, :], axis=2).min()))
    return ItemResult(B.ramp(-gmin, -GAP_FULL, -GAP_ZERO), {"min_gap_m": gmin},
                      f"Closest approach of the blade edge to the steadying fingers during the cuts: {gmin * 1000:.0f} mm "
                      f"(full credit >= {GAP_FULL * 1000:.0f} mm, 0 at {GAP_ZERO * 1000:.0f} mm).")


def push_down(ctx) -> np.ndarray:
    def build():
        s, ct = sc(ctx), ctx.ct
        idx = ct.records([s.knife], [s.tom])
        out = np.zeros(ctx.T)
        if len(idx) == 0:
            return out
        n = ct.outward_normal(idx, s.tom)
        f, F = ct.frame[idx], ct.force_[idx]
        return np.bincount(f, weights=F * n[:, 2], minlength=ctx.T)[:ctx.T]     # + = the knife presses down
    return ctx.memo("push", build)


def check_c3(ctx):
    ws = _cut_windows(ctx)
    pk = max((float(push_down(ctx)[w].max()) for w in ws), default=0.0)
    return ItemResult(B.ramp(pk, PUSH_FULL, PUSH_ZERO), {"peak_push_N": pk},
                      f"Peak net vertical knife force on the tomato while cutting: {pk:.1f} N (full credit <= "
                      f"{PUSH_FULL:g} N, 0 at {PUSH_ZERO:g} N).")


def check_c5(ctx):
    s = sc(ctx)
    a = ctx.event("E3")
    off = ~K.touching(ctx, [s.tom], [s.board], threshold=OBJ_TOUCH_N)[a:] & ~hand_on(ctx, s.tom)[a:]
    tt = float(off.sum()) / ctx.hz
    return ItemResult(B.ramp(tt, 0.0, 1.0) if tt > 0 else 1.0, {"off_board_s": tt},
                      f"After it was set on the board the tomato was off the board (and not held) for {tt:.2f} s "
                      f"(full credit 0 s, 0 at 1 s).")


def check_x3(ctx):
    d = distinct_cuts(ctx)
    n = min(len(d), N_CUTS)
    bad = [c for c in cuts(ctx) if not c["ok"]]
    return ItemResult(n / N_CUTS, {"cuts": len(d), "rejected": len(bad)},
                      f"{len(d)} distinct cuts through the tomato ({N_CUTS} make about 5 slices)" +
                      (f"; {len(bad)} passes not counted (no contact or no steadying hand)" if bad else "") + ".")


def check_x4(ctx):
    d = sorted(c["pos"] for c in distinct_cuts(ctx))
    if len(d) < 2:
        return ItemResult(0.0, {}, "Fewer than two cuts: no slice thickness to judge.")
    sp = np.diff(d)
    ok = float(np.mean((sp >= SLICE_LO) & (sp <= SLICE_HI)))
    return ItemResult(ok, {"spacing_mm": (sp * 1000).round(1).tolist()},
                      f"Slice spacing {', '.join(f'{v * 1000:.0f}' for v in sp)} mm; {ok:.0%} within "
                      f"{SLICE_LO * 1000:.0f}-{SLICE_HI * 1000:.0f} mm.")


def check_x6(ctx):
    s = sc(ctx)
    tb = bool(K.touching(ctx, [s.tom], [s.board], threshold=OBJ_TOUCH_N)[-1])
    kb = bool(K.touching(ctx, [s.knife], [s.board], threshold=OBJ_TOUCH_N)[-1])
    free = not bool(K.touching(ctx, hands(ctx), [s.tom, s.knife])[-1])
    sc_ = 0.5 * (tb and free) + 0.5 * (kb and free)
    return ItemResult(sc_, {"tomato_on_board": tb, "knife_on_board": kb, "hands_off": free},
                      f"At the end the tomato is {'on' if tb else 'off'} the board, the knife "
                      f"{'on' if kb else 'off'} it, hands {'off' if free else 'on'}.")


def _allowed(ctx):
    s = sc(ctx)
    a = dict(K.ALLOWED_SEATED)
    a["R_hand"] = a["L_hand"] = [s.tom, s.knife, s.board, "table:top"]
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E5"), ("E4", "<", "E5"), ("E5", "<=", "E6"),
         ("E6", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band("E1", "E8", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Wrist", "The hand reaches for the tomato", 3, check_m4),
    Item("M5", "motion", "Body", "Physically plausible human motion", 6, check_m5, multiplier="progress"),
    Item("M6", "motion", "R hand", "The right hand returns to the lap", 3, K.check_home("R"),
         gate=K.gate_event("E7", "knife on the board"), gate_label="E7"),
    Item("M7", "motion", "L hand", "The left hand returns to the lap", 3, K.check_home("L"),
         gate=K.gate_event("E7", "knife on the board"), gate_label="E7"),
    # ---- Contact (30)
    Item("C1", "contact", "Steadying hand", "The tomato is held steady with the fingertips (a claw)", 6, check_c1,
         gate=gate_e5, gate_label="E5"),
    Item("C2", "contact", "Steadying hand", "The fingers stay clear of the blade", 8, check_c2, gate=gate_e5,
         gate_label="E5"),
    Item("C3", "contact", "Knife", "The knife is not forced down", 5, check_c3, gate=gate_e5, gate_label="E5"),
    Item("C4", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C5", "contact", "Tomato", "The tomato stays on the board", 6, check_c5,
         gate=K.gate_event("E3", "tomato on the board"), gate_label="E3"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Tomato", "The tomato is set on the board", 6,
         K.check_event("E3", "The tomato was set on the board at {t}.", "The tomato was never set on the board.")),
    Item("X2", "manipulation", "Knife", "The knife is taken", 5,
         K.check_event("E4", "The knife was taken at {t}.", "The knife was never taken.")),
    Item("X3", "manipulation", "Tomato", "The tomato is cut into about 5 slices (the success criterion)", 18, check_x3),
    Item("X4", "manipulation", "Tomato", "The slices are of even thickness", 6, check_x4,
         gate=K.gate_event("E6", "about 5 slices"), gate_label="E6"),
    Item("X5", "manipulation", "Knife", "The knife is laid on the board", 6,
         K.check_event("E7", "The knife was laid on the board at {t}.", "The knife was not laid on the board.")),
    Item("X6", "manipulation", "All", "End state: the tomato and the knife on the board, released", 4, check_x6,
         gate=K.gate_event("E7", "knife on the board"), gate_label="E7"),
]


def build_rubric() -> Rubric:
    return Rubric(task="slice_tomato", title="Slice a tomato", items=list(ITEMS), events=list(EVENTS))
