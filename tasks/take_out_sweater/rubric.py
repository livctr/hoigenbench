"""take_out_sweater rubric (draft; status pending_physics): source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Sweater state from extra/sweater_verts; the drawer is the drawer fixture
(constants objects.drawer: entity = the handle, moving.entity = the drawer box, mount.box_world = the carcass;
extra/drawer_q = extension, m). Cloth measures: hoigenbench/taskkit/cloth.py.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.taskkit import cloth as CL
from hoigenbench.taskkit import rubric as K

SW, DR = "sweater", "drawer"
HOLD_S = 0.2                 # chosen (as tv_remote)
OPEN_M = 0.25                # chosen: "open" = >= 0.25 m of the 0.30 m travel (the 0.32 m folded sweater comes out)
CLOSED_M = 0.01              # chosen: closed = within 1 cm of fully in
LIFT_FRAC = 0.95             # chosen: lifted out = >= 95 % of the vertices above the carcass top + 1 cm, held
LIFT_DZ = 0.01               # chosen
TOP_DZ = 0.12                # chosen: on top = <= 12 cm above the top (CHOICE 1: centroid over the top, >= 90 % of the
                             # vertices over it, those not below its surface)
TOP_FRAC = 0.90              # chosen (CHOICE 1): share of the vertices over the top's footprint
BOTH_FRAC = 0.5              # chosen (CHOICE 4): both hands hold on >= 50 % of [E3, E4], or both at E4
HANDLE_FRAC = 0.5            # chosen (CHOICE 5): a hand on the handle on >= 50 % of the opening travel
KEEP_RMSD_M = 0.035          # calibrated (CHOICE 6, 2026-11-24; was 2.5 cm "to calibrate"): still folded = RMS
                             # distance to the start shape (rigidly aligned) <= 3.5 cm. Between the cleanest rigged lay-down
                             # (2.8 cm: 3 layers in order, top flap rumpled) and the scrambled fake (4.2 cm) / a fold open
                             # 30 deg (4.7 cm). No human data: an estimate.
KEEP_AREA = 0.25             # chosen: and the footprint within 25 % of its start
RELEASE_S = 0.5              # chosen
SETTLE_V, SETTLE_S = 0.02, 0.5         # chosen
SLAM_FULL, SLAM_ZERO = 0.5, 1.0        # chosen: drawer closing speed (m/s) at full credit / 0 (a gentle push ~0.2-0.4)
TIME_FULL, TIME_ZERO = 20.0, 40.0      # chosen: a person needs ~8-12 s (estimate, no timed data)


class Scene:
    def __init__(self, C):
        d = C["objects"][DR]
        self.handle = d.get("entity", DR)
        self.box = d["moving"]["entity"]
        self.mount = d["mount"]["entity"]
        b = d["mount"]["box_world"]
        c, h = np.asarray(b["centre"], float), np.asarray(b["half"], float)
        self.top_z = float(c[2] + h[2])
        self.top_poly = np.array([[c[0] - h[0], c[1] - h[1]], [c[0] + h[0], c[1] - h[1]], [c[0] + h[0], c[1] + h[1]],
                                  [c[0] - h[0], c[1] + h[1]]])
        s = C["objects"][SW]
        self.ent = s.get("entity", SW)


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def V(ctx):
    return CL.verts(ctx, SW)


def q(ctx) -> np.ndarray:
    return ctx.memo("q", lambda: np.abs(K.joint_q(ctx, DR)))


def holds_any(ctx):
    s = sc(ctx)
    return ctx.memo("holds", lambda: CL.holds(ctx, "R", s.ent) | CL.holds(ctx, "L", s.ent))


def hands():
    return K.hand("R").links + K.hand("L").links


def on_drawer(ctx) -> np.ndarray:
    s = sc(ctx)
    return ctx.memo("on_drawer", lambda: ctx.ct.c(hands(), [s.handle, s.box]))


def lifted_out(ctx) -> np.ndarray:
    s = sc(ctx)
    return ctx.memo("lifted", lambda: holds_any(ctx) & ((V(ctx)[:, :, 2] > s.top_z + LIFT_DZ).mean(1) >= LIFT_FRAC))


def on_top(ctx) -> np.ndarray:
    """CHOICE 1: the centroid over the top, >= 90 % of the vertices over its footprint, none of those
    below its surface (an overhanging edge may hang down), and nothing more than 12 cm above it."""
    def build():
        s = sc(ctx)
        Vt = V(ctx)
        ins = np.stack([CL.points_in_poly(Vt[f, :, :2], s.top_poly) for f in range(ctx.T)])
        cen = np.stack([CL.points_in_poly(Vt[f, :, :2].mean(0, keepdims=True), s.top_poly)[0] for f in range(ctx.T)])
        z = Vt[:, :, 2]
        z_in = np.where(ins, z, np.inf).min(1)
        return cen & (ins.mean(1) >= TOP_FRAC) & (z_in >= s.top_z - 0.005) & (z.max(1) <= s.top_z + TOP_DZ)
    return ctx.memo("on_top", build)


def kept(ctx, f) -> dict:
    Vt, F = V(ctx), CL.faces(ctx, SW)
    r = CL.shape_rmsd(Vt[0], Vt[f])
    a0 = CL.footprint(Vt[0], F)["area"]
    a1 = CL.footprint(Vt[f], F)["area"]
    ratio = a1 / a0 if a0 > 0 else np.inf
    return {"rmsd_m": r, "area_ratio": ratio, "ok": r <= KEEP_RMSD_M and abs(ratio - 1) <= KEEP_AREA}


# ---- events --------------------------------------------------------------------------------------------------------
def e1(ctx):
    """v6 (standing): a palm has moved 5 cm from its start (was: a palm above the 0.74 m table top, seated)."""
    up = np.zeros(ctx.T, bool)
    for s_ in "RL":
        P = K.link_pose(ctx, K.hand(s_).palm)[0]
        up |= np.linalg.norm(P - P[0], axis=1) > 0.05
    return B.first_true(up, 0)


def e2(ctx):
    """Drawer opened: >= 0.25 m out while a hand is on the drawer (handle or box)."""
    return B.first_true((q(ctx) >= OPEN_M) & np.convolve(on_drawer(ctx), np.ones(15, int), "same").astype(bool), 0)


def e3(ctx):
    return B.first_held(holds_any(ctx), ctx.hz, HOLD_S, B.after(ctx.event("E2")))


def e4(ctx):
    return B.first_true(lifted_out(ctx), ctx.event("E3"))


def e5(ctx):
    """Laid on top: after E4, on top, released 0.5 s, still."""
    s = sc(ctx)
    off = ~ctx.ct.c(hands(), s.ent)
    n = int(round(RELEASE_S * ctx.hz))
    off_h = np.convolve(off.astype(int), np.ones(n, int))[:ctx.T] >= n
    return B.first_true(on_top(ctx) & off_h & CL.settled(ctx, SW, SETTLE_V, SETTLE_S), B.after(ctx.event("E4")))


def e6(ctx):
    """CHOICE 3: the drawer closed after the sweater left it (E5, else E4 when it never settled on
    top: chains are chosen), by the body (any body link touched the drawer after that; the drawer has no soft close,
    and C3 charges a forearm)."""
    f5 = ctx.event("E4")          # v7: closed after the sweater is out of the drawer (E4), before or after it is laid
    if f5 is None:
        return None
    s = sc(ctx)
    body_on = ctx.ct.c(K.body_links(ctx), [s.handle, s.box])
    touched = np.cumsum(body_on & (np.arange(ctx.T) > f5)) > 0
    return B.first_true((q(ctx) <= CLOSED_M) & touched, f5 + 1)


def e7(ctx):
    f5, f6 = ctx.event("E5"), ctx.event("E6")      # v7: home after BOTH the lay (E5) and the close (E6)
    if f6 is None:
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), B.after(f6 if f5 is None else max(f5, f6)))


def first_drawer_touch(ctx):
    """Frame of the first hand contact with the drawer (the end of the reach)."""
    return B.first_true(on_drawer(ctx), 0)


# ---- items ---------------------------------------------------------------------------------------------------------
def check_handle(ctx) -> ItemResult:
    """CHOICE 5: a hand on the handle on >= 50 % of the frames in which the drawer travels out (from
    2 cm out to E2), not one touch in the 1.5 s before."""
    s = sc(ctx)
    f = ctx.event("E2")
    if f is None:
        return ItemResult(0.0, {}, "The drawer was never opened by a hand.")
    qq = q(ctx)
    moving = np.diff(qq, prepend=qq[0]) > 1e-4
    moving[f + 1:] = False
    moving &= qq >= 0.02
    if not moving.any():
        return ItemResult(0.0, {}, "No outward travel of the drawer found before E2.")
    fr = float(ctx.ct.c(hands(), s.handle)[moving].mean())
    return ItemResult(float(fr >= HANDLE_FRAC), {"handle_frac": fr},
                      f"A hand is on the handle on {fr:.0%} of the opening travel (needs {HANDLE_FRAC:.0%}).")


def check_two_hands(ctx) -> ItemResult:
    s = sc(ctx)
    f3, f4 = ctx.event("E3"), ctx.event("E4")
    if f4 is None:
        return ItemResult(0.0, {}, "The sweater was never lifted out.")
    w = slice(f3 if f3 is not None else 0, f4 + 1)
    bm = CL.holds(ctx, "R", s.ent) & CL.holds(ctx, "L", s.ent)
    fr = float(bm[w].mean())
    ok = bool(bm[f4]) or fr >= BOTH_FRAC                    # CHOICE 4
    return ItemResult(float(ok), {"both_frac": fr, "both_at_E4": bool(bm[f4])},
                      f"Both hands hold the sweater on {fr:.0%} of [E3, E4] and {'' if bm[f4] else 'not '}at the lift "
                      f"(needs both at E4 or >= {BOTH_FRAC:.0%}).")


def check_slam(ctx) -> ItemResult:
    f5 = ctx.event("E4")                                  # v7: the closing phase starts at the lift-out (E4)
    qq = q(ctx)
    if f5 is None:
        return ItemResult(0.0, {}, "No closing phase (the sweater was never lifted out).")
    v = np.abs(np.diff(qq[f5:])) * ctx.hz if ctx.T - f5 > 1 else np.zeros(1)
    vm = float(v.max()) if len(v) else 0.0
    return ItemResult(B.ramp(vm, SLAM_FULL, SLAM_ZERO), {"v_max": vm},
                      f"Peak drawer closing speed {vm:.2f} m/s (full credit <= {SLAM_FULL}, 0 at {SLAM_ZERO}).")


def check_on_top(ctx) -> ItemResult:
    """CHOICE 2: laid on top (E5) AND still on top at the end; laid there and then moved off: 0.3."""
    f = ctx.event("E5")
    if f is None:
        return ItemResult(0.0, {}, "The sweater was never laid on top of the dresser (E5).")
    end = bool(on_top(ctx)[-1])
    return ItemResult(1.0 if end else 0.3, {"E5": f, "on_top_at_end": end},
                      f"Laid on top at {ctx.fmt_t(f)}; " + ("still there at the end." if end else
                                                             "NOT on top at the end (0.3: laid there, then moved off)."))


def check_kept(ctx) -> ItemResult:
    """Still folded when laid down (E5) and, CHOICE 2, still folded and on top at the end."""
    f = ctx.event("E5")
    if f is None:
        return ItemResult(0.0, {}, "The sweater was never laid on top, so its fold is not judged.")
    k = kept(ctx, f)
    ke = kept(ctx, ctx.T - 1)
    end_top = bool(on_top(ctx)[-1])
    ok = k["ok"] and ke["ok"] and end_top
    return ItemResult(float(ok), {"at_E5": k, "at_end": ke, "on_top_at_end": end_top},
                      f"Laid down still folded: RMS change of shape {k['rmsd_m'] * 100:.1f} cm at E5, "
                      f"{ke['rmsd_m'] * 100:.1f} cm at the end (max {KEEP_RMSD_M * 100:.1f}), footprint "
                      f"{k['area_ratio']:.2f} / {ke['area_ratio']:.2f} x its start; on top at the end: {end_top}.")


def check_ev(eid, done, missing):
    return K.check_event(eid, done, missing)


def _home_both(ctx) -> ItemResult:
    r = K.check_home("R")(ctx)
    l = K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.evidence, "L": l.evidence}, f"{r.note} {l.note}")


ALLOWED = {**K.ALLOWED_STANDING, "R_hand": [SW, DR, "drawer_drawer", "drawer_mount", "table:top"],
           "L_hand": [SW, DR, "drawer_drawer", "drawer_mount", "table:top"]}


def build_rubric() -> Rubric:
    g = K.gate_event
    events = [
        Event("E1", "Hands up", e1, "a palm moved 5 cm from its start"),
        Event("E2", "Drawer opened", e2, ">= 0.25 m out with a hand on the drawer"),
        Event("E3", "Sweater held", e3, "after E2: a hold (pinch / gather) >= 0.2 s"),
        Event("E4", "Lifted out", e4, "after E3: >= 95 % above the chest's top while held"),
        Event("E5", "Laid on top", e5, "after E4: over the top, <= 12 cm high, released 0.5 s, still"),
        Event("E6", "Drawer closed", e6, "after E4 (the sweater is out; before or after the lay) and a body contact on the drawer after it: within 1 cm "
              "of closed"),
        Event("E7", "Hands home", e7, "after E5 and E6: both wrists within 5 cm and 30 deg of their start"),
    ]
    order = [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<=", "E4"), ("E4", "<", "E5"), ("E4", "<", "E6"),
             ("E5", "<", "E7"), ("E6", "<", "E7")]   # v7: E5 / E6 unordered
    items = [
        Item("M1", "motion", "Body", "Phases happen in the stated order", 5, K.check_order(order)),
        Item("M2", "motion", "Body", "The person stays standing in place", 3, K.check_standing(), multiplier="progress"),
        Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
             K.check_time_band(("onset", "R", "E2"), "E6", TIME_FULL, TIME_ZERO), gate=g("E6"), gate_label="E6"),
        Item("M4", "motion", "Body", "Physically plausible human motion", 5,
             K.check_plausibility(objects=(SW, DR)), multiplier="progress"),
        Item("M5", "motion", "R hand", "A smooth reach to the drawer handle", 3,
             K.check_smoothness("R", (("onset", first_drawer_touch), first_drawer_touch), what="the reach to the handle"),
             gate=g("E2"), gate_label="E2"),
        Item("M6", "motion", "Hands", "Both hands return to their start", 5, _home_both, gate=g("E6"), gate_label="E6"),
        Item("C1", "contact", "R hand", "The drawer is pulled open by its handle", 6, check_handle, gate=g("E2"),
             gate_label="E2"),
        Item("C2", "contact", "Hands", "Both hands lift the folded sweater", 8, check_two_hands, gate=g("E3"),
             gate_label="E3"),
        Item("C3", "contact", "All links", "Only the hands touch the sweater and drawer", 6,
             K.check_allowed_contacts(ALLOWED), multiplier="progress"),
        Item("C4", "contact", "R hand", "The drawer is closed without slamming", 5, check_slam, gate=g("E6"),
             gate_label="E6"),
        Item("C5", "contact", "Hands", "The hands let go of the sweater on top", 5,
             check_ev("E5", "Released on top at {t}.", "Never released on top of the chest."), gate=g("E4"),
             gate_label="E4"),
        Item("X1", "manipulation", "Drawer", "The drawer is opened", 6,
             check_ev("E2", "Opened at {t}.", "The drawer was never opened 0.25 m by a hand.")),
        Item("X2", "manipulation", "Sweater", "The sweater is lifted out of the drawer", 9,
             check_ev("E4", "Lifted out at {t}.", "The sweater was never lifted out in a hold.")),
        Item("X3", "manipulation", "Sweater", "It is laid on top of the dresser, and stays there", 10, check_on_top),
        Item("X4", "manipulation", "Sweater", "Still folded (success)", 12, check_kept, gate=g("E5"), gate_label="E5"),
        Item("X5", "manipulation", "Drawer", "The drawer is closed afterwards (success)", 8,
             check_ev("E6", "Closed at {t}.", "The drawer was not closed after the sweater was taken out.")),
    ]
    return Rubric(task="take_out_sweater", title="Take a sweater out of the dresser", items=items, events=events)
