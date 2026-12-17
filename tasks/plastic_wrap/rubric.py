"""plastic_wrap rubric (ADL-058; 2026-11-15): tasks/plastic_wrap/source/rubric.md on logs.

STATUS pending_physics: written against the PLANNED physics (cling film pulled off a roll, torn on the serrated edge,
clinging to the bowl's rim; MuJoCo 4.0.1 has the inextensible film but no tearing and no cling, and the benchmark's rules
forbid emulated cutting and allow adhesion only as a constant declared patch). The rubric reads what the built scene
logs today (the drawer's extension extra/drawer_q, the box's and bowl's frames, contacts) plus the planned film
(extra/film_verts, 11 columns x 21 rows, 3 cm; row 20 = the free end) and its contacts with the bowl. The tear is
re-derived from the vertices (an inextensible edge longer than 3x its rest length has parted); the seal from film-bowl
contacts along the rim.

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand leads; the other steadies the box and helps lay the sheet.
  2. "Open the drawer and take the wrap" = the drawer >= 18 cm out with a hand on it (the box then clears the
     carcass), then the box lifted >= 5 cm with a hand on it.
  3. "Pull out enough to cover the bowl" = >= 30 cm of film beyond the serrated edge with a hand on it.
  4. "Tear it on the serrated edge" = every column parts on a row whose box-side end is <= 3 cm from the edge line.
  5. "Covered and sealed" = >= 95 % of the bowl's opening under the film, film-bowl contact on >= 90 % of 24 rim
     sectors, holding with no hand on the film for 0.5 s (a hand pressed it in the 2 s before).
  6. "Box back in the drawer; drawer closed" = the box at rest inside the drawer's box (released 0.5 s), then the
     drawer <= 1 cm out with a hand on it in the 0.5 s before.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DR, BOX, BOWL, FILM = "drawer", "wrapbox", "bowl", "film"
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote)
REST_S = 0.5                 # chosen: released / resting = no hand for 0.5 s
CARRY_S = 1.0                # chosen: a hand on it within 1 s before it came to rest (recurring hole 7)
TOUCH_S = 0.5                # chosen: "a hand on it in the last 0.5 s"
PRESS_S = 2.0                # chosen: the film pressed (a hand on it) within 2 s before the seal holds alone
OPEN_M = 0.18                # derived: the box's back face sits 0.185 m behind the carcass front (task.yaml)
CLOSED_M = 0.01              # chosen: closed = <= 1 cm out
TAKE_M = 0.05                # chosen: "taken" = lifted >= 5 cm over its rest height
DRAWN_M = 0.30               # derived: the 159 mm bowl + ~7 cm overhang a side (chosen) ~ 0.30 m
SEP_X = 3.0                  # chosen: an edge > 3x its rest length has parted (inextensible film)
TEAR_TOL = 0.03              # chosen: the parted row's box-side end within 3 cm of the serrated edge line (1 row)
COVER_FRAC = 0.95            # chosen: >= 95 % of the opening covered
SEAL_FRAC = 0.90             # chosen: film-bowl contact in >= 90 % of 24 rim sectors
SEAL_DZ = 0.015              # chosen: a seal contact lies within 1.5 cm of the rim height ...
SEAL_DR = 0.015              # chosen: ... and within 1.5 cm of the rim radius
COVER_DZ = (-0.01, 0.04)     # chosen: a film vertex over the opening lies 1 cm below to 4 cm above the rim plane
LAY_WIN_S = 0.3              # chosen: both hands on the film within 0.3 s of its first touch of the rim
PRESS_R = 0.025              # chosen: a fingertip within 2.5 cm of a rim sector "presses" it
STEADY_FRAC = 0.8            # chosen: the box held on >= 80 % of the 0.5 s before the tear
MOVE_FULL, MOVE_ZERO = 0.01, 0.05      # chosen: the bowl moved <= 1 cm = full, 0 at 5 cm
LDLJ_FULL, LDLJ_ZERO = -6.0, -12.0     # placeholder (the kit's check_smoothness defaults, drink_water CHOICE 7)
TIME_FULL, TIME_ZERO = 45.0, 90.0      # estimate / chosen: drawer 3 s, box 3 s, pull 3 s, tear 1 s, lay 3 s, press
                                       # 4 s, box back 3 s, close 2 s ~ 22-30 s; no timed data found
RIM_R, RIM_Z = 0.0795, 0.053           # derived: catalog bowl round_profile (YCB enamel bowl rim r 79.5 mm at 53 mm)


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def tips(ctx):
    return [K.hand(s).fingers[f][-1] for s in ("R", "L") for f in K.hand(s).fingers]


def touch_recent(ctx, links, ents, win_s=TOUCH_S) -> np.ndarray:
    m = K.touching(ctx, links, ents)
    n = B.n_frames(win_s, ctx.hz)
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(ctx.T)
    return (c[i + 1] - c[np.maximum(0, i - n)]) > 0


def fc(ctx):
    return K.obj_const(ctx, FILM)


def verts(ctx):
    c = fc(ctx)
    return ctx.memo("V", lambda: np.asarray(ctx.log.arrays["extra/film_verts"], np.float64).reshape(
        ctx.T, int(c["cols"]), int(c["rows"]), 3))


def q_dr(ctx):
    """The drawer's extension DERIVED from the logged handle frame (its travel along the joint axis from
    handle_pose0); extra/drawer_q is only a cross-check."""
    def build():
        c = K.obj_const(ctx, DR)
        p, _ = K.obj_pose(ctx, DR)
        return (p - np.asarray(c["handle_pose0"]["pos"], float)) @ np.asarray(c["joint"]["axis_world"], float)
    return ctx.memo("q", build)


def movers(ctx):
    """Links that may move the drawer: either hand or forearm (CHOICE PW-1; utensils_in_drawer CHOICE 1 precedent)."""
    return hands(ctx) + [K.hand("R").forearm, K.hand("L").forearm]


def dr_ents(ctx):
    return K.obj_entities(ctx, DR)


def edge_line(ctx):
    def build():
        p, q = K.obj_pose(ctx, BOX)
        a, b = (np.asarray(v, float) for v in fc(ctx)["edge_local"])
        return p + S.qrot(q, np.broadcast_to(a, (ctx.T, 3))), p + S.qrot(q, np.broadcast_to(b, (ctx.T, 3)))
    return ctx.memo("edge", build)


def drawn_len(ctx) -> np.ndarray:
    """Per frame: how far the free end lies beyond the serrated edge line (m, along the film's middle column)."""
    def build():
        V = verts(ctx)
        a, b = edge_line(ctx)
        mid = V[:, V.shape[1] // 2, -1]
        u = (b - a) / np.linalg.norm(b - a, axis=1, keepdims=True)
        rel = mid - a
        return np.linalg.norm(rel - np.sum(rel * u, axis=1, keepdims=True) * u, axis=1)
    return ctx.memo("drawn", build)


def parted(ctx) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: all columns parted (each has a row edge > 3x rest); the max distance of the parted rows' box-side
    ends to the edge line."""
    def build():
        V = verts(ctx)
        spc = float(fc(ctx)["spacing"])
        e = np.linalg.norm(np.diff(V, axis=2), axis=3)            # (T, cols, rows-1)
        sep = e > SEP_X * spc
        allc = sep.any(2).all(1)
        a, b = edge_line(ctx)
        u = (b - a) / np.linalg.norm(b - a, axis=1, keepdims=True)
        d = np.full(ctx.T, np.inf)
        for f in np.flatnonzero(allc):
            js = [int(np.flatnonzero(sep[f, i])[-1]) for i in range(V.shape[1])]
            P = np.array([V[f, i, j] for i, j in enumerate(js)])
            rel = P - a[f]
            d[f] = float(np.linalg.norm(rel - (rel @ u[f])[:, None] * u[f], axis=1).max())
        return allc, d
    return ctx.memo("parted", build)


def coverage(ctx) -> np.ndarray:
    """Per frame: the fraction of the bowl's opening (disc samples at the rim plane) with a film vertex above."""
    def build():
        V = verts(ctx).reshape(ctx.T, -1, 3)
        p, q = K.obj_pose(ctx, BOWL)
        spc = float(fc(ctx)["spacing"])
        g = np.linspace(-RIM_R, RIM_R, 9)
        disc = np.array([[x, y] for x in g for y in g if np.hypot(x, y) <= RIM_R - 0.003])
        out = np.zeros(ctx.T)
        for f in range(ctx.T):
            c = p[f, :2]
            zr = p[f, 2] + RIM_Z
            near = V[f, (V[f, :, 2] >= zr + COVER_DZ[0]) & (V[f, :, 2] <= zr + COVER_DZ[1])][:, :2]
            if not len(near):
                continue
            d = np.linalg.norm((disc + c)[:, None, :] - near[None], axis=2).min(1)
            out[f] = float((d <= 0.75 * spc).mean())
        return out
    return ctx.memo("cover", build)


def sealed(ctx) -> np.ndarray:
    """Per frame: the fraction of 24 rim sectors with a film-bowl contact near the rim."""
    def build():
        ct = ctx.ct
        p, _ = K.obj_pose(ctx, BOWL)
        idx = ct.records([FILM], [BOWL])
        hit = np.zeros((ctx.T, 24), bool)
        for r in idx:
            f = int(ct.frame[r])
            rel = ct.point_[r] - p[f]
            if abs(rel[2] - RIM_Z) <= SEAL_DZ and abs(np.hypot(rel[0], rel[1]) - RIM_R) <= SEAL_DR:
                k = int((np.arctan2(rel[1], rel[0]) % (2 * np.pi)) / (2 * np.pi) * 24) % 24
                hit[f, k] = True
        return hit.mean(1)
    return ctx.memo("sealed", build)


def box_in_drawer(ctx) -> np.ndarray:
    def build():
        mb = K.obj_const(ctx, DR)["mount"]["box_world"]
        c0, h = np.asarray(mb["centre"], float), np.asarray(mb["half"], float)
        ax = np.asarray(K.obj_const(ctx, DR)["joint"]["axis_world"], float)
        pb, _ = K.obj_pose(ctx, BOX)
        c = c0[None] + q_dr(ctx)[:, None] * ax[None]
        return np.all(np.abs(pb - c) <= h[None], axis=1)
    return ctx.memo("inbox", build)


def leader(ctx) -> str:
    def build():
        a = K.touching(ctx, K.hand("R").links, [FILM]).sum()
        b = K.touching(ctx, K.hand("L").links, [FILM]).sum()
        return "R" if a >= b else "L"
    return ctx.memo("leader", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = float(ctx.C["table"]["z_top"])
    pr, _ = K.link_pose(ctx, K.hand("R").palm)
    pl, _ = K.link_pose(ctx, K.hand("L").palm)
    return B.first_true((pr[:, 2] > z) | (pl[:, 2] > z))


def e3(ctx):
    pb, _ = K.obj_pose(ctx, BOX)
    up = pb[:, 2] >= pb[0, 2] + TAKE_M
    return K.ev(lambda c: up & K.touching(c, hands(c), [BOX]), after="E2", hold_s=HOLD_S)(ctx)


def e5(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    allc, d = parted(ctx)
    f = B.first_true(allc & touch_recent(ctx, hands(ctx), [FILM]), f4)
    return f if f is not None and d[f] <= TEAR_TOL else None


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    ok = (coverage(ctx) >= COVER_FRAC) & (sealed(ctx) >= SEAL_FRAC) & ~K.touching(ctx, hands(ctx), [FILM])
    f = B.first_held(ok, ctx.hz, REST_S, f5 + 1)
    if f is None:
        return None
    return f if bool(touch_recent(ctx, hands(ctx), [FILM], PRESS_S)[f]) else None


def e7(ctx):
    f6 = ctx.event("E6")
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    hand = K.touching(ctx, hands(ctx), [BOX])
    m = box_in_drawer(ctx) & ~hand & K.still(ctx, BOX)
    f = B.first_held(m, ctx.hz, REST_S, (f6 if f6 is not None else f3) + 1)
    if f is None:
        return None
    w = int(round(CARRY_S * ctx.hz))
    return f if bool(hand[max(0, f - w):f + 1].any()) else None


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the table top"),
    Event("E2", "Drawer open", K.ev(lambda c: (q_dr(c) >= OPEN_M) & touch_recent(c, movers(c), dr_ents(c)), after="E1"),
          "after E1: the drawer >= 18 cm out, a hand or forearm on it within 0.5 s"),
    Event("E3", "Box taken out", e3, "after E2: the box >= 5 cm over its rest height, a hand on it, 0.2 s"),
    Event("E4", "Film pulled out", K.ev(lambda c: (drawn_len(c) >= DRAWN_M) & touch_recent(c, hands(c), [FILM],
                                                                                         HOLD_S), after="E3"),
          "after E3: the free end >= 30 cm beyond the serrated edge, a hand on the film"),
    Event("E5", "Torn on the edge", e5, "after E4: every column parted, the box-side ends <= 3 cm from the serrated "
          "edge, a hand on the film"),
    Event("E6", "Bowl covered and sealed", e6, "after E5: >= 95 % of the opening covered, film-bowl contact in >= 90 % "
          "of 24 rim sectors, no hand on the film for 0.5 s; a hand on it in the 2 s before"),
    Event("E7", "Box back in the drawer", e7, "after E6 (else E3): the box at rest inside the drawer box, no hand 0.5 s; "
          "a hand on it in the second before"),
    Event("E8", "Drawer closed", K.ev(lambda c: (q_dr(c) <= CLOSED_M) & touch_recent(c, movers(c), dr_ents(c)),
                                      after="E7", hold_s=HOLD_S),
          "after E7: the drawer <= 1 cm out for 0.2 s, a hand or forearm on it in the 0.5 s before"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate(eid, what):
    return K.gate_event(eid, what)


def check_m5(ctx):
    f4 = ctx.event("E4")
    side = leader(ctx)
    m = K.touching(ctx, K.hand(side).links, [FILM])
    on = np.flatnonzero(m[:f4 + 1])
    a = int(on[0]) if on.size else f4
    v = K.ldlj(ctx, side, a, f4)
    if v is None:
        return ItemResult(0.0, {}, "No pull to judge.")
    return ItemResult(float(np.clip((v - LDLJ_ZERO) / (LDLJ_FULL - LDLJ_ZERO), 0, 1)), {"ldlj": v},
                      f"The pull's smoothness (LDLJ) {v:.1f} (full credit >= {LDLJ_FULL:g}, 0 at {LDLJ_ZERO:g}).")


def check_c1(ctx):
    f5 = ctx.event("E5")
    V = verts(ctx).reshape(ctx.T, -1, 3)
    p, _ = K.obj_pose(ctx, BOWL)
    d = np.abs(np.hypot(V[:, :, 0] - p[:, None, 0], V[:, :, 1] - p[:, None, 1]) - RIM_R) + \
        np.abs(V[:, :, 2] - (p[:, None, 2] + RIM_Z))
    near = d.min(1) <= 0.01
    f = B.first_true(near, f5)
    if f is None:
        return ItemResult(0.0, {}, "The sheet never reached the rim.")
    n = B.n_frames(LAY_WIN_S, ctx.hz)
    w = slice(max(0, f - n), f + n + 1)
    both = bool(K.touching(ctx, K.hand("R").links, [FILM])[w].any() and K.touching(ctx, K.hand("L").links,
                                                                                    [FILM])[w].any())
    return ItemResult(1.0 if both else 0.4, {"both_hands": both},
                      "Both hands held the sheet as it went over the bowl." if both else
                      "One hand laid the sheet over the bowl (stretching it needs both).")


def check_c2(ctx):
    f5, f6 = ctx.event("E5"), ctx.event("E6")
    p, _ = K.obj_pose(ctx, BOWL)
    ang = np.linspace(0, 2 * np.pi, 25)[:-1]
    rim = np.stack([RIM_R * np.cos(ang), RIM_R * np.sin(ang), np.full(24, RIM_Z)], 1)
    hit = np.zeros(24, bool)
    for l in tips(ctx):
        lp, _ = K.link_pose(ctx, l)
        for f in range(f5, f6 + 1):
            hit |= np.linalg.norm(rim + p[f] - lp[f], axis=1) <= PRESS_R
    v = float(hit.mean())
    return ItemResult(v, {"pressed_sectors": int(hit.sum())},
                      f"Fingertips pressed {int(hit.sum())} of 24 rim sectors before the seal held.")


def check_c3(ctx):
    f5 = ctx.event("E5")
    other = K.other(leader(ctx))
    n = B.n_frames(TOUCH_S, ctx.hz)
    v = float(K.touching(ctx, K.hand(other).links, [BOX])[max(0, f5 - n):f5 + 1].mean())
    return ItemResult(min(1.0, v / STEADY_FRAC), {"held_frac": v},
                      f"The {'right' if other == 'R' else 'left'} hand held the box on {v:.0%} of the half second "
                      f"before the tear (full credit >= {STEADY_FRAC:.0%}).")


def check_c5(ctx):
    """CHOICE PW-2 (hole 10): only the bowl's travel while NO hand is on it counts (drawn closer by hand is fine): the
    largest excursion from the start of any unheld stretch."""
    p, _ = K.obj_pose(ctx, BOWL)
    held = K.touching(ctx, hands(ctx), [BOWL])
    d, f = 0.0, 0
    while f < ctx.T:
        if held[f]:
            f += 1
            continue
        g = f
        while g < ctx.T and not held[g]:
            g += 1
        d = max(d, float(np.linalg.norm(p[f:g, :2] - p[f, :2], axis=1).max()))
        f = g
    return ItemResult(B.ramp(d, MOVE_FULL, MOVE_ZERO), {"bowl_pushed_m": d},
                      f"Unheld, the bowl was pushed at most {d * 100:.1f} cm (full credit <= {MOVE_FULL * 100:.0f} cm, "
                      f"0 at {MOVE_ZERO * 100:.0f} cm).")


def _allowed(ctx):
    a = dict(K.ALLOWED_SEATED)
    a["hands"] = [*dr_ents(ctx), BOX, BOWL, FILM, "table:top"]
    a["forearms"] = list(a.get("forearms", [])) + list(dr_ents(ctx))     # PW-1: a forearm may push the drawer
    for g in ("forearms", "R_arm", "L_arm", "torso", "legs"):          # hole 11: the limp film may touch any link
        a[g] = list(a.get(g, [])) + [FILM]
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"), ("E6", "<", "E7"),
         ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band("E1", "E8", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6,
         lambda c: K.check_plausibility(objects=(BOX, BOWL), reach=(leader(c), ("onset", "E2"), "E2"))(c),
         multiplier="progress"),
    Item("M5", "motion", "Leading hand", "The film is pulled out smoothly", 3, check_m5,
         gate=gate("E4", "film pulled out"), gate_label="E4"),
    Item("M6", "motion", "R hand", "The right hand returns to the lap", 3, K.check_home("R"),
         gate=gate("E8", "drawer closed"), gate_label="E8"),
    Item("M7", "motion", "L hand", "The left hand returns to the lap", 3, K.check_home("L"),
         gate=gate("E8", "drawer closed"), gate_label="E8"),
    # ---- Contact (30)
    Item("C1", "contact", "Both hands", "The sheet is stretched over the bowl with both hands", 6, check_c1,
         gate=gate("E6", "bowl covered"), gate_label="E6"),
    Item("C2", "contact", "Fingers", "The sheet is pressed to the rim all round", 7, check_c2,
         gate=gate("E6", "bowl covered"), gate_label="E6"),
    Item("C3", "contact", "Other hand", "The box is held while the film is torn", 6, check_c3,
         gate=gate("E5", "film torn"), gate_label="E5"),
    Item("C4", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C5", "contact", "Bowl", "The bowl stays put", 6, check_c5, gate=gate("E6", "bowl covered"), gate_label="E6"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Drawer", "The drawer is opened", 4,
         K.check_event("E2", "The drawer was opened at {t}.", "The drawer was never opened by a hand.")),
    Item("X2", "manipulation", "Box", "The wrap box is taken out", 4,
         K.check_event("E3", "The box was taken out at {t}.", "The box was not taken out.")),
    Item("X3", "manipulation", "Film", "Enough film is pulled out to cover the bowl", 5,
         K.check_event("E4", "30 cm of film were out at {t}.", "Less than 30 cm of film was pulled out.")),
    Item("X4", "manipulation", "Film", "The film is torn on the serrated edge", 8,
         K.check_event("E5", "The film was torn on the edge at {t}.", "The film was not torn on the serrated edge.")),
    Item("X5", "manipulation", "Bowl", "The bowl is fully covered and sealed at the rim (success criterion 1)", 14,
         K.check_event("E6", "The bowl was covered and sealed at {t}.", "The bowl was not covered and sealed.")),
    Item("X6", "manipulation", "Box", "The box is back in the drawer (success criterion 2)", 5,
         K.check_event("E7", "The box was back in the drawer at {t}.", "The box was not put back in the drawer.")),
    Item("X7", "manipulation", "Drawer", "The drawer is closed (success criterion 3)", 5,
         K.check_event("E8", "The drawer was closed at {t}.", "The drawer was not closed after the box went back.")),
]


def build_rubric() -> Rubric:
    return Rubric(task="plastic_wrap", title="Cover a bowl of leftovers with plastic wrap", items=list(ITEMS),
                  events=list(EVENTS))
