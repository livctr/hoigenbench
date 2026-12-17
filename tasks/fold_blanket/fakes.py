"""fold_blanket fake logs (docs/AUTHORING.md section 9; pending_physics). Built with hoigenbench.taskkit.fakes on the
task's REAL 3.14 rest frame (source/rest_log, written by `hgb taskcheck fold_blanket --write-rest`: the standing body
and the couch) with the PLANNED throw grafted on (F.graft): its constants as the a4_cloth builder would write them and
its rest vertices from the builder's pure functions (a4_flex.cloth_params / cloth_points / cloth_regions) plus the
planned "folds" start (folded_start below: the isometric fold recipe of task.yaml's pending params), so the rubric's
vertex indices match the planned builder exactly. Later states are scripted vertex arrays (extra/blanket_verts):
geometry, not physics. success_log() is the scripted ideal (shake out by the short edge, halve twice lengthwise in the
air, drape over the near arm); its switches make EXPLOITS (tests/test_rubric_fold_blanket.py, taskcheck).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.sim.objects import a4_flex as AF
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
BL = "blanket"
LAYER = 0.0035                # the fold lift (two 1.5 mm vertex radii + 0.5 mm): one layer of fleece in the fakes


def _spec() -> dict:
    return yaml.safe_load((HERE / "task.yaml").read_text())


def item() -> dict:
    return next(o for o in _spec()["scene"]["pending_objects"] if o["name"] == BL)


def params() -> dict:
    return AF.cloth_params({k: v for k, v in item()["params"].items() if k not in ("folds", "fold_lift", "shape")} |
                           {"shape": "flat"})


def fold(V, p, d, angle_deg, lift=LAYER):
    """Isometric fold (the planned a4_cloth "folds" shape): the vertices left of the line through p along d (left =
    z x d) rotate about the line by angle_deg, rising first; the axis sits lift/2 above the highest vertex near the line,
    so a 180 deg fold lands one layer higher. Exact for creases on grid lines (edge strain from the layer offset only:
    <= 1.4 % for this recipe)."""
    V = np.array(V, float)
    d = np.array([d[0], d[1], 0.0])
    d /= np.linalg.norm(d)
    n = np.cross([0, 0, 1.0], d)
    o = np.array([p[0], p[1], 0.0])
    s = (V - o) @ n
    mv = s > 1e-9
    near = np.abs(s) < 0.04
    o[2] = (V[near, 2].max() if near.any() else V[:, 2].max()) + lift / 2
    r = V[mv] - o
    a = math.radians(angle_deg)
    V[mv] = o + r * math.cos(a) + np.cross(d, r) * math.sin(a) + np.outer(r @ d, d) * (1 - math.cos(a))
    return V


def folded_start() -> np.ndarray:
    it = item()
    p = params()
    V = AF.cloth_points(p)
    for f in it["params"]["folds"]:
        V = fold(V, f["p"], f["d"], f["angle_deg"], float(it["params"].get("fold_lift", LAYER)))
    V[:, 2] -= V[:, 2].min()
    return V


def world(V_local: np.ndarray) -> np.ndarray:
    it = item()
    return np.asarray(it["pos"], float) + AF._rot(AF._yawq(it.get("yaw_deg", 0.0)), V_local)


def const() -> dict:
    p = params()
    pts = folded_start()
    return {"entity": BL, "kind": item()["params"].get("kind", "cloth"), "flex": BL, "shape": "folds",
            "size": p["size"], "count": p["count"], "mass": float(p["mass"]), "regions": AF.cloth_regions(p),
            "rest_points": pts.tolist(), "edge_length": [p["size"][0] / (p["count"][0] - 1),
                                                         p["size"][1] / (p["count"][1] - 1)],
            "vertex_order": "k = ix * ny + iy (x across, y along)", "parts": [],
            "aabb": [pts.min(0).tolist(), pts.max(0).tolist()], "planned_builder": "a4_cloth + shape folds (MuJoCo >= 4.0.1)"}


def rest():
    return F.graft(F.rest_log(HERE / "source" / "rest_log"), objects={BL: {"pos": item()["pos"], "const": const()}},
                   extra={f"{BL}_verts": world(folded_start())})


def null_log(duration_s: float | None = None):
    return F.null_log(rest(), float(duration_s or _spec()["episode"]["duration_s"]))


# ---- scripted shapes (world) -----------------------------------------------------------------------------------------
NX, NY = 21, 25
SP = 0.0635                   # the grid spacing (1.27 / 20 = 1.524 / 24)
IX, IY = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
IX, IY = IX.ravel(), IY.ravel()
V5 = np.minimum(IX, NX - 1 - IX)                     # first halving across x
A5 = np.minimum(V5, (NX - 1) // 2 - V5)              # second halving the same way
LAY = 2 * (IX >= (NX - 1) // 2) + (V5 > (NX - 1) // 4)


def _floor(x, y, z, push=+1.0):
    """Vertices below the floor lie on it, pushed away along y by how far they went under (a hem lying on the floor)."""
    under = z < 0.0015
    y = np.where(under, y + push * (0.0015 - z), y)
    return np.stack([x, y, np.maximum(z, 0.0015)], -1)


def spread(zt=1.48, xl=-0.635, y0=0.25):
    """Held by the two corners of a short edge (iy = 0) at height zt, 1.27 m apart, hanging down along iy."""
    return _floor(xl + IX * SP, np.full(len(IX), y0), zt - IY * SP)


def gathered(zt=1.48, x0=0.0, y0=0.25):
    """Held by the two corners together (never spread out): a hanging bunch."""
    return _floor(x0 + (IX - 10) * SP * 0.15, y0 + 0.02 * np.sin(IX), zt - IY * SP * 0.9)


def spread_sagging(zt=1.385, span=1.0, y0=0.25):
    """Held by the two corners of a short edge at shoulder height, `span` apart, the 1.27 m top edge
    sagging as a parabola of that arc length (the upper bound on the sag); each column hangs straight down from it."""
    xs = np.linspace(-span / 2, span / 2, 2001)
    lo, hi = 0.0, 1.0
    for _ in range(60):                                   # sag depth d whose parabola has arc length 1.27 m
        d = 0.5 * (lo + hi)
        L = np.trapezoid(np.sqrt(1 + (8 * d * xs / span ** 2) ** 2), xs)
        lo, hi = (d, hi) if L < (NX - 1) * SP else (lo, d)
    x = -span / 2 + IX * (span / (NX - 1))
    return _floor(x, np.full(len(IX), y0), zt - d * (1 - (2 * x / span) ** 2) - IY * SP)


def halved_crosswise(zt=1.48, xl=-0.635, y0=0.25):
    """Spread-rule probe: never opened: folded in half across its length (row j on row 24 - j) and held by the two
    corners of the doubled short edge, 1.27 m apart: two layers 0.76 m deep, so at most half its area shows."""
    return _floor(xl + IX * SP, y0 + LAYER * (IY > (NY - 1) // 2), zt - np.minimum(IY, NY - 1 - IY) * SP)


def half(zt=1.48, xr=0.635, y0=0.25):
    """Halved across x toward +x (the left corner brought to the right one): x = xr - v * SP, two layers."""
    return _floor(xr - V5 * SP, y0 + LAYER * (IX < (NX - 1) // 2), zt - IY * SP)


def quarter(zt=1.48, xr=0.635, y0=0.25, shift=0.0):
    """Halved twice across x: a strip 0.32 m wide, four layers; `shift` moves layers 1 and 3 along its length."""
    dz = shift * (LAY % 2)
    return _floor(xr - A5 * SP, y0 + LAYER * LAY, zt - IY * SP - dz)


def draped(width_idx, lay, s, x0=0.30, yc=-0.15, half_w=0.10, top=0.61, seat=0.41):
    """Laid across the near arm: width coordinate along the arm's depth (x), length coordinate s across it (y): on the
    top for |s| <= half_w, hanging down the outer side (-y) and down the inner side onto the seat (+y)."""
    x = x0 + width_idx * SP
    y = np.empty_like(s)
    z = np.empty_like(s)
    on = np.abs(s) <= half_w
    y[on], z[on] = yc + s[on], top + 0.0015 + LAYER * lay[on]
    o = s < -half_w
    y[o], z[o] = yc - half_w - 0.0015 - LAYER * lay[o], top - (-s[o] - half_w)
    i = s > half_w
    y[i], z[i] = yc + half_w + 0.0015 + LAYER * lay[i], top - (s[i] - half_w)
    lie = i & (z < seat + 0.0015)
    y[lie] = yc + half_w + (s[lie] - half_w - (top - seat)) + 0.0015
    z[lie] = seat + 0.0015 + LAYER * lay[lie]
    return _floor(x, y, z, push=-1.0)


def draped_quarter(center_iy=10, shift=0.0, fan=0.0):
    s = (IY - center_iy) * SP - shift * (LAY % 2)
    V = draped((NX - 1) // 4 - A5, LAY, s)           # the strip's corner edge (A5 = 0) at the far end, as it hung
    V[:, 0] += fan * LAY                              # layers sliding apart along the arm
    return V


def draped_half(center_iy=10):
    return draped((NX - 1) // 2 - V5, (IX < (NX - 1) // 2).astype(int), (IY - center_iy) * SP)


def draped_flat(center_iy=12):
    """The whole throw laid over the arm unfolded (one layer), its width along the arm's depth from x 0.30."""
    V = draped(IX.astype(float) * 0.0, np.zeros(len(IX), int), (IY - center_iy) * SP)
    V[:, 0] = 0.30 + IX * SP * 0.68                  # 1.27 m squeezed along the 0.90 m arm (not isometric: a fake)
    return V


def k(i, j):
    return i * NY + j


# ---- the scripted ideal and its variants -----------------------------------------------------------------------------
def success_log(*, slow: float = 1.0, duration_s: float = 18.0, not_shaken: bool = False, teleport: bool = False,
                folded_once: bool = False, unfolded_on_arm: bool = False, on_seat: bool = False, on_floor: bool = False,
                one_side: bool = False, hand_stays: bool = False, slide_apart: bool = False, sloppy: bool = False,
                dragged: bool = False, one_hand: bool = False, thrown: bool = False, no_shake: bool = False,
                return_home: bool = True, low_hold: bool = False, held_halved: bool = False,
                brush_body: bool = False):
    """The ideal: the right hand pinches the corner (20, 0) and the left the corner (0, 0) where they lie on the heap,
    lift the throw and hold it spread by that short edge at 1.48 m, shake it (up 15 cm and back), bring the left corner
    to the right one (halved), the left hand takes the fold's top end and brings it to the corners too (halved again: a
    strip 0.32 x 1.52 m), the right hand takes the strip at its middle and lays it across the couch's near arm, lets go;
    both hands go home. Switches: see EXPLOITS; low_hold (spread at shoulder height, corners 1.0 m apart, the
    edge sagging, a quarter of it on the floor) and brush_body (the hanging throw brushes the chest and both
    forearms while it is folded) are normal manners that must keep their items; held_halved is a fake."""
    k_ = float(slow)
    rl = rest()
    fl = F.FakeLog(rl, max(duration_s, 16.0 * k_ + 2.0))
    T, t = fl.T, fl.t
    V0 = world(folded_start())
    ts = {key: v * k_ for key, v in dict(r0=0.4, rclose=1.6, l0=0.6, lclose=1.8, lift0=2.0, lift1=3.6, sh0=3.8,
                                          sh1=4.1, sh2=4.4, f10=4.8, f11=6.2, lmove=7.0, f20=7.2, f21=8.6, rmid=9.6,
                                          d0=9.8, d1=12.8, rel=13.0, home0=13.2, home1=14.7).items()}
    if thrown:
        ts["d0"] = ts["d1"] - 0.3 * k_
    bl = np.repeat(V0[None], T, 0).copy()

    def morph(Va, Vb, ta, tb):
        fr = fl.fr(ta, tb)
        u = F.minjerk((t[fr] - ta) / max(tb - ta, 1e-9))[:, None, None]
        bl[fr] = (1 - u) * Va[None] + u * Vb[None]
        bl[fl.fr(tb)] = Vb

    S0 = gathered() if not_shaken else spread()
    if low_hold:
        S0 = spread_sagging()
    elif held_halved:
        S0 = halved_crosswise()
    S_half = half(zt=1.10) if dragged else half()
    S_q = quarter(shift=0.05 if sloppy else 0.0)
    if folded_once:
        S_q = half()
    if teleport:
        morph(V0, draped_quarter(), ts["lift0"], ts["d1"])
        fl.set_extra(f"{BL}_verts", bl)
        return fl.build()
    morph(V0, S0, ts["lift0"], ts["lift1"])
    if not no_shake and not not_shaken:
        morph(S0, S0 + [0, 0, 0.15], ts["sh0"], ts["sh1"])
        morph(S0 + [0, 0, 0.15], S0, ts["sh1"], ts["sh2"])
    morph(S0, S_half, ts["f10"], ts["f11"])
    morph(S_half, S_q, ts["f20"], ts["f21"])
    if unfolded_on_arm:
        V_end = draped_flat()
        morph(S0, V_end, ts["f10"], ts["d1"])
    elif on_seat:
        q = quarter()
        V_end = np.stack([0.40 + (q[:, 0] - q[:, 0].min()), 0.10 + IY * SP * 0.55, 0.4115 + LAYER * LAY], -1)
    elif on_floor:
        V_end = np.stack([0.10 + A5 * SP, 0.30 + IY * SP * 0.5, 0.0015 + LAYER * LAY], -1)
    elif one_side:
        V_end = draped_quarter(center_iy=21)
    elif folded_once:
        V_end = draped_half()
    else:
        V_end = draped_quarter(shift=0.05 if sloppy else 0.0, fan=0.06 if slide_apart else 0.0)
    if not unfolded_on_arm:
        morph(S_q, V_end, ts["d0"], ts["d1"])
    # ---- hands: pinches on vertex tracks
    H = {"R": SOMA.hand("R"), "L": SOMA.hand("L")}
    off = {"R": np.array([0.0, -0.06, 0.03]), "L": np.array([0.0, -0.06, 0.03])}

    def hold(side, vk, ta, tb, gather=False):
        """The hand rides on vertex vk over [ta, tb): a pinch (thumb behind, index in front) or a handful."""
        fr = fl.fr(ta, tb)
        if not len(fr):
            return
        P = bl[fr, vk]
        fl.set_hand(side, P + off[side], fl.hand_pose(side, ta)[1], fr, scripted=True)
        if fr[-1] + 1 < T:
            fl.set_hand(side, P[-1] + off[side], fl.hand_pose(side, ta)[1], np.arange(fr[-1] + 1, T))
        h = H[side]
        fl.contact(h.distal("thumb"), BL, fr, P - [0, 0.003, 0], [0, 1.0, 0], 2.5)
        fl.contact(h.distal("index"), BL, fr, P + [0, 0.003, 0], [0, -1.0, 0], 2.5)
        if gather:
            fl.contact(h.distal("middle"), BL, fr, P + [0.01, 0.003, 0], [0, -1.0, 0], 2.0)

    def reach(side, vk, ta, tb):
        fl.hand_track(side, [(ta, None, None), (tb, bl[fl.f(tb), vk] + off[side], None)])

    cR, cL = k(NX - 1, 0), k(0, 0)
    reach("R", cR, ts["r0"], ts["rclose"])
    reach("L", cL, ts["l0"], ts["lclose"])
    t_r_end = ts["rel"] if unfolded_on_arm else ts["f21"] + 0.2 * k_
    hold("R", cR, ts["rclose"], t_r_end)
    l_end = ts["f11"] if not one_hand else ts["sh2"] + 0.2 * k_
    hold("L", cL, ts["lclose"], l_end)
    if not one_hand and not unfolded_on_arm:
        crease = k((NX - 1) // 2, 0)
        reach("L", crease, l_end, ts["lmove"])
        hold("L", crease, ts["lmove"], ts["rmid"])
    mid = k(NX - 1 - 2, 10)                                              # a = 2, iy = 10: the strip's middle
    if not unfolded_on_arm:
        reach("R", mid, t_r_end, ts["rmid"])
        hold("R", mid, ts["rmid"], fl.t[-1] + 1 if hand_stays else ts["rel"], gather=True)
    if brush_body:                                       # the hanging throw against the chest and forearms
        frb = fl.fr(ts["f10"], ts["f21"])
        for lk, dx in ((SOMA.torso[-1], 0.0), (H["R"].forearm, 0.25), (H["L"].forearm, -0.25)):
            fl.contact(lk, BL, frb, np.tile([dx, 0.05, 1.15], (len(frb), 1)), [0, -1.0, 0], 1.0)
    if return_home:
        fl.home("L", max(ts["rmid"], l_end) + 0.2 * k_, max(ts["rmid"], l_end) + 1.7 * k_)
        if not hand_stays:
            fl.home("R", ts["home0"], ts["home1"])
    fl.set_extra(f"{BL}_verts", bl)
    return fl.build()


EXPLOITS = {
    # fakes: each imitates an event without its action; the event must not fire and its item must be lost
    "never_shaken_out": {"kw": {"not_shaken": True}, "why": "the corners are held together: the throw is folded from a "
                         "hanging bunch, never spread", "no_events": ["E3"], "events": ["E4"], "zero": ["X1", "C1", "M8"]},
    "held_up_still_halved": {"kw": {"held_halved": True}, "why": "spread-rule probe: held up 1.27 m apart by two "
                             "corners but never opened (folded in half across its length: <= 50 % of its area shows)",
                             "no_events": ["E3"], "events": ["E4"], "zero": ["X1", "C1", "M8"]},
    "throw_moves_by_itself": {"kw": {"teleport": True}, "why": "the vertices go folded over the arm with no hand",
                              "no_events": ["E1", "E2", "E3", "E5"], "zero": ["X1", "X4"], "max_total": 15.0},
    "folded_in_half_once": {"kw": {"folded_once": True}, "why": "halved once and draped", "no_events": ["E4"],
                            "events": ["E5"], "zero": ["X2", "X3", "X5", "X6"]},
    "draped_unfolded": {"kw": {"unfolded_on_arm": True}, "why": "spread, then laid over the arm without folding",
                        "no_events": ["E4"], "events": ["E5"], "zero": ["X2", "X5"]},
    "left_on_the_seat": {"kw": {"on_seat": True}, "why": "folded but laid on the seat, not over the arm",
                         "no_events": ["E5"], "zero": ["X4", "M7"]},
    "dropped_on_floor": {"kw": {"on_floor": True}, "why": "folded and dropped on the floor", "no_events": ["E5"],
                         "zero": ["X4"]},
    "all_on_one_side": {"kw": {"one_side": True}, "why": "laid over the arm with almost all of it outside",
                        "no_events": ["E5"], "zero": ["X4"]},
    "hand_stays_on_throw": {"kw": {"hand_stays": True}, "why": "the right hand keeps holding the draped throw (X5 too: "
                            "hands-off rule)", "no_events": ["E5", "E6"], "zero": ["X4", "X5", "M7"]},
    # targeted manner failures: exactly their own item is lost
    "layers_slide_apart": {"kw": {"slide_apart": True}, "why": "draped, but the four layers fanned out 6 cm each",
                           "lost_only": ["X5"]},
    "sloppy_fold": {"kw": {"sloppy": True}, "why": "two layers 5 cm short of the others: corners do not meet",
                    "lost_only": ["X6"]},
    "dragged_on_floor": {"kw": {"dragged": True}, "why": "halved with it hanging 0.4 m on the floor", "lost_only": ["C3"]},
    "one_hand_folding": {"kw": {"one_hand": True}, "why": "the left hand lets go after the shake-out",
                         "lost_only": ["C4"]},
    "thrown_over_arm": {"kw": {"thrown": True}, "why": "flung over the arm in 0.3 s (the throwing hand also breaks the "
                        "2 m/s wrist speed cap of M4)", "lost_only": ["C5", "M4"]},
    "no_shake": {"kw": {"no_shake": True}, "why": "spread by two corners but not shaken", "lost_only": ["M8"]},
    "slow": {"kw": {"slow": 3.0, "duration_s": 52.0}, "why": "the same performance 3x slower (the release after the "
             "drape is slower too)", "lost_only": ["M3", "C6"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go", "no_events": ["E6"],
                  "zero": ["M7", "M3"]},
}
