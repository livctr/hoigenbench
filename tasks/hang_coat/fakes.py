"""hang_coat fake logs (docs/AUTHORING.md section 9). Built with hoigenbench.taskkit.fakes on the task's REAL rest frame
(source/rest_log, written by `hgb taskcheck hang_coat --write-rest` on MuJoCo 4.0.1: the standing body, the console
table with the real coat (c7b_cloth: a4_cloth's grid and loop plus a graded refine zone) settled flat on it with its
collar band hanging over the near end, the wall with its hook rail; v2: v1 had a chair). The
coat's constants and its rest vertices (extra/coat_verts) are the real null run's; the rubric's vertex indices come
from the builder's own constants (a4_flex.cloth_regions: grid and loop vertices only). The coat's later states are
scripted vertex arrays from the real rest shape (geometry, not physics): the scripted shapes give the a4 grid and loop
(a4_flex.cloth_params / loop_points) and are completed with the refine zone's extra vertices by c7b_cloth's bilinear
weights (`full`: V_extra = W @ V_grid). The coat's resting contact with the table is written as a coat-table record
while it lies on the table. success_log() is the scripted ideal; its keyword switches make EXPLOITS
(tests/test_rubric_hang_coat.py, taskcheck).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.sim.objects import a4_flex as AF
from hoigenbench.sim.objects import c7b_cloth as C7
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
COAT = "coat"
TABLE = "table"
HOOKS = "coat_hooks"
KP_IX = 1          # v3: the fake pinch's grid column (v2: 3). The 13-vertex, 5 cm loop's arch comes within 2 cm of
                   # column 3 in the gathered carry shape, which fired E3 in loop_never_touched


def _spec() -> dict:
    return yaml.safe_load((HERE / "task.yaml").read_text())


def coat_item() -> dict:
    return next(o for o in _spec()["scene"]["objects"] if o["name"] == COAT)


def coat_params() -> dict:
    """The coat's a4_cloth params (c7b_cloth's refine / damping keys split off)."""
    return C7.split_params(coat_item()["params"])[0]


_W_CACHE: dict = {}


def interp_w() -> np.ndarray:
    """(n_extra, nx * ny) c7b_cloth bilinear weights of the refine zone's extra vertices on the a4 grid."""
    key = repr(coat_item()["params"])
    if key not in _W_CACHE:
        _W_CACHE[key] = C7.interp_matrix(coat_item()["params"])
    return _W_CACHE[key]


def full(V: np.ndarray) -> np.ndarray:
    """A scripted a4 shape (grid + loop: nx * ny + 2n vertices) completed with the refine vertices (geometry only)."""
    p = coat_params()
    ng = int(p["count"][0]) * int(p["count"][1])
    return np.vstack([V, interp_w() @ V[:ng]])


def coat_local(p: dict) -> np.ndarray:
    """The builder's rest points (object frame): grid, loop, refine vertices (c7b_cloth's order)."""
    ap, ex = C7.split_params(coat_item()["params"])
    return C7.rest_points(ap, C7.mesh(ap, ex))


def coat_world(p: dict) -> np.ndarray:
    it = coat_item()
    return np.asarray(it["pos"], float) + AF._rot(AF._yawq(it.get("yaw_deg", 0.0)), coat_local(p))


def coat_const(p: dict) -> dict:
    pts = coat_local(p)
    return {"entity": COAT, "kind": coat_item()["params"].get("kind", "cloth"), "flex": COAT, "shape": p["shape"],
            "size": p["size"], "count": p["count"], "mass": float(p["mass"]), "regions": AF.cloth_regions(p),
            "rest_points": pts.tolist(), "edge_length": [p["size"][0] / (p["count"][0] - 1),
                                                         p["size"][1] / (p["count"][1] - 1)],
            "vertex_order": "k = ix * ny + iy (x across, y along); loop vertices after the grid", "parts": [],
            "aabb": [pts.min(0).tolist(), pts.max(0).tolist()], "builder": "c7b_cloth (MuJoCo >= 4.0.1)"}


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def coat_rest() -> np.ndarray:
    """The coat's vertices in the real rest log's last frame (settled on the table, the collar band over its end)."""
    return np.asarray(rest().arrays[f"extra/{COAT}_verts"][-1], float)


def null_log(duration_s: float | None = None):
    rl = rest()
    fl = F.FakeLog(rl, float(duration_s or _spec()["episode"]["duration_s"]))
    _table_contact(fl, 0.0, fl.t[-1] + 1)
    return fl.build()


def table_top_z() -> float:
    tb = next(o for o in _spec()["scene"]["objects"] if o["name"] == TABLE)
    return float(tb["pos"][2]) + float(tb["params"]["regions"]["top"]["box"][0][2])


def _table_contact(fl, t0, t1):
    """The coat lying on the table (a coat-table record on the top under the coat's flat part, carrying its weight)."""
    V0, zt = coat_rest(), table_top_z()
    on = V0[V0[:, 2] > zt - 0.002]
    fl.contact(COAT, TABLE, fl.fr(t0, t1), [float(on[:, 0].mean()), float(on[:, 1].mean()), zt], [0, 0, 1.0],
               float(coat_params()["mass"]) * 9.81)


# ---- shapes ----------------------------------------------------------------------------------------------------------
def hanging(p, xc: float, yc: float, zc: float, gather: float = 0.85, loop_up: bool = True, bunch: float = 1.0):
    """The coat hanging as a vertical panel in the plane y = yc: the collar row (iy = ny - 1) at height zc centred at xc,
    the panel below it; the loop an arch in the same plane over the collar's middle (loop_up) or dangling below the
    collar edge. bunch < 1 squashes the panel's height (a coat bunched on the hook)."""
    (W, L), (nx, ny) = p["size"], p["count"]
    dx, dy = W / (nx - 1), L / (ny - 1)
    sx = -1.0 if abs(float(coat_item().get("yaw_deg", 0.0))) == 180.0 else 1.0   # v3: the coat starts yawed 180, so
    g = [[xc + sx * (ix - (nx - 1) / 2) * dx * gather, yc, zc - (ny - 1 - iy) * dy * bunch] for ix in range(nx)  # the panel is
         for iy in range(ny)]                                                    # mirrored too (else the morph from the rest
                                                                                 # shape swept the loop through the pinch: E3)
    lp = p["loop"]
    n, h = int(lp.get("n", 5)), float(lp.get("height", 0.03))
    half = dx * gather
    ang = np.linspace(0, np.pi, n + 2)[1:-1]
    sgn = 1.0 if loop_up else -1.0
    loop = [[xc - sx * half * np.cos(a), yc, zc + sgn * h * np.sin(a)] for a in ang]
    w = float(lp.get("width", 0.012))                   # the tape's outer arch (a4_flex.loop_points: an open strip)
    outer = [[xc - sx * (half + 0.5 * w) * np.cos(a), yc, zc + sgn * (h + w) * np.sin(a)] for a in ang]
    return full(np.array(g + loop + outer))


# ---- the scripted ideal and its variants -----------------------------------------------------------------------------
def success_log(*, slow: float = 1.0, duration_s: float = 14.0, by_collar: bool = False, teleport: bool = False,
                by_hem: bool = False, limp_on_body: bool = False, loop_untouched: bool = False, dropped: bool = False, hand_stays: bool = False,
                touches_table_end: bool = False, bunched: bool = False, dragged: bool = False, return_home: bool = True,
                late_release: float = 0.0, hook: str = "hook_m", pushed_off: bool = False, settle: float = 0.0,
                sup_n: float = 0.0, hook_n: float | None = None, lie_rows: int = 0, graze: int = 0,
                near_hook: bool = False):
    """The ideal: the right hand pinches the collar band where it hangs over the table's end, lifts the coat, the left
    hand pinches the loop, both carry the coat to the middle hook and put the loop over the shank, let go, and the
    hands return to the sides. Switches: see EXPLOITS."""
    k_ = float(slow)
    rl = rest()
    fl = F.FakeLog(rl, max(duration_s, (9.0 + late_release) * k_ + 2.0))
    T, t = fl.T, fl.t
    p = coat_params()
    (nx, ny) = p["count"]
    V0 = coat_rest()
    ts = {k: v * k_ for k, v in dict(r0=0.4, close=1.4, lift=2.4, l0=2.4, lclose=3.2, pre=4.4, on=5.2, rel=5.6,
                                      home0=5.8, home1=7.2).items()}
    if late_release:
        for k in ("rel", "home0", "home1"):
            ts[k] += late_release * k_
    if COAT in fl.support:                    # v4: the rest log's coat <-> table records end at the lift (the
        fl.support[COAT][fl.fr(0.5 * (ts["close"] + ts["lift"]))] = ""   # force reading E4 / E5 / X5 reads them)
    hk = next(h for h in fl.C["objects"]["coat_hooks"]["hooks"] if h["name"] == hook)
    hx, hz = float(hk["base"][0]), float(hk["base"][2])
    zc_on = hz + float(hk["radius"]) + 0.0015 - float(p["loop"]["height"])
    y_on = 0.5 * (float(hk["base"][1]) + float(hk["tip"][1]))
    V_held = hanging(p, 0.30, 0.0, 1.30)
    V_pre = hanging(p, hx, float(hk["tip"][1]) - 0.04, zc_on + 0.03)
    V_on = hanging(p, hx, y_on, zc_on, bunch=0.35 if bunched else 1.0)
    if by_collar:                                         # the collar edge laid over the shank, the loop dangling
        V_on = hanging(p, hx, y_on, hz + float(hk["radius"]) + 0.0015, loop_up=False)
    if dropped:                                           # let go in front of the hook: the coat lies on the floor
        Vf = hanging(p, hx, 0.05, 0.0)
        V_on = np.c_[Vf[:, 0], 0.05 + (Vf[:, 2].max() - Vf[:, 2]) * 0.6, np.full(len(Vf), 0.0015)]
    coat = np.repeat(V0[None], T, 0).copy()

    def morph(Va, Vb, ta, tb):
        fr = fl.fr(ta, tb)
        u = F.minjerk((t[fr] - ta) / max(tb - ta, 1e-9))[:, None, None]
        coat[fr] = (1 - u) * Va[None] + u * Vb[None]
        coat[fl.fr(tb)] = Vb

    k_pinch = (KP_IX * ny + ny - 2) if not by_hem else (KP_IX * ny + 2)  # collar band (iy 15) or the body (iy 2)
    k_loop = nx * ny + int(p["loop"]["n"]) // 2                          # the loop's apex
    H_R, H_L = SOMA.hand("R"), SOMA.hand("L")
    if pushed_off:                                        # the palm shoves the coat off the table onto the floor
        Vf = hanging(p, 0.75, -0.40, 0.0)                 # it lands crumpled on the floor beside the table's -y side
        V_fl = np.c_[Vf[:, 0], -0.42 - (Vf[:, 2].max() - Vf[:, 2]) * 0.5, np.full(len(Vf), 0.0015)]
        fl.hand_track("R", [(ts["r0"], None, None), (ts["close"], V0[3 * ny + ny - 2] + [-0.05, -0.06, 0.0], None)])
        fl.contact(H_R.palm, COAT, fl.fr(ts["close"], ts["lift"]), V0[3 * ny + ny - 2], [0, 1.0, 0], 4.0)
        morph(V0, V_fl, ts["close"] + 0.2 * k_, ts["lift"] + 0.6 * k_)
        fl.home("R", ts["lift"] + 0.2 * k_, ts["lift"] + 1.6 * k_)
        fl.set_extra(f"{COAT}_verts", coat)
        return fl.build()
    if teleport:
        morph(V0, V_on, ts["lift"], ts["on"])
        fl.set_extra(f"{COAT}_verts", coat)
        _table_contact(fl, 0.0, ts["lift"] + 0.3)
        return fl.build()
    morph(V0, V_held, ts["close"], ts["lift"])
    morph(V_held, V_pre, ts["lclose"], ts["pre"])
    if dragged:                                           # the hem drags on the floor during the carry
        V_drag = V_held.copy()
        V_drag[:, 2] = np.maximum(V_drag[:, 2] - 0.55, 0.004)          # held 55 cm lower: the lower part lies on the floor
        morph(V_held, V_drag, ts["lift"] + 0.05 * k_, ts["lift"] + 0.75 * k_)
        morph(V_drag, V_pre, ts["lclose"], ts["pre"])
    morph(V_pre, V_on, ts["pre"], ts["on"])
    if settle > 0:                       # M3 end rule: the coat's body swings for `settle` s after the release (loop fixed)
        fr = fl.fr(ts["rel"], ts["rel"] + settle)
        low = V_on[:, 2] < zc_on - 0.05
        tt = t[fr] - ts["rel"]
        dx = 0.03 * np.sin(2 * np.pi * 0.8 * tt)          # peak ~15 cm/s > the 5 cm/s settle test, then still
        coat[np.ix_(fr, np.flatnonzero(low))] += np.stack([dx, 0 * dx, 0 * dx], -1)[:, None, :]
    _table_contact(fl, 0.0, 0.5 * (ts["close"] + ts["lift"]))
    mg = float(p["mass"]) * 9.81                         # v4 records from the approach (ts pre) on
    tb = next(o for o in _spec()["scene"]["objects"] if o["name"] == TABLE)
    bx = tb["params"]["regions"]["top"]["box"]
    tx0, tx1 = float(tb["pos"][0]) + float(bx[0][0]), float(tb["pos"][0]) + float(bx[1][0])
    ty = float(tb["pos"][1]) + 0.5 * (float(bx[0][1]) + float(bx[1][1]))
    if near_hook:                                         # the loop stops in front of the tip, the coat lies on the top
        coat[fl.fr(ts["pre"])] = V_pre
        lie_rows = max(lie_rows, 6)
    if lie_rows or graze:                                 # hem rows / vertices on the partition's top (v4 fakes)
        nyy = p["count"][1]
        for ix in range(p["count"][0]):
            for iy in range(lie_rows if lie_rows else 1):
                if not lie_rows and ix >= graze:
                    continue
                x = tx0 + (tx1 - tx0) * (ix + 0.5) / p["count"][0]
                coat[fl.fr(ts["pre"]), ix * nyy + iy] = [x, ty + 0.01 * (iy - 0.5 * lie_rows), table_top_z() + 0.0015]
    if not dropped:                                       # the hook carries the hung coat, the partition sup_n
        hb, ht = np.asarray(hk["base"], float), np.asarray(hk["tip"], float)
        fl.contact(COAT, HOOKS, fl.fr(ts["pre"]), list(0.5 * (hb + ht)), [0, 0, 1.0],
                   (0.1 * mg if near_hook else mg) if hook_n is None else hook_n)
    if touches_table_end and not sup_n:
        sup_n = mg                                        # the hem left on the top carries ~ the coat's weight
    if sup_n:
        fl.contact(COAT, TABLE, fl.fr(ts["pre"]), [0.5 * (tx0 + tx1), ty, table_top_z()], [0, 0, 1.0], sup_n)
    if touches_table_end:                                 # the hem's corner left lying on the table's near end
        nyy = p["count"][1]                               # v3: on the support's top region, wherever it is
        for ix in (p["count"][0] - 2, p["count"][0] - 1):
            coat[fl.fr(ts["on"]), ix * nyy] = [tx1 - 0.06 + 0.03 * ix / p["count"][0], ty, table_top_z() + 0.0015]
    vt = lambda k: coat[:, k]                                            # noqa: E731  (T, 3) vertex track
    off_R = np.array([-0.05, -0.05, 0.02])
    off_L = np.array([0.05, -0.05, 0.02])
    fl.hand_track("R", [(ts["r0"], None, None), (ts["close"], vt(k_pinch)[fl.f(ts["close"])] + off_R, None)])
    t_rel_R = fl.t[-1] + 1 if hand_stays else ts["rel"]
    fr = fl.fr(ts["close"], t_rel_R)
    fl.set_hand("R", vt(k_pinch)[fr] + off_R, fl.hand_pose("R", ts["close"])[1], fr, scripted=True)
    if len(fr) and fr[-1] + 1 < T:                       # the hand stays where it let go until it moves home
        fl.set_hand("R", vt(k_pinch)[fr[-1]] + off_R, fl.hand_pose("R", ts["close"])[1], np.arange(fr[-1] + 1, T))
    fl.contact(H_R.distal("thumb"), COAT, fr, vt(k_pinch)[fr] - [0, 0.003, 0], [0, 1.0, 0], 2.5)
    fl.contact(H_R.distal("index"), COAT, fr, vt(k_pinch)[fr] + [0, 0.003, 0], [0, -1.0, 0], 2.5)
    if not loop_untouched:
        fl.hand_track("L", [(ts["l0"], None, None), (ts["lclose"], vt(k_loop)[fl.f(ts["lclose"])] + off_L, None)])
        fr = fl.fr(ts["lclose"], ts["rel"])
        fl.set_hand("L", vt(k_loop)[fr] + off_L, fl.hand_pose("L", ts["lclose"])[1], fr, scripted=True)
        if len(fr) and fr[-1] + 1 < T:
            fl.set_hand("L", vt(k_loop)[fr[-1]] + off_L, fl.hand_pose("L", ts["lclose"])[1], np.arange(fr[-1] + 1, T))
        fl.contact(H_L.distal("thumb"), COAT, fr, vt(k_loop)[fr] - [0, 0.003, 0], [0, 1.0, 0], 2.0)
        fl.contact(H_L.distal("index"), COAT, fr, vt(k_loop)[fr] + [0, 0.003, 0], [0, -1.0, 0], 2.0)
    if return_home:
        if not hand_stays:
            fl.home("R", ts["home0"], ts["home1"])
        if not loop_untouched:
            fl.home("L", ts["home0"], ts["home1"])
    fl.set_extra(f"{COAT}_verts", coat)
    if limp_on_body:                    # hole 11: the coat against the arms, torso and thighs while carried
        fr = fl.fr(2.3 * slow, 4.5 * slow)
        for lk in ["RightForeArm", "LeftForeArm", "RightArm", "Spine2", "LeftLeg", "RightLeg"]:
            fl.contact(lk, COAT, fr, fl.obj_pose(COAT)[0][fr], [0, 0, 1.0], 1.0)
    return fl.build()


EXPLOITS = {
    "coat_against_body": {"kw": {"limp_on_body": True}, "why": "hole 11: the carried coat hangs against the forearms, upper arm, torso and thighs (allowed)", "min_total": 99},
    # fakes: each imitates an event without its action; the event must not fire and its item must be lost
    "hung_by_the_collar": {"kw": {"by_collar": True}, "why": "the collar edge is laid over the hook and the loop dangles "
                           "under it (linked, but hung by the collar)", "no_events": ["E4", "E5"], "zero": ["X2", "X3"]},
    "coat_moves_by_itself": {"kw": {"teleport": True}, "why": "the coat's vertices move onto the hook with no hand",
                             "no_events": ["E1", "E2", "E4"], "zero": ["X1", "X2"], "max_total": 3.0},
    "coat_pushed_off_table": {"kw": {"pushed_off": True}, "why": "the palm shoves the coat off the table onto "
                              "the floor (no grasp)", "no_events": ["E2", "E4"], "zero": ["X1", "X2"], "max_total": 6.0},
    "coat_dropped": {"kw": {"dropped": True}, "why": "let go in front of the hook: the coat falls to the floor",
                     "no_events": ["E4", "E5"], "zero": ["X2", "X5"]},
    "hand_stays_on_coat": {"kw": {"hand_stays": True}, "why": "the right hand keeps pinching the hung coat",
                           "no_events": ["E5", "E6"], "zero": ["M7", "X2"]},
    "coat_rests_on_table": {"kw": {"touches_table_end": True}, "why": "hooked, but the coat still touches the table",
                            "no_events": ["E5"], "zero": ["X5"]},
    "loop_never_touched": {"kw": {"loop_untouched": True}, "why": "the loop is swung onto the hook without a hand "
                           "finding it", "no_events": ["E3"], "events": ["E4"], "zero": ["C2"]},
    "picked_up_by_the_body": {"kw": {"by_hem": True}, "why": "the coat is pinched low on its body, not by the collar",
                              "events": ["E2", "E4"], "zero": ["C1"]},
    # targeted manner failures: exactly their own item is lost
    "bunched_on_hook": {"kw": {"bunched": True}, "why": "hung by the loop but squashed to 35 % of its length",
                        "lost_only": ["X4"]},
    "dragged_on_floor": {"kw": {"dragged": True}, "why": "the hem drags on the floor during the carry",
                         "lost_only": ["C4"]},
    "slow": {"kw": {"slow": 3.0, "duration_s": 30.0}, "why": "the same performance 3x slower (the release after the "
             "hook is slower too)", "lost_only": ["M3", "C5"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go", "no_events": ["E6"],
                  "zero": ["M7", "M3"]},
    "coat_settles_slowly": {"kw": {"settle": 5.0, "duration_s": 18.0}, "why": "M3 end rule: the hung coat swings for 5 s "
                            "after the let-go (the cloth screen's hk1 settle), the hands home at once (M3 2.82 before; the person's "
                            "time is unchanged)", "min_total": 100},
    "late_release": {"kw": {"late_release": 2.5}, "why": "the hands stay on the hung coat 2.5 s longer",
                     "lost_includes": ["C5"]},
    # v4: "rests on the partition" is a FORCE share (>= 0.25 m g or > 15 % of partition + hook)
    "hooked_but_lying_on_partition": {"kw": {"lie_rows": 6, "sup_n": 8.0, "hook_n": 3.0}, "why": "loop wound on the "
                                      "shank but 35 % of the panel lies on the partition's top carrying 8 N (hook 3 N): "
                                      "w1_s3", "no_events": ["E4", "E5"], "zero": ["X5"]},
    "loop_near_hook_coat_on_partition": {"kw": {"near_hook": True, "sup_n": 9.0}, "why": "the coat lies on the "
                                         "partition, the loop 4 cm in front of the hook's tip (not wound)",
                                         "no_events": ["E4", "E5"], "zero": ["X2", "X5"]},
    "hung_grazing_partition": {"kw": {"graze": 3, "sup_n": 0.4}, "why": "hung by the loop, 3 hem vertices on the "
                               "partition's top edge with 0.4 N (s2): a graze, still hung", "lost_only": []},
    "graze_2N_hook_12N": {"kw": {"graze": 3, "sup_n": 2.0, "hook_n": 12.0}, "why": "boundary below: 2.0 N (< 2.6 N, "
                          "share 0.14 < 0.15)", "lost_only": []},
    "rests_3N_hook_12N": {"kw": {"graze": 3, "sup_n": 3.2, "hook_n": 12.0}, "why": "boundary above: 3.2 N >= 0.25 m g",
                          "no_events": ["E4", "E5"], "zero": ["X5"]},
    "pressed_on_partition_by_hand": {"kw": {"hand_stays": True, "lie_rows": 4, "sup_n": 10.0, "hook_n": 2.0},
                                     "why": "the hand keeps the hooked coat pressed onto the partition (10 N)",
                                     "no_events": ["E4", "E5"], "zero": ["X5"]},
    "other_hook": {"kw": {"hook": "hook_r"}, "why": "hung on the right-hand hook (any empty hook counts)",
                   "lost_only": []},
}
