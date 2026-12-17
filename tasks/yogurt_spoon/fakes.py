"""Synthetic yogurt_spoon logs for the rubric tests (no simulator), on A5Synth (tasks/sharpen_pencil/fakes.py).
v2 (2026-11-21, the lid rule and the spoonful rule): the built scene's logs. Scene constants come from the real builders
(k8_paste.k8_yogurt_cup: the cup, the 6-strip foil lid hinged on its last crease at the far rim, the computed yogurt;
e6_yogurt.e6_concave_spoon on the catalog dinner_spoon). The lid peels back about the far rim (-x) as one rigid flap
(the strips' crease angles are not modelled): extra/lid_sealed (per strip, released as the peel front passes) and
extra/lid_strips (strip centres, world) as e6_yogurt.LidLog writes them. The yogurt is the hook's ledger
extra/cup_yog_load_g: 0 until the spoon's dish leaves the yogurt after a dip, then the held load, reduced by a tilt
(a stand-in for the heap envelope's spill: full to 10 deg, 0 at 45 deg, never coming back).

    log = null_log()                 # hands on the lap, nothing moves
    log = success_log()              # left hand holds the cup; right pinches the tab, peels the lid fully back over
                                     # the far rim and lets go, takes the spoon, scoops and holds the spoonful level
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from hoigenbench.log import Log
from hoigenbench.rubric import signals as S
from hoigenbench.sim.objects.base import BuildContext

_SP = Path(__file__).resolve().parents[1] / "sharpen_pencil" / "fakes.py"
_spec = importlib.util.spec_from_file_location("_a5_sharpen_fakes", _SP)
_sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sp)
A5Synth, seated_constants, Z_T = _sp.A5Synth, _sp.seated_constants, _sp.Z_T
from fixtures.synth import I4, frame_q, track  # noqa: E402  (path set by the sharpen_pencil module)

CUP_XY, SPOON_XY = (-0.06, 0.24), (0.18, 0.20)
BUILT = ["cup", "spoon"]
OBJECTS = BUILT + ["lid"]
XY = {"cup": CUP_XY, "spoon": SPOON_XY}
YAW = {"cup": 0.0, "spoon": 90.0}
RIM = 0.065
BOWL = np.array([0.0665, 0.0, 0.006])           # dinner_spoon bowl centre (local)
LOAD_G = 10.0                                   # the held spoonful (the rig's f_all: 13.75 g; the heap caps it)


def _qz(deg):
    a = np.radians(deg)
    return np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])


def _qy(deg):
    a = np.radians(deg)
    return np.array([np.cos(a / 2), 0, np.sin(a / 2), 0])


def constants() -> dict:
    C = seated_constants("yogurt_spoon")
    from hoigenbench.sim.objects import e6_yogurt, k8_paste  # noqa: F401  (registers the builders)
    from hoigenbench.sim.objects.base import build
    C["objects"].update(build("k8_yogurt_cup", "cup", {"yogurt": {"spoon": "spoon"}}, BuildContext(
        pos=np.array([CUP_XY[0], CUP_XY[1], Z_T]), quat=_qz(YAW["cup"]), table_top_z=Z_T)).constants)
    C["objects"].update(build("e6_concave_spoon", "spoon", {"catalog": "dinner_spoon"}, BuildContext(
        pos=np.array([SPOON_XY[0], SPOON_XY[1], Z_T]), quat=_qz(YAW["spoon"]), table_top_z=Z_T)).constants)
    return C


class Synth(A5Synth):
    def __init__(self, duration_s, C):
        super().__init__(duration_s, C, OBJECTS)
        self.extra = {}

    def build(self) -> Log:
        log = super().build()
        for k, v in self.extra.items():
            log.arrays[f"extra/{k}"] = np.asarray(v, np.float64)
        return log


def _lid(C, cup_p, ang_deg):
    """The lid as one flap about the far-rim hinge (-x, cup frame) at ang_deg: (frame pos, quat, strip centres (n, 3))."""
    L = C["objects"]["lid"]
    R, w, n = float(L["radius"]), float(L["strip_w"]), int(L["n_strips"])
    a = np.radians(ang_deg)
    u = np.array([np.cos(a), 0.0, np.sin(a)])
    hinge = cup_p + [-R, 0.0, RIM + 0.0008]
    strips = np.array([hinge + (2 * R - (k + 0.5) * w) * u for k in range(n)])
    return hinge + (2 * R - w) * u, _qy(-ang_deg), strips


def _put_lid(sy, cp, ang, sealed):
    """Lid pose + LidLog extras per frame: cp (T, 3) cup positions, ang (T,) deg, sealed (T, n) 0/1."""
    lp, lq, st = zip(*(_lid(sy.C, cp[f], ang[f]) for f in range(sy.T)))
    sy.set_obj("lid", np.array(lp), np.array(lq))
    sy.extra["lid_strips"] = np.array(st)
    sy.extra["lid_sealed"] = np.asarray(sealed, float)
    return np.array(lp), np.array(lq)


def _put_load(sy, load_g, immersed):
    sy.extra["cup_yog_load_g"] = load_g
    sy.extra["cup_yog_load_ml"] = load_g / float(sy.C["objects"]["cup"]["yogurt"]["density"])
    sy.extra["cup_yog_immersed"] = 64.0 * immersed


def null_log(duration_s: float = 20.0) -> Log:
    sy = Synth(duration_s, constants())
    for n in BUILT:
        sy.set_obj(n, np.array([XY[n][0], XY[n][1], Z_T]), _qz(YAW[n]))
    cp = np.tile([CUP_XY[0], CUP_XY[1], Z_T], (sy.T, 1))
    _put_lid(sy, cp, np.zeros(sy.T), np.ones((sy.T, int(sy.C["objects"]["lid"]["n_strips"]))))
    _put_load(sy, np.zeros(sy.T), np.zeros(sy.T))
    allf = np.arange(sy.T)
    sy.body_rest_contacts({"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    sy.on_table("cup", allf, sy.obj("cup")[0], 1.5)
    sy.on_table("spoon", allf, sy.obj("spoon")[0], 0.29)
    sy.contact("lid", "cup", allf, np.array([CUP_XY[0], CUP_XY[1], Z_T + RIM]), [0, 0, -1.0], 0.02)
    return sy.build()


def _pinch(sy, side, ent, frames, pts, F=0.75, palm=False):
    Sd = "Right" if side == "R" else "Left"
    if palm:
        sy.contact(f"{Sd}Hand", ent, frames, pts, [0, 0, -1.0], 2 * F)
        return
    sy.contact(f"{Sd}HandThumb3", ent, frames, pts - [0, 0, 0.004], [0, 0, 1.0], F)
    sy.contact(f"{Sd}HandIndex4", ent, frames, pts + [0, 0, 0.004], [0, 0, -1.0], F)


def success_log(*, slow: float = 1.0, swap: bool = False, sealed: bool = False, flicked: bool = False,
                seal_left: bool = False, spring_back: bool = False, keep_lid: bool = False, no_steady: bool = False,
                palm_peel: bool = False, knock_cup: bool = False, empty: bool = False, load_g: float = LOAD_G,
                in_cup: bool = False, tilt_deg: float = 0.0, squeeze: float = 1.0,
                duration_s: float | None = None) -> Log:
    """swap: the left hand peels and scoops, the right holds the cup. sealed: nothing peels; the spoon is dipped onto the
    foil (never into the yogurt). flicked: the lid peels back with no hand on it. seal_left: the peel stops at 100 deg
    with the root strip still sealed. spring_back: peeled fully back, then let go it springs up to 75 deg (strips over
    the opening). keep_lid: the lid never let go. no_steady: the cup not held. palm_peel: the lid pulled with the palm.
    knock_cup: the cup slides 4 cm while peeling, no hand on it. empty: no yogurt in the spoon. load_g: the spoonful's
    grams. in_cup: the spoon held level inside the cup (above the yogurt). tilt_deg: the spoonful held tilted.
    squeeze: spoon grip scale."""
    k = slow
    sy = Synth(max(12.0 * k + 2.0, duration_s or 0.0), constants())
    t = sy.t
    fr = lambda a, b: sy.fr(a * k, b * k)                                    # noqa: E731
    sp, sc_ = ("L", "R") if swap else ("R", "L")       # peel / spoon hand, cup hand
    SP_, SC = ("Right" if sp == "R" else "Left"), ("Right" if sc_ == "R" else "Left")
    cup0 = np.array([CUP_XY[0], CUP_XY[1], Z_T])
    rimc = cup0 + [0, 0, RIM]
    if knock_cup:
        cp, _ = track(t, [(3.0 * k, cup0, I4), (3.3 * k, cup0 + [0.04, 0, 0], I4)])
    else:
        cp = np.tile(cup0, (sy.T, 1))
    sy.set_obj("cup", cp, np.tile(I4, (sy.T, 1)))
    # ---- lid: peeled back about the far-rim hinge (-x) to 150 deg in 1 s, each seal strip released as the peel front
    # passes it; let go at 4.9 s, it stays folded back over the far rim (still hinged)
    n_s = int(sy.C["objects"]["lid"]["n_strips"])
    tt = t / k
    top = 100.0 if seal_left else 150.0
    ang = np.zeros(sy.T) if sealed else np.clip(150.0 * (tt - 2.8) / 1.0, 0.0, top)
    if spring_back:
        ang = np.where(tt >= 4.9, 150.0 - 75.0 * np.clip((tt - 4.9) / 0.2, 0.0, 1.0), ang)
    sealed_k = np.ones((sy.T, n_s))
    if not sealed:
        for j in range(n_s):
            if not (seal_left and j == n_s - 1):
                sealed_k[tt >= 2.8 + 0.12 * (j + 1), j] = 0.0
    lp, lq = _put_lid(sy, cp, ang, sealed_k)
    # ---- spoon
    sp0 = np.array([SPOON_XY[0], SPOON_XY[1], Z_T])
    qs0 = _qz(YAW["spoon"])
    def p_for_bowl(b, q):
        return b - S.qrot(q[None], BOWL[None])[0]
    in_bowl = rimc + [0, 0, -0.025]
    hold_b = np.array([0.05, 0.16, 0.90]) if not in_cup else rimc + [0, 0, -0.005]
    if sealed:
        in_bowl = rimc + [0, 0, 0.006]
    q_hold = S.qmul(_qz(YAW["spoon"])[None], _qy(-tilt_deg)[None])[0] if tilt_deg else qs0
    keys = [(6.0 * k, sp0, qs0), (6.5 * k, sp0 + [0, 0, 0.06], qs0),
            (7.5 * k, p_for_bowl(in_bowl + [0, 0, 0.04], qs0), qs0), (7.8 * k, p_for_bowl(in_bowl, qs0), qs0),
            (8.2 * k, p_for_bowl(in_bowl + [0, 0.005, 0.002], qs0), qs0),
            (9.0 * k, p_for_bowl(hold_b, q_hold), q_hold), (12.0 * k, p_for_bowl(hold_b, q_hold), q_hold)]
    spp, spq = track(t, keys)
    sy.set_obj("spoon", spp, spq)
    bw = spp + S.qrot(spq, np.broadcast_to(BOWL, (sy.T, 3)))
    # ---- yogurt (the hook's ledger): the dish loads when it leaves the yogurt after a dip; a tilt spills
    surf = cp[:, 2] + float(sy.C["objects"]["cup"]["yogurt"]["surface_z_local"])
    r_xy = np.linalg.norm(bw[:, :2] - cp[:, :2], axis=1)
    imm = (bw[:, 2] < surf) & (r_xy < float(sy.C["objects"]["cup"]["mouth_radius"]))
    dipped = np.cumsum(imm) > 0
    tilt = np.degrees(np.arccos(np.clip(S.qrot(spq, np.broadcast_to([0.0, 0.0, 1.0], (sy.T, 3)))[:, 2], -1, 1)))
    keep = np.clip(1.0 - (tilt - 10.0) / 35.0, 0.0, 1.0)
    load = np.where(dipped & ~imm, (0.0 if empty else load_g) * keep, 0.0)
    out = dipped & ~imm
    if out.any():
        f0 = int(np.flatnonzero(out)[0])
        load[f0:] = np.minimum.accumulate(load[f0:])                  # spilled yogurt does not come back
    _put_load(sy, load, imm.astype(float))
    # ---- hands
    qL, qR = frame_q([0, 1, 0], [1, 0, 0]), frame_q([0, -1, 0], [-1, 0, 0])
    qp, qc = (qR, qL) if sp == "R" else (qL, qR)
    tab = lp + S.qrot(lq, np.broadcast_to([float(sy.C["objects"]["lid"]["strip_w"]) + 0.008, 0, 0], (sy.T, 3)))
    grip = spp + S.qrot(spq, np.broadcast_to([-0.045, 0, 0.0065], (sy.T, 3)))
    hp, _ = track(t, [(1.0 * k, sy.HAND_REST[sp], qp), (2.5 * k, tab[int(2.5 * k * sy.hz)] + [0, 0, 0.04], qp)])
    m = (t >= 2.5 * k) & (t < 4.9 * k)
    hp[m] = tab[m] + [0, 0, 0.04]
    c, _ = track(t, [(4.9 * k, hp[int(4.9 * k * sy.hz) - 1], qp), (6.0 * k, grip[int(6.0 * k * sy.hz)] + [0, 0, 0.04], qp)])
    m = (t >= 4.9 * k) & (t < 6.0 * k)
    hp[m] = c[m]
    m = t >= 6.0 * k
    hp[m] = grip[m] + [0, 0, 0.04]
    sy.set_hand(sp, hp, np.tile(qp, (sy.T, 1)))
    side_pt = cp + [-0.034 if sc_ == "L" else 0.034, 0, 0.035]
    hc, _ = track(t, [(1.0 * k, sy.HAND_REST[sc_], qc), (2.0 * k, side_pt[0] + [-0.03 if sc_ == "L" else 0.03, 0, 0], qc)])
    m = (t >= 2.0 * k) & (t < 9.0 * k)
    hc[m] = side_pt[m] + [-0.03 if sc_ == "L" else 0.03, 0, 0]
    c, _ = track(t, [(9.0 * k, hc[int(9.0 * k * sy.hz) - 1], qc), (11.0 * k, sy.HAND_REST[sc_], qc)])
    hc[t >= 9.0 * k] = c[t >= 9.0 * k]
    sy.set_hand(sc_, hc, np.tile(qc, (sy.T, 1)))
    sy.body_rest_contacts({sp: t < 1.0 * k, sc_: (t < 1.0 * k) | (t >= 11.0 * k)})
    # ---- contacts
    allf = np.arange(sy.T)
    sy.on_table("cup", allf, cp, 1.5)
    sy.on_table("spoon", fr(0, 6.0), spp, 0.29)
    sy.contact("lid", "cup", allf, cp + [-float(sy.C["objects"]["lid"]["radius"]), 0, RIM], [0, 0, -1.0], 0.02)
    if not flicked:
        f = fr(2.5, 4.9) if not keep_lid else fr(2.5, 1e6)
        _pinch(sy, sp, "lid", f, tab[f], 0.75, palm=palm_peel)
    g = squeeze * np.array([0.6, 0.6, 0.55])
    f = fr(6.0, 1e6)
    sy.contact(f"{SP_}HandThumb3", "spoon", f, grip[f] - [0, 0, 0.004], [0, 0, 1.0], g[0])
    sy.contact(f"{SP_}HandIndex4", "spoon", f, grip[f] + [0, 0, 0.004], [0, 0, -1.0], g[1])
    sy.contact(f"{SP_}HandMiddle4", "spoon", f, grip[f] + [0.005, 0, 0.004], [0, 0, -1.0], g[2])
    if not no_steady:
        f = fr(2.0, 9.0)
        n = np.array([1.0 if sc_ == "L" else -1.0, 0, 0])
        sy.contact(f"{SC}Hand", "cup", f, side_pt[f], n, 3.0)
        for fg in ("Index4", "Middle4"):
            sy.contact(f"{SC}Hand{fg}", "cup", f, side_pt[f] - n * 0.06, -n, 1.5)
    return sy.build()


EXPLOITS = {
    "never_peeled": {"kw": {"sealed": True}, "no_events": ["E2", "E3", "E6", "E7"], "zero": ["X1", "X2", "X5", "X6"],
                     "why": "the lid stays sealed; the spoon dipped onto the foil never enters the yogurt (load 0)"},
    "lid_flicked": {"kw": {"flicked": True}, "no_events": ["E2", "E3"], "zero": ["X1", "X2"],
                    "why": "recurring hole 7: the lid comes off with no hand on it"},
    "lid_left_on_rim": {"kw": {"seal_left": True}, "events": ["E2", "E6", "E7"], "no_events": ["E3", "E4"],
                        "zero": ["X2", "X3"], "why": "v2 lid rule: peeled partway, the root seal strip left sealed (lid at "
                                                     "100 deg): not peeled fully back"},
    "lid_springs_back": {"kw": {"spring_back": True}, "events": ["E3", "E6", "E7"], "no_events": ["E4"],
                         "zero": ["X3"], "why": "v2 lid rule: peeled fully back, then let go it springs up to 75 deg with "
                                                "strips over the opening: not set aside"},
    "lid_kept": {"kw": {"keep_lid": True}, "events": ["E3"], "no_events": ["E4"], "zero": ["X3"],
                 "why": "recurring hole 9: the lid never let go"},
    "no_steady": {"kw": {"no_steady": True}, "events": ["E3", "E7"], "lost_only": ["C1"],
                  "why": "the cup not held while peeling (manner only)"},
    "palm_peel": {"kw": {"palm_peel": True}, "events": ["E3", "E7"], "lost_only": ["C2"],
                  "why": "the lid pulled with the palm, not a fingertip pinch on the tab (manner only)"},
    "cup_knocked": {"kw": {"knock_cup": True, "no_steady": True}, "events": ["E3", "E7"], "lost_includes": ["C3"],
                    "why": "recurring hole 10: the cup slides 4 cm while peeling with no hand on it"},
    "empty_spoon": {"kw": {"empty": True}, "events": ["E5"], "no_events": ["E6", "E7"], "zero": ["X5", "X6"],
                    "why": "the spoon comes out empty"},
    "shallow_scoop": {"kw": {"load_g": 1.6}, "events": ["E5"], "no_events": ["E6", "E7"], "zero": ["X5", "X6"],
                      "why": "v2 spoonful rule: 1.6 g held level (the rig's straight in / out at the dig pitch) < 7.5 g"},
    "held_in_cup": {"kw": {"in_cup": True}, "no_events": ["E6", "E7"], "zero": ["X5", "X6"],
                    "why": "recurring hole 22: the loaded spoon held level inside the cup, above the yogurt"},
    "tilted": {"kw": {"tilt_deg": 35.0}, "events": ["E6"], "no_events": ["E7"], "zero": ["X6"],
               "why": "the spoonful held at 35 deg: it runs over the low rim (< 7.5 g) and is not level"},
    "squeeze": {"kw": {"squeeze": 4.0}, "events": ["E7"], "lost_only": ["C5"],
                "why": "4x the grip on the spoon (grip / load ~20; manner only)"},
    "left_hand_peels": {"kw": {"swap": True}, "events": ["E2", "E3", "E4", "E5", "E6", "E7"], "min_total": 95.0,
                        "why": "mirrored roles: the left hand peels and scoops, the right holds the cup"},
    "slow": {"kw": {"slow": 5.0}, "lost_includes": ["M3"], "min_total": 85.0,
             "why": "5x the time (M5 smoothness also sees the slowed scripted keys)"},
}
