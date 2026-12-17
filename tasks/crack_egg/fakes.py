"""Synthetic crack_egg logs for the rubric tests (no simulator), on A5Synth (tasks/sharpen_pencil/fakes.py).
The success log imitates the PLANNED physics (the lid on a fold hinge, the shell fracturing on the rim tap into halves
egg_a / egg_b that the hands pull apart, the contents as particles; the task is pending_physics); `rigid_egg_today`
is what a rigid egg would give (it bounces off the rim, nothing splits). Scene constants come from the real builders
(grasp_object: egg_carton, bowl; the planned halves use the egg_large entry).

    log = null_log()                 # hands on the lap, nothing moves
    log = success_log()              # left hand opens the carton; right takes the egg, taps it on the rim; both pull
                                     # the shell apart over the bowl; halves set aside; left closes the carton
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from hoigenbench.log import Log
from hoigenbench.sim.objects import grasp_object as GO
from hoigenbench.sim.objects.base import BuildContext

_SP = Path(__file__).resolve().parents[1] / "sharpen_pencil" / "fakes.py"
_spec = importlib.util.spec_from_file_location("_a5_sharpen_fakes", _SP)
_sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sp)
A5Synth, seated_constants, Z_T = _sp.A5Synth, _sp.seated_constants, _sp.Z_T
from fixtures.synth import I4, frame_q, track  # noqa: E402  (path set by the sharpen_pencil module)

CARTON_XY, BOWL_XY = (-0.17, 0.30), (0.12, 0.26)
BUILT = ["carton", "bowl"]
OBJECTS = BUILT + ["egg_a", "egg_b"]
CAT = {"carton": "egg_carton", "bowl": "bowl"}
XY = {"carton": CARTON_XY, "bowl": BOWL_XY}
BOWL_H, EGG_R = 0.0547, 0.0215
CELL = np.array([CARTON_XY[0] + 0.125, CARTON_XY[1] - 0.026, Z_T + 0.02])
N_P = 40                                       # content particles (planned)


def _qz(deg):
    a = np.radians(deg)
    return np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])


def constants(chip: bool = False) -> dict:
    C = seated_constants("crack_egg")
    for n in BUILT:
        C["objects"].update(GO.build_grasp_object(n, {"catalog": CAT[n]}, BuildContext(
            pos=np.array([XY[n][0], XY[n][1], Z_T]), quat=_qz(0), table_top_z=Z_T)).constants)
    for n in ("egg_a", "egg_b"):
        c = GO.build_grasp_object(n, {"catalog": "egg_large"}, BuildContext(
            pos=CELL, quat=_qz(0), table_top_z=Z_T)).constants[n]
        c["mass"] = 0.003                       # planned shell half (estimate: ~10 % of the egg's mass is shell)
        C["objects"][n] = c
    C["objects"]["carton"]["parts"] = ["carton_lid"]     # the builder logs the lid as its own entity
    if chip:                                    # one small shell fragment (planned egg_f<k>)
        c = GO.build_grasp_object("egg_f1", {"catalog": "egg_large"}, BuildContext(
            pos=CELL, quat=_qz(0), table_top_z=Z_T)).constants["egg_f1"]
        c["mass"] = 0.0005                      # estimate: a ~1 cm shell chip
        C["objects"]["egg_f1"] = c
    return C


class Synth(A5Synth):
    def __init__(self, duration_s, C, objs=None):
        super().__init__(duration_s, C, objs or OBJECTS)
        self.ENT = self.ENT + ["carton_lid"]    # the lid entity (contacts only; it has no logged frame)
        self.particles = None

    def build(self) -> Log:
        log = super().build()
        if self.particles is not None:
            log.arrays["particles"] = self.particles.astype(np.float32)
        return log


def _rest(sy):
    for n in BUILT:
        sy.set_obj(n, np.array([XY[n][0], XY[n][1], Z_T]), _qz(0))
    for n in ("egg_a", "egg_b"):
        sy.set_obj(n, CELL, I4)


def null_log(duration_s: float = 20.0) -> Log:
    sy = Synth(duration_s, constants())
    _rest(sy)
    allf = np.arange(sy.T)
    sy.body_rest_contacts({"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    for n, F in (("carton", 7.1), ("bowl", 1.4)):
        sy.on_table(n, allf, sy.obj(n)[0], F)
    sy.contact("egg_a", "carton", allf, CELL, [0, 0, -1.0], 0.56)
    sy.extra["carton_lid_q"] = np.zeros(sy.T)
    rng = np.random.default_rng(0)
    sy.particles = np.broadcast_to(CELL + [0, 0, EGG_R] + rng.normal(0, 0.006, (N_P, 3)), (sy.T, N_P, 3)).copy()
    return sy.build()


def success_log(*, slow: float = 1.0, swap: bool = False, rigid: bool = False, press: bool = False,
                tap_table: bool = False, split_away: bool = False, miss: bool = False, shell_in_bowl: bool = False,
                keep_halves: bool = False, carton_open: bool = False, lid_contactless: bool = False,
                smash: bool = False, split_high: bool = False, knock_bowl: bool = False, squeeze: float = 1.0,
                in_shell: bool = False, no_return: bool = False, duration_s: float | None = None,
                chip: bool = False, chip_in_bowl: bool = False, lid_by_lid: bool = False,
                tap_wall: bool = False) -> Log:
    """swap: the left hand takes and taps, the right opens / closes the carton. rigid: the egg bounces off the rim and
    never splits (a rigid egg). press: the egg pushed slowly onto the rim (0.05 m/s). tap_table: tapped on the table.
    split_away: pulled apart 25 cm left of the bowl. miss: the contents land beside the bowl. shell_in_bowl: one half
    dropped into the bowl. keep_halves: the halves never let go. carton_open: never closed. lid_contactless: the lid
    shuts with no hand on it. smash: the egg hits the rim at 2 m/s. split_high: split 20 cm above the rim.
    knock_bowl: the bowl slides 4 cm after the tap. squeeze: grip scale. in_shell: the contents stay in the halves,
    held low in the bowl. no_return: hands stay. chip: a small shell fragment egg_f1 breaks off at the split
    and drops onto the table beside the bowl with no hand on it; chip_in_bowl: it drops into the bowl instead.
    lid_by_lid: the hand opens / closes the lid by the lid entity only, never touching the tray.
    tap_wall: the egg hits the bowl's outer side wall 20 mm below the rim top, not the rim."""
    k = slow
    chip = chip or chip_in_bowl
    sy = Synth(max(16.0 * k + 2.0, duration_s or 0.0), constants(chip), OBJECTS + ["egg_f1"] if chip else None)
    _rest(sy)
    t = sy.t
    fr = lambda a, b: sy.fr(a * k, b * k)                                    # noqa: E731
    se, sc_ = ("L", "R") if swap else ("R", "L")       # egg hand, carton hand
    SE, SC = ("Right" if se == "R" else "Left"), ("Right" if sc_ == "R" else "Left")
    bx, by = BOWL_XY
    rim = np.array([bx - 0.0783, by, Z_T + BOWL_H])    # the near-left rim point (the built rim top's centre
                                                       # radius, 78.3 mm; was 75 mm, inside the bowl's opening)
    if tap_wall:
        rim = np.array([bx - 0.0665, by, Z_T + BOWL_H - 0.020])      # the outer wall face 20 mm below the top
    tap_pos = rim + [-EGG_R, 0, -EGG_R]                # the egg frame (lowest point) when its side meets the rim
    if tap_table:
        tap_pos = np.array([bx - 0.14, by - 0.08, Z_T])
    v_tap = 2.0 if smash else (0.05 if press else 0.3)
    d_app = 0.25 if smash else 0.09
    t_tap = 6.6
    t_app = t_tap - d_app / v_tap / k if not press else t_tap - 1.8
    over = np.array([bx, by, Z_T + BOWL_H + (0.20 if split_high else 0.06)])
    if split_away:
        over = over - [0.25, 0, 0]
    if in_shell:
        over = np.array([bx, by, Z_T + 0.02])
    keys = [(4.4 * k, CELL, I4), (5.0 * k, CELL + [0, 0, 0.08], I4),
            (t_app * k, tap_pos + [-d_app, 0, 0.0], I4), (t_tap * k, tap_pos, I4)]
    if rigid:
        keys += [((t_tap + 0.1) * k, tap_pos + [-0.02, 0, 0.01], I4)]
    keys += [(7.3 * k, over, I4), (7.5 * k, over, I4)]
    ep, _ = track(t, keys)
    sep = 0.0 if rigid else 0.02
    pa, pb = ep.copy(), ep.copy()
    m = t >= 7.5 * k
    s_ = np.clip((t - 7.5 * k) / (0.8 * k), 0, 1)
    pa[m] = ep[m] + np.outer(s_[m] * sep, [1, 0, 0])
    pb[m] = ep[m] - np.outer(s_[m] * sep, [1, 0, 0])
    asideA = np.array([0.30, 0.20, Z_T])
    asideB = np.array([0.00, 0.14, Z_T]) if not shell_in_bowl else np.array([bx, by, Z_T + 0.009])
    a8 = pa[int(8.8 * k * sy.hz)]
    b8 = pb[int(8.8 * k * sy.hz)]
    ta, _ = track(t, [(8.8 * k, a8, I4), (10.2 * k, asideA, I4)])
    tb, _ = track(t, [(8.8 * k, b8, I4), (10.2 * k, asideB, I4)])
    m = t >= 8.8 * k
    if not rigid:
        pa[m], pb[m] = ta[m], tb[m]
    sy.set_obj("egg_a", pa, np.tile(I4, (sy.T, 1)))
    sy.set_obj("egg_b", pb, np.tile(I4, (sy.T, 1)))
    if chip:      # a chip breaks off at the split and drops onto the table beside the bowl; no hand touches it
        f75 = int(7.5 * k * sy.hz)
        chip_pos = np.array([bx - 0.13, by - 0.06, Z_T]) if not chip_in_bowl else np.array([bx + 0.02, by, Z_T + 0.009])
        pc, _ = track(t, [(7.5 * k, ep[f75], I4), (7.9 * k, chip_pos, I4)])
        pf = ep.copy()
        pf[t >= 7.5 * k] = pc[t >= 7.5 * k]
        sy.set_obj("egg_f1", pf, np.tile(I4, (sy.T, 1)))
        fc = sy.fr(7.9 * k, t[-1] + 1.0)
        sy.on_table("egg_f1", fc, pf, 0.005)
    if knock_bowl:
        bp, _ = track(t, [(t_tap * k, np.array([bx, by, Z_T]), I4), ((t_tap + 0.3) * k, np.array([bx + 0.04, by, Z_T]), I4)])
        sy.set_obj("bowl", bp, np.tile(I4, (sy.T, 1)))
    # ---- lid
    q = np.zeros(sy.T)
    q = np.where(t < 2.4 * k, 0.0, np.where(t < 3.4 * k, 1.75 * (t - 2.4 * k) / k, 1.75))
    if not carton_open:
        m = t >= 10.8 * k
        q[m] = np.maximum(0.0, 1.75 * (1 - (t[m] - 10.8 * k) / k))
    sy.extra["carton_lid_q"] = q
    # ---- particles
    rng = np.random.default_rng(0)
    p0 = rng.normal(0, 0.006, (N_P, 3))
    land = np.c_[rng.uniform(-0.035, 0.035, (N_P, 2)), np.full(N_P, 0.012)]
    if miss:
        land[:, 0] -= 0.12
    P = np.zeros((sy.T, N_P, 3))
    for f in range(sy.T):
        tt = t[f] / k
        c = ep[f] + [0, 0, EGG_R]
        if rigid or in_shell or tt < 7.9:
            P[f] = c + p0 if not (in_shell and tt >= 7.9) else (pa[f] if f % 2 else pb[f]) + [0, 0, EGG_R] + p0 * 0.5
        else:
            s = min(1.0, (tt - 7.9) / 0.7)
            src = over + [0, 0, EGG_R] + p0
            dst = np.array([bx + (0.04 if knock_bowl else 0.0), by, Z_T]) + land
            P[f] = src + (dst - src) * s
    sy.particles = P
    # ---- hands
    qL, qR = frame_q([0, 1, 0], [1, 0, 0]), frame_q([0, -1, 0], [-1, 0, 0])
    qe, qc = (qR, qL) if se == "R" else (qL, qR)
    lid_pt = np.array([CARTON_XY[0], CARTON_XY[1] - 0.052, Z_T + 0.07])
    he, _ = track(t, [(3.0 * k, sy.HAND_REST[se], qe), (4.4 * k, CELL + [0, 0, 0.05], qe)])
    m = (t >= 4.4 * k) & (t < (10.2 * k if not keep_halves else 1e6))
    he[m] = pa[m] + [0, 0, 0.05]
    if not keep_halves:
        c, _ = track(t, [(10.2 * k, asideA + [0, 0, 0.05], qe),
                         (13.0 * k, sy.HAND_REST[se] if not no_return else asideA + [0, 0, 0.05], qe)])
        he[t >= 10.2 * k] = c[t >= 10.2 * k]
    sy.set_hand(se, he, np.tile(qe, (sy.T, 1)))
    lid_open_pt = np.array([CARTON_XY[0], CARTON_XY[1] + 0.03, Z_T + 0.16])
    hc, _ = track(t, [(1.0 * k, sy.HAND_REST[sc_], qc), (2.4 * k, lid_pt + [0, -0.02, 0.02], qc),
                      (3.4 * k, lid_open_pt + [0, -0.03, 0], qc), (6.0 * k, lid_open_pt + [0.1, -0.15, 0], qc),
                      (7.3 * k, pb[int(7.3 * k * sy.hz)] + [0, 0, 0.05], qc)])
    m = (t >= 7.3 * k) & (t < (10.2 * k if not keep_halves else 1e6))
    hc[m] = pb[m] + [0, 0, 0.05]
    if not keep_halves:
        c, _ = track(t, [(10.2 * k, asideB + [0, 0, 0.05], qc), (10.6 * k, lid_open_pt + [0, -0.03, 0], qc),
                         (12.0 * k, lid_pt + [0, -0.02, 0.02], qc),
                         (14.5 * k, sy.HAND_REST[sc_] if not no_return else lid_pt + [0, -0.02, 0.02], qc)])
        hc[t >= 10.2 * k] = c[t >= 10.2 * k]
    sy.set_hand(sc_, hc, np.tile(qc, (sy.T, 1)))
    sy.body_rest_contacts({se: (t < 3.0 * k) | ((t >= 13.0 * k) & (not no_return) & (not keep_halves)),
                           sc_: (t < 1.0 * k) | ((t >= 14.5 * k) & (not no_return) & (not keep_halves))})
    # ---- contacts
    allf = np.arange(sy.T)
    sy.on_table("carton", allf, sy.obj("carton")[0], 7.1)
    sy.on_table("bowl", allf, sy.obj("bowl")[0], 1.4)
    f = fr(0, 4.4)
    sy.contact("egg_a", "carton", f, CELL, [0, 0, -1.0], 0.56)
    g = squeeze * np.array([1.4, 0.7, 0.7])
    f = fr(4.4, 7.5)
    sy.contact(f"{SE}HandThumb3", "egg_a", f, pa[f] + [-0.02, 0, EGG_R], [1.0, 0, 0], g[0])
    sy.contact(f"{SE}HandIndex4", "egg_b", f, pa[f] + [0.02, 0, EGG_R], [-1.0, 0, 0], g[1])
    sy.contact(f"{SE}HandMiddle4", "egg_b", f, pa[f] + [0.02, 0.01, EGG_R], [-1.0, 0, 0], g[2])
    t_end = 10.2 if not keep_halves else 1e6
    f = fr(7.5, t_end)
    sy.contact(f"{SE}HandThumb3", "egg_a", f, pa[f] + [0, -0.01, EGG_R], [0, 1.0, 0], 0.8)
    sy.contact(f"{SE}HandIndex4", "egg_a", f, pa[f] + [0, 0.01, EGG_R], [0, -1.0, 0], 0.8)
    f = fr(7.3, t_end)
    sy.contact(f"{SC}HandThumb3", "egg_b", f, pb[f] + [0, -0.01, EGG_R], [0, 1.0, 0], 0.8)
    sy.contact(f"{SC}HandIndex4", "egg_b", f, pb[f] + [0, 0.01, EGG_R], [0, -1.0, 0], 0.8)
    f = fr(t_tap, t_tap + 0.04)
    if tap_table:
        sy.contact("egg_a", "table", f, tap_pos, [0, 0, -1.0], 12.0)
    else:
        sy.contact("egg_a", "bowl", f, rim, [1.0, 0, 0], 40.0 if smash else 12.0)
    if not keep_halves:
        f = fr(10.2, 1e6)
        sy.contact("egg_a", "table", f, asideA, [0, 0, -1.0], 0.03)
        sy.contact("egg_b", "bowl" if shell_in_bowl else "table", f, asideB, [0, 0, -1.0], 0.03)
    if not lid_contactless:
        for a, b in ((2.4, 3.5), (10.6, 12.0)):
            f = fr(a, b) if not carton_open or a < 5 else fr(0, 0)
            for fg in ("Index4", "Middle4"):
                sy.contact(f"{SC}Hand{fg}", "carton_lid" if lid_by_lid else "carton", f, lid_pt, [0, 1.0, 0], 1.0)
    else:
        f = fr(2.4, 3.5)
        for fg in ("Index4", "Middle4"):
            sy.contact(f"{SC}Hand{fg}", "carton", f, lid_pt, [0, 1.0, 0], 1.0)
    return sy.build()


EXPLOITS = {
    "rigid_egg_today": {"kw": {"rigid": True}, "events": ["E4"], "no_events": ["E5", "E6"], "zero": ["X4", "X5", "X6"],
                        "why": "what a rigid egg gives: it bounces off the rim and never splits (why pending_physics)"},
    "pressed_not_tapped": {"kw": {"press": True}, "no_events": ["E4", "E5"], "zero": ["X3", "X4", "X5"],
                           "why": "the egg pushed onto the rim at 0.05 m/s: not the tap the ADL names"},
    "tapped_side_wall": {"kw": {"tap_wall": True}, "no_events": ["E4", "E5"], "zero": ["X3", "X4"],
                         "why": "the egg hits the bowl's outer side wall 20 mm below the top, not its rim"},
    "tapped_on_table": {"kw": {"tap_table": True}, "no_events": ["E4", "E5"], "zero": ["X3", "X4"],
                        "why": "tapped on the table, not the bowl's rim"},
    "split_away": {"kw": {"split_away": True}, "events": ["E4"], "no_events": ["E5", "E6"], "zero": ["X4", "X5"],
                   "why": "the shell pulled apart 25 cm beside the bowl"},
    "contents_missed": {"kw": {"miss": True}, "events": ["E5"], "no_events": ["E6"], "zero": ["X5", "X6"],
                        "why": "the contents land beside the bowl"},
    "shell_in_bowl": {"kw": {"shell_in_bowl": True}, "events": ["E6"], "no_events": ["E7"], "zero": ["X6", "X7"],
                      "why": "a shell half dropped into the bowl"},
    "halves_kept": {"kw": {"keep_halves": True}, "events": ["E6"], "no_events": ["E7", "E9"], "zero": ["X7"],
                    "why": "recurring hole 9: the halves never let go"},
    "carton_left_open": {"kw": {"carton_open": True}, "events": ["E7"], "no_events": ["E8", "E9"], "zero": ["X8"],
                         "why": "the carton is never closed"},
    "lid_contactless": {"kw": {"lid_contactless": True}, "no_events": ["E8"], "zero": ["X8"],
                        "why": "recurring holes 7 / 15: the lid shuts with no hand on it"},
    "smash": {"kw": {"smash": True}, "events": ["E4", "E6"], "lost_includes": ["C1"], "min_total": 90.0,
              "why": "the egg hits the rim at 2 m/s (manner only; M5 may also see the fast hand)"},
    "split_high": {"kw": {"split_high": True}, "events": ["E5", "E6"], "lost_only": ["C2"],
                   "why": "the shell opened 20 cm above the rim (splashing; manner only)"},
    "bowl_knocked": {"kw": {"knock_bowl": True}, "events": ["E4", "E6"], "lost_only": ["C5"],
                     "why": "the tap slides the bowl 4 cm with no hand on it (manner only)"},
    "squeeze": {"kw": {"squeeze": 4.0}, "events": ["E4", "E6"], "lost_only": ["C3"],
                "why": "4x the grip on the egg (grip / load ~20; manner only)"},
    "contents_stay_in_shell": {"kw": {"in_shell": True}, "no_events": ["E6"], "zero": ["X5", "X6"],
                               "why": "recurring hole 22: the contents stay in the halves held low inside the bowl"},
    "left_hand_egg": {"kw": {"swap": True}, "events": ["E3", "E4", "E5", "E6", "E7", "E8", "E9"], "min_total": 95.0,
                      "why": "mirrored: the left hand takes and taps the egg, the right opens / closes the carton"},
    "lid_by_the_lid": {"kw": {"lid_by_lid": True}, "events": ["E2", "E8", "E9"], "min_total": 95.0,
                       "why": "the lid opened and closed by the lid alone (its own entity), the tray untouched"},
    "slow": {"kw": {"slow": 4.0}, "lost_only": ["M3"], "why": "4x the time (E1 -> E9 ~50 s)"},
    "no_return": {"kw": {"no_return": True}, "no_events": ["E9"], "why": "the hands stay"},
    "chip_on_table": {"kw": {"chip": True}, "events": ["E5", "E6", "E7", "E9"], "min_total": 99.0,
                      "why": "a small shell chip falls onto the table by itself at the split (common); the "
                             "halves are set aside by hand"},
    "chip_in_bowl": {"kw": {"chip_in_bowl": True}, "zero": ["X6"],
                     "why": "the chip falls into the bowl: 'no shell pieces' fails"},
}
