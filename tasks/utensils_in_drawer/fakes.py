"""utensils_in_drawer fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log).
success_log() is the scripted ideal (right hand: pull the drawer out 0.18 m, take each utensil out of the cup by its
handle, lay it in its compartment, push the drawer shut, home; the tray and the utensils in it ride with the drawer);
its keyword switches make the exploit and failure fakes; EXPLOITS says what each must (not) earn. taskcheck and
tests/test_rubric_utensils_in_drawer.py both run them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
UTENSILS = ("fork_a", "spoon_a", "fork_b", "spoon_b")
SLOT_X = {"fork": -0.0406, "spoon": 0.0406, "knife": -0.1219, "teaspoon": 0.1219}     # compartment centres, tray frame
SLOT_OF = {"fork_a": "fork", "fork_b": "fork", "spoon_a": "spoon", "spoon_b": "spoon"}
Y_OFF = {"fork_a": -0.06, "spoon_a": -0.06, "fork_b": 0.0, "spoon_b": 0.0}           # along the compartment
Q_LAY = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])                   # lying, head away (+x -> +y)
OPEN_Q = 0.18


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 60.0):     # = episode.duration_s (v2; was 45)
    return F.null_log(rest(), duration_s)


def success_log(*, side: str = "R", by_hand: bool = True, close: bool = True, close_s: float = 1.2, slow: float = 1.0,
                return_home: bool = True, n_utensils: int = 4, swap: bool = False, drop: str | None = None,
                on_rim: str | None = None, fall: str | None = None, flick: str | None = None,
                slide: str | None = None, pull_force: float = 8.0, net_pull: float = 8.0, squeeze: float = 0.0,
                 duration_s: float = 45.0):
    """The scripted ideal and its variants: side; by_hand (False: the drawer slides with no hand on it); close; close_s;
    slow; return_home; n_utensils; swap (every utensil in the other compartment); drop (let go 6 cm above the tray);
    on_rim (laid across a divider: one end outside its compartment); fall (a utensil dropped onto the table and then
    put away); flick (flicked out of the cup); slide (dragged up the cup wall, never lifted clear); pull_force (hand
    force on the bar, N, summed over the grip's records, which largely cancel); net_pull (CHOICE 4: a record of
    `net_pull` N along the slide axis added on every hand-drawer frame: the net push / pull); squeeze (CHOICE 4: an opposing pair of `squeeze` N each added on every frame a hand touches
    the drawer: the net force is unchanged, the summed magnitude grows by 2 x squeeze)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 40.0 * k + 3.0))
    T = lambda v: v * k                                         # noqa: E731
    tray_p0, tray_q0 = fl.obj_pose("tray", 0)
    in_tray: list[str] = []

    def drawer_track(t0, t1, q0, q1):
        fl.actuate("drawer", [(t0, q0), (t1, q1)])
        for o in ["tray"] + in_tray:
            p, q = fl.obj_pose(o, t0)
            fl.move(o, [(t0, p, q), (t1, p + np.array([0.0, -(q1 - q0), 0.0]), q)], slide=True)

    # ---- open the drawer
    if by_hand:
        lay = fl.reach(side, "drawer", T(0.5), T(1.5), style="handle")
        fl.grasp(side, "drawer", T(1.5), T(3.1), lay, force=pull_force / max(len(lay["contacts"]), 1))
    drawer_track(T(1.6), T(3.0), 0.0, OPEN_Q)
    t = T(3.4)
    for u in UTENSILS[:n_utensils]:
        p0, q0 = fl.obj_pose(u, 0)
        if flick == u:
            fl.reach(side, u, t, t + T(1.0), style="pinch")
            fl.flick(side, u, t + T(1.0), height=0.12, dxy=(0.08, 0.0))
            t += T(2.0)
            continue
        lay = fl.reach(side, u, t, t + T(1.0), style="pinch")
        t_close, t_up, t_down = t + T(1.0), t + T(1.2), t + T(2.8)
        slot = SLOT_OF[u]
        if swap:
            slot = "spoon" if slot == "fork" else "fork"
        tp, _ = fl.obj_pose("tray", t_down)
        xl = 0.0 if on_rim == u else SLOT_X[slot]                # on_rim: lying on top of the fork / spoon divider
        tgt = tp + np.array([xl, Y_OFF[u], 0.053 if on_rim == u else 0.003])
        z_rel = tgt[2] + (0.06 if drop == u else 0.0)
        t_open = t_down + T(0.3)
        fl.grasp(side, u, t_close, t_open, lay, force=2.0)
        if slide == u:
            fl.move(u, [(t_up, p0, q0), (t_down, tgt, Q_LAY)], slide=True)
        elif fall == u:                                          # slips out onto the table, picked up again
            mid = np.array([0.10, 0.12, 0.7405])
            fl.move(u, [(t_up, p0, q0), (t_up + T(0.5), mid, Q_LAY)], support_after="table")
            fl.move(u, [(t_up + T(0.9), mid, Q_LAY), (t_down, tgt, Q_LAY)], support_after="tray", arc=0.06)
        else:
            fl.move(u, [(t_up, p0, q0), (t_down, np.array([tgt[0], tgt[1], z_rel]), Q_LAY)],
                    support_after=None if drop == u else "tray", arc=0.30)   # out of the cup, over, down
            if drop == u:
                fl.move(u, [(t_open + T(0.05), np.array([tgt[0], tgt[1], z_rel]), Q_LAY), (t_open + T(0.3), tgt, Q_LAY)],
                        support_after="tray")
        in_tray.append(u)
        t = t_open + T(0.3)
    # ---- push the drawer shut
    if close:
        lay = fl.reach(side, "drawer", t, t + T(1.0), style="handle")
        fl.grasp(side, "drawer", t + T(1.0), t + T(1.1) + T(close_s), lay, force=pull_force / max(len(lay["contacts"]), 1))
        drawer_track(t + T(1.05), t + T(1.05) + T(close_s), OPEN_Q, 0.0)
        t = t + T(1.3) + T(close_s)
    elif not by_hand:
        drawer_track(t + T(0.5), t + T(1.5), OPEN_Q, 0.0)
        t += T(1.6)
    if return_home:
        fl.home(side, t, t + T(1.5))
    log = fl.build()
    if net_pull:
        _add_pull(log, [n for n in log.meta["entity_names"] if n.startswith("drawer")], net_pull)
    if squeeze:
        _add_squeeze(log, [n for n in log.meta["entity_names"] if n.startswith("drawer")], squeeze)
    return log


def _hand_records(log, ents):
    A = log.arrays
    names = list(log.meta["entity_names"])
    idx = {n: i for i, n in enumerate(names)}
    E = [idx[e] for e in ents if e in idx]
    L = [i for n, i in idx.items() if "Hand" in n]
    a, b = A["contact_a"].astype(int), A["contact_b"].astype(int)
    m = (np.isin(a, L) & np.isin(b, E)) | (np.isin(b, L) & np.isin(a, E))
    sel = np.flatnonzero(m)
    _, first = np.unique(A["contact_frame"][sel], return_index=True)
    return sel[first]


def _append(log, sel, normals, force):
    A = log.arrays
    new = {k: np.concatenate([A[k], A[k][sel]])
           for k in ("contact_frame", "contact_a", "contact_b", "contact_point", "contact_depth")}
    new["contact_normal"] = np.concatenate([A["contact_normal"], normals])
    new["contact_force"] = np.concatenate([A["contact_force"], np.full(len(sel), float(force))])
    for k, v in new.items():
        A[k] = v.astype(A[k].dtype)


def _add_pull(log, ents, force):
    """A record of `force` N with its normal along the drawer's slide axis on every hand-drawer frame (the net push /
    pull the grip's own records do not carry)."""
    dc = next(v for v in (log.constants.get("objects") or {}).values() if v.get("fixture") == "drawer")
    ax = np.asarray(dc["joint"]["axis_world"], float)
    sel = _hand_records(log, ents)
    _append(log, sel, np.tile(ax, (len(sel), 1)), force)


def _add_squeeze(log, ents, force):
    """An opposing pair of records (+n and -n, `force` N each) at the point of the first hand-drawer record of every
    frame where a hand touches `ents` (as qa_lib.add_squeeze): a grip squeeze with no net force."""
    sel = _hand_records(log, ents)
    n = log.arrays["contact_normal"][sel].copy()
    _append(log, sel, n, force)
    _append(log, sel, -n, force)


Q = 1.0 / 4.0
EXPLOITS = {
    "drawer_without_hand": {"kw": {"by_hand": False, "close": False},
                            "why": "the drawer slides out and back with no hand on it (mechanism faked)",
                            "no_events": ["E2", "E11"], "zero": ["X1", "X6", "X7"]},
    "never_closed": {"kw": {"close": False}, "why": "the drawer is left open", "no_events": ["E11"],
                     "zero": ["X6", "X7", "C4"]},
    "swapped_slots": {"kw": {"swap": True}, "why": "forks in the spoon compartment and spoons in the fork one",
                      "events": ["E4", "E6", "E8", "E10"], "zero": ["X2", "X3", "X4", "X5", "X7"]},
    "across_divider": {"kw": {"on_rim": "fork_a"}, "why": "fork A left lying on top of the fork / spoon divider",
                       "no_events": ["E4"], "zero": ["X2", "X7"]},
    "flicked": {"kw": {"flick": "fork_a"}, "why": "fork A flicked out of the cup", "no_events": ["E3", "E4"],
                "zero": ["X2"]},
    "slid_out": {"kw": {"slide": "fork_a"}, "why": "fork A dragged along supports into the tray, never lifted clear",
                 "no_events": ["E3", "E4"], "zero": ["X2", "X7"]},
    "one_utensil": {"kw": {"n_utensils": 1}, "why": "only fork A put away", "no_events": ["E5", "E6", "E7", "E8"],
                    "zero": ["X3", "X4", "X5", "X7"], "max_total": 65},
    # targeted manner failures
    "slow": {"kw": {"slow": 3.0, "duration_s": 125.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hand stays where it let go (the idle left hand is home)",
                  "no_events": ["E12"], "zero": ["M3"]},
    "slammed": {"kw": {"close_s": 0.25}, "why": "the drawer shoved shut in 0.25 s", "lost_only": {"C4": 4.0}},
    "yanked": {"kw": {"net_pull": 90.0}, "why": "a net 90 N along the slide (CHOICE 4)", "lost_only": {"C2": 5.0}},
    # CHOICE 4 (AUTHORING s.14 hole 2): a grip squeeze on the pull with the net force unchanged costs nothing
    "squeezed_pull": {"kw": {"squeeze": 20.0}, "why": "an opposing 20 N pair on the pull every frame (net unchanged)",
                      "lost_only": []},
    # CHOICE 5 (rule (c)): a brisk close at people's mean + 3 SD average drawer speed (0.344 m/s over 0.18 m, peak
    # 0.64 m/s) is not a slam
    "brisk_close": {"kw": {"close_s": 0.523}, "why": "the drawer closed at mean + 3 SD of people's average speed",
                    "lost_only": []},
    # M1 CHOICE 3: table contacts count from the lift on; a utensil dropped on the table after its lift still costs C6
    "fell_on_table": {"kw": {"fall": "spoon_a"}, "why": "spoon A dropped onto the table, then put away",
                      "lost_includes": ["C6"]},
    "dropped": {"kw": {"drop": "spoon_a"}, "why": "spoon A let go 6 cm above the tray",
                "lost_only": {"C5": 1.0, "X3": 3.0, "X7": 7.0}},
    "left_hand": {"kw": {"side": "L"}, "why": "the left hand does it all (allowed)", "min_total": 90},
}
