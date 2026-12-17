"""close_curtains synthetic logs (no simulator): panels as vertex key shapes on the task's REAL panel mesh (since
2026-11-16: the a38_curtain_panel builder's own constants, faces and landmarks, built from task.yaml; was a 16 x 33
grid), bunched with deep pleats -> drawn across with shallow pleats (a38_curtain.panel_vertices, pure geometry), hands
gathering the leading edges in the builder's pinch zone near the top (~25 cm under the rod). Geometry only
(cloth_fakes.ClothLog), not physics."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent


from hoigenbench.sim.objects.a38_curtain import build_curtain_panel, panel_material, panel_vertices  # noqa: E402
from hoigenbench.sim.objects.base import BuildContext  # noqa: E402
from hoigenbench.taskkit import cloth_fakes as CF  # noqa: E402
NAMES = {"L": "curtain_l", "R": "curtain_r"}


@lru_cache(maxsize=1)
def _spec() -> dict:
    return yaml.safe_load((HERE / "task.yaml").read_text())


def _item(name: str) -> dict:
    return next(o for o in _spec()["scene"]["objects"] if o["name"] == name)


@lru_cache(maxsize=4)
def _panel(side: str):
    it = _item(NAMES[side])
    pos = np.asarray(it["pos"], float)
    mat = panel_material(NAMES[side], it["params"], pos)
    parts = build_curtain_panel(NAMES[side], it["params"], BuildContext(pos=pos))
    return it, pos, mat, parts.constants[NAMES[side]]


def _rod() -> dict:
    return _item("rod")["params"]


def lead_idx(side: str) -> list[int]:
    return [int(k) for k in _panel(side)[3]["landmarks"]["lead"]]


def grip_vertex(side: str) -> int:
    """The lead-edge vertex nearest the centre of the builder's pinch zone (pinch_drop under the rod)."""
    it, pos, mat, C = _panel(side)
    lead = np.asarray(lead_idx(side))
    want = float(it["params"]["pinch_drop"]) - float(it["params"].get("hem_drop", 0.02))
    return int(lead[np.argmin(np.abs(mat["v"][lead] - want))])


LEAD = {"L": None, "R": None}           # filled lazily (kept for older imports)


def constants():
    r = _rod()
    x0, x1, z0, z1 = r["window"]
    obj = {NAMES[s]: _panel(s)[3] for s in ("L", "R")}
    return {"task": "close_curtains",
            "window": {"polygon_xz": [[x0, z0], [x1, z0], [x1, z1], [x0, z1]], "wall_y": r["wall_y"],
                       "centre_x": r["centre_x"]},
            "rod": {"entity": "rod"}, "objects": obj}


def panel(side: str, x_lead: float) -> np.ndarray:
    it, pos, mat, _ = _panel(side)
    return panel_vertices(it["params"], pos, mat["u"], mat["v"], lead_x=x_lead)


def _log(dur):
    return CF.ClothLog(dur, constants(), "standing", entities=["curtain_l", "curtain_r", "rod"], supports={"floor": 0.0})


def null_log(duration_s: float = 15.0):
    fl = _log(duration_s)
    fl.cloth_set("curtain_l", np.repeat(panel("L", -0.45)[None], fl.T, 0))
    fl.cloth_set("curtain_r", np.repeat(panel("R", 0.45)[None], fl.T, 0))
    return fl.build()


def success_log(*, one_panel: bool = False, short: bool = False, push: bool = False, teleport: bool = False,
                grab_then_push: bool = False, limp_on_body: bool = False,
                one_hand: bool = False, pull: float = 2.0, slow: float = 1.0, no_return: bool = False, hold_on: bool = False,
                duration_s: float | None = None):
    s = float(slow)
    T = lambda x: x * s                                       # noqa: E731
    dur = duration_s or T(14.0 if one_hand else 11.0)
    fl = _log(dur)
    end = 0.10 if short else 0.0
    kL = [(0, panel("L", -0.45)), (T(2.5), panel("L", -0.45)), (T(5.5), panel("L", -end)), (dur, panel("L", -end))]
    kR = [(0, panel("R", 0.45)), (T(2.5), panel("R", 0.45)), (T(5.5), panel("R", end)), (dur, panel("R", end))]
    if one_panel:
        kR = [(0, panel("R", 0.45)), (dur, panel("R", 0.45))]
    if one_hand:
        kR = [(0, panel("R", 0.45)), (T(6.5), panel("R", 0.45)), (T(9.0), panel("R", end)), (dur, panel("R", end))]
    fl.cloth_keys("curtain_l", kL)
    fl.cloth_keys("curtain_r", kR)
    if teleport:
        fl.hand_keys("R", [(0, None), (T(2.0), [0.2, 0.0, 1.1]), (T(6.0), None)])
        return fl.build()

    def vtx(name, k, t):
        return fl.vertex(name, k)[min(int(round(t * fl.hz)), fl.T - 1)]

    gL = grip_vertex("L")
    gR = grip_vertex("R")
    og = np.array([0.0, 0.12, -0.01])
    if one_hand:
        rk = [(0, None), (T(2.4), vtx("curtain_l", gL, T(2.5)) - og), (T(5.5), vtx("curtain_l", gL, T(5.5)) - og),
              (T(6.4), vtx("curtain_r", gR, T(6.5)) - og), (T(9.0), vtx("curtain_r", gR, T(9.0)) - og)]
        if not no_return:
            rk += [(T(11.0), None)]
        fl.hand_keys("R", rk)
        fl.gather("R", "curtain_l", T(2.5), T(5.5), vertex=gL, move_hand=False, force=pull)
        fl.gather("R", "curtain_r", T(6.5), T(9.0), vertex=gR, move_hand=False, force=pull)
        return fl.build()
    for hand, name, g in (("L", "curtain_l", gL), ("R", "curtain_r", gR)):
        if one_panel and hand == "R":
            continue
        k = [(0, None), (T(2.4), vtx(name, g, T(2.5)) - og), (T(5.5), vtx(name, g, T(5.5)) - og)]
        if not (no_return or hold_on):
            k += [(T(7.5), None)]
        fl.hand_keys(hand, k)
        if grab_then_push:                         # a 0.3 s grasp, then an open-hand push the rest of the way
            fl.gather(hand, name, T(2.5), T(2.8), vertex=g, move_hand=False, force=pull)
            fr = fl.fr(T(2.85), T(5.5))
            fl.contact(f"{'Right' if hand == 'R' else 'Left'}Hand", name, fr, fl.vertex(name, g)[fr], [0, 1.0, 0], 3.0)
        elif push:
            fr = fl.fr(T(2.5), T(5.5))
            fl.contact(f"{'Right' if hand == 'R' else 'Left'}Hand", name, fr, fl.vertex(name, g)[fr], [0, 1.0, 0], 3.0)
        else:                                      # hold_on (hole 9): the hands keep the leads to the end
            fl.gather(hand, name, T(2.5), (dur - 0.05) if hold_on else T(5.5), vertex=g, move_hand=False, force=pull)
        if limp_on_body:                # hole 11: the raised arm and the head brush the hanging panel while pulling
            fr = fl.fr(T(2.6), T(5.4))
            side = "Right" if hand == "R" else "Left"
            for link in (f"{side}ForeArm", f"{side}Arm", "Head"):
                fl.contact(link, name, fr, fl.vertex(name, g)[fr] - [0, 0.02, 0.25], [0, 1.0, 0], 1.0)
    return fl.build()


EXPLOITS = {
    "one_panel": {"kw": {"one_panel": True}, "no_events": ["E3", "E5", "E6"], "zero": ["X2", "X3", "C5"],
                  "why": "only the left panel is closed"},
    "stops_short": {"kw": {"short": True}, "no_events": ["E4", "E5", "E6"], "zero": ["X1", "X2", "X3"],
                    "why": "both panels stop 10 cm short of the middle"},
    "push_no_grasp": {"kw": {"push": True}, "no_events": ["E2", "E3", "E4", "E5", "E6"], "max_total": 3.0,
                      "why": "the panels are pushed with open hands, never grasped"},
    "grab_then_push": {"kw": {"grab_then_push": True}, "no_events": ["E4", "E5", "E6"], "zero": ["X1", "X2", "X3", "C2"],
                       "why": "a 0.3 s grasp of each panel, then an open-hand push"},
    "teleport": {"kw": {"teleport": True}, "no_events": ["E2", "E3", "E4", "E5", "E6"], "max_total": 3.0,
                 "why": "the panels close with no hand on them"},
    "one_hand": {"kw": {"one_hand": True}, "lost_only": ["C5"], "why": "one hand closes both panels in turn"},
    "hard_pull": {"kw": {"pull": 10.0}, "lost_only": ["C2"], "why": "pulls with ~80 N"},
    "slow": {"kw": {"slow": 3.0}, "lost_only": ["M3"], "why": "3x slower"},
    "panel_against_body": {"kw": {"limp_on_body": True}, "min_total": 99,
                           "why": "AUTHORING 14 hole 11: the raised forearm, upper arm and head brush the hanging panels "
                                  "at 1 N while pulling (allowed)"},
    "never_let_go": {"kw": {"hold_on": True}, "no_events": ["E7"], "zero": ["X3", "C4"], "max_total": 70,
                     "why": "AUTHORING 14 hole 9: both hands keep pinching the leads to the end (82.0 before, X3 15)"},
    "no_return": {"kw": {"no_return": True}, "lost_only": ["M6", "M1", "M2", "M4", "C3"], "why": "hands stay up"},
}
