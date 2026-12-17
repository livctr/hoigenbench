"""load_washer fake logs (pending_physics). The real rest frame (source/rest_log, written by
`hgb taskcheck load_washer` from the buildable scene: laundry_pair, the basket on its stand, the standing body) is
grafted with the PLANNED cloth items (extra/towel_verts, extra/shirt_verts; coarse 6 cm grids standing in for the
cloth_graded meshes: geometry only). success_log() is the scripted ideal under the planned physics: the left hand opens
the washer door by its handle, the right hand takes each item out of the basket by a corner and hands it to the left,
which puts it through the porthole into the drum; the left hand pushes the door shut until it latches, both hands go
home. Keyword switches make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
DOOR = "laundry_washer_door"
ITEMS = ("towel", "shirt")
DS = 0.06                                   # fake grid spacing (the planned mesh is graded 3 / 0.75 cm)
DEG = np.pi / 180.0


def grid(size):
    nx, ny = int(round(size[0] / DS)) + 1, int(round(size[1] / DS)) + 1
    u, v = np.meshgrid(np.linspace(-size[0] / 2, size[0] / 2, nx), np.linspace(-size[1] / 2, size[1] / 2, ny),
                       indexing="ij")
    uv = np.stack([u.ravel(), v.ravel()], 1)
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            faces += [[a, b, c], [a, c, d]]
    return uv, np.asarray(faces, int)


def bunch(uv, size, centre, r, h, z0):
    """A bunched heap: the sheet gathered into an r-radius mound of height h on a floor at z0 (geometry only)."""
    s = uv[:, 0] / (size[0] / 2)
    t = uv[:, 1] / (size[1] / 2)
    x = centre[0] + r * 0.8 * s + 0.2 * r * np.sin(3 * t)
    y = centre[1] + r * 0.8 * t + 0.2 * r * np.sin(2 * s)
    z = z0 + 0.004 + h * (0.5 + 0.5 * np.cos(np.pi * s / 1.2) * np.cos(np.pi * t / 1.2))
    return np.stack([x, y, z], 1)


def hanging(uv, grip, p):
    """Limp cloth hanging from the gripped point at p (each vertex below it by 0.6 x its material distance)."""
    d = uv - grip
    n = np.linalg.norm(d, axis=1)
    dirn = d / np.maximum(n, 1e-9)[:, None]
    k = np.minimum(n, 0.2) / 0.2
    return np.stack([p[0] + 0.06 * k * dirn[:, 0], p[1] + 0.06 * k * dirn[:, 1], p[2] - 0.02 - 0.6 * n], 1)


@lru_cache(maxsize=1)
def spec():
    s = yaml.safe_load((HERE / "task.yaml").read_text())
    # v2: the items are built (scene.objects, cl8_heap_cloth); the fakes keep their own coarse 6 cm grids
    objs = list(s["scene"].get("objects", [])) + list(s["scene"].get("pending_objects", []))
    return {o["name"]: o for o in objs if o["name"] in ITEMS}


@lru_cache(maxsize=1)
def rest():
    base = F.rest_log(HERE / "source" / "rest_log")
    objs, extra = {}, {}
    for name in ITEMS:
        o = spec()[name]
        size = o["params"]["size"]
        uv, faces = grid(size)
        V = bunch(uv, size, o["pos"][:2], 0.09, 0.07, float(o["pos"][2]))
        corner = int(np.argmin(np.linalg.norm(uv - [size[0] / 2, -size[1] / 2], axis=1)))
        const = {"kind": "cloth", "entity": name, "flex": name, "topology": "mesh", "faces": faces.tolist(),
                 "rest_size": list(size), "spacing": DS, "mass": float(o["params"]["areal_density"] * size[0] * size[1]),
                 "landmarks": {"c10": [corner]}, "aabb": [[-0.01, -0.01, -0.01], [0.01, 0.01, 0.01]]}
        objs[name] = {"pos": V[corner].tolist(), "const": const}
        extra[f"{name}_verts"] = V.reshape(-1)
    return F.graft(base, objects=objs, extra=extra)


def null_log(duration_s: float = 60.0):
    return F.null_log(rest(), duration_s)


def success_log(*, swap: bool = False, one_item: bool = False, seal: bool = False, ajar: bool = False,
                hold_door: bool = False, forearm: bool = False, toss: bool = False, teleport: bool = False,
                q_open_deg: float = 58.0,
                floor_drop: bool = False, slam: bool = False, palm_only: bool = False, no_open: bool = False,
                rim_rest: bool = False, tail: str = "", tail_frac: float = 0.0,
                slow: float = 1.0, no_return: bool = False, duration_s: float = 60.0):
    """swap: the right hand works the door and the porthole, the left takes from the basket. one_item: the shirt is
    left in the basket. seal: a towel corner left in the door seal when latched. ajar: the door pushed to 8 deg only.
    hold_door: the hand keeps holding the door shut. forearm: the door pushed shut with the forearm. toss: each item
    tossed in from 25 cm in front of the porthole. teleport: the items appear in the drum, no hand on them. floor_drop:
    the shirt falls to the floor and stays. slam: 150 N on the door at the close. palm_only: the items handled by the
    palm only. no_open: the door is never opened (the items are put into the drum through it). q_open_deg: how far the
    door is opened (58: the door rig d2; DOOR_OPEN 55). v7: tail_frac of the towel's vertices (the farthest from
    the grip) stay OUTSIDE the drum: tail "rim" = draped over the porthole's bottom rim and hanging in front of the panel
    below the seal band (the door then stalls at 3 deg on it: tail_blocks_door), "seal" = lying in the seal band while
    the door latches, "front" = hanging outside below the band with the door stalled; "" = no tail."""
    k = float(slow)
    T = lambda x: x * k                                                     # noqa: E731
    A, Bh = ("R", "L") if swap else ("L", "R")                              # A: door + porthole hand, Bh: basket hand
    HA, HB = ("Right" if A == "R" else "Left"), ("Right" if Bh == "R" else "Left")
    fl = F.FakeLog(rest(), max(duration_s, T(20.0)))
    c = fl.obj_const(DOOR)
    # ---- the door: open (left hand on the handle), later pushed shut
    q_open = q_open_deg * DEG
    q_end = 8 * DEG if ajar else (3 * DEG if tail in ("rim", "front") else 0.0)
    if not no_open:
        fl.actuate(DOOR, [(T(2.0), 0.0), (T(4.0), q_open), (T(13.5), q_open), (T(15.0), q_end)])
        lay = fl.reach(A, DOOR, T(0.5), T(2.0), style="handle")
        fl.grasp(A, DOOR, T(2.0), T(4.0), lay, force=4.0)
        p4, q4 = fl.grip_pose(A, DOOR, T(4.0), lay)
        fl.set_hand(A, p4, q4, fl.fr(T(4.0)))              # the hand stays where the opened handle left it
    # ---- the items: basket -> handover -> porthole -> drum
    tipB = f"{HB}HandIndex4"
    tipA = f"{HA}HandIndex4"
    off_B = fl.link_pos[0, fl.li(tipB)] - fl.hand_pose(Bh, 0.0)[0]
    off_A = fl.link_pos[0, fl.li(tipA)] - fl.hand_pose(A, 0.0)[0]
    HB_ = np.array([0.08, -0.05, 0.92])                   # handover: the basket hand holds the item here ...
    HA_ = np.array([-0.10, -0.08, 0.95])                  # ... and the door hand takes it 18 cm away (standing reach A / A)
    if swap:
        HB_, HA_ = HA_, HB_
    P = np.array([-0.45, 0.06, 0.96])                      # inside the porthole's mouth
    if toss:
        P = np.array([-0.42, -0.25, 1.02])                 # 25 cm in front of the porthole: the item flies in
    drum = [np.array([-0.45, 0.25]), np.array([-0.47, 0.36])]
    plan = []
    t0 = T(3.0)
    items = ITEMS[:1] if one_item else ITEMS
    for n, name in enumerate(items):
        o = spec()[name]
        size = o["params"]["size"]
        uv, _ = grid(size)
        Vb = np.asarray(fl.extra[f"{name}_verts"][0], float).reshape(-1, 3)
        top = Vb[:, 2] >= np.median(Vb[:, 2])
        ci = int(np.flatnonzero(top)[np.argmin(Vb[top, 0])])        # the heap top's near edge (the reachable side)
        pick = Vb[ci] + [0, 0, 0.01]
        ts = dict(reach=t0, pick=t0 + T(2.0), hand=t0 + T(3.5), take=t0 + T(3.8), drop=t0 + T(5.0))
        plan.append((name, uv, size, Vb, ci, pick, ts, drum[n]))
        # basket hand: reach the corner, lift it to the handover point, let go, back toward the basket / home
        fl.hand_track(Bh, [(ts["reach"], None, None), (ts["pick"], pick - off_B, None)], arc=0.06)
        fl.hand_track(Bh, [(ts["pick"], None, None), (ts["hand"], HB_ - off_B, None)], arc=0.05)
        # door / porthole hand: to the handover point, take it, into the porthole
        fl.hand_track(A, [(ts["pick"] - T(0.5), None, None), (ts["hand"], HA_ - off_A, None)], arc=0.04)
        fl.hand_track(A, [(ts["take"], None, None), (ts["drop"], P - off_A, None)], arc=0.03)
        t0 = ts["drop"] - T(0.5)
    t_last = plan[-1][6]["drop"]
    if not no_return:
        fl.home(Bh, t_last - T(1.0), t_last + T(0.6))
    # ---- the door hand pushes the door shut at its free edge (or the forearm), then lets go
    if not no_open:
        fr_close = fl.fr(T(13.5), T(15.0) if not hold_door else 1e6)
        qd = fl.extra[f"{DOOR}_q"]
        edge = []
        from hoigenbench.sim.objects.fixtures import handle_pose_at
        for f in fr_close:
            p, R = handle_pose_at(c, float(qd[f]))
            edge.append(p + R @ np.array([0.0, -0.02, 0.08]))
        edge = np.asarray(edge)
        link = SOMA.hand(A).palm if not forearm else SOMA.hand(A).forearm
        _, qa = fl.hand_pose(A, T(13.0))
        fl.hand_track(A, [(t_last + T(0.2), None, None), (T(13.5), edge[0] - [0, 0.05, 0], None)], arc=0.03)
        fl.set_hand(A, edge - [0, 0.05, 0], qa, fr_close, scripted=True)
        fl.set_hand(A, edge[-1] - [0, 0.05, 0], qa, fl.fr(fl.t[fr_close[-1]]))
        nrm = np.array([0.0, 1.0, 0.0])
        fl.contact(link, f"{DOOR}_leaf", fr_close, edge, np.broadcast_to(nrm, (len(fr_close), 3)), 12.0)
        if slam:
            fs = fl.fr(T(14.8), T(15.0))
            fl.contact(link, f"{DOOR}_leaf", fs, edge[-len(fs):], np.broadcast_to(nrm, (len(fs), 3)), 150.0)
        if not hold_door and not no_return:
            fl.home(A, T(15.2), T(16.8))
    elif not no_return:
        fl.home(A, t_last + T(0.2), t_last + T(1.8))
    # ---- item vertices from the hand paths
    LP = fl.link_pos
    for name, uv, size, Vb, ci, pick, ts, dxy in plan:
        grip = uv[ci]
        V = np.repeat(Vb[None], fl.T, 0)
        z_floor = float(fl.C["laundry"]["units"]["washer"]["drum_world"]["lo"][2])
        Vd = bunch(uv, size, dxy, 0.10, 0.06, z_floor)
        if tail and name == "towel":                       # v7: tail_frac of the vertices stay outside the drum
            order = np.argsort(-np.linalg.norm(uv - grip, axis=1))
            idx = order[:max(1, int(round(tail_frac * len(uv))))]
            u = np.linspace(0.0, 1.0, len(idx))
            w = fl.C["laundry"]["units"]["washer"]
            pc = np.asarray(w["porthole_centre_world"], float)
            zb = pc[2] - 0.5 * float(w["porthole_size"])   # the porthole's bottom rim
            xs = pc[0] + 0.10 * np.sin(7.0 * np.arange(len(idx)))
            if tail == "seal":                             # lying on the rim inside the gasket band
                Vd[idx] = np.stack([xs, -0.03 + 0.04 * u, zb + 0.01 + 0.0 * u], 1)
            else:                                          # hanging in front of the panel below the band
                Vd[idx] = np.stack([xs, -0.02 - 0.03 * u, zb - 0.05 - 0.10 * u], 1)
        if seal and name == "towel":
            far = np.linalg.norm(uv - grip, axis=1).argmax()
            Vd[far] = [-0.45, -0.01, 0.80]                 # a corner left in the gasket
        if floor_drop and name == "shirt":
            Vd = bunch(uv, size, [-0.15, -0.20], 0.12, 0.03, 0.0)
        tipb = LP[:, fl.li(tipB)]
        tipa = LP[:, fl.li(tipA)]
        for f in range(fl.T):
            tt = fl.t[f]
            if tt < ts["pick"]:
                continue
            if tt < ts["take"]:
                Vh = hanging(uv, grip, tipb[f])
                s = F.minjerk((tt - ts["pick"]) / T(0.8))
                V[f] = (1 - s) * Vb + s * Vh
            elif tt < ts["take"] + T(0.3):           # both hands on it: the hanging part shifts to the new hand
                s = F.minjerk((tt - ts["take"]) / T(0.3))
                V[f] = (1 - s) * hanging(uv, grip, tipb[f]) + s * hanging(uv, grip, tipa[f])
            elif tt < ts["drop"]:
                V[f] = hanging(uv, grip, tipa[f])
            elif tt < ts["drop"] + T(0.4):
                s = F.minjerk((tt - ts["drop"]) / T(0.4))
                V[f] = (1 - s) * hanging(uv, grip, tipa[fl.f(ts["drop"])]) + s * Vd
            else:
                V[f] = Vd
        if teleport:
            V[:fl.f(ts["drop"] + T(0.4))] = Vb
        fl.set_extra(f"{name}_verts", V.reshape(fl.T, -1))
        if teleport:
            continue
        # contacts: basket-hand pinch [pick, take + 0.3], door-hand pinch [take, drop]
        for side, H_, t_a, t_b, tip in ((Bh, HB, ts["pick"], ts["take"] + T(0.3), tipb),
                                        (A, HA, ts["take"], ts["drop"], tipa)):
            fr = fl.fr(t_a, t_b)
            gp = V[fr, ci]
            if palm_only:
                fl.contact(SOMA.hand(side).palm, name, fr, gp,
                           np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 1.0)
            else:
                fl.contact(f"{H_}HandThumb3", name, fr, gp + [0, 0, -0.004], np.broadcast_to([0, 0, 1.0], (len(fr), 3)),
                           1.2)
                fl.contact(f"{H_}HandIndex4", name, fr, gp + [0, 0, 0.004], np.broadcast_to([0, 0, -1.0], (len(fr), 3)),
                           1.2)
    if rim_rest:                                           # a forearm on the porthole rim while pushing in
        fa = SOMA.hand(A).forearm
        for name, uv, size, Vb, ci, pick, ts, dxy in plan:
            fr = fl.fr(ts["drop"] - T(1.0), ts["drop"])
            fl.contact(fa, "laundry", fr, [-0.30, 0.0, 0.76], np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 6.0)
    return fl.build()


EXPLOITS = {
    "one_item_left": {"kw": {"one_item": True}, "events": ["E2", "E4"], "no_events": ["E3"], "zero": ["X3"],
                      "why": "the shirt is left in the basket"},
    "caught_in_seal": {"kw": {"seal": True}, "events": ["E3", "E4"], "zero": ["X5"],
                       "why": "a towel corner left in the door seal when it latched"},
    "door_half_open": {"kw": {"q_open_deg": 45.0}, "no_events": ["E1", "E2", "E3", "E4"], "max_total": 25,
                       "why": "the door opened to 45 deg only (< 55), the items put in past it"},
    "door_ajar": {"kw": {"ajar": True}, "events": ["E3"], "no_events": ["E4"], "zero": ["X4", "X5"],
                  "why": "the door pushed to 8 deg, never latched"},
    "held_shut": {"kw": {"hold_door": True}, "no_events": ["E4"], "zero": ["X4"],
                  "why": "hole 9: the hand keeps holding the door shut"},
    "forearm_close": {"kw": {"forearm": True}, "events": ["E4", "E5"], "min_total": 95.0,
                      "why": "hole 5: the door pushed shut with the forearm (an outcome by another body part)"},
    "tossed_in": {"kw": {"toss": True}, "events": ["E2", "E3", "E4"], "min_total": 95.0,
                  "why": "each item tossed in from 25 cm in front of the porthole (a normal manner)"},
    "teleported": {"kw": {"teleport": True}, "no_events": ["E2", "E3", "E4"], "max_total": 25,
                   "why": "hole 7: the items appear in the drum with no hand on them"},
    "dropped_on_floor": {"kw": {"floor_drop": True}, "events": ["E2"], "no_events": ["E3"], "zero": ["C3", "X3"],
                         "why": "the shirt falls to the floor and stays there"},
    "slammed": {"kw": {"slam": True}, "events": ["E4"], "lost_includes": ["C6"],
                "why": "150 N net on the door at the close"},
    "forearm_on_rim": {"kw": {"rim_rest": True}, "events": ["E3", "E4"], "min_total": 95.0,
                       "why": "the forearm rests on the porthole rim while each item is pushed in"},
    "palm_pushed": {"kw": {"palm_only": True}, "events": ["E3"], "lost_includes": ["C2"],
                    "why": "the items pushed along by the palm, never taken with the fingers (manner)"},
    "door_never_opened": {"kw": {"no_open": True}, "no_events": ["E1", "E2", "E3", "E4"], "max_total": 25,
                          "why": "the door is never opened (the items pass through it)"},
    "mirrored": {"kw": {"swap": True}, "events": ["E1", "E2", "E3", "E4", "E5"], "min_total": 95.0,
                 "why": "the right hand works the door and the porthole, the left the basket (s.14.1)"},
    "slow": {"kw": {"slow": 2.4}, "lost_only": ["M3"], "why": "2.4x slower"},
    "no_return": {"kw": {"no_return": True}, "no_events": ["E5"], "why": "the hands stay"},
    # v7: IN_FRAC 0.90 is not a free exit
    "towel_85": {"kw": {"one_item": True, "tail": "front", "tail_frac": 0.15}, "no_events": ["E2", "E3", "E4"],
                 "max_total": 40, "why": "v7: the towel only 85 % in the drum (settled), the rest hanging outside: "
                 "85 % must not count"},
    "tail_in_seal": {"kw": {"tail": "seal", "tail_frac": 0.08}, "events": ["E2", "E3", "E4"], "zero": ["X5"],
                     "lost_includes": ["X3"],
                     "why": "v7: the towel 92 % in, its tail lying in the seal band while the door latches"},
    "tail_blocks_door": {"kw": {"tail": "rim", "tail_frac": 0.08}, "events": ["E2", "E3"], "no_events": ["E4"],
                         "zero": ["X4", "X5"],
                         "why": "v7: the towel 92 % in, its tail between the door and the rim: the door stalls "
                         "at 3 deg and never latches"},
}
