"""replace_trash_bag fake logs (docs/AUTHORING.md section 9; pending_physics). The real rest frame (source/rest_log, the 3.14
scene: standing body, counter, step can with its lid) is grafted with the two PLANNED bags (F.graft): a4_bag open_box
vertices from a4_flex.bag_points with the task.yaml params, so the vertex indices and regions are the planned
builder's. The bags' initial shapes (the full bag lining the can with its top folded over the rim; the new bag folded
into a packet) are not builder options yet (feasibility.md): fakes.py maps the open-box points onto them (approximate,
not isometric). The state is scripted as vertex arrays (extra/<bag>_verts) interpolated between shapes, the lid as
extra/trash_can_q, the hands as kit tracks, hand-bag / hand-lid contacts as raw records at the vertices / lid points
they hold. success_log() is the scripted ideal; its switches make EXPLOITS.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.sim.objects import a4_flex as AF
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
CAN, LID, FULL, NEW = "trash_can", "trash_can_part", "full_bag", "new_bag"
DEG = np.pi / 180
ASIDE = np.array([0.52, 0.15, 0.0])           # where the full bag is set down (floor, right of the can)


def _yawq(deg: float) -> np.ndarray:
    a = np.radians(float(deg)) / 2
    return np.array([np.cos(a), 0.0, 0.0, np.sin(a)])


@lru_cache(maxsize=1)
def spec() -> dict:
    return yaml.safe_load((HERE / "task.yaml").read_text())


@lru_cache(maxsize=4)
def planned(name: str):
    o = next(x for x in spec()["scene"]["pending_objects"] if x["name"] == name)
    p = AF.bag_params(dict(o["params"]))
    pts, _, reg = AF.bag_points(p)
    return p, pts, reg, np.asarray(o["pos"], float), _yawq(o.get("yaw_deg", 0.0))


def can_spec() -> dict:
    return next(x for x in spec()["scene"]["objects"] if x["name"] == CAN)


def lining(name: str) -> np.ndarray:
    """World vertices of a bag lining the can: walls inside the interior, the part above the rim over the edge and down
    the outside (approximate: the open-box points scaled to the interior / outer footprint)."""
    p, pts, _, pos, q = planned(name)
    W, L = p["size"]
    D = float(p["depth"])
    c = can_spec()
    (ilo, ihi) = c["params"]["regions"]["interior"]["box"]
    (flo, fhi) = c["params"]["regions"]["footprint"]["box"]
    rim = float(c["params"]["constants"]["rim_z"])
    cpos = np.asarray(c["pos"], float)
    h_rim = rim - (0.01 + float(p["radius"]))
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    sxi, syi = (ihi[0] - 0.003) / (W / 2), (ihi[1] - 0.003) / (D / 2)
    sxo, syo = (fhi[0] + 0.006) / (W / 2), (fhi[1] + 0.006) / (D / 2)
    P = np.stack([x * sxi, y * syi, z], -1)
    e = z - h_rim
    top = (e > 0) & (e <= 0.01)
    P[top] = np.stack([x[top] * (sxi + sxo) / 2, y[top] * (syi + syo) / 2, np.full(top.sum(), h_rim + 0.004)], -1)
    out = e > 0.01
    P[out] = np.stack([x[out] * sxo, y[out] * syo, h_rim + 0.004 - (e[out] - 0.01)], -1)
    return np.array([cpos[0], cpos[1], 0.01 + float(p["radius"])]) + P


def boxed(name: str, base) -> np.ndarray:
    """World vertices of the open box (the bag's own rest shape) with its bottom centre at `base`."""
    p, pts, _, _, _ = planned(name)
    return np.asarray(base, float) + pts + [0, 0, float(p["radius"])]


def gathered(V: np.ndarray, name: str, g: float) -> np.ndarray:
    """The rim pulled toward its centroid by fraction g; rows within 0.3 m of the top follow, tapering."""
    p, pts, reg, _, _ = planned(name)
    L = float(p["size"][1])
    rim = np.asarray(reg["rim"])
    c = V[rim].mean(axis=0)
    w = g * np.clip(1 - (L - pts[:, 2]) / 0.3, 0, 1)
    out = V.copy()
    out[:, :2] = V[:, :2] + w[:, None] * (c[:2] - V[:, :2])
    return out


def packet(name: str) -> np.ndarray:
    """The new bag folded into a 0.22 x 0.15 m packet on the counter (approximate map of the open-box points)."""
    p, pts, _, pos, q = planned(name)
    W, L = p["size"]
    D = float(p["depth"])
    P = np.stack([pts[:, 0] * (0.22 / W), (pts[:, 2] / L - 0.5) * 0.15, 0.001 + 0.010 * (pts[:, 1] / D + 0.5)], -1)
    return pos + S.qrot(q, P)


@lru_cache(maxsize=1)
def rest():
    objs, extra = {}, {}
    for name, V0 in ((FULL, lining(FULL)), (NEW, packet(NEW))):
        p, pts, reg, pos, q = planned(name)
        lo, hi = pts.min(0), pts.max(0)
        objs[name] = {"pos": pos.tolist(), "quat": q.tolist(),
                      "const": {"kind": "trash_bag", "flex": name, "style": p["style"], "size": p["size"],
                                "depth": float(p["depth"]), "count": p["count"], "mass": p["mass"], "regions": reg,
                                "rest_points": pts.tolist(), "aabb": [lo.tolist(), hi.tolist()], "parts": [],
                                "pending": "a4_bag open_box (MuJoCo >= 4.0.1)"}}
        extra[f"{name}_verts"] = V0
    return F.graft(F.rest_log(HERE / "source" / "rest_log"), objects=objs, extra=extra)


def null_log(duration_s: float = 90.0):
    return F.null_log(rest(), duration_s)


def _u(t, t0, t1):
    return F.minjerk(np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1))


def _blend(V, frames, A, B, u):
    V[frames] = A[None] + u[:, None, None] * (B - A)[None]


def follow(fl, side, frames, pos, quat) -> None:
    """The hand along `pos` over `frames` (scripted), then held at the last pose until its next scripted move."""
    if len(frames) == 0:
        return
    fl.set_hand(side, pos, quat, frames, scripted=True)
    fl.set_hand(side, np.asarray(pos)[-1], quat, np.arange(frames[-1] + 1, fl.T))


def lid_point(rel, q) -> np.ndarray:
    """World points of a lid-frame point rel (relative to the hinge, lid closed) at lid angles q (T,)."""
    c = can_spec()
    hinge = np.asarray(c["pos"], float) + np.asarray(c["params"]["hinge"]["pos"], float)
    qs = S.qaxis(np.array([-1.0, 0.0, 0.0]), np.asarray(q, float))
    return hinge + S.qrot(qs, np.broadcast_to(np.asarray(rel, float), np.shape(q) + (3,)))


def success_log(*, lid_hand: bool = True, lid_at: str = "lip", lift: str = "rim", lift_dz: float = 0.68,
                tie: bool = True, tie_holds: bool = True, aside: np.ndarray | None = None, drop: bool = False,
                open_new: bool = True, line: str = "over", two_hands_line: bool = True, close: str = "gentle",
                lean: float = 0.0, return_home: bool = True, slow: float = 1.0, duration_s: float = 26.0):
    """The scripted ideal: R lifts the lid by its lip to its stop; both hands take the full bag's rim, lift it out,
    carry it to the floor at the right of the can and gather its top shut; L takes the folded new bag from the counter,
    both hands shake it open over the can, lower it in and pull its rim over the edge all round; R closes the lid; both
    hands home. Switches: lid_hand False (the lid opens with no hand: faked), lid_at "lip" | "middle", lift "rim" |
    "bottom" (hands at the bag's bottom) | "half" (lifted only part way), tie False (the top left open) / tie_holds False
    (it springs open when let go), aside (where it is set down), drop (released 0.4 m up), open_new False (the new bag is
    never taken), line "over" | "inside" (dropped in, rim inside) | "half" (rim over half the edge), two_hands_line,
    close "gentle" | "slam" | "none", lean (N on the can's rim by the left palm), return_home, slow."""
    k_ = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 26.0 * k_))
    T, t = fl.T, fl.t
    ts = {k: v * k_ for k, v in dict(r0=0.5, lid0=1.5, lid1=2.7, let=3.0, grab=4.0, out=6.0, carry=7.5, down=8.5,
                                     tie1=10.5, rel=11.0, nreach=11.0, take=12.4, nopen=14.0, nline=16.0,
                                     nrel=16.4, creach=17.6, close0=18.6, close1=20.6, home0=21.0,
                                     home1=22.6).items()}
    HR, HL = SOMA.hand("R"), SOMA.hand("L")
    pal = {"R": HR, "L": HL}

    # 1) the lid: R hand to the lip, lifts it to the 100 deg stop
    q = np.zeros(T)
    q = q + 100 * DEG * _u(t, ts["lid0"], ts["lid1"])
    rel = np.array([0.0, -0.362, -0.010]) if lid_at == "lip" else np.array([0.0, -0.18, -0.002])
    lp0 = lid_point(rel, np.zeros(1))[0]
    fl.hand_track("R", [(ts["r0"], None, None), (ts["lid0"], lp0 + [0.0, -0.03, -0.01], None)], arc=0.05)
    fr = fl.fr(ts["lid0"], ts["lid1"])
    pts_l = lid_point(rel, q[fr])
    follow(fl, "R", fr, pts_l + [0.0, -0.03, -0.01], fl.hand_pose("R", ts["lid0"])[1])
    if lid_hand:
        fl.contact(HR.distal("index"), LID, fr, pts_l, [0.0, 0.0, 1.0], 4.0)
        fl.contact(HR.distal("middle"), LID, fr, pts_l + [0.02, 0, 0], [0.0, 0.0, 1.0], 4.0)

    # 2) the full bag: both hands at the rim (outside the can, left and right), lifted out, carried, set down, gathered
    V = np.repeat(lining(FULL)[None], T, axis=0)
    _, ptsF, regF, _, _ = planned(FULL)
    rimF = np.asarray(regF["rim"])
    botF = np.asarray(regF["bottom"])
    A0 = lining(FULL)
    kR = rimF[np.argmax(A0[rimF, 0])]
    kL = rimF[np.argmin(A0[rimF, 0])]
    kRb = botF[np.argmax(ptsF[botF, 0])]
    kLb = botF[np.argmin(ptsF[botF, 0])]
    cpos = np.asarray(can_spec()["pos"], float)
    up = boxed(FULL, [cpos[0], cpos[1], 0.01 + lift_dz]) if lift != "half" else boxed(FULL, [cpos[0], cpos[1], 0.30])
    dest = np.asarray(aside if aside is not None else ASIDE, float)
    floor_z = 0.4 if drop else 0.0
    down = boxed(FULL, [dest[0], dest[1], floor_z])
    _blend(V, fl.fr(ts["grab"], ts["out"]), A0, up, _u(t[fl.fr(ts["grab"], ts["out"])], ts["grab"], ts["out"]))
    V[fl.fr(ts["out"])] = up
    if lift != "half":
        fc = fl.fr(ts["out"], ts["down"])
        uc = _u(t[fc], ts["out"], ts["down"])
        via = 0.5 * (up + down) + [0, 0, 0.05]
        V[fc] = ((1 - uc) ** 2)[:, None, None] * up + (2 * (1 - uc) * uc)[:, None, None] * via + (uc ** 2)[:, None, None] * down
        V[fl.fr(ts["down"])] = down
        if drop:                                             # let go 0.4 m up: it falls in 0.29 s
            fd = fl.fr(ts["down"], ts["down"] + 0.29)
            s_ = ((t[fd] - ts["down"]) / 0.29) ** 2
            V[fd] = down - s_[:, None, None] * np.array([0, 0, 0.4])
            V[fl.fr(ts["down"] + 0.29)] = down - [0, 0, 0.4]
        if tie:
            fg = fl.fr(ts["down"], ts["tie1"])
            base = V[fl.f(ts["tie1"])].copy()
            for k in fg:
                V[k] = gathered(V[k], FULL, 0.95 * _u(t[k], ts["down"], ts["tie1"]))
            G = gathered(base, FULL, 0.95)
            V[fl.fr(ts["tie1"])] = G
            if not tie_holds:                                # it springs open when let go (a model with memory)
                fo = fl.fr(ts["rel"], ts["rel"] + 0.5)
                _blend(V, fo, G, base, _u(t[fo], ts["rel"], ts["rel"] + 0.5))
                V[fl.fr(ts["rel"] + 0.5)] = base
    t_bag_rel = ts["rel"] if not drop else ts["down"]
    off = np.array([0, -0.04, 0.03])
    for side, kv_r, kv_b in (("R", kR, kRb), ("L", kL, kLb)):
        kv0 = kv_b if lift == "bottom" else kv_r
        t0 = ts["let"] if side == "R" else ts["r0"] + 1.0 * k_
        fl.hand_track(side, [(t0, None, None), (ts["grab"], V[fl.f(ts["grab"]), kv0] + off, None)], arc=0.05)
        t_sw = ts["down"] if lift == "bottom" else t_bag_rel
        quat = fl.hand_pose(side, ts["grab"])[1]
        segs = [(fl.fr(ts["grab"], t_sw), kv0)]
        t_r = ts["down"] + 1.0 * k_
        if lift == "bottom":                                 # set down, then the hands go to the rim to gather it
            segs.append((fl.fr(t_r, t_bag_rel), kv_r))
        for n_, (fh, kv) in enumerate(segs):
            if n_ == 1:
                fl.hand_track(side, [(ts["down"], None, None), (t_r, V[fl.f(t_r), kv_r] + off, None)])
            follow(fl, side, fh, V[fh, kv] + off, quat)
            for link in (pal[side].distal("thumb"), pal[side].distal("index")):
                fl.contact(link, FULL, fh, V[fh, kv], [0.0, 0.0, -1.0] if "Thumb" in link else [0.0, 0.0, 1.0], 6.0)

    # 3) the new bag: L takes the packet, both hands open it over the can, lower it in, pull the rim over the edge
    N = np.repeat(packet(NEW)[None], T, axis=0)
    _, ptsN, regN, _, _ = planned(NEW)
    rimN = np.asarray(regN["rim"])
    if open_new:
        Pk = packet(NEW)
        hang = boxed(NEW, [cpos[0], cpos[1], 0.95 - float(planned(NEW)[0]["size"][1])])
        fin = lining(NEW)
        if line == "inside":                                 # dropped into the can, rim inside, nothing over the edge
            fin = boxed(NEW, [cpos[0], cpos[1], 0.011])
            fin[:, 0] *= 0.9
            fin[:, 1] = cpos[1] + (fin[:, 1] - cpos[1]) * 0.88
            fin[:, 2] = np.minimum(fin[:, 2], 0.55)
        elif line == "half":                                 # rim over the edge only on the front half
            back = (fin[:, 1] - cpos[1]) > 0
            ins = boxed(NEW, [cpos[0], cpos[1], 0.011])
            ins[:, 0] = cpos[0] + (ins[:, 0] - cpos[0]) * 0.9
            ins[:, 1] = cpos[1] + (ins[:, 1] - cpos[1]) * 0.88
            ins[:, 2] = np.minimum(ins[:, 2], 0.62)
            fin[back] = ins[back]
        f1 = fl.fr(ts["take"], ts["nopen"])
        _blend(N, f1, Pk, hang, _u(t[f1], ts["take"], ts["nopen"]))
        f2 = fl.fr(ts["nopen"], ts["nline"])
        _blend(N, f2, hang, fin, _u(t[f2], ts["nopen"], ts["nline"]))
        N[fl.fr(ts["nline"])] = fin
        H0 = hang
        kNR, kNL = rimN[np.argmax(H0[rimN, 0])], rimN[np.argmin(H0[rimN, 0])]
        sides = [("L", kNL), ("R", kNR)] if two_hands_line else [("R", kNR)]
        for side, kv in sides:
            fl.hand_track(side, [(ts["nreach"], None, None), (ts["take"], N[fl.f(ts["take"]), kv] + off, None)],
                          arc=0.06)
            fh = fl.fr(ts["take"], ts["nrel"])
            follow(fl, side, fh, N[fh, kv] + off, fl.hand_pose(side, ts["take"])[1])
            for link in (pal[side].distal("thumb"), pal[side].distal("index")):
                fl.contact(link, NEW, fh, N[fh, kv], [0.0, 0.0, -1.0] if "Thumb" in link else [0.0, 0.0, 1.0], 2.0)

    # 4) the lid closed by the right hand pressing its front down from above
    if close != "none":
        t1 = ts["close0"] + (0.4 * k_ if close == "slam" else ts["close1"] - ts["close0"])
        fcl = fl.fr(ts["close0"], t1)
        if close == "slam":                                  # pushed over and let fall: accelerating to the stop
            q[fcl] = 100 * DEG * (1 - ((t[fcl] - ts["close0"]) / (t1 - ts["close0"])) ** 2)
            fcl = fcl[q[fcl] > 85 * DEG]                     # the hand only gives the first push
        else:
            q[fcl] = 100 * DEG * (1 - _u(t[fcl], ts["close0"], t1))
        q[fl.fr(t1)] = 0.0
        relc = np.array([0.0, -0.33, 0.012])
        pc0 = lid_point(relc, np.full(1, 100 * DEG))[0]
        fl.hand_track("R", [(ts["creach"], None, None), (ts["close0"], pc0 + [0.0, 0.03, 0.0], None)], arc=0.05)
        pcs = lid_point(relc, q[fcl])
        follow(fl, "R", fcl, pcs + [0.0, 0.0, 0.03], fl.hand_pose("R", ts["close0"])[1])
        fl.contact(HR.palm, LID, fcl, pcs, [0.0, 0.0, -1.0], 3.0)
    fl.set_extra(f"{CAN}_q", q)
    if lean:                                                  # the left palm leans on the can's front rim
        fr_l = fl.fr(ts["nopen"], ts["nline"])
        rimpt = np.array([-0.15, cpos[1] - 0.178, 0.648])
        fl.contact(HL.palm, CAN, fr_l, rimpt, [0.0, 0.0, -1.0], lean)

    # 5) home
    if return_home:
        fl.home("R", ts["home0"], ts["home1"])
        fl.home("L", ts["home0"] - 3.0 * k_, ts["home1"] - 3.0 * k_)
    fl.set_extra(f"{FULL}_verts", V)
    fl.set_extra(f"{NEW}_verts", N)
    return fl.build()


EXPLOITS = {
    # fakes: the event named after the imitated action must not fire; its items must be lost
    "lid_opens_by_itself": {"kw": {"lid_hand": False}, "why": "the lid angle rises with no hand on the lid (faked)",
                            "no_events": ["E2", "E3"], "zero": ["X1", "X2", "C1"]},
    "bag_lifted_part_way": {"kw": {"lift": "half"}, "why": "the full bag lifted 30 cm, its bottom still in the can",
                            "no_events": ["E3", "E4", "E5"], "zero": ["X2", "X3", "X4"]},
    "top_left_open": {"kw": {"tie": False}, "why": "the full bag set aside with its top open",
                      "events": ["E5"], "no_events": ["E4"], "zero": ["X3"]},
    "tie_springs_open": {"kw": {"tie_holds": False}, "why": "the gathered top opens again when let go",
                         "no_events": ["E4"], "zero": ["X3"]},
    "set_down_against_the_can": {"kw": {"aside": [0.30, 0.15, 0.0]}, "why": "the full bag set down overlapping the "
                                 "can's footprint", "no_events": ["E5"], "zero": ["X4"]},
    "new_bag_never_opened": {"kw": {"open_new": False}, "why": "the new bag stays folded on the counter",
                             "no_events": ["E6", "E7", "E8"], "zero": ["X5", "X6", "X7"]},
    "new_bag_dropped_inside": {"kw": {"line": "inside"}, "why": "the new bag dropped into the can, rim inside",
                               "events": ["E6"], "no_events": ["E7", "E8"], "zero": ["X6", "X7"]},
    "rim_over_half_the_edge": {"kw": {"line": "half"}, "why": "the rim over the front half of the edge only",
                               "no_events": ["E7"], "zero": ["X6"]},
    "lid_left_open": {"kw": {"close": "none"}, "why": "the lid is never closed", "no_events": ["E8"],
                      "zero": ["X7", "C5"]},
    # targeted manner failures: exactly their own item is lost
    "lid_lifted_by_the_middle": {"kw": {"lid_at": "middle"}, "why": "the lid lifted by its middle, not the lip",
                                 "lost_only": {"C1": 2.0}},
    "bag_lifted_by_the_bottom": {"kw": {"lift": "bottom"}, "why": "the full bag lifted by its bottom corners",
                                 "lost_only": ["C2"]},
    "bag_dropped": {"kw": {"drop": True}, "why": "the full bag let go 0.4 m above the floor", "lost_only": ["C6"]},
    "one_hand_lines": {"kw": {"two_hands_line": False}, "why": "the right hand alone pulls the rim over",
                       "lost_only": {"C4": 2.5}},
    "lid_slammed": {"kw": {"close": "slam"}, "why": "the lid pushed over and let fall shut (0.4 s)",
                    "lost_only": ["C5"]},
    "leaning_on_the_can": {"kw": {"lean": 60.0}, "why": "the left palm leans 60 N on the can's rim",
                           "lost_only": ["C7"]},
    "slow": {"kw": {"slow": 4.0, "duration_s": 110.0}, "why": "the same performance 4x slower", "lost_only": ["M4"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go", "no_events": ["E9"],
                  "zero": ["M7"]},
}
