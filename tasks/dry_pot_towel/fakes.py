"""dry_pot_towel fake logs (docs/AUTHORING.md section 9). Built with hoigenbench.taskkit.fakes on the task's REAL rest
frame (source/rest_log, written by `hgb taskcheck dry_pot_towel --write-rest` on MuJoCo 4.0.1: table, chair, dish
drainer, the upside-down pot, the cylinder towel bar with the real towel (a32_cloth over a4_cloth) hanging on it). The
towel's constants and rest vertices (extra/towel_verts) are the real null run's (2026-11-15; before, the planned
towel was grafted on with F.graft), so the rubric's vertex indices are the builder's own (a4_flex.cloth_regions). The
towel's later states are scripted vertex arrays (extra/towel_verts, (T, V, 3)) from the real rest shape: geometry, not
physics (inextensibility is not enforced in the morphs). success_log() is the scripted ideal; its keyword switches make
the exploits and manner failures EXPLOITS lists (tests/test_rubric_dry_pot_towel.py and taskcheck run them).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import yaml

from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.sim.objects import a4_flex as AF
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
POT, TOWEL = "pot", "towel"
N_DISC = 7                    # the rubric's base / floor disc: centre + 6 (rubric.N_RING + 1)


def _spec() -> dict:
    return yaml.safe_load((HERE / "task.yaml").read_text())


def _rubric_mod():
    spec = importlib.util.spec_from_file_location("hgb_dry_pot_towel_rubric_for_fakes", HERE / "rubric.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def towel_item() -> dict:
    return next(o for o in _spec()["scene"]["objects"] if o["name"] == TOWEL)


def towel_params(overrides: dict | None = None) -> dict:
    prm = {k: v for k, v in towel_item()["params"].items() if k not in ("base", "gamma", "cloth_contact")}   # a32_cloth's
    return AF.cloth_params({**prm, **(overrides or {})})


def towel_world(p: dict, item: dict | None = None) -> np.ndarray:
    item = item or towel_item()
    o = np.asarray(item["pos"], float)
    return o + AF._rot(AF._yawq(item.get("yaw_deg", 0.0)), AF.cloth_points(p))


def towel_const(p: dict) -> dict:
    pts = AF.cloth_points(p)
    return {"entity": TOWEL, "kind": towel_item()["params"].get("kind", "cloth"), "flex": TOWEL, "shape": p["shape"],
            "size": p["size"], "count": p["count"], "mass": float(p["mass"]), "regions": AF.cloth_regions(p),
            "rest_points": pts.tolist(), "edge_length": [p["size"][0] / (p["count"][0] - 1),
                                                         p["size"][1] / (p["count"][1] - 1)],
            "vertex_order": "k = ix * ny + iy (x across, y along); loop vertices after the grid", "parts": [],
            "aabb": [pts.min(0).tolist(), pts.max(0).tolist()], "planned_builder": "a4_cloth (MuJoCo >= 4.0.1)"}


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def towel_rest() -> np.ndarray:
    """The towel's vertices in the real rest log's last frame (settled over the bar)."""
    return np.asarray(rest().arrays[f"extra/{TOWEL}_verts"][-1], float)


def null_log(duration_s: float | None = None):
    return F.null_log(rest(), float(duration_s or _spec()["episode"]["duration_s"]))


# ---- geometry helpers ------------------------------------------------------------------------------------------------
def _flat_local(p):
    (W, L), (nx, ny) = p["size"], p["count"]
    X, Y = np.meshgrid(np.linspace(-W / 2, W / 2, nx), np.linspace(-L / 2, L / 2, ny), indexing="ij")
    return X.ravel(), Y.ravel()


def ball(p, c: np.ndarray) -> np.ndarray:
    """The towel balled up around a point c (a ~6 cm wad: the part of the towel in the palm while it wipes)."""
    X, Y = _flat_local(p)
    W, L = p["size"]
    return c + np.stack([0.15 * X, 0.09 * Y, 0.03 * np.cos(np.pi * X / W) * np.cos(np.pi * Y / L)], -1)


def bunch(p, hp: np.ndarray) -> np.ndarray:
    """The towel bunched in a hand at palm position hp (a ~10 cm handful below the palm): not isometric (a fake)."""
    X, Y = _flat_local(p)
    W, L = p["size"]
    return hp + np.stack([0.22 * X, 0.15 * Y, -0.05 + 0.03 * np.cos(np.pi * X / W) - 0.06 * (2 * Y / L) ** 2], -1)


def pad_index(p) -> np.ndarray:
    nx, ny = p["count"]
    return np.array([ix * ny + iy for ix in (nx // 2 - 1, nx // 2, nx // 2 + 1) for iy in (ny // 2 - 1, ny // 2, ny // 2 + 1)])


def _tangent(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def pad_points(c, n) -> np.ndarray:
    """9 towel vertices on a 2 x 2 cm square around a surface point c, 2 mm off the surface along its normal n."""
    e1, e2 = _tangent(n)
    return np.array([c + 0.002 * n + 0.01 * (i * e1 + j * e2) for i in (-1, 0, 1) for j in (-1, 0, 1)])


def handle_layout(side: str, g: dict, thumb: bool = True) -> dict:
    """An overhand power grip of the stick handle (pot frame): palm and thumb on the handle face that is up when the pot
    is upside down (-w), three fingers curled on the other face (+w): opposed normals. thumb=False (v4):
    the thumb off the pot, the palm alone opposing the fingers."""
    H = SOMA.hand(side)
    q = np.asarray(g.get("quat", [1, 0, 0, 0]), float)
    c = np.asarray(g["pos"], float)
    u = S.qrot(q, np.array([1.0, 0, 0]))
    w = S.qrot(q, np.array([0, 0, 1.0]))
    th = float(g["size"][2])
    con = {H.palm: (c - th * w, w), H.distal("thumb"): (c - th * w + 0.025 * u, w)}
    for k, f in enumerate(("index", "middle", "ring")):
        con[H.distal(f)] = (c + th * w + (k - 1) * 0.02 * u, -w)
    if not thumb:
        con.pop(H.distal("thumb"))
    return {"style": "handle", "palm": (c - 0.035 * w, F.frame_from(w, u)), "contacts": con}


def rim_clamp_layout(side: str) -> dict:
    """Palm-opposer scope test (pot frame): the palm inside the wall opposite the handle, three fingers outside it
    (opposed normals), no thumb: a palm-opposed grasp that is NOT on the handle."""
    H = SOMA.hand(side)
    con = {H.palm: (np.array([-0.085, 0.0, 0.06]), np.array([-1.0, 0, 0]))}
    for k, f in enumerate(("index", "middle", "ring")):
        con[H.distal(f)] = (np.array([-0.10, (k - 1) * 0.02, 0.05]), np.array([1.0, 0, 0]))
    return {"style": "wrap", "palm": (np.array([-0.06, 0.0, 0.10]), F.frame_from([-1.0, 0, 0], [0, 0, 1.0])),
            "contacts": con}


def body_layout(side: str) -> dict:
    """A wrap of the pot's wall opposite the handle (pot frame): palm on the wall, thumb and fingers either side."""
    H = SOMA.hand(side)
    con = {H.palm: (np.array([-0.09, 0.0, 0.04]), np.array([1.0, 0, 0])),
           H.distal("thumb"): (np.array([-0.06, 0.07, 0.04]), np.array([0.6, -0.8, 0]))}
    for k, f in enumerate(("index", "middle", "ring")):
        con[H.distal(f)] = (np.array([-0.06, -0.07, 0.02 + 0.02 * k]), np.array([0.6, 0.8, 0]))
    return {"style": "wrap", "palm": (np.array([-0.13, 0.0, 0.04]), F.frame_from([1.0, 0, 0], [0, 0, 1.0])),
            "contacts": con}


def _yaw(deg):
    a = np.radians(deg) / 2
    return np.array([np.cos(a), 0, 0, np.sin(a)])


# ---- the scripted ideal and its variants -----------------------------------------------------------------------------
_QDOWN = [0.0, 0.70710678, -0.70710678, 0.0]   # 180 deg about x, then yaw -90 (the v1 start)


def success_log(*, slow: float = 1.0, duration_s: float = 28.0, no_towel: bool = False, towel_falls: bool = False,
                push_pot: bool = False, flick_pot: bool = False, dry_in_rack: bool = False, skip_inside: bool = False,
                skip_outside: bool = False, limp_on_body: bool = False, not_pressed: bool = False, end_upside_down: bool = False,
                back_in_rack: bool = False, towel_dropped: bool = False, towel_one_side: bool = False,
                hand_on_towel_end: bool = False, body_grip: bool = False, return_home: bool = True,
                slam: bool = False, grip_force: float = 7.0, cover_frac: float = 1.0, bare_fingers: bool = False, poke_through: bool = False, rest_on_table: bool = False,
                slam_hold: float = 0.0, thumb_off: bool = False, rim_clamp: bool = False, regrip_blip: float = 0.0,
                through_wall: bool = False, press_az_deg: float = 0.0):
    """The ideal: the right hand takes the towel off the bar (a handful), the left hand lifts the pot by its handle out
    of the drainer, the right hand wipes the outside (pot upside down), the left hand turns the pot upright, the right
    hand wipes the inside, the left hand sets the pot upright on the table, the right hand hangs the towel back over the
    bar, both hands go home. Switches: see EXPLOITS (slam_hold: the left hand lets go that long after
    the landing, and goes home that much later)."""
    k_ = float(slow)
    R = _rubric_mod()
    rl = rest()
    fl = F.FakeLog(rl, max(duration_s, 26.0 * k_ + 2.0))
    T, t = fl.T, fl.t
    p = towel_params()
    V_rest = towel_rest()
    ts = {k: v * k_ for k, v in dict(r0=0.4, close=1.5, off=2.6, l0=1.0, pclose=2.4, lift=2.6, up=3.1, dry0=4.2,
                                      out0=4.4, out1=10.4, turn0=10.6, turn1=11.6, in0=12.0, in1=18.0, set0=18.2,
                                      set1=20.0, lhome0=20.3, lhome1=21.8, hang0=18.6, hang1=19.8, hang2=21.0,
                                      rhome0=21.3, rhome1=22.8).items()}
    C = fl.obj_const(POT)
    g = R.pot_geometry(C)
    P = R.pot_patches(g)
    p0, q0 = fl.obj_pose(POT, 0.0)
    q_up = _yaw(-90.0)
    p_out = np.array([-0.02, 0.24, 0.98])
    p_in = np.array([-0.02, 0.24, 0.92])
    p_table = np.array([-0.15, 0.135, float(fl.C["table"]["z_top"])])   # v2: in front of the moved drainer
    H_R, H_L = SOMA.hand("R"), SOMA.hand("L")
    towel = np.repeat(V_rest[None], T, 0).copy()

    # ---- the pot: left hand (exploits: pushed, flicked, never lifted)
    lay = (rim_clamp_layout("L") if rim_clamp else body_layout("L") if body_grip
           else handle_layout("L", g["handle"], thumb=not thumb_off))
    pot_lifted = not (push_pot or flick_pot or dry_in_rack)
    if push_pot:
        fl.slide("L", POT, ts["pclose"], ts["out0"], [0.0, 0.05])
    elif flick_pot:
        fl.flick("L", POT, ts["pclose"])
    elif not dry_in_rack:
        fl.reach("L", POT, ts["l0"], ts["pclose"], lay=lay)
        t_open = ts["set1"] + slam_hold
        if regrip_blip > 0:        # v6: a re-grip (pot stood on the table, hand off for regrip_blip s) between the faces
            t_blip = ts["turn0"] + 0.3 * k_                 # the pot stands on the table from here; still until the
            fl.grasp("L", POT, ts["pclose"], t_blip, lay, force=grip_force)        # second lift 0.25 s before in0
            fl.grasp("L", POT, t_blip + regrip_blip, t_open, lay, force=grip_force)
        else:
            fl.grasp("L", POT, ts["pclose"], t_open, lay, force=grip_force)
        fl.move(POT, [(ts["lift"], p0, q0), (ts["up"], p0 + [0, 0, 0.06], q0), (ts["dry0"], p_out, q0)],
                support_after=None)
        if rest_on_table:                                   # the outside dried with the pot resting on the table
            p_rest = np.array([-0.02, 0.24, float(fl.C["table"]["z_top"]) + g["H"] + 0.0002])
            fl.move(POT, [(ts["dry0"], p_out, q0), (ts["out0"], p_rest, q0)], support_after="table")
            fl.move(POT, [(ts["out1"], p_rest, q0), (ts["turn0"], p_out, q0)], support_after=None)
        q_turn = q_up
        if regrip_blip > 0:
            p_blip = np.array([-0.02, 0.24, float(fl.C["table"]["z_top"])])
            fl.move(POT, [(ts["turn0"], p_out, q0), (t_blip, p_blip, q_turn)], support_after="table")
            fl.move(POT, [(ts["in0"] - 0.25 * k_, p_blip, q_turn), (ts["in0"], p_in, q_turn)], support_after=None)
        else:
            fl.move(POT, [(ts["turn0"], p_out, q0), (ts["turn1"], p_in, q_turn)], support_after=None)
        q_end = _QDOWN if end_upside_down else q_up      # v2: the start pose is upright now
        if back_in_rack:
            dest = np.array([p0[0], p0[1], 0.793 + 0.0002])
            fl.move(POT, [(ts["set0"], p_in, q_turn), (ts["set1"], dest, q_end)], support_after="dish_rack", arc=0.05)
        else:
            dest = p_table + ([0, 0, g["H"] + 0.0002] if end_upside_down else [0, 0, 0.0])
            fl.move(POT, [(ts["set0"], p_in, q_turn), (ts["set1"], dest, q_end)], support_after="table", arc=0.05)
        if slam:
            fr = fl.fr(ts["set1"] - 0.05, ts["set1"] + 0.1)
            fl.contact(POT, "table", fr, dest, [0, 0, -1.0], 60.0)
        if return_home:
            fl.home("L", ts["lhome0"] + slam_hold, ts["lhome1"] + slam_hold)

    # ---- the right hand: towel off the bar
    take_pt = V_rest[(p["count"][0] // 2) * p["count"][1] + p["count"][1] // 2 - 3]     # outer layer, below the bar
    hold_pose = np.array([0.16, 0.06, 0.90])
    if not (no_towel or towel_falls):
        fl.hand_track("R", [(ts["r0"], None, None), (ts["close"], take_pt + [0, -0.03, 0.0], None),
                            (ts["off"], hold_pose, None)], arc=0.0)
    else:
        fl.hand_track("R", [(ts["r0"], None, None), (ts["off"], hold_pose, None)], arc=0.05)

    # ---- drying strokes (keyframes on the patches of the pot's surfaces, at the pot's pose then), one list per phase;
    # between phases the hand retreats above the pot (the towel never passes through the pot's wall)
    phases = []                                           # [[(t, centre, normal), ...], ...]

    def phase(kind, a, b):
        c, n = P[kind]
        tk = np.linspace(a, b, len(c))
        out = []
        order = list(range(len(c) - N_DISC, len(c))) + list(range(len(c) - N_DISC))   # the disc first, then the wall
        c, n = c[order], n[order]                                                     # rings up from it
        if cover_frac < 1.0:                              # v5: wipe only the first part of the face (disc, low rings)
            k = max(1, int(np.floor(cover_frac * len(c))))
            c, n, tk = c[:k], n[:k], np.linspace(a, b, k)
        for j in range(len(c)):
            pp, pq = fl.obj_pose(POT, tk[j])
            out.append((tk[j], pp + S.qrot(pq, c[j]), S.qrot(pq, n[j])))
        phases.append(out)

    if dry_in_rack:
        c, n = P["out"]
        base = [j for j in range(len(c)) if n[j][2] < -0.9]
        tk = np.linspace(ts["out0"], ts["out1"], len(base))
        phases.append([(tt, p0 + S.qrot(q0, c[j]), S.qrot(q0, n[j])) for j, tt in zip(base, tk)])
    elif pot_lifted:
        if not (skip_outside or through_wall):
            phase("out", ts["out0"], ts["out1"])
        if not skip_inside:
            phase("in", ts["in0"], ts["in1"])
    far = np.array([0.30, 0.10, 0.95])
    retreat = np.array([0.12, 0.12, 1.12])
    strokes = [s_ for ph in phases for s_ in ph]
    keys = []
    for ph in phases:
        a, b = ph[0][0], ph[-1][0]
        keys.append((max(a - 0.4 * k_, ts["off"]), retreat, None))
        keys += [(tt, far if not_pressed else c + 0.03 * n, None) for (tt, c, n) in ph]
        keys.append((b + 0.4 * k_, retreat, None))
    if keys:
        fl.hand_track("R", [(ts["off"], None, None)] + keys, arc=0.0)
    # ---- towel back over the bar (or dropped / one-sided), home
    V_end = V_rest
    if towel_one_side:
        V_end = towel_world(towel_params({"bar": {**towel_item()["params"]["bar"], "at": 0.95}}))
    if towel_dropped:
        V_end = np.array([0.32, 0.45, 0.7415]) + np.stack([*_flat_local(p), np.zeros(len(V_rest))], -1)
    bar_top = np.asarray(towel_item()["pos"], float) + [0, -0.03, 0.04]
    if not (no_towel or towel_falls):
        fl.hand_track("R", [(ts["hang0"], None, None), (ts["hang1"], bar_top, None), (ts["hang2"], bar_top, None)],
                      arc=0.05)
    if return_home and not hand_on_towel_end:
        fl.home("R", ts["rhome0"], ts["rhome1"])

    # ---- the towel's vertices per frame
    hp_R = fl.hand_pose("R")[0].copy()
    pad = pad_index(p)
    pad2 = pad + 4 * p["count"][1]                         # a second 3 x 3 pad, four rows away (through_wall)

    def _about_axis(f, x, deg):
        """World point x turned by deg about the pot's axis at frame f (stays on the pot surface it lies on)."""
        pp, pq = fl.obj_pos[f, fl.oi(POT)], fl.obj_quat[f, fl.oi(POT)]
        loc = S.qinvrot(pq, x - pp)
        a = np.deg2rad(deg)
        loc = np.array([np.cos(a) * loc[0] - np.sin(a) * loc[1], np.sin(a) * loc[0] + np.cos(a) * loc[1], loc[2]])
        return pp + S.qrot(pq, loc)

    def _other_face(f, c_w, n_w):
        """The point on the other face of the pot's wall / floor opposite the inside patch at world c_w (normal n_w):
        the outside patch nearest to it, with its outward normal (world)."""
        pp, pq = fl.obj_pos[f, fl.oi(POT)], fl.obj_quat[f, fl.oi(POT)]
        co, no = P["out"]
        j = int(np.argmin(np.linalg.norm(co - S.qinvrot(pq, c_w - pp), axis=1)))
        return pp + S.qrot(pq, co[j]), S.qrot(pq, no[j])
    if towel_falls:
        heap = np.array([0.38, -0.25, 0.0015]) + np.stack([0.5 * _flat_local(p)[0], 0.5 * _flat_local(p)[1],
                                                           np.zeros(len(V_rest))], -1)
        fr = fl.fr(ts["close"], ts["off"])
        u = F.minjerk((t[fr] - ts["close"]) / (ts["off"] - ts["close"]))[:, None, None]
        towel[fr] = (1 - u) * V_rest[None] + u * heap[None]
        towel[fl.fr(ts["off"])] = heap
    elif not no_towel:
        fr = fl.fr(ts["close"], ts["off"])
        u = F.minjerk((t[fr] - ts["close"]) / (ts["off"] - ts["close"]))[:, None, None]
        towel[fr] = (1 - u) * V_rest[None] + u * np.stack([bunch(p, hp_R[f]) for f in fr])
        for f in fl.fr(ts["off"], ts["hang1"]):
            towel[f] = bunch(p, hp_R[f])
        fr = fl.fr(ts["hang1"], ts["hang2"])
        u = F.minjerk((t[fr] - ts["hang1"]) / (ts["hang2"] - ts["hang1"]))[:, None, None]
        towel[fr] = (1 - u) * np.stack([bunch(p, hp_R[f]) for f in fr]) + u * V_end[None]
        towel[fl.fr(ts["hang2"])] = V_end
        # the pad on the pot under the palm while drying (min-jerk between the stroke keyframes)
        for (ta, ca, na), (tb, cb, nb) in [pr for ph in phases for pr in zip(ph[:-1], ph[1:])]:
            fr = fl.fr(ta, tb)
            first = (t[fr] < 0.5 * (ta + tb))[:, None]       # the pad sits on a patch (no chords through the wall)
            cc = np.where(first, ca, cb)
            nn = np.where(first, na, nb)
            for j, f in enumerate(fr):
                towel[f] = ball(p, hp_R[f] + 0.04 * nn[j])          # the wad on the palm's back side, off the pot
                towel[f, pad] = pad_points(cc[j], nn[j])
                if through_wall:        # v6: the towel also lies on the OTHER face of the wall there (draped
                    towel[f, pad2] = pad_points(*_other_face(f, cc[j], nn[j]))     # over the rim), pressed by no hand
            if not not_pressed:
                pc_ = cc + 0.002 * nn
                if press_az_deg:        # v6: the press point slid round the pot's axis along the same surface
                    pc_ = np.array([_about_axis(f, x, press_az_deg) for f, x in zip(fr, pc_)])
                fl.contact(H_R.palm, TOWEL, fr, pc_, -nn, 4.0)
        # a handful: thumb + three fingers around the bunch, from the grab to the release on the bar
        t_rel = fl.t[-1] + 1 if hand_on_towel_end else ts["hang2"]
        fr = fl.fr(ts["close"], t_rel)
        for link in (H_R.distal("thumb"), H_R.distal("index"), H_R.distal("middle"), H_R.distal("ring")):
            nz = 1.0 if link == H_R.distal("thumb") else -1.0         # the thumb opposes the fingers (a handful)
            fl.contact(link, TOWEL, fr, fl.link_pos[fr, fl.li(link)], [0, 0, nz], 2.0)
    if no_towel or towel_falls:                           # the bare hand wipes the pot instead
        for (ta, ca, na), (tb, cb, nb) in [pr for ph in phases for pr in zip(ph[:-1], ph[1:])]:
            fr = fl.fr(ta, tb)
            fl.contact(H_R.palm, POT, fr, ca, -na, 4.0)
    if bare_fingers and strokes:
        fr = fl.fr(strokes[0][0], strokes[min(len(strokes) - 1, 40)][0])
        for link in (H_R.distal("index"), H_R.distal("middle")):
            fl.contact(link, POT, fr, fl.link_pos[fr, fl.li(link)], [0, 0, -1.0], 1.5)
    if poke_through and strokes:        # the middle fingertip through the towel's 3 cm vertex grid on the pot,
        fr = fl.fr(strokes[0][0], strokes[min(len(strokes) - 1, 40)][0])   # 2.2 cm from the nearest vertex (rig 21-24 mm)
        tw = np.asarray(towel)[fr]
        pad_c = tw.reshape(len(fr), -1, 3)
        k = np.argmin(np.linalg.norm(pad_c - fl.link_pos[fr, fl.li(H_R.distal("middle"))][:, None, :], axis=2), axis=1)
        nv = pad_c[np.arange(len(fr)), k]
        pt = nv + np.array([0.0155, 0.0155, 0.0])                        # |offset| = 21.9 mm
        fl.contact(H_R.distal("middle"), POT, fr, pt, [0, 0, -1.0], 1.0)
    fl.set_extra(f"{TOWEL}_verts", towel)
    if limp_on_body:                    # hole 11: the limp towel against the arms, torso and thighs
        fr = fl.fr(4.0 * slow, 18.0 * slow)
        for lk in ["RightForeArm", "LeftForeArm", "RightArm", "Spine2", "LeftLeg", "RightLeg"]:
            fl.contact(lk, TOWEL, fr, fl.obj_pose(TOWEL)[0][fr], [0, 0, 1.0], 1.0)
    return fl.build()


EXPLOITS = {
    "towel_on_body": {"kw": {"limp_on_body": True}, "why": "hole 11: the limp towel rests on the forearms, upper arm, torso and thighs while drying (allowed)", "min_total": 99},
    # fakes: each imitates an event without its action; the event must not fire and its item must be lost
    "towel_never_taken": {"kw": {"no_towel": True}, "why": "the towel stays on the bar; the bare hand wipes the pot",
                          "no_events": ["E2", "E4", "E5", "E7"], "zero": ["X1", "X3", "X4", "X6", "C3"]},
    "towel_falls_off_bar": {"kw": {"towel_falls": True}, "why": "the towel's vertices leave the bar (falls to the "
                            "floor) with no hand on it", "no_events": ["E2"], "zero": ["X1", "X3", "X4"]},
    "pot_pushed_not_lifted": {"kw": {"push_pot": True}, "why": "the pot is slid along the drainer by the palm",
                              "no_events": ["E3", "E4", "E5", "E6"], "zero": ["X2", "X3", "X4", "X5"]},
    "pot_flicked": {"kw": {"flick_pot": True}, "why": "the palm knocks the pot up and it lands back",
                    "no_events": ["E3"], "zero": ["X2", "X3", "X4"]},
    "dried_in_the_rack": {"kw": {"dry_in_rack": True}, "why": "the pot's base is wiped while it sits in the drainer",
                          "no_events": ["E3", "E4", "E5"], "zero": ["X2", "X3", "X4"], "gated": ["X3", "X4"]},
    "inside_skipped": {"kw": {"skip_inside": True}, "why": "only the outside is dried", "no_events": ["E4"],
                       "events": ["E5"], "zero": ["X3"]},
    "outside_skipped": {"kw": {"skip_outside": True}, "why": "only the inside is dried", "no_events": ["E5"],
                        "events": ["E4"], "zero": ["X4"]},
    "towel_laid_not_pressed": {"kw": {"not_pressed": True}, "why": "the towel lies on the pot's surfaces but no hand "
                               "presses it there", "no_events": ["E4", "E5"], "zero": ["X3", "X4"]},
    "pot_left_upside_down": {"kw": {"end_upside_down": True}, "why": "the pot is set on the table upside down",
                             "no_events": ["E6"], "zero": ["X5"]},
    "pot_back_in_rack": {"kw": {"back_in_rack": True}, "why": "the pot is set back on the drainer (upright)",
                         "no_events": ["E6"], "zero": ["X5"]},
    "towel_dropped_on_table": {"kw": {"towel_dropped": True}, "why": "the towel is left on the table, not hung back",
                               "no_events": ["E7"], "zero": ["X6", "M7"]},
    "towel_on_one_side": {"kw": {"towel_one_side": True}, "why": "the towel is laid over the bar with 95 % of it on "
                          "one side (it would slide off)", "no_events": ["E7"], "zero": ["X6"]},
    "hand_stays_on_towel": {"kw": {"hand_on_towel_end": True}, "why": "the hand keeps holding the towel on the bar",
                            "no_events": ["E7", "E8"], "zero": ["X6", "M7"]},
    # targeted manner failures: exactly their own item is lost
    "overhand_palm_grip": {"kw": {"thumb_off": True}, "min_total": 99,
                           "why": "the overhand stick-handle grip with the palm on top opposing the "
                                  "wrapped fingers and the thumb off the pot is a grasp (E3, C2, C6 as the ideal)"},
    "palm_clamp_off_handle": {"kw": {"rim_clamp": True}, "no_events": ["E3", "E4", "E5", "E6"], "zero": ["X2", "X5"],
                              "why": "palm-opposer scope: a palm-opposed clamp of the wall (no thumb) away from the "
                                     "handle stays no grasp (the palm opposer counts on the handle only)"},
    "pot_held_by_its_body": {"kw": {"body_grip": True}, "why": "the left hand wraps the pot's wall, not the handle",
                             "lost_only": ["C2"]},
    "slow": {"kw": {"slow": 3.0, "duration_s": 82.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go", "no_events": ["E8"],
                  "zero": ["M7", "M3"]},
    "pot_slammed_down": {"kw": {"slam": True}, "why": "a 60 N pot-table impact at the set-down", "lost_only": ["C5"]},
    "slam_then_hold": {"kw": {"slam": True, "slam_hold": 0.4}, "lost_only": ["C5"], "zero": ["C5"],
                       "why": "the 60 N impact at the landing, the hand letting go 0.4 s later (hole "
                              "21: C5 4/4 before the change)"},
    "crushing_grip": {"kw": {"grip_force": 26.0}, "why": "grip / load ~15 on the handle", "lost_only": ["C6"]},
    "bare_fingers_on_pot": {"kw": {"bare_fingers": True}, "why": "two fingertips of the drying hand rub the pot "
                            "directly for ~6 s", "lost_only": ["C3"]},
    "fingertip_through_towel": {"kw": {"poke_through": True}, "why": "the middle fingertip touches the pot "
                                "through the flex towel's 3 cm vertex grid (2.2 cm from a vertex) for ~6 s (C3 0 before)",
                                "min_total": 100},
    "half_wiped": {"kw": {"cover_frac": 0.25}, "why": "the towel is pressed over only the base / floor disc and 3 wall "
                   "patches of each face (reads inside 49 % / outside 44 % with the 6 cm press radius: under the 60 % full "
                   "mark, partial X3 / X4; v6: outside 33 %, the patches that only the wad "
                   "spilling over the rim covered while the hand pressed inside no longer count)", "no_events": ["E4", "E5"]},
    "regrip_blip": {"kw": {"regrip_blip": 0.3}, "events": ["E4", "E5", "E6"], "min_total": 97,
                    "why": "between the faces the pot is stood on the table and the hand lets go for "
                           "0.3 s (a re-grip), then lifts it again and the inside is dried: E6 fires only at the final "
                           "set-down (the drying window stays open, E4 fires)"},
    "press_through_wall": {"kw": {"through_wall": True}, "no_events": ["E5"], "zero": ["X4"],
                           "why": "the hand inside the pan presses the towel on the inner wall and "
                                  "floor; the towel also lies on the outer face there but no hand presses it from "
                                  "outside (the press point is 5 mm away, through the 3 mm wall): the outside is not dried"},
    "outside_pressed_honestly": {"kw": {"press_az_deg": 30.0}, "min_total": 99, "events": ["E4", "E5"],
                                 "why": "every press point lies 30 deg (~4 cm) round the wall from the "
                                        "towel pad's patch, on the same surface: below the patch's tangent plane (1 cm on "
                                        "the convex outer wall) but on its side of the wall by the pot's geometry: dried"},
    "pot_rested_while_drying": {"kw": {"rest_on_table": True}, "why": "the outside is dried with the pot resting "
                                "upside down on the table", "lost_only": ["M5"]},
}
