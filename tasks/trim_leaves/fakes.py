"""trim_leaves fake logs (pending_physics). The real rest frame (source/rest_log, written by
`hgb taskcheck trim_leaves` from the buildable scene: table, chair, plant_pot, hinged scissors) is grafted with the
PLANNED leaves (F.graft; geometry from task.yaml's pending_objects `leaves`, the planned builder a13_leafy_plant's rest
shape). success_log() is the scripted ideal under the planned cut physics: the right hand takes the scissors (thumb in
one loop, fingers in the other), for each dead leaf the left hand pinches the leaf, the scissors close across its
petiole 8 mm from the stem, the leaf comes away in the left hand and is laid on the table left of the pot; the
scissors are laid back on the table, both hands go home. Keyword switches make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
PLANT, SCI, PART = "plant", "scissors", "scissors_part"
DEG = np.pi / 180


def _spec():
    return yaml.safe_load((HERE / "task.yaml").read_text())


def leaf_model(params: dict) -> dict:
    """Planned a13_leafy_plant rest shape in the POT frame: {leaf_k: const} (node_local, dir_local, sizes, dead)."""
    out = {}
    pet, bl, ms = params["petiole"], params["blade"], params["mass_kg"]
    r_stem = 0.007                                          # plant_pot stem radius (plant_care.POT_DEFAULTS)
    for k in range(int(params["n_leaves"])):
        dead = k in params["dead"]
        az = (params["azimuth0_deg"] + k * params["azimuth_step_deg"]) * DEG
        el = pet["elevation_deg"]["dead" if dead else "healthy"] * DEG
        radial = np.array([np.cos(az), np.sin(az), 0.0])
        d = np.cos(el) * radial + np.array([0, 0, np.sin(el)])
        node = r_stem * radial + np.array([0, 0, params["node_z0"] + k * params["node_dz"]])
        L, bL, bW = pet["length"], bl["length"], bl["width"]
        out[f"leaf_{k}"] = {
            "kind": "leaf", "dead": bool(dead), "plant": PLANT, "node_local": node.round(6).tolist(),
            "dir_local": d.round(6).tolist(), "petiole_len": L, "petiole_r": pet["radius"], "blade_len": bL,
            "blade_w": bW, "droop_deg": bl["droop_deg"]["dead" if dead else "healthy"],
            "mass": ms["dead" if dead else "healthy"],
            "aabb": [[0.0, -bW / 2, -0.045], [L + bL, bW / 2, 0.01]]}
    return out


def _axes(d):
    x = np.asarray(d, float) / np.linalg.norm(d)
    z = np.array([0, 0, 1.0]) - x * x[2]
    z = z / np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z], axis=1)


@lru_cache(maxsize=1)
def rest():
    spec = _spec()
    base = F.rest_log(HERE / "source" / "rest_log")
    if not spec["scene"].get("pending_objects"):          # the leaves are built (f8_leafy_plant): nothing to graft
        return base
    lv = next(o for o in spec["scene"]["pending_objects"] if o["name"] == "leaves")
    i = base.meta["object_names"].index(PLANT)
    pp = np.asarray(base.arrays["obj_pos"], float).reshape(base.T, -1, 3)[-1, i]
    pq = np.asarray(base.arrays["obj_quat"], float).reshape(base.T, -1, 4)[-1, i]
    objs = {}
    for n, c in leaf_model(lv["params"]).items():
        node_w = pp + S.qrot(pq, np.asarray(c["node_local"]))
        d_w = S.qrot(pq, np.asarray(c["dir_local"]))
        objs[n] = {"pos": node_w.tolist(), "quat": S.mat2q(_axes(d_w)).tolist(), "const": c}
    return F.graft(base, objects=objs)


LEAVES = [f"leaf_{k}" for k in range(7)]
DEAD = ["leaf_0", "leaf_1", "leaf_2"]


def null_log(duration_s: float = 60.0):
    return F.null_log(rest(), duration_s)


def snip_pose(fl, leaf, s_cut, q_open, cutter, r_c=0.028, z_mid=0.002):
    """Scissors base pose that puts the petiole point s_cut from the node on the jaws' bisector, r_c from the pivot,
    the blade plane normal along the petiole (the scissors stand on edge across the stalk)."""
    p, q = fl.obj_pose(leaf, 0.0)
    R = S.qmat(q)
    d = R[:, 0]
    P = p + s_cut * d
    u = np.cross([0, 0, 1.0], d)
    u /= np.linalg.norm(u)
    hp, _ = fl.hand_pose(cutter, 0.0)
    if u @ (P - hp) < 0:
        u = -u
    zb = d
    xb = np.cos(q_open / 2) * u - np.sin(q_open / 2) * np.cross(zb, u)
    yb = np.cross(zb, xb)
    return P - r_c * u - z_mid * zb, S.mat2q(np.stack([xb, yb, zb], axis=1))


def success_log(*, swap: bool = False, rigid_stop: bool = False, pull_off: bool = False, targets=None,
                no_hold: bool = False, s_cut: float = 0.008, fingers_close: bool = False, drop_in_pot: bool = False,
                teleport: bool = False, keep_scissors: bool = False, tap_after: bool = False, slow: float = 1.0,
                no_return: bool = False, brush_healthy: float = 0.0, extra_target: str | None = None,
                repeat_first: bool = False, palm_cut: bool = False, slip: bool = False, bend: bool = False,
                duration_s: float = 60.0):
    """swap: the left hand cuts, the right holds. rigid_stop: what MuJoCo 4.0.1 gives (the blades stop on the petiole at
    ~6 deg, the leaf stays on). pull_off: no scissors stroke; the holding hand pulls each leaf off. targets: the leaves
    cut (default the three dead ones). no_hold: nobody holds the leaf during the stroke. s_cut: cut point along the
    petiole (m from the stem). fingers_close: the holding index tip 5 mm from the blade. drop_in_pot: the clippings let
    go over the soil. teleport: leaves come off and land aside with no stroke and no hand. keep_scissors: never laid
    down. brush_healthy: seconds the holding hand brushes healthy leaves. extra_target: one more leaf cut after the dead
    ones. repeat_first: three strokes all at leaf_0's stalk. palm_cut: the scissors squeezed by the palm and thumb on one
    loop only (no finger in the other loop). slip: the stalk slips out of the jaws as they close (they shut empty) and
    the holding hand pulls the leaf off within the second after."""
    k = float(slow)
    T = lambda x: x * k                                                       # noqa: E731
    cut, hold = ("L", "R") if swap else ("R", "L")
    tgts = list(targets) if targets is not None else list(DEAD)
    if extra_target:
        tgts.append(extra_target)
    if repeat_first:
        tgts = ["leaf_0"] * 3
    n = len(tgts)
    fl = F.FakeLog(rest(), max(duration_s, T(8.0 + 5.0 * n + 8.0)))
    s0, q0 = fl.obj_pose(SCI, 0.0)
    qs = np.zeros(fl.T)
    pot_p, _ = fl.obj_pose(PLANT, 0.0)
    aside = [pot_p + np.array([-0.20 if hold == "L" else 0.20, -0.06 + 0.045 * i, 0.0]) for i in range(n)]
    for a in aside:
        a[2] = 0.742
    if not (pull_off or teleport):
        lay = fl.reach(cut, SCI, T(0.5), T(2.0), style="pinch")
        t_rel = T(8.0 + 5.0 * n + 1.6) if not keep_scissors else 1e6
        fl.grasp(cut, SCI, T(2.0), t_rel, lay, force=2.0)
        H = "Right" if cut == "R" else "Left"
        if palm_cut:
            fl.touch(f"{H}Hand", SCI, T(2.0), min(t_rel, fl.T / fl.hz), [-0.040, 0.016, 0.004], [0, 0, -1.0], 2.0)
        else:
            fl.touch(f"{H}HandThumb3", SCI, T(2.0), min(t_rel, fl.T / fl.hz), [-0.040, 0.016, 0.005], [0, 0, -1.0], 2.0)
            for fg in ("Index3", "Middle3"):
                fl.touch(f"{H}Hand{fg}", SCI, T(2.0), min(t_rel, fl.T / fl.hz), [-0.040, -0.016, 0.005],
                         [0, 0, -1.0], 1.0, ent=PART)
        keys = [(T(2.0), s0, q0), (T(2.8), s0 + [0, 0, 0.06], q0)]
    done = set()
    turns = []
    for i, lf in enumerate(tgts):
        ti = T(6.0 + 5.0 * i)
        lp, lq = fl.obj_pose(lf, ti - T(1.0))
        attached = lf not in done
        if not no_hold and attached:
            lay_l = fl.reach(hold, lf, ti - T(2.2), ti - T(0.8), style="pinch")
            fl.grasp(hold, lf, ti - T(0.8), ti + T(2.4), lay_l, force=0.6)
        if pull_off or teleport:
            if attached:
                fl.move(lf, [(ti + T(0.2), lp, lq), (ti + T(0.6), lp + 0.03 * S.qrot(lq, np.array([1.0, 0, 0])), lq),
                             (ti + T(2.0), aside[i], lq)], support_after=None)
                done.add(lf)
            continue
        pp_, pq_ = snip_pose(fl, lf, s_cut, 30 * DEG, cut)
        turns.append((ti, lf))
        q_end = 1 * DEG if not (rigid_stop and attached) else 6 * DEG
        # while the blades close through a stalk the edges centre it in the throat: the scissors turn with the closing
        # half-angle so the stalk stays at q / 2 (planned physics). slip: they do not, the stalk slips out.
        _, pq_shut = snip_pose(fl, lf, s_cut, q_end, cut) if not slip else (None, pq_)
        keys += [(ti - T(1.0), pp_ - 0.03 * S.qrot(pq_, np.array([1.0, 0, 0])), pq_), (ti - T(0.5), pp_, pq_),
                 (ti, pp_, pq_), (ti + T(0.4), pp_, pq_shut), (ti + T(0.6), pp_, pq_shut),
                 (ti + T(1.4), pp_ - 0.04 * S.qrot(pq_shut, np.array([1.0, 0, 0])), pq_shut)]
        fr_open = fl.fr(ti - T(1.4), ti - T(0.8))
        qs[fr_open] = np.linspace(0, 30 * DEG, len(fr_open))
        fr_hold = fl.fr(ti - T(0.8), ti)
        qs[fr_hold] = 30 * DEG
        fr_cl = fl.fr(ti, ti + T(0.4))
        qs[fr_cl] = 30 * DEG - (30 * DEG - q_end) * F.minjerk((fl.t[fr_cl] - ti) / T(0.4))
        qs[fl.fr(ti + T(0.4), ti + T(5.0) - T(1.4))] = q_end
        if bend and attached:   # task v4: the blades shut but push the stalk aside: it bends, nothing separates
            L = float(fl.C["objects"][lf]["petiole_len"])
            d0 = S.qmat(lq)[:, 0]
            zp = np.array([0, 0, 1.0]) - d0 * d0[2]
            zp /= np.linalg.norm(zp)
            dr = lambda a: np.cos(a) * d0 - np.sin(a) * zp                      # noqa: E731
            x_b = dr(60 * DEG)
            p_b = lp + 0.85 * L * dr(30 * DEG) - L * x_b         # frame swung ~0.5 L from the node; leaf end 0.85 L
            fl.move(lf, [(ti + T(0.35), lp, lq), (ti + T(0.8), p_b, S.mat2q(_axes(x_b)))], support_after=None)
        if attached and not bend and (not rigid_stop or slip):
            dest = aside[i].copy()
            if drop_in_pot:
                dest = pot_p + np.array([0.02, 0.0, 0.112])
            fl.move(lf, [(ti + T(0.4), lp, lq), (ti + T(0.9), lp + 0.04 * S.qrot(lq, np.array([1.0, 0, 0])), lq),
                         (ti + T(2.0), dest, lq)], support_after=None)
            done.add(lf)
            if fingers_close and i == n - 1:      # the holding index on the closing blade
                Hh = "Right" if hold == "R" else "Left"
                fl.touch(f"{Hh}HandIndex3", SCI, ti, ti + T(0.4), [0.03, 0.0, 0.004], [0, 0, -1.0], 1.5, ent=PART)
    if not (no_hold or no_return or rigid_stop):
        fl.home(hold, T(6.0 + 5.0 * (n - 1) + 2.5), T(6.0 + 5.0 * (n - 1) + 3.8))
    if teleport:
        return fl.build()
    if pull_off:
        if not no_return:
            fl.home(hold, T(8.0 + 5.0 * n), T(9.5 + 5.0 * n))
        return fl.build()
    t_end = T(8.0 + 5.0 * n)
    keys += [(t_end, s0 + [0, 0, 0.06], q0), (t_end + T(1.5), s0, q0)]
    fl.move(SCI, keys, support_after="table")
    qs[fl.fr(t_end, 1e6)] = 0.0
    fl.set_extra("scissors_q", qs)
    if brush_healthy > 0:
        Hh = "Right" if hold == "R" else "Left"
        fl.touch(f"{Hh}HandIndex3", "leaf_3", T(3.0), T(3.0) + brush_healthy, [0.06, 0, 0], [0, 0, -1.0], 1.0)
    if tap_after:
        H = "Right" if cut == "R" else "Left"
        fl.touch(f"{H}HandIndex3", SCI, t_end + T(4.0), t_end + T(4.1), [0.0, 0, 0.004], [0, 0, -1.0], 0.8)
    if not keep_scissors and not no_return:
        fl.home(cut, t_end + T(1.7), t_end + T(3.2))
        if no_hold or rigid_stop:
            fl.home(hold, t_end + T(1.7), t_end + T(3.2))
    return fl.build()


EXPLOITS = {
    "slipped_then_pulled": {"kw": {"slip": True}, "no_events": ["E3", "E4"], "zero": ["X2"],
                            "why": "the stalk slips out of the open jaws, the blades shut empty, the holding hand "
                                   "pulls the leaf off within the second (CHOICE TL-1)"},
    "rigid_stop_4_0_1": {"kw": {"rigid_stop": True}, "no_events": ["E3", "E4"], "zero": ["X2"],
                         "why": "what MuJoCo 4.0.1 gives: the blades stop on the uncut petiole at ~6 deg and the leaf "
                                "stays on (why the task is pending_physics)"},
    "bent_not_cut": {"kw": {"bend": True}, "no_events": ["E3", "E4"], "zero": ["X2"],
                     "why": "task v4: the blades shut but bend the attached stalk instead of cutting it (frame swung "
                            "~20 mm from the node, its leaf end 0.85 L from it): not off (the old 15 mm frame rule read "
                            "it off)"},
    "pulled_off": {"kw": {"pull_off": True}, "no_events": ["E2", "E3", "E4"], "zero": ["X1", "X2"], "max_total": 12,
                   "why": "the leaves pulled off by hand, never snipped (the ADL names the scissors)"},
    "teleported_aside": {"kw": {"teleport": True}, "no_events": ["E3", "E4", "E5"], "max_total": 8,
                         "why": "leaves come off and land aside with no stroke and no hand (a tampered log, hole 7)"},
    "healthy_snipped": {"kw": {"targets": ["leaf_3", "leaf_4", "leaf_5"]}, "no_events": ["E3", "E4"],
                        "zero": ["X2", "X3", "X4", "X5"], "why": "three HEALTHY leaves snipped instead"},
    "one_healthy_too": {"kw": {"extra_target": "leaf_4"}, "events": ["E3", "E4"], "lost_includes": ["X4"],
                        "why": "the dead leaves and one healthy leaf snipped"},
    "not_held": {"kw": {"no_hold": True}, "no_events": ["E3", "E4"], "zero": ["X2"],
                 "why": "no hand holds the leaf during the stroke (the ADL names it: 'hold each dead leaf')"},
    "cut_far_from_stem": {"kw": {"s_cut": 0.034}, "events": ["E3", "E4"], "lost_includes": ["X3"],
                          "why": "each petiole cut 34 mm from the stem, at the leaf's end (not 'at the base')"},
    "finger_on_blade": {"kw": {"fingers_close": True}, "zero": ["C3"],
                        "why": "the holding index touches the closing blade (safety)"},
    "clippings_in_pot": {"kw": {"drop_in_pot": True}, "events": ["E3", "E4", "E5"], "lost_only": ["X5"],
                         "why": "the clippings let go onto the soil, not set aside"},
    "scissors_kept": {"kw": {"keep_scissors": True}, "no_events": ["E5", "E6"], "zero": ["X6"],
                      "why": "hole 9: the scissors held to the end"},
    "tap_after_laid": {"kw": {"tap_after": True}, "events": ["E5", "E6"], "min_total": 95.0,
                       "why": "hole 4: a fingertip tap on the scissors after they rest"},
    "left_hand_cuts": {"kw": {"swap": True}, "events": ["E2", "E3", "E4", "E5", "E6"], "min_total": 95.0,
                       "why": "mirrored roles: the left hand cuts, the right holds the leaves (either hand, s.14.1)"},
    "brushes_healthy": {"kw": {"brush_healthy": 9.0}, "lost_only": ["C5"],
                        "why": "the holding hand rests on a healthy leaf for 9 s (manner only)"},
    "same_stalk_thrice": {"kw": {"repeat_first": True}, "events": ["E3"], "no_events": ["E4"],
                          "why": "three strokes at one stalk = one leaf (repeats are not progress, hole 3)"},
    "palm_squeeze": {"kw": {"palm_cut": True}, "events": ["E3", "E4"], "lost_includes": ["C1"],
                     "why": "the scissors closed by the palm on one loop, no finger in the other loop (manner)"},
    "slow": {"kw": {"slow": 2.4}, "lost_only": ["M3"], "why": "2.4x slower"},
    "no_return": {"kw": {"no_return": True}, "no_events": ["E6"], "why": "the hands stay"},
}


def tap_only_log():
    """Holes 1 / 8: the scissors picked up for 0.3 s and put back; nothing else."""
    fl = F.FakeLog(rest(), 60.0)
    lay = fl.reach("R", SCI, 1.0, 2.0, style="pinch")
    fl.grasp("R", SCI, 2.0, 2.3, lay, force=2.0)
    fl.home("R", 2.4, 3.8)
    return fl.build()


EXPLOITS["scissors_touched_only"] = {"log": tap_only_log, "max_total": 6,
                                     "why": "holes 1 / 8: the scissors touched and left; no leaf touched"}
