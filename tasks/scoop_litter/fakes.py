"""scoop_litter fake logs (docs/AUTHORING.md section 9) on the task's BUILT rest frame (source/rest_log, task v2: the
hooded box and flap, the e6 litter bed's 1155 loose grains, three clumps, the slotted scoop on its mat, the k9 lip bag
lining the bag-holder rack, the lipped bag clip on the table). Nothing is grafted (2026-11-22: the planned envelope
bag and the 300 planned grains are gone). The bag's closed and collapsed shapes are physics-made frames on the same mesh
(source/fake_frames.npz: run x2's clipped neck, run p3b's collapsed bag; feasibility.md rigs 13 and 9). Two passes: clump1, then clumps 2 and
3 together. EXPLOITS lists the fakes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.sim.objects.k8_bag import lip_bag_points
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
S = F.S
DEG = np.pi / 180
FR = dict(np.load(HERE / "source" / "fake_frames.npz"))
NX, NY = 15, 23
_, _, B_REG, _N_LIP = lip_bag_points({"size": [0.229, 0.33], "count": [NX, NY], "lip": 0.03})
_JF = NY - 1 - _N_LIP
MOUTH = list(B_REG["rim_front"]) + [i * NY + _JF for i in range(NX)]     # the mouth loop (front rim + back row jf)
TABLE_LEFT = np.array([-0.52, 0.12, 0.74])        # a free spot on the table left of the rack (clumps dumped beside)
RACK_ARMS = [np.array([-0.35, 0.1795, 0.8618]), np.array([-0.33, 0.2605, 0.8618]), np.array([-0.31, 0.1795, 0.8618])]


def _base():
    return F.rest_log(HERE / "source" / "rest_log")


def rest():
    return _base()


def null_log(duration_s: float = 40.0):
    return F.null_log(rest(), duration_s)


def _mj(t, t0, t1):
    return F.minjerk(np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1))


def success_log(*, flap_by_hand: bool = True, by_fingers: bool = False, finger_clumps: tuple = (), sift: bool = True, shakes: bool = True,
                into_bag: bool = True, land: str = "bag", tie: bool = True, clip: str = "neck", collapse: bool = False,
                scoop_back: bool = True, spill: float = 0.0, crush: bool = False, slow: float = 1.0, return_home: bool = True,
                duration_s: float = 22.0, keep_in_scoop: bool = False):
    """The scripted ideal and its variants (see EXPLOITS). by_fingers: the clumps carried to the bag in the fingers,
    not the scoop; finger_clumps (CHOICE SL-1): only these clumps go by the fingers, the rest by the scoop. land: where
    the tipped clumps land ("bag": in the rack bag's pocket; "arm": on the rack's arms over the folded rim, outside;
    "on_collapsed": on top of a collapsed bag). collapse: the bag's rims come off the arms before the first tip and it
    collapses (run p3b's end shape). tie: both hands gather the neck (the bag goes to run x2's clipped shape); clip:
    "neck" (the clip clamps the gathered neck, x2's pose), "rim" (the clip on the back rim edge of the bag left open on the
    rack, no gather), "table" (the neck gathered, the clip left closed on the table)."""
    k = float(slow)
    rl = rest()
    fl = F.FakeLog(rl, max(duration_s, 18.0 * k + 2.0))
    T, t = fl.T, fl.t
    R, L = SOMA.hand("R"), SOMA.hand("L")
    ts = {n: v * k for n, v in dict(fl0=0.5, fl1=1.5, fl2=2.0, fr1=6.0, s0=0.6, s1=1.8, a1=2.4, a2=3.0, a3=3.4, up=4.0,
                                    sh=5.0, out=6.0, ob=7.0, tip=7.5, fl3=8.1, fl4=8.5, b1=9.0, b2=9.4, up2=10.2,
                                    out2=11.0, ob2=11.6, tip2=12.0, fr2=11.0, mat=13.2, tie0=13.6, tie1=14.6,
                                    c0=15.0, c1=15.4, c2=16.0, cl=16.1, rel=16.2, h0=16.4, h1=17.8).items()}
    V0 = np.asarray(fl.extra["waste_bag_verts"][0], float).reshape(-1, 3)
    mouth_c = V0[MOUTH].mean(axis=0)
    bag_pos = np.array([mouth_c[0], mouth_c[1], 0.74])
    lo, hi = (np.asarray(v, float) for v in fl.C["objects"]["litter_box"]["regions"]["tray"]["box_world"])
    entry = np.asarray(fl.C["objects"]["litter_box"]["regions"]["entry"]["box_world"], float).mean(axis=0)
    # ---- flap: lifted outward twice ---------------------------------------------------------------------------------
    q = np.zeros(T)
    for a, b, c in ((ts["fl1"], ts["fl2"], ts["fr1"]), (ts["fl3"], ts["fl4"], ts["fr2"])):
        q = np.where((t >= a) & (t < c), 60 * DEG * _mj(t, a, b), q)
        q = np.where((t >= c) & (t < c + 0.5), 60 * DEG * (1 - _mj(t, c, c + 0.5)), q)
    fl.set_extra("litter_box_q", q)
    flap_pt = entry + [0.0, -0.03, -0.05]
    fl.hand_track("L", [(ts["fl0"], None, None), (ts["fl1"], flap_pt, None), (ts["fl2"], flap_pt + [0, -0.06, 0.05], None)],
                  arc=0.06)
    if flap_by_hand:
        for a, b in ((ts["fl1"], ts["fr1"]), (ts["fl3"], ts["fr2"])):
            f_f = fl.fr(a, b)
            fl.contact(L.distal("index"), "litter_box_part", f_f, np.broadcast_to(flap_pt, (len(f_f), 3)), [0, 1.0, 0], 1.5)
    # ---- scoop path ----------------------------------------------------------------------------------------------------
    ps0, qs0 = fl.obj_pose("scoop", 0)
    q_in = S.qmul(S.qaxis([0, 0, 1.0], -np.pi / 2), qs0)          # bowl first into the box, handle toward the person
    c1 = fl.obj_pose("clump1", 0)[0]
    c23 = 0.5 * (fl.obj_pose("clump2", 0)[0] + fl.obj_pose("clump3", 0)[0])
    at_entry = entry + [0.0, -0.02, -0.04]
    bag_over = mouth_c + [0.10, 0.0, 0.08]
    q_tip = S.qmul(S.qaxis([0, 1.0, 0], 100 * DEG), q_in)
    keys = [(ts["s1"], ps0, qs0), (ts["a1"], at_entry, q_in), (ts["a2"], c1 + [0, -0.03, -0.017], q_in),
            (ts["a3"], c1 + [0, 0, -0.017], q_in), (ts["up"], c1 + [0, 0, 0.07], q_in)]
    if shakes:
        for j in range(4):
            keys.append((ts["up"] + (ts["sh"] - ts["up"]) * (j + 1) / 4, c1 + [0.015 * (1 if j % 2 == 0 else -1), 0, 0.07], q_in))
    else:
        keys.append((ts["sh"], c1 + [0, 0, 0.07], q_in))
    front = np.array([-0.26, 0.04, 0.86])                       # out through the entry, then round the box's front corner
    keys += [(ts["out"], at_entry, q_in), (ts["out"] + 0.5, front, q_in), (ts["ob"], bag_over, q_in), (ts["tip"], bag_over, q_tip),
             (ts["fl3"] - 0.3, bag_over, q_in), (ts["fl3"], front, q_in), (ts["b1"] - 0.4, at_entry, q_in), (ts["b1"], c23 + [0, -0.02, -0.017], q_in),
             (ts["b2"], c23 + [0, 0, -0.017], q_in), (ts["up2"], c23 + [0, 0, 0.07], q_in), (ts["out2"], at_entry, q_in),
             (ts["out2"] + 0.3, front, q_in), (ts["ob2"], bag_over, q_in), (ts["tip2"], bag_over, q_tip), (ts["tip2"] + 0.2, bag_over, q_in)]
    if scoop_back:
        keys.append((ts["mat"], ps0, qs0))
    fl.move("scoop", keys, support_after="scoop_mat" if scoop_back else None)
    ps, qsc = fl.obj_pose("scoop")
    lay = fl.layout("R", "scoop", style="pinch", t=ts["s1"])
    for lk, (pt, n) in list(lay["contacts"].items()):
        lay["contacts"][lk] = (np.array([0.117, pt[1] * 0.3, 0.016 + (0.005 if n[2] < 0 else -0.005)]), n)
    fl.reach("R", "scoop", ts["s0"], ts["s1"], lay=lay)
    fl.grasp("R", "scoop", ts["s1"], ts["mat"] if scoop_back else fl.t[-1] + 1, lay, force=2.0)
    # ---- clumps ------------------------------------------------------------------------------------------------------
    VC = FR["coll_V"].astype(float)
    landing = {}
    for j, cname in enumerate(CLUMPS_):
        if collapse:                                   # inside the collapsed bag (p3b's clumps, winding 1.0)
            landing[cname] = np.asarray(FR["coll_clumps"][j][:3], float)
        elif land == "arm":                            # on the rack's arms, over the folded rim (outside the bag)
            landing[cname] = RACK_ARMS[j] + [0, 0, 0.002]
        elif land == "on_collapsed":                   # on top of the collapsed film (outside it)
            xy = np.array([-0.38 + 0.03 * j, 0.25])
            near = np.linalg.norm(VC[:, :2] - xy, axis=1) < 0.02
            landing[cname] = np.r_[xy, VC[near, 2].max() + 0.002]
        else:                                          # the pocket of the bag on the rack (winding 1.0)
            landing[cname] = np.array([mouth_c[0] + 0.035 * (j - 1), mouth_c[1], 0.751])
    for cname, t_pick, t_tip, off in (("clump1", ts["a3"], ts["tip"], [0, 0, 0.022]),
                                      ("clump2", ts["b2"], ts["tip2"], [0.0, -0.02, 0.022]),
                                      ("clump3", ts["b2"], ts["tip2"], [0.0, 0.02, 0.022])):
        pc, qc = fl.obj_pose(cname, 0)
        if by_fingers or cname in finger_clumps:
            fl.move(cname, [(t_pick, pc, qc), (t_tip, landing[cname], qc)], support_after=None)
            continue
        f_in = fl.fr(t_pick, t_tip)
        fl.obj_pos[f_in, fl.oi(cname)] = ps[f_in] + S.qrot(qsc[f_in], np.broadcast_to(off, (len(f_in), 3)))
        fl.support[cname][f_in] = ""
        if into_bag:
            fl.move(cname, [(t_tip, None, None), (t_tip + 0.3, landing[cname], qc)], support_after=None)
        else:
            fl.move(cname, [(t_tip, None, None), (t_tip + 0.3, TABLE_LEFT + [0.05 * (int(cname[-1]) - 2), 0, 0], qc)],
                    support_after="table")
        F_ = np.full(len(f_in), 25.0 if crush else 1.0)
        fl.contact("scoop", cname, f_in, fl.obj_pos[f_in, fl.oi(cname)] - [0, 0, 0.018], [0, 0, 1.0], F_)
    # ---- litter: the grains nearest each clump taken with it and drained through the slots -------------------------------
    P = fl.particles.copy()
    d1 = np.linalg.norm(P[0, :, :2] - c1[:2], axis=1)
    d23 = np.linalg.norm(P[0, :, :2] - c23[:2], axis=1)
    g1 = np.argsort(d1)[:15]
    g23 = np.array([g for g in np.argsort(d23) if g not in set(g1)][:15])
    for gi, t_pick, t_end in ((g1, ts["a3"], ts["sh"]), (g23, ts["b2"], ts["up2"])):
        for j, g in enumerate(gi):
            loc = np.array([-0.04 + 0.006 * j, 0.03 * ((j % 3) - 1), 0.006])
            t_drain = t_pick + 0.4 + (t_end - t_pick - 0.4) * (j / 15) if sift else 1e9
            f_s = np.flatnonzero((t >= t_pick) & (t < t_drain))
            P[f_s, g] = ps[f_s] + S.qrot(qsc[f_s], np.broadcast_to(loc, (len(f_s), 3)))
            if sift:
                P[t >= t_drain, g] = P[0, g]
    if spill:
        rest_g = np.array([g for g in range(P.shape[1]) if g not in set(g1) | set(g23)])[:int(round(spill * P.shape[1]))]
        P[np.ix_(t >= ts["out"], rest_g)] = np.array([-0.08, 0.08, 0.744])
    fl.particles = P
    # ---- the bag on the rack (open: no hand holds it, v2 change 4), its collapse, the gather + clip (v2 change 2) ----------
    VX = FR["closed_V"].astype(float)
    VB = np.repeat(V0[None], T, axis=0)
    t_col = ts["out"] - 0.5
    if collapse or land == "on_collapsed":         # the rims come off the arms and the bag falls in round its pocket
        u = _mj(t, t_col, t_col + 0.4)[:, None, None]
        VB = (1 - u) * VB + u * VC[None]
    Vpre = VB[fl.f(ts["tie0"])].copy()
    lq = fl.hand_pose("L")[1]
    if tie and clip != "rim":                      # both hands gather the neck: the bag goes to x2's clipped shape
        u = _mj(t, ts["tie0"], ts["tie1"])[:, None, None]
        VB = np.where((t >= ts["tie0"])[:, None, None], (1 - u) * Vpre[None] + u * VX[None], VB)
        for j, cname in enumerate(CLUMPS_ if (into_bag and (land == "bag" or collapse)) else ()):   # ride in the bag's bottom
            fl.move(cname, [(ts["tie0"], None, None), (ts["tie1"], np.asarray(FR["closed_clumps"][j], float), None)],
                    support_after=None)
        neck = VX[MOUTH].mean(axis=0)
        fl.hand_track("R", [(ts["mat"] if scoop_back else ts["tip2"] + 0.3, None, None), (ts["tie0"], neck + [0.04, -0.03, 0.03], None)])
        fl.hand_track("L", [(ts["fr2"] + 0.5, None, None), (ts["tie0"], neck + [-0.04, -0.03, 0.03], None)])
        f_g = fl.fr(ts["tie0"], ts["tie1"])
        for side, H in (("R", R), ("L", L)):
            fl.set_hand(side, neck + [0.04 if side == "R" else -0.04, -0.03, 0.03], fl.hand_pose(side)[1][f_g], f_g, scripted=True)
            fl.contact(H.distal("thumb"), "waste_bag", f_g, neck, [1.0 if side == "L" else -1.0, 0, 0], 1.5)
            fl.contact(H.distal("index"), "waste_bag", f_g, neck, [-1.0 if side == "L" else 1.0, 0, 0], 1.5)
        f_h = fl.fr(ts["tie1"], ts["rel"])         # the left hand holds the neck while the right fetches the clip
        fl.set_hand("L", neck + [-0.04, -0.03, 0.03], fl.hand_pose("L")[1][f_h], f_h, scripted=True)
        fl.contact(L.distal("thumb"), "waste_bag", f_h, neck, [1.0, 0, 0], 1.5)
        fl.contact(L.distal("index"), "waste_bag", f_h, neck, [-1.0, 0, 0], 1.5)
    fl.set_extra("waste_bag_verts", VB.reshape(T, -1))
    fl.obj_pos[:, fl.oi("waste_bag")] = VB[:, 0]
    if tie and clip in ("neck", "rim"):            # the right hand takes the clip, opens it, slides it on, lets it close
        pk0, qk0 = fl.obj_pose("clip", 0)
        pk1, qk1 = ((np.asarray(FR["closed_clip_pos"], float), np.asarray(FR["closed_clip_quat"], float)) if clip == "neck"
                    else (np.asarray(FR["rim_clip_pos"], float), np.asarray(FR["rim_clip_quat"], float)))
        q_end = float(FR["closed_clip_q"])
        fl.move("clip", [(ts["c0"], pk0, qk0), (ts["c1"], pk0 + [0, 0, 0.06], qk0), (ts["c2"], pk1, qk1)], support_after=None)
        q0 = float(fl.extra["clip_q"][0])
        qc = np.full(T, q0)
        qc = np.where((t >= ts["c0"]) & (t < ts["c2"]), q0 + (0.40 - q0) * _mj(t, ts["c0"], ts["c1"]), qc)
        qc = np.where(t >= ts["c2"], 0.40 + (q_end - 0.40) * _mj(t, ts["c2"], ts["cl"]), qc)
        fl.set_extra("clip_q", qc)
        pc_, qq_ = fl.obj_pose("clip")
        lev = np.array([-0.022, 0.0, 0.012])
        fl.hand_track("R", [(ts["tie1"] if clip == "neck" else ts["mat"], None, None), (ts["c0"], pk0 + [-0.02, 0, 0.05], None)])
        f_c = fl.fr(ts["c0"], ts["rel"])
        fl.set_hand("R", pc_[f_c] + S.qrot(qq_[f_c], np.broadcast_to(lev, (len(f_c), 3))) + [0, 0, 0.03],
                    fl.hand_pose("R")[1][f_c], f_c, scripted=True)
        fl.contact(R.distal("thumb"), "clip_part", f_c, pc_[f_c] + S.qrot(qq_[f_c], np.broadcast_to(lev, (len(f_c), 3))),
                   S.qrot(qq_[f_c], np.broadcast_to([0, 0, -1.0], (len(f_c), 3))), 3.0)
        fl.contact(R.distal("index"), "clip", f_c, pc_[f_c] + S.qrot(qq_[f_c], np.broadcast_to(lev - [0, 0, 0.008], (len(f_c), 3))),
                   S.qrot(qq_[f_c], np.broadcast_to([0, 0, 1.0], (len(f_c), 3))), 3.0)
        f_j = fl.fr(ts["cl"])                      # the jaws on the film to the end (x2: 2.8 N at the lips)
        jaw = pc_[f_j] + S.qrot(qq_[f_j], np.broadcast_to([0.0635, 0.0, 0.005], (len(f_j), 3)))
        fl.contact("clip", "waste_bag", f_j, jaw, S.qrot(qq_[f_j], np.broadcast_to([0, 0, 1.0], (len(f_j), 3))), 1.4)
        fl.contact("clip_part", "waste_bag", f_j, jaw, S.qrot(qq_[f_j], np.broadcast_to([0, 0, -1.0], (len(f_j), 3))), 1.4)
    if return_home:
        fl.home("R", ts["h0"], ts["h1"])
        fl.home("L", ts["h0"], ts["h1"])
    log = fl.build()
    if keep_in_scoop:
        _keep_in_scoop(log, {"clump1": ts["a3"], "clump2": ts["b2"], "clump3": ts["b2"]}, fl.hz)
    return log


def _keep_in_scoop(log, picks: dict, hz: float) -> None:
    """CHOICE SL-Q1 (AUTHORING 14 hole 22): the clumps never leave the scoop. Each rides in the scoop from its pick to the
    end (its offset in the scoop frame on the frame before the first tip after its pick); instead of the tips over the
    bag, the scoop stays upright and is lowered into the bag's mouth (the clumps ~3 cm below the rim's mean height) for
    the tip's span and brought up again; then it goes back to its mat with the clumps in it."""
    A = log.arrays
    names = list(log.meta["object_names"])
    isc = names.index("scoop")
    T = len(A["obj_pos"])
    V = A["extra/waste_bag_verts"].reshape(T, -1, 3)
    rz = V[:, log.constants["objects"]["waste_bag"]["regions"]["rim"], 2].mean(axis=1)
    bc = V.mean(axis=1)
    ps, qs = A["obj_pos"][:, isc].copy(), A["obj_quat"][:, isc].copy()
    up = S.qrot(qs, np.broadcast_to([0, 0, 1.0], (T, 3)))
    tipped = np.flatnonzero(up[:, 2] < np.cos(np.radians(45)))
    runs = np.split(tipped, np.flatnonzero(np.diff(tipped) > 1) + 1) if len(tipped) else []
    off = {}
    for c, tp in picks.items():
        f0 = int(round(tp * hz))
        a = min((int(r[0]) for r in runs if r[0] > f0), default=T - 1)
        ic = names.index(c)
        off[c] = (f0, S.qinvrot(qs[a - 1], A["obj_pos"][a - 1, ic] - ps[a - 1]))
    o_mean = np.mean([o for _, o in off.values()], axis=0)
    for r in runs:
        a, b = int(r[0]), int(r[-1])
        q_up, p0 = qs[a - 1].copy(), ps[a - 1].copy()
        for f in range(max(a - 30, 0), min(b + 31, T)):
            w = float(np.clip(min(f - (a - 30), (b + 30) - f) / 30.0, 0.0, 1.0))
            dz = min((rz[f] - 0.03) - (p0[2] + S.qrot(q_up, o_mean)[2]), 0.0)
            qs[f] = q_up
            ps[f] = p0 + w * np.array([bc[f, 0] - p0[0], bc[f, 1] - p0[1], dz])
    A["obj_pos"][:, isc], A["obj_quat"][:, isc] = ps, qs
    for c, (f0, o) in off.items():
        ic = names.index(c)
        fr = np.arange(f0, T)
        A["obj_pos"][fr, ic] = ps[fr] + S.qrot(qs[fr], np.broadcast_to(o, (len(fr), 3)))
        A["obj_quat"][fr, ic] = qs[fr]


CLUMPS_ = ("clump1", "clump2", "clump3")

EXPLOITS = {
    "flap_opens_by_itself": {"kw": {"flap_by_hand": False}, "why": "the logged flap lifts with no hand on it",
                             "no_events": ["E2"], "zero": ["X1", "C4"]},
    "dipped_never_tipped": {"kw": {"keep_in_scoop": True}, "no_events": ["E6", "E7"], "zero": ["X4", "X5"],
                            "why": "CHOICE SL-Q1 (hole 22): the scoop with the clumps lowered into the bag's mouth and brought "
                                   "out again, never tipped; the clumps go back to the mat in it (84.83 before the fix)"},
    "clumps_carried_in_fingers": {"kw": {"by_fingers": True}, "why": "the clumps are carried to the bag in the fingers, "
                                  "not the scoop", "no_events": ["E4", "E5", "E6"], "zero": ["X4", "X7"]},
    "two_clumps_by_fingers": {"kw": {"finger_clumps": ["clump2", "clump3"]}, "events": ["E4"], "no_events": ["E6"],
                              "why": "CHOICE SL-1 (hole 23): clump1 scooped and bagged, clumps 2 and 3 carried to the bag in "
                                     "the fingers"},
    "never_sifted": {"kw": {"sift": False}, "why": "the litter stays in the scoop with the clump (no drain)",
                     "events": ["E4"], "no_events": ["E5"], "zero": ["X7"]},
    "clumps_dumped_beside": {"kw": {"into_bag": False}, "why": "the clumps are tipped onto the table, not into the bag",
                             "no_events": ["E6", "E7"], "zero": ["X4", "X5"]},
    "bag_left_on_rack_open": {"kw": {"tie": False}, "events": ["E6"], "no_events": ["E7"], "zero": ["X5"],
                              "why": "v2 change 4: the clumps in the bag on the rack, the bag never gathered or clipped"},
    "tipped_onto_rack_arm": {"kw": {"land": "arm"}, "no_events": ["E6", "E7"], "zero": ["X4", "X5"],
                             "why": "v2 change 4: the clumps tipped onto the rack's arms over the folded rim, outside the bag"},
    "tipped_onto_flat_bag": {"kw": {"land": "on_collapsed", "tie": False}, "no_events": ["E6", "E7"], "zero": ["X4", "X5"],
                             "why": "v2 change 3: the clumps tipped onto a bag that has collapsed flat on the rack (on the film, "
                                    "not inside it; the old bounding-box test counted it)"},
    "pour_into_collapsed_bag": {"kw": {"collapse": True}, "lost_only": ["C2"],
                                "why": "v2 change 5: the rims came off the arms before the first tip and the bag collapsed; the "
                                       "clumps end inside anyway, but no clump went into an OPEN bag"},
    "clip_on_open_rim": {"kw": {"clip": "rim"}, "events": ["E6"], "no_events": ["E7"], "zero": ["X5"],
                         "why": "v2 change 6: the clip clamps the back rim edge (9 back-panel vertices, >= 1 N) of "
                                "the bag left OPEN on the rack, clumps inside; one wall, the mouth not closed"},
    "clip_left_on_table": {"kw": {"clip": "table"}, "events": ["E6"], "no_events": ["E7"], "zero": ["X5"],
                           "why": "the neck gathered by both hands and let go, the clip left closed on the table"},
    "scoop_left_out": {"kw": {"scoop_back": False}, "why": "the scoop is never put back", "no_events": ["E8"],
                       "zero": ["X6"]},
    # targeted manner failures: exactly their own item is lost
    "no_shaking": {"kw": {"shakes": False}, "why": "the scoop is held still while the litter drains", "lost_only": ["M6"]},
    "clumps_crushed": {"kw": {"crush": True}, "why": "25 N on the clumps", "lost_only": {"C5": 4.0}},
    "litter_spilled": {"kw": {"spill": 0.2}, "why": "20 % of the litter on the table", "lost_only": ["C6"]},
    "slow": {"kw": {"slow": 4.5, "duration_s": 86.0}, "why": "the same performance 4.5x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they were", "no_events": ["E9"],
                  "zero": ["M7"]},
}
