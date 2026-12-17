"""spread_jam fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log: table, drawer,
knife, plate, bread, the film jar and its threaded lid "jar_lid"). The drawer is scripted as extra/drawer_q; the jam is
the computed jam film's logged state (k8_paste.JamFilmHook, task v2, 2026-11-21): extra/jar_jam_load_ml on
the blade from the scoop, jar_jam_cover / film_ml rising during the strokes, picked_ml, jar_ml, spill_ml, balance_ml
written as the hook's ledger (jar + load + film + spill = the jar's initial jam). EXPLOITS lists the fakes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
S = F.S
SCOOP_ML = 5.0                # the fake's dip: 5 mL on the blade (rig run c3: 4.2 + 3.8 mL in 2 dips)
FILM_FILL = 0.75              # film laid per covered area, as a share of the regular layer (>= thin = 0.5)


def _base():
    return F.rest_log(HERE / "source" / "rest_log")


def rest():
    return _base()        # the film jar's rest log already holds jar_lid and the extra/jar_jam_* ledger (task v2)


def _film(fl, t, ts, scoop, coverage, teleport_jam):
    """The jam ledger per frame (mL): the dip loads SCOOP_ML at ts['sc1'] (the blade leaving the jam); the strokes
    [br + 0.3, sp1] move film from the blade to the bread, cover rising to `coverage`; nothing spills."""
    J = fl.C["objects"]["jar"]["jam_film"]
    V0, A = float(J["jar_ml"]), float(J["target_area_m2"]) * 1e6                  # mL, mm^2
    full = A * float(J["film_m"]) * 1e3 * FILM_FILL                                # mL for cover 1.0 (mm^2 x mm / 1e3)
    u = np.clip((t - (ts["br"] + 0.3)) / max(ts["sp1"] - ts["br"] - 0.3, 1e-9), 0, 1)
    cover = coverage * u if scoop else np.zeros_like(t)
    picked = np.where(t >= ts["sc1"], SCOOP_ML, 0.0) if scoop else np.zeros_like(t)
    film = np.minimum(cover * full, picked)
    if teleport_jam:                                # jam appears on the bread with no scoop (from the jar, not the knife)
        cover = np.where(t >= ts["br"], 0.8, 0.0)
        film = cover * full
    load = picked - film if scoop else np.zeros_like(t)
    spill = np.zeros_like(t)
    jar = V0 - picked - (film if teleport_jam else 0.0)
    for k, v in dict(load_ml=load, film_ml=film, spill_ml=spill, jar_ml=jar, picked_ml=picked, cover=cover,
                     balance_ml=jar + load + film + spill - V0).items():
        fl.set_extra(f"jar_jam_{k}", v)


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def _mj(t, t0, t1):
    return F.minjerk(np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1))


def success_log(*, drawer_by_hand: bool = True, pull_by_front: bool = False, take_knife: bool = True,
                lid_off: bool = True, steady_jar: bool = True, scoop: bool = True, teleport_jam: bool = False,
                coverage: float = 0.8, strokes: int = 6, press_N: float = 2.0, crush_spike: bool = False,
                knife_by_blade: bool = False, bread_knocked: bool = False, slow: float = 1.0,
                return_home: bool = True, duration_s: float = 22.0, knife_on_bread: int = 0,
                jar_dump: int = 0):
    """The scripted ideal and its variants (see EXPLOITS)."""
    k = float(slow)
    rl = rest()
    fl = F.FakeLog(rl, max(duration_s, 18.0 * k + 2.0))
    T, t = fl.T, fl.t
    R, L = SOMA.hand("R"), SOMA.hand("L")
    C = fl.C["objects"]
    ts = {n: v * k for n, v in dict(r0=0.6, pull=1.6, op0=1.8, op1=2.6, kn0=2.8, kn1=3.6, kdown=4.6, j0=4.0, j1=5.0,
                                    l0=4.8, l1=5.6, tw0=5.8, tw1=7.0, loff=7.8, jrel=8.0, k20=8.0, k21=8.8, dip=9.6,
                                    sc1=10.0, out=10.6, br=11.4, sp1=14.0, kset=14.5, h0=14.7, h1=16.2, lh0=8.2,
                                    lh1=9.6).items()}
    # ---- drawer --------------------------------------------------------------------------------------------------
    q = np.zeros(T)
    q = np.where(t >= ts["op0"], 0.22 * _mj(t, ts["op0"], ts["op1"]), q)
    fl.set_extra("drawer_q", q)
    pull = np.asarray(C["drawer"]["handle_pose0"]["pos"], float)
    if drawer_by_hand:
        fl.hand_track("R", [(ts["r0"], None, None), (ts["pull"], pull + [0, -0.03, 0], None),
                            (ts["op1"], pull + [0, -0.25, 0], None)], arc=0.06)
        ent = "drawer_drawer" if pull_by_front else "drawer"
        f = fl.fr(ts["pull"], ts["op1"] + 0.1)
        for nm in ("index", "middle", "ring"):
            P = fl.link_pos[f, fl.li(R.distal(nm))]
            fl.contact(R.distal(nm), ent, f, P, [0, -1.0, 0], 4.0)
    pk0, qk0 = fl.obj_pose("knife", 0)
    fl.move("knife", [(ts["op0"], pk0, qk0), (ts["op1"], pk0 + [0, -0.22, 0], qk0)], slide=True)
    # ---- knife: out of the drawer, onto the table right of the plate --------------------------------------------
    knife_rest = np.array([0.18, 0.12, K_TABLE(fl) + 0.0])

    def knife_lay(t_close):
        lay = fl.layout("R", "knife", style="pinch", t=t_close)
        x = 0.05 if knife_by_blade else -0.06
        for lk, (pt, n) in list(lay["contacts"].items()):
            lay["contacts"][lk] = (np.array([x, pt[1], pt[2]]), n)
        return lay

    if take_knife:
        lay = fl.reach("R", "knife", ts["kn0"], ts["kn1"], lay=knife_lay(ts["kn1"]))
        fl.grasp("R", "knife", ts["kn1"], ts["kdown"], lay, force=1.5)
        p1 = pk0 + [0, -0.22, 0]
        fl.move("knife", [(ts["kn1"], p1, qk0), (ts["kn1"] + 0.4, p1 + [0, 0, 0.20], qk0),
                          (ts["kdown"], knife_rest, qk0)], support_after="table")
    # ---- jar steadied by the left hand, lid twisted off by the right ------------------------------------------------
    pj, qj = fl.obj_pose("jar", 0)
    if steady_jar:
        lay_j = fl.reach("L", "jar", ts["j0"], ts["j1"], style="wrap")
        fl.grasp("L", "jar", ts["j1"], ts["jrel"], lay_j, force=5.0)
    pl0, ql0 = fl.obj_pose("jar_lid", 0)
    lid_dest = np.array([pj[0] - 0.12, pj[1] + 0.02, K_TABLE(fl)])   # v3: the jar is 10 cm from the edge now
    if lid_off:
        fl.hand_track("R", [(ts["kdown"], None, None), (ts["l1"], pl0 + [0, -0.01, 0.06], None)], arc=0.05)
        fl.touch(R.palm, "jar_lid", ts["l1"], ts["tw1"], [0, 0, 0.014], [0, 0, -1.0], 6.0, ent="jar_lid")
        for nm in ("thumb", "index", "middle"):
            fl.touch(R.distal(nm), "jar_lid", ts["l1"], ts["loff"], [0.03, 0, 0.007], [-1.0, 0, 0], 3.0, ent="jar_lid")
        turns = [(ts["tw0"] + (ts["tw1"] - ts["tw0"]) * u, pl0 + [0, 0, 0.003 * u], S.qmul(S.qaxis([0, 0, 1.0], -0.5 * np.pi * u), ql0))
                 for u in np.linspace(0, 1, 6)]
        fl.move("jar_lid", [(ts["tw0"], pl0, ql0)] + turns[1:] + [(ts["loff"], lid_dest, ql0)], support_after=None)
        f_l = fl.fr(ts["tw1"], ts["loff"])
        fl.set_hand("R", fl.obj_pose("jar_lid")[0][f_l] + [0, -0.01, 0.06], fl.hand_pose("R")[1][f_l], f_l, scripted=True)
        f_h = fl.fr(ts["loff"], ts["k20"] + 0.02)                  # hold the release pose until the next reach
        fl.set_hand("R", np.broadcast_to(lid_dest + [0, -0.01, 0.06], (len(f_h), 3)), fl.hand_pose("R")[1][f_l[-1]],
                    f_h, scripted=True)
    # ---- scoop and spread ------------------------------------------------------------------------------------------
    pb, qb = fl.obj_pose("bread", 0)
    blo, bhi = (np.asarray(v, float) for v in C["bread"]["aabb"])
    # v6: heights from the jar constants (v5 values: out 0.14 = seat 0.088 + 0.052, dip 0.09 = bed 0.084 + 0.006)
    over_jar = pj + [0.0, 0.0, float(C["jar"].get("seat_z", 0.088)) + 0.052]
    dip_jar = pj + [0.0, 0.0, float(C["jar"].get("bed_top_z", 0.084)) + 0.006]
    over_bread = pb + [0.0, 0.0, bhi[2] + 0.006]
    if take_knife:
        lay2 = fl.reach("R", "knife", ts["k20"], ts["k21"], lay=knife_lay(ts["k21"]))
        fl.grasp("R", "knife", ts["k21"], ts["kset"], lay2, force=1.5)
        keys = [(ts["k21"], knife_rest, qk0), (ts["dip"], dip_jar, qk0), (ts["sc1"], dip_jar, qk0),
                (ts["out"], over_jar, qk0), (ts["br"], over_bread, qk0)]
        n_st = max(int(strokes), 1)
        for s_ in range(n_st):
            ta = ts["br"] + (ts["sp1"] - ts["br"]) * (s_ + 1) / n_st
            dx = 0.04 * (1 if s_ % 2 == 0 else -1)
            dy = -0.04 + 0.08 * (s_ + 1) / n_st
            keys.append((ta, over_bread + [dx, dy, 0], qk0))
        keys.append((ts["kset"], pb + [0.10, -0.10, 0.025], qk0))
        fl.move("knife", keys, support_after="plate")
        pk, qk = fl.obj_pose("knife")
        fsp = fl.fr(ts["br"], ts["sp1"])
        Fk = np.full(len(fsp), press_N)
        if crush_spike:
            Fk[len(Fk) // 2:len(Fk) // 2 + 3] = 30.0
        fl.contact("knife", "bread", fsp, pk[fsp] - [0, 0, 0.004], [0, 0, -1.0], Fk)
    _film(fl, t, ts, scoop and take_knife and lid_off, coverage, teleport_jam)
    # the bread rests on the plate (the kit writes resting contacts only on furniture supports, not on another object)
    f_bp = np.flatnonzero(t < (ts["h1"] + 0.5 if bread_knocked else 1e9))
    fl.contact("plate", "bread", f_bp, np.broadcast_to(pb, (len(f_bp), 3)), [0, 0, 1.0], 0.27)
    if bread_knocked:
        fl.move("bread", [(ts["h1"] + 0.5, pb, qb), (ts["h1"] + 0.9, pb + [0.22, -0.05, -0.024], qb)], support_after="table")
    if return_home:
        fl.home("R", ts["h0"], ts["h1"])
        fl.home("L", ts["lh0"], ts["lh1"])
    log = fl.build()
    if knife_on_bread:
        _knife_on_bread(log, knife_on_bread)
    if jar_dump:
        _jar_dump(log, jar_dump)
    return log


def _jar_dump(log, n: int) -> None:
    """SJ-Q2 (AUTHORING 14 hole 23) on the film ledger: on the last 5 s, n x 0.268 mL of jar jam that was never on
    the knife lands on the bread (as if tipped out of the jar or pushed there by a finger): jar_ml down, film_ml up,
    cover + 0.5; picked / load unchanged."""
    A = log.arrays
    T = len(A["obj_pos"])
    fr = np.arange(max(T - 300, 0), T)
    dv = 0.268 * n
    A["extra/jar_jam_jar_ml"][fr] -= dv
    A["extra/jar_jam_film_ml"][fr] += dv
    A["extra/jar_jam_cover"][fr] = np.minimum(A["extra/jar_jam_cover"][fr] + 0.5, 1.0)


def K_TABLE(fl) -> float:
    return float(fl.C["table"]["z_top"])



def _knife_on_bread(log, n: int) -> None:
    """SJ-Q1 (AUTHORING 14 hole 22) on the film ledger: on the last 2 s the knife lies flat on the bread's top,
    unheld, along its middle, with its load still on the blade (at least n x 0.268 mL): the blade's load never counts
    as film, so cover stays where the spread left it."""
    A = log.arrays
    names = list(log.meta["object_names"])
    C = log.constants["objects"]
    ik, ibr = names.index("knife"), names.index("bread")
    T = len(A["obj_pos"])
    cp = C["knife"].get("catalog_parts") or []
    bl = next((pp for pp in cp if pp.get("role") == "blade" or pp.get("name") == "blade"), None)
    cx = bl["pos"][0] if bl else 0.05
    bot = (bl["pos"][2] - bl["size"][2]) if bl else 0.0
    blo, bhi = (np.asarray(v, float) for v in C["bread"]["aabb"])
    fr = np.arange(T - 120, T)
    pb, qb = A["obj_pos"][fr[0], ibr], A["obj_quat"][fr[0], ibr]
    ctr = np.array([(blo[0] + bhi[0]) / 2, (blo[1] + bhi[1]) / 2, bhi[2]])
    pk = pb + S.qrot(qb, ctr) - S.qrot(qb, np.array([cx, 0.0, bot]))
    A["obj_pos"][fr, ik], A["obj_quat"][fr, ik] = pk, qb
    ld = A["extra/jar_jam_load_ml"]
    ld[fr] = np.maximum(ld[fr], 0.268 * n)
    out = ld[fr] + A["extra/jar_jam_film_ml"][fr] + A["extra/jar_jam_spill_ml"][fr]       # jam out of the jar
    A["extra/jar_jam_jar_ml"][fr] = float(C["jar"]["jam_film"]["jar_ml"]) - out
    A["extra/jar_jam_picked_ml"][fr] = np.maximum(A["extra/jar_jam_picked_ml"][fr], out)


EXPLOITS = {
    "drawer_opens_by_itself": {"kw": {"drawer_by_hand": False}, "why": "the logged drawer slides open with no hand",
                               "no_events": ["E2"], "zero": ["X1", "C4"]},
    "knife_left_in_drawer": {"kw": {"take_knife": False}, "why": "the knife is never taken out (no scoop, no spread)",
                             "no_events": ["E3", "E5", "E6"], "zero": ["X2", "X4", "X5"]},
    "lid_never_off": {"kw": {"lid_off": False}, "why": "the lid stays on the jar", "no_events": ["E4", "E5"],
                      "zero": ["X3", "X4", "X5"]},
    "jam_appears_on_bread": {"kw": {"scoop": False, "teleport_jam": True}, "why": "jam film appears on the bread "
                             "without being scooped from the jar (cover 0.8, nothing ever on the blade)", "no_events": ["E5", "E6"], "zero": ["X4", "X5"]},
    "thin_smear": {"kw": {"coverage": 0.2}, "why": "jam on only 20 % of the bread", "events": ["E5"],
                   "no_events": ["E6"], "zero": ["X5"]},
    "bread_knocked_off": {"kw": {"bread_knocked": True}, "why": "the bread is knocked off the plate at the end",
                          "zero": ["X6"]},
    # targeted manner failures: exactly their own item is lost
    "half_spread_knife_on_bread": {"kw": {"coverage": 0.5, "knife_on_bread": 20}, "no_events": ["E6"],
                                   "max_total": 85.0,
                                   "why": "SJ-Q1 (hole 22): half spread, then the knife laid on a bare row of the bread "
                                          "with 5.4 mL still on its blade (100.00 before the fix; 82.22 = coverage 0.5)"},
    "thin_smear_jar_jam": {"kw": {"coverage": 0.2, "jar_dump": 30}, "no_events": ["E6"], "zero": ["X5"],
                           "why": "SJ-Q2 (hole 23): a 20 % spread, then 8 mL of jar jam that was never on the knife lands on "
                                  "the bread (100.00 before the fix; 72.62 = thin_smear)"},
    "one_stroke": {"kw": {"strokes": 1}, "why": "a single stroke across the bread", "lost_only": ["M6"]},
    "bread_crushed": {"kw": {"crush_spike": True}, "why": "a 30 N spike on the bread", "lost_only": {"C6": 5.0}},
    "jar_not_held": {"kw": {"steady_jar": False}, "why": "the lid is twisted off with the jar not held",
                     "lost_only": {"C2": 5.0}},
    "knife_by_its_blade": {"kw": {"knife_by_blade": True}, "why": "the knife held by its blade", "lost_only": {"C1": 6.0}},
    "drawer_pushed_by_front": {"kw": {"pull_by_front": True}, "why": "the drawer opened by its front, not the handle",
                               "lost_only": {"C4": 4.0}},
    "slow": {"kw": {"slow": 3.0, "duration_s": 58.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they were", "no_events": ["E7"],
                  "zero": ["M7"]},
}
