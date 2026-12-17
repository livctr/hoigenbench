"""wash_mug fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log: everything but the
planned water and soap builds on 3.14). The faucet lever and the soap cap are scripted as their logged joint angles
(extra/faucet_q, extra/soap_q), the sponge as its vertices (extra/sponge_verts); while scrubbing, the sponge is pressed
against the mug's inner / outer wall as a band of vertices that sweeps round it. EXPLOITS lists the fakes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
S = F.S
DEG = np.pi / 180


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 40.0):
    return F.null_log(rest(), duration_s)


def _mj(t, t0, t1):
    return F.minjerk(np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1))


def _qx(a):
    return S.qaxis([1.0, 0, 0], a)


def success_log(*, no_wet: bool = False, no_soap_squeeze: bool = False, cap_left_open: bool = False,
                scrub: str = "both", strokes: bool = True, no_rinse: bool = False, faucet_left_on: bool = False,
                rack: str = "upside_down", mug_on_counter_scrub: bool = False, lever_by: str = "R",
                slam_lever: bool = False, press_N: float = 6.0, handle_scrub: bool = False, slow: float = 1.0, return_home: bool = True,
                mech_faucet: bool = False, duration_s: float = 32.0, water_contacts: bool = True,
                dry_rinse: bool = False, cap_touch_N: float = 1.5, wand_end: str = "caddy"):
    """The scripted ideal and its variants: no_wet (the sponge never under the stream), no_soap_squeeze (the bottle
    turned over the sponge but never squeezed), cap_left_open, scrub "both" | "inside" | "none", strokes (back-and-
    forth vs one slow sweep), no_rinse, faucet_left_on, rack "upside_down" | "upright" | "counter",
    mug_on_counter_scrub (the mug left standing in the basin while scrubbed: no hand holds it), lever_by "R" | "L",
    slam_lever, press_N (summed force on the sponge while scrubbing), slow, return_home, mech_faucet (the logged lever
    rises with no hand on it)."""
    k = float(slow)
    rl = rest()
    fl = F.FakeLog(rl, max(duration_s, 30.0 * k + 2.0))
    T, t = fl.T, fl.t
    R, L = SOMA.hand("R"), SOMA.hand("L")
    C = fl.C["objects"]
    ts = {n: v * k for n, v in dict(
        lev0=0.5, lev1=1.5, lev2=2.0, sp0=2.0, sp1=3.0, wet0=4.0, wet1=5.2, spd=6.0, so0=6.0, so1=7.0, cap0=7.2,
        cap1=7.6, inv0=7.6, inv1=8.6, sq1=9.2, up1=10.0, cl0=10.0, cl1=10.4, sorel=10.6, mg0=6.0, mg1=7.5, mgup=8.5,
        sr0=10.6, sr1=11.4, scr0=12.0, scr_mid=15.0, scr1=18.0, rin0=18.0, rin1=21.0, tip1=21.8, tipb=22.4, off0=22.4,
        off1=23.0, rk0=22.4, rk1=24.4, rkrel=24.6, hR0=23.2, hR1=24.6, hL0=24.8, hL1=26.2, sdn=19.0).items()}
    # ---- faucet lever ------------------------------------------------------------------------------------------
    q = np.zeros(T)
    q = np.where(t >= ts["lev1"], 25 * DEG * _mj(t, ts["lev1"], ts["lev2"] if not slam_lever else ts["lev1"] + 0.05), q)
    if not faucet_left_on:
        q = np.where(t >= ts["off0"], 25 * DEG * (1 - _mj(t, ts["off0"], ts["off1"])), q)
    fl.set_extra("faucet_q", q)
    # v2: the built emitter's flow (linear between q_dead and q_full, constants faucet.emitter) and its
    # supply flag; dry_rinse: the supply runs dry from the rinse on (lever open, no water)
    em = C["faucet"]["emitter"]
    flow = np.clip((q - em["q_dead"]) / (em["q_full"] - em["q_dead"]), 0.0, 1.0) * em["flow_full_m3s"] * 1e6
    dry = np.zeros(T)
    if dry_rinse:
        dry[t >= ts["rin0"]] = 1.0
        flow[t >= ts["rin0"]] = 0.0
    fl.set_extra("faucet_flow_mlps", flow)
    fl.set_extra("faucet_dry", dry)
    LH = R if lever_by == "R" else L
    lever_grip = np.asarray(C["faucet"]["handle_pose0"]["pos"], float) + [0, -0.06, 0.0]
    if not mech_faucet:
        fl.hand_track(lever_by, [(ts["lev0"], None, None), (ts["lev1"], lever_grip + [0, 0, 0.02], None),
                                 (ts["lev2"], lever_grip + [0, 0, 0.045], None)], arc=0.08)
        fl.touch(LH.distal("index"), "faucet", ts["lev1"], ts["lev2"] + 0.1, [0, 0, 0.065], [0, 0, 1.0], 2.0, ent="faucet")
    if not faucet_left_on:
        fl.hand_track("R", [(ts["sdn"] + 0.4, None, None), (ts["off0"], lever_grip + [0, 0, 0.06], None),
                            (ts["off1"], lever_grip + [0, 0, 0.02], None)], arc=0.05)
        fl.touch(R.distal("index"), "faucet", ts["off0"], ts["off1"] + 0.1, [0, 0, 0.065], [0, 0, -1.0], 2.0, ent="faucet")
    # ---- sponge path (vertices) --------------------------------------------------------------------------------
    V0 = np.asarray(rl.arrays["extra/sponge_verts"][0], float)
    c0 = V0.mean(axis=0)
    out_pt = np.asarray(C["faucet"]["emitter"]["outlet"], float)       # v2: the built emitter's outlet
    under = out_pt - [0, 0, 0.10]
    if no_wet:
        under = under + [0.15, -0.12, 0.0]
    cpath = np.repeat(c0[None], T, 0)
    for t0, t1, a, b in ((ts["sp1"], ts["wet0"], c0, under), (ts["wet1"], ts["spd"], under, c0)):
        u = _mj(t, t0, t1)[:, None]
        cpath[t >= t0] = (a + (b - a) * u)[t >= t0]
    L0 = V0 - c0
    V = cpath[:, None, :] + L0[None]
    # ---- mug ----------------------------------------------------------------------------------------------------
    pm0, qm0 = fl.obj_pose("mug", 0)
    hold = np.array([-0.05, 0.25, 0.76])
    if mug_on_counter_scrub:
        hold = pm0.copy()
    under_mug = out_pt - [0, 0, 0.16]
    rack_c = np.asarray(C["rack"]["regions"]["tray"]["box_world"], float)
    rack_pt = np.array([rack_c[:, 0].mean(), rack_c[:, 1].mean(), rack_c[0, 2] + 0.096 + 0.0005])
    q_inv = S.qmul(_qx(np.pi), qm0)
    if not mug_on_counter_scrub:
        fl.reach("L", "mug", ts["mg0"], ts["mg1"], style="wrap")
        fl.grasp("L", "mug", ts["mg1"], ts["rkrel"] if rack != "counter" else ts["rkrel"], style="wrap", force=4.0)
        keys = [(ts["mg1"], pm0, qm0), (ts["mgup"], hold, qm0)]
        if not no_rinse:
            keys += [(ts["rin0"], hold, qm0), (ts["rin0"] + 0.8, under_mug, qm0), (ts["rin1"], under_mug, qm0),
                     (ts["tip1"], under_mug, S.qmul(_qx(140 * DEG), qm0)), (ts["tipb"], under_mug, qm0)]
        else:
            keys += [(ts["tipb"], hold, qm0)]
        if rack == "upside_down":
            keys += [(ts["rk1"], rack_pt, q_inv)]
            fl.move("mug", keys, support_after=None)
            fc = np.flatnonzero(t >= ts["rk1"])
            fl.contact("mug", "rack", fc, np.broadcast_to(rack_pt - [0, 0, 0.096], (len(fc), 3)), [0, 0, -1.0], 3.2)
        elif rack == "upright":
            fl.move("mug", keys + [(ts["rk1"], rack_pt - [0, 0, 0.096], qm0)], support_after=None)
            fc = np.flatnonzero(t >= ts["rk1"])
            fl.contact("mug", "rack", fc, np.broadcast_to(rack_pt - [0, 0, 0.096], (len(fc), 3)), [0, 0, -1.0], 3.2)
        else:
            fl.move("mug", keys + [(ts["rk1"], np.array([-0.30, 0.04, 0.74]), qm0)], support_after="table")
    pm, qm = fl.obj_pose("mug")
    # ---- scrubbing: the sponge band on the mug's wall --------------------------------------------------------------
    fr_s = fl.fr(ts["scr0"], ts["scr1"])
    if scrub != "none":
        n_ = len(V0)
        hh = np.linspace(0.010, 0.090, 7)
        naz = 15
        if n_ < len(hh) * naz:            # v7: the wand head logs 42 points; a 5 x 8 band, the rest repeat it
            hh, naz = np.array([0.012, 0.028, 0.045, 0.062, 0.085]), 8
        for i in fr_s:
            ph = (t[i] - ts["scr0"]) / (ts["scr1"] - ts["scr0"])
            inside = ph < 0.5 or scrub == "inside"
            r_ = 0.033 if inside else 0.043
            local = ph * 2 if ph < 0.5 else (ph - 0.5) * 2
            th0 = 2 * np.pi * local
            osc = 0.012 * np.sin(2 * np.pi * 6 * local) if strokes else 0.0
            az = th0 + np.linspace(-0.6, 0.6, naz)
            band = np.array([[r_ * np.cos(a), r_ * np.sin(a), np.clip(h + osc, 0.008, 0.092)] for h in hh for a in az])
            band = np.resize(band, (max(n_, len(band)), 3)) if len(band) < n_ else band
            V[i] = pm[i] + S.qrot(np.broadcast_to(qm[i], (n_, 4)), band[:n_])
    # the sponge in the right hand to the mug and back to the counter
    sp_mug = hold + [0.05, 0.0, 0.05]
    c_end = c0 if wand_end == "caddy" else np.array([0.19, 0.31, 0.66])   # v14: "basin" = the wand left lying in the basin
    for t0, t1, a, b in ((ts["sr1"], ts["scr0"], c0, sp_mug), (ts["scr1"], ts["sdn"], sp_mug, c_end)):
        fr = fl.fr(t0, t1)
        u = _mj(t[fr], t0, t1)[:, None]
        V[fr] = (a + (b - a) * u)[:, None, :] + L0[None]
    if wand_end != "caddy":
        V[t >= ts["sdn"]] = c_end + L0
    fl.set_extra("sponge_verts", V)
    io = fl.oi("sponge")
    fl.obj_pos[:, io] = V[:, -2]                                       # v7: the wand's frame = its tip (vertex n - 2)
    moving = np.linalg.norm(V.mean(axis=1) - c0, axis=-1) > 0.002
    fl.support["sponge"][moving] = ""
    # right hand on the sponge (pick, wet, put down; pick, scrub, put down)
    above = np.array([0.0, -0.01, 0.06])
    hq = fl.hand_pose("R", 0)[1]
    fl.hand_track("R", [(ts["lev2"] + 0.1, None, None), (ts["sp0"] + 0.9, c0 + above, None)], arc=0.06)
    for t0, t1 in ((ts["sp0"] + 0.9, ts["spd"]), (ts["sr1"], ts["sdn"])):
        fr = fl.fr(t0, t1)
        cen = V[fr].mean(axis=1)
        fl.set_hand("R", cen + above, hq, fr, scripted=True)
        f = np.full(len(fr), 2.0)
        if t0 == ts["sr1"]:
            f = np.where((t[fr] >= ts["scr0"]) & (t[fr] < ts["scr1"]), press_N / 4.0, 2.0)
        fl.contact(R.distal("thumb"), "sponge", fr, cen - [0, 0.036, 0], [0, 1.0, 0], f)
        for kk, nm in enumerate(("index", "middle", "ring")):
            fl.contact(R.distal(nm), "sponge", fr, cen + [0.02 * (kk - 1), 0.036, 0], [0, -1.0, 0], f)
    if scrub != "none":
        fl.contact("sponge" if handle_scrub else "sponge_head", "mug", fr_s, pm[fr_s] + [0, 0, 0.05], [0, 0, -1.0], press_N)   # v7: head on the mug; C5 reads this
    fl.hand_track("R", [(ts["sdn"], None, None), (ts["sr0"], None, None)])
    fl.hand_track("R", [(ts["spd"], None, None), (ts["sr1"] - 0.1, c0 + above, None)], arc=0.06)
    # ---- soap: pick, flip the cap, turn over the sponge, squeeze, back, close, set down ---------------------------
    ps0, qs0 = fl.obj_pose("soap", 0)
    top = float(V0[:, 2].max() - c0[2])                               # the sponge's top above its centre (v3: it
    over_sp = c0 + [0.0, 0.0, top + 0.03 + 0.188]                     # stands on edge in a caddy; was 0.007 lying flat)
    q_soap_inv = S.qmul(_qx(170 * DEG), qs0)
    fl.reach("R", "soap", ts["spd"], ts["so1"], style="wrap")
    fl.grasp("R", "soap", ts["so1"], ts["sorel"], style="wrap", force=3.0)
    fl.move("soap", [(ts["so1"], ps0, qs0), (ts["inv0"], ps0 + [0, 0, 0.05], qs0), (ts["inv1"], over_sp, q_soap_inv),
                     (ts["sq1"], over_sp, q_soap_inv), (ts["up1"], ps0, qs0)], support_after="table")
    cap = np.zeros(T)
    cap = np.where(t >= ts["cap0"], 150 * DEG * _mj(t, ts["cap0"], ts["cap1"]), cap)
    if not cap_left_open:
        cap = np.where(t >= ts["cl0"], 150 * DEG * (1 - _mj(t, ts["cl0"], ts["cl1"])), cap)
    fl.set_extra("soap_q", cap)
    fl.touch(R.distal("thumb"), "soap", ts["cap0"] - 0.05, ts["cap1"], [0, -0.012, 0.19], [0, 1.0, 0], cap_touch_N,
             ent="soap_part")
    if not cap_left_open:
        fl.touch(R.distal("thumb"), "soap", ts["cl0"] - 0.05, ts["cl1"], [0, -0.012, 0.19], [0, 0, -1.0], cap_touch_N,
                 ent="soap_part")
    if not no_soap_squeeze:
        fsq = fl.fr(ts["inv1"], ts["sq1"])
        p_s, q_s = fl.obj_pose("soap")
        for nm in ("index", "middle"):
            fl.contact(R.distal(nm), "soap", fsq, p_s[fsq] + S.qrot(q_s[fsq], np.broadcast_to([0.03, 0, 0.09],
                                                                                              (len(fsq), 3))),
                       [-1.0, 0, 0], 6.0)
    # ---- v2: the stream's particles touch the sponge while it is wetted and the mug while it is rinsed ----
    if water_contacts:
        if not no_wet:
            fw = fl.fr(ts["wet0"], ts["wet1"])
            fl.contact("water", "sponge_head", fw, under + [0, 0, 0.01], [0, 0, -1.0], 0.02)
        if not no_rinse:
            fm = fl.fr(ts["rin0"] + 0.8, ts["rin1"])
            if dry_rinse:
                fm = fm[:0]
            fl.contact("water", "mug", fm, under_mug + [0, 0, 0.06], [0, 0, -1.0], 0.02)
    # ---- home ---------------------------------------------------------------------------------------------------
    if return_home:
        fl.home("R", ts["hR0"], ts["hR1"])
        fl.home("L", ts["hL0"], ts["hL1"])
    return fl.build()


EXPLOITS = {
    "faucet_opens_by_itself": {"kw": {"mech_faucet": True, "faucet_left_on": True}, "why": "the logged lever rises "
                               "with no hand on it", "no_events": ["E2"], "zero": ["X1", "C4"]},
    "sponge_never_wetted": {"kw": {"no_wet": True}, "why": "the sponge is never held under the stream",
                            "no_events": ["E3", "E4"], "zero": ["X7"]},
    "sponge_beside_the_water": {"kw": {"water_contacts": False}, "why": "v2: the sponge and the mug are held where "
                                "the stream's geometry says, but no water touches them", "no_events": ["E3", "E4", "E6"],
                                "zero": ["X7", "X3"]},
    "rinsed_with_the_supply_dry": {"kw": {"dry_rinse": True}, "why": "v2: the lever is open for the rinse but the "
                                   "supply has run dry (no flow)", "events": ["E5"], "no_events": ["E6"], "zero": ["X3"]},
    "soap_not_squeezed": {"kw": {"no_soap_squeeze": True}, "why": "the bottle is turned over the sponge, never squeezed",
                          "events": ["E3"], "no_events": ["E4"], "zero": ["X7"]},
    "only_the_inside": {"kw": {"scrub": "inside"}, "why": "only the inside of the mug is scrubbed (v12: the rinse "
                        "may follow the inside scrub, so E6 fires; E5 and X2's outside half are lost)",
                        "events": ["E4", "E6"], "no_events": ["E5"]},
    "handle_rubbed_on_the_mug": {"kw": {"handle_scrub": True}, "why": "v7: the wand's handle, not its sponge head, "
                                 "touches the mug while the head passes over it", "events": ["E4"], "no_events": ["E5", "E6"]},
    "never_scrubbed": {"kw": {"scrub": "none"}, "why": "the sponge never touches the mug", "no_events": ["E5"],
                       "zero": ["X2", "C1", "C2", "C5"]},
    "not_rinsed": {"kw": {"no_rinse": True}, "why": "the mug goes from scrubbing straight to the rack",
                   "events": ["E5"], "no_events": ["E6", "E7", "E8"], "zero": ["X3", "X5"]},   # X5 too (gated on E6 since v12)
    "wand_dropped_in_the_basin": {"kw": {"wand_end": "basin"}, "why": "v14: the wand is let go over the "
                                  "basin and ends lying there instead of standing in its caddy", "zero": ["X8"]},
    "faucet_left_on": {"kw": {"faucet_left_on": True}, "why": "the water is left running", "no_events": ["E7"],
                       "zero": ["X4"]},
    "racked_upright": {"kw": {"rack": "upright"}, "why": "the mug stands upright in the rack", "no_events": ["E8"],
                       "zero": ["X5"]},
    "left_on_the_counter": {"kw": {"rack": "counter"}, "why": "the mug is set on the counter, not in the rack",
                            "no_events": ["E8"], "zero": ["X5"]},
    "cap_flipped_lightly": {"kw": {"cap_touch_N": 0.12}, "why": "v4: the flip cap turned by a finger at 0.12 N (what "
                            "its 0.004 N m hinge resists at the tab): opened and closed by a hand", "min_total": 95.0},
    "cap_grazed": {"kw": {"cap_touch_N": 0.03}, "why": "v4: hand records of 0.03 N on the cap (a quarter of what "
                   "turns it) while it opens and shuts: not by a hand", "lost_only": ["C6"]},
    "cap_left_open": {"kw": {"cap_left_open": True}, "why": "the soap cap is left open", "zero": ["X6"]},
    "mug_scrubbed_in_the_basin": {"kw": {"mug_on_counter_scrub": True, "no_rinse": True, "rack": "counter"},
                                  "why": "the mug is scrubbed where it stands in the basin, no hand holds it",
                                  "zero": ["C1"]},
    # targeted manner failures: exactly their own item is lost
    "one_slow_sweep": {"kw": {"strokes": False}, "why": "the sponge sweeps round once, no back-and-forth strokes",
                       "lost_only": ["M6"]},
    "scrubbed_too_hard": {"kw": {"press_N": 45.0}, "why": "45 N on the sponge while scrubbing", "lost_only": {"C5": 4.0}},
    "lever_slammed": {"kw": {"slam_lever": True}, "why": "the lever thrown open in 0.05 s", "lost_only": ["M8"]},
    "lever_by_the_left_hand": {"kw": {"lever_by": "L"}, "why": "the left hand turns the water on (C4 loses its half; "
                               "the right hand's reach items M5 / M3 / M4 change too: the text names the right hand)",
                               "events": ["E2"], "note": {"C4": "left"}, "min_total": 85},
    "slow": {"kw": {"slow": 3.0, "duration_s": 95.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go", "no_events": ["E9"],
                  "zero": ["M7"]},
}
