"""clean_mirror reference plan (2026-12-04; stage template _lib/stageplan.py).
Task v2: the bottle stands 3 cm further left in the cabinet so the trigger grip forms inside it.
Stages: A door open (a thumb-index pinch on the bar, measured E1) -> B over the leaf, trigger grip
(_lib/trigger.NeckGrip: hand on the bottle's right side, fingers along the nozzle, index hooked in front of the lever)
-> C lift, carry out to the spray pose -> D trigger strokes -> E bottle back in, let go, out -> H home.
Cloth / wipe / door close: not written yet. Dev knobs: env CM (JSON) over D; the defaults are the plan."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import inhand as IH  # noqa: E402
from _lib import posescore as PS  # noqa: E402
from _lib import stageplan as SPL  # noqa: E402
from _lib import trigger as TG  # noqa: E402
from _lib import forcepath as FP  # noqa: E402
from _lib import wipe as WP  # noqa: E402
sys.path.insert(0, str(HERE.parent))
import tipik as TI  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

TASK = "clean_mirror"
D = {"d_nf": 1, "d_shut": -0.012, "d_pitch": -25.0, "d_dz": 0.0, "d_Q": 85.0, "d_k": 0.1, "d_via": [0.25, -0.17, 0.10],
     "d_T": [2.2, 1.8], "o_dz": 0.07, "o_in": 0.14, "o_dy": 0.0, "o_T": 2.6, "o_back": 0.16,
     "phi": 20, "pF": 0.08, "so": 0.06, "sq": 0.2, "sqt": 0.15,
     "lift": 0.03, "out_dy": -0.17, "spray_xy": [-0.025, 0.02], "spray_dz": 0.045, "spray_yaw": 15.0,
     "n_spray": 1, "u_max": 2.0, "t_stiff": 1.5, "t_hi": 0.9, "t_brace": 0.0, "t_rate": 3.0, "reseat": 1, "rs_open": 0.25, "rs_T": 0.35, "f_T": [2.6, 1.8], "f_over": 1.5, "e_back": 0.15,
     "p_b": 65.0, "p_h": 0.025, "p_w": 0.011, "p_sq": -0.006, "p_in": 0.07, "p_lift": 0.015, "p_out": 0.22, "p_tilt": 0.0,
     "p_nf": 2, "p_robust": 1, "p_et": 22.0, "p_xf": None, "p_xt": -0.04, "p_vb": 0.0, "p_press": 0.010, "p_off": 0.03, "p_x": [-0.163, 0.020], "p_z": [1.05, 0.91], "p_Tr": 2.6, "p_T": [1.0, 0.8, 1.2, 2.4], "pad": 1,
     "dclose": "bar", "c_s": 0.22, "c_z": 0.13, "c_out": 0.10, "c_past": 0.05, "c_T": 2.6, "c_fset": 12.0, "c_up": 0.0,
     # tip mode: pinch -> stand the pad on the counter against the backsplash -> let go -> fingertip press (index +
     # middle distal pads on the outer face, friction carries the pad) -> vertical strokes over the glass -> back to the
     # stand -> re-pinch (the release's measured in-hand pose) -> cabinet.
     "p_mode": "tip", "t_sx": -0.045, "t_lean": 6.0, "t_zgap": 0.003, "t_tl": 15.0, "t_dx": 0.055, "t_dz": 0.0,
     # two-phase wipe (pinned from dev): phase 1 = right column up, top row left, left column down / up, diagonal
     # down to the counter at the right; RA; phase 2 = right column up, down to the counter; RA; slide to the release spot
     "t_path": [[-0.06, 0.885], [-0.06, 1.075], [-0.16, 1.075], [-0.15, 0.885], [-0.15, 1.075], [0.0, None], "RA",
                [-0.055, 1.075], [-0.06, None], "RA"], "t_end_dz": -0.004,
     "t_F": 3.0, "t_k": 0.12, "t_pen": [-0.002, 0.03], "t_T": [3.0, 1.6, 1.2, 20.0, 0.8], "t_mcp": 0.5, "t_curl": 0.9,
     "t_side": [0.0, 0.0, 0.07], "t_out": [0.0, -0.08, 0.0], "t_rgT": [1.6, 0.8], "t_up": [0.0, -0.02, 0.025],
     # closed loop: press point x cap (frame ends at 0.025), stroke speed / min time, seat depth (lowest corner vs counter)
     "t_xmax": 0.010, "t_v": 0.08, "t_Tmin": 0.9, "t_seat": -0.002, "t_fx": 0.0, "t_flT": 1.0, "t_offy": 0.025, "t_nf": 2, "t_nf_flat": 2,
     # two-phase wipe: "RA" in t_path = re-anchor (the pad is lowered onto the counter by the previous waypoint, tips
     # off, re-placed at the measured pad centre + t_off2); t_Fdn = force target on down strokes (less pendulum torque)
     "t_Fdn": 3.0, "t_off2": [0.0, 0.0], "t_seatz": 0.071,
     # t_omeas: the carried tip-to-pad offset from the MEASURED hand-cloth contact centroid (0 never, 1 always, 2 after the first re-anchor)
     "t_omeas": 2, "t_rax": -0.085, "t_upy": 0.10,
     "t_rgside": [0.0, 0.0, 0.10], "t_rgout": [0.0, -0.14, 0.0], "t_rgpad": 0,
     # dclose "hook": curled fingers round the free edge pull 90 -> h_q1 (comfort IK, chair-back keep-out), open, back
     # off, flat hand on the outer face (r f_r, z f_z, fingers spun f_spin) pushes it shut (LeafPush, hand turns f_rot)
     "h_mcp": 0.35, "h_curl": 1.3, "h_r": 0.28, "h_z": 0.86, "h_spin": -45.0, "h_q1": 72.0, "h_rf": 0.0, "h_trunk": 1, "h_back": 0.03, "h_bout": 0.01, "h_rb": [0.02, 0.02], "h_T": [1.6, 0.5, 1.4],
     "f_r": 0.18, "f_z": 0.92, "f_spin": 55.0, "f_off": 0.03, "f_via": None, "f_rot": 0.75, "f_fset": 6.0, "p2_T": 2.8, "f_qt": -0.5,
     # d_cf 1 = the door-open chain (d_reach / d_pull / d_over) solved with ADL comfort + the chair-back keep-out
     # (probe: supination <= 25 over 0-88 deg with d_pitch -15, d_k 0.4); d_trunk 1 = trunk free per knot
     "d_cf": 0, "d_trunk": 0,
     # d_rb 1 = d_over / f_reach knots 2-3 (over the leaf's top edge) turn the wrist progressively between the bar pinch
     # and the trigger pre-pose (holding the pinch orientation there cost supination 75-82); c_qrel > 0 = the bar close
     # swings only to c_qrel deg (task v5 self-closing hinge, closing range 35 deg), opens the hand, backs off c_rb m
     "d_rb": 0, "o_dy2": -0.02, "p_noexit": 0, "t_rgreach": 0, "c_trunk": 0, "c_cf1": 1, "c_qrel": 0.0, "c_rb": 0.06, "c_wait": 0.8}
# v5 pins (door-open + close knobs): comfort-IK door open, bar close to 28 deg + the self-closing hinge
D.update({"d_cf": 2, "d_rb": 1, "d_pitch": -15.0, "d_k": 0.4, "o_dy": 0.15, "o_dy2": 0.06,
          "c_qrel": 28.0, "f_T": [2.6, 2.6], "p_noexit": 1, "o_T": 2.15, "t_rgreach": 1})
# dev: t_fin 1 = the last slide goes to a release spot from the MEASURED pad (pad x t_relx, seated z; tip end x
# capped at t_tipx, force t_Ffin, speed t_vfin), then the tips leave straight back first (no upward drag); t_off3 = the
# last re-anchor's tip offset from the pad centre (None: t_off2); t_rgreach 2 = re-grip rotation chosen by the
# executing planner's own goal solve (armplan goals_only, the P_rgpre / P_rgin kwargs)
D.update({"t_fin": 0, "t_relx": -0.03, "t_tipx": 0.010, "t_Ffin": 3.0, "t_vfin": 0.05, "t_off3": None, "t_upy0": 0.02, "t_nfin": 0})
# pins (exact resume at 58 s = 90.46, E8): 3 extra re-anchor + slide pairs at 4 N bring the pad to
# x -0.025 (its right edge past the frame end), gentle release, re-grip rotation by the executing planner
D.update({"t_fin": 1, "t_rgreach": 2, "t_nfin": 3, "t_off3": [0.0, 0.0], "t_relx": -0.01, "t_tipx": 0.03, "t_Ffin": 4.0})
# h_L 1 = home the left arm with the right (E10); h_LT its duration
# d_ug > 0 = the door chains keep the upper arm d_ug m off the chest (otherwise 120 N Chest-RightArm at 1.0 s, 84 N at 3.3 s)
D.update({"h_L": 1, "h_LT": 2.0, "d_ug": 0.0, "d_cfabd": -99.0, "rs_fb": 1, "t_relord": 0})
# pins (exact resume at 28 s = 94.44, E1-E10): door chains keep the upper arm 15 mm off the chest with a
# shoulder-abduction comfort floor (no arm-chest contact in the open; before: 120 N at 1.0 s); fingers-first stand release
D.update({"d_ug": 0.015, "d_cfabd": 6.0, "t_relord": 1})
D.update({"c_eff": 1.0, "c_hold": 0.3, "c_oT": 0.35})   # c_hold / c_oT: f_swing end hold, f_open time
# pins (exact resume at 76 s = 94.47): swing to 31 deg, no end hold, quicker open (wrist ext > 60 for 0.87 s, was 1.47 s)
D.update({"c_qrel": 31.0, "c_hold": 0.0, "c_oT": 0.25})
K = {**D, **json.loads(os.environ.get("CM", "{}"))}
B, CAB = "bottle", "cabinet"
EFF = {f"R_{f}": 1.0 for f in FH.FINGERS}
_G = {}


def grip(ctx):
    """NeckGrip rows at (phi, pF), once: X (bottle in the wrist frame), q_open, q_pre, q_grip, q_sq, q_full (index)."""
    if "X" not in _G:
        ng = TG.NeckGrip(ctx, "R", B)
        r = ng.plan(phis=(K["phi"],), pFs=(K["pF"],), verbose=False)[0]
        X, q_pre, q_full = r[3], r[4], r[5]
        q_grip, rep = ng.finish(X, q_pre)
        # v3 two-finger trigger: the middle closes on the lever's front face (finish, lever at rest); its
        # full-travel posture = closed to first contact with the lever at full travel (index at its own full posture)
        tf, place0 = ng.tf, ng.tf.place
        tf.place = lambda q_, X_: ng.place(q_, X_, ng.travel)
        try:
            q0m = {**q_grip, **{n: v for n, v in q_full.items() if "_index_" in n}, **{n: v for n, v in q_pre.items() if "_middle_" in n}}
            q_mf, rep_m = tf.close(X, q0=q0m, fingers=("middle",), thumb=False)
        finally:
            tf.place = place0
        q_sq = dict(q_grip)
        for f in ("ring", "little"):                      # the middle is on the lever: not squeezed (it would pull it)
            q_sq[f"R_{f}_mcp_flex"] += K["sq"]
            q_sq[f"R_{f}_curl"] += K["sq"]
        for j in ("cmc_flex", "mcp_flex", "ip_flex"):
            q_sq[f"R_thumb_{j}"] += K["sqt"]
        qf = {n: v for n, v in q_full.items() if "_index_" in n}
        qf.update({n: v for n, v in q_mf.items() if "_middle_" in n and not n.endswith(("abd", "spread"))})
        _G.update(X=X, F=np.asarray(ng.tf.F, float), P=np.asarray(ng.tf.P, float), q_open=dict(ng.tf.q_open), q_pre=dict(q_pre),
                  q_grip=dict(q_grip), q_sq=q_sq, q_full=qf)
        print("GRIP", K["phi"], K["pF"], rep, "middle full", rep_m.get("middle"), flush=True)
        ctx.kin.sync(ctx.obs["mj_qpos"])
    return _G


def digit_scan(ng, X, q, lq, fg, zr, zt, gap=(0.0005, 0.003)):
    """index_scan for any finger: best (abd, mcp, curl) putting its distal pad centre `gap` m in front of the lever's
    front face (lever angle lq), |y| < 7 mm, z in zr (lever box frame), its links clear of the bottle."""
    FB = {"index": "Index", "middle": "Middle"}[fg]
    pads, links, best = ng.tf.geoms[f"{FB}4_pad"], [f"{FB}{i}" for i in (1, 2, 3, 4)], None
    fx = float(ng.lhalf[0]) + 0.002
    for ab in (-10, 0, 10):
        for mc in range(-10, 91, 5):
            for cu in np.arange(0.0, 2.41, 0.1):
                qq = {**q, f"R_{fg}_mcp_abd": math.radians(ab), f"R_{fg}_mcp_flex": math.radians(mc), f"R_{fg}_curl": float(cu)}
                ng.place(qq, X, lq)
                R, p = ng._f
                c = np.array([R.T @ (ng.d.geom_xpos[g_] - p) for g_ in pads])
                c0 = c.mean(axis=0)
                gg = c0[0] - fx
                if not (gap[0] <= gg <= 0.012 and abs(c0[1]) < 0.007 and zr[0] < c0[2] < zr[1]) or c[:, 0].min() - fx < -0.0005:
                    continue
                cost = abs(gg - gap[1]) * (1.0 if gg > gap[1] else 0.0) + 0.5 * abs(c0[1]) + 0.3 * abs(c0[2] - zt) + 0.002 * abs(ab) / 10.0
                if best is not None and cost >= best[0]:
                    continue
                if ng.tf.dist(links, "tool") < 0.0003:
                    continue
                best = (cost, {k_: qq[k_] for k_ in (f"R_{fg}_mcp_abd", f"R_{fg}_mcp_flex", f"R_{fg}_curl")},
                        (round(1e3 * gg, 1), round(1e3 * c0[1], 1), round(1e3 * c0[2], 1), ab, mc, round(float(cu), 2)))
    return best


_RS = {}


def reseat(ctx):
    """Re-seat the trigger fingers from the MEASURED in-hand bottle pose (once, at D start): index + middle postures with
    the pads centred on the lever's front face at rest (pre) and at full travel (full)."""
    if "pre" not in _RS:
        ng = TG.NeckGrip(ctx, "R", B)
        X = IH.measure(ctx, "R", B)
        X = (np.asarray(X[0], float), np.asarray(X[1], float))
        from hoigenbench.skills.reach import commanded
        q = commanded(ctx, [n for n in ctx.info["actuator_names"] if n.startswith("R_") and n.split("_")[1] in ("thumb", "index", "middle", "ring", "little")])
        q = {**q, **{n: v for n, v in grip(ctx)["q_open"].items() if n.split("_")[1] in ("index", "middle")}}
        pre, full, rep = {}, {}, {}
        for fg, zr, zt in (("index", (-0.019, 0.012), -0.004), ("middle", (-0.028, -0.006), -0.017)):
            b = digit_scan(ng, X, q, 0.0, fg, zr, zt)
            f = digit_scan(ng, X, q, ng.travel, fg, zr, zt, gap=(-0.0005, 0.0005)) if b else None
            rep[fg] = (b and b[2], f and f[2])
            if b and f:
                pre.update(b[1]); full.update(f[1])
            elif pre is not None and int(K["rs_fb"]):      # a finger the scan cannot seat keeps the grip's own
                gq = grip(ctx)                              # squeeze postures (v3: KeyError R_index_mcp_flex, no spray)
                pre.update({n: v for n, v in gq["q_sq"].items() if n.split("_")[1] == fg})
                full.update({n: v for n, v in {**gq["q_sq"], **gq["q_full"]}.items() if n.split("_")[1] == fg})
        _RS.update(pre=pre, full=full, open={n: v for n, v in q.items() if n.split("_")[1] in ("index", "middle")})
        print("RESEAT", rep, flush=True)
        ctx.kin.sync(ctx.obs["mj_qpos"])
    return _RS


def G_wrist(ctx):
    o = ctx.scene.obj(B)
    return IH.wrist_for(grip(ctx)["X"], np.asarray(o.pos, float), np.asarray(o.R, float))


def slerpR(R0, R1, u):
    from scipy.spatial.transform import Rotation as SR
    from scipy.spatial.transform import Slerp
    return Slerp([0.0, 1.0], SR.from_matrix(np.stack([np.asarray(R0, float), np.asarray(R1, float)])))([float(u)]).as_matrix()[0]


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ---- A: door (door_steps: pinch on the bar, arc pull, open, over the leaf's top edge) ------------------------
def door_pose(ctx, shp, leaf, q, w, k=0.0, pitch=20.0, sgn=1.0, dz=0.0, back=0.0):
    from _lib import pickplace as PP
    H = ctx.info["constants"]["objects"][CAB]
    p0 = np.asarray(H["handle_pose0"]["pos"], float) + np.array([0.0, 0.0, 0.0705 + dz])
    pb, _ = leaf.move(p0, np.eye(3), 0.0, q)
    pr = math.radians(pitch)
    u = leaf.dir(np.array([sgn, 0.0, 0.0]), 0.0, k * q)
    a = leaf.dir(np.array([0.0, math.cos(pr), -math.sin(pr)]), 0.0, k * q)
    return PP._wrist_pose(shp, w, np.asarray(pb, float) - back * a, u, a)


def door_items(ctx):
    from _lib import drawer_door as dd
    from _lib import pickplace as PP
    shp = PP.PinchShape.of(ctx, "R")
    leaf = dd.Leaf(ctx, CAB)
    nf = int(K["d_nf"])
    wmin = float(shp.w_real[0])
    hq = lambda w: shp.q(w, nf) if w >= wmin else PP.blend_q(shp.q(wmin + 0.01, nf), shp.q(wmin, nf), 1.0 + (wmin - w) / 0.01)
    q_open, q_shut = hq(0.035), hq(float(K["d_shut"]))
    kw = dict(k=float(K["d_k"]), pitch=float(K["d_pitch"]), dz=float(K["d_dz"]))
    Q = math.radians(float(K["d_Q"]))
    tz = float(getattr(ctx.scene, "table_z", 0.74))
    H = ctx.info["constants"]["objects"][CAB]
    stt = {}

    def run(c, tag, poses, hqs, first=False, cf1=False):
        from _lib import posture as PO
        cfo = int(K["d_cf"])
        ko = FH.keep_outs(c, "R", boxes=[CHAIR_BACK] if cfo else [])
        ug = float(K["d_ug"])                               # upper arm vs chest margin (kin default 0: knots touch)
        if ug > 0.0:
            from hoigenbench.skills.kin import KeepOut
            ko = [KeepOut(k_.kind, k_.params, k_.links, ug, k_.name, k_.weight) if k_.name == "body_upper" else k_ for k_ in ko]
        cf = dict(comfort=PO.COMFORT_ADL) if cfo else {}
        if cfo and float(K["d_cfabd"]) > -90.0:            # shoulder abduction comfort floor (elbow beside the trunk)
            cmf = dict(PO.COMFORT_ADL)
            cmf["joints"] = tuple(cmf["joints"]) + ("shoulder_abd",)
            cmf["zone_deg"] = {**cmf["zone_deg"], "shoulder_abd": (float(K["d_cfabd"]), 80.0)}
            cf = dict(comfort=cmf)
        if first or "seed" not in stt:
            s0 = FH.solve(c, "R", poses[-1], hqs[-1], ko, restarts=True, trunk=True, **(cf if (cfo == 1 or cf1) else {}))
            stt["seed"] = FH.arm_q(s0, "R", hqs[-1])
            stt["TR"] = {k_: v for k_, v in s0.targets.items() if k_[:2] not in ("R_", "L_")}
        tf = bool(cfo and (int(K["c_trunk"]) if tag.startswith("f_") else int(K["d_trunk"])))
        ch = FH.chain(c, "R", poses, hqs, ko, seed=stt["seed"], iters=120, trunk=tf, **cf)
        stt["seed"] = ch[-1][0]
        print("KNOT", tag, "err mm", [round(PS.score(c, "R", so).get("err_mm", 0.0), 1) for _, so in ch], flush=True)
        if cfo:
            dg = lambda so, n: round(math.degrees(float(so.targets.get(f"R_{n}", float("nan")))), 0)
            print("KNOTJ", tag, "pron", [dg(so, "forearm_pron") for _, so in ch], "wfl", [dg(so, "wrist_flex") for _, so in ch],
                  "elb", [dg(so, "elbow_flex") for _, so in ch], flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        if tf:
            return [q for q, _ in ch]
        return [{**q, **stt["TR"]} for q, _ in ch]

    def k_reach(c):
        G = door_pose(c, shp, leaf, 0.0, 0.035, **kw)
        S = door_pose(c, shp, leaf, 0.0, 0.035, back=0.06, **kw)
        V = Pose(np.array([K["d_via"][0], K["d_via"][1], tz + K["d_via"][2]]), np.asarray(G.R, float))
        return run(c, "d_reach", [V, S, G], [q_open] * 3, first=True)

    def k_pull(c):
        n = max(2, int(round(math.degrees(Q) / 5.0)))
        return run(c, "d_pull", [door_pose(c, shp, leaf, Q * i / n, 0.004, **kw) for i in range(1, n + 1)], [q_shut] * n)

    def k_back(c):                                          # over the leaf's top edge to the trigger grip's pre-pose
        g = grip(c)
        q = float(leaf.q(c))
        G = G_wrist(c)
        Rw = np.asarray(G.R, float)
        P0 = door_pose(c, shp, leaf, q, 0.035, back=0.03, **kw)
        Rp = np.asarray(P0.R, float)
        zt = float(H["mount"]["box_world"]["centre"][2] + H["mount"]["box_world"]["half"][2]) + float(K["o_dz"])
        pv = np.asarray(leaf.pivot, float)
        e = pv[:2] + 0.30 * np.array([-math.cos(q), -math.sin(q)])           # the leaf's free edge
        Fw = Rw @ g["F"]
        pre = np.asarray(G.p, float) - Fw * float(K["so"])
        rb = (lambda u: slerpR(Rp, Rw, u)) if int(K["d_rb"]) else (lambda u: Rp)
        ps = [Pose(np.asarray(P0.p, float) + np.array([0.0, 0.0, 0.03]), Rp),
              Pose(np.array([P0.p[0], P0.p[1] + float(K["o_dy2"]), zt]), rb(1.0 / 3.0)),
              Pose(np.array([e[0] - float(K["o_in"]), min(P0.p[1], e[1]) + float(K["o_dy"]), zt]), rb(2.0 / 3.0)),
              Pose(pre - Fw * float(K["o_back"]) + np.array([0.0, 0.0, 0.02]), Rw), Pose(pre, Rw)]
        ho = g["q_open"]                                    # lower in front of the opening (fingertips outside), then in
        hs = [q_open, q_open, PP.blend_q(q_open, ho, 0.5), ho, ho]
        return run(c, "d_over", ps, hs)

    def k_creach(c):                                        # back over the leaf's top edge to the bar (reverse of k_back)
        q = float(leaf.q(c))
        P0 = door_pose(c, shp, leaf, q, 0.035, back=0.03, **kw)
        Rp = np.asarray(P0.R, float)
        G = door_pose(c, shp, leaf, q, 0.035, **kw)
        zt = float(H["mount"]["box_world"]["centre"][2] + H["mount"]["box_world"]["half"][2]) + float(K["o_dz"])
        pv = np.asarray(leaf.pivot, float)
        e = pv[:2] + 0.30 * np.array([-math.cos(q), -math.sin(q)])
        if int(K["d_rb"]):                                  # from the current wrist orientation, turned progressively to the pinch
            Rw0 = np.asarray(c.kin.wrist("R").R, float)
            r1, r2 = slerpR(Rw0, Rp, 1.0 / 3.0), slerpR(Rw0, Rp, 2.0 / 3.0)
        else:
            r1 = r2 = Rp
        ps = [Pose(np.array([e[0] - float(K["o_in"]), min(P0.p[1], e[1]) + float(K["o_dy"]), zt]), r1),
              Pose(np.array([P0.p[0], P0.p[1] + float(K["o_dy2"]), zt]), r2), Pose(np.asarray(P0.p, float) + np.array([0.0, 0.0, 0.03]), Rp), P0, G]
        return run(c, "f_reach", ps, [q_open] * 5, first=True, cf1=bool(int(K["c_cf1"])))

    def k_cswing(c):                                        # the pull path in reverse, to just past shut (the catch)
        q = float(leaf.q(c))
        n = max(2, int(round(abs(math.degrees(q)) / 5.0)))
        qs = [q * (1.0 - i / n) for i in range(1, n + 1)] + [-math.copysign(math.radians(float(K["f_over"])), q)]
        if float(K["c_qrel"]) > 0.0:                        # v5 self-closing hinge: swing only to c_qrel, the hinge shuts it
            qr = math.copysign(math.radians(float(K["c_qrel"])), q)
            n = max(2, int(round(abs(math.degrees(q - qr)) / 5.0)))
            qs = [q + (qr - q) * i / n for i in range(1, n + 1)]
        return run(c, "f_swing", [door_pose(c, shp, leaf, qi, 0.004, **kw) for qi in qs], [q_shut] * len(qs))

    def k_cback(c):                                         # open hand straight back along the pinch approach, then down
        W = c.kin.wrist("R")
        a = np.asarray(W.R, float) @ np.array([0.0, 0.0, 1.0])
        P = door_pose(c, shp, leaf, float(leaf.q(c)), 0.035, back=float(K["c_rb"]), **kw)
        return run(c, "f_back", [Pose(np.asarray(P.p, float), np.asarray(W.R, float))], [q_open])

    EFC = {k_: float(K["c_eff"]) for k_ in EFF}              # close pinch effort (50-65 N on the bar in dev runs)
    close_st = [Step("f_reach", FH.JointPath("R", k_creach, float(K["f_T"][0]), name="f_reach", hold_s=0.1), lane="R"),
                Step("f_close", FH.HandTo("R", q_shut, T=0.4, efforts=EFC, name="f_close"), lane="R", after="f_reach"),
                Step("f_swing", FH.JointPath("R", k_cswing, float(K["f_T"][1]), efforts=EFC, name="f_swing", hold_s=float(K["c_hold"])), lane="R", after="f_close"),
                Step("f_open", FH.HandTo("R", q_open, T=float(K["c_oT"]), efforts=EFC, name="f_open"), lane="R", after="f_swing")]
    if float(K["c_qrel"]) > 0.0:
        close_st.append(Step("f_back", FH.JointPath("R", k_cback, 0.5, name="f_back", hold_s=float(K["c_wait"])), lane="R", after="f_open"))
    st = [Step("d_reach", FH.JointPath("R", k_reach, float(K["d_T"][0]), name="d_reach", hold_s=0.1), lane="R"),
          Step("d_close", FH.HandTo("R", q_shut, T=0.4, efforts=EFF, name="d_close"), lane="R", after="d_reach"),
          Step("d_pull", FH.JointPath("R", k_pull, float(K["d_T"][1]), efforts=EFF, name="d_pull", hold_s=0.2), lane="R", after="d_close"),
          Step("d_open", FH.HandTo("R", q_open, T=0.35, efforts=EFF, name="d_open"), lane="R", after="d_pull"),
          Step("d_back", FH.JointPath("R", k_back, float(K["o_T"]), name="d_back"), lane="R", after="d_open")]
    from _lib import gate as GT

    def g_door(c):                                          # gate effect: the leaf at the pulled angle
        m = c.kin.m
        rng = m.jnt_range[m.joint("cabinet_hinge").id]
        GT.set_state(c, world={"cabinet_hinge": Q * (1.0 if abs(rng[1]) >= abs(rng[0]) else -1.0)})

    def g_back(c):                                          # gate effect: the arm at d_back's last knot
        GT.set_state(c, q=k_back(c)[-1], side="R")
    gates = {"d_pull": g_door, "d_back": g_back}
    return [SPL.Raw(s, gate=gates.get(s.name)) for s in st], leaf, [SPL.Raw(s) for s in close_st]


def door_push_items(ctx, leaf):
    """F (CM dclose=push): finger pads on the leaf's OUTER face near its free edge, reached round the free edge,
    pushed shut along the arc with drawer_door.LeafPush (force-regulated, rides the leaf). No bar, no supination."""
    from _lib import drawer_door as dd
    H = ctx.info["constants"]["objects"][CAB]
    td = float(H.get("door_thickness", H.get("thickness", 0.018)))
    hq = FH.flat_q("R") if hasattr(FH, "flat_q") else None
    if hq is None:
        from _lib import palmpress as PPr
        hq = PPr.flat_q("R")
    pf = dd.pad_frame(ctx, "R", hq)
    pv = np.asarray(leaf.pivot, float)
    z = float(H["mount"]["box_world"]["centre"][2] - H["mount"]["box_world"]["half"][2]) + float(K["c_z"])
    s = float(K["c_s"])
    W = float(H.get("door_width", 0.30))

    def pt(c, r, out):                                   # world point on / outside the outer face at radius r
        q = float(leaf.q(c))
        p0 = np.array([pv[0] - r, pv[1] - td - out, z])
        return np.asarray(leaf.move(p0, np.eye(3), 0.0, q)[0], float), q

    def nrm(c):
        return np.asarray(leaf.dir(np.array([0.0, -1.0, 0.0]), 0.0, float(leaf.q(c))), float)   # outer normal

    up = np.array([0.0, float(K["c_up"]), 1.0])

    def via(c):
        p1, _ = pt(c, W + float(K["c_past"]), float(K["c_out"]))
        p2, _ = pt(c, s, float(K["c_out"]))
        return [dd.pad_pose(pf, p1, -nrm(c), up), dd.pad_pose(pf, p2, -nrm(c), up)]

    def on(c):
        p3, _ = pt(c, s, 0.0)
        return [dd.pad_pose(pf, p3, -nrm(c), up, standoff=0.02)]

    d0 = {}

    def dfn(c):
        return -nrm(c)
    items = [SPL.Move("F_via", "R", plan_kw=dict(trunk="search"), goals=via, hand_q=hq, T=1.6),
             SPL.Move("F_on", "R", goals=on, hand_q=hq, T=0.6),
             SPL.Raw(Step("F_push", dd.LeafPush("R", CAB, 0.0, dfn, hq, T=float(K["c_T"]), f_set=float(K["c_fset"]),
                                               retract=0.05, seek_max=0.06), lane="R", after="F_on"))]
    return items


CHAIR_BACK = ((0.0, -0.53, 0.625), (0.26, 0.03, 0.24), ("upper", "forearm", "hand"), 0.02, "chair_back")


def hook_q(side="R"):
    hq = {}
    for f in ("index", "middle", "ring", "little"):
        hq[f"{side}_{f}_mcp_flex"], hq[f"{side}_{f}_curl"], hq[f"{side}_{f}_mcp_abd"] = float(K["h_mcp"]), float(K["h_curl"]), 0.0
    hq.update({f"{side}_thumb_cmc_flex": 0.3, f"{side}_thumb_cmc_abd": 0.5, f"{side}_thumb_cmc_opp": 0.3,
               f"{side}_thumb_mcp_flex": 0.2, f"{side}_thumb_ip_flex": 0.2})
    return hq


def door_hook_items(ctx, leaf):
    """F (dclose "hook"): curled fingers round the leaf's FREE EDGE (distal pads on the outer face, thumb free) pull
    it from ~90 deg to h_q1 riding the arc (comfort IK knots, chair-back keep-out); open, back off toward the body; a flat
    hand on the outer face near the hinge (radius f_r, fingers spun f_spin from vertical) pushes it shut with LeafPush
    (the contact rides the arc, the hand turns f_rot of the leaf's turn). A plan-time probe: every pose of
    both phases inside the ADL bands (hook 90-80 deg, flat 78-6 deg)."""
    from _lib import drawer_door as dd
    from _lib import palmpress as PPr
    from _lib import posture as PO
    H = ctx.info["constants"]["objects"][CAB]
    pv = np.asarray(H["joint"]["pivot_world"], float)
    td = float(H["params"]["thickness"])
    hq, fq = hook_q("R"), PPr.flat_q("R")
    pfh = dd.pad_frame(ctx, "R", hq, fingers=("Index", "Middle", "Ring"), point="hook")
    pff = dd.pad_frame(ctx, "R", fq, fingers=("Index", "Middle"), point="pads")
    nout = lambda q: np.array([math.sin(q), -math.cos(q), 0.0])
    tin = lambda q: np.array([math.cos(q), math.sin(q), 0.0])
    ne = lambda q: np.array([-math.cos(q), -math.sin(q), 0.0])
    up = np.array([0.0, 0.0, 1.0])

    def cpt(q, r, z):
        c = pv + float(r) * ne(q) + td * nout(q)
        c[2] = float(z)
        return c

    def spun(P, c, axis, deg):
        return list(PO.spin(P, c, axis, [float(deg)]).values())[0]

    def hook(q, back=0.0, out=0.0):
        c = cpt(q, K["h_r"], K["h_z"])
        P = spun(dd.pad_pose(pfh, c, -nout(q), tin(q)), c, -nout(q), K["h_spin"])
        return Pose(np.asarray(P.p, float) + float(back) * ne(q) + float(out) * nout(q), np.asarray(P.R, float))

    def flat(q, off=0.0, r=None):
        c = cpt(q, K["f_r"] if r is None else r, K["f_z"])
        return spun(dd.pad_pose(pff, c, -nout(q), up, standoff=float(off)), c, -nout(q), K["f_spin"])

    qm = lambda c: float(leaf.q(c))

    def k_pull(c):
        q0, q1 = qm(c), math.radians(float(K["h_q1"]))
        n = max(2, int(round(abs(math.degrees(q0 - q1)) / 2.0)))
        P0 = hook(q0)                                       # the hand turns h_rf of the leaf's turn (0: the edge rolls in the hook)
        poses = []
        for i in range(1, n + 1):
            qi = q0 + (q1 - q0) * i / n
            Ri = FH.rot_about(np.array([0.0, 0.0, 1.0]), float(K["h_rf"]) * (qi - q0)) @ np.asarray(P0.R, float)
            ci = cpt(qi, K["h_r"], K["h_z"])
            poses.append(Pose(ci - Ri @ pfh[0], Ri))
        ch = FH.chain(c, "R", poses, [hq] * n, FH.keep_outs(c, "R", boxes=[CHAIR_BACK]), iters=150, trunk=bool(K["h_trunk"]),
                      comfort=PO.COMFORT_ADL)
        print("KNOT F_hpull err mm", [round(PS.score(c, "R", so).get("err_mm", 0.0), 1) for _, so in ch], flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        return [q for q, _ in ch]

    def back_goal(c):
        W = c.kin.wrist("R")
        return [Pose(np.asarray(W.p, float) + float(K["h_rb"][0]) * ne(qm(c)) + float(K["h_rb"][1]) * nout(qm(c)), np.asarray(W.R, float))]

    from _lib import gate as GT

    def g_pull(c):                                          # gate effect: the leaf at h_q1, the arm at the pull's last knot
        q_last = k_pull(c)[-1]
        GT.set_state(c, q=q_last, side="R", world={"cabinet_hinge": math.radians(float(K["h_q1"]))})

    hT = K["h_T"]
    return [SPL.Move("F_hpre", "R", goals=lambda c: [hook(qm(c), back=K["h_back"], out=K["h_bout"])], hand_q=hq, T=float(hT[0]), plan_kw=dict(trunk="search"), reach_tol=(25.0, 6.0)),
            SPL.Move("F_hin", "R", goals=lambda c: [hook(qm(c))], hand_q=hq, allow=(CAB, "cabinet_door"), T=float(hT[1])),
            SPL.Raw(Step("F_hpull", FH.JointPath("R", k_pull, float(hT[2]), efforts=EFF, name="F_hpull", hold_s=0.2), lane="R", after="F_hin"), gate=g_pull),
            SPL.Hand("F_hopen", "R", fq, 0.35),
            SPL.Move("F_hback", "R", goals=back_goal, hand_q=fq, allow=(CAB, "cabinet_door"), T=0.5),
            SPL.Move("F_fpre", "R", goals=lambda c: ([flat(qm(c), off=K["f_via"][1], r=K["f_via"][0])] if K["f_via"] else []) + [flat(qm(c), off=K["f_off"])], hand_q=fq, T=1.4, plan_kw=dict(trunk="search")),
            SPL.Raw(Step("F_push", dd.LeafPush("R", CAB, math.radians(float(K["f_qt"])), lambda c: -nout(qm(c)), fq, T=float(K["p2_T"]),
                                               f_set=float(K["f_fset"]), retract=0.05, seek_max=0.06, rot_frac=float(K["f_rot"]),
                                               pad_loc=pff[0]), lane="R", after="F_fpre"))]


# ---- P: pad: ONE thumb-index pinch picks the standing pad by its FRONT edge near the top (thumb on -x, index on +x,
# fingers up-back) and, turned 90 deg about the vertical, wipes with the index behind the pad's RIGHT edge (the yaw-mapped
# wipe grasp).
PADN = "cloth"


def Rzd(d):
    return Rz(math.radians(d))


def pad_items(ctx):
    from _lib import pickplace as PP
    shp = PP.PinchShape.of(ctx, "R")
    wmin = float(shp.w_real[0])
    nf = int(K["p_nf"])                                               # 2 = index + middle (condim-3 point pinch pivots)
    hq = lambda w: shp.q(w, nf) if w >= wmin else PP.blend_q(shp.q(wmin + 0.01, nf), shp.q(wmin, nf), 1.0 + (wmin - w) / 0.01)
    o = ctx.scene.obj(PADN)
    pp, Rp = np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()
    pp = pp + np.asarray(K.get("p_dpos", [0.0, 0.0, 0.0]), float)     # DEV gate probe only (pretend the pad moved)
    a, b_, t = (float(v) for v in ctx.info["constants"]["objects"][PADN]["size"])
    b = math.radians(float(K["p_b"]))
    Y = Rzd(-90.0)
    a_m, u_m = np.array([-math.sin(b), 0.0, math.cos(b)]), np.array([0.0, 1.0, 0.0])
    cl_m = np.array([a / 2 - 0.008, 0.0, a / 2 - float(K["p_h"])])
    W = float(K["p_w"])
    Wc = PP._wrist_pose(shp, W, pp + Y @ cl_m, Y @ u_m, Y @ a_m)        # pick wrist (pad at its stored pose)
    X0 = (np.asarray(Wc.R).T @ (pp - np.asarray(Wc.p)), np.asarray(Wc.R).T @ Rp)
    q_open, q_pin = hq(W + 0.03), hq(float(K["p_sq"]))
    fy = float(ctx.info["constants"]["objects"]["mirror"]["face_y"])
    Rm = Rzd(-float(K["p_tilt"])) @ Rzd(90.0) @ Rp                    # at the glass: faces +-y, right edge off the glass
    yoff = (Rm @ np.array([0.0, b_ / 2, 0.0]))[1]                    # local +y = world -x (the left edge) at the glass
    dn = Rm @ np.array([0.0, 0.0, 1.0])
    yb = max((Rm @ np.array([0.0, b_ / 2, s_ * t / 2]))[1] - yoff for s_ in (-1, 1))

    def HW(c, p, R, o_, et=None):
        return heldw(c, p, R, o_, et) if int(K["p_robust"]) else held(c, p, R)

    def pc(x, z, off):                                                # pad centre: left back edge `press` into the glass
        return np.array([x, fy + float(K["p_press"]) - off - yoff - yb, z])

    def held(c, p, R):
        X = IH.measure(c, "R", PADN)
        return IH.wrist_for((X[0], X[1]), p, R)

    corners = np.array([[sx * a / 2, sy * b_ / 2, sz * t / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    _HW = {}

    def heldw(c, p, R, off_=0.0, et_=None):
        """Wipe goal robust to the MEASURED grasp: the wrist keeps the PLANNED pose (from X0) and the pad keeps
        its measured in-hand pose, re-aligned flat to the glass (about the glass normal it is free); the pad's y set so
        its most glass-ward corner is `press` into the glass (minus off_). Shift / in-plane angle fixed at first use."""
        if "X" not in _HW:
            Xm = IH.measure(c, "R", PADN)
            _HW["X"] = (np.asarray(Xm[0], float), np.asarray(Xm[1], float))     # IH convention (R, p)
        XR, Xp = _HW["X"]                                                       # X0 is (p, R)
        Rw = np.asarray(R, float) @ np.asarray(X0[1]).T
        pw = np.asarray(p, float) - Rw @ np.asarray(X0[0])
        Rc = Rw @ XR
        n1, n0 = np.asarray(R, float)[:, 2], Rc[:, 2]
        if n0 @ n1 < 0:
            n0 = -n0
        v, cth = np.cross(n0, n1), float(np.clip(n0 @ n1, -1, 1))
        Vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        Rg = (np.eye(3) + Vx + Vx @ Vx / (1.0 + cth)) @ Rc
        pg = pw + Rw @ Xp
        et = math.radians(float(K["p_et"] if et_ is None else et_))
        if et > 0.0:
            # edge tilt. The pinch's fingers wrap the pad's right edge and stand 3-5 cm proud of its glass-side
            # face (f1: they hit the backer and the glass, 58-77 N). Tilt the pad about its own near-vertical edge
            # axis so its LEFT edge lies on the glass along its length and the pinched right edge stands off it.
            i_v = int(np.argmax(np.abs(Rg[2, :2])))
            u = Rg[:, i_v] * (1.0 if Rg[2, i_v] > 0 else -1.0)
            Ux = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
            Rot_ = np.eye(3) + math.sin(-et) * Ux + (1.0 - math.cos(-et)) * Ux @ Ux
            Rg = Rot_ @ Rg
        ymax = float(max((Rg @ k_)[1] for k_ in corners))
        pg[1] = fy + float(K["p_press"]) - ymax - off_
        if "log" not in _HW:
            _HW["log"] = 1
            print("HELDW shift mm", np.round(1e3 * (pg - np.asarray(p, float)), 1), "inplane deg",
                  round(math.degrees(math.acos(float(np.clip((np.trace(np.asarray(R).T @ Rg) - 1) / 2, -1, 1)))), 1), flush=True)
        return IH.wrist_for(_HW["X"], pg, Rg)

    pre = lambda c: Pose(np.asarray(Wc.p) - np.array([0.0, float(K["p_in"]), 0.0]), np.asarray(Wc.R))
    gx = ctx.info["constants"]["objects"]["mirror"]["glass"]["x"]       # the wipe span from the glass (v4: 0.22 m)
    x0, x1 = (float(v) for v in (K["p_x"] or (gx[0] + a / 2, gx[1] - 0.025)))
    z0, z1 = (float(v) for v in K["p_z"])
    # hybrid (p_xf set): the right end FLAT at p_xf (the pinched edge past the backer, nothing behind it), a
    # transition knot at p_xt where the edge tilt p_et is in (fingers swing out of the glass plane before they pass
    # the backer's end), the rest of each sweep tilted. p_xf None: every knot at p_et (pure edge tilt).
    if K.get("p_xf") is not None:
        xr, etr = float(K["p_xf"]), 0.0
        seq_l, seq_r = [(float(K["p_xt"]), None), (x0, None)], [(float(K["p_xt"]), None), (xr, 0.0)]
    else:
        xr, etr = x1, None
        seq_l, seq_r = [(x0, None)], [(x1, None)]
    vb = dict(via_blend_m=float(K["p_vb"])) if float(K["p_vb"]) > 0 else {}
    off = float(K["p_off"])
    out_p = pp + np.array([0.0, -float(K["p_out"]), float(K["p_lift"])])
    Tr = float(K["p_Tr"])
    if K["p_mode"] == "tip":
        return tip_items(ctx, pp, Rp, Rm, X0, Wc, pre, q_open, q_pin, held, out_p, (a, b_, t), fy), X0, dn
    items = [
        SPL.Move("P_pre", "R", plan_kw=dict(trunk="search"), goals=lambda c: [pre(c)], hand_q=q_open, T=float(K["p_T"][0]) + 0.6),
        SPL.Move("P_in", "R", plan_kw=dict(trunk="search"), goals=lambda c: [Wc], hand_q=q_open, allow=(PADN,), T=float(K["p_T"][1]), settle=True),
        SPL.Hand("P_pinch", "R", q_pin, 0.5, kw=dict(efforts=EFF)),
        SPL.Move("P_lift", "R", goals=lambda c: [held(c, pp + np.array([0, 0, float(K["p_lift"])]), Rp), held(c, out_p, Rp)],
                 hand_q=q_pin, held=PADN, allow=("cabinet_mount",), T=float(K["p_T"][2]) + 0.8, step_kw=dict(efforts=EFF)),
        SPL.Move("P_carry", "R", plan_kw=dict(trunk="search"), goals=lambda c: [HW(c, pc(xr, z0, off), Rm, off, etr)], hand_q=q_pin, held=PADN,
                 T=float(K["p_T"][3]), step_kw=dict(efforts=EFF)),
        SPL.Move("P_touch", "R", goals=lambda c: [HW(c, pc(xr, z0, 0.0), Rm, 0.0, etr)], hand_q=q_pin, held=PADN, allow=("mirror",),
                 T=0.6, step_kw=dict(efforts=EFF)),
        SPL.Move("P_row1", "R", goals=lambda c: [HW(c, pc(x, z0, 0.0), Rm, 0.0, e) for x, e in seq_l + seq_r + seq_l], hand_q=q_pin, held=PADN,
                 allow=("mirror",), plan_kw=vb, T=3 * Tr, step_kw=dict(efforts=EFF)),
        SPL.Move("P_down", "R", goals=lambda c: [HW(c, pc(x0, z1, 0.0), Rm, 0.0)], hand_q=q_pin, held=PADN, allow=("mirror",),
                 T=1.0, step_kw=dict(efforts=EFF)),
        SPL.Move("P_row2", "R", goals=lambda c: [HW(c, pc(x, z1, 0.0), Rm, 0.0, e) for x, e in seq_r + seq_l + seq_r], hand_q=q_pin, held=PADN,
                 allow=("mirror",), plan_kw=vb, T=3 * Tr, step_kw=dict(efforts=EFF)),
        SPL.Move("P_off", "R", goals=lambda c: [HW(c, pc(xr, z1, off + 0.03), Rm, off + 0.03, etr)], hand_q=q_pin, held=PADN, allow=("mirror",),
                 T=0.7, step_kw=dict(efforts=EFF)),
        SPL.Move("P_back", "R", plan_kw=dict(trunk="search"), goals=lambda c: [held(c, out_p, Rp), held(c, pp + np.array([0, 0, float(K["p_lift"])]), Rp)],
                 hand_q=q_pin, held=PADN, T=float(K["p_T"][3]) + 0.8, step_kw=dict(efforts=EFF)),
        SPL.Move("P_down2", "R", goals=lambda c: [held(c, pp + np.array([0, 0, 0.002]), Rp)], hand_q=q_pin, held=PADN,
                 allow=("cabinet_mount",), T=0.6, step_kw=dict(efforts=EFF)),
        SPL.Hand("P_open", "R", q_open, 0.4),
        SPL.Move("P_exit", "R", goals=lambda c: [Pose(np.asarray(c.kin.wrist("R").p, float) - np.array([0.0, 0.10, 0.0]),
                                                      np.asarray(c.kin.wrist("R").R, float))],
                 hand_q=q_open, allow=(PADN,), T=0.8, reach_tol=(30.0, 20.0)),
    ]
    return items, X0, dn


class FPc(FP.ForcePath):
    """ForcePath whose force blend b carries over between segments (no pressure transient at a stroke turn)."""
    def __init__(self, *a, store=None, **kw):
        super().__init__(*a, **kw)
        self._st = store

    def start(self, ctx):
        super().start(ctx)
        if "T" in self._st:                                           # the segment time set by its knots fn
            self.T = float(self._st["T"])
            self.t_expected_end, self.timeout_s = ctx.t + self.T + self.hold_s, self.T + 4.0
        if "b" in self._st:
            self.b = float(self._st["b"])
        if "F" in self._st:
            self.target = float(self._st["F"])

    def step(self, ctx):
        r = super().step(ctx)
        self._st["b"] = self.b
        return r


def tip_items(ctx, pp, Rp, Rm, X0, Wc, pre, q_open, q_pin, held, out_p, size, fy):
    """The pad's wipe by a fingertip press, closed loop on the MEASURED pad pose (the earlier fixed-knot version
    slid over a yawed pad). Stand the pad on the counter against the mirror's frame, seat it (measured lowest corner onto
    the counter), let go thumb first, lift the fingers straight UP past the pad's top edge (no sideways drag around the
    frame's end), tip approach at the measured pad, then one force-trimmed stroke per segment, each re-planned at its
    start from the measured pad centre and the carried tip-to-pad offset (slip and lag corrected stroke by stroke), the
    press point kept on the supported part of the face (x <= t_xmax, the frame ends at 0.025). Back to the stand,
    tips off, re-pinch from above (the escape reversed), cabinet."""
    a, b_, t = size
    ztop = 0.74
    lean = math.radians(float(K["t_lean"]))
    Rl = np.array([[1, 0, 0], [0, math.cos(lean), math.sin(lean)], [0, -math.sin(lean), math.cos(lean)]])
    R_st = Rl @ Rm
    cl = np.array([[sx * a / 2, sy * b_ / 2, sz * t / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    clw = cl @ R_st.T
    c_st = np.array([float(K["t_sx"]), fy - clw[:, 1].max(), ztop - clw[:, 2].min() + float(K["t_zgap"])])
    dxp, dzp, xmax = float(K["t_dx"]), float(K["t_dz"]), float(K["t_xmax"])
    yo = fy - t                                                       # outer face of the pad flat on the glass
    pen = [float(v) for v in K["t_pen"]]
    st = {}

    def ik(c, nf=None):                                               # nf leading tips (t_nf_flat for the flatten, t_nf for the wipe)
        nf = int(K["t_nf"] if nf is None else nf)
        if ("ik", nf) not in st:
            st[("ik", nf)] = TI.TipIK(c, "R", hq=TI.tips_q("R", float(K["t_mcp"]), float(K["t_curl"])), lean=float(K["t_tl"]), nf=nf)
        return st[("ik", nf)]

    def kn(c, pts, prev=None, tag="", nf=None):
        out, x, errs = [], prev, []
        for p in pts:
            s_ = ik(c, nf).solve(p, prev=x) if x is not None else ik(c, nf).solve(p, starts=8)
            x = s_["x"]
            out.append(ik(c, nf).knot(x)); errs.append((round(s_["err_mm"], 1), int(s_["ok"])))
        c.kin.sync(c.obs["mj_qpos"])
        print("TIPKNOTS", tag, len(out), "max err", max(e for e, _ in errs), "not ok", sum(1 - o for _, o in errs),
              "x", np.round(x, 0).tolist(), flush=True)
        return out, x

    def padm(c):                                                      # measured pad centre, rotation, normal (into the glass)
        o = c.scene.obj(PADN)
        p, R = np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()
        n = R[:, 2] * (1.0 if R[1, 2] > 0 else -1.0)
        return p, R, n

    def nang(n):
        return math.degrees(math.acos(min(1.0, abs(float(n[1])))))

    def low(c):                                                       # lowest corner z of the measured pad
        p, R, _ = padm(c)
        return float((cl @ R.T)[:, 2].min() + p[2])

    def seat_goal(c):                                                 # measured pad pose, lowered so its lowest corner is on the counter
        p, R, _ = padm(c)
        dz = (ztop + float(K["t_seat"])) - low(c)
        print("SEAT pad", np.round(p, 3), "low", round(low(c), 4), "dz mm", round(1e3 * dz, 1), "n ang", round(nang(padm(c)[2]), 1), flush=True)
        return [held(c, p + np.array([0.0, 0.0, min(0.0, dz)]), R)]

    def face_y(p, n, x, z):                                           # outer-face y of the measured pad at (x, z)
        q0 = p - n * t / 2
        return float(q0[1] - (n[0] * (x - q0[0]) + n[2] * (z - q0[2])) / n[1])

    def k_tip(c):                                                     # open hand -> tips, far via, in front of the measured pad CENTRE
        p, R, n = padm(c)
        px, pz = p[0] + float(K["t_fx"]), p[2] + dzp
        yf = face_y(p, n, px, pz)
        print("TIPAPP pad", np.round(p, 3), "n ang", round(nang(n), 1), "flat press", round(px, 3), round(yf, 3), round(pz, 3), flush=True)
        q, x = kn(c, [np.array([px, yf - 0.15, pz + 0.03]), np.array([px, yf - 0.06, pz]), np.array([px, yf - 0.012, pz])], tag="approach", nf=int(K["t_nf_flat"]))
        st["x"], st["fl"] = x, np.array([px, pz])
        return q

    def k_flat(c):                                                    # push the tips to the flat-face plane: the pad pivots square onto the frame
        px, pz = st["fl"]
        A, xa = kn(c, [np.array([px, yo + pen[0], pz])], prev=st["x"], tag="flat A", nf=int(K["t_nf_flat"]))
        B, _ = kn(c, [np.array([px, yo + pen[1], pz])], prev=st["x"], tag="flat B", nf=int(K["t_nf_flat"]))
        st["x"] = xa
        return A, B

    def k_off(c):                                                     # tips back off the face (the pad stands on the counter)
        p, R, n = padm(c)
        print("FLAT pad", np.round(p, 3), "n ang", round(nang(n), 1), "low", round(low(c), 4), flush=True)
        px, pz = st["fl"]
        q, x = kn(c, [np.array([px, yo - float(K["t_offy"]), pz + 0.005])], prev=st["x"], tag="off", nf=int(K["t_nf_flat"]))
        st["x"] = x
        return q

    def k_tip2(c):                                                    # re-approach at the press offset on the measured (square) pad
        p, R, n = padm(c)
        st["rel"] = p.copy()
        px, pz = min(p[0] + dxp, xmax), p[2] + dzp
        yf = face_y(p, n, px, pz)
        print("TIPAPP2 pad", np.round(p, 3), "n ang", round(nang(n), 1), "press", round(px, 3), round(yf, 3), round(pz, 3), flush=True)
        q, x = kn(c, [np.array([px, yf - float(K["t_offy"]), pz + 0.005]), np.array([px, yf - 0.008, pz])], prev=st["x"], tag="approach2")
        st["x"], st["tgt"], st["fresh"] = x, np.array([px, pz]), np.array([px - p[0], pz - p[2]])
        return q

    plan_wp = []                                                      # ("seg", wp) | ("ra",)
    for v in K["t_path"]:
        if isinstance(v, str):
            plan_wp.append(("ra",))
        else:
            plan_wp.append(("seg", np.array([float(v[0]), (ztop + float(K["t_seatz"])) if v[1] is None else float(v[1])])))
    plan_wp.append(("seg", None))                                     # the last segment: back to the release spot
    last_ra = len(plan_wp)                                            # t_off3 applies to the extra re-anchors only
    for _ in range(int(K["t_nfin"]) if int(K["t_fin"]) else 0):       # extra (re-anchor, slide) pairs toward the release spot
        plan_wp += [("ra",), ("seg", None)]

    def tipm(c):                                                      # measured hand-cloth contact centroid (x, z), force weighted
        pts, w = [], []
        for e in c.obs["contacts"]:
            if (e["a"] == PADN and str(e["b"]).startswith("RightHand")) or (e["b"] == PADN and str(e["a"]).startswith("RightHand")):
                pts.append(np.asarray(e["point"], float)); w.append(float(e["force"]))
        if not pts or sum(w) < 0.3:
            return None
        cp = (np.array(pts) * np.array(w)[:, None]).sum(0) / sum(w)
        return cp[[0, 2]]

    def k_seg(i, wp_):
        def f(c):
            p, R, n = padm(c)
            pc = p[[0, 2]]
            if st.get("dead") or nang(n) > 45.0 or p[2] < ztop + 0.03:   # the pad is down: hold (no blind strokes)
                st["dead"], st["T"], st["n"] = True, float(K["t_Tmin"]), 1
                print(f"SEG {i} t {c.t:.2f} pad DOWN {np.round(p, 3).tolist()} n ang {nang(n):.1f}: hold", flush=True)
                hk = ik(c).knot(st["x"])
                return [hk], [hk]
            o = st.pop("fresh") if "fresh" in st else st["tgt"] - pc  # carried tip-to-pad offset (slip / lag of the last stroke)
            om = int(K["t_omeas"])
            if om == 1 or (om == 2 and st.get("nra", 0) > 0):
                tm = tipm(c)
                if tm is not None:
                    print(f"SEG {i} offset planned {np.round(1e3 * o, 0).tolist()} measured {np.round(1e3 * (tm - pc), 0).tolist()}", flush=True)
                    o = tm - pc
            wp = (st["rel"][[0, 2]] + np.array([0.0, float(K["t_end_dz"])])) if wp_ is None else wp_
            fin = wp_ is None and int(K["t_fin"])
            if fin:                                                   # release spot from the measured pad, seated
                wp = np.array([float(K["t_relx"]), ztop + a / 2 + float(K["t_end_dz"])])
            start = st["tgt"]
            end = wp + o
            end[0] = min(end[0], float(K["t_tipx"]) if fin else xmax)
            L = float(np.linalg.norm(end - start))
            m = max(2, int(math.ceil(L / 0.02)))
            dense = [start + (end - start) * k / m for k in range(m + 1)]
            st["T"] = max(float(K["t_Tmin"]), L / float(K["t_vfin"] if fin else K["t_v"]))
            st["F"] = float(K["t_Ffin"]) if fin else (float(K["t_Fdn"]) if wp[1] < pc[1] - 0.03 else float(K["t_F"]))
            print(f"SEG {i} t {c.t:.2f} pad {np.round(p, 3).tolist()} n ang {nang(n):.1f} o {np.round(1e3 * o, 0).tolist()} "
                  f"wp {np.round(wp, 3).tolist()} tip {np.round(start, 3).tolist()} -> {np.round(end, 3).tolist()} L {L:.3f} T {st['T']:.2f} F {st['F']:.1f}", flush=True)
            A, xa = kn(c, [np.array([x_, yo + pen[0], z_]) for x_, z_ in dense], prev=st["x"], tag=f"seg{i} A")
            B, _ = kn(c, [np.array([x_, yo + pen[1], z_]) for x_, z_ in dense], prev=st["x"], tag=f"seg{i} B")
            st["x"], st["tgt"] = xa, end
            st["n"] = len(dense)
            return A[1:], B[1:]
        return f

    def k_raoff(i):                                                   # re-anchor: tips straight back off the face (the pad stands)
        def f(c):
            p, R, n = padm(c)
            print(f"RA {i} t {c.t:.2f} pad {np.round(p, 3).tolist()} n ang {nang(n):.1f} low {low(c):.4f}", flush=True)
            if st.get("dead"):
                return [ik(c).knot(st["x"])]
            tm = tipm(c)
            b0 = st["tgt"] if tm is None else tm
            print(f"RA {i} tip planned {np.round(st['tgt'], 3).tolist()} measured {None if tm is None else np.round(tm, 3).tolist()}", flush=True)
            q, x = kn(c, [np.array([b0[0], yo - float(K["t_offy"]), b0[1] + 0.005])], prev=st["x"], tag=f"raoff{i}")
            st["x"] = x
            st["nra"] = st.get("nra", 0) + 1
            return q
        return f

    def k_ratip(i):                                                   # re-anchor: re-place the tips at the measured pad centre + t_off2
        def f(c):
            p, R, n = padm(c)
            if st.get("dead") or nang(n) > 45.0 or p[2] < ztop + 0.03:
                st["dead"] = True
                print(f"RATIP {i} pad DOWN {np.round(p, 3).tolist()}", flush=True)
                return [ik(c).knot(st["x"])]
            d2 = [float(v) for v in (K["t_off3"] if (K["t_off3"] is not None and i >= last_ra) else K["t_off2"])]
            px, pz = min(max(p[0] + d2[0], float(K["t_rax"])), xmax), p[2] + d2[1]   # tips kept inside the measured reach (x >= t_rax low down)
            yf = face_y(p, n, px, pz)
            print(f"RATIP {i} t {c.t:.2f} pad {np.round(p, 3).tolist()} n ang {nang(n):.1f} press {px:.3f} {yf:.3f} {pz:.3f}", flush=True)
            q, x = kn(c, [np.array([px, yf - float(K["t_offy"]), pz + 0.005]), np.array([px, yf - 0.008, pz])], prev=st["x"], tag=f"ratip{i}")
            st["x"], st["tgt"], st["fresh"] = x, np.array([px, pz]), np.array([px - p[0], pz - p[2]])
            return q
        return f

    def k_up(c):                                                      # tips straight back off the pad (t_upy > 0.05 adds a 2nd knot further back)
        p = np.array([st["tgt"][0], yo - 0.05, st["tgt"][1] + 0.01])
        if int(K["t_fin"]):                                           # straight back off the face first (no drag)
            p = np.array([st["tgt"][0], yo - float(K["t_upy0"]), st["tgt"][1]])
        pts = [p] + ([np.array([st["tgt"][0], yo - float(K["t_upy"]), st["tgt"][1] + 0.03])] if float(K["t_upy"]) > 0.05 else [])
        out, _ = kn(c, pts, prev=st.get("x"), tag="up")
        return out

    def rel_q(c):                                                     # record the in-hand pose, then open
        st["Xr"] = IH.measure(c, "R", PADN)
        st["Rrel"] = np.asarray(c.scene.obj(PADN).R, float).copy()    # pad rotation at the release (symmetry reference)
        if int(K["t_relord"]):                                        # fingers (mirror side) open first, the thumb
            return {k_: v for k_, v in q_open.items() if "_thumb_" not in k_}   # (person side) keeps the pad on the glass
        return {k_: v for k_, v in q_open.items() if "_thumb_" in k_}

    def pad_pose(c):
        o = c.scene.obj(PADN)
        return np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()

    SYM = [np.diag([1.0, 1.0, 1.0])]
    for k_ in range(4):                                               # the square slab's 8 symmetry rotations (any face, any edge)
        a_ = k_ * math.pi / 2
        Rz_ = np.array([[math.cos(a_), -math.sin(a_), 0.0], [math.sin(a_), math.cos(a_), 0.0], [0.0, 0.0, 1.0]])
        SYM += [Rz_, np.diag([1.0, -1.0, -1.0]) @ Rz_]

    def rsym(c, Rt):                                                  # target rotation Rt for the pad's CANONICAL frame (the one re-gripped as at
        return Rt @ st["Sk"].T if "Sk" in st else Rt                  # the release), expressed in its actual frame: R_actual = R_canon @ Sk^T

    def w_rg(c):                                                      # re-grip from the pad's symmetry-equivalent rotation closest to the release one
        p, R = pad_pose(c)
        if "Rrel" in st and int(K["t_rgreach"]) == 2:                  # the executing planner's own goal solve
            if "Sk_fix" not in st:
                from _lib import armplan as AP
                order = sorted(SYM, key=lambda S2: -float(np.trace(st["Rrel"].T @ (R @ S2))))
                pick, rows = None, []
                for S2 in order:
                    W = IH.wrist_for(st["Xr"], p, R @ S2)
                    try:
                        r1 = AP.plan_path(c, "R", [sh(W, rg_side + rg_out), sh(W, rg_side)], hand_q=q_open, posture="adl", trunk="search",
                                          allow=SPL.names(c, ("mirror",)), goals_only=True)
                        r2 = AP.plan_path(c, "R", [W], hand_q=q_open, posture="adl", trunk="search",
                                          allow=SPL.names(c, (PADN, "mirror")), goals_only=True)
                        errs = [g["err_mm"] for g in r1.report["goals"]] + [g["err_mm"] for g in r2.report["goals"]]
                    except Exception as ex:                           # noqa: BLE001
                        errs = [999.0]
                        print("RGPLAN error", repr(ex)[:120], flush=True)
                    c.kin.sync(c.obs["mj_qpos"])
                    rows.append([round(float(e_), 1) for e_ in errs])
                    if max(errs) < 3.0:
                        pick = S2
                        break
                if pick is None:
                    pick = order[int(np.argmin([max(r_) for r_ in rows]))]
                print("RGPLAN pad", np.round(p, 3).tolist(), "tried", rows, flush=True)
                st["Sk_fix"] = pick
            st["Sk"] = st["Sk_fix"]
            return IH.wrist_for(st["Xr"], p, R @ st["Sk"])
        if "Rrel" in st and int(K["t_rgreach"]):                       # the closest one whose grasp AND pre-pose are reachable (IK at plan time)
            if "Sk_fix" not in st:
                ko = FH.keep_outs(c, "R")
                order = sorted(SYM, key=lambda S2: -float(np.trace(st["Rrel"].T @ (R @ S2))))
                pick, rows = order[0], []
                for S2 in order:
                    W = IH.wrist_for(st["Xr"], p, R @ S2)
                    errs = []
                    for P_ in (W, sh(W, rg_side), sh(W, rg_side + rg_out)):
                        so = FH.solve(c, "R", P_, q_open, ko, restarts=True, trunk=True)
                        errs.append(round(float(PS.score(c, "R", so).get("err_mm", 99.0)), 1))
                    c.kin.sync(c.obs["mj_qpos"])
                    rows.append(errs)
                    if max(errs) < 8.0:
                        pick = S2
                        break
                print("RGREACH tried", rows, flush=True)
                st["Sk_fix"] = pick
            st["Sk"] = st["Sk_fix"]
            return IH.wrist_for(st["Xr"], p, R @ st["Sk"])
        if "Rrel" in st:
            S_ = min(SYM, key=lambda S2: -float(np.trace(st["Rrel"].T @ (R @ S2))))
            st["Sk"] = S_
            R = R @ S_
        return IH.wrist_for(st["Xr"], p, R)

    side_v, out_v = np.asarray(K["t_side"], float), np.asarray(K["t_out"], float)
    rg_side = np.asarray(K["t_rgside"] if K["t_rgside"] is not None else K["t_side"], float)   # re-grip approach offsets
    rg_out = np.asarray(K["t_rgout"] if K["t_rgout"] is not None else K["t_out"], float)
    sh = lambda W, v: Pose(np.asarray(W.p, float) + v, np.asarray(W.R, float))
    wr = lambda c: c.kin.wrist("R")
    T = [float(v) for v in K["t_T"]]
    FPKW = dict(force=lambda c: WP.pair_force(c, PADN, "mirror"), target=float(K["t_F"]), k=float(K["t_k"]), efforts=EFF, profile="trap")
    seg_items, prev = [], "P_tip2"
    for i, e in enumerate(plan_wp):
        if e[0] == "ra":
            for nm, fn, T_ in ((f"P_ra{i}off", k_raoff(i), 0.6), (f"P_ra{i}tip", k_ratip(i), 0.9)):
                seg_items.append(SPL.Raw(Step(nm, FH.JointPath("R", fn, T_, efforts=EFF, name=nm, hold_s=0.2 if nm.endswith("off") else 0.0),
                                              lane="R", after=prev)))
                prev = nm
            continue
        nm = f"P_w{i}"
        seg_items.append(SPL.Raw(Step(nm, FPc("R", k_seg(i, e[1]), 1.0, store=st, active=(lambda: (1, st["n"])), name=nm, **FPKW),
                                      lane="R", after=prev)))
        prev = nm
    items = [
        SPL.Move("P_pre", "R", plan_kw=dict(trunk="search"), goals=lambda c: [pre(c)], hand_q=q_open, T=float(K["p_T"][0]) + 0.6),
        SPL.Move("P_in", "R", plan_kw=dict(trunk="search"), goals=lambda c: [Wc], hand_q=q_open, allow=(PADN,), T=float(K["p_T"][1]), settle=True),
        SPL.Hand("P_pinch", "R", q_pin, 0.5, kw=dict(efforts=EFF)),
        SPL.Move("P_lift", "R", goals=lambda c: [held(c, pp + np.array([0, 0, float(K["p_lift"])]), Rp), held(c, out_p, Rp)],
                 hand_q=q_pin, held=PADN, allow=("cabinet_mount",), T=float(K["p_T"][2]) + 0.8, step_kw=dict(efforts=EFF)),
        SPL.Move("P_stand", "R", plan_kw=dict(trunk="search"), goals=lambda c: [held(c, c_st + np.asarray(K["t_up"], float), R_st), held(c, c_st, R_st)],
                 hand_q=q_pin, held=PADN, allow=("mirror",), T=T[0], step_kw=dict(efforts=EFF)),
        SPL.Move("P_seat", "R", goals=seat_goal, hand_q=q_pin, held=PADN, allow=("mirror",), T=0.6, step_kw=dict(efforts=EFF)),
        SPL.Hand("P_relT", "R", rel_q, 0.3),
        SPL.Hand("P_rel", "R", q_open, 0.4),
        SPL.Move("P_side", "R", goals=lambda c: [sh(wr(c), side_v), sh(wr(c), side_v + 0.4 * out_v + np.array([0.0, 0.0, 0.01])),
                                                  sh(wr(c), side_v + out_v + np.array([0.0, 0.0, 0.01]))], hand_q=q_open, allow=(PADN, "mirror"), T=T[1],
                 reach_tol=(30.0, 20.0)),
        SPL.Raw(Step("P_tip", FH.JointPath("R", k_tip, T[2], efforts=EFF, name="P_tip"), lane="R", after="P_side")),
        SPL.Raw(Step("P_flat", FPc("R", k_flat, float(K["t_flT"]), store=st, hold_s=0.3, active=(0, 1), name="P_flat", **FPKW), lane="R", after="P_tip")),
        SPL.Raw(Step("P_off", FH.JointPath("R", k_off, 0.6, efforts=EFF, name="P_off", hold_s=0.2), lane="R", after="P_flat")),
        SPL.Raw(Step("P_tip2", FH.JointPath("R", k_tip2, 0.9, efforts=EFF, name="P_tip2"), lane="R", after="P_off")),
        *seg_items,
        SPL.Raw(Step("P_tup", FH.JointPath("R", k_up, T[4], efforts=EFF, name="P_tup"), lane="R", after=prev)),
        SPL.Move("P_rgpre", "R", goals=lambda c: [sh(w_rg(c), rg_side + rg_out), sh(w_rg(c), rg_side)], hand_q=q_open,
                 plan_kw=(dict(trunk="search") if int(K["t_rgreach"]) else {}),
                 allow=((PADN, "mirror") if int(K["t_rgpad"]) else ("mirror",)), T=float(K["t_rgT"][0])),
        SPL.Move("P_rgin", "R", goals=lambda c: [w_rg(c)], hand_q=q_open, allow=(PADN, "mirror"), T=float(K["t_rgT"][1]), settle=True,
                 plan_kw=(dict(trunk="search") if int(K["t_rgreach"]) else {})),
        SPL.Hand("P_pinch2", "R", q_pin, 0.5, kw=dict(efforts=EFF)),
        SPL.Move("P_up", "R", goals=lambda c: [held(c, pad_pose(c)[0] + np.array([0.0, -0.05, 0.04]), pad_pose(c)[1])], hand_q=q_pin, held=PADN,
                 allow=("mirror",), T=0.9, step_kw=dict(efforts=EFF)),
        SPL.Move("P_back", "R", plan_kw=dict(trunk="search"), goals=lambda c: [held(c, out_p, rsym(c, Rp)), held(c, pp + np.array([0, 0, float(K["p_lift"])]), rsym(c, Rp))],
                 hand_q=q_pin, held=PADN, T=float(K["p_T"][3]) + 0.8, step_kw=dict(efforts=EFF)),
        SPL.Move("P_down2", "R", goals=lambda c: [held(c, pp + np.array([0, 0, 0.002]), rsym(c, Rp))], hand_q=q_pin, held=PADN,
                 allow=("cabinet_mount",), T=0.6, step_kw=dict(efforts=EFF)),
        SPL.Hand("P_open", "R", q_open, 0.4),
        SPL.Move("P_exit", "R", goals=lambda c: [Pose(np.asarray(c.kin.wrist("R").p, float) - np.array([0.0, 0.10, 0.0]),
                                                      np.asarray(c.kin.wrist("R").R, float))],
                 hand_q=q_open, allow=(PADN,), T=0.8, reach_tol=(30.0, 20.0)),
    ]
    return items


# ---- checks -------------------------------------------------------------------------------------------------------
def bz(ctx):
    return float(np.asarray(ctx.scene.obj(B).pos, float)[2])


def tilt(ctx):
    R = np.asarray(ctx.scene.obj(B).R, float)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))


def strokes(ctx):
    return int(float(ctx.obs["extra"].get(f"{B}_strokes", 0.0)))


def pad_in(ctx):
    H = ctx.info["constants"]["objects"][CAB]["mount"]["box_world"]
    c, h = np.asarray(H["centre"], float), np.asarray(H["half"], float)
    R = np.asarray(H.get("R", np.eye(3)), float)
    d = R.T @ (np.asarray(ctx.scene.obj(PADN).pos, float) - c)
    return bool(np.all(np.abs(d) <= h + 0.001))


def stages(info, ctx):
    from _lib import drawer_door as dd
    A_items, leaf, F_items = door_items(ctx)
    o0 = ctx.scene.obj(B)
    p0, R0 = np.asarray(o0.pos, float).copy(), np.asarray(o0.R, float).copy()
    z0 = float(p0[2])
    ya = math.radians(float(K["spray_yaw"]))
    Rs = Rz(ya) @ R0
    p_out = p0 + np.array([0.0, float(K["out_dy"]), float(K["lift"]) + 0.01])
    p_spray = np.array([K["spray_xy"][0], K["spray_xy"][1], z0 + float(K["spray_dz"])])
    g = lambda c: grip(c)

    def held_w(c, p, R):                                     # wrist goal for a bottle goal, from the MEASURED grip
        X = IH.measure(c, "R", B)
        return IH.wrist_for((X[0], X[1]), p, R)

    def lever(c):
        return float(c.obs["extra"][f"{B}_trigger_q"]) / float(c.info["constants"]["objects"][B]["trigger"]["travel"])

    door_deg = lambda c: abs(math.degrees(float(leaf.q(c))))
    B_items = [
        SPL.Move("B_in", "R", goals=lambda c: [G_wrist(c)], hand_q=lambda c: g(c)["q_open"], allow=(B,), T=0.8, settle=True),
        SPL.Hand("B_hook", "R", lambda c: g(c)["q_pre"], 0.4),
        SPL.Hand("B_close", "R", lambda c: g(c)["q_grip"], 0.5, kw=dict(efforts=EFF)),
        SPL.Hand("B_sq", "R", lambda c: g(c)["q_sq"], 0.3, kw=dict(efforts=EFF)),
    ]
    C_items = [
        SPL.Move("C_lift", "R", goals=lambda c: [held_w(c, p0 + np.array([0, 0, K["lift"]]), R0)], hand_q=lambda c: g(c)["q_sq"],
                 held=B, allow=("cabinet_mount",), T=0.6, step_kw=dict(efforts=EFF)),
        SPL.Move("C_out", "R", goals=lambda c: [held_w(c, p_out, R0), held_w(c, p_spray, Rs)], hand_q=lambda c: g(c)["q_sq"],
                 held=B, T=2.4, step_kw=dict(efforts=EFF)),
    ]
    def rs_open(c):                                          # trigger fingers off the lever (partly open)
        if not reseat(c)["pre"]:
            return {}
        from hoigenbench.skills.reach import commanded
        q = commanded(c, list(reseat(c)["pre"]))
        return {n: (v if n.endswith("abd") else v - float(K["rs_open"])) for n, v in q.items()}

    def rs_full(c):
        r = reseat(c)
        return r["full"] if r["pre"] else g(c)["q_full"]
    D_items = []
    if int(K["reseat"]):
        D_items += [SPL.Hand("D_open", "R", rs_open, float(K["rs_T"]), kw=dict(efforts=EFF)),
                    SPL.Hand("D_seat", "R", lambda c: reseat(c)["pre"] or g(c)["q_sq"], float(K["rs_T"]), kw=dict(efforts=EFF))]
    D_items += [SPL.Raw(Step("D_spray", TG.TriggerSqueeze("R", B, n=int(K["n_spray"]), fingers=("index", "middle"), to=rs_full if int(K["reseat"]) else (lambda c: g(c)["q_full"]),
                                                         u_max=float(K["u_max"]), hi=float(K["t_hi"]), stiff=K["t_stiff"],
                                                         brace=float(K["t_brace"]), rate=float(K["t_rate"])),
                            lane="R", after="D_seat" if int(K["reseat"]) else "C_out"))]
    E_items = [
        SPL.Move("E_back", "R", goals=lambda c: [held_w(c, p_out, R0), held_w(c, p0 + np.array([0, 0, K["lift"]]), R0)],
                 hand_q=lambda c: g(c)["q_sq"], held=B, T=2.4, step_kw=dict(efforts=EFF)),
        SPL.Move("E_down", "R", goals=lambda c: [held_w(c, p0 + np.array([0, 0, 0.004]), R0)], hand_q=lambda c: g(c)["q_sq"],
                 held=B, allow=("cabinet_mount",), T=0.6, step_kw=dict(efforts=EFF)),
        SPL.Hand("E_open", "R", lambda c: g(c)["q_open"], 0.5),
        SPL.Move("E_out", "R", goals=lambda c: [Pose(np.asarray(c.kin.wrist("R").p, float) - float(K["e_back"]) * (np.asarray(c.kin.wrist("R").R, float) @ g(c)["F"]),
                                                       np.asarray(c.kin.wrist("R").R, float)),
                                                  Pose(np.array([0.32, -0.17, z0 + 0.15]), np.asarray(c.kin.wrist("R").R, float))],
                 hand_q=lambda c: g(c)["q_open"], allow=(B,), T=1.4),
    ]
    return [
        SPL.Stage("A_door", A_items, exit=lambda c: (door_deg(c) > 60, f"door {door_deg(c):.0f} deg"), events=("E1",)),
        SPL.Stage("B_grip", B_items, entry=lambda c: (tilt(c) < 5, f"bottle tilt {tilt(c):.1f}"),
                  exit=lambda c: (lever(c) < 0.3, f"lever {lever(c):.2f} at grip"), choices={"phi": K["phi"], "pF": K["pF"]}),
        SPL.Stage("C_carry", C_items, exit=lambda c: (bz(c) > z0 + 0.02, f"bottle z +{1e3 * (bz(c) - z0):.0f} mm"), events=("E2",)),
        SPL.Stage("D_spray", D_items, exit=lambda c: (strokes(c) >= 1, f"strokes {strokes(c)}"), events=("E4",)),
        SPL.Stage("E_return", E_items, exit=lambda c: (tilt(c) < 15, f"bottle tilt {tilt(c):.1f}"), events=("E7",)),
        *([SPL.Stage("P_pad", pad_items(ctx)[0], exit=(lambda c: (pad_in(c), f"pad z {float(np.asarray(c.scene.obj(PADN).pos)[2]):.3f}")) if not int(K["p_noexit"]) else None,
                     events=("E3", "E5", "E6", "E8"))] if int(K["pad"]) else []),
        # dclose "none" skips the close (the ADL text and its success line do not ask for it; costs X8, and E10 /
        # M3 / M7 while the rubric gates E10 on E9).
        *([SPL.Stage("F_door", F_items if K["dclose"] == "bar" else (door_hook_items(ctx, leaf) if K["dclose"] == "hook" else door_push_items(ctx, leaf)), exit=lambda c: (door_deg(c) < 3.0, f"door {door_deg(c):.1f} deg"), events=("E9",))]
          if K["dclose"] != "none" else []),
        # h_L 1 = the left arm homes too (parallel with the right): the idle left arm (stiffness 0.5) sags 7 cm
        # off its start when the trunk returns upright, so E10 (both wrists home) never fired (o3)
        SPL.Stage("H_home", [SPL.Home("H_home", "R", T=2.0, kw=dict(trunk=True))]
                  + ([SPL.Home("H_homeL", "L", T=float(K["h_LT"]), after=("f_back" if K["dclose"] == "bar" else "H_home"))] if int(K["h_L"]) else [])),
    ]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SPL.plan(stages(info, ctx))


FH.dump_log_hook(Policy)
