"""wipe_spill reference (2026-12-14: the spray plan, aim pose lowered + trunk-search ramp T0 4 s, spray phi renamed s_phi (it overrode the wipe phi), E5 margin lift_z, L arm parked / homed; 2026-12-07: spray first via _lib/trigger.NeckGrip + park hand-over, 98.92). First draft (2026-11-24): towel chain only (pinch out of the dispenser -> lay tilted on
the spill -> flat-hand ForceWipe -> home); the spray (bottle) and the discard (towel into
the floor can) stages were not written then.
Dev knobs (env WS, JSON) only for stage tuning; the defaults are the plan."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]                 # reference when installed; or the absolute path (run dir copy)
sys.path.insert(0, str(_ROOT))
from _lib import finehand as FH  # noqa: E402
from _lib import forcepath as FP  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import posescore as PS  # noqa: E402
from _lib import wipe  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home, Reach  # noqa: E402

D = {"F": 6.0, "stroke_T": 1.1, "lay_tilt": 25.0, "grip_load": 70.0, "k_grip": 4e-3, "depth": 0.022, "fingers": 2,
     "probe": 0, "stage": "all", "um": 0.03, "letgo": 1, "b_trunk": 1, "b_cont": None, "b_T": 1.8, "b_up": [[0.15, -0.26, 0.08], [0.17, -0.10, 0.13]], "b_own": 1, "b_so": 0.05, "home_up": [0.0, -0.02, 0.07], "home_T": 2.6, "bottle": 1, "b_h": 0.09, "b_az": -40.0, "w_shut": -0.014, "phi": 35.0, "psi": 30.0, "pen": 0.0, "pen2": 0.04, "F_t": 3.0, "k_f": 0.12, "amp": 0.07, "rows": [-0.035, 0.035, 0.0],
     "T": [1.8, 1.6, 14.0, 2.6]}  # can swing 2.6 -> 3.6 s (the towel rotated in the pinch and flung on the swing)
# spray (step 1 of the text): _lib/trigger.NeckGrip as clean_mirror (index on the 40 mm lever), aimed stroke, set back
D.update({"spray": 1, "s_park_hand": 1, "s_stiff": 1, "s_park_trunk": 1, "s_park": 1.2, "m_off": -0.2, "zc": 0.192, "rs_zt": 0.008, "t_fing": ["index", "middle"], "t_to": 0, "s_trunk": "search", "s_phi": 0, "pF": 0.09, "s_so": 0.06, "sq": 0.2, "sqt": 0.15, "s_lift": 0.05, "s_noz": [0.24, -0.05, 0.27],
          "lift_z": [0.10, 0.08], "home_L": 1, "s_slack": 17.0, "s_T": [4.0, 0.3, 0.4, 0.2, 0.6, 1.6, 1.6, 0.6, 0.5, 1.2], "n_spray": 1, "u_max": 2.0, "t_stiff": 1.5,
          "t_hi": 0.9, "t_rate": 3.0, "rs_open": 0.25, "rs_T": 0.35, "s_back": 0.10, "s_via": [[0.15, -0.26, 0.08], [0.20, -0.10, 0.14]]})
SP = {**D, **json.loads(os.environ.get("WS", "{}"))}

# the forearm's table keep-out saturates the IK while pressing (27-51 N slam at the first stroke): drop it
_ko0 = wipe.surface_keep_outs
wipe.surface_keep_outs = lambda ctx, side, tool, surface="table": [k for k in _ko0(ctx, side, tool, surface) if k.name != surface]


def rx(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


EFF0 = None
U0, A0 = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])


class Policy(PlanPolicy):
    def build(self, info, ctx):
        C = info["constants"]["objects"]
        spill = np.asarray(C["spill"]["centre"], float)
        zt = float(info["constants"]["table"]["z_top"])
        sx, sy, sz = C["towel"]["size"]                      # 0.10 wide (x), 0.003 thick (y), 0.09 tall (z)
        tilt = float(SP["lay_tilt"])

        def grasp(c):                                        # pads on the towel's two faces, 15 mm under its top edge
            o = c.scene.obj("towel")
            R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
            return {"c": p + R @ np.array([0.0, 0.0, 0.5 * sz - float(SP["depth"])]), "u": R[:, 1].copy(),
                    "a": -R[:, 2], "w": float(sy), "fingers": int(SP["fingers"])}

        # laid tilted: far edge on the counter, the pinched (near) edge up, so the thumb under it clears the counter
        lay = Pose(np.array([spill[0], spill[1], zt + 0.5 * sz * math.sin(math.radians(tilt)) + 0.002]), rx(90.0 - tilt))

        if SP["probe"]:                                      # plan-time rows: held-towel wipe poses (tilt phi, yaw psi)
            shp = PP.PinchShape.of(ctx, "R")
            ko = FH.keep_outs(ctx, "R", table=False)
            hq = shp.q(0.004, 2)
            for phi in SP.get("phis", (30, 45, 60, 75)):
                for psi in SP.get("psis", (0, 30, 60)):
                    R = PP.rz(psi) @ rx(phi)
                    row = []
                    for dx, dy in ((0, 0), (-0.03, 0.07), (0.03, -0.07), (-0.03, -0.07), (0.03, 0.07)):
                        ct = np.array([spill[0] + dx, spill[1] + dy, zt + 0.045 * math.cos(math.radians(phi))])
                        c_ = ct - R @ np.array([0, 0, -1.0]) * (0.045 - float(SP["depth"]))
                        P = PP._wrist_pose(shp, 0.004, c_, R @ U0, R @ A0)
                        sol = FH.solve(ctx, "R", P, hq, ko, restarts=True, trunk=bool(SP.get("ptrunk", 0)))
                        r = PS.score(ctx, "R", sol)
                        row.append(f"{r.get('err_mm', -1):.0f}")
                        last = r
                    print("PROBE phi", phi, "psi", psi, "errs", " ".join(row), "|", PS.row("last", last)[:150], flush=True)
            return Plan(Step("idle", Home("R", T=0.2), lane="R"))

        pre = spray_steps(ctx) if SP["spray"] else (bottle_steps(ctx) if SP["bottle"] else [])
        return Plan(*pre, *towel_steps(ctx, spill, zt, sz, pre[-1].name if pre else None))


def fin(name):
    return lambda c: c.blackboard.get("steps", {}).get(name) not in (None, "pending", "active")


def bottle_steps(ctx):
    """Bottle: wrap its body, lift 4 cm, set it back, let go (no trigger stroke yet: X1 / C2 / M3 / M8 stay 0)."""
    from hoigenbench.skills.executor import Skip
    from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
    from hoigenbench.skills.transport import Lift, Place
    B = "bottle"
    src = ctx.scene.obj(B)
    rh, raz = float(SP["b_h"]), float(SP["b_az"])
    wrap = ctx.hands["R"].shape("wrap", radius=src.radius_at(rh), obj=src, thumb="body")
    xy0 = np.asarray(src.base, float)[:2].copy()
    up = SP["b_up"]

    class UpPath(FH.JointPath):                              # at DONE the ArmDriver starts the Reach from this command
        def step(self, c):
            from hoigenbench.skills.executor import Status
            from hoigenbench.skills.pinch import sync_driver
            from hoigenbench.skills.reach import commanded
            if getattr(self, "_synced", False) or FH.ArmDriver.of(c, "R").superseded(self):
                return Status.DONE
            r = super().step(c)
            if r == Status.DONE:
                self._synced = True
                k = c.kin
                k.sync(c.obs["mj_qpos"]); k.set_commanded(commanded(c, self.names)); k._fk()
                W = k.wrist("R")
                sync_driver(c, "R", W.p, W.R, sol=stb.get("sol"))
                k.sync(c.obs["mj_qpos"])
            return r

    stb = {}

    def k_up(c):                                             # off the lap, forward past the table edge, elbow out
        from hoigenbench.skills.reach import commanded
        o = c.scene.obj(B)
        G = wrap.wrist_for(o, region=(rh, raz))
        zt = float(c.info["constants"]["table"]["z_top"])
        hn = FH.hand_names(c.info, "R")
        hq = commanded(c, hn)
        ko = FH.keep_outs(c, "R")
        # first back and up (the fingers start under the table edge), then forward over the edge
        Pv = [Pose(np.array([u[0], u[1], zt + u[2]]), np.asarray(G.R, float)) for u in up]
        ch = FH.chain(c, "R", Pv, [hq] * len(Pv), ko, iters=150)
        errs = [PS.score(c, "R", so).get("err_mm", 0.0) for _, so in ch]
        qs = [q for q, _ in ch]
        stb["sol"] = ch[-1][1]
        if SP["b_own"]:                                      # the whole reach as one joint path: via -> standoff -> goal
            ho = {**hq, **{n: v for n, v in wrap.at(-1.0).items() if n in hq}}
            if "R_thumb_cmc_flex" in ho:
                ho["R_thumb_cmc_flex"] -= math.radians(20.0)
            d = np.asarray(G.p, float) - np.asarray(o.base, float)
            d[2] = 0.0
            d /= max(1e-6, float(np.linalg.norm(d)))
            Ps = [Pose(np.asarray(G.p, float) + d * float(SP["b_so"]), np.asarray(G.R, float)), G]
            qs[-1] = {**qs[-1], **PP.blend_q(hq, ho, 0.5)}
            for (q, sol) in FH.chain(c, "R", Ps, [ho, ho], ko, seed=qs[-1], iters=150, trunk=bool(SP["b_trunk"])):
                qs.append(q); errs.append(PS.score(c, "R", sol).get("err_mm", 0.0)); stb["sol"] = sol
        print("KNOT b_up err mm", [round(e, 1) for e in errs], flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        return qs

    pre = [Step("b_up", UpPath("R", k_up, 1.2, name="b_up", hold_s=0.0), lane="R")] if up else []
    if up and SP["b_own"]:
        pre = [Step("b_reach", UpPath("R", k_up, float(SP["b_T"]) + 0.6, name="b_reach", hold_s=0.1), lane="R")]
    return pre + ([] if up and SP["b_own"] else [
        Step("b_reach", Reach("R", goal=lambda c: wrap.wrist_for(c.scene.obj(B), region=(rh, raz)), shape=wrap,
                              size=2 * src.radius_at(rh), obj=B, T=float(SP["b_T"]), trunk=bool(SP["b_trunk"]), approach_v_max=0.12,
                              thumb_open_deg=20, blend=0.0, upper_margin=SP["um"], ik_cont=SP["b_cont"]), lane="R",
             **({"after": "b_up"} if up else {}))]) + [
        Step("b_grasp", WrapGrasp("R", B, wrap), lane="R", after="b_reach", overlap_s=0.0 if SP["b_own"] else 0.15),
        Step("b_hold", Hold("R", B, wrap, mass_kg=0.3, lose_s=1e6), lane="R_hand", after="b_grasp", until=fin("b_place"),
             on_fail=Skip()),
        Step("b_lift", Lift("R", B, dz=0.04, T=0.7), lane="R", after="b_grasp"),
        Step("b_place", Place("R", B, spot_xy=xy0), lane="R", after="b_lift", on_fail=Skip()),
        Step("b_release", let_go("R", B, wrap) if SP["letgo"] else Release("R", B, wrap), lane="R", after="b_place"),
    ]


def let_go(side, obj, shape, T=1.4):
    """refill_soap's let_go: open on the set-down object and withdraw as ONE joint path from the COMMANDED posture
    (the library Release re-bases the arm on the measured wrist: a 162 N upper-arm-on-chest tick here)."""
    def knots(c):
        from hoigenbench.skills.reach import commanded
        hn, arm, k = FH.hand_names(c.info, side), FH.arm_names(c.info, side), c.kin
        hnow = commanded(c, hn)
        k.sync(c.obs["mj_qpos"]); k.set_commanded(commanded(c, arm + hn)); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(side)
        ho = {**hnow, **{n: v for n, v in shape.at(-1.0).items() if n in hnow}}
        tf = f"{side}_thumb_cmc_flex"
        if tf in ho:
            ho[tf] -= math.radians(25.0)
        o = c.scene.obj(obj)
        d = np.asarray(W.p, float) - np.asarray(o.base, float)
        d[2] = 0.0
        d /= max(1e-6, float(np.linalg.norm(d)))
        r = float(np.max(o.profile[:, 1])) if len(getattr(o, "profile", [])) else 0.03
        Ps = [Pose(np.asarray(W.p) + [0, 0, 0.008], W.R), Pose(np.asarray(W.p) + d * 0.015 + [0, 0, 0.015], W.R),
              Pose(np.asarray(W.p) + d * (2 * r + 0.03) + [0, 0, 0.03], W.R)]
        return [q for q, _ in FH.chain(c, side, Ps, [ho] * 3, FH.keep_outs(c, side))]
    return FH.JointPath(side, knots, T, name="b_release")


EFF = {f"R_{f}": 1.0 for f in FH.FINGERS}
U0, A0 = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])


def _Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _Rax(ax, a):
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    K_ = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(a) * K_ + (1 - math.cos(a)) * K_ @ K_


_G, _RS = {}, {}


def spray_steps(ctx):
    """Spray the spill first (text step 1). clean_mirror's trigger grip (_lib/trigger.NeckGrip: hand on the bottle's
    right side, fingers along the nozzle, index hooked in front of the 40 mm lever), lift, carry to an aim pose (nozzle
    s_noz, the spill centre s_slack deg under the nozzle axis: inside the 20 deg cone), re-seat the index from the
    measured in-hand pose, one stroke, back to its spot upright, open, out."""
    from _lib import inhand as IH
    from _lib import stageplan as SPL
    from _lib import trigger as TG
    from hoigenbench.skills.executor import Skip
    B = "bottle"
    EFF = {f"R_{f}": 1.0 for f in FH.FINGERS}
    C = ctx.info["constants"]
    b = C["objects"][B]
    spill = np.asarray(C["objects"]["spill"]["centre"], float)
    zt = float(C["table"]["z_top"])
    noz, nax = np.asarray(b["nozzle_local"], float), np.asarray(b["nozzle_axis_local"], float)
    o0 = ctx.scene.obj(B)
    p0, R0 = np.asarray(o0.pos, float).copy(), np.asarray(o0.R, float).copy()
    nz = np.array([SP["s_noz"][0], SP["s_noz"][1], zt + SP["s_noz"][2]])
    v = spill - nz
    yaw, dn = math.atan2(v[1], v[0]), math.atan2(-v[2], math.hypot(v[0], v[1]))
    Ry = _Rz(yaw - math.pi / 2) @ R0                         # the bottle starts with its nozzle along +y (yaw 90)
    Rs = _Rax(np.cross(Ry @ nax, [0.0, 0.0, 1.0]), -(dn - math.radians(SP["s_slack"]))) @ Ry
    p_spray = nz - Rs @ noz
    T = SP["s_T"]

    def grip(c):
        if "X" not in _G:
            ng = TG.NeckGrip(c, "R", B)
            r = ng.plan(phis=(SP["s_phi"],), pFs=(SP["pF"],), zc=float(SP["zc"]), verbose=False)[0]
            X, q_pre, q_full = r[3], r[4], r[5]
            q_grip, rep = ng.finish(X, q_pre)
            q_sq = dict(q_grip)
            for f in ("ring", "little"):
                q_sq[f"R_{f}_mcp_flex"] += SP["sq"]
                q_sq[f"R_{f}_curl"] += SP["sq"]
            for j in ("mcp_flex", "curl"):                   # the squeezed middle wedged the lever's end (118-168 N, travel 0)
                q_sq[f"R_middle_{j}"] -= SP["m_off"]
            for j in ("cmc_flex", "mcp_flex", "ip_flex"):
                q_sq[f"R_thumb_{j}"] += SP["sqt"]
            _G.update(X=X, F=np.asarray(ng.tf.F, float), q_open=dict(ng.tf.q_open), q_pre=dict(q_pre), q_grip=dict(q_grip),
                      q_sq=q_sq, q_full={n: v_ for n, v_ in q_full.items() if "_index_" in n})
            print("GRIP", SP["s_phi"], SP["pF"], rep, flush=True)
            c.kin.sync(c.obs["mj_qpos"])
        return _G

    def reseat(c):                                           # index pad centred on the lever's front face (measured pose)
        if "pre" not in _RS:
            from hoigenbench.skills.reach import commanded
            ng = TG.NeckGrip(c, "R", B)
            X = IH.measure(c, "R", B)
            X = (np.asarray(X[0], float), np.asarray(X[1], float))
            q = commanded(c, [n for n in c.info["actuator_names"] if n.startswith("R_") and n.split("_")[1] in FH.FINGERS])
            q = {**q, **{n: v_ for n, v_ in grip(c)["q_open"].items() if n.split("_")[1] == "index"}}
            bp = ng.index_scan(X, q, 0.0, zt=float(SP["rs_zt"]))
            bf = ng.index_scan(X, q, ng.travel, zt=float(SP["rs_zt"]), gap=(-0.0005, 0.0005)) if bp else None
            if bp and bf:
                _RS.update(pre={n: v_ for n, v_ in bp[1].items() if "_index_" in n}, full={n: v_ for n, v_ in bf[1].items() if "_index_" in n})
            else:
                _RS.update(pre={}, full={})
            print("RESEAT", bool(bp), bool(bf), flush=True)
            c.kin.sync(c.obs["mj_qpos"])
        return _RS

    def held_w(c, p, R):
        X = IH.measure(c, "R", B)
        return IH.wrist_for((X[0], X[1]), p, R)

    def G_in(c):
        o = c.scene.obj(B)
        G = IH.wrist_for(grip(c)["X"], np.asarray(o.pos, float), np.asarray(o.R, float))
        Rg = np.asarray(G.R, float)
        vias = [Pose(np.array([u[0], u[1], zt + u[2]]), Rg) for u in SP["s_via"]]
        return vias + [Pose(np.asarray(G.p, float) - float(SP["s_so"]) * (Rg @ grip(c)["F"]), Rg), G]

    def rs_open(c):
        from hoigenbench.skills.reach import commanded
        pre = reseat(c)["pre"]
        if not pre:
            return grip(c)["q_sq"]
        q = commanded(c, list(pre))
        return {**grip(c)["q_sq"], **{n: (v_ if n.endswith("abd") else v_ - float(SP["rs_open"])) for n, v_ in q.items()}}

    def out_goals(c):
        W = c.kin.wrist("R")
        Rw = np.asarray(W.R, float)
        p1 = np.asarray(W.p, float) - float(SP["s_back"]) * (Rw @ grip(c)["F"])
        return [Pose(p1, Rw), Pose(p1 + np.array([0.0, -0.04, 0.06]), Rw)]

    lift = np.array([0.0, 0.0, float(SP["s_lift"])])
    PK = {"trunk": SP["s_trunk"]}
    hold = lambda c: {**grip(c)["q_sq"], **(reseat(c)["pre"] if "pre" in _RS else {})}
    items_in = [
        SPL.Move("S_in", "R", goals=G_in, plan_kw=PK, hand_q=lambda c: grip(c)["q_open"], allow=(B,), T=T[0], settle=True),
        SPL.Hand("S_hook", "R", lambda c: grip(c)["q_pre"], T[1]),
        SPL.Hand("S_close", "R", lambda c: grip(c)["q_grip"], T[2], kw=dict(efforts=EFF)),
        SPL.Hand("S_sq", "R", lambda c: grip(c)["q_sq"], T[3], kw=dict(efforts=EFF)),
        SPL.Move("S_lift", "R", plan_kw=PK, goals=lambda c: [held_w(c, p0 + lift, R0)], hand_q=lambda c: grip(c)["q_sq"], held=B,
                 T=T[4], step_kw=dict(efforts=EFF)),
        SPL.Move("S_carry", "R", plan_kw=PK, goals=lambda c: [held_w(c, p_spray, Rs)], hand_q=lambda c: grip(c)["q_sq"], held=B,
                 T=T[5], step_kw=dict(efforts=EFF)),
        SPL.Hand("S_open", "R", rs_open, float(SP["rs_T"]), kw=dict(efforts=EFF)),
        SPL.Hand("S_seat", "R", lambda c: {**grip(c)["q_sq"], **(reseat(c)["pre"] or {})}, float(SP["rs_T"]), kw=dict(efforts=EFF)),
        SPL.Raw(Step("S_spray", TG.TriggerSqueeze("R", B, n=int(SP["n_spray"]), fingers=tuple(SP["t_fing"]),
                                                  to=(lambda c: reseat(c)["full"] or grip(c)["q_full"]) if SP["t_to"] else None, u_max=float(SP["u_max"]),
                                                  hi=float(SP["t_hi"]), stiff=SP["t_stiff"], rate=float(SP["t_rate"])),
                     lane="R", after="S_seat", on_fail=Skip())),
        SPL.Move("S_back", "R", plan_kw=PK, goals=lambda c: [held_w(c, p0 + lift + np.array([0, 0, 0.03]), R0), held_w(c, p0 + lift, R0)],
                 hand_q=hold, held=B, T=T[6], step_kw=dict(efforts=EFF)),
        SPL.Move("S_down", "R", plan_kw=PK, goals=lambda c: [held_w(c, p0 + np.array([0, 0, 0.004]), R0)], hand_q=hold, held=B, T=T[7],
                 step_kw=dict(efforts=EFF)),
        SPL.Hand("S_release", "R", lambda c: grip(c)["q_open"], T[8]),
        SPL.Move("S_out", "R", plan_kw=PK, goals=out_goals, hand_q=lambda c: grip(c)["q_open"], allow=(B,), T=T[9]),
    ]
    print("SPRAY POSE p", np.round(p_spray, 3).tolist(), "yaw", round(math.degrees(yaw)), "tilt",
          round(math.degrees(dn) - SP["s_slack"]), flush=True)
    # from the spray's exit posture the towel chain took another IK branch (towel laid flat, run unstable at 21.3 s):
    # park the arm at the posture the bottle-only chain hands over (at 8.43 s, its towel reach start)
    QP = {'R_clav_elev': 0.2024, 'R_clav_prot': 0.0371, 'R_shoulder_flex': 0.8494, 'R_shoulder_abd': -0.0746, 'R_shoulder_rot': -0.1693,
          'R_elbow_flex': 1.3479, 'R_forearm_pron': 0.2893, 'R_wrist_flex': -0.6691, 'R_wrist_dev': -0.0058,
          'Spine1_flex': 0.3371, 'Spine1_lat': -0.0006, 'Spine1_rot': 0.0017, 'Spine2_flex': 0.0531, 'Spine2_lat': 0.0015, 'Spine2_rot': 0.0175,
          'Chest_flex': 0.0116, 'Chest_lat': 0.0008, 'Chest_rot': 0.0665,
          'L_clav_elev': -0.0054, 'L_clav_prot': 0.0093, 'L_shoulder_flex': -0.0021, 'L_shoulder_abd': 0.2807, 'L_shoulder_rot': 0.6262, 'L_elbow_flex': 1.5211,
          'L_forearm_pron': 1.2357, 'L_wrist_flex': -0.3731, 'L_wrist_dev': 0.2214}   # the idle left arm back to its S_in pose (the carry's idle relax left it 13 deg off: L fingers on the table edge at the end)   # trunk 5 deg off -> towel flat, lost on the swing to the can
    if not SP["s_park_trunk"]:
        QP = {n: v_ for n, v_ in QP.items() if n.startswith("R_")}

    def k_park(c):
        from hoigenbench.skills.reach import commanded
        q0 = commanded(c, list(QP))
        if SP["s_stiff"]:                                 # TriggerSqueeze left R_hand stiffness 1.5 (towel pinch spiked 151 N, ejected)
            c.cmd.stiff("R_hand", 1.0)                      # the bottle-only chain handed over R_hand 1.0, R_arm 0.9
            c.cmd.stiff("R_arm", 0.9)
        kn = [{n: 0.5 * (q0[n] + QP[n]) for n in QP}, dict(QP)]
        if SP["s_park_hand"]:                            # the hand too, as the bottle-only chain's let_go ends (wrap.at(-1))
            src = c.scene.obj(B)
            wrap = c.hands["R"].shape("wrap", radius=src.radius_at(float(SP["b_h"])), obj=src, thumb="body")
            hn = FH.hand_names(c.info, "R")
            hq = commanded(c, hn)
            ho = {**hq, **{n: v_ for n, v_ in wrap.at(-1.0).items() if n in hq}}
            kn = [{**kn[0], **PP.blend_q(hq, ho, 0.5)}, {**kn[1], **ho}]
        return kn
    if SP["s_park"]:
        items_in.append(SPL.Raw(Step("S_park", FH.JointPath("R", k_park, float(SP["s_park"]), name="S_park", hold_s=0.0), lane="R", after="S_out")))
    return SPL.steps([SPL.Stage("S_spray", items_in)])


def towel_steps(ctx, spill, zt, sz, after):
    """Towel chain with ONE grasp: pinch out of the slot (fingers down, thumb on the body side) -> tilt the towel
    (bottom edge away from the body, the fingers on top, the thumb under) -> wipe 2 rows x 3 strokes with the lower edge
    pressed on the counter -> carry (pinch pointing down) over the floor can -> open -> home."""
    shp = PP.PinchShape.of(ctx, "R")
    nf = int(SP["fingers"])
    wmin = float(shp.w_real[0])

    def hq(w):
        if w >= wmin:
            return shp.q(w, nf)
        return PP.blend_q(shp.q(wmin + 0.01, nf), shp.q(wmin, nf), 1.0 + (wmin - w) / 0.01)

    q_open, q_shut = hq(0.04), hq(float(SP["w_shut"]))
    depth = float(SP["depth"])
    st = {}

    def wp(c, phi=0.0, w=0.004):
        R = rx(phi)
        return PP._wrist_pose(shp, w, np.asarray(c, float), R @ U0, R @ A0)

    def solve(tag, poses, hqs, ko=None, trunk=False, lead=None):
        """Warm-started chain; lead = index of the pose solved FIRST with restarts (it fixes the elbow family)."""
        ko = FH.keep_outs(ctx, "R") if ko is None else ko
        seed = None
        if lead is not None:
            s0 = FH.solve(ctx, "R", poses[lead], hqs[lead], ko, restarts=True, trunk=trunk)
            seed = FH.arm_q(s0, "R", hqs[lead])
        out = FH.chain(ctx, "R", poses, hqs, ko, seed=seed, iters=120, trunk=trunk)
        errs = [PS.score(ctx, "R", sol).get("err_mm", 0.0) for _, sol in out]
        print("KNOT", tag, "n", len(out), "max err mm", round(max(errs), 1), "at", int(np.argmax(errs)),
              [round(e, 1) for e in errs if e > 2.0][:12], flush=True)
        qs = [q for q, _ in out]
        if SP.get("dbg"):
            for i in range(1, len(qs)):
                dd = {k: math.degrees(qs[i][k] - qs[i - 1].get(k, qs[i][k])) for k in qs[i]}
                n = max(dd, key=lambda k: abs(dd[k]))
                tr = [round(math.degrees(v), 1) for k, v in qs[i].items() if not k.startswith("R_")]
                print("DQ", tag, i, n, round(dd[n], 1), "y", round(float(poses[i].p[1]), 3), "trunk", tr, "elb", round(math.degrees(qs[i]["R_elbow_flex"])), flush=True)
        return qs

    def k_reach(c):
        o = c.scene.obj("towel")
        g = np.asarray(o.pos, float) + np.array([0.0, 0.0, 0.5 * sz - depth])
        st["g"] = g
        ps = [wp(g + [0, -0.03, 0.09], 0, 0.04), wp(g, 0, 0.04)]
        if after is None or SP.get("t_via"):                 # from the lap only: fingers forward over the table edge
            ps = [wp([0.24, -0.10, zt + 0.17], 70.0, 0.04)] + ps
        return solve("reach", ps, [q_open] * len(ps), lead=len(ps) - 1)

    def k_lift(c):
        g = st["g"]
        lz = SP.get("lift_z", [0.07, 0.08])
        return solve("lift", [wp(g + [0, 0, lz[0]]), wp(g + [SP.get("lift_dx", -0.10), -0.03, lz[1]], 25.0)], [q_shut, q_shut])

    def rel(c):                                              # the towel MEASURED in the wrist frame
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k._fk()
        W = k.wrist("R")
        o = c.scene.obj("towel")
        Rw, pw = np.asarray(W.R, float), np.asarray(W.p, float)
        return Rw.T @ np.asarray(o.R, float), Rw.T @ (np.asarray(o.pos, float) - pw)

    def wrist_for(Rr, pr, Rt, pt):
        Rw = Rt @ Rr.T
        return Pose(np.asarray(pt, float) - Rw @ pr, Rw)

    def k_wipe(c):
        Rr, pr = rel(c)
        print("INHAND", np.round(pr, 4).tolist(), np.round(Rr, 3).tolist(), flush=True)
        phi = float(SP["phi"])
        Rt = PP.rz(float(SP["psi"])) @ rx(phi)
        amp = float(SP["amp"])
        rows = [float(x) for x in SP["rows"]]
        pts = [(rows[0], -amp, 0.03)]
        sgn = 1.0
        for xr in rows:                                      # each row: 4 strokes, so every cell is entered twice per row
            pts += [(xr, sgn * y, 0.0) for y in (-amp, amp, -amp, amp)]
            sgn = -sgn
        pts += [(pts[-1][0], pts[-1][1], 0.05)]
        dense = [pts[0]]                                     # a knot every ~2 cm: joint-space arcs lifted the towel 3-5 cm
        for u, v in zip(pts[:-1], pts[1:]):
            n = max(1, int(math.ceil(np.linalg.norm(np.subtract(v, u)) / 0.02)))
            dense += [tuple(np.asarray(u) + (np.asarray(v) - np.asarray(u)) * (k + 1) / n) for k in range(n)]
        pts = dense
        st["act"] = (2, len(pts) - 1)
        ko = FH.keep_outs(ctx, "R", table=False)
        zc = lambda pen: zt - pen + 0.5 * sz * math.cos(math.radians(phi))
        # ONE trunk lean for the whole wipe: with trunk=True per knot the IK leaned only where the arm alone fell
        # short, so the trunk command jumped 0 <-> 12 deg between neighbouring knots and the towel hopped 5 cm
        far = wrist_for(Rr, pr, Rt, [spill[0] + min(rows), spill[1] + amp, zc(float(SP["pen"]))])
        s0 = FH.solve(ctx, "R", far, q_shut, ko, restarts=True, trunk=True)
        TR = {k: v for k, v in s0.targets.items() if k[:2] not in ("R_", "L_")}
        print("TRUNK", {k: round(math.degrees(v), 1) for k, v in TR.items() if abs(v) > 0.01}, flush=True)
        out = []
        for pen in (float(SP["pen"]), float(SP["pen2"])):    # two chains (shallow / deep): ForcePath blends them
            poses = [wrist_for(Rr, pr, Rt, [spill[0] + x, spill[1] + y, zc(pen) + dz]) for x, y, dz in pts]
            qs, errs, q = [], [], FH.arm_q(s0, "R", q_shut)
            for i, P in enumerate(poses):                    # deep knots start from THEIR shallow knot: the same IK branch
                so = FH.solve(ctx, "R", P, q_shut, ko, seed={**(out[0][i] if out else q), **TR}, iters=120, trunk=False,
                              restarts=False)
                q = {**FH.arm_q(so, "R", q_shut), **TR}
                qs.append(q); errs.append(PS.score(ctx, "R", so).get("err_mm", 0.0))
            ctx.kin.sync(ctx.obs["mj_qpos"])
            jump = max(abs(qs[i][n] - qs[i - 1][n]) for i in range(1, len(qs)) for n in qs[i])
            print("KNOT wipe pen", pen, "n", len(qs), "max err mm", round(max(errs), 1), "at", int(np.argmax(errs)),
                  "max knot step deg", round(math.degrees(jump), 1), flush=True)
            out.append(qs)
        return out[0], out[1]

    def k_can(c):
        can = np.asarray(c.scene.obj("can").pos, float)
        Rr, pr = rel(c)
        I = np.eye(3)
        pts = [(0.30, 0.08, zt + 0.14), (can[0] - 0.02, -0.08, zt + 0.13), (can[0], can[1], 0.68), (can[0], can[1], 0.52)]
        poses = [wrist_for(Rr, pr, I, p) for p in pts]
        init = c.info["init_targets"]
        up = {n: float(init[n] if isinstance(init, dict) else init[c.cmd.index[n]])
              for n in FH.arm_names(c.info, "R", True) if not n.startswith("R_")}
        if SP.get("home_L"):                                 # the idle left arm to its start pose with the can swing's trunk lean back
            up.update({n: float(init[n] if isinstance(init, dict) else init[c.cmd.index[n]]) for n in FH.arm_names(c.info, "L", False)})
        st["can"] = [dict(q, **up) for q in solve("can", poses, [q_shut] * len(poses), lead=3)]
        return st["can"]

    def k_home(c):
        """Way home: back up out of the can, to 7 cm above the start pose, then straight down on the lap (the
        direct joint-space home slid the thumb across the thigh and stopped 46 mm short)."""
        init = c.info["init_targets"]
        names = FH.arm_names(c.info, "R", True) + FH.hand_names(c.info, "R")
        q1 = {n: float(init[n] if isinstance(init, dict) else init[c.cmd.index[n]]) for n in names}
        hq1 = {n: q1[n] for n in FH.hand_names(c.info, "R")}
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.set_commanded(q1); k._fk()
        W0 = k.wrist("R")
        P = Pose(np.asarray(W0.p, float) + np.array(SP["home_up"], float), np.asarray(W0.R, float))
        so = FH.solve(c, "R", P, hq1, FH.keep_outs(c, "R", table=False), seed=q1, iters=150, restarts=False)
        print("KNOT home err mm", round(PS.score(c, "R", so).get("err_mm", 0.0), 1), flush=True)
        k.sync(c.obs["mj_qpos"])
        tr = {n: v for n, v in q1.items() if n[:2] != "R_"}
        if SP.get("home_L"):                                 # the idle left arm back to its start pose too (the can swing's trunk lean carried the L hand 54 mm up)
            tr.update({n: float(init[n] if isinstance(init, dict) else init[c.cmd.index[n]]) for n in FH.arm_names(c.info, "L", False)})
        return [dict(st["can"][2], **q_open), {**tr, **FH.arm_q(so, "R", PP.blend_q(q_open, hq1, 0.6))}, q1]

    eff = EFF
    T = SP["T"]
    steps = [
        Step("t_reach", FH.JointPath("R", k_reach, T[0], efforts=eff, name="t_reach"), lane="R", after=after),
        Step("t_close", FH.HandTo("R", q_shut, T=0.45, efforts=eff, name="t_close"), lane="R", after="t_reach"),
        Step("t_lift", FH.JointPath("R", k_lift, T[1], efforts=eff, name="t_lift"), lane="R", after="t_close"),
        Step("t_wipe", FP.ForcePath("R", k_wipe, T[2], force=lambda c: wipe.pair_force(c, "towel", "table"),
                                   target=float(SP["F_t"]), k=float(SP["k_f"]), active=lambda: st["act"], efforts=eff, profile="trap",
                                   name="t_wipe"), lane="R", after="t_lift"),
        Step("t_can", FH.JointPath("R", k_can, T[3], efforts=eff, name="t_can", hold_s=0.15), lane="R", after="t_wipe"),
        Step("t_open", FH.HandTo("R", q_open, T=0.4, efforts=eff, name="t_open"), lane="R", after="t_can"),
        Step("home", FH.JointPath("R", k_home, float(SP["home_T"]), name="home", hold_s=1.5), lane="R", after="t_open"),
    ]
    return steps


FH.dump_log_hook(Policy)
