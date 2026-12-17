"""deck_from_box reference plan (2026-11-25). Default stage "full" (env DK_STAGE = dev only):
  1. left thumb holds the box down (hold point moved 12 mm back so its thumb is clear of the flap's sweep up to ~163 deg);
  2. right index pad in the thumb notch: 7 short strokes push the deck ~12 mm out; the deck swings the flap to ~75 deg (E1);
  3. right fingertip lifts the flap on an arc about the hinge (75 -> ~140 deg), then a low pointing finger (pitch 30)
     pokes the flap's inner face mid-length and sweeps it to ~160 deg (it stalls at ~143 / ~163 when the left
     thumb's proximal phalanx is in the flap's sweep: measured, LThumb2>flap contact);
  4. right index tip on the deck's exposed end just in front of the near-upright flap: 3 short drag strokes (10-14 mm,
     light press ~2 N so the overhang does not tip and wedge), then one 80 mm stroke out onto the table (E2, E3, E4);
  5. the left hand lets go after the pull; both hands go home by _lib/jointhome (E5, E6).
Mon logs which hand links touch which object with what force, the flap angle, the deck's travel. Env knobs DK_* = dev only."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import palmpress as PM  # noqa: E402
from _lib import seatlean as SL  # noqa: E402
from _lib import jointtakeoff as JT  # noqa: E402
from _lib.tipservo import TipServo  # noqa: E402
from _lib import flatpick as FK  # noqa: E402
from _lib import squeeze as SQ  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

E = lambda k, d: os.environ.get(k, d)
F = lambda k, d: float(E(k, d))
STAGE = E("DK_STAGE", "full")
KN = {"lpress": 0.006, "lx": -0.020, "ly": 0.262, "lean": 0.0, "lpitch": 35.0, "lyaw": 15.0,      # left hold: pads' mid point, press depth
      "ry": -0.040, "rx": 0.0, "roa": 0, "lpt": "mid", "rpitch": 25.0, "ryaw": 25.0, "rpress": 0.002, "rdrag": 0.010, "rT": 0.8, "rhov": 0.010, "rfix": 1, "lhov": 0.06, "lthumb": {"cmc_abd": 0.0, "cmc_flex": 0.5, "cmc_opp": 0.3, "mcp_flex": 0.4, "ip_flex": 0.3},  "rz0": 0.0045,
      "Td": 1.2, "Tf": 0.5}
KN.update({"rhov": 0.030, "rpress": 0.009, "ry": -0.0435, "reff": 1.0, "rftm": 0.0, "rfm": 0.32, "rfc": 0.0, "rfT": 0.4, "Td": 2.0})  # best rig
KN.update({"nstk": 3, "sdrag": 0.0045, "slift": 0.004, "Tp": 0.5, "Td": 0.9, "Tl": 0.3, "Tb": 0.4, "rfm": 0.32, "pdy": 0.0015, "ry": -0.0425, "pfx": 0})   # strokes
KN.update({"ry": -0.0405, "pdy": 0.002, "rpress": 0.009, "sdrag": 0.005, "nstk": 5})   # 5 strokes, deck 11 mm, flap 71
KN.update({"fpitch": 25.0, "fyaw": 10.0, "fx0": 0.0, "fz": 0.007, "fy1": -0.061, "frho": 0.015, "foff": 0.0065, "fq": [90, 115, 140, 165, 178], "fT": 0.3, "fhand": "flat", "fmcp": 0.15, "fcurl": 0.2})
KN.update({"Tp": 0.35, "Td": 0.6, "Tl": 0.2, "Tb": 0.3, "nstk": 6, "fhand": "point", "fpitch": 40.0, "fz": 0.008})
KN.update({"fq": [90, 115, 140, 155, 170, 180], "frho2": 0.011, "foff2": 0.005})
KN.update({"dy0": -0.058, "dpitch": 12.0, "dyaw": 25.0, "dhov": 0.006, "dhand": "flat", "dpress": 0.006, "dfm": 0.32, "dpull": 0.095, "Tdp": 2.0})
KN.update({"pyc": -0.053, "pN": 6.0, "pull": 0.090, "Tpull": 1.8, "pvia": 0.12})
KN.update({"f2": 1, "fq": [90, 115, 140], "f2p": 30.0, "f2yaw": 10.0, "f2y0": -0.080, "f2up": 0.028, "f2z": 0.026, "f2y1": -0.0525, "f2Ta": 0.5, "f2Ts": 0.6})   # flip2
KN.update({"f2y1": -0.047, "ly": 0.274, "rT0": 0.9, "rT1": 0.8, "rT2": 0.4, "fsc": 1.0, "lvy": 0.02})   # flap to ~163 (left thumb clear of the flap's sweep until then)
KN.update({"d2": 1, "d2p": 30.0, "d2yaw": 25.0, "d2x": 0.0, "d2y": -0.050, "d2z": 0.0199, "d2fm": 0.2, "d2press": 0.007, "d2pull": 0.092, "d2T": 2.0, "d2Ta": 0.6, "d2fwd": 0.003, "d2s": [(0.008, 0.4), (0.090, 2.0)], "d2ab": 0.0, "d2Tr": 0.35, "d2Tt": 0.3, "d2Tp": 0.4, "d2Tl": 0.3, "d2lz": 0.006, "hret": 0.04, "hT": 1.4})
KN.update({"Tp": 0.3, "Td": 0.5, "Tl": 0.15, "Tb": 0.25, "rT0": 0.75, "rT1": 0.65, "rT2": 0.3, "nstk": 7, "fsc": 0.6, "d2fwd": 0.0, "d2press": 0.004,
           "d2fm": 0.12, "d2y": -0.0505, "d2s": [(0.010, 0.35), (0.014, 0.4), (0.014, 0.4), (0.080, 1.8)], "d2Ta": 0.45, "d2Tr": 0.25, "d2Tt": 0.2,
           "d2Tp": 0.3, "d2Tl": 0.2})   # notch x7 (fast), flip (fsc 0.6), 3 short + 1 long tip strokes: E3 25.4 s (dev)
KN.update({"lvy": -0.05, "fsc": 0.5, "d2Tr": 0.2, "d2Tt": 0.15, "d2Tp": 0.25})   # left via before the table edge (C3), faster flip / strokes
KN.update(eval(E("DK_KN", "{}")))

POINT = lambda s: {**{f"{s}_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", 1.35), ("curl", 1.3), ("mcp_abd", 0.0))},
                   f"{s}_index_mcp_flex": 0.12, f"{s}_index_curl": 0.08, f"{s}_index_mcp_abd": 0.0,
                   f"{s}_thumb_cmc_flex": 0.5, f"{s}_thumb_cmc_abd": 0.2, f"{s}_thumb_cmc_opp": 0.9, f"{s}_thumb_mcp_flex": 0.5, f"{s}_thumb_ip_flex": 0.5}


def rot_fn(f_loc, n_loc, pitch, yaw):
    """Wrist R putting the hand's finger direction f_loc pitched `pitch` deg down, heading `yaw` deg (0 = +y, + = toward
    -x), palm normal n_loc down / back (perpendicular)."""
    p, y = math.radians(pitch), math.radians(yaw)
    fw = np.array([-math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), -math.sin(p)])
    nw = np.array([math.sin(y) * math.sin(p), -math.cos(y) * math.sin(p), -math.cos(p)])
    return FH.frame(f_loc, fw, n_loc, nw)


def lean_q(ctx):
    """The held trunk lean (cached at first use: lean_targets is relative to the commanded trunk)."""
    if "dk_lean" not in ctx.blackboard:
        ctx.blackboard["dk_lean"] = SL.lean_targets(ctx, KN["lean"])
    return ctx.blackboard["dk_lean"]


class TS(TipServo):
    """TipServo that writes its arm stiffness every tick (the executor idles an arm at 0.5). flex = (wp index, {joint: delta},
    ramp s): from that waypoint on, the joints are flexed by delta beyond hand_q (a finger pressed PAST contact: the pad force
    comes from the finger's flexion actuator, whose stiffness alone yields ~0.27 N/mm at the fingertip)."""

    def __init__(self, *a, flex=None, **kw):
        super().__init__(*a, **kw)
        self.flex, self.t_flex = flex, None

    def step(self, ctx):
        i0 = getattr(self, "i", 0)
        st = self._step(ctx)
        w = self.wps[min(self.i, len(self.wps) - 1)] if st == Status.RUNNING else None
        if w is not None and "fx" in w:               # per-waypoint flex {joint: delta}, min-jerk ramp over the waypoint
            if getattr(self, "fx_i", None) != self.i:
                self.fx_i, self.fx0 = self.i, dict(getattr(self, "fx_cur", {}))
            t0, T = self.mv[0], self.mv[1]
            u = float(np.clip((ctx.t - t0) / max(T, 1e-3), 0.0, 1.0)); u = u * u * u * (10 - 15 * u + 6 * u * u)
            js = set(w["fx"]) | set(self.fx0)
            self.fx_cur = {j: self.fx0.get(j, 0.0) + u * (w["fx"].get(j, 0.0) - self.fx0.get(j, 0.0)) for j in js}
            for j, d in self.fx_cur.items():
                ctx.cmd.set(j, self.hq[j] + d)
        if self.flex and self.i >= self.flex[0]:
            self.t_flex = ctx.t if self.t_flex is None else self.t_flex
            u = float(np.clip((ctx.t - self.t_flex) / self.flex[2], 0.0, 1.0))
            for j, d in self.flex[1].items():
                ctx.cmd.set(j, self.hq[j] + u * d)
        return st

    def _step(self, ctx):
        ctx.cmd.stiff(f"{self.side}_arm", float(KN.get(self.side.lower() + "stiff", 1.0)))
        ctx.cmd.stiff(f"{self.side}_hand", float(KN.get(self.side.lower() + "hstiff", 1.0)))
        return super().step(ctx)


class Flag(Skill):
    """Sets a blackboard flag (the left hand's hold ends on it)."""
    name = "dk_flag"
    claims = ()

    def __init__(self, key):
        self.key = key
        self.timeout_s = 1.0

    def start(self, ctx):
        ctx.blackboard[self.key] = True
        ctx.mark(skill="dk_flag", event=self.key)

    def step(self, ctx):
        return Status.DONE


def box_frame(ctx):
    o = ctx.scene.obj("box")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


class Mon(Skill):
    name = "dk_mon"
    claims = ()

    def __init__(self, every=0.1, T=60.0):
        self.every, self.T = every, T
        self.timeout_s = T + 5

    def start(self, ctx):
        self.tn = ctx.t
        self.t_expected_end = ctx.t + self.T
        self.b0 = box_frame(ctx)[0].copy()
        self.d0 = np.asarray(ctx.scene.obj("deck").pos, float).copy()

    def step(self, ctx):
        if ctx.t >= self.tn:
            self.tn += self.every
            pb, Rb = box_frame(ctx)
            Rf = np.asarray(ctx.scene.obj("box_flap").R, float)
            ang = math.degrees(math.acos(float(np.clip((np.trace(Rb.T @ Rf) - 1) / 2, -1, 1))))
            pd = np.asarray(ctx.scene.obj("deck").pos, float)
            dl = Rb.T @ (pd - pb)
            cs = {}
            for c in ctx.obs["contacts"]:
                for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                    if b == "box_flap" and float(c["force"]) > 0.01 and not a.startswith("RightHandIndex4"):
                        cs["FL<" + a] = round(cs.get("FL<" + a, 0.0) + float(c["force"]), 2)
                    if a == "deck" and b in ("box", "box_flap", "table"):
                        kk = f"deck>{b}"
                        cs[kk] = round(cs.get(kk, 0.0) + float(c["force"]), 2)
                        cs[kk + "#"] = cs.get(kk + "#", 0) + 1
                    oth = a.startswith("RightHand") and not b.startswith("Right") and b not in ("box", "box_flap", "deck") and float(c["force"]) > 0.5
                    if oth or (b in ("box", "box_flap", "deck") and (a.startswith("Right") or a.startswith("Left")) and float(c["force"]) > 0.03):
                        k = f"{a.replace('Hand', '').replace('Right', 'R').replace('Left', 'L')}>{b.replace('box_flap', 'flap')}"
                        cs[k] = round(cs.get(k, 0.0) + float(c["force"]), 2)
                        if a.startswith("RightHand") and "point" in c and b in ("deck", "box", "box_flap"):
                            cs[k + "@"] = np.round(1e3 * (Rb.T @ (np.asarray(c["point"], float) - pb)), 0).tolist()
                            if "normal" in c:
                                sg = 1.0 if c["a"] == a else -1.0
                                cs[k + "^"] = np.round(sg * (Rb.T @ np.asarray(c["normal"], float)), 2).tolist()
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
            tip = {nm: np.round(1e3 * (Rb.T @ (np.asarray(k.body_pose(b).p, float) - pb)), 0).tolist() for nm, b in (("ri", "RightHandIndex4_pad"), ("rt", "RightHandThumb3_pad"), ("li", "LeftHandIndex4_pad"),
                                                                                                                       ("lr", "LeftHandRing4_pad"), ("lt", "LeftHandThumb3_pad"))}
            tip["r4"] = np.round(1e3 * (Rb.T @ (np.asarray(k.body_pose("RightHandIndex4").p, float) - pb)), 0).tolist()
            tip["r3"] = np.round(1e3 * (Rb.T @ (np.asarray(k.body_pose("RightHandIndex3").p, float) - pb)), 0).tolist()
            try:
                import mujoco as _mj
                _j = _mj.mj_name2id(k.m, _mj.mjtObj.mjOBJ_JOINT, "box_flap_hinge")
                tip["hq"] = round(math.degrees(float(k.d.qpos[k.m.jnt_qposadr[_j]])), 1) if _j >= 0 else "nojnt"
            except Exception as ex_:
                tip["hq"] = str(ex_)[:30]
            tip["re"] = np.round(1e3 * (Rb.T @ (np.asarray(k.site("RightHandIndexEnd"), float) - pb)), 0).tolist()
            if abs(ctx.t - F("DK_DIAG", -1)) < 0.06:
                cur = k.get(list(ctx.cmd.index))
                bad = {n: (round(float(ctx.cmd.targets[ctx.cmd.index[n]]), 2), round(v, 2)) for n, v in cur.items()
                       if abs(float(ctx.cmd.targets[ctx.cmd.index[n]]) - v) > 0.04}
                print("DIAG", bad, flush=True)
            try:
                import mujoco as _mj
                m_, d_ = k.m, k.d
                gc = _mj.mj_name2id(m_, _mj.mjtObj.mjOBJ_GEOM, "RightHandIndex4_c0")
                c_, ax_ = d_.geom_xpos[gc], d_.geom_xmat[gc].reshape(3, 3)[:, 2]
                capz = min((Rb.T @ (c_ + sg * ax_ * m_.geom_size[gc][1] - pb))[2] for sg in (1, -1)) - m_.geom_size[gc][0]
                pzs = [(Rb.T @ (d_.geom_xpos[_mj.mj_name2id(m_, _mj.mjtObj.mjOBJ_GEOM, f"RightHandIndex4_pad_s{i}")] - pb))[2] - 0.002 for i in range(9)]
                tip["cap_pad_z"] = [round(1e3 * capz, 1), round(1e3 * min(pzs), 1)]
            except Exception as ex_:
                tip["cap_pad_z"] = str(ex_)[:40]
            print(f"MON t={ctx.t:.2f} flap={ang:.1f} deck_y={1e3 * dl[1]:.1f} dz={1e3 * (pd[2] - self.d0[2]):.1f} {tip} "
                  f"box_d={np.round(1e3 * (pb - self.b0), 1).tolist()} {cs}", flush=True)
        return Status.DONE if ctx.t > self.T else Status.RUNNING


def tip_dir(ctx, side, hq):
    """The index's distal direction (Index3 -> tip) in the wrist frame at hand posture hq."""
    k = ctx.kin
    S = FH.SIDE_NAME[side]
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
    W = k.wrist(side)
    f = FH.unit(np.asarray(W.R, float).T @ (np.asarray(k.fingertips(side)[1], float) - np.asarray(k.body_pose(f"{S}HandIndex3").p, float)))
    k.sync(ctx.obs["mj_qpos"])
    return f


def l_hold_wps(ctx):
    hq = {**PM.flat_q("L"), **{f"L_thumb_{j}": v for j, v in KN["lthumb"].items()}}
    heel, n_loc, f_loc = PM.heel_local(ctx, "L", hq)
    R = rot_fn(tip_dir(ctx, "L", hq), n_loc, KN["lpitch"], -KN["lyaw"])
    pb, _ = box_frame(ctx)
    top = pb[2] + 0.020
    p = np.array([KN["lx"], KN["ly"], top])
    pt = np.asarray(heel, float) if KN["lpt"] == "heel" else FH.HandGeo(ctx, "L", hq).mid("index", "middle")
    ctx.blackboard["dk_l"] = dict(hq=hq, pt=pt)
    sol = FH.solve(ctx, "L", Pose(p - R @ pt, R), hq, FH.keep_outs(ctx, "L", table=True), restarts=8)
    sd = {n: float(v) for n, v in FH.arm_q(sol, "L", hq).items()}
    ctx.mark(skill="l_hold", event="seed", ik_mm=round(1e3 * sol.pos_err_m, 1))
    return [{"p": np.array([-0.15, KN["lvy"], 0.86]), "R": R, "T": 0.9, "servo": 0},     # first via in front of the table edge (y 0)
            {"p": p + [0, 0, KN["lhov"]], "R": R, "T": 0.9, "servo": 0, "seed": sd},
            {"p": p + [0, 0, 0.004], "R": R, "T": 0.6, "servo": 0, "seed": sd},
            {"p": p - [0, 0, KN["lpress"]], "R": R, "T": 0.5, "servo": 0, "seed": sd},
            {"p": p - [0, 0, KN["lpress"]], "R": R, "T": 40.0, "servo": 0, "seed": sd}]


def r_notch_wps(ctx):
    hq = POINT("R")
    _, n_loc, f_loc = PM.heel_local(ctx, "R", hq)
    f_loc = tip_dir(ctx, "R", hq)
    R = rot_fn(f_loc, n_loc, KN["rpitch"], KN["ryaw"])
    ctx.blackboard["dk_r"] = dict(hq=hq, pt=FH.HandGeo(ctx, "R", hq).pad["index"])
    pb, Rb = box_frame(ctx)
    L0 = lambda y, z: pb + Rb @ np.array([KN["rx"], y, z])          # box-local -> world (pad centre), box pose at start

    def L(y, z):                                                      # the same, from the box's pose when the waypoint starts
        def f(c):
            b, Rb_ = box_frame(c)
            return b + Rb_ @ np.array([KN["rx"], y, z])
        return f
    zc = 0.0201                                                         # pad body when its spheres touch the deck top (18 mm)
    yd = KN["ry"]
    pt = ctx.blackboard["dk_r"]["pt"]
    sol = FH.solve(ctx, "R", Pose(L0(yd, zc) - R @ pt, R), hq, FH.keep_outs(ctx, "R", table=True, other_arm=KN.get("roa", 1) > 0, finger_table_m=KN.get("rftm")), restarts=8)
    sd = {n: float(v) for n, v in FH.arm_q(sol, "R", hq).items()}       # IK seed for the notch waypoints (restarts only at wp 0)
    ctx.mark(skill="r_notch", event="seed", ik_mm=round(1e3 * sol.pos_err_m, 1))
    return [{"p": np.array([0.12, 0.0, 0.86]), "R": R, "T": KN["rT0"], "servo": 0},
            {"p": L(yd, zc + KN["rhov"]), "R": R, "T": KN["rT1"], "servo": 0, "seed": sd},
            {"p": L(yd, zc + KN["rhov"]), "R": R, "T": KN["rT2"], "servo": int(KN["rfix"]), "Tf": 0.4, "seed": sd},   # settle, then one measured fix
            *stroke_wps(L, R, yd, zc, sd),
            {"p": L(yd, zc + KN["slift"]), "R": R, "T": 20.0 if STAGE == "rig1" else 0.2, "servo": 0, "seed": sd, "fx": {}}]


def flip_wps(ctx):
    """Index fingertip under the flap's free edge (from in front), then up and over on an arc about the hinge to fq[-1]
    (the fingertip's back lifts the flap, its end pushes it past vertical); then back toward the subject and up."""
    hq = POINT("R") if KN["fhand"] == "point" else PM.flat_q("R", KN["fmcp"], KN["fcurl"])
    _, n_loc, _ = PM.heel_local(ctx, "R", hq)
    R = rot_fn(tip_dir(ctx, "R", hq), n_loc, KN["fpitch"], KN["fyaw"])
    g = FH.HandGeo(ctx, "R", hq)
    ctx.blackboard["dk_f"] = dict(hq=hq, pt=g.tip["index"] if KN["fhand"] == "point" else 0.5 * (g.tip["index"] + g.tip["middle"]))
    hy, hz = -0.0465, 0.020                                            # hinge line (box local y, z)

    def L(y, z):
        def f(c):
            b, Rb_ = box_frame(c)
            return b + Rb_ @ np.array([KN["fx0"], y, z])
        return f

    def arc(q):
        rho, off = (KN["frho"], KN["foff"]) if q <= 140 else (KN["frho2"], KN["foff2"])
        q = math.radians(q)
        e, n = np.array([-math.sin(q), -math.cos(q)]), np.array([-math.cos(q), math.sin(q)])
        return np.array([hy, hz]) + rho * e - off * n
    out = [{"p": L(-0.045, 0.050), "R": R, "T": 0.5, "servo": 0},
           {"p": L(-0.078, KN["fz"] + 0.02), "R": R, "T": 0.5, "servo": 0},
           {"p": L(-0.078, KN["fz"]), "R": R, "T": 0.35, "servo": 1, "Tf": 0.3},
           {"p": L(KN["fy1"], KN["fz"]), "R": R, "T": 0.45, "servo": 0}]
    for q in KN["fq"]:
        y, z = arc(q)
        out.append({"p": L(y, z), "R": R, "T": KN["fT"], "servo": 0})
    y, z = arc(KN["fq"][-1])
    out += [{"p": L(y - 0.015, z + 0.010), "R": R, "T": 0.4 if STAGE == "flip" else 0.3, "servo": 0}]
    if KN["f2"]:                                                       # steep finger, nail side sweeps the flap to ~180
        R2 = rot_fn(tip_dir(ctx, "R", hq), n_loc, KN["f2p"], KN["f2yaw"])
        out += [{"p": L(KN["f2y0"], KN["f2up"]), "R": R2, "T": KN["f2Ta"], "servo": 0},
                {"p": L(KN["f2y0"], KN["f2z"]), "R": R2, "T": 0.4, "servo": 1, "Tf": 0.3},
                {"p": L(KN["f2y1"], KN["f2z"]), "R": R2, "T": KN["f2Ts"], "servo": 0},
                {"p": L(KN["f2y1"] - 0.015, KN["f2z"] + 0.020), "R": R2, "T": 0.4, "servo": 0}]
    out = [dict(w, T=w["T"] * KN["fsc"], **({"Tf": w["Tf"] * KN["fsc"]} if "Tf" in w else {})) for w in out]
    if STAGE == "flip":
        out += [dict(out[-1], T=20.0)]
    return out


def stroke_wps(L, R, yd, zc, sd):
    """KN["nstk"] short pad strokes through the notch: press (MCP flexed rfm past contact), drag sdrag toward the
    subject, lift slift, back to the start (the deck stays where it was pushed)."""
    fx = {"R_index_mcp_flex": KN["rfm"], "R_index_curl": KN["rfc"]}
    out = []
    for k in range(int(KN["nstk"])):
        out += [{"p": L(yd - KN["pdy"], zc - KN["rpress"]), "R": R, "T": KN["Tp"], "servo": 0, "seed": sd, "fx": fx if KN["pfx"] else {}},
                {"p": L(yd - KN["sdrag"], zc - KN["rpress"]), "R": R, "T": KN["Td"], "servo": 0, "seed": sd, "fx": fx},
                {"p": L(yd - KN["sdrag"], zc + KN["slift"]), "R": R, "T": KN["Tl"], "servo": 0, "seed": sd, "fx": {}},
                {"p": L(yd, zc + KN["slift"]), "R": R, "T": KN["Tb"], "servo": 0, "seed": sd, "fx": {}}]
    return out


def drag_wps(ctx):
    """Index pad on the exposed deck end (flap upright), pressed (MCP flexed dfm past contact), dragged straight out of
    the box along -y by dpull onto the table, held, lifted."""
    flat = KN["dhand"] == "flat"
    hq = {**PM.flat_q("R", 0.15, 0.2), "R_thumb_cmc_abd": 0.0, "R_thumb_cmc_flex": 0.5} if flat else POINT("R")
    _, n_loc, _ = PM.heel_local(ctx, "R", hq)
    R = rot_fn(tip_dir(ctx, "R", hq), n_loc, KN["dpitch"], KN["dyaw"])
    g = FH.HandGeo(ctx, "R", hq)
    ctx.blackboard["dk_d"] = dict(hq=hq, pt=0.5 * (g.pad["index"] + g.pad["middle"]) if flat else g.pad["index"])

    def L(y, z):
        def f(c):
            b, Rb_ = box_frame(c)
            return b + Rb_ @ np.array([0.0, y, z])
        return f
    zc, y0 = 0.0201, KN["dy0"]
    fx = {"R_index_mcp_flex": KN["dfm"], **({"R_middle_mcp_flex": KN["dfm"]} if flat else {})}
    return [{"p": L(y0 - 0.030, zc + KN["dhov"]), "R": R, "T": 0.6, "servo": 1, "Tf": 0.3, "fx": {}},
            {"p": L(y0, zc + 0.003), "R": R, "T": 0.4, "servo": 0, "fx": {}},
            {"p": L(y0, zc - KN["dpress"]), "R": R, "T": 0.45, "servo": 0, "fx": fx},
            {"p": L(y0 - KN["dpull"], zc - KN["dpress"] - 0.001), "R": R, "T": KN["Tdp"], "servo": 0, "fx": fx},
            {"p": L(y0 - KN["dpull"], zc - KN["dpress"] - 0.001), "R": R, "T": 0.6, "servo": 0, "fx": fx},
            {"p": L(y0 - KN["dpull"], zc + 0.03), "R": R, "T": 0.4 if STAGE != "drag" else 20.0, "servo": 0, "fx": {}}]


def drag2_wps(ctx):
    """The index tip (End site) in front of the near-upright flap, on the deck's exposed end; pressed (MCP flexed
    past contact), dragged straight out along the box's -y by d2pull onto the table in one stroke, released, lifted."""
    hq = POINT("R")
    _, n_loc, _ = PM.heel_local(ctx, "R", hq)
    R = rot_fn(tip_dir(ctx, "R", hq), n_loc, KN["d2p"], KN["d2yaw"])
    ctx.blackboard["dk_d"] = dict(hq=hq, pt=FH.HandGeo(ctx, "R", hq).tip["index"])

    def L(y, z):
        def f(c):
            b, Rb_ = box_frame(c)
            return b + Rb_ @ np.array([KN["d2x"], y, z])
        return f
    z0, y0 = KN["d2z"], KN["d2y"]
    fx = {"R_index_mcp_flex": KN["d2fm"]}
    out = []
    for k, (pull, T) in enumerate(KN["d2s"]):                      # strokes (pull m, s): each re-placed in front of the flap
        out += [{"p": L(y0 - KN["d2ab"], z0 + (0.012 if k == 0 else KN["d2lz"])), "R": R, "T": KN["d2Ta"] if k == 0 else KN["d2Tr"], "servo": 1 if k == 0 else 0, "Tf": 0.3, "fx": {}},
                {"p": L(y0, z0 + 0.001), "R": R, "T": KN["d2Tt"], "servo": 0, "fx": {}},
                {"p": L(y0 + KN["d2fwd"], z0 - KN["d2press"]), "R": R, "T": KN["d2Tp"], "servo": 0, "fx": fx},
                {"p": L(y0 + KN["d2fwd"] - pull, z0 - KN["d2press"] - 0.001), "R": R, "T": T, "servo": 0, "fx": fx},
                {"p": L(y0 + KN["d2fwd"] - pull - 0.003, z0 + KN["d2lz"]), "R": R, "T": KN["d2Tl"], "servo": 0, "fx": {}}]
    out[-1] = dict(out[-1], p=L(y0 + KN["d2fwd"] - KN["d2s"][-1][0] - 0.003, z0 + 0.025), T=0.4)
    if STAGE == "full":
        out = out[:-1]                                              # the way home lifts the finger off the deck
    if STAGE == "drag":
        out += [dict(out[-1], T=20.0)]
    return out


def pinch_steps(after):
    """Side tip pinch (flatpick TipShape: thumb vs index + middle tips, ~vertical) across the deck's 63.5 mm width at
    the exposed end (box-local y = pyc), then pull straight out along the box's -y by `pull`, hold, open."""
    key, side, obj = "dk_pinch", "R", "deck"
    dig = ("thumb", "index", "middle")

    def st(ctx):
        bb = ctx.blackboard
        if key not in bb:
            pb, Rb = box_frame(ctx)
            cxy, al, aw, L_, W_, H_, zt = FK.dims(ctx, obj)
            tgt = (pb + Rb @ np.array([0.0, KN["pyc"], 0.0]))[:2]
            along = float((tgt - cxy) @ al[:2])
            ko0 = FK.FH.keep_outs
            FK.FH.keep_outs = lambda c, sd, **kw: ko0(c, sd, **{**kw, "other_arm": bool(KN.get("poa", 0))})   # the left arm holds the box beside the pinch
            try:
                b = FK.plan_side(ctx, side, obj, along=along, w=0.0635, pitches=(0.0, 12.0, -12.0, 24.0, 36.0))
            finally:
                FK.FH.keep_outs = ko0
            P = b["pose"]
            ko = FK.FH.keep_outs(ctx, side, finger_table_m=0.0, other_arm=bool(KN.get("poa", 0)))
            q_open = b["shape"].q(b["shape"].w + b["shape"].open_m)
            via = Pose(np.array([P.p[0], pb[1] - KN["pvia"], zt + 0.15]), P.R)
            pre = Pose(P.p + 0.07 * FK.UP, P.R)
            ch = FK.FH.chain(ctx, side, [via, pre, P], [q_open] * 3, ko)
            b["knots"] = [c[0] for c in ch]
            ctx.mark(skill="dk_pinch", event="plan", along=round(along, 4), errs=[round(1e3 * float(getattr(c[1], "pos_err_true_m", c[1].pos_err_m)), 1) for c in ch])
            bb[key] = b
        return bb[key]

    def touching(ctx):
        F = SQ.pad_forces(ctx, side, obj, dig)
        return F["thumb"] >= 1.0 and max(F["index"], F["middle"]) >= 1.0

    def close_q(ctx):
        sh = st(ctx)["shape"]
        return sh.q(sh.w - sh.over_m)

    def measured(sk, ctx):
        b = st(ctx)
        b["q_hold"] = dict(sk.q)
        ctx.mark(skill="dk_pinch", event="squeezed", F=SQ.pad_forces(ctx, side, obj, dig))

    def move(d_fn, n=3):
        def knots(ctx):
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
            W = k.wrist(side)
            k.sync(ctx.obs["mj_qpos"])
            dv = np.asarray(d_fn(ctx), float)
            hq = st(ctx).get("q_hold") or {n_: ctx.cmd.targets[n_] for n_ in FH.hand_names(ctx.info, side)}
            ch = FK.FH.chain(ctx, side, [Pose(W.p + dv * (i + 1) / n, W.R) for i in range(n)], [hq] * n, FK.FH.keep_outs(ctx, side, finger_table_m=0.0))
            return [c[0] for c in ch]
        return knots

    eff = {f"{side}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
    pull = lambda c: box_frame(c)[1] @ np.array([0.0, -KN["pull"], 0.002])
    return [Step("P_reach", FK.FH.JointPath(side, lambda c: st(c)["knots"], T=KN.get("Treach", 1.6), name="P_reach"), lane="R", after=after),
            Step("P_close", FK.LazyHandTo(side, close_q, T=0.8, efforts=eff, until=touching, name="P_close"), lane="R", after="P_reach"),
            Step("P_sq", SQ.Squeeze(side, obj, dig, target_N=KN["pN"], on_done=measured, name="P_sq"), lane="R", after="P_close"),
            Step("P_pull", FK.FH.JointPath(side, move(pull), T=KN["Tpull"], efforts=eff, hold_s=KN.get("phold", 0.8), name="P_pull"), lane="R", after="P_sq")]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        kol = lambda c: FH.keep_outs(c, "L", table=True)
        kor = lambda c: FH.keep_outs(c, "R", table=True, other_arm=KN.get("roa", 1) > 0, finger_table_m=KN.get("rftm"))
        steps = [Step("mon", Mon(every=F("DK_MONDT", 0.1)), lane="M"),
                 Step("L_off", JT.JointTakeoff("L", T=0.6, abd=0.3, nom={"elbow_flex": 0.35}), lane="L"),
                 Step("L_hold", TS("L", l_hold_wps, lambda c: c.blackboard["dk_l"]["pt"], lambda c: c.blackboard["dk_l"]["hq"],
                                   ko=kol, name="l_hold", timeout_s=60.0, effort=KN.get("leff"), trunk=lean_q if KN["lean"] else None,
                                   until=lambda c: bool(c.blackboard.get("dk_rel"))), lane="L", after="L_off", overlap_s=0.05)]
        if STAGE in ("rig1", "flip", "pinch", "drag", "full"):
            steps += [Step("R_off", JT.JointTakeoff("R", T=0.6, abd=0.3, nom={"elbow_flex": 0.35}), lane="R", when=lambda c: c.t >= F("DK_RT", "0.5")),
                      Step("R_notch", TS("R", r_notch_wps, lambda c: c.blackboard["dk_r"]["pt"], lambda c: c.blackboard["dk_r"]["hq"],
                                         ko=kor, name="r_notch", timeout_s=60.0, effort=KN.get("reff"),
                                         flex=None), lane="R", after="R_off", overlap_s=0.05)]
        if STAGE in ("flip", "pinch", "drag", "full"):
            steps += [Step("R_flip", TS("R", flip_wps, lambda c: c.blackboard["dk_f"]["pt"], lambda c: c.blackboard["dk_f"]["hq"],
                                        ko=kor, name="r_flip", timeout_s=60.0), lane="R", after="R_notch")]
        if STAGE in ("pinch",):
            steps += pinch_steps("R_flip")
        if STAGE == "full":
            hk = dict(retreat="up", retreat_m=KN["hret"], T=KN["hT"])
            steps += [Step("R_drag", TS("R", drag2_wps, lambda c: c.blackboard["dk_d"]["pt"], lambda c: c.blackboard["dk_d"]["hq"],
                                        ko=kor, name="r_drag", timeout_s=60.0), lane="R", after="R_flip"),
                      Step("rel", Flag("dk_rel"), lane="F", after="R_drag"),
                      Step("R_home", JH.JointHome("R", scene=("deck", "box"), **hk), lane="R", after="R_drag"),
                      Step("L_home", JH.JointHome("L", scene=("box", "box_flap"), **hk), lane="L", after="L_hold")]
        if STAGE in ("drag",):
            steps += [Step("R_drag", TS("R", drag2_wps if KN["d2"] else drag_wps, lambda c: c.blackboard["dk_d"]["pt"], lambda c: c.blackboard["dk_d"]["hq"],
                                        ko=kor, name="r_drag", timeout_s=60.0), lane="R", after="R_flip")]
        return Plan(*steps)


def _dump_log(policy, obs, a):                  # dev log (plan marks only; reads nothing from the simulator)
    import json
    d = os.environ.get("HGB_ADL_LOG_DIR")
    if d and policy.ex is not None and (a is None or int(obs["frame"]) % 60 == 0):
        with open(os.path.join(d, "plan_log.json"), "w") as fh:
            json.dump({"t": float(obs["t"]), "steps": policy.ex.summary(), "log": policy.ex.ctx.log}, fh, default=str)


_act = Policy.act


def _act_logged(self, obs):
    a = _act(self, obs)
    _dump_log(self, obs, a)
    return a


Policy.act = _act_logged
