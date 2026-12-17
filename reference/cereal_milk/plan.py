"""cereal_milk reference plan. Stage knob: CM='{"stage": "lids"}'. The right hand wraps the box's
right end (a virtual r 0.04 cylinder on its +x end) and holds it; the left index opens the flap and the bag top (TipServo arcs
about each lid's hinge line, read from the box pose)."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # reference/ (_lib)
from _lib import finehand as FH  # noqa: E402
from _lib import jointtakeoff as JT  # noqa: E402
from _lib import leanreach as LR  # noqa: E402
from _lib import palmpress as PM  # noqa: E402
from _lib.tipservo import TipServo  # noqa: E402
from _lib import pour as PL  # noqa: E402
from _lib import idlearm as IA  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import drvsync as DS  # noqa: E402
from _lib import armplan as _AP  # noqa: E402   takeoff / rest paths; driver re-sync after joint-space moves
sys.path.insert(0, str(Path(__file__).resolve().parent))
import grip as GR  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.transport import Carry, Lift, Place  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step, Skip  # noqa: E402
from hoigenbench.skills.grasp import Hold, Release, WrapGrasp  # noqa: E402
from hoigenbench.skills.reach import Reach, TrunkTo  # noqa: E402
from types import SimpleNamespace  # noqa: E402

SP = {"stage": "pour", "x": -0.07, "via": [-0.12, -0.06, 1.0], "yaw": 30.0, "rvia0": [0.42, -0.08, 1.02], "rvia": [0.38, 0.08, 0.98], "t_r": 1.6, "pin": 0.0, "sq": 0.6, "eff": 0.12, "wh": 0.20, "waz": 0.0, "wx": 0.0475, "wr": 0.05, "hm": 0.1,
      # lid arcs: hinge (y, z) in the box frame, radius, angles (deg, 0 = closed), finger pitch (deg up) start / end, knots, T per knot
      "flap": {"h": [0.040, 0.2995], "r": 0.100, "r1": 0.082, "ru": 0.17, "rv": 0.12, "d": 0.004, "r2": 0.05, "a0": -4.0, "a1": 110.0, "p0": 30.0, "p1": -40.0, "n": 9, "T": 0.3},
      "bag": {"h": [0.035, 0.2975], "r": 0.093, "r1": 0.08, "ru": 0.0, "rv": 0.15, "r2": 0.05, "a0": -12.0, "a1": 100.0, "p0": 25.0, "p1": -10.0, "n": 6, "T": 0.45},
      "pour": {"bspot": [0.177, 0.131], "pre": 60.0, "tilt": 105.0, "max": 135.0, "lip": [0.07, 0.22, 0.97], "lower": 0.09, "raise": 0.10, "rate": 25.0, "creep": 6.0, "flow": 30.0, "stop": 110,   # box back to its start spot (0.20, 0.12) (the L close arc reaches it at the present trunk (plan-time probe); at (0.22, 0.20) armplan err 79-90 mm without the v8 48 deg lean), aimed 23 mm -x / 11 mm +y for the Place drift (27-28 mm); stop 162 -> 110 (fill 62 %, 173 out)
              "back": 60.0, "bup": 60.0,   # 130 -> 162 (resumes: 130 39.3 %, 150 40.5 %, 160 42.1 %, 165 = plateau, 170 70.4 %: the tilt-back from 120 deg dumps the bed)
              
               "eff": 1.0, "wr2": 0.04, "sq2": 0.6, "hsq": 1.0, "mass": 0.12, "lift": 0.05, "Tc": 2.0, "trunk": False, "trunk_ret": True},   # v9: pour arm-only (with the trunk: trunk 65 deg/s at the pour start), the return carry with the trunk (arm-only: not_arrived 32 mm)
      "g": {"tfree": 0, "pitch": 0.3, "roll": -0.3, "zg": 0.18, "yh": -0.032, "hoff": 0.012, "mcp": 0.3, "curl": 1.0, "t_flex": 0.3, "t_abd": 1.3, "t_opp": 1.0, "t_mcp": 0.0, "t_ip": 0.0, "sq": 0.5, "tsq": 0.25, "off": 0.05, "back": [0.10, 0.0, 0.07], "lean2": [18.0, 0.0, -4.0]},
      "close": {"bag": {"h": [0.035, 0.2975], "r": 0.07, "a0": 118.0, "a1": -4.0, "d": 0.004, "x": 0.06, "n": 6, "T": 0.35},
                "flapA": {"h": [0.040, 0.2995], "r": 0.075, "a0": 200.0, "a1": 75.0, "d": 0.004, "x": 0.06, "n": 6, "T": 0.35},
                "flapB": {"h": [0.040, 0.2995], "r": 0.075, "a0": 75.0, "a1": -4.0, "d": 0.004, "x": 0.06, "n": 4, "T": 0.35}},
      "jug": {"skw": {"thread_torque": True, "return_T": 0.6, "upper_margin": 0.015}, "cup": [0.03, -0.05, 0.07], "leff": 0.2, "rgw": 0.6, "Tv": 1.4, "Ta": 1.0, "Tc": 0.8, "above": 0.05, "dz": 0.0, "relax": 0.15, "raz": -45.0, "vrel": [0.08, -0.12, 0.10], "keff": 0.15, "laz": 180.0, "lh": 0.05, "grip": 1.0, "rtrunk": False, "spot": [-0.15, 0.14], "rvia": [0.05, -0.05, 1.05], "rvia2": [0.12, -0.10, 0.33], "jlift": 0.025, "Tj": 1.6, "ltrunk": True, "tot": 420.0, "nst": 6, "endjug": 1, "present": [40, 0.10], "raz": "win", "lose": 1e6,   # dev: hook + present 40, stroke start at the window lo, C06N strokes + regrip_memory
              "twk": {"regrip_arrive_mm": 2.0, "pinch_min_tips": 2, "n_strokes": 10, "return_T": 0.6, "regrip_seek_through_N": 2.0, "center_tripod": True, "lift_freeze": True, "edge_margin_end_deg": 1.0, "lift_off_m": 0.025, "lift_T": 0.5,
                      "ratio": 2.0, "torque_hint": 0.2, "regrip_window_s": 1.2, "regrip_memory": True, "comply": True, "stiff_comply": 1.0, "stiff_hand": 1.5}},
      "mpour": {"reseed": 2, "bup": 30.0, "tout": 24.0, "path": 2, "hook": 0, "hspot": [-0.18, 0.10], "hz": 0.03, "Tset": 1.8, "hckw": {}, "ckw": {"stiff_arm": 1.3}, "psearch": [-90, -60, -45, -30, -15, 0, 15, 30, 45, 60, 90], "hold": 12.0, "eff": 0.6, "lift": 0.05, "pre": 45.0, "lip": [-0.03, 0.20, 0.98], "Tc": 1.8, "trunk": False, "tilt": 115.0, "rate": 30.0, "back": 60.0, "lower": 0.04, "raise": 0.08, "max": 145.0, "creep": 6.0, "flow": 30.0, "stop": 420},
      "wrap": {"pfix": [-0.035, 0.09, 0.80], "cpre": {"dp": [0.0, 0.06, 0.06]}, "repinch": 1, "recover": 0, "still": [0.5, 0.3, 4.0], "refresh": 0, "pin0": 1, "on": 1, "h": 0.07, "az": -165.0, "thopen": 20.0, "grip": 0.5, "mass": 0.4, "dz": 0.06, "px": -0.03, "py": 0.42, "pz": 0.06, "tilt": 50.0, "tdir": -45.0, "tat": 45.0, "raz": "win", "wait": 0.5, "away": 0.07, "spot": [0.15, 0.10], "pre": 0},
      "tail": {"tseat": 1, "tskw": {"align_up_m": 0.0}, "lh": {"norot": 0, "on": 1, "floor": 1.5, "tgt": 2.0, "ceil": 8.0, "shape": 0, "tcmc": 0, "auto": 0, "digits": ["thumb", "index", "middle"], "seat": 1, "up": 0.03, "T1": 0.8, "T2": 1.6, "arc": 0.02, "verbose": 0.25, "end": "L_mplace"}, "hold_cap": 1, "cap_at": [0.14, 0.02, 1.0], "capT": 1.5, "capkw": {"F_floor_N": 2.0, "ratio": 2.0, "grip_kw": {"stiff_hand": 1.0, "stiff_ramp": True}}, "holdkw": {}, "tup": 3.0, "on": 1, "recap": 1, "dpsi": 0.0, "mspot": [-0.12, 0.06], "mz": 0.03, "Tr": 1.6, "early": 0, "seatmode": "place", "low": 0.05, "lowT": 1.2, "touchN": 0.4, "lback": 0.015},     # wrap pour + set-down + recap; lh 3-digit 2 N / 1.5 N, wrap on (h .07 az -135 raz win pre 0), twk pinch_min_tips 2 n_strokes 10 = defaults
      "tr": 0.006, "lean": [10.0, 0.0, -4.0], "jugon": 1,   # v9: the box nearer, 10 deg lean (was 28)
      "rest": {"on": 1, "ap": 1, "dp": [0.0, -0.02, 0.04], "via": [-0.15, -0.15, 0.87], "T": 3.0},   # armplan path to the lap (L Ring4 hit the table edge 78 N)   # L lap rest after the bag (the init arm pose on the leaned trunk jammed the L tips on the table edge, 95 N median 18-40 s)
      "roff": {"pose": 0, "dp": [0.15, -0.05, 0.30], "T": 0.8, "grasp_R": 1, "ldp": None, "ldp_t3": [-0.03, -0.05, 0.26], "lT": 0.8},   # L tips hit the edge too (56 N) and R_pre dipped the R pinky onto the corner: both rise higher / further back   # R takeoff straight up first (R fingers rubbed the table edge 0.75-1.22 s, 111 N)
      # jug.twk.regrip_arrive_mm 2.0 (the re-grips closed on the cap's top rim, h 14-16 of 16 mm, and the freed cap pivoted out at the lid-off: at 2.0 it is held 3-tip);
      # tail.lh.norot 0 (v9 presents the jug tilted, the cap is held ~54 deg off the upright jug: the seat carry turns it to its seat orientation: E8, E9)
      "rpark": {"on": 1, "ap": 1, "T": 2.5, "via": None, "after": "T_up", "dp": [0.0, 0.0, 0.12], "home2": 1},   # armplan to 12 cm above the lap pose, then a joint-space home to the START posture (R_creach as in v8; the armplan lap goal failed (err 105 mm) and R_creach from there hit the chest 244 N)
        # armplan park once the trunk is up (joint-space park: thumb on the table 79 N, box knocked)   # via [0.25, -0.12, 0.90] removes the thumb impact but changes the jug chain after 46 s (the cap lost in R_cap_keep, ~89 s): kept off   # R arm to the lap after R_up (was left raised, wrist at head height, through T_up until R_creach)
      "g1": {"on": 1},   # {"on"-truthy dict} = the pour grip from the start (keys up, T1, T2)
      "toff": {"R": 1, "L": 1, "T": None, "Tl": None},   # armplan takeoff paths to R_pre / L_pre goals (R fingers hit the table edge 111 N at 1 s)
      "jnohome": 1,                                                                           # L_clback -> L_jreach directly (no L_clhome / L_off2: thumb landed 131 N on the table, 105 N on the thigh, 2 m/s)
      "lclose": {"lean": [16, 0, -4], "rs": 0, "ao": 58, "rnohome": 1, "backR": "start", "back": [-0.28, -0.08, 1.0], "rhold": 2, "trunk": "none", "mode": "plan", "posture": None, "on": 1, "h": [0.040, 0.2995], "r": 0.07, "a0": 135.0, "a1": -4.0, "x": -0.03, "d": 0.004, "app": 0.03, "n": 8, "T": 0.3, "Tv": 0.9, "via": [[-0.02, 0.44], [0.13, 0.41]]}}   # L closes the flap (+ bag top) after R_place
# jug.skw (the screw-on TwistStrokes) return_T 0.3 -> 0.6 + upper_margin 0.015 (body_upper keep-out margin): the first stroke's
#   return put the R upper arm into the chest 93 N at 100.2 s; with it (exact resume): 58 N, 0.02 s > 50 N, cap screwed to 1.0 deg
# pinned chain (CM lclose lean 16 / rs 0 / ao 58 / rhold 2 / rnohome / back / backR start + wrap.cpre + wrap.repinch):
#   88.84 E1-E9 (exact resume), cap screwed to 2.6 deg, L close posture and R chest hit at 53.7 s fixed
for _k, _v in json.loads(os.environ.get("CM") or "{}").items():     # dict knobs merge one level deep
    SP[_k] = {**SP[_k], **{k2: ({**SP[_k][k2], **v2} if isinstance(v2, dict) and isinstance(SP[_k].get(k2), dict) else v2) for k2, v2 in _v.items()}} if isinstance(_v, dict) and isinstance(SP.get(_k), dict) else _v   # two levels (jug.twk)
for _k, _v in json.loads(os.environ.get("HGB_KNOBS") or "{}").items():   # tools/search.py knobs ($HGB_KNOBS), dotted keys into SP ("rest.stiff")
    _d, _p = SP, _k.split(".")
    for _q in _p[:-1]:
        _d = _d.setdefault(_q, {})
    _d[_p[-1]] = _v
POINT = lambda s: {**{f"{s}_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", 1.35), ("curl", 1.3), ("mcp_abd", 0.0))},
                   f"{s}_index_mcp_flex": 0.12, f"{s}_index_curl": 0.08, f"{s}_index_mcp_abd": 0.0,
                   f"{s}_thumb_cmc_flex": 0.5, f"{s}_thumb_cmc_abd": 0.2, f"{s}_thumb_cmc_opp": 0.9, f"{s}_thumb_mcp_flex": 0.5, f"{s}_thumb_ip_flex": 0.5}
S = {}
BOX = "cereal_box"


from hoigenbench.skills.executor import Skill as _Sk, Status as _St  # noqa: E402


class _Mark(_Sk):                                          # g1: a no-op step (R_firm's name kept for the steps that wait on it)
    name = "mark"
    claims = ()

    def start(self, ctx):
        pass

    def step(self, ctx):
        return _St.DONE


def deg(c, key):
    return math.degrees(float(np.ravel(c.obs["extra"][key])[0]))


def tip_local(c, side):
    """(pad centre, finger direction, palm normal) of the pointing index in the wrist frame."""
    hq = POINT(side)
    _, n_loc, _ = PM.heel_local(c, side, hq)
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
    W = k.wrist(side)
    Rw, pw = np.asarray(W.R, float), np.asarray(W.p, float)
    tip = np.asarray(k.fingertips(side)[1], float)
    f_loc = FH.unit(Rw.T @ (tip - np.asarray(k.body_pose(FH.SIDE_NAME[side] + "HandIndex3").p, float)))
    k.sync(c.obs["mj_qpos"])
    return Rw.T @ (tip - pw) - SP["tr"] * f_loc, f_loc, n_loc


def box_view(c):
    """The box's right end as grasping's cylinder (axis = box z, r = half the box's depth, its surface on the +x wall)."""
    o = c.scene.obj(BOX)
    bp, bR = np.asarray(o.pos, float), np.asarray(o.R, float)
    return SimpleNamespace(axis=bR[:, 2], base=bp + bR @ np.array([SP["wx"], 0.0, 0.0]), name=BOX, height=0.295, radius=SP["wr"], extra={})


def lid_arc(c, side, spec, first_via=None, last_via=None):
    """Waypoints taking the index pad along a lid's arc: from below the free edge (angle a0) over the hinge to a1."""
    o = c.scene.obj(BOX)
    bp, bR = np.asarray(o.pos, float), np.asarray(o.R, float)
    tipc, f_loc, n_loc = tip_local(c, side)
    S["pt"], S["ko"] = tipc, FH.keep_outs(c, side, table=True)
    wps = []
    n = int(spec["n"])
    for i in range(-1, n + 1):
        u = max(i, 0) / n
        a = math.radians(spec["a0"] + u * (spec["a1"] - spec["a0"]))
        pit = math.radians(spec["p0"] + u * (spec["p1"] - spec["p0"]))
        # box frame: the lid's free edge at hinge + r (-cos a, sin a) in (y, z); the finger points +y, pitched up by `pit`
        ru, rv = spec["ru"], spec.get("rv", spec["ru"])        # r held to ru (the lid's edge rides the fingertip), in to r1 by ru + rv, then to r2
        r = spec["r"] + min(1.0, max(0.0, u - ru) / rv) * (spec["r1"] - spec["r"])
        if u > ru + rv:                                        # lower on the lid as it nears upright (the tip must not ride over its edge)
            r += (u - ru - rv) / (1.0 - ru - rv) * (spec.get("r2", spec["r1"]) - spec["r1"])
        dn = spec.get("d", 0.0) * max(0.0, 1.0 - u / (ru + rv))  # the point kept this far under the lid's face early on
        pl = np.array([SP["x"], spec["h"][0] - r * math.cos(a) - dn * math.sin(a), spec["h"][1] + r * math.sin(a) - dn * math.cos(a)])
        if i < 0:
            pl = pl + np.array([0.0, -0.035, -0.01])           # approach from the front, below the edge
        yw = math.radians(spec.get("yaw", SP["yaw"])) * (1.0 if side == "L" else -1.0)   # finger turned toward the far side (reach across)
        fw = bR @ np.array([math.sin(yw) * math.cos(pit), math.cos(yw) * math.cos(pit), math.sin(pit)])
        Rw = FH.frame(f_loc, fw, n_loc, np.array([0.0, 0.0, -1.0]))
        wps.append({"p": (lambda cc, pl=pl: np.asarray(cc.scene.obj(BOX).pos, float) + np.asarray(cc.scene.obj(BOX).R, float) @ pl), "R": Rw, "T": 0.9 if i < 0 else (0.6 if i == 0 else spec["T"]), "servo": 2 if i == 0 else 0})
    top = bp + bR @ np.array([SP["x"], -0.07, 0.42])           # up and back over the box, then out in front of it
    wps.append({"p": top, "R": wps[1]["R"], "T": 0.8})
    if last_via:
        wps.append({"p": np.asarray(last_via, float), "R": wps[1]["R"], "T": 0.8})
    if first_via is not None:
        wps.insert(0, {"p": np.asarray(first_via, float), "R": wps[0]["R"], "T": 1.0})
    return wps


class TP(PL.TiltPour):
    """TiltPour that ends 0.6 s after its tilt-back (the box's cereal count never reads quiet at the 60 deg back pose)."""
    def step(self, ctx):
        r = super().step(ctx)
        if r == FH.Status.RUNNING and self.phase == "back" and self.t_back_end is not None and ctx.t >= self.t_back_end + 0.6:
            ctx.mark(skill=self.name, event="poured_timeout_quiet")
            return FH.Status.DONE
        return r


def close_arc(c, side, spec):
    """Waypoints (index pad, finger pointing -x of the box) pushing a lid shut from its outer side: the pad rides the
    lid's arc from a0 to a1 (deg, 0 = closed) at radius r, kept `d` behind the face (opposite the closing direction);
    the palm faces the closing direction of the arc's midpoint blended with the local one (half the rotation)."""
    o = c.scene.obj(BOX)
    bR = np.asarray(o.R, float)
    tipc, f_loc, n_loc = tip_local(c, side)
    S["pt"], S["ko"] = tipc, FH.keep_outs(c, side, table=True)
    n = int(spec["n"]); am = 0.5 * (spec["a0"] + spec["a1"])
    tg = lambda a: np.array([0.0, -math.sin(math.radians(a)), -math.cos(math.radians(a))])   # closing direction (box y, z)
    wps = []
    for i in range(-1, n + 1):
        u = max(i, 0) / n
        a = spec["a0"] + u * (spec["a1"] - spec["a0"])
        ar = math.radians(a)
        t = tg(a)
        pl = np.array([spec["x"], spec["h"][0] - spec["r"] * math.cos(ar), spec["h"][1] + spec["r"] * math.sin(ar)]) - spec["d"] * t
        if i < 0:
            pl = pl - 0.03 * t + np.array([0.0, 0.0, 0.02])
        nw = FH.unit(tg(0.5 * (a + am)))
        Rw = FH.frame(f_loc, bR @ np.array([-1.0, 0.0, 0.0]), n_loc, bR @ nw)
        wps.append({"p": (lambda cc, pl=pl: np.asarray(cc.scene.obj(BOX).pos, float) + np.asarray(cc.scene.obj(BOX).R, float) @ pl),
                    "R": Rw, "T": 0.9 if i < 0 else (0.6 if i == 0 else spec["T"]), "servo": 2 if i == 0 else 0})
    return wps


def lclose_arc(c, spec):
    """The LEFT index pad (finger along +x of the box, palm toward the closing direction) comes over the box top to
    behind the standing flap (vias in the box frame), then rides the flap's arc from a0 to a1 at radius r, `d` behind its
    outer face: the flap sweeps the bag top (hinged 5 mm in front of it) shut with it."""
    tipc, f_loc, n_loc = tip_local(c, "L")
    S["ptL"], S["koL"] = tipc, FH.keep_outs(c, "L", table=True)
    bp, bR = np.asarray(c.scene.obj(BOX).pos, float), np.asarray(c.scene.obj(BOX).R, float)
    n, a0, a1, r, x = int(spec["n"]), float(spec["a0"]), float(spec["a1"]), float(spec["r"]), float(spec["x"])
    am = 0.5 * (a0 + a1)
    tg = lambda a: np.array([0.0, -math.sin(math.radians(a)), -math.cos(math.radians(a))])
    if "rs" in spec or "ao" in spec:     # the hand turns with the flap by share rs about angle ao (default: half, about the arc middle, as before; rs 0 = fixed orientation)
        ao, rs = float(spec.get("ao", am)), float(spec.get("rs", 0.5))
        Rof = lambda a: FH.frame(f_loc, bR @ np.array([1.0, 0.0, 0.0]), n_loc, bR @ FH.unit(tg(ao + rs * (a - ao))))
    else:
        Rof = lambda a: FH.frame(f_loc, bR @ np.array([1.0, 0.0, 0.0]), n_loc, bR @ FH.unit(tg(0.5 * (a + am))))
    W = lambda pl: (lambda cc, pl=pl: np.asarray(cc.scene.obj(BOX).pos, float) + np.asarray(cc.scene.obj(BOX).R, float) @ pl)
    wps = [{"p": W(np.array([x, *v])), "R": Rof(a0), "T": float(spec.get("Tv", 0.9))} for v in spec["via"]]
    for i in range(-1, n + 1):
        a = a0 + max(i, 0) / n * (a1 - a0)
        ar = math.radians(a)
        pl = np.array([x, spec["h"][0] - r * math.cos(ar), spec["h"][1] + r * math.sin(ar)]) - spec["d"] * tg(a)
        if i < 0:
            pl = pl - float(spec["app"]) * tg(a)
        wps.append({"p": W(pl), "R": Rof(a), "T": 0.6 if i <= 0 else float(spec["T"]), "servo": 2 if i == 0 else 0})
    wps.append({"p": W(np.array([x, -0.02, 0.40])), "R": Rof(a1), "T": 0.8})     # up and out in front of the box
    return wps


def lcl_app():
    """The L close arc's waypoints FROZEN in the world at the box pose when the approach starts (live box-frame
    waypoints chased the box the hand had pushed), and an armplan path (box / table / trunk kept out) to the wrist pose
    that puts the index pad at the arc's approach point (app behind the flap at a0). The TipServo then rides the arc."""
    from _lib import armplan as AP
    K = SP["lclose"]
    def plan_fn(c):
        wps = lclose_arc(c, {**K, "via": []})
        for w in wps:
            if callable(w["p"]):
                w["p"] = np.asarray(w["p"](c), float).copy()
        S["lclw"] = wps
        p0, R0 = np.asarray(wps[0]["p"], float), np.asarray(wps[0]["R"], float)
        Wg = Pose(p0 - R0 @ np.asarray(S["ptL"], float), R0)
        tr = LR.posture(c, flex=K["lean"][0], lat=K["lean"][1], rot=K["lean"][2], base=S.get("trunk0")) if K.get("lean") else ("fixed" if K.get("trunk") == "none" else K.get("trunk", "search"))   # "none" = no trunk motion in the close
        res = AP.plan_path(c, "L", [Wg], hand_q=POINT("L"), trunk=tr, posture=K.get("posture", "adl"))
        c.mark(skill="lcl_app", event="plan", ok=bool(res.ok), err_mm=res.report["goals"][-1].get("err_mm"), T=res.T,
               clear_mm=res.report.get("min_clearance_mm"))
        return res
    return AP.path_step("L", plan_fn, claims=("L_arm", "L_hand", "trunk"), name="lcl_app")


E_LIP = np.array([-0.0975, 0.0, 0.295])                   # the box's top -x corner (pour lip), box frame


def roty(a):
    ca, sa = math.cos(a), math.sin(a)
    return np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])


def cereal(c):
    lo, hi = (c.info["constants"].get("planned_particles") or {}).get("cereal", [0, 360])[:2]
    P = c.obs.get("particles")
    return None if P is None else np.asarray(P, float).reshape(-1, 3)[lo:hi]


def in_box(c, P):
    o = c.scene.obj(BOX)
    lo, hi = (np.asarray(v, float) for v in c.info["constants"]["objects"][BOX]["interior_local"])
    L = (P - np.asarray(o.pos, float)) @ np.asarray(o.R, float)
    return np.all((L >= lo - 0.003) & (L <= hi + 0.003), axis=1)


_hw0 = PL.held_water
def _held_box(c):
    """Pieces still with the box: all but those in the bowl and those down on the table (stable count: the
    interior test flickers at 60 deg tilt and the tilt-back never read quiet)."""
    P = cereal(c)
    inside = c.scene.inside_mask("bowl", points=P)
    low = P[:, 2] < float(c.scene.obj("bowl").pos[2]) + 0.06
    return int((~inside & ~low).sum())


PL.held_water = lambda c, obj: _held_box(c) if obj == BOX else _hw0(c, obj)   # the box is not round


def bowl_count(c):
    """(cereal pieces in the bowl, pieces out of the box above the bowl's rim within 12 cm of its axis: still falling)."""
    P = cereal(c)
    ib = in_box(c, P)
    inside = c.scene.inside_mask("bowl", points=P) & ~ib
    loc = c.scene.obj("bowl").to_local(P)
    top = float(c.scene._interior("bowl")[-1, 0])
    fall = ~inside & ~ib & (loc[:, 2] > top - 0.01) & (np.hypot(loc[:, 0], loc[:, 1]) <= 0.12)
    return int(inside.sum()), int(fall.sum())


def box_goal(th, lip):
    """The box base pose tilted th deg about -y (top toward -x, the bowl), its lip corner at `lip`."""
    def g(c):
        R = roty(-math.radians(th)) @ S.setdefault("R0", np.asarray(c.scene.obj(BOX).R, float))
        return Pose(np.asarray(lip, float) - R @ E_LIP, R)
    return g


JUG, CAP = "jug", "jug_cap"
HANDLE = {"axis": [0, 0, 1], "centre": [0.072, 0.0, 0.1125], "length": 0.105, "radius": 0.011}   # task constants jug.handle (+x, z 0.06-0.165)


class KeepHand(FH.HandTo):
    """Hold the hand at its present command relaxed `w` of the way toward q_open (the grasp kept, the squeeze eased)."""
    def __init__(self, side, q_open, w, **kw):
        super().__init__(side, q_open, **kw)
        self.qo, self.w = dict(q_open), float(w)

    def start(self, ctx):
        q0 = FH.commanded(ctx, list(self.qo))
        self.q1 = {k: q0[k] + self.w * (self.qo[k] - q0[k]) for k in self.qo}
        super().start(ctx)


def cap_free(c):
    return not bool(np.ravel(c.obs["extra"].get("jug_cap_thread_engaged", [1]))[0])


class HandSnapTo(FH.HandTo):
    """Record the hand's present command in S[key] at start, then move to q_goal (dict or fn(ctx))."""
    def __init__(self, side, q_goal, key, **kw):
        super().__init__(side, q_goal, **kw)
        self.key = key

    def start(self, ctx):
        q1 = self.q1(ctx) if callable(self.q1) else self.q1
        S[self.key] = FH.commanded(ctx, list(q1))
        super().start(ctx)


class LazyHandTo(FH.HandTo):
    """HandTo whose goal is fn(ctx), read at start."""
    def __init__(self, side, q_fn, **kw):
        super().__init__(side, {}, **kw)
        self.q1 = q_fn


def cap_pt(c, dz=0.0):
    cap = c.scene.obj(CAP)
    return np.asarray(cap.base, float) + np.asarray(cap.axis, float) * (0.008 + dz)


J_LIP = np.array([-0.0109, 0.0, 0.2183])                 # the jug's mouth edge away from the handle (jug frame; handle on +x)


def milk(c):
    lo, hi = (c.info["constants"].get("planned_particles") or {}).get("milk", [360, 1010])[:2]
    P = c.obs.get("particles")
    return None if P is None else np.asarray(P, float).reshape(-1, 3)[lo:hi]


def milk_count(c):
    """(milk particles in the bowl, particles above the rim within 12 cm of its axis: still falling)."""
    P = milk(c)
    inside = c.scene.inside_mask("bowl", points=P)
    loc = c.scene.obj("bowl").to_local(P)
    top = float(c.scene._interior("bowl")[-1, 0])
    fall = ~inside & (loc[:, 2] > top - 0.01) & (np.hypot(loc[:, 0], loc[:, 1]) <= 0.12)
    if SP["mpour"].get("fallx", 1):                    # milk still INSIDE the jug is not falling (the lip sits 3 cm off the bowl's
        fall &= ~(PL.in_container_mask(c, JUG, P) | PL.in_duct_mask(c, JUG, P))   # axis, the jug's own milk read fall >= stop: tilt-back at 0.08 s)
    return int(inside.sum()), int(fall.sum())


def jug_goal(th, lip):
    """The jug base pose tilted th deg about +y (top toward +x, the bowl), its mouth edge at `lip`."""
    def g(c):
        R = roty(math.radians(th)) @ S.setdefault("jR0", np.asarray(c.scene.obj(JUG).R, float))
        return Pose(np.asarray(lip, float) - R @ J_LIP, R)
    return g


def rotz(a):
    ca, sa = math.cos(a), math.sin(a)
    return np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])


def twist_z(R):
    """psi with R = swing(ez -> R ez) @ rotz(psi) (minimal swing): the jug's yaw about its own axis, tilt removed."""
    R = np.asarray(R, float); a = R[:, 2]
    v = np.cross([0.0, 0.0, 1.0], a); s_ = float(np.linalg.norm(v)); c_ = float(a[2])
    Sw = np.eye(3)
    if s_ > 1e-9:
        k = v / s_; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        Sw = np.eye(3) + s_ * K + (1 - c_) * K @ K
    M = Sw.T @ R
    return math.atan2(M[1, 0], M[0, 0])


M_R, M_Z = float(-J_LIP[0]), float(J_LIP[2])               # the mouth edge's radius / height in the jug frame


FINGERS = ("thumb", "index", "middle", "ring", "little")


def _arm_only(q, side="R"):
    return {k: v for k, v in q.items() if k.startswith(side + "_") and not any(f in k for f in FINGERS)}


class _KeepNoHome(IA.IdleHold):
    """lclose.rnohome: IdleHold (world) that ends at its release and keeps the held posture (the base class homes the arm
    joints to their hold-start values over T_home, which swept the opened R hand into the box: 4 cm, C1)."""
    def step(self, ctx):
        if self.t_rel is None and self.release is not None and self.release(ctx):
            self.t_rel = ctx.t
            ctx.mark(skill=self.name, side=self.side, event="release_nohome", err_max_mm=round(1e3 * self.err_max, 1))
            return _St.DONE
        return super().step(ctx)


def cap_lh_steps(after, tri, st):
    """The freed cap held by LoadHold (force floor, hand lane) from the twist hand-over; the arm moves on its
    own lane (JointPath, arm joints only): up along the cap axis (clear the neck), then aside to tail.cap_at; R_cap_keep waits."""
    from _lib import loadhold as LH
    from hoigenbench.skills.context import Skill, Status
    K = SP["tail"]["lh"]
    base = LH._mk()

    class CapLH(base):
        def start(self, ctx):
            from _lib import griphold as GH
            S_ = GH.sense(ctx, self.side, self.obj)
            on = [d for d in ("thumb", "index", "middle") if S_["per"].get(d, 0.0) > 0.2]
            self.digits = tuple(dict.fromkeys(["thumb"] + on)) if K.get("auto", 1) else tuple(K.get("digits", ("thumb", "index", "middle")))
            self.targets = {d: float(K["tgt"]) for d in self.digits}
            super().start(ctx)
            if K.get("tcmc"):                       # thumb closes by CMC only (no distal curl: the squeeze-out of j12)
                for n in self.joints.get("thumb", []):
                    if "mcp" in n or "ip" in n:
                        self.dir[n] = 0.0
            ctx.mark(skill="cap_lh", event="start", digits=list(self.digits), per={k: round(float(v), 2) for k, v in S_["per"].items() if v > 0.05},
                     dir={k: round(v, 2) for k, v in self.dir.items()})

    def wrist_now(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
        W = k.wrist("R")
        W = Pose(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())
        k.sync(c.obs["mj_qpos"])
        return W

    def hq(c):
        return {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("R_") and any(f in n for f in FINGERS)}

    def k_up(c):
        W, cp = wrist_now(c), c.scene.obj(CAP)
        a = np.asarray(cp.axis, float); a = a / max(np.linalg.norm(a), 1e-9)
        sol = FH.solve(c, "R", Pose(W.p + float(K["up"]) * a, W.R), hq(c), FH.keep_outs(c, "R", table=True), iters=150)
        c.mark(skill="cap_lh", event="up_plan", err_mm=round(1e3 * float(sol.pos_err_m), 2))
        return [_arm_only(FH.arm_q(sol, "R"))]

    def k_aside(c):
        W, cp = wrist_now(c), c.scene.obj(CAP)
        d = np.asarray(SP["tail"]["cap_at"], float) - np.asarray(cp.pos, float)
        mid = Pose(W.p + 0.5 * d + np.array([0.0, 0.0, float(K.get("arc", 0.02))]), W.R)
        ko = FH.keep_outs(c, "R", table=True)
        s1 = FH.solve(c, "R", mid, hq(c), ko, iters=150)
        s2 = FH.solve(c, "R", Pose(W.p + d, W.R), hq(c), ko, seed=s1.targets, iters=150)
        c.mark(skill="cap_lh", event="aside_plan", err_mm=[round(1e3 * float(s.pos_err_m), 2) for s in (s1, s2)])
        return [_arm_only(FH.arm_q(s1, "R")), _arm_only(FH.arm_q(s2, "R"))]

    class Wait(Skill):
        name = "wait"
        claims = ("R_arm",)

        def start(self, ctx):
            pass

        def step(self, ctx):
            return Status.RUNNING

    end = K.get("end", "L_mplace")
    lh_end = (lambda c: st(c, "R_slow") in ("done", "failed")) if (K.get("seat") and SP["tail"].get("seatmode") == "place") else (lambda c: st(c, "R_lid2_carry") in ("done", "failed")) if K.get("seat") else (lambda c: st(c, end) in ("done", "failed", "skipped"))
    return (
        Step("R_lh", CapLH("R", CAP, floor_N=float(K["floor"]), ceil_N=float(K.get("ceil", 8.0)), safety=1.0, shape=(tri if K.get("shape") else None),
                           verbose=float(K.get("verbose", 0.25)), key="cap_lh"),
             lane="R_hand", after=after, until=lh_end),
        Step("R_lid_off", FH.JointPath("R", k_up, T=float(K["T1"]), claims=("R_arm",), name="cap_up"), lane="R", after=after),
        Step("R_cap_hold", FH.JointPath("R", k_aside, T=float(K["T2"]), claims=("R_arm",), name="cap_aside"), lane="R", after="R_lid_off"),
        Step("R_cap_keep", Wait(), lane="R", after="R_cap_hold", until=lambda c: st(c, end) in ("done", "failed", "skipped"), timeout_s=1e6),
    )


def hook_pour_L(ctx, wr, mgoal, LiveTiltPour, mdone):
    """After the cap is held (R_cap_hold), the L wrap carries the jug upright (its start yaw: handle toward -x) to
    mpour.hspot and sets it down, opens; the L hand hooks the handle (bar hook), lifts, carries the mouth to the pre-tilt
    over the bowl, TiltPour (measured-tilt servo) about +y with the mouth edge opposite the handle, carries it back upright
    over hspot and sets it down, the hook kept for the recap. Returns (steps, hook shape)."""
    P, J = SP["mpour"], SP["jug"]
    st = lambda c, n: c.blackboard.get("steps", {}).get(n)
    hs = PL.bar_hook_shape(ctx, "L", radius=float(HANDLE["radius"]))
    spot = lambda c: np.asarray(P["hspot"], float)
    def hsearch(c):
        """the set-down yaw psi and hook azimuth: with the MEASURED in-hand wrap transform, every psi (about the current
        twist) whose upright set-down wrist pose AND hook wrist pose at hspot the L arm reaches (FH.solve); the pour poses
        depend only on the hook azimuth (plan-time probe: 0.0 mm at laz 180-240)."""
        if "hpsi" in S:
            return S["hpsi"], S["hlaz"]
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k._fk()
        Wm = k.wrist("L"); jo = c.scene.obj(JUG)
        Jp, JR = np.asarray(jo.pos, float), np.asarray(jo.R, float)
        Tp, TR = JR.T @ (np.asarray(Wm.p, float) - Jp), JR.T @ np.asarray(Wm.R, float)
        hk = {}
        for laz in P.get("hlaz", [180, 210, 240]):
            g = hs.wrist_for(PL.bar_view(c, JUG, HANDLE), region=(J["lh"], laz))
            hk[laz] = (JR.T @ (np.asarray(g.p, float) - Jp), JR.T @ np.asarray(g.R, float))
        hqw = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") and any(f in n for f in FINGERS)}
        ko = FH.keep_outs(c, "L", table=True)
        psi0 = twist_z(JR)
        sp = np.array([*P["hspot"], float(P.get("z0", 0.7405))])
        rows = []
        for d in P.get("hpsi", [-120, -90, -60, -30, 0, 30, 60, 90, 120]):
            Rg = rotz(psi0 + math.radians(d))
            s1 = FH.solve(c, "L", Pose(sp + np.array([0, 0, float(P["hz"])]) + Rg @ Tp, Rg @ TR), hqw, ko, iters=150)
            e1 = 1e3 * float(s1.pos_err_m) + 2.0 * math.degrees(float(s1.rot_err_rad))
            for laz, (hp, hR) in hk.items():
                s2 = FH.solve(c, "L", Pose(sp + Rg @ hp, Rg @ hR), dict(hs.q_closed), ko, iters=150)
                e2 = 1e3 * float(s2.pos_err_m) + 2.0 * math.degrees(float(s2.rot_err_rad))
                rows.append((round(e1 + e2 + 0.02 * abs(d), 1), d, laz, round(e1, 1), round(e2, 1)))
        best = min(rows)
        c.mark(skill="hook", event="hsearch", rows=sorted(rows)[:8], pick=best[1:3])
        S["hpsi"], S["hlaz"] = psi0 + math.radians(best[1]), best[2]
        return S["hpsi"], S["hlaz"]
    def up(c):
        return Pose(np.array([*P["hspot"], float(P.get("z0", 0.7405)) + float(P["hz"])]), rotz(hsearch(c)[0]))
    def up2(c):                                        # after the pour: upright, the jug's live yaw (no spin in the hook)
        return Pose(np.array([*P["hspot"], float(P.get("z0", 0.7405)) + float(P["hz"])]), rotz(twist_z(c.scene.obj(JUG).R)))
    lgoal = lambda c: hs.wrist_for(PL.bar_view(c, JUG, HANDLE), region=(J["lh"], hsearch(c)[1]))
    def via_knots(c):                                  # armplan path (s.51) to the hook's 5 cm standoff, the jug and table kept out
        from _lib import armplan as AP
        g = hs.wrist_for(PL.bar_view(c, JUG, HANDLE), region=(J["lh"], hsearch(c)[1]), standoff=float(P.get("hso", 0.05)))
        res = AP.plan_path(c, "L", [g], hand_q=dict(hs.q_open), trunk="fixed", idle=None, T=float(P.get("Tvia", 1.6)))
        c.mark(skill="hook", event="via_plan", err_mm=res.report["goals"][-1].get("err_mm"), T=res.T)
        return res.knots
    T = SP["tail"]
    steps = (
        Step("L_mset", Carry("L", JUG, goal=up, T=float(P["Tset"]), trunk=False, **P.get("ckw", {})), lane="L", after="L_jpres",
             when=lambda c: st(c, "R_cap_hold") in ("done", "failed") or st(c, "R_lid_release") in ("done", "skipped", "failed")),
        Step("L_mset_pl", Place("L", JUG, spot_xy=spot), lane="L", after="L_mset"),
        Step("L_mopen", Release("L", JUG, wr), lane="L", after="L_mset_pl", when=lambda c: S.__setitem__("lrel", True) is None),
        Step("L_hvia", FH.JointPath("L", via_knots, T=float(P.get("Tvia", 1.6)), name="hook_via"), lane="L", after="L_mopen"),
        Step("L_hreach2", Reach("L", goal=lgoal, shape=hs, size=2 * float(HANDLE["radius"]), trunk=J["ltrunk"], obj=JUG), lane="L", after="L_hvia"),
        Step("L_hgrasp2", PL.HookGrasp("L", JUG, hs, grip=J["grip"]), lane="L", after="L_hreach2"),
        Step("L_hhold2", Hold("L", JUG, hs, mass_kg=0.45), lane="L_hand", after="L_hgrasp2", until=lambda c: S.get("lrel2", False)),
        Step("L_hlift2", Lift("L", JUG, dz=float(P["lift"]), T=0.8), lane="L", after="L_hgrasp2"),
        Step("L_mcarry", Carry("L", JUG, goal=mgoal(P["pre"]), T=P["Tc"], trunk=P["trunk"], **P.get("hckw", {})), lane="L", after="L_hlift2"),
        Step("L_mpour", LiveTiltPour("L", JUG, J_LIP, lambda c: np.array([0.0, 1.0, 0.0]), P["tilt"], mdone, rate_deg_s=P["rate"],
                                     back_rate_deg_s=P["back"], lower_m=P["lower"], raise_m=P["raise"], tilt_max_deg=P["max"],
                                     creep_deg_s=P["creep"], flow_min=P["flow"], hold_max_s=P["hold"], trunk=P["trunk"]), lane="L", after="L_mcarry"),
        Step("L_mret", Carry("L", JUG, goal=up2, T=T["Tr"], trunk=P["trunk"]), lane="L", after="L_mpour"),
        Step("L_mplace", Place("L", JUG, spot_xy=spot), lane="L", after="L_mret"),
    )
    return steps, hs


def wrap_tail(ctx, wr, tri_unused):
    """After the cap is set down, the L wrap carries the jug's mouth over the bowl with the jug's LIVE yaw (Present
    turned it), tilts it about world +y (TiltPour about the mouth edge toward +x), tilts back, sets it down at the recap
    spot (keeps the wrap); the R hand re-pinches the cap from the table, seats and screws it; L releases; both go home."""
    from hoigenbench.skills.pinch import TripodPinch, PinchCarry, PinchRelease
    from hoigenbench.skills.twist import ThreadSeat, TwistStrokes, seat_approach_pose
    P, T, J = SP["mpour"], SP["tail"], SP["jug"]
    st = lambda c, n: c.blackboard.get("steps", {}).get(n)
    def psi(c):
        if "psi" not in S:
            S["psi"] = twist_z(c.scene.obj(JUG).R) + math.radians(T["dpsi"])
            if P.get("psearch") and not P.get("hook"):  # the jug's spin about its own axis is free for a round mouth: pick the spin
                k = c.kin                              # whose pre-tilt / full-tilt wrist poses (MEASURED in-hand transform) the L arm reaches
                k.sync(c.obs["mj_qpos"]); k._fk()
                Wm = k.wrist("L"); jo = c.scene.obj(JUG)
                Jp, JR = np.asarray(jo.pos, float), np.asarray(jo.R, float)
                Tp, TR = JR.T @ (np.asarray(Wm.p, float) - Jp), JR.T @ np.asarray(Wm.R, float)
                hq = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") and any(f in n for f in FINGERS)}
                ko = FH.keep_outs(c, "L", table=True)
                rows = []
                for dk in P["psearch"]:
                    a = S["psi"] + math.radians(dk)
                    ll = np.array([M_R * math.cos(a), -M_R * math.sin(a), M_Z])
                    e, seed = 0.0, None
                    for th in (P["pre"], P["tilt"]):
                        R = roty(math.radians(th)) @ rotz(a)
                        jp = np.asarray(P["lip"], float) - R @ ll
                        sol = FH.solve(c, "L", Pose(jp + R @ Tp, R @ TR), hq, ko, seed=seed, iters=150)
                        seed = sol.targets
                        e += 1e3 * float(sol.pos_err_m) + 2.0 * math.degrees(float(sol.rot_err_rad))
                    rows.append((round(e, 1), abs(dk), dk))
                best = min(rows)
                c.mark(skill="mpour", event="psearch", rows=[(r_[2], r_[0]) for r_ in rows], pick=best[2])
                S["psi"] += math.radians(best[2])
            c.mark(skill="mpour", event="psi", deg=round(math.degrees(S["psi"]), 1))
        return S["psi"]
    def lip_local(c):
        a = psi(c)
        return np.array([M_R * math.cos(a), -M_R * math.sin(a), M_Z])
    def mgoal(th):
        def g(c):
            R = roty(math.radians(th)) @ rotz(psi(c))
            return Pose(np.asarray(P["lip"], float) - R @ lip_local(c), R)
        return g
    class LiveTiltPour(PL.TiltPour):
        def start(self, c):
            self.pivot_local = lip_local(c)
            if P.get("reseed", 1) and P.get("path"):  # after a JointPath carry the arm driver still holds the Present's object
                from hoigenbench.skills.reach import ArmDriver   # capture + wrist_cmd (18 cm jump in 0.25 s); drop them so
                drv = ArmDriver.of(c, self.side)                 # capture() re-seeds from the JointPath's commanded wrist + measured jug
                drv.track, drv.mode, drv.wrist_cmd, drv.obj, drv.cap = None, None, None, None, None
                if P.get("reseed", 1) >= 2:                      # j4: the joint FILTER state (targets / rates) was still the Present's:
                    DS.sync(c, self.side)                        # jug shook 1.3-1.8 m/s; _lib/drvsync (same reset)
                c.mark(skill="mpour", event="reseed")
            return super().start(c)
    def mdone(c):
        n, f = milk_count(c)
        if c.t - S.get("t_mm", -1) > 0.5:
            S["t_mm"] = c.t
            c.mark(skill="mpour", event="count", bowl=n, fall=f)
        return n + f >= P["stop"]
    spot = lambda c: np.asarray(T["mspot"], float)
    up = lambda c: Pose(np.array([*T["mspot"], 0.74 + T["mz"]]), rotz(psi(c)))
    if P.get("hook"):                                  # set the jug down (wrap), re-grasp its HANDLE (hook), pour from the hook
        L, hsL = hook_pour_L(ctx, wr, mgoal, LiveTiltPour, mdone)
    else:
        hsL = None
    def mpath_knots(c):                               # approach 2: armplan path (held=jug) to the pre-tilt pose, the measured wrap transform
        from _lib import armplan as AP
        Jg = mgoal(P["pre"])(c)
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k._fk()
        Wm = k.wrist("L"); jo = c.scene.obj(JUG)
        Jp, JR = np.asarray(jo.pos, float), np.asarray(jo.R, float)
        Tp, TR = JR.T @ (np.asarray(Wm.p, float) - Jp), JR.T @ np.asarray(Wm.R, float)
        Wg = Pose(np.asarray(Jg.p, float) + np.asarray(Jg.R, float) @ Tp, np.asarray(Jg.R, float) @ TR)
        hq = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") and any(f in n for f in FINGERS)}
        res = AP.plan_path(c, "L", [Wg], hand_q=hq, held=JUG, trunk="fixed", idle=None, T=float(P["Tc"]))
        c.mark(skill="mpath", event="plan", ok=bool(getattr(res, "ok", False)), err_mm=res.report["goals"][-1].get("err_mm"), T=res.T)
        return [{n: v for n, v in q.items() if not any(f in n for f in FINGERS)} for q in res.knots]
    def msolve_knots(c):                              # joint-space carry: the pre-tilt pose solved ONCE from the present command (the
        k = c.kin                                     # Cartesian Carry flipped the L arm at 37.0-37.2 s, hand 0.7 m/s, jug slammed on the table 115 N)
        k.sync(c.obs["mj_qpos"]); k._fk()
        Wm = k.wrist("L"); jo = c.scene.obj(JUG)
        Jp, JR = np.asarray(jo.pos, float), np.asarray(jo.R, float)
        Tp, TR = JR.T @ (np.asarray(Wm.p, float) - Jp), JR.T @ np.asarray(Wm.R, float)
        Jg = mgoal(P["pre"])(c)
        Wg = Pose(np.asarray(Jg.p, float) + np.asarray(Jg.R, float) @ Tp, np.asarray(Jg.R, float) @ TR)
        hq = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") and any(f in n for f in FINGERS)}
        ko = FH.keep_outs(c, "L", table=True)
        mid = Pose(0.5 * (np.asarray(Wm.p, float) + np.asarray(Wg.p, float)) + np.array([0.0, 0.0, float(P.get("arc", 0.03))]), np.asarray(Wg.R, float))
        s1 = FH.solve(c, "L", mid, hq, ko, iters=200, restarts=False)
        s2 = FH.solve(c, "L", Wg, hq, ko, seed=s1.targets, iters=200, restarts=False)
        c.mark(skill="mpath", event="solve", err_mm=[round(1e3 * float(x.pos_err_m), 1) for x in (s1, s2)], err_deg=[round(math.degrees(float(x.rot_err_rad)), 1) for x in (s1, s2)])
        return [_arm_only(FH.arm_q(s1, "L"), "L"), _arm_only(FH.arm_q(s2, "L"), "L")]
    mcarry = (Step("L_mcarry", FH.JointPath("L", msolve_knots, T=float(P["Tc"]), claims=("L_arm",), name="msolve"), lane="L", after="L_jpres",
                   when=lambda c: st(c, "R_lid_release") in ("done", "skipped", "failed") or st(c, "R_cap_hold") in ("done", "failed")) if P.get("path") == 2 else
              Step("L_mcarry", FH.JointPath("L", mpath_knots, T=float(P["Tc"]), claims=("L_arm",), name="mpath"), lane="L", after="L_jpres",
                   when=lambda c: st(c, "R_lid_release") in ("done", "skipped", "failed") or st(c, "R_cap_hold") in ("done", "failed")) if P.get("path") else
              Step("L_mcarry", Carry("L", JUG, goal=mgoal(P["pre"]), T=P["Tc"], trunk=P["trunk"], **P.get("ckw", {})), lane="L", after="L_jpres", on_fail=Skip(),
                   when=lambda c: st(c, "R_lid_release") in ("done", "skipped", "failed") or st(c, "R_cap_hold") in ("done", "failed") or (T["early"] and st(c, "R_lid_place") in ("active", "done", "skipped"))))
    L = L if hsL is not None else (
        mcarry,
        Step("L_mpour", LiveTiltPour("L", JUG, J_LIP, lambda c: np.array([0.0, 1.0, 0.0]), P["tilt"], mdone, rate_deg_s=P["rate"],
                                     back_rate_deg_s=P["back"], lower_m=P["lower"], raise_m=P["raise"], tilt_max_deg=P["max"],
                                     creep_deg_s=P["creep"], flow_min=P["flow"], hold_max_s=P["hold"], trunk=P["trunk"], back_upright_deg=float(P.get("bup", 0.0)), timeout_s=float(P.get("tout", 30.0))), lane="L", after="L_mcarry", **({"on_fail": Skip()} if P.get("skipfail", 1) else {})),   # the 'quiet' test never passed at bup 45 in the 68 mm jug (held count kept changing 21 s) -> fail ended the chain; Skip continues. Back to 0 about the lip swung the jug INTO the bowl
        Step("L_mret", Carry("L", JUG, goal=up, T=T["Tr"], trunk=P["trunk"]), lane="L", after="L_mpour"),
        Step("L_mplace", Place("L", JUG, spot_xy=spot), lane="L", after="L_mret"),
    )
    if not T["recap"]:
        return L
    cap = ctx.scene.obj(CAP)
    h2 = float(J.get("h2", 0.008))
    tri0 = ctx.hands["R"].shape("tripod", radius=cap.radius_at(h2), h=h2, axis_tilt_deg=float(J.get("t2", 15.0)))
    lid_axis = lambda c: (c.scene.obj(CAP).base, c.scene.obj(CAP).axis)
    ik_c = {"restarts": False, "w_center": 1e-4, "center_joints": ["wrist_flex", "wrist_dev", "clav_elev", "clav_prot"]}
    carry = {"grip_mode": "depth", "F_floor_N": 1.0, "grip_kw": {"stiff_hand": 0.5, "stiff_ramp": True}, "arm_rate_deg_s": 150, "ik_kw": ik_c}
    seatc = {"free_yaw": False, "q_nom_key": "twist_window_cap_seat_q", "ik_kw": {"restarts": False, "margin_deg": 4.0, "w_center": 1e-4,
             "center_joints": ["wrist_flex", "wrist_dev", "clav_elev", "clav_prot"]}}
    seat_goal = {"up_m": 0.04, "key": "twist_window_cap_seat", "edge_margin_deg": 6.0, "weights": {"wrist_flex": 1.0, "wrist_dev": 1.0}, "pick": "span", "margin_deg": 10.0}
    seat_kw = {"control": "track", "drop_in": False, "grip_mode": "depth", "F_floor_N": 1.0, "grip_kw": {"stiff_hand": 1.0, "stiff_ramp": True}, "ik_kw": seatc["ik_kw"],
               "arm_rate_deg_s": 150, "q_nom_key": "twist_window_cap_seat_q", "press_gain": 0.004, "tilt_gain": 2.0, "max_tries": 4, "dz_max": 0.0005, "dz_backoff": 3e-05, "push_N": 1.5}
    screw_kw = {"n_strokes": 12, "window_key": "twist_window_cap_seat", "use_live": True, "load_T": 0.15, "approach": 0.012,
                "return_T": 0.3, "regrip_seek_mm_s": 80, "regrip_feel_lost": True, "regrip_open_a": -0.3, "back_guard": True,
                "regrip_seek_through_N": 2.0, "center_tripod": True, "lift_freeze": True, "min_turn_deg": 15.0,
                "edge_margin_deg": 5.0, "edge_margin_end_deg": 3.0, "path_margin_deg": 10.0, "back_home_ki": 2.0,
                "regrip_home_ki": 4.0, "comply": False, "pinch_min_tips": 2, "regrip_window_s": 0.6, "roll": False,
                "max_strokes": 16, "max_failed": 6, "timeout_s": 30, "regrip_branch_ik": True, "regrip_memory": False,
                "path_weights": {"wrist_flex": 1.0, "wrist_dev": 1.0}, "regrip_arrive_mm": 2.0, "seat_tol_deg": 3.0,
                "release_wait_s": 0.12, "release_open_T": 0.2, "release_unload_T": 0.08, **J.get("skw", {})}
    pk = {"F_tip_N": 1.0, "touch_hold": True, "k_force": 0.6, "window_s": 3.0, "dz": -0.002, "a_seek": 0.0}
    def lid_up_goal(c):
        lb = np.asarray(c.scene.obj(CAP).base, float)
        top = float(np.asarray(c.scene.obj(JUG).top, float)[2])
        return Pose(np.array([lb[0], lb[1], max(lb[2] + 0.06, top + 0.03)]), np.eye(3))
    if T.get("hold_cap"):                                  # the cap stayed in the R tripod during the pour: carry it straight over the neck
        tri0 = tri_unused
    LHK = T.get("lh") or {}
    def k_seat(c):                                         # arm-only carry of the LoadHold-held cap to the seat approach (cap goal -> wrist by the measured grasp)
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
        Wc = k.wrist("R"); Wp, WR = np.asarray(Wc.p, float).copy(), np.asarray(Wc.R, float).copy()
        k.sync(c.obs["mj_qpos"])
        co = c.scene.obj(CAP); Cp, CR = np.asarray(co.pos, float), np.asarray(co.R, float)
        Tp, TR = CR.T @ (Wp - Cp), CR.T @ WR
        g = seat_approach_pose(c, "R", CAP, JUG, tri0, direction=-1, **seat_goal)
        gp, gR = np.asarray(g.p, float), np.asarray(g.R, float)
        hq = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("R_") and any(f in n for f in FINGERS)}
        ko = FH.keep_outs(c, "R", table=True)
        Wg = Pose(gp + gR @ Tp, gR @ TR)
        if LHK.get("norot"):                               # diag: translate only (the cap keeps its in-hand orientation)
            Wg = Pose(gp + CR @ Tp, WR)
        if LHK.get("rotonly"):                             # diag: turn the wrist to the seat orientation in place
            Wg = Pose(Wp.copy(), gR @ TR)
        mid = Pose(0.5 * (Wp + Wg.p) + np.array([0.0, 0.0, float(LHK.get("arc2", 0.04))]), Wg.R)
        s1 = FH.solve(c, "R", mid, hq, ko, iters=150)
        s2 = FH.solve(c, "R", Wg, hq, ko, seed=s1.targets, iters=150)
        c.mark(skill="cap_lh", event="seat_plan", err_mm=[round(1e3 * float(x.pos_err_m), 2) for x in (s1, s2)])
        if LHK.get("norot") and LHK.get("rotfb", 1) and 1e3 * float(s2.pos_err_m) > float(LHK.get("fb_mm", 3.0)):
            # the translate-only goal is out of reach for this arm posture (47 mm, the cap set down 40 mm beside
            # the neck): turn the cap part of the way toward its seat orientation (gR) until the goal is reachable
            Rf = gR @ CR.T
            ang = math.acos(max(-1.0, min(1.0, 0.5 * (np.trace(Rf) - 1.0))))
            axv = np.array([Rf[2, 1] - Rf[1, 2], Rf[0, 2] - Rf[2, 0], Rf[1, 0] - Rf[0, 1]])
            axv = axv / (np.linalg.norm(axv) + 1e-12)
            Kx = np.array([[0.0, -axv[2], axv[1]], [axv[2], 0.0, -axv[0]], [-axv[1], axv[0], 0.0]])
            best = (1e3 * float(s2.pos_err_m), 0.0, s1, s2)
            for sfr in LHK.get("fb_s", (0.25, 0.5, 0.75, 1.0)):
                Rb = np.eye(3) + math.sin(sfr * ang) * Kx + (1.0 - math.cos(sfr * ang)) * (Kx @ Kx)
                Wb = Pose(gp + Rb @ (Wp - Cp), Rb @ WR)
                mb = Pose(0.5 * (Wp + Wb.p) + np.array([0.0, 0.0, float(LHK.get("arc2", 0.04))]), Wb.R)
                b1 = FH.solve(c, "R", mb, hq, ko, iters=150)
                b2 = FH.solve(c, "R", Wb, hq, ko, seed=b1.targets, iters=150)
                e2 = 1e3 * float(b2.pos_err_m)
                c.mark(skill="cap_lh", event="seat_fb", s=sfr, turn_deg=round(math.degrees(sfr * ang), 1), err_mm=[round(1e3 * float(b1.pos_err_m), 2), round(e2, 2)])
                if e2 < best[0]:
                    best = (e2, sfr, b1, b2)
                if e2 <= float(LHK.get("fb_mm", 3.0)):
                    break
            s1, s2 = best[2], best[3]
        return [_arm_only(FH.arm_q(s1, "R")), _arm_only(FH.arm_q(s2, "R"))]
    def k_low(c):                                          # seatmode "place": the LoadHold-held cap lowered along the jug axis onto the neck
        k = c.kin                                          # (ThreadSeat's tripod grip regulator re-shaped the 2-digit LoadHold grip and dropped it)
        k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
        Wc = k.wrist("R"); Wp, WR = np.asarray(Wc.p, float).copy(), np.asarray(Wc.R, float).copy()
        k.sync(c.obs["mj_qpos"])
        ax = np.asarray(c.scene.obj(JUG).R, float)[:, 2]
        hq = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("R_") and any(f in n for f in FINGERS)}
        sol = FH.solve(c, "R", Pose(Wp - float(T.get("low", 0.05)) * ax, WR), hq, FH.keep_outs(c, "R", table=True), iters=150)
        c.mark(skill="cap_place", event="low_plan", err_mm=round(1e3 * float(sol.pos_err_m), 2))
        return [_arm_only(FH.arm_q(sol, "R"))]
    def cap_touch(c):                                      # the cap's contact force on the jug (any direction) above the threshold
        F = sum(float(x["force"]) for x in (c.obs.get("contacts") or ()) if {x["a"], x["b"]} == {CAP, JUG})
        if F > float(T.get("touchN", 0.4)):
            c.mark(skill="cap_place", event="touch", F=round(F, 2))
            return True
        return False
    PLACE = T.get("seatmode") == "place" and LHK.get("on") and LHK.get("seat")
    R = (
        Step("R_reach_lid2", Reach("R", goal=lambda c: tri0.wrist_for(c.scene.obj(CAP), region=(h2, None)), shape=tri0, size=2 * cap.radius_at(h2), obj=CAP,
                                   other_arm_clear=0.005, stiff_arrive=1.0, upper_margin=0.01, approach_v_max=0.15), lane="R", after="R_lid_release",
             when=lambda c: st(c, "L_mpour") in ("done", "failed", "skipped") and st(c, "R_lid_release") in ("done", "skipped", "failed")),
        Step("R_pinch_lid2", TripodPinch("R", CAP, tri0, **pk), lane="R", after="R_reach_lid2"),
        Step("R_lid2_up", PinchCarry("R", CAP, goal=lid_up_goal, T=1.2, **carry), lane="R", after="R_pinch_lid2"),
        (Step("R_lid2_carry", FH.JointPath("R", k_seat, T=float(LHK.get("Ts", 1.6)), claims=("R_arm",), name="cap_seat_carry"),
              lane="R", after="R_cap_keep", when=lambda c: st(c, "L_mplace") in ("done", "failed", "skipped")) if LHK.get("on") and LHK.get("seat") else
         Step("R_lid2_carry", PinchCarry("R", CAP, goal=lambda c: seat_approach_pose(c, "R", CAP, JUG, tri0, direction=-1, **seat_goal), **{**carry, **seatc}),
             lane="R", after=("R_cap_keep" if T.get("hold_cap") else "R_lid2_up"), when=lambda c: st(c, "L_mplace") in ("done", "failed", "skipped"))),
        *((Step("R_slow", FH.JointPath("R", k_low, T=float(T.get("lowT", 1.2)), claims=("R_arm",), until=cap_touch, hold_s=0.2, name="cap_low"), lane="R", after="R_lid2_carry"),
           Step("R_seat", PinchRelease("R", CAP, tri0, soft=True, unpress=False, ik_kw={"restarts": False}, back_off=float(T.get("lback", 0.015))), lane="R", after="R_slow"),
           *((Step("R_rreach", DS.synced(Reach("R", goal=lambda c: tri0.wrist_for(c.scene.obj(CAP), region=(h2, None)), shape=tri0, size=2 * cap.radius_at(h2), obj=CAP,
                                   other_arm_clear=0.005, stiff_arrive=1.0, upper_margin=0.01, approach_v_max=0.15)), lane="R", after="R_seat",
                   when=lambda c: float(np.linalg.norm(np.asarray(c.scene.obj(CAP).R, float)[:, 2] @ np.asarray(c.scene.obj(JUG).R, float)[:, 2])) > math.cos(math.radians(float(T.get("lvl", 4.0))))),
              Step("R_rpinch", TripodPinch("R", CAP, tri0, **pk), lane="R", after="R_rreach"),     # a pinch straight after the release knocked the cap off: reach first, once it has levelled         # the released cap self-levels on the neck (51 -> 1 deg)
              *((Step("R_tseat", ThreadSeat("R", CAP, JUG, lid_axis, tri0, **{**seat_kw, **(T.get("tskw") or {})}), lane="R", after="R_rpinch"),) if T.get("tseat") == 1 else ()))   # re-pinch, then ThreadSeat catches the thread (tseat 2 = re-pinch, then TwistStrokes straight away)
             if T.get("tseat") else ()))
          if PLACE else (Step("R_seat", ThreadSeat("R", CAP, JUG, lid_axis, tri0, **seat_kw), lane="R", after="R_lid2_carry"),)),
        Step("R_screw", (DS.synced if PLACE and not T.get("tseat") else (lambda s_, side=None: s_))(TwistStrokes("R", CAP, lid_axis, tri0, direction=-1, mate=JUG, trunk=False, **screw_kw)), lane="R",
             after=("R_tseat" if PLACE and T.get("tseat") == 1 else "R_rpinch" if PLACE and T.get("tseat") == 2 else "R_seat")),
        Step("R_lid2_release", PinchRelease("R", CAP, tri0, soft=True, unpress=True, ik_kw={"restarts": False}, back_off=0.09), lane="R", after="R_screw"),
        Step("R_fhome", JH.JointHome("R", T=2.5, trunk=False, scene=(BOX, "bowl", JUG)), lane="R", after="R_lid2_release"),
        Step("L_fopen", Release("L", JUG, hsL if hsL is not None else wr), lane="L", after="L_mplace",
             when=lambda c: st(c, "R_lid2_release") in ("done", "failed") and S.__setitem__("lrel2" if hsL is not None else "lrel", True) is None),
        Step("L_fhome", JH.JointHome("L", T=2.5, trunk=False, scene=(BOX, "bowl", JUG)), lane="L", after="L_fopen"),
    )
    if T.get("hold_cap"):
        R = tuple(x for x in R if x.name not in ("R_reach_lid2", "R_pinch_lid2", "R_lid2_up"))
    if PLACE and T.get("ponly"):                           # place-only recap (the released cap levels on the neck): no re-grip / screw, R home, then L lets go
        R = tuple(x for x in R if x.name not in ("R_rreach", "R_rpinch", "R_tseat", "R_screw", "R_lid2_release"))
        R = tuple(Step(x.name, x.skill, lane=x.lane, after="R_seat", when=lambda c: float(np.asarray(c.scene.obj(CAP).R, float)[:, 2] @ np.asarray(c.scene.obj(JUG).R, float)[:, 2]) > math.cos(math.radians(float(T.get("lvl", 4.0)))) or c.t - S.setdefault("t_seated", c.t) > 3.0)
                  if x.name == "R_fhome" else
                  Step(x.name, x.skill, lane=x.lane, after=x.after, when=lambda c: st(c, "R_fhome") in ("done", "failed") and S.__setitem__("lrel", True) is None)
                  if x.name == "L_fopen" else x for x in R)
    return (*L, *R)


def jug_steps(ctx, l_after=None, r_after=None, r_when=None):
    """The left hand hooks the jug's handle (bar hook) and sets the jug at the spot, then OPENS (the jug rests
    free: a held jug on the table drifted with the body's sway); the right hand servoes its tripod pinch centre
    onto the cap (TipServo, arm only), pinches; the left re-closes its hook (the jug held while the cap turns) and the
    right unscrews (TwistStrokes) until the thread frees."""
    from hoigenbench.skills.pinch import TripodPinch
    from hoigenbench.skills.twist import TwistStrokes as _TS0
    from hoigenbench.skills.executor import Skip
    class TwistStrokes(_TS0):
        """The re-grip shift (jug.rdy m along the wrist's y on the remembered pose) in jug_steps too."""
        def _contact_pose(self, ctx, az, standoff):
            P = super()._contact_pose(ctx, az, standoff)
            dy = float(J.get("rdy", 0.0))
            if dy and getattr(self, "mem", None) is not None:
                return Pose(np.asarray(P.p, float) + np.asarray(P.R, float) @ np.array([0.0, dy, 0.0]), P.R)
            return P
    J = SP["jug"]
    st = lambda c, n: c.blackboard.get("steps", {}).get(n)
    hs = PL.bar_hook_shape(ctx, "L", radius=float(HANDLE["radius"]))
    cap = ctx.scene.obj(CAP)
    tripod = ctx.hands["R"].shape("tripod", radius=cap.radius_at(0.008), h=0.008, **({"axis_tilt_deg": float(J["tat"])} if J.get("tat") else {}))
    S["hs"], S["tri"] = hs, tripod
    st = lambda c, n: c.blackboard.get("steps", {}).get(n)
    lgoal = lambda c: hs.wrist_for(PL.bar_view(c, JUG, HANDLE), region=(J["lh"], J["laz"]))
    tw = {"load_T": 0.35, "approach": 0.015, "return_T": 0.5, "regrip_seek_mm_s": 50, "stroke_deg": 45, "regrip_feel_lost": True,
          "regrip_open_a": -0.3, "back_guard": True, **J["twk"]}
    def tri_R(c):
        if "triR" not in S:
            az = J["raz"]
            if isinstance(az, str):                          # "win": the unscrew window's start (twist.stroke_start_az, + J["razoff"])
                from hoigenbench.skills.twist import stroke_start_az
                az = stroke_start_az(c, "R", CAP, tripod, mate=JUG) + float(J.get("razoff", 0.0))
                c.mark(skill="jug", event="raz", az=round(az, 1))
            g = tripod.wrist_for(c.scene.obj(CAP), region=(0.008, az))
            S["triR"] = np.asarray(g.R, float)
            S["tript"] = S["triR"].T @ (cap_pt(c) - np.asarray(g.p, float))     # the pinch centre in the wrist frame
        return S["triR"]
    def cap_wps(c):
        R = tri_R(c)
        return [{"p": cap_pt(c) + np.asarray(J["vrel"], float), "R": R, "T": J["Tv"]},
                {"p": lambda cc: cap_pt(cc, J["above"]), "R": R, "T": J["Ta"], "servo": 2},
                {"p": lambda cc: cap_pt(cc, J["dz"]), "R": R, "T": J["Tc"], "servo": 2}]
    if SP["wrap"].get("on"):                                      # the left hand WRAPS the jug body (bottle_pour's L grasp), presents it tilted (drink_water tilted50); R tripod (axis tilt) + strokes
        from hoigenbench.skills.transport import Present
        from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease
        from hoigenbench.skills import events as EV
        from hoigenbench.skills.executor import Skip
        from hoigenbench.agents.adl.plans import bottle_pour as BP
        BP.SRC, BP.LID = JUG, CAP
        W = SP["wrap"]
        jug = ctx.scene.obj(JUG)
        wr = ctx.hands["L"].shape("wrap", radius=jug.radius_at(W["h"]), obj=jug, thumb="body")
        tri2 = ctx.hands["R"].shape("tripod", radius=cap.radius_at(0.008), h=0.008, axis_tilt_deg=float(W["tat"]))
        S["wr"], S["tri"] = wr, tri2
        def pres(c):
            if "pres" not in S:
                shL, shR = (np.asarray(c.kin.body_pose(n).p, float) for n in ("LeftArm", "RightArm"))
                ch = 0.5 * (shL + shR)
                a = math.radians(W["tdir"])
                t = np.array([math.cos(a), math.sin(a), 0.0])
                from scipy.spatial.transform import Rotation as Rot
                R = Rot.from_rotvec(np.cross([0, 0, 1.0], t) * math.radians(W["tilt"])).as_matrix()
                S["pres"] = Pose(np.array([ch[0] + W["px"], max(-0.05, ch[1] + W["py"]), c.scene.table_z + W["pz"]]) if not W.get("pfix") else np.asarray(W["pfix"], float), R)
                c.mark(skill="jug", event="present_pose", p=np.round(S["pres"].p, 3).tolist())
            return S["pres"]
        def wraz(c):                                               # thumb az at the stroke window's lo end when raz == "win"
            if W["raz"] != "win":
                return W["raz"]
            if "wraz" not in S:
                from hoigenbench.skills.twist import stroke_start_az
                S["wraz"] = stroke_start_az(c, "R", CAP, tri2, mate=JUG) + float(W.get("razoff", 0.0))
                c.mark(skill="jug", event="raz", az=round(S["wraz"], 1))
            return S["wraz"]
        jstill = EV.held_for(EV.stationary(JUG, v=float(W["still"][3] if len(W.get("still") or []) >= 4 else 0.01), w=0.1), float((W.get("still") or [0.6])[0]))   # R waits for the presented jug to stop
        def faz(c):                                                # the fresh re-pinch's az, from the live window (cached once)
            if "faz" not in S:
                from hoigenbench.skills.twist import stroke_start_az
                a = stroke_start_az(c, "R", CAP, tri2, mate=JUG)
                S["faz"] = float(a) if a is not None else float(wraz(c))
                c.mark(skill="jug", event="faz", az=round(S["faz"], 1), live=a is not None)
            return S["faz"]
        twk = {"n_strokes": 4, "comply": True, "stiff_comply": 0.6, "load_T": 0.35, "approach": 0.015, "return_T": 0.6, "regrip_seek_mm_s": 50,
               "regrip_feel_lost": True, "regrip_open_a": -0.3, "back_guard": True, "regrip_seek_through_N": 2.0,
               "center_tripod": True, "lift_freeze": True, "edge_margin_end_deg": 1.0, "lift_off_m": 0.025, "lift_T": 0.5, **J["twk"]}
        pk = dict(F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0, seek_through_N=2.0, timeout_s=5.0, center=True)
        lq_open = {k: hs.q_open[k] for k in hs.q_open}
        pre = (    # the validated handle hook: the jug carried from its far start to the spot, set down, the hook opened
            Step("L_hreach", Reach("L", goal=lgoal, shape=hs, size=2 * float(HANDLE["radius"]), trunk=J["ltrunk"], obj=JUG), lane="L",
                 **({"after": l_after} if l_after else {})),
            Step("L_hgrasp", PL.HookGrasp("L", JUG, hs, grip=J["grip"]), lane="L", after="L_hreach"),
            Step("L_hhold", Hold("L", JUG, hs, mass_kg=0.4), lane="L_hand", after="L_hgrasp", until=lambda c: st(c, "L_hplace") == "done"),
            Step("L_hlift", Lift("L", JUG, dz=J["jlift"], T=0.7), lane="L", after="L_hgrasp"),
            Step("L_hcarry", Carry("L", JUG, goal=lambda c: Pose(np.array([J["spot"][0], J["spot"][1], 0.74 + J["jlift"]]), S.setdefault("jR0", np.asarray(c.scene.obj(JUG).R, float))),
                                   T=J["Tj"], trunk=True), lane="L", after="L_hlift"),
            Step("L_hplace", Place("L", JUG, spot_xy=lambda c: np.asarray(J["spot"], float)), lane="L", after="L_hcarry"),
            Step("L_hopen", FH.HandTo("L", lq_open, T=0.4), lane="L", after="L_hplace"),
        ) if W.get("pre") else ()
        cwhen = ((lambda c: (lambda s_: st(c, "L_jpres") == "active" and ((s_ and c.t - S.setdefault("tpa", c.t) >= W["still"][1]) or c.t - S.setdefault("tpa1", c.t) > (W["still"][2] if len(W["still"]) > 2 else 1e9)))(jstill(c))) if W.get("still") else
                 (lambda c: st(c, "L_jpres") == "active" and (bool(c.blackboard.get(f"presented_{JUG}")) or c.t - S.setdefault("tpa", c.t) > W.get("pwait", 3.0)) and c.t - S.setdefault("tpres", c.t) > W["wait"]))
        def tri_ok(c):                                            # all three tripod tips press the cap (>= wrap.rpN, default 0.8 N)
            from hoigenbench.skills import _b2util as _U
            f = _U.tip_forces(c, "R", CAP, ("thumb", "index", "middle"))
            ok = all(f.get(d, 0.0) >= float(W.get("rpN", 0.8)) for d in ("thumb", "index", "middle"))
            c.mark(skill="jug", event="tri_check", tips={k: round(float(v), 2) for k, v in f.items()}, ok=ok)
            return ok
        def rcpre_ap(c):                                          # wrap.cpre {up, dp, T, posture}: the R hand to a standoff above the cap grasp (open tripod), armplan
            g = tri2.wrist_for(c.scene.obj(CAP), region=(0.008, wraz(c)))
            cp = W["cpre"]; a = np.asarray(c.scene.obj(CAP).axis, float); a = a / max(np.linalg.norm(a), 1e-9)
            p = np.asarray(g.p, float) + float(cp.get("up", 0.0)) * a + np.asarray(cp.get("dp", [0.0, 0.06, 0.06]), float)   # world offset: in front of / above the grasp (the cap is presented ~8 cm from the chest)
            res = _AP.plan_path(c, "R", [Pose(p, np.asarray(g.R, float))], hand_q={k: tri2.q_open[k] for k in tri2.q_open}, trunk="fixed", idle=None,
                                posture=cp.get("posture", "adl"), T=(float(cp["T"]) if cp.get("T") else None))
            c.mark(skill="r_cpre", event="ap_plan", ok=bool(res.ok), err_mm=res.report["goals"][-1].get("err_mm"), T=res.T, clear=res.report.get("min_clearance_mm"))
            return res
        def cyc_steps(W, tri2, twk, pk, cap, wraz):
            """Closed-loop re-aim: each stroke = a FRESH Reach of the tripod onto the measured cap (window start az,
            re-computed live) + TripodPinch + ONE stroke (regrasp False) + PinchRelease; cycles skip once the cap is free."""
            from hoigenbench.skills.twist import stroke_start_az
            free = lambda c: bool(cap_free(c))
            def az_live(c, k):
                key = f"cyc_az{k}"
                if key not in S:
                    S[key] = stroke_start_az(c, "R", CAP, tri2, mate=JUG) + float(W.get("razoff", 0.0))
                    c.mark(skill="jug", event="cyc_az", k=k, az=round(S[key], 1))
                return S[key]
            tw1 = {**twk, "n_strokes": 1, "regrasp": False, **W.get("cykw", {})}
            out = []
            for k in range(int(W["cyc"])):
                rn, pn, tn, ln = (("R_creach", "R_cpinch", "R_unscrew", "R_crel0") if k == 0 else (f"R_creach{k}", f"R_cpinch{k}", f"R_ctw{k}", f"R_crel{k}"))
                if k > 0:
                    out += [Step(rn, Reach("R", goal=(lambda kk: (lambda c: tri2.wrist_for(c.scene.obj(CAP), region=(0.008, az_live(c, kk)))))(k), shape=tri2,
                                           size=2 * cap.radius_at(0.008), obj=CAP, other_arm_clear=0.005, stiff_arrive=1.0, tilt_fail_deg=80.0, trunk=False),
                                 lane="R", after=f"R_crel{k - 1}", skip_if=free),
                            Step(pn, TripodPinch("R", CAP, tri2, **pk), lane="R", after=rn, skip_if=free)]
                out += [Step(tn, TwistStrokes("R", CAP, lambda c: (c.scene.obj(CAP).base, c.scene.obj(CAP).axis), tri2, direction=+1, mate=JUG, done_fn=cap_free, **tw1),
                             lane="R", after=pn, skip_if=(free if k > 0 else None)),
                        Step(ln, PinchRelease("R", CAP, tri2, soft=True, unpress=True, ik_kw={"restarts": False}, back_off=float(W.get("cyback", 0.03))),
                             lane="R", after=tn, skip_if=free)]
            out[-1] = Step(out[-1].name, out[-1].skill, lane="R", after=out[-1].after, skip_if=lambda c: True)    # the last cycle keeps the pinch
            S["cyc_last"] = out[-1].name
            return tuple(out)
        return (*pre,
            Step("L_jreach", (DS.synced if W.get("jsync", 1) else (lambda s_, side=None: s_))(Reach("L", goal=lambda c: wr.wrist_for(c.scene.obj(JUG), region=(W["h"], W["az"])), shape=wr, size=2 * jug.radius_at(W["h"]),
                                   trunk=W.get("rtr", True), obj=JUG, thumb_open_deg=W["thopen"])), lane="L", **({"after": "L_hopen"} if W.get("pre") else {"after": l_after} if l_after else {})),
            Step("L_jgrasp", WrapGrasp("L", JUG, wr, grip=W["grip"], **({"push_stop_mm": float(W["pstop"])} if W.get("pstop") else {}), **({"palm_first": False} if W.get("nopalm") else {})), lane="L", after="L_jreach", overlap_s=0.15),   # pstop / nopalm (the seek knocked the 68 mm jug over)
            Step("L_jhold", Hold("L", JUG, wr, mass_kg=W["mass"], thumb_alpha=0.3, pull_in={"mcp": -0.2, "curl": 0.35, "cmc": 0.3}),
                 lane="L_hand", after="L_jgrasp", until=lambda c: S.get("lrel", False), guard_trunk=True),
            Step("L_jlift", Lift("L", JUG, dz=W["dz"], T=0.8, lifted_frac=0.7, stiff_arm=1.1), lane="L", after="L_jgrasp"),
            Step("L_jpres", Present("L", JUG, goal=pres, hold_T=None, stiff_arm=1.3, free_yaw=not W.get("pin0"), **({"recover": bool(W["recover"])} if W.get("recover") is not None else {})), lane="L", after="L_jlift", overlap_s=0.4,   # recover False (a drop and pinch misses came from recover moves)
                 until=lambda c: st(c, "R_lid_off") == "done", guard_trunk=True),
            *((Step("R_cpre", _AP.path_step("R", rcpre_ap, name="r_cpre"), lane="R", after=r_after, when=cwhen),) if W.get("cpre") else ()),   # armplan (trunk kept out, ADL posture) to a standoff above the cap first (R_creach from the lap hit the chest 194 N at 53.7 s)
            Step("R_creach", (DS.synced if W.get("jsync", 1) else (lambda s_, side=None: s_))(Reach("R", goal=lambda c: tri2.wrist_for(c.scene.obj(CAP), region=(0.008, wraz(c))), shape=tri2, size=2 * cap.radius_at(0.008),
                                   obj=CAP, other_arm_clear=0.005, stiff_arrive=1.0, tilt_fail_deg=80.0, trunk=bool(W.get("rtrunkR", False)))),
                 lane="R", **({"after": "R_cpre"} if W.get("cpre") else {"after": r_after, "when": cwhen})),
            Step("R_cpinch", TripodPinch("R", CAP, tri2, **pk), lane="R", after="R_creach"),
            *((Step("R_unscrew", TwistStrokes("R", CAP, lambda c: (c.scene.obj(CAP).base, c.scene.obj(CAP).axis), tri2, direction=+1,
                                           mate=JUG, done_fn=cap_free, **{**twk, **({"lift_off_m": 0.0} if W.get("refresh") or W.get("repinch") else {})}), lane="R", after="R_cpinch"),) if not W.get("cyc") else
              cyc_steps(W, tri2, twk, pk, cap, wraz)),
            *((Step("R_frel", PinchRelease("R", CAP, tri2, soft=True, unpress=True, ik_kw={"restarts": False}, back_off=float(W["refresh"])), lane="R", after="R_unscrew"),
               Step("R_freach", Reach("R", goal=lambda c: tri2.wrist_for(c.scene.obj(CAP), region=(0.008, faz(c))), shape=tri2, size=2 * cap.radius_at(0.008),
                                      obj=CAP, other_arm_clear=0.005, stiff_arrive=1.0, tilt_fail_deg=80.0, trunk=False), lane="R", after="R_frel"),
               Step("R_fpinch", TripodPinch("R", CAP, tri2, **pk), lane="R", after="R_freach")) if W.get("refresh") else ()),
            *((Step("R_repinch", TripodPinch("R", CAP, tri2, **{**pk, **(W.get("rpkw") or {})}), lane="R", after="R_unscrew", on_fail=Skip(),
                    skip_if=lambda c: st(c, "R_unscrew") == "done" and tri_ok(c)),) if W.get("repinch") else ()),   # wrap.repinch: the freed cap left on the neck (no twist lift) is re-pinched with all three tips when one is off (index off after the last stroke)
            *(cap_lh_steps("R_repinch" if W.get("repinch") else "R_unscrew", tri2, st) if (SP["tail"].get("lh") or {}).get("on") else (
            Step("R_lid_off", PinchCarry("R", CAP, goal=BP.lid_clear_live, T=0.6, **BP.LID_GRIP_C06N), lane="R", after=(f"R_crel{int(W['cyc']) - 1}" if W.get("cyc") else "R_fpinch" if W.get("refresh") else "R_unscrew")),
            *((Step("R_cap_hold", PinchCarry("R", CAP, goal=lambda c: Pose(np.asarray(SP["tail"]["cap_at"], float), np.asarray(c.scene.obj(CAP).R, float)), T=SP["tail"]["capT"], **{**BP.LID_GRIP_C06N, **SP["tail"]["capkw"]}),
                    lane="R", after="R_lid_off"),
               Step("R_cap_keep", PinchHold("R", CAP, tri2, grip_mode="depth", **SP["tail"]["holdkw"]), lane="R", after="R_cap_hold",
                    until=lambda c: c.blackboard.get("steps", {}).get("L_mplace") in ("done", "failed", "skipped"), timeout_s=1e6))
              if SP["tail"].get("hold_cap") else (
              Step("R_lid_away", PinchCarry("R", CAP, goal=lambda c: BP.lid_away_live(c, side_m=W["away"]), T=0.8, **BP.LID_GRIP_C06N), lane="R", after="R_lid_off", on_fail=Skip()),
              Step("R_lid_place", PinchCarry("R", CAP, goal=lambda c: BP.lid_spot_pose(c, W["spot"]), T=1.2, lower_to_contact=True, **{**BP.LID_GRIP_C06N, **BP.LID_PLACE_R4}),
                   lane="R", after="R_lid_away", on_fail=Skip()),
              Step("R_lid_settle", PinchHold("R", CAP, tri2, grip_mode="depth"), lane="R", after="R_lid_place",
                   until=EV.held_for(EV.stationary(CAP, v=0.004, w=0.05), 0.25), timeout_s=1.2, on_fail=Skip()),
              Step("R_lid_release", PinchRelease("R", CAP, tri2, **BP.LID_RELEASE_C06N), lane="R", after="R_lid_settle", on_fail=Skip()),
              )))),
            *(wrap_tail(ctx, wr, tri2) if SP["tail"]["on"] else ()),
        )
    def capoff_steps(tri):                                # E6: the freed cap lifted along the jug's axis, moved aside, set on the table, released (bottle_pour's C06N lid steps)
        from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease
        from hoigenbench.skills import events as EV
        from hoigenbench.agents.adl.plans import bottle_pour as BP
        BP.SRC, BP.LID = JUG, CAP
        return (
            Step("R_lid_off", PinchCarry("R", CAP, goal=BP.lid_clear_live, T=0.6, **BP.LID_GRIP_C06N), lane="R", after="R_unscrew"),
            Step("R_lid_away", PinchCarry("R", CAP, goal=lambda c: BP.lid_away_live(c, side_m=J.get("away", 0.10)), T=0.8, **BP.LID_GRIP_C06N), lane="R", after="R_lid_off", on_fail=Skip()),
            Step("R_lid_place", PinchCarry("R", CAP, goal=lambda c: BP.lid_spot_pose(c, J.get("cspot", (0.10, 0.08))), T=1.2, lower_to_contact=True, **{**BP.LID_GRIP_C06N, **BP.LID_PLACE_R4}),
                 lane="R", after="R_lid_away", on_fail=Skip()),
            Step("R_lid_settle", PinchHold("R", CAP, tri, grip_mode="depth"), lane="R", after="R_lid_place",
                 until=EV.held_for(EV.stationary(CAP, v=0.004, w=0.05), 0.25), timeout_s=1.2, on_fail=Skip()),
            Step("R_lid_release", PinchRelease("R", CAP, tri, **BP.LID_RELEASE_C06N), lane="R", after="R_lid_settle", on_fail=Skip()),
        )
    if J.get("present"):                                   # drink_water-style presentation: the jug held up, tilted toward the right hand
        th, dz = J["present"]
        return (
            Step("L_jreach", Reach("L", goal=lgoal, shape=hs, size=2 * float(HANDLE["radius"]), trunk=J["ltrunk"], obj=JUG), lane="L",
                 **({"after": l_after} if l_after else {})),
            Step("L_jgrasp", PL.HookGrasp("L", JUG, hs, grip=J["grip"]), lane="L", after="L_jreach"),
            Step("L_jhold", Hold("L", JUG, hs, mass_kg=J.get("hmass", 0.4), lose_s=J.get("lose", 0.15), **J.get("hkw", {})), lane="L_hand", after="L_jgrasp", until=lambda c: S.get("lrel", False)),
            Step("L_jlift", Lift("L", JUG, dz=J["jlift"], T=0.7), lane="L", after="L_jgrasp"),
            Step("L_jcarry", Carry("L", JUG, goal=lambda c: Pose(np.array([J["spot"][0], J["spot"][1], 0.74 + dz]),
                                                              roty(math.radians(th)) @ S.setdefault("jR0", np.asarray(c.scene.obj(JUG).R, float))),
                                   T=J["Tj"], trunk=True), lane="L", after="L_jlift"),
            Step("R_creach", TipServo("R", cap_wps, lambda c: S["tript"], tripod.q_open, ko=lambda c: FH.keep_outs(c, "R", table=True), name="cap_reach"),
                 lane="R", after=r_after, when=lambda c: st(c, "L_jcarry") == "done"),
            Step("R_cpinch", TripodPinch("R", CAP, tripod, F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0), lane="R", after="R_creach"),
            Step("R_unscrew", TwistStrokes("R", CAP, lambda c: (c.scene.obj(CAP).base, c.scene.obj(CAP).axis), tripod, direction=+1, total_deg=J["tot"],
                                           n_strokes=J["nst"], mate=JUG, done_fn=cap_free, **tw), lane="R", after="R_cpinch", **({"on_fail": Skip()} if J.get("endjug") else {})),
            *(capoff_steps(tripod) if J.get("capoff") else ()),
            *((Step("R_capup", TipServo("R", lambda c: [{"p": cap_pt(c) + np.asarray(J["cup"], float), "R": np.asarray(tri_R(c), float), "T": 0.9}],
                                     lambda c: S["tript"], lambda c: FH.commanded(c, list(tripod.q_open)), name="cap_up"), lane="R", after="R_unscrew"),) if not J.get("endjug") else (
            # end the jug chain cleanly after the strokes (cap still on): R lets go and goes home, L sets the jug down upright, opens, goes home
            *(() if J.get("capoff") else (Step("R_jrel", FH.HandTo("R", tripod.q_open, T=0.4), lane="R", after="R_unscrew"),)),
            Step("R_jup", TipServo("R", lambda c: [{"p": cap_pt(c) + np.array([0.06, -0.06, 0.08]), "R": np.asarray(tri_R(c), float), "T": 0.8}],
                                   lambda c: S["tript"], tripod.q_open, ko=lambda c: FH.keep_outs(c, "R", table=True), name="cap_leave"), lane="R", after="R_lid_release" if J.get("capoff") else "R_jrel"),
            Step("R_jhome", JH.JointHome("R", T=2.5, trunk=False, scene=(BOX, "bowl", JUG)), lane="R", after="R_jup"),
            Step("L_jback", Carry("L", JUG, goal=lambda c: Pose(np.array([J["spot"][0], J["spot"][1], 0.74 + 0.03]), S["jR0"]), T=1.6, trunk=True),
                 lane="L", after="L_jcarry", when=lambda c: st(c, "R_jup") == "done"),
            Step("L_jplace", Place("L", JUG, spot_xy=lambda c: np.asarray(J["spot"], float)), lane="L", after="L_jback"),
            Step("L_jopen", FH.HandTo("L", {k: hs.q_open[k] for k in hs.q_open}, T=0.4), lane="L", after="L_jplace",
                 when=lambda c: S.__setitem__("lrel", True) is None),
            Step("L_jhome", JH.JointHome("L", T=2.5, trunk=False, scene=(BOX, "bowl", JUG)), lane="L", after="L_jopen"),
            )),
        )
    lq_open = {k: hs.q_open[k] for k in hs.q_open}
    return (
        Step("L_jreach", Reach("L", goal=lgoal, shape=hs, size=2 * float(HANDLE["radius"]), trunk=J["ltrunk"], obj=JUG), lane="L",
             **({"after": l_after} if l_after else {})),
        Step("L_jgrasp", PL.HookGrasp("L", JUG, hs, grip=J["grip"]), lane="L", after="L_jreach"),
        Step("L_jhold", Hold("L", JUG, hs, mass_kg=0.4), lane="L_hand", after="L_jgrasp", until=lambda c: st(c, "L_jplace") == "done"),
        Step("L_jopen", HandSnapTo("L", lq_open, "lq_grip", T=0.4, hold_until=lambda c: st(c, "R_cpinch") == "done", timeout_s=1e6), lane="L_hand", after="L_jhold"),
        Step("L_jregrip", LazyHandTo("L", lambda c: {k: lq_open[k] + J["rgw"] * (S["lq_grip"][k] - lq_open[k]) for k in S["lq_grip"]}, T=0.4, efforts={f"L_{f}": J["leff"] for f in ("thumb", "index", "middle", "ring", "little")},
                                    until=lambda c: st(c, "R_capup") == "done", hold_until=lambda c: True, timeout_s=1e6), lane="L_hand", after="L_jopen"),
        Step("L_jlift", Lift("L", JUG, dz=J["jlift"], T=0.7), lane="L", after="L_jgrasp"),
        Step("L_jcarry", Carry("L", JUG, goal=lambda c: Pose(np.array([J["spot"][0], J["spot"][1], 0.74 + J["jlift"]]), S.setdefault("jR0", np.asarray(c.scene.obj(JUG).R, float))),
                               T=J["Tj"], trunk=True), lane="L", after="L_jlift"),
        Step("L_jplace", Place("L", JUG, spot_xy=lambda c: np.asarray(J["spot"], float)), lane="L", after="L_jcarry"),
        Step("R_creach", TipServo("R", cap_wps, lambda c: S["tript"], tripod.q_open, ko=lambda c: FH.keep_outs(c, "R", table=True), name="cap_reach"),
             lane="R", after=r_after, when=lambda c: st(c, "L_jopen") is not None and st(c, "L_jopen") != "pending"),
        Step("R_cpinch", TripodPinch("R", CAP, tripod, F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0), lane="R", after="R_creach"),
        Step("R_unscrew", TwistStrokes("R", CAP, lambda c: (c.scene.obj(CAP).base, c.scene.obj(CAP).axis), tripod, direction=+1, total_deg=J["tot"],
                                       n_strokes=J["nst"], mate=JUG, done_fn=cap_free, **tw), lane="R", after="R_cpinch",
             when=lambda c: st(c, "L_jregrip") is not None and st(c, "L_jregrip") != "pending"),
        Step("R_capup", TipServo("R", lambda c: [{"p": cap_pt(c) + np.asarray(J["cup"], float), "R": np.asarray(tri_R(c), float), "T": 0.9}],
                                 lambda c: S["tript"], lambda c: FH.commanded(c, list(tripod.q_open)), name="cap_up"), lane="R", after="R_unscrew"),
        Step("R_caphold", LazyHandTo("R", lambda c: FH.commanded(c, list(tripod.q_open)), T=0.1, hold_until=lambda c: S.get("capdown", False), timeout_s=1e6),
             lane="R_hand", after="R_capup"),
        *(pour_jug(ctx) if J.get("pour") else ()),
    )


def jug3_steps(ctx, l_after=None, r_after=None):
    """Task v4: the jug STANDS on the table near the left hand. L hooks its handle (fingers through the opening) and
    keeps it there; R servoes its tripod onto the cap from above (window start az), pinches, unscrews (TwistStrokes, the
    3-lead 180 deg thread) until free, then lifts the cap off, sets it on the table and lets go."""
    from hoigenbench.skills.pinch import TripodPinch
    from hoigenbench.skills.twist import TwistStrokes as _TS
    from hoigenbench.skills.executor import Skip
    J = SP["jug"]
    class TwistStrokes(_TS):
        """The re-grip's remembered pose shifted jug.rdy m along the wrist's y (slipping re-grips sat ~3 mm off)."""
        def _contact_pose(self, ctx, az, standoff):
            P = super()._contact_pose(ctx, az, standoff)
            dy = float(J.get("rdy", 0.0))
            if dy and getattr(self, "mem", None) is not None:
                return Pose(np.asarray(P.p, float) + np.asarray(P.R, float) @ np.array([0.0, dy, 0.0]), P.R)
            return P
    st = lambda c, n: c.blackboard.get("steps", {}).get(n)
    hs = PL.bar_hook_shape(ctx, "L", radius=float(HANDLE["radius"]))
    cap = ctx.scene.obj(CAP)
    tripod = ctx.hands["R"].shape("tripod", radius=cap.radius_at(0.008), h=0.008)
    S["hs"], S["tri"] = hs, tripod
    lgoal = lambda c: hs.wrist_for(PL.bar_view(c, JUG, HANDLE), region=(J["lh"], J["laz"]), standoff=float(J.get("lso", 0.0)))
    tw = {"load_T": 0.35, "approach": 0.015, "return_T": 0.5, "regrip_seek_mm_s": 50, "stroke_deg": 45, "regrip_feel_lost": True,
          "regrip_open_a": -0.3, "back_guard": True, **J["twk"]}
    def tri_R(c):
        if "triR" not in S:
            from hoigenbench.skills.twist import stroke_start_az
            az = stroke_start_az(c, "R", CAP, tripod, mate=JUG) + float(J.get("razoff", 0.0)) if J["raz"] == "win" else float(J["raz"])
            c.mark(skill="jug", event="raz", az=round(az, 1))
            g = tripod.wrist_for(c.scene.obj(CAP), region=(0.008, az))
            S["triR"] = np.asarray(g.R, float)
            S["tript"] = S["triR"].T @ (cap_pt(c) - np.asarray(g.p, float))
        return S["triR"]
    def cap_wps(c):
        R = tri_R(c)
        return [{"p": cap_pt(c) + np.asarray(J["vrel"], float), "R": R, "T": J["Tv"]},
                {"p": lambda cc: cap_pt(cc, J["above"]), "R": R, "T": J["Ta"], "servo": 2},
                {"p": lambda cc: cap_pt(cc, J["dz"]), "R": R, "T": J["Tc"], "servo": 2}]
    from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease
    from hoigenbench.skills import events as EV
    from hoigenbench.agents.adl.plans import bottle_pour as BP
    BP.SRC, BP.LID = JUG, CAP
    return (
        Step("L_jreach", Reach("L", goal=lgoal, shape=hs, size=2 * float(HANDLE["radius"]), trunk=J["ltrunk"], obj=JUG), lane="L",
             **({"after": l_after} if l_after else {})),
        Step("L_jgrasp", PL.HookGrasp("L", JUG, hs, grip=J["grip"]), lane="L", after="L_jreach"),
        Step("L_jhold", Hold("L", JUG, hs, mass_kg=J.get("hmass", 0.4), lose_s=J.get("lose", 0.15), **J.get("hkw", {})), lane="L_hand", after="L_jgrasp", until=lambda c: S.get("lrel", False)),
        Step("R_creach", TipServo("R", cap_wps, lambda c: S["tript"], tripod.q_open, ko=lambda c: FH.keep_outs(c, "R", table=True), name="cap_reach",
                                  trunk=J.get("rtrunk", False)),
             lane="R", after=r_after, when=lambda c: st(c, "L_jgrasp") == "done"),
        Step("R_cpinch", TripodPinch("R", CAP, tripod, F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0), lane="R", after="R_creach"),
        Step("R_unscrew", TwistStrokes("R", CAP, lambda c: (c.scene.obj(CAP).base, c.scene.obj(CAP).axis), tripod, direction=+1, total_deg=J["tot"],
                                       n_strokes=J["nst"], mate=JUG, done_fn=cap_free, **tw), lane="R", after="R_cpinch"),
        Step("R_lid_off", PinchCarry("R", CAP, goal=BP.lid_clear_live, T=0.6, **BP.LID_GRIP_C06N), lane="R", after="R_unscrew"),
        Step("R_lid_away", PinchCarry("R", CAP, goal=lambda c: BP.lid_away_live(c, side_m=J.get("away", 0.08)), T=0.8, **BP.LID_GRIP_C06N), lane="R", after="R_lid_off", on_fail=Skip()),
        Step("R_lid_place", PinchCarry("R", CAP, goal=lambda c: BP.lid_spot_pose(c, J.get("cspot", (-0.05, 0.06))), T=1.2, lower_to_contact=True, **{**BP.LID_GRIP_C06N, **BP.LID_PLACE_R4}),
             lane="R", after="R_lid_away", on_fail=Skip()),
        Step("R_lid_settle", PinchHold("R", CAP, tripod, grip_mode="depth"), lane="R", after="R_lid_place",
             until=EV.held_for(EV.stationary(CAP, v=0.004, w=0.05), 0.25), timeout_s=1.2, on_fail=Skip()),
        Step("R_lid_release", PinchRelease("R", CAP, tripod, **BP.LID_RELEASE_C06N), lane="R", after="R_lid_settle", on_fail=Skip()),
        Step("R_lid_up", TipServo("R", lambda c: [{"p": cap_pt(c) * 0 + np.asarray(c.scene.obj(CAP).pos, float) + np.array([0.04, -0.04, 0.10]), "R": np.asarray(tri_R(c), float), "T": 0.8}],
                                  lambda c: S["tript"], tripod.q_open, ko=lambda c: FH.keep_outs(c, "R", table=True), name="cap_leave"), lane="R", after="R_lid_release"),
        *((Step("R_jhome", JH.JointHome("R", T=2.5, trunk=False, scene=(BOX, "bowl", JUG)), lane="R", after="R_lid_up"),) if J.get("rhome") else ()),
        *(jug3_pour(ctx) if J.get("pour") else ()),
        *(jug3_recap(ctx, tripod) if J.get("recap") else ()),
    )


def jug3_pour(ctx):
    """The left hook (still on the handle) lifts the jug, carries its mouth over the bowl, tilts it about +y
    (TiltPour about the mouth edge), tilts back, carries it back to its start spot and sets it down (the hook stays)."""
    J, P = SP["jug"], SP["mpour"]
    st = lambda c, n: c.blackboard.get("steps", {}).get(n)
    def mdone(c):
        n, f = milk_count(c)
        if c.t - S.get("t_mm", -1) > 0.5:
            S["t_mm"] = c.t
            c.mark(skill="mpour", event="count", bowl=n, fall=f)
        return n + f >= P["stop"]
    home = lambda c: S["jp0"]
    return (
        Step("L_plift", Lift("L", JUG, dz=P["lift"], T=0.8), lane="L", after="L_jgrasp", when=lambda c: st(c, "R_lid_release") in ("done", "skipped", "failed")),
        Step("L_pcarry", Carry("L", JUG, goal=jug_goal(P["pre"], P["lip"]), T=P["Tc"], trunk=P["trunk"]), lane="L", after="L_plift"),
        Step("L_pour", PL.TiltPour("L", JUG, J_LIP, lambda c: np.array([0.0, 1.0, 0.0]), P["tilt"], mdone, rate_deg_s=P["rate"],
                                   back_rate_deg_s=P["back"], lower_m=P["lower"], raise_m=P["raise"], tilt_max_deg=P["max"],
                                   creep_deg_s=P["creep"], flow_min=P["flow"], hold_max_s=10.0, trunk=P["trunk"]), lane="L", after="L_pcarry"),
        Step("L_pret", Carry("L", JUG, goal=lambda c: Pose(np.asarray(home(c), float) + np.array([0.0, 0.0, 0.03]), S["jR0"]), T=1.6, trunk=P["trunk"]),
             lane="L", after="L_pour"),
        Step("L_pplace", Place("L", JUG, spot_xy=lambda c: np.asarray(home(c), float)[:2]), lane="L", after="L_pret"),
    )


def jug3_recap(ctx, tri_unused):
    """drink_water's / bottle_backpack's re-screw tail mirrored to the right hand: re-pinch the cap lying on the
    table, lift, carry over the neck (seat_approach_pose), ThreadSeat, TwistStrokes(-1) to the seat, release; then the
    left hand opens and both go home."""
    from hoigenbench.skills.pinch import TripodPinch, PinchCarry, PinchRelease
    from hoigenbench.skills.twist import ThreadSeat, TwistStrokes, seat_approach_pose
    J = SP["jug"]
    st = lambda c, n: c.blackboard.get("steps", {}).get(n)
    cap = ctx.scene.obj(CAP)
    h2 = float(J.get("h2", 0.008))
    tri0 = ctx.hands["R"].shape("tripod", radius=cap.radius_at(h2), h=h2, axis_tilt_deg=float(J.get("t2", 15.0)))
    lid_axis = lambda c: (c.scene.obj(CAP).base, c.scene.obj(CAP).axis)
    ik_c = {"restarts": False, "w_center": 1e-4, "center_joints": ["wrist_flex", "wrist_dev", "clav_elev", "clav_prot"]}
    carry = {"grip_mode": "depth", "F_floor_N": 1.0, "grip_kw": {"stiff_hand": 0.5, "stiff_ramp": True}, "arm_rate_deg_s": 150, "ik_kw": ik_c}
    seatc = {"free_yaw": False, "q_nom_key": "twist_window_cap_seat_q", "ik_kw": {"restarts": False, "margin_deg": 4.0, "w_center": 1e-4,
             "center_joints": ["wrist_flex", "wrist_dev", "clav_elev", "clav_prot"]}}
    seat_goal = {"up_m": 0.04, "key": "twist_window_cap_seat", "edge_margin_deg": 6.0, "weights": {"wrist_flex": 1.0, "wrist_dev": 1.0}, "pick": "span", "margin_deg": 10.0}
    seat_kw = {"control": "track", "drop_in": False, "grip_mode": "depth", "F_floor_N": 1.0, "grip_kw": {"stiff_hand": 1.0, "stiff_ramp": True}, "ik_kw": seatc["ik_kw"],
               "arm_rate_deg_s": 150, "q_nom_key": "twist_window_cap_seat_q", "press_gain": 0.004, "tilt_gain": 2.0, "max_tries": 4, "dz_max": 0.0005, "dz_backoff": 3e-05, "push_N": 1.5}
    screw_kw = {"n_strokes": 12, "window_key": "twist_window_cap_seat", "use_live": True, "load_T": 0.15, "approach": 0.012,
                "return_T": 0.3, "regrip_seek_mm_s": 80, "regrip_feel_lost": True, "regrip_open_a": -0.3, "back_guard": True,
                "regrip_seek_through_N": 2.0, "center_tripod": True, "lift_freeze": True, "min_turn_deg": 15.0,
                "edge_margin_deg": 5.0, "edge_margin_end_deg": 3.0, "path_margin_deg": 10.0, "back_home_ki": 2.0,
                "regrip_home_ki": 4.0, "comply": False, "pinch_min_tips": 2, "regrip_window_s": 0.6, "roll": False,
                "max_strokes": 16, "max_failed": 6, "timeout_s": 30, "regrip_branch_ik": True, "regrip_memory": False,
                "path_weights": {"wrist_flex": 1.0, "wrist_dev": 1.0}, "regrip_arrive_mm": 2.0, "seat_tol_deg": 3.0,
                "release_wait_s": 0.12, "release_open_T": 0.2, "release_unload_T": 0.08, **J.get("skw", {})}
    pk = {"F_tip_N": 1.0, "touch_hold": True, "k_force": 0.6, "window_s": 3.0, "dz": -0.002, "a_seek": 0.0}
    def lid_up_goal(c):
        lb = np.asarray(c.scene.obj(CAP).base, float)
        top = float(np.asarray(c.scene.obj(JUG).top, float)[2])
        return Pose(np.array([lb[0], lb[1], max(lb[2] + 0.06, top + 0.03)]), np.eye(3))
    return (
        Step("R_reach_lid2", Reach("R", goal=lambda c: tri0.wrist_for(c.scene.obj(CAP), region=(h2, None)), shape=tri0, size=2 * cap.radius_at(h2), obj=CAP,
                                   other_arm_clear=0.005, stiff_arrive=1.0, upper_margin=0.01, approach_v_max=0.15), lane="R", after="R_lid_up",
             when=lambda c: st(c, "L_pplace") == "done"),
        Step("R_pinch_lid2", TripodPinch("R", CAP, tri0, **pk), lane="R", after="R_reach_lid2"),
        Step("R_lid2_up", PinchCarry("R", CAP, goal=lid_up_goal, T=1.2, **carry), lane="R", after="R_pinch_lid2"),
        Step("R_lid2_carry", PinchCarry("R", CAP, goal=lambda c: seat_approach_pose(c, "R", CAP, JUG, tri0, direction=-1, **seat_goal), **{**carry, **seatc}),
             lane="R", after="R_lid2_up"),
        Step("R_seat", ThreadSeat("R", CAP, JUG, lid_axis, tri0, **seat_kw), lane="R", after="R_lid2_carry"),
        Step("R_screw", TwistStrokes("R", CAP, lid_axis, tri0, direction=-1, mate=JUG, trunk=False, **screw_kw), lane="R", after="R_seat"),
        Step("R_lid2_release", PinchRelease("R", CAP, tri0, soft=True, unpress=True, ik_kw={"restarts": False}, back_off=0.09), lane="R", after="R_screw"),
        Step("R_fhome", JH.JointHome("R", T=2.5, trunk=False, scene=(BOX, "bowl", JUG)), lane="R", after="R_lid2_release"),
        Step("L_fopen", FH.HandTo("L", {k: S["hs"].q_open[k] for k in S["hs"].q_open}, T=0.4), lane="L", after="L_pplace",
             when=lambda c: st(c, "R_lid2_release") == "done" and S.__setitem__("lrel", True) is None),
        Step("L_fhome", JH.JointHome("L", T=2.5, trunk=False, scene=(BOX, "bowl", JUG)), lane="L", after="L_fopen"),
    )


def pour_jug(ctx):
    """The left hook firms up, lifts the jug, carries its mouth over the bowl and tilts it about +y (TiltPour,
    pivot = the mouth edge), tilts back, carries it back to the spot and sets it down."""
    J, P = SP["jug"], SP["mpour"]
    st = lambda c, n: c.blackboard.get("steps", {}).get(n)
    def mdone(c):
        n, f = milk_count(c)
        if c.t - S.get("t_mm", -1) > 0.5:
            S["t_mm"] = c.t
            c.mark(skill="mpour", event="count", bowl=n, fall=f)
        return n + f >= P["stop"]
    return (
        Step("L_pgrip", LazyHandTo("L", lambda c: S["lq_grip"], T=0.4, efforts={f"L_{f}": P["eff"] for f in ("thumb", "index", "middle", "ring", "little")},
                                   hold_until=lambda c: S.get("lrel", False), timeout_s=1e6), lane="L_hand", after="L_jregrip"),
        Step("L_plift", Lift("L", JUG, dz=P["lift"], T=0.8), lane="L", after="L_jplace", when=lambda c: st(c, "L_pgrip") not in (None, "pending")),
        Step("L_pcarry", Carry("L", JUG, goal=jug_goal(P["pre"], P["lip"]), T=P["Tc"], trunk=P["trunk"]), lane="L", after="L_plift"),
        Step("L_pour", PL.TiltPour("L", JUG, J_LIP, lambda c: np.array([0.0, 1.0, 0.0]), P["tilt"], mdone, rate_deg_s=P["rate"],
                                   back_rate_deg_s=P["back"], lower_m=P["lower"], raise_m=P["raise"], tilt_max_deg=P["max"],
                                   creep_deg_s=P["creep"], flow_min=P["flow"], hold_max_s=10.0, trunk=P["trunk"]), lane="L", after="L_pcarry"),
        Step("L_pret", Carry("L", JUG, goal=lambda c: Pose(np.array([J["spot"][0], J["spot"][1], 0.74 + 0.03]), S["jR0"]), T=1.6, trunk=P["trunk"]),
             lane="L", after="L_pour"),
        Step("L_pplace", Place("L", JUG, spot_xy=lambda c: np.asarray(J["spot"], float)), lane="L", after="L_pret"),
    )


class Policy(PlanPolicy):
    def build(self, info, ctx):
        _h = info["constants"]["objects"][JUG]["handle"]                # the handle from the task constants (task v4 moved it out)
        HANDLE.update({"centre": [float(_h["axis_x"]), 0.0, 0.5 * (_h["z"][0] + _h["z"][1])], "length": float(_h["z"][1] - _h["z"][0]), "radius": float(_h["r"])})
        def until(key, thr, tag):
            def f(c):
                if deg(c, key) >= thr and tag not in S:
                    S[tag] = c.t
                    c.mark(skill="lid", event=tag, deg=round(deg(c, key), 1))
                return False
            return f
        def lean(c):                                           # ONE fixed posture from the start trunk (LR.posture is relative to the commanded trunk)
            if "lean" not in S:
                S["lean"] = LR.posture(c, flex=SP["lean"][0], lat=SP["lean"][1], rot=SP["lean"][2])
            return S["lean"]
        wrap = ctx.hands["R"].shape("wrap", radius=SP["wr"], height=0.295, h=SP["wh"], thumb="body")
        st = lambda c, n: c.blackboard.get("steps", {}).get(n)
        A = lambda sp, fv, lv: (lambda c: lid_arc(c, "L", SP[sp], fv, lv))
        tip = lambda nm, wps, key, tag: TipServo("L", wps, lambda c: S["pt"], POINT("L"), ko=lambda c: S["ko"], until=until(key, 400, tag), name=nm, trunk=lean)
        flap_only = SP["stage"] == "flap"
        def box_wps(c):                                        # wrist: out to the right of the box, then straight in along -x onto its end wall
            g = wrap.wrist_for(box_view(c), region=(SP["wh"], SP["waz"]))
            p, R = np.asarray(g.p, float), np.asarray(g.R, float)
            return [{"p": np.asarray(SP["rvia0"], float), "R": R, "T": 1.0}, {"p": np.asarray(SP["rvia"], float), "R": R, "T": 0.8}, {"p": np.asarray(wrap.wrist_for(box_view(c), region=(SP["wh"], SP["waz"]), standoff=0.06).p, float), "R": R, "T": 0.8},
                    {"p": p + np.array([SP["pin"], 0.0, 0.0]), "R": R, "T": 0.7, "servo": 2}]
        pr = SP["pour"]
        def pour_done(c):
            n, f = bowl_count(c)
            if c.t - S.get("t_pm", -1) > 0.5:
                S["t_pm"] = c.t
                c.mark(skill="pour", event="count", bowl=n, fall=f, inbox=int(in_box(c, cereal(c)).sum()))
            return n + f >= pr["stop"]
        wrap2 = ctx.hands["R"].shape("wrap", radius=pr["wr2"], height=0.295, h=SP["wh"], thumb="body")
        q_close = {k: wrap2.q_closed[k] + pr["sq2"] * (wrap2.q_squeezed[k] - wrap2.q_closed[k]) for k in wrap2.q_closed}
        resume = SP["stage"] in ("pour_only", "ret_only", "close_only")
        if resume:                                             # dev resume from a snapshot after L_bag: seed the command
            ctx.cmd.targets[:] = ctx.obs["targets"]
        g = SP["g"]
        qo = {**GR.q_open(g), "R_thumb_cmc_flex": 0.0, "R_thumb_cmc_opp": 0.0}
        qg = GR.q_grip(g, extra=g["sq"], t_extra=g["tsq"])
        def yawR(c):
            R = np.asarray(c.scene.obj(BOX).R, float); a = math.atan2(R[1, 0], R[0, 0])
            return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
        def gpose(c, off=0.0):
            bR = yawR(c)
            P0 = GR.wrist_pose(c, g, qg, bR=bR)
            return np.asarray(P0.p, float) + bR @ np.array([off, 0.0, 0.0]), np.asarray(P0.R, float)
        def back_wps(c):
            k = c.kin; k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d); W = k.wrist("R")
            bR = yawR(c)
            p1, R1 = gpose(c, g["off"])
            return [{"p": np.asarray(W.p, float) + bR @ np.asarray(g["back"]), "R": np.asarray(W.R, float), "T": 0.8},
                    {"p": p1, "R": R1, "T": 1.0, "servo": 3}]
        def in_wps(c):
            p2, R2 = gpose(c, 0.0)
            return [{"p": p2, "R": R2, "T": 0.8, "servo": 2}]
        ko_r = lambda c: FH.keep_outs(c, "R", table=True)
        def lean2(c):                                          # one extra lean for the re-grasp, cached (relative to the commanded trunk)
            if "lean2" not in S:
                S["lean2"] = LR.posture(c, flex=g["lean2"][0], lat=g["lean2"][1], rot=g["lean2"][2])
            return S["lean2"]
        cl = SP["close"]
        def lean_wps(c):                                       # without the L hand propped on the thigh (rest.stiff) the trunk overshot its lean2 during R_back
            k = c.kin; k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d); W = k.wrist("R")   # (hand 58 mm low, box tipped 24 deg, not_lifted): lean with the hand held, then re-grasp
            p = np.asarray(W.p, float) + yawR(c) @ np.asarray(g.get("pldp", [0.0, 0.0, 0.0]), float)
            return [{"p": p, "R": np.asarray(W.R, float), "T": float(g["prelean"])}] + [{"p": p, "R": np.asarray(W.R, float), "T": float(g.get("plsettle", 0.6))}] * (1 if g.get("plsettle", 0.6) else 0)
        def up_wps(c):
            k = c.kin; k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d); W = k.wrist("R")
            return [{"p": np.asarray(W.p, float) + yawR(c) @ np.array([0.05, 0.0, 0.0]), "R": np.asarray(W.R, float), "T": 0.6},
                    {"p": np.asarray(W.p, float) + yawR(c) @ np.array([0.06, -0.02, 0.14]), "R": np.asarray(W.R, float), "T": 0.8}]
        CA = lambda nm: (lambda c: close_arc(c, "R", cl[nm]))
        def clback_knots(c):                                   # L_clhome from the close's end swept the L index through the bowl (11.9 N at 48.3 s,
            k = c.kin                                          # 42 cereal pieces out): first the wrist back / left over the table edge, away from bowl and jug
            k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
            W = k.wrist("L"); WR = np.asarray(W.R, float).copy(); k.sync(c.obs["mj_qpos"])
            hq = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") and any(f in n for f in FINGERS)}
            if SP["lclose"].get("backR") == "start":         # the start (lap) wrist orientation at the back via (the arc-end orientation held there
                WR = np.asarray(w0(c, "L")[1], float)        # supinated the forearm 60-79 deg with the elbow at 131-138, C1)
            sol = FH.solve(c, "L", Pose(np.asarray(SP["lclose"]["back"], float), WR), hq, FH.keep_outs(c, "L", table=True), iters=200)
            c.mark(skill="cl_back", event="plan", err_mm=round(1e3 * float(sol.pos_err_m), 1))
            return [_arm_only(FH.arm_q(sol, "L"), "L")]
        def rest_knots(c):                                     # L back to the lap ON THE PRESENT (leaned) TRUNK: a via behind the table edge, then the start
            k = c.kin                                          # wrist pose (2 cm back, 1 cm up); the hand relaxes to its start shape
            p0, R0 = w0(c, "L"); rs = SP["rest"]
            init = c.info["init_targets"]
            hq0 = {n: float(init[n] if isinstance(init, dict) else init[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") and any(f in n for f in FINGERS)}
            ko = FH.keep_outs(c, "L", table=True)
            first = "rest_first" not in S; S["rest_first"] = True
            tq = LR.posture(c, flex=g["lean2"][0], lat=g["lean2"][1], rot=g["lean2"][2]) if (rs.get("l2") and first) else {}   # L_home's knots on the trunk R_back leans to (lean2), not the present one
            tgt = np.asarray(rs["table"], float) if rs.get("table") else p0 + np.asarray(rs["dp"], float)   # rest.table: the L hand rests flat on the table top (props the lean), not on the thigh
            out = []
            for i, pp in enumerate((np.asarray(rs["via"], float), tgt)):
                kk = FH.keep_outs(c, "L", table=True, finger_table_m=float(rs.get("ftm", 0.0))) if (i == 1 and rs.get("table")) else ko
                sol = FH.solve(c, "L", Pose(pp, R0), hq0, kk, iters=200, seed=({**tq, **out[-1]} if out else (tq or None)))
                c.mark(skill="l_rest", event="plan", knot=i, err_mm=round(1e3 * float(sol.pos_err_m), 1), l2=bool(tq))
                out.append(_arm_only(FH.arm_q(sol, "L"), "L"))
            out[-1] = {**out[-1], **hq0}
            return out
        def rpark_table(c):                                    # rpark.table: the R hand comes to rest on the table top (fingertips on it, relaxed start shape,
            p0, R0 = w0(c, "R"); rp = SP["rpark"]              # start wrist orientation) instead of down to the lap past the table edge (fingers rubbed it)
            init = c.info["init_targets"]
            hq0 = {n: float(init[n] if isinstance(init, dict) else init[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("R_") and any(f in n for f in FINGERS)}
            pts = ([np.asarray(rp["tvia"], float)] if rp.get("tvia") else []) + [np.asarray(rp["table"], float)]
            out = []
            for i, pp in enumerate(pts):
                last = i == len(pts) - 1
                ko = FH.keep_outs(c, "R", table=True, finger_table_m=(float(rp.get("ftm", 0.0)) if last else None))
                sol = FH.solve(c, "R", Pose(pp, R0), hq0, ko, iters=200, seed=(out[-1] if out else None))
                c.mark(skill="r_park", event="table_plan", knot=i, err_mm=round(1e3 * float(sol.pos_err_m), 1))
                out.append(_arm_only(FH.arm_q(sol, "R"), "R"))
            out[-1] = {**out[-1], **hq0}
            return out
        def rpark_via(c):                                      # R park via (world point behind the table edge), wrist orientation kept, IK on the present trunk
            k = c.kin; k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
            WR = np.asarray(k.wrist("R").R, float).copy(); k.sync(c.obs["mj_qpos"])
            init = c.info["init_targets"]
            hq0 = {n: float(init[n] if isinstance(init, dict) else init[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("R_") and any(f in n for f in FINGERS)}
            sol = FH.solve(c, "R", Pose(np.asarray(SP["rpark"]["via"], float), WR), hq0, FH.keep_outs(c, "R", table=True), iters=200)
            c.mark(skill="r_park", event="plan", err_mm=round(1e3 * float(sol.pos_err_m), 1))
            return _arm_only(FH.arm_q(sol, "R"), "R")
        def toff_R(c):                                         # R lap -> R_pre goal (rvia0, grasp R) by a collision-checked armplan path (table edge kept out)
            from _lib import armplan as AP
            w = box_wps(c)[0]
            res = AP.plan_path(c, "R", [Pose(np.asarray(w["p"], float), np.asarray(w["R"], float))], hand_q=dict(wrap.q_open), trunk="fixed", idle=None,
                               T=(float(SP["toff"]["T"]) if SP["toff"].get("T") else None))
            c.mark(skill="toff", event="plan_R", ok=bool(res.ok), err_mm=res.report["goals"][-1].get("err_mm"), T=res.T, clear=res.report.get("min_clearance_mm"))
            return res
        def toff_L(c):                                         # L lap -> L_pre goal (the flap arc's first via) by an armplan path
            from _lib import armplan as AP
            w = lid_arc(c, "L", SP["flap"], SP["via"])[0]
            p = w["p"](c) if callable(w["p"]) else w["p"]
            res = AP.plan_path(c, "L", [Pose(np.asarray(p, float), np.asarray(w["R"], float))], hand_q=dict(POINT("L")), trunk="fixed", idle=None,
                               T=(float(SP["toff"]["Tl"]) if SP["toff"].get("Tl") else None))
            c.mark(skill="toff", event="plan_L", ok=bool(res.ok), err_mm=res.report["goals"][-1].get("err_mm"), T=res.T, clear=res.report.get("min_clearance_mm"))
            return res
        def g1_R(c):                                           # g1: R lap -> 4 cm above the spine grip's standoff (gpose off), armplan, upright trunk
            from _lib import armplan as AP
            p1, R1 = gpose(c, g["off"])
            res = AP.plan_path(c, "R", [Pose(p1 + np.array([0.0, 0.0, float(SP["g1"].get("up", 0.04))]), R1)], hand_q=dict(qo), trunk="fixed", idle=None,
                               T=(float(SP["toff"]["T"]) if SP["toff"].get("T") else None))
            c.mark(skill="g1", event="plan_R", ok=bool(res.ok), err_mm=res.report["goals"][-1].get("err_mm"), T=res.T, clear=res.report.get("min_clearance_mm"))
            return res
        def g1_wps(c):
            p1, R1 = gpose(c, g["off"]); p2, R2 = gpose(c, 0.0)
            return [{"p": p1, "R": R1, "T": float(SP["g1"].get("T1", 0.8))}, {"p": p2, "R": R2, "T": float(SP["g1"].get("T2", 0.8)), "servo": 2}]
        def rpark_ap(c):                                       # rpark.ap: R to the lap (start wrist pose + dp) by an armplan path, objects + table kept out
            from _lib import armplan as AP                     # (F1 / N5: the joint-space park put the R thumb on the table 79-87 N and knocked the box)
            p0, R0 = w0(c, "R"); rp = SP["rpark"]
            init = c.info["init_targets"]
            hq0 = {n: float(init[n] if isinstance(init, dict) else init[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("R_") and any(f in n for f in FINGERS)}
            qn = ({n: float(init[n] if isinstance(init, dict) else init[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("R_") and not any(f in n for f in FINGERS)}
                  if rp.get("qnom", 1) else None)   # the goal IK pulled toward the START arm posture (without it the park ended shoulder -26 / elbow 116, R_creach then went through elbow 142 into the chest 244 N)
            res = AP.plan_path(c, "R", [Pose(p0 + np.asarray(rp.get("dp", [0.0, -0.02, 0.04]), float), R0)], hand_q=hq0, trunk="fixed", idle=None,
                               T=(float(rp["apT"]) if rp.get("apT") else None), q_nom=qn)
            c.mark(skill="r_park", event="ap_plan", ok=bool(res.ok), err_mm=res.report["goals"][-1].get("err_mm"), T=res.T, clear=res.report.get("min_clearance_mm"))
            return res
        def rest_ap(c):                                        # rest.ap: L to the lap rest (start wrist pose + dp) by an armplan path (L Ring4 hit the table edge 78 N at 18.2 s)
            from _lib import armplan as AP
            p0, R0 = w0(c, "L"); rs = SP["rest"]
            init = c.info["init_targets"]
            hq0 = {n: float(init[n] if isinstance(init, dict) else init[c.cmd.index[n]]) for n in c.cmd.index if n.startswith("L_") and any(f in n for f in FINGERS)}
            res = AP.plan_path(c, "L", [Pose(p0 + np.asarray(rs["dp"], float), R0)], hand_q=hq0, trunk="fixed", idle=None, T=(float(rs["apT"]) if rs.get("apT") else None))
            c.mark(skill="l_rest", event="ap_plan", ok=bool(res.ok), err_mm=res.report["goals"][-1].get("err_mm"), T=res.T, clear=res.report.get("min_clearance_mm"))
            return res
        def roff_pose(c):                                      # the R takeoff goal: straight up from the lap, the start wrist orientation kept
            p0, R0 = w0(c, "R")
            if SP["roff"].get("grasp_R"):                      # T1: kept start R + R_pre's turn dipped the fingers under the table top (stuck): turn to the box grasp R while rising
                R0 = np.asarray(wrap.wrist_for(box_view(c), region=(SP["wh"], SP["waz"])).R, float)
            return Pose(p0 + np.asarray(SP["roff"]["dp"], float), R0)
        def loff_pose(c):                                      # the L takeoff goal: straight up / back from the lap, turned to L_pre's first-arc orientation
            p0, _ = w0(c, "L")
            return Pose(p0 + np.asarray(SP["roff"]["ldp"], float), np.asarray(lid_arc(c, "L", SP["flap"], SP["via"])[0]["R"], float))
        close_steps = (
            *((Step("L_unrest", FH.JointPath("L", lambda c: rest_knots(c)[:1], T=1.2, name="l_unrest"), lane="L", after="L_home",
                    when=lambda c: st(c, "R_place" if SP["lclose"].get("rhold") else "R_up") == "done"),) if (SP.get("rest") or {}).get("on") and not SP["rest"].get("hybrid") else ()),   # the close's armplan from the lap jammed under the table (0.45 m short): up behind the edge first
            *(((Step("L_clapp", lcl_app(), lane="L", after=("L_rest2" if (SP.get("rest") or {}).get("hybrid") else "L_unrest" if (SP.get("rest") or {}).get("on") else "L_home"), when=lambda c: st(c, "R_place" if SP["lclose"].get("rhold") else "R_up") == "done"),   # rhold: R keeps the box gripped
                Step("L_cl", TipServo("L", lambda c: S["lclw"][1:], lambda c: S["ptL"], POINT("L"), ko=lambda c: S["koL"], name="c_flapL", trunk=None),
                     lane="L", after="L_clapp")) if SP["lclose"].get("mode") == "plan" else
               (Step("L_cl", TipServo("L", lambda c: lclose_arc(c, SP["lclose"]), lambda c: S["ptL"], POINT("L"), ko=lambda c: S["koL"], name="c_flapL", trunk=(None if SP["lclose"].get("trunk") == "none" else lean)),
                     lane="L", after="L_home", when=lambda c: st(c, "R_place" if SP["lclose"].get("rhold") else "R_up") == "done"),)) +
              ((Step("L_clback", FH.JointPath("L", clback_knots, T=1.0, claims=("L_arm",), name="cl_back"), lane="L", after="L_cl"),) if SP["lclose"].get("back") else ()) +
              ((Step("L_clhome", JH.JointHome("L", T=2.5, trunk=False, scene=(BOX, "bowl", JUG)), lane="L", after=("L_clback" if SP["lclose"].get("back") else "L_cl")),) if not SP.get("jnohome") else ()) if SP["lclose"].get("on") else ()),
            *((Step("R_keep", (_KeepNoHome if SP["lclose"].get("rnohome") else IA.IdleHold)("R", release=IA.after_step("R_rel"), mode="world", T_home=1.0), lane="R", after="R_place"),)   # rhold 2 (the
              if SP["lclose"].get("rhold", 0) >= 2 and SP["lclose"].get("on") else ()),   # L close's trunk lean carried the gripped box up 0.26 m: hold the wrist in the WORLD)
            Step("R_rel", FH.HandTo("R", qo, T=0.4), lane=("R_h2" if SP["lclose"].get("rhold", 0) >= 2 and SP["lclose"].get("on") else "R"), after="R_place",
                 when=lambda c: st(c, "R_place") == "done" and (not (SP["lclose"].get("rhold") and SP["lclose"].get("on")) or st(c, "L_cl") in ("done", "failed", "skipped")) and S.setdefault("rel", c.t) is not None),   # rhold: release after the L close (else the box tipped over under the arc)
            Step("R_up", TipServo("R", up_wps, lambda c: np.zeros(3), qo, ko=ko_r, name="up", trunk=not SP.get("jugon")), lane="R",
                 after=("R_keep" if SP["lclose"].get("rhold", 0) >= 2 and SP["lclose"].get("on") else "R_rel")),
            *((Step("R_cbag", TipServo("R", CA("bag"), lambda c: S["pt"], POINT("R"), ko=lambda c: S["ko"], name="c_bag", trunk=True), lane="R", after="R_up"),
               Step("R_cflapA", TipServo("R", CA("flapA"), lambda c: S["pt"], POINT("R"), ko=lambda c: S["ko"], name="c_flapA", trunk=True), lane="R", after="R_cbag"),
               Step("R_cflapB", TipServo("R", CA("flapB"), lambda c: S["pt"], POINT("R"), ko=lambda c: S["ko"], name="c_flapB", trunk=True), lane="R", after="R_cflapA"))
              if SP.get("arcs") else ()),
            *((Step("R_home", FH.JointHome("R", T=2.5, trunk=True), lane="R", after="R_cflapB" if SP.get("arcs") else "R_up"),) if not SP.get("jugon") else
              (*((Step("L_off2", JT.JointTakeoff("L", T=0.5, abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": 0.35}), lane="L", after=("L_clhome" if SP["lclose"].get("on") else "L_home"), when=lambda c: st(c, "R_place") == "done"),) if not SP.get("jnohome") else ()),
               *(jug3_steps(ctx, l_after="L_off2", r_after=("R_cflapB" if SP.get("arcs") else "R_up")) if SP["jug"].get("mode") == "table" else
                 ((Step("T_up", TrunkTo(joints=("_rot", "_lat", "_flex"), T=float(SP["tail"]["tup"])), lane="T", after="R_up",
                        when=lambda c: st(c, "L_clback" if SP.get("jnohome") else "L_off2") == "done"),
                   *((Step("R_park", _AP.path_step("R", rpark_ap, name="r_park_ap") if SP["rpark"].get("ap") else FH.JointPath("R", rpark_table, T=float(SP["rpark"]["T"]), claims=("R_arm",), name="r_park_table") if SP["rpark"].get("table") else
                           FH.JointHome("R", T=float(SP["rpark"]["T"]), trunk=False, knots=(rpark_via if SP["rpark"].get("via") else None), name="r_park"), lane="R",
                           after=SP["rpark"].get("after", "R_up"), **({"when": lambda c: st(c, "T_up") == "done"} if SP["rpark"].get("after") == "T_up" else {})),) if (SP.get("rpark") or {}).get("on") else ()),   # R to the lap after the box (the R arm otherwise stayed raised at head height, wrist z 1.27 m, 44-57 s)
                   *((Step("R_park2", JH.JointHome("R", T=float(SP["rpark"].get("T2", 1.5)), trunk=False, scene=(BOX, "bowl", JUG)), lane="R", after="R_park"),) if (SP.get("rpark") or {}).get("on") and SP["rpark"].get("home2") else ()),
                   *jug_steps(ctx, l_after="T_up", r_after=(("R_park2" if SP["rpark"].get("home2") else "R_park") if (SP.get("rpark") or {}).get("on") else "R_up"))) if SP["tail"].get("tup") else
                  jug_steps(ctx, l_after="L_off2", r_after="R_up"))))),
        )
        bspot = lambda: np.asarray(pr["bspot"] if pr.get("bspot") else S["p0"][:2], float)   # the box set down nearer (the L close arc reaches its flap)
        pour_steps = (
            *((Step("R_firm", _Mark(), lane="R", after="L_bag"),) if SP.get("g1") else ()),
            *(() if SP.get("g1") else (            Step("R_open", FH.HandTo("R", qo, T=0.4), lane="R", **({} if resume else {"after": "L_bag"})),
            *((Step("R_lean", TipServo("R", lean_wps, lambda c: np.zeros(3), qo, ko=ko_r, name="g_lean", trunk=lean2), lane="R", after="R_open"),) if g.get("prelean") and not g.get("tfree") else ()),   # lean first, hand kept in place
            Step("R_back", TipServo("R", back_wps, lambda c: np.zeros(3), qo, ko=ko_r, name="g_back", trunk=(True if g.get("tfree") else lean2)), lane="R", after=("R_lean" if g.get("prelean") and not g.get("tfree") else "R_open")),
            Step("R_in", TipServo("R", in_wps, lambda c: np.zeros(3), qo, ko=ko_r, name="g_in", trunk=(True if g.get("tfree") else lean2)), lane="R", after="R_back"),
            Step("R_firm", FH.HandTo("R", qg, T=0.6, efforts={f"R_{f}": pr["eff"] for f in ("thumb", "index", "middle", "ring", "little")}), lane="R", after="R_in"))),
            Step("R_hold", FH.HandTo("R", qg, T=0.1, efforts={f"R_{f}": pr["eff"] for f in ("thumb", "index", "middle", "ring", "little")}, hold_until=lambda c: "rel" in S, timeout_s=1e6), lane="R_hand", after="R_firm"),
            Step("R_lift", Lift("R", BOX, dz=pr["lift"], T=0.8), lane="R", after="R_firm"),
            Step("R_carry", Carry("R", BOX, goal=box_goal(pr["pre"], pr["lip"]), T=pr["Tc"], trunk=pr["trunk"]), lane="R", after="R_lift"),
            Step("R_pour", TP("R", BOX, E_LIP, lambda c: np.array([0.0, -1.0, 0.0]), pr["tilt"], pour_done, rate_deg_s=pr["rate"],
                                       back_rate_deg_s=pr["back"], lower_m=pr["lower"], raise_m=pr["raise"], tilt_max_deg=pr["max"],
                                       creep_deg_s=pr["creep"], flow_min=pr["flow"], hold_max_s=12.0, trunk=pr["trunk"], back_upright_deg=pr["bup"]), lane="R", after="R_carry"),
            Step("R_ret", Carry("R", BOX, goal=lambda c: Pose(np.array([*bspot(), float(S["p0"][2]) + 0.04]), S["R0"]), T=1.6, trunk=pr.get("trunk_ret", pr["trunk"])),
                 lane="R", after="R_pour"),
            Step("R_place", Place("R", BOX, spot_xy=lambda c: bspot()), lane="R", after="R_ret"),
            *(close_steps if SP["stage"] in ("close", "pour", "pour_only", "ret_only") else ()),
        )
        S["p0"] = np.asarray(ctx.scene.obj(BOX).pos, float).copy()
        def w0(c, sd):                                         # the start (lap) wrist pose, FK of the init targets on the measured trunk, computed lazily
            if "w0" not in S:                                  # (a build-time kin call perturbed the later IK seeds: two runs diverged at the grasp)
                k = c.kin; init = c.info["init_targets"]
                q = {n: float(init[n] if isinstance(init, dict) else init[c.cmd.index[n]]) for n in c.cmd.index if n[:2] in ("L_", "R_")}
                k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(q); k._fk()
                S["w0"] = {x: (np.asarray(k.wrist(x).p, float).copy(), np.asarray(k.wrist(x).R, float).copy()) for x in ("L", "R")}
                k.sync(c.obs["mj_qpos"])
            return S["w0"][sd]
        S["trunk0"] = LR.trunk_q(ctx)                           # the start trunk (base of the close approach lean)
        S["jp0"] = np.asarray(ctx.scene.obj(JUG).pos, float).copy(); S["jR0"] = np.asarray(ctx.scene.obj(JUG).R, float).copy()
        if SP["stage"] == "jug3":                              # dev: the table-standing jug chain alone from the start
            return Plan(Step("L_off", JT.JointTakeoff("L", T=0.5, abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": 0.35}), lane="L"),
                        Step("R_off", JT.JointTakeoff("R", T=0.5, abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": 0.35}), lane="R"),
                        *jug3_steps(ctx, l_after="L_off", r_after="R_off"))
        if SP["stage"] == "jug":                               # dev: the jug chain alone from the start (R out from under the table first)
            js = jug_steps(ctx, r_after="R_off")
            return Plan(Step("R_off", JT.JointTakeoff("R", T=0.5, abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": 0.35}), lane="R", when=lambda c: (st(c, "L_jpres") == "active") if SP["wrap"].get("on") else st(c, "L_jcarry" if SP["jug"].get("present") else "L_jplace") == "done"),
                        *js)
        if resume:
            S["p0"] = np.array([0.24, 0.30, 0.7405])
            S["R0"] = np.eye(3)
            if SP["stage"] == "ret_only":                      # dev resume from a snapshot at the tilt-back pose
                ps = {st_.name: st_ for st_ in pour_steps}
                return Plan(Step("R_hold", ps["R_hold"].skill, lane="R_hand"), Step("R_ret", ps["R_ret"].skill, lane="R"),
                            *[x for x in pour_steps if x.name not in ("R_open", "R_back", "R_in", "R_firm", "R_hold", "R_lift", "R_carry", "R_pour", "R_ret")])
            if SP["stage"] == "close_only":                    # dev resume after the box is placed and released
                cs = {st_.name: st_ for st_ in close_steps}
                return Plan(Step("R_up", cs["R_up"].skill, lane="R"), *[x for x in close_steps if x.name not in ("R_rel", "R_up")])
            return Plan(Step("L_home", FH.JointHome("L", T=2.5, trunk=False), lane="L"), *pour_steps)
        steps = [
            Step("L_off", (JT.JointTakeoff("L", pose=loff_pose, T=float(SP["roff"]["lT"]), abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": 0.35}) if (SP.get("roff") or {}).get("ldp") else
                           JT.JointTakeoff("L", T=0.5, abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": 0.35})), lane="L"),
            Step("R_off", (JT.JointTakeoff("R", pose=roff_pose, T=float(SP["roff"]["T"]), abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": 0.35}) if (SP.get("roff") or {}).get("pose") else
                           JT.JointTakeoff("R", T=0.5, abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": 0.35})), lane="R"),
            Step("L_pre", (_AP.path_step("L", toff_L, name="pre_ap") if SP["toff"].get("L") else tip("pre", lambda c: lid_arc(c, "L", SP["flap"], SP["via"])[:1], "cereal_box_q", "pre")), lane="L", after="L_off", overlap_s=0.05),
            *((Step("R_pre", _AP.path_step("R", g1_R, name="g1_pre"), lane="R", after="R_off", overlap_s=0.05),
               Step("R_reach", TipServo("R", g1_wps, lambda c: np.zeros(3), qo, ko=ko_r, name="g1_reach", trunk=lean), lane="R", after="R_pre", when=lambda c: st(c, "L_pre") == "done"),
               Step("R_grasp", FH.HandTo("R", qg, T=0.6, efforts={f"R_{f}": pr["eff"] for f in ("thumb", "index", "middle", "ring", "little")}), lane="R", after="R_reach"),
               Step("R_ghold", FH.HandTo("R", qg, T=0.1, efforts={f"R_{f}": pr["eff"] for f in ("thumb", "index", "middle", "ring", "little")}, hold_until=lambda c: st(c, "R_firm") == "done", timeout_s=1e6), lane="R_hand", after="R_grasp"))
              if SP.get("g1") else ()),   # g1: the pour grip (palm on the end wall) from the start: no re-grasp, no lean2, no L prop
            *(() if SP.get("g1") else (Step("R_pre", (_AP.path_step("R", toff_R, name="box_pre_ap") if SP["toff"].get("R") else TipServo("R", lambda c: box_wps(c)[:1], lambda c: np.zeros(3), wrap.q_open, ko=lambda c: FH.keep_outs(c, "R", table=True), name="box_pre")),
                 lane="R", after="R_off", overlap_s=0.05),     # up in front of the table edge BEFORE the lean carries the hand forward (it went under the table, b8)
            Step("R_reach", TipServo("R", lambda c: box_wps(c)[1:], lambda c: np.zeros(3), wrap.q_open, ko=lambda c: FH.keep_outs(c, "R", table=True), name="box_reach", trunk=lean),
                 lane="R", after="R_pre", when=lambda c: st(c, "L_pre") == "done"),
            Step("R_grasp", FH.HandTo("R", {k: wrap.q_closed[k] + SP["sq"] * (wrap.q_squeezed[k] - wrap.q_closed[k]) for k in wrap.q_closed}, T=0.9,
                                      efforts={f"R_{f}": SP["eff"] for f in ("thumb", "index", "middle", "ring", "little")}), lane="R", after="R_reach"))),
            Step("L_flap", tip("flap_open", A("flap", None, SP["via"] if flap_only else None), "cereal_box_q", "flap"), lane="L", after="R_grasp"),
            *(() if flap_only else (Step("L_bag", tip("bag_open", A("bag", None, SP["via"]), "liner_q", "bag"), lane="L", after="L_flap"),)),
            *((Step("L_rest2", FH.JointPath("L", lambda c: rest_knots(c)[-1:], T=1.5, name="l_rest2"), lane="L", after="L_home",
                    when=lambda c: st(c, "R_firm") == "done"),) if (SP.get("rest") or {}).get("hybrid") else ()),   # hybrid = JointHome (the R re-grasp's IK saw that arm), then the lap rest
            Step("L_home", (_AP.path_step("L", rest_ap, name="l_rest_ap") if (SP.get("rest") or {}).get("ap") else FH.JointPath("L", rest_knots, T=float(SP["rest"]["T"]), name="l_rest", **({"stiff": {"L_arm": float(SP["rest"]["stiff"])}, "hold_s": 1e6, "timeout_s": 1e6,
                                         "until": lambda c: st(c, "R_place" if SP["lclose"].get("rhold") else "R_up") == "done"} if SP["rest"].get("stiff") else {})) if (SP.get("rest") or {}).get("on") and not SP["rest"].get("hybrid") else JH.JointHome("L", T=2.5, trunk=False, scene=(BOX, "bowl", JUG)) if SP.get("jh") else FH.JointHome("L", T=2.5, trunk=False)), lane="L", after="L_flap" if flap_only else "L_bag",
                 **({"when": lambda c: st(c, "R_firm") == "done"} if (SP.get("rest") or {}).get("late") else {})),   # the L arm's move changed R_back / R_in's trunk-free IK (box tipped on the re-grasp): rest after the R re-grasp
            *(pour_steps if SP["stage"] in ("pour", "close") else ()),
        ]
        return Plan(*steps)
