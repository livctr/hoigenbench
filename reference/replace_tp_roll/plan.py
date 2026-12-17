"""Reference plan for replace_tp_roll v7 (2026-12-06: tube-stage chair + wall keep-outs, tube set-down (0.33, 0.24),
roll yaw -5, joint-space R home, no L home; 2026-12-06: posture-gated candidates, comfort IK, roll at (0.29, 0.14));
v6 (ADL-006; 2026-12-06): the upright single-post holder.

The right hand lifts the empty core straight up off the post (top pad pinch across the core's outside) and sets it on the
table; it then takes the new roll by its top (thumb pad inside the core hole, finger pads on the outside: a pinch across
the paper's wall), carries it over the post, lowers it until the flange carries it, lets go and returns to rest. The left
hand stays at rest. Every pose comes from scene constants / obs and plan-time IK (PinchPickPlace). No glue.
Dev knobs: env TP6 (JSON).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import pickplace as PP  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home  # noqa: E402

HOLDER, CORE, ROLL = "holder", "holder_tube", "roll"
KN = {"core_depth": 0.03, "core_w": 0.065, "core_om": 0.045, "roll_cshift": -0.012, "roll_vshift": -0.023, "core_vshift": -0.015, "core_heads": [45.0, 30.0, 60.0, 15.0, 75.0], "core_pre": 0.18, "roll_fingers": 1, "open_margin": 0.06, "core_yaws": [0.0, 30.0, -30.0, 60.0], "core_xy": [0.30, 0.26], "core_apex": 0.25, "core_load": 40.0, "T_reach": 2.6, "pre": 0.12,
      "core_mid": 0.05, "core_hover": 0.03,
      "roll_depth": 0.014, "roll_yaws": [0.0, 30.0, -30.0, 60.0, -60.0], "roll_hover": 0.12, "roll_apex": 0.06,
      "roll_mid": 0.6, "grip_load": 5.0, "v_down": 0.03, "T_home": 1.8, "stage": "all", "trunk": True, "seek": {"stop": 0.04, "v": 0.04, "trunk": True}, "roll_seek": {"stop": 0.06, "v": 0.02, "max": 0.06, "trunk": True}, "pad_grip": True, "roll_dyaw": 0.0, "core_dyaw": 0.0, "posture": True, "el_min": 35.0, "stop_mar": 10.0, "up_min": 0.005, "shape": "legacy", "roll_cs": None, "ko": None, "roll_ko": None, "roll_comfort_w": None, "nat_frac": 0.15, "comfort": True, "comfort_w": 1e-3, "comfort_joints": ["forearm_pron", "wrist_flex", "wrist_dev", "elbow_flex", "shoulder_abd", "shoulder_rot", "shoulder_flex"]}
KN.update(json.loads('{"pre": 0.08, "roll_hover": 0.08, "core_pre": 0.1, "core_apex": 0.25, "core_xy": [0.36, 0.035], "T_home": 3.0, "core_yaws": [15], "roll_yaws": [-10], "roll_cs": {}, "roll_ko": {"trunk": {"chair": true, "idle": "hold"}}, "roll_seek": {"stop": 0.03, "v": 0.02, "max": 0.04, "trunk": true}, "roll_comfort_w": 0.003}'))   # pinned
KN.update({"core_wall": None, "roll_wall": None, "home_kw": {}, "homeL_T": 1.5, "homeL_kw": {}, "homeL": True, "home_joint": None})
KN.update(json.loads('{"core_wall": {"margin": 0.03}, "ko": {"trunk": {"chair": true}}, "core_xy": [0.33, 0.24], "roll_yaws": [-5], "homeL": false, "home_joint": {"T": 3.0, "retreat": "up", "retreat_m": 0.04, "retreat_T": 0.6, "trunk_rate": 15.0, "scene": ["roll", "holder_tube"]}}'))   # pinned
KN.update(json.loads(os.environ.get("TP6", "{}")))


def _obj(ctx, n) -> Pose:
    o = ctx.scene.obj(n)
    return Pose(np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy())


def _hdir(yaw_deg):
    a = math.radians(90.0 + yaw_deg)      # yaw 0 = +y (thumb near, finger pads far)
    return np.array([math.cos(a), math.sin(a), 0.0])


def core_grasp(ctx):
    """Pads across the core's outside from above, core_depth under its top rim (above the post's top). The planned
    aperture is core_w (> the 45 mm OD: the pads land clear of the rim, then close onto the core)."""
    P = _obj(ctx, CORE)
    L = 0.100
    ctr = P.p + np.array([0.0, 0.0, L / 2 - KN["core_depth"]])
    out = []
    for y in KN["core_yaws"]:
        u = _hdir(y)
        v = np.cross([0.0, 0.0, 1.0], u)
        out.append({"c": ctr + KN["core_vshift"] * v, "u": u, "a": np.array([0.0, 0.0, -1.0]), "w": KN["core_w"], "fingers": 2})
    return out


def core_goal(ctx):
    P = _obj(ctx, CORE)
    tz = float(ctx.scene.table_z)
    return Pose(np.array([KN["core_xy"][0], KN["core_xy"][1], tz + 0.050 + 0.0005]), PP.rz(KN["core_dyaw"]) @ P.R)


def roll_grasp(ctx):
    """Index pad inside the hole, thumb pad on the outside: across the paper's wall (36.5 mm) at the roll's top."""
    P = _obj(ctx, ROLL)
    L, ri, ro = 0.100, 0.021, 0.0575
    out = []
    for y in KN["roll_yaws"]:
        u = _hdir(y)          # thumb pad on the roll's outside (near side), index pad inside the hole: thumb -> index = u
        v = np.cross([0.0, 0.0, 1.0], u)      # the index pad sits ~23 mm off the shape's pinch line along v
        c = P.p - u * ((ri + ro) / 2 - KN["roll_cshift"]) + KN["roll_vshift"] * v + np.array([0.0, 0.0, L / 2 - KN["roll_depth"]])
        out.append({"c": c, "u": u, "a": np.array([0.0, 0.0, -1.0]), "w": ro - ri, "fingers": KN["roll_fingers"], "flip": False})
    return out


def roll_goal(ctx):
    P = _obj(ctx, ROLL)
    b = np.asarray(ctx.info["constants"]["objects"][HOLDER]["post_base_world"], float)   # the scene's post, not a constant
    return Pose(b + np.array([0.0, 0.0, 0.050 + 0.0005]), PP.rz(KN["roll_dyaw"]) @ P.R)


ADL_DEG = {"wrist_flex": (-60, 54), "wrist_dev": (-17, 40), "forearm_pron": (-50, 70.5), "elbow_flex": (KN["el_min"], 130)}
ARM = ("shoulder_abd", "shoulder_flex", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")


def posture_bad(ctx, side, q):
    """Plan-time posture gate of one solved knot (tools/joint_ranges.py's bar): every arm joint >= stop_mar deg from
    its stop and inside the ADL ranges (elbow >= el_min: no straight arm), the upper arm clear of the trunk. -> list of reasons."""
    from _lib import posescore as PS
    kin, out = ctx.kin, []
    for j in ARM:
        n = f"{side}_{j}"
        if n not in q:
            continue
        lo, hi = np.degrees(kin.m.joint(n).range)
        v = math.degrees(q[n])
        a, b = ADL_DEG.get(j, (-1e9, 1e9))
        if min(v - lo, hi - v) < KN["stop_mar"] or v < a or v > b:
            out.append(f"{j}{v:.0f}")
    kin.set_commanded(q)
    g = PS.gap(kin, PS._geoms(kin, lambda b: b == f"{'Right' if side == 'R' else 'Left'}Arm"),
               PS._geoms(kin, lambda b: b in PS.TRUNK_BODIES))[0]
    if g < KN["up_min"]:
        out.append(f"up{g * 1e3:.0f}")
    return out


class NatShape(PP.PinchShape):
    """The "natural" pinch shape (thumb CMC kept nat_frac of its range off each stop: a thumb at its stop is flagged)."""
    NATURAL_FRAC = KN["nat_frac"]


def _shape(ctx):
    return NatShape.of(ctx, "R", in_range="natural") if KN["shape"] == "natural" else PP.PinchShape.of(ctx, "R")


class PosturePP(PP.PinchPickPlace):
    """PinchPickPlace whose candidate choice counts posture-gate failures (posture_bad) as bad knots: the planner keeps the
    first grasp candidate whose every knot is reached AND natural, instead of the fewest-IK-miss one (a straight arm)."""
    def _chain(self, ctx, poses, hand_qs):
        out, bad, err = super()._chain(ctx, poses, hand_qs)
        if getattr(self, "_planned", False) or not KN["posture"]:
            return out, bad, err
        nb = [posture_bad(ctx, self.side, q) for q in out]
        ctx.kin.sync(ctx.obs["mj_qpos"])
        self._pbad = nb
        return out, bad + sum(1 for x in nb if x), err

    def _ik(self, ctx, pose, hand_q, restart):
        # stage-scoped wall keep-out (halfspace x <= wall x - margin for the named link groups): the forearm
        # pressed the wall slab (120 N) at the tube pick at the post
        wk = KN["core_wall"] if self.obj == CORE else KN["roll_wall"]
        if not wk:
            return super()._ik(ctx, pose, hand_q, restart)
        from hoigenbench.skills.kin import KeepOut
        kin, had = ctx.kin, "default_keep_outs" in ctx.kin.__dict__
        orig = kin.default_keep_outs
        ko = KeepOut("halfspace", (np.array([-1.0, 0.0, 0.0]), -float(wk.get("x", 0.50))), tuple(wk.get("groups", ("forearm",))),
                     float(wk.get("margin", 0.03)), "wall", weight=float(wk.get("w", 3.0)))
        kin.default_keep_outs = lambda *a, **k: orig(*a, **k) + [ko]
        try:
            return super()._ik(ctx, pose, hand_q, restart)
        finally:
            if had:
                kin.default_keep_outs = orig
            else:
                del kin.default_keep_outs

    def start(self, ctx):
        self._planned = False
        cw = KN["roll_comfort_w"] if self.obj == ROLL else None
        if cw is not None and isinstance(ctx.kin.solve_defaults.get("comfort"), dict):
            ctx.kin.solve_defaults["comfort"] = {**ctx.kin.solve_defaults["comfort"], "w": cw}
        super().start(ctx)
        self._planned = True
        if KN["posture"] and getattr(self, "qs", None):
            pb = [posture_bad(ctx, self.side, q) for q in self.qs]
            ctx.kin.sync(ctx.obs["mj_qpos"])
            ctx.mark(skill="posture_gate", obj=self.obj, fails=[",".join(x) for x in pb],
                     elbow=[round(math.degrees(q.get(f"{self.side}_elbow_flex", 0.0))) for q in self.qs])


class Policy(PlanPolicy):
    def build(self, info, ctx):
        st = []
        if KN["comfort"]:
            # natural arm postures (motion-quality joint ranges): elbow flexed >= ~35 deg (Morrey 1981 30-130),
            # wrist / forearm in their ADL zones, the shoulder kept off its stops; the clavicle spared
            ctx.kin.solve_defaults["comfort"] = {"joints": tuple(KN["comfort_joints"]),
                                                 "zone_deg": {"elbow_flex": (40.0, 125.0)}, "w": KN["comfort_w"]}
            ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
            ctx.kin.solve_defaults["joint_cost_relax"] = True
        core = PosturePP("R", CORE, core_grasp, PP.frozen("core_goal", core_goal), flip=True, apex=KN["core_apex"],
                                 mid_frac=KN["core_mid"], hover=KN["core_hover"], grip_load=KN["core_load"],
                                 T_reach=KN["T_reach"], pre=KN["core_pre"], seek=KN["seek"], open_margin=KN["core_om"],
                                 pad_grip=KN["pad_grip"],
                                 v_down=KN["v_down"], trunk=KN["trunk"], shape=_shape, keep_out_kw=KN["ko"])
        st.append(Step("core_pp", core, lane="R"))
        if KN["stage"] != "core":
            roll = PosturePP("R", ROLL, roll_grasp, PP.frozen("roll_goal", roll_goal), flip=False,
                                     apex=KN["roll_apex"], mid_frac=KN["roll_mid"], hover=KN["roll_hover"],
                                     grip_load=KN["grip_load"], T_reach=KN["T_reach"], pre=KN["pre"], seek=KN["roll_seek"], pad_grip=KN["pad_grip"], open_margin=KN["open_margin"], v_down=KN["v_down"], trunk=KN["trunk"], shape=_shape,
                             carry_servo=KN["roll_cs"], keep_out_kw=KN["roll_ko"])
            st.append(Step("roll_pp", roll, lane="R", after="core_pp"))
            if KN["home_joint"] is not None:     # joint-space way home (no per-tick IK flips at the post)
                from _lib import jointhome as JH
                st.append(Step("home_R", JH.JointHome("R", **{"trunk": True, **KN["home_joint"]}), lane="R", after="roll_pp"))
            else:
                st.append(Step("home_R", Home("R", T=KN["T_home"], **{"trunk": True, "trunk_ramp": True, **KN["home_kw"]}), lane="R", after="roll_pp"))
            if KN["homeL"]:
                    st.append(Step("home_L", Home("L", T=KN["homeL_T"], **KN["homeL_kw"]), lane="L", after="home_R"))
        return Plan(*st)


from _lib import finehand as FH  # noqa: E402
FH.dump_log_hook(Policy)
