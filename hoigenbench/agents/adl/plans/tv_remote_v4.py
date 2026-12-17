"""Plan: turn on the TV with the remote (tasks/tv_remote, ADL-096). Right hand; the left hand stays in the lap.

Reach over the remote -> SlabGrasp (thumb on the top face near the power button, fingertips under the far edge: tilt
it up into the hand) -> lift -> turn it to the TV in the cradle grip (thumb on top, fingers under) and hold it there
(Present: closed-loop on the remote's measured pose) -> Press the power button with the thumb until the TV shows it is
on (obs extra, the state a person sees), once -> set the remote back down where it was, the reverse of the pickup
(SlabPlace: free edge first, roll it flat, fingers out) -> open, withdraw, home.

Everything the plan uses comes from info / obs: the remote's pose and geometry (constants: length / width / height /
edge_r / button), the TV's position (constants) and the TV state (obs["extra"]). Plans that react: the reach goal
follows the remote's measured pose (Reach re-evaluates its goal), the grasp is contact-gated, the aim is solved at
the moment of the lift from the hand's actual grip on the remote, and the press stops on the TV's state.
The numbers (TUNE) are the plan's; `--set plan.<key>=<json>` overrides them in dev runs ({} in the official run).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import events as E
from hoigenbench.skills.executor import Plan, Retry, Skip, Step
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.press import Press
from hoigenbench.skills.reach import Home, Reach, keep_outs
from hoigenbench.skills.slab import (SlabForceHold, SlabGrasp, SlabHold, SlabPinch, SlabPlace, SlabRegrip, SlabRelease,
                                     SlabShape, SlabTilt)
from hoigenbench.skills.transport import Carry, Present

ROUND3_TUNE = dict(   # the first defaults (official 1.1 / 100): reproduce with these
    thumb_back=0.022,          # the thumb pad lands this far behind the button centre along the remote (m): clear of
                               # the button while picking up (at 4 mm it pressed the button during the tilt)
    reach_up=0.012,            # the reach stops this far above the contact pose; SlabGrasp seeks down from there
    reach_trunk=True,
    reach_standoff=0.04, reach_lead=0.02,
    reach_arrive_m=0.012,      # the reach ends within this of its goal (the library default 12 mm)
    # SlabShape design targets: the thumb pad 26 mm over the top face at the design pose so the fingertips reach the
    # table beside the far edge first (a thumb landing first left the fingers 12 mm up the far side), the
    # fingertips straight down 4 mm outside the far side (they hook the rounded bottom edge: contacts at 5-11 mm)
    shape_kw={"thumb_z": 0.026, "hook_deg": 0.0, "tip_in": -0.004},
    # SlabGrasp: the thumb lowered by palmar abduction + IP flexion to a 1-2.5 N press near the pivot edge, the finger
    # pads regulated to 1.5-3.5 N on the far edge, then the hand rolled 50 deg about the near bottom edge (grasped
    # at 48 deg tilt with the thumb + 3 fingers; the hold was lost at the lift: open)
    grasp_kw={"thumb_N": [1.0, 2.5], "F_finger": [1.5, 3.5], "roll_deg": 50.0, "tilt_done_deg": 30.0, "thumb_flex_rad": 1.0,
              "thumb_vec": [["thumb_cmc_abd", 0.7], ["thumb_cmc_flex", 0.2], ["thumb_mcp_flex", 0.3], ["thumb_ip_flex", 0.6]]},
    hold_kw={},                # SlabHold arguments
    grasp_skill="grasp",       # "grasp" = SlabGrasp (the default: reaches the tilted grasp on 3 of 4 starts);
                               # "tilt" = SlabTilt (force control around the measured hand: work in
                               # progress, flicked the remote 4-6 cm in dev runs)
    tilt_kw={},                # SlabTilt arguments
    pinch_kw={},               # SlabPinch arguments (grasp_skill "pinch")
    force_hold_kw={},          # SlabForceHold arguments (used after SlabPinch)
    regrip=False,              # SlabRegrip after the tilt (finger pads from the far side face onto the bottom face):
                               # OFF, it pushed the tilted remote back down in every try (ri runs; open problem)
    regrip_kw={},
    lift_dz=0.07, lift_T=0.7, lift_tilt_deg=0.0,    # lift: straight up (optionally rolling it further into the hand)
    aim_fwd=0.36, aim_dx=0.03, aim_up=0.15,          # aim pose: from the right shoulder forward / right (m); over the table
    aim_rolls=(-60, -30, 0, 30, 60, 90, 120),            # candidate rolls about the pointing axis (deg)
    aim_offsets=(0, 8, 15, 20, 24, -8, -15),              # candidate turns of the front off the receiver line (deg)
    aim_fwds=(0.30, 0.36),                                 # candidate distances in front of the shoulder (m)
    aim_ok_mm=6.0, aim_trunk=True,
    aim_pitch_deg=8.0,         # the remote's front a little up toward the TV (added to the true line of sight)
    aim_tol_deg=27.0,          # the press waits until the remote points within this of the TV (cone 30 deg)
    aim_T=None,                # duration of the turn to the aim pose (None: Carry's own timing)
    press_kw={},               # Press arguments
    place_kw={},               # SlabPlace arguments
    release_kw={},
)

# 2026-11-14: the diagonal / lateral pinch pickup (skills.slab SlabPinch: the palm-down pinch across
# the width, the thumb placed on the near TOP edge at 50 deg (thumb_place, so the task's slab grip holds: E2 / E3),
# fingertips on the far side; unload before the lift) replaces the first tilt-up (it lost the remote at every lift).
# Dev run on the official start: E1-E3, 17.6 / 100. Then (38.3): the aim pose beside the
# hip, the press skipped when the thumb cannot reach the button, the set-down / release / home ran (E7-E9).
TUNE = dict(ROUND3_TUNE)
TUNE.update(
    thumb_back=0.045,          # the thumb ~15 mm in front of the centre: the thumb-finger midpoint over the centre
    reach_up=0.015, reach_arrive_m=0.004,
    shape_kw={"mode": "diag", "tip_z": 0.003, "hook_deg": 0.0, "w_hook": 0.3, "w_palm_down": 0.2, "wrist_min_y": 0.0,
              "wrist_min_dz": 0.01, "thumb_angle": 45, "tip_out_diag": 0.008},
    grasp_skill="pinch",
    pinch_kw={"F_finger": 1.0, "thumb_press": 0.06, "thumb_z_frac": 0.3, "thumb_seek_cap": True, "thumb_first": True,
              "unload": True, "thumb_place": True, "thumb_place_press": 0.0015, "thumb_place_angle": 50.0,
              "table_N": [2.0, 5.0]},      # the hand keeps 2-5 N on the table while closing (no
                                           # measurable effect: 4-8 N gave identical contacts)
    force_hold_kw={"F_finger": 1.2},
    lift_T=1.4,
    # the aim pose: beside the right hip, low and close (the offline aim study: with this
    # grip the arm reaches aim poses 25-35 cm right of the shoulder, 18-24 cm forward, 5-11 cm over the table top with
    # 14-16 deg joint margins; in front of the shoulder every pose sits at a joint stop and the turn dropped the remote)
    aim_dx=0.25, aim_fwds=(0.24, 0.30), aim_up=0.08, aim_offsets=(24, 18), aim_rolls=(0, 30, -30), aim_T=2.5,
    # the thumb misses the button by 62-88 mm from this grip: the press fails before the thumb moves (no drop)
    press_kw={"max_ik_mm": 15.0},
)
# The MuJoCo 4.0.1 flip: the slab force hold's finger goal 1.0 -> 1.8 N.
# On 4.0.1 the remote turned in the hand during the aim (tilt 4.9 -> 31 deg; set-down timed out: X2 0/5); at 1.8 N each
# finger holds 2.0x the 90 g remote's weight (inside the per-digit 1.2-3x band; 1.0 N = 1.1x).
# On with the engine flip (patch B: TUNE.update(R5B_TUNE)).
R5B_TUNE = dict(force_hold_kw={"F_finger": 1.8})
TUNE.update(R5B_TUNE)            # FLIP (patch B)
# Body v4 (the sternoclavicular clavicle pivot, 2026-11-21): the same reach lands the thumb pad 7.5 mm
# further forward at the touch (x 32.6 vs 25.1 mm), so thumb_place at 50 deg put it on the crown of the rounded top edge
# (contact z 18-19 of 22 mm, 6 N) and it slid off in the unload (hold lost, 6.0). Placing it lower on the edge
# (30 deg from the side face) keeps the diagonal opposition: dev sweep 25 / 30 / 35 / 40 / 45 / 50 deg -> 40.0 / 49.2 /
# 43.5 / 6.0 / 6.0 / 6.0, the middle of the working band.
R7_V4_TUNE = dict(pinch_kw={**TUNE["pinch_kw"], "thumb_place_angle": 30.0})
TUNE.update(R7_V4_TUNE)


TUNE.update(pinch_upd={}, shape_upd={}, hold_upd={}, place_upd={}, press_upd={})   # dev: partial dict updates


TUNE.update(return_carry=False, return_up=0.03, return_T=None, return_tilt_deg=0.0)   # see build_plan R_return
TUNE.update(place_spot=None, place_keep_yaw=False)   # set-down spot (x, y) (None: where it lay) / heading now
TUNE.update(place_low_edge=False, place_low_kw={})   # SlabPlaceLow (the long edge that is lowest now goes down first)
TUNE.update(press_digit="thumb")


class SlabPlaceLow(SlabPlace):
    """SlabPlace with the least rotation on the way down: the free edge (the one that touches the table first) is the
    long bottom edge that is lowest NOW, and the tilt is the remote's present roll about its long axis (clipped to
    tilt_lo..tilt_hi deg). SlabPlace's own choice (the edge away from the fingers, 30 deg) rolled the remote 60 deg
    from the aim grip (the thumb side up 30 deg, the fingers below) on fixed finger targets, and it slid out of the
    pinch 4 cm over the table (9.53 s). Here the fingers' side is the lower one: their pads sit on the
    far side face 8-10 mm above its bottom edge, so that edge lands first and the remote rolls flat away from them."""

    def __init__(self, *a, tilt_lo: float = 10.0, tilt_hi: float = 35.0, forearm_margin: float | None = None, **kw):
        super().__init__(*a, **kw)
        self.tilt_lo, self.tilt_hi, self.forearm_margin = tilt_lo, tilt_hi, forearm_margin

    def _free_edge(self, ctx):
        o = ctx.scene.obj(self.obj)
        return 1.0 if float(o.R[2, 1]) < 0 else -1.0

    def start(self, ctx) -> None:
        o = ctx.scene.obj(self.obj)
        roll = math.degrees(math.asin(max(-1.0, min(1.0, abs(float(o.R[2, 1]))))))
        self.tilt_deg = float(min(self.tilt_hi, max(self.tilt_lo, roll)))
        super().start(ctx)
        if self.forearm_margin is not None:      # the forearm's table keep-out (SlabPlace: 2 mm)
            import dataclasses
            from hoigenbench.skills.reach import ArmDriver
            drv = ArmDriver.of(ctx, self.side)
            drv.keep_out = [dataclasses.replace(k, margin=float(self.forearm_margin))
                            if getattr(k, "name", "") == "table" and dataclasses.is_dataclass(k) else k
                            for k in (drv.keep_out or [])]
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="low_edge", roll_deg=round(roll, 1),
                 tilt_deg=round(self.tilt_deg, 1))   # "index": IndexPress below (an experiment)


class DigitIK:
    """ThumbIK (skills.press) for a long finger: its actuators (mcp_abd, mcp_flex, curl) putting the fingertip pad body
    at a target in the hand frame (private model; the curl as the free-motion pip / dip split, kin.set_commanded)."""

    def __init__(self, ctx, side: str, digit: str = "index"):
        from hoigenbench.skills.press import SIDE
        self.ctx, self.side = ctx, side
        S, D = SIDE[side], {"index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}[digit]
        self.pad, self.dist = f"{S}Hand{D}4_pad", f"{S}Hand{D}4"
        self.names = [f"{side}_{digit}_mcp_abd", f"{side}_{digit}_mcp_flex", f"{side}_{digit}_curl"]
        ar = dict(zip(ctx.info["actuator_names"], np.asarray(ctx.info["actuator_ranges"], float)))
        jr = dict(zip(ctx.info["joint_names"], np.asarray(ctx.info["joint_ranges"], float)))
        m = math.radians(6.0)
        self.lo = np.array([max(ar[n][0], jr.get(n, ar[n])[0]) + m for n in self.names])
        self.hi = np.array([min(ar[n][1], jr.get(n, ar[n])[1]) - m for n in self.names])

    def fk(self, q_hand: dict, qt):
        kin = self.ctx.kin
        q = dict(q_hand)
        q.update({n: float(v) for n, v in zip(self.names, qt)})
        kin.set_commanded(q)
        w = kin.wrist(self.side)
        p = w.R.T @ (kin.body_pose(self.pad).p - w.p)
        d = w.R.T @ (kin.body_pose(self.dist).p - w.p)
        return p, p - d

    def solve(self, q_hand: dict, target_h, normal_h, q0=None, iters: int = 60, w_dir: float = 0.0015):
        kin = self.ctx.kin
        qs = kin.d.qpos.copy()
        nq = len(self.names)
        qt = np.array([q_hand[n] for n in self.names], float) if q0 is None else np.asarray(q0, float).copy()
        qt = np.clip(qt, self.lo, self.hi)
        q_ref = qt.copy()
        n = -np.asarray(normal_h, float) / max(float(np.linalg.norm(normal_h)), 1e-9)

        def res(q):
            p, off = self.fk(q_hand, q)
            u = off / max(float(np.linalg.norm(off)), 1e-9)
            return np.r_[p - target_h, w_dir * (u - n), 1e-3 * (q - q_ref)]
        try:
            for _ in range(iters):
                r = res(qt)
                J = np.zeros((len(r), nq))
                for k in range(nq):
                    dq = np.zeros(nq)
                    dq[k] = 1e-4
                    J[:, k] = (res(qt + dq) - r) / 1e-4
                step = np.linalg.solve(J.T @ J + 1e-6 * np.eye(nq), -J.T @ r)
                qt = np.clip(qt + np.clip(step, -0.15, 0.15), self.lo, self.hi)
                if float(np.linalg.norm(r[:3])) < 2e-4:
                    break
            err = float(np.linalg.norm(res(qt)[:3]))
        finally:
            kin.d.qpos[:] = qs
            kin._fk()
        return qt, err


class IndexPress(Press):
    """Press (skills.press) with the index fingertip pad instead of the thumb: the thumb stays the anvil of the slab
    pinch and the middle / ring fingers keep holding (their targets and grip efforts fixed, as Press does)."""

    def __init__(self, *a, digit_name: str = "index", grip_digit: float = 0.3, **kw):
        super().__init__(*a, **kw)
        self.digit, self.grip_digit = digit_name, grip_digit

    def start(self, ctx) -> None:
        import hoigenbench.skills.press as P
        orig = P.ThumbIK
        P.ThumbIK = lambda c, s: DigitIK(c, s, self.digit)
        try:
            super().start(ctx)
        finally:
            P.ThumbIK = orig

    def _write(self, ctx, qt) -> None:
        from hoigenbench.skills.reach import write
        q = dict(self.q_hold)
        q.update({n: float(v) for n, v in zip(self.tn, qt)})
        write(ctx, q)
        ctx.cmd.grip[:] = self.g_hold
        ctx.cmd.effort(f"{self.side}_{self.digit}", self.grip_digit)


def tune(info) -> dict:
    dv = {k[5:]: v for k, v in ((info or {}).get("dev_args") or {}).items() if k.startswith("plan.") and k[5:] in TUNE}
    T = {**TUNE, **dv}
    for a, b in (("pinch_upd", "pinch_kw"), ("shape_upd", "shape_kw"), ("hold_upd", "force_hold_kw"),
                 ("place_upd", "place_kw"), ("press_upd", "press_kw")):
        if T[a]:
            T[b] = {**T[b], **T[a]}
    return T


def find_objects(info) -> tuple[str, dict]:
    """(remote object name, TV facts {pos (world), on_key}) from info: the logged object whose constants kind mentions
    'remote' (else the first object), the TV from constants (an object or a top-level entry with kind / name 'tv')."""
    const = info.get("constants") or {}
    objs = const.get("objects") or {}
    names = list(info["object_names"])
    remote = next((n for n in names if "remote" in str((objs.get(n) or {}).get("kind", n)).lower()), names[0])
    tv = {}
    cands = [(k, v) for k, v in objs.items() if "tv" in str(v.get("kind", k)).lower() or k.lower().startswith("tv")]
    cands += [(k, v) for k, v in const.items() if isinstance(v, dict) and ("tv" in k.lower() or v.get("kind") == "tv")]
    for k, v in cands:
        for key in ("receiver", "ir_receiver", "screen"):          # tv.py: {point_world | centre_world}
            sub = v.get(key)
            if isinstance(sub, dict):
                for kk in ("point_world", "centre_world", "center_world"):
                    if kk in sub and np.asarray(sub[kk]).shape == (3,):
                        tv = {"name": k, "pos": np.asarray(sub[kk], float), "key": f"{key}.{kk}"}
                        break
            if tv:
                break
        if tv:
            break
        if tv:
            break
    if not tv:
        tv = {"name": None, "pos": np.array([0.0, 2.5, 1.0]), "key": "default"}
    return remote, tv


def tv_on(ctx) -> bool:
    ex = ctx.obs.get("extra") or {}
    for k in ("tv_on", "tv_state", "tv"):
        if k in ex:
            v = ex[k]
            return bool(v) if not isinstance(v, str) else v.lower() in ("on", "true", "1")
    return False


def step_is(name: str, status: str):
    return lambda c: c.blackboard.get("steps", {}).get(name) == status


def _frame_x(x, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Rotation with +x along x and +z as close to `up` as possible."""
    x = np.asarray(x, float) / max(float(np.linalg.norm(x)), 1e-9)
    z = np.asarray(up, float) - x * float(np.dot(up, x))
    z /= max(float(np.linalg.norm(z)), 1e-9)
    return np.c_[x, np.cross(z, x), z]


def _rx(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def aim_goal(ctx, remote: str, tv: dict, T: dict) -> Pose:
    """The remote's pose for pointing: in front of the right shoulder over the table, its front (+x) within the TV's
    cone. Candidates: the front turned aim_offsets deg (in the horizontal plane) off the line to the receiver
    (pitched aim_pitch_deg up), rolls aim_rolls about the front, distances aim_fwds in front of the shoulder; each solved
    with kin.reachable (trunk allowed) from the hand's MEASURED grip on the remote. Chosen: reachable (residual <=
    aim_ok_mm), then the smallest pointing offset, then the least wrist / forearm deviation from mid-range (no joint
    within 10 deg of a stop). A grip whose fingers cross the remote cannot point it straight at the TV with the right arm
    (the lateral pinch from the start pose: every roll 100-400 mm short at 0 deg offset; 2 mm at 25 deg, aimscan),
    hence the search over the cone. Computed once (cached on the blackboard)."""
    bb = ctx.blackboard
    if "aim_goal" in bb:
        return bb["aim_goal"]
    sh = np.asarray(ctx.obs["link_pos"][ctx.info["link_names"].index("RightArm")], float)
    gT = bb.get(f"grasp_T_{remote}")
    kin = ctx.kin
    J = list(ctx.info["joint_names"])
    rng = np.asarray(ctx.info["joint_ranges"], float)
    ko = keep_outs(ctx, "R", exclude=(remote,))
    best, rows, best_row = None, [], None
    for fwd in T["aim_fwds"]:
        p = np.array([sh[0] + T["aim_dx"], sh[1] + fwd, ctx.scene.table_z + T["aim_up"]])
        d = tv["pos"] - p
        d = d / max(float(np.linalg.norm(d)), 1e-9)
        base = math.atan2(d[1], d[0])
        pitch = math.asin(max(-1.0, min(1.0, d[2]))) + math.radians(T["aim_pitch_deg"])
        for off in T["aim_offsets"]:
            hd = np.array([math.cos(base + math.radians(off)), math.sin(base + math.radians(off)), 0.0])
            x = math.cos(pitch) * hd + np.array([0.0, 0.0, math.sin(pitch)])
            R0 = _frame_x(x)
            for roll in T["aim_rolls"]:
                R = R0 @ _rx(roll)
                if gT is None:
                    best = ((0, 0, 0.0), Pose(p, R))
                    break
                pw, Rw = p + R @ gT[0], R @ gT[1]
                kin.sync(ctx.obs["mj_qpos"])
                kin.set_commanded(ctx.cmd.targets)
                try:
                    sol = kin.reachable("R", Pose(pw, Rw), trunk=bool(T["aim_trunk"]), keep_out=ko, w_center=3e-4,
                                        margin_deg=4.0, iters=100)
                except Exception as e:                      # noqa: BLE001
                    rows.append({"off": off, "roll": roll, "error": repr(e)})
                    continue
                c, marg = 0.0, 99.0
                for k, v in sol.targets.items():
                    if k not in J:
                        continue
                    lo, hi = rng[J.index(k)]
                    if any(k.endswith(j) for j in ("forearm_pron", "wrist_flex", "wrist_dev")):
                        c += ((v - 0.5 * (lo + hi)) / (0.5 * (hi - lo))) ** 2
                    if k.startswith("R_"):
                        m = math.degrees(min(v - lo, hi - v))
                        marg = min(marg, m)
                        c += max(0.0, 10.0 - m) / 10.0
                ok = sol.pos_err_m * 1e3 <= T["aim_ok_mm"]
                rows.append({"fwd": fwd, "off": off, "roll": roll, "err_mm": round(sol.pos_err_m * 1e3, 1),
                             "cost": round(c, 3), "min_margin_deg": round(marg, 1)})
                key = (0 if ok else 1, abs(off) if ok else sol.pos_err_m, c)
                if best is None or key < best[0]:
                    best = (key, Pose(p, R))
                    best_row = rows[-1]
    P = best[1]
    ctx.mark(skill="plan", event="aim", p=[round(float(v), 3) for v in P.p], tv=[round(float(v), 3) for v in tv["pos"]],
             chosen=best_row, best_key=[round(float(k), 3) for k in best[0]],
             rows=sorted([r for r in rows if r.get("err_mm") is not None], key=lambda r: r["err_mm"])[:12])
    bb["aim_goal"] = P
    return P


def pointing_err_deg(ctx, remote: str, tv: dict) -> float:
    o = ctx.scene.obj(remote)
    d = tv["pos"] - o.pos
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(o.R[:, 0] @ d)))))


def build_plan(info: dict, ctx) -> Plan:
    T = tune(info)
    if T != TUNE:
        ctx.mark(event="plan_tune", **{k: v for k, v in T.items() if TUNE.get(k) != v})
    remote, tv = find_objects(info)
    sc = ctx.scene
    o = sc.obj(remote)
    ctx.mark(event="plan_objects", remote=remote, tv=tv.get("name"), tv_pos=[round(float(v), 3) for v in tv["pos"]],
             tv_key=tv.get("key"))
    btn0 = (o.extra.get("button") or {})
    bpos = btn0.get("pos", btn0.get("centre"))
    shape = SlabShape(ctx, "R", remote, thumb_x=(float(bpos[0]) - T["thumb_back"]) if bpos is not None else None,
                      **T["shape_kw"])
    btn = dict(o.extra.get("button") or {})
    if btn.get("pos") is None and btn.get("centre") is not None:
        btn["pos"] = btn["centre"]
    shape.shoulder = np.asarray(ctx.obs["link_pos"][info["link_names"].index("RightArm")], float)
    start_xy = np.asarray(o.pos[:2], float).copy()
    start_yaw = math.degrees(math.atan2(o.R[1, 0], o.R[0, 0]))
    button_local = np.asarray(btn.get("pos", (0.25 * shape.dims["L"], 0.0, shape.dims["H"])), float)

    def lift_goal(c):
        bb = c.blackboard
        if "lift_goal" not in bb:
            p, R = np.asarray(c.scene.obj(remote).pos, float), c.scene.obj(remote).R
            # roll a further lift_tilt_deg about the remote's long axis in the sense it already tilted (into the hand)
            x = R[:, 0]
            sgn = 1.0 if float(np.cross(x, [0, 0, 1.0]) @ R[:, 2]) < 0 else -1.0
            from hoigenbench.skills.reach import ex
            Rg = ex(x * sgn * math.radians(T["lift_tilt_deg"])) @ R
            bb["lift_goal"] = Pose(p + np.array([0.0, 0.0, T["lift_dz"]]), Rg)
        return bb["lift_goal"]

    def return_goal(c):
        bb = c.blackboard
        if "return_goal" not in bb:
            a = math.radians(start_yaw)
            x = np.array([math.cos(a), math.sin(a), 0.0])
            R = np.c_[x, np.cross([0, 0, 1.0], x), [0, 0, 1.0]] @ _rx(T["return_tilt_deg"])
            z = float(c.scene.support_z(start_xy)) + T["return_up"]
            bb["return_goal"] = Pose(np.array([start_xy[0], start_xy[1], z]), R)
        return bb["return_goal"]

    aim_ready = E.held_for(E.all_of(lambda c: bool(c.blackboard.get(f"presented_{remote}")),
                                    lambda c: pointing_err_deg(c, remote, tv) <= T["aim_tol_deg"],
                                    E.stationary(remote, v=0.03, w=0.3)), 0.3)

    return Plan(
        Step("R_reach", Reach("R", goal=lambda c: shape.wrist_for(c.scene.obj(remote), up=T["reach_up"]), shape=shape,
                              size=shape.dims["W"], trunk=bool(T["reach_trunk"]), obj=remote,
                              standoff=T["reach_standoff"], lead=T["reach_lead"], arrive_m=T["reach_arrive_m"]), lane="R",
             on_fail=Retry("R_reach", max=1)),
        Step("R_grasp", (SlabTilt("R", remote, shape, **T["tilt_kw"]) if T["grasp_skill"] == "tilt"
                         else SlabPinch("R", remote, shape, **T["pinch_kw"]) if T["grasp_skill"] == "pinch"
                         else SlabGrasp("R", remote, shape, **T["grasp_kw"])), lane="R", after="R_reach", overlap_s=0.1,
             on_fail=Retry("R_reach", max=1)),
        *((Step("R_regrip", SlabRegrip("R", remote, shape, **T["regrip_kw"]), lane="R", after="R_grasp"),) if T["regrip"] else ()),
        Step("R_hold", (SlabForceHold("R", remote, shape, **T["force_hold_kw"]) if T["grasp_skill"] == "pinch"
                        else SlabHold("R", remote, shape, **T["hold_kw"])), lane="R_hand",
             after="R_regrip" if T["regrip"] else "R_grasp", until=aim_ready),
        Step("R_lift", Carry("R", remote, goal=lift_goal, T=T["lift_T"], hold_T=0.0, tol_m=0.03, tol_deg=15.0),
             lane="R", after="R_regrip" if T["regrip"] else "R_grasp"),
        Step("R_point", Present("R", remote, goal=lambda c: aim_goal(c, remote, tv, T), T=T["aim_T"], tol_m=0.02, tol_deg=8.0,
                                trunk=bool(T["aim_trunk"])),
             lane="R", after="R_lift", overlap_s=0.25, until=lambda c: c.blackboard.get("steps", {}).get("R_press") in ("done", "failed", "skipped")),
        Step("R_press", (IndexPress if T["press_digit"] == "index" else Press)("R", remote, button_local, done=tv_on,
                                                                                **T["press_kw"]), lane="R_hand", after="R_hold",
             when=aim_ready, on_fail=Skip()),
        # R_return (return_carry): the remote carried back over its start spot (flat at its start yaw, or
        # tilted return_tilt_deg about the long axis, return_up over the table) while a second SlabForceHold keeps the
        # finger forces regulated; then SlabPlace only lowers it. Without it SlabPlace's 1.8 s transport ran on fixed
        # finger targets and the remote slid out of the pinch 4 cm over the table, 14 cm from the spot (9.53 s)
        *((Step("R_hold2", SlabForceHold("R", remote, shape, **T["force_hold_kw"]), lane="R_hand", after="R_press",
                until=step_is("R_return", "done")),
           Step("R_return", Carry("R", remote, goal=lambda c: return_goal(c), T=T["return_T"], hold_T=0.0, tol_m=0.02,
                                  tol_deg=10.0), lane="R", after="R_point", on_fail=Skip()))
          if T["return_carry"] else ()),
        Step("R_place", (SlabPlaceLow if T["place_low_edge"] else SlabPlace)("R", remote, shape, spot_xy=start_xy if T["place_spot"] is None else T["place_spot"],
                                  yaw_deg=None if T["place_keep_yaw"] else start_yaw, **T["place_kw"],
                                  **(T["place_low_kw"] if T["place_low_edge"] else {})), lane="R",
             after="R_return" if T["return_carry"] else "R_point", on_fail=Skip()),
        Step("R_release", SlabRelease("R", remote, shape, **T["release_kw"]), lane="R", after="R_place"),
        Step("R_home", Home("R", trunk=True), lane="R", after="R_release", overlap_s=0.2),
    )


def press_rig_plan(ctx, params: dict, builder=None) -> Plan:
    """RIG plan for the PRESS skill alone (harness spec tv_press): the remote lies on the table already pointing at the
    TV (the spec's scene override), the right hand reaches over it with the thumb pad `hover_z` m over the power
    button (the slab shape's design pose with the thumb over the button centre; the fingertips rest beside the far
    side), presses once with Press (until the TV shows it is on), releases, and goes home. It validates the press
    (force to actuation, one closure, the TV state as the stop) without the pickup; labelled a rig in every result."""
    info = ctx.info
    remote, tv = find_objects(info)
    o = ctx.scene.obj(remote)
    btn = dict(o.extra.get("button") or {})
    bpos = np.asarray(btn.get("pos", btn.get("centre")), float)
    shape = SlabShape(ctx, "R", remote, thumb_x=float(bpos[0]) + float(params.get("thumb_dx", 0.0)),
                      thumb_inset=shape_dims_half_width(o) + float(params.get("thumb_dy", 0.0)),
                      thumb_z=float(params.get("hover_z", 0.020)))
    shape.shoulder = np.asarray(ctx.obs["link_pos"][info["link_names"].index("RightArm")], float)
    press_kw = {k: params[k] for k in ("press_mm_s", "F_max", "hold_s", "hover", "pad_off") if k in params}
    done = tv_on
    if params.get("done") == "click":           # the rig with the remote not aimed: stop on the felt click instead
        done = lambda c: bool((c.obs.get("extra") or {}).get(f"{remote}_button_closed", 0))
    return Plan(
        Step("R_reach", Reach("R", goal=lambda c: shape.wrist_for(c.scene.obj(remote), up=float(params.get("reach_up", 0.0))),
                              shape=shape, size=shape.dims["W"], trunk=True, obj=remote, standoff=0.04, lead=0.02),
             lane="R"),
        Step("R_press", Press("R", remote, bpos, done=done, **press_kw), lane="R_hand", after="R_reach"),
        Step("R_home", Home("R", trunk=True), lane="R", after="R_press", overlap_s=0.0),
    )


def shape_dims_half_width(o) -> float:
    from hoigenbench.skills.slab import slab_dims
    return 0.5 * slab_dims(o)["W"]


def slab_rig_plan(ctx, params: dict, builder=None) -> Plan:
    """RIG plan for the slab grasp alone (a harness spec): the plan's reach and grasp with the
    plan's defaults (TUNE), nothing after it, so the harness reports the grasp skill's own outcome (DONE = tilted >= its
    tilt_done_deg with the thumb and >= 2 long fingers on the remote) over tuned and held-out placements."""
    info = ctx.info
    T = dict(TUNE)
    remote, tv = find_objects(info)
    o = ctx.scene.obj(remote)
    btn0 = (o.extra.get("button") or {})
    bpos = btn0.get("pos", btn0.get("centre"))
    shape = SlabShape(ctx, "R", remote, thumb_x=(float(bpos[0]) - T["thumb_back"]) if bpos is not None else None,
                      **T["shape_kw"])
    shape.shoulder = np.asarray(ctx.obs["link_pos"][info["link_names"].index("RightArm")], float)
    return Plan(
        Step("R_reach", Reach("R", goal=lambda c: shape.wrist_for(c.scene.obj(remote), up=T["reach_up"]), shape=shape,
                              size=shape.dims["W"], trunk=bool(T["reach_trunk"]), obj=remote,
                              standoff=T["reach_standoff"], lead=T["reach_lead"]), lane="R"),
        Step("R_grasp", SlabGrasp("R", remote, shape, **T["grasp_kw"]), lane="R", after="R_reach", overlap_s=0.1),
        Step("R_hold", SlabHold("R", remote, shape, **T["hold_kw"]), lane="R_hand", after="R_grasp", timeout_s=1.0,
             on_fail=Skip()),
    )
