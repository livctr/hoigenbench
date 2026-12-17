"""Reference plan for sweep_crumbs (ADL-062, seated) (2026-11-21). DEV v1: grasps + lift."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import pour as PL  # noqa: E402
from _lib import wipe  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import claw  # noqa: E402
from _lib import handle_claw  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.grasp import Hold, Release  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.context import Skill, SkillContext, Status  # noqa: E402
from hoigenbench.skills.reach import Home, Reach, hand_forces, finger_of_link, write  # noqa: E402
from hoigenbench.skills.transport import HoldOnSupport, Lift  # noqa: E402

BRUSH, PAN = "brush", "pan"
B_SIDE, P_SIDE = "R", "L"
import os  # noqa: E402

# (2026-11-24): this chain is the DEFAULT; every knob stays an environment override and
# SC_PRESET=legacy gives the earlier default plan (49.34). Chain: pan claw first, the held pan moved
# to SC_PTURN, two strokes along the brush face's normal (SC_SWN), brush put down, pan carried with IK continuity
# (SC_PCONT), tipped low over the bin's middle (SC_BIN), put back, gated ramped homes, 1 s still.
PRESET = {"SC_DEV": "1", "SC_PCLAW": "1", "SC_PFIRST": "1", "SC_BUP": "0.008", "SC_PSEQ": "1", "SC_HE": "3", "SC_SLO": "4",
          "SC_SHI": "9", "SC_SWIN": "0.01", "SC_LIP": "2", "SC_PITCH": "1.0", "SC_PT": "7", "SC_SWS": "0.018,-0.012",
          "SC_SWN": "1", "SC_PTURN": "0.05,0.14,105", "SC_SWYAW": "-55,-50", "SC_SWNRUN": "0.28,0.30", "SC_TOT": "2.0",
          "SC_PCONT": "0.003,10", "SC_BIN": "-0.53,-0.33,0.62,180", "SC_ENDW": "1.0", "SC_QROW": "1",
          "SC_SWDH": "0.0", "SC_SWSK": "0.008,0.015",     # 20 of 20 into the pan (rows end AT the lip, starts skewed)
          "SC_PTIP": "70",       # the pan tipped 70 deg over the bin (was 60)
          "SC_PHOME": '{"trunk_ramp": True, "nom_blend": True, "v_max": 0.5, "a_max": 3.0, "T": 3.0}',
          "SC_BHOME": '{"nom_blend": True, "v_max": 0.55, "a_max": 2.5}'}   # was 0.7 / 4.0 (the trunk's reaction
                                    # shook the held pan on the table: 2 crumbs at its lip fell out before the carry)
if os.environ.get("SC_PRESET", "s9t") != "legacy":
    for _k, _v in PRESET.items():
        os.environ.setdefault(_k, _v)
DEV = bool(os.environ.get("SC_DEV"))
B_H, P_H = float(os.environ.get("SC_BH", 0.085)) if os.environ.get("SC_DEV") else 0.085, 0.06        # m along each handle from its tool end: the grip point
B_PSI, P_PSI = 0.0, 90.0     # deg: the fingers' heading (from world +x) on each handle
B_TILT, P_TILT = 0.0, 0.0
MASS = 0.12
# power-grasp thumb (deg: CMC flex / abd / opp, MCP, IP): palmarly abducted and opposed, the pad along the bar's top
# toward the tool (plan-time search: pad 1.6 mm off a 22 mm bar, 119 deg from the
# fingers' side, the proximal phalanx 5.9 mm clear of the palm; MCP / IP inside the hand v3 power window -9..35 / -5..45).
# The earlier THUMB_TOP / THUMB_OPEN (abd -20..-23) put the thumb's proximal phalanx 15-17 mm into the palm: a 35-65 N self-contact
THUMB_C = (10.0, 30.0, 60.0, 30.0, 40.0)
THUMB_SQ = (10.0, 30.0, 60.0, 35.0, 45.0)
THUMB_O = (10.0, 30.0, 60.0, 15.0, 15.0)   # open: the closed thumb with MCP / IP extended (pad above the bar, along it)


def bar(ctx, o, h):
    c = ctx.info["constants"]["objects"][o]["handle"]
    p, R = PL.obj_frame(ctx, o)
    a, b = p + R @ np.asarray(c["from"], float), p + R @ np.asarray(c["to"], float)
    ax = (b - a) / np.linalg.norm(b - a)
    return a + h * ax, ax, float(c["radius"])


def bar_in_hand(hs, r):
    """The bar's centre point and axis in the wrist frame where the shape's medium wrap plans it (grasping.approach)."""
    v = SimpleNamespace(axis=np.array([0.0, 1.0, 0.0]), base=np.zeros(3), name="bar", height=0.13, radius=r)
    P = hs.wrist_for(v, region=(0.065, 90.0))
    return P.R.T @ (np.array([0.0, 0.065, 0.0]) - P.p), P.R.T @ v.axis


def bar_pose(fr, cl, c, psi_deg, tilt_deg):
    """Wrist pose with the bar's planned in-hand point cl on the bar point c, the palm normal down (tilted tilt_deg
    toward the fingers), the fingers heading psi (deg from world +x): an oblique grip when psi is not across the bar."""
    f_w = np.array([math.cos(math.radians(psi_deg)), math.sin(math.radians(psi_deg)), 0.0])
    n_w = math.cos(math.radians(tilt_deg)) * np.array([0.0, 0.0, -1.0]) + math.sin(math.radians(tilt_deg)) * f_w
    n_w /= np.linalg.norm(n_w)
    f_w = f_w - n_w * float(f_w @ n_w)
    f_w /= np.linalg.norm(f_w)
    A = np.stack([fr["f"], fr["n"], np.cross(fr["f"], fr["n"])], 1)
    B = np.stack([f_w, n_w, np.cross(f_w, n_w)], 1)
    R = B @ A.T
    return Pose(c - R @ cl, R)


LEAN_DEG = {"Spine1_flex": 7.0, "Spine2_flex": 3.0}   # deg: forward lean for both reaches (plan-time IK: the pan
                            # handle needs ~8 deg of spine flexion with the arm, the brush handle ~6)
B_FINGERS = 2               # index + middle oppose the thumb on the 24 mm handle (ring / little tucked)
B_OPEN = 0.03               # m: the pads this much wider than the handle on the way in
B_SQUEEZE = 0.012           # m: the aperture command closes this far past the handle's width (finger servo -> grip force)
B_GRIP_N = 6.0              # N: summed pad force at which the closure stops (~5x the brush's weight)
B_HOVER = 0.10              # m: the reach ends this far above the pinch pose (the tips clear the brush despite the
                            # transport's 4-5 cm dip); then a slow straight descent (B_DOWN_T)
B_DOWN_T = 1.0
B_PRE = 0.10                # m: the straight-down final approach of the pinch
B_VIA_UP = 0.22             # m: the brush reach's via height over the table's front edge (wrist)
B_TILT_P = 25.0             # deg: the pinch's approach leaned about the pinch axis (wrist toward the body)


CLAW_KW = {}
B_THUMB_UP = float(os.environ.get("SC_TU", 0.004))   # 0.010 = the thumb lands first on the handle's top-left, presses it down (4.5 N) and away; no grasp (0.11)
B_SEAT = os.environ.get("SC_SEAT", "1") == "1"   # m: the open thumb pad this far above its grasp contact
SEAT_ELEV = float(os.environ.get("SC_ELEV", 50.0))     # deg: the seated thumb pad's elevation over the handle's horizontal
SEAT_STEP = float(os.environ.get("SC_DSTEP", 0.0015))  # m: the seat's depth servo step
SEAT_LO, SEAT_HI = float(os.environ.get("SC_SLO", 1.5)), float(os.environ.get("SC_SHI", 5.0))   # N: the seat thumb's force band
B_THUMB_CAP = float(os.environ.get("SC_TCAP", 0.0))   # m of closure: the hold may close the thumb at most this far past
                            # the closure where the grasp was marked closed (0 = no cap; the floor ran the thumb
                            # to its end stop, the pad 7 mm under the handle axis)
B_CLAW = {"rv": 0.09, "dz": float(os.environ.get("SC_DZ", -0.004)), "palm_gap": 0.004, "psi_lim": (35.0, 45.0)}   # (plan-time probe): the handle taken from
                            # above as a claw: thumb down its left side, four fingers down its right, the pads 3-7 mm BELOW
                            # the axis (closing lifts the handle into the palm; nothing presses the tippy handle down),
                            # the palm 4 mm over its top; psi 35-45 = the hand's heading on the handle the arm reaches
                            # (IK 0.2 mm, no trunk; psi free 25 deg: 24 mm short)


def claw_shape(ctx, side=None):
    side = side or B_SIDE
    c = ctx.info["constants"]
    r = float(c["objects"][BRUSH]["handle"]["radius"])
    hc = float(bar(ctx, BRUSH, B_H)[0][2] - c["table"]["z_top"])
    kw = dict(CLAW_KW)
    if DEV and os.environ.get("SC_OT"):      # the open thumb wide of the handle (pour.THUMB_SPREAD), its pad 3 cm out
        kw.update(open_thumb=(-3.0, 31.0, 70.0, 10.0, 30.0), thumb_out=0.03)
    if DEV and os.environ.get("SC_OC"):      # the open digits kept clear on the descent
        kw.update(open_clear=0.006, sweep_lo=-0.02)
    if os.environ.get("SC_DZT"):
        kw.update(dz_thumb=float(os.environ["SC_DZT"]))
    kw.setdefault("thumb_up", B_THUMB_UP)
    return claw.ClawShape.of(ctx, side, (r, B_CLAW["rv"], r), dz=B_CLAW["dz"], palm_gap=B_CLAW["palm_gap"], h_c=round(hc, 3),
                             psi_lim=B_CLAW["psi_lim"], **kw)


# the PAN handle taken as the brush's is, a claw from above (the hook from above could not carry the pan: nine
# runs): thumb down the handle's near side, four fingers down its far side, pads below the axis, the palm on its top.
# The pan's weight acts 5-7 cm toward the thumb side of the grip: the index / thumb carry it from below the axis and the
# palm's ulnar half holds the handle's top (the couple), as a person holds a pan by its handle from above.
P_CLAW_ON = os.environ.get("SC_PCLAW", "0") == "1"   # opt-in: the default plan stays the hook, the best full episode
P_HC = float(os.environ.get("SC_PH", 0.08))       # m from the pan's back wall: the claw's centre on the handle
P_CLAW = {"rv": 0.09, "dz": float(os.environ.get("SC_PDZ", -0.004)), "palm_gap": float(os.environ.get("SC_PPG", 0.003)),
          "psi_lim": tuple(float(x) for x in os.environ.get("SC_PPSI", "15,35").split(","))}
P_EACH_N, P_THUMB_N = float(os.environ.get("SC_PE", 4.0)), float(os.environ.get("SC_PT", 4.0))   # N: the pan hold's floors
P_GRIP_N = float(os.environ.get("SC_PG", 8.0))
P_HOVER = 0.09
B_UP = float(os.environ.get("SC_BUP", 0.0))   # m: the brush claw's wrist goal raised (under the 17 deg lean the arm reaches the goal
                            # exactly and the palm lands on the handle, 12 N, thumb free; at the 34 deg lean it ended 5 mm high and grasped)
P_APP = [float(x) for x in os.environ.get("SC_PAPP", "0.02,0").split(",")]   # m: the pan claw's side approach, see p_pre
P_KW = eval(os.environ.get("SC_PKW", "{'thumb_lim': {'cmc_flex': (20, None)}}"))   # the open thumb's pad this far out from the handle on the descent


def pan_claw_shape(ctx, side=None):
    return handle_claw.shape(ctx, P_SIDE, PAN, P_HC, dz=P_CLAW["dz"], palm_gap=P_CLAW["palm_gap"], rv=P_CLAW["rv"],
                             psi_lim=P_CLAW["psi_lim"], palm_max=float(os.environ.get("SC_PPM", 0.008)), thumb_up=B_THUMB_UP, **P_KW)


def pan_claw_spec(ctx):
    return handle_claw.spec(ctx, PAN, P_HC)


def claw_spec(ctx):
    c, ax, r = bar(ctx, BRUSH, B_H)
    u = np.cross(ax, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    return {"c": c, "u": u if u[0] > 0 else -u, "a": np.array([0.0, 0.0, -1.0]), "w": 2.0 * r}


def pinch_spec(ctx, o, h, tilt):
    """Pinch across the handle at h: thumb on its left (-x) side, index / middle on its right, pads at the axis height;
    approach from above, leaned `tilt` deg about the pinch axis (the wrist toward the person)."""
    c, ax, r = bar(ctx, o, h)
    u = np.cross(ax, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    if u[0] < 0:
        u = -u
    a = np.array([0.0, 0.0, -1.0])
    a = PL.rot_about(u, math.radians(tilt)) @ a
    if a[1] < 0:
        a = PL.rot_about(u, -math.radians(tilt)) @ np.array([0.0, 0.0, -1.0])
    return {"c": c, "u": u, "a": a, "w": 2.0 * r}


def thumb_seat(shape, ctx, side, h_now, depth, elev_deg=50.0):
    """Thumb joints (5) that put the thumb pad on the held handle's upper thumb-side quadrant (elev_deg above the
    handle's horizontal, `depth` m inside its surface = the press), from the MEASURED handle pose in the wrist frame
    (the closing-path thumb lost the handle once it settled onto the fingers; a person's thumb lies over it)."""
    from scipy.optimize import minimize
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    W = k.wrist(side)
    c, ax, r = bar(ctx, BRUSH, B_H)
    cw, aw, zw = W.R.T @ (c - W.p), W.R.T @ ax, W.R.T @ np.array([0.0, 0.0, 1.0])
    pad = shape._fk(h_now)[0][0]
    a0 = cw + aw * float((pad - cw) @ aw)
    up = zw - aw * float(zw @ aw)
    up /= np.linalg.norm(up)
    lat = np.cross(aw, up)
    if float(lat @ (pad - a0)) < 0:
        lat = -lat
    e = math.radians(elev_deg)
    tgt = a0 + (math.cos(e) * lat + math.sin(e) * up) * (r - depth)

    def cost(xt):
        h = h_now.copy()
        h[:5] = xt
        return 3e3 * float(np.sum((shape._fk(h)[0][0] - tgt) ** 2)) + 0.02 * float(np.sum((xt - h_now[:5]) ** 2))
    rt = minimize(cost, h_now[:5].copy(), bounds=list(zip(shape.hlo[:5], shape.hhi[:5])), method="L-BFGS-B", options={"maxiter": 40})
    h = h_now.copy()
    h[:5] = rt.x
    miss = float(np.linalg.norm(shape._fk(h)[0][0] - tgt))
    k.sync(ctx.obs["mj_qpos"])
    return rt.x, miss


def claw_q(shape, ap_t, ap_f, thumb=None):
    """Claw posture with the thumb at closure ap_t and the fingers at ap_f (the shape's closure coordinate, m; one value
    or one per long finger: each finger's MCP flexion + curl come from its own point of the closing path)."""
    aps = [float(ap_f)] * 4 if np.isscalar(ap_f) else [float(a) for a in ap_f]
    h = shape.h(aps[0]).copy()
    for i in range(1, 4):
        hi = shape.h(aps[i])
        h[5 + i], h[9 + i] = hi[5 + i], hi[9 + i]
    h[:5] = shape.h(ap_t)[:5] if thumb is None else thumb
    return shape.qdict(h)


LONG = ("index", "middle", "ring", "little")
F_EACH_N = float(os.environ.get("SC_FE", 1.5))   # N: each long finger closes on its own stop (with one common finger
                            # closure the index met the handle first, 6.5 N, and froze the middle at 0.4 N: E1 needs two
                            # fingers at >= 0.5 N)


class PinchClose(Skill):
    """Close the pinch (aperture command from open to w - squeeze) until the pads carry grip_N; DONE when the thumb
    and the long fingers press the object (>= 0.5 N each) for 0.2 s. Leaves blackboard[f"pinch_{side}"] = aperture."""
    name = "pinch_close"

    def __init__(self, side, obj, spec_fn, *, fingers=2, open_m=B_OPEN, squeeze=B_SQUEEZE, grip_N=B_GRIP_N,
                 T=0.6, timeout_s=3.0, shape_fn=None, w_range=None, each_N=None):
        self.each_N = F_EACH_N if each_N is None else each_N
        self.side, self.obj, self.spec_fn, self.fingers = side, obj, spec_fn, fingers
        self.open_m, self.squeeze, self.grip_N, self.T = open_m, squeeze, grip_N, T
        self.claims = (f"{side}_hand",)
        self.timeout_s = timeout_s
        self.shape_fn, self.w_range = shape_fn, w_range

    def start(self, ctx):
        self.shape = self.shape_fn(ctx) if self.shape_fn else PP.PinchShape.of(ctx, self.side)
        self.w = float(self.spec_fn(ctx)["w"])
        if self.w_range:                   # (open, closed) apertures of the shape's own grid (claw)
            self.w, self.open_m, self.squeeze = self.w_range[1], self.w_range[0] - self.w_range[1], 0.0
        self.t0, self.ok_since, self.ap = ctx.t, None, self.w + self.open_m
        self.ap_t = self.ap_f = self.ap
        self.ap_fs = [self.ap] * 4

    def step(self, ctx):
        f = hand_forces(ctx, self.side, self.obj)
        by = {}
        for l, F in f.items():
            k = finger_of_link(self.side, l)
            by[k] = by.get(k, 0.0) + F
        tot = sum(by.get(k, 0.0) for k in ("thumb", "index", "middle"))
        u = min(1.0, (ctx.t - self.t0) / self.T)
        tgt = self.w + self.open_m - u * (self.open_m + self.squeeze)
        if tot < self.grip_N:
            self.ap = min(self.ap, tgt)
        if self.w_range:
            # claw: the fingers and the thumb close on their own force stops (with one common stop the fingers
            # reached 28 N first and froze the closure with the thumb 0.1 N short of the handle)
            Ff = sum(by.get(k, 0.0) for k in LONG)
            for i, k in enumerate(LONG):
                if by.get(k, 0.0) < self.each_N and Ff < 2.0 * self.grip_N:
                    self.ap_fs[i] = min(self.ap_fs[i], tgt)
            if by.get("thumb", 0.0) < 0.35 * self.grip_N:
                self.ap_t = min(self.ap_t, tgt)
            write(ctx, claw_q(self.shape, self.ap_t, self.ap_fs))
            ctx.blackboard[f"pinch_{self.side}"] = ("claw", self.ap_t, tuple(self.ap_fs))
        else:
            write(ctx, self.shape.q(self.ap, self.fingers))
            ctx.blackboard[f"pinch_{self.side}"] = (self.ap, self.fingers)
        ok = by.get("thumb", 0) >= 0.5 and sum(by.get(k, 0) >= 0.5 for k in ("index", "middle", "ring", "little")) >= 2
        self.ok_since = (self.ok_since or ctx.t) if ok else None
        if self.ok_since is not None and ctx.t - self.ok_since >= 0.2:
            ctx.mark(skill=self.name, event="closed", ap_mm=round(self.ap * 1e3, 1), ap_tf=[round(self.ap_t * 1e3, 1)] + [round(a * 1e3, 1) for a in self.ap_fs], forces={k: round(v, 1) for k, v in by.items()})
            return Status.DONE
        return Status.RUNNING


HOLD_EACH_N = float(os.environ.get("SC_HE", 1.2))   # N per long finger (the hold's per-finger floor)
HOLD_T_N, HOLD_F_N, HOLD_RATE = 3.0, 6.0, 0.02   # N thumb / N summed fingers (the hold's force floors), m/s of closure


class PinchHold(Skill):
    """Keep the pinch's closed aperture (blackboard) until until(ctx); then DONE (the next skill opens the hand)."""
    name = "pinch_hold"

    def __init__(self, side, until=None, timeout_s=1e6, shape_fn=None, obj=None, each_N=None, thumb_N=None, seat=None):
        self.side, self.until, self.shape_fn, self.obj = side, until, shape_fn, obj
        self.each_N, self.thumb_N = HOLD_EACH_N if each_N is None else each_N, HOLD_T_N if thumb_N is None else thumb_N
        self.do_seat = B_SEAT if seat is None else seat
        self.claims = (f"{side}_hand",)
        self.timeout_s = timeout_s

    def start(self, ctx):
        self.shape = self.shape_fn(ctx) if self.shape_fn else PP.PinchShape.of(ctx, self.side)
        self.t0, self.th, self.seat, self.seat_t, self.depth = ctx.t, None, None, -1.0, 0.001

    def step(self, ctx):
        bb = ctx.blackboard[f"pinch_{self.side}"]
        thumb = None
        if bb[0] == "claw" and self.obj:
            # force floor (at a fixed closure the grip fell from 12.7 / 16 N to 0.5 / 3 N once the handle
            # settled into the palm, under E1's 0.5 N per digit): each side closes slowly while under its floor and
            # eases while over 2.5x of it
            by = {}
            for l, F in hand_forces(ctx, self.side, self.obj).items():
                k = finger_of_link(self.side, l)
                by[k] = by.get(k, 0.0) + F
            Ft = by.get("thumb", 0.0)
            lo, hi = float(self.shape.w_real[-1]), float(self.shape.w_real[0])
            d = HOLD_RATE * ctx.dt
            ap_t = bb[1] - d if Ft < self.thumb_N else bb[1] + (0.5 * d if Ft > 2.5 * self.thumb_N else 0.0)
            if B_THUMB_CAP > 0.0:
                if getattr(self, "t_floor", None) is None:
                    self.t_floor = bb[1] - B_THUMB_CAP
                ap_t = max(ap_t, self.t_floor)
            # per-finger floor: each long finger closes slowly while under HOLD_EACH_N and eases over 3x of it
            aps = [bb[2]] * 4 if np.isscalar(bb[2]) else list(bb[2])
            for i, k in enumerate(LONG):
                Fi = by.get(k, 0.0)
                aps[i] = float(np.clip(aps[i] - d if Fi < self.each_N else aps[i] + (0.5 * d if Fi > 3.0 * self.each_N else 0.0), lo, hi))
            if self.do_seat and ctx.t - self.t0 >= 0.9:        # after the lift: the thumb seats over the handle (thumb_seat)
                ap_t = bb[1]                             # the closing-path thumb stays where it was
                if self.th is None:
                    self.th = self.shape.h(bb[1])[:5].copy()
                if ctx.t - self.seat_t >= 0.25:
                    self.depth = float(np.clip(self.depth + (SEAT_STEP if Ft < SEAT_LO else (-SEAT_STEP * 2 / 3 if Ft > SEAT_HI else 0.0)), 0.0, 0.008))
                    h_now = self.shape.h(aps[0]).copy()
                    h_now[:5] = self.th
                    self.seat, miss = thumb_seat(self.shape, ctx, self.side, h_now, self.depth, SEAT_ELEV)
                    if self.seat_t < 0 or int(ctx.t) != int(self.seat_t):
                        ctx.mark(skill=self.name, event="seat", Ft=round(Ft, 2), depth_mm=round(1e3 * self.depth, 1), miss_mm=round(1e3 * miss, 1),
                                 thumb_deg=np.round(np.degrees(self.seat)).tolist())
                    self.seat_t = ctx.t
                self.th = self.th + (self.seat - self.th) * min(1.0, ctx.dt / 0.12)
                thumb = self.th
            bb = ctx.blackboard[f"pinch_{self.side}"] = ("claw", float(np.clip(ap_t, lo, hi)), tuple(aps))
        write(ctx, claw_q(self.shape, bb[1], bb[2], thumb) if bb[0] == "claw" else self.shape.q(bb[0], bb[1]))
        return Status.DONE if (self.until is not None and self.until(ctx)) else Status.RUNNING


class Descend(Skill):
    """Straight wrist-space move (one min-jerk segment, T s) from where the arm is to goal(ctx), hand at hand_q."""
    name = "descend"

    def __init__(self, side, goal, T=1.0, hand_q=None, timeout_s=4.0):
        self.side, self.goal, self.T, self.hand_q = side, goal, float(T), hand_q
        # the hand is claimed too: an unclaimed hand relaxes after 0.25 s (executor RELAX_GRACE_S), and the relaxed thumb
        # swung over the handle on the way down (thumb CMC flex 10 -> 45 deg from t 2.25 s, tip on the handle's top)
        self.claims = (f"{side}_arm",) + ((f"{side}_hand",) if hand_q else ())
        self.timeout_s = timeout_s

    def start(self, ctx):
        from hoigenbench.skills.reach import ArmDriver
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        tr = drv.to_wrist(ctx, rebase=True)
        G = self.goal(ctx)
        tr.add(ctx.t, self.T, p=G.p, R=G.R, label="descend")
        from hoigenbench.skills.reach import link_pose
        pw = link_pose(ctx, "RightHand" if self.side == "R" else "LeftHand")[0]
        ctx.mark(skill=self.name, event="start", wrist=np.round(pw, 4).tolist(), goal=np.round(G.p, 4).tolist())
        if DEV and self.hand_q:
            from hoigenbench.skills.reach import angle_deg
            S_ = "Right" if self.side == "R" else "Left"
            pW, RW = link_pose(ctx, f"{S_}Hand")
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            W0 = k.wrist(self.side)
            act = {n: np.round(1e3 * (W0.R.T @ (k.body_pose(f"{S_}Hand{n}").p - W0.p)), 1).tolist() for n in ("Thumb2", "Thumb3", "Index3")}
            k.set_commanded(self.hand_q)
            k.mj.mj_kinematics(k.m, k.d)
            W1 = k.wrist(self.side)
            mod = {n: np.round(1e3 * (W1.R.T @ (k.body_pose(f"{S_}Hand{n}").p - W1.p)), 1).tolist() for n in ("Thumb2", "Thumb3", "Index3")}
            k.sync(ctx.obs["mj_qpos"])
            ctx.mark(skill=self.name, event="diag", ang_goal=round(angle_deg(RW, G.R), 1), ang_kin=round(angle_deg(RW, W0.R), 1),
                     act=act, mod=mod, dW=np.round(1e3 * (W0.p - pW), 1).tolist())
        drv.homing = True
        self.t_end = ctx.t + self.T

    def step(self, ctx):
        from hoigenbench.skills.reach import ArmDriver
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        if self.hand_q:
            write(ctx, self.hand_q)
        drv.update(ctx)
        if ctx.t >= self.t_end + 0.15:
            from hoigenbench.skills.reach import link_pose
            pw = link_pose(ctx, "RightHand" if self.side == "R" else "LeftHand")[0]
            ctx.mark(skill=self.name, event="end", wrist=np.round(pw, 4).tolist())
            return Status.DONE
        return Status.RUNNING


def rot_x(deg):
    a = math.radians(deg)
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s_], [0.0, s_, c]])


class ObjPath(Skill):
    """One blended object-frame track of a held object (ArmDriver object mode: the measured object pose is servoed)
    through knots(ctx, p0, R0) -> [(p, R, T, overlap_s, label)]: each knot is one min-jerk submovement that starts
    overlap_s before the previous one ends, so the object never stops at a knot. Sets blackboard[flag] at the end."""
    name = "obj_path"

    def __init__(self, side, obj, knots, trunk=False, flag=None, hold_s=0.15, stiff=1.1, timeout_s=90.0):
        self.side, self.obj, self.knots, self.trunk, self.flag = side, obj, knots, trunk, flag
        self.hold_s, self.stiff, self.timeout_s = hold_s, stiff, timeout_s
        self.claims = (f"{side}_arm",) + (("trunk",) if trunk else ())
        self.t_expected_end = None

    def start(self, ctx):
        from hoigenbench.skills.transport import _arm_setup
        drv, tr = _arm_setup(ctx, self.side, self.obj, self.trunk, self)
        t = ctx.t
        for pk, Rk, T, ov, label in self.knots(ctx, tr.p_end.copy(), tr.R_end.copy()):
            t = tr.add(max(ctx.t, t - ov), T, p=None if pk is None else np.asarray(pk, float), R=Rk, label=label)
        self.t_end = self.t_expected_end = t
        ctx.mark(skill=self.name, event="plan", obj=self.obj, t_end=round(t, 2))

    def step(self, ctx):
        from hoigenbench.skills.reach import ArmDriver
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        drv.update(ctx)
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff)
        if ctx.t >= self.t_end + self.hold_s:
            if self.flag:
                ctx.blackboard[self.flag] = True
            p, R = PL.obj_frame(ctx, self.obj)
            ctx.mark(skill=self.name, event="end", obj=self.obj, p=np.round(p, 3).tolist(), up_z=round(float(R[2, 2]), 3))
            return Status.DONE
        return Status.RUNNING


SW_F_N, SW_KH, SW_KF = float(os.environ.get("SC_SWF", 1.5)), 6.0, 0.004   # N on the table / 1/s gap gain / m/s per N (height servo, as dust_bookshelf DustPath)


SW_LIP = os.environ.get("SC_LIP", "0") == "1"   # opt-in: the block is lifted over the pan's front edge (see SweepPath.step)
SW_SPLIT = os.environ.get("SC_LIP", "0") in ("1", "2")   # opt-in: the stroke's lip crossing as a second, slower submovement
SW_PITCH = float(os.environ.get("SC_PITCH", 0.0))   # deg, opt-in: the block's far (leading) end carried this much up, its handle end on
                                    # the table: the pan floor's front edge then meets the inclined underside (a ramp), not the end face
SW_LIP_C, SW_LIP_A, SW_LIP_K = float(os.environ.get("SC_LIPC", 0.001)), float(os.environ.get("SC_LIPA", 0.08)), float(os.environ.get("SC_LIPK", 15.0))   # m: clearance over the pan floor / hover from this far before the lip / 1/s height gain


SW_SLOW_M, SW_SLOW_T = float(os.environ.get("SC_SLOWM", 0.16)), float(os.environ.get("SC_SLOWT", 1.6))   # m / s: the slow lip crossing (sweep_knots)


SW_QROW = os.environ.get("SC_QROW", "0") == "1"   # opt-in: between rows the per-tick IK is pulled (ArmDriver.q_nom) toward the arm posture of the first
                                    # row's start (coming back from the tucked row end the elbow arrived 6-8 cm higher, the
                                    # upper arm pressed on the chest with 64 N and the brush turned 8 deg in the claw)


class SweepPath(ObjPath):
    """ObjPath for the brush with the pan and the crumbs out of the arm's keep-outs (the pan's keep-out and
    the upper-arm guard stalled the IK 6-10 cm short of the lip) and a height servo on the strokes: the bristle block's
    MEASURED lowest corner comes down to the table, then the brush-table force is held at SW_F_N (drv.press z)."""
    name = "sweep_path"

    def start(self, ctx):
        from hoigenbench.skills.transport import _arm_setup
        from hoigenbench.skills.reach import keep_outs
        drv, tr = _arm_setup(ctx, self.side, self.obj, self.trunk, self)
        drv.keep_out = keep_outs(ctx, self.side, exclude=(self.obj, PAN, "crumbs"), forearm_clear=drv.forearm_clear)
        if os.environ.get("SC_TH") and drv.keep_out:     # the hand's table keep-out margin on the strokes (m; "off" = none)
            import dataclasses
            th = os.environ["SC_TH"]
            drv.keep_out = [k for k in drv.keep_out if not (th == "off" and getattr(k, "name", "") == "table_hand")]
            if th != "off":
                drv.keep_out = [dataclasses.replace(k, margin=float(th)) if getattr(k, "name", "") == "table_hand" else k for k in drv.keep_out]
            ctx.mark(event="sweep_keepouts", names=[getattr(k, "name", "?") for k in drv.keep_out], margins=[float(getattr(k, "margin", None) or -1) for k in drv.keep_out])
        t, self.windows, on = ctx.t, [], None
        for pk, Rk, T, ov, label in self.knots(ctx, tr.p_end.copy(), tr.R_end.copy()):
            ts = max(ctx.t, t - ov)
            t = tr.add(ts, T, p=None if pk is None else np.asarray(pk, float), R=Rk, label=label)
            if label.startswith("dn"):
                on = ts + 0.5 * T
            elif label.startswith("st"):
                self.windows.append((on, t))
        self.t_end = self.t_expected_end = t
        self.press0, self.zoff, self.lift = np.asarray(drv.press, float).copy(), 0.0, 0.0
        ctx.mark(skill=self.name, event="plan", obj=self.obj, t_end=round(t, 2), windows=np.round(self.windows, 2).tolist())

    def step(self, ctx):
        from hoigenbench.skills.reach import ArmDriver
        drv = ArmDriver.of(ctx, self.side)
        if not drv.superseded(self):
            if any(a <= ctx.t <= b for a, b in self.windows):
                if SW_QROW:
                    if getattr(self, "q_row", None) is None:
                        from hoigenbench.skills.reach import commanded
                        self.q_row = dict(commanded(ctx, [f"{self.side}_{n}" for n in ("clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")]))
                        ctx.mark(skill=self.name, event="q_row", q_deg={k: round(math.degrees(v)) for k, v in self.q_row.items()})
                    drv.q_nom = None
                c = ctx.info["constants"]
                hx, hy, _ = c["objects"][BRUSH]["bristles"]["half"]
                p, R = PL.obj_frame(ctx, self.obj)
                cs = [p + R @ np.array([sx * hx, sy * hy, 0.0]) for sx in (-1, 1) for sy in (-1, 1)]
                h = min(float(x[2]) for x in cs) - float(c["table"]["z_top"])
                F = sum(float(k["force"]) for k in ctx.obs["contacts"] if self.obj in (k["a"], k["b"])
                        and any(str(x).startswith(("table", PAN)) for x in (k["a"], k["b"])))
                hov = False
                if SW_LIP:
                    # the rigid block met the pan floor's 2 mm front edge at ~0.2 m/s (at 7.5 s: 14.6 N on the pan, 45 N
                    # on the index, the claw lost its palm and 3 fingers; every later stroke rolled). From SW_LIP_A m before
                    # the lip (the block's deepest corner) the servo holds the block's underside at the floor's top +
                    # SW_LIP_C instead of pressing on the table (the pressed arm's command sits ~9 mm under the block,
                    # a feed-forward lift alone came 0.3 s late); it still rises on contact force.
                    pp, Rp = PL.obj_frame(ctx, PAN)
                    cp = c["objects"][PAN]
                    o_, lip_ = np.asarray(cp["open_side"], float), np.asarray(cp["lip_local"], float)
                    d_in = max(float(-(Rp.T @ (x - pp) - lip_) @ o_) for x in cs)      # m: the deepest corner past the lip
                    hov = d_in > -SW_LIP_A
                if hov:
                    e_h = h - (float(lip_[2]) + SW_LIP_C)
                    rate = float(np.clip(-SW_LIP_K * e_h, -0.03, 0.05))
                    if F > SW_F_N:
                        rate = max(rate, float(np.clip(SW_KF * (F - SW_F_N), 0.0, 0.02)))
                else:
                    rate = -min(0.03, SW_KH * h) if (F < 0.3 and h > 0.001) else float(np.clip(SW_KF * (F - SW_F_N), -0.004, 0.02))
                self.zoff = float(np.clip(self.zoff + rate * ctx.dt, -0.04, 0.02))
                drv.int_mask_p = np.array([1.0, 1.0, 0.0])
                if int(round(ctx.t * 60)) % 30 == 0:
                    ctx.mark(skill=self.name, event="h", h_mm=round(1e3 * h, 1), F=round(F, 2), zoff_mm=round(1e3 * self.zoff, 1), lift_mm=round(1e3 * self.lift, 1),
                             ik_mm=round(1e3 * float(getattr(drv.ik, "pos_err_m", 0.0)), 1) if drv.ik is not None else None)
            else:
                drv.int_mask_p = None
                if SW_QROW and getattr(self, "q_row", None) and ctx.t > self.windows[0][1]:
                    drv.q_nom = self.q_row      # back to the next row's start in the FIRST row's start posture
                self.zoff *= max(0.0, 1.0 - 8.0 * ctx.dt)
                self.lift *= max(0.0, 1.0 - 8.0 * ctx.dt)
            drv.press = self.press0 + np.array([0.0, 0.0, self.zoff + self.lift])
        st = super().step(ctx)
        if st == Status.DONE:
            drv.press, drv.int_mask_p = self.press0, None
            if SW_QROW:
                drv.q_nom = None
        return st


class PinchOpen(Skill):
    """Open the claw from its held closure (blackboard) to the open posture in T s (min-jerk), then DONE."""
    name = "pinch_open"

    def __init__(self, side, shape_fn, T=0.6, timeout_s=3.0):
        self.side, self.shape_fn, self.T, self.timeout_s = side, shape_fn, float(T), timeout_s
        self.claims = (f"{side}_hand",)

    def start(self, ctx):
        self.shape = self.shape_fn(ctx)
        bb = ctx.blackboard[f"pinch_{self.side}"]
        self.a0 = [bb[1]] + ([bb[2]] * 4 if np.isscalar(bb[2]) else list(bb[2]))
        self.t0, self.w_open = ctx.t, float(self.shape.w_real[0])

    def step(self, ctx):
        from hoigenbench.skills import motion as M
        u = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T))
        a = [x + u * (self.w_open - x) for x in self.a0]
        write(ctx, claw_q(self.shape, a[0], a[1:]))
        return Status.DONE if ctx.t - self.t0 >= self.T + 0.1 else Status.RUNNING


# opt-ins: Home keywords for the pan / brush arm's way home, and a final still wait (E8's "stationary"
# needs 0.5 s of stillness after the home; the episode ended 1 s after the last step, 0.4 s after the hands settled)
P_HOME_KW, B_HOME_KW = eval(os.environ.get("SC_PHOME", "{}")), eval(os.environ.get("SC_BHOME", "{}"))
END_WAIT = float(os.environ.get("SC_ENDW", 0.0))
P_CONT = [float(x) for x in os.environ["SC_PCONT"].split(",")] if os.environ.get("SC_PCONT") else None


class PanCarry(ObjPath):
    """Opt-in (SC_PCONT = "ik_cont,trunk gain"): the carry's per-tick IK with posture continuity on the arm AND the
    trunk (ArmDriver.ik_cont / cont_trunk). With trunk=True the trunk snapped 17 -> -6 deg flexion in 0.3 s on
    the way out and +9 -> +26 deg in 0.3 s in the tip; the pan jolted at 5-8 m/s2 and threw the crumbs (5 of 18 on the
    way, 9 of 12 past the bin)."""
    name = "pan_carry"

    def start(self, ctx):
        from hoigenbench.skills.reach import ArmDriver
        super().start(ctx)
        drv = ArmDriver.of(ctx, self.side)
        self._old = (drv.ik_cont, drv.cont_trunk, drv.cont_trunk_gain)
        if P_CONT:
            drv.ik_cont, drv.cont_trunk, drv.cont_trunk_gain = P_CONT[0], True, P_CONT[1]

    def step(self, ctx):
        from hoigenbench.skills.reach import ArmDriver
        st = super().step(ctx)
        if st == Status.DONE:
            drv = ArmDriver.of(ctx, self.side)
            drv.ik_cont, drv.cont_trunk, drv.cont_trunk_gain = self._old
        return st


class WaitFlag(Skill):
    """Dev stage check (SC_ONLY=pan): wait T s, then set blackboard[flag]."""
    name = "wait_flag"

    def __init__(self, T, flag):
        self.T, self.flag, self.claims, self.timeout_s = float(T), flag, (), 1e6

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        if ctx.t - self.t0 >= self.T:
            ctx.blackboard[self.flag] = True
            return Status.DONE
        return Status.RUNNING


class Keep(HoldOnSupport):
    def start(self, ctx):
        super().start(ctx)
        ctx.blackboard["pan_kept"] = True


SW_Z, SW_HOVER = 0.003, 0.035       # m: the bristle block's underside over the table while sweeping / between strokes
SW_YAW = tuple(float(x) for x in os.environ.get("SC_SWYAW", "-60,-50").split(","))             # deg: the brush's yaw at a stroke's start / at the lip (plan-time table: yaw -90
                                    # as picked is 84-225 mm out of reach at the lip; -60 -> -50 reaches to 0.4 mm)
SW_ROWS = [((0.40, 0.31), (0.04, 0.26)), ((0.40, 0.265), (0.04, 0.225)), ((0.40, 0.23), (0.04, 0.215)),
           ((0.40, 0.29), (0.04, 0.24))]   # block centre (x, y) at each stroke's start / end: back rows first; every
                                    # stroke runs ~10 deg toward the person (the crumbs drift along the angled face) and
                                    # ends with the block over the lip (x 0.08), inside the pan's side walls (y 0.133..0.357)
SW_T = 2.0
SW_YAW_LO = min(-55.0, SW_YAW[1] + 6.0)     # the lip yaw's lower clip (follows SC_SWYAW)
SW_IN, SW_S, SW_RUN = (float(os.environ.get("SC_SWIN", 0.04)), tuple(float(x) for x in os.environ.get("SC_SWS", "0,-0.03,-0.06,-0.04").split(",")),
                        tuple(float(x) for x in os.environ.get("SC_SWRUN", "0.36,0.045").split(",")))   # rows nearer the body (crumbs y 0.19-0.29)
# opt-in (SC_SWN=1): strokes run along the block face's NORMAL at the lip yaw SW_YAW[1] (the stroke ran along -x with
# the face 36-43 deg oblique = outside the crumb-face friction cone; the crumbs ploughed along the face to its handle end
# and stayed on the table). Rows = SC_SWS as lateral offsets (m, toward the block's far end) of the block centre from the
# lip's middle; each ends with the block's HANDLE end SW_DH m in front of the lip (the handle stays out of the pan: its
# 24-48 mm high bar cannot cross the 45 mm side wall) and starts SW_NRUN m back along the normal. The pan is first moved
# to SC_PTURN = "x,y,yaw" (turn_knots) so that the crumbs' paths along the normal end in its mouth (plan-time probe).
SW_N, SW_DH, SW_NRUN = os.environ.get("SC_SWN", "0") == "1", float(os.environ.get("SC_SWDH", 0.005)), [float(x) for x in os.environ.get("SC_SWNRUN", "0.29").split(",")]
P_TURN = [float(x) for x in os.environ["SC_PTURN"].split(",")] if os.environ.get("SC_PTURN") else None
# opt-in (SC_SWSK = m per row, the last repeats): a row's START shifted along the block axis toward its handle end, so
# the stroke runs a few deg off the face normal and the crumbs roll along the face AWAY from the handle end (which stops in
# front of the lip) toward the far end (which enters the pan); 0 = the stroke along the normal.
SW_SK = [float(x) for x in os.environ.get("SC_SWSK", "0").split(",")]
SW_TOT = float(os.environ.get("SC_TOT", 1.3))   # s: the move back to the next row's start (1.3 s from an end pose near the body = the upper arm on the chest, 66 N, the brush jolted in the grip)
B_PUT = (0.45, 0.19, -80.0)         # the brush put down (block centre x, y, yaw), right of the swept patch
BIN = {"via": ((-0.40, -0.08, 0.82), 125.0), "at": ((-0.48, -0.28, 0.66), 135.0), "tip": float(os.environ.get("SC_PTIP", 60.0)), "level": float(os.environ.get("SC_PLEV", -8.0))}
                                    # the pan over the bin (plan-time table: yaw 135 at (-0.48, -0.28, 0.66): level 0.1 mm,
                                    # tipped 60 deg 0.8 mm); carried lip-up 8 deg (feasibility s.2: the rig carried at 10)


if P_CLAW_ON:      # (plan-time probe): with the claw the level pan over the bin is in reach at yaw 165-180 (135: 40-90 mm short)
    _b = [float(x) for x in os.environ.get("SC_BIN", "-0.48,-0.28,0.70,172").split(",")]
    BIN = dict(BIN, at=((_b[0], _b[1], _b[2]), _b[3]))
T_LEAN = [float(x) for x in os.environ.get("SC_TLEAN", "9,3").split(",")]   # deg Spine1 / Spine2 flexion: the seated person leans
                                    # in to work on the table (plan-time probe: the pan handle's claw needs 8 + 2 deg)


def sweep_knots(ctx, p0, R0):
    from hoigenbench.skills.transport import rot_z
    zt = float(ctx.info["constants"]["table"]["z_top"])
    zs, zh = zt + SW_Z, zt + SW_HOVER
    # the strokes end at the pan where it IS (the hook grasp shifted it (+0.01, +0.025) m and 11 deg): block
    # centre SW_IN inside the lip, SW_S along the lip from its middle; each start = its end + SW_RUN (world)
    pp, Rp = PL.obj_frame(ctx, PAN)
    cp = ctx.info["constants"]["objects"][PAN]
    lip, o, e = pp + Rp @ np.asarray(cp["lip_local"], float), Rp @ np.asarray(cp["open_side"], float), Rp[:, 0]
    dyaw = math.degrees(math.atan2(o[1], o[0]))
    yb = SW_YAW[1] if SW_N else float(np.clip(SW_YAW[1] + dyaw, SW_YAW_LO, -38.0))
    Ra, Rb = rot_z(SW_YAW[0]), rot_z(yb)
    if SW_PITCH:
        c_, s_p = math.cos(math.radians(SW_PITCH)), math.sin(math.radians(SW_PITCH))
        Ry = np.array([[c_, 0.0, s_p], [0.0, 1.0, 0.0], [-s_p, 0.0, c_]])     # about the block's short axis: its -x (far) end up
        Ra, Rb = Ra @ Ry, Rb @ Ry
    rows = []
    for i_, s_ in enumerate(SW_S):
        if SW_N:
            r_ = math.radians(yb)
            n_, ax_ = np.array([math.sin(r_), -math.cos(r_), 0.0]), np.array([math.cos(r_), math.sin(r_), 0.0])
            hx_ = float(ctx.info["constants"]["objects"][BRUSH]["bristles"]["half"][0])
            b = lip - s_ * ax_ + (SW_DH - float((hx_ - s_) * ax_ @ o)) / float(n_ @ o) * n_
            a_ = b - SW_NRUN[min(i_, len(SW_NRUN) - 1)] * n_ + SW_SK[min(i_, len(SW_SK) - 1)] * ax_
            rows.append(((a_[0], a_[1]), (b[0], b[1])))
            continue
        b = lip - SW_IN * o + s_ * e
        rows.append(((b[0] + SW_RUN[0], b[1] + SW_RUN[1]), (b[0], b[1])))
    ctx.mark(event="sweep_rows", pan=np.round(pp, 3).tolist(), dyaw=round(dyaw, 1), rows=np.round(np.asarray(rows), 3).tolist())
    K = []
    for i, (a, b) in enumerate(rows):
        K.append(((a[0], a[1], zh), Ra, 1.4 if i == 0 else SW_TOT, 0.0 if i == 0 else 0.3, f"to{i}"))
        K.append(((a[0], a[1], zs), Ra, 0.5, 0.2, f"dn{i}"))
        if SW_SPLIT:     # the stroke's last SW_SLOW_M m (the lip crossing) as a second, slower submovement (at ~0.2 m/s the
            # lift lagged ~0.15 s behind the ramp; the block was still on the table at the lip on stroke 2)
            a_, b_ = np.asarray(a, float), np.asarray(b, float)
            f_ = 1.0 - SW_SLOW_M / float(np.linalg.norm(b_ - a_))
            m_ = a_ + f_ * (b_ - a_)
            Rm = rot_z(SW_YAW[0] + f_ * (yb - SW_YAW[0]))
            K.append(((m_[0], m_[1], zs), Rm @ Ry if SW_PITCH else Rm, SW_T * 0.7, 0.1, f"ru{i}"))
            K.append(((b[0], b[1], zs), Rb, SW_SLOW_T, 0.45, f"st{i}"))
        else:
            K.append(((b[0], b[1], zs), Rb, SW_T, 0.1, f"st{i}"))
        K.append(((b[0], b[1], zh), Rb, 0.5, 0.15, f"up{i}"))
    x, y, yaw = B_PUT
    K.append(((x, y, zh), rot_z(yaw), 1.4, 0.3, "put"))
    K.append(((x, y, zt + 0.004), rot_z(yaw), 0.6, 0.15, "down"))
    return K


def turn_knots(ctx, p0, R0):
    """The held pan lifted 3 cm, turned / moved to P_TURN = (x, y, yaw deg) and set down again (one blended track)."""
    from hoigenbench.skills.transport import rot_z
    zt = float(ctx.info["constants"]["table"]["z_top"])
    x, y, yaw = P_TURN
    return [((p0[0], p0[1], zt + 0.03), R0, 0.7, 0.0, "tlift"), ((x, y, zt + 0.03), rot_z(yaw), 1.3, 0.35, "tmove"),
            ((x, y, zt + 0.001), rot_z(yaw), 0.7, 0.2, "tdown")]


def pan_knots(ctx, p0, R0):
    from hoigenbench.skills.transport import rot_z
    zt = float(ctx.info["constants"]["table"]["z_top"])
    lv = rot_x(BIN["level"])
    (pv, yv), (pa, ya) = BIN["via"], BIN["at"]
    up = np.array([p0[0], p0[1], zt + float(os.environ.get("SC_PUP", 0.07))])
    k_ = float(os.environ.get("SC_PSLOW", 2.2 if P_CLAW_ON else 1.0))     # the carry's time scale (the loaded pan lagged the 0.9 / 1.4 s knots)
    return [(p, R, T * k_, ov * k_, lab) for p, R, T, ov, lab in _pan_knots(ctx, p0, R0, zt, lv, pv, yv, pa, ya, up)]


def _pan_knots(ctx, p0, R0, zt, lv, pv, yv, pa, ya, up):
    from hoigenbench.skills.transport import rot_z
    return [
        (up, R0 @ lv, 0.9, 0.0, "lift"),
        (pv, rot_z(yv) @ lv, 1.4, 0.4, "out"),
        (pa, rot_z(ya) @ lv, 1.5, 0.5, "bin"),
        (pa, rot_z(ya) @ rot_x(BIN["tip"]), 1.0, 0.1, "tip"),
        (pa, rot_z(ya) @ rot_x(BIN["tip"]), 1.0, 0.0, "pour"),
        (pa, rot_z(ya) @ lv, 0.9, 0.0, "untip"),
        (pv, rot_z(yv) @ lv, 1.5, 0.3, "back"),
        (up, R0, 1.4, 0.5, "over"),
        (np.array([p0[0], p0[1], zt + 0.001]), R0, 0.7, 0.15, "down"),
    ]


class Lean(Skill):
    """Lean the trunk forward: the flexion joints ramp (min-jerk, T s) to their start value + LEAN_DEG (deg each); the
    arms' per-tick IK keeps their goals meanwhile. A seated person leans in to reach across a table."""
    name = "lean"

    def __init__(self, lean_deg: dict, T: float = 1.2, timeout_s: float = 4.0):
        self.lean, self.T, self.timeout_s = dict(lean_deg), float(T), timeout_s
        self.claims = ("trunk",)

    def start(self, ctx):
        from hoigenbench.skills.reach import commanded
        self.q0 = commanded(ctx, list(self.lean))
        self.q1 = {n: self.q0[n] + math.radians(d) for n, d in self.lean.items()}
        self.t0 = ctx.t

    def step(self, ctx):
        from hoigenbench.skills import motion as M
        u = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T))
        write(ctx, {n: self.q0[n] + u * (self.q1[n] - self.q0[n]) for n in self.lean})
        return Status.DONE if u >= 1.0 else Status.RUNNING


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.sync(ctx.obs["mj_qpos"])
        C = info["constants"]["objects"]
        shapes, frames = {}, {}
        for s, o in ((B_SIDE, BRUSH), (P_SIDE, PAN)):
            r = float(C[o]["handle"]["radius"])
            hs = PL.bar_hook_shape(ctx, s, radius=r, thumb_closed=THUMB_C, thumb_squeezed=THUMB_SQ, thumb_open=THUMB_O,
                                   squeeze=float(os.environ.get("SC_PSQ", 0.2)) if s == P_SIDE else 0.2)
            fr = wipe.hand_frame(ctx, s, hs.at(1.0))
            fr["cl"], fr["al"] = bar_in_hand(hs, r)
            hs.approach_dir_local = np.asarray(fr["n"], float)
            shapes[s], frames[s] = hs, fr
        ctx.mark(event="frames", nR=np.round(frames["R"]["n"], 2).tolist(), nL=np.round(frames["L"]["n"], 2).tolist())

        def goal(s, o, h, psi, tilt):
            def g(c):
                cc, ax, r = bar(c, o, h)
                return bar_pose(frames[s], frames[s]["cl"], cc, psi, tilt)
            return g

        hb, hp = shapes[B_SIDE], shapes[P_SIDE]
        psh = claw_shape(ctx)
        w_open, w_shut = float(psh.w_real[0]), float(psh.w_real[-1])
        sp0 = claw_spec(ctx)
        P0 = PP._wrist_pose(psh, w_open, sp0["c"], sp0["u"], sp0["a"])
        b_shape = wipe.FlatShape(psh.q(w_open), P0.R.T @ sp0["a"])
        ctx.mark(event="claw", w_real_mm=np.round(np.asarray(psh.w_real) * 1e3, 1).tolist(), audit=psh.audit(psh.h(float(psh.w_real[-3]))))
        ctx.mark(event="claw_open", audit=psh.audit(psh.h(w_open)), P0=np.round(P0.p, 4).tolist())

        def b_goal(c):
            sp = claw_spec(c)
            G = PP._wrist_pose(psh, w_open, sp["c"], sp["u"], sp["a"])
            return Pose(G.p + np.array([0.0, 0.0, B_UP]), G.R)   # B_UP, see its definition

        def b_hover(c):
            G = b_goal(c)
            return Pose(G.p + np.array([0.0, 0.0, B_HOVER]), G.R)
        b_spec = claw_spec
        zt = float(info["constants"]["table"]["z_top"])

        def b_via(c):
            """The pinching hand's fingertips hang ~10 cm below the wrist: over the table's front edge the wrist passes
            B_VIA_UP above the top, so the tips clear the handle's end (the tips swept the brush 12 cm away)."""
            g = b_goal(c).p
            return np.array([g[0] - 0.03, 0.0, zt + B_VIA_UP])
        def flag(name):
            return lambda c: bool(c.blackboard.get(name))

        def up_goal(side, dz):
            def g(c):
                from hoigenbench.skills.reach import link_pose
                pw, Rw = link_pose(c, "RightHand" if side == "R" else "LeftHand")[:2]
                return Pose(np.asarray(pw, float) + np.array([0.0, 0.0, dz]), np.asarray(Rw, float))
            return g
        ONLY = os.environ.get("SC_ONLY", "")
        PFIRST = os.environ.get("SC_PFIRST", "0") == "1"   # the pan reach starts at t = 0 with the lean, exactly as its validated stage (SC_ONLY=pan)
        LSEQ = os.environ.get("SC_LSEQ", "0") == "1"   # the brush is taken upright first (its validated reach), THEN the trunk leans in for the pan
        if P_CLAW_ON:
            pps = pan_claw_shape(ctx)
            pw_open, pw_shut = float(pps.w_real[0]), float(pps.w_real[-1])
            pq0 = pan_claw_spec(ctx)
            PP0 = PP._wrist_pose(pps, pw_open, pq0["c"], pq0["u"], pq0["a"])
            p_flat = wipe.FlatShape(pps.q(pw_open), PP0.R.T @ pq0["a"])
            ctx.mark(event="pan_claw", w_real_mm=np.round(np.asarray(pps.w_real) * 1e3, 1).tolist(), audit=pps.audit(pps.h(float(pps.w_real[-3]))),
                     P0=np.round(PP0.p, 4).tolist(),
                     pads_uvz_mm={k: np.round(1e3 * np.array([pps.G.T @ (x - pps.c) for x in pps._fk(pps.h(w_))[0]]), 0).tolist()
                                  for k, w_ in (("open", pw_open), ("shut", float(pps.w_real[-3])))})

            def p_goal(c):
                sp = pan_claw_spec(c)
                return PP._wrist_pose(pps, pw_open, sp["c"], sp["u"], sp["a"])

            # the open thumb's pad is only 13 mm off the handle axis and 11 mm off the pan's back wall (plan-time probe), so a
            # straight descent lands it on the handle / wall top (28 N at 2.5 s). The hand comes down beside the
            # handle instead, P_APP = (toward the thumb's side, along the handle away from the wall) m, then slides in.
            def p_pre(c):
                G, sp = p_goal(c), pan_claw_spec(c)
                ax = handle_claw.bar(c, PAN, P_HC)[1]
                return Pose(G.p - P_APP[0] * sp["u"] + P_APP[1] * ax, G.R)

            def p_hover(c):
                G = p_pre(c)
                return Pose(G.p + np.array([0.0, 0.0, P_HOVER]), G.R)

            def p_via(c):
                g = p_goal(c).p
                return np.array([g[0] - 0.02, 0.0, zt + B_VIA_UP])
            pan_take = [
                Step("P_reach", Reach(P_SIDE, goal=p_hover, shape=p_flat, obj=PAN, standoff=0.03, upper_margin=0.01, lift=0.0,
                                      via=p_via, feasible="check"), lane=P_SIDE,
                     **({} if ONLY == "pan" else {"after": "T_lean"} if LSEQ else {} if PFIRST else {"after": "B_reach", "overlap_s": 1.2})),
                Step("P_down", Descend(P_SIDE, p_pre, T=B_DOWN_T, hand_q=p_flat.q), lane=P_SIDE, after="P_reach", overlap_s=0.1),
                *([Step("P_in", Descend(P_SIDE, p_goal, T=0.5, hand_q=p_flat.q), lane=P_SIDE, after="P_down")] if any(P_APP) else []),
                Step("P_grasp", PinchClose(P_SIDE, PAN, pan_claw_spec, fingers=4, shape_fn=pan_claw_shape, w_range=(pw_open, pw_shut),
                                           T=1.0, grip_N=P_GRIP_N, each_N=P_EACH_N), lane=f"{P_SIDE}_hand",
                     after="P_in" if any(P_APP) else "P_down"),
                Step("P_hold", PinchHold(P_SIDE, shape_fn=pan_claw_shape, obj=PAN, each_N=P_EACH_N, thumb_N=P_THUMB_N, seat=False),
                     lane=f"{P_SIDE}_hand", after="P_grasp", until=flag("pan_down")),
            ]
            pan_leave = [
                Step("P_release", PinchOpen(P_SIDE, pan_claw_shape), lane=f"{P_SIDE}_hand", after="P_carry"),
                Step("P_up", Descend(P_SIDE, up_goal(P_SIDE, 0.09), T=0.8, hand_q=p_flat.q), lane=P_SIDE, after="P_release"),
                Step("P_home", Home(P_SIDE, **{"T": 1.8, "trunk": True, "gate": "P_up", **P_HOME_KW}), lane=P_SIDE, after="P_up"),
                *([Step("P_rest", WaitFlag(END_WAIT, "rested"), lane=P_SIDE, after="P_home")] if END_WAIT > 0 else []),
            ]
        else:
            pan_take = [
                Step("P_reach", Reach(P_SIDE, goal=goal(P_SIDE, PAN, P_H, P_PSI, P_TILT), shape=hp, size=0.022, obj=PAN,
                                      upper_margin=0.01, lift=0.02, feasible="check"), lane=P_SIDE, after="B_reach", overlap_s=1.2),
                Step("P_grasp", PL.HookGrasp(P_SIDE, PAN, hp), lane=P_SIDE, after="P_reach", overlap_s=0.15),
                Step("P_hold", Hold(P_SIDE, PAN, hp, mass_kg=MASS, lose_s=1e6, digit_floor_N=float(os.environ.get("SC_PF", 2.0)),
                                    alpha_min=float(os.environ.get("SC_PA", 0.0)), ratio=float(os.environ.get("SC_PR", 2.0)),
                                    move_alpha=float(os.environ["SC_PM"]) if os.environ.get("SC_PM") else None), lane=f"{P_SIDE}_hand",
                     after="P_grasp", until=flag("pan_down")),
            ]
            pan_leave = [
                Step("P_release", Release(P_SIDE, PAN, hp), lane=P_SIDE, after="P_carry"),
                Step("P_home", Home(P_SIDE, T=1.8, trunk=True, gate="P_release"), lane=P_SIDE, after="P_release"),
            ]
        lean = [Step("T_lean", Lean({"Spine1_flex": T_LEAN[0], "Spine2_flex": T_LEAN[1]}, T=1.4), lane="T",
                     **({"after": "B_lift"} if LSEQ and ONLY != "pan" else {}))] if (P_CLAW_ON and T_LEAN[0] > 0) else []
        b_trunk = not lean or LSEQ
        if ONLY == "pan":
            return Plan(
                *lean, *pan_take,
                *([Step("P_turn", ObjPath(P_SIDE, PAN, turn_knots, trunk=False), lane=P_SIDE, after="P_grasp")] if P_TURN else []),
                Step("P_keep", Keep(P_SIDE, PAN, stiff_arm=1.1), lane=P_SIDE, after="P_turn" if P_TURN else "P_grasp", until=flag("swept")),
                Step("B_sweep", WaitFlag(float(os.environ.get("SC_WAIT", 2.0)), "swept"), lane=B_SIDE, after="P_turn" if P_TURN else "P_grasp"),
                Step("P_carry", (PanCarry if P_CONT else ObjPath)(P_SIDE, PAN, pan_knots, trunk=True, flag="pan_down"), lane=P_SIDE, after="B_sweep"),
                *pan_leave,
            )
        PSEQ = os.environ.get("SC_PSEQ", "0") == "1"   # the pan is carried only after the brush hand is home (the trunk
                                    # swung 41 deg in 1 s when B_home started under the carry and threw the pan at 22.8 s)
        return Plan(
            *lean, *pan_take,
            *([Step("P_turn", ObjPath(P_SIDE, PAN, turn_knots, trunk=False), lane=P_SIDE, after="P_grasp")] if P_TURN else []),
            Step("P_keep", Keep(P_SIDE, PAN, stiff_arm=1.1), lane=P_SIDE, after="P_turn" if P_TURN else "P_grasp", until=flag("b_done" if PSEQ else "swept")),
            Step("B_reach", Reach(B_SIDE, goal=b_hover, shape=b_shape, obj=BRUSH, standoff=0.03, trunk=b_trunk,
                                  upper_margin=0.01, lift=0.0, via=b_via, feasible="check"), lane=B_SIDE),
            Step("B_down", Descend(B_SIDE, b_goal, T=B_DOWN_T, hand_q=b_shape.q), lane=B_SIDE, after="B_reach",
                 overlap_s=0.1),
            Step("B_grasp", PinchClose(B_SIDE, BRUSH, b_spec, fingers=4, shape_fn=claw_shape, w_range=(w_open, w_shut), T=1.0,
                                       grip_N=B_GRIP_N), lane=f"{B_SIDE}_hand", after="B_down"),
            Step("B_hold", PinchHold(B_SIDE, shape_fn=claw_shape, obj=BRUSH), lane=f"{B_SIDE}_hand", after="B_grasp",
                 until=flag("swept")),
            Step("B_lift", Lift(B_SIDE, BRUSH, dz=0.04, T=0.7), lane=B_SIDE, after="B_grasp"),
            *([Step("B_lean", Lean(LEAN_DEG, T=1.0), lane="T", after="B_lift")] if os.environ.get("SC_LEAN") else []),
            Step("B_sweep", SweepPath(B_SIDE, BRUSH, sweep_knots, trunk=False, flag="swept"), lane=B_SIDE,
                 after="B_lean" if os.environ.get("SC_LEAN") else "B_lift", when=flag("pan_kept")),
            Step("B_open", PinchOpen(B_SIDE, claw_shape), lane=f"{B_SIDE}_hand", after="B_sweep"),
            Step("B_up", Descend(B_SIDE, up_goal(B_SIDE, 0.09), T=0.8, hand_q=b_shape.q), lane=B_SIDE, after="B_open"),
            Step("B_home", Home(B_SIDE, **{"T": 1.8, "trunk": False, "gate": "B_up", **B_HOME_KW}), lane=B_SIDE, after="B_up"),
            *([Step("B_done", WaitFlag(0.0, "b_done"), lane=B_SIDE, after="B_home")] if PSEQ else []),
            Step("P_carry", (PanCarry if P_CONT else ObjPath)(P_SIDE, PAN, pan_knots, trunk=True, flag="pan_down"), lane=P_SIDE, after="B_done" if PSEQ else "B_sweep"),
            *pan_leave,
        )
